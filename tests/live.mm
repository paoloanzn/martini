#include "../compiler/live.h"
#include "../compiler/archive.h"
#include "../compiler/compiler.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <random>

namespace {
struct Entry {
    uint64_t gpuAddress, view, bytes;
};
static_assert(sizeof(Entry) == 24);

extern "C" bool winmac_fallback(const uint8_t *, size_t, void *, bool (*)(void *, const uint8_t *, size_t));

// The translator emits standalone DXIL. WinMac's converter takes its root signature
// from the container, unlike replay.mm which sets it on the converter directly.
std::vector<uint32_t> stockDXIL(std::span<const uint8_t> original) {
    std::vector<uint32_t> words;
    auto copy = [](void *ctx, const uint8_t *bytes, size_t size) {
        if (size < 32 || size % 4 || memcmp(bytes, "DXBC", 4))
            return false;
        auto &out = *static_cast<std::vector<uint32_t> *>(ctx);
        out.resize(size / 4);
        memcpy(out.data(), bytes, size);
        return true;
    };
    if (!winmac_fallback(original.data(), original.size(), &words, copy) || words[6] != words.size() * 4 ||
        words[7] > words.size() - 8)
        throw std::runtime_error("invalid WinMac translation");
    // RTS0 v1.1: both heaps directly indexed, eight root constants at b0, space 0.
    constexpr uint32_t root[] = {0x30535452, 48, 2, 1, 24, 0, 0, 0xc00, 1, 0, 36, 0, 0, 8};
    auto count = words[7];
    for (unsigned i = 0; i < count; ++i) {
        auto offset = words[8 + i];
        if (offset % 4 || offset / 4 >= words.size())
            throw std::runtime_error("bad DXIL part offset");
        if (words[offset / 4] == root[0])
            return words;
    }
    // Grow the part table by one offset. MSC accepts unsigned containers.
    std::fill_n(words.begin() + 1, 4, 0);
    for (unsigned i = 0; i < count; ++i)
        words[8 + i] += 4;
    words.insert(words.begin() + 8 + count, words[6] + 4);
    words.insert(words.end(), std::begin(root), std::end(root));
    words[6] = words.size() * 4;
    ++words[7];
    return words;
}

void bridge(const char *path, const std::string &name, std::span<const uint8_t> original,
            const uint8_t (&hash)[32], const uint32_t (&roots)[8], std::span<const uint32_t> data,
            std::span<const uint32_t> initial, std::span<const uint32_t> expected) {
    // Separate the bridge's counters from the API tests linked into this executable.
    constexpr auto report = ".build/live-bridge.tsv";
    if (setenv("MARTINI_PROFILE", report, 1) || !std::ofstream(report))
        throw std::runtime_error("cannot initialize bridge profile");
    // Keep the module loaded: its completion handlers and profile writer outlive submission.
    auto module = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!module)
        throw std::runtime_error(dlerror());
    using Call = uint32_t (*)(void *);
    auto calls = static_cast<Call *>(dlsym(module, "__wine_unix_call_funcs"));
    auto flush = reinterpret_cast<void (*)()>(dlsym(module, "martini_flush"));
    if (!calls || !flush)
        throw std::runtime_error("missing patched WinMac exports");
    using U64 = uint64_t;
    enum { Init = 0, Release = 5, MakePipeline = 6, Submit = 7, Wait = 8, NewBuffer = 16 };
    static std::atomic<U64> completion{}, errors{}, gpuNs{};
    struct {
        U64 abi, ok, completion, errors, gpuNs, maxBuffer, workingSet, unified, maxSamplers, flags, hostFlags;
        char name[64], err[128], cache[512];
    } init{};
    init.abi = 41;
    init.completion = uintptr_t(&completion);
    init.errors = uintptr_t(&errors);
    init.gpuNs = uintptr_t(&gpuNs);
    if (calls[Init](&init) || !init.ok)
        throw std::runtime_error(std::string("bridge init: ") + init.err);

    auto dxil = stockDXIL(original);
    struct {
        U64 kind, dxil, len, ok, handle, x, y, z, convertUs, buildUs;
        char err[256];
        U64 xbox, xboxLen;
        uint8_t hash[32];
    } pipeline{};
    static_assert(sizeof pipeline == 384);
    pipeline.dxil = uintptr_t(dxil.data());
    pipeline.len = dxil.size() * 4;
    pipeline.xbox = uintptr_t(original.data());
    pipeline.xboxLen = original.size();
    memcpy(pipeline.hash, hash, sizeof hash);
    if (calls[MakePipeline](&pipeline) || pipeline.ok != 1 || !pipeline.handle)
        throw std::runtime_error(std::string("bridge pipeline: ") + pipeline.err);
    if (pipeline.x != 64 || pipeline.y != 1 || pipeline.z != 1)
        throw std::runtime_error("unexpected stock threadgroup size");

    auto buffer = [&](size_t bytes) {
        struct {
            U64 len, ok, handle, gpu, cpu;
        } b{bytes, 0, 0, 0, 0};
        if (calls[NewBuffer](&b) || !b.ok || !b.cpu || !b.gpu || !b.handle)
            throw std::runtime_error("bridge buffer allocation failed");
        return b;
    };
    auto input = buffer(data.size_bytes()), output = buffer(initial.size_bytes()),
         heap = buffer(5 * sizeof(Entry));
    memcpy(reinterpret_cast<void *>(input.cpu), data.data(), input.len);
    auto entries = reinterpret_cast<Entry *>(heap.cpu) + roots[4] / 32;
    entries[0] = {input.gpu, 0, input.len};
    entries[1] = {output.gpu, 0, output.len - 256};
    constexpr U64 K_DISPATCH = 1;
    U64 stream[] = {K_DISPATCH | (12 << 16),
                    pipeline.handle,
                    heap.handle,
                    0,
                    uintptr_t(roots),
                    sizeof roots,
                    3,
                    1,
                    1,
                    pipeline.x,
                    pipeline.y,
                    pipeline.z};
    for (bool fallback : {false, true}) {
        // Exclude just the final padding word. Stock still has room for every actual store.
        if (fallback)
            entries[1].bytes -= 4;
        auto dst = reinterpret_cast<void *>(output.cpu);
        memcpy(dst, initial.data(), output.len);
        struct {
            U64 stream, words, ok, serial, bad;
        } submit{uintptr_t(stream), std::size(stream), 0, 0, 0};
        if (calls[Submit](&submit) || !submit.ok || !submit.serial)
            throw std::runtime_error("bridge submit failed at " + std::to_string(submit.bad));
        struct {
            U64 serial, timeoutMs, done;
        } wait{submit.serial, 10000, 0};
        if (calls[Wait](&wait) || wait.done < submit.serial || errors.load())
            throw std::runtime_error("bridge GPU error or timeout");
        if (memcmp(dst, expected.data(), output.len) ||
            memcmp(reinterpret_cast<void *>(input.cpu), data.data(), input.len))
            throw std::runtime_error(fallback ? "bridge stock mismatch" : "bridge native mismatch");
        // Both shaders produce the same bytes. Verify which one the bridge actually selected.
        flush();
        std::ifstream profile(report);
        auto route = name + (fallback ? "\twinmac:bounds" : "\tmartini") + "\t3x1x1\t64x1x1\t1\t";
        bool found = false;
        for (std::string row; std::getline(profile, row);)
            found |= row.starts_with(
                route + (std::string_view(getenv("WINMAC_METAL4_CMD") ?: "") == "1" ? "1\t" : "0\t"));
        if (!found)
            throw std::runtime_error("missing bridge route: " + route);
    }
    for (auto handle : {pipeline.handle, heap.handle, output.handle, input.handle})
        if (calls[Release](&handle))
            throw std::runtime_error("bridge release failed");
    puts("WinMac ABI 41 K_DISPATCH native and stock passed");
}

void test(const std::filesystem::path &containers, const char *path) {
    // WinMac uses the container name (BLAKE3) for profiling. Pin the payload independently.
    const std::string name = "d03e92d301ccb71e7a40d3c5d74d38b8c8d286684be2a89a0c1f6a6a965d1ec3";
    auto original = native::read(containers / name.substr(0, 2) / (name + ".bin"));
    if (native::digest(original) != "14fbdec23a3bde1c0b230ddda159f8633e2183ff5a2cd74ad22b079da153d45e")
        throw std::runtime_error("unexpected Xbox dispatch fixture");
    uint8_t hash[32];
    for (size_t i = 0; i < sizeof hash; ++i) {
        auto p = name.data() + 2 * i;
        std::from_chars(p, p + 2, hash[i], 16);
    }

    uint32_t roots[8]{};
    roots[4] = 3 * 32;
    auto k = native::compile(original, roots);
    constexpr unsigned lanes = 3 * 64, inBytes = lanes * 8, outBytes = lanes * 32;
    if (k.route != native::Route::Metal || k.isFlow() || k.image || k.d16Copy || k.columns || k.scatter ||
        k.r32Input || k.r32Output || k.tileFill || k.atomicBytes || k.threads != 64 || k.rows != 1 ||
        k.input != native::Binding{4, 0, 8} || k.output != native::Binding{4, 32, 32} ||
        !k.accepts(lanes, inBytes, outBytes))
        throw std::runtime_error("expected a raw dispatch-argument kernel");

    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    if (!queue)
        throw std::runtime_error("no Metal command queue");
    NSError *error = nil;
    auto library = [device newLibraryWithSource:@"#include <metal_stdlib>\n"
                                                 "kernel void stock(device uint *out [[buffer(1)]], "
                                                 "uint i [[thread_position_in_grid]]) { out[i] = 0; }"
                                        options:nil
                                          error:&error];
    auto function = [library newFunctionWithName:@"stock"];
    auto stock = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
    if (!stock)
        throw std::runtime_error(error ? error.localizedDescription.UTF8String : "missing stock function");

    auto make = [&](size_t bytes) {
        auto buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error("shared buffer allocation failed");
        return buffer;
    };
    auto input = make(inBytes), output = make(outBytes + 256), heap = make(5 * sizeof(Entry));
    auto entry = [&](native::Binding b) -> Entry & {
        return static_cast<Entry *>(heap.contents)[(roots[b.table] + b.offset) / 32];
    };
    auto &src = entry(k.input), &dst = entry(k.output);
    src = {input.gpuAddress, 0, inBytes};
    dst = {output.gpuAddress, 0, outBytes};

    std::mt19937 rng(42);
    std::vector<uint32_t> data(inBytes / 4), initial(output.length / 4);
    for (auto &word : data)
        word = rng();
    data[1] = 0;
    data[3] = UINT32_MAX;
    data[5] = 65;
    memcpy(input.contents, data.data(), inBytes);
    for (auto &word : initial)
        word = rng();
    auto expected = initial;
    for (unsigned i = 0; i < lanes; ++i) {
        expected[8 * i] = (data[2 * i + 1] + 63u) / 64;
        expected[8 * i + 1] = expected[8 * i + 2] = 1;
    }

    if (path)
        return bridge(path, name, original, hash, roots, data, initial, expected);
    martini_buffer(input, true);
    martini_buffer(output, true);
    auto groups = MTLSizeMake(lanes / k.threads, 1, 1), threads = MTLSizeMake(k.threads, 1, 1);
    auto run = [&](std::string label, bool accept, size_t length = sizeof roots) {
        memcpy(output.contents, initial.data(), output.length);
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:stock];
        [enc setBuffer:output offset:0 atIndex:1];
        auto retained = [NSMutableArray array];
        void *sample = nullptr;
        bool encoded = martini_dispatch(enc, stock, heap, roots, length, groups, threads, retained, &sample);
        [enc endEncoding];
        // Submit even on fallback: a rejected call must not have encoded any writes.
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(label + ": Metal submission failed");
        if (encoded != accept)
            throw std::runtime_error(label +
                                     (encoded ? ": unexpectedly accepted" : ": unexpectedly rejected"));
        const auto &reference = accept ? expected : initial;
        if (memcmp(output.contents, reference.data(), output.length) ||
            memcmp(input.contents, data.data(), inBytes))
            throw std::runtime_error(label + ": buffer mismatch");
        if (sample)
            martini_timing(sample, (cb.GPUEndTime - cb.GPUStartTime) * 1e9);
        return sample;
    };

    run("unknown pipeline", false);
    martini_pipeline(stock, original.data(), original.size(), hash);
    auto direct = run("direct", true);
    run("short roots", false, k.input.table * sizeof(uint32_t));
    roots[4] += 1;
    run("misaligned table", false);
    roots[4] -= 1;
    dst.gpuAddress += 2;
    run("misaligned view", false);
    dst.gpuAddress -= 2;
    dst.bytes -= 4;
    run("short output view", false);
    dst.bytes += 4;
    src.gpuAddress = output.gpuAddress;
    run("aliased views", false);
    src.gpuAddress = input.gpuAddress;
    run("reused pipeline", true);
    martini_buffer(input, false);
    run("unregistered input", false);
    martini_buffer(output, false);

    auto indirect = martini_indirect(stock, threads, 2);
    if (!direct || !indirect || direct == indirect)
        throw std::runtime_error("missing or indistinguishable direct and indirect samples");
    martini_timing(indirect, 0);
    martini_timing(indirect, -1);
    martini_timing(indirect, NAN);
    martini_timing(indirect, INFINITY);
    martini_timing(indirect, 1234);
    martini_flush();
    std::ifstream profile(getenv("MARTINI_PROFILE"));
    bool found = false;
    for (std::string row; std::getline(profile, row);)
        found |= row == name + "\twinmac:indirect\t0x0x0\t64x1x1\t2\t1\t1234\t1\t1234";
    if (!found)
        throw std::runtime_error("missing indirect dispatch count or timing in profile");
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2 && argc != 3) {
            fprintf(stderr, "usage: %s <shader-containers> [winmac_metal.so]\n", argv[0]);
            return 2;
        }
        if (setenv("MARTINI_PROFILE", ".build/live-test.tsv", 1)) {
            perror("MARTINI_PROFILE");
            return 1;
        }
        try {
            test(argv[1], argv[2]);
            if (argc == 2)
                puts("live raw dispatch, fallback guards and profiling passed");
        } catch (const std::exception &e) {
            fprintf(stderr, "live: %s\n", e.what());
            return 1;
        }
    }
}
