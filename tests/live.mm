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

namespace native {
Kernel lowerFlow(const ShaderIR &, std::span<const uint32_t>);
}

namespace {
struct Entry {
    uint64_t gpuAddress, view, bytes;
};
static_assert(sizeof(Entry) == 24);

extern "C" bool winmac_fallback(const uint8_t *, size_t, void *, bool (*)(void *, const uint8_t *, size_t));

// The translator emits standalone DXIL. WinMac's converter takes its root signature
// from the container, unlike replay.mm which sets it on the converter directly.
std::vector<uint32_t> stockDXIL(std::span<const uint8_t> original, bool typed = false) {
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
    constexpr uint32_t rawRoot[] = {0x30535452, 48, 2, 1, 24, 0, 0, 0xc00, 1, 0, 36, 0, 0, 8};
    // Typed D16 also declares the per-view stride SRV at t255, space 1.
    constexpr uint32_t typedRoot[] = {0x30535452, 72, 2, 2,  24, 0, 0, 0xc00, 1, 0,
                                      48,         3,  0, 60, 0,  0, 8, 255,   1, 0};
    const std::span<const uint32_t> root =
        typed ? std::span<const uint32_t>(typedRoot) : std::span<const uint32_t>(rawRoot);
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

const std::string zeroName = "6a04b371a8e268536803c5935e56aafebd35d671528a393e3fa27d9249cf8a32";

void decodeHash(const std::string &name, uint8_t (&hash)[32]) {
    for (size_t i = 0; i < sizeof hash; ++i) {
        auto first = name.data() + 2 * i;
        std::from_chars(first, first + 2, hash[i], 16);
    }
}

void bridge(const std::filesystem::path &containers, const char *path, const std::string &name,
            std::span<const uint8_t> original, const uint8_t (&hash)[32], const uint32_t (&roots)[8],
            std::span<const uint32_t> data, std::span<const uint32_t> initial,
            std::span<const uint32_t> expected) {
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
    enum { Init = 0, Release = 5, MakePipeline = 6, Submit = 7, Wait = 8, BufferView = 15, NewBuffer = 16 };
    static std::atomic<U64> completion{}, errors{}, gpuNs{};
    struct {
        U64 abi, ok, completion, errors, gpuNs, maxBuffer, workingSet, unified, maxSamplers, flags, hostFlags;
        char name[64], err[128], cache[512];
    } init{};
    init.abi = 42;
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
    auto submitAndCheck = [&](std::span<U64> batch, const std::string &route, unsigned samples = 1,
                              unsigned empty = 0) {
        struct {
            U64 stream, words, ok, serial, bad;
        } submit{uintptr_t(batch.data()), batch.size(), 0, 0, 0};
        if (calls[Submit](&submit) || !submit.ok || !submit.serial)
            throw std::runtime_error("bridge submit failed at " + std::to_string(submit.bad));
        struct {
            U64 serial, timeoutMs, done;
        } wait{submit.serial, 10000, 0};
        if (calls[Wait](&wait) || wait.done < submit.serial || errors.load())
            throw std::runtime_error("bridge GPU error or timeout");
        flush();
        std::ifstream profile(report);
        bool found = false;
        for (std::string row; std::getline(profile, row);) {
            if (!row.starts_with(route))
                continue;
            // A GPU-clamped empty batch can have identical timestamps. Invalid
            // intervals are discarded; nonempty batches must still resolve.
            if (std::string_view(getenv("WINMAC_METAL4_CMD") ?: "") == "1") {
                for (unsigned n = samples - empty; n <= samples; ++n)
                    found |= row.starts_with(route + std::to_string(n) + "\t");
            } else
                found |= row.starts_with(route + "0\t");
        }
        if (!found)
            throw std::runtime_error("missing bridge route: " + route);
    };
    for (bool fallback : {false, true}) {
        // Exclude just the final padding word. Stock still has room for every actual store.
        if (fallback)
            entries[1].bytes -= 4;
        auto dst = reinterpret_cast<void *>(output.cpu);
        memcpy(dst, initial.data(), output.len);
        submitAndCheck(stream, name + (fallback ? "\twinmac:bounds" : "\tmartini") + "\t3x1x1\t64x1x1\t1\t");
        if (memcmp(dst, expected.data(), output.len) ||
            memcmp(reinterpret_cast<void *>(input.cpu), data.data(), input.len))
            throw std::runtime_error(fallback ? "bridge stock mismatch" : "bridge native mismatch");
    }
    // Two pairs in one command buffer must both resolve. Keep writes independent
    // so the test is also valid when dispatches can overlap.
    entries[1].bytes += 4;
    auto pairedOutput = buffer(output.len), alternate = buffer(heap.len);
    memcpy(reinterpret_cast<void *>(output.cpu), initial.data(), output.len);
    memcpy(reinterpret_cast<void *>(pairedOutput.cpu), initial.data(), pairedOutput.len);
    auto other = reinterpret_cast<Entry *>(alternate.cpu) + roots[4] / 32;
    other[0] = entries[0];
    other[1] = {pairedOutput.gpu, 0, entries[1].bytes};
    std::vector<U64> pair(std::begin(stream), std::end(stream));
    pair.insert(pair.end(), std::begin(stream), std::end(stream));
    pair[std::size(stream) + 2] = alternate.handle;
    submitAndCheck(pair, name + "\tmartini\t3x1x1\t64x1x1\t3\t", 3);
    for (auto handle : {output.cpu, pairedOutput.cpu})
        if (memcmp(reinterpret_cast<void *>(handle), expected.data(), output.len))
            throw std::runtime_error("paired Metal dispatch mismatch");
    if (calls[Release](&pipeline.handle))
        throw std::runtime_error("raw pipeline release failed");

    const std::string quadName = "9146291b38ea9ce1a9eb99f73eeb4e32903b1deee20171e75e0fcb2a68d51903";
    auto quad = native::read(containers / "91" / (quadName + ".bin"));
    dxil = stockDXIL(quad);
    pipeline = {};
    pipeline.dxil = uintptr_t(dxil.data());
    pipeline.len = dxil.size() * 4;
    pipeline.xbox = uintptr_t(quad.data());
    pipeline.xboxLen = quad.size();
    decodeHash(quadName, pipeline.hash);
    if (calls[MakePipeline](&pipeline) || pipeline.ok != 1 || !pipeline.handle || pipeline.x != 64 ||
        pipeline.y != 1 || pipeline.z != 1)
        throw std::runtime_error(std::string("indirect bridge pipeline: ") + pipeline.err);

    constexpr U64 copy = 3 | (6 << 16), indirect = 21 | (17 << 16);
    uint32_t quadRoots[8] = {0, 0, 0, 0, roots[4], 16};
    struct Arguments {
        uint32_t count, padding[3], records[3][4];
    };
    auto args = buffer(sizeof(Arguments));
    unsigned dispatches = 0, batches = 0, empty = 0;
    auto checkIndirect = [&](uint32_t groups, bool counted) {
        // Only record 1 runs in the counted case. Record 2 would overwrite the untouched tail.
        const Arguments seed{2, {}, {{counted ? 0u : groups, 1, 1, 0}, {groups, 1, 1, 0}, {3, 1, 1, 0}}};
        const unsigned records = counted ? 3 : 1;
        dispatches += records;
        empty += !groups;
        ++batches;
        auto reference = std::vector<uint32_t>(initial.begin(), initial.end());
        constexpr uint32_t value[] = {0, 1, 1, 0};
        for (unsigned lane = 0; lane < groups * 64; ++lane)
            std::copy_n(value, 4, reference.begin() + 4 + lane * 4);
        for (bool fallback : {false, true}) {
            auto dst = fallback ? pairedOutput : output;
            // The raw UAV starts after a guard quad. Shorten only unused space for stock.
            entries[0] = {dst.gpu + 16, 0, dst.len - 32 - (fallback ? 4 : 0)};
            memcpy(reinterpret_cast<void *>(dst.cpu), initial.data(), dst.len);
            memcpy(reinterpret_cast<void *>(input.cpu + 64), &seed, sizeof seed);
            // A CPU peek would see one record of one group, even for the zero dispatch.
            std::fill_n(reinterpret_cast<uint32_t *>(args.cpu), sizeof seed / 4, 1u);
            U64 packet[] = {copy,
                            input.handle,
                            64,
                            args.handle,
                            0,
                            sizeof seed,
                            indirect,
                            2,
                            args.handle,
                            offsetof(Arguments, records),
                            sizeof seed.records[0],
                            records,
                            counted ? args.handle : 0,
                            0,
                            65535,
                            pipeline.handle,
                            heap.handle,
                            0,
                            uintptr_t(quadRoots),
                            sizeof quadRoots,
                            pipeline.x,
                            pipeline.y,
                            pipeline.z};
            auto route = quadName + (fallback ? "\twinmac:indirect" : "\tmartini") + "\t0x0x0\t64x1x1\t";
            submitAndCheck(packet, route + std::to_string(dispatches) + "\t", batches, empty);
            if (memcmp(reinterpret_cast<void *>(dst.cpu), reference.data(), dst.len) ||
                memcmp(reinterpret_cast<void *>(args.cpu), &seed, sizeof seed))
                throw std::runtime_error("indirect bridge mismatch: " + route + std::to_string(batches));
        }
    };
    checkIndirect(2, false);
    checkIndirect(0, false);
    checkIndirect(2, true);
    for (auto handle : {args.handle, pairedOutput.handle, alternate.handle, pipeline.handle})
        if (calls[Release](&handle))
            throw std::runtime_error("indirect bridge release failed");

    auto zero = native::read(containers / zeroName.substr(0, 2) / (zeroName + ".bin"));
    dxil = stockDXIL(zero, true);
    pipeline = {};
    pipeline.dxil = uintptr_t(dxil.data());
    pipeline.len = dxil.size() * 4;
    pipeline.xbox = uintptr_t(zero.data());
    pipeline.xboxLen = zero.size();
    decodeHash(zeroName, pipeline.hash);
    if (calls[MakePipeline](&pipeline) || pipeline.ok != 1 || !pipeline.handle)
        throw std::runtime_error(std::string("typed bridge pipeline: ") + pipeline.err);
    struct {
        U64 buffer, offset, width, format, bytes, ok, handle, id;
    } view{output.handle, 256, 256, MTLPixelFormatRGBA16Uint, 8, 0, 0, 0};
    if (calls[BufferView](&view) || !view.ok || !view.id)
        throw std::runtime_error("typed bridge view");
    uint32_t zeroRoots[10] = {0, 0, 0, 0, roots[4], 3, 67, 0, uint32_t(input.gpu), uint32_t(input.gpu >> 32)};
    reinterpret_cast<uint32_t *>(input.cpu)[roots[4] / 32] = 0x80000008u;
    stream[5] = sizeof zeroRoots;
    stream[1] = pipeline.handle;
    stream[4] = uintptr_t(zeroRoots);
    entries[0] = {output.gpu + view.offset, view.id, view.width * view.bytes};
    auto reference = std::vector<uint32_t>(initial.begin(), initial.end());
    std::fill_n(reference.begin() + view.offset / 4 + 12, 134, 0u);
    // Shrink the descriptor bounds without changing any accessed bytes. The
    // original typed texture stays usable, but Martini must reject the mismatch.
    for (bool fallback : {false, true}) {
        if (fallback)
            entries[0].bytes -= 8;
        auto dst = reinterpret_cast<void *>(output.cpu);
        memcpy(dst, initial.data(), output.len);
        submitAndCheck(stream,
                       zeroName + (fallback ? "\twinmac:typed-view" : "\tmartini") + "\t3x1x1\t64x1x1\t1\t");
        if (memcmp(dst, reference.data(), output.len))
            throw std::runtime_error(fallback ? "typed stock mismatch" : "typed native mismatch");
    }
    // A GPU copy at the head of the stream replaces the old, still valid
    // destination. Stock must use that new view, not the CPU-visible old one.
    auto second = view;
    second.offset = 2304;
    second.ok = second.id = second.handle = 0;
    if (calls[BufferView](&second) || !second.ok || !second.id)
        throw std::runtime_error("replacement bridge view");
    entries[0].bytes += 8;
    Entry replacement{output.gpu + second.offset, second.id, second.width * second.bytes};
    memcpy(reinterpret_cast<void *>(input.cpu + 64), &replacement, sizeof replacement);
    std::vector<U64> batch{copy, input.handle, 64, heap.handle, roots[4] / 32 * sizeof(Entry), sizeof(Entry)};
    stream[6] = 2;
    batch.insert(batch.end(), std::begin(stream), std::end(stream));
    reference.assign(initial.begin(), initial.end());
    std::fill_n(reference.begin() + second.offset / 4 + 12, 134, 0u);
    memcpy(reinterpret_cast<void *>(output.cpu), initial.data(), output.len);
    submitAndCheck(batch, zeroName + "\twinmac:typed-view\t2x1x1\t64x1x1\t1\t");
    if (memcmp(reinterpret_cast<void *>(output.cpu), reference.data(), output.len))
        throw std::runtime_error("GPU descriptor replacement mismatch");
    if (calls[Release](&pipeline.handle))
        throw std::runtime_error("typed zero pipeline release failed");

    const std::string copyName = "7dfd9a07e164f0119b807c5f75c64c5c02e244b1d06bc13fa1c7a02c759bb7a8";
    auto bytes = native::read(containers / "7d" / (copyName + ".bin"));
    dxil = stockDXIL(bytes, true);
    pipeline = {};
    pipeline.dxil = uintptr_t(dxil.data());
    pipeline.len = dxil.size() * 4;
    pipeline.xbox = uintptr_t(bytes.data());
    pipeline.xboxLen = bytes.size();
    decodeHash(copyName, pipeline.hash);
    if (calls[MakePipeline](&pipeline) || pipeline.ok != 1 || !pipeline.handle || pipeline.x != 64 ||
        pipeline.y != 1 || pipeline.z != 1)
        throw std::runtime_error(std::string("D16 copy pipeline: ") + pipeline.err);

    // Reuse the second RGBA16Uint output view. Both UAVs have nonzero FirstElement.
    auto source = buffer(data.size_bytes()), cbv = buffer(512);
    memcpy(reinterpret_cast<void *>(source.cpu), data.data(), data.size_bytes());
    decltype(view) srcView{source.handle, 256, 144, MTLPixelFormatRGBA16Uint, 8, 0, 0, 0};
    if (calls[BufferView](&srcView) || !srcView.ok || !srcView.id || !srcView.handle)
        throw std::runtime_error("D16 copy source view");
    const auto base = roots[4] / 32;
    auto copyHeap = buffer((base + 3) * sizeof(Entry));
    auto descriptors = reinterpret_cast<Entry *>(copyHeap.cpu) + base;
    descriptors[0] = {output.gpu + second.offset, second.id, second.width * second.bytes};
    descriptors[1] = {source.gpu + srcView.offset, srcView.id, srcView.width * srcView.bytes};
    descriptors[2] = {cbv.gpu + 256, 0, 256};
    auto strides = reinterpret_cast<uint32_t *>(input.cpu);
    strides[base] = strides[base + 1] = 0x80000008u;
    // Eight constants followed by the full 64-bit stride SRV, even though only root 4 is used.
    uint32_t copyRoots[] = {0, 0, 0, 0, roots[4], 0, 0, 0, uint32_t(input.gpu), uint32_t(input.gpu >> 32)};
    static_assert(std::size(copyRoots) == 10);
    stream[1] = pipeline.handle;
    stream[2] = copyHeap.handle;
    stream[4] = uintptr_t(copyRoots);
    stream[5] = sizeof copyRoots;
    stream[6] = 2;
    // K_COPY produces the parameters, not a descriptor. A stale CPU snapshot would copy nothing.
    constexpr uint32_t params[] = {12, 28, 265, 0};
    memcpy(reinterpret_cast<void *>(input.cpu + 64), params, sizeof params);
    batch = {copy, input.handle, 64, cbv.handle, 256, sizeof params};
    batch.insert(batch.end(), std::begin(stream), std::end(stream));
    reference.assign(initial.begin(), initial.end());
    // 4*x < 265 activates 67 lanes, each transferring a full eight-byte element.
    std::copy_n(data.begin() + srcView.offset / 4 + 2 * 7, 2 * 67,
                reference.begin() + second.offset / 4 + 2 * 3);
    auto copyCheck = [&](bool fallback, unsigned samples) {
        descriptors[1].bytes = srcView.width * srcView.bytes - (fallback ? 8 : 0);
        memset(reinterpret_cast<void *>(cbv.cpu), 0, cbv.len);
        memcpy(reinterpret_cast<void *>(output.cpu), initial.data(), output.len);
        submitAndCheck(batch,
                       copyName + (fallback ? "\twinmac:typed-view" : "\tmartini") + "\t2x1x1\t64x1x1\t" +
                           std::to_string(samples) + "\t",
                       samples);
        if (memcmp(reinterpret_cast<void *>(output.cpu), reference.data(), output.len) ||
            memcmp(reinterpret_cast<void *>(source.cpu), data.data(), data.size_bytes()))
            throw std::runtime_error(std::string("D16 copy mismatch: ") + (fallback ? "stock " : "native ") +
                                     std::to_string(samples));
    };
    for (bool fallback : {true, false}) {
        copyCheck(fallback, 1);
        if (memcmp(reinterpret_cast<void *>(cbv.cpu + 256), params, sizeof params))
            throw std::runtime_error("D16 copy parameters mismatch");
    }
    // Distinguish the typed view boundary from the backing allocation. The
    // first unavailable element is still safely inside the source buffer.
    constexpr uint32_t tail[] = {4, 4 * (144 - 1), 8, 0};
    memcpy(reinterpret_cast<void *>(input.cpu + 64), tail, sizeof tail);
    reference.assign(initial.begin(), initial.end());
    std::copy_n(data.begin() + srcView.offset / 4 + 2 * 143, 2, reference.begin() + second.offset / 4 + 2);
    std::fill_n(reference.begin() + second.offset / 4 + 4, 2, 0u);
    for (bool fallback : {true, false})
        copyCheck(fallback, 2);
    if (martini_aggressive()) {
        // Both views in the title may point at exactly the same texture. Keep
        // the GPU-authored read and write ranges disjoint inside that view.
        constexpr uint32_t within[] = {4, 4 * 112, 256, 0};
        memcpy(reinterpret_cast<void *>(input.cpu + 64), within, sizeof within);
        reference.assign(initial.begin(), initial.end());
        std::copy_n(initial.begin() + second.offset / 4 + 224, 128,
                    reference.begin() + second.offset / 4 + 2);
        descriptors[1] = descriptors[0];
        for (bool fallback : {true, false}) {
            descriptors[1].bytes = descriptors[0].bytes - (fallback ? 8 : 0);
            memset(reinterpret_cast<void *>(cbv.cpu), 0, cbv.len);
            memcpy(reinterpret_cast<void *>(output.cpu), initial.data(), output.len);
            submitAndCheck(
                batch, copyName + (fallback ? "\twinmac:typed-view" : "\tmartini") + "\t2x1x1\t64x1x1\t3\t",
                3);
            if (memcmp(reinterpret_cast<void *>(output.cpu), reference.data(), output.len))
                throw std::runtime_error("shared D16 view mismatch");
        }
        // The separate-view pipeline must still be cached and correctly bound.
        descriptors[1] = {source.gpu + srcView.offset, srcView.id, srcView.width * srcView.bytes};
        std::copy_n(data.begin() + srcView.offset / 4 + 224, 64, reference.begin() + second.offset / 4 + 2);
        std::fill_n(reference.begin() + second.offset / 4 + 66, 64, 0u);
        copyCheck(false, 4);
    }
    for (auto handle : {srcView.handle, source.handle, cbv.handle, copyHeap.handle, second.handle,
                        view.handle, pipeline.handle, heap.handle, output.handle, input.handle})
        if (calls[Release](&handle))
            throw std::runtime_error("bridge release failed");
    puts("WinMac ABI 42 K_DISPATCH and K_INDIRECT native and stock passed");
}

void typedZero(const std::filesystem::path &containers, id<MTLDevice> device, id<MTLCommandQueue> queue,
               id<MTLComputePipelineState> stock) {
    const auto &name = zeroName;
    auto original = native::read(containers / name.substr(0, 2) / (name + ".bin"));
    uint8_t hash[32];
    decodeHash(name, hash);
    martini_pipeline(stock, original.data(), original.size(), hash);
    auto output = [device newBufferWithLength:2048 options:MTLResourceStorageModeShared];
    auto heap = [device newBufferWithLength:sizeof(Entry) options:MTLResourceStorageModeShared];
    auto view = [&](MTLPixelFormat format, MTLTextureUsage usage) {
        auto d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:format
                                                                        width:128
                                                              resourceOptions:MTLResourceStorageModeShared
                                                                        usage:usage];
        auto t = [output newTextureWithDescriptor:d offset:256 bytesPerRow:1024];
        if (!t)
            throw std::runtime_error("typed test view creation failed");
        return t;
    };
    auto texture = view(MTLPixelFormatRGBA16Uint, MTLTextureUsageShaderWrite);
    auto wrong = view(MTLPixelFormatRGBA16Float, MTLTextureUsageShaderWrite);
    auto readOnly = view(MTLPixelFormatRGBA16Uint, MTLTextureUsageShaderRead);
    auto &dst = *static_cast<Entry *>(heap.contents);
    dst = {output.gpuAddress + 256, texture.gpuResourceID._impl, 1024};
    uint32_t roots[] = {0, 0, 0, 0, 0, 3, 67};
    auto check = [&](bool expected, size_t groups = 2) {
        std::vector<uint8_t> reference(output.length, 0xa5);
        memcpy(output.contents, reference.data(), output.length);
        auto cb = [queue commandBuffer];
        auto encoder = [cb computeCommandEncoder];
        auto retain = [NSMutableArray array];
        bool ran = martini_dispatch(encoder, stock, heap, roots, sizeof roots, MTLSizeMake(groups, 1, 1),
                                    MTLSizeMake(64, 1, 1), retain, nullptr, nullptr);
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (expected)
            std::fill_n(reference.begin() + 256 + roots[5] * 16, 8 * std::min(groups * 64, size_t(roots[6])),
                        0);
        if (ran != expected || cb.status != MTLCommandBufferStatusCompleted ||
            memcmp(output.contents, reference.data(), output.length))
            throw std::runtime_error("live D16 typed guard or padding failure");
    };
    martini_buffer(output, true);
    check(false); // No registered typed view.
    for (auto t : {wrong, readOnly}) {
        martini_view(t, true);
        dst.view = t.gpuResourceID._impl;
        check(false);
        martini_view(t, false);
    }
    martini_view(texture, true);
    dst.view = texture.gpuResourceID._impl;
    check(true);
    check(true, 1);
    dst.gpuAddress += 16;
    check(false);
    dst.gpuAddress -= 16;
    dst.bytes -= 8;
    check(false);
    dst.bytes += 8;
    roots[5] = UINT32_MAX;
    check(false);
    roots[5] = 3;
    martini_view(texture, false);
    check(false); // The heap still contains a released ID.
    martini_buffer(output, false);
}

// Isolate a residual mask within one basic block. The first store observes
// the merged register; the second must not touch inactive lanes at all.
void guardedFlow(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using Atom = native::Condition::Atom;
    native::ShaderIR ir;
    ir.inputs = {{256, 1}};
    ir.conditions = {{Atom::Constant, 0, 0, 0, true},
                     {Atom::Constant, UINT64_MAX, 1, 1, true},
                     {Atom::Lane, 3, 0, 1, false}};
    ir.opcodes = {"v_mov_b32", "v_cmp_gt_u32", "v_lshlrev_b32", "buffer_store_dword"};
    ir.blocks.resize(1);
    auto &sites = ir.blocks.front().instructions;
    sites = {{0, {}, {{257, 2}}, 1},           {1, {{256, 1}}, {{106, 3}}, 1},
             {0, {{257, 2}}, {{257, 4}}, 2},   {2, {{256, 1}}, {{258, 5}}, 1},
             {3, {{258, 5}, {257, 4}}, {}, 1}, {3, {{258, 5}, {257, 4}}, {}, 2}};
    constexpr uint64_t literal = 1ull << 32;
    ir.operations = {{"compute_flow", {}, {}, 32, 0, 1, 1, 0, UINT32_MAX, UINT32_MAX, 0},
                     {"local", {1}, {}, 0, 0, 0, 0, 0, UINT32_MAX, UINT32_MAX, 0},
                     {"v_mov_b32", {2}, {literal | 17}, 1, 0, 0, 0, 0, 0, 0, 0},
                     {"v_cmp_gt_u32", {3}, {literal | 13, 1}, 2, 0, 0, 0, 0, 0, 1, 0},
                     {"v_mov_b32", {4}, {literal | 99}, 1, 0, 0, 0, 0, 0, 2, 0},
                     {"v_lshlrev_b32", {5}, {literal | 2, 1}, 2, 0, 0, 0, 0, 0, 3, 0},
                     {"buffer_store_dword", {}, {5, 4}, 1, 0, 0, 1, 0, 0, 4, 0},
                     {"buffer_store_dword", {}, {5, 4}, 1, 0, 32, 1, 0, 0, 5, 0}};
    if (!ir.validSSA() || !ir.validSites())
        throw std::runtime_error("invalid masked flow fixture");
    auto k = native::lowerFlow(ir, {});
    if (!k.isFlow() || k.flow.size() != 2 || k.flow[0].laneStride)
        throw std::runtime_error("masked flow must not receive the live affine proof");
    sites[2].reads.clear();
    if (ir.validSites() || native::lowerFlow(ir, {}).isFlow())
        throw std::runtime_error("masked write accepted without old register");
    sites[2].reads = {{257, 2}};
    sites[1].guard = 2; // The comparison cannot supply its own guard.
    if (ir.validSites())
        throw std::runtime_error("self-guarded comparison accepted");
    sites[1].guard = 1;
    ir.conditions[2].argument = 5; // Not defined until after the first use of the guard.
    if (native::lowerFlow(ir, {}).isFlow())
        throw std::runtime_error("late guard definition accepted");
    auto pipeline = native::compileMetal(device, k.source);
    auto cb = [queue commandBuffer];
    auto encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:pipeline.state];
    std::array<id<MTLBuffer>, 2> buffers;
    for (size_t i = 0; i < 2; ++i) {
        auto b = [device newBufferWithLength:128 options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("missing masked flow buffer");
        memset(b.contents, 0xa5, b.length);
        buffers[i] = b;
        [encoder setBuffer:b offset:0 atIndex:i];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [encoder endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("masked flow dispatch failed");
    for (size_t i = 0; i < 2; ++i)
        for (size_t lane = 0; lane < 32; ++lane)
            if (static_cast<const uint32_t *>(buffers[i].contents)[lane] != (lane < 13 ? 99u
                                                                             : i       ? 0xa5a5a5a5u
                                                                                       : 17u))
                throw std::runtime_error("disabled lane changed an output or lost its old value");
}

// Each 32-byte row holds four merged VGPRs, a conditional lane marker and padding.
void guardedLoad(id<MTLDevice> device, id<MTLCommandQueue> queue, uint32_t width) {
    using Atom = native::Condition::Atom;
    constexpr uint64_t literal = 1ull << 32;
    constexpr uint32_t sentinel = 0xcafe1000u;
    native::ShaderIR ir;
    ir.inputs = {{256, 1}};
    ir.conditions = {{Atom::Constant, 0, 0, 0, true},
                     {Atom::Constant, UINT64_MAX, 1, 1, true},
                     {Atom::Lane, 3, 0, 1, false},
                     {Atom::Lane, 4, 0, 1, false},
                     {Atom::Lane, 3, 0, 3, false}};
    native::Record load{{}, {}, {2}, width, 0, 0, 1, 0, 0, 7, 0};
    snprintf(load.name, sizeof load.name, "buffer_load_dwordx%u", width);
    ir.opcodes = {"v_lshlrev_b32", "v_cmp_gt_u32",         "v_mov_b32",
                  load.name,       "buffer_store_dwordx4", "buffer_store_dword"};
    ir.blocks.resize(1);
    auto &sites = ir.blocks.front().instructions;
    // The second comparison (17 > lane) would also pass for lanes 0..6 without its guard.
    sites = {{0, {{256, 1}}, {{257, 2}}, 1}, {1, {{256, 1}}, {{106, 3}}, 1}, {1, {{256, 1}}, {{106, 4}}, 2}};
    ir.operations = {{"compute_flow", {}, {}, 32, 0, 1, 1, 0, UINT32_MAX, UINT32_MAX, 0},
                     {"local", {1}, {}, 0, 0, 0, 0, 0, UINT32_MAX, UINT32_MAX, 0},
                     {"v_lshlrev_b32", {2}, {literal | 5, 1}, 2, 0, 0, 0, 0, 0, 0, 0},
                     {"v_cmp_gt_u32", {3}, {1, literal | 6}, 2, 0, 0, 0, 0, 0, 1, 0},
                     {"v_cmp_gt_u32", {4}, {literal | 17, 1}, 2, 0, 0, 0, 0, 0, 2, 0}};
    native::Instruction read{3, {{257, 2}}, {}, 2}, write{4, {{257, 2}}, {}, 1};
    native::Record store{"buffer_store_dwordx4", {}, {2}, 4, 0, 32, 1, 0, 0, 8, 0};
    for (uint32_t j = 0; j < 4; ++j) {
        native::RegisterValue old{258 + j, 5 + 2 * j}, next{old.reg, old.value + 1};
        sites.push_back({2, {}, {old}, 1});
        ir.operations.push_back(
            {"v_mov_b32", {old.value}, {literal | (sentinel + j)}, 1, 0, 0, 0, 0, 0, 3 + j, 0});
        if (j < width) {
            read.reads.push_back(old);
            read.writes.push_back(next);
            load.dst[j] = next.value;
        }
        write.reads.push_back(j < width ? next : old);
        store.src[1 + j] = write.reads.back().value;
    }
    sites.insert(sites.end(), {read, write, {5, {{257, 2}, {256, 1}}, {}, 4}});
    ir.operations.insert(ir.operations.end(),
                         {load, store, {"buffer_store_dword", {}, {2, 1}, 1, 0, 32, 1, 16, 0, 9, 0}});
    if (!ir.validSSA() || !ir.validSites())
        throw std::runtime_error("invalid guarded load fixture");
    auto k = native::lowerFlow(ir, {});
    if (!k.isFlow() || k.flow.size() != 2 || k.boundedSource.empty())
        throw std::runtime_error("missing bounded guarded load");
    sites[load.index].reads.pop_back(); // Keep the address and all but the last old VGPR.
    if (!ir.validSSA() || ir.validSites() || native::lowerFlow(ir, {}).isFlow())
        throw std::runtime_error("guarded load accepted without its last old VGPR");

    // Lane 21 can read only the first width-1 words. Lane 31 can store just two.
    const uint32_t bytes[] = {21 * 32 + 4 * (width - 1), 31 * 32 + 8};
    uint32_t data[32][8], expected[32][8];
    memset(expected, 0xa5, sizeof expected);
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned j = 0; j < 8; ++j)
            data[lane][j] = 0x81000000u + lane * 8 + j;
        for (unsigned j = 0; j < (lane == 31 ? 2u : 4u); ++j) {
            bool enabled = lane > 6 && j < width;
            bool inBounds = lane < 21 || (lane == 21 && j < width - 1);
            expected[lane][j] = enabled ? (inBounds ? data[lane][j] : 0u) : sentinel + j;
        }
        if (lane > 6 && lane < 17)
            expected[lane][4] = lane;
    }
    auto input = [device newBufferWithBytes:data length:sizeof data options:MTLResourceStorageModeShared];
    auto output = [device newBufferWithLength:sizeof expected options:MTLResourceStorageModeShared];
    if (!input || !output)
        throw std::runtime_error("guarded load allocation failed");
    memset(output.contents, 0xa5, output.length);
    auto pipeline = native::compileMetal(device, k.boundedSource);
    auto cb = [queue commandBuffer];
    auto encoder = [cb computeCommandEncoder];
    [encoder setComputePipelineState:pipeline.state];
    [encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:1];
    [encoder setBytes:bytes length:sizeof bytes atIndex:7];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [encoder endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || memcmp(input.contents, data, sizeof data) ||
        memcmp(output.contents, expected, sizeof expected))
        throw std::runtime_error(ir.opcodes[3] + ": guarded load, marker or padding mismatch");
}

void rawFlow(const std::filesystem::path &containers, id<MTLDevice> device, id<MTLCommandQueue> queue,
             id<MTLComputePipelineState> stock) {
    const std::string name = "6a00f3f2f3518924d4edaf0fd90998cde96bbc521b7efbf618a8d63eb44f81e3";
    auto original = native::read(containers / name.substr(0, 2) / (name + ".bin"));
    uint8_t hash[32];
    decodeHash(name, hash);
    martini_pipeline(stock, original.data(), original.size(), hash);
    uint32_t roots[8]{};
    roots[5] = 32;
    auto heap = [device newBufferWithLength:4 * sizeof(Entry) options:MTLResourceStorageModeShared];
    auto entries = static_cast<Entry *>(heap.contents) + 1;
    std::array<id<MTLBuffer>, 3> buffers;
    for (size_t i = 0; i < 3; ++i) {
        auto b = [device newBufferWithLength:1280 options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("flow buffer allocation failed");
        buffers[i] = b;
        martini_buffer(b, true);
        entries[i] = {b.gpuAddress + 16, 0, i == 1 ? 44u : 1004u};
    }
    auto check = [&](bool expected) {
        for (auto buffer : buffers)
            memset(buffer.contents, 0xa5, buffer.length);
        auto cb = [queue commandBuffer];
        auto encoder = [cb computeCommandEncoder];
        auto retain = [NSMutableArray array];
        bool ran = martini_dispatch(encoder, stock, heap, roots, sizeof roots, MTLSizeMake(1, 1, 1),
                                    MTLSizeMake(32, 1, 1), retain, nullptr, nullptr);
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (ran != expected || cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("wrong live flow route");
        for (size_t i = 0; i < 3; ++i) {
            std::vector<uint32_t> reference(320, 0xa5a5a5a5u);
            for (size_t j = 0; expected && j < 3; ++j) {
                auto offset = entries[j].gpuAddress - buffers[i].gpuAddress;
                if (offset >= buffers[i].length)
                    continue;
                for (size_t x = 0; x < (j == 1 ? 2 : 32); ++x) {
                    size_t first = offset / 4 + x * 8;
                    reference.at(first) = 0;
                    reference.at(first + 1) = reference.at(first + 2) = 1;
                }
            }
            if (memcmp(reference.data(), buffers[i].contents, buffers[i].length))
                throw std::runtime_error("flow store or padding mismatch");
        }
    };
    check(true);
    entries[1].bytes--;
    check(false);
    entries[1].bytes++;
    entries[2].gpuAddress = entries[0].gpuAddress;
    check(false);
    entries[2].gpuAddress = buffers[2].gpuAddress + 16;
    check(true);
    // Real free-roam layout: two output descriptors in one backing allocation.
    entries[2].bytes = 1024;
    entries[1] = {entries[2].gpuAddress + 1024, 0, 64};
    check(true);
    entries[1].gpuAddress -= 4;
    check(false); // The overlap is in padding; full descriptors must still be disjoint.
    for (auto buffer : buffers)
        martini_buffer(buffer, false);
}

void boundFlow(const std::filesystem::path &containers, id<MTLDevice> device, id<MTLCommandQueue> queue,
               id<MTLComputePipelineState> stock) {
    auto publish = [&](const std::string &name) {
        auto original = native::read(containers / name.substr(0, 2) / (name + ".bin"));
        uint8_t hash[32];
        decodeHash(name, hash);
        martini_pipeline(stock, original.data(), original.size(), hash);
    };
    auto make = [&](size_t bytes) {
        auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("flow resource allocation failed");
        return b;
    };
    uint32_t roots[8] = {0, 0, 0, 0, 32, 96};
    auto heap = make(10 * sizeof(Entry)), cbv = make(512);
    auto entries = static_cast<Entry *>(heap.contents);
    std::array<uint32_t, 128> params;
    params.fill(0xccccccccu);
    martini_buffer(cbv, true);
    auto dispatch = [&](const char *label, MTLSize groups, MTLSize threads, bool expected) {
        memcpy(cbv.contents, params.data(), cbv.length);
        auto cb = [queue commandBuffer];
        auto encoder = [cb computeCommandEncoder];
        auto retain = [NSMutableArray array];
        bool ran = martini_dispatch(encoder, stock, heap, roots, sizeof roots, groups, threads, retain,
                                    nullptr, nullptr);
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (ran != expected || cb.status != MTLCommandBufferStatusCompleted ||
            memcmp(cbv.contents, params.data(), cbv.length))
            throw std::runtime_error(std::string(label) + ": flow route, submission or CBV mismatch");
    };

    // user[4]: each 16x16 group fills one tile with the CBV word at byte 52.
    publish("862232eb24a1ccfdf50be045abf17d1f14252ce1136f156b3c565f0866a51515");
    auto image = entries + roots[4] / 32;
    image[1] = {cbv.gpuAddress + 256, 0, 256};
    constexpr size_t width = 53, height = 37;
    auto makeImage = [&](MTLPixelFormat format) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                       width:width
                                                                      height:height
                                                                   mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderWrite;
        auto t = [device newTextureWithDescriptor:desc];
        if (!t.gpuResourceID._impl)
            throw std::runtime_error("missing flow image");
        image[0] = {0, t.gpuResourceID._impl, 0};
        martini_image(t, true);
        return t;
    };
    auto target = makeImage(MTLPixelFormatR32Uint);
    auto &fill = params[(256 + 52) / 4];
    auto checkImage = [&](const char *label, bool expected, MTLSize groups,
                          MTLSize threads = MTLSizeMake(16, 16, 1)) {
        uint32_t pixels[height][width];
        memset(pixels, 0xa5, sizeof pixels);
        auto region = MTLRegionMake2D(0, 0, width, height);
        [target replaceRegion:region mipmapLevel:0 withBytes:pixels bytesPerRow:sizeof pixels[0]];
        dispatch(label, groups, threads, expected);
        [target getBytes:pixels bytesPerRow:sizeof pixels[0] fromRegion:region mipmapLevel:0];
        for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < width; ++x) {
                bool written = expected && x < groups.width * 16 && y < groups.height * 16;
                if (pixels[y][x] != (written ? fill : 0xa5a5a5a5u))
                    throw std::runtime_error(std::string(label) + ": flow pixel mismatch");
            }
    };
    fill = 0xffc12345u;
    checkImage("partial coverage", true, MTLSizeMake(3, 2, 1));
    fill = 0x81234567u;
    checkImage("past right edge", true, MTLSizeMake(4, 2, 1));
    checkImage("past bottom edge", true, MTLSizeMake(2, 3, 1));
    checkImage("wrong group shape", false, MTLSizeMake(3, 2, 1), MTLSizeMake(32, 8, 1));
    martini_image(target, false);
    checkImage("released image ID", false, MTLSizeMake(3, 2, 1));
    target = makeImage(MTLPixelFormatR32Float);
    checkImage("wrong image format", false, MTLSizeMake(3, 2, 1));
    martini_image(target, false);

    // user[5]: six typed UAVs and one CBV. Counts at +48 govern UAVs 0, 2, 5, 1;
    // only lane zero clears UAVs 3 and 4. Bound UAV 1 by its view and UAV 2 by the grid.
    publish("6f3102255ddcda6360aff9822c970f85b632f4f349b914dff2d9a70f5ecd451d");
    auto outputs = entries + roots[5] / 32;
    outputs[6] = image[1];
    constexpr uint32_t counts[] = {73, 133, 31, 91};
    std::copy_n(counts, 4, params.begin() + (256 + 48) / 4);
    constexpr size_t widths[] = {128, 64, 192, 64, 64, 128}, cleared[] = {73, 64, 128, 1, 1, 31};
    std::array<id<MTLTexture>, 6> views;
    for (size_t i = 0; i < views.size(); ++i) {
        auto b = make(1280);
        auto d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                        width:widths[i]
                                                              resourceOptions:MTLResourceStorageModeShared
                                                                        usage:MTLTextureUsageShaderWrite];
        auto t = [b newTextureWithDescriptor:d offset:256 bytesPerRow:widths[i] * 4];
        if (!t.gpuResourceID._impl)
            throw std::runtime_error("missing flow buffer view");
        views[i] = t;
        martini_buffer(b, true);
        martini_view(t, true);
        outputs[i] = {b.gpuAddress + 256, t.gpuResourceID._impl, widths[i] * 4};
    }
    for (bool valid : {true, false}) {
        if (!valid)
            outputs[1].bytes -= 4; // Last Metal buffer slot no longer matches the registered view.
        for (auto t : views)
            memset(t.buffer.contents, 0xa5, t.buffer.length);
        dispatch(valid ? "seven slots" : "wrong view size", MTLSizeMake(2, 1, 1), MTLSizeMake(64, 1, 1),
                 valid);
        for (size_t i = 0; i < views.size(); ++i) {
            auto b = views[i].buffer;
            std::vector<uint8_t> reference(b.length, 0xa5);
            if (valid)
                std::fill_n(reference.begin() + 256, cleared[i] * 4, 0);
            if (memcmp(reference.data(), b.contents, b.length))
                throw std::runtime_error("flow buffer or guard mismatch at UAV " + std::to_string(i));
        }
    }
    for (auto t : views) {
        martini_view(t, false);
        martini_buffer(t.buffer, false);
    }
    martini_buffer(cbv, false);
}

void fullscreen(const std::filesystem::path &containers, id<MTLDevice> device, id<MTLCommandQueue> queue) {
    // A real title pair. The stock test PSO draws nothing, so a missing
    // replacement or an accidental clear cannot produce the reference pixels.
    const std::string vs = "189fa41b285c31aceae30272a3759bb7ef46dd33cee70fee3b58ac5d3f1e1e1e";
    const std::string ps = "82ba4eb84558220fa9b6e020d53041aba68a1c111d9168b6be3ce8cf370aa6bd";
    NSError *error = nil;
    auto lib =
        [device newLibraryWithSource:@"#include <metal_stdlib>\nvertex float4 stock() { return float4(0); }"
                             options:nil
                               error:&error];
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"stock"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
    auto stock = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!stock)
        throw std::runtime_error(error.localizedDescription.UTF8String ?: "missing stock vertex");
    auto publish = [&](uint64_t kind, bool blend) {
        auto vertex = native::read(containers / "18" / (vs + ".bin"));
        auto pixel = native::read(containers / "82" / (ps + ".bin"));
        MartiniShader v{vertex.data(), vertex.size(), {}}, f{pixel.data(), pixel.size(), {}};
        decodeHash(vs, v.hash);
        decodeHash(ps, f.hash);
        uint64_t colors[8] = {MTLPixelFormatR32Float};
        uint64_t masks[8] = {(uint64_t(MTLColorWriteMaskRed) << 27) | uint64_t(blend)};
        martini_graphics(stock, kind, &v, &f, colors, masks, 0, 0, 1, 0, MTLPrimitiveTopologyClassTriangle, 0,
                         false);
    };
    auto draw = [&](bool noCull = true) { return martini_draw(stock, 14, 1, 0, 3, 1, true, noCull, false); };
    publish(1, true);
    if (draw())
        throw std::runtime_error("unexpected native blend");
    publish(1, false);
    auto native = draw();
    if (!native || native == stock || native != draw() || draw(false) ||
        martini_draw(stock, 14, 5, 0, 3, 1, true, true, true))
        throw std::runtime_error("fullscreen route or cache mismatch");
    auto texture = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                      width:16
                                                                     height:16
                                                                  mipmapped:NO];
    texture.usage = MTLTextureUsageRenderTarget;
    texture.storageMode = MTLStorageModeShared;
    auto target = [device newTextureWithDescriptor:texture];
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0, 0, 0);
    auto cb = [queue commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:pass];
    [enc setRenderPipelineState:native];
    [enc setScissorRect:MTLScissorRect{2, 4, 8, 6}];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (!target || cb.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("fullscreen GPU error");
    uint32_t pixels[16][16]{};
    [target getBytes:pixels
         bytesPerRow:sizeof pixels[0]
          fromRegion:MTLRegionMake2D(0, 0, 16, 16)
         mipmapLevel:0];
    for (unsigned y = 0; y < 16; ++y)
        for (unsigned x = 0; x < 16; ++x)
            if (pixels[y][x] != ((x >= 2 && x < 10 && y >= 4 && y < 10) ? 0x3f800000u : 0x3e800000u))
                throw std::runtime_error("fullscreen rendered bits mismatch");
    martini_flush();
    std::ifstream decisions(std::string(getenv("MARTINI_PROFILE")) + ".decisions.tsv");
    std::string report((std::istreambuf_iterator<char>(decisions)), {});
    for (const auto &id : {"vertex\t" + vs, "pixel\t" + ps})
        for (auto suffix : {"\tmartini\tfullscreen\t2\n", "\twinmac\tcull\t1\n", "\twinmac\tindirect\t5\n",
                            "\twinmac\tblend\t1\n"})
            if (!report.contains(id + suffix))
                throw std::runtime_error("missing graphics decision: " + id + suffix);
    puts("native fullscreen pixels, scissor and rejection counts passed");
}

void test(const std::filesystem::path &containers, const char *path) {
    // WinMac uses the container name (BLAKE3) for profiling. Pin the payload independently.
    const std::string name = "d03e92d301ccb71e7a40d3c5d74d38b8c8d286684be2a89a0c1f6a6a965d1ec3";
    auto original = native::read(containers / name.substr(0, 2) / (name + ".bin"));
    if (native::digest(original) != "14fbdec23a3bde1c0b230ddda159f8633e2183ff5a2cd74ad22b079da153d45e")
        throw std::runtime_error("unexpected Xbox dispatch fixture");
    uint8_t hash[32];
    decodeHash(name, hash);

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
        return bridge(containers, path, name, original, hash, roots, data, initial, expected);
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
        bool encoded =
            martini_dispatch(enc, stock, heap, roots, length, groups, threads, retained, &sample, nullptr);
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
    typedZero(containers, device, queue, stock);
    rawFlow(containers, device, queue, stock);
    guardedFlow(device, queue);
    if (martini_aggressive()) {
        for (uint32_t width : {2u, 3u, 4u})
            guardedLoad(device, queue, width);
        boundFlow(containers, device, queue, stock);
        fullscreen(containers, device, queue);
    }
    if (!direct || !indirect || direct == indirect)
        throw std::runtime_error("missing or indistinguishable direct and indirect samples");
    martini_timing(indirect, 0);
    martini_timing(indirect, -1);
    martini_timing(indirect, NAN);
    martini_timing(indirect, INFINITY);
    martini_timing(indirect, 1234);
    martini_interval("mid", 0, 1, NAN, 2);
    martini_interval("mid", 6, 5, 1, 2);
    martini_interval("mid", 1, 2, 1, 1);
    martini_interval("submit", 100, 200, 0.000000300, 0.000000400);
    martini_flush();
    std::ifstream commands(std::string(getenv("MARTINI_PROFILE")) + ".commands.tsv");
    std::string line;
    if (!std::getline(commands, line) || line != "kind\tentry_ns\tcommit_ns\tstart_ns\tend_ns" ||
        !std::getline(commands, line) || line != "submit\t100\t200\t300\t400" || std::getline(commands, line))
        throw std::runtime_error("invalid command timeline");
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
        if (setenv("MARTINI_PROFILE", ".build/live-test.tsv", 1) ||
            setenv("MARTINI_TIMELINE", argc == 2 ? "1" : "0", 1)) {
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
