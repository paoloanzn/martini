#include "archive.h"
#include "compiler.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <metal_irconverter/metal_irconverter.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Bytes = std::vector<uint8_t>;
namespace fs = std::filesystem;

// Audited straight-line programs only. Bindings, address ranges and the
// reference expressions below apply to these exact DXBC payloads, not filenames.
enum class Op { FillPair, FillFirst, FillQuad, Dispatch };
struct Recipe {
    const char *prefix;
    const char *digest;
    const char *container, *originalDigest;
    Op op;
    unsigned threads, stride;
};
constexpr Recipe recipes[] = {
    {"8264fa75", "bcdc2551d6022a141f58bed98f6ad96fc4e0ce95fa078a57dca72b0f3f2f4755",
     "0f0b95cf52ddeb266d32cd7f91ead0713c2f4003813d0230a5ea8b8f82b52319",
     "0507a09e85293c6064daeb4e63c2031d5a2c06cf967d8554c0d10082dade282f", Op::FillPair, 64, 2},
    {"ad8b7c5b", "a141d8834bfcf420656abd20b2e896bd20e8408c4d44e37a8914a3c0d7857c03",
     "e4918eaa6752a8a04ce834bcf8ffda8c3bad60520e4054ebad7963775bfd15a5",
     "e5faefabfe58dcaf012d631eabaf837f98de9ccb06b6d589d306b783e2a1303c", Op::FillFirst, 32, 2},
    {"9853581a", "5cd426e6db09c75aa567b8be7324b4b1f840c63bca48ddead64eec9dcf749f48",
     "9146291b38ea9ce1a9eb99f73eeb4e32903b1deee20171e75e0fcb2a68d51903",
     "3be4277983981cfd5b4fdd05505cf44e3a91b7149be735fc2f0243e4cb212926", Op::FillQuad, 64, 4},
    {"96ebd0e8", "13ee23d71fb541c45c2c44c39fd5f577c6067f127096ab0483495de83401afca",
     "d03e92d301ccb71e7a40d3c5d74d38b8c8d286684be2a89a0c1f6a6a965d1ec3",
     "14fbdec23a3bde1c0b230ddda159f8633e2183ff5a2cd74ad22b079da153d45e", Op::Dispatch, 64, 8}};
using native::digest;
Bytes read(const fs::path &path, const Recipe &r) {
    std::ifstream input(path, std::ios::binary);
    uint32_t header[3];
    if (!input.read(reinterpret_cast<char *>(header), 12) || memcmp(header, "VSH2", 4) || header[1] != 7 ||
        header[2] > 4096)
        throw std::runtime_error("invalid compute record");
    Bytes b(header[2]);
    if (!input.read(reinterpret_cast<char *>(b.data()), b.size()))
        throw std::runtime_error("truncated compute record");
    if (digest(b) != r.digest)
        throw std::runtime_error("unrecognized shader payload; refusing dispatch");
    return b;
}
Pipeline pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSString *name) {
    auto f = [lib newFunctionWithName:name];
    if (!f)
        throw std::runtime_error("missing entry point");
    NSError *error = nil;
    auto state = [device newComputePipelineStateWithFunction:f error:&error];
    if (!state)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return state;
}
template <auto destroy, class T> auto own(T *p) {
    if (!p)
        throw std::runtime_error("Metal Shader Converter failed");
    return std::unique_ptr<T, decltype(destroy)>(p, destroy);
}
Pipeline convert(id<MTLDevice> device, const Bytes &dxbc, IRGPUFamily family) {
    auto compiler = own<IRCompilerDestroy>(IRCompilerCreate());
    IRRootParameter1 constants{};
    constants.ParameterType = IRRootParameterType32BitConstants;
    constants.Constants = {0, 0, 8};
    IRVersionedRootSignatureDescriptor desc{.version = IRRootSignatureVersion_1_1};
    constexpr auto heaps =
        IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed | IRRootSignatureFlagSamplerHeapDirectlyIndexed;
    desc.desc_1_1 = {1, &constants, 0, nullptr, static_cast<IRRootSignatureFlags>(heaps)};
    auto root = own<IRRootSignatureDestroy>(IRRootSignatureCreateFromDescriptor(&desc, nullptr));
    IRCompilerSetGlobalRootSignature(compiler.get(), root.get());
    IRCompilerSetMinimumGPUFamily(compiler.get(), family);
    auto in = own<IRObjectDestroy>(IRObjectCreateFromDXIL(dxbc.data(), dxbc.size(), IRBytecodeOwnershipNone));
    auto out = own<IRObjectDestroy>(IRCompilerAllocCompileAndLink(compiler.get(), "main", in.get(), nullptr));
    auto binary = own<IRMetalLibBinaryDestroy>(IRMetalLibBinaryCreate());
    if (!IRObjectGetMetalLibBinary(out.get(), IRShaderStageCompute, binary.get()))
        throw std::runtime_error("no compute library");
    NSError *err = nil;
    auto lib = [device newLibraryWithData:IRMetalLibGetBytecodeData(binary.get()) error:&err];
    if (!lib)
        throw std::runtime_error(err.localizedDescription.UTF8String);
    return pipeline(device, lib, @"main");
}
double quantile(std::vector<double> v, unsigned percent = 50) {
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) * percent / 100];
}
using Times = std::vector<double>;
struct Savings {
    double median, low, high;
    bool reliable() const { return median > 3 && low > 0; }
};
Savings paired(const Times &baseline, const Times &candidate) {
    Times savings;
    for (size_t i = 0; i < baseline.size(); ++i)
        savings.push_back(100 * (1 - candidate[i] / baseline[i]));
    return {quantile(savings), quantile(savings, 10), quantile(savings, 90)};
}
void run(id<MTLDevice> device, const Recipe &r, const Bytes &bytes, const fs::path &containers,
         unsigned samples) {
    auto original =
        native::read(containers / std::string(r.container, 2) / (std::string(r.container) + ".bin"));
    if (digest(original) != r.originalDigest)
        throw std::runtime_error("unexpected Xbox program");
    uint32_t constants[8] = {};
    if (r.op == Op::FillQuad)
        constants[5] = 16;
    auto kernel = native::compile(original, constants);
    native::Binding input{}, output{4, 0, r.stride * 4};
    if (r.op == Op::FillFirst)
        output = {5, 64, 8};
    if (r.op == Op::Dispatch) {
        input = {4, 0, 8};
        output.offset = 32;
    }
    if (kernel.route != native::Route::Metal || kernel.threads != r.threads || kernel.input != input ||
        kernel.output != output)
        throw std::runtime_error("unsupported native binding contract");
    auto compiled = native::compileMetal(device, kernel.source);
    struct Variant {
        Pipeline state;
        unsigned threads;
    };
    const std::array<Variant, 5> base = {{{convert(device, bytes, IRGPUFamilyApple10), r.threads},
                                          {convert(device, bytes, IRGPUFamilyApple11), r.threads},
                                          {compiled.state, r.threads},
                                          {compiled.state, 128},
                                          {compiled.state, 256}}};
    if (compiled.state.threadExecutionWidth != 32 ||
        compiled.state.maxTotalThreadsPerThreadgroup < base.back().threads)
        throw std::runtime_error("unsupported native group geometry");
    auto queue = [device newCommandQueue];
    if (!queue)
        throw std::runtime_error("no command queue");
    for (unsigned count : {4096u, 262144u, 1048576u}) {
        @autoreleasepool {
            auto make = [&](size_t n) {
                auto buffer = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
                if (!buffer)
                    throw std::runtime_error("allocation failed");
                return buffer;
            };
            Buffer in = make(count * 8), out = make(count * r.stride * 4 + 256);
            auto *data = static_cast<uint32_t *>(in.contents);
            std::mt19937 rng(count);
            for (unsigned i = 0; i < 2 * count; ++i)
                data[i] = rng();
            data[1] = 0;
            data[3] = UINT32_MAX;
            data[5] = 65;
            // Randomize every untouched word, including the fourth word of
            // each dispatch record and the trailing 256-byte canary.
            std::vector<uint32_t> initial(out.length / 4);
            for (auto &word : initial)
                word = rng();
            auto expected = initial;
            for (unsigned i = 0; i < count; ++i) {
                auto *p = &expected[i * r.stride];
                switch (r.op) {
                case Op::FillPair:
                    p[0] = 65535;
                    p[1] = 0;
                    break;
                case Op::FillFirst:
                    p[0] = 0x7f7fffff;
                    break;
                case Op::FillQuad:
                    p[0] = p[3] = 0;
                    p[1] = p[2] = 1;
                    break;
                case Op::Dispatch:
                    p[0] = (data[2 * i + 1] + 63u) / 64;
                    p[1] = p[2] = 1;
                    break;
                }
            }
            struct Descriptor {
                uint64_t address, texture, length;
            };
            Descriptor heap[3]{};
            for (auto &d : heap)
                d = {out.gpuAddress, 0, count * r.stride * 4};
            if (r.op == Op::Dispatch)
                heap[0] = {in.gpuAddress, 0, in.length};
            if (in == out || !kernel.accepts(count, in.length, out.length - 256))
                throw std::runtime_error("unsafe native launch");
            std::vector<Variant> variants(base.begin(), base.end());
            native::Compiled preserved{};
            // Fresh shared allocation, fully initialized before any dispatch,
            // with no aliases or observers until the command buffer completes.
            memcpy(out.contents, initial.data(), out.length);
            if (r.op == Op::Dispatch &&
                kernel.acceptsPreserved(count, in.length, out.length - 256, out.gpuAddress, true)) {
                preserved = native::compileMetal(device, kernel.preservedSource);
                if (preserved.state && preserved.state.threadExecutionWidth == 32 &&
                    preserved.state.maxTotalThreadsPerThreadgroup >= 64)
                    variants.push_back({preserved.state, 64});
            }
            auto measure = [&](unsigned variant, unsigned repeats) {
                @autoreleasepool {
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:variants[variant].state];
                    if (variant >= 2) {
                        [enc setBuffer:in offset:0 atIndex:0];
                        [enc setBuffer:out offset:0 atIndex:1];
                    } else {
                        [enc setBytes:heap length:sizeof heap atIndex:0];
                        [enc setBytes:constants length:sizeof constants atIndex:2];
                        [enc useResource:out usage:MTLResourceUsageWrite];
                        if (r.op == Op::Dispatch)
                            [enc useResource:in usage:MTLResourceUsageRead];
                    }
                    for (unsigned n = 0; n < repeats; ++n)
                        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(variants[variant].threads, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                        throw std::runtime_error("dispatch failed");
                    return 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / repeats;
                }
            };
            for (unsigned k = 0; k < variants.size(); ++k) {
                if (k)
                    memcpy(out.contents, initial.data(), out.length);
                measure(k, 1);
                if (memcmp(out.contents, expected.data(), out.length))
                    throw std::runtime_error(std::string(r.prefix) + " mismatch at variant " +
                                             std::to_string(k));
            }
            const unsigned repeats = count < 65536 ? 64 : 4;
            std::vector<Times> times(variants.size());
            for (unsigned i = 0; i < samples + 5; ++i) {
                // Rotate both the first variant and direction each round.
                for (unsigned j = 0; j < variants.size(); ++j) {
                    unsigned k = (i / 2 + (i % 2 ? variants.size() - 1 - j : j)) % variants.size();
                    double t = measure(k, repeats);
                    if (i >= 5)
                        times[k].push_back(t);
                }
            }
            unsigned direct = 2;
            for (unsigned k = 3; k < base.size(); ++k)
                if (paired(times[0], times[k]).median > paired(times[0], times[direct]).median)
                    direct = k;
            // Use fresh AB/BA pairs for each comparison. A preserved store must
            // independently beat the selected direct geometry and Apple10.
            auto confirm = [&](unsigned baseline, unsigned candidate) {
                Times reference, trial;
                for (unsigned i = 0; i < samples; ++i) {
                    if (i % 2)
                        trial.push_back(measure(candidate, repeats));
                    reference.push_back(measure(baseline, repeats));
                    if (!(i % 2))
                        trial.push_back(measure(candidate, repeats));
                }
                struct Result {
                    Savings gain;
                    double baselineUs, candidateUs;
                };
                return Result{paired(reference, trial), quantile(reference), quantile(trial)};
            };
            printf("%s %7u lanes Apple10 %.2f Apple11 %.2f native[%u,128,256] %.2f %.2f %.2f us; ", r.prefix,
                   count, quantile(times[0]), quantile(times[1]), r.threads, quantile(times[2]),
                   quantile(times[3]), quantile(times[4]));
            unsigned best = direct;
            Savings directGain{};
            constexpr unsigned wide = base.size();
            if (variants.size() > wide) {
                auto vsDirect = confirm(direct, wide);
                directGain = vsDirect.gain;
                printf("preserved[64] %.2f us vs direct[%u] %.2f -> %.2f us %+.1f%% [%+.1f,%+.1f]; ",
                       quantile(times[wide]), variants[direct].threads, vsDirect.baselineUs,
                       vsDirect.candidateUs, vsDirect.gain.median, vsDirect.gain.low, vsDirect.gain.high);
                if (paired(times[direct], times[wide]).reliable() && vsDirect.gain.reliable() &&
                    paired(times[0], times[wide]).reliable())
                    best = wide;
            }
            auto result = confirm(0, best);
            if (best == wide && !result.gain.reliable()) {
                best = direct;
                result = confirm(0, direct);
            }
            const auto &gain = result.gain;
            bool promote = samples >= 9 && paired(times[0], times[best]).reliable() && gain.reliable();
            const char *kind = best == wide ? "preserved" : "direct";
            printf("confirm %s[%u]: %+.1f%% [%+.1f,%+.1f] %s\n", kind, variants[best].threads, gain.median,
                   gain.low, gain.high, promote ? "native" : "fallback");
            // Results are offline decisions, scoped to this source, hardware,
            // exact input pair and dispatch size. Never patch WinMac's cache.
            if (samples >= 9) {
                const auto &sourcePath = best == wide ? preserved.path : compiled.path;
                auto path = sourcePath + "-" + r.originalDigest + "-" + r.digest + "-" +
                            std::to_string(count) + ".json";
                NSMutableDictionary *record = [@{
                    @"lanes" : @(count),
                    @"samples" : @(samples),
                    @"route" : promote ? @"native" : @"fallback",
                    @"sourcePath" : @(sourcePath.c_str()),
                    @"variant" : @(kind),
                    @"guard" : best == wide ? @"acceptsPreserved:initialized-readable-exclusive" : @"accepts",
                    @"threads" : @(promote ? variants[best].threads : r.threads),
                    @"candidate" : @(variants[best].threads),
                    @"medianPercent" : @(gain.median),
                    @"p10" : @(gain.low),
                    @"p90" : @(gain.high),
                    @"apple10Us" : @(result.baselineUs),
                    @"nativeUs" : @(result.candidateUs)
                } mutableCopy];
                if (best == wide) {
                    record[@"directSourcePath"] = @(compiled.path.c_str());
                    record[@"directThreads"] = @(variants[direct].threads);
                    record[@"vsDirectMedianPercent"] = @(directGain.median);
                    record[@"vsDirectP10"] = @(directGain.low);
                    record[@"vsDirectP90"] = @(directGain.high);
                }
                NSData *json = [NSJSONSerialization dataWithJSONObject:record
                                                               options:NSJSONWritingPrettyPrinted
                                                                 error:nil];
                if (![json writeToFile:@(path.c_str()) atomically:YES])
                    throw std::runtime_error("failed to save tuning result");
            }
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 4)
            throw std::runtime_error("usage: replay CACHE SAMPLES CONTAINERS");
        int n = std::stoi(argv[2]);
        if (n < 3 || n > 501)
            throw std::runtime_error("expected 3..501 samples");
        auto device = MTLCreateSystemDefaultDevice();
        if (![device supportsFamily:MTLGPUFamilyApple11])
            throw std::runtime_error("requires Apple 11");
        for (auto &r : recipes) {
            fs::path file;
            for (auto &entry : fs::recursive_directory_iterator(argv[1])) {
                const auto &p = entry.path();
                if ((p.parent_path().filename().string() + p.filename().string()).starts_with(r.prefix)) {
                    if (!file.empty())
                        throw std::runtime_error("ambiguous cache entry");
                    file = p;
                }
            }
            if (file.empty())
                throw std::runtime_error(std::string("missing cache entry ") + r.prefix);
            run(device, r, read(file, r), argv[3], n);
        }
        return 0;
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
