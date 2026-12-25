#include "archive.h"
#include "native.h"
#include <algorithm>
#include <iostream>
#include <objc/runtime.h>
#include <random>

namespace {
using Device = id<MTLDevice>;
// Diagnostic getters only. Check availability and the complete Objective-C
// calling convention before invoking any undocumented selector.
template <typename T> void query(Device d, const char *name) {
    SEL sel = sel_registerName(name);
    Method method = class_getInstanceMethod(object_getClass(d), sel);
    if (!method || method_getNumberOfArguments(method) != 2)
        return;
    char type[32];
    method_getReturnType(method, type, sizeof type);
    if (strcmp(type, @encode(T)))
        return;
    @try {
        auto fn = reinterpret_cast<T (*)(id, SEL)>(method_getImplementation(method));
        std::cout << name << "=" << +fn(d, sel) << "\n";
    } @catch (NSException *) {
        printf("%s unavailable\n", name);
    }
}
struct Fixture {
    const char *path, *sha;
    unsigned stride;
};
constexpr Fixture fixtures[] = {
    {"61/61d8a116e56938ed8c5b8c96020280d2b1ffcd1be24877d4cdef537b20a45b19.bin",
     "adee9d4dd42d31895db40c5c103a7e5583f5f28127f60a18d4cfcd0e6f925285", 0},
    {"3e/3e7c51f5a390d0f025ea1c401b1f85f5343b7d619d78323ac035b87acabfc942.bin",
     "693fbad72ddaea236ec05e3a686f0bd5e74d6a845ec7aecd3147601dd714db94", 8},
    {"0b/0b55f84463e59abd8b5997c96e87c555bfe592171410c10c3fd976b989dc14ef.bin",
     "74ecaec5604bab502289f61af3bad616dbde84c7b92676c993ba38984d308f50", 1},
    {"05/05e074ad67e0d6d6464755000d45e1644191732fb2f2764dacc34497c816fdbf.bin",
     "5ca07c5fef8dc0d540bd06588e6b326008e70114e179c7d77e36ee26dee287ca", 1},
    {"d6/d6c823b136947b108c05c6a0411fda89c9c468437f55df8c4a6353279e5dced6.bin",
     "38b8f37cdb1e7bd553b930cfbfcea5be0978906091f3d1f8ff67bce3459f1353", 12},
    {"28/28153514665eb0adecb35a8a45fd3ec27d8439cad217b3708db0618b44f91812.bin",
     "2e3b959a0a0296c95bef47b177f9ffe3c3edf2959d4a484cbbd31738b6b76a9a", 4},
    {"36/362753554f3ad60b6afa7869bd10b01455ca99281385a62a7da482249f38f07f.bin",
     "da9fdb8e588f06820ccc9e7f7a130181409528c22602adad6faa7f97fd604aa7", 2},
    {"98/9854c48c240515f73b3ec0876e9c4a12495011ae85daedbaa423e7e1a607d95b.bin",
     "bd95648a1345a7b7037641878117bb02a71b660003c5a5d916f9006fa7d19265", 8},
    {"e0/e060e18427b8cf338a0dd9df35b59782bde4917cf15ec87da737a075d53d6549.bin",
     "91370169eed32f25bf385dabe80afe5b662187c86115a18b7468c6a1c7a9553c", 1},
    {"1e/1e2975e51218868a769565b736a03e599a3e1ed7d64bb412a9bd23039dd0d416.bin",
     "faac5e5ee0e5e12494c2cf93ea3b69a31a63c4a2a8613ebe76676ba84f0f7283", 2},
    {"9f/9f1f02d6a35cd506b53faf314ee7848100a4a28ebdba611ed7543c7a641d7c45.bin",
     "ebf6a068462badbf24e40d2f17ae562ffd134ed723633147597ee2be76747622", 1},
};
// CPU expressions derived independently from the audited GFX10 operations.
void reference(unsigned test, unsigned i, unsigned limit, const uint32_t *src, const uint32_t *params,
               uint32_t *dst) {
    switch (test) {
    case 0:
        if (i < limit)
            dst[3] += src[i];
        break;
    case 1:
    case 7:
        if (i < (test == 1 ? 2 : 8)) {
            dst[0] = test == 1 ? 0 : src[i];
            dst[1] = dst[2] = 1;
        }
        break;
    case 2:
        if (i < params[0])
            dst[0] = src[i];
        break;
    case 3:
        if (i < params[13] * params[14])
            dst[0] = 0;
        break;
    case 4:
        if (i < params[11])
            std::fill_n(dst, 4, 0u);
        break;
    case 5:
        if (i < 120) {
            dst[0] = params[2] * params[4] * params[5];
            std::fill_n(dst + 1, 3, 0u);
        }
        break;
    case 6:
        if (i < params[12]) {
            dst[0] = 0;
            dst[1] = 3840;
        }
        break;
    case 8:
        if (i < 8)
            dst[0] = 0;
        break;
    case 9:
        if (i < params[0])
            std::copy_n(src + 2 * i, 2, dst);
        break;
    default:
        throw std::runtime_error("unknown case");
    }
}
void run(Device device, id<MTLCommandQueue> queue, const std::filesystem::path &root, unsigned test,
         unsigned count, unsigned limit, unsigned samples) {
    auto f = fixtures[test];
    auto bytes = native::read(root / f.path);
    if (native::digest(bytes) != f.sha)
        throw std::runtime_error("unknown Xbox payload");
    uint32_t roots[9] = {0, 0, 0, 0, 0, limit, 3, 0, 4};
    auto make = [&](size_t size) {
        auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("allocation failed");
        return b;
    };
    auto in = make(count * 8), out = make(count * f.stride * 4 + 256), params = make(256);
    auto src = static_cast<uint32_t *>(in.contents), u = static_cast<uint32_t *>(params.contents);
    std::mt19937 rng(count);
    for (unsigned j = 0; j < count * 2; ++j)
        src[j] = rng();
    for (unsigned j = 0; j < 64; ++j)
        u[j] = rng();
    u[0] = u[11] = u[12] = u[13] = limit;
    u[14] = 1;
    if (test == 10) {
        u[2] = limit;
        for (unsigned i = 0; i < count; ++i)
            src[i * 2] = (i * 73 + 29) % count;
    }
    std::vector<uint32_t> expected(out.length / 4, 0xa5a5a5a5);
    for (unsigned i = 0; i < count; ++i)
        if (test == 10) {
            if (i < limit)
                expected[src[2 * i]] = src[2 * i + 1];
        } else
            reference(test, i, limit, src, u, expected.data() + i * f.stride);
    std::vector<native::Compiled> variants;
    for (auto mode : {native::Reduction::Direct, native::Reduction::SIMD, native::Reduction::Group}) {
        if (test && mode != native::Reduction::Direct)
            break;
        auto k = native::compile(bytes, roots, mode);
        if (test == 10) {
            auto valid = [&] {
                return k.acceptsScatter(count, {src, count * 2}, out.length - 256, params.length);
            };
            if (!valid() || k.accepts(count, in.length, out.length, params.length))
                throw std::runtime_error("invalid scatter contract");
            auto first = src[0];
            src[0] = src[2];
            if (valid())
                throw std::runtime_error("duplicate destination");
            src[0] = count;
            if (valid())
                throw std::runtime_error("destination overrun");
            src[0] = first;
            if (!valid())
                throw std::runtime_error("snapshot changed");
        } else if (!k.guarded || !k.accepts(count, in.length, test ? out.length - 256 : 16, params.length) ||
                   (test == 0 && k.atomicBytes != 16) || (test && k.output.step != 4 * f.stride))
            throw std::runtime_error(std::string("unexpected contract: ") + f.path);
        auto p = native::compileMetal(device, k.source);
        if (mode != native::Reduction::Direct && p.state.threadExecutionWidth != 32)
            break;
        if (p.state.maxTotalThreadsPerThreadgroup < k.threads)
            throw std::runtime_error("group too large");
        variants.push_back(p);
    }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *)) {
        if (!test && samples && variants.size() == 3) {
            auto k = native::compile(bytes, roots);
            auto lib = [device newLibraryWithSource:@(k.source.c_str()) options:nil error:nil];
            auto desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = [lib newFunctionWithName:@"specialized"];
            desc.contentionRelief = MTLContentionReliefNone;
            auto p = [device newComputePipelineStateWithDescriptor:desc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:nil];
            if (p && p.maxTotalThreadsPerThreadgroup >= k.threads)
                variants.push_back({p, {}, false});
        }
    }
#endif
    auto launch = [&](unsigned variant, unsigned group, unsigned repeats) {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:variants[variant].state];
            [e setBuffer:in offset:0 atIndex:0];
            [e setBuffer:out offset:0 atIndex:1];
            [e setBuffer:params offset:0 atIndex:2];
            for (unsigned n = 0; n < repeats; ++n)
                [e dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                throw std::runtime_error("dispatch error");
            return 1e6 * (cb.GPUEndTime - cb.GPUStartTime) / repeats;
        }
    };
    auto original = native::compile(bytes, roots).threads;
    for (unsigned group : {original, 256u}) {
        if (group != original && (test || !samples))
            continue;
        if (std::any_of(variants.begin(), variants.end(),
                        [&](auto &v) { return group > v.state.maxTotalThreadsPerThreadgroup; }))
            continue;
        for (unsigned j = 0; j < variants.size(); ++j) {
            memset(out.contents, 0xa5, out.length);
            launch(j, group, 1);
            if (memcmp(out.contents, expected.data(), out.length))
                throw std::runtime_error(std::string("mismatch: ") + f.path);
        }
        if (!samples)
            break;
        std::vector<std::vector<double>> times(variants.size());
        for (unsigned i = 0; i < samples + 3; ++i)
            for (unsigned j = 0; j < variants.size(); ++j) {
                unsigned k = (i + (i % 2 ? variants.size() - 1 - j : j)) % variants.size();
                auto t = launch(k, group, count < 65536 ? 32 : 4);
                if (i >= 3)
                    times[k].push_back(t);
            }
        printf("%u lanes %u group", count, group);
        const char *label[] = {"atomic", "simd", "shared", "relief-off"};
        for (unsigned j = 0; j < times.size(); ++j) {
            auto v = times[j];
            std::sort(v.begin(), v.end());
            printf(" %s %.2f us", label[j], v[samples / 2]);
            if (j) {
                for (unsigned n = 0; n < samples; ++n)
                    v[n] = 100 * (1 - times[j][n] / times[0][n]);
                std::sort(v.begin(), v.end());
                printf(" (%+.1f%% p10 %+.1f%%)", v[samples / 2], v[(samples - 1) / 10]);
            }
        }
        puts("");
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc != 4)
            throw std::runtime_error("usage: probe CONTAINERS SAMPLES PRIVATE");
        int n = std::stoi(argv[2]);
        if (n < 3 || n > 501)
            throw std::runtime_error("expected 3..501 samples");
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        if (!queue)
            throw std::runtime_error("no Metal queue");
        printf("%s, %zu bytes shared memory\n", device.name.UTF8String,
               size_t(device.maxThreadgroupMemoryLength));
        if (std::string_view(argv[3]) == "1") {
            query<unsigned>(device, "gpuCoreCount");
            query<NSUInteger>(device, "maxComputeThreadgroupMemoryAlignmentBytes");
            for (auto name : {"supportsGPUStatistics", "supportsBufferPrefetchStatistics",
                              "supportsSIMDReduction", "supportsSIMDGroupParallelForwardProgress",
                              "supportsSetThreadgroupPackingDisabled", "supportsMXUNarrowTileSizes"})
                query<BOOL>(device, name);
        }
        for (unsigned test = 0; test < std::size(fixtures); ++test)
            for (unsigned limit : {0u, 1u, 31u, 32u, 33u, 65u, 2048u})
                @autoreleasepool {
                    run(device, queue, argv[1], test, 2048, limit, 0);
                }
        puts("11 guarded kernels passed all CPU and padding checks");
        for (unsigned count : {4096u, 262144u, 1048576u})
            @autoreleasepool {
                run(device, queue, argv[1], 0, count, count - 13, n);
            }
    }
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
