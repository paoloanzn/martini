#include "metal.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Pipeline = id<MTLComputePipelineState>;
using Buffer = id<MTLBuffer>;
std::string source(const Kernel &k) {
    return R"(
#include <metal_stdlib>
using namespace metal;
kernel void mark(device const uint* pages [[buffer(0)]],device atomic_uint* dirty [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    uint page=pages[i];
    if(page==0xffffffffu)return;
    uint mask=)" +
           k.mask + R"(;
    if()" + k.update +
           R"() atomic_fetch_or_explicit(&dirty[page>>5],mask,memory_order_relaxed);
})";
}
Pipeline pipeline(id<MTLDevice> device, const Kernel &k) {
    NSError *error = nil;
    auto lib = [device newLibraryWithSource:@(source(k).c_str()) options:nil error:&error];
    if (!lib)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    auto function = [lib newFunctionWithName:@"mark"];
    if (!function)
        throw std::runtime_error("missing bitmap entry");
    auto state = [device newComputePipelineStateWithFunction:function error:&error];
    if (!state)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return state;
}
struct Runner {
    id<MTLCommandQueue> queue;
    Buffer input, output;
    unsigned width;
    double run(Pipeline state, unsigned count, unsigned repeats = 1) {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            auto encoder = [cb computeCommandEncoder];
            [encoder setComputePipelineState:state];
            [encoder setBuffer:input offset:0 atIndex:0];
            [encoder setBuffer:output offset:0 atIndex:1];
            for (unsigned i = 0; i < repeats; i++)
                [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [encoder endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
                throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String
                                                  : "missing GPU timing");
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / repeats;
        }
    }
};
} // namespace
void benchmark(const Variants &variants, unsigned samples) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device)
            throw std::runtime_error("no Metal device");
        std::array<Pipeline, 3> states;
        for (size_t i = 0; i < states.size(); ++i)
            states[i] = pipeline(device, variants[i]);
        unsigned width = states[0].threadExecutionWidth;
        if (width != 32)
            throw std::runtime_error("benchmark requires SIMD32");
        constexpr unsigned words = 1 << 17;
        const unsigned size = samples ? 1 << 20 : 4101;
        Runner gpu{[device newCommandQueue],
                   [device newBufferWithLength:4 * size options:MTLResourceStorageModeShared],
                   [device newBufferWithLength:4 * words options:MTLResourceStorageModeShared],
                   width};
        if (!gpu.queue || !gpu.input || !gpu.output)
            throw std::runtime_error("Metal allocation failed");
        std::cout << device.name.UTF8String << " SIMD " << width << "; isolated marks on synthetic pages, "
                  << size << " lanes\n";
        if (samples)
            printf("%u rounds, median GPU time and paired savings [p10,p90] in %%\n", samples);
        std::vector<uint32_t> initial(words), expected;
        auto *pages = static_cast<uint32_t *>(gpu.input.contents);
        std::mt19937 rng(1701);
        const char *names[] = {"same page", "same word", "two words", "mixed", "scattered",
                               "sparse",    "1% groups", "1% lanes",  "empty"};
        for (unsigned pattern = 0; pattern < std::size(names); ++pattern) {
            for (auto &x : initial)
                x = rng() & rng() & rng();
            expected = initial;
            for (unsigned i = 0; i < size; ++i) {
                unsigned r = rng(), group = i / width, lane = i % width;
                unsigned page = r % (words * 32);
                switch (pattern) {
                case 0:
                    page = group;
                    break;
                case 1:
                    page = group * 32 + (r & 31);
                    break;
                case 2:
                    page = group * 64 + (r & 63);
                    break;
                case 3:
                    if (lane % 4)
                        page = group;
                    break;
                case 4:
                    break; // Keep the random page.
                case 5:
                    if (r % 8)
                        page = UINT32_MAX;
                    break;
                case 6:
                    page = group % 100 == 0 ? group : UINT32_MAX;
                    break;
                case 7:
                    if (r % 100)
                        page = UINT32_MAX;
                    break;
                case 8:
                    page = UINT32_MAX;
                    break;
                default:
                    throw std::runtime_error("unknown bitmap pattern");
                }
                pages[i] = page;
                if (page != UINT32_MAX)
                    expected[page >> 5] |= 1u << (page & 31);
            }
            for (auto state : states) {
                memcpy(gpu.output.contents, initial.data(), 4 * words);
                gpu.run(state, size);
                if (memcmp(gpu.output.contents, expected.data(), 4 * words))
                    throw std::runtime_error(std::string("bitmap mismatch: ") + names[pattern]);
            }
            if (!samples)
                continue;
            std::array<std::vector<double>, 3> times;
            for (unsigned i = 0; i < samples + 3; ++i) {
                for (unsigned j = 0; j < 3; ++j) {
                    unsigned k = (i + (i % 2 ? 2 - j : j)) % 3;
                    double t = gpu.run(states[k], size, 8);
                    if (i >= 3)
                        times[k].push_back(t);
                }
            }
            // Pair adjacent rounds before sorting: frequency changes can
            // otherwise dominate small savings. Report the middle 80% too.
            auto median = [&](auto v) {
                std::sort(v.begin(), v.end());
                return v[samples / 2];
            };
            printf("%-12s ref %6.1f us", names[pattern], median(times[0]));
            for (unsigned k : {1u, 2u}) {
                std::vector<double> saved;
                for (unsigned i = 0; i < samples; ++i)
                    saved.push_back(100 * (1 - times[k][i] / times[0][i]));
                std::sort(saved.begin(), saved.end());
                printf("  %s %6.1f us  %+.1f%% [%+.1f,%+.1f]", k == 1 ? "page" : "word", median(times[k]),
                       saved[samples / 2], saved[samples / 10], saved[samples - 1 - samples / 10]);
            }
            puts("");
        }
        std::cout << "All bitmap checks passed\n";
    }
}
