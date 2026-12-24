#pragma once
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>

// Balanced AB/BA order for adjacent eligible submissions, independent of GPU latency.
static bool tg_wave_trial(uint64_t visit) {
    uint64_t pair = (visit / 2 + 1) * 0x9e3779b97f4a7c15ULL;
    pair = (pair ^ (pair >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return ((pair >> 63) ^ (visit & 1)) != 0;
}

// A known DXIL container from the 38-dispatch run, not a Metal object address.
// This is an eligibility filter, never a shader replacement or an assertion of cost.
static bool tg_wave_target(uint64_t hash, uint64_t bytes, MTLSize shape) {
    return hash == 0x42f323bf0334ad03ULL && bytes == 217332 && shape.width == 32 &&
           shape.height == 1 && shape.depth == 1;
}

// A larger compiler ceiling can trade per-thread registers for more concurrent
// waves. Keep the actual launch geometry, function constants and shader unchanged.
// The result is experimental: spills can also make this slower.
static id<MTLComputePipelineState>
tg_wave_compile(id<MTLDevice> gpu, id<MTLFunction> fn, NSError** error) API_AVAILABLE(macos(26.0)) {
    if (!fn) {
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.maxTotalThreadsPerThreadgroup = 256;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    // A fixed required size conflicts with a different compiler ceiling on Metal.
    // The bridge checks the actual 32x1x1 launch before binding this variant.
    id<MTLComputePipelineState> candidate =
        [gpu newComputePipelineStateWithDescriptor:desc
                                           options:MTLPipelineOptionNone
                                        reflection:nil
                                             error:error];
    if (!candidate || candidate.threadExecutionWidth != 32 ||
        candidate.maxTotalThreadsPerThreadgroup < 32) {
        return nil;
    }
    return candidate;
}
