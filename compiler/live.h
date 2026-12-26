#pragma once
#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif
// Synchronous Wine bridge calls. The Xbox bytes and root block are borrowed.
void martini_pipeline(id<MTLComputePipelineState> stock, const void *bytes, size_t length,
                      const uint8_t hash[32]);
// Each original graphics stage is borrowed until this PSO registration returns.
struct MartiniShader {
    const void *bytes;
    size_t length;
    uint8_t hash[32];
};
bool martini_aggressive(void);
void martini_decision(const char *stage, const char *shader, const char *route, const char *reason,
                      uint64_t count);
void martini_graphics(id<MTLRenderPipelineState> stock, uint64_t kind, const struct MartiniShader *first,
                      const struct MartiniShader *pixel, const uint64_t *colors, const uint64_t *blend,
                      uint64_t depth, uint64_t stencil, uint64_t samples, uint64_t alphaToCoverage,
                      uint64_t topology, uint64_t inputs, bool wire);
id<MTLRenderPipelineState> martini_draw(id<MTLRenderPipelineState> stock, uint64_t kind, uint64_t records,
                                        uint64_t firstVertex, uint64_t vertexCount, uint64_t instances,
                                        bool triangles, bool noCull, bool indirect);
void martini_buffer(id<MTLBuffer> buffer, bool add);
void martini_view(id<MTLTexture> view, bool add);
void martini_image(id<MTLTexture> view, bool add);
// Keep pending GPU descriptor copies visible to dispatch guards through completion.
void martini_copy(id<MTLBuffer> destination, size_t offset, size_t bytes, NSMutableArray *__strong *retain);
// After WinMac's clamp/fence, GPU-owned records are 20 bytes apart. A null
// batch means direct dispatch. Never inspect GPU-written arguments on the CPU.
struct MartiniIndirect {
    __unsafe_unretained id<MTLBuffer> buffer;
    size_t offset;
    uint64_t count;
};
// Returns true only after encoding the dispatch. Otherwise WinMac encodes it.
bool martini_dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> stock,
                      id<MTLBuffer> heap, const void *arguments, size_t length, MTLSize groups,
                      MTLSize threads, NSMutableArray *retain, void **sample,
                      const struct MartiniIndirect *batch);
#if __has_include(<Metal/MTL4Compiler.h>)
// Borrowed Metal 4 command-buffer upload space. No new allocations or GPU waits.
struct MartiniUpload {
    uint8_t *base;
    uint64_t address;
    size_t capacity, *used;
};
bool martini_dispatch4(id<MTL4ComputeCommandEncoder> encoder, id<MTL4ArgumentTable> table,
                       id<MTLComputePipelineState> stock, id<MTLBuffer> heap, const void *arguments,
                       size_t length, MTLSize groups, MTLSize threads, NSMutableArray *retain, void **sample,
                       NSMutableArray<void (^)(int)> *__strong *completions, struct MartiniUpload upload,
                       const struct MartiniIndirect *batch) API_AVAILABLE(macos(26.0));
// The block always encodes exactly once, even when counters are unavailable.
void martini_measure4(id<MTLDevice> device, id<MTL4ComputeCommandEncoder> encoder, void *token,
                      NSMutableArray<void (^)(int)> *__strong *completions, void (^encode)(void))
    API_AVAILABLE(macos(26.0));
#endif
// Optional per-command host timings. Exclude commands spanning a mid-stream
// flush; the residual also includes setup, lock acquisition and finalization.
struct MartiniCPU {
    uint64_t direct, indirect, render, passes, barriers, copies, rays, other;
};
uint64_t martini_start_cpu(void);
void martini_encode_cpu(uint64_t entry, uint64_t commit, uint64_t threadStart, const struct MartiniCPU *cpu);
// Host uptime in ns; Metal reports GPU intervals in seconds on the same clock.
void martini_interval(const char *kind, uint64_t entry, uint64_t commit, double start, double end);
void martini_present(id<MTLDrawable> drawable, uint64_t frame, uint64_t gpuNs, uint64_t errors,
                     NSUInteger width, NSUInteger height, NSUInteger drawableWidth,
                     NSUInteger drawableHeight);
void *martini_indirect(id<MTLComputePipelineState> stock, MTLSize threads, uint64_t count);
// Profile tokens outlive the pipeline and submission, including asynchronous GPU completion.
void *martini_use(const char *shader, const char *route, MTLSize groups, MTLSize threads, uint64_t count);
void martini_timing(void *token, double nanoseconds);
void martini_flush(void);
#ifdef __cplusplus
}
#endif
