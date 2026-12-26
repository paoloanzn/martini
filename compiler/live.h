#pragma once
#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif
// Synchronous Wine bridge calls. The Xbox bytes and root block are borrowed.
void martini_pipeline(id<MTLComputePipelineState> stock, const void *bytes, size_t length,
                      const uint8_t hash[32]);
void martini_buffer(id<MTLBuffer> buffer, bool add);
// Returns true only after encoding the dispatch. Otherwise WinMac encodes it.
bool martini_dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> stock,
                      id<MTLBuffer> heap, const void *arguments, size_t length, MTLSize groups,
                      MTLSize threads, NSMutableArray *retain, void **sample);
#if __has_include(<Metal/MTL4Compiler.h>)
bool martini_dispatch4(id<MTL4ComputeCommandEncoder> encoder, id<MTL4ArgumentTable> table,
                       id<MTLComputePipelineState> stock, id<MTLBuffer> heap, const void *arguments,
                       size_t length, MTLSize groups, MTLSize threads, NSMutableArray *retain, void **sample)
    API_AVAILABLE(macos(26.0));
#endif
void *martini_indirect(id<MTLComputePipelineState> stock, MTLSize threads, uint64_t count);
// Profile tokens outlive the pipeline and submission, including asynchronous GPU completion.
void *martini_use(const char *shader, const char *route, MTLSize groups, MTLSize threads, uint64_t count);
void martini_timing(void *token, double nanoseconds);
void martini_flush(void);
#ifdef __cplusplus
}
#endif
