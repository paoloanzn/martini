#pragma once

// Included by the staged Metal 4 bridge, behind its own state. Nothing here runs without a
// scene session, and only the shot stage, after a measurement, ever waits for the GPU.
#include "scenario/recorder.h"

static struct SceneTexture scene_texture(uint64_t handle) {
    __unsafe_unretained id<MTLTexture> t = OBJ(handle);
    uint32_t flags =
        (t.buffer ? SceneTextureOfBuffer : 0) | (t.parentTexture ? SceneTextureView : 0) |
        (t.iosurface ? SceneTextureShared : 0) | (t.isAliasable ? SceneTextureAliasable : 0) |
        (t.heap && t.heap.type == MTLHeapTypePlacement ? SceneTexturePlaced : 0);
    return (struct SceneTexture){.handle = handle,
                                 .resource = t.gpuResourceID._impl,
                                 .type = (uint32_t)t.textureType,
                                 .format = (uint32_t)t.pixelFormat,
                                 .width = (uint32_t)t.width,
                                 .height = (uint32_t)t.height,
                                 .depth = (uint32_t)t.depth,
                                 .levels = (uint32_t)t.mipmapLevelCount,
                                 .layers = (uint32_t)t.arrayLength,
                                 .samples = (uint32_t)t.sampleCount,
                                 .storage = (uint32_t)t.storageMode,
                                 .usage = (uint32_t)t.usage,
                                 .flags = flags};
}

// Under submit_lock, before the stream is encoded: every handle in it is still retained.
static void scene_observe(const u64* words, u64 count) {
    if (scene_arm() < 0) {
        return;
    }
    scene_submitted(words, count);
    if (!scene_wants_stream()) {
        return;
    }
    size_t found = scene_textures(words, count, NULL, 0);
    uint64_t* handles = calloc(found ? found : 1, sizeof(*handles));
    struct SceneTexture* facts = calloc(found ? found : 1, sizeof(*facts));
    if (handles && facts) {
        found = MIN(found, scene_textures(words, count, handles, found));
        for (size_t i = 0; i < found; ++i) {
            facts[i] = scene_texture(handles[i]);
        }
        scene_stream(words, count, facts, (uint32_t)found);
    }
    free(facts);
    free(handles);
}

static id<MTLComputePipelineState> scene_picture_pipeline(void) {
    static id<MTLComputePipelineState> pipeline;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      NSString* source =
          @"#include <metal_stdlib>\n"
           "using namespace metal;\n"
           "kernel void scene_picture(texture2d<float> picture [[texture(0)]],\n"
           "                          device uint* out [[buffer(0)]],\n"
           "                          uint2 at [[thread_position_in_grid]]) {\n"
           "    float4 c = float4(saturate(picture.read(at).bgr), 1);\n"
           "    out[at.y * picture.get_width() + at.x] = pack_float_to_unorm4x8(c);\n"
           "}\n";
      NSError* error = nil;
      id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
      id<MTLFunction> function = [library newFunctionWithName:@"scene_picture"];
      pipeline =
          function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
      if (!pipeline) {
          fprintf(stderr,
                  "martini: no scene pictures: %s\n",
                  error.localizedDescription.UTF8String ?: "?");
      }
    });
    return pipeline;
}

// The presented picture as 8-bit BGRA, before the window scales it or adds an overlay.
static bool scene_shoot(id<MTLTexture> picture) {
    id<MTLComputePipelineState> pipeline = scene_picture_pipeline();
    if (!picture || !pipeline || picture.textureType != MTLTextureType2D) {
        return false;
    }
    const NSUInteger width = picture.width, height = picture.height, row = width * 4;
    id<MTLBuffer> pixels = [device newBufferWithLength:row * height
                                               options:MTLResourceStorageModeShared];
    pthread_mutex_lock(&submit_lock);
    const BOOL ready = [event waitUntilSignaledValue:last_serial timeoutMS:2000];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> copy = [commands computeCommandEncoder];
    [copy setComputePipelineState:pipeline];
    [copy setTexture:picture atIndex:0];
    [copy setBuffer:pixels offset:0 atIndex:0];
    [copy dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [copy endEncoding];
    [commands commit];
    pthread_mutex_unlock(&submit_lock);
    [commands waitUntilCompleted];
    if (!ready || commands.status != MTLCommandBufferStatusCompleted) {
        return false;
    }
    scene_picture(pixels.contents, (uint32_t)width, (uint32_t)height, row);
    return true;
}

static void scene_after_present(u64 frame, u64 picture) {
    if (scene_wants_picture()) {
        @autoreleasepool {
            if (!scene_shoot(picture ? OBJ(picture) : nil)) {
                scene_picture(NULL, 0, 0, 0); // One try a run.
            }
        }
    }
    scene_presented(frame, gpu_word ? atomic_load(gpu_word) : 0);
}
