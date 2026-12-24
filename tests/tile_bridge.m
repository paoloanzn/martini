#include "tile_graph/wave.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Offscreen integration through the real pinned WinMac unix-call ABI. Synchronous
// waits and readbacks are confined to this test process, never the game.
typedef uint64_t Word;
typedef int (*Call)(void*);
static Call* calls;
static Word done, errors, gpu;
static const unsigned width = 1920, height = 1080;

static void check(BOOL condition, const char* message) {
    if (!condition) {
        fprintf(stderr, "FAIL: %s\n", message);
        exit(1);
    }
}

static void load_bridge(const char* path) {
    void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "%s\n", dlerror());
        exit(1);
    }
    calls = dlsym(lib, "__wine_unix_call_funcs");
    check(calls != NULL, "export");
    Word init[128] = {40, 0, (Word)&done, (Word)&errors, (Word)&gpu};
    check(!calls[0](init) && init[1], "init");
}

static id<MTLTexture> texture(MTLPixelFormat format, unsigned scale, MTLTextureUsage usage) {
    Word args[13] = {
        2, format, width / scale, height / scale, 1, 1, 1, 1, usage, MTLStorageModePrivate};
    check(!calls[9](args) && args[10], "texture");
    return (__bridge id<MTLTexture>)(void*)args[11];
}

static void submit(Word* stream, size_t count) {
    Word args[5] = {(Word)stream, count};
    check(!calls[7](args) && args[2], "submit");
    Word wait[3] = {args[3], 5000};
    check(!calls[8](wait) && wait[2] >= args[3] && !errors, "wait or GPU error");
}

static Word handle(id texture) {
    return (Word)(__bridge void*)texture;
}

static Word floats(float x, float y) {
    float v[] = {x, y};
    Word value;
    memcpy(&value, v, sizeof(value));
    return value;
}

static void clear(Word* pass, id<MTLTexture> target, float red) {
    const unsigned i = target.pixelFormat == MTLPixelFormatDepth32Float ? 41 : 1;
    pass[0] = 0x350005;
    pass[i] = handle(target);
    pass[i + 2] = 1;
    pass[i + 3] = floats(red, red);
    if (i == 1) {
        pass[5] = floats(red, 1);
    }
    pass[49] = target.width;
    pass[50] = target.height;
    pass[51] = pass[52] = 1;
    pass[53] = 0x10006;
}

static id<MTLTexture> input(MTLPixelFormat format, unsigned scale, float value) {
    id<MTLTexture> t =
        texture(format, scale, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
    Word pass[54] = {0};
    clear(pass, t, value);
    submit(pass, 54);
    return t;
}

static void readback(id<MTLTexture> tex, BOOL color) {
    const NSUInteger row = width * 4;
    id<MTLBuffer> data = [tex.device newBufferWithLength:row * height
                                                 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [tex.device newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(width, height, 1)
                        toBuffer:data
               destinationOffset:0
          destinationBytesPerRow:row
        destinationBytesPerImage:row * height];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "readback");
    const uint32_t* pixels = data.contents;
    Word hash = 1;
    for (unsigned i = 0; i < width * height; ++i) {
        if (color) {
            check(pixels[i] == 0xff808080U, "final clear");
        }
        hash = (hash ^ pixels[i]) * 1099511628211ULL;
    }
    printf("%s %llu\n", color ? "clear" : "packed", hash);
}

static Word shared_buffer(void) {
    Word args[5] = {65536};
    check(!calls[16](args) && args[1] && args[4], "shared buffer");
    return args[2];
}

static void dispatch_test(void) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void count(device atomic_uint *out [[buffer(0)]],constant uint &slot "
                     "[[buffer(2)]]) {"
                     "atomic_fetch_add_explicit(out+slot,1u,memory_order_relaxed);}";
    NSError* error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&error];
    id<MTLComputePipelineState> p =
        [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"count"]
                                              error:&error];
    check(p != nil, "dispatch kernel");
    const char* wave = getenv("MARTINI_WAVE");
    if (wave && !strcmp(wave, "1")) {
        if (@available(macOS 26.0, *)) {
            check(tg_wave_trial(0) != tg_wave_trial(1), "balanced wave trials");
            check(tg_wave_target(0x42f323bf0334ad03ULL, 217332, MTLSizeMake(32, 1, 1)), "target");
            check(!tg_wave_target(0x42f323bf0334ad03ULL, 217332, MTLSizeMake(8, 4, 1)),
                  "shape veto");
            p = tg_wave_compile(device, [lib newFunctionWithName:@"count"], &error);
            check(p != nil, "alternate compute pipeline");
        }
    }
    const Word in = shared_buffer(), out = shared_buffer();
    uint32_t* grid = ((__bridge id<MTLBuffer>)(void*)in).contents;
    uint32_t* counts = ((__bridge id<MTLBuffer>)(void*)out).contents;
    memset(counts, 0, 65536);
    uint32_t slots[40];
    Word stream[17 * 40] = {0};
    for (unsigned i = 0; i < 38; ++i) {
        grid[3 * i] = i;
        grid[3 * i + 1] = 1;
        grid[3 * i + 2] = 1;
        slots[i] = i;
        const Word indirect[17] = {0x110015,
                                   2,
                                   in,
                                   i * 12,
                                   12,
                                   1,
                                   0,
                                   0,
                                   65535,
                                   handle(p),
                                   out,
                                   0,
                                   (Word)&slots[i],
                                   4,
                                   32,
                                   1,
                                   1};
        memcpy(stream + i * 17, indirect, sizeof(indirect));
    }
    submit(stream, 38 * 17);
    for (unsigned i = 0; i < 38; ++i) {
        check(counts[i] == i * 32, "indirect result");
    }
    slots[38] = 38;
    Word direct[12] = {0xc0001, handle(p), out, 0, (Word)&slots[38], 4, 3, 2, 1, 32, 1, 1};
    submit(direct, 12);
    check(counts[38] == 192, "direct result");
    stream[5] = 2;
    submit(stream, 17);
    check(counts[0] == 32, "multi-record fallback");
    printf("dispatch %u %u\n", counts[37], counts[38]);
}

static void stores(void) {
    id<MTLTexture> dst = texture(MTLPixelFormatRGBA8Unorm, 1, MTLTextureUsageRenderTarget);
    Word s[109] = {0};
    clear(s, dst, 0.25f);
    s[54] = 0x10002;
    clear(s + 55, dst, 0.5f);
    submit(s, 109);
    readback(dst, YES);
}

static void temporal(void) {
    id<MTLTexture> color = input(MTLPixelFormatRGBA16Float, 2, 0.5f);
    id<MTLTexture> depth = input(MTLPixelFormatDepth32Float, 2, 0.5f);
    id<MTLTexture> motion = input(MTLPixelFormatRG16Float, 2, 0);
    id<MTLTexture> cov = input(MTLPixelFormatR16Float, 1, 0.5f);
    id<MTLTexture> wire = input(MTLPixelFormatR32Float, 1, 1);
    id<MTLTexture> dst =
        texture(MTLPixelFormatR32Uint, 1, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    Word size = width | ((Word)height << 32);
    Word s[31] = {0x10001c,
                  handle(color),
                  handle(depth),
                  handle(motion),
                  0,
                  0,
                  handle(dst),
                  size / 2,
                  size,
                  size / 2,
                  0,
                  floats(1, 1),
                  floats(1, 0.5f),
                  0x30008,
                  floats(0.1f, 100),
                  floats(60, 0.016f),
                  0x10002,
                  0x10002,
                  0xc002d,
                  handle(cov),
                  handle(wire),
                  handle(dst),
                  size,
                  floats(0.85f, 1.01f),
                  0,
                  1ULL << 32,
                  0,
                  floats(0.5f, 0.5f),
                  depth.gpuResourceID._impl,
                  0,
                  0x10002};
    // Repeated resets keep the input independent of history. Query the actual
    // feedback records in the Make target; the adaptive result need not win.
    const char* mode = getenv("MARTINI_TILEGRAPH");
    const char* counters = getenv("WINMAC_METAL_GPU_TIMES");
    const unsigned rounds =
        mode && !strcmp(mode, "adaptive") && counters && !strcmp(counters, "0") ? 96 : 1;
    for (unsigned i = 0; i < rounds; ++i) {
        submit(s, 31);
    }
    readback(dst, NO);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        check(argc == 2, "expected bridge");
        load_bridge(argv[1]);
        dispatch_test();
        stores();
        temporal();
        check(!errors, "GPU errors");
    }
    return 0;
}
