#import "tile_graph/finish.h"

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(BOOL ok, NSString* message) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", message.UTF8String);
        exit(EXIT_FAILURE);
    }
}

// The pinned literals use only newline escapes. Skip intervening C comments, including the
// ones between the wire and rain kernels, without preprocessing or running the bridge script.
static NSString* read_msl(NSString* path, NSString* marker) {
    NSError* error = nil;
    NSString* file = [NSString stringWithContentsOfFile:path
                                               encoding:NSUTF8StringEncoding
                                                  error:&error];
    require(file != nil, error.localizedDescription);
    NSRange start = [file rangeOfString:marker];
    require(start.length != 0, marker);
    NSString* tail = [file substringFromIndex:NSMaxRange(start)];
    NSRange begin = [tail rangeOfString:@"\""];
    NSRange end = [tail rangeOfString:@"\";"];
    require(end.length && begin.location < end.location, @"missing shader literal");
    NSString* text = [[tail substringToIndex:end.location + 1] substringFromIndex:begin.location];
    NSMutableString* source = [NSMutableString string];
    for (NSString* line in [text componentsSeparatedByString:@"\n"]) {
        NSString* part =
            [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if ([part hasPrefix:@"//"] || !part.length) {
            continue;
        }
        require([part hasPrefix:@"\""] && [part hasSuffix:@"\""], @"unexpected shader literal");
        [source appendString:[part substringWithRange:NSMakeRange(1, part.length - 2)]];
    }
    [source replaceOccurrencesOfString:@"\\n"
                            withString:@"\n"
                               options:0
                                 range:NSMakeRange(0, source.length)];
    require(![source containsString:@"\\"], @"unknown shader escape");
    return source;
}

static NSString* finish_source(void) {
    NSString* path = @"vendor/WinMac/tools/macos/metal-bridge.sh";
    return read_msl(path, @"mfx_finish_pipeline(int idx)");
}

static void check_guards(NSString* finish, NSString* wire) {
    require(!martini_fused_source(nil, wire.UTF8String), @"accepted absent finish");
    require(!martini_fused_source(finish, NULL), @"accepted absent wire");
    require(!martini_fused_source(wire, finish.UTF8String), @"accepted swapped sources");
    NSRange entry = [wire rangeOfString:@"kernel void wire_resolve_rgb9e5("];
    require(entry.length != 0, @"missing packed resolve");
    NSString* truncated = [wire substringToIndex:entry.location];
    require(!martini_fused_source(finish, truncated.UTF8String), @"accepted truncated resolve");
    NSString* changed = [wire stringByReplacingOccurrencesOfString:@"65408.0f"
                                                        withString:@"65504.0f"];
    require(!martini_fused_source(finish, changed.UTF8String), @"accepted divergent packing");
    NSString* missing = [finish stringByReplacingOccurrencesOfString:@"cas_sample"
                                                          withString:@"other"];
    require(!martini_fused_source(missing, wire.UTF8String), @"accepted missing CAS");
}

static id<MTLComputePipelineState>
pipeline(id<MTLDevice> device, NSString* source, NSString* name) {
    NSError* error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
    require(lib != nil, error.localizedDescription);
    id<MTLFunction> function = [lib newFunctionWithName:name];
    require(function != nil, name);
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function
                                                                              error:&error];
    require(state != nil, error.localizedDescription);
    return state;
}

enum { width = 37, height = 23, pixels = width * height, depth_width = 19, depth_height = 11 };

struct Args {
    uint32_t w, h;
    float sharpness, pad;
};

struct P {
    uint32_t size[2];
    float gain, k, color[3];
    uint32_t reversed;
    float shift[2], scale[2];
    MTLResourceID depth;
    float look[2];
};

_Static_assert(sizeof(struct Args) == 16 && sizeof(struct P) == 64, "shader constants");
_Static_assert(offsetof(struct P, depth) == 48, "indirect scene depth");

struct Fixture {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> finish, resolve, fused;
    id<MTLTexture> src, cov, wire, depth, baseline, result;
};

static id<MTLTexture>
texture(id<MTLDevice> device, MTLPixelFormat format, const void* data, size_t stride) {
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                    width:width
                                                                                   height:height
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    if (!data) {
        desc.usage |= MTLTextureUsageShaderWrite;
    }
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    require(tex != nil, @"texture allocation");
    if (data) {
        [tex replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:data
               bytesPerRow:stride];
    }
    return tex;
}

static void complete(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription);
}

static id<MTLTexture> scene_depth(id<MTLCommandQueue> queue) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:depth_width
                                                          height:depth_height
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> depth = [queue.device newTextureWithDescriptor:desc];
    require(depth != nil, @"scene depth allocation");
    float values[depth_height][64] = {0}; // 256-byte blit rows.
    for (unsigned y = 0; y < depth_height; ++y) {
        for (unsigned x = 0; x < depth_width; ++x) {
            values[y][x] = 0.3f + ((3 * x + y) % 9) * 0.05f;
        }
    }
    id<MTLBuffer> staging = [queue.device newBufferWithBytes:values
                                                      length:sizeof(values)
                                                     options:MTLResourceStorageModeShared];
    require(staging != nil, @"depth upload");
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:staging
               sourceOffset:0
          sourceBytesPerRow:sizeof(values[0])
        sourceBytesPerImage:sizeof(values)
                 sourceSize:MTLSizeMake(depth_width, depth_height, 1)
                  toTexture:depth
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    complete(cb);
    return depth;
}

static void prepare(struct Fixture* f) {
    id<MTLDevice> device = f->queue.device;
    _Float16 src[pixels][4], cov[pixels];
    float wire[pixels];
    for (unsigned i = 0; i < pixels; ++i) {
        src[i][0] = 0.25f + (i * 13 % 61) * 0.017f;
        src[i][1] = 0.15f + (i * 37 % 31) * 0.029f;
        src[i][2] = i % 11 == 0 ? 31.98f : 0.31f + (i * 17 % 43) * 0.016f;
        src[i][3] = 1;
        cov[i] = (i % 5) * 0.25f;
        wire[i] = 0.875f - (i % 3) * 0.375f;
    }
    f->src = texture(device, MTLPixelFormatRGBA16Float, src, width * sizeof(src[0]));
    f->cov = texture(device, MTLPixelFormatR16Float, cov, width * sizeof(cov[0]));
    f->wire = texture(device, MTLPixelFormatR32Float, wire, width * sizeof(wire[0]));
    f->depth = scene_depth(f->queue);
    f->baseline = texture(device, MTLPixelFormatR32Uint, NULL, 0);
    f->result = texture(device, MTLPixelFormatR32Uint, NULL, 0);
}

static void dispatch(id<MTLComputeCommandEncoder> encoder) {
    [encoder dispatchThreadgroups:MTLSizeMake((width + 7) / 8, (height + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
}

static void encode(const struct Fixture* f, struct Args args, struct P p) {
    id<MTLCommandBuffer> cb = [f->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    require(enc != nil, @"compute encoder");
    [enc useResource:f->depth usage:MTLResourceUsageRead];
    [enc setComputePipelineState:f->finish];
    [enc setTexture:f->src atIndex:0];
    [enc setTexture:f->baseline atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    dispatch(enc);
    [enc memoryBarrierWithScope:MTLBarrierScopeTextures];
    [enc setComputePipelineState:f->resolve];
    [enc setTexture:f->cov atIndex:0];
    [enc setTexture:f->baseline atIndex:1];
    [enc setTexture:f->wire atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:0];
    dispatch(enc);

    [enc setComputePipelineState:f->fused];
    [enc setTexture:f->src atIndex:0];
    [enc setTexture:f->result atIndex:1];
    [enc setTexture:f->cov atIndex:2];
    [enc setTexture:f->wire atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    dispatch(enc);
    [enc endEncoding];
    complete(cb);
}

static void compare(const struct Fixture* f, float sharpness, struct P p, uint32_t* expected) {
    encode(f, (struct Args){width, height, sharpness, 0}, p);
    uint32_t actual[pixels];
    MTLRegion region = MTLRegionMake2D(0, 0, width, height);
    size_t stride = width * sizeof(uint32_t);
    [f->baseline getBytes:expected bytesPerRow:stride fromRegion:region mipmapLevel:0];
    [f->result getBytes:actual bytesPerRow:stride fromRegion:region mipmapLevel:0];
    for (unsigned i = 0; i < pixels; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr,
                    "FAIL: (%u,%u) sharp=%g gain=%g shift=(%g,%g) reversed=%u: %08x != %08x\n",
                    i % width,
                    i / width,
                    sharpness,
                    p.gain,
                    p.shift[0],
                    p.shift[1],
                    p.reversed,
                    actual[i],
                    expected[i]);
            exit(EXIT_FAILURE);
        }
    }
}

static void exercise(const struct Fixture* f, float sharpness, uint32_t* plain) {
    struct P p = {.size = {width, height},
                  .k = 1.01f,
                  .color = {0.05f, 0.02f, 0.09f},
                  .reversed = 1,
                  .scale = {(float)depth_width / width, (float)depth_height / height},
                  .depth = f->depth.gpuResourceID,
                  .look = {0.31f, -0.17f}};
    compare(f, sharpness, p, plain); // Zero gain: finish only.
    uint32_t steady[pixels], shifted[pixels];
    p.gain = 0.85f;
    compare(f, sharpness, p, steady);
    require(steady[0] == plain[0], @"uncovered pixel changed");
    require(steady[2] == plain[2], @"occluded pixel changed");
    require(steady[3] != plain[3], @"visible wire did not darken");
    p.shift[0] = 0.375f;
    p.shift[1] = -0.25f;
    compare(f, sharpness, p, shifted);
    require(memcmp(steady, shifted, sizeof(steady)) != 0, @"shift had no effect");
    p.reversed = 0;
    p.k = 0.0002f;
    compare(f, sharpness, p, steady);
    require(memcmp(steady, shifted, sizeof(steady)) != 0, @"depth convention had no effect");
}

int main(void) {
    @autoreleasepool {
        NSString* finish = finish_source();
        NSString* wire = read_msl(@"vendor/WinMac/tools/metal/bridge/wire-overlay.h",
                                  @"static const char *WIRE_RESOLVE_SOURCE =");
        check_guards(finish, wire);
        NSString* fused = martini_fused_source(finish, wire.UTF8String);
        require(fused != nil, @"pinned shaders rejected");
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, @"no Metal device");
        struct Fixture f = {.queue = [device newCommandQueue],
                            .finish = pipeline(device, finish, @"mfx_finish_rgb9e5"),
                            .resolve = pipeline(device, wire, @"wire_resolve_rgb9e5"),
                            .fused = pipeline(device, fused, @"martini_finish_wire")};
        require(f.queue != nil, @"no Metal command queue");
        prepare(&f);
        uint32_t original[pixels], sharpened[pixels];
        exercise(&f, 0, original);
        exercise(&f, 0.8f, sharpened);
        require(memcmp(original, sharpened, sizeof(original)) != 0, @"CAS had no effect");
        printf(
            "PASS: %s, 8 cases, %d packed pixels identical\n", device.name.UTF8String, 8 * pixels);
    }
    return 0;
}
