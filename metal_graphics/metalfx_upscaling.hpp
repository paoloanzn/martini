#pragma once

#import <MetalFX/MetalFX.h>
#include <mutex>

namespace martini::xbox {
// RGB-only HDR comparison. The renderer must encode its normal reconstruction
// first. Its alpha carries auxiliary data and its history still feeds future
// frames. Keep all MetalFX resources private and tracked on one command queue.
class MetalFXUpscaling {
    std::mutex lock;
    id<MTLCommandQueue> queue = nil;
    id<MTLFXSpatialScaler> scaler = nil;
    id<MTLComputePipelineState> prepare = nil, merge = nil;
    id<MTLTexture> color = nil, scaled = nil;

    static bool valid(id<MTLTexture> image, id<MTLDevice> device) {
        return image && image.device == device && image.textureType == MTLTextureType2D &&
               image.pixelFormat == MTLPixelFormatRGBA16Float && !image.framebufferOnly &&
               image.sampleCount == 1 && image.mipmapLevelCount == 1 &&
               image.storageMode != MTLStorageModeMemoryless;
    }
    static id<MTLTexture> scratch(id<MTLTexture> original, MTLTextureUsage usage) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:original.pixelFormat
                                                                    width:original.width
                                                                   height:original.height
                                                                mipmapped:NO];
        d.usage = usage;
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        return [original.device newTextureWithDescriptor:d];
    }
    static id<MTLLibrary> library(id<MTLDevice> device) {
        static constexpr auto code = R"(
#include <metal_stdlib>
using namespace metal;
kernel void prepare(texture2d<half,access::read> input [[texture(0)]],
                    texture2d<half,access::write> color [[texture(1)]],
                    uint2 p [[thread_position_in_grid]]) {
    // A flat 512-unit patch falls to 127 in the raw HDR mode on M6.
    // Encode the finite half range perceptually, retaining shadow precision.
    float3 rgb = clamp(float3(input.read(p).rgb), 0.f, 65504.f);
    color.write(half4(half3(sqrt(rgb * (1.f / 65504.f))), 1.h), p);
}
kernel void composite(texture2d<half,access::read> scaled [[texture(0)]],
                      texture2d<half,access::read_write> scene [[texture(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    float3 sample = float3(scaled.read(p).rgb);
    if (!all(isfinite(sample))) return;
    float3 v = saturate(sample);
    half3 rgb = half3(v * v * 65504.f);
    scene.write(half4(rgb, scene.read(p).a), p);
})";
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        return [device newLibraryWithSource:@(code) options:options error:nil];
    }
    static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString* name) {
        auto fn = [lib newFunctionWithName:name];
        return fn ? [lib.device newComputePipelineStateWithFunction:fn error:nil] : nil;
    }
    bool configure(id<MTLCommandQueue> target, id<MTLTexture> input, id<MTLTexture> output) {
        if (queue) {
            return target == queue && prepare && merge && color && scaled && scaler &&
                   input.width == color.width && input.height == color.height &&
                   output.width == scaled.width && output.height == scaled.height;
        }
        queue = target;
        auto device = target.device;
        if (![MTLFXSpatialScalerDescriptor supportsDevice:device] ||
            device.readWriteTextureSupport < MTLReadWriteTextureTier2) {
            return false;
        }
        auto d = [MTLFXSpatialScalerDescriptor new];
        d.colorTextureFormat = input.pixelFormat;
        d.outputTextureFormat = output.pixelFormat;
        d.inputWidth = input.width;
        d.inputHeight = input.height;
        d.outputWidth = output.width;
        d.outputHeight = output.height;
        d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        scaler = [d newSpatialScalerWithDevice:device];
        if (!scaler) {
            return false;
        }
        color = scratch(input, scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
        scaled = scratch(output, scaler.outputTextureUsage | MTLTextureUsageShaderRead);
        auto lib = library(device);
        prepare = pipeline(lib, @"prepare");
        merge = pipeline(lib, @"composite");
        return color && scaled && prepare && merge;
    }

  public:
    // Only call between encoders. Preparation joins the renderer's explicit
    // fence chain before MetalFX reads a tracked copy of the input.
    bool encode(id<MTLCommandBuffer> command, id<MTLTexture> input, id<MTLTexture> output,
                auto& order) {
        constexpr auto both = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        if (!valid(input, command.device) || !valid(output, command.device) ||
            !(input.usage & MTLTextureUsageShaderRead) || (output.usage & both) != both ||
            input.width >= output.width || input.height >= output.height) {
            return false;
        }
        std::lock_guard guard(lock);
        if (!configure(command.commandQueue, input, output)) {
            return false;
        }
        order.barrier();
        auto prep = [command computeCommandEncoder];
        if (!prep) {
            return false;
        }
        prep.label = @"MetalFX perceptual HDR input";
        order.wait(prep);
        [prep setComputePipelineState:prepare];
        [prep setTexture:input atIndex:0];
        [prep setTexture:color atIndex:1];
        [prep dispatchThreads:MTLSizeMake(input.width, input.height, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        order.finish(prep);
        order.barrier();
        scaler.colorTexture = color;
        scaler.inputContentWidth = color.width;
        scaler.inputContentHeight = color.height;
        scaler.outputTexture = scaled;
        [scaler encodeToCommandBuffer:command];
        auto enc = [command computeCommandEncoder];
        if (!enc) {
            return false;
        }
        enc.label = @"MetalFX HDR color with translated alpha";
        order.wait(enc);
        [enc setComputePipelineState:merge];
        [enc setTexture:scaled atIndex:0];
        [enc setTexture:output atIndex:1];
        [enc dispatchThreads:MTLSizeMake(output.width, output.height, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        order.finish(enc);
        order.barrier();
        return true;
    }
};
} // namespace martini::xbox
