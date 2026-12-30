#pragma once
#include "temporal_reconstruction.hpp"

#import <MetalFX/MetalFX.h>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

namespace martini::xbox {
// Diagnostic only. MetalFX needs the jitter on the CPU before submission.
// The guest writes it through a GPU copy, so retain the matching upload
// allocation until this command's dispatch, never inspect the GPU destination.
// Check every word again on the GPU before allowing any visible change.
class MetalFXTemporal {
    using T = TemporalReconstruction;
    using Camera = std::array<uint32_t, 52>;

  public:
    struct View {
        id<MTLBuffer> buffer = nil;
        size_t offset = 0, bytes = 0;
        bool valid(id<MTLDevice> device, size_t size) const {
            return buffer && buffer.device == device && bytes == size && offset % 4 == 0 &&
                   offset <= buffer.length && size <= buffer.length - offset;
        }
    };
    struct Upload {
        View source{}, dest{}, gain{}, camera{};
        void bind(unsigned index, View view) {
            if (index == 1) {
                gain = view;
            } else if (index == 3) {
                camera = view;
            }
        }
        bool read(id<MTLDevice> device, Camera& words) const {
            if (!source.valid(device, sizeof(words)) || !dest.valid(device, sizeof(words)) ||
                !gain.valid(device, 16) || !camera.valid(device, sizeof(words)) ||
                camera.buffer != dest.buffer || camera.offset != dest.offset ||
                source.buffer.storageMode != MTLStorageModeShared || source.buffer == dest.buffer ||
                !source.buffer.contents) {
                return false;
            }
            std::memcpy(words.data(),
                        static_cast<const char*>(source.buffer.contents) + source.offset,
                        sizeof(words));
            auto f = [&](size_t i) { return std::bit_cast<float>(words[i]); };
            return f(0) == 1280 && f(1) == 720 && f(8) == 1920 && f(9) == 1080 &&
                   std::abs(f(16)) <= 0.5f && std::abs(f(17)) <= 0.5f && !words[25] && f(45) == 1 &&
                   f(46) == 0;
        }
    };

  private:
    std::mutex lock;
    id<MTLCommandQueue> queue = nil;
    id<MTLFXTemporalScaler> scaler = nil;
    id<MTLComputePipelineState> prepare = nil, merge = nil;
    id<MTLTexture> exposure = nil, scaled = nil;
    // Keep only the completion of our check. Retaining a guest command
    // could pin unrelated maps until the next successful match.
    std::shared_ptr<std::atomic_bool> previous;
    uint32_t last = 0;
    static id<MTLTexture> texture(id<MTLDevice> device, MTLPixelFormat format, unsigned w,
                                  unsigned h, MTLTextureUsage usage) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                    width:w
                                                                   height:h
                                                                mipmapped:NO];
        d.usage = usage;
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        return [device newTextureWithDescriptor:d];
    }
    static id<MTLLibrary> library(id<MTLDevice> device) {
        static constexpr auto code = R"(
#include <metal_stdlib>
using namespace metal;
kernel void prepare(texture2d<float,access::read> meter [[texture(0)]],
                    texture2d<half,access::write> exposure [[texture(1)]],
                    device const float *gain [[buffer(0)]],
                    device const uint *actual [[buffer(1)]],
                    constant uint *expected [[buffer(2)]],
                    device uint *valid [[buffer(3)]]) {
    // The guest applies the frame gain to a one-pixel exposure estimate.
    float e = meter.read(uint2(0)).r * gain[0];
    bool ok = e >= .001f && e <= 1.f && gain[0] > 0 &&
              abs(gain[0] * gain[1] - 1.f) < 1e-5f;
    bool match = true;
    for (uint i = 0; i < 52; ++i) match &= actual[i] == expected[i];
    *valid = match ? uint(ok) : 2u;
    exposure.write(half4(ok ? half(e) : 1.h), uint2(0));
}
kernel void composite(texture2d<half,access::read> scaled [[texture(0)]],
                      texture2d<half,access::read_write> scene [[texture(1)]],
                      device const uint *valid [[buffer(0)]],
                      uint2 p [[thread_position_in_grid]]) {
    if (*valid != 1u) return;
    half3 rgb = scaled.read(p).rgb;
    if(all(isfinite(rgb))) scene.write(half4(rgb, scene.read(p).a), p);
})";
        auto options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        return [device newLibraryWithSource:@(code) options:options error:nil];
    }
    static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString* name) {
        auto fn = [lib newFunctionWithName:name];
        return fn ? [lib.device newComputePipelineStateWithFunction:fn error:nil] : nil;
    }
    bool configure(id<MTLCommandQueue> target) {
        if (queue) {
            return queue == target && scaler && prepare && merge && scaled && exposure;
        }
        queue = target;
        auto device = target.device;
        if (![MTLFXTemporalScalerDescriptor supportsDevice:device] ||
            device.readWriteTextureSupport < MTLReadWriteTextureTier2) {
            return false;
        }
        auto d = [MTLFXTemporalScalerDescriptor new];
        d.inputWidth = 1280;
        d.inputHeight = 720;
        d.outputWidth = 1920;
        d.outputHeight = 1080;
        d.colorTextureFormat = T::formats[T::input];
        d.depthTextureFormat = T::formats[T::depth];
        d.motionTextureFormat = T::formats[T::motion];
        d.outputTextureFormat = T::formats[T::output];
        d.autoExposureEnabled = NO;
        scaler = [d newTemporalScalerWithDevice:device];
        if (!scaler) {
            return false;
        }
        exposure = texture(device, MTLPixelFormatR16Float, 1, 1,
                           MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        scaled = texture(device, d.outputTextureFormat, 1920, 1080,
                         scaler.outputTextureUsage | MTLTextureUsageShaderRead);
        auto lib = library(device);
        prepare = pipeline(lib, @"prepare");
        merge = pipeline(lib, @"composite");
        return prepare && merge && scaled && exposure;
    }
    bool accepts(const std::vector<id<MTLTexture>>& images) const {
        auto check = [&](unsigned i, MTLTextureUsage required) {
            return T::allocation(images[i], queue.device, i) &&
                   (images[i].usage & required) == required;
        };
        return check(T::exposure, MTLTextureUsageShaderRead) &&
               check(T::input, scaler.colorTextureUsage) &&
               check(T::depth, scaler.depthTextureUsage) &&
               check(T::motion, scaler.motionTextureUsage) &&
               check(T::output, MTLTextureUsageShaderRead);
    }
    bool reset(uint32_t frame) const {
        // Never block a submitting thread waiting for the previous frame.
        return !previous || !previous->load() || last + 1 != frame;
    }
    void report(id<MTLCommandBuffer> command, id<MTLBuffer> flag, bool fresh) {
        auto accepted = std::make_shared<std::atomic_bool>(false);
        previous = accepted;
        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status != MTLCommandBufferStatusCompleted) {
                return;
            }
            static constexpr std::array messages{
                "invalid exposure, retaining translation", "temporal RGB applied (history)",
                "stale camera, retaining translation", "temporal RGB applied (reset)"};
            static std::once_flag once[messages.size()];
            auto status = *static_cast<const uint32_t*>(flag.contents);
            accepted->store(status == 1);
            auto i = status == 1 && fresh ? 3u : status;
            if (i < messages.size()) {
                std::call_once(once[i],
                               [i] { std::fprintf(stderr, "MetalFX: %s\n", messages[i]); });
            }
        }];
    }
    void scale(id<MTLCommandBuffer> command, const std::vector<id<MTLTexture>>& images,
               const Camera& words) {
        scaler.colorTexture = images[T::input];
        scaler.depthTexture = images[T::depth];
        scaler.motionTexture = images[T::motion];
        scaler.exposureTexture = exposure;
        scaler.outputTexture = scaled;
        scaler.inputContentWidth = 1280;
        scaler.inputContentHeight = 720;
        scaler.depthReversed = YES;
        scaler.preExposure = 1.f;
        scaler.motionVectorScaleX = 1.f;
        scaler.motionVectorScaleY = 1.f;
        // Guest texel coordinates subtract b3's offsets. MetalFX takes
        // the corresponding offset of the image, in source pixels.
        scaler.jitterOffsetX = -std::bit_cast<float>(words[16]);
        scaler.jitterOffsetY = -std::bit_cast<float>(words[17]);
        [scaler encodeToCommandBuffer:command];
        // The command retains its inputs. The persistent scaler should
        // keep its own history, never a guest allocation from this frame.
        scaler.colorTexture = nil;
        scaler.depthTexture = nil;
        scaler.motionTexture = nil;
    }

  public:
    bool encode(id<MTLCommandBuffer> command, const std::vector<id<MTLTexture>>& images,
                const Upload& upload, auto& order) {
        Camera words{};
        if (images.size() != T::formats.size() || images[T::input].device != command.device ||
            !upload.read(command.device, words)) {
            return false;
        }
        std::lock_guard guard(lock);
        if (!configure(command.commandQueue) || !accepts(images)) {
            return false;
        }
        auto flag = [command.device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!flag) {
            return false;
        }
        order.barrier();
        auto enc = [command computeCommandEncoder];
        if (!enc) {
            return false;
        }
        enc.label = @"MetalFX check camera and prepare exposure";
        order.wait(enc);
        [enc setComputePipelineState:prepare];
        [enc setTexture:images[T::exposure] atIndex:0];
        [enc setTexture:exposure atIndex:1];
        [enc setBuffer:upload.gain.buffer offset:upload.gain.offset atIndex:0];
        [enc setBuffer:upload.camera.buffer offset:upload.camera.offset atIndex:1];
        [enc setBytes:words.data() length:sizeof(words) atIndex:2];
        [enc setBuffer:flag offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        order.finish(enc);
        order.barrier();
        bool fresh = reset(words[47]);
        scaler.reset = fresh;
        previous.reset();
        scale(command, images, words);
        auto mergeEncoder = [command computeCommandEncoder];
        if (!mergeEncoder) {
            return false;
        }
        mergeEncoder.label = @"MetalFX temporal RGB with translated alpha";
        order.wait(mergeEncoder);
        [mergeEncoder setComputePipelineState:merge];
        [mergeEncoder setTexture:scaled atIndex:0];
        [mergeEncoder setTexture:images[T::output] atIndex:1];
        [mergeEncoder setBuffer:flag offset:0 atIndex:0];
        [mergeEncoder dispatchThreads:MTLSizeMake(1920, 1080, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        order.finish(mergeEncoder);
        order.barrier();
        report(command, flag, fresh);
        last = words[47];
        return true;
    }
};
} // namespace martini::xbox
