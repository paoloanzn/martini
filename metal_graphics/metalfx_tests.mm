#include "metalfx_temporal.hpp"
#include "metalfx_upscaling.hpp"
#include "render_targets.hpp"
#include "temporal_reconstruction.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace martini::xbox;
using Pixel = std::array<__fp16, 4>;
constexpr unsigned width = 1280, height = 720, fullWidth = 1920, fullHeight = 1080;
constexpr unsigned bands = 8;
constexpr float levels[bands] = {.001f, .125f, .5f, 4.f, 64.f, 512.f, 2048.f, 32768.f};

id<MTLTexture> image(id<MTLDevice> device, unsigned w, unsigned h) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                   width:w
                                                                  height:h
                                                               mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    desc.storageMode = MTLStorageModeShared;
    auto result = [device newTextureWithDescriptor:desc];
    if (!result) {
        throw std::runtime_error("cannot allocate test image");
    }
    return result;
}

void check(const std::vector<Pixel>& output, const std::vector<Pixel>& reference, unsigned frame) {
    for (size_t i = 0; i < output.size(); ++i) {
        if (output[i][3] != reference[i][3]) {
            throw std::runtime_error("overwrote translated alpha");
        }
        // Keep comparisons away from edges. The spatial filter can change
        // samples around discontinuities and varies between GPU families.
        unsigned x = i % fullWidth;
        if (x % (fullWidth / bands) != fullWidth / (2 * bands)) {
            continue;
        }
        float expected = levels[(x * bands / fullWidth + frame) % bands];
        for (unsigned c = 0; c < 3; ++c) {
            float actual = output[i][c];
            if (!std::isfinite(actual) || std::abs(actual - expected) > 0.04f * expected) {
                std::fprintf(stderr, "frame %u x %u channel %u got %f expected %f\n", frame, x, c,
                             actual, expected);
                throw std::runtime_error("flat HDR region changed");
            }
            expected *= .5f;
        }
    }
}

id<MTLTexture> profileView(id<MTLDevice> device, size_t i) {
    using T = TemporalReconstruction;
    auto format = T::formats[i];
    bool full = i == T::history || i == T::confidence || i >= T::output;
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:i == T::exposure ? 1
                                                                         : full ? fullWidth
                                                                                : width
                                                                  height:i == T::exposure ? 1
                                                                         : full ? fullHeight
                                                                                : height
                                                               mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (full) {
        desc.usage |= MTLTextureUsageShaderWrite;
    }
    desc.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:desc];
}

// Exercise the real depth/stencil alias and ping-pong allocations without
// loading a title shader or changing the textures used by the HDR test.
void checkProfile(id<MTLDevice> device) {
    using T = TemporalReconstruction;
    std::vector<id<MTLTexture>> views(T::formats.size());
    for (size_t i = 0; i < views.size(); ++i) {
        auto format = T::formats[i];
        if (!format) {
            continue;
        }
        if (i == T::stencil) {
            views[i] = [views[T::depth] newTextureViewWithPixelFormat:format];
            continue;
        }
        views[i] = profileView(device, i);
    }
    auto expect = [&](bool admitted) {
        if (T::accepts(views) != admitted) {
            throw std::runtime_error("unexpected temporal reconstruction admission");
        }
    };
    expect(true);
    std::swap(views[T::history], views[T::nextHistory]);
    std::swap(views[T::confidence], views[T::nextConfidence]);
    expect(true);
    auto reject = [&](unsigned slot, id<MTLTexture> replacement) {
        auto original = views[slot];
        views[slot] = replacement;
        expect(false);
        views[slot] = original;
    };
    reject(T::history, views[T::input]); // First frame uses current color as history.
    reject(T::motion, nil);
    reject(17, views[T::output]); // Packed-history permutation.
    reject(T::nextConfidence, views[T::confidence]);
    reject(T::output, [views[T::history] newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float]);
    reject(T::input, image(device, fullWidth, fullHeight));
    views.pop_back();
    expect(false);
}

void checkTemporalColor(const std::vector<Pixel>& result, const std::vector<Pixel>& reference,
                        unsigned frame) {
    if (frame == 2 || frame == 3) {
        if (result != reference) {
            throw std::runtime_error("bad camera or exposure changed scene");
        }
    } else {
        auto pixel = result[result.size() / 2 + fullWidth / 2];
        if (!(std::abs(float(pixel[0]) - 4.f) < .125f) || pixel[3] != reference[0][3]) {
            throw std::runtime_error("temporal RGB or alpha mismatch");
        }
    }
}

// A CPU upload is only a prediction of GPU camera state. Overwrite one word
// after the upload, then ensure the whole translated image survives intact.
void checkTemporal(id<MTLDevice> device) {
    using T = TemporalReconstruction;
    if (![MTLFXTemporalScalerDescriptor supportsDevice:device]) {
        return;
    }
    auto queue = [device newCommandQueue];
    std::vector<id<MTLTexture>> views(T::formats.size());
    auto make = [&](unsigned slot, unsigned w, unsigned h) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:T::formats[slot]
                                                                    width:w
                                                                   height:h
                                                                mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;
        if (slot == T::depth) {
            d.usage |= MTLTextureUsageRenderTarget;
            d.storageMode = MTLStorageModePrivate;
        }
        views[slot] = [device newTextureWithDescriptor:d];
    };
    make(T::depth, width, height);
    make(T::motion, width, height);
    make(T::exposure, 1, 1);
    views[T::input] = image(device, width, height);
    views[T::output] = image(device, fullWidth, fullHeight);
    std::vector<Pixel> source(width * height, Pixel{4, 2, 1, 1});
    std::vector<uint32_t> motion(width * height);
    std::vector<Pixel> reference(fullWidth * fullHeight, Pixel{.75f, 1, 1, .625f}),
        result(reference.size());
    auto region = MTLRegionMake2D(0, 0, width, height);
    auto full = MTLRegionMake2D(0, 0, fullWidth, fullHeight);
    [views[T::input] replaceRegion:region
                       mipmapLevel:0
                         withBytes:source.data()
                       bytesPerRow:width * sizeof(Pixel)];
    [views[T::motion] replaceRegion:region
                        mipmapLevel:0
                          withBytes:motion.data()
                        bytesPerRow:width * 4];
    auto bytes = [&](size_t n) {
        return MetalFXTemporal::View{
            [device newBufferWithLength:n options:MTLResourceStorageModeShared], 0, n};
    };
    MetalFXTemporal::Upload upload{bytes(208), bytes(208), bytes(16), {}};
    upload.camera = upload.dest;
    auto values = static_cast<float*>(upload.source.buffer.contents);
    values[0] = width;
    values[1] = height;
    values[8] = fullWidth;
    values[9] = fullHeight;
    values[45] = 1;
    auto gain = static_cast<float*>(upload.gain.buffer.contents);
    gain[0] = 256;
    gain[1] = 1.f / 256;
    MetalFXTemporal effect;
    for (unsigned frame = 0; frame < 5; ++frame) {
        auto cb = [queue commandBuffer];
        EncoderOrder order(device);
        float exposure[4] = {frame == 3 ? 1.f : .0002f};
        [views[T::exposure] replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                              mipmapLevel:0
                                withBytes:exposure
                              bytesPerRow:16];
        [views[T::output] replaceRegion:full
                            mipmapLevel:0
                              withBytes:reference.data()
                            bytesPerRow:fullWidth * sizeof(Pixel)];
        values[16] = frame % 2 ? -.25f : .25f;
        values[47] = std::bit_cast<float>(frame + 1);
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture = views[T::depth];
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        pass.depthAttachment.clearDepth = .25;
        [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
        auto copy = [cb blitCommandEncoder];
        [copy copyFromBuffer:upload.source.buffer
                 sourceOffset:0
                     toBuffer:upload.dest.buffer
            destinationOffset:0
                         size:208];
        if (frame == 2) {
            [copy fillBuffer:upload.dest.buffer range:NSMakeRange(64, 4) value:0];
        }
        [copy endEncoding];
        if (!effect.encode(cb, views, upload, order)) {
            throw std::runtime_error("failed to encode temporal scaling");
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("temporal command failed");
        }
        [views[T::output] getBytes:result.data()
                       bytesPerRow:fullWidth * sizeof(Pixel)
                        fromRegion:full
                       mipmapLevel:0];
        checkTemporalColor(result, reference, frame);
    }
}

void run(id<MTLDevice> device) {
    @autoreleasepool {
        checkProfile(device);
    }
    @autoreleasepool {
        checkTemporal(device);
    }
    auto queue = [device newCommandQueue];
    auto input = image(device, width, height);
    auto output = image(device, fullWidth, fullHeight);
    std::vector<Pixel> source(width * height), reference(fullWidth * fullHeight),
        result(reference.size());
    MetalFXUpscaling effect;
    for (unsigned frame = 0; frame < 3; ++frame) {
        for (size_t i = 0; i < source.size(); ++i) {
            float v = levels[(i % width * bands / width + frame) % bands];
            source[i] = {__fp16(v), __fp16(v * .5f), __fp16(v * .25f), 1.f};
        }
        for (size_t i = 0; i < reference.size(); ++i) {
            reference[i] = {0, 0, 0, __fp16(int(i % 255) - 128 + int(frame))};
        }
        [input replaceRegion:MTLRegionMake2D(0, 0, width, height)
                 mipmapLevel:0
                   withBytes:source.data()
                 bytesPerRow:width * sizeof(Pixel)];
        [output replaceRegion:MTLRegionMake2D(0, 0, fullWidth, fullHeight)
                  mipmapLevel:0
                    withBytes:reference.data()
                  bytesPerRow:fullWidth * sizeof(Pixel)];
        auto cb = [queue commandBuffer];
        EncoderOrder order(frame ? device : nil);
        if (effect.encode(cb, output, input, order) || effect.encode(cb, input, nil, order)) {
            throw std::runtime_error("accepted invalid reconstruction");
        }
        if (!effect.encode(cb, input, output, order)) {
            throw std::runtime_error("failed to encode spatial scaling");
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(cb.error.localizedDescription.UTF8String
                                         ?: "Metal command failed");
        }
        [output getBytes:result.data()
             bytesPerRow:fullWidth * sizeof(Pixel)
              fromRegion:MTLRegionMake2D(0, 0, fullWidth, fullHeight)
             mipmapLevel:0];
        check(result, reference, frame);
    }
}
} // namespace

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device || ![MTLFXSpatialScalerDescriptor supportsDevice:device] ||
            device.readWriteTextureSupport < MTLReadWriteTextureTier2) {
            return 77;
        }
        try {
            run(device);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
