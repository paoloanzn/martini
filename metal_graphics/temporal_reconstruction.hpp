#pragma once

#include "pipeline_shaders.hpp"

#import <Metal/Metal.h>

namespace martini::xbox {
// This is one observed permutation, not a generic upscale detector. Slot 15 is
// the composited scene. Slots 18 and 16 become next frame's slots 6 and 9.
// Replacing only the visible RGB must preserve all three original writes.
struct TemporalReconstruction {
    static constexpr ShaderDigest shaderID{0x22, 0xf4, 0x97, 0x12, 0x93, 0xb8, 0xfd, 0xcc,
                                           0x8a, 0xa4, 0xa0, 0x9b, 0xc7, 0x6f, 0xc6, 0x1b,
                                           0x86, 0x02, 0x1b, 0x9c, 0x10, 0x47, 0x22, 0x45,
                                           0x1e, 0x26, 0xdb, 0xca, 0xc7, 0xce, 0x1d, 0x7d};
    static constexpr ShaderDigest interfaceID{0x12, 0x28, 0x8d, 0x2d, 0x29, 0x15, 0x63, 0x61,
                                              0x8f, 0x1c, 0xac, 0xe6, 0x4d, 0x4e, 0x62, 0x29,
                                              0x71, 0x8d, 0xdc, 0x18, 0x7b, 0x27, 0x5c, 0xd0,
                                              0x6a, 0xce, 0xe3, 0x5c, 0x1d, 0x5f, 0xd0, 0x86};
    static constexpr unsigned exposure = 0, input = 1, depth = 2, motion = 4, history = 6,
                              stencil = 7, confidence = 9, output = 15, nextConfidence = 16,
                              nextHistory = 18;
    static constexpr std::array<MTLPixelFormat, 21> formats{
        MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA16Float,  MTLPixelFormatDepth32Float_Stencil8,
        MTLPixelFormatRGBA8Unorm,  MTLPixelFormatRG16Float,    MTLPixelFormatR8Unorm,
        MTLPixelFormatRGBA16Float, MTLPixelFormatX32_Stencil8, MTLPixelFormatR8Unorm,
        MTLPixelFormatR8Unorm,     MTLPixelFormatInvalid,      MTLPixelFormatInvalid,
        MTLPixelFormatInvalid,     MTLPixelFormatInvalid,      MTLPixelFormatInvalid,
        MTLPixelFormatRGBA16Float, MTLPixelFormatR8Unorm,      MTLPixelFormatInvalid,
        MTLPixelFormatRGBA16Float, MTLPixelFormatInvalid,      MTLPixelFormatInvalid};

    static id<MTLTexture> allocation(id<MTLTexture> texture, id<MTLDevice> device, size_t i) {
        const bool fullResolution = i == history || i == confidence || i >= output;
        const auto width = i == exposure ? 1u : fullResolution ? 1920u : 1280u;
        const auto height = i == exposure ? 1u : fullResolution ? 1080u : 720u;
        const auto usage = i >= output ? MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
        if (!texture || texture.device != device || texture.pixelFormat != formats[i] ||
            texture.textureType != MTLTextureType2D || texture.width != width ||
            texture.height != height || texture.sampleCount != 1 || texture.mipmapLevelCount != 1 ||
            texture.framebufferOnly || !(texture.usage & usage)) {
            return nil;
        }
        auto root = texture;
        while (auto parent = root.parentTexture) {
            root = parent;
        }
        // Do not infer independence from different view handles or heap offsets.
        // Depth and stencil are the sole intentional pair of aliases.
        if (root.heap || root.buffer || root.iosurface ||
            root.storageMode == MTLStorageModeMemoryless ||
            root.hazardTrackingMode == MTLHazardTrackingModeUntracked) {
            return nil;
        }
        return root;
    }
    static bool distinct(id<MTLTexture> const* roots, size_t i) {
        for (size_t j = 0; j < i; ++j) {
            if ((roots[j] == roots[i]) != (i == stencil && j == depth)) {
                return false;
            }
        }
        return true;
    }
    // Scope the proof to one dispatch. Never carry a view or assume the lifetime
    // of an old guest descriptor across a remap, frame or encoder boundary.
    static bool accepts(const std::vector<id<MTLTexture>>& images) {
        if (images.size() != formats.size() || !images[input]) {
            return false;
        }
        id<MTLTexture> roots[formats.size()] = {};
        for (size_t i = 0; i < images.size(); ++i) {
            auto texture = images[i];
            if (formats[i] == MTLPixelFormatInvalid) {
                if (texture) {
                    return false;
                }
                continue;
            }
            roots[i] = allocation(texture, images[input].device, i);
            if (!roots[i] || !distinct(roots, i)) {
                return false;
            }
        }
        return true;
    }
};
template <class Work>
bool matchesUpscale(const PipelineShader& stage, const shader::MetalProgram& program,
                    const Work& work, const std::vector<id<MTLTexture>>& images) {
    using T = TemporalReconstruction;
    if (stage.stage != ShaderStage::compute || stage.digest != T::shaderID ||
        stage.stages.empty() || stage.stages.front().threads != std::array<uint32_t, 3>{8, 8, 1} ||
        work.kind != Work::dispatch || work.records.args || work.records.counter ||
        work.args != std::array<uint32_t, 5>{240, 135, 1, 0, 0} || program.groupsPerDispatch != 1 ||
        program.checksLightness || program.images.size() != T::formats.size() ||
        program.buffers.size() != 5) {
        return false;
    }
    try {
        return computeInterfaceKey(program) == T::interfaceID && T::accepts(images);
    } catch (const shader::Error&) {
        return false;
    }
}
} // namespace martini::xbox
