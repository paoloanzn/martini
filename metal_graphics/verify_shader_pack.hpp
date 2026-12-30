#pragma once

#include "shader_translation/metal_program.hpp"

#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>

namespace martini::xbox {
// Verification is deliberately separate from a timed dispatch. Give the
// candidate a copy of every writable view, then bind the original resources
// for the translated kernel. Only the latter reaches subsequent passes.
class PackCheck {
    static constexpr size_t limit = 64u << 20;
    using Range = std::array<uint32_t, 8>;
    struct Output {
        id<MTLBuffer> candidate = nil, reference = nil;
        id<MTLTexture> texture = nil, original = nil;
        size_t bytes = 0;
        MTLSize size{};
        size_t row = 0;
    };
    std::vector<Output> outputs;
    std::vector<id<MTLTexture>> textures;
    id<MTLBuffer> buffer = nil;
    uint32_t scratchSlots = 0;
    size_t offset = 0;

    static size_t pixelSize(MTLPixelFormat format) {
        switch (format) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Uint:
            return 1;
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
            return 2;
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA8Unorm:
            return 4;
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA16Float:
            return 8;
        case MTLPixelFormatRGBA32Float:
            return 16;
        default:
            return 0;
        }
    }
    bool allocate(id<MTLDevice> device, size_t bytes) {
        if (!bytes || bytes > limit) {
            return false;
        }
        auto& dst = outputs.emplace_back();
        dst.bytes = bytes;
        dst.candidate = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        dst.reference = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        return dst.candidate && dst.reference;
    }
    bool mirror(id<MTLTexture> src, bool atomic) {
        auto type = src.textureType;
        if (!src || (type != MTLTextureType2D && type != MTLTextureType3D) ||
            src.mipmapLevelCount != 1 || src.framebufferOnly ||
            src.storageMode == MTLStorageModeMemoryless) {
            return false;
        }
        auto row = (pixelSize(src.pixelFormat) * src.width + 255) & ~size_t(255);
        if (!row || !allocate(src.device, row * src.height * src.depth)) {
            return false;
        }
        auto& dst = outputs.back();
        // Blits skip row padding. Keep padding deterministic for byte comparisons.
        std::memset(dst.candidate.contents, 0, dst.bytes);
        std::memset(dst.reference.contents, 0, dst.bytes);
        dst.size = MTLSizeMake(src.width, src.height, src.depth);
        dst.row = row;
        dst.original = src;
        auto d = [MTLTextureDescriptor new];
        d.textureType = type;
        d.pixelFormat = src.pixelFormat;
        d.width = src.width;
        d.height = src.height;
        d.depth = src.depth;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                  (src.usage & MTLTextureUsageShaderAtomic);
        // Some devices omit the atomic creation hint from reported usage.
        // Another argument can perform atomics through this same output.
        if (atomic) {
            d.usage |= MTLTextureUsageShaderAtomic;
        }
        d.storageMode = MTLStorageModePrivate;
        dst.texture = [src.device newTextureWithDescriptor:d];
        return dst.texture != nil;
    }
    bool bindImages(const shader::MetalProgram& program,
                    const std::vector<id<MTLTexture>>& images) {
        textures = images;
        for (size_t i = 0; i < images.size(); ++i) {
            if (!program.images[i].writable) {
                continue;
            }
            auto src = images[i];
            if (textures[i] != src) {
                continue;
            }
            bool atomic = false;
            for (size_t j = 0; j < images.size(); ++j) {
                atomic |= images[j] == src && program.images[j].atomic;
            }
            if (!mirror(src, atomic)) {
                return false;
            }
            // Multiple arguments can refer to one output (depth store and atomic max).
            for (size_t j = 0; j < images.size(); ++j) {
                if (images[j] == src) {
                    textures[j] = outputs.back().texture;
                }
            }
        }
        return !outputs.empty();
    }
    bool mapAliases(size_t count, size_t length) {
        // A single output can also be the input of an in-place operation.
        // Recreate every contained view on the same scratch allocation.
        for (size_t i = 0; i < count; ++i) {
            size_t start = ranges[i][0], end = start + ranges[i][1];
            if (inputs[i] != buffer || !ranges[i][1] || start >= offset + length || end <= offset) {
                continue;
            }
            if (start < offset || end > offset + length) {
                return false;
            }
            scratchSlots |= 1u << i;
        }
        return true;
    }
    static void read(id<MTLBlitCommandEncoder> blit, const Output& out, bool native) {
        [blit copyFromTexture:native ? out.texture : out.original
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:out.size
                            toBuffer:native ? out.candidate : out.reference
                   destinationOffset:0
              destinationBytesPerRow:out.row
            destinationBytesPerImage:out.row * out.size.height];
    }

  public:
    bool ready = false;
    std::array<uint32_t, 3> grid{};
    std::array<Range, 29> ranges{};
    std::array<id<MTLBuffer>, 29> inputs{};
    static bool supported(const shader::MetalProgram& p) {
        return !p.bufferTable && !p.heapBuffers && !p.globalMemory && !p.atomicLocks &&
               p.heapTextures.empty() && p.querySources.empty() && p.buffers.size() <= 29 &&
               p.images.size() <= 32 && !p.heapSamplers;
    }
    bool prepare(const shader::MetalProgram& p, const std::vector<id<MTLTexture>>& images) {
        if (images.size() != p.images.size()) {
            return false;
        }
        if (!p.writableBuffers) {
            return bindImages(p, images);
        }
        if (!std::has_single_bit(p.writableBuffers) || !images.empty()) {
            return false;
        }
        unsigned slot = std::countr_zero(p.writableBuffers);
        if (slot >= p.buffers.size()) {
            return false;
        }
        buffer = inputs[slot];
        offset = ranges[slot][0];
        size_t length = ranges[slot][1];
        return buffer && (offset | length) % 4 == 0 && offset + length <= buffer.length &&
               mapAliases(p.buffers.size(), length) && allocate(buffer.device, length);
    }
    void initialize(id<MTLBlitCommandEncoder> blit) const {
        for (auto& out : outputs) {
            if (buffer) {
                [blit copyFromBuffer:buffer
                         sourceOffset:offset
                             toBuffer:out.candidate
                    destinationOffset:0
                                 size:out.bytes];
            } else {
                [blit copyFromTexture:out.original toTexture:out.texture];
            }
        }
    }
    void bind(id<MTLComputeCommandEncoder> enc, unsigned count,
              const std::vector<id<MTLTexture>>& images, bool native) const {
        auto views = ranges;
        for (unsigned i = 0; i < count; ++i) {
            auto resource = inputs[i];
            if (native && (scratchSlots & (1u << i))) {
                views[i][0] -= offset;
                resource = outputs[0].candidate;
            }
            [enc setBuffer:resource offset:0 atIndex:i];
        }
        if (count) {
            [enc setBytes:views.data() length:count * sizeof(Range) atIndex:30];
        }
        for (unsigned i = 0; i < images.size(); ++i) {
            [enc setTexture:native ? textures[i] : images[i] atIndex:i];
        }
    }
    static bool compare(const Output& out, size_t index, uint64_t frame, const std::string& hash) {
        auto expected = static_cast<const uint8_t*>(out.reference.contents);
        auto actual = static_cast<const uint8_t*>(out.candidate.contents);
        if (!std::memcmp(expected, actual, out.bytes)) {
            return true;
        }
        size_t first = out.bytes, count = 0;
        for (size_t i = 0; i < out.bytes; i += 4) {
            if (std::memcmp(expected + i, actual + i, 4)) {
                first = std::min(first, i);
                ++count;
            }
        }
        uint32_t left, right;
        std::memcpy(&left, expected + first, 4);
        std::memcpy(&right, actual + first, 4);
        std::fprintf(stderr,
                     "shader difference: frame=%llu shader=%s output=%zu words=%zu first_byte=%zu "
                     "reference=%08x candidate=%08x\n",
                     frame, hash.c_str(), index, count, first, left, right);
        return false;
    }
    void finish(id<MTLCommandBuffer> command, id<MTLBlitCommandEncoder> blit, uint64_t frame,
                std::string hash) const {
        for (auto& out : outputs) {
            if (buffer) {
                [blit copyFromBuffer:buffer
                         sourceOffset:offset
                             toBuffer:out.reference
                    destinationOffset:0
                                 size:out.bytes];
            } else {
                read(blit, out, true);
                read(blit, out, false);
            }
        }
        auto results = outputs;
        auto shape = grid;
        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            size_t bytes = 0, mismatches = 0;
            bool completed = done.status == MTLCommandBufferStatusCompleted;
            if (completed) {
                for (size_t i = 0; i < results.size(); ++i) {
                    bytes += results[i].bytes;
                    mismatches += !compare(results[i], i, frame, hash);
                }
            }
            std::fprintf(stderr,
                         "shader check: frame=%llu shader=%s bytes=%zu outputs=%zu mismatches=%zu "
                         "completed=%d grid=%ux%ux%u\n",
                         frame, hash.c_str(), bytes, results.size(), mismatches, int(completed),
                         shape[0], shape[1], shape[2]);
        }];
    }
};
} // namespace martini::xbox
