#include "render_targets.hpp"

#include <algorithm>
#include <bit>
namespace martini::xbox {
MTLPixelFormat pixelFormat(uint32_t format) {
    switch (format) {
    case 1:
    case 2:
        return MTLPixelFormatRGBA32Float;
    case 3:
        return MTLPixelFormatRGBA32Uint;
    case 4:
        return MTLPixelFormatRGBA32Sint;
    case 9:
    case 10:
        return MTLPixelFormatRGBA16Float;
    case 11:
        return MTLPixelFormatRGBA16Unorm;
    case 12:
        return MTLPixelFormatRGBA16Uint;
    case 13:
        return MTLPixelFormatRGBA16Snorm;
    case 14:
        return MTLPixelFormatRGBA16Sint;
    case 15:
    case 16:
        return MTLPixelFormatRG32Float;
    case 17:
        return MTLPixelFormatRG32Uint;
    case 18:
        return MTLPixelFormatRG32Sint;
    case 19:
    case 20:
    case 44:
    case 45:
        return MTLPixelFormatDepth32Float_Stencil8;
    case 21:
    case 39:
    case 41:
    case 46:
        return MTLPixelFormatR32Float;
    case 22:
    case 47:
        return MTLPixelFormatX32_Stencil8;
    case 23:
    case 24:
    case 89:
        return MTLPixelFormatRGB10A2Unorm;
    case 25:
        return MTLPixelFormatRGB10A2Uint;
    case 26:
        return MTLPixelFormatRG11B10Float;
    case 27:
    case 28:
        return MTLPixelFormatRGBA8Unorm;
    case 29:
        return MTLPixelFormatRGBA8Unorm_sRGB;
    case 30:
        return MTLPixelFormatRGBA8Uint;
    case 31:
        return MTLPixelFormatRGBA8Snorm;
    case 32:
        return MTLPixelFormatRGBA8Sint;
    case 33:
    case 34:
        return MTLPixelFormatRG16Float;
    case 35:
        return MTLPixelFormatRG16Unorm;
    case 36:
        return MTLPixelFormatRG16Uint;
    case 37:
        return MTLPixelFormatRG16Snorm;
    case 38:
        return MTLPixelFormatRG16Sint;
    case 40:
        return MTLPixelFormatDepth32Float;
    case 42:
        return MTLPixelFormatR32Uint;
    case 43:
        return MTLPixelFormatR32Sint;
    case 48:
    case 49:
        return MTLPixelFormatRG8Unorm;
    case 50:
        return MTLPixelFormatRG8Uint;
    case 51:
        return MTLPixelFormatRG8Snorm;
    case 52:
        return MTLPixelFormatRG8Sint;
    case 53:
    case 54:
        return MTLPixelFormatR16Float;
    case 55:
        return MTLPixelFormatDepth16Unorm;
    case 56:
        return MTLPixelFormatR16Unorm;
    case 57:
        return MTLPixelFormatR16Uint;
    case 58:
        return MTLPixelFormatR16Snorm;
    case 59:
        return MTLPixelFormatR16Sint;
    case 60:
    case 61:
        return MTLPixelFormatR8Unorm;
    case 62:
        return MTLPixelFormatR8Uint;
    case 63:
        return MTLPixelFormatR8Snorm;
    case 64:
        return MTLPixelFormatR8Sint;
    case 65:
        return MTLPixelFormatA8Unorm;
    case 67:
        return MTLPixelFormatRGB9E5Float;
    case 70:
    case 71:
        return MTLPixelFormatBC1_RGBA;
    case 72:
        return MTLPixelFormatBC1_RGBA_sRGB;
    case 73:
    case 74:
        return MTLPixelFormatBC2_RGBA;
    case 75:
        return MTLPixelFormatBC2_RGBA_sRGB;
    case 76:
    case 77:
        return MTLPixelFormatBC3_RGBA;
    case 78:
        return MTLPixelFormatBC3_RGBA_sRGB;
    case 79:
    case 80:
        return MTLPixelFormatBC4_RUnorm;
    case 81:
        return MTLPixelFormatBC4_RSnorm;
    case 82:
    case 83:
        return MTLPixelFormatBC5_RGUnorm;
    case 84:
        return MTLPixelFormatBC5_RGSnorm;
    case 87:
    case 88:
    case 90:
    case 92:
        return MTLPixelFormatBGRA8Unorm;
    case 91:
    case 93:
        return MTLPixelFormatBGRA8Unorm_sRGB;
    case 94:
    case 96:
        return MTLPixelFormatBC6H_RGBFloat;
    case 95:
        return MTLPixelFormatBC6H_RGBUfloat;
    case 97:
    case 98:
        return MTLPixelFormatBC7_RGBAUnorm;
    case 99:
        return MTLPixelFormatBC7_RGBAUnorm_sRGB;
    default:
        return MTLPixelFormatInvalid;
    }
}
namespace {
MTLTextureType textureType(const ResourceDesc& desc) {
    bool array = desc.depth > 1;
    if (desc.dimension == 4) {
        return MTLTextureType3D;
    }
    if (desc.samples > 1) {
        return array ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
    }
    if (desc.dimension == 2) {
        return array ? MTLTextureType1DArray : MTLTextureType1D;
    }
    return array ? MTLTextureType2DArray : MTLTextureType2D;
}
} // namespace
id<MTLTexture> newTexture(id<MTLDevice> device, const ResourceDesc& desc, uint32_t format) {
    auto kind = pixelFormat(format);
    if (!kind || desc.dimension < 2 || desc.dimension > 4) {
        return nil;
    }
    auto texture = [MTLTextureDescriptor new];
    texture.textureType = textureType(desc);
    texture.pixelFormat = kind;
    texture.width = desc.width;
    texture.height = desc.height;
    texture.depth = desc.dimension == 4 ? desc.depth : 1;
    texture.arrayLength = desc.dimension == 4 ? 1 : desc.depth;
    texture.mipmapLevelCount = mipCount(desc);
    texture.sampleCount = std::max(desc.samples, 1u);
    texture.storageMode = MTLStorageModePrivate;
    texture.usage = MTLTextureUsagePixelFormatView | MTLTextureUsageShaderRead;
    if (desc.flags & 3) {
        texture.usage |= MTLTextureUsageRenderTarget;
    }
    if (desc.flags & 4) {
        texture.usage |= MTLTextureUsageShaderWrite;
    }
    return [device newTextureWithDescriptor:texture];
}
bool Attachment::describe(const TargetRecord& view, const ResourceDesc& desc) {
    const bool depth = view.marker == 0x56534476;
    if (!depth && view.marker != 0x56545276) {
        return false;
    }
    auto words = view.words;
    format = words[0] ? words[0] : desc.format;
    count = desc.depth;
    if (!view.specified) {
        return true;
    }
    uint32_t type = words[1];
    auto fields = words + (depth ? 3 : 2);
    if (depth && type != 0) {
        ++type;
    }
    level = type == 6 || type == 7 ? 0 : fields[0];
    if (type == 3 || type == 5 || type == 8) {
        first = fields[1];
        count = fields[2];
    } else if (type == 7) {
        first = fields[0];
        count = fields[1];
    } else {
        count = 1;
    }
    return validRange(desc);
}
bool Attachment::validRange(const ResourceDesc& desc) {
    if (count == UINT32_MAX && first < desc.depth) {
        count = desc.depth - first;
    }
    return level < mipCount(desc) && first < desc.depth && count && count <= desc.depth - first;
}
namespace {
void attach(MTLRenderPassAttachmentDescriptor* slot, id<MTLTexture> texture, NSUInteger level,
            NSUInteger index) {
    slot.texture = texture;
    slot.level = level;
    if (texture.textureType == MTLTextureType3D) {
        slot.depthPlane = index;
    } else {
        slot.slice = index;
    }
    slot.loadAction = MTLLoadActionClear;
    slot.storeAction = MTLStoreActionStore;
}
} // namespace
bool ClearTarget::encode(id<MTLCommandBuffer> command, id<MTLTexture> texture) const {
    if (!texture || !(texture.usage & MTLTextureUsageRenderTarget)) {
        return false;
    }
    auto w = std::max<NSUInteger>(1, texture.width >> view.level),
         h = std::max<NSUInteger>(1, texture.height >> view.level);
    for (auto r : rects) {
        if (r.left > 0 || r.top > 0 || r.right < int64_t(w) || r.bottom < int64_t(h)) {
            return false;
        }
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    for (unsigned i = 0; i < view.count; ++i) {
        if (!flags) {
            attach(pass.colorAttachments[0], texture, view.level, view.first + i);
            pass.colorAttachments[0].clearColor =
                MTLClearColorMake(color[0], color[1], color[2], color[3]);
        }
        if (flags & 1) {
            attach(pass.depthAttachment, texture, view.level, view.first + i);
            pass.depthAttachment.clearDepth = depth;
        }
        if (flags & 2) {
            attach(pass.stencilAttachment, texture, view.level, view.first + i);
            pass.stencilAttachment.clearStencil = stencil;
        }
        auto encoder = [command renderCommandEncoderWithDescriptor:pass];
        if (!encoder) {
            return false;
        }
        [encoder endEncoding];
    }
    return true;
}
} // namespace martini::xbox
namespace martini::xbox {
bool CopyEndpoint::describe(const CopyLocation& location, const ResourceDesc& desc) {
    buffer = location.kind == 1;
    if (buffer) {
        footprint = location.footprint;
        auto f = copyElement(footprint.format);
        return desc.dimension == 1 && f.bytes &&
               footprint.rowPitch >=
                   uint64_t(f.bytes) * ((footprint.width + f.block - 1) / f.block);
    }
    if (location.kind || desc.dimension < 2 || desc.dimension > 4) {
        return false;
    }
    auto index = uint32_t(location.footprint.offset);
    auto levels = mipCount(desc);
    level = index % levels;
    slice = index / levels;
    if (level >= 32 || slice >= (desc.dimension == 4 ? 1u : desc.depth)) {
        return false;
    }
    footprint = {0,
                 desc.format,
                 uint32_t(std::max<uint64_t>(1, desc.width >> level)),
                 std::max(1u, desc.height >> level),
                 desc.dimension == 4 ? std::max(1u, unsigned(desc.depth) >> level) : 1u,
                 0};
    return true;
}
uint64_t CopyEndpoint::imagePitch() const {
    auto block = copyElement(footprint.format).block;
    return uint64_t(footprint.rowPitch) * ((footprint.height + block - 1) / block);
}
uint64_t CopyEndpoint::offset() const {
    auto f = copyElement(footprint.format);
    return footprint.offset + uint64_t(origin[0] / f.block) * f.bytes +
           uint64_t(origin[1] / f.block) * footprint.rowPitch + origin[2] * imagePitch();
}
bool CopyEndpoint::contains(const std::array<uint32_t, 3>& area) const {
    const uint32_t extent[]{footprint.width, footprint.height, footprint.depth};
    for (int i = 0; i < 3; ++i) {
        if (!area[i] || origin[i] >= extent[i] || area[i] > extent[i] - origin[i]) {
            return false;
        }
    }
    return true;
}
bool TextureCopy::region(const uint32_t* box) {
    if (box) {
        for (int i = 0; i < 3; ++i) {
            source.origin[i] = box[i];
            area[i] = box[i + 3] - box[i];
        }
    } else {
        auto& f = source.footprint;
        area = {f.width, f.height, f.depth};
    }
    if (source.buffer && !dest.buffer) {
        auto block = copyElement(source.footprint.format).block;
        if (block > 1) {
            area[0] = std::min(area[0], dest.footprint.width);
            area[1] = std::min(area[1], dest.footprint.height);
        }
    }
    return !(source.buffer && dest.buffer) && source.contains(area) && dest.contains(area);
}
} // namespace martini::xbox
