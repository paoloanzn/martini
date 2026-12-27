#include "render_targets.hpp"

#include "shader_translation/metal_program.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <string_view>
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
    case 118:
    case 44:
    case 45:
        return MTLPixelFormatDepth32Float_Stencil8;
    case 21:
    case 119:
    case 39:
    case 41:
    case 46:
        return MTLPixelFormatR32Float;
    case 22:
    case 120:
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
    case 54:
        return MTLPixelFormatR16Float;
    case 55:
        return MTLPixelFormatDepth16Unorm;
    case 53:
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
    case 86:
        return MTLPixelFormatBGR5A1Unorm;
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
    case 115:
        return MTLPixelFormatABGR4Unorm;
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
    if (desc.dimension == 2 && !shader::MetalProgram::heightOneTextures) {
        return array ? MTLTextureType1DArray : MTLTextureType1D;
    }
    return array ? MTLTextureType2DArray : MTLTextureType2D;
}
} // namespace
bool depthFormat(MTLPixelFormat f) {
    return f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth32Float_Stencil8 ||
           f == MTLPixelFormatDepth16Unorm;
}
namespace {
// A float or signed UAV can acquire a UINT alias after a clear or copy.
// Metal fixes atomic support on the parent. Keep the guest format on views.
MTLPixelFormat allocationFormat(const ResourceDesc& desc, uint32_t format) {
    auto kind = pixelFormat(format);
    if ((desc.flags & 6) != 4) {
        return kind;
    }
    if (kind == MTLPixelFormatR32Float || kind == MTLPixelFormatR32Sint) {
        return MTLPixelFormatR32Uint;
    }
    if ((kind == MTLPixelFormatRG32Float || kind == MTLPixelFormatRG32Sint) &&
        !shader::useAtomicLocks()) {
        return MTLPixelFormatRG32Uint;
    }
    return kind;
}
} // namespace
id<MTLTexture> newTexture(id<MTLDevice> device, const ResourceDesc& desc, uint32_t format) {
    auto kind = allocationFormat(desc, format);
    if (!kind || kind == MTLPixelFormatX32_Stencil8 || desc.dimension < 2 || desc.dimension > 4) {
        return nil;
    }
    auto texture = [MTLTextureDescriptor new];
    texture.textureType = textureType(desc);
    texture.pixelFormat = kind;
    texture.width = desc.width;
    texture.height = desc.dimension == 2 ? 1u : std::max(desc.height, 1u);
    texture.depth = desc.dimension == 4 ? desc.depth : 1;
    texture.arrayLength = desc.dimension == 4 ? 1 : desc.depth;
    texture.mipmapLevelCount = mipCount(desc);
    texture.sampleCount = std::max(desc.samples, 1u);
    // gfx.rs::new_texture builds the full usage mask before allocating the
    // shared UINT parent. Atomic usage is an allocation-time requirement.
    MTLTextureUsage usage = MTLTextureUsagePixelFormatView | MTLTextureUsageShaderRead;
    if (desc.flags & 3) {
        usage |= MTLTextureUsageRenderTarget;
    }
    if ((desc.flags & 4) && !depthFormat(kind)) {
        usage |= MTLTextureUsageShaderWrite;
        if (kind == MTLPixelFormatR32Uint ||
            (kind == MTLPixelFormatRG32Uint && !shader::useAtomicLocks())) {
            usage |= MTLTextureUsageShaderAtomic;
        }
    }
    texture.usage = usage;
    texture.storageMode = texture.sampleCount == 1 ? MTLStorageModeShared : MTLStorageModePrivate;
    return [device newTextureWithDescriptor:texture];
}
NSUInteger linearAlignment(id<MTLDevice> device, MTLPixelFormat format) {
    auto block = textureBlock(format);
    if (!block.bytes || block.block != 1 || depthFormat(format) ||
        format == MTLPixelFormatX32_Stencil8) {
        return 0;
    }
    return [device minimumLinearTextureAlignmentForPixelFormat:format];
}
id<MTLTexture> textureOverMemory(id<MTLBuffer> buffer, size_t offset, const ResourceDesc& desc,
                                 size_t rowPitch) {
    if (desc.dimension != 3 || desc.depth != 1 || desc.samples != 1 || mipCount(desc) != 1 ||
        !desc.width || !desc.height || (desc.flags & 3)) {
        return nil;
    }
    auto format = pixelFormat(desc.format);
    auto alignment = linearAlignment(buffer.device, format);
    if (!alignment || offset % alignment || rowPitch % alignment || offset > buffer.length) {
        return nil;
    }
    auto bytes = textureBlock(format).bytes;
    if (!bytes || rowPitch / bytes < desc.width ||
        rowPitch > (buffer.length - offset) / desc.height) {
        return nil;
    }
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                width:desc.width
                                                               height:desc.height
                                                            mipmapped:NO];
    d.storageMode = buffer.storageMode;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (desc.flags & 4) {
        d.usage |= MTLTextureUsageShaderWrite;
    }
    return [buffer newTextureWithDescriptor:d offset:offset bytesPerRow:rowPitch];
}
namespace {
unsigned family(unsigned format) {
    if (format >= 118 && format <= 120) {
        return 19;
    }
    if (format == 87 || format == 88) {
        return format == 87 ? 90 : 92;
    }
    constexpr std::pair<unsigned, unsigned> groups[] = {
        {1, 4},   {5, 8},   {9, 14},  {15, 18}, {19, 22}, {23, 25}, {27, 32}, {33, 38},
        {39, 43}, {44, 47}, {48, 52}, {53, 59}, {60, 64}, {70, 72}, {73, 75}, {76, 78},
        {79, 81}, {82, 84}, {90, 91}, {92, 93}, {94, 96}, {97, 99}};
    for (auto [first, last] : groups) {
        if (format >= first && format <= last) {
            return first;
        }
    }
    return format;
}
bool colorView(unsigned own, unsigned requested) {
    auto f = pixelFormat(own), to = pixelFormat(requested);
    if (!to || depthFormat(f) || depthFormat(to) || to == MTLPixelFormatX32_Stencil8) {
        return false;
    }
    if (family(own) != family(requested)) {
        return false;
    }
    if (f == to || (family(own) == 27 && own <= 29 && requested <= 29) || family(own) == 90 ||
        family(own) == 92) {
        return true;
    }
    return extendedTargetViews() && colorCastable(f, to);
}
} // namespace
bool extendedTargetViews() {
    auto* flag = std::getenv("MARTINI_RTV_VIEWS");
    return !flag || std::string_view(flag) != "0";
}
uint32_t targetStorageFormat(const ResourceDesc& desc) {
    // Typeless R32 and RG32 UAVs can acquire UINT atomic views after the
    // texture is allocated. Float SRVs still reinterpret the same storage.
    if ((desc.flags & 6) == 4 && (desc.format == 39 || desc.format == 15)) {
        return desc.format == 39 ? 42 : 17;
    }
    if (desc.flags & 2) {
        if (pixelFormat(desc.format) == MTLPixelFormatR32Float) {
            return 40;
        }
        if (pixelFormat(desc.format) == MTLPixelFormatR16Unorm) {
            return 55;
        }
    }
    return desc.format;
}
// native/textures.rs::copies_into_placed. A compressor writes one ordinary
// texel per BC block; both layouts must address the same block grid.
bool compressedPlacement(const ResourceDesc& owner, const ResourceDesc& placed) {
    auto src = copyElement(owner.format), dst = copyElement(placed.format);
    if (!src.bytes || src.block != 1 || dst.block <= 1 || src.bytes != dst.bytes ||
        (owner.flags & 2) || depthFormat(pixelFormat(owner.format))) {
        return false;
    }
    auto mode = [](const ResourceDesc& d) {
        if (d.layout == 1) {
            return 0u;
        }
        return d.layout ? d.layout & 255 : suggestSwizzle(d);
    };
    return owner.dimension == placed.dimension && owner.depth == placed.depth &&
           owner.samples == placed.samples && mode(owner) == mode(placed) &&
           owner.width == (placed.width + dst.block - 1) / dst.block &&
           std::max(owner.height, 1u) == (std::max(placed.height, 1u) + dst.block - 1) / dst.block;
}
// native/textures.rs::shows_placed and shows_placed_wide. A placed
// descriptor can follow the live object's GPU storage even if it was
// created before that object, or uses its sRGB view or fewer mips.
bool sharesPlacedTexture(const ResourceDesc& owner, const ResourceDesc& placed, bool written) {
    if (owner.dimension != placed.dimension || owner.width != placed.width ||
        owner.height != placed.height || owner.depth != placed.depth ||
        owner.samples != placed.samples || (owner.flags & 2)) {
        return false;
    }
    if (owner.format == 42 && placed.format == 67) {
        return true;
    }
    if ((!written && !(owner.flags & 5)) || (placed.flags & 2) ||
        mipCount(placed) > mipCount(owner)) {
        return false;
    }
    auto storage = pixelFormat(owner.format);
    if (storage && storage == pixelFormat(placed.format)) {
        return true;
    }
    auto linear = [](unsigned f) {
        switch (f) {
        case 29:
        case 72:
        case 75:
        case 78:
        case 91:
        case 99:
            return pixelFormat(f - 1);
        case 93:
            return MTLPixelFormatBGRA8Unorm;
        default:
            return pixelFormat(f);
        }
    };
    return storage && linear(owner.format) == linear(placed.format);
}
// resources.rs::Format describes physical texels. Guest footprints for the
// console's packed depth/stencil representations are deliberately different.
Element textureBlock(MTLPixelFormat format) {
    static const auto blocks = [] {
        std::array<Element, 512> values{};
        for (unsigned i = 1; i <= 120; ++i) {
            auto f = pixelFormat(i);
            if (f && f < values.size() && !values[f].bytes) {
                values[f] = copyElement(i);
            }
        }
        values[MTLPixelFormatR32Float] = {4};
        values[MTLPixelFormatDepth32Float_Stencil8] = {8};
        values[MTLPixelFormatX32_Stencil8] = {8};
        return values;
    }();
    return format < blocks.size() ? blocks[format] : Element{};
}
bool integerFormat(MTLPixelFormat format) {
    constexpr MTLPixelFormat integers[] = {
        MTLPixelFormatR8Uint,      MTLPixelFormatR8Sint,      MTLPixelFormatRG8Uint,
        MTLPixelFormatRG8Sint,     MTLPixelFormatRGBA8Uint,   MTLPixelFormatRGBA8Sint,
        MTLPixelFormatR16Uint,     MTLPixelFormatR16Sint,     MTLPixelFormatRG16Uint,
        MTLPixelFormatRG16Sint,    MTLPixelFormatRGBA16Uint,  MTLPixelFormatRGBA16Sint,
        MTLPixelFormatR32Uint,     MTLPixelFormatR32Sint,     MTLPixelFormatRG32Uint,
        MTLPixelFormatRG32Sint,    MTLPixelFormatRGBA32Uint,  MTLPixelFormatRGBA32Sint,
        MTLPixelFormatRGB10A2Uint, MTLPixelFormatX32_Stencil8};
    return std::ranges::contains(integers, format);
}
bool colorCastable(MTLPixelFormat source, MTLPixelFormat requested) {
    auto width = [](MTLPixelFormat f) {
        auto element = textureBlock(f);
        return !depthFormat(f) && f != MTLPixelFormatX32_Stencil8 && element.block == 1
                   ? element.bytes
                   : 0u;
    };
    auto bytes = width(source);
    return bytes && bytes == width(requested);
}
// gfx.rs::castable. Metal validation asserts on an incompatible cast before
// newTextureView can return nil. Check both the block family and texel size.
bool canView(MTLPixelFormat source, MTLPixelFormat requested) {
    if (!source || !requested) {
        return false;
    }
    if (source == requested || (source == MTLPixelFormatDepth32Float_Stencil8 &&
                                requested == MTLPixelFormatX32_Stencil8)) {
        return true;
    }
    if (colorCastable(source, requested)) {
        return true;
    }
    // sRGB reinterpretation of a compressed texture is not a colour cast.
    constexpr std::pair<MTLPixelFormat, MTLPixelFormat> pairs[] = {
        {MTLPixelFormatBC1_RGBA, MTLPixelFormatBC1_RGBA_sRGB},
        {MTLPixelFormatBC2_RGBA, MTLPixelFormatBC2_RGBA_sRGB},
        {MTLPixelFormatBC3_RGBA, MTLPixelFormatBC3_RGBA_sRGB},
        {MTLPixelFormatBC7_RGBAUnorm, MTLPixelFormatBC7_RGBAUnorm_sRGB}};
    for (auto [linear, srgb] : pairs) {
        if ((source == linear && requested == srgb) || (source == srgb && requested == linear)) {
            return true;
        }
    }
    return false;
}
// gfx.rs::create_texture_view: an indexed SRV keeps the backing depth
// format, except for an explicit view of the stencil plane. The heap
// can contain both depth and color reads of the same dimension.
static uint32_t depthViewFormat(uint32_t own, uint32_t view, bool comparison, bool indexed) {
    auto storage = pixelFormat(own);
    auto format = pixelFormat(view);
    if (format == MTLPixelFormatX32_Stencil8) {
        return storage == MTLPixelFormatDepth32Float_Stencil8 && !comparison ? view : 0;
    }
    auto plane =
        storage == MTLPixelFormatDepth16Unorm ? MTLPixelFormatR16Unorm : MTLPixelFormatR32Float;
    return (indexed || format == plane || format == storage) ? own : 0;
}
uint32_t imageViewFormat(const ResourceDesc& desc, uint32_t requested, bool comparison,
                         bool indexed) {
    auto own = targetStorageFormat(desc);
    auto view = requested ? requested : own;
    if (depthFormat(pixelFormat(own))) {
        return depthViewFormat(own, view, comparison, indexed);
    }
    auto format = pixelFormat(view);
    if (!comparison) {
        return canView(pixelFormat(own), format) ? view : 0;
    }
    if (indexed || !canView(pixelFormat(own), format)) {
        return 0;
    }
    if (format == MTLPixelFormatR32Float) {
        return 40;
    }
    return format == MTLPixelFormatR16Unorm ? 55 : 0;
}
bool Attachment::describe(const TargetRecord& view, const ResourceDesc& desc) {
    bool depth = view.marker == 0x56534476;
    if (!depth && view.marker != 0x56545276) {
        return false;
    }
    auto d = view.words;
    format = targetStorageFormat(desc);
    level = first = 0;
    count = 1;
    if (depth) {
        if (!depthFormat(pixelFormat(format)) || desc.samples != 1 || desc.dimension > 3) {
            return false;
        }
        if (view.specified && d[0] && pixelFormat(d[0]) != pixelFormat(format)) {
            return false;
        }
    } else if (view.specified && colorView(format, d[0])) {
        format = d[0];
    }
    if (!view.specified) {
        return true;
    }
    return subresource(desc, d, depth);
}
bool Attachment::subresource(const ResourceDesc& desc, const uint32_t* d, bool depth) {
    if (desc.samples != 1) {
        return false;
    }
    auto type = d[1] + unsigned(depth);
    auto fields = d + (depth ? 3 : 2);
    if (type == 8 && desc.dimension == 4 && !depth) {
        return !fields[0] && !fields[1] && fields[2] &&
               (fields[2] == UINT32_MAX || fields[2] <= desc.depth);
    }
    if (desc.dimension != 2 && desc.dimension != 3) {
        return false;
    }
    unsigned base = 2 * (desc.dimension - 1);
    if (type != base && type != base + 1) {
        return false;
    }
    level = fields[0];
    if (type == base + 1) {
        first = fields[1];
        count = fields[2];
    }
    if (!depth && !validColorSubresource(type, fields)) {
        return false;
    }
    return validRange(desc);
}
bool Attachment::validColorSubresource(unsigned type, const uint32_t* fields) const {
    switch (type) {
    case 3:
        return count == 1;
    case 4:
        return fields[1] == 0;
    case 5:
        return !fields[3] && (count == 1 || extendedTargetViews());
    default:
        return true;
    }
}
bool Attachment::validRange(const ResourceDesc& desc) {
    if (level >= mipCount(desc)) {
        return false;
    }
    unsigned layers =
        desc.dimension == 4 ? std::max(1u, unsigned(desc.depth) >> level) : desc.depth;
    if (count == UINT32_MAX && first < layers) {
        count = layers - first;
    }
    return first < layers && count && count <= layers - first;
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
namespace {
using Widths = std::array<unsigned, 4>;
struct ClearLayout {
    unsigned from, to;
    Widths bits;
    std::string_view types;
};
// Numeric types: float, uint, sint, unorm, snorm. Buffer clears only use the
// bit widths, including on typeless views which have no texture interpretation.
constexpr ClearLayout layouts[] = {
    {1, 4, {32, 32, 32, 32}, "0012"},    {5, 8, {32, 32, 32, 0}, "----"},
    {9, 14, {16, 16, 16, 16}, "003142"}, {15, 18, {32, 32, 0, 0}, "0012"},
    {23, 25, {10, 10, 10, 2}, "331"},    {26, 26, {11, 11, 10, 0}, "-"},
    {27, 32, {8, 8, 8, 8}, "33-142"},    {33, 38, {16, 16, 0, 0}, "003142"},
    {39, 43, {32, 0, 0, 0}, "0-012"},    {48, 52, {8, 8, 0, 0}, "33142"},
    {53, 59, {16, 0, 0, 0}, "00-3142"},  {60, 64, {8, 0, 0, 0}, "33142"}};
const ClearLayout* clearLayout(unsigned format) {
    for (auto& l : layouts) {
        if (format >= l.from && format <= l.to) {
            return &l;
        }
    }
    return nullptr;
}
std::optional<uint8_t> repeated(uint32_t value) {
    uint8_t b = value;
    if (b * 0x01010101u != value) {
        return {};
    }
    return b;
}
std::optional<uint8_t> packedByte(const Widths& widths, const ClearWords& words, bool zerosOnly) {
    __uint128_t packed = 0;
    unsigned at = 0;
    for (unsigned i = 0; i < 4; i++) {
        auto n = widths[i];
        if (!n) {
            continue;
        }
        if (zerosOnly && std::bit_cast<float>(words[i]) != 0) {
            return {};
        }
        auto value = words[i] & (UINT32_MAX >> (32 - n));
        packed |= __uint128_t(value) << at;
        at += n;
    }
    if (zerosOnly) {
        return 0;
    }
    uint8_t first = packed;
    for (unsigned bit = 8; bit < at; bit += 8) {
        if (uint8_t(packed >> bit) != first) {
            return {};
        }
    }
    return first;
}
static double clearChannel(uint32_t value, unsigned width, unsigned mode) {
    auto mask = UINT32_MAX >> (32 - width);
    auto bits = value & mask;
    auto signedBits = int32_t(bits << (32 - width)) >> (32 - width);
    switch (mode) {
    case 0:
        return width == 32 ? double(std::bit_cast<float>(bits))
                           : double(std::bit_cast<_Float16>(uint16_t(bits)));
    case 1:
        return bits;
    case 2:
        return signedBits;
    case 3:
        return double(bits) / mask;
    case 4:
        return std::max(-1., double(signedBits) / (mask >> 1));
    default:
        std::unreachable();
    }
}

} // namespace
std::optional<uint8_t> clearByte(unsigned format, const ClearWords& words, bool fp) {
    if (words == ClearWords{}) {
        return 0;
    }
    if (!format) {
        return repeated(words[0]);
    }
    auto* layout = clearLayout(format);
    if (!layout) {
        if (fp || !std::ranges::all_of(words, [&](auto v) { return v == words[0]; })) {
            return {};
        }
        return repeated(words[0]);
    }
    bool float32 = layout->types[format - layout->from] == '0' && layout->bits[0] == 32;
    return packedByte(layout->bits, words, fp && !float32);
}
static std::optional<ClearColor> binaryUnorm(const ClearWords& words) {
    ClearColor color{};
    for (unsigned n = 0; n < 4; ++n) {
        if (words[n] != 0 && words[n] != UINT32_MAX) {
            return {};
        }
        color[n] = words[n] != 0;
    }
    return color;
}
std::optional<ClearColor> clearColorBits(unsigned format, const ClearWords& words, bool fp) {
    ClearColor color{};
    if (fp) {
        for (unsigned n = 0; n < 4; ++n) {
            color[n] = std::bit_cast<float>(words[n]);
        }
        return color;
    }
    constexpr unsigned unorm[] = {29, 91, 93, 65, 86, 115};
    if (std::ranges::find(unorm, format) != std::end(unorm)) {
        return binaryUnorm(words);
    }
    if (format == 87 || format == 88 || format == 90 || format == 92) {
        format = 28;
    }
    auto* layout = clearLayout(format);
    if (!layout) {
        return {};
    }
    char mode = layout->types[format - layout->from];
    if (mode == '-') {
        return {};
    }
    for (unsigned n = 0; n < 4 && layout->bits[n]; ++n) {
        color[n] = clearChannel(words[n], layout->bits[n], mode - '0');
    }
    return color;
}
static bool coversTarget(const std::vector<TargetRect>& rects, id<MTLTexture> texture,
                         unsigned level) {
    auto w = std::max<NSUInteger>(1, texture.width >> level),
         h = std::max<NSUInteger>(1, texture.height >> level);
    for (auto r : rects) {
        if (r.left > 0 || r.top > 0 || r.right < int64_t(w) || r.bottom < int64_t(h)) {
            return false;
        }
    }
    return true;
}
bool ClearTarget::covers(id<MTLTexture> texture) const {
    unsigned level = texture.textureType == MTLTextureType3D ? view.level : 0;
    return texture && (texture.usage & MTLTextureUsageRenderTarget) &&
           coversTarget(rects, texture, level);
}
EncoderOrder::EncoderOrder(id<MTLDevice> device) : device_(device) {
    static const auto* waves = std::getenv("BAREMETAL_FENCE_ON_BARRIER");
    if (!waves || std::string_view(waves) != "1") {
        single_ = [device newFence];
    }
}
void EncoderOrder::barrier() {
    if (!current_.empty()) {
        previous_.clear();
        previous_.swap(current_);
    }
}
id<MTLFence> EncoderOrder::next() {
    if (single_) {
        started_ = true;
        return single_;
    }
    auto fence = [device_ newFence];
    if (fence) {
        current_.push_back(fence);
    }
    return fence;
}
void EncoderOrder::wait(id<MTLRenderCommandEncoder> encoder) const {
    auto stages = MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh;
    if (started_) {
        [encoder waitForFence:single_ beforeStages:stages];
    }
    for (auto fence : previous_) {
        [encoder waitForFence:fence beforeStages:stages];
    }
}
void EncoderOrder::finish(id<MTLRenderCommandEncoder> encoder) {
    if (auto fence = next()) {
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
    }
    [encoder endEncoding];
}
bool ClearTarget::encode(id<MTLCommandBuffer> command, id<MTLTexture> texture,
                         EncoderOrder& order) const {
    if (!covers(texture)) {
        return false;
    }
    bool volume = texture.textureType == MTLTextureType3D;
    unsigned level = volume ? view.level : 0, first = volume ? view.first : 0;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    for (unsigned i = 0; i < view.count; ++i) {
        if (!flags) {
            attach(pass.colorAttachments[0], texture, level, first + i);
            pass.colorAttachments[0].clearColor =
                MTLClearColorMake(color[0], color[1], color[2], color[3]);
        }
        if (flags & 1) {
            attach(pass.depthAttachment, texture, level, first + i);
            pass.depthAttachment.clearDepth = depth;
        }
        if (flags & 2) {
            attach(pass.stencilAttachment, texture, level, first + i);
            pass.stencilAttachment.clearStencil = stencil;
        }
        auto encoder = [command renderCommandEncoderWithDescriptor:pass];
        if (!encoder) {
            return false;
        }
        order.wait(encoder);
        order.finish(encoder);
    }
    return true;
}
} // namespace martini::xbox
namespace martini::xbox {
bool CopyEndpoint::describe(const CopyLocation& location, const ResourceDesc& desc) {
    buffer = location.kind == 1;
    if (buffer) {
        footprint = location.footprint;
        auto f = element();
        return desc.dimension == 1 && f.bytes && footprint.rowPitch >= f.rowBytes(footprint.width);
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
Element CopyEndpoint::element() const {
    // Depth and stencil are separate planes when copied to a buffer. Metal
    // stores the depth component of combined formats as a 32-bit float.
    if (pixelFormat(footprint.format) == MTLPixelFormatDepth32Float_Stencil8) {
        return {4};
    }
    return copyElement(footprint.format);
}
uint64_t CopyEndpoint::imagePitch() const {
    auto block = element().block;
    return uint64_t(footprint.rowPitch) * ((uint64_t(footprint.height) + block - 1) / block);
}
uint64_t CopyEndpoint::offset() const {
    auto f = element();
    return footprint.offset + uint64_t(origin[0] / f.block) * f.bytes +
           uint64_t(origin[1] / f.block) * footprint.rowPitch + origin[2] * imagePitch();
}
// gfx.rs::fits_region validates the actual host allocation. A placement may
// outlive the dimensions of the resource through which it was recorded.
bool CopyEndpoint::fits(id<MTLTexture> tex, MTLSize size) const {
    if (!tex || level >= tex.mipmapLevelCount || slice >= tex.arrayLength) {
        return false;
    }
    auto axis = [&](size_t dimension, size_t start, size_t count) {
        auto available = std::max(1UL, dimension >> level);
        return count && start < available && count <= available - start;
    };
    return axis(tex.width, origin[0], size.width) && axis(tex.height, origin[1], size.height) &&
           axis(tex.depth, origin[2], size.depth);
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
    auto from = source.element(), to = dest.element();
    if (!from.bytes || from.bytes != to.bytes || (source.buffer && dest.buffer)) {
        return false;
    }
    destinationArea = area;
    if (!axis(0, from, to) || !axis(1, from, to)) {
        return false;
    }
    return source.contains(area) && dest.contains(destinationArea);
}
bool TextureCopy::axis(unsigned i, Element from, Element to) {
    if (source.origin[i] % from.block || dest.origin[i] % to.block) {
        return false;
    }
    auto edge = (i ? dest.footprint.height : dest.footprint.width);
    if (dest.origin[i] >= edge) {
        return false;
    }
    auto available = edge - dest.origin[i];
    if (source.buffer && from.block > 1 && from.block == to.block) {
        area[i] = destinationArea[i] = std::min(area[i], available);
    } else if (from.block != to.block) {
        auto blocks = (uint64_t(area[i]) + from.block - 1) / from.block;
        if (blocks > (uint64_t(available) + to.block - 1) / to.block) {
            return false;
        }
        destinationArea[i] = std::min<uint64_t>(blocks * to.block, available);
    }
    return true;
}
MTLBlitOption depthPlane(id<MTLTexture> texture) {
    return texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8
               ? MTLBlitOptionDepthFromDepthStencil
               : MTLBlitOptionNone;
}
// native/twin.rs: physical planes use the host's texel width. The console's
// 16-bit depth + stencil format is held in a floating-point depth plane.
uint32_t DepthTwin::planeFormat(MTLPixelFormat format, unsigned plane) {
    if (plane) {
        return plane == 1 && format == MTLPixelFormatDepth32Float_Stencil8 ? 62 : 0;
    }
    if (format == MTLPixelFormatDepth16Unorm) {
        return 56;
    }
    return depthFormat(format) ? 41 : 0;
}
uint32_t DepthTwin::viewFormat(MTLPixelFormat format, unsigned plane, unsigned requested) {
    auto physical = planeFormat(format, plane);
    auto view = pixelFormat(requested);
    if (!physical) {
        return 0;
    }
    if (view == pixelFormat(physical) || (physical == 41 && view == MTLPixelFormatR32Uint) ||
        (physical == 56 && view == MTLPixelFormatR16Uint)) {
        return requested;
    }
    return physical == 41 && view == MTLPixelFormatR16Unorm ? physical : 0;
}
bool DepthTwin::preserveView() {
    auto* setting = std::getenv("BAREMETAL_DEPTH_TWIN_VIEWS");
    return !setting || std::string_view(setting) != "0";
}
static id<MTLTexture> counterpart(id<MTLTexture> base, MTLPixelFormat format, bool comparison) {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                width:base.width
                                                               height:base.height
                                                            mipmapped:NO];
    d.mipmapLevelCount = comparison || DepthTwin::preserveView() ? base.mipmapLevelCount : 1;
    d.storageMode = MTLStorageModeShared;
    d.usage =
        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (comparison) {
        d.textureType = base.textureType;
        d.arrayLength = base.arrayLength;
    } else {
        d.usage |= MTLTextureUsageShaderWrite;
    }
    return [base.device newTextureWithDescriptor:d];
}
bool DepthTwin::create(id<MTLTexture> texture, MTLPixelFormat comparison) {
    if (texture.textureType != MTLTextureType2D && texture.textureType != MTLTextureType2DArray) {
        return false;
    }
    if (!depthFormat(texture.pixelFormat)) {
        auto plane = pixelFormat(planeFormat(comparison, 0));
        if (!canView(texture.pixelFormat, plane)) {
            return false;
        }
        primary = newer = color;
        planes[0] =
            texture.pixelFormat == plane ? texture : [texture newTextureViewWithPixelFormat:plane];
        target = counterpart(texture, comparison, true);
        bytes = target.allocatedSize;
        return target && planes[0];
    }
    target = texture;
    for (unsigned i = 0; i < planes.size(); ++i) {
        auto format = planeFormat(texture.pixelFormat, i);
        if (!format) {
            break;
        }
        planes[i] = counterpart(texture, pixelFormat(format), false);
        if (!planes[i]) {
            return false;
        }
        bytes += planes[i].allocatedSize;
    }
    return true;
}
MTLSize DepthTwin::size(NSUInteger mip) const {
    return MTLSizeMake(std::max(target.width >> mip, 1UL), std::max(target.height >> mip, 1UL), 1);
}
void DepthTwin::copyPlane(id<MTLBlitCommandEncoder> blit, id<MTLBuffer> scratch, Side side,
                          NSUInteger mip, NSUInteger slice, unsigned plane) const {
    auto src = side == depth ? planes[plane] : target;
    auto dst = side == depth ? target : planes[plane];
    auto options = plane ? MTLBlitOptionStencilFromDepthStencil : depthPlane(target);
    auto extent = size(mip);
    auto pitch = textureBlock(planes[plane].pixelFormat).rowBytes(extent.width);
    auto length = pitch * extent.height;
    [blit copyFromTexture:src
                     sourceSlice:slice
                     sourceLevel:mip
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:extent
                        toBuffer:scratch
               destinationOffset:0
          destinationBytesPerRow:pitch
        destinationBytesPerImage:length
                         options:side == depth ? MTLBlitOptionNone : options];
    [blit copyFromBuffer:scratch
               sourceOffset:0
          sourceBytesPerRow:pitch
        sourceBytesPerImage:length
                 sourceSize:extent
                  toTexture:dst
           destinationSlice:slice
           destinationLevel:mip
          destinationOrigin:MTLOriginMake(0, 0, 0)
                    options:side == depth ? options : MTLBlitOptionNone];
}
bool DepthTwin::synchronize(id<MTLBlitCommandEncoder> blit, Side side,
                            id<MTLBuffer> __strong& scratch) {
    if (!needsCopy(side)) {
        return true;
    }
    auto pitch = textureBlock(planes[0].pixelFormat).rowBytes(size().width);
    auto length = std::max<NSUInteger>(256, pitch * size().height);
    if (scratch.length < length) {
        scratch = [target.device newBufferWithLength:length options:MTLResourceStorageModePrivate];
    }
    if (!scratch || !blit) {
        return false;
    }
    auto count = planes[1] ? 2u : 1u;
    for (NSUInteger mip = 0; mip < planes[0].mipmapLevelCount; ++mip) {
        for (NSUInteger slice = 0; slice < planes[0].arrayLength; ++slice) {
            for (unsigned plane = 0; plane < count; ++plane) {
                copyPlane(blit, scratch, side, mip, slice, plane);
            }
        }
    }
    newer = both;
    return true;
}
bool TextureCopy::encode(id<MTLBlitCommandEncoder> blit, id<MTLTexture> src, id<MTLTexture> dst,
                         id<MTLBuffer> __strong& scratch) const {
    auto from = MTLOriginMake(source.origin[0], source.origin[1], source.origin[2]);
    auto to = MTLOriginMake(dest.origin[0], dest.origin[1], dest.origin[2]);
    auto size = MTLSizeMake(area[0], area[1], area[2]);
    auto converted = MTLSizeMake(destinationArea[0], destinationArea[1], destinationArea[2]);
    if (!source.fits(src, size) || !dest.fits(dst, converted)) {
        return false;
    }
    if (src.pixelFormat != dst.pixelFormat && colorCastable(src.pixelFormat, dst.pixelFormat)) {
        if (src.textureType != dst.textureType) {
            return false;
        }
        src = [src newTextureViewWithPixelFormat:dst.pixelFormat];
        if (!src) {
            return false;
        }
    }
    if (src.pixelFormat == dst.pixelFormat) {
        [blit copyFromTexture:src
                  sourceSlice:source.slice
                  sourceLevel:source.level
                 sourceOrigin:from
                   sourceSize:size
                    toTexture:dst
             destinationSlice:dest.slice
             destinationLevel:dest.level
            destinationOrigin:to];
        return true;
    }
    // native/glue.rs::dest_size and gfx.rs: the bytes of a compressor's
    // plain texel are one BC block. A depth plane is also copied as bits.
    // Metal forbids directly viewing either as an ordinary color texture.
    auto element = source.element();
    auto row = element.rowBytes(size.width);
    auto image = row * ((size.height + element.block - 1) / element.block);
    if (image > src.device.maxBufferLength / size.depth) {
        return false;
    }
    scratch = [src.device newBufferWithLength:std::max<NSUInteger>(16, image * size.depth)
                                      options:MTLResourceStorageModePrivate];
    if (!scratch) {
        return false;
    }
    auto pitch = size.depth > 1 ? image : 0;
    [blit copyFromTexture:src
                     sourceSlice:source.slice
                     sourceLevel:source.level
                    sourceOrigin:from
                      sourceSize:size
                        toBuffer:scratch
               destinationOffset:0
          destinationBytesPerRow:row
        destinationBytesPerImage:pitch
                         options:depthPlane(src)];
    [blit copyFromBuffer:scratch
               sourceOffset:0
          sourceBytesPerRow:row
        sourceBytesPerImage:pitch
                 sourceSize:converted
                  toTexture:dst
           destinationSlice:dest.slice
           destinationLevel:dest.level
          destinationOrigin:to
                    options:depthPlane(dst)];
    return true;
}
} // namespace martini::xbox
