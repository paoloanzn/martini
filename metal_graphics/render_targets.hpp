#pragma once
#include "resource_footprints.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>
#ifdef __OBJC__
#import <Metal/Metal.h>
#endif
namespace martini::xbox {
struct GraphicsObject;
bool defaultDeviceSupportsMesh();
#ifdef __OBJC__
inline bool supportsMeshShaders(id<MTLDevice> device) {
    return [device supportsFamily:MTLGPUFamilyMetal3];
}
#endif
// Neutral sampler values use D3D addressing (3 = clamp) and the console
// filter fields (0 = point, 1 = linear, mip 1 = point, mip 2 = linear).
struct SamplerDesc {
    uint32_t min = 0, mag = 0, mip = 1, reduction = 0;
    std::array<uint32_t, 3> address{3, 3, 3};
    uint32_t border = 0, anisotropy = 1;
    std::optional<uint32_t> compare;
    float lodMin = 0, lodMax = std::numeric_limits<float>::max();
};
// CreateSamplerX supplies a secondary LOD bias for material
// sampling. Apply it only to the Metal sampler. The original guest words
// remain available to shaders that inspect their descriptors.
inline float samplerLodBias(const uint32_t* words, bool console, bool comparison,
                            bool materialBias) {
    auto bias = std::bit_cast<float>(words[console ? 11 : 4]);
    if (!std::isfinite(bias)) {
        return 0.f;
    }
    bias = std::clamp(bias, -16.f, 15.999f);
    if (!console || !materialBias || comparison || words[5] || !words[3] || words[3] > 2 ||
        words[1] > 3 || words[2] > 3 || !(words[1] || words[2])) {
        return bias;
    }
    auto low = std::bit_cast<float>(words[9]);
    auto high = std::bit_cast<float>(words[10]);
    auto secondary = std::bit_cast<float>(words[12]);
    if (!std::isfinite(low) || !std::isfinite(high) || high <= std::max(0.f, low) ||
        !std::isfinite(secondary) || secondary >= 0.f) {
        return bias;
    }
    // The secondary field is signed 1.4, then the combined bias is limited by Metal.
    return std::max(-16.f, bias + std::max(-2.f, secondary));
}
// gfx.rs::transfer_need. A partial final block counts as a full storage
// element, but the last row and the final slice need no trailing padding.
constexpr std::optional<size_t> transferNeed(Element format, std::array<size_t, 3> dims,
                                             size_t rowPitch, size_t slicePitch, size_t length) {
    auto [width, height, depth] = dims;
    if (!format.bytes || !format.block || !width || !height || !depth) {
        return {};
    }
    auto blocks = 1 + (width - 1) / format.block;
    if (blocks > rowPitch / format.bytes) {
        return {};
    }
    auto row = blocks * format.bytes;
    auto image = __uint128_t((height - 1) / format.block) * rowPitch + row;
    if (image > length || (depth > 1 && image > slicePitch)) {
        return {};
    }
    auto total = __uint128_t(depth - 1) * slicePitch + image;
    if (total > length) {
        return {};
    }
    return size_t(total);
}
struct PackedTexture {
    std::vector<std::vector<uint8_t>> pieces;
    size_t bytes = 0;
    void append(std::vector<uint8_t> piece) {
        pieces.push_back(std::move(piece));
        bytes += pieces.back().size();
    }
};
struct HeapAllocation {
    uintptr_t id;
    uint64_t bytes;
    uint32_t latest;
    bool texture;
};
struct CopyLocation {
    GraphicsObject* resource = nullptr;
    uint32_t kind = 0;
    PlacedFootprint footprint;
};
static_assert(sizeof(CopyLocation) == 48);
struct CopyEndpoint {
    std::shared_ptr<GraphicsObject> resource;
    PlacedFootprint footprint{};
    uint32_t level = 0, slice = 0;
    std::array<uint32_t, 3> origin{};
    bool buffer = false;
    bool describe(const CopyLocation& location, const ResourceDesc& desc);
    bool contains(const std::array<uint32_t, 3>& area) const;
    Element element() const;
#ifdef __OBJC__
    bool fits(id<MTLTexture> tex, MTLSize size) const;
#endif
    uint64_t imagePitch() const;
    uint64_t offset() const;
};
struct TextureCopy {
    CopyEndpoint source, dest;
    std::array<uint32_t, 3> area{}, destinationArea{};
    bool region(const uint32_t* box);
#ifdef __OBJC__
    bool encode(id<MTLBlitCommandEncoder> blit, id<MTLTexture> src, id<MTLTexture> dst,
                id<MTLBuffer> __strong& scratch) const;
#endif
  private:
    bool axis(unsigned i, Element from, Element to);
};
struct TargetRecord {
    uint32_t marker, specified;
    GraphicsObject* object;
    uint32_t words[6];
};
static_assert(sizeof(TargetRecord) == 40);
bool extendedTargetViews();
uint32_t targetStorageFormat(const ResourceDesc& desc);
bool compressedPlacement(const ResourceDesc& owner, const ResourceDesc& placed);
bool sharesPlacedTexture(const ResourceDesc& owner, const ResourceDesc& placed, bool written);
uint32_t imageViewFormat(const ResourceDesc& desc, uint32_t requested, bool comparison,
                         bool indexed = false);
struct Attachment {
    std::shared_ptr<GraphicsObject> resource;
    uint32_t format = 0, level = 0, first = 0, count = 1;
    bool validRange(const ResourceDesc& desc);
    bool subresource(const ResourceDesc&, const uint32_t*, bool);
    bool validColorSubresource(unsigned, const uint32_t*) const;
    bool describe(const TargetRecord& view, const ResourceDesc& desc);
};
// resources.rs: optional passes carry the textures themselves, not borrowed
// descriptor slots that the title may overwrite before command execution.
enum class AmbientStage { sky, keep, raise, air, alpha, hold };
using AmbientConstants =
    std::variant<std::array<uint32_t, 17>, std::array<uint32_t, 29>, std::array<uint32_t, 1>>;
template <class Texture> struct AmbientPass {
    AmbientStage stage;
    Texture image;
    std::optional<Texture> depth;
    AmbientConstants constants;
    bool gather;
    constexpr bool isSky() const {
        return stage == AmbientStage::sky;
    }
    constexpr std::string_view label() const {
        constexpr std::string_view labels[] = {"ambient_sky", "ambient_keep",  "ambient_raise",
                                               "ambient_air", "ambient_alpha", "ambient_hold"};
        return labels[static_cast<unsigned>(stage)];
    }
};
template <class Texture> struct UpscalePass {
    Texture color, depth, motion, output;
    std::array<float, 2> jitter;
    bool reset, replace, leftOut;
};
template <class Texture> struct FrameInputs {
    Texture scene;
    std::optional<std::pair<Texture, bool>> interface;
    Texture drawnOn, depth, motion;
};
struct TargetRect {
    int32_t left, top, right, bottom;
};
using ClearWords = std::array<uint32_t, 4>;
using ClearColor = std::array<double, 4>;
std::optional<uint8_t> clearByte(unsigned typedFormat, const ClearWords& words, bool fp);
std::optional<ClearColor> clearColorBits(unsigned format, const ClearWords& words, bool fp);
#ifdef __OBJC__
// A residency set does not expose indirect accesses to Metal's implicit
// hazard tracking. Chain encoders, or join the preceding barrier wave.
class EncoderOrder {
    id<MTLDevice> device_;
    id<MTLFence> single_ = nil;
    bool started_ = false;
    std::vector<id<MTLFence>> previous_, current_;

  public:
    explicit EncoderOrder(id<MTLDevice> device);
    void barrier();
    void wait(auto encoder) const {
        if (started_) {
            [encoder waitForFence:single_];
        }
        for (auto fence : previous_) {
            [encoder waitForFence:fence];
        }
    }
    void finish(auto encoder) {
        if (auto fence = next()) {
            [encoder updateFence:fence];
        }
        [encoder endEncoding];
    }
    void wait(id<MTLRenderCommandEncoder> encoder) const;
    void finish(id<MTLRenderCommandEncoder> encoder);

  private:
    id<MTLFence> next();
};
#endif
struct ClearTarget {
    Attachment view;
    std::array<double, 4> color{};
    uint32_t flags = 0;
    float depth = 0;
    uint8_t stencil = 0;
    // A UAV clear on depth writes the corresponding writable colour plane.
    std::optional<unsigned> twinPlane;
    std::vector<TargetRect> rects;
#ifdef __OBJC__
    bool encode(id<MTLCommandBuffer> command, id<MTLTexture> texture, EncoderOrder& order) const;
#endif
};
#ifdef __OBJC__
MTLPixelFormat pixelFormat(uint32_t format);
NSUInteger linearAlignment(id<MTLDevice> device, MTLPixelFormat format);
id<MTLTexture> textureOverMemory(id<MTLBuffer> buffer, size_t offset, const ResourceDesc& desc,
                                 size_t rowPitch);
Element textureBlock(MTLPixelFormat format);
bool integerFormat(MTLPixelFormat format);
bool depthFormat(MTLPixelFormat format);
bool colorCastable(MTLPixelFormat source, MTLPixelFormat requested);
bool canView(MTLPixelFormat source, MTLPixelFormat requested);
// Both directions use the same bit-preserving plane blits: a depth target with
// writable colour planes, or a colour source sampled through a comparison SRV.
struct DepthTwin {
    enum Side : uint8_t { both, depth, color };
    Side primary = depth;
    std::atomic<Side> newer = depth;
    id<MTLTexture> target = nil;
    std::array<id<MTLTexture>, 2> planes{};
    uint64_t bytes = 0;
    static uint32_t planeFormat(MTLPixelFormat depth, unsigned plane);
    static uint32_t viewFormat(MTLPixelFormat depth, unsigned plane, unsigned requested);
    static bool preserveView();
    bool create(id<MTLTexture> texture, MTLPixelFormat comparison);
    MTLSize size(NSUInteger mip = 0) const;
    bool needsCopy(Side side) const {
        auto latest = newer.load();
        return latest != both && latest != side;
    }
    bool synchronize(id<MTLBlitCommandEncoder> blit, Side side, id<MTLBuffer> __strong& scratch);

  private:
    void copyPlane(id<MTLBlitCommandEncoder> blit, id<MTLBuffer> scratch, Side side, NSUInteger mip,
                   NSUInteger slice, unsigned plane) const;
};
MTLBlitOption depthPlane(id<MTLTexture> texture);
id<MTLTexture> newTexture(id<MTLDevice> device, const ResourceDesc& desc, uint32_t format);
#endif
} // namespace martini::xbox
