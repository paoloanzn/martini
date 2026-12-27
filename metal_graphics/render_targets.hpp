#pragma once
#include "resource_footprints.hpp"

#include <array>
#include <memory>
#include <optional>
#include <vector>
#ifdef __OBJC__
#import <Metal/Metal.h>
#endif
namespace martini::xbox {
struct GraphicsObject;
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
struct TargetRect {
    int32_t left, top, right, bottom;
};
using ClearWords = std::array<uint32_t, 4>;
using ClearColor = std::array<double, 4>;
std::optional<uint8_t> clearByte(unsigned typedFormat, const ClearWords& words, bool fp);
std::optional<ClearColor> clearColorBits(unsigned format, const ClearWords& words, bool fp);
struct ClearTarget {
    Attachment view;
    std::array<double, 4> color{};
    uint32_t flags = 0;
    float depth = 0;
    uint8_t stencil = 0;
    std::vector<TargetRect> rects;
#ifdef __OBJC__
    bool encode(id<MTLCommandBuffer> command, id<MTLTexture> texture) const;
#endif
};
#ifdef __OBJC__
MTLPixelFormat pixelFormat(uint32_t format);
MTLBlitOption depthPlane(id<MTLTexture> texture);
id<MTLTexture> newTexture(id<MTLDevice> device, const ResourceDesc& desc, uint32_t format);
#endif
} // namespace martini::xbox
