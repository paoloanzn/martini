#pragma once
#include "resource_footprints.hpp"

#include <array>
#include <memory>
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
    uint64_t imagePitch() const;
    uint64_t offset() const;
};
struct TextureCopy {
    CopyEndpoint source, dest;
    std::array<uint32_t, 3> area;
    bool region(const uint32_t* box);
};
struct TargetRecord {
    uint32_t marker, specified;
    GraphicsObject* object;
    uint32_t words[6];
};
static_assert(sizeof(TargetRecord) == 40);
struct Attachment {
    std::shared_ptr<GraphicsObject> resource;
    uint32_t format = 0, level = 0, first = 0, count = 1;
    bool validRange(const ResourceDesc& desc);
    bool describe(const TargetRecord& view, const ResourceDesc& desc);
};
struct TargetRect {
    int32_t left, top, right, bottom;
};
struct ClearTarget {
    Attachment view;
    std::array<float, 4> color{};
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
id<MTLTexture> newTexture(id<MTLDevice> device, const ResourceDesc& desc, uint32_t format);
#endif
} // namespace martini::xbox
