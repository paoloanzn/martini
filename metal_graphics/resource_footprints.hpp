#pragma once
#include <array>
#include <cstdint>
#include <optional>

namespace martini::xbox {
struct ResourceDesc {
    uint32_t dimension;
    uint64_t alignment, width;
    uint32_t height;
    uint16_t depth, mips;
    uint32_t format, samples, quality, layout, flags;
    static constexpr ResourceDesc d2(uint32_t format, uint64_t width, uint32_t height) {
        return {3, 0, width, height, 1, 1, format, 1, 0, 0, 0};
    }
};
struct CopySpan {
    uint64_t begin, end;
};
struct PlacedFootprint {
    uint64_t offset = UINT64_MAX;
    uint32_t format = 0, width = 0, height = 0, depth = 0, rowPitch = 0;

    // Half-open byte range relative to offset, including padding between rows.
    std::optional<CopySpan> span(std::array<uint32_t, 3> at, std::array<uint32_t, 3> size) const;
};
static_assert(sizeof(PlacedFootprint) == 32);
void copyableFootprints(const ResourceDesc* desc, uint32_t first, uint32_t count, uint64_t base,
                        PlacedFootprint* layouts, uint32_t* rows, uint64_t* sizes, uint64_t* total);
struct MipLayout {
    uint64_t size, offset, sliceSize;
    uint32_t pitchTexels, pitchBytes, alignment, padded[3], elements[2], texels[2], depth, samples,
        swizzle;
    uint64_t bankRotation[2];
    uint32_t sliceDepth, tail, tailPosition;
};
struct PlaneLayout {
    uint32_t usage;
    uint64_t size, sliceSize, offset, alignment;
    uint32_t bytes, standard, packed;
    MipLayout levels[15];
};
struct ResidentMips {
    uint32_t first;
    uint64_t bytes;
};
struct TextureLayout {
    uint64_t size, alignment;
    uint32_t levels, count;
    PlaneLayout planes[4];
    uint32_t dimension;

    // Relative to the original guest base. Only sampled placed views may omit
    // levels; resource objects, GPU writes and copies require the whole chain.
    uint64_t bytesFrom(uint32_t first) const;
    ResidentMips residentMips(uint32_t firstShown) const;
};
static_assert(sizeof(MipLayout) == 0x70 && sizeof(PlaneLayout) == 0x6c8 &&
              sizeof(TextureLayout) == 0x1b40);
bool textureLayout(const ResourceDesc& desc, TextureLayout& out);
struct TextureAddress {
    uint64_t base = 0, slice = 0, alignment = 0;
    uint32_t width = 0, height = 0, depth = 0, bytes = 0, pitch = 0, bw = 0, bh = 0, bz = 0, x0 = 0,
             y0 = 0;
    const uint16_t *xs = nullptr, *ys = nullptr, *zs = nullptr;
    TextureAddress(const ResourceDesc& desc, const TextureLayout& layout, unsigned plane,
                   unsigned level);
    uint64_t offset(uint32_t x, uint32_t y, uint32_t z) const {
        if (x >= width || y >= height || z >= depth) {
            return UINT64_MAX;
        }
        auto at = base + (z / bz) * slice;
        if (!xs) {
            return at + (uint64_t(y) * pitch + x) * bytes;
        }
        x += x0;
        y += y0;
        auto block = uint64_t(y / bh) * (pitch / bw) + x / bw;
        return at + block * alignment + (xs[x & 4095] ^ ys[y & 4095] ^ zs[z & 511]);
    }
};
struct AllocationInfo {
    uint64_t size = UINT64_MAX, alignment = 0;
};
struct ResourceDesc1 {
    ResourceDesc resource;
    uint32_t region[3];
};
struct ResourceOffset {
    uint64_t offset, alignment, size;
};
struct Element {
    uint32_t bytes = 0, block = 1;
    bool stencil = false;
    constexpr uint64_t rowBytes(uint64_t width) const {
        return (width / block + (width % block != 0)) * bytes;
    }
};
static_assert(sizeof(ResourceDesc1) == 72 && sizeof(ResourceDesc) == 56);
uint32_t suggestSwizzle(const ResourceDesc& desc);
Element copyElement(uint32_t format);
uint32_t mipCount(const ResourceDesc& desc);
AllocationInfo footprint(const ResourceDesc& resource);
AllocationInfo packResources(uint32_t count, const ResourceDesc* resources,
                             const ResourceDesc1* extended, ResourceOffset* each);
} // namespace martini::xbox
