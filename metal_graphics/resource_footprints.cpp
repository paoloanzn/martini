#include "resource_footprints.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

namespace martini::xbox {
namespace {
struct Formats {
    unsigned first, last;
    Element element;
};
// CPU transfer sizes differ from the tiled planes for combined depth/stencil.
constexpr Formats planes[] = {{1, 4, {16}},           {9, 18, {8}},      {19, 22, {4, 1, true}},
                              {44, 47, {4, 1, true}}, {23, 43, {4}},     {67, 67, {4}},
                              {87, 93, {4}},          {116, 117, {4}},   {48, 59, {2}},
                              {85, 86, {2}},          {115, 115, {2}},   {118, 120, {2, 1, true}},
                              {60, 65, {1}},          {70, 72, {8, 4}},  {79, 81, {8, 4}},
                              {73, 78, {16, 4}},      {82, 84, {16, 4}}, {94, 99, {16, 4}}};
Element textureElement(unsigned format) {
    for (const auto& item : planes) {
        if (format >= item.first && format <= item.last) {
            return item.element;
        }
    }
    return {};
}
constexpr uint64_t align(uint64_t n, uint64_t multiple) {
    return (n + multiple - 1) & ~(multiple - 1);
}
uint32_t swizzle(const ResourceDesc& d) {
    if (d.layout == 1) {
        return 0;
    }
    if (d.layout) {
        return (d.layout & ~255u) == 256 ? d.layout & 255 : UINT32_MAX;
    }
    return suggestSwizzle(d);
}
int blockLog(unsigned mode) {
    switch (mode) {
    case 0:
        return 0;
    case 1:
    case 2:
        return 8;
    case 5:
    case 6:
    case 21:
    case 22:
    case 23:
        return 12;
    case 9:
    case 10:
    case 17:
    case 18:
    case 24:
    case 25:
    case 26:
    case 27:
        return 16;
    default:
        return -1;
    }
}
bool allowed3D(uint32_t mode) {
    constexpr uint32_t modes[] = {0, 5, 9, 17, 21, 24, 25, 26, 27};
    return std::ranges::contains(modes, mode);
}
bool validPlane(const ResourceDesc& d, unsigned mode, unsigned samples, unsigned levels) {
    if (d.dimension < 2 || d.dimension > 4 || !d.width || !d.height || !d.depth) {
        return false;
    }
    if (std::max<uint64_t>({d.width, d.height, d.depth}) > 16384 || levels > 16 ||
        !std::has_single_bit(samples) || samples > 8) {
        return false;
    }
    if (samples != 1 && (d.dimension != 3 || levels != 1 || !mode)) {
        return false;
    }
    if (d.dimension == 2) {
        return d.height == 1;
    }
    return d.dimension != 4 || allowed3D(mode);
}
struct Tile {
    uint32_t x, y, z;
};
Tile blockSize(uint32_t bits, unsigned element, unsigned samples, bool thick) {
    if (thick) {
        constexpr Tile blocks[] = {{16, 8, 8}, {8, 8, 8}, {8, 8, 4}, {8, 4, 4}, {4, 4, 4}};
        auto base = blocks[element];
        auto amp = (bits - 10) / 3, rest = (bits - 10) % 3;
        return {base.x << amp, base.y << (amp + rest / 2), base.z << (amp + (rest != 0))};
    }
    auto count = bits - element - samples;
    auto width = (count + (samples % 2 == 0)) / 2;
    return {1u << width, 1u << (count - width), 1};
}
Tile tailLimit(Tile tile, uint32_t mode, unsigned bytes, unsigned bits) {
    if (tile.z > 1 && bits % 3 == 0) {
        tile.y /= 2;
    } else {
        tile.x /= 2;
    }
    if (mode == 24 && bytes <= 2) {
        tile.x /= 2;
        tile.y /= bytes == 1 ? 2 : 1;
    }
    return tile;
}
uint32_t tailMode(uint32_t mode) {
    if (mode == 24) {
        return mode;
    }
    if (mode == 23 || mode == 27) {
        return 3;
    }
    return mode % 4 == 2 ? 2 : 1;
}
uint32_t tailAxis(uint32_t offset, uint32_t from) {
    uint32_t result = 0;
    for (uint32_t i = 0; i < 6; ++i) {
        result |= ((offset >> (from + 2 * i)) & 1) << i;
    }
    return result;
}
struct Plane {
    const ResourceDesc& desc;
    Element element;
    uint32_t mode, levels, samples, bits;
    bool thick() const {
        return desc.dimension == 4 && mode && mode != 24 && mode != 27;
    }
    Tile tile() const {
        return bits ? blockSize(bits, std::countr_zero(element.bytes), std::countr_zero(samples),
                                thick())
                    : Tile{256 / element.bytes, 1, 1};
    }
    unsigned capacity() const {
        auto effective = thick() ? bits - (bits - 8) / 3 : bits;
        return effective <= 8 ? 0 : effective < 12 ? 1 + (1u << (effective - 9)) : effective - 4;
    }
    uint32_t depthPitch(unsigned i, Tile block, bool packed) const {
        if (desc.dimension != 4) {
            return desc.depth;
        }
        if (!bits || levels == 1) {
            return align(desc.depth, block.z);
        }
        if (!thick()) {
            return 1;
        }
        return align((desc.depth + (1u << i) - 1) >> i, packed ? micro().z : block.z);
    }
    Tile micro() const {
        constexpr Tile small[] = {{8, 4, 8}, {4, 4, 8}, {4, 4, 4}, {4, 2, 4}, {2, 2, 4}};
        auto log = std::countr_zero(element.bytes);
        return thick() ? small[log] : blockSize(8, log, 0, false);
    }
    void fill(MipLayout& mip, unsigned i, Tile block, uint32_t pitch, uint32_t rows,
              bool packed) const {
        mip.texels[0] = std::max(1u, uint32_t(desc.width >> i));
        mip.texels[1] = std::max(1u, desc.height >> i);
        for (int k = 0; k < 2; ++k) {
            mip.elements[k] = (mip.texels[k] + element.block - 1) / element.block;
        }
        mip.depth = desc.dimension == 4 ? std::max(1u, uint32_t(desc.depth) >> i) : desc.depth;
        mip.pitchTexels = pitch * element.block;
        mip.pitchBytes = pitch * element.bytes;
        mip.samples = samples;
        mip.padded[0] = pitch;
        mip.padded[1] = rows;
        mip.padded[2] = depthPitch(i, block, packed);
        mip.sliceDepth = block.z;
        mip.sliceSize = uint64_t(mip.pitchBytes) * rows * samples;
        mip.alignment = bits ? 1u << bits : 256;
        mip.swizzle = mode;
        mip.size = mip.sliceSize * (desc.dimension == 4 ? mip.padded[2] : 1);
    }
    void pack(PlaneLayout& out, Tile block, unsigned first) const {
        auto small = micro();
        auto dims = tailLimit(block, 0, element.bytes, bits);
        for (unsigned i = first; i < levels; ++i) {
            auto& m = out.levels[i];
            fill(m, i, block, dims.x, dims.y, true);
            auto index = capacity() - 1 - (i - first);
            auto offset = index > 6 ? 16u << index : index << 8;
            m.tail = 1;
            m.swizzle = tailMode(mode);
            m.alignment = 256;
            if (thick()) {
                m.tailPosition =
                    tailAxis(offset, 9) * small.x | ((tailAxis(offset, 8) * small.y) << 11);
                m.sliceSize = (1ULL << bits) / block.z;
                m.size = m.sliceSize * m.padded[2];
            } else {
                m.offset = offset;
            }
            dims.x = std::max(small.x, dims.x >> 1);
            dims.y = std::max(small.y, dims.y >> 1);
        }
    }
    void describe(PlaneLayout& out, Tile block, unsigned first, uint64_t total) const {
        out.size = total;
        out.sliceSize = total / (align(desc.depth, block.z) / block.z);
        out.alignment = bits ? 1u << bits : 256;
        out.bytes = element.bytes;
        out.standard = first;
        out.packed = levels - first;
        if (out.packed) {
            pack(out, block, first);
        }
        uint64_t offset = out.packed ? 1ULL << bits : 0;
        while (first) {
            auto& m = out.levels[--first];
            m.offset = offset;
            offset += m.sliceSize * block.z;
        }
    }
    uint64_t size(PlaneLayout* out) const {
        auto block = tile();
        auto tail = tailLimit(block, mode, element.bytes, bits);
        uint64_t slice = 0;
        unsigned first = levels;
        for (unsigned i = 0; i < levels; ++i) {
            uint64_t unit = uint64_t(element.block) << i;
            auto w = (desc.width + unit - 1) / unit, h = (desc.height + unit - 1) / unit;
            if (levels > 1 && levels - i <= capacity() && w <= tail.x && h <= tail.y) {
                first = i;
                slice += (1ULL << bits) / block.z;
                break;
            }
            auto pitch = align(w, block.x), rows = align(h, block.y);
            if (out) {
                fill(out->levels[i], i, block, pitch, rows, false);
            }
            slice += pitch * rows * element.bytes * samples;
        }
        auto total = slice * align(desc.depth, block.z);
        if (out) {
            describe(*out, block, first, total);
        }
        return total;
    }
};
AllocationInfo texture(const ResourceDesc& d, TextureLayout* out = nullptr) {
    auto mode = swizzle(d);
    auto bits = blockLog(mode);
    auto f = textureElement(d.format);
    auto levels = mipCount(d);
    auto samples = std::max(d.samples, 1u);
    if (!f.bytes || bits < 0 || !validPlane(d, mode, samples, levels)) {
        return {};
    }
    Plane plane{d, f, mode, levels, samples, uint32_t(bits)};
    auto size = plane.size(out ? &out->planes[0] : nullptr);
    uint64_t alignment = bits ? 1u << bits : 256;
    if (f.stencil) {
        plane.element.bytes = 1;
        if (out) {
            out->planes[1].offset = align(size, alignment);
            out->planes[1].usage = 8;
        }
        size = align(size, alignment) + plane.size(out ? &out->planes[1] : nullptr);
    }
    if (out) {
        out->dimension = d.dimension;
        out->size = size;
        out->alignment = alignment;
        out->levels = levels;
        out->count = 1 + f.stencil;
        out->planes[0].usage = (d.flags & 2) && (f.stencil || levels == 1) ? 7 : 1;
    }
    return {size, alignment};
}
uint64_t rawSize(const ResourceDesc& d) {
    if (d.dimension == 1) {
        return d.width;
    }
    auto f = copyElement(d.format);
    if (!f.bytes) {
        return 0;
    }
    uint64_t depth = d.dimension == 4 ? d.depth : 1, slices = d.dimension == 4 ? 1 : d.depth;
    auto block = f.block;
    uint64_t size = 0;
    auto levels = std::min(mipCount(d), 64u);
    for (unsigned i = 0; i < levels; ++i) {
        auto width = (std::max<uint64_t>(1, d.width >> i) - 1) / block + 1;
        auto height = (std::max<uint64_t>(1, uint64_t(d.height) >> i) - 1) / block + 1;
        auto bytes = __uint128_t(width) * height * std::max<uint64_t>(1, depth >> i) * f.bytes;
        if (bytes > UINT64_MAX - size) {
            return 0;
        }
        size += uint64_t(bytes);
    }
    auto total = __uint128_t(size) * slices * std::max(1u, d.samples);
    return total > UINT64_MAX ? 0 : uint64_t(total);
}
} // namespace
bool textureLayout(const ResourceDesc& desc, TextureLayout& out) {
    out = {};
    return mipCount(desc) <= 15 && texture(desc, &out).alignment;
}
uint64_t TextureLayout::bytesFrom(uint32_t first) const {
    // Each array slice and each volume slab contains its own chain. A prefix
    // of the allocation cannot remove the fine levels from every chain.
    const auto& plane = planes[0];
    if (!first || first >= levels || count != 1 || dimension == 4 ||
        plane.sliceSize != plane.size || plane.levels[0].samples != 1) {
        return size;
    }
    // Standard mips are contiguous, smallest first. Packed mips share the
    // initial tile; their individual offsets are not allocation boundaries.
    const auto& mip = plane.levels[first];
    return std::min(size, mip.tail ? plane.alignment : mip.offset + mip.sliceSize);
}
ResidentMips TextureLayout::residentMips(uint32_t firstShown) const {
    if (!levels) {
        return {0, size};
    }
    auto first = std::min({firstShown, planes[0].standard, levels - 1});
    auto bytes = bytesFrom(first);
    return {bytes == size ? 0u : first, bytes};
}
uint32_t mipCount(const ResourceDesc& d) {
    if (d.mips) {
        return d.mips;
    }
    return std::bit_width(
        std::max<uint64_t>({1, d.width, d.height, d.dimension == 4 ? unsigned(d.depth) : 1u}));
}
uint32_t suggestSwizzle(const ResourceDesc& d) {
    if (d.dimension == 2) {
        return 0;
    }
    if (d.flags & 2) {
        return 24;
    }
    return d.flags & 1 ? 27 : 5;
}
Element copyElement(uint32_t f) {
    constexpr Formats packed[] = {{5, 8, {12}},  {19, 22, {8}},   {44, 47, {4}},   {118, 120, {3}},
                                  {68, 69, {2}}, {189, 189, {4}}, {191, 191, {4}}, {190, 190, {1}}};
    for (const auto& item : packed) {
        if (f >= item.first && f <= item.last) {
            return item.element;
        }
    }
    return textureElement(f);
}
std::optional<CopySpan> PlacedFootprint::span(std::array<uint32_t, 3> at,
                                              std::array<uint32_t, 3> size) const {
    const auto element = copyElement(format);
    if (!element.bytes || !size[1] || !size[2]) {
        return std::nullopt;
    }
    // The title describes BC regions in texels, but partial edge blocks
    // occupy a full element in both the row and slice strides.
    auto blocks = [b = element.block](uint64_t n) { return (n + b - 1) / b; };
    uint64_t x = at[0] / element.block, y = at[1] / element.block, z = at[2];
    auto w = blocks(size[0]), h = blocks(size[1]), rows = blocks(height);
    if (x + w > blocks(width) || y + h > rows || z + size[2] > depth) {
        return std::nullopt;
    }
    auto start = [&](uint64_t slice, uint64_t row) {
        return (__uint128_t(slice) * rows + row) * rowPitch + x * element.bytes;
    };
    auto end = start(z + size[2] - 1, y + h - 1) + w * element.bytes;
    if (end > UINT64_MAX) {
        return std::nullopt;
    }
    return CopySpan{uint64_t(start(z, y)), uint64_t(end)};
}
AllocationInfo footprint(const ResourceDesc& resource) {
    auto info = texture(resource);
    auto bytes = info.alignment ? info.size : rawSize(resource);
    uint64_t minimum = resource.samples > 1 ? 4194304 : 65536;
    auto alignment = std::max(resource.alignment, info.alignment ? info.alignment : minimum);
    if (!bytes || !std::has_single_bit(alignment)) {
        return {};
    }
    uint64_t quantum = info.alignment ? alignment : 65536;
    if (bytes > UINT64_MAX - (quantum - 1)) {
        return {};
    }
    return {align(bytes, quantum), alignment};
}
AllocationInfo packResources(uint32_t count, const ResourceDesc* resources,
                             const ResourceDesc1* extended, ResourceOffset* each) {
    AllocationInfo total{0, 65536};
    if (!resources && !extended) {
        return total;
    }
    for (unsigned i = 0; i < count; ++i) {
        auto info = footprint(resources ? resources[i] : extended[i].resource);
        uint64_t offset = info.alignment ? align(total.size, info.alignment) : UINT64_MAX;
        if (each) {
            each[i] = {offset, info.alignment, info.size};
        }
        if (!info.alignment || offset < total.size || offset > UINT64_MAX - info.size) {
            return {};
        }
        total = {offset + info.size, std::max(total.alignment, info.alignment)};
    }
    return total;
}
namespace {
struct CopyRows {
    PlacedFootprint layout;
    uint32_t rows = UINT32_MAX;
    uint64_t bytes = UINT64_MAX;

    bool place(uint64_t& end) {
        if (layout.offset == UINT64_MAX || end > UINT64_MAX - 511) {
            return false;
        }
        auto start = align(end, 512);
        auto lines = uint64_t(rows) * layout.depth;
        auto limit = start + __uint128_t(layout.rowPitch) * (lines - 1) + bytes;
        if (limit > UINT64_MAX) {
            return false;
        }
        layout.offset = start;
        end = uint64_t(limit);
        return true;
    }
};
CopyRows bufferRow(uint64_t width, uint32_t index) {
    if (index || width > UINT32_MAX - 255) {
        return {};
    }
    return {{0, 0, uint32_t(width), 1, 1, uint32_t(align(width, 256))}, 1, width};
}
CopyRows rowsOf(const ResourceDesc& desc, uint32_t index) {
    if (desc.dimension == 1) {
        return bufferRow(desc.width, index);
    }
    auto levels = mipCount(desc), mip = index % levels;
    auto slices = desc.dimension == 4 ? 1u : std::max<unsigned>(1, desc.depth);
    auto plane = index / levels / slices;
    bool split =
        (desc.format >= 19 && desc.format <= 22) || (desc.format >= 44 && desc.format <= 47);
    if (plane > unsigned(split) || mip >= 64 || (desc.width >> mip) > UINT32_MAX) {
        return {};
    }
    auto format = split ? (plane ? 60u : 39u) : desc.format;
    auto [bytes, block, stencil] = copyElement(format);
    if (!bytes) {
        return {};
    }
    auto width = align(std::max<uint64_t>(1, desc.width >> mip), block);
    auto height = align(std::max<uint64_t>(1, uint64_t(desc.height) >> mip), block);
    auto depth = desc.dimension == 4 ? std::max<uint64_t>(1, uint64_t(desc.depth) >> mip) : 1u;
    auto row = width / block * bytes, pitch = align(row, split ? 512 : 256);
    if (pitch > UINT32_MAX || height > UINT32_MAX) {
        return {};
    }
    return {{0, format, uint32_t(width), uint32_t(height), uint32_t(depth), uint32_t(pitch)},
            uint32_t(height / block),
            row};
}
} // namespace
void copyableFootprints(const ResourceDesc* desc, uint32_t first, uint32_t count, uint64_t base,
                        PlacedFootprint* layouts, uint32_t* rows, uint64_t* sizes,
                        uint64_t* total) {
    bool known = desc != nullptr;
    auto end = base;
    for (uint32_t i = 0; i < count; ++i) {
        auto row = desc && i <= UINT32_MAX - first ? rowsOf(*desc, first + i) : CopyRows{};
        if (!row.place(end)) {
            row = {};
            known = false;
        }
        if (layouts) {
            layouts[i] = row.layout;
        }
        if (rows) {
            rows[i] = row.rows;
        }
        if (sizes) {
            sizes[i] = row.bytes;
        }
    }
    if (total) {
        *total = known ? end - base : UINT64_MAX;
    }
}
} // namespace martini::xbox
