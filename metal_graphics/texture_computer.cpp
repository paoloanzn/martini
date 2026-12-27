#include "texture_computer.hpp"

#include "xbox_host/game_runtime.hpp"
#include "xbox_host/import_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
namespace martini::xbox {
namespace {
constexpr uint32_t invalid = 0x80070057, unsupported = 0x80004001;
constexpr uint64_t tile = 65536;
// XG copies and page updates can miss every sampled block. Track recent ranges
// exactly. For longer scatter bursts, remember the last write per 64 KiB page.
// Addresses 4 GiB apart share a slot; collisions only cause extra hash checks.
std::array<uint64_t, 65536> pageWrites{};
struct TiledWrite {
    uint64_t base, size;
    bool overlaps(uint64_t at, uint64_t length) const {
        return at >= base ? at - base < size : base - at < length;
    }
    std::pair<uint64_t, uint64_t> pages() const {
        auto first = base / tile;
        auto last = (base + std::min(size - 1, UINT64_MAX - base)) / tile;
        return {first, std::min(last + 1, first + pageWrites.size())};
    }
    bool pageWrittenSince(uint64_t cursor) const {
        auto [first, end] = pages();
        for (auto page = first; page < end; ++page) {
            if (pageWrites[page % pageWrites.size()] > cursor) {
                return true;
            }
        }
        return false;
    }
};
std::array<TiledWrite, 256> writes{};
std::mutex writeLock;
std::atomic_uint64_t published{0};
void noteTextureWrite(const uint8_t* tiled, const PlaneLayout& plane) {
    martini::xbox::noteTextureWrite(reinterpret_cast<uintptr_t>(tiled) + plane.offset, plane.size);
}
// A 256-byte microtile is a grid of contiguous runs. For each run, the row
// and column contribute disjoint low address bits. Higher bits select the tile.
template <size_t Columns, size_t Rows> struct MicroTile {
    uint8_t x[Columns], y[Rows];
    static constexpr unsigned run = 256 / (Columns * Rows);
    static constexpr unsigned rowBytes = Columns * run;
    static constexpr unsigned rows = Rows;
    bool matches(const TextureAddress& a) const {
        if (a.bytes > run || a.x0 * a.bytes % rowBytes || a.y0 % rows) {
            return false;
        }
        for (unsigned i = 0; i < rowBytes; i += a.bytes) {
            if (a.xs[i / a.bytes] != x[i / run] + i % run) {
                return false;
            }
        }
        return std::equal(y, y + rows, a.ys);
    }
};
// Thin standard/display and Z-order permutations, shared by tile and detile.
constexpr MicroTile<4, 4> transposed{{0, 64, 128, 192}, {0, 16, 32, 48}};
constexpr MicroTile<2, 4> display16{{0, 64}, {0, 32, 128, 160}};
constexpr MicroTile<4, 4> display8{{0, 32, 64, 96}, {0, 16, 128, 144}};
constexpr MicroTile<4, 4> depth8{{0, 32, 128, 160}, {0, 16, 64, 80}};
constexpr MicroTile<2, 8> standard4{{0, 128}, {0, 16, 32, 48, 64, 80, 96, 112}};
constexpr MicroTile<2, 8> display4{{0, 64}, {0, 16, 32, 48, 128, 144, 160, 176}};
constexpr MicroTile<4, 8> depth4{{0, 16, 64, 80}, {0, 8, 32, 40, 128, 136, 160, 168}};
constexpr MicroTile<1, 16> standard1{
    {0}, {0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240}};
constexpr MicroTile<2, 16> display1{
    {0, 64}, {0, 16, 8, 24, 32, 48, 40, 56, 128, 144, 136, 152, 160, 176, 168, 184}};

template <bool Into> struct Transfer {
    const TextureAddress& a;
    const uint8_t* src;
    uint8_t* dst;
    size_t row, pitch;
    unsigned first, slices;
    void copy(size_t tiled, size_t linear, size_t n) const {
        if constexpr (Into) {
            std::memcpy(dst + tiled, src + linear, n);
        } else {
            std::memcpy(dst + linear, src + tiled, n);
        }
    }
    template <const auto& M> void micro(size_t tiled, size_t linear) const {
        for (unsigned y = 0; y < M.rows; ++y) {
            for (unsigned x = 0; x < std::size(M.x); ++x) {
                copy(tiled + M.y[y] + M.x[x], linear + y * row + x * M.run, M.run);
            }
        }
    }
    template <const auto& M> bool interior() const {
        if (a.height < M.rows || a.width * a.bytes < M.rowBytes || !M.matches(a)) {
            return false;
        }
        const auto width = M.rowBytes / a.bytes;
        const auto right = a.width - a.width % width;
        const auto bottom = a.height - a.height % M.rows;
        for (unsigned z = 0; z < slices; ++z) {
            for (unsigned y = 0; y < bottom; y += M.rows) {
                auto linear = z * pitch + y * row;
                for (unsigned x = 0; x < right; x += width) {
                    micro<M>(a.offset(x, y, z + first), linear);
                    linear += M.rowBytes;
                }
            }
        }
        edges(right, bottom);
        return true;
    }
    template <unsigned N> void partial(unsigned right, unsigned bottom) const {
        for (unsigned z = 0; z < slices; ++z) {
            for (unsigned y = right == a.width ? bottom : 0; y < a.height; ++y) {
                auto line = z * pitch + y * row;
                for (unsigned x = y < bottom ? right : 0; x < a.width; ++x) {
                    copy(a.offset(x, y, z + first), line + x * N, N);
                }
            }
        }
    }
    void edges(unsigned right, unsigned bottom) const {
        constexpr auto copies =
            std::array{&Transfer::partial<1>, &Transfer::partial<2>, &Transfer::partial<4>,
                       &Transfer::partial<8>, &Transfer::partial<16>};
        (this->*copies[std::countr_zero(a.bytes)])(right, bottom);
    }
    bool tiled() const {
        return interior<transposed>() || interior<display16>() || interior<display8>() ||
               interior<depth8>() || interior<standard4>() || interior<display4>() ||
               interior<depth4>() || interior<standard1>() || interior<display1>();
    }
    void run() const {
        if (!a.xs) {
            for (unsigned z = 0; z < slices; ++z) {
                for (unsigned y = 0; y < a.height; ++y) {
                    copy(a.offset(0, y, z + first), z * pitch + y * row, a.width * a.bytes);
                }
            }
        } else if (a.bz != 1 || !tiled()) {
            edges(0, 0);
        }
    }
};
} // namespace
void noteTextureWrite(uint64_t address, uint64_t size) {
    if (!size) {
        return;
    }
    std::scoped_lock lock(writeLock);
    auto index = published.load(std::memory_order_relaxed);
    TiledWrite range{address, size};
    writes[index % writes.size()] = range;
    auto [first, end] = range.pages();
    for (auto page = first; page < end; ++page) {
        pageWrites[page % pageWrites.size()] = index + 1;
    }
    published.store(index + 1, std::memory_order_release);
}
bool textureWrittenSince(uint64_t& cursor, uint64_t address, uint64_t size) {
    if (!size || cursor == published.load(std::memory_order_acquire)) {
        return false;
    }
    // Never wait on the render thread. A racing writer leaves our cursor intact.
    std::unique_lock lock(writeLock, std::try_to_lock);
    if (!lock) {
        return true;
    }
    auto first = cursor;
    cursor = published.load(std::memory_order_relaxed);
    if (cursor - first > writes.size()) {
        return TiledWrite{address, size}.pageWrittenSince(first);
    }
    while (first != cursor) {
        if (writes[first++ % writes.size()].overlaps(address, size)) {
            return true;
        }
    }
    return false;
}
static bool validTransfer(const TextureAddress& address, size_t size, size_t pitch) {
    if (!address.width || !address.height || !address.depth ||
        pitch < size_t(address.width) * address.bytes ||
        pitch > SIZE_MAX / address.height / address.depth) {
        return false;
    }
    // Block indices increase monotonically; XOR permutes bytes within the block only.
    auto last = address.offset(address.width - 1, address.height - 1, address.depth - 1);
    auto unit = address.xs ? address.alignment : address.bytes;
    if (size < unit || (last & ~(unit - 1)) > size - unit) {
        return false;
    }
    return true;
}
bool detileTexture(const TextureAddress& address, const uint8_t* src, size_t size, uint8_t* dst,
                   size_t pitch) {
    if (!src || !dst || !validTransfer(address, size, pitch)) {
        return false;
    }
    Transfer<false>{address, src, dst, pitch, pitch * address.height, 0, address.depth}.run();
    return true;
}
// DXGI B4G4R4A4_UNORM and Metal ABGR4Unorm differ by one nibble.
// Rotate only the texels. Metal's staging pitch may include padding.
static void rotateNibbles(const TextureAddress& a, uint8_t* dst, size_t pitch, int shift) {
    for (size_t y = 0; y < size_t(a.height) * a.depth; ++y) {
        auto* row = dst + y * pitch;
        for (size_t x = 0; x < a.width; ++x) {
            uint16_t value;
            std::memcpy(&value, row + x * 2, 2);
            value = std::rotl(value, shift);
            std::memcpy(row + x * 2, &value, 2);
        }
    }
}
bool detileHostTexture(const TextureAddress& a, uint32_t format, std::span<const uint8_t> src,
                       std::span<uint8_t> dst, size_t pitch) {
    if (!pitch || dst.size() / pitch < size_t(a.height) * a.depth ||
        (format == 115 && a.bytes != 2) ||
        !detileTexture(a, src.data(), src.size(), dst.data(), pitch)) {
        return false;
    }
    if (format == 115) {
        rotateNibbles(a, dst.data(), pitch, 4);
    }
    return true;
}
bool tileHostTexture(const TextureAddress& a, uint32_t format, std::span<uint8_t> linear,
                     std::span<uint8_t> tiled, size_t pitch) {
    if (!pitch || linear.size() / pitch < size_t(a.height) * a.depth ||
        (format == 115 && a.bytes != 2) || !validTransfer(a, tiled.size(), pitch)) {
        return false;
    }
    if (format == 115) {
        rotateNibbles(a, linear.data(), pitch, -4);
    }
    Transfer<true>{a, linear.data(), tiled.data(), pitch, pitch * a.height, 0, a.depth}.run();
    return true;
}
// Do not skip a packed tail or a zero overwrite of a previously uploaded mip.
bool zeroTextureLevel(const TextureLayout& layout, unsigned level, std::span<const uint8_t> tiled) {
    const auto& plane = layout.planes[0];
    if (layout.count != 1 || level >= plane.standard || level >= layout.levels ||
        !plane.sliceSize || plane.size % plane.sliceSize) {
        return false;
    }
    auto begin = plane.levels[level].offset;
    auto end = level ? plane.levels[level - 1].offset : plane.sliceSize;
    if (end <= begin || end > plane.sliceSize) {
        return false;
    }
    for (uint64_t at = 0; at < plane.size; at += plane.sliceSize) {
        if (at + end > tiled.size() || std::ranges::any_of(tiled.subspan(at + begin, end - begin),
                                                           [](uint8_t v) { return v != 0; })) {
            return false;
        }
    }
    return true;
}
// native/textures.rs::eval_detile_offset. Reuse the XG address tables so
// the CPU and the upload shader see identical Series S/X equations.
uint64_t DetilePlan::offset(const DetileMip& mip, uint32_t x, uint32_t y) const {
    x += mip.tailX;
    y += mip.tailY;
    auto inBlock = mip.baseXor;
    for (unsigned i = 0; i < xBits.size(); ++i) {
        if (x & (1u << i)) {
            inBlock ^= xBits[i];
        }
        if (y & (1u << i)) {
            inBlock ^= yBits[i];
        }
    }
    uint64_t tileIndex = uint64_t(y / blockH) * mip.pitchBlocks + x / blockW;
    return mip.srcOffset + (tileIndex << blockLog2) + inBlock;
}
static bool validateMip(const DetilePlan& plan, const DetileMip& mip, const TextureAddress& addr) {
    auto matches = [&](uint32_t x, uint32_t y) {
        auto at = plan.offset(mip, x, y);
        return at <= plan.tiledSize - addr.bytes && at == addr.offset(x, y, mip.hostSlice);
    };
    for (unsigned step = 1; step < 4096; step *= 2) {
        if ((step < addr.width && !matches(step, 0)) || (step < addr.height && !matches(0, step))) {
            return false;
        }
    }
    auto x = addr.width - 1, y = addr.height - 1;
    return matches(0, 0) && matches(x, 0) && matches(0, y) && matches(x, y) &&
           matches(addr.width / 2, addr.height / 2);
}
static bool foldOrigin(const TextureAddress& addr) {
    return !(addr.x0 & (std::bit_ceil(addr.width) - 1)) &&
           !(addr.y0 & (std::bit_ceil(addr.height) - 1));
}
static bool eligiblePlan(const TextureAddress& a) {
    return a.xs && a.width && a.height && a.depth && a.bz == 1 && std::has_single_bit(a.bw) &&
           std::has_single_bit(a.bh) && std::has_single_bit(a.bytes) && a.bytes <= 16 &&
           std::has_single_bit(a.alignment) && a.alignment >= 256 && a.alignment <= (1u << 20) &&
           foldOrigin(a);
}
static bool addPlanMip(DetilePlan& plan, const TextureAddress& a, const ResourceDesc& desc,
                       unsigned level, unsigned skip) {
    if (!a.width || !a.height || !a.depth || a.bz != 1 || !a.xs) {
        return false;
    }
    bool fold = foldOrigin(a);
    uint32_t tx = fold ? 0 : a.x0, ty = fold ? 0 : a.y0;
    for (unsigned slice = 0; slice < a.depth; ++slice) {
        uint64_t base = a.base + a.slice * slice;
        auto baseXor = fold ? uint32_t((a.offset(0, 0, slice) - base) & (a.alignment - 1))
                            : uint32_t(a.zs[slice & 511]);
        DetileMip mip{base,
                      level - skip,
                      slice,
                      a.width,
                      a.height,
                      std::max(1u, uint32_t(desc.width >> level)),
                      std::max(1u, desc.height >> level),
                      (a.x0 || a.y0) ? 0u : (a.pitch / a.bw),
                      tx,
                      ty,
                      baseXor};
        if (!validateMip(plan, mip, a)) {
            return false;
        }
        plan.mips.push_back(mip);
    }
    plan.uploaded |= 1u << level;
    return true;
}
std::optional<DetilePlan> DetilePlan::build(const ResourceDesc& desc, const TextureLayout& layout,
                                            std::span<const uint8_t> tiled, unsigned skip,
                                            uint32_t previous, bool seriesX) {
    if (desc.dimension != 3 || layout.count != 1 || skip >= layout.levels ||
        tiled.size() < layout.size) {
        return {};
    }
    auto top = textureAddressForConsole(desc, layout, 0, 0, seriesX);
    if (!eligiblePlan(top) || tiled.size() < top.bytes || (desc.format == 115 && top.bytes != 2)) {
        return {};
    }
    DetilePlan plan{
        tiled.size(),       top.bytes, top.bw, top.bh, uint32_t(std::countr_zero(top.alignment)),
        desc.format == 115, {},        {},     {}};
    for (unsigned b = 0; b < 12; ++b) {
        plan.xBits[b] = top.xs[1u << b];
        plan.yBits[b] = top.ys[1u << b];
    }
    for (unsigned level = skip; level < layout.levels; ++level) {
        if (!(previous & (1u << level)) && zeroTextureLevel(layout, level, tiled)) {
            continue;
        }
        auto a = textureAddressForConsole(desc, layout, 0, level, seriesX);
        if (!addPlanMip(plan, a, desc, level, skip)) {
            return {};
        }
    }
    if (plan.mips.empty()) {
        return {};
    }
    return plan;
}
struct TextureComputers::Computer {
    uint64_t* slots;
    std::atomic_uint32_t refs{1};
    TextureComputers* owner;
    ResourceDesc desc;
    TextureLayout layout;
    bool seriesX;
};
TextureComputers::~TextureComputers() = default;
uint32_t TextureComputers::create(const ResourceDesc* desc, void** out) {
    if (!desc || !out) {
        return invalid;
    }
    auto c = std::make_unique<Computer>();
    if (!textureLayout(*desc, c->layout)) {
        return invalid;
    }
    c->slots = slots_.data();
    c->owner = this;
    c->desc = *desc;
    c->seriesX = host_.runtime().console() == GameRuntime::Console::seriesX;
    std::scoped_lock lock(lock_);
    auto* ptr = c.get();
    active_.emplace(ptr, std::move(c));
    *out = ptr;
    return 0;
}
uint32_t TextureComputers::retain(Computer* c) {
    return ++c->refs;
}
uint32_t TextureComputers::release(Computer* c) {
    auto refs = --c->refs;
    if (!refs) {
        auto& owner = *c->owner;
        std::scoped_lock lock(owner.lock_);
        owner.active_.erase(c);
    }
    return refs;
}
uint32_t TextureComputers::layout(Computer* c, TextureLayout* out) {
    if (!out) {
        return invalid;
    }
    *out = c->layout;
    return 0;
}
uint64_t TextureComputers::address(Computer* c, uint32_t plane, uint32_t mip, uint64_t x,
                                   uint32_t y, uint32_t z, uint32_t, uint32_t* bit) {
    if (bit) {
        *bit = 0;
    }
    if (x > UINT32_MAX) {
        return 0;
    }
    auto at = textureAddressForConsole(c->desc, c->layout, plane, mip, c->seriesX).offset(x, y, z);
    return at == UINT64_MAX ? 0 : at;
}
uint32_t TextureComputers::transfer(Computer* c, uint32_t plane, uint32_t sub, uint8_t* tiled,
                                    uint8_t* linear, uint32_t row, uint32_t pitch, bool into) {
    if (!tiled || !linear || plane >= c->layout.count) {
        return invalid;
    }
    auto level = sub % c->layout.levels, slice = sub / c->layout.levels;
    auto a = textureAddressForConsole(c->desc, c->layout, plane, level, c->seriesX);
    if (!a.width) {
        return unsupported;
    }
    bool volume = c->desc.dimension == 4;
    if (slice >= a.depth || (volume && slice) || row < a.width * a.bytes) {
        return invalid;
    }
    unsigned slices = volume ? a.depth : 1;
    if (slices > 1 && pitch < uint64_t(a.height - 1) * row + a.width * a.bytes) {
        return invalid;
    }
    if (into) {
        Transfer<true>{a, linear, tiled, row, pitch, slice, slices}.run();
        noteTextureWrite(tiled, c->layout.planes[plane]);
    } else {
        Transfer<false>{a, tiled, linear, row, pitch, slice, slices}.run();
    }
    return 0;
}
uint32_t TextureComputers::describe(Computer* c, uint32_t* tiles, Packed* packed, uint32_t* shape,
                                    uint32_t* count, uint32_t first, Tiling* out) {
    auto& p = c->layout.planes[0];
    if (p.alignment != tile) {
        return 0x80004005;
    }
    if (p.levels[0].sliceDepth != 1) {
        return unsupported;
    }
    if (count && *count && !out) {
        return invalid;
    }
    if (tiles) {
        *tiles = p.size / tile;
    }
    auto bits = 16 - std::countr_zero(p.bytes);
    auto samples = std::countr_zero(p.levels[0].samples);
    uint32_t bw = 1u << ((bits + 1) / 2 - (samples + 1) / 2),
             bh = 1u << (bits - samples - std::countr_zero(bw));
    if (shape) {
        auto block = p.levels[0].pitchTexels / p.levels[0].padded[0];
        shape[0] = bw * block;
        shape[1] = bh * block;
        shape[2] = 1;
    }
    if (packed) {
        *packed = {uint8_t(p.standard), uint8_t(p.packed), uint32_t(p.packed != 0), 0};
    }
    if (!count) {
        return 0;
    }
    auto slices = uint32_t(p.size / p.sliceSize);
    auto available = p.standard * (p.packed ? std::min(slices, 2u) : slices);
    *count = std::min(*count, available - std::min(available, first));
    for (unsigned i = 0; i < *count; ++i) {
        auto slice = (first + i) / p.standard;
        auto& m = p.levels[(first + i) % p.standard];
        out[i] = p.packed && slice ? Tiling{}
                                   : Tiling{m.padded[0] / bw, uint16_t(m.padded[1] / bh), 1,
                                            uint32_t((slice * p.sliceSize + m.offset) / tile)};
    }
    return 0;
}
TextureComputers::TextureComputers(Host& host) : host_(host) {
    for (auto index : {3, 4, 5, 7, 11, 12}) {
        slots_[index] = host.method("i>w", +[](Computer*) { return unsupported; });
    }
    slots_[0] = host.method("i>w", retain);
    slots_[1] = host.method("i>w", release);
    slots_[2] = host.method("ii>w", layout);
    slots_[6] = host.method("iwwiwwwi>i", address);
    slots_[8] = host.method(
        "iiwwiww>w", +[](Computer* c, uint8_t* tiled, uint32_t plane, uint32_t sub, uint8_t* linear,
                         uint32_t row, uint32_t pitch) {
            return transfer(c, plane, sub, tiled, linear, row, pitch, true);
        });
    slots_[9] = host.method(
        "iiwwwiww>w", +[](Computer* c, uint8_t* linear, uint32_t plane, uint32_t sub, uint32_t,
                          uint8_t* tiled, uint32_t row, uint32_t pitch) {
            return transfer(c, plane, sub, tiled, linear, row, pitch, false);
        });
    slots_[10] = host.method("iiiiiwi>w", describe);
    host.requireMethods(slots_, "XGTextureComputer");
}
} // namespace martini::xbox
