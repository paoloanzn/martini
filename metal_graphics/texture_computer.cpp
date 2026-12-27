#include "texture_computer.hpp"

#include "xbox_host/import_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
namespace martini::xbox {
namespace {
constexpr uint32_t invalid = 0x80070057, unsupported = 0x80004001;
constexpr uint64_t tile = 65536;
struct Transfer {
    uint8_t *tiled, *linear;
    uint32_t row, pitch;
    bool into;
    template <unsigned N>
    void copy(const TextureAddress& a, uint32_t first, uint32_t slices) const {
        for (uint64_t z = 0; z < slices; ++z) {
            for (uint64_t y = 0; y < a.height; ++y) {
                auto* line = linear + z * pitch + y * row;
                for (unsigned x = 0; x < a.width; ++x) {
                    auto* elem = tiled + a.offset(x, y, z + first);
                    if (into) {
                        std::memcpy(elem, line + x * N, N);
                    } else {
                        std::memcpy(line + x * N, elem, N);
                    }
                }
            }
        }
    }
};
} // namespace
struct TextureComputers::Computer {
    uint64_t* slots;
    std::atomic_uint32_t refs{1};
    TextureComputers* owner;
    ResourceDesc desc;
    TextureLayout layout;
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
    auto at = TextureAddress(c->desc, c->layout, plane, mip).offset(x, y, z);
    return at == UINT64_MAX ? 0 : at;
}
uint32_t TextureComputers::transfer(Computer* c, uint32_t plane, uint32_t sub, uint8_t* tiled,
                                    uint8_t* linear, uint32_t row, uint32_t pitch, bool into) {
    if (!tiled || !linear || plane >= c->layout.count) {
        return invalid;
    }
    auto level = sub % c->layout.levels, slice = sub / c->layout.levels;
    TextureAddress a(c->desc, c->layout, plane, level);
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
    constexpr auto copies = std::array{&Transfer::copy<1>, &Transfer::copy<2>, &Transfer::copy<4>,
                                       &Transfer::copy<8>, &Transfer::copy<16>};
    Transfer run{tiled, linear, row, pitch, into};
    (run.*copies[std::countr_zero(a.bytes)])(a, slice, slices);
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
TextureComputers::TextureComputers(Host& host) {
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
