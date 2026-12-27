#pragma once
#include "resource_footprints.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
namespace martini::xbox {
class Host;
TextureAddress textureAddressForConsole(const ResourceDesc& desc, const TextureLayout& layout,
                                        unsigned plane, unsigned level, bool seriesX);
// Copy all slices of one mip. A dropped top mip need not be present in the tiled prefix.
bool detileTexture(const TextureAddress& address, const uint8_t* src, size_t size, uint8_t* dst,
                   size_t pitch);
// Publish a completed write for each guest virtual range that can see the new data.
void noteTextureWrite(uint64_t address, uint64_t size);
// Advance one placement's cursor. A hit means confirm the snapshot before reusing it.
bool textureWrittenSince(uint64_t& cursor, uint64_t address, uint64_t size);
class TextureComputers {
    struct Computer;
    struct Packed {
        uint8_t standard, packed;
        uint32_t tiles, start;
    };
    struct Tiling {
        uint32_t width;
        uint16_t height, depth;
        uint32_t start;
    };
    Host& host_;
    std::array<uint64_t, 13> slots_{};
    std::mutex lock_;
    std::unordered_map<Computer*, std::unique_ptr<Computer>> active_;
    static uint32_t retain(Computer* c);
    static uint32_t release(Computer* c);
    static uint32_t layout(Computer* c, TextureLayout* out);
    static uint64_t address(Computer* c, uint32_t plane, uint32_t mip, uint64_t x, uint32_t y,
                            uint32_t z, uint32_t sample, uint32_t* bit);
    static uint32_t describe(Computer* c, uint32_t* tiles, Packed* packed, uint32_t* shape,
                             uint32_t* count, uint32_t first, Tiling* out);
    static uint32_t transfer(Computer* c, uint32_t plane, uint32_t sub, uint8_t* tiled,
                             uint8_t* linear, uint32_t row, uint32_t pitch, bool into);

  public:
    explicit TextureComputers(Host& host);
    ~TextureComputers();
    uint32_t create(const ResourceDesc* desc, void** out);
};
} // namespace martini::xbox
