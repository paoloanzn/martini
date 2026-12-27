#pragma once
#include "resource_footprints.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>
namespace martini::xbox {
class Host;
// One native thin-2D detile pass. Element extents address blocks for BC;
// texture extents remain texels even for mips smaller than a block.
struct DetileMip {
    uint64_t srcOffset;
    size_t hostMip, hostSlice;
    uint32_t elemW, elemH, texW, texH, pitchBlocks, tailX, tailY, baseXor;
};
struct DetilePlan {
    size_t tiledSize;
    uint32_t elementBytes, blockW, blockH, blockLog2;
    bool rotateB4G4R4A4;
    std::array<uint32_t, 12> xBits, yBits;
    std::vector<DetileMip> mips;
    uint32_t uploaded = 0;
    uint64_t offset(const DetileMip& mip, uint32_t x, uint32_t y) const;
    static std::optional<DetilePlan> build(const ResourceDesc& desc, const TextureLayout& layout,
                                           std::span<const uint8_t> tiled, unsigned skip,
                                           uint32_t previous, bool seriesX);
};
template <class Buffer, class Texture> struct PoolUpload {
    Buffer buffer;
    const uint8_t* title;
    Texture texture;
    DetilePlan plan;
};
// Like ResourceBackend, advertise only implemented paths. A failed batch
// retries its entries individually; a failed entry uses the CPU detiler.
template <class Buffer, class Texture> struct PoolDetiler {
    using Upload = PoolUpload<Buffer, Texture>;
    using Batch = bool (*)(std::span<const Upload>);
    using Single = bool (*)(const Upload&);
    Batch batch = nullptr;
    Single single = nullptr;
    bool detileBatch(std::span<const Upload> uploads) const {
        return batch && batch(uploads);
    }
    bool detileFromPool(const Upload& upload) const {
        return single && single(upload);
    }
    void upload(std::span<const Upload> uploads, const auto& cpu) const {
        if (!detileBatch(uploads)) {
            for (const auto& entry : uploads) {
                if (!detileFromPool(entry)) {
                    cpu(entry);
                }
            }
        }
    }
};
TextureAddress textureAddressForConsole(const ResourceDesc& desc, const TextureLayout& layout,
                                        unsigned plane, unsigned level, bool seriesX);
// Copy all slices of one mip. A dropped top mip need not be present in the tiled prefix.
bool detileTexture(const TextureAddress& address, const uint8_t* src, size_t size, uint8_t* dst,
                   size_t pitch);
// Host texture transfers convert packed formats, unlike XG CPU copies.
bool detileHostTexture(const TextureAddress& address, uint32_t format, std::span<const uint8_t> src,
                       std::span<uint8_t> dst, size_t pitch);
bool tileHostTexture(const TextureAddress& address, uint32_t format, std::span<uint8_t> linear,
                     std::span<uint8_t> tiled, size_t pitch);
bool zeroTextureLevel(const TextureLayout& layout, unsigned level, std::span<const uint8_t> tiled);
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
