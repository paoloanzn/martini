#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace native {
enum class Route { Invalid, OtherStage, Fallback, Metal };
// One non-aliasing linear buffer per role, bound at offset zero. Table
// offsets are in bytes; step is the number of bytes reserved per grid lane.
struct Binding {
    unsigned table, offset, step;
    bool operator==(const Binding &) const = default;
};
enum class Reduction { Direct, SIMD, Group };
struct Kernel {
    Route route;
    unsigned threads = 0, rows = 1;
    // RGBA16Uint only: source components 0..3, or 4 for constant zero.
    bool image = false;
    std::array<unsigned, 4> channels{};
    Binding input{}, output{};
    // Immutable scalar reads at buffer(2). step is total required bytes.
    Binding uniform{};
    // A nonzero size denotes a single atomic target, not a lane array.
    unsigned atomicBytes = 0;
    bool guarded = false;
    std::string source{};
    bool accepts(size_t lanes, size_t inBytes, size_t outBytes, size_t uniformBytes = 0) const;
};
// Caller owns a private temporary with exactly one consumer, equal extents
// and no aliasing, intervening observers, clears or format conversions.
Kernel fusePrivateImage(const Kernel &producer, const Kernel &consumer);
std::vector<uint8_t> read(const std::filesystem::path &path);
Kernel compile(std::span<const uint8_t> container, std::span<const uint32_t> constants,
               Reduction mode = Reduction::Direct);
} // namespace native
