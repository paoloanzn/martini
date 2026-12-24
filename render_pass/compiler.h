#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace martini {

using Word = std::uint64_t;

// WinMac's sealed stream ABI (winmac-gpu/src/metal/stream.rs). Values are wire IDs.
enum class Kind : std::uint8_t {
    Invalid = 0,
    Barrier = 2,
    EndPass = 6,
    Pipeline = 7,
    Raster = 8,
    Viewports = 9,
    Scissors = 10,
    BlendColor = 11,
    StencilRef = 12,
    Args = 13,
    Draw = 14,
    DrawIndexed = 15,
    DrawMesh = 16,
    Geometry = 19,
    Indirect = 21,
    VertexBuffers = 22,
};

// Each handler gets the live encoder context and the first operand, without the header.
// A null handler opts that command out. Handlers must not modify the sealed stream.
using Encode = void (*)(void* context, const Word* operands) noexcept;
inline constexpr std::size_t kind_count = static_cast<std::size_t>(Kind::VertexBuffers) + 1;
using Encoders = std::array<Encode, kind_count>;

// Only a live render encoder with a bound pipeline may resume directly at a draw.
enum class Entry : std::uint8_t { Whole, Begin, Resume, Bound };

struct Segment {
    std::size_t words = 0; // Validated span; consumed ONLY if replayed.
    bool replayed = false;
    bool more = false;          // Capacity boundary: try again at this offset, even after fallback.
    std::uint16_t commands = 0; // Does not include the boundary or unvalidated packets.
    Word fingerprint = 0;
};

// Cumulative per-lane counters. Attempts include continuations. Prediction misses count
// only replays recovered by indexed lookup, never rejected or non-resident layouts.
struct PassStats {
    std::uint64_t passes = 0;
    std::uint64_t attempts = 0;
    std::uint64_t rejected = 0;
    std::uint64_t no_draw = 0;
    std::uint64_t cold = 0;
    std::uint64_t saturated = 0;
    std::uint64_t unavailable = 0;
    std::uint64_t evictions = 0;
    std::uint64_t prediction_hits = 0;
    std::uint64_t length_hits = 0;
    std::uint64_t prediction_misses = 0;
    std::uint64_t guard_failures = 0;
    std::uint64_t replays = 0;
    std::uint64_t partial_replays = 0;
    std::uint64_t comparisons = 0;
    std::uint64_t commands = 0;
    std::uint64_t fallback_commands = 0; // Validated segments only, excluding boundary packets.
    std::uint64_t elided = 0;
    std::uint64_t compiled = 0;
    std::uint64_t failures = 0;
    std::uint64_t compile_us = 0;
};

// One instance per serialized submission lane. The encoder functions must outlive it.
class PassCompiler {
public:
    explicit PassCompiler(const Encoders& encoders);
    ~PassCompiler();
    PassCompiler(const PassCompiler&) = delete;
    PassCompiler& operator=(const PassCompiler&) = delete;

    // Called after BeginPass. The span must include EndPass and may include later passes.
    // Returns words consumed BEFORE EndPass, which the bridge still handles for aliasing.
    // Zero means no side effects: continue interpreting at the original cursor.
    [[nodiscard]] std::size_t try_encode(std::span<const Word> body, void* context) noexcept;
    // Begin at a pass start or resume after WinMac handled a boundary. Never consume a
    // barrier, geometry/indirect operation or EndPass. Calls must not re-enter this lane.
    [[nodiscard]] Segment
    try_segment(std::span<const Word> body, void* context, Entry entry) noexcept;
    [[nodiscard]] PassStats stats() const noexcept;
    void realtime(bool frozen) noexcept;
    // Diagnostic holdout: identify the same layout without executing or training it.
    [[nodiscard]] Segment inspect(std::span<const Word> body, Entry entry) noexcept;

    // For offline prewarming and tests. Never call on the frame path.
    void finish_compilation();

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace martini
