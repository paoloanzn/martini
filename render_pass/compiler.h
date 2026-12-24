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
    VertexBuffers = 22,
};

// Each handler gets the live encoder context and the first operand, without the header.
// A null handler opts that command out. Handlers must not modify the sealed stream.
using Encode = void (*)(void* context, const Word* operands) noexcept;
inline constexpr std::size_t kind_count = static_cast<std::size_t>(Kind::VertexBuffers) + 1;
using Encoders = std::array<Encode, kind_count>;

// Cumulative per-lane counters. Every attempt is rejected, cold, saturated,
// unavailable (e.g. compilation pending or failed), or successfully replayed.
struct PassStats {
    std::uint64_t attempts = 0;
    std::uint64_t rejected = 0;
    std::uint64_t cold = 0;
    std::uint64_t saturated = 0;
    std::uint64_t unavailable = 0;
    std::uint64_t prediction_misses = 0;
    std::uint64_t replays = 0;
    std::uint64_t commands = 0;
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
    [[nodiscard]] PassStats stats() const noexcept;

    // For offline prewarming and tests. Never call on the frame path.
    void finish_compilation();

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace martini
