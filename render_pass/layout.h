#pragma once

#include "compiler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace martini {

// Variable packets carry a count after their header. Both decoder and native guard
// must agree on how many words each element occupies.
constexpr unsigned array_stride(Kind kind) {
    switch (kind) {
    case Kind::Viewports:
        return 3;
    case Kind::Scissors:
        return 2;
    case Kind::VertexBuffers:
        return 4;
    default:
        return 0;
    }
}

constexpr bool is_boundary(Kind kind) {
    return kind == Kind::EndPass || kind == Kind::Barrier || kind == Kind::Geometry ||
           kind == Kind::Indirect;
}

// Only the structure survives submission. Never retain a handle, pointer or argument byte.
struct Command {
    Kind kind;
    std::uint16_t length;
    std::uint32_t offset;

    [[nodiscard]] Word header() const {
        return (Word{length} << 16U) | static_cast<Word>(kind);
    }
};

struct Layout {
    static constexpr std::size_t capacity = 128;
    std::array<Command, capacity> commands{};
    std::size_t count = 0;
    std::size_t body_words = 0;
    std::uint64_t fingerprint = 0;

    bool needs_pipeline = false;

    // Includes the first unconsumed packet. Never encode or elide this sentinel.
    [[nodiscard]] const Command& boundary() const {
        return commands[count - 1];
    }

    [[nodiscard]] std::uint16_t body_count() const {
        return static_cast<std::uint16_t>(count - 1);
    }

    [[nodiscard]] bool more() const {
        return count == capacity && !is_boundary(boundary().kind);
    }

    [[nodiscard]] std::span<const Command> sequence() const {
        return std::span{commands}.first(count);
    }
};

// Do not duplicate WinMac's own raster, blend and stencil shadow comparisons.
constexpr bool comparable(const Command& command) {
    return (command.kind == Kind::Scissors || command.kind == Kind::Viewports) &&
           command.length <= 8;
}

enum class Decoded : std::uint8_t { Ready, Invalid, NoDraw };
[[nodiscard]] Decoded
decode(std::span<const Word> words, const Encoders& encoders, Entry entry, Layout& layout);

} // namespace martini
