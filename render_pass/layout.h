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

    // Includes the EndPass sentinel so the generated guard checks the entire boundary.
    [[nodiscard]] std::span<const Command> sequence() const {
        return std::span{commands}.first(count);
    }
};

// Only called on a prediction miss. Reject the entire pass on any unsupported command.
[[nodiscard]] bool decode(std::span<const Word> words, const Encoders& encoders, Layout& layout);

} // namespace martini
