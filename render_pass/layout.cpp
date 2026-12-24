#include "layout.h"

#include "compiler.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace martini {
namespace {

bool valid_array(std::span<const Word> packet, std::size_t stride) {
    // WinMac records at most 16 viewports, rectangles or vertex slots. Bound before multiplying.
    return packet.size() >= 2 && packet[1] <= 16 && packet.size() == 2 + stride * packet[1];
}

bool valid_packet(Kind kind, std::span<const Word> packet) {
    switch (kind) {
    case Kind::Invalid:
        return false;
    case Kind::Pipeline:
    case Kind::BlendColor:
    case Kind::StencilRef:
        return packet.size() == 3;
    case Kind::Raster:
        return packet.size() == 8;
    case Kind::Viewports:
    case Kind::Scissors:
    case Kind::VertexBuffers:
        return valid_array(packet, array_stride(kind));
    case Kind::Args:
        return packet.size() == 6 && packet[1] < 4;
    case Kind::Draw:
        return packet.size() == 6;
    case Kind::DrawIndexed:
        return packet.size() == 9;
    case Kind::DrawMesh:
        return packet.size() == 7;
    case Kind::EndPass:
        return packet.size() == 1 || packet.size() == 2;
    }
    return false;
}

bool supported(const Command& command, std::span<const Word> remaining, const Encoders& encoders) {
    if (command.header() != remaining.front() || command.length > remaining.size()) {
        return false;
    }
    if (!valid_packet(command.kind, remaining.first(command.length))) {
        return false;
    }
    return command.kind == Kind::EndPass ||
           encoders[static_cast<std::size_t>(command.kind)] != nullptr;
}

bool is_draw(Kind kind) {
    return kind == Kind::Draw || kind == Kind::DrawIndexed || kind == Kind::DrawMesh;
}

} // namespace

bool decode(std::span<const Word> words, const Encoders& encoders, Layout& layout) {
    bool has_draw = false;
    bool has_pipeline = false;
    layout.count = 0;
    layout.fingerprint = 0;
    std::uint32_t offset = 0;
    while (!words.empty() && layout.count < Layout::capacity) {
        // supported() round-trips the full header, including the unused high opcode bits.
        const Command command{static_cast<Kind>(words.front() & 0xffffU),
                              static_cast<std::uint16_t>(words.front() >> 16U),
                              offset};
        if (!supported(command, words, encoders)) {
            return false;
        }
        layout.commands[layout.count++] = command;
        // A lookup hint only. Generated code checks every header, even on a cache hit.
        layout.fingerprint = (layout.fingerprint ^ command.header()) * 1099511628211ULL;
        if (command.kind == Kind::EndPass) {
            layout.body_words = offset;
            return has_draw;
        }
        has_pipeline |= command.kind == Kind::Pipeline;
        if (is_draw(command.kind) && !has_pipeline) {
            return false;
        }
        has_draw |= is_draw(command.kind);
        words = words.subspan(command.length);
        offset += command.length;
    }
    return false;
}

} // namespace martini
