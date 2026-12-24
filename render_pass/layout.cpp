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
    case Kind::Geometry:
        return packet.size() == 11;
    case Kind::Indirect:
        return packet.size() == 17;
    case Kind::Barrier:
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
    return is_boundary(command.kind) || encoders[static_cast<std::size_t>(command.kind)] != nullptr;
}

struct Bindings {
    bool pipeline = false;
    bool draw = false;

    void observe(Kind kind, Layout& layout) {
        pipeline |= kind == Kind::Pipeline;
        if (kind == Kind::Draw || kind == Kind::DrawIndexed || kind == Kind::DrawMesh) {
            layout.needs_pipeline |= !pipeline;
            draw = true;
        }
    }

    [[nodiscard]] Decoded finish(const Layout& layout, Entry entry) const {
        if (entry == Entry::Whole && layout.boundary().kind != Kind::EndPass) {
            return Decoded::Invalid;
        }
        if (layout.needs_pipeline && entry != Entry::Bound) {
            return Decoded::Invalid;
        }
        return draw ? Decoded::Ready : Decoded::NoDraw;
    }
};

} // namespace

Decoded decode(std::span<const Word> words, const Encoders& encoders, Entry entry, Layout& layout) {
    Bindings bindings;
    layout.count = 0;
    layout.fingerprint = 0;
    layout.needs_pipeline = false;
    std::uint32_t offset = 0;
    while (!words.empty()) {
        const Command command{static_cast<Kind>(words.front() & 0xffffU),
                              static_cast<std::uint16_t>(words.front() >> 16U),
                              offset};
        if (!supported(command, words, encoders)) {
            return Decoded::Invalid;
        }
        layout.commands[layout.count++] = command;
        layout.fingerprint = (layout.fingerprint ^ command.header()) * 1099511628211ULL;
        if (is_boundary(command.kind) || layout.count == Layout::capacity) {
            layout.body_words = offset;
            return bindings.finish(layout, entry);
        }
        bindings.observe(command.kind, layout);
        words = words.subspan(command.length);
        offset += command.length;
    }
    return Decoded::Invalid;
}

} // namespace martini
