#pragma once
#include "shader_translation/gfx10.hpp"

namespace martini::shader {
struct Block {
    enum Exit : uint8_t { end, indirect, jump, branch };
    uint32_t offset = 0;
    // Half-open range in the reachable machine instruction list. Copies of
    // split loop bodies share immutable code but have separate successors.
    size_t first = 0, last = 0;
    Exit exit = end;
    std::array<size_t, 2> targets{};
    std::vector<size_t> predecessors;
    size_t edgeCount() const {
        return exit == branch ? 2 : size_t(exit == jump);
    }
    std::span<const size_t> successors() const {
        return std::span(targets).first(edgeCount());
    }
};
struct ControlFlow {
    std::vector<Block> blocks;
    std::vector<size_t> order;
    std::vector<size_t> dominator;
};
ControlFlow controlFlow(std::span<const Instruction> code);
} // namespace martini::shader
