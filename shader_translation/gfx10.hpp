#pragma once
#include "shader_translation/dxbc.hpp"

namespace martini::shader {
enum class Encoding : uint8_t {
    sop2,
    sopk,
    sop1,
    sopc,
    sopp,
    smem,
    vop2,
    vop1,
    vopc,
    vop3,
    vop3p,
    vintrp,
    ds,
    mubuf,
    mtbuf,
    mimg,
    exp,
    flat,
    global,
    scratch
};
struct Instruction {
    Encoding encoding;
    unsigned opcode;
    unsigned length;
    uint32_t offset = 0;
    enum Flow : uint8_t { next, stop, jump, branch } flow = next;
    uint32_t target = 0;
    std::string_view name() const;
    uint32_t end() const {
        return offset + 4 * length;
    }
};
// Only instructions reachable from the entry point, in increasing byte order.
// Instructions refer to the caller's code by offset rather than retaining it.
std::vector<Instruction> decode(Bytes code);
} // namespace martini::shader
