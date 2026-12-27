#include "shader_translation/gfx10.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>

namespace martini::shader {
namespace {
using enum Encoding;
uint32_t word(Bytes bytes, size_t at) {
    if (at > bytes.size() || bytes.size() - at < 4) {
        throw Error("instruction runs past the end of the code");
    }
    uint32_t result;
    std::memcpy(&result, bytes.data() + at, 4);
    return result;
}
Instruction vectorALU(uint32_t w) {
    unsigned src = w & 511;
    unsigned length = 1 + (src == 255 || src == 249 || src == 250 || src == 233 || src == 234);
    auto op = w >> 25;
    if (op == 63) {
        return {vop1, (w >> 9) & 255, length};
    }
    if (op == 62) {
        return {vopc, (w >> 17) & 255, length};
    }
    switch (op) {
    case 32:
    case 33:
    case 44:
    case 45:
    case 55:
    case 56:
        length = 2;
        break;
    default:
        break;
    }
    return {vop2, op, length};
}
Instruction scalarALU(uint32_t w) {
    unsigned first = 1 + ((w & 255) == 255);
    unsigned both = (w & 0xff00) == 0xff00 ? 2 : first;
    switch (w >> 23) {
    case 0x17d:
        return {sop1, (w >> 8) & 255, first};
    case 0x17e:
        return {sopc, (w >> 16) & 127, both};
    case 0x17f:
        return {sopp, (w >> 16) & 127, 1};
    default:
        break;
    }
    if ((w >> 28) == 11) {
        unsigned op = (w >> 23) & 31;
        return {sopk, op, op == 21 ? 2u : 1u};
    }
    return {sop2, (w >> 23) & 127, both};
}
Instruction memory(uint32_t w, uint32_t second) {
    unsigned op = (w >> 18) & 127;
    switch (w >> 26) {
    case 0x36:
        return {ds, (w >> 18) & 255, 2};
    case 0x37: {
        constexpr std::array segments = {flat, scratch, global};
        auto segment = (w >> 14) & 3;
        if (segment == 3) {
            throw Error("reserved FLAT segment");
        }
        return {segments[segment], op, 2};
    }
    case 0x38:
        return {mubuf, (w >> 18) & 255, 2};
    case 0x3a:
        return {mtbuf, ((w >> 16) & 7) | ((second >> 18) & 8), 2};
    case 0x3c:
        return {mimg, op | ((w & 1) << 7), 2 + ((w >> 1) & 3)};
    case 0x3d:
        return {smem, (w >> 18) & 255, 2};
    case 0x3e:
        return {exp, 0, 2};
    default:
        throw Error("unknown encoding");
    }
}
Instruction unpack(Bytes code, uint32_t offset) {
    auto w = word(code, offset);
    if (!(w >> 31)) {
        return vectorALU(w);
    }
    if ((w >> 30) == 2) {
        return scalarALU(w);
    }
    unsigned prefix = w >> 26;
    if (prefix == 0x32) {
        return {vintrp, (w >> 16) & 3, 1};
    }
    auto second = word(code, offset + 4);
    if (prefix != 0x33 && prefix != 0x35) {
        return memory(w, second);
    }
    auto literal = [](uint32_t v) { return (v & 511) == 255; };
    unsigned count = 2 + (literal(second) || literal(second >> 9) || literal(second >> 18));
    if (prefix == 0x33) {
        return {vop3p, (w >> 16) & 127, count};
    }
    return {vop3, (w >> 16) & 1023, count};
}
Instruction::Flow flow(Encoding kind, unsigned op) {
    if (kind == sop1 && op == 32) {
        return Instruction::stop;
    }
    if (kind == sopk && op == 22) {
        return Instruction::branch;
    }
    if (kind != sopp) {
        return Instruction::next;
    }
    switch (op) {
    case 1:
    case 27:
    case 30:
    case 31:
        return Instruction::stop;
    case 2:
        return Instruction::jump;
    case 4:
    case 5:
    case 6:
    case 7:
    case 8:
    case 9:
    case 23:
    case 24:
    case 25:
    case 26:
        return Instruction::branch;
    default:
        return Instruction::next;
    }
}
using Ordered = std::map<uint32_t, Instruction>;
struct Decoder {
    Bytes code;
    Ordered instructions;
    std::map<uint32_t, uint32_t> farBranches;
    std::set<uint32_t> refused;
    uint32_t target(int64_t at) const {
        if (at < 0 || uint64_t(at) >= code.size() || (at & 3)) {
            throw Error("branch target outside the code");
        }
        return at;
    }
    bool matches(const Instruction& ins, unsigned dest, unsigned input) const {
        auto value = word(code, ins.offset);
        return ((value >> 16) & 127) == dest && (value & 255) == input;
    }
    bool operands(const Instruction& base, const Instruction& low, const Instruction& high,
                  uint32_t reg) const {
        if (base.encoding != sop1 || base.opcode != 31 ||
            ((word(code, base.offset) >> 16) & 127) != reg) {
            return false;
        }
        if (low.encoding != sop2 || high.encoding != sop2 || low.length != 2 ||
            ((word(code, low.offset) >> 8) & 255) != 255) {
            return false;
        }
        return matches(low, reg, reg) && matches(high, reg + 1, reg + 1);
    }
    bool extension(const Instruction& high, int64_t displacement) const {
        auto src = (word(code, high.offset) >> 8) & 255;
        if (src == (displacement < 0 ? 193 : 128)) {
            return true;
        }
        return src == 255 && high.length > 1 &&
               word(code, high.offset + 4) == (displacement < 0 ? UINT32_MAX : 0);
    }
    void fold(Instruction& ins) {
        uint32_t reg = word(code, ins.offset) & 255;
        if (reg > 104 || (reg & 1) || refused.contains(ins.offset)) {
            return;
        }
        auto cursor = instructions.lower_bound(ins.offset);
        uint32_t at = ins.offset;
        std::array<Instruction, 3> previous{};
        for (auto& step : previous) {
            if (cursor == instructions.begin()) {
                return;
            }
            step = (--cursor)->second;
            if (step.end() != at) {
                return;
            }
            at = step.offset;
        }
        auto& [high, low, base] = previous;
        if (!operands(base, low, high, reg)) {
            return;
        }
        int64_t delta = int32_t(word(code, low.offset + 4));
        if (!extension(high, delta) || low.opcode > 1 || high.opcode != low.opcode + 4) {
            return;
        }
        ins.target = target(low.offset + (low.opcode ? -delta : delta));
        ins.flow = Instruction::jump;
        farBranches.emplace(ins.offset, low.offset);
    }
    Instruction read(uint32_t pc) {
        auto ins = unpack(code, pc);
        ins.offset = pc;
        if (ins.end() > code.size()) {
            throw Error("instruction runs past the end of the code");
        }
        ins.flow = flow(ins.encoding, ins.opcode);
        if (ins.flow == Instruction::jump || ins.flow == Instruction::branch) {
            ins.target = target(int64_t(ins.end()) + 4 * int16_t(word(code, pc)));
        } else if (ins.flow == Instruction::stop && ins.encoding == sop1) {
            fold(ins);
        }
        return ins;
    }
    void walk() {
        std::vector<uint32_t> pending{0};
        while (!pending.empty()) {
            auto pc = pending.back();
            pending.pop_back();
            while (!instructions.contains(pc)) {
                auto inst = read(pc);
                instructions.emplace(pc, inst);
                if (inst.flow == Instruction::stop) {
                    break;
                }
                if (inst.flow == Instruction::branch) {
                    pending.push_back(inst.target);
                }
                pc = inst.flow == Instruction::jump ? inst.target : inst.end();
            }
        }
    }
    bool entered() {
        if (farBranches.empty()) {
            return false;
        }
        for (const auto& [pc, ins] : instructions) {
            if (ins.flow != Instruction::branch && ins.flow != Instruction::jump) {
                continue;
            }
            auto at = farBranches.lower_bound(ins.target);
            if (at != farBranches.end() && at->first != pc && ins.target >= at->second) {
                refused.insert(at->first);
            }
        }
        return !refused.empty();
    }
};
} // namespace
std::vector<Instruction> decode(Bytes code) {
    if (code.size() % 4 || code.size() > UINT32_MAX - 32) {
        throw Error("invalid shader code size");
    }
    Decoder decoder{code, {}, {}, {}};
    decoder.walk();
    if (decoder.entered()) {
        decoder.instructions.clear();
        decoder.farBranches.clear();
        decoder.walk();
    }
    std::vector<Instruction> ordered;
    ordered.reserve(decoder.instructions.size());
    for (auto& [pc, ins] : decoder.instructions) {
        if (!ordered.empty() && ordered.back().end() > pc) {
            throw Error("a branch lands inside an instruction");
        }
        ordered.push_back(ins);
    }
    return ordered;
}
} // namespace martini::shader
