#pragma once
#include "shader_translation/gfx10.hpp"

#include <variant>

namespace martini::shader {
struct Operand {
    enum Kind : uint8_t { none, scalar, vector, constant, literal, attribute } kind = none;
    uint8_t words = 0;
    // Attributes pack index, channel, and half in bits 0:5, 6:7, and 8.
    uint32_t value = 0;
    explicit operator bool() const {
        return kind != none;
    }
    bool operator==(const Operand&) const = default;
};
struct Cache {
    bool glc = false, slc = false, dlc = false;
};
struct ScalarAlu {
    Operand dst;
    std::array<Operand, 2> src{};
    uint16_t immediate = 0;
};
struct ScalarLoad {
    Operand data, base, soffset;
    int32_t offset;
    Cache cache;
};
struct VectorAlu {
    Operand dst, carry;
    std::array<Operand, 3> src{};
    uint8_t neg = 0, absolute = 0, negHigh = 0, select = 0, selectHigh = 0, modifier = 0;
    bool clamp = false;
    enum Mode : uint8_t { plain, sdwa, row, lanes } mode = plain;
    uint8_t dstSelect = 0, unused = 0, srcSelect0 = 0, srcSelect1 = 0, signExtend = 0;
    uint32_t control = 0;
    uint8_t rowMask = 0, bankMask = 0;
    bool bound = false, fi = false;
};
struct Interpolate {
    Operand dst, src, attr;
};
struct DataShare {
    Operand dst, addr;
    std::array<Operand, 2> data{};
    uint8_t offset0 = 0, offset1 = 0;
    bool gds = false;
};
struct BufferAccess {
    Operand data, addr, resource, soffset;
    uint16_t offset;
    bool offen, idxen;
    int format;
    bool lds, tfe;
    Cache cache;
};
struct ImageAccess {
    Operand data, resource, sampler;
    std::array<Operand, 13> addr{};
    uint8_t dmask, dim;
    bool unorm, r128, a16, d16, tfe, lwe;
    Cache cache;
};
struct FlatAccess {
    Operand dst, addr, data, saddr;
    int32_t offset;
    bool lds;
    Cache cache;
};
struct Export {
    std::array<Operand, 4> src{};
    uint8_t target;
    bool compressed, done, vm;
};
using Fields = std::variant<ScalarAlu, ScalarLoad, VectorAlu, Interpolate, DataShare, BufferAccess,
                            ImageAccess, FlatAccess, Export>;
Fields operands(const Instruction& ins, Bytes code, bool wave64);
} // namespace martini::shader
