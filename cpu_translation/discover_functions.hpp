#pragma once
#include "xbox_host/pe_image.hpp"

#include <Zydis/Zydis.h>
#include <map>
#include <set>

namespace martini::cpu {
struct Instruction {
    ZydisDecodedInstruction op;
    ZydisDecodedOperand args[ZYDIS_MAX_OPERAND_COUNT];
    bool decode(xbox::Bytes data);
    uint32_t target(uint32_t pc) const;
    bool terminal() const;
};
using InnerEntries = std::map<uint32_t, std::set<uint32_t>>;
InnerEntries innerEntries(const xbox::Image& image, std::span<const xbox::Function> functions);
std::vector<xbox::Function> discover(const xbox::Image& image);
} // namespace martini::cpu
