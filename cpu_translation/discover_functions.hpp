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
InnerEntries innerEntries(const xbox::Image& image, std::span<const xbox::Function> functions,
                          std::span<const uint32_t> extra = {});
// On a failed lift, retain indirect switch destinations and unwinder continuations
// before deciding whether unsupported bytes can be discarded as unreachable.
struct RecoveryTargets {
    std::vector<uint32_t> continuations;
    std::map<uint32_t, std::vector<uint32_t>> cases;
};
RecoveryTargets recoveryTargets(const xbox::Image& image, const xbox::Function& owner,
                                std::span<const xbox::Function> parts);
struct EscapingTargets {
    std::set<uint32_t> uncovered, interior;
};
EscapingTargets escapingTargets(const xbox::Image& image,
                                std::span<const xbox::Function> functions);
// Initial .pdata and leaf discovery, before closing over reachable blocks and padding.
std::vector<xbox::Function> discoverSeeds(const xbox::Image& image,
                                          std::span<const uint32_t> extra = {});
std::vector<xbox::Function> discover(const xbox::Image& image,
                                     std::span<const uint32_t> extra = {});
} // namespace martini::cpu
