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
    struct Table {
        uint32_t begin, end;
        bool bounded;
    };
    std::vector<Table> data{};
    std::set<uint32_t> boundedJumps{};
    bool overlapsTable(uint32_t pc, uint32_t next, bool bounded) const {
        return std::ranges::any_of(data, [&](auto range) {
            return (!bounded || range.bounded) && pc < range.end && next > range.begin;
        });
    }
    void appendBounded(std::vector<uint32_t>& wanted) const {
        for (auto pc : boundedJumps) {
            const auto& labels = cases.at(pc);
            wanted.insert(wanted.end(), labels.begin(), labels.end());
        }
    }
};
std::vector<uint32_t> landingPads(const xbox::Image& image, const xbox::Function& owner);
RecoveryTargets recoveryTargets(const xbox::Image& image, const xbox::Function& owner,
                                std::span<const xbox::Function> parts);
// Linear sweep includes local addresses; escapingTargets classifies the ones
// outside their source extent. Both must see code after indirect branches.
std::vector<uint32_t> sweep(const xbox::Image& image, uint32_t begin, uint32_t end);
bool plausibleStart(const xbox::Image& image, uint32_t target);
std::vector<uint32_t> paddingStarts(const xbox::Image& image,
                                    std::span<const xbox::Function> extents);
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
