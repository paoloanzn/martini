#pragma once
#include "cpu_translation/discover_functions.hpp"

#include <iosfwd>
#include <map>

namespace martini::cpu {
struct Translation {
    std::string source;
    std::string failure;
    size_t instructions = 0, descriptorStores = 0;
};
struct Fragment {
    xbox::Bytes bytes;
    uint32_t start;
    bool contains(uint32_t rva) const {
        return rva >= start && rva - start < bytes.size();
    }
};
Translation lift(std::span<const Fragment> parts);
Translation lift(xbox::Bytes bytes, uint32_t start);
// Exhaustive audit of one function, including its cold fragments. Unlike a
// normal lift this collects all bad instructions, even in unreachable code.
struct LiftDiagnostics {
    std::set<uint32_t> reachable;
    std::map<uint32_t, std::string> unsupported;
    std::vector<uint32_t> fallOffs;
};
LiftDiagnostics inspectLift(std::span<const Fragment> parts, const RecoveryTargets& targets,
                            std::span<const xbox::Function> functions = {});
struct Coverage {
    size_t total = 0, lifted = 0, instructions = 0, additional = 0;
    std::map<std::string, size_t> failures;
    std::map<uint32_t, std::string> findings;
    size_t descriptorStores = 0;
};
struct LiftOptions {
    std::span<const uint32_t> seeds{};
    bool validate = false, checkOnly = false, innerOnly = false;
};
Coverage translate(const xbox::Image& image, std::span<const xbox::Function> functions,
                   std::ostream* output, LiftOptions options = {});
} // namespace martini::cpu
