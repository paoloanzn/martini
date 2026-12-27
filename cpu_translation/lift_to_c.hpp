#pragma once
#include "cpu_translation/discover_functions.hpp"

#include <iosfwd>
#include <map>

namespace martini::cpu {
struct Translation {
    std::string source;
    std::string failure;
    size_t instructions = 0;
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
struct Coverage {
    size_t total = 0, lifted = 0, instructions = 0, additional = 0;
    std::map<std::string, size_t> failures;
};
Coverage translate(const xbox::Image& image, std::span<const xbox::Function> functions,
                   std::ostream* output, bool innerOnly = false);
} // namespace martini::cpu
