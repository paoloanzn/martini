#pragma once
#include "cpu_translation/translated_unit.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace martini::xbox {
using Bytes = std::span<const uint8_t>;
struct Section {
    uint32_t rva, virtualSize, fileOffset, fileSize, flags;
    bool executable() const {
        return (flags & 0x20000000) != 0;
    }
};
struct Directory {
    uint32_t rva = 0, length = 0;
};
struct Function {
    uint32_t begin, end, unwind = 0, parent = 0;
};
struct Import {
    std::string module, name;
    uint32_t slot;
    uint16_t ordinal = 0;
};
struct Export {
    std::string name;
    uint32_t rva, ordinal;
    std::string forward;
};
struct Image {
    ImageIdentity identity() const;
    uint64_t base = 0;
    uint32_t entry = 0, size = 0, headers = 0;
    std::vector<Section> sections;
    std::array<Directory, 16> directories{};
    std::vector<Import> imports;
    std::vector<Export> exports;
    struct TLS {
        uint32_t data = 0, length = 0, zeros = 0, index = 0, alignment = 16;
    } tls;
    std::vector<uint32_t> callbacks;
    std::vector<uint32_t> relocations;
    std::vector<Function> functions;
    static Image open(const std::filesystem::path& path);
    static Image parse(std::vector<uint8_t> file);
    const Section* section(uint32_t rva) const;
    Bytes bytes(uint32_t rva, size_t length) const;
    bool executable(uint32_t rva) const;
    void map(std::span<uint8_t> memory, uint64_t loadAddress) const;

  private:
    std::vector<uint8_t> file_;
    std::string text(uint32_t rva) const;
    void parseHeaders();
    void parseSections(size_t offset, size_t count);
    void parseImports();
    void parseThunks(const std::string& module, uint32_t names, uint32_t iat);
    void parseExports();
    void parseTLS();
    void parseUnwind();
    void parseRelocations();
};
} // namespace martini::xbox
