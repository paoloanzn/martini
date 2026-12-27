#pragma once
#include "cpu_translation/translated_unit.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace martini::xbox {
using Bytes = std::span<const uint8_t>;
struct Section {
    uint32_t rva, virtualSize, fileOffset, fileSize, flags;
    std::string name{};
    uint32_t extent() const {
        return virtualSize ? virtualSize : fileSize;
    }
    uint32_t backed() const {
        return std::min(fileSize, extent());
    }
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
    uint16_t ordinal = 0, hint = 0;
};
struct Export {
    std::string name;
    uint32_t rva, ordinal;
    std::string forward;
};
struct CodeView {
    std::array<uint8_t, 16> guid;
    uint32_t age;
    std::string pdbPath;
    std::string symbolKey() const;
};
struct Image {
    ImageIdentity identity() const;
    Bytes fileBytes() const {
        return file_;
    }
    std::span<uint8_t> patchSite(uint32_t rva, size_t length) {
        auto site = bytes(rva, length);
        if (site.empty()) {
            throw std::runtime_error("invalid translation patch range");
        }
        return std::span(file_).subspan(site.data() - file_.data(), length);
    }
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
    uint16_t machine = 0, characteristics = 0, subsystem = 0, dllCharacteristics = 0;
    uint32_t timestamp = 0;
    uint64_t stackReserve = 0, stackCommit = 0, callbacksVA = 0;
    std::optional<CodeView> codeView;
    // The guest binder patches both tables in order. Keep the split for inspection.
    size_t delayImportCount = 0;
    bool isDll() const {
        return characteristics & 0x2000;
    }
    bool hasRelocations() const {
        return directories[5].rva && directories[5].length && !(characteristics & 1);
    }
    std::string_view subsystemName() const;
    std::optional<uint32_t> fileOffset(uint32_t rva) const;
    static Image open(const std::filesystem::path& path);
    static Image parse(std::vector<uint8_t> file);
    const Section* section(uint32_t rva) const;
    Bytes bytes(uint32_t rva, size_t length) const;
    bool executable(uint32_t rva) const;
    void map(std::span<uint8_t> memory, uint64_t loadAddress) const;

  private:
    std::vector<uint8_t> file_;
    std::vector<uint32_t> highLow_;
    Bytes sectionTail(uint32_t rva) const;
    std::string text(uint32_t rva) const;
    void parseCodeView();
    void parseHeaders();
    void parseSections(size_t offset, size_t count);
    void parseImports(bool delayed);
    void parseThunks(const std::string& module, uint32_t names, uint32_t iat);
    void parseExports();
    void parseTLS();
    void parseUnwind();
    void parseRelocations();
};
} // namespace martini::xbox
