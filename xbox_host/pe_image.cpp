#include "xbox_host/pe_image.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace martini::xbox {
namespace {
static_assert(std::endian::native == std::endian::little);
void validate(bool ok, const char* why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}
template <class T = uint32_t> T get(Bytes data, size_t at = 0) {
    validate(at <= data.size() && sizeof(T) <= data.size() - at, "truncated PE field");
    T value;
    std::memcpy(&value, data.data() + at, sizeof value);
    return value;
}
uint32_t address(uint64_t rva) {
    validate(rva <= UINT32_MAX, "PE RVA overflow");
    return static_cast<uint32_t>(rva);
}
} // namespace
Image Image::open(const std::filesystem::path& path) {
    auto size = std::filesystem::file_size(path);
    validate(size <= UINT32_MAX, "PE image too large");
    std::vector<uint8_t> data(size);
    std::ifstream input(path, std::ios::binary);
    validate(bool(input.read(reinterpret_cast<char*>(data.data()), size)), "cannot read PE image");
    return parse(std::move(data));
}
Image Image::parse(std::vector<uint8_t> file) {
    Image image;
    image.file_ = std::move(file);
    image.parseHeaders();
    image.parseImports();
    image.parseExports();
    image.parseTLS();
    image.parseUnwind();
    image.parseRelocations();
    return image;
}
ImageIdentity Image::identity() const {
    const size_t pe = get(file_, 0x3c);
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < headers; i++) {
        // The loader may rewrite ImageBase when applying relocations.
        if (i < pe + 48 || i >= pe + 56) {
            hash = (hash ^ file_[i]) * 0x100000001b3ULL;
        }
    }
    return {get(file_, pe + 8), size, hash};
}
void Image::parseHeaders() {
    const Bytes data = file_;
    validate(get<uint16_t>(data) == 0x5a4d, "not a DOS image");
    const size_t pe = get(data, 0x3c);
    validate(get(data, pe) == 0x4550 && get<uint16_t>(data, pe + 4) == 0x8664, "expected AMD64 PE");
    const size_t optional = pe + 24;
    const size_t length = get<uint16_t>(data, pe + 20);
    validate(length >= 112 && optional + length <= data.size() &&
                 get<uint16_t>(data, optional) == 0x20b,
             "expected PE32+ optional header");
    entry = get(data, optional + 16);
    base = get<uint64_t>(data, optional + 24);
    size = get(data, optional + 56);
    headers = get(data, optional + 60);
    validate(headers <= size && headers <= data.size() && entry < size, "invalid image bounds");
    const auto count = std::min<size_t>(directories.size(), get(data, optional + 108));
    validate(112 + count * 8 <= length, "truncated directory table");
    for (size_t i = 0; i < count; ++i) {
        directories[i] = {get(data, optional + 112 + 8 * i), get(data, optional + 116 + 8 * i)};
    }
    parseSections(optional + length, get<uint16_t>(data, pe + 6));
}
void Image::parseSections(size_t offset, size_t count) {
    validate(offset + 40 * count <= headers, "section headers out of bounds");
    for (size_t i = 0; i < count; ++i) {
        const auto p = offset + i * 40;
        Section section{get(file_, p + 12), get(file_, p + 8), get(file_, p + 20),
                        get(file_, p + 16), get(file_, p + 36)};
        validate(uint64_t(section.fileOffset) + section.fileSize <= file_.size(),
                 "section extends past file");
        validate(uint64_t(section.rva) + std::max(section.virtualSize, section.fileSize) <= size,
                 "section extends past image");
        sections.push_back(section);
    }
    std::ranges::sort(sections, {}, &Section::rva);
    size_t previous = headers;
    for (const auto& section : sections) {
        validate(section.rva >= previous, "overlapping PE sections");
        previous = section.rva + std::max(section.virtualSize, section.fileSize);
    }
}
const Section* Image::section(uint32_t rva) const {
    const auto next = std::ranges::upper_bound(sections, rva, {}, &Section::rva);
    if (next == sections.begin()) {
        return nullptr;
    }
    const auto& item = *std::prev(next);
    return rva - item.rva < std::max(item.virtualSize, item.fileSize) ? &item : nullptr;
}
Bytes Image::bytes(uint32_t rva, size_t length) const {
    if (rva < headers && length <= headers - rva) {
        return Bytes(file_).subspan(rva, length);
    }
    auto* s = section(rva);
    if (!s || rva - s->rva > s->fileSize || length > s->fileSize - (rva - s->rva)) {
        return {};
    }
    return Bytes(file_).subspan(s->fileOffset + size_t(rva - s->rva), length);
}
bool Image::executable(uint32_t rva) const {
    auto* s = section(rva);
    return s && s->executable() && rva - s->rva < s->fileSize;
}
std::string Image::text(uint32_t rva) const {
    const auto* s = section(rva);
    validate(s && rva - s->rva < s->fileSize, "unmapped PE name");
    auto chars = bytes(rva, std::min<uint32_t>(4096, s->fileSize - (rva - s->rva)));
    auto end = std::ranges::find(chars, 0);
    validate(end != chars.end(), "unterminated PE name");
    return {chars.begin(), end};
}
void Image::parseThunks(const std::string& module, uint32_t names, uint32_t iat) {
    for (size_t i = 0; i < 65536; ++i) {
        const auto name = get<uint64_t>(bytes(address(names + 8 * i), 8));
        if (name == 0) {
            return;
        }
        const auto slot = address(iat + 8 * i);
        validate(uint64_t(slot) + 8 <= size, "invalid IAT slot");
        if (name >> 63) {
            imports.push_back({module, {}, slot, static_cast<uint16_t>(name)});
        } else {
            imports.push_back({module, text(address(name + 2)), slot});
        }
    }
    throw std::runtime_error("unterminated import table");
}
void Image::parseImports() {
    const auto [rva, length] = directories[1];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, length);
    validate(!table.empty(), "invalid import directory");
    for (size_t offset = 0; offset + 20 <= length; offset += 20) {
        auto names = get(table, offset), name = get(table, offset + 12),
             iat = get(table, offset + 16);
        if (!name && !iat) {
            return;
        }
        parseThunks(text(name), names ? names : iat, iat);
    }
}
void Image::parseExports() {
    const auto [rva, length] = directories[0];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, 40);
    const auto first = get(table, 16), count = get(table, 20), named = get(table, 24);
    validate(count <= (1 << 20) && named <= (1 << 20), "invalid export counts");
    auto targets = bytes(get(table, 28), count * 4), names = bytes(get(table, 32), named * 4),
         ordinals = bytes(get(table, 36), named * 2);
    std::vector<std::string> symbols(count);
    for (size_t i = 0; i < named; ++i) {
        symbols.at(get<uint16_t>(ordinals, i * 2)) = text(get(names, i * 4));
    }
    for (size_t i = 0; i < count; ++i) {
        auto target = get(targets, i * 4);
        if (!target) {
            continue;
        }
        const bool forwarded = target >= rva && target - rva < length;
        exports.push_back(
            {std::move(symbols[i]), target, address(first + i), forwarded ? text(target) : ""});
    }
}
void Image::parseTLS() {
    auto [rva, length] = directories[9];
    if (!rva || !length) {
        return;
    }
    validate(length >= 40, "truncated TLS directory");
    const auto directory = bytes(rva, 40);
    const auto first = get<uint64_t>(directory), last = get<uint64_t>(directory, 8);
    const auto index = get<uint64_t>(directory, 16);
    if (first != last) {
        validate(last > first && first >= base && last - base <= size,
                 "TLS template outside image");
        tls.data = address(first - base);
        tls.length = address(last - first);
    }
    if (index) {
        validate(index >= base && size >= 4 && index - base <= size - 4, "TLS index outside image");
        tls.index = address(index - base);
    }
    tls.zeros = get(directory, 32);
    validate(uint64_t(tls.length) + tls.zeros <= UINT32_MAX, "TLS block too large");
    auto scale = (get(directory, 36) >> 20) & 15;
    if (scale) {
        tls.alignment = 1U << (scale - 1);
    }
    auto table = get<uint64_t>(directory, 24);
    if (!table) {
        return;
    }
    const auto start = address(table - base);
    for (size_t i = 0; i < 4096; ++i) {
        auto va = get<uint64_t>(bytes(address(start + i * 8), 8));
        if (!va) {
            return;
        }
        callbacks.push_back(address(va - base));
    }
    throw std::runtime_error("unterminated TLS callbacks");
}
void Image::parseUnwind() {
    auto [rva, length] = directories[3];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, length);
    validate(!table.empty(), "invalid exception table");
    for (size_t i = 0; i + 12 <= length; i += 12) {
        Function function{get(table, i), get(table, i + 4), get(table, i + 8)};
        if (!function.begin && !function.end) {
            continue;
        }
        validate(function.begin < function.end && function.end <= size, "invalid function extent");
        const auto start = function.unwind & ~1u;
        const auto info = bytes(start, 4);
        if (!info.empty() && (info[0] & 32)) {
            auto parent = address(uint64_t(start) + 4 + 2 * ((info[2] + 1) & ~1));
            function.parent = get(bytes(parent, 4));
        }
        functions.push_back(function);
    }
    std::ranges::sort(functions, {}, &Function::begin);
}
void Image::parseRelocations() {
    auto [rva, length] = directories[5];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, length);
    for (size_t offset = 0; offset + 8 <= length;) {
        const auto page = get(table, offset), block = get(table, offset + 4);
        if (!page && !block) {
            break;
        }
        validate(block >= 8 && block <= length - offset && !(block & 1),
                 "invalid relocation block");
        for (size_t i = 8; i < block; i += 2) {
            auto item = get<uint16_t>(table, offset + i);
            if (item >> 12 == 10) {
                relocations.push_back(address(uint64_t(page) + (item & 4095)));
            }
        }
        offset += block;
    }
}
void Image::map(std::span<uint8_t> memory, uint64_t loadAddress) const {
    validate(memory.size() >= size, "mapping too small");
    std::fill_n(memory.begin(), size, 0);
    std::copy_n(file_.begin(), headers, memory.begin());
    for (const auto& s : sections) {
        std::copy_n(file_.begin() + s.fileOffset, s.fileSize, memory.begin() + s.rva);
    }
    for (const auto rva : relocations) {
        auto value = get<uint64_t>(memory.first(size), rva) + loadAddress - base;
        std::memcpy(memory.data() + rva, &value, 8);
    }
}
} // namespace martini::xbox
