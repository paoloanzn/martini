#include "xbox_host/pe_image.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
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
    image.parseImports(false);
    image.parseImports(true);
    image.parseCodeView();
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
    return {timestamp, size, hash};
}
std::string_view Image::subsystemName() const {
    switch (subsystem) {
    case 2:
        return "windows-gui";
    case 3:
        return "windows-cui";
    case 14:
        return "xbox";
    case 17:
        return "xbox-code-catalog";
    default:
        return "other";
    }
}
std::string CodeView::symbolKey() const {
    // The first three fields are little-endian integers, the last eight bytes are in wire order.
    auto key = std::format("{:08X}{:04X}{:04X}", get(guid), get<uint16_t>(guid, 4),
                           get<uint16_t>(guid, 6));
    for (auto byte : Bytes(guid).subspan(8)) {
        key += std::format("{:02X}", byte);
    }
    return key + std::format("{:X}", age);
}
void Image::parseCodeView() {
    const auto [rva, length] = directories[6];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, length);
    validate(!table.empty(), "invalid debug directory");
    for (size_t at = 0; at + 28 <= length; at += 28) {
        if (get(table, at + 12) != 2) {
            continue;
        }
        auto count = get(table, at + 16);
        auto offset = get(table, at + 24);
        validate(uint64_t(offset) + count <= file_.size(), "invalid CodeView file offset");
        auto record = Bytes(file_).subspan(offset, count);
        if (get(record) != 0x53445352) { // RSDS
            continue;
        }
        auto guid = get<std::array<uint8_t, 16>>(record, 4);
        auto age = get(record, 20);
        auto path = record.subspan(24);
        auto end = std::ranges::find(path, 0);
        validate(end != path.end(), "unterminated CodeView path");
        codeView = CodeView{guid, age, {path.begin(), end}};
        return;
    }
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
    machine = get<uint16_t>(data, pe + 4);
    timestamp = get(data, pe + 8);
    characteristics = get<uint16_t>(data, pe + 22);
    subsystem = get<uint16_t>(data, optional + 68);
    dllCharacteristics = get<uint16_t>(data, optional + 70);
    stackReserve = get<uint64_t>(data, optional + 72);
    stackCommit = get<uint64_t>(data, optional + 80);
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
        auto name = Bytes(file_).subspan(p, 8);
        section.name.assign(name.begin(), std::ranges::find(name, 0));
        validate(!section.fileSize ||
                     uint64_t(section.fileOffset) + section.fileSize <= file_.size(),
                 "section extends past file");
        validate(uint64_t(section.rva) + section.extent() <= size, "section extends past image");
        sections.push_back(section);
    }
    std::ranges::sort(sections, {}, &Section::rva);
    size_t previous = headers;
    for (const auto& section : sections) {
        validate(section.rva >= previous, "overlapping PE sections");
        previous = section.rva + section.extent();
    }
}
const Section* Image::section(uint32_t rva) const {
    const auto next = std::ranges::upper_bound(sections, rva, {}, &Section::rva);
    if (next == sections.begin()) {
        return nullptr;
    }
    const auto& item = *std::prev(next);
    return rva - item.rva < item.extent() ? &item : nullptr;
}
std::optional<uint32_t> Image::fileOffset(uint32_t rva) const {
    const auto* s = section(rva);
    if (!s || rva - s->rva >= s->backed()) {
        return {};
    }
    auto delta = rva - s->rva;
    if (delta > UINT32_MAX - s->fileOffset) {
        return {};
    }
    return s->fileOffset + delta;
}
Bytes Image::sectionTail(uint32_t rva) const {
    const auto* s = section(rva);
    if (!s || rva - s->rva >= s->backed()) {
        return {};
    }
    auto delta = rva - s->rva;
    return Bytes(file_).subspan(size_t(s->fileOffset) + delta, s->backed() - delta);
}
Bytes Image::bytes(uint32_t rva, size_t length) const {
    if (rva < headers && length <= headers - rva) {
        return Bytes(file_).subspan(rva, length);
    }
    const auto tail = sectionTail(rva);
    return length <= tail.size() ? tail.first(length) : Bytes{};
}
bool Image::executable(uint32_t rva) const {
    auto* s = section(rva);
    return s && s->executable() && rva - s->rva < s->backed();
}
std::string Image::text(uint32_t rva) const {
    auto chars = sectionTail(rva);
    auto end = std::ranges::find(chars, 0);
    validate(end != chars.end(), "unterminated PE name");
    return {chars.begin(), end};
}
void Image::parseThunks(const std::string& module, uint32_t names, uint32_t iat) {
    auto table = sectionTail(names);
    validate(iat != 0, "missing IAT");
    for (size_t i = 0; i < table.size() / 8; ++i) {
        const auto name = get<uint64_t>(table, i * 8);
        if (name == 0) {
            return;
        }
        const auto slot = address(iat + 8 * i);
        validate(uint64_t(slot) + 8 <= size, "invalid IAT slot");
        if (name >> 63) {
            imports.push_back({module, {}, slot, static_cast<uint16_t>(name)});
        } else {
            auto record = sectionTail(address(name));
            validate(record.size() > 2, "invalid import hint/name");
            imports.push_back({module, text(address(name + 2)), slot, 0, get<uint16_t>(record)});
        }
    }
    throw std::runtime_error("unterminated import table");
}
void Image::parseImports(bool delayed) {
    const auto [rva, length] = directories[delayed ? 13 : 1];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, length);
    struct Descriptor {
        size_t stride, name, lookup, iat;
    };
    const auto layout = delayed ? Descriptor{32, 4, 16, 12} : Descriptor{20, 12, 0, 16};
    const auto stride = layout.stride;
    const auto before = imports.size();
    validate(table.size() >= stride, "invalid import directory");
    for (size_t at = 0; at + stride <= length; at += stride) {
        const auto descriptor = table.subspan(at, stride);
        if (std::ranges::all_of(descriptor, [](uint8_t b) { return !b; })) {
            break;
        }
        const auto name = get(descriptor, layout.name);
        const auto names = get(descriptor, layout.lookup);
        const auto iat = get(descriptor, layout.iat);
        parseThunks(text(name), !delayed && !names ? iat : names, iat);
    }
    if (delayed) {
        delayImportCount = imports.size() - before;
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
    std::vector<bool> hasName(count);
    auto emit = [&](uint32_t slot, std::string name) {
        const auto target = get(targets, size_t(slot) * 4);
        if (target) {
            const bool forwarded = target >= rva && target - rva < length;
            exports.push_back({std::move(name), target, address(uint64_t(first) + slot),
                               forwarded ? text(target) : ""});
        }
    };
    // Two export names may share an address-table slot and its ordinal.
    for (size_t i = 0; i < named; ++i) {
        auto slot = get<uint16_t>(ordinals, i * 2);
        validate(slot < count, "invalid export ordinal");
        hasName[slot] = true;
        emit(slot, text(get(names, i * 4)));
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!hasName[i]) {
            emit(i, {});
        }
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
    callbacksVA = get<uint64_t>(directory, 24);
    if (!callbacksVA) {
        return;
    }
    validate(callbacksVA >= base, "invalid TLS table");
    const auto table = sectionTail(address(callbacksVA - base));
    for (size_t i = 0; i < table.size() / 8; ++i) {
        auto va = get<uint64_t>(table, i * 8);
        if (!va) {
            return;
        }
        validate(va >= base && va - base < size, "invalid TLS callback");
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
    functions.reserve(length / 12);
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
    // Linked .pdata is normally ordered for the Windows lookup binary search.
    if (!std::ranges::is_sorted(functions, {}, &Function::begin)) {
        std::ranges::sort(functions, {}, &Function::begin);
    }
}
static void relocation(uint32_t page, uint16_t item, uint32_t size, std::vector<uint32_t>& dir64,
                       std::vector<uint32_t>& highLow) {
    const auto type = item >> 12;
    if (!type) {
        return;
    }
    validate(type == 3 || type == 10, "unsupported relocation type");
    auto target = uint64_t(page) + (item & 4095);
    validate(target + (type == 3 ? 4 : 8) <= size, "relocation outside image");
    (type == 3 ? highLow : dir64).push_back(address(target));
}
void Image::parseRelocations() {
    auto [rva, length] = directories[5];
    if (!rva || !length) {
        return;
    }
    auto table = bytes(rva, length);
    validate(!table.empty(), "invalid relocation directory");
    for (size_t offset = 0; offset + 8 <= length;) {
        const auto page = get(table, offset), block = get(table, offset + 4);
        if (!page && !block) {
            break;
        }
        validate(block >= 8 && block <= length - offset && !(block & 1),
                 "invalid relocation block");
        for (size_t i = 8; i < block; i += 2) {
            relocation(page, get<uint16_t>(table, offset + i), size, relocations, highLow_);
        }
        offset += block;
    }
}
void Image::map(std::span<uint8_t> memory, uint64_t loadAddress) const {
    validate(memory.size() >= size, "mapping too small");
    std::copy_n(file_.begin(), headers, memory.begin());
    // Sections are checked for overlap and ordered by RVA at parse time. Clear
    // only gaps and unbacked tails, even when reusing a nonzero destination.
    size_t cursor = headers;
    for (const auto& s : sections) {
        if (!s.backed()) {
            continue;
        }
        std::ranges::fill(memory.subspan(cursor, s.rva - cursor), 0);
        std::copy_n(file_.begin() + s.fileOffset, s.backed(), memory.begin() + s.rva);
        cursor = s.rva + s.backed();
    }
    std::ranges::fill(memory.subspan(cursor, size - cursor), 0);
    if (loadAddress == base) {
        return;
    }
    // HIGHLOW adjusts only the low word. Keep these out of the translator's DIR64 seeds.
    for (const auto rva : highLow_) {
        uint32_t value = get(memory.first(size), rva) + uint32_t(loadAddress - base);
        std::memcpy(memory.data() + rva, &value, sizeof(value));
    }
    for (const auto rva : relocations) {
        auto value = get<uint64_t>(memory.first(size), rva) + loadAddress - base;
        std::memcpy(memory.data() + rva, &value, 8);
    }
}
} // namespace martini::xbox
