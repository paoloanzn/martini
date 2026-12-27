#include "shader_translation/dxbc.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <zlib.h>

namespace martini::shader {
namespace {
static_assert(std::endian::native == std::endian::little);
Bytes range(Bytes data, size_t offset, size_t count, const char* error = "truncated") {
    if (offset > data.size() || count > data.size() - offset) {
        throw Error(error);
    }
    return data.subspan(offset, count);
}
template <class T = uint32_t> T read(Bytes data, size_t at) {
    T value;
    std::memcpy(&value, range(data, at, sizeof(T)).data(), sizeof(T));
    return value;
}
std::string_view tagAt(Bytes data, size_t offset) {
    return {
        reinterpret_cast<const char*>(range(data, offset, 4, "part header out of bounds").data()),
        4};
}
void put(std::vector<uint8_t>& out, size_t at, uint32_t value) {
    std::memcpy(out.data() + at, &value, 4);
}
std::vector<uint8_t> unpack(Bytes blob) {
    if (blob.size() < 4 || tagAt(blob, 0) != "XBCH") {
        throw Error("native blob lacks XBCH magic");
    }
    if (read(blob, 4) != 3) {
        throw Error("unknown XBCH version");
    }
    const auto packed = read<uint64_t>(blob, 8), size = read<uint64_t>(blob, 16);
    if (size > (16U << 20)) {
        throw Error("implausible XBCH unpacked size");
    }
    const auto stream = range(blob, 24, packed, "XBCH stream out of bounds");
    std::vector<uint8_t> bytes(size);
    uLongf length = size;
    if (uncompress(bytes.data(), &length, stream.data(), packed) != Z_OK || length != size) {
        throw Error("XBCH stream does not inflate to its stated size");
    }
    return bytes;
}
void stageOutputs(Program& program, Bytes tail, uint32_t local) {
    if (program.stage != Program::vs && program.stage != Program::ms) {
        return;
    }
    if (tail.size() >= 0x18c) {
        auto count = read(tail, 0x188);
        if (count > 32) {
            throw Error("implausible output count");
        }
        for (size_t n = 0; n < count; ++n) {
            auto e = tail.subspan(0xc8 + 6 * n, 6);
            program.outputs.push_back({e[0], e[1], e[2], e[5]});
        }
    }
    if (program.stage == Program::ms) {
        auto info = range(tail, 0x448, 8, "mesh limits missing");
        program.mesh = {read<uint16_t>(info, 0), read<uint16_t>(info, 2),
                        read<uint16_t>(info, 4), info[7],
                        read(tail, 0x194),       local};
    }
}
// The console installs per-target output conversions at PSO creation.
// As in native.rs, use the full-width variant and leave conversion to Metal.
void exportPatches(Program& program, Bytes tail) {
    constexpr size_t table = 0x14c, slotBytes = 10 * 4, entry = 4 + 10 * slotBytes;
    if (tail.size() < table) {
        return;
    }
    auto words = read(tail, 0x148);
    if (words > 10) {
        throw Error("implausible export patch size");
    }
    if (!words) {
        return;
    }
    for (unsigned target = 0; target < 8; target++) {
        auto at = table + target * entry;
        auto word = read(tail, at);
        if (word == UINT32_MAX) {
            continue;
        }
        if ((size_t(word) + words) * 4 > program.code.size()) {
            throw Error("export patch outside the code");
        }
        auto patch = range(tail, at + 4 + 9 * slotBytes, words * 4, "incomplete export patch");
        program.exports.push_back({target, word, {patch.begin(), patch.end()}});
    }
}
void shaderInput(Program& program, Bytes tail) {
    if (program.stage == Program::ps && tail.size() >= 0x138) {
        program.pixelAddress = read(tail, 0x134);
        if (tail.size() >= 0x13c) {
            program.depthControl = read(tail, 0x138);
        }
        exportPatches(program, tail);
        auto count = read(tail, 0x124);
        if (count > 32) {
            throw Error("implausible pixel input count");
        }
        for (size_t n = 0; n < count; n++) {
            auto e = tail.subspan(0x24 + n * 8, 8);
            program.pixelInputs.push_back({e[1], uint8_t(e[2] & 15), e[3], e[7]});
        }
    }
    if (program.stage != Program::vs || tail.size() < 0xc8) {
        return;
    }
    auto count = read(tail, 0xc4);
    if (count > 32) {
        throw Error("implausible vertex input count");
    }
    for (size_t n = 0; n < count; ++n) {
        auto e = tail.subspan(0x24 + n * 5, 5);
        program.attributes.push_back({e[0], e[1], uint8_t(e[2] & 15), e[3]});
    }
}
// Register mapping follows HwStage::user_sgpr for full and compact packets.
void userRegisters(Program& result) {
    if (result.stage == Program::vs || result.stage == Program::ps || result.stage == Program::cs) {
        return;
    }
    for (auto& param : result.roots) {
        if (param.type == 4) {
            continue;
        }
        if (param.user >= 120) {
            throw Error("invalid user register");
        }
        param.user += 8;
    }
}
Program readProgram(Program::Stage stage, Bytes payload, uint64_t start) {
    const auto record = range(payload, start, 0x54, "FSSM record out of bounds");
    const auto code = range(payload, read<uint64_t>(record, 0), read<uint64_t>(record, 8),
                            "native code out of bounds");
    const auto regs = read(record, 0x50);
    if ((regs & 1023) > 256) {
        throw Error("implausible VGPR count");
    }
    Program result{stage,
                   (read(record, 0x14) & 32) ? 32u : 64u,
                   regs & 1023,
                   (regs >> 20) & 255,
                   {code.begin(), code.end()}};
    for (size_t i = 0; i < 2; ++i) {
        const auto count = read(record, 0x38 + 4 * i);
        if (!count) {
            continue;
        }
        auto bytes = range(payload, read<uint64_t>(record, 0x28 + 8 * i), 20ULL * count,
                           "FSSM root table out of bounds");
        while (!bytes.empty()) {
            auto e = bytes.first(20);
            if (!i) {
                result.roots.push_back(
                    {read(e, 0), read(e, 4), read(e, 8), read(e, 12), e[16], e[17]});
            } else {
                result.resources.push_back(
                    {e[0], e[1], read(e, 4), read(e, 8), read(e, 12), e[16], e[17], e[18]});
            }
            bytes = bytes.subspan(20);
        }
    }
    userRegisters(result);
    auto tail = payload.subspan(start + 0x54);
    shaderInput(result, tail);
    stageOutputs(result, tail, read(record, 0x4c));
    if (stage == Program::cs && payload.size() - start >= 0x88) {
        result.configuration = read(payload, start + 0x78);
        for (unsigned i = 0; i < 3; i++) {
            result.threads[i] = read(payload, start + 0x7c + 4 * i);
        }
    }
    return result;
}
void packetRoots(Program& result, Bytes meta, size_t first) {
    for (size_t i = first; i + 32 <= meta.size(); i += 32) {
        auto e = meta.subspan(i, 32);
        if (e[0] == 0x43) {
            break;
        }
        if (e[0] == 0x42) {
            continue;
        }
        if (e[0] != 0x41) {
            throw Error("unknown shader resource record");
        }
        result.resources.push_back({e[4], e[5], read(e, 8), read(e, 12), 0, e[20], e[21], e[22]});
        auto same = [&](const RootParameter& root) {
            return root.type == e[5] && root.slot == e[22] && root.user == e[21];
        };
        if (e[5] == 4 || std::ranges::any_of(result.roots, same)) {
            continue;
        }
        result.roots.push_back({e[5], 0, e[5] == 1 ? 2u : 1u, read(e, 12), e[21], e[22]});
    }
}
void expandConstants(Program& result) {
    for (auto& param : result.roots) {
        if (param.type != 0) {
            continue;
        }
        auto end = (result.configuration >> 1) & 31u;
        for (auto& other : result.roots) {
            if (other.user > param.user) {
                end = std::min(end, unsigned(other.user));
            }
        }
        if (end > param.user) {
            param.words = end - param.user;
        }
    }
}
unsigned rootEnd(Program& program, Bytes blob) {
    auto count = read(blob, 4);
    auto offset = read(blob, 8);
    unsigned end = 0;
    for (auto& param : program.roots) {
        if (param.type == 0 && param.slot < count) {
            size_t at = uint64_t(offset) + param.slot * 12;
            if (read(blob, at) == 1) {
                auto words = read(blob, size_t(read(blob, at + 8)) + 8);
                if (!words || words > 64) {
                    throw Error("invalid root constant width");
                }
                param.words = words;
            }
        }
        end = std::max(end, param.user + param.words);
    }
    return end;
}
bool rootLayout(Program& program, Bytes extra) {
    if (extra.size() < 16 || tagAt(extra, extra.size() - 4) != "RTS0") {
        return false;
    }
    auto size = read(extra, extra.size() - 8);
    if (size > extra.size() - 16) {
        throw Error("FSPG root size");
    }
    auto blob = extra.subspan(extra.size() - 8 - size, size);
    if (blob.size() >= 4 && tagAt(blob, 0) == "DXBC") {
        auto container = Container::parse(blob);
        auto* part = container.part("RTS0");
        if (!part) {
            throw Error("missing RTS0");
        }
        blob = part->data;
    }
    auto flags = read(blob, 20);
    auto end = rootEnd(program, blob);
    unsigned users = (program.configuration >> 1) & 31;
    unsigned heaps = std::popcount(flags & 0xc00u);
    if (!users || heaps > users || end != users - heaps) {
        return true;
    }
    auto first = uint8_t(users - heaps);
    if (flags & 0x400) {
        program.roots.push_back({5, 0, 1, 0, first++, 252});
    }
    if (flags & 0x800) {
        program.roots.push_back({6, 0, 1, 0, first, 254});
    }
    return true;
}
Program graphicsPacket(Bytes dxil) {
    auto code = range(dxil, 16, read(dxil, 8), "FSPG code out of bounds");
    auto meta = range(dxil, 16 + code.size(), read(dxil, 12), "FSPG metadata out of bounds");
    auto result = graphicsRecord(read(dxil, 4) ? Program::ps : Program::vs, code);
    packetRoots(result, meta, 16);
    auto extra = dxil.subspan(16 + code.size() + meta.size());
    if (result.stage == Program::ps && extra.size() >= 4) {
        result.pixelAddress = read(extra, 0);
    }
    if (extra.size() >= 8) {
        result.configuration = (read(extra, 4) & 31) << 1;
    }
    if (!rootLayout(result, extra)) {
        expandConstants(result);
    }
    userRegisters(result);
    return result;
}
Program computePacket(Bytes part) {
    if (read(part, 4) != 1) {
        throw Error("unknown FSPX version");
    }
    const auto count = read(part, 8);
    if (count > 64) {
        throw Error("implausible FSPX entry count");
    }
    auto entry = [&](uint32_t kind) {
        for (unsigned i = 0; i < count; ++i) {
            size_t at = 16 + i * 16;
            if (read(part, at) == kind) {
                return range(part, read(part, at + 4), read(part, at + 8),
                             "FSPX entry out of bounds");
            }
        }
        throw Error("FSPX entry missing");
    };
    const auto packet = entry(0), code = entry(6), metadata = entry(7);
    if (read(metadata, 8) * 4ULL != code.size()) {
        throw Error("FSPX code size disagrees");
    }
    const auto wave = read<uint16_t>(packet, 18) & 16 ? 32U : 64U;
    const auto granules = (read(packet, 20) & 63) + 1;
    Program result{Program::cs,
                   wave,
                   std::min(256U, granules * (wave == 32 ? 8U : 4U)),
                   0,
                   {code.begin(), code.end()}};
    for (unsigned i = 0; i < 3; i++) {
        result.threads[i] = read<uint16_t>(packet, 12 + 2 * i);
    }
    if (packet.size() >= 28) {
        result.configuration = read(packet, 24);
    }
    packetRoots(result, metadata, 24);
    expandConstants(result);
    return result;
}
void decodePrograms(Bytes fssm, std::vector<Program>& result) {
    if (fssm.size() < 4 || tagAt(fssm, 0) != "FSSM") {
        throw Error("native blob lacks FSSM magic");
    }
    if (read(fssm, 4) != 0x101) {
        throw Error("unknown FSSM version");
    }
    if (read<uint64_t>(fssm, 8) != fssm.size() - 16) {
        throw Error("FSSM payload size disagrees");
    }
    auto payload = fssm.subspan(16);
    if (read<uint64_t>(payload, 0) != 6) {
        throw Error("unexpected FSSM slot count");
    }
    constexpr std::array offsets = {8, 16, 24, 32, 40, 48, 72, 96};
    for (size_t i = 0; i < offsets.size(); ++i) {
        auto start = read<uint64_t>(payload, offsets[i]);
        if (start != 0xDEADBEEFDEADBEEFULL) {
            result.push_back(readProgram(static_cast<Program::Stage>(i), payload, start));
        }
    }
}
} // namespace
Container Container::parse(Bytes data) {
    if (data.size() < 32 || tagAt(data, 0) != "DXBC") {
        throw Error("not DXBC");
    }
    const size_t total = read(data, 24);
    if (total < 32 || total > data.size()) {
        throw Error("container size disagrees with data");
    }
    data = data.first(total);
    const auto count = read(data, 28);
    if (count > 256) {
        throw Error("implausible part count");
    }
    Container result{{}, read<uint16_t>(data, 20), read<uint16_t>(data, 22), {}};
    std::copy_n(data.begin() + 4, 16, result.digest.begin());
    result.parts.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t at = read(data, 32 + 4 * i);
        const auto tag = tagAt(data, at);
        const auto body = range(data, at + 8, read(data, at + 4), "part data out of bounds");
        result.parts.push_back({tag, body, at});
    }
    return result;
}
const Part* Container::part(std::string_view tag) const {
    const auto found = std::ranges::find(parts, tag, &Part::tag);
    return found == parts.end() ? nullptr : &*found;
}
std::vector<uint8_t> build(std::span<const Part> parts) {
    if (parts.size() > 256) {
        throw Error("implausible part count");
    }
    std::vector<uint8_t> bytes(32 + 4 * parts.size());
    std::memcpy(bytes.data(), "DXBC", 4);
    put(bytes, 20, 1);
    put(bytes, 28, parts.size());
    size_t index = 32;
    for (auto& part : parts) {
        if (part.tag.size() != 4 || part.data.size() > UINT32_MAX ||
            bytes.size() + 8 + part.data.size() > UINT32_MAX) {
            throw Error("invalid part");
        }
        const size_t offset = bytes.size();
        put(bytes, index, offset);
        index += 4;
        bytes.resize(offset + 8 + part.data.size());
        std::memcpy(bytes.data() + offset, part.tag.data(), 4);
        put(bytes, offset + 4, part.data.size());
        std::copy(part.data.begin(), part.data.end(), bytes.begin() + offset + 8);
    }
    put(bytes, 24, bytes.size());
    return bytes;
}
std::vector<Program> programs(Bytes dxil) {
    if (dxil.size() >= 4 && tagAt(dxil, 0) == "FSPG") {
        auto result = graphicsPacket(dxil);
        return {std::move(result)};
    }
    if (dxil.size() >= 4 && tagAt(dxil, 0) == "FSPX") {
        return {computePacket(dxil)};
    }
    if (dxil.size() < 28 || tagAt(dxil, 0x18) != "XDAT") {
        return {};
    }
    const auto count = read(dxil, 28);
    if (count > 64) {
        throw Error("implausible XDAT entry count");
    }
    std::vector<Program> result;
    for (size_t i = 0; i < count; ++i) {
        const auto at = 36 + 12 * i;
        if (read(dxil, at) != 13) {
            continue;
        }
        const auto blob =
            range(dxil, read(dxil, at + 4), read(dxil, at + 8), "XDAT entry out of bounds");
        decodePrograms(unpack(blob), result);
    }
    return result;
}
namespace {
// BareMetalVI emit/lower.rs::packed_half. A half slot is encoded as one
// plus its linear row/channel address. Zero is an unused alignment half.
struct PackedRow {
    unsigned row, used;
    HalfSlots halves;
};
struct HalfElement {
    unsigned column, row, width;
    auto operator<=>(const HalfElement&) const = default;
};
std::vector<HalfElement> signatureHalves(Bytes data) {
    auto count = read(data, 0);
    auto records = range(data, read(data, 4), size_t(count) * 32);
    std::vector<HalfElement> result;
    for (size_t i = 0; i < records.size(); i += 32) {
        auto row = read(records, i + 20);
        if (read(records, i + 12) || read(records, i + 16) != 6 || row >= 32) {
            continue;
        }
        auto mask = read(records, i + 24) & 15u;
        if (mask) {
            result.push_back(
                {unsigned(std::countr_zero(mask)), row, unsigned(std::popcount(mask))});
        }
    }
    std::ranges::sort(result);
    return result;
}
void assignHalfSlots(const Part* signature, auto& values) {
    if (!signature) {
        return;
    }
    std::vector<PackedRow> packed;
    for (auto e : signatureHalves(signature->data)) {
        unsigned width = (e.width + 1) & ~1u;
        auto it = std::ranges::find_if(packed, [&](auto& p) { return p.used + width <= 8; });
        if (it == packed.end()) {
            it = packed.insert(it, PackedRow{e.row, 0, {}});
        }
        for (unsigned c = 0; c < e.width; c++) {
            it->halves[it->used + c] = uint8_t(1 + e.row * 4 + e.column + c);
        }
        it->used += width;
    }
    for (auto& row : packed) {
        if (std::ranges::count(packed, row.row, &PackedRow::row) != 1) {
            continue;
        }
        for (auto& value : values) {
            if (value.row == row.row) {
                value.halves = row.halves;
            }
        }
    }
}
} // namespace
std::optional<std::array<uint32_t, 3>> Container::threads() const {
    // PSVRuntimeInfo2 stores the three dimensions at the end of its first
    // 48 bytes, immediately after the byte count identifying the version.
    auto* info = part("PSV0");
    if (!info || info->data.size() < 52 || read(info->data, 0) < 48) {
        return {};
    }
    std::array dimensions{read(info->data, 40), read(info->data, 44), read(info->data, 48)};
    if (std::ranges::contains(dimensions, 0u)) {
        return {};
    }
    return dimensions;
}
std::vector<Program> nativeStages(const Container& container, Bytes payload) {
    auto result = programs(payload);
    auto dimensions = container.threads();
    for (auto& stage : result) {
        for (auto& patch : stage.exports) {
            std::ranges::copy(patch.bytes, stage.code.begin() + 4 * size_t(patch.offset));
        }
        assignHalfSlots(container.part("ISG1"), stage.pixelInputs);
        assignHalfSlots(container.part("OSG1"), stage.outputs);
        if (stage.stage == Program::cs && dimensions && std::ranges::contains(stage.threads, 0u)) {
            stage.threads = *dimensions;
        }
        if (stage.stage != Program::ms) {
            continue;
        }
        auto& m = stage.mesh;
        m.stride = m.threads;
        if (dimensions) {
            auto x = dimensions->front();
            if (x > m.threads) {
                throw Error("invalid mesh runtime group size");
            }
            m.stride = std::max({x, unsigned(m.vertices), unsigned(m.primitives)});
        }
    }
    return result;
}
} // namespace martini::shader
