#include "cpu_translation/discover_functions.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <set>

namespace martini::cpu {
using xbox::Function;
using xbox::Image;
namespace {
const ZydisDecoder& decoder() {
    static const auto result = [] {
        ZydisDecoder value;
        ZydisDecoderInit(&value, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
        return value;
    }();
    return result;
}
uint32_t sectionEnd(const Image& image, uint32_t start) {
    auto* s = image.section(start);
    if (!s) {
        return start;
    }
    return s->rva + std::min(s->virtualSize, std::max(s->fileSize, 1u));
}
// Walking, unlike reading a table field, may consume a truncated final range.
xbox::Bytes codeBytes(const Image& image, uint32_t begin, uint32_t end) {
    auto* section = image.section(begin);
    if (!section || begin >= end || begin - section->rva >= section->backed()) {
        return {};
    }
    return image.bytes(begin, std::min(end, section->rva + section->backed()) - begin);
}
// A 67h address-size prefix makes an IP-relative LEA wrap in the low 4 GiB
// *before* converting the VA back to an RVA. A high image cannot reach itself
// that way. Keep absence separate from a real direct branch to RVA zero.
std::optional<uint32_t> instructionTarget(const Instruction& ins, uint32_t pc, uint64_t imageBase) {
    const auto& op = ins.op;
    const uint64_t next = uint64_t(pc) + op.length;
    if (op.mnemonic == ZYDIS_MNEMONIC_LEA) {
        const auto& mem = ins.args[1].mem;
        if (mem.base != ZYDIS_REGISTER_RIP && mem.base != ZYDIS_REGISTER_EIP) {
            return {};
        }
        uint64_t rva = next + mem.disp.value;
        if (mem.base == ZYDIS_REGISTER_EIP) {
            rva = uint32_t(imageBase + rva) - imageBase;
        }
        if (rva < UINT32_MAX) {
            return uint32_t(rva);
        }
        return {};
    }
    const bool direct = op.meta.category == ZYDIS_CATEGORY_CALL ||
                        op.meta.category == ZYDIS_CATEGORY_COND_BR ||
                        op.meta.category == ZYDIS_CATEGORY_UNCOND_BR;
    const auto& arg = ins.args[0];
    if (direct && op.operand_count_visible && arg.type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
        arg.imm.is_relative) {
        return uint32_t(next + arg.imm.value.s);
    }
    return {};
}
bool covering(std::span<const Function> sorted, uint32_t target) {
    auto next = std::ranges::upper_bound(sorted, target, {}, &Function::begin);
    return next != sorted.begin() && target < std::prev(next)->end;
}
} // namespace
bool plausibleStart(const Image& image, uint32_t target) {
    const auto end = sectionEnd(image, target);
    if (target >= end) {
        return false;
    }
    auto bytes = image.bytes(target, std::min(15u, end - target));
    if (bytes.size() >= 2 && !bytes[0] && !bytes[1]) {
        return false;
    }
    Instruction op;
    return op.decode(bytes);
}
namespace {
// x64 switch lowering: LEA of the table base, indexed MOV[SXD], ADD, JMP register.
// A jump ends a linear walk, but not a function containing cases after that jump.
struct JumpTable {
    uint32_t table = 0, base = 0;
    bool loaded = false, relative = false;
    unsigned count = 0;
};
int general(ZydisRegister reg) {
    const auto full = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg);
    if (full < ZYDIS_REGISTER_RAX || full > ZYDIS_REGISTER_R15) {
        return 16;
    }
    return full - ZYDIS_REGISTER_RAX;
}
struct Switches {
    std::array<uint64_t, 17> bases{};
    std::array<JumpTable, 17> registers{};
    // Copies of the index share a range check, even when the copy precedes CMP.
    struct Index {
        unsigned id = 0, count = 0, checkedAt = 0;
    };
    std::array<Index, 17> indices{};
    // A linear sweep also traverses other arms of a switch. Remember the
    // last RIP-relative LEA even when those arms clobber the live register.
    std::array<uint64_t, 17> ripBases{};
    uint64_t tableBase(int reg) const {
        return bases[reg] ? bases[reg] : ripBases[reg];
    }
    unsigned nextId = 0, step = 0;
    int compared = 16;
    uint64_t immediate = 0;
    bool newBlock = false;
    Index& index(int reg) {
        if (!indices[reg].id) {
            indices[reg].id = ++nextId;
        }
        return indices[reg];
    }
    void constrain(int reg, uint64_t count) {
        if (reg == 16 || !count || count > 65536) {
            return;
        }
        const auto id = index(reg).id;
        for (auto& idx : indices) {
            if (idx.id == id && (!idx.count || idx.count > count)) {
                idx.count = count;
                idx.checkedAt = step;
            }
        }
    }
    void checkBound(const Instruction& ins) {
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_JNBE) {
            constrain(compared, immediate + 1);
        } else if (ins.op.mnemonic == ZYDIS_MNEMONIC_JNB) {
            constrain(compared, immediate);
        }
        compared = 16;
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_CMP &&
            ins.args[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
            ins.args[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            compared = general(ins.args[0].reg.value);
            immediate = ins.args[1].imm.value.u;
            if (ins.args[0].size <= 16) {
                immediate &= (1u << ins.args[0].size) - 1;
            }
        }
    }
    void forget(int reg) {
        registers[reg] = {};
        bases[reg] = 0;
        indices[reg] = {};
    }
    void invalidate(const Instruction& ins) {
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_CALL) {
            for (int reg : {0, 1, 2, 8, 9, 10, 11}) {
                forget(reg);
            }
        }
        for (unsigned i = 0; i < ins.op.operand_count; ++i) {
            const auto& operand = ins.args[i];
            if (operand.type == ZYDIS_OPERAND_TYPE_REGISTER &&
                (operand.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE)) {
                forget(general(operand.reg.value));
            }
        }
    }
    void track(const Image& image, const Instruction& ins, uint32_t pc) {
        if (newBlock) {
            registers = {};
            indices = {};
            compared = 16;
        }
        ++step;
        newBlock = ins.terminal();
        checkBound(ins);
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_CDQE || ins.op.mnemonic == ZYDIS_MNEMONIC_CWDE) {
            return;
        }
        if (ins.op.operand_count_visible >= 2 && ins.args[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            auto dest = general(ins.args[0].reg.value);
            if (dest != 16 && update(image, ins, pc, dest)) {
                return;
            }
        }
        invalidate(ins);
    }
    bool update(const Image& image, const Instruction& ins, uint32_t pc, int dest) {
        const auto& src = ins.args[1];
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_LEA:
            forget(dest);
            if (src.mem.base == ZYDIS_REGISTER_RIP && ins.args[0].size == 64) {
                ripBases[dest] = bases[dest] = uint64_t(ins.target(pc)) + 1;
            }
            return true;
        case ZYDIS_MNEMONIC_ADD:
            if (src.type == ZYDIS_OPERAND_TYPE_REGISTER) {
                add(dest, general(src.reg.value));
                return true;
            }
            return false;
        case ZYDIS_MNEMONIC_AND:
            forget(dest);
            if (src.type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
                std::has_single_bit(src.imm.value.u + 1)) {
                constrain(dest, src.imm.value.u + 1);
            }
            return true;
        case ZYDIS_MNEMONIC_MOV:
        case ZYDIS_MNEMONIC_MOVSX:
        case ZYDIS_MNEMONIC_MOVZX:
        case ZYDIS_MNEMONIC_MOVSXD:
            load(image, dest, src, ins.args[0].size);
            return true;
        default:
            return false;
        }
    }
    void load(const Image& image, int dest, const ZydisDecodedOperand& src, unsigned width) {
        if (src.type == ZYDIS_OPERAND_TYPE_REGISTER && width >= 32) {
            auto source = general(src.reg.value);
            const auto copy = index(source);
            const auto base = width == 64 ? bases[source] : 0;
            forget(dest);
            indices[dest] = copy;
            bases[dest] = base;
            return;
        }
        if (src.type != ZYDIS_OPERAND_TYPE_MEMORY) {
            forget(dest);
            return;
        }
        auto base = tableBase(general(src.mem.base));
        auto idx = indices[general(src.mem.index)];
        forget(dest);
        if (!base) {
            return;
        }
        auto at = uint32_t(base - 1 + src.mem.disp.value);
        auto count = step - idx.checkedAt <= 40 ? idx.count : 0;
        if (src.mem.scale == 4 && src.size >= 16) {
            registers[dest] = {at, uint32_t(base - 1), true, false, count};
        } else if (src.size == 8 && src.mem.scale == 1 && count) {
            // MSVC remaps a sparse switch through a checked byte selector table.
            auto selectors = image.bytes(at, count);
            if (!selectors.empty()) {
                constrain(dest, 1u + std::ranges::max(selectors));
            }
        }
    }
    void add(int dest, int src) {
        auto offset = registers[dest].loaded ? dest : src;
        auto base = tableBase(offset == dest ? src : dest);
        auto table = registers[offset];
        forget(dest);
        if (dest != src && table.loaded && !table.relative && base) {
            table.base = base - 1;
            table.relative = true;
            registers[dest] = table;
        }
    }
    template <class Report>
    void targets(const Image& image, const Instruction& ins, uint32_t start, uint32_t limit,
                 Report report) const {
        if (ins.op.mnemonic != ZYDIS_MNEMONIC_JMP) {
            return;
        }
        const auto& operand = ins.args[0];
        if (operand.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            auto table = registers[general(operand.reg.value)];
            if (table.relative) {
                enumerate(image, table, start, limit, 4, report);
            }
        } else if (operand.type == ZYDIS_OPERAND_TYPE_MEMORY && operand.mem.scale == 8) {
            auto base = bases[general(operand.mem.base)];
            if (base) {
                enumerate(image, {uint32_t(base - 1 + operand.mem.disp.value)}, start, limit, 8,
                          report);
            }
        }
    }
    static std::optional<uint32_t> caseAddress(const Image& image, JumpTable table, unsigned i,
                                               unsigned stride) {
        auto at = uint64_t(table.table) + stride * i;
        if (at + stride > image.size) {
            return {};
        }
        auto data = image.bytes(at, stride);
        if (data.empty()) {
            return {};
        }
        uint64_t value = 0;
        std::memcpy(&value, data.data(), stride);
        if (stride == 4) {
            return uint32_t(table.base + value);
        }
        if (value - image.base > UINT32_MAX) {
            return {};
        }
        return uint32_t(value - image.base);
    }
    static unsigned caseLimit(const Image& image, JumpTable table, uint32_t start, uint32_t limit,
                              unsigned stride) {
        if (table.count) {
            return std::min(4096u, table.count);
        }
        // Without a range check, require at least two consecutive local cases.
        auto second = caseAddress(image, table, 1, stride);
        return second && *second >= start && *second < limit ? 4096u : 0u;
    }
    template <class Report>
    static void enumerate(const Image& image, JumpTable table, uint32_t start, uint32_t limit,
                          unsigned stride, Report report) {
        auto count = caseLimit(image, table, start, limit, stride);
        for (unsigned i = 0; i < count; ++i) {
            auto target = caseAddress(image, table, i, stride);
            if (!target) {
                break;
            }
            // A checked external case must not extend the function. The lifter
            // still needs its address to emit the corresponding tail call.
            const bool local = *target >= start && *target < limit;
            if (!local && (!table.count || !image.executable(*target))) {
                break;
            }
            if (local) {
                report(*target);
            }
        }
    }
};
struct Extent {
    uint32_t end;
    bool clean = false;
};
struct Search {
    const Image& image;
    std::vector<uint32_t> pending;
    std::set<uint32_t> starts;
    std::vector<Function> found;
    // Loader and runtime entries are known addresses, not guesses from code or data.
    void seed(uint32_t target) {
        if (image.executable(target)) {
            pending.push_back(target);
        }
    }
    void add(uint32_t target) {
        if (image.executable(target) && plausibleStart(image, target)) {
            pending.push_back(target);
        }
    }
    void handlers(const Function& f);
    void seeds(std::span<const uint32_t> extra) {
        for (const auto& item : image.exports) {
            seed(item.rva);
        }
        seed(image.entry);
        for (auto pc : extra) {
            seed(pc);
        }
        for (auto cb : image.callbacks) {
            seed(cb);
        }
        for (auto rva : image.relocations) {
            auto value = image.bytes(rva, 8);
            if (value.empty()) {
                continue;
            }
            uint64_t va;
            std::memcpy(&va, value.data(), 8);
            if (va - image.base <= UINT32_MAX) {
                add(va - image.base);
            }
        }
        for (const auto& f : image.functions) {
            handlers(f);
            starts.insert(f.begin);
            walk(f.begin, f.end, true);
        }
    }
    Extent walk(uint32_t start, uint32_t limit, bool collect, uint32_t minimum = 0) {
        auto bytes = codeBytes(image, start, limit);
        Instruction ins;
        uint32_t end = start, reach = std::max(start, minimum);
        bool clean = true, endsInTransfer = false;
        while (!bytes.empty() && ins.decode(bytes)) {
            auto target = instructionTarget(ins, end, image.base).value_or(0);
            end += ins.op.length;
            bytes = bytes.subspan(ins.op.length);
            const bool local =
                target >= start && target < limit && ins.op.meta.category != ZYDIS_CATEGORY_CALL;
            if (local && ins.op.mnemonic != ZYDIS_MNEMONIC_LEA) {
                reach = std::max(reach, target);
            }
            if (target && !local && collect) {
                add(target);
            }
            clean &= ins.op.mnemonic != ZYDIS_MNEMONIC_INT3;
            endsInTransfer = ins.op.meta.category == ZYDIS_CATEGORY_RET ||
                             ins.op.meta.category == ZYDIS_CATEGORY_UNCOND_BR;
            if (ins.terminal() && end > reach) {
                break;
            }
        }
        return {end, clean && endsInTransfer};
    }
    uint32_t extended(uint32_t start, uint32_t limit) {
        auto end = walk(start, limit, false).end;
        if (end >= limit) {
            return end;
        }
        auto bytes = codeBytes(image, start, limit);
        Switches switches;
        Instruction ins;
        auto pc = start, reach = start;
        // Match the reference's cap on switches reached through earlier cases.
        unsigned extensions = 0;
        while (pc < end && extensions < 8 && ins.decode(bytes)) {
            switches.track(image, ins, pc);
            switches.targets(image, ins, start, limit,
                             [&](uint32_t t) { reach = std::max(reach, t + 1); });
            pc += ins.op.length;
            bytes = bytes.subspan(ins.op.length);
            if (pc == end && reach > end) {
                end = walk(start, limit, false, reach).end;
                ++extensions;
            }
        }
        return end;
    }
    uint32_t limit(uint32_t start) const {
        auto next = starts.upper_bound(start);
        return std::min(sectionEnd(image, start), next == starts.end() ? UINT32_MAX : *next);
    }
    void follow() {
        while (!pending.empty()) {
            const auto t = pending.back();
            pending.pop_back();
            if (covering(image.functions, t) || !starts.insert(t).second) {
                continue;
            }
            walk(t, limit(t), true);
        }
        found = image.functions;
        for (auto t : starts) {
            if (covering(image.functions, t)) {
                continue;
            }
            auto end = extended(t, limit(t));
            if (end > t) {
                found.push_back({t, end});
            }
        }
        std::ranges::stable_sort(found, {}, &Function::begin);
        auto duplicate = std::ranges::unique(found, {}, &Function::begin);
        found.erase(duplicate.begin(), duplicate.end());
    }
    // A return or tailcall ends the initial walk. Follow control flow inside the
    // final extent to recover targets in blocks reached through switch tables.
    void collectBlocks(const Function& f, std::vector<uint8_t>& seen, std::vector<uint32_t>& blocks,
                       auto&& visit) {
        seen.assign(f.end - f.begin, 0);
        blocks.push_back(f.begin);
        Switches switches;
        Instruction ins;
        while (!blocks.empty()) {
            auto pc = blocks.back();
            blocks.pop_back();
            auto data = image.bytes(pc, f.end - pc);
            while (pc < f.end && !seen[pc - f.begin] && ins.decode(data)) {
                seen[pc - f.begin] = 1;
                visit(pc, ins);
                switches.track(image, ins, pc);
                switches.targets(image, ins, f.begin, f.end,
                                 [&](uint32_t label) { blocks.push_back(label); });
                if (ins.terminal()) {
                    break;
                }
                pc += ins.op.length;
                data = data.subspan(ins.op.length);
            }
        }
    }
    // A computed target can point into an immediate or the embedded table.
    // Only instructions in the linear decode can introduce new function starts.
    bool boundary(const Function& f, uint32_t pc) const {
        auto bytes = image.bytes(f.begin, f.end - f.begin);
        Instruction ins;
        auto cursor = f.begin;
        while (cursor < pc && ins.decode(bytes)) {
            cursor += ins.op.length;
            bytes = bytes.subspan(ins.op.length);
        }
        return cursor == pc;
    }
    void edge(const Function& f, uint32_t pc, uint32_t target, ZydisMnemonic kind,
              std::vector<uint32_t>& blocks) {
        if (target >= f.begin && target < f.end) {
            if (kind != ZYDIS_MNEMONIC_LEA) {
                blocks.push_back(target);
            }
        } else if (image.executable(target) && !covering(found, target) &&
                   !starts.contains(target) && boundary(f, pc)) {
            // A reachable direct call or jump proves a start, even at 00 00.
            // An address taken as data is still only a potential callback.
            if (kind == ZYDIS_MNEMONIC_LEA) {
                add(target);
            } else {
                seed(target);
            }
        }
    }
    void close() {
        std::vector<uint8_t> seen;
        std::vector<uint32_t> blocks;
        do {
            follow();
            for (const auto& function : found) {
                collectBlocks(function, seen, blocks, [&](uint32_t pc, const Instruction& ins) {
                    if (auto t = instructionTarget(ins, pc, image.base)) {
                        edge(function, pc, *t, ins.op.mnemonic, blocks);
                    }
                });
            }
        } while (!pending.empty());
    }
    void pad(uint32_t start, uint32_t stop) {
        Instruction ins;
        auto p = start;
        while (p < stop) {
            if (!ins.decode(image.bytes(p, std::min(15u, stop - p)))) {
                return;
            }
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_INT3 || ins.op.mnemonic == ZYDIS_MNEMONIC_NOP) {
                p += ins.op.length;
                continue;
            }
            if (p % 16 || !plausibleStart(image, p)) {
                return;
            }
            auto [end, clean] = walk(p, stop, false);
            if (!clean) {
                return;
            }
            pending.push_back(p);
            p = end;
        }
    }
};
// A direct cross-function edge can enter a shared epilogue or a CRT routine
// below its prologue. A computed jump can also be the only way into a block.
// Entering an exception continuation through the generic dispatcher would lose its
// unwinder-provided register state. Identify landing pads before emitting aliases.
struct HandlerReader {
    const Image& image;
    uint64_t at;
    bool valid = true;
    uint32_t take(unsigned n = 4) {
        if (!valid || at + n > image.size) {
            valid = false;
            return 0;
        }
        auto bytes = image.bytes(at, n);
        if (bytes.size() != n) {
            valid = false;
            return 0;
        }
        at += n;
        uint32_t value = 0;
        std::memcpy(&value, bytes.data(), n);
        return value;
    }
    uint32_t packed() {
        auto low = take(1);
        unsigned count = std::min(4, std::countr_one(low));
        if (count == 4) {
            return take();
        }
        auto word = low | (count ? take(count) << 8 : 0);
        return word >> (count + 1);
    }
};
struct ExceptionTargets {
    const Image& image;
    const Function& f;
    std::vector<uint32_t> seeds{};
    std::vector<uint32_t> pads{};
    bool checkPads = false;
    void recordPad(uint32_t pc) {
        if (checkPads && inside(pc)) {
            pads.push_back(pc);
        }
    }
    bool inside(uint32_t pc) const {
        return pc >= f.begin && pc < f.end;
    }
    bool scopes(HandlerReader cursor, uint32_t count) {
        for (unsigned i = 0; i < count; ++i) {
            auto begin = cursor.take();
            auto end = cursor.take();
            auto filter = cursor.take();
            auto target = cursor.take();
            if (!cursor.valid || begin >= end || !image.executable(begin)) {
                return false;
            }
            if (filter > 1) {
                seeds.push_back(filter);
            }
            recordPad(target);
        }
        return true;
    }
    void funclet(uint32_t pc) {
        if (inside(pc) || !image.executable(pc)) {
            return;
        }
        auto code = image.bytes(pc, std::min(1024u, sectionEnd(image, pc) - pc));
        Instruction ins;
        while (!code.empty() && ins.decode(code) && ins.op.mnemonic != ZYDIS_MNEMONIC_INT3) {
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_LEA) {
                recordPad(instructionTarget(ins, pc, image.base).value_or(0));
            }
            pc += ins.op.length;
            code = code.subspan(ins.op.length);
        }
    }
    static void fields(HandlerReader& h, uint32_t flags) {
        if (flags & 1) {
            h.packed();
        }
        if (flags & 2) {
            h.take();
        }
        if (flags & 4) {
            h.packed();
        }
    }
    void recordCatch(uint32_t pc) {
        if (image.executable(pc)) {
            seeds.push_back(pc);
            if (checkPads) {
                funclet(pc);
            }
        }
    }
    bool handlers(HandlerReader h) {
        auto n = h.packed();
        if (n > 256) {
            return false;
        }
        for (unsigned i = 0; i < n; ++i) {
            auto flags = h.take(1);
            fields(h, flags);
            recordCatch(h.take());
            for (unsigned k = 0; k < ((flags >> 4) & 3); ++k) {
                auto pc = (flags & 8) ? f.begin + h.packed() : h.take();
                recordPad(pc);
            }
        }
        return h.valid;
    }
    bool compressed(HandlerReader info) {
        auto flags = info.take(1);
        if (!(flags & 16)) {
            return false;
        }
        if (flags & 4) {
            info.packed();
        }
        if (flags & 8) {
            info.take();
        }
        HandlerReader map{image, info.take()};
        auto count = map.packed();
        if (!info.valid || count > 1024) {
            return false;
        }
        for (unsigned i = 0; i < count; ++i) {
            map.packed();
            map.packed();
            map.packed();
            auto addr = map.take();
            if (!map.valid) {
                return false;
            }
            if (!handlers({image, addr})) {
                return false;
            }
        }
        return map.valid;
    }
    void unwindActions(uint32_t actions, uint32_t states) {
        for (unsigned i = 0; actions && i < states; ++i) {
            HandlerReader at{image, uint64_t(actions) + i * 8 + 4};
            auto action = at.take();
            if (action && image.executable(action)) {
                seeds.push_back(action);
            }
        }
    }
    bool classic(HandlerReader info, bool imported) {
        auto magic = info.take() & 0x1fffffff;
        if (!imported && (magic < 0x19930520 || magic > 0x19930522)) {
            return false;
        }
        auto states = info.take();
        auto actions = info.take();
        auto count = info.take();
        auto map = info.take();
        if (!info.valid || states > 4096 || count > 1024) {
            return false;
        }
        unwindActions(actions, states);
        for (unsigned i = 0; i < count; ++i) {
            HandlerReader tries{image, uint64_t(map) + 20 * i + 12};
            auto n = tries.take();
            auto base = tries.take();
            if (!tries.valid || n > 256) {
                return false;
            }
            for (unsigned k = 0; k < n; ++k) {
                HandlerReader at{image, uint64_t(base) + 20 * k + 12};
                recordCatch(at.take());
            }
        }
        return true;
    }
    bool parseMetadata(HandlerReader data, uint32_t handler, uint32_t info) {
        if (info <= 512) {
            return scopes(data, info);
        }
        HandlerReader thunk{image, handler};
        if (thunk.take(2) == 0x25ff) {
            auto slot = handler + 6 + thunk.take();
            for (const auto& imp : image.imports) {
                if (imp.slot != slot || imp.name.empty()) {
                    continue;
                }
                if (imp.name.contains("CxxFrameHandler4") ||
                    imp.name.contains("GSHandlerCheck_EH4")) {
                    return compressed({image, info});
                }
                return (imp.name.contains("CxxFrameHandler") ||
                        imp.name.contains("GSHandlerCheck_EH")) &&
                       classic({image, info}, true);
            }
        }
        return classic({image, info}, false);
    }
    void parse() {
        if (f.parent || !f.unwind) {
            return;
        }
        auto base = f.unwind & ~1u;
        auto bytes = image.bytes(base, 4);
        if (bytes.empty() || !(bytes[0] & 24)) {
            return;
        }
        HandlerReader data{image, uint64_t(base) + 4 + 2 * ((bytes[2] + 1) & ~1)};
        auto handler = data.take();
        if (!data.valid) {
            return;
        }
        seeds.push_back(handler);
        auto info = data.take();
        // Reject the whole map on malformed metadata. The personality thunk is independent.
        if (!data.valid || !info || !parseMetadata(data, handler, info)) {
            seeds.resize(1);
            pads.clear();
        }
    }
    bool hasPad() {
        checkPads = true;
        parse();
        return !pads.empty();
    }
};
void Search::handlers(const Function& f) {
    ExceptionTargets targets{image, f};
    targets.parse();
    for (auto target : targets.seeds) {
        seed(target);
    }
}
struct InteriorSearch {
    Search search;
    std::span<const Function> functions;
    std::set<uint32_t> tables;
    std::vector<uint32_t> blocks, after;
    InnerEntries wanted;
    const Function* containing(uint32_t pc) const {
        auto next = std::ranges::upper_bound(functions, pc, {}, &Function::begin);
        if (next == functions.begin() || pc >= std::prev(next)->end) {
            return nullptr;
        }
        return &*std::prev(next);
    }
    uint32_t root(const Function& f) const {
        auto* current = &f;
        for (unsigned n = 0; current && n < 64; ++n) {
            if (!current->parent) {
                return current->begin;
            }
            current = containing(current->parent);
        }
        return 0;
    }
    struct Step {
        uint32_t pc, target;
        ZydisMnemonic kind;
        bool terminal;
        ZydisRegister dest;
        uint8_t size;
        bool reached = false;
    };
    std::vector<Step> code;
    std::vector<std::pair<uint32_t, uint32_t>> cases;
    RecoveryTargets* recovery = nullptr;
    struct Candidate {
        uint32_t pc;
        JumpTable table;
        unsigned stride;
    };
    std::vector<Candidate> pending{};
    std::vector<std::pair<uint32_t, uint32_t>> embedded{};
    void recordSwitches(const Instruction& ins, Switches& sw, uint32_t pc) {
        sw.track(search.image, ins, pc);
        if (ins.op.mnemonic != ZYDIS_MNEMONIC_JMP) {
            return;
        }
        auto& arg = ins.args[0];
        if (arg.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            auto table = sw.registers[general(arg.reg.value)];
            if (table.relative) {
                pending.push_back({pc, table, 4});
            }
        } else if (arg.type == ZYDIS_OPERAND_TYPE_MEMORY && arg.mem.scale == 8) {
            std::set<uint32_t> unique;
            for (auto& step : code) {
                if (step.kind == ZYDIS_MNEMONIC_LEA && step.dest == arg.mem.base &&
                    unique.insert(step.target).second) {
                    pending.push_back({pc, {uint32_t(step.target + arg.mem.disp.value)}, 8});
                }
            }
        }
    }
    // Adjacent tables use different bases. Bound unguarded tables as well as
    // checked ones by the next table in this function, never the next section.
    void resolveTable(Candidate item, const Function& bounds, const std::set<uint32_t>& starts) {
        auto [pc, table, stride] = item;
        auto next = starts.upper_bound(table.table);
        auto limit = std::min(table.count ? table.count : 4096u, 4096u);
        if (next != starts.end()) {
            limit = std::min(limit, (*next - table.table) / stride);
        }
        auto before = cases.size();
        for (unsigned i = 0; i < limit; ++i) {
            auto dest = Switches::caseAddress(search.image, table, i, stride);
            if (!dest) {
                break;
            }
            if ((*dest < bounds.begin || *dest >= bounds.end) &&
                (!(table.count || next != starts.end()) || !search.image.executable(*dest))) {
                break;
            }
            cases.emplace_back(pc, *dest);
        }
        auto count = uint32_t(cases.size() - before);
        if (!count || (count < 2 && !table.count)) {
            cases.resize(before);
            return;
        }
        rememberTable(item, count);
    }
    void rememberTable(Candidate item, unsigned count) {
        auto [pc, table, stride] = item;
        tables.insert(table.table);
        if (table.count) {
            embedded.emplace_back(table.table, table.table + count * stride);
        }
        if (recovery) {
            recovery->data.push_back({table.table, table.table + count * stride, table.count != 0});
            if (table.count) {
                recovery->boundedJumps.insert(pc);
            }
        }
    }
    bool hasDispatch = false;
    void decode(const Function& f) {
        blocks.push_back(f.begin);
        auto data = search.image.bytes(f.begin, f.end - f.begin);
        Instruction ins;
        auto pc = f.begin;
        while (!data.empty() && ins.decode(data)) {
            auto next = pc + ins.op.length;
            auto dest =
                ins.op.mnemonic == ZYDIS_MNEMONIC_LEA ? ins.args[0].reg.value : ZYDIS_REGISTER_NONE;
            code.push_back({pc, instructionTarget(ins, pc, search.image.base).value_or(0),
                            ins.op.mnemonic, ins.terminal() || next == f.end, dest, ins.op.length});
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_JMP &&
                ins.args[0].type != ZYDIS_OPERAND_TYPE_IMMEDIATE) {
                hasDispatch = true;
            }
            if (ins.op.meta.category == ZYDIS_CATEGORY_RET ||
                ins.op.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
                if (next < f.end) {
                    after.push_back(next);
                }
            }
            data = data.subspan(ins.op.length);
            pc = next;
        }
    }
    void findTables() {
        std::set<uint32_t> joins;
        for (const auto& step : code) {
            if (step.target && step.kind != ZYDIS_MNEMONIC_LEA &&
                step.kind != ZYDIS_MNEMONIC_CALL) {
                joins.insert(step.target);
            }
        }
        // A backward edge can enter after a comparison, bypassing its bound.
        // Keep RIP-relative bases across chained .pdata ranges, not bounds
        // across a join. An unchecked table stops outside the owning extent.
        Switches sw;
        Instruction ins;
        for (const auto& step : code) {
            if (joins.contains(step.pc)) {
                sw.newBlock = true;
            }
            if (ins.decode(search.image.bytes(step.pc, step.size))) {
                recordSwitches(ins, sw, step.pc);
            }
        }
    }
    // A table belongs to the whole function. The dispatch may be in the hot
    // range while some or all of its cases live in chained unwind ranges.
    void decodeGroup(const Function& owner, std::span<const Function> parts) {
        hasDispatch = false;
        pending.clear();
        embedded.clear();
        decode(owner);
        for (const auto& part : parts) {
            decode(part);
        }
        if (hasDispatch) {
            findTables();
        }
        std::set<uint32_t> starts;
        for (auto item : pending) {
            starts.insert(item.table.table);
        }
        for (auto item : pending) {
            resolveTable(item, owner, starts);
        }
        if (!parts.empty() && !recovery) {
            std::erase_if(cases, [&](auto item) {
                auto contains = [pc = item.second](const Function& f) {
                    return pc >= f.begin && pc < f.end;
                };
                return !contains(owner) && !std::ranges::any_of(parts, contains);
            });
            std::ranges::sort(code, {}, &Step::pc);
            std::ranges::sort(cases);
        }
    }
    void visit(const Function& source, const Step& ins) {
        auto target = ins.target;
        if (!target) {
            if (ins.kind == ZYDIS_MNEMONIC_JMP) {
                followCases(ins.pc);
            }
            return;
        }
        if (target >= source.begin && target < source.end) {
            if (ins.kind != ZYDIS_MNEMONIC_LEA && ins.kind != ZYDIS_MNEMONIC_CALL) {
                blocks.push_back(target);
            }
            return;
        }
        auto dest = containing(target);
        if (!dest || (!dest->parent && dest->begin == target)) {
            return;
        }
        auto owner = root(*dest);
        if (owner && owner != root(source)) {
            wanted[owner].insert(target);
        } else if (ins.kind != ZYDIS_MNEMONIC_LEA && ins.kind != ZYDIS_MNEMONIC_CALL) {
            blocks.push_back(target);
        }
    }
    void followCases(uint32_t pc) {
        auto next = std::ranges::lower_bound(cases, pc, {}, &std::pair<uint32_t, uint32_t>::first);
        while (next != cases.end() && next->first == pc) {
            blocks.push_back((next++)->second);
        }
    }
    void scan(const Function& f, std::span<const Function> parts) {
        code.clear();
        cases.clear();
        blocks.clear();
        after.clear();
        decodeGroup(f, parts);
        while (!blocks.empty()) {
            auto pc = blocks.back();
            blocks.pop_back();
            auto ins = std::ranges::lower_bound(code, pc, {}, &Step::pc);
            if (ins == code.end() || ins->pc != pc) {
                continue;
            }
            while (ins != code.end() && !ins->reached) {
                ins->reached = true;
                visit(f, *ins);
                if (ins->terminal) {
                    break;
                }
                ++ins;
            }
        }
        orphans(f);
    }
    void orphans(const Function& f) {
        for (auto pc : after) {
            if (std::ranges::any_of(
                    embedded, [pc](auto span) { return span.first <= pc && pc < span.second; })) {
                continue;
            }
            auto ins = std::ranges::lower_bound(code, pc, {}, &Step::pc);
            if (ins != code.end() && !ins->reached && ins->pc == pc &&
                ins->kind != ZYDIS_MNEMONIC_NOP && ins->kind != ZYDIS_MNEMONIC_INT3) {
                wanted[root(f)].insert(pc);
            }
        }
    }
    void includeRuntime(std::span<const uint32_t> extra) {
        for (auto pc : extra) {
            auto dest = containing(pc);
            if (dest && (dest->parent || pc != dest->begin)) {
                wanted[root(*dest)].insert(pc);
                tables.erase(pc);
            }
        }
    }
    bool accepted(uint32_t pc) const {
        auto dest = containing(pc);
        return dest && !tables.contains(pc) && search.boundary(*dest, pc);
    }
};
} // namespace
std::vector<uint32_t> landingPads(const Image& image, const Function& owner) {
    ExceptionTargets handlers{image, owner};
    handlers.checkPads = true;
    handlers.parse();
    auto& pads = handlers.pads;
    std::ranges::sort(pads);
    pads.erase(std::ranges::unique(pads).begin(), pads.end());
    return std::move(pads);
}
RecoveryTargets recoveryTargets(const Image& image, const Function& owner,
                                std::span<const Function> parts) {
    RecoveryTargets result;
    result.continuations = landingPads(image, owner);
    InteriorSearch scan{{image, {}, {}, {}}, {}, {}, {}, {}, {}, {}, {}};
    scan.recovery = &result;
    scan.decodeGroup(owner, parts);
    for (auto [pc, target] : scan.cases) {
        result.cases[pc].push_back(target);
    }
    return result;
}
InnerEntries innerEntries(const Image& image, std::span<const Function> functions,
                          std::span<const uint32_t> extra) {
    InteriorSearch scan{{image, {}, {}, {}}, functions, {}, {}, {}, {}, {}, {}};
    std::map<uint32_t, std::vector<Function>> parts;
    for (auto& f : functions) {
        if (f.parent) {
            parts[scan.root(f)].push_back(f);
        }
    }
    for (auto& f : functions) {
        if (f.parent) {
            continue;
        }
        auto it = parts.find(f.begin);
        scan.scan(f, it == parts.end() ? std::span<const Function>{}
                                       : std::span<const Function>(it->second));
    }
    scan.includeRuntime(extra);
    for (auto& [owner, entries] : scan.wanted) {
        auto f = scan.containing(owner);
        if (f && ExceptionTargets{image, *f}.hasPad()) {
            entries.clear();
        }
        std::erase_if(entries, [&](auto pc) { return !scan.accepted(pc); });
    }
    std::erase_if(scan.wanted, [](auto& pair) { return !pair.first || pair.second.empty(); });
    return std::move(scan.wanted);
}
bool Instruction::decode(xbox::Bytes data) {
    return ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder(), data.data(), data.size(), &op, args));
}
uint32_t Instruction::target(uint32_t pc) const {
    return instructionTarget(*this, pc, 0).value_or(0);
}
bool Instruction::terminal() const {
    return op.meta.category == ZYDIS_CATEGORY_RET || op.meta.category == ZYDIS_CATEGORY_UNCOND_BR ||
           op.mnemonic == ZYDIS_MNEMONIC_INT3 || op.mnemonic == ZYDIS_MNEMONIC_UD2;
}
// Include even cases after an indirect jump. This audit is intentionally linear:
// a bad byte in an extent must not hide a later call to an unregistered leaf.
std::vector<uint32_t> sweep(const Image& image, uint32_t begin, uint32_t end) {
    auto bytes = codeBytes(image, begin, end);
    std::vector<uint32_t> result;
    Instruction ins;
    while (!bytes.empty()) {
        if (!ins.decode(bytes)) {
            bytes = bytes.subspan(1);
            ++begin;
            continue;
        }
        auto target = instructionTarget(ins, begin, image.base);
        if (target && (ins.op.mnemonic != ZYDIS_MNEMONIC_LEA || image.executable(*target))) {
            result.push_back(*target);
        }
        bytes = bytes.subspan(ins.op.length);
        begin += ins.op.length;
    }
    return result;
}
EscapingTargets escapingTargets(const Image& image, std::span<const Function> functions) {
    std::vector<Function> sorted(functions.begin(), functions.end());
    std::ranges::stable_sort(sorted, {}, &Function::begin);
    EscapingTargets result;
    for (const auto& f : sorted) {
        for (auto target : sweep(image, f.begin, f.end)) {
            if (!image.executable(target) || (target >= f.begin && target < f.end) ||
                std::ranges::binary_search(sorted, target, {}, &Function::begin)) {
                continue;
            }
            (covering(sorted, target) ? result.interior : result.uncovered).insert(target);
        }
    }
    return result;
}
std::vector<uint32_t> paddingStarts(const Image& image, std::span<const Function> extents) {
    Search search{image, {}, {}, {}};
    for (size_t i = 0; i < extents.size(); ++i) {
        const auto p = extents[i].end;
        if (image.executable(p)) {
            const auto next = i + 1 < extents.size() ? extents[i + 1].begin : UINT32_MAX;
            search.pad(p, std::min(next, sectionEnd(image, p)));
        }
    }
    return std::move(search.pending);
}
std::vector<Function> discoverSeeds(const Image& image, std::span<const uint32_t> extra) {
    Search search{image, {}, {}, {}};
    search.seeds(extra);
    search.follow();
    return std::move(search.found);
}
std::vector<Function> discover(const Image& image, std::span<const uint32_t> extra) {
    Search search{image, {}, {}, {}};
    search.seeds(extra);
    search.close();
    search.pending = paddingStarts(image, search.found);
    if (!search.pending.empty()) {
        search.close();
    }
    return std::move(search.found);
}
} // namespace martini::cpu
