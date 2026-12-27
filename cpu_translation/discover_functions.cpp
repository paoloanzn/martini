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
    if (!s || !s->executable()) {
        return start;
    }
    return s->rva + std::min(s->virtualSize, s->fileSize);
}
bool plausible(const Image& image, uint32_t target) {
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
    std::array<unsigned, 17> bounds{};
    std::set<uint32_t>* tables = nullptr;
    int compared = 16;
    uint32_t immediate = 0;
    void checkBound(const Instruction& ins) {
        if (compared != 16) {
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_JNBE) {
                bounds[compared] = immediate + 1;
            }
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_JNB) {
                bounds[compared] = immediate;
            }
            compared = 16;
        }
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_CMP &&
            ins.args[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
            ins.args[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            compared = general(ins.args[0].reg.value);
            immediate = ins.args[1].imm.value.u;
        }
    }
    void track(const Instruction& ins, uint32_t pc) {
        checkBound(ins);
        if (ins.op.operand_count_visible < 2 || ins.args[0].type != ZYDIS_OPERAND_TYPE_REGISTER) {
            return;
        }
        const auto dest = general(ins.args[0].reg.value);
        if (dest == 16) {
            return;
        }
        const auto& src = ins.args[1];
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_LEA && src.mem.base == ZYDIS_REGISTER_RIP) {
            bases[dest] = uint64_t(ins.target(pc)) + 1;
            registers[dest] = {};
            return;
        }
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_ADD && src.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            add(dest, general(src.reg.value));
            return;
        }
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_MOVSXD || ins.op.mnemonic == ZYDIS_MNEMONIC_MOV) {
            load(dest, src);
            bounds[dest] =
                src.type == ZYDIS_OPERAND_TYPE_REGISTER ? bounds[general(src.reg.value)] : 0;
        }
    }
    void load(int dest, const ZydisDecodedOperand& src) {
        if (src.type == ZYDIS_OPERAND_TYPE_MEMORY && src.mem.scale == 4) {
            auto base = bases[general(src.mem.base)];
            if (base) {
                registers[dest] = {uint32_t(base - 1 + src.mem.disp.value), uint32_t(base - 1),
                                   true, false, bounds[general(src.mem.index)]};
                return;
            }
        }
        registers[dest] = {};
    }
    void add(int dest, int src) {
        if (registers[dest].loaded && bases[src]) {
            registers[dest].base = bases[src] - 1;
            registers[dest].relative = true;
        } else if (registers[src].loaded && bases[dest]) {
            registers[dest] = registers[src];
            registers[dest].base = bases[dest] - 1;
            registers[dest].relative = true;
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
                if (tables) {
                    tables->insert(table.table);
                }
                enumerate(image, table, start, limit, 4, report);
            }
        } else if (operand.type == ZYDIS_OPERAND_TYPE_MEMORY && operand.mem.scale == 8) {
            auto base = bases[general(operand.mem.base)];
            if (base) {
                if (tables) {
                    tables->insert(uint32_t(base - 1 + operand.mem.disp.value));
                }
                enumerate(image, {uint32_t(base - 1 + operand.mem.disp.value)}, start, limit, 8,
                          report);
            }
        }
    }
    template <class Report>
    static void enumerate(const Image& image, JumpTable table, uint32_t start, uint32_t limit,
                          unsigned stride, Report report) {
        uint32_t first = 0;
        const auto count = table.count && table.count < 4096 ? table.count : 4096;
        for (unsigned i = 0; i < count; ++i) {
            auto data = image.bytes(table.table + stride * i, stride);
            if (data.empty()) {
                break;
            }
            uint64_t value = 0;
            std::memcpy(&value, data.data(), stride);
            auto target = stride == 8 ? value - image.base : uint32_t(table.base + value);
            if (target < start || target >= limit) {
                break;
            }
            if (i == 0 && count > 1) {
                first = target;
                continue;
            }
            if (i == 1) {
                report(first);
            }
            report(uint32_t(target));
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
    void add(uint32_t target) {
        if (plausible(image, target)) {
            pending.push_back(target);
        }
    }
    void handlers(const Function& f) {
        if (!f.unwind || f.parent) {
            return;
        }
        auto unwind = f.unwind & ~1u;
        auto header = image.bytes(unwind, 4);
        if (header.empty() || !(header[0] & 24)) {
            return;
        }
        const auto at = unwind + 4 + ((header[2] + 1) & ~1) * 2;
        auto descriptor = image.bytes(at, 8);
        if (descriptor.empty()) {
            return;
        }
        uint32_t handler, count;
        std::memcpy(&handler, descriptor.data(), 4);
        std::memcpy(&count, descriptor.data() + 4, 4);
        add(handler);
        scopes(at, count);
    }
    void scopes(uint32_t at, uint32_t count) {
        if (!count || count > 512) {
            return;
        }
        auto scopes = image.bytes(at + 8, count * 16);
        if (scopes.empty()) {
            return;
        }
        std::vector<uint32_t> filters;
        for (unsigned i = 0; i < count; ++i) {
            std::array<uint32_t, 4> scope;
            std::memcpy(scope.data(), scopes.data() + i * 16, 16);
            if (scope[0] >= scope[1] || !image.executable(scope[0])) {
                return;
            }
            if (scope[2] > 1) {
                filters.push_back(scope[2]);
            }
        }
        for (auto filter : filters) {
            add(filter);
        }
    }
    void seeds() {
        add(image.entry);
        for (const auto& item : image.exports) {
            add(item.rva);
        }
        for (auto cb : image.callbacks) {
            add(cb);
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
        auto bytes = image.bytes(start, limit - start);
        Instruction ins;
        uint32_t end = start, reach = std::max(start, minimum);
        bool clean = true;
        while (!bytes.empty() && ins.decode(bytes)) {
            auto target = ins.target(end);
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
            if (ins.terminal() && end > reach) {
                return {end, clean && ins.op.mnemonic != ZYDIS_MNEMONIC_UD2};
            }
        }
        return {end, false};
    }
    uint32_t extended(uint32_t start, uint32_t limit) {
        auto end = walk(start, limit, false).end;
        if (end >= limit) {
            return end;
        }
        auto bytes = image.bytes(start, limit - start);
        Switches switches;
        Instruction ins;
        auto pc = start, reach = start;
        while (pc < end && ins.decode(bytes)) {
            switches.track(ins, pc);
            switches.targets(image, ins, start, limit,
                             [&](uint32_t t) { reach = std::max(reach, t + 1); });
            pc += ins.op.length;
            bytes = bytes.subspan(ins.op.length);
            if (pc == end && reach > end) {
                end = walk(start, limit, false, reach).end;
            }
        }
        return end;
    }
    uint32_t limit(uint32_t start) const {
        auto next = starts.upper_bound(start);
        return std::min(sectionEnd(image, start), next == starts.end() ? UINT32_MAX : *next);
    }
    bool known(uint32_t target) const {
        auto next = std::ranges::upper_bound(image.functions, target, {}, &Function::begin);
        return next != image.functions.begin() && target < std::prev(next)->end;
    }
    void follow() {
        while (!pending.empty()) {
            const auto t = pending.back();
            pending.pop_back();
            if (known(t) || !starts.insert(t).second) {
                continue;
            }
            walk(t, limit(t), true);
        }
        found = image.functions;
        for (auto t : starts) {
            if (known(t)) {
                continue;
            }
            auto end = extended(t, limit(t));
            if (end > t) {
                found.push_back({t, end});
            }
        }
        std::ranges::sort(found, {}, &Function::begin);
        auto duplicate = std::ranges::unique(found, {}, &Function::begin);
        found.erase(duplicate.begin(), duplicate.end());
    }
    bool covered(uint32_t target) const {
        auto next = std::ranges::upper_bound(found, target, {}, &Function::begin);
        return next != found.begin() && target < std::prev(next)->end;
    }
    // A return or tailcall ends the initial walk. Follow control flow inside the
    // final extent to recover targets in blocks reached through switch tables.
    void collectBlocks(const Function& f, std::vector<uint8_t>& seen, std::vector<uint32_t>& blocks,
                       auto&& visit, std::set<uint32_t>* tables = nullptr) {
        seen.assign(f.end - f.begin, 0);
        blocks.push_back(f.begin);
        Switches switches;
        switches.tables = tables;
        Instruction ins;
        while (!blocks.empty()) {
            auto pc = blocks.back();
            blocks.pop_back();
            auto data = image.bytes(pc, f.end - pc);
            while (pc < f.end && !seen[pc - f.begin] && ins.decode(data)) {
                seen[pc - f.begin] = 1;
                visit(pc, ins);
                switches.track(ins, pc);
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
        } else if (image.executable(target) && !covered(target) && !starts.contains(target) &&
                   boundary(f, pc)) {
            add(target);
        }
    }
    void close() {
        std::vector<uint8_t> seen;
        std::vector<uint32_t> blocks;
        do {
            follow();
            for (const auto& function : found) {
                collectBlocks(function, seen, blocks, [&](uint32_t pc, const Instruction& ins) {
                    if (auto t = ins.target(pc)) {
                        edge(function, pc, t, ins.op.mnemonic, blocks);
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
            if (p % 16 || !plausible(image, p)) {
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
    void padding() {
        for (size_t i = 0; i < found.size(); ++i) {
            const auto p = found[i].end;
            const auto next = i + 1 < found.size() ? found[i + 1].begin : UINT32_MAX;
            pad(p, std::min(next, sectionEnd(image, p)));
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
    bool inside(uint32_t pc) const {
        return pc >= f.begin && pc < f.end;
    }
    bool scopes(HandlerReader cursor, uint32_t count) const {
        bool pad = false;
        for (unsigned i = 0; i < count; ++i) {
            auto begin = cursor.take();
            auto end = cursor.take();
            cursor.take();
            auto target = cursor.take();
            if (!cursor.valid || begin >= end || !image.executable(begin)) {
                return false;
            }
            pad |= inside(target);
        }
        return pad;
    }
    bool funclet(uint32_t pc) const {
        if (inside(pc) || !image.executable(pc)) {
            return false;
        }
        auto code = image.bytes(pc, 1024);
        Instruction ins;
        while (!code.empty() && ins.decode(code) && ins.op.mnemonic != ZYDIS_MNEMONIC_INT3) {
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_LEA && inside(ins.target(pc))) {
                return true;
            }
            pc += ins.op.length;
            code = code.subspan(ins.op.length);
        }
        return false;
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
    bool handlers(HandlerReader h) const {
        auto n = h.packed();
        if (n > 256) {
            return false;
        }
        for (unsigned i = 0; i < n; ++i) {
            auto flags = h.take(1);
            fields(h, flags);
            if (funclet(h.take())) {
                return true;
            }
            for (unsigned k = 0; k < ((flags >> 4) & 3); ++k) {
                auto pc = (flags & 8) ? f.begin + h.packed() : h.take();
                if (h.valid && inside(pc)) {
                    return true;
                }
            }
        }
        return false;
    }
    bool compressed(HandlerReader info) const {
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
            if (handlers({image, addr})) {
                return true;
            }
        }
        return false;
    }
    bool classic(HandlerReader info) const {
        auto magic = info.take() & 0x1fffffff;
        if (magic < 0x19930520 || magic > 0x19930522) {
            return false;
        }
        info.take();
        info.take();
        auto count = info.take();
        auto map = info.take();
        if (count > 1024) {
            return false;
        }
        for (unsigned i = 0; i < count; ++i) {
            HandlerReader tries{image, uint64_t(map) + 20 * i + 12};
            auto n = tries.take();
            auto base = tries.take();
            if (!tries.valid || n > 256) {
                return false;
            }
            for (unsigned k = 0; k < n; ++k) {
                HandlerReader at{image, uint64_t(base) + 20 * k + 12};
                if (funclet(at.take())) {
                    return true;
                }
            }
        }
        return false;
    }
    bool hasPad() const {
        if (f.parent || !f.unwind) {
            return false;
        }
        auto base = f.unwind & ~1u;
        auto bytes = image.bytes(base, 4);
        if (bytes.empty() || !(bytes[0] & 24)) {
            return false;
        }
        HandlerReader data{image, uint64_t(base) + 4 + 2 * ((bytes[2] + 1) & ~1)};
        auto handler = data.take();
        auto info = data.take();
        if (!data.valid || !info) {
            return false;
        }
        if (info <= 512) {
            return scopes(data, info);
        }
        HandlerReader thunk{image, handler};
        if (thunk.take(2) == 0x25ff) {
            auto slot = handler + 6 + thunk.take();
            for (auto& imp : image.imports) {
                if (imp.slot == slot && (imp.name.contains("CxxFrameHandler4") ||
                                         imp.name.contains("GSHandlerCheck_EH4"))) {
                    return compressed({image, info});
                }
            }
        }
        return classic({image, info});
    }
};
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
        bool reached = false;
    };
    std::vector<Step> code;
    std::vector<std::pair<uint32_t, uint32_t>> cases;
    void absoluteTables(const Function& f, const Instruction& ins, uint32_t pc) {
        std::set<uint32_t> unique;
        auto base = ins.args[0].mem.base;
        for (auto& step : code) {
            if (step.kind != ZYDIS_MNEMONIC_LEA || step.dest != base || !step.target) {
                continue;
            }
            auto address = uint32_t(step.target + ins.args[0].mem.disp.value);
            if (!unique.insert(address).second) {
                continue;
            }
            auto before = cases.size();
            Switches::enumerate(search.image, {address}, f.begin, f.end, 8,
                                [&](uint32_t label) { cases.emplace_back(pc, label); });
            if (cases.size() > before) {
                tables.insert(address);
            }
        }
    }
    static void invalidateBounds(Switches& sw, const Instruction& ins) {
        if (ins.terminal() || ins.op.mnemonic == ZYDIS_MNEMONIC_CALL) {
            sw.bounds = {};
            return;
        }
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_MOV || ins.op.mnemonic == ZYDIS_MNEMONIC_MOVSXD) {
            return;
        }
        for (unsigned i = 0; i < ins.op.operand_count; ++i) {
            auto& operand = ins.args[i];
            if (operand.type == ZYDIS_OPERAND_TYPE_REGISTER &&
                (operand.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE)) {
                sw.bounds[general(operand.reg.value)] = 0;
            }
        }
    }
    void recordSwitches(const Function& f, const Instruction& ins, Switches& sw, uint32_t pc) {
        sw.track(ins, pc);
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_JMP &&
            ins.args[0].type == ZYDIS_OPERAND_TYPE_MEMORY && ins.args[0].mem.scale == 8) {
            absoluteTables(f, ins, pc);
            return;
        }
        sw.targets(search.image, ins, f.begin, f.end,
                   [&](uint32_t label) { cases.emplace_back(pc, label); });
    }
    void decode(const Function& f) {
        blocks.push_back(f.begin);
        auto data = search.image.bytes(f.begin, f.end - f.begin);
        Instruction ins;
        Switches sw;
        sw.tables = &tables;
        auto pc = f.begin;
        while (!data.empty() && ins.decode(data)) {
            auto next = pc + ins.op.length;
            auto dest =
                ins.op.mnemonic == ZYDIS_MNEMONIC_LEA ? ins.args[0].reg.value : ZYDIS_REGISTER_NONE;
            code.push_back(
                {pc, ins.target(pc), ins.op.mnemonic, ins.terminal() || next == f.end, dest});
            recordSwitches(f, ins, sw, pc);
            invalidateBounds(sw, ins);
            if (ins.op.meta.category == ZYDIS_CATEGORY_RET ||
                ins.op.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
                if (next < f.end) {
                    after.push_back(next);
                }
            }
            if (ins.terminal()) {
                sw.registers = {};
            }
            data = data.subspan(ins.op.length);
            pc = next;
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
        decode(f);
        if (!parts.empty()) {
            for (auto& part : parts) {
                decode(part);
            }
            std::ranges::sort(code, {}, &Step::pc);
            std::ranges::sort(cases);
        }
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
            auto ins = std::ranges::lower_bound(code, pc, {}, &Step::pc);
            if (ins != code.end() && !ins->reached && ins->pc == pc &&
                ins->kind != ZYDIS_MNEMONIC_NOP && ins->kind != ZYDIS_MNEMONIC_INT3) {
                wanted[root(f)].insert(pc);
            }
        }
    }
    bool accepted(uint32_t pc) const {
        auto dest = containing(pc);
        return dest && !tables.contains(pc) && search.boundary(*dest, pc);
    }
};
} // namespace
InnerEntries innerEntries(const Image& image, std::span<const Function> functions) {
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
    const auto next = pc + op.length;
    if (op.mnemonic == ZYDIS_MNEMONIC_LEA && args[1].mem.base == ZYDIS_REGISTER_RIP) {
        return next + args[1].mem.disp.value;
    }
    if (op.operand_count_visible && args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
        args[0].imm.is_relative) {
        return next + args[0].imm.value.s;
    }
    return 0;
}
bool Instruction::terminal() const {
    return op.meta.category == ZYDIS_CATEGORY_RET || op.meta.category == ZYDIS_CATEGORY_UNCOND_BR ||
           op.mnemonic == ZYDIS_MNEMONIC_INT3 || op.mnemonic == ZYDIS_MNEMONIC_UD2;
}
std::vector<Function> discover(const Image& image) {
    Search search{image, {}, {}, {}};
    search.seeds();
    search.close();
    search.padding();
    if (!search.pending.empty()) {
        search.close();
    }
    return std::move(search.found);
}
} // namespace martini::cpu
