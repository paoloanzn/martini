#include "shader_translation/register_values.hpp"

#include <algorithm>
#include <bitset>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
namespace martini::shader {
namespace {
using Set = std::bitset<registerCount>;
using Bindings = std::vector<Binding>;
using Name = std::string_view;
constexpr Register exec = 126, vcc = 106, m0 = 124;
bool matches(Name name, std::initializer_list<Name> list) {
    return std::ranges::find(list, name) != list.end();
}
bool dropped(Name name) {
    return matches(name,
                   {"s_nop", "s_waitcnt", "s_waitcnt_vscnt", "s_waitcnt_vmcnt", "s_waitcnt_expcnt",
                    "s_waitcnt_lgkmcnt", "s_waitcnt_depctr", "s_wait_idle", "s_inst_prefetch",
                    "s_clause", "s_setprio", "s_sleep", "s_ttracedata", "s_ttracedata_imm",
                    "s_incperflevel", "s_decperflevel", "v_nop", "v_pipeflush", "v_clrexcp"});
}
bool setsCondition(Name name) {
    return matches(name,
                   {"saveexec", "wrexec", "add",  "sub",   "addc",    "subb",     "min",   "max",
                    "and",      "or",     "xor",  "andn2", "orn2",    "nand",     "nor",   "xnor",
                    "lshl",     "lshr",   "ashr", "bfe",   "absdiff", "lshl1",    "lshl2", "lshl3",
                    "lshl4",    "not",    "wqm",  "bcnt0", "bcnt1",   "quadmask", "abs"});
}
struct Effects {
    Name name;
    Encoding enc;
    unsigned lanes, vgprs;
    std::optional<unsigned> relativeLimit;
    Bindings& reads;
    Bindings& writes;
    [[noreturn]] void unsupported() const {
        throw Error(std::string(name));
    }
    static void range(Bindings& out, unsigned start, unsigned count, unsigned limit) {
        if (start + count > limit) {
            throw Error("register range out of bounds");
        }
        for (unsigned i = 0; i < count; ++i) {
            out.push_back({Register(start + i)});
        }
    }
    void mask(Bindings& out, Register start) const {
        range(out, start, lanes, 128);
    }
    void regs(Bindings& out, Operand op) const {
        switch (op.kind) {
        case Operand::scalar:
            if (op.value != 125) {
                range(out, op.value, op.words, 128);
            }
            break;
        case Operand::vector:
            range(out, op.value + firstVector, op.words, registerCount);
            break;
        case Operand::constant:
            if (op.value == 251) {
                mask(out, vcc);
            } else if (op.value == 252) {
                mask(out, exec);
            } else if (op.value == 253) {
                out.push_back({condition});
            } else if (op.value == 254) {
                out.push_back({m0});
            }
            break;
        default:
            break;
        }
    }
    void indexed(Bindings& out, Operand op) const {
        if (op.kind != Operand::vector || op.value >= vgprs) {
            throw Error("relative VGPR base outside the program's VGPRs");
        }
        auto count = std::min(vgprs - op.value, relativeLimit.value_or(255) + 1);
        range(out, op.value + firstVector, count, registerCount);
    }
    bool setsCarry() const {
        if (enc == Encoding::sopc) {
            return true;
        }
        if (enc == Encoding::sopk) {
            return name.starts_with("s_cmpk_") || name == "s_addk_i32";
        }
        auto rest = name.substr(2);
        return name.contains("saveexec") || name.contains("wrexec") ||
               setsCondition(rest.substr(0, rest.find('_')));
    }
    void flow() const {
        if (matches(name, {"s_cbranch_scc0", "s_cbranch_scc1"})) {
            reads.push_back({condition});
        } else if (matches(name, {"s_cbranch_vccz", "s_cbranch_vccnz"})) {
            mask(reads, vcc);
        } else if (matches(name, {"s_cbranch_execz", "s_cbranch_execnz"})) {
            mask(reads, exec);
        } else if (matches(name, {"s_sendmsg", "s_sendmsghalt"})) {
            reads.push_back({m0});
        } else if (!matches(name, {"s_endpgm", "s_endpgm_saved", "s_endpgm_ordered_ps_done",
                                   "s_code_end", "s_branch", "s_barrier", "s_icache_inv",
                                   "s_wakeup", "s_round_mode", "s_denorm_mode"})) {
            unsupported();
        }
    }
    void operator()(const ScalarAlu& f) const {
        if (enc == Encoding::sopp) {
            flow();
            return;
        }
        if (name.starts_with("s_movrel") || name.starts_with("s_subvector_loop") ||
            matches(name, {"s_call_b64", "s_rfe_b64"})) {
            unsupported();
        }
        for (auto op : f.src) {
            regs(reads, op);
        }
        regs(writes, f.dst);
        if (name.starts_with("s_bitset") || name.starts_with("s_cmov") ||
            matches(name, {"s_addk_i32", "s_mulk_i32"})) {
            regs(reads, f.dst);
        }
        if (matches(name, {"s_addc_u32", "s_subb_u32", "s_cmovk_i32"}) ||
            name.starts_with("s_cselect_") || name.starts_with("s_cmov_")) {
            reads.push_back({condition});
        }
        if (name.contains("saveexec") || name.contains("wrexec")) {
            mask(reads, exec);
            mask(writes, exec);
        }
        if (setsCarry()) {
            writes.push_back({condition});
        }
    }
    void operator()(const ScalarLoad& f) const {
        if (matches(name, {"s_gl1_inv", "s_dcache_inv", "s_dcache_wb"})) {
            return;
        }
        if (!f.data) {
            unsupported();
        }
        if (matches(name, {"s_memtime", "s_memrealtime", "s_get_waveid_in_workgroup"})) {
            regs(writes, f.data);
            return;
        }
        if (!name.contains("_load_") && !name.contains("_store_")) {
            unsupported();
        }
        regs(reads, f.base);
        regs(reads, f.soffset);
        regs(name.contains("_load_") ? writes : reads, f.data);
    }
    void operator()(const VectorAlu& f) const {
        bool both = matches(name, {"v_movrelsd_b32", "v_movrelsd_2_b32", "v_swaprel_b32"});
        bool from = both || name == "v_movrels_b32", to = both || name == "v_movreld_b32";
        if (from) {
            indexed(reads, f.src[0]);
        } else {
            regs(reads, f.src[0]);
        }
        regs(reads, f.src[1]);
        regs(reads, f.src[2]);
        if (name.starts_with("v_cmpx")) {
            mask(writes, exec);
        } else if (to) {
            indexed(writes, f.dst);
        } else {
            regs(writes, f.dst);
        }
        regs(writes, f.carry);
        if (name == "v_swap_b32") {
            regs(writes, f.src[0]);
            regs(reads, f.dst);
        } else if (name == "v_swaprel_b32") {
            indexed(writes, f.src[0]);
            indexed(reads, f.dst);
        }
        if (name.starts_with("v_interp_") || from || to) {
            reads.push_back({m0});
        }
    }
    void operator()(const Interpolate& f) const {
        regs(reads, f.src);
        reads.push_back({m0});
        regs(writes, f.dst);
    }
    void operator()(const DataShare& f) const {
        regs(reads, f.addr);
        for (auto d : f.data) {
            regs(reads, d);
        }
        regs(writes, f.dst);
        if (f.gds || name.starts_with("ds_gws") || name.contains("addtid") ||
            matches(name, {"ds_ordered_count", "ds_append", "ds_consume"})) {
            reads.push_back({m0});
        }
    }
    void atomic(Operand data, Cache cache) const {
        regs(reads, data);
        if (cache.glc) {
            if (name.contains("cmpswap")) {
                data.words /= 2;
            }
            regs(writes, data);
        }
    }
    void operator()(const BufferAccess& f) const {
        if (f.offen || f.idxen) {
            regs(reads, f.addr);
        }
        regs(reads, f.resource);
        regs(reads, f.soffset);
        if (f.lds) {
            reads.push_back({m0});
        }
        if (!f.data) {
            return;
        }
        if (name.contains("_load_")) {
            if (!f.lds) {
                regs(writes, f.data);
            }
        } else if (name.contains("_store_")) {
            regs(reads, f.data);
        } else if (name.contains("_atomic_")) {
            atomic(f.data, f.cache);
        } else {
            unsupported();
        }
    }
    void operator()(const ImageAccess& f) const {
        for (auto op : f.addr) {
            regs(reads, op);
        }
        regs(reads, f.resource);
        regs(reads, f.sampler);
        if (name.contains("_store")) {
            regs(reads, f.data);
        } else if (name.contains("_atomic_")) {
            atomic(f.data, f.cache);
        } else {
            regs(writes, f.data);
        }
    }
    void operator()(const FlatAccess& f) const {
        regs(reads, f.addr);
        regs(reads, f.data);
        regs(reads, f.saddr);
        regs(writes, f.dst);
    }
    void operator()(const Export& f) const {
        for (auto op : f.src) {
            regs(reads, op);
        }
    }
    void apply(const Fields& f) const {
        std::visit(*this, f);
        if (!std::holds_alternative<ScalarAlu>(f) && !std::holds_alternative<ScalarLoad>(f)) {
            mask(reads, exec);
            // Disabled lanes retain their old values. An apparent overwrite
            // is therefore also a use of the vector's previous definition.
            for (auto dest : writes) {
                if (dest.reg >= firstVector) {
                    reads.push_back(dest);
                }
            }
        }
        Set seen;
        std::erase_if(reads, [&](Binding item) {
            bool duplicate = seen.test(item.reg);
            seen.set(item.reg);
            return duplicate;
        });
    }
};
void record(RegisterValues& program, Bytes code, std::span<const Instruction> instructions,
            const RelativeLimits& limits) {
    program.bodies.resize(program.flow.blocks.size());
    for (size_t id = 0; id < program.bodies.size(); ++id) {
        const auto& block = program.flow.blocks[id];
        auto& operations = program.bodies[id].operations;
        operations.reserve(block.last - block.first);
        for (auto ins : instructions.subspan(block.first, block.last - block.first)) {
            if (dropped(ins.name())) {
                continue;
            }
            auto& op = operations.emplace_back(
                Operation{ins, operands(ins, code, program.wave64), {}, {}});
            Effects effects{
                ins.name(), ins.encoding, 1u + program.wave64, program.vectorRegisters, {},
                op.reads,   op.writes};
            auto at = limits.find(ins.offset);
            if (at != limits.end()) {
                effects.relativeLimit = at->second;
            }
            effects.apply(op.fields);
        }
    }
}
struct Live {
    Set uses, defs, in, out;
};
Live localUse(const Body& body) {
    Live result{};
    for (auto& op : body.operations) {
        for (auto read : op.reads) {
            if (!result.defs[read.reg]) {
                result.uses.set(read.reg);
            }
        }
        for (auto write : op.writes) {
            result.defs.set(write.reg);
        }
    }
    return result;
}
std::vector<Live> liveness(const RegisterValues& program) {
    std::vector<Live> result;
    result.reserve(program.bodies.size());
    for (auto& body : program.bodies) {
        result.push_back(localUse(body));
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t id : program.flow.order | std::views::reverse) {
            auto& live = result[id];
            Set out;
            for (auto s : program.flow.blocks[id].successors()) {
                out |= result[s].in;
            }
            auto in = live.uses | (out & ~live.defs);
            if (in != live.in) {
                changed = true;
                live.in = in;
            }
            live.out = out;
        }
    }
    return result;
}
Value lookup(const Bindings& bindings, Register reg) {
    auto found = std::ranges::lower_bound(bindings, reg, {}, &Binding::reg);
    if (found == bindings.end() || found->reg != reg) {
        throw Error("missing live register");
    }
    return found->value;
}
struct Numbering {
    RegisterValues& program;
    std::vector<Bindings> outputs;
    Value next = 0;
    Value incoming(Register reg, size_t block) {
        const auto& preds = program.flow.blocks[block].predecessors;
        if (preds.size() == 1) {
            return lookup(outputs[preds[0]], reg);
        }
        Binding binding{reg, next++};
        if (preds.empty()) {
            program.inputs.push_back(binding);
        } else {
            program.bodies[block].merges.push_back({binding, {}});
        }
        return binding.value;
    }
    void number(size_t block, const Live& live) {
        std::array<Value, registerCount> current{};
        for (Register r = 0; r < registerCount; r++) {
            if (live.in[r]) {
                current[r] = incoming(r, block);
            }
        }
        for (auto& op : program.bodies[block].operations) {
            for (auto& read : op.reads) {
                read.value = current[read.reg];
            }
            for (auto& write : op.writes) {
                current[write.reg] = write.value = next++;
            }
        }
        auto& out = outputs[block];
        out.reserve(live.out.count());
        for (Register r = 0; r < registerCount; r++) {
            if (live.out[r]) {
                out.push_back({r, current[r]});
            }
        }
    }
    Value assign() {
        auto live = liveness(program);
        outputs.resize(live.size());
        for (auto id : program.flow.order) {
            number(id, live[id]);
        }
        for (size_t id = 0; id < live.size(); ++id) {
            for (auto& merge : program.bodies[id].merges) {
                for (auto p : program.flow.blocks[id].predecessors) {
                    merge.arguments.push_back(lookup(outputs[p], merge.result.reg));
                }
            }
        }
        return next;
    }
};
struct Aliases {
    std::vector<Value> roots;
    Value resolve(Value id) {
        while (roots[id] != id) {
            roots[id] = roots[roots[id]];
            id = roots[id];
        }
        return id;
    }
    bool trivial(const Merge& merge) {
        Value only = UINT32_MAX;
        for (auto argument : merge.arguments) {
            auto v = resolve(argument);
            if (v == merge.result.value || v == only) {
                continue;
            }
            if (only != UINT32_MAX) {
                return false;
            }
            only = v;
        }
        if (only == UINT32_MAX) {
            return false;
        }
        roots[merge.result.value] = only;
        return true;
    }
    void substitute(Body& body) {
        for (auto& merge : body.merges) {
            for (auto& arg : merge.arguments) {
                arg = resolve(arg);
            }
        }
        for (auto& op : body.operations) {
            for (auto& read : op.reads) {
                read.value = resolve(read.value);
            }
        }
    }
    void simplify(std::vector<Body>& bodies, Value count) {
        roots.resize(count);
        std::iota(roots.begin(), roots.end(), 0u);
        bool changed = true;
        while (changed) {
            changed = false;
            for (auto& body : bodies) {
                changed |=
                    std::erase_if(body.merges, [this](auto& merge) { return trivial(merge); }) > 0;
            }
        }
        for (auto& body : bodies) {
            substitute(body);
        }
    }
};
} // namespace
RegisterValues buildValues(Bytes code, bool wave64, unsigned vectorRegisters,
                           const RelativeLimits& limits) {
    const auto instructions = decode(code);
    RegisterValues result{controlFlow(instructions), {}, {}, wave64, vectorRegisters};
    record(result, code, instructions, limits);
    auto count = Numbering{result, {}}.assign();
    Aliases{}.simplify(result.bodies, count);
    return result;
}
} // namespace martini::shader
