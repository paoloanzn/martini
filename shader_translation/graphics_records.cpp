#include "register_values.hpp"

#include <algorithm>
#include <cstring>
namespace martini::shader {
namespace {
struct Wave {
    bool strong64 = false, strong32 = false, weak64 = false, weak32 = false;
    void inspect(Operand op) {
        if (op.kind == Operand::scalar) {
            strong64 |= op.value == 127;
            weak64 |= op.value == 107;
        }
    }
    void inspect(const ScalarLoad& f) {
        inspect(f.data);
        inspect(f.base);
        inspect(f.soffset);
    }
    void inspect(const VectorAlu& f) {
        inspect(f.dst);
        inspect(f.carry);
        for (auto o : f.src) {
            inspect(o);
        }
    }
    void inspect(const BufferAccess& f) {
        inspect(f.resource);
        inspect(f.soffset);
    }
    void inspect(const ImageAccess& f) {
        inspect(f.resource);
        inspect(f.sampler);
    }
    void inspect(const FlatAccess& f) {
        inspect(f.saddr);
    }
    void inspect(const auto&) {}
    static bool controls(std::string_view name, std::string_view width) {
        if (!name.ends_with(width)) {
            return false;
        }
        name.remove_suffix(width.size());
        return name.ends_with("_saveexec_") || name.ends_with("_wrexec_") || name == "s_wqm_" ||
               name == "s_quadmask_";
    }
    void scalar(std::string_view name, const ScalarAlu& f) {
        bool wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        bool narrow = name.ends_with("_b32") || name.ends_with("_u32") || name.ends_with("_i32");
        for (auto op : {f.dst, f.src[0], f.src[1]}) {
            inspect(op);
            if (op.kind != Operand::scalar) {
                continue;
            }
            strong64 |= wide && op.value == 126;
            weak64 |= wide && op.value == 106;
            weak32 |= narrow && op.value == 126;
        }
    }
    void read(const Instruction& ins, Bytes code) {
        auto name = ins.name();
        strong64 |= controls(name, "b64");
        strong32 |= controls(name, "b32");
        auto fields = operands(ins, code, false);
        if (auto* f = std::get_if<ScalarAlu>(&fields)) {
            scalar(name, *f);
        } else {
            std::visit([&](auto& f) { inspect(f); }, fields);
        }
    }
    bool wide() const {
        return strong64 || (!strong32 && (weak64 || !weak32));
    }
};
uint32_t highest(std::span<const Binding> bindings) {
    uint32_t top = 1;
    for (auto b : bindings) {
        if (b.reg >= firstVector) {
            top = std::max(top, uint32_t(b.reg - firstVector + 1));
        }
    }
    return top;
}
// A compact packet has no mesh header. Only accept shifts of the original
// group-offset input, not a value subsequently assigned to the same register.
static unsigned groupWidth(const Operation& op, Value input) {
    if (op.machine.name() != "v_lshrrev_b32" ||
        !std::ranges::contains(op.reads, input, &Binding::value)) {
        return 0;
    }
    auto& args = std::get<VectorAlu>(op.fields).src;
    if (args[1].kind != Operand::vector || args[1].value != 5) {
        return 0;
    }
    auto shift = args[0];
    return shift.kind == Operand::constant && shift.value >= 128 && shift.value <= 135
               ? 1u << (shift.value - 128)
               : 0;
}
void meshLayout(Program& program, const RegisterValues& values) {
    auto group = std::ranges::find(values.inputs, firstVector + 5, &Binding::reg);
    if (group == values.inputs.end()) {
        return;
    }
    auto& m = program.mesh;
    for (auto& body : values.bodies) {
        for (auto& op : body.operations) {
            if (!m.threads) {
                m.threads = groupWidth(op, group->value);
            }
            if (auto* ds = std::get_if<DataShare>(&op.fields); ds && !ds->gds) {
                m.localBytes = std::max(m.localBytes, 16u + ds->offset0 + 256u * ds->offset1);
            }
            if (auto* out = std::get_if<Export>(&op.fields);
                out && out->target >= 32 && out->target < 64) {
                auto row = uint8_t(out->target - 32);
                program.outputs.push_back({0, row, row, 0});
            }
        }
    }
    m.stride = m.primitives = m.vertices = m.threads;
    m.topology = 2;
}
} // namespace
Program graphicsRecord(Program::Stage stage, Bytes code) {
    Wave wave;
    for (auto& i : decode(code)) {
        wave.read(i, code);
    }
    auto values = buildValues(code, wave.wide(), 256);
    uint32_t top = 1;
    for (auto& block : values.bodies) {
        for (auto& op : block.operations) {
            top = std::max({top, highest(op.reads), highest(op.writes)});
            auto* output = std::get_if<Export>(&op.fields);
            if (stage == Program::vs && output && output->target == 20) {
                stage = Program::ms;
            }
        }
    }
    Program result{stage, wave.wide() ? 64u : 32u, (top + 3) & ~3u, 0, {code.begin(), code.end()}};
    if (stage == Program::ms) {
        meshLayout(result, values);
    }
    return result;
}
} // namespace martini::shader
