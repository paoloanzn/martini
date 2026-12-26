#include "compiler.h"
#include "integer.h"
#include <algorithm>
#include <set>

namespace native {
bool Kernel::acceptsFlow(const FlowDispatch &d, std::span<const FlowView> views) const {
    if (route != Route::Metal || flow.empty() || flow.size() != views.size() ||
        d.threads != std::array{threads, rows, 1u} || !d.verifiedDescriptors || !d.immutableInputs ||
        !d.boundedAddresses || !d.exclusiveWrites)
        return false;
    for (unsigned count : d.groups)
        if (!count || count > 65535)
            return false;
    for (size_t i = 0; i < views.size(); ++i) {
        auto &v = views[i];
        if (!v.allocation || v.bytes < flow[i].minimumBytes || (flow[i].typed && !v.identityR32Uint))
            return false;
        for (auto &previous : views.first(i))
            if (previous.allocation == v.allocation)
                return false;
    }
    return true;
}

namespace {
using std::string;
using std::string_view;
using std::to_string;
struct UnsupportedFlow {};
void check(bool valid) {
    if (!valid)
        throw UnsupportedFlow{};
}
// All values have distinct SSA names. Only definitions in reached blocks
// execute. The incoming edge tag selects phi operands in WinMac's order.
struct Flow {
    const ShaderIR &ir;
    Kernel kernel{Route::Metal};
    std::set<uint32_t> defined{};
    string declarations{}, body{};
    static string name(uint32_t value) { return "v" + to_string(value); }
    string operand(uint64_t value) const {
        if (value >> 32 == 1)
            return to_string(uint32_t(value)) + "u";
        check(value <= UINT32_MAX && defined.contains(uint32_t(value)));
        return name(uint32_t(value));
    }
    void define(uint32_t id, const string &expression) {
        check(defined.insert(id).second);
        declarations += "    uint " + name(id) + ";\n";
        body += "        " + name(id) + " = " + expression + ";\n";
    }
    void input(const Record &r, std::span<const uint32_t> roots) {
        string_view op = r.name;
        if (op == "table")
            return;
        if (op == "constant") {
            check(r.table < roots.size());
            define(r.dst[0], to_string(roots[r.table]) + "u");
            return;
        }
        check(op.starts_with("local") || op.starts_with("group"));
        string axis = op.ends_with("_y") ? ".y" : op.ends_with("_z") ? ".z" : ".x";
        define(r.dst[0], (op.starts_with("local") ? "tid" : "gid") + axis);
    }
    void memory(const Record &r, bool store, bool scalar) {
        bool typed = string_view(r.name).contains("_format_");
        check(r.width && r.width <= 4 && r.displacement % 4 == 0 && r.displacement <= UINT32_MAX - 16);
        unsigned width = typed ? 1 : r.width;
        size_t slot = 0;
        for (; slot < kernel.flow.size(); ++slot) {
            auto &b = kernel.flow[slot].binding;
            if (b.table == r.table && b.offset == r.offset)
                break;
        }
        check(slot < 31);
        if (slot == kernel.flow.size())
            kernel.flow.push_back({{r.table, r.offset, r.stride}, store, typed, 0});
        auto &view = kernel.flow[slot];
        check(view.write == store && view.binding.step == r.stride);
        view.typed |= typed;
        view.minimumBytes = std::max(view.minimumBytes, r.displacement + 4 * width);
        string address = to_string(r.displacement) + "u";
        if (!scalar)
            address += " + " + operand(r.src[0]) + " * " + to_string(r.stride) + "u";
        for (unsigned j = 0; j < width; ++j) {
            string elem = "buf" + to_string(slot) + "[((" + address + ") >> 2) + " + to_string(j) + "u]";
            if (store)
                body += "        " + elem + " = " + operand(r.src[j + 1]) + ";\n";
            else
                define(r.dst[j], elem);
        }
    }
    void emit(const Record &r) {
        string op = r.name;
        if (op.starts_with("buffer_") || op.starts_with("s_buffer_")) {
            memory(r, op.starts_with("buffer_store_"), op.starts_with("s_"));
            return;
        }
        if (op.starts_with("v_cmpx_"))
            op.erase(5, 1); // The EXEC update is represented by the graph edge.
        if (op == "s_movk_i32")
            op = "s_mov_b32";
        std::array<string, 3> args;
        check(r.width <= args.size());
        for (unsigned j = 0; j < r.width; ++j)
            args[j] = operand(r.src[j]);
        auto expr = integerExpression(op, std::span(args).first(r.width));
        check(expr.has_value());
        define(r.dst[0], *expr);
    }
    // Emit each decision at most once per block. In particular a shared
    // subgraph must not cause exponential growth of the generated source.
    string condition(unsigned root) {
        check(root < ir.conditions.size());
        std::set<unsigned> used{root};
        for (auto it = used.rbegin(); it != used.rend() && *it > 1; ++it) {
            auto &c = ir.conditions[*it];
            check(c.low < *it && c.high < *it &&
                  (c.atom == Condition::Atom::Lane || c.atom == Condition::Atom::Uniform));
            used.insert(c.low);
            used.insert(c.high);
        }
        auto label = [](unsigned n) -> string {
            return n < 2 ? (n ? "true" : "false") : "test" + to_string(n);
        };
        for (unsigned i : used) {
            if (i < 2)
                continue;
            auto &c = ir.conditions[i];
            body += "        bool " + label(i) + " = " + operand(c.argument) + " ? " + label(c.high) + " : " +
                    label(c.low) + ";\n";
        }
        return label(root);
    }
    Kernel run(std::span<const uint32_t> roots) {
        kernel.threads = ir.operations[0].width;
        kernel.rows = ir.operations[0].stride;
        std::vector<std::vector<const Record *>> records(ir.blocks.size());
        for (auto &r : std::span(ir.operations).subspan(1)) {
            if (r.block == UINT32_MAX)
                input(r, roots);
            else
                records[r.block].push_back(&r);
        }
        std::vector<size_t> pending;
        for (auto &b : ir.blocks) {
            check(!b.indirect && b.successors.size() <= 2);
            declarations += "    uint edge" + to_string(pending.size()) + " = 0u;\n";
            pending.push_back(b.predecessors.size());
        }
        body += "    edge0 = 1u;\n";
        std::vector<unsigned> order{0};
        for (size_t cursor = 0; cursor < order.size(); ++cursor) {
            unsigned id = order[cursor];
            auto &b = ir.blocks[id];
            string tag = "edge" + to_string(id);
            body += "    if (" + tag + ") {\n";
            for (auto &phi : b.joins) {
                // Ignore implicit old-register, descriptor and mask joins. A
                // subsequent operand use of any undefined value fails closed.
                if (!std::ranges::all_of(phi.incoming, [&](auto v) { return defined.contains(v); }))
                    continue;
                string expr;
                for (size_t j = 0; j < phi.incoming.size(); ++j) {
                    if (j + 1 < phi.incoming.size())
                        expr += tag + " == " + to_string(j + 1) + "u ? ";
                    expr += operand(phi.incoming[j]);
                    if (j + 1 < phi.incoming.size())
                        expr += " : ";
                }
                define(phi.result.value, expr);
            }
            for (auto *r : records[id])
                emit(*r);
            if (b.successors.size() == 2) {
                auto test = condition(b.branch);
                body += "        if (" + test + ")\n";
            }
            for (size_t j = 0; j < b.successors.size(); ++j) {
                auto next = b.successors[j];
                check(next < pending.size() && pending[next]);
                auto &preds = ir.blocks[next].predecessors;
                auto pred = std::ranges::find(preds, id);
                check(pred != preds.end());
                if (j)
                    body += "        else\n";
                body += "            edge" + to_string(next) + " = " + to_string(1 + (pred - preds.begin())) +
                        "u;\n";
                if (!--pending[next])
                    order.push_back(next);
            }
            body += "    }\n";
        }
        check(order.size() == ir.blocks.size() && std::ranges::any_of(kernel.flow, &FlowBinding::write));
        kernel.source = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(\n";
        for (size_t i = 0; i < kernel.flow.size(); ++i) {
            string slot = to_string(i);
            kernel.source += string("    device ") + (kernel.flow[i].write ? "" : "const ") + "uint *buf" +
                             slot + " [[buffer(" + slot + ")]],\n";
        }
        kernel.source += "    uint3 tid [[thread_position_in_threadgroup]], uint3 gid "
                         "[[threadgroup_position_in_grid]]) {\n" +
                         declarations + body + "}\n";
        return std::move(kernel);
    }
};
} // namespace
Kernel lowerFlow(const ShaderIR &ir, std::span<const uint32_t> roots) try {
    return Flow{ir}.run(roots);
} catch (UnsupportedFlow &) {
    return {Route::Fallback};
}
} // namespace native
