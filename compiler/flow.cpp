#include "compiler.h"
#include "floating.h"
#include "integer.h"
#include <algorithm>
#include <bit>
#include <set>

namespace native {
static bool validFlowGeometry(unsigned x, unsigned y, unsigned z) {
    return x && y && z && uint64_t(x) * y <= 1024 / z;
}

bool Kernel::acceptsFlow(const FlowDispatch &d, std::span<const FlowView> views,
                         std::span<const FlowTexture> textures) const {
    if (!isFlow() || !validFlowGeometry(threads, rows, depth) ||
        d.threads != std::array{threads, rows, depth} || flowTextures.size() != textures.size() ||
        flow.size() != views.size() || !d.verifiedDescriptors || !d.immutableInputs || !d.boundedAddresses ||
        !d.exclusiveWrites || (flowLoop && !d.terminates) || (flowFP32 && !d.verifiedFP32))
        return false;
    for (unsigned count : d.groups)
        if (!count || count > 65535)
            return false;
    for (size_t i = 0; i < views.size(); ++i) {
        auto &v = views[i];
        if (!v.allocation || v.bytes < flow[i].minimumBytes || v.bytes > SIZE_MAX - v.offset ||
            (flow[i].typed && !v.identityR32Uint))
            return false;
        for (size_t j = 0; j < i; ++j) {
            auto &previous = views[j];
            if (previous.allocation != v.allocation)
                continue;
            // WinMac suballocates independent raw UAVs from the same buffer.
            // Only the raw-store proof supplies exact view offsets and extents.
            if (!flow[i].laneStride || !flow[j].laneStride ||
                (previous.offset < v.offset + v.bytes && v.offset < previous.offset + previous.bytes))
                return false;
        }
    }
    for (size_t i = 0; i < textures.size(); ++i) {
        auto &tex = textures[i];
        if (!tex.allocation || !tex.width || !tex.height || tex.width > 16384 || tex.height > 16384 ||
            !tex.identityR32Uint || !tex.singleLevel2D ||
            std::ranges::contains(views, tex.allocation, &FlowView::allocation) ||
            std::ranges::contains(textures.first(i), tex.allocation, &FlowTexture::allocation))
            return false;
    }
    return true;
}

bool Kernel::acceptsRawFlow(FlowDispatch d, std::span<const FlowView> views) const {
    if (flowLoop || flowFP32 || !flowTextures.empty() || flow.empty() || views.size() != flow.size() ||
        !threads || threads > 1024 || rows != 1 || depth != 1 || d.groups[1] != 1 || d.groups[2] != 1)
        return false;
    uint64_t lanes = uint64_t(d.groups[0]) * threads;
    for (size_t i = 0; i < flow.size(); ++i) {
        auto &slot = flow[i];
        auto &view = views[i];
        if (!slot.write || slot.typed || slot.binding.step != 1 || !slot.laneStride || slot.laneStride % 4 ||
            slot.minimumBytes > slot.laneStride || view.identityR32Uint || view.offset % 4)
            return false;
        auto count = std::min<uint64_t>(lanes, slot.laneLimit);
        if (!count)
            return false;
        uint64_t end = (count - 1) * slot.laneStride + slot.minimumBytes;
        if (end > (1ull << 32) || end > view.bytes)
            return false;
    }
    d.immutableInputs = d.boundedAddresses = d.exclusiveWrites = true;
    return acceptsFlow(d, views);
}

bool Kernel::acceptsFragment(const FlowRaster &d, std::span<const FlowView> views) const {
    if (route != Route::FlowFragment || !d.singleSample || !d.fullWrites || !d.noBlend || !d.noDepthStencil ||
        !d.noAlphaOverrides || !d.unobserved || !d.verifiedViews || !d.verifiedLink ||
        (flowFP32 && !d.verifiedFP32) || !std::ranges::equal(d.colorWidths, flowColors) ||
        flow.size() != views.size() || flowColors.empty() || flowTextures.size() != d.samples.size())
        return false;
    for (size_t i = 0; i < views.size(); ++i) {
        auto &v = views[i];
        if (flow[i].write || !v.allocation || v.bytes < flow[i].minimumBytes ||
            std::ranges::contains(views.first(i), v.allocation, &FlowView::allocation))
            return false;
    }
    for (size_t i = 0; i < d.samples.size(); ++i) {
        auto &tex = d.samples[i];
        if (flowTextures[i].write || !tex.allocation || !tex.identityRGBA32Float || !tex.singleLevel2D ||
            !tex.exactCenters || !std::has_single_bit(tex.width) || !std::has_single_bit(tex.height) ||
            tex.width > 16384 || tex.height > 16384 ||
            std::ranges::contains(views, tex.allocation, &FlowView::allocation) ||
            std::ranges::contains(d.samples.first(i), tex.allocation, &FlowSample::allocation))
            return false;
    }
    return true;
}
bool Kernel::acceptsVertex(const FlowFetch &d, std::span<const FlowView> views) const {
    if (route != Route::FlowVertex || !d.count || d.first > UINT32_MAX - d.count || !d.stride ||
        d.stride > 2048 || d.stride % 4 || !d.stream.allocation ||
        uint64_t(d.first + d.count) * d.stride > d.stream.bytes || !d.pureFloatFetch || !d.singleInstance ||
        !d.nonIndexed || !d.immutable || !d.noCapture || !d.verifiedViews || !d.verifiedLink ||
        (flowFP32 && !d.verifiedFP32) || views.size() != flow.size())
        return false;
    for (size_t row = 0; row < flowInputs.size(); ++row) {
        unsigned width = std::popcount(flowInputs[row]);
        if (width != d.widths[row] ||
            (width && (d.offsets[row] % 4 || uint64_t(d.offsets[row]) + 4 * width > d.stride)))
            return false;
    }
    for (size_t i = 0; i < views.size(); ++i) {
        auto &v = views[i];
        if (flow[i].write || !v.allocation || v.allocation == d.stream.allocation ||
            v.bytes < flow[i].minimumBytes ||
            std::ranges::contains(views.first(i), v.allocation, &FlowView::allocation))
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
    bool bounded = false;
    std::set<uint32_t> defined{}, live{}, maskedSelects{};
    static bool vectorLoad(string_view op) { return op.starts_with("buffer_load_") || op == "image_load"; }
    static bool vectorCompare(string_view op) {
        return op.starts_with("v_cmp_") || op.starts_with("v_cmpx_");
    }
    // WinMac records each masked write's previous value as an implicit read
    // of the same physical VGPR. SSA IDs need not be consecutive.
    static uint32_t previousValue(const Instruction &inst, const Record &r, unsigned j = 0) {
        unsigned width = vectorLoad(r.name) ? r.width : 1;
        check(width <= 4 && j < width && inst.writes.size() == width);
        auto dst = inst.writes[j];
        check(dst.value == r.dst[j] && dst.reg >= 256 && dst.reg < 512 && dst.reg == inst.writes[0].reg + j);
        auto old = std::ranges::find(inst.reads, dst.reg, &RegisterValue::reg);
        check(old != inst.reads.end());
        return old->value;
    }
    // Follow explicit data operands, not implicit old-register uses of
    // unguarded writes. Never eliminate a memory access or a branch.
    void markLive() {
        std::map<uint32_t, std::vector<uint64_t>> inputs;
        std::vector<uint64_t> work;
        std::set<uint32_t> guardedComparisons;
        for (auto &c : ir.conditions)
            if (c.atom == Condition::Atom::Lane || c.atom == Condition::Atom::Uniform)
                work.push_back(c.argument);
        for (auto &block : ir.blocks)
            for (auto &phi : block.joins)
                inputs[phi.result.value].assign(phi.incoming.begin(), phi.incoming.end());
        for (auto &r : ir.operations) {
            if (r.block == UINT32_MAX)
                continue;
            string_view op = r.name;
            if (vectorLoad(op)) {
                auto &inst = ir.blocks[r.block].instructions[r.index];
                // Loads are retained even if only a later component is live.
                if (inst.guard != 1)
                    for (unsigned j = 0; j < r.width; ++j)
                        work.push_back(previousValue(inst, r, j));
            }
            if (op == "image_load" || op == "image_store" || op == "image_sample_lz") {
                work.insert(work.end(), r.src, r.src + (op == "image_store" ? 3 : 2));
                continue;
            }
            if (op == "exp") {
                check(r.width <= 4);
                work.insert(work.end(), r.src, r.src + r.width);
                continue;
            }
            if (op.starts_with("v_interp_"))
                continue;
            if (op.starts_with("s_buffer_")) {
                if (r.packedXY)
                    work.push_back(r.src[0]);
                continue;
            }
            if (op.starts_with("buffer_")) {
                work.push_back(r.src[0]);
                if (op.starts_with("buffer_store_")) {
                    unsigned n = op.contains("_format_") ? 1 : r.width;
                    check(n <= 4);
                    work.insert(work.end(), r.src + 1, r.src + 1 + n);
                }
            } else {
                check(r.width <= 3);
                auto &deps = inputs[r.dst[0]];
                deps.assign(r.src, r.src + r.width);
                auto &inst = ir.blocks[r.block].instructions[r.index];
                if (inst.guard != 1) {
                    if (vectorCompare(op)) {
                        auto &writes = inst.writes;
                        check((writes.size() == 1 || writes.size() == 2) && writes[0].value == r.dst[0] &&
                              writes[0].reg <= 128 - writes.size() &&
                              (writes.size() == 1 || writes[1].reg == writes[0].reg + 1));
                        guardedComparisons.insert(r.dst[0]);
                    } else
                        deps.push_back(previousValue(inst, r));
                }
            }
        }
        while (!work.empty()) {
            uint64_t value = work.back();
            work.pop_back();
            if (value > UINT32_MAX || !live.insert(uint32_t(value)).second)
                continue;
            auto it = inputs.find(uint32_t(value));
            if (it != inputs.end())
                work.insert(work.end(), it->second.begin(), it->second.end());
        }
        // A direct CNDMASK reads the EXEC-masked bit, unlike a Lane atom.
        // Discover these before emitting blocks: loop layout need not be SSA order.
        if (!guardedComparisons.empty())
            for (auto &r : ir.operations)
                if (string_view(r.name) == "v_cndmask_b32" && live.contains(r.dst[0]) &&
                    r.src[2] <= UINT32_MAX && guardedComparisons.contains(uint32_t(r.src[2])))
                    maskedSelects.insert(uint32_t(r.src[2]));
    }
    string declarations{}, body{};
    string preamble() const {
        string src = "#include <metal_stdlib>\nusing namespace metal;\n";
        if (std::ranges::any_of(ir.opcodes, [](string_view op) {
                return op == "v_med3_f32" || op == "v_min3_f32" || op == "v_max3_f32" || op == "v_min_f32" ||
                       op == "v_max_f32";
            }))
            src += orderedFloatHelpers;
        return src;
    }
    static string name(uint32_t value) { return "v" + to_string(value); }
    string operand(uint64_t value) const {
        if (value >> 32 == 1)
            return to_string(uint32_t(value)) + "u";
        check(value <= UINT32_MAX && (kernel.flowLoop || defined.contains(uint32_t(value))));
        return name(uint32_t(value));
    }
    void define(uint32_t id, const string &expression) {
        check(defined.insert(id).second);
        declarations += "    uint " + name(id) + ";\n";
        body += "        " + name(id) + " = " + expression + ";\n";
    }
    void input(const Record &r, std::span<const uint32_t> roots) {
        string_view op = r.name;
        if (op == "table" || !live.contains(r.dst[0]))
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
    void load(uint32_t dst, const string &expr, const string &valid) {
        define(dst, valid.empty() ? expr : valid + " ? " + expr + " : 0u");
    }
    void write(const string &statement, const string &valid) {
        body += "        ";
        if (!valid.empty())
            body += "if (" + valid + ") ";
        body += statement + ";\n";
    }
    void memory(const Record &r, bool store, bool scalar) {
        bool typed = string_view(r.name).contains("_format_");
        bool wide = scalar && (r.width == 8 || r.width == 16);
        check(r.width && (r.width <= 4 || wide) && r.displacement % 4 == 0 &&
              r.displacement <= UINT32_MAX - 64);
        auto &inst = ir.blocks[r.block].instructions[r.index];
        if (wide)
            check(inst.writes.size() == r.width);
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
        if (scalar && r.packedXY)
            address += " + " + operand(r.src[0]); // SGPR offsets are bytes, not elements.
        else if (!scalar)
            address += " + " + operand(r.src[0]) + " * " + to_string(r.stride) + "u";
        if (bounded) {
            // WinMac uses dword-aligned raw accesses, including table CBVs. Keep
            // uint byte arithmetic, but never let a wrapped element index alias
            // the start of a structured or typed view.
            string bytes = "viewBytes[" + to_string(slot) + "]";
            body += "        {\n        uint addr = " + address + ";\n";
            body += "        bool valid = (addr & 3u) == 0u";
            if (!scalar && r.stride > 1) {
                body += " && " + operand(r.src[0]) + " < " + bytes + " / " + to_string(r.stride) + "u";
                if (r.displacement)
                    body += " && addr >= " + to_string(r.displacement) + "u";
            }
            body += ";\n        uint words = " + bytes + " >> 2;\n";
            address = "addr";
        }
        for (unsigned j = 0; j < width; ++j) {
            // Vector accesses keep the in-range prefix. Dynamic scalar loads
            // instead form each dword's byte offset separately in uint32.
            string word = "((" + address + ") >> 2) + " + to_string(j) + "u";
            if (bounded && scalar && r.packedXY && j)
                word = "((addr + " + to_string(4 * j) + "u) >> 2)";
            string valid = bounded ? "valid && " + word + " < words" : "";
            string elem = "buf" + to_string(slot) + "[" + word + "]";
            if (store)
                write(elem + " = " + operand(r.src[j + 1]), valid);
            else
                load(wide ? inst.writes[j].value : r.dst[j], elem, valid);
        }
        if (bounded)
            body += "        }\n";
    }
    string texture(const Record &r, bool store) {
        Binding b{r.table, r.offset, r.stride};
        auto &textures = kernel.flowTextures;
        auto it = std::ranges::find(textures, b, &FlowBinding::binding);
        size_t slot = it - textures.begin();
        check(slot < 128);
        if (it == textures.end())
            textures.push_back({b, store, true, 0});
        else
            check(it->write == store);
        return "tex" + to_string(slot);
    }
    void sample(const Record &r) {
        check(kernel.flowFP32 && (r.packedXY == 1 || r.packedXY == 2) &&
              (r.width == 1 || r.width == 3 || r.width == 4));
        // For proven in-bounds centers both static samplers select one texel.
        // Scaling by a power of two preserves the exact half-integer before truncation.
        string tex = texture(r, false), tap = "tap" + to_string(r.dst[0]);
        string uv = "as_type<float2>(uint2(" + operand(r.src[0]) + ", " + operand(r.src[1]) + "))";
        string size = "float2(" + tex + ".get_width(), " + tex + ".get_height())";
        body += "        float4 " + tap + " = " + tex + ".read(uint2(" + uv + " * " + size + "));\n";
        for (unsigned j = 0; j < r.width; ++j)
            define(r.dst[j], "as_type<uint>(" + tap + "[" + to_string(j) + "])");
    }
    void image(const Record &r, bool store) {
        check(kernel.route == Route::Metal && r.stride == 4 &&
              (store ? r.width == 4 : r.width && r.width <= 4));
        string name = texture(r, store);
        string x = operand(r.src[0]), y = operand(r.src[1]);
        string xy = "uint2(" + x + ", " + y + ")";
        string valid;
        if (bounded)
            valid = x + " < " + name + ".get_width() && " + y + " < " + name + ".get_height()";
        if (store) {
            write(name + ".write(uint4(" + operand(r.src[2]) + "), " + xy + ")", valid);
            return;
        }
        // Identity R32Uint, prefix masks only: (R, 0, 0, 1) in bounds,
        // (0, 0, 0, 0) outside. Resolve XY before defining any aliased VGPR.
        load(r.dst[0], name + ".read(" + xy + ").x", valid);
        for (unsigned j = 1; j < r.width; ++j)
            if (j == 3)
                load(r.dst[j], "1u", valid);
            else
                define(r.dst[j], "0u");
    }
    void emit(const Record &r) {
        string op = r.name;
        if (op == "image_load" || op == "image_store") {
            image(r, op == "image_store");
            return;
        }
        if (op.starts_with("buffer_") || op.starts_with("s_buffer_")) {
            memory(r, op.starts_with("buffer_store_"), op.starts_with("s_"));
            return;
        }
        if (!live.contains(r.dst[0]))
            return;
        if (op.starts_with("s_cmpk_"))
            op.erase(5, 1);
        if (op.starts_with("v_cmpx_"))
            op.erase(5, 1); // The EXEC update is represented by the graph edge.
        if (op == "s_movk_i32")
            op = "s_mov_b32";
        std::array<string, 3> args;
        check(r.width <= args.size());
        for (unsigned j = 0; j < r.width; ++j)
            args[j] = operand(r.src[j]);
        if (op == "v_cndmask_b32" && r.src[2] <= UINT32_MAX && maskedSelects.contains(uint32_t(r.src[2])))
            args[2] = "mask" + to_string(r.src[2]);
        auto operands = std::span(args).first(r.width);
        auto expr = integerExpression(op, operands);
        if (!expr && kernel.flowFP32)
            expr = floatExpression(op, operands, r.table, r.offset, 0, false);
        check(expr.has_value());
        define(r.dst[0], *expr);
    }
    // Emit each decision at most once per block. In particular a shared
    // subgraph must not cause exponential growth of the generated source.
    std::set<unsigned> emittedTests{};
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
            if (i < 2 || !emittedTests.insert(i).second)
                continue;
            auto &c = ir.conditions[i];
            body += "        bool " + label(i) + " = " + operand(c.argument) + " ? " + label(c.high) + " : " +
                    label(c.low) + ";\n";
        }
        return label(root);
    }
    void joins(const Block &b, const string &tag) {
        // Evaluate all incoming values before updating any loop-carried
        // variable: a backedge may swap two or more live registers.
        for (auto &phi : b.joins) {
            auto value = phi.result.value;
            if (!live.contains(value))
                continue;
            string expr;
            for (size_t j = 0; j < phi.incoming.size(); ++j) {
                if (j + 1 < phi.incoming.size())
                    expr += tag + " == " + to_string(j + 1) + "u ? ";
                expr += operand(phi.incoming[j]);
                if (j + 1 < phi.incoming.size())
                    expr += " : ";
            }
            check(!expr.empty());
            body += "        uint next" + name(value) + " = " + expr + ";\n";
        }
        for (auto &phi : b.joins)
            if (live.contains(phi.result.value))
                define(phi.result.value, "next" + name(phi.result.value));
    }
    void emitBlock(const Block &b, const string &tag, const std::vector<const Record *> &records) {
        emittedTests.clear();
        joins(b, tag);
        for (auto *r : records) {
            auto &inst = b.instructions[r->index];
            if (inst.guard == 1) {
                emit(*r);
                continue;
            }
            string_view op = r->name;
            bool store = op.starts_with("buffer_store_") || op == "image_store";
            bool load = vectorLoad(op);
            if (!store && !load && !live.contains(r->dst[0]))
                continue;
            if (vectorCompare(op)) {
                // WinMac's Lane(low) is the raw comparison. Its decision graph
                // already combines that bit with EXEC. Only a direct mask read
                // needs the disabled lanes cleared, never an old SGPR value.
                emit(*r);
                if (maskedSelects.contains(r->dst[0])) {
                    auto test = condition(inst.guard);
                    string mask = "mask" + to_string(r->dst[0]);
                    declarations += "    uint " + mask + ";\n";
                    body += "        " + mask + " = " + test + " ? " + name(r->dst[0]) + " : 0u;\n";
                }
                continue;
            }
            auto test = condition(inst.guard);
            string fallback;
            if (!store) {
                unsigned width = load ? r->width : 1;
                check(width && width <= 4);
                for (unsigned j = 0; j < width; ++j)
                    fallback += " " + name(r->dst[j]) + " = " + operand(previousValue(inst, *r, j)) + ";";
            }
            body += "        if (" + test + ") {\n";
            emit(*r);
            body += "        }";
            if (!store)
                body += " else {" + fallback + " }";
            body += "\n";
        }
        // Both layouts follow WinMac's per-lane exit. Cyclic kernels still
        // require an independent termination proof at dispatch.
        if (b.successors.size() == 2) {
            auto test = condition(b.branch);
            body += "        if (" + test + ")" + (kernel.flowLoop ? " " : "\n");
        }
    }
    string edge(unsigned from, unsigned to) const {
        auto &preds = ir.blocks.at(to).predecessors;
        auto pred = std::ranges::find(preds, from);
        check(pred != preds.end());
        return to_string(1 + (pred - preds.begin())) + "u";
    }
    // Try to place natural loops in lexical order. The proof is local to
    // each edge: it must be fallthrough, break or continue of the innermost
    // loop. Other reducible graphs still use the general program counter.
    bool structured(const std::vector<string> &blocks) {
        const size_t n = blocks.size();
        std::vector<unsigned> order;
        std::vector<bool> visited(n);
        std::vector<std::pair<unsigned, bool>> stack{{0, false}};
        while (!stack.empty()) {
            auto [id, finish] = stack.back();
            stack.pop_back();
            if (finish)
                order.push_back(id);
            else if (!visited[id]) {
                visited[id] = true;
                stack.emplace_back(id, true);
                auto &succ = ir.blocks[id].successors;
                for (auto it = succ.rbegin(); it != succ.rend(); ++it)
                    stack.emplace_back(*it, false);
            }
        }
        if (order.size() != n)
            return false;
        std::ranges::reverse(order);
        std::vector<size_t> rank(n), last(n, n);
        for (size_t i = 0; i < n; ++i)
            rank[order[i]] = i;
        for (size_t i = 0; i < n; ++i)
            for (unsigned next : ir.blocks[order[i]].successors)
                if (rank[next] <= i)
                    last[rank[next]] = i;
        std::vector<size_t> loops;
        string result;
        for (size_t i = 0; i < n; ++i) {
            unsigned id = order[i];
            if (last[i] != n) {
                if (!loops.empty() && last[i] >= last[loops.back()])
                    return false;
                loops.push_back(i);
                result += "    while (true) {\n";
            }
            result += "    {\n" + blocks[id];
            auto &succ = ir.blocks[id].successors;
            for (size_t j = 0; j < succ.size(); ++j) {
                unsigned next = succ[j];
                string jump;
                if (!loops.empty() && rank[next] == loops.back())
                    jump = " continue;";
                else if (!loops.empty() && rank[next] == last[loops.back()] + 1)
                    jump = " break;";
                else if (rank[next] != i + 1)
                    return false;
                if (j)
                    result += "        else ";
                result += "{ incoming=" + edge(id, next) + ";" + jump + " }\n";
            }
            result += "    }\n";
            if (!loops.empty() && last[loops.back()] == i) {
                result += "    }\n";
                loops.pop_back();
            }
        }
        if (!loops.empty())
            return false;
        body += result;
        return true;
    }
    void cyclic(const std::vector<std::vector<const Record *>> &records) {
        // Assign resource slots once in original site order, independent of
        // which layout wins. Give each block a private scope for phi temporaries.
        auto prefix = std::move(body);
        std::vector<string> blocks;
        for (unsigned id = 0; id < ir.blocks.size(); ++id) {
            auto &b = ir.blocks[id];
            check(!b.indirect && b.successors.size() <= 2);
            body.clear();
            emitBlock(b, "incoming", records[id]);
            if (b.successors.empty())
                body += "        return;\n";
            blocks.push_back(std::move(body));
        }
        body = prefix + "    uint incoming=0u;\n";
        if (structured(blocks))
            return;
        body += "    uint pc=0u;\n    while (true) { switch (pc) {\n";
        for (unsigned id = 0; id < ir.blocks.size(); ++id) {
            auto &b = ir.blocks[id];
            body += "    case " + to_string(id) + "u: {\n" + blocks[id];
            for (size_t j = 0; j < b.successors.size(); ++j) {
                auto next = b.successors[j];
                if (j)
                    body += "        else ";
                body += "{ incoming=" + edge(id, next) + "; pc=" + to_string(next) + "u; }\n";
            }
            body += "        break;\n    }\n";
        }
        body += "    default: return;\n    }}\n";
    }
    void acyclic(const std::vector<std::vector<const Record *>> &records) {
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
            emitBlock(b, tag, records[id]);
            for (size_t j = 0; j < b.successors.size(); ++j) {
                auto next = b.successors[j];
                check(next < pending.size() && pending[next]);
                if (j)
                    body += "        else\n";
                body += "            edge" + to_string(next) + " = " + edge(id, next) + ";\n";
                if (!--pending[next])
                    order.push_back(next);
            }
            body += "    }\n";
        }
        check(order.size() == ir.blocks.size());
    }
    Kernel vertex(std::span<const uint32_t> roots) {
        check(ir.blocks.size() == 1);
        kernel.route = Route::FlowVertex;
        string fields, inputs;
        bool position = false;
        unsigned exports = 0;
        for (auto &r : std::span(ir.operations).subspan(1)) {
            string_view op = r.name;
            if (op == "fetch") {
                check(r.table < 31 && r.offset < 4);
                auto &mask = kernel.flowInputs[r.table];
                string row = to_string(r.table);
                if (!mask)
                    inputs += "    float4 row" + row + " [[attribute(" + row + ")]];\n";
                mask |= 1u << r.offset;
                if (live.contains(r.dst[0]))
                    define(r.dst[0], "as_type<uint>(in.row" + row + "[" + to_string(r.offset) + "])");
            } else if (r.block == UINT32_MAX) {
                check(op == "table" || op == "constant");
                input(r, roots);
            } else if (op == "exp") {
                check(r.width && r.width <= 4 && r.table <= 32);
                string field = "position";
                if (!r.table) {
                    check(!position && r.width == 4);
                    fields += "    float4 position [[position]];\n";
                    position = true;
                } else {
                    auto &mask = kernel.flowOutputs[r.table - 1];
                    check(!mask);
                    mask = (1u << r.width) - 1;
                    string row = to_string(r.table - 1);
                    field = "row" + row;
                    fields += "    float4 " + field + " [[user(locn" + row + ")]];\n";
                }
                body += "    out." + field + " = float4(";
                for (unsigned j = 0; j < 4; ++j) {
                    if (j)
                        body += ", ";
                    body += j < r.width ? "as_type<float>(" + operand(r.src[j]) + ")" : "0.0f";
                }
                body += ");\n";
                ++exports;
            } else
                emit(r);
        }
        check(position && !inputs.empty() && exports == ir.operations[0].width && kernel.flow.size() <= 30 &&
              kernel.flowTextures.empty());
        string params = "Inputs in [[stage_in]]";
        for (size_t i = 0; i < kernel.flow.size(); ++i) {
            check(!kernel.flow[i].write);
            auto slot = to_string(i);
            params += ", device const uint *buf" + slot + " [[buffer(" + slot + ")]]";
        }
        kernel.source = preamble() + "struct Inputs {\n" + inputs + "};\nstruct Outputs {\n" + fields +
                        "};\nvertex Outputs specialized(" + params + ") {\n    Outputs out;\n" +
                        declarations + body + "    return out;\n}\n";
        return std::move(kernel);
    }
    Kernel fragment(std::span<const uint32_t> roots) {
        check(ir.blocks.size() == 1);
        kernel.route = Route::FlowFragment;
        string fields;
        for (auto &r : std::span(ir.operations).subspan(1)) {
            string_view op = r.name;
            if (r.block == UINT32_MAX) {
                check(op == "table" || op == "constant");
                input(r, roots);
            } else if (op.starts_with("v_interp_")) {
                check(r.table < kernel.flowInputs.size() && r.offset < 4 && r.stride <= 1);
                auto &mask = kernel.flowInputs[r.table];
                check(!mask || ((kernel.flowFlat >> r.table) & 1) == r.stride);
                kernel.flowFlat |= r.stride << r.table;
                mask |= 1u << r.offset;
                define(r.dst[0],
                       "as_type<uint>(in.row" + to_string(r.table) + "[" + to_string(r.offset) + "])");
            } else if (op == "image_sample_lz") {
                sample(r);
            } else if (op == "exp") {
                check(r.table == kernel.flowColors.size() && (r.width == 1 || r.width == 2 || r.width == 4));
                kernel.flowColors.push_back(r.width);
                auto slot = to_string(r.table);
                string type = r.width == 1 ? "float" : "float" + to_string(r.width);
                fields += "    " + type + " c" + slot + " [[color(" + slot + ")]];\n";
                body += "    out.c" + slot + " = " + type + "(";
                for (unsigned j = 0; j < r.width; ++j) {
                    if (j)
                        body += ", ";
                    body += "as_type<float>(" + operand(r.src[j]) + ")";
                }
                body += ");\n";
            } else
                emit(r);
        }
        check(kernel.flowColors.size() == ir.operations[0].width);
        string inputs, params;
        for (unsigned row = 0; row < kernel.flowInputs.size(); ++row) {
            if (!kernel.flowInputs[row])
                continue;
            auto slot = to_string(row);
            inputs += "    float4 row" + slot + " [[user(locn" + slot + "), " +
                      ((kernel.flowFlat >> row) & 1 ? "flat" : "center_perspective") + "]];\n";
        }
        auto &src = kernel.source;
        src = preamble();
        if (!inputs.empty()) {
            src += "struct Inputs {\n" + inputs + "};\n";
            params = "Inputs in [[stage_in]]";
        }
        for (size_t i = 0; i < kernel.flow.size(); ++i) {
            check(!kernel.flow[i].write);
            if (!params.empty())
                params += ", ";
            string slot = to_string(i);
            params += "device const uint *buf" + slot + " [[buffer(" + slot + ")]]";
        }
        for (size_t i = 0; i < kernel.flowTextures.size(); ++i) {
            if (!params.empty())
                params += ", ";
            string slot = to_string(i);
            params += "texture2d<float,access::read> tex" + slot + " [[texture(" + slot + ")]]";
        }
        src += "struct Colors {\n" + fields + "};\nfragment Colors specialized(" + params +
               ") {\n    Colors out;\n" + declarations + body + "    return out;\n}\n";
        return std::move(kernel);
    }
    // Prove one raw store per slot. Track nonnegative coefficients of gid.x
    // and tid.x only; unknowns (including phis) never become addresses.
    void proveRawStores() {
        if (kernel.flowLoop || kernel.flowFP32 || kernel.rows != 1 || kernel.depth != 1 ||
            !kernel.flowTextures.empty() || !std::ranges::all_of(kernel.flow, [](const FlowBinding &b) {
                return b.write && !b.typed && b.binding.step == 1;
            }))
            return;
        struct Linear {
            uint32_t group, local;
        };
        constexpr uint64_t zero = 1ull << 32; // Tagged literal, not SSA value zero.
        std::map<uint64_t, Linear> values{{zero, {0, 0}}};
        std::map<uint64_t, uint32_t> limits;
        std::vector<const Record *> stores;
        // Nonnegative shifts and sums cannot wrap on a writing lane if
        // the final byte address fits. Check coefficient arithmetic separately.
        for (auto &r : ir.operations) {
            if (r.block != UINT32_MAX && ir.blocks[r.block].instructions[r.index].guard != 1)
                return; // A conditional address producer is not an affine value on every lane.
            string_view op = r.name;
            if (op == "group")
                values[r.dst[0]] = {1, 0};
            else if (op == "local")
                values[r.dst[0]] = {0, 1};
            else if (op.starts_with("buffer_store_"))
                stores.push_back(&r);
            else if (op == "v_cmpx_gt_u32" || op == "v_cmp_gt_u32") {
                auto x = values.find(r.src[1]);
                if (r.src[0] >> 32 == 1 && x != values.end() && x->second.group == kernel.threads &&
                    x->second.local == 1)
                    limits[r.dst[0]] = uint32_t(r.src[0]);
            } else {
                // (A << shift) + B, with zero terms for a plain shift or add.
                uint64_t a = r.src[0], shift = zero, b = zero;
                if (op == "v_lshl_add_u32") {
                    shift = r.src[1];
                    b = r.src[2];
                } else if (op == "v_lshlrev_b32") {
                    shift = r.src[0];
                    a = r.src[1];
                } else if (op == "v_add_nc_u32")
                    b = r.src[1];
                else if (op != "v_mov_b32")
                    continue;
                if (shift >> 32 != 1 || uint32_t(shift) >= 32 || !values.contains(a) || !values.contains(b))
                    continue;
                auto scale = 1ull << uint32_t(shift);
                auto group = values[a].group * scale + values[b].group;
                auto local = values[a].local * scale + values[b].local;
                if (group <= UINT32_MAX && local <= UINT32_MAX)
                    values[r.dst[0]] = {uint32_t(group), uint32_t(local)};
            }
        }
        if (stores.size() != kernel.flow.size())
            return;
        for (auto *r : stores) {
            auto address = values.find(r->src[0]);
            if (address == values.end())
                return;
            auto [group, stride] = address->second;
            if (group != uint64_t(kernel.threads) * stride)
                return;
            auto slot =
                std::ranges::find(kernel.flow, Binding{r->table, r->offset, 1}, &FlowBinding::binding);
            if (slot == kernel.flow.end())
                return;
            slot->laneStride = stride;
            // Tighten the grid bound only on the unique edge requiring
            // (limit > globalX). The decision node may invert the comparison.
            auto &preds = ir.blocks[r->block].predecessors;
            if (preds.size() != 1)
                continue;
            auto &pred = ir.blocks[preds.front()];
            if (pred.successors.size() != 2 || pred.successors[0] == pred.successors[1])
                continue;
            auto &c = ir.conditions[pred.branch];
            if (c.atom == Condition::Atom::Lane && c.low <= 1 && c.high <= 1 && c.low != c.high &&
                pred.successors[c.high ? 0 : 1] == r->block && limits.contains(c.argument))
                slot->laneLimit = limits.at(c.argument);
        }
    }
    string computeSource(std::span<const uint32_t> roots,
                         const std::vector<std::vector<const Record *>> &records) {
        // Both variants use the same live set and first-use binding tables.
        defined.clear();
        declarations.clear();
        body.clear();
        for (auto &r : std::span(ir.operations).subspan(1))
            if (r.block == UINT32_MAX)
                input(r, roots);
        if (kernel.flowLoop)
            cyclic(records);
        else
            acyclic(records);
        check(std::ranges::all_of(live, [&](auto v) { return defined.contains(v); }) &&
              (std::ranges::any_of(kernel.flow, &FlowBinding::write) ||
               std::ranges::any_of(kernel.flowTextures, &FlowBinding::write)));
        string src = kernel.flowFP32 ? "// native:math-safe\n" : "";
        src += preamble() + "kernel void specialized(\n";
        for (size_t i = 0; i < kernel.flow.size(); ++i) {
            string slot = to_string(i);
            src += string("    device ") + (kernel.flow[i].write ? "" : "const ") + "uint *buf" + slot +
                   " [[buffer(" + slot + ")]],\n";
        }
        if (bounded && !kernel.flow.empty())
            src += "    constant uint *viewBytes [[buffer(7)]],\n";
        for (size_t i = 0; i < kernel.flowTextures.size(); ++i) {
            string slot = to_string(i);
            string access = kernel.flowTextures[i].write ? "write" : "read";
            src += "    texture2d<uint,access::" + access + "> tex" + slot + " [[texture(" + slot + ")]],\n";
        }
        src += "    uint3 tid [[thread_position_in_threadgroup]], uint3 gid "
               "[[threadgroup_position_in_grid]]) {\n" +
               declarations + body + "}\n";
        return src;
    }
    Kernel run(std::span<const uint32_t> roots) {
        kernel.flowLoop = ir.operations[0].displacement == 1;
        kernel.flowFP32 = ir.operations[0].packedXY == 1;
        markLive();
        if (string_view(ir.operations[0].name) == "vertex_flow")
            return vertex(roots);
        if (string_view(ir.operations[0].name) == "pixel_flow")
            return fragment(roots);
        kernel.threads = ir.operations[0].width;
        kernel.rows = ir.operations[0].stride;
        kernel.depth = ir.operations[0].offset;
        check(validFlowGeometry(kernel.threads, kernel.rows, kernel.depth));
        std::vector<std::vector<const Record *>> records(ir.blocks.size());
        for (auto &r : std::span(ir.operations).subspan(1))
            if (r.block != UINT32_MAX)
                records[r.block].push_back(&r);
        kernel.source = computeSource(roots, records);
        proveRawStores();
        if (!kernel.flowLoop && kernel.flow.size() <= 7 && kernel.flowTextures.size() <= 8) {
            bounded = true;
            kernel.boundedSource = computeSource(roots, records);
        }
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
