#include <set>
#include "compiler.h"
#include <algorithm>
#include <array>
#if defined(__ARM_NEON) && !defined(__FAST_MATH__)
#include <arm_neon.h>
#endif
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace native {
Kernel lowerFlow(const ShaderIR &, std::span<const uint32_t>);
namespace {
static_assert(sizeof(Record) == 128 && offsetof(Record, src) == 48 && offsetof(Record, block) == 116 &&
              offsetof(Record, packedXY) == 124);
extern "C" int32_t winmac_ssa(const uint8_t *, size_t, Record *, size_t, void *,
                              void (*)(void *, const char *, size_t, size_t),
                              bool (*)(void *, const uint32_t *, size_t), bool);
bool recordGraph(void *ctx, const uint32_t *words, size_t size) noexcept try {
    auto &c = *static_cast<Coverage *>(ctx);
    std::span data(words, size);
    auto pop = [&]() {
        if (data.empty())
            throw std::runtime_error("truncated CFG");
        auto w = data.front();
        data = data.subspan(1);
        return w;
    };
    auto list = [&](size_t n) {
        if (n > data.size())
            throw std::runtime_error("short edge list");
        auto values = data.first(n);
        data = data.subspan(n);
        return std::vector<uint32_t>(values.begin(), values.end());
    };
    auto n = pop();
    if (!n || n > size / 5)
        return false;
    auto registers = [&] {
        auto count = pop();
        if (count > data.size() / 2)
            throw std::runtime_error("short register list");
        std::vector<RegisterValue> values(count);
        for (auto &v : values)
            v = {pop(), pop()};
        return values;
    };
    c.inputs = registers();
    std::vector<Block> blocks(n);
    size_t reads = 0, writes = 0;
    for (auto &b : blocks) {
        auto instructions = pop();
        b.indirect = pop();
        b.successors = list(pop());
        b.predecessors = list(pop());
        auto count = pop();
        for (unsigned i = 0; i < count; ++i)
            b.joins.push_back({{pop(), pop()}, list(b.predecessors.size())});
        if (instructions > data.size() / 3)
            return false;
        b.instructions.reserve(instructions);
        for (unsigned i = 0; i < instructions; ++i) {
            auto op = pop();
            if (op > c.opcodes.size())
                return false;
            if (op == c.opcodes.size()) {
                auto name = list(pop());
                c.opcodes.emplace_back(name.begin(), name.end());
            }
            b.instructions.push_back({op, registers(), registers()});
            reads += b.instructions.back().reads.size();
            writes += b.instructions.back().writes.size();
        }
    }
    auto nodes = pop();
    if (nodes) {
        using Atom = Condition::Atom;
        if (nodes < 2 || nodes - 2 > data.size() / 5)
            return false;
        c.conditions.reserve(nodes);
        for (unsigned i : {0u, 1u})
            c.conditions.push_back({Atom::Constant, i ? UINT64_MAX : 0, i, i, true});
        for (unsigned i = 2; i < nodes; ++i) {
            auto kind = pop(), arg = pop(), upper = pop(), low = pop(), high = pop();
            if (kind > unsigned(Atom::Constant) || (kind != unsigned(Atom::Constant) && upper) || low >= i ||
                high >= i || low == high)
                return false;
            bool uniform =
                Atom(kind) == Atom::Uniform && c.conditions[low].uniform && c.conditions[high].uniform;
            c.conditions.push_back({Atom(kind), (uint64_t(upper) << 32) | arg, low, high, uniform});
        }
        unsigned shared = 0, lane = 0, guarded = 0;
        for (auto &b : blocks) {
            if (b.successors.size() == 2) {
                b.branch = pop();
                if (b.branch >= nodes)
                    return false;
                if (c.conditions[b.branch].uniform)
                    ++shared;
                else
                    ++lane;
            }
            for (auto &inst : b.instructions) {
                inst.guard = pop();
                if (inst.guard >= nodes)
                    return false;
                guarded += inst.guard != 1;
            }
        }
        c.counts["uniform_branches"] = shared;
        c.counts["lane_branches"] = lane;
        c.counts["guarded_instructions"] = guarded;
    } else
        c.counts["unstructured"] = 1;
    if (!data.empty())
        return false;
    for (unsigned i = 0; i < n; ++i) {
        auto &b = blocks[i];
        for (auto next : b.successors)
            if (next >= n || !std::ranges::contains(blocks[next].predecessors, i))
                return false;
        for (auto prev : b.predecessors)
            if (prev >= n || !std::ranges::contains(blocks[prev].successors, i))
                return false;
    }
    // Iterative DFS, avoiding host call-stack growth on deep programs.
    std::vector<uint8_t> color(n);
    std::vector<std::pair<unsigned, unsigned>> stack{{0, 0}};
    unsigned cycles = 0, diamonds = 0, visited = 0;
    while (!stack.empty()) {
        auto &[index, j] = stack.back();
        auto &b = blocks[index];
        if (!color[index]) {
            color[index] = 1;
            ++visited;
            if (b.successors.size() == 2) {
                auto left = b.successors[0], right = b.successors[1];
                auto &l = blocks[left], &r = blocks[right];
                if (left != right && l.predecessors.size() == 1 && r.predecessors.size() == 1 &&
                    l.successors.size() == 1 && l.successors == r.successors)
                    ++diamonds;
            }
        }
        if (j == b.successors.size()) {
            color[index] = 2;
            stack.pop_back();
            continue;
        }
        auto next = b.successors[j++];
        if (!color[next])
            stack.emplace_back(next, 0);
        else if (color[next] == 1)
            ++cycles;
    }
    c.counts["unreachable"] = n - visited;
    c.counts["dfs_back_edges"] = cycles;
    c.counts["diamonds"] = diamonds;
    c.counts["ssa_reads"] = reads;
    c.counts["ssa_writes"] = writes;
    c.blocks = std::move(blocks);
    return c.validSSA();
} catch (...) {
    return false;
}
void recordStat(void *ctx, const char *label, size_t len, size_t n) noexcept {
    auto &c = *static_cast<Coverage *>(ctx);
    try {
        std::string key(label, len);
        if (key == "swizzle")
            c.swizzles.push_back(uint16_t(n));
        else if (n == SIZE_MAX)
            c.rejection = "front:" + key;
        else
            c.counts[key] = n;
    } catch (...) {
        c.counts.clear();
    }
}
struct Unsupported : std::exception {};
void require(bool ok) {
    if (!ok)
        throw Unsupported{};
}
using std::to_string;
// Keep linear addresses separate from arbitrary lane data. No address may
// depend on a loaded value, nor can a table pointer be used as arithmetic.
enum class Kind {
    Group,
    Local,
    Table,
    Literal,
    Linear,
    Data,
    Row,
    Channel,
    SecondChannel,
    TrueMask,
    Layer,
    FloatAxis,
    Center,
    Normalized,
    Param,
    BoundX,
    BoundY,
    Index,
    Neighbors,
    Average,
    HalfX,
    HalfY,
    QuarterX,
    QuarterY,
    QuadNeighbors,
    QuadAverage,
    EighthX,
    EighthY,
    TileNeighbors,
    TileAverage
};
struct Value {
    Kind kind;
    uint32_t number = 0;
    std::string expr{};
    unsigned neighbors = 0; // XOR offsets already included for this source channel.
    std::string msl() const {
        switch (kind) {
        case Kind::Literal:
            return to_string(number) + "u";
        case Kind::Linear:
            return "(i*" + to_string(number) + "u)";
        case Kind::Index:
        case Kind::Param:
        case Kind::Data:
            return expr;
        default:
            throw Unsupported{};
        }
    }
};
std::string imageSource(const Kernel &k) {
    std::string type = k.sampled ? "float" : "uint", tex = k.array ? "texture2d_array" : "texture2d";
    std::string coords = k.array ? "p.xy, p.z" : "p";
    std::string source = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(" + tex +
                         "<" + type + ",access::read> src [[texture(0)]], " + tex + "<" + type +
                         ",access::write> dst [[texture(1)]], ";
    if (k.imageOutput2.step)
        source += "texture2d<uint,access::read> src2 [[texture(2)]], texture2d<uint,access::write> dst2 "
                  "[[texture(3)]], ";
    source += std::string(k.array ? "uint3" : "uint2") + " p [[thread_position_in_grid]]) {\n";
    if (k.guarded)
        source +=
            "    if (p.x >= " + to_string(k.limitX) + "u || p.y >= " + to_string(k.limitY) + "u) return;\n";
    auto write = [&](const std::string &suffix, Binding input, const auto &channels) {
        if (input.step)
            source += "    " + type + "4 v" + suffix + " = src" + suffix + ".read(" + coords + ");\n";
        source += "    dst" + suffix + ".write(" + type + "4(";
        for (unsigned j = 0; j < 4; ++j) {
            if (j)
                source += ", ";
            source += channels[j] == 4 ? "0u" : "v" + suffix + "[" + to_string(channels[j]) + "]";
        }
        source += "), " + coords + ");\n";
    };
    write("", k.input, k.channels);
    if (k.imageOutput2.step)
        write("2", k.imageInput2, k.channels2);
    return source + "}\n";
}
std::string columnSource(unsigned countWord, Reduction mode) {
    std::string source =
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void "
        "specialized(texture2d<uint,access::read> src [[texture(0)]], "
        "texture2d<uint,access::write> dst [[texture(1)]], constant uint* params "
        "[[buffer(2)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]], "
        "uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]], uint "
        "group [[threadgroup_position_in_grid]]) {\n    uint count=params[" +
        std::to_string(countWord) + "], total=0;\n";
    if (mode == Reduction::Tiled8)
        // Each SIMD32 covers eight columns by four rows. After the barrier
        // transpose the partial sums: one SIMD group finishes each column.
        source += R"(    uint col=lane%8, x=group*8+col;
    if(x<src.get_width()) {
#pragma unroll 2
        for(uint y=sg*4+lane/8;y<count;y+=64) total+=src.read(uint2(x,y)).x;
    }
    total+=simd_shuffle_xor(total,8);
    total+=simd_shuffle_xor(total,16);
    threadgroup uint partial[16][8];
    if(lane<8) partial[sg][col]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg>=8) return;
    total=simd_sum(lane<16 ? partial[lane][sg] : 0u);
    x=group*8+sg;
    if(lane!=0 || x>=src.get_width()) return;
)";
    else if (mode == Reduction::Tiled)
        // A SIMD32 group covers four adjacent columns and eight rows. XOR
        // exchanges keep the two column bits fixed. All lanes hit the barrier.
        source += R"(    uint col=lane%4, x=group*4+col;
    bool valid=x<src.get_width();
    if(valid)
        for(uint y=sg*8+lane/4;y<count;y+=groups*8) total+=src.read(uint2(x,y)).x;
    total+=simd_shuffle_xor(total,4);
    total+=simd_shuffle_xor(total,8);
    total+=simd_shuffle_xor(total,16);
    threadgroup uint partial[32][4];
    if(lane<4) partial[sg][col]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg!=0 || lane>=4 || !valid) return;
    for(uint row=1;row<groups;++row) total+=partial[row][col];
)";
    else if (mode == Reduction::Group)
        source += R"(    uint x=group;
    for(uint y=sg*32+lane;y<count;y+=groups*32) total+=src.read(uint2(x,y)).x;
    total=simd_sum(total);
    threadgroup uint partial[32];
    if(lane==0) partial[sg]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg!=0) return;
    total=simd_sum(lane<groups ? partial[lane] : 0u);
    if(lane!=0)return;
)";
    else if (mode == Reduction::SIMD)
        source += "    uint x=group;\n    for(uint y=lane;y<count;y+=32) "
                  "total+=src.read(uint2(x,y)).x;\n    total=simd_sum(total);\n    if(lane!=0)return;\n";
    else
        source += "    uint x=i;\n    for(uint y=0;y<count;++y) total+=src.read(uint2(x,y)).x;\n";
    return source + "    dst.write(uint4(total),uint2(x,0));\n}\n";
}
struct Lower {
    Kernel kernel{Route::Metal};
    std::map<uint32_t, Value> values;
    std::string body;
    std::string preservedBody;
    bool bufferSeen = false;
    bool wholeRawFill = false;
    Reduction mode = Reduction::Direct;
    Coverage *coverage = nullptr;
    std::string guard;
    const Record *packedLoad = nullptr;
    void uniform(const Record &r) {
        require(!kernel.image && r.width <= 4 && r.displacement <= 65536);
        auto &b = kernel.uniform;
        require(!b.step || (b.table == r.table && b.offset == r.offset));
        b = {r.table, r.offset, std::max(b.step, r.displacement + 4 * r.width)};
        for (unsigned j = 0; j < r.width; ++j)
            put(r.dst[j],
                {Kind::Param, r.displacement / 4 + j, "params[" + to_string(r.displacement / 4 + j) + "]"});
    }
    void predicate(const Record &r) {
        require(!kernel.image && kernel.rows == 1);
        bufferSeen = true;
        kernel.guarded = true;
        guard = get(r.src[0]).msl() + " > " + get(r.src[1]).msl();
        if (mode == Reduction::Packed) {
            auto limit = get(r.src[0]), index = get(r.src[1]);
            require(limit.kind == Kind::Literal && index.kind == Kind::Linear && index.number == 1 &&
                    !kernel.input.step && kernel.threads == 64);
            kernel.limitX = limit.number;
        } else if (mode == Reduction::Direct)
            body += "    if (!(" + guard + ")) return;\n";
        else
            body += "    uint contribution=0;\n    if (" + guard + ") {\n";
    }
    void atomicAdd(const Record &r) {
        require(!kernel.image);
        // Exclusive, non-aliasing accumulator. No lane consumes an atomic
        // result. Unsigned addition is associative modulo 2^32, including
        // zero contributions from inactive lanes on either side of a barrier.
        auto address = get(r.src[0]);
        require(kernel.guarded || (kernel.single && mode == Reduction::Direct));
        require(!kernel.output.step && address.kind == Kind::Literal && r.stride == 4 && !r.displacement &&
                address.number < UINT32_MAX / 4);
        kernel.atomicBytes = 4 * (address.number + 1);
        kernel.output = {r.table, r.offset, 4};
        auto sum = get(r.src[1]).msl();
        auto dest = "out+" + address.msl();
        if (mode != Reduction::Direct) {
            if (mode == Reduction::Packed) {
                require(packedLoad && packedLoad->dst[0] == r.src[1] && !kernel.uniform.step);
                kernel.packed = true;
                // The caller launches exactly one thread per four original
                // lanes. Even a limit beyond the dispatch cannot read past it.
                body = "    uint b=i*4, contribution=0, limit=" + to_string(kernel.limitX) + R"(u;
    if(b+3<limit) {
        uint4 v=((device const uint4*)in)[i];
        contribution=v.x+v.y+v.z+v.w;
    } else {
        for(uint j=b;j<limit;++j) contribution+=in[j];
    }
)";
            } else
                body += "    contribution=" + sum + ";\n    }\n";
            body += "    uint total=simd_sum(contribution);\n";
            if (mode == Reduction::Group) {
                require(kernel.threads % 32 == 0);
                body += "    threadgroup uint scratch[32];\n"
                        "    if (lane==0) scratch[sg]=total;\n"
                        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                        "    if (sg!=0) return;\n"
                        "    total=simd_sum(lane<groups ? scratch[lane] : 0u);\n";
            }
            body += "    if (lane!=0 || total==0) return;\n";
            sum = "total";
        }
        body += "    atomic_fetch_add_explicit(" + dest + ", " + sum + ", memory_order_relaxed);\n";
    }
    Value get(uint64_t arg) const {
        if (arg >> 32)
            return {Kind::Literal, uint32_t(arg)};
        auto it = values.find(arg);
        require(it != values.end());
        return it->second;
    }
    void put(uint32_t dst, Value v) {
        if (v.kind == Kind::Data || v.kind == Kind::Index) {
            auto name = "v" + to_string(dst);
            body += "    uint " + name + " = " + v.expr + ";\n";
            v.expr = name;
        }
        require(values.emplace(dst, v).second);
    }
    Value alu(const Record &r, std::span<const uint32_t> constants) const {
        std::string_view op = r.name;
        if (op == "group_z")
            return {Kind::Layer};
        if (op == "local_z")
            return {Kind::Literal, 0};
        if (op == "local")
            return {Kind::Local};
        if (op == "group")
            return {Kind::Group};
        if (op == "local_y")
            return {Kind::Local, 1};
        if (op == "group_y")
            return {Kind::Group, 1};
        if (op == "table")
            return {Kind::Table};
        if (op == "constant") {
            require(r.table < constants.size());
            return {Kind::Literal, constants[r.table]};
        }
        auto a = get(r.src[0]);
        if (op == "ds_swizzle_b32") {
            require(kernel.sampled);
            if (a.kind == Kind::Average) {
                require(r.width == 2 || r.width == 16 || r.width == 18);
                return {Kind::QuadNeighbors, a.number, {}, 1u << r.width};
            }
            require(a.kind == Kind::Channel && (r.width == 1 || r.width == 8 || r.width == 9));
            return {Kind::Neighbors, a.number, {}, 1u << r.width};
        }
        if (op == "v_readfirstlane_b32") {
            require(kernel.single);
            return a;
        }
        if (op == "s_movk_i32" || op == "s_mov_b32" || (op == "v_mov_b32" && r.width == 1))
            return a;
        if (op == "v_cvt_f32_u32" && r.width == 1) {
            require((a.kind == Kind::Linear && a.number == 1) || a.kind == Kind::Row ||
                    a.kind == Kind::Layer);
            return {Kind::FloatAxis, a.kind == Kind::Linear ? 0u : a.kind == Kind::Row ? 1u : 2u};
        }
        auto b = get(r.src[1]);
        if (op == "v_lshrrev_b32" && r.width == 2 && a.kind == Kind::Literal &&
            (a.number >= 1 && a.number <= 3) && kernel.rows == 8 && kernel.threads == 8) {
            if (b.kind == Kind::Linear && b.number == 1)
                return {a.number == 1 ? Kind::HalfX : a.number == 2 ? Kind::QuarterX : Kind::EighthX};
            if (b.kind == Kind::Row)
                return {a.number == 1 ? Kind::HalfY : a.number == 2 ? Kind::QuarterY : Kind::EighthY};
        }
        // An 8x8 wave contains four disjoint 4x4 blocks. Encode the
        // representative lane of each block as a two-bit tile coordinate.
        if (op == "v_readlane_b32" && r.width == 2 && a.kind == Kind::QuadAverage &&
            b.kind == Kind::Literal) {
            require((b.number & ~36u) == 0);
            unsigned tile = (b.number >> 2 & 1) | (b.number >> 4 & 2);
            return {Kind::TileNeighbors, a.number, {}, 1u << tile};
        }
        if (op == "v_mul_legacy_f32" && r.width == 2 && a.kind == Kind::Literal && a.number == 0x3e800000 &&
            b.kind == Kind::TileNeighbors && b.neighbors == 15)
            return {Kind::TileAverage, b.number};
        // A fused quarter-scale multiply recreates the local 2x2 average
        // from the unscaled sum. Its old destination holds another quad.
        if (op == "v_fmac_f32" && r.width == 3 && a.kind == Kind::Literal && a.number == 0x3e800000 &&
            b.kind == Kind::Neighbors && b.neighbors == 0x303) {
            auto acc = get(r.src[2]);
            require(acc.kind == Kind::QuadNeighbors && acc.number == b.number && !(acc.neighbors & 1));
            return {Kind::QuadNeighbors, b.number, {}, acc.neighbors | 1};
        }
        if (op == "v_add_f32" && r.width == 2 &&
            (a.kind == Kind::QuadNeighbors || a.kind == Kind::TileNeighbors)) {
            require(b.kind == a.kind && a.number == b.number && !(a.neighbors & b.neighbors));
            return {a.kind, a.number, {}, a.neighbors | b.neighbors};
        }
        if (op == "v_mul_legacy_f32" && r.width == 2 && a.kind == Kind::Literal && a.number == 0x3e800000 &&
            b.kind == Kind::QuadNeighbors && b.neighbors == 0x50005)
            return {Kind::QuadAverage, b.number};
        if (op == "v_add_f32" && r.width == 2 && a.kind == Kind::Neighbors) {
            if (b.kind == Kind::Channel)
                b = {Kind::Neighbors, b.number, {}, 1};
            require(b.kind == Kind::Neighbors && a.number == b.number && !(a.neighbors & b.neighbors));
            return {Kind::Neighbors, a.number, {}, a.neighbors | b.neighbors};
        }
        if (op == "v_mul_legacy_f32" && r.width == 2 && a.kind == Kind::Literal && a.number == 0x3e800000 &&
            b.kind == Kind::Neighbors && b.neighbors == 0x303)
            return {Kind::Average, b.number};
        if (op == "v_cmp_gt_u32" && a.kind == Kind::Literal) {
            require((b.kind == Kind::Linear && b.number == 1) || b.kind == Kind::Row);
            return {b.kind == Kind::Row ? Kind::BoundY : Kind::BoundX, a.number};
        }
        if (op == "v_add_f32" && r.width == 2 && a.kind == Kind::Literal && a.number == 0x3f000000 &&
            b.kind == Kind::FloatAxis && b.number < 2)
            return {Kind::Center, b.number};
        if (op == "v_mul_legacy_f32" && r.width == 2 && a.kind == Kind::Param && b.kind == Kind::Center)
            return {Kind::Normalized, a.number * 2 + b.number};
        // Group*size+local is the grid coordinate on each axis. With no
        // EXEC writes, barriers, LDS or wave ops, the physical group is free.
        if (op == "v_lshl_add_u32" && r.width == 3) {
            require(a.kind == Kind::Group && b.kind == Kind::Literal && b.number < 32 &&
                    (1u << b.number) == (a.number ? kernel.rows : kernel.threads));
            auto local = get(r.src[2]);
            require(local.kind == Kind::Local && local.number == a.number);
            return {a.number ? Kind::Row : Kind::Linear, 1};
        }
        require(r.width == 2);
        if (op == "s_mul_i32")
            return {Kind::Data, 0, a.msl() + " * " + b.msl()};
        if (op == "s_min_u32" || op == "s_max_u32")
            return {Kind::Data, 0, std::string(op.substr(2, 3)) + "(" + a.msl() + ", " + b.msl() + ")"};
        if (op == "s_lshl_b32" || op == "s_lshr_b32")
            return {Kind::Data, 0, a.msl() + (op == "s_lshl_b32" ? " << (" : " >> (") + b.msl() + " & 31u)"};
        if (op == "s_sub_i32" || op == "v_sub_nc_u32")
            return {Kind::Data, 0, a.msl() + " - " + b.msl()};
        if (op == "s_and_b32" || op == "v_and_b32")
            return {Kind::Data, 0, a.msl() + " & " + b.msl()};
        if (op == "s_or_b32" || op == "v_or_b32")
            return {Kind::Data, 0, a.msl() + " | " + b.msl()};
        if (op == "s_xor_b32" || op == "v_xor_b32")
            return {Kind::Data, 0, a.msl() + " ^ " + b.msl()};
        if (op == "v_add_nc_u32" || op == "s_add_i32")
            return {Kind::Data, 0, a.msl() + " + " + b.msl()};
        if (op == "v_lshrrev_b32" || op == "v_lshlrev_b32") {
            require(a.kind == Kind::Literal && a.number < 32);
            if (op == "v_lshrrev_b32")
                return {Kind::Data, 0, b.msl() + " >> " + a.msl()};
            a.number = 1u << a.number;
        } else
            require(op == "v_mul_lo_u32");
        if (a.kind == Kind::Literal && b.kind == Kind::Linear) {
            require(uint64_t(a.number) * b.number <= UINT32_MAX);
            return {Kind::Linear, a.number * b.number};
        }
        return {Kind::Data, 0, a.msl() + " * " + b.msl()};
    }
    void image(const Record &r, bool store) {
        // A packed store must remain the only image operation.
        require(!kernel.image || !kernel.single || !kernel.output.step);
        auto x = get(r.src[0]), y = get(r.src[1]);

        std::string_view op = r.name;
        bool quarter = x.kind == Kind::QuarterX && y.kind == Kind::QuarterY;
        bool eighth = x.kind == Kind::EighthX && y.kind == Kind::EighthY;
        if (store && (quarter || eighth || (x.kind == Kind::HalfX && y.kind == Kind::HalfY))) {
            require(kernel.output.step && (bool(kernel.halfSize.step) == (quarter || eighth)) &&
                    (bool(kernel.quarterSize.step) == eighth) && !kernel.eighthSize.step && kernel.sampled &&
                    !kernel.guarded && r.width == 15 && r.stride == unsigned(kernel.array));
            if (kernel.array)
                require(get(r.displacement).kind == Kind::Layer);
            // The full and reduced outputs must use exactly the same channel
            // projection. Missing channels repeat red, never implicit alpha.
            for (unsigned j = 0; j < 4; ++j) {
                auto v = get(r.src[2 + j]);
                require(v.kind == (eighth    ? Kind::TileAverage
                                   : quarter ? Kind::QuadAverage
                                             : Kind::Average) &&
                        v.number == kernel.channels[j]);
                require(v.number == j || v.number == 0);
                kernel.mipChannels = std::max(kernel.mipChannels, v.number + 1);
            }
            for (unsigned j = 0; j < kernel.mipChannels; ++j)
                require(kernel.channels[j] == j);
            for (auto b : {kernel.input, kernel.output, kernel.uniform})
                require(b.table != r.table || b.offset != r.offset);
            auto step = kernel.mipChannels == 1 ? 4u : 16u;
            kernel.input.step = kernel.output.step = step;
            for (auto prev : {kernel.halfSize, kernel.quarterSize})
                require(!prev.step || prev.table != r.table || prev.offset != r.offset);
            (eighth    ? kernel.eighthSize
             : quarter ? kernel.quarterSize
                       : kernel.halfSize) = {r.table, r.offset, step};
            return;
        }
        if (op == "image_sample_l" || op == "image_sample_lz") {
            require(!kernel.image && x.kind == Kind::Normalized && y.kind == Kind::Normalized &&
                    !(x.number & 1) && (y.number & 1));
            kernel.reciprocalX = x.number / 2;
            kernel.reciprocalY = y.number / 2;
            if (op == "image_sample_l") {
                auto level = get(r.src[2]);
                if (level.kind == Kind::Literal) {
                    require(r.src[2] == 0x140400000ull && level.number == 0x40400000 && !r.stride &&
                            kernel.reciprocalX == kernel.reciprocalY);
                    kernel.sourceMip = 3;
                } else {
                    require(level.kind == Kind::Param);
                    kernel.lod = level.number;
                }
            }
            kernel.sampled = true;
            kernel.array = r.stride;
        } else if (r.packedXY) {
            require(store && kernel.single && !kernel.image && !r.stride && !kernel.guarded &&
                    x.kind == Kind::Literal && !x.number);
        } else {
            kernel.single = false;
            // Along a unit group axis, group * size + local == group.
            bool groupX = kernel.threads == 1 && x.kind == Kind::Group && x.number == 0;
            bool groupY = kernel.rows == 1 && y.kind == Kind::Group && y.number == 1;
            require(groupX || (x.kind == Kind::Linear && x.number == 1));
            require(groupY || y.kind == Kind::Row);
        }
        require(!bufferSeen && kernel.array == bool(r.stride));
        if (kernel.array) {
            auto z = get(r.displacement);
            require(store ? z.kind == Kind::Layer : (z.kind == Kind::FloatAxis && z.number == 2));
        }
        kernel.image = true;
        bool second = store ? kernel.output.step : kernel.input.step;
        if (second)
            require(!kernel.sampled && !kernel.guarded && !kernel.single && !kernel.array);
        auto &output = second ? kernel.imageOutput2 : kernel.output;
        auto &input = second ? kernel.imageInput2 : kernel.input;
        auto &binding = store ? output : input;
        require(!binding.step);
        for (auto bound : {kernel.input, kernel.output, kernel.imageInput2, kernel.imageOutput2})
            require(!bound.step || bound.table != r.table || bound.offset != r.offset);
        binding = {r.table, r.offset, kernel.sampled ? 4u : 8u};
        auto kind = second ? Kind::SecondChannel : Kind::Channel;
        auto &channels = second ? kernel.channels2 : kernel.channels;
        if (store) {
            require(r.width == 15);
            for (unsigned j = 0; j < 4; ++j) {
                auto v = get(r.src[2 + j]);
                require(v.kind == kind || (v.kind == Kind::Literal && !v.number));
                channels[j] = v.kind == kind ? v.number : 4;
            }
        } else {
            unsigned dst = 0;
            for (unsigned j = 0; j < 4; ++j)
                if (r.width & (1u << j))
                    put(r.dst[dst++], {kind, j});
        }
    }
    void buffer(const Record &r, bool store) {
        require(!kernel.image && kernel.rows == 1);
        bufferSeen = true;
        auto addr = get(r.src[0]);
        bool typed = std::string_view(r.name) == "buffer_store_format_xyzw";
        if (typed)
            require(store && r.stride == 4 && !r.displacement && r.width == 4 && mode == Reduction::Direct);
        if (store) {
            require(!kernel.output.step || kernel.r32Output == typed);
            kernel.r32Output = typed;
        }
        unsigned width = typed ? 1u : r.width;
        if (kernel.single || kernel.initializer) {
            // Fixed byte intervals in a single active lane. No intervening
            // observers or other groups can race these writes.
            require(addr.kind == Kind::Literal && width >= 1 && width <= 4 && r.displacement % 4 == 0 &&
                    r.stride);
            if (std::string_view(r.name) == "buffer_load_format_x") {
                require(r.stride == 4 && !r.displacement);
                kernel.r32Input = true;
            }
            uint64_t start = uint64_t(r.stride) * addr.number + r.displacement;
            uint64_t end = start + width * 4;
            require(start % 4 == 0 && end <= UINT32_MAX &&
                    (r.stride == 1 || r.displacement + 4 * width <= r.stride));
            bool second = store && kernel.output.step &&
                          (kernel.output.table != r.table || kernel.output.offset != r.offset);
            auto &b = second ? kernel.secondOutput : store ? kernel.output : kernel.input;
            require(!b.step || (b.table == r.table && b.offset == r.offset));
            b = {r.table, r.offset, std::max(b.step, unsigned(end))};
            for (unsigned j = 0; j < width; ++j) {
                auto idx = to_string(start / 4 + j);
                if (store)
                    body +=
                        (second ? "    other[" : "    out[") + idx + "] = " + get(r.src[j + 1]).msl() + ";\n";
                else
                    put(r.dst[j], {Kind::Data, 0, "in[" + idx + "]"});
            }
            return;
        }
        if (addr.kind == Kind::Index && store) {
            require(!kernel.output.step && kernel.input.step == 8 && r.stride == 4 && !r.displacement &&
                    width == 1 && std::string_view(r.name) == "buffer_store_dword");
            kernel.output = {r.table, r.offset, 4};
            kernel.scatter = true;
            body += "    out[" + addr.msl() + "] = " + get(r.src[1]).msl() + ";\n";
            return;
        }
        require(addr.kind == Kind::Linear && width >= 1 && width <= 4);
        std::string name = store ? "buffer_store_dword" : "buffer_load_dword";
        if (width > 1)
            name += "x" + to_string(width);
        require(typed || name == r.name);
        uint64_t step = uint64_t(addr.number) * r.stride;
        // Every access lies wholly inside a lane-private interval. This also
        // excludes record overlap, misaligned dwords and 32-bit wraparound
        // when combined with the launch-time size check in accepts().
        require(step <= UINT32_MAX && step % 4 == 0 && r.displacement % 4 == 0 &&
                uint64_t(r.displacement) + 4 * width <= step);
        if (r.stride != 1)
            require(r.displacement + 4 * width <= r.stride);
        Binding b{r.table, r.offset, uint32_t(step)};
        auto &binding = store ? kernel.output : kernel.input;
        require(!binding.step || binding == b);
        if (store) {
            // Exactly one raw store covers [x*step, (x+1)*step). A second
            // store invalidates the proof, even if it uses the same binding.
            wholeRawFill = !binding.step && !typed && r.stride == 1 && !r.displacement && step == 4 * width &&
                           std::ranges::all_of(std::span(r.src).subspan(1, width),
                                               [&](auto arg) { return get(arg).kind == Kind::Literal; });
        }
        binding = b;
        if (mode == Reduction::Packed) {
            require(kernel.guarded && !store && !packedLoad && step == 4 && width == 1 && !r.displacement);
            packedLoad = &r;
        }
        auto index = [&](unsigned j) {
            return "i*" + to_string(step / 4) + "u+" + to_string(r.displacement / 4 + j) + "u";
        };
        // Keep the original three writes as the default. Only a single
        // terminal store is eligible to extend its footprint by one word.
        if (store && width == 3 && !r.displacement && step == 32 && !kernel.guarded &&
            kernel.input.step == 8 && kernel.threads == 64 && !kernel.uniform.step) {
            preservedBody = body + "    ((device uint4*)out)[2*i] = uint4(" + get(r.src[1]).msl() + ", " +
                            get(r.src[2]).msl() + ", " + get(r.src[3]).msl() + ", out[8*i+3]);\n";
        }
        // Vectorize only aligned full records. uint3 has 16-byte alignment
        // and must never overwrite the unobserved fourth word.
        bool wide = store && (width == 2 || width == 4) && step == 4 * width;
        if (wide) {
            auto type = "uint" + to_string(width);
            body += "    ((device " + type + "*)out)[i] = " + type + "(";
            for (unsigned j = 0; j < width; ++j)
                body += (j ? ", " : "") + get(r.src[j + 1]).msl();
            body += ");\n";
        } else
            for (unsigned j = 0; j < width; ++j) {
                if (store)
                    body += "    out[" + index(j) + "] = " + get(r.src[j + 1]).msl() + ";\n";
                else
                    put(r.dst[j], {step == 8 && !r.displacement && !j ? Kind::Index : Kind::Data, 0,
                                   "in[" + index(j) + "]"});
            }
    }
    Kernel columns(const ShaderIR &ir) {
        // Match the actual recurrence, including the zero-trip path and
        // backedge values. No EXEC changes or observable loop side effects.
        // Discover the zero-trip diamond by successor role, not block order.
        // entry -> empty | init -> loop -> loop | done; empty and done join.
        if (coverage)
            coverage->rejection = "loop:shape";
        auto &blocks = ir.blocks;
        require(mode != Reduction::Packed && kernel.rows == 1 && blocks.size() == 6 &&
                blocks[0].successors.size() == 2);
        auto jump = [&](unsigned from) {
            require(blocks[from].successors.size() == 1);
            return blocks[from].successors[0];
        };
        auto empty = blocks[0].successors[0], init = blocks[0].successors[1];
        auto loop = jump(init), exit = jump(empty);
        require(blocks[loop].successors.size() == 2 && blocks[loop].successors[0] == loop);
        auto done = blocks[loop].successors[1];
        require(jump(done) == exit && blocks[exit].successors.empty());
        std::array roles{0u, init, loop, done, empty, exit};
        std::ranges::sort(roles);
        require(std::ranges::adjacent_find(roles) == roles.end());
        for (auto id : roles) {
            require(!blocks[id].indirect && (id == loop || id == exit || blocks[id].joins.empty()));
            for (auto &inst : blocks[id].instructions)
                require(inst.guard == 1);
        }
        auto branch = [&](const Record &r, const Record *test, bool positive) {
            auto &block = blocks[r.block];
            require(test && r.index + 1 == block.instructions.size() && block.branch < ir.conditions.size());
            auto &node = ir.conditions[block.branch];
            require(node.atom == Condition::Atom::Uniform && node.argument == test->dst[0] &&
                    node.argument == r.src[0] && node.low == !positive && node.high == positive);
        };
        std::map<uint64_t, uint64_t> aliases;
        auto resolve = [&](uint64_t id) {
            while (aliases.contains(id))
                id = aliases.at(id);
            return id;
        };
        constexpr uint64_t zero = 1ull << 32u;
        const Record *load = nullptr, *store = nullptr, *step = nullptr, *sum = nullptr, *entryTest = nullptr,
                     *loopTest = nullptr, *param = nullptr, *local = nullptr;
        for (auto &r : std::span(ir.operations).subspan(1)) {
            auto block = r.block;
            std::string_view op = r.name;
            if (coverage)
                coverage->rejection = "loop:" + std::string(op);
            if (op == "table")
                continue;
            else if (op == "local" && !local)
                local = &r;
            else if (op == "s_mov_b32" || (op == "v_mov_b32" && r.width == 1))
                aliases.emplace(r.dst[0], resolve(r.src[0]));
            else if (op == "s_buffer_load_dword" && block == 0 && !param)
                param = &r;
            else if (op == "image_load" && block == loop && !load && r.width == 1 && !r.stride)
                load = &r;
            else if (op == "image_store" && block == exit && !store && !r.stride)
                store = &r;
            else if (op == "s_add_i32" && block == loop && !step)
                step = &r;
            else if (op == "v_add_nc_u32" && block == loop && !sum && r.width == 2)
                sum = &r;
            else if (op == "s_cmp_eq_u32" && block == 0 && !entryTest)
                entryTest = &r;
            else if (op == "s_cmp_eq_u32" && block == loop && !loopTest)
                loopTest = &r;
            else if (op == "s_cbranch_scc1" && block == 0)
                branch(r, entryTest, true);
            else if (op == "s_cbranch_scc0" && block == loop)
                branch(r, loopTest, false);
            else
                throw Unsupported{};
        }
        if (coverage)
            coverage->rejection = "loop:recurrence";
        require(local && param && load && store && step && sum && entryTest && loopTest);
        auto arg = [&](const Record *r, unsigned j) { return resolve(r->src[j]); };
        require(arg(entryTest, 0) == param->dst[0] && arg(entryTest, 1) == zero &&
                arg(loopTest, 0) == step->dst[0] && arg(loopTest, 1) == param->dst[0]);
        // WinMac stores phi operands in predecessor order, not branch order.
        auto incoming = [&](unsigned block, uint64_t result, unsigned from) {
            auto &b = blocks[block];
            auto pred = std::ranges::find(b.predecessors, from);
            require(pred != b.predecessors.end());
            for (auto &phi : b.joins)
                if (phi.result.value == result)
                    return resolve(phi.incoming[pred - b.predecessors.begin()]);
            throw Unsupported{};
        };
        auto y = arg(step, 0), acc = arg(sum, 1);
        require(incoming(loop, y, init) == zero && incoming(loop, y, loop) == step->dst[0] &&
                arg(step, 1) == zero + 1);
        require(incoming(loop, acc, init) == zero && incoming(loop, acc, loop) == sum->dst[0] &&
                arg(sum, 0) == load->dst[0]);
        require(arg(load, 0) == local->dst[0] && arg(load, 1) == y && arg(store, 0) == local->dst[0] &&
                arg(store, 1) == zero);
        auto output = arg(store, 2);
        require(incoming(exit, output, done) == sum->dst[0] && incoming(exit, output, empty) == zero);
        require(param->displacement <= 65532 &&
                (store->table != load->table || store->offset != load->offset) &&
                (store->table != param->table || store->offset != param->offset));
        kernel.image = kernel.columns = true;
        kernel.countWord = param->displacement / 4;
        kernel.input = {load->table, load->offset, 4};
        kernel.output = {store->table, store->offset, 4};
        kernel.uniform = {param->table, param->offset, param->displacement + 4};
        kernel.source = columnSource(kernel.countWord, mode);
        return kernel;
    }
    void initializer(const ShaderIR &ir, std::span<const uint32_t> constants, const Record &cmp) {
        require(mode == Reduction::Direct && kernel.rows == 1 && cmp.block == 0);
        auto &entry = ir.blocks.front();
        require(entry.branch < ir.conditions.size() && entry.successors.size() == 2);
        auto &condition = ir.conditions[entry.branch];
        bool lane = std::string_view(cmp.name) == "v_cmpx_eq_u32";
        require(condition.argument == cmp.dst[0] && condition.low == lane && condition.high == !lane &&
                condition.atom == (lane ? Condition::Atom::Lane : Condition::Atom::Uniform));
        require(lane || kernel.single);
        kernel.initializer = true;
        auto taken = entry.successors[0], fallthrough = entry.successors[1];
        bool branched = false, alternate = false;
        for (auto &r : std::span(ir.operations).subspan(1)) {
            std::string_view op = r.name;
            if (&r == &cmp)
                continue;
            if (op == (lane ? "s_cbranch_execz" : "s_cbranch_scc1")) {
                require(r.block == 0 && r.src[0] == cmp.dst[0] && r.index == cmp.index + 1);
                auto lhs = get(cmp.src[0]), rhs = get(cmp.src[1]);
                if (lane) {
                    require(lhs.kind == Kind::Literal && !lhs.number && rhs.kind == Kind::Local &&
                            !rhs.number);
                    if (!kernel.single)
                        body += "    if(i!=0u) return;\n";
                } else {
                    require(lhs.kind == Kind::Param && rhs.kind == Kind::Literal);
                    body += "    if(" + lhs.msl() + " == " + rhs.msl() + ") {\n";
                }
                branched = true;
                continue;
            }
            if (branched && !lane) {
                if (r.block == taken && !alternate) {
                    require(kernel.output.step);
                    body += "    } else {\n";
                    alternate = true;
                }
                require(r.block == (alternate ? taken : fallthrough));
            }
            if (op == "s_buffer_load_dword" && !branched && !lane)
                uniform(r);
            else if (op.starts_with("buffer_store_dword") && branched) {
                require(r.stride == 1 && r.src[0] == (1ull << 32u));
                buffer(r, true);
            } else if (op == "table" || op == "local" || op == "s_mov_b32" || op == "v_mov_b32")
                put(r.dst[0], alu(r, constants));
            else
                throw Unsupported{};
        }
        require(branched && (lane || alternate));
        if (alternate)
            body += "    }\n";
    }
    Kernel run(const ShaderIR &ir, std::span<const uint32_t> constants) {
        std::span records(ir.operations);
        kernel.threads = records.front().width;
        kernel.rows = records.front().stride;
        require(std::has_single_bit(kernel.threads) && std::has_single_bit(kernel.rows) &&
                uint64_t(kernel.threads) * kernel.rows <= 1024);
        kernel.single = kernel.threads == 1 && kernel.rows == 1;
        auto &entry = ir.blocks.front();
        auto cmp = std::ranges::find_if(records, [](const Record &r) {
            std::string_view name = r.name;
            return name == "v_cmpx_eq_u32" || name == "s_cmp_lg_u32";
        });
        if (cmp != records.end()) {
            if (coverage)
                coverage->rejection = "lower:initializer";
            initializer(ir, constants, *cmp);
            records = records.first(1);
        } else if (ir.blocks.size() != 1 &&
                   (ir.blocks.size() != 3 || entry.instructions.empty() ||
                    ir.opcodes[entry.instructions.back().opcode] != "s_cbranch_execz"))
            return columns(ir);
        require(mode != Reduction::Tiled && mode != Reduction::Tiled8);
        for (auto &r : records.subspan(1)) {
            std::string_view op = r.name;
            if (coverage)
                coverage->rejection = "lower:" + std::string(op);
            require(!kernel.atomicBytes && !kernel.scatter);
            if (op == "s_cbranch_execz") {
                auto x = get(r.src[0]), y = get(r.src[1]);
                if (x.kind == Kind::BoundY)
                    std::swap(x, y);
                require(x.kind == Kind::BoundX && y.kind == Kind::BoundY && !kernel.image && !bufferSeen);
                kernel.limitX = x.number;
                kernel.limitY = y.number;
                kernel.guarded = true;
            } else if (op == "v_cmpx_gt_u32")
                predicate(r);
            else if (op == "v_cmp_gt_f32") {
                // Unsampled RGBA16Uint channel bits denote +0 or a positive
                // subnormal as f32. A positive normal beats both, even with FTZ.
                auto threshold = get(r.src[0]);
                require(kernel.image && !kernel.sampled && !kernel.guarded &&
                        threshold.kind == Kind::Literal && threshold.number >= 0x00800000u &&
                        threshold.number < 0x7f800000u && get(r.src[1]).kind == Kind::Channel);
                put(r.dst[0], {Kind::TrueMask, r.dst[0]});
                put(r.dst[1], {Kind::TrueMask, r.dst[0]});
            } else if (op == "v_cndmask_b32") {
                require(r.width == 4);
                auto lo = get(r.src[2]), hi = get(r.src[3]), selected = get(r.src[1]);
                require(lo.kind == Kind::TrueMask && hi.kind == Kind::TrueMask && lo.number == hi.number &&
                        selected.kind == Kind::Channel);
                put(r.dst[0], selected);
            } else if (op == "buffer_atomic_add")
                atomicAdd(r);
            else if (op.starts_with("s_buffer_load"))
                uniform(r);
            else if (op.starts_with("buffer_"))
                buffer(r, op.starts_with("buffer_store_"));
            else if (op.starts_with("image_"))
                image(r, op == "image_store");
            else
                put(r.dst[0], alu(r, constants));
        }
        if (coverage)
            coverage->rejection = "contract";
        auto [t, o, s] = kernel.output;
        require(s && (!kernel.input.step || kernel.input.table != t || kernel.input.offset != o));
        require(mode == Reduction::Direct || kernel.atomicBytes);
        auto u = kernel.uniform;
        require(!u.step || (u.table != t || u.offset != o));
        if (kernel.image) {
            require(kernel.sampled == bool(u.step));
            require(!kernel.imageInput2.step || kernel.imageOutput2.step);
            require(!kernel.imageOutput2.step || bool(kernel.input.step) == bool(kernel.imageInput2.step));
            require(!kernel.sourceMip || (kernel.eighthSize.step && kernel.mipChannels == 2));
            if (kernel.halfSize.step) {
                // The four source lanes have the same neighborhood (XOR
                // 0,1,8,9). Under acceptsMip each possible writer agrees;
                // assign one thread to the quad, removing all lane exchanges.
                std::string projection;
                for (auto channel : kernel.channels)
                    projection += "rgba"[channel];
                std::string texture =
                    kernel.array ? "texture2d_array<float,access::" : "texture2d<float,access::";
                std::string layer = kernel.array ? ",p.z" : "";
                auto &src = kernel.source;
                src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(" + texture +
                      "read> src [[texture(0)]]," + texture + "write> dst [[texture(1)]]," + texture +
                      "write> mip [[texture(2)]],";
                auto [gx, gy] = kernel.mipGroup();
                if (kernel.quarterSize.step) {
                    // Build coordinates from SIMD indices explicitly. Each SIMD
                    // group owns complete pairs of rows; no cross-group reads.
                    src += texture +
                           "write> small [[texture(3)]],uint3 group [[threadgroup_position_in_grid]],"
                           "uint lane [[thread_index_in_simdgroup]], uint sg "
                           "[[simdgroup_index_in_threadgroup]]) {\n";
                    src += "    constexpr uint W=" + to_string(gx) + ", H=" + to_string(gy) + ";\n";
                    src += "    uint3 p=group*uint3(W,H,1)+uint3(lane%W,(sg*32+lane)/W,0);\n";
                } else
                    src += "uint3 p [[thread_position_in_grid]]) {\n";
                src += "    float4 total=0;\n    for(uint i=0;i<4;i++) {\n        uint2 "
                       "q=p.xy*2+uint2(i&1,i>>1);\n";
                std::string readArgs = kernel.sourceMip ? "," + to_string(kernel.sourceMip) : layer;
                src += "        float4 x=src.read(q" + readArgs + ")." + projection + ";\n";
                src += "        dst.write(x,q" + layer + ");\n        total+=x;\n    }\n";
                src += "    mip.write(total*0.25f,p.xy" + layer + ");\n";
                if (kernel.quarterSize.step) {
                    src += "    total+=simd_shuffle_xor(total,1);\n    "
                           "total+=simd_shuffle_xor(total,ushort(W));\n";
                    src += "    if(((p.x|p.y)&1)==0) small.write(total*0.0625f,p.xy/2" + layer + ");\n";
                }
                src += "}\n";
                if (kernel.eighthSize.step) {
                    auto &tail = kernel.mipTail;
                    tail = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(" +
                           texture + "read> small [[texture(3)]]," + texture +
                           "write> dst [[texture(4)]],uint3 p [[thread_position_in_grid]]) {\n";
                    tail += "    float4 total=0;\n    for(uint i=0;i<4;i++) {\n        uint2 "
                            "q=p.xy*2+uint2(i&1,i>>1);\n";
                    tail += "        total+=small.read(q" + layer + ");\n    }\n";
                    tail += "    dst.write(total*0.25f,p.xy" + layer + ");\n}\n";
                }
            } else
                kernel.source = imageSource(kernel);
            return kernel;
        }
        require(kernel.rows == 1 && (!kernel.guarded || !guard.empty()));
        kernel.source = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(device "
                        "const uint* in [[buffer(0)]], device ";
        kernel.source += kernel.atomicBytes ? "atomic_uint" : "uint";
        kernel.source += "* out [[buffer(1)]], ";
        if (kernel.secondOutput.step) {
            require(kernel.single && !kernel.initializer && !kernel.guarded && !kernel.r32Output &&
                    !kernel.input.step && !u.step);
            kernel.source += "device uint* other [[buffer(3)]], ";
        }
        if (u.step)
            kernel.source += "device const uint* params [[buffer(2)]], ";
        if (mode != Reduction::Direct)
            kernel.source +=
                "uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint "
                "groups [[simdgroups_per_threadgroup]], ";
        kernel.source += "uint i [[thread_position_in_grid]]) {\n";
        if (!preservedBody.empty() && std::string_view(records.back().name) == "buffer_store_dwordx3" &&
            std::ranges::count_if(records, [](const Record &r) {
                return std::string_view(r.name).starts_with("buffer_store");
            }) == 1)
            kernel.preservedSource = kernel.source + preservedBody + "}\n";
        kernel.source += body + "}\n";
        // Linear is the original global X. Even the largest legal dispatch
        // must not wrap its byte address *before* the descriptor bounds test.
        // Other Y/Z planes only repeat the same literal writes to the same X.
        if (wholeRawFill && ir.blocks.size() == 1 && !kernel.single && !kernel.initializer &&
            !kernel.input.step && !u.step && !kernel.atomicBytes && !kernel.scatter && !kernel.guarded &&
            !kernel.secondOutput.step && (uint64_t(1) << 20) * kernel.threads * s <= UINT32_MAX) {
            kernel.indirectSource =
                "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized("
                "device uint* out [[buffer(1)]], constant uint &capacity [[buffer(2)]], "
                "uint3 gid [[thread_position_in_grid]]) {\n"
                "    if (gid.y || gid.z || gid.x >= capacity) return;\n"
                "    uint i = gid.x;\n" +
                body + "}\n";
        }
        return kernel;
    }
};
} // namespace
// Validate WinMac's register SSA independently of the frontend numbering.
// A read before a local definition requires the same value at the end of
// *each* predecessor. A phi instead requires its edge-specific value there.
// Memoizing those obligations bounds the work even for cyclic graphs.
bool ShaderIR::validSSA() const {
    if (blocks.empty() || !blocks.front().predecessors.empty())
        return false;
    using State = std::array<uint32_t, 513>;
    std::vector<State> exits(blocks.size());
    std::vector<std::pair<uint32_t, RegisterValue>> pending;
    std::vector<uint32_t> definitions;
    auto valid = [](RegisterValue v) {
        return (v.reg < 128 || (v.reg >= 256 && v.reg <= 512)) && v.value != UINT32_MAX;
    };
    for (size_t i = 0; i < blocks.size(); ++i) {
        auto &b = blocks[i];
        auto &state = exits[i];
        state.fill(UINT32_MAX);
        auto define = [&](RegisterValue v) {
            if (!valid(v))
                return false;
            definitions.push_back(v.value);
            state[v.reg] = v.value;
            return true;
        };
        if (!i) {
            for (auto v : inputs)
                if (!valid(v) || state[v.reg] != UINT32_MAX || !define(v))
                    return false;
        } else if (b.predecessors.empty())
            return false;
        for (auto &phi : b.joins) {
            auto v = phi.result;
            if (!i || !valid(v) || state[v.reg] != UINT32_MAX || !define(v) ||
                phi.incoming.size() != b.predecessors.size())
                return false;
            for (size_t j = 0; j < b.predecessors.size(); ++j)
                pending.emplace_back(b.predecessors[j], RegisterValue{v.reg, phi.incoming[j]});
        }
        for (auto &inst : b.instructions) {
            if (inst.opcode >= opcodes.size())
                return false;
            for (auto v : inst.reads) {
                if (!valid(v))
                    return false;
                if (state[v.reg] == UINT32_MAX) {
                    if (!i)
                        return false;
                    for (auto prev : b.predecessors)
                        pending.emplace_back(prev, v);
                    state[v.reg] = v.value;
                } else if (state[v.reg] != v.value)
                    return false;
            }
            for (auto v : inst.writes)
                if (!define(v))
                    return false;
        }
    }
    std::ranges::sort(definitions);
    if (std::ranges::adjacent_find(definitions) != definitions.end())
        return false;
    while (!pending.empty()) {
        auto [i, v] = pending.back();
        pending.pop_back();
        if (i >= blocks.size() || !valid(v))
            return false;
        auto &end = exits[i][v.reg];
        if (end == v.value)
            continue;
        if (!i || end != UINT32_MAX)
            return false;
        end = v.value;
        for (auto prev : blocks[i].predecessors)
            pending.emplace_back(prev, v);
    }
    return true;
}
bool canLinkMaterial(const Kernel &vertex, const Kernel &fragment, const MaterialDraw &draw,
                     std::span<const uint32_t> params, std::span<const MaterialSlot> slots) {
    if (vertex.route != Route::Vertex || (!fragment.rasterMaterial && !vertex.fullscreenUV2) ||
        fragment.route != Route::Material || !std::has_single_bit(draw.width) ||
        !std::has_single_bit(draw.height) || draw.width > 16384 || draw.height > 16384 || draw.firstVertex ||
        draw.vertexCount != 3 || !draw.nonIndexedTriangle || !draw.unitViewport || !draw.noCull ||
        !draw.noCapture || !draw.singleSampleRGBA32 || !draw.fullWrites || !draw.noBlend ||
        !draw.noDepthStencil || !draw.noAlphaToOne || !draw.verifiedPointViews || !draw.immutable ||
        slots.size() != fragment.materialCount || params.size() < 32 || params[30] < params[31])
        return false;
    if (fragment.rasterMaterial &&
        (params.size() < 34 || params[4] != draw.width || draw.width != draw.height || (params[32] & 8)))
        return false;
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto &slot = slots[i];
        if (!slot.source || !slot.target || params[fragment.materialOffsets[i] / 4] != slot.index ||
            slot.index > UINT32_MAX / 32 || slot.index >= draw.textureHeapBytes / 32)
            return false;
        for (size_t j = 0; j < slots.size(); ++j) {
            if (slot.target == slots[j].source || (i != j && slot.target == slots[j].target) ||
                (slot.index == slots[j].index && slot.source != slots[j].source))
                return false;
        }
    }
    return true;
}
bool canBlitMaterial(const Kernel &vertex, const Kernel &fragment, const MaterialDraw &draw,
                     std::span<const uint32_t> params, std::span<const MaterialSlot> slots,
                     const ClearPass &pass) {
    return draw.blitCompatible && pass.fullOverwrite() && fragment.materialCount == 3 &&
           !fragment.rasterMaterial && draw.height == 1024 && (draw.width == 1024 || draw.width == 2048) &&
           !std::ranges::contains(fragment.materialOffsets, 48u) &&
           canLinkMaterial(vertex, fragment, draw, params, slots);
}
static std::optional<std::array<uint32_t, 8>> entityWords(const Kernel &vertex, const Kernel &fragment,
                                                          const EntityDraw &draw, const EntityBindings &b) {
    bool direct = fragment.entityDirect;
    if (vertex.route != Route::Vertex || (!direct && !vertex.fullscreenUV) ||
        fragment.route != Route::EntityMask || draw.firstVertex || draw.vertexCount != 3 ||
        !draw.nonIndexedTriangle || !draw.noCull || !draw.unobserved || !draw.unitViewport ||
        !draw.singleSampleRGBA32RG32 || !draw.fullWrites || !draw.noBlend || !draw.noDepthStencil ||
        !draw.noAlphaOverrides || !draw.preciseMath || !b.verifiedViews || !b.immutable || !b.disjoint ||
        b.ids.size() < 6 || b.flags.size() < 28 || b.dimensions.size() < 227 ||
        (direct ? (!b.exactBA || !b.safeDepth) : (!b.depthAllZero || (b.flags[27] & 3) != 2)))
        return {};
    uint64_t index = 12ull * b.ids[5] + 3;
    if (index > UINT32_MAX / 4 || index >= b.indices.size())
        return {};
    size_t base = (b.indices[index] >> 16) * 8;
    if (base + 4 >= b.records.size())
        return {};
    unsigned alpha = (b.records[base + 1] >> 16) & 255;
    if (!direct && alpha)
        return {};
    unsigned w = b.dimensions[225], h = b.dimensions[226];
    for (unsigned dim : {draw.width, draw.height, w, h})
        if (!dim || dim > 16384)
            return {};
    // Only the interpolating shader reads in whole-quad mode before restoring EXEC.
    unsigned width = direct ? draw.width : (draw.width + 1) & ~1u;
    unsigned height = direct ? draw.height : (draw.height + 1) & ~1u;
    for (size_t i = 0; i < b.extents.size(); ++i) {
        auto [x, y] = b.extents[i];
        if (x > 16384 || y > 16384 || x < (i < 3 ? width : w) || y < (i < 3 ? height : h))
            return {};
    }
    return std::array{b.records[base + 4], b.records[base] & 65535u, w, h, b.ids[5], b.flags[27], alpha, 0u};
}
std::optional<std::array<uint32_t, 4>> entityMask(const Kernel &vertex, const Kernel &fragment,
                                                  const EntityDraw &draw, const EntityBindings &b) {
    if (fragment.entityDirect)
        return {};
    auto words = entityWords(vertex, fragment, draw, b);
    if (!words)
        return {};
    return std::array{(*words)[0], (*words)[1], (*words)[2], (*words)[3]};
}
std::optional<std::array<uint32_t, 8>> directEntityMask(const Kernel &vertex, const Kernel &fragment,
                                                        const EntityDraw &draw, const EntityBindings &b) {
    if (!fragment.entityDirect)
        return {};
    return entityWords(vertex, fragment, draw, b);
}
std::optional<uint32_t> parityMask(const Kernel &vertex, const Kernel &fragment, const ParityDraw &draw,
                                   std::span<const uint32_t> params) {
    if (vertex.route != Route::Vertex || fragment.route != Route::Parity || !draw.width || !draw.height ||
        draw.width > 16384 || draw.height > 16384 || draw.firstVertex || draw.vertexCount != 3 ||
        !draw.nonIndexedTriangle || !draw.noCull || !draw.noCapture || !draw.singleSampleRGBA32Pair ||
        !draw.fullWrites || !draw.noBlend || !draw.noDepthStencil || !draw.noAlphaToOne ||
        !draw.matchingPixelCenters || params.size() < 8)
        return std::nullopt;
    uint32_t mask = 0;
    for (unsigned i = 0; i < 4; i++) {
        float value = std::bit_cast<float>(params[4 + i]);
        if (!std::isfinite(value))
            return std::nullopt;
        if (value >= 1.f)
            mask |= 1u << i;
    }
    return mask;
}
bool Kernel::canSkipParity(std::span<const uint32_t> params, bool immutableIdentitySrv,
                           bool noExternalEffects) const {
    if (!parityReject || route != Route::PixelFallback || !immutableIdentitySrv || !noExternalEffects ||
        params.size() < 8)
        return false;
    return std::ranges::all_of(params.subspan(4, 4), [](uint32_t bits) {
        float value = std::bit_cast<float>(bits);
        return std::isfinite(value) && value < 1.f;
    });
}
bool canClearParity(const Kernel &vertex, const Kernel &fragment, const ParityDraw &draw,
                    std::span<const uint32_t> params, const ClearPass &pass) {
    return pass.fullOverwrite() && parityMask(vertex, fragment, draw, params) == 15u;
}
std::string fullscreenSource(bool far) {
    std::string source = "#include <metal_stdlib>\nusing namespace metal;\n"
                         "vertex float4 fullscreen(uint i [[vertex_id]]) {\n"
                         "    return float4(i == 2 ? 3.0f : -1.0f, i == 1 ? -3.0f : 1.0f, ";
    source += far ? "1.0f" : "0.0f";
    return source + ", 1.0f);\n}\n";
}
static bool compatibleDepth(const Kernel &vertex, const DepthDraw &draw) {
    return vertex.route == Route::Vertex && draw.width && draw.height && draw.width <= 16384 &&
           draw.height <= 16384 && !draw.firstVertex && draw.vertexCount == 3 && draw.nonIndexedFullscreen &&
           draw.noCull && draw.noCapture && draw.singleSampleDepth32Only && draw.noBias && draw.lateTests &&
           draw.immutableInputs;
}
static bool alphaSurvives(const Kernel &alpha, const AlphaBindings &b) {
    unsigned guard = alpha.alphaGuard;
    if (alpha.route != Route::AlphaDepth || guard > 7 || !b.residentRGBA8 || !b.standardSampler ||
        !b.verifiedDescriptors || !b.unaliased || b.scale.empty() || b.scale[0] != 0x3f800000u ||
        b.samplerHeapBytes < alpha.alphaSampler.offset + alpha.alphaSampler.step)
        return false;
    if (guard != 6) {
        uint64_t offset = uint64_t(b.indexOffset) + (guard == 7 ? 4 : 0);
        if ((guard == 7 && !b.arrayLayerZero) || offset > UINT32_MAX || offset % 4 ||
            offset / 4 >= b.indices.size())
            return false;
        auto index = b.indices[offset / 4];
        if (index != b.textureIndex || index > UINT32_MAX / 32 || index >= b.textureHeapBytes / 32)
            return false;
    }
    if (guard == 1)
        return b.minimumSampledAlpha >= std::bit_cast<float>(0x3eb4b4b5u) && b.minimumSampledAlpha <= 1.f;
    if ((guard == 2 || guard == 4 || guard == 5) && !b.verifiedRow2W)
        return false;
    if (guard == 3 || guard == 5) {
        unsigned span = alpha.alphaFactor.step;
        if (span < 4 || span % 4 || b.factor.size_bytes() < span || b.factor[span / 4 - 1] != 0x3f800000u)
            return false;
    }
    unsigned cutoffWord = guard == 2 ? 4 : 1;
    if (b.threshold.size() <= cutoffWord)
        return false;
    float cutoff = std::bit_cast<float>(b.threshold[cutoffWord]);
    return std::isfinite(cutoff) && cutoff <= 0;
}
bool canLinkAlpha(const Kernel &vertex, const Kernel &alpha, const DepthDraw &draw, const AlphaBindings &b) {
    if (alpha.alphaGuard == 2 || alpha.alphaGuard == 4 || alpha.alphaGuard == 5)
        return false; // The fullscreen UV export has no second row.
    return compatibleDepth(vertex, draw) && vertex.fullscreenUV && draw.unitViewport && draw.noDepthBounds &&
           draw.unobservedFragment && alphaSurvives(alpha, b);
}
unsigned meshAlphaThreads(const Kernel &mesh, const Kernel &alpha, MeshDraw draw,
                          std::span<const uint32_t> geometry, std::span<const uint32_t> vertices,
                          std::span<const float> object, std::span<const float> view,
                          const AlphaBindings &bindings) {
    if (!mesh.meshCascade || mesh.meshSkin || draw.noFragment || !draw.verifiedAlphaLink ||
        !alphaSurvives(alpha, bindings))
        return 0;
    // The verified fragment has no surviving effects. Retain the original attribute span checks.
    draw.noFragment = draw.unobservedParameters = true;
    return mesh.meshThreads(draw, geometry, vertices, object, view);
}
bool canLinkRadial(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw,
                   std::span<const uint32_t> params) {
    if (depth.route != Route::Radial || !compatibleDepth(vertex, draw) || !vertex.fullscreenUV ||
        !draw.unitViewport || params.size_bytes() < 432)
        return false;
    auto f = [&](size_t offset) { return std::bit_cast<float>(params[offset / 4]); };
    if (depth.radialBypass && !(std::isfinite(f(424)) && f(424) <= 0))
        return false;
    // Row 1 is (U,V,0,1), W=1. Even helper lanes one pixel beyond
    // the viewport have bounded coordinates. Length is finite and >=0;
    // scale*(bias+length) >= 1. The absolute slope term is nonnegative,
    // so the saturated branch and the unselected default both export 1.
    return f(412) >= 1 && f(412) <= 2 && f(416) >= 1 && f(416) <= 2 && std::abs(f(420)) <= 2 &&
           std::abs(f(428)) <= 1;
}
static bool overwritesDepth(const DepthDraw &draw, const ClearPass &pass) {
    return draw.alwaysCompare && draw.depthWrites && draw.noDepthBounds && draw.unitDepthRange &&
           pass.fullOverwrite();
}
RadialPlan radialPlan(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw, const ClearPass &pass,
                      std::span<const uint32_t> params) {
    if (!canLinkRadial(vertex, depth, draw, params))
        return RadialPlan::Fallback;
    if (!draw.unobservedFragment || !draw.unitDepthRange || !draw.noDepthBounds)
        return RadialPlan::Fragment;
    if (overwritesDepth(draw, pass))
        return RadialPlan::Clear;
    // The replacement triangle has identical XY and W. Unit depth range,
    // no bias or clipping and Z=W preserve the explicit fragment depth 1.
    return RadialPlan::VertexOnly;
}
bool canLinkDepth(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw,
                  std::span<const uint32_t> frame, std::span<const uint32_t> threshold) {
    if (depth.route != Route::Depth || !compatibleDepth(vertex, draw) ||
        frame.size_bytes() < depth.depthFrame.step || threshold.empty() ||
        threshold.size_bytes() < depth.depthThreshold.step)
        return false;
    // (frame + 9) & 63 and bounded position XY keep every intermediate
    // finite. The last fract is at most 1, even allowing rounding. EXEC
    // discards only when threshold < noise, so equality also survives.
    auto t = std::bit_cast<float>(threshold.front());
    return std::isfinite(t) && t >= 1.f;
}
std::optional<double> depthClear(const Kernel &vertex, const Kernel &depth, const DepthDraw &draw,
                                 const ClearPass &pass, std::span<const uint32_t> frame,
                                 std::span<const uint32_t> threshold) {
    if (!overwritesDepth(draw, pass) || !canLinkDepth(vertex, depth, draw, frame, threshold))
        return std::nullopt;
    return vertex.fullscreenFar ? 1.0 : 0.0;
}
static bool compatibleTarget(const Kernel &fragment, const FullscreenDraw &draw) {
    bool scalar = fragment.colorWords == 1 && draw.onlyR32Float && draw.redOnly && !draw.onlyRGBA32Float &&
                  !draw.rgbaWrites;
    bool rgba = fragment.colorWords == 4 && draw.onlyRGBA32Float && draw.rgbaWrites && !draw.onlyR32Float &&
                !draw.redOnly;
    return draw.samples == 1 && draw.nonIndexedTriangle && draw.noCull && draw.noCapture &&
           (scalar || rgba) && draw.noBlend && draw.noDepthStencil;
}
static bool compatibleColor(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw) {
    return vertex.route == Route::Vertex && !draw.firstVertex && draw.vertexCount == 3 &&
           compatibleTarget(fragment, draw);
}
std::optional<unsigned> tileVertexBase(const Kernel &vertex, const Kernel &fragment, const TileDraw &draw,
                                       std::span<const uint32_t> dims, std::span<const uint32_t> divisor,
                                       std::span<const uint32_t> origins) {
    if (vertex.route != Route::TileVertex || vertex.tileType >= 64 || fragment.route != Route::Fragment ||
        !compatibleTarget(fragment, draw.raster) || draw.raster.firstVertex || draw.raster.vertexCount != 6 ||
        draw.firstInstance || !draw.instances || !draw.verifiedBindings || !draw.preciseMath ||
        !draw.exactReciprocals || dims.size() < 21 || divisor.size() < 3 || divisor[2] != 6)
        return std::nullopt;
    unsigned base = vertex.tileType;
    for (unsigned j = 0; j < 2; ++j) {
        float extent = std::bit_cast<float>(dims[17 + j]), scale = std::bit_cast<float>(dims[19 + j]);
        if (!(extent >= 32 && extent <= 16384) || extent != std::trunc(extent) ||
            !std::has_single_bit(unsigned(extent)) || !std::isnormal(scale) || scale <= 0 ||
            !std::isfinite(std::fma(131070.f, scale, -1.f)))
            return std::nullopt;
        base *= unsigned(extent) / 32;
    }
    uint64_t end = uint64_t(base) + draw.instances;
    if (end > origins.size() || end > (1ull << 30))
        return std::nullopt;
    return base;
}
static bool validAttributeStream(const Kernel &vertex, const Kernel &fragment, const AttributeDraw &draw,
                                 std::span<const float> stream) {
    const auto &r = draw.raster;
    if (vertex.route != Route::AttributeVertex || fragment.route != Route::Fragment ||
        !compatibleTarget(fragment, r) || !r.vertexCount || r.vertexCount % 3 || !draw.singleInstance ||
        !draw.immutable || draw.widths != vertex.attributeWidths || !draw.stride || draw.stride % 4)
        return false;
    for (size_t row = 0; row < draw.widths.size(); row++) {
        auto offset = draw.offsets[row];
        if (offset % 4 || offset > draw.stride || draw.widths[row] > (draw.stride - offset) / 4)
            return false;
    }
    if (vertex.positionRow >= draw.widths.size())
        return false;
    auto stride = draw.stride / 4;
    uint64_t end = uint64_t(r.firstVertex) + r.vertexCount;
    if (end > stream.size() / stride || end > UINT32_MAX / stride)
        return false;
    return true;
}
std::optional<std::vector<std::array<float, 2>>> batchPositions(const Kernel &vertex, const Kernel &fragment,
                                                                const AttributeDraw &draw,
                                                                std::span<const float> stream,
                                                                std::span<const float> params) {
    if (std::fegetround() != FE_TONEAREST || !draw.linearFloat4CBV || !vertex.batchStride ||
        !draw.verifiedBatchFetch || !draw.verifiedCBV || !draw.preciseMath ||
        !validAttributeStream(vertex, fragment, draw, stream) || vertex.batchRow >= draw.widths.size() ||
        draw.widths[vertex.positionRow] != 2 ||
        draw.widths[vertex.batchRow] != (vertex.batchNormalized ? 4u : 1u) || vertex.batchStride % 4 ||
        vertex.matrixWord + uint64_t(8) > vertex.batchStride / 4)
        return std::nullopt;
    auto valid = [](float x) { return std::bit_cast<uint32_t>(x) == 0 || std::isnormal(x); };
    unsigned stride = draw.stride / 4, xy = draw.offsets[vertex.positionRow] / 4;
    unsigned selector = draw.offsets[vertex.batchRow] / 4 + (vertex.batchNormalized ? 2 : 0);
    std::vector<std::array<float, 2>> positions;
    positions.reserve(draw.raster.vertexCount);
    for (size_t j = 0; j < draw.raster.vertexCount; ++j) {
        auto input = stream.subspan((draw.raster.firstVertex + j) * stride, stride);
        uint32_t b = std::bit_cast<uint32_t>(input[selector]);
        if (vertex.batchNormalized) {
            float z = input[selector];
            if (!(z >= 0 && z <= 1))
                return std::nullopt;
            b = uint32_t(z * 255.f + 0.5f);
            if (std::bit_cast<uint32_t>(float(b) / 255.f) != std::bit_cast<uint32_t>(z))
                return std::nullopt;
        }
        if (b > 255 || (b + 1) * uint64_t(vertex.batchStride) > params.size_bytes() || !valid(input[xy]) ||
            !valid(input[xy + 1]))
            return std::nullopt;
        auto &position = positions.emplace_back();
        for (unsigned axis = 0; axis < 2; ++axis) {
            auto m = params.subspan(b * (vertex.batchStride / 4) + vertex.matrixWord + axis * 4, 4);
            if (!valid(m[0]) || !valid(m[1]) || !valid(m[3]))
                return std::nullopt;
            float y = std::fma(input[xy + 1], m[1], m[3]);
            position[axis] = std::fma(input[xy], m[0], y);
            if (!valid(y) || !valid(position[axis]))
                return std::nullopt;
        }
    }
    return positions;
}
std::optional<std::array<uint32_t, 2>> attributeLayout(const Kernel &vertex, const Kernel &fragment,
                                                       const AttributeDraw &draw,
                                                       std::span<const float> stream,
                                                       std::span<const float> params) {
    if (vertex.batchStride || !draw.verifiedFloatFetch ||
        !validAttributeStream(vertex, fragment, draw, stream))
        return std::nullopt;
    auto &r = draw.raster;
    auto stride = draw.stride / 4, offset = draw.offsets[vertex.positionRow] / 4;
    uint64_t end = uint64_t(r.firstVertex) + r.vertexCount;
    auto valid = [](float x) { return std::isfinite(x) && std::fpclassify(x) != FP_SUBNORMAL; };
    bool diagonal = vertex.attributeTransform == 2;
    if (vertex.attributeTransform) {
        if (!draw.preciseMath || !draw.verifiedCBV || params.size_bytes() < vertex.uniform.step ||
            vertex.matrixWord > params.size() || params.size() - vertex.matrixWord < (diagonal ? 4u : 8u))
            return std::nullopt;
        params = params.subspan(vertex.matrixWord);
        if (!std::ranges::all_of(params.first(diagonal ? 4 : 8), valid))
            return std::nullopt;
    }
    for (size_t i = r.firstVertex; i < end; ++i) {
        auto p = stream.subspan(i * stride + offset, vertex.positionWords);
        if (!std::ranges::all_of(p, valid))
            return std::nullopt;
        if (!vertex.attributeTransform)
            continue;
        for (unsigned j = 0; j < 2; ++j) {
            if (diagonal) {
                if (!valid(std::fma(params[j], p[j], params[2 + j])))
                    return std::nullopt;
            } else {
                auto m = params.subspan(4 * j);
                float y = std::fma(m[1], p[1], m[3]);
                if (!valid(y) || !valid(std::fma(m[0], p[0], y)))
                    return std::nullopt;
            }
        }
    }
    return std::array{stride, offset};
}
bool canLinkFullscreen(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw) {
    return fragment.route == Route::Fragment && compatibleColor(vertex, fragment, draw);
}
bool canLinkUniform(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw,
                    std::span<const uint32_t> params) {
    if (fragment.route != Route::UniformFragment || !compatibleColor(vertex, fragment, draw) ||
        params.size() < 4)
        return false;
    if (fragment.glareZero) {
        auto bytes = fragment.uniform.step;
        return bytes >= 4 && bytes % 4 == 0 && params.size_bytes() >= bytes && params[bytes / 4 - 1] == 0;
    }
    return std::ranges::all_of(params.first(4), [](uint32_t bits) {
        return bits == 0 || std::isnormal(std::bit_cast<float>(bits));
    });
}
bool canClearFullscreen(const Kernel &vertex, const Kernel &fragment, const FullscreenDraw &draw,
                        const ClearPass &pass) {
    return canLinkFullscreen(vertex, fragment, draw) && pass.fullOverwrite();
}
std::optional<std::array<double, 4>> uniformClear(const Kernel &vertex, const Kernel &fragment,
                                                  const FullscreenDraw &draw, const ClearPass &pass,
                                                  std::span<const uint32_t> params) {
    if (!pass.fullOverwrite() || !canLinkUniform(vertex, fragment, draw, params))
        return std::nullopt;
    std::array<double, 4> color{};
    if (fragment.glareZero)
        return color;
    std::ranges::transform(params.first(4), color.begin(),
                           [](uint32_t bits) { return std::bit_cast<float>(bits); });
    return color;
}
bool ClearPass::fullOverwrite() const {
    return fullViewport && fullScissor && fullRenderArea && solidRasterization && unconditionalCoverage &&
           onlyDraw && unobserved && exclusiveTarget && store && singleLayer && noAlphaToOne;
}
unsigned Kernel::meshThreads(const MeshDraw &draw, std::span<const uint32_t> geometry,
                             std::span<const uint32_t> vertices, std::span<const float> object,
                             std::span<const float> view, MeshRemap mapping, std::span<const uint32_t> origin,
                             SkinBindings skin, MeshSelection selection) const {
    if (route != Route::Mesh ||
        ((meshCascade || meshLinear || meshPackedSkin) && !draw.unobservedParameters) || !draw.groups ||
        draw.groups > 65535 || !draw.directGrid || !draw.verifiedBindings || !draw.immutable ||
        !draw.depthOnly || !draw.noFragment || !draw.matchingRaster || !draw.preciseMath ||
        geometry.size() < 3 || vertices.size() < 32 || object.size() < 16 ||
        view.size() < (meshLinear ? 132u : 104u) || (meshLinear && origin.size() < 56))
        return 0;
    if (meshSelected && (draw.root & 0xf8000000u) != 0x10000000u)
        return 0;
    if (meshSkin && ((!meshPackedSkin && draw.root) || skin.base.size() < 13 || skin.palette.size() < 12))
        return 0;
    size_t records = geometry[0] & 0x1ffffu, base = 3 + 4 * records;
    if (!records || geometry.size() < base)
        return 0;
    std::span<const uint32_t> ids;
    // With no group expansion the optional limit is unreachable, even for bit 27.
    // For N=2^k the corrected reciprocal quotient is exact after the two fixups.
    if (meshPackedSkin) {
        if ((draw.root >> 29) || !mapping.words.empty() || !skin.exactReciprocal ||
            !std::has_single_bit(records))
            return 0;
    } else if (draw.root & (1u << 28)) {
        unsigned offset = (draw.root & 1023) * 32, first = (draw.root >> 6) & 0x1ffff0;
        if ((!meshSelected && meshIndirectSource.empty()) || !mapping.identityR32Uint ||
            mapping.heapRoot != meshConstantRoot + 2 || mapping.descriptorOffset != offset ||
            mapping.heapBytes < offset + 32 || mapping.words.size() < first + draw.groups)
            return 0;
        ids = mapping.words.subspan(first, draw.groups);
    } else if (draw.groups > records || !mapping.words.empty()) {
        return 0;
    }
    // Reject denormals and nonfinite values at each rounding point. The legacy
    // multiply returns positive zero for a zero operand. Keep translation separate.
    auto safe = [](float x) { return std::bit_cast<uint32_t>(x) == 0 || std::isnormal(x); };
    std::array<float, 3> camera{}, shift{};
    std::array<float, 2> tile{}, delta{};
    if (meshLinear) {
        for (unsigned j = 0; j < 3; ++j) {
            camera[j] = view[100 + j];
            shift[j] = std::bit_cast<float>(origin[52 + j]);
            if (!safe(camera[j]) || !safe(shift[j]))
                return 0;
            if (j < 2) {
                float scaled = camera[j] / 32.f;
                tile[j] = std::trunc(scaled);
                delta[j] = tile[j] - float(int16_t(origin[55] >> (16 * j)));
                if (!safe(scaled) || !safe(tile[j]) || !safe(delta[j]))
                    return 0;
            }
        }
        if (!safe(camera[2] - shift[2]))
            return 0;
    }
    const bool instanced = meshSelected || meshPackedSkin;
    auto scene = view;
    if (instanced && !meshLinear && !std::ranges::all_of(scene.subspan(52, 3), safe))
        return 0;
    view = view.subspan(meshLinear ? 116 : 88, 16);
    if ((!instanced && !std::ranges::all_of(object.first(16), safe)) || !std::ranges::all_of(view, safe))
        return 0;
    std::array<float, 3> scale, bias;
    for (unsigned j = 0; j < 3; ++j) {
        scale[j] = std::bit_cast<float>(vertices[28 + j]);
        bias[j] = std::bit_cast<float>(vertices[24 + j]);
        if (!safe(scale[j]) || !safe(bias[j]))
            return 0;
    }
    auto transform = [&](std::span<const float> m, std::array<float, 4> &v, bool objectSpace) {
        auto input = v;
        for (unsigned j = 0; j < (objectSpace && meshAffine ? 3u : 4u); ++j) {
            float x = m[j] == 0 || input[0] == 0 ? 0.f : m[j] * input[0];
            if (!safe(x))
                return false;
            x = std::fma(m[j + 4], input[1], x);
            if (!safe(x))
                return false;
            x = std::fma(m[j + 8], input[2], x);
            if (!safe(x))
                return false;
            v[j] = (objectSpace || meshAffine) ? x + m[j + 12] : std::fma(m[j + 12], input[3], x);
            if (!safe(v[j]))
                return false;
        }
        return true;
    };
    // A vertex ID selects the same frozen attributes and matrices throughout a
    // draw. At 72K references at least 1/9 must repeat (16-bit ID space).
    // Below this measured crossover avoid initializing or touching the 8 KiB map.
    constexpr unsigned reuseThreshold = 72 * 1024;
    auto groupIndex = [&](unsigned group) {
        return meshPackedSkin ? group & (unsigned(records) - 1) : ids.empty() ? group : ids[group] & 65535;
    };
    unsigned references = 0;
    if (!instanced && draw.groups >= reuseThreshold / 128) {
        for (unsigned g = 0; g < draw.groups && references < reuseThreshold; ++g) {
            unsigned index = groupIndex(g);
            if (index >= records)
                return 0;
            references += 1 + (geometry[3 + 4 * index] & 127);
        }
    }
    std::array<uint64_t, 1024> validated;
    bool reuse = references >= reuseThreshold;
    if (reuse)
        validated.fill(0);
    // No inter-lane dependencies remain. Suppress idle waves only in the
    // measured small-meshlet regime, and size for the entire draw.
    unsigned threadsNeeded = 32;
    for (unsigned group = 0; group < draw.groups; ++group) {
        unsigned index = groupIndex(group);
        if (index >= records)
            return 0;
        // A selected meshlet can repeat under different transforms. Do not cache
        // these positions by vertex ID alone, even for masked instances.
        std::array<float, 16> selected{};
        uint32_t paletteBase = meshSkin ? skin.base[12] : 0;
        if (instanced) {
            uint32_t instance = meshPackedSkin ? group >> std::countr_zero(records) : ids[group] >> 16;
            if ((meshSelected && instance >= 32768) || instance >= selection.objectIDs.size())
                return 0;
            unsigned key = selection.objectIDs[instance] & 65535;
            if (key >= object.size() / 16 || key / 32 >= selection.visibility.size())
                return 0;
            if (meshPackedSkin) {
                if (key >= skin.overrides.size())
                    return 0;
                if (skin.overrides[key] != UINT32_MAX)
                    paletteBase = skin.overrides[key];
            }
            auto rows = object.subspan(16 * key, 12);
            if (!std::ranges::all_of(rows, safe))
                return 0;
            std::ranges::copy(rows, selected.begin());
            for (unsigned j = 0; j < 3; ++j) {
                float tr = rows[4 * j + 3], off = tr - (meshLinear ? shift[j] : scene[52 + j]);
                if (!safe(off))
                    return 0;
                if (j < 2) {
                    float scaled = tr / 32.f, t = std::trunc(scaled);
                    float d =
                        t - float(int16_t((meshLinear ? origin[55] : std::bit_cast<uint32_t>(scene[55])) >>
                                          (16 * j)));
                    float adjusted;
                    if (meshPackedSkin) {
                        float tileOffset = 32.f * t, cellOffset = 32.f * d;
                        if (!safe(tileOffset) || !safe(cellOffset))
                            return 0;
                        adjusted = off - tileOffset;
                        off = adjusted + cellOffset;
                    } else {
                        adjusted = std::fma(-32.f, t, off);
                        off = std::fma(32.f, d, adjusted);
                    }
                    if (!safe(scaled) || !safe(t) || !safe(d) || !safe(adjusted) || !safe(off))
                        return 0;
                }
                selected[12 + j] = off;
            }
        }
        uint32_t a = geometry[3 + 4 * index], b = geometry[4 + 4 * index];
        unsigned nv = 1 + (a & 127), np = 1 + ((a >> 7) & 127);
        if (nv > 16 || np > 18)
            threadsNeeded = 128;
        size_t first = base + (b >> 16) + ((a & 0x8000) << 1);
        if (first + np > geometry.size())
            return 0;
        for (uint32_t t : geometry.subspan(first, np))
            if ((t & 127) >= nv || ((t >> 7) & 127) >= nv || ((t >> 14) & 127) >= nv)
                return 0; // The original culls this primitive, never wrap the index.
        size_t remap = 2 * (base + geometry[1]) + (b & 65535) + ((a & 0x4000) << 2);
        if (remap + nv > (1u << 30) || (remap + nv - 1) / 2 >= geometry.size())
            return 0;
        for (size_t i = remap; i < remap + nv; ++i) {
            uint32_t id = (geometry[i / 2] >> (16 * (i & 1))) & 65535;
            if (reuse) {
                auto &word = validated[id / 64];
                uint64_t bit = uint64_t{1} << (id % 64);
                if (word & bit)
                    continue;
                word |= bit; // Any failed check below immediately rejects the whole draw.
            }
            auto address = [id](uint32_t header) {
                return ((header >> 9) & 0x7fffff) + id * ((header >> 5) & 15);
            };
            // Even dead parameter exports require proof that their original fetches were valid.
            if ((meshCascade || (meshLinear && !meshNoUV)) &&
                address(vertices[3]) + ((vertices[3] & 15) == 2 ? 2 : 1) > vertices.size())
                return 0;
            if (meshCascade && address(vertices[1]) + ((vertices[1] & 15) == 6 ? 1 : 4) > vertices.size())
                return 0;
            size_t pos = address(vertices[0]);
            if (pos + 2 > vertices.size())
                return 0;
            uint32_t lo = vertices[pos], hi = vertices[pos + 1];
            uint32_t q[] = {lo >> 8, (lo & 255) | ((hi & 65535) << 8), hi >> 16};
            std::array<float, 4> v{};
            for (unsigned j = 0; j < 3; ++j) {
                v[j] = std::fma(float(q[j]), scale[j], bias[j]);
                if (!safe(v[j]))
                    return 0;
            }
            if (vertices[27] == 0)
                std::swap(v[0], v[2]);
            else if (vertices[27] == 1)
                std::rotate(v.begin(), v.begin() + 1, v.begin() + 3);
            if (meshSkin) {
                // The original always reads bone zero and terminates on a zero second weight.
                // Validate the full index load even though only its first component survives.
                size_t weights = address(vertices[6]), indices = address(vertices[8]);
                bool packedIndices = (vertices[8] & 15) == 5;
                if (weights >= vertices.size() || vertices[weights] != 255 ||
                    indices + (packedIndices ? 1 : 4) > vertices.size())
                    return 0;
                uint64_t bone = uint64_t(paletteBase) + (vertices[indices] & (packedIndices ? 255u : 4095u));
                if (bone >= skin.palette.size() / 12 || bone >= (1ull << 32) / 48)
                    return 0;
                auto input = v;
                for (unsigned j = 0; j < 3; ++j) {
                    auto row = skin.palette.subspan(12 * bone + 4 * j, 4);
                    if (!std::ranges::all_of(row, safe))
                        return 0;
                    float x = row[0] == 0 || input[0] == 0 ? 0.f : row[0] * input[0];
                    float y = std::fma(row[1], input[1], x);
                    float z = std::fma(row[2], input[2], y);
                    v[j] = z + row[3];
                    if (!safe(x) || !safe(y) || !safe(z) || !safe(v[j]))
                        return 0;
                }
            }
            if (!transform(instanced ? std::span<const float>(selected) : object, v, true))
                return 0;
            if (meshLinear) {
                for (unsigned j = 0; j < 2; ++j) {
                    float world = shift[j] + v[j], relative = world - camera[j];
                    float adjusted = std::fma(32.f, tile[j], relative);
                    v[j] = std::fma(-32.f, delta[j], adjusted);
                    if (!safe(world) || !safe(relative) || !safe(adjusted) || !safe(v[j]))
                        return 0;
                }
                v[2] -= camera[2] - shift[2];
                if (!safe(v[2]))
                    return 0;
            }
            if (!transform(view, v, false))
                return 0;
        }
    }
    return threadsNeeded;
}
static bool validD16View(CopyView view) {
    return view.allocation && view.identityRGBA16Uint && !(view.offset % 8) && !(view.bytes % 8) &&
           view.offset <= view.allocationBytes && view.bytes <= view.allocationBytes - view.offset;
}
std::optional<std::array<uint32_t, 2>> Kernel::d16ZeroRange(std::array<unsigned, 3> groups, CopyView dst,
                                                            std::span<const uint32_t> roots) const {
    if (route != Route::Metal || !d16ZeroRoot || threads != 64 || rows != 1 || !groups[0] ||
        groups[0] > 65535 || groups[1] != 1 || groups[2] != 1 || !validD16View(dst) ||
        output.table >= roots.size() || roots[output.table] % 32 || roots.size() < size_t(d16ZeroRoot) + 2)
        return {};
    // WinMac can substitute a stand-in for an unaligned typed UAV.
    uint32_t count = std::min(groups[0] * 64, roots[d16ZeroRoot + 1]);
    if (dst.offset % 16 || !count)
        return {};
    // Original element index: ((base << 3) + (x << 2)) >> 2. Bound both
    // the pre-shift sum and the final eight-byte element's byte offset.
    uint64_t base = 8ull * roots[d16ZeroRoot], last = base + 4ull * (count - 1);
    if (last > UINT32_MAX || last / 4 > UINT32_MAX / 8 || last / 4 >= dst.bytes / 8)
        return {};
    return std::array{uint32_t(base / 4), count};
}
std::string_view Kernel::typedCopySource() const {
    if (route != Route::Metal || d16Copy != 1)
        return {};
    // This is the byte-offset variant. The title adds before shifting, with
    // unsigned 32-bit wrap. Never hoist the shifts across GPU-produced offsets.
    return R"(#include <metal_stdlib>
using namespace metal;
#ifdef MARTINI_SHARED_VIEW
#define src dst
kernel void specialized(texture_buffer<uint, access::read_write> dst [[texture(0)]],
#else
kernel void specialized(texture_buffer<uint, access::read> src [[texture(0)]],
                        texture_buffer<uint, access::write> dst [[texture(1)]],
#endif
                        constant uint *p [[buffer(2)]], uint x [[thread_position_in_grid]]) {
    uint offset = x << 2;
    if (offset >= p[2]) return;
    uint from = (p[1] + offset) >> 2;
    uint to = (p[0] + offset) >> 2;
    if (to < dst.get_width())
        dst.write(from < src.get_width() ? src.read(from) : uint4(0), to);
}
)";
}
bool Kernel::acceptsCopy(unsigned groupsX, unsigned groupsY, CopyView src, CopyView dst,
                         std::span<const uint32_t> p) const {
    if (route != Route::Metal || !d16Copy || d16Copy > 4 || !groupsX || groupsX > 65535 || !groupsY ||
        groupsY > (d16Copy == 4 ? 65535u : 1u) || p.size() < (d16Copy == 4 ? 9u : 4u) || !validD16View(src) ||
        !validD16View(dst) || src.allocation == dst.allocation)
        return false;
    uint64_t limit = d16Copy == 3 ? 2ull * p[1] : (uint64_t(p[d16Copy == 4 ? 3 : 2]) + 3) / 4;
    if (!limit || limit > UINT32_MAX)
        return false;
    uint64_t count = std::min<uint64_t>(64 * groupsX, limit);
    uint64_t scale = d16Copy == 1 ? 1 : 8;
    uint64_t read = scale * p[d16Copy == 3 ? 2 : 1], write = scale * p[0];
    if (d16Copy == 4) {
        // Nonnegative pitches make the last live lane of the last row maximal.
        // The first destination stride is the smallest after rounding down.
        uint64_t y = groupsY - 1;
        if (p[6] + y > UINT32_MAX || (y && p[3] / 4 < count))
            return false;
        uint64_t row = (p[6] + y) * p[5];
        if (row > UINT32_MAX)
            return false;
        read += row + p[7];
        write += y * p[3];
    }
    auto fits = [count](uint64_t base, size_t bytes) {
        uint64_t last = base + 4 * (count - 1);
        return last <= UINT32_MAX && (last >> 2) < bytes / 8;
    };
    return fits(read, src.bytes) && fits(write, dst.bytes);
}
bool Kernel::acceptsTiles(unsigned width, unsigned height, unsigned baseMip, size_t groups,
                          std::span<const uint32_t> indices, std::span<const uint32_t> params) const {
    if (route != Route::Metal || !tileFill || baseMip || !groups || groups > 65535 || !width || !height ||
        width > 16384 || height > 16384 || params.size_bytes() < uniform.step)
        return false;
    size_t base = uniform.step ? params[6] : 0;
    size_t cols = (width + 15) / 16, tiles = cols * ((height + 15) / 16);
    if (groups > tiles || base + groups > indices.size() || base + groups > UINT32_MAX / 4)
        return false;
    std::vector<uint64_t> seen((tiles + 63) / 64);
    for (auto packed : indices.subspan(base, groups)) {
        unsigned x = packed & 65535, y = packed >> 16;
        if (x * 16 >= width || y * 16 >= height ||
            (!guarded && ((x + 1) * 16 > width || (y + 1) * 16 > height)))
            return false;
        size_t id = y * cols + x;
        auto bit = uint64_t{1} << (id % 64);
        if (seen[id / 64] & bit)
            return false;
        seen[id / 64] |= bit;
    }
    return true;
}
std::optional<double> Kernel::tileClear(unsigned width, unsigned height, unsigned baseMip, size_t groups,
                                        std::span<const uint32_t> indices, std::span<const uint32_t> params,
                                        const ClearPass &pass) const {
    // Distinct in-range tiles form a complete cover iff their count equals
    // the whole grid, including the final guarded row and column.
    if (!pass.renderableRGBA32Float || !pass.fullOverwrite() ||
        groups != (size_t(width) + 15) / 16 * ((size_t(height) + 15) / 16) ||
        !acceptsTiles(width, height, baseMip, groups, indices, params))
        return std::nullopt;
    return std::bit_cast<float>(tileBits);
}
bool Kernel::acceptsZeroClear(unsigned width, unsigned height, const ClearPass &pass) const {
    // Only replace an exact grid over the entire texture. No source, extra
    // output, or observable work outside this single unsigned zero store.
    return route == Route::Metal && image && !single && !guarded && !sampled && !array && !columns &&
           !input.step && !uniform.step && !imageOutput2.step && !halfSize.step && output.step == 8 &&
           channels == std::array<unsigned, 4>{4, 4, 4, 4} && width && height && width <= 16384 &&
           height <= 16384 && threads && rows && !(width % threads) && !(height % rows) &&
           pass.renderableRGBA16Uint && pass.grid == std::array<unsigned, 3>{width, height, 1} &&
           pass.fullOverwrite();
}
Kernel fuseImagePasses(std::span<const ImageResource> resources, std::span<const ImagePass> passes,
                       size_t producer) {
    if (producer >= passes.size() || passes.size() - producer < 2)
        return {Route::Fallback};
    const auto &first = passes[producer], &second = passes[producer + 1];
    if (!first.kernel || !second.kernel || first.output != second.input || first.input == second.output)
        return {Route::Fallback};
    struct Version {
        ImageResource resource;
        size_t writer = SIZE_MAX;
    };
    std::map<uint64_t, Version> images;
    for (auto r : resources)
        if (!r.id || !r.width || !r.height || r.width > 16384 || r.height > 16384 ||
            !images.emplace(r.id, Version{r}).second)
            return {Route::Fallback};
    if (!images.contains(first.output) || !images.at(first.output).resource.transient)
        return {Route::Fallback};
    for (size_t i = 0; i < passes.size(); ++i) {
        auto [kernel, src, dst] = passes[i];
        if (!kernel && !src && !dst)
            continue;
        if (!kernel || kernel->route != Route::Metal || !kernel->image || kernel->columns || kernel->single ||
            kernel->tileFill || kernel->imageOutput2.step || kernel->guarded || kernel->sampled ||
            kernel->array || kernel->halfSize.step || !kernel->threads || !kernel->rows ||
            !images.contains(dst) || src == dst || bool(src) != bool(kernel->input.step))
            return {Route::Fallback};
        auto &out = images.at(dst);
        if (out.resource.width % kernel->threads || out.resource.height % kernel->rows)
            return {Route::Fallback};
        if (src) {
            if (!images.contains(src))
                return {Route::Fallback};
            auto &in = images.at(src);
            if ((in.resource.transient && in.writer == SIZE_MAX) || in.resource.width != out.resource.width ||
                in.resource.height != out.resource.height || (in.writer == producer && i != producer + 1))
                return {Route::Fallback};
        }
        // Every accepted pass fully overwrites its output. Reads after
        // that write observe the new version, not the eliminated one.
        out.writer = i;
    }
    auto &a = *first.kernel, &b = *second.kernel;
    if (a.threads != b.threads || a.rows != b.rows)
        return {Route::Fallback};
    Kernel out = b;
    out.input = a.input;
    // Composition over exact uint16 components. Nothing can sample a
    // neighbor or observe the temporary; no arithmetic or quantization.
    for (auto &c : out.channels)
        if (c != 4)
            c = a.channels.at(c);
    out.source = imageSource(out);
    return out;
}
bool Kernel::acceptsColumns(unsigned width, unsigned height, std::span<const uint32_t> params) const {
    return route == Route::Metal && columns && width == threads && height && height <= 16384 &&
           params.size() > countWord && params[countWord] <= height;
}
std::array<unsigned, 2> Kernel::mipGroup() const {
    if (!quarterSize.step)
        return {8, 8};
    return mipChannels == 1 ? std::array{8u, 4u} : std::array{16u, 8u};
}
bool Kernel::acceptsMip(unsigned w, unsigned h, std::span<const uint32_t> params,
                        std::span<const float> texels, unsigned layers, unsigned simdWidth,
                        MipView view) const {
    if (view.selected != sourceMip ||
        (sourceMip && (view.base || view.count <= sourceMip || view.width > 16384 || view.height > 16384 ||
                       w != h || view.width >> sourceMip != w || view.height >> sourceMip != h)))
        return false;
    auto [gx, gy] = mipGroup();
    if (quarterSize.step && (simdWidth != 32 || w % (2 * gx) || h % (2 * gy)))
        return false;
    if (!halfSize.step || !mipChannels || w > 16384 || h > 16384 || layers > 2048 ||
        texels.size() != size_t(w) * h * layers * (mipChannels == 1 ? 1 : 4))
        return false;
    auto center = *this;
    center.halfSize = {};
    if (!center.acceptsCenters(w, h, layers, params))
        return false;
#if defined(__ARM_NEON) && !defined(__FAST_MATH__)
    // The spacing at 2^13 is 2^-10. Adding then removing that bias
    // preserves exactly the Q10 lattice in [0,1]. Clamp unsigned bits first
    // so negatives, infinities and NaNs never enter the arithmetic. Compare
    // the original bits, not float equality: even negative zero must fail.
    auto matches = [](float32x4_t x) {
        auto bits = vreinterpretq_u32_f32(x);
        auto safe = vreinterpretq_f32_u32(vminq_u32(bits, vdupq_n_u32(0x3f800000)));
        auto bias = vdupq_n_f32(8192.f);
        auto rounded = vsubq_f32(vaddq_f32(safe, bias), bias);
        return vceqq_u32(bits, vreinterpretq_u32_f32(rounded));
    };
    while (texels.size() >= 16) {
        auto data = vld1q_f32_x4(texels.data());
        auto lo = vandq_u32(matches(data.val[0]), matches(data.val[1]));
        auto hi = vandq_u32(matches(data.val[2]), matches(data.val[3]));
        if (!vminvq_u32(vandq_u32(lo, hi)))
            return false;
        texels = texels.subspan(16);
    }
#endif
    for (float x : texels)
        if (std::signbit(x) || !(x <= 1.f) || std::trunc(x * 1024.f) != x * 1024.f)
            return false;
    return true;
}
bool Kernel::acceptsCenters(unsigned w, unsigned h, unsigned layers, std::span<const uint32_t> params) const {
    // For power-of-two dimensions <= 16384, x, x+0.5 and multiplication
    // by the reciprocal are exactly representable in binary32. Linear
    // filtering at this center gives unit weight to precisely one texel.
    if (halfSize.step || !sampled || route != Route::Metal || !std::has_single_bit(w) ||
        !std::has_single_bit(h) || w > 16384 || h > 16384 || !layers || layers > (array ? 2048u : 1u) ||
        w % threads || h % rows || params.size_bytes() < uniform.step)
        return false;
    auto matches = [&](unsigned index, float expected) {
        return index < params.size() && params[index] == std::bit_cast<uint32_t>(expected);
    };
    return matches(reciprocalX, 1.f / w) && matches(reciprocalY, 1.f / h) &&
           (lod == UINT32_MAX || matches(lod, 0.f));
}
bool Kernel::acceptsScatter(size_t lanes, std::span<const uint32_t> pairs, size_t outBytes,
                            size_t paramBytes) const {
    // Prove all destinations distinct even if the predicate changes. Check
    // inactive lanes too; a failed check always keeps the original path.
    if (!scatter || route != Route::Metal || !threads || !lanes || lanes % threads ||
        lanes > UINT32_MAX / 8 || lanes > pairs.size() / 2 || uniform.step > paramBytes ||
        lanes > outBytes / 4)
        return false;
    size_t words = std::min<size_t>(UINT32_MAX / 4, outBytes / 4);
    std::vector<uint64_t> seen((words + 63) / 64);
    for (size_t i = 0; i < lanes; ++i) {
        auto index = pairs[i * 2];
        if (index >= words)
            return false;
        auto bit = uint64_t{1} << (index % 64);
        auto &word = seen[index / 64];
        if (word & bit)
            return false;
        word |= bit;
    }
    return true;
}
bool Kernel::acceptsImagePair(unsigned width, unsigned height, std::array<uint64_t, 4> allocations) const {
    if (!allocations[1] || !allocations[3] || bool(allocations[0]) != bool(input.step) ||
        bool(allocations[2]) != bool(imageInput2.step))
        return false;
    for (auto id : allocations)
        if (id && std::ranges::count(allocations, id) != 1)
            return false;
    return route == Route::Metal && image && imageOutput2.step && width && height && width <= 16384 &&
           height <= 16384 && threads && rows && !(width % threads) && !(height % rows);
}
bool Kernel::acceptsPair(size_t firstBytes, size_t secondBytes) const {
    return route == Route::Metal && single && secondOutput.step && firstBytes >= output.step &&
           secondBytes >= secondOutput.step;
}
bool Kernel::acceptsPreserved(size_t lanes, size_t inBytes, size_t outBytes, uint64_t address,
                              bool exclusiveReadWrite) const {
    return !preservedSource.empty() && lanes == 1048576 && address && !(address % 16) && exclusiveReadWrite &&
           accepts(lanes, inBytes, outBytes);
}
bool Kernel::accepts(size_t lanes, size_t inBytes, size_t outBytes, size_t uniformBytes,
                     bool identityR32Output) const {
    if (isFlow() || d16Copy || d16ZeroRoot || secondOutput.step || (r32Output && !identityR32Output))
        return false;
    auto fits = [&](unsigned step, size_t length) {
        return !step || (lanes <= UINT32_MAX / step && lanes <= length / step);
    };
    if (packed && lanes % 256)
        return false;
    if (initializer)
        return route == Route::Metal && threads && lanes == threads && outBytes >= output.step &&
               uniformBytes >= uniform.step;
    return (!single || lanes == 1) && !image && !scatter && route == Route::Metal && threads && lanes &&
           lanes % threads == 0 && fits(input.step, inBytes) &&
           (atomicBytes ? outBytes >= atomicBytes : fits(output.step, outBytes)) &&
           uniformBytes >= uniform.step;
}
std::vector<uint8_t> read(const std::filesystem::path &path) {
    auto size = std::filesystem::file_size(path);
    if (!size || size > 64 * 1024 * 1024)
        throw std::runtime_error("invalid container size");
    std::vector<uint8_t> bytes(size);
    if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(bytes.data()), size))
        throw std::runtime_error("cannot read " + path.string());
    return bytes;
}
static bool selectedStage(std::string_view stage) {
    return stage == "mesh_selected" || stage == "mesh_selected_linear" || stage == "mesh_selected_cascade";
}
static bool packedSkinStage(std::string_view stage) {
    return stage == "mesh_packed_skin" || stage == "mesh_packed_skin_linear" ||
           stage == "mesh_packed_skin_cascade";
}
static bool skinStage(std::string_view stage) {
    return stage == "mesh_skin" || stage == "mesh_skin_affine" || stage == "mesh_skin_linear" ||
           stage == "mesh_skin_cascade" || packedSkinStage(stage);
}
static bool pixelStage(std::string_view stage) {
    return stage == "pixel" || stage == "pixel_flow" || stage == "uniform_pixel" || stage == "entity_mask" ||
           stage == "entity_direct" || stage == "glare_zero" || stage == "parity_pixel" ||
           stage == "parity_reject" || stage == "raster_material" || stage == "material_pixel" ||
           stage == "immediate_alpha" || stage == "alpha_depth" || stage == "alpha_extra" ||
           stage == "radial_depth" || stage == "bypass_depth" || stage == "depth";
}
bool ShaderIR::validSites() const {
    if (blocks.empty() || operations.empty() || operations.front().block != UINT32_MAX)
        return false;
    bool started = false;
    std::pair<uint32_t, uint32_t> previous{};
    for (auto &r : operations) {
        if (r.name[sizeof(r.name) - 1] != '\0')
            return false;
        if (r.block == UINT32_MAX) {
            if (started || r.index != UINT32_MAX)
                return false;
            std::string_view op = r.name;
            bool input = (op == "fetch" && std::string_view(operations.front().name) == "vertex_flow") ||
                         op == "constant" || op == "table" || op == "local" || op == "local_y" ||
                         op == "local_z" || op == "group" || op == "group_y" || op == "group_z";
            if (&r == &operations.front()
                    ? (op != "compute" && op != "compute_flow" && op != "tile_fill" && op != "d16_copy" &&
                       op != "d16_zero" && op != "mesh_position" && op != "mesh_cascade" &&
                       op != "mesh_linear" && op != "vertex_flow" && op != "mesh_depth" &&
                       !selectedStage(op) && !skinStage(op) && op != "vertex" && op != "attribute_vertex" &&
                       op != "attribute_affine" && op != "tile_vertex" && op != "vbatch" && !pixelStage(op))
                    : !input)
                return false;
            continue;
        }
        auto site = std::pair{r.block, r.index};
        if ((started && site <= previous) || r.block >= blocks.size() ||
            r.index >= blocks[r.block].instructions.size())
            return false;
        auto &inst = blocks[r.block].instructions[r.index];
        if (inst.opcode >= opcodes.size() || opcodes[inst.opcode] != r.name)
            return false;
        if (inst.guard != 1) {
            auto &header = operations.front();
            if (std::string_view(header.name) != "compute_flow" || header.displacement > 1 ||
                inst.guard >= conditions.size())
                return false;
            std::string_view op = r.name;
            if (op.starts_with("buffer_store_") || op == "image_store") {
                if (!inst.writes.empty())
                    return false;
            } else if (op.starts_with("v_cmp_") || op.starts_with("v_cmpx_")) {
                // The BDD uses the raw, low comparison SSA word. An inactive
                // lane contributes zero to a direct mask consumer, not old VCC.
                if (inst.writes.empty() || inst.writes.size() > 2 || inst.writes[0].value != r.dst[0] ||
                    (op.starts_with("v_cmpx_") ? inst.writes[0].reg != 126 : inst.writes[0].reg > 106) ||
                    (inst.writes.size() == 2 && inst.writes[1].reg != inst.writes[0].reg + 1))
                    return false;
                std::vector<uint32_t> todo{inst.guard};
                std::set<uint32_t> seen;
                while (!todo.empty()) {
                    auto node = todo.back();
                    todo.pop_back();
                    if (node <= 1 || !seen.insert(node).second)
                        continue;
                    auto &test = conditions[node];
                    if (test.low >= node || test.high >= node ||
                        (test.atom == Condition::Atom::Lane && test.argument == r.dst[0]))
                        return false;
                    todo.push_back(test.low);
                    todo.push_back(test.high);
                }
            } else {
                bool load = op.starts_with("buffer_load_") || op == "image_load";
                size_t width = load ? r.width : 1;
                if ((!load && (!op.starts_with("v_") || op.starts_with("v_cmp"))) || !width || width > 4 ||
                    inst.writes.size() != width)
                    return false;
                for (size_t j = 0; j < width; ++j) {
                    const auto &dst = inst.writes[j];
                    if (dst.reg < 256 || dst.reg >= 512 || dst.reg != inst.writes.front().reg + j ||
                        dst.value != r.dst[j] ||
                        !std::ranges::contains(inst.reads, dst.reg, &RegisterValue::reg))
                        return false;
                }
            }
        }
        started = true;
        previous = site;
    }
    return started;
}
static int recordsFor(std::span<const uint8_t> container, Coverage &ir, bool diagnostics,
                      bool flowOnly = false) {
    if (container.empty())
        return -1;
    auto exportRecords = [&](size_t capacity) {
        ir.operations.resize(capacity);
        return winmac_ssa(container.data(), container.size(), ir.operations.data(), capacity, &ir,
                          diagnostics ? recordStat : nullptr, recordGraph, flowOnly);
    };
    int count = exportRecords(256);
    if (count > 0 && size_t(count) > ir.operations.size()) {
        ir = {};
        if (exportRecords(count) != count)
            return -1;
    }
    ir.operations.resize(count > 1 ? count : 0);
    if (count > 1 && !ir.validSites()) {
        ir.rejection = "lower:sites";
        std::string_view stage = ir.operations.front().name;
        if (stage == "mesh_position" || stage == "mesh_cascade" || stage == "mesh_linear" ||
            stage == "mesh_depth" || selectedStage(stage) || skinStage(stage))
            return -4;
        return (stage == "vertex" || stage == "vertex_flow" || stage == "attribute_vertex" ||
                stage == "attribute_affine" || stage == "tile_vertex" || stage == "vbatch")
                   ? -3
               : pixelStage(stage) ? -2
                                   : 1;
    }
    return count;
}
bool interpretSingle(std::span<const uint8_t> container, std::span<const uint32_t> constants,
                     std::span<const uint32_t> input, std::span<const uint32_t> params,
                     std::span<uint32_t> output) try {
    Coverage ir;
    int count = recordsFor(container, ir, false);
    auto &code = ir.operations;
    std::optional<Binding> outputBinding;
    require(count > 1 && std::string_view(code[0].name) == "compute" && ir.blocks.size() == 1 &&
            code[0].width == 1 && code[0].stride == 1);
    std::map<uint32_t, uint32_t> values;
    std::map<uint32_t, bool> pointers;
    for (int pc = 1; pc < count; ++pc) {
        auto &r = code[pc];
        std::string_view op = r.name;
        auto src = [&](unsigned j) -> uint32_t {
            uint64_t arg = r.src[j];
            if (arg >> 32)
                return uint32_t(arg);
            require(values.contains(arg));
            return values.at(arg);
        };
        auto set = [&](uint32_t word) { require(values.emplace(r.dst[0], word).second); };
        if (op == "local" || op == "group")
            set(0);
        else if (op == "table" || (op == "s_mov_b32" && !(r.src[0] >> 32u) && pointers.contains(r.src[0])))
            pointers[r.dst[0]] = true;
        else if (op == "constant") {
            require(r.table < constants.size());
            set(constants[r.table]);
        } else if (op == "s_mov_b32" || op == "v_mov_b32" || op == "v_readfirstlane_b32")
            set(src(0));
        else if (op == "s_add_i32")
            set(src(0) + src(1));
        else if (op == "s_mul_i32")
            set(uint32_t(uint64_t(src(0)) * src(1)));
        else if (op == "s_lshr_b32")
            set(src(0) >> (src(1) % 32));
        else if (op == "s_lshl_b32")
            set(src(0) << (src(1) % 32));
        else if (op == "s_buffer_load_dword") {
            require(r.displacement % 4 == 0 && r.displacement / 4 < params.size());
            set(params[r.displacement / 4]);
        } else if (op == "buffer_load_format_x" || op == "buffer_atomic_add" ||
                   op == "buffer_store_format_xyzw" || op.starts_with("buffer_store_dword")) {
            if (op != "buffer_load_format_x") {
                Binding binding{r.table, r.offset, 0};
                require(!outputBinding || *outputBinding == binding);
                outputBinding = binding;
            }
            uint64_t address = uint64_t(src(0)) * r.stride + r.displacement;
            require(address % 4 == 0);
            size_t index = address / 4;
            if (op == "buffer_load_format_x") {
                require(index < input.size());
                set(input[index]);
            } else if (op == "buffer_atomic_add") {
                require(index < output.size());
                output[index] += src(1);
            } else {
                auto width = op == "buffer_store_format_xyzw" ? 1u : r.width;
                require(index + width <= output.size());
                for (unsigned j = 0; j < width; ++j)
                    output[index + j] = src(1 + j);
            }
        } else
            return false;
    }
    return true;
} catch (Unsupported &) {
    return false;
}
Kernel compile(std::span<const uint8_t> container, std::span<const uint32_t> constants, Reduction mode,
               Coverage *coverage) try {
    if (coverage)
        *coverage = {};
    Coverage scratch;
    auto &ir = coverage ? *coverage : scratch;
    int count = recordsFor(container, ir, coverage != nullptr);
    if (count == -4) {
        if (ir.rejection.empty())
            ir.rejection = "front:mesh";
        return {Route::MeshFallback};
    }
    if (count == -3) {
        if (ir.rejection.empty())
            ir.rejection = "front:vertex";
        return {Route::VertexFallback};
    }
    if (count == -2) {
        if (ir.rejection.empty())
            ir.rejection = "front:pixel";
        return {Route::PixelFallback};
    }
    if (count < 0)
        return {Route::Invalid};
    if (!count)
        return {Route::OtherStage};
    if (count == 1)
        return {Route::Fallback};
    std::string_view stage = ir.operations.front().name;
    bool cascade = stage == "mesh_cascade" || stage == "mesh_skin_cascade" ||
                   stage == "mesh_selected_cascade" || stage == "mesh_packed_skin_cascade";
    bool depthOnly = stage == "mesh_depth";
    bool linear = depthOnly || stage == "mesh_linear" || stage == "mesh_skin_linear" ||
                  stage == "mesh_selected_linear" || stage == "mesh_packed_skin_linear";
    bool packedSkin = packedSkinStage(stage);
    bool skin = skinStage(stage);
    bool selected = selectedStage(stage);
    if (selected || skin || linear || cascade || stage == "mesh_position") {
        auto &h = ir.operations.front();
        auto descriptor = [&](unsigned i, unsigned block, unsigned index, unsigned stride,
                              unsigned displacement, unsigned table = 9) {
            auto &r = ir.operations[i];
            return std::string_view(r.name) == "s_load_dwordx4" && r.width == 4 && r.table == table &&
                   !(r.offset % 32) && r.stride == stride && r.displacement == displacement &&
                   r.block == block && r.index == index;
        };
        bool affine = h.displacement == 1, compact = h.table == 10;
        unsigned object = affine ? 3 : 2, view = linear ? 4 : affine ? 2 : 3;
        unsigned transform = cascade ? 12 : linear && !depthOnly ? 9 : 6;
        bool layout;
        if (packedSkin) {
            object = 5;
            view = linear ? 10 : 4;
            unsigned b = linear ? 17 : cascade ? 20 : 14;
            layout = count == (linear ? 11 : 10) && ir.blocks.size() == b + 15 && affine &&
                     compact == cascade &&
                     descriptor(1, 0,
                                linear    ? 12
                                : cascade ? 10
                                          : 8,
                                1, 0) &&
                     descriptor(2, 4, 0, 1, 0, 8) && descriptor(3, b, 0, 4, 0) &&
                     descriptor(4, b, 1, 0, 208) && descriptor(5, b, 4, 64, 0) && descriptor(6, b, 5, 4, 0) &&
                     descriptor(7, b, 9, 48, 0, 8) && descriptor(8, b, 10, 128, 48) &&
                     descriptor(9, b + 4, 1, 4, 0) && (!linear || descriptor(10, b + 4, 3, 0, 400));
        } else if (selected) {
            object = linear ? 7 : 4;
            view = linear ? 6 : 7;
            unsigned block = linear ? 22 : cascade ? 25 : 19;
            layout = count == (linear ? 9 : 8) && ir.blocks.size() == block + 11 && affine &&
                     compact == cascade &&
                     descriptor(1, 0,
                                linear    ? 13
                                : cascade ? 10
                                          : 7,
                                1, 0) &&
                     descriptor(2, 6, 0, 1, 0, 8) && descriptor(3, 9, 0, 2044, 2040, 8);
            if (linear)
                layout = layout && descriptor(4, 22, 0, 0, 208) && descriptor(5, 22, 1, 4, 0) &&
                         descriptor(6, 22, 2, 0, 400) && descriptor(7, 22, 5, 64, 0) &&
                         descriptor(8, 22, 6, 4, 0);
            else
                layout = layout && descriptor(4, block, 0, 64, 0) && descriptor(5, block, 1, 4, 0) &&
                         descriptor(6, block, 3, 4, 0) && descriptor(7, block, cascade ? 11 : 10, 0, 352);
        } else if (skin && stage != "mesh_skin") {
            object = 2;
            view = 5;
            layout = count == (linear ? 7 : 6) && ir.blocks.size() == transform + 15 && affine &&
                     compact == cascade && descriptor(1, 0, cascade ? 10 : 12, 1, 0) &&
                     descriptor(2, transform, 0, 64, 0) && descriptor(3, transform, 1, 48, 0, 8) &&
                     descriptor(4, transform, 2, 128, 48) &&
                     descriptor(5, transform + 4, linear ? 2 : 1, 0, linear ? 400 : 352) &&
                     (!linear || descriptor(6, 13, 3, 0, 208));
        } else if (skin) {
            object = 4;
            view = 5;
            layout = count == 6 && ir.blocks.size() == 21 && !affine && descriptor(1, 0, 12, 1, 0) &&
                     descriptor(2, 6, 0, 48, 0, 8) && descriptor(3, 6, 1, 128, 48) &&
                     descriptor(4, 10, 1, 64, 0) && descriptor(5, 10, 2, 0, 352);
        } else if (linear) {
            layout = count == 5 && ir.blocks.size() == transform + 11 && !compact && affine &&
                     descriptor(1, 0, depthOnly ? 6 : 9, 1, 0) && descriptor(2, transform, 0, 0, 208) &&
                     descriptor(3, transform, 4, 64, 0) && descriptor(4, transform, 5, 0, 400);
        } else {
            unsigned site = cascade ? (compact ? 6 : 9) : (compact ? 4 : 7);
            layout = count == 4 && ir.blocks.size() == transform + 11 && (!cascade || affine) &&
                     descriptor(1, 0, site, 1, 0) && descriptor(object, transform, object - 2, 64, 0) &&
                     descriptor(view, transform, view - 2, 0, 352);
        }
        if (mode != Reduction::Direct || !layout || h.width != 128 || h.displacement > 1 ||
            (h.table != 11 && !(compact && (affine || skin))) ||
            h.offset != (skin && !packedSkin ? 0 : h.table + 2)) {
            ir.rejection = "lower:mesh-position";
            return {Route::MeshFallback};
        }
        Kernel k{Route::Mesh};
        k.threads = h.width;
        k.meshSelected = selected;
        k.meshPackedSkin = packedSkin;
        if (packedSkin) {
            k.meshObjectIDs = {9, ir.operations[3].offset, 4};
            k.meshOverrides = {9, ir.operations[6].offset, 4};
            k.meshVisibility = {9, ir.operations[9].offset, 4};
        } else if (selected) {
            k.meshObjectIDs = {9, ir.operations[linear ? 8 : 5].offset, 4};
            k.meshVisibility = {9, ir.operations[linear ? 5 : 6].offset, 4};
        }
        k.meshSkin = skin;
        if (skin) {
            k.meshPalette = {8, ir.operations[packedSkin ? 7 : affine ? 3 : 2].offset, 48};
            k.meshBoneBase = {9, ir.operations[packedSkin ? 8 : affine ? 4 : 3].offset, 52};
        }
        k.meshAffine = affine;
        k.meshCascade = cascade;
        k.meshLinear = linear;
        k.meshNoUV = depthOnly;
        if (linear)
            k.meshOrigin = {9, ir.operations[(selected || packedSkin) ? 4 : skin ? 6 : 2].offset, 224};
        k.meshVertexRoot = h.table;
        k.meshConstantRoot = h.offset;
        k.meshlets = {9, ir.operations[1].offset, 1};
        k.meshObject = {9, ir.operations[object].offset, 64};
        k.meshView = {9, ir.operations[view].offset, linear ? 528u : 416u};
        auto emitMesh = [affine, linear, skin, selected, packedSkin](bool indirect) {
            std::string source = R"MSL(#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; };
using Triangles = metal::mesh<Vertex, void, 128, 128, metal::topology::triangle>;
float4 legacy(float4 a, float b) {
    return b == 0 ? float4(0) : select(a*b, float4(0), a == 0);
}
[[mesh]] void specialized(Triangles out, device const uint *m [[buffer(0)]],
    device const uint *v [[buffer(1)]], constant float4 *object [[buffer(2)]],
    constant float4 *view [[buffer(3)]], uint i [[thread_index_in_threadgroup]],
)MSL";
            if (skin)
                source += "    device const float4 *palette [[buffer(4)]], constant uint *boneBase "
                          "[[buffer(5)]],\n";
            if (linear)
                source += packedSkin ? "    constant uint4 *origin [[buffer(9)]],\n"
                          : selected ? "    constant uint4 *origin [[buffer(7)]],\n"
                          : skin     ? "    constant uint4 *origin [[buffer(6)]],\n"
                                     : "    constant uint4 *origin [[buffer(4)]],\n";
            if (selected)
                source +=
                    "    device const uint *ids [[buffer(5)]], device const uint *mask [[buffer(6)]],\n";
            if (packedSkin)
                source += "    device const uint *ids [[buffer(6)]], device const uint *mask [[buffer(7)]],\n"
                          "    device const uint *overrides [[buffer(8)]],\n";
            if (indirect)
                source += "    device const uint *remap [[buffer(4)]],\n";
            source += "    uint3 group [[threadgroup_position_in_grid]]) {\n";
            if (packedSkin)
                source += R"MSL(
    uint records = m[0] & 0x1ffffu;
    uint index = group.x & (records - 1);
    uint key = ids[group.x >> ctz(records)] & 65535;
    uint replacement = overrides[key];
    uint firstBone = replacement == 0xffffffffu ? boneBase[12] : replacement;
)MSL";
            else {
                source += indirect ? "    uint index = remap[group.x] & 65535;" : "    uint index = group.x;";
                if (skin)
                    source += "\n    uint firstBone = boneBase[12];";
            }
            source += R"MSL(
    uint base = 3 + 4*(m[0] & 0x1ffffu);
    uint a = m[3+4*index], b = m[4+4*index];
    uint count = 1+((a>>7)&127);
    if (!i) out.set_primitive_count(count);
    if (i <= (a&127)) {
        uint h = 2*(base+m[1]) + (b&65535) + ((a&0x4000)<<2) + i;
        uint id = (m[h>>1] >> ((h&1)*16)) & 65535;
        uint p = ((v[0]>>9)&0x7fffff) + id*((v[0]>>5)&15);
        uint lo = v[p], hi = v[p+1];
        float3 q = float3(lo>>8, (lo&255)|((hi&65535)<<8), hi>>16);
        float3 scale = as_type<float3>(uint3(v[28], v[29], v[30]));
        float3 bias = as_type<float3>(uint3(v[24], v[25], v[26]));
        float3 xyz = fma(q,scale,bias);
        float3 t = v[27]==0 ? xyz.zyx : v[27]==1 ? xyz.yzx : xyz;
)MSL";
            if (skin)
                source += R"MSL(
        uint desc = v[8];
        uint indices = ((desc>>9)&0x7fffff) + id*((desc>>5)&15);
        uint bone = firstBone + (v[indices] & ((desc&15)==5 ? 255u : 4095u));
        float3 input = t;
        for (uint j=0;j<3;j++) {
            float4 row = palette[3*bone+j];
            float x = input.x==0 || row.x==0 ? 0.0f : input.x*row.x;
            t[j] = fma(row.z,input.z,fma(row.y,input.y,x)) + row.w;
        }
)MSL";
            if (selected)
                source += "        uint key = ids[remap[group.x]>>16]&65535;\n";
            if (selected || packedSkin) {
                source += R"MSL(
        bool hidden = (mask[key>>5] & (1u<<(key&31))) != 0;
        object += key*4;
        float3 tr = float3(object[0].w,object[1].w,object[2].w);
)MSL";
                source += linear ? "        float4 scene = as_type<float4>(origin[13]);"
                                 : "        float4 scene = view[13];";
                source += R"MSL(
        float3 off = tr-scene.xyz;
        float2 objectTile = trunc(tr.xy*0.03125f);
        float2 objectCell = float2(as_type<short2>(scene.w));
)MSL";
                source +=
                    packedSkin
                        ? "        off.xy = (off.xy - 32.0f*objectTile) + 32.0f*(objectTile-objectCell);"
                        : "        off.xy = "
                          "fma(float2(32),objectTile-objectCell,fma(float2(-32),objectTile,off.xy));";
                source += R"MSL(
        float4 r = fma(object[1],t.y,legacy(object[0],t.x));
        r.xyz = fma(object[2].xyz,t.z,r.xyz)+off;
)MSL";
            } else
                source += R"MSL(
        float4 r = fma(object[1],t.y,legacy(object[0],t.x));
        r = fma(object[2],t.z,r) + object[3];
)MSL";
            if (linear)
                source += R"MSL(
        float3 camera = view[25].xyz;
        float3 shift = as_type<float4>(origin[13]).xyz;
        float2 cell = float2(as_type<short2>(origin[13].w));
        float2 tile = trunc(camera.xy * 0.03125f);
        float2 relative = (shift.xy + r.xy) - camera.xy;
        r.xy = fma(float2(-32),tile-cell,fma(float2(32),tile,relative));
        r.z = r.z - (camera.z - shift.z);
        view += 7;
)MSL";
            source += R"MSL(
        float4 pos = fma(view[23],r.y,legacy(view[22],r.x));
        pos = fma(view[24],r.z,pos);
)MSL";
            if (selected || packedSkin)
                source += "        out.set_vertex(i,Vertex{hidden ? float4(0,0,0,1) : pos + view[25]});";
            else
                source += affine ? "        out.set_vertex(i,Vertex{pos + view[25]});"
                                 : "        out.set_vertex(i,Vertex{fma(view[25],r.w,pos)});";
            source += R"MSL(
    }
    if (i < count) {
        uint t = m[base+(b>>16)+((a&0x8000)<<1)+i];
        out.set_index(3*i,t&127);
        out.set_index(3*i+1,(t>>7)&127);
        out.set_index(3*i+2,(t>>14)&127);
    }
}
)MSL";
            return source;
        };
        k.source = emitMesh(selected);
        if (!selected && !cascade && !linear && !skin)
            k.meshIndirectSource = emitMesh(true);
        return k;
    }
    if (stage == "d16_zero") {
        const auto &h = ir.operations.front(), &store = ir.operations.back();
        if (mode != Reduction::Direct || ir.blocks.size() != 3 || count != 2 || h.width != 64 ||
            h.stride != 1 || h.table != 5 || std::string_view(store.name) != "buffer_store_format_d16_xyzw" ||
            store.block != 1 || store.index != 7 || store.width != 2 || store.table != 4 || store.offset ||
            store.stride != 4 || store.displacement) {
            ir.rejection = "lower:d16-zero";
            return {Route::Fallback};
        }
        Kernel k{Route::Metal};
        k.threads = h.width;
        k.guarded = true;
        k.d16ZeroRoot = h.table;
        k.output = {store.table, store.offset, 8};
        k.source = R"MSL(#include <metal_stdlib>
using namespace metal;
kernel void specialized(texture_buffer<uint, access::write> dst [[texture(0)]],
                        constant uint2 &range [[buffer(2)]], uint x [[thread_position_in_grid]]) {
    if (x < range.y) dst.write(uint4(0u), range.x + x);
}
)MSL";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "d16_copy") {
        const auto &h = ir.operations.front();
        auto cbv = [&](unsigned index, unsigned displacement) {
            auto &r = ir.operations[index];
            return std::string_view(r.name) == "s_buffer_load_dwordx4" && r.table == 4 && r.offset == 64 &&
                   r.width == 4 && r.displacement == displacement && r.block == index - 1;
        };
        bool pitched = h.displacement == 4;
        if (mode != Reduction::Direct || ir.blocks.size() != 3 || h.width != 64 || h.stride != 1 ||
            h.table != 4 || h.offset || h.src[0] != 4 || h.src[1] != 32 || h.displacement < 1 ||
            h.displacement > 4 || count != (pitched ? 3 : 2) || !cbv(1, 0) || (pitched && !cbv(2, 20))) {
            ir.rejection = "lower:d16-copy";
            return {Route::Fallback};
        }
        Kernel k{Route::Metal};
        k.d16Copy = h.displacement;
        k.threads = h.width;
        k.input = {4, 32, 8};
        k.output = {4, 0, 8};
        k.uniform = {4, 64, pitched ? 36u : 16u};
        k.source = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized("
                   "device const uint2 *src [[buffer(0)]], device uint2 *dst [[buffer(1)]], "
                   "constant uint *p [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {\n"
                   "    uint x=id.x, y=id.y;\n";
        switch (k.d16Copy) {
        case 1:
            k.source += "    if (4*x < p[2]) dst[x+(p[0]>>2)] = src[x+(p[1]>>2)];\n";
            break;
        case 2:
            k.source += "    if (4*x < p[2]) dst[x+2*p[0]] = src[x+2*p[1]];\n";
            break;
        case 3:
            k.source += "    if (x < 2*p[1]) dst[x+2*p[0]] = src[x+2*p[2]];\n";
            break;
        case 4:
            k.source += "    if (4*x < p[3]) dst[x+2*p[0]+((y*p[3])>>2)] = "
                        "src[x+2*p[1]+(((p[6]+y)*p[5]+p[7])>>2)];\n";
            break;
        }
        k.source += "}\n";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "tile_fill") {
        const auto &header = ir.operations.front(), &tiles = ir.operations.back();
        if (mode != Reduction::Direct || (count != 2 && count != 3) || header.width != 4 ||
            header.stride != 16 || header.table != 5 || header.offset != 32 || header.src[0] >> 32 != 1 ||
            header.src[1] > 1 || ir.blocks.size() != (header.src[1] ? 9 : 1) ||
            std::string_view(tiles.name) != "buffer_load_format_x" || tiles.width != 1 || tiles.table != 5 ||
            tiles.offset || tiles.stride != 4) {
            ir.rejection = "lower:tile-fill";
            return {Route::Fallback};
        }
        Kernel k{Route::Metal};
        k.image = k.tileFill = true;
        k.tileBits = uint32_t(header.src[0]);
        k.guarded = header.src[1];
        k.threads = header.width;
        k.rows = header.stride;
        k.input = {tiles.table, tiles.offset, 4};
        k.output = {header.table, header.offset, 16};
        k.source = "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(device const "
                   "uint* tiles [[buffer(0)]], texture2d<float, access::write> dst [[texture(1)]], ";
        if (count == 3) {
            const auto &base = ir.operations[1];
            if (std::string_view(base.name) != "s_buffer_load_dword" || base.width != 1 || base.table != 5 ||
                base.offset != 64 || base.displacement != 24) {
                ir.rejection = "lower:tile-base";
                return {Route::Fallback};
            }
            k.uniform = {base.table, base.offset, 28};
            k.source += "constant uint *params [[buffer(2)]], ";
        }
        k.source += "uint3 group [[threadgroup_position_in_grid]], uint3 local "
                    "[[thread_position_in_threadgroup]]) {\n";
        k.source +=
            k.uniform.step ? "    uint tile=tiles[group.x+params[6]];\n" : "    uint tile=tiles[group.x];\n";
        k.source += "    uint2 p=uint2(tile & 65535u,tile >> 16)*16u+local.xy;\n";
        if (k.guarded)
            k.source += "    if(p.x>=dst.get_width() || p.y>=dst.get_height()) return;\n";
        k.source += "    dst.write(float4(as_type<float>(" + to_string(k.tileBits) + "u)),p);\n}\n";
        return k;
    }
    if (stage == "vbatch") {
        auto &h = ir.operations.front();
        if (mode != Reduction::Direct || ir.blocks.size() != 1 || h.width != 2 || h.table != 8 ||
            h.offset % 32 || h.src[4] > 3 || h.src[5] > 3 || h.src[h.src[4]] != 2 ||
            (h.packedXY != 0 && h.packedXY != 2) || h.src[h.src[5]] != (h.packedXY ? 4u : 1u) ||
            h.stride < 32 || h.stride > 160 || h.stride % 32 || h.displacement % 32 ||
            h.displacement > h.stride - 32) {
            ir.rejection = "lower:vbatch";
            return {Route::VertexFallback};
        }
        Kernel k{Route::AttributeVertex};
        std::copy_n(h.src, 4, k.attributeWidths.begin());
        k.positionWords = 2;
        k.positionRow = h.src[4];
        k.batchRow = h.src[5];
        k.batchNormalized = h.packedXY == 2;
        k.batchStride = h.stride;
        k.matrixWord = h.displacement / 4;
        k.uniform = {h.table, h.offset, h.stride};
        k.source = R"(#include <metal_stdlib>
using namespace metal;
vertex float4 attributes(uint id [[vertex_id]],device const float2 *positions [[buffer(0)]]) {
    return float4(positions[id],0.0f,1.0f);
}
)";
        return k;
    }
    if (stage == "tile_vertex") {
        auto readSite = [&](unsigned i, std::string_view name, unsigned table, unsigned offset,
                            unsigned stride, unsigned displacement, unsigned width) {
            auto &r = ir.operations[i];
            return std::string_view(r.name) == name && r.table == table && r.offset == offset &&
                   r.stride == stride && r.displacement == displacement && r.width == width;
        };
        if (mode != Reduction::Direct || count != 5 || ir.blocks.size() != 1 ||
            ir.operations[0].width >= 64 || !readSite(1, "s_buffer_load_dwordx4", 9, 32, 288, 68, 4) ||
            !readSite(2, "s_buffer_load_dword", 8, 5696, 0, 8, 1) ||
            !readSite(3, "buffer_load_dword", 9, 0, 4, 0, 1) ||
            std::string_view(ir.operations[4].name) != "exp" || ir.operations[4].width != 4) {
            ir.rejection = "lower:tile-vertex";
            return {Route::VertexFallback};
        }
        Kernel k{Route::TileVertex};
        k.tileType = ir.operations[0].width;
        k.input = {9, 0, 4};
        k.uniform = {9, 32, 84};
        // For d=6 the checked reciprocal and refinement yield 0x2aaaaaaa;
        // mulhi(id,q) and both correction predicates are zero for IDs 0..5.
        k.source = R"(#include <metal_stdlib>
using namespace metal;
vertex float4 tiles(uint id [[vertex_id]], uint instance [[instance_id]],
    device const uint *origins [[buffer(0)]], constant float *dims [[buffer(1)]],
    constant uint &base [[buffer(2)]]) {
    uint packed=origins[base+instance];
    float2 xy=float2(packed&65535,packed>>16)*2.0f;
    uint j=id+(id>2 ? 2 : 0);
    float2 corner=float2(float(j&2)-0.5f,0.5f-float((j<<1)&2));
    float2 origin=fma(xy,float2(dims[19],dims[20]),float2(-1));
    float2 tile=32.0f/float2(dims[17],dims[18]);
    return float4(fma(corner,tile,origin),0.0f,1.0f);
}
)";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "attribute_affine") {
        auto &h = ir.operations.front();
        bool diagonal = h.src[5] == 2;
        if (mode != Reduction::Direct || ir.blocks.size() != 1 || h.width != 2 || h.src[4] > 2 ||
            h.src[h.src[4]] != 2 || (!diagonal && h.src[5] != 1) || h.table != (diagonal ? 9u : 8u) ||
            h.packedXY > 1 || h.stride > 160 || h.stride % 32 || h.displacement > 64 || h.displacement % 32 ||
            h.displacement + 32 > h.stride ||
            std::ranges::any_of(std::span(h.src).first(4), [](auto n) { return n > 4; }) ||
            std::ranges::none_of(ir.operations, [](const auto &r) {
                return std::string_view(r.name) == "exp" && r.width == 4;
            })) {
            ir.rejection = "lower:attribute-affine";
            return {Route::VertexFallback};
        }
        Kernel k{Route::AttributeVertex};
        std::copy_n(h.src, 4, k.attributeWidths.begin());
        k.positionWords = 2;
        k.positionRow = h.src[4];
        k.attributeTransform = h.src[5];
        k.matrixWord = h.displacement / 4;
        k.uniform = {h.table, h.offset, h.stride};
        k.fullscreenFar = h.packedXY;
        k.source = R"(#include <metal_stdlib>
using namespace metal;
vertex float4 attributes(uint id [[vertex_id]],device const float *stream [[buffer(0)]],
    constant uint2 &layout [[buffer(1)]], constant float *params [[buffer(2)]]) {
    uint p=id*layout.x+layout.y;
    float x=stream[p], y=stream[p+1];
    constant float *m=params+)" +
                   to_string(k.matrixWord) + ";\n";
        k.source += diagonal
                        ? "    return float4(fma(m[0],x,m[2]), fma(m[1],y,m[3]), "
                        : "    return float4(fma(m[0],x,fma(m[1],y,m[3])), fma(m[4],x,fma(m[5],y,m[7])), ";
        k.source += k.fullscreenFar ? "1.0f,1.0f);\n}\n" : "0.0f,1.0f);\n}\n";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "attribute_vertex") {
        const auto &header = ir.operations.front(), &position = ir.operations.back();
        if (count != 2 || mode != Reduction::Direct || ir.blocks.size() != 1 ||
            std::string_view(position.name) != "exp" || position.width != 4 ||
            (header.width != 2 && header.width != 3) || header.src[0] < header.width ||
            std::ranges::any_of(std::span(header.src).first(4), [](auto n) { return n > 4; })) {
            ir.rejection = "lower:attribute-vertex";
            return {Route::VertexFallback};
        }
        Kernel k{Route::AttributeVertex};
        std::copy_n(header.src, 4, k.attributeWidths.begin());
        k.positionWords = header.width;
        k.source = R"(#include <metal_stdlib>
using namespace metal;
vertex float4 attributes(uint id [[vertex_id]],device const float *stream [[buffer(0)]],constant uint2 &layout [[buffer(1)]]) {
    uint p=id*layout.x+layout.y;
    return float4(stream[p],stream[p+1],)";
        k.source += k.positionWords == 3 ? "stream[p+2]" : "0.0f";
        k.source += ",1.0f);\n}\n";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "vertex") {
        auto z = ir.operations.front().displacement;
        auto &position = ir.operations.back();
        if (count != 2 || mode != Reduction::Direct || ir.blocks.size() != 1 ||
            std::string_view(position.name) != "exp" || position.width != 4 || (z && z != 0x3f800000u)) {
            ir.rejection = "lower:vertex";
            return {Route::VertexFallback};
        }
        Kernel vertex{Route::Vertex};
        vertex.fullscreenFar = z != 0;
        vertex.fullscreenUV = ir.operations.front().offset == 1;
        vertex.fullscreenUV2 = ir.operations.front().offset == 2;
        vertex.source = fullscreenSource(vertex.fullscreenFar);
        return vertex;
    }
    bool raster = std::string_view(ir.operations.front().name) == "raster_material";
    if (raster || std::string_view(ir.operations.front().name) == "material_pixel") {
        const auto &header = ir.operations.front(), &control = ir.operations.back();
        if (count != (raster ? 3 : 2) || mode != Reduction::Direct || !header.width || header.width > 5 ||
            std::string_view(control.name) != (raster ? "s_buffer_load_dwordx4" : "s_buffer_load_dwordx2") ||
            control.width != (raster ? 4 : 2) || control.stride || control.table != 9 ||
            control.offset != (raster ? 32 : 96) || control.displacement != 120) {
            ir.rejection = "lower:material";
            return {Route::PixelFallback};
        }
        if (raster) {
            auto &size = ir.operations[1];
            if (std::string_view(size.name) != "s_buffer_load_dword" || size.width != 1 || size.stride ||
                size.table != control.table || size.offset != control.offset || size.displacement != 16) {
                ir.rejection = "lower:material-size";
                return {Route::PixelFallback};
            }
        }
        Kernel k{Route::Material};
        k.rasterMaterial = raster;
        k.materialHeap = raster ? 10 : 15;
        k.uniform = {control.table, control.offset, 120 + 4 * control.width};
        k.materialCount = header.width;
        std::string fields, args, reads;
        for (unsigned j = 0; j < header.width; ++j) {
            auto offset = header.src[j];
            if (offset < 32 || offset > 96 || offset % 16 || (j && offset <= header.src[j - 1])) {
                ir.rejection = "lower:material-layout";
                return {Route::PixelFallback};
            }
            k.materialOffsets[j] = unsigned(offset);
            auto id = to_string(j);
            fields += "    float4 c" + id + " [[color(" + id + ")]];\n";
            args += ", texture2d<float, access::read> src" + id + " [[texture(" + id + ")]]";
            reads += "    result.c" + id + " = src" + id + ".read(uint2(p.xy));\n";
            if (offset == 48)
                reads += "    result.c" + id + ".a = 1.0f;\n";
        }
        k.source = "#include <metal_stdlib>\nusing namespace metal;\nstruct Output {\n" + fields +
                   "};\nfragment Output specialized(float4 p [[position]]" + args +
                   ") {\n    Output result;\n" + reads + "    return result;\n}\n";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "alpha_extra") {
        Kernel k{Route::AlphaDepth};
        const auto &h = ir.operations.front();
        unsigned g = k.alphaGuard = h.width;
        bool fixed = g == 1, direct = g == 6, factor = g == 3 || g == 5;
        auto reject = [&]() {
            ir.rejection = "lower:extra-alpha";
            return Kernel{Route::PixelFallback};
        };
        if (mode != Reduction::Direct || ir.blocks.size() != 3 || !g || g > 7 ||
            h.offset != (fixed ? 0x3eb4b4b5u : 0u) || count != 6 + int(factor) - int(fixed) - int(direct))
            return reject();
        for (auto &r : std::span(ir.operations).subspan(1)) {
            std::string_view op = r.name;
            if (r.block)
                return reject();
            if (op == "s_load_dwordx4" && r.width == 4 && r.offset == 1072 && r.stride == 16 &&
                r.table >= 13 && r.table <= 16)
                k.alphaSampler = {r.table, r.offset, 16};
            else if (op == "s_load_dwordx8" && r.width == 8 &&
                     (direct ? r.table == 9 && (r.offset == 128 || r.offset == 192) && r.stride == 4
                             : !r.offset && r.stride == 32 && (r.table == 14 || r.table == 15)))
                k.alphaTextures = {r.table, r.offset, 32};
            else if (op != "s_buffer_load_dword" || r.width != 1)
                return reject();
            else if (r.table == 8 && r.offset == 1856 && r.stride == 1 && !r.displacement)
                k.alphaIndices = {8, 1856, 4};
            else if (r.table == 9 && r.stride == 128 && !r.displacement &&
                     (!r.offset || (g == 2 && r.offset == 32)))
                k.alphaScale = {9, r.offset, 4};
            else if (g == 2 && r.table == 8 && r.offset == 1024 && r.stride == 2044 && r.displacement == 16)
                k.alphaThreshold = {8, 1024, 20};
            else if (g != 2 && r.table == 9 && r.offset == 32 && r.stride == 68 && r.displacement == 4)
                k.alphaThreshold = {9, 32, 8};
            else if (factor && r.table == 10 && !r.offset && !r.stride && r.displacement >= 120 &&
                     r.displacement <= 220 && !(r.displacement % 4))
                k.alphaFactor = {10, 0, r.displacement + 4};
            else
                return reject();
        }
        if (!k.alphaScale.step || !k.alphaTextures.step || !k.alphaSampler.step ||
            bool(k.alphaThreshold.step) == fixed || bool(k.alphaFactor.step) != factor ||
            bool(k.alphaIndices.step) == direct ||
            (!direct && k.alphaSampler.table != k.alphaTextures.table + 1))
            return reject();
        if (!direct)
            k.alphaIndexWord = k.alphaTextures.table - 1;
        return k;
    }
    bool immediate = std::string_view(ir.operations.front().name) == "immediate_alpha";
    if (immediate || std::string_view(ir.operations.front().name) == "alpha_depth") {
        if (count != (immediate ? 5 : 6) || mode != Reduction::Direct || ir.blocks.size() != 3) {
            ir.rejection = "lower:alpha";
            return {Route::PixelFallback};
        }
        auto data = std::span(ir.operations).last(4);
        auto &index = data[0], &texture = data[1], &scale = data[2], &threshold = data[3];
        auto scalar = [](const Record &r) {
            return std::string_view(r.name) == "s_buffer_load_dword" && r.width == 1;
        };
        if (!scalar(index) || !scalar(scale) || !scalar(threshold) || index.table != 8 ||
            index.offset != 1856 || index.stride != 1 || scale.table != 9 || threshold.table != 9 ||
            scale.stride != 128 || threshold.stride != 68 || scale.displacement ||
            threshold.displacement != 4 || std::string_view(texture.name) != "s_load_dwordx8" ||
            texture.width != 8 || texture.offset || (texture.table != 14 && texture.table != 15)) {
            ir.rejection = "lower:alpha-bindings";
            return {Route::PixelFallback};
        }
        Kernel k{Route::AlphaDepth};
        k.alphaIndexWord = texture.table - 1;
        k.alphaIndices = {index.table, index.offset, 4};
        k.alphaScale = {scale.table, scale.offset, 4};
        k.alphaThreshold = {threshold.table, threshold.offset, 8};
        if (!immediate) {
            auto &sampler = ir.operations[1];
            if (std::string_view(sampler.name) != "s_load_dwordx4" || sampler.width != 4 ||
                sampler.offset != 1072 || sampler.table != texture.table + 1) {
                ir.rejection = "lower:alpha-sampler";
                return {Route::PixelFallback};
            }
            k.alphaSampler = {sampler.table, sampler.offset, 16};
        }
        k.alphaTextures = {texture.table, texture.offset, 32};
        return k;
    }
    bool bypass = std::string_view(ir.operations.front().name) == "bypass_depth";
    if (bypass || std::string_view(ir.operations.front().name) == "radial_depth") {
        const auto &scale = bypass ? ir.operations.back() : ir.operations[1];
        const auto &rest = bypass ? ir.operations[1] : ir.operations.back();
        if (count != 3 || mode != Reduction::Direct || ir.blocks.size() != (bypass ? 5 : 3) ||
            std::string_view(scale.name) != "s_buffer_load_dword" || scale.displacement != 412 ||
            scale.width != 1 || std::string_view(rest.name) != "s_buffer_load_dwordx4" ||
            rest.displacement != 416 || rest.width != 4 || scale.table != 9 || scale.table != rest.table ||
            scale.offset != rest.offset || scale.stride || rest.stride) {
            ir.rejection = "lower:radial";
            return {Route::PixelFallback};
        }
        Kernel k{Route::Radial};
        k.radialBypass = bypass;
        k.uniform = {scale.table, scale.offset, 432};
        k.source = R"(#include <metal_stdlib>
using namespace metal;
struct Result { float depth [[depth(any)]]; };
fragment Result specialized() { return Result{1.0f}; }
)";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "depth") {
        if (count != 4 || mode != Reduction::Direct || ir.blocks.size() != 3) {
            ir.rejection = "lower:depth";
            return {Route::PixelFallback};
        }
        auto &frame = ir.operations[1], &limit = ir.operations[2], &out = ir.operations[3];
        auto scalar = [](const Record &r) {
            return std::string_view(r.name) == "s_buffer_load_dword" && r.width == 1;
        };
        if (!scalar(frame) || !scalar(limit) || frame.displacement != 1520 || limit.displacement ||
            frame.stride != 2048 || limit.stride != 128 || std::string_view(out.name) != "exp" ||
            out.width != 1) {
            ir.rejection = "lower:depth-bindings";
            return {Route::PixelFallback};
        }
        Kernel depth{Route::Depth};
        depth.depthFrame = {frame.table, frame.offset, frame.displacement + 4};
        depth.depthThreshold = {limit.table, limit.offset, 4};
        depth.source = R"(#include <metal_stdlib>
using namespace metal;
struct Result { float depth [[depth(any)]]; };
fragment Result specialized(float4 position [[position]]) { return Result{position.z}; }
)";
        return depth;
    }
    if (std::string_view(ir.operations.front().name) == "parity_reject") {
        const auto &load = ir.operations[1];
        Kernel k{Route::PixelFallback};
        if (count == 2 && mode == Reduction::Direct &&
            std::string_view(load.name) == "s_buffer_load_dwordx4" && load.width == 4 && load.stride == 128 &&
            load.table == 9 && !load.offset && load.displacement == 16) {
            k.parityReject = true;
            k.uniform = {9, 0, 32};
            ir.rejection = "front:parity-survivors";
        }
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "parity_pixel") {
        const auto &load = ir.operations[1];
        if (count != 2 || mode != Reduction::Direct || ir.blocks.size() != 3 ||
            std::string_view(load.name) != "s_buffer_load_dwordx4" || load.width != 4 || load.stride != 128 ||
            load.displacement != 16) {
            ir.rejection = "lower:parity-pixel";
            return {Route::PixelFallback};
        }
        Kernel k{Route::Parity};
        k.uniform = {load.table, load.offset, load.displacement + 16};
        k.source = R"(#include <metal_stdlib>
using namespace metal;
struct Result { float4 zero [[color(0)]]; float4 one [[color(1)]]; };
fragment Result specialized(float4 position [[position]], constant uint &mask [[buffer(0)]]) {
    uint index = (uint(position.x) & 1u) | ((uint(position.y) & 1u) << 1u);
    if ((mask & (1u << index)) == 0u) discard_fragment();
    return Result{float4(0.0f), float4(1.0f)};
}
)";
        return k;
    }
    if (stage == "entity_mask" || stage == "entity_direct") {
        bool direct = stage == "entity_direct";
        const auto &ops = ir.operations;
        auto read = [&](unsigned i, std::string_view opcode, Binding binding, unsigned displacement,
                        unsigned width) {
            auto &r = ops[i];
            return r.name == opcode && Binding{r.table, r.offset, r.stride} == binding &&
                   r.displacement == displacement && r.width == width;
        };
        auto word = "s_buffer_load_dword";
        auto pair = "s_buffer_load_dwordx2";
        if (count != 14 || mode != Reduction::Direct || ops[0].width != 2) {
            ir.rejection = "lower:entity-header";
            return {Route::PixelFallback};
        }
        unsigned first = direct ? 2 : 1;
        unsigned id = ops[first].offset;
        unsigned flags = ops[first + 1].offset;
        if ((direct ? (ops[0].packedXY != 0 || flags) : (ops[0].packedXY != 3 && ops[0].packedXY != 15)) ||
            !((flags == 0 || flags == 32) && (id == flags + 32 || id == flags + 64)) ||
            !read(first, word, {9, id, 68}, 20, 1) || !read(first + 1, word, {9, flags, 128}, 108, 1) ||
            !read(first + 2, word, {8, 1408, 48}, 0, 1) ||
            !read(direct ? 1 : 4, "image_load", {8, 1856, 4}, 0, 2) || !read(5, pair, {8, 288, 32}, 0, 2) ||
            !read(6, "image_load", {8, 1760, 4}, 0, 1) || !read(7, "image_load", {8, 1792, 4}, 0, 1) ||
            !read(8, pair, {8, 736, 2048}, 900, 2) || !read(9, word, {8, 288, 32}, 0, 1) ||
            !read(10, "image_load", {8, 1472, 4}, 0, 1) || !read(11, "image_load", {8, 1888, 4}, 0, 1) ||
            std::string_view(ops[12].name) != "exp" || std::string_view(ops[13].name) != "exp" ||
            ops[12].width != 4 || ops[13].width != 2) {
            ir.rejection = "lower:entity-mask";
            return {Route::PixelFallback};
        }
        Kernel k{Route::EntityMask};
        k.entityDirect = direct;
        k.entityID = {9, id, 68};
        k.entityFlags = {9, flags, 128};
        k.source = R"(#include <metal_stdlib>
using namespace metal;
struct Result { float4 rgba [[color(0)]]; float2 rg [[color(1)]]; };
fragment Result specialized(constant uint4 *params [[buffer(0)]], texture2d<uint,access::read> a [[texture(0)]],
                            texture2d<uint,access::read> b [[texture(1)]], float4 pos [[position]])";
        if (direct)
            k.source += R"(,
                            texture2d<uint,access::read> ids [[texture(2)]],
                            texture2d<float,access::read> exclusion [[texture(3)]],
                            texture2d<float,access::read> depth [[texture(4)]])";
        k.source += R"() {
    uint4 data = params[0];
    float scale = as_type<float>(0x3b808081u);
)";
        if (direct)
            k.source += R"(
    uint4 control = params[1];
    uint2 p = uint2(pos.xy);
    uint2 ba = ids.read(p).ba;
    bool same = control.x == (ba.x | (ba.y << 8));
    if ((same && (control.y & 1u)) || (control.z && exclusion.read(p).x > 0.0f)) discard_fragment();
    if (!same && pos.z < depth.read(p).x) {
        if (!control.z) discard_fragment();
        float fade = scale * float(control.z);
        scale = scale * (1.0f - fade);
    }
)";
        k.source += R"(
    uint2 xy = min(uint2(uint(pos.x), uint(pos.y) >> 4), data.zw - 1u);
    uint bit = 1u << (uint(pos.y) & 15u);
    if ((bit & (a.read(xy).x ^ b.read(xy).x)) != 0u) return Result{float4(0), float2(0)};
    return Result{float4(as_type<uchar4>(data.x)) * scale, float2(as_type<uchar4>(data.y).xy) * scale};
}
)";
        return k;
    }
    if (stage == "glare_zero") {
        const auto &cbv = ir.operations[1], &color = ir.operations.back();
        if (count != 3 || mode != Reduction::Direct || ir.blocks.size() != 15 ||
            ir.operations[0].width != 4 || std::string_view(cbv.name) != "s_buffer_load_dword" || cbv.block ||
            cbv.index != 3 || cbv.width != 1 || cbv.table != 9 || cbv.offset != 64 || cbv.stride ||
            cbv.displacement < 1308 || cbv.displacement > 1532 || (cbv.displacement - 1308) % 32 ||
            std::string_view(color.name) != "exp" || color.block != 14 || color.index || color.width != 4) {
            ir.rejection = "lower:glare-zero";
            return {Route::PixelFallback};
        }
        Kernel k{Route::UniformFragment};
        k.glareZero = true;
        k.colorWords = 4;
        k.uniform = {9, 64, cbv.displacement + 4};
        k.source = "#include <metal_stdlib>\nusing namespace metal;\nfragment float4 specialized(){ return "
                   "float4(0.0f); }\n";
        return k;
    }
    if (std::string_view(ir.operations.front().name) == "uniform_pixel") {
        const auto &cbv = ir.operations[1], &color = ir.operations.back();
        if (count != 3 || mode != Reduction::Direct || ir.blocks.size() != 1 ||
            std::string_view(cbv.name) != "s_buffer_load_dwordx4" || cbv.width != 4 || cbv.displacement ||
            cbv.stride || std::string_view(color.name) != "exp" || color.width != 4 ||
            !std::equal(std::begin(cbv.dst), std::end(cbv.dst), color.src)) {
            ir.rejection = "lower:uniform-pixel";
            return {Route::PixelFallback};
        }
        Kernel fragment{Route::UniformFragment};
        fragment.uniform = {cbv.table, cbv.offset, 16};
        fragment.colorWords = 4;
        fragment.source = R"(#include <metal_stdlib>
using namespace metal;
fragment float4 specialized(constant uint *params [[buffer(0)]]) {
    return as_type<float4>(uint4(params[0], params[1], params[2], params[3]));
}
)";
        return fragment;
    }
    if (std::string_view(ir.operations.front().name) == "pixel") {
        auto &color = ir.operations.back();
        if (count >= 3 && count <= 6 && mode == Reduction::Direct && ir.blocks.size() == 1 &&
            std::string_view(color.name) == "exp" && (color.width == 1 || color.width == 4)) {
            Kernel fragment{Route::Fragment};
            fragment.colorWords = color.width;
            auto moves = std::span(ir.operations).subspan(1, count - 2);
            std::string type = color.width == 1 ? "float" : "float4";
            fragment.source = "#include <metal_stdlib>\nusing namespace metal;\nfragment " + type +
                              " specialized() { return " + type + "(";
            for (unsigned c = 0; c < color.width; ++c) {
                auto mov = std::ranges::find_if(moves, [&](const Record &m) {
                    return m.dst[0] == color.src[c] && std::string_view(m.name) == "v_mov_b32" &&
                           m.width == 1 && (m.src[0] >> 32u) == 1;
                });
                if (mov == moves.end()) {
                    ir.rejection = "lower:pixel-source";
                    return {Route::PixelFallback};
                }
                fragment.colorBits[c] = uint32_t(mov->src[0]);
                if (c)
                    fragment.source += ", ";
                fragment.source += "as_type<float>(" + to_string(fragment.colorBits[c]) + "u)";
            }
            fragment.source += "); }\n";
            return fragment;
        }
        ir.rejection = "lower:pixel";
        return {Route::PixelFallback};
    }
    if (stage == "vertex_flow") {
        if (mode == Reduction::Direct) {
            auto result = lowerFlow(ir, constants);
            if (result.route == Route::FlowVertex)
                return result;
        }
        ir.rejection = "lower:vertex-flow";
        return {Route::VertexFallback};
    }
    if (stage == "pixel_flow") {
        if (mode == Reduction::Direct) {
            auto result = lowerFlow(ir, constants);
            if (result.route == Route::FlowFragment)
                return result;
        }
        ir.rejection = "lower:pixel-flow";
        return {Route::PixelFallback};
    }
    if (stage == "compute_flow") {
        require(mode == Reduction::Direct);
        auto result = lowerFlow(ir, constants);
        ir.rejection = result.route == Route::Metal ? "" : "lower:flow";
        return result;
    }
    Lower lower;
    lower.mode = mode;
    lower.coverage = coverage;
    try {
        auto result = lower.run(ir, constants);
        ir.rejection.clear();
        return result;
    } catch (Unsupported &) {
        // A legacy pass can admit a shader and later fail an optimization
        // precondition. Do not lose that program if the general path works.
        // Keep legacy straight-line buffer stride checks authoritative.
        // Image stores have an independent coordinate and view contract.
        bool imageStore = std::ranges::any_of(
            ir.operations, [](const Record &r) { return std::string_view(r.name) == "image_store"; });
        if (mode == Reduction::Direct && stage == "compute" && (ir.blocks.size() > 1 || imageStore)) {
            Coverage general;
            if (recordsFor(container, general, coverage != nullptr, true) > 1 &&
                std::string_view(general.operations.front().name) == "compute_flow") {
                auto result = lowerFlow(general, constants);
                if (result.route == Route::Metal) {
                    ir = std::move(general);
                    return result;
                }
            }
        }
        throw;
    }
} catch (Unsupported &) {
    return {Route::Fallback};
}
} // namespace native
