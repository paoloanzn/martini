#include "native.h"
#include <array>
#include <bit>
#include <fstream>
#include <map>
#include <stdexcept>

namespace native {
namespace {
// compiler/frontend.rs: only POD crosses the ABI; all storage is caller-owned.
struct Record {
    char name[32];
    uint32_t dst[4];
    uint64_t src[6];
    uint32_t width, table, offset, stride, displacement;
};
static_assert(sizeof(Record) == 120 && offsetof(Record, src) == 48);
extern "C" int32_t winmac_ssa(const uint8_t *, size_t, Record *, size_t);
struct Unsupported {};
void require(bool ok) {
    if (!ok)
        throw Unsupported{};
}
using std::to_string;
// Keep linear addresses separate from arbitrary lane data. No address may
// depend on a loaded value, nor can a table pointer be used as arithmetic.
enum class Kind { Group, Local, Table, Literal, Linear, Data, Row, Channel };
struct Value {
    Kind kind;
    uint32_t number = 0;
    std::string expr{};
    std::string msl() const {
        switch (kind) {
        case Kind::Literal:
            return to_string(number) + "u";
        case Kind::Linear:
            return "(i*" + to_string(number) + "u)";
        case Kind::Data:
            return expr;
        default:
            throw Unsupported{};
        }
    }
};
std::string imageSource(const Kernel &k) {
    std::string source =
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void "
        "specialized(texture2d<uint,access::read> src [[texture(0)]], texture2d<uint,access::write> dst "
        "[[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n";
    if (k.input.step)
        source += "    uint4 v = src.read(p);\n";
    source += "    dst.write(uint4(";
    for (unsigned j = 0; j < 4; ++j) {
        if (j)
            source += ", ";
        source += k.channels[j] == 4 ? "0u" : "v[" + to_string(k.channels[j]) + "]";
    }
    return source + "), p);\n}\n";
}
struct Lower {
    Kernel kernel{Route::Metal};
    std::map<uint32_t, Value> values;
    std::string body;
    bool bufferSeen = false;
    Value get(uint64_t arg) const {
        if (arg >> 32)
            return {Kind::Literal, uint32_t(arg)};
        auto it = values.find(arg);
        require(it != values.end());
        return it->second;
    }
    void put(uint32_t dst, Value v) {
        if (v.kind == Kind::Data) {
            auto name = "v" + to_string(dst);
            body += "    uint " + name + " = " + v.expr + ";\n";
            v.expr = name;
        }
        require(values.emplace(dst, v).second);
    }
    Value alu(const Record &r, std::span<const uint32_t> constants) const {
        std::string_view op = r.name;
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
        if (op == "s_mov_b32" || (op == "v_mov_b32" && r.width == 1))
            return a;
        auto b = get(r.src[1]);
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
        if (op == "v_add_nc_u32")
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
        auto x = get(r.src[0]), y = get(r.src[1]);
        require(!bufferSeen && x.kind == Kind::Linear && x.number == 1 && y.kind == Kind::Row);
        kernel.image = true;
        auto &binding = store ? kernel.output : kernel.input;
        require(!binding.step);
        binding = {r.table, r.offset, 8};
        if (store) {
            require(r.width == 15);
            for (unsigned j = 0; j < 4; ++j) {
                auto v = get(r.src[2 + j]);
                require(v.kind == Kind::Channel || (v.kind == Kind::Literal && !v.number));
                kernel.channels[j] = v.kind == Kind::Channel ? v.number : 4;
            }
        } else {
            unsigned dst = 0;
            for (unsigned j = 0; j < 4; ++j)
                if (r.width & (1u << j))
                    put(r.dst[dst++], {Kind::Channel, j});
        }
    }
    void buffer(const Record &r, bool store) {
        require(!kernel.image && kernel.rows == 1);
        bufferSeen = true;
        auto addr = get(r.src[0]);
        require(addr.kind == Kind::Linear && r.width >= 1 && r.width <= 4);
        std::string name = store ? "buffer_store_dword" : "buffer_load_dword";
        if (r.width > 1)
            name += "x" + to_string(r.width);
        require(name == r.name);
        uint64_t step = uint64_t(addr.number) * r.stride;
        // Every access lies wholly inside a lane-private interval. This also
        // excludes record overlap, misaligned dwords and 32-bit wraparound
        // when combined with the launch-time size check in accepts().
        require(step <= UINT32_MAX && step % 4 == 0 && r.displacement % 4 == 0 &&
                uint64_t(r.displacement) + 4 * r.width <= step);
        if (r.stride != 1)
            require(r.displacement + 4 * r.width <= r.stride);
        Binding b{r.table, r.offset, uint32_t(step)};
        auto &binding = store ? kernel.output : kernel.input;
        require(!binding.step || (!store && binding == b));
        binding = b;
        auto index = [&](unsigned j) {
            return "i*" + to_string(step / 4) + "u+" + to_string(r.displacement / 4 + j) + "u";
        };
        // Vectorize only aligned full records. uint3 has 16-byte alignment
        // and must never overwrite the unobserved fourth word.
        bool wide = store && (r.width == 2 || r.width == 4) && step == 4 * r.width;
        if (wide) {
            auto type = "uint" + to_string(r.width);
            body += "    ((device " + type + "*)out)[i] = " + type + "(";
            for (unsigned j = 0; j < r.width; ++j)
                body += (j ? ", " : "") + get(r.src[j + 1]).msl();
            body += ");\n";
        } else
            for (unsigned j = 0; j < r.width; ++j) {
                if (store)
                    body += "    out[" + index(j) + "] = " + get(r.src[j + 1]).msl() + ";\n";
                else
                    put(r.dst[j], {Kind::Data, 0, "in[" + index(j) + "]"});
            }
    }
    Kernel run(std::span<const Record> records, std::span<const uint32_t> constants) {
        kernel.threads = records.front().width;
        kernel.rows = records.front().stride;
        require(std::has_single_bit(kernel.threads) && std::has_single_bit(kernel.rows) &&
                uint64_t(kernel.threads) * kernel.rows <= 1024);
        for (auto &r : records.subspan(1)) {
            std::string_view op = r.name;
            if (op.starts_with("buffer_"))
                buffer(r, op.starts_with("buffer_store_"));
            else if (op == "image_load" || op == "image_store")
                image(r, op == "image_store");
            else
                put(r.dst[0], alu(r, constants));
        }
        auto [t, o, s] = kernel.output;
        require(s && (!kernel.input.step || kernel.input.table != t || kernel.input.offset != o));
        if (kernel.image) {
            kernel.source = imageSource(kernel);
            return kernel;
        }
        kernel.source =
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void specialized(device const uint* in "
            "[[buffer(0)]], device uint* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n" +
            body + "}\n";
        return kernel;
    }
};
} // namespace
Kernel fusePrivateImage(const Kernel &a, const Kernel &b) {
    if (!a.image || !b.image || a.route != Route::Metal || b.route != Route::Metal || !b.input.step ||
        a.threads != b.threads || a.rows != b.rows)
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
bool Kernel::accepts(size_t lanes, size_t inBytes, size_t outBytes) const {
    auto fits = [&](unsigned step, size_t length) {
        return !step || (lanes <= UINT32_MAX / step && lanes <= length / step);
    };
    return !image && route == Route::Metal && threads && lanes && lanes % threads == 0 &&
           fits(input.step, inBytes) && fits(output.step, outBytes);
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
Kernel compile(std::span<const uint8_t> container, std::span<const uint32_t> constants) try {
    if (container.empty())
        return {Route::Invalid};
    std::array<Record, 256> records;
    int count = winmac_ssa(container.data(), container.size(), records.data(), records.size());
    if (count < 0)
        return {Route::Invalid};
    if (!count)
        return {Route::OtherStage};
    if (count == 1)
        return {Route::Fallback};
    return Lower{}.run({records.data(), size_t(count)}, constants);
} catch (Unsupported &) {
    return {Route::Fallback};
}
} // namespace native
