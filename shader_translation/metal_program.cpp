#include "metal_program.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
namespace martini::shader {
// emit/sampler.rs: SQ_IMG_SAMP_WORD0..3. The comparison operation is
// selected by the instruction, not by the sampler's default compare function.
StaticSampler StaticSampler::fromWords(std::array<uint32_t, 4> words) {
    auto [modes, lod, filters, borderWord] = words;
    constexpr unsigned addresses[] = {1, 2, 3, 5, 3, 5, 4, 5}, reduction[] = {0, 2, 3, 0};
    unsigned mag = filters >> 20 & 3, min = filters >> 22 & 3, mip = filters >> 26 & 3;
    auto base = mag >= 2 || min >= 2 ? 0x54u : (min << 4) | (mag << 2);
    auto filter = base | unsigned(mip == 2) | (reduction[modes >> 29 & 3] << 7);
    return {filter,
            {addresses[modes & 7], addresses[modes >> 3 & 7], addresses[modes >> 6 & 7]},
            float(int32_t(filters << 18) >> 18) / 256,
            1u << std::min(4u, modes >> 9 & 7),
            (modes >> 12 & 7) + 1,
            (borderWord >> 30) % 3,
            mip ? float(lod & 4095) / 256 : 0.f,
            mip ? float(lod >> 12 & 4095) / 256 : 0.f};
}
unsigned StaticSampler::hostFilter(bool anisoPointMip) const {
    return !anisoPointMip && (filter & ~0x180u) == 0x54 ? filter | 1 : filter;
}
namespace {
using std::format;
using std::string;
using Name = std::string_view;
Name option(const char* key, Name fallback = {}) {
    auto p = std::getenv(key);
    return p ? Name(p) : fallback;
}
Name trimmed(Name input) {
    constexpr Name space = " \t\n\v\r\f";
    auto first = input.find_first_not_of(space);
    if (first == input.npos) {
        return {};
    }
    return input.substr(first, input.find_last_not_of(space) - first + 1);
}
bool numericSwitch(const char* key) {
    auto text = trimmed(option(key));
    if (text.empty()) {
        return false;
    }
    if (text.starts_with('+') || text.starts_with('-')) {
        text.remove_prefix(1);
    }
    // The title switches test digits for nonzero, not integer range.
    if (text.empty() || text.find_first_not_of("0123456789") != text.npos) {
        std::fprintf(stderr, "%s is not a numeric switch; keeping it off\n", key);
        return false;
    }
    return text.find_first_not_of('0') != text.npos;
}
// native/shaders.rs: use the same normalized switch values for compilation
// and retention. In particular, "true" is not a request to build a BVH.
struct NativeOptions {
    enum Fence : uint8_t { automatic, combined, split, lds };
    static Fence barrierFence(Name value) {
        value = trimmed(value);
        if (value == "combined") {
            return combined;
        }
        if (value == "split") {
            return split;
        }
        if (value == "lds") {
            return lds;
        }
        if (!value.empty()) {
            std::fprintf(stderr, "MARTINI_BARRIER_FENCE: expected combined, lds or split; "
                                 "keeping the translator's barriers\n");
        }
        return automatic;
    }
    static uint32_t readBits() {
        auto text = trimmed(option("MARTINI_SHADER_OPT", "1024"));
        if (text.empty()) {
            return 0;
        }
        bool hex = text.starts_with("0x");
        uint32_t bits = 0;
        auto end = text.data() + text.size();
        auto [ptr, ec] = std::from_chars(text.data() + (hex ? 2 : 0), end, bits, hex ? 16 : 10);
        return ec == std::errc{} && ptr == end ? bits : 0;
    }
    uint32_t shaderBits = readBits();
    bool builder = numericSwitch("MARTINI_BVH_BUILDER");
    bool paired = trimmed(option("MARTINI_PAIRED_WAVES")) != "0";
    bool graphicsMemory = option("MARTINI_GFX_PAGE_TABLE") != "0";
    bool half = numericSwitch("MARTINI_NATIVE_F16");
    bool volume = option("MARTINI_VOLUME_UAV_RANGE") == "1";
    bool typedUnchecked = numericSwitch("MARTINI_TYPED_WRITES_UNCHECKED");
    bool localWaves = numericSwitch("MARTINI_SHADER_PARTICLE_LOCAL_WAVES");
    bool ifConvert = !numericSwitch("MARTINI_NO_IF_CONVERT");
    bool syncLoops = !numericSwitch("MARTINI_NO_SYNC_LOOPS");
    bool commWaves = !numericSwitch("MARTINI_NO_COMM_WAVES");
    bool wideExits = option("MARTINI_SHADER_WIDE_LOOP_EXITS") != "0";
    bool waterLighting = option("MARTINI_SHADER_WATER_TILE_LIGHTING") != "0";
    bool shadow = numericSwitch("MARTINI_SHADER_SHADOW_OCCLUSION");
    bool init = option("MARTINI_LDS_FIRST_INIT") != "0";
    bool bounds = numericSwitch("MARTINI_LDS_BOUNDS");
    Fence fence = barrierFence(option("MARTINI_BARRIER_FENCE"));
    unsigned branch() const {
        auto mode = trimmed(option("MARTINI_BVH_BRANCH"));
        return !builder ? 0u : unsigned(mode == "1") + 2u * unsigned(mode == "2");
    }
    unsigned bvhBranch = branch();
    bool reduceGuards = option("MARTINI_REDUCE_PC_GUARDS") == "1";
    bool groupActive = option("MARTINI_GROUP_ACTIVE") == "1";
    bool reducePixelGuards = option("MARTINI_REDUCE_PS_GUARDS") == "1";
    uint64_t key() const {
        return uint64_t(builder) | (uint64_t(paired) << 1) | (uint64_t(graphicsMemory) << 2) |
               (uint64_t(half) << 3) | (uint64_t(volume) << 4) | (uint64_t(init) << 5) |
               (uint64_t(bounds) << 6) | (uint64_t(fence) << 7) | (uint64_t(bvhBranch) << 9) |
               (uint64_t(shadow) << 11) | (uint64_t(localWaves) << 12) |
               (uint64_t(ifConvert) << 13) | (uint64_t(syncLoops) << 14) |
               (uint64_t(commWaves) << 15) | (uint64_t(wideExits) << 16) |
               (uint64_t(waterLighting) << 17) | (uint64_t(typedUnchecked) << 19) |
               (uint64_t(reduceGuards) << 20) | (uint64_t(groupActive) << 21) |
               (uint64_t(reducePixelGuards) << 22) | (uint64_t(shaderBits) << 32);
    }
};
const NativeOptions& nativeOptions() {
    static const NativeOptions options;
    return options;
}
uint32_t literal(unsigned n) {
    if (n >= 128 && n <= 192) {
        return n - 128;
    }
    if (n >= 193 && n <= 208) {
        return 192u - n;
    }
    constexpr float floats[] = {0.5f, -0.5f, 1, -1, 2, -2, 4, -4, 0.15915494309189535f};
    if (n >= 240 && n < 240 + std::size(floats)) {
        return std::bit_cast<uint32_t>(floats[n - 240]);
    }
    throw Error(format("unhandled constant {}", n));
}
string constant(unsigned n) {
    return format("{}u", literal(n));
}
Register reg(Operand operand) {
    if (operand.kind == Operand::vector) {
        return firstVector + operand.value;
    }
    if (operand.kind == Operand::scalar) {
        return operand.value;
    }
    throw Error("expected register");
}
Value lookup(const std::vector<Binding>& bindings, Register r) {
    auto it = std::ranges::find(bindings, r, &Binding::reg);
    if (it == bindings.end()) {
        throw Error("unbound shader value");
    }
    return it->value;
}
string name(Value value) {
    return format("t{}", value);
}
string bits(string x) {
    return "as_type<uint>(" + x + ")";
}
string real(string x) {
    return "as_type<float>(" + x + ")";
}
string outputScale(string x, unsigned modifier) {
    static constexpr const char* scale[] = {"1.0f", "2.0f", "4.0f", "0.5f"};
    if (modifier > 3) {
        throw Error("output scale");
    }
    return modifier ? format("scaleOutput({},{})", x, scale[modifier]) : x;
}
bool hasCarry(Name n, const VectorAlu& f) {
    return f.carry && (n.ends_with("_co_u32") || n.ends_with("_co_ci_u32"));
}
string carryWords(Name n, const VectorAlu& f, string x, string y, const string& carry) {
    if (n.starts_with("v_subrev")) {
        std::swap(x, y);
    }
    return format("carryWords({},{},{},{},{})", x, y, carry, n.starts_with("v_add"), f.clamp);
}
string insertByte(const string& value, const string& index, const string& word) {
    auto byte = format("uint(fmin(fmax(rint({}),0.0f),255.0f))", value);
    auto shift = format("(({}&3u)<<3u)", index);
    return format("(({0}&~(255u<<{1}))|({2}<<{1}))", word, shift, byte);
}
string packedMath(Name n, const string& x, const string& y, const string& z) {
    if (n == "v_mul_u32_u24") {
        return format("(({}&16777215u)*({}&16777215u))", x, y);
    }
    if (n == "v_perm_b32") {
        return format("permBytes({},{},{})", x, y, z);
    }
    if (n == "v_bfi_b32") {
        return format("(({}&{})|(~{}&{}))", x, y, x, z);
    }
    if (n == "v_ashrrev_i32") {
        return format("as_type<uint>(as_type<int>({})>>({}&31u))", y, x);
    }
    if (n == "s_mul_hi_u32") {
        return format("mulhi({},{})", x, y);
    }
    if (n == "v_mac_f32") {
        return format("({}*{}+{})", x, y, z);
    }
    if (n == "v_add_lshl_u32") {
        return format("(({}+{})<<({}&31u))", x, y, z);
    }
    if (n == "v_add3_u32") {
        return format("({}+{}+{})", x, y, z);
    }
    if (n == "v_mad_u32_u24") {
        return format("(({}&0xffffffu)*({}&0xffffffu)+{})", x, y, z);
    }
    if (n == "v_lshl_or_b32") {
        return format("(({}<<({}&31u))|{})", x, y, z);
    }
    if (n == "v_lshl_add_u32") {
        return format("(({}<<({}&31u))+{})", x, y, z);
    }
    return {};
}
string bitAndExtrema(Name n, const string& x, const string& y, const string& z) {
    if (n == "v_alignbit_b32") {
        return format("uint(((ulong({})<<32u)|{})>>({}&31u))", x, y, z);
    }
    if (n == "v_alignbyte_b32") {
        return format("uint(((ulong({})<<32u)|{})>>(({}&3u)<<3u))", x, y, z);
    }
    if (n == "v_bfm_b32") {
        return format("(((1u<<({}&31u))-1u)<<({}&31u))", x, y);
    }
    if (n == "s_not_b32" || n == "v_not_b32") {
        return "(~" + x + ")";
    }
    if (n == "v_bcnt_u32_b32") {
        return format("(popcount({})+{})", x, y);
    }
    if (n == "s_bfe_i32") {
        return format("signedField({},{})", x, y);
    }
    if (n == "v_min3_u32" || n == "v_max3_u32") {
        return format("{0}({0}({1},{2}),{3})", n == "v_min3_u32" ? "min" : "max", x, y, z);
    }
    if (n == "v_max3_f32" || n == "v_min3_f32") {
        return format("{0}({0}({1},{2}),{3})", n == "v_max3_f32" ? "fmax" : "fmin", x, y, z);
    }
    return {};
}
bool dppInteger(Name n) {
    return n == "v_add_nc_u32" || n == "v_or_b32" || n == "v_xor_b32" || n == "v_and_b32" ||
           n == "v_min_u32" || n == "v_max_u32";
}
bool scalarExtremum(Name n) {
    return n == "s_min_i32" || n == "s_max_i32" || n == "s_min_u32" || n == "s_max_u32";
}
// SOP2 sets SCC if it selected the first operand. A tie uses the second.
string preferFirst(Name n, const string& x, const string& y) {
    auto type = n.ends_with("_i32") ? "int" : "uint";
    return format("(as_type<{0}>({1}){2}as_type<{0}>({3}))", type, x,
                  n.starts_with("s_min_") ? "<" : ">", y);
}
string integerOperation(Name n, const string& x, const string& y, const string& z) {
    if (auto expr = bitAndExtrema(n, x, y, z); !expr.empty()) {
        return expr;
    }
    if (auto expr = packedMath(n, x, y, z); !expr.empty()) {
        return expr;
    }
    if (n == "v_xad_u32") {
        return format("(({}^{})+{})", x, y, z);
    }
    if (n == "v_mad_f32" || n == "v_madak_f32" || n == "v_madmk_f32") {
        return format("({}*{}+{})", x, y, z);
    }
    if (n == "s_brev_b32" || n == "v_bfrev_b32") {
        return "reverse_bits(" + x + ")";
    }
    if (n == "v_and_or_b32") {
        return format("(({}&{})|{})", x, y, z);
    }
    if (n == "v_or3_b32") {
        return format("({}|{}|{})", x, y, z);
    }
    if (n == "v_xor3_b32") {
        return format("({}^{}^{})", x, y, z);
    }
    if (n == "v_min_u32" || n == "v_max_u32") {
        return format("{}({},{})", n == "v_max_u32" ? "max" : "min", x, y);
    }
    if (n == "v_bfe_u32") {
        return format("extract_bits({},{}&31u,{}&31u)", x, y, z);
    }
    return {};
}
string shiftsAndConversions(Name op, const string& x, const string& y) {
    if (op == "s_max_u32" || op == "s_min_u32") {
        return format("{}({},{})", op == "s_max_u32" ? "max" : "min", x, y);
    }
    if (op == "s_bfe_u32") {
        return format("extractField({},{})", x, y);
    }
    if (op == "v_lshlrev_b32" || op == "v_lshrrev_b32") {
        return format("({}{}({}&31u))", y, op == "v_lshlrev_b32" ? "<<" : ">>", x);
    }
    if (op == "v_cvt_f32_u32" || op == "v_cvt_f32_i32") {
        return format("float({})", op == "v_cvt_f32_i32" ? format("as_type<int>({})", x) : x);
    }
    throw Error(string(op));
}
string specialMath(Name op, const string& x, const string& y, const string& z) {

    if (op == "v_fma_legacy_f32") {
        return format("(({0}==0.0f||{1}==0.0f)?fma(0.0f,0.0f,{2}):fma({0},{1},{2}))", x, y, z);
    }
    if (op == "v_mul_legacy_f32") {
        return format("(({0}==0.0f||{1}==0.0f)?0.0f:({0}*{1}))", x, y);
    }
    if (op == "v_min_i32" || op == "v_max_i32") {
        return format("as_type<uint>({}(as_type<int>({}),as_type<int>({})))",
                      op == "v_min_i32" ? "min" : "max", x, y);
    }
    if (op == "v_mul_hi_u32") {
        return format("mulhi({},{})", x, y);
    }
    if (op == "v_mul_hi_i32") {
        return format("as_type<uint>(mulhi(as_type<int>({}),as_type<int>({})))", x, y);
    }
    if (op == "v_med3_u32") {
        return format("clamp({0},min({1},{2}),max({1},{2}))", x, y, z);
    }
    if (op == "v_med3_f32") {
        return format("fmax(fmin({0},{1}),fmin(fmax({0},{1}),{2}))", x, y, z);
    }
    if (op.starts_with("v_cvt_f32_ubyte")) {
        return format("float(({}>>{}u)&255u)", x, 8 * (op.back() - '0'));
    }
    return shiftsAndConversions(op, x, y);
}
string fractional(Name op, const string& x) {
    if (op == "v_fract_f32") {
        return format("min({0}-floor({0}),0x1.fffffep-1f)", x);
    }
    if (op == "v_rcp_f32" || op == "v_rcp_iflag_f32") {
        return "(1.0f/" + x + ")";
    }
    static const std::unordered_map<Name, Name> round = {{"v_rndne_f32", "rint"},
                                                         {"v_floor_f32", "floor"},
                                                         {"v_ceil_f32", "ceil"},
                                                         {"v_trunc_f32", "trunc"}};
    if (auto it = round.find(op); it != round.end()) {
        return format("{}({})", it->second, x);
    }
    return {};
}
string arithmetic(Name op, const std::array<string, 3>& v) {
    const auto& [x, y, z] = v;
    static const std::unordered_map<Name, Name> infix = {
        {"v_add_f32", "+"},    {"v_mul_f32", "*"}, {"v_sub_f32", "-"}, {"v_add_nc_u32", "+"},
        {"v_sub_nc_u32", "-"}, {"v_and_b32", "&"}, {"v_or_b32", "|"},  {"v_xor_b32", "^"},
        {"v_mul_lo_u32", "*"}, {"s_and_b32", "&"}, {"s_or_b32", "|"},  {"s_xor_b32", "^"},
        {"s_add_u32", "+"},    {"s_sub_u32", "-"}, {"s_mul_i32", "*"}};
    if (auto it = infix.find(op); it != infix.end()) {
        return format("({}{}{})", x, it->second, y);
    }
    if (op == "v_mov_b32" || op == "s_mov_b32") {
        return x;
    }
    if (op == "v_fma_f32") {
        return format("fma({},{},{})", x, y, z);
    }
    if (op == "v_subrev_f32" || op == "v_subrev_nc_u32") {
        return format("({}-{})", y, x);
    }
    if (op == "v_min_f32" || op == "v_max_f32") {
        return format("{}({},{})", op == "v_min_f32" ? "fmin" : "fmax", x, y);
    }
    if (auto expr = fractional(op, x); !expr.empty()) {
        return expr;
    }
    return specialMath(op, x, y, z);
}
// GFX10 UFMT enumerates the numeric variants of each size consecutively.
struct TypedFormat {
    enum Numeric { unorm, snorm, uscaled, sscaled, uint_, sint, float_ } type;
    std::array<unsigned, 4> widths;
    static TypedFormat decode(int code) {
        struct Group {
            unsigned count;
            std::array<unsigned, 4> widths;
        };
        constexpr Group groups[] = {{6, {8}},
                                    {7, {16}},
                                    {6, {8, 8}},
                                    {3, {32}},
                                    {7, {16, 16}},
                                    {7, {11, 11, 10}},
                                    {7, {10, 11, 11}},
                                    {6, {2, 10, 10, 10}},
                                    {6, {10, 10, 10, 2}},
                                    {6, {8, 8, 8, 8}},
                                    {3, {32, 32}},
                                    {7, {16, 16, 16, 16}},
                                    {3, {32, 32, 32}},
                                    {3, {32, 32, 32, 32}}};
        auto n = unsigned(code) - 1;
        for (auto& g : groups) {
            if (n < g.count) {
                return {Numeric(n + (g.count == 3 ? 4 : 0)), g.widths};
            }
            n -= g.count;
        }
        throw Error("unsupported typed buffer format");
    }
    // lower.rs::norm_parts: keeping 24-width bits in the high factor
    // makes its product with every representable code exact. A fused final
    // sum avoids rounding endpoints before a D16 conversion or integer use.
    static string normalized(const string& code, unsigned width) {
        double reciprocal = 1.0 / ((1u << width) - 1u);
        unsigned dropped = 53 - (24 - width);
        auto hi =
            std::bit_cast<double>((std::bit_cast<uint64_t>(reciprocal) >> dropped) << dropped);
        auto high = std::bit_cast<uint32_t>(float(hi));
        auto low = std::bit_cast<uint32_t>(float(reciprocal - hi));
        return bits(format("fma(float({0}),as_type<float>({1}u),float({0})*as_type<float>({2}u))",
                           code, high, low));
    }
    string convert(string raw, unsigned width) const {
        if (width == 32) {
            return raw;
        }
        unsigned shift = 32 - width;
        auto x = format("(as_type<int>({}<<{}u)>>{}u)", raw, shift, shift);
        switch (type) {
        case unorm:
            return normalized(raw, width);
        case snorm:
            return normalized(format("max({},-{})", x, (1u << (width - 1)) - 1), width - 1);
        case uscaled:
            return bits("float(" + raw + ")");
        case sscaled:
            return bits("float(" + x + ")");
        case uint_:
            return raw;
        case sint:
            return format("as_type<uint>({})", x);
        case float_:
            return bits(
                format("float(as_type<half>(ushort({}<<{}u)))", raw, width == 16 ? 0 : 15 - width));
        }
    }
    string channel(unsigned slot, const string& offset, unsigned i) const {
        unsigned pos = 0, total = 0;
        for (unsigned j = 0; j < 4; j++) {
            total += widths[j];
            if (j < i) {
                pos += widths[j];
            }
        }
        unsigned width = widths.at(i);
        if (!width) {
            if (i != 3) {
                return "0u";
            }
            return type == uint_ || type == sint ? "1u" : "0x3f800000u";
        }
        auto raw = format("read{0}(b{1},ranges[2*{1}],{2}+{3}u)", std::min(total, 32u), slot,
                          offset, 4 * (pos / 32));
        if (width < 32) {
            raw = format("(({}>>{}u)&{}u)", raw, pos % 32, (1u << width) - 1);
        }
        return convert(raw, width);
    }
    string halfChannel(unsigned slot, const string& offset, unsigned i) const {
        if (!widths.at(i)) {
            if (i != 3) {
                return "0u";
            }
            return type == uint_ || type == sint ? "1u" : "0x3c00u";
        }
        auto raw = channel(slot, offset, i);
        if (type == uint_ || type == sint) {
            return format("({}&65535u)", raw);
        }
        return format("uint(as_type<ushort>(half({})))", real(raw));
    }
    void load(Name n, unsigned slot, const string& offset, const auto& write) const {
        unsigned count = n.size() - n.rfind('_') - 1;
        bool d16 = n.contains("_d16_");
        for (unsigned i = 0; i < count; i += d16 ? 2 : 1) {
            if (!d16) {
                write(i, channel(slot, offset, i));
                continue;
            }
            auto word = halfChannel(slot, offset, i);
            if (i + 1 < count) {
                word += format("|({}<<16u)", halfChannel(slot, offset, i + 1));
            }
            write(i / 2, word);
        }
    }
};
bool shiftedAdd(Name n) {
    return n.starts_with("s_lshl") && n.ends_with("_add_u32");
}
string shiftSum(Name n, const string& a, const string& b) {
    // The full sum sets SCC if the shift alone dropped bits, even when b is zero.
    return format("((ulong({})<<{}u)+ulong({}))", a, n[6], b);
}
bool addOperation(Name op) {
    return op == "s_add_i32" || op == "s_sub_i32" || op == "s_add_u32" || op == "s_sub_u32";
}
struct IntegerAdd {
    bool sub, isSigned;
    explicit IntegerAdd(Name n) : sub(n.starts_with("s_sub")), isSigned(n.ends_with("_i32")) {}
    string expression(const string& a, const string& b) const {
        return format("({}{}{})", a, sub ? "-" : "+", b);
    }
    string status(const string& a, const string& b, const string& c) const {
        if (isSigned) {
            return format("(({0}({1}^{2})&({1}^{3}))>>31u)!=0u", sub ? "" : "~", a, b, c);
        }
        return sub ? format("{}<{}", a, b) : format("{}<{}", c, a);
    }
};
string highWord(Operand src, const auto& read) {
    if (src.kind == Operand::literal) {
        return "0u";
    }
    if (src.kind == Operand::constant) {
        return src.value >= 193 && src.value <= 208 ? "~0u" : "0u";
    }
    if (src.kind == Operand::scalar && src.value == 125) {
        return "0u";
    }
    ++src.value;
    return read(src);
}
// lower.rs::inputs: registers above the hardware-initialized range can
// survive into a phi from an untaken edge. VCC_HI is scratch on wave32.
bool undefinedScalar(Register r, unsigned initialized, bool wave64) {
    return r >= initialized && (r <= 105 || (!wave64 && r == 107));
}
bool multiplyWide(Name n) {
    return n == "v_mad_u64_u32" || n == "v_mad_i64_i32";
}
string wideProduct(Name n, const VectorAlu& f, const auto& read) {
    return format("wideMultiply({},{},(ulong({})<<32u)|ulong({}),{},{})", read(f.src[0]),
                  read(f.src[1]), highWord(f.src[2], read), read(f.src[2]), n == "v_mad_i64_i32",
                  f.clamp);
}
bool wideShift(Name n) {
    return n == "v_lshrrev_b64" || n == "v_lshlrev_b64" || n == "v_ashrrev_i64";
}
string shift64(Name n, const VectorAlu& f, const auto& read) {
    auto hi = highWord(f.src[1], read);
    auto pair = format("((ulong({})<<32u)|ulong({}))", hi, read(f.src[1]));
    if (n == "v_ashrrev_i64") {
        pair = "as_type<long>(" + pair + ")";
    }
    return format("ulong({}{}({}&63u))", pair, n == "v_lshlrev_b64" ? "<<" : ">>", read(f.src[0]));
}
string fieldMask64(const string& width, const string& offset) {
    return format("(((1ul<<({}&63u))-1ul)<<({}&63u))", width, offset);
}
bool scalarTest(Name n) {
    return n.starts_with("s_cmp_") || n.starts_with("s_cmpk_") || n.starts_with("s_bitcmp");
}
string compareImmediate(Name n, const ScalarAlu& f) {
    return format("{}u",
                  n.ends_with("_i32") ? uint32_t(int16_t(f.immediate)) : uint32_t(f.immediate));
}
string testBit(Name n, const string& low, const string& bit, const auto& high) {
    auto word = n.ends_with("_b64") ? format("(({}&32u)?{}:{})", bit, high(), low) : low;
    return format("((({}>>({}&31u))&1u)=={}u)", word, bit, n.starts_with("s_bitcmp1") ? 1 : 0);
}
string comparison(Name n, string x, string y) {
    static const std::unordered_map<Name, Name> checks = {{"eq", "=="}, {"lg", "!="}, {"ne", "!="},
                                                          {"lt", "<"},  {"gt", ">"},  {"ge", ">="},
                                                          {"le", "<="}};
    auto pred = checks.find(n.substr(n.starts_with("s_cmpk_") ? 7 : 6, 2));
    if (pred == checks.end()) {
        throw Error(string(n));
    }
    if (n.ends_with("_i32")) {
        x = "as_type<int>(" + x + ")";
        y = "as_type<int>(" + y + ")";
    } else if (!n.ends_with("_u32")) {
        throw Error(string(n));
    }
    return format("{}{}{}", x, pred->second, y);
}
void collectConstants(MetalProgram& result, const RegisterValues& values,
                      std::span<const RootParameter> roots) {
    for (auto& param : roots) {
        if (param.type != 0) {
            continue;
        }
        if (param.user >= 128 || param.words > 128u - param.user) {
            throw Error("constant register range");
        }
        if (std::ranges::any_of(values.inputs, [&](auto& b) {
                return b.reg >= param.user && b.reg - param.user < param.words;
            })) {
            result.constants.push_back(param);
        }
    }
}
struct HardwareField {
    unsigned id, offset;
    uint32_t bits;
    explicit HardwareField(const ScalarAlu& f)
        : id(f.immediate & 63), offset((f.immediate >> 6) & 31) {
        auto width = 1u + (f.immediate >> 11);
        if (id != 20 && id != 21 && id != 1) {
            throw Error("unknown hardware register");
        }
        if (offset + width > 32) {
            throw Error("invalid hardware field");
        }
        bits = uint32_t((uint64_t(1) << width) - 1);
    }
    string load() const {
        return format("((hw[{}]>>{}u)&{}u)", id, offset, bits);
    }
    string write(const ScalarAlu& f, const string& source) const {
        if (id == 1 && (offset != 2 || bits != 3 || f.src[0].kind != Operand::literal ||
                        (f.src[0].value != 0 && f.src[0].value != 3))) {
            throw Error("floating point mode");
        }
        return format("hw[{0}]=(hw[{0}]&{1}u)|((({2})&{3}u)<<{4}u);\n", id, ~(bits << offset),
                      source, bits, offset);
    }
};
template <typename Read>
string bufferOffset(const BufferAccess& f, unsigned at, Read read, bool rootView = false) {
    auto offset = format("(ulong({})+{}u", read(f.soffset), f.offset);
    auto addr = f.addr;
    if (f.idxen) {
        // A raw root view has no host stride. Its shader-built descriptor
        // supplies the byte stride in bits 16-29 of the high address word.
        auto high = f.resource;
        ++high.value;
        auto stride =
            rootView ? format("(({}>>16u)&16383u)", read(high)) : format("ranges[2*{}].z", at);
        offset += format("+ulong({})*{}", read(addr), stride);
        ++addr.value;
    }
    if (f.offen) {
        offset += "+" + read(addr);
    }
    return offset + ")";
}
std::optional<string> narrowLoad(Name n, unsigned at, const string& offset) {
    bool half = n == "buffer_load_sshort" || n == "buffer_load_ushort";
    if (!half && n != "buffer_load_sbyte" && n != "buffer_load_ubyte") {
        return {};
    }
    auto load = format("read{0}(b{1},ranges[2*{1}],{2})", half ? 16 : 8, at, offset);
    if (n.starts_with("buffer_load_s")) {
        auto count = half ? 16 : 24;
        return format("as_type<uint>(as_type<int>({0}<<{1}u)>>{1}u)", load, count);
    }
    return load;
}
string bufferAtomicCall(Name n, unsigned at, const string& offset, const auto& read) {
    // lower.rs: subtraction uses negated input, and compare-exchange takes
    // (replacement, expected). GLC determines whether to retain the old word.
    constexpr Name operations[] = {
        "buffer_atomic_add",  "buffer_atomic_and",    "buffer_atomic_or",   "buffer_atomic_xor",
        "buffer_atomic_smin", "buffer_atomic_smax",   "buffer_atomic_umin", "buffer_atomic_umax",
        "buffer_atomic_swap", "buffer_atomic_cmpswap"};
    auto value = read(0);
    if (n == "buffer_atomic_sub") {
        value = format("(0u-{})", value);
        n = "buffer_atomic_add";
    }
    auto it = std::ranges::find(operations, n);
    if (it == std::end(operations)) {
        throw Error(string(n));
    }
    auto expected = n == "buffer_atomic_cmpswap" ? read(1) : "0u";
    return format("atomic32(b{0},ranges[2*{0}],{1},{2},{3},{4}u)", at, offset, value, expected,
                  it - operations);
}
string rawBufferStore(Name n, unsigned at, const string& offset, unsigned count, const auto& read) {
    if (n == "buffer_store_short" || n == "buffer_store_byte") {
        return format("writeSubword(b{0},ranges[2*{0}],{1},{2},{3}u);\n", at, offset, read(0),
                      n == "buffer_store_short" ? 2 : 1);
    }
    if (!n.starts_with("buffer_store_dword")) {
        throw Error(string(n));
    }
    string body = format("{{ulong base={};\n", offset);
    for (unsigned k = 0; k < count; k++) {
        body += format("write32(b{0},ranges[2*{0}],base+{1}u,{2});\n", at, 4 * k, read(k));
    }
    return body + "}\n";
}
constexpr auto byteLoads = R"(
uint sadWords(uint a,uint b,uint acc,uint width,bool masked,bool high,bool sat){
    uint mask=0xffffffffu>>(32u-width);
    uint sum=0u;
    for(uint shift=0u;shift<32u;shift+=width){
        uint x=(a>>shift)&mask,y=(b>>shift)&mask;
        if(!masked||y)sum+=max(x,y)-min(x,y);
    }
    if(high)sum<<=16u;
    return sat&&acc+sum<sum?~0u:acc+sum;
}
uint dotBytes(uint a,uint b,uint acc){
    int4 product=int4(as_type<char4>(a))*int4(as_type<char4>(b));
    return acc+uint(product.x+product.y+product.z+product.w);
}
ulong2 wideMultiply(uint x,uint y,ulong addend,bool sign,bool sat){
    ulong product=sign?as_type<ulong>(long(as_type<int>(x))*long(as_type<int>(y))):ulong(x)*ulong(y);
    ulong sum=product+addend;
    bool overflow=sign?(((sum^product)&(sum^addend))>>63u)!=0ul:sum<addend;
    if(sat&&overflow)sum=sign?0x7ffffffffffffffful+(product>>63u):~0ul;
    return ulong2(sum,ulong(overflow));
}
uint quadExpand(uint x){
    x|=x>>1u;
    x|=x>>2u;
    return (x&0x11111111u)*15u;
}
uint quadBits(uint x){
    x|=x>>1u;
    x=(x|(x>>2u))&0x11111111u;
    x=(x|(x>>3u))&0x03030303u;
    x=(x|(x>>6u))&0x000f000fu;
    return (x|(x>>12u))&255u;
}
uint repeatBits(uint x){
    x&=65535u;
    x=(x|(x<<8u))&0x00ff00ffu;
    x=(x|(x<<4u))&0x0f0f0f0fu;
    x=(x|(x<<2u))&0x33333333u;
    x=(x|(x<<1u))&0x55555555u;
    return x|(x<<1u);
}
uint leadingPair(uint lo,uint hi,bool sign){
    uint mask=sign?0u-(hi>>31u):0u;
    lo^=mask;hi^=mask;
    return hi?clz(hi):lo?32u+clz(lo):~0u;
}
float4 cubeParts(float x,float y,float z){
    if(fabs(z)>=fabs(x)&&fabs(z)>=fabs(y))return float4(z<0?5:4,z<0?-x:x,-y,2*z);
    if(fabs(y)>=fabs(x))return float4(y<0?3:2,x,y<0?-z:z,2*y);
    return float4(x<0?1:0,x<0?z:-z,-y,2*x);
}
float3 cubeDirection(float s,float t,uint face){
    float u=2*s-3,v=2*t-3;
    switch(face){
    case 1:return float3(-1,-v,u);
    case 2:return float3(u,1,v);
    case 3:return float3(u,-1,-v);
    case 4:return float3(u,-v,1);
    case 5:return float3(-u,-v,-1);
    default:return float3(1,-v,-u);
    }
}

uint permBytes(uint x,uint y,uint selectors){
    uint result=0;
    for(uint k=0;k<32;k+=8){
        uint b=(selectors>>k)&255u;
        uint data=((b<4u?y:x)>>((b&3u)*8u))&255u;
        uint sign=(b<10u?y:x)>>(15u+(b&1u)*16u);
        uint octet=b<8u?data:b<12u?(sign&1u)*255u:b==12u?0u:255u;
        result|=octet<<k;
    }
    return result;
}
uint classBit(uint raw){
    uint mag=raw&0x7fffffffu;
    if(mag>0x7f800000u)return (raw&0x400000u)?2u:1u;
    uint rank=mag==0u?0u:mag<0x800000u?1u:mag<0x7f800000u?2u:3u;
    return 1u<<((raw>>31)?5u-rank:6u+rank);
}
uint read32(device const uchar* p, uint4 range, ulong offset){
    if(offset+4>range.y)return 0;
    return as_type<uint>(*reinterpret_cast<device const packed_uchar4*>(p+range.x+offset));
}
uint extractField(uint x,uint control){
    return extract_bits(x,control&31u,min(32u-(control&31u),(control>>16u)&127u));
}
uint signedField(uint x,uint control){
    uint offset=control&31u, width=min(32u-offset,(control>>16u)&127u);
    return width==0u?0u:as_type<uint>(extract_bits(as_type<int>(x),offset,width));
}
uint2 carryWords(uint x,uint y,uint ci,bool add,bool sat){
    uint part=add?x+y:x-y;
    uint total=add?part+ci:part-ci;
    bool carry=add?(part<x||total<part):(x<y||part<ci);
    if(sat&&carry)total=add?0xffffffffu:0u;
    return uint2(total,uint(carry));
}
float scaleOutput(float x,float factor){
    if((as_type<uint>(x)&0x7f800000u)==0u)return 0.0f;
    float r=x*factor;
    return (as_type<uint>(r)&0x7f800000u)==0u?0.0f:r;
}
float halfTurns(float turns,bool sine){
    float part=turns-rint(turns);
    if(isnan(part))return part;
    if(sine&&turns==0.0f)return turns;
    if(fabs(part)==(sine?0.5f:0.25f))return 0.0f;
    return sine?precise::sin(6.283185307179586f*part):precise::cos(6.283185307179586f*part);
}
uint narrow16(float x,uint mode){
    half rounded=half(x);
    uint halfBits=uint(as_type<ushort>(rounded));
    return halfBits-uint((mode&12u)==12u&&abs(float(rounded))>abs(x));
}
uint toSigned(float x){
    if(isnan(x))return 0u;
    if(x>=2147483648.f)return 0x7fffffffu;
    if(x<=-2147483648.f)return 0x80000000u;
    return as_type<uint>(int(x));
}
uint toUnsigned(float x){
    if(!(x>0.0f))return 0u;
    return x>=4294967296.f?~0u:uint(x);
}
uint read16(device const uchar* p,uint4 range,ulong offset){
    if(offset+2>range.y)return 0u;
    return uint(p[range.x+offset])|(uint(p[range.x+offset+1])<<8u);
}
uint read8(device const uchar* p, uint4 range, ulong offset){
    return offset>=range.y?0u:uint(p[range.x+offset]);
}
)";
constexpr auto formattedLoads = R"(
uint4 fetch(device const uchar* p,uint4 r,ulong a){
    // The host encodes scalar width, component count and numeric conversion.
    uint count=(r.w>>8)&255u,bytes=r.w&255u,mode=r.w>>16;
    if(!r.w||a>r.y||bytes*count>r.y-a)return uint4(0u);
    if(mode==5u||mode==6u){
        uint value=read32(p,r,a);
        uint4 texel=(uint4(value)>>uint4(0,10,20,30))&uint4(1023,1023,1023,3);
        if(mode==6u)return texel;
        return as_type<uint4>(float4(texel)/float4(1023.f,1023.f,1023.f,3.f));
    }
    uint4 result(0u,0u,0u,mode==1u||mode==2u?1u:0x3f800000u);
    for(uint i=0;i<count;i++){
        uint v=bytes==4u?read32(p,r,a):bytes==2u?read16(p,r,a):read8(p,r,a);
        uint shift=32u-bytes*8u;
        int signedValue=as_type<int>(v<<shift)>>shift;
        switch(mode){
            case 0u: result[i]=bytes==4u?v:as_type<uint>(float(as_type<half>(ushort(v))));break;
            case 1u: result[i]=v;break;
            case 2u: result[i]=as_type<uint>(signedValue);break;
            case 3u: result[i]=as_type<uint>(float(v)/float(~0u>>shift));break;
            case 4u: result[i]=as_type<uint>(max(-1.0f,float(signedValue)/float(0x7fffffffu>>shift)));break;
        }
        a+=bytes;
    }
    return result;
}
uint storeChannel(uint word,uint bytes,uint kind,bool d16){
    // D16 supplies an unpacked integer for integer views, FP16 otherwise.
    if(kind==1u)return d16?word&65535u:word;
    if(kind==2u)return d16?uint(int(as_type<short>(ushort(word)))):word;
    if(kind==0u&&bytes==(d16?2u:4u))return word;
    float x=d16?float(as_type<half>(ushort(word))):as_type<float>(word);
    if(kind==0u)return bytes==4u?as_type<uint>(x):uint(as_type<ushort>(half(x)));
    if(isnan(x))x=0.0f;
    if(kind==3u)return uint(rint(saturate(x)*(bytes==1u?255.0f:65535.0f)));
    return uint(int(rint(clamp(x,-1.0f,1.0f)*(bytes==1u?127.0f:32767.0f))));
}
uint pack1010102(uint4 value,bool integerMode,bool d16){
    uint packed=0u;
    for(uint i=0u;i<4u;++i){
        uint mask=i==3u?3u:1023u;
        uint field=value[i]&mask;
        if(!integerMode){
            float x=d16?float(as_type<half>(ushort(value[i]))):as_type<float>(value[i]);
            field=isnan(x)?0u:uint(rint(saturate(x)*float(mask)));
        }
        packed|=field<<(10u*i);
    }
    return packed;
}
uint4 formatHalfWords(uint4 value,uint mode){
    if(mode==1u||mode==2u||mode==6u)return value&65535u;
    return uint4(as_type<ushort4>(half4(as_type<float4>(value))));
}
void storeFormat(device uchar* b, uint4 range, ulong offset, uint4 value, bool d16){
    uint bytes=range.w&255u,channels=(range.w>>8)&255u,kind=range.w>>16;
    uint size=bytes*channels;
    if(!size||offset>range.y||size>range.y-offset)return;
    // GFX10 writes the whole element. The emitter supplies zero for omitted channels.
    device uchar* dst=b+range.x+offset;
    if(kind==5u||kind==6u){
        *reinterpret_cast<device packed_uchar4*>(dst)=as_type<packed_uchar4>(pack1010102(value,kind==6u,d16));
        return;
    }
    for(uint i=0;i<channels;i++){
        uint word=storeChannel(value[i],bytes,kind,d16);
        for(uint k=0;k<bytes;k++)dst[i*bytes+k]=uchar(word>>(8u*k));
    }
}
)";
constexpr auto bufferWrites = R"(
uint atomic32(device uchar* p, uint4 range, ulong offset, uint word, uint compare, uint op){
    if(offset+4>range.y||((range.x+offset)&3ul))return 0u;
    auto dst=reinterpret_cast<device atomic_uint*>(p+range.x+offset);
    switch(op){
        case 0u:return atomic_fetch_add_explicit(dst,word,memory_order_relaxed);
        case 1u:return atomic_fetch_and_explicit(dst,word,memory_order_relaxed);
        case 2u:return atomic_fetch_or_explicit(dst,word,memory_order_relaxed);
        case 3u:return atomic_fetch_xor_explicit(dst,word,memory_order_relaxed);
        case 4u:return as_type<uint>(atomic_fetch_min_explicit(
            reinterpret_cast<device atomic_int*>(dst),as_type<int>(word),memory_order_relaxed));
        case 5u:return as_type<uint>(atomic_fetch_max_explicit(
            reinterpret_cast<device atomic_int*>(dst),as_type<int>(word),memory_order_relaxed));
        case 6u:return atomic_fetch_min_explicit(dst,word,memory_order_relaxed);
        case 7u:return atomic_fetch_max_explicit(dst,word,memory_order_relaxed);
        case 8u:return atomic_exchange_explicit(dst,word,memory_order_relaxed);
    }
    uint old=compare;
    while(!atomic_compare_exchange_weak_explicit(dst,&old,word,memory_order_relaxed,memory_order_relaxed)&&old==compare){}
    return old;
}
void writeField(device atomic_uint* dst,uint field,uint value){
    atomic_fetch_and_explicit(dst,~field,memory_order_relaxed);
    atomic_fetch_or_explicit(dst,value,memory_order_relaxed);
}
void writeSubword(device uchar* p,uint4 range,ulong offset,uint word,uint bytes){
    if(offset+bytes>range.y)return;
    ulong at=range.x+offset;
    auto dst=reinterpret_cast<device atomic_uint*>(p+(at&~3ul));
    uint shift=uint(at&3ul)*8u;
    uint mask=bytes==1u?255u:65535u;
    writeField(dst,mask<<shift,(word&mask)<<shift);
    if(bytes==2u&&shift==24u)writeField(dst+1,255u,(word>>8u)&255u);
}
void write32(device uchar* p, uint4 range, ulong offset, uint word){
    if(offset+4>range.y)return;
    *reinterpret_cast<device packed_uchar4*>(p+range.x+offset)=as_type<packed_uchar4>(word);
}
)";
string widePredicate(Name n, const VectorAlu& f, const auto& read) {
    auto asPair = [&](Operand a) {
        return format("((ulong({})<<32u)|ulong({}))", highWord(a, read), read(a));
    };
    auto x = asPair(f.src[0]), y = asPair(f.src[1]);
    if (n.ends_with("_i64")) {
        x = "as_type<long>(" + x + ")";
        y = "as_type<long>(" + y + ")";
    }
    auto test = n.substr(n.starts_with("v_cmpx_") ? 7 : 6, 2);
    return comparison("v_cmp_" + string(test) + "_u32", x, y);
}
template <typename Source> string predicate(Name n, Source arg) {
    if (n.starts_with("v_cmpx_")) {
        n.remove_prefix(7);
    } else {
        n.remove_prefix(6);
    }
    if (n == "class_f32") {
        return format("((classBit({})&{})!=0u)", arg(0, false), arg(1, false));
    }
    auto x = arg(0, n.ends_with("_f32")), y = arg(1, n.ends_with("_f32"));
    if (n.ends_with("_u32") || n.ends_with("_i32")) {
        return comparison("v_cmp_" + string(n), x, y);
    }
    static const std::unordered_map<Name, Name> checks = {{"ge_f32", ">="}, {"le_f32", "<="},
                                                          {"lt_f32", "<"},  {"gt_f32", ">"},
                                                          {"eq_f32", "=="}, {"neq_f32", "!="}};
    if (n == "lg_f32") {
        return format("(({0}<{1})||({0}>{1}))", x, y);
    }
    if (n == "o_f32" || n == "u_f32") {
        return format("{}(isnan({})||isnan({}))", n == "o_f32" ? "!" : "", x, y);
    }
    if (n.starts_with("n") && checks.contains(n.substr(1))) {
        return format("!({}{}{})", x, checks.at(n.substr(1)), y);
    }
    auto it = checks.find(n);
    if (it == checks.end()) {
        throw Error(string(n));
    }
    return x + string(it->second) + y;
}
string halfOperand(const VectorAlu& f, unsigned k, const auto& read) {
    auto op = f.src[k];
    auto sel = k == 0 ? f.srcSelect0 : f.srcSelect1;
    if (f.mode == VectorAlu::sdwa && sel < 4) {
        throw Error("half comparison byte selector");
    }
    bool high = (f.select >> k & 1) || (f.mode == VectorAlu::sdwa && sel == 5);
    string x;
    if (op.kind == Operand::constant && op.value >= 240 && op.value <= 248) {
        static constexpr unsigned constants[] = {0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000,
                                                 0xc000, 0x4400, 0xc400, 0x3118};
        x = format("{}u", constants[op.value - 240]);
    } else {
        x = read(op);
    }
    return format("(({}>>{}u)&65535u)", x, high ? 16 : 0);
}
string narrowPredicate(Name n, const VectorAlu& f, const auto& read) {
    auto source = [&](unsigned k, bool fp) {
        auto x = halfOperand(f, k, read);
        if (!fp) {
            return n.ends_with("_i16") ? format("uint(int({}<<16u)>>16u)", x) : x;
        }
        x = format("float(as_type<half2>({}).x)", x);
        if (f.absolute >> k & 1) {
            x = "fabs(" + x + ")";
        }
        if (f.neg >> k & 1) {
            x = "(-" + x + ")";
        }
        return x;
    };
    return predicate(string(n.substr(0, n.size() - 2)) + "32", source);
}
bool narrowComparison(Name n) {
    return n.starts_with("v_cmp") && n.ends_with("16") && !n.contains("class");
}
string firstBit(Name n, const string& x) {
    if (n == "s_ff1_i32_b32" || n == "s_ff0_i32_b32" || n == "v_ffbl_b32") {
        return format("({0}!=0u?ctz({0}):~0u)", n == "s_ff0_i32_b32" ? "~(" + x + ")" : x);
    }
    if (n == "s_flbit_i32_b32" || n == "s_flbit_i32" || n == "v_ffbh_i32" || n == "v_ffbh_u32") {
        auto bits =
            n == "s_flbit_i32_b32" || n == "v_ffbh_u32" ? x : format("({0}^uint(int({0})>>31))", x);
        return format("({0}==0u?~0u:clz({0}))", bits);
    }
    return {};
}
// emit/lower.rs: bitset reads the old destination, and FFx returns
// 0xffffffff when no qualifying bit exists (Metal ctz(0) returns 32).
bool scalarPairOp(Name n) {
    constexpr Name ops[] = {
        "s_lshl_b64", "s_lshr_b64",    "s_ashr_i64",   "s_quadmask_b64", "s_bitreplicate_b64_b32",
        "s_brev_b64", "s_bitset0_b64", "s_bitset1_b64"};
    return std::ranges::contains(ops, n);
}
bool pairStatus(Name n) {
    return n.starts_with("s_lsh") || n == "s_ashr_i64" || n == "s_quadmask_b64";
}
string scalarPair(Name n, const ScalarAlu& f, const auto& read) {
    auto src = f.src[0];
    auto lo = read(src);
    if (n == "s_bitreplicate_b64_b32") {
        return format("(ulong(repeatBits({0}))|(ulong(repeatBits({0}>>16u))<<32u))", lo);
    }
    if (n.starts_with("s_bitset")) {
        auto bit = format("(1ul<<({}&63u))", lo);
        return format("(((ulong({})<<32u)|{}){}{})", highWord(f.dst, read), read(f.dst),
                      n == "s_bitset1_b64" ? "|" : "&~", bit);
    }
    auto hi = highWord(src, read);
    if (n == "s_brev_b64") {
        return format("((ulong(reverse_bits({}))<<32u)|reverse_bits({}))", lo, hi);
    }
    if (n == "s_quadmask_b64") {
        return format("ulong(quadBits({})|(quadBits({})<<8u))", lo, hi);
    }
    auto pair = format("((ulong({})<<32u)|ulong({}))", hi, lo);
    auto shift = read(f.src[1]);
    if (n == "s_ashr_i64") {
        return format("as_type<ulong>(as_type<long>({})>>({}&63u))", pair, shift);
    }
    return format("({}{}({}&63u))", pair, n == "s_lshl_b64" ? "<<" : ">>", shift);
}
string scalarLogic(Name n, const string& a, const string& b) {
    const auto key = n.substr(2, n.find('_', 2) - 2);
    if (key == "not") {
        return "(~" + a + ")";
    }
    if (key == "wqm") {
        return "quadExpand(" + a + ")";
    }
    static const std::unordered_map<Name, Name> op = {
        {"and", "&"},    {"or", "|"},    {"xor", "^"},  {"andn1", "&"}, {"orn1", "|"},
        {"andn2", "&~"}, {"orn2", "|~"}, {"nand", "&"}, {"nor", "|"},   {"xnor", "^"}};
    auto symbol = op.find(key);
    if (symbol == op.end()) {
        return {};
    }
    bool invert = key == "nand" || key == "nor" || key == "xnor";
    return format("{}({}{}{}{})", invert ? "~" : "", key.ends_with("n1") ? "~" : "", a,
                  symbol->second, b);
}
bool bitCondition(Name n) {
    return n.starts_with("s_bcnt") || n.starts_with("s_quadmask") || n == "s_absdiff_i32";
}
string scalarPairBits(Name n, const string& lo, const string& hi) {
    if (n == "s_ff1_i32_b64" || n == "s_ff0_i32_b64") {
        auto inv = n == "s_ff0_i32_b64" ? "~" : "";
        return format("({0}{1}!=0u?ctz({0}{1}):({0}{2}!=0u?32u+ctz({0}{2}):~0u))", inv, lo, hi);
    }
    if (n == "s_bcnt1_i32_b64" || n == "s_bcnt0_i32_b64") {
        auto ones = format("(popcount({})+popcount({}))", lo, hi);
        return n == "s_bcnt0_i32_b64" ? "64u-" + ones : ones;
    }
    if (n == "s_flbit_i32_b64" || n == "s_flbit_i32_i64") {
        return format("leadingPair({},{},{})", lo, hi, n.ends_with("_i64"));
    }
    return {};
}
string packedHalves(Name n, const string& x, const string& y) {
    if (n.starts_with("s_pack_") && n.ends_with("_b32_b16")) {
        auto low = n == "s_pack_hh_b32_b16" ? ">>16u" : "&65535u";
        auto high = n == "s_pack_ll_b32_b16" ? "<<16u" : "&0xffff0000u";
        return format("(({}{})|({}{}))", x, low, y, high);
    }
    return {};
}
string scalarNarrow(Name n, const string& x, const string& y) {
    if (n == "s_sext_i32_i8" || n == "s_sext_i32_i16") {
        unsigned shift = n.ends_with("i8") ? 24 : 16;
        return format("as_type<uint>(as_type<int>({0}<<{1}u)>>{1}u)", x, shift);
    }
    if (n == "s_quadmask_b32") {
        return "quadBits(" + x + ")";
    }
    if (n == "s_absdiff_i32" || n == "s_abs_i32") {
        auto d = n == "s_absdiff_i32" ? format("({}-{})", x, y) : x;
        return format("(as_type<int>({0})<0?0u-{0}:{0})", d);
    }
    if (n == "s_mul_hi_i32") {
        return format("as_type<uint>(mulhi(as_type<int>({}),as_type<int>({})))", x, y);
    }
    if (n == "s_brev_b32") {
        return format("reverse_bits({})", x);
    }
    return packedHalves(n, x, y);
}
string scalarBits(Name n, const string& x, const string& y, const auto& previous) {
    if (n == "s_bitset1_b32" || n == "s_bitset0_b32") {
        return format("({}{}(1u<<({}&31u)))", previous(), n == "s_bitset1_b32" ? "|" : "&~", x);
    }
    if (n == "s_bfm_b32") {
        return format("(((1u<<({}&31u))-1u)<<({}&31u))", x, y);
    }
    if (n == "s_bcnt1_i32_b32" || n == "s_bcnt0_i32_b32") {
        return format("popcount({}{})", n == "s_bcnt1_i32_b32" ? "" : "~", x);
    }
    if (auto expr = scalarNarrow(n, x, y); !expr.empty()) {
        return expr;
    }
    return firstBit(n, x);
}
static string aluExpression(Name op, const std::array<string, 3>& v) {
    const auto& [x, y, z] = v;
    if (op == "s_lshl_b32" || op == "s_lshr_b32") {
        return format("({}{}({}&31u))", x, op == "s_lshl_b32" ? "<<" : ">>", y);
    }
    if (auto expr = integerOperation(op, x, y, z); !expr.empty()) {
        return expr;
    }
    if (op.starts_with("v_cube")) {
        static const std::unordered_map<Name, char> components = {{"v_cubeid_f32", 'x'},
                                                                  {"v_cubesc_f32", 'y'},
                                                                  {"v_cubetc_f32", 'z'},
                                                                  {"v_cubema_f32", 'w'}};
        return format("cubeParts({},{},{}).{}", x, y, z, components.at(op));
    }
    static const std::unordered_map<Name, Name> unary = {{"v_sqrt_f32", "sqrt"},
                                                         {"v_log_f32", "log2"},
                                                         {"v_exp_f32", "exp2"},
                                                         {"v_rsq_f32", "rsqrt"}};
    if (auto it = unary.find(op); it != unary.end()) {
        return format("precise::{}({})", it->second, x);
    }
    if (op == "v_cos_f32" || op == "v_sin_f32") {
        return format("precise::{}(6.283185307179586f*{})", op == "v_cos_f32" ? "cos" : "sin", x);
    }
    if (op.starts_with("v_ffb")) {
        return firstBit(op, x);
    }
    if (op == "v_fmac_f32" || op == "v_fmamk_f32" || op == "v_fmaak_f32") {
        op = "v_fma_f32";
    }
    return arithmetic(op, v);
}
// M0 holds a hardware interpolation mask. Metal interpolates at the fragment
// itself. Elide an incoming mask only after proving every path ends in that
// operation: numeric consumers, including a live SCC, must still be rejected.
class InterpolationMask {
    struct Readers {
        std::vector<const Operation*> uses;
        std::vector<Binding> merges;
    };
    std::unordered_map<Value, Readers> readers;
    bool interpolation = false;
    std::vector<Binding> pending;
    std::unordered_set<Value> seen;
    bool consume(Binding v, const Operation& op) {
        if (v.reg == 124) {
            if (!op.machine.name().starts_with("v_interp_")) {
                return false;
            }
            interpolation = true;
            return true;
        }
        constexpr Name forward[] = {"s_mov_b32", "s_bfe_u32",  "s_and_b32",
                                    "s_or_b32",  "s_lshr_b32", "s_lshl_b32"};
        if (std::ranges::find(forward, op.machine.name()) == std::end(forward)) {
            return false;
        }
        for (auto dst : op.writes) {
            if (dst.reg == condition) {
                if (readers.contains(dst.value)) {
                    return false;
                }
                continue;
            }
            if (dst.reg >= 106 && dst.reg != 124) {
                return false;
            }
            pending.push_back(dst);
        }
        return true;
    }
    void index(const Body& body) {
        for (auto& op : body.operations) {
            for (auto src : op.reads) {
                readers[src.value].uses.push_back(&op);
            }
        }
        for (auto& phi : body.merges) {
            for (auto arg : phi.arguments) {
                readers[arg].merges.push_back(phi.result);
            }
        }
    }

  public:
    explicit InterpolationMask(const RegisterValues& values) {
        for (auto& b : values.bodies) {
            index(b);
        }
    }
    bool only(Binding input) {
        interpolation = false;
        pending = {input};
        seen.clear();
        while (!pending.empty()) {
            auto v = pending.back();
            pending.pop_back();
            if (!seen.insert(v.value).second || !readers.contains(v.value)) {
                continue;
            }
            auto& next = readers.at(v.value);
            for (auto* op : next.uses) {
                if (!consume(v, *op)) {
                    return false;
                }
            }
            for (auto dst : next.merges) {
                if (dst.reg >= 106) {
                    return false;
                }
                pending.push_back(dst);
            }
        }
        return interpolation;
    }
};
// emit/lower.rs: a gather selects one component of four texels. The
// offset operand (when present) precedes the coordinates, even with A16.
// GFX10 dimension codes. The guest address still has one spatial value for
// 1D (and one extra for a layer); Metal uses a height-one mipmapped view.
unsigned coordinateCount(unsigned dim) {
    constexpr std::array<unsigned, 6> counts{1, 2, 3, 3, 2, 3};
    if (dim >= counts.size()) {
        throw Error("image dimension");
    }
    return counts[dim];
}
bool singleAxis(unsigned dim) {
    return dim == 0 || dim == 4;
}
unsigned metalDimension(unsigned dim) {
    return MetalProgram::heightOneTextures && singleAxis(dim) ? dim + 1 : dim;
}
string singleAxisCoords(unsigned dim, bool sample, const auto& read) {
    auto x = read(0);
    if (MetalProgram::heightOneTextures) {
        x = sample ? format("float2({},0.5f)", x) : format("uint2({},0u)", x);
    }
    if (dim == 4) {
        x += sample ? format(",toUnsigned(rint({}))", read(1)) : "," + read(1);
    }
    return x;
}
Name sampleBase(Name n) {
    return n.ends_with("_o") ? n.substr(0, n.size() - 2) : n;
}
bool comparisonSample(Name name) {
    name = sampleBase(name);
    return name == "image_sample_c_lz" || name == "image_sample_c" || name == "image_gather4_c_lz";
}
bool comparisonSlot(const MetalProgram& p, unsigned slot) {
    return (p.comparisonSamplers & (1u << slot)) != 0;
}
bool gathers(Name name) {
    name = sampleBase(name);
    return name == "image_gather4_lz" || name == "image_gather4_c_lz";
}
string storeTexel(const ImageAccess& f, const auto& read) {
    // The enabled components are consecutive in the source, not a swizzle.
    std::array<string, 4> values{"0.f", "0.f", "0.f", "0.f"};
    unsigned next = 0;
    for (unsigned i = 0; i < values.size(); ++i) {
        if (!(f.dmask & (1u << i))) {
            continue;
        }
        auto word = read(f.d16 ? next / 2 : next);
        values[i] = f.d16 ? format("float(as_type<half2>({})[{}])", word, next % 2) : real(word);
        ++next;
    }
    return format("float4({},{},{},{})", values[0], values[1], values[2], values[3]);
}
void imageMask(Name name, ImageAccess& f) {
    if (!f.dmask) {
        if (name.starts_with("image_store")) {
            throw Error("an image store of no channel");
        }
        f.dmask = 1;
    }
}
void imageResults(const ImageAccess& f, bool gather, const string& pixel, const auto& write) {
    std::array<unsigned, 4> channels{};
    unsigned count = 0;
    for (unsigned i = 0; i < 4; i++) {
        if (gather || (f.dmask & (1u << i))) {
            channels[count++] = i;
        }
    }
    for (unsigned k = 0; k < count; k += f.d16 ? 2 : 1) {
        auto x = format("{}[{}]", pixel, channels[k]);
        if (!f.d16) {
            write(k, bits(x));
            continue;
        }
        auto y = k + 1 < count ? format("{}[{}]", pixel, channels[k + 1]) : "0.0f";
        write(k / 2, format("as_type<uint>(half2({},{}))", x, y));
    }
}
// The address of image_get_resinfo is the level, not the X coordinate.
// A missing axis returns one. Never pass an invalid mip to a Metal getter.
std::array<string, 4> imageShape(const string& tex, unsigned kind, const string& mip) {
    auto levels = tex + ".get_num_mip_levels()";
    auto size = [&](Name axis) {
        return format("({0}<{1}?{2}.get_{3}({0}):0u)", mip, levels, tex, axis);
    };
    std::array<string, 4> shape{size("width"), kind ? size("height") : "1u", "1u", levels};
    if (kind == 4) {
        shape[1] = tex + ".get_array_size()";
    } else if (kind == 2) {
        shape[2] = size("depth");
    } else if (kind == 5 || kind == ImageBinding::cubeArray) {
        shape[2] = tex + ".get_array_size()";
    }
    return shape;
}
unsigned staticSampler(MetalProgram& result, const std::unordered_map<Value, uint32_t>& literals,
                       const Operation& op, Operand src) {
    std::array<uint32_t, 4> words{};
    for (unsigned k = 0; k < 4; k++) {
        auto id = lookup(op.reads, reg(src) + k);
        auto it = literals.find(id);
        if (it == literals.end()) {
            throw Error("dynamic sampler");
        }
        words[k] = it->second;
    }
    bool compare = comparisonSample(op.machine.name());
    for (size_t i = 0; i < result.samplers.size(); ++i) {
        if (result.samplers[i] == words && comparisonSlot(result, i) == compare) {
            return i;
        }
    }
    if (result.samplers.size() + result.samplerIndices.size() >= 16) {
        throw Error("Metal sampler limit");
    }
    if (compare) {
        result.comparisonSamplers |= 1u << result.samplers.size();
    }
    result.samplers.push_back(words);
    return result.samplers.size() - 1;
}
// Dynamic samplers carry their bias in the Metal descriptor.
float samplerBias(const MetalProgram& result, unsigned slot) {
    return slot < result.samplers.size() ? StaticSampler::fromWords(result.samplers[slot]).bias
                                         : 0.f;
}
string samplerArguments(const MetalProgram& result, bool annotated = true, bool namesOnly = false) {
    string signature;
    auto append = [&](size_t i) {
        signature += format(",{}smp{}", namesOnly ? "" : "sampler ", i);
        if (annotated) {
            signature += format(" [[sampler({})]]", i);
        }
    };
    for (size_t i = 0; i < result.samplerIndices.size(); i++) {
        append(15 - i);
    }
    for (size_t i = 0; i < result.samplers.size(); i++) {
        append(i);
    }
    return signature;
}
// emit/lower/cube_address.rs. Only the exact face + 8*layer form
// distinguishes an array of cubes from ordinary 2D slices.
struct CubeAddress {
    enum Part { unknown, face, eight, scaled, packed };
    std::unordered_map<Value, const Operation*> definitions;
    Part trace(const Operation& op, Operand o, unsigned depth) const {
        if (o.kind == Operand::literal && o.value == 0x41000000u) {
            return eight;
        }
        if (o.words != 1 || (o.kind != Operand::scalar && o.kind != Operand::vector)) {
            return unknown;
        }
        auto it = std::ranges::find(op.reads, reg(o), &Binding::reg);
        if (it == op.reads.end() || !depth) {
            return unknown;
        }
        auto def = definitions.find(it->value);
        if (def == definitions.end()) {
            return unknown;
        }
        return part(*def->second, depth - 1);
    }
    Part part(const Operation& op, unsigned depth) const {
        auto name = op.machine.name();
        if (name == "s_mov_b32") {
            return trace(op, std::get<ScalarAlu>(op.fields).src[0], depth);
        }
        auto* v = std::get_if<VectorAlu>(&op.fields);
        if (!v || v->mode != VectorAlu::plain || v->clamp || v->modifier) {
            return unknown;
        }
        if (name == "v_cubeid_f32") {
            return face;
        }
        if (v->neg || v->absolute) {
            return unknown;
        }
        return combine(op, *v, depth);
    }
    Part combine(const Operation& op, const VectorAlu& v, unsigned depth) const {
        auto name = op.machine.name();
        auto a = trace(op, v.src[0], depth);
        if (name == "v_mov_b32") {
            return a;
        }
        auto b = trace(op, v.src[1], depth);
        auto pair = [](Part x, Part y) {
            return (x == scaled && y == face) || (y == scaled && x == face) ? packed : unknown;
        };
        if (name == "v_add_f32") {
            return pair(a, b);
        }
        auto product = a == eight || b == eight ? scaled : unknown;
        if (name == "v_mul_f32" || name == "v_mul_legacy_f32") {
            return product;
        }
        if (name == "v_mac_f32" || name == "v_fmac_f32") {
            return pair(product, trace(op, v.dst, depth));
        }
        constexpr Name mad[] = {"v_fma_f32",   "v_mad_f32",   "v_fmamk_f32",
                                "v_fmaak_f32", "v_madmk_f32", "v_madak_f32"};
        if (std::ranges::contains(mad, name)) {
            return pair(product, trace(op, v.src[2], depth));
        }
        return unknown;
    }
    bool matches(const RegisterValues& values, const Operation& op, Operand src) {
        if (definitions.empty()) {
            for (auto& b : values.bodies) {
                for (auto& o : b.operations) {
                    for (auto& w : o.writes) {
                        definitions[w.value] = &o;
                    }
                }
            }
        }
        return trace(op, src, 8) == packed;
    }
};
string textureKind(unsigned dimension) {
    switch (dimension) {
    case ImageBinding::cube:
        return "cube";
    case ImageBinding::cubeArray:
        return "cube_array";
    case 4:
        return "1d_array";
    case 5:
        return "2d_array";
    default:
        return format("{}d", dimension + 1);
    }
}
string cubeCoords(unsigned dimension, const auto& read) {
    auto face = "toUnsigned(" + read(2) + ")";
    bool array = dimension == ImageBinding::cubeArray;
    auto xyz = format("cubeDirection({},{},{})", read(0), read(1), array ? face + "&7u" : face);
    if (array) {
        xyz += "," + face + ">>3u";
    }
    return xyz;
}
string textureDeclaration(const ImageBinding& binding) {
    return (binding.comparison ? "depth" : "texture") +
           textureKind(metalDimension(binding.dimension));
}
// Metal's 64-bit texture max cannot return the old value. Use the same
// locked read/modify/write as on Apple7 for every wide access in a program
// that needs the result, so competing accesses agree on the protocol.
bool wideImage(Name op, const ImageAccess& f) {
    auto count = std::popcount(f.dmask);
    return count == (op == "image_atomic_cmpswap" ? 4 : 2);
}
// Host fallback for Apple7 and the atomic-lock override. Only one lane in a
// SIMD group may spin at a time: otherwise it can wait on a sibling whose
// unlock is on the other side of a divergent branch.
string wideImageMaximum(MetalProgram& result, unsigned tex, const string& coords, const string& low,
                        const string& high, Name lane, unsigned dim, Name prior = {}) {
    auto value = format("(ulong({})|(ulong({})<<32u))", low, high);
    if (!result.atomicLocks && !useAtomicLocks() && prior.empty()) {
        return format("tex{}.atomic_max({},ulong4({},0ul,0ul,0ul));", tex, coords, value);
    }
    if (dim != 1 && dim != 2 && dim != 5) {
        throw Error("atomic lock dimension");
    }
    result.atomicLocks = true;
    auto position = format("uint{}({})", dim == 1 ? 2 : 3, coords);
    auto at = dim == 5 ? "lockedPos.xy,lockedPos.z" : "lockedPos";
    auto depth = dim == 1 ? "" : "h^=lockedPos.z*0xc2b2ae3du;h^=h>>15u;";
    return format(R"({{auto lockedPos={0};uint h=lockedPos.x*0x9e3779b1u;h^=h>>15u;
h^=lockedPos.y*0x85ebca77u;h^=h>>15u;{1}
device atomic_uint* word=atomicLocks+(h&65535u);
for(uint turn=0u;turn<32u;++turn){{
    if(turn=={2}){{
        while(atomic_exchange_explicit(word,1u,memory_order_relaxed)!=0u){{}}
        atomic_thread_fence(mem_flags::mem_device|mem_flags::mem_texture,memory_order_seq_cst,thread_scope_device);
        uint2 pair=tex{3}.read({4}).xy;
        ulong old=ulong(pair.x)|(ulong(pair.y)<<32u),candidate={5};{6}
        if(candidate>old)tex{3}.write(uint4(uint(candidate),uint(candidate>>32u),0u,0u),{4});
        atomic_thread_fence(mem_flags::mem_device|mem_flags::mem_texture,memory_order_seq_cst,thread_scope_device);
        atomic_store_explicit(word,0u,memory_order_relaxed);
    }}
}}
}})",
                  position, depth, lane, tex, at, value,
                  prior.empty() ? string{} : format("{}=pair;", prior));
}
Name heapAccess(const ImageBinding& image, bool locked) {
    if (image.atomic) {
        return image.wideAtomic && !locked ? "ulong,access::read_write" : "uint,access::read_write";
    }
    if (image.writable) {
        return "float,access::write";
    }
    return image.sampled ? "float,access::sample" : "float,access::read";
}
string heapTexture(const ImageBinding& image, const string& slot, bool locked = false) {
    // The heap array is made of GPUResourceIDs, independent of the view type.
    string heap = "textureHeap";
    if (image.dimension != 1 || image.comparison || !image.sampled) {
        heap = format("reinterpret_cast<device const TypedTextureHeap<{}<{}>>*>(textureHeap)",
                      textureDeclaration(image), heapAccess(image, locked));
    }
    return format("{}->entries[min({},textureHeap->header.x)].value", heap, slot);
}
Name imageAtomicFunction(Name n) {
    static const std::unordered_map<Name, Name> names = {
        {"image_atomic_or", "or"},   {"image_atomic_and", "and"},  {"image_atomic_xor", "xor"},
        {"image_atomic_add", "add"}, {"image_atomic_umin", "min"}, {"image_atomic_umax", "max"}};
    auto it = names.find(n);
    if (it == names.end()) {
        throw Error(string(n));
    }
    return it->second;
}
// Bias precedes coordinates. Gradients are full-precision X then Y
// regardless of the coordinate packing. Array layers are not differentiated.
unsigned firstCoord(Name name, const ImageAccess& f) {
    unsigned offset = name.ends_with("_o");
    name = sampleBase(name);
    if (name == "image_sample_d" || name == "image_sample_d_cl") {
        return offset + (singleAxis(f.dim) ? 2 : (f.dim == 2 ? 6 : 4));
    }
    return offset + unsigned(name == "image_sample_b" || comparisonSample(name));
}
struct SampleAddress {
    const ImageAccess& f;
    unsigned start;
    Operand word(unsigned i) const {
        auto src = f.addr[0];
        if (src.words == 1) {
            return f.addr.at(i);
        }
        if (i >= src.words) {
            throw Error("incomplete sample address");
        }
        src.value += i;
        src.words = 1;
        return src;
    }
    string coord(unsigned k, const auto& read) const {
        auto v = read(word(start + (f.a16 ? k / 2 : k)));
        return f.a16 ? format("float(as_type<half2>({})[{}])", v, k % 2) : real(v);
    }
    string bias(const auto& read) const {
        auto v = read(word(start - 1));
        return f.a16 ? format("float(as_type<half2>({}).x)", v) : real(v);
    }
    string gradient(Name name, unsigned kind, const string& tex, const auto& read) const {
        auto clamp =
            sampleBase(name).ends_with("_cl") ? coord(coordinateCount(f.dim), read) : string{};
        auto d = [&](unsigned i) { return real(read(word(i + name.ends_with("_o")))); };
        auto xy = [&](unsigned i) { return format("float2({},{})", d(i), d(i + 1)); };
        if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
            // Cube gradients are face-local. Convert their footprint to
            // explicit LOD, as emit/lower.rs does for sampleGrad on a cube.
            auto lod = format("0.5f*log2(max(length_squared({0}),length_squared({1}))*float({2}."
                              "get_width())*float({2}.get_width()))",
                              xy(0), xy(2), tex);
            return clamp.empty() ? format(",level({})", lod)
                                 : format(",level(max({},{}))", lod, clamp);
        }
        string result;
        if (singleAxis(kind)) {
            result = format(",gradient2d(float2({},0.f),float2({},0.f))", d(0), d(1));
        } else if (kind == 2) {
            result = format(",gradient3d(float3({},{},{}),float3({},{},{}))", d(0), d(1), d(2),
                            d(3), d(4), d(5));
        } else {
            result = format(",gradient2d({},{})", xy(0), xy(2));
        }
        return clamp.empty() ? result : result + format(",min_lod_clamp({})", clamp);
    }
    string normalized(unsigned i, const string& tex, const auto& read) const {
        constexpr Name axes[] = {"width", "height", "depth"};
        auto value = coord(i, read);
        return f.unorm ? format("({}/float({}.get_{}()))", value, tex, axes[i]) : value;
    }
    string spatial(unsigned kind, const string& tex, bool query, const auto& read) const {
        auto coordinate = [&](unsigned i) { return coord(i, read); };
        if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
            if (f.unorm || query) {
                throw Error("a cube sample with texel coordinates or a level query");
            }
            return cubeCoords(kind, coordinate);
        }
        auto axis = [&](unsigned i) { return normalized(i, tex, read); };
        if (singleAxis(kind)) {
            return singleAxisCoords(query ? 0 : kind, true,
                                    [&](unsigned i) { return i ? coordinate(i) : axis(i); });
        }
        if (kind == 2) {
            return format("float3({},{},{})", axis(0), axis(1), axis(2));
        }
        auto uv = format("float2({},{})", axis(0), axis(1));
        if (kind == 5 && !query) {
            uv += format(",toUnsigned(rint({}))", coordinate(2));
        }
        return uv;
    }
};
// Gathers accept computed signed six-bit offsets. Metal requires literal
// offsets, so displace only the spatial coordinates, never the array slice.
string gatherCoords(const SampleAddress& address, const string& tex, unsigned kind, bool offset,
                    const auto& read) {
    if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
        return address.spatial(kind, tex, false, read);
    }
    if (kind != 1 && kind != 5) {
        throw Error("gather mode");
    }
    auto uv = address.spatial(kind, tex, true, read);
    if (offset) {
        uv += format("+float2(int(({0})<<26u)>>26,int(({0})<<18u)>>26)/"
                     "float2({1}.get_width(),{1}.get_height())",
                     read(address.word(0)), tex);
    }
    if (kind == 5) {
        uv += format(",toUnsigned(rint({}))", address.coord(2, read));
    }
    return uv;
}
string gatherTexels(const ImageAccess& f, const string& tex, const string& sampler, unsigned kind,
                    bool offset, const auto& read) {
    if (!std::has_single_bit(f.dmask)) {
        throw Error("a gather of several channels");
    }
    auto uv = gatherCoords({f, unsigned(offset)}, tex, kind, offset, read);
    auto args = kind == 1 || kind == 5 ? ",int2(0)" : "";
    return format("{}.gather({},{}{},component::{})", tex, sampler, uv, args,
                  "xyzw"[std::countr_zero(f.dmask)]);
}
// A condition describes one lane, not whether the entire wave took a branch.
// Terminals 0/1 and ordered, interned nodes let a path share the predicates of
// its predecessors. The split budget is conservative: exhaustion never proves
// that an incoming descriptor or an unwritten lane is impossible.
struct LaneConditions {
    using Test = unsigned;
    using Known = std::vector<std::pair<Test, bool>>;
    using Node = std::array<unsigned, 3>;
    std::vector<Node> nodes{{~0u, 0, 0}, {~0u, 1, 1}};
    std::map<Node, Test> ids, choices;
    unsigned next = 0;
    Test node(unsigned atom, Test lo, Test hi) {
        if (lo == hi) {
            return lo;
        }
        auto [it, inserted] = ids.try_emplace({atom, lo, hi}, nodes.size());
        if (inserted) {
            if (nodes.size() >= 1u << 21) {
                throw Error("too many lane conditions");
            }
            nodes.push_back(it->first);
        }
        return it->second;
    }
    Test fresh() {
        return node(next++, 0, 1);
    }
    Test split(Test x, unsigned atom, bool high) const {
        auto& n = nodes[x];
        return n[0] == atom ? n[1 + high] : x;
    }
    Test choose(Test x, Test yes, Test no) {
        if (x < 2 || yes == no) {
            return x ? yes : no;
        }
        if (yes == 1 && !no) {
            return x;
        }
        Node key{x, yes, no};
        if (auto it = choices.find(key); it != choices.end()) {
            return it->second;
        }
        auto top = std::min({nodes[x][0], nodes[yes][0], nodes[no][0]});
        auto side = [&](bool high) {
            return choose(split(x, top, high), split(yes, top, high), split(no, top, high));
        };
        auto value = node(top, side(false), side(true));
        choices.emplace(key, value);
        return value;
    }
    Test both(Test x, Test y) {
        return choose(x, y, 0);
    }
    Test either(Test x, Test y) {
        return choose(x, 1, y);
    }
    Test invert(Test x) {
        return choose(x, 0, 1);
    }
    Test different(Test x, Test y) {
        return choose(x, invert(y), y);
    }
    Test logic(Name n, Test x, Test y) {
        if (n.starts_with("s_mov_")) {
            return x;
        }
        if (n.starts_with("s_not_")) {
            return invert(x);
        }
        if (n.starts_with("s_and_")) {
            return both(x, y);
        }
        if (n.starts_with("s_andn2_")) {
            return both(x, invert(y));
        }
        if (n.starts_with("s_or_")) {
            return either(x, y);
        }
        if (n.starts_with("s_orn2_")) {
            return either(x, invert(y));
        }
        if (n.starts_with("s_nor_")) {
            return invert(either(x, y));
        }
        if (n.starts_with("s_nand_")) {
            return invert(both(x, y));
        }
        if (n.starts_with("s_xor_")) {
            return different(x, y);
        }
        if (n.starts_with("s_xnor_")) {
            return invert(different(x, y));
        }
        return fresh();
    }
    bool fewAtoms(Test b) const {
        std::vector<unsigned> atoms, todo{b};
        unsigned visited = 0;
        while (!todo.empty()) {
            auto f = todo.back();
            todo.pop_back();
            if (f < 2) {
                continue;
            }
            auto [atom, lo, hi] = nodes[f];
            if (!std::ranges::contains(atoms, atom)) {
                atoms.push_back(atom);
            }
            if (++visited > 32 || atoms.size() > 4) {
                return false;
            }
            todo.push_back(lo);
            todo.push_back(hi);
        }
        return true;
    }
    static bool consistent(Known& all) {
        if (std::ranges::any_of(all, [](auto x) { return x.first == unsigned(!x.second); })) {
            return false;
        }
        std::erase_if(all, [](auto x) { return x.first < 2; });
        std::ranges::sort(all);
        all.erase(std::unique(all.begin(), all.end()), all.end());
        return std::ranges::adjacent_find(all, [](auto a, auto b) { return a.first == b.first; }) ==
               all.end();
    }
    bool search(Known all, unsigned& budget, std::set<Known>& impossible) const {
        if (!consistent(all)) {
            return false;
        }
        if (all.size() <= 1 || !budget) {
            return true;
        }
        if (impossible.contains(all)) {
            return false;
        }
        --budget;
        unsigned top = ~0u;
        for (auto item : all) {
            top = std::min(top, nodes[item.first][0]);
        }
        for (bool high : {false, true}) {
            auto part = all;
            for (auto& item : part) {
                item.first = split(item.first, top, high);
            }
            if (search(std::move(part), budget, impossible)) {
                return true;
            }
        }
        impossible.insert(std::move(all));
        return false;
    }
    bool possible(Known conditions) const {
        unsigned budget = 1u << 16;
        std::set<Known> impossible;
        return search(std::move(conditions), budget, impossible);
    }
    bool meet(const Known& conditions) const {
        Known small;
        for (auto item : conditions) {
            if (fewAtoms(item.first)) {
                small.push_back(item);
            }
        }
        return (small.size() == conditions.size() || possible(std::move(small))) &&
               possible(conditions);
    }
};
struct DescriptorIndices {
    // lower.rs::add_f64_bits and f64_bits_to_f32_bits. The Metal target has
    // no FP64. Align with guard, round and sticky bits and round only once,
    // including the transition between normal and subnormal results.
    static constexpr auto doubleBits = R"(
ulong add64bits(ulong a,ulong b){
    const ulong magnitude=0x7ffffffffffffffful,inf=0x7ff0000000000000ul;
    const ulong quiet=1ul<<51u,hidden=1ul<<52u;
    ulong ma=a&magnitude,mb=b&magnitude;
    if(ma>inf)return a|quiet;
    if(mb>inf)return b|quiet;
    ulong x=ma<mb?b:a,ax=max(ma,mb),ay=min(ma,mb);
    bool sub=((a^b)>>63u)!=0ul;
    if(ax==inf)return sub&&ay==inf?inf|quiet:x;
    uint ex=uint(ax>>52u),ey=uint(ay>>52u);
    ulong sx=((ax&(hidden-1ul))|(ex?hidden:0ul))<<3u;
    ulong sy=((ay&(hidden-1ul))|(ey?hidden:0ul))<<3u;
    ex=max(ex,1u);
    uint distance=min(ex-max(ey,1u),63u);
    sy=(sy>>distance)|ulong((sy&((1ul<<distance)-1ul))!=0ul);
    ulong sig=sub?sx-sy:sx+sy;
    if(sig==0ul)return sub?0ul:(x&~magnitude);
    if((sig&(1ul<<56u))!=0ul){sig=(sig>>1u)|(sig&1ul);++ex;}
    uint lead=uint(sig>>32u)?clz(uint(sig>>32u)):32u+clz(uint(sig));
    uint shift=min(lead-8u,ex-1u);
    sig<<=shift;
    ex-=shift;
    sig=(sig+3ul+((sig>>3u)&1ul))>>3u;
    if((sig&(1ul<<53u))!=0ul){sig>>=1u;++ex;}
    ulong result=sig<hidden?sig:(ulong(ex)<<52u)|(sig&(hidden-1ul));
    return (x&~magnitude)|(ex>=2047u?inf:result);
}
uint bits64to32(ulong value){
    uint signBit=uint(value>>32u)&0x80000000u;
    ulong a=value&0x7ffffffffffffffful;
    if(a>0x7ff0000000000000ul)return signBit|0x7fc00000u|(uint(a>>29u)&0x3fffffu);
    uint e=uint(a>>52u);
    if(e>=897u){
        ulong r=a-(896ul<<52u);
        r=(r+0xffffffful+((r>>29u)&1ul))>>29u;
        return signBit|uint(min(r,0x7f800000ul));
    }
    ulong mant=(a&((1ul<<52u)-1ul))|(1ul<<52u);
    uint shift=min(926u-e,63u);
    ulong q=mant>>shift,mid=1ul<<(shift-1u);
    bool up=(mant&mid)!=0ul&&((mant&(mid-1ul))!=0ul||(q&1ul)!=0ul);
    return signBit|uint(q+ulong(up));
}
)";
    bool usesDouble = false;
    enum : unsigned { unknownRound = 4, unreached = 5 };
    std::unordered_map<const Operation*, unsigned> doubleModes;
    static unsigned afterRound(const Operation& op, unsigned mode) {
        auto n = op.machine.name();
        if (n == "s_round_mode") {
            return (std::get<ScalarAlu>(op.fields).immediate >> 2) & 3;
        }
        if (n != "s_setreg_b32" && n != "s_setreg_imm32_b32") {
            return mode;
        }
        auto& control = std::get<ScalarAlu>(op.fields);
        HardwareField field(control);
        if (field.id != 1 || !(field.bits << field.offset & 12u)) {
            return mode;
        }
        if ((field.bits << field.offset & 12u) != 12u || control.src[0].kind != Operand::literal) {
            return unknownRound;
        }
        return (control.src[0].value >> (2u - field.offset)) & 3u;
    }
    unsigned blockRounding(const Body& body, unsigned mode) {
        for (auto& op : body.operations) {
            if (op.machine.name() == "v_add_f64") {
                doubleModes[&op] = mode;
            }
            mode = afterRound(op, mode);
        }
        return mode;
    }
    // lower.rs::round16. A join of unlike modes stays unknown until a
    // dominating explicit MODE write; this also handles loop back edges.
    void roundModes(const RegisterValues& graph) {
        std::vector<unsigned> entries(graph.bodies.size(), unreached);
        std::vector<size_t> pending{0};
        entries[0] = 0;
        while (!pending.empty()) {
            auto index = pending.back();
            pending.pop_back();
            auto mode = blockRounding(graph.bodies[index], entries[index]);
            for (auto to : graph.flow.blocks[index].successors()) {
                auto& prior = entries[to];
                if (prior != mode && prior != unknownRound) {
                    prior = prior == unreached ? mode : unknownRound;
                    pending.push_back(to);
                }
            }
        }
    }
    static string doubleWord(Operand src, const auto& read) {
        if (src.kind == Operand::literal) {
            return format("{}ul", uint64_t(src.value) << 32u);
        }
        if (src.kind == Operand::constant && src.value >= 240) {
            if (src.value == 248) {
                return "0x3fc45f306dc9c882ul";
            }
            if (src.value > 248) {
                throw Error("a special 64-bit float constant");
            }
            auto value = double(std::bit_cast<float>(literal(src.value)));
            return format("{}ul", std::bit_cast<uint64_t>(value));
        }
        return format("((ulong({})<<32u)|ulong({}))", highWord(src, read), read(src));
    }
    static string doubleArg(const VectorAlu& f, unsigned n, const auto& read) {
        auto value = doubleWord(f.src[n], read);
        if ((f.absolute >> n) & 1u) {
            value = "(" + value + "&0x7ffffffffffffffful)";
        }
        if ((f.neg >> n) & 1u) {
            value = "(" + value + "^0x8000000000000000ul)";
        }
        return value;
    }
    string doubleResult(const RegisterValues& graph, const Operation& op, const VectorAlu& f,
                        const auto& read) {
        usesDouble = true;
        if (f.mode != VectorAlu::plain || f.select) {
            throw Error("64-bit float lane modifiers");
        }
        auto x = doubleArg(f, 0, read);
        if (op.machine.name() == "v_cvt_f32_f64") {
            auto word = "bits64to32(" + x + ")";
            if (!f.clamp && !f.modifier) {
                return word;
            }
            auto value = outputScale(real(word), f.modifier);
            return bits(f.clamp ? "saturate(" + value + ")" : value);
        }
        if (doubleModes.empty()) {
            roundModes(graph);
        }
        if (doubleModes.at(&op) != 0) {
            throw Error("a double sum rounded other than to nearest even");
        }
        if (f.clamp || f.modifier) {
            throw Error("64-bit float output modifiers");
        }
        return format("add64bits({},{})", x, doubleArg(f, 1, read));
    }
    static string setRounding(const ScalarAlu& f) {
        return format("hw[1]=(hw[1]&~15u)|{}u;\n", f.immediate & 15u);
    }

    // Match memory_entry and memory_tail: a wide operation can visit unrelated
    // pool pages. Resolve each dword independently; a missing dword is null.
    static constexpr auto guestMemory = R"(
struct GuestSpan { ulong start, end; device uchar* bytes; };
static_assert(sizeof(GuestSpan)==24,"guest span layout");
device packed_uchar4* guestAddress(device const GuestSpan* spans,ulong address){
    address&=0xfffffffffffful;
    if(address>0xfffffffffcul)return nullptr;
    ulong lo=1ul,hi=spans[0].start+1ul;
    while(lo<hi){
        ulong mid=lo+(hi-lo)/2ul;
        if(address<spans[mid].start)hi=mid;
        else if(address>=spans[mid].end)lo=mid+1ul;
        else {
            if(spans[mid].end-address<4ul||spans[mid].bytes==nullptr)return nullptr;
            return reinterpret_cast<device packed_uchar4*>(spans[mid].bytes+(address-spans[mid].start));
        }
    }
    return nullptr;
}
uint guestRead(device const GuestSpan* spans,ulong address){
    device packed_uchar4* p=guestAddress(spans,address);
    if(p==nullptr)return 0u;
    return as_type<uint>(*p);
}
// A shader-built buffer addresses guest pages, never a Metal resource ID.
ulong viewAddress(uint4 desc,ulong offset,uint laneIndex,bool maySwizzle){
    uint stride=(desc.y>>16u)&16383u;
    ulong linear=ulong(laneIndex)*stride+offset;
    ulong size=ulong(desc.z)*max(1u,stride);
    if(linear+4ul>size)return ~0ul;
    if(maySwizzle&&(desc.y&0x80000000u)){
        uint group=8u<<((desc.w>>21u)&3u),element=2u<<((desc.w>>19u)&3u);
        linear=ulong(laneIndex&~(group-1u))*stride+(offset/element)*element*group+
               (laneIndex&(group-1u))*element+offset%element;
    }
    return (ulong(desc.x)|(ulong(desc.y&65535u)<<32u))+linear;
}
uint guestAtomicAdd(device const GuestSpan* spans,ulong address,uint word){
    device packed_uchar4* p=guestAddress(spans,address);
    if(p==nullptr||(address&3ul))return 0u;
    return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(p),word,memory_order_relaxed);
}
// lower.rs global atomics: positive IEEE words compare as signed integers;
// negative words compare in reversed unsigned order. The other update is neutral.
void guestAtomicBound(device const GuestSpan* spans,ulong address,uint word,bool upper){
    device packed_uchar4* p=guestAddress(spans,address);
    if(p==nullptr||(address&3ul))return;
    device atomic_int* s=reinterpret_cast<device atomic_int*>(p);
    device atomic_uint* u=reinterpret_cast<device atomic_uint*>(p);
    int x=as_type<int>(word);
    if(upper){
        atomic_fetch_max_explicit(s,x<0?as_type<int>(0x80000000u):x,memory_order_relaxed);
        atomic_fetch_min_explicit(u,x<0?word:0xffffffffu,memory_order_relaxed);
    }else{
        atomic_fetch_min_explicit(s,x<0?0x7fffffff:x,memory_order_relaxed);
        atomic_fetch_max_explicit(u,x<0?word:0u,memory_order_relaxed);
    }
}
void guestWrite(device const GuestSpan* spans,ulong address,uint word){
    device packed_uchar4* p=guestAddress(spans,address);
    if(p!=nullptr)*p=as_type<packed_uchar4>(word);
}
)";

    static void rememberPair(MetalProgram& result, Register n) {
        if (n >= 127) {
            return;
        }
        auto& slots = result.memoryInputs;
        auto pos = std::ranges::lower_bound(slots, n);
        if (pos == slots.end() || *pos != n) {
            slots.insert(pos, uint8_t(n));
        }
    }

    static string pack16(Name n, const auto& arg) {
        auto word = [&](unsigned k) -> string {
            auto x = arg(k, n.ends_with("_f32"));
            if (n == "v_cvt_pk_u16_u32") {
                return format("min({},65535u)", x);
            }
            if (n == "v_cvt_pk_i16_i32") {
                return format("(uint(clamp(as_type<int>({}),-32768,32767))&65535u)", x);
            }
            // Clamp before multiplying, then round the f32 product to nearest even.
            if (n == "v_cvt_pknorm_i16_f32") {
                return format(
                    "(uint(int(rint(clamp(isnan({0})?0.0f:{0},-1.0f,1.0f)*32767.0f)))&65535u)", x);
            }
            return format("uint(rint(saturate(isnan({0})?0.0f:{0})*65535.0f))", x);
        };
        return format("({}|({}<<16u))", word(0), word(1));
    }
    static string dotBytes(Name n, const VectorAlu& f, const auto& arg, const auto& old) {
        if (n == "v_dot4c_i32_i8") {
            return format("dotBytes({},{},{})", arg(0, false), arg(1, false), old());
        }
        if (f.clamp || f.negHigh) {
            throw Error("a saturating or negated dot product");
        }
        auto lane = [&](unsigned k) {
            auto x = arg(k, false);
            auto lo = f.select >> k & 1u, hi = f.selectHigh >> k & 1u;
            if (!lo && hi) {
                return x;
            }
            return format("((({0}>>{1}u)&65535u)|(({0}>>{2}u)<<16u))", x, 16 * lo, 16 * hi);
        };
        return format("dotBytes({},{},{})", lane(0), lane(1), arg(2, false));
    }
    static string productFactor(string x, bool highHalf, unsigned bits, bool sign) {
        if (highHalf) {
            x = format("({}>>16u)", x);
        }
        if (sign) {
            return format("(as_type<int>({0}<<{1}u)>>{1}u)", x, 32 - bits);
        }
        return format("({}&{}u)", x, (1u << bits) - 1);
    }
    static string productLane(Name n, const VectorAlu& f, const auto& arg) {
        bool small = n.ends_with("16"), sign = n.ends_with("i16") || n.ends_with("i24");
        if (small && ((f.select & 12) || ((f.absolute | f.neg) & 3))) {
            throw Error("op_sel or modifiers on a 32-bit operand");
        }
        unsigned bits = small ? 16 : 24;
        auto a = productFactor(arg(0, false), small && (f.select & 1), bits, sign);
        auto b = productFactor(arg(1, false), small && (f.select & 2), bits, sign);
        if (n.starts_with("v_mul_hi_")) {
            return format("uint(mulhi({},{}))", a, b);
        }
        auto d = n.starts_with("v_mad_") ? arg(2, false) : "0u";
        if (!f.clamp) {
            return format("(uint({})*uint({})+{})", a, b, d);
        }
        if (sign) {
            return format(
                "uint(clamp(long({})*long({})+long(as_type<int>({})),-2147483648l,2147483647l))", a,
                b, d);
        }
        return format("uint(min(ulong({})*ulong({})+ulong({}),0xfffffffful))", a, b, d);
    }
    static string sumAbsoluteDifferences(Name n, const VectorAlu& f, const auto& arg) {
        unsigned width = n.ends_with("u32") ? 32 : n.ends_with("u16") ? 16 : 8;
        return format("sadWords({},{},{},{}u,{},{},{})", arg(0, false), arg(1, false),
                      arg(2, false), width, n == "v_msad_u8", n == "v_sad_hi_u8", f.clamp);
    }
    static string extendedInteger(Name n, const VectorAlu& f, const auto& arg, const auto& old) {
        constexpr Name packs[] = {"v_cvt_pk_u16_u32", "v_cvt_pk_i16_i32", "v_cvt_pknorm_i16_f32",
                                  "v_cvt_pknorm_u16_f32"};
        if (std::ranges::contains(packs, n)) {
            return pack16(n, arg);
        }
        if (n == "v_dot4c_i32_i8" || n == "v_dot4_i32_i8") {
            return dotBytes(n, f, arg, old);
        }
        constexpr Name products[] = {"v_mul_hi_i32_i24", "v_mul_hi_u32_u24", "v_mul_i32_i24",
                                     "v_mul_u32_u24",    "v_mad_i32_i24",    "v_mad_u32_u24",
                                     "v_mad_u32_u16",    "v_mad_i32_i16"};
        if (std::ranges::contains(products, n)) {
            return productLane(n, f, arg);
        }
        if (n.starts_with("v_sad_") || n == "v_msad_u8") {
            return sumAbsoluteDifferences(n, f, arg);
        }
        if (n == "v_add_nc_i32" || n == "v_sub_nc_i32") {
            return signedSum(n, f, arg(0, false), arg(1, false));
        }
        if (n == "v_min3_i32" || n == "v_max3_i32") {
            return format("uint({0}({0}(as_type<int>({1}),as_type<int>({2})),as_type<int>({3})))",
                          n == "v_min3_i32" ? "min" : "max", arg(0, false), arg(1, false),
                          arg(2, false));
        }
        return {};
    }
    static string signedSum(Name n, const VectorAlu& f, const string& a, const string& b) {
        if (f.select) {
            throw Error("op_sel or modifiers on a 32-bit operand");
        }
        auto op = n == "v_add_nc_i32" ? "+" : "-";
        if (!f.clamp) {
            return format("({}{}{})", a, op, b);
        }
        return format(
            "uint(clamp(long(as_type<int>({})){}long(as_type<int>({})),-2147483648l,2147483647l))",
            a, op, b);
    }
    // BMVI valu16_op and packed16 widen operands exactly, then round each result once.
    static inline const std::unordered_map<Name, Name> halfOperations = {
        {"v_med3_f16", "v_med3_f32"},   {"v_subrev_f16", "v_subrev_f32"},
        {"v_add_f16", "v_add_f32"},     {"v_sub_f16", "v_sub_f32"},
        {"v_mul_f16", "v_mul_f32"},     {"v_rcp_f16", "v_rcp_f32"},
        {"v_min_f16", "v_min_f32"},     {"v_max_f16", "v_max_f32"},
        {"v_min3_f16", "v_min3_f32"},   {"v_max3_f16", "v_max3_f32"},
        {"v_rsq_f16", "v_rsq_f32"},     {"v_fmac_f16", "v_fmac_f32"},
        {"v_trunc_f16", "v_trunc_f32"}, {"v_fma_f16", "v_fma_f32"},
        {"v_exp_f16", "v_exp_f32"},     {"v_sin_f16", "v_sin_f32"},
        {"v_cos_f16", "v_cos_f32"},     {"v_sqrt_f16", "v_sqrt_f32"},
        {"v_pk_add_f16", "v_add_f32"},  {"v_pk_mul_f16", "v_mul_f32"},
        {"v_pk_fma_f16", "v_fma_f32"},  {"v_pk_fmac_f16", "v_fma_f32"},
        {"v_pk_min_f16", "v_min_f32"},  {"v_pk_max_f16", "v_max_f32"}};
    // lower.rs::valu16_op: the low four bits of a shift count select a bit
    // within the selected half. Arithmetic operations widen before saturation.
    static inline const std::unordered_map<Name, Name> halfIntegers = {
        {"v_add_nc_u16", "+"},   {"v_add_nc_i16", "+"},    {"v_sub_nc_u16", "-"},
        {"v_sub_nc_i16", "-"},   {"v_subrev_nc_u16", "-"}, {"v_mul_lo_u16", "*"},
        {"v_lshlrev_b16", "<<"}, {"v_lshrrev_b16", ">>"},  {"v_ashrrev_i16", ">>"},
        {"v_min_i16", "min"},    {"v_max_i16", "max"},     {"v_min_u16", "min"},
        {"v_max_u16", "max"}};
    static inline const std::unordered_map<Name, Name> packedIntegers = {
        {"v_pk_add_u16", "v_add_nc_u16"},      {"v_pk_sub_u16", "v_sub_nc_u16"},
        {"v_pk_lshlrev_b16", "v_lshlrev_b16"}, {"v_pk_lshrrev_b16", "v_lshrrev_b16"},
        {"v_pk_ashrrev_i16", "v_ashrrev_i16"}, {"v_pk_mul_lo_u16", "v_mul_lo_u16"},
        {"v_pk_min_i16", "v_min_i16"},         {"v_pk_max_i16", "v_max_i16"},
        {"v_pk_min_u16", "v_min_u16"},         {"v_pk_max_u16", "v_max_u16"},
        {"v_pk_add_i16", "v_add_nc_i16"},      {"v_pk_sub_i16", "v_sub_nc_i16"}};
    static string packedInteger(Name n, VectorAlu f, const auto& read) {
        auto op = packedIntegers.at(n);
        if (f.negHigh ||
            (f.clamp && !n.contains("_add_") && !n.contains("_sub_") && !n.contains("_mul_"))) {
            throw Error("modifiers on a packed integer operation");
        }
        auto low = halfInteger(op, f, read);
        f.select = f.selectHigh;
        auto high = halfInteger(op, f, read);
        return format("(({}&65535u)|({}<<16u))", low, high);
    }
    static VectorAlu halfSources(Name n, VectorAlu f) {
        if (n == "v_pk_fmac_f16") {
            // VOP2 accumulates corresponding halves of the old destination.
            f.src[2] = f.dst;
            f.selectHigh = 7;
        }
        return f;
    }
    static string halfInteger(Name n, const VectorAlu& f, const auto& read) {
        if (f.modifier || f.neg || f.absolute) {
            throw Error("16-bit integer modifiers");
        }
        auto x = halfOperand(f, 0, read), y = halfOperand(f, 1, read);
        auto op = halfIntegers.at(n);
        bool sign = n.ends_with("_i16");
        if (op == ">>" || op == "<<") {
            auto value = sign ? format("int({}<<16u)>>16u", y) : y;
            return format("uint(({}){}({}&15u))", value, op, x);
        }
        if (sign) {
            x = format("(int({}<<16u)>>16u)", x);
            y = format("(int({}<<16u)>>16u)", y);
        }
        if (op == "min" || op == "max") {
            return format("uint({}({},{}))", op, x, y);
        }
        if (n == "v_subrev_nc_u16") {
            std::swap(x, y);
        }
        auto value = format("({}{}{})", x, op, y);
        if (!f.clamp) {
            return "uint(" + value + ")";
        }
        if (sign) {
            return format("uint(clamp({},-32768,32767))", value);
        }
        return op == "-" ? format("uint(max(int({}),0))", value) : format("min({},65535u)", value);
    }
    static string place16(const VectorAlu& f, const string& value, const auto& old) {
        bool high = f.select & 8, keep = true;
        if (f.mode == VectorAlu::sdwa) {
            if (f.dstSelect < 4 || f.dstSelect > 6) {
                throw Error("16-bit destination selector");
            }
            high = f.dstSelect == 5;
            keep = f.dstSelect != 6 && f.unused == 2;
        }
        auto placed = format("(({}&65535u)<<{}u)", value, high ? 16 : 0);
        return keep ? format("(({}&{}u)|{})", old(), high ? 65535u : 0xffff0000u, placed) : placed;
    }
    static string halfArgument(const VectorAlu& f, unsigned i, const auto& read) {
        auto word = halfOperand(f, i, read);
        auto x = format("float(as_type<half2>({}).x)", word);
        if (f.absolute >> i & 1) {
            x = "fabs(" + x + ")";
        }
        return f.neg >> i & 1 ? "(-" + x + ")" : x;
    }
    static string halfNative(Name op, const std::array<string, 3>& args, bool clamp) {
        if (op == "v_fma_f32" || op == "v_fmac_f32") {
            auto fused = format("fma(half({}),half({}),half({}))", args[0], args[1], args[2]);
            return clamp ? "saturate(" + fused + ")" : fused;
        }
        if (clamp) {
            return {};
        }
        if (op == "v_add_f32") {
            return format("(half({})+half({}))", args[0], args[1]);
        }
        if (op == "v_mul_f32") {
            return format("(half({})*half({}))", args[0], args[1]);
        }
        if (op == "v_sub_f32") {
            return format("(half({})-half({}))", args[0], args[1]);
        }
        if (op == "v_subrev_f32") {
            return format("(half({})-half({}))", args[1], args[0]);
        }
        return {};
    }
    static string halfResult(Name op, VectorAlu f, bool high, const auto& read,
                             bool native = false) {
        if (high) {
            f.select = f.selectHigh;
            f.neg = f.negHigh;
        }
        std::array<string, 3> args;
        for (unsigned i = 0; i < args.size() && f.src[i]; ++i) {
            args[i] = halfArgument(f, i, [&](Operand a) { return read(a, i); });
        }
        if (op == "v_fmac_f32") {
            args[2] =
                format("float(as_type<half2>({}).{})", read(f.dst, 3), f.select & 8 ? 'y' : 'x');
        }
        auto x = aluExpression(op, args);
        if (op == "v_sin_f32" || op == "v_cos_f32") {
            x = format("halfTurns({}, {})", args[0], op == "v_sin_f32" ? "true" : "false");
        }
        x = outputScale(x, f.modifier);
        auto fallback = format("narrow16({},hw[1])", f.clamp ? "saturate(" + x + ")" : x);
        if (native && !f.modifier) {
            auto direct = halfNative(op, args, f.clamp);
            if (!direct.empty()) {
                // The native fused operation rounds once. For non-default
                // modes retain the guest's explicit narrow16 conversion.
                return format("((hw[1]&12u)==0u?uint(as_type<ushort>({})):({}))", direct, fallback);
            }
        }
        return fallback;
    }

    static constexpr auto textureTable = R"(
template<typename T> struct TextureEntry {T value;};
template<typename T> struct TypedTextureHeap {uint4 header;TextureEntry<T> entries[1];};
using TextureHeap=TypedTextureHeap<texture2d<float>>;
)";
    static string bufferAliases(const MetalProgram& result) {
        if (!result.bufferTable) {
            return {};
        }
        // All indices are literal. Keep the range and the four guest descriptor
        // words paired exactly as in the direct buffer(30) layout.
        string aliases;
        string ranges = "const uint4 ranges[]={";
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            auto access = (result.writableBuffers >> i) & 1u ? "" : "const ";
            aliases += format("device {1}uchar* b{0}=views[{0}].bytes;\n", i, access);
            ranges += format("views[{0}].range,views[{0}].descriptor,", i);
        }
        return aliases + ranges + "};\n";
    }
    static constexpr auto bufferTypes = R"(
struct BufferEntry {device uchar* bytes;ulong padding;uint4 range;uint4 descriptor;};
static_assert(sizeof(BufferEntry)==48,"buffer entry layout");
struct BufferHeap {uint4 header;BufferEntry entries[1];};
)";
    static constexpr auto samplerTypes =
        "struct SamplerEntry {sampler value;};\n"
        "struct SamplerHeap {uint4 header;SamplerEntry entries[1];};\n";
    // Lowered buffer formats share a record layout in raster and compute.
    // Integer D16 accesses use the raw low halves, float accesses use FP16.
    static string typedStore(Name n, const BufferAccess& f, unsigned at, const string& offset,
                             const auto& read) {
        bool zero = (f.soffset.kind == Operand::constant && f.soffset.value == 128) ||
                    (f.soffset.kind == Operand::scalar && f.soffset.value == 125);
        if (f.offen || f.offset || !zero) {
            throw Error("a typed buffer store at an offset");
        }
        bool d16 = n.contains("_d16_");
        auto count = n.size() - n.rfind('_') - 1;
        std::array<string, 4> words{"0u", "0u", "0u", "0u"};
        for (unsigned i = 0; i < count; ++i) {
            auto src = f.data;
            src.value += d16 ? i / 2 : i;
            words.at(i) = d16 ? format("(({}>>{}u)&65535u)", read(src), 16 * (i % 2)) : read(src);
        }
        return format("storeFormat(b{0},ranges[2*{0}],{1},uint4({2},{3},{4},{5}),{6});\n", at,
                      offset, words[0], words[1], words[2], words[3], d16);
    }
    static void typedLoad(Name n, const BufferAccess& f, unsigned at, const string& offset,
                          const string& components, string& body, const auto& write) {
        body += format("uint4 {0}=fetch(b{1},ranges[2*{1}],{2});\n", components, at, offset);
        bool d16 = n.contains("_d16_");
        if (d16) {
            body += format("{0}=formatHalfWords({0},ranges[2*{1}].w>>16u);\n", components, at);
        }
        auto count = n.size() - n.rfind('_') - 1;
        for (unsigned k = 0; k < f.data.words; ++k) {
            unsigned lo = d16 ? 2 * k : k;
            auto word = format("{}[{}]", components, lo);
            if (d16 && lo + 1 < count) {
                word += format("|({}[{}]<<16u)", components, lo + 1);
            }
            write(k, word);
        }
    }
    void appendResources(MetalProgram& result) const {
        result.source += byteLoads;
        if (result.imageWords) {
            result.source += format("constant uint viewCount={}u;\n", result.images.size());
        }
        if (nativeOptions().volume) {
            result.source += R"(
uint2 volumeBounds(uint word,uint depth){
    uint first=word&65535u;
    uint count=word==0u?65535u:word>>16u;
    return uint2(first,min(count,depth-min(first,depth)));
}
)";
        }
        if (usesDouble) {
            result.source += doubleBits;
        }
        if (result.globalMemory) {
            result.source += guestMemory;
        }
    }
    static constexpr auto textureParameter =
        ",device const TextureHeap* textureHeap [[buffer(27)]]";
    CubeAddress cube;
    unsigned dimension(const RegisterValues& values, const Operation& op, const ImageAccess& f) {
        auto n = op.machine.name();
        if (f.a16 || f.unorm || (f.dim != 3 && f.dim != 5) ||
            (!n.starts_with("image_sample") && !gathers(n))) {
            return f.dim;
        }
        unsigned address = firstCoord(n, f) + 2;
        auto src = f.addr[0];
        if (src.words == 1) {
            src = f.addr.at(address);
        } else {
            src.value += address;
            src.words = 1;
        }
        return cube.matches(values, op, src) ? ImageBinding::cubeArray : f.dim;
    }
    static std::optional<unsigned> literalMask(Operand rhs) {
        if (rhs.kind == Operand::literal) {
            return rhs.value;
        }
        if (rhs.kind == Operand::constant && rhs.value >= 128 && rhs.value <= 208) {
            return literal(rhs.value);
        }
        return std::nullopt;
    }
    // resource.rs::spilled: a VGPR can hold different SGPRs in its lanes.
    // Walk only writes to the selected lane, meeting equal origins at joins.
    struct Term {
        std::optional<uint32_t> bits;
        std::optional<Value> source;
        bool operator==(const Term&) const = default;
        explicit operator bool() const {
            return bool(bits) || bool(source);
        }
    };
    struct LaneSave {
        Value previous;
        Term source;
        unsigned index;
    };
    std::unordered_map<Value, LaneSave> laneSaves;
    std::unordered_map<Value, const Merge*> joins;
    void saveLane(const Operation& op, const VectorAlu& f) {
        auto lane = immediateWord(f.src[1], 0).bits;
        if (!lane) {
            return;
        }
        auto src = f.src[0];
        Term value = immediateWord(src, 0);
        if (src.kind == Operand::scalar && src.value != 125) {
            value.source = lookup(op.reads, reg(src));
        }
        if (!value) {
            return;
        }
        auto dst = reg(f.dst);
        laneSaves[lookup(op.writes, dst)] = {lookup(op.reads, dst), value, *lane};
    }
    std::optional<Term> laneOrigin(Value id, unsigned lane, unsigned mask) const {
        std::vector<Value> work{id};
        std::unordered_set<Value> seen;
        Term source{};
        while (!work.empty()) {
            auto v = work.back();
            work.pop_back();
            if (!seen.insert(v).second) {
                continue;
            }
            if (auto join = joins.find(v); join != joins.end()) {
                work.append_range(join->second->arguments);
                continue;
            }
            auto it = laneSaves.find(v);
            if (it == laneSaves.end()) {
                return {};
            }
            auto& save = it->second;
            if (((lane ^ save.index) & mask) != 0) {
                work.push_back(save.previous);
                continue;
            }
            auto term = resolved(save.source);
            if (term && source && term != source) {
                return {};
            }
            if (term) {
                source = term;
            }
        }
        return source;
    }
    static void inherit(Value dst, Value src, auto&... maps) {
        auto move = [&](auto& map) {
            if (auto found = map.find(src); found != map.end()) {
                map.emplace(dst, found->second);
            }
        };
        (move(maps), ...);
    }
    // BMVI gives the code a virtual base of zero. Track the static part of
    // each PC-derived SSA value; the running shader adds the dynamic part.
    std::unordered_map<Value, uint32_t> codeOffsets;
    uint32_t firstCodeByte = UINT32_MAX;
    std::optional<uint32_t> codeOffset(const Operation& op, Operand src) const {
        if (codeOffsets.empty() || (src.kind != Operand::scalar && src.kind != Operand::vector)) {
            return {};
        }
        auto input = std::ranges::find(op.reads, reg(src), &Binding::reg);
        if (input != op.reads.end() && codeOffsets.contains(input->value)) {
            return codeOffsets.at(input->value);
        }
        return {};
    }
    void codeSum(const Operation& op, Name n, Operand dst, Operand x, Operand y) {
        if (codeOffsets.empty() ||
            (n != "s_add_u32" && n != "s_add_i32" && n != "v_add_co_u32" && n != "v_add_nc_u32")) {
            return;
        }
        auto base = codeOffset(op, x);
        if (!base) {
            std::swap(x, y);
            base = codeOffset(op, x);
        }
        if (base && dst && (dst.kind != Operand::scalar || dst.value != 125)) {
            codeOffsets[lookup(op.writes, reg(dst))] = *base + literalMask(y).value_or(0);
        }
    }
    void codeDefinition(const Operation& op) {
        auto n = op.machine.name();
        if (auto* f = std::get_if<ScalarAlu>(&op.fields)) {
            if (n == "s_getpc_b64") {
                codeOffsets[lookup(op.writes, reg(f->dst))] = op.machine.end();
            } else {
                codeSum(op, n, f->dst, f->src[0], f->src[1]);
            }
        } else if (auto* v = std::get_if<VectorAlu>(&op.fields)) {
            if (n == "v_readfirstlane_b32") {
                // The selected lane supplies the dynamic offset, but all lanes
                // still address the same embedded code table.
                if (auto base = codeOffset(op, v->src[0])) {
                    codeOffsets[lookup(op.writes, reg(v->dst))] = *base;
                }
                return;
            }
            codeSum(op, n, v->dst, v->src[0], v->src[1]);
        }
    }
    void codeJoin(const Merge& phi) {
        uint32_t first = UINT32_MAX;
        for (auto v : phi.arguments) {
            auto offset = codeOffsets.find(v);
            if (offset == codeOffsets.end()) {
                return;
            }
            first = std::min(first, offset->second);
        }
        codeOffsets[phi.result.value] = first;
    }
    void findCodeAddresses(const RegisterValues& values) {
        // A loop may load through a VGPR defined on both the entry and the
        // back edge. Resolve both before emitting the loop header. The VGPR
        // itself already contains the address from the actual predecessor.
        for (auto index : values.flow.order) {
            for (const auto& op : values.bodies[index].operations) {
                codeDefinition(op);
            }
        }
        for (const auto& body : values.bodies) {
            for (const auto& phi : body.merges) {
                codeJoin(phi);
            }
        }
    }
    string codeTable(Bytes code) const {
        if (firstCodeByte == UINT32_MAX) {
            return {};
        }
        if (firstCodeByte >= code.size()) {
            throw Error("code table past the code");
        }
        string table = "constant uint codeWords[]={";
        for (size_t i = firstCodeByte; i < code.size(); i += 4) {
            uint32_t word = 0;
            for (size_t k = 0; k < 4 && i + k < code.size(); ++k) {
                word |= uint32_t(code[i + k]) << (8 * k);
            }
            table += format("{}u,", word);
        }
        // emit/lower.rs::code_dword clamps even a wrapped index to the last word.
        auto last = (code.size() - firstCodeByte - 1) / 4;
        return table +
               format("}};\nuint codeDword(uint at){{return codeWords[min((at-{}u)>>2u,{}u)];}}\n",
                      firstCodeByte, last);
    }
    std::unordered_map<Value, DescriptorPath> indices;
    std::optional<DescriptorPath> uniformIndex(const Operation& op, Operand src) const {
        if (auto word = literalMask(src)) {
            return DescriptorPath{128, {{DescriptorStep::add, *word}}};
        }
        if (src.kind != Operand::scalar) {
            return std::nullopt;
        }
        if (src.value == 125) {
            return DescriptorPath{};
        }
        auto it = indices.find(lookup(op.reads, reg(src)));
        if (it == indices.end()) {
            return std::nullopt;
        }
        return it->second;
    }
    std::optional<unsigned> indexConstant(const Operation& op, Operand src) const {
        auto path = uniformIndex(op, src);
        if (!path || path->user != 128 || path->steps.size() != 1 ||
            path->steps[0].code != DescriptorStep::add) {
            return {};
        }
        return path->steps[0].value;
    }
    void immediateIndex(const Operation& op, const ScalarAlu& f, Name n) {
        // SOPK uses the old destination, not an explicit source operand.
        if (f.dst.value == 125) {
            return;
        }
        auto path = n == "s_movk_i32" ? std::optional{DescriptorPath{}} : uniformIndex(op, f.dst);
        if (!path || path->steps.size() >= 64) {
            return;
        }
        auto action = n == "s_mulk_i32" ? DescriptorStep::multiply : DescriptorStep::add;
        path->steps.push_back({action, uint32_t(int16_t(f.immediate))});
        indices[lookup(op.writes, reg(f.dst))] = std::move(*path);
    }
    void propagateIndex(const Operation& op, const ScalarAlu& f) {
        using enum DescriptorStep::Code;
        static const std::unordered_map<Name, DescriptorStep::Code> actions = {
            {"s_add_u32", add},   {"s_add_i32", add},    {"s_mul_i32", multiply},
            {"s_lshl_b32", left}, {"s_lshr_b32", right}, {"s_and_b32", mask},
            {"s_or_b32", combine}};
        auto n = op.machine.name();
        if (n == "s_movk_i32" || n == "s_mulk_i32" || n == "s_addk_i32") {
            return immediateIndex(op, f, n);
        }
        auto action = actions.find(n);
        if ((n != "s_mov_b32" && action == actions.end()) || !f.dst || f.dst.value == 125) {
            return;
        }
        unsigned first = 0;
        if ((n == "s_add_u32" || n == "s_add_i32" || n == "s_mul_i32") &&
            indexConstant(op, f.src[0])) {
            first = 1;
        }
        auto ix = uniformIndex(op, f.src[first]);
        if (!ix || ix->steps.size() >= 64) {
            return;
        }
        if (action != actions.end()) {
            auto word = indexConstant(op, f.src[1 - first]);
            if (!word) {
                return;
            }
            ix->steps.push_back({action->second, *word});
        }
        indices[lookup(op.writes, reg(f.dst))] = std::move(*ix);
    }
    void indexFromBuffer(const Operation& op, const ScalarLoad& f, unsigned source) {
        auto ix = uniformIndex(op, f.soffset);
        if (!ix || ix->steps.size() >= 64) {
            return;
        }
        for (unsigned i = 0; i < f.data.words; ++i) {
            auto& word = indices[lookup(op.writes, reg(f.data) + i)];
            word = *ix;
            word.steps.push_back({DescriptorStep::read, unsigned(f.offset) + 4 * i, source});
        }
    }
    SamplerIndex heapIndex(const Operation& op, const ScalarLoad& f) const {
        if (f.soffset.kind != Operand::scalar) {
            throw Error("heap addressing");
        }
        auto ix = uniformIndex(op, f.soffset);
        if (!ix) {
            throw Error("unresolved descriptor index");
        }
        return {unsigned(f.offset), std::move(*ix)};
    }
    std::unordered_map<Value, SamplerIndex> dynamicSamplers;
    // Descriptor operands and data operands are distinct even when they
    // name the same SGPR. Propagate numeric demand backwards across joins;
    // only those loads need guest words alongside the resource binding.
    std::unordered_set<Value> wordReads;
    // resource.rs::fold_scalar, fold_scalar_pair. Keep the provenance of
    // exact identities without changing the emitted instruction or its SCC.
    std::unordered_map<Value, uint32_t> literals;
    std::unordered_map<Value, Value> aliases;
    std::unordered_map<Value, std::array<Term, 2>> xors;
    std::vector<Term> propagated;
    Term resolved(Term raw) const {
        if (!raw.source) {
            return raw;
        }
        return termOf(*raw.source);
    }
    static uint32_t extractField(uint32_t x, uint32_t y) {
        auto count = std::min(32u, (y >> 16) & 127u);
        return (x >> (y & 31u)) & uint32_t((1ull << count) - 1);
    }
    using Fold = uint32_t (*)(uint32_t, uint32_t);
    static std::optional<uint32_t> folded(Name n, uint32_t x, uint32_t y) {
        static const std::unordered_map<Name, Fold> fold = {
            {"s_min_u32", [](unsigned a, unsigned b) { return std::min(a, b); }},
            {"s_max_u32", [](unsigned a, unsigned b) { return std::max(a, b); }},
            {"s_min_i32",
             [](unsigned a, unsigned b) { return unsigned(std::min(int(a), int(b))); }},
            {"s_max_i32",
             [](unsigned a, unsigned b) { return unsigned(std::max(int(a), int(b))); }},
            {"s_mul_i32", [](unsigned a, unsigned b) { return a * b; }},
            {"s_add_i32", [](unsigned a, unsigned b) { return a + b; }},
            {"s_add_u32", [](unsigned a, unsigned b) { return a + b; }},
            {"s_sub_i32", [](unsigned a, unsigned b) { return a - b; }},
            {"s_sub_u32", [](unsigned a, unsigned b) { return a - b; }},
            {"s_ashr_i32", [](unsigned a, unsigned b) { return unsigned(int(a) >> (b & 31)); }},
            {"s_lshl_b32", [](unsigned a, unsigned b) { return a << (b & 31); }},
            {"s_lshr_b32", [](unsigned a, unsigned b) { return a >> (b & 31); }},
            {"s_and_b32", [](unsigned a, unsigned b) { return a & b; }},
            {"s_or_b32", [](unsigned a, unsigned b) { return a | b; }},
            {"s_xor_b32", [](unsigned a, unsigned b) { return a ^ b; }},
            {"s_andn2_b32", [](unsigned a, unsigned b) { return a & ~b; }},
            {"s_orn2_b32", [](unsigned a, unsigned b) { return a | ~b; }},
            {"s_nand_b32", [](unsigned a, unsigned b) { return ~(a & b); }},
            {"s_nor_b32", [](unsigned a, unsigned b) { return ~(a | b); }},
            {"s_xnor_b32", [](unsigned a, unsigned b) { return ~(a ^ b); }},
            {"s_bfe_u32", extractField}};
        auto fn = fold.find(n);
        if (fn == fold.end()) {
            return {};
        }
        return fn->second(x, y);
    }
    static Term immediateWord(Operand src, unsigned part) {
        if (src.kind == Operand::literal) {
            if (part && src.value >= 0x80000000u) {
                return {};
            }
            return {part ? 0u : src.value, {}};
        }
        if (src.kind == Operand::constant && ((src.value >= 128 && src.value <= 208) ||
                                              (!part && src.value >= 240 && src.value <= 248))) {
            auto value = literal(src.value);
            return {part ? uint32_t(int32_t(value) >> 31) : value, {}};
        }
        return {};
    }
    Term scalarWordOf(const Operation& op, Operand src, unsigned part) const {
        if (src.kind != Operand::scalar) {
            return immediateWord(src, part);
        }
        if (part >= src.words) {
            return {};
        }
        if (src.value == 125) {
            return {0u, {}};
        }
        auto it = std::ranges::find(op.reads, reg(src) + part, &Binding::reg);
        if (it == op.reads.end()) {
            return {};
        }
        return termOf(it->value);
    }
    Term termOf(Value id) const {
        if (!propagated.empty()) {
            return propagated.at(id);
        }
        if (auto known = literals.find(id); known != literals.end()) {
            return {known->second, {}};
        }
        if (aliases.contains(id)) {
            id = aliases.at(id);
        }
        return {{}, id};
    }
    std::unordered_map<Value, const Operation*> definitions;
    struct Binary {
        const Operation* inst;
        Term x, y;
    };
    std::optional<Binary> binary(Term v, Name name) const {
        if (!v.source || !definitions.contains(*v.source)) {
            return {};
        }
        auto op = definitions.at(*v.source);
        if (op->machine.name() != name || op->writes.front().value != *v.source) {
            return {};
        }
        const auto& f = std::get<ScalarAlu>(op->fields);
        return Binary{op, scalarWordOf(*op, f.src[0], 0), scalarWordOf(*op, f.src[1], 0)};
    }
    Term other(Term v, Name name, uint32_t bits) const {
        auto pair = binary(v, name);
        if (!pair) {
            return {};
        }
        if (pair->x.bits == bits) {
            return pair->y;
        }
        if (pair->y.bits == bits) {
            return pair->x;
        }
        return {};
    }
    // The upper word of a table address can only be zero or the carry.
    // A masked carry is equivalent only if the AND preserves bit zero.
    bool tableHigh(Term lo, Term hi) const {
        if (hi.bits == 0) {
            return true;
        }
        if (auto mask = binary(hi, "s_and_b32")) {
            if (mask->x.bits.value_or(0) & 1u) {
                hi = mask->y;
            } else if (mask->y.bits.value_or(0) & 1u) {
                hi = mask->x;
            }
        }
        if (other(hi, "s_addc_u32", 0).bits == 0) {
            return true;
        }
        if (auto bfe = binary(hi, "s_bfe_u32")) {
            return bfe->x.bits == 0 && bfe->y.bits == 0x80000;
        }
        auto lower = binary(lo, "s_add_u32"), upper = binary(hi, "s_add_u32");
        if (!lower || !upper) {
            return false;
        }
        const auto& args = std::get<ScalarAlu>(upper->inst->fields).src;
        auto isScc = [](Operand a) { return a.kind == Operand::constant && a.value == 253; };
        if (!(isScc(args[0]) && upper->y.bits == 0) && !(isScc(args[1]) && upper->x.bits == 0)) {
            return false;
        }
        return lookup(upper->inst->reads, condition) == lookup(lower->inst->writes, condition);
    }
    // Table roots have no native numeric address. At run time their SGPRs
    // start at zero, so a varying offset in the low word is already relative.
    std::unordered_set<Value> tableRoots;
    struct AddressSum {
        std::optional<Value> base;
        uint32_t offset = 0;
        bool varying = false;
    };
    AddressSum tableSum(Term word) const {
        unsigned budget = 64;
        return tableSum(word, budget);
    }
    AddressSum tableSum(Term word, unsigned& budget) const {
        if (word.bits) {
            return {{}, *word.bits, false};
        }
        if (word.source && tableRoots.contains(*word.source)) {
            return {word.source, 0, false};
        }
        if (!budget) {
            return {{}, 0, true};
        }
        --budget;
        auto pair = binary(word, "s_add_u32");
        if (!pair) {
            pair = binary(word, "s_add_i32");
        }
        if (!pair) {
            return {{}, 0, true};
        }
        auto x = tableSum(pair->x, budget), y = tableSum(pair->y, budget);
        if ((x.base && y.base) || (x.varying && y.varying)) {
            return {{}, 0, true};
        }
        return {x.base ? x.base : y.base, x.offset + y.offset, x.varying || y.varying};
    }
    ScalarLoad tableLoad(const Operation& op, ScalarLoad f, auto& bindings) const {
        if (!op.machine.name().starts_with("s_load_dword")) {
            return f;
        }
        auto lo = scalarWordOf(op, f.base, 0);
        auto sum = tableSum(lo);
        if (!sum.base || !bindings.contains(*sum.base)) {
            return f;
        }
        if (lo.source != sum.base && !tableHigh(lo, scalarWordOf(op, f.base, 1))) {
            throw Error("an address into a descriptor heap with an untracked high half");
        }
        auto extra = scalarWordOf(op, f.soffset, 0);
        if (sum.varying && !extra.bits) {
            throw Error("an address into a descriptor heap with two computed terms");
        }
        if (extra.bits) {
            f.offset = int32_t(uint32_t(f.offset) + *extra.bits);
            f.soffset = {Operand::scalar, 1, 125};
        }
        if (sum.varying) {
            f.soffset = {Operand::scalar, 1, f.base.value};
        } else {
            f.offset = int32_t(uint32_t(f.offset) + sum.offset);
        }
        bindings.insert_or_assign(lookup(op.reads, reg(f.base)), bindings.at(*sum.base));
        return f;
    }
    // resource.rs::infer_roots_placed. Trace consumers back to their loads;
    // guessing from a load width would confuse samplers and four-word buffers.
    struct HeapInputs {
        std::unordered_set<Value> undeclared, declared;
        std::unordered_map<Value, unsigned> roles;
        std::unordered_map<const Operation*, unsigned> loads;
        std::unordered_set<Value> vertex;
        std::unordered_map<Value, Register> inputs;
        HeapInputs(const RegisterValues& graph, std::span<const RootParameter> roots) {
            for (auto b : graph.inputs) {
                if (b.reg >= 106) {
                    continue;
                }
                inputs[b.value] = b.reg;
                auto r = std::ranges::find_if(roots, [&](auto& root) {
                    return b.reg >= root.user && unsigned(b.reg - root.user) < root.words;
                });
                if (r == roots.end()) {
                    undeclared.insert(b.value);
                } else if (r->type && r->user == b.reg) {
                    declared.insert(b.value);
                }
            }
        }
    };
    void appendSources(const Operation& op, std::vector<Term>& pending) const {
        auto n = op.machine.name();
        if (n.starts_with("s_cselect_") || n.starts_with("s_cmov_")) {
            auto& f = std::get<ScalarAlu>(op.fields);
            pending.push_back(scalarWordOf(op, f.src[0], 0));
            pending.push_back(scalarWordOf(op, n.starts_with("s_cmov_") ? f.dst : f.src[1], 0));
            return;
        }
        if (n != "v_readfirstlane_b32" && n != "v_mov_b32" && n != "v_cndmask_b32") {
            return;
        }
        auto& v = std::get<VectorAlu>(op.fields);
        for (unsigned i = 0; i < (n == "v_cndmask_b32" ? 2u : 1u); ++i) {
            auto a = v.src[i];
            if (a.kind == Operand::vector || a.kind == Operand::scalar) {
                pending.push_back(termOf(lookup(op.reads, reg(a))));
            }
        }
    }
    void visitLoad(HeapInputs& h, const Operation& op, unsigned role,
                   std::vector<Term>& pending) const {
        auto n = op.machine.name();
        if (n.starts_with("s_load_dword") || n.starts_with("global_load_dword")) {
            h.loads[&op] |= role;
        } else {
            appendSources(op, pending);
        }
    }
    void collectLoads(HeapInputs& roles, Term source, unsigned role) const {
        std::vector<Term> pending{source};
        std::unordered_set<Value> seen;
        while (!pending.empty() && seen.size() < 256) {
            auto term = pending.back();
            pending.pop_back();
            if (!term.source || !seen.insert(*term.source).second) {
                continue;
            }
            auto id = *term.source;
            if (joins.contains(id)) {
                for (auto v : joins.at(id)->arguments) {
                    pending.push_back(termOf(v));
                }
            } else if (definitions.contains(id)) {
                visitLoad(roles, *definitions.at(id), role, pending);
            }
        }
    }
    void resourceUses(HeapInputs& h, const Operation& op) const {
        if (op.machine.name().ends_with("_inv")) {
            return;
        }
        if (auto f = std::get_if<ImageAccess>(&op.fields)) {
            if (op.machine.name().starts_with("image_bvh")) {
                return;
            }
            collectLoads(h, scalarWordOf(op, f->resource, 0), 1 | 8);
            if (f->sampler) {
                collectLoads(h, scalarWordOf(op, f->sampler, 0), 2);
            }
        } else if (auto buf = std::get_if<BufferAccess>(&op.fields)) {
            collectLoads(h, scalarWordOf(op, buf->resource, 0), buf->idxen ? 4 : 1);
        } else if (auto load = std::get_if<ScalarLoad>(&op.fields);
                   load && op.machine.name().starts_with("s_buffer_")) {
            collectLoads(h, scalarWordOf(op, load->base, 0), 1);
        }
    }
    void additiveInputs(Term term, std::vector<Term>& pending) const {
        auto pair = binary(term, "s_add_u32");
        if (!pair) {
            pair = binary(term, "s_add_i32");
        }
        if (pair) {
            pending.push_back(pair->x);
            pending.push_back(pair->y);
        }
    }
    std::optional<Value> unknownInput(const HeapInputs& h, Term low) const {
        std::optional<Value> candidate;
        std::vector<Term> pending{low};
        std::unordered_set<Value> seen;
        while (!pending.empty() && seen.size() < 64) {
            auto term = pending.back();
            pending.pop_back();
            if (!term.source || !seen.insert(*term.source).second) {
                continue;
            }
            auto id = *term.source;
            if (h.declared.contains(id) || codeOffsets.contains(id)) {
                return {};
            }
            if (h.undeclared.contains(id)) {
                if (candidate) {
                    return {};
                }
                candidate = id;
            } else {
                additiveInputs(term, pending);
            }
        }
        return candidate;
    }
    void inferGlobal(HeapInputs& h, const Operation& op, unsigned role) const {
        auto& f = std::get<FlatAccess>(op.fields);
        auto base = f.saddr.value == 125 ? f.addr : f.saddr;
        auto low = termOf(lookup(op.reads, reg(base)));
        auto high = termOf(lookup(op.reads, reg(base) + 1));
        if (auto input = unknownInput(h, low); input && tableHigh(low, high)) {
            h.roles[*input] |= role & 2 ? 2 : 1;
        }
    }
    std::unordered_map<const Operation*, unsigned> descriptorLoads;
    void inferLoad(HeapInputs& h, Program::Stage kind, const Operation& op, unsigned role) const {
        auto f = std::get_if<ScalarLoad>(&op.fields);
        if (!f) {
            return;
        }
        auto lo = scalarWordOf(op, f->base, 0), hi = scalarWordOf(op, f->base, 1);
        auto input = unknownInput(h, lo);
        if (!input) {
            return;
        }
        if (tableHigh(lo, hi) && (kind == Program::cs || !binary(hi, "s_add_u32"))) {
            if (role & 4) {
                role |= 1;
            }
            h.roles[*input] |= role & 3;
            return;
        }
        if (kind == Program::vs && role == 4 && f->data.words == 4 && f->offset >= 0 &&
            !(f->offset & 15) && scalarWordOf(op, f->soffset, 0).bits == 0 && hi.source &&
            h.undeclared.contains(*hi.source)) {
            auto r = h.inputs.at(*input);
            if (!(r & 1) && h.inputs.at(*hi.source) == r + 1) {
                h.vertex.insert(*input);
            }
        }
    }
    void memoryBase(const RegisterValues& graph, MetalProgram& result, const Operation& op,
                    Operand base) const {
        if (base.kind != Operand::scalar || base.value >= 106) {
            return;
        }
        auto term = scalarWordOf(op, base, 0);
        if (!term.source || tableRoots.contains(*term.source) || vertexRoot == term.source) {
            return;
        }
        auto in = std::ranges::find(graph.inputs, *term.source, &Binding::value);
        if (in != graph.inputs.end() && in->reg < 106) {
            rememberPair(result, in->reg);
        }
    }
    // A built descriptor takes its address from the first scalar pair,
    // not from a resource heap. A literal control word distinguishes it
    // from a view loaded as a complete four-word unit.
    std::optional<Operand> bufferBase(const Operation& op) const {
        if (auto f = std::get_if<BufferAccess>(&op.fields); f && f->data) {
            return f->resource;
        }
        if (auto f = std::get_if<ScalarLoad>(&op.fields);
            f && op.machine.name().starts_with("s_buffer_load_")) {
            return f->base;
        }
        return {};
    }
    void memoryOperand(const RegisterValues& graph, MetalProgram& result,
                       const Operation& op) const {
        if (auto f = std::get_if<FlatAccess>(&op.fields)) {
            return memoryBase(graph, result, op, f->saddr);
        }
        if (auto f = std::get_if<ScalarLoad>(&op.fields);
            f && op.machine.name().starts_with("s_load_dword")) {
            return memoryBase(graph, result, op, f->base);
        }
        auto buffer = bufferBase(op);
        if (buffer && scalarWordOf(op, *buffer, 3).bits) {
            memoryBase(graph, result, op, *buffer);
        }
    }
    void memoryBases(const RegisterValues& graph, MetalProgram& result,
                     std::span<const RootParameter> roots) const {
        for (auto& body : graph.bodies) {
            for (auto& op : body.operations) {
                memoryOperand(graph, result, op);
            }
        }
        std::erase_if(result.memoryInputs, [&](auto n) {
            return std::ranges::any_of(
                roots, [&](auto& p) { return n >= p.user && unsigned(n - p.user) < p.words; });
        });
    }
    void inferHeaps(const RegisterValues& graph, std::span<const RootParameter> roots,
                    Program::Stage kind, const auto& bind) {
        HeapInputs h(graph, roots);
        for (auto& body : graph.bodies) {
            for (auto& op : body.operations) {
                resourceUses(h, op);
            }
        }
        for (auto& [op, role] : h.loads) {
            if (std::holds_alternative<FlatAccess>(op->fields)) {
                inferGlobal(h, *op, role);
            } else {
                inferLoad(h, kind, *op, role);
            }
        }
        descriptorLoads = std::move(h.loads);
        for (auto [id, role] : h.roles) {
            if (role == 1 || role == 2) {
                bind(Binding{h.inputs.at(id), id}, role == 2);
            }
        }
        if (h.vertex.size() == 1 && !h.roles.contains(*h.vertex.begin())) {
            vertexRoot = *h.vertex.begin();
        }
    }
    std::optional<Value> vertexRoot;
    // resource.rs::picked: the condition belongs to the defining instruction,
    // not to the subsequent use. CMOV retains the old destination when clear.
    struct Pick {
        Value test;
        Term set, clear;
    };
    std::unordered_map<Value, Pick> picks;
    void noteSelection(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        if (!n.starts_with("s_cselect_") && !n.starts_with("s_cmov_")) {
            return;
        }
        auto otherwise = n.starts_with("s_cmov_") ? f.dst : f.src[1];
        for (auto out : op.writes) {
            if (out.reg < 128) {
                auto k = out.reg - reg(f.dst);
                picks[out.value] = {lookup(op.reads, condition), scalarWordOf(op, f.src[0], k),
                                    scalarWordOf(op, otherwise, k)};
            }
        }
    }
    const Pick* selection(Term t) const {
        if (t.source && picks.contains(*t.source)) {
            return &picks.at(*t.source);
        }
        return nullptr;
    }
    void validateSelection(const Operation& op, Operand ref) const {
        auto first = selection(scalarWordOf(op, ref, 0));
        if (!first || !first->set.source || !first->clear.source) {
            return;
        }
        for (unsigned k = 1; k < ref.words; ++k) {
            auto part = scalarWordOf(op, ref, k);
            auto pick = selection(part);
            if (pick && pick->test != first->test) {
                throw Error("a descriptor chosen by several conditions");
            }
            checkSelectedWord(first->set, pick ? pick->set : part, k);
            checkSelectedWord(first->clear, pick ? pick->clear : part, k);
        }
    }
    std::unordered_map<Value, const Operation*> wordLoads;
    void rememberView(const Operation& op) {
        // A spilled root argument is user data, not a loaded view. The
        // shader is allowed to build the descriptor around that address.
        for (auto out : op.writes) {
            wordLoads[out.value] = &op;
        }
    }
    void checkSelectedWord(Term first, Term part, unsigned k) const {
        auto found = wordLoads.find(*first.source);
        if (found == wordLoads.end()) {
            return;
        }
        const auto& writes = found->second->writes;
        auto start = std::ranges::find(writes, *first.source, &Binding::value);
        if (size_t(writes.end() - start) <= k || start[k].value != part.source) {
            throw Error(format("a descriptor changed after loading: dword {} comes from another "
                               "load or place in it",
                               k));
        }
    }
    using ResourceWords = std::array<Term, 4>;
    bool originalBuffer(const ResourceWords& words) const {
        if (!words[0].source || !wordLoads.contains(*words[0].source)) {
            return false;
        }
        auto& writes = wordLoads.at(*words[0].source)->writes;
        auto first = std::ranges::find(writes, *words[0].source, &Binding::value);
        if (writes.end() - first < 4) {
            return false;
        }
        for (unsigned k = 1; k < 4; ++k) {
            if (words[k].source != first[k].value) {
                return false;
            }
        }
        return true;
    }
    // resource.rs::made_raw: num_records *= max(1, stride), then enable
    // byte bounds and zero the stride. Recognise the entire transformation.
    bool madeRaw(const ResourceWords& w, Term high) const {
        auto flags = other(other(w[3], "s_or_b32", 0x30000000u), "s_and_b32", 0xcfffffffu);
        auto product = binary(w[2], "s_mul_i32");
        if (!flags || !product) {
            return false;
        }
        auto matches = [&](Term count, Term stride) {
            auto field = binary(other(stride, "s_max_u32", 1), "s_bfe_u32");
            return field && field->x == high && field->y.bits == 0xe0010u &&
                   originalBuffer({w[0], high, count, flags});
        };
        return matches(product->x, product->y) || matches(product->y, product->x);
    }
    string maskedReason(const Operation& op, Value id) const {
        auto& f = std::get<ScalarAlu>(op.fields);
        unsigned k = std::ranges::find(op.writes, id, &Binding::value) - op.writes.begin();
        string constants;
        for (auto src : f.src) {
            auto word = scalarWordOf(op, src, k);
            if (word.bits) {
                if (!constants.empty()) {
                    constants += " and ";
                }
                constants += format("{:#x}", *word.bits);
            }
        }
        return format("masked or merged ({} with {})", op.machine.name(),
                      constants.empty() ? "computed values" : constants);
    }
    string changeReason(Term term) const {
        if (term.bits) {
            return "is a constant";
        }
        if (!term.source) {
            return "computed otherwise";
        }
        auto id = *term.source;
        if (joins.contains(id) || picks.contains(id)) {
            return "chosen by a select or a join";
        }
        if (!definitions.contains(id)) {
            return "is a program input";
        }
        const auto& op = *definitions.at(id);
        auto n = op.machine.name();
        if (n.starts_with("s_load_")) {
            return "comes from another load or place in it";
        }
        if (n.starts_with("s_add") || n.starts_with("s_sub")) {
            return "added to (s_add, s_sub...)";
        }
        static constexpr Name masks[] = {"s_and",  "s_or",  "s_xor", "s_nand",  "s_nor",
                                         "s_xnor", "s_bfi", "s_bfm", "s_bitset"};
        static constexpr Name scales[] = {"s_lsh", "s_ash", "s_mul", "s_bfe"};
        auto prefix = [&](Name prefixName) { return n.starts_with(prefixName); };
        if (std::ranges::any_of(masks, prefix)) {
            return maskedReason(op, id);
        }
        if (std::ranges::any_of(scales, prefix)) {
            return "shifted, multiplied or extracted (s_lshl, s_mul, s_bfe...)";
        }
        return "computed otherwise";
    }
    void checkChanged(const ResourceWords& words) const {
        for (unsigned k = 0; k < 4; ++k) {
            auto v = words[k].source;
            if (!v || !wordLoads.contains(*v)) {
                continue;
            }
            auto& writes = wordLoads.at(*v)->writes;
            auto at = std::ranges::find(writes, *v, &Binding::value) - writes.begin();
            if (at < k) {
                throw Error("a descriptor changed after loading: dword 0 comes from another load "
                            "or place in it");
            }
            auto start = size_t(at) - k;
            for (unsigned j = 0; j < 4; ++j) {
                if (start + j >= writes.size() || writes[start + j].value != words[j].source) {
                    throw Error(format("a descriptor changed after loading: dword {} {}", j,
                                       changeReason(words[j])));
                }
            }
            return;
        }
    }
    void foldStoreOffset(const Operation& op, BufferAccess& f) const {
        if (op.machine.name().starts_with("buffer_store_format_") &&
            scalarWordOf(op, f.soffset, 0).bits == 0) {
            f.soffset = {Operand::constant, 1, 128};
        }
    }
    BufferAccess bufferView(const Operation& op, BufferAccess f) const {
        foldStoreOffset(op, f);
        ResourceWords words;
        for (unsigned k = 0; k < 4; ++k) {
            words[k] = scalarWordOf(op, f.resource, k);
        }
        if (originalBuffer(words) || selection(words[0])) {
            return f;
        }
        auto high = other(words[1], "s_and_b32", 0xc000ffffu);
        if (high && (f.format >= 0 || !op.machine.name().contains("format"))) {
            bool unstrided = f.format < 0 && originalBuffer({words[0], high, words[2], words[3]});
            if (unstrided || madeRaw(words, high)) {
                if (f.idxen && f.offen) {
                    ++f.addr.value;
                }
                f.idxen = false;
                return f;
            }
        }
        checkChanged(words);
        return f;
    }
    uint32_t possibleBits(Term value, unsigned depth = 8) const {
        if (value.bits) {
            return *value.bits;
        }
        if (!depth) {
            return UINT32_MAX;
        }
        auto bits = [&](Term part) { return possibleBits(part, depth - 1); };
        if (auto pair = binary(value, "s_and_b32")) {
            return bits(pair->x) & bits(pair->y);
        }
        if (auto pair = binary(value, "s_or_b32")) {
            return bits(pair->x) | bits(pair->y);
        }
        if (auto pair = binary(value, "s_lshl_b32"); pair && pair->y.bits) {
            return bits(pair->x) << (*pair->y.bits & 31);
        }
        for (auto name : {"s_add_u32", "s_addc_u32"}) {
            if (auto pair = binary(value, name)) {
                auto max = uint64_t(bits(pair->x)) + bits(pair->y) + (Name(name) == "s_addc_u32");
                if (max >= UINT32_MAX) {
                    return UINT32_MAX;
                }
                return uint32_t((uint64_t{1} << std::bit_width(max)) - 1);
            }
        }
        return UINT32_MAX;
    }
    struct BuiltMemory {
        uint32_t control;
        bool swizzled;
    };
    std::optional<BuiltMemory> computedView(const Operation& op, Operand ref, const auto& bindings,
                                            const auto& choices) const {
        auto id = lookup(op.reads, reg(ref));
        if (bindings.contains(id) || choices.contains(id)) {
            return {};
        }
        auto control = scalarWordOf(op, ref, 3).bits;
        if (!control) {
            return {};
        }
        auto low = scalarWordOf(op, ref, 0);
        if (low.source && (wordLoads.contains(*low.source) || tableRoots.contains(*low.source))) {
            return {};
        }
        auto high = scalarWordOf(op, ref, 1);
        return BuiltMemory{*control, (possibleBits(high) >> 30) != 0};
    }
    static string builtView(Operand ref, BuiltMemory built, const auto& read) {
        auto word = [&](unsigned k) {
            auto field = ref;
            field.value += k;
            field.words = 1;
            return read(field);
        };
        return format("uint4({},{},{},{}u)", word(0), word(1), word(2), built.control);
    }
    static string viewLocation(const string& view, const string& offset, const string& index,
                               BuiltMemory built, unsigned k) {
        return format("viewAddress({},{}+{}ul,{},{})", view, offset, k * 4, index, built.swizzled);
    }
    static void viewWords(const BufferAccess& f, BuiltMemory built, auto&& read,
                          const auto& consume) {
        auto view = builtView(f.resource, built, read);
        auto addr = f.addr;
        auto index = f.idxen ? read(addr) : "0u";
        addr.value += f.idxen;
        auto offset =
            format("(ulong({})+{}u+{})", read(f.soffset), f.offset, f.offen ? read(addr) : "0u");
        for (unsigned k = 0; k < f.data.words; ++k) {
            consume(k, viewLocation(view, offset, index, built, k));
        }
    }
    static void scalarView(const ScalarLoad& f, BuiltMemory built, auto&& read,
                           const auto& consume) {
        auto view = builtView(f.base, built, read);
        auto offset = format("(ulong({})+{}ul)", read(f.soffset), uint64_t(int64_t(f.offset)));
        for (unsigned k = 0; k < f.data.words; ++k) {
            consume(k, viewLocation(view, offset, "0u", built, k));
        }
    }
    void selectOrigins(const Operation& op, const ScalarAlu& f, const auto& select) {
        noteSelection(op, f);
        for (auto output : op.writes) {
            auto it = picks.find(output.value);
            if (it == picks.end() || !it->second.set.source || !it->second.clear.source) {
                continue;
            }
            select(output.value, *it->second.set.source, *it->second.clear.source, it->second.test);
        }
    }
    // Like resource.rs::cancel_xor, bound expansion and cancel terms in
    // pairs. A real descriptor edit retains its own SSA identity.
    void foldXor(Value dest, Term a, Term b) {
        if (!a || !b) {
            return;
        }
        xors[dest] = {a, b};
        uint32_t mask = 0;
        std::vector<Term> work{a, b};
        std::unordered_set<Value> leaves;
        unsigned visits = 1;
        while (!work.empty()) {
            if (++visits > 64) {
                return;
            }
            auto part = work.back();
            work.pop_back();
            if (part.bits) {
                mask ^= *part.bits;
            } else if (auto found = xors.find(*part.source); found != xors.end()) {
                work.append_range(found->second);
            } else if (!leaves.erase(*part.source)) {
                leaves.insert(*part.source);
            }
        }
        if (leaves.empty()) {
            propagated[dest] = {mask, {}};
        } else if (leaves.size() == 1 && !mask) {
            propagated[dest] = {{}, *leaves.begin()};
        }
    }
    void identity(Value dest, Name n, Term x, Term y) {
        if (x.bits && !y.bits && (n == "s_or_b32" || n == "s_and_b32" || n == "s_xor_b32")) {
            std::swap(x, y);
        }
        if (n == "s_xor_b32") {
            return foldXor(dest, x, y);
        }
        if (!y.bits) {
            return;
        }
        if (n == "s_andn2_b32" || n == "s_orn2_b32") {
            n = n == "s_andn2_b32" ? "s_and_b32" : "s_or_b32";
            y.bits = ~*y.bits;
        }
        applyMask(dest, n, x, y.bits.value());
    }
    void applyMask(Value dest, Name n, Term x, uint32_t y) {
        if (n == "s_and_b32" && y == UINT32_MAX) {
            propagated[dest] = x;
        }
        if ((n == "s_or_b32" || n == "s_xor_b32") && y == 0) {
            propagated[dest] = x;
        }
        if (n == "s_and_b32" && y == 0) {
            propagated[dest] = {0u, {}};
        }
        if (n == "s_or_b32" && y == UINT32_MAX) {
            propagated[dest] = {UINT32_MAX, {}};
        }
    }
    void foldOperation(Value dest, Name n, Term x, Term y) {
        if (n == "s_mov_b32") {
            propagated[dest] = x;
            return;
        }
        if (n == "s_not_b32" && x.bits) {
            propagated[dest] = {~*x.bits, {}};
        }
        if (n == "s_brev_b32" && x.bits) {
            propagated[dest] = {__builtin_bitreverse32(*x.bits), {}};
        }
        if (x.bits && y.bits) {
            if (auto v = folded(n, *x.bits, *y.bits)) {
                propagated[dest] = {*v, {}};
            }
        } else {
            identity(dest, n, x, y);
        }
    }
    void foldBfm(const Operation& op, const ScalarAlu& f, Value id) {
        auto x = scalarWordOf(op, f.src[0], 0), y = scalarWordOf(op, f.src[1], 0);
        if (!x.bits || !y.bits) {
            return;
        }
        auto mask = f.dst.words == 2 ? 63u : 31u;
        uint64_t bits = ((1ull << (*x.bits & mask)) - 1) << (*y.bits & mask);
        propagated[id] = {uint32_t(bits), {}};
        if (mask == 63) {
            propagated[lookup(op.writes, reg(f.dst) + 1)] = {uint32_t(bits >> 32), {}};
        }
    }
    void foldWords(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        // VCC is also a legal temporary pair for a buffer descriptor.
        bool copyToVcc = n == "s_mov_b64" && f.dst.value == 106;
        if (!f.dst || f.dst.kind != Operand::scalar || (f.dst.value >= 106 && !copyToVcc)) {
            return;
        }
        auto id = lookup(op.writes, reg(f.dst));
        if (n == "s_movk_i32") {
            propagated[id] = {uint32_t(int16_t(f.immediate)), {}};
            return;
        }
        if (n == "s_bfm_b32" || n == "s_bfm_b64") {
            foldBfm(op, f, id);
            return;
        }
        if (f.dst.words == 2 && n.ends_with("_b64")) {
            string pair = string(n.substr(0, n.size() - 2)) + "32";
            for (unsigned k = 0; k < 2; ++k) {
                foldOperation(lookup(op.writes, reg(f.dst) + k), pair,
                              scalarWordOf(op, f.src[0], k), scalarWordOf(op, f.src[1], k));
            }
        } else if (f.dst.words == 1) {
            foldOperation(id, n, scalarWordOf(op, f.src[0], 0), scalarWordOf(op, f.src[1], 0));
        }
    }
    void copyInstruction(const Operation& op, unsigned laneMask) {
        if (auto f = std::get_if<ScalarAlu>(&op.fields)) {
            return foldWords(op, *f);
        }
        if (op.machine.name() != "v_readlane_b32") {
            return;
        }
        auto& f = std::get<VectorAlu>(op.fields);
        auto lane = immediateWord(f.src[1], 0).bits;
        if (!lane || f.src[0].kind != Operand::vector) {
            return;
        }
        auto word = laneOrigin(lookup(op.reads, reg(f.src[0])), *lane, laneMask);
        if (word) {
            propagated[lookup(op.writes, reg(f.dst))] = *word;
        }
    }
    // A skip over a restore of the original coverage inside WQM is taken
    // only by helper lanes. As in edge_taken, control flow still executes
    // normally; exclude that incoming value only from descriptor provenance.
    std::unordered_set<Value> descriptorWords;
    void noteDescriptor(const Operation& op, Operand ref) {
        if (!ref || ref.kind != Operand::scalar) {
            return;
        }
        for (auto r : op.reads) {
            if (r.reg >= ref.value && r.reg < ref.value + ref.words) {
                descriptorWords.insert(r.value);
            }
        }
    }
    struct LanePaths : LaneConditions {
        std::vector<Test> reach, branch;
        std::unordered_map<Value, Test> masks;
        std::unordered_map<const Operation*, size_t> blockOf;
        const RegisterValues& graph;
        Test flag(Value id) {
            auto [it, inserted] = masks.try_emplace(id);
            if (inserted) {
                it->second = fresh();
            }
            return it->second;
        }
        Test read(const Operation& op, unsigned r) {
            auto it = std::ranges::find(op.reads, r, &Binding::reg);
            return it == op.reads.end() ? fresh() : flag(it->value);
        }
        Test input(const Operation& op, Operand a, unsigned k) {
            if (a.kind == Operand::scalar && k < a.words) {
                return read(op, reg(a) + k);
            }
            auto bits = immediateWord(a, k).bits;
            return bits == 0u || bits == ~0u ? unsigned(bits == ~0u) : fresh();
        }
        Test scalarMask(const Operation& op, const ScalarAlu& f, Register r) {
            auto n = op.machine.name();
            if (r == condition) {
                return fresh();
            }
            bool exec = r >= 126;
            unsigned k = exec ? r - 126 : r - f.dst.value;
            auto x = input(op, f.src[0], k);
            if (n.contains("saveexec")) {
                auto active = read(op, 126 + k);
                return exec ? logic(n, active, x) : active;
            }
            if (n.contains("wrexec")) {
                return logic(n, x, read(op, 126 + k));
            }
            return logic(n, x, input(op, f.src[1], k));
        }
        void instruction(const Operation& op, size_t b) {
            blockOf[&op] = b;
            auto scalar = std::get_if<ScalarAlu>(&op.fields);
            auto compare = op.machine.name().starts_with("v_cmp");
            for (auto dst : op.writes) {
                if (dst.reg >= firstVector) {
                    continue;
                }
                if (scalar) {
                    masks[dst.value] = scalarMask(op, *scalar, dst.reg);
                } else if (compare) {
                    masks[dst.value] = both(read(op, 126 + (dst.reg & 1)), fresh());
                }
            }
        }
        Test taken(const Operation& op) {
            auto name = op.machine.name();
            if (name.ends_with("scc1")) {
                return read(op, condition);
            }
            if (name.ends_with("scc0")) {
                return invert(read(op, condition));
            }
            auto value = read(op, name.contains("exec") ? 126 : 106);
            return name.ends_with("nz") ? value : invert(value);
        }
        void edge(Known& known, size_t from, size_t to) const {
            auto& out = graph.flow.blocks[from];
            known.emplace_back(reach[from], true);
            if (out.exit == Block::branch && out.targets[0] != out.targets[1]) {
                known.emplace_back(branch[from], out.targets[0] == to);
            }
        }
        Test along(size_t from, size_t to) {
            auto& out = graph.flow.blocks[from];
            if (out.exit != Block::branch || out.targets[0] == out.targets[1]) {
                return reach[from];
            }
            auto test = branch[from];
            return both(reach[from], out.targets[0] == to ? test : invert(test));
        }
        void enter(size_t b) {
            auto& preds = graph.flow.blocks[b].predecessors;
            bool loop = std::ranges::any_of(preds, [&](auto q) { return reach[q] == ~0u; });
            auto live = unsigned(b == 0);
            for (auto q : preds) {
                if (reach[q] != ~0u) {
                    live = either(live, along(q, b));
                }
            }
            reach[b] = live;
            if (loop) {
                return;
            }
            for (auto& phi : graph.bodies[b].merges) {
                if (phi.result.reg >= firstVector) {
                    continue;
                }
                Test mask = 0;
                for (size_t k = 0; k < preds.size(); ++k) {
                    mask = either(mask, both(along(preds[k], b), flag(phi.arguments[k])));
                }
                masks[phi.result.value] = mask;
            }
        }
        explicit LanePaths(const RegisterValues& g)
            : reach(g.bodies.size(), ~0u), branch(g.bodies.size()), graph(g) {
            for (auto inputValue : g.inputs) {
                if (inputValue.reg == 126 || inputValue.reg == 127) {
                    masks[inputValue.value] = 1;
                }
            }
            for (auto b : g.flow.order) {
                enter(b);
                auto& ops = g.bodies[b].operations;
                for (auto& op : ops) {
                    instruction(op, b);
                }
                if (g.flow.blocks[b].exit == Block::branch) {
                    branch[b] = taken(ops.back());
                }
            }
        }
        void runs(const Operation& op, const Known& known) {
            auto skips = known;
            skips.emplace_back(reach.at(blockOf.at(&op)), true);
            skips.emplace_back(read(op, 126), false);
            if (meet(skips)) {
                throw Error("a per-lane descriptor written where some lanes may keep the old one");
            }
        }
    };
    std::optional<LanePaths> paths;
    using Known = LaneConditions::Known;
    // A skip edge carrying no live lane can contain arbitrary descriptor
    // values. Only propagate an origin when all feasible predecessors agree.
    void takeDescriptorEdges(const Merge& merge, const std::vector<size_t>& live) {
        if (live.empty() || live.size() == merge.arguments.size()) {
            return;
        }
        auto source = termOf(merge.arguments.at(live.front()));
        auto same = [&](size_t k) { return termOf(merge.arguments.at(k)) == source; };
        if (std::ranges::all_of(live, same)) {
            propagated.at(merge.result.value) = source;
        }
    }
    void takenDescriptors(const RegisterValues& graph) {
        auto descriptor = [&](const Merge& m) { return descriptorWords.contains(m.result.value); };
        for (auto b : graph.flow.order) {
            auto& phis = graph.bodies[b].merges;
            if (!std::ranges::any_of(phis, descriptor)) {
                continue;
            }
            if (!paths) {
                paths.emplace(graph);
            }
            auto& preds = graph.flow.blocks[b].predecessors;
            std::vector<size_t> live;
            for (size_t k = 0; k < preds.size(); ++k) {
                Known edge;
                paths->edge(edge, preds[k], b);
                if (paths->possible(std::move(edge))) {
                    live.push_back(k);
                }
            }
            for (auto& phi : phis) {
                if (descriptor(phi)) {
                    takeDescriptorEdges(phi, live);
                }
            }
        }
    }
    void copyJoin(const Merge& merge, bool pinning) {
        auto id = merge.result.value;
        auto& old = propagated[id];
        Term self{{}, id};
        if (pinning && old == self) {
            return;
        }
        Term result;
        for (auto v : merge.arguments) {
            auto t = termOf(v);
            if (!t || t == self) {
                continue;
            }
            if (result && result != t) {
                result = self;
                break;
            }
            result = t;
        }
        if (!result) {
            return;
        }
        old = pinning && old && old != result ? self : result;
    }
    void copyBody(const Body& body, bool pinning, unsigned laneMask) {
        for (auto& phi : body.merges) {
            copyJoin(phi, pinning);
        }
        for (auto& op : body.operations) {
            for (auto w : op.writes) {
                propagated[w.value] = {{}, w.value};
            }
            copyInstruction(op, laneMask);
        }
    }
    void publishCopies() {
        for (Value id = 0; id < propagated.size(); ++id) {
            auto term = propagated[id];
            if (term.bits) {
                literals[id] = *term.bits;
            }
            if (term.source && *term.source != id) {
                aliases[id] = *term.source;
            }
        }
        propagated.clear();
        xors.clear();
    }
    // The optimistic meet is needed for restore -> spill backedges. As in
    // resource.rs, pin a merge which still oscillates after 64 sweeps to
    // itself. This loses a copy, never invents a descriptor origin.
    // Numbering precedes trivial-merge elimination, so surviving SSA ids
    // need not be dense. Size by the greatest id, not the number of writes.
    size_t collectDefinitions(const RegisterValues& graph) {
        size_t count = 0;
        auto include = [&](Binding b) { count = std::max(count, size_t(b.value) + 1); };
        std::ranges::for_each(graph.inputs, include);
        for (auto& body : graph.bodies) {
            for (auto& merge : body.merges) {
                include(merge.result);
            }
            for (auto& op : body.operations) {
                for (auto out : op.writes) {
                    include(out);
                    definitions[out.value] = &op;
                }
                if (op.machine.name() == "v_writelane_b32") {
                    saveLane(op, std::get<VectorAlu>(op.fields));
                }
            }
        }
        return count;
    }
    void propagateCopies(const RegisterValues& graph) {
        auto count = collectDefinitions(graph);
        propagated.resize(count);
        for (auto b : graph.inputs) {
            propagated.at(b.value) = {{}, b.value};
        }
        std::vector<Term> previous;
        for (size_t round = 0; round < 64 + 2 * count + 2; ++round) {
            previous = propagated;
            for (auto block : graph.flow.order) {
                copyBody(graph.bodies[block], round >= 64, graph.wave64 ? 63u : 31u);
            }
            if (previous == propagated || joins.empty()) {
                takenDescriptors(graph);
                return publishCopies();
            }
        }
        throw Error("copies that do not settle");
    }
    void copyOrigins(const Operation& op, auto&... maps) const {
        for (auto w : op.writes) {
            if (auto src = aliases.find(w.value); src != aliases.end()) {
                inherit(w.value, src->second, maps...);
            }
        }
    }
    static bool readsWord(const Operation& op, Register r) {
        if (std::holds_alternative<ImageAccess>(op.fields)) {
            return false;
        }
        if (auto* load = std::get_if<ScalarLoad>(&op.fields)) {
            return load->soffset.kind == Operand::scalar && r == load->soffset.value;
        }
        if (auto* buffer = std::get_if<BufferAccess>(&op.fields)) {
            return buffer->soffset.kind == Operand::scalar && r == buffer->soffset.value;
        }
        return true;
    }
    void copyJoinOrigin(const Merge& phi, auto&... maps) const {
        auto id = phi.result.value;
        if (aliases.contains(id)) {
            inherit(id, aliases.at(id), maps...);
        }
    }
    bool lockWideImages = false;
    void inspectWords(const Operation& op) {
        if (auto img = std::get_if<ImageAccess>(&op.fields)) {
            auto n = op.machine.name();
            if (n.starts_with("image_atomic_") && wideImage(n, *img)) {
                lockWideImages |= img->cache.glc || useAtomicLocks();
            }
            noteDescriptor(op, img->resource);
            noteDescriptor(op, img->sampler);
        } else if (auto buf = std::get_if<BufferAccess>(&op.fields)) {
            noteDescriptor(op, buf->resource);
        } else if (auto load = std::get_if<ScalarLoad>(&op.fields)) {
            noteDescriptor(op, load->base);
        }
        for (auto src : op.reads) {
            bool relative = src.reg == 124 && !op.machine.name().starts_with("v_interp_");
            if (relative || (src.reg < 106 && readsWord(op, src.reg))) {
                wordReads.insert(src.value);
            }
        }
    }
    void trackWords(const RegisterValues& graph) {
        for (auto& block : graph.bodies) {
            for (auto& phi : block.merges) {
                joins[phi.result.value] = &phi;
            }
            for (auto& op : block.operations) {
                inspectWords(op);
            }
        }
        propagateCopies(graph);
        std::vector<Value> work(wordReads.begin(), wordReads.end());
        while (!work.empty()) {
            auto id = work.back();
            work.pop_back();
            if (!joins.contains(id)) {
                continue;
            }
            for (auto arg : joins.at(id)->arguments) {
                if (wordReads.insert(arg).second) {
                    work.push_back(arg);
                }
            }
        }
    }
    // Descriptor reads reserve the same slot as a sampled 2D view. A real
    // access wins in either order; other dimensions keep their own slots.
    static unsigned bindImage(std::vector<ImageBinding>& images, const ImageBinding& image,
                              size_t limit = SIZE_MAX) {
        auto sameView = [&](ImageBinding prior) {
            prior.metadataOnly = image.metadataOnly;
            prior.byteOr = image.byteOr;
            return prior == image;
        };
        auto it = std::ranges::find_if(images, sameView);
        if (it != images.end()) {
            it->metadataOnly &= image.metadataOnly;
            it->byteOr &= image.byteOr;
            return it - images.begin();
        }
        if (images.size() >= limit) {
            throw Error("Metal image limit");
        }
        images.push_back(image);
        return images.size() - 1;
    }
    // Metadata and controls are separate uint4 arrays for both direct and
    // indexed views. A dynamic slot outside the heap resolves to the same
    // null record as its GPU resource ID.
    struct ImageInfo {
        string words, control;
        string metadata(unsigned word) const {
            if (word == 4) {
                return control + ".z";
            }
            if (word == 5) {
                return format(
                    "(0x400000u|(({0}.w>>20u)&1u)|(((({0}.w>>16u)-({0}.w>>12u))&15u)<<4u))", words);
            }
            if (word == 3) {
                return format("({}.w&~0x100000u)", words);
            }
            if (word >= 4) {
                return "0u";
            }
            return format("{}[{}]", words, word);
        }
        string level(const string& lod) const {
            if (control.empty()) {
                return lod;
            }
            return format("max({},float({}.x)*(1.f/256.f))", lod, control);
        }
        string uav() const {
            return format("(({}.w&0x100000u)!=0u)", words);
        }
        string volumeWord() const {
            return format("({}?{}.x:0u)", uav(), control);
        }
    };
    static ImageInfo viewInfo(MetalProgram& result, unsigned tex, const string& slot = {}) {
        if (slot.empty()) {
            result.imageWords = true;
            return {format("imageWords[{}]", tex), format("imageWords[viewCount+{}u]", tex)};
        }
        return {heapWords("textureHeap", slot), heapWords("textureHeap", slot, 'z')};
    }
    std::optional<uint32_t> sampleImmediate(const Operation& op, Operand src) const {
        if (src.kind != Operand::vector) {
            return scalarWordOf(op, src, 0).bits;
        }
        auto id = lookup(op.reads, reg(src));
        if (literals.contains(id)) {
            return literals.at(id);
        }
        if (!definitions.contains(id)) {
            return {};
        }
        auto& move = *definitions.at(id);
        if (move.machine.name() != "v_mov_b32") {
            return {};
        }
        return scalarWordOf(move, std::get<VectorAlu>(move.fields).src[0], 0).bits;
    }
    string sampleOffset(const Operation& op, const ImageAccess& f) const {
        if (!op.machine.name().ends_with("_o")) {
            return {};
        }
        if (f.dim == 3) {
            throw Error("a cube sample with texel offsets");
        }
        auto word = sampleImmediate(op, SampleAddress{f, 0}.word(0));
        if (!word) {
            throw Error("a sample offset that is not constant");
        }
        std::array<int, 3> offset{};
        unsigned width = singleAxis(f.dim) ? 1 : f.dim == 2 ? 3 : 2;
        for (unsigned k = 0; k < width; ++k) {
            int x = int(((*word >> (k * 8)) & 63u) ^ 32u) - 32;
            if (x < -8 || x > 7) {
                throw Error("a sample offset past -8..7");
            }
            offset[k] = x;
        }
        if (width == 3) {
            return format(",int3({},{},{})", offset[0], offset[1], offset[2]);
        }
        return format(",int2({},{})", offset[0], offset[1]);
    }
    string compareDepth(const Operation& op, const ImageAccess& f, const string& tex,
                        const string& smp, unsigned kind, const auto& read) const {
        if (f.a16 || !std::has_single_bit(f.dmask) || kind == 2) {
            throw Error("depth comparison mode");
        }
        auto n = op.machine.name();
        auto address = SampleAddress{f, firstCoord(n, f)};
        auto reference = real(read(address.word(address.start - 1)));
        if (gathers(n)) {
            if (f.dmask != 1) {
                throw Error("a comparison gather of a non-red channel");
            }
            auto args = gatherCoords(address, tex, kind, n.ends_with("_o"), read);
            return format("{}.gather_compare({},{},{})", tex, smp, args, reference);
        }
        auto args = address.spatial(kind, tex, false, read);
        auto level = sampleBase(n).ends_with("_lz") ? ",level(0.0f)" : "";
        return format("float4({}.sample_compare({},{},{}{}{}))", tex, smp, args, reference, level,
                      sampleOffset(op, f));
    }
    static bool explicitLevel(Name n) {
        n = sampleBase(n);
        return n == "image_sample_lz" || n == "image_sample_l";
    }
    static std::array<string, 4> viewShape(const ImageInfo& info, unsigned tex, unsigned kind,
                                           const string& mip) {
        auto shape = imageShape(format("tex{}", tex), kind, mip);
        shape[3] = format("({}?1u:{})", info.uav(), shape[3]);
        if (kind == 2 && nativeOptions().volume) {
            shape[2] = format("volumeBounds({},{}).y", info.volumeWord(), shape[2]);
        }
        return shape;
    }
    static bool volumeAccess(const ImageAccess& f) {
        return f.dim == 2 && nativeOptions().volume;
    }
    static string heapWords(Name table, const string& slot, char field = 'y') {
        return format("reinterpret_cast<device const "
                      "uint4*>({0})[({0}->header.{2}>>4u)+min({1},{0}->header.x)]",
                      table, slot, field);
    }
    bool samplerData(const Operation& op, const ScalarLoad& f, MetalProgram& result,
                     const auto& write) {
        auto base = lookup(op.writes, reg(f.data));
        if (!std::ranges::any_of(op.writes,
                                 [&](Binding b) { return wordReads.contains(b.value); })) {
            return false;
        }
        result.samplerWords = result.heapSamplers = true;
        auto record = heapWords("samplerHeap", samplerSlots.at(base));
        for (unsigned k = 0; k < 4; ++k) {
            write(k, format("{}[{}]", record, k));
        }
        return true;
    }
    std::unordered_map<Value, string> samplerSlots;
    void samplerLoad(const Operation& op, const ScalarLoad& f, const string& offset) {
        if (f.data.words != 4 || f.offset < 0) {
            throw Error("sampler descriptor size");
        }
        auto id = lookup(op.writes, reg(f.data));
        samplerSlots[id] = format("(({}+{}u)>>4u)", offset, f.offset);
        if (auto ix = uniformIndex(op, f.soffset)) {
            dynamicSamplers[id] = {unsigned(f.offset), std::move(*ix)};
        }
    }
    std::unordered_set<unsigned> issuedSamplers;
    unsigned imageSampler(const Operation& op, const ImageAccess& f, MetalProgram& result,
                          const std::unordered_map<Value, uint32_t>& knownWords, string& lines) {
        auto id = lookup(op.reads, reg(f.sampler));
        auto slot = samplerSlots.find(id);
        if (slot == samplerSlots.end() || dynamicSamplers.contains(id)) {
            return sampler(result, knownWords, op, f.sampler);
        }
        if (comparisonSample(op.machine.name())) {
            throw Error("indexed comparison sampler");
        }
        result.heapSamplers = true;
        auto number = 16u + op.machine.offset;
        // The same lookup can be used by both arms of a descriptor choice.
        if (issuedSamplers.insert(number).second) {
            lines +=
                format("auto smp{}=samplerHeap->entries[min({},samplerHeap->header.x)].value;\n",
                       number, slot->second);
        }
        return number;
    }
    unsigned sampler(MetalProgram& result, const std::unordered_map<Value, uint32_t>& knownWords,
                     const Operation& op, Operand src) {
        auto firstId = lookup(op.reads, reg(src));
        if (dynamicSamplers.contains(firstId)) {
            auto& usedSamplers = result.samplerIndices;
            auto index = dynamicSamplers.at(firstId);
            bool compare = comparisonSample(op.machine.name());
            for (size_t i = 0; i < usedSamplers.size(); i++) {
                if (usedSamplers[i] == index && comparisonSlot(result, 15 - i) == compare) {
                    return 15 - i;
                }
            }
            if (usedSamplers.size() + result.samplers.size() >= 16) {
                throw Error("Metal sampler limit");
            }
            if (compare) {
                result.comparisonSamplers |= 1u << (15 - usedSamplers.size());
            }
            usedSamplers.push_back(index);
            return 16 - usedSamplers.size();
        }
        return staticSampler(result, knownWords, op, src);
    }
};
// A giant switch makes every block look like a possible successor of every
// other block. In particular, thousands of pixel temporaries then appear to
// cross the same loop latch. Keep the real edges: forward jumps skip guarded
// blocks, and only a jump to a loop header repeats that interval.
struct BlockLoops {
    std::vector<size_t> layout, tail, starts, position;
    std::vector<string> guards;
    explicit operator bool() const {
        return !tail.empty();
    }
    // Split entries are appended after the original blocks. Sorting by ID
    // alone turns their jumps back into the body into enormous false loops.
    // Reverse postorder identifies real back edges in the reducible graph.
    // Among ready blocks prefer the earliest ID to keep loop bodies local.
    void orderBlocks(const ControlFlow& flow) {
        std::vector<size_t> rank(flow.blocks.size()), pending(flow.blocks.size());
        for (size_t i = 0; i < flow.order.size(); ++i) {
            rank[flow.order[i]] = i;
        }
        std::set<size_t> ready;
        for (auto block : flow.order) {
            if (!pending[block]) {
                ready.insert(block);
            }
            for (auto target : flow.blocks[block].successors()) {
                pending[target] += rank[target] > rank[block];
            }
        }
        while (!ready.empty()) {
            auto block = *ready.begin();
            ready.erase(ready.begin());
            layout.push_back(block);
            for (auto target : flow.blocks[block].successors()) {
                if (rank[target] > rank[block] && --pending[target] == 0) {
                    ready.insert(target);
                }
            }
        }
    }
    void findLoops(const ControlFlow& flow) {
        orderBlocks(flow);
        tail.resize(layout.size());
        position.resize(layout.size());
        for (size_t i = 0; i < layout.size(); ++i) {
            position[layout[i]] = i;
        }
        for (size_t i = 0; i < layout.size(); ++i) {
            for (auto target : flow.blocks[layout[i]].successors()) {
                if (position[target] <= i) {
                    tail[position[target]] = i + 1;
                }
            }
        }
        // If two backward edges cross, enclose the later loop in the earlier
        // one. A jump to the outer header skips the remaining inner guards.
        for (size_t i = tail.size(); i-- > 0;) {
            for (size_t j = i + 1; j < tail[i]; ++j) {
                tail[i] = std::max(tail[i], tail[j]);
            }
        }
    }
    string begin(size_t pc, size_t offset) {
        if (tail.empty()) {
            return format("case {}u:{{\n", pc);
        }
        starts.push_back(offset);
        return guards.empty() ? format("if(pc=={}u){{\n", pc) : "{\n";
    }
    void inserted(size_t at, size_t count) {
        for (auto& start : starts) {
            if (start > at) {
                start += count;
            }
        }
    }
    // Plan the control text between bodies before lowering any instructions.
    // A rejected plan can then keep the original switch, including its exits.
    struct GuardPlan {
        using Pending = std::set<size_t>;
        struct Step {
            enum Kind { guard, body, repeat } kind;
            size_t block, jump;
        };
        const BlockLoops& plan;
        const ControlFlow& flow;
        std::vector<Step> steps;
        std::vector<size_t> after;
        std::vector<string> gaps{1};
        GuardPlan(const BlockLoops& p, const ControlFlow& f) : plan(p), flow(f) {}

        // Pending contains positions in layout, never guest PC values. A
        // backward target stays pending until its matching loop closes.
        bool blockAt(size_t i, Pending& pending) {
            size_t pc = plan.layout[i];
            if (i != after.size()) {
                return false;
            }
            gaps.emplace_back();
            steps.push_back({Step::body, i, 0});
            after.push_back(steps.size());
            pending.clear();
            for (auto target : flow.blocks[pc].successors()) {
                pending.insert(plan.position[target]);
            }
            return true;
        }
        bool guard(size_t i, size_t limit, unsigned depth, Pending& pending) {
            if (plan.tail[i] > limit) {
                return false;
            }
            size_t at = steps.size();
            steps.push_back({Step::guard, i, 0});
            gaps.back() += format("if(pc=={}u){{\n", plan.layout[i]);
            Pending taken{i};
            if (!range(i, limit, depth + 1, false, taken)) {
                return false;
            }
            gaps.back() += "}\n";
            steps[at].jump = steps.size();
            pending.erase(i);
            pending.merge(taken);
            return true;
        }
        bool loop(size_t i, unsigned depth, Pending& pending) {
            size_t at = steps.size();
            gaps.back() += "do{\n";
            if (!range(i, plan.tail[i], depth + 1, true, pending)) {
                return false;
            }
            gaps.back() += format("}}while(pc=={}u);\n", plan.layout[i]);
            steps.push_back({Step::repeat, i, at});
            pending.erase(i);
            return true;
        }
        bool advance(size_t& i, size_t end, unsigned depth, bool insideHead, Pending& pending) {
            if (pending.size() > 1) {
                auto next = pending.upper_bound(i);
                size_t limit = next == pending.end() ? end : std::min(end, *next);
                if (!guard(i, limit, depth, pending)) {
                    return false;
                }
                i = limit;
            } else if (plan.tail[i] && !insideHead) {
                if (!loop(i, depth, pending)) {
                    return false;
                }
                i = plan.tail[i];
            } else {
                return blockAt(i++, pending);
            }
            return true;
        }
        bool range(size_t i, size_t end, unsigned depth, bool insideHead, Pending& pending) {
            if (depth > 32) {
                return false;
            }
            while (i < end) {
                if (!pending.contains(i) || plan.tail[i] > end ||
                    !advance(i, end, depth, insideHead, pending)) {
                    return false;
                }
                insideHead = false;
            }
            return true;
        }
        // Between bodies the PC is fixed. Follow the emitted control steps
        // for each possible successor, independent of the branch predicate.
        bool reaches(size_t at, size_t target) const {
            for (unsigned hops = 0; hops <= 64 && at < steps.size(); ++hops) {
                auto [kind, block, jump] = steps[at];
                if (kind == Step::body) {
                    return block == target;
                }
                bool branch = kind == Step::repeat ? block == target : block != target;
                at = branch ? jump : at + 1;
            }
            return at == steps.size() && target == plan.layout.size();
        }
        // Unlike a compute return, pc=~0u falls through to a shared pixel
        // epilogue. No other body may run between that exit and the epilogue.
        bool singleFinalExit() const {
            return flow.blocks[plan.layout.back()].exit == Block::end &&
                   std::ranges::count(flow.blocks, Block::end, &Block::exit) == 1 &&
                   reaches(after.back(), plan.layout.size());
        }
        bool build() {
            Pending pending{0};
            if (!range(0, plan.layout.size(), 0, false, pending) || !pending.empty() ||
                after.size() != plan.layout.size() || !reaches(0, plan.position[0])) {
                return false;
            }
            for (auto pc : plan.layout) {
                for (auto target : flow.blocks[pc].successors()) {
                    if (!reaches(after[plan.position[pc]], plan.position[target])) {
                        return false;
                    }
                }
            }
            return true;
        }
    };
    void plan(const ControlFlow& flow, Program::Stage stage,
              PixelFlow mode = PixelFlow::configured) {
        bool pixel = stage == Program::ps;
        // A medium single-wave compute kernel can spend most of its time
        // returning to a register-heavy switch. Only replace that switch if
        // GuardPlan verifies every successor, including loop back edges.
        bool useSwitch = flow.blocks.size() < 512;
        bool selected = mode == PixelFlow::configured ? nativeOptions().reducePixelGuards
                                                      : mode == PixelFlow::reduced;
        bool reduce = pixel ? selected && flow.blocks.size() >= 128
                            : useSwitch || nativeOptions().reduceGuards;
        if (useSwitch && !reduce) {
            return;
        }
        findLoops(flow);
        if (reduce) {
            GuardPlan candidate(*this, flow);
            if (candidate.build() && (!pixel || candidate.singleFinalExit())) {
                guards = std::move(candidate.gaps);
            } else if (useSwitch) {
                *this = {};
            }
        }
    }
    // Lower in dominance order so descriptor and phi inference is unchanged.
    // Reorder only the final text. PC and predecessor IDs stay unchanged.
    string arrange(const ControlFlow& flow, Name text) const {
        std::vector<Name> bodies(tail.size());
        for (size_t i = 0; i < starts.size(); ++i) {
            size_t end = i + 1 == starts.size() ? text.size() : starts[i + 1];
            bodies[flow.order[i]] = text.substr(starts[i], end - starts[i]);
        }
        string result(text.substr(0, starts.front()));
        if (!guards.empty()) {
            for (size_t i = 0; i < layout.size(); ++i) {
                result += guards[i];
                result += bodies[layout[i]];
            }
            result += guards.back();
            return result;
        }
        std::vector<size_t> open;
        for (size_t i = 0; i < bodies.size(); ++i) {
            if (tail[i]) {
                result += "do{\n";
                open.push_back(i);
            }
            result += bodies[layout[i]];
            while (!open.empty() && tail[open.back()] == i + 1) {
                result += format("}}while(pc=={}u);\n", layout[open.back()]);
                open.pop_back();
            }
        }
        return result;
    }
};
// VS and mesh parameters use the same console layout. A packed dword
// contains two signature channels; an unpacked dword has only a low half.
void halfExports(const Export& f, const ParameterOutput& out, auto&& write) {
    bool packed = out.flags & 2;
    if (out.row >= 32 || (packed && out.halves == HalfSlots{})) {
        throw Error("missing packed output signature");
    }
    for (unsigned h = 0; h < 8; h++) {
        auto input = f.src[h / 2];
        unsigned slot = packed ? out.halves[h] : (h % 2 ? 0 : 1 + 4 * out.row + h / 2);
        if (input && slot) {
            write((slot - 1) / 4, (slot - 1) % 4, input, h % 2);
        }
    }
}
struct Emitter : DescriptorIndices {
    BlockLoops loops;
    PixelFlow pixelFlow = PixelFlow::configured;
    Program::Stage stage;
    const RegisterValues& values;
    MetalProgram result{};
    Bytes stageCode{};
    std::optional<uint32_t> frameSecondsAt;
    string lines, declarations;
    uint8_t position = 0;
    uint32_t flat = 0;
    std::span<const RootParameter> roots;
    std::unordered_map<Value, Register> inputs;
    Emitter(Program::Stage kind, const RegisterValues& graph, std::span<const RootParameter> params)
        : stage(kind), values(graph), roots(params) {}
    std::unordered_map<Register, string> hostInputs;
    unsigned initializedScalars = 128;
    void primitiveMask() {
        unsigned user = 0;
        for (auto& param : roots) {
            user = std::max(user, param.user + param.words);
        }
        initializedScalars = std::clamp(user, 8u, 104u) + 2;
        // In the native PS ABI the first system SGPR is the primitive
        // mask. Metal rasterization supplies interpolation without it.
        if (!roots.empty()) {
            hostInputs[initializedScalars - 2] = "0u";
        }
        auto possible = [&](Binding b) { return b.reg >= user && b.reg <= 104; };
        if (std::ranges::none_of(values.inputs, possible)) {
            return;
        }
        InterpolationMask mask(values);
        std::optional<Register> candidate;
        for (auto b : values.inputs) {
            if (!possible(b) || !mask.only(b)) {
                continue;
            }
            if (candidate) {
                return;
            }
            candidate = b.reg;
        }
        if (candidate) {
            hostInputs.erase(initializedScalars - 2);
            initializedScalars = *candidate + 2;
            hostInputs[*candidate] = "0u";
        }
    }
    void pixelInputs(uint32_t address) {
        primitiveMask();
        constexpr unsigned counts[] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        Register r = firstVector;
        for (unsigned bit = 0; bit < std::size(counts); bit++) {
            if (!((address >> bit) & 1)) {
                continue;
            }
            if (bit >= 8 && bit <= 11) {
                hostInputs[r] = bits(format("in.position[{}]", bit - 8));
            }
            if (bit == 12) {
                hostInputs[r] = "as_type<uint>(front?1.0f:-1.0f)";
            }
            if (bit == 15) {
                hostInputs[r] = "as_type<uint>(ushort2(in.position.xy))";
            }
            r += counts[bit];
        }
    }
    string input(Register r) const {
        if (hostInputs.contains(r)) {
            return hostInputs.at(r);
        }
        for (auto& p : result.constants) {
            if (r >= p.user && unsigned(r - p.user) < p.words) {
                return format("roots[{}]", r);
            }
        }
        if (stage == Program::vs) {
            if (r == 2) {
                return "0u";
            }
            if (r == firstVector) {
                return "vertexId";
            }
            if (r == firstVector + 3) {
                return "instanceId";
            }
        }
        // lower.rs::inputs: a VGPR with no stage input is undefined on
        // entry, including edges which skip its first predicated write.
        if (r == 125 || r >= firstVector || undefinedScalar(r, initializedScalars, values.wave64)) {
            return "0u";
        }
        throw Error(format("unbound stage input {}", r));
    }
    string read(const Operation& op, Operand arg) const {
        if (arg.kind == Operand::literal) {
            return format("{}u", arg.value);
        }
        if (arg.kind == Operand::constant) {
            if (arg.value == 253) {
                return fromValue(lookup(op.reads, condition));
            }
            return constant(arg.value);
        }
        if (arg.kind == Operand::scalar && arg.value == 125) {
            return "0u";
        }
        return fromValue(lookup(op.reads, reg(arg)));
    }
    string fromValue(Value id) const {
        if (partial.contains(id)) {
            throw Error("partial interpolation read");
        }
        if (predicates.contains(id) || coverage.contains(id)) {
            return maskNumber(id);
        }
        if (tableRoots.contains(termOf(id).source.value_or(UINT32_MAX))) {
            return "0u";
        }
        auto it = inputs.find(id);
        if (it != inputs.end()) {
            return input(it->second);
        }
        if (pointers.contains(id) && !numericWords.contains(id)) {
            throw Error("descriptor pointer used as data");
        }
        return name(id);
    }
    bool conditionalAccess = false;
    std::unordered_set<Value> conditionalOutputs;
    void define(Value id, const string& expr) {
        if (values.bodies.size() == 1 && !conditionalAccess) {
            lines += "uint ";
        } else if (!conditionalAccess || conditionalOutputs.insert(id).second) {
            declarations += format("uint {};\n", name(id));
        }
        lines += format("{}={};\n", name(id), expr);
    }
    struct Counter {
        Value first, end;
    };
    std::unordered_map<Value, Counter> counters;
    std::unordered_map<Value, Value> limits, increments;
    std::unordered_map<Value, Value> copies;
    bool advances(Value arg, Value counter, unsigned remaining = 6) const {
        if (arg == counter) {
            return true;
        }
        if (!remaining) {
            return false;
        }
        if (copies.contains(arg)) {
            return advances(copies.at(arg), counter, remaining - 1);
        }
        if (increments.contains(arg)) {
            return advances(increments.at(arg), counter, remaining - 1);
        }
        if (!joins.contains(arg)) {
            return false;
        }
        return std::ranges::all_of(joins.at(arg)->arguments,
                                   [&](Value v) { return advances(v, counter, remaining - 1); });
    }
    void vectorCounter(const Operation& op, const VectorAlu& f) {
        auto n = op.machine.name();
        if (f.mode != VectorAlu::plain || f.neg || f.absolute || f.clamp || op.writes.empty()) {
            return;
        }
        unsigned src = 0;
        bool increment = n == "v_add_nc_u32";
        if (increment) {
            src = literalMask(f.src[0]) == 1u ? 1 : 0;
            if (literalMask(f.src[1 - src]) != 1u) {
                return;
            }
        } else if (n != "v_readfirstlane_b32" && n != "v_mov_b32") {
            return;
        }
        Operand a = f.src[src];
        if (a.kind != Operand::vector && (a.kind != Operand::scalar || a.value == 125)) {
            return;
        }
        auto& table = increment ? increments : copies;
        table[lookup(op.writes, reg(f.dst))] = lookup(op.reads, reg(a));
    }
    void inspectCounter(const Operation& op) {
        if (auto* f = std::get_if<VectorAlu>(&op.fields)) {
            return vectorCounter(op, *f);
        }
        auto n = op.machine.name();
        bool compare = n == "s_cmp_lt_u32" || n == "s_cmp_ge_u32";
        if (!compare && n != "s_add_u32" && n != "s_add_i32" && n != "s_mov_b32") {
            return;
        }
        auto& f = std::get<ScalarAlu>(op.fields);
        if (f.src[0].kind != Operand::scalar || f.src[0].value == 125) {
            return;
        }
        auto x = lookup(op.reads, reg(f.src[0]));
        if (compare) {
            if (f.src[1].kind == Operand::scalar && f.src[1].value != 125) {
                limits[x] = lookup(op.reads, reg(f.src[1]));
                checks[lookup(op.writes, condition)] = {x, limits.at(x), n == "s_cmp_ge_u32"};
            }
        } else if (n == "s_mov_b32" && !op.writes.empty()) {
            copies[op.writes.front().value] = x;
        } else if (literalMask(f.src[1]) == 1u && f.dst.value != 125) {
            increments[lookup(op.writes, reg(f.dst))] = x;
        }
    }
    Value copySource(Value x) const {
        while (copies.contains(x)) {
            x = copies.at(x);
        }
        return x;
    }
    void loopCounter(const Merge& phi) {
        if (phi.arguments.size() != 2 || phi.result.reg >= 106) {
            return;
        }
        auto x = copySource(phi.arguments[0]), y = copySource(phi.arguments[1]);
        if (increments.contains(x) || !limits.contains(x)) {
            std::swap(x, y);
        }
        if (!limits.contains(x) || !increments.contains(y) ||
            !advances(increments.at(y), phi.result.value)) {
            return;
        }
        counters[phi.result.value] = {x, limits.at(x)};
        indices[phi.result.value] = {129 + phi.result.value};
    }
    std::unordered_set<Value> scalarLoads;
    void recordScalarLoads(const Operation& op) {
        if (std::holds_alternative<ScalarLoad>(op.fields) &&
            op.machine.name().starts_with("s_buffer_load_dword")) {
            for (auto out : op.writes) {
                scalarLoads.insert(out.value);
            }
        }
    }
    void loopCounters() {
        for (auto& block : values.bodies) {
            for (auto& phi : block.merges) {
                joins[phi.result.value] = &phi;
            }
        }
        for (auto& block : values.bodies) {
            for (auto& op : block.operations) {
                inspectCounter(op);
                recordScalarLoads(op);
            }
        }
        for (auto& block : values.bodies) {
            for (auto& phi : block.merges) {
                loopCounter(phi);
            }
        }
    }
    void carrySamplers(const Body& body, size_t index) {
        string commit;
        for (auto& phi : body.merges) {
            auto id = phi.result.value, src = phi.arguments.at(index);
            if (!laneSamplers.contains(src) && !laneSamplers.contains(id)) {
                continue;
            }
            auto name = format("selectedSampler{}", id);
            if (laneSamplers.emplace(id, name).second) {
                declarations += "uint " + name + "=~0u;\n";
            }
            auto slot = laneSamplers.contains(src) ? laneSamplers.at(src) : "~0u";
            lines += format("uint samplerEdge{}={};\n", id, slot);
            commit += format("{}=samplerEdge{};\n", name, id);
        }
        lines += commit;
    }
    void transition(size_t from, size_t to) {
        auto& pred = values.flow.blocks.at(to).predecessors;
        auto it = std::ranges::find(pred, from);
        if (it == pred.end()) {
            throw Error("missing branch predecessor");
        }
        size_t index = it - pred.begin();
        carrySamplers(values.bodies.at(to), index);
        // Read all sources first: two loop-carried values may exchange registers.
        for (auto& phi : values.bodies.at(to).merges) {
            auto v = phi.arguments.at(index);
            // A scalar register may contain a saved predicate on the bypass
            // path and a buffer word on another. Keep the join numeric, and
            // materialize the predicate bits only on the edge that owns them.
            if (phi.result.reg < 106 && laneMask(v) &&
                std::ranges::any_of(
                    phi.arguments, [&](auto id) { return scalarLoads.contains(id); })) {
                lines += format("uint edge{}={};\n", phi.result.value, maskNumber(v));
                continue;
            }
            lines +=
                format("uint edge{}={};\n", phi.result.value, descriptorEdge(phi.result.value, v));
            if (laneMask(v)) {
                predicates[phi.result.value] = "(" + name(phi.result.value) + "!=0u)";
                if (maskHigh.contains(v)) {
                    maskHigh.insert(phi.result.value);
                }
            }
        }
        for (auto& phi : values.bodies.at(to).merges) {
            lines += format("t{0}=edge{0};\n", phi.result.value);
        }
        lines += format("pc={}u;{}\n", to, loops ? "" : "continue;");
    }
    string branchTest(const Operation& op) const {
        Name m = op.machine.name();
        if (m == "s_cbranch_scc0" || m == "s_cbranch_scc1") {
            return fromValue(lookup(op.reads, condition)) +
                   (m == "s_cbranch_scc0" ? "==0u" : "!=0u");
        }
        bool vcc = m == "s_cbranch_vccz" || m == "s_cbranch_vccnz";
        if (vcc || m == "s_cbranch_execz" || m == "s_cbranch_execnz") {
            auto guard = laneMask(lookup(op.reads, vcc ? 106 : 126));
            if (guard) {
                return format("{}simd_any({})", m.ends_with("nz") ? "" : "!", *guard);
            }
        }
        throw Error(string(m));
    }
    void rasterBlock(size_t index) {
        currentRaster = index;
        const auto& block = values.flow.blocks.at(index);
        const auto& body = values.bodies.at(index);
        lines += loops.begin(index, lines.size());
        for (auto& phi : body.merges) {
            maskSites[phi.result.value] = lines.size();
        }
        for (auto& merge : body.merges) {
            copyJoinOrigin(merge, pointers, indices, samplerSlots, dynamicSamplers, pointerChoices,
                           choiceTags);
            declarations += format("uint {};\n", name(merge.result.value));
        }
        for (auto& op : body.operations) {
            std::visit([&](auto& f) { emit(op, f); }, op.fields);
        }
        switch (block.exit) {
        case Block::end:
            lines += loops ? "pc=~0u;\n" : "break;\n";
            break;
        case Block::jump:
            transition(index, block.targets[0]);
            break;
        case Block::branch:
            lines += "if(" + branchTest(body.operations.back()) + "){\n";
            transition(index, block.targets[0]);
            lines += "}else{\n";
            transition(index, block.targets[1]);
            lines += "}\n";
            break;
        case Block::indirect:
            throw Error("indirect raster branch");
        }
        lines += "}\n";
    }
    void assign(const Operation& op, Operand dest, const string& expr) {
        if (dest.words != 1) {
            throw Error("expected one-word destination");
        }
        auto id = lookup(op.writes, reg(dest));
        if (dest.kind == Operand::vector) {
            return mergeValue(op, dest, id, expr);
        }
        define(id, expr);
    }
    string argument(const Operation& op, const VectorAlu& f, unsigned i, bool floating) const {
        auto arg = read(op, f.src[i]);
        if (f.mode == VectorAlu::sdwa && i < 2) {
            arg = subword(arg, i == 0 ? f.srcSelect0 : f.srcSelect1, f.signExtend & (1 << i));
        }
        if (!floating) {
            return arg;
        }
        auto x = real(arg);
        if (f.absolute & (1 << i)) {
            x = "fabs(" + x + ")";
        }
        if (f.neg & (1 << i)) {
            x = "(-" + x + ")";
        }
        return x;
    }
    string mixedArgument(const Operation& op, const VectorAlu& f, unsigned i) const {
        return mixValue(read(op, f.src[i]), f, i);
    }
    static string mixValue(string x, const VectorAlu& f, unsigned i) {
        x = f.selectHigh & (1 << i)
                ? format("float(as_type<half2>({})[{}])", x, (f.select >> i) & 1)
                : real(x);
        if (f.negHigh & (1 << i)) {
            x = "fabs(" + x + ")";
        }
        return f.neg & (1 << i) ? "(-" + x + ")" : x;
    }
    void mixed(const Operation& op, const VectorAlu& f) {
        auto expr = format("fma({},{},{})", mixedArgument(op, f, 0), mixedArgument(op, f, 1),
                           mixedArgument(op, f, 2));
        if (f.clamp) {
            expr = "saturate(" + expr + ")";
        }
        if (op.machine.name() == "v_fma_mix_f32") {
            assign(op, f.dst, bits(expr));
            return;
        }
        writeHalf(op, f, expr, op.machine.name() == "v_fma_mixhi_f16");
    }
    void writeHalf(const Operation& op, const VectorAlu& f, const string& expr, bool hi) {
        auto dest = reg(f.dst);
        auto it = std::ranges::find(op.reads, dest, &Binding::reg);
        // A partial write preserves the other half. A live-in barycentric
        // register may be overwritten one half at a time; it isn't a color.
        string old = "0u";
        if (it != op.reads.end() && !inputs.contains(it->value) && !partial.contains(it->value)) {
            old = name(it->value);
        }
        ensureHardware();
        assign(op, f.dst,
               format("(({}&{}u)|(narrow16({},hw[1])<<{}))", old, hi ? 65535u : 0xffff0000u, expr,
                      hi ? 16 : 0));
    }
    struct HalfInput {
        uint32_t attribute;
        Register pair;
        std::optional<Value> previous{};
    };
    std::unordered_map<Value, HalfInput> partial;
    unsigned halfRows = 0;
    std::span<const ParameterOutput> outputLayout;
    std::span<const PixelInput> pixelLayout;
    RasterWidths* link = nullptr;
    void inputChannel(unsigned row, unsigned channel) {
        result.attributes |= 1u << row;
        if (link) {
            // Keep component numbers unchanged, including a hole preceding
            // a read. Vector indexing works for widths 2 through 4 in MSL.
            auto& width = (*link)[row];
            width = std::max<unsigned>({width, channel + 1, 2});
        }
    }
    // Console PARAM and ATTR indices are local to the hardware stage. The
    // signature row is shared across the link and includes system values.
    static unsigned signatureRow(unsigned index, const auto& layout, auto member) {
        auto it = std::ranges::find(layout, index, member);
        auto row = it == layout.end() ? index : it->row;
        if (row >= 32) {
            throw Error("invalid raster signature row");
        }
        return row;
    }
    std::pair<unsigned, unsigned> halfChannel(uint32_t value) const {
        auto index = value & 63u;
        auto channel = (value >> 6) & 3u;
        auto high = value & 256u;
        auto it = std::ranges::find(pixelLayout, index, &PixelInput::index);
        if (it == pixelLayout.end() || !(it->flags & 8)) {
            throw Error("missing fp16 input layout");
        }
        if (it->flags & 16) {
            auto slot = it->halves[2 * channel + bool(high)];
            if (!slot) {
                throw Error("unmapped packed fp16 input");
            }
            return {unsigned(slot - 1) / 4, unsigned(slot - 1) % 4};
        }
        if (high || it->row >= 32 || !((it->mask >> channel) & 1u)) {
            throw Error("missing fp16 channel");
        }
        return {it->row, channel};
    }
    bool quadLane = false;
    void emit(const Operation& op, const DataShare& f) {
        if (stage != Program::ps || f.gds || op.machine.name() != "ds_swizzle_b32") {
            throw Error(string(op.machine.name()));
        }
        unsigned offset = f.offset0 + 256u * f.offset1;
        if (!(offset & 0x8000u) &&
            ((offset & 28) != 28 || (offset & 0x380) || (offset >> 10) >= 4)) {
            throw Error("pixel shuffle across quads");
        }
        unsigned pattern = offset & 255u;
        if (!(offset & 0x8000u)) {
            pattern = 0;
            for (unsigned k = 0; k < 4; k++) {
                pattern |= ((((offset & k) | (offset >> 5)) ^ (offset >> 10)) & 3) << (2 * k);
            }
        }
        quadLane = true;
        assign(op, f.dst,
               format("quad_shuffle({},ushort(({}u>>(2u*lane))&3u))", read(op, f.addr), pattern));
    }
    void halfInterpolation(const Operation& op, const VectorAlu& f, Name n) {
        if (stage != Program::ps || f.src[0].kind != Operand::attribute ||
            f.src[1].kind != Operand::vector) {
            throw Error("half interpolation operands");
        }
        auto attr = f.src[0].value;
        auto src = lookup(op.reads, reg(f.src[1]));
        if (!inputs.contains(src)) {
            throw Error("computed half barycentric");
        }
        auto pair = inputs.at(src);
        if (n == "v_interp_p1ll_f16") {
            partial.emplace(lookup(op.writes, reg(f.dst)),
                            HalfInput{attr, pair, lookup(op.reads, reg(f.dst))});
            return;
        }
        auto first = lookup(op.reads, reg(f.src[2]));
        auto it = partial.find(first);
        if (it == partial.end() || it->second.attribute != attr || pair != it->second.pair + 1) {
            throw Error("unpaired half interpolation");
        }
        auto [row, channel] = halfChannel(attr);
        halfRows |= 1u << row;
        inputChannel(row, channel);
        auto expr = format("in.p{}[{}]", row, channel);
        if (f.modifier) {
            throw Error("half interpolation modifier");
        }
        if (f.clamp) {
            expr = "saturate(" + expr + ")";
        }
        writeHalf(op, f, expr, (f.select & 8) != 0);
    }
    string flatHalf(const PixelInput& input, unsigned channel) {
        auto readHalf = [&](unsigned h) -> string {
            unsigned slot =
                input.flags & 16 ? input.halves[h] : (h % 2 ? 0 : 1 + 4 * input.row + h / 2);
            if (!slot) {
                return "0u";
            }
            unsigned row = (slot - 1) / 4, col = (slot - 1) % 4;
            inputChannel(row, col);
            flat |= 1u << row;
            halfRows |= 1u << row;
            return format("uint(as_type<ushort>(in.p{}[{}]))", row, col);
        };
        if (!(input.flags & 16)) {
            return readHalf(channel * 2);
        }
        if (input.halves == HalfSlots{}) {
            throw Error("missing packed fp16 input");
        }
        return format("({}|({}<<16u))", readHalf(channel * 2), readHalf(channel * 2 + 1));
    }
    void emit(const Operation& op, const Interpolate& f) {
        auto n = f.attr.value & 63;
        if (stage != Program::ps || n >= 32 || f.attr.value >= 256) {
            throw Error("bad fragment input");
        }
        auto index = n;
        n = signatureRow(n, pixelLayout, &PixelInput::index);
        if (op.machine.name() == "v_interp_mov_f32" && f.src.value == 2) {
            // Flat MOV reads a whole guest dword, including both halves of a packed row.
            auto input = std::ranges::find(pixelLayout, index, &PixelInput::index);
            if (input != pixelLayout.end() && (input->flags & 8)) {
                return assign(op, f.dst, flatHalf(*input, f.attr.value >> 6));
            }
            flat |= 1u << n;
        } else if (op.machine.name() != "v_interp_p1_f32" &&
                   op.machine.name() != "v_interp_p2_f32") {
            throw Error("unsupported interpolation");
        }
        inputChannel(n, f.attr.value >> 6);
        assign(op, f.dst, bits(format("in.p{}[{}]", n, f.attr.value >> 6)));
    }
    static string packHalfPair(const VectorAlu& f, const auto& read) {
        auto half = [&](unsigned k) {
            auto value = subword(read(f.src[k]), 4 + ((f.select >> k) & 1), false);
            if ((f.absolute >> k) & 1) {
                value = "(" + value + "&32767u)";
            }
            if ((f.neg >> k) & 1) {
                value = "(" + value + "^32768u)";
            }
            return value;
        };
        return format("({}|({}<<16u))", half(0), half(1));
    }
    bool simdLane = false;
    string rasterShuffle(const Operation& op, const VectorAlu& f) {
        auto x = read(op, f.src[0]);
        if (stage == Program::ps && f.mode == VectorAlu::row && f.control <= 255 && f.fi) {
            // Quad reads include helper pixels even when EXEC masks their output.
            quadLane = true;
            return format("quad_shuffle({},ushort(({}u>>(2u*lane))&3u))", x, f.control);
        }
        simdLane = true;
        string source;
        if (f.mode == VectorAlu::lanes) {
            source = format("((pixelLane&24u)|(({}u>>(3u*(pixelLane&7u)))&7u))", f.control);
        } else if (f.control == 0x140 && f.bound) {
            source = "(pixelLane^15u)";
        } else {
            throw Error("pixel DPP control");
        }
        auto value = format("simd_shuffle({},ushort({}))", x, source);
        if (f.fi) {
            return value;
        }
        // DPP8 and BOUND_CTRL return zero for an inactive source lane.
        auto active = laneMask(lookup(op.reads, 126)).value_or("true");
        return format("((uint((simd_vote::vote_t)simd_ballot({}))&(1u<<{}))?{}:0u)", active, source,
                      value);
    }
    void rasterDpp(const Operation& op, const VectorAlu& f, Name n) {
        if (f.neg || f.absolute || f.clamp || f.modifier ||
            (f.mode == VectorAlu::row && (f.rowMask != 15 || f.bankMask != 15))) {
            throw Error("pixel DPP modifiers");
        }
        auto x = rasterShuffle(op, f);
        if (n == "v_mov_b32") {
            return assign(op, f.dst, x);
        }
        if (!dppInteger(n)) {
            throw Error("pixel DPP " + string(n));
        }
        assign(op, f.dst, aluExpression(n, {x, read(op, f.src[1]), {}}));
    }
    void rasterPermute(const Operation& op, const VectorAlu& f) {
        simdLane = true;
        auto word = format("((pixelLane&8u)?{}:{})", read(op, f.src[2]), read(op, f.src[1]));
        auto src = format("(((pixelLane&16u)^16u)|(({}>>(4u*(pixelLane&7u)))&15u))", word);
        auto value = format("simd_shuffle({},ushort({}))", read(op, f.src[0]), src);
        auto guard = laneMask(lookup(op.reads, 126));
        if (!(f.select & 1) && guard && *guard != "true") {
            auto fallback = f.select & 2 ? "0u" : read(op, f.dst);
            value = format("((uint((simd_vote::vote_t)simd_ballot({}))&(1u<<{}))?{}:{})", *guard,
                           src, value, fallback);
        }
        assign(op, f.dst, value);
    }
    void writeLane(const Operation& op, const VectorAlu& f) {
        // Unlike a normal VALU write, this ignores EXEC. Direct scalar
        // spills can be folded by readLane, but indexed reads still need
        // the updated vector, including the unselected lanes.
        simdLane = true;
        auto old = previousLane(lookup(op.reads, reg(f.dst)));
        define(lookup(op.writes, reg(f.dst)),
               format("(pixelLane==({}&31u)?{}:{})", read(op, f.src[1]), read(op, f.src[0]), old));
    }
    // A guest whole-wave section can read lanes which do not physically
    // exist in a fragment SIMD group. Follow an idempotent reduction back
    // from its scalar result, tracking exactly which guest lanes contribute.
    // As in BMVI wave.rs, the masked seed already supplies the identity.
    struct WaveReduction {
        const Emitter& program;
        Value exec;
        std::optional<Value> high, seed;
        Name operation{};
        uint64_t covered = 0;
        unsigned remaining = 48;

        bool fullExec() const {
            const auto& defs = program.definitions;
            if (!defs.contains(exec) ||
                (high && (!defs.contains(*high) || defs.at(exec) != defs.at(*high)))) {
                return false;
            }
            const auto& save = *defs.at(exec);
            if (save.machine.name() != (high ? "s_or_saveexec_b64" : "s_or_saveexec_b32")) {
                return false;
            }
            auto x = std::get<ScalarAlu>(save.fields).src[0];
            return immediateWord(x, 0).bits == ~0u && (!high || immediateWord(x, 1).bits == ~0u);
        }
        static uint64_t mapped(uint64_t lanes, const auto& select) {
            uint64_t result = 0;
            while (lanes) {
                result |= uint64_t{1} << select(std::countr_zero(lanes));
                lanes &= lanes - 1;
            }
            return result;
        }
        static uint64_t shuffled(const VectorAlu& f, uint64_t lanes) {
            if (f.mode == VectorAlu::lanes) {
                return mapped(lanes, [&](unsigned i) {
                    return (i & ~7u) | ((f.control >> (3 * (i & 7))) & 7u);
                });
            }
            if (f.mode == VectorAlu::row && f.control == 0x140 && f.bound && f.rowMask == 15 &&
                f.bankMask == 15) {
                return mapped(lanes, [](unsigned i) { return i ^ 15u; });
            }
            return f.mode == VectorAlu::plain ? lanes : 0;
        }
        bool combine(const Operation& op, const VectorAlu& f, uint64_t lanes, Name reduction) {
            if (operation.empty()) {
                operation = reduction;
            }
            auto left = shuffled(f, lanes);
            if (!left || operation != reduction) {
                return false;
            }
            if (f.src[0] == f.src[1]) {
                return visit(op, f.src[0], left | lanes);
            }
            return visit(op, f.src[0], left) && visit(op, f.src[1], lanes);
        }
        bool step(Value id, const Operation& op, const VectorAlu& f, uint64_t lanes) {
            auto n = op.machine.name();
            if (n == "v_min_u32") {
                return combine(op, f, lanes, "simd_min");
            }
            if (n == "v_max_u32") {
                return combine(op, f, lanes, "simd_max");
            }
            if (n == "v_or_b32") {
                return combine(op, f, lanes, "simd_or");
            }
            if (f.mode != VectorAlu::plain) {
                return false;
            }
            if (high && n == "v_readlane_b32" && immediateWord(f.src[1], 0).bits == 32u) {
                return visit(op, f.src[0], uint64_t{1} << 32);
            }
            if (n == "v_permlanex16_b32" && immediateWord(f.src[1], 0).bits == 0u &&
                immediateWord(f.src[2], 0).bits == 0u) {
                auto other = mapped(lanes, [](unsigned i) { return (i & ~15u) ^ 16u; });
                return visit(op, f.src[0], other);
            }
            auto identity = operation == "simd_min" ? ~0u : 0u;
            if (n != "v_cndmask_b32" || immediateWord(f.src[0], 0).bits != identity ||
                (seed && *seed != id)) {
                return false;
            }
            seed = id;
            covered |= lanes;
            return true;
        }
        bool visit(const Operation& use, Operand arg, uint64_t lanes) {
            if (!remaining || (arg.kind != Operand::vector && arg.kind != Operand::scalar)) {
                return false;
            }
            --remaining;
            auto input = std::ranges::find(use.reads, reg(arg), &Binding::reg);
            if (input == use.reads.end() || !program.definitions.contains(input->value)) {
                return false;
            }
            const auto& op = *program.definitions.at(input->value);
            auto* f = std::get_if<VectorAlu>(&op.fields);
            if (!f || f->dst != arg || f->neg || f->absolute || f->clamp || f->modifier) {
                return false;
            }
            return lookup(op.reads, 126) == exec && (!high || lookup(op.reads, 127) == *high) &&
                   step(input->value, op, *f, lanes);
        }
    };
    std::optional<string> waveReduction(const Operation& op, const VectorAlu& f) const {
        if (stage != Program::ps || immediateWord(f.src[1], 0).bits != 0u) {
            return {};
        }
        auto high = values.wave64 ? std::optional{lookup(op.reads, 127)} : std::nullopt;
        WaveReduction proof{*this, lookup(op.reads, 126), high, {}};
        if (proof.fullExec() && proof.visit(op, f.src[0], 1) &&
            proof.covered == (values.wave64 ? UINT64_MAX : UINT32_MAX)) {
            return format("{}({})", proof.operation, fromValue(*proof.seed));
        }
        return {};
    }
    void readLane(const Operation& op, const VectorAlu& f) {
        if (auto reduction = waveReduction(op, f)) {
            return assign(op, f.dst, *reduction);
        }
        auto dest = lookup(op.writes, reg(f.dst));
        auto restored = termOf(dest);
        if (restored.bits) {
            return assign(op, f.dst, format("{}u", *restored.bits));
        }
        auto source = restored.source;
        if (source && *source != dest) {
            inherit(dest, *source, indices, dynamicSamplers, samplerSlots, literals);
            if (pointers.contains(*source)) {
                return note(op, f.dst, pointers.at(*source));
            }
            if (auto mask = laneMask(*source)) {
                return defineMask(op, f.dst, *mask);
            }
            return assign(op, f.dst, fromValue(*source));
        }
        auto id = lookup(op.reads, reg(f.src[0]));
        assign(op, f.dst,
               format("simd_shuffle({},ushort({}&31u))", fromValue(id), read(op, f.src[1])));
    }
    void rasterProduct(const Operation& op, const VectorAlu& f, Name n) {
        auto expr = wideProduct(n, f, [&](Operand a) { return read(op, a); });
        auto id = format("wide{}", lookup(op.writes, reg(f.dst)));
        lines += format("ulong2 {}={};\n", id, expr);
        split64(op, f.dst, id + ".x");
        if (f.carry && f.carry.value != 125) {
            auto active = laneMask(lookup(op.reads, 126));
            defineMask(op, f.carry, format("({}&&{}.y!=0ul)", active.value_or("true"), id));
        }
    }
    bool rasterInteger(const Operation& op, const VectorAlu& f, Name n) {
        if (multiplyWide(n)) {
            rasterProduct(op, f, n);
            return true;
        }
        auto arg = [&](unsigned i, bool fp) { return argument(op, f, i, fp); };
        auto expr = extendedInteger(n, f, arg, [&] { return read(op, f.dst); });
        if (expr.empty()) {
            return false;
        }
        assign(op, f.dst, expr);
        return true;
    }
    void rasterCarry(const Operation& op, const VectorAlu& f, Name n) {
        if (!scalarSelection(f)) {
            throw Error("raster carry modifiers");
        }
        string cin = "0u";
        if (n.ends_with("_ci_u32")) {
            auto input = laneMask(op, f.src[2]);
            if (!input) {
                throw Error("untracked carry mask");
            }
            cin = "uint(" + *input + ")";
        }
        auto parts = format("carry{}", lookup(op.writes, reg(f.dst)));
        lines +=
            format("uint2 {}={};\n", parts,
                   carryWords(n, f, argument(op, f, 0, false), argument(op, f, 1, false), cin));
        assign(op, f.dst, parts + ".x");
        if (f.carry.value == 125) {
            return;
        }
        auto active = laneMask(lookup(op.reads, 126));
        defineMask(op, f.carry, format("({}&&{}.y!=0u)", active.value_or("true"), parts));
    }
    void emit(const Operation& op, const VectorAlu& f) {
        Name mnemonic = op.machine.name();
        if (f.mode == VectorAlu::row || f.mode == VectorAlu::lanes) {
            return rasterDpp(op, f, mnemonic);
        }
        if (hasCarry(mnemonic, f)) {
            return rasterCarry(op, f, mnemonic);
        }
        if (mnemonic == "v_nop") {
            return;
        }
        if (wideShift(mnemonic)) {
            return split64(op, f.dst, shift64(mnemonic, f, [&](Operand a) { return read(op, a); }));
        }
        if (f.mode == VectorAlu::plain && rasterInteger(op, f, mnemonic)) {
            return;
        }
        if (mnemonic == "v_pack_b32_f16") {
            return assign(op, f.dst, packHalfPair(f, [&](Operand a) { return read(op, a); }));
        }
        if (mnemonic == "v_cvt_pkrtz_f16_f32") {
            auto pair = format("float2({},{})", argument(op, f, 0, true), argument(op, f, 1, true));
            if (f.clamp) {
                pair = "saturate(" + pair + ")";
            }
            return assign(op, f.dst, "packRtz(" + pair + ")");
        }
        if (mnemonic == "v_cvt_f16_f32") {
            return writeHalf(op, f, argument(op, f, 0, true), f.select & 8);
        }
        if (mnemonic.starts_with("v_fma_mix")) {
            mixed(op, f);
            return;
        }
        if (mnemonic.starts_with("v_cmp") || mnemonic == "v_cndmask_b32") {
            return vectorCondition(op, f, mnemonic);
        }
        vectorData(op, f, mnemonic);
    }
    // lower.rs::mask_dword: a predicate is a lane bit until a scalar op needs
    // the whole number. Ballot where the mask was written, not on a later
    // divergent read. Raster waves use the host's 32 lanes, so word 1 is zero.
    std::unordered_map<Value, string> predicates;
    std::unordered_map<Value, size_t> maskSites;
    std::unordered_set<Value> maskHigh;
    mutable std::unordered_set<Value> ballotReads;
    string maskNumber(Value id) const {
        if (maskHigh.contains(id)) {
            return "0u";
        }
        ballotReads.insert(id);
        return format("maskBits{}", id);
    }
    void emitBallots() {
        std::vector<std::pair<size_t, Value>> pending;
        for (auto id : ballotReads) {
            pending.emplace_back(maskSites.at(id), id);
        }
        std::ranges::sort(pending, std::greater{});
        for (auto [at, id] : pending) {
            declarations += format("uint maskBits{};\n", id);
            auto predicate = laneMask(id).value();
            auto code =
                format("maskBits{}=uint((simd_vote::vote_t)simd_ballot({}));\n", id, predicate);
            loops.inserted(at, code.size());
            lines.insert(at, code);
        }
    }
    void recordMask(Value id, bool high) {
        if (high) {
            maskHigh.insert(id);
        }
        maskSites[id] = lines.size();
    }
    std::optional<string> laneMask(Value id) const {
        if (coverage.contains(id)) {
            return "true";
        }
        if (auto it = predicates.find(id); it != predicates.end()) {
            return it->second;
        }
        return std::nullopt;
    }
    std::optional<string> laneMask(const Operation& op, Operand src) const {
        if (src.kind == Operand::scalar && src.value != 125) {
            return laneMask(lookup(op.reads, reg(src)));
        }
        if (src.kind == Operand::constant && src.value == 128) {
            return "false";
        }
        if (src.kind == Operand::constant && src.value == 193) {
            return "true";
        }
        return std::nullopt;
    }
    void defineMask(const Operation& op, Operand dst, const string& value) {
        auto first = lookup(op.writes, reg(dst));
        define(first, "uint(" + value + ")");
        auto flag = format("({}!=0u)", name(first));
        for (unsigned k = 0; k < dst.words; k++) {
            auto id = lookup(op.writes, reg(dst) + k);
            predicates[id] = flag;
            recordMask(id, k != 0);
        }
    }
    static string combineMasks(Name op, const string& x, const string& y) {
        if (op.starts_with("s_andn1_")) {
            return format("(!{}&&{})", x, y);
        }
        if (op.starts_with("s_orn1_")) {
            return format("(!{}||{})", x, y);
        }
        if (op.starts_with("s_andn2_")) {
            return format("({}&&!{})", x, y);
        }
        if (op.starts_with("s_and_")) {
            return format("({}&&{})", x, y);
        }
        if (op.starts_with("s_or_")) {
            return format("({}||{})", x, y);
        }
        if (op.starts_with("s_xor_")) {
            return format("({}!={})", x, y);
        }
        if (op.starts_with("s_orn2_")) {
            return format("({}||!{})", x, y);
        }
        if (op.starts_with("s_nor_")) {
            return format("!({}||{})", x, y);
        }
        if (op.starts_with("s_nand_")) {
            return format("!({}&&{})", x, y);
        }
        if (op.starts_with("s_xnor_")) {
            return format("({}=={})", x, y);
        }
        throw Error("unsupported lane mask operator");
    }
    std::optional<string> maskSource(const Operation& op, const ScalarAlu& f) const {
        auto src = f.src[0];
        auto mask = laneMask(op, src);
        if (mask || !op.machine.name().contains("_saveexec_") || src.kind != Operand::scalar ||
            src.value == 125) {
            return mask;
        }
        // A saved numeric zero or -1 is a uniform mask only if every word agrees.
        // Keep the original SSA values numeric for their other uses.
        auto low = literals.find(lookup(op.reads, reg(src)));
        if (low == literals.end() || (low->second != 0 && low->second != ~0u)) {
            return std::nullopt;
        }
        if (f.dst.words == 2) {
            auto high = literals.find(lookup(op.reads, reg(src) + 1));
            if (high == literals.end() || high->second != low->second) {
                return std::nullopt;
            }
        }
        return low->second ? "true" : "false";
    }
    bool scalarMask(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        if (!f.dst || !f.src[0]) {
            return false;
        }
        auto x = maskSource(op, f);
        if (!x) {
            return false;
        }
        if (n == "s_mov_b64" || n == "s_mov_b32") {
            if (f.src[0].kind != Operand::scalar) {
                return false;
            }
            defineMask(op, f.dst, *x);
            return true;
        }
        if (maskControl(op, f, n, *x)) {
            return true;
        }
        if (!f.src[1] || (!n.ends_with("_b64") && !n.ends_with("_b32"))) {
            return false;
        }
        auto y = laneMask(op, f.src[1]);
        if (!y || (f.src[0].kind != Operand::scalar && f.src[1].kind != Operand::scalar &&
                   n != "s_cselect_b64")) {
            return false;
        }
        maskResult(op, f, *x, *y);
        return true;
    }
    void maskResult(const Operation& op, const ScalarAlu& f, const string& x, const string& y) {
        auto n = op.machine.name();
        if (n == "s_cselect_b64" || n == "s_cselect_b32") {
            auto test = fromValue(lookup(op.reads, condition));
            defineMask(op, f.dst, format("({}?{}:{})", test, x, y));
        } else {
            defineMask(op, f.dst, combineMasks(n, x, y));
            maskScc(op, f.dst);
        }
    }
    void maskScc(const Operation& op, Operand dest) {
        if (std::ranges::contains(op.writes, condition, &Binding::reg)) {
            auto value = laneMask(lookup(op.writes, reg(dest)));
            if (!value) {
                throw Error("missing mask condition");
            }
            define(lookup(op.writes, condition), format("uint(simd_any({}))", *value));
        }
    }
    bool maskControl(const Operation& op, const ScalarAlu& f, Name n, const string& x) {
        if (n.starts_with("s_not_") && f.src[0].kind == Operand::scalar) {
            defineMask(op, f.dst, "!(" + x + ")");
            maskScc(op, f.dst);
            return true;
        }
        if (n.starts_with("s_wqm_")) {
            defineMask(op, f.dst, format("quad_any({})", x));
            maskScc(op, f.dst);
            return true;
        }
        bool retry = n.contains("_wrexec_");
        if (!retry && !n.contains("saveexec")) {
            return false;
        }
        Operand exec{Operand::scalar, f.dst.words, 126};
        auto old = laneMask(op, exec);
        if (!old) {
            throw Error("missing saved exec");
        }
        // WREXEC resumes only the lanes not served by this iteration. Both
        // destinations receive the new mask, unlike SAVEEXEC.
        auto next = combineMasks(n, x, *old);
        defineMask(op, f.dst, retry ? next : *old);
        defineMask(op, exec, next);
        maskScc(op, exec);
        return true;
    }
    string previousLane(Value previous) const {
        // P1 and P2 form one native interpolation, sometimes with a second
        // pair writing the same temporary before a masked merge. Only the
        // untouched incoming lane survives, never P1's intermediate bits.
        while (partial.contains(previous)) {
            auto old = partial.at(previous).previous;
            if (!old) {
                throw Error("missing previous interpolation lane");
            }
            previous = *old;
        }
        return fromValue(previous);
    }
    string carried(Value id) const {
        if (auto p = laneMask(id)) {
            return "uint(" + *p + ")";
        }
        return previousLane(id);
    }
    void mergeValue(const Operation& op, Operand dest, Value id, const string& expr) {
        auto exec = lookup(op.reads, 126);
        auto it = predicates.find(exec);
        if (it == predicates.end()) {
            return define(id, expr);
        }
        auto prior = lookup(op.reads, reg(dest));
        auto old = previousLane(prior);
        define(id, format("({}?{}:{})", it->second, expr, old));
    }
    static bool scalarSelection(const VectorAlu& f) {
        return f.mode == VectorAlu::plain || (f.mode == VectorAlu::sdwa && f.dstSelect == 6);
    }
    string rasterPredicate(const Operation& op, const VectorAlu& f, Name n) const {
        if (narrowComparison(n)) {
            return narrowPredicate(n, f, [&](Operand a) { return read(op, a); });
        }
        return (n.ends_with("_u64") || n.ends_with("_i64"))
                   ? widePredicate(n, f, [&](Operand a) { return read(op, a); })
                   : predicate(n, [&](unsigned k, bool fp) { return argument(op, f, k, fp); });
    }
    void vectorCondition(const Operation& op, const VectorAlu& f, Name n) {
        if (!scalarSelection(f) || f.clamp || (f.select && !narrowComparison(n)) || f.modifier) {
            throw Error("comparison modifiers");
        }
        if (n == "v_cndmask_b32") {
            auto id = lookup(op.reads, reg(f.src[2]));
            auto it = predicates.find(id);
            if (it == predicates.end()) {
                throw Error("unresolved vector predicate");
            }
            auto alt = [&](unsigned k) {
                return (f.neg || f.absolute) ? bits(argument(op, f, k, true))
                                             : argument(op, f, k, false);
            };
            return assign(op, f.dst, format("({}?{}:{})", it->second, alt(1), alt(0)));
        }
        auto value = rasterPredicate(op, f, n);
        if (auto prior = laneMask(lookup(op.reads, 126)); prior && *prior != "true") {
            value = format("({}&&({}))", *prior, value);
        }
        auto dest = n.starts_with("v_cmpx_")
                        ? Operand{Operand::scalar, uint8_t(values.wave64 ? 2 : 1), 126}
                        : f.dst;
        defineMask(op, dest, value);
    }
    static string subword(string x, unsigned sel, bool sign) {
        if (sel == 6) {
            return x;
        }
        if (sel > 6) {
            throw Error("invalid SDWA select");
        }
        auto width = sel < 4 ? 8 : 16;
        auto offset = sel < 4 ? sel * 8 : (sel - 4) * 16;
        if (sign) {
            return format("as_type<uint>(extract_bits(as_type<int>({}),{}u,{}u))", x, offset,
                          width);
        }
        return format("extract_bits({},{}u,{}u)", x, offset, width);
    }
    std::unordered_set<Value> uniform;
    string firstActive(const Operation& op, const string& x) const {
        auto guard = laneMask(lookup(op.reads, 126));
        if (!guard) {
            throw Error("readfirstlane execution mask");
        }
        // Fragment lanes outside the rasterized primitive may evaluate derivatives.
        // Match helper_reads_own: an active helper reads itself, not another pixel.
        string broadcast;
        if (*guard == "true") {
            broadcast = format("simd_broadcast_first({})", x);
        } else {
            auto selected = format("uint((simd_vote::vote_t)simd_ballot({}))", *guard);
            broadcast = format("simd_shuffle({},ushort(ctz({})&31u))", x, selected);
        }
        if (stage == Program::ps) {
            broadcast = format("((simd_is_helper_thread()&&{})?{}:{})", *guard, x, broadcast);
        }
        return broadcast;
    }
    // Samplers cannot be reconstructed from their four guest words in Metal.
    // Preserve the selected heap index alongside the first word through
    // predicated vector moves, loop-carried values and readfirstlane.
    std::unordered_map<Value, string> laneSamplers;
    void samplerMove(const Operation& op, const VectorAlu& f) {
        if (samplerSlots.empty() && laneSamplers.empty()) {
            return;
        }
        if (f.src[0].kind != Operand::vector &&
            (f.src[0].kind != Operand::scalar || f.src[0].value == 125)) {
            return;
        }
        auto id = lookup(op.reads, reg(f.src[0]));
        auto dst = lookup(op.writes, reg(f.dst));
        auto old = lookup(op.reads, reg(f.dst));
        string next;
        if (samplerSlots.contains(id)) {
            next = samplerSlots.at(id);
        }
        if (laneSamplers.contains(id)) {
            next = laneSamplers.at(id);
        }
        if (next.empty() && !laneSamplers.contains(old)) {
            return;
        }
        string before = laneSamplers.contains(old) ? laneSamplers.at(old) : "~0u";
        if (next.empty()) {
            next = "~0u";
        }
        auto guard = laneMask(lookup(op.reads, 126));
        auto var = format("selectedSampler{}", dst);
        declarations += "uint " + var + "=~0u;\n";
        lines += format("{}=({})?{}:{};\n", var, guard.value_or("true"), next, before);
        laneSamplers[dst] = var;
    }
    void readFirstLane(const Operation& op, const VectorAlu& f) {
        auto id = lookup(op.reads, reg(f.src[0]));
        if (laneSamplers.contains(id)) {
            auto dest = lookup(op.writes, reg(f.dst));
            auto name = format("firstSampler{}", dest);
            declarations += "uint " + name + "=~0u;\n";
            lines += name + "=" + firstActive(op, laneSamplers.at(id)) + ";\n";
            samplerSlots[dest] = name;
        }
        auto x = fromValue(id);
        assign(op, f.dst, uniform.contains(id) ? x : firstActive(op, x));
    }
    void widenHalf(const Operation& op, const VectorAlu& f) {
        bool upper = f.mode == VectorAlu::sdwa ? f.srcSelect0 == 5 : (f.select & 1) != 0;
        if (f.mode == VectorAlu::sdwa &&
            (f.dstSelect != 6 || f.srcSelect0 < 4 || f.srcSelect0 > 5)) {
            throw Error("half conversion select");
        }
        if (f.mode != VectorAlu::plain && f.mode != VectorAlu::sdwa) {
            throw Error("half conversion mode");
        }
        auto x = format("float(as_type<half2>({})[{}])", read(op, f.src[0]), unsigned(upper));
        if (f.absolute & 1) {
            x = "fabs(" + x + ")";
        }
        if (f.neg & 1) {
            x = "(-" + x + ")";
        }
        x = outputScale(x, f.modifier);
        assign(op, f.dst, bits(f.clamp ? "saturate(" + x + ")" : x));
    }
    void rasterHalf(const Operation& op, const VectorAlu& input, Name n) {
        auto f = halfSources(n, input);
        if (packedIntegers.contains(n)) {
            return assign(op, f.dst, packedInteger(n, f, [&](Operand a) { return read(op, a); }));
        }
        auto old = [&] { return read(op, f.dst); };
        if (halfIntegers.contains(n)) {
            auto word = halfInteger(n, f, [&](Operand a) { return read(op, a); });
            return assign(op, f.dst, place16(f, word, old));
        }
        ensureHardware();
        auto get = [&](Operand a, unsigned) { return read(op, a); };
        auto math = halfOperations.at(n);
        auto low = halfResult(math, f, false, get);
        if (n.starts_with("v_pk_")) {
            return assign(op, f.dst, format("({}|({}<<16u))", low, halfResult(math, f, true, get)));
        }
        assign(op, f.dst, place16(f, low, old));
    }
    void relativeMove(const Operation& op, const VectorAlu& f, bool write) {
        auto m0 = fromValue(lookup(op.reads, 124));
        auto base = write ? reg(f.dst) : reg(f.src[0]);
        auto& regs = write ? op.writes : op.reads;
        string next = write ? read(op, f.src[0]) : "0u";
        for (auto r = base; r < registerCount && std::ranges::contains(regs, r, &Binding::reg);
             ++r) {
            auto prev = fromValue(lookup(op.reads, r));
            auto test = format("({}=={}u)", m0, r - base);
            if (write) {
                auto dst = f.dst;
                dst.value += r - base;
                assign(op, dst, format("({}?{}:{})", test, next, prev));
            } else {
                next = format("({}?{}:{})", test, prev, next);
            }
        }
        if (!write) {
            assign(op, f.dst, next);
        }
    }
    void vectorData(const Operation& op, const VectorAlu& f, Name n) {
        if (n == "v_add_f64" || n == "v_cvt_f32_f64") {
            auto expr = doubleResult(values, op, f, [&](Operand src) { return read(op, src); });
            if (n == "v_cvt_f32_f64") {
                return assign(op, f.dst, expr);
            }
            auto tmp = format("sum64_{}", lookup(op.writes, reg(f.dst)));
            lines += "ulong " + tmp + "=" + expr + ";\n";
            return split64(op, f.dst, tmp);
        }
        if (halfOperations.contains(n) || halfIntegers.contains(n) || packedIntegers.contains(n)) {
            return rasterHalf(op, f, n);
        }
        rasterLane(op, f, n);
    }
    void rasterLane(const Operation& op, const VectorAlu& f, Name n) {
        if (n == "v_movrels_b32" || n == "v_movreld_b32") {
            return relativeMove(op, f, n == "v_movreld_b32");
        }
        if (n == "v_mbcnt_lo_u32_b32" || n == "v_mbcnt_hi_u32_b32") {
            simdLane = true;
            auto mask = laneMask(op, f.src[0]);
            auto x = mask ? format("uint((simd_vote::vote_t)simd_ballot({}))", *mask)
                          : read(op, f.src[0]);
            auto shift = n == "v_mbcnt_lo_u32_b32" ? "pixelLane" : "0u";
            return assign(op, f.dst,
                          format("({}+popcount({}&((1u<<{})-1u)))", read(op, f.src[1]), x, shift));
        }
        if (n == "v_permlanex16_b32") {
            return rasterPermute(op, f);
        }
        if (n == "v_writelane_b32") {
            return writeLane(op, f);
        }
        if (n == "v_readlane_b32") {
            return readLane(op, f);
        }
        rasterConversion(op, f, n);
    }
    void rasterConversion(const Operation& op, const VectorAlu& f, Name n) {
        if (n == "v_cvt_pk_u8_f32") {
            return assign(
                op, f.dst,
                insertByte(argument(op, f, 0, true), read(op, f.src[1]), read(op, f.src[2])));
        }
        if (n == "v_cvt_f32_f16") {
            return widenHalf(op, f);
        }
        if (n == "v_interp_p2_f16" || n == "v_interp_p1ll_f16") {
            return halfInterpolation(op, f, n);
        }
        if (n == "v_readfirstlane_b32") {
            return readFirstLane(op, f);
        }
        if (n == "v_cvt_i32_f32" || n == "v_cvt_u32_f32") {
            return floatToInteger(op, f, n);
        }
        ordinaryVector(op, f, n);
    }
    void floatToInteger(const Operation& op, const VectorAlu& f, Name n) {
        auto fn = n == "v_cvt_i32_f32" ? "toSigned" : "toUnsigned";
        if (f.src[0].kind != Operand::vector) {
            uniform.insert(lookup(op.writes, reg(f.dst)));
        }
        assign(op, f.dst, format("{}({})", fn, argument(op, f, 0, true)));
    }
    std::array<string, 3> vectorArguments(const Operation& op, const VectorAlu& f, Name mnemonic,
                                          bool floating) const {
        std::array<string, 3> args;
        for (unsigned i = 0; i < args.size(); i++) {
            if (f.src[i]) {
                args[i] = argument(op, f, i, floating);
            }
        }
        if (mnemonic == "v_fmac_f32" || mnemonic == "v_mac_f32") {
            args[2] = real(read(op, f.dst));
        }
        return args;
    }
    static string signedMedian(const std::array<string, 3>& args) {
        return format("as_type<uint>(clamp(as_type<int>({0}),min(as_type<int>({1}),"
                      "as_type<int>({2})),max(as_type<int>({1}),as_type<int>({2}))))",
                      args[0], args[1], args[2]);
    }
    void ordinaryVector(const Operation& op, const VectorAlu& f, Name mnemonic) {
        bool floating = mnemonic.ends_with("_f32");
        bool converts = mnemonic == "v_cvt_f32_u32" || mnemonic == "v_cvt_f32_i32" ||
                        mnemonic.starts_with("v_cvt_f32_ubyte");
        if (!scalarSelection(f) || f.carry || f.select || f.modifier > 3) {
            throw Error("vector modifiers");
        }
        if (mnemonic == "v_mov_b32" && f.mode == VectorAlu::plain) {
            samplerMove(op, f);
        }
        auto args = vectorArguments(op, f, mnemonic, floating);
        auto expression =
            mnemonic == "v_med3_i32" ? signedMedian(args) : aluExpression(mnemonic, args);
        // The input of a conversion is integer, but omod and clamp act on its float result.
        if (floating || converts) {
            expression = outputScale(expression, f.modifier);
            if (f.clamp) {
                expression = "saturate(" + expression + ")";
            }
            expression = bits(expression);
        } else if (f.clamp || f.neg || f.absolute || f.modifier) {
            throw Error("integer modifiers");
        }
        assign(op, f.dst, expression);
    }
    struct Descriptor {
        enum Kind { vertices, table, buffer, samplerHeap, resourceHeap } kind;
        unsigned offset;
        unsigned slot = 0;
        bool direct = false;
        bool heap = false;
        DescriptorPath index{};
        bool operator==(const Descriptor&) const = default;
    };
    std::unordered_map<Value, Descriptor> pointers;
    // A table record cannot be a uint in a phi. Carry its source number on
    // each incoming edge, and use that tag at the access. The tag is local
    // to the join, never an address or a guest descriptor dword.
    std::unordered_map<Value, std::vector<Descriptor>> pointerChoices;
    std::unordered_map<Value, string> choiceTags;
    void rasterSelection(const Operation& op, const ScalarAlu& f) {
        copyOrigins(op, pointers, indices, samplerSlots, dynamicSamplers, pointerChoices,
                    choiceTags);
        propagateIndex(op, f);
        selectOrigins(op, f, [&](Value dst, Value x, Value y, Value test) {
            if (samplerSlots.contains(x) && samplerSlots.contains(y)) {
                samplerSlots[dst] =
                    format("({}?{}:{})", fromValue(test), samplerSlots.at(x), samplerSlots.at(y));
            }
            if (!pointers.contains(x) || !pointers.contains(y)) {
                return;
            }
            pointers[dst] = pointers.at(x);
            pointerChoices[dst] = {pointers.at(x), pointers.at(y)};
            choiceTags[dst] = format("({}?0u:1u)", fromValue(test));
            if (numericWords.contains(x) && numericWords.contains(y)) {
                numericWords.insert(dst);
            }
        });
    }
    void withRasterDescriptor(const Operation& op, Operand ref, const auto& access) {
        auto id = lookup(op.reads, reg(ref));
        auto found = pointerChoices.find(id);
        if (found == pointerChoices.end() || found->second.size() < 2) {
            return access(origin(op, ref));
        }
        validateSelection(op, ref);
        auto tag = choiceTags.contains(id) ? choiceTags.at(id) : name(id);
        conditionalAccess = true;
        for (size_t k = 0; k < found->second.size(); ++k) {
            if (k) {
                lines += "else ";
            }
            if (k + 1 < found->second.size()) {
                lines += format("if({}=={}u)", tag, k);
            }
            lines += "{\n";
            access(found->second[k]);
            lines += "}\n";
        }
        conditionalAccess = false;
    }
    std::unordered_map<Value, Value> samplerWords;
    string descriptorEdge(Value dest, Value src) {
        if (wordReads.contains(dest) &&
            (tableRoots.contains(termOf(src).source.value_or(UINT32_MAX)) ||
             !pointers.contains(src) || numericWords.contains(src))) {
            // Table bases are zero in the table-relative address space.
            // A phi can also receive a computed offset on other paths.
            numericWords.insert(dest);
            return carried(src);
        }
        if (auto slot = samplerSlots.find(src); slot != samplerSlots.end()) {
            samplerSlots[dest] = name(dest);
            return slot->second;
        }
        if (samplerWords.contains(src)) {
            samplerWords[dest] = dest;
            samplerSlots[dest] = name(dest);
            // Every word refers to the same sampler record. Only the first
            // word is a selector; the other words are not the record's bits.
            return samplerSlots.at(samplerWords.at(src));
        }
        auto source = pointers.find(src);
        if (source == pointers.end()) {
            return carried(src);
        }
        auto& choices = pointerChoices[dest];
        auto found = std::ranges::find(choices, source->second);
        auto index = found - choices.begin();
        if (found == choices.end()) {
            choices.push_back(source->second);
        }
        pointers.emplace(dest, source->second);
        return format("{}u", index);
    }
    Descriptor origin(const Operation& op, Operand base) const {
        auto value = lookup(op.reads, reg(base));
        if (auto it = pointers.find(value); it != pointers.end()) {
            return it->second;
        }
        if (auto it = inputs.find(value); it != inputs.end()) {
            if (stage == Program::vs && it->second == 0) {
                return {Descriptor::vertices, 0};
            }
            if (it->second == 8) {
                return {Descriptor::table, 0};
            }
        }
        throw Error("unresolved scalar pointer");
    }
    void note(const Operation& op, Operand dst, Descriptor ptr) {
        pointers.emplace(lookup(op.writes, reg(dst)), ptr);
    }
    unsigned slot(Descriptor d, bool attribute = false) {
        BufferBinding binding{
            d.kind == Descriptor::vertices, d.offset, d.slot, d.direct, attribute, d.heap, d.index};
        auto it = std::ranges::find(result.buffers, binding);
        if (it != result.buffers.end()) {
            return it - result.buffers.begin();
        }
        if (result.buffers.size() >= 64) {
            throw Error("Metal buffer limit");
        }
        result.buffers.push_back(binding);
        return result.buffers.size() - 1;
    }
    bool fetchCall = false;
    void vertexInputs(std::span<const VertexAttribute> attributes) {
        if (stage != Program::vs || attributes.empty()) {
            return;
        }
        for (auto& inst : values.bodies.front().operations) {
            if (inst.machine.name() == "s_swappc_b64") {
                fetchCall = true;
            }
        }
        if (!fetchCall) {
            return;
        }
        for (auto& a : attributes) {
            if (a.usage != 6 || a.row >= 32 || a.vgpr > 252 || !a.mask) {
                throw Error("unsupported vertex attribute");
            }
            auto at = slot({Descriptor::vertices, 0, a.row, false}, true);
            result.formatted |= uint64_t{1} << at;
            // The input layout, including the step rate, is selected by the PSO.
            declarations += format("uint4 "
                                   "attr{0}=fetch(b{0},ranges[2*{0}],attributeOffset(vertexId,"
                                   "instanceId,ranges[2*{0}],ranges[2*{0}+1]));\n",
                                   at);
            for (unsigned k = 0; k < 4; k++) {
                if ((a.mask >> k) & 1u) {
                    hostInputs[firstVector + a.vgpr + k] = format("attr{}[{}]", at, k);
                }
            }
        }
    }
    void fetchShader(const ScalarAlu& f) const {
        if (!fetchCall || f.src[0].kind != Operand::scalar || f.src[0].value != 4 ||
            f.dst.value != 4) {
            throw Error("unknown shader call");
        }
    }
    void lane(const Operation& op, Operand dst, unsigned offset, const string& expression) {
        dst.value += offset;
        dst.words = 1;
        assign(op, dst, expression);
    }
    string load(unsigned at, const string& offset) const {
        return format("read32(b{0},ranges[2*{0}],{1})", at, offset);
    }
    std::unordered_map<Value, bool> coverage;
    void split64(const Operation& op, Operand dst, const string& expr) {
        lane(op, dst, 0, format("uint({})", expr));
        lane(op, dst, 1, format("uint({}>>32u)", expr));
    }
    void constantWord(const Operation& op, Operand dst, unsigned offset, uint32_t n) {
        dst.value += offset;
        if (dst.kind == Operand::scalar && dst.value == 125) {
            return; // NULL discards scalar writes.
        }
        auto id = lookup(op.writes, reg(dst));
        literals[id] = n;
        define(id, format("{}u", n));
    }
    void maskWords(const Operation& op, const ScalarAlu& f) {
        auto width = literalMask(f.src[0]), at = literalMask(f.src[1]);
        if (width && at) {
            uint64_t bits = ((uint64_t{1} << (*width & 63u)) - 1) << (*at & 63u);
            constantWord(op, f.dst, 0, uint32_t(bits));
            constantWord(op, f.dst, 1, uint32_t(bits >> 32u));
        } else {
            split64(op, f.dst, fieldMask64(read(op, f.src[0]), read(op, f.src[1])));
        }
    }
    bool specialWord(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        auto src = f.src[0];
        if (n == "s_bfm_b64") {
            maskWords(op, f);
            return true;
        }
        if (n == "s_cmovk_i32") {
            auto test = fromValue(lookup(op.reads, condition));
            assign(op, f.dst,
                   format("({}?{}u:{})", test, uint32_t(int16_t(f.immediate)), read(op, f.dst)));
            return true;
        }
        if (n == "s_movk_i32") {
            constantWord(op, f.dst, 0, uint32_t(int16_t(f.immediate)));
            return true;
        }
        if (n == "s_bfm_b32" && src.kind == Operand::constant &&
            f.src[1].kind == Operand::constant) {
            auto size = (src.value - 128) & 31u, shift = (f.src[1].value - 128) & 31u;
            if (src.value > 192 || f.src[1].value > 192) {
                throw Error("unsupported bit mask constant");
            }
            constantWord(op, f.dst, 0, ((1u << size) - 1) << shift);
            return true;
        }
        if (n != "s_mov_b32" && n != "s_brev_b32") {
            return false;
        }
        if (src.kind != Operand::constant && src.kind != Operand::literal) {
            return false;
        }
        auto value = src.kind == Operand::literal ? src.value : literal(src.value);
        constantWord(op, f.dst, 0, n == "s_brev_b32" ? __builtin_bitreverse32(value) : value);
        return true;
    }
    // Metal supplies helper invocations for implicit derivatives. Keep the two
    // coverage states symbolic until a shader actually reads their mask bits.
    bool intersectCoverage(const Operation& op, const ScalarAlu& f) {
        if (f.src[1].kind != Operand::scalar || f.src[1].value == 125) {
            return false;
        }
        auto x = lookup(op.reads, reg(f.src[0])), y = lookup(op.reads, reg(f.src[1]));
        if (!coverage.contains(x) || !coverage.contains(y)) {
            return false;
        }
        for (unsigned k = 0; k < f.dst.words; k++) {
            auto out = lookup(op.writes, reg(f.dst) + k);
            coverage[out] = coverage.at(x) && coverage.at(y);
            recordMask(out, k != 0 || maskHigh.contains(x));
        }
        maskScc(op, f.dst);
        return true;
    }
    bool coverageMove(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        auto src = f.src[0];
        if (src.kind != Operand::scalar || src.value == 125) {
            return false;
        }
        if (n == "s_and_b64" || n == "s_and_b32") {
            return intersectCoverage(op, f);
        }
        if (n != "s_mov_b64" && n != "s_mov_b32" && n != "s_wqm_b64" && n != "s_wqm_b32") {
            return false;
        }
        auto id = lookup(op.reads, reg(src));
        if (!coverage.contains(id)) {
            return false;
        }
        bool quad = coverage.at(id) || n.starts_with("s_wqm");
        for (unsigned k = 0; k < f.dst.words; k++) {
            auto out = lookup(op.writes, reg(f.dst) + k);
            coverage[out] = quad;
            recordMask(out, k != 0 || maskHigh.contains(id));
        }
        maskScc(op, f.dst);
        return true;
    }
    std::unordered_map<unsigned, string> textureOffsets;
    void textureWord(Value id, const Descriptor& d, unsigned k) {
        auto word = k % 8;
        if (!wordReads.contains(id)) {
            return;
        }
        if (word >= 6) {
            define(id, "0u");
            numericWords.insert(id);
            return;
        }
        auto base = d.offset - word * 4;
        ImageBinding binding{
            {false, base, d.slot, d.direct, false, d.heap, d.index}, 1, false, true};
        auto ix = textureOffsets.find(d.index.user);
        ImageInfo info;
        if (d.heap && ix != textureOffsets.end()) {
            binding.origin.index = {};
            if (!std::ranges::contains(result.heapTextures, binding)) {
                result.heapTextures.push_back(binding);
            }
            auto at = format("(({}+{}u)>>5u)", ix->second, base);
            result.heapImageWords = true;
            info = viewInfo(result, 0, at);
        } else {
            result.imageWords = true;
            binding.metadataOnly = true;
            info = viewInfo(result, bindImage(result.images, binding, 128));
        }
        define(id, info.metadata(word));
        numericWords.insert(id);
    }
    std::unordered_set<Value> numericWords;
    void resourceLoad(const Operation& op, const ScalarLoad& f) {
        if (f.data.words >= 8 && !uniformIndex(op, f.soffset)) {
            // Preserve a first-active-lane selection and its retry loop. A
            // scalar load alone is not proof of a per-lane waterfall.
            auto key = 129 + lookup(op.writes, reg(f.data));
            textureOffsets[key] = read(op, f.soffset);
            return descriptorLoad(op, f, {Descriptor::table, 0, 0, false, true, {key}});
        }
        auto index = heapIndex(op, f);
        descriptorLoad(op, f, {Descriptor::table, 0, 0, false, true, index.index});
    }
    void descriptorLoad(const Operation& op, const ScalarLoad& f, Descriptor d) {
        rememberView(op);
        if (d.kind == Descriptor::buffer) {
            throw Error("nested descriptor");
        }
        d.offset += unsigned(f.offset);
        if ((f.data.words == 8 || f.data.words == 16) && d.kind == Descriptor::table) {
            for (unsigned k = 0; k < f.data.words; ++k) {
                auto value = d;
                value.offset += k * 4;
                auto id = lookup(op.writes, reg(f.data) + k);
                pointers[id] = value;
                textureWord(id, value, k);
            }
            return;
        }
        if (f.data.words != 4) {
            throw Error("unsupported descriptor width");
        }
        if (d.kind == Descriptor::table) {
            d.kind = Descriptor::buffer;
        }
        note(op, f.data, d);
        auto index = slot(d);
        auto base = lookup(op.writes, reg(f.data));
        if (wordReads.contains(base)) {
            numericWords.insert(base);
            lane(op, f.data, 0, format("ranges[{}][0]", index * 2 + 1));
        }
        for (unsigned k = 1; k < 4; k++) {
            lane(op, f.data, k, format("ranges[{}][{}]", index * 2 + 1, k));
        }
    }
    unsigned image(const Operation& op, const ImageAccess& f, const Descriptor& d) {
        if (d.kind != Descriptor::table) {
            throw Error("texture descriptor");
        }
        bool atomic = op.machine.name().starts_with("image_atomic_");
        bool write = atomic || op.machine.name() == "image_store";
        if (write && d.index.user > 128) {
            throw Error("image write in descriptor loop");
        }
        ImageBinding binding{{false, d.offset, d.slot, d.direct, false, d.heap, d.index},
                             dimension(values, op, f),
                             write,
                             !write,
                             comparisonSample(op.machine.name()),
                             atomic,
                             atomic && wideImage(op.machine.name(), f)};
        // Only a non-returning OR is eligible for the byte-plane backing.
        // GLC consumes the previous pixel and must retain the native path.
        binding.byteOr = op.machine.name() == "image_atomic_or" && !f.cache.glc;
        return bindImage(result.images, binding, 128);
    }
    string sampleCoords(const Operation& op, const ImageAccess& f, unsigned kind,
                        const string& tex) const {
        SampleAddress address{f, firstCoord(op.machine.name(), f)};
        return address.spatial(kind, tex, op.machine.name() == "image_get_lod",
                               [&](Operand a) { return read(op, a); });
    }
    string rasterTexel(const Operation& op, const ImageAccess& f) const {
        auto component = [&](unsigned i) {
            auto src = f.addr[0];
            auto index = f.a16 ? i / 2 : i;
            if (src.words == 1) {
                src = f.addr[index];
            } else {
                src.value += index;
            }
            auto word = read(op, src);
            return f.a16 ? subword(word, 4 + i % 2, false) : word;
        };
        if (singleAxis(f.dim)) {
            return singleAxisCoords(f.dim, false, component);
        }
        if (f.dim == 1) {
            return format("uint2({},{})", component(0), component(1));
        }
        if (f.dim == 2) {
            return format("uint3({},{},{})", component(0), component(1), component(2));
        }
        if (f.dim == 5) {
            return format("uint2({},{}),{}", component(0), component(1), component(2));
        }
        throw Error("raster image load dimension");
    }
    size_t currentRaster = 0;
    struct LimitCheck {
        Value arg, bound;
        bool inverted;
    };
    std::unordered_map<Value, LimitCheck> checks;
    std::optional<DescriptorPath> nextGuard(size_t parent, size_t child, Value phi) const {
        auto& block = values.flow.blocks.at(parent);
        if (block.exit != Block::branch || values.flow.blocks[child].predecessors.size() != 1) {
            return {};
        }
        auto& op = values.bodies[parent].operations.back();
        auto n = op.machine.name();
        if (n != "s_cbranch_scc0" && n != "s_cbranch_scc1") {
            return {};
        }
        auto scc = lookup(op.reads, condition);
        if (!checks.contains(scc)) {
            return {};
        }
        auto [x, y, inverted] = checks.at(scc);
        if (block.targets[(n == "s_cbranch_scc0") != inverted] != child) {
            return {};
        }
        if (!increments.contains(x) || increments.at(x) != phi || !indices.contains(y)) {
            return {};
        }
        return indices.at(y);
    }
    std::optional<DescriptorPath> nextLimit(Value phi) const {
        for (size_t child = currentRaster; child;) {
            auto parent = values.flow.dominator.at(child);
            if (parent >= values.bodies.size() || parent == child) {
                break;
            }
            if (auto limit = nextGuard(parent, child, phi)) {
                return limit;
            }
            child = parent;
        }
        return {};
    }
    string loopArgs, loopTypes, loopParameters, loopInputs;
    string argumentArray(ImageBinding binding, bool sample) {
        auto& user = binding.origin.index.user;
        auto phi = user - 129;
        user = 128;
        if (auto ix = textureOffsets.find(129 + phi); ix != textureOffsets.end()) {
            if (sample) {
                throw Error("unsupported raster heap sampler");
            }
            if (!std::ranges::contains(result.heapTextures, binding)) {
                result.heapTextures.push_back(binding);
            }
            return heapTexture(binding,
                               format("(({}+{}u)>>5u)", ix->second, binding.origin.offset));
        }
        const auto [first, last] = counters.at(phi);
        if (!indices.contains(first) || !indices.contains(last)) {
            throw Error("nonuniform descriptor loop bounds");
        }
        if (result.loopBindings.size() >= 28) {
            throw Error("descriptor loop limit");
        }
        auto slot = unsigned(27 - result.loopBindings.size());
        result.loopBindings.push_back(
            {slot, indices.at(first), indices.at(last), sample, binding, nextLimit(phi)});
        auto kind = sample ? "sampler" : textureDeclaration(binding) + "<float>";
        loopTypes += format("struct Item{}{{{} value;}};\n", slot, kind);
        return format("items{}[{}-{}].value", slot, name(phi), name(first));
    }
    ImageInfo loopView(const Descriptor& d) {
        auto it = textureOffsets.find(d.index.user);
        if (it == textureOffsets.end()) {
            return {};
        }
        return viewInfo(result, 0, format("(({}+{}u)>>5u)", it->second, d.offset));
    }
    std::optional<string> loopImage(const Operation& op, const ImageAccess& f,
                                    const Descriptor& d) {
        if (d.index.user <= 128) {
            return std::nullopt;
        }
        auto n = sampleBase(op.machine.name());
        if (n != "image_sample" && n != "image_sample_lz" && n != "image_sample_l" &&
            n != "image_sample_b" && n != "image_sample_d" && n != "image_sample_d_cl" &&
            !comparisonSample(n) && !gathers(n)) {
            throw Error("descriptor loop " + string(n));
        }
        unsigned kind = dimension(values, op, f);
        auto tex = argumentArray({{false, d.offset, d.slot, false, false, true, d.index},
                                  kind,
                                  false,
                                  true,
                                  comparisonSample(n)},
                                 false);
        auto id = lookup(op.reads, reg(f.sampler));
        string smp;
        float bias = 0;
        if (dynamicSamplers.contains(id) && dynamicSamplers.at(id).index.user > 128) {
            auto& desc = dynamicSamplers.at(id);
            smp = argumentArray({{false, desc.offset, 0, false, false, true, desc.index, true},
                                 kind,
                                 false,
                                 true,
                                 false},
                                true);
        } else {
            auto slot = imageSampler(op, f, result, literals, lines);
            smp = format("smp{}", slot);
            bias = samplerBias(result, slot);
        }
        if (comparisonSample(n)) {
            return compareDepth(op, f, tex, smp, kind, [&](Operand src) { return read(op, src); });
        }
        if (gathers(n)) {
            return gatherTexels(f, tex, smp, kind, op.machine.name().ends_with("_o"),
                                [&](Operand a) { return read(op, a); });
        }
        return format("{}.sample({},{}{})", tex, smp, sampleCoords(op, f, kind, tex),
                      sampleLevel(op, f, kind, bias, tex, loopView(d)) + sampleOffset(op, f));
    }
    string sampleLevel(const Operation& op, const ImageAccess& f, unsigned kind, float bias,
                       const string& tex, const ImageInfo& info) const {
        auto n = sampleBase(op.machine.name());
        SampleAddress address{f, firstCoord(op.machine.name(), f)};
        auto source = [&](Operand a) { return read(op, a); };
        if (n == "image_sample_d" || n == "image_sample_d_cl") {
            return address.gradient(op.machine.name(), kind, tex, source);
        }
        if (metalDimension(kind) == 0) {
            return {}; // Native Metal texture1d has a single level.
        }
        if (explicitLevel(n)) {
            auto lod =
                n == "image_sample_lz" ? "0.0f" : address.coord(coordinateCount(f.dim), source);
            return format(",level({})", info.level(lod));
        }
        if (n == "image_sample_b") {
            return format(",bias({}+({:.8f}f))", address.bias(source), bias);
        }
        if (n != "image_sample") {
            throw Error(string(n));
        }
        return bias == 0 ? "" : format(",bias({:.8f}f)", bias);
    }
    string rasterSample(const Operation& op, const ImageAccess& f, unsigned tex) {
        auto n = op.machine.name();
        auto kind = result.images[tex].dimension;
        auto slot = imageSampler(op, f, result, literals, lines);
        auto coords = sampleCoords(op, f, kind, format("tex{}", tex));
        if (n == "image_get_lod") {
            return format("float4(tex{0}.calculate_clamped_lod(smp{1},{2}),tex{0}.calculate_"
                          "unclamped_lod(smp{1},{2}),0.0f,0.0f)",
                          tex, slot, coords);
        }
        auto info = explicitLevel(n) ? viewInfo(result, tex) : ImageInfo{};
        auto modifier =
            sampleLevel(op, f, kind, samplerBias(result, slot), format("tex{}", tex), info);
        return format("tex{}.sample(smp{},{}{}{})", tex, slot, coords, modifier,
                      sampleOffset(op, f));
    }
    string chosenImage(const Operation& op, const ImageAccess& f) {
        auto id = lookup(op.reads, reg(f.resource));
        auto it = pointerChoices.find(id);
        if (it == pointerChoices.end()) {
            return rasterImage(op, f, origin(op, f.resource));
        }
        validateSelection(op, f.resource);
        auto tag = choiceTags.contains(id) ? choiceTags.at(id) : name(id);
        string expression;
        for (size_t i = 0; i < it->second.size(); ++i) {
            if (i + 1 < it->second.size()) {
                expression += format("{}=={}u?", tag, i);
            }
            expression += rasterImage(op, f, it->second[i]);
            if (i + 1 < it->second.size()) {
                expression += ':';
            }
        }
        return expression;
    }
    string rasterRead(const Operation& op, const ImageAccess& f, unsigned tex) {
        auto n = op.machine.name();
        if (n == "image_get_resinfo") {
            auto mip = read(op, SampleAddress{f, 0}.word(0));
            auto shape =
                viewShape(viewInfo(result, tex), tex, f.dim, f.a16 ? subword(mip, 4, false) : mip);
            return format("as_type<float4>(uint4({},{},{},{}))", shape[0], shape[1], shape[2],
                          shape[3]);
        }
        auto coords = rasterTexel(op, f);
        string condition;
        if (volumeAccess(f)) {
            auto bounds = format("volumeBounds({},tex{}.get_depth())",
                                 viewInfo(result, tex).volumeWord(), tex);
            condition = format("{}.z<{}.y", coords, bounds);
            coords = format("({}+uint3(0u,0u,{}.x))", coords, bounds);
        }
        if (n == "image_load_mip") {
            SampleAddress address{f, 0};
            unsigned index = coordinateCount(f.dim);
            auto mip = read(op, address.word(f.a16 ? index / 2 : index));
            coords += "," + (f.a16 ? subword(mip, 4 + index % 2, false) : mip);
        }
        auto readTexel = format("tex{}.read({})", tex, coords);
        return condition.empty() ? readTexel : format("({}?{}:float4(0.f))", condition, readTexel);
    }
    string rasterImage(const Operation& op, const ImageAccess& f, const Descriptor& d) {
        if (auto loop = loopImage(op, f, d)) {
            return *loop;
        }
        auto n = op.machine.name();
        auto tex = image(op, f, d);
        if (comparisonSample(n)) {
            return compareDepth(op, f, format("tex{}", tex),
                                format("smp{}", imageSampler(op, f, result, literals, lines)),
                                result.images[tex].dimension,
                                [&](Operand src) { return read(op, src); });
        }
        if (n == "image_load" || n == "image_load_mip" || n == "image_get_resinfo") {
            return rasterRead(op, f, tex);
        }
        if (gathers(n)) {
            return gatherTexels(f, format("tex{}", tex),
                                format("smp{}", imageSampler(op, f, result, literals, lines)),
                                result.images[tex].dimension, n.ends_with("_o"),
                                [&](Operand src) { return read(op, src); });
        }
        if (f.dim > 5) {
            throw Error("image sampling mode");
        }
        return rasterSample(op, f, tex);
    }
    void rasterImageAtomic(const Operation& op, const ImageAccess& f, unsigned tex,
                           const string& pos, const string& prior) {
        // Non-GLC atomics consume the data VGPRs without defining them.
        auto n = op.machine.name();
        if (f.d16 || !f.dmask || std::popcount(f.dmask) > 2) {
            throw Error(string(n));
        }
        auto low = read(op, f.data);
        if (result.images[tex].wideAtomic) {
            if (n != "image_atomic_umax") {
                throw Error(string(n));
            }
            auto high = f.data;
            ++high.value;
            lines += wideImageMaximum(result, tex, pos, low, read(op, high), "pixelLane",
                                      metalDimension(f.dim), prior);
            simdLane |= result.atomicLocks;
            lines += "}\n";
            return;
        }
        auto fn = imageAtomicFunction(n);
        auto call = format("tex{}.atomic_fetch_{}({},uint4({},0u,0u,0u))", tex, fn, pos, low);
        lines += (prior.empty() ? call : prior + ".x=" + call + ".x") + ";}\n";
    }
    string rasterPosition(const Operation& op, const ImageAccess& f, unsigned tex) {
        auto coords = rasterTexel(op, f);
        unsigned kind = metalDimension(f.dim);
        if (kind == 5) {
            coords = format("uint3({})", coords);
        }
        lines += format("auto pos={};", coords);
        if (volumeAccess(f)) {
            auto info = viewInfo(result, tex);
            lines += format("uint2 bounds=volumeBounds({},tex{}.get_depth());bool "
                            "inside=pos.z<bounds.y;pos.z+=bounds.x;",
                            info.volumeWord(), tex);
            lines += format("if(inside&&all(pos.xy<uint2(tex{0}.get_width(),tex{0}.get_height())))",
                            tex);
        } else if (kind == 1) {
            lines += format("if(all(pos<uint2(tex{0}.get_width(),tex{0}.get_height())))", tex);
        } else {
            auto depth = kind == 5 ? "array_size" : "depth";
            lines += format(
                "if(all(pos<uint3(tex{0}.get_width(),tex{0}.get_height(),tex{0}.get_{1}())))", tex,
                depth);
        }
        return kind == 5 ? "pos.xy,pos.z" : "pos";
    }
    void rasterImageWrite(const Operation& op, const ImageAccess& f, const Descriptor& d) {
        auto exec = laneMask(lookup(op.reads, 126));
        if (!exec || f.dim == 3 || f.dim > 5) {
            throw Error(string(op.machine.name()));
        }
        auto tex = image(op, f, d);
        string prior;
        if (result.images[tex].atomic && f.cache.glc) {
            prior = format("oldPixel{}", op.machine.offset);
            lines += "uint2 " + prior + "=uint2(0u);\n";
        }
        lines += format("if(({})&&!simd_is_helper_thread()){{", *exec);
        auto pos = rasterPosition(op, f, tex);
        if (result.images[tex].atomic) {
            rasterImageAtomic(op, f, tex, pos, prior);
            if (!prior.empty()) {
                lane(op, f.data, 0, prior + ".x");
                if (result.images[tex].wideAtomic) {
                    lane(op, f.data, 1, prior + ".y");
                }
            }
            return;
        }
        auto pixel = storeTexel(f, [&](unsigned k) {
            auto data = f.data;
            data.value += k;
            return read(op, data);
        });
        lines += format("tex{}.write({},{});}}\n", tex, pixel, pos);
    }
    static bool vertexReads(Name n) {
        constexpr Name explicitLod[] = {"image_load",     "image_load_mip",   "image_get_resinfo",
                                        "image_sample_l", "image_sample_lz",  "image_sample_c_lz",
                                        "image_sample_d", "image_sample_d_cl"};
        return std::ranges::contains(explicitLod, sampleBase(n)) || gathers(n);
    }
    void emit(const Operation& op, ImageAccess f) {
        imageMask(op.machine.name(), f);
        auto n = op.machine.name();
        bool vertexLoad = stage == Program::vs && vertexReads(n);
        if ((stage != Program::ps && !vertexLoad) || f.tfe || f.lwe) {
            throw Error("image sampling mode");
        }
        if (n.starts_with("image_atomic_") || n == "image_store") {
            return withRasterDescriptor(op, f.resource,
                                        [&](const Descriptor& d) { rasterImageWrite(op, f, d); });
        }
        auto sampled = format("sample{}", lookup(op.writes, reg(f.data)));
        lines += format("float4 {}={};\n", sampled, chosenImage(op, f));
        imageResults(f, gathers(op.machine.name()), sampled,
                     [&](unsigned k, const string& x) { lane(op, f.data, k, x); });
    }
    bool builtRasterView(const Operation& op, const auto& f, Operand base) {
        auto built = computedView(op, base, pointers, pointerChoices);
        if (!built) {
            return false;
        }
        result.globalMemory = true;
        auto source = [&](Operand a) { return read(op, a); };
        auto load = [&](unsigned k, const string& address) {
            lane(op, f.data, k, format("guestRead(memoryMap,{})", address));
        };
        if constexpr (std::is_same_v<std::decay_t<decltype(f)>, ScalarLoad>) {
            scalarView(f, *built, source, load);
        } else {
            viewWords(f, *built, source, load);
        }
        return true;
    }
    void loadConstants(const Operation& op, const ScalarLoad& f, Descriptor d) {
        if (d.kind != Descriptor::buffer) {
            throw Error("expected buffer descriptor");
        }
        auto at = slot(d);
        indexFromBuffer(op, f, at);
        bool fixed = f.soffset.value == 125;
        auto base = fixed ? "0u" : read(op, f.soffset);
        for (unsigned i = 0; i < f.data.words; ++i) {
            auto delta = unsigned(f.offset) + 4 * i;
            if (fixed && !d.heap && !d.direct && frameSecondsAt == delta) {
                result.frameSeconds = true;
                lane(op, f.data, i, "roots[127]");
            } else {
                lane(op, f.data, i, load(at, format("({}+{}u)", base, delta)));
            }
        }
    }
    void codeRead(const Operation& op, Operand dst, uint32_t base, const string& address) {
        firstCodeByte = std::min(firstCodeByte, base & ~3u);
        for (unsigned k = 0; k < dst.words; ++k) {
            lane(op, dst, k, format("codeDword({}+{}u)", address, 4 * k));
        }
    }
    void loadGuest(const Operation& op, Operand dst, Operand base, Operand index, int32_t offset) {
        auto high = base;
        high.value++;
        auto address =
            format("((ulong({})|(ulong({}&65535u)<<32u))+{}ul+ulong({}))", read(op, base),
                   read(op, high), uint64_t(int64_t(offset)), read(op, index));
        result.globalMemory = true;
        for (unsigned k = 0; k < dst.words; k++) {
            lane(op, dst, k, format("guestRead(memoryMap,{}+{}u)", address, 4 * k));
        }
    }
    void emit(const Operation& op, const FlatAccess& f) {
        auto n = op.machine.name();
        if (f.lds || !n.starts_with("global_load_dword")) {
            throw Error(string(n));
        }
        if (f.saddr.value != 125) {
            return loadGuest(op, f.dst, f.saddr, f.addr, f.offset);
        }
        if (auto base = codeOffset(op, f.addr)) {
            auto offset = uint32_t(f.offset);
            return codeRead(op, f.dst, *base + offset,
                            format("({}+{}u)", read(op, f.addr), offset));
        }
        loadGuest(op, f.dst, f.addr, f.saddr, f.offset);
    }
    bool rasterMemory(const Operation& op, const ScalarLoad& f) {
        auto id = lookup(op.reads, reg(f.base));
        if (pointers.contains(id) || pointerChoices.contains(id)) {
            return false;
        }
        if (auto input = inputs.find(id);
            input != inputs.end() && !std::ranges::contains(result.memoryInputs, input->second) &&
            !indices.contains(id)) {
            return false;
        }
        loadGuest(op, f.data, f.base, f.soffset, f.offset);
        return true;
    }
    void emit(const Operation& op, const ScalarLoad& inputLoad) {
        auto f = tableLoad(op, inputLoad, pointers);
        if (auto base = codeOffset(op, f.base);
            base && op.machine.name().starts_with("s_load_dword")) {
            auto offset = uint32_t(f.offset);
            return codeRead(op, f.data, *base + offset,
                            format("({}+{}+{}u)", read(op, f.base), read(op, f.soffset), offset));
        }
        if (f.soffset.kind != Operand::scalar) {
            throw Error("invalid SMEM register");
        }
        auto name = op.machine.name();
        if (name.starts_with("s_buffer_load_dword")) {
            if (builtRasterView(op, f, f.base)) {
                return;
            }
            return withRasterDescriptor(op, f.base,
                                        [&](const Descriptor& d) { loadConstants(op, f, d); });
        }
        if (!name.starts_with("s_load_dword")) {
            throw Error(string(name));
        }
        if (rasterMemory(op, f)) {
            return;
        }
        auto d = origin(op, f.base);
        if (d.kind == Descriptor::resourceHeap) {
            return resourceLoad(op, f);
        }
        if (d.kind == Descriptor::samplerHeap) {
            auto first = lookup(op.writes, reg(f.data));
            for (unsigned k = 1; k < f.data.words; ++k) {
                samplerWords[lookup(op.writes, reg(f.data) + k)] = first;
            }
            samplerLoad(op, f, read(op, f.soffset));
            samplerData(op, f, result,
                        [&](unsigned k, const string& expr) { lane(op, f.data, k, expr); });
            return;
        }
        if (f.offset < 0 || f.soffset.value != 125) {
            throw Error("dynamic scalar offset");
        }
        descriptorLoad(op, f, d);
    }
    void rasterBufferWrite(const Operation& op, const BufferAccess& f, unsigned at,
                           const string& offset) {
        auto n = op.machine.name();
        auto exec = laneMask(lookup(op.reads, 126));
        if (!exec) {
            throw Error("buffer write with unknown EXEC mask");
        }
        result.writableBuffers |= uint64_t{1} << at;
        // Only fragment shaders have helper lanes. Vertex stores still respect EXEC.
        auto guard =
            stage == Program::ps ? format("(({})&&!simd_is_helper_thread())", *exec) : *exec;
        auto data = [&](unsigned i) {
            auto src = f.data;
            src.value += i;
            return read(op, src);
        };
        if (n.starts_with("buffer_atomic_")) {
            auto call = bufferAtomicCall(n, at, offset, data);
            if (f.cache.glc) {
                return lane(op, f.data, 0, format("({}?{}:{})", guard, call, data(0)));
            }
            lines += format("if({}){};\n", guard, call);
            return;
        }
        lines += "if(" + guard + ")";
        if (n.starts_with("buffer_store_format_")) {
            result.formatted |= uint64_t{1} << at;
            lines += typedStore(n, f, at, offset, [&](Operand src) { return read(op, src); });
        } else {
            lines += rawBufferStore(n, at, offset, f.data.words, data);
        }
    }
    void emit(const Operation& op, const BufferAccess& access) {
        if (op.machine.name().ends_with("_inv")) {
            return;
        }
        auto f = bufferView(op, access);
        if (f.lds || f.tfe) {
            throw Error("unsupported buffer addressing");
        }
        if (op.machine.name().starts_with("buffer_load_dword") &&
            builtRasterView(op, f, f.resource)) {
            return;
        }
        withRasterDescriptor(op, f.resource,
                             [&](const Descriptor& d) { rasterBuffer(op, f, slot(d)); });
    }
    void rasterBuffer(const Operation& op, const BufferAccess& f, unsigned at) {
        auto offset = bufferOffset(f, at, [&](Operand src) { return read(op, src); });
        auto n = op.machine.name();
        if (n.starts_with("buffer_atomic_") || n.starts_with("buffer_store_")) {
            return rasterBufferWrite(op, f, at, offset);
        }
        if (auto word = narrowLoad(n, at, offset)) {
            return lane(op, f.data, 0, *word);
        }
        if (op.machine.name().starts_with("buffer_load_dword")) {
            for (unsigned i = 0; i < f.data.words; ++i) {
                lane(op, f.data, i, load(at, format("{}+{}u", offset, 4 * i)));
            }
            return;
        }
        if (op.machine.name().starts_with("buffer_load_format_")) {
            auto components = format("components{}", lookup(op.writes, reg(f.data)));
            typedLoad(n, f, at, offset, components, lines,
                      [&](unsigned k, const string& word) { lane(op, f.data, k, word); });
            result.formatted |= uint64_t{1} << at;
            return;
        }
        if (!op.machine.name().starts_with("tbuffer_load_format_")) {
            throw Error("typed store in raster stage");
        }
        TypedFormat::decode(f.format).load(
            n, at, offset, [&](unsigned i, const string& word) { lane(op, f.data, i, word); });
    }
    bool moveAddress(const Operation& op, const ScalarAlu& f) {
        // SMEM uses 40-bit addresses. Stripping the tag bits from the high
        // word leaves the same descriptor base, even after a pair move.
        bool untag = op.machine.name() == "s_bfe_u32" && f.src[1].kind == Operand::literal &&
                     f.src[1].value == (8u << 16);
        if ((!untag && op.machine.name() != "s_mov_b32") || f.src[0].kind != Operand::scalar) {
            return false;
        }
        auto source = lookup(op.reads, reg(f.src[0]));
        if (auto it = pointers.find(source); it != pointers.end()) {
            if (numericWords.contains(source)) {
                auto id = lookup(op.writes, reg(f.dst));
                numericWords.insert(id);
                define(id, fromValue(source));
            }
            note(op, f.dst, it->second);
            return true;
        }
        if (indices.contains(source)) {
            return false;
        }
        if (auto it = inputs.find(source);
            it != inputs.end() && (it->second == 8 || it->second == 9)) {
            // Low and high dwords of a table pointer may be moved independently.
            note(op, f.dst, {Descriptor::table, 0});
            return true;
        }
        return false;
    }
    bool hasHardware = false;
    void pairMove(const Operation& op, const ScalarAlu& f) {
        auto low = f.src[0];
        if (low.kind == Operand::literal || low.kind == Operand::constant) {
            auto word = low.kind == Operand::literal ? low.value : literal(low.value);
            constantWord(op, f.dst, 0, word);
            constantWord(op, f.dst, 1,
                         low.kind == Operand::constant && int32_t(word) < 0 ? ~0u : 0u);
            return;
        }
        auto high = f.dst;
        ++high.value;
        if (low.kind == Operand::scalar && low.value != 125) {
            auto value = lookup(op.reads, reg(low));
            if (pointers.contains(value) || isTable(value)) {
                auto ptr = origin(op, low);
                note(op, f.dst, ptr);
                note(op, high, ptr);
                return;
            }
        }
        lane(op, f.dst, 0, read(op, low));
        if (low.kind == Operand::scalar && low.value != 125) {
            ++low.value;
            lane(op, f.dst, 1, read(op, low));
        } else {
            lane(op, f.dst, 1, "0u");
        }
    }
    bool isTable(Value value) const {
        auto it = inputs.find(value);
        return it != inputs.end() && ((stage == Program::vs && it->second == 0) || it->second == 8);
    }
    void ensureHardware() {
        if (!hasHardware) {
            declarations += "uint hw[22]={};\n";
            hasHardware = true;
        }
    }
    void hardware(const Operation& op, const ScalarAlu& f) {
        ensureHardware();
        HardwareField field(f);
        if (op.machine.name() == "s_getreg_b32") {
            return assign(op, f.dst, field.load());
        }
        lines += field.write(f, read(op, f.src[0]));
    }
    void compareWaveMasks(const Operation& op, const ScalarAlu& f, Name n) {
        auto x = laneMask(op, f.src[0]), y = laneMask(op, f.src[1]);
        string different;
        if (x && y) {
            different = format("simd_any(({})!=({}))", *x, *y);
        } else {
            auto readPart = [&](Operand a) { return read(op, a); };
            different = format("(({}!={})||({}!={}))", readPart(f.src[0]), readPart(f.src[1]),
                               highWord(f.src[0], readPart), highWord(f.src[1], readPart));
        }
        define(lookup(op.writes, condition),
               format("uint({}{})", n == "s_cmp_eq_u64" ? "!" : "", different));
    }
    void rasterCompare(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        if (n == "s_cmp_eq_u64" || n == "s_cmp_lg_u64") {
            return compareWaveMasks(op, f, n);
        }
        auto x = read(op, f.src[0]),
             y = n.starts_with("s_cmpk_") ? compareImmediate(n, f) : read(op, f.src[1]);
        auto high = [&] { return highWord(f.src[0], [&](Operand a) { return read(op, a); }); };
        auto test = n.starts_with("s_bitcmp") ? testBit(n, x, y, high) : comparison(n, x, y);
        define(lookup(op.writes, condition), "uint(" + test + ")");
    }
    void emit(const Operation& op, const ScalarAlu& f) {
        auto mnemonic = op.machine.name();
        static constexpr Name hints[] = {
            "s_endpgm",  "s_endpgm_ordered_ps_done", "s_inst_prefetch", "s_clause", "s_setprio",
            "s_waitcnt", "s_waitcnt_depctr",         "s_nop",           "s_version"};
        if (std::ranges::find(hints, mnemonic) != std::end(hints)) {
            return;
        }
        if (mnemonic == "s_branch" || mnemonic.starts_with("s_cbranch_")) {
            return;
        }
        rasterSelection(op, f);
        if (coverageMove(op, f) || specialWord(op, f) || scalarMask(op, f)) {
            return;
        }
        if (mnemonic == "s_swappc_b64") {
            return fetchShader(f);
        }
        if (scalarTest(mnemonic)) {
            return rasterCompare(op, f);
        }
        if (mnemonic == "s_mov_b64") {
            return pairMove(op, f);
        }
        if (mnemonic == "s_setreg_imm32_b32" || mnemonic == "s_setreg_b32" ||
            mnemonic == "s_getreg_b32") {
            return hardware(op, f);
        }
        if (f.dst.value == 124 && mnemonic == "s_mov_b32") {
            // Interpolation consumes M0 implicitly, but relative moves index
            // VGPRs with the actual scalar value, including across branches.
            if (wordReads.contains(lookup(op.writes, 124))) {
                assign(op, f.dst, read(op, f.src[0]));
            }
            return;
        }
        if (moveAddress(op, f)) {
            return;
        }
        scalarArithmetic(op, f, mnemonic);
    }
    bool rasterLogic(const Operation& op, const ScalarAlu& f, Name n) {
        if (!f.src[0] || (!n.ends_with("_b32") && !n.ends_with("_b64"))) {
            return false;
        }
        if (scalarLogic(n, "", "").empty()) {
            return false;
        }
        auto source = [&](Operand a) { return read(op, a); };
        auto half = [&](Operand a, unsigned k) {
            if (!a) {
                return string{};
            }
            return k ? highWord(a, source) : source(a);
        };
        string flags;
        for (unsigned k = 0; k < f.dst.words; ++k) {
            lane(op, f.dst, k, scalarLogic(n, half(f.src[0], k), half(f.src[1], k)));
            if (k) {
                flags += "|";
            }
            flags += name(lookup(op.writes, reg(f.dst) + k));
        }
        define(lookup(op.writes, condition), format("uint(({})!=0u)", flags));
        return true;
    }
    void scalarArithmetic(const Operation& op, const ScalarAlu& f, Name n) {
        if (n == "s_round_mode") {
            ensureHardware();
            lines += setRounding(f);
            return;
        }
        if (n == "s_getpc_b64") {
            if (codeOffsets.empty()) {
                findCodeAddresses(values);
            }
            lane(op, f.dst, 0, format("{}u", op.machine.end()));
            return lane(op, f.dst, 1, "0u");
        }
        if (n == "s_addc_u32" || n == "s_subb_u32") {
            auto a = read(op, f.src[0]), b = read(op, f.src[1]),
                 carry = fromValue(lookup(op.reads, condition));
            auto sign = n == "s_addc_u32" ? "+" : "-";
            auto id = lookup(op.writes, reg(f.dst));
            lines += format("ulong sum{0}=ulong({1}){2}ulong({3}){2}ulong({4});\n", id, a, sign, b,
                            carry);
            define(id, format("uint(sum{})", id));
            return define(lookup(op.writes, condition), format("uint(sum{}>0xfffffffful)", id));
        }
        if (scalarPairOp(n)) {
            return rasterPair(op, f, n);
        }
        if (!rasterLogic(op, f, n)) {
            scalarMath(op, f, n);
        }
    }
    void rasterPair(const Operation& op, const ScalarAlu& f, Name n) {
        auto value = scalarPair(n, f, [&](Operand a) { return read(op, a); });
        auto id = lookup(op.writes, reg(f.dst));
        lines += format("ulong pair{}={};\n", id, value);
        split64(op, f.dst, format("pair{}", id));
        if (pairStatus(n)) {
            define(lookup(op.writes, condition), format("uint(pair{}!=0ul)", id));
        }
    }
    void pairSelect(const Operation& op, const ScalarAlu& f) {
        auto test = fromValue(lookup(op.reads, condition));
        auto high = [&](Operand src) {
            return highWord(src, [&](Operand a) { return read(op, a); });
        };
        lane(op, f.dst, 0, format("({}?{}:{})", test, read(op, f.src[0]), read(op, f.src[1])));
        if (f.dst.words == 2) {
            lane(op, f.dst, 1, format("({}?{}:{})", test, high(f.src[0]), high(f.src[1])));
        }
    }
    void emitAdd(const Operation& op, Operand dst, Name mnemonic, const string& a,
                 const string& b) {
        IntegerAdd add(mnemonic);
        auto id = lookup(op.writes, reg(dst));
        if (shiftedAdd(mnemonic)) {
            lines += format("ulong sum{}={};\n", id, shiftSum(mnemonic, a, b));
            define(id, format("uint(sum{})", id));
            return define(lookup(op.writes, condition), format("uint(sum{}>0xfffffffful)", id));
        }
        define(id, add.expression(a, b));
        define(lookup(op.writes, condition), "uint(" + add.status(a, b, name(id)) + ")");
    }
    string scalarBitValue(const Operation& op, const ScalarAlu& f, Name mnemonic,
                          const std::array<string, 3>& args) const {
        if (f.src[0].words == 2 && f.dst.words == 1) {
            auto hi = highWord(f.src[0], [&](Operand a) { return read(op, a); });
            return scalarPairBits(mnemonic, args[0], hi);
        }
        return scalarBits(mnemonic, args[0], args[1], [&] { return read(op, f.dst); });
    }
    void scalarMath(const Operation& op, const ScalarAlu& f, Name mnemonic) {
        if (!f.dst || f.dst.value == 125) {
            throw Error(string(mnemonic));
        }
        std::array<string, 3> args;
        for (unsigned i = 0; i < 2; ++i) {
            if (f.src[i]) {
                args[i] = read(op, f.src[i]);
            }
        }
        if (mnemonic.starts_with("s_cmov_")) {
            auto retained = f;
            retained.src[1] = f.dst;
            return pairSelect(op, retained);
        }
        auto expression = scalarBitValue(op, f, mnemonic, args);
        if (!expression.empty()) {
            assign(op, f.dst, expression);
            if (bitCondition(mnemonic)) {
                define(lookup(op.writes, condition), format("uint({}!=0u)", expression));
            }
            return;
        }
        if (mnemonic == "s_cselect_b32") {
            return assign(
                op, f.dst,
                format("({}?{}:{})", fromValue(lookup(op.reads, condition)), args[0], args[1]));
        }
        if (addOperation(mnemonic) || shiftedAdd(mnemonic)) {
            return emitAdd(op, f.dst, mnemonic, args[0], args[1]);
        }
        if (mnemonic == "s_mulk_i32") {
            return assign(op, f.dst,
                          format("({}*{}u)", read(op, f.dst), uint32_t(int16_t(f.immediate))));
        }
        if (mnemonic == "s_addk_i32") {
            return emitAdd(op, f.dst, mnemonic, read(op, f.dst),
                           format("{}u", uint32_t(int16_t(f.immediate))));
        }
        if (mnemonic == "s_cselect_b64") {
            return pairSelect(op, f);
        }
        scalarResult(op, f.dst, mnemonic, args);
    }
    void scalarResult(const Operation& op, Operand dst, Name n, const std::array<string, 3>& args) {
        if (scalarExtremum(n)) {
            auto test = lookup(op.writes, condition);
            define(test, "uint(" + preferFirst(n, args[0], args[1]) + ")");
            return assign(op, dst, format("({}?{}:{})", name(test), args[0], args[1]));
        }
        auto value = n == "s_ashr_i32" ? packedMath("v_ashrrev_i32", args[1], args[0], "")
                                       : aluExpression(n, args);
        assign(op, dst, value);
        if (std::ranges::contains(op.writes, condition, &Binding::reg)) {
            define(lookup(op.writes, condition),
                   format("uint({}!=0u)", name(lookup(op.writes, reg(dst)))));
        }
    }
    string target(const Export& e) {
        if (stage == Program::vs && e.target == 12) {
            return "out.position";
        }
        if (stage == Program::vs && e.target >= 32) {
            auto row = signatureRow(e.target - 32, outputLayout, &ParameterOutput::target);
            result.parameters |= 1u << row;
            return format("out.p{}", row);
        }
        if (stage == Program::ps && e.target < 8) {
            result.targets |= 1u << e.target;
            return format("out.c{}", e.target);
        }
        throw Error(format("unhandled export {}", e.target));
    }
    uint8_t depthOutputs = 0;
    bool earlyDepth = false;
    void depthExport(const Operation& op, const Export& f) {
        if (f.compressed || f.src[3]) {
            throw Error("invalid depth export");
        }
        if (f.src[0]) {
            depthOutputs |= 1;
            lines += "out.depth=" + real(read(op, f.src[0])) + ";\n";
        }
        if (f.src[1]) {
            depthOutputs |= 2;
            lines += "out.stencil=" + read(op, f.src[1]) + "&255u;\n";
        }
        if (f.src[2]) {
            depthOutputs |= 4;
            lines += "out.coverage=" + read(op, f.src[2]) + ";\n";
        }
    }
    void exportCoverage(const Operation& op, const Export& f) {
        // Final null exports carry coverage even without an explicit valid mask.
        if (stage != Program::ps || !(f.vm || (f.target == 9 && f.done))) {
            return;
        }
        // An EXEC branch tests the whole wave. When some pixels survive,
        // masked lanes must still discard all color and depth outputs.
        auto active = laneMask(lookup(op.reads, 126));
        if (!active) {
            throw Error("unresolved pixel export mask");
        }
        if (*active != "true") {
            lines += format("if(!({}))discard_fragment();\n", *active);
        }
    }
    unsigned vertexClipCount = 0;
    void positionDistances(const Operation& op, const Export& f) {
        unsigned start = (f.target - 13) * 4;
        for (unsigned i = 0; i < 4; i++) {
            if (f.src[i]) {
                vertexClipCount = std::max(vertexClipCount, start + i + 1);
                lines += format("out.clip[{}]={};\n", start + i, real(read(op, f.src[i])));
            }
        }
    }
    bool vertexHalf(const Operation& op, const Export& f) {
        auto it = std::ranges::find(outputLayout, f.target - 32, &ParameterOutput::target);
        if (it == outputLayout.end() || !(it->flags & 1)) {
            return false;
        }
        halfExports(f, *it, [&](unsigned row, unsigned col, Operand input, unsigned side) {
            // A separately exported row owns its channels, even if it follows
            // a packed row in the signature and fills the latter's padding.
            if (row != it->row && std::ranges::contains(outputLayout, row, &ParameterOutput::row)) {
                return;
            }
            result.parameters |= 1u << row;
            halfRows |= 1u << row;
            lines +=
                format("out.p{}[{}]=as_type<half2>({})[{}];\n", row, col, read(op, input), side);
        });
        return true;
    }
    void emit(const Operation& op, const Export& f) {
        if (stage == Program::vs && f.target >= 32 && vertexHalf(op, f)) {
            return;
        }
        if (stage == Program::vs && (f.target == 13 || f.target == 14)) {
            return positionDistances(op, f);
        }
        exportCoverage(op, f);
        if (f.target == 9) {
            return;
        }
        if (stage == Program::ps && f.target == 8) {
            return depthExport(op, f);
        }
        string dest = target(f);
        for (unsigned i = 0; i < 4; i++) {
            if (!f.src[i]) {
                continue;
            }
            string value = read(op, f.src[i]);
            string converted =
                f.compressed ? format("float(as_type<half2>({})[{}])", value, i % 2) : real(value);
            lines += format("{}[{}]={};\n", dest, i, converted);
            if (f.target == 12) {
                position |= 1 << i;
            }
        }
    }
    template <typename T> void emit(const Operation& op, const T&) {
        throw Error(string(op.machine.name()));
    }
    string vertexArguments() const {
        string args = ",instanceId";
        for (size_t i = 0; i < result.images.size(); ++i) {
            args += format(",tex{}", i);
        }
        args += samplerArguments(result, false, true);
        if (result.imageWords) {
            args += ",imageWords";
        }
        if (result.globalMemory) {
            args += ",memoryMap";
        }
        if (!result.heapTextures.empty()) {
            args += ",textureHeap";
        }
        if (result.heapSamplers) {
            args += ",samplerHeap";
        }
        if (result.atomicLocks) {
            args += ",atomicLocks";
        }
        if (result.needsRoots()) {
            args += ",roots";
        }
        if (result.bufferTable) {
            return args + ",views";
        }
        if (!result.buffers.empty()) {
            args += ",ranges";
        }
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            args += format(",b{}", i);
        }
        return args;
    }
    string rectangle() const {
        string signature = "vertex Raster guest_rectangle(uint vertexId [[vertex_id]],uint "
                           "instanceId [[instance_id]],constant uint& start [[buffer(29)]]" +
                           resources() + loopArgs + "){\n";
        auto args = vertexArguments() + loopInputs;
        signature += "uint first=start+3u*(vertexId/6u);Raster corner[3];\n";
        for (unsigned i = 0; i < 3; ++i) {
            signature += format("corner[{0}]=runVertex(first+{0}u{1});\n", i, args);
        }
        signature += R"(
    float2 a=corner[0].position.xy, b=corner[1].position.xy,c=corner[2].position.xy;
    float ab=distance_squared(a,b),ac=distance_squared(a,c),bc=distance_squared(b,c);
    uint right=bc>=ab&&bc>=ac?0u:(ab>ac&&ab>bc?2u:1u);
    Raster r=corner[right],u=corner[(right+1u)%3u],v=corner[(right+2u)%3u];
    switch(vertexId%6u){case 0:return r;case 1:case 4:return u;case 2:case 3:return v;}
    r.position=u.position+v.position-r.position;
)";
        for (unsigned i = 0; i < 32; ++i) {
            if ((result.parameters >> i) & 1) {
                signature += format("r.p{0}=u.p{0}+v.p{0}-r.p{0};\n", i);
            }
        }
        for (unsigned i = 0; i < vertexClipCount; ++i) {
            signature += format("r.clip[{0}]=u.clip[{0}]+v.clip[{0}]-r.clip[{0}];\n", i);
        }
        return signature + "return r;}\n";
    }
    string textureArguments(bool annotations) const {
        string signature;
        for (size_t i = 0; i < result.images.size(); i++) {
            auto type = result.images[i].atomic ? heapAccess(result.images[i], result.atomicLocks)
                        : result.images[i].writable ? "float,access::write"
                                                    : "float";
            signature += format(",{}<{}> tex{}", textureDeclaration(result.images[i]), type, i);
            if (annotations) {
                signature += format(" [[texture({})]]", i);
            }
        }
        signature += samplerArguments(result, annotations);
        appendHeapArguments(signature, annotations);
        if (result.atomicLocks) {
            signature += ",device atomic_uint* atomicLocks";
            if (annotations) {
                signature += " [[buffer(21)]]";
            }
        }
        return signature;
    }
    void appendHeapArguments(string& signature, bool annotations) const {
        if (result.imageWords) {
            signature += ",device const uint4* imageWords";
            if (annotations) {
                signature += " [[buffer(23)]]";
            }
        }
        if (result.globalMemory) {
            signature += ",device const GuestSpan* memoryMap";
            if (annotations) {
                signature += " [[buffer(26)]]";
            }
        }
        if (!result.heapTextures.empty()) {
            signature += annotations ? textureParameter : ",device const TextureHeap* textureHeap";
        }
        if (result.heapSamplers) {
            signature += ",device const SamplerHeap* samplerHeap";
            if (annotations) {
                signature += " [[buffer(25)]]";
            }
        }
    }
    string resources(bool annotations = true) const {
        auto signature = textureArguments(annotations);
        if (result.needsRoots()) {
            signature +=
                annotations ? ",constant uint* roots [[buffer(28)]]" : ",constant uint* roots";
        }
        if (result.bufferTable) {
            return signature + ",device const BufferEntry* views" +
                   (annotations ? " [[buffer(24)]]" : "");
        }
        if (result.buffers.empty()) {
            return signature;
        }
        signature +=
            annotations ? ",constant uint4* ranges [[buffer(30)]]" : ",constant uint4* ranges";
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            auto qualifier = (result.writableBuffers >> i) & 1u ? "" : "const ";
            signature += format(",device {}uchar* b{}", qualifier, i);
            if (annotations) {
                signature += format(" [[buffer({})]]", i);
            }
        }
        return signature;
    }
    string vertex() const {
        if (position != 15) {
            throw Error("incomplete position");
        }
        string signature = loopTypes + "struct Raster{float4 position [[position]];\n";
        if (vertexClipCount) {
            signature += format("float clip [[clip_distance]] [{}];\n", vertexClipCount);
        }
        for (unsigned i = 0; i < 32; ++i) {
            if ((result.parameters >> i) & 1) {
                signature += format("{1}4 p{0} [[user(locn{0})]];\n", i,
                                    halfRows & (1u << i) ? "half" : "float");
            }
        }
        return signature + "};\nRaster runVertex(uint vertexId,uint instanceId" + resources(false) +
               loopParameters + "){Raster out={};\n" +
               (simdLane ? "uint pixelLane=simd_prefix_exclusive_sum(1u);\n" : "");
    }
    string entryVertex() const {
        string signature = "vertex Raster guest_vertex(uint vertexId [[vertex_id]],uint instanceId "
                           "[[instance_id]]" +
                           resources() + loopArgs + "){return runVertex(vertexId";
        return signature + vertexArguments() + loopInputs + ");}\n" + rectangle();
    }
    string fragmentColors() const {
        string signature = "struct Colors{\n";
        if (depthOutputs & 1) {
            signature += "float depth [[depth(any)]];\n";
        }
        if (depthOutputs & 2) {
            signature += "uint stencil [[stencil]];\n";
        }
        if (depthOutputs & 4) {
            signature += "uint coverage [[sample_mask]];\n";
        }
        for (unsigned i = 0; i < 8; i++) {
            if ((result.targets >> i) & 1) {
                signature += format("float4 c{0} [[color({0})]];\n", i);
            }
        }
        return signature;
    }
    string fragmentQualifier() const {
        return earlyDepth && !depthOutputs ? "[[early_fragment_tests]] " : "";
    }
    string positionGuard(bool empty) const {
        string init = result.targets || depthOutputs ? "Colors out={};" : "";
        if (!result.quadSampleMask) {
            return empty ? "){" : " ){" + init + "\n";
        }
        auto inputPosition = empty ? "position" : "in.position";
        auto begin = empty ? "float4 position [[position]]," : ",";
        return format("{}constant uint& pixels [[buffer(29)]]){{uint2 p=uint2({}.xy)&1u;"
                      "if(!((pixels>>(p.x+2u*p.y))&1u))discard_fragment();{}\n",
                      begin, inputPosition, init);
    }
    string fragmentInputs() const {
        string signature;
        for (unsigned i = 0; i < 32; ++i) {
            if ((result.attributes >> i) & 1) {
                signature += format("{2}{3} p{0} [[user(locn{0}){1}]];\n", i,
                                    (flat >> i) & 1 ? ", flat" : "",
                                    halfRows & (1u << i) ? "half" : "float", link ? (*link)[i] : 4);
            }
        }
        return signature;
    }
    string fragment() const {
        auto early = fragmentQualifier();
        bool outputs = result.targets || depthOutputs;
        if (!outputs && values.bodies.size() == 1 && lines.empty()) {
            return early + "fragment void guest_fragment(" + positionGuard(true);
        }
        auto signature = loopTypes;
        if (outputs) {
            signature += fragmentColors() + "};\n";
        }
        signature += "struct Raster{float4 position [[position]];\n";
        signature += fragmentInputs();
        return signature + "};\n" + early + (outputs ? "fragment Colors" : "fragment void") +
               " guest_fragment(Raster in [[stage_in]],bool front "
               "[[front_facing]]" +
               (quadLane ? ",uint lane [[thread_index_in_quadgroup]]" : "") +
               (simdLane ? ",uint pixelLane [[thread_index_in_simdgroup]]" : "") + resources() +
               loopArgs + positionGuard(false);
    }
    void rootAddress(const RootParameter& param, Binding b) {
        if (param.type == 0 && b.reg >= param.user && b.reg - param.user < int(param.words)) {
            indices[b.value] = {b.reg};
        }
        if (param.type == 1 && b.reg == param.user + 1) {
            // High address dword may be ORed with the guest SRD stride.
            // The low word keeps the root binding through register moves.
            auto index = slot({Descriptor::buffer, 0, param.slot, true});
            hostInputs[b.reg] = format("ranges[{}][1]", index * 2 + 1);
        }
    }
    void initialAddresses() {
        inferHeaps(values, roots, stage, [&](Binding b, bool sampler) {
            tableRoots.insert(b.value);
            pointers[b.value] = {sampler ? Descriptor::samplerHeap : Descriptor::resourceHeap, 0};
        });
        if (vertexRoot) {
            pointers[*vertexRoot] = {Descriptor::vertices, 0};
        }
        for (const auto& param : roots) {
            bindRasterRoot(param);
        }
    }
    void bindRasterRoot(const RootParameter& param) {
        for (auto& b : values.inputs) {
            rootAddress(param, b);
            if (b.reg != param.user) {
                continue;
            }
            if (param.type == 3 || param.type == 5 || param.type == 6) {
                tableRoots.insert(b.value);
            }
            switch (param.type) {
            case 1:
                pointers[b.value] = {Descriptor::buffer, 0, param.slot, true};
                break;
            case 3:
                pointers[b.value] = {Descriptor::table, 0, param.slot, false};
                break;
            case 5:
                pointers[b.value] = {Descriptor::resourceHeap, 0, param.slot};
                break;
            case 6:
                pointers[b.value] = {Descriptor::samplerHeap, 0, param.slot, false};
                break;
            }
        }
    }
    void emitBlocks() {
        if (values.bodies.size() == 1) {
            if (values.flow.blocks.front().exit != Block::end) {
                throw Error("single-block raster loop");
            }
            for (auto& op : values.bodies[0].operations) {
                std::visit([&](auto& f) { emit(op, f); }, op.fields);
            }
        } else {
            if (stage == Program::ps) {
                loops.plan(values.flow, stage, pixelFlow);
            }
            lines = loops ? "uint pc=0;" : "uint pc=0;while(true){switch(pc){\n";
            for (auto i : values.flow.order) {
                rasterBlock(i);
            }
            // Only transitions continue the dispatch loop. End blocks share
            // the epilogue, which also handles fragments with no return value.
            if (!loops) {
                lines += "default:break;}break;}\n";
            }
        }
    }
    void prepareRasterInputs() {
        collectConstants(result, values, roots);
        initialAddresses();
        memoryBases(values, result, roots);
        // A signature-less raster program has the conventional table at s8
        // and the vertex table at s0. These are not guest-memory pointers.
        if (roots.empty()) {
            std::erase(result.memoryInputs, 8);
            if (stage == Program::vs) {
                std::erase(result.memoryInputs, 0);
            }
        }
        for (auto n : result.memoryInputs) {
            hostInputs[n] = format("roots[{}]", n);
            hostInputs[n + 1] = format("roots[{}]", n + 1);
        }
        for (auto b : values.inputs) {
            inputs.emplace(b.value, b.reg);
            if (b.reg == 126 || b.reg == 127) {
                coverage[b.value] = false;
                recordMask(b.value, b.reg == 127);
            }
        }
    }
    uint32_t availableArguments() const {
        uint32_t slots = (1u << 29u) - 1u;
        if (result.needsRoots()) {
            slots &= ~(1u << 28u);
        }
        if (!result.heapTextures.empty()) {
            slots &= ~(1u << 27u);
        }
        if (result.globalMemory) {
            slots &= ~(1u << 26u);
        }
        if (result.heapSamplers) {
            slots &= ~(1u << 25u);
        }
        if (result.imageWords) {
            slots &= ~(1u << 23u);
        }
        if (result.atomicLocks) {
            slots &= ~(1u << 21u);
        }
        return slots;
    }
    void finalizeTables() {
        // Item names are stable while emitting. Only after walking every
        // block do we know which Metal slots the other arguments occupy.
        uint32_t free = availableArguments();
        constexpr auto loopSlots = (1u << 28u) - 1u;
        auto direct = std::countr_one(free);
        auto needLoops =
            !result.loopBindings.empty() && result.loopBindings.size() + result.buffers.size() >
                                                unsigned(std::popcount(free & loopSlots));
        result.bufferTable = result.buffers.size() > unsigned(direct) || needLoops;
        if (result.bufferTable) {
            free &= ~(1u << 24u);
        }
        free &= loopSlots;
        for (auto& table : result.loopBindings) {
            if (!free) {
                throw Error("descriptor loop limit");
            }
            auto slot = std::bit_width(free) - 1u;
            free &= ~(1u << slot);
            auto parameter = format(",constant Item{0}* items{0}", table.buffer);
            loopArgs += parameter + format(" [[buffer({})]]", slot);
            loopParameters += parameter;
            loopInputs += format(",items{}", table.buffer);
            table.buffer = slot;
        }
    }
    MetalProgram run() {
        trackWords(values);
        result.atomicLocks = lockWideImages;
        prepareRasterInputs();
        loopCounters();
        emitBlocks();
        emitBallots();
        if (loops) {
            lines = loops.arrange(values.flow, lines);
        }
        finalizeTables();
        result.source = "#include <metal_stdlib>\nusing namespace metal;\n";
        appendResources(result);
        result.source += codeTable(stageCode);
        result.source += R"(
uint packRtz(float2 x){
    // Half conversion rounds to nearest. Move back one representable magnitude
    // only if nearest rounded away from zero (including finite overflow).
    half2 rounded=half2(x);
    ushort2 code=as_type<ushort2>(rounded);
    return as_type<uint>(code-ushort2(abs(float2(rounded))>abs(x)));
}
)";
        if (result.formatted) {
            result.source += formattedLoads;
            result.source += R"(
ulong attributeOffset(uint vid,uint iid,uint4 r,uint4 layout){
    uint index=layout.x?(layout.y?iid/layout.y:0u):vid;
    return ulong(index)*r.z;
}
)";
        }
        if (result.writableBuffers) {
            result.source += bufferWrites;
        }
        if (!result.heapTextures.empty()) {
            result.source += textureTable;
        }
        if (result.bufferTable) {
            result.source += bufferTypes;
        }
        if (result.heapSamplers) {
            result.source += samplerTypes;
        }
        result.source += stage == Program::vs ? vertex() : fragment();
        result.source += bufferAliases(result);
        result.source +=
            declarations + lines +
            (stage == Program::ps && !result.targets && !depthOutputs ? "}\n" : "return out;}\n");
        if (stage == Program::vs) {
            result.source += entryVertex();
        }
        return std::move(result);
    }
};
// A second source of very large Metal kernels is vector math unrolled with
// different physical register assignments. Intern the operation sequences,
// with one row per guest block. Only the register numbers that actually vary
// are indirect. Scalar and vector banks, predicates and resources stay literal.
struct BlockRegisters {
    using Numbers = std::vector<uint8_t>;
    struct Row {
        size_t pc;
        Numbers slots;
    };
    std::map<string, std::vector<Row>> shapes;
    std::vector<uint16_t> offsets;
    Numbers indices;

    // Recognize only exact register tokens of this emitter. Do not parameterize
    // names ending in s/v (ranges, views, ...), or relative register accesses.
    static bool registerToken(Name text, size_t bracket) {
        if (!bracket || (text[bracket - 1] != 's' && text[bracket - 1] != 'v')) {
            return false;
        }
        constexpr Name identifier =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.";
        return bracket == 1 || !identifier.contains(text[bracket - 2]);
    }
    void collect(size_t pc, Name text) {
        Row row{pc, {}};
        string key;
        size_t start = 0;
        for (auto at = text.find('['); at != Name::npos; at = text.find('[', at + 1)) {
            if (!registerToken(text, at)) {
                continue;
            }
            unsigned slot;
            auto end = text.data() + text.size();
            auto [ptr, error] = std::from_chars(text.data() + at + 1, end, slot);
            if (error != std::errc{} || ptr == end || *ptr != ']' || slot > UINT8_MAX) {
                continue;
            }
            key.append(text.substr(start, at + 1 - start));
            key += '\0';
            row.slots.push_back(uint8_t(slot));
            start = ptr - text.data();
        }
        key.append(text.substr(start));
        shapes[std::move(key)].push_back(std::move(row));
    }
    using Columns = std::map<Numbers, size_t>;
    static string operand(const std::vector<Row>& group, size_t index, Columns& columns) {
        Numbers column;
        for (auto& row : group) {
            column.push_back(row.slots[index]);
        }
        if (std::ranges::all_of(column, [&](uint8_t slot) { return slot == column.front(); })) {
            return std::to_string(column.front());
        }
        auto it = columns.try_emplace(std::move(column), columns.size()).first;
        return format("regTable[opBase+{}u]", it->second);
    }
    void share(Name key, const std::vector<Row>& group, std::vector<string>& bodies) {
        Columns columns;
        string body;
        size_t index = 0;
        for (char c : key) {
            if (c == '\0') {
                body += operand(group, index++, columns);
            } else {
                body += c;
            }
        }
        // Include the PC map and row offsets in the 64 KiB constant budget.
        auto bytes = 6 * offsets.size() + indices.size() + columns.size() * group.size();
        if (columns.empty() || bytes > 65536) {
            return;
        }
        for (size_t i = 0; i < group.size(); ++i) {
            auto pc = group[i].pc;
            offsets[pc] = uint16_t(indices.size());
            indices.resize(indices.size() + columns.size());
            for (auto& [column, slot] : columns) {
                indices[offsets[pc] + slot] = column[i];
            }
            bodies[pc] = body;
        }
    }
    string fold(std::vector<string>& bodies) {
        offsets.resize(bodies.size());
        for (size_t i = 0; i < bodies.size(); ++i) {
            collect(i, bodies[i]);
        }
        for (auto& [key, rows] : shapes) {
            if (rows.size() > 1) {
                share(key, rows, bodies);
            }
        }
        if (indices.empty()) {
            return {};
        }
        string tables = "constant ushort regOffset[]={";
        for (auto n : offsets) {
            tables += format("{}u,", n);
        }
        tables += "};\nconstant uchar regTable[]={";
        for (auto n : indices) {
            tables += format("{}u,", n);
        }
        return tables + "};\n";
    }
};
// The entry block of the selected temporal upscaler applies the same
// 94-node color expression to nine neighboring input texels. Its two
// exposure factors are constant across the group. Gather the actual
// coordinates so jitter and edge clamping keep their original rounding.
struct LightnessTile {
    using Axis = std::array<unsigned, 3>;
    Axis xs{}, ys{};
    std::array<const Operation*, 9> taps{};
    unsigned inputs = 0, outputs = 0, next = 0;
    bool image(const ImageAccess& f) {
        if (inputs >= taps.size() || f.dim != 1 || f.dmask != 15 || f.a16 || f.d16 ||
            f.addr[0].kind != Operand::vector || f.addr[1].kind != Operand::vector) {
            return false;
        }
        const unsigned row = inputs / 3, column = inputs % 3;
        if (!column) {
            xs[row] = f.addr[0].value;
        }
        if (!row) {
            ys[column] = f.addr[1].value;
        }
        ++inputs;
        return xs[row] == f.addr[0].value && ys[column] == f.addr[1].value;
    }
    bool observe(const Operation& op) {
        if (auto* f = std::get_if<ImageAccess>(&op.fields);
            f && f->resource.kind == Operand::scalar && f->resource.value == 64) {
            return op.machine.name() == "image_load" && image(*f);
        }
        if (auto* f = std::get_if<VectorAlu>(&op.fields);
            f && op.machine.name() == "v_mul_legacy_f32" && f->src[0].kind == Operand::literal &&
            f->src[0].value == 0x3c23d70a) {
            if (outputs >= inputs || f->dst.kind != Operand::vector) {
                return false;
            }
            taps[outputs++] = &op;
        }
        return true;
    }
    bool match(const Program& program, const RegisterValues& graph) {
        if (program.stage != Program::cs || program.waveSize != 32 ||
            program.threads != std::array<uint32_t, 3>{8, 8, 1} || graph.bodies.empty()) {
            return false;
        }
        for (auto& op : graph.bodies.front().operations) {
            if (!observe(op)) {
                return false;
            }
        }
        return outputs == taps.size();
    }
    static string axis(const Axis& a) {
        return format("uint3(v[{}],v[{}],v[{}])", a[0], a[1], a[2]);
    }
    string setup() const {
        return format("uint3 tileX={},tileY={};\n", axis(xs), axis(ys)) + R"(
uint2 nearTap=uint2(min(tileX.x,min(tileX.y,tileX.z)),min(tileY.x,min(tileY.y,tileY.z)));
uint2 farTap=uint2(max(tileX.x,max(tileX.y,tileX.z)),max(tileY.x,max(tileY.y,tileY.z)));
uint4 box=uint4(simd_min(nearTap),simd_max(farTap));
if((tid&31u)==0u)tapBounds[tid>>5]=box;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint2 tapBase=min(tapBounds[0].xy,tapBounds[1].xy);
uint2 tapEnd=max(tapBounds[0].zw,tapBounds[1].zw);
uint2 tapSpan=tapEnd-tapBase;
bool tapFits=all(tapSpan<10u);
uint2 tapSize=tapSpan+1u;
if(tapFits)for(uint tapAt=tid;tapAt<tapSize.x*tapSize.y;tapAt+=64u){
    uint2 coord=tapBase+uint2(tapAt%tapSize.x,tapAt/tapSize.x);
    tapCache[tapAt]=tapLightness(tex1.read(coord),v[4],s[82]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
)";
    }
    string expression() {
        auto slot = next++;
        auto coord = format("uint2(tileX[{}],tileY[{}])", slot / 3, slot % 3);
        return format("tapFits?tapCache[({0}.y-tapBase.y)*tapSize.x+({0}.x-tapBase.x)]"
                      ":tapLightness(tex1.read({0}),v[4],s[82])",
                      coord);
    }
    static constexpr Name shader = R"(
float tapMultiply(float x,float y){
    return (x==0.f||y==0.f)?0.f:x*y;
}
float tapChannel(float value,float white,float slope){
    float scaled=tapMultiply(white,value);
    return 0.00885600038f<scaled
        ?precise::exp2(tapMultiply(0.333333343f,precise::log2(fabs(scaled))))
        :fma(slope,value,0.137931034f);
}
// Reproduce the title's atan polynomial and quadrant selection, including zero.
float tapHue(float a,float b){
    float ratio=tapMultiply(b,1.f/a);
    bool steep=!(fabs(ratio)<=1.f);
    float t=steep?1.f/fabs(ratio):fabs(ratio);
    float t2=t*t;
    float p=fma(0.0208350997f,t2,-0.0851330012f);
    p=fma(p,t2,0.180141002f);
    p=fma(p,t2,-0.330299497f);
    p=fma(p,t2,0.999866009f);
    float angle=steep?fma(-t,p,1.57079637f):t*p;
    if(!(0.f<=ratio))angle=-angle;
    if(a<0.f&&b>=0.f)angle=3.14159274f+angle;
    if(a<0.f&&b<0.f)angle=-3.14159274f+angle;
    if(a==0.f&&b<0.f)angle=-1.57079637f;
    if(a==0.f&&b>=0.f)angle=1.57079637f;
    float degrees=0.f<=angle?tapMultiply(57.2957764f,angle):fma(57.2957764f,angle,360.f);
    float shift=degrees-90.f;
    float turns=fma(0.00138888881f,shift,-trunc(tapMultiply(0.00138888881f,shift)));
    return fma(0.115999997f,fabs(precise::sin(6.283185307179586f*turns)),0.0850000009f);
}
// RGB to XYZ to L*a*b*, then a chroma correction to perceptual lightness.
uint tapLightness(float4 pixel,uint exposure,uint scale){
    float3 rgb;
    for(uint i=0;i<3;i++)
        rgb[i]=tapMultiply(fmax(0.f,tapMultiply(as_type<float>(scale),pixel[i])),
                           as_type<float>(exposure));
    float3 xyz=float3(tapMultiply(0.412456393f,rgb.r),tapMultiply(0.212672904f,rgb.r),
                      tapMultiply(0.0193339009f,rgb.r));
    xyz=fma(float3(0.357576102f,0.715152204f,0.119191997f),rgb.g,xyz);
    xyz=fma(float3(0.180437505f,0.0721750036f,0.950304091f),rgb.b,xyz);
    float x=tapChannel(xyz.x,1.05218852f,8.19339180f);
    float y=tapChannel(xyz.y,1.f,7.78700018f);
    float z=tapChannel(xyz.z,0.918442369f,7.15191078f);
    float a=tapMultiply(500.f,x-y);
    float b=tapMultiply(200.f,y-z);
    float chroma=precise::sqrt(fma(b,b,tapMultiply(a,a)));
    float adjusted=tapMultiply(fmax(0.f,fma(-2.9f,y,2.9f)),chroma);
    return as_type<uint>(tapMultiply(0.01f,fma(adjusted,tapHue(a,b),fma(116.f,y,-16.f))));
}
)";
};
// A conditional GFX branch tests the mask for the whole wave. In particular a
// wave64 program must not take two different edges on the two Apple SIMD groups.
struct Compute : DescriptorIndices {
    ComputeOptions options{};
    unsigned bvhSites = 0;
    bool separateProducts = false;
    const Program& stage;
    const RegisterValues& values;
    MetalProgram result{};
    string lines;
    BlockLoops loops;
    std::unordered_map<Value, BufferBinding> pointers;
    unsigned lanes = 0;
    explicit Compute(const Program& program, const RegisterValues& graph)
        : stage(program), values(graph) {}
    static string operand(Operand x, unsigned i = 0) {
        switch (x.kind) {
        case Operand::literal:
            return format("{}u", x.value);
        case Operand::constant:
            if (x.value == 253) {
                return "uint(scc)";
            }
            return constant(x.value);
        case Operand::scalar:
            if (x.value == 125) {
                return "0u";
            }
            return format("s[{}]", x.value + i);
        case Operand::vector:
            return format("v[{}]", x.value + i);
        default:
            throw Error("missing compute operand");
        }
    }
    void store(Operand dst, string expr, unsigned i = 0) {
        // SGPR 125 is the ISA null operand: writes disappear. Keep the
        // computed result separate when an instruction also updates SCC.
        if (dst.kind == Operand::scalar && dst.value == 125) {
            return;
        }
        if (dst.kind == Operand::vector) {
            lines += "if(active)";
        }
        lines += format("{}={};\n", operand(dst, i), expr);
    }
    static string vArg(const VectorAlu& f, unsigned n, bool floating) {
        auto x = operand(f.src[n]);
        if (f.mode == VectorAlu::sdwa) {
            x = Emitter::subword(x, n == 0 ? f.srcSelect0 : f.srcSelect1, f.signExtend & (1 << n));
        }
        if (!floating) {
            return x;
        }
        x = real(x);
        if ((f.absolute >> n) & 1) {
            x = "fabs(" + x + ")";
        }
        if ((f.neg >> n) & 1) {
            x = "(-" + x + ")";
        }
        return x;
    }
    // Each wave advances independently between synchronization points. A
    // guest barrier waits for the other waves even if they reached different
    // instructions. Internal ballots exchange data only within their own wave.
    unsigned resume = 0, waves = 1;
    bool scheduled = false;
    bool phased = false;
    bool borrowShared = false;
    void pause(bool guest) {
        auto next = resume++;
        lines +=
            format("pc={}u;waiting={};break;}}case {}u:{{\n", next, guest ? "true" : "false", next);
    }
    bool fencesUav = false;
    bool writesUav() const {
        for (auto& block : values.bodies) {
            for (auto& op : block.operations) {
                bool resource = std::holds_alternative<ImageAccess>(op.fields) ||
                                std::holds_alternative<BufferAccess>(op.fields) ||
                                (scheduled && std::holds_alternative<FlatAccess>(op.fields));
                auto name = op.machine.name();
                if (resource && (name.contains("store") || name.contains("atomic"))) {
                    return true;
                }
            }
        }
        return false;
    }
    string guestBarrier() const {
        constexpr Name local = "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        if (!fencesUav || nativeOptions().fence == NativeOptions::lds) {
            return string(local);
        }
        if (nativeOptions().fence == NativeOptions::split) {
            return string(deviceFence) + string(local);
        }
        return "threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup|mem_flags::"
               "mem_texture);\n";
    }
    void synchronize() {
        lastLds = {};
        if (scheduled) {
            pause(true);
        } else {
            lines += guestBarrier();
        }
    }
    string scratchStore(Name index, Name value) const {
        return atomicCounters ? format("atomic_store_explicit(lds+({}),{},memory_order_relaxed);",
                                       index, value)
                              : format("lds[{}]={};", index, value);
    }
    // At a scheduler boundary all guest accesses have stopped. If LDS
    // occupies the whole 32 KiB, park the first four words per wave in
    // private registers while the waves exchange state, then restore them
    // before allowing *any* lane to resume the guest. The scratch never
    // aliases live guest accesses, including atomic LDS operations.
    string sharedScheduler() const {
        string body = R"(
        default:done=true;break;}}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool saving=tid<4u*waveCount;
        uint saved=saving?)" +
                      sharedLoad("tid") + R"(:0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if((tid%waveSize)==0u))" +
                      scratchStore("wave", "uint(done)*2u+uint(waiting)") + R"(
        if((tid&31u)==0u))" +
                      scratchStore("waveCount+(tid>>5u)", "pendingVote") + R"(
        if(publishing))" +
                      scratchStore("3u*waveCount+wave", "pendingWord") + R"(
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool finished=true,blocked=true;
        for(uint i=0u;i<waveCount;i++){
            uint state=)" +
                      sharedLoad("i") + R"(;
            finished=finished&&(state==2u);
            blocked=blocked&&(state!=0u);
        }
        publishing=false;
        )";
        if (stage.waveSize == 64) {
            body += "voteLo=" + sharedLoad("waveCount+2u*wave") + ";voteHi=valid>32u?" +
                    sharedLoad("waveCount+2u*wave+1u") + ":0u;";
        }
        body += "waveWord=" + sharedLoad("3u*waveCount+wave") +
                ";threadgroup_barrier(mem_flags::mem_threadgroup);if(saving)" +
                scratchStore("tid", "saved");
        return body + guestBarrier() + "if(finished)break;if(blocked)waiting=false;}\n";
    }
    string scheduler() const {
        if (phased) {
            // Both SIMD groups finish the same phase before entering the
            // barrier, even when they take different numbers of loop trips.
            return "default:done=true;break;}}if(phase==0u){" + guestBarrier() + "}}\n";
        }
        if (borrowShared) {
            return sharedScheduler();
        }
        return R"(
        default:done=true;break;}}
        if((tid%waveSize)==0u)states[wave]=uint(done)*2u+uint(waiting);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool finished=true,blocked=true;
        for(uint i=0u;i<waveCount;i++){
            finished=finished&&(states[i]==2u);
            blocked=blocked&&(states[i]!=0u);
        }
        )" + guestBarrier() +
               R"(
        if(finished)break;
        if(blocked)waiting=false;
        }
        )";
    }
    unsigned sharedBytes() const {
        // COMPUTE_PGM_RSRC2.LDS_SIZE is in units of 128 dwords. Mesh
        // records, in contrast, contain a byte count in their stage record.
        if (stage.stage == Program::ms) {
            return stage.mesh.localBytes;
        }
        return ((stage.configuration >> 15) & 511u) * 512u;
    }
    bool atomicCounters = false;
    static Name sharedAtomicOp(Name n) {
        if (!n.starts_with("ds_")) {
            return {};
        }
        static const std::unordered_map<Name, Name> operations = {
            {"ds_add_u32", "fetch_add"},      {"ds_add_rtn_u32", "fetch_add"},
            {"ds_sub_u32", "fetch_sub"},      {"ds_sub_rtn_u32", "fetch_sub"},
            {"ds_and_b32", "fetch_and"},      {"ds_and_rtn_b32", "fetch_and"},
            {"ds_or_b32", "fetch_or"},        {"ds_or_rtn_b32", "fetch_or"},
            {"ds_xor_b32", "fetch_xor"},      {"ds_xor_rtn_b32", "fetch_xor"},
            {"ds_min_i32", "fetch_min"},      {"ds_min_rtn_i32", "fetch_min"},
            {"ds_max_i32", "fetch_max"},      {"ds_max_rtn_i32", "fetch_max"},
            {"ds_min_u32", "fetch_min"},      {"ds_min_rtn_u32", "fetch_min"},
            {"ds_max_u32", "fetch_max"},      {"ds_max_rtn_u32", "fetch_max"},
            {"ds_wrxchg_rtn_b32", "exchange"}};
        auto it = operations.find(n);
        return it == operations.end() ? Name{} : it->second;
    }
    bool needsCounters() const {
        for (auto& block : values.bodies) {
            for (auto& op : block.operations) {
                auto n = op.machine.name();
                if (n == "ds_append" || n == "ds_consume" || n.starts_with("ds_cmpst") ||
                    !sharedAtomicOp(n).empty() || n.starts_with("ds_write_b16") ||
                    n.starts_with("ds_write_b8")) {
                    return true;
                }
            }
        }
        return false;
    }
    // A single guest wave64 spans two independently scheduled SIMD groups.
    // Relaxed atomics protect individual words, not the clear/reduce/read order.
    // Limit this to tile reduction boundaries; keep the atomic phase intact.
    Name lastLds;
    static bool tileReduction(Name n) {
        return n == "ds_or_b32" || n == "ds_min_u32" || n == "ds_max_u32";
    }
    void orderTileAccess(Name n) {
        if (stage.stage != Program::cs || stage.waveSize != 64 || lanes <= 32 || lanes > 64) {
            return;
        }
        if ((lastLds.starts_with("ds_write") && tileReduction(n)) ||
            (tileReduction(lastLds) && n.starts_with("ds_read"))) {
            exchangePoint();
        }
        lastLds = n;
    }
    void exchangePoint() {
        lastLds = {};
        if (scheduled) {
            pause(false);
        } else {
            lines += "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        }
    }
    // lds_bounds.rs and ds_by_m0: the first active lane performs one
    // counter update for the whole guest wave, not one per host SIMD group.
    void counter(const DataShare& f, bool consume) {
        auto count =
            stage.waveSize == 64 ? "popcount(s[126])+popcount(s[127])" : "popcount(s[126])";
        lines += "{uint first=s[126]?ctz(s[126]):(32u+ctz(s[127]));";
        lines += format("if(tid%waveSize==first){{uint at=(s[124]+{}u)>>2u;",
                        f.offset0 + 256u * f.offset1);
        lines += publishWord();
        lines += format("at<{}u?atomic_fetch_{}_explicit(lds+at,{},memory_order_"
                        "relaxed):0u;}}}}\n",
                        (sharedBytes() + 3) / 4, consume ? "sub" : "add", count);
        exchangePoint();
        store(f.dst, broadcastResult());
        exchangePoint();
    }
    void compareStore(const DataShare& f) {
        // lower.rs: compare data0, replace with data1, return the old word.
        lines += format("if(active){{uint at=({}+{}u)>>2u;uint prior=0u;if(at<{}u){{",
                        operand(f.addr), f.offset0 + 256u * f.offset1, (sharedBytes() + 3) / 4);
        lines +=
            format("uint "
                   "expected={};prior=expected;while(!atomic_compare_exchange_weak_explicit(lds+at,"
                   "&prior,{},memory_order_relaxed,memory_order_relaxed)&&prior==expected){{}}}}",
                   operand(f.data[0]), operand(f.data[1]));
        if (f.dst) {
            store(f.dst, "prior");
        }
        lines += "}\n";
    }
    void sharedAtomic(Name operation, const DataShare& f, bool signedOrder) {
        // lower.rs: only EXEC lanes update LDS. A returning instruction writes the
        // pre-update word, or zero for an address outside the allocation.
        auto data = operand(f.data[0]);
        string address = "lds+at";
        if (signedOrder) {
            address = "reinterpret_cast<threadgroup atomic_int*>(lds+at)";
            data = "as_type<int>(" + data + ")";
        }
        auto update =
            format("atomic_{}_explicit({},{},memory_order_relaxed)", operation, address, data);
        if (signedOrder) {
            update = "as_type<uint>(" + update + ")";
        }
        lines += format("if(active){{uint at=({}+{}u)>>2u;", operand(f.addr),
                        f.offset0 + 256u * f.offset1);
        auto valid = format("at<{}u", (sharedBytes() + 3) / 4);
        if (f.dst) {
            store(f.dst, format("{}?{}:0u", valid, update));
        } else {
            lines += format("if({}){};", valid, update);
        }
        lines += "}\n";
    }
    string sharedLoad(Name at) const {
        return atomicCounters ? format("atomic_load_explicit(lds+({}),memory_order_relaxed)", at)
                              : format("lds[{}]", at);
    }
    void sharedNarrowRead(Name n, const DataShare& f, bool halfword) {
        lines += format("uint word=at<count?({}>>shift):0u;", sharedLoad("at"));
        if (halfword) {
            lines += format("if(shift==24u&&at+1u<count)word|={}<<8u;", sharedLoad("at+1u"));
        }
        auto value = Emitter::subword("word", halfword ? 4 : 0, n.starts_with("ds_read_i"));
        if (n.contains("_d16")) {
            auto old = operand(f.dst);
            value = n.ends_with("_hi") ? format("({}&65535u)|({}<<16u)", old, value)
                                       : format("({}&0xffff0000u)|({}&65535u)", old, value);
        }
        store(f.dst, value);
    }
    void sharedNarrowWrite(Name n, const DataShare& f, bool halfword) {
        // As in lds_next_dword, a half at byte three straddles the next word.
        // Masked atomics preserve neighboring bytes written by other lanes.
        lines += format("if(at<count){{uint mask={}u,data=({}>>{}u)&mask;", halfword ? 65535 : 255,
                        operand(f.data[0]), n.ends_with("_hi") ? 16 : 0);
        lines += "atomic_fetch_and_explicit(lds+at,~(mask<<shift),memory_order_relaxed);"
                 "atomic_fetch_or_explicit(lds+at,data<<shift,memory_order_relaxed);";
        if (halfword) {
            lines += "if(shift==24u&&at+1u<count){"
                     "atomic_fetch_and_explicit(lds+at+1u,~255u,memory_order_relaxed);"
                     "atomic_fetch_or_explicit(lds+at+1u,data>>8u,memory_order_relaxed);}";
        }
        lines += "}";
    }
    void sharedNarrow(Name n, const DataShare& f, bool load) {
        auto type = n.substr(load ? 8 : 9);
        bool halfword =
            type.starts_with("u16") || type.starts_with("i16") || type.starts_with("b16");
        if (!halfword && !type.starts_with("u8") && !type.starts_with("i8") &&
            !type.starts_with("b8")) {
            throw Error(string(n));
        }
        lines += format("if(active){{uint addr={}+{}u,at=addr>>2u,shift=(addr&3u)*8u,count={}u;",
                        operand(f.addr), f.offset0 + 256u * f.offset1, (sharedBytes() + 3) / 4);
        if (load) {
            sharedNarrowRead(n, f, halfword);
        } else {
            sharedNarrowWrite(n, f, halfword);
        }
        lines += "}\n";
    }
    void sharedElement(const DataShare& f, bool load, unsigned element, unsigned words,
                       unsigned offset) {
        for (unsigned k = 0; k < words; ++k) {
            // The address can alias a destination VGPR. Its original value is
            // common to all dwords, including the second element of a pair.
            lines += format("{{uint addr=base+{}u;bool valid=(addr>>2u)<{}u;", offset + 4 * k,
                            (sharedBytes() + 3) / 4);
            if (load) {
                store(f.dst, format("valid?{}:0u", sharedLoad("addr>>2")), element * words + k);
            } else {
                auto data = operand(f.data[element], k);
                lines += atomicCounters ? format("if(active&&valid)atomic_store_explicit(lds+(addr>"
                                                 ">2),{},memory_order_relaxed);",
                                                 data)
                                        : format("if(active&&valid)lds[addr>>2]={};", data);
            }
            lines += "}\n";
        }
    }
    void shuffle(const DataShare& f, bool permute) {
        unsigned offset = f.offset0 + 256u * f.offset1;
        string lane;
        if (permute) {
            lane = format("(({}+{}u)>>2u)&31u", operand(f.addr), offset);
        } else if (offset & 0x8000) {
            lane = format("(tid&28u)|(({}u>>(2u*(tid&3u)))&3u)", offset & 255);
        } else {
            lane = format("((tid&{}u)|{}u)^{}u", offset & 31, offset >> 5 & 31, offset >> 10 & 31);
        }
        // Both 32-lane halves shuffle independently. All lanes participate
        // in the read, including the inactive lanes whose writes are masked.
        auto source = operand(permute ? f.data[0] : f.addr);
        lines += format("{{uint shuffled=simd_shuffle({},ushort({}));",
                        permute ? "active?" + source + ":0u" : source, lane);
        store(f.dst, "shuffled");
        lines += "}\n";
    }
    void emit(const Operation& op, const DataShare& f) {
        auto n = op.machine.name();
        if (!f.gds && (n == "ds_swizzle_b32" || n == "ds_bpermute_b32")) {
            return shuffle(f, n == "ds_bpermute_b32");
        }
        auto bytes = sharedBytes();
        if (f.gds || !bytes) {
            throw Error("shared memory size");
        }
        orderTileAccess(n);
        if (n == "ds_append" || n == "ds_consume") {
            return counter(f, n == "ds_consume");
        }
        if (n == "ds_cmpst_rtn_b32" || n == "ds_cmpst_b32") {
            return compareStore(f);
        }
        if (auto operation = sharedAtomicOp(n); !operation.empty()) {
            return sharedAtomic(operation, f, n.ends_with("_i32"));
        }
        sharedTransfer(n, f);
    }
    void sharedTransfer(Name n, const DataShare& f) {
        bool load = n.starts_with("ds_read");
        if (!load && !n.starts_with("ds_write")) {
            throw Error(string(n));
        }
        bool pair = n.starts_with("ds_read2") || n.starts_with("ds_write2");
        if (!n.ends_with("_b32") && !n.ends_with("_b64") && !n.ends_with("_b96") &&
            !n.ends_with("_b128")) {
            return sharedNarrow(n, f, load);
        }
        unsigned words = load ? f.dst.words / (1 + pair) : f.data[0].words;
        auto address = n.contains("addtid") ? "(s[124]&65535u)+(tid%waveSize)*4u" : operand(f.addr);
        lines += format("{{uint base={};", address);
        if (pair) {
            unsigned scale = 4 * words * (n.contains("st64") ? 64 : 1);
            sharedElement(f, load, 0, words, scale * f.offset0);
            sharedElement(f, load, 1, words, scale * f.offset1);
        } else {
            sharedElement(f, load, 0, words, f.offset0 + 256u * f.offset1);
        }
        lines += "}\n";
    }
    bool alternateVotes = false;
    std::unordered_set<Value> laneMasks;
    // Both producer and selector must agree on which half a word belongs to.
    // An odd VOP3 pair can read the low word of VCC as its high word.
    static bool alignedMask(Operand x) {
        return x.kind == Operand::scalar && x.words == 2 && !(x.value & 1u);
    }
    // A selector reads only its own bit. The same SGPR may also be a data
    // operand of that instruction, even though SSA lists each register once.
    static bool readsLaneBit(const Operation& op, Register r) {
        if (op.machine.name() != "v_cndmask_b32") {
            return false;
        }
        auto& src = std::get<VectorAlu>(op.fields).src;
        auto contains = [r](Operand x) {
            return x.kind == Operand::scalar && r >= x.value && r - x.value < x.words;
        };
        auto data = [&](Operand x) {
            return contains(x) || (x.kind == Operand::constant && x.value >= 251);
        };
        return alignedMask(src[2]) && contains(src[2]) && !data(src[0]) && !data(src[1]);
    }
    void classifyMaskReads(const Operation& op, std::unordered_set<Value>& whole) {
        for (auto read : op.reads) {
            if (read.reg < 126) {
                (readsLaneBit(op, read.reg) ? laneMasks : whole).insert(read.value);
            }
        }
    }
    void findLaneMasks() {
        std::unordered_set<Value> whole;
        for (auto& block : values.bodies) {
            for (auto& merge : block.merges) {
                whole.insert(merge.arguments.begin(), merge.arguments.end());
            }
            for (auto& op : block.operations) {
                classifyMaskReads(op, whole);
            }
        }
        for (auto value : whole) {
            laneMasks.erase(value);
        }
    }
    void vote(const VectorAlu& f) {
        lastLds = {};
        if (scheduled) {
            lines += borrowShared ? "pendingVote=vote; }\n"
                                  : "if((tid&31u)==0u)votes[tid>>5u]=vote; }\n";
            pause(false);
            lines += "{\n";
            store(f.dst, borrowShared ? "voteLo" : "votes[2u*wave]");
            store(f.dst, borrowShared ? "voteHi" : "valid>32u?votes[2u*wave+1u]:0u", 1);
        } else if (alternateVotes) {
            // Both halves execute the same sequence of whole-wave votes.
            // The next vote's barrier retires every read of this pair before
            // its reuse, including on loop back edges and compacted blocks.
            lines += "if((tid&31u)==0u)votes[voteBase+(tid>>5u)]=vote;"
                     "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            store(f.dst, "votes[voteBase]");
            store(f.dst, "count>32u?votes[voteBase+1u]:0u", 1);
            lines += "voteBase^=2u;\n";
        } else {
            lines += "threadgroup_barrier(mem_flags::mem_threadgroup);if((tid&31u)==0u)votes[tid>>"
                     "5]=vote;threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            store(f.dst, "votes[0]");
            store(f.dst, "count>32u?votes[1]:0u", 1);
        }
    }
    Name publishWord() const {
        return borrowShared ? "publishing=true;pendingWord=" : "broadcasts[wave]=";
    }
    string broadcastResult() const {
        return borrowShared ? "waveWord" : "broadcasts[wave]";
    }
    void broadcastWord(const string& dst, const string& src) {
        // Keep the large-kernel lowering separate. Changing its exchanges
        // also forces Metal to re-optimize very large register arrays.
        if (stage.stage == Program::cs && stage.waveSize == 32 && (!scheduled || phased) &&
            values.bodies.size() < 512) {
            // The guest EXEC mask is independent of Metal's active lanes.
            // Shuffle before predication so the selected lane participates.
            lines += format("{}=simd_shuffle({},ushort(ctz(s[126])&31u));\n", dst, src);
            return;
        }
        lines += "{uint first=s[126]?ctz(s[126]):(32u+ctz(s[127]));";
        lines += format("if((tid%{}u)==first){{{}{};}}}}\n", stage.waveSize, publishWord(), src);
        exchangePoint();
        lines += format("{}={};\n", dst, broadcastResult());
        // Both SIMD halves must consume the scalar before the next lane
        // write can reuse this wave's shared word.
        exchangePoint();
    }
    void broadcast(const VectorAlu& f) {
        broadcastWord(operand(f.dst), operand(f.src[0]));
    }
    void placeHalf(const VectorAlu& f, const string& value) {
        store(f.dst, place16(f, value, [&] { return operand(f.dst); }));
    }
    void placeResult(const VectorAlu& f, string value) {
        if (f.mode != VectorAlu::sdwa || f.dstSelect == 6) {
            return store(f.dst, value);
        }
        if (f.dstSelect > 6) {
            throw Error("invalid SDWA destination");
        }
        unsigned width = f.dstSelect < 4 ? 8 : 16;
        unsigned at = f.dstSelect < 4 ? 8 * f.dstSelect : 16 * (f.dstSelect - 4);
        auto field = ((1u << width) - 1u) << at;
        if (f.unused == 1) {
            return store(f.dst, format("as_type<uint>(int(({})<<{}u)>>{}u)", value, 32 - width,
                                       32 - width - at));
        }
        value = format("((({})<<{}u)&{}u)", value, at, field);
        if (f.unused == 2) {
            value = format("(({}&{}u)|{})", operand(f.dst), ~field, value);
        }
        store(f.dst, value);
    }
    void multiplyAdd64(Name n, const VectorAlu& f) {
        auto expr = wideProduct(n, f, [](Operand a) { return operand(a); });
        lines += format("{{ulong2 product={};bool overflow=product.y!=0ul;\n", expr);
        split64(f.dst, "product.x");
        if (!f.carry || f.carry.value == 125) {
            lines += "}\n";
            return;
        }
        auto flags = f;
        flags.dst = f.carry;
        finishVote(flags, "active&&overflow");
    }
    void carryMath(Name n, const VectorAlu& f) {
        auto a = vArg(f, 0, false), b = vArg(f, 1, false);
        auto cin = n.ends_with("_ci_u32") ? mask(f.src[2]) : "0u";
        lines += "{uint2 parts=" + carryWords(n, f, a, b, cin) + ";";
        placeResult(f, "parts.x");
        auto flags = f;
        flags.dst = f.carry;
        finishVote(flags, "active&&parts.y!=0u");
    }
    void subwordSelect(Name n, const VectorAlu& f) {
        if (n.starts_with("v_cmp")) {
            return compare(f, n);
        }
        if (n == "v_cvt_f32_f16") {
            auto val = outputScale(halfArgument(f, 0), f.modifier);
            return placeResult(f, bits(f.clamp ? "saturate(" + val + ")" : val));
        }
        if (f.neg || f.absolute || f.clamp || f.modifier) {
            throw Error("compute subword modifiers");
        }
        subwordArithmetic(n, f);
    }
    void subwordArithmetic(Name n, const VectorAlu& f) {
        if (auto expr = extendedLane(n, f); !expr.empty()) {
            return placeResult(f, expr);
        }
        auto x = vArg(f, 0, false);
        if (n == "v_mov_b32") {
            return placeResult(f, x);
        }
        if (n == "v_cvt_f16_f32") {
            return placeHalf(f, format("narrow16({},hw[1])", real(x)));
        }
        if (n == "v_cvt_u32_f32" || n == "v_cvt_i32_f32") {
            auto fn = n == "v_cvt_i32_f32" ? "toSigned" : "toUnsigned";
            return placeResult(f, format("{}({})", fn, real(x)));
        }
        if (n == "v_cvt_f32_u32" || n == "v_cvt_f32_i32") {
            return placeResult(f, bits(shiftsAndConversions(n, x, "")));
        }
        if (n.starts_with("v_cvt_f32_ubyte")) {
            return placeResult(f, bits(aluExpression(n, {x, {}, {}})));
        }
        if (n == "v_not_b32") {
            return placeResult(f, aluExpression(n, {x, {}, {}}));
        }
        auto y = vArg(f, 1, false);
        if (n == "v_cndmask_b32") {
            return placeResult(f, format("({}?{}:{})", mask(f.src[2]), y, x));
        }
        if (n.ends_with("_f32")) {
            throw Error("compute subword " + string(n));
        }
        placeResult(f, aluExpression(n, {x, y, {}}));
    }
    static string halfArgument(const VectorAlu& f, unsigned i) {
        return DescriptorIndices::halfArgument(f, i, [](Operand a) { return operand(a); });
    }
    void halfArithmetic(Name n, Name op, const VectorAlu& f) {
        auto read = [&](Operand a, unsigned i) {
            return !i && (f.mode == VectorAlu::row || f.mode == VectorAlu::lanes) ? string("value")
                                                                                  : operand(a);
        };
        bool native =
            nativeOptions().half || (stage.stage == Program::cs &&
                                     ((options.additional | nativeOptions().shaderBits) & 65536u));
        auto low = halfResult(op, f, false, read, native);
        if (n.starts_with("v_pk_")) {
            return store(f.dst,
                         format("({}|({}<<16u))", low, halfResult(op, f, true, read, native)));
        }
        store(f.dst, place16(f, low, [&] { return operand(f.dst); }));
    }
    void packedLane(Name n, const VectorAlu& f) {
        if (auto it = halfOperations.find(n); it != halfOperations.end()) {
            return halfArithmetic(n, it->second, halfSources(n, f));
        }
        if (n == "v_pack_b32_f16") {
            return store(f.dst, Emitter::packHalfPair(f, [&](Operand a) { return operand(a); }));
        }
        auto part = [&](unsigned i) { return Emitter::mixValue(operand(f.src[i]), f, i); };
        auto val = format("fma({},{},{})", part(0), part(1), part(2));
        if (f.clamp) {
            val = "saturate(" + val + ")";
        }
        if (n == "v_fma_mix_f32") {
            return store(f.dst, bits(val));
        }
        if (n == "v_fma_mixlo_f16" || n == "v_fma_mixhi_f16") {
            unsigned shift = n == "v_fma_mixhi_f16" ? 16 : 0;
            return store(f.dst, format("(({}&{}u)|(narrow16({},hw[1])<<{}u))", operand(f.dst),
                                       shift ? 65535u : 0xffff0000u, val, shift));
        }
        throw Error(string(n));
    }
    static string computePredicate(const VectorAlu& f, Name op) {
        if (narrowComparison(op)) {
            return narrowPredicate(op, f, [](Operand a) { return operand(a); });
        }
        return (op.ends_with("_u64") || op.ends_with("_i64"))
                   ? widePredicate(op, f, [](Operand a) { return operand(a); })
                   : predicate(op, [&](unsigned k, bool fp) { return vArg(f, k, fp); });
    }
    void compare(const VectorAlu& f, Name op, bool laneOnly = false) {
        lines += format("{{bool test=active&&({});\n", computePredicate(f, op));
        if (laneOnly) {
            // Every consumer extracts its own bit from its own private copy.
            store(f.dst, "test?~0u:0u");
            store(f.dst, "test?~0u:0u", 1);
            lines += "}\n";
            return;
        }
        finishVote(f, "test");
    }
    void finishVote(const VectorAlu& f, const string& condition) {
        lines += "uint vote=simd_or((" + condition + ")?(1u<<(tid&31u)):0u);\n";
        if (stage.waveSize == 64) {
            vote(f);
        } else {
            store(f.dst, "vote");
        }
        lines += "}\n";
        // A scheduled wave can reach a second comparison in the same case.
        // Retire both reads of the old ballot before either half publishes again.
        if (scheduled && stage.waveSize == 64) {
            pause(false);
        }
    }
    static string mask(Operand arg) {
        auto x = operand(arg);
        if (arg.words > 1) {
            x = format("((tid&32u)?{}:{})", operand(arg, 1), x);
        }
        return format("(({}>>(tid&31u))&1u)", x);
    }
    void conversion(Name n, const VectorAlu& f) {
        if (n == "v_cvt_u32_f32" || n == "v_cvt_i32_f32") {
            auto fn = n == "v_cvt_i32_f32" ? "toSigned" : "toUnsigned";
            return store(f.dst, format("{}({})", fn, vArg(f, 0, true)));
        }
        if (n == "v_cvt_f16_f32") {
            auto expr = vArg(f, 0, true);
            if (f.clamp) {
                expr = "saturate(" + expr + ")";
            }
            return store(f.dst,
                         format("(({}&0xffff0000u)|narrow16({},hw[1]))", operand(f.dst), expr));
        }
        if (n == "v_cvt_f32_f16") {
            auto value = format("float(as_type<half2>({}).x)", operand(f.src[0]));
            if (f.absolute & 1) {
                value = "fabs(" + value + ")";
            }
            if (f.neg & 1) {
                value = "(-" + value + ")";
            }
            return store(f.dst, bits(value));
        }
        vectorMath(n, f);
    }
    void prefix(Name n, const VectorAlu& f) {
        auto source = operand(f.src[0]);
        auto addend = operand(f.src[1]);
        auto lane = stage.waveSize == 64 ? "(tid&63u)" : "(tid&31u)";
        auto count = n == "v_mbcnt_lo_u32_b32" ? format("min({},32u)", lane)
                                               : format("({0}>32u?{0}-32u:0u)", lane);
        store(f.dst, format("({}+popcount({}&uint((1ul<<{})-1ul)))", addend, source, count));
    }
    void vectorMath(Name op, const VectorAlu& f) {
        bool fp = op.ends_with("_f32");
        if (op == "v_mac_f32" || op == "v_mad_f32" || op == "v_madak_f32" || op == "v_madmk_f32") {
            separateProducts = true;
        }
        std::array<string, 3> args;
        for (unsigned n = 0; n < 3; n++) {
            if (f.src[n]) {
                args[n] = vArg(f, n, fp);
            }
        }
        if (op == "v_fmac_f32" || op == "v_mac_f32") {
            args[2] = real(operand(f.dst));
        }
        auto x = aluExpression(op, args);
        x = outputScale(x, f.modifier);
        if (f.clamp) {
            x = "saturate(" + x + ")";
        }
        if (fp || op == "v_cvt_f32_u32" || op == "v_cvt_f32_i32" ||
            op.starts_with("v_cvt_f32_ubyte")) {
            x = bits(x);
        }
        store(f.dst, x);
    }
    // A VGPR may hold a different descriptor in each lane. Keep the
    // selector separately from the numeric descriptor dword: an EXEC-masked
    // move preserves the selectors of lanes which did not take that edge.
    std::unordered_set<Value> sampleSources, imageSources;
    std::unordered_set<unsigned> samplerLanes, imageLanes;
    // Each equality is independent. Check the selection and retry on both
    // halves of EXEC, including equivalent OR/AND-NOT and CMPX forms.
    struct Waterfall : LaneConditions {
        std::unordered_map<Value, std::pair<Value, Test>> words;
        std::array<Test, 128> conditions{};
        Test remaining = fresh(), required = remaining;
        Waterfall() {
            conditions.fill(~0u);
            conditions[126] = conditions[127] = remaining;
        }
        void add(Value id, Value lane) {
            auto match = fresh();
            words[id] = {lane, match};
            required = both(required, match);
        }
        Test comparison(const Operation& op, const VectorAlu& f) {
            auto a = f.src[0], b = f.src[1];
            if (a.kind == Operand::vector) {
                std::swap(a, b);
            }
            if (a.kind != Operand::scalar || b.kind != Operand::vector ||
                f.mode != VectorAlu::plain || f.neg || f.absolute) {
                return fresh();
            }
            Test matched = 1;
            for (unsigned k = 0; k < a.words; k++) {
                auto it = words.find(lookup(op.reads, reg(a) + k));
                if (it == words.end() || it->second.first != lookup(op.reads, reg(b) + k)) {
                    return fresh();
                }
                matched = both(matched, it->second.second);
            }
            return matched;
        }
        Test source(Operand a, unsigned k) {
            if (a.kind != Operand::scalar) {
                auto bits = immediateWord(a, k).bits;
                if (bits == 0u || bits == ~0u) {
                    return unsigned(bits == ~0u);
                }
                return fresh();
            }
            auto& x = conditions.at(a.value + k);
            if (x == ~0u) {
                x = fresh();
            }
            return x;
        }
        void stepScalar(Name n, const ScalarAlu& f) {
            for (unsigned k = 0; k < f.dst.words; k++) {
                auto x = source(f.src[0], k), y = source(f.src[1], k);
                auto& active = conditions.at(126 + k);
                auto& dst = conditions.at(f.dst.value + k);
                if (n.contains("saveexec")) {
                    dst = std::exchange(active, logic(n, active, x));
                } else if (n.starts_with("s_andn2_wrexec")) {
                    dst = active = both(x, invert(active));
                } else {
                    dst = logic(n, x, y);
                }
            }
        }
        void step(const Operation& op) {
            auto n = op.machine.name();
            if (auto f = std::get_if<ScalarAlu>(&op.fields);
                f && f->dst.kind == Operand::scalar && f->dst.words <= 2) {
                stepScalar(n, *f);
                return;
            }
            auto equal = n.starts_with("v_cmp_eq_") || n.starts_with("v_cmpx_eq_");
            auto eq = equal ? comparison(op, std::get<VectorAlu>(op.fields)) : fresh();
            for (auto dst : op.writes) {
                if (dst.reg < 128) {
                    conditions[dst.reg] = both(eq, conditions[126 + (dst.reg & 1)]);
                }
            }
        }
        bool matches(Test expected, bool wide) const {
            auto same = [&](Test x) {
                return x != ~0u && !meet({{x, true}, {expected, false}}) &&
                       !meet({{x, false}, {expected, true}});
            };
            return same(conditions[126]) && (!wide || same(conditions[127]));
        }
    };
    struct LaneFetch {
        unsigned role, word;
        bool operator==(const LaneFetch&) const = default;
    };
    std::unordered_map<const Operation*, LaneFetch> laneLoads;
    const Operation* definition(Value id) const {
        auto it = definitions.find(id);
        return it == definitions.end() ? nullptr : it->second;
    }
    Value laneValue(const Operation& access, Operand src, unsigned word) const {
        auto first = definition(lookup(access.reads, reg(src) + word));
        auto a = std::get<VectorAlu>(first->fields).src[0];
        return lookup(first->reads, reg(a));
    }
    std::unordered_set<Value> matchedReads;
    Waterfall waterfallWords(const Operation& access, Operand src, unsigned width) {
        Waterfall proof;
        for (unsigned k = 0; k < width; k++) {
            auto id = lookup(access.reads, reg(src) + k);
            auto read = definition(id);
            if (!read || read->machine.name() != "v_readfirstlane_b32") {
                throw Error("partial lane descriptor load");
            }
            auto lane = std::get<VectorAlu>(read->fields).src[0];
            proof.add(id, lookup(read->reads, reg(lane)));
            matchedReads.insert(id);
        }
        return proof;
    }
    bool sameMaskSource(Value x, Value exec, unsigned part) const {
        if (termOf(x) == termOf(exec)) {
            return true;
        }
        auto branch = definition(exec);
        if (branch && branch->machine.name().starts_with("s_mov_b")) {
            auto src = std::get<ScalarAlu>(branch->fields).src[0];
            return part < src.words && scalarWordOf(*branch, src, part) == termOf(x);
        }
        if (!branch || definition(x) != branch ||
            !branch->machine.name().starts_with("s_andn2_wrexec")) {
            return false;
        }
        auto& f = std::get<ScalarAlu>(branch->fields);
        return part < f.dst.words && lookup(branch->writes, reg(f.dst) + part) == x;
    }
    // CMPX narrows EXEC in place. Its saved pre-loop mask and EXEC are
    // two different phis, equal only if every incoming edge agrees.
    void incomingMasks(Waterfall& proof, const Body& body) const {
        for (unsigned k = 0; k < (values.wave64 ? 2u : 1u); ++k) {
            auto exec =
                std::ranges::find(body.merges, 126 + k, [](auto& m) { return m.result.reg; });
            if (exec == body.merges.end()) {
                continue;
            }
            for (auto& phi : body.merges) {
                if (phi.result.reg >= 106) {
                    continue;
                }
                auto same = [&](Value a, Value b) { return sameMaskSource(a, b, k); };
                if (std::ranges::equal(phi.arguments, exec->arguments, same)) {
                    proof.conditions[phi.result.reg] = proof.remaining;
                }
            }
        }
    }
    void checkSelected(const Waterfall& proof, unsigned seen, unsigned width) const {
        if (seen != width) {
            throw Error("a waterfall loop nested in another or split over blocks");
        }
        if (!proof.matches(proof.required, values.wave64)) {
            throw Error("waterfall compares do not select the access lanes");
        }
    }
    void checkWaterfall(const Operation& access, Operand src, unsigned width, size_t block) {
        auto& flow = values.flow.blocks[block];
        auto& ops = values.bodies[block].operations;
        if (flow.exit != Block::branch || flow.targets[0] != block || flow.targets[1] == block ||
            ops.back().machine.name() != "s_cbranch_execnz") {
            throw Error("first lane descriptor outside a waterfall");
        }
        auto proof = waterfallWords(access, src, width);
        incomingMasks(proof, values.bodies[block]);
        unsigned seen = 0;
        for (auto& op : ops) {
            if (&op == &access) {
                checkSelected(proof, seen, width);
            }
            if (!op.writes.empty() && proof.words.contains(op.writes.front().value)) {
                if (!proof.matches(proof.remaining, values.wave64)) {
                    throw Error("masked first lane descriptor read");
                }
                ++seen;
            }
            proof.step(op);
        }
        if (!proof.matches(proof.both(proof.remaining, proof.invert(proof.required)),
                           values.wave64)) {
            throw Error("incorrect waterfall retry mask");
        }
    }
    static void validateLaneWords(const Operation& part, Operand dst,
                                  std::span<const Value> words) {
        if (!dst.words || dst.words > words.size()) {
            throw Error("partial lane descriptor load");
        }
        for (unsigned k = 0; k < dst.words; k++) {
            if (lookup(part.writes, reg(dst) + k) != words[k]) {
                throw Error("partial lane descriptor load");
            }
        }
    }
    bool laneAddressesMatch(const Operation& a, const Operation& b, unsigned delta) const {
        auto& x = std::get<FlatAccess>(a.fields);
        auto& y = std::get<FlatAccess>(b.fields);
        auto same = [&](Operand left, Operand right) {
            if (left.words != right.words) {
                return false;
            }
            for (unsigned k = 0; k < left.words; ++k) {
                if (termOf(lookup(a.reads, reg(left) + k)) !=
                    termOf(lookup(b.reads, reg(right) + k))) {
                    return false;
                }
            }
            return true;
        };
        if (x.saddr.value == 125 || y.saddr.value == 125) {
            if (x.saddr.value != y.saddr.value) {
                return false;
            }
        } else if (!same(x.saddr, y.saddr)) {
            return false;
        }
        return same(x.addr, y.addr) && uint32_t(x.offset) + delta == uint32_t(y.offset);
    }
    void inspectLaneFetch(std::span<const Value> words, unsigned role, const Known& known) {
        auto load = definition(words[0]);
        if (!load || !load->machine.name().starts_with("global_load_dword")) {
            return;
        }
        for (unsigned i = 0; i < words.size();) {
            auto part = definition(words[i]);
            if (!part || !part->machine.name().starts_with("global_load_dword")) {
                throw Error("partial lane descriptor load");
            }
            const auto& f = std::get<FlatAccess>(part->fields);
            paths->runs(*part, known);
            if (!laneAddressesMatch(*load, *part, 4 * i)) {
                throw Error("misaligned lane descriptor loads");
            }
            validateLaneWords(*part, f.dst, words.subspan(i));
            auto [it, inserted] = laneLoads.try_emplace(part, role, i);
            if (!inserted && it->second != LaneFetch{role, i}) {
                throw Error("mixed lane descriptor roles");
            }
            i += f.dst.words;
        }
    }
    size_t laneMergeBlock(Value word) const {
        for (auto index : values.flow.order) {
            auto& phis = values.bodies[index].merges;
            if (std::ranges::contains(phis, word, [](auto& m) { return m.result.value; })) {
                return index;
            }
        }
        throw Error("lane descriptor merge without a block");
    }
    void validateLaneJoin(size_t block, std::span<const Value> words) const {
        auto& order = values.flow.order;
        auto rank = [&](size_t b) { return std::ranges::find(order, b); };
        auto back = [&](size_t pred) { return rank(pred) >= rank(block); };
        if (std::ranges::any_of(values.flow.blocks[block].predecessors, back)) {
            throw Error("first lane descriptor from loop phi");
        }
        auto other = [&](Value v) { return joins.contains(v) && laneMergeBlock(v) != block; };
        if (std::ranges::any_of(words, other)) {
            throw Error("a descriptor joined in several blocks");
        }
        for (auto id : words) {
            auto op = definition(id);
            if (op && rank(paths->blockOf.at(op)) >= rank(block)) {
                throw Error("a descriptor partly joined by control flow");
            }
        }
    }
    void inspectLanePath(std::vector<Value> words, unsigned role, unsigned depth, unsigned& budget,
                         const Known& known) {
        if (!budget || depth > 8) {
            throw Error("per-lane descriptor join limit");
        }
        --budget;
        auto first = std::ranges::find_if(words, [&](auto v) { return joins.contains(v); });
        if (first == words.end()) {
            inspectLaneFetch(words, role, known);
            std::unordered_set<Value> seen;
            return visitLaneWriter(words.front(), role, seen, known);
        }
        auto block = laneMergeBlock(*first);
        validateLaneJoin(block, words);
        auto& preds = values.flow.blocks[block].predecessors;
        for (size_t edge = 0; edge < preds.size(); ++edge) {
            auto path = known;
            paths->edge(path, preds[edge], block);
            if (!paths->meet(path)) {
                continue;
            }
            auto branch = words;
            for (auto& id : branch) {
                if (joins.contains(id)) {
                    id = joins.at(id)->arguments.at(edge);
                }
            }
            inspectLanePath(std::move(branch), role, depth + 1, budget, path);
        }
    }
    std::unordered_map<const Operation*, unsigned> laneWriters;
    void visitLaneWriter(Value id, unsigned role, std::unordered_set<Value>& seen,
                         const Known& known) {
        if (!seen.insert(id).second) {
            return;
        }
        if (joins.contains(id)) {
            for (auto arg : joins.at(id)->arguments) {
                visitLaneWriter(arg, role, seen, known);
            }
            return;
        }
        auto op = definition(id);
        if (!op) {
            return;
        }
        auto name = op->machine.name();
        if (name.starts_with("ds_read")) {
            throw Error("first lane descriptor from LDS");
        }
        if (name != "v_mov_b32" && name != "v_cndmask_b32") {
            return;
        }
        paths->runs(*op, known);
        laneWriters[op] = role;
        auto& f = std::get<VectorAlu>(op->fields);
        for (unsigned i = 0; i < (name == "v_cndmask_b32" ? 2u : 1u); ++i) {
            if (f.src[i].kind == Operand::vector) {
                visitLaneWriter(lookup(op->reads, reg(f.src[i])), role, seen, known);
            }
        }
    }
    void inspectSource(const Operation& op, Operand src, unsigned role, unsigned width,
                       size_t block) {
        if (src.kind != Operand::scalar) {
            return;
        }
        auto id = lookup(op.reads, reg(src));
        (role == 2 ? sampleSources : imageSources).insert(id);
        auto first = definition(id);
        if (!first || first->machine.name() != "v_readfirstlane_b32") {
            return;
        }
        auto lane = std::get<VectorAlu>(first->fields).src[0];
        if (lane.kind != Operand::vector) {
            return;
        }
        for (unsigned k = 1; k < width; k++) {
            auto read = definition(lookup(op.reads, reg(src) + k));
            if (!read || read->machine.name() != "v_readfirstlane_b32") {
                return;
            }
        }
        checkWaterfall(op, src, width, block);
        std::vector<Value> words;
        for (unsigned k = 0; k < width; k++) {
            words.push_back(laneValue(op, src, k));
        }
        unsigned budget = 256;
        if (!paths) {
            paths.emplace(values);
        }
        inspectLanePath(std::move(words), role, 0, budget, {{paths->reach[block], true}});
    }
    void inspectImageSources() {
        for (size_t block = 0; block < values.bodies.size(); block++) {
            for (auto& op : values.bodies[block].operations) {
                if (auto buf = std::get_if<BufferAccess>(&op.fields); buf && buf->data) {
                    inspectSource(op, buf->resource, 4, 4, block);
                }
                auto img = std::get_if<ImageAccess>(&op.fields);
                if (!img || op.machine.name().starts_with("image_bvh")) {
                    continue;
                }
                inspectSource(op, img->resource, 1, 8, block);
                if (img->sampler) {
                    inspectSource(op, img->sampler, 2, 4, block);
                }
            }
        }
    }
    // Table roots contain no numeric descriptor address in the guest SGPRs.
    // Request the base only for uses that actually index the bound heap.
    string rootOffset(unsigned slot, unsigned type = 3) {
        auto root = std::ranges::find_if(stage.roots,
                                         [&](auto& p) { return p.type == type && p.slot == slot; });
        if (root == stage.roots.end()) {
            throw Error("missing dynamic table root");
        }
        if (!std::ranges::contains(result.constants, root->user, &RootParameter::user)) {
            auto param = *root;
            param.words = type == 1 ? 2u : 1u;
            result.constants.push_back(param);
        }
        return format("roots[{}]", root->user);
    }
    string absoluteOffset(const BufferBinding& d, const string& offset) {
        if (d.heap) {
            return offset;
        }
        auto base = rootOffset(d.slot);
        return format("({0}==~0u?~0u:{0}+({1}))", base, offset);
    }
    string laneVariable(unsigned lane, bool sampler) {
        auto& lanesUsed = sampler ? samplerLanes : imageLanes;
        auto name = format("lane{}{}", sampler ? "Sampler" : "Image", lane);
        if (lanesUsed.insert(lane).second) {
            heapLocals += format("uint {}=~0u;\n", name);
        }
        return name;
    }
    string selectorOperand(const Operation& op, Operand src, bool sampler) {
        if (src.kind == Operand::vector) {
            return laneVariable(src.value, sampler);
        }
        if (src.kind == Operand::constant || src.kind == Operand::literal) {
            return "~0u";
        }
        auto id = lookup(op.reads, reg(src));
        if (sampler && samplerSlots.contains(id)) {
            return samplerSlots.at(id);
        }
        if (!pointers.contains(id)) {
            throw Error("untraced per-lane descriptor selection");
        }
        auto& d = pointers.at(id);
        if (indexed(d)) {
            return format("heapOffset{}+{}u", d.index.user, d.offset);
        }
        return absoluteOffset(d, format("{}u", d.offset));
    }
    void writeSelector(const Operation& op, const VectorAlu& f, bool pick) {
        auto sampler = laneWriters.at(&op) == 2;
        auto expr = selectorOperand(op, f.src[0], sampler);
        if (pick) {
            expr =
                format("({}?{}:{})", mask(f.src[2]), selectorOperand(op, f.src[1], sampler), expr);
        }
        lines += format("if(active){}={};\n", laneVariable(f.dst.value, sampler), expr);
    }
    void moveSelector(const Operation& op, const VectorAlu& f) {
        if (f.src[0].kind != Operand::scalar || f.src[0].value >= 106) {
            return;
        }
        auto source = lookup(op.reads, reg(f.src[0]));
        auto lane = f.dst.value;
        if (samplerSlots.contains(source)) {
            if (samplerLanes.insert(lane).second) {
                heapLocals += format("uint laneSampler{}=~0u;\n", lane);
            }
            lines += format("if(active)laneSampler{}={};\n", lane, samplerSlots.at(source));
        }
        if (pointers.contains(source) && indexed(pointers.at(source))) {
            auto& d = pointers.at(source);
            if (imageLanes.insert(lane).second) {
                heapLocals += format("uint laneImage{}=~0u;\n", lane);
            }
            lines +=
                format("if(active)laneImage{}=heapOffset{}+{}u;\n", lane, d.index.user, d.offset);
        }
    }
    void readSelector(const Operation& op, const VectorAlu& f) {
        if (f.src[0].kind != Operand::vector || f.dst.value >= 106) {
            return;
        }
        auto id = lookup(op.writes, reg(f.dst));
        auto lane = f.src[0].value;
        if (sampleSources.contains(id) && samplerLanes.contains(lane)) {
            auto slot = format("firstSampler{}", id);
            heapLocals += format("uint {}=0u;\n", slot);
            if (matchedReads.contains(id)) {
                lines += format("{}=laneSampler{};\n", slot, lane);
            } else {
                broadcastWord(slot, format("laneSampler{}", lane));
            }
            samplerSlots[id] = slot;
        }
        if (imageSources.contains(id) && imageLanes.contains(lane)) {
            auto key = 129 + id;
            auto selector = format("heapOffset{}", key);
            heapLocals += format("uint {}=0u;\n", selector);
            if (matchedReads.contains(id)) {
                lines += format("{}=laneImage{};\n", selector, lane);
            } else {
                broadcastWord(selector, format("laneImage{}", lane));
            }
            pointers[id] = {false, 0, 0, false, false, true, {key}};
        }
    }
    void readFirstLane(const Operation& op, const VectorAlu& f) {
        if (stage.stage == Program::ms && f.src[0].kind == Operand::vector && f.src[0].value == 5) {
            auto key = lookup(op.reads, firstVector + 5);
            if (std::ranges::contains(values.inputs, key, &Binding::value)) {
                return store(f.dst, "v[5]");
            }
        }
        readSelector(op, f);
        if (matchedReads.contains(lookup(op.writes, reg(f.dst)))) {
            return store(f.dst, operand(f.src[0]));
        }
        broadcast(f);
    }
    static string dppLane(const VectorAlu& f) {
        auto c = f.control;
        if (f.mode == VectorAlu::lanes) {
            return format("((tid&24u)|(({}u>>(3u*(tid&7u)))&7u))", c);
        }
        if (c <= 255) {
            return format("((tid&28u)|(({}u>>(2u*(tid&3u)))&3u))", c);
        }
        if (c >= 0x101 && c <= 0x12f) {
            return format("((tid&16u)|((tid{}{}u)&15u))", c < 0x110 ? "+" : "-", c & 15);
        }
        if (c == 0x140 || c == 0x141) {
            return format("((tid&31u)^{}u)", c == 0x140 ? 15 : 7);
        }
        if (c >= 0x150 && c <= 0x15f) {
            return format("((tid&16u)|{}u)", c & 15);
        }
        if (c >= 0x160 && c <= 0x16f) {
            return format("((tid&31u)^{}u)", c & 15);
        }
        throw Error("DPP control");
    }
    static std::pair<string, string> dppMasks(const VectorAlu& f) {
        auto c = f.control;
        string gate = "true", valid = "true";
        if (f.mode == VectorAlu::row) {
            gate = format("(({}u>>((tid>>4u)&3u))&({}u>>((tid>>2u)&3u))&1u)!=0u", f.rowMask,
                          f.bankMask);
            if (c >= 0x101 && c <= 0x10f) {
                valid = format("(tid&15u)<{}u", 16 - (c & 15));
            }
            if (c >= 0x111 && c <= 0x11f) {
                valid = format("(tid&15u)>={}u", c & 15);
            }
        }
        return {gate, valid};
    }
    void dppResult(Name n, const VectorAlu& f) {
        if (n == "v_add_f16") {
            return halfArithmetic(n, "v_add_f32", f);
        }
        if (f.neg || f.absolute || f.clamp || f.modifier) {
            throw Error("DPP modifiers " + string(n));
        }
        if (n == "v_mov_b32") {
            return store(f.dst, "value");
        }
        if (dppInteger(n)) {
            return store(f.dst, aluExpression(n, {"value", operand(f.src[1]), {}}));
        }
        if (n == "v_add_f32" || n == "v_max_f32" || n == "v_min_f32") {
            return store(f.dst, bits(arithmetic(n, {real("value"), real(operand(f.src[1])), {}})));
        }
        throw Error("DPP " + string(n));
    }
    void dpp(Name n, const VectorAlu& f) {
        auto [gate, valid] = dppMasks(f);
        lines += format("{{ushort src=ushort({});uint value=simd_shuffle({},src);bool "
                        "enabled=simd_shuffle(uint(active),src)!=0u;bool valid={};",
                        dppLane(f), operand(f.src[0]), valid);
        if (!f.fi) {
            lines += "valid=valid&&enabled;";
        }
        // DPP8 always supplies zero for a disabled source. DPP16 uses BOUND_CTRL.
        if (f.mode == VectorAlu::lanes || f.bound) {
            lines += "if(!valid)value=0u;";
        } else {
            gate = "(" + gate + ")&&valid";
        }
        lines += "if(" + gate + "){";
        dppResult(n, f);
        lines += "}}\n";
    }
    void permuteRow(const VectorAlu& f, bool cross) {
        auto x = operand(f.src[0]), lo = operand(f.src[1]), hi = operand(f.src[2]);
        lines += format("{{uint pattern=(tid&8u)?{}:{};uint "
                        "from=((tid&16u)^{}u)|((pattern>>(4u*(tid&7u)))&15u);uint "
                        "exchanged=simd_shuffle({},ushort(from));",
                        hi, lo, cross ? 16 : 0, x);
        if (!(f.select & 1)) {
            lines += format("if(!simd_shuffle(uint(active),ushort(from)))exchanged={};",
                            f.select & 2 ? "0u" : operand(f.dst));
        }
        store(f.dst, "exchanged");
        lines += "}\n";
    }
    static string extendedLane(Name n, const VectorAlu& f) {
        auto arg = [&](unsigned i, bool fp) { return vArg(f, i, fp); };
        return extendedInteger(n, f, arg, [&] { return operand(f.dst); });
    }
    static string laneBits(Name n, const VectorAlu& f) {
        auto src = [&](unsigned i) { return operand(f.src[i]); };
        if (n == "v_xnor_b32") {
            return format("(~({}^{}))", src(0), src(1));
        }
        if (n == "v_cvt_pk_u8_f32") {
            return insertByte(vArg(f, 0, true), src(1), src(2));
        }
        if (n == "v_bfe_i32") {
            return format("signedField({},({}&31u)|(({}&31u)<<16u))", src(0), src(1), src(2));
        }
        return {};
    }
    static string integerLanes(Name n, const VectorAlu& f) {
        auto src = [&](unsigned i) { return operand(f.src[i]); };
        if (n == "v_mul_hi_i32") {
            return format("as_type<uint>(mulhi(as_type<int>({}),as_type<int>({})))", src(0),
                          src(1));
        }
        if (n == "v_med3_i32" || n == "v_med3_u32") {
            auto word = [&](unsigned i) {
                return n == "v_med3_i32" ? format("as_type<int>({})", src(i)) : src(i);
            };
            return format("uint(max(min({0},{1}),min(max({0},{1}),{2})))", word(0), word(1),
                          word(2));
        }
        return laneBits(n, f);
    }
    void relativeMove(const Operation& op, const VectorAlu& f) {
        if (f.src[0].kind != Operand::vector || f.dst.kind != Operand::vector) {
            throw Error("an M0-relative move");
        }
        bool write = op.machine.name() == "v_movreld_b32";
        auto base = write ? f.dst.value : f.src[0].value;
        const auto& regs = write ? op.writes : op.reads;
        unsigned count = 0;
        while (base + count < 256 &&
               std::ranges::contains(regs, firstVector + base + count, &Binding::reg)) {
            ++count;
        }
        // BMVI ignores out-of-range destination indices and reads zero for missing sources.
        if (write) {
            lines +=
                format("if(active&&s[124]<{}u)v[{}u+s[124]]={};\n", count, base, operand(f.src[0]));
            return;
        }
        store(f.dst, format("(s[124]<{}u?v[{}u+s[124]]:0u)", count, base));
    }
    void emit(const Operation& op, const VectorAlu& f) {
        auto n = op.machine.name();
        if (multiplyWide(n)) {
            return multiplyAdd64(n, f);
        }
        if (hasCarry(n, f)) {
            return carryMath(n, f);
        }
        if (n == "v_movrels_b32" || n == "v_movreld_b32") {
            return relativeMove(op, f);
        }
        if (n == "v_nop") {
            return;
        }
        if (n == "v_permlane16_b32" || n == "v_permlanex16_b32") {
            return permuteRow(f, n == "v_permlanex16_b32");
        }
        if (f.mode == VectorAlu::row || f.mode == VectorAlu::lanes) {
            return dpp(n, f);
        }
        if (packedIntegers.contains(n)) {
            return store(f.dst, packedInteger(n, f, [](Operand a) { return operand(a); }));
        }
        if (halfIntegers.contains(n)) {
            return placeHalf(f, halfInteger(n, f, [](Operand a) { return operand(a); }));
        }
        if (n.starts_with("v_fma_mix") || n == "v_pack_b32_f16" || halfOperations.contains(n)) {
            return packedLane(n, f);
        }
        if (f.mode == VectorAlu::sdwa) {
            return subwordSelect(n, f);
        }
        plainVector(op, f, n);
    }
    void plainVector(const Operation& op, const VectorAlu& f, Name n) {
        if (n == "v_add_f64" || n == "v_cvt_f32_f64") {
            auto expr = doubleResult(values, op, f, [](Operand src) { return operand(src); });
            if (n == "v_cvt_f32_f64") {
                return store(f.dst, expr);
            }
            return split64(f.dst, expr);
        }
        if (auto expr = extendedLane(n, f); !expr.empty()) {
            return store(f.dst, expr);
        }
        if (f.mode != VectorAlu::plain || f.carry || (f.select && !narrowComparison(n)) ||
            f.modifier > 3) {
            throw Error(format("compute vector modifiers {} mode={} carry={} select={} mod={}", n,
                               int(f.mode), bool(f.carry), unsigned(f.select),
                               unsigned(f.modifier)));
        }
        if (auto expr = integerLanes(n, f); !expr.empty()) {
            return store(f.dst, expr);
        }
        emitVector(op, f, n);
    }
    void singleLane(const Operation& op, const VectorAlu& f, bool write) {
        if (!write) {
            copyOrigins(op, pointers, indices, samplerSlots, dynamicSamplers, spillAddress,
                        codeOffsets);
        }
        auto lane = format("({}&(waveSize-1u))", operand(f.src[1]));
        // Unlike ordinary VALU writes this updates the selected lane even
        // when it is outside EXEC (a common use is spilling an SGPR).
        if (write) {
            lines +=
                format("if(tid%waveSize=={}){}={};\n", lane, operand(f.dst), operand(f.src[0]));
            return;
        }
        lines += format("if(tid%waveSize=={}){{{}{};}}\n", lane, publishWord(), operand(f.src[0]));
        exchangePoint();
        store(f.dst, broadcastResult());
        exchangePoint();
    }
    void trackSelector(const Operation& op, const VectorAlu& f, Name n) {
        if (laneWriters.contains(&op)) {
            writeSelector(op, f, n == "v_cndmask_b32");
        } else if (n == "v_mov_b32") {
            moveSelector(op, f);
        }
    }
    void emitVector(const Operation& op, const VectorAlu& f, Name n) {
        trackSelector(op, f, n);
        if (n == "v_swap_b32") {
            lines += format("{{uint saved={};", operand(f.dst));
            store(f.dst, operand(f.src[0]));
            store(f.src[0], "saved");
            lines += "}\n";
            return;
        }
        if (wideShift(n)) {
            return split64(f.dst, shift64(n, f, [](Operand a) { return operand(a); }));
        }
        if (n == "v_readlane_b32" || n == "v_writelane_b32") {
            return singleLane(op, f, n == "v_writelane_b32");
        }
        if (n.starts_with("v_cmp")) {
            bool local = alternateVotes && alignedMask(f.dst) && op.writes.size() == 2 &&
                         laneMasks.contains(op.writes[0].value) &&
                         laneMasks.contains(op.writes[1].value);
            return compare(f, n, local);
        }
        if (n == "v_cndmask_b32") {
            auto alt = [&](unsigned i) {
                return (f.neg || f.absolute) ? bits(vArg(f, i, true)) : operand(f.src[i]);
            };
            return store(f.dst, format("({}?{}:{})", mask(f.src[2]), alt(1), alt(0)));
        }
        if (n == "v_readfirstlane_b32") {
            return readFirstLane(op, f);
        }
        if (n == "v_mbcnt_lo_u32_b32" || n == "v_mbcnt_hi_u32_b32") {
            return prefix(n, f);
        }
        if (n.starts_with("v_cvt_")) {
            return conversion(n, f);
        }
        vectorMath(n, f);
    }
    static bool ignored(Name n) {
        return n == "s_version" || n == "s_endpgm" || n == "s_inst_prefetch" || n == "s_waitcnt" ||
               n == "s_clause" || n == "s_nop" || n == "s_branch" || n.starts_with("s_cbranch_");
    }
    // resource.rs::spill_loads: compute user data starting at word 16 lives
    // in memory. Follow both halves of the incoming pointer through copies;
    // the high word may be masked down to the guest address width.
    enum class SpillPart { low, high, maskedHigh };
    std::unordered_map<Value, SpillPart> spillAddress;
    bool spilledRoots() const {
        unsigned users = (stage.configuration >> 1) & 31u;
        if (stage.stage != Program::cs || users < 2) {
            return false;
        }
        unsigned first = 128;
        for (auto& root : stage.roots) {
            if (root.words && root.user < 2) {
                return false;
            }
            if (root.words && root.user >= users) {
                first = std::min(first, unsigned(root.user));
            }
        }
        return first == 16;
    }
    void prepareSpill() {
        if (!spilledRoots()) {
            return;
        }
        for (auto b : values.inputs) {
            if (b.reg < 2) {
                spillAddress.emplace(b.value, b.reg ? SpillPart::high : SpillPart::low);
            }
        }
    }
    void spillCopy(const Operation& op, const ScalarAlu& f, Name n) {
        if (n == "s_and_b32") {
            for (unsigned i = 0; i < 2; ++i) {
                auto src = spillAddress.find(scalarInput(op, f.src[i]));
                if (src != spillAddress.end() && src->second == SpillPart::high &&
                    scalarWordOf(op, f.src[1 - i], 0).bits) {
                    spillAddress.emplace(lookup(op.writes, reg(f.dst)), SpillPart::maskedHigh);
                }
            }
            return;
        }
        if ((n != "s_mov_b32" && n != "s_mov_b64") || f.src[0].kind != Operand::scalar) {
            return;
        }
        for (unsigned k = 0; k < f.dst.words; ++k) {
            auto word = f.src[0];
            word.value += k;
            auto src = spillAddress.find(scalarInput(op, word));
            if (src != spillAddress.end()) {
                spillAddress.emplace(lookup(op.writes, reg(f.dst) + k), src->second);
            }
        }
    }
    bool propagate(const Operation& op, const ScalarAlu& f) {
        if (f.src[0].kind != Operand::scalar || f.src[0].value == 125) {
            return false;
        }
        auto it = pointers.find(lookup(op.reads, reg(f.src[0])));
        if (it == pointers.end()) {
            return false;
        }
        auto d = it->second;
        pointers.insert_or_assign(lookup(op.writes, reg(f.dst)), d);
        return true;
    }
    void hardware(Name op, const ScalarAlu& f) {
        HardwareField field(f);
        if (op == "s_getreg_b32") {
            return store(f.dst, field.load());
        }
        lines += field.write(f, operand(f.src[0]));
    }
    void scalarCompare(Name n, const ScalarAlu& f, string x, string y) {
        if (n == "s_cmp_eq_u64" || n == "s_cmp_lg_u64") {
            lines += format("scc={}(({}=={})&&({}=={}));\n", n == "s_cmp_lg_u64" ? "!" : "", x, y,
                            word(f.src[0], 1), word(f.src[1], 1));
            return;
        }
        if (n.starts_with("s_cmpk_")) {
            y = compareImmediate(n, f);
        }
        auto high = [&] { return highWord(f.src[0], [](Operand a) { return operand(a); }); };
        auto test = n.starts_with("s_bitcmp") ? testBit(n, x, y, high) : comparison(n, x, y);
        lines += "scc=" + test + ";\n";
    }
    void scalarAdd(Name n, Operand dst, const string& x, const string& y) {
        IntegerAdd add(n);
        lines += format("{{uint a={},b={};uint c={};scc={};", x, y, add.expression("a", "b"),
                        add.status("a", "b", "c"));
        store(dst, "c");
        lines += "}\n";
    }
    static string word(Operand x, unsigned k) {
        if (k && x.kind == Operand::constant) {
            return x.value >= 193 && x.value <= 208 ? "~0u" : "0u";
        }
        if (k && x.kind == Operand::literal) {
            return "0u";
        }
        return operand(x, k);
    }
    static string logicWord(Name n, const ScalarAlu& f, unsigned k) {
        auto x = word(f.src[0], k);
        auto y = f.src[1] ? word(f.src[1], k) : "";
        if (n == "s_lshl_b32" || n == "s_lshr_b32") {
            return aluExpression(n, {x, y, ""});
        }
        auto expression = scalarLogic(n, x, y);
        if (expression.empty()) {
            throw Error("scalar bitwise " + string(n));
        }
        return expression;
    }
    void logic(Name n, const ScalarAlu& f) {
        // lower.rs: capture both halves before overwriting either input.
        lines += "{uint flags=0u;\n";
        for (unsigned k = 0; k < f.dst.words; k++) {
            lines += format("uint logic{0}={1};flags|=logic{0};\n", k, logicWord(n, f, k));
        }
        for (unsigned k = 0; k < f.dst.words; k++) {
            store(f.dst, format("logic{}", k), k);
        }
        lines += "scc=flags!=0u;}\n";
    }
    void updateExec(Name n, const ScalarAlu& f) {
        // S0 precedes the old EXEC in both forms. WREXEC writes the new mask
        // to both destinations. Save every source before an overlapping SDST.
        Operand exec{Operand::scalar, f.dst.words, 126};
        bool save = n.contains("_saveexec_");
        lines += "{\n";
        for (unsigned k = 0; k < f.dst.words; ++k) {
            auto old = format("old{}", k);
            auto next = scalarLogic(n, word(f.src[0], k), old);
            if (next.empty()) {
                throw Error(string(n));
            }
            lines += format("uint {}={};uint mask{}={};\n", old, operand(exec, k), k, next);
        }
        for (unsigned k = 0; k < f.dst.words; ++k) {
            store(f.dst, format("{}{}", save ? "old" : "mask", k), k);
            store(exec, format("mask{}", k), k);
        }
        lines += "scc=" + any(exec) + ";}\n";
    }
    void scalarSelect(Name n, const ScalarAlu& f) {
        auto other = n.starts_with("s_cmov_") ? f.dst : f.src[1];
        for (unsigned k = 0; k < f.dst.words; k++) {
            store(f.dst, format("(scc?{}:{})", word(f.src[0], k), word(other, k)), k);
        }
    }
    static string countedBits(Name n, const ScalarAlu& f, const string& x, const string& y) {
        if (f.src[0].words == 2 && f.dst.words == 1) {
            return scalarPairBits(n, x, word(f.src[0], 1));
        }
        return scalarBits(n, x, y, [&] { return operand(f.dst); });
    }
    bool scalarWithStatus(Name n, Operand dst, const string& x, const string& y) {
        if (shiftedAdd(n)) {
            lines += format("{{ulong sum={};scc=sum>0xfffffffful;", shiftSum(n, x, y));
            store(dst, "uint(sum)");
        } else if (scalarExtremum(n)) {
            lines += format("{{uint a={},b={};scc={};", x, y, preferFirst(n, "a", "b"));
            store(dst, "scc?a:b");
        } else if (n == "s_not_b32" || n == "s_bfe_i32" || n == "s_bfe_u32" || n == "s_ashr_i32") {
            auto value = n == "s_ashr_i32" ? packedMath("v_ashrrev_i32", y, x, "")
                                           : aluExpression(n, {x, y, ""});
            lines += format("{{uint changed={};scc=changed!=0u;", value);
            store(dst, "changed");
        } else {
            return false;
        }
        lines += "}\n";
        return true;
    }
    void scalarWord(Name n, const ScalarAlu& f) {
        auto x = operand(f.src[0]);
        auto y = f.src[1] ? operand(f.src[1]) : "";
        auto expression = countedBits(n, f, x, y);
        if (!expression.empty()) {
            lines += format("{{uint changed={};", expression);
            store(f.dst, "changed");
            if (bitCondition(n)) {
                lines += "scc=changed!=0u;";
            }
            lines += "}\n";
            return;
        }
        if (scalarTest(n)) {
            return scalarCompare(n, f, x, y);
        }
        if (n.starts_with("s_cselect_") || n.starts_with("s_cmov_")) {
            return scalarSelect(n, f);
        }
        if (scalarWithStatus(n, f.dst, x, y)) {
            return;
        }
        if (addOperation(n)) {
            return scalarAdd(n, f.dst, x, y);
        }
        if (n.ends_with("_b64") || n.ends_with("_b32")) {
            return logic(n, f);
        }
        store(f.dst, aluExpression(n, {x, y, ""}));
    }
    void moveWords(const Operation& op, const ScalarAlu& f) {
        propagate(op, f);
        for (unsigned k = 0; k < f.dst.words; k++) {
            store(f.dst, word(f.src[0], k), k);
        }
    }
    void trackScalar(const Operation& op, const ScalarAlu& f, Name n) {

        if (!spillAddress.empty() && f.dst && f.dst.value != 125) {
            spillCopy(op, f, n);
        }
        copyOrigins(op, pointers, indices, samplerSlots, dynamicSamplers, descriptorChoices);
        propagateIndex(op, f);
        selectOrigins(op, f, [&](Value dst, Value x, Value y, Value) {
            bindChoice(dst, x, y, "scc");
            if (samplerSlots.contains(x) && samplerSlots.contains(y)) {
                auto slot = format("samplerSlot{}", dst);
                heapLocals += format("uint {}=0u;\n", slot);
                lines += format("{}=scc?{}:{};\n", slot, samplerSlots.at(x), samplerSlots.at(y));
                samplerSlots[dst] = slot;
            }
        });
    }
    void emit(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        if (codeArithmetic(op, f, n)) {
            return;
        }
        trackScalar(op, f, n);
        if (n.contains("_wrexec_") || n.contains("_saveexec_")) {
            return updateExec(n, f);
        }
        if (n == "s_barrier") {
            return synchronize();
        }
        if (ignored(n) || n == "s_waitcnt_depctr") {
            return;
        }
        if (stage.stage == Program::ms && n == "s_sendmsg" && (f.immediate & 15) == 9) {
            lines += "vertexLimit=min(vertexLimit,s[124]&4095u);triangleLimit=min(triangleLimit,(s["
                     "124]>>12u)&4095u);\n";
            return;
        }
        if (n == "s_setreg_imm32_b32" || n == "s_getreg_b32" || n == "s_setreg_b32") {
            return hardware(n, f);
        }
        if (n == "s_mov_b32" || n == "s_mov_b64") {
            return moveWords(op, f);
        }
        scalarImmediate(n, f);
    }
    void split64(Operand dst, const string& expr, bool updateScc = false) {
        // Both input words must be captured before an overlapping write.
        lines += "{ulong pair=" + expr + ";\n";
        store(dst, "uint(pair)");
        store(dst, "uint(pair>>32u)", 1);
        if (updateScc) {
            lines += "scc=pair!=0ul;";
        }
        lines += "}\n";
    }
    void scalarImmediate(Name n, const ScalarAlu& f) {
        if (n == "s_round_mode") {
            lines += setRounding(f);
            return;
        }
        if (scalarPairOp(n)) {
            return split64(f.dst, scalarPair(n, f, [](Operand a) { return operand(a); }),
                           pairStatus(n));
        }
        if (n == "s_bfm_b64") {
            return split64(f.dst, fieldMask64(operand(f.src[0]), operand(f.src[1])));
        }
        if (n == "s_mulk_i32") {
            return store(f.dst, format("({}*{}u)", operand(f.dst), uint32_t(int16_t(f.immediate))));
        }
        if (n == "s_addk_i32") {
            return scalarAdd("s_add_i32", f.dst, operand(f.dst),
                             format("{}u", uint32_t(int16_t(f.immediate))));
        }
        if (n == "s_cmovk_i32") {
            return store(f.dst,
                         format("(scc?{}u:{})", uint32_t(int16_t(f.immediate)), operand(f.dst)));
        }
        if (n == "s_movk_i32") {
            return store(f.dst, format("{}u", uint32_t(int16_t(f.immediate))));
        }
        if (!f.src[0]) {
            throw Error(string(n));
        }
        scalarWord(n, f);
    }
    static string any(Operand x) {
        return x.words == 1 ? operand(x) + "!=0u"
                            : format("(({}|{})!=0u)", operand(x), operand(x, 1));
    }
    BufferBinding origin(const Operation& op, Operand source) const {
        auto value = lookup(op.reads, reg(source));
        auto it = pointers.find(value);
        if (it == pointers.end()) {
            throw Error(format("unresolved compute descriptor s{}", source.value));
        }
        return it->second;
    }
    template <typename T> static unsigned binding(std::vector<T>& list, const T& target) {
        auto it = std::ranges::find(list, target);
        if (it != list.end()) {
            return it - list.begin();
        }
        list.push_back(target);
        return list.size() - 1;
    }
    // A computed heap offset is sampled at the scalar load, before any
    // destination aliases its source. Its SSA identity follows SGPR copies.
    string heapLocals;
    struct Choice {
        Value selector;
        std::vector<BufferBinding> alternatives;
    };
    std::unordered_map<Value, Choice> descriptorChoices;
    // lower.rs::heap_index: a sampler is a 16-byte heap record. Capture a
    // lane-derived byte offset before its source SGPR can be overwritten.
    void computeSamplerLoad(const Operation& op, const ScalarLoad& f) {
        if (f.data.words != 4 || f.offset < 0) {
            throw Error("sampler descriptor size");
        }
        auto id = lookup(op.writes, reg(f.data));
        if (auto ix = uniformIndex(op, f.soffset)) {
            dynamicSamplers[id] = {unsigned(f.offset), std::move(*ix)};
        }
        if (f.soffset.value == 125) {
            samplerSlots[id] = format("{}u", f.offset >> 4);
            return;
        }
        auto slot = format("samplerSlot{}", id);
        heapLocals += format("uint {}=0u;\n", slot);
        lines += format("{}=({}+{}u)>>4u;\n", slot, operand(f.soffset), f.offset);
        samplerSlots[id] = slot;
    }
    void samplerJoin(const Merge& phi, std::span<const size_t> predecessors) {
        if (phi.arguments.empty() || !samplerSlots.contains(phi.arguments.front())) {
            return;
        }
        string choice;
        for (size_t i = 0; i < phi.arguments.size(); ++i) {
            auto it = samplerSlots.find(phi.arguments[i]);
            if (it == samplerSlots.end()) {
                return;
            }
            if (i + 1 < phi.arguments.size()) {
                choice += format("previous=={}u?{}:", predecessors[i], it->second);
            } else {
                choice += it->second;
            }
        }
        auto slot = format("samplerSlot{}", phi.result.value);
        heapLocals += format("uint {}=0u;\n", slot);
        lines += format("{}={};\n", slot, choice);
        samplerSlots[phi.result.value] = slot;
    }
    // A selector belongs to its defining instruction. Flatten nested
    // choices here so later SCC and predecessor changes cannot alter it.
    std::optional<string> appendChoice(Choice& out, Value input) const {
        auto first = out.alternatives.size();
        if (auto it = descriptorChoices.find(input); it != descriptorChoices.end()) {
            auto& nested = it->second;
            out.alternatives.append_range(nested.alternatives);
            return format("(choice{}+{}u)", nested.selector, first);
        }
        if (auto it = pointers.find(input); it != pointers.end()) {
            out.alternatives.push_back(it->second);
            return format("{}u", first);
        }
        return {};
    }
    void chooseView(Value id, std::span<const Value> inputs, const auto& condition) {
        Choice out{id, {}};
        string expr;
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto term = appendChoice(out, inputs[i]);
            if (!term) {
                return;
            }
            expr += i + 1 < inputs.size() ? condition(i) + "?" + *term + ":" : *term;
        }
        auto& first = out.alternatives.front();
        if (std::ranges::all_of(out.alternatives, [&](auto& view) { return view == first; })) {
            pointers[id] = first;
            return;
        }
        if (out.alternatives.size() > 256) {
            throw Error("a descriptor joined too often");
        }
        heapLocals += format("uint choice{}=0u;\n", id);
        lines += format("choice{}={};\n", id, expr);
        descriptorChoices[id] = std::move(out);
    }
    void descriptorJoin(const Merge& phi, std::span<const size_t> predecessors) {
        if (phi.arguments.empty() || phi.result.reg >= 128) {
            return;
        }
        auto branch = [&](size_t i) { return format("previous=={}u", predecessors[i]); };
        if (phi.arguments.size() == 2) {
            return bindChoice(phi.result.value, phi.arguments[0], phi.arguments[1], branch(0));
        }
        chooseView(phi.result.value, phi.arguments, branch);
    }
    void bindChoice(Value id, Value lhs, Value rhs, const string& test) {
        auto indirect = [&](Value v) {
            return pointers.contains(v) && indexed(pointers.at(v)) &&
                   !descriptorChoices.contains(v);
        };
        if (!indirect(lhs) || !indirect(rhs)) {
            return chooseView(id, std::array{lhs, rhs}, [&](size_t) { return test; });
        }
        auto a = pointers.at(lhs), b = pointers.at(rhs);
        if (a != b) {
            heapLocals += format("uint heapOffset{}=0u;\n", 129 + id);
            lines += format("heapOffset{}={}?heapOffset{}+{}u:heapOffset{}+{}u;\n", 129 + id, test,
                            a.index.user, a.offset, b.index.user, b.offset);
            a.offset = 0;
            a.index.user = 129 + id;
        }
        pointers[id] = a;
    }
    static bool indexed(const BufferBinding& d) {
        return d.heap && d.index.user > 128;
    }
    static string heapSlot(const BufferBinding& d) {
        return format("((heapOffset{}+{}u)>>5u)", d.index.user, d.offset);
    }
    string bufferEntry(const BufferBinding& d) {
        result.heapBuffers = true;
        return format("heap->entries[min({},heap->header.x)]", heapSlot(d));
    }
    // A uniform descriptor may be one incoming arm of a later PHI. Only
    // its original load, not the merged consumer, tells us when it is live.
    size_t currentBlock = 0;
    std::array<std::optional<BufferGuard>, 125> rootLoads{};
    BufferGuard loadGuard(unsigned user) const {
        const auto& from = values.flow.blocks[currentBlock].predecessors;
        if (!currentBlock || from.size() != 1) {
            return {};
        }
        const auto& parent = values.flow.blocks[from.front()];
        if (parent.exit != Block::branch || parent.targets[0] == parent.targets[1]) {
            return {};
        }
        const auto& ops = values.bodies[from.front()].operations;
        auto branch = ops.back().machine.name();
        if (branch != "s_cbranch_scc0" && branch != "s_cbranch_scc1") {
            return {};
        }
        // Arithmetic can overwrite SCC between the comparison and the branch.
        auto scc = lookup(ops.back().reads, condition);
        auto cmp = std::ranges::find_if(ops, [&](const Operation& op) {
            return std::ranges::contains(op.writes, scc, &Binding::value);
        });
        if (cmp == ops.end() ||
            (cmp->machine.name() != "s_cmp_eq_u32" && cmp->machine.name() != "s_cmp_eq_i32")) {
            return {};
        }
        auto& src = std::get<ScalarAlu>(cmp->fields).src;
        auto path = uniformIndex(*cmp, src[0]);
        if (literalMask(src[1]) != 0 || !path || path->user != user || path->steps.size() != 1 ||
            path->steps.front().code != DescriptorStep::mask) {
            return {};
        }
        bool taken = parent.targets[0] == currentBlock;
        return {path->steps.front().value, taken == (branch == "s_cbranch_scc0")};
    }
    void finishGuards() {
        // Group IDs overwrite their SGPRs after root initialization in prepare().
        unsigned first = (stage.configuration >> 1) & 31u;
        unsigned end = first + std::popcount((stage.configuration >> 7) & 7u);
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            auto& d = result.buffers[i];
            auto user = d.index.user;
            if (!d.heap || user >= rootLoads.size() || (user >= first && user < end) ||
                ((result.writableBuffers >> i) & 1u)) {
                continue;
            }
            if (auto guard = rootLoads[user]; guard && guard->mask) {
                result.bufferGuards.resize(i + 1);
                result.bufferGuards[i] = *guard;
            }
        }
    }
    void storeDescriptorRange(const ScalarLoad& f, BufferBinding& d) {
        if (indexed(d)) {
            auto entry = bufferEntry(d);
            for (unsigned k = 0; k < 4; ++k) {
                store(f.data, format("{}.descriptor[{}]", entry, k), k);
            }
            return;
        }
        auto at = binding(result.buffers, d);
        for (unsigned k = 0; k < 4; k++) {
            store(f.data, format("ranges[{}][{}]", at * 2 + 1, k), k);
        }
    }
    // Keep a compact provenance graph for dynamic heap indices. An SGPR may
    // be overwritten by its own load, so use SSA values, never register numbers.
    struct HeapRead {
        unsigned buffer;
        Value address;
        unsigned offset;
    };
    static constexpr Value noAddress = UINT32_MAX;
    std::unordered_map<Value, HeapRead> heapReads;
    std::unordered_map<Value, Value> heapSources;
    void rememberRead(const Operation& op, const ScalarLoad& f, unsigned buffer) {
        if (f.offset < 0 || f.soffset.kind != Operand::scalar) {
            return;
        }
        auto address = f.soffset.value == 125 ? noAddress : lookup(op.reads, reg(f.soffset));
        for (unsigned i = 0; i < f.data.words; ++i) {
            auto value = lookup(op.writes, reg(f.data) + i);
            heapReads.emplace(value, HeapRead{buffer, address, unsigned(f.offset) + i * 4});
        }
    }
    // Follow scalar SSA definitions back from each actual heap load. A missing
    // definition, a different stride, or an extra consumer keeps HeapDrawScan.
    std::unordered_map<Value, const Operation*> addressDefs;
    const Operation* addressDef(Value id, Name name) const {
        auto it = addressDefs.find(id);
        if (it == addressDefs.end() || it->second->machine.name() != name) {
            return nullptr;
        }
        return it->second;
    }
    static Value scalarInput(const Operation& op, Operand src) {
        if (src.kind != Operand::scalar) {
            return noAddress;
        }
        auto it = std::ranges::find(op.reads, src.value, &Binding::reg);
        return it == op.reads.end() ? noAddress : it->value;
    }
    Value scalarBase(Value id, Name name, unsigned amount) const {
        auto op = addressDef(id, name);
        if (!op) {
            return noAddress;
        }
        auto& alu = std::get<ScalarAlu>(op->fields);
        if (name == "s_addk_i32") {
            return alu.immediate == amount ? scalarInput(*op, alu.dst) : noAddress;
        }
        if (indexConstant(*op, alu.src[1]) != amount) {
            return noAddress;
        }
        return scalarInput(*op, alu.src[0]);
    }
    Value addBase(Value id, unsigned amount) const {
        auto base = scalarBase(id, "s_add_i32", amount);
        return base != noAddress ? base : scalarBase(id, "s_addk_i32", amount);
    }
    const HeapRead* readAt(Value id) const {
        auto it = heapReads.find(id);
        return it == heapReads.end() ? nullptr : &it->second;
    }
    const HeapRead* heapIndexRead(Value offset) const {
        return readAt(scalarBase(offset, "s_lshl_b32", 5));
    }
    // Two adjacent pointers in each record. The first selects its second
    // texture when nonzero and falls back to the first. The other uses both.
    bool listField(const HeapRead& field, unsigned word, unsigned at, unsigned records,
                   Value record) const {
        if (field.buffer != records || field.offset > at) {
            return false;
        }
        auto pointer = readAt(addBase(field.address, at - field.offset));
        return pointer && pointer->buffer == records && pointer->address == record &&
               pointer->offset == word;
    }
    bool listFields(unsigned records, Value record) const {
        unsigned fields = 0;
        for (auto& [key, source] : heapSources) {
            auto read = heapIndexRead(source);
            if (!read) {
                return false;
            }
            if (read->buffer == records && !read->offset && addBase(read->address, 40) == record) {
                continue;
            }
            unsigned before = fields;
            for (unsigned i = 0; i < 4; ++i) {
                if (listField(*read, 4 * (i / 2), 924 + 4 * (i % 2), records, record)) {
                    fields |= 1u << i;
                }
            }
            if (before == fields) {
                return false;
            }
        }
        return fields == 15;
    }
    void recognizeList() {
        for (auto& [record, source] : heapReads) {
            if (source.offset || scalarBase(source.address, "s_lshl_b32", 2) == noAddress) {
                continue;
            }
            auto first = heapIndexRead(heapSources.begin()->second);
            if (first && listFields(first->buffer, record)) {
                result.textureList = TextureList{
                    result.buffers[first->buffer], result.buffers[source.buffer], 4, 0, 924, 928};
                return;
            }
        }
    }
    std::optional<Value> comparedToZero(size_t block) const {
        auto& body = values.bodies[block].operations;
        if (body.empty() || body.back().machine.name() != "s_cbranch_scc1") {
            return {};
        }
        auto cmp = addressDef(lookup(body.back().reads, condition), "s_cmp_eq_u32");
        if (!cmp) {
            return {};
        }
        auto& alu = std::get<ScalarAlu>(cmp->fields);
        if (literalMask(alu.src[1]) != 0) {
            return {};
        }
        return scalarInput(*cmp, alu.src[0]);
    }
    bool loopLimit(Value counter, Value limit) const {
        for (auto& body : values.bodies) {
            for (auto& phi : body.merges) {
                if (phi.result.value == counter && phi.arguments.size() == 2) {
                    return countedBackEdge(phi, limit);
                }
            }
        }
        return false;
    }
    bool countedBackEdge(const Merge& phi, Value limit) const {
        auto init = addressDef(phi.arguments[0], "s_mov_b32");
        if (!init || literalMask(std::get<ScalarAlu>(init->fields).src[0]) != 0 ||
            addBase(phi.arguments[1], 1) != phi.result.value) {
            return false;
        }
        for (auto& body : values.bodies) {
            if (body.operations.empty() ||
                body.operations.back().machine.name() != "s_cbranch_scc0") {
                continue;
            }
            auto cmp = addressDef(lookup(body.operations.back().reads, condition), "s_cmp_eq_u32");
            if (cmp && cmp->reads.size() == 2 && cmp->reads[0].value == phi.arguments[1] &&
                cmp->reads[1].value == limit) {
                return true;
            }
        }
        return false;
    }
    void recognizeCounted() {
        if (values.bodies.size() < 3 || heapSources.size() != 1) {
            return;
        }
        auto gate = comparedToZero(0), limit = comparedToZero(1);
        auto field = heapIndexRead(heapSources.begin()->second);
        if (!gate || !limit || !field || field->offset != 12) {
            return;
        }
        auto count = readAt(*limit);
        auto counter = scalarBase(addBase(field->address, 128), "s_mul_i32", 144);
        if (!count || count->offset || count->address != noAddress || !loopLimit(counter, *limit)) {
            return;
        }
        auto root = scalarBase(*gate, "s_and_b32", 1);
        auto input = std::ranges::find(values.inputs, root, &Binding::value);
        if (input == values.inputs.end()) {
            return;
        }
        for (auto& parameter : result.constants) {
            unsigned word = unsigned(input->reg) - parameter.user;
            if (word < parameter.words) {
                result.textureReach = TextureReach{parameter.slot,
                                                   word,
                                                   1,
                                                   result.buffers[count->buffer],
                                                   result.buffers[field->buffer],
                                                   144,
                                                   140};
                return;
            }
        }
    }
    void recognizeTexturePlan() {
        if (stage.stage != Program::cs || heapSources.empty() || result.heapTextures.empty()) {
            return;
        }
        for (auto& body : values.bodies) {
            for (auto& op : body.operations) {
                if (std::holds_alternative<ScalarAlu>(op.fields)) {
                    for (auto w : op.writes) {
                        addressDefs.emplace(w.value, &op);
                    }
                }
            }
        }
        if (heapSources.size() == 1) {
            recognizeCounted();
        } else {
            recognizeList();
        }
    }
    void loadDescriptor(const Operation& op, const ScalarLoad& f, BufferBinding& d) {
        if (f.offset < 0) {
            throw Error("negative descriptor offset");
        }
        if (d.heap) {
            if (auto ix = uniformIndex(op, f.soffset)) {
                d.index = std::move(*ix);
            } else {
                d.index.user = 129 + lookup(op.writes, reg(f.data));
                heapSources.emplace(d.index.user, lookup(op.reads, reg(f.soffset)));
                heapLocals += format("uint heapOffset{}=0u;\n", d.index.user);
                lines += format("heapOffset{}={};\n", d.index.user, operand(f.soffset));
            }
        } else if (f.soffset.value != 125) {
            auto key = 129 + lookup(op.writes, reg(f.data));
            auto relative = format("{}+{}u", operand(f.soffset), d.offset + unsigned(f.offset));
            heapLocals += format("uint heapOffset{}=~0u;\n", key);
            lines += format("heapOffset{}={};\n", key, absoluteOffset(d, relative));
            d = {false, 0, 0, false, false, true, {key}};
            return;
        }
        if (d.heap && d.index.user < rootLoads.size()) {
            // A second load, even a wider one, may reach the same host binding.
            auto& guard = rootLoads[d.index.user];
            guard = !guard && f.data.words == 4 ? loadGuard(d.index.user) : BufferGuard{};
        }
        d.offset += f.offset;
    }
    bool codeArithmetic(const Operation& op, const ScalarAlu& f, Name n) {
        if (n == "s_getpc_b64") {
            if (codeOffsets.empty()) {
                findCodeAddresses(values);
            }
            auto next = op.machine.end();
            store(f.dst, format("{}u", next));
            store(f.dst, "0u", 1);
            return true;
        }
        if (n == "s_subb_u32") {
            lines += format("{{uint a={},b={},diff=a-b,total=diff-uint(scc);scc=a<b||total>diff;",
                            operand(f.src[0]), operand(f.src[1]));
            store(f.dst, "total");
            lines += "}\n";
            return true;
        }
        if (n == "s_addc_u32") {
            lines += format("{{uint a={},b={},sum=a+b,total=sum+uint(scc);scc=sum<a||total<sum;",
                            operand(f.src[0]), operand(f.src[1]));
            store(f.dst, "total");
            lines += "}\n";
            return true;
        }
        return false;
    }
    void codeLoad(Operand dst, uint32_t base, const string& address) {
        firstCodeByte = std::min(firstCodeByte, base & ~3u);
        // Sample the address once, before overwriting an overlapping source.
        lines += format("{{uint codeAddress={};\n", address);
        for (unsigned k = 0; k < dst.words; ++k) {
            store(dst, format("codeDword(codeAddress+{}u)", k * 4), k);
        }
        lines += "}\n";
    }
    bool codeScalarLoad(const Operation& op, const ScalarLoad& f) {
        auto base = codeOffset(op, f.base);
        if (!base || !op.machine.name().starts_with("s_load_dword")) {
            return false;
        }
        auto offset = uint32_t(f.offset);
        codeLoad(f.data, *base + offset,
                 format("{}+{}+{}u", operand(f.base), operand(f.soffset), offset));
        return true;
    }
    string laneRecord(unsigned role) {
        if (role == 4) {
            result.heapBuffers = true;
            return "heap->entries[min(descriptorAt>>5u,heap->header.x)].descriptor";
        }
        if (role == 2) {
            result.heapSamplers = result.samplerWords = true;
            return heapWords("samplerHeap", "(descriptorAt>>4u)");
        }
        result.heapImageWords = true;
        return heapWords("textureHeap", "(descriptorAt>>5u)");
    }
    // resource.rs::fetched: keep the table-relative byte address associated
    // with the active lanes, independently of the visible descriptor words.
    void laneFetch(const Operation& op, const FlatAccess& f, LaneFetch fetch) {
        bool sampler = fetch.role == 2;
        auto base = f.saddr.value == 125 ? f.addr : f.saddr;
        auto address = tableSum(termOf(lookup(op.reads, reg(base))));
        if (!address.base || !pointers.contains(*address.base)) {
            throw Error("untraced lane descriptor address");
        }
        auto d = pointers.at(*address.base);
        auto offset = operand(base);
        if (f.saddr.value != 125) {
            offset += "+" + operand(f.addr);
        }
        offset += format("+{}u", uint32_t(f.offset) - 4 * fetch.word);
        lines += format("if(active){{uint descriptorAt={};\n", absoluteOffset(d, offset));
        if (!fetch.word) {
            lines += format("{}=descriptorAt{};\n", laneVariable(f.dst.value, sampler),
                            sampler ? ">>4u" : "");
        }
        auto record = laneRecord(fetch.role);
        for (unsigned k = 0; k < f.dst.words; k++) {
            auto expr = fetch.role == 1
                            ? viewInfo(result, 0, "(descriptorAt>>5u)").metadata(fetch.word + k)
                            : format("{}[{}]", record, k + fetch.word);
            lines += format("{}={};\n", operand(f.dst, k), expr);
        }
        lines += "}\n";
    }
    void emit(const Operation& op, const FlatAccess& f) {
        auto n = op.machine.name();
        if (f.lds) {
            throw Error(string(n));
        }
        if (laneLoads.contains(&op)) {
            return laneFetch(op, f, laneLoads.at(&op));
        }
        if (f.saddr.value == 125 && n.starts_with("global_load_dword")) {
            if (auto base = codeOffset(op, f.addr)) {
                auto offset = uint32_t(f.offset);
                return codeLoad(f.dst, *base + offset, format("{}+{}u", operand(f.addr), offset));
            }
        }
        if (n == "global_load_ushort" || n == "global_load_sshort" || n == "global_load_ubyte" ||
            n == "global_load_sbyte") {
            return globalSubword(n, f);
        }
        globalMemory(n, f);
    }
    static string globalAddress(const FlatAccess& f) {
        bool scalar = f.saddr.value != 125;
        auto base = scalar ? f.saddr : f.addr;
        auto address = format("(ulong({})|(ulong({})<<32u))", operand(base), operand(base, 1));
        if (scalar) {
            address += "+ulong(" + operand(f.addr) + ")";
        }
        // lower.rs::global_address: add the unsigned lane offset and signed
        // instruction offset before dropping the upper 16 non-address bits.
        return format("(({}+{}ul)&0xfffffffffffful)", address, uint64_t(int64_t(f.offset)));
    }
    void globalAtomic(Name n, const FlatAccess& f) {
        result.globalMemory = true;
        result.globalWrites = true;
        auto value = operand(f.data);
        if (!f.cache.glc && (n == "global_atomic_fmin" || n == "global_atomic_fmax")) {
            lines += format("if(active)guestAtomicBound(memoryMap,{},{},{});\n", globalAddress(f),
                            value, n == "global_atomic_fmax");
            return;
        }
        if (n != "global_atomic_add" && n != "global_atomic_sub") {
            throw Error(string(n));
        }
        auto assign = f.cache.glc && f.dst ? operand(f.dst) + "=" : "";
        lines += format("if(active){}guestAtomicAdd(memoryMap,{},{});\n", assign, globalAddress(f),
                        n == "global_atomic_sub" ? "0u-" + value : value);
    }
    void globalSubword(Name n, const FlatAccess& f) {
        // lower.rs::flat: the last byte of a dword can begin a halfword.
        // Resolve its high byte independently across a 64 KiB page boundary.
        result.globalMemory = true;
        bool halfword = n.ends_with("short");
        lines += format("if(active){{ulong base={};uint shift=uint(base&3ul)*8u;"
                        "base&=~3ul;uint word=guestRead(memoryMap,base)>>shift;\n",
                        globalAddress(f));
        if (halfword) {
            lines += "if(shift==24u)word|=guestRead(memoryMap,base+4ul)<<8u;\n";
        }
        store(f.dst, Emitter::subword("word", halfword ? 4 : 0, n.starts_with("global_load_s")));
        lines += "}\n";
    }
    void globalMemory(Name n, const FlatAccess& f) {
        if (n.starts_with("global_atomic_")) {
            return globalAtomic(n, f);
        }
        bool load = n.starts_with("global_load_dword");
        if (!load && !n.starts_with("global_store_dword")) {
            throw Error(string(n));
        }
        result.globalMemory = true;
        result.globalWrites |= !load;
        // Sample both halves before overwriting an overlapping address VGPR.
        lines += format("if(active){{ulong base={};\n", globalAddress(f));
        auto data = load ? f.dst : f.data;
        for (unsigned k = 0; k < data.words; ++k) {
            if (load) {
                store(data, format("guestRead(memoryMap,base+{}u)", k * 4), k);
            } else {
                lines += format("guestWrite(memoryMap,base+{}u,{});\n", k * 4, operand(data, k));
            }
        }
        lines += "}\n";
    }
    void loadSpillWord(const Operation& op, Operand dst, unsigned k, unsigned user) {
        auto param = std::ranges::find_if(stage.roots, [&](const RootParameter& root) {
            return root.user >= 16 && user >= root.user && user - root.user < root.words;
        });
        if (param == stage.roots.end()) {
            // A wide load can extend into padding beyond the last argument.
            return store(dst, "0u", k);
        }
        auto id = lookup(op.writes, reg(dst) + k);
        if (param->type == 0) {
            if (param->user >= 128 || param->words > 128u - param->user) {
                throw Error("spilled constant register range");
            }
            if (std::ranges::find(result.constants, param->user, &RootParameter::user) ==
                result.constants.end()) {
                result.constants.push_back(*param);
            }
            indices[id] = {user};
            return store(dst, format("roots[{}]", user), k);
        }
        if (param->type != 1 && param->type != 3) {
            throw Error("unsupported spilled root");
        }
        // Descriptor addresses are symbolic; use the same direct/table
        // binding as an ordinary root instead of exposing a host pointer.
        if (param->type == 3 && user == param->user) {
            tableRoots.insert(id);
        }
        pointers[id] = {false, 4u * (user - param->user), param->slot, param->type == 1};
        store(dst, "0u", k);
    }
    bool spillLoad(const Operation& op, const ScalarLoad& f) {
        if (spillAddress.empty() || !op.machine.name().starts_with("s_load_dword")) {
            return false;
        }
        auto high = f.base;
        ++high.value;
        auto lo = spillAddress.find(scalarInput(op, f.base));
        auto hi = spillAddress.find(scalarInput(op, high));
        if (lo == spillAddress.end() || lo->second != SpillPart::low || hi == spillAddress.end() ||
            hi->second == SpillPart::low) {
            return false;
        }
        auto offset = scalarWordOf(op, f.soffset, 0).bits;
        if (!offset) {
            throw Error("computed offset into spilled roots");
        }
        auto first = (64u + uint32_t(f.offset) + *offset) / 4u;
        for (unsigned k = 0; k < f.data.words; ++k) {
            loadSpillWord(op, f.data, k, first + k);
        }
        return true;
    }
    bool memoryScalarLoad(const Operation& op, const ScalarLoad& f) {
        if (!op.machine.name().starts_with("s_load_dword") || f.base.kind != Operand::scalar) {
            return false;
        }
        auto base = scalarInput(op, f.base);
        if (pointers.contains(base) || descriptorChoices.contains(base) ||
            spillAddress.contains(base)) {
            return false;
        }
        // lower.rs::memory_smem: snapshot the numeric pair before a load can
        // replace it. The immediate is signed, the scalar offset unsigned.
        result.globalMemory = true;
        lines += format("{{ulong address=(ulong({})|(ulong({}&65535u)<<32u))+{}ul+ulong({});\n",
                        operand(f.base), operand(f.base, 1), uint64_t(int64_t(f.offset)),
                        operand(f.soffset));
        for (unsigned k = 0; k < f.data.words; ++k) {
            store(f.data, format("guestRead(memoryMap,address+{}u)", k * 4), k);
        }
        lines += "}\n";
        return true;
    }
    bool builtScalar(const Operation& op, const ScalarLoad& f) {
        auto built = computedView(op, f.base, pointers, descriptorChoices);
        if (!built) {
            return false;
        }
        result.globalMemory = true;
        lines += "{\n";
        // Loads can overwrite their own address or control pair.
        scalarView(
            f, *built, [](Operand a) { return operand(a); },
            [&](unsigned k, const string& addr) {
                lines += format("uint raw{}=guestRead(memoryMap,{});\n", k, addr);
            });
        for (unsigned i = 0; i < f.data.words; ++i) {
            store(f.data, format("raw{}", i), i);
        }
        lines += "}\n";
        return true;
    }
    bool builtBuffer(const Operation& op, const BufferAccess& f) {
        auto built = computedView(op, f.resource, pointers, descriptorChoices);
        if (!built) {
            return false;
        }
        bool write = op.machine.name().starts_with("buffer_store_dword");
        if (!write && !op.machine.name().starts_with("buffer_load_dword")) {
            return false;
        }
        result.globalMemory = true;
        result.globalWrites |= write;
        lines += "if(active){\n";
        viewWords(
            f, *built, [](Operand a) { return operand(a); },
            [&](unsigned k, const string& addr) {
                if (write) {
                    lines += format("guestWrite(memoryMap,{},{});\n", addr, operand(f.data, k));
                } else {
                    lines += format("uint raw{}=guestRead(memoryMap,{});\n", k, addr);
                }
            });
        if (!write) {
            for (unsigned k = 0; k < f.data.words; ++k) {
                store(f.data, format("raw{}", k), k);
            }
        }
        lines += "}\n";
        return true;
    }
    void emit(const Operation& op, const ScalarLoad& inputLoad) {
        auto f = tableLoad(op, inputLoad, pointers);
        if (spillLoad(op, f) || codeScalarLoad(op, f) || memoryScalarLoad(op, f)) {
            return;
        }
        if (f.soffset.kind != Operand::scalar) {
            throw Error("dynamic scalar offset");
        }
        auto n = op.machine.name();
        if (n.starts_with("s_load_dword")) {
            return loadView(op, f, origin(op, f.base));
        }
        if (!n.starts_with("s_buffer_load_dword")) {
            throw Error(string(n));
        }
        if (builtScalar(op, f)) {
            return;
        }
        withDescriptor(op, f.base, [&](const BufferBinding& d) { scalarBuffer(op, f, d); });
    }
    void loadView(const Operation& op, const ScalarLoad& f, BufferBinding d) {
        if (d.samplerHeap || (descriptorLoads.contains(&op) && descriptorLoads.at(&op) == 2)) {
            if (d.heap) {
                computeSamplerLoad(op, f);
            } else {
                auto id = lookup(op.writes, reg(f.data));
                auto offset = format("{}+{}u", operand(f.soffset), unsigned(f.offset) + d.offset);
                auto slot = format("samplerSlot{}", id);
                heapLocals += format("uint {}=~0u;\n", slot);
                lines += format("{}={}>>4u;\n", slot, absoluteOffset(d, offset));
                samplerSlots[id] = slot;
            }
            samplerData(op, f, result,
                        [&](unsigned k, const string& expr) { store(f.data, expr, k); });
            return;
        }
        rememberView(op);
        loadDescriptor(op, f, d);
        if (f.data.words == 4) {
            storeDescriptorRange(f, d);
        }
        for (unsigned k = 0; k < f.data.words; k++) {
            auto source = d;
            source.offset += 4 * k;
            auto id = lookup(op.writes, reg(f.data) + k);
            pointers[id] = source;
            if (f.data.words >= 8 && wordReads.contains(id)) {
                storeImageWord(f, d, k);
            }
        }
    }
    void storeImageWord(const ScalarLoad& f, BufferBinding source, unsigned k) {
        source.offset += 32 * (k / 8);
        ImageBinding image{source, 1, false, true};
        ImageInfo info;
        if (indexed(source)) {
            image.origin.index = {};
            binding(result.heapTextures, image);
            result.heapImageWords = true;
            info = viewInfo(result, 0, heapSlot(source));
        } else {
            result.imageWords = true;
            image.metadataOnly = true;
            info = viewInfo(result, imageSlot(image));
        }
        store(f.data, info.metadata(k % 8), k);
    }
    // A second form may leave a constant, in-table span to the dispatch
    // check. Keep indirect and far reads guarded in MSL, including short
    // vector tails. Null views remain zero even when they have no backing.
    bool hostRead(const BufferBinding& d, Operand base, uint32_t offset, unsigned words) {
        if (!(options.additional & 8192u) || d.direct || d.heap || d.offset % 32 ||
            d.index != DescriptorPath{} || !words) {
            return false;
        }
        auto constant = base.kind == Operand::scalar && base.value == 125 ? std::optional{0u}
                                                                          : literalMask(base);
        if (!constant) {
            return false;
        }
        auto end = uint64_t(*constant) + offset + 4 * words;
        if (end > 16384) {
            return false;
        }
        auto& reads = checkedByHost();
        for (auto& read : reads) {
            if (read.slot == d.slot && read.entry == d.offset / 32) {
                read.bytes = std::max(read.bytes, unsigned(end));
                return true;
            }
        }
        reads.push_back({d.slot, d.offset / 32, unsigned(end)});
        return true;
    }
    std::vector<FixedRead>& checkedByHost() {
        if (!result.fixedReads) {
            result.fixedReads.emplace();
        }
        return *result.fixedReads;
    }
    void scalarBuffer(const Operation& op, const ScalarLoad& f, const BufferBinding& d) {
        string source;
        if (indexed(d)) {
            source = format("{0}.bytes,{0}.range", bufferEntry(d));
        } else {
            auto idx = binding(result.buffers, d);
            indexFromBuffer(op, f, idx);
            rememberRead(op, f, idx);
            source = format("b{0},ranges[2*{0}]", idx);
        }
        auto load = hostRead(d, f.soffset, f.offset, f.data.words) ? "fixed32" : "read32";
        lines += format("{{uint byteOffset={}+{}u;\n", operand(f.soffset), unsigned(f.offset));
        for (unsigned k = 0; k < f.data.words; k++) {
            store(f.data, format("{}({},byteOffset+{}u)", load, source, 4 * k), k);
        }
        lines += "}\n";
    }
    void writeBuffer(Name n, const BufferAccess& f, unsigned at, const string& offset) {
        result.writableBuffers |= uint64_t{1} << at;
        if (options.additional & 8192u) {
            checkedByHost();
        }
        if (n.starts_with("buffer_store_format_")) {
            return storeFormatted(n, f, at, offset);
        }
        auto data = [&](unsigned k) { return operand(f.data, k); };
        if (n.starts_with("buffer_atomic_")) {
            auto assign = f.cache.glc ? data(0) + "=" : "";
            lines += "if(active)" + assign + bufferAtomicCall(n, at, offset, data) + ";\n";
            return;
        }
        lines += "if(active)" + rawBufferStore(n, at, offset, f.data.words, data);
    }
    void storeFormatted(Name n, const BufferAccess& f, unsigned at, const string& offset) {
        result.formatted |= uint64_t{1} << at;
        result.typedUnchecked = nativeOptions().typedUnchecked || options.secondUnchecked ||
                                result.fixedReads.has_value();
        lines +=
            "if(active)" + typedStore(n, f, at, offset, [](Operand src) { return operand(src); });
    }
    void loadFormatted(Name n, const BufferAccess& f, unsigned at, const string& offset) {
        result.formatted |= uint64_t{1} << at;
        lines += "if(active){";
        typedLoad(n, f, at, offset, "components", lines,
                  [&](unsigned k, const string& word) { store(f.data, word, k); });
        lines += "}\n";
    }
    // A selected descriptor may feed a buffer or an image. Branch at the
    // access so the inactive target never receives a write or an atomic.
    void withDescriptor(const Operation& op, Operand resource, const auto& access) {
        auto id = lookup(op.reads, reg(resource));
        auto pair = descriptorChoices.find(id);
        if (pair == descriptorChoices.end()) {
            return access(origin(op, resource));
        }
        validateSelection(op, resource);
        auto& choice = pair->second;
        for (size_t i = 0; i < choice.alternatives.size(); ++i) {
            if (i) {
                lines += "}else ";
                issuedSamplers.erase(16u + op.machine.offset);
            }
            if (i + 1 < choice.alternatives.size()) {
                lines += format("if(choice{}=={}u)", choice.selector, i);
            }
            lines += "{\n";
            access(choice.alternatives[i]);
        }
        lines += "}\n";
    }
    void emit(const Operation& op, const BufferAccess& access) {
        if (op.machine.name().ends_with("_inv")) {
            return;
        }
        auto f = bufferView(op, access);
        if (f.lds || f.tfe) {
            throw Error("buffer addressing mode");
        }
        if (builtBuffer(op, f)) {
            return;
        }
        withDescriptor(op, f.resource,
                       [&](const BufferBinding& d) { boundBuffer(op.machine.name(), f, d); });
    }
    void boundBuffer(Name n, const BufferAccess& f, const BufferBinding& d) {
        if (!indexed(d)) {
            bool fixed = n.starts_with("buffer_load_dword") && !f.offen && !f.idxen &&
                         hostRead(d, f.soffset, f.offset, f.data.words);
            return accessBuffer(n, f, binding(result.buffers, d), d.direct, fixed);
        }
        // Reuse the exact same typed/raw access paths for indirect views.
        auto entry = bufferEntry(d);
        lines += format(
            "{{device uchar* b0={0}.bytes;uint4 ranges[2]={{{0}.range,{0}.descriptor}};\n", entry);
        auto writable = result.writableBuffers, formatted = result.formatted;
        accessBuffer(n, f, 0);
        result.heapBufferWrites |=
            n.starts_with("buffer_store_") || n.starts_with("buffer_atomic_");
        result.writableBuffers = writable;
        result.formatted = formatted;
        lines += "}\n";
    }
    void accessBuffer(Name n, const BufferAccess& f, unsigned at, bool direct = false,
                      bool fixed = false) {
        if (at >= 64) {
            throw Error("compute buffer access mask limit");
        }
        auto offset = bufferOffset(
            f, at, [&](Operand src) { return operand(src); }, direct && !n.contains("_format_"));
        if (n.starts_with("buffer_store_") || n.starts_with("buffer_atomic_")) {
            return writeBuffer(n, f, at, offset);
        }
        if (n.starts_with("buffer_load_format_")) {
            return loadFormatted(n, f, at, offset);
        }
        rawBufferRead(n, f, at, offset, fixed);
    }
    void rawBufferRead(Name n, const BufferAccess& f, unsigned at, const string& offset,
                       bool fixed) {
        if (auto word = narrowLoad(n, at, offset)) {
            return store(f.data, *word);
        }
        if (n.starts_with("buffer_load_dword")) {
            bool many = f.data.words > 1;
            if (many) {
                lines += format("{{ulong byteOffset={};\n", offset);
            }
            for (unsigned k = 0; k < f.data.words; ++k) {
                store(f.data,
                      format("{3}(b{0},ranges[2*{0}],{1}+{2}u)", at, many ? "byteOffset" : offset,
                             4 * k, fixed ? "fixed32" : "read32"),
                      k);
            }
            if (many) {
                lines += "}\n";
            }
            return;
        }
        if (n.starts_with("tbuffer_load_format_")) {
            // The address and destination may alias. Read it once before
            // writing either half of a multi-register load.
            lines += format("{{ulong elementAddress={};\n", offset);
            TypedFormat::decode(f.format).load(
                n, at, "elementAddress",
                [&](unsigned k, const string& word) { store(f.data, word, k); });
            lines += "}\n";
            return;
        }
        throw Error(string(n));
    }
    static string component(const ImageAccess& f, unsigned k, bool sample) {
        auto n = f.a16 ? k / 2 : k;
        auto word = f.addr[0].words > 1 ? operand(f.addr[0], n) : operand(f.addr[n]);
        if (sample) {
            return f.a16 ? format("float(as_type<half2>({})[{}])", word, k % 2) : real(word);
        }
        return f.a16 ? format("(({}>>{}u)&65535u)", word, 16 * (k % 2)) : word;
    }
    static string computeAddress(const Operation& op, const ImageBinding& image,
                                 const ImageAccess& f, unsigned tex) {
        auto name = op.machine.name();
        if (gathers(name) || comparisonSample(name)) {
            return {};
        }
        if (image.sampled) {
            SampleAddress address{f, firstCoord(name, f)};
            return address.spatial(image.dimension, format("tex{}", tex), false,
                                   [](Operand a) { return operand(a); });
        }
        if (f.dim == 3) {
            throw Error("non-sampled cube");
        }
        auto word = [&](unsigned i) { return component(f, i, false); };
        if (singleAxis(f.dim)) {
            return singleAxisCoords(f.dim, false, word);
        }
        if (f.dim == 2) {
            return format("uint3({},{},{})", word(0), word(1), word(2));
        }
        auto xy = format("uint2({},{})", word(0), word(1));
        return f.dim == 5 ? xy + "," + word(2) : xy;
    }
    void scaleQuadGradient(unsigned id, unsigned samp, string bias) {
        // A synthesized gradient bypasses implicit LOD calculation. Apply the
        // immediate sampler bias once, in addition to the instruction bias.
        if (auto delta = samplerBias(result, samp); delta != 0.f) {
            bias = !bias.empty() ? format("({})+({:.8f}f)", bias, delta) : format("{:.8f}f", delta);
        }
        if (!bias.empty()) {
            lines +=
                format("float scale{0}=exp2({1});dx{0}*=scale{0};dy{0}*=scale{0};\n", id, bias);
        }
    }
    string quadSample(const Operation& op, const ImageAccess& f, unsigned tex,
                      const string& coords) {
        auto [width, height, depth] = stage.threads;
        bool tiled = (width == 8 && (height == 4 || height == 8) && depth == 1) ||
                     (width == 4 && height == 4 && depth == 2) ||
                     (width == 4 && height == 8 && depth == 1);
        // The reference only synthesizes gradients for tiled 2D groups.
        auto offset = sampleOffset(op, f);
        bool biased = sampleBase(op.machine.name()) == "image_sample_b";
        auto bias = biased ? SampleAddress{f, firstCoord(op.machine.name(), f)}.bias(
                                 [](Operand a) { return operand(a); })
                           : string{};
        if (stage.stage == Program::cs && height == 1 && depth == 1) {
            return format("tex{}.sample(smp{},{})", tex,
                          imageSampler(op, f, result, literals, lines),
                          coords + (biased ? format(",level(max({},0.f))", bias) : "") + offset);
        }
        if (stage.stage != Program::cs || f.dim != 1 || !tiled) {
            throw Error(format("image_sample dim={} group={}x{}x{}", f.dim, width, height, depth));
        }
        // lower.rs: each 2x2 tile fits in one 32-lane host SIMD group. Shuffle
        // before the active-lane guard so every lane supplies its coordinates.
        auto id = op.machine.offset;
        auto samp = imageSampler(op, f, result, literals, lines);
        lines += format("float2 uv{}={};\n", id, coords);
        lines += format("ushort tile{0}=ushort(tid&{1}u);\n"
                        "float2 origin{0}=simd_shuffle(uv{0},tile{0});\n"
                        "float2 dx{0}=simd_shuffle(uv{0},ushort(tile{0}|1u))-origin{0};\n"
                        "float2 dy{0}=simd_shuffle(uv{0},ushort(tile{0}|{2}u))-origin{0};\n",
                        id, 31u & ~(width | 1u), width);
        scaleQuadGradient(id, samp, bias);
        return format("tex{0}.sample(smp{1},uv{2},gradient2d(dx{2},dy{2}){3})", tex, samp, id,
                      offset);
    }
    ImageInfo computeInfo(const ImageBinding& image, unsigned tex) {
        return viewInfo(result, tex, indexed(image.origin) ? heapSlot(image.origin) : string{});
    }
    string imageValue(const Operation& op, const ImageAccess& f, unsigned tex,
                      const ImageBinding& image, const string& coords) {
        auto dimension = image.dimension;
        auto n = sampleBase(op.machine.name());
        if (n == "image_sample" || n == "image_sample_b") {
            return quadSample(op, f, tex, coords);
        }
        if (comparisonSample(n) && n != "image_sample_c") {
            return compareDepth(op, f, format("tex{}", tex),
                                format("smp{}", imageSampler(op, f, result, literals, lines)),
                                dimension, [](Operand src) { return operand(src); });
        }
        if (n == "image_load_mip") {
            auto mip = component(f, coordinateCount(f.dim), false);
            return format("tex{}.read({},{})", tex, coords, mip);
        }
        if (n == "image_load") {
            return format("tex{}.read({})", tex, coords);
        }
        if (gathers(n)) {
            return gatherTexels(f, format("tex{}", tex),
                                format("smp{}", imageSampler(op, f, result, literals, lines)),
                                dimension, op.machine.name().ends_with("_o"),
                                [](Operand src) { return operand(src); });
        }
        auto samp = imageSampler(op, f, result, literals, lines);
        SampleAddress address{f, firstCoord(op.machine.name(), f)};
        auto read = [](Operand a) { return operand(a); };
        string modifier;
        if (n == "image_sample_d" || n == "image_sample_d_cl") {
            modifier = address.gradient(op.machine.name(), dimension, format("tex{}", tex), read);
        } else if (explicitLevel(n)) {
            auto lod =
                n == "image_sample_lz" ? "0.0f" : address.coord(coordinateCount(f.dim), read);
            modifier = format(",level({})", computeInfo(image, tex).level(lod));
        } else {
            throw Error(string(n));
        }
        return format("tex{}.sample(smp{},{}{}{})", tex, samp, coords, modifier,
                      sampleOffset(op, f));
    }
    std::unordered_set<unsigned> readWrites;
    unsigned imageSlot(ImageBinding image) {
        if (image.sampled) {
            return bindImage(result.images, image);
        }
        if (image.atomic) {
            return binding(result.images, image);
        }
        for (unsigned n = 0; n < result.images.size(); n++) {
            auto& prev = result.images[n];
            if (prev.sampled || prev.atomic || prev.origin != image.origin ||
                prev.dimension != image.dimension) {
                continue;
            }
            if (prev.writable != image.writable) {
                prev.writable = true;
                readWrites.insert(n);
            }
            return n;
        }
        return binding(result.images, image);
    }
    bool gatherLevels = false;
    void gatherLevel(const Operation& op, const ImageAccess& f, unsigned n) {
        // lower.rs gather_at_level: whole mip, normalized 2D coordinates,
        // explicit signed texel offsets and transparent-black border.
        if (f.dim != 1 || f.a16 || f.d16 || f.unorm || std::popcount(f.dmask) > 1) {
            throw Error("explicit gather level mode");
        }
        auto slot = staticSampler(result, literals, op, f.sampler);
        auto [a, b, c, d] = result.samplers[slot];
        if ((a & 63u) != 54 ||
            (a & ((7u << 9) | (1u << 15) | (1u << 19) | (1u << 27) | (3u << 29))) || (d >> 30) ||
            (c & 0xfffff) || (b & 0xff0ff)) {
            throw Error("explicit gather sampler");
        }
        unsigned start = op.machine.name().ends_with("_o");
        auto lod = (c >> 26 & 3) ? format("clamp({},{}.0f,{}.0f)", component(f, start + 2, true),
                                          b >> 8 & 15, b >> 20 & 15)
                                 : "0.f";
        auto offset = start ? component(f, 0, false) : "0u";
        auto channel = f.dmask ? std::countr_zero(f.dmask) : 0;
        gatherLevels = true;
        lines +=
            format("if(active){{float4 pixel=gatherLevel(tex{},float2({},{}),{},{},{}u);\n", n,
                   component(f, start, true), component(f, start + 1, true), lod, offset, channel);
        imageResults(f, true, "pixel", [&](unsigned k, const string& x) { store(f.data, x, k); });
        lines += "}\n";
    }
    static constexpr auto levelReads = R"(
int gatherFirst(float u,uint size){
    uint x=as_type<uint>(clamp(isnan(u)?0.f:u,-2.f,2.f));
    uint e=(x>>23u)&255u,m=(x&0x7fffffu)|(e!=0u?0x800000u:0u);
    long p=long(m)*long(size);
    uint shift=min(63u,141u-max(1u,e));
    return int(((((x>>31u)!=0u?-p:p)>>shift)-255l)>>9u);
}
float4 gatherLevel(texture2d<float> tex,float2 uv,float lod,uint offset,uint channel){
    uint mip=min(uint(lod),tex.get_num_mip_levels()-1u);
    uint2 size=uint2(tex.get_width(mip),tex.get_height(mip));
    int2 first=int2(gatherFirst(uv.x,size.x),gatherFirst(uv.y,size.y));
    first+=int2(int(offset<<26u)>>26,int(offset<<18u)>>26);
    float4 values=0.f;
    for(uint i=0u;i<4u;++i){
        uint2 pos=uint2(first+int2(int(i==1u||i==2u),int(i<2u)));
        if(all(pos<size))values[i]=tex.read(pos,mip)[channel];
    }
    return values;
}
)";
    void dimensions(const ImageAccess& f, unsigned n, const ImageBinding& image) {
        lines += format("if(active){{uint mip={};", component(f, 0, false));
        auto shape = viewShape(computeInfo(image, n), n, image.dimension, "mip");
        unsigned dst = 0;
        for (unsigned k = 0; k < 4; ++k) {
            if ((f.dmask >> k) & 1u) {
                store(f.data, shape[k], dst++);
            }
        }
        lines += "}\n";
    }
    void comparePixel(const ImageAccess& f, unsigned n, const string& coords) {
        if (f.data.words != 2) {
            throw Error("image atomic compare data size");
        }
        // Two data dwords encode one 32-bit exchange: replacement first,
        // then expected. A weak failure can be spurious; retry only while
        // the observed word still equals the expected word.
        lines += format("if(active){{uint compare={};uint4 expected(compare,0u,0u,0u);"
                        "while(!tex{}.atomic_compare_exchange_weak({},&expected,uint4({},0u,0u,0u))"
                        "&&expected.x==compare){{}}",
                        operand(f.data, 1), n, coords, operand(f.data));
        if (f.cache.glc) {
            store(f.data, "expected.x");
        }
        lines += "}\n";
    }
    void atomicPixel(Name op, const ImageAccess& f, unsigned n, const string& coords, bool wide) {
        if (f.d16 || !f.dmask || std::popcount(f.dmask) > 2) {
            throw Error("image atomic data size");
        }
        auto low = operand(f.data);
        if (op == "image_atomic_cmpswap") {
            return comparePixel(f, n, coords);
        }
        if (wide) {
            if (f.cache.glc || op != "image_atomic_umax") {
                throw Error("wide image atomic result");
            }
            lines += "if(active)" +
                     wideImageMaximum(result, n, coords, low, operand(f.data, 1), "(tid&31u)",
                                      metalDimension(f.dim)) +
                     "\n";
            return;
        }
        auto call = format("tex{}.atomic_fetch_{}({},uint4({},0u,0u,0u))", n,
                           imageAtomicFunction(op), coords, low);
        lines += "if(active){";
        if (f.cache.glc) {
            store(f.data, call + ".x");
        } else {
            lines += call + ";";
        }
        lines += "}\n";
    }
    void imageOperation(const Operation& op, const ImageAccess& f, const ImageBinding& image,
                        unsigned n) {
        if (op.machine.name() == "image_gather4_l" || op.machine.name() == "image_gather4_l_o") {
            return gatherLevel(op, f, n);
        }
        if (op.machine.name() == "image_get_resinfo") {
            return dimensions(f, n, image);
        }
        auto coords = computeAddress(op, image, f, n);
        if (volumeAccess(f) && !image.sampled) {
            return volumeOperation(op, f, image, n, coords);
        }
        imageAccess(op, f, image, n, coords);
    }
    void volumeOperation(const Operation& op, const ImageAccess& f, const ImageBinding& image,
                         unsigned n, const string& coords) {
        auto info = computeInfo(image, n);
        lines += format(
            "{{uint3 pos={};uint2 "
            "bounds=volumeBounds({},tex{}.get_depth());if(pos.z<bounds.y){{pos.z+=bounds.x;\n",
            coords, info.volumeWord(), n);
        imageAccess(op, f, image, n, "pos");
        if (!image.writable || (image.atomic && f.cache.glc)) {
            lines += "}else{\n";
            unsigned outputs = image.atomic ? (image.wideAtomic ? 2u : 1u) : f.data.words;
            for (unsigned k = 0; k < outputs; k++) {
                store(f.data, "0u", k);
            }
        }
        lines += "}}\n";
    }
    void imageAccess(const Operation& op, const ImageAccess& f, const ImageBinding& image,
                     unsigned n, const string& coords) {
        if (image.atomic) {
            return atomicPixel(op.machine.name(), f, n, coords, image.wideAtomic);
        }
        if (image.writable) {
            return writePixels(f, n, coords);
        }
        auto pixel = imageValue(op, f, n, image, coords);
        lines += format("if(active){{float4 pixel={};\n", pixel);
        imageResults(f, gathers(op.machine.name()), "pixel",
                     [&](unsigned k, const string& x) { store(f.data, x, k); });
        lines += "}\n";
    }
    // emit/lower/bvh.rs: one node per instruction. The guest shader owns
    // traversal, including instances, the stack, and the triangle extent test.
    static constexpr auto bvhNodes = R"(
void bvhRead(device const GuestSpan* spans,ulong at,thread uint* words,uint count){
    device packed_uchar4* head=guestAddress(spans,at);
    if(head!=nullptr&&guestAddress(spans,at+4u*(count-1u))==head+(count-1u)){
        for(uint i=0;i<count;++i)words[i]=as_type<uint>(head[i]);
    }else{
        for(uint i=0;i<count;++i)words[i]=guestRead(spans,at+4u*i);
    }
}
void bvhOrder(thread uint4& child,thread float4& key,uint a,uint b){
    if(child[a]==~0u||(child[b]!=~0u&&key[b]<key[a])){
        uint id=child[a];child[a]=child[b];child[b]=id;
        float distance=key[a];key[a]=key[b];key[b]=distance;
    }
}
uint4 bvhBoxes(thread const uint* w,uint kind,float extent,float3 origin,float3 inv){
    uint4 child(~0u);
    float4 key(0.0f);
    for(uint i=0;i<4u;++i){
        float bounds[6];
        for(uint j=0;j<6u;++j){
            if(kind==4u)bounds[j]=float(as_type<half2>(w[4u+3u*i+j/2u])[j&1u]);
            else bounds[j]=as_type<float>(w[4u+6u*i+j]);
        }
        float enter=0.0f,exitAt=INFINITY;
        bool invalid=false;
        for(uint axis=0;axis<3u;++axis){
            float lo=bounds[axis]-origin[axis],hi=bounds[axis+3u]-origin[axis];
            float a=lo*inv[axis],b=hi*inv[axis];
            // A ray in the plane (0 * infinity) is unbounded on that side.
            invalid|=(isnan(a)&&lo!=0.0f)||(isnan(b)&&hi!=0.0f);
            float first=inv[axis]>=0.0f?a:b,last=inv[axis]>=0.0f?b:a;
            if(first>enter)enter=first;
            if(last<exitAt)exitAt=last;
        }
        if(extent<exitAt)exitAt=extent;
        if(!invalid&&enter<=exitAt)child[i]=w[i];
        key[i]=enter;
    }
    bvhOrder(child,key,0,2);bvhOrder(child,key,1,3);
    bvhOrder(child,key,0,1);bvhOrder(child,key,2,3);bvhOrder(child,key,1,2);
    return child;
}
float3 bvhProject(thread const uint* w,uint corner,float3 origin,uint3 axes,float3 shear){
    uint i=3u*corner;
    float3 p=as_type<float3>(uint3(w[i],w[i+1u],w[i+2u]))-origin;
    float z=p[axes.z];
    return float3(p[axes.x]-shear.x*z,p[axes.y]-shear.y*z,shear.z*z);
}
uint4 bvhTriangle(thread const uint* w,uint kind,float3 origin,float3 direction){
    float3 d=abs(direction);
    uint z=d.x>=d.y&&d.x>=d.z?0u:(!(d.x>=d.y)&&d.y>=d.z?1u:2u);
    uint x=(z+1u)%3u,y=(z+2u)%3u;
    uint3 axes=direction[z]<0.0f?uint3(y,x,z):uint3(x,y,z);
    float3 shear=float3(direction[axes.x],direction[axes.y],1.0f)*(1.0f/direction[z]);
    uint3 vertices=kind==0u?uint3(0,1,2):kind==1u?uint3(1,3,2):
                   kind==2u?uint3(2,3,4):uint3(2,4,0);
    float3 a=bvhProject(w,vertices.x,origin,axes,shear);
    float3 b=bvhProject(w,vertices.y,origin,axes,shear);
    float3 c=bvhProject(w,vertices.z,origin,axes,shear);
    float u=c.x*b.y-c.y*b.x,v=a.x*c.y-a.y*c.x,t=b.x*a.y-b.y*a.x;
    float det=u+(v+t),num=(u*a.z+v*b.z)+t*c.z;
    bool inside=(u>=0&&v>=0&&t>=0)||(u<=0&&v<=0&&t<=0);
    bool ahead=(det>0&&num>=0)||(det<0&&num<=0);
    if(!inside||!ahead)return uint4(0x7f800000u,0x3f800000u,0u,0u);
    uint id=w[15]>>(kind*8u);
    float4 weights(u,v,t,0.0f);
    return as_type<uint4>(float4(num,det,weights[id&3u],weights[(id>>2u)&3u]));
}
uint4 bvhIntersect(device const GuestSpan* spans,uint2 desc,uint2 node,float extent,
                   float3 origin,float3 direction,float3 inv){
    uint kind=node.x&7u;
    if(kind>=6u)return uint4(~0u);
    ulong base=(ulong(desc.x)|(ulong(desc.y&255u)<<32u))<<8u;
    ulong at=base+((ulong(node.x&~7u)|(ulong(node.y)<<32u))<<3u);
    uint w[28];
    bvhRead(spans,at,w,16u);
    if(kind<4u)return bvhTriangle(w,kind,origin,direction);
    if(kind==5u)bvhRead(spans,at+64ul,w+16,12u);
    return bvhBoxes(w,kind,extent,origin,inv);
}
)";
    // Each opcode returns a single node test. The title still decides which
    // triangles to accept and how far to traverse. Count before aliased VGPRs
    // are overwritten, and only in lanes that actually executed the opcode.
    void countNode(const ImageAccess& f, unsigned extent) {
        if (!options.rayCounters) {
            return;
        }
        using Layout = BvhCounterLayout;
        auto base = *options.rayCounters;
        if (base > Layout::capacity - Layout::stride || base % Layout::stride) {
            throw Error("invalid BVH counter offset");
        }
        auto site = std::min(bvhSites++, Layout::sites - 1);
        lines += format("countBvhNode(bvhCounts+{}u,{}&7u,{},hit);\n", base + site * Layout::words,
                        component(f, 0, false), component(f, extent, true));
    }
    static string bvhProbe() {
        using Layout = BvhCounterLayout;
        return format(R"(
void countBvhNode(device atomic_uint* row,uint kind,float extent,uint4 hit){{
    atomic_fetch_add_explicit(row,1u,memory_order_relaxed);
    if(kind<4u){{
        atomic_fetch_add_explicit(row+1,1u,memory_order_relaxed);
        float t=as_type<float>(hit.x)/as_type<float>(hit.y);
        if(t>=0.0f&&t<=extent&&isfinite(t)){{
            uint key=as_type<uint>(abs(t))>>21u;
            uint bucket=min(max(key,{0}u)-{0}u,{1}u);
            atomic_fetch_add_explicit(row+{2}u+bucket,1u,memory_order_relaxed);
        }}
    }}else if(kind<6u){{
        atomic_fetch_add_explicit(row+2,1u,memory_order_relaxed);
        if(any(hit!=~0u))atomic_fetch_add_explicit(row+3,1u,memory_order_relaxed);
    }}
}}
)",
                      Layout::firstBucket, Layout::words - Layout::histogram - 1,
                      Layout::histogram);
    }
    void emptyNode(const ImageAccess& f, bool wide) {
        result.rayPath = nativeOptions().shadow ? MetalProgram::RayPath::synthetic
                                                : MetalProgram::RayPath::emptyNode;
        // With the structure builder off, never address an unbuilt node. The
        // destination can overlap both the node type and the extent inputs.
        lines += format("if(active){{uint kind={}&7u;uint4 "
                        "hit=kind<4u?uint4(0x7f800000u,0x3f800000u,0u,0u):uint4(~0u);",
                        component(f, 0, false));
        if (nativeOptions().shadow) {
            lines += format("float extent={};float t=extent*0.996f;t=t<1e38f?t:1e38f;",
                            component(f, wide ? 2 : 1, true));
            lines += "if(t>0.0f&&t<extent){if(kind<4u)hit=as_type<uint4>(float4(t,1.0f,0.25f,0.25f)"
                     ");else if(kind<6u)hit.x=8u;}";
        }
        writeNode(f);
    }
    void writeNode(const ImageAccess& f) {
        for (unsigned k = 0; k < 4; ++k) {
            lines += format("{}=hit[{}];\n", operand(f.data, k), k);
        }
        lines += "}\n";
    }
    void intersectRay(const ImageAccess& f, bool wide) {
        if (f.a16 || f.data.words != 4 || f.resource.kind != Operand::scalar) {
            throw Error("unsupported BVH intersection operands");
        }
        if (!nativeOptions().builder) {
            return emptyNode(f, wide);
        }
        result.rayPath = MetalProgram::RayPath::software;
        result.globalMemory = true;
        unsigned start = wide ? 2 : 1;
        auto vector = [&](unsigned i) {
            return format("float3({},{},{})", component(f, i, true), component(f, i + 1, true),
                          component(f, i + 2, true));
        };
        // The title builds a BVH descriptor in SGPRs, not an image view. The
        // instruction returns four words which can alias the node and ray.
        lines += format("if(active){{uint4 hit=bvhIntersect(memoryMap,uint2({},{}),uint2({},{}),"
                        "{},{},{},{});\n",
                        operand(f.resource), operand(f.resource, 1), component(f, 0, false),
                        wide ? component(f, 1, false) : "0u", component(f, start, true),
                        vector(start + 1), vector(start + 4), vector(start + 7));
        countNode(f, start);
        writeNode(f);
    }
    void emit(const Operation& op, ImageAccess f) {
        imageMask(op.machine.name(), f);
        if (!f.tfe && !f.lwe && op.machine.name().starts_with("image_bvh")) {
            return intersectRay(f, op.machine.name() == "image_bvh64_intersect_ray");
        }
        if (f.tfe || f.lwe || f.dim > 5) {
            throw Error("image dimensions or format");
        }
        auto n = op.machine.name();
        auto dim = dimension(values, op, f);
        bool atomic = n.starts_with("image_atomic_");
        withDescriptor(op, f.resource, [&](const BufferBinding& d) {
            boundImage(op, f,
                       {d, dim, atomic || n == "image_store",
                        n.starts_with("image_gather4") || n.starts_with("image_sample"),
                        comparisonSample(n), atomic, atomic && wideImage(op.machine.name(), f)});
        });
    }
    void boundImage(const Operation& op, const ImageAccess& f, const ImageBinding& image) {
        if (!indexed(image.origin)) {
            return imageOperation(op, f, image, imageSlot(image));
        }
        binding(result.heapTextures, image);
        lines += format("{{auto tex0={};\n",
                        heapTexture(image, heapSlot(image.origin), result.atomicLocks));
        imageOperation(op, f, image, 0);
        lines += "}\n";
    }
    void writePixels(const ImageAccess& f, unsigned n, const string& coords) {
        auto pixel = storeTexel(f, [&](unsigned k) { return operand(f.data, k); });
        lines += format("if(active)tex{}.write({},{});\n", n, pixel, coords);
    }
    template <typename T> void emit(const Operation& op, const T&) {
        throw Error(string(op.machine.name()));
    }
    string conditionFor(Name n) const {
        if (n == "s_cbranch_scc0") {
            return "!scc";
        }
        if (n == "s_cbranch_scc1") {
            return "scc";
        }
        if (n == "s_cbranch_execz" || n == "s_cbranch_execnz") {
            auto exec = any({Operand::scalar, uint8_t(stage.waveSize / 32), 126});
            return n == "s_cbranch_execz" ? "!(" + exec + ")" : exec;
        }
        auto x = any({Operand::scalar, uint8_t(stage.waveSize / 32), 106});
        if (n == "s_cbranch_vccz") {
            return "!(" + x + ")";
        }
        if (n == "s_cbranch_vccnz") {
            return x;
        }
        throw Error(string(n));
    }
    const RasterWidths* link = nullptr;
    unsigned outputWidth(unsigned row) const {
        return link ? link->at(row) : 4;
    }
    bool exportedPosition = false, exportedPrimitive = false;
    unsigned halfRows = 0;
    void meshHalf(const Export& f, const ParameterOutput& out) {
        halfExports(f, out, [&](unsigned row, unsigned col, Operand input, unsigned side) {
            if (col >= outputWidth(row)) {
                return;
            }
            result.parameters |= 1u << row;
            halfRows |= 1u << row;
            lines += format("if(active)corner.p{}[{}]=as_type<half2>({})[{}];\n", row, col,
                            operand(input), side);
        });
    }
    void meshParameter(const Export& f) {
        auto it = std::ranges::find(stage.outputs, f.target - 32, &ParameterOutput::target);
        if (it == stage.outputs.end() || it->row >= 32) {
            throw Error("missing mesh parameter mapping");
        }
        // Clip semantics alias the SV_ClipDistance produced by POS1/2.
        // Keep only one copy in the Metal vertex, not an extra generic row.
        if (it->usage == 7 && (stage.mesh.clip & 255u)) {
            return clipDistances(f, 0);
        }
        if (it->flags & 1) {
            return meshHalf(f, *it);
        }
        if (auto width = outputWidth(it->row)) {
            result.parameters |= 1u << it->row;
            outputComponents(f, format("p{}", it->row), width);
        }
    }
    void clipDistances(const Export& f, unsigned start) {
        auto mask = stage.mesh.clip & 255u;
        for (unsigned i = 0; i < 4; i++) {
            auto k = start + i;
            if ((mask & (1u << k)) && f.src[i]) {
                lines += format("if(active)corner.clip[{}]={};\n",
                                std::popcount(mask & ((1u << k) - 1)), real(operand(f.src[i])));
            }
        }
    }
    void emit(const Operation&, const Export& f) {
        if (stage.stage != Program::ms || f.compressed) {
            throw Error("unexpected threadgroup export");
        }
        if (f.target == 20) {
            if (!f.src[0] || f.src[1]) {
                throw Error("mesh primitive flags");
            }
            exportedPrimitive = true;
            lines += format("if(active){{indices={};emitTriangle=true;}}\n", operand(f.src[0]));
            return;
        }
        if (f.target >= 32) {
            return meshParameter(f);
        }
        if (f.target == 13 || f.target == 14) {
            return clipDistances(f, (f.target - 13) * 4);
        }
        if (f.target != 12) {
            throw Error("mesh export target");
        }
        exportedPosition = true;
        lines += "if(active)emitVertex=true;\n";
        outputComponents(f, "position");
    }
    void outputComponents(const Export& f, const string& name, unsigned width = 4) {
        for (unsigned k = 0; k < width; k++) {
            if (f.src[k]) {
                lines += format("if(active)corner.{}[{}]={};\n", name, k, real(operand(f.src[k])));
            }
        }
    }
    string meshSignature() const {
        if (!exportedPosition || !exportedPrimitive) {
            throw Error("incomplete mesh export");
        }
        string decl = "struct Raster{float4 position [[position]];\n";
        if (auto n = std::popcount(stage.mesh.clip & 255u)) {
            decl += format("float clip [[clip_distance]] [{}];\n", n);
        }
        for (unsigned k = 0; k < 32; k++) {
            if (result.parameters & (1u << k)) {
                decl += format("{1}{2} p{0} [[user(locn{0})]];\n", k,
                               halfRows & (1u << k) ? "half" : "float", outputWidth(k));
            }
        }
        decl +=
            format("}};using Geometry=metal::mesh<Raster,void,{},{},metal::topology::triangle>;\n",
                   stage.mesh.vertices, stage.mesh.primitives);
        return decl + "[[mesh]] void guest_mesh(Geometry geometry,uint3 group "
                      "[[threadgroup_position_in_grid]],uint tid "
                      "[[thread_index_in_threadgroup]],uint3 groupSize [[threads_per_threadgroup]]";
    }
    string meshSetup() {
        auto& m = stage.mesh;
        if (m.topology != 2 || (m.clip & 0xff00u) || m.threads > 256 || !m.threads || !m.vertices ||
            !m.primitives || m.primitives > m.threads || m.vertices > m.threads) {
            throw Error("mesh group layout");
        }
        lanes = m.threads;
        for (auto b : values.inputs) {
            // The merged mesh ABI initializes eight system and up to 32 user
            // SGPRs. The register array is zero-initialized; only v5 gets a
            // group input, all other incoming vector words are undefined.
            if (b.reg == 3 || b.reg >= firstVector || undefinedScalar(b.reg, 40, values.wave64) ||
                std::ranges::any_of(result.constants, [&](auto& c) {
                    return b.reg >= c.user && b.reg < c.user + c.words;
                })) {
                continue;
            }
            if (b.reg != 126 && b.reg != 127 && !pointers.contains(b.value)) {
                throw Error(format("unbound mesh input {}", b.reg));
            }
        }
        return format(
                   "uint vertexLimit={}u,triangleLimit={}u;s[3]=(tid/{}u)<<24u;v[5]=group.x*{}u;",
                   m.vertices, m.primitives, stage.waveSize, m.stride ? m.stride : m.threads) +
               "Raster corner={};bool emitVertex=false,emitTriangle=false;uint "
               "indices=0u;threadgroup atomic_uint "
               "primitiveCount;if(tid==0)atomic_store_explicit(&primitiveCount,0u,memory_order_"
               "relaxed);threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }
    string meshEnd() const {
        return "if(emitVertex&&tid<vertexLimit)geometry.set_vertex(tid,corner);if(tid<"
               "triangleLimit)"
               R"({
          if(emitTriangle)atomic_fetch_max_explicit(&primitiveCount,tid+1u,memory_order_relaxed);
          if(!emitTriangle||(indices&0x80000000u))indices=0u;
          for(uint i=0;i<3;i++)geometry.set_index(tid*3u+i,(indices>>(10u*i))&1023u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!tid)geometry.set_primitive_count(atomic_load_explicit(&primitiveCount,memory_order_relaxed));
        return;
        )";
    }
    static bool coherentLoad(const Operation& op) {
        auto n = op.machine.name();
        if (auto f = std::get_if<BufferAccess>(&op.fields)) {
            return n.starts_with("buffer_load") && (f->cache.glc || f->cache.dlc);
        }
        if (auto f = std::get_if<FlatAccess>(&op.fields)) {
            return n.starts_with("global_load") && (f->cache.glc || f->cache.dlc);
        }
        return false;
    }
    static constexpr Name deviceFence =
        "atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);\n";
    std::optional<LightnessTile> lightness;
    void compareLightness(const Operation& op, LightnessTile& tile) {
        const auto& f = std::get<VectorAlu>(op.fields);
        if (!tile.next) {
            lines += "uint tapDifferences=0u;\n";
        }
        // Keep the original result for the rest of the dispatch. The
        // alternative is only observed by the diagnostic counters.
        lines += "{uint alternative=" + tile.expression() + ";\n";
        emit(op, f);
        lines += "tapDifferences+=uint(alternative!=" + operand(f.dst) + ");}\n";
        if (tile.next == tile.taps.size()) {
            lines += R"(
uint differenceCount=simd_sum(tapDifferences);
if((tid&31u)==0u){
    atomic_fetch_add_explicit(tapChecks,288u,memory_order_relaxed);
    if(differenceCount)atomic_fetch_add_explicit(tapChecks+1,differenceCount,memory_order_relaxed);
    if(!tapFits)atomic_fetch_add_explicit(tapChecks+2,288u,memory_order_relaxed);
}
)";
            result.checksLightness = true;
        }
    }
    bool useLightness(const Operation& op) {
        auto& tile = *lightness;
        if (tile.next >= tile.taps.size() || tile.taps[tile.next] != &op) {
            return false;
        }
        if (!tile.next) {
            // The input is a read-only 2D color texture. Other specialization
            // paths may change the binding layout. Keep the original in that case.
            if (result.images.size() < 2 ||
                result.images[1] != ImageBinding{{false, 224, 1}, 1, false}) {
                return false;
            }
            lines += tile.setup();
        }
        if (options.verifyLightness) {
            compareLightness(op, tile);
        } else {
            store(std::get<VectorAlu>(op.fields).dst, tile.expression());
        }
        return true;
    }
    void emitOperation(const Operation& op) {
        if (lightness && useLightness(op)) {
            return;
        }
        // Builder waves can be divergent. Use a memory fence, not a group
        // rendezvous, around their atomic accesses and before coherent loads.
        bool builder = options.builder && nativeOptions().builder;
        auto n = op.machine.name();
        bool fenced = builder && (n.starts_with("buffer_atomic") || n.starts_with("global_atomic"));
        if (fenced || (builder && coherentLoad(op))) {
            lines += deviceFence;
        }
        std::visit([&](auto& f) { emit(op, f); }, op.fields);
        if (fenced) {
            lines += deviceFence;
        }
    }
    void instructions(size_t index) {
        currentBlock = index;
        const auto& block = values.flow.blocks.at(index);
        auto& ops = values.bodies.at(index).operations;
        if (!block.predecessors.empty()) {
            for (auto& phi : values.bodies[index].merges) {
                joins[phi.result.value] = &phi;
                copyJoinOrigin(phi, pointers, indices, samplerSlots, dynamicSamplers, spillAddress);
                samplerJoin(phi, block.predecessors);
                descriptorJoin(phi, block.predecessors);
            }
        }
        for (auto& op : ops) {
            emitOperation(op);
            if (std::ranges::any_of(op.writes,
                                    [](const auto& w) { return w.reg == 126 || w.reg == 127; })) {
                lines += "active=((s[126u+halfWave]>>(tid&31u))&1u)!=0u;\n";
            }
        }
        // Publish before either successor can consume the result, regardless
        // of EXEC. Emission order is not the order taken through the CFG.
        if (tileReduction(lastLds) && block.exit != Block::end) {
            exchangePoint();
        }
        lastLds = {};
    }
    void body(size_t index) {
        const auto& block = values.flow.blocks.at(index);
        auto& ops = values.bodies.at(index).operations;
        lines += loops.begin(index, lines.size());
        instructions(index);
        auto next = loops ? "" : "break;";
        switch (block.exit) {
        case Block::end:
            if (scheduled) {
                lines += "done=true;break;\n";
            } else {
                lines += stage.stage == Program::ms ? meshEnd() : "return;\n";
            }
            break;
        case Block::jump:
            lines += format("previous={}u;pc={}u;{}\n", index, block.targets[0], next);
            break;
        case Block::branch:
            lines += format("previous={}u;pc=({})?{}u:{}u;{}\n", index,
                            conditionFor(ops.back().machine.name()), block.targets[0],
                            block.targets[1], next);
            break;
        case Block::indirect:
            throw Error("indirect compute branch");
        }
        lines += "}\n";
    }
    // Large unrolled kernels can overflow the Metal compiler with thousands of
    // near-identical cases. Keep the guest PC (including the incoming edge for
    // descriptor joins), but share identical lowered operations and predicates.
    // Each table word packs a case number and the original taken destination.
    void compactExit(size_t index) {
        const auto& block = values.flow.blocks.at(index);
        switch (block.exit) {
        case Block::end:
            lines += "return;\n";
            break;
        case Block::jump:
            lines += "previous=pc;pc=(entry>>16u);break;\n";
            break;
        case Block::branch: {
            // Irreducible loops can have a cloned, non-adjacent fallthrough.
            auto other = block.targets[1] == index + 1 ? "pc+1u" : format("{}u", block.targets[1]);
            auto& op = values.bodies[index].operations.back();
            lines += format("previous=pc;pc=({})?(entry>>16u):{};break;\n",
                            conditionFor(op.machine.name()), other);
            break;
        }
        case Block::indirect:
            throw Error("indirect compute branch");
        }
    }
    string compactBlocks(bool shareRegisters) {
        std::vector<string> bodies(values.bodies.size());
        string cases = std::move(lines) + "uint entry=blockMap[pc];";
        for (auto index : values.flow.order) {
            lines.clear();
            instructions(index);
            compactExit(index);
            bodies[index] = std::move(lines);
        }
        string registers;
        if (shareRegisters) {
            registers = BlockRegisters{}.fold(bodies);
            if (!registers.empty()) {
                cases += "uint opBase=regOffset[pc];";
            }
        }
        cases += "switch(entry&65535u){\n";
        std::unordered_map<Name, uint32_t> ids;
        std::vector<uint32_t> table(bodies.size());
        for (auto index : values.flow.order) {
            auto [it, added] = ids.try_emplace(bodies[index], ids.size());
            if (added) {
                cases += format("case {}u:{{\n{}}}\n", it->second, it->first);
            }
            table[index] = it->second | (uint32_t(values.flow.blocks[index].targets[0]) << 16);
        }
        lines = std::move(cases);
        string map = "constant uint blockMap[]={";
        for (auto word : table) {
            map += format("{}u,", word);
        }
        return map + "};\n" + registers;
    }
    // Only whole constant-index vector assignments can share the active
    // predicate. Any other line (including EXEC and wave operations) ends it.
    static bool activeAssignment(Name line) {
        constexpr Name prefix = "if(active)v[";
        if (!line.starts_with(prefix) || !line.ends_with(";\n")) {
            return false;
        }
        line.remove_prefix(prefix.size());
        line.remove_suffix(2);
        auto end = line.find_first_not_of("0123456789");
        if (!end || end == Name::npos || !line.substr(end).starts_with("]=")) {
            return false;
        }
        auto rhs = line.substr(end + 2);
        constexpr Name boundaries[]{"active", "simd_",  "barrier", "wave", "threadgroup",
                                    "atomic", "Atomic", "++",      "--"};
        return !rhs.empty() && rhs.find_first_of(";{}") == Name::npos &&
               std::ranges::none_of(boundaries, [&](Name word) { return rhs.contains(word); });
    }
    static string groupAssignments(Name text) {
        constexpr Name test = "if(active)";
        string grouped;
        grouped.reserve(text.size());
        Name first;
        bool open = false;
        while (!text.empty()) {
            auto end = text.find('\n');
            auto line = text.substr(0, end == Name::npos ? text.size() : end + 1);
            text.remove_prefix(line.size());
            if (activeAssignment(line)) {
                if (first.empty()) {
                    first = line;
                    continue;
                }
                if (!open) {
                    grouped += "if(active){\n";
                    grouped += first.substr(test.size());
                    open = true;
                }
                grouped += line.substr(test.size());
                continue;
            }
            grouped += open ? "}\n" : first;
            first = {};
            open = false;
            grouped += line;
        }
        grouped += open ? "}\n" : first;
        return grouped;
    }
    string emitBlocks() {
        auto n = values.bodies.size();
        // Scheduled waves also dispatch synthetic resume labels. Leave those
        // and small direct switches alone. Bound the constant table to 64 KiB.
        if (!scheduled && stage.stage == Program::cs && n <= 16384) {
            if (n >= 4096) {
                return compactBlocks(false);
            }
            // Long wave64 arithmetic kernels can spend minutes in Metal's
            // optimizer even with few branches: each ballot also synchronizes
            // two SIMD groups. Keep ordinary programs on direct registers.
            if (n >= 512 && stage.waveSize == 64 && stage.code.size() >= (32u << 10)) {
                return compactBlocks(true);
            }
        }
        if (!scheduled && !loops) {
            lines += "switch(pc){\n";
        }
        for (auto index : values.flow.order) {
            body(index);
        }
        if (loops) {
            lines = loops.arrange(values.flow, lines);
            if (n < 512 || nativeOptions().groupActive) {
                lines = groupAssignments(lines);
            }
        }
        return {};
    }
    void appendBufferParameters(string& signature) const {
        if (result.checksLightness) {
            if (result.bufferTable || result.buffers.size() > 24) {
                throw Error("lightness comparison buffer slot");
            }
            signature += ",device atomic_uint* tapChecks [[buffer(24)]]";
        }
        if (result.imageWords) {
            signature += ",device const uint4* imageWords [[buffer(23)]]";
        }
        if (result.heapSamplers) {
            signature += ",device const SamplerHeap* samplerHeap [[buffer(25)]]";
        }
        if (result.globalMemory) {
            signature += ",device const GuestSpan* memoryMap [[buffer(26)]]";
        }
        if (!result.heapTextures.empty()) {
            signature += textureParameter;
        }
        if (result.heapBuffers) {
            signature += ",device const BufferHeap* heap [[buffer(29)]]";
        }
        if (result.needsRoots()) {
            signature += ",constant uint* roots [[buffer(28)]]";
        }
        if (result.bufferTable) {
            signature += ",device const BufferEntry* views [[buffer(24)]]";
            return;
        }
        for (size_t i = 0; i < result.buffers.size(); i++) {
            auto access = (result.writableBuffers >> i) & 1u ? "" : "const ";
            signature += format(",device {1}uchar* b{0} [[buffer({0})]]", i, access);
        }
        if (!result.buffers.empty()) {
            signature += ",constant uint4* ranges [[buffer(30)]]";
        }
    }
    void appendImageParameters(string& signature) const {
        for (size_t i = 0; i < result.images.size(); i++) {
            auto& target = result.images[i];
            auto kind = textureDeclaration(target);
            if (target.atomic) {
                signature += format(",{}<{}> tex{} [[texture({})]]", kind,
                                    heapAccess(target, result.atomicLocks), i, i);
                continue;
            }
            auto access = readWrites.contains(i) ? "read_write"
                          : target.writable      ? "write"
                          : target.sampled       ? "sample"
                                                 : "read";
            signature += format(",{}<float,access::{}> tex{} [[texture({})]]", kind, access, i, i);
        }
    }
    string parameters() const {
        string signature = stage.stage == Program::ms
                               ? meshSignature()
                               : "kernel void guest_compute(uint3 local "
                                 "[[thread_position_in_threadgroup]], uint3 group "
                                 "[[threadgroup_position_in_grid]], uint tid "
                                 "[[thread_index_in_threadgroup]], uint3 "
                                 "groupSize [[threads_per_threadgroup]]";
        if (result.atomicLocks) {
            signature += ",device atomic_uint* atomicLocks [[buffer(21)]]";
        }
        if (bvhSites) {
            signature += ",device atomic_uint* bvhCounts [[buffer(22)]]";
        }
        appendBufferParameters(signature);
        appendImageParameters(signature);
        signature += samplerArguments(result);
        if (result.heapSamplers) {
            signature = samplerTypes + signature;
        }
        return signature + "){\n";
    }
    void indexRoot(const RootParameter& root) {
        for (auto& b : values.inputs) {
            if (root.type == 0 && b.reg >= root.user && b.reg - root.user < int(root.words)) {
                indices[b.value] = {b.reg};
            }
            if ((root.type == 5 || root.type == 6) && b.reg == root.user) {
                tableRoots.insert(b.value);
                pointers[b.value] = {false, 0, 0, false, false, true};
                pointers[b.value].samplerHeap = root.type == 6;
            }
        }
    }
    void bindAddressRoot(const RootParameter& root) {
        if (root.type != 1 && root.type != 3) {
            return;
        }
        for (auto& b : values.inputs) {
            if (b.reg == root.user || (root.type == 1 && b.reg == root.user + 1)) {
                if (root.type == 3) {
                    tableRoots.insert(b.value);
                }
                pointers[b.value] = {false, 4u * (b.reg - root.user), root.slot, root.type == 1};
            }
        }
    }
    void prepareRoots() {
        inferHeaps(values, stage.roots, stage.stage, [&](Binding b, bool sampler) {
            tableRoots.insert(b.value);
            pointers[b.value] = {false, 0, 0, false, false, true};
            pointers[b.value].samplerHeap = sampler;
        });
        for (auto& root : stage.roots) {
            if (root.type == 0 || root.type == 5 || root.type == 6) {
                indexRoot(root);
                continue;
            }
            bindAddressRoot(root);
        }
    }
    void groupLayout() {
        if (stage.waveSize != 64 || lanes <= 64 || sharedBytes()) {
            return;
        }
        // Independent waves must never share a Metal group barrier: control
        // flow can differ between them. Keep waves using shared memory
        // together so a barrier can synchronize the complete guest group.
        if (lanes % 64) {
            // A split dispatch would run extra threads in the final group.
            // Keep it together and let the scheduler mask its partial wave.
            return;
        }
        auto& t = stage.threads;
        result.groupsPerDispatch = lanes / 64;
        lines += format("uint "
                        "linear=(group.x%{0}u)*64u+tid;group.x/"
                        "={0}u;local=uint3(linear%{1}u,(linear/{1}u)%{2}u,linear/{3}u);\n",
                        result.groupsPerDispatch, t[0], t[1], t[0] * t[1]);
    }
    void computeSize() {
        auto& t = stage.threads;
        uint64_t total = uint64_t(t[0]) * t[1];
        if (!total || total > 1024 || !t[2] || t[2] > 1024 / total) {
            throw Error("invalid compute group size");
        }
        lanes = total * t[2];
    }
    void prepare() {
        collectConstants(result, values, stage.roots);
        prepareSpill();
        prepareRoots();
        memoryBases(values, result, stage.roots);
        inspectImageSources();
        lines = "uint s[128]={},v[256]={},hw[22]={},previous=0u;bool scc=false;\n";
        if (stage.stage == Program::ms) {
            lines += meshSetup();
        } else {
            computeSize();
            groupLayout();
        }
        for (auto n : result.memoryInputs) {
            lines += format("s[{0}]=roots[{0}];s[{1}]=roots[{1}];\n", n, n + 1);
        }
        for (auto& param : result.constants) {
            for (unsigned k = 0; k < param.words; k++) {
                lines += format("s[{0}]=roots[{0}];\n", param.user + k);
            }
        }
        auto cfg = stage.configuration;
        unsigned user = (cfg >> 1) & 31u;
        for (unsigned i = 0; i < 3; i++) {
            if ((cfg >> (7 + i)) & 1) {
                lines += format("s[{}]=group[{}];\n", user++, i);
            }
            if (stage.stage == Program::cs && i <= ((cfg >> 11) & 3)) {
                lines += format("v[{}]=local[{}];\n", i, i);
            }
        }
        lines += "uint count=groupSize.x*groupSize.y*groupSize.z;bool active=true;";
        if (stage.waveSize == 64) {
            lines += "uint halfWave=(tid>>5u)&1u; uint "
                     "valid=count-(tid&~63u);s[126]=~0u>>(32u-min(32u,valid));s[127]=valid>32u?~0u>"
                     ">(64u-min(64u,valid)):0u;";
        } else {
            lines +=
                "uint halfWave=0u;uint valid=count-(tid&~31u);s[126]=~0u>>(32u-min(32u,valid));";
        }
        prepareLightness();
        beginWaves();
    }
    void prepareLightness() {
        if (options.tileLightness && result.groupsPerDispatch == 1) {
            LightnessTile tile;
            if (tile.match(stage, values)) {
                lightness = tile;
                lines += "threadgroup uint tapCache[100];threadgroup uint4 tapBounds[2];\n";
            }
        }
    }
    bool independentWaves() const {
        // A 32-lane wave fits one SIMD group. Without a guest barrier or
        // cross-wave communication there is no need to rendezvous after
        // every basic block. Keep shared loads, counters, atomics and lane
        // exchanges that use threadgroup scratch on the scheduler.
        if (stage.stage != Program::cs || stage.waveSize != 32 || lanes % 32 ||
            values.bodies.size() < 32 || values.bodies.size() >= 512) {
            return false;
        }
        for (const auto& block : values.bodies) {
            for (const auto& op : block.operations) {
                auto name = op.machine.name();
                if (name == "s_barrier" || name == "v_readlane_b32" || name.contains("atomic")) {
                    return false;
                }
                if (std::holds_alternative<DataShare>(op.fields) && name != "ds_write_b32" &&
                    name != "ds_swizzle_b32" && name != "ds_bpermute_b32") {
                    return false;
                }
            }
        }
        return true;
    }
    // Prove that the only workgroup exchange is a single transition from
    // LDS producers to consumers. Explore the two sides independently. A
    // second visit to the barrier or any path around it rejects the split.
    bool validPhaseBlock(size_t index, bool& reading) const {
        for (const auto& op : values.bodies[index].operations) {
            auto n = op.machine.name();
            if (n == "s_barrier") {
                if (reading) {
                    return false;
                }
                reading = true;
            } else if (std::holds_alternative<DataShare>(op.fields)) {
                if (!n.starts_with(reading ? "ds_read" : "ds_write")) {
                    return false;
                }
            } else if (n.contains("atomic") || n == "v_readlane_b32" || n == "v_writelane_b32") {
                return false;
            }
        }
        return true;
    }
    bool singleBarrier() const {
        if (!options.waveRegions || stage.stage != Program::cs || stage.waveSize != 32 ||
            lanes % 32 || values.bodies.size() >= 512 || borrowShared) {
            return false;
        }
        auto count = [](const Body& body) {
            return std::ranges::count_if(
                body.operations, [](const auto& op) { return op.machine.name() == "s_barrier"; });
        };
        size_t barriers = 0;
        for (const auto& body : values.bodies) {
            barriers += count(body);
        }
        if (barriers != 1) {
            return false;
        }
        std::vector<std::pair<size_t, bool>> pending{{0, false}};
        std::vector<uint8_t> seen(values.bodies.size());
        bool reachedEnd = false;
        while (!pending.empty()) {
            auto [index, reading] = pending.back();
            pending.pop_back();
            if (seen[index] & (1u << reading)) {
                continue;
            }
            seen[index] |= 1u << reading;
            const auto& block = values.flow.blocks[index];
            if (!validPhaseBlock(index, reading) || block.exit == Block::indirect ||
                (block.exit == Block::end && !reading)) {
                return false;
            }
            reachedEnd |= block.exit == Block::end;
            for (auto next : block.successors()) {
                pending.emplace_back(next, reading);
            }
        }
        return reachedEnd;
    }
    void beginIndependentWaves() {
        auto blocks = values.bodies.size();
        // A single guest wave has no scheduler resume labels. Both halves of a
        // wave64 follow the same scalar branch, including across ballot barriers.
        // Keep compacted kernels on their existing case and register tables.
        bool region = options.waveRegions && stage.waveSize == 64 && waves == 1 && blocks < 512;
        if (stage.stage == Program::cs && (stage.waveSize == 32 || region) && blocks >= 32 &&
            blocks < 4096) {
            loops.plan(values.flow, stage.stage);
        }
        lines += loops ? "uint pc=0;" : "uint pc=0;while(true){";
    }
    void beginWaves() {
        resume = values.bodies.size();
        waves = result.groupsPerDispatch == 1 ? (lanes + stage.waveSize - 1) / stage.waveSize : 1;
        scheduled = waves > 1 && !independentWaves();
        alternateVotes = options.waveVotes && stage.stage == Program::cs && stage.waveSize == 64 &&
                         waves == 1 && !sharedBytes();
        if (alternateVotes) {
            findLaneMasks();
            lines += "threadgroup uint votes[4],broadcasts[1];uint voteBase=0u;\n";
        } else {
            allocateShared();
        }
        lines += format("const uint waveSize={}u,waveCount={}u,wave=(tid/waveSize)%waveCount;",
                        stage.waveSize, waves);
        phased = scheduled && singleBarrier();
        if (phased) {
            lines += "bool done=false;uint pc=0;for(uint phase=0u;phase<2u;++phase){"
                     "bool waiting=false;while(!waiting&&!done){switch(pc){\n";
        } else if (scheduled) {
            lines += "bool done=false,waiting=false;uint "
                     "pc=0;while(true){if(!waiting&&!done){switch(pc){\n";
        } else {
            beginIndependentWaves();
        }
    }
    void allocateShared() {
        auto bytes = sharedBytes();
        auto words = (bytes + 3u) / 4;
        borrowShared = words + waves * (scheduled ? 4u : 3u) > 8192;
        if (bytes > 32768 || (borrowShared && (!scheduled || 4u * waves > lanes))) {
            throw Error("shared memory size");
        }
        if (bytes) {
            atomicCounters = needsCounters();
            lines +=
                format("threadgroup {} lds[{}];\n", atomicCounters ? "atomic_uint" : "uint", words);
        }
        if (borrowShared) {
            lines += "bool publishing=false;uint pendingVote=0u,pendingWord=0u,waveWord=0u;\n";
            if (stage.waveSize == 64) {
                lines += "uint voteLo=0u,voteHi=0u;\n";
            }
            return;
        }
        lines += format("threadgroup uint votes[{}],broadcasts[{}];\n", waves * 2, waves);
        if (scheduled) {
            lines += format("threadgroup uint states[{}];", waves);
        }
    }
    unsigned directBufferLimit() const {
        if (!result.querySources.empty()) {
            return 14;
        }
        if (result.atomicLocks) {
            return 21;
        }
        if (options.rayCounters) {
            return 22;
        }
        if (result.imageWords) {
            return 23;
        }
        if (result.heapSamplers) {
            return 25;
        }
        if (result.globalMemory) {
            return 26;
        }
        if (!result.heapTextures.empty()) {
            return 27;
        }
        return result.needsRoots() ? 28 : 29;
    }
    void validateBindings() {
        if (result.querySources.size() > (result.atomicLocks ? 3u : 4u)) {
            throw Error("acceleration structure binding limit");
        }
        if (result.buffers.size() > 64 || result.images.size() > 128) {
            throw Error("compute binding limit");
        }
        result.bufferTable = result.buffers.size() > directBufferLimit();
    }
    void emitPreamble() {
        result.source = R"(#include <metal_stdlib>
using namespace metal;
)";
        // A depth prepass can encode the same position as MAD/MAC while
        // the color pass uses separate MUL and ADD instructions. Contracting
        // only the former shifts depth by a few ULPs. Explicit fma stays fused.
        if (stage.stage == Program::ms && separateProducts) {
            result.source += "#pragma clang fp contract(off)\n";
        }
        appendResources(result);
        if (result.rayPath == MetalProgram::RayPath::software) {
            result.source += bvhNodes;
        }
        if (bvhSites) {
            result.source += bvhProbe();
        }
        result.source += codeTable(stage.code);
        if (result.fixedReads && !result.fixedReads->empty()) {
            result.source += R"(
uint fixed32(device const uchar* p,uint4 r,ulong a){
    if(!r.y)return 0u;
    return as_type<uint>(*reinterpret_cast<device const packed_uchar4*>(p+r.x+a));
}
)";
        }
        result.source += formattedLoads;
        if (result.writableBuffers || result.heapBufferWrites) {
            result.source += bufferWrites;
        }
        if (result.heapBuffers || result.bufferTable) {
            result.source += bufferTypes;
        }
        if (!result.heapTextures.empty()) {
            result.source += textureTable;
        }
        if (gatherLevels) {
            result.source += levelReads;
        }
    }
    MetalProgram run() {
        trackWords(values);
        result.atomicLocks = lockWideImages;
        prepare();
        fencesUav = writesUav();
        auto dispatchTable = emitBlocks();
        recognizeTexturePlan();
        validateBindings();
        finishGuards();
        emitPreamble();
        if (lightness && lightness->next) {
            result.source += LightnessTile::shader;
        }
        result.source += dispatchTable + parameters() + bufferAliases(result) + heapLocals + lines;
        if (scheduled) {
            result.source += scheduler();
            if (stage.stage == Program::ms) {
                result.source += meshEnd();
            }
            result.source += "}\n";
        } else {
            result.source += loops ? "}\n" : "default:return;}}}\n";
        }
        return std::move(result);
    }
};
} // namespace
// Set by the device before prewarming. CPU-only translation targets a host
// with native atomics unless MARTINI_ATOMIC_LOCKS overrides that choice.
static std::atomic_bool imageAtomics64{true};
void setImageAtomics64(bool supported) {
    imageAtomics64.store(supported, std::memory_order_relaxed);
}
bool locksWanted(std::string_view value, bool supported) {
    value = trimmed(value);
    if (value == "0" || value == "1") {
        return value == "1";
    }
    return !supported;
}
bool useAtomicLocks() {
    static const std::string mode(trimmed(option("MARTINI_ATOMIC_LOCKS")));
    return locksWanted(mode, imageAtomics64.load(std::memory_order_relaxed));
}
bool builderRuns() {
    return nativeOptions().builder;
}
uint64_t nativeOptionKey() {
    return nativeOptions().key() | (uint64_t(useAtomicLocks()) << 18);
}
bool quadMaskEnabled() {
    static const bool enabled = numericSwitch("MARTINI_SAMPLE_MASK");
    return enabled;
}
bool earlyDepthEnabled() {
    return (nativeOptions().shaderBits & 1024u) != 0;
}
MetalProgram computeProgram(const Program& stage, const RegisterValues& values,
                            const RasterWidths* link) {
    return computeProgram(stage, values, link, {});
}
MetalProgram computeProgram(const Program& stage, const RegisterValues& values,
                            const RasterWidths* link, ComputeOptions options) {
    Compute emit(stage, values);
    emit.options = options;
    emit.link = link;
    return emit.run();
}
MetalProgram metalProgram(Program::Stage stage, const RegisterValues& values,
                          std::span<const RootParameter> roots, uint32_t pixelAddress,
                          std::span<const VertexAttribute> attributes,
                          std::span<const PixelInput> pixels, uint32_t depthControl,
                          bool enableEarlyDepth, bool quadMask,
                          std::span<const ParameterOutput> outputs, RasterWidths* link, Bytes code,
                          std::optional<uint32_t> frameSecondsAt, PixelFlow pixelFlow) {
    if (stage != Program::vs && stage != Program::ps) {
        throw Error("unsupported Metal stage");
    }
    Emitter emit{stage, values, roots};
    emit.stageCode = code;
    emit.vertexInputs(attributes);
    emit.pixelLayout = pixels;
    emit.link = link;
    emit.outputLayout = outputs;
    if (stage == Program::ps) {
        emit.frameSecondsAt = frameSecondsAt;
        emit.pixelFlow = pixelFlow;
        emit.pixelInputs(pixelAddress);
        // DB_SHADER_CONTROL: early tests can change coverage or conflict
        // with MRTZ exports and pixel-ordering operations (POPS).
        constexpr unsigned before = 1u << 12, incompatible = 0x107u | (1u << 16),
                           coverage = 1u << 14;
        emit.result.quadSampleMask = quadMask;
        emit.earlyDepth = enableEarlyDepth && (depthControl & before) &&
                          !(depthControl & incompatible) && !(pixelAddress & coverage);
    }
    return emit.run();
}
} // namespace martini::shader
