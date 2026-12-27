#include "metal_program.hpp"

#include <algorithm>
#include <bit>
#include <format>
#include <optional>
#include <unordered_map>
#include <unordered_set>
namespace martini::shader {
namespace {
using std::format;
using std::string;
using Name = std::string_view;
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
string packedMath(Name n, const string& x, const string& y, const string& z) {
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
    if (n == "s_not_b32") {
        return "(~" + x + ")";
    }
    if (n == "v_bcnt_u32_b32") {
        return format("(popcount({})+{})", x, y);
    }
    if (n == "s_bfe_i32") {
        return format("signedField({},{})", x, y);
    }
    if (n == "v_max3_f32" || n == "v_min3_f32") {
        return format("{0}({0}({1},{2}),{3})", n == "v_max3_f32" ? "fmax" : "fmin", x, y, z);
    }
    return {};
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
    if (n == "v_mad_f32") {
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
    if (op == "v_mul_hi_u32") {
        return format("mulhi({},{})", x, y);
    }
    if (op == "v_med3_f32") {
        return format("fmax(fmin({0},{1}),fmin(fmax({0},{1}),{2}))", x, y, z);
    }
    if (op.starts_with("v_cvt_f32_ubyte")) {
        return bits(format("float(({}>>{}u)&255u)", x, 8 * (op.back() - '0')));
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
    string convert(string raw, unsigned width) const {
        if (width == 32) {
            return raw;
        }
        unsigned shift = 32 - width;
        auto x = format("(as_type<int>({}<<{}u)>>{}u)", raw, shift, shift);
        switch (type) {
        case unorm:
            return bits(format("(float({})/{}.0f)", raw, (1u << width) - 1));
        case snorm:
            return bits(format("max(-1.0f,float({})/{}.0f)", x, (1u << (width - 1)) - 1));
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
            throw Error("typed buffer component missing");
        }
        auto raw = format("read{0}(b{1},ranges[2*{1}],{2}+{3}u)", std::min(total, 32u), slot,
                          offset, 4 * (pos / 32));
        if (width < 32) {
            raw = format("(({}>>{}u)&{}u)", raw, pos % 32, (1u << width) - 1);
        }
        return convert(raw, width);
    }
};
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
string comparison(Name n, string x, string y) {
    static const std::unordered_map<Name, Name> checks = {{"eq", "=="}, {"lg", "!="}, {"ne", "!="},
                                                          {"lt", "<"},  {"gt", ">"},  {"ge", ">="},
                                                          {"le", "<="}};
    auto pred = checks.find(n.substr(6, 2));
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
template <typename Read> string bufferOffset(const BufferAccess& f, unsigned at, Read read) {
    auto offset = format("(ulong({})+{}u", read(f.soffset), f.offset);
    auto addr = f.addr;
    if (f.idxen) {
        offset += format("+ulong({})*ranges[2*{}].z", read(addr), at);
        ++addr.value;
    }
    if (f.offen) {
        offset += "+" + read(addr);
    }
    return offset + ")";
}
constexpr auto byteLoads = R"(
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
    if(a+bytes*count>r.y)return uint4(0u);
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
)";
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
    if (n == "ngt_f32") {
        return "!(" + x + ">" + y + ")";
    }
    auto it = checks.find(n);
    if (it == checks.end()) {
        throw Error(string(n));
    }
    return x + string(it->second) + y;
}
static string aluExpression(Name op, const std::array<string, 3>& v) {
    const auto& [x, y, z] = v;
    if (op == "s_lshl_b32" || op == "s_lshr_b32") {
        return format("({}{}({}&31u))", x, op == "s_lshl_b32" ? "<<" : ">>", y);
    }
    if (auto expr = integerOperation(op, x, y, z); !expr.empty()) {
        return expr;
    }
    if (op == "v_sqrt_f32") {
        return "precise::sqrt(" + x + ")";
    }
    if (op == "v_cos_f32" || op == "v_sin_f32") {
        return format("precise::{}(6.283185307179586f*{})", op == "v_cos_f32" ? "cos" : "sin", x);
    }
    if (op == "v_log_f32") {
        return "precise::log2(" + x + ")";
    }
    if (op == "v_exp_f32") {
        return "precise::exp2(" + x + ")";
    }
    if (op == "v_rsq_f32") {
        return "precise::rsqrt(" + x + ")";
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
    auto it = std::ranges::find(result.samplers, words);
    if (it != result.samplers.end()) {
        return it - result.samplers.begin();
    }
    if (result.samplers.size() + result.samplerIndices.size() >= 16) {
        throw Error("Metal sampler limit");
    }
    result.samplers.push_back(words);
    return result.samplers.size() - 1;
}
string samplerArguments(const MetalProgram& result) {
    string signature;
    for (size_t i = 0; i < result.samplerIndices.size(); i++) {
        signature += format(",sampler smp{0} [[sampler({0})]]", 15 - i);
    }
    for (size_t i = 0; i < result.samplers.size(); i++) {
        signature += format(",sampler smp{} [[sampler({})]]", i, i);
    }
    return signature;
}
struct DescriptorIndices {
    static std::optional<unsigned> literalMask(Operand rhs) {
        if (rhs.kind == Operand::literal) {
            return rhs.value;
        }
        if (rhs.kind == Operand::constant && rhs.value >= 128 && rhs.value <= 192) {
            return rhs.value - 128;
        }
        return std::nullopt;
    }
    struct Index {
        unsigned user, shift, source = UINT32_MAX, byteOffset = 0, mask = UINT32_MAX;
    };
    std::unordered_map<Value, Index> indices;
    void propagateIndex(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        if (f.src[0].kind != Operand::scalar || f.src[0].value == 125) {
            return;
        }
        if (n != "s_mov_b32" && n != "s_lshl_b32" && n != "s_and_b32") {
            return;
        }
        auto it = indices.find(lookup(op.reads, reg(f.src[0])));
        if (it == indices.end()) {
            return;
        }
        Index index = it->second;
        if (n == "s_lshl_b32") {
            if (f.src[1].kind != Operand::constant || f.src[1].value > 159) {
                return;
            }
            index.shift += f.src[1].value - 128;
        }
        if (n == "s_and_b32") {
            auto mask = literalMask(f.src[1]);
            if (!mask || index.shift >= 32) {
                return;
            }
            index.mask &= *mask >> index.shift;
        }
        indices[lookup(op.writes, reg(f.dst))] = index;
    }
    SamplerIndex heapIndex(const Operation& op, const ScalarLoad& f) const {
        if (f.offset < 0 || f.soffset.kind != Operand::scalar) {
            throw Error("heap addressing");
        }
        SamplerIndex slot{unsigned(f.offset), 128, 0};
        if (f.soffset.value != 125) {
            auto it = indices.find(lookup(op.reads, reg(f.soffset)));
            if (it == indices.end() || it->second.shift >= 32) {
                throw Error("unresolved descriptor index");
            }
            slot.user = it->second.user;
            slot.shift = it->second.shift;
            slot.source = it->second.source;
            slot.byteOffset = it->second.byteOffset;
            slot.mask = it->second.mask;
        }
        return slot;
    }
    std::unordered_map<Value, SamplerIndex> dynamicSamplers;
    void samplerLoad(const Operation& op, const ScalarLoad& f) {
        if (f.data.words != 4 || f.offset < 0) {
            throw Error("sampler descriptor size");
        }
        auto slot = heapIndex(op, f);
        dynamicSamplers[lookup(op.writes, reg(f.data))] = slot;
    }
    unsigned sampler(MetalProgram& result, const std::unordered_map<Value, uint32_t>& literals,
                     const Operation& op, Operand src) {
        auto firstId = lookup(op.reads, reg(src));
        if (dynamicSamplers.contains(firstId)) {
            auto& usedSamplers = result.samplerIndices;
            auto index = dynamicSamplers.at(firstId);
            auto it = std::ranges::find(usedSamplers, index);
            if (it != usedSamplers.end()) {
                return 15 - (it - usedSamplers.begin());
            }
            if (usedSamplers.size() + result.samplers.size() >= 16) {
                throw Error("Metal sampler limit");
            }
            usedSamplers.push_back(index);
            return 16 - usedSamplers.size();
        }
        return staticSampler(result, literals, op, src);
    }
};
struct Emitter : DescriptorIndices {
    Program::Stage stage;
    const RegisterValues& values;
    MetalProgram result{};
    string lines, declarations;
    uint8_t position = 0;
    uint32_t flat = 0;
    std::span<const RootParameter> roots;
    std::unordered_map<Value, Register> inputs;
    Emitter(Program::Stage kind, const RegisterValues& graph, std::span<const RootParameter> params)
        : stage(kind), values(graph), roots(params) {}
    std::unordered_map<Register, string> hostInputs;
    void primitiveMask() {
        unsigned user = 0;
        for (auto& param : roots) {
            user = std::max(user, param.user + param.words);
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
        if (r == 125) {
            return "0u";
        }
        throw Error(format("unbound stage input {}", r));
    }
    string read(const Operation& op, Operand arg) const {
        if (arg.kind == Operand::literal) {
            return format("{}u", arg.value);
        }
        if (arg.kind == Operand::constant) {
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
        if (predicates.contains(id)) {
            throw Error("numeric vector predicate");
        }
        if (coverage.contains(id)) {
            throw Error("numeric coverage mask");
        }
        auto it = inputs.find(id);
        if (it != inputs.end()) {
            return input(it->second);
        }
        if (pointers.contains(id)) {
            throw Error("descriptor pointer used as data");
        }
        return name(id);
    }
    void define(Value id, const string& expr) {
        if (values.bodies.size() == 1) {
            lines += "uint ";
        } else {
            declarations += format("uint {};\n", name(id));
        }
        lines += format("{}={};\n", name(id), expr);
    }
    void transition(size_t from, size_t to) {
        auto& pred = values.flow.blocks.at(to).predecessors;
        auto it = std::ranges::find(pred, from);
        if (it == pred.end()) {
            throw Error("missing branch predecessor");
        }
        size_t index = it - pred.begin();
        // Read all sources first: two loop-carried values may exchange registers.
        for (auto& phi : values.bodies.at(to).merges) {
            auto v = phi.arguments.at(index);
            lines += format("uint edge{}={};\n", phi.result.value, carried(v));
            if (laneMask(v)) {
                predicates[phi.result.value] = "(" + name(phi.result.value) + "!=0u)";
            }
        }
        for (auto& phi : values.bodies.at(to).merges) {
            lines += format("t{0}=edge{0};\n", phi.result.value);
        }
        lines += format("pc={}u;break;\n", to);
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
        const auto& block = values.flow.blocks.at(index);
        const auto& body = values.bodies.at(index);
        lines += format("case {}u:{{\n", index);
        for (auto& merge : body.merges) {
            declarations += format("uint {};\n", name(merge.result.value));
        }
        for (auto& op : body.operations) {
            std::visit([&](auto& f) { emit(op, f); }, op.fields);
        }
        switch (block.exit) {
        case Block::end:
            lines += "return out;\n";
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
    std::span<const PixelInput> pixelLayout;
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
        result.attributes |= 1u << row;
        auto expr = format("in.p{}[{}]", row, channel);
        if (f.modifier) {
            throw Error("half interpolation modifier");
        }
        if (f.clamp) {
            expr = "saturate(" + expr + ")";
        }
        writeHalf(op, f, expr, (f.select & 8) != 0);
    }
    void emit(const Operation& op, const Interpolate& f) {
        auto n = f.attr.value & 63;
        if (stage != Program::ps || n >= 32 || f.attr.value >= 256) {
            throw Error("bad fragment input");
        }
        if (op.machine.name() == "v_interp_mov_f32" && f.src.value == 2) {
            flat |= 1u << n;
        } else if (op.machine.name() != "v_interp_p1_f32" &&
                   op.machine.name() != "v_interp_p2_f32") {
            throw Error("unsupported interpolation");
        }
        result.attributes |= 1u << n;
        assign(op, f.dst, bits(format("in.p{}[{}]", n, f.attr.value >> 6)));
    }
    void emit(const Operation& op, const VectorAlu& f) {
        Name mnemonic = op.machine.name();
        if (mnemonic == "v_nop") {
            return;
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
    // A lane-local compare can feed cndmask directly, without materializing a
    // ballot. Never expose a lane predicate as a numeric wave-wide bitmask.
    std::unordered_map<Value, string> predicates;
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
            predicates[lookup(op.writes, reg(dst) + k)] = flag;
        }
    }
    static string combineMasks(Name op, const string& x, const string& y) {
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
        throw Error("unsupported lane mask operator");
    }
    bool scalarMask(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        if (!f.dst || !f.src[0]) {
            return false;
        }
        auto x = laneMask(op, f.src[0]);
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
        if (!y || (f.src[0].kind != Operand::scalar && f.src[1].kind != Operand::scalar)) {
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
        if (n.starts_with("s_wqm_")) {
            defineMask(op, f.dst, format("quad_any({})", x));
            maskScc(op, f.dst);
            return true;
        }
        if (!n.contains("saveexec")) {
            return false;
        }
        Operand exec{Operand::scalar, f.dst.words, 126};
        auto old = laneMask(op, exec);
        if (!old) {
            throw Error("missing saved exec");
        }
        defineMask(op, f.dst, *old);
        defineMask(op, exec, combineMasks(n, *old, x));
        maskScc(op, exec);
        return true;
    }
    string carried(Value id) const {
        if (auto p = laneMask(id)) {
            return "uint(" + *p + ")";
        }
        return fromValue(id);
    }
    void mergeValue(const Operation& op, Operand dest, Value id, const string& expr) {
        auto exec = lookup(op.reads, 126);
        auto it = predicates.find(exec);
        if (it == predicates.end()) {
            return define(id, expr);
        }
        auto prior = lookup(op.reads, reg(dest));
        // P1 and P2 are one native interpolation, so preserve the register
        // that preceded P1 when a masked P2 overwrites its intermediate.
        if (partial.contains(prior) && partial.at(prior).previous) {
            prior = *partial.at(prior).previous;
        }
        // If this is the first definition of a temporary, its inactive
        // lanes have no prior value unless the stage supplies an input.
        auto initial = inputs.find(prior);
        string old =
            initial != inputs.end() && !hostInputs.contains(initial->second) && stage == Program::ps
                ? "0u"
                : fromValue(prior);
        define(id, format("({}?{}:{})", it->second, expr, old));
    }
    void vectorCondition(const Operation& op, const VectorAlu& f, Name n) {
        if (f.mode != VectorAlu::plain || f.clamp || f.select || f.modifier) {
            throw Error("comparison modifiers");
        }
        if (n == "v_cndmask_b32") {
            auto id = lookup(op.reads, reg(f.src[2]));
            auto it = predicates.find(id);
            if (it == predicates.end()) {
                throw Error("unresolved vector predicate");
            }
            auto alt = [&](unsigned k) {
                return (f.neg || f.absolute) ? bits(argument(op, f, k, true)) : read(op, f.src[k]);
            };
            return assign(op, f.dst, format("({}?{}:{})", it->second, alt(1), alt(0)));
        }
        auto value = predicate(n, [&](unsigned k, bool fp) { return argument(op, f, k, fp); });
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
    void subwordLogic(const Operation& op, const VectorAlu& f, Name n) {
        if (f.dstSelect != 6 || f.neg || f.absolute || f.clamp || f.modifier || f.carry) {
            throw Error("SDWA modifiers");
        }
        if (n != "v_and_b32" && n != "v_or_b32" && n != "v_xor_b32") {
            throw Error("SDWA " + string(n));
        }
        auto x = subword(read(op, f.src[0]), f.srcSelect0, f.signExtend & 1);
        auto y = subword(read(op, f.src[1]), f.srcSelect1, f.signExtend & 2);
        assign(op, f.dst, arithmetic(n, {x, y, {}}));
    }
    std::unordered_set<Value> uniform;
    void readFirstLane(const Operation& op, const VectorAlu& f) {
        auto id = lookup(op.reads, reg(f.src[0]));
        if (!uniform.contains(id)) {
            throw Error("nonuniform readfirstlane");
        }
        assign(op, f.dst, fromValue(id));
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
        if (f.modifier) {
            throw Error("half conversion scaling");
        }
        assign(op, f.dst, bits(f.clamp ? "saturate(" + x + ")" : x));
    }
    void vectorData(const Operation& op, const VectorAlu& f, Name n) {
        if (n == "v_cvt_f32_f16") {
            return widenHalf(op, f);
        }
        if (n == "v_interp_p2_f16" || n == "v_interp_p1ll_f16") {
            return halfInterpolation(op, f, n);
        }
        if (f.mode == VectorAlu::sdwa) {
            return subwordLogic(op, f, n);
        }
        if (n == "v_readfirstlane_b32") {
            return readFirstLane(op, f);
        }
        if (n == "v_cvt_i32_f32" || n == "v_cvt_u32_f32") {
            auto fn = n == "v_cvt_i32_f32" ? "toSigned" : "toUnsigned";
            if (f.src[0].kind != Operand::vector) {
                uniform.insert(lookup(op.writes, reg(f.dst)));
            }
            return assign(op, f.dst, format("{}({})", fn, argument(op, f, 0, true)));
        }
        ordinaryVector(op, f, n);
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
    void ordinaryVector(const Operation& op, const VectorAlu& f, Name mnemonic) {
        bool floating = mnemonic.ends_with("_f32");
        bool converts = mnemonic == "v_cvt_f32_u32" || mnemonic == "v_cvt_f32_i32";
        if (f.mode != VectorAlu::plain || f.carry || f.select || f.modifier > 3) {
            throw Error("vector modifiers");
        }
        auto args = vectorArguments(op, f, mnemonic, floating);
        auto expression = aluExpression(mnemonic, args);
        if (converts) {
            expression = bits(expression);
        }
        if (floating) {
            constexpr const char* scale[] = {"1.0f", "2.0f", "4.0f", "0.5f"};
            if (f.modifier) {
                expression = format("({}*{})", expression, scale[f.modifier]);
            }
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
        unsigned user = 128, shift = 0, source = UINT32_MAX, byteOffset = 0, mask = UINT32_MAX;
    };
    std::unordered_map<Value, Descriptor> pointers;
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
        BufferBinding binding{d.kind == Descriptor::vertices,
                              d.offset,
                              d.slot,
                              d.direct,
                              attribute,
                              d.heap,
                              d.user,
                              d.shift,
                              d.source,
                              d.byteOffset,
                              d.mask};
        auto it = std::ranges::find(result.buffers, binding);
        if (it != result.buffers.end()) {
            return it - result.buffers.begin();
        }
        if (result.buffers.size() >= (result.constants.empty() ? 29 : 28)) {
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
            result.formatted |= 1u << at;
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
    std::unordered_map<Value, uint32_t> literals;
    std::unordered_map<Value, bool> coverage;
    void constantWord(const Operation& op, Operand dst, unsigned offset, uint32_t n) {
        dst.value += offset;
        auto id = lookup(op.writes, reg(dst));
        literals[id] = n;
        define(id, format("{}u", n));
    }
    bool specialWord(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        auto src = f.src[0];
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
            coverage[lookup(op.writes, reg(f.dst) + k)] = coverage.at(x) && coverage.at(y);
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
            coverage[lookup(op.writes, reg(f.dst) + k)] = quad;
        }
        maskScc(op, f.dst);
        return true;
    }
    void resourceLoad(const Operation& op, const ScalarLoad& f) {
        auto index = heapIndex(op, f);
        descriptorLoad(op, f,
                       {Descriptor::table, 0, 0, false, true, index.user, index.shift, index.source,
                        index.byteOffset, index.mask});
    }
    void descriptorLoad(const Operation& op, const ScalarLoad& f, Descriptor d) {
        if (d.kind == Descriptor::buffer) {
            throw Error("nested descriptor");
        }
        d.offset += unsigned(f.offset);
        if ((f.data.words == 8 || f.data.words == 16) && d.kind == Descriptor::table) {
            for (unsigned k = 0; k < f.data.words; ++k) {
                auto value = d;
                value.offset += k * 4;
                pointers[lookup(op.writes, reg(f.data) + k)] = value;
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
        for (unsigned k = 1; k < 4; k++) {
            lane(op, f.data, k, format("ranges[{}][{}]", index * 2 + 1, k));
        }
    }
    unsigned image(const Operation& op, const ImageAccess& f) {
        auto d = origin(op, f.resource);
        if (d.kind != Descriptor::table) {
            throw Error("texture descriptor");
        }
        ImageBinding binding{{false, d.offset, d.slot, d.direct, false, d.heap, d.user, d.shift,
                              d.source, d.byteOffset, d.mask},
                             f.dim,
                             false};
        auto it = std::ranges::find(result.images, binding);
        if (it != result.images.end()) {
            return it - result.images.begin();
        }
        if (result.images.size() >= 128) {
            throw Error("Metal image limit");
        }
        result.images.push_back(binding);
        return result.images.size() - 1;
    }
    string sampleCoords(const Operation& op, const ImageAccess& f) const {
        string args = format("float{}(", f.dim + 1);
        for (unsigned i = 0; i <= f.dim; ++i) {
            unsigned k = f.a16 ? i / 2 : i;
            auto src = f.addr[0];
            if (src.words == 1) {
                src = f.addr[k];
            } else {
                src.value += k;
            }
            auto word = read(op, src);
            if (i) {
                args += ',';
            }
            args += f.a16 ? format("float(as_type<half2>({})[{}])", word, i % 2) : real(word);
        }
        return args + ")";
    }
    string rasterRead(const Operation& op, const ImageAccess& f, unsigned tex) const {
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
        if (f.dim == 1) {
            return format("tex{}.read(uint2({},{}))", tex, component(0), component(1));
        }
        if (f.dim == 5) {
            return format("tex{}.read(uint2({},{}),{})", tex, component(0), component(1),
                          component(2));
        }
        throw Error("raster image load dimension");
    }
    string rasterImage(const Operation& op, const ImageAccess& f) {
        auto n = op.machine.name();
        auto tex = image(op, f);
        if (n == "image_load") {
            return rasterRead(op, f, tex);
        }
        if (f.dim < 1 || f.dim > 2 || f.unorm) {
            throw Error("image sampling mode");
        }
        if (n != "image_sample" && n != "image_sample_lz") {
            throw Error(string(n));
        }
        return format("tex{}.sample(smp{},{}{})", tex, sampler(result, literals, op, f.sampler),
                      sampleCoords(op, f), n == "image_sample_lz" ? ",level(0.0f)" : "");
    }
    void emit(const Operation& op, const ImageAccess& f) {
        if (stage != Program::ps || f.d16 || f.tfe || f.lwe) {
            throw Error("image sampling mode");
        }
        auto sampled = format("sample{}", lookup(op.writes, reg(f.data)));
        lines += format("float4 {}={};\n", sampled, rasterImage(op, f));
        unsigned count = 0;
        for (unsigned k = 0; k < 4; ++k) {
            if ((f.dmask >> k) & 1u) {
                lane(op, f.data, count++, bits(format("{}[{}]", sampled, k)));
            }
        }
    }
    void loadConstants(const Operation& op, const ScalarLoad& f, Descriptor d) {
        if (d.kind != Descriptor::buffer) {
            throw Error("expected buffer descriptor");
        }
        auto at = slot(d);
        bool fixed = f.soffset.value == 125;
        auto base = fixed ? "0u" : read(op, f.soffset);
        for (unsigned i = 0; i < f.data.words; ++i) {
            auto delta = unsigned(f.offset) + 4 * i;
            if (fixed && d.source == UINT32_MAX) {
                indices[lookup(op.writes, reg(f.data) + i)] = {128, 0, at, delta};
            }
            lane(op, f.data, i, load(at, format("({}+{}u)", base, delta)));
        }
    }
    void emit(const Operation& op, const ScalarLoad& f) {
        auto d = origin(op, f.base);
        if (f.soffset.kind != Operand::scalar) {
            throw Error("invalid SMEM register");
        }
        auto name = op.machine.name();
        if (name.starts_with("s_buffer_load_dword")) {
            return loadConstants(op, f, d);
        }
        if (!name.starts_with("s_load_dword")) {
            throw Error(string(name));
        }
        if (d.kind == Descriptor::resourceHeap) {
            return resourceLoad(op, f);
        }
        if (d.kind == Descriptor::samplerHeap) {
            return samplerLoad(op, f);
        }
        if (f.offset < 0 || f.soffset.value != 125) {
            throw Error("dynamic scalar offset");
        }
        descriptorLoad(op, f, d);
    }
    void emit(const Operation& op, const BufferAccess& f) {
        if (f.lds || f.tfe) {
            throw Error("unsupported buffer addressing");
        }
        auto at = slot(origin(op, f.resource));
        auto offset = bufferOffset(f, at, [&](Operand src) { return read(op, src); });
        if (op.machine.name().starts_with("buffer_load_dword")) {
            for (unsigned i = 0; i < f.data.words; ++i) {
                lane(op, f.data, i, load(at, format("{}+{}u", offset, 4 * i)));
            }
            return;
        }
        if (!op.machine.name().starts_with("tbuffer_load_format_")) {
            throw Error("typed store in raster stage");
        }
        auto layout = TypedFormat::decode(f.format);
        for (unsigned i = 0; i < f.data.words; i++) {
            lane(op, f.data, i, layout.channel(at, offset, i));
        }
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
        if (low.kind == Operand::literal) {
            constantWord(op, f.dst, 0, low.value);
            constantWord(op, f.dst, 1, 0);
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
            lane(op, f.dst, 1,
                 low.kind == Operand::constant && low.value >= 193 && low.value <= 208 ? "~0u"
                                                                                       : "0u");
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
    void rasterCompare(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        auto x = read(op, f.src[0]), y = read(op, f.src[1]);
        define(lookup(op.writes, condition), "uint(" + comparison(n, x, y) + ")");
    }
    void emit(const Operation& op, const ScalarAlu& f) {
        auto mnemonic = op.machine.name();
        static constexpr Name hints[] = {"s_endpgm",
                                         "s_endpgm_ordered_ps_done",
                                         "s_inst_prefetch",
                                         "s_clause",
                                         "s_setprio",
                                         "s_waitcnt",
                                         "s_nop"};
        if (std::ranges::find(hints, mnemonic) != std::end(hints)) {
            return;
        }
        if (mnemonic == "s_branch" || mnemonic.starts_with("s_cbranch_")) {
            return;
        }
        if (coverageMove(op, f) || specialWord(op, f) || scalarMask(op, f)) {
            return;
        }
        if (mnemonic == "s_swappc_b64") {
            return fetchShader(f);
        }
        if (mnemonic.starts_with("s_cmp_")) {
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
            return;
        }
        propagateIndex(op, f);
        if (moveAddress(op, f)) {
            return;
        }
        scalarMath(op, f, mnemonic);
    }
    void scalarMath(const Operation& op, const ScalarAlu& f, Name mnemonic) {
        if (!f.dst || f.dst.value >= 106) {
            throw Error(string(mnemonic));
        }
        std::array<string, 3> args;
        for (unsigned i = 0; i < 2; ++i) {
            if (f.src[i]) {
                args[i] = read(op, f.src[i]);
            }
        }
        if (mnemonic == "s_cselect_b32") {
            return assign(
                op, f.dst,
                format("({}?{}:{})", fromValue(lookup(op.reads, condition)), args[0], args[1]));
        }
        if (addOperation(mnemonic)) {
            IntegerAdd add(mnemonic);
            auto id = lookup(op.writes, reg(f.dst));
            define(id, add.expression(args[0], args[1]));
            define(lookup(op.writes, condition),
                   "uint(" + add.status(args[0], args[1], name(id)) + ")");
            return;
        }
        assign(op, f.dst, aluExpression(mnemonic, args));
    }
    string target(const Export& e) {
        if (stage == Program::vs && e.target == 12) {
            return "out.position";
        }
        if (stage == Program::vs && e.target >= 32) {
            result.parameters |= 1u << (e.target - 32);
            return format("out.p{}", e.target - 32);
        }
        if (stage == Program::ps && e.target < 8) {
            result.targets |= 1u << e.target;
            return format("out.c{}", e.target);
        }
        throw Error(format("unhandled export {}", e.target));
    }
    uint8_t depthOutputs = 0;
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
    void emit(const Operation& op, const Export& f) {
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
    string rectangle() const {
        string signature = "vertex Raster guest_rectangle(uint vertexId [[vertex_id]],uint "
                           "instanceId [[instance_id]],constant uint& start [[buffer(29)]]" +
                           resources() + "){\n";
        string args = ",instanceId";
        if (!result.constants.empty()) {
            args += ",roots";
        }
        if (!result.buffers.empty()) {
            args += ",ranges";
        }
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            args += format(",b{}", i);
        }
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
        return signature + "return r;}\n";
    }
    string resources(bool annotations = true) const {
        string signature;
        for (size_t i = 0; i < result.images.size(); i++) {
            signature += format(",texture{}<float> tex{} [[texture({})]]",
                                result.images[i].dimension == 5
                                    ? "2d_array"
                                    : format("{}d", result.images[i].dimension + 1),
                                i, i);
        }
        signature += samplerArguments(result);
        if (!result.constants.empty()) {
            signature +=
                annotations ? ",constant uint* roots [[buffer(28)]]" : ",constant uint* roots";
        }
        if (result.buffers.empty()) {
            return signature;
        }
        signature +=
            annotations ? ",constant uint4* ranges [[buffer(30)]]" : ",constant uint4* ranges";
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            signature += annotations ? format(",device const uchar* b{0} [[buffer({0})]]", i)
                                     : format(",device const uchar* b{}", i);
        }
        return signature;
    }
    string vertex() const {
        if (position != 15) {
            throw Error("incomplete position");
        }
        string signature = "struct Raster{float4 position [[position]];\n";
        for (unsigned i = 0; i < 32; ++i) {
            if ((result.parameters >> i) & 1) {
                signature += format("float4 p{0} [[user(locn{0})]];\n", i);
            }
        }
        return signature + "};\nRaster runVertex(uint vertexId,uint instanceId" + resources(false) +
               "){Raster out={};\n";
    }
    string entryVertex() const {
        string signature = "vertex Raster guest_vertex(uint vertexId [[vertex_id]],uint instanceId "
                           "[[instance_id]]" +
                           resources() + "){return runVertex(vertexId,instanceId";
        if (!result.constants.empty()) {
            signature += ",roots";
        }
        if (!result.buffers.empty()) {
            signature += ",ranges";
        }
        for (size_t i = 0; i < result.buffers.size(); ++i) {
            signature += format(",b{}", i);
        }
        return signature + ");}\n" + rectangle();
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
    string fragment() const {
        if (!result.targets && !depthOutputs) {
            if (values.bodies.size() == 1 && lines.empty()) {
                return "fragment void guest_fragment(){";
            }
            throw Error("no color export");
        }
        auto signature = fragmentColors();
        signature += "};\nstruct Raster{float4 position [[position]];\n";
        for (unsigned i = 0; i < 32; ++i) {
            if ((result.attributes >> i) & 1) {
                signature +=
                    format("{2}4 p{0} [[user(locn{0}){1}]];\n", i, (flat >> i) & 1 ? ", flat" : "",
                           halfRows & (1u << i) ? "half" : "float");
            }
        }
        return signature +
               "};\nfragment Colors guest_fragment(Raster in [[stage_in]],bool front "
               "[[front_facing]]" +
               (quadLane ? ",uint lane [[thread_index_in_quadgroup]]" : "") + resources() +
               "){Colors out={};\n";
    }
    void initialAddresses() {
        for (auto& param : roots) {
            for (auto& b : values.inputs) {
                if (param.type == 0 && b.reg >= param.user &&
                    b.reg - param.user < int(param.words)) {
                    indices[b.value] = {b.reg, 0};
                }
                if (b.reg != param.user) {
                    continue;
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
            lines = "uint pc=0;while(true){switch(pc){\n";
            for (auto i : values.flow.order) {
                rasterBlock(i);
            }
            lines += "default:return out;}}\n";
        }
    }
    MetalProgram run() {
        collectConstants(result, values, roots);
        initialAddresses();
        for (auto b : values.inputs) {
            inputs.emplace(b.value, b.reg);
            if (b.reg == 126 || b.reg == 127) {
                coverage[b.value] = false;
            }
        }
        emitBlocks();
        result.source = "#include <metal_stdlib>\nusing namespace metal;\n";
        result.source += byteLoads;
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
        result.source += stage == Program::vs ? vertex() : fragment();
        result.source +=
            declarations + lines +
            (stage == Program::ps && !result.targets && !depthOutputs ? "}\n" : "return out;}\n");
        if (stage == Program::vs) {
            result.source += entryVertex();
        }
        return std::move(result);
    }
};
// A conditional GFX branch tests the mask for the whole wave. In particular a
// wave64 program must not take two different edges on the two Apple SIMD groups.
struct Compute : DescriptorIndices {
    const Program& stage;
    const RegisterValues& values;
    MetalProgram result{};
    string lines;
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
    void pause(bool guest) {
        auto next = resume++;
        lines +=
            format("pc={}u;waiting={};break;}}case {}u:{{\n", next, guest ? "true" : "false", next);
    }
    void synchronize() {
        if (scheduled) {
            pause(true);
        } else {
            lines += "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
        }
    }
    string scheduler() const {
        return R"(
        default:done=true;break;}}
        if((tid%waveSize)==0u)states[wave]=uint(done)*2u+uint(waiting);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool finished=true,blocked=true;
        for(uint i=0u;i<waveCount;i++){
            finished=finished&&(states[i]==2u);
            blocked=blocked&&(states[i]!=0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    void sharedElement(const DataShare& f, bool load, unsigned element, unsigned words,
                       unsigned offset) {
        for (unsigned k = 0; k < words; ++k) {
            // The address can alias a destination VGPR. Its original value is
            // common to all dwords, including the second element of a pair.
            lines += format("{{uint addr=base+{}u;bool valid=addr<={}u&&(addr&3u)==0u;",
                            offset + 4 * k, sharedBytes() - 4);
            if (load) {
                store(f.dst, "valid?lds[addr>>2]:0u", element * words + k);
            } else {
                lines += format("if(active&&valid)lds[addr>>2]={};", operand(f.data[element], k));
            }
            lines += "}\n";
        }
    }
    void emit(const Operation& op, const DataShare& f) {
        auto n = op.machine.name();
        auto bytes = sharedBytes();
        if (f.gds || bytes < 4 || bytes > 30720) {
            throw Error("shared memory size");
        }
        bool load = n.starts_with("ds_read");
        if (!load && !n.starts_with("ds_write")) {
            throw Error(string(n));
        }
        bool pair = n.starts_with("ds_read2") || n.starts_with("ds_write2");
        if (!n.ends_with("_b32") && !n.ends_with("_b64") && !n.ends_with("_b96") &&
            !n.ends_with("_b128")) {
            throw Error(string(n));
        }
        unsigned words = load ? f.dst.words / (1 + pair) : f.data[0].words;
        lines += format("{{uint base={};", operand(f.addr));
        if (pair) {
            unsigned scale = 4 * words * (n.contains("st64") ? 64 : 1);
            sharedElement(f, load, 0, words, scale * f.offset0);
            sharedElement(f, load, 1, words, scale * f.offset1);
        } else {
            sharedElement(f, load, 0, words, f.offset0 + 256u * f.offset1);
        }
        lines += "}\n";
    }
    void vote(const VectorAlu& f) {
        if (scheduled) {
            lines += "if((tid&31u)==0u)votes[tid>>5u]=vote; }\n";
            pause(false);
            lines += "{\n";
            store(f.dst, "votes[2u*wave]");
            store(f.dst, "votes[2u*wave+1u]", 1);
        } else {
            lines += "threadgroup_barrier(mem_flags::mem_threadgroup);if((tid&31u)==0u)votes[tid>>"
                     "5]=vote;threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            store(f.dst, "votes[0]");
            store(f.dst, "count>32u?votes[1]:0u", 1);
        }
    }
    void broadcast(const VectorAlu& f) {
        lines += "{uint first=s[126]?ctz(s[126]):(32u+ctz(s[127]));";
        lines += format("if((tid%{}u)==first)broadcasts[wave]={};}}\n", stage.waveSize,
                        operand(f.src[0]));
        if (scheduled) {
            pause(false);
        } else {
            synchronize();
        }
        store(f.dst, "broadcasts[wave]");
        if (!scheduled) {
            synchronize();
        }
    }
    void placeHalf(const VectorAlu& f, const string& value) {
        if (f.dstSelect < 4 || f.dstSelect > 6) {
            throw Error("16-bit destination selector");
        }
        bool high = f.dstSelect == 5;
        auto placed = format("(({}&65535u)<<{}u)", value, high ? 16 : 0);
        if (f.dstSelect != 6 && f.unused == 2) {
            placed = format("(({}&{}u)|{})", operand(f.dst), high ? 65535u : 0xffff0000u, placed);
        }
        store(f.dst, placed);
    }
    void subwordSelect(Name n, const VectorAlu& f) {
        if (f.neg || f.absolute || f.clamp || f.modifier) {
            throw Error("compute subword modifiers");
        }
        auto x = Emitter::subword(operand(f.src[0]), f.srcSelect0, f.signExtend & 1);
        if (n == "v_cvt_f16_f32") {
            return placeHalf(f, format("narrow16({},hw[1])", real(x)));
        }
        if (f.dstSelect != 6) {
            throw Error("partial compute destination");
        }
        if (n == "v_cvt_f32_u32" || n == "v_cvt_f32_i32") {
            return store(f.dst, bits(shiftsAndConversions(n, x, "")));
        }
        auto y = Emitter::subword(operand(f.src[1]), f.srcSelect1, f.signExtend & 2);
        if (n == "v_cndmask_b32") {
            return store(f.dst, format("({}?{}:{})", mask(f.src[2]), y, x));
        }
        if (n == "v_and_b32" || n == "v_or_b32" || n == "v_xor_b32") {
            return store(f.dst, arithmetic(n, {x, y, {}}));
        }
        throw Error("compute subword " + string(n));
    }
    void packedLane(Name n, const VectorAlu& f) {
        if (n == "v_pack_b32_f16") {
            auto a = Emitter::subword(operand(f.src[0]), 4 + (f.select & 1), false);
            auto b = Emitter::subword(operand(f.src[1]), 4 + ((f.select >> 1) & 1), false);
            return store(f.dst, format("({}|({}<<16u))", a, b));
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
    void compare(const VectorAlu& f, Name op) {
        lines += format("{{bool test=active&&({});\n",
                        predicate(op, [&](unsigned k, bool fp) { return vArg(f, k, fp); }));
        lines += "uint vote=simd_or(test?(1u<<(tid&31u)):0u);\n";
        if (stage.waveSize == 64) {
            vote(f);
        } else {
            store(f.dst, "vote");
        }
        lines += "}\n";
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
        if (f.modifier) {
            constexpr const char* scale[] = {"1.0f", "2.0f", "4.0f", "0.5f"};
            x = format("({}*{})", x, scale[f.modifier]);
        }
        if (f.clamp) {
            x = "saturate(" + x + ")";
        }
        if (fp || op == "v_cvt_f32_u32" || op == "v_cvt_f32_i32") {
            x = bits(x);
        }
        store(f.dst, x);
    }
    void readFirstLane(const Operation& op, const VectorAlu& f) {
        if (stage.stage == Program::ms && f.src[0].kind == Operand::vector && f.src[0].value == 5) {
            auto key = lookup(op.reads, firstVector + 5);
            if (std::ranges::contains(values.inputs, key, &Binding::value)) {
                return store(f.dst, "v[5]");
            }
        }
        broadcast(f);
    }
    void emit(const Operation& op, const VectorAlu& f) {
        auto n = op.machine.name();
        if (n == "v_nop") {
            return;
        }
        if (n.starts_with("v_fma_mix") || n == "v_pack_b32_f16") {
            return packedLane(n, f);
        }
        if (f.mode == VectorAlu::sdwa) {
            return subwordSelect(n, f);
        }
        if (f.mode != VectorAlu::plain || f.carry || f.select || f.modifier > 3) {
            throw Error("compute vector modifiers");
        }
        emitVector(op, f, n);
    }
    void emitVector(const Operation& op, const VectorAlu& f, Name n) {
        if (n.starts_with("v_cmp")) {
            return compare(f, n);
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
        return n == "s_endpgm" || n == "s_inst_prefetch" || n == "s_waitcnt" || n == "s_clause" ||
               n == "s_nop" || n == "s_branch" || n.starts_with("s_cbranch_");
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
    void scalarCompare(Name n, string x, string y) {
        lines += "scc=" + comparison(n, x, y) + ";\n";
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
    void logic(Name n, const ScalarAlu& f) {
        static const std::unordered_map<Name, Name> symbols = {
            {"and", "&"},   {"or", "|"},    {"xor", "^"},  {"andn2", "&~"},
            {"orn2", "|~"}, {"lshl", "<<"}, {"lshr", ">>"}};
        auto key = n.substr(2, n.size() - 6);
        auto sym = symbols.find(key);
        if (sym == symbols.end()) {
            throw Error(string(n));
        }
        bool shift = key == "lshl" || key == "lshr";
        if (shift && f.dst.words != 1) {
            throw Error(string(n));
        }
        lines += "{uint flags=0u;\n";
        for (unsigned k = 0; k < f.dst.words; k++) {
            auto y = word(f.src[1], k);
            if (shift) {
                y = "(" + y + "&31u)";
            }
            auto val = format("logic{}", k);
            lines +=
                format("uint {0}={1}{2}{3}; flags|={0};\n", val, word(f.src[0], k), sym->second, y);
            store(f.dst, val, k);
        }
        lines += "scc=flags!=0u;}\n";
    }
    void wholeQuad(const ScalarAlu& f) {
        for (unsigned k = 0; k < f.dst.words; k++) {
            lines += format("{{uint x={};x|=x>>1u;x|=x>>2u;", word(f.src[0], k));
            store(f.dst, "(x&0x11111111u)*15u", k);
            lines += "}\n";
        }
        lines += "scc=" + any(f.dst) + ";\n";
    }
    void saveExec(Name n, const ScalarAlu& f) {
        static const std::unordered_map<Name, Name> op = {
            {"s_and", "&"}, {"s_or", "|"}, {"s_xor", "^"}, {"s_andn2", "&~"}, {"s_orn2", "|~"}};
        auto it = op.find(n.substr(0, n.find("_saveexec")));
        if (it == op.end()) {
            throw Error(string(n));
        }
        Operand exec{Operand::scalar, f.dst.words, 126};
        lines += "{\n";
        for (unsigned k = 0; k < f.dst.words; k++) {
            lines += format("uint old{}={},rhs{}={};\n", k, operand(exec, k), k, word(f.src[0], k));
        }
        for (unsigned k = 0; k < f.dst.words; k++) {
            store(f.dst, format("old{}", k), k);
            store(exec, format("old{}{}rhs{}", k, it->second, k), k);
        }
        lines += "scc=" + any(exec) + ";}\n";
    }
    void selectOrPack(Name n, const ScalarAlu& f, const string& x, const string& y) {
        if (n == "s_cselect_b32" || n == "s_cselect_b64") {
            for (unsigned k = 0; k < f.dst.words; k++) {
                store(f.dst, format("(scc?{}:{})", word(f.src[0], k), word(f.src[1], k)), k);
            }
            return;
        }
        if (n.starts_with("s_pack_") && n.ends_with("_b32_b16")) {
            auto a = n == "s_pack_hh_b32_b16" ? ">>16u" : "&65535u";
            auto b = n == "s_pack_ll_b32_b16" ? "<<16u" : "&0xffff0000u";
            return store(f.dst, format("(({}{})|({}{}))", x, a, y, b));
        }
        throw Error(string(n));
    }
    void scalarWord(Name n, const ScalarAlu& f) {
        auto x = operand(f.src[0]);
        auto y = f.src[1] ? operand(f.src[1]) : "";
        if (n.starts_with("s_cmp_")) {
            return scalarCompare(n, x, y);
        }
        if (n.starts_with("s_cselect_") || n.starts_with("s_pack_")) {
            return selectOrPack(n, f, x, y);
        }
        if (n == "s_not_b32" || n == "s_bfe_i32" || n == "s_bfe_u32") {
            auto value = aluExpression(n, {x, y, ""});
            lines += format("{{uint changed={};scc=changed!=0u;", value);
            store(f.dst, "changed");
            lines += "}\n";
            return;
        }
        if (n == "s_brev_b32") {
            return store(f.dst, "reverse_bits(" + x + ")");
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
    std::unordered_map<Value, uint32_t> literals;
    void noteImmediate(const Operation& op, const ScalarAlu& f, Name n) {
        if (!f.dst || f.dst.value == 125) {
            return;
        }
        if (n == "s_movk_i32") {
            literals[lookup(op.writes, reg(f.dst))] = uint32_t(int16_t(f.immediate));
            return;
        }
        if (n != "s_mov_b32" && n != "s_brev_b32") {
            return;
        }
        auto x = literalMask(f.src[0]);
        if (x) {
            literals[lookup(op.writes, reg(f.dst))] =
                n == "s_brev_b32" ? __builtin_bitreverse32(*x) : *x;
        }
    }
    void emit(const Operation& op, const ScalarAlu& f) {
        auto n = op.machine.name();
        noteImmediate(op, f, n);
        propagateIndex(op, f);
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
        if (n == "s_wqm_b32" || n == "s_wqm_b64") {
            return wholeQuad(f);
        }
        if (n.contains("_saveexec_")) {
            return saveExec(n, f);
        }
        scalarImmediate(n, f);
    }
    void scalarImmediate(Name n, const ScalarAlu& f) {
        if (n == "s_mulk_i32") {
            return store(f.dst, format("({}*{}u)", operand(f.dst), uint32_t(int16_t(f.immediate))));
        }
        if (n == "s_addk_i32") {
            return scalarAdd("s_add_i32", f.dst, operand(f.dst),
                             format("{}u", uint32_t(int16_t(f.immediate))));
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
    void storeDescriptorRange(const ScalarLoad& f, BufferBinding& d) {
        auto at = binding(result.buffers, d);
        for (unsigned k = 0; k < 4; k++) {
            store(f.data, format("ranges[{}][{}]", at * 2 + 1, k), k);
        }
    }
    void loadDescriptor(const Operation& op, const ScalarLoad& f, BufferBinding& d) {
        if (f.offset < 0) {
            throw Error("negative descriptor offset");
        }
        if (d.heap) {
            auto ix = heapIndex(op, f);
            d.user = ix.user;
            d.shift = ix.shift;
            d.source = ix.source;
            d.byteOffset = ix.byteOffset;
            d.mask = ix.mask;
        } else if (f.soffset.value != 125) {
            throw Error("dynamic scalar offset");
        }
        d.offset += f.offset;
    }
    void emit(const Operation& op, const ScalarLoad& f) {
        if (f.soffset.kind != Operand::scalar) {
            throw Error("dynamic scalar offset");
        }
        auto d = origin(op, f.base);
        auto n = op.machine.name();
        if (n.starts_with("s_load_dword")) {
            if (d.samplerHeap) {
                return samplerLoad(op, f);
            }
            loadDescriptor(op, f, d);
            if (f.data.words == 4) {
                storeDescriptorRange(f, d);
            }
            for (unsigned k = 0; k < f.data.words; k++) {
                auto source = d;
                source.offset += 4 * k;
                pointers[lookup(op.writes, reg(f.data) + k)] = source;
            }
            return;
        }
        if (!n.starts_with("s_buffer_load_dword")) {
            throw Error(string(n));
        }
        auto idx = binding(result.buffers, d);
        auto offset = f.soffset.value == 125 ? "0u" : operand(f.soffset);
        for (unsigned k = 0; k < f.data.words; k++) {
            if (f.soffset.value == 125 && d.source == UINT32_MAX && f.offset >= 0) {
                indices[lookup(op.writes, reg(f.data) + k)] = {128, 0, idx,
                                                               unsigned(f.offset) + 4 * k};
            }
            store(f.data,
                  format("read32(b{0},ranges[2*{0}],({1}+{2}u))", idx, offset,
                         unsigned(f.offset) + 4 * k),
                  k);
        }
    }
    void emit(const Operation& op, const BufferAccess& f) {
        auto n = op.machine.name();
        if (f.lds || f.tfe || n.contains("_d16")) {
            throw Error("buffer addressing mode");
        }
        auto at = binding(result.buffers, origin(op, f.resource));
        if (at >= 29) {
            throw Error("Metal buffer limit");
        }
        auto offset = bufferOffset(f, at, [&](Operand src) { return operand(src); });
        if (n.starts_with("buffer_load_dword")) {
            for (unsigned k = 0; k < f.data.words; k++) {
                store(f.data, format("read32(b{0},ranges[2*{0}],{1}+{2}u)", at, offset, 4 * k), k);
            }
            return;
        }
        if (n.starts_with("tbuffer_load_format_")) {
            auto fields = TypedFormat::decode(f.format);
            for (unsigned k = 0; k < f.data.words; k++) {
                store(f.data, fields.channel(at, offset, k), k);
            }
            return;
        }
        if (n.starts_with("buffer_load_format_")) {
            lines +=
                format("if(active){{uint4 components=fetch(b{0},ranges[2*{0}],{1});\n", at, offset);
            for (unsigned k = 0; k < f.data.words; k++) {
                store(f.data, format("components[{}]", k), k);
            }
            lines += "}\n";
            result.formatted |= 1u << at;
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
    static string coordinates(const ImageAccess& f, bool sample) {
        unsigned dimensions = f.dim == 5 ? 2 : f.dim + 1;
        string text = sample ? "float" : "uint";
        if (dimensions > 1) {
            text += std::to_string(dimensions);
        }
        text += '(';
        for (unsigned k = 0; k < dimensions; k++) {
            if (k) {
                text += ',';
            }
            text += component(f, k, sample);
        }
        text += ')';
        if (f.dim == 5) {
            auto slice = component(f, 2, sample);
            text += sample ? format(",toUnsigned(rint({}))", slice) : "," + slice;
        }
        return text;
    }
    string imageValue(const Operation& op, const ImageAccess& f, unsigned tex,
                      const string& coords) {
        auto n = op.machine.name();
        if (n == "image_load") {
            return format("tex{}.read({})", tex, coords);
        }
        if ((n != "image_sample_lz" && n != "image_sample_l") || f.unorm) {
            throw Error(string(n));
        }
        auto samp = sampler(result, literals, op, f.sampler);
        auto lod = n == "image_sample_lz" ? "0.0f" : component(f, f.dim == 5 ? 3 : f.dim + 1, true);
        return format("tex{}.sample(smp{},{},level({}))", tex, samp, coords, lod);
    }
    void emit(const Operation& op, const ImageAccess& f) {
        if (f.d16 || f.tfe || f.lwe || (f.dim > 2 && f.dim != 5)) {
            throw Error("image dimensions or format");
        }
        bool storePixels = op.machine.name() == "image_store";
        bool sample = op.machine.name().starts_with("image_sample");
        auto n = binding(result.images, {origin(op, f.resource), f.dim, storePixels, sample});
        auto coords = coordinates(f, sample);
        if (storePixels) {
            lines += "if(active){float4 pixel=0.0f;\n";
            unsigned next = 0;
            for (unsigned i = 0; i < 4; i++) {
                if (f.dmask & (1u << i)) {
                    lines += format("pixel[{}]={};\n", i, real(operand(f.data, next++)));
                }
            }
            lines += format("tex{}.write(pixel,{});}}\n", n, coords);
            return;
        }
        lines +=
            format("if(active){{uint4 pixel=as_type<uint4>({});\n", imageValue(op, f, n, coords));
        unsigned next = 0;
        for (unsigned i = 0; i < 4; i++) {
            if (f.dmask & (1u << i)) {
                store(f.data, format("pixel[{}]", i), next++);
            }
        }
        lines += "}\n";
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
    bool exportedPosition = false, exportedPrimitive = false;
    unsigned halfRows = 0;
    void meshHalf(const Export& f, const ParameterOutput& out) {
        bool packed = out.flags & 2;
        if (packed && out.halves == HalfSlots{}) {
            throw Error("missing packed output signature");
        }
        for (unsigned h = 0; h < 8; h++) {
            auto input = f.src[h / 2];
            if (!input) {
                continue;
            }
            unsigned slot = packed ? out.halves[h] : (h % 2 ? 0 : 1 + 4 * out.row + h / 2);
            if (!slot) {
                continue;
            }
            auto row = (slot - 1) / 4, col = (slot - 1) % 4;
            result.parameters |= 1u << row;
            halfRows |= 1u << row;
            lines += format("if(active)corner.p{}[{}]=as_type<half2>({})[{}];\n", row, col,
                            operand(input), h % 2);
        }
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
        result.parameters |= 1u << it->row;
        outputComponents(f, format("p{}", it->row));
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
    void outputComponents(const Export& f, const string& name) {
        for (unsigned k = 0; k < 4; k++) {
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
            decl += format("float clip [[clip_distance]][{}];\n", n);
        }
        for (unsigned k = 0; k < 32; k++) {
            if (result.parameters & (1u << k)) {
                decl += format("{1}4 p{0} [[user(locn{0})]];\n", k,
                               halfRows & (1u << k) ? "half" : "float");
            }
        }
        decl +=
            format("}};using Geometry=metal::mesh<Raster,void,{},{},metal::topology::triangle>;\n",
                   stage.mesh.vertices, stage.mesh.primitives);
        return decl + "[[mesh]] void guest_mesh(Geometry geometry,uint3 group "
                      "[[threadgroup_position_in_grid]],uint tid "
                      "[[thread_index_in_threadgroup]],uint3 groupSize [[threads_per_threadgroup]]";
    }
    bool retained(const Operation& op, Register input) const {
        auto reads = [&](Operand a) {
            return a.kind == Operand::vector && input >= reg(a) && input < reg(a) + a.words;
        };
        if (!std::ranges::contains(op.writes, input, &Binding::reg)) {
            return false;
        }
        if (auto* f = std::get_if<BufferAccess>(&op.fields)) {
            return reads(f->data) && !reads(f->addr) && op.machine.name().contains("_load_");
        }
        if (auto* f = std::get_if<DataShare>(&op.fields)) {
            return reads(f->dst) && !reads(f->addr) && op.machine.name().starts_with("ds_read");
        }
        if (auto* f = std::get_if<VectorAlu>(&op.fields)) {
            return reads(f->dst) && !std::ranges::any_of(f->src, reads) &&
                   !op.machine.name().starts_with("v_fmac_");
        }
        return false;
    }
    bool retainedOnly(Binding input) const {
        if (input.reg < firstVector) {
            return false;
        }
        for (auto& body : values.bodies) {
            for (auto& op : body.operations) {
                if (std::ranges::contains(op.reads, input.value, &Binding::value) &&
                    !retained(op, input.reg)) {
                    return false;
                }
            }
        }
        return true;
    }
    string meshSetup() {
        auto& m = stage.mesh;
        if (m.topology != 2 || (m.clip & 0xff00u) || m.threads > 256 || !m.threads || !m.vertices ||
            !m.primitives || m.primitives > m.threads || m.vertices > m.threads) {
            throw Error("mesh group layout");
        }
        lanes = m.threads;
        for (auto b : values.inputs) {
            if (b.reg == 3 || b.reg == firstVector + 5 ||
                std::ranges::any_of(result.constants, [&](auto& c) {
                    return b.reg >= c.user && b.reg < c.user + c.words;
                })) {
                continue;
            }
            if (b.reg != 126 && b.reg != 127 && !pointers.contains(b.value) && !retainedOnly(b)) {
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
    void body(size_t index) {
        const auto& block = values.flow.blocks.at(index);
        auto& ops = values.bodies.at(index).operations;
        lines += format("case {}u:{{\n", index);
        for (auto& op : ops) {
            std::visit([&](auto& f) { emit(op, f); }, op.fields);
            if (std::ranges::any_of(op.writes,
                                    [](const auto& w) { return w.reg == 126 || w.reg == 127; })) {
                lines += "active=((s[126u+halfWave]>>(tid&31u))&1u)!=0u;\n";
            }
        }
        switch (block.exit) {
        case Block::end:
            if (scheduled) {
                lines += "done=true;break;\n";
            } else {
                lines += stage.stage == Program::ms ? meshEnd() : "return;\n";
            }
            break;
        case Block::jump:
            lines += format("pc={}u;break;\n", block.targets[0]);
            break;
        case Block::branch:
            lines += format("pc=({})?{}u:{}u;break;\n", conditionFor(ops.back().machine.name()),
                            block.targets[0], block.targets[1]);
            break;
        case Block::indirect:
            throw Error("indirect compute branch");
        }
        lines += "}\n";
    }
    string parameters() const {
        string signature = stage.stage == Program::ms
                               ? meshSignature()
                               : "kernel void guest_compute(uint3 local "
                                 "[[thread_position_in_threadgroup]], uint3 group "
                                 "[[threadgroup_position_in_grid]], uint tid "
                                 "[[thread_index_in_threadgroup]], uint3 "
                                 "groupSize [[threads_per_threadgroup]]";
        for (size_t i = 0; i < result.buffers.size(); i++) {
            signature += format(",device const uchar* b{0} [[buffer({0})]]", i);
        }
        if (!result.constants.empty()) {
            signature += ",constant uint* roots [[buffer(28)]]";
        }
        if (!result.buffers.empty()) {
            signature += ",constant uint4* ranges [[buffer(30)]]";
        }
        for (size_t i = 0; i < result.images.size(); i++) {
            auto& target = result.images[i];
            auto kind = target.dimension == 5 ? "2d_array" : format("{}d", target.dimension + 1);
            auto access = target.writable ? "write" : target.sampled ? "sample" : "read";
            signature +=
                format(",texture{}<float,access::{}> tex{} [[texture({})]]", kind, access, i, i);
        }
        signature += samplerArguments(result);
        return signature + "){\n";
    }
    void indexRoot(const RootParameter& root) {
        for (auto& b : values.inputs) {
            if (root.type == 0 && b.reg >= root.user && b.reg - root.user < int(root.words)) {
                indices[b.value] = {b.reg, 0};
            }
            if ((root.type == 5 || root.type == 6) && b.reg == root.user) {
                pointers[b.value] = {false, 0, 0, false, false, true};
                pointers[b.value].samplerHeap = root.type == 6;
            }
        }
    }
    void prepareRoots() {
        for (auto& root : stage.roots) {
            if (root.type == 0 || root.type == 5 || root.type == 6) {
                indexRoot(root);
                continue;
            }
            if (root.type != 1 && root.type != 3) {
                continue;
            }
            for (auto& b : values.inputs) {
                if (b.reg == root.user || (root.type == 1 && b.reg == root.user + 1)) {
                    pointers[b.value] = {false, 4u * (b.reg - root.user), root.slot,
                                         root.type == 1};
                }
            }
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
            throw Error("partial multi-wave64 group");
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
        prepareRoots();
        lines = "uint s[128]={},v[256]={},hw[22]={};bool scc=false;\n";
        if (stage.stage == Program::ms) {
            lines += meshSetup();
        } else {
            computeSize();
            groupLayout();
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
        beginWaves();
    }
    void beginWaves() {
        resume = values.bodies.size();
        scheduled = result.groupsPerDispatch == 1 && lanes > stage.waveSize;
        waves = scheduled ? (lanes + stage.waveSize - 1) / stage.waveSize : 1;
        if (scheduled && lanes % stage.waveSize) {
            throw Error("partial multiwave group");
        }
        if (auto bytes = sharedBytes()) {
            if (bytes > 30720) {
                throw Error("shared memory size");
            }
            lines += format("threadgroup uint lds[{}];\n", (bytes + 3) / 4);
        }
        lines += format(
            "const uint waveSize={}u,waveCount={}u,wave=(tid/waveSize)%waveCount;threadgroup uint "
            "votes[{}],broadcasts[{}];\n",
            stage.waveSize, waves, waves * 2, waves);
        if (scheduled) {
            lines += format("threadgroup uint states[{}];bool done=false,waiting=false;uint "
                            "pc=0;while(true){{if(!waiting&&!done){{switch(pc){{\n",
                            waves);
        } else {
            lines += "uint pc=0;while(true){switch(pc){\n";
        }
    }
    MetalProgram run() {
        prepare();
        for (auto i : values.flow.order) {
            body(i);
        }
        if (result.buffers.size() > (result.constants.empty() ? 29 : 28) ||
            result.images.size() > 128) {
            throw Error("compute binding limit");
        }
        result.source = R"(#include <metal_stdlib>
using namespace metal;
)";
        result.source += byteLoads;
        result.source += formattedLoads;
        result.source += parameters() + lines;
        if (scheduled) {
            result.source += scheduler();
            if (stage.stage == Program::ms) {
                result.source += meshEnd();
            }
            result.source += "}\n";
        } else {
            result.source += "default:return;}}}\n";
        }
        return std::move(result);
    }
};
} // namespace
MetalProgram computeProgram(const Program& stage, const RegisterValues& values) {
    return Compute(stage, values).run();
}
MetalProgram metalProgram(Program::Stage stage, const RegisterValues& values,
                          std::span<const RootParameter> roots, uint32_t pixelAddress,
                          std::span<const VertexAttribute> attributes,
                          std::span<const PixelInput> pixels) {
    if (stage != Program::vs && stage != Program::ps) {
        throw Error("unsupported Metal stage");
    }
    Emitter emit{stage, values, roots};
    emit.vertexInputs(attributes);
    emit.pixelLayout = pixels;
    if (stage == Program::ps) {
        emit.pixelInputs(pixelAddress);
    }
    return emit.run();
}
} // namespace martini::shader
