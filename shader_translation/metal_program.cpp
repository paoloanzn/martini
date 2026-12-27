#include "metal_program.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <format>
#include <optional>
#include <unordered_map>
#include <unordered_set>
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
    if (n == "v_min3_u32" || n == "v_max3_u32") {
        return format("{0}({0}({1},{2}),{3})", n == "v_min3_u32" ? "min" : "max", x, y, z);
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
    return n.starts_with("s_cmp_") || n.starts_with("s_bitcmp");
}
string testBit(Name n, const string& low, const string& bit, const auto& high) {
    auto word = n.ends_with("_b64") ? format("(({}&32u)?{}:{})", bit, high(), low) : low;
    return format("((({}>>({}&31u))&1u)=={}u)", word, bit, n.starts_with("s_bitcmp1") ? 1 : 0);
}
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
// emit/lower.rs: bitset reads the old destination, and FFx returns
// 0xffffffff when no qualifying bit exists (Metal ctz(0) returns 32).
string scalarBits(Name n, const string& x, const string& y, const auto& previous) {
    if (n == "s_bitset1_b32" || n == "s_bitset0_b32") {
        return format("({}{}(1u<<({}&31u)))", previous(), n == "s_bitset1_b32" ? "|" : "&~", x);
    }
    if (n == "s_bfm_b32") {
        return format("(((1u<<({}&31u))-1u)<<({}&31u))", x, y);
    }
    if (n == "s_ff1_i32_b32" || n == "s_ff0_i32_b32") {
        return format("({0}!=0u?ctz({0}):~0u)", n == "s_ff1_i32_b32" ? x : "~(" + x + ")");
    }
    if (n == "s_bcnt1_i32_b32" || n == "s_bcnt0_i32_b32") {
        return format("popcount({}{})", n == "s_bcnt1_i32_b32" ? "" : "~", x);
    }
    return {};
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
    if (op == "v_ffbl_b32") {
        return format("({0}==0u?~0u:ctz({0}))", x);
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
bool comparisonSample(Name name) {
    return name == "image_sample_c_lz" || name == "image_sample_c" || name == "image_gather4_c_lz";
}
bool comparisonSlot(const MetalProgram& p, unsigned slot) {
    return (p.comparisonSamplers & (1u << slot)) != 0;
}
bool gathers(Name name) {
    return name == "image_gather4_lz" || name == "image_gather4_lz_o" ||
           name == "image_gather4_c_lz";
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
string gatherTexels(const ImageAccess& f, unsigned tex, unsigned sampler, bool offset,
                    const auto& readWord) {
    if ((f.dim != 1 && f.dim != 5) || !std::has_single_bit(f.dmask) || f.unorm) {
        throw Error("gather mode");
    }
    auto word = [&](unsigned i) {
        auto src = f.addr[0];
        if (src.words > 1) {
            src.value += i;
        } else {
            src = f.addr.at(i);
        }
        return readWord(src);
    };
    auto coord = [&](unsigned i) {
        auto x = word(unsigned(offset) + (f.a16 ? i / 2 : i));
        return f.a16 ? format("float(as_type<half2>({})[{}])", x, i % 2) : real(x);
    };
    string uv = format("float2({},{})", coord(0), coord(1));
    if (offset) {
        // Metal gather offsets must be constant. Translate the normalized
        // coordinate by the signed six-bit texel displacements instead.
        uv += format("+float2(int(({0})<<26u)>>26,int(({0})<<18u)>>26)/"
                     "float2(tex{1}.get_width(),tex{1}.get_height())",
                     word(0), tex);
    }
    if (f.dim == 5) {
        uv += format(",uint(max(rint({}),0.f))", coord(2));
    }
    return format("tex{}.gather(smp{},{},int2(0),component::{})", tex, sampler, uv,
                  "xyzw"[std::countr_zero(f.dmask)]);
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
    return (binding.comparison ? "depth" : "texture") + textureKind(binding.dimension);
}
string compareDepth(const Operation& op, const ImageAccess& f, unsigned tex, unsigned slot,
                    unsigned kind, const auto& read) {
    if (f.a16 || f.unorm || !std::has_single_bit(f.dmask)) {
        throw Error("depth comparison mode");
    }
    auto coord = [&](unsigned i) {
        auto src = f.addr[0];
        if (src.words == 1) {
            src = f.addr.at(i);
        } else {
            src.value += i;
        }
        return real(read(src));
    };
    auto args = format("float2({},{})", coord(1), coord(2));
    if (kind == 5) {
        args += ",toUnsigned(rint(" + coord(3) + "))";
    } else if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
        args = cubeCoords(kind, [&](unsigned i) { return coord(i + 1); });
    } else if (kind != 1) {
        throw Error("depth texture dimension");
    }
    auto n = op.machine.name();
    if (n == "image_gather4_c_lz") {
        return format("tex{}.gather_compare(smp{},{},{})", tex, slot, args, coord(0));
    }
    return format("float4(tex{}.sample_compare(smp{},{},{}{}))", tex, slot, args, coord(0),
                  n.ends_with("_lz") ? ",level(0.0f)" : "");
}
// Bias precedes coordinates. Gradients are full-precision X then Y
// regardless of the coordinate packing. Array layers are not differentiated.
unsigned firstCoord(Name name, const ImageAccess& f) {
    if (name == "image_sample_d" || name == "image_sample_d_cl") {
        return f.dim == 2 ? 6 : 4;
    }
    return name == "image_sample_b";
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
    string gradient(unsigned kind, unsigned tex, const auto& read) const {
        auto d = [&](unsigned i) { return real(read(word(i))); };
        auto xy = [&](unsigned i) { return format("float2({},{})", d(i), d(i + 1)); };
        if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
            // Cube gradients are face-local. Convert their footprint to
            // explicit LOD, as emit/lower.rs does for sampleGrad on a cube.
            return format(",level(0.5f*log2(max(length_squared({0}),length_squared({1}))*float(tex{"
                          "2}.get_width())*float(tex{2}.get_width())))",
                          xy(0), xy(2), tex);
        }
        if (kind == 2) {
            return format(",gradient3d(float3({},{},{}),float3({},{},{}))", d(0), d(1), d(2), d(3),
                          d(4), d(5));
        }
        if (kind != 1 && kind != 5) {
            throw Error("gradient dimension");
        }
        return format(",gradient2d({},{})", xy(0), xy(2));
    }
};
// resource.rs::infer_roots_placed: compact packets may omit SM 6.6 heap
// records. Identify loads by their users; require a zero upper address and
// leave every declared root in place, including the rest of a constant span.
struct HeapRoles {
    std::unordered_map<Value, Value> aliases;
    std::unordered_set<Value> zero;
    std::unordered_map<Value, unsigned> roles;
    std::unordered_map<Value, Value> base;
    Value source(Value v) const {
        return aliases.contains(v) ? aliases.at(v) : v;
    }
    void note(const Operation& op, Operand a, unsigned type) {
        if (!a || a.kind != Operand::scalar) {
            return;
        }
        auto value = source(lookup(op.reads, reg(a)));
        if (base.contains(value)) {
            roles[base.at(value)] |= type;
        }
    }
    void descriptor(const Operation& op, const ScalarLoad& f) {
        if (op.machine.name().starts_with("s_buffer_")) {
            return note(op, f.base, 1);
        }
        if (!op.machine.name().starts_with("s_load_dword")) {
            return;
        }
        if (!zero.contains(source(lookup(op.reads, reg(f.base) + 1)))) {
            return;
        }
        auto v = source(lookup(op.reads, reg(f.base)));
        for (auto w : op.writes) {
            base[w.value] = v;
        }
    }
    void inspect(const Operation& op) {
        if (auto* f = std::get_if<ScalarLoad>(&op.fields)) {
            return descriptor(op, *f);
        }
        if (auto* f = std::get_if<BufferAccess>(&op.fields)) {
            return note(op, f->resource, 1);
        }
        if (auto* f = std::get_if<ImageAccess>(&op.fields)) {
            note(op, f->resource, 1);
            note(op, f->sampler, 2);
            return;
        }
        if (op.machine.name() != "s_mov_b32" || op.writes.empty()) {
            return;
        }
        auto a = std::get<ScalarAlu>(op.fields).src[0];
        auto dst = op.writes.front().value;
        if (a.kind == Operand::scalar && a.value != 125) {
            aliases[dst] = source(lookup(op.reads, reg(a)));
        }
        if ((a.kind == Operand::constant && a.value == 128) ||
            (a.kind == Operand::literal && !a.value)) {
            zero.insert(dst);
        }
    }
    void infer(const RegisterValues& values, std::span<const RootParameter> roots,
               const auto& bind) {
        for (auto b : values.flow.order) {
            for (auto& op : values.bodies[b].operations) {
                inspect(op);
            }
        }
        for (auto input : values.inputs) {
            if (input.reg >= 106 || !roles.contains(input.value)) {
                continue;
            }
            auto role = roles.at(input.value);
            if (role == 3 || std::ranges::any_of(roots, [&](auto& r) {
                    return input.reg >= r.user && unsigned(input.reg - r.user) < r.words;
                })) {
                continue;
            }
            bind(input, role == 2);
        }
    }
};
struct DescriptorIndices {
    CubeAddress cube;
    unsigned dimension(const RegisterValues& values, const Operation& op, const ImageAccess& f) {
        auto n = op.machine.name();
        if (f.a16 || f.unorm || (f.dim != 3 && f.dim != 5) ||
            (!n.starts_with("image_sample") && !gathers(n))) {
            return f.dim;
        }
        unsigned address = firstCoord(n, f) + 2 + n.ends_with("_o") + comparisonSample(n);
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
        if (rhs.kind == Operand::constant && rhs.value >= 128 && rhs.value <= 192) {
            return rhs.value - 128;
        }
        return std::nullopt;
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
    void propagateIndex(const Operation& op, const ScalarAlu& f) {
        using enum DescriptorStep::Code;
        static const std::unordered_map<Name, DescriptorStep::Code> actions = {
            {"s_add_u32", add},   {"s_add_i32", add},    {"s_mul_i32", multiply},
            {"s_lshl_b32", left}, {"s_lshr_b32", right}, {"s_and_b32", mask},
            {"s_or_b32", combine}};
        auto n = op.machine.name();
        auto action = actions.find(n);
        if ((n != "s_mov_b32" && action == actions.end()) || !f.dst || f.dst.value == 125) {
            return;
        }
        unsigned first = 0;
        if ((n == "s_add_u32" || n == "s_add_i32" || n == "s_mul_i32") && literalMask(f.src[0])) {
            first = 1;
        }
        auto ix = uniformIndex(op, f.src[first]);
        if (!ix || ix->steps.size() >= 64) {
            return;
        }
        if (action != actions.end()) {
            auto word = literalMask(f.src[1 - first]);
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
    struct Counter {
        Value first, end;
    };
    std::unordered_map<Value, Counter> counters;
    std::unordered_map<Value, Value> limits, increments;
    std::unordered_map<Value, const Merge*> joins;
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
    void inspectCounter(const Operation& op) {
        auto n = op.machine.name();
        if (n != "s_cmp_lt_u32" && n != "s_add_u32" && n != "s_mov_b32") {
            return;
        }
        auto& f = std::get<ScalarAlu>(op.fields);
        if (f.src[0].kind != Operand::scalar || f.src[0].value == 125) {
            return;
        }
        auto x = lookup(op.reads, reg(f.src[0]));
        if (n == "s_mov_b32") {
            if (!op.writes.empty()) {
                copies[op.writes.front().value] = x;
            }
            return;
        }
        if (n == "s_cmp_lt_u32") {
            if (f.src[1].kind == Operand::scalar && f.src[1].value != 125) {
                limits[x] = lookup(op.reads, reg(f.src[1]));
                checks[lookup(op.writes, condition)] = {x, limits.at(x)};
            }
        } else if (literalMask(f.src[1]) == 1u && f.dst.value != 125) {
            increments[lookup(op.writes, reg(f.dst))] = x;
        }
    }
    void loopCounter(const Merge& phi) {
        if (phi.arguments.size() != 2 || phi.result.reg >= 106) {
            return;
        }
        auto x = phi.arguments[0], y = phi.arguments[1];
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
    void loopCounters() {
        for (auto& block : values.bodies) {
            for (auto& phi : block.merges) {
                joins[phi.result.value] = &phi;
            }
        }
        for (auto& block : values.bodies) {
            for (auto& op : block.operations) {
                inspectCounter(op);
            }
        }
        for (auto& block : values.bodies) {
            for (auto& phi : block.merges) {
                loopCounter(phi);
            }
        }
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
        currentRaster = index;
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
    void emit(const Operation& op, const VectorAlu& f) {
        Name mnemonic = op.machine.name();
        if (mnemonic == "v_nop") {
            return;
        }
        if (wideShift(mnemonic)) {
            return split64(op, f.dst, shift64(mnemonic, f, [&](Operand a) { return read(op, a); }));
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
        auto initial = inputs.find(previous);
        if (initial != inputs.end() && stage == Program::ps && initial->second >= firstVector &&
            !hostInputs.contains(initial->second)) {
            return "0u";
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
        DescriptorPath index{};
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
        BufferBinding binding{
            d.kind == Descriptor::vertices, d.offset, d.slot, d.direct, attribute, d.heap, d.index};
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
        descriptorLoad(op, f, {Descriptor::table, 0, 0, false, true, index.index});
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
        ImageBinding binding{{false, d.offset, d.slot, d.direct, false, d.heap, d.index},
                             dimension(values, op, f),
                             false,
                             true,
                             comparisonSample(op.machine.name())};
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
    string sampleCoords(const Operation& op, const ImageAccess& f, unsigned kind) const {
        SampleAddress address{f, firstCoord(op.machine.name(), f)};
        auto coord = [&](unsigned i) {
            return address.coord(i, [&](Operand a) { return read(op, a); });
        };
        if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
            return cubeCoords(kind, coord);
        }
        auto uv = format("float2({},{})", coord(0), coord(1));
        if (kind == 5) {
            return uv + ",toUnsigned(rint(" + coord(2) + "))";
        }
        if (kind == 2) {
            return "float3(" + uv + "," + coord(2) + ")";
        }
        return uv;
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
    size_t currentRaster = 0;
    struct LimitCheck {
        Value arg, bound;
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
        if (block.targets[n == "s_cbranch_scc0"] != child) {
            return {};
        }
        auto scc = lookup(op.reads, condition);
        if (!checks.contains(scc)) {
            return {};
        }
        auto [x, y] = checks.at(scc);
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
    string loopArgs, loopTypes;
    string argumentArray(ImageBinding binding, bool sample) {
        auto& user = binding.origin.index.user;
        auto phi = user - 129;
        user = 128;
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
        loopArgs += format(",constant Item{0}* items{0} [[buffer({0})]]", slot);
        return format("items{}[{}-{}].value", slot, name(phi), name(first));
    }
    std::optional<string> loopImage(const Operation& op, const ImageAccess& f) {
        auto d = origin(op, f.resource);
        if (d.index.user <= 128) {
            return std::nullopt;
        }
        auto n = op.machine.name();
        if (n != "image_sample" && n != "image_sample_lz") {
            throw Error("descriptor loop " + string(n));
        }
        unsigned kind = dimension(values, op, f);
        auto tex = argumentArray(
            {{false, d.offset, d.slot, false, false, true, d.index}, kind, false, true, false},
            false);
        auto id = lookup(op.reads, reg(f.sampler));
        string smp;
        if (dynamicSamplers.contains(id) && dynamicSamplers.at(id).index.user > 128) {
            auto& desc = dynamicSamplers.at(id);
            smp = argumentArray({{false, desc.offset, 0, false, false, true, desc.index, true},
                                 kind,
                                 false,
                                 true,
                                 false},
                                true);
        } else {
            smp = format("smp{}", sampler(result, literals, op, f.sampler));
        }
        return format("{}.sample({},{}{})", tex, smp, sampleCoords(op, f, kind),
                      n == "image_sample_lz" ? ",level(0.0f)" : "");
    }
    string rasterSample(const Operation& op, const ImageAccess& f, unsigned tex) {
        auto n = op.machine.name();
        auto kind = result.images[tex].dimension;
        auto slot = sampler(result, literals, op, f.sampler);
        SampleAddress address{f, firstCoord(n, f)};
        auto source = [&](Operand a) { return read(op, a); };
        auto coords = sampleCoords(op, f, kind);
        if (n == "image_get_lod") {
            if (f.dim != 1 && f.dim != 2) {
                throw Error("LOD query dimension");
            }
            return format("float4(tex{0}.calculate_clamped_lod(smp{1},{2}),tex{0}.calculate_"
                          "unclamped_lod(smp{1},{2}),0.0f,0.0f)",
                          tex, slot, coords);
        }
        string modifier;
        auto bias = slot < result.samplers.size()
                        ? StaticSampler::fromWords(result.samplers[slot]).bias
                        : 0.f;
        if (n == "image_sample_d") {
            modifier = address.gradient(kind, tex, source);
        } else if (n == "image_sample_lz") {
            modifier = ",level(0.0f)";
        } else if (n == "image_sample_l") {
            modifier = format(",level({})", address.coord(f.dim == 1 ? 2 : 3, source));
        } else if (n == "image_sample_b") {
            modifier = format(",bias({}+({:.8f}f))", real(source(address.word(0))), bias);
        } else if (n != "image_sample") {
            throw Error(string(n));
        } else if (bias != 0) {
            modifier = format(",bias({:.8f}f)", bias);
        }
        return format("tex{}.sample(smp{},{}{})", tex, slot, coords, modifier);
    }
    string rasterImage(const Operation& op, const ImageAccess& f) {
        if (auto loop = loopImage(op, f)) {
            return *loop;
        }
        auto n = op.machine.name();
        auto tex = image(op, f);
        if (comparisonSample(n)) {
            return compareDepth(op, f, tex, sampler(result, literals, op, f.sampler),
                                result.images[tex].dimension,
                                [&](Operand src) { return read(op, src); });
        }
        if (n == "image_load") {
            return rasterRead(op, f, tex);
        }
        if (gathers(n)) {
            return gatherTexels(f, tex, sampler(result, literals, op, f.sampler), n.ends_with("_o"),
                                [&](Operand src) { return read(op, src); });
        }
        if (f.dim < 1 || (f.dim > 3 && f.dim != 5) || f.unorm) {
            throw Error("image sampling mode");
        }
        return rasterSample(op, f, tex);
    }
    void emit(const Operation& op, const ImageAccess& f) {
        if (stage != Program::ps || f.tfe || f.lwe) {
            throw Error("image sampling mode");
        }
        auto sampled = format("sample{}", lookup(op.writes, reg(f.data)));
        lines += format("float4 {}={};\n", sampled, rasterImage(op, f));
        imageResults(f, gathers(op.machine.name()), sampled,
                     [&](unsigned k, const string& x) { lane(op, f.data, k, x); });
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
        auto high = [&] { return highWord(f.src[0], [&](Operand a) { return read(op, a); }); };
        auto test = n.starts_with("s_bitcmp") ? testBit(n, x, y, high) : comparison(n, x, y);
        define(lookup(op.writes, condition), "uint(" + test + ")");
    }
    void emit(const Operation& op, const ScalarAlu& f) {
        auto mnemonic = op.machine.name();
        static constexpr Name hints[] = {"s_endpgm",         "s_endpgm_ordered_ps_done",
                                         "s_inst_prefetch",  "s_clause",
                                         "s_setprio",        "s_waitcnt",
                                         "s_waitcnt_depctr", "s_nop"};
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
            return;
        }
        propagateIndex(op, f);
        if (moveAddress(op, f)) {
            return;
        }
        scalarMath(op, f, mnemonic);
    }
    void pairSelect(const Operation& op, const ScalarAlu& f) {
        auto test = fromValue(lookup(op.reads, condition));
        auto high = [&](Operand src) {
            return highWord(src, [&](Operand a) { return read(op, a); });
        };
        lane(op, f.dst, 0, format("({}?{}:{})", test, read(op, f.src[0]), read(op, f.src[1])));
        lane(op, f.dst, 1, format("({}?{}:{})", test, high(f.src[0]), high(f.src[1])));
    }
    void emitAdd(const Operation& op, Operand dst, Name mnemonic, const string& a,
                 const string& b) {
        IntegerAdd add(mnemonic);
        auto id = lookup(op.writes, reg(dst));
        define(id, add.expression(a, b));
        define(lookup(op.writes, condition), "uint(" + add.status(a, b, name(id)) + ")");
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
        auto expression = scalarBits(mnemonic, args[0], args[1], [&] { return read(op, f.dst); });
        if (!expression.empty()) {
            assign(op, f.dst, expression);
            if (mnemonic.starts_with("s_bcnt")) {
                define(lookup(op.writes, condition), format("uint({}!=0u)", expression));
            }
            return;
        }
        if (mnemonic == "s_cselect_b32") {
            return assign(
                op, f.dst,
                format("({}?{}:{})", fromValue(lookup(op.reads, condition)), args[0], args[1]));
        }
        if (addOperation(mnemonic)) {
            return emitAdd(op, f.dst, mnemonic, args[0], args[1]);
        }
        if (mnemonic == "s_addk_i32") {
            return emitAdd(op, f.dst, mnemonic, read(op, f.dst),
                           format("{}u", uint32_t(int16_t(f.immediate))));
        }
        if (mnemonic == "s_cselect_b64") {
            return pairSelect(op, f);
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
            signature += format(",{}<float> tex{} [[texture({})]]",
                                textureDeclaration(result.images[i]), i, i);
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
    string fragmentQualifier() const {
        return earlyDepth && !depthOutputs ? "[[early_fragment_tests]] " : "";
    }
    string positionGuard(bool empty) const {
        if (!result.quadSampleMask) {
            return empty ? "){" : " ){Colors out={};\n";
        }
        auto inputPosition = empty ? "position" : "in.position";
        auto begin = empty ? "float4 position [[position]]," : ",";
        return format("{}constant uint& pixels [[buffer(29)]]){{uint2 p=uint2({}.xy)&1u;"
                      "if(!((pixels>>(p.x+2u*p.y))&1u))discard_fragment();{}\n",
                      begin, inputPosition, empty ? "" : "Colors out={};");
    }
    string fragment() const {
        auto early = fragmentQualifier();
        if (!result.targets && !depthOutputs) {
            if (values.bodies.size() == 1 && lines.empty()) {
                return early + "fragment void guest_fragment(" + positionGuard(true);
            }
            throw Error("no color export");
        }
        auto signature = loopTypes + fragmentColors();
        signature += "};\nstruct Raster{float4 position [[position]];\n";
        for (unsigned i = 0; i < 32; ++i) {
            if ((result.attributes >> i) & 1) {
                signature +=
                    format("{2}4 p{0} [[user(locn{0}){1}]];\n", i, (flat >> i) & 1 ? ", flat" : "",
                           halfRows & (1u << i) ? "half" : "float");
            }
        }
        return signature + "};\n" + early +
               "fragment Colors guest_fragment(Raster in [[stage_in]],bool front "
               "[[front_facing]]" +
               (quadLane ? ",uint lane [[thread_index_in_quadgroup]]" : "") + resources() +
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
        HeapRoles{}.infer(values, roots, [&](Binding b, bool sampler) {
            pointers[b.value] = {sampler ? Descriptor::samplerHeap : Descriptor::resourceHeap, 0};
        });
        for (auto& param : roots) {
            for (auto& b : values.inputs) {
                rootAddress(param, b);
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
        loopCounters();
        emitBlocks();
        if (!result.loopBindings.empty() &&
            result.buffers.size() + result.loopBindings.size() > 28) {
            throw Error("fragment binding collision");
        }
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
    bool atomicCounters = false;
    bool needsCounters() const {
        for (auto& block : values.bodies) {
            for (auto& op : block.operations) {
                auto n = op.machine.name();
                if (n == "ds_append" || n == "ds_consume") {
                    return true;
                }
            }
        }
        return false;
    }
    void exchangePoint() {
        if (scheduled) {
            pause(false);
        } else {
            synchronize();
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
        lines += format("broadcasts[wave]=at<{}u?atomic_fetch_{}_explicit(lds+at,{},memory_order_"
                        "relaxed):0u;}}}}\n",
                        (sharedBytes() + 3) / 4, consume ? "sub" : "add", count);
        exchangePoint();
        store(f.dst, "broadcasts[wave]");
        exchangePoint();
    }
    void sharedElement(const DataShare& f, bool load, unsigned element, unsigned words,
                       unsigned offset) {
        for (unsigned k = 0; k < words; ++k) {
            // The address can alias a destination VGPR. Its original value is
            // common to all dwords, including the second element of a pair.
            lines += format("{{uint addr=base+{}u;bool valid=(addr>>2u)<{}u;", offset + 4 * k,
                            (sharedBytes() + 3) / 4);
            if (load) {
                auto read = atomicCounters
                                ? "atomic_load_explicit(lds+(addr>>2),memory_order_relaxed)"
                                : "lds[addr>>2]";
                store(f.dst, format("valid?{}:0u", read), element * words + k);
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
        if (n == "ds_append" || n == "ds_consume") {
            return counter(f, n == "ds_consume");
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
            throw Error(string(n));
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
    void singleLane(const VectorAlu& f, bool write) {
        auto lane = format("({}&(waveSize-1u))", operand(f.src[1]));
        // Unlike ordinary VALU writes this updates the selected lane even
        // when it is outside EXEC (a common use is spilling an SGPR).
        if (write) {
            lines +=
                format("if(tid%waveSize=={}){}={};\n", lane, operand(f.dst), operand(f.src[0]));
            return;
        }
        lines += format("if(tid%waveSize=={})broadcasts[wave]={};\n", lane, operand(f.src[0]));
        exchangePoint();
        store(f.dst, "broadcasts[wave]");
        exchangePoint();
    }
    void emitVector(const Operation& op, const VectorAlu& f, Name n) {
        if (wideShift(n)) {
            return split64(f.dst, shift64(n, f, [](Operand a) { return operand(a); }));
        }
        if (n == "v_readlane_b32" || n == "v_writelane_b32") {
            return singleLane(f, n == "v_writelane_b32");
        }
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
    void scalarCompare(Name n, const ScalarAlu& f, string x, string y) {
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
        auto expression = scalarBits(n, x, y, [&] { return operand(f.dst); });
        if (!expression.empty()) {
            lines += format("{{uint changed={};", expression);
            store(f.dst, "changed");
            if (n.starts_with("s_bcnt")) {
                lines += "scc=changed!=0u;";
            }
            lines += "}\n";
            return;
        }
        if (scalarTest(n)) {
            return scalarCompare(n, f, x, y);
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
    void split64(Operand dst, const string& expr) {
        // Both input words must be captured before an overlapping write.
        lines += "{ulong pair=" + expr + ";\n";
        store(dst, "uint(pair)");
        store(dst, "uint(pair>>32u)", 1);
        lines += "}\n";
    }
    void scalarImmediate(Name n, const ScalarAlu& f) {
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
            d.index = std::move(ix.index);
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
        indexFromBuffer(op, f, idx);
        auto offset = f.soffset.value == 125 ? "0u" : operand(f.soffset);
        for (unsigned k = 0; k < f.data.words; k++) {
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
    static string computeAddress(unsigned kind, const ImageAccess& f, bool gather, bool sample) {
        if (gather) {
            return {};
        }
        if (kind == ImageBinding::cube || kind == ImageBinding::cubeArray) {
            if (!sample) {
                throw Error("non-sampled cube");
            }
            return cubeCoords(kind, [&](unsigned i) { return component(f, i, true); });
        }
        return coordinates(f, sample);
    }
    string imageValue(const Operation& op, const ImageAccess& f, unsigned tex,
                      const string& coords) {
        auto n = op.machine.name();
        if (comparisonSample(n) && n != "image_sample_c") {
            return compareDepth(op, f, tex, sampler(result, literals, op, f.sampler),
                                result.images[tex].dimension,
                                [](Operand src) { return operand(src); });
        }
        if (n == "image_load") {
            return format("tex{}.read({})", tex, coords);
        }
        if (gathers(n)) {
            return gatherTexels(f, tex, sampler(result, literals, op, f.sampler), n.ends_with("_o"),
                                [](Operand src) { return operand(src); });
        }
        if ((n != "image_sample_lz" && n != "image_sample_l") || f.unorm) {
            throw Error(string(n));
        }
        auto samp = sampler(result, literals, op, f.sampler);
        auto lod = n == "image_sample_lz" ? "0.0f" : component(f, f.dim >= 3 ? 3 : f.dim + 1, true);
        return format("tex{}.sample(smp{},{},level({}))", tex, samp, coords, lod);
    }
    void emit(const Operation& op, const ImageAccess& f) {
        if (f.tfe || f.lwe || (f.dim > 3 && f.dim != 5)) {
            throw Error("image dimensions or format");
        }
        bool storePixels = op.machine.name() == "image_store";
        bool gather = gathers(op.machine.name());
        bool sample = gather || op.machine.name().starts_with("image_sample");
        auto kind = dimension(values, op, f);
        auto n = binding(result.images, {origin(op, f.resource), kind, storePixels, sample,
                                         comparisonSample(op.machine.name())});
        auto coords = computeAddress(kind, f, gather, sample);
        if (storePixels) {
            return writePixels(f, n, coords);
        }
        lines += format("if(active){{float4 pixel={};\n", imageValue(op, f, n, coords));
        imageResults(f, gather, "pixel", [&](unsigned k, const string& x) { store(f.data, x, k); });
        lines += "}\n";
    }
    void writePixels(const ImageAccess& f, unsigned n, const string& coords) {
        lines += "if(active){float4 pixel=0.0f;\n";
        unsigned next = 0;
        for (unsigned i = 0; i < 4; i++) {
            if (!(f.dmask & (1u << i))) {
                continue;
            }
            auto word = operand(f.data, f.d16 ? next / 2 : next);
            auto value =
                f.d16 ? format("float(as_type<half2>({})[{}])", word, next % 2) : real(word);
            lines += format("pixel[{}]={};\n", i, value);
            ++next;
        }
        lines += format("tex{}.write(pixel,{});}}\n", n, coords);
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
            auto kind = textureDeclaration(target);
            auto access = target.writable ? "write" : target.sampled ? "sample" : "read";
            signature += format(",{}<float,access::{}> tex{} [[texture({})]]", kind, access, i, i);
        }
        signature += samplerArguments(result);
        return signature + "){\n";
    }
    void indexRoot(const RootParameter& root) {
        for (auto& b : values.inputs) {
            if (root.type == 0 && b.reg >= root.user && b.reg - root.user < int(root.words)) {
                indices[b.value] = {b.reg};
            }
            if ((root.type == 5 || root.type == 6) && b.reg == root.user) {
                pointers[b.value] = {false, 0, 0, false, false, true};
                pointers[b.value].samplerHeap = root.type == 6;
            }
        }
    }
    void prepareRoots() {
        HeapRoles{}.infer(values, stage.roots, [&](Binding b, bool sampler) {
            pointers[b.value] = {false, 0, 0, false, false, true};
            pointers[b.value].samplerHeap = sampler;
        });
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
            if ((bytes + 3u) / 4 + waves * (scheduled ? 4u : 3u) > 8192) {
                throw Error("shared memory size");
            }
            atomicCounters = needsCounters();
            lines += format("threadgroup {} lds[{}];\n", atomicCounters ? "atomic_uint" : "uint",
                            (bytes + 3) / 4);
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
bool quadMaskEnabled() {
    static const bool enabled = [] {
        auto flag = std::getenv("BAREMETAL_SAMPLE_MASK");
        return flag && Name(flag) == "1";
    }();
    return enabled;
}
bool earlyDepthEnabled() {
    // The pinned profile and the library's default both set bit 1024.
    static const bool enabled = [] {
        auto value = std::getenv("BAREMETAL_SHADER_OPT");
        if (!value) {
            return true;
        }
        Name input = value;
        constexpr Name space = " \t\n\r";
        if (input.find_first_not_of(space) == Name::npos) {
            return false;
        }
        input.remove_prefix(input.find_first_not_of(space));
        input = input.substr(0, input.find_last_not_of(space) + 1);
        bool hex = input.starts_with("0x");
        uint32_t bits = 0;
        auto end = input.data() + input.size();
        auto [ptr, ec] = std::from_chars(input.data() + (hex ? 2 : 0), end, bits, hex ? 16 : 10);
        return ec == std::errc{} && ptr == end && (bits & 1024) != 0;
    }();
    return enabled;
}
MetalProgram computeProgram(const Program& stage, const RegisterValues& values) {
    return Compute(stage, values).run();
}
MetalProgram metalProgram(Program::Stage stage, const RegisterValues& values,
                          std::span<const RootParameter> roots, uint32_t pixelAddress,
                          std::span<const VertexAttribute> attributes,
                          std::span<const PixelInput> pixels, uint32_t depthControl,
                          bool enableEarlyDepth, bool quadMask) {
    if (stage != Program::vs && stage != Program::ps) {
        throw Error("unsupported Metal stage");
    }
    Emitter emit{stage, values, roots};
    emit.vertexInputs(attributes);
    emit.pixelLayout = pixels;
    if (stage == Program::ps) {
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
