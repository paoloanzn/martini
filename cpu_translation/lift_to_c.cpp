#include "cpu_translation/lift_to_c.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <ostream>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace martini::cpu {
namespace {
using std::format;
using std::string;
using std::string_view;
using Operand = ZydisDecodedOperand;
struct Unsupported {};
void require(bool ok) {
    if (!ok) {
        throw Unsupported{};
    }
}
string literal(uint64_t value) {
    return format("{}ULL", value);
}
int index(ZydisRegister reg) {
    const auto full = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg);
    require(full >= ZYDIS_REGISTER_RAX && full <= ZYDIS_REGISTER_R15);
    return full - ZYDIS_REGISTER_RAX;
}
string reg64(ZydisRegister reg) {
    return format("c->r[{}]", index(reg));
}
unsigned shift(ZydisRegister reg) {
    return reg >= ZYDIS_REGISTER_AH && reg <= ZYDIS_REGISTER_BH ? 8 : 0;
}
string imageAddress(uint32_t rva) {
    return format("((uint64_t)(uintptr_t)d->image+{}ULL)", rva);
}
string address(const Operand& arg, uint32_t next) {
    require(arg.type == ZYDIS_OPERAND_TYPE_MEMORY);
    const auto& m = arg.mem;
    require(m.segment != ZYDIS_REGISTER_FS);
    string result =
        m.segment == ZYDIS_REGISTER_GS && m.base != ZYDIS_REGISTER_RIP ? "c->gs" : "0ULL";
    if (m.base == ZYDIS_REGISTER_RIP) {
        result += "+" + imageAddress(next);
    } else if (m.base != ZYDIS_REGISTER_NONE) {
        result += "+" + reg64(m.base);
    }
    if (m.index != ZYDIS_REGISTER_NONE) {
        result += format("+{}*{}ULL", reg64(m.index), m.scale);
    }
    if (m.disp.has_displacement) {
        result += "+" + literal(m.disp.value);
    }
    return "(" + result + ")";
}
bool sharedMemory(const Operand& arg) {
    return arg.mem.base != ZYDIS_REGISTER_RSP && arg.mem.segment != ZYDIS_REGISTER_GS;
}
string read(const Operand& arg, uint32_t next) {
    require(arg.size <= 64 && arg.size > 0);
    switch (arg.type) {
    case ZYDIS_OPERAND_TYPE_REGISTER:
        return format("(uint{}_t)({}>>{})", arg.size, reg64(arg.reg.value), shift(arg.reg.value));
    case ZYDIS_OPERAND_TYPE_IMMEDIATE:
        return literal(arg.imm.value.u);
    case ZYDIS_OPERAND_TYPE_MEMORY:
        return format("{}({},{})", sharedMemory(arg) ? "guest_acquire" : "guest_load",
                      address(arg, next), arg.size);
    default:
        throw Unsupported{};
    }
}
string write(const Operand& arg, uint32_t next, string_view value) {
    require(arg.size <= 64 && arg.size > 0);
    if (arg.type == ZYDIS_OPERAND_TYPE_MEMORY) {
        return format("{}({},{},{});", sharedMemory(arg) ? "guest_release" : "guest_store",
                      address(arg, next), arg.size, value);
    }
    require(arg.type == ZYDIS_OPERAND_TYPE_REGISTER);
    auto reg = reg64(arg.reg.value);
    if (arg.size >= 32) {
        return format("{}=(uint{}_t)({});", reg, arg.size, value);
    }
    const auto offset = shift(arg.reg.value);
    return format("{0}=({0}&~(guest_mask({1})<<{2}))|((uint64_t)(uint{1}_t)({3})<<{2});", reg,
                  arg.size, offset, value);
}
string_view condition(string_view suffix) {
    static const std::unordered_map<string_view, string_view> conditions = {
        {"z", "(flags&GUEST_ZERO)"},
        {"nz", "!(flags&GUEST_ZERO)"},
        {"s", "(flags&GUEST_SIGN)"},
        {"ns", "!(flags&GUEST_SIGN)"},
        {"p", "(flags&GUEST_PARITY)"},
        {"np", "!(flags&GUEST_PARITY)"},
        {"o", "(flags&GUEST_OVERFLOW)"},
        {"no", "!(flags&GUEST_OVERFLOW)"},
        {"b", "(flags&GUEST_CARRY)"},
        {"nb", "!(flags&GUEST_CARRY)"},
        {"be", "(flags&(GUEST_CARRY|GUEST_ZERO))"},
        {"nbe", "!(flags&(GUEST_CARRY|GUEST_ZERO))"},
        {"l", "(!!(flags&GUEST_SIGN)!=!!(flags&GUEST_OVERFLOW))"},
        {"nl", "(!!(flags&GUEST_SIGN)==!!(flags&GUEST_OVERFLOW))"},
        {"le", "((flags&GUEST_ZERO)||(!!(flags&GUEST_SIGN)!=!!(flags&GUEST_OVERFLOW)))"},
        {"nle", "(!(flags&GUEST_ZERO)&&(!!(flags&GUEST_SIGN)==!!(flags&GUEST_OVERFLOW)))"}};
    auto it = conditions.find(suffix);
    require(it != conditions.end());
    return it->second;
}
bool isVector(const Operand& arg) {
    if (arg.type != ZYDIS_OPERAND_TYPE_REGISTER) {
        return false;
    }
    auto kind = ZydisRegisterGetClass(arg.reg.value);
    return kind == ZYDIS_REGCLASS_XMM || kind == ZYDIS_REGCLASS_YMM;
}
int laneIndex(const Operand& arg) {
    require(arg.type == ZYDIS_OPERAND_TYPE_REGISTER);
    const auto reg = arg.reg.value;
    if (reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15) {
        return reg - ZYDIS_REGISTER_XMM0;
    }
    require(reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15);
    return reg - ZYDIS_REGISTER_YMM0;
}
struct VectorEmitter {
    const Operand* args;
    unsigned n, next;
    string_view op;
    bool vex, wideLength;
    string source(unsigned i) const {
        const auto& arg = args[i];
        if (arg.type == ZYDIS_OPERAND_TYPE_MEMORY && arg.size > 64) {
            require(arg.size <= 256 && arg.size % 8 == 0);
            return format("vector_memory({},{})", address(arg, next), arg.size / 8);
        }
        if (!isVector(arg)) {
            return format("vector_word({})", read(arg, next));
        }
        return format("vector_read(c,{})", laneIndex(arg));
    }
    string dest(string expr) const {
        const auto& arg = args[0];
        require(arg.size <= 256);
        if (arg.type == ZYDIS_OPERAND_TYPE_MEMORY && arg.size > 64) {
            return format("vector_store({},{},{});", address(arg, next), arg.size / 8, expr);
        }
        if (!isVector(arg)) {
            return write(arg, next, expr + ".low.q[0]");
        }
        return format("vector_write(c,{},{},{},{});", laneIndex(arg), expr, arg.size / 8,
                      vex ? 1 : 0);
    }
    string halfMove() const {
        bool hi = op == "movhps" || op == "movhpd";
        if (args[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            return write(args[0], next, format("{}.low.q[{}]", source(1), hi ? 1 : 0));
        }
        return format("{{Pair256 v={};v.low.q[{}]={}.low.q[0];{}}}", source(n - 2), hi ? 1 : 0,
                      source(n - 1), dest("v"));
    }
    string moves() const {
        if (op != "movlhps" && op != "movhlps") {
            return moveData();
        }
        {
            auto low = op == "movlhps";
            return format("{{Pair256 v={};v.low.q[{}]={}.low.q[{}];{}}}", source(n - 2),
                          low ? 1 : 0, source(n - 1), low ? 0 : 1, dest("v"));
        }
    }
    string moveData() const {
        if (op == "movlps" || op == "movlpd" || op == "movhps" || op == "movhpd") {
            return halfMove();
        }
        if (op == "movss" || op == "movsd") {
            auto size = op == "movss" ? 4 : 8;
            if (n == 3) {
                return dest(format("vector_merge({},{},{})", source(1), source(2), size));
            }
            if (args[1].type == ZYDIS_OPERAND_TYPE_REGISTER &&
                args[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
                return dest(format("vector_merge({},{},{})", source(0), source(1), size));
            }
            return dest(source(1));
        }
        if (op == "movq" || op == "movd") {
            return dest(
                format("vector_merge(vector_word(0),{},{})", source(1), op == "movq" ? 8 : 4));
        }
        static const std::set<string_view> full = {"movaps",  "movups",  "movapd",  "movupd",
                                                   "movdqa",  "movdqu",  "movntps", "movntdq",
                                                   "movntpd", "movntdqa"};
        require(full.contains(op));
        return dest(source(1));
    }
    string math() const {
        const auto suffix = op.substr(op.size() - 2);
        require(suffix == "ps" || suffix == "pd" || suffix == "ss" || suffix == "sd");
        static const std::unordered_map<string_view, string_view> names = {
            {"add", "ADD"}, {"sub", "SUB"}, {"mul", "MUL"},  {"div", "DIV"},
            {"min", "MIN"}, {"max", "MAX"}, {"sqrt", "SQRT"}};
        auto it = names.find(op.substr(0, op.size() - 2));
        require(it != names.end());
        const int size = suffix.back() == 's' ? 4 : 8;
        return dest(format("vector_math({},{},VEC_{},{},{})", source(n - 2), source(n - 1),
                           it->second, size, suffix.front() == 's' ? size : args[0].size / 8));
    }
    struct Cast {
        string_view in, out;
        unsigned width;
    };
    string conversion() const {
        static const std::unordered_map<string_view, Cast> casts = {
            {"cvtdq2ps", {"I32", "F32", 32}},        {"cvtps2dq", {"F32", "I32", 32}},
            {"cvttps2dq", {"F32", "TRUNC_I32", 32}}, {"cvtph2ps", {"F16", "F32", 32}},
            {"cvtps2ph", {"F32", "F16", 32}},        {"cvtdq2pd", {"I32", "F64", 64}},
            {"cvtpd2dq", {"F64", "I32", 64}},        {"cvttpd2dq", {"F64", "TRUNC_I32", 64}},
            {"cvtps2pd", {"F32", "F64", 64}},        {"cvtpd2ps", {"F64", "F32", 64}}};
        if (auto it = casts.find(op); it != casts.end()) {
            auto [input, output, width] = it->second;
            if (output == "F16") {
                return dest(format("vector_halves({},{},{})", source(1), args[1].size / 32,
                                   args[2].imm.value.u));
            }
            auto count = std::max(args[0].size, args[1].size) / width;
            return dest(
                format("vector_convert({},VEC_{},VEC_{},{})", source(1), input, output, count));
        }
        return scalarCast();
    }
    string scalarCast() const {

        if (op == "cvttss2si" || op == "cvttsd2si" || op == "cvtss2si" || op == "cvtsd2si") {
            auto input = source(1) + (op.ends_with("ss2si") ? ".low.f[0]" : ".low.d[0]");
            if (!op.starts_with("cvtt")) {
                input = "__builtin_roundeven(" + input + ")";
            }
            return write(args[0], next, format("vector_truncate({},{})", input, args[0].size));
        }
        const bool single = op.ends_with("ss");
        string number;
        if (op == "cvtsi2ss" || op == "cvtsi2sd") {
            number = format("(int{}_t)({})", args[n - 1].size, read(args[n - 1], next));
        } else {
            require(op == "cvtss2sd" || op == "cvtsd2ss");
            number = source(n - 1) + (single ? ".low.d[0]" : ".low.f[0]");
        }
        return format("{{Pair256 v={};v.low.{}[0]=({})({});{}}}", source(n - 2), single ? "f" : "d",
                      single ? "float" : "double", number, dest("v"));
    }
    string fused() const {
        const unsigned width = op.back() == 's' ? 4 : 8;
        const auto count = op[op.size() - 2] == 's' ? width : args[0].size / 8;
        const auto order = op.substr(op.size() - 5, 3);
        const auto name = op.substr(0, op.size() - 5);
        static const std::unordered_map<string_view, unsigned> signModes = {
            {"fmadd", 0},  {"fmsub", 2},    {"fnmadd", 1},
            {"fnmsub", 3}, {"fmaddsub", 6}, {"fmsubadd", 4}};
        require(signModes.contains(name));
        const auto signs = signModes.at(name);
        const auto a = order == "231" ? 1 : 0, b = order == "213" ? 1 : 2,
                   c = order == "231"   ? 0
                       : order == "213" ? 2
                                        : 1;
        return dest(format("vector_fused({},{},{},{},{},{},{})", source(0), source(a), source(b),
                           source(c), width, count, signs));
    }
    string permute() const {
        static const std::unordered_map<string_view, int> widths = {
            {"punpcklbw", 1}, {"punpckhbw", 1}, {"punpcklwd", 2},  {"punpckhwd", 2},
            {"punpckldq", 4}, {"punpckhdq", 4}, {"punpcklqdq", 8}, {"punpckhqdq", 8},
            {"unpcklps", 4},  {"unpckhps", 4},  {"unpcklpd", 8},   {"unpckhpd", 8}};
        if (auto it = widths.find(op); it != widths.end()) {
            return dest(format("vector_unpack({},{},{},{})", source(n - 2), source(n - 1),
                               it->second, op.contains('h') ? 1 : 0));
        }
        return packedComparisons();
    }
    string packedComparisons() const {
        static const std::unordered_map<char, int> bytes = {{'b', 1}, {'w', 2}, {'d', 4}, {'q', 8}};
        if (op.starts_with("pbroadcast")) {
            return dest(format("vector_broadcast({},{})", source(1), bytes.at(op.back())));
        }
        if (op.starts_with("psign") || op.starts_with("pcmpgt")) {
            return dest(format("vector_signed({},{},{},{})", source(n - 2), source(n - 1),
                               bytes.at(op.back()), op.starts_with("pcmpgt") ? 1 : 0));
        }
        if (op.starts_with("pcmpeq")) {
            return dest(format("vector_equal({},{},{})", source(n - 2), source(n - 1),
                               bytes.at(op.back())));
        }
        if (op == "insertps") {
            return dest(format("vector_insert({},{},{})", source(n - 3), source(n - 2),
                               args[n - 1].imm.value.u));
        }
        if (op == "blendps" || op == "blendpd" || op == "pblendw" || op == "pblendd") {
            const int size = op == "blendpd" ? 8 : op == "pblendw" ? 2 : 4;
            return dest(format("vector_blend({},{},{},{})", source(n - 3), source(n - 2), size,
                               args[n - 1].imm.value.u));
        }
        return math();
    }
    string blendAndRound() const {
        if (op == "dpps" || op == "dppd") {
            return dest(format("vector_dot({},{},{},{})", source(n - 3), source(n - 2),
                               args[n - 1].imm.value.u, op == "dppd" ? 8 : 4));
        }
        if (op == "shufpd") {
            return dest(format("vector_shuffle_double({},{},{})", source(n - 3), source(n - 2),
                               args[n - 1].imm.value.u));
        }
        if (op.starts_with("round")) {
            auto width = op.back() == 's' ? 4 : 8;
            return dest(format("vector_round({},{},{},{},{})", source(n - 3), source(n - 2), width,
                               op[5] == 's' ? width : args[0].size / 8, args[n - 1].imm.value.u));
        }
        if (op == "extractps") {
            return write(args[0], next,
                         format("(uint32_t)({}.low.q[{}]>>{})", source(1),
                                args[2].imm.value.u >> 1 & 1, (args[2].imm.value.u & 1) * 32));
        }
        return compute();
    }
    string floatingComparison() const {
        const auto size = op.back() == 's' ? 4 : 8;
        // Legacy SSE only decodes the first eight comparison predicates.
        const auto predicate = args[n - 1].imm.value.u & (vex ? 31 : 7);
        return dest(format("vector_test({},{},{},{},{})", source(n - 3), source(n - 2), predicate,
                           size, op[3] == 's' ? size : args[0].size / 8));
    }
    string compute() const {
        if (op.starts_with("fm") || op.starts_with("fnm")) {
            return fused();
        }
        if (op == "cmpps" || op == "cmppd" || op == "cmpss" || op == "cmpsd") {
            return floatingComparison();
        }
        if (op == "haddps" || op == "haddpd" || op == "hsubps" || op == "hsubpd") {
            return dest(format("vector_horizontal({},{},{},{})", source(n - 2), source(n - 1),
                               op.back() == 's' ? 4 : 8, op.starts_with("hsub") ? 1 : 0));
        }
        return permute();
    }
    string packed() const {
        static const std::unordered_map<char, int> widths = {
            {'b', 1}, {'w', 2}, {'d', 4}, {'q', 8}};
        if (op.starts_with("pmovsx") || op.starts_with("pmovzx")) {
            require(op.size() == 8 && widths.contains(op[6]) && widths.contains(op[7]));
            return dest(format("vector_widen({},{},{},{})", source(1), widths.at(op[6]),
                               widths.at(op[7]), op[4] == 's' ? 1 : 0));
        }
        return laneOperations();
    }
    string laneOperations() const {
        static const std::unordered_map<char, int> widths = {
            {'b', 1}, {'w', 2}, {'d', 4}, {'q', 8}};
        if (op.starts_with("pextr")) {
            return write(args[0], next,
                         format("vector_get({},{},{})", source(1), widths.at(op.back()),
                                args[2].imm.value.u));
        }
        if (op.starts_with("pinsr")) {
            return dest(format("vector_put({},{},{},{})", source(n - 3), read(args[n - 2], next),
                               widths.at(op.back()), args[n - 1].imm.value.u));
        }
        if (op.size() == 5 && (op.starts_with("padd") || op.starts_with("psub"))) {
            return dest(format("vector_modular({},{},{},{})", source(n - 2), source(n - 1),
                               widths.at(op.back()), op.starts_with("psub") ? 1 : 0));
        }
        if (op == "packssdw" || op == "packsswb" || op == "packusdw" || op == "packuswb") {
            return dest(format("vector_pack({},{},{},{})", source(n - 2), source(n - 1),
                               widths.at(op.back()), op[4] == 'u' ? 1 : 0));
        }
        return lanePermutation();
    }
    string lanePermutation() const {
        if (op == "inserti128" || op == "insertf128") {
            return format("{{Pair256 v={};v.{}={}.low;{}}}", source(1),
                          args[3].imm.value.u & 1 ? "high" : "low", source(2), dest("v"));
        }
        if (op == "extracti128" || op == "extractf128") {
            return format("{{Pair256 v={};v.low=v.{};{}}}", source(1),
                          args[2].imm.value.u & 1 ? "high" : "low", dest("v"));
        }
        return permuteFloat();
    }
    string permuteFloat() const {
        if (op == "permilps" || op == "permilpd") {
            const bool single = op == "permilps";
            if (args[2].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
                return dest(format("{}({},{},{})",
                                   single ? "vector_shuffle" : "vector_shuffle_double", source(1),
                                   source(1), args[2].imm.value.u));
            }
            return dest(format("vector_reorder({},{},{})", source(1), source(2), single ? 4 : 8));
        }
        return masks();
    }
    string masks() const {
        if (op == "pmovmskb" || op == "movmskps" || op == "movmskpd") {
            const int size = op == "pmovmskb" ? 1 : op == "movmskps" ? 4 : 8;
            return write(args[0], next,
                         format("vector_signs({},{},{})", source(1), size, args[1].size / 8));
        }
        if (op == "ptest" || op == "testps" || op == "testpd") {
            const int size = op == "ptest" ? 0 : op == "testps" ? 4 : 8;
            return format("flags=vector_flags({},{},{},{});", source(0), source(1), size,
                          args[0].size / 8);
        }
        return morePacked();
    }
    string morePacked() const {
        if (op == "blendvps" || op == "blendvpd" || op == "pblendvb") {
            const int size = op == "pblendvb" ? 1 : op == "blendvps" ? 4 : 8;
            const auto mask = vex ? source(3) : "vector_read(c,0)";
            return dest(format("vector_select({},{},{},{})", source(vex ? 1 : 0),
                               source(vex ? 2 : 1), mask, size));
        }
        return duplicateOrReciprocal();
    }
    string duplicateOrReciprocal() const {
        if (op == "movshdup" || op == "movsldup" || op == "movddup") {
            auto control = op == "movshdup" ? 245 : op == "movsldup" ? 160 : 68;
            return dest(format("vector_shuffle({0},{0},{1})", source(1), control));
        }
        if (op == "rsqrtps" || op == "rsqrtss" || op == "rcpps" || op == "rcpss") {
            return dest(format("vector_reciprocal({},{},{},{})", source(n - 2), source(n - 1),
                               op.ends_with("ss") ? 4 : args[0].size / 8,
                               op.starts_with("rsqrt") ? 1 : 0));
        }
        return packedShift();
    }
    string packedShift() const {
        if (op.size() == 5 &&
            (op.starts_with("psra") || op.starts_with("psrl") || op.starts_with("psll"))) {
            auto width = op.back() == 'w' ? 2 : op.back() == 'd' ? 4 : 8;
            auto count = args[n - 1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE
                             ? format("{}", args[n - 1].imm.value.u)
                             : source(n - 1) + ".low.q[0]";
            return dest(format("vector_shift({},{},{},{},{})", source(n - 2), count, width,
                               op[2] == 'l' ? 1 : 0, op[3] == 'a' ? 1 : 0));
        }
        return packedShuffle();
    }
    string packedShuffle() const {
        if (op == "pshufb") {
            return dest(format("vector_shuffle_bytes({},{})", source(n - 2), source(n - 1)));
        }
        if (op == "pshufhw" || op == "pshuflw") {
            return dest(format("vector_shuffle_words({},{},{})", source(1), args[2].imm.value.u,
                               op == "pshufhw" ? 8 : 0));
        }
        if (op == "permpd" || op == "permq") {
            require(args[2].type == ZYDIS_OPERAND_TYPE_IMMEDIATE);
            return dest(format("vector_permute64({},{})", source(1), args[2].imm.value.u));
        }
        if (op == "broadcastf128" || op == "broadcasti128") {
            return dest(format("vector_broadcast({},16)", source(1)));
        }
        return maskedLanes();
    }
    string maskedLanes() const {
        if (op == "pmaskmovd" || op == "pmaskmovq" || op == "maskmovps" || op == "maskmovpd") {
            const unsigned width = (op == "pmaskmovd" || op == "maskmovps") ? 4 : 8;
            const auto bytes = args[1].size / 8;
            if (args[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
                return format("vector_mask_store({},{},{},{},{});", address(args[0], next),
                              source(1), source(2), bytes, width);
            }
            require(args[2].type == ZYDIS_OPERAND_TYPE_MEMORY);
            return dest(format("vector_mask_load({},{},{},{})", address(args[2], next), source(1),
                               bytes, width));
        }
        return packedMinMax();
    }
    string packedMinMax() const {
        if (op.size() == 6 && (op.starts_with("pmin") || op.starts_with("pmax"))) {
            const unsigned width = op.back() == 'b' ? 1 : op.back() == 'w' ? 2 : 4;
            return dest(format("vector_extreme({},{},{},{},{})", source(n - 2), source(n - 1),
                               width, op[2] == 'a' ? 1 : 0, op[4] == 'u' ? 1 : 0));
        }
        return variableShift();
    }
    string variableShift() const {
        if (op == "psrlvd" || op == "psrlvq" || op == "psllvd" || op == "psllvq" ||
            op == "psravd") {
            return dest(format("vector_shift_each({},{},{},{},{})", source(1), source(2),
                               op.back() == 'q' ? 8 : 4, op[2] == 'l' ? 1 : 0,
                               op[3] == 'a' ? 1 : 0));
        }
        return fullPermutation();
    }
    string fullPermutation() const {
        if (op == "permd" || op == "permps") {
            return dest(format("vector_permute32({},{})", source(1), source(2)));
        }
        if (op == "perm2f128" || op == "perm2i128") {
            return dest(format("vector_permute_halves({},{},{})", source(1), source(2),
                               args[3].imm.value.u));
        }
        if (op == "pslldq" || op == "psrldq") {
            return dest(format("vector_shift_bytes({},{},{})", source(n - 2),
                               args[n - 1].imm.value.u, op == "pslldq" ? 1 : 0));
        }
        return integerProducts();
    }
    string integerProducts() const {
        if (op == "pavgb" || op == "pavgw") {
            return dest(format("vector_average({},{},{})", source(n - 2), source(n - 1),
                               op.back() == 'b' ? 1 : 2));
        }
        if (op == "pmaddubsw") {
            return dest(format("vector_madd_bytes({},{})", source(n - 2), source(n - 1)));
        }
        if (op == "psadbw") {
            return dest(format("vector_sad({},{})", source(n - 2), source(n - 1)));
        }
        return lowProducts();
    }
    string lowProducts() const {
        if (op == "pmullw" || op == "pmulld") {
            return dest(format("vector_multiply_low({},{},{})", source(n - 2), source(n - 1),
                               op.back() == 'd' ? 4 : 2));
        }
        if (op == "phaddd" || op == "phaddw" || op == "phsubd" || op == "phsubw" ||
            op == "phaddsw" || op == "phsubsw") {
            return dest(format("vector_horizontal_int({},{},{},{},{})", source(n - 2),
                               source(n - 1), op.back() == 'd' ? 4 : 2, op[2] == 's' ? 1 : 0,
                               op.ends_with("sw") ? 1 : 0));
        }
        return wideProduct();
    }
    string wideProduct() const {
        if (op == "pmaddwd") {
            return dest(format("vector_madd_words({},{})", source(n - 2), source(n - 1)));
        }
        if (op == "pmuldq" || op == "pmuludq") {
            return dest(format("vector_multiply_even({},{},{})", source(n - 2), source(n - 1),
                               op == "pmuldq" ? 1 : 0));
        }
        if (op == "palignr") {
            return dest(format("vector_align({},{},{})", source(n - 3), source(n - 2),
                               args[n - 1].imm.value.u));
        }
        if (op == "pabsb" || op == "pabsw" || op == "pabsd") {
            return dest(format("vector_abs({},{})", source(1),
                               op.back() == 'b'   ? 1
                               : op.back() == 'w' ? 2
                                                  : 4));
        }
        return alternating();
    }
    string alternating() const {
        if (op == "addsubps" || op == "addsubpd") {
            return dest(format("vector_addsub({},{},{})", source(n - 2), source(n - 1),
                               op == "addsubps" ? 4 : 8));
        }
        if (op == "insertq") {
            auto length = n == 4 ? format("{}", args[2].imm.value.u) : source(1) + ".low.bytes[8]";
            auto offset = n == 4 ? format("{}", args[3].imm.value.u) : source(1) + ".low.bytes[9]";
            return dest(
                format("vector_insertq({},{},{},{})", source(0), source(1), length, offset));
        }
        if (op == "extrq") {
            auto length = n == 3 ? format("{}", args[1].imm.value.u) : source(1) + ".low.bytes[0]";
            auto offset = n == 3 ? format("{}", args[2].imm.value.u) : source(1) + ".low.bytes[1]";
            return dest(format("vector_extractq({},{},{})", source(0), length, offset));
        }
        return roundOperations();
    }
    string roundOperations() const {
        if (op == "aesenc" || op == "aesenclast" || op == "aesdec" || op == "aesdeclast") {
            return dest(format("vector_round_key({},{},{},{})", source(n - 2), source(n - 1),
                               op.starts_with("aesd") ? 1 : 0, op.ends_with("last") ? 1 : 0));
        }
        if (op == "aesimc") {
            return format("{{Pair256 v={{0}};v.low=guest_inverse_columns({}.low);{}}}", source(1),
                          dest("v"));
        }
        if (op == "aeskeygenassist") {
            return format("{{Pair256 v={{0}};v.low=guest_key_step({}.low,{});{}}}", source(1),
                          args[2].imm.value.u, dest("v"));
        }
        return saturation();
    }
    string saturation() const {
        if (op == "pmulhrsw") {
            return dest(format("vector_rounded_product({},{})", source(n - 2), source(n - 1)));
        }
        if (op == "phminposuw") {
            return dest(format("vector_min_index({})", source(1)));
        }
        if (op == "pmulhuw" || op == "pmulhw") {
            return dest(format("vector_multiply_high({},{},{})", source(n - 2), source(n - 1),
                               op == "pmulhw" ? 1 : 0));
        }
        if (op.starts_with("paddus") || op.starts_with("psubus") || op.starts_with("padds") ||
            op.starts_with("psubs")) {
            return dest(format("vector_saturate({},{},{},{},{})", source(n - 2), source(n - 1),
                               op.back() == 'b' ? 1 : 2, op[1] == 's' ? 1 : 0,
                               op[4] == 'u' ? 1 : 0));
        }
        if (op == "pclmulqdq") {
            return dest(format("vector_polynomial({},{},{})", source(n - 3), source(n - 2),
                               args[n - 1].imm.value.u));
        }
        return floating();
    }
    string floating() const {
        if (op.starts_with("cvt")) {
            return conversion();
        }
        if (op == "ucomiss" || op == "ucomisd" || op == "comiss" || op == "comisd") {
            return format("flags=vector_compare({}.low.{}[0],{}.low.{}[0]);", source(0),
                          op.back() == 's' ? "f" : "d", source(1), op.back() == 's' ? "f" : "d");
        }
        return blendAndRound();
    }
    string emit() const {
        if (op == "zeroall") {
            return "memset(c->x,0,sizeof(c->x));memset(c->high,0,sizeof(c->high));";
        }
        if (op == "lddqu") {
            return dest(source(1));
        }
        if (op == "pcmpistri" || op == "pcmpestri" || op == "pcmpistrm" || op == "pcmpestrm") {
            return format("flags=guest_compare_strings(c,{}.low,{}.low,{},{},{},{});", source(0),
                          source(1), args[2].imm.value.u, op[4] == 'e' ? 1 : 0, wideLength ? 1 : 0,
                          op.back() == 'm' ? 1 : 0);
        }
        return vectorOperation();
    }
    string vectorOperation() const {
        static const std::unordered_map<string_view, string_view> ops = {
            {"xorps", "XOR"},  {"xorpd", "XOR"}, {"pxor", "XOR"},    {"andps", "AND"},
            {"andpd", "AND"},  {"pand", "AND"},  {"andnps", "ANDN"}, {"andnpd", "ANDN"},
            {"pandn", "ANDN"}, {"orps", "OR"},   {"orpd", "OR"},     {"por", "OR"}};
        if (op == "zeroupper") {
            return "memset(c->high,0,sizeof(c->high));";
        }
        require(n >= 2);
        if (op.starts_with("mov") && !op.starts_with("movmsk") && !op.ends_with("dup")) {
            return moves();
        }
        if (auto it = ops.find(op); it != ops.end()) {
            return dest(
                format("vector_logic({},{},VEC_{})", source(n - 2), source(n - 1), it->second));
        }
        if (op == "broadcastss" || op == "broadcastsd") {
            return dest(format("vector_broadcast({},{})", source(1), op == "broadcastss" ? 4 : 8));
        }
        if (op == "shufps" || op == "pshufd") {
            return dest(format("vector_shuffle({},{},{})", source(op == "pshufd" ? 1 : n - 3),
                               source(n - 2), args[n - 1].imm.value.u));
        }
        return packed();
    }
};
// Keep the static fn_<rva> entry expected by both the C unit and the split
// builder. Only linked bodies use external linkage, so a call can declare
// exactly the one callee it needs in the current translation unit.
string directTransfer(uint32_t rva, bool tail) {
    auto call = format("run_{}(d,guest)", rva);
    auto transfer =
        tail ? "/*exit*/return " + call + ";" : "/*call*/if(" + call + ")return -1;/*reload*/";
    return format("{{int run_{}(GuestDispatch*,GuestCpu*);{}}}", rva, transfer);
}
bool functionStart(std::span<const xbox::Function> functions, uint32_t pc) {
    auto it = std::ranges::lower_bound(functions, pc, {}, &xbox::Function::begin);
    return it != functions.end() && it->begin == pc && !it->parent;
}
struct Emitter {
    const Instruction& ins;
    const Operand* args;
    uint32_t pc, next;
    std::span<const Fragment> parts;
    std::span<const xbox::Function> linked;
    bool& indirect;
    std::set<uint32_t>& targets;
    string_view mnemonic;
    string value(int i) const {
        return read(args[i], next);
    }
    string store(string_view v) const {
        return write(args[0], next, v);
    }
    string move() const {
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_MOV:
        case ZYDIS_MNEMONIC_MOVNTI:
        case ZYDIS_MNEMONIC_MOVZX:
            return store(value(1));
        case ZYDIS_MNEMONIC_MOVSX:
        case ZYDIS_MNEMONIC_MOVSXD:
            return store(format("guest_extend({},{})", value(1), args[1].size));
        case ZYDIS_MNEMONIC_LEA:
            return store(address(args[1], next));
        case ZYDIS_MNEMONIC_XCHG:
            require(args[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
                    args[1].type == ZYDIS_OPERAND_TYPE_REGISTER);
            return "a=" + value(0) + ";" + store(value(1)) + write(args[1], next, "a");
        default:
            throw Unsupported{};
        }
    }
    string binary(string_view op, bool keep = true) const {
        const auto size = args[0].size;
        const bool unary = ins.op.operand_count_visible == 1;
        const bool negate = ins.op.mnemonic == ZYDIS_MNEMONIC_NEG;
        const auto a = negate ? "0ULL" : value(0);
        const auto b = negate ? value(0) : unary ? "1ULL" : value(1);
        auto code = format("a={}; b={}; r=a{}b;", a, b, op);
        if (op == "+" || op == "-") {
            auto flags = format("guest_arithmetic(a,b,r,{},{})", size, op == "-" ? 1 : 0);
            if (unary && !negate) {
                flags = "((flags&GUEST_CARRY)|(" + flags + "&~GUEST_CARRY))";
            }
            code += "flags=" + flags + ";";
        } else {
            code += format("flags=guest_logic(r,{});", size);
        }
        if (keep) {
            code += store("r");
        }
        return code;
    }
    string branch() {
        const auto dest = ins.target(pc);
        if (args[0].type != ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            if (args[0].type == ZYDIS_OPERAND_TYPE_REGISTER ||
                args[0].mem.index != ZYDIS_REGISTER_NONE) {
                indirect = true;
                return format("a={};", value(0));
            }
            return format("return d->call(d,c,{});", value(0));
        }
        string jump;
        if (std::ranges::any_of(parts, [&](const Fragment& f) { return f.contains(dest); })) {
            targets.insert(dest);
            jump = format("goto pc_{};", dest);
        } else if (functionStart(linked, dest)) {
            jump = directTransfer(dest, true);
        } else {
            jump = format("return d->call(d,c,{});", imageAddress(dest));
        }
        if (mnemonic == "jmp") {
            return jump;
        }
        return format("if({}){{{}}}", condition(mnemonic.substr(1)), jump);
    }
    string call() const {
        auto push = format("c->r[4]-=8;guest_store(c->r[4],64,{});", imageAddress(next));
        bool direct = args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE;
        if (direct && functionStart(linked, ins.target(pc))) {
            return push + directTransfer(ins.target(pc), false);
        }
        auto target = direct ? imageAddress(ins.target(pc)) : value(0);
        return "a=" + target + ";" + push + "/*call*/if(d->call(d,guest,a))return -1;/*reload*/";
    }
    string arithmetic() const {
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_ADD:
        case ZYDIS_MNEMONIC_INC:
            return binary("+");
        case ZYDIS_MNEMONIC_SUB:
        case ZYDIS_MNEMONIC_DEC:
        case ZYDIS_MNEMONIC_NEG:
            return binary("-");
        case ZYDIS_MNEMONIC_CMP:
            return binary("-", false);
        case ZYDIS_MNEMONIC_TEST:
            return binary("&", false);
        case ZYDIS_MNEMONIC_AND:
            return binary("&");
        case ZYDIS_MNEMONIC_OR:
            return binary("|");
        case ZYDIS_MNEMONIC_XOR:
            return binary("^");
        case ZYDIS_MNEMONIC_NOT:
            return store("~(" + value(0) + ")");
        case ZYDIS_MNEMONIC_IMUL: {
            const auto n = ins.op.operand_count_visible;
            require(n == 2 || n == 3);
            return format("a={};b={};r=a*b;flags=guest_multiply_flags(a,b,{});", value(n - 2),
                          value(n - 1), args[0].size) +
                   store("r");
        }
        default:
            throw Unsupported{};
        }
    }
    string special() const {
        if (mnemonic.starts_with("cmov")) {
            // The pinned lift selects before writing. A false 32-bit CMOV still
            // clears the upper destination, without touching an unselected address.
            return store(
                format("({}) ? ({}) : ({})", condition(mnemonic.substr(4)), value(1), value(0)));
        }
        if (mnemonic.starts_with("set")) {
            return store(format("!!({})", condition(mnemonic.substr(3))));
        }
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_ROL:
        case ZYDIS_MNEMONIC_ROR:
        case ZYDIS_MNEMONIC_ADC:
        case ZYDIS_MNEMONIC_SBB:
            return carryOrRotate();
        case ZYDIS_MNEMONIC_CDQE:
            return "c->r[0]=guest_extend(c->r[0],32);";
        case ZYDIS_MNEMONIC_CDQ:
            return "c->r[2]=(uint32_t)(0U-((c->r[0]>>31)&1));";
        case ZYDIS_MNEMONIC_CQO:
            return "c->r[2]=0ULL-(c->r[0]>>63);";
        case ZYDIS_MNEMONIC_SHL:
        case ZYDIS_MNEMONIC_SHR:
        case ZYDIS_MNEMONIC_SAR:
            return format("a={};b={};r=guest_shift(a,b,{},{},&flags);", value(0), value(1),
                          args[0].size,
                          mnemonic == "shl"   ? 0
                          : mnemonic == "shr" ? 1
                                              : 2) +
                   store("r");
        default:
            return arithmetic();
        }
    }
    string bitInstructions() const {
        const auto bits = args[0].size;
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_TZCNT:
        case ZYDIS_MNEMONIC_LZCNT:
            return store(format("guest_count({},{},{},&flags)", value(1), bits,
                                mnemonic == "lzcnt" ? 1 : 0));
        case ZYDIS_MNEMONIC_BZHI:
            return store(format("guest_zero_high({},{},{},&flags)", value(1), value(2), bits));
        case ZYDIS_MNEMONIC_MULX:
            return format(
                "{{unsigned __int128 full=(unsigned __int128)(uint{}_t)c->r[2]*({});{}{}}}", bits,
                value(2), write(args[1], next, "(uint64_t)full"),
                store(format("(uint64_t)(full>>{})", bits)));
        case ZYDIS_MNEMONIC_BTS:
        case ZYDIS_MNEMONIC_BTR:
        case ZYDIS_MNEMONIC_BTC:
            return bitOperation(false);
        default:
            return lowBits();
        }
    }
    string bitOperation(bool locked) const {
        const auto bits = args[0].size;
        const auto mode = mnemonic == "bt" ? 0 : mnemonic == "bts" ? 1 : mnemonic == "btr" ? 2 : 3;
        if (args[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            require(!locked);
            auto expr = format("guest_bit({},{},{},{},&flags)", value(0), value(1), bits, mode);
            return mode ? store(expr) : "(void)" + expr + ";";
        }
        auto code = format("a={};b={};", address(args[0], next), value(1));
        if (args[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            // Negative register indices address earlier words. Immediate indices wrap in place.
            code += format("a+=(uint64_t)(((int64_t)guest_extend(b,{0})&-{0}LL)/8);", bits);
        }
        code += "if(!a)return -5;";
        if (locked) {
            return code + atomicBit(mode, bits);
        }
        code += format("r=guest_bit(guest_acquire(a,{0}),b,{0},{1},&flags);", bits, mode);
        if (mode) {
            code += format("guest_release(a,{},r);", bits);
        }
        return code;
    }
    static string atomicBit(unsigned mode, unsigned bits) {
        auto op = mode == 1 ? "or" : mode == 2 ? "and" : "xor";
        return format("r=1ULL<<(b&{});b=__atomic_fetch_{}((uint{}_t*)a,(uint{}_t)({}r),__ATOMIC_"
                      "SEQ_CST);flags=(flags&~GUEST_CARRY)|((r&b)!=0);",
                      bits - 1, op, bits, bits, mode == 2 ? "~" : "");
    }
    string lowBits() const {
        if (mnemonic == "blsr" || mnemonic == "blsmsk" || mnemonic == "blsi") {
            return store(format("guest_low_bit({},{},{},&flags)", value(1), args[0].size,
                                mnemonic == "blsr"   ? 0
                                : mnemonic == "blsi" ? 2
                                                     : 1));
        }
        if (mnemonic == "rorx") {
            return store(format("guest_rorx({},{},{})", value(1), args[0].size, value(2)));
        }
        return endianAndCount();
    }
    string endianAndCount() const {
        if (mnemonic == "movbe") {
            return store(format("__builtin_bswap{}({})", args[0].size, value(1)));
        }
        if (mnemonic == "popcnt") {
            return "a=" + value(1) + ";flags=a?0:GUEST_ZERO;" + store("__builtin_popcountll(a)");
        }
        if (mnemonic == "cwde") {
            return "c->r[0]=(uint32_t)(int32_t)(int16_t)c->r[0];";
        }
        if (mnemonic == "cbw") {
            return accumulator(16, "(int8_t)c->r[0]");
        }
        if (mnemonic == "cwd") {
            return "c->r[2]=(c->r[2]&~65535ULL)|((c->r[0]&32768)?65535:0);";
        }
        return doubleWidth();
    }
    string doubleWidth() const {
        if (mnemonic == "bswap") {
            return store(format("__builtin_bswap{}({})", args[0].size, value(0)));
        }
        if (mnemonic == "shld" || mnemonic == "shrd") {
            return store(format("guest_double_shift({},{},{},{},{},&flags)", value(0), value(1),
                                value(2), args[0].size, mnemonic == "shld" ? 1 : 0));
        }
        if (mnemonic == "adcx" || mnemonic == "adox") {
            return store(format("guest_adcx({},{},{},{},&flags)", value(0), value(1), args[0].size,
                                mnemonic == "adcx" ? "GUEST_CARRY" : "GUEST_OVERFLOW"));
        }
        if (mnemonic == "mfence" || mnemonic == "lfence" || mnemonic == "sfence") {
            return "__atomic_thread_fence(__ATOMIC_SEQ_CST);";
        }
        if (mnemonic.starts_with("prefetch")) {
            return ";";
        }
        return bitPacking();
    }
    string bitPacking() const {
        if (mnemonic == "pext" || mnemonic == "pdep") {
            return store(format("guest_scatter_bits({},{},{})", value(1), value(2),
                                mnemonic == "pdep" ? 1 : 0));
        }
        if (mnemonic == "bsf" || mnemonic == "bsr") {
            return format(
                "a={};flags=a?0:GUEST_ZERO;if(a){{{}}}", value(1),
                store(mnemonic == "bsr" ? "63-__builtin_clzll(a)" : "__builtin_ctzll(a)"));
        }
        if (mnemonic == "clwb" || mnemonic == "clflush" || mnemonic == "clflushopt") {
            return "__atomic_thread_fence(__ATOMIC_SEQ_CST);";
        }
        return systemOperation();
    }
    string stringStep(string_view kind) const {
        const auto bits = ins.op.operand_width;
        auto source = format("guest_load(c->r[6],{})", bits);
        auto advance = format("c->r[6]+={};", bits / 8);
        auto nextDest = format("c->r[7]+={};", bits / 8);
        if (kind == "lods") {
            return accumulator(bits, source) + advance;
        }
        if (kind == "movs") {
            return format("guest_store(c->r[7],{},{});", bits, source) + advance + nextDest;
        }
        if (kind == "stos") {
            return format("guest_store(c->r[7],{},c->r[0]);", bits) + nextDest;
        }
        require(kind == "cmps" || kind == "scas");
        auto first = kind == "cmps" ? source : format("(uint{}_t)c->r[0]", bits);
        return format("a={0};b=guest_load(c->r[7],{1});flags=guest_arithmetic(a,b,a-b,{1},1);",
                      first, bits) +
               (kind == "cmps" ? advance : "") + nextDest;
    }
    string stringOperation() const {
        auto kind = mnemonic.substr(0, 4);
        auto step = stringStep(kind);
        const auto prefixes = ins.op.attributes;
        if (!(prefixes & (ZYDIS_ATTRIB_HAS_REPE | ZYDIS_ATTRIB_HAS_REPNE | ZYDIS_ATTRIB_HAS_REP))) {
            return step;
        }
        string stop;
        if (kind == "cmps" || kind == "scas") {
            stop = prefixes & ZYDIS_ATTRIB_HAS_REPNE ? "if(a==b)break;" : "if(a!=b)break;";
        }
        return "while(c->r[1]){" + step + "--c->r[1];" + stop + "}";
    }
    string systemOperation() const {
        if (mnemonic == "rdtsc") {
            return "a=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);c->r[0]=(uint32_t)a;c->r[2]=a>>32;";
        }
        if (mnemonic == "cpuid") {
            return "guest_cpuid(c);";
        }
        if (mnemonic == "xgetbv") {
            return "c->r[0]=(uint32_t)c->r[1]?0:7;c->r[2]=0;";
        }
        if (mnemonic == "int" || mnemonic == "int1") {
            return "return -2;";
        }
        return legacySystem();
    }
    string legacySystem() const {
        if (mnemonic == "monitorx" || mnemonic == "mwaitx" || mnemonic == "monitor" ||
            mnemonic == "mwait") {
            return ";";
        }
        if (mnemonic == "hlt") {
            return "return -2;";
        }
        if (mnemonic == "clzero") {
            return "memset((void*)(uintptr_t)(c->r[0]&~63ULL),0,64);";
        }
        if (mnemonic == "enter") {
            return format("guest_enter(c,{},{});", args[0].imm.value.u, args[1].imm.value.u & 31);
        }
        if (mnemonic == "leave") {
            return "c->r[4]=c->r[5]+8;c->r[5]=guest_load(c->r[5],64);";
        }
        return special();
    }
    string divide() const {
        const auto sign = mnemonic == "idiv" ? 1 : 0;
        auto check = args[0].size == 8 ? format("guest_divide_byte(c,b,{})", sign)
                                       : format("guest_divide(c,b,{},{})", args[0].size, sign);
        return format("b={};if({}){{/*divide*/return guest_divide_fault(d,guest,{},b!=0);}}",
                      value(0), check, imageAddress(pc));
    }
    string integerExtension() const {
        const auto bits = args[0].size;
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_DIV:
        case ZYDIS_MNEMONIC_IDIV:
            return divide();
        case ZYDIS_MNEMONIC_MUL:
        case ZYDIS_MNEMONIC_IMUL:
            if (ins.op.operand_count_visible != 1) {
                return arithmetic();
            }
            return format("guest_multiply(c,{},{},{},&flags);", value(0), bits,
                          mnemonic == "imul" ? 1 : 0);
        case ZYDIS_MNEMONIC_ANDN:
            return format("a={};b={};r=(~a)&b;flags=guest_logic(r,{});", value(1), value(2), bits) +
                   store("r");
        case ZYDIS_MNEMONIC_BEXTR:
            return store(format("guest_extract({},{},{},&flags)", value(1), value(2), bits));
        case ZYDIS_MNEMONIC_BT:
            return bitOperation(false);
        case ZYDIS_MNEMONIC_SHLX:
        case ZYDIS_MNEMONIC_SHRX:
        case ZYDIS_MNEMONIC_SARX: {
            string a = value(1);
            if (mnemonic == "sarx") {
                a = format("(int{}_t)({})", bits, a);
            }
            return store(format("({}){}({}&{}ULL)", a, mnemonic == "shlx" ? "<<" : ">>", value(2),
                                bits - 1));
        }
        default:
            return bitInstructions();
        }
    }
    string exchange() const {
        const auto size = args[0].size;
        const bool compare = ins.op.mnemonic == ZYDIS_MNEMONIC_CMPXCHG;
        if (args[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            if (!compare) {
                return move();
            }
            // Both writes matter for 32-bit operands: each clears its upper half.
            return format(
                "a=(uint{0}_t)c->r[0];b={1};r={2};flags=guest_arithmetic(a,b,a-b,{0},1);{3}{4}",
                size, value(0), value(1), accumulator(size, "b"), store("a==b?r:b"));
        }
        require(args[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
        auto check = "r=" + address(args[0], next) + ";if(!r)return -5;";
        auto pointer = "r";
        if (!compare) {
            return check +
                   format("a=__atomic_exchange_n((uint{}_t*){},(uint{}_t)({}),__ATOMIC_SEQ_CST);",
                          size, pointer, size, value(1)) +
                   write(args[1], next, "a");
        }
        return check +
               format("{{uint{0}_t "
                      "expected=(uint{0}_t)c->r[0];a=expected;__atomic_compare_exchange_n((uint{0}_"
                      "t*){1},&expected,(uint{0}_t)({2}),0,__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST);b="
                      "expected;flags=guest_arithmetic(a,b,a-b,{0},1);{3}}}",
                      size, pointer, value(1), accumulator(size, "b"));
    }
    static string accumulator(unsigned size, string_view expr) {
        if (size >= 32) {
            return format("c->r[0]=(uint{}_t)({});", size, expr);
        }
        return format("c->r[0]=(c->r[0]&~guest_mask({}))|((uint{}_t)({}));", size, size, expr);
    }
    string carryOrRotate() const {
        auto a = value(0), b = value(1);
        const bool rotate = mnemonic == "rol" || mnemonic == "ror";
        const auto fn = rotate ? "guest_rotate" : "guest_carry";
        return format("a={};b={};r={}(a,b,{},{},&flags);", a, b, fn, args[0].size,
                      mnemonic == "rol" || mnemonic == "sbb" ? 1 : 0) +
               store("r");
    }
    string atomicLogic() const {
        const auto size = args[0].size;
        auto op = mnemonic == "or" ? "|" : mnemonic == "xor" ? "^" : "&";
        return "r=" + address(args[0], next) + ";if(!r)return -5;" +
               format("b={};a=__atomic_fetch_{}((uint{}_t*){},(uint{}_t)b,__ATOMIC_SEQ_CST);r=a{}b;"
                      "flags=guest_logic(r,{});",
                      value(1), mnemonic, size, "r", size, op, size);
    }
    string atomicUnary() const {
        const auto size = args[0].size;
        auto pointer = "r=" + address(args[0], next) + ";if(!r)return -5;";
        if (mnemonic == "not") {
            return pointer +
                   format("__atomic_fetch_xor((uint{0}_t*)r,(uint{0}_t)-1,__ATOMIC_SEQ_CST);",
                          size);
        }
        return pointer +
               format(
                   "{{uint{0}_t* p=(uint{0}_t*)r;uint{0}_t old=__atomic_load_n(p,__ATOMIC_RELAXED);"
                   "do{{a=0ULL-old;}}while(!__atomic_compare_exchange_n(p,&old,(uint{0}_t)a,0,"
                   "__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST));flags=guest_arithmetic(0,old,a,{0},1);}}",
                   size);
    }
    string exchangeAdd() const {
        if (args[0].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            return atomic();
        }
        return binary("+", false) + write(args[1], next, "a") + store("r");
    }
    string atomic() const {
        require(args[0].type == ZYDIS_OPERAND_TYPE_MEMORY);
        const auto size = args[0].size;
        if (mnemonic == "and" || mnemonic == "or" || mnemonic == "xor") {
            return atomicLogic();
        }
        if (mnemonic == "neg" || mnemonic == "not") {
            return atomicUnary();
        }
        const bool decrement = mnemonic == "dec" || mnemonic == "sub";
        const bool one = mnemonic == "dec" || mnemonic == "inc";
        require(one || mnemonic == "add" || mnemonic == "sub" || mnemonic == "xadd");
        const auto operand = one ? "1ULL" : value(1);
        auto code =
            "r=" + address(args[0], next) + ";if(!r)return -5;" +
            format("b={};a=__atomic_fetch_{}((uint{}_t*){},(uint{}_t)b,__ATOMIC_SEQ_CST);r=a{}b;",
                   operand, decrement ? "sub" : "add", size, "r", size, decrement ? "-" : "+");
        auto flags = format("guest_arithmetic(a,b,r,{},{})", size, decrement ? 1 : 0);
        code += one ? "flags=(flags&GUEST_CARRY)|(" + flags + "&~GUEST_CARRY);"
                    : "flags=" + flags + ";";
        if (mnemonic == "xadd") {
            code += write(args[1], next, "a");
        }
        return code;
    }
    string emit() {
        require(ins.op.address_width == 64);
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_CMPXCHG || ins.op.mnemonic == ZYDIS_MNEMONIC_XCHG) {
            return exchange();
        }
        if (mnemonic == "xadd") {
            return exchangeAdd();
        }
        if (mnemonic == "cmpxchg8b") {
            return format("a={};if(!a)return -5;guest_compare_dwords(c,a,&flags);",
                          address(args[0], next));
        }
        if (mnemonic == "cmpxchg16b") {
            return format("if(guest_compare_pair(c,{},&flags))return -5;", address(args[0], next));
        }
        if (ins.op.attributes & ZYDIS_ATTRIB_HAS_LOCK) {
            if (mnemonic == "bts" || mnemonic == "btr" || mnemonic == "btc") {
                return bitOperation(true);
            }
            return atomic();
        }
        return ordinary();
    }
    string ordinary() {
        if (mnemonic == "crc32") {
            return store(format("guest_crc32c({},{},{})", value(0), value(1), args[1].size / 8));
        }
        if (mnemonic == "fnstcw") {
            return store("0x37f");
        }
        // CPUID exposes no shadow stack: RDSSP leaves its destination intact.
        if (mnemonic == "rdsspq" || mnemonic == "rdsspd" || mnemonic == "fwait" ||
            mnemonic == "fnclex" || mnemonic == "fninit" || mnemonic == "fldcw") {
            return ";";
        }
        if (ins.op.meta.category == ZYDIS_CATEGORY_STRINGOP) {
            return stringOperation();
        }
        if (mnemonic == "vstmxcsr" || mnemonic == "stmxcsr") {
            return store("0x1f80");
        }
        if (mnemonic == "vldmxcsr" || mnemonic == "ldmxcsr") {
            return ";";
        }
        return classify();
    }
    string evexExtrema() const {
        // Zydis includes the implicit k0 in the operand list. BMVI accepts
        // only unmasked, non-broadcast AVX-512VL qword min/max forms.
        require(mnemonic == "vpminsq" || mnemonic == "vpminuq" || mnemonic == "vpmaxsq" ||
                mnemonic == "vpmaxuq");
        require(ins.op.avx.mask.reg == ZYDIS_REGISTER_K0 &&
                ins.op.avx.broadcast.mode == ZYDIS_BROADCAST_MODE_INVALID);
        require(ins.op.operand_count_visible == 4 && isVector(args[0]) && isVector(args[2]));
        VectorEmitter vector{args, 4, next, mnemonic.substr(1), true, false};
        return vector.dest(format("vector_extreme({},{},8,{},{})", vector.source(2),
                                  vector.source(3), mnemonic[3] == 'a' ? 1 : 0,
                                  mnemonic[5] == 'u' ? 1 : 0));
    }
    bool legacyVector() const {
        if (ins.op.operand_count_visible < 2) {
            return false;
        }
        // A scalar memory-to-GPR conversion has no explicit vector register.
        return isVector(args[0]) || isVector(args[1]) || mnemonic == "cvttsd2si" ||
               mnemonic == "cvttss2si" || mnemonic == "cvtsd2si" || mnemonic == "cvtss2si";
    }
    string classify() {
        if (ins.op.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX) {
            return evexExtrema();
        }
        const bool vex =
            ins.op.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX && mnemonic.starts_with('v');
        if (vex || legacyVector()) {
            return VectorEmitter{args, ins.op.operand_count_visible,
                                 next, mnemonic.substr(vex ? 1 : 0),
                                 vex,  ins.op.operand_width == 64}
                .emit();
        }
        if (ins.op.meta.category == ZYDIS_CATEGORY_COND_BR ||
            ins.op.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
            return branch();
        }
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_MOV:
        case ZYDIS_MNEMONIC_MOVZX:
        case ZYDIS_MNEMONIC_MOVSX:
        case ZYDIS_MNEMONIC_MOVSXD:
        case ZYDIS_MNEMONIC_LEA:
        case ZYDIS_MNEMONIC_XCHG:
        case ZYDIS_MNEMONIC_MOVNTI:
            return move();
        case ZYDIS_MNEMONIC_PAUSE:
            return "__asm__ volatile(\"yield\" ::: \"memory\");";
        case ZYDIS_MNEMONIC_NOP:
        case ZYDIS_MNEMONIC_ENDBR64:
        case ZYDIS_MNEMONIC_CLD:
            return ";";
        case ZYDIS_MNEMONIC_LAHF:
            return "c->r[0]=(c->r[0]&~0xff00ULL)|((uint64_t)(guest_pack_flags(flags)&0xff)<<8);";
        case ZYDIS_MNEMONIC_SAHF:
            return "flags=(flags&GUEST_OVERFLOW)|guest_unpack_flags((uint8_t)(c->r[0]>>8));";
        case ZYDIS_MNEMONIC_PUSHFQ:
            return "c->r[4]-=8;guest_store(c->r[4],64,guest_pack_flags(flags));";
        case ZYDIS_MNEMONIC_POPFQ:
            return "flags=guest_unpack_flags(guest_load(c->r[4],64));c->r[4]+=8;";
        case ZYDIS_MNEMONIC_PUSH:
            require(args[0].size != 16);
            return format("a={};c->r[4]-=8;guest_store(c->r[4],64,a);", value(0));
        case ZYDIS_MNEMONIC_POP:
            require(args[0].size == 64);
            return "a=guest_load(c->r[4],64);c->r[4]+=8;" + store("a");
        case ZYDIS_MNEMONIC_CALL:
            return call();
        case ZYDIS_MNEMONIC_RET:
            return format("c->r[4]+={};return 0;",
                          8 + (ins.op.operand_count_visible ? args[0].imm.value.u : 0));
        case ZYDIS_MNEMONIC_INT3:
        case ZYDIS_MNEMONIC_UD2:
            return "return -2;";
        default:
            return integerExtension();
        }
    }
};
// RBP is a general register outside a proven stack frame. Accept a setup in
// the entry block and only straight-line restores directly before a return.
struct FrameProof {
    enum Phase { Entry, Frame, Restoring } phase = Entry;
    static bool stackBase(const Operand& arg) {
        return arg.type == ZYDIS_OPERAND_TYPE_MEMORY && arg.mem.base == ZYDIS_REGISTER_RSP &&
               arg.mem.index == ZYDIS_REGISTER_NONE;
    }
    static bool setup(const Instruction& ins) {
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_ENTER) {
            return true;
        }
        auto& dst = ins.args[0];
        auto& src = ins.args[1];
        if (dst.type != ZYDIS_OPERAND_TYPE_REGISTER || dst.reg.value != ZYDIS_REGISTER_RBP) {
            return false;
        }
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_LEA) {
            return stackBase(src);
        }
        return ins.op.mnemonic == ZYDIS_MNEMONIC_MOV && src.type == ZYDIS_OPERAND_TYPE_REGISTER &&
               src.reg.value == ZYDIS_REGISTER_RSP;
    }
    static bool writes(const Instruction& ins) {
        for (auto& arg : std::span(ins.args, ins.op.operand_count)) {
            if (arg.type == ZYDIS_OPERAND_TYPE_REGISTER &&
                (arg.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) &&
                ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, arg.reg.value) ==
                    ZYDIS_REGISTER_RBP) {
                return true;
            }
        }
        return false;
    }
    static bool uses(const Instruction& ins) {
        for (auto& arg : std::span(ins.args, ins.op.operand_count_visible)) {
            if (arg.type == ZYDIS_OPERAND_TYPE_MEMORY && arg.mem.base == ZYDIS_REGISTER_RBP) {
                return true;
            }
        }
        return false;
    }
    bool observe(const Instruction& ins) {
        if (phase == Entry && setup(ins)) {
            phase = Frame;
            return true;
        }
        if (phase != Frame && uses(ins)) {
            return false;
        }
        if (writes(ins)) {
            if (phase != Frame || ins.args[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
                ins.args[0].reg.value != ZYDIS_REGISTER_RBP) {
                return false;
            }
            phase = Restoring;
            return ins.op.mnemonic == ZYDIS_MNEMONIC_POP ||
                   (ins.op.mnemonic == ZYDIS_MNEMONIC_MOV && stackBase(ins.args[1]));
        }
        return control(ins);
    }
    bool control(const Instruction& ins) {
        if (phase == Entry) {
            return !ins.terminal() && ins.op.meta.category != ZYDIS_CATEGORY_CALL &&
                   ins.op.meta.category != ZYDIS_CATEGORY_COND_BR;
        }
        if (phase == Restoring) {
            if (ins.op.mnemonic == ZYDIS_MNEMONIC_RET) {
                phase = Frame;
                return true;
            }
            return ins.op.mnemonic == ZYDIS_MNEMONIC_NOP || ins.op.mnemonic == ZYDIS_MNEMONIC_ADD ||
                   ins.op.mnemonic == ZYDIS_MNEMONIC_POP || ins.op.mnemonic == ZYDIS_MNEMONIC_LEA;
        }
        return true;
    }
    // Reject a branch into the setup or the straight-line restore sequence.
    // A restore may end in a tail call, never in a jump back into this frame.
    bool check(Fragment part) {
        Instruction ins;
        auto bytes = part.bytes;
        auto pc = part.start;
        std::set<uint32_t> forbidden, labels;
        while (!bytes.empty()) {
            if (!ins.decode(bytes)) {
                return false;
            }
            if (pc != part.start && phase != Frame) {
                forbidden.insert(pc);
            }
            if (ins.op.meta.category == ZYDIS_CATEGORY_COND_BR ||
                ins.op.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
                labels.insert(ins.target(pc));
            }
            if (phase == Restoring && ins.op.mnemonic == ZYDIS_MNEMONIC_JMP &&
                ins.args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
                !part.contains(ins.target(pc))) {
                phase = Frame;
            } else if (!observe(ins)) {
                return false;
            }
            pc += ins.op.length;
            bytes = bytes.subspan(ins.op.length);
        }
        return phase == Frame && std::ranges::none_of(forbidden, [&](auto target) {
                   return labels.contains(target);
               });
    }
};
struct MemoryPolicy {
    const xbox::Image* image = nullptr;
    std::span<const xbox::Function> functions{};
    bool allowFrame = true;
    std::optional<bool> frame{};
    bool immutable(const Operand& arg, uint32_t next) const {
        if (!image || arg.mem.base != ZYDIS_REGISTER_RIP || arg.mem.index != ZYDIS_REGISTER_NONE) {
            return false;
        }
        const uint64_t start = uint64_t(next) + arg.mem.disp.value;
        const uint64_t end = start + arg.size / 8;
        if (start > UINT32_MAX || end > image->size) {
            return false;
        }
        const auto iat = image->directories[12];
        if (iat.rva && iat.length && start < uint64_t(iat.rva) + iat.length && end > iat.rva) {
            return false;
        }
        auto section = image->section(start);
        return section && !(section->flags & 0x80000000u) &&
               end <= uint64_t(section->rva) + section->extent();
    }
    static void plain(string& code, string_view ordered, string_view local) {
        if (auto pos = code.find(ordered); pos != string::npos) {
            code.replace(pos, ordered.size(), local);
        }
    }
    void simplify(const Instruction& ins, Fragment part, uint32_t pc, string& code) {
        for (auto& arg : std::span(ins.args, ins.op.operand_count_visible)) {
            if (arg.type != ZYDIS_OPERAND_TYPE_MEMORY || arg.size > 64) {
                continue;
            }
            if (arg.mem.base == ZYDIS_REGISTER_RBP && allowFrame) {
                if (!frame.has_value()) {
                    frame = FrameProof{}.check(part);
                }
                if (*frame) {
                    plain(code, "guest_acquire(", "guest_load(");
                    plain(code, "guest_release(", "guest_store(");
                }
            } else if (arg.id && !(arg.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) &&
                       immutable(arg, pc + ins.op.length)) {
                plain(code, "guest_acquire(", "guest_load(");
            }
        }
    }
};
// The guest ABI has three 16-register banks. Track what the emitted C actually
// touches: e.g. a legacy XMM write preserves the upper half, a VEX write does not.
using Registers = uint64_t;
struct RegisterUse {
    static constexpr Registers low = 1ull << 16, high = 1ull << 32;
    Registers reads = 0, writes = 0, kills = 0;
    static unsigned number(string_view& code) {
        unsigned n = unsigned(code.front() - '0');
        code.remove_prefix(1);
        if (code.front() >= '0' && code.front() <= '9') {
            n = n * 10 + unsigned(code.front() - '0');
            code.remove_prefix(1);
        }
        require(n < 16);
        return n;
    }
    void integers(string_view code) {
        for (auto at = code.find("c->r["); at != code.npos; at = code.find("c->r[")) {
            bool decrement = code.substr(0, at).ends_with("--");
            code.remove_prefix(at + 5);
            auto bit = 1ull << number(code);
            code.remove_prefix(1); // ]
            if (code.starts_with('=') && !code.starts_with("==")) {
                writes |= bit;
            } else {
                reads |= bit;
                if (decrement || code.starts_with("+=") || code.starts_with("-=")) {
                    writes |= bit;
                }
            }
        }
    }
    void vectors(string_view code, bool vex) {
        if (code.contains("memset(c->high,")) {
            writes |= high * 0xffff;
        }
        if (code.contains("memset(c->x,")) {
            writes |= low * 0xffff;
        }
        if (auto at = code.find("vector_write(c,"); at != code.npos) {
            auto tail = code.substr(at + string_view("vector_write(c,").size());
            writes |= (vex ? low | high : low) << number(tail);
        }
        for (auto at = code.find("vector_read(c,"); at != code.npos;
             at = code.find("vector_read(c,")) {
            code.remove_prefix(at + string_view("vector_read(c,").size());
            reads |= (low | high) << number(code);
        }
    }
    void helpers(const Instruction& ins) {
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_CPUID:
            reads |= 3; // leaf and subleaf
            writes |= 15;
            break;
        case ZYDIS_MNEMONIC_ENTER:
            reads |= 0x30;
            writes |= 0x30;
            break;
        case ZYDIS_MNEMONIC_CMPXCHG8B:
        case ZYDIS_MNEMONIC_CMPXCHG16B:
            reads |= 15;
            writes |= 5;
            break;
        case ZYDIS_MNEMONIC_DIV:
        case ZYDIS_MNEMONIC_IDIV:
            reads |= ins.args[0].size == 8 ? 1 : 5;
            writes |= ins.args[0].size == 8 ? 1 : 5;
            break;
        case ZYDIS_MNEMONIC_MUL:
        case ZYDIS_MNEMONIC_IMUL:
            if (ins.op.operand_count_visible == 1) {
                reads |= ins.args[0].size == 8 ? 1 : 5;
                writes |= ins.args[0].size == 8 ? 1 : 5;
            }
            break;
        default:
            break;
        }
    }
    void scan(const Instruction& ins, string_view code) {
        integers(code);
        bool vex = ins.op.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX;
        vectors(code, vex);
        helpers(ins);
        if (code.contains("guest_compare_strings(c,")) {
            reads |= 5;
            writes |= string_view(ZydisMnemonicGetString(ins.op.mnemonic)).ends_with('m') ? low : 2;
        }
        // A guarded assignment (BSF/BSR, REP with count zero) can leave the
        // previous value live. Arithmetic ternaries still write both ways.
        if (code.contains("if(") || code.contains("while(")) {
            reads |= writes;
        } else {
            kills = writes;
        }
    }
};
// Only another thread can make progress in a short load/compare/branch loop.
// A counter handed to workers by address is shared even when it lives on RSP.
struct PollWindow {
    size_t first = 0;
    static bool candidate(const Instruction& ins) {
        switch (ins.op.mnemonic) {
        case ZYDIS_MNEMONIC_MOV:
        case ZYDIS_MNEMONIC_MOVZX:
        case ZYDIS_MNEMONIC_MOVSX:
        case ZYDIS_MNEMONIC_MOVSXD:
            return ins.args[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
                   ins.args[1].type == ZYDIS_OPERAND_TYPE_MEMORY;
        case ZYDIS_MNEMONIC_CMP:
        case ZYDIS_MNEMONIC_TEST:
        case ZYDIS_MNEMONIC_NOP:
            return true;
        default:
            return (ins.op.meta.category == ZYDIS_CATEGORY_COND_BR ||
                    ins.op.meta.category == ZYDIS_CATEGORY_UNCOND_BR) &&
                   ins.args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE;
        }
    }
    static bool stackSlot(const Operand& arg) {
        return arg.type == ZYDIS_OPERAND_TYPE_MEMORY &&
               (arg.mem.base == ZYDIS_REGISTER_RSP || arg.mem.base == ZYDIS_REGISTER_RBP) &&
               arg.mem.index == ZYDIS_REGISTER_NONE;
    }
    struct Line {
        uint32_t pc;
        string code;
        bool stackRead = false;
        RegisterUse regs{};
        enum class Jump { None, Register, Memory } jump = Jump::None;
        std::vector<uint32_t> successors{};
        bool exits = false, call = false, indirectCall = false, mark = false, divide = false;
        void edges(const Instruction& ins) {
            using enum Jump;
            const auto category = ins.op.meta.category;
            const bool direct = ins.args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE;
            call = category == ZYDIS_CATEGORY_CALL;
            indirectCall = call && !direct;
            divide =
                ins.op.mnemonic == ZYDIS_MNEMONIC_DIV || ins.op.mnemonic == ZYDIS_MNEMONIC_IDIV;
            exits = category == ZYDIS_CATEGORY_RET;
            if (category != ZYDIS_CATEGORY_COND_BR && category != ZYDIS_CATEGORY_UNCOND_BR) {
                return;
            }
            if (direct) {
                if (code.contains("goto pc_")) {
                    successors.push_back(ins.target(pc));
                } else {
                    exits = true;
                }
            } else if (ins.args[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
                jump = Register;
            } else if (ins.args[0].mem.index != ZYDIS_REGISTER_NONE) {
                jump = Memory;
            } else {
                exits = true;
            }
        }
    };
    void observe(const Instruction& ins, std::vector<Line>& lines) {
        if (!candidate(ins)) {
            first = lines.size();
            return;
        }
        auto& current = lines.back();
        current.stackRead = stackSlot(ins.args[0]) || stackSlot(ins.args[1]);
        const auto target = ins.target(current.pc);
        if (!target || target >= current.pc) {
            return;
        }
        auto window = std::span(lines).last(std::min<size_t>(16, lines.size() - first));
        auto begin = std::ranges::find(window, target, &Line::pc);
        for (auto it = begin; it != window.end(); ++it) {
            if (it->stackRead) {
                auto at = it->code.find("guest_load(");
                if (at != string::npos) {
                    it->code.replace(at, string_view("guest_load").size(), "guest_acquire");
                }
            }
        }
    }
};
// Keep guest register accesses local. The forward pass tracks which fields
// differ from the host copy. Backwards liveness determines the loads at every
// entry, resume point and call return, including paths around a write.
struct RegisterFlow {
    using Line = PollWindow::Line;
    struct State {
        Registers dirty = 0, spill = 0, live = 0, after = 0;
    };
    std::span<Line> lines;
    std::vector<State> states;
    Registers dispatchSpill = 0;
    explicit RegisterFlow(std::span<Line> block) : lines(block), states(block.size()) {
        std::unordered_map<uint32_t, uint32_t> indices;
        indices.reserve(lines.size());
        for (size_t i = 0; i < lines.size(); ++i) {
            indices.emplace(lines[i].pc, i);
        }
        for (auto& line : lines) {
            for (auto& pc : line.successors) {
                auto found = indices.find(pc);
                require(found != indices.end());
                pc = found->second;
            }
        }
        dirtyRegisters();
        liveness();
        if (pruneScratch()) {
            liveness();
        }
    }
    void dirtyRegisters() {
        bool changed;
        do {
            changed = false;
            for (size_t i = 0; i < lines.size(); ++i) {
                auto& state = states[i];
                state.spill = state.dirty | lines[i].regs.writes;
                if (lines[i].call) {
                    continue;
                }
                for (auto next : lines[i].successors) {
                    auto& dirty = states[next].dirty;
                    changed |= (state.spill & ~dirty) != 0;
                    dirty |= state.spill;
                }
            }
        } while (changed);
        for (size_t i = 0; i < lines.size(); ++i) {
            if (lines[i].code.contains("goto resolve_target;")) {
                dispatchSpill |= states[i].spill;
            }
        }
    }
    Registers liveAfter(size_t i) const {
        const auto& line = lines[i];
        Registers result = line.exits && !line.call ? states[i].spill : 0;
        if (line.code.contains("goto resolve_target;")) {
            result |= dispatchSpill;
        }
        for (auto next : line.successors) {
            result |= states[next].live;
        }
        return result;
    }
    void liveness() {
        for (auto& state : states) {
            state.live = 0;
        }
        bool changed;
        do {
            changed = false;
            for (size_t i = lines.size(); i-- > 0;) {
                auto& state = states[i];
                const auto& line = lines[i];
                state.after = liveAfter(i);
                Registers live = line.regs.reads;
                live |= line.call ? state.spill : state.after & ~line.regs.kills;
                if (line.mark || line.divide) {
                    live |= state.dirty;
                }
                changed |= state.live != live;
                state.live = live;
            }
        } while (changed);
    }
    bool pruneScratch() {
        // The dead Win64 scratch registers are neither arguments nor needed
        // for unwind. Never drop modified nonvolatile or vectorcall inputs.
        constexpr Registers scratch = (1ull << 10) | (1ull << 11) | (0xffc0ull << 32);
        bool changed = false;
        for (size_t i = 0; i < lines.size(); ++i) {
            auto& state = states[i];
            if (lines[i].indirectCall) {
                auto dead = scratch & state.spill & ~state.after;
                state.spill &= ~dead;
                changed |= dead != 0;
            }
        }
        return changed;
    }
    static string transfer(Registers bits, bool load = false) {
        static constexpr string_view banks[] = {"r", "x", "high"};
        string result;
        while (bits) {
            auto bit = std::countr_zero(bits);
            auto field = format("{}[{}]", banks[bit / 16], bit % 16);
            result +=
                load ? format("c->{0}=guest->{0};", field) : format("guest->{0}=c->{0};", field);
            bits &= bits - 1;
        }
        return result;
    }
    string loads(uint32_t entry, const std::set<uint32_t>& resume) const {
        Registers load = states.front().live;
        bool gs = false;
        for (size_t i = 0; i < lines.size(); ++i) {
            gs |= lines[i].code.contains("c->gs");
            if (lines[i].pc == entry || resume.contains(lines[i].pc)) {
                load |= states[i].live;
            }
        }
        return (gs ? "c->gs=guest->gs;" : "") + transfer(load, true);
    }
    static void substitute(string& code, string_view marker, const string& value) {
        size_t at = 0;
        while ((at = code.find(marker, at)) != string::npos) {
            code.replace(at, marker.size(), value);
            at += value.size();
        }
    }
    void materialize() {
        for (size_t i = 0; i < lines.size(); ++i) {
            auto& line = lines[i];
            auto& code = line.code;
            const auto& state = states[i];
            if (line.mark) {
                code.insert(0, transfer(state.dirty));
            }
            if (line.divide) {
                substitute(code, "/*divide*/", transfer(state.dirty));
            }
            if (line.call) {
                substitute(code, "/*call*/", transfer(state.spill));
                substitute(code, "/*reload*/", transfer(state.after, true));
            }
            if (line.exits) {
                auto spill = line.call ? string{} : transfer(state.spill);
                substitute(code, "/*exit*/", spill);
                substitute(code, "return d->call(d,c,", spill + "return d->call(d,guest,");
                substitute(code, "return 0;", spill + "return 0;");
            }
        }
    }
};
// A plain 32-byte descriptor copy bypasses device calls. Only the exact
// mask/load/store chain can report a write to the shader-visible heap.
struct DescriptorCopy {
    ZydisRegister offset = ZYDIS_REGISTER_NONE, source = ZYDIS_REGISTER_NONE;
    static bool mask(const Instruction& ins) {
        return ins.op.mnemonic == ZYDIS_MNEMONIC_AND &&
               ins.args[0].type == ZYDIS_OPERAND_TYPE_REGISTER && ins.args[0].size == 32 &&
               ins.args[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
               ins.args[1].imm.value.u == 0x7fe0;
    }
    bool observe(const Instruction& ins) {
        const auto& dst = ins.args[0];
        const auto& src = ins.args[1];
        if (mask(ins)) {
            offset = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, dst.reg.value);
            source = ZYDIS_REGISTER_NONE;
            return false;
        }
        if (offset == ZYDIS_REGISTER_NONE) {
            return false;
        }
        const bool copy = ins.op.mnemonic == ZYDIS_MNEMONIC_VMOVUPS &&
                          ins.op.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX && dst.size == 256;
        if (copy && source == ZYDIS_REGISTER_NONE && src.type == ZYDIS_OPERAND_TYPE_MEMORY) {
            source = dst.reg.value;
            return false;
        }
        bool match = copy && dst.type == ZYDIS_OPERAND_TYPE_MEMORY && src.reg.value == source &&
                     (dst.mem.base == offset || dst.mem.index == offset);
        offset = ZYDIS_REGISTER_NONE;
        return match;
    }
};
bool faultSite(const Instruction& ins) {
    switch (ins.op.mnemonic) {
    case ZYDIS_MNEMONIC_LEA:
    case ZYDIS_MNEMONIC_NOP:
        return false;
    case ZYDIS_MNEMONIC_DIV:
    case ZYDIS_MNEMONIC_IDIV:
        return true;
    default:
        return std::ranges::any_of(
            std::span(ins.args, ins.op.operand_count_visible),
            [](const auto& a) { return a.type == ZYDIS_OPERAND_TYPE_MEMORY; });
    }
}
string functionHead(uint32_t entry, bool linked, bool noInline) {
    auto out = format("static int fn_{}(GuestDispatch* d,GuestCpu* guest){{\n", entry);
    if (linked) {
        out += format("int run_{0}(GuestDispatch*,GuestCpu*);return run_{0}(d,guest); }}\n"
                      "{1}int run_{0}(GuestDispatch* d,GuestCpu* guest){{\n",
                      entry, noInline ? "__attribute__((noinline)) " : "");
    }
    return out;
}
struct Body {
    std::vector<PollWindow::Line> lines;
    std::set<uint32_t> targets;
    std::set<uint32_t> continuations, dispatchLabels;
    size_t descriptorStores = 0;
    bool indirect = false, noInline = false;
    // A PE unwind range may own an RVA table after the last return. Only
    // accept a whole suffix of known local instruction starts; the guest
    // indirect jump still reads the original table through the image.
    std::set<uint32_t> selectors, tables;
    bool targetsData(uint32_t pc, size_t size) const {
        auto first = targets.lower_bound(pc);
        return first != targets.end() && *first < uint64_t(pc) + size;
    }
    bool isLabel(uint32_t rva) const {
        return std::ranges::any_of(lines, [rva](const auto& line) { return line.pc == rva; });
    }
    size_t selectorBytes(uint32_t pc, size_t remaining) const {
        auto next = tables.upper_bound(pc);
        return next == tables.end() ? remaining : std::min(remaining, size_t(*next - pc));
    }
    bool trailingTable(xbox::Bytes bytes, uint32_t pc) const {
        if (!indirect || bytes.empty() || pc % 4 || targetsData(pc, bytes.size())) {
            return false;
        }
        auto count = 0u;
        while (!bytes.empty()) {
            if (count && selectors.contains(pc)) {
                size_t length = selectorBytes(pc, bytes.size());
                if (!std::ranges::all_of(bytes.first(length),
                                         [count](uint8_t index) { return index < count; })) {
                    return false;
                }
                bytes = bytes.subspan(length);
                pc += length;
                count = 0;
                continue;
            }
            if (bytes.size() < 4) {
                return false;
            }
            uint32_t rva = 0;
            std::memcpy(&rva, bytes.data(), 4);
            if (!isLabel(rva)) {
                return false;
            }
            bytes = bytes.subspan(4);
            pc += 4;
            ++count;
        }
        return true;
    }
    void selection(const Instruction& ins) {
        auto& source = ins.args[1];
        if (source.type != ZYDIS_OPERAND_TYPE_MEMORY || source.mem.index == ZYDIS_REGISTER_NONE) {
            return;
        }
        if (ins.op.mnemonic == ZYDIS_MNEMONIC_MOVZX && source.size == 8) {
            selectors.insert(source.mem.disp.value);
        }
        if (source.size == 32 && source.mem.scale == 4) {
            tables.insert(source.mem.disp.value);
        }
    }
    bool trailingData(xbox::Bytes bytes, uint32_t pc) const {
        Instruction padding;
        while (indirect && !bytes.empty() && pc % 4 && !targets.contains(pc) &&
               padding.decode(bytes) && padding.op.mnemonic == ZYDIS_MNEMONIC_NOP) {
            bytes = bytes.subspan(padding.op.length);
            pc += padding.op.length;
        }
        return trailingTable(bytes, pc);
    }
    void annotate(const Instruction& ins, DescriptorCopy& copy, uint32_t pc) {
        auto& code = lines.back().code;
        if (copy.observe(ins)) {
            ++descriptorStores;
            code +=
                format("guest_mark_descriptor(d,{});", address(ins.args[0], pc + ins.op.length));
        }
        noInline |= faultSite(ins) || lines.back().call ||
                    ins.op.meta.category == ZYDIS_CATEGORY_STRINGOP ||
                    ins.op.meta.category == ZYDIS_CATEGORY_PUSH ||
                    ins.op.meta.category == ZYDIS_CATEGORY_POP ||
                    ins.op.mnemonic == ZYDIS_MNEMONIC_ENTER ||
                    ins.op.mnemonic == ZYDIS_MNEMONIC_LEAVE ||
                    ins.op.mnemonic == ZYDIS_MNEMONIC_CLZERO || code.contains("return -2;");
        if (!continuations.empty() && faultSite(ins)) {
            continuations.insert(pc);
            lines.back().mark = true;
            code.insert(0, format("guest->rip={};__asm__ volatile(\"\" ::: \"memory\");",
                                  imageAddress(pc)));
        }
    }
    void append(Fragment fragment, std::span<const Fragment> parts, string_view& problem,
                MemoryPolicy& memory) {
        Instruction ins;
        PollWindow poll{lines.size()};
        DescriptorCopy copy;
        auto pc = fragment.start;
        auto bytes = fragment.bytes;
        require(!bytes.empty() && uint64_t(pc) + bytes.size() <= UINT32_MAX);
        while (!bytes.empty()) {
            problem = "decode";
            require(ins.decode(bytes));
            selection(ins);
            problem = ZydisMnemonicGetString(ins.op.mnemonic);
            Emitter emitter{ins,      ins.args, pc,     pc + ins.op.length, parts, memory.functions,
                            indirect, targets,  problem};
            lines.push_back({pc, emitter.emit()});
            lines.back().edges(ins);
            lines.back().regs.scan(ins, lines.back().code);
            memory.simplify(ins, fragment, pc, lines.back().code);
            poll.observe(ins, lines);
            annotate(ins, copy, pc);
            bytes = bytes.subspan(ins.op.length);
            pc += ins.op.length;
            if (ins.terminal() && trailingData(bytes, pc)) {
                return;
            }
            fallThrough(ins, pc, bytes.empty(), parts, memory);
        }
    }
    void fallThrough(const Instruction& ins, uint32_t pc, bool end, std::span<const Fragment> parts,
                     const MemoryPolicy& memory) {
        if (ins.terminal() || ins.op.mnemonic == ZYDIS_MNEMONIC_HLT ||
            ins.op.mnemonic == ZYDIS_MNEMONIC_INT || ins.op.mnemonic == ZYDIS_MNEMONIC_INT1) {
            return;
        }
        auto& line = lines.back();
        if (!end) {
            line.successors.push_back(pc);
        } else if (std::ranges::any_of(parts, [pc](auto& part) { return part.start == pc; })) {
            line.successors.push_back(pc);
            targets.insert(pc);
            line.code += format("goto pc_{};", pc);
        } else if (functionStart(memory.functions, pc)) {
            line.exits = true;
            line.code += directTransfer(pc, true);
        } else {
            line.code += "return -3;";
        }
    }
    // Register switch tables are closed sets. Address tables share one local
    // dispatch switch and may also jump to a different guest function.
    void registerSwitch(PollWindow::Line& line, const std::set<uint32_t>& cases,
                        std::span<const Fragment> parts) {
        string body;
        for (auto dest : cases) {
            if (isLabel(dest)) {
                targets.insert(dest);
                line.successors.push_back(dest);
                body += format("case {0}ULL:goto pc_{0};", dest);
            } else if (std::ranges::none_of(parts,
                                            [dest](auto& part) { return part.contains(dest); })) {
                line.exits = true;
                body += format("case {}ULL:return d->call(d,c,a);", dest);
            }
        }
        if (body.empty()) {
            line.exits = true;
            line.code += "return d->call(d,c,a);";
        } else {
            line.code += "switch(a-(uint64_t)d->image){" + body + "default:return -3;}";
        }
    }
    void resolveSwitches(const RecoveryTargets* recovered, std::span<const Fragment> parts) {
        using Jump = PollWindow::Line::Jump;
        for (auto& line : lines) {
            if (line.jump == Jump::None) {
                continue;
            }
            std::set<uint32_t> cases;
            if (!recovered) {
                // Raw fragments carry no PE switch metadata.
                for (auto& item : lines) {
                    cases.insert(item.pc);
                }
            } else if (auto it = recovered->cases.find(line.pc); it != recovered->cases.end()) {
                cases.insert(it->second.begin(), it->second.end());
            }
            if (line.jump == Jump::Register && recovered) {
                registerSwitch(line, cases, parts);
            } else {
                addressSwitch(line, cases);
            }
        }
    }
    void addressSwitch(PollWindow::Line& line, const std::set<uint32_t>& cases) {
        for (auto dest : cases) {
            if (isLabel(dest)) {
                dispatchLabels.insert(dest);
                targets.insert(dest);
                line.successors.push_back(dest);
            }
        }
        line.exits = true;
        line.code += line.successors.empty() ? "return d->call(d,c,a);" : "goto resolve_target;";
    }
    string resolver(Registers dirty) const {
        string result = "resolve_target: switch(a-(uint64_t)d->image){\n";
        for (auto dest : dispatchLabels) {
            result += format("case {0}ULL:goto pc_{0};\n", dest);
        }
        return result + "default:" + RegisterFlow::transfer(dirty) +
               "return d->call(d,guest,a); }\n";
    }
    // Keep the frame wrapper and its body in a single emission group. The
    // split-image builder cuts the stream at a standalone closing brace.
    string prologue(uint32_t entry, const RegisterFlow& flow, bool linked) {
        auto out = functionHead(entry, linked, noInline || !continuations.empty());
        if (!continuations.empty()) {
            out += format("int body_{0}(GuestDispatch*,GuestCpu*,uint64_t);"
                          "if(d->services && d->services->frame)"
                          "return d->services->frame(d,guest,body_{0});"
                          "return body_{0}(d,guest,0); }}\n"
                          "int body_{0}(GuestDispatch* d,GuestCpu* guest,uint64_t resume){{\n",
                          entry);
        }
        out += "GuestCpu local;GuestCpu* const c=&local;(void)guest;"
               "uint64_t a=0,b=0,r=0;unsigned flags=0;\n";
        out += flow.loads(entry, continuations) + "\n";
        if (!continuations.empty()) {
            out += "if(resume)switch(resume-(uint64_t)d->image){\n";
            for (auto pc : continuations) {
                if (isLabel(pc)) {
                    targets.insert(pc);
                    out += format("case {0}ULL:goto pc_{0};\n", pc);
                }
            }
            out += "default:return GUEST_NOT_CONTINUATION; }\n";
        }
        return out;
    }
    string finish(uint32_t start, uint32_t entry, bool linked) {
        RegisterFlow flow(lines);
        string out = prologue(entry, flow, linked);
        flow.materialize();
        if (start != entry) {
            targets.insert(entry);
            out += format("goto pc_{};\n", entry);
        }
        out += "(void)d;(void)c;(void)a;(void)b;(void)r;(void)flags;\n";
        for (auto& line : lines) {
            if (targets.erase(line.pc)) {
                out += format("pc_{}: ", line.pc);
            }
            out += line.code;
            out += '\n';
        }
        require(targets.empty());
        if (!dispatchLabels.empty()) {
            out += resolver(flow.dispatchSpill);
        }
        return out + "return -3;\n}\n";
    }
};
// A failed linear lift may have interpreted constants or a table as instructions.
// Decode again from every legal entry and keep only disjoint, reachable runs.
struct ReachableCode {
    std::span<const Fragment> parts;
    RecoveryTargets targets;
    std::map<uint32_t, uint32_t> lengths{};
    void follow(const Instruction& ins, uint32_t pc) {
        if (ins.op.meta.category != ZYDIS_CATEGORY_COND_BR &&
            ins.op.meta.category != ZYDIS_CATEGORY_UNCOND_BR) {
            return;
        }
        if (ins.args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            targets.continuations.push_back(ins.target(pc));
            return;
        }
        // Never discard an unknown computed jump's potential destinations.
        if (ins.args[0].type == ZYDIS_OPERAND_TYPE_MEMORY &&
            ins.args[0].mem.index == ZYDIS_REGISTER_NONE) {
            return;
        }
        auto cases = targets.cases.find(pc);
        require(cases != targets.cases.end());
        targets.continuations.insert(targets.continuations.end(), cases->second.begin(),
                                     cases->second.end());
    }
    void walk(uint32_t pc) {
        auto part = std::ranges::find_if(parts, [pc](auto& p) { return p.contains(pc); });
        if (part == parts.end()) {
            return;
        }
        auto data = part->bytes.subspan(pc - part->start);
        Instruction ins;
        while (!data.empty() && !lengths.contains(pc)) {
            require(ins.decode(data));
            lengths.emplace(pc, ins.op.length);
            follow(ins, pc);
            if (ins.terminal() || ins.op.mnemonic == ZYDIS_MNEMONIC_HLT ||
                ins.op.mnemonic == ZYDIS_MNEMONIC_INT || ins.op.mnemonic == ZYDIS_MNEMONIC_INT1) {
                return;
            }
            pc += ins.op.length;
            data = data.subspan(ins.op.length);
        }
    }
    void collect(Fragment part, std::vector<Fragment>& result) const {
        auto it = lengths.lower_bound(part.start);
        while (it != lengths.end() && part.contains(it->first)) {
            auto begin = it->first, end = begin;
            do {
                end += it->second;
                ++it;
            } while (it != lengths.end() && it->first == end && part.contains(end));
            require(it == lengths.end() || it->first >= end);
            const auto offset = begin - part.start;
            require(end - begin <= part.bytes.size() - offset);
            result.push_back({part.bytes.subspan(offset, end - begin), begin});
        }
    }
    std::vector<Fragment> runs() {
        for (auto part : parts) {
            require(!part.bytes.empty() && part.bytes.size() <= UINT32_MAX - part.start);
            targets.continuations.push_back(part.start);
        }
        while (!targets.continuations.empty()) {
            auto pc = targets.continuations.back();
            targets.continuations.pop_back();
            walk(pc);
        }
        std::vector<Fragment> result;
        for (auto part : parts) {
            collect(part, result);
        }
        return result;
    }
};
} // namespace
Translation lift(xbox::Bytes bytes, uint32_t start) {
    const Fragment fragment{bytes, start};
    return lift(std::span(&fragment, 1));
}
static Translation linearLift(std::span<const Fragment> parts, uint32_t entry, MemoryPolicy memory,
                              std::span<const uint32_t> pads, auto& recovery) {
    Body body;
    body.continuations.insert(pads.begin(), pads.end());
    string_view problem = "decode";
    try {
        require(!parts.empty());
        for (const auto& fragment : parts) {
            body.append(fragment, parts, problem, memory);
        }
        problem = "branch boundary";
        if (body.indirect) {
            body.resolveSwitches(memory.image ? &recovery() : nullptr, parts);
        }
        return {body.finish(parts.front().start, entry, !memory.functions.empty()),
                {},
                body.lines.size(),
                body.descriptorStores};
    } catch (const Unsupported&) {
        return {{}, string(problem), body.lines.size()};
    }
}
static Translation liftAt(std::span<const Fragment> parts, uint32_t entry, auto&& recovery,
                          MemoryPolicy memory = {}, std::span<const uint32_t> pads = {}) {
    memory.allowFrame &= parts.size() == 1;
    std::optional<RecoveryTargets> targets;
    auto recover = [&]() -> const RecoveryTargets& {
        if (!targets) {
            targets = recovery();
        }
        return *targets;
    };
    auto original = linearLift(parts, entry, memory, pads, recover);
    if (original.failure.empty() || parts.empty()) {
        return original;
    }
    try {
        ReachableCode active{parts, recover()};
        active.targets.continuations.push_back(entry);
        auto filtered = active.runs();
        if (filtered.size() == parts.size() &&
            std::ranges::equal(filtered, parts, [](const auto& a, const auto& b) {
                return a.start == b.start && a.bytes.size() == b.bytes.size();
            })) {
            return original;
        }
        memory.allowFrame = false;
        auto pruned = linearLift(filtered, entry, memory, pads, recover);
        if (pruned.failure.empty()) {
            return pruned;
        }
    } catch (const Unsupported&) {
        // Preserve the first failure if control flow cannot be recovered safely.
    }
    return original;
}
Translation lift(std::span<const Fragment> parts) {
    return liftAt(parts, parts.empty() ? 0 : parts.front().start, [] { return RecoveryTargets{}; });
}
namespace {
struct LiftAudit {
    struct Step {
        uint32_t next, target;
        bool terminal, indirect, ignoreEnd, direct, call;
    };
    std::span<const Fragment> parts;
    LiftDiagnostics result{};
    std::map<uint32_t, Step> instructions{};
    std::set<uint32_t> labels{};
    void check(const Instruction& ins, uint32_t pc) {
        auto op = ZydisMnemonicGetString(ins.op.mnemonic);
        bool indirect = false;
        try {
            Emitter emitter{ins, ins.args, pc, pc + ins.op.length, parts, {}, indirect, labels, op};
            emitter.emit();
        } catch (const Unsupported&) {
            result.unsupported.emplace(pc, op);
        }
    }
    Step describe(const Instruction& ins, uint32_t pc, bool afterCall) const {
        auto kind = ins.op.meta.category;
        auto m = ins.op.mnemonic;
        bool branch = kind == ZYDIS_CATEGORY_COND_BR || kind == ZYDIS_CATEGORY_UNCOND_BR;
        bool call = kind == ZYDIS_CATEGORY_CALL;
        bool terminal = ins.terminal() || m == ZYDIS_MNEMONIC_HLT || m == ZYDIS_MNEMONIC_INT ||
                        m == ZYDIS_MNEMONIC_INT1;
        bool relative = (branch || call) && ins.args[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
                        ins.args[0].imm.is_relative;
        return {pc + ins.op.length,
                relative ? ins.target(pc) : 0,
                terminal,
                branch && !relative,
                call || (afterCall && m == ZYDIS_MNEMONIC_NOP),
                relative,
                call};
    }
    void decode(Fragment part, bool diagnose = true) {
        Instruction ins;
        bool afterCall = false;
        auto pc = part.start;
        while (!part.bytes.empty() && !instructions.contains(pc)) {
            if (!ins.decode(part.bytes)) {
                result.unsupported.emplace(pc, "decode");
                break;
            }
            if (diagnose) {
                check(ins, pc);
            }
            auto step = describe(ins, pc, afterCall);
            instructions.erase(instructions.lower_bound(pc), instructions.lower_bound(step.next));
            instructions.emplace(pc, step);
            afterCall = step.call;
            part.bytes = part.bytes.subspan(ins.op.length);
            pc += ins.op.length;
        }
    }
    // A linear decode can lose alignment in embedded data. Like decode_function_ext,
    // restart at branch targets and range-checked cases, stopping at an existing IP.
    void restart(uint32_t pc) {
        auto part = std::ranges::find_if(parts, [pc](auto f) { return f.contains(pc); });
        if (part == parts.end() || instructions.contains(pc)) {
            return;
        }
        auto next = instructions.lower_bound(pc);
        if (next != instructions.begin() && std::prev(next)->second.next > pc) {
            instructions.erase(std::prev(next));
        }
        decode({part->bytes.subspan(pc - part->start), pc}, false);
    }
    void align(const RecoveryTargets& targets) {
        std::set<uint32_t> tried;
        for (int pass = 0; pass < 8; ++pass) {
            std::vector<uint32_t> wanted;
            for (const auto& [pc, step] : instructions) {
                if (step.direct && !step.call && !targets.overlapsTable(pc, step.next, false)) {
                    wanted.push_back(step.target);
                }
            }
            targets.appendBounded(wanted);
            std::erase_if(wanted, [&](auto pc) {
                return instructions.contains(pc) || !tried.insert(pc).second;
            });
            if (wanted.empty()) {
                break;
            }
            for (auto pc : wanted) {
                restart(pc);
            }
        }
        std::erase_if(instructions, [&](const auto& item) {
            return targets.overlapsTable(item.first, item.second.next, true);
        });
    }
    void visit(const RecoveryTargets& targets) {
        auto work = targets.continuations;
        for (auto part : parts) {
            work.push_back(part.start);
        }
        while (!work.empty()) {
            auto pc = work.back();
            work.pop_back();
            auto it = instructions.find(pc);
            if (it == instructions.end() || !result.reachable.insert(pc).second) {
                continue;
            }
            const auto& step = it->second;
            if (step.indirect) {
                if (auto cases = targets.cases.find(pc); cases != targets.cases.end()) {
                    work.insert(work.end(), cases->second.begin(), cases->second.end());
                }
            } else if (step.direct && !step.call) {
                work.push_back(step.target);
            }
            if (!step.terminal) {
                work.push_back(step.next);
            }
        }
    }
};
} // namespace
LiftDiagnostics inspectLift(std::span<const Fragment> parts, const RecoveryTargets& targets,
                            std::span<const xbox::Function> functions) {
    LiftAudit audit{parts};
    for (auto part : parts) {
        audit.decode(part);
    }
    audit.visit(targets);
    for (auto pc : audit.result.reachable) {
        const auto& step = audit.instructions.at(pc);
        if (!step.terminal && !step.ignoreEnd && !audit.instructions.contains(step.next) &&
            !functionStart(functions, step.next)) {
            audit.result.fallOffs.push_back(step.next);
        }
    }
    return std::move(audit.result);
}
using Children = std::map<uint32_t, std::vector<xbox::Function>>;
static Children chainedFunctions(std::span<const xbox::Function> functions) {
    Children children;
    for (auto& f : functions) {
        if (!f.parent) {
            continue;
        }
        auto parent = f.parent;
        for (unsigned depth = 0; depth < 64; ++depth) {
            auto it = std::ranges::lower_bound(functions, parent, {}, &xbox::Function::begin);
            if (it == functions.end() || it->begin != parent) {
                break;
            }
            if (!it->parent) {
                children[parent].push_back(f);
                break;
            }
            parent = it->parent;
        }
    }
    return children;
}
static Translation group(const xbox::Image& image, const xbox::Function& f,
                         const Children& children, uint32_t entry, const InnerEntries& inside,
                         std::span<const uint32_t> pads,
                         std::span<const xbox::Function> functions) {
    auto first = image.bytes(f.begin, f.end - f.begin);
    auto it = children.find(f.begin);
    std::span<const xbox::Function> extra;
    if (it != children.end()) {
        extra = it->second;
    }
    auto recovery = [&] {
        auto targets = recoveryTargets(image, f, extra);
        if (auto aliases = inside.find(f.begin); aliases != inside.end()) {
            targets.continuations.insert(targets.continuations.end(), aliases->second.begin(),
                                         aliases->second.end());
        }
        return targets;
    };
    if (extra.empty()) {
        const Fragment fragment{first, f.begin};
        bool frame = !inside.contains(f.begin) && pads.empty();
        return liftAt({&fragment, 1}, entry, recovery, {&image, functions, frame}, pads);
    }
    std::vector<Fragment> parts = {{first, f.begin}};
    for (auto& child : extra) {
        parts.push_back({image.bytes(child.begin, child.end - child.begin), child.begin});
    }
    return liftAt(parts, entry, recovery, {&image, functions, false}, pads);
}
static void emitTable(std::ostream* output, const std::vector<uint32_t>& entries) {
    if (output) {
        *output << "const GuestEntry martini_entries[]={\n";
        for (auto rva : entries) {
            *output << format("{{{},fn_{}}},\n", rva, rva);
        }
        *output << "{0,0}};\n";
    }
}
// Match baremetal-recomp::check_image. Linear decoding includes embedded data;
// only reachable direct transfers and fall-throughs constitute hard errors.
struct ImageCheck {
    const xbox::Image& image;
    Coverage& report;
    std::unordered_set<uint32_t> starts{};
    void index(std::span<const xbox::Function> functions, const InnerEntries& inside,
               std::span<const uint32_t> seeds) {
        uint32_t end = 0;
        for (auto& f : functions) {
            if (f.begin < end) {
                report.findings.emplace(f.begin, "overlapping function extents");
            }
            end = f.end;
            if (!f.parent) {
                starts.insert(f.begin);
            }
        }
        for (auto& [owner, aliases] : inside) {
            starts.insert(aliases.begin(), aliases.end());
        }
        for (auto pc : seeds) {
            if (!starts.contains(pc)) {
                report.findings.emplace(pc, "runtime seed with no function or entry");
            }
        }
    }
    void switches(const LiftAudit& audit, const RecoveryTargets& targets) {
        for (auto& [pc, labels] : targets.cases) {
            for (auto dest : labels) {
                if (!audit.instructions.contains(dest) &&
                    std::ranges::any_of(audit.parts,
                                        [dest](auto part) { return part.contains(dest); })) {
                    report.findings.emplace(dest,
                                            format("table case on no instruction from {:#x}", pc));
                }
            }
        }
    }
    void edges(const LiftAudit& audit) {
        auto known = [&](uint32_t pc) {
            return audit.instructions.contains(pc) || starts.contains(pc);
        };
        for (auto pc : audit.result.reachable) {
            const auto& step = audit.instructions.at(pc);
            if (step.direct && !known(step.target)) {
                report.findings.emplace(step.target,
                                        format("unresolved direct target from {:#x}", pc));
            }
            if (step.terminal || step.ignoreEnd || known(step.next)) {
                continue;
            }
            const auto padding = image.bytes(step.next, 1);
            if (padding.empty() || padding.front() != 0xcc) {
                report.findings.emplace(step.next, format("falls off function from {:#x}", pc));
            }
        }
    }
    void check(const xbox::Function& owner, std::span<const xbox::Function> children,
               const InnerEntries& inside) {
        auto fragment = [&](const auto& f) -> Fragment {
            return {image.bytes(f.begin, f.end - f.begin), f.begin};
        };
        std::vector<Fragment> parts{fragment(owner)};
        std::ranges::transform(children, std::back_inserter(parts), fragment);
        LiftAudit audit{parts};
        for (auto part : parts) {
            audit.decode(part, false);
        }
        auto targets = recoveryTargets(image, owner, children);
        if (auto it = inside.find(owner.begin); it != inside.end()) {
            targets.continuations.insert(targets.continuations.end(), it->second.begin(),
                                         it->second.end());
        }
        audit.align(targets);
        audit.visit(targets);
        switches(audit, targets);
        edges(audit);
    }
};
struct Emission {
    const xbox::Image& image;
    std::ostream* output;
    std::span<const xbox::Function> functions;
    Children children;
    InnerEntries inside;
    Coverage report;
    std::vector<uint32_t> entries;
    std::set<uint32_t> emittedPads;
    void validate(std::span<const uint32_t> seeds) {
        ImageCheck check{image, report};
        check.index(functions, inside, seeds);
        for (const auto& f : functions) {
            if (!f.parent) {
                auto it = children.find(f.begin);
                check.check(f,
                            it == children.end() ? std::span<const xbox::Function>{} : it->second,
                            inside);
            }
        }
    }
    void emitGroup(const xbox::Function& f, bool innerOnly) {
        if (!innerOnly) {
            ++report.total;
            emit(f, f.begin);
        }
        if (auto extra = inside.find(f.begin); extra != inside.end()) {
            for (auto pc : extra->second) {
                emit(f, pc);
            }
        }
    }
    void emitPads(std::span<const uint32_t> pads, uint32_t start) {
        for (auto pad : pads) {
            if (pad == start || !emittedPads.insert(pad).second) {
                continue;
            }
            ++report.additional;
            if (output) {
                *output << format("static int fn_{}(GuestDispatch* d,GuestCpu* c){{\n"
                                  "if(!d->services || !d->services->resume)return -6;\n"
                                  "return d->services->resume(d,c,{});\n}}\n",
                                  pad, imageAddress(pad));
                entries.push_back(pad);
            }
        }
    }
    void emit(const xbox::Function& f, uint32_t pc) {
        auto pads = landingPads(image, f);
        emitPads(pads, f.begin);
        auto result = group(image, f, children, pc, inside, pads, functions);
        report.descriptorStores += result.descriptorStores;
        if (!result.failure.empty()) {
            ++report.failures[result.failure];
            report.findings.emplace(pc, "stub: " + result.failure);
            // Failed lifts still own their address, including interior entries.
            result.source =
                functionHead(pc, !functions.empty(), true) + "(void)d;(void)guest;return -2;\n}\n";
        } else if (pc != f.begin) {
            ++report.additional;
        } else {
            ++report.lifted;
            report.instructions += result.instructions;
        }
        if (output) {
            *output << result.source;
            entries.push_back(pc);
        }
    }
};
Coverage translate(const xbox::Image& image, std::span<const xbox::Function> functions,
                   std::ostream* output, LiftOptions options) {
    Emission unit{image,
                  output,
                  functions,
                  chainedFunctions(functions),
                  innerEntries(image, functions, options.seeds),
                  {},
                  {},
                  {}};
    if (options.validate || options.checkOnly) {
        unit.validate(options.seeds);
        if (options.checkOnly || !unit.report.findings.empty()) {
            unit.report.total = std::ranges::count(functions, 0u, &xbox::Function::parent);
            return std::move(unit.report);
        }
    }
    if (options.innerOnly) {
        unit.functions = {};
    }
    if (output) {
        *output << "#include \"cpu_translation/vector_lanes.h\"\n";
    }
    for (auto& f : functions) {
        if (f.parent) {
            continue;
        }
        unit.emitGroup(f, options.innerOnly);
    }
    std::ranges::sort(unit.entries);
    emitTable(output, unit.entries);
    return std::move(unit.report);
}
} // namespace martini::cpu
