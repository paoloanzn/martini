#pragma once
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace native {
// Finite numbers including -0/+0: use a signed integer order with -0 < +0.
// This transform is its own inverse. Native float min/max can lose the sign.
inline constexpr std::string_view orderedFloatHelpers = R"(
int fpKey(int x) { return x ^ ((x >> 31) & 0x7fffffff); }
int fpKey(float x) { return fpKey(as_type<int>(x)); }
uint fpMin(float a,float b) { return as_type<uint>(fpKey(min(fpKey(a),fpKey(b)))); }
uint fpMax(float a,float b) { return as_type<uint>(fpKey(max(fpKey(a),fpKey(b)))); }
uint fpMin3(float a,float b,float c) {
    return as_type<uint>(fpKey(min(min(fpKey(a),fpKey(b)),fpKey(c))));
}
uint fpMax3(float a,float b,float c) {
    return as_type<uint>(fpKey(max(max(fpKey(a),fpKey(b)),fpKey(c))));
}
uint fpMedian(float a,float b,float c) {
    int x=fpKey(a), y=fpKey(b), z=fpKey(c);
    return as_type<uint>(fpKey(max(min(x,y),min(max(x,y),z))));
}
)";
// Pure uint expressions in decoded source order; append the old destination
// for FMAC. The caller must rule out packed, SDWA, DPP and other modifiers,
// use safe Metal math (RNE, no contraction), and prove every FP32 input and
// intermediate/result is normal or signed zero. For float-to-integer casts
// the modified source must truncate into the destination range; no saturation.
inline std::optional<std::string> floatExpression(std::string_view op, std::span<const std::string> args,
                                                  unsigned absMask, unsigned negMask, unsigned omod,
                                                  bool clamp) {
    if (clamp || omod || args.empty() || args.size() > 3 || ((absMask | negMask) >> args.size()))
        return std::nullopt;
    for (const auto &arg : args)
        if (arg.empty())
            return std::nullopt;

    auto source = [&](unsigned i) {
        std::string bits = "(" + args[i] + ")";
        if (absMask & (1u << i))
            bits += " & 0x7fffffffu";
        if (negMask & (1u << i))
            bits = "(" + bits + ") ^ 0x80000000u";
        return "as_type<float>(" + bits + ")";
    };
    auto raw = [](const std::string &f) { return "as_type<uint>(" + f + ")"; };
    if (args.size() == 1) {
        if (op == "v_cvt_u32_f32")
            return "uint(" + source(0) + ")";
        if (op == "v_cvt_i32_f32")
            return raw("int(" + source(0) + ")");
        if (absMask || negMask)
            return std::nullopt;
        if (op == "v_cvt_f32_u32")
            return raw("float(" + args[0] + ")");
        if (op == "v_cvt_f32_i32")
            return raw("float(as_type<int>(" + args[0] + "))");
        return std::nullopt;
    }

    const auto a = source(0), b = source(1);
    if (args.size() == 3) {
        if (op == "v_min3_f32" || op == "v_max3_f32")
            return std::string(op == "v_min3_f32" ? "fpMin3(" : "fpMax3(") + a + ", " + b + ", " + source(2) +
                   ")";
        if (op == "v_med3_f32")
            return "fpMedian(" + a + ", " + b + ", " + source(2) + ")";
        if (op == "v_fma_f32" || (op == "v_fmac_f32" && !((absMask | negMask) & 4u)) ||
            ((op == "v_fmaak_f32" || op == "v_fmamk_f32") && !absMask && !negMask))
            return raw("fma(" + a + ", " + b + ", " + source(2) + ")");
        return std::nullopt;
    }
    if (op.starts_with("v_cmp_")) {
        std::string_view rel = op.substr(6);
        // Preserve the distinction between ordered LG and unordered NEQ.
        if (rel == "f_f32" || rel == "tru_f32")
            return rel == "f_f32" ? "0u" : "1u";
        if (rel == "o_f32" || rel == "u_f32")
            return std::string(rel == "o_f32" ? "uint(!(" : "uint((") + "isnan(" + a + ") || isnan(" + b +
                   ")))";
        bool invert = rel.starts_with("n");
        if (invert)
            rel.remove_prefix(1);
        if (rel == "lg_f32")
            return std::string(invert ? "uint(!(" : "uint((") + a + " < " + b + " || " + a + " > " + b + "))";
        std::string sign = rel == "lt_f32"   ? " < "
                           : rel == "le_f32" ? " <= "
                           : rel == "gt_f32" ? " > "
                           : rel == "ge_f32" ? " >= "
                           : rel == "eq_f32" ? " == "
                                             : "";
        if (sign.empty())
            return std::nullopt;
        return invert ? "uint(!(" + a + sign + b + "))" : "uint(" + a + sign + b + ")";
    }
    if (op == "v_max_f32" || op == "v_min_f32")
        return std::string(op == "v_max_f32" ? "fpMax(" : "fpMin(") + a + ", " + b + ")";
    if (op == "v_add_f32")
        return raw(a + " + " + b);
    if (op == "v_sub_f32")
        return raw(a + " - " + b);
    if (op == "v_subrev_f32")
        return raw(b + " - " + a);
    if (op == "v_mul_f32")
        return raw(a + " * " + b);
    if (op == "v_mul_legacy_f32")
        return raw("(" + a + " == 0.0f || " + b + " == 0.0f) ? 0.0f : " + a + " * " + b);
    return std::nullopt;
}
} // namespace native
