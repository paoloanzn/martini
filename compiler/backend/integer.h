#pragma once
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace native {
// One unmodified 32-bit result per lane. Supply pure uint expressions in ISA
// order, including a third (nonzero = true) predicate for either select.
// The caller handles flags, execution masks and any secondary results.
inline std::optional<std::string> integerExpression(std::string_view op, std::span<const std::string> args) {
    struct Rule {
        std::string_view scalar, vector, expression;
    };
    // A, B and C stand for consecutive sources. Keep wrapping arithmetic
    // unsigned; reinterpret only for signed comparisons, shifts and intrinsics.
    static constexpr Rule rules[] = {
        {"s_mov_b32", "v_mov_b32", "A"},
        {"s_not_b32", "v_not_b32", "~A"},
        {"s_brev_b32", "v_bfrev_b32", "reverse_bits(A)"},
        {"s_bcnt0_i32_b32", "", "popcount(~A)"},
        {"s_bcnt1_i32_b32", "", "popcount(A)"},
        {"", "v_bcnt_u32_b32", "popcount(A) + B"},
        {"s_and_b32", "v_and_b32", "A & B"},
        {"s_or_b32", "v_or_b32", "A | B"},
        {"s_xor_b32", "v_xor_b32", "A ^ B"},
        {"s_xnor_b32", "v_xnor_b32", "~(A ^ B)"},
        {"s_nand_b32", "", "~(A & B)"},
        {"s_nor_b32", "", "~(A | B)"},
        {"s_andn2_b32", "", "A & ~B"},
        {"s_orn2_b32", "", "A | ~B"},
        {"", "v_and_or_b32", "(A & B) | C"},
        {"", "v_or3_b32", "A | B | C"},
        {"", "v_xor3_b32", "A ^ B ^ C"},
        {"", "v_xad_u32", "(A ^ B) + C"},
        {"s_add_u32", "v_add_nc_u32", "A + B"},
        {"s_add_i32", "v_add_nc_i32", "A + B"},
        {"s_sub_u32", "v_sub_nc_u32", "A - B"},
        {"s_sub_i32", "v_sub_nc_i32", "A - B"},
        {"", "v_subrev_nc_u32", "B - A"},
        {"", "v_add3_u32", "A + B + C"},
        {"s_mul_i32", "v_mul_lo_i32", "A * B"},
        {"", "v_mul_lo_u32", "A * B"},
        {"s_mul_hi_u32", "v_mul_hi_u32", "mulhi(A, B)"},
        {"s_mul_hi_i32", "v_mul_hi_i32", "mulhi(as_type<int>(A), as_type<int>(B))"},
        {"", "v_mul_u32_u24", "(A & 0xffffffu) * (B & 0xffffffu)"},
        {"", "v_mad_u32_u24", "(A & 0xffffffu) * (B & 0xffffffu) + C"},
        {"s_lshl_b32", "", "A << (B & 31u)"},
        {"s_lshr_b32", "", "A >> (B & 31u)"},
        {"s_ashr_i32", "", "as_type<int>(A) >> (B & 31u)"},
        {"", "v_lshlrev_b32", "B << (A & 31u)"},
        {"", "v_lshrrev_b32", "B >> (A & 31u)"},
        {"", "v_ashrrev_i32", "as_type<int>(B) >> (A & 31u)"},
        {"s_lshl1_add_u32", "", "(A << 1u) + B"},
        {"s_lshl2_add_u32", "", "(A << 2u) + B"},
        {"s_lshl3_add_u32", "", "(A << 3u) + B"},
        {"s_lshl4_add_u32", "", "(A << 4u) + B"},
        {"", "v_lshl_add_u32", "(A << (B & 31u)) + C"},
        {"", "v_lshl_or_b32", "(A << (B & 31u)) | C"},
        {"", "v_add_lshl_u32", "(A + B) << (C & 31u)"},
        {"s_bfm_b32", "v_bfm_b32", "((1u << (A & 31u)) - 1u) << (B & 31u)"},
        {"", "v_bfi_b32", "(A & B) | (~A & C)"},
        // Scalar width is packed in bits 22:16; vector width is modulo 32.
        // Clip the field at bit 31 before zero/sign extension.
        {"s_bfe_u32", "", "extract_bits(A, B & 31u, min((B >> 16u) & 127u, 32u - (B & 31u)))"},
        {"s_bfe_i32", "", "extract_bits(as_type<int>(A), B & 31u, min((B >> 16u) & 127u, 32u - (B & 31u)))"},
        {"", "v_bfe_u32", "extract_bits(A, B & 31u, min(C & 31u, 32u - (B & 31u)))"},
        {"", "v_bfe_i32", "extract_bits(as_type<int>(A), B & 31u, min(C & 31u, 32u - (B & 31u)))"},
        {"s_min_u32", "v_min_u32", "min(A, B)"},
        {"s_max_u32", "v_max_u32", "max(A, B)"},
        {"s_min_i32", "v_min_i32", "min(as_type<int>(A), as_type<int>(B))"},
        {"s_max_i32", "v_max_i32", "max(as_type<int>(A), as_type<int>(B))"},
        {"s_cmp_eq_u32", "v_cmp_eq_u32", "A == B"},
        {"s_cmp_eq_i32", "v_cmp_eq_i32", "A == B"},
        {"s_cmp_lg_u32", "v_cmp_ne_u32", "A != B"},
        {"s_cmp_lg_i32", "v_cmp_ne_i32", "A != B"},
        {"s_cmp_lt_u32", "v_cmp_lt_u32", "A < B"},
        {"s_cmp_le_u32", "v_cmp_le_u32", "A <= B"},
        {"s_cmp_gt_u32", "v_cmp_gt_u32", "A > B"},
        {"s_cmp_ge_u32", "v_cmp_ge_u32", "A >= B"},
        {"s_cmp_lt_i32", "v_cmp_lt_i32", "as_type<int>(A) < as_type<int>(B)"},
        {"s_cmp_le_i32", "v_cmp_le_i32", "as_type<int>(A) <= as_type<int>(B)"},
        {"s_cmp_gt_i32", "v_cmp_gt_i32", "as_type<int>(A) > as_type<int>(B)"},
        {"s_cmp_ge_i32", "v_cmp_ge_i32", "as_type<int>(A) >= as_type<int>(B)"},
        {"s_cselect_b32", "", "C != 0u ? A : B"},
        {"", "v_cndmask_b32", "C != 0u ? B : A"},
    };
    if (op.empty())
        return std::nullopt;
    for (auto [scalar, vector, expr] : rules) {
        if (op != scalar && op != vector)
            continue;
        size_t count = expr.contains('C') ? 3 : expr.contains('B') ? 2 : 1;
        if (args.size() != count)
            return std::nullopt;
        std::string result = "uint(";
        for (char ch : expr) {
            if (ch >= 'A' && ch <= 'C') {
                const auto &arg = args[ch - 'A'];
                if (arg.empty())
                    return std::nullopt;
                result += "(" + arg + ")";
            } else {
                result += ch;
            }
        }
        return result + ")";
    }
    return std::nullopt;
}
} // namespace native
