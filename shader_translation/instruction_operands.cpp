#include "shader_translation/instruction_operands.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <ranges>
namespace martini::shader {
namespace {
using Name = std::string_view;
using enum Encoding;
constexpr auto vcc = 106u, exec = 126u, nullRegister = 125u;
bool oneOf(Name op, std::initializer_list<Name> list) {
    return std::ranges::find(list, op) != list.end();
}
bool bit(uint32_t word, unsigned i) {
    return (word >> i) & 1;
}
Operand s(unsigned id, unsigned n = 1) {
    return {Operand::scalar, uint8_t(n), id & 255};
}
Operand v(unsigned id, unsigned n = 1) {
    return {Operand::vector, uint8_t(n), id & 255};
}
Operand literal(unsigned value) {
    return {Operand::literal, 0, value};
}
Operand src(unsigned id, unsigned n, unsigned ext) {
    if (id <= 127) {
        return s(id, n);
    }
    if (id >= 256) {
        return v(id, n);
    }
    if (id == 255) {
        return literal(ext);
    }
    return {Operand::constant, 0, id};
}
unsigned width(Name suffix) {
    return oneOf(suffix, {"b64", "u64", "i64", "f64"}) ? 2 : 1;
}
unsigned dataSize(Name name) {
    unsigned n = 1;
    for (auto part : name | std::views::split('_')) {
        Name token(part.begin(), part.end());
        if (oneOf(token, {"dwordx2", "x2", "xy", "b64", "u64", "i64", "f64"})) {
            n = 2;
        } else if (oneOf(token, {"dwordx3", "xyz", "b96"})) {
            n = 3;
        } else if (oneOf(token, {"dwordx4", "xyzw", "b128"})) {
            n = 4;
        } else if (token == "dwordx8") {
            n = 8;
        } else if (token == "dwordx16") {
            n = 16;
        }
    }
    if (name.contains("cmpswap")) {
        n *= 2;
    }
    return name.contains("format_d16") ? (n + 1) / 2 : n;
}
std::array<unsigned, 3> scalarWidths(Name name) {
    if (oneOf(name, {"s_lshl_b64", "s_lshr_b64", "s_ashr_i64", "s_bfe_u64", "s_bfe_i64",
                     "s_bitcmp0_b64", "s_bitcmp1_b64"})) {
        return {2, 2, 1};
    }
    if (oneOf(name, {"s_bfm_b64", "s_bitset0_b64", "s_bitset1_b64", "s_bitreplicate_b64_b32"})) {
        return {2, 1, 1};
    }
    if (oneOf(name, {"s_bcnt0_i32_b64", "s_bcnt1_i32_b64", "s_ff0_i32_b64", "s_ff1_i32_b64",
                     "s_flbit_i32_b64", "s_flbit_i32_i64"})) {
        return {1, 2, 2};
    }
    auto n = width(name.substr(name.rfind('_') + 1));
    return {n, n, n};
}
struct Words {
    Encoding enc;
    unsigned opcode;
    Name name;
    unsigned lanes;
    uint32_t a, b;
    Bytes tail;
    ScalarAlu scalarImmediate() const {
        ScalarAlu out{};
        out.immediate = uint16_t(a);
        auto dest = s((a >> 16) & 127, 1 + (name == "s_call_b64"));
        if (enc == sopp || name == "s_version") {
            return out;
        }
        if (name == "s_setreg_imm32_b32") {
            out.src[0] = literal(b);
        } else if (name.starts_with("s_cmpk_") || name.starts_with("s_waitcnt_") ||
                   name == "s_setreg_b32") {
            out.src[0] = dest;
        } else {
            out.dst = dest;
        }
        return out;
    }
    ScalarAlu scalar() const {
        auto [dst, x, y] = scalarWidths(name);
        ScalarAlu out{};
        if (enc != sopc && !oneOf(name, {"s_setpc_b64", "s_rfe_b64"})) {
            out.dst = s(a >> 16 & 127, dst);
        }
        if (name != "s_getpc_b64") {
            out.src[0] = src(a & 255, x, b);
        }
        if (enc != sop1) {
            out.src[1] = src(a >> 8 & 255, y, b);
        }
        return out;
    }
    ScalarLoad load() const {
        auto data = a >> 6 & 127;
        bool probe = oneOf(name, {"s_atc_probe", "s_atc_probe_buffer"});
        auto base = s((a & 63) * 2,
                      (name.starts_with("s_buffer_") || name == "s_atc_probe_buffer") ? 4 : 2);
        ScalarLoad result{{}, base, s(b >> 25), int32_t(b << 11) >> 11, {}};
        if (probe) {
            result.data = literal(data);
            return result;
        }
        result.cache = {bit(a, 16), false, bit(a, 14)};
        if (!oneOf(name, {"s_gl1_inv", "s_dcache_inv", "s_dcache_wb"}) &&
            !name.starts_with("s_dcache_discard")) {
            result.data = s(data, oneOf(name, {"s_memtime", "s_memrealtime"}) ? 2 : dataSize(name));
        }
        return result;
    }
    Interpolate interpolate() const {
        auto input = name == "v_interp_mov_f32" ? Operand{Operand::constant, 0, a & 255} : v(a);
        return {v(a >> 18), input, {Operand::attribute, 0, ((a >> 10) & 63) | ((a >> 8 & 3) << 6)}};
    }
    bool returnsData() const {
        return name.contains("read") || name.contains("_rtn") ||
               oneOf(name, {"ds_swizzle_b32", "ds_permute_b32", "ds_bpermute_b32", "ds_append",
                            "ds_consume", "ds_ordered_count"});
    }
    bool usesData() const {
        return !name.contains("read") && !name.contains("src2") &&
               !oneOf(name,
                      {"ds_swizzle_b32", "ds_nop", "ds_append", "ds_consume", "ds_ordered_count",
                       "ds_gws_sema_v", "ds_gws_sema_p", "ds_gws_sema_release_all"});
    }
    DataShare dataShare() const {
        auto n = dataSize(name);
        bool pair =
            name.contains("_read2") || name.contains("_write2") || name.contains("_wrxchg2");
        DataShare result{};
        result.offset0 = uint8_t(a);
        result.offset1 = uint8_t(a >> 8);
        result.gds = bit(a, 17);
        if (returnsData()) {
            result.dst = v(b >> 24, n * (1 + pair));
        }
        if (!name.starts_with("ds_gws") && !name.contains("addtid") &&
            !oneOf(name, {"ds_nop", "ds_append", "ds_consume"})) {
            result.addr = v(b);
        }
        if (usesData()) {
            result.data[0] = v(b >> 8, n);
            if (pair || name.contains("cmpst") || name.contains("mskor")) {
                result.data[1] = v(b >> 16, n);
            }
        }
        return result;
    }
    BufferAccess buffer() const {
        bool offen = bit(a, 12), idxen = bit(a, 13), tfe = bit(b, 23);
        auto data = name.ends_with("_inv") ? Operand{} : v(b >> 8, dataSize(name) + tfe);
        return {data,
                v(b, 1 + (offen && idxen)),
                s((b >> 16 & 31) * 4, 4),
                src(b >> 24, 1, 0),
                uint16_t(a & 4095),
                offen,
                idxen,
                enc == mtbuf ? int(a >> 19 & 127) : -1,
                enc != mtbuf && bit(a, 16),
                tfe,
                {bit(a, 14), bit(b, 22), bit(a, 15)}};
    }
    FlatAccess flatMemory() const {
        auto base = b >> 16 & 127, n = dataSize(name);
        auto glc = bit(a, 16);
        bool isLoad = name.contains("_load_"), atomic = name.contains("_atomic_");
        FlatAccess out{};
        out.lds = bit(a, 13);
        out.cache = {glc, bit(a, 17), bit(a, 12)};
        if (enc == flat) {
            out.addr = v(b, 2);
            out.offset = a & 2047;
        } else {
            out.saddr = s(base, 1 + (enc == global));
            out.offset = int32_t(a << 20) >> 20;
            if (enc == global || base == nullRegister) {
                out.addr = v(b, 1 + (enc == global && base == nullRegister));
            }
        }
        if (isLoad || (atomic && glc)) {
            out.dst = v(b >> 24, atomic && name.contains("cmpswap") ? n / 2 : n);
        }
        if (!isLoad) {
            out.data = v(b >> 8, n);
        }
        return out;
    }
    static unsigned imageComponents(Name suffix, unsigned coords, unsigned grads, bool a16) {
        unsigned whole = 0, deriv = 0;
        bool g16 = false;
        for (auto part : suffix | std::views::split('_')) {
            Name token(part.begin(), part.end());
            if (oneOf(token, {"o", "b", "c"})) {
                ++whole;
            } else if (oneOf(token, {"d", "cd"})) {
                deriv = grads;
            } else if (oneOf(token, {"l", "cl"})) {
                ++coords;
            } else if (token == "g16") {
                g16 = true;
            }
        }
        return whole + 2 * (g16 ? (deriv + 1) / 2 : deriv) + (a16 ? (coords + 1) / 2 : coords);
    }
    unsigned addressSize(unsigned dim, bool a16) const {
        if (name == "image_bvh_intersect_ray") {
            return a16 ? 8 : 11;
        }
        if (name == "image_bvh64_intersect_ray") {
            return a16 ? 9 : 12;
        }
        if (name == "image_get_resinfo") {
            return 1;
        }
        constexpr unsigned coords[] = {1, 2, 3, 3, 2, 3, 3, 4};
        constexpr unsigned grads[] = {1, 2, 3, 2, 1, 2, 2, 2};
        if (name.starts_with("image_sample") || name.starts_with("image_gather4")) {
            return imageComponents(name.substr(12), coords[dim], grads[dim], a16);
        }
        auto total = coords[dim] + name.contains("_mip");
        return a16 ? (total + 1) / 2 : total;
    }
    ImageAccess image() const {
        ImageAccess out{};
        out.dim = a >> 3 & 7;
        out.dmask = a >> 8 & 15;
        out.a16 = bit(b, 30);
        out.d16 = bit(b, 31);
        out.unorm = bit(a, 12);
        out.r128 = bit(a, 15);
        out.tfe = bit(a, 16);
        out.lwe = bit(a, 17);
        out.cache = {bit(a, 13), bit(a, 25), bit(a, 7)};
        auto n = name.starts_with("image_gather4") ? 4 : std::max(1, std::popcount(out.dmask));
        out.data = v(b >> 8, (out.d16 ? (n + 1) / 2 : n) + (out.tfe || out.lwe));
        auto count = addressSize(out.dim, out.a16);
        if (a & 6) {
            out.addr[0] = v(b);
            for (unsigned i = 1; i < count; ++i) {
                out.addr.at(i) = v(i <= tail.size() ? tail[i - 1] : 0);
            }
        } else {
            out.addr[0] = v(b, count);
        }
        out.resource = s((b >> 16 & 31) * 4, out.r128 ? 4 : 8);
        if (name.starts_with("image_sample") || name.starts_with("image_gather4") ||
            name.starts_with("image_get_lod")) {
            out.sampler = s((b >> 21 & 31) * 4, 4);
        }
        return out;
    }
    Export exportValues() const {
        Export out{};
        out.target = a >> 4 & 63;
        out.compressed = bit(a, 10);
        out.done = bit(a, 11);
        out.vm = bit(a, 12);
        for (unsigned i = 0; i < 4; i++) {
            if (bit(a, i)) {
                out.src[i] = v(b >> (8 * (out.compressed ? i / 2 : i)));
            }
        }
        return out;
    }
    std::array<unsigned, 4> vectorWidths() const {
        if (oneOf(name, {"v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64"})) {
            return {2, 1, 2, 2};
        }
        if (oneOf(name, {"v_ldexp_f64", "v_trig_preop_f64", "v_cmp_class_f64", "v_cmpx_class_f64",
                         "v_qsad_pk_u16_u8", "v_mqsad_pk_u16_u8"})) {
            return {2, 2, 1, 2};
        }
        if (oneOf(name, {"v_mad_u64_u32", "v_mad_i64_i32"})) {
            return {2, 1, 1, 2};
        }
        if (name == "v_mqsad_u32_u8") {
            return {4, 2, 1, 4};
        }
        if (name == "v_frexp_exp_i32_f64") {
            return {1, 2, 2, 2};
        }
        auto last = name.rfind('_');
        auto n = width(name.substr(last + 1));
        if (name.starts_with("v_cvt_") && name.find('_', 6) == last) {
            return {width(name.substr(6, last - 6)), n, n, n};
        }
        return {n, n, n, n};
    }
    bool carryIn() const {
        return name.ends_with("_co_ci_u32") || name == "v_cndmask_b32";
    }
    Operand vectorDest(unsigned id, unsigned n) const {
        return oneOf(name, {"v_readlane_b32", "v_readfirstlane_b32"}) ? s(id) : v(id, n);
    }
    void subDword(VectorAlu& out) const {
        out.mode = VectorAlu::sdwa;
        out.srcSelect0 = b >> 16 & 7;
        out.srcSelect1 = b >> 24 & 7;
        out.signExtend = (b >> 19 & 1) | (b >> 26 & 2);
        out.neg = (b >> 20 & 1) | (b >> 27 & 2);
        out.absolute = (b >> 21 & 1) | (b >> 28 & 2);
        if (enc == vopc) {
            out.dstSelect = 6;
            if (bit(b, 15)) {
                out.dst = s(b >> 8 & 127, lanes);
            }
            return;
        }
        out.clamp = bit(b, 13);
        out.modifier = b >> 14 & 3;
        out.dstSelect = b >> 8 & 7;
        out.unused = b >> 11 & 3;
    }
    void permute(VectorAlu& out, unsigned kind) const {
        if (kind == 0xfa) {
            out.mode = VectorAlu::row;
            out.control = b >> 8 & 511;
            out.rowMask = b >> 28;
            out.bankMask = b >> 24 & 15;
            out.bound = bit(b, 19);
            out.fi = bit(b, 18);
            out.neg = (b >> 20 & 1) | (b >> 21 & 2);
            out.absolute = (b >> 21 & 1) | (b >> 22 & 2);
        } else {
            out.mode = VectorAlu::lanes;
            out.control = b >> 8;
            out.fi = kind == 0xea;
        }
    }
    void binary(VectorAlu& out) const {
        if (name.ends_with("mk_f32") || name.ends_with("mk_f16")) {
            out.src[2] = out.src[1];
            out.src[1] = literal(b);
        } else if (name.ends_with("ak_f32") || name.ends_with("ak_f16")) {
            out.src[2] = literal(b);
        }
        if (carryIn()) {
            out.src[2] = s(vcc, lanes);
        }
        if (name.ends_with("_co_ci_u32")) {
            out.carry = s(vcc, lanes);
        }
    }
    void compact(VectorAlu& out) const {
        auto x = a & 511, y = 256 + (a >> 9 & 255);
        auto widths = vectorWidths();
        if (x == 0xf9) {
            subDword(out);
            x = (b & 255) + (bit(b, 23) ? 0 : 256);
            if (bit(b, 31)) {
                y -= 256;
            }
        } else if (x == 0xfa || x == 0xe9 || x == 0xea) {
            permute(out, x);
            x = 256 + (b & 255);
        }
        out.src[0] = src(x, widths[1], b);
        if (enc == vop1) {
            out.dst = vectorDest(a >> 17, widths[0]);
            return;
        }
        out.src[1] = src(y, widths[2], b);
        if (enc == vop2) {
            out.dst = v(a >> 17, widths[0]);
            binary(out);
        } else if (!out.dst) {
            out.dst = s(name.starts_with("v_cmpx") ? exec : vcc, lanes);
        }
    }
    bool twoSources() const {
        return oneOf(name, {"v_add_f64",
                            "v_mul_f64",
                            "v_min_f64",
                            "v_max_f64",
                            "v_ldexp_f64",
                            "v_mul_lo_u32",
                            "v_mul_hi_u32",
                            "v_mul_lo_i32",
                            "v_mul_hi_i32",
                            "v_trig_preop_f64",
                            "v_lshlrev_b64",
                            "v_lshrrev_b64",
                            "v_ashrrev_i64",
                            "v_add_nc_u16",
                            "v_sub_nc_u16",
                            "v_mul_lo_u16",
                            "v_lshrrev_b16",
                            "v_ashrrev_i16",
                            "v_max_u16",
                            "v_max_i16",
                            "v_min_u16",
                            "v_min_i16",
                            "v_add_nc_i16",
                            "v_sub_nc_i16",
                            "v_add_co_u32",
                            "v_sub_co_u32",
                            "v_subrev_co_u32",
                            "v_pack_b32_f16",
                            "v_cvt_pknorm_i16_f16",
                            "v_cvt_pknorm_u16_f16",
                            "v_lshlrev_b16",
                            "v_interp_p1ll_f16",
                            "v_readlane_b32",
                            "v_writelane_b32",
                            "v_ldexp_f32",
                            "v_bfm_b32",
                            "v_bcnt_u32_b32",
                            "v_mbcnt_lo_u32_b32",
                            "v_mbcnt_hi_u32_b32",
                            "v_cvt_pknorm_i16_f32",
                            "v_cvt_pknorm_u16_f32",
                            "v_cvt_pk_u16_u32",
                            "v_cvt_pk_i16_i32",
                            "v_sub_nc_i32",
                            "v_add_nc_i32"});
    }
    bool secondaryResult() const {
        return oneOf(name, {"v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_add_co_ci_u32",
                            "v_sub_co_ci_u32", "v_subrev_co_ci_u32", "v_div_scale_f32",
                            "v_div_scale_f64", "v_mad_u64_u32", "v_mad_i64_i32"});
    }
    unsigned sourceCount() const {
        if (enc == vop3p) {
            return name.starts_with("v_pk_") && !name.contains("_fma_") && !name.contains("_mad_")
                       ? 2
                       : 3;
        }
        if (opcode < 0x100) {
            return 2;
        }
        if (opcode < 0x140) {
            return 2 + carryIn();
        }
        if (opcode >= 0x180 && opcode < 0x200) {
            return 1;
        }
        return twoSources() ? 2 : 3;
    }
    void vectorModifiers(VectorAlu& out) const {
        out.clamp = bit(a, 15);
        out.neg = b >> 29;
        if (enc == vop3p) {
            out.negHigh = a >> 8 & 7;
            out.select = a >> 11 & 7;
            out.selectHigh = (b >> 27 & 3) | (a >> 12 & 4);
        } else {
            out.modifier = b >> 27 & 3;
            if (secondaryResult()) {
                out.carry = s(a >> 8 & 127, lanes);
            } else {
                out.absolute = a >> 8 & 7;
                out.select = a >> 11 & 15;
            }
        }
    }
    void extended(VectorAlu& out) const {
        auto widths = vectorWidths();
        auto count = sourceCount();
        uint32_t imm = 0;
        if (tail.size() >= 4) {
            std::memcpy(&imm, tail.data(), 4);
        }
        for (unsigned i = 0; i < count; ++i) {
            auto id = b >> (9 * i) & 511;
            if (!i && name.starts_with("v_interp_")) {
                out.src[i] = {Operand::attribute, 0, id};
            } else {
                auto n = i == 2 && carryIn() ? lanes : widths[i + 1];
                out.src[i] = src(id, n, imm);
            }
        }
        vectorModifiers(out);
        out.dst = (enc == vop3 && opcode < 0x100) ? s(a, lanes) : vectorDest(a, widths[0]);
    }
    VectorAlu vector() const {
        VectorAlu out{};
        if (oneOf(name, {"v_nop", "v_pipeflush", "v_clrexcp"})) {
            return out;
        }
        if (enc == vop3 || enc == vop3p) {
            extended(out);
        } else {
            compact(out);
        }
        return out;
    }
    Fields fields() const {
        switch (enc) {
        case sop1:
        case sop2:
        case sopc:
            return scalar();
        case sopk:
        case sopp:
            return scalarImmediate();
        case smem:
            return load();
        case vop1:
        case vop2:
        case vopc:
        case vop3:
        case vop3p:
            return vector();
        case vintrp:
            return interpolate();
        case ds:
            return dataShare();
        case mubuf:
        case mtbuf:
            return buffer();
        case mimg:
            return image();
        case flat:
        case global:
        case scratch:
            return flatMemory();
        case Encoding::exp:
            return exportValues();
        }
        throw Error("unknown encoding");
    }
};
} // namespace
Fields operands(const Instruction& ins, Bytes code, bool wave64) {
    if (ins.offset > code.size() || ins.length == 0 ||
        ins.length > (code.size() - ins.offset) / 4) {
        throw Error("instruction truncated");
    }
    auto words = code.subspan(ins.offset, ins.length * 4);
    uint32_t pair[2]{};
    std::memcpy(pair, words.data(), std::min(sizeof pair, words.size()));
    auto tail = words.size() > 8 ? words.subspan(8) : Bytes{};
    return Words{ins.encoding, ins.opcode, ins.name(), 1u + wave64, pair[0], pair[1], tail}
        .fields();
}
} // namespace martini::shader
