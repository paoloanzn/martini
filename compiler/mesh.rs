//! Position-only meshlets. Prove the decoded program, not a particular
//! register table layout. Validate geometry spans at launch. Where a root
//! constant selects indirect indexing, direct draws require bit 28 clear.
use super::Record;
use super::pixel_ops::{load, s as scalar, sop, v, valu};
use winmac_shader::gfx10::{Fields, Operand, Operand::Literal as lit, Sdwa, Valu};
use winmac_shader::ir::{Exit, Program, Reg, Reg::S, Reg::V};
use winmac_shader::native::StageIo;
use winmac_shader::resource::{self, Address, Role, Source};
use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};
use winmac_shader::{HwStage, NativeProgram, ResourceType, RootType, io};

fn s(i: u8) -> Operand {
    scalar(i, 1)
}
fn pair(i: u8) -> Operand {
    scalar(i, 2)
}
fn k(i: u8) -> Operand {
    Operand::Const(128 + i)
}
const ALL: Operand = Operand::Const(193);
fn cmp(a: Operand, b: Operand) -> Fields {
    Fields::Sop {
        dst: None,
        src: vec![a, b],
        imm: None,
    }
}
fn setreg(imm: u16, value: u32) -> (&'static str, Fields) {
    (
        "s_setreg_imm32_b32",
        Fields::Sop {
            dst: None,
            src: vec![lit(value)],
            imm: Some(imm),
        },
    )
}
fn control(imm: u16) -> Fields {
    Fields::Sopp { imm }
}
fn buffer(reg: u8, dwords: u8, addr: u8, base: u8, indexed: bool) -> Fields {
    Fields::Buffer {
        data: Some(Operand::Vector { reg, dwords }),
        addr: v(addr),
        rsrc: scalar(base, 4),
        soffset: k(0),
        offset: 0,
        offen: !indexed,
        idxen: indexed,
        format: None,
        lds: false,
        tfe: false,
        cache: Default::default(),
    }
}
fn buffer_offset(mut fields: Fields, bytes: u16) -> Fields {
    if let Fields::Buffer { offset, .. } = &mut fields {
        *offset = bytes;
    }
    fields
}
fn typed_attribute(reg: u8, width: u8, fmt: u8) -> Fields {
    formatted(buffer(reg, width, reg, 8, false), fmt)
}
fn formatted(mut fields: Fields, fmt: u8) -> Fields {
    if let Fields::Buffer { format, .. } = &mut fields {
        *format = Some(fmt);
    }
    fields
}
fn indirect(data: Operand, base: Operand, offset: u8) -> Fields {
    Fields::Smem {
        data: Some(data),
        base,
        offset: 0,
        soffset: s(offset),
        cache: Default::default(),
    }
}
fn exp(target: u8, src: [Option<Operand>; 4]) -> Fields {
    Fields::Exp {
        target,
        src,
        compr: false,
        done: true,
        vm: false,
    }
}

// The compact affine schedule has one fewer preceding root argument.
// Keep register allocation, descriptor order and user-data layout coupled.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Projective,
    Selected,
    SelectedLinear,
    SelectedCascade,
    PackedSkin,
    PackedSkinLinear,
    PackedSkinCascade,
    Skin,
    CompactSkin,
    SkinAffine,
    SkinLinear,
    SkinCascade,
    Affine,
    CompactAffine,
    Cascade,
    WideCascade,
    Linear,
    Depth,
}
impl Variant {
    fn affine(self) -> bool {
        !matches!(self, Self::Projective | Self::Skin | Self::CompactSkin)
    }
    fn selected(self) -> bool {
        matches!(
            self,
            Self::Selected | Self::SelectedLinear | Self::SelectedCascade
        )
    }
    fn packed_skin(self) -> bool {
        matches!(
            self,
            Self::PackedSkin | Self::PackedSkinLinear | Self::PackedSkinCascade
        )
    }
    fn primitive_result(self) -> u8 {
        match self {
            Self::Selected | Self::PackedSkin | Self::PackedSkinLinear => 1,
            _ => self.primitive_regs()[0],
        }
    }
    fn skinned(self) -> bool {
        matches!(
            self,
            Self::Skin
                | Self::CompactSkin
                | Self::SkinAffine
                | Self::SkinLinear
                | Self::SkinCascade
                | Self::PackedSkin
                | Self::PackedSkinLinear
                | Self::PackedSkinCascade
        )
    }
    fn cascade(self) -> bool {
        matches!(
            self,
            Self::Cascade
                | Self::WideCascade
                | Self::SkinCascade
                | Self::SelectedCascade
                | Self::PackedSkinCascade
        )
    }
    fn cell_relative(self) -> bool {
        matches!(
            self,
            Self::Linear
                | Self::Depth
                | Self::SkinLinear
                | Self::SelectedLinear
                | Self::PackedSkinLinear
        )
    }
    fn has_uv(self) -> bool {
        self.cascade()
            || matches!(
                self,
                Self::Linear | Self::SkinLinear | Self::SelectedLinear | Self::PackedSkinLinear
            )
    }
    fn parameter_count(self) -> usize {
        if self.has_uv() {
            2
        } else {
            usize::from(self == Self::Depth)
        }
    }
    // Depth omits the second root constant, placing the heap immediately
    // after the flags. Its raw descriptor is still in user words 11:12.
    fn constant_words(self) -> u8 {
        if self == Self::Depth { 1 } else { 2 }
    }

    fn compact(self) -> bool {
        matches!(
            self,
            Self::CompactAffine
                | Self::Cascade
                | Self::CompactSkin
                | Self::SkinCascade
                | Self::SelectedCascade
                | Self::PackedSkinCascade
        )
    }
    fn raw_user(self) -> u8 {
        if self.compact() { 10 } else { 11 }
    }
    fn meshlet_site(self) -> usize {
        match self {
            Self::Skin | Self::CompactSkin | Self::SkinLinear | Self::SkinAffine => 12,
            Self::SkinCascade | Self::SelectedCascade => 10,
            Self::SelectedLinear => 13,
            Self::PackedSkin => 8,
            Self::PackedSkinLinear => 12,
            Self::PackedSkinCascade => 10,
            Self::Linear | Self::WideCascade => 9,
            Self::Cascade | Self::Depth => 6,
            Self::CompactAffine => 4,
            _ => 7,
        }
    }
    fn meshlet_base(self) -> u8 {
        match self {
            Self::Projective | Self::Skin | Self::CompactSkin => 32,
            Self::Affine | Self::Linear | Self::Depth | Self::WideCascade => 16,
            Self::CompactAffine
            | Self::Cascade
            | Self::Selected
            | Self::SelectedLinear
            | Self::SelectedCascade
            | Self::PackedSkin
            | Self::PackedSkinLinear
            | Self::PackedSkinCascade => 24,
            Self::SkinAffine | Self::SkinLinear | Self::SkinCascade => 20,
        }
    }
    fn object_base(self) -> u8 {
        match self {
            Self::Skin | Self::CompactSkin | Self::Selected | Self::SelectedCascade => 0,
            Self::SelectedLinear => 32,
            Self::PackedSkin | Self::PackedSkinLinear | Self::PackedSkinCascade => 8,
            Self::Projective
            | Self::Linear
            | Self::Depth
            | Self::SkinAffine
            | Self::SkinLinear
            | Self::SkinCascade => 4,
            Self::Affine | Self::WideCascade => 20,
            Self::CompactAffine | Self::Cascade => 16,
        }
    }
    // Shift of the final transform and the shared allocation/export suffix.
    fn extra(self) -> usize {
        match self {
            Self::Skin | Self::CompactSkin | Self::SkinAffine => 4,
            Self::Selected => 13,
            Self::PackedSkin => 12,
            Self::PackedSkinLinear => 15,
            Self::PackedSkinCascade => 18,
            Self::SelectedLinear => 16,
            Self::SelectedCascade => 19,
            Self::SkinLinear => 7,
            Self::SkinCascade => 10,
            Self::Linear => 3,
            Self::Cascade | Self::WideCascade => 6,
            _ => 0,
        }
    }
    fn position_base(self) -> u8 {
        match self {
            Self::Linear | Self::SkinLinear | Self::PackedSkin => 9,
            Self::PackedSkinLinear | Self::PackedSkinCascade => 15,
            Self::Cascade | Self::WideCascade | Self::SkinCascade => 7,
            Self::Depth | Self::Selected => 5,
            Self::SelectedLinear | Self::SelectedCascade => 14,
            _ => 1,
        }
    }
    // Packed primitive, temporary indices (second, third, first), and
    // destination for the masked third index during unpacking.
    fn primitive_regs(self) -> [u8; 5] {
        match self {
            Self::Linear | Self::SkinLinear => [3, 4, 8, 13, 14],
            Self::Selected => [9, 1, 2, 3, 1],
            Self::PackedSkin => [5, 1, 2, 3, 1],
            Self::PackedSkinLinear => [7, 1, 2, 3, 1],
            Self::PackedSkinCascade => [3, 4, 5, 6, 3],
            Self::SelectedLinear | Self::SelectedCascade => [3, 4, 5, 6, 5],
            Self::Depth => [4, 9, 10, 11, 10],
            Self::Cascade | Self::WideCascade | Self::SkinCascade => [11, 12, 13, 14, 13],
            _ => [5, 6, 7, 8, 7],
        }
    }
    fn count_regs(self) -> (u8, u8) {
        match self {
            Self::Selected | Self::SelectedCascade => (20, 23),
            Self::SelectedLinear => (40, 43),
            Self::PackedSkin | Self::PackedSkinLinear | Self::PackedSkinCascade => (28, 31),
            Self::Linear | Self::Depth | Self::SkinLinear => (44, 48),
            Self::Projective
            | Self::Skin
            | Self::CompactSkin
            | Self::SkinAffine
            | Self::SkinCascade => (36, 40),
            Self::Affine | Self::WideCascade => (24, 28),
            Self::CompactAffine | Self::Cascade => (20, 28),
        }
    }
    fn heap_offset(self) -> u8 {
        match self {
            Self::Linear | Self::WideCascade => 2,
            Self::Cascade => 0,
            Self::CompactAffine | Self::Depth => 4,
            _ => 6,
        }
    }
}

// A block must have exactly the indicated instructions. Fields equality
// includes operand widths, modifiers, SDWA, cache flags and branch immediates.
fn check_block(p: &Program, index: usize, ops: &[(&str, Fields)]) -> Option<()> {
    let insts = &p.blocks.get(index)?.insts;
    (insts.len() == ops.len()
        && insts
            .iter()
            .zip(ops)
            .all(|(i, (op, fields))| i.name() == *op && &i.fields == fields))
    .then_some(())
}

fn code(p: &Program, variant: Variant, [geometry, object, view]: [i32; 3]) -> Option<()> {
    let block = |index: usize, ops: &[(&str, Fields)]| check_block(p, index, ops);
    let exec = pair(126);
    let vcc = pair(106);
    let table = pair(10);
    let meshlets = scalar(variant.meshlet_base(), 4);
    let vertices = scalar(0, 4);
    let (saved, triangles) = variant.count_regs();
    let vertex_count = s(saved + 2);
    let stream_base = s(saved + 3);
    let triangle_count = s(triangles);
    let depth = variant == Variant::Depth;
    let flags = s(variant.raw_user() + 10);
    let lane = v(0);
    // Two Wave64 waves. v5 is the group base, s3[27:24] the wave index.
    // Preserve the root SRV pointer and build its raw-buffer descriptor.
    if variant.has_uv() {
        parameter_inputs(p, variant, geometry)?;
    } else if variant.compact() {
        block(
            0,
            &[
                ("s_mov_b32", sop(s(10), &[s(17)])),
                ("s_mov_b64", sop(exec, &[ALL])),
                ("s_mov_b32", sop(s(11), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(lane, &[ALL, k(0)])),
                ("s_load_dwordx4", load(meshlets, table, geometry)),
                ("v_readfirstlane_b32", valu(s(0), &[v(5)])),
                ("s_bfe_u32", sop(s(1), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(2), &[ALL])),
                ("v_mbcnt_hi_u32_b32", valu(lane, &[ALL, lane])),
                ("s_lshr_b32", sop(s(12), &[s(0), k(7)])),
                ("s_mov_b32", sop(s(0), &[s(18)])),
                ("v_lshl_add_u32", valu(lane, &[s(1), k(6), lane])),
                ("s_or_b32", sop(s(1), &[s(19), lit(1 << 16)])),
                ("s_and_b32", sop(s(3), &[flags, lit(1 << 28)])),
                ("s_cmp_eq_u32", cmp(s(3), k(0))),
                ("s_mov_b32", sop(s(3), &[lit(285298604)])),
                ("s_cbranch_scc0", control(9)),
            ],
        )?;
    } else {
        let setup = [
            ("s_mov_b32", sop(s(4), &[s(23)])),
            ("s_mov_b32", sop(s(1), &[s(20)])),
            ("s_mov_b32", sop(s(0), &[s(19)])),
            ("s_mov_b32", sop(s(10), &[s(17)])),
            ("s_mov_b64", sop(exec, &[ALL])),
            ("s_mov_b32", sop(s(11), &[k(0)])),
            ("v_mbcnt_lo_u32_b32", valu(lane, &[ALL, k(0)])),
            ("s_load_dwordx4", load(meshlets, table, geometry)),
            ("v_readfirstlane_b32", valu(s(2), &[v(5)])),
            ("s_bfe_u32", sop(s(3), &[s(3), lit(0x40018)])),
            ("v_mbcnt_hi_u32_b32", valu(lane, &[ALL, lane])),
            ("s_lshr_b32", sop(s(12), &[s(2), k(7)])),
            ("s_or_b32", sop(s(1), &[s(20), lit(1 << 16)])),
            ("s_mov_b32", sop(s(2), &[ALL])),
            ("v_lshl_add_u32", valu(lane, &[s(3), k(6), lane])),
            ("s_and_b32", sop(s(3), &[flags, lit(1 << 28)])),
            ("s_cmp_eq_u32", cmp(s(3), k(0))),
            ("s_mov_b32", sop(s(3), &[lit(285298604)])),
            ("s_cbranch_scc0", control(9)),
        ];
        // Depth already receives the heap in s22. The others save s23.
        block(0, &setup[usize::from(depth)..])?;
    }
    // Direct indexing selects meshlet zero (not an empty group) on overflow.
    let first = if variant.has_uv() { 0 } else { 4 };
    let index = s(first);
    let (group, relative, heap_base) = match variant {
        Variant::Linear | Variant::WideCascade => (s(6), s(4), 0),
        Variant::Cascade => (s(4), s(5), 22),
        Variant::CompactAffine | Variant::Depth => (s(12), s(8), 22),
        _ => (s(12), s(8), 4),
    };
    let indirect_index = if variant == Variant::Cascade {
        group
    } else {
        relative
    };
    block(
        1,
        &[
            ("s_buffer_load_dword", load(index, meshlets, 0)),
            ("s_and_b32", sop(index, &[index, lit(0x1ffff)])),
            ("s_cmp_gt_u32", cmp(index, group)),
            ("s_cselect_b32", sop(index, &[group, k(0)])),
            (
                "s_branch",
                control(
                    if variant.cell_relative() || variant == Variant::WideCascade {
                        18
                    } else {
                        19
                    },
                ),
            ),
        ],
    )?;
    // The alternate arm indexes the resource heap. Check it too, but do
    // not turn a dynamic descriptor into a static binding in the candidate.
    let offset = s(variant.heap_offset());
    block(
        2,
        &[
            ("s_and_b32", sop(offset, &[flags, lit(1023)])),
            ("s_mov_b32", sop(s(heap_base + 1), &[k(0)])),
            ("s_lshl_b32", sop(offset, &[offset, k(5)])),
            ("s_lshr_b32", sop(relative, &[flags, k(6)])),
            (
                "s_load_dwordx4",
                indirect(scalar(first, 4), pair(heap_base), variant.heap_offset()),
            ),
            ("s_and_b32", sop(relative, &[relative, lit(0x1ffff0)])),
            ("s_add_i32", sop(indirect_index, &[relative, group])),
            ("v_mov_b32", valu(v(1), &[indirect_index])),
            ("buffer_load_format_x", buffer(1, 1, 1, first, true)),
            ("v_readfirstlane_b32", valu(index, &[v(1)])),
            ("s_and_b32", sop(index, &[index, lit(65535)])),
        ],
    )?;
    // Header at 12 + 16 * meshlet. Bits 0..6 and 7..13 are counts
    // minus one. Bits 14 and 15 extend the two stream offsets.
    let header = first + 2;
    let address = if variant.has_uv() && !variant.compact() {
        14
    } else {
        header
    };
    let lo = s(header);
    let hi = s(header + 1);
    let tmp = s(first + 4);
    let bits = s(first + 5);
    block(
        3,
        &[
            ("s_lshl_b32", sop(lo, &[index, k(4)])),
            ("s_buffer_load_dwordx2", load(pair(first), meshlets, 0)),
            ("s_or_b32", sop(s(address), &[lo, k(12)])),
            ("s_mov_b64", sop(pair(saved), &[exec])),
            (
                "s_buffer_load_dwordx2",
                indirect(pair(header), meshlets, address),
            ),
            ("s_lshl_b32", sop(tmp, &[index, k(4)])),
            ("s_mov_b32", sop(index, &[lit(1 << 16)])),
            ("s_and_b32", sop(tmp, &[tmp, lit(0x1ffff0)])),
            ("s_and_b32", sop(vertex_count, &[lo, lit(127)])),
            ("s_lshl_b32", sop(bits, &[lo, k(1)])),
            ("s_bfe_u32", sop(triangle_count, &[lo, lit(0x70007)])),
            ("s_lshr_b32", sop(s(triangles + 1), &[hi, k(16)])),
            ("s_add_i32", sop(vertex_count, &[vertex_count, k(1)])),
            ("s_and_b32", sop(s(triangles + 2), &[bits, index])),
            ("s_or_b32", sop(stream_base, &[tmp, k(12)])),
            ("v_cmpx_gt_u32", valu(exec, &[vertex_count, lane])),
            (
                "s_cbranch_execz",
                control(match variant {
                    Variant::Linear => 169,
                    Variant::Depth => 151,
                    Variant::Cascade | Variant::WideCascade => 148,
                    Variant::Projective => 110,
                    _ => 113,
                }),
            ),
        ],
    )?;
    if !variant.has_uv() {
        // Read a 16-bit vertex remap, then the packed position. SDWA picks
        // the unsigned high word; the permutation and FMAs are not generic casts.
        let mut decode = vec![
            ("s_lshl_b32", sop(s(6), &[s(6), k(2)])),
            ("s_and_b32", sop(s(7), &[s(7), lit(65535)])),
            ("s_and_b32", sop(s(4), &[s(6), s(4)])),
            ("s_lshl_b32", sop(s(5), &[s(5), k(2)])),
            ("s_or_b32", sop(s(4), &[s(4), s(7)])),
            ("s_buffer_load_dword", load(s(8), vertices, 0)),
            ("s_lshl_b32", sop(s(4), &[s(4), k(1)])),
            ("s_add_i32", sop(s(4), &[s(4), stream_base])),
            ("s_add_i32", sop(s(4), &[s(4), s(5)])),
            ("v_lshl_add_u32", valu(v(1), &[lane, k(1), s(4)])),
            ("s_buffer_load_dwordx4", load(scalar(4, 4), vertices, 96)),
            ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
            ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
            (
                "buffer_load_dword",
                buffer(2, 1, 2, variant.meshlet_base(), false),
            ),
            ("v_and_b32", valu(v(1), &[k(1), v(1)])),
            ("s_lshr_b32", sop(s(9), &[s(8), k(3)])),
            ("s_lshr_b32", sop(s(8), &[s(8), k(7)])),
            ("s_and_b32", sop(s(9), &[s(9), k(60)])),
            ("v_cmp_eq_u32", valu(vcc, &[k(1), v(1)])),
            ("s_and_b32", sop(s(8), &[s(8), lit(0x1fffffc)])),
            ("s_cmp_eq_u32", cmp(s(7), k(0))),
            ("v_lshrrev_b32", valu(v(3), &[k(16), v(2)])),
            ("v_and_b32", valu(v(2), &[lit(65535), v(2)])),
            ("v_cndmask_b32", valu(v(1), &[v(2), v(3), vcc])),
            ("v_mad_u32_u24", valu(v(1), &[s(9), v(1), s(8)])),
        ];
        let high_word = |dst, src| {
            Fields::Valu(Valu {
                dst: Some(dst),
                src: vec![src],
                sdwa: Some(Sdwa {
                    dst_sel: 6,
                    dst_unused: 0,
                    src_sel: [5, 0],
                    sext: 0,
                }),
                ..Valu::default()
            })
        };
        let (x, y, z, tmp) = if depth {
            decode.extend([
                ("buffer_load_dwordx2", buffer(1, 2, 1, 0, false)),
                ("s_buffer_load_dwordx4", load(vertices, vertices, 112)),
                ("v_lshlrev_b32", valu(v(4), &[k(8), v(2)])),
                ("v_lshrrev_b32", valu(v(3), &[k(8), v(1)])),
                ("v_perm_b32", valu(v(1), &[v(4), v(1), lit(201721088)])),
                ("v_cvt_f32_u32", valu(v(3), &[v(3)])),
                ("v_cvt_f32_u32", valu(v(1), &[v(1)])),
                ("v_fma_f32", valu(v(3), &[v(3), s(0), s(4)])),
                ("v_fma_f32", valu(v(4), &[v(1), s(1), s(5)])),
                ("v_cvt_f32_u32", high_word(v(1), v(2))),
                ("v_fma_f32", valu(v(5), &[v(1), s(2), s(6)])),
            ]);
            (v(3), v(4), v(5), v(1))
        } else {
            decode.extend([
                ("buffer_load_dwordx2", buffer(2, 2, 1, 0, false)),
                ("s_buffer_load_dwordx4", load(vertices, vertices, 112)),
                ("v_lshlrev_b32", valu(v(4), &[k(8), v(3)])),
                ("v_lshrrev_b32", valu(v(1), &[k(8), v(2)])),
                ("v_cvt_f32_u32", high_word(v(3), v(3))),
                ("v_perm_b32", valu(v(2), &[v(4), v(2), lit(201721088)])),
                ("v_cvt_f32_u32", valu(v(1), &[v(1)])),
                ("v_fma_f32", valu(v(3), &[v(3), s(2), s(6)])),
                ("v_cvt_f32_u32", valu(v(2), &[v(2)])),
                ("v_fma_f32", valu(v(1), &[v(1), s(0), s(4)])),
                ("v_fma_f32", valu(v(2), &[v(2), s(1), s(5)])),
            ]);
            (v(1), v(2), v(3), v(4))
        };
        decode.push(("s_cbranch_scc1", control(9)));
        block(4, &decode)?;
        block(
            5,
            &[
                ("s_cmp_eq_u32", cmp(s(7), k(1))),
                ("s_cselect_b64", sop(pair(0), &[exec, k(0)])),
                ("v_cndmask_b32", valu(tmp, &[x, y, pair(0)])),
                ("v_cndmask_b32", valu(y, &[y, z, pair(0)])),
                ("v_cndmask_b32", valu(x, &[z, x, pair(0)])),
                ("v_mov_b32", valu(z, &[tmp])),
            ],
        )?;
    }
    let extra = variant.extra();
    let transforms = if variant.cell_relative() {
        linear_transform(variant, object, view)
    } else if variant.affine() {
        affine_transform(variant, object, view)
    } else {
        projective_transform(object, view)
    };
    check_block(p, 6 + extra, &transforms)?;
    allocation_exports(p, variant)
}

fn allocation_exports(p: &Program, variant: Variant) -> Option<()> {
    let extra = variant.extra();
    let exec = pair(126);
    let lane = v(0);
    let (saved, triangles) = variant.count_regs();
    let stream_base = s(saved + 3);
    let triangle_count = s(triangles);
    let block = |b: usize, ops: &[(&str, Fields)]| check_block(p, b + extra, ops);
    let packed = variant.primitive_regs()[0];
    let [tri, y, z, _, high] = variant.primitive_regs().map(v);
    block(
        7,
        &[
            ("s_mov_b64", sop(exec, &[pair(saved)])),
            ("s_add_i32", sop(triangle_count, &[triangle_count, k(1)])),
            ("s_or_b32", sop(s(2), &[s(triangles + 2), s(triangles + 1)])),
            ("s_mov_b64", sop(pair(0), &[exec])),
            ("v_cmpx_gt_u32", valu(exec, &[triangle_count, lane])),
            ("s_cbranch_execz", control(17)),
        ],
    )?;
    // Expand 3 packed seven-bit indices into the three ten-bit export fields.
    block(
        8,
        &[
            ("v_add_nc_u32", valu(tri, &[s(2), lane])),
            ("v_lshl_add_u32", valu(tri, &[tri, k(2), stream_base])),
            (
                "buffer_load_dword",
                buffer(packed, 1, packed, variant.meshlet_base(), false),
            ),
            ("v_lshlrev_b32", valu(y, &[k(3), tri])),
            ("v_lshlrev_b32", valu(z, &[k(6), tri])),
            ("v_and_b32", valu(tri, &[lit(127), tri])),
            ("v_and_b32", valu(y, &[lit(127 << 10), y])),
            ("v_and_b32", valu(high, &[lit(127 << 20), z])),
            ("v_or3_b32", valu(tri, &[tri, y, high])),
        ],
    )?;
    count_exports(p, variant)
}

fn count_exports(p: &Program, variant: Variant) -> Option<()> {
    let (saved, triangles) = variant.count_regs();
    let vertex_count = s(saved + 2);
    let triangle_count = s(triangles);
    let exec = pair(126);
    let vcc = pair(106);
    let lane = v(0);
    let block = |b: usize, ops: &[(&str, Fields)]| check_block(p, b + variant.extra(), ops);
    let [tri, y, z, x, _] = variant.primitive_regs().map(v);
    let result = v(variant.primitive_result());
    let depth = variant == Variant::Depth;
    let limit = if variant.packed_skin()
        || variant.cell_relative()
        || matches!(variant, Variant::Affine | Variant::WideCascade)
    {
        s(6)
    } else {
        s(14)
    };
    // Check the invalid-count path as well as the group-lane-zero request.
    block(
        9,
        &[
            ("s_mov_b64", sop(exec, &[pair(0)])),
            ("s_cmp_eq_u32", cmp(vertex_count, k(0))),
            (
                "s_movk_i32",
                Fields::Sop {
                    dst: Some(limit),
                    src: vec![],
                    imm: Some(128),
                },
            ),
            ("s_cselect_b64", sop(pair(0), &[exec, k(0)])),
            ("s_cmp_eq_u32", cmp(triangle_count, k(0))),
            ("s_cselect_b64", sop(pair(2), &[exec, k(0)])),
            ("s_cmp_lt_u32", cmp(limit, vertex_count)),
            ("s_cselect_b64", sop(pair(4), &[exec, k(0)])),
            ("s_cmp_lt_u32", cmp(limit, triangle_count)),
            ("s_cselect_b64", sop(pair(6), &[exec, k(0)])),
            ("s_or_b64", sop(pair(0), &[pair(0), pair(2)])),
            ("s_or_b64", sop(pair(2), &[pair(4), pair(6)])),
            ("s_or_b64", sop(pair(0), &[pair(2), pair(0)])),
            ("v_cndmask_b32", valu(y, &[k(0), k(1), pair(0)])),
            ("v_readfirstlane_b32", valu(s(0), &[y])),
            ("s_and_b32", sop(s(0), &[k(1), s(0)])),
            ("s_cmp_eq_u32", cmp(s(0), k(1))),
            ("s_mov_b64", sop(pair(0), &[exec])),
            ("s_cselect_b64", sop(pair(2), &[exec, k(0)])),
            ("v_cndmask_b32", valu(y, &[vertex_count, k(1), pair(2)])),
            ("v_cndmask_b32", valu(z, &[triangle_count, k(1), pair(2)])),
            ("s_xor_b64", sop(pair(4), &[pair(2), ALL])),
            ("v_readfirstlane_b32", valu(s(6), &[y])),
            ("v_readfirstlane_b32", valu(s(7), &[z])),
            ("v_cmpx_eq_u32", valu(exec, &[k(0), lane])),
            ("s_cbranch_execz", control(13)),
        ],
    )?;
    block(
        10,
        &[
            ("s_lshl_b32", sop(s(7), &[s(7), k(12)])),
            ("s_andn2_b64", sop(vcc, &[exec, pair(2)])),
            ("s_or_b32", sop(s(6), &[s(7), s(6)])),
            ("s_mov_b32", sop(s(124), &[s(6)])),
            ("s_sendmsg", control(9)),
            ("s_cbranch_vccnz", control(6)),
        ],
    )?;
    let primitive = |r| exp(20, [Some(r), None, None, None]);
    block(
        11,
        &[
            ("s_barrier", control(0)),
            ("v_bfrev_b32", valu(y, &[k(1)])),
            ("exp", exp(12, [None; 4])),
            ("exp", primitive(y)),
        ],
    )?;
    block(
        12,
        &[
            ("s_mov_b64", sop(exec, &[pair(0)])),
            ("s_barrier", control(0)),
            ("v_cmp_gt_u32", valu(vcc, &[triangle_count, lane])),
            ("s_and_b64", sop(pair(0), &[vcc, pair(4)])),
            ("s_and_saveexec_b64", sop(pair(6), &[pair(0)])),
            ("s_cbranch_execz", control(18)),
        ],
    )?;
    // Cull the primitive (bit 31) if any index is >= vertex_count.
    block(
        13,
        &[
            ("v_bfe_u32", valu(y, &[tri, k(10), k(10)])),
            ("v_bfe_u32", valu(z, &[tri, k(20), k(10)])),
            ("v_and_b32", valu(x, &[lit(1023), tri])),
            ("v_cmp_le_u32", valu(vcc, &[vertex_count, y])),
            ("v_cmp_le_u32", valu(pair(2), &[vertex_count, z])),
            ("v_cmp_le_u32", valu(pair(0), &[vertex_count, x])),
            ("s_or_b64", sop(pair(2), &[vcc, pair(2)])),
            ("s_or_b64", sop(pair(0), &[pair(0), pair(2)])),
            ("v_cndmask_b32", valu(result, &[tri, lit(1 << 31), pair(0)])),
            ("exp", primitive(result)),
        ],
    )?;
    block(
        14,
        &[
            ("s_mov_b64", sop(exec, &[pair(6)])),
            ("v_cmp_gt_u32", valu(vcc, &[vertex_count, lane])),
            ("s_and_b64", sop(pair(0), &[vcc, pair(4)])),
            ("s_and_saveexec_b64", sop(pair(0), &[pair(0)])),
            (
                "s_cbranch_execz",
                control(2 + 2 * variant.parameter_count() as u16),
            ),
        ],
    )?;
    let position = (
        "exp",
        exp(
            12,
            [0, 1, 2, 3].map(|i| Some(v(variant.position_base() + i))),
        ),
    );
    if variant.parameter_count() != 0 {
        let param = |target, src| {
            (
                "exp",
                Fields::Exp {
                    target,
                    src,
                    compr: false,
                    done: false,
                    vm: false,
                },
            )
        };
        let reg = |i| Some(v(i));
        let uv = [reg(1), reg(2), None, None];
        if depth {
            block(15, &[position, param(32, [reg(1), reg(2), reg(3), None])])?;
        } else {
            let [a, b] = if variant == Variant::PackedSkinLinear {
                [
                    [reg(11), reg(12), reg(13), None],
                    [reg(5), reg(6), None, None],
                ]
            } else if variant == Variant::PackedSkinCascade {
                [uv, [9, 10, 11, 12].map(reg)]
            } else if variant == Variant::SelectedLinear {
                [[reg(9), reg(10), reg(11), None], uv]
            } else if variant == Variant::SelectedCascade {
                [uv, [8, 9, 10, 11].map(reg)]
            } else if variant.cell_relative() {
                [[reg(5), reg(6), reg(7), None], uv]
            } else {
                [uv, [3, 4, 5, 6].map(reg)]
            };
            block(15, &[position, param(32, a), param(33, b)])?;
        }
    } else {
        block(15, &[position])?;
    }
    block(16, &[("s_endpgm", control(0))])
}

// Linear and Cascade build a raw descriptor in s8:11. Both select the
// UV format with the low nibble of raw[3] and use raw[31] as SNORM scale.
fn parameter_inputs(p: &Program, variant: Variant, geometry: i32) -> Option<()> {
    let linear = variant == Variant::Linear;
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let raw = scalar(8, 4);
    if !variant.compact() {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(0), &[s(23)])),
                ("s_mov_b32", sop(s(12), &[s(17)])),
                ("s_mov_b32", sop(s(5), &[s(20)])),
                ("s_mov_b32", sop(s(4), &[s(19)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("s_mov_b32", sop(s(13), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_load_dwordx4", load(scalar(16, 4), pair(12), geometry)),
                ("v_readfirstlane_b32", valu(s(1), &[v(5)])),
                ("s_bfe_u32", sop(s(2), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(8), &[s(4)])),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_mov_b32", sop(s(10), &[ALL])),
                ("s_lshr_b32", sop(s(6), &[s(1), k(7)])),
                ("s_or_b32", sop(s(9), &[s(20), lit(1 << 16)])),
                ("s_and_b32", sop(s(1), &[s(21), lit(1 << 28)])),
                ("v_lshl_add_u32", valu(v(0), &[s(2), k(6), v(0)])),
                ("s_cmp_eq_u32", cmp(s(1), k(0))),
                ("s_mov_b32", sop(s(11), &[lit(285298604)])),
                ("s_cbranch_scc0", control(9)),
            ],
        )?;
    } else {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(12), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("s_mov_b32", sop(s(13), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_load_dwordx4", load(scalar(24, 4), pair(12), geometry)),
                ("v_readfirstlane_b32", valu(s(0), &[v(5)])),
                ("s_bfe_u32", sop(s(1), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(8), &[s(18)])),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_mov_b32", sop(s(10), &[ALL])),
                ("s_lshr_b32", sop(s(4), &[s(0), k(7)])),
                ("s_or_b32", sop(s(9), &[s(19), lit(1 << 16)])),
                ("s_and_b32", sop(s(0), &[s(20), lit(1 << 28)])),
                ("v_lshl_add_u32", valu(v(0), &[s(1), k(6), v(0)])),
                ("s_cmp_eq_u32", cmp(s(0), k(0))),
                ("s_mov_b32", sop(s(11), &[lit(285298604)])),
                ("s_cbranch_scc0", control(9)),
            ],
        )?;
    }
    let (stride, base, ext, stream) = if linear {
        (s(15), s(20), s(21), s(47))
    } else if variant == Variant::WideCascade {
        (s(20), s(21), s(22), s(27))
    } else {
        (s(16), s(17), s(18), s(23))
    };
    let mut decode = vec![
        ("s_lshl_b32", sop(stride, &[s(1), k(2)])),
        ("s_lshl_b32", sop(s(1), &[s(2), k(2)])),
        ("s_and_b32", sop(base, &[s(3), lit(65535)])),
        ("s_and_b32", sop(ext, &[s(1), s(0)])),
        if linear {
            ("s_buffer_load_dword", load(s(14), raw, 0))
        } else {
            ("s_buffer_load_dwordx2", load(pair(14), raw, 0))
        },
        ("s_or_b32", sop(base, &[ext, base])),
        ("s_buffer_load_dwordx8", load(scalar(0, 8), raw, 96)),
        ("s_lshl_b32", sop(base, &[base, k(1)])),
        ("s_add_i32", sop(base, &[base, stream])),
        ("s_add_i32", sop(base, &[base, stride])),
        ("v_lshl_add_u32", valu(v(1), &[v(0), k(1), base])),
        ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
        ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
        (
            "buffer_load_dword",
            buffer(2, 1, 2, variant.meshlet_base(), false),
        ),
        ("v_and_b32", valu(v(1), &[k(1), v(1)])),
        ("s_lshr_b32", sop(stride, &[s(14), k(3)])),
        ("s_lshr_b32", sop(base, &[s(14), k(7)])),
        ("s_and_b32", sop(s(14), &[stride, k(60)])),
        ("s_and_b32", sop(stride, &[base, lit(0x1fffffc)])),
        ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(1)])),
        ("s_cmp_eq_u32", cmp(s(3), k(0))),
        ("v_lshrrev_b32", valu(v(3), &[k(16), v(2)])),
        ("v_and_b32", valu(v(2), &[lit(65535), v(2)])),
    ];
    if linear {
        decode.extend([
            ("v_cndmask_b32", valu(v(1), &[v(2), v(3), pair(106)])),
            ("v_mad_u32_u24", valu(v(2), &[s(14), v(1), s(15)])),
            ("buffer_load_dwordx2", buffer(2, 2, 2, 8, false)),
            ("v_lshlrev_b32", valu(v(4), &[k(8), v(3)])),
            ("v_lshrrev_b32", valu(v(5), &[k(8), v(2)])),
            ("v_perm_b32", valu(v(2), &[v(4), v(2), lit(201721088)])),
            ("v_cvt_f32_u32", valu(v(4), &[v(5)])),
            (
                "v_cvt_f32_u32",
                Fields::Valu(Valu {
                    dst: Some(v(5)),
                    src: vec![v(3)],
                    sdwa: Some(Sdwa {
                        dst_sel: 6,
                        dst_unused: 0,
                        src_sel: [5, 0],
                        sext: 0,
                    }),
                    ..Valu::default()
                }),
            ),
            ("v_cvt_f32_u32", valu(v(2), &[v(2)])),
            ("v_fma_f32", valu(v(3), &[v(4), s(4), s(0)])),
            ("v_fma_f32", valu(v(14), &[v(5), s(6), s(2)])),
            ("v_fma_f32", valu(v(4), &[v(2), s(5), s(1)])),
            ("s_cbranch_scc1", control(9)),
        ]);
    } else {
        decode.extend([
            ("v_cndmask_b32", valu(v(3), &[v(2), v(3), pair(106)])),
            ("v_mad_u32_u24", valu(v(1), &[s(14), v(3), stride])),
            ("buffer_load_dwordx2", buffer(1, 2, 1, 8, false)),
            ("v_lshlrev_b32", valu(v(4), &[k(8), v(2)])),
            ("v_lshrrev_b32", valu(v(5), &[k(8), v(1)])),
            (
                "v_cvt_f32_u32",
                Fields::Valu(Valu {
                    dst: Some(v(2)),
                    src: vec![v(2)],
                    sdwa: Some(Sdwa {
                        dst_sel: 6,
                        dst_unused: 0,
                        src_sel: [5, 0],
                        sext: 0,
                    }),
                    ..Valu::default()
                }),
            ),
            ("v_perm_b32", valu(v(1), &[v(4), v(1), lit(201721088)])),
            ("v_cvt_f32_u32", valu(v(4), &[v(5)])),
            ("v_fma_f32", valu(v(9), &[v(2), s(6), s(2)])),
            ("v_cvt_f32_u32", valu(v(1), &[v(1)])),
            ("v_fma_f32", valu(v(7), &[v(4), s(4), s(0)])),
            ("v_fma_f32", valu(v(8), &[v(1), s(5), s(1)])),
            ("s_cbranch_scc1", control(9)),
        ]);
    }
    block(4, &decode)?;
    let (x, y, z, tmp) = if linear {
        (v(3), v(4), v(14), v(2))
    } else {
        (v(7), v(8), v(9), v(1))
    };
    block(
        5,
        &[
            ("s_cmp_eq_u32", cmp(s(3), k(1))),
            ("s_cselect_b64", sop(pair(0), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(tmp, &[x, y, pair(0)])),
            ("v_cndmask_b32", valu(y, &[y, z, pair(0)])),
            ("v_cndmask_b32", valu(x, &[z, x, pair(0)])),
            ("v_mov_b32", valu(z, &[tmp])),
        ],
    )?;
    // For word w at +12 (XY) or +4 (XYZW), byte address is
    // ((w>>7)&0x1fffffc) + remap*((w>>3)&60). Both typed formats
    // read four bytes. Raw alternatives read eight and sixteen bytes.
    block(
        6,
        &[
            ("s_buffer_load_dword", load(s(0), raw, 12)),
            ("s_lshr_b32", sop(s(1), &[s(0), k(3)])),
            ("s_lshr_b32", sop(s(2), &[s(0), k(7)])),
            ("s_and_b32", sop(s(1), &[s(1), k(60)])),
            ("s_and_b32", sop(s(2), &[s(2), lit(0x1fffffc)])),
            ("s_and_b32", sop(s(0), &[s(0), k(15)])),
            (
                "v_mad_u32_u24",
                valu(v(1), &[s(1), if linear { v(1) } else { v(3) }, s(2)]),
            ),
            ("s_cmp_lg_u32", cmp(s(0), k(2))),
            ("s_cbranch_scc1", control(3)),
        ],
    )?;
    block(
        7,
        &[
            ("buffer_load_dwordx2", buffer(1, 2, 1, 8, false)),
            ("s_branch", control(6)),
        ],
    )?;
    block(
        8,
        &[
            ("tbuffer_load_format_xy", typed_attribute(1, 2, 24)),
            ("v_mul_legacy_f32", valu(v(1), &[s(7), v(1)])),
            ("v_mul_legacy_f32", valu(v(2), &[s(7), v(2)])),
        ],
    )?;
    if linear {
        return Some(());
    }
    block(
        9,
        &[
            ("s_lshr_b32", sop(s(0), &[s(15), k(3)])),
            ("s_lshr_b32", sop(s(1), &[s(15), k(7)])),
            ("s_and_b32", sop(s(0), &[s(0), k(60)])),
            ("s_and_b32", sop(s(1), &[s(1), lit(0x1fffffc)])),
            ("v_mad_u32_u24", valu(v(3), &[s(0), v(3), s(1)])),
            ("s_and_b32", sop(s(0), &[s(15), k(15)])),
            ("s_cmp_lg_u32", cmp(s(0), k(6))),
            ("s_cbranch_scc1", control(3)),
        ],
    )?;
    block(
        10,
        &[
            ("tbuffer_load_format_xyzw", typed_attribute(3, 4, 56)),
            ("s_branch", control(3)),
        ],
    )?;
    block(11, &[("buffer_load_dwordx4", buffer(3, 4, 3, 8, false))])
}

// Linear depth uses an affine object transform, then translates to a
// camera-relative cell before the final affine projection. s23 here is
// the fourth dword of the +208 load, NOT the incoming heap pointer.
// XY: t=trunc(camera/32); fma(-32,t-signedCell,fma(32,t,(obj+origin)-camera)).
// Z: obj-(camera-origin). Preserve the two independent rounding steps.
fn linear_transform(variant: Variant, object: i32, origin: i32) -> Vec<(&'static str, Fields)> {
    let depth = variant == Variant::Depth;
    let table = if depth { pair(10) } else { pair(12) };
    let mut ops = vec![
        ("s_load_dwordx4", load(scalar(0, 4), table, origin)),
        (
            "s_buffer_load_dwordx4",
            load(scalar(20, 4), scalar(0, 4), 208),
        ),
        ("s_bfe_i32", sop(s(0), &[s(23), lit(0x100000)])),
        (
            "v_cvt_f32_i32",
            valu(if depth { v(1) } else { v(5) }, &[s(0)]),
        ),
        ("s_load_dwordx4", load(scalar(4, 4), table, object)),
        ("s_load_dwordx4", load(scalar(0, 4), table, object + 32)),
        (
            "s_buffer_load_dwordx4",
            load(scalar(24, 4), scalar(4, 4), 0),
        ),
        (
            "s_buffer_load_dwordx4",
            load(scalar(28, 4), scalar(4, 4), 16),
        ),
        (
            "s_buffer_load_dwordx4",
            load(scalar(32, 4), scalar(4, 4), 32),
        ),
        (
            "s_buffer_load_dwordx4",
            load(scalar(36, 4), scalar(4, 4), 48),
        ),
        (
            "s_buffer_load_dwordx4",
            load(scalar(40, 4), scalar(0, 4), 400),
        ),
        (
            "s_buffer_load_dwordx16",
            load(scalar(0, 16), scalar(0, 4), 464),
        ),
    ];
    // Depth has no UV pair to preserve. Its interleaved object and cell
    // arithmetic produces XYZ in v1:3 instead of Linear's v5:7.
    let (xyz, acc_x, acc_y) = if depth {
        ops.extend([
            ("v_mul_legacy_f32", valu(v(2), &[s(24), v(5)])),
            ("v_mul_legacy_f32", valu(v(6), &[lit(0x3d00_0000), s(40)])),
            ("v_fmac_f32", valu(v(2), &[s(28), v(4)])),
            ("v_trunc_f32", valu(v(6), &[v(6)])),
            ("v_fmac_f32", valu(v(2), &[s(32), v(3)])),
            ("v_sub_f32", valu(v(7), &[v(6), v(1)])),
            ("v_add_f32", valu(v(2), &[s(36), v(2)])),
            ("v_add_f32", valu(v(2), &[s(20), v(2)])),
            ("v_subrev_f32", valu(v(1), &[s(40), v(2)])),
            ("v_mul_legacy_f32", valu(v(2), &[s(25), v(5)])),
            ("v_mul_legacy_f32", valu(v(5), &[s(26), v(5)])),
            ("v_fmac_f32", valu(v(1), &[lit(0x4200_0000), v(6)])),
            ("v_fmac_f32", valu(v(2), &[s(29), v(4)])),
            ("v_fmac_f32", valu(v(5), &[s(30), v(4)])),
            ("v_sub_f32", valu(v(4), &[s(42), s(22)])),
            ("v_fmac_f32", valu(v(1), &[lit(0xc200_0000), v(7)])),
            ("v_fmac_f32", valu(v(2), &[s(33), v(3)])),
            ("v_mul_legacy_f32", valu(v(7), &[lit(0x3d00_0000), s(41)])),
            ("v_fmac_f32", valu(v(5), &[s(34), v(3)])),
            ("v_mul_legacy_f32", valu(v(9), &[s(0), v(1)])),
            ("v_add_f32", valu(v(2), &[s(37), v(2)])),
            ("s_bfe_i32", sop(s(0), &[s(23), lit(0x100010)])),
            ("v_trunc_f32", valu(v(7), &[v(7)])),
            ("v_cvt_f32_i32", valu(v(8), &[s(0)])),
            ("v_add_f32", valu(v(3), &[s(38), v(5)])),
            ("v_add_f32", valu(v(2), &[s(21), v(2)])),
            ("v_sub_f32", valu(v(3), &[v(3), v(4)])),
            ("v_subrev_f32", valu(v(2), &[s(41), v(2)])),
            ("v_mul_legacy_f32", valu(v(4), &[s(1), v(1)])),
            ("v_fmac_f32", valu(v(2), &[lit(0x4200_0000), v(7)])),
            ("v_sub_f32", valu(v(7), &[v(7), v(8)])),
            ("v_fmac_f32", valu(v(2), &[lit(0xc200_0000), v(7)])),
            ("v_fmac_f32", valu(v(4), &[s(5), v(2)])),
            ("v_fmac_f32", valu(v(9), &[s(4), v(2)])),
        ]);
        (1, v(9), v(4))
    } else {
        ops.extend([
            ("v_mul_legacy_f32", valu(v(6), &[s(24), v(14)])),
            ("v_mul_legacy_f32", valu(v(8), &[lit(0x3d00_0000), s(40)])),
            ("v_fmac_f32", valu(v(6), &[s(28), v(4)])),
            ("v_mul_legacy_f32", valu(v(9), &[lit(0x3d00_0000), s(41)])),
            ("v_trunc_f32", valu(v(8), &[v(8)])),
            ("v_fmac_f32", valu(v(6), &[s(32), v(3)])),
            ("v_trunc_f32", valu(v(9), &[v(9)])),
            ("v_sub_f32", valu(v(11), &[v(8), v(5)])),
            ("v_add_f32", valu(v(6), &[s(36), v(6)])),
            ("v_add_f32", valu(v(6), &[s(20), v(6)])),
            ("v_subrev_f32", valu(v(5), &[s(40), v(6)])),
            ("v_mul_legacy_f32", valu(v(6), &[s(25), v(14)])),
            ("v_fmac_f32", valu(v(5), &[lit(0x4200_0000), v(8)])),
            ("v_fmac_f32", valu(v(6), &[s(29), v(4)])),
            ("v_fmac_f32", valu(v(5), &[lit(0xc200_0000), v(11)])),
            ("v_fmac_f32", valu(v(6), &[s(33), v(3)])),
            ("v_mul_legacy_f32", valu(v(8), &[s(0), v(5)])),
            ("v_add_f32", valu(v(6), &[s(37), v(6)])),
            ("s_bfe_i32", sop(s(0), &[s(23), lit(0x100010)])),
            ("v_mul_legacy_f32", valu(v(13), &[s(1), v(5)])),
            ("v_cvt_f32_i32", valu(v(10), &[s(0)])),
            ("v_add_f32", valu(v(6), &[s(21), v(6)])),
            ("v_subrev_f32", valu(v(6), &[s(41), v(6)])),
            ("v_fmac_f32", valu(v(6), &[lit(0x4200_0000), v(9)])),
            ("v_sub_f32", valu(v(9), &[v(9), v(10)])),
            ("v_mul_legacy_f32", valu(v(10), &[s(26), v(14)])),
            ("v_fmac_f32", valu(v(6), &[lit(0xc200_0000), v(9)])),
            ("v_fmac_f32", valu(v(10), &[s(30), v(4)])),
            ("v_sub_f32", valu(v(4), &[s(42), s(22)])),
            ("v_fmac_f32", valu(v(13), &[s(5), v(6)])),
            ("v_fmac_f32", valu(v(10), &[s(34), v(3)])),
            ("v_fmac_f32", valu(v(8), &[s(4), v(6)])),
            ("v_add_f32", valu(v(3), &[s(38), v(10)])),
            ("v_sub_f32", valu(v(7), &[v(3), v(4)])),
        ]);
        (5, v(8), v(13))
    };
    let [x, y, z] = [xyz, xyz + 1, xyz + 2].map(v);
    let pos = variant.position_base();
    ops.extend([
        ("v_fmac_f32", valu(acc_y, &[s(9), z])),
        ("v_fmac_f32", valu(acc_x, &[s(8), z])),
        ("v_add_f32", valu(v(pos + 1), &[s(13), acc_y])),
        ("v_mul_legacy_f32", valu(acc_y, &[s(2), x])),
        ("v_add_f32", valu(v(pos), &[s(12), acc_x])),
        ("v_fmac_f32", valu(acc_y, &[s(6), y])),
        ("v_fmac_f32", valu(acc_y, &[s(10), z])),
        ("v_add_f32", valu(v(pos + 2), &[s(14), acc_y])),
        ("v_mul_legacy_f32", valu(acc_y, &[s(3), x])),
        ("v_fmac_f32", valu(acc_y, &[s(7), y])),
        ("v_fmac_f32", valu(acc_y, &[s(11), z])),
        ("v_add_f32", valu(v(pos + 3), &[s(15), acc_y])),
    ]);
    ops
}

fn projective_transform(object: i32, view: i32) -> Vec<(&'static str, Fields)> {
    let table = pair(10);
    let vertices = scalar(0, 4);
    // Preserve the accumulation order (including the fourth component's
    // delayed translation) and legacy multiply versus fused accumulation.
    let mut transforms = vec![
        ("s_load_dwordx4", load(scalar(4, 4), table, object)),
        ("s_load_dwordx4", load(vertices, table, view)),
        (
            "s_buffer_load_dwordx16",
            load(scalar(16, 16), scalar(4, 4), 0),
        ),
        ("s_buffer_load_dwordx16", load(scalar(0, 16), vertices, 352)),
    ];
    let accum = [4, 15, 11, 7];
    for (base, coord) in [(16, 3), (20, 2), (24, 1)] {
        let op = if base == 16 {
            "v_mul_legacy_f32"
        } else {
            "v_fmac_f32"
        };
        for (i, d) in accum.into_iter().enumerate() {
            transforms.push((op, valu(v(d), &[s(base + i as u8), v(coord)])));
        }
    }
    for (i, d) in [(0, 4), (1, 15), (2, 11)] {
        transforms.push(("v_add_f32", valu(v(4 + i), &[s(28 + i), v(d)])));
    }
    for (base, coord) in [(0, 4), (4, 5), (8, 6), (12, 5)] {
        if base == 8 {
            transforms.push(("v_add_f32", valu(v(5), &[s(31), v(7)])));
        }
        let op = if base == 0 {
            "v_mul_legacy_f32"
        } else {
            "v_fmac_f32"
        };
        for i in 0..4 {
            transforms.push((op, valu(v(1 + i), &[s(base + i), v(coord)])));
        }
    }
    transforms
}

// View descriptor first. The object transform produces XYZ only: the
// fourth view row is added directly, never multiplied by an object W.
fn affine_transform(variant: Variant, object: i32, view: i32) -> Vec<(&'static str, Fields)> {
    let base = variant.object_base();
    let cascade = variant.cascade();
    let table = if cascade { pair(12) } else { pair(10) };
    let v = |i: u8| v(variant.position_base() - 1 + i);
    let descriptor = scalar(base, 4);
    let mut ops = vec![
        ("s_load_dwordx4", load(scalar(0, 4), table, view)),
        ("s_load_dwordx4", load(descriptor, table, object)),
    ];
    for (dst, offset) in [(4, 0), (8, 16), (12, 32), (base, 48)] {
        ops.push((
            "s_buffer_load_dwordx4",
            load(scalar(dst, 4), descriptor, offset),
        ));
    }
    let accum = if cascade { [4, 8, 3] } else { [4, 7, 3] };
    for (row, coord) in [(4, 3), (8, 2), (12, 1)] {
        let op = if row == 4 {
            "v_mul_legacy_f32"
        } else {
            "v_fmac_f32"
        };
        for (i, d) in accum.into_iter().enumerate() {
            ops.push((op, valu(v(d), &[s(row + i as u8), v(coord)])));
        }
    }
    ops.push((
        "s_buffer_load_dwordx16",
        load(scalar(0, 16), scalar(0, 4), 352),
    ));
    for (i, d) in accum.into_iter().enumerate() {
        ops.push((
            "v_add_f32",
            valu(v(4 + i as u8), &[s(base + i as u8), v(d)]),
        ));
    }
    if cascade {
        // Accumulate X/Z, then Y/W, delaying the Z translation until
        // the first two Y/W multiplies have consumed their source.
        for (row, coord) in [(0, 4), (4, 5), (8, 6)] {
            let op = if row == 0 {
                "v_mul_legacy_f32"
            } else {
                "v_fmac_f32"
            };
            for (dst, i) in [(8, 0), (3, 2)] {
                ops.push((op, valu(v(dst), &[s(row + i), v(coord)])));
            }
        }
        ops.push(("v_add_f32", valu(v(1), &[s(12), v(8)])));
        for (row, coord) in [(0, 4), (4, 5), (8, 6)] {
            if row == 4 {
                ops.push(("v_add_f32", valu(v(3), &[s(14), v(3)])));
            }
            let op = if row == 0 {
                "v_mul_legacy_f32"
            } else {
                "v_fmac_f32"
            };
            for (dst, i) in [(8, 1), (4, 3)] {
                ops.push((op, valu(v(dst), &[s(row + i), v(coord)])));
            }
        }
        ops.push(("v_add_f32", valu(v(2), &[s(13), v(8)])));
        ops.push(("v_add_f32", valu(v(4), &[s(15), v(4)])));
        return ops;
    }
    // X and Y reuse v3; Z and W accumulate in parallel in v3/v4.
    for components in [0..1, 1..2, 2..4] {
        for (row, coord) in [(0, 4), (4, 5), (8, 6)] {
            let op = if row == 0 {
                "v_mul_legacy_f32"
            } else {
                "v_fmac_f32"
            };
            for i in components.clone() {
                let acc = if i == 3 { v(4) } else { v(3) };
                ops.push((op, valu(acc, &[s(row + i), v(coord)])));
            }
        }
        for i in components {
            let acc = if i == 3 { v(4) } else { v(3) };
            ops.push(("v_add_f32", valu(v(1 + i), &[s(12 + i), acc])));
        }
    }
    ops
}

// Direct-only skinned meshlets. Out-of-range groups select record zero;
// there is no heap branch or root constant. Both index formats and the
// entire four-influence path must match even for a rigid specialization.
fn skin_inputs(p: &Program, variant: Variant, geometry: i32) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let typed = |reg, addr, fmt| {
        let mut op = buffer(reg, 4, addr, 0, false);
        if let Fields::Buffer { format, .. } = &mut op {
            *format = Some(fmt);
        }
        op
    };
    // The compact root leaves the raw pointer in s18:19 until block 1.
    // s0:1 are free for the group index and stream offsets in block 0.
    let meshlets = scalar(variant.meshlet_base(), 4);
    if !variant.compact() {
        let address = if variant.affine() { 14 } else { 4 };
        let (saved, triangles) = variant.count_regs();
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(1), &[s(20)])),
                ("s_mov_b32", sop(s(0), &[s(19)])),
                ("s_mov_b32", sop(s(12), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_readfirstlane_b32", valu(s(2), &[v(5)])),
                ("s_mov_b32", sop(s(13), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(3), &[s(3), lit(0x40018)])),
                ("s_mov_b64", sop(pair(saved), &[pair(126)])),
                ("s_lshr_b32", sop(s(4), &[s(2), k(7)])),
                ("s_load_dwordx4", load(meshlets, pair(12), geometry)),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_lshl_b32", sop(s(6), &[s(4), k(4)])),
                ("s_or_b32", sop(s(6), &[s(6), k(12)])),
                ("v_lshl_add_u32", valu(v(0), &[s(3), k(6), v(0)])),
                ("s_buffer_load_dword", load(s(2), meshlets, 0)),
                ("s_and_b32", sop(s(5), &[s(2), lit(0x1ffff)])),
                ("s_buffer_load_dwordx2", load(pair(2), meshlets, 0)),
                ("s_cmp_gt_u32", cmp(s(5), s(4))),
                ("s_cselect_b32", sop(s(address), &[s(6), k(12)])),
                ("s_mov_b32", sop(s(6), &[lit(1 << 16)])),
                (
                    "s_buffer_load_dwordx2",
                    indirect(pair(4), meshlets, address),
                ),
                ("s_lshl_b32", sop(s(2), &[s(2), k(4)])),
                ("s_and_b32", sop(s(2), &[s(2), lit(0x1ffff0)])),
                ("s_or_b32", sop(s(saved + 3), &[s(2), k(12)])),
                ("s_and_b32", sop(s(saved + 2), &[s(4), lit(127)])),
                ("s_lshl_b32", sop(s(7), &[s(4), k(1)])),
                ("s_add_i32", sop(s(saved + 2), &[s(saved + 2), k(1)])),
                ("s_bfe_u32", sop(s(triangles), &[s(4), lit(0x70007)])),
                ("s_lshr_b32", sop(s(triangles + 1), &[s(5), k(16)])),
                ("s_and_b32", sop(s(triangles + 2), &[s(7), s(6)])),
                ("v_cmpx_gt_u32", valu(pair(126), &[s(saved + 2), v(0)])),
                (
                    "s_cbranch_execz",
                    control(match variant {
                        Variant::SkinAffine => 275,
                        Variant::SkinLinear => 332,
                        _ => 273,
                    }),
                ),
            ],
        )?;
    }
    if variant.has_uv() {
        return skin_attributes(p, variant, geometry);
    }
    let mut remap = if variant.compact() {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(12), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(1), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(13), &[k(0)])),
                ("v_readfirstlane_b32", valu(s(0), &[v(5)])),
                ("s_mov_b64", sop(pair(36), &[pair(126)])),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_lshr_b32", sop(s(0), &[s(0), k(7)])),
                ("v_lshl_add_u32", valu(v(0), &[s(1), k(6), v(0)])),
                ("s_load_dwordx4", load(scalar(32, 4), pair(12), geometry)),
                ("s_lshl_b32", sop(s(4), &[s(0), k(4)])),
                ("s_or_b32", sop(s(4), &[s(4), k(12)])),
                ("s_buffer_load_dword", load(s(1), scalar(32, 4), 0)),
                ("s_buffer_load_dwordx2", load(pair(2), scalar(32, 4), 0)),
                ("s_and_b32", sop(s(1), &[s(1), lit(0x1ffff)])),
                ("s_cmp_gt_u32", cmp(s(1), s(0))),
                ("s_mov_b32", sop(s(0), &[lit(1 << 16)])),
                ("s_cselect_b32", sop(s(14), &[s(4), k(12)])),
                (
                    "s_buffer_load_dwordx2",
                    indirect(pair(4), scalar(32, 4), 14),
                ),
                ("s_lshl_b32", sop(s(1), &[s(4), k(1)])),
                ("s_and_b32", sop(s(38), &[s(4), lit(127)])),
                ("s_and_b32", sop(s(42), &[s(1), s(0)])),
                ("s_lshl_b32", sop(s(1), &[s(2), k(4)])),
                ("s_add_i32", sop(s(38), &[s(38), k(1)])),
                ("s_and_b32", sop(s(1), &[s(1), lit(0x1ffff0)])),
                ("s_bfe_u32", sop(s(40), &[s(4), lit(0x70007)])),
                ("s_lshr_b32", sop(s(41), &[s(5), k(16)])),
                ("s_or_b32", sop(s(39), &[s(1), k(12)])),
                ("v_cmpx_gt_u32", valu(pair(126), &[s(38), v(0)])),
                ("s_cbranch_execz", control(275)),
            ],
        )?;
        vec![
            ("s_or_b32", sop(s(1), &[s(19), lit(1 << 16)])),
            ("s_lshl_b32", sop(s(4), &[s(4), k(2)])),
            ("s_and_b32", sop(s(2), &[s(5), lit(65535)])),
            ("s_and_b32", sop(s(0), &[s(4), s(0)])),
            ("s_or_b32", sop(s(0), &[s(0), s(2)])),
            ("s_lshl_b32", sop(s(2), &[s(0), k(1)])),
            ("s_lshl_b32", sop(s(0), &[s(3), k(2)])),
            ("s_add_i32", sop(s(2), &[s(2), s(39)])),
            ("s_mov_b32", sop(s(3), &[lit(285298604)])),
            ("s_add_i32", sop(s(2), &[s(2), s(0)])),
            ("s_mov_b32", sop(s(0), &[s(18)])),
            ("v_lshl_add_u32", valu(v(1), &[v(0), k(1), s(2)])),
            ("s_mov_b32", sop(s(2), &[ALL])),
        ]
    } else {
        vec![
            ("s_bitset1_b32", sop(s(1), &[k(16)])),
            ("s_lshl_b32", sop(s(4), &[s(4), k(2)])),
            ("s_and_b32", sop(s(2), &[s(5), lit(65535)])),
            ("s_and_b32", sop(s(4), &[s(4), s(6)])),
            ("s_or_b32", sop(s(2), &[s(4), s(2)])),
            ("s_lshl_b32", sop(s(4), &[s(2), k(1)])),
            ("s_lshl_b32", sop(s(2), &[s(3), k(2)])),
            ("s_add_i32", sop(s(3), &[s(4), s(39)])),
            ("s_add_i32", sop(s(3), &[s(3), s(2)])),
            ("s_mov_b32", sop(s(2), &[ALL])),
            ("v_lshl_add_u32", valu(v(1), &[v(0), k(1), s(3)])),
            ("s_mov_b32", sop(s(3), &[lit(285298604)])),
        ]
    };
    // Masked dword read of the halfword remap, then the packed position.
    remap.extend([
        ("s_buffer_load_dword", load(s(8), scalar(0, 4), 0)),
        (
            "s_buffer_load_dwordx4",
            load(scalar(4, 4), scalar(0, 4), 96),
        ),
        ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
        ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
        (
            "buffer_load_dword",
            buffer(2, 1, 2, variant.meshlet_base(), false),
        ),
        ("v_and_b32", valu(v(1), &[k(1), v(1)])),
        ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(1)])),
        ("s_lshr_b32", sop(s(9), &[s(8), k(3)])),
        ("s_lshr_b32", sop(s(10), &[s(8), k(7)])),
        ("s_and_b32", sop(s(8), &[s(9), k(60)])),
        ("s_and_b32", sop(s(9), &[s(10), lit(0x1fffffc)])),
        ("s_cmp_eq_u32", cmp(s(7), k(0))),
        ("v_lshrrev_b32", valu(v(3), &[k(16), v(2)])),
        ("v_and_b32", valu(v(2), &[lit(65535), v(2)])),
        ("v_cndmask_b32", valu(v(8), &[v(2), v(3), pair(106)])),
        ("v_mad_u32_u24", valu(v(1), &[s(8), v(8), s(9)])),
        (
            "s_buffer_load_dwordx4",
            load(scalar(8, 4), scalar(0, 4), 112),
        ),
        ("buffer_load_dwordx2", buffer(1, 2, 1, 0, false)),
        ("v_lshlrev_b32", valu(v(3), &[k(8), v(2)])),
        ("v_lshrrev_b32", valu(v(4), &[k(8), v(1)])),
        (
            "v_cvt_f32_u32",
            Fields::Valu(Valu {
                dst: Some(v(5)),
                src: vec![v(2)],
                sdwa: Some(Sdwa {
                    dst_sel: 6,
                    dst_unused: 0,
                    src_sel: [5, 0],
                    sext: 0,
                }),
                ..Valu::default()
            }),
        ),
        ("v_perm_b32", valu(v(1), &[v(3), v(1), lit(201721088)])),
        ("v_cvt_f32_u32", valu(v(3), &[v(4)])),
        ("v_cvt_f32_u32", valu(v(4), &[v(1)])),
        ("v_fma_f32", valu(v(1), &[v(3), s(8), s(4)])),
        ("v_fma_f32", valu(v(3), &[v(5), s(10), s(6)])),
        ("v_fma_f32", valu(v(2), &[v(4), s(9), s(5)])),
        ("s_cbranch_scc1", control(9)),
    ]);
    block(1, &remap)?;
    block(
        2,
        &[
            ("s_cmp_eq_u32", cmp(s(7), k(1))),
            ("s_cselect_b64", sop(pair(4), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(v(4), &[v(1), v(2), pair(4)])),
            ("v_cndmask_b32", valu(v(2), &[v(2), v(3), pair(4)])),
            ("v_cndmask_b32", valu(v(1), &[v(3), v(1), pair(4)])),
            ("v_mov_b32", valu(v(3), &[v(4)])),
        ],
    )?;
    // Raw +24 locates UNORM8 weights. The low nibble at +32 selects
    // UINT8x4 for 5 and a full 16-byte raw read otherwise.
    block(
        3,
        &[
            ("s_buffer_load_dword", load(s(5), scalar(0, 4), 24)),
            ("s_buffer_load_dword", load(s(4), scalar(0, 4), 32)),
            ("s_mov_b32", sop(s(17), &[k(0)])),
            ("s_lshr_b32", sop(s(6), &[s(5), k(3)])),
            ("s_lshr_b32", sop(s(7), &[s(5), k(7)])),
            ("s_mov_b32", sop(s(5), &[lit(0x1fffffc)])),
            ("s_and_b32", sop(s(6), &[s(6), k(60)])),
            ("s_and_b32", sop(s(7), &[s(7), s(5)])),
            ("v_mad_u32_u24", valu(v(4), &[s(6), v(8), s(7)])),
            ("s_lshr_b32", sop(s(6), &[s(4), k(3)])),
            ("s_lshr_b32", sop(s(7), &[s(4), k(7)])),
            ("s_and_b32", sop(s(6), &[s(6), k(60)])),
            ("s_and_b32", sop(s(5), &[s(7), s(5)])),
            ("tbuffer_load_format_xyzw", typed(4, 4, 56)),
            ("v_mad_u32_u24", valu(v(8), &[s(6), v(8), s(5)])),
            ("s_and_b32", sop(s(4), &[s(4), k(15)])),
            ("s_cmp_lg_u32", cmp(s(4), k(5))),
            ("s_cbranch_scc1", control(3)),
        ],
    )?;
    block(
        4,
        &[
            ("tbuffer_load_format_xyzw", typed(18, 8, 60)),
            ("s_branch", control(3)),
        ],
    )?;
    block(5, &[("buffer_load_dwordx4", buffer(18, 4, 8, 0, false))])?;
    Some(())
}

// UV-bearing skin schedules keep the raw descriptor in s8:11. Linear
// selects bone indices before UV; Cascade selects UV, indices, then color.
fn skin_attributes(p: &Program, variant: Variant, geometry: i32) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let cascade = variant.cascade();
    let typed = |reg, width, addr, fmt| {
        let mut op = buffer(reg, width, addr, 8, false);
        if let Fields::Buffer { format, .. } = &mut op {
            *format = Some(fmt);
        }
        op
    };
    let high_word = |dst, src| {
        Fields::Valu(Valu {
            dst: Some(dst),
            src: vec![src],
            sdwa: Some(Sdwa {
                dst_sel: 6,
                dst_unused: 0,
                src_sel: [5, 0],
                sext: 0,
            }),
            ..Valu::default()
        })
    };
    if cascade {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(12), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_readfirstlane_b32", valu(s(0), &[v(5)])),
                ("s_mov_b32", sop(s(13), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(1), &[s(3), lit(0x40018)])),
                ("s_mov_b64", sop(pair(36), &[pair(126)])),
                ("s_lshr_b32", sop(s(2), &[s(0), k(7)])),
                ("s_load_dwordx4", load(scalar(20, 4), pair(12), geometry)),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_lshl_b32", sop(s(4), &[s(2), k(4)])),
                ("s_or_b32", sop(s(4), &[s(4), k(12)])),
                ("v_lshl_add_u32", valu(v(0), &[s(1), k(6), v(0)])),
                ("s_buffer_load_dword", load(s(0), scalar(20, 4), 0)),
                ("s_and_b32", sop(s(3), &[s(0), lit(0x1ffff)])),
                ("s_buffer_load_dwordx2", load(pair(0), scalar(20, 4), 0)),
                ("s_cmp_gt_u32", cmp(s(3), s(2))),
                ("s_cselect_b32", sop(s(2), &[s(4), k(12)])),
                ("s_mov_b32", sop(s(4), &[lit(1 << 16)])),
                ("s_buffer_load_dwordx2", indirect(pair(2), scalar(20, 4), 2)),
                ("s_lshl_b32", sop(s(0), &[s(0), k(4)])),
                ("s_and_b32", sop(s(0), &[s(0), lit(0x1ffff0)])),
                ("s_or_b32", sop(s(39), &[s(0), k(12)])),
                ("s_and_b32", sop(s(38), &[s(2), lit(127)])),
                ("s_lshl_b32", sop(s(5), &[s(2), k(1)])),
                ("s_add_i32", sop(s(38), &[s(38), k(1)])),
                ("s_bfe_u32", sop(s(40), &[s(2), lit(0x70007)])),
                ("s_lshr_b32", sop(s(41), &[s(3), k(16)])),
                ("s_and_b32", sop(s(42), &[s(5), s(4)])),
                ("v_cmpx_gt_u32", valu(pair(126), &[s(38), v(0)])),
                ("s_cbranch_execz", control(311)),
            ],
        )?;
    }
    let (lo, hi, tmp, sum, stride, base) = if cascade {
        (s(0), s(3), s(4), s(1), s(17), s(18))
    } else {
        (s(1), s(5), s(6), s(2), s(15), s(17))
    };
    let mut decode = vec![
        (
            "s_or_b32",
            sop(s(9), &[if cascade { s(19) } else { s(1) }, lit(1 << 16)]),
        ),
        (
            "s_lshl_b32",
            sop(s(2), &[if cascade { s(2) } else { s(4) }, k(2)]),
        ),
        ("s_and_b32", sop(lo, &[hi, lit(65535)])),
        ("s_and_b32", sop(s(2), &[s(2), tmp])),
        (
            "s_mov_b32",
            sop(s(8), &[if cascade { s(18) } else { s(0) }]),
        ),
        ("s_or_b32", sop(lo, &[s(2), lo])),
        ("s_mov_b32", sop(s(10), &[ALL])),
        ("s_lshl_b32", sop(s(2), &[lo, k(1)])),
        (
            "s_lshl_b32",
            sop(lo, &[if cascade { s(1) } else { s(3) }, k(2)]),
        ),
        (
            "s_add_i32",
            sop(sum, &[s(2), if cascade { s(39) } else { s(47) }]),
        ),
        ("s_mov_b32", sop(s(11), &[lit(285298604)])),
        ("s_add_i32", sop(sum, &[sum, lo])),
        if cascade {
            ("s_buffer_load_dwordx2", load(pair(14), scalar(8, 4), 0))
        } else {
            ("s_buffer_load_dword", load(s(14), scalar(8, 4), 0))
        },
        ("v_lshl_add_u32", valu(v(1), &[v(0), k(1), sum])),
        (
            "s_buffer_load_dwordx8",
            load(scalar(0, 8), scalar(8, 4), 96),
        ),
        ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
        ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
        ("buffer_load_dword", buffer(2, 1, 2, 20, false)),
        ("v_and_b32", valu(v(1), &[k(1), v(1)])),
        ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(1)])),
        ("s_lshr_b32", sop(stride, &[s(14), k(3)])),
        ("s_lshr_b32", sop(base, &[s(14), k(7)])),
        ("s_and_b32", sop(s(14), &[stride, k(60)])),
        ("s_and_b32", sop(stride, &[base, lit(0x1fffffc)])),
        ("s_cmp_eq_u32", cmp(s(3), k(0))),
        ("v_lshrrev_b32", valu(v(3), &[k(16), v(2)])),
        ("v_and_b32", valu(v(2), &[lit(65535), v(2)])),
    ];
    if cascade {
        decode.extend([
            ("v_cndmask_b32", valu(v(3), &[v(2), v(3), pair(106)])),
            ("v_mad_u32_u24", valu(v(1), &[s(14), v(3), s(17)])),
            ("buffer_load_dwordx2", buffer(1, 2, 1, 8, false)),
            ("v_lshlrev_b32", valu(v(4), &[k(8), v(2)])),
            ("v_lshrrev_b32", valu(v(5), &[k(8), v(1)])),
            ("v_cvt_f32_u32", high_word(v(2), v(2))),
            ("v_perm_b32", valu(v(1), &[v(4), v(1), lit(201721088)])),
            ("v_cvt_f32_u32", valu(v(4), &[v(5)])),
            ("v_fma_f32", valu(v(9), &[v(2), s(6), s(2)])),
            ("v_cvt_f32_u32", valu(v(1), &[v(1)])),
            ("v_fma_f32", valu(v(7), &[v(4), s(4), s(0)])),
            ("v_fma_f32", valu(v(8), &[v(1), s(5), s(1)])),
        ]);
    } else {
        decode.extend([
            ("v_cndmask_b32", valu(v(1), &[v(2), v(3), pair(106)])),
            ("v_mad_u32_u24", valu(v(2), &[s(14), v(1), s(15)])),
            ("buffer_load_dwordx2", buffer(2, 2, 2, 8, false)),
            ("v_lshlrev_b32", valu(v(4), &[k(8), v(3)])),
            ("v_lshrrev_b32", valu(v(5), &[k(8), v(2)])),
            ("v_perm_b32", valu(v(2), &[v(4), v(2), lit(201721088)])),
            ("v_cvt_f32_u32", valu(v(4), &[v(5)])),
            ("v_cvt_f32_u32", high_word(v(5), v(3))),
            ("v_cvt_f32_u32", valu(v(2), &[v(2)])),
            ("v_fma_f32", valu(v(3), &[v(4), s(4), s(0)])),
            ("v_fma_f32", valu(v(5), &[v(5), s(6), s(2)])),
            ("v_fma_f32", valu(v(4), &[v(2), s(5), s(1)])),
        ]);
    }
    decode.push(("s_cbranch_scc1", control(9)));
    block(1, &decode)?;
    let (x, y, z, t, id, addr, weight, index) = if cascade {
        (v(7), v(8), v(9), v(1), v(3), 4, 10, 16)
    } else {
        (v(3), v(4), v(5), v(2), v(1), 2, 6, 11)
    };
    block(
        2,
        &[
            ("s_cmp_eq_u32", cmp(s(3), k(1))),
            ("s_cselect_b64", sop(pair(0), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(t, &[x, y, pair(0)])),
            ("v_cndmask_b32", valu(y, &[y, z, pair(0)])),
            ("v_cndmask_b32", valu(x, &[z, x, pair(0)])),
            ("v_mov_b32", valu(z, &[t])),
        ],
    )?;
    let (uv, indices) = if cascade { (3, 6) } else { (6, 3) };
    let mut weights = vec![
        ("s_buffer_load_dword", load(s(1), scalar(8, 4), 24)),
        ("s_buffer_load_dword", load(s(0), scalar(8, 4), 32)),
        ("s_lshr_b32", sop(s(2), &[s(1), k(3)])),
        ("s_lshr_b32", sop(s(3), &[s(1), k(7)])),
        ("s_mov_b32", sop(s(1), &[lit(0x1fffffc)])),
        ("s_and_b32", sop(s(2), &[s(2), k(60)])),
        ("s_and_b32", sop(s(3), &[s(3), s(1)])),
        ("v_mad_u32_u24", valu(v(addr), &[s(2), id, s(3)])),
        ("s_lshr_b32", sop(s(2), &[s(0), k(3)])),
        ("s_lshr_b32", sop(s(3), &[s(0), k(7)])),
        ("s_and_b32", sop(s(2), &[s(2), k(60)])),
        ("s_and_b32", sop(s(1), &[s(3), s(1)])),
        ("tbuffer_load_format_xyzw", typed(weight, 4, addr, 56)),
        ("v_mad_u32_u24", valu(v(addr), &[s(2), id, s(1)])),
        ("s_and_b32", sop(s(0), &[s(0), k(15)])),
        ("s_cmp_lg_u32", cmp(s(0), k(5))),
        ("s_cbranch_scc1", control(3)),
    ];
    let mut coords = vec![
        ("s_buffer_load_dword", load(s(0), scalar(8, 4), 12)),
        ("s_lshr_b32", sop(s(1), &[s(0), k(3)])),
        ("s_lshr_b32", sop(s(2), &[s(0), k(7)])),
        ("s_and_b32", sop(s(1), &[s(1), k(60)])),
        ("s_and_b32", sop(s(2), &[s(2), lit(0x1fffffc)])),
        ("s_and_b32", sop(s(0), &[s(0), k(15)])),
        ("v_mad_u32_u24", valu(v(1), &[s(1), id, s(2)])),
        ("s_cmp_lg_u32", cmp(s(0), k(2))),
        ("s_cbranch_scc1", control(3)),
    ];
    // Zero-extend the palette table pointer in the first attribute block.
    let clear = ("s_mov_b32", sop(s(17), &[k(0)]));
    if cascade {
        coords.insert(1, clear);
    } else {
        weights.insert(2, clear);
    }
    block(indices, &weights)?;
    block(
        indices + 1,
        &[
            ("tbuffer_load_format_xyzw", typed(index, 4, addr, 60)),
            ("s_branch", control(if cascade { 3 } else { 2 })),
        ],
    )?;
    block(
        indices + 2,
        &[("buffer_load_dwordx4", buffer(index, 4, addr, 8, false))],
    )?;
    block(uv, &coords)?;
    block(
        uv + 1,
        &[
            ("buffer_load_dwordx2", buffer(1, 2, 1, 8, false)),
            ("s_branch", control(if cascade { 5 } else { 6 })),
        ],
    )?;
    block(
        uv + 2,
        &[
            ("tbuffer_load_format_xy", typed(1, 2, 1, 24)),
            ("v_mul_legacy_f32", valu(v(1), &[s(7), v(1)])),
            ("v_mul_legacy_f32", valu(v(2), &[s(7), v(2)])),
        ],
    )?;
    if cascade {
        block(
            9,
            &[
                ("s_lshr_b32", sop(s(0), &[s(15), k(3)])),
                ("s_lshr_b32", sop(s(1), &[s(15), k(7)])),
                ("s_and_b32", sop(s(0), &[s(0), k(60)])),
                ("s_and_b32", sop(s(1), &[s(1), lit(0x1fffffc)])),
                ("v_mad_u32_u24", valu(v(3), &[s(0), v(3), s(1)])),
                ("s_and_b32", sop(s(0), &[s(15), k(15)])),
                ("s_cmp_lg_u32", cmp(s(0), k(6))),
                ("s_cbranch_scc1", control(3)),
            ],
        )?;
        block(
            10,
            &[
                ("tbuffer_load_format_xyzw", typed(3, 4, 3, 56)),
                ("s_branch", control(3)),
            ],
        )?;
        block(11, &[("buffer_load_dwordx4", buffer(3, 4, 3, 8, false))])?;
    }
    Some(())
}

// The cell-relative schedule fetches camera/projection first, then origin.
// Signed cells are the high dword of the origin load; keep XY truncation,
// both FMAs and the independently rounded Z difference in native order.
fn skin_linear(p: &Program, view: i32, origin: i32) -> Option<()> {
    check_block(
        p,
        13,
        &[
            ("s_mov_b64", sop(pair(126), &[pair(4)])),
            ("v_mul_legacy_f32", valu(v(14), &[v(18), v(5)])),
            ("s_load_dwordx4", load(scalar(0, 4), pair(12), view)),
            ("s_load_dwordx4", load(scalar(4, 4), pair(12), origin)),
            ("v_mul_legacy_f32", valu(v(9), &[v(21), v(5)])),
            ("v_mul_legacy_f32", valu(v(5), &[v(23), v(5)])),
            ("v_fmac_f32", valu(v(14), &[v(17), v(4)])),
            ("v_fmac_f32", valu(v(9), &[v(20), v(4)])),
            ("v_fmac_f32", valu(v(5), &[v(22), v(4)])),
            ("v_fmac_f32", valu(v(14), &[v(15), v(3)])),
            ("v_fmac_f32", valu(v(9), &[v(16), v(3)])),
            ("v_fmac_f32", valu(v(5), &[v(19), v(3)])),
            ("v_add_f32", valu(v(4), &[v(14), v(11)])),
            ("v_add_f32", valu(v(14), &[v(9), v(10)])),
            ("v_add_f32", valu(v(22), &[v(5), v(6)])),
            ("v_mul_legacy_f32", valu(v(7), &[s(32), v(4)])),
            ("v_mul_legacy_f32", valu(v(5), &[s(33), v(4)])),
            (
                "s_buffer_load_dwordx4",
                load(scalar(36, 4), scalar(4, 4), 208),
            ),
            (
                "s_buffer_load_dwordx4",
                load(scalar(40, 4), scalar(0, 4), 400),
            ),
            (
                "s_buffer_load_dwordx16",
                load(scalar(0, 16), scalar(0, 4), 464),
            ),
            ("v_fmac_f32", valu(v(7), &[s(24), v(14)])),
            ("v_fmac_f32", valu(v(5), &[s(25), v(14)])),
            ("v_mul_legacy_f32", valu(v(4), &[s(34), v(4)])),
            ("v_fmac_f32", valu(v(7), &[s(28), v(22)])),
            ("v_fmac_f32", valu(v(5), &[s(29), v(22)])),
            ("v_fmac_f32", valu(v(4), &[s(26), v(14)])),
            ("v_add_f32", valu(v(6), &[s(16), v(7)])),
            ("v_add_f32", valu(v(5), &[s(17), v(5)])),
            ("v_fmac_f32", valu(v(4), &[s(30), v(22)])),
            ("v_add_f32", valu(v(6), &[s(36), v(6)])),
            ("v_mul_legacy_f32", valu(v(7), &[lit(0x3d00_0000), s(40)])),
            ("s_bfe_i32", sop(s(16), &[s(39), lit(0x100000)])),
            ("v_add_f32", valu(v(9), &[s(37), v(5)])),
            ("v_cvt_f32_i32", valu(v(11), &[s(16)])),
            ("v_subrev_f32", valu(v(5), &[s(40), v(6)])),
            ("v_trunc_f32", valu(v(18), &[v(7)])),
            ("v_mul_legacy_f32", valu(v(10), &[lit(0x3d00_0000), s(41)])),
            ("s_bfe_i32", sop(s(16), &[s(39), lit(0x100010)])),
            ("v_subrev_f32", valu(v(6), &[s(41), v(9)])),
            ("v_cvt_f32_i32", valu(v(3), &[s(16)])),
            ("v_fmac_f32", valu(v(5), &[lit(0x4200_0000), v(18)])),
            ("v_trunc_f32", valu(v(9), &[v(10)])),
            ("v_sub_f32", valu(v(7), &[v(18), v(11)])),
            ("v_add_f32", valu(v(4), &[s(18), v(4)])),
            ("v_fmac_f32", valu(v(6), &[lit(0x4200_0000), v(9)])),
            ("v_fmac_f32", valu(v(5), &[lit(0xc200_0000), v(7)])),
            ("v_sub_f32", valu(v(3), &[v(9), v(3)])),
            ("v_sub_f32", valu(v(7), &[s(42), s(38)])),
            ("v_mul_legacy_f32", valu(v(13), &[s(0), v(5)])),
            ("v_fmac_f32", valu(v(6), &[lit(0xc200_0000), v(3)])),
            ("v_mul_legacy_f32", valu(v(8), &[s(1), v(5)])),
            ("v_mul_legacy_f32", valu(v(9), &[s(2), v(5)])),
            ("v_mul_legacy_f32", valu(v(17), &[s(3), v(5)])),
            ("v_sub_f32", valu(v(7), &[v(4), v(7)])),
            ("v_fmac_f32", valu(v(13), &[s(4), v(6)])),
            ("v_fmac_f32", valu(v(8), &[s(5), v(6)])),
            ("v_fmac_f32", valu(v(9), &[s(6), v(6)])),
            ("v_fmac_f32", valu(v(17), &[s(7), v(6)])),
            ("v_fmac_f32", valu(v(13), &[s(8), v(7)])),
            ("v_fmac_f32", valu(v(8), &[s(9), v(7)])),
            ("v_fmac_f32", valu(v(9), &[s(10), v(7)])),
            ("v_fmac_f32", valu(v(17), &[s(11), v(7)])),
            ("v_add_f32", valu(v(10), &[s(13), v(8)])),
            ("v_add_f32", valu(v(11), &[s(14), v(9)])),
            ("v_add_f32", valu(v(12), &[s(15), v(17)])),
            ("v_add_f32", valu(v(9), &[s(12), v(13)])),
        ],
    )
}

fn skin_projective(p: &Program, object: i32, view: i32) -> Option<()> {
    // Restore the vertex mask. Apply the blended rows before the full
    // projective object and view transforms (including object W).
    let mut ops = vec![
        ("s_mov_b64", sop(pair(126), &[pair(4)])),
        ("s_load_dwordx4", load(scalar(0, 4), pair(12), object)),
        ("s_load_dwordx4", load(scalar(16, 4), pair(12), view)),
        ("v_mul_legacy_f32", valu(v(7), &[v(14), v(3)])),
        ("v_fmac_f32", valu(v(7), &[v(12), v(2)])),
        ("v_mul_legacy_f32", valu(v(12), &[v(16), v(3)])),
        ("v_mul_legacy_f32", valu(v(3), &[v(18), v(3)])),
        ("v_fmac_f32", valu(v(7), &[v(10), v(1)])),
        ("v_fmac_f32", valu(v(12), &[v(15), v(2)])),
        ("v_fmac_f32", valu(v(3), &[v(17), v(2)])),
        ("v_add_f32", valu(v(2), &[v(7), v(8)])),
        ("v_fmac_f32", valu(v(12), &[v(11), v(1)])),
        ("v_fmac_f32", valu(v(3), &[v(13), v(1)])),
        (
            "s_buffer_load_dwordx16",
            load(scalar(0, 16), scalar(0, 4), 0),
        ),
        (
            "s_buffer_load_dwordx16",
            load(scalar(16, 16), scalar(16, 4), 352),
        ),
        ("v_add_f32", valu(v(10), &[v(12), v(9)])),
        ("v_add_f32", valu(v(6), &[v(3), v(4)])),
    ];
    let accum = [5, 3, 7, 8];
    for (row, coord) in [(0, 2), (4, 10), (8, 6)] {
        let op = if row == 0 {
            "v_mul_legacy_f32"
        } else {
            "v_fmac_f32"
        };
        for (i, d) in accum.into_iter().enumerate() {
            ops.push((op, valu(v(d), &[s(row + i as u8), v(coord)])));
        }
    }
    for i in 0..3u8 {
        ops.push((
            "v_add_f32",
            valu(v(4 + i), &[s(12 + i), v(accum[i as usize])]),
        ));
    }
    for (row, coord) in [(16, 4), (20, 5), (24, 6), (28, 5)] {
        if row == 24 {
            ops.push(("v_add_f32", valu(v(5), &[s(15), v(8)])));
        }
        let op = if row == 16 {
            "v_mul_legacy_f32"
        } else {
            "v_fmac_f32"
        };
        for i in 0..4 {
            ops.push((op, valu(v(1 + i), &[s(row + i), v(coord)])));
        }
    }
    check_block(p, 10, &ops)
}

// The allocator and palette guard structure is shared. These schedules
// describe register allocation and the exact first multiply order, not a
// relaxed match: later influences always accumulate in row-major order.
struct SkinSchedule {
    first: usize,
    weight: u8,
    index: u8,
    mask: u8,
    address: [u8; 4],
    rows: [[u8; 3]; 4],
    accum: [u8; 12],
    order: [usize; 12],
    object_rows: [u8; 3],
    consumers: [usize; 12],
}
impl SkinSchedule {
    fn new(v: Variant) -> Self {
        let regular = Self {
            first: 6,
            weight: 4,
            index: 18,
            mask: 8,
            address: [12, 19, 5, 5],
            rows: [[8, 22, 26], [22, 26, 30], [22, 26, 30], [19, 23, 27]],
            accum: [14, 12, 10, 8, 16, 15, 11, 9, 18, 17, 13, 4],
            order: [0, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11],
            object_rows: [28, 24, 32],
            consumers: [3, 4, 7, 10, 5, 8, 11, 15, 6, 9, 12, 16],
        };
        let affine_uses = [2, 5, 8, 11, 3, 6, 9, 12, 4, 7, 10, 13];
        match v {
            Variant::SkinAffine => Self {
                accum: [15, 12, 10, 8, 17, 14, 11, 9, 18, 16, 13, 4],
                consumers: affine_uses,
                ..regular
            },
            Variant::SkinLinear => Self {
                first: 9,
                weight: 6,
                index: 11,
                mask: 10,
                address: [10, 12, 7, 7],
                rows: [[18, 22, 26], [24, 28, 32], [24, 28, 32], [24, 28, 32]],
                accum: [18, 17, 15, 11, 21, 20, 16, 10, 23, 22, 19, 6],
                order: [1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 11],
                object_rows: [32, 24, 28],
                consumers: [1, 6, 9, 12, 4, 7, 10, 13, 5, 8, 11, 14],
            },
            Variant::SkinCascade => Self {
                first: 12,
                weight: 10,
                index: 16,
                mask: 14,
                address: [14, 17, 11, 11],
                rows: [[20, 26, 30], [28, 32, 28], [28, 32, 28], [28, 32, 36]],
                accum: [24, 21, 16, 14, 26, 23, 20, 15, 27, 25, 22, 10],
                order: [0, 2, 3, 5, 1, 4, 6, 7, 8, 9, 10, 11],
                object_rows: [32, 28, 24],
                consumers: affine_uses,
            },
            _ => regular,
        }
    }
    // The packed first influence interleaves translation and row loads.
    // Later influences use contiguous 3x4 rows just like ordinary skin.
    fn packed(v: Variant) -> Self {
        let (weight, index, mask, address, row, accum, object_rows, consumers) = match v {
            Variant::PackedSkin => (
                21,
                31,
                18,
                [26, 32, 22, 22],
                45,
                [21, 44, 41, 39, 42, 40, 37, 35, 38, 36, 31, 30],
                [9, 13, 17],
                [3, 8, 13, 16, 4, 9, 14, 17, 5, 10, 15, 18],
            ),
            Variant::PackedSkinLinear => (
                24,
                30,
                20,
                [23, 31, 25, 25],
                49,
                [24, 48, 45, 43, 46, 44, 41, 39, 42, 40, 38, 37],
                [11, 15, 19],
                [4, 9, 14, 18, 5, 10, 15, 19, 6, 11, 16, 21],
            ),
            Variant::PackedSkinCascade => (
                15,
                32,
                28,
                [32, 33, 16, 16],
                51,
                [15, 50, 47, 45, 48, 46, 43, 41, 44, 42, 40, 39],
                [19, 23, 27],
                [3, 8, 13, 17, 4, 9, 14, 19, 5, 10, 15, 21],
            ),
            _ => unreachable!(),
        };
        let later = [row, row + 4, row + 8];
        Self {
            first: 2 + v.extra(),
            weight,
            index,
            mask,
            address,
            rows: [[row, row - 6, row - 10], later, later, later],
            accum,
            object_rows,
            consumers,
            order: [5, 11, 10, 8, 7, 6, 4, 9, 3, 2, 1, 0],
        }
    }
    // In two Cascade blocks the last row overwrites the first. Its load
    // must follow the first four FMACs, with no change to the EXEC mask.
    fn loads(&self, bone: usize, affine: bool) -> [usize; 3] {
        match bone {
            0 if affine => [11, 12, 13],
            0 => [6, 7, 8],
            3 => [2, 3, 4],
            _ if self.rows[bone][0] == self.rows[bone][2] => [3, 4, 9],
            _ => [3, 4, 5],
        }
    }
}

fn skin_influences(
    p: &Program,
    variant: Variant,
    sched: &SkinSchedule,
    palette: i32,
    base: i32,
    object: i32,
) -> Option<()> {
    let packed = variant.packed_skin();
    let linear = variant.cell_relative();
    for bone in usize::from(packed)..4 {
        let weight = sched.weight + bone as u8;
        let addr = sched.address[bone];
        let index = sched.index + bone as u8;
        let mask = if bone == 0 { sched.mask } else { addr };
        let mut ops = vec![];
        if bone == 0 {
            if variant.affine() {
                ops.push(("s_load_dwordx4", load(scalar(4, 4), pair(12), object)));
            }
            ops.push(("s_load_dwordx4", load(scalar(0, 4), pair(16), palette)));
            let descriptor = scalar(if variant.affine() { 8 } else { 4 }, 4);
            ops.push(("s_load_dwordx4", load(descriptor, pair(12), base)));
            ops.push(("v_and_b32", valu(v(mask), &[lit(4095), v(index)])));
            let [x, y, z] = sched.object_rows;
            let row = |dst, offset| {
                (
                    "s_buffer_load_dwordx4",
                    load(scalar(dst, 4), scalar(4, 4), offset),
                )
            };
            if variant.affine() {
                ops.extend([row(x, 0), row(y, 16)]);
            }
            ops.push(("s_buffer_load_dword", load(s(10), descriptor, 48)));
            if variant.affine() {
                ops.extend([row(z, 32), row(16, 48)]);
            }
        } else {
            ops.push(("v_and_b32", valu(v(mask), &[lit(4095), v(index)])));
        }
        if bone < 3 {
            let save = if packed && !linear { 8 } else { 4 };
            ops.push(("s_mov_b64", sop(pair(save + 2 * bone as u8), &[pair(126)])));
        }
        let base = if packed {
            v(sched.rows[0][0] - 2)
        } else {
            s(10)
        };
        ops.push(("v_add_nc_u32", valu(v(addr), &[base, v(mask)])));
        let rows = sched.rows[bone];
        let loads = sched.loads(bone, variant.affine());
        let mut row = 0;
        let mut term = 0;
        while term < 12 {
            if row < 3 && ops.len() == loads[row] {
                let palette = if packed && !linear { 4 } else { 0 };
                let mut fetch = buffer(rows[row], 4, addr, palette, true);
                if let Fields::Buffer { offset, .. } = &mut fetch {
                    *offset = (16 * row) as _;
                }
                ops.push(("buffer_load_dwordx4", fetch));
                row += 1;
            } else {
                let c = if bone == 0 { sched.order[term] } else { term };
                let source = rows[c / 4] + (c % 4) as u8;
                let op = if bone == 0 {
                    "v_mul_legacy_f32"
                } else {
                    "v_fmac_f32"
                };
                ops.push((op, valu(v(sched.accum[c]), &[v(source), v(weight)])));
                term += 1;
            }
        }
        if bone < 3 {
            ops.push(("v_cmpx_lg_f32", valu(pair(126), &[k(0), v(weight + 1)])));
            ops.push(("s_cbranch_execz", control([79, 52, 25][bone])));
        }
        check_block(p, sched.first + bone, &ops)?;
    }
    Some(())
}

// Both affine schedules translate the three blended coordinates, without
// computing object W. The last view row is added, never multiplied by W.
fn skin_affine(p: &Program, variant: Variant, sched: &SkinSchedule, view: i32) -> Option<()> {
    let (src, blend, skin, object, world, projection) = if variant.cascade() {
        (
            [9, 8, 7],
            [11, 18, 9],
            [8, 13, 9],
            [11, 10, 8],
            [7, 9, 13],
            [10, 11, 12, 14],
        )
    } else {
        (
            [3, 2, 1],
            [7, 20, 3],
            [2, 7, 3],
            [5, 4, 2],
            [1, 3, 7],
            [4, 5, 6, 10],
        )
    };
    let mut ops = vec![
        ("s_mov_b64", sop(pair(126), &[pair(4)])),
        ("s_load_dwordx4", load(scalar(0, 4), pair(12), view)),
    ];
    let op = |i| {
        if i == 0 {
            "v_mul_legacy_f32"
        } else {
            "v_fmac_f32"
        }
    };
    for (i, coord) in src.into_iter().enumerate() {
        for (r, dst) in blend.into_iter().enumerate() {
            ops.push((op(i), valu(v(dst), &[v(sched.accum[4 * r + i]), v(coord)])));
        }
    }
    for r in 0..3 {
        ops.push((
            "v_add_f32",
            valu(v(skin[r]), &[v(blend[r]), v(sched.accum[4 * r + 3])]),
        ));
    }
    ops.push((
        "s_buffer_load_dwordx16",
        load(scalar(0, 16), scalar(0, 4), 352),
    ));
    for (i, coord) in skin.into_iter().enumerate() {
        for (r, dst) in object.into_iter().enumerate() {
            ops.push((
                op(i),
                valu(v(dst), &[s(sched.object_rows[i] + r as u8), v(coord)]),
            ));
        }
    }
    for r in 0..3 {
        ops.push((
            "v_add_f32",
            valu(v(world[r]), &[s(16 + r as u8), v(object[r])]),
        ));
    }
    for (i, coord) in world.into_iter().enumerate() {
        for (r, dst) in projection.into_iter().enumerate() {
            ops.push((op(i), valu(v(dst), &[s((4 * i + r) as u8), v(coord)])));
        }
    }
    for (i, acc) in projection.into_iter().enumerate() {
        ops.push((
            "v_add_f32",
            valu(
                v(variant.position_base() + i as u8),
                &[s(12 + i as u8), v(acc)],
            ),
        ));
    }
    check_block(p, sched.first + 4, &ops)
}

// Verify format joins, the cumulative EXEC mask and each row's actual
// load SSA before checking its four-way merge and transform consumer.
fn skin_ssa(p: &Program, variant: Variant, sched: &SkinSchedule) -> Option<()> {
    let inst = |b: usize, i: usize| &p.blocks[b].insts[i];
    let phi = |b: usize, r| p.blocks[b].phis.iter().find(|f| f.reg == V(r));
    let first = sched.first;
    let transform = first + 4;
    let cascade = variant.cascade();
    let indices = if cascade { 6 } else { 3 };
    if p.blocks[indices + 3].preds != [indices + 1, indices + 2]
        || p.blocks[transform].preds != [first, first + 1, first + 2, first + 3]
        || p.blocks[transform + 1].preds != [0, transform]
    {
        return None;
    }
    let id_reg = V(if cascade {
        3
    } else if variant.has_uv() {
        1
    } else {
        8
    });
    let select = 26 + usize::from(variant.compact() || variant.has_uv());
    let id = inst(1, select).write(id_reg)?;
    let weight_load = if cascade { 12 } else { 13 };
    for (b, i) in [
        (1, select + 1),
        (indices, weight_load - 5),
        (indices, weight_load + 1),
    ] {
        if inst(b, i).read(id_reg)? != id {
            return None;
        }
    }
    if (cascade && (inst(3, 7).read(id_reg)? != id || inst(9, 4).read(id_reg)? != id))
        || (variant == Variant::SkinLinear && inst(6, 6).read(id_reg)? != id)
    {
        return None;
    }
    let save = inst(first, if variant.affine() { 9 } else { 4 });
    for i in 0..2 {
        if save.read(S(126 + i))? != inst(0, p.blocks[0].insts.len() - 2).write(S(126 + i))?
            || inst(transform, 0).read(S(4 + i))? != save.write(S(4 + i))?
        {
            return None;
        }
    }
    let base = inst(first, if variant.affine() { 6 } else { 3 }).write(S(10))?;
    for bone in 0..4 {
        let loads = sched.loads(bone, variant.affine());
        let b = first + bone;
        let index = sched.index + bone as u8;
        let weight = sched.weight + bone as u8;
        let joined = phi(indices + 3, index)?;
        let mask = inst(
            b,
            if bone == 0 {
                2 + usize::from(variant.affine())
            } else {
                0
            },
        );
        let add = inst(b, loads[0] - 1);
        let addr = V(sched.address[bone]);
        let masked = if bone == 0 { V(sched.mask) } else { addr };
        if joined.args
            != [
                inst(indices + 1, 0).write(V(index))?,
                inst(indices + 2, 0).write(V(index))?,
            ]
            || mask.read(V(index))? != joined.value
            || add.read(S(10))? != base
            || add.read(masked)? != mask.write(masked)?
        {
            return None;
        }
        let w = inst(indices, weight_load).write(V(weight))?;
        if bone > 0 && inst(b - 1, p.blocks[b - 1].insts.len() - 2).read(V(weight))? != w {
            return None;
        }
        for load in loads {
            if inst(b, load).read(addr)? != add.write(addr)? {
                return None;
            }
        }
        let mut products = p.blocks[b]
            .insts
            .iter()
            .filter(|op| matches!(op.name(), "v_mul_legacy_f32" | "v_fmac_f32"));
        for i in 0..12 {
            let c = if bone == 0 { sched.order[i] } else { i };
            let r = sched.accum[c];
            let math = products.next()?;
            let src = V(sched.rows[bone][c / 4] + (c % 4) as u8);
            let acc = phi(transform, r)?;
            if acc.args.len() != 4
                || acc.args[bone] != math.write(V(r))?
                || math.read(V(weight))? != w
                || math.read(src)? != inst(b, loads[c / 4]).write(src)?
                || (bone > 0 && math.read(V(r))? != acc.args[bone - 1])
                || inst(transform, sched.consumers[c]).read(V(r))? != acc.value
            {
                return None;
            }
        }
    }
    let clips = match variant {
        Variant::SkinLinear => [65, 62, 63, 64],
        Variant::SkinAffine | Variant::SkinCascade => [39, 40, 41, 42],
        _ => [45, 46, 47, 48],
    };
    for (i, site) in clips.into_iter().enumerate() {
        let r = variant.position_base() + i as u8;
        let position = phi(transform + 1, r)?;
        if *position.args.get(1)? != inst(transform, site).write(V(r))?
            || inst(transform + 9, 0).read(V(r))? != position.value
        {
            return None;
        }
    }
    Some(())
}

fn skin_parameters(p: &Program, variant: Variant) -> Option<[io::Export; 2]> {
    let cascade = variant.cascade();
    let transform = 6 + variant.extra();
    let export = transform + 9;
    let packed = variant.packed_skin();
    let uv = (if cascade { 3 } else { 6 }) + if packed { 8 } else { 0 };
    let inst = |b: usize, i: usize| &p.blocks[b].insts[i];
    let phi = |b: usize, r| p.blocks[b].phis.iter().find(|f| f.reg == V(r));
    let output = |r, site: usize, source| {
        let value = phi(transform + 1, r)?;
        (*value.args.get(1)? == source && inst(export, site).read(V(r))? == value.value)
            .then_some(value.value)
    };
    let mut params = [1, 2].map(|row| io::Export {
        site: (export, row as usize),
        target: io::Target::Param {
            usage: winmac_shader::native::Usage::Generic,
            row,
        },
        values: [None; 4],
        compressed: false,
        done: false,
    });
    if p.blocks[uv + 3].preds != [uv + 1, uv + 2] {
        return None;
    }
    let param = usize::from(!cascade);
    let scale = if packed { inst(9, 2) } else { inst(1, 14) };
    for i in 0..2 {
        let r = i + if packed && !cascade { 5 } else { 1 };
        let mul = inst(uv + 2, i as usize + 1);
        let joined = phi(uv + 3, r)?;
        if mul.read(V(r))? != inst(uv + 2, 0).write(V(r))?
            || mul.read(S(7))? != scale.write(S(7))?
            || joined.args != [inst(uv + 1, 0).write(V(r))?, mul.write(V(r))?]
        {
            return None;
        }
        params[param].values[i as usize] = Some(output(r, param + 1, joined.value)?);
    }
    if cascade {
        let merge = uv + 9;
        if p.blocks[merge].preds != [merge - 2, merge - 1] {
            return None;
        }
        for i in 0..4 {
            let r = i + if packed { 9 } else { 3 };
            let color = phi(merge, r)?;
            if color.args
                != [
                    inst(merge - 2, 0).write(V(r))?,
                    inst(merge - 1, 0).write(V(r))?,
                ]
            {
                return None;
            }
            params[1].values[i as usize] = Some(output(r, 2, color.value)?);
        }
    } else if packed {
        for (i, site) in [51, 53, 52].into_iter().enumerate() {
            let r = 11 + i as u8;
            params[0].values[i] = Some(output(r, 1, inst(transform, site).write(V(r))?)?);
        }
    } else {
        let cell = inst(13, 17).write(S(39))?;
        if inst(13, 31).read(S(39))? != cell || inst(13, 37).read(S(39))? != cell {
            return None;
        }
        for (i, site) in [45, 49, 53].into_iter().enumerate() {
            let r = 5 + i as u8;
            params[0].values[i] = Some(output(r, 1, inst(13, site).write(V(r))?)?);
        }
    }
    Some(params)
}

fn flow(p: &Program, st: &Structured, variant: Variant) -> Option<()> {
    let (yes, no) = (Bool::TRUE, Bool::FALSE);
    use Exit::{End, Jump};
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let d = variant.extra();
    let skin = variant.skinned();
    let transform = 6 + d;
    let influences = transform - 4;
    let selected = variant.selected();
    let packed = variant.packed_skin();
    let mut exits = if packed {
        vec![
            branch(2, 1),
            Jump(3),
            Jump(3),
            branch(5, 4),
            Jump(5),
            branch(7, 6),
            Jump(8),
            Jump(8),
            branch(transform + 1, 9),
            branch(11, 10),
            Jump(11),
            branch(13, 12),
            Jump(14),
            Jump(14),
        ]
    } else if selected {
        vec![
            branch(2, 1),
            Jump(3),
            Jump(3),
            branch(11, 4),
            branch(6, 5),
            Jump(10),
            branch(8, 7),
            Jump(8),
            branch(11, 9),
            Jump(10),
            Jump(11),
            branch(13, 12),
            Jump(13),
            branch(15, 14),
            Jump(16),
            Jump(16),
            branch(transform + 1, 17),
            branch(19, 18),
            Jump(19),
        ]
    } else if skin {
        vec![
            branch(transform + 1, 1),
            branch(3, 2),
            Jump(3),
            branch(5, 4),
            Jump(6),
            Jump(6),
        ]
    } else {
        vec![
            branch(2, 1),
            Jump(3),
            Jump(3),
            branch(7 + d, 4),
            branch(6, 5),
            Jump(6),
        ]
    };
    let attr = if packed {
        14
    } else if selected {
        19
    } else {
        6
    };
    if variant.has_uv() {
        exits.extend([branch(attr + 2, attr + 1), Jump(attr + 3), Jump(attr + 3)]);
    }
    if variant.cascade() {
        exits.extend([branch(attr + 5, attr + 4), Jump(attr + 6), Jump(attr + 6)]);
    }
    if skin {
        // Each nonzero weight admits one more influence. All early exits
        // join at the instruction restoring the original vertex mask.
        for b in influences..transform - 1 {
            exits.push(branch(transform, b + 1));
        }
        exits.push(Jump(transform));
    }
    exits.extend([
        Jump(7 + d),
        branch(9 + d, 8 + d),
        Jump(9 + d),
        branch(12 + d, 10 + d),
        branch(12 + d, 11 + d),
        Jump(12 + d),
        branch(14 + d, 13 + d),
        Jump(14 + d),
        branch(16 + d, 15 + d),
        Jump(16 + d),
        End,
    ]);
    // Only the two packed-result writes are predicated in block 11.
    // Their lanes branch to 13; the complement computes div/rem in 12.
    let unpack = if selected {
        let LaneExit::Branch { when, .. } = *st.exits.get(11)? else {
            return None;
        };
        Some(when)
    } else {
        None
    };
    if !st.discards.is_empty()
        || st.exits.len() != exits.len()
        || st.guards.len() != exits.len()
        || st
            .guards
            .iter()
            .zip(&p.blocks)
            .enumerate()
            .any(|(b, (guards, block))| {
                guards.len() != block.insts.len()
                    || guards.iter().enumerate().any(|(i, g)| {
                        *g != if b == 11 && matches!(i, 2 | 3) {
                            unpack
                        } else {
                            None
                        }
                    })
            })
    {
        return None;
    }
    let write = |b: usize, i: usize, r| p.blocks[b].insts[i].write(r);
    let invalid = Atom::Uniform(write(9 + d, 16, Reg::Scc)?);
    for (b, exit) in exits.into_iter().enumerate() {
        if p.blocks[b].exit != exit {
            return None;
        }
        match (exit, st.exits[b]) {
            (Jump(a), LaneExit::Jump(c)) if a == c => continue,
            (End, LaneExit::End) => continue,
            (
                Exit::Branch { taken, not_taken },
                LaneExit::Branch {
                    when,
                    taken: t,
                    not_taken: f,
                },
            ) if (taken, not_taken) == (t, f) => {
                let node = st.bools.node(when)?;
                let shared = if b >= 6 + d { b - d } else { b };
                let expected = match shared {
                    _ if selected && b < transform => match b {
                        0 | 6 | 13 => (
                            Atom::Uniform(write(
                                0,
                                if variant == Variant::SelectedLinear {
                                    18
                                } else {
                                    15
                                },
                                Reg::Scc,
                            )?),
                            no,
                            yes,
                        ),
                        3 => (Atom::Uniform(write(3, 3, Reg::Scc)?), no, yes),
                        4 => (Atom::Uniform(write(4, 1, Reg::Scc)?), yes, no),
                        8 => (Atom::Uniform(write(8, 3, Reg::Scc)?), no, yes),
                        11 => (Atom::Lane(write(11, 1, S(126))?), no, yes),
                        16 => (Atom::Lane(write(16, 3, S(126))?), yes, no),
                        17 => (Atom::Uniform(write(17, 12, Reg::Scc)?), no, yes),
                        19 | 22 => (
                            Atom::Uniform(write(b, if b == 19 { 7 } else { 6 }, Reg::Scc)?),
                            no,
                            yes,
                        ),
                        _ => return None,
                    },
                    _ if packed && b < influences => match b {
                        0 | 3 | 5 => {
                            // Skip the optional limit fetch if either the packing exponent
                            // is zero or the indirect-limit flag (bit 27) is clear.
                            if b == 3
                                && st.bools.node(node.1)?
                                    != (Atom::Uniform(write(3, 25, Reg::Scc)?), no, yes)
                            {
                                return None;
                            }
                            let exponent = match variant {
                                Variant::PackedSkin => 16,
                                Variant::PackedSkinLinear => 17,
                                _ => 15,
                            };
                            (
                                Atom::Uniform(write(0, exponent, Reg::Scc)?),
                                if b == 3 { node.1 } else { no },
                                yes,
                            )
                        }
                        8 => (Atom::Lane(write(8, 3, S(126))?), yes, no),
                        9 => (Atom::Uniform(write(9, 12, Reg::Scc)?), no, yes),
                        11 | 14 | 17 => (
                            Atom::Uniform(write(b, p.blocks[b].insts.len() - 2, Reg::Scc)?),
                            no,
                            yes,
                        ),
                        _ => return None,
                    },
                    _ if skin && b < transform => {
                        if b == 0 || b >= influences {
                            (
                                Atom::Lane(write(b, p.blocks[b].insts.len() - 2, S(126))?),
                                yes,
                                no,
                            )
                        } else {
                            let cmp = if b == 1 {
                                23 + usize::from(variant.compact() || variant.has_uv())
                            } else {
                                p.blocks[b].insts.len() - 2
                            };
                            (Atom::Uniform(write(b, cmp, Reg::Scc)?), no, yes)
                        }
                    }
                    0 => (
                        Atom::Uniform(write(
                            0,
                            match variant {
                                Variant::CompactAffine => 14,
                                Variant::Depth => 15,
                                Variant::Linear | Variant::WideCascade => 19,
                                _ => 16,
                            },
                            Reg::Scc,
                        )?),
                        yes,
                        no,
                    ),
                    6 | 9 if b < 6 + d => (
                        Atom::Uniform(write(b, if b == 6 { 7 } else { 6 }, Reg::Scc)?),
                        no,
                        yes,
                    ),
                    3 | 7 | 9 => {
                        let i = p.blocks[b].insts.len() - 2;
                        (Atom::Lane(write(b, i, S(126))?), yes, no)
                    }
                    4 => (Atom::Uniform(write(4, 20, Reg::Scc)?), no, yes),
                    10 => (invalid, yes, no),
                    // Skip the export on invalid counts OR lane >= count.
                    12 | 14 => {
                        let i = if shared == 12 { 2 } else { 1 };
                        if st.bools.node(node.1)? != (Atom::Lane(write(b, i, S(106))?), yes, no) {
                            return None;
                        }
                        (invalid, node.1, yes)
                    }
                    _ => return None,
                };
                if node != expected {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(())
}

// Follow both branches of the UV format test, then follow each live
// component through the join with inactive lanes before position export.
fn parameter_exports(p: &Program, variant: Variant) -> Option<Vec<io::Export>> {
    let linear = variant.cell_relative();
    let transform = 6 + variant.extra();
    let merge = transform + 1;
    let export = transform + 9;
    let write = |b: usize, i: usize, r| p.blocks[b].insts[i].write(V(r));
    let join = |b: usize, r| p.blocks[b].phis.iter().find(|f| f.reg == V(r));
    let selected = variant.selected();
    let (vertex, uv_block, vertex_guard) = if selected { (17, 19, 16) } else { (4, 6, 3) };
    let color = uv_block + 3;
    if (variant.has_uv() && p.blocks[color].preds != [uv_block + 1, uv_block + 2])
        || (!linear && p.blocks[color + 3].preds != [color + 1, color + 2])
        || p.blocks[merge].preds != [vertex_guard, transform]
    {
        return None;
    }
    let mut params: Vec<_> = (1..=variant.parameter_count() as u8)
        .map(|row| io::Export {
            site: (export, row as usize),
            target: io::Target::Param {
                usage: winmac_shader::native::Usage::Generic,
                row,
            },
            values: [None; 4],
            compressed: false,
            done: false,
        })
        .collect();
    let output = |r, site: usize, source| {
        let phi = join(merge, r)?;
        (*phi.args.get(1)? == source && p.blocks[export].insts[site].read(V(r))? == phi.value)
            .then_some(phi.value)
    };
    if variant.has_uv() {
        let reg = if linear {
            1
        } else if selected {
            8
        } else {
            3
        };
        let (remap_site, scale) = if selected { (15, 2) } else { (23, 6) };
        let remap = write(vertex, remap_site, reg)?;
        if p.blocks[vertex].insts[remap_site + 1].read(V(reg))? != remap
            || p.blocks[uv_block].insts[6].read(V(reg))? != remap
            || (!linear && p.blocks[color].insts[4].read(V(reg))? != remap)
        {
            return None;
        }
        let uv = usize::from(linear);
        for r in 1..=2 {
            let mul = &p.blocks[uv_block + 2].insts[r as usize];
            let attr = join(color, r)?;
            if mul.read(V(r))? != write(uv_block + 2, 0, r)?
                || mul.read(S(7))? != p.blocks[vertex].insts[scale].write(S(7))?
                || attr.args
                    != [
                        write(uv_block + 1, 0, r)?,
                        write(uv_block + 2, r as usize, r)?,
                    ]
            {
                return None;
            }
            params[uv].values[(r - 1) as usize] = Some(output(r, uv + 1, attr.value)?);
        }
    }
    let clips = if linear {
        let (first, sites, cell_load, low, high) = if selected {
            (9, [34, 54, 63], 7, 10, 38)
        } else if variant == Variant::Depth {
            (1, [27, 43, 38], 1, 2, 33)
        } else {
            (5, [26, 38, 45], 1, 2, 30)
        };
        let ops = &p.blocks[transform].insts;
        let cell = ops[cell_load].write(S(23))?;
        if ops[low].read(S(23))? != cell || ops[high].read(S(23))? != cell {
            return None;
        }
        for (i, site) in sites.into_iter().enumerate() {
            let r = first + i as u8;
            params[0].values[i] = Some(output(r, 1, write(transform, site, r)?)?);
        }
        if selected {
            [70, 73, 78, 82]
        } else {
            [50, 48, 53, 57]
        }
    } else {
        let first = if selected { 8 } else { 3 };
        for r in first..first + 4 {
            let attr = join(color + 3, r)?;
            if attr.args != [write(color + 1, 0, r)?, write(color + 2, 0, r)?] {
                return None;
            }
            params[1].values[(r - first) as usize] = Some(output(r, 2, attr.value)?);
        }
        if selected {
            [64, 63, 61, 62]
        } else {
            [25, 33, 28, 34]
        }
    };
    for (i, site) in clips.into_iter().enumerate() {
        let r = variant.position_base() + i as u8;
        output(r, 0, write(transform, site, r)?)?;
    }
    Some(params)
}

fn outputs(n: &NativeProgram, p: &Program, variant: Variant) -> Option<()> {
    use io::Target::{Position, Primitive};
    let io = io::raise(p, n).ok()?;
    let input = |r| {
        p.inputs
            .iter()
            .find(|(reg, _)| *reg == r)
            .map(|(_, id)| *id)
    };
    if io.inputs
        != [
            (input(S(3))?, io::Input::MergedWaveInfo),
            (input(V(5))?, io::Input::MeshGroup),
        ]
        || !io.interps.is_empty()
    {
        return None;
    }
    let export = |site, target, values| io::Export {
        site,
        target,
        values,
        compressed: false,
        done: true,
    };
    let primitive = |block: usize, index: usize, site, reg| {
        let value = p.blocks[block].insts[index].write(V(reg))?;
        Some(export(
            (block, site),
            Primitive,
            [Some(value), None, None, None],
        ))
    };
    let d = variant.extra();
    let pos = variant.position_base();
    let position = [0, 1, 2, 3].map(|i| p.blocks[15 + d].insts[0].read(V(pos + i)));
    let mut expected = vec![
        export((11 + d, 2), Position(0), [None; 4]),
        primitive(11 + d, 1, 3, variant.primitive_regs()[1])?,
        primitive(13 + d, 8, 9, variant.primitive_result())?,
        export((15 + d, 0), Position(0), position),
    ];
    if variant.parameter_count() != 0 {
        if variant.skinned() {
            expected.extend(skin_parameters(p, variant)?);
        } else {
            expected.extend(parameter_exports(p, variant)?);
        }
    }
    (position.iter().all(Option::is_some) && io.exports == expected).then_some(())
}

// Track every memory operation, including the root SRV's constructed
// descriptor and the indirect arm. A table address tracks to a common
// parameter, not necessarily the range of the individual descriptor.
fn provenance(
    n: &NativeProgram,
    p: &Program,
    st: &Structured,
    offsets: [i32; 3],
    variant: Variant,
) -> Option<()> {
    use ResourceType::{Cbv, Srv};
    use RootType::{Constants, Descriptor, ResourceHeap, Table};
    let res = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
    let user = variant.raw_user();
    let slot = if variant.compact() { 2 } else { 3 };
    let geometry_site = (0, variant.meshlet_site());
    let words = variant.constant_words();
    let heap_user = user + 2 + words;
    let mut params = [0; 5];
    for (i, (reg, kind, user, slot, size, word)) in [
        (17, Table, 9, 1, 1, 0),
        (8 + user, Descriptor, user, slot, 2, 0),
        (9 + user, Descriptor, user, slot, 2, 1),
        (
            10 + user,
            Constants,
            user + 2,
            slot + 1,
            u32::from(words),
            0,
        ),
        (8 + heap_user, ResourceHeap, heap_user, 0, 1, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let &(id, index, w) = res.params.get(i)?;
        let root = n.layout.get(index)?;
        if (root.root, root.user_data, root.slot, root.sgprs, w) != (kind, user, slot, size, word)
            || !p.inputs.contains(&(S(reg), id))
        {
            return None;
        }
        params[i] = index;
    }
    let [table, raw, high, _, heap] = params;
    if res.params.len() != 5 || raw != high {
        return None;
    }
    let [geometry, object, view] = offsets.map(|x| x as u32);
    let linear = variant.cell_relative();
    let direct = |param, offset| Address {
        param,
        offset,
        dynamic: None,
    };
    let transform = 6 + variant.extra();
    let mut loads = vec![
        (geometry_site, direct(table, geometry)),
        (
            (2, 4),
            Address {
                param: heap,
                offset: 0,
                dynamic: Some(p.blocks[2].insts[2].write(S(variant.heap_offset()))?),
            },
        ),
    ];
    if linear {
        loads.extend([
            ((transform, 0), direct(table, view)),
            ((transform, 4), direct(table, object)),
            ((transform, 5), direct(table, object + 32)),
        ]);
    } else {
        let (first, second) = if variant.affine() {
            (view, object)
        } else {
            (object, view)
        };
        loads.extend([
            ((transform, 0), direct(table, first)),
            ((transform, 1), direct(table, second)),
        ]);
    }
    if res.scalar != loads {
        return None;
    }
    let loaded = |load| Source::Loaded { load, first: 0 };
    let built = Source::Built {
        address: direct(raw, 0),
        bits: 65536,
        words: [u32::MAX, 285298604],
    };
    let mut accesses = vec![
        ((1, 0), loaded(geometry_site)),
        ((2, 8), loaded((2, 4))),
        ((3, 1), loaded(geometry_site)),
        ((3, 4), loaded(geometry_site)),
    ];
    let params = variant.has_uv();
    accesses.extend([
        ((4, if params { 4 } else { 5 }), built.clone()),
        ((4, if params { 6 } else { 10 }), built.clone()),
        ((4, 13), loaded(geometry_site)),
        ((4, 25), built.clone()),
    ]);
    if params {
        accesses.extend([6, 7, 8].map(|b| ((b, 0), built.clone())));
        if !linear {
            accesses.extend([10, 11].map(|b| ((b, 0), built.clone())));
        }
    } else {
        accesses.push(((4, 26), built));
    }
    if linear {
        accesses.push(((transform, 1), loaded((transform, 0))));
        accesses.extend((6..=9).map(|i| ((transform, i), loaded((transform, 4)))));
        accesses.extend((10..=11).map(|i| ((transform, i), loaded((transform, 5)))));
    } else if variant.affine() {
        accesses.extend((2..=5).map(|i| ((transform, i), loaded((transform, 1)))));
        accesses.push(((transform, 15), loaded((transform, 0))));
    } else {
        accesses.extend([((6, 2), loaded((6, 0))), ((6, 3), loaded((6, 1)))]);
    }
    accesses.push(((transform + 2, 2), loaded(geometry_site)));
    if accesses.len() != res.descriptors.len() {
        return None;
    }
    for (desc, (site, source)) in res.descriptors.iter().zip(accesses) {
        if desc.site != site || desc.role != Role::Resource || desc.source != source {
            return None;
        }
    }
    // Match the exact used ranges to their root entries, not just the
    // table base. Shader register numbers vary with the root signature.
    let mut bindings = vec![
        (Table, Srv, 9, 1, geometry, 1),
        (Table, Srv, 9, 1, object, 64),
        (Table, Cbv, 9, 1, view, 0),
        (Descriptor, Srv, user, slot, 0, 1),
        (Constants, Cbv, user + 2, slot + 1, 0, 0),
    ];
    if linear {
        bindings.push((Table, Cbv, 9, 1, object + 32, 0));
    }
    check_bindings(n, words, bindings)
}

fn check_bindings(
    n: &NativeProgram,
    words: u8,
    bindings: impl IntoIterator<Item = (RootType, ResourceType, u8, u8, u32, u32)>,
) -> Option<()> {
    use RootType::{Constants, Table};
    for (root, kind, user, slot, offset, stride) in bindings {
        let mut used = n.used.iter().filter(|u| {
            u.root == root
                && u.user_data == user
                && u.slot == slot
                && u.table_offset_dwords == offset / 4
        });
        let u = used.next()?;
        if used.next().is_some() || u.kind != kind || u.dwords != 4 || u.stride != stride {
            return None;
        }
        let mut ranges = n.layout.iter().filter(|r| {
            r.root == root
                && r.user_data == user
                && r.slot == slot
                && r.table_offset_dwords == offset / 4
        });
        let range = ranges.next()?;
        if ranges.next().is_some()
            || range.base_register != u.lower_bound
            || range.sgprs
                != match root {
                    Table => 1,
                    Constants => u32::from(words),
                    _ => 2,
                }
        {
            return None;
        }
    }
    Some(())
}

// Static descriptor records in native order. Table 8 is independent of
// table 9: in some root signatures the palette and object offsets coincide.
// (site, table user word, SGPR base, stride, byte displacement)
type DescriptorSite = (resource::Site, u8, u8, u32, u32);
const SKIN_SITES: [DescriptorSite; 5] = [
    ((0, 12), 9, 32, 1, 0),
    ((6, 0), 8, 0, 48, 0),
    ((6, 1), 9, 4, 128, 48),
    ((10, 1), 9, 0, 64, 0),
    ((10, 2), 9, 16, 0, 352),
];

fn skin_provenance(
    n: &NativeProgram,
    p: &Program,
    st: &Structured,
    variant: Variant,
    sched: &SkinSchedule,
    sites: &[DescriptorSite],
    offsets: &[i32],
) -> Option<()> {
    use ResourceType::{Cbv, Srv};
    use RootType::{Descriptor, Table};
    let res = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
    let packed = variant.packed_skin();
    if res.params.len() != 4 + usize::from(packed) || res.scalar.len() != sites.len() {
        return None;
    }
    let user = variant.raw_user();
    let slot = user - 8;
    let mut params = [0; 4];
    for (i, (reg, kind, user, slot, size, word)) in [
        (16, Table, 8, 0, 1, 0),
        (17, Table, 9, 1, 1, 0),
        (8 + user, Descriptor, user, slot, 2, 0),
        (9 + user, Descriptor, user, slot, 2, 1),
    ]
    .into_iter()
    .enumerate()
    {
        let (id, index, w) = res.params[i];
        let root = n.layout.get(index)?;
        if (root.root, root.user_data, root.slot, root.sgprs, w) != (kind, user, slot, size, word)
            || !p.inputs.contains(&(S(reg), id))
        {
            return None;
        }
        params[i] = index;
    }
    let [palette, table, raw, high] = params;
    if raw != high {
        return None;
    }
    let direct = |param, offset| Address {
        param,
        offset,
        dynamic: None,
    };
    let mut bindings = vec![(Descriptor, Srv, user, slot, 0, 1)];
    if packed {
        let (id, index, word) = res.params[4];
        let root = n.layout.get(index)?;
        if (root.root, root.user_data, root.slot, root.sgprs, word)
            != (RootType::Constants, user + 2, slot + 1, 2, 0)
            || !p.inputs.contains(&(S(10 + user), id))
        {
            return None;
        }
        bindings.push((RootType::Constants, Cbv, user + 2, slot + 1, 0, 0));
    }
    for (i, (site, user, _, stride, _)) in sites.iter().copied().enumerate() {
        let offset = offsets[i] as u32;
        let param = if user == 8 { palette } else { table };
        if res.scalar[i] != (site, direct(param, offset)) {
            return None;
        }
        bindings.push((
            Table,
            if stride == 0 { Cbv } else { Srv },
            user,
            user - 8,
            offset,
            stride,
        ));
    }
    check_bindings(n, if packed { 2 } else { 0 }, bindings)?;
    let loaded = |load| Source::Loaded { load, first: 0 };
    let built = Source::Built {
        address: direct(raw, 0),
        bits: 65536,
        words: [u32::MAX, 285298604],
    };
    let mut accesses = vec![];
    let geo = sites[0].0;
    let b = sched.first;
    let t = b + 4;
    if packed {
        let linear = variant.cell_relative();
        let first = match variant {
            Variant::PackedSkin => 21,
            Variant::PackedSkinLinear => 22,
            _ => 20,
        };
        accesses.extend([
            ((0, first), loaded(geo)),
            ((1, 0), loaded(geo)),
            ((4, 3), loaded((4, 0))),
            ((5, 1), loaded(geo)),
            ((5, 3), loaded(geo)),
            ((9, 1), built.clone()),
            ((9, 2), built.clone()),
            ((9, 5), loaded(geo)),
            ((9, 17), built.clone()),
        ]);
        if !variant.has_uv() {
            accesses.push(((9, 18), built.clone()));
        }
        // The three format diamonds can occur in either attribute order.
        for block in (11..b).step_by(3) {
            if block != 17 {
                accesses.push(((block, 0), built.clone()));
            }
            if block == if variant.cascade() { 14 } else { 11 } {
                accesses.extend([1, 12].map(|i| ((block, i), built.clone())));
            }
            accesses.extend([1, 2].map(|i| ((block + i, 0), built.clone())));
        }
        for (i, j) in [
            (3, 0),
            (7, 4),
            (8, 5),
            (11, 4),
            (12, 10),
            (13, 1),
            (if linear { 25 } else { 19 }, 4),
        ] {
            accesses.push(((b, i), loaded((b, j))));
        }
        let first_row = if linear { 28 } else { 20 };
        accesses.extend((first_row..first_row + 3).map(|i| ((b, i), loaded((b, 9)))));
        for bone in 1..4 {
            accesses.extend(
                sched
                    .loads(bone, true)
                    .map(|i| ((b + bone, i), loaded((b, 9)))),
            );
        }
        if linear {
            accesses.extend([
                ((t, 20), loaded((t, 1))),
                ((t, 22), loaded((t, 3))),
                ((t, 25), loaded((t, 3))),
            ]);
        } else {
            accesses.extend([
                ((t, 6), loaded((b, 1))),
                ((t, if variant.cascade() { 20 } else { 19 }), loaded((t, 1))),
            ]);
        }
    } else {
        let meshlet_reads = match variant {
            Variant::CompactSkin => [15, 16, 21],
            Variant::SkinCascade => [15, 17, 21],
            _ => [17, 19, 23],
        };
        accesses.extend(meshlet_reads.map(|i| ((0, i), loaded(geo))));
        if variant.has_uv() {
            accesses.extend([12, 14].map(|i| ((1, i), built.clone())));
            accesses.push(((1, 17), loaded(geo)));
            accesses.push(((1, 29), built.clone()));
            let reads: &[(usize, usize)] = if variant.cascade() {
                &[
                    (3, 0),
                    (4, 0),
                    (5, 0),
                    (6, 0),
                    (6, 1),
                    (6, 12),
                    (7, 0),
                    (8, 0),
                    (10, 0),
                    (11, 0),
                ]
            } else {
                &[
                    (3, 0),
                    (3, 1),
                    (3, 13),
                    (4, 0),
                    (5, 0),
                    (6, 0),
                    (7, 0),
                    (8, 0),
                ]
            };
            accesses.extend(reads.iter().map(|&site| (site, built.clone())));
        } else {
            let shift = usize::from(variant.compact());
            accesses.extend([12, 13].map(|i| ((1, i + shift), built.clone())));
            accesses.push(((1, 16 + shift), loaded(geo)));
            accesses.extend(
                [
                    (1, 28 + shift),
                    (1, 29 + shift),
                    (3, 0),
                    (3, 1),
                    (3, 13),
                    (4, 0),
                    (5, 0),
                ]
                .map(|site| (site, built.clone())),
            );
        }
        if variant.affine() {
            accesses
                .extend([4, 5, 6, 7, 8].map(|i| ((b, i), loaded((b, if i == 6 { 2 } else { 0 })))));
        } else {
            accesses.push(((b, 3), loaded((b, 1))));
        }
        for bone in 0..4 {
            accesses.extend(
                sched
                    .loads(bone, variant.affine())
                    .map(|i| ((b + bone, i), loaded((b, usize::from(variant.affine()))))),
            );
        }
        if variant.cell_relative() {
            accesses.extend([
                ((t, 17), loaded((t, 3))),
                ((t, 18), loaded((t, 2))),
                ((t, 19), loaded((t, 2))),
            ]);
        } else if variant.affine() {
            accesses.push(((t, 14), loaded((t, 1))));
        } else {
            accesses.extend([((t, 13), loaded((t, 1))), ((t, 14), loaded((t, 2)))]);
        }
    }
    accesses.push(((t + 2, 2), loaded(geo)));
    (res.descriptors.len() == accesses.len()
        && res
            .descriptors
            .iter()
            .zip(accesses)
            .all(|(d, (site, src))| d.site == site && d.role == Role::Resource && d.source == src))
    .then_some(())
}

// A mesh_skin record certifies the shader, not its weights. The initial
// backend must still validate [255,0,0,0] for every active vertex, the
// full original index read and each selected 48-byte palette entry.
fn skin_export(
    n: &NativeProgram,
    p: &Program,
    st: &Structured,
    variant: Variant,
) -> Option<Vec<Record>> {
    let StageIo::Ms(ms) = &n.io else { return None };
    let packed = variant.packed_skin();
    let linear = variant.cell_relative();
    let sched = if packed {
        SkinSchedule::packed(variant)
    } else {
        SkinSchedule::new(variant)
    };
    let b = sched.first;
    let t = b + 4;
    let signature = [0, 1].map(|param| winmac_shader::native::VsOutput {
        usage: winmac_shader::native::Usage::Generic,
        row: param + 1,
        param,
        fp16: false,
        pack2: false,
    });
    if n.used.len() != (if packed { 11 } else { 6 }) + usize::from(linear)
        || ms.outputs != signature[..variant.parameter_count()]
        || p.blocks.len() != t + 11
    {
        return None;
    }
    // Affine variants fetch object rows before skinning. Linear loads
    // camera/projection before origin. Preserve these original sites.
    let mut sites = if packed {
        // Static descriptors only. The optional limit reads a dynamic
        // byte offset in the second SRV; it is not a heap descriptor.
        let map = if linear { 0 } else { 4 };
        vec![
            ((0, variant.meshlet_site()), 9, 24, 1, 0),
            ((4, 0), 8, if variant.has_uv() { 0 } else { 4 }, 1, 0),
            ((b, 0), 9, map, 4, 0),
            ((b, 1), 9, 4 - map, 0, 208),
            ((b, 4), 9, 8, 64, 0),
            ((b, 5), 9, map, 4, 0),
            ((b, 9), 8, map, 48, 0),
            ((b, 10), 9, 12, 128, 48),
            ((t, 1), 9, if linear { 4 } else { 20 }, 4, 0),
        ]
    } else if variant.affine() {
        vec![
            ((0, variant.meshlet_site()), 9, 20, 1, 0),
            ((b, 0), 9, 4, 64, 0),
            ((b, 1), 8, 0, 48, 0),
            ((b, 2), 9, 8, 128, 48),
        ]
    } else {
        SKIN_SITES.to_vec()
    };
    if packed {
        if linear {
            sites.push(((t, 3), 9, 0, 0, 400));
        }
    } else if variant.cell_relative() {
        sites.extend([((t, 2), 9, 0, 0, 400), ((t, 3), 9, 4, 0, 208)]);
    } else if variant.affine() {
        sites.push(((t, 1), 9, 0, 0, 352));
    }
    let mut offsets = vec![];
    for (i, &((block, j), table, _, _, _)) in sites.iter().enumerate() {
        let Fields::Smem { offset, .. } = p.blocks[block].insts.get(j)?.fields else {
            return None;
        };
        if offset < 0
            || offset % 32 != 0
            || (0..i).any(|k| sites[k].1 == table && offsets[k] == offset)
        {
            return None;
        }
        offsets.push(offset);
    }
    let name = if packed {
        packed_groups(p, variant, offsets[0], offsets[1])?;
        packed_attributes(p, variant)?;
        packed_first(p, variant, &sched, offsets[2..8].try_into().ok()?)?;
        skin_influences(p, variant, &sched, offsets[6], offsets[7], offsets[4])?;
        packed_transform(p, variant, offsets[8], offsets.get(9).copied())?;
        packed_triangles(p, variant)?;
        match variant {
            Variant::PackedSkin => "mesh_packed_skin",
            Variant::PackedSkinLinear => "mesh_packed_skin_linear",
            Variant::PackedSkinCascade => "mesh_packed_skin_cascade",
            _ => return None,
        }
    } else {
        let (palette, base, object) = if variant.affine() {
            (offsets[2], offsets[3], offsets[1])
        } else {
            (offsets[1], offsets[2], offsets[3])
        };
        skin_inputs(p, variant, offsets[0])?;
        skin_influences(p, variant, &sched, palette, base, object)?;
        let name = match variant {
            Variant::SkinLinear => {
                skin_linear(p, offsets[4], offsets[5])?;
                "mesh_skin_linear"
            }
            Variant::SkinCascade | Variant::SkinAffine => {
                skin_affine(p, variant, &sched, offsets[4])?;
                if variant.cascade() {
                    "mesh_skin_cascade"
                } else {
                    "mesh_skin_affine"
                }
            }
            _ => {
                skin_projective(p, object, offsets[4])?;
                "mesh_skin"
            }
        };
        allocation_exports(p, variant)?;
        name
    };
    flow(p, st, variant)?;
    if packed {
        packed_ssa(p, variant, &sched)?;
    } else {
        skin_ssa(p, variant, &sched)?;
    }
    outputs(n, p, variant)?;
    skin_provenance(n, p, st, variant, &sched, &sites, &offsets)?;
    let mut header = Record::new(name)?;
    header.width = 128;
    header.table = variant.raw_user().into();
    if packed {
        header.offset = header.table + 2;
    }
    header.displacement = u32::from(variant.affine());
    descriptor_records(p, header, sites)
}

fn descriptor_records(
    p: &Program,
    header: Record,
    sites: impl IntoIterator<Item = DescriptorSite>,
) -> Option<Vec<Record>> {
    let mut out = vec![header];
    for ((b, j), table, base, stride, displacement) in sites {
        let Fields::Smem { offset, .. } = p.blocks[b].insts[j].fields else {
            return None;
        };
        let inst = &p.blocks[b].insts[j];
        let mut r = Record::new(inst.name())?;
        r.block = b as u32;
        r.index = j as u32;
        r.width = 4;
        r.table = table.into();
        r.stride = stride;
        r.displacement = displacement;
        r.offset = offset as u32;
        for (i, id) in r.dst.iter_mut().enumerate() {
            *id = inst.write(S(base + i as u8))?.0;
        }
        out.push(r);
    }
    Some(out)
}

// These schedules are acyclic. Propagate every register definition through
// the proven edges, retaining only common values at a join unless an exact
// phi supplies its replacement. This checks implicit FMAC reads, inactive
// lanes, scalar descriptor halves and reused registers as well as payloads.
fn packed_ssa(p: &Program, variant: Variant, sched: &SkinSchedule) -> Option<()> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut preds = vec![vec![]; p.blocks.len()];
    let mut exits: Vec<BTreeMap<_, _>> = Vec::new();
    let mut defs = BTreeSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if block.preds != preds[b] {
            return None;
        }
        for next in block.exit.successors() {
            preds.get_mut(next)?.push(b);
        }
        let mut live = if b == 0 {
            let mut input = BTreeMap::new();
            for &(reg, id) in &p.inputs {
                if !defs.insert(id.0) || input.insert(reg, id).is_some() {
                    return None;
                }
            }
            input
        } else {
            let (&first, rest) = block.preds.split_first()?;
            let mut live = exits.get(first)?.clone();
            for &from in rest {
                let path = exits.get(from)?;
                live.retain(|reg, id| path.get(reg) == Some(id));
            }
            live
        };
        for phi in &block.phis {
            if !defs.insert(phi.value.0)
                || phi.args.len() != block.preds.len()
                || block.preds.len() < 2
            {
                return None;
            }
            for (&from, arg) in block.preds.iter().zip(&phi.args) {
                if exits[from].get(&phi.reg)? != arg {
                    return None;
                }
            }
            live.insert(phi.reg, phi.value);
        }
        for inst in &block.insts {
            for (reg, id) in &inst.reads {
                if live.get(reg)? != id {
                    return None;
                }
            }
            for &(reg, id) in &inst.writes {
                if !defs.insert(id.0) {
                    return None;
                }
                live.insert(reg, id);
            }
        }
        exits.push(live);
    }
    let b = sched.first;
    let t = b + 4;
    let inst = |b: usize, i: usize| &p.blocks[b].insts[i];
    let linear = variant.cell_relative();
    let instance = V(match variant {
        Variant::PackedSkin => 8,
        Variant::PackedSkinLinear => 10,
        _ => 14,
    });
    let object = V(sched.object_rows[0] + 8);
    let base = V(sched.rows[0][0] - 2);
    let select = if linear { 21 } else { 16 };
    if inst(b, 3).read(instance)? != inst(3, 22).write(instance)?
        || inst(b, 6).read(instance)? != inst(b, 3).write(instance)?
        || inst(b, select).read(object)? != inst(b, 8).write(object)?
        || inst(b, select).read(S(12))? != inst(b, 12).write(S(12))?
    {
        return None;
    }
    for bone in 0..4 {
        let add = if bone == 0 {
            if linear { 24 } else { 18 }
        } else if bone == 3 {
            1
        } else {
            2
        };
        if inst(b + bone, add).read(base)? != inst(b, select).write(base)? {
            return None;
        }
        let loads = if bone == 0 {
            if linear { [30, 28, 29] } else { [22, 20, 21] }
        } else {
            sched.loads(bone, true)
        };
        let weights = if variant.cascade() { 14 } else { 11 };
        let weight = V(sched.weight + bone as u8);
        let w = inst(weights, 12).write(weight)?;
        for i in 0..12 {
            let c = if bone == 0 { sched.order[i] } else { i };
            let math = inst(b + bone, if bone == 0 { 37 + i } else { loads[2] + 1 + i });
            let src = V(sched.rows[bone][c / 4] + (c % 4) as u8);
            let reg = V(sched.accum[c]);
            let acc = p.blocks[t].phis.iter().find(|f| f.reg == reg)?;
            if *acc.args.get(bone)? != math.write(reg)?
                || math.read(weight)? != w
                || math.read(src)? != inst(b + bone, loads[c / 4]).write(src)?
                || (bone > 0 && math.read(reg)? != acc.args[bone - 1])
                || inst(t, sched.consumers[c]).read(reg)? != acc.value
            {
                return None;
            }
        }
    }
    Some(())
}

// Compute the two corrected lane quotients only when packing is enabled.
// A zero exponent bypasses the arithmetic and retains the original group.
fn packed_lane_division(
    p: &Program,
    variant: Variant,
    group: Operand,
    exponent: Operand,
) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let (header, inv_v, inv_t, mul, count, skip) = match variant {
        Variant::SelectedLinear => (s(0), s(7), s(1), s(14), s(3), 3),
        Variant::SelectedCascade => (s(1), s(14), s(2), s(15), s(3), 4),
        Variant::PackedSkin => (s(5), s(12), s(6), s(13), s(7), 3),
        Variant::PackedSkinLinear => (s(0), s(12), s(1), s(13), s(3), 4),
        Variant::PackedSkinCascade => (s(1), s(12), s(2), s(13), s(3), 4),
        _ => return None,
    };
    let [quotient, rem, tmp, vertex_lane, primitive_lane, expanded] =
        if matches!(variant, Variant::PackedSkin | Variant::PackedSkinLinear) {
            [1, 2, 3, 4, 5, 1]
        } else {
            [2, 3, 4, 1, 2, 3]
        }
        .map(v);
    block(
        1,
        &[
            ("s_buffer_load_dword", load(header, scalar(24, 4), 12)),
            ("s_lshl_b32", sop(group, &[group, exponent])),
            ("s_and_b32", sop(inv_v, &[header, lit(127)])),
            ("s_bfe_u32", sop(inv_t, &[header, lit(0x70007)])),
            ("s_add_i32", sop(count, &[inv_v, k(1)])),
            ("s_not_b32", sop(inv_v, &[inv_v])),
            ("v_cvt_f32_ubyte0", valu(v(1), &[count])),
            ("s_add_i32", sop(header, &[inv_t, k(1)])),
            ("s_not_b32", sop(inv_t, &[inv_t])),
            ("v_rcp_iflag_f32", valu(v(1), &[v(1)])),
            ("v_mul_legacy_f32", valu(v(1), &[lit(0x4f7f_fffe), v(1)])),
            ("v_cvt_u32_f32", valu(v(1), &[v(1)])),
            ("v_readfirstlane_b32", valu(mul, &[v(1)])),
            ("s_mul_i32", sop(inv_v, &[inv_v, mul])),
            ("s_mul_hi_u32", sop(inv_v, &[mul, inv_v])),
            ("s_add_i32", sop(mul, &[mul, inv_v])),
            ("v_mul_hi_u32", valu(v(1), &[v(0), mul])),
            ("v_mul_lo_u32", valu(v(2), &[v(1), count])),
            ("v_add_nc_u32", valu(v(3), &[k(1), v(1)])),
            ("v_sub_nc_u32", valu(v(2), &[v(0), v(2)])),
            ("v_cmp_le_u32", valu(pair(106), &[count, v(2)])),
            ("v_cndmask_b32", valu(v(1), &[v(1), v(3), pair(106)])),
            ("v_subrev_nc_u32", valu(v(3), &[count, v(2)])),
            ("v_cndmask_b32", valu(v(2), &[v(2), v(3), pair(106)])),
            ("v_cmp_le_u32", valu(pair(106), &[count, v(2)])),
            ("v_add_nc_u32", valu(v(2), &[k(1), v(1)])),
            ("v_cndmask_b32", valu(vertex_lane, &[v(1), v(2), pair(106)])),
            ("v_cvt_f32_ubyte0", valu(quotient, &[header])),
            ("v_rcp_iflag_f32", valu(quotient, &[quotient])),
            (
                "v_mul_legacy_f32",
                valu(quotient, &[lit(0x4f7f_fffe), quotient]),
            ),
            ("v_cvt_u32_f32", valu(quotient, &[quotient])),
            ("v_readfirstlane_b32", valu(count, &[quotient])),
            ("s_mul_i32", sop(inv_t, &[inv_t, count])),
            ("s_mul_hi_u32", sop(inv_t, &[count, inv_t])),
            ("s_add_i32", sop(count, &[count, inv_t])),
            ("v_mul_hi_u32", valu(quotient, &[v(0), count])),
            ("v_mul_lo_u32", valu(rem, &[quotient, header])),
            ("v_add_nc_u32", valu(tmp, &[k(1), quotient])),
            ("v_sub_nc_u32", valu(rem, &[v(0), rem])),
            ("v_cmp_le_u32", valu(pair(106), &[header, rem])),
            ("v_cndmask_b32", valu(quotient, &[quotient, tmp, pair(106)])),
            ("v_subrev_nc_u32", valu(tmp, &[header, rem])),
            ("v_cndmask_b32", valu(rem, &[rem, tmp, pair(106)])),
            ("v_cmp_le_u32", valu(pair(106), &[header, rem])),
            ("v_add_nc_u32", valu(rem, &[k(1), quotient])),
            (
                "v_cndmask_b32",
                valu(primitive_lane, &[quotient, rem, pair(106)]),
            ),
            ("v_add_nc_u32", valu(expanded, &[group, vertex_lane])),
            ("s_branch", control(skip)),
        ],
    )?;
    block(
        2,
        &[
            ("v_mov_b32", valu(primitive_lane, &[k(0)])),
            ("v_mov_b32", valu(expanded, &[group])),
            ("v_mov_b32", valu(vertex_lane, &[primitive_lane])),
        ],
    )?;
    Some(())
}

// Packed skin uses group / meshlet_count for the instance, not a
// heap key. Register triples below are (position, linear, cascade).
fn packed_groups(p: &Program, variant: Variant, geometry: i32, limit: i32) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let linear = variant.cell_relative();
    let cascade = variant.cascade();
    let r = |pos, depth, shadow| {
        if linear {
            depth
        } else if cascade {
            shadow
        } else {
            pos
        }
    };
    if linear {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(22), &[s(17)])),
                ("s_mov_b32", sop(s(1), &[s(20)])),
                ("s_mov_b32", sop(s(0), &[s(19)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_readfirstlane_b32", valu(s(2), &[v(5)])),
                ("s_mov_b32", sop(s(23), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(3), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(8), &[s(19)])),
                ("s_lshr_b32", sop(s(6), &[s(2), k(7)])),
                ("s_load_dwordx4", load(scalar(24, 4), pair(22), geometry)),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_or_b32", sop(s(9), &[s(20), lit(0x10000)])),
                ("s_lshr_b32", sop(s(7), &[s(21), k(29)])),
                ("s_mov_b32", sop(s(10), &[ALL])),
                ("s_cmp_eq_u32", cmp(s(7), k(0))),
                ("v_lshl_add_u32", valu(v(0), &[s(3), k(6), v(0)])),
                ("s_cselect_b64", sop(pair(4), &[pair(126), k(0)])),
                ("s_mov_b32", sop(s(11), &[lit(0x11014fac)])),
                ("s_and_b64", sop(pair(106), &[pair(126), pair(4)])),
                ("s_buffer_load_dword", load(s(2), scalar(24, 4), 0)),
                ("s_cbranch_vccnz", control(58)),
            ],
        )?;
    } else if cascade {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(22), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_readfirstlane_b32", valu(s(0), &[v(5)])),
                ("s_mov_b32", sop(s(23), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(1), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(8), &[s(18)])),
                ("s_lshr_b32", sop(s(6), &[s(0), k(7)])),
                ("s_load_dwordx4", load(scalar(24, 4), pair(22), geometry)),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_or_b32", sop(s(9), &[s(19), lit(0x10000)])),
                ("s_lshr_b32", sop(s(7), &[s(20), k(29)])),
                ("s_mov_b32", sop(s(10), &[ALL])),
                ("s_cmp_eq_u32", cmp(s(7), k(0))),
                ("v_lshl_add_u32", valu(v(0), &[s(1), k(6), v(0)])),
                ("s_cselect_b64", sop(pair(4), &[pair(126), k(0)])),
                ("s_mov_b32", sop(s(11), &[lit(0x11014fac)])),
                ("s_and_b64", sop(pair(106), &[pair(126), pair(4)])),
                ("s_buffer_load_dword", load(s(0), scalar(24, 4), 0)),
                ("s_cbranch_vccnz", control(58)),
            ],
        )?;
    } else {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(1), &[s(20)])),
                ("s_mov_b32", sop(s(0), &[s(19)])),
                ("s_mov_b32", sop(s(22), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("s_mov_b32", sop(s(23), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_load_dwordx4", load(scalar(24, 4), pair(22), geometry)),
                ("v_readfirstlane_b32", valu(s(2), &[v(5)])),
                ("s_bfe_u32", sop(s(3), &[s(3), lit(0x40018)])),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_lshr_b32", sop(s(10), &[s(2), k(7)])),
                ("s_or_b32", sop(s(1), &[s(20), lit(0x10000)])),
                ("s_lshr_b32", sop(s(11), &[s(21), k(29)])),
                ("v_lshl_add_u32", valu(v(0), &[s(3), k(6), v(0)])),
                ("s_cmp_eq_u32", cmp(s(11), k(0))),
                ("s_mov_b32", sop(s(2), &[ALL])),
                ("s_cselect_b64", sop(pair(8), &[pair(126), k(0)])),
                ("s_mov_b32", sop(s(3), &[lit(0x11014fac)])),
                ("s_and_b64", sop(pair(106), &[pair(126), pair(8)])),
                ("s_buffer_load_dword", load(s(4), scalar(24, 4), 0)),
                ("s_cbranch_vccnz", control(58)),
            ],
        )?;
    }
    let group = s(r(10, 6, 6));
    let exponent = s(r(11, 7, 7));
    packed_lane_division(p, variant, group, exponent)?;
    let divisor = s(r(4, 0, 0));
    let quotient = v(r(2, 2, 4));
    let rem = v(r(1, 1, 3));
    let tmp = v(r(3, 3, 5));
    let inverse = s(r(5, 1, 1));
    let correction = s(r(7, 3, 3));
    let flags = s(r(21, 21, 20));
    // Divide expanded group by the 17-bit meshlet count. The optional
    // limit affects the final partially filled pack, never the divisor.
    block(
        3,
        &[
            ("s_and_b32", sop(divisor, &[s(r(4, 2, 0)), lit(0x1ffff)])),
            ("s_mov_b32", sop(s(17), &[k(0)])),
            ("v_cvt_f32_u32", valu(quotient, &[divisor])),
            ("s_sub_i32", sop(correction, &[k(0), divisor])),
            ("s_mov_b32", sop(s(r(6, 2, 2)), &[k(0)])),
            ("v_rcp_iflag_f32", valu(quotient, &[quotient])),
            (
                "v_mul_legacy_f32",
                valu(quotient, &[lit(0x4f7ffffe), quotient]),
            ),
            ("v_cvt_u32_f32", valu(quotient, &[quotient])),
            ("v_readfirstlane_b32", valu(inverse, &[quotient])),
            ("s_mul_i32", sop(correction, &[correction, inverse])),
            ("s_mul_hi_u32", sop(correction, &[inverse, correction])),
            ("s_add_i32", sop(inverse, &[inverse, correction])),
            ("v_mul_hi_u32", valu(quotient, &[rem, inverse])),
            ("v_mul_lo_u32", valu(tmp, &[quotient, divisor])),
            ("v_sub_nc_u32", valu(rem, &[rem, tmp])),
            ("v_add_nc_u32", valu(tmp, &[k(1), quotient])),
            ("v_cmp_le_u32", valu(pair(106), &[divisor, rem])),
            ("v_cndmask_b32", valu(quotient, &[quotient, tmp, pair(106)])),
            ("v_subrev_nc_u32", valu(tmp, &[divisor, rem])),
            ("v_cndmask_b32", valu(rem, &[rem, tmp, pair(106)])),
            ("v_add_nc_u32", valu(tmp, &[k(1), quotient])),
            ("v_cmp_le_u32", valu(pair(106), &[divisor, rem])),
            (
                "v_cndmask_b32",
                valu(v(r(8, 10, 14)), &[quotient, tmp, pair(106)]),
            ),
            ("v_subrev_nc_u32", valu(quotient, &[divisor, rem])),
            ("s_and_b32", sop(divisor, &[flags, lit(0x8000000)])),
            ("s_cmp_eq_u32", cmp(divisor, k(0))),
            ("s_cselect_b64", sop(pair(r(4, 0, 0)), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(rem, &[rem, quotient, pair(106)])),
            (
                "s_or_b64",
                sop(pair(r(4, 0, 0)), &[pair(r(4, 0, 0)), pair(r(8, 4, 4))]),
            ),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(r(4, 0, 0))])),
            ("s_cbranch_vccnz", control(10)),
        ],
    )?;
    block(
        4,
        &[
            (
                "s_load_dwordx4",
                load(scalar(r(4, 0, 0), 4), pair(16), limit),
            ),
            ("s_lshl_b32", sop(s(12), &[flags, k(2)])),
            ("s_and_b32", sop(s(12), &[s(12), lit(0x1ffffffc)])),
            (
                "s_buffer_load_dword",
                indirect(divisor, scalar(r(4, 0, 0), 4), 12),
            ),
            ("s_lshr_b32", sop(s(r(6, 2, 2)), &[divisor, k(15)])),
        ],
    )?;
    let vertices = v(r(7, 19, 19));
    let primitives = v(r(3, 3, 7));
    let bias = v(r(1, 1, 5));
    let stream = s(r(32, 46, 46));
    // Decode the record at 12+16*remainder and both high stream bits.
    block(
        5,
        &[
            ("v_lshlrev_b32", valu(v(r(1, 1, 3)), &[k(4), v(r(1, 1, 3))])),
            (
                "s_buffer_load_dwordx2",
                load(pair(r(4, 0, 0)), scalar(24, 4), 0),
            ),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(r(8, 4, 4))])),
            (
                "buffer_load_dwordx2",
                buffer_offset(buffer(r(1, 1, 3), 2, r(1, 1, 3), 24, false), 12),
            ),
            ("s_lshl_b32", sop(s(r(4, 0, 0)), &[s(r(4, 0, 0)), k(4)])),
            (
                "s_and_b32",
                sop(s(r(7, 3, 3)), &[s(r(4, 0, 0)), lit(0x1ffff0)]),
            ),
            ("s_lshl_b32", sop(s(r(4, 0, 0)), &[s(r(5, 1, 1)), k(2)])),
            ("s_or_b32", sop(stream, &[s(r(7, 3, 3)), k(12)])),
            ("s_add_i32", sop(s(r(4, 0, 0)), &[stream, s(r(4, 0, 0))])),
            (
                "v_and_b32",
                valu(v(r(3, 3, 5)), &[lit(0xffff), v(r(2, 2, 4))]),
            ),
            ("v_lshlrev_b32", valu(v(6), &[k(2), v(r(1, 1, 3))])),
            ("v_and_b32", valu(v(7), &[lit(0x7f), v(r(1, 1, 3))])),
            (
                "v_bfe_u32",
                valu(v(r(9, 8, 8)), &[v(r(1, 1, 3)), k(7), k(7)]),
            ),
            (
                "v_lshrrev_b32",
                valu(v(r(2, 2, 4)), &[k(16), v(r(2, 2, 4))]),
            ),
            ("v_lshlrev_b32", valu(v(r(1, 1, 3)), &[k(1), v(r(1, 1, 3))])),
            (
                "v_and_or_b32",
                valu(v(r(6, 6, 5)), &[v(6), lit(0x10000), v(r(3, 3, 5))]),
            ),
            ("v_add_nc_u32", valu(vertices, &[k(1), v(7)])),
            ("v_add_nc_u32", valu(primitives, &[k(1), v(r(9, 8, 8))])),
            (
                "v_and_or_b32",
                valu(v(r(2, 2, 6)), &[v(r(1, 1, 3)), lit(0x10000), v(r(2, 2, 4))]),
            ),
            (
                "v_lshl_add_u32",
                valu(v(r(6, 9, 13)), &[v(r(6, 6, 5)), k(1), s(r(4, 0, 0))]),
            ),
            ("v_mov_b32", valu(bias, &[k(0)])),
            ("s_cbranch_vccnz", control(17)),
        ],
    )?;
    block(
        6,
        &[
            (
                "v_mul_lo_u32",
                valu(v(r(11, 7, 1)), &[vertices, v(r(4, 4, 1))]),
            ),
            ("s_lshl_b32", sop(s(r(4, 0, 0)), &[k(1), exponent])),
            ("v_mul_lo_u32", valu(bias, &[vertices, v(r(5, 5, 2))])),
            ("s_add_i32", sop(s(r(4, 0, 0)), &[group, s(r(4, 0, 0))])),
            (
                "s_min_u32",
                sop(s(r(4, 0, 0)), &[s(r(4, 0, 0)), s(r(6, 2, 2))]),
            ),
            ("s_sub_i32", sop(s(r(4, 0, 0)), &[s(r(4, 0, 0)), group])),
            (
                "v_sub_nc_u32",
                valu(v(r(13, 20, 20)), &[v(0), v(r(11, 7, 1))]),
            ),
            (
                "v_mul_lo_u32",
                valu(v(r(11, 7, 1)), &[primitives, v(r(5, 5, 2))]),
            ),
            ("v_mul_lo_u32", valu(vertices, &[s(r(4, 0, 0)), vertices])),
            (
                "v_mul_lo_u32",
                valu(primitives, &[s(r(4, 0, 0)), primitives]),
            ),
            ("v_sub_nc_u32", valu(v(r(4, 4, 8)), &[v(0), v(r(11, 7, 1))])),
            ("s_branch", control(3)),
        ],
    )?;
    block(
        7,
        &[
            ("v_mov_b32", valu(v(r(4, 4, 8)), &[v(0)])),
            ("v_mov_b32", valu(v(r(13, 20, 20)), &[v(0)])),
        ],
    )?;
    block(
        8,
        &[
            ("v_readfirstlane_b32", valu(s(30), &[vertices])),
            ("v_readfirstlane_b32", valu(s(31), &[primitives])),
            ("s_mov_b64", sop(pair(28), &[pair(126)])),
            ("v_cmpx_lt_u32", valu(pair(126), &[v(0), vertices])),
            (
                "s_cbranch_execz",
                control(if linear {
                    377
                } else if cascade {
                    362
                } else {
                    327
                }),
            ),
        ],
    )?;
    Some(())
}

fn packed_attributes(p: &Program, variant: Variant) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let linear = variant.cell_relative();
    let cascade = variant.cascade();
    let r = |pos, depth, shadow| {
        if linear {
            depth
        } else if cascade {
            shadow
        } else {
            pos
        }
    };
    // Remap and position unpack. Position-only splits the two CB loads.
    if !variant.has_uv() {
        block(
            9,
            &[
                ("v_lshl_add_u32", valu(v(5), &[v(13), k(1), v(6)])),
                ("s_buffer_load_dword", load(s(8), scalar(0, 4), 0)),
                (
                    "s_buffer_load_dwordx4",
                    load(scalar(4, 4), scalar(0, 4), 96),
                ),
                ("v_and_b32", valu(v(6), &[lit(0x7ffffffc), v(5)])),
                ("v_lshrrev_b32", valu(v(5), &[k(1), v(5)])),
                ("buffer_load_dword", buffer(6, 1, 6, 24, false)),
                ("v_and_b32", valu(v(5), &[k(1), v(5)])),
                ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(5)])),
                ("s_lshr_b32", sop(s(9), &[s(8), k(7)])),
                ("s_lshr_b32", sop(s(8), &[s(8), k(3)])),
                ("s_and_b32", sop(s(9), &[s(9), lit(0x1fffffc)])),
                ("s_and_b32", sop(s(8), &[s(8), k(60)])),
                ("s_cmp_eq_u32", cmp(s(7), k(0))),
                ("v_and_b32", valu(v(7), &[lit(0xffff), v(6)])),
                ("v_lshrrev_b32", valu(v(6), &[k(16), v(6)])),
                ("v_cndmask_b32", valu(v(9), &[v(7), v(6), pair(106)])),
                ("v_mad_u32_u24", valu(v(5), &[s(8), v(9), s(9)])),
                (
                    "s_buffer_load_dwordx4",
                    load(scalar(8, 4), scalar(0, 4), 112),
                ),
                ("buffer_load_dwordx2", buffer(5, 2, 5, 0, false)),
                ("v_lshlrev_b32", valu(v(7), &[k(8), v(6)])),
                (
                    "v_cvt_f32_u32",
                    Fields::Valu(Valu {
                        dst: Some(v(6)),
                        src: vec![v(6)],
                        sdwa: Some(Sdwa {
                            dst_sel: 6,
                            dst_unused: 0,
                            src_sel: [5, 0],
                            sext: 0,
                        }),
                        ..Valu::default()
                    }),
                ),
                ("v_perm_b32", valu(v(7), &[v(7), v(5), lit(0xc060500)])),
                ("v_lshrrev_b32", valu(v(5), &[k(8), v(5)])),
                ("v_cvt_f32_u32", valu(v(10), &[v(7)])),
                ("v_cvt_f32_u32", valu(v(5), &[v(5)])),
                ("v_fma_f32", valu(v(7), &[v(6), s(10), s(6)])),
                ("v_fma_f32", valu(v(6), &[v(10), s(9), s(5)])),
                ("v_fma_f32", valu(v(5), &[v(5), s(8), s(4)])),
                ("s_cbranch_scc1", control(9)),
            ],
        )?;
    } else {
        block(
            9,
            &[
                (
                    "v_lshl_add_u32",
                    valu(v(r(5, 5, 1)), &[v(20), k(1), v(r(9, 9, 13))]),
                ),
                if cascade {
                    ("s_buffer_load_dwordx2", load(pair(12), scalar(8, 4), 0))
                } else {
                    ("s_buffer_load_dword", load(s(12), scalar(8, 4), 0))
                },
                (
                    "s_buffer_load_dwordx8",
                    load(scalar(0, 8), scalar(8, 4), 96),
                ),
                (
                    "v_and_b32",
                    valu(v(r(6, 6, 2)), &[lit(0x7ffffffc), v(r(5, 5, 1))]),
                ),
                ("v_lshrrev_b32", valu(v(r(5, 5, 1)), &[k(1), v(r(5, 5, 1))])),
                (
                    "buffer_load_dword",
                    buffer(r(6, 6, 2), 1, r(6, 6, 2), 24, false),
                ),
                ("v_and_b32", valu(v(r(5, 5, 1)), &[k(1), v(r(5, 5, 1))])),
                ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(r(5, 5, 1))])),
                ("s_lshr_b32", sop(s(r(13, 13, 14)), &[s(12), k(7)])),
                ("s_lshr_b32", sop(s(12), &[s(12), k(3)])),
                (
                    "s_and_b32",
                    sop(s(r(13, 13, 14)), &[s(r(13, 13, 14)), lit(0x1fffffc)]),
                ),
                ("s_and_b32", sop(s(12), &[s(12), k(60)])),
                ("s_cmp_eq_u32", cmp(s(3), k(0))),
                (
                    "v_and_b32",
                    valu(v(r(7, 7, 3)), &[lit(0xffff), v(r(6, 6, 2))]),
                ),
                (
                    "v_lshrrev_b32",
                    valu(v(r(6, 6, 2)), &[k(16), v(r(6, 6, 2))]),
                ),
                (
                    "v_cndmask_b32",
                    valu(v(r(5, 5, 9)), &[v(r(7, 7, 3)), v(r(6, 6, 2)), pair(106)]),
                ),
                (
                    "v_mad_u32_u24",
                    valu(v(r(6, 6, 1)), &[s(12), v(r(5, 5, 9)), s(r(13, 13, 14))]),
                ),
                (
                    "buffer_load_dwordx2",
                    buffer(r(6, 6, 1), 2, r(6, 6, 1), 8, false),
                ),
                ("v_lshlrev_b32", valu(v(r(8, 8, 3)), &[k(8), v(r(7, 7, 2))])),
                (
                    "v_cvt_f32_u32",
                    Fields::Valu(Valu {
                        dst: Some(v(r(7, 7, 2))),
                        src: vec![v(r(7, 7, 2))],
                        sdwa: Some(Sdwa {
                            dst_sel: 6,
                            dst_unused: 0,
                            src_sel: [5, 0],
                            sext: 0,
                        }),
                        ..Valu::default()
                    }),
                ),
                (
                    "v_perm_b32",
                    valu(
                        v(r(8, 8, 3)),
                        &[v(r(8, 8, 3)), v(r(6, 6, 1)), lit(0xc060500)],
                    ),
                ),
                ("v_lshrrev_b32", valu(v(r(6, 6, 1)), &[k(8), v(r(6, 6, 1))])),
                (
                    "v_fma_f32",
                    valu(v(r(9, 9, 13)), &[v(r(7, 7, 2)), s(6), s(2)]),
                ),
                ("v_cvt_f32_u32", valu(v(r(8, 8, 4)), &[v(r(8, 8, 3))])),
                ("v_cvt_f32_u32", valu(v(r(6, 6, 1)), &[v(r(6, 6, 1))])),
                (
                    "v_fma_f32",
                    valu(v(r(8, 8, 4)), &[v(r(8, 8, 4)), s(5), s(1)]),
                ),
                (
                    "v_fma_f32",
                    valu(v(r(7, 7, 3)), &[v(r(6, 6, 1)), s(4), s(0)]),
                ),
                ("s_cbranch_scc1", control(9)),
            ],
        )?;
    }
    block(
        10,
        &[
            ("s_cmp_eq_u32", cmp(s(r(7, 3, 3)), k(1))),
            ("s_cselect_b64", sop(pair(r(4, 0, 0)), &[pair(126), k(0)])),
            (
                "v_cndmask_b32",
                valu(
                    v(r(10, 6, 1)),
                    &[v(r(5, 7, 3)), v(r(6, 8, 4)), pair(r(4, 0, 0))],
                ),
            ),
            (
                "v_cndmask_b32",
                valu(
                    v(r(6, 8, 4)),
                    &[v(r(6, 8, 4)), v(r(7, 9, 13)), pair(r(4, 0, 0))],
                ),
            ),
            (
                "v_cndmask_b32",
                valu(
                    v(r(5, 7, 3)),
                    &[v(r(7, 9, 13)), v(r(5, 7, 3)), pair(r(4, 0, 0))],
                ),
            ),
            ("v_mov_b32", valu(v(r(7, 9, 13)), &[v(r(10, 6, 1))])),
        ],
    )?;
    // Cascade computes UV before the index, Linear after it. All addresses
    // use the same remapped vertex; the index format is selected by nibble 5.
    let indices = if cascade { 14 } else { 11 };
    block(
        indices,
        &[
            (
                "s_buffer_load_dword",
                load(s(r(5, 1, 1)), scalar(r(0, 8, 8), 4), 24),
            ),
            (
                "s_buffer_load_dword",
                load(s(r(4, 0, 0)), scalar(r(0, 8, 8), 4), 32),
            ),
            ("s_lshr_b32", sop(s(r(6, 2, 2)), &[s(r(5, 1, 1)), k(3)])),
            ("s_lshr_b32", sop(s(r(7, 3, 3)), &[s(r(5, 1, 1)), k(7)])),
            ("s_mov_b32", sop(s(r(5, 1, 1)), &[lit(0x1fffffc)])),
            ("s_and_b32", sop(s(r(6, 2, 2)), &[s(r(6, 2, 2)), k(60)])),
            (
                "s_and_b32",
                sop(s(r(7, 3, 3)), &[s(r(7, 3, 3)), s(r(5, 1, 1))]),
            ),
            (
                "v_mad_u32_u24",
                valu(
                    v(r(10, 6, 10)),
                    &[s(r(6, 2, 2)), v(r(9, 5, 9)), s(r(7, 3, 3))],
                ),
            ),
            ("s_lshr_b32", sop(s(r(6, 2, 2)), &[s(r(4, 0, 0)), k(3)])),
            ("s_lshr_b32", sop(s(r(7, 3, 3)), &[s(r(4, 0, 0)), k(7)])),
            ("s_and_b32", sop(s(r(6, 2, 2)), &[s(r(6, 2, 2)), k(60)])),
            (
                "s_and_b32",
                sop(s(r(5, 1, 1)), &[s(r(7, 3, 3)), s(r(5, 1, 1))]),
            ),
            (
                "tbuffer_load_format_xyzw",
                formatted(
                    buffer(r(21, 24, 15), 4, r(10, 6, 10), r(0, 8, 8), false),
                    56,
                ),
            ),
            (
                "v_mad_u32_u24",
                valu(
                    v(r(9, 6, 10)),
                    &[s(r(6, 2, 2)), v(r(9, 5, 9)), s(r(5, 1, 1))],
                ),
            ),
            ("s_and_b32", sop(s(r(4, 0, 0)), &[s(r(4, 0, 0)), k(15)])),
            ("s_cmp_lg_u32", cmp(s(r(4, 0, 0)), k(5))),
            ("s_cbranch_scc1", control(3)),
        ],
    )?;
    block(
        indices + 1,
        &[
            (
                "tbuffer_load_format_xyzw",
                formatted(buffer(r(31, 30, 32), 4, r(9, 6, 10), r(0, 8, 8), false), 60),
            ),
            ("s_branch", control(if variant.has_uv() { 3 } else { 2 })),
        ],
    )?;
    block(
        indices + 2,
        &[(
            "buffer_load_dwordx4",
            buffer(r(31, 30, 32), 4, r(9, 6, 10), r(0, 8, 8), false),
        )],
    )?;
    if variant.has_uv() {
        let uv = if cascade { 11 } else { 14 };
        block(
            uv,
            &[
                ("s_buffer_load_dword", load(s(0), scalar(8, 4), 12)),
                ("s_lshr_b32", sop(s(1), &[s(0), k(3)])),
                ("s_lshr_b32", sop(s(2), &[s(0), k(7)])),
                ("s_and_b32", sop(s(1), &[s(1), k(60)])),
                ("s_and_b32", sop(s(2), &[s(2), lit(0x1fffffc)])),
                ("s_and_b32", sop(s(0), &[s(0), k(15)])),
                (
                    "v_mad_u32_u24",
                    valu(v(r(5, 5, 1)), &[s(1), v(r(5, 5, 9)), s(2)]),
                ),
                ("s_cmp_lg_u32", cmp(s(0), k(2))),
                ("s_cbranch_scc1", control(3)),
            ],
        )?;
        block(
            uv + 1,
            &[
                (
                    "buffer_load_dwordx2",
                    buffer(r(5, 5, 1), 2, r(5, 5, 1), 8, false),
                ),
                ("s_branch", control(6)),
            ],
        )?;
        block(
            uv + 2,
            &[
                (
                    "tbuffer_load_format_xy",
                    formatted(buffer(r(5, 5, 1), 2, r(5, 5, 1), 8, false), 24),
                ),
                (
                    "v_mul_legacy_f32",
                    valu(v(r(5, 5, 1)), &[s(7), v(r(5, 5, 1))]),
                ),
                (
                    "v_mul_legacy_f32",
                    valu(v(r(6, 6, 2)), &[s(7), v(r(6, 6, 2))]),
                ),
            ],
        )?;
    }
    if cascade {
        block(
            17,
            &[
                ("s_lshr_b32", sop(s(0), &[s(13), k(3)])),
                ("s_lshr_b32", sop(s(1), &[s(13), k(7)])),
                ("s_and_b32", sop(s(0), &[s(0), k(60)])),
                ("s_and_b32", sop(s(1), &[s(1), lit(0x1fffffc)])),
                ("v_mad_u32_u24", valu(v(9), &[s(0), v(9), s(1)])),
                ("s_and_b32", sop(s(0), &[s(13), k(15)])),
                ("s_cmp_lg_u32", cmp(s(0), k(6))),
                ("s_cbranch_scc1", control(3)),
            ],
        )?;
        block(
            18,
            &[
                (
                    "tbuffer_load_format_xyzw",
                    formatted(buffer(9, 4, 9, 8, false), 56),
                ),
                ("s_branch", control(3)),
            ],
        )?;
        block(19, &[("buffer_load_dwordx4", buffer(9, 4, 9, 8, false))])?;
    }
    Some(())
}

// Per-object bone base overrides the fallback at +48 unless it is -1.
// Fetch all three object rows, origin and palette even for a masked object.
fn packed_first(
    p: &Program,
    variant: Variant,
    sched: &SkinSchedule,
    [ids, origin, object, overrides, palette, fallback]: [i32; 6],
) -> Option<()> {
    let linear = variant.cell_relative();
    let cascade = variant.cascade();
    let r = |pos, depth, shadow| {
        if linear {
            depth
        } else if cascade {
            shadow
        } else {
            pos
        }
    };
    let mut ops = vec![
        ("s_load_dwordx4", load(scalar(r(4, 0, 4), 4), pair(22), ids)),
        (
            "s_load_dwordx4",
            load(scalar(r(0, 4, 0), 4), pair(22), origin),
        ),
        (
            "v_and_b32",
            valu(v(r(18, 20, 28)), &[lit(0xfff), v(r(31, 30, 32))]),
        ),
        (
            "buffer_load_dword",
            buffer(r(8, 10, 14), 1, r(8, 10, 14), r(4, 0, 4), true),
        ),
        ("s_load_dwordx4", load(scalar(8, 4), pair(22), object)),
        (
            "s_load_dwordx4",
            load(scalar(r(4, 0, 4), 4), pair(22), overrides),
        ),
        (
            "v_and_b32",
            valu(v(r(25, 29, 31)), &[lit(0xffff), v(r(8, 10, 14))]),
        ),
        (
            "buffer_load_dwordx4",
            buffer(r(9, 11, 19), 4, r(25, 29, 31), 8, true),
        ),
        (
            "buffer_load_dword",
            buffer(r(17, 19, 27), 1, r(25, 29, 31), r(4, 0, 4), true),
        ),
        (
            "s_load_dwordx4",
            load(scalar(r(4, 0, 4), 4), pair(16), palette),
        ),
        ("s_load_dwordx4", load(scalar(12, 4), pair(22), fallback)),
        (
            "buffer_load_dwordx4",
            buffer_offset(buffer(r(13, 15, 23), 4, r(25, 29, 31), 8, true), 16),
        ),
        ("s_buffer_load_dword", load(s(12), scalar(12, 4), 48)),
        (
            "s_buffer_load_dwordx4",
            load(scalar(16, 4), scalar(r(0, 4, 0), 4), 208),
        ),
    ];
    if linear {
        ops.extend([
            ("s_bfe_i32", sop(s(4), &[s(19), lit(0x100000)])),
            ("s_bfe_i32", sop(s(5), &[s(19), lit(0x100010)])),
            ("v_cvt_f32_i32", valu(v(28), &[s(4)])),
            ("v_mul_legacy_f32", valu(v(30), &[lit(0x3d000000), v(14)])),
            ("v_cmp_eq_u32", valu(pair(106), &[ALL, v(19)])),
            ("v_mul_legacy_f32", valu(v(34), &[lit(0x3d000000), v(18)])),
            ("v_trunc_f32", valu(v(30), &[v(30)])),
            ("v_cndmask_b32", valu(v(47), &[v(19), s(12), pair(106)])),
            ("v_trunc_f32", valu(v(34), &[v(34)])),
            ("v_sub_f32", valu(v(35), &[v(30), v(28)])),
            ("v_add_nc_u32", valu(v(23), &[v(47), v(20)])),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(19, 4, 29, 8, true), 32),
            ),
            ("v_mul_legacy_f32", valu(v(36), &[lit(0x42000000), v(30)])),
            ("v_mul_legacy_f32", valu(v(35), &[lit(0x42000000), v(35)])),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(43, 4, 23, 0, true), 16),
            ),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(39, 4, 23, 0, true), 32),
            ),
            ("buffer_load_dwordx4", buffer(49, 4, 23, 0, true)),
            ("v_cvt_f32_i32", valu(v(23), &[s(5)])),
            ("s_mov_b64", sop(pair(4), &[pair(126)])),
            ("v_sub_f32", valu(v(37), &[v(34), v(23)])),
            ("v_mul_legacy_f32", valu(v(34), &[lit(0x42000000), v(34)])),
            ("v_mul_legacy_f32", valu(v(30), &[lit(0x42000000), v(37)])),
            ("v_subrev_f32", valu(v(22), &[s(18), v(22)])),
        ]);
    } else {
        ops.extend([
            ("v_cmp_eq_u32", valu(pair(106), &[ALL, v(r(17, 17, 27))])),
            (
                "v_mul_legacy_f32",
                valu(v(r(27, 27, 36)), &[lit(0x3d000000), v(r(16, 16, 26))]),
            ),
            (
                "v_cndmask_b32",
                valu(v(r(43, 43, 49)), &[v(r(17, 17, 27)), s(12), pair(106)]),
            ),
            ("v_trunc_f32", valu(v(r(27, 27, 36)), &[v(r(27, 27, 36))])),
            (
                "v_add_nc_u32",
                valu(v(r(26, 26, 32)), &[v(r(43, 43, 49)), v(r(18, 18, 28))]),
            ),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(r(17, 17, 27), 4, r(25, 25, 31), 8, true), 32),
            ),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(r(39, 39, 45), 4, r(26, 26, 32), 4, true), 16),
            ),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(r(35, 35, 41), 4, r(26, 26, 32), 4, true), 32),
            ),
            (
                "buffer_load_dwordx4",
                buffer(r(45, 45, 51), 4, r(26, 26, 32), 4, true),
            ),
            (
                "v_mul_legacy_f32",
                valu(v(r(26, 26, 32)), &[lit(0x3d000000), v(r(12, 12, 22))]),
            ),
            ("s_bfe_i32", sop(s(8), &[s(19), lit(0x100000)])),
            ("s_bfe_i32", sop(s(9), &[s(19), lit(0x100010)])),
            ("v_cvt_f32_i32", valu(v(r(29, 29, 38)), &[s(8)])),
            ("v_cvt_f32_i32", valu(v(r(28, 28, 37)), &[s(9)])),
            ("v_trunc_f32", valu(v(r(26, 26, 32)), &[v(r(26, 26, 32))])),
            ("s_mov_b64", sop(pair(8), &[pair(126)])),
            (
                "v_sub_f32",
                valu(v(r(28, 28, 37)), &[v(r(27, 27, 36)), v(r(28, 28, 37))]),
            ),
            (
                "v_sub_f32",
                valu(v(r(30, 30, 39)), &[v(r(26, 26, 32)), v(r(29, 29, 38))]),
            ),
            (
                "v_mul_legacy_f32",
                valu(v(r(29, 29, 38)), &[lit(0x42000000), v(r(26, 26, 32))]),
            ),
            (
                "v_mul_legacy_f32",
                valu(v(r(27, 27, 36)), &[lit(0x42000000), v(r(27, 27, 36))]),
            ),
            (
                "v_mul_legacy_f32",
                valu(v(r(26, 26, 32)), &[lit(0x42000000), v(r(28, 28, 37))]),
            ),
            (
                "v_mul_legacy_f32",
                valu(v(r(28, 28, 37)), &[lit(0x42000000), v(r(30, 30, 39))]),
            ),
            (
                "v_subrev_f32",
                valu(v(r(20, 20, 30)), &[s(18), v(r(20, 20, 30))]),
            ),
        ]);
    }
    for c in sched.order {
        let source = sched.rows[0][c / 4] + (c % 4) as u8;
        ops.push((
            "v_mul_legacy_f32",
            valu(v(sched.accum[c]), &[v(source), v(sched.weight)]),
        ));
    }
    ops.push((
        "v_cmpx_lg_f32",
        valu(pair(126), &[k(0), v(sched.weight + 1)]),
    ));
    ops.push(("s_cbranch_execz", control(79)));
    check_block(p, sched.first, &ops)
}

// Position/Cascade apply a cell-relative affine object transform. The
// object-cell products are rounded before subtraction, not fused.
fn packed_transform(p: &Program, variant: Variant, mask: i32, view: Option<i32>) -> Option<()> {
    let t = 6 + variant.extra();
    let cascade = variant.cascade();
    if let Some(view) = view {
        return check_block(
            p,
            t,
            &[
                ("s_mov_b64", sop(pair(126), &[pair(4)])),
                ("s_load_dwordx4", load(scalar(4, 4), pair(22), mask)),
                ("v_lshrrev_b32", valu(v(25), &[k(5), v(29)])),
                ("s_load_dwordx4", load(scalar(0, 4), pair(22), view)),
                ("v_mul_legacy_f32", valu(v(24), &[v(24), v(9)])),
                ("v_mul_legacy_f32", valu(v(26), &[v(46), v(9)])),
                ("v_mul_legacy_f32", valu(v(9), &[v(42), v(9)])),
                ("v_subrev_f32", valu(v(14), &[s(16), v(14)])),
                ("v_subrev_f32", valu(v(18), &[s(17), v(18)])),
                ("v_fmac_f32", valu(v(24), &[v(48), v(8)])),
                ("v_fmac_f32", valu(v(26), &[v(44), v(8)])),
                ("v_fmac_f32", valu(v(9), &[v(40), v(8)])),
                ("v_sub_f32", valu(v(14), &[v(14), v(36)])),
                ("v_lshlrev_b32", valu(v(10), &[v(10), k(1)])),
                ("v_fmac_f32", valu(v(24), &[v(45), v(7)])),
                ("v_fmac_f32", valu(v(26), &[v(41), v(7)])),
                ("v_fmac_f32", valu(v(9), &[v(38), v(7)])),
                ("v_add_f32", valu(v(14), &[v(14), v(35)])),
                ("v_add_f32", valu(v(8), &[v(24), v(43)])),
                ("v_add_f32", valu(v(7), &[v(26), v(39)])),
                ("buffer_load_dword", buffer(25, 1, 25, 4, true)),
                ("v_add_f32", valu(v(9), &[v(9), v(37)])),
                (
                    "s_buffer_load_dwordx4",
                    load(scalar(20, 4), scalar(0, 4), 400),
                ),
                ("v_mul_legacy_f32", valu(v(11), &[v(8), v(11)])),
                ("v_mul_legacy_f32", valu(v(12), &[v(8), v(12)])),
                (
                    "s_buffer_load_dwordx16",
                    load(scalar(0, 16), scalar(0, 4), 464),
                ),
                ("v_mul_legacy_f32", valu(v(8), &[v(8), v(13)])),
                ("v_fmac_f32", valu(v(11), &[v(7), v(15)])),
                ("v_sub_f32", valu(v(15), &[v(18), v(34)])),
                ("v_fmac_f32", valu(v(12), &[v(7), v(16)])),
                ("v_fmac_f32", valu(v(8), &[v(7), v(17)])),
                ("v_fmac_f32", valu(v(11), &[v(9), v(19)])),
                ("v_add_f32", valu(v(15), &[v(15), v(30)])),
                ("v_fmac_f32", valu(v(12), &[v(9), v(20)])),
                ("v_fmac_f32", valu(v(8), &[v(9), v(21)])),
                ("v_add_f32", valu(v(11), &[v(14), v(11)])),
                ("v_add_f32", valu(v(12), &[v(15), v(12)])),
                ("v_add_f32", valu(v(8), &[v(22), v(8)])),
                ("v_mul_legacy_f32", valu(v(14), &[lit(0x3d000000), s(20)])),
                ("v_add_f32", valu(v(11), &[s(16), v(11)])),
                ("v_mul_legacy_f32", valu(v(13), &[lit(0x3d000000), s(21)])),
                ("v_add_f32", valu(v(12), &[s(17), v(12)])),
                ("v_sub_f32", valu(v(9), &[s(22), s(18)])),
                ("v_trunc_f32", valu(v(14), &[v(14)])),
                ("v_subrev_f32", valu(v(11), &[s(20), v(11)])),
                ("v_trunc_f32", valu(v(18), &[v(13)])),
                ("v_subrev_f32", valu(v(12), &[s(21), v(12)])),
                ("v_sub_f32", valu(v(13), &[v(14), v(28)])),
                ("v_fmac_f32", valu(v(11), &[lit(0x42000000), v(14)])),
                ("v_sub_f32", valu(v(7), &[v(18), v(23)])),
                ("v_fmac_f32", valu(v(12), &[lit(0x42000000), v(18)])),
                ("v_fmac_f32", valu(v(11), &[lit(0xc2000000), v(13)])),
                ("v_sub_f32", valu(v(13), &[v(8), v(9)])),
                ("v_fmac_f32", valu(v(12), &[lit(0xc2000000), v(7)])),
                ("v_mul_legacy_f32", valu(v(7), &[s(3), v(11)])),
                ("v_mul_legacy_f32", valu(v(14), &[s(2), v(11)])),
                ("v_mul_legacy_f32", valu(v(15), &[s(1), v(11)])),
                ("v_mul_legacy_f32", valu(v(19), &[s(0), v(11)])),
                ("v_fmac_f32", valu(v(7), &[s(7), v(12)])),
                ("v_fmac_f32", valu(v(14), &[s(6), v(12)])),
                ("v_fmac_f32", valu(v(15), &[s(5), v(12)])),
                ("v_fmac_f32", valu(v(19), &[s(4), v(12)])),
                ("v_fmac_f32", valu(v(7), &[s(11), v(13)])),
                ("v_fmac_f32", valu(v(14), &[s(10), v(13)])),
                ("v_fmac_f32", valu(v(15), &[s(9), v(13)])),
                ("v_fmac_f32", valu(v(19), &[s(8), v(13)])),
                ("v_add_f32", valu(v(7), &[s(15), v(7)])),
                ("v_add_f32", valu(v(14), &[s(14), v(14)])),
                ("v_add_f32", valu(v(9), &[s(12), v(19)])),
                ("v_and_b32", valu(v(8), &[v(25), v(10)])),
                ("v_add_f32", valu(v(10), &[s(13), v(15)])),
                ("v_cmp_ne_u32", valu(pair(106), &[k(0), v(8)])),
                (
                    "v_cndmask_b32",
                    valu(v(18), &[v(7), Operand::Const(242), pair(106)]),
                ),
                ("v_cndmask_b32", valu(v(17), &[v(14), k(0), pair(106)])),
                ("v_cndmask_b32", valu(v(16), &[v(10), k(0), pair(106)])),
                ("v_cndmask_b32", valu(v(15), &[v(9), k(0), pair(106)])),
            ],
        );
    }
    if cascade {
        check_block(
            p,
            t,
            &[
                ("s_mov_b64", sop(pair(126), &[pair(8)])),
                ("s_load_dwordx4", load(scalar(20, 4), pair(22), mask)),
                ("v_lshrrev_b32", valu(v(16), &[k(5), v(31)])),
                ("v_mul_legacy_f32", valu(v(15), &[v(15), v(13)])),
                ("v_mul_legacy_f32", valu(v(17), &[v(48), v(13)])),
                ("v_mul_legacy_f32", valu(v(13), &[v(44), v(13)])),
                (
                    "s_buffer_load_dwordx16",
                    load(scalar(0, 16), scalar(0, 4), 352),
                ),
                ("v_subrev_f32", valu(v(18), &[s(17), v(26)])),
                ("v_fmac_f32", valu(v(15), &[v(50), v(4)])),
                ("v_fmac_f32", valu(v(17), &[v(46), v(4)])),
                ("v_fmac_f32", valu(v(13), &[v(42), v(4)])),
                ("v_lshlrev_b32", valu(v(14), &[v(14), k(1)])),
                ("v_sub_f32", valu(v(18), &[v(18), v(36)])),
                ("v_fmac_f32", valu(v(15), &[v(47), v(3)])),
                ("v_fmac_f32", valu(v(17), &[v(43), v(3)])),
                ("v_fmac_f32", valu(v(13), &[v(40), v(3)])),
                ("v_add_f32", valu(v(18), &[v(18), v(32)])),
                ("v_add_f32", valu(v(4), &[v(15), v(45)])),
                ("v_subrev_f32", valu(v(15), &[s(16), v(22)])),
                ("v_add_f32", valu(v(22), &[v(17), v(41)])),
                ("buffer_load_dword", buffer(16, 1, 16, 20, true)),
                ("v_add_f32", valu(v(13), &[v(13), v(39)])),
                ("v_mul_legacy_f32", valu(v(17), &[v(4), v(19)])),
                ("v_mul_legacy_f32", valu(v(19), &[v(4), v(20)])),
                ("v_sub_f32", valu(v(15), &[v(15), v(38)])),
                ("v_mul_legacy_f32", valu(v(4), &[v(4), v(21)])),
                ("v_fmac_f32", valu(v(17), &[v(22), v(23)])),
                ("v_fmac_f32", valu(v(19), &[v(22), v(24)])),
                ("v_add_f32", valu(v(15), &[v(15), v(37)])),
                ("v_fmac_f32", valu(v(4), &[v(22), v(25)])),
                ("v_fmac_f32", valu(v(17), &[v(13), v(27)])),
                ("v_fmac_f32", valu(v(19), &[v(13), v(28)])),
                ("v_fmac_f32", valu(v(4), &[v(13), v(29)])),
                ("v_add_f32", valu(v(3), &[v(15), v(17)])),
                ("v_add_f32", valu(v(20), &[v(18), v(19)])),
                ("v_add_f32", valu(v(4), &[v(4), v(30)])),
                ("v_mul_legacy_f32", valu(v(15), &[s(3), v(3)])),
                ("v_mul_legacy_f32", valu(v(17), &[s(2), v(3)])),
                ("v_mul_legacy_f32", valu(v(18), &[s(1), v(3)])),
                ("v_mul_legacy_f32", valu(v(3), &[s(0), v(3)])),
                ("v_fmac_f32", valu(v(15), &[s(7), v(20)])),
                ("v_fmac_f32", valu(v(17), &[s(6), v(20)])),
                ("v_fmac_f32", valu(v(18), &[s(5), v(20)])),
                ("v_fmac_f32", valu(v(3), &[s(4), v(20)])),
                ("v_fmac_f32", valu(v(15), &[s(11), v(4)])),
                ("v_fmac_f32", valu(v(17), &[s(10), v(4)])),
                ("v_fmac_f32", valu(v(18), &[s(9), v(4)])),
                ("v_fmac_f32", valu(v(3), &[s(8), v(4)])),
                ("v_add_f32", valu(v(15), &[s(15), v(15)])),
                ("v_add_f32", valu(v(13), &[s(13), v(18)])),
                ("v_add_f32", valu(v(3), &[s(12), v(3)])),
                ("v_and_b32", valu(v(4), &[v(16), v(14)])),
                ("v_add_f32", valu(v(14), &[s(14), v(17)])),
                ("v_cmp_ne_u32", valu(pair(106), &[k(0), v(4)])),
                (
                    "v_cndmask_b32",
                    valu(v(18), &[v(15), Operand::Const(242), pair(106)]),
                ),
                ("v_cndmask_b32", valu(v(17), &[v(14), k(0), pair(106)])),
                ("v_cndmask_b32", valu(v(16), &[v(13), k(0), pair(106)])),
                ("v_cndmask_b32", valu(v(15), &[v(3), k(0), pair(106)])),
            ],
        )
    } else {
        check_block(
            p,
            t,
            &[
                ("s_mov_b64", sop(pair(126), &[pair(8)])),
                ("s_load_dwordx4", load(scalar(20, 4), pair(22), mask)),
                ("v_lshrrev_b32", valu(v(22), &[k(5), v(25)])),
                ("v_mul_legacy_f32", valu(v(21), &[v(21), v(7)])),
                ("v_mul_legacy_f32", valu(v(23), &[v(42), v(7)])),
                ("v_mul_legacy_f32", valu(v(7), &[v(38), v(7)])),
                (
                    "s_buffer_load_dwordx16",
                    load(scalar(0, 16), scalar(0, 4), 352),
                ),
                ("v_subrev_f32", valu(v(12), &[s(16), v(12)])),
                ("v_fmac_f32", valu(v(21), &[v(44), v(6)])),
                ("v_fmac_f32", valu(v(23), &[v(40), v(6)])),
                ("v_fmac_f32", valu(v(7), &[v(36), v(6)])),
                ("v_subrev_f32", valu(v(16), &[s(17), v(16)])),
                ("v_lshlrev_b32", valu(v(8), &[v(8), k(1)])),
                ("v_fmac_f32", valu(v(21), &[v(41), v(5)])),
                ("v_fmac_f32", valu(v(23), &[v(37), v(5)])),
                ("v_fmac_f32", valu(v(7), &[v(31), v(5)])),
                ("v_add_f32", valu(v(6), &[v(21), v(39)])),
                ("v_add_f32", valu(v(5), &[v(23), v(35)])),
                ("v_add_f32", valu(v(7), &[v(7), v(30)])),
                ("buffer_load_dword", buffer(22, 1, 22, 20, true)),
                ("v_mul_legacy_f32", valu(v(23), &[v(6), v(9)])),
                ("v_mul_legacy_f32", valu(v(21), &[v(6), v(10)])),
                ("v_sub_f32", valu(v(9), &[v(12), v(29)])),
                ("v_mul_legacy_f32", valu(v(6), &[v(6), v(11)])),
                ("v_fmac_f32", valu(v(23), &[v(5), v(13)])),
                ("v_fmac_f32", valu(v(21), &[v(5), v(14)])),
                ("v_sub_f32", valu(v(13), &[v(16), v(27)])),
                ("v_add_f32", valu(v(12), &[v(9), v(28)])),
                ("v_fmac_f32", valu(v(6), &[v(5), v(15)])),
                ("v_fmac_f32", valu(v(23), &[v(7), v(17)])),
                ("v_fmac_f32", valu(v(21), &[v(7), v(18)])),
                ("v_add_f32", valu(v(11), &[v(13), v(26)])),
                ("v_fmac_f32", valu(v(6), &[v(7), v(19)])),
                ("v_add_f32", valu(v(5), &[v(12), v(23)])),
                ("v_add_f32", valu(v(12), &[v(11), v(21)])),
                ("v_add_f32", valu(v(16), &[v(6), v(20)])),
                ("v_mul_legacy_f32", valu(v(9), &[s(3), v(5)])),
                ("v_mul_legacy_f32", valu(v(10), &[s(2), v(5)])),
                ("v_mul_legacy_f32", valu(v(11), &[s(1), v(5)])),
                ("v_mul_legacy_f32", valu(v(5), &[s(0), v(5)])),
                ("v_fmac_f32", valu(v(9), &[s(7), v(12)])),
                ("v_fmac_f32", valu(v(10), &[s(6), v(12)])),
                ("v_fmac_f32", valu(v(11), &[s(5), v(12)])),
                ("v_fmac_f32", valu(v(5), &[s(4), v(12)])),
                ("v_fmac_f32", valu(v(9), &[s(11), v(16)])),
                ("v_fmac_f32", valu(v(10), &[s(10), v(16)])),
                ("v_fmac_f32", valu(v(11), &[s(9), v(16)])),
                ("v_fmac_f32", valu(v(5), &[s(8), v(16)])),
                ("v_add_f32", valu(v(9), &[s(15), v(9)])),
                ("v_add_f32", valu(v(7), &[s(13), v(11)])),
                ("v_add_f32", valu(v(5), &[s(12), v(5)])),
                ("v_and_b32", valu(v(6), &[v(22), v(8)])),
                ("v_add_f32", valu(v(8), &[s(14), v(10)])),
                ("v_cmp_ne_u32", valu(pair(106), &[k(0), v(6)])),
                (
                    "v_cndmask_b32",
                    valu(v(12), &[v(9), Operand::Const(242), pair(106)]),
                ),
                ("v_cndmask_b32", valu(v(11), &[v(8), k(0), pair(106)])),
                ("v_cndmask_b32", valu(v(10), &[v(7), k(0), pair(106)])),
                ("v_cndmask_b32", valu(v(9), &[v(5), k(0), pair(106)])),
            ],
        )
    }
}

fn packed_triangles(p: &Program, variant: Variant) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let linear = variant.cell_relative();
    let cascade = variant.cascade();
    let r = |pos, depth, shadow| {
        if linear {
            depth
        } else if cascade {
            shadow
        } else {
            pos
        }
    };
    let t = 6 + variant.extra();
    block(
        t + 1,
        &[
            ("s_mov_b64", sop(pair(126), &[pair(28)])),
            ("s_mov_b64", sop(pair(0), &[pair(126)])),
            ("v_cmpx_lt_u32", valu(pair(126), &[v(0), v(r(3, 3, 7))])),
            ("s_cbranch_execz", control(20)),
        ],
    )?;
    block(
        t + 2,
        &[
            (
                "v_add_nc_u32",
                valu(v(r(2, 2, 3)), &[v(r(4, 4, 8)), v(r(2, 2, 6))]),
            ),
            (
                "v_lshl_add_u32",
                valu(v(r(2, 2, 3)), &[v(r(2, 2, 3)), k(2), s(r(32, 46, 46))]),
            ),
            (
                "buffer_load_dword",
                buffer(r(2, 2, 3), 1, r(2, 2, 3), 24, false),
            ),
            (
                "v_and_b32",
                valu(v(r(3, 3, 4)), &[lit(0x7f), v(r(2, 2, 3))]),
            ),
            (
                "v_bfe_u32",
                valu(v(r(4, 4, 6)), &[v(r(2, 2, 3)), k(7), k(7)]),
            ),
            (
                "v_bfe_u32",
                valu(v(r(2, 2, 3)), &[v(r(2, 2, 3)), k(14), k(7)]),
            ),
            (
                "v_add_nc_u32",
                valu(v(r(3, 3, 4)), &[v(r(3, 3, 4)), v(r(1, 1, 5))]),
            ),
            (
                "v_add_lshl_u32",
                valu(v(r(4, 4, 6)), &[v(r(4, 4, 6)), v(r(1, 1, 5)), k(10)]),
            ),
            (
                "v_add_lshl_u32",
                valu(v(r(1, 1, 3)), &[v(r(2, 2, 3)), v(r(1, 1, 5)), k(20)]),
            ),
            (
                "v_or3_b32",
                valu(
                    v(r(5, 7, 3)),
                    &[v(r(3, 3, 4)), v(r(4, 4, 6)), v(r(1, 1, 3))],
                ),
            ),
        ],
    )?;
    count_exports(p, variant)
}

// Selected meshlets have two optional indirections and an object map.
// Match even paths excluded by the direct-draw contract. The two heap
// loads are dynamic and must never be reported as static bindings.
fn selected_index(p: &Program, geometry: i32, lookup: i32, metadata: i32) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    // Group = v5 >> 7. The top three flag bits choose the packing exponent.
    block(
        0,
        &[
            ("s_mov_b32", sop(s(12), &[s(23)])),
            ("s_mov_b32", sop(s(1), &[s(20)])),
            ("s_mov_b32", sop(s(0), &[s(19)])),
            ("s_mov_b32", sop(s(10), &[s(17)])),
            ("s_mov_b64", sop(pair(126), &[ALL])),
            ("s_mov_b32", sop(s(11), &[k(0)])),
            ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
            ("s_load_dwordx4", load(scalar(24, 4), pair(10), geometry)),
            ("v_readfirstlane_b32", valu(s(2), &[v(5)])),
            ("s_bfe_u32", sop(s(3), &[s(3), lit(0x40018)])),
            ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
            ("s_lshr_b32", sop(s(14), &[s(2), k(7)])),
            ("s_or_b32", sop(s(1), &[s(20), lit(1 << 16)])),
            ("s_lshr_b32", sop(s(15), &[s(21), k(29)])),
            ("v_lshl_add_u32", valu(v(0), &[s(3), k(6), v(0)])),
            ("s_cmp_eq_u32", cmp(s(15), k(0))),
            ("s_mov_b32", sop(s(2), &[ALL])),
            ("s_cselect_b64", sop(pair(8), &[pair(126), k(0)])),
            ("s_mov_b32", sop(s(3), &[lit(285298604)])),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(8)])),
            ("s_buffer_load_dword", load(s(4), scalar(24, 4), 0)),
            ("s_cbranch_vccnz", control(58)),
        ],
    )?;
    // Packed groups compute independent vertex and triangle quotients.
    block(
        1,
        &[
            ("s_buffer_load_dword", load(s(5), scalar(24, 4), 12)),
            ("s_lshl_b32", sop(s(14), &[s(14), s(15)])),
            ("s_and_b32", sop(s(13), &[s(5), lit(127)])),
            ("s_bfe_u32", sop(s(6), &[s(5), lit(0x70007)])),
            ("s_add_i32", sop(s(7), &[s(13), k(1)])),
            ("s_not_b32", sop(s(13), &[s(13)])),
            ("v_cvt_f32_ubyte0", valu(v(1), &[s(7)])),
            ("s_add_i32", sop(s(5), &[s(6), k(1)])),
            ("s_not_b32", sop(s(6), &[s(6)])),
            ("v_rcp_iflag_f32", valu(v(1), &[v(1)])),
            ("v_mul_legacy_f32", valu(v(1), &[lit(0x4f7f_fffe), v(1)])),
            ("v_cvt_u32_f32", valu(v(1), &[v(1)])),
            ("v_readfirstlane_b32", valu(s(17), &[v(1)])),
            ("s_mul_i32", sop(s(13), &[s(13), s(17)])),
            ("s_mul_hi_u32", sop(s(13), &[s(17), s(13)])),
            ("s_add_i32", sop(s(17), &[s(17), s(13)])),
            ("v_mul_hi_u32", valu(v(1), &[v(0), s(17)])),
            ("v_mul_lo_u32", valu(v(2), &[v(1), s(7)])),
            ("v_add_nc_u32", valu(v(3), &[k(1), v(1)])),
            ("v_sub_nc_u32", valu(v(2), &[v(0), v(2)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(7), v(2)])),
            ("v_cndmask_b32", valu(v(1), &[v(1), v(3), pair(106)])),
            ("v_subrev_nc_u32", valu(v(3), &[s(7), v(2)])),
            ("v_cndmask_b32", valu(v(2), &[v(2), v(3), pair(106)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(7), v(2)])),
            ("v_add_nc_u32", valu(v(2), &[k(1), v(1)])),
            ("v_cndmask_b32", valu(v(1), &[v(1), v(2), pair(106)])),
            ("v_cvt_f32_ubyte0", valu(v(2), &[s(5)])),
            ("v_rcp_iflag_f32", valu(v(2), &[v(2)])),
            ("v_mul_legacy_f32", valu(v(2), &[lit(0x4f7f_fffe), v(2)])),
            ("v_cvt_u32_f32", valu(v(2), &[v(2)])),
            ("v_readfirstlane_b32", valu(s(7), &[v(2)])),
            ("s_mul_i32", sop(s(6), &[s(6), s(7)])),
            ("s_mul_hi_u32", sop(s(6), &[s(7), s(6)])),
            ("s_add_i32", sop(s(7), &[s(7), s(6)])),
            ("v_mul_hi_u32", valu(v(2), &[v(0), s(7)])),
            ("v_mul_lo_u32", valu(v(3), &[v(2), s(5)])),
            ("v_add_nc_u32", valu(v(4), &[k(1), v(2)])),
            ("v_sub_nc_u32", valu(v(3), &[v(0), v(3)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(5), v(3)])),
            ("v_cndmask_b32", valu(v(2), &[v(2), v(4), pair(106)])),
            ("v_subrev_nc_u32", valu(v(4), &[s(5), v(3)])),
            ("v_cndmask_b32", valu(v(3), &[v(3), v(4), pair(106)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(5), v(3)])),
            ("v_add_nc_u32", valu(v(3), &[k(1), v(2)])),
            ("v_cndmask_b32", valu(v(5), &[v(2), v(3), pair(106)])),
            ("v_add_nc_u32", valu(v(2), &[s(14), v(1)])),
            ("s_branch", control(4)),
        ],
    )?;
    // Unpacked: one group index, no per-lane instance offset.
    block(
        2,
        &[
            ("v_mov_b32", valu(v(5), &[k(0)])),
            ("v_mov_b32", valu(v(2), &[s(14)])),
            ("v_mov_b32", valu(v(1), &[v(5)])),
        ],
    )?;
    // Bit 28 clear keeps the -1 sentinel and skips both heap arms.
    block(
        3,
        &[
            ("v_mov_b32", valu(v(3), &[ALL])),
            ("s_and_b32", sop(s(5), &[s(21), lit(1 << 28)])),
            ("s_and_b32", sop(s(19), &[s(4), lit(0x1ffff)])),
            ("s_cmp_eq_u32", cmp(s(5), k(0))),
            ("s_mov_b32", sop(s(18), &[k(0)])),
            ("s_mov_b32", sop(s(13), &[k(0)])),
            ("s_mov_b32", sop(s(17), &[k(0)])),
            ("s_cbranch_scc1", control(50)),
        ],
    )?;
    // Bit 27 selects metadata indirection instead of the direct heap index.
    block(
        4,
        &[
            ("s_and_b32", sop(s(4), &[s(21), lit(1 << 27)])),
            ("s_cmp_eq_u32", cmp(s(4), k(0))),
            ("s_cbranch_scc0", control(10)),
        ],
    )?;
    block(
        5,
        &[
            ("s_and_b32", sop(s(4), &[s(21), lit(1023)])),
            ("s_lshl_b32", sop(s(4), &[s(4), k(5)])),
            ("s_load_dwordx4", indirect(scalar(4, 4), pair(12), 4)),
            ("s_lshr_b32", sop(s(12), &[s(21), k(6)])),
            ("s_and_b32", sop(s(12), &[s(12), lit(0x1ffff0)])),
            ("v_add_nc_u32", valu(v(3), &[s(12), v(2)])),
            ("s_branch", control(33)),
        ],
    )?;
    block(
        6,
        &[
            ("s_load_dwordx4", load(scalar(4, 4), pair(16), lookup)),
            ("s_lshl_b32", sop(s(18), &[s(21), k(2)])),
            ("v_mov_b32", valu(v(4), &[v(2)])),
            ("s_and_b32", sop(s(18), &[s(18), lit(0x1fff_fffc)])),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(8)])),
            ("s_buffer_load_dword", indirect(s(4), scalar(4, 4), 18)),
            ("s_mov_b32", sop(s(18), &[k(0)])),
            ("s_cbranch_vccnz", control(4)),
        ],
    )?;
    block(
        7,
        &[
            ("s_lshr_b32", sop(s(18), &[s(4), k(15)])),
            ("s_add_i32", sop(s(5), &[s(18), ALL])),
            ("v_min_u32", valu(v(4), &[s(5), v(2)])),
        ],
    )?;
    // 0x7fff also produces the sentinel. Other keys index 16-entry lists.
    block(
        8,
        &[
            (
                "s_movk_i32",
                Fields::Sop {
                    dst: Some(s(5)),
                    src: vec![],
                    imm: Some(32767),
                },
            ),
            ("v_mov_b32", valu(v(3), &[ALL])),
            ("s_and_b32", sop(s(30), &[s(4), s(5)])),
            ("s_cmp_eq_u32", cmp(s(30), s(5))),
            ("s_cbranch_scc1", control(14)),
        ],
    )?;
    block(
        9,
        &[
            ("s_load_dwordx4", load(scalar(4, 4), pair(16), metadata)),
            ("v_lshl_add_u32", valu(v(3), &[s(30), k(4), v(4)])),
            ("s_buffer_load_dword", load(s(4), scalar(4, 4), 2040)),
            ("s_lshl_b32", sop(s(4), &[s(4), k(5)])),
            ("s_load_dwordx4", indirect(scalar(4, 4), pair(12), 4)),
        ],
    )?;
    block(10, &[("buffer_load_format_x", buffer(3, 1, 3, 4, true))])?;
    // Nonnegative packed keys supply the object and record directly. Only
    // the complementary lanes execute the corrected division below.
    block(
        11,
        &[
            ("s_mov_b64", sop(pair(4), &[pair(126)])),
            ("v_cmpx_lt_i32", valu(pair(126), &[ALL, v(3)])),
            ("v_lshrrev_b32", valu(v(9), &[k(16), v(3)])),
            ("v_and_b32", valu(v(2), &[lit(65535), v(3)])),
            ("s_andn2_b64", sop(pair(126), &[pair(4), pair(126)])),
            ("s_cbranch_execz", control(25)),
        ],
    )?;
    // Unsigned quotient -> v9 (object map); remainder -> v2 (meshlet).
    block(
        12,
        &[
            ("v_cvt_f32_u32", valu(v(3), &[s(19)])),
            ("s_sub_i32", sop(s(7), &[k(0), s(19)])),
            ("v_rcp_iflag_f32", valu(v(3), &[v(3)])),
            ("v_mul_legacy_f32", valu(v(3), &[lit(0x4f7f_fffe), v(3)])),
            ("v_cvt_u32_f32", valu(v(3), &[v(3)])),
            ("v_readfirstlane_b32", valu(s(6), &[v(3)])),
            ("s_mul_i32", sop(s(7), &[s(7), s(6)])),
            ("s_mul_hi_u32", sop(s(7), &[s(6), s(7)])),
            ("s_add_i32", sop(s(6), &[s(6), s(7)])),
            ("v_mul_hi_u32", valu(v(3), &[v(2), s(6)])),
            ("v_mul_lo_u32", valu(v(4), &[v(3), s(19)])),
            ("v_add_nc_u32", valu(v(6), &[k(1), v(3)])),
            ("v_sub_nc_u32", valu(v(2), &[v(2), v(4)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(19), v(2)])),
            ("v_subrev_nc_u32", valu(v(4), &[s(19), v(2)])),
            ("v_cndmask_b32", valu(v(3), &[v(3), v(6), pair(106)])),
            ("v_cndmask_b32", valu(v(7), &[v(2), v(4), pair(106)])),
            ("v_add_nc_u32", valu(v(4), &[k(1), v(3)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(19), v(7)])),
            ("v_subrev_nc_u32", valu(v(6), &[s(19), v(7)])),
            ("v_cndmask_b32", valu(v(9), &[v(3), v(4), pair(106)])),
            ("v_cndmask_b32", valu(v(2), &[v(7), v(6), pair(106)])),
        ],
    )?;
    Some(())
}

fn selected_geometry(p: &Program, object: i32, ids: i32, mask: i32, view: i32) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    // Header at 12 + 16 * record. Keep the two high stream-offset bits.
    block(
        13,
        &[
            ("s_mov_b64", sop(pair(126), &[pair(4)])),
            ("v_lshlrev_b32", valu(v(2), &[k(4), v(2)])),
            ("s_buffer_load_dwordx2", load(pair(4), scalar(24, 4), 0)),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(8)])),
            (
                "buffer_load_dwordx2",
                buffer_offset(buffer(2, 2, 2, 24, false), 12),
            ),
            ("s_lshl_b32", sop(s(4), &[s(4), k(4)])),
            ("s_and_b32", sop(s(6), &[s(4), lit(0x1ffff0)])),
            ("s_lshl_b32", sop(s(4), &[s(5), k(2)])),
            ("s_or_b32", sop(s(28), &[s(6), k(12)])),
            ("s_add_i32", sop(s(4), &[s(28), s(4)])),
            ("v_and_b32", valu(v(4), &[lit(65535), v(3)])),
            ("v_lshlrev_b32", valu(v(6), &[k(2), v(2)])),
            ("v_and_b32", valu(v(7), &[lit(127), v(2)])),
            ("v_bfe_u32", valu(v(8), &[v(2), k(7), k(7)])),
            ("v_lshrrev_b32", valu(v(3), &[k(16), v(3)])),
            ("v_lshlrev_b32", valu(v(2), &[k(1), v(2)])),
            ("v_and_or_b32", valu(v(6), &[v(6), lit(1 << 16), v(4)])),
            ("v_add_nc_u32", valu(v(11), &[k(1), v(7)])),
            ("v_add_nc_u32", valu(v(4), &[k(1), v(8)])),
            ("v_and_or_b32", valu(v(3), &[v(2), lit(1 << 16), v(3)])),
            ("v_lshl_add_u32", valu(v(10), &[v(6), k(1), s(4)])),
            ("v_mov_b32", valu(v(2), &[k(0)])),
            ("s_cbranch_vccnz", control(17)),
        ],
    )?;
    block(
        14,
        &[
            ("v_mul_lo_u32", valu(v(1), &[v(11), v(1)])),
            ("s_lshl_b32", sop(s(4), &[k(1), s(15)])),
            ("v_mul_lo_u32", valu(v(2), &[v(11), v(5)])),
            ("s_add_i32", sop(s(4), &[s(14), s(4)])),
            ("s_min_u32", sop(s(4), &[s(4), s(18)])),
            ("s_sub_i32", sop(s(4), &[s(4), s(14)])),
            ("v_sub_nc_u32", valu(v(12), &[v(0), v(1)])),
            ("v_mul_lo_u32", valu(v(1), &[v(4), v(5)])),
            ("v_mul_lo_u32", valu(v(11), &[s(4), v(11)])),
            ("v_mul_lo_u32", valu(v(4), &[s(4), v(4)])),
            ("v_sub_nc_u32", valu(v(1), &[v(0), v(1)])),
            ("s_branch", control(2)),
        ],
    )?;
    block(
        15,
        &[
            ("v_mov_b32", valu(v(1), &[v(0)])),
            ("v_mov_b32", valu(v(12), &[v(0)])),
        ],
    )?;
    // Unpacked counts are uniform across both Wave64 waves.
    block(
        16,
        &[
            ("v_readfirstlane_b32", valu(s(22), &[v(11)])),
            ("v_readfirstlane_b32", valu(s(23), &[v(4)])),
            ("s_mov_b64", sop(pair(20), &[pair(126)])),
            ("v_cmpx_lt_u32", valu(pair(126), &[v(0), v(11)])),
            ("s_cbranch_execz", control(161)),
        ],
    )?;
    // 16-bit remap, packed XYZ and the exact three-way permutation.
    block(
        17,
        &[
            ("v_lshl_add_u32", valu(v(5), &[v(12), k(1), v(10)])),
            ("s_buffer_load_dword", load(s(8), scalar(0, 4), 0)),
            (
                "s_buffer_load_dwordx4",
                load(scalar(4, 4), scalar(0, 4), 96),
            ),
            ("v_and_b32", valu(v(6), &[lit(0x7ffffffc), v(5)])),
            ("v_lshrrev_b32", valu(v(5), &[k(1), v(5)])),
            ("buffer_load_dword", buffer(6, 1, 6, 24, false)),
            ("v_and_b32", valu(v(5), &[k(1), v(5)])),
            ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(5)])),
            ("s_lshr_b32", sop(s(9), &[s(8), k(7)])),
            ("s_lshr_b32", sop(s(8), &[s(8), k(3)])),
            ("s_and_b32", sop(s(9), &[s(9), lit(0x1fffffc)])),
            ("s_and_b32", sop(s(8), &[s(8), k(60)])),
            ("s_cmp_eq_u32", cmp(s(7), k(0))),
            ("v_and_b32", valu(v(7), &[lit(65535), v(6)])),
            ("v_lshrrev_b32", valu(v(6), &[k(16), v(6)])),
            ("v_cndmask_b32", valu(v(5), &[v(7), v(6), pair(106)])),
            ("v_mad_u32_u24", valu(v(5), &[s(8), v(5), s(9)])),
            ("buffer_load_dwordx2", buffer(5, 2, 5, 0, false)),
            (
                "s_buffer_load_dwordx4",
                load(scalar(0, 4), scalar(0, 4), 112),
            ),
            ("v_lshlrev_b32", valu(v(7), &[k(8), v(6)])),
            (
                "v_cvt_f32_u32",
                Fields::Valu(Valu {
                    dst: Some(v(6)),
                    src: vec![v(6)],
                    sdwa: Some(Sdwa {
                        dst_sel: 6,
                        dst_unused: 0,
                        src_sel: [5, 0],
                        sext: 0,
                    }),
                    ..Valu::default()
                }),
            ),
            ("v_perm_b32", valu(v(7), &[v(7), v(5), lit(201721088)])),
            ("v_lshrrev_b32", valu(v(5), &[k(8), v(5)])),
            ("v_cvt_f32_u32", valu(v(8), &[v(7)])),
            ("v_cvt_f32_u32", valu(v(5), &[v(5)])),
            ("v_fma_f32", valu(v(7), &[v(6), s(2), s(6)])),
            ("v_fma_f32", valu(v(6), &[v(8), s(1), s(5)])),
            ("v_fma_f32", valu(v(5), &[v(5), s(0), s(4)])),
            ("s_cbranch_scc1", control(9)),
        ],
    )?;
    block(
        18,
        &[
            ("s_cmp_eq_u32", cmp(s(7), k(1))),
            ("s_cselect_b64", sop(pair(0), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(v(8), &[v(5), v(6), pair(0)])),
            ("v_cndmask_b32", valu(v(6), &[v(6), v(7), pair(0)])),
            ("v_cndmask_b32", valu(v(5), &[v(7), v(5), pair(0)])),
            ("v_mov_b32", valu(v(7), &[v(8)])),
        ],
    )?;
    // Object map low 16 bits select three float4 rows and a visibility bit.
    // Preserve cell translation rounding: t=trunc(row.w/32), then
    // fma(32,t-cell,fma(-32,t,row.w-origin)). Z uses row.w-origin.
    block(
        19,
        &[
            ("s_load_dwordx4", load(scalar(0, 4), pair(10), object)),
            ("s_load_dwordx4", load(scalar(4, 4), pair(10), ids)),
            ("buffer_load_dword", buffer(20, 1, 9, 4, true)),
            ("s_load_dwordx4", load(scalar(4, 4), pair(10), mask)),
            ("v_and_b32", valu(v(16), &[lit(65535), v(20)])),
            ("v_bfe_u32", valu(v(21), &[v(20), k(5), k(11)])),
            ("buffer_load_dwordx4", buffer(8, 4, 16, 0, true)),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(12, 4, 16, 0, true), 16),
            ),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(16, 4, 16, 0, true), 32),
            ),
            ("buffer_load_dword", buffer(21, 1, 21, 4, true)),
            ("s_load_dwordx4", load(scalar(0, 4), pair(10), view)),
            (
                "s_buffer_load_dwordx4",
                load(scalar(16, 4), scalar(0, 4), 208),
            ),
            (
                "s_buffer_load_dwordx16",
                load(scalar(0, 16), scalar(0, 4), 352),
            ),
            ("s_bfe_i32", sop(s(29), &[s(19), lit(0x100000)])),
            ("v_cvt_f32_i32", valu(v(23), &[s(29)])),
            ("v_mul_legacy_f32", valu(v(22), &[lit(0x3d00_0000), v(11)])),
            ("v_mul_legacy_f32", valu(v(8), &[v(8), v(7)])),
            ("v_subrev_f32", valu(v(11), &[s(16), v(11)])),
            ("v_mul_legacy_f32", valu(v(24), &[lit(0x3d00_0000), v(15)])),
            ("s_bfe_i32", sop(s(16), &[s(19), lit(0x100010)])),
            ("v_trunc_f32", valu(v(22), &[v(22)])),
            ("v_fmac_f32", valu(v(8), &[v(6), v(12)])),
            ("v_mul_legacy_f32", valu(v(9), &[v(9), v(7)])),
            ("v_subrev_f32", valu(v(12), &[s(17), v(15)])),
            ("v_cvt_f32_i32", valu(v(25), &[s(16)])),
            ("v_fmac_f32", valu(v(11), &[lit(0xc200_0000), v(22)])),
            ("v_sub_f32", valu(v(15), &[v(22), v(23)])),
            ("v_trunc_f32", valu(v(22), &[v(24)])),
            ("v_mul_legacy_f32", valu(v(7), &[v(10), v(7)])),
            ("v_fmac_f32", valu(v(9), &[v(6), v(13)])),
            ("v_fmac_f32", valu(v(8), &[v(5), v(16)])),
            ("v_fmac_f32", valu(v(11), &[lit(0x4200_0000), v(15)])),
            ("v_fmac_f32", valu(v(12), &[lit(0xc200_0000), v(22)])),
            ("v_sub_f32", valu(v(10), &[v(22), v(25)])),
            ("v_fmac_f32", valu(v(7), &[v(6), v(14)])),
            ("v_fmac_f32", valu(v(9), &[v(5), v(17)])),
            ("v_add_f32", valu(v(6), &[v(11), v(8)])),
            ("v_subrev_f32", valu(v(8), &[s(18), v(19)])),
            ("v_fmac_f32", valu(v(12), &[lit(0x4200_0000), v(10)])),
            ("v_fmac_f32", valu(v(7), &[v(5), v(18)])),
            ("v_mul_legacy_f32", valu(v(10), &[s(2), v(6)])),
            ("v_mul_legacy_f32", valu(v(11), &[s(1), v(6)])),
            ("v_add_f32", valu(v(16), &[v(12), v(9)])),
            ("v_mul_legacy_f32", valu(v(9), &[s(3), v(6)])),
            ("v_mul_legacy_f32", valu(v(6), &[s(0), v(6)])),
            // The shift is masked to five bits. A set bit selects (0,0,0,1).
            ("v_lshlrev_b32", valu(v(12), &[v(20), k(1)])),
            ("v_add_f32", valu(v(8), &[v(7), v(8)])),
            ("v_fmac_f32", valu(v(11), &[s(5), v(16)])),
            ("v_fmac_f32", valu(v(10), &[s(6), v(16)])),
            ("v_fmac_f32", valu(v(6), &[s(4), v(16)])),
            ("v_fmac_f32", valu(v(9), &[s(7), v(16)])),
            ("v_and_b32", valu(v(5), &[v(21), v(12)])),
            ("v_fmac_f32", valu(v(11), &[s(9), v(8)])),
            ("v_fmac_f32", valu(v(10), &[s(10), v(8)])),
            ("v_fmac_f32", valu(v(6), &[s(8), v(8)])),
            ("v_fmac_f32", valu(v(9), &[s(11), v(8)])),
            ("v_cmp_ne_u32", valu(pair(106), &[k(0), v(5)])),
            ("v_add_f32", valu(v(7), &[s(14), v(10)])),
            ("v_add_f32", valu(v(5), &[s(12), v(6)])),
            ("v_add_f32", valu(v(6), &[s(13), v(11)])),
            ("v_add_f32", valu(v(8), &[s(15), v(9)])),
            ("v_cndmask_b32", valu(v(7), &[v(7), k(0), pair(106)])),
            ("v_cndmask_b32", valu(v(5), &[v(5), k(0), pair(106)])),
            ("v_cndmask_b32", valu(v(6), &[v(6), k(0), pair(106)])),
            (
                "v_cndmask_b32",
                valu(v(8), &[v(8), Operand::Const(242), pair(106)]),
            ),
        ],
    )?;
    // The triangle mask is independent of the vertex mask.
    block(
        20,
        &[
            ("s_mov_b64", sop(pair(126), &[pair(20)])),
            ("s_mov_b64", sop(pair(0), &[pair(126)])),
            ("v_cmpx_lt_u32", valu(pair(126), &[v(0), v(4)])),
            ("s_cbranch_execz", control(20)),
        ],
    )?;
    block(
        21,
        &[
            ("v_add_nc_u32", valu(v(1), &[v(1), v(3)])),
            ("v_lshl_add_u32", valu(v(1), &[v(1), k(2), s(28)])),
            ("buffer_load_dword", buffer(1, 1, 1, 24, false)),
            ("v_and_b32", valu(v(3), &[lit(127), v(1)])),
            ("v_bfe_u32", valu(v(4), &[v(1), k(7), k(7)])),
            ("v_bfe_u32", valu(v(1), &[v(1), k(14), k(7)])),
            ("v_add_nc_u32", valu(v(3), &[v(3), v(2)])),
            ("v_add_lshl_u32", valu(v(4), &[v(4), v(2), k(10)])),
            ("v_add_lshl_u32", valu(v(1), &[v(1), v(2), k(20)])),
            ("v_or3_b32", valu(v(9), &[v(3), v(4), v(1)])),
        ],
    )?;
    count_exports(p, Variant::Selected)
}

// UV-bearing selectors share the same packed key and division chain, but
// the compact root keeps s22 alive for the heap instead of copying it.
fn selected_attribute_index(
    p: &Program,
    variant: Variant,
    geometry: i32,
    lookup: i32,
    metadata: i32,
) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let cascade = variant.cascade();
    let (group, exponent, flags, heap, stream, triangle) = if cascade {
        (s(6), s(7), s(20), pair(22), s(28), v(12))
    } else {
        (s(12), s(13), s(21), pair(6), s(44), v(8))
    };
    if cascade {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(12), &[s(17)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_readfirstlane_b32", valu(s(0), &[v(5)])),
                ("s_mov_b32", sop(s(13), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(1), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(8), &[s(18)])),
                ("s_lshr_b32", sop(s(6), &[s(0), k(7)])),
                ("s_load_dwordx4", load(scalar(24, 4), pair(12), geometry)),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_or_b32", sop(s(9), &[s(19), lit(1 << 16)])),
                ("s_lshr_b32", sop(s(7), &[s(20), k(29)])),
                ("s_mov_b32", sop(s(10), &[ALL])),
                ("s_cmp_eq_u32", cmp(s(7), k(0))),
                ("v_lshl_add_u32", valu(v(0), &[s(1), k(6), v(0)])),
                ("s_cselect_b64", sop(pair(4), &[pair(126), k(0)])),
                ("s_mov_b32", sop(s(11), &[lit(285298604)])),
                ("s_and_b64", sop(pair(106), &[pair(126), pair(4)])),
                ("s_buffer_load_dword", load(s(0), scalar(24, 4), 0)),
                ("s_cbranch_vccnz", control(58)),
            ],
        )?;
    } else {
        block(
            0,
            &[
                setreg(63508, 0),
                setreg(63509, 1024),
                ("s_mov_b32", sop(s(6), &[s(23)])),
                ("s_mov_b32", sop(s(36), &[s(17)])),
                ("s_mov_b32", sop(s(1), &[s(20)])),
                ("s_mov_b32", sop(s(0), &[s(19)])),
                ("s_mov_b64", sop(pair(126), &[ALL])),
                ("v_readfirstlane_b32", valu(s(2), &[v(5)])),
                ("s_mov_b32", sop(s(37), &[k(0)])),
                ("v_mbcnt_lo_u32_b32", valu(v(0), &[ALL, k(0)])),
                ("s_bfe_u32", sop(s(3), &[s(3), lit(0x40018)])),
                ("s_mov_b32", sop(s(8), &[s(19)])),
                ("s_lshr_b32", sop(s(12), &[s(2), k(7)])),
                ("s_load_dwordx4", load(scalar(24, 4), pair(36), geometry)),
                ("v_mbcnt_hi_u32_b32", valu(v(0), &[ALL, v(0)])),
                ("s_or_b32", sop(s(9), &[s(20), lit(1 << 16)])),
                ("s_lshr_b32", sop(s(13), &[s(21), k(29)])),
                ("s_mov_b32", sop(s(10), &[ALL])),
                ("s_cmp_eq_u32", cmp(s(13), k(0))),
                ("v_lshl_add_u32", valu(v(0), &[s(3), k(6), v(0)])),
                ("s_cselect_b64", sop(pair(4), &[pair(126), k(0)])),
                ("s_mov_b32", sop(s(11), &[lit(285298604)])),
                ("s_and_b64", sop(pair(106), &[pair(126), pair(4)])),
                ("s_buffer_load_dword", load(s(2), scalar(24, 4), 0)),
                ("s_cbranch_vccnz", control(58)),
            ],
        )?;
    }
    packed_lane_division(p, variant, group, exponent)?;
    let test = if cascade { s(1) } else { s(0) };
    block(
        3,
        &[
            ("v_mov_b32", valu(v(4), &[ALL])),
            ("s_and_b32", sop(test, &[flags, lit(1 << 28)])),
            (
                "s_and_b32",
                sop(s(15), &[if cascade { s(0) } else { s(2) }, lit(0x1ffff)]),
            ),
            ("s_cmp_eq_u32", cmp(test, k(0))),
            ("s_mov_b32", sop(s(14), &[k(0)])),
            (
                "s_mov_b32",
                sop(if cascade { s(23) } else { s(7) }, &[k(0)]),
            ),
            ("s_mov_b32", sop(s(17), &[k(0)])),
            ("s_cbranch_scc1", control(50)),
        ],
    )?;
    block(
        4,
        &[
            ("s_and_b32", sop(s(0), &[flags, lit(1 << 27)])),
            ("s_cmp_eq_u32", cmp(s(0), k(0))),
            ("s_cbranch_scc0", control(10)),
        ],
    )?;
    if cascade {
        block(
            5,
            &[
                ("s_and_b32", sop(s(0), &[s(20), lit(1023)])),
                ("s_lshr_b32", sop(s(16), &[s(20), k(6)])),
                ("s_lshl_b32", sop(s(0), &[s(0), k(5)])),
                ("s_and_b32", sop(s(16), &[s(16), lit(0x1ffff0)])),
                ("s_load_dwordx4", indirect(scalar(0, 4), pair(22), 0)),
                ("v_add_nc_u32", valu(v(4), &[s(16), v(3)])),
                ("s_branch", control(33)),
            ],
        )?;
    } else {
        block(
            5,
            &[
                ("s_and_b32", sop(s(0), &[s(21), lit(1023)])),
                ("s_lshl_b32", sop(s(0), &[s(0), k(5)])),
                ("s_load_dwordx4", indirect(scalar(0, 4), pair(6), 0)),
                ("s_lshr_b32", sop(s(6), &[s(21), k(6)])),
                ("s_and_b32", sop(s(6), &[s(6), lit(0x1ffff0)])),
                ("v_add_nc_u32", valu(v(4), &[s(6), v(3)])),
                ("s_branch", control(33)),
            ],
        )?;
    }
    block(
        6,
        &[
            ("s_load_dwordx4", load(scalar(0, 4), pair(16), lookup)),
            ("s_lshl_b32", sop(s(14), &[flags, k(2)])),
            ("v_mov_b32", valu(v(5), &[v(3)])),
            ("s_and_b32", sop(s(14), &[s(14), lit(0x1fff_fffc)])),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(4)])),
            ("s_buffer_load_dword", indirect(s(0), scalar(0, 4), 14)),
            ("s_mov_b32", sop(s(14), &[k(0)])),
            ("s_cbranch_vccnz", control(4)),
        ],
    )?;
    block(
        7,
        &[
            ("s_lshr_b32", sop(s(14), &[s(0), k(15)])),
            ("s_add_i32", sop(s(1), &[s(14), ALL])),
            ("v_min_u32", valu(v(5), &[s(1), v(3)])),
        ],
    )?;
    block(
        8,
        &[
            (
                "s_movk_i32",
                Fields::Sop {
                    dst: Some(s(1)),
                    src: vec![],
                    imm: Some(32767),
                },
            ),
            ("v_mov_b32", valu(v(4), &[ALL])),
            ("s_and_b32", sop(s(18), &[s(0), s(1)])),
            ("s_cmp_eq_u32", cmp(s(18), s(1))),
            ("s_cbranch_scc1", control(14)),
        ],
    )?;
    block(
        9,
        &[
            ("s_load_dwordx4", load(scalar(0, 4), pair(16), metadata)),
            ("v_lshl_add_u32", valu(v(4), &[s(18), k(4), v(5)])),
            ("s_buffer_load_dword", load(s(0), scalar(0, 4), 2040)),
            ("s_lshl_b32", sop(s(0), &[s(0), k(5)])),
            ("s_load_dwordx4", indirect(scalar(0, 4), heap, 0)),
        ],
    )?;
    block(10, &[("buffer_load_format_x", buffer(4, 1, 4, 0, true))])?;
    // Only the two packed writes in 11 are guarded. The negative-key
    // complement computes quotient v13 and remainder v3 instead.
    block(
        11,
        &[
            ("s_mov_b64", sop(pair(0), &[pair(126)])),
            ("v_cmpx_lt_i32", valu(pair(126), &[ALL, v(4)])),
            ("v_lshrrev_b32", valu(v(13), &[k(16), v(4)])),
            ("v_and_b32", valu(v(3), &[lit(65535), v(4)])),
            ("s_andn2_b64", sop(pair(126), &[pair(0), pair(126)])),
            ("s_cbranch_execz", control(25)),
        ],
    )?;
    block(
        12,
        &[
            ("v_cvt_f32_u32", valu(v(4), &[s(15)])),
            ("s_sub_i32", sop(s(3), &[k(0), s(15)])),
            ("v_rcp_iflag_f32", valu(v(4), &[v(4)])),
            ("v_mul_legacy_f32", valu(v(4), &[lit(0x4f7f_fffe), v(4)])),
            ("v_cvt_u32_f32", valu(v(4), &[v(4)])),
            ("v_readfirstlane_b32", valu(s(2), &[v(4)])),
            ("s_mul_i32", sop(s(3), &[s(3), s(2)])),
            ("s_mul_hi_u32", sop(s(3), &[s(2), s(3)])),
            ("s_add_i32", sop(s(2), &[s(2), s(3)])),
            ("v_mul_hi_u32", valu(v(4), &[v(3), s(2)])),
            ("v_mul_lo_u32", valu(v(5), &[v(4), s(15)])),
            ("v_add_nc_u32", valu(v(6), &[k(1), v(4)])),
            ("v_sub_nc_u32", valu(v(3), &[v(3), v(5)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(15), v(3)])),
            ("v_subrev_nc_u32", valu(v(5), &[s(15), v(3)])),
            ("v_cndmask_b32", valu(v(4), &[v(4), v(6), pair(106)])),
            ("v_cndmask_b32", valu(v(3), &[v(3), v(5), pair(106)])),
            ("v_add_nc_u32", valu(v(5), &[k(1), v(4)])),
            ("v_cmp_le_u32", valu(pair(106), &[s(15), v(3)])),
            ("v_subrev_nc_u32", valu(v(6), &[s(15), v(3)])),
            ("v_cndmask_b32", valu(v(13), &[v(4), v(5), pair(106)])),
            ("v_cndmask_b32", valu(v(3), &[v(3), v(6), pair(106)])),
        ],
    )?;
    block(
        13,
        &[
            ("s_mov_b64", sop(pair(126), &[pair(0)])),
            ("v_lshlrev_b32", valu(v(3), &[k(4), v(3)])),
            ("s_buffer_load_dwordx2", load(pair(0), scalar(24, 4), 0)),
            ("s_and_b64", sop(pair(106), &[pair(126), pair(4)])),
            (
                "buffer_load_dwordx2",
                buffer_offset(buffer(3, 2, 3, 24, false), 12),
            ),
            ("s_lshl_b32", sop(s(0), &[s(0), k(4)])),
            ("s_and_b32", sop(s(2), &[s(0), lit(0x1ffff0)])),
            ("s_lshl_b32", sop(s(0), &[s(1), k(2)])),
            ("s_or_b32", sop(stream, &[s(2), k(12)])),
            ("s_add_i32", sop(s(0), &[stream, s(0)])),
            ("v_and_b32", valu(v(5), &[lit(65535), v(4)])),
            ("v_lshlrev_b32", valu(v(6), &[k(2), v(3)])),
            ("v_and_b32", valu(v(7), &[lit(127), v(3)])),
            ("v_bfe_u32", valu(v(8), &[v(3), k(7), k(7)])),
            ("v_lshrrev_b32", valu(v(4), &[k(16), v(4)])),
            ("v_lshlrev_b32", valu(v(3), &[k(1), v(3)])),
            ("v_and_or_b32", valu(v(5), &[v(6), lit(1 << 16), v(5)])),
            ("v_add_nc_u32", valu(v(19), &[k(1), v(7)])),
            ("v_add_nc_u32", valu(v(7), &[k(1), v(8)])),
            ("v_and_or_b32", valu(v(6), &[v(3), lit(1 << 16), v(4)])),
            ("v_lshl_add_u32", valu(v(18), &[v(5), k(1), s(0)])),
            ("v_mov_b32", valu(v(5), &[k(0)])),
            ("s_cbranch_vccnz", control(17)),
        ],
    )?;
    block(
        14,
        &[
            ("v_mul_lo_u32", valu(v(1), &[v(19), v(1)])),
            ("s_lshl_b32", sop(s(0), &[k(1), exponent])),
            ("v_mul_lo_u32", valu(v(5), &[v(19), v(2)])),
            ("s_add_i32", sop(s(0), &[group, s(0)])),
            ("s_min_u32", sop(s(0), &[s(0), s(14)])),
            ("s_sub_i32", sop(s(0), &[s(0), group])),
            ("v_sub_nc_u32", valu(v(20), &[v(0), v(1)])),
            ("v_mul_lo_u32", valu(v(1), &[v(7), v(2)])),
            ("v_mul_lo_u32", valu(v(19), &[s(0), v(19)])),
            ("v_mul_lo_u32", valu(v(7), &[s(0), v(7)])),
            ("v_sub_nc_u32", valu(triangle, &[v(0), v(1)])),
            ("s_branch", control(2)),
        ],
    )?;
    block(
        15,
        &[
            ("v_mov_b32", valu(triangle, &[v(0)])),
            ("v_mov_b32", valu(v(20), &[v(0)])),
        ],
    )?;
    let (save, counts) = variant.count_regs();
    block(
        16,
        &[
            ("v_readfirstlane_b32", valu(s(save + 2), &[v(19)])),
            ("v_readfirstlane_b32", valu(s(counts), &[v(7)])),
            ("s_mov_b64", sop(pair(save), &[pair(126)])),
            ("v_cmpx_lt_u32", valu(pair(126), &[v(0), v(19)])),
            ("s_cbranch_execz", control(if cascade { 195 } else { 205 })),
        ],
    )
}

fn selected_attributes(p: &Program, variant: Variant) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let cascade = variant.cascade();
    let (stride, base, id, low, high, tmp, z) = if cascade {
        (s(14), s(16), v(8), v(1), v(2), v(3), v(14))
    } else {
        (s(12), s(13), v(1), v(2), v(3), v(4), v(11))
    };
    block(
        17,
        &[
            ("v_lshl_add_u32", valu(v(1), &[v(20), k(1), v(18)])),
            if cascade {
                ("s_buffer_load_dwordx2", load(pair(14), scalar(8, 4), 0))
            } else {
                ("s_buffer_load_dword", load(s(12), scalar(8, 4), 0))
            },
            (
                "s_buffer_load_dwordx8",
                load(scalar(0, 8), scalar(8, 4), 96),
            ),
            ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
            ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
            ("buffer_load_dword", buffer(2, 1, 2, 24, false)),
            ("v_and_b32", valu(v(1), &[k(1), v(1)])),
            ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(1)])),
            ("s_lshr_b32", sop(base, &[stride, k(7)])),
            ("s_lshr_b32", sop(stride, &[stride, k(3)])),
            ("s_and_b32", sop(base, &[base, lit(0x1fffffc)])),
            ("s_and_b32", sop(stride, &[stride, k(60)])),
            ("s_cmp_eq_u32", cmp(s(3), k(0))),
            ("v_and_b32", valu(v(3), &[lit(65535), v(2)])),
            ("v_lshrrev_b32", valu(v(2), &[k(16), v(2)])),
            ("v_cndmask_b32", valu(id, &[v(3), v(2), pair(106)])),
            ("v_mad_u32_u24", valu(low, &[stride, id, base])),
            if cascade {
                ("buffer_load_dwordx2", buffer(1, 2, 1, 8, false))
            } else {
                ("buffer_load_dwordx2", buffer(2, 2, 2, 8, false))
            },
            ("v_lshlrev_b32", valu(tmp, &[k(8), high])),
            (
                "v_cvt_f32_u32",
                Fields::Valu(Valu {
                    dst: Some(high),
                    src: vec![high],
                    sdwa: Some(Sdwa {
                        dst_sel: 6,
                        dst_unused: 0,
                        src_sel: [5, 0],
                        sext: 0,
                    }),
                    ..Valu::default()
                }),
            ),
            ("v_perm_b32", valu(tmp, &[tmp, low, lit(201721088)])),
            ("v_lshrrev_b32", valu(low, &[k(8), low])),
            ("v_fma_f32", valu(z, &[high, s(6), s(2)])),
            ("v_cvt_f32_u32", valu(v(4), &[tmp])),
            ("v_cvt_f32_u32", valu(low, &[low])),
            ("v_fma_f32", valu(v(4), &[v(4), s(5), s(1)])),
            ("v_fma_f32", valu(v(3), &[low, s(4), s(0)])),
            ("s_cbranch_scc1", control(9)),
        ],
    )?;
    block(
        18,
        &[
            ("s_cmp_eq_u32", cmp(s(3), k(1))),
            ("s_cselect_b64", sop(pair(0), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(low, &[v(3), v(4), pair(0)])),
            ("v_cndmask_b32", valu(v(4), &[v(4), z, pair(0)])),
            ("v_cndmask_b32", valu(v(3), &[z, v(3), pair(0)])),
            ("v_mov_b32", valu(z, &[low])),
        ],
    )?;
    // UV: raw float2 for nibble 2, otherwise signed normalized 16x2
    // times the packed scale. Cascade also selects UNORM8x4 vs raw color.
    block(
        19,
        &[
            ("s_buffer_load_dword", load(s(0), scalar(8, 4), 12)),
            ("s_lshr_b32", sop(s(1), &[s(0), k(3)])),
            ("s_lshr_b32", sop(s(2), &[s(0), k(7)])),
            ("s_and_b32", sop(s(1), &[s(1), k(60)])),
            ("s_and_b32", sop(s(2), &[s(2), lit(0x1fffffc)])),
            ("s_and_b32", sop(s(0), &[s(0), k(15)])),
            ("v_mad_u32_u24", valu(v(1), &[s(1), id, s(2)])),
            ("s_cmp_lg_u32", cmp(s(0), k(2))),
            ("s_cbranch_scc1", control(3)),
        ],
    )?;
    block(
        20,
        &[
            ("buffer_load_dwordx2", buffer(1, 2, 1, 8, false)),
            ("s_branch", control(6)),
        ],
    )?;
    block(
        21,
        &[
            ("tbuffer_load_format_xy", typed_attribute(1, 2, 24)),
            ("v_mul_legacy_f32", valu(v(1), &[s(7), v(1)])),
            ("v_mul_legacy_f32", valu(v(2), &[s(7), v(2)])),
        ],
    )?;
    if cascade {
        block(
            22,
            &[
                ("s_lshr_b32", sop(s(0), &[s(15), k(3)])),
                ("s_lshr_b32", sop(s(1), &[s(15), k(7)])),
                ("s_and_b32", sop(s(0), &[s(0), k(60)])),
                ("s_and_b32", sop(s(1), &[s(1), lit(0x1fffffc)])),
                ("v_mad_u32_u24", valu(v(8), &[s(0), v(8), s(1)])),
                ("s_and_b32", sop(s(0), &[s(15), k(15)])),
                ("s_cmp_lg_u32", cmp(s(0), k(6))),
                ("s_cbranch_scc1", control(3)),
            ],
        )?;
        block(
            23,
            &[
                ("tbuffer_load_format_xyzw", typed_attribute(8, 4, 56)),
                ("s_branch", control(3)),
            ],
        )?;
        block(24, &[("buffer_load_dwordx4", buffer(8, 4, 8, 8, false))])?;
    }
    Some(())
}

// Linear keeps origin and camera in separate CBVs. Object row W is
// first rebased against origin; only then apply the camera cell correction.
// The visibility mask applies to clip position, not the XYZ parameter.
fn selected_linear(p: &Program, [origin, mask, view, object, ids]: [i32; 5]) -> Option<()> {
    check_block(
        p,
        22,
        &[
            ("s_load_dwordx4", load(scalar(20, 4), pair(36), origin)),
            ("s_load_dwordx4", load(scalar(28, 4), pair(36), mask)),
            ("s_load_dwordx4", load(scalar(0, 4), pair(36), view)),
            (
                "s_buffer_load_dwordx4",
                load(scalar(16, 4), scalar(0, 4), 400),
            ),
            (
                "s_buffer_load_dwordx16",
                load(scalar(0, 16), scalar(0, 4), 464),
            ),
            ("s_load_dwordx4", load(scalar(32, 4), pair(36), object)),
            ("s_load_dwordx4", load(scalar(36, 4), pair(36), ids)),
            (
                "s_buffer_load_dwordx4",
                load(scalar(20, 4), scalar(20, 4), 208),
            ),
            ("v_mul_legacy_f32", valu(v(9), &[lit(0x3d00_0000), s(16)])),
            ("buffer_load_dword", buffer(24, 1, 13, 36, true)),
            ("s_bfe_i32", sop(s(19), &[s(23), lit(0x100000)])),
            ("v_trunc_f32", valu(v(10), &[v(9)])),
            ("v_and_b32", valu(v(9), &[lit(65535), v(24)])),
            ("buffer_load_dwordx4", buffer(12, 4, 9, 32, true)),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(16, 4, 9, 32, true), 16),
            ),
            ("v_mul_legacy_f32", valu(v(12), &[v(12), v(11)])),
            ("v_fmac_f32", valu(v(12), &[v(4), v(16)])),
            ("v_bfe_u32", valu(v(16), &[v(24), k(5), k(11)])),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(20, 4, 9, 32, true), 32),
            ),
            ("buffer_load_dword", buffer(16, 1, 16, 28, true)),
            ("v_mul_legacy_f32", valu(v(9), &[lit(0x3d00_0000), v(15)])),
            ("v_subrev_f32", valu(v(15), &[s(20), v(15)])),
            ("v_trunc_f32", valu(v(9), &[v(9)])),
            ("v_fmac_f32", valu(v(15), &[lit(0xc200_0000), v(9)])),
            ("v_fmac_f32", valu(v(12), &[v(3), v(20)])),
            ("v_cvt_f32_i32", valu(v(20), &[s(19)])),
            ("v_sub_f32", valu(v(9), &[v(9), v(20)])),
            ("v_fmac_f32", valu(v(15), &[lit(0x4200_0000), v(9)])),
            ("v_add_f32", valu(v(9), &[v(15), v(12)])),
            ("v_subrev_f32", valu(v(15), &[s(21), v(19)])),
            ("v_add_f32", valu(v(9), &[s(20), v(9)])),
            ("v_subrev_f32", valu(v(9), &[s(16), v(9)])),
            ("v_fmac_f32", valu(v(9), &[lit(0x4200_0000), v(10)])),
            ("v_sub_f32", valu(v(10), &[v(10), v(20)])),
            ("v_fmac_f32", valu(v(9), &[lit(0xc200_0000), v(10)])),
            ("v_mul_legacy_f32", valu(v(10), &[v(13), v(11)])),
            ("v_mul_legacy_f32", valu(v(13), &[lit(0x3d00_0000), v(19)])),
            ("v_mul_legacy_f32", valu(v(12), &[s(0), v(9)])),
            ("s_bfe_i32", sop(s(0), &[s(23), lit(0x100010)])),
            ("v_trunc_f32", valu(v(13), &[v(13)])),
            ("v_cvt_f32_i32", valu(v(19), &[s(0)])),
            ("v_fmac_f32", valu(v(10), &[v(4), v(17)])),
            ("v_fmac_f32", valu(v(15), &[lit(0xc200_0000), v(13)])),
            ("v_sub_f32", valu(v(13), &[v(13), v(19)])),
            ("v_fmac_f32", valu(v(10), &[v(3), v(21)])),
            ("v_fmac_f32", valu(v(15), &[lit(0x4200_0000), v(13)])),
            ("v_mul_legacy_f32", valu(v(13), &[lit(0x3d00_0000), s(17)])),
            ("v_add_f32", valu(v(10), &[v(15), v(10)])),
            ("v_trunc_f32", valu(v(13), &[v(13)])),
            ("v_add_f32", valu(v(10), &[s(21), v(10)])),
            ("v_sub_f32", valu(v(15), &[v(13), v(19)])),
            ("v_subrev_f32", valu(v(10), &[s(17), v(10)])),
            ("v_fmac_f32", valu(v(10), &[lit(0x4200_0000), v(13)])),
            ("v_mul_legacy_f32", valu(v(13), &[v(14), v(11)])),
            ("v_fmac_f32", valu(v(10), &[lit(0xc200_0000), v(15)])),
            ("v_fmac_f32", valu(v(13), &[v(4), v(18)])),
            ("v_sub_f32", valu(v(4), &[s(18), s(22)])),
            ("v_lshlrev_b32", valu(v(15), &[v(24), k(1)])),
            ("v_fmac_f32", valu(v(12), &[s(4), v(10)])),
            ("v_fmac_f32", valu(v(13), &[v(3), v(22)])),
            ("v_subrev_f32", valu(v(3), &[s(22), v(23)])),
            ("v_add_f32", valu(v(3), &[v(3), v(13)])),
            ("v_mul_legacy_f32", valu(v(13), &[s(1), v(9)])),
            ("v_sub_f32", valu(v(11), &[v(3), v(4)])),
            ("v_fmac_f32", valu(v(13), &[s(5), v(10)])),
            ("v_and_b32", valu(v(4), &[v(16), v(15)])),
            ("v_fmac_f32", valu(v(12), &[s(8), v(11)])),
            ("v_fmac_f32", valu(v(13), &[s(9), v(11)])),
            ("v_cmp_ne_u32", valu(pair(106), &[k(0), v(4)])),
            ("v_add_f32", valu(v(3), &[s(12), v(12)])),
            ("v_cndmask_b32", valu(v(14), &[v(3), k(0), pair(106)])),
            ("v_add_f32", valu(v(3), &[s(13), v(13)])),
            ("v_mul_legacy_f32", valu(v(13), &[s(2), v(9)])),
            ("v_cndmask_b32", valu(v(15), &[v(3), k(0), pair(106)])),
            ("v_fmac_f32", valu(v(13), &[s(6), v(10)])),
            ("v_fmac_f32", valu(v(13), &[s(10), v(11)])),
            ("v_add_f32", valu(v(3), &[s(14), v(13)])),
            ("v_mul_legacy_f32", valu(v(13), &[s(3), v(9)])),
            ("v_cndmask_b32", valu(v(16), &[v(3), k(0), pair(106)])),
            ("v_fmac_f32", valu(v(13), &[s(7), v(10)])),
            ("v_fmac_f32", valu(v(13), &[s(11), v(11)])),
            ("v_add_f32", valu(v(3), &[s(15), v(13)])),
            (
                "v_cndmask_b32",
                valu(v(17), &[v(3), Operand::Const(242), pair(106)]),
            ),
        ],
    )
}

fn selected_cascade(p: &Program, [object, ids, mask, view]: [i32; 4]) -> Option<()> {
    check_block(
        p,
        25,
        &[
            ("s_load_dwordx4", load(scalar(0, 4), pair(12), object)),
            ("s_load_dwordx4", load(scalar(4, 4), pair(12), ids)),
            ("buffer_load_dword", buffer(13, 1, 13, 4, true)),
            ("s_load_dwordx4", load(scalar(4, 4), pair(12), mask)),
            ("v_and_b32", valu(v(23), &[lit(65535), v(13)])),
            ("v_bfe_u32", valu(v(27), &[v(13), k(5), k(11)])),
            ("v_lshlrev_b32", valu(v(13), &[v(13), k(1)])),
            ("buffer_load_dwordx4", buffer(15, 4, 23, 0, true)),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(19, 4, 23, 0, true), 16),
            ),
            (
                "buffer_load_dwordx4",
                buffer_offset(buffer(23, 4, 23, 0, true), 32),
            ),
            ("buffer_load_dword", buffer(27, 1, 27, 4, true)),
            ("s_load_dwordx4", load(scalar(0, 4), pair(12), view)),
            (
                "s_buffer_load_dwordx4",
                load(scalar(16, 4), scalar(0, 4), 208),
            ),
            (
                "s_buffer_load_dwordx16",
                load(scalar(0, 16), scalar(0, 4), 352),
            ),
            ("s_bfe_i32", sop(s(29), &[s(19), lit(0x100000)])),
            ("v_cvt_f32_i32", valu(v(29), &[s(29)])),
            ("v_mul_legacy_f32", valu(v(28), &[lit(0x3d00_0000), v(18)])),
            ("v_mul_legacy_f32", valu(v(15), &[v(15), v(14)])),
            ("v_subrev_f32", valu(v(18), &[s(16), v(18)])),
            ("v_mul_legacy_f32", valu(v(30), &[lit(0x3d00_0000), v(22)])),
            ("s_bfe_i32", sop(s(16), &[s(19), lit(0x100010)])),
            ("v_trunc_f32", valu(v(28), &[v(28)])),
            ("v_fmac_f32", valu(v(15), &[v(4), v(19)])),
            ("v_mul_legacy_f32", valu(v(16), &[v(16), v(14)])),
            ("v_subrev_f32", valu(v(19), &[s(17), v(22)])),
            ("v_cvt_f32_i32", valu(v(31), &[s(16)])),
            ("v_fmac_f32", valu(v(18), &[lit(0xc200_0000), v(28)])),
            ("v_sub_f32", valu(v(22), &[v(28), v(29)])),
            ("v_trunc_f32", valu(v(28), &[v(30)])),
            ("v_mul_legacy_f32", valu(v(14), &[v(17), v(14)])),
            ("v_fmac_f32", valu(v(16), &[v(4), v(20)])),
            ("v_fmac_f32", valu(v(15), &[v(3), v(23)])),
            ("v_fmac_f32", valu(v(18), &[lit(0x4200_0000), v(22)])),
            ("v_fmac_f32", valu(v(19), &[lit(0xc200_0000), v(28)])),
            ("v_sub_f32", valu(v(17), &[v(28), v(31)])),
            ("v_fmac_f32", valu(v(14), &[v(4), v(21)])),
            ("v_fmac_f32", valu(v(16), &[v(3), v(24)])),
            ("v_add_f32", valu(v(4), &[v(18), v(15)])),
            ("v_subrev_f32", valu(v(15), &[s(18), v(26)])),
            ("v_fmac_f32", valu(v(19), &[lit(0x4200_0000), v(17)])),
            ("v_fmac_f32", valu(v(14), &[v(3), v(25)])),
            ("v_mul_legacy_f32", valu(v(17), &[s(2), v(4)])),
            ("v_mul_legacy_f32", valu(v(18), &[s(1), v(4)])),
            ("v_add_f32", valu(v(3), &[v(19), v(16)])),
            ("v_mul_legacy_f32", valu(v(16), &[s(3), v(4)])),
            ("v_mul_legacy_f32", valu(v(4), &[s(0), v(4)])),
            ("v_add_f32", valu(v(15), &[v(14), v(15)])),
            ("v_fmac_f32", valu(v(18), &[s(5), v(3)])),
            ("v_fmac_f32", valu(v(17), &[s(6), v(3)])),
            ("v_fmac_f32", valu(v(4), &[s(4), v(3)])),
            ("v_fmac_f32", valu(v(16), &[s(7), v(3)])),
            ("v_and_b32", valu(v(3), &[v(27), v(13)])),
            ("v_fmac_f32", valu(v(18), &[s(9), v(15)])),
            ("v_fmac_f32", valu(v(17), &[s(10), v(15)])),
            ("v_fmac_f32", valu(v(4), &[s(8), v(15)])),
            ("v_fmac_f32", valu(v(16), &[s(11), v(15)])),
            ("v_cmp_ne_u32", valu(pair(106), &[k(0), v(3)])),
            ("v_add_f32", valu(v(13), &[s(14), v(17)])),
            ("v_add_f32", valu(v(3), &[s(12), v(4)])),
            ("v_add_f32", valu(v(14), &[s(15), v(16)])),
            ("v_add_f32", valu(v(4), &[s(13), v(18)])),
            ("v_cndmask_b32", valu(v(16), &[v(13), k(0), pair(106)])),
            (
                "v_cndmask_b32",
                valu(v(17), &[v(14), Operand::Const(242), pair(106)]),
            ),
            ("v_cndmask_b32", valu(v(15), &[v(4), k(0), pair(106)])),
            ("v_cndmask_b32", valu(v(14), &[v(3), k(0), pair(106)])),
        ],
    )
}

fn selected_triangles(p: &Program, variant: Variant) -> Option<()> {
    let t = 6 + variant.extra();
    let (saved, stream, triangle) = if variant.cascade() {
        (pair(20), s(28), v(12))
    } else {
        (pair(40), s(44), v(8))
    };
    check_block(
        p,
        t + 1,
        &[
            ("s_mov_b64", sop(pair(126), &[saved])),
            ("s_mov_b64", sop(pair(0), &[pair(126)])),
            ("v_cmpx_lt_u32", valu(pair(126), &[v(0), v(7)])),
            ("s_cbranch_execz", control(20)),
        ],
    )?;
    check_block(
        p,
        t + 2,
        &[
            ("v_add_nc_u32", valu(v(3), &[triangle, v(6)])),
            ("v_lshl_add_u32", valu(v(3), &[v(3), k(2), stream])),
            ("buffer_load_dword", buffer(3, 1, 3, 24, false)),
            ("v_and_b32", valu(v(4), &[lit(127), v(3)])),
            ("v_bfe_u32", valu(v(6), &[v(3), k(7), k(7)])),
            ("v_bfe_u32", valu(v(3), &[v(3), k(14), k(7)])),
            ("v_add_nc_u32", valu(v(4), &[v(4), v(5)])),
            ("v_add_lshl_u32", valu(v(6), &[v(6), v(5), k(10)])),
            ("v_add_lshl_u32", valu(v(3), &[v(3), v(5), k(20)])),
            ("v_or3_b32", valu(v(3), &[v(4), v(6), v(3)])),
        ],
    )?;
    count_exports(p, variant)
}

// The direct sentinel is -1. In block 11 the packed writes preserve the
// previous v2 on negative lanes; those lanes alone execute block 12.
fn selected_ssa(p: &Program, variant: Variant) -> Option<()> {
    let inst = |b: usize, i: usize| &p.blocks[b].insts[i];
    let write = |b, i, r| inst(b, i).write(V(r));
    let phi = |b: usize, r| p.blocks[b].phis.iter().find(|f| f.reg == V(r));
    let t = 6 + variant.extra();
    let (reg, source, group_r, key_r, instance_r, exec_base) = match variant {
        Variant::Selected => (14, 11, 2, 3, 9, 4),
        Variant::SelectedLinear => (12, 12, 3, 4, 13, 0),
        Variant::SelectedCascade => (6, 9, 3, 4, 13, 0),
        _ => return None,
    };
    for (b, preds) in [
        (3, &[1, 2][..]),
        (10, &[5, 9]),
        (11, &[3, 8, 10]),
        (13, &[11, 12]),
        (16, &[14, 15]),
        (t + 1, &[16, t]),
        (t + 3, &[t + 1, t + 2]),
    ] {
        if p.blocks[b].preds != preds {
            return None;
        }
    }
    let group = phi(3, group_r)?;
    let key = phi(11, key_r)?;
    let meshlet = phi(13, group_r)?;
    let instance = phi(13, instance_r)?;
    if inst(2, 1).read(S(reg))? != inst(0, source).write(S(reg))?
        || group.args != [write(1, 46, group_r)?, write(2, 1, group_r)?]
        || key.args
            != [
                write(3, 0, key_r)?,
                write(8, 1, key_r)?,
                write(10, 0, key_r)?,
            ]
        || inst(11, 3).read(V(group_r))? != group.value
        || inst(12, 9).read(V(group_r))? != write(11, 3, group_r)?
        || meshlet.args != [write(11, 3, group_r)?, write(12, 21, group_r)?]
        || instance.args != [write(11, 2, instance_r)?, write(12, 20, instance_r)?]
        || inst(13, 1).read(V(group_r))? != meshlet.value
        || inst(13, 4).read(V(group_r))? != write(13, 1, group_r)?
        || inst(t, if variant.cell_relative() { 9 } else { 2 }).read(V(instance_r))?
            != instance.value
    {
        return None;
    }
    for i in [1, 2, 3] {
        if inst(11, i).read(V(key_r))? != key.value {
            return None;
        }
    }
    for r in [126, 127] {
        if inst(11, 2).read(S(r))? != inst(11, 1).write(S(r))?
            || inst(11, 3).read(S(r))? != inst(11, 1).write(S(r))?
            || inst(12, 9).read(S(r))? != inst(11, 4).write(S(r))?
            || inst(13, 0).read(S(r - 126 + exec_base))?
                != inst(11, 0).write(S(r - 126 + exec_base))?
        {
            return None;
        }
    }
    if variant.has_uv() {
        return selected_attribute_ssa(p, variant);
    }
    // The unpacked path uses the original lane and adds no index bias.
    for (r, packed, other, unpacked, b, i) in [
        (1, 10, 15, 0, 21, 0),
        (2, 2, 13, 21, 21, 6),
        (4, 9, 13, 18, 16, 1),
        (11, 8, 13, 17, 16, 0),
        (12, 6, 15, 1, 17, 0),
    ] {
        let value = phi(16, r)?;
        if value.args != [write(14, packed, r)?, write(other, unpacked, r)?]
            || inst(b, i).read(V(r))? != value.value
        {
            return None;
        }
    }
    if inst(16, 3).read(V(11))? != phi(16, 11)?.value
        || inst(20, 2).read(V(4))? != phi(16, 4)?.value
        || inst(17, 0).read(V(10))? != write(13, 20, 10)?
        || inst(21, 0).read(V(3))? != write(13, 19, 3)?
        || *phi(22, 9)?.args.get(1)? != write(21, 9, 9)?
        || inst(26, 8).read(V(9))? != phi(22, 9)?.value
    {
        return None;
    }
    // Preserve the object index, visibility word, cell source and the
    // per-channel replacement by (0,0,0,1) under the same VCC pair.
    for i in [4, 5, 45] {
        if inst(19, i).read(V(20))? != write(19, 2, 20)? {
            return None;
        }
    }
    for i in 6..=8 {
        if inst(19, i).read(V(16))? != write(19, 4, 16)? {
            return None;
        }
    }
    for i in [13, 19] {
        if inst(19, i).read(S(19))? != inst(19, 11).write(S(19))? {
            return None;
        }
    }
    for (i, r, source) in [(9, 21, 5), (51, 21, 9), (51, 12, 45), (56, 5, 51)] {
        if inst(19, i).read(V(r))? != write(19, source, r)? {
            return None;
        }
    }
    for (r, i) in [(5, 62), (6, 63), (7, 61), (8, 64)] {
        let value = phi(20, r)?;
        if inst(19, i).read(V(r))? != write(19, i - 4, r)?
            || *value.args.get(1)? != write(19, i, r)?
            || inst(28, 0).read(V(r))? != value.value
        {
            return None;
        }
        for reg in [106, 107] {
            if inst(19, i).read(S(reg))? != inst(19, 56).write(S(reg))? {
                return None;
            }
        }
    }
    Some(())
}

fn selected_attribute_ssa(p: &Program, variant: Variant) -> Option<()> {
    let t = 6 + variant.extra();
    let inst = |b: usize, i: usize| &p.blocks[b].insts[i];
    let write = |b, i, r| inst(b, i).write(V(r));
    let phi = |b: usize, r| p.blocks[b].phis.iter().find(|f| f.reg == V(r));
    let triangle = if variant.cascade() { 12 } else { 8 };
    for (r, packed, other, unpacked, b, i) in [
        (triangle, 10, 15, 0, t + 2, 0),
        (5, 2, 13, 21, t + 2, 6),
        (7, 9, 13, 18, 16, 1),
        (19, 8, 13, 17, 16, 0),
        (20, 6, 15, 1, 17, 0),
    ] {
        let value = phi(16, r)?;
        if value.args != [write(14, packed, r)?, write(other, unpacked, r)?]
            || inst(b, i).read(V(r))? != value.value
        {
            return None;
        }
    }
    if inst(16, 3).read(V(19))? != phi(16, 19)?.value
        || inst(t + 1, 2).read(V(7))? != phi(16, 7)?.value
        || inst(17, 0).read(V(18))? != write(13, 20, 18)?
        || inst(t + 2, 0).read(V(6))? != write(13, 19, 6)?
        || *phi(t + 3, 3)?.args.get(1)? != write(t + 2, 9, 3)?
        || inst(t + 7, 8).read(V(3))? != phi(t + 3, 3)?.value
    {
        return None;
    }
    // The same lookup supplies the low 16-bit object ID, word and bit.
    let (lookup, id, word, bit, rows, mask, test, compare) = if variant.cascade() {
        ((2, 13), (4, 23), (5, 27), (6, 13), [7, 8, 9], 10, 51, 56)
    } else {
        (
            (9, 24),
            (12, 9),
            (17, 16),
            (57, 15),
            [13, 14, 18],
            19,
            65,
            68,
        )
    };
    let from = |i, (j, r)| (inst(t, i).read(V(r))? == write(t, j, r)?).then_some(());
    for i in [id.0, word.0, bit.0] {
        from(i, lookup)?;
    }
    for i in rows {
        from(i, id)?;
    }
    from(mask, word)?;
    from(test, (mask, word.1))?;
    from(test, bit)?;
    from(compare, (test, if variant.cascade() { 3 } else { 4 }))?;
    let (clips, inputs) = if variant.cascade() {
        ([64, 63, 61, 62], [(58, 3), (60, 4), (57, 13), (59, 14)])
    } else {
        ([70, 73, 78, 82], [(69, 3), (71, 3), (76, 3), (81, 3)])
    };
    for (i, input) in clips.into_iter().zip(inputs) {
        from(i, input)?;
        for r in [106, 107] {
            if inst(t, i).read(S(r))? != inst(t, compare).write(S(r))? {
                return None;
            }
        }
    }
    Some(())
}

// Static descriptor order: meshlets, selection lookup, selection metadata,
// object rows, instance -> object map, visibility bits, origin/view.
const SELECTED_SITES: [DescriptorSite; 7] = [
    ((0, 7), 9, 24, 1, 0),
    ((6, 0), 8, 4, 1, 0),
    ((9, 0), 8, 4, 2044, 2040),
    ((19, 0), 9, 0, 64, 0),
    ((19, 1), 9, 4, 4, 0),
    ((19, 3), 9, 4, 4, 0),
    ((19, 10), 9, 0, 0, 352),
];
// Linear: origin, visibility, camera/projection, object, IDs after selection.
const SELECTED_LINEAR_SITES: [DescriptorSite; 8] = [
    ((0, 13), 9, 24, 1, 0),
    ((6, 0), 8, 0, 1, 0),
    ((9, 0), 8, 0, 2044, 2040),
    ((22, 0), 9, 20, 0, 208),
    ((22, 1), 9, 28, 4, 0),
    ((22, 2), 9, 0, 0, 400),
    ((22, 5), 9, 32, 64, 0),
    ((22, 6), 9, 36, 4, 0),
];
// Cascade uses the original selected order, with a combined origin/view CBV.
const SELECTED_CASCADE_SITES: [DescriptorSite; 7] = [
    ((0, 10), 9, 24, 1, 0),
    ((6, 0), 8, 0, 1, 0),
    ((9, 0), 8, 0, 2044, 2040),
    ((25, 0), 9, 0, 64, 0),
    ((25, 1), 9, 4, 4, 0),
    ((25, 3), 9, 4, 4, 0),
    ((25, 11), 9, 0, 0, 352),
];
fn selected_provenance(
    n: &NativeProgram,
    p: &Program,
    st: &Structured,
    variant: Variant,
    sites: &[DescriptorSite],
    offsets: &[i32],
) -> Option<()> {
    use ResourceType::{Cbv, Srv};
    use RootType::{Constants, Descriptor, ResourceHeap, Table};
    let res = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
    if res.params.len() != 6 || res.scalar.len() != sites.len() + 2 {
        return None;
    }
    let user = variant.raw_user();
    let slot = user - 8;
    let reg = user + 8;
    let mut params = [0; 6];
    for (i, (reg, kind, user, slot, size, word)) in [
        (16, Table, 8, 0, 1, 0),
        (17, Table, 9, 1, 1, 0),
        (reg, Descriptor, user, slot, 2, 0),
        (reg + 1, Descriptor, user, slot, 2, 1),
        (reg + 2, Constants, user + 2, slot + 1, 2, 0),
        (reg + 4, ResourceHeap, user + 4, 0, 1, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let (id, index, w) = res.params[i];
        let root = n.layout.get(index)?;
        if (root.root, root.user_data, root.slot, root.sgprs, w) != (kind, user, slot, size, word)
            || !p.inputs.contains(&(S(reg), id))
        {
            return None;
        }
        params[i] = index;
    }
    let [metadata, table, raw, high, _, heap] = params;
    if raw != high {
        return None;
    }
    let mut bindings = vec![
        (Descriptor, Srv, user, slot, 0, 1),
        (Constants, Cbv, user + 2, slot + 1, 0, 0),
    ];
    let direct = |param, offset| Address {
        param,
        offset,
        dynamic: None,
    };
    for (i, (site, user, _, stride, _)) in sites.iter().copied().enumerate() {
        let offset = offsets[i] as u32;
        let param = if user == 8 { metadata } else { table };
        if res.scalar[[0, 2, 3, 5, 6, 7, 8, 9][i]] != (site, direct(param, offset)) {
            return None;
        }
        bindings.push((
            Table,
            if stride == 0 { Cbv } else { Srv },
            user,
            user - 8,
            offset,
            stride,
        ));
    }
    check_bindings(n, 2, bindings)?;
    let (heap_load, shift) = if variant.cascade() { (4, 2) } else { (2, 1) };
    for (i, b, j, source) in [(1, 5, heap_load, shift), (4, 9, 4, 3)] {
        let dynamic = p.blocks[b].insts[source].write(S(if variant.has_uv() { 0 } else { 4 }))?;
        if res.scalar[i]
            != (
                (b, j),
                Address {
                    param: heap,
                    offset: 0,
                    dynamic: Some(dynamic),
                },
            )
        {
            return None;
        }
    }
    let loaded = |load| Source::Loaded { load, first: 0 };
    let built = || Source::Built {
        address: direct(raw, 0),
        bits: 65536,
        words: [u32::MAX, 285298604],
    };
    let geometry = || loaded(sites[0].0);
    let mut accesses = vec![
        (
            (0, if variant.cell_relative() { 23 } else { 20 }),
            geometry(),
        ),
        ((1, 0), geometry()),
        ((6, 5), loaded((6, 0))),
        ((9, 2), loaded((9, 0))),
        (
            (10, 0),
            Source::Phi {
                block: 10,
                args: vec![loaded((5, heap_load)), loaded((9, 4))],
            },
        ),
        ((13, 2), geometry()),
        ((13, 4), geometry()),
        ((17, 1), built()),
        ((17, 2), built()),
        ((17, 5), geometry()),
        ((17, 17), built()),
    ];
    if variant.has_uv() {
        accesses.extend([19, 20, 21].map(|b| ((b, 0), built())));
        if variant.cascade() {
            accesses.extend([23, 24].map(|b| ((b, 0), built())));
        }
    } else {
        accesses.push(((17, 18), built()));
    }
    let t = 6 + variant.extra();
    let reads: &[(usize, usize)] = match variant {
        Variant::Selected => &[(2, 1), (6, 0), (7, 0), (8, 0), (9, 3), (11, 10), (12, 10)],
        Variant::SelectedLinear => &[
            (3, 2),
            (4, 2),
            (7, 0),
            (9, 6),
            (13, 5),
            (14, 5),
            (18, 5),
            (19, 1),
        ],
        Variant::SelectedCascade => &[(2, 1), (7, 0), (8, 0), (9, 0), (10, 3), (12, 11), (13, 11)],
        _ => return None,
    };
    accesses.extend(reads.iter().map(|&(i, j)| ((t, i), loaded((t, j)))));
    accesses.push(((t + 2, 2), geometry()));
    (res.descriptors.len() == accesses.len()
        && res
            .descriptors
            .iter()
            .zip(accesses)
            .all(|(d, (site, src))| d.site == site && d.role == Role::Resource && d.source == src))
    .then_some(())
}

// The backend specializes only the simple heap arm (bits 31:27 = 00010).
// Require nonnegative packed entries so the corrected division is unreachable.
// Validate the ID map, mask, object and origin/view reads even for hidden groups.
fn selected_export(
    n: &NativeProgram,
    p: &Program,
    st: &Structured,
    variant: Variant,
) -> Option<Vec<Record>> {
    let StageIo::Ms(ms) = &n.io else { return None };
    let (name, sites): (&str, &[DescriptorSite]) = match variant {
        Variant::Selected => ("mesh_selected", &SELECTED_SITES),
        Variant::SelectedLinear => ("mesh_selected_linear", &SELECTED_LINEAR_SITES),
        Variant::SelectedCascade => ("mesh_selected_cascade", &SELECTED_CASCADE_SITES),
        _ => return None,
    };
    let signature = [0, 1].map(|param| winmac_shader::native::VsOutput {
        usage: winmac_shader::native::Usage::Generic,
        row: param + 1,
        param,
        fp16: false,
        pack2: false,
    });
    if n.used.len() != sites.len() + 2
        || ms.outputs != signature[..variant.parameter_count()]
        || p.blocks.len() != 17 + variant.extra()
    {
        return None;
    }
    let mut offsets = vec![0; sites.len()];
    for (i, ((b, j), table, _, _, _)) in sites.iter().copied().enumerate() {
        let Fields::Smem { offset, .. } = p.blocks[b].insts.get(j)?.fields else {
            return None;
        };
        if offset < 0
            || offset % 32 != 0
            || (0..i).any(|k| sites[k].1 == table && offsets[k] == offset)
        {
            return None;
        }
        offsets[i] = offset;
    }
    let [geo, lookup, metadata, rest @ ..] = offsets.as_slice() else {
        return None;
    };
    if variant.has_uv() {
        selected_attribute_index(p, variant, *geo, *lookup, *metadata)?;
        selected_attributes(p, variant)?;
        if variant.cascade() {
            selected_cascade(p, rest.try_into().ok()?)?;
        } else {
            selected_linear(p, rest.try_into().ok()?)?;
        }
        selected_triangles(p, variant)?;
    } else {
        let &[object, ids, mask, view] = rest else {
            return None;
        };
        selected_index(p, *geo, *lookup, *metadata)?;
        selected_geometry(p, object, ids, mask, view)?;
    }
    flow(p, st, variant)?;
    selected_ssa(p, variant)?;
    outputs(n, p, variant)?;
    selected_provenance(n, p, st, variant, sites, &offsets)?;
    let mut header = Record::new(name)?;
    header.width = 128;
    header.table = variant.raw_user().into();
    header.offset = header.table + 2;
    header.displacement = 1;
    descriptor_records(p, header, sites.iter().copied())
}

/// Header (group width, raw SRV and constants user dwords), then static
/// descriptor loads in program order. Displacement 1 selects affine math.
/// Linear and Depth need four loads: meshlets, origin, object, camera/projection.
/// Their last descriptor covers BOTH +400 (16 bytes) and +464 (64 bytes).
/// Parameter-bearing routes require no observers and bounds for all
/// attribute reads per active remap, even when those reads are elided.
pub(super) fn export(n: &NativeProgram, p: &Program, st: &Structured) -> Option<Vec<Record>> {
    let StageIo::Ms(ms) = &n.io else { return None };
    if n.stage != HwStage::Ms
        || !n.wave64
        || !p.wave64
        || p.thread_counts
        || ms.clip_cntl != 0
        || ms.threads != 128
        || ms.max_vertices != 128
        || ms.max_primitives != 128
        || ms.topology != 2
        || ms.lds_bytes != 0
    {
        return None;
    }
    let variant = match (
        n.vgprs,
        p.blocks.iter().map(|b| b.insts.len()).sum::<usize>(),
    ) {
        (34, 304)
            if n.used
                .iter()
                .any(|u| u.root == RootType::Descriptor && u.user_data == 11) =>
        {
            return skin_export(n, p, st, Variant::SkinAffine);
        }
        (57, 445) => return skin_export(n, p, st, Variant::PackedSkin),
        (61, 479) => return skin_export(n, p, st, Variant::PackedSkinLinear),
        (63, 470) => return skin_export(n, p, st, Variant::PackedSkinCascade),
        (36, 343) => return skin_export(n, p, st, Variant::SkinLinear),
        (40, 329) => return skin_export(n, p, st, Variant::SkinCascade),
        (34, 304) => return skin_export(n, p, st, Variant::CompactSkin),
        (34, 305) => return skin_export(n, p, st, Variant::Skin),
        (25, 392) => return selected_export(n, p, st, Variant::SelectedLinear),
        (32, 382) => return selected_export(n, p, st, Variant::SelectedCascade),
        (26, 356) => return selected_export(n, p, st, Variant::Selected),
        (16, 205) => Variant::Projective,
        (9, 204) => Variant::Affine,
        (9, 202) => Variant::CompactAffine,
        (15, 230) => Variant::Cascade,
        (15, 233) => Variant::WideCascade,
        (12, 227) => Variant::Depth,
        (15, 245) => Variant::Linear,
        _ => return None,
    };
    let linear = variant.cell_relative();
    if p.blocks.len() != 17 + variant.extra() || n.used.len() != 5 + usize::from(linear) {
        return None;
    }
    use winmac_shader::native::{Usage, VsOutput};
    let signature = [0, 1].map(|param| VsOutput {
        usage: Usage::Generic,
        row: param + 1,
        param,
        fp16: false,
        pack2: false,
    });
    if ms.outputs != signature[..variant.parameter_count()] {
        return None;
    }
    let transform = 6 + variant.extra();
    let offset = |b: usize, i: usize| match p.blocks[b].insts.get(i)?.fields {
        Fields::Smem { offset, .. } if offset >= 0 && offset % 32 == 0 => Some(offset),
        _ => None,
    };
    let meshlet_index = variant.meshlet_site();
    let geometry = offset(0, meshlet_index)?;
    let (object, view) = if linear {
        // Unlike the shared matrix schedules these byte offsets are
        // fixed by the exact linear transform and its table layout.
        if geometry != if variant == Variant::Depth { 0 } else { 32 } {
            return None;
        }
        (geometry + 32, geometry + 96)
    } else {
        (
            offset(transform, usize::from(variant.affine()))?,
            offset(transform, usize::from(!variant.affine()))?,
        )
    };
    if geometry == object || geometry == view || object == view {
        return None;
    }
    let semantic = [geometry, object, view];
    code(p, variant, semantic)?;
    flow(p, st, variant)?;
    outputs(n, p, variant)?;
    provenance(n, p, st, semantic, variant)?;
    let mut header = Record::new(match variant {
        Variant::Linear => "mesh_linear",
        Variant::Cascade | Variant::WideCascade => "mesh_cascade",
        Variant::Depth => "mesh_depth",
        _ => "mesh_position",
    })?;
    header.width = 128;
    header.table = variant.raw_user().into();
    header.offset = header.table + 2;
    header.displacement = u32::from(variant.affine());
    let mut descriptors = vec![(0, meshlet_index, variant.meshlet_base(), 1, 0)];
    if linear {
        descriptors.extend([
            (transform, 0, 0, 0, 208),
            (transform, 4, 4, 64, 0),
            (transform, 5, 0, 0, 400),
        ]);
    } else {
        let object = (
            transform,
            usize::from(variant.affine()),
            variant.object_base(),
            64,
            0,
        );
        let view = (transform, usize::from(!variant.affine()), 0, 0, 352);
        descriptors.extend(if variant.affine() {
            [view, object]
        } else {
            [object, view]
        });
    }
    descriptor_records(
        p,
        header,
        descriptors
            .into_iter()
            .map(|(b, i, base, stride, displacement)| ((b, i), 9, base, stride, displacement)),
    )
}
