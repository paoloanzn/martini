//! Position-only meshlets. Prove the decoded program, not a particular
//! register table layout. This is a candidate: the direct path requires
//! bit 28 clear in the frozen root constant and validated geometry spans at launch.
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
    Affine,
    CompactAffine,
    Cascade,
}
impl Variant {
    fn affine(self) -> bool {
        self != Self::Projective
    }
    fn compact(self) -> bool {
        matches!(self, Self::CompactAffine | Self::Cascade)
    }
    fn raw_user(self) -> u8 {
        if self.compact() { 10 } else { 11 }
    }
    fn meshlet_site(self) -> usize {
        match self {
            Self::Cascade => 6,
            Self::CompactAffine => 4,
            _ => 7,
        }
    }
    fn meshlet_base(self) -> u8 {
        match self {
            Self::Projective => 32,
            Self::Affine => 16,
            Self::CompactAffine | Self::Cascade => 24,
        }
    }
    fn object_base(self) -> u8 {
        match self {
            Self::Projective => 4,
            Self::Affine => 20,
            Self::CompactAffine | Self::Cascade => 16,
        }
    }
    // Cascade keeps v1..v6 live for parameters and inserts six blocks
    // before the transform. The allocation and culling suffix is shared.
    fn extra(self) -> usize {
        if self == Self::Cascade { 6 } else { 0 }
    }
    fn position_base(self) -> u8 {
        if self == Self::Cascade { 7 } else { 1 }
    }
    fn heap_offset(self) -> u8 {
        match self {
            Self::Cascade => 0,
            Self::CompactAffine => 4,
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
    let saved = match variant {
        Variant::Projective => 36,
        Variant::Affine => 24,
        Variant::CompactAffine | Variant::Cascade => 20,
    };
    let vertex_count = s(saved + 2);
    let stream_base = s(saved + 3);
    let triangles = if variant.affine() { 28 } else { 40 };
    let triangle_count = s(triangles);
    let limit = if variant == Variant::Affine {
        s(6)
    } else {
        s(14)
    };
    let flags = s(variant.raw_user() + 10);
    let lane = v(0);
    // Two Wave64 waves. v5 is the group base, s3[27:24] the wave index.
    // Preserve the root SRV pointer and build its raw-buffer descriptor.
    let cascade = variant == Variant::Cascade;
    if cascade {
        cascade_inputs(p, geometry)?;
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
        block(
            0,
            &[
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
            ],
        )?;
    }
    // Direct indexing selects meshlet zero (not an empty group) on overflow.
    let first = if cascade { 0 } else { 4 };
    let index = s(first);
    let group = if cascade { s(4) } else { s(12) };
    let relative = if cascade { s(5) } else { s(8) };
    let indirect_index = if cascade { group } else { relative };
    block(
        1,
        &[
            ("s_buffer_load_dword", load(index, meshlets, 0)),
            ("s_and_b32", sop(index, &[index, lit(0x1ffff)])),
            ("s_cmp_gt_u32", cmp(index, group)),
            ("s_cselect_b32", sop(index, &[group, k(0)])),
            ("s_branch", control(19)),
        ],
    )?;
    // The alternate arm indexes the resource heap. Check it too, but do
    // not turn a dynamic descriptor into a static binding in the candidate.
    let heap_base = if variant.compact() { 22 } else { 4 };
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
    let lo = s(header);
    let hi = s(header + 1);
    let tmp = s(first + 4);
    let bits = s(first + 5);
    block(
        3,
        &[
            ("s_lshl_b32", sop(lo, &[index, k(4)])),
            ("s_buffer_load_dwordx2", load(pair(first), meshlets, 0)),
            ("s_or_b32", sop(lo, &[lo, k(12)])),
            ("s_mov_b64", sop(pair(saved), &[exec])),
            (
                "s_buffer_load_dwordx2",
                indirect(pair(header), meshlets, header),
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
                control(if cascade {
                    148
                } else if variant.affine() {
                    113
                } else {
                    110
                }),
            ),
        ],
    )?;
    if !cascade {
        // Read a 16-bit vertex remap, then the packed position. SDWA picks
        // the unsigned high word; the permutation and FMAs are not generic casts.
        block(
            4,
            &[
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
                ("buffer_load_dwordx2", buffer(2, 2, 1, 0, false)),
                ("s_buffer_load_dwordx4", load(vertices, vertices, 112)),
                ("v_lshlrev_b32", valu(v(4), &[k(8), v(3)])),
                ("v_lshrrev_b32", valu(v(1), &[k(8), v(2)])),
                (
                    "v_cvt_f32_u32",
                    Fields::Valu(Valu {
                        dst: Some(v(3)),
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
                ("v_perm_b32", valu(v(2), &[v(4), v(2), lit(201721088)])),
                ("v_cvt_f32_u32", valu(v(1), &[v(1)])),
                ("v_fma_f32", valu(v(3), &[v(3), s(2), s(6)])),
                ("v_cvt_f32_u32", valu(v(2), &[v(2)])),
                ("v_fma_f32", valu(v(1), &[v(1), s(0), s(4)])),
                ("v_fma_f32", valu(v(2), &[v(2), s(1), s(5)])),
                ("s_cbranch_scc1", control(9)),
            ],
        )?;
        block(
            5,
            &[
                ("s_cmp_eq_u32", cmp(s(7), k(1))),
                ("s_cselect_b64", sop(pair(0), &[exec, k(0)])),
                ("v_cndmask_b32", valu(v(4), &[v(1), v(2), pair(0)])),
                ("v_cndmask_b32", valu(v(2), &[v(2), v(3), pair(0)])),
                ("v_cndmask_b32", valu(v(1), &[v(3), v(1), pair(0)])),
                ("v_mov_b32", valu(v(3), &[v(4)])),
            ],
        )?;
    }
    let extra = variant.extra();
    let transforms = if variant.affine() {
        affine_transform(variant, object, view)
    } else {
        projective_transform(object, view)
    };
    let block = |b: usize, ops: &[(&str, Fields)]| check_block(p, b + extra, ops);
    let shift = variant.position_base() - 1;
    let v = |index: u8| v(index + shift);
    block(6, &transforms)?;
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
            ("v_add_nc_u32", valu(v(5), &[s(2), lane])),
            ("v_lshl_add_u32", valu(v(5), &[v(5), k(2), stream_base])),
            (
                "buffer_load_dword",
                buffer(5 + shift, 1, 5 + shift, variant.meshlet_base(), false),
            ),
            ("v_lshlrev_b32", valu(v(6), &[k(3), v(5)])),
            ("v_lshlrev_b32", valu(v(7), &[k(6), v(5)])),
            ("v_and_b32", valu(v(5), &[lit(127), v(5)])),
            ("v_and_b32", valu(v(6), &[lit(127 << 10), v(6)])),
            ("v_and_b32", valu(v(7), &[lit(127 << 20), v(7)])),
            ("v_or3_b32", valu(v(5), &[v(5), v(6), v(7)])),
        ],
    )?;
    // Both counts are in 1..=128 by construction. Check the otherwise
    // unreachable invalid-count path as well as the group-lane-zero request.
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
            ("v_cndmask_b32", valu(v(6), &[k(0), k(1), pair(0)])),
            ("v_readfirstlane_b32", valu(s(0), &[v(6)])),
            ("s_and_b32", sop(s(0), &[k(1), s(0)])),
            ("s_cmp_eq_u32", cmp(s(0), k(1))),
            ("s_mov_b64", sop(pair(0), &[exec])),
            ("s_cselect_b64", sop(pair(2), &[exec, k(0)])),
            ("v_cndmask_b32", valu(v(6), &[vertex_count, k(1), pair(2)])),
            (
                "v_cndmask_b32",
                valu(v(7), &[triangle_count, k(1), pair(2)]),
            ),
            ("s_xor_b64", sop(pair(4), &[pair(2), ALL])),
            ("v_readfirstlane_b32", valu(s(6), &[v(6)])),
            ("v_readfirstlane_b32", valu(s(7), &[v(7)])),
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
    let primitive = |r| exp(20, [Some(v(r)), None, None, None]);
    block(
        11,
        &[
            ("s_barrier", control(0)),
            ("v_bfrev_b32", valu(v(6), &[k(1)])),
            ("exp", exp(12, [None; 4])),
            ("exp", primitive(6)),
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
            ("v_bfe_u32", valu(v(6), &[v(5), k(10), k(10)])),
            ("v_bfe_u32", valu(v(7), &[v(5), k(20), k(10)])),
            ("v_and_b32", valu(v(8), &[lit(1023), v(5)])),
            ("v_cmp_le_u32", valu(vcc, &[vertex_count, v(6)])),
            ("v_cmp_le_u32", valu(pair(2), &[vertex_count, v(7)])),
            ("v_cmp_le_u32", valu(pair(0), &[vertex_count, v(8)])),
            ("s_or_b64", sop(pair(2), &[vcc, pair(2)])),
            ("s_or_b64", sop(pair(0), &[pair(0), pair(2)])),
            ("v_cndmask_b32", valu(v(5), &[v(5), lit(1 << 31), pair(0)])),
            ("exp", primitive(5)),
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
                control(if variant == Variant::Cascade { 6 } else { 2 }),
            ),
        ],
    )?;
    let position = ("exp", exp(12, [1, 2, 3, 4].map(|i| Some(v(i)))));
    if variant == Variant::Cascade {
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
        let reg = |i| Some(super::pixel_ops::v(i));
        block(
            15,
            &[
                position,
                param(32, [reg(1), reg(2), None, None]),
                param(33, [3, 4, 5, 6].map(reg)),
            ],
        )?;
    } else {
        block(15, &[position])?;
    }
    block(16, &[("s_endpgm", control(0))])
}

// Cascade uses the compact roots, but builds the raw descriptor in s8:11.
// v3 retains the selected 16-bit remap through both attribute addresses.
fn cascade_inputs(p: &Program, geometry: i32) -> Option<()> {
    let block = |b, ops: &[(&str, Fields)]| check_block(p, b, ops);
    let raw = scalar(8, 4);
    let setreg = |imm, value| {
        (
            "s_setreg_imm32_b32",
            Fields::Sop {
                dst: None,
                src: vec![lit(value)],
                imm: Some(imm),
            },
        )
    };
    let typed = |reg, width, fmt| {
        let mut op = buffer(reg, width, reg, 8, false);
        if let Fields::Buffer { format, .. } = &mut op {
            *format = Some(fmt);
        }
        op
    };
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
    block(
        4,
        &[
            ("s_lshl_b32", sop(s(16), &[s(1), k(2)])),
            ("s_lshl_b32", sop(s(1), &[s(2), k(2)])),
            ("s_and_b32", sop(s(17), &[s(3), lit(65535)])),
            ("s_and_b32", sop(s(18), &[s(1), s(0)])),
            ("s_buffer_load_dwordx2", load(pair(14), raw, 0)),
            ("s_or_b32", sop(s(17), &[s(18), s(17)])),
            ("s_buffer_load_dwordx8", load(scalar(0, 8), raw, 96)),
            ("s_lshl_b32", sop(s(17), &[s(17), k(1)])),
            ("s_add_i32", sop(s(17), &[s(17), s(23)])),
            ("s_add_i32", sop(s(17), &[s(17), s(16)])),
            ("v_lshl_add_u32", valu(v(1), &[v(0), k(1), s(17)])),
            ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
            ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
            ("buffer_load_dword", buffer(2, 1, 2, 24, false)),
            ("v_and_b32", valu(v(1), &[k(1), v(1)])),
            ("s_lshr_b32", sop(s(16), &[s(14), k(3)])),
            ("s_lshr_b32", sop(s(17), &[s(14), k(7)])),
            ("s_and_b32", sop(s(14), &[s(16), k(60)])),
            ("s_and_b32", sop(s(16), &[s(17), lit(0x1fffffc)])),
            ("v_cmp_eq_u32", valu(pair(106), &[k(1), v(1)])),
            ("s_cmp_eq_u32", cmp(s(3), k(0))),
            ("v_lshrrev_b32", valu(v(3), &[k(16), v(2)])),
            ("v_and_b32", valu(v(2), &[lit(65535), v(2)])),
            ("v_cndmask_b32", valu(v(3), &[v(2), v(3), pair(106)])),
            ("v_mad_u32_u24", valu(v(1), &[s(14), v(3), s(16)])),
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
        ],
    )?;
    block(
        5,
        &[
            ("s_cmp_eq_u32", cmp(s(3), k(1))),
            ("s_cselect_b64", sop(pair(0), &[pair(126), k(0)])),
            ("v_cndmask_b32", valu(v(1), &[v(7), v(8), pair(0)])),
            ("v_cndmask_b32", valu(v(8), &[v(8), v(9), pair(0)])),
            ("v_cndmask_b32", valu(v(7), &[v(9), v(7), pair(0)])),
            ("v_mov_b32", valu(v(9), &[v(1)])),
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
            ("v_mad_u32_u24", valu(v(1), &[s(1), v(3), s(2)])),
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
            ("tbuffer_load_format_xy", typed(1, 2, 24)),
            ("v_mul_legacy_f32", valu(v(1), &[s(7), v(1)])),
            ("v_mul_legacy_f32", valu(v(2), &[s(7), v(2)])),
        ],
    )?;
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
            ("tbuffer_load_format_xyzw", typed(3, 4, 56)),
            ("s_branch", control(3)),
        ],
    )?;
    block(11, &[("buffer_load_dwordx4", buffer(3, 4, 3, 8, false))])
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
    let cascade = variant == Variant::Cascade;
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

fn flow(p: &Program, st: &Structured, variant: Variant) -> Option<()> {
    let (yes, no) = (Bool::TRUE, Bool::FALSE);
    use Exit::{End, Jump};
    let branch = |taken, not_taken| Exit::Branch { taken, not_taken };
    let d = variant.extra();
    let mut exits = vec![
        branch(2, 1),
        Jump(3),
        Jump(3),
        branch(7 + d, 4),
        branch(6, 5),
        Jump(6),
    ];
    if variant == Variant::Cascade {
        exits.extend([
            branch(8, 7),
            Jump(9),
            Jump(9),
            branch(11, 10),
            Jump(12),
            Jump(12),
        ]);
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
    if !st.discards.is_empty()
        || st.exits.len() != exits.len()
        || st.guards.len() != exits.len()
        || st.guards.iter().zip(&p.blocks).any(|(guards, block)| {
            guards.len() != block.insts.len() || guards.iter().any(Option::is_some)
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
                    0 => (
                        Atom::Uniform(write(
                            0,
                            if variant == Variant::CompactAffine {
                                14
                            } else {
                                16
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

// Both attribute diamonds execute inside the vertex mask. Trace their
// actual SSA values through the joins and out of the active arm of #13.
// The only instructions consuming the joined attributes are PARAM exports.
fn cascade_exports(p: &Program) -> Option<[io::Export; 2]> {
    let write = |b: usize, i: usize, r| p.blocks[b].insts[i].write(V(r));
    let join = |b: usize, r| p.blocks[b].phis.iter().find(|f| f.reg == V(r));
    if p.blocks[9].preds != [7, 8]
        || p.blocks[12].preds != [10, 11]
        || p.blocks[13].preds != [3, 12]
    {
        return None;
    }
    let remap = write(4, 23, 3)?;
    for (b, i) in [(4, 24), (6, 6), (9, 4)] {
        if p.blocks[b].insts[i].read(V(3))? != remap {
            return None;
        }
    }
    let mut params = [1, 2].map(|row| io::Export {
        site: (21, row as usize),
        target: io::Target::Param {
            usage: winmac_shader::native::Usage::Generic,
            row,
        },
        values: [None; 4],
        compressed: false,
        done: false,
    });
    for r in 1..=10 {
        let phi = join(13, r)?;
        let (source, site) = if r <= 6 {
            let (block, site, args) = if r <= 2 {
                let mul = &p.blocks[8].insts[r as usize];
                if mul.read(V(r))? != write(8, 0, r)?
                    || mul.read(S(7))? != p.blocks[4].insts[6].write(S(7))?
                {
                    return None;
                }
                (9, 1, [write(7, 0, r)?, write(8, r as usize, r)?])
            } else {
                (12, 2, [write(10, 0, r)?, write(11, 0, r)?])
            };
            let attr = join(block, r)?;
            if attr.args != args {
                return None;
            }
            params[site - 1].values[if site == 1 { r - 1 } else { r - 3 } as usize] =
                Some(phi.value);
            (attr.value, site)
        } else {
            (write(12, [25, 33, 28, 34][(r - 7) as usize], r)?, 0)
        };
        if *phi.args.get(1)? != source || p.blocks[21].insts[site].read(V(r))? != phi.value {
            return None;
        }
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
        primitive(11 + d, 1, 3, pos + 5)?,
        primitive(13 + d, 8, 9, pos + 4)?,
        export((15 + d, 0), Position(0), position),
    ];
    if variant == Variant::Cascade {
        expected.extend(cascade_exports(p)?);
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
    let mut params = [0; 5];
    for (i, (reg, kind, user, slot, size, word)) in [
        (17, Table, 9, 1, 1, 0),
        (8 + user, Descriptor, user, slot, 2, 0),
        (9 + user, Descriptor, user, slot, 2, 1),
        (10 + user, Constants, user + 2, slot + 1, 2, 0),
        (12 + user, ResourceHeap, user + 4, 0, 1, 0),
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
    if res.params.len() != 5 || raw != high || res.scalar.len() != 4 {
        return None;
    }
    let [geometry, object, view] = offsets.map(|x| x as u32);
    let (first, second) = if variant.affine() {
        (view, object)
    } else {
        (object, view)
    };
    let direct = |param, offset| Address {
        param,
        offset,
        dynamic: None,
    };
    let transform = 6 + variant.extra();
    if res.scalar
        != [
            (geometry_site, direct(table, geometry)),
            (
                (2, 4),
                Address {
                    param: heap,
                    offset: 0,
                    dynamic: Some(p.blocks[2].insts[2].write(S(variant.heap_offset()))?),
                },
            ),
            ((transform, 0), direct(table, first)),
            ((transform, 1), direct(table, second)),
        ]
    {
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
    let cascade = variant == Variant::Cascade;
    accesses.extend([
        ((4, if cascade { 4 } else { 5 }), built.clone()),
        ((4, if cascade { 6 } else { 10 }), built.clone()),
        ((4, 13), loaded(geometry_site)),
        ((4, 25), built.clone()),
    ]);
    if cascade {
        accesses.extend([6, 7, 8, 10, 11].map(|b| ((b, 0), built.clone())));
    } else {
        accesses.push(((4, 26), built));
    }
    if variant.affine() {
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
    for (root, kind, user, slot, offset, stride) in [
        (Table, Srv, 9, 1, geometry, 1),
        (Table, Srv, 9, 1, object, 64),
        (Table, Cbv, 9, 1, view, 0),
        (Descriptor, Srv, user, slot, 0, 1),
        (Constants, Cbv, user + 2, slot + 1, 0, 0),
    ] {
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
            || range.sgprs != if root == Table { 1 } else { 2 }
        {
            return None;
        }
    }
    Some(())
}

/// Four records: header (group width, root SRV and constants user dwords),
/// then descriptor loads in program order. Header displacement 0 means
/// meshlet/object/view; 1 means affine meshlet/view/object. The view starts
/// 352 bytes into its buffer. The original CFG still gates both matrices.
/// mesh_cascade requires no parameter consumers AND bounds for both
/// attribute reads per active remap, even when those reads are elided.
pub(super) fn export(n: &NativeProgram, p: &Program, st: &Structured) -> Option<Vec<Record>> {
    let StageIo::Ms(ms) = &n.io else { return None };
    if n.stage != HwStage::Ms
        || !n.wave64
        || !p.wave64
        || p.thread_counts
        || n.used.len() != 5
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
        (16, 205) => Variant::Projective,
        (9, 204) => Variant::Affine,
        (9, 202) => Variant::CompactAffine,
        (15, 230) => Variant::Cascade,
        _ => return None,
    };
    if p.blocks.len() != 17 + variant.extra() {
        return None;
    }
    if variant == Variant::Cascade {
        use winmac_shader::native::{Usage, VsOutput};
        if ms.outputs
            != [0, 1].map(|param| VsOutput {
                usage: Usage::Generic,
                row: param + 1,
                param,
                fp16: false,
                pack2: false,
            })
        {
            return None;
        }
    } else if !ms.outputs.is_empty() {
        return None;
    }
    let transform = 6 + variant.extra();
    let offset = |b: usize, i: usize| match p.blocks[b].insts.get(i)?.fields {
        Fields::Smem { offset, .. } if offset >= 0 && offset % 32 == 0 => Some(offset),
        _ => None,
    };
    let meshlet_index = variant.meshlet_site();
    let offsets = [
        offset(0, meshlet_index)?,
        offset(transform, 0)?,
        offset(transform, 1)?,
    ];
    if offsets[0] == offsets[1] || offsets[0] == offsets[2] || offsets[1] == offsets[2] {
        return None;
    }
    let mut semantic = offsets;
    if variant.affine() {
        semantic.swap(1, 2);
    }
    code(p, variant, semantic)?;
    flow(p, st, variant)?;
    outputs(n, p, variant)?;
    provenance(n, p, st, semantic, variant)?;
    let mut header = Record::new(if variant == Variant::Cascade {
        "mesh_cascade"
    } else {
        "mesh_position"
    })?;
    header.width = 128;
    header.table = variant.raw_user().into();
    header.offset = header.table + 2;
    header.displacement = u32::from(variant.affine());
    let mut out = vec![header];
    let meshlets = (0, meshlet_index, variant.meshlet_base(), 1, 0);
    let object = (
        transform,
        usize::from(variant.affine()),
        variant.object_base(),
        64,
        0,
    );
    let view = (transform, usize::from(!variant.affine()), 0, 0, 352);
    let descriptors = if variant.affine() {
        [meshlets, view, object]
    } else {
        [meshlets, object, view]
    };
    for ((b, i, base, stride, displacement), offset) in descriptors.into_iter().zip(offsets) {
        let inst = &p.blocks[b].insts[i];
        let mut r = Record::new(inst.name())?;
        r.block = b as u32;
        r.index = i as u32;
        r.width = 4;
        r.table = 9;
        r.offset = offset as u32;
        r.stride = stride;
        r.displacement = displacement;
        for (j, id) in r.dst.iter_mut().enumerate() {
            *id = inst.write(S(base + j as u8))?.0;
        }
        out.push(r);
    }
    Some(out)
}
