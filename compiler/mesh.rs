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
}
impl Variant {
    fn affine(self) -> bool {
        self != Self::Projective
    }
    fn compact(self) -> bool {
        self == Self::CompactAffine
    }
    fn raw_user(self) -> u8 {
        if self.compact() { 10 } else { 11 }
    }
    fn meshlet_site(self) -> usize {
        if self.compact() { 4 } else { 7 }
    }
    fn meshlet_base(self) -> u8 {
        match self {
            Self::Projective => 32,
            Self::Affine => 16,
            Self::CompactAffine => 24,
        }
    }
    fn object_base(self) -> u8 {
        match self {
            Self::Projective => 4,
            Self::Affine => 20,
            Self::CompactAffine => 16,
        }
    }
    fn heap_offset(self) -> u8 {
        if self.compact() { 4 } else { 6 }
    }
}

// A block must have exactly the indicated instructions. Fields equality
// includes operand widths, modifiers, SDWA, cache flags and branch immediates.
fn code(p: &Program, variant: Variant, [geometry, object, view]: [i32; 3]) -> Option<()> {
    let block = |index: usize, ops: &[(&str, Fields)]| {
        let insts = &p.blocks[index].insts;
        (insts.len() == ops.len()
            && insts
                .iter()
                .zip(ops)
                .all(|(i, (op, fields))| i.name() == *op && &i.fields == fields))
        .then_some(())
    };
    let exec = pair(126);
    let vcc = pair(106);
    let table = pair(10);
    let meshlets = scalar(variant.meshlet_base(), 4);
    let vertices = scalar(0, 4);
    let saved = match variant {
        Variant::Projective => 36,
        Variant::Affine => 24,
        Variant::CompactAffine => 20,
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
    if variant.compact() {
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
    block(
        1,
        &[
            ("s_buffer_load_dword", load(s(4), meshlets, 0)),
            ("s_and_b32", sop(s(4), &[s(4), lit(0x1ffff)])),
            ("s_cmp_gt_u32", cmp(s(4), s(12))),
            ("s_cselect_b32", sop(s(4), &[s(12), k(0)])),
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
            ("s_lshr_b32", sop(s(8), &[flags, k(6)])),
            (
                "s_load_dwordx4",
                indirect(scalar(4, 4), pair(heap_base), variant.heap_offset()),
            ),
            ("s_and_b32", sop(s(8), &[s(8), lit(0x1ffff0)])),
            ("s_add_i32", sop(s(8), &[s(8), s(12)])),
            ("v_mov_b32", valu(v(1), &[s(8)])),
            ("buffer_load_format_x", buffer(1, 1, 1, 4, true)),
            ("v_readfirstlane_b32", valu(s(4), &[v(1)])),
            ("s_and_b32", sop(s(4), &[s(4), lit(65535)])),
        ],
    )?;
    // Header at 12 + 16 * meshlet. Bits 0..6 and 7..13 are counts
    // minus one. Bits 14 and 15 extend the two stream offsets.
    block(
        3,
        &[
            ("s_lshl_b32", sop(s(6), &[s(4), k(4)])),
            ("s_buffer_load_dwordx2", load(pair(4), meshlets, 0)),
            ("s_or_b32", sop(s(6), &[s(6), k(12)])),
            ("s_mov_b64", sop(pair(saved), &[exec])),
            ("s_buffer_load_dwordx2", indirect(pair(6), meshlets, 6)),
            ("s_lshl_b32", sop(s(8), &[s(4), k(4)])),
            ("s_mov_b32", sop(s(4), &[lit(1 << 16)])),
            ("s_and_b32", sop(s(8), &[s(8), lit(0x1ffff0)])),
            ("s_and_b32", sop(vertex_count, &[s(6), lit(127)])),
            ("s_lshl_b32", sop(s(9), &[s(6), k(1)])),
            ("s_bfe_u32", sop(triangle_count, &[s(6), lit(0x70007)])),
            ("s_lshr_b32", sop(s(triangles + 1), &[s(7), k(16)])),
            ("s_add_i32", sop(vertex_count, &[vertex_count, k(1)])),
            ("s_and_b32", sop(s(triangles + 2), &[s(9), s(4)])),
            ("s_or_b32", sop(stream_base, &[s(8), k(12)])),
            ("v_cmpx_gt_u32", valu(exec, &[vertex_count, lane])),
            (
                "s_cbranch_execz",
                control(if variant.affine() { 113 } else { 110 }),
            ),
        ],
    )?;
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
    let transforms = if variant.affine() {
        affine_transform(variant.object_base(), object, view)
    } else {
        projective_transform(object, view)
    };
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
                buffer(5, 1, 5, variant.meshlet_base(), false),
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
            ("s_cbranch_execz", control(2)),
        ],
    )?;
    block(15, &[("exp", exp(12, [1, 2, 3, 4].map(|i| Some(v(i)))))])?;
    block(16, &[("s_endpgm", control(0))])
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
fn affine_transform(base: u8, object: i32, view: i32) -> Vec<(&'static str, Fields)> {
    let descriptor = scalar(base, 4);
    let mut ops = vec![
        ("s_load_dwordx4", load(scalar(0, 4), pair(10), view)),
        ("s_load_dwordx4", load(descriptor, pair(10), object)),
    ];
    for (dst, offset) in [(4, 0), (8, 16), (12, 32), (base, 48)] {
        ops.push((
            "s_buffer_load_dwordx4",
            load(scalar(dst, 4), descriptor, offset),
        ));
    }
    let accum = [4, 7, 3];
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
    let exits = [
        branch(2, 1),
        Jump(3),
        Jump(3),
        branch(7, 4),
        branch(6, 5),
        Jump(6),
        Jump(7),
        branch(9, 8),
        Jump(9),
        branch(12, 10),
        branch(12, 11),
        Jump(12),
        branch(14, 13),
        Jump(14),
        branch(16, 15),
        Jump(16),
        End,
    ];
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
    let invalid = Atom::Uniform(write(9, 16, Reg::Scc)?);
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
                let expected = match b {
                    0 => (
                        Atom::Uniform(write(0, if variant.compact() { 14 } else { 16 }, Reg::Scc)?),
                        yes,
                        no,
                    ),
                    3 | 7 | 9 => {
                        let i = p.blocks[b].insts.len() - 2;
                        (Atom::Lane(write(b, i, S(126))?), yes, no)
                    }
                    4 => (Atom::Uniform(write(4, 20, Reg::Scc)?), no, yes),
                    10 => (invalid, yes, no),
                    // Skip the export on invalid counts OR lane >= count.
                    12 | 14 => {
                        let i = if b == 12 { 2 } else { 1 };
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

fn outputs(n: &NativeProgram, p: &Program) -> Option<()> {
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
    let position = [1, 2, 3, 4].map(|r| p.blocks[15].insts[0].read(V(r)));
    (position.iter().all(Option::is_some)
        && io.exports
            == [
                export((11, 2), Position(0), [None; 4]),
                primitive(11, 1, 3, 6)?,
                primitive(13, 8, 9, 5)?,
                export((15, 0), Position(0), position),
            ])
    .then_some(())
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
            ((6, 0), direct(table, first)),
            ((6, 1), direct(table, second)),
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
        ((4, 5), built.clone()),
        ((4, 10), built.clone()),
        ((4, 13), loaded(geometry_site)),
        ((4, 25), built.clone()),
        ((4, 26), built),
    ];
    if variant.affine() {
        accesses.extend((2..=5).map(|i| ((6, i), loaded((6, 1)))));
        accesses.push(((6, 15), loaded((6, 0))));
    } else {
        accesses.extend([((6, 2), loaded((6, 0))), ((6, 3), loaded((6, 1)))]);
    }
    accesses.push(((8, 2), loaded(geometry_site)));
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
pub(super) fn export(n: &NativeProgram, p: &Program, st: &Structured) -> Option<Vec<Record>> {
    let StageIo::Ms(ms) = &n.io else { return None };
    if n.stage != HwStage::Ms
        || !n.wave64
        || !p.wave64
        || p.thread_counts
        || !matches!(n.vgprs, 9 | 16)
        || n.used.len() != 5
        || !ms.outputs.is_empty()
        || ms.clip_cntl != 0
        || ms.threads != 128
        || ms.max_vertices != 128
        || ms.max_primitives != 128
        || ms.topology != 2
        || ms.lds_bytes != 0
        || p.blocks.len() != 17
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
        _ => return None,
    };
    let offset = |b: usize, i: usize| match p.blocks[b].insts.get(i)?.fields {
        Fields::Smem { offset, .. } if offset >= 0 && offset % 32 == 0 => Some(offset),
        _ => None,
    };
    let meshlet_index = variant.meshlet_site();
    let offsets = [offset(0, meshlet_index)?, offset(6, 0)?, offset(6, 1)?];
    if offsets[0] == offsets[1] || offsets[0] == offsets[2] || offsets[1] == offsets[2] {
        return None;
    }
    let mut semantic = offsets;
    if variant.affine() {
        semantic.swap(1, 2);
    }
    code(p, variant, semantic)?;
    flow(p, st, variant)?;
    outputs(n, p)?;
    provenance(n, p, st, semantic, variant)?;
    let mut header = Record::new("mesh_position")?;
    header.width = 128;
    header.table = variant.raw_user().into();
    header.offset = header.table + 2;
    header.displacement = u32::from(variant.affine());
    let mut out = vec![header];
    let meshlets = (0, meshlet_index, variant.meshlet_base(), 1, 0);
    let object = (
        6,
        usize::from(variant.affine()),
        variant.object_base(),
        64,
        0,
    );
    let view = (6, usize::from(!variant.affine()), 0, 0, 352);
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
