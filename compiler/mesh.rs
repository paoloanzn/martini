//! Position-only meshlets. Prove the decoded program, not a particular
//! register table layout. This is a candidate: the direct path requires
//! frozen user dword 13 bit 28 clear and validated geometry spans at launch.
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

// A block must have exactly the indicated instructions. Fields equality
// includes operand widths, modifiers, SDWA, cache flags and branch immediates.
fn code(p: &Program, [geometry, object, view]: [i32; 3]) -> Option<()> {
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
    let meshlets = scalar(32, 4);
    let vertices = scalar(0, 4);
    let vertex_count = s(38);
    let triangle_count = s(40);
    let lane = v(0);
    // Two Wave64 waves. v5 is the group base, s3[27:24] the wave index.
    // Preserve the root SRV pointer and build its raw-buffer descriptor.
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
            ("s_and_b32", sop(s(3), &[s(21), lit(1 << 28)])),
            ("s_cmp_eq_u32", cmp(s(3), k(0))),
            ("s_mov_b32", sop(s(3), &[lit(285298604)])),
            ("s_cbranch_scc0", control(9)),
        ],
    )?;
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
    block(
        2,
        &[
            ("s_and_b32", sop(s(6), &[s(21), lit(1023)])),
            ("s_mov_b32", sop(s(5), &[k(0)])),
            ("s_lshl_b32", sop(s(6), &[s(6), k(5)])),
            ("s_lshr_b32", sop(s(8), &[s(21), k(6)])),
            ("s_load_dwordx4", indirect(scalar(4, 4), pair(4), 6)),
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
            ("s_mov_b64", sop(pair(36), &[exec])),
            ("s_buffer_load_dwordx2", indirect(pair(6), meshlets, 6)),
            ("s_lshl_b32", sop(s(8), &[s(4), k(4)])),
            ("s_mov_b32", sop(s(4), &[lit(1 << 16)])),
            ("s_and_b32", sop(s(8), &[s(8), lit(0x1ffff0)])),
            ("s_and_b32", sop(vertex_count, &[s(6), lit(127)])),
            ("s_lshl_b32", sop(s(9), &[s(6), k(1)])),
            ("s_bfe_u32", sop(triangle_count, &[s(6), lit(0x70007)])),
            ("s_lshr_b32", sop(s(41), &[s(7), k(16)])),
            ("s_add_i32", sop(vertex_count, &[vertex_count, k(1)])),
            ("s_and_b32", sop(s(42), &[s(9), s(4)])),
            ("s_or_b32", sop(s(39), &[s(8), k(12)])),
            ("v_cmpx_gt_u32", valu(exec, &[vertex_count, lane])),
            ("s_cbranch_execz", control(110)),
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
            ("s_add_i32", sop(s(4), &[s(4), s(39)])),
            ("s_add_i32", sop(s(4), &[s(4), s(5)])),
            ("v_lshl_add_u32", valu(v(1), &[lane, k(1), s(4)])),
            ("s_buffer_load_dwordx4", load(scalar(4, 4), vertices, 96)),
            ("v_and_b32", valu(v(2), &[lit(0x7ffffffc), v(1)])),
            ("v_lshrrev_b32", valu(v(1), &[k(1), v(1)])),
            ("buffer_load_dword", buffer(2, 1, 2, 32, false)),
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
    block(6, &transforms)?;
    block(
        7,
        &[
            ("s_mov_b64", sop(exec, &[pair(36)])),
            ("s_add_i32", sop(triangle_count, &[triangle_count, k(1)])),
            ("s_or_b32", sop(s(2), &[s(42), s(41)])),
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
            ("v_lshl_add_u32", valu(v(5), &[v(5), k(2), s(39)])),
            ("buffer_load_dword", buffer(5, 1, 5, 32, false)),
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
                    dst: Some(s(14)),
                    src: vec![],
                    imm: Some(128),
                },
            ),
            ("s_cselect_b64", sop(pair(0), &[exec, k(0)])),
            ("s_cmp_eq_u32", cmp(triangle_count, k(0))),
            ("s_cselect_b64", sop(pair(2), &[exec, k(0)])),
            ("s_cmp_lt_u32", cmp(s(14), vertex_count)),
            ("s_cselect_b64", sop(pair(4), &[exec, k(0)])),
            ("s_cmp_lt_u32", cmp(s(14), triangle_count)),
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

fn flow(p: &Program, st: &Structured) -> Option<()> {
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
    if !st.discards.is_empty() || st.guards.iter().flatten().any(Option::is_some) {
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
                    0 => (Atom::Uniform(write(0, 16, Reg::Scc)?), yes, no),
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
fn provenance(n: &NativeProgram, p: &Program, st: &Structured, offsets: [i32; 3]) -> Option<()> {
    use ResourceType::{Cbv, Srv};
    use RootType::{Constants, Descriptor, ResourceHeap, Table};
    let res = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
    let mut params = [0; 5];
    for (i, (reg, kind, user, slot, size, word)) in [
        (17, Table, 9, 1, 1, 0),
        (19, Descriptor, 11, 3, 2, 0),
        (20, Descriptor, 11, 3, 2, 1),
        (21, Constants, 13, 4, 2, 0),
        (23, ResourceHeap, 15, 0, 1, 0),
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
    if res.params.len() != 5 || raw != high || res.scalar.len() != 4 || res.descriptors.len() != 12
    {
        return None;
    }
    let [geometry, object, view] = offsets.map(|x| x as u32);
    let direct = |param, offset| Address {
        param,
        offset,
        dynamic: None,
    };
    if res.scalar
        != [
            ((0, 7), direct(table, geometry)),
            (
                (2, 4),
                Address {
                    param: heap,
                    offset: 0,
                    dynamic: Some(p.blocks[2].insts[2].write(S(6))?),
                },
            ),
            ((6, 0), direct(table, object)),
            ((6, 1), direct(table, view)),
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
    for (desc, (site, source)) in res.descriptors.iter().zip([
        ((1, 0), loaded((0, 7))),
        ((2, 8), loaded((2, 4))),
        ((3, 1), loaded((0, 7))),
        ((3, 4), loaded((0, 7))),
        ((4, 5), built.clone()),
        ((4, 10), built.clone()),
        ((4, 13), loaded((0, 7))),
        ((4, 25), built.clone()),
        ((4, 26), built),
        ((6, 2), loaded((6, 0))),
        ((6, 3), loaded((6, 1))),
        ((8, 2), loaded((0, 7))),
    ]) {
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
        (Descriptor, Srv, 11, 3, 0, 1),
        (Constants, Cbv, 13, 4, 0, 0),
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
/// then meshlet, object and view descriptor loads. The view matrix starts
/// 352 bytes into its buffer. The original CFG still gates both matrices.
pub(super) fn export(n: &NativeProgram, p: &Program, st: &Structured) -> Option<Vec<Record>> {
    let StageIo::Ms(ms) = &n.io else { return None };
    if n.stage != HwStage::Ms
        || !n.wave64
        || n.vgprs != 16
        || n.used.len() != 5
        || !ms.outputs.is_empty()
        || ms.clip_cntl != 0
        || ms.threads != 128
        || ms.max_vertices != 128
        || ms.max_primitives != 128
        || ms.topology != 2
        || ms.lds_bytes != 0
        || p.blocks.len() != 17
        || p.blocks.iter().map(|b| b.insts.len()).sum::<usize>() != 205
    {
        return None;
    }
    let offset = |b: usize, i: usize| match p.blocks[b].insts.get(i)?.fields {
        Fields::Smem { offset, .. } if offset >= 0 && offset % 32 == 0 => Some(offset),
        _ => None,
    };
    let offsets = [offset(0, 7)?, offset(6, 0)?, offset(6, 1)?];
    if offsets[0] == offsets[1] || offsets[0] == offsets[2] || offsets[1] == offsets[2] {
        return None;
    }
    code(p, offsets)?;
    flow(p, st)?;
    outputs(n, p)?;
    provenance(n, p, st, offsets)?;
    let mut header = Record::new("mesh_position")?;
    header.width = 128;
    header.table = 11;
    header.offset = 13;
    let mut out = vec![header];
    for ((b, i, base, stride, displacement), offset) in
        [(0, 7, 32, 1, 0), (6, 0, 4, 64, 0), (6, 1, 0, 0, 352)]
            .into_iter()
            .zip(offsets)
    {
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
