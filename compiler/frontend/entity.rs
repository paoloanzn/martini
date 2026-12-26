//! Conditional EntityMask MRT pair, NOT an unconditional color or a pass skip.
//! Header entity_mask: width=2, packed_xy=original Generic row 1 mask. Eleven
//! live SRV reads in site order and two exp records. Buffer src[0] is the
//! dynamic byte offset SSA (if present); image src[0..2] are XY. Descriptor
//! provenance for all eight image words remains in the graph.
//!
//! entity_direct: same record format, packed_xy=0, BA read first. No UV,
//! WQM, flags, zero-depth or zero-alpha requirement. Keep the same view,
//! index, record, mask and raster guarantees below for covered pixels only,
//! with finite Z and finite depth R. Preserve prior attachments on discard.
//! * At truncated position XY, same = (ID == (uint(255*A)<<8 | uint(255*B)))
//!   from T8+1856. Discard if (same && flags bit 0), otherwise read +1760 R
//!   and discard if R[6] != 0 and that channel is positive.
//! * For survivors, behind = !same && position.z < T8+1792 R. Discard if
//!   behind && R[6] == 0. Otherwise a = behind ? SCALE * float(R[6]) : 0.
//! * Emit ((SCALE * (1-a)) * float(byte)) * float(bitsEqual) in that order
//!   for the same six output bytes. Round each step separately to binary32,
//!   including BA multiplication before truncation. SCALE = bits 0x3b808081.
//!
//! entity_mask sufficient contract (offsets in bytes, all words little endian):
//! * Verify exact immutable, resident, bounded nonaliasing original views,
//!   no feedback or observers. T9 ID at +20 and flags at +108 from the two
//!   recorded descriptors. Require flags & 3 == 2. At T8+1408 read word at
//!   48*ID+12 without wrap. Its upper 16 bits select a 32-byte T8+288 record
//!   R. Require R[6] == 0. Check the original x2 and +16 reads, not just RGB.
//! * Certify the original UV producer, finite position XY (nonnegative, safe
//!   u32 truncation), Z in [0,1], including all WQM helpers. T8+1856 BA must
//!   be finite UNORM, +1760 R finite, +1792 R zero at all those coordinates.
//!   These are integer-coordinate 2D reads, not filtered samples. Include
//!   quad edges in bounds. No UV sample or heap lookup on this path.
//! * T8+736 words at +900,+904 are positive W,H. At (min(x,W-1),
//!   min(y>>4,H-1)) compare bit (y&15) of the uint R values from
//!   T8+1472 and T8+1888. Unequal bits write zero to both targets.
//! * Preserve original rasterization and coverage. Sufficient: single sample,
//!   no capture/query, depth/stencil, blending or alpha overrides; distinct
//!   RGBA32Float/RG32Float targets, full writes. Emit R[16..20], R[0..2]
//!   respectively, each byte converted to float then multiplied by the exact
//!   binary32 0x3b808081 (NOT division). No claim if any guard fails.
use super::*;
use Operand::{Const, Literal};
use pixel_ops::{Definitions, check, load, s, sop, v, valu};
use winmac_shader::NativeProgram;
use winmac_shader::ir::Program;
use winmac_shader::native::Usage;
use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

type Op = (&'static str, Fields);
fn r(code: u8) -> Operand {
    s(code, 1)
}
fn desc(dst: u8, table: u8, offset: i32) -> Op {
    ("s_load_dwordx4", load(s(dst, 4), s(table, 2), offset))
}
fn texture(dst: u8, offset: i32) -> Op {
    ("s_load_dwordx8", load(s(dst, 8), s(8, 2), offset))
}
fn indexed(dst: u8, width: u8, base: u8, index: u8) -> Op {
    (
        if width == 1 {
            "s_buffer_load_dword"
        } else {
            "s_buffer_load_dwordx2"
        },
        Fields::Smem {
            data: Some(s(dst, width)),
            base: s(base, 4),
            offset: 0,
            soffset: r(index),
            cache: Default::default(),
        },
    )
}
fn image(dst: u8, xy: u8, base: u8, mask: u8) -> Op {
    (
        "image_load",
        Fields::Image {
            data: Operand::Vector {
                reg: dst,
                dwords: mask.count_ones() as u8,
            },
            addr: vec![Operand::Vector { reg: xy, dwords: 2 }],
            rsrc: s(base, 8),
            sampler: None,
            dmask: mask,
            dim: 1,
            unorm: true,
            r128: false,
            a16: false,
            d16: false,
            tfe: false,
            lwe: false,
            cache: Default::default(),
        },
    )
}
fn cmp(name: &'static str, rhs: Operand) -> Op {
    (
        name,
        Fields::Sop {
            dst: None,
            src: vec![r(0), rhs],
            imm: None,
        },
    )
}
fn mul(dst: u8, a: Operand, b: Operand) -> Op {
    ("v_mul_legacy_f32", valu(v(dst), &[a, b]))
}
fn byte(dst: u8, src: u8, lane: usize) -> Op {
    (
        [
            "v_cvt_f32_ubyte0",
            "v_cvt_f32_ubyte1",
            "v_cvt_f32_ubyte2",
            "v_cvt_f32_ubyte3",
        ][lane],
        valu(v(dst), &[r(src)]),
    )
}
fn color(target: u8, regs: &[u8]) -> Op {
    let mut src = [None; 4];
    for (dst, &reg) in src.iter_mut().zip(regs) {
        *dst = Some(v(reg));
    }
    (
        "exp",
        Fields::Exp {
            target,
            src,
            compr: false,
            done: target == 1,
            vm: target == 1,
        },
    )
}
const ZERO: Operand = Const(128);
const ONE: Operand = Const(242);
const ALL: Operand = Const(193);
const SCALE: Operand = Literal(0x3b80_8081);

// Follow the selected incoming edge, including the saved and live EXEC pairs.
// A substituted alpha or stale mask from the unselected path is not a proof.
fn join(
    p: &Program,
    b: usize,
    from: usize,
    regs: &[Reg],
    mut defs: Definitions,
) -> Option<Definitions> {
    let block = &p.blocks[b];
    let edge = block.preds.iter().position(|&pred| pred == from)?;
    if block.phis.len() != regs.len() {
        return None;
    }
    for (phi, &reg) in block.phis.iter().zip(regs) {
        if phi.reg != reg
            || phi.args.len() != block.preds.len()
            || defs.insert(reg, phi.value)? != phi.args[edge]
        {
            return None;
        }
    }
    Some(defs)
}

fn branch(
    p: &Program,
    st: &Structured,
    block: usize,
    taken: usize,
    not_taken: usize,
) -> Option<Bool> {
    let LaneExit::Branch {
        when,
        taken: t,
        not_taken: f,
    } = st.exits[block]
    else {
        return None;
    };
    (p.blocks[block].exit == (Exit::Branch { taken, not_taken }) && (t, f) == (taken, not_taken))
        .then_some(when)
}

fn path(p: &Program, st: &Structured, id: i32, flags: i32) -> Option<()> {
    let b = &p.blocks;
    if b.len() != 13
        || !b[0].preds.is_empty()
        || !b[0].phis.is_empty()
        || st.guards.iter().flatten().any(Option::is_some)
        || st.reach[0] != Bool::TRUE
    {
        return None;
    }
    let alpha = branch(p, st, 0, 3, 1)?;
    let skip = branch(p, st, 3, 5, 4)?;
    let empty = branch(p, st, 5, 12, 6)?;
    let survive = branch(p, st, 6, 11, 7)?;
    if empty != Bool::FALSE
        || b[3].preds != [0, 2]
        || b[4].preds != [3]
        || b[4].exit != Exit::Jump(5)
        || st.exits[4] != LaneExit::Jump(5)
        || b[5].preds != [3, 4]
        || b[6].preds != [5]
        || b[11].preds != [6, 10]
        || b[11].exit != Exit::End
        || st.exits[11] != LaneExit::End
    {
        return None;
    }
    let exec = s(126, 2);
    let live = s(10, 2);
    let pair = s(0, 2);
    let vcc = s(106, 2);
    let mov = |d, src| ("s_mov_b32", sop(r(d), &[src]));
    let interp = |phase, chan| Fields::Vintrp {
        dst: v(6 + chan),
        src: v(phase),
        attr: Operand::Attr {
            index: 0,
            chan,
            high: false,
        },
    };
    let table = match b[0].insts.get(2)?.writes.first()?.0 {
        Reg::S(t @ (12 | 18)) => t,
        _ => return None,
    };
    // flags bit 1 skips the complete sampled-alpha arm. V5 remains 1.
    let defs = check(
        &b[0].insts,
        &[
            ("s_mov_b64", sop(live, &[exec])),
            ("s_wqm_b64", sop(exec, &[exec])),
            mov(table, r(9)),
            mov(table + 1, ZERO),
            mov(9, ZERO),
            desc(4, table, id),
            desc(0, 8, 1408),
            desc(20, table, flags),
            mov(124, r(17)),
            ("v_mov_b32", valu(v(5), &[ONE])),
            ("v_interp_p1_f32", interp(0, 0)),
            ("v_interp_p1_f32", interp(0, 1)),
            mov(if table == 12 { 18 } else { 12 }, r(15)),
            ("v_interp_p2_f32", interp(1, 0)),
            ("v_interp_p2_f32", interp(1, 1)),
            ("s_buffer_load_dword", load(r(48), s(4, 4), 20)),
            ("s_buffer_load_dword", load(r(46), s(20, 4), 108)),
            ("s_mul_i32", sop(r(4), &[r(48), Const(176)])),
            ("s_or_b32", sop(r(4), &[r(4), Const(140)])),
            indexed(44, 1, 0, 4),
            ("s_and_b32", sop(r(0), &[r(46), Const(130)])),
            cmp("s_cmp_lg_u32", ZERO),
            ("s_cbranch_scc1", Fields::Sopp { imm: 30 }),
        ],
        p.inputs.iter().copied().collect(),
    )?;
    let gate = Atom::Uniform(b[0].insts[21].write(Reg::Scc)?);
    if st.bools.node(alpha)? != (gate, Bool::FALSE, Bool::TRUE)
        || st.bools.node(st.reach[1])? != (gate, Bool::TRUE, Bool::FALSE)
    {
        return None;
    }
    let defs = join(
        p,
        3,
        0,
        &[Reg::S(10), Reg::S(11), Reg::S(126), Reg::S(127), Reg::V(5)],
        defs,
    )?;
    // Bit 0 clear makes the matching-ID exclusion mask empty, irrespective
    // of the reconstructed BA value. All WQM lanes execute block 4.
    let defs = check(
        &b[3].insts,
        &[
            texture(0, 1856),
            ("v_cvt_u32_f32", valu(v(8), &[v(3)])),
            ("v_cvt_u32_f32", valu(v(7), &[v(2)])),
            texture(12, 1888),
            texture(20, 1472),
            texture(28, 1792),
            desc(36, 8, 288),
            desc(40, 8, 736),
            ("s_lshr_b32", sop(r(44), &[r(44), Const(144)])),
            ("v_mov_b32", valu(v(6), &[ALL])),
            ("s_lshl_b32", sop(r(49), &[r(44), Const(133)])),
            image(2, 7, 0, 12),
            ("s_and_b32", sop(r(0), &[Const(129), r(46)])),
            cmp("s_cmp_eq_u32", Const(129)),
            ("s_cselect_b64", sop(pair, &[exec, ZERO])),
            indexed(44, 2, 36, 49),
            mul(2, Literal(255f32.to_bits()), v(2)),
            mul(3, Literal(255f32.to_bits()), v(3)),
            ("v_cvt_u32_f32", valu(v(2), &[v(2)])),
            ("v_cvt_u32_f32", valu(v(3), &[v(3)])),
            ("v_lshl_or_b32", valu(v(3), &[v(3), Const(136), v(2)])),
            byte(2, 45, 2),
            ("v_cmp_eq_u32", valu(vcc, &[r(48), v(3)])),
            mul(2, SCALE, v(2)),
            ("s_and_b64", sop(pair, &[pair, vcc])),
            ("s_xor_b64", sop(pair, &[pair, ALL])),
            ("s_and_saveexec_b64", sop(s(46, 2), &[pair])),
            ("s_cbranch_execz", Fields::Sopp { imm: 12 }),
        ],
        defs,
    )?;
    let enabled = Atom::Uniform(b[3].insts[13].write(Reg::Scc)?);
    let (a, Bool::FALSE, equal) = st.bools.node(skip)? else {
        return None;
    };
    if a != enabled
        || st.bools.node(equal)?
            != (
                Atom::Lane(b[3].insts[22].write(Reg::S(106))?),
                Bool::FALSE,
                Bool::TRUE,
            )
    {
        return None;
    }
    // R[6] == 0 forces the first comparison false. The select produces 0,
    // not the -1 sentinel, so the real discard leaves the saved mask intact.
    let defs = check(
        &b[4].insts,
        &[
            texture(0, 1760),
            ("v_cmp_lt_f32", valu(vcc, &[ZERO, v(2)])),
            image(6, 7, 0, 1),
            ("v_cmp_lt_f32", valu(pair, &[ZERO, v(6)])),
            ("s_and_b64", sop(pair, &[vcc, pair])),
            ("v_cndmask_b32", valu(v(6), &[ZERO, ALL, pair])),
        ],
        join(p, 4, 3, &[], defs)?,
    )?;
    let defs = check(
        &b[5].insts,
        &[
            ("s_mov_b64", sop(exec, &[s(46, 2)])),
            ("s_mov_b64", sop(pair, &[exec])),
            ("v_cmpx_eq_u32", valu(exec, &[ALL, v(6)])),
            ("s_andn2_b64", sop(live, &[live, exec])),
            ("s_cbranch_scc0", Fields::Sopp { imm: 86 }),
        ],
        join(p, 5, 4, &[Reg::V(6)], defs)?,
    )?;
    if st.bools.node(*st.discards.get(&(5, 3))?)?
        != (
            Atom::Lane(b[5].insts[2].write(Reg::S(126))?),
            Bool::FALSE,
            Bool::TRUE,
        )
    {
        return None;
    }
    // With nonnegative Z and depth zero, no lane (even a helper) enters 7.
    // SAVEEXEC preserves the complete WQM mask in s0:1, and v3 remains +0.
    let defs = check(
        &b[6].insts,
        &[
            ("s_wqm_b64", sop(s(2, 2), &[live])),
            ("s_and_b64", sop(exec, &[pair, s(2, 2)])),
            image(6, 7, 28, 1),
            ("v_cmp_ne_u32", valu(vcc, &[r(48), v(3)])),
            ("v_mov_b32", valu(v(3), &[ZERO])),
            ("v_cmp_lt_f32", valu(pair, &[v(4), v(6)])),
            ("s_and_b64", sop(pair, &[vcc, pair])),
            ("s_and_saveexec_b64", sop(pair, &[pair])),
            ("s_cbranch_execz", Fields::Sopp { imm: 8 }),
        ],
        join(p, 6, 5, &[], defs)?,
    )?;
    let (a, Bool::TRUE, depth) = st.bools.node(survive)? else {
        return None;
    };
    if a != Atom::Lane(b[6].insts[3].write(Reg::S(106))?)
        || st.bools.node(depth)?
            != (
                Atom::Lane(b[6].insts[5].write(Reg::S(0))?),
                Bool::TRUE,
                Bool::FALSE,
            )
    {
        return None;
    }
    let defs = join(p, 11, 6, &[Reg::S(10), Reg::S(11), Reg::V(3)], defs)?;
    // Intersect with the original live mask before loading the two packed
    // masks. The selected bits control a shared zero-or-one color factor.
    check(
        &b[11].insts,
        &[
            ("s_wqm_b64", sop(s(2, 2), &[live])),
            ("s_and_b64", sop(exec, &[pair, s(2, 2)])),
            ("s_and_b64", sop(exec, &[exec, live])),
            ("s_buffer_load_dwordx2", load(pair, s(40, 4), 900)),
            ("v_lshrrev_b32", valu(v(2), &[Const(132), v(8)])),
            ("s_add_i32", sop(r(49), &[r(49), Const(144)])),
            ("v_and_b32", valu(v(0), &[Const(143), v(8)])),
            indexed(2, 1, 36, 49),
            ("v_lshlrev_b32", valu(v(0), &[v(0), Const(129)])),
            ("s_add_i32", sop(r(0), &[r(0), ALL])),
            ("s_add_i32", sop(r(1), &[r(1), ALL])),
            ("v_min_u32", valu(v(1), &[r(0), v(7)])),
            ("v_min_u32", valu(v(2), &[r(1), v(2)])),
            byte(11, 2, 3),
            image(7, 1, 20, 1),
            image(1, 1, 12, 1),
            ("v_sub_f32", valu(v(2), &[ONE, v(3)])),
            mul(3, SCALE, v(5)),
            byte(5, 44, 0),
            mul(2, v(3), v(2)),
            mul(4, v(2), v(5)),
            byte(5, 2, 0),
            mul(6, v(2), v(11)),
            mul(5, v(2), v(5)),
            ("v_and_b32", valu(v(3), &[v(7), v(0)])),
            ("v_and_b32", valu(v(0), &[v(1), v(0)])),
            byte(1, 44, 1),
            ("v_cmp_ne_u32", valu(vcc, &[ZERO, v(3)])),
            ("v_cmp_ne_u32", valu(pair, &[ZERO, v(0)])),
            byte(0, 2, 1),
            byte(3, 2, 2),
            mul(1, v(2), v(1)),
            ("s_xor_b64", sop(pair, &[vcc, pair])),
            mul(0, v(2), v(0)),
            ("v_cndmask_b32", valu(v(7), &[ONE, ZERO, pair])),
            mul(10, v(2), v(3)),
            mul(11, v(5), v(7)),
            mul(8, v(0), v(7)),
            mul(9, v(10), v(7)),
            mul(6, v(6), v(7)),
            mul(4, v(4), v(7)),
            mul(7, v(1), v(7)),
            color(0, &[11, 8, 9, 6]),
            color(1, &[4, 7]),
            ("s_endpgm", Fields::Sopp { imm: 0 }),
        ],
        defs,
    )?;
    Some(())
}

// Unlike the sampled specialization, both edges of every diamond are live.
// Check both phi inputs and retain only definitions valid on either edge.
fn merge(
    p: &Program,
    b: usize,
    regs: &[Reg],
    a: Definitions,
    z: Definitions,
) -> Option<Definitions> {
    let [first, second] = *p.blocks[b].preds.as_slice() else {
        return None;
    };
    let mut defs = join(p, b, first, regs, a)?;
    let other = join(p, b, second, regs, z)?;
    defs.retain(|reg, value| other.get(reg) == Some(value));
    Some(defs)
}

fn direct(p: &Program, st: &Structured, id: i32) -> Option<()> {
    let b = &p.blocks;
    if b.len() != 10
        || !b[0].phis.is_empty()
        || st.guards.iter().flatten().any(Option::is_some)
        || st.discards.len() != 2
        || st.reach[0] != Bool::TRUE
        || st.reach[8] != Bool::TRUE
        || st.reach[9] != Bool::FALSE
    {
        return None;
    }
    let preds: [&[usize]; 10] = [
        &[],
        &[0],
        &[0, 1],
        &[2],
        &[3],
        &[4],
        &[5],
        &[4, 6],
        &[3, 7],
        &[2, 5],
    ];
    if b.iter().zip(preds).any(|(block, from)| block.preds != from) {
        return None;
    }
    for (i, next) in [(1, 2), (6, 7), (7, 8)] {
        if b[i].exit != Exit::Jump(next) || st.exits[i] != LaneExit::Jump(next) {
            return None;
        }
    }
    for i in [8, 9] {
        if b[i].exit != Exit::End || st.exits[i] != LaneExit::End {
            return None;
        }
    }
    let skip = branch(p, st, 0, 2, 1)?;
    let pass = branch(p, st, 3, 8, 4)?;
    let attenuate = branch(p, st, 4, 7, 5)?;
    if branch(p, st, 2, 9, 3)? != Bool::FALSE || branch(p, st, 5, 9, 6)? != Bool::FALSE {
        return None;
    }
    let exec = s(126, 2);
    let live = s(10, 2);
    let pair = s(0, 2);
    let vcc = s(106, 2);
    let entry = check(
        &b[0].insts,
        &[
            ("s_mov_b32", sop(r(20), &[r(9)])),
            ("s_mov_b32", sop(r(9), &[ZERO])),
            ("v_cvt_u32_f32", valu(v(6), &[v(2)])),
            texture(0, 1856),
            ("v_cvt_u32_f32", valu(v(7), &[v(3)])),
            texture(12, 1888),
            ("s_mov_b32", sop(r(21), &[ZERO])),
            texture(28, 1792),
            ("v_mov_b32", valu(v(5), &[ALL])),
            ("s_mov_b64", sop(live, &[exec])),
            image(2, 6, 0, 12),
            desc(0, 20, id),
            desc(4, 20, 0),
            ("s_buffer_load_dword", load(r(49), s(0, 4), 20)),
            desc(0, 8, 1408),
            ("s_buffer_load_dword", load(r(4), s(4, 4), 108)),
            ("s_mul_i32", sop(r(5), &[r(49), Const(176)])),
            ("s_or_b32", sop(r(5), &[r(5), Const(140)])),
            texture(20, 1472),
            indexed(0, 1, 0, 5),
            desc(36, 8, 288),
            ("s_lshr_b32", sop(r(0), &[r(0), Const(144)])),
            ("s_lshl_b32", sop(r(48), &[r(0), Const(133)])),
            desc(40, 8, 736),
            indexed(44, 2, 36, 48),
            ("s_and_b32", sop(r(0), &[Const(129), r(4)])),
            cmp("s_cmp_eq_u32", Const(129)),
            ("s_cselect_b64", sop(pair, &[exec, ZERO])),
            mul(2, Literal(255f32.to_bits()), v(2)),
            mul(3, Literal(255f32.to_bits()), v(3)),
            ("v_cvt_u32_f32", valu(v(2), &[v(2)])),
            ("v_cvt_u32_f32", valu(v(3), &[v(3)])),
            ("v_lshl_or_b32", valu(v(3), &[v(3), Const(136), v(2)])),
            byte(2, 45, 2),
            ("v_cmp_eq_u32", valu(vcc, &[r(49), v(3)])),
            mul(2, SCALE, v(2)),
            ("s_and_b64", sop(pair, &[pair, vcc])),
            ("s_xor_b64", sop(pair, &[pair, ALL])),
            ("s_and_saveexec_b64", sop(s(46, 2), &[pair])),
            ("s_cbranch_execz", Fields::Sopp { imm: 12 }),
        ],
        p.inputs.iter().copied().collect(),
    )?;
    // Matching IDs with flag bit 0 set keep the -1 sentinel. Other lanes
    // replace it with -1 only if both record alpha and T8+1760 R are positive.
    let (enabled, Bool::FALSE, equal) = st.bools.node(skip)? else {
        return None;
    };
    if enabled != Atom::Uniform(b[0].insts[26].write(Reg::Scc)?)
        || st.bools.node(equal)?
            != (
                Atom::Lane(b[0].insts[34].write(Reg::S(106))?),
                Bool::FALSE,
                Bool::TRUE,
            )
    {
        return None;
    }
    let tested = check(
        &b[1].insts,
        &[
            texture(0, 1760),
            ("v_cmp_lt_f32", valu(vcc, &[ZERO, v(2)])),
            image(5, 6, 0, 1),
            ("v_cmp_lt_f32", valu(pair, &[ZERO, v(5)])),
            ("s_and_b64", sop(pair, &[vcc, pair])),
            ("v_cndmask_b32", valu(v(5), &[ZERO, ALL, pair])),
        ],
        join(p, 1, 0, &[], entry.clone())?,
    )?;
    let first = check(
        &b[2].insts,
        &[
            ("s_mov_b64", sop(exec, &[s(46, 2)])),
            ("s_mov_b64", sop(pair, &[exec])),
            ("v_cmpx_eq_u32", valu(exec, &[ALL, v(5)])),
            ("s_andn2_b64", sop(live, &[live, exec])),
            ("s_cbranch_scc0", Fields::Sopp { imm: 81 }),
        ],
        merge(p, 2, &[Reg::V(5)], entry, tested)?,
    )?;
    if st.bools.node(*st.discards.get(&(2, 3))?)?
        != (
            Atom::Lane(b[2].insts[2].write(Reg::S(126))?),
            Bool::FALSE,
            Bool::TRUE,
        )
    {
        return None;
    }
    let depth = check(
        &b[3].insts,
        &[
            ("s_and_b64", sop(exec, &[pair, live])),
            image(5, 6, 28, 1),
            ("v_cmp_ne_u32", valu(vcc, &[r(49), v(3)])),
            ("v_mov_b32", valu(v(3), &[ZERO])),
            ("v_cmp_lt_f32", valu(pair, &[v(4), v(5)])),
            ("s_and_b64", sop(pair, &[vcc, pair])),
            ("s_and_saveexec_b64", sop(pair, &[pair])),
            ("s_cbranch_execz", Fields::Sopp { imm: 7 }),
        ],
        join(p, 3, 2, &[], first.clone())?,
    )?;
    // Only mismatches with Z < T8+1792 R enter block 4. VCCNZ is wave-wide,
    // but v2 is the same scalar record byte times SCALE in every active lane.
    let test = check(
        &b[4].insts,
        &[
            ("v_cmp_lg_f32", valu(vcc, &[ZERO, v(2)])),
            ("s_and_b64", sop(vcc, &[exec, vcc])),
            ("s_cbranch_vccnz", Fields::Sopp { imm: 3 }),
        ],
        join(p, 4, 3, &[], depth.clone())?,
    )?;
    let (different, Bool::TRUE, not_behind) = st.bools.node(pass)? else {
        return None;
    };
    let behind = Atom::Lane(b[3].insts[4].write(Reg::S(0))?);
    let (mismatch, Bool::FALSE, less) = st.bools.node(*st.discards.get(&(5, 0))?)? else {
        return None;
    };
    if different != Atom::Lane(b[3].insts[2].write(Reg::S(106))?)
        || mismatch != different
        || st.bools.node(not_behind)? != (behind, Bool::TRUE, Bool::FALSE)
        || st.bools.node(less)? != (behind, Bool::FALSE, Bool::TRUE)
        || st.bools.node(attenuate)?
            != (
                Atom::Lane(b[4].insts[0].write(Reg::S(106))?),
                Bool::FALSE,
                Bool::TRUE,
            )
    {
        return None;
    }
    let second = check(
        &b[5].insts,
        &[
            ("s_andn2_b64", sop(live, &[live, exec])),
            ("s_cbranch_scc0", Fields::Sopp { imm: 65 }),
        ],
        join(p, 5, 4, &[], test.clone())?,
    )?;
    let killed = check(
        &b[6].insts,
        &[("s_and_b64", sop(exec, &[exec, live]))],
        join(p, 6, 5, &[], second.clone())?,
    )?;
    let selected = check(
        &b[7].insts,
        &[("v_mov_b32", valu(v(3), &[v(2)]))],
        merge(
            p,
            7,
            &[Reg::S(10), Reg::S(11), Reg::S(126), Reg::S(127)],
            test,
            killed,
        )?,
    )?;
    direct_colors(
        p,
        merge(p, 8, &[Reg::S(10), Reg::S(11), Reg::V(3)], depth, selected)?,
    )?;
    // Both SCC0 exits require an empty live mask. They cannot write color.
    check(
        &b[9].insts,
        &[
            ("s_mov_b64", sop(exec, &[live])),
            (
                "exp",
                Fields::Exp {
                    target: 9,
                    src: [None; 4],
                    compr: false,
                    done: true,
                    vm: true,
                },
            ),
            ("s_endpgm", Fields::Sopp { imm: 0 }),
        ],
        merge(p, 9, &[Reg::S(10), Reg::S(11)], first, second)?,
    )?;
    Some(())
}

fn direct_colors(p: &Program, defs: Definitions) -> Option<()> {
    let pair = s(0, 2);
    let vcc = s(106, 2);
    check(
        &p.blocks[8].insts,
        &[
            ("s_and_b64", sop(s(126, 2), &[pair, s(10, 2)])),
            ("s_buffer_load_dwordx2", load(pair, s(40, 4), 900)),
            ("v_lshrrev_b32", valu(v(2), &[Const(132), v(7)])),
            ("s_add_i32", sop(r(48), &[r(48), Const(144)])),
            ("v_and_b32", valu(v(0), &[Const(143), v(7)])),
            indexed(2, 1, 36, 48),
            ("v_lshlrev_b32", valu(v(0), &[v(0), Const(129)])),
            ("s_add_i32", sop(r(0), &[r(0), ALL])),
            ("s_add_i32", sop(r(1), &[r(1), ALL])),
            ("v_min_u32", valu(v(1), &[r(0), v(6)])),
            ("v_min_u32", valu(v(2), &[r(1), v(2)])),
            byte(5, 2, 0),
            image(11, 1, 20, 1),
            image(1, 1, 12, 1),
            ("v_sub_f32", valu(v(2), &[ONE, v(3)])),
            byte(3, 44, 0),
            mul(2, SCALE, v(2)),
            mul(5, v(2), v(5)),
            mul(10, v(2), v(3)),
            ("v_and_b32", valu(v(4), &[v(11), v(0)])),
            ("v_and_b32", valu(v(0), &[v(1), v(0)])),
            byte(11, 2, 3),
            byte(1, 44, 1),
            ("v_cmp_ne_u32", valu(vcc, &[ZERO, v(4)])),
            ("v_cmp_ne_u32", valu(pair, &[ZERO, v(0)])),
            byte(0, 2, 1),
            byte(4, 2, 2),
            mul(6, v(2), v(11)),
            mul(1, v(2), v(1)),
            ("s_xor_b64", sop(pair, &[vcc, pair])),
            mul(0, v(2), v(0)),
            ("v_cndmask_b32", valu(v(7), &[ONE, ZERO, pair])),
            mul(4, v(2), v(4)),
            mul(5, v(5), v(7)),
            mul(11, v(0), v(7)),
            mul(4, v(4), v(7)),
            mul(6, v(6), v(7)),
            mul(9, v(10), v(7)),
            mul(7, v(1), v(7)),
            color(0, &[5, 11, 4, 6]),
            color(1, &[9, 7]),
            ("s_endpgm", Fields::Sopp { imm: 0 }),
        ],
        defs,
    )?;
    Some(())
}

fn reads(
    n: &NativeProgram,
    p: &Program,
    res: &Resources,
    header: Record,
    sites: [(resource::Site, u8, u32, u32); 11],
) -> Option<Vec<Record>> {
    let mut out = vec![header];
    for (site, table, offset, stride) in sites {
        let i = &p.blocks[site.0].insts[site.1];
        let mut r = Record::new(i.name())?;
        let (words, base) = match &i.fields {
            Fields::Smem {
                base: Operand::Scalar { code, .. },
                soffset,
                offset,
                ..
            } => {
                if *soffset != s(125, 1) {
                    r.src[0] = i.read(reg(*soffset)?)?.0.into();
                }
                r.displacement = *offset as u32;
                (4, *code)
            }
            Fields::Image {
                addr,
                rsrc: Operand::Scalar { code, .. },
                ..
            } => {
                let [Operand::Vector { reg, dwords: 2 }] = addr.as_slice() else {
                    return None;
                };
                for j in 0..2 {
                    r.src[j] = i.read(Reg::V(reg + j as u8))?.0.into();
                }
                (8, *code)
            }
            _ => return None,
        };
        binding(&mut r, n, res, site, ResourceType::Srv, words)?;
        let desc = res
            .descriptors
            .iter()
            .find(|d| d.site == site && d.role == Role::Resource)?;
        let Source::Loaded { load, first: 0 } = desc.source else {
            return None;
        };
        let producer = p.blocks.get(load.0)?.insts.get(load.1)?;
        let (_, address) = res.scalar.iter().find(|(s, _)| *s == load)?;
        let used = n.used.iter().find(|u| {
            u.root == RootType::Table
                && u.user_data == table
                && u.slot == table - 8
                && u.table_offset_dwords == offset / 4
        })?;
        let mut slots = n.layout.iter().filter(|l| {
            l.root == RootType::Table
                && l.user_data == table
                && l.slot == used.slot
                && l.table_offset_dwords == used.table_offset_dwords
        });
        let slot = slots.next()?;
        let root = n.layout.get(address.param)?;
        if used.kind != ResourceType::Srv
            || used.dwords != words
            || (r.table, r.offset, r.stride) != (table.into(), offset, stride)
            || root.sgprs != 1
            || root.slot != used.slot
            || slots.next().is_some()
            || slot.sgprs != 1
            || slot.base_register != used.lower_bound
            || producer.writes.len() != usize::from(words)
        {
            return None;
        }
        for j in 0..words {
            let reg = Reg::S(base + j);
            let value = producer.write(reg)?;
            if i.read(reg)? != value {
                return None;
            }
            if words == 4 {
                r.src[1 + j as usize] = value.0.into();
            }
        }
        r.block = site.0 as u32;
        r.index = site.1 as u32;
        r.width = i.writes.len() as u32;
        for (dst, (_, value)) in r.dst.iter_mut().zip(&i.writes) {
            *dst = value.0;
        }
        out.push(r);
    }
    Some(out)
}

pub(super) fn export(n: &NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 1794,
        db_shader_control: 0x50,
        patches,
    } = &n.io
    else {
        return None;
    };
    if n.stage != HwStage::Ps
        || !n.wave64
        || n.vgprs != 12
        || !matches!(patches.as_slice(),[a,b] if a.mrt==0 && b.mrt==1)
    {
        return None;
    }
    let mask = match inputs.as_slice() {
        [] if n.used.len() == 10 => 0,
        [uv] if n.used.len() == 13
            && uv.usage == Usage::Generic
            && uv.row == 1
            && uv.attr == 0
            && matches!(uv.mask, 3 | 15)
            && !uv.flat
            && !uv.fp16
            && !uv.pack2
            && uv.row2 == 0 =>
        {
            uv.mask
        }
        _ => return None,
    };
    let (p, st) = range::build(&n.patched_code(), true, n.vgprs).ok()?;
    let st = st.ok()?;
    let offset = |site: usize| match p.blocks.first()?.insts.get(site)?.fields {
        Fields::Smem { offset, .. } => Some(offset),
        _ => None,
    };
    let io = io::raise(&p, n).ok()?;
    let input = |reg| {
        p.inputs
            .iter()
            .find(|(r, _)| *r == Reg::V(reg))
            .map(|&(_, id)| id)
    };
    let bary = |index| io::Input::Barycentric {
        kind: io::Barycentric::PerspectiveCenter,
        index,
    };
    if !(io.initialized_sgprs == Some(19) || (mask == 0 && io.initialized_sgprs == Some(18)))
        || io.inputs
            != [
                (input(0)?, bary(0)),
                (input(1)?, bary(1)),
                (input(2)?, io::Input::Position(0)),
                (input(3)?, io::Input::Position(1)),
                (input(4)?, io::Input::Position(2)),
            ]
        || io.interps.len() != if mask == 0 { 0 } else { 2 }
        || io.exports.len() != 3
    {
        return None;
    }
    for (j, (site, interp)) in io.interps.iter().enumerate() {
        let expected = io::Interp::Interpolated {
            attribute: io::Attribute {
                usage: Usage::Generic,
                row: 1,
                channel: j as u8,
                high: false,
            },
            barycentric: io::Barycentric::PerspectiveCenter,
            first: vec![(0, 10 + j)],
            unless: vec![],
        };
        if *site != (0, 13 + j) || *interp != expected {
            return None;
        }
    }
    let (name, sites, colors, null) = if mask == 0 {
        let id @ (32 | 64) = offset(11)? else {
            return None;
        };
        direct(&p, &st, id)?;
        (
            "entity_direct",
            [
                ((0, 10), 8, 1856, 4),
                ((0, 13), 9, id as u32, 68),
                ((0, 15), 9, 0, 128),
                ((0, 19), 8, 1408, 48),
                ((0, 24), 8, 288, 32),
                ((1, 2), 8, 1760, 4),
                ((3, 1), 8, 1792, 4),
                ((8, 1), 8, 736, 2048),
                ((8, 5), 8, 288, 32),
                ((8, 12), 8, 1472, 4),
                ((8, 13), 8, 1888, 4),
            ],
            (8, 39),
            (9, 1),
        )
    } else {
        let (id, flags) = (offset(5)?, offset(7)?);
        if !matches!((id, flags), (32 | 64, 0) | (64 | 96, 32)) {
            return None;
        }
        path(&p, &st, id, flags)?;
        // Use the consuming sites, not speculative descriptors from the alpha arm.
        (
            "entity_mask",
            [
                ((0, 15), 9, id as u32, 68),
                ((0, 16), 9, flags as u32, 128),
                ((0, 19), 8, 1408, 48),
                ((3, 11), 8, 1856, 4),
                ((3, 15), 8, 288, 32),
                ((4, 2), 8, 1760, 4),
                ((6, 2), 8, 1792, 4),
                ((11, 3), 8, 736, 2048),
                ((11, 7), 8, 288, 32),
                ((11, 14), 8, 1472, 4),
                ((11, 15), 8, 1888, 4),
            ],
            (11, 42),
            (12, 2),
        )
    };
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let mut header = Record::new(name)?;
    header.width = 2;
    header.packed_xy = mask.into();
    let mut out = reads(n, &p, &res, header, sites)?;
    for (j, e) in io.exports.iter().enumerate() {
        if j == 2 {
            if e.site != null
                || e.target != io::Target::Null
                || e.values != [None; 4]
                || !e.done
                || e.compressed
            {
                return None;
            }
            continue;
        }
        let i = &p.blocks[colors.0].insts[colors.1 + j];
        let Fields::Exp { src, .. } = &i.fields else {
            return None;
        };
        if e.site != (colors.0, colors.1 + j)
            || e.target != io::Target::Color(j as u8)
            || e.compressed
            || e.done != (j == 1)
        {
            return None;
        }
        let mut r = Record::new("exp")?;
        r.block = e.site.0 as u32;
        r.index = e.site.1 as u32;
        r.width = if j == 0 { 4 } else { 2 };
        for (k, &operand) in src.iter().enumerate() {
            if let Some(o) = operand {
                let value = i.read(reg(o)?)?;
                if e.values[k] != Some(value) {
                    return None;
                }
                r.src[k] = value.0.into();
            } else if e.values[k].is_some() {
                return None;
            }
        }
        out.push(r);
    }
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}
