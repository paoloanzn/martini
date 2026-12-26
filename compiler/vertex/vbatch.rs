//! Conditional position-only vertex plan. Like attribute_affine, width=2,
//! src[0..4] = generic row widths, src[4] = XY row. src[5] is the selector
//! row; packed_xy=0 means X (uint bits), 2 means Z (normalized float).
//! table/offset identify the original CBV. stride and displacement are bytes
//! per batch and bytes to its first position row. Indexed records keep the
//! index SSA in src[0], the descriptor in src[1..5], and the within-batch byte
//! offset in displacement. The graph retains every ALU and parameter export.
//!
//! C++: require the attribute draw guards (pure verified per-vertex fetch,
//! immutable interleaved layout, single instance, bounded nonindexed triangle
//! list, no capture or PARAM consumers). For EACH vertex use the same ID,
//! stride and row offsets for XY and selector. Certify the original fetched
//! values, not just input masks. XY must be exact float32. For byte b=0..255
//! require either zero-extended uint b (not float(b)), or exactly RN32(b/255)
//! at Z. A packed input requires independently verified conversion/layout;
//! never address packed bytes as consecutive float channels. Verify all rows,
//! even dropped ones, and all address arithmetic without wrap. Require an
//! immutable linear 16-byte indexed float4 CBV covering (b+1)*stride bytes.
//! At b*stride+displacement take two float4s m. Each coordinate is
//! fma(x,m.x,fma(y,m.y,m.w)); ZW=(+0,1). Require precise fused FP and finite
//! normal-or-positive-zero inputs and rounding points as for attribute_affine.
use super::*;
use Operand::{Const, Literal};
use pixel_ops::{load, s, sop, valu};
use std::collections::BTreeMap;
use winmac_shader::NativeProgram;
use winmac_shader::ir::Value;
use winmac_shader::native::Usage;

// Track the value, not the physical VGPR: loads overwrite their own address
// registers, and PARAM arithmetic sometimes reuses the POS accumulators.
#[derive(Clone, Copy, PartialEq)]
enum Term {
    X,
    Y,
    Uint,
    Normalized,
    Zero,
    One,
    // b * multiplier + offset, then uint->float, bias, truncation.
    Integer(u32, u32),
    Converted(u32),
    Biased(u32),
    Index(u32),
    // float4 row and component; exactly the two steps of the position dot.
    Element(u32, u8),
    Inner(u32),
    Axis(u32),
    Other,
}
use Term::*;

fn alu(
    i: &Inst,
    dst: Operand,
    src: &[Operand],
    terms: &BTreeMap<Value, Term>,
    rows: u32,
    scale: Option<Value>,
) -> Option<Term> {
    let term = |o: Operand| terms.get(&i.read(reg(o)?)?).copied();
    let integer = |o| match term(o)? {
        Integer(m, k) => Some((m, k)),
        _ => None,
    };
    Some(match (i.name(), src) {
        ("v_mov_b32", [Const(128)]) => Zero,
        ("v_mov_b32", [Const(242)]) => One,
        ("v_lshlrev_b32", [Const(shift @ 129..=131), b]) if term(*b)? == Uint => {
            Integer(1 << (shift - 128), 0)
        }
        ("v_lshl_add_u32", [b, Const(130), twice])
            if term(*b)? == Uint && term(*twice)? == Integer(2, 0) =>
        {
            Integer(6, 0)
        }
        ("v_or_b32" | "v_add_nc_u32", [Const(c @ 129..=134), base]) => {
            let (m, k) = integer(*base)?;
            let add = u32::from(c - 128);
            // OR is addition only if the low bits are disjoint for every b.
            if k != 0 || add >= m || (i.name() == "v_or_b32" && add >= 1 << m.trailing_zeros()) {
                return None;
            }
            Integer(m, add)
        }
        ("v_cvt_f32_u32", [x]) => {
            let (m, k) = integer(*x)?;
            if m != rows {
                return None;
            }
            Converted(k)
        }
        ("v_add_f32", [Literal(bits), x]) => {
            let Converted(k) = term(*x)? else { return None };
            // At most 255*10+9. Integers convert exactly and the rounded
            // additions cannot cross the next integer before truncation.
            match *bits {
                b if b == 0.1f32.to_bits() => Biased(k),
                b if b == 1.1f32.to_bits() => Biased(k + 1),
                _ => return None,
            }
        }
        ("v_fma_f32", [b, m, Literal(bits)])
            if *m == s(4, 1) && i.read(Reg::S(4))? == scale? && term(*b)? == Normalized =>
        {
            // Prove the actual fused index for every allowed selector bit
            // pattern. No assumption that arbitrary floats round to a byte.
            let bias = f32::from_bits(*bits);
            let k = (0..rows).find(|&k| (k as f32 + 0.1).to_bits() == *bits)?;
            let multiplier = 255.01f32 * rows as f32;
            if !(0..=255u32).all(|b| {
                ((b as f32 / 255.).mul_add(multiplier, bias) as i32) == (b * rows + k) as i32
            }) {
                return None;
            }
            Biased(k)
        }
        ("v_cvt_i32_f32", [x]) => {
            let Biased(k) = term(*x)? else { return None };
            if k >= rows {
                return None;
            }
            Index(k)
        }
        ("v_fma_f32", [a, b, c]) => match (term(*a)?, term(*b)?, term(*c)?) {
            (Y, Element(k, 1), Element(j, 3)) if k == j => Inner(k),
            _ => Other,
        },
        ("v_fmac_f32", [a, b]) => match (term(*a)?, term(*b)?, term(dst)?) {
            // Some schedules accumulate directly into the loaded W word.
            (Y, Element(k, 1), Element(j, 3)) if k == j => Inner(k),
            (X, Element(k, 0), Inner(j)) if k == j => Axis(k),
            _ => Other,
        },
        _ => return None,
    })
}

fn inputs(
    n: &NativeProgram,
    p: &winmac_shader::ir::Program,
    io: &io::Io,
    h: &mut Record,
) -> Option<BTreeMap<Value, Term>> {
    let StageIo::Vs { inputs, .. } = &n.io else {
        return None;
    };
    for (j, a) in inputs.iter().enumerate() {
        if a.usage != Usage::Generic
            || usize::from(a.row) != j
            || a.vgpr != 4 + 4 * a.row
            || !matches!(a.mask, 1 | 3 | 15)
            || u32::from(a.vgpr) + a.mask.count_ones() > u32::from(n.vgprs)
        {
            return None;
        }
        h.src[j] = a.mask.count_ones().into();
    }
    let (xy, selector, channel) = match h.src[..4] {
        [2, 1, 0, 0] => (0, 1, 0),
        [2 | 4, 2, 1, 0] => (1, 2, 0),
        [4, 2, 2, 1] => (2, 3, 0),
        [4, 2, 0, 0] => (1, 0, 2),
        [4, 4, 2, 0] => (2, 1, 2),
        _ => return None,
    };
    h.src[4] = xy;
    h.src[5] = selector;
    h.packed_xy = channel;
    let mut terms = BTreeMap::new();
    for a in inputs {
        let row = a.row;
        for c in 0..h.src[usize::from(row)] as u8 {
            let (_, id) = p
                .inputs
                .iter()
                .find(|(reg, _)| *reg == Reg::V(a.vgpr + c))?;
            if !io
                .inputs
                .contains(&(*id, io::Input::Attribute { row, channel: c }))
            {
                return None;
            }
            let term = if u64::from(row) == xy {
                if c == 0 { X } else { Y }
            } else if u64::from(row) == selector && u32::from(c) == channel {
                if c == 0 { Uint } else { Normalized }
            } else {
                Other
            };
            terms.insert(*id, term);
        }
    }
    Some(terms)
}

pub(super) fn export(n: &NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Vs {
        inputs: attrs,
        outputs,
    } = &n.io
    else {
        return None;
    };
    let [cb] = n.used.as_slice() else { return None };
    if n.stage != HwStage::Vs
        || !n.wave64
        || !(2..=4).contains(&attrs.len())
        || outputs.len() > 5
        || cb.kind != ResourceType::Cbv
        || cb.root != RootType::Table
        || (cb.user_data, cb.slot, cb.dwords, cb.stride) != (8, 0, 4, 0)
        || cb.table_offset_dwords > 40
    {
        return None;
    }
    let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [block] = p.blocks.as_slice() else {
        return None;
    };
    let [fetch, body @ .., end] = block.insts.as_slice() else {
        return None;
    };
    let pair = s(4, 2);
    if block.exit != Exit::End
        || !block.phis.is_empty()
        || st.guards.iter().flatten().any(Option::is_some)
        || !st.discards.is_empty()
        || fetch.name() != "s_swappc_b64"
        || fetch.fields != sop(pair, &[pair])
        || !fetch.reads.iter().map(|r| r.0).eq([Reg::S(4), Reg::S(5)])
        || !fetch.writes.iter().map(|r| r.0).eq([Reg::S(4), Reg::S(5)])
        || end.name() != "s_endpgm"
        || end.fields != (Fields::Sopp { imm: 0 })
    {
        return None;
    }
    let io = io::raise(&p, n).ok()?;
    if !io.interps.is_empty() || io.exports.len() != 1 + outputs.len().max(1) {
        return None;
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let [((0, descriptor), address)] = res.scalar.as_slice() else {
        return None;
    };
    let rows = res.descriptors.len() as u32;
    if !matches!(rows, 2 | 4 | 6 | 8 | 10)
        || address.offset != 4 * cb.table_offset_dwords
        || address.dynamic.is_some()
        || n.layout.get(address.param)?.sgprs != 1
    {
        return None;
    }
    let mut slots = n.layout.iter().filter(|l| {
        l.root == RootType::Table
            && l.user_data == 8
            && l.slot == 0
            && l.table_offset_dwords == cb.table_offset_dwords
    });
    let slot = slots.next()?;
    if slot.sgprs != 1 || slot.base_register != cb.lower_bound || slots.next().is_some() {
        return None;
    }
    let mut h = Record::new("vbatch")?;
    h.width = 2;
    h.table = 8;
    h.offset = address.offset;
    h.stride = 16 * rows;
    let mut terms = inputs(n, &p, &io, &mut h)?;
    let mut defs: pixel_ops::Definitions = p
        .inputs
        .iter()
        .copied()
        .chain(fetch.writes.iter().copied())
        .collect();
    let mut records = Vec::with_capacity(rows as usize + 2);
    let mut seen = 0u32;
    let mut scale = None;
    let mut exports = 0;
    let mut cleared = false;
    for (j, i) in body.iter().enumerate() {
        let site = j + 1;
        if i.reads.iter().any(|(reg, id)| defs.get(reg) != Some(id)) {
            return None;
        }
        defs.extend(i.writes.iter().copied());
        match (i.name(), &i.fields) {
            ("s_mov_b32", _)
                if !cleared && site < *descriptor && i.fields == sop(s(9, 1), &[Const(128)]) =>
            {
                cleared = true
            }
            ("s_mov_b32", _)
                if h.packed_xy == 2
                    && scale.is_none()
                    && i.fields
                        == sop(s(4, 1), &[Literal((255.01f32 * rows as f32).to_bits())]) =>
            {
                scale = Some(i.write(Reg::S(4))?)
            }
            ("s_load_dwordx4", _)
                if site == *descriptor
                    && cleared
                    && i.fields == load(s(0, 4), s(8, 2), h.offset as i32) => {}
            (_, Fields::Valu(op)) => {
                let dst @ Operand::Vector {
                    reg: index,
                    dwords: 1,
                } = op.dst?
                else {
                    return None;
                };
                if u16::from(index) >= n.vgprs || i.fields != valu(dst, &op.src) {
                    return None;
                }
                let term = alu(i, dst, &op.src, &terms, rows, scale)?;
                terms.insert(i.write(Reg::V(index))?, term);
            }
            (
                "buffer_load_dwordx4",
                Fields::Buffer {
                    data:
                        Some(Operand::Vector {
                            reg: out,
                            dwords: 4,
                        }),
                    addr,
                    ..
                },
            ) => {
                let expected = Fields::Buffer {
                    data: Some(Operand::Vector {
                        reg: *out,
                        dwords: 4,
                    }),
                    addr: *addr,
                    rsrc: s(0, 4),
                    soffset: Const(128),
                    offset: 0,
                    offen: false,
                    idxen: true,
                    format: None,
                    lds: false,
                    tfe: false,
                    cache: Default::default(),
                };
                if i.fields != expected
                    || site <= *descriptor
                    || u16::from(*out) + 4 > n.vgprs
                    || *out > 252
                {
                    return None;
                }
                let index = i.read(reg(*addr)?)?;
                let &Index(k) = terms.get(&index)? else {
                    return None;
                };
                if seen & (1 << k) != 0 {
                    return None;
                }
                seen |= 1 << k;
                let mut r = Record::new(i.name())?;
                binding(&mut r, n, &res, (0, site), ResourceType::Cbv, 4)?;
                r.block = 0;
                r.index = site as u32;
                r.width = 4;
                r.src[0] = index.0.into();
                r.displacement = 16 * k;
                for c in 0..4u8 {
                    let id = block.insts[*descriptor].write(Reg::S(c))?;
                    if i.read(Reg::S(c))? != id {
                        return None;
                    }
                    r.src[1 + c as usize] = id.0.into();
                    let dst = i.write(Reg::V(out + c))?;
                    terms.insert(dst, Element(k, c));
                    r.dst[c as usize] = dst.0;
                }
                records.push(r);
            }
            (
                "exp",
                Fields::Exp {
                    target,
                    src,
                    compr: false,
                    done,
                    vm: false,
                },
            ) => {
                let export = io.exports.get(exports)?;
                let (expected, semantic) = if exports == 0 {
                    (12, io::Target::Position(0))
                } else if outputs.is_empty() {
                    (32, io::Target::Unread)
                } else {
                    let a = outputs.get(exports - 1)?;
                    if a.usage != Usage::Generic
                        || a.fp16
                        || a.pack2
                        || usize::from(a.param) != exports - 1
                        || a.row != a.param
                    {
                        return None;
                    }
                    (
                        32 + a.param,
                        io::Target::Param {
                            usage: Usage::Generic,
                            row: a.row,
                        },
                    )
                };
                if *target != expected
                    || *done != (exports == 0)
                    || export.compressed
                    || export.done != *done
                    || export.site != (0, site)
                    || export.target != semantic
                {
                    return None;
                }
                let mut values = [Other; 4];
                let mut r = Record::new("exp")?;
                r.block = 0;
                r.index = site as u32;
                r.width = 4;
                for (j, &source) in src.iter().enumerate() {
                    let value = i.read(reg(source?)?)?;
                    if export.values[j] != Some(value) {
                        return None;
                    }
                    r.src[j] = value.0.into();
                    values[j] = *terms.get(&value)?;
                }
                if exports == 0 {
                    let [Axis(x), Axis(y), Zero, One] = values else {
                        return None;
                    };
                    if !matches!(x, 0 | 2 | 4) || y != x + 1 {
                        return None;
                    }
                    h.displacement = 16 * x;
                    records.push(r);
                }
                exports += 1;
            }
            _ => return None,
        }
    }
    if exports != io.exports.len() || seen != (1 << rows) - 1 {
        return None;
    }
    records.insert(0, h);
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(records)
}
