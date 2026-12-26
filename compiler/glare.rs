//! Conditional transparent black, not an unconditional literal. C++ must
//! verify the original immutable CBV through displacement+4, test its raw
//! uint32 word for zero, and retain the original draw and attachment state.
//! No texture or sampler access occurs on that edge. Nonzero is fallback.
use super::*;
use pixel_ops::{check, load, s, sop, v, valu};
use winmac_shader::ir::Program;
use winmac_shader::native::Usage;
use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

// Prove the entire selected path, including the edge of each output phi.
// The unselected loop need not be translatable, or even terminate.
fn zero_path(p: &Program, st: &Structured) -> Option<(Record, Record)> {
    if p.blocks.len() != 15
        || !st.discards.is_empty()
        || st.guards.iter().flatten().any(Option::is_some)
    {
        return None;
    }
    let (entry, black, end) = (&p.blocks[0], &p.blocks[11], &p.blocks[14]);
    let LaneExit::Branch {
        when,
        taken: 11,
        not_taken: 1,
    } = st.exits[0]
    else {
        return None;
    };
    if !entry.preds.is_empty()
        || !entry.phis.is_empty()
        || st.reach[0] != Bool::TRUE
        || entry.exit
            != (Exit::Branch {
                taken: 11,
                not_taken: 1,
            })
        || black.preds != [0]
        || !black.phis.is_empty()
        || black.exit != Exit::Jump(14)
        || st.exits[11] != LaneExit::Jump(14)
        || st.reach[11] != when
        || end.preds != [11, 13]
        || end.phis.len() != 4
        || end.exit != Exit::End
        || st.exits[14] != LaneExit::End
    {
        return None;
    }
    let [_, _, descriptor, control, compare, branch] = entry.insts.as_slice() else {
        return None;
    };
    let Fields::Smem { offset, .. } = control.fields else {
        return None;
    };
    // Eight 32-byte records. The test is integer equality, not float zero.
    if !(1308..=1532).contains(&offset) || (offset - 1308) % 32 != 0 {
        return None;
    }
    let zero = Operand::Const(128);
    let defs = check(
        &entry.insts,
        &[
            ("s_mov_b32", sop(s(2, 1), &[s(9, 1)])),
            ("s_mov_b32", sop(s(3, 1), &[zero])),
            ("s_load_dwordx4", load(s(20, 4), s(2, 2), 64)),
            ("s_buffer_load_dword", load(s(11, 1), s(20, 4), offset)),
            (
                "s_cmp_eq_u32",
                Fields::Sop {
                    dst: None,
                    src: vec![s(11, 1), zero],
                    imm: None,
                },
            ),
            ("s_cbranch_scc1", Fields::Sopp { imm: 145 }),
        ],
        p.inputs.iter().copied().collect(),
    )?;
    let word = control.write(Reg::S(11))?;
    let scc = compare.write(Reg::Scc)?;
    let test = Atom::Uniform(scc);
    if compare.read(Reg::S(11))? != word
        || branch.read(Reg::Scc)? != scc
        || st.bools.node(when)? != (test, Bool::FALSE, Bool::TRUE)
        || st.bools.node(st.reach[1])? != (test, Bool::TRUE, Bool::FALSE)
        || !matches!(st.bools.node(st.reach[14])?,(atom,_,Bool::TRUE) if atom==test)
        || !matches!(st.bools.node(st.reach[6])?,(atom,_,Bool::FALSE) if atom==test)
    {
        return None;
    }
    let clear = |reg| ("v_mov_b32", valu(v(reg), &[zero]));
    let mut defs = check(
        &black.insts,
        &[
            clear(1),
            clear(2),
            clear(3),
            clear(4),
            ("s_branch", Fields::Sopp { imm: 5 }),
        ],
        defs,
    )?;
    // Block 13 can deliver alpha=1. Only predecessor 11 is selected.
    for (j, phi) in end.phis.iter().enumerate() {
        if phi.reg != Reg::V(1 + j as u8)
            || phi.args.len() != 2
            || phi.args[0] != black.insts[j].write(phi.reg)?
            || defs.insert(phi.reg, phi.value)? != phi.args[0]
        {
            return None;
        }
    }
    check(
        &end.insts,
        &[
            (
                "exp",
                Fields::Exp {
                    target: 0,
                    src: [4, 3, 2, 1].map(|reg| Some(v(reg))),
                    compr: false,
                    done: true,
                    vm: true,
                },
            ),
            ("s_endpgm", Fields::Sopp { imm: 0 }),
        ],
        defs,
    )?;
    let mut color = Record::new("exp")?;
    color.block = 14;
    color.index = 0;
    color.width = 4;
    for (j, phi) in end.phis.iter().rev().enumerate() {
        if end.insts[0].read(phi.reg)? != phi.value {
            return None;
        }
        color.src[j] = phi.value.0.into();
    }
    let mut cbv = Record::new(control.name())?;
    cbv.block = 0;
    cbv.index = 3;
    cbv.width = 1;
    cbv.displacement = offset as u32;
    cbv.dst[0] = word.0;
    for j in 0..4 {
        let reg = Reg::S(20 + j);
        let value = descriptor.write(reg)?;
        if control.read(reg)? != value {
            return None;
        }
        cbv.src[1 + j as usize] = value.0.into();
    }
    Some((cbv, color))
}

pub(super) fn export(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 2,
        db_shader_control: 16,
        patches,
    } = &n.io
    else {
        return None;
    };
    let [uv] = inputs.as_slice() else { return None };
    let [sampler, texture, cb] = n.used.as_slice() else {
        return None;
    };
    if n.stage != HwStage::Ps
        || !n.wave64
        || n.vgprs != 24
        || !matches!(patches.as_slice(),[patch] if patch.mrt==0)
        || uv.usage != Usage::Generic
        || (uv.row, uv.attr, uv.mask, uv.row2) != (1, 0, 3, 0)
        || uv.flat
        || uv.fp16
        || uv.pack2
        || cb.kind != ResourceType::Cbv
        || cb.root != RootType::Table
        || (
            cb.user_data,
            cb.slot,
            cb.table_offset_dwords,
            cb.stride,
            cb.dwords,
        ) != (9, 1, 16, 0, 4)
        || texture.kind != ResourceType::Srv
        || texture.root != RootType::Table
        || (
            texture.user_data,
            texture.slot,
            texture.table_offset_dwords,
            texture.stride,
            texture.dwords,
        ) != (9, 1, 0, 4, 8)
        || sampler.kind != ResourceType::Sampler
        || sampler.root != RootType::ImmediateSampler
        || (sampler.lower_bound, sampler.slot, sampler.dwords) != (14, 11, 4)
    {
        return None;
    }
    let (p, st) = range::build(&n.patched_code(), true, n.vgprs).ok()?;
    let st = st.ok()?;
    let (mut cbv, color) = zero_path(&p, &st)?;
    let io = io::raise(&p, n).ok()?;
    let [e] = io.exports.as_slice() else {
        return None;
    };
    if e.site != (14, 0)
        || e.target != io::Target::Color(0)
        || e.compressed
        || !e.done
        || e.values
            .iter()
            .zip(&color.src)
            .any(|(value, id)| value.map(|v| u64::from(v.0)) != Some(*id))
    {
        return None;
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    binding(&mut cbv, n, &res, (0, 3), ResourceType::Cbv, 4)?;
    let [((0, 2), address), ((2, 0), image)] = res.scalar.as_slice() else {
        return None;
    };
    if (cbv.table, cbv.offset, cbv.stride) != (9, 64, 0)
        || address.dynamic.is_some()
        || address.offset != 64
        || n.layout.get(address.param)?.sgprs != 1
        || image.dynamic.is_some()
        || image.offset != 0
        || image.param != address.param
    {
        return None;
    }
    for u in [cb, texture] {
        let mut slots = n.layout.iter().filter(|l| {
            l.root == RootType::Table
                && l.user_data == 9
                && l.slot == 1
                && l.table_offset_dwords == u.table_offset_dwords
        });
        let slot = slots.next()?;
        if slots.next().is_some() || slot.sgprs != 1 || slot.base_register != u.lower_bound {
            return None;
        }
    }
    let loaded = |site, load| {
        res.descriptors.iter().any(|d| {
            d.role == Role::Resource
                && d.site == site
                && d.source == (Source::Loaded { load, first: 0 })
        })
    };
    // Sampled SRV and immediate sampler are confined to the nonzero arm.
    if !loaded((0,3),(0,2)) || !loaded((6,29),(2,0)) || p.blocks[6].insts.get(29)?.name()!="image_sample_l"
        || !res.descriptors.iter().any(|d|d.site==(6,29) && d.role==Role::Sampler && matches!(&d.source,Source::Constant(words) if words.as_slice()==[438,0x00c0_0000,0x1850_0000,0])) {return None;}
    let mut header = Record::new("glare_zero")?;
    header.width = 4;
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(vec![header, cbv, color])
}
