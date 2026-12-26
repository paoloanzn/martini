//! Conditional vertex-only plans, never unconditional depth coverage. The header's
//! width is the Guard below; records follow instruction order (not binding order).
//! All require the normal AlphaDepth draw, descriptor and UV guarantees, scale
//! bits 1.0, and a finite filtered sample in [0,1]. For Fixed, prove the actual
//! sampled minimum (including borders, LOD and rounding) >= header.offset as
//! f32. Otherwise require finite cutoff <= 0. Require unit CB factor if present.
//! For row 2 require linked perspective W, finite in [0,1] after interpolation.
//! Thus both legacy products and the binary select are nonnegative; strict GT
//! cannot kill even at equality. No claim about the result on guard failure.
use super::*;
use Operand::Const;
use pixel_ops::{load, s, sop, v, valu};
use winmac_shader::NativeProgram;
use winmac_shader::native::Usage;

#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
enum Guard {
    Fixed = 1,       // literal vs scale * alpha
    Material,        // T8+1024 byte 16 vs (2 * (row2.w * scale)) * alpha
    Modulated,       // cutoff vs saturate((scale * alpha) * CB)
    Binary,          // cutoff vs (W > 0 && fma(scale,alpha,W) >= 1 ? 1 : 0)
    BinaryModulated, // cutoff vs saturate(binary * CB)
    Direct,          // texture is a table SRV, not indexed
    Array,           // checked index byte offset + 4; 2D array, layer +0
}
const MIN_ALPHA: u32 = 0x3eb4_b4b5;

type Op = (&'static str, Fields);
fn sample(dst: u8, texture: u8, sampler: u8, array: bool) -> Op {
    (
        "image_sample",
        Fields::Image {
            data: v(dst),
            addr: vec![Operand::Vector {
                reg: 2,
                dwords: if array { 3 } else { 2 },
            }],
            rsrc: s(texture, 8),
            sampler: Some(s(sampler, 4)),
            dmask: 8,
            dim: if array { 5 } else { 1 },
            unorm: false,
            r128: false,
            a16: false,
            d16: false,
            tfe: false,
            lwe: false,
            cache: Default::default(),
        },
    )
}

// Select a schedule by length, then check every operand and modifier, both
// successor paths and all reaching definitions with the parent's discard_code.
fn code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    primitive: u8,
) -> Option<(Guard, usize)> {
    use Guard::*;
    let entry = &p.blocks.first()?.insts;
    let (guard, saved, prim) = match entry.len() {
        27 => (Fixed, 12, 17),
        32 => (Material, 10, 17),
        33 => (Modulated, 28, 17),
        35 => (Binary, 18, 16),
        40 => (BinaryModulated, 28, 17),
        23 if matches!(primitive, 14 | 15) => (Direct, 16, primitive),
        31 => (Array, 18, 16),
        _ => return None,
    };
    if prim != primitive {
        return None;
    }
    let exec = s(126, 2);
    let mask = s(saved, 2);
    let r = |reg| s(reg, 1);
    let mov = |dst, src| ("s_mov_b32", sop(r(dst), &[r(src)]));
    let zero = |dst| ("s_mov_b32", sop(r(dst), &[Const(128)]));
    let desc = |dst, base, offset| ("s_load_dwordx4", load(s(dst, 4), s(base, 2), offset));
    let word = |dst, base, offset| ("s_buffer_load_dword", load(r(dst), s(base, 4), offset));
    let indexed = |data, base, offset| Fields::Smem {
        data: Some(data),
        base,
        offset: 0,
        soffset: r(offset),
        cache: Default::default(),
    };
    let mul = |a, b, clamp, omod| {
        (
            "v_mul_legacy_f32",
            Fields::Valu(Valu {
                dst: Some(v(0)),
                src: vec![a, b],
                clamp,
                omod,
                ..Default::default()
            }),
        )
    };
    let offset = |site: usize| match entry.get(site)?.fields {
        Fields::Smem { offset, .. } => Some(offset),
        _ => None,
    };
    let save = ("s_mov_b64", sop(s(0, 2), &[exec]));
    let mut ops = vec![
        ("s_mov_b64", sop(mask, &[exec])),
        ("s_wqm_b64", sop(exec, &[exec])),
    ];
    let (table, tex, samp) = if primitive == 14 {
        (12, 0, 8)
    } else {
        (18, 4, 12)
    };
    match guard {
        Direct => {
            let (src, base, off) = if primitive == 14 {
                (13, 2, 128)
            } else {
                (15, 14, 192)
            };
            ops.extend([
                mov(2, src),
                mov(table, 9),
                zero(table + 1),
                zero(base + 1),
                mov(124, if primitive == 14 { 14 } else { 2 }),
                desc(samp, base, 1072),
                ("s_load_dwordx8", load(s(tex, 8), s(table, 2), off)),
            ]);
        }
        Material => {
            let scale = match offset(7)? {
                x @ (0 | 32) => x,
                _ => return None,
            };
            ops.extend([
                mov(2, 17),
                mov(4, 9),
                zero(9),
                zero(5),
                zero(17),
                desc(4, 4, scale),
                desc(20, 16, 1072),
                desc(16, 8, 1856),
                mov(12, 15),
                zero(13),
                mov(124, 2),
            ]);
        }
        Fixed | Modulated | BinaryModulated => {
            let (t, i, f, a, b) = if guard == Fixed {
                (18, 4, 20, 16, 10)
            } else {
                (30, 24, 4, 20, 12)
            };
            ops.extend([
                mov(t, 9),
                zero(9),
                zero(t + 1),
                desc(i, 8, 1856),
                mov(2, 17),
                zero(17),
                desc(f, t, 0),
                desc(a, 16, 1072),
                mov(b, 15),
                zero(b + 1),
                mov(124, 2),
            ]);
            if guard != Fixed {
                ops.push(zero(11));
            }
        }
        Binary => ops.extend([
            mov(20, 9),
            zero(9),
            zero(21),
            desc(0, 8, 1856),
            desc(8, 20, 0),
            mov(24, 15),
            zero(15),
            zero(25),
            mov(124, 16),
        ]),
        Array => ops.extend([
            mov(24, 9),
            zero(9),
            zero(25),
            desc(0, 8, 1856),
            mov(4, 15),
            zero(5),
            ("s_add_i32", sop(r(13), &[r(13), Const(132)])),
            desc(8, 24, 0),
            desc(28, 4, 1072),
            zero(6),
            zero(15),
            ("v_mov_b32", valu(v(4), &[r(6)])),
            mov(124, 16),
        ]),
    }
    let first = ops.len();
    let binary = matches!(guard, Binary | BinaryModulated);
    for (src, name) in [(0, "v_interp_p1_f32"), (1, "v_interp_p2_f32")] {
        for (dst, index, chan) in [(2, 0, 0), (3, 0, 1), (0, 1, 3)] {
            if index == 0 || binary || guard == Material {
                ops.push((
                    name,
                    Fields::Vintrp {
                        dst: v(dst),
                        src: v(src),
                        attr: Operand::Attr {
                            index,
                            chan,
                            high: false,
                        },
                    },
                ));
            }
        }
    }
    if guard != Direct {
        let (index, texture, base) = match guard {
            Fixed => (4, 4, 10),
            Material => (16, 12, 12),
            Modulated | BinaryModulated => (24, 12, 12),
            _ => (0, 0, 14),
        };
        ops.push((
            "s_buffer_load_dword",
            indexed(r(0), s(index, 4), primitive - 3),
        ));
        if binary {
            ops.push(("v_cmp_lt_f32", valu(s(106, 2), &[Const(128), v(0)])));
        }
        ops.extend([
            ("s_lshl_b32", sop(r(0), &[r(0), Const(133)])),
            ("s_load_dwordx8", indexed(s(texture, 8), s(base, 2), 0)),
        ]);
    }
    let cutoff = match guard {
        Fixed => {
            ops.extend([
                word(0, 20, 0),
                sample(0, 4, 16, false),
                mul(r(0), v(0), false, 0),
                save,
            ]);
            Operand::Literal(MIN_ALPHA)
        }
        Material => {
            ops.extend([
                desc(0, 8, 1024),
                word(4, 4, 0),
                sample(2, 12, 20, false),
                word(2, 0, 16),
                mul(v(0), r(4), false, 1),
                save,
                mul(v(0), v(2), false, 0),
            ]);
            r(2)
        }
        Modulated => {
            let cb = match offset(25)? {
                x @ (120 | 188 | 204 | 220) => x,
                _ => return None,
            };
            ops.extend([
                desc(0, 10, 0),
                desc(8, 30, 32),
                word(4, 4, 0),
                sample(0, 12, 20, false),
                word(0, 0, cb),
                word(2, 8, 4),
                mul(r(4), v(0), false, 0),
                mul(v(0), r(0), true, 0),
                save,
            ]);
            r(2)
        }
        Binary | BinaryModulated => {
            let sum = if guard == Binary {
                ops.extend([
                    desc(20, 20, 32),
                    desc(12, 24, 1072),
                    word(17, 20, 4),
                    sample(2, 0, 12, false),
                    word(0, 8, 0),
                    ("v_fmac_f32", valu(v(0), &[r(0), v(2)])),
                ]);
                v(0)
            } else {
                let cb = match offset(28)? {
                    x @ (120 | 152) => x,
                    _ => return None,
                };
                ops.extend([
                    desc(0, 10, 0),
                    word(8, 4, 0),
                    desc(4, 30, 32),
                    sample(2, 12, 20, false),
                    word(2, 0, cb),
                    word(3, 4, 4),
                    ("v_fma_f32", valu(v(1), &[r(8), v(2), v(0)])),
                ]);
                v(1)
            };
            ops.extend([
                zero(125),
                ("v_cmp_le_f32", valu(s(0, 2), &[Const(242), sum])),
                ("s_and_b64", sop(s(0, 2), &[s(0, 2), s(106, 2)])),
                (
                    "v_cndmask_b32",
                    valu(v(0), &[Const(128), Const(242), s(0, 2)]),
                ),
                save,
            ]);
            if guard == Binary {
                r(17)
            } else {
                ops.push(mul(v(0), r(2), true, 0));
                r(3)
            }
        }
        Direct => {
            ops.extend([
                sample(0, tex, samp, false),
                desc(0, table, 0),
                desc(4, table, 32),
                word(0, 0, 0),
                word(2, 4, 4),
                mul(r(0), v(0), false, 0),
                save,
            ]);
            r(2)
        }
        Array => {
            ops.extend([
                sample(0, 0, 28, true),
                desc(0, 24, 32),
                word(4, 8, 0),
                word(2, 0, 4),
                save,
                mul(r(4), v(0), false, 0),
            ]);
            r(2)
        }
    };
    ops.extend([
        ("v_cmpx_gt_f32", valu(exec, &[cutoff, v(0)])),
        ("s_andn2_b64", sop(mask, &[mask, exec])),
        ("s_cbranch_scc0", Fields::Sopp { imm: 6 }),
    ]);
    let null = || {
        (
            "exp",
            Fields::Exp {
                target: 9,
                src: [None; 4],
                compr: false,
                done: true,
                vm: true,
            },
        )
    };
    let end = || ("s_endpgm", Fields::Sopp { imm: 0 });
    let restrict = || ("s_and_b64", sop(exec, &[exec, mask]));
    let live = [
        ("s_wqm_b64", sop(s(2, 2), &[mask])),
        ("s_and_b64", sop(exec, &[s(0, 2), s(2, 2)])),
        restrict(),
        null(),
        end(),
    ];
    let empty = [restrict(), ("s_mov_b64", sop(exec, &[mask])), null(), end()];
    discard_code(p, st, &ops, &live, &empty)?;
    Some((guard, first))
}

// One record per descriptor use. As in alpha_depth, src[0] is the
// dynamic byte offset, src[1..] the descriptor or two pointer words.
fn bindings(
    n: &NativeProgram,
    entry: &[Inst],
    res: &Resources,
    guard: Guard,
    primitive: u8,
) -> Option<Vec<Record>> {
    let mut header = Record::new("alpha_extra")?;
    header.width = guard as u32;
    if guard == Guard::Fixed {
        header.offset = MIN_ALPHA;
    }
    let mut out = vec![header];
    let indexed = guard != Guard::Direct;
    let tables = n.used.len().checked_sub(usize::from(indexed))?;
    if res.scalar.len() != tables + 1 + usize::from(indexed)
        || res.descriptors.len() != res.scalar.len()
    {
        return None;
    }
    for d in &res.descriptors {
        let Source::Loaded {
            load: (0, site),
            first: 0,
        } = d.source
        else {
            return None;
        };
        let (0, use_site) = d.site else { return None };
        let i = entry.get(site)?;
        let consumer = entry.get(use_site)?;
        let (_, a) = res.scalar.iter().find(|(s, _)| *s == (0, site))?;
        let root = n.layout.get(a.param)?;
        let image = consumer.name() == "image_sample";
        let width = if image && d.role == Role::Resource {
            8
        } else {
            4
        };
        if i.writes.len() != width
            || i.writes
                .iter()
                .any(|&(reg, id)| consumer.read(reg) != Some(id))
            || root.sgprs != 1
        {
            return None;
        }
        let record_site = if image { site } else { use_site };
        let op = &entry[record_site];
        let mut r = Record::new(op.name())?;
        r.block = 0;
        r.index = record_site as u32;
        r.width = op.writes.len() as u32;
        for (dst, (_, id)) in r.dst.iter_mut().zip(&op.writes) {
            *dst = id.0;
        }
        let Fields::Smem {
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = op.fields
        else {
            return None;
        };
        for j in 0..if image { 2 } else { 4 } {
            r.src[1 + j] = op.read(Reg::S(base + j as u8))?.0.into();
        }
        if image && (indexed || d.role == Role::Sampler) {
            let sampler = d.role == Role::Sampler;
            let kind = if sampler {
                RootType::SamplerHeap
            } else {
                RootType::ResourceHeap
            };
            let user = if sampler {
                primitive - 1
            } else {
                primitive - 2
            };
            let off = if sampler { 1072 } else { 0 };
            let dynamic = if sampler {
                None
            } else {
                Some(i.read(Reg::S(0))?)
            };
            if root.root != kind
                || root.user_data != user
                || root.slot != 0
                || root.table_offset_dwords != 0
                || a.offset != off
                || a.dynamic != dynamic
            {
                return None;
            }
            r.table = user.into();
            r.offset = off;
            r.stride = 4 * r.width;
            if let Some(id) = dynamic {
                r.src[0] = id.0.into();
            }
        } else {
            let cb = root.user_data == 10;
            let kind = if cb {
                ResourceType::Cbv
            } else {
                ResourceType::Srv
            };
            binding(&mut r, n, res, d.site, kind, width as u8)?;
            let stride = match (r.table, r.offset, image, offset) {
                (8, 1856, false, 0) => 1,
                (8, 1024, false, 16) => 2044,
                (9, 0 | 32, false, 0) => 128,
                (9, 32, false, 4) => 68,
                (9, 128 | 192, true, _) => 4,
                (10, 0, false, _) => 0,
                _ => return None,
            };
            let used = n.used.iter().find(|u| {
                u.root == RootType::Table
                    && u.user_data == root.user_data
                    && u.slot == root.slot
                    && u.table_offset_dwords == r.offset / 4
            })?;
            let mut slots = n.layout.iter().filter(|l| {
                l.root == RootType::Table
                    && l.user_data == root.user_data
                    && l.slot == root.slot
                    && l.table_offset_dwords == r.offset / 4
            });
            let slot = slots.next()?;
            if slots.next().is_some()
                || slot.sgprs != 1
                || slot.base_register != used.lower_bound
                || used.kind != kind
                || root.slot != root.user_data - 8
                || r.stride != stride
            {
                return None;
            }
            if !image {
                r.displacement = offset as u32;
            }
            if stride == 1 {
                let reg = Reg::S(primitive - 3);
                let id = op.read(reg)?;
                r.src[0] = id.0.into();
                let input = if guard == Guard::Array {
                    if id != entry[8].write(reg)? {
                        return None;
                    }
                    entry[8].read(reg)?
                } else {
                    id
                };
                let (_, param, 1) = *res.params.iter().find(|(v, _, _)| *v == input)? else {
                    return None;
                };
                let constants = n.used.last()?;
                let l = n.layout.get(param)?;
                if l.root != RootType::Constants
                    || l.sgprs != 2
                    || l.user_data != primitive - 4
                    || l.slot != primitive - 13
                    || l.table_offset_dwords != 0
                    || l.base_register != constants.lower_bound
                    || constants.user_data != l.user_data
                    || constants.slot != l.slot
                    || constants.root != RootType::Constants
                    || constants.kind != ResourceType::Cbv
                    || constants.stride != 0
                    || constants.dwords != 4
                    || constants.table_offset_dwords != 0
                {
                    return None;
                }
            } else if soffset != s(125, 1) {
                return None;
            }
        }
        out.push(r);
    }
    out[1..].sort_by_key(|r| r.index);
    Some(out)
}

pub(super) fn export(n: &NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 2,
        db_shader_control: 0x50,
        patches,
    } = &n.io
    else {
        return None;
    };
    if n.stage != HwStage::Ps || !n.wave64 || !patches.is_empty() || !matches!(inputs.len(), 1 | 2)
    {
        return None;
    }
    for (j, u) in inputs.iter().enumerate() {
        if u.usage != Usage::Generic
            || u.attr != j as u8
            || u.row != 1 + j as u8
            || u.mask != [3, 15][j]
            || u.flat
            || u.fp16
            || u.pack2
            || u.row2 != 0
        {
            return None;
        }
    }
    let (p, st) = range::build(&n.patched_code(), true, n.vgprs).ok()?;
    let st = st.ok()?;
    let io = io::raise(&p, n).ok()?;
    let primitive = io.initialized_sgprs?.checked_sub(2)?;
    let (guard, first) = code(&p, &st, primitive)?;
    let w = matches!(
        guard,
        Guard::Material | Guard::Binary | Guard::BinaryModulated
    );
    let count = 2 + usize::from(w);
    let entry = &p.blocks[0].insts;
    let bary = |index| io::Input::Barycentric {
        kind: io::Barycentric::PerspectiveCenter,
        index,
    };
    let null = |site| io::Export {
        site,
        target: io::Target::Null,
        values: [None; 4],
        compressed: false,
        done: true,
    };
    if inputs.len() != count - 1
        || n.vgprs != 4 + u16::from(guard == Guard::Array)
        || io.interps.len() != count
        || io.inputs
            != [
                (entry[first].read(Reg::V(0))?, bary(0)),
                (entry[first + count].read(Reg::V(1))?, bary(1)),
            ]
        || io.exports != [null((1, 3)), null((2, 2))]
    {
        return None;
    }
    for (j, (site, interp)) in io.interps.iter().enumerate() {
        let expected = io::Interp::Interpolated {
            attribute: io::Attribute {
                usage: Usage::Generic,
                row: if j == 2 { 2 } else { 1 },
                channel: [0, 1, 3][j],
                high: false,
            },
            barycentric: io::Barycentric::PerspectiveCenter,
            first: vec![(0, first + j)],
            unless: vec![],
        };
        if *site != (0, first + count + j) || *interp != expected {
            return None;
        }
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let out = bindings(n, entry, &res, guard, primitive)?;
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}
