//! ABI adapter only. WinMac owns container parsing, GFX10 decoding, SSA,
//! system values and descriptor provenance. No call to the DXIL emitter.
use winmac_shader::gfx10::{Fields, Operand, Valu};
use winmac_shader::ir::{Exit, Inst, Reg};
use winmac_shader::native::StageIo;
use winmac_shader::resource::{Resources, Role, Source};
use winmac_shader::{
    Container, FourCC, HwStage, ResourceType, RootType, io, native_programs, range, resource,
};

// Mirror of Record in native.cpp. Source operands are SSA numbers or
// (1<<32 | literal). Dword ranges need not have contiguous SSA numbers.
#[repr(C)]
#[derive(Default)]
pub struct Record {
    name: [u8; 32],
    dst: [u32; 4],
    src: [u64; 6],
    width: u32,
    table: u32,
    offset: u32,
    stride: u32,
    displacement: u32,
}
const _: () = assert!(size_of::<Record>() == 120);

impl Record {
    fn new(name: &str) -> Option<Self> {
        let mut r = Record::default();
        if name.len() >= r.name.len() {
            return None;
        }
        r.name[..name.len()].copy_from_slice(name.as_bytes());
        Some(r)
    }
}
fn reg(o: Operand) -> Option<Reg> {
    match o {
        Operand::Scalar {
            code: code @ 0..=105,
            dwords: 1,
        } => Some(Reg::S(code)),
        Operand::Vector { reg, dwords: 1 } => Some(Reg::V(reg)),
        _ => None,
    }
}
fn read(i: &Inst, o: Operand) -> Option<u64> {
    let bits = match o {
        Operand::Const(n @ 128..=192) => u32::from(n - 128),
        Operand::Const(n @ 193..=208) => 192u32.wrapping_sub(n.into()),
        Operand::Literal(n) => n,
        _ => return Some(i.read(reg(o)?)?.0.into()),
    };
    Some((1 << 32) | u64::from(bits))
}
fn binding(
    r: &mut Record,
    n: &winmac_shader::NativeProgram,
    res: &Resources,
    site: usize,
    store: bool,
    words: u8,
) -> Option<()> {
    let desc = res
        .descriptors
        .iter()
        .find(|d| d.site == (0, site) && d.role == Role::Resource)?;
    let Source::Loaded { load, first: 0 } = desc.source else {
        return None;
    };
    let (_, a) = res.scalar.iter().find(|(s, _)| *s == load)?;
    let root = n.layout.get(a.param)?;
    if a.dynamic.is_some() || root.root != RootType::Table || a.offset % 32 != 0 {
        return None;
    }
    let mut matches = n.used.iter().filter(|u| {
        u.root == RootType::Table
            && u.user_data == root.user_data
            && u.slot == root.slot
            && u.table_offset_dwords == a.offset / 4
    });
    let u = matches.next()?;
    if matches.next().is_some()
        || u.dwords != words
        || u.kind
            != if store {
                ResourceType::Uav
            } else {
                ResourceType::Srv
            }
    {
        return None;
    }
    r.table = root.user_data.into();
    r.offset = a.offset;
    r.stride = u.stride;
    Some(())
}
fn export(n: &winmac_shader::NativeProgram) -> Option<Vec<Record>> {
    let StageIo::Cs(cs) = &n.io else { return None };
    let [threads, rows, 1] = cs.threads else {
        return None;
    };
    let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
    let [b] = p.blocks.as_slice() else {
        return None;
    };
    if b.exit != Exit::End || !b.phis.is_empty() || b.insts.last()?.name() != "s_endpgm" {
        return None;
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st.ok()?)).ok()?;
    let io = io::raise(&p, n).ok()?;
    let mut header = Record::new("compute")?;
    header.width = threads;
    header.stride = rows;
    let mut out = vec![header];
    for (v, input) in io.inputs {
        let mut r = Record::new(match input {
            io::Input::GroupId(0) => "group",
            io::Input::GroupId(1) => "group_y",
            io::Input::ThreadIdInGroup(1) => "local_y",
            io::Input::ThreadIdInGroup(0) => "local",
            _ => return None,
        })?;
        r.dst[0] = v.0;
        out.push(r);
    }
    for (v, param, word) in &res.params {
        let root = n.layout.get(*param)?;
        let mut r = Record::new(match root.root {
            RootType::Constants => "constant",
            RootType::Table => "table",
            _ => return None,
        })?;
        r.dst[0] = v.0;
        r.table = u32::from(root.user_data).checked_add(*word)?;
        out.push(r);
    }
    for (site, i) in b.insts.iter().enumerate() {
        let mut r = Record::new(i.name())?;
        match (&i.fields, i.name()) {
            (Fields::Sopp { imm: 0 }, "s_endpgm") if site + 1 == b.insts.len() => break,
            // Static descriptor loads are represented by their binding at use.
            // Their bits are never made available as arithmetic operands.
            (Fields::Smem { .. }, "s_load_dwordx4" | "s_load_dwordx8")
                if res.descriptors.iter().any(
                    |d| matches!(d.source, Source::Loaded{load,first:0} if load==(0,site)),
                ) =>
            {
                continue;
            }
            (
                Fields::Sop {
                    dst: Some(dst),
                    src,
                    imm: None,
                },
                "s_mov_b32",
            ) if src.len() == 1 => {
                r.dst[0] = i.write(reg(*dst)?)?.0;
                r.src[0] = read(i, src[0])?;
            }
            (Fields::Valu(v), _)
                if *v
                    == (Valu {
                        dst: v.dst,
                        src: v.src.clone(),
                        ..Valu::default()
                    })
                    && v.src.len() <= 3 =>
            {
                let Reg::V(d) = reg(v.dst?)? else { return None };
                r.dst[0] = i.write(Reg::V(d))?.0;
                r.width = v.src.len() as u32;
                for (j, &o) in v.src.iter().enumerate() {
                    r.src[j] = read(i, o)?;
                }
            }
            (
                Fields::Image {
                    data: Operand::Vector { reg, dwords },
                    addr,
                    rsrc: Operand::Scalar { dwords: 8, .. },
                    sampler: None,
                    dmask,
                    dim: 1,
                    unorm: true,
                    r128: false,
                    a16: false,
                    d16: false,
                    tfe: false,
                    lwe: false,
                    cache,
                },
                name @ ("image_load" | "image_store"),
            ) if !cache.glc && !cache.slc && !cache.dlc => {
                let [Operand::Vector { reg: xy, dwords: 2 }] = addr.as_slice() else {
                    return None;
                };
                let store = name == "image_store";
                if *dmask == 0
                    || *dmask > 15
                    || dmask.count_ones() != u32::from(*dwords)
                    || (store && *dmask != 15)
                {
                    return None;
                }
                binding(&mut r, n, &res, site, store, 8)?;
                r.width = (*dmask).into();
                r.src[0] = i.read(Reg::V(*xy))?.0.into();
                r.src[1] = i.read(Reg::V(xy.checked_add(1)?))?.0.into();
                for j in 0..*dwords {
                    let v = Reg::V(reg.checked_add(j)?);
                    if store {
                        r.src[2 + j as usize] = i.read(v)?.0.into();
                    } else {
                        r.dst[j as usize] = i.write(v)?.0;
                    }
                }
            }
            (
                Fields::Buffer {
                    data: Some(Operand::Vector { reg, dwords }),
                    addr,
                    soffset: Operand::Const(128),
                    offset,
                    offen,
                    idxen,
                    format: None,
                    lds: false,
                    tfe: false,
                    cache,
                    ..
                },
                name,
            ) if *offen != *idxen
                && !cache.glc
                && !cache.slc
                && !cache.dlc
                && (1..=4).contains(dwords) =>
            {
                let store = name.starts_with("buffer_store_dword");
                if !store && !name.starts_with("buffer_load_dword") {
                    return None;
                }
                binding(&mut r, n, &res, site, store, 4)?;
                if (*offen && r.stride != 1) || (*idxen && r.stride % 4 != 0) {
                    return None;
                }
                r.width = (*dwords).into();
                r.src[0] = read(i, *addr)?;
                r.displacement = (*offset).into();
                for j in 0..*dwords {
                    let v = Reg::V(reg.checked_add(j)?);
                    if store {
                        r.src[1 + j as usize] = i.read(v)?.0.into();
                    } else {
                        r.dst[j as usize] = i.write(v)?.0;
                    }
                }
            }
            _ => return None,
        }
        out.push(r);
    }
    Some(out)
}

// Negative: malformed, zero: other stage, one: fallback, >1: record count.
// SAFETY: data and records are disjoint, valid for len bytes and cap records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn winmac_ssa(
    data: *const u8,
    len: usize,
    records: *mut Record,
    cap: usize,
) -> i32 {
    std::panic::catch_unwind(|| {
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        let Ok(c) = Container::parse(bytes) else {
            return -1;
        };
        let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
            return 0;
        };
        let Ok(programs) = native_programs(part.data) else {
            return -1;
        };
        if !programs.iter().any(|n| n.stage == HwStage::Cs) {
            return 0;
        }
        let [n] = programs.as_slice() else { return 1 };
        let Some(out) = export(n) else { return 1 };
        if out.len() > cap {
            return 1;
        }
        unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), records, out.len()) };
        out.len() as i32
    })
    .unwrap_or(-1)
}

// Only requested for an individual unsupported program. The bulk scan never
// invokes WinMac's translator. Borrow DXIL just for the duration of the sink.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn winmac_fallback(
    data: *const u8,
    len: usize,
    ctx: *mut std::ffi::c_void,
    sink: extern "C" fn(*mut std::ffi::c_void, *const u8, usize) -> bool,
) -> bool {
    std::panic::catch_unwind(|| {
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        match winmac_shader::emit::translate(bytes) {
            Ok(shader) => sink(ctx, shader.dxil.as_ptr(), shader.dxil.len()),
            Err(e) => {
                eprintln!("WinMac: {e}");
                false
            }
        }
    })
    .unwrap_or(false)
}
