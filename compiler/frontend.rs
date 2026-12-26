//! ABI adapter only. WinMac owns container parsing, GFX10 decoding, SSA,
//! system values and descriptor provenance. No call to the DXIL emitter.
use winmac_shader::gfx10::{Fields, Operand, Valu};
use winmac_shader::ir::{Exit, Inst, Reg};
use winmac_shader::native::StageIo;
use winmac_shader::resource::{Resources, Role, Source};
use winmac_shader::{
    Container, FourCC, HwStage, ResourceType, RootType, io, native_programs, range, resource,
};

mod alpha_extra;
mod audit;
mod entity;
mod flow;
mod glare;
mod mesh;
mod vbatch;

// Mirror of Record in compiler.h. Source operands are SSA numbers or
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
    // Zero-based WinMac instruction site, absent on the header and inputs.
    block: u32,
    index: u32,
    packed_xy: u32,
}
const _: () = assert!(size_of::<Record>() == 128);

impl Record {
    fn new(name: &str) -> Option<Self> {
        let mut r = Self {
            block: u32::MAX,
            index: u32::MAX,
            ..Self::default()
        };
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
        Operand::Const(240) => 0.5f32.to_bits(),
        Operand::Literal(n) => n,
        _ => return Some(i.read(reg(o)?)?.0.into()),
    };
    Some((1 << 32) | u64::from(bits))
}
fn binding(
    r: &mut Record,
    n: &winmac_shader::NativeProgram,
    res: &Resources,
    site: resource::Site,
    kind: ResourceType,
    words: u8,
) -> Option<()> {
    let desc = res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)?;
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
        || !(u.kind == kind
            || (kind == ResourceType::Srv
                && (u.kind == ResourceType::Uav
                    || (u.kind == ResourceType::Cbv && r.name.starts_with(b"s_buffer_load")))))
    {
        return None;
    }
    r.table = root.user_data.into();
    r.offset = a.offset;
    r.stride = u.stride;
    Some(())
}
// Shared graph for lowering and coverage. Never transfer machine code,
// register contents or descriptor data into the report.
// Match RegisterValue in compiler.h. Keep implicit reads (including EXEC and
// old VGPRs), which are not interchangeable with decoded ALU operands.
fn register(reg: Reg) -> u32 {
    match reg {
        Reg::S(i) => i.into(),
        Reg::V(i) => 256 + u32::from(i),
        Reg::Scc => 512,
    }
}
fn registers(words: &mut Vec<u32>, regs: &[(Reg, winmac_shader::ir::Value)]) {
    words.push(regs.len() as u32);
    for &(reg, v) in regs {
        words.extend([register(reg), v.0]);
    }
}
// Only materialize reachable decision nodes. Postorder numbering keeps
// shared subexpressions shared, with 0/1 reserved for false/true.
fn conditions(words: &mut Vec<u32>, st: &winmac_shader::structure::Structured) {
    use winmac_shader::structure::{Atom, Bool, LaneExit};
    let mut ids = std::collections::HashMap::from([(Bool::FALSE, 0u32), (Bool::TRUE, 1)]);
    let count = words.len();
    words.push(0);
    let mut roots = vec![];
    for (exit, guards) in st.exits.iter().zip(&st.guards) {
        if let LaneExit::Branch { when, .. } = exit {
            roots.push(*when);
        }
        roots.extend(guards.iter().map(|g| g.unwrap_or(Bool::TRUE)));
    }
    let mut stack = Vec::new();
    for &root in &roots {
        stack.push(root);
        while let Some(node) = stack.pop() {
            if ids.contains_key(&node) {
                continue;
            }
            let (atom, lo, hi) = st.bools.node(node).unwrap();
            if !ids.contains_key(&lo) || !ids.contains_key(&hi) {
                stack.extend([node, lo, hi]);
                continue;
            }
            let (kind, arg) = match atom {
                Atom::Lane(v) => (0, u64::from(v.0)),
                Atom::Uniform(v) => (1, u64::from(v.0)),
                Atom::Phi(v) => (2, u64::from(v.0)),
                Atom::Quad(v) => (3, u64::from(v.0)),
                Atom::Opaque(v) => (4, u64::from(v.0)),
                Atom::Constant(bits) => (5, bits),
            };
            words.extend([kind, arg as u32, (arg >> 32) as u32, ids[&lo], ids[&hi]]);
            ids.insert(node, ids.len() as u32);
        }
    }
    words[count] = ids.len() as u32;
    words.extend(roots.iter().map(|b| ids[b]));
}
type FlowSink = extern "C" fn(*mut std::ffi::c_void, *const u32, usize) -> bool;
struct Report {
    graph: Option<FlowSink>,
    ctx: *mut std::ffi::c_void,
    emit: Option<extern "C" fn(*mut std::ffi::c_void, *const u8, usize, usize)>,
    reason: &'static str,
}
impl Report {
    fn add(&self, name: &str, count: usize) {
        if let Some(f) = self.emit {
            f(self.ctx, name.as_ptr(), name.len(), count)
        }
    }
    fn send_graph(
        &mut self,
        p: &winmac_shader::ir::Program,
        st: Option<&winmac_shader::structure::Structured>,
    ) -> Option<()> {
        // One contiguous transfer, including every incoming
        // edge in WinMac's predecessor order. No borrowed pointers escape.
        if let Some(send) = self.graph {
            let mut words = vec![p.blocks.len() as u32];
            registers(&mut words, &p.inputs);
            let mut names = std::collections::HashMap::new();
            for b in &p.blocks {
                let edges = b.exit.successors();
                words.extend([
                    b.insts.len() as u32,
                    u32::from(matches!(b.exit, Exit::Indirect)),
                    edges.len() as u32,
                ]);
                words.extend(edges.iter().map(|&x| x as u32));
                words.push(b.preds.len() as u32);
                words.extend(b.preds.iter().map(|&x| x as u32));
                words.push(b.phis.len() as u32);
                for phi in &b.phis {
                    assert_eq!(phi.args.len(), b.preds.len());
                    words.extend([register(phi.reg), phi.value.0]);
                    words.extend(phi.args.iter().map(|v| v.0));
                }
                for inst in &b.insts {
                    // Intern once per program. An opcode index equal to the
                    // current dictionary size introduces its UTF-8 bytes.
                    let next = names.len() as u32;
                    let id = *names.entry(inst.name()).or_insert(next);
                    words.push(id);
                    if id == next {
                        words.push(inst.name().len() as u32);
                        words.extend(inst.name().bytes().map(u32::from));
                    }
                    registers(&mut words, &inst.reads);
                    registers(&mut words, &inst.writes);
                }
            }
            if let Some(st) = st {
                conditions(&mut words, st);
            } else {
                words.push(0);
            }
            if send(self.ctx, words.as_ptr(), words.len()) {
                return Some(());
            }
        }
        self.reason = "graph_error";
        self.add(self.reason, 1);
        None
    }
    // Mesh diagnostics: counts refer to static sites, not emitted geometry.
    fn mesh(&mut self, n: &winmac_shader::NativeProgram) -> Option<Vec<Record>> {
        use winmac_shader::structure::Bool;
        if self.emit.is_none()
            && (!matches!(
                n.vgprs,
                9 | 12 | 15 | 16 | 25 | 26 | 32 | 34 | 36 | 40 | 57 | 61 | 63
            ) || !matches!(n.used.len(), 5..=7 | 9..=12))
        {
            return None;
        }
        self.add("vgprs", usize::from(n.vgprs));
        self.add("resources", n.used.len());
        for (name, kind) in [
            ("mesh.srv", ResourceType::Srv),
            ("mesh.uav", ResourceType::Uav),
            ("mesh.cbv", ResourceType::Cbv),
            ("mesh.sampler", ResourceType::Sampler),
        ] {
            self.add(name, n.used.iter().filter(|u| u.kind == kind).count());
        }
        if let StageIo::Ms(ms) = &n.io {
            self.add("mesh.threads", ms.threads as usize);
            self.add("mesh.max_vertices", ms.max_vertices as usize);
            self.add("mesh.max_primitives", ms.max_primitives as usize);
            self.add("mesh.topology", usize::from(ms.topology)); // 1 lines, 2 triangles
            self.add("mesh.lds_bytes", ms.lds_bytes as usize);
            self.add("mesh.outputs", ms.outputs.len());
        }
        let Ok((p, st)) = range::build(&n.code, n.wave64, n.vgprs) else {
            self.add("wave", if n.wave64 { 64 } else { 32 });
            self.add("mesh.ssa_error", 1);
            return None;
        };
        let st = st.as_ref().ok();
        if self.emit.is_none() {
            let records = mesh::export(n, &p, st?)?;
            self.send_graph(&p, st)?;
            return Some(records);
        }
        let res = resource::track(&p, &n.layout, n.stage, st);
        self.analyze(&p, res.as_ref().ok());
        if self.graph.is_some() {
            self.send_graph(&p, st)?;
        }
        self.add("mesh.structured", usize::from(st.is_some()));
        // GS_ALLOC_REQ carries the runtime counts in M0. Other messages
        // must not be mistaken for allocations.
        let requests = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| {
            i.name() == "s_sendmsg" && matches!(i.fields, Fields::Sopp { imm } if imm & 0xf == 9)
        });
        self.add("mesh.alloc_requests", requests.count());
        let Ok(io) = io::raise(&p, n) else {
            self.add("mesh.io_error", 1);
            return None;
        };
        self.add("mesh.inputs", io.inputs.len());
        self.add("mesh.exports", io.exports.len());
        let mut counts = [0; 4];
        let mut guarded = [0; 4];
        let mut empty_positions = 0;
        for export in &io.exports {
            let kind = match export.target {
                io::Target::Position(_) => {
                    empty_positions += usize::from(export.values == [None; 4]);
                    0
                }
                io::Target::Primitive => 1,
                io::Target::Param { .. } => 2,
                io::Target::PrimitiveParam { .. } => 3,
                _ => continue,
            };
            counts[kind] += 1;
            // WinMac guards are additional to the block's lane reach condition.
            // Leave guard counts absent when structurization failed.
            let (block, index) = export.site;
            if let Some(st) = st
                && (st.reach[block] != Bool::TRUE || st.guards[block][index].is_some())
            {
                guarded[kind] += 1;
            }
        }
        self.add("mesh.empty_positions", empty_positions);
        for (i, label) in ["position", "primitive", "param", "primitive_param"]
            .iter()
            .enumerate()
        {
            self.add(&format!("mesh.{label}"), counts[i]);
            if st.is_some() {
                self.add(&format!("mesh.guarded_{label}"), guarded[i]);
            }
        }
        mesh::export(n, &p, st?)
    }
    // Coverage needs the same graph for a rejected graphics program as for
    // compute. Do not decode it a second time on the normal compile path.
    fn graphics_fallback(&mut self, n: &winmac_shader::NativeProgram) {
        if self.emit.is_none() || self.reason == "graph_error" {
            return;
        }
        let built = if n.stage == HwStage::Ps {
            range::build(&n.patched_code(), n.wave64, n.vgprs)
        } else {
            range::build(&n.code, n.wave64, n.vgprs)
        };
        let Ok((p, st)) = built else {
            self.add("analysis.ssa_failed", 1);
            return;
        };
        if st.is_err() {
            self.add("analysis.unstructured", 1);
        }
        let res = resource::track(&p, &n.layout, n.stage, st.as_ref().ok());
        self.analyze(&p, res.as_ref().ok());
        let _ = self.send_graph(&p, st.as_ref().ok());
    }
    fn analyze(&self, p: &winmac_shader::ir::Program, res: Option<&Resources>) {
        use std::collections::BTreeMap;
        let mut counts = BTreeMap::<&str, usize>::new();
        self.add("wave", if p.wave64 { 64 } else { 32 });
        self.add("blocks", p.blocks.len());
        for (index, b) in p.blocks.iter().enumerate() {
            *counts.entry("phis").or_default() += b.phis.len();
            *counts.entry("backward_edges").or_default() += b
                .exit
                .successors()
                .iter()
                .filter(|&&next| next <= index)
                .count();
            *counts.entry("instructions").or_default() += b.insts.len();
            for i in &b.insts {
                if i.name() == "ds_swizzle_b32"
                    && let Fields::Ds {
                        offset0,
                        offset1,
                        gds: false,
                        ..
                    } = i.fields
                {
                    self.add(
                        "swizzle",
                        usize::from(offset0) | (usize::from(offset1) << 8),
                    );
                }
                *counts.entry(i.name()).or_default() += 1;
            }
        }
        if let Some(res) = res {
            for d in &res.descriptors {
                let kind = match &d.source {
                    Source::Loaded { load, .. } => {
                        match res.scalar.iter().find(|(s, _)| s == load).map(|(_, a)| a) {
                            Some(a) if a.param == resource::MEMORY => "desc.memory",
                            Some(a) if a.dynamic.is_some() => "desc.dynamic",
                            Some(_) => "desc.loaded",
                            None => "desc.unknown",
                        }
                    }
                    Source::Built { .. } => "desc.built",
                    Source::Constant(_) => "desc.constant",
                    Source::Phi { .. } => "desc.phi",
                    Source::Select { .. } => "desc.select",
                    Source::Fetched { .. } => "desc.fetched",
                    Source::Lanes { .. } | Source::LanePhi { .. } => "desc.lane",
                };
                *counts.entry(kind).or_default() += 1;
            }
        } else {
            self.add("untracked", 1);
        }
        for (k, n) in counts {
            self.add(k, n);
        }
    }
}
// A loop must have a non-forward edge. Leave the actual loop shape, branch
// roles and phi arguments to the backend's graph matcher.
fn counted_candidate(blocks: &[winmac_shader::ir::Block]) -> bool {
    let (mut scc1, mut scc0, mut backward) = (false, false, false);
    for (index, b) in blocks.iter().enumerate() {
        match b.exit {
            Exit::Branch { taken, not_taken } => {
                match b.insts.last().map(Inst::name) {
                    Some("s_cbranch_scc1") => scc1 = true,
                    Some("s_cbranch_scc0") => scc0 = true,
                    _ => return false,
                }
                backward |= taken <= index || not_taken <= index;
            }
            Exit::Jump(next) => backward |= next <= index,
            Exit::End if index + 1 == blocks.len() => {}
            _ => return false,
        }
    }
    scc1 && scc0 && backward
}
// Fixed-offset initializers either select one local lane or choose between
// two terminal store sequences. Keep the CFG intact, including empty exits.
fn initializer(
    blocks: &[winmac_shader::ir::Block],
    st: &winmac_shader::structure::Structured,
    wave64: bool,
    threads: u32,
) -> Option<()> {
    use winmac_shader::structure::{Atom, Bool, LaneExit};
    let entry = blocks.first()?;
    let LaneExit::Branch {
        when,
        taken: 2,
        not_taken: 1,
    } = st.exits[0]
    else {
        return None;
    };
    if entry.exit
        != (Exit::Branch {
            taken: 2,
            not_taken: 1,
        })
        || st.guards.iter().flatten().any(Option::is_some)
    {
        return None;
    }
    let stores = |b: &winmac_shader::ir::Block| {
        b.insts.iter().all(|i| {
            matches!(
                i.name(),
                "s_mov_b32"
                    | "v_mov_b32"
                    | "s_load_dwordx4"
                    | "s_endpgm"
                    | "buffer_store_dwordx2"
                    | "buffer_store_dwordx3"
                    | "buffer_store_dwordx4"
            )
        }) && b
            .insts
            .iter()
            .any(|i| i.name().starts_with("buffer_store_"))
    };
    let ends = |b: &winmac_shader::ir::Block| {
        b.exit == Exit::End && b.insts.last().is_some_and(|i| i.name() == "s_endpgm")
    };
    let condition = st.bools.node(when)?;
    if wave64 {
        let [_, left, right] = blocks else {
            return None;
        };
        if threads != 1
            || !ends(left)
            || !ends(right)
            || !stores(left)
            || !stores(right)
            || !entry.insts.iter().map(Inst::name).eq([
                "s_mov_b32",
                "s_load_dwordx4",
                "s_buffer_load_dword",
                "s_load_dwordx4",
                "s_cmp_lg_u32",
                "s_cbranch_scc1",
            ])
        {
            return None;
        }
        let cmp = &entry.insts[4];
        let Fields::Sop { src, .. } = &cmp.fields else {
            return None;
        };
        let [word, Operand::Const(129)] = src.as_slice() else {
            return None;
        };
        let scc = cmp.write(Reg::Scc)?;
        return (entry.insts[2].write(reg(*word)?)? == cmp.read(reg(*word)?)?
            && entry.insts[5].read(Reg::Scc)? == scc
            && condition == (Atom::Uniform(scc), Bool::FALSE, Bool::TRUE))
            .then_some(());
    }
    let [first, cmp, branch] = entry.insts.as_slice() else {
        return None;
    };
    let exec = Reg::S(126);
    let mask = cmp.write(exec)?;
    if first.name() != "s_mov_b32"
        || cmp.name() != "v_cmpx_eq_u32"
        || branch.name() != "s_cbranch_execz"
        || branch.read(exec)? != mask
        || condition != (Atom::Lane(mask), Bool::TRUE, Bool::FALSE)
    {
        return None;
    }
    match blocks {
        [_, body, end]
            if threads == 32 && body.exit == Exit::Jump(2) && stores(body) && ends(end) =>
        {
            // The saved mask must reach only the final restore, with no
            // instruction observing the restored EXEC before termination.
            let [restore, _] = end.insts.as_slice() else {
                return None;
            };
            let [(saved @ Reg::S(0..=105), value)] = first.writes.as_slice() else {
                return None;
            };
            if first.read(exec)? != cmp.read(exec)?
                || restore.name() != "s_mov_b32"
                || restore.read(*saved)? != *value
                || restore.write(exec).is_none()
                || entry
                    .insts
                    .iter()
                    .chain(&body.insts)
                    .any(|i| i.read(*saved) == Some(*value))
            {
                return None;
            }
        }
        [_, jump, end, body]
            if threads == 1
                && jump.exit == Exit::Jump(3)
                && jump.insts.len() == 1
                && jump.insts[0].name() == "s_branch"
                && end.insts.len() == 1
                && ends(end)
                && ends(body)
                && stores(body) => {}
        _ => return None,
    }
    Some(())
}
// Moves and shifts can occur between stores. Check each reduced address
// against the full-size SSA, including split XYZ and reused VGPRs.
fn mip_stores(out: &[Record], levels: usize) -> Option<()> {
    let mut images = out.iter().filter(|r| r.name.starts_with(b"image_"));
    let sample = images.next()?;
    let full = images.next()?;
    if !sample.name.starts_with(b"image_sample_l\0")
        || !full.name.starts_with(b"image_store\0")
        || sample.stride != full.stride
        || !out.iter().any(|r| r.name.starts_with(b"ds_swizzle_b32\0"))
    {
        return None;
    }
    for level in 1..levels {
        let store = images.next()?;
        if !store.name.starts_with(b"image_store\0")
            || store.stride != full.stride
            || store.displacement != full.displacement
        {
            return None;
        }
        if levels == 4 && level == 2 {
            // Every sampled channel contributes one lane per 4x4 quadrant
            // of the Wave64 tile. Exclude duplicates and unrelated reads.
            let channels = sample.width.count_ones() as usize;
            let reads = out
                .iter()
                .filter(|r| r.name.starts_with(b"v_readlane_b32\0"));
            if reads.clone().count() != 4 * channels {
                return None;
            }
            for (index, &channel) in store.src[2..2 + channels].iter().enumerate() {
                if store.src[2..2 + index].contains(&channel) {
                    return None;
                }
                let mut lanes = 0u64;
                for r in reads.clone().filter(|r| r.src[0] == channel) {
                    lanes |= 1 << (r.src[1] as u32);
                }
                if lanes != (1 | 1 << 4 | 1 << 32 | 1 << 36) {
                    return None;
                }
            }
        }
        for axis in 0..2 {
            if !out.iter().any(|r| {
                r.name.starts_with(b"v_lshrrev_b32\0")
                    && u64::from(r.dst[0]) == store.src[axis]
                    && r.width == 2
                    && r.src[0] == (1 << 32 | level as u64)
                    && r.src[1] == full.src[axis]
            }) {
                return None;
            }
        }
    }
    images.next().is_none().then_some(())
}
// The sampler words are checked at the sample site. Only TrailMap's
// four-level RG chain uses a literal LOD and one reciprocal for both axes.
fn four_level_sampler(n: &winmac_shader::NativeProgram, out: &mut [Record]) -> Option<()> {
    let mut samplers = n.used.iter().filter(|u| u.kind == ResourceType::Sampler);
    let sampler = samplers.next()?;
    if samplers.next().is_some() || sampler.root != RootType::ImmediateSampler {
        return None;
    }
    if sampler.slot == 11 {
        // Only the validated slot-6 path may export a folded literal LOD.
        let sample = out
            .iter()
            .find(|r| r.name.starts_with(b"image_sample_l\0"))?;
        return (sample.src[2] <= u64::from(u32::MAX)).then_some(());
    }
    if sampler.slot != 6 || sampler.lower_bound != 3 || sampler.dwords != 4 {
        return None;
    }
    let index = out
        .iter()
        .position(|r| r.name.starts_with(b"image_sample_l\0"))?;
    let (prior, images) = out.split_at_mut(index);
    let sample = images.first_mut()?;
    if (sample.table, sample.offset, sample.stride, sample.width) != (4, 0, 0, 3) {
        return None;
    }
    let reciprocal = prior.iter().find(|r| {
        r.name.starts_with(b"s_buffer_load_dword\0")
            && (r.table, r.offset, r.displacement, r.stride) == (4, 160, 0, 0)
    })?;
    for &axis in &sample.src[..2] {
        if !prior.iter().any(|r| {
            r.name.starts_with(b"v_mul_legacy_f32\0")
                && r.width == 2
                && u64::from(r.dst[0]) == axis
                && r.src[0] == u64::from(reciprocal.dst[0])
        }) {
            return None;
        }
    }
    let level = prior.iter().find(|r| {
        r.name.starts_with(b"v_mov_b32\0")
            && r.width == 1
            && u64::from(r.dst[0]) == sample.src[2]
            && r.src[0] == (1 << 32 | u64::from(3.0f32.to_bits()))
    })?;
    sample.src[2] = level.src[0];
    Some(())
}
fn export(
    n: &winmac_shader::NativeProgram,
    report: &mut Report,
    flow_only: bool,
) -> Option<Vec<Record>> {
    report.reason = "ssa";
    let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
    let st = st.ok();
    let tracked = resource::track(&p, &n.layout, n.stage, st.as_ref()).ok();
    if report.emit.is_some() {
        report.analyze(&p, tracked.as_ref());
        report.send_graph(&p, st.as_ref())?;
    }
    report.reason = "structure";
    let st = st.as_ref()?;
    let specialized = if flow_only {
        None
    } else {
        specialized_compute(n, report, &p, st, tracked.as_ref())
    };
    let out = specialized.or_else(|| {
        let res = tracked.as_ref()?;
        let reason = report.reason;
        let result = flow::export(n, &p, st, res, report);
        if result.is_none() {
            // Preserve the historical first blocker alongside the general pass's blocker.
            if let Some(emit) = report.emit {
                let key = format!("flow.reject.{}", report.reason);
                emit(report.ctx, key.as_ptr(), key.len(), 1);
            }
            report.reason = reason;
        }
        result
    })?;
    if report.emit.is_none() {
        report.send_graph(&p, Some(st))?;
    }
    Some(out)
}

fn specialized_compute(
    n: &winmac_shader::NativeProgram,
    report: &mut Report,
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    tracked: Option<&Resources>,
) -> Option<Vec<Record>> {
    report.reason = "geometry";
    let StageIo::Cs(cs) = &n.io else { return None };
    let [threads, rows, 1] = cs.threads else {
        return None;
    };
    if n.wave64 {
        let specialized = match (cs.threads, cs.rsrc2) {
            ([4, 16, 1], 2444) => tile_fill::export(n, p, st, tracked),
            ([64, 1, 1], 138 | 142 | 2442) => d16::export(n, p, st, tracked),
            _ => None,
        };
        if let Some(out) = specialized {
            return Some(out);
        }
    }
    report.reason = "control-flow";
    let blocks = &p.blocks;
    let counted = counted_candidate(blocks);
    let init = rows == 1
        && matches!(blocks.len(), 3 | 4)
        && initializer(blocks, st, n.wave64, threads).is_some();
    // A terminal EXEC guard only skips the side-effecting tail. No joins
    // carrying values, mask restoration, wave operations or divergent barriers.
    let guarded = match blocks.as_slice() {
        _ if counted || init => false,
        [b] if b.exit == Exit::End => false,
        [a, b, end]
            if a.exit
                == (Exit::Branch {
                    taken: 2,
                    not_taken: 1,
                })
                && b.exit == Exit::Jump(2)
                && end.exit == Exit::End
                && end.insts.len() == 1
                && a.insts.last()?.name() == "s_cbranch_execz"
                && matches!(
                    a.insts.iter().rev().nth(1)?.name(),
                    "v_cmpx_gt_u32" | "s_and_saveexec_b64"
                ) =>
        {
            true
        }
        _ => return None,
    };
    if (!counted && blocks.iter().any(|b| !b.phis.is_empty()))
        || blocks.last()?.exit != Exit::End
        || blocks.last()?.insts.last()?.name() != "s_endpgm"
    {
        return None;
    }
    report.reason = "structure";

    // Use WinMac's structured per-lane condition, including both halves
    // of Wave64. The terminal branch must skip iff either comparison fails.
    let mut bounds = None;
    if guarded && blocks[0].insts.iter().rev().nth(1)?.name() == "s_and_saveexec_b64" {
        use winmac_shader::structure::{Atom, Bool, LaneExit};
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = st.exits[0]
        else {
            return None;
        };
        let (Atom::Lane(x), Bool::TRUE, next) = st.bools.node(when)? else {
            return None;
        };
        let (Atom::Lane(y), Bool::TRUE, Bool::FALSE) = st.bools.node(next)? else {
            return None;
        };
        if st.guards[1].iter().any(Option::is_some) {
            return None;
        }
        bounds = Some((x, y));
    }
    report.reason = "resource";
    let res = tracked?;
    report.reason = "io";
    let io = io::raise(p, n).ok()?;
    let mut output = None;
    let mut mip_levels = 0;
    let local = if init {
        let [(id, io::Input::ThreadIdInGroup(0))] = io.inputs.as_slice() else {
            return None;
        };
        Some(*id)
    } else {
        None
    };
    let mut header = Record::new("compute")?;
    header.width = threads;
    header.stride = rows;
    let mut out = vec![header];
    for (v, input) in io.inputs {
        let mut r = Record::new(match input {
            io::Input::GroupId(2) => "group_z",
            io::Input::ThreadIdInGroup(2) => "local_z",
            io::Input::GroupId(0) => "group",
            io::Input::GroupId(1) => "group_y",
            io::Input::ThreadIdInGroup(1) => "local_y",
            io::Input::ThreadIdInGroup(0) => "local",
            _ => return None,
        })?;
        r.dst[0] = v.0;
        out.push(r);
    }
    report.reason = "root";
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
    for (block, b) in blocks.iter().enumerate() {
        for (index, i) in b.insts.iter().enumerate() {
            report.reason = i.name();
            let site = (block, index);
            let mut r = Record::new(i.name())?;
            r.block = block as u32;
            r.index = index as u32;
            let terminal = index + 1 == b.insts.len();
            match (&i.fields, i.name()) {
                (Fields::Sopp { .. }, "s_branch")
                    if (counted || init) && terminal && matches!(b.exit, Exit::Jump(_)) =>
                {
                    continue;
                }
                (Fields::Sopp { .. }, "s_cbranch_scc1" | "s_cbranch_scc0")
                    if (counted || init) && terminal && matches!(b.exit, Exit::Branch { .. }) =>
                {
                    r.src[0] = i.read(Reg::Scc)?.0.into();
                }
                (
                    Fields::Sop {
                        dst: None,
                        src,
                        imm: None,
                    },
                    name @ ("s_cmp_eq_u32" | "s_cmp_lg_u32"),
                ) if src.len() == 2
                    && ((counted && name == "s_cmp_eq_u32")
                        || (init && name == "s_cmp_lg_u32")) =>
                {
                    r.dst[0] = i.write(Reg::Scc)?.0;
                    r.src[0] = read(i, src[0])?;
                    r.src[1] = read(i, src[1])?;
                }
                (Fields::Sopp { imm: 0 }, "s_endpgm") if terminal && b.exit == Exit::End => {
                    break;
                }
                (Fields::Sop { .. }, "s_mov_b32")
                    if init && threads == 32 && matches!(site, (0, 0) | (2, 0)) =>
                {
                    continue;
                }
                (Fields::Sopp { .. }, "s_cbranch_execz") if init && block == 0 && terminal => {
                    r.src[0] = i.read(Reg::S(126))?.0.into();
                }
                (Fields::Sopp { .. }, "s_cbranch_execz") if guarded && block == 0 && terminal => {
                    if let Some((x, y)) = bounds {
                        r.src[0] = x.0.into();
                        r.src[1] = y.0.into();
                    } else {
                        continue;
                    }
                }
                (Fields::Sop { .. }, "s_and_b64") if bounds.is_some() && block == 0 => continue,
                (Fields::Sop { .. }, "s_and_saveexec_b64")
                    if bounds.is_some() && block == 0 && index + 2 == b.insts.len() =>
                {
                    continue;
                }
                // Static descriptor loads are represented by their binding at use.
                // Their bits are never made available as arithmetic operands.
                (Fields::Smem { .. }, "s_load_dwordx4" | "s_load_dwordx8")
                    if res.descriptors.iter().any(
                        |d| matches!(d.source, Source::Loaded{load,first:0} if load==site),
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
                    // Mipmap4 array schedules can insert s_mov_b32 null, 0
                    // between lane reads. Keep the site in the graph only.
                    if mip_levels == 4
                        && *dst
                            == (Operand::Scalar {
                                code: 125,
                                dwords: 1,
                            })
                        && src[0] == Operand::Const(128)
                        && i.reads.is_empty()
                        && i.writes.is_empty()
                    {
                        continue;
                    }
                    r.dst[0] = i.write(reg(*dst)?)?.0;
                    r.src[0] = read(i, src[0])?;
                }
                (
                    Fields::Smem {
                        data: Some(Operand::Scalar { code, dwords }),
                        base: Operand::Scalar { dwords: 4, .. },
                        offset,
                        soffset: Operand::Scalar { code: 125, .. },
                        cache,
                    },
                    "s_buffer_load_dword" | "s_buffer_load_dwordx2" | "s_buffer_load_dwordx4",
                ) if *offset >= 0
                    && offset % 4 == 0
                    && (1..=4).contains(dwords)
                    && !cache.glc
                    && !cache.slc
                    && !cache.dlc =>
                {
                    if init && *offset != 0 {
                        return None;
                    }
                    binding(
                        &mut r,
                        n,
                        res,
                        site,
                        if init {
                            ResourceType::Cbv
                        } else {
                            ResourceType::Srv
                        },
                        4,
                    )?;
                    r.width = (*dwords).into();
                    r.displacement = *offset as u32;
                    for j in 0..*dwords {
                        r.dst[j as usize] = i.write(Reg::S(code.checked_add(j)?))?.0;
                    }
                }
                (
                    Fields::Sop {
                        dst: Some(dst),
                        src,
                        imm: None,
                    },
                    "s_mul_i32" | "s_add_i32" | "s_sub_i32" | "s_and_b32" | "s_or_b32"
                    | "s_xor_b32" | "s_lshr_b32" | "s_lshl_b32" | "s_min_u32" | "s_max_u32",
                ) if src.len() == 2 => {
                    r.dst[0] = i.write(reg(*dst)?)?.0;
                    r.width = 2;
                    for (j, &o) in src.iter().enumerate() {
                        r.src[j] = read(i, o)?;
                    }
                }
                (
                    Fields::Sop {
                        dst: Some(dst),
                        src,
                        imm: Some(imm),
                    },
                    "s_movk_i32",
                ) if src.is_empty() => {
                    r.dst[0] = i.write(reg(*dst)?)?.0;
                    r.src[0] = (1u64 << 32) | u64::from(*imm as i16 as i32 as u32);
                }
                (
                    Fields::Ds {
                        dst: Some(Operand::Vector { reg: d, dwords: 1 }),
                        addr: Some(Operand::Vector { reg: a, dwords: 1 }),
                        data,
                        offset0: 31,
                        offset1: mask @ (4 | 32 | 36 | 8 | 64 | 72),
                        gds: false,
                    },
                    "ds_swizzle_b32",
                ) if data.is_empty()
                    && n.wave64
                    && threads == 8
                    && rows == 8
                    && blocks.len() == 1 =>
                {
                    r.dst[0] = i.write(Reg::V(*d))?.0;
                    r.src[0] = i.read(Reg::V(*a))?.0.into();
                    r.width = (*mask / 4).into();
                    if matches!(r.width, 2 | 16 | 18) && mip_levels < 3 {
                        mip_levels = b.insts.iter().filter(|i| i.name() == "image_store").count();
                        if !matches!(mip_levels, 3 | 4) {
                            return None;
                        }
                    }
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
                    // Preserve both SSA halves of VCC; whether the comparison
                    // folds depends on the backend's texture format contract.
                    let vcc = Operand::Scalar {
                        code: 106,
                        dwords: 2,
                    };
                    if i.name() == "v_cmp_gt_f32"
                        && n.wave64
                        && v.dst == Some(vcc)
                        && v.src.len() == 2
                    {
                        r.dst[0] = i.write(Reg::S(106))?.0;
                        r.dst[1] = i.write(Reg::S(107))?.0;
                    } else if i.name() == "v_cndmask_b32" && n.wave64 && v.src.get(2) == Some(&vcc)
                    {
                        let Reg::V(d) = reg(v.dst?)? else { return None };
                        r.dst[0] = i.write(Reg::V(d))?.0;
                        r.src[0] = read(i, v.src[0])?;
                        r.src[1] = read(i, v.src[1])?;
                        r.src[2] = i.read(Reg::S(106))?.0.into();
                        r.src[3] = i.read(Reg::S(107))?.0.into();
                        r.width = 4;
                        out.push(r);
                        continue;
                    } else if i.name() == "v_readlane_b32" {
                        // Only the fourth mip of a single Wave64 8x8 tile.
                        // The generic operand loop tags the inline lane ID.
                        let [
                            Operand::Vector {
                                reg: src,
                                dwords: 1,
                            },
                            Operand::Const(128 | 132 | 160 | 164),
                        ] = v.src.as_slice()
                        else {
                            return None;
                        };
                        let dst @ Reg::S(_) = reg(v.dst?)? else {
                            return None;
                        };
                        if mip_levels != 4
                            || i.writes.len() != 1
                            || !matches!(i.reads.as_slice(), [(Reg::V(v), _), (Reg::S(126), _), (Reg::S(127), _)] if v == src)
                        {
                            return None;
                        }
                        r.dst[0] = i.write(dst)?.0;
                    } else if i.name() == "v_readfirstlane_b32"
                        && threads == 1
                        && rows == 1
                        && !guarded
                        && !counted
                        && v.src.len() == 1
                    {
                        r.dst[0] = i.write(reg(v.dst?)?)?.0;
                    } else if i.name() == "v_cmp_gt_u32"
                        && bounds.is_some()
                        && block == 0
                        && v.src.len() == 2
                    {
                        let Operand::Scalar { code, dwords: 2 } = v.dst? else {
                            return None;
                        };
                        r.dst[0] = i.write(Reg::S(code))?.0;
                    } else if init && i.name() == "v_cmpx_eq_u32" {
                        let [Operand::Const(128), x] = v.src.as_slice() else {
                            return None;
                        };
                        if v.dst
                            != Some(Operand::Scalar {
                                code: 126,
                                dwords: 1,
                            })
                            || i.read(reg(*x)?)? != local?
                        {
                            return None;
                        }
                        r.dst[0] = i.write(Reg::S(126))?.0;
                    } else if i.name() == "v_cmpx_gt_u32" {
                        if !guarded
                            || block != 0
                            || index + 2 != b.insts.len()
                            || !matches!(v.dst, Some(Operand::Scalar { code: 126, .. }))
                            || v.src.len() != 2
                        {
                            return None;
                        }
                    } else {
                        let Reg::V(d) = reg(v.dst?)? else { return None };
                        r.dst[0] = i.write(Reg::V(d))?.0;
                    }
                    r.width = v.src.len() as u32;
                    for (j, &o) in v.src.iter().enumerate() {
                        r.src[j] = read(i, o)?;
                    }
                    if i.name() == "v_fmac_f32" {
                        // The old destination is an arithmetic input, not
                        // merely the dependency of a masked VGPR write.
                        let dst = reg(v.dst?)?;
                        if r.width != 2 || i.writes.len() != 1 {
                            return None;
                        }
                        r.src[2] = i.read(dst)?.0.into();
                        r.width = 3;
                    }
                }
                (
                    Fields::Image {
                        data: Operand::Vector { reg, dwords },
                        addr,
                        rsrc: Operand::Scalar { dwords: 8, .. },
                        sampler,
                        dmask,
                        dim: dim @ (1 | 5),
                        unorm,
                        r128: false,
                        a16,
                        d16: false,
                        tfe: false,
                        lwe: false,
                        cache,
                    },
                    name @ ("image_load" | "image_store" | "image_sample_l" | "image_sample_lz"),
                ) if !cache.glc && !cache.slc && !cache.dlc => {
                    // An A16 2D store packs both coordinates in one VGPR.
                    // Keep the operand intact; lowering must prove it is zero.
                    let (xy, row, layer, count) = match addr.as_slice() {
                        [Operand::Vector { reg, dwords: 1 }]
                            if *a16
                                && *dim == 1
                                && name == "image_store"
                                && threads == 1
                                && rows == 1
                                && blocks.len() == 1 =>
                        {
                            r.packed_xy = 1;
                            (*reg, *reg, None, 2)
                        }
                        _ if *a16 => return None,
                        [Operand::Vector { reg, dwords }] => {
                            (*reg, reg.checked_add(1)?, reg.checked_add(2), *dwords)
                        }
                        [
                            Operand::Vector { reg: x, dwords: 1 },
                            Operand::Vector { reg: y, dwords: 1 },
                        ] => (*x, *y, None, 2),
                        // Only the reduced array stores may split XYZ.
                        // Its layer is a separate operand, not necessarily X+2.
                        [
                            Operand::Vector { reg: x, dwords: 1 },
                            Operand::Vector { reg: y, dwords: 1 },
                            Operand::Vector { reg: z, dwords: 1 },
                        ] if name == "image_store"
                            && *dim == 5
                            && n.wave64
                            && cs.threads == [8, 8, 1]
                            && blocks.len() == 1
                            && (index + 2 == b.insts.len()
                                || (mip_levels == 3 && index + 3 == b.insts.len())
                                || (mip_levels == 4
                                    && out
                                        .iter()
                                        .any(|r| r.name.starts_with(b"image_store\0")))) =>
                        {
                            mip_levels = mip_levels.max(2);
                            (*x, *y, Some(*z), 3)
                        }
                        _ => return None,
                    };
                    let sample = name.starts_with("image_sample");
                    let array = *dim == 5;
                    if count != 2 + u8::from(array) + u8::from(name == "image_sample_l")
                        || *unorm == sample
                        || sampler.is_some() != sample
                    {
                        return None;
                    }
                    if sample {
                        // Immediate clamp-to-edge, linear min/mag, point mip, zero bias.
                        let d = res
                            .descriptors
                            .iter()
                            .find(|d| d.role == Role::Sampler && d.site == site)?;
                        if !matches!(&d.source, Source::Constant(words) if words.as_slice()==[146,12582912,340787200,0])
                        {
                            return None;
                        }
                        if name == "image_sample_l" {
                            r.src[2] = i.read(Reg::V(xy.checked_add(count - 1)?))?.0.into();
                        }
                    }
                    if array {
                        r.displacement = i.read(Reg::V(layer?))?.0;
                        if !sample && name != "image_store" {
                            return None;
                        }
                    }

                    let store = name == "image_store";
                    if *dmask == 0
                        || *dmask > 15
                        || dmask.count_ones() != u32::from(*dwords)
                        || (store && *dmask != 15)
                    {
                        return None;
                    }
                    binding(
                        &mut r,
                        n,
                        res,
                        site,
                        if store {
                            ResourceType::Uav
                        } else {
                            ResourceType::Srv
                        },
                        8,
                    )?;
                    r.stride = u32::from(array);
                    r.width = (*dmask).into();
                    r.src[0] = i.read(Reg::V(xy))?.0.into();
                    r.src[1] = i.read(Reg::V(row))?.0.into();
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
                ) if (if init {
                    !*offen && !*idxen && offset % 4 == 0
                } else {
                    *offen != *idxen || (!*offen && !*idxen && threads == 1 && rows == 1)
                }) && !cache.glc
                    && !cache.slc
                    && !cache.dlc
                    && (1..=4).contains(dwords) =>
                {
                    // Preserve all four VGPRs. Only the backend's identity R32Uint
                    // output contract permits storing X as a single dword.
                    let formatted = name == "buffer_store_format_xyzw"
                        && !init
                        && !counted
                        && rows == 1
                        && *dwords == 4
                        && !*offen
                        && *offset == 0
                        && i.writes.is_empty();
                    let store = formatted
                        || name.starts_with("buffer_store_dword")
                        || (name == "buffer_atomic_add" && *dwords == 1 && i.writes.is_empty());
                    if !store
                        && !name.starts_with("buffer_load_dword")
                        && !(name == "buffer_load_format_x"
                            && *dwords == 1
                            && threads == 1
                            && rows == 1)
                    {
                        return None;
                    }
                    binding(
                        &mut r,
                        n,
                        res,
                        site,
                        if store {
                            ResourceType::Uav
                        } else {
                            ResourceType::Srv
                        },
                        4,
                    )?;
                    if init {
                        let key = (r.table, r.offset);
                        if r.stride != 1 || output.replace(key).is_some_and(|prev| prev != key) {
                            return None;
                        }
                    }
                    if (formatted && r.stride != 4)
                        || (*offen && r.stride != 1)
                        || (*idxen && r.stride % 4 != 0)
                    {
                        return None;
                    }
                    r.width = (*dwords).into();
                    r.src[0] = if *offen || *idxen {
                        read(i, *addr)?
                    } else {
                        1u64 << 32
                    };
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
    }
    if mip_levels != 0 {
        report.reason = "image_store";
        mip_stores(&out, mip_levels)?;
        if mip_levels == 4 {
            report.reason = "image_sample_l";
            four_level_sampler(n, &mut out)?;
        }
    }
    // A header alone collides with the fallback sentinel.
    if out.len() == 1 {
        report.reason = "no-body";
        return None;
    }
    Some(out)
}

// Exact decoded forms and SSA checks shared by tile fills and pixel specializations.
mod pixel_ops {
    use super::{Fields, Inst, Operand, Reg, Valu};
    pub(super) type Definitions = std::collections::BTreeMap<Reg, winmac_shader::ir::Value>;

    // Verify every reaching definition, including both halves of EXEC, SCC
    // and implicit FMAC accumulators. Each successor inherits its own copy.
    pub(super) fn check(
        insts: &[Inst],
        ops: &[(&str, Fields)],
        mut defs: Definitions,
    ) -> Option<Definitions> {
        if insts.len() != ops.len() {
            return None;
        }
        for (i, (name, fields)) in insts.iter().zip(ops) {
            if i.name() != *name
                || &i.fields != fields
                || i.reads.iter().any(|(r, id)| defs.get(r) != Some(id))
            {
                return None;
            }
            defs.extend(i.writes.iter().copied());
        }
        Some(defs)
    }

    pub(super) fn s(code: u8, dwords: u8) -> Operand {
        Operand::Scalar { code, dwords }
    }
    pub(super) fn v(reg: u8) -> Operand {
        Operand::Vector { reg, dwords: 1 }
    }
    pub(super) fn sop(dst: Operand, src: &[Operand]) -> Fields {
        Fields::Sop {
            dst: Some(dst),
            src: src.to_vec(),
            imm: None,
        }
    }
    pub(super) fn valu(dst: Operand, src: &[Operand]) -> Fields {
        Fields::Valu(Valu {
            dst: Some(dst),
            src: src.to_vec(),
            ..Valu::default()
        })
    }
    pub(super) fn load(data: Operand, base: Operand, offset: i32) -> Fields {
        Fields::Smem {
            data: Some(data),
            base,
            offset,
            soffset: s(125, 1),
            cache: Default::default(),
        }
    }
}

// D16 is register packing, not a byte-copy guarantee. A blit requires
// independently verified identity integer views and nonwrapping ranges.
mod d16 {
    use super::*;
    use Operand::Const;
    use pixel_ops::{check, load, s, sop, v, valu};
    use winmac_shader::ir::Program;
    use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

    // Header displacement. C is the CBV in dwords, x the global lane,
    // y the group row. Pairs below are (source, destination) element indices.
    #[derive(Clone, Copy, PartialEq)]
    enum Variant {
        Bytes = 1,  // 4x < C2; (4x + (C1,C0)) >> 2
        Blocks = 2, // 4x < C2; (4x + 8*(C1,C0)) >> 2
        Pairs = 3,  // x < 2*C1; (4x + 8*(C2,C0)) >> 2
        Rows = 4,   // 4x < C3; (4x + 8*(C1,C0) + ((C6+y)*C5+C7,y*C3)) >> 2
    }

    fn guarded(p: &Program, st: &Structured) -> Option<()> {
        let [entry, body, end] = p.blocks.as_slice() else {
            return None;
        };
        let [
            LaneExit::Branch {
                when,
                taken: 2,
                not_taken: 1,
            },
            LaneExit::Jump(2),
            LaneExit::End,
        ] = st.exits.as_slice()
        else {
            return None;
        };
        if entry.exit
            != (Exit::Branch {
                taken: 2,
                not_taken: 1,
            })
            || body.exit != Exit::Jump(2)
            || end.exit != Exit::End
            || !entry.preds.is_empty()
            || body.preds != [0]
            || end.preds != [0, 1]
            || p.blocks.iter().any(|b| !b.phis.is_empty())
            || !st.discards.is_empty()
            || st.guards.iter().flatten().any(Option::is_some)
            || st.reach[0] != Bool::TRUE
            || st.reach[2] != Bool::TRUE
        {
            return None;
        }
        let cmp = entry.insts.iter().rev().nth(1)?;
        let active = Atom::Lane(cmp.write(Reg::S(126))?);
        if st.bools.node(*when)? != (active, Bool::TRUE, Bool::FALSE)
            || st.bools.node(st.reach[1])? != (active, Bool::FALSE, Bool::TRUE)
        {
            return None;
        }
        for exec in [Reg::S(126), Reg::S(127)] {
            let mask = cmp.write(exec)?;
            if entry.insts.last()?.read(exec)? != mask
                || body.insts.iter().any(|i| {
                    matches!(i.fields, Fields::Buffer { .. }) && i.read(exec) != Some(mask)
                })
            {
                return None;
            }
        }
        Some(())
    }

    fn access(data: u8, addr: u8, base: u8) -> Fields {
        Fields::Buffer {
            data: Some(Operand::Vector {
                reg: data,
                dwords: 2,
            }),
            addr: v(addr),
            rsrc: s(base, 4),
            soffset: Const(128),
            offset: 0,
            offen: false,
            idxen: true,
            format: None,
            lds: false,
            tfe: false,
            cache: Default::default(),
        }
    }

    // A single zero store. Save the base before s5 becomes the high half
    // of the table address. The limit is in lanes, not bytes or blocks.
    fn zero(n: &winmac_shader::NativeProgram, p: &Program, res: &Resources) -> Option<Vec<Record>> {
        let [entry, body, end] = p.blocks.as_slice() else {
            return None;
        };
        let setup = [
            ("v_lshl_add_u32", valu(v(0), &[s(7, 1), Const(134), v(0)])),
            ("s_mov_b32", sop(s(2, 1), &[s(5, 1)])),
            ("v_cmpx_gt_u32", valu(s(126, 2), &[s(6, 1), v(0)])),
            ("s_cbranch_execz", Fields::Sopp { imm: 12 }),
        ];
        let ops = [
            ("s_mov_b32", sop(s(5, 1), &[Const(128)])),
            ("v_lshlrev_b32", valu(v(0), &[Const(130), v(0)])),
            ("s_load_dwordx4", load(s(4, 4), s(4, 2), 0)),
            ("v_mov_b32", valu(v(1), &[Const(128)])),
            ("v_lshl_add_u32", valu(v(0), &[s(2, 1), Const(131), v(0)])),
            ("v_lshrrev_b32", valu(v(2), &[Const(130), v(0)])),
            ("v_mov_b32", valu(v(0), &[Const(128)])),
            ("buffer_store_format_d16_xyzw", access(0, 2, 4)),
        ];
        let inputs = p.inputs.iter().copied().collect();
        let defs = check(&entry.insts, &setup, inputs)?;
        let defs = check(&body.insts, &ops, defs)?;
        check(&end.insts, &[("s_endpgm", Fields::Sopp { imm: 0 })], defs)?;
        let store = &body.insts[7];
        for (reg, site) in [(0, 6), (1, 3), (2, 5)] {
            if store.read(Reg::V(reg))? != body.insts[site].write(Reg::V(reg))? {
                return None;
            }
        }
        let [table, roots] = n.layout.as_slice() else {
            return None;
        };
        let [dst, cb] = n.used.as_slice() else {
            return None;
        };
        for (root, used, kind, ty, user, words, stride) in [
            (table, dst, ResourceType::Uav, RootType::Table, 4, 1, 4),
            (roots, cb, ResourceType::Cbv, RootType::Constants, 5, 2, 0),
        ] {
            if (
                root.root,
                root.user_data,
                root.sgprs,
                root.table_offset_dwords,
            ) != (ty, user, words, 0)
                || (
                    used.kind,
                    used.root,
                    used.user_data,
                    used.table_offset_dwords,
                ) != (kind, ty, user, 0)
                || (used.slot, used.lower_bound, used.stride, used.dwords)
                    != (root.slot, root.base_register, stride, 4)
            {
                return None;
            }
        }
        let io = io::raise(p, n).ok()?;
        let input = |reg| p.inputs.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id);
        if io.inputs
            != [
                (input(Reg::S(7))?, io::Input::GroupId(0)),
                (input(Reg::V(0))?, io::Input::ThreadIdInGroup(0)),
            ]
            || !io.exports.is_empty()
            || !io.interps.is_empty()
            || table.slot == roots.slot
            || res.params
                != [
                    (input(Reg::S(4))?, 0, 0),
                    (input(Reg::S(5))?, 1, 0),
                    (input(Reg::S(6))?, 1, 1),
                ]
            || res.scalar.len() != 1
            || res.scalar[0].0 != (1, 2)
            || res.descriptors.len() != 1
            || !store.writes.is_empty()
        {
            return None;
        }
        let mut header = Record::new("d16_zero")?;
        header.width = 64;
        header.stride = 1;
        header.table = roots.user_data.into();
        let mut out = Record::new(store.name())?;
        binding(&mut out, n, res, (1, 7), ResourceType::Uav, 4)?;
        out.block = 1;
        out.index = 7;
        out.width = 2;
        Some(vec![header, out])
    }

    fn code(p: &Program, variant: Variant) -> Option<()> {
        use Variant::*;
        let [entry, body, end] = p.blocks.as_slice() else {
            return None;
        };
        let scalar = |name, dst, a, b| (name, sop(s(dst, 1), &[s(a, 1), b]));
        let mov = |dst, src| ("s_mov_b32", sop(s(dst, 1), &[s(src, 1)]));
        let desc = |dst, offset| ("s_load_dwordx4", load(s(dst, 4), s(4, 2), offset));
        let cbv =
            |dst, base, offset| ("s_buffer_load_dwordx4", load(s(dst, 4), s(base, 4), offset));
        let mut setup = vec![mov(2, 5), ("s_mov_b32", sop(s(5, 1), &[Const(128)]))];
        if variant == Pairs {
            setup.extend([
                ("v_lshl_add_u32", valu(v(0), &[s(2, 1), Const(134), v(0)])),
                desc(8, 64),
                cbv(0, 8, 0),
                scalar("s_lshl_b32", 1, 1, Const(129)),
            ]);
        } else {
            let base = if variant == Rows { 12 } else { 8 };
            setup.extend([
                scalar("s_lshl_b32", 0, 2, Const(134)),
                desc(base, 64),
                ("v_add_lshl_u32", valu(v(0), &[v(0), s(0, 1), Const(130)])),
            ]);
            if variant == Rows {
                setup.push(mov(7, 6));
            }
            setup.push(cbv(8, base, 0));
        }
        let (limit, skip) = match variant {
            Bytes => (10, 15),
            Blocks => (10, 17),
            Pairs => (1, 17),
            Rows => (11, 25),
        };
        setup.extend([
            ("v_cmpx_gt_u32", valu(s(126, 2), &[s(limit, 1), v(0)])),
            ("s_cbranch_execz", Fields::Sopp { imm: skip }),
        ]);
        let defs = check(&entry.insts, &setup, p.inputs.iter().copied().collect())?;
        let data = if variant == Pairs { 0 } else { 1 };
        let read = |addr, base| ("buffer_load_format_d16_xyzw", access(data, addr, base));
        let write = |addr, base| ("buffer_store_format_d16_xyzw", access(data, addr, base));
        let quarter = |r| ("v_lshrrev_b32", valu(v(r), &[Const(130), v(r)]));
        let add = |dst, src| ("v_add_nc_u32", valu(v(dst), &[s(src, 1), v(0)]));
        let scaled = |dst, src, x| {
            (
                "v_lshl_add_u32",
                valu(v(dst), &[s(src, 1), Const(131), v(x)]),
            )
        };
        let ops = match variant {
            Bytes | Blocks => vec![
                desc(0, 32),
                if variant == Bytes {
                    add(1, 9)
                } else {
                    scaled(1, 9, 0)
                },
                if variant == Bytes {
                    add(0, 8)
                } else {
                    scaled(0, 8, 0)
                },
                quarter(1),
                quarter(0),
                read(1, 0),
                desc(0, 0),
                write(0, 0),
            ],
            Pairs => vec![
                desc(8, 32),
                ("v_lshlrev_b32", valu(v(2), &[Const(130), v(0)])),
                desc(4, 0),
                scaled(0, 2, 2),
                scaled(2, 0, 2),
                quarter(0),
                quarter(2),
                read(0, 8),
                write(2, 4),
            ],
            Rows => vec![
                cbv(12, 12, 20),
                desc(0, 32),
                scalar("s_lshl_b32", 6, 9, Const(131)),
                scalar("s_add_i32", 10, 13, s(7, 1)),
                scalar("s_mul_i32", 10, 10, s(12, 1)),
                scalar("s_add_i32", 9, 14, s(10, 1)),
                scalar("s_add_i32", 9, 9, s(6, 1)),
                add(1, 9),
                quarter(1),
                read(1, 0),
                desc(0, 0),
                scalar("s_lshl_b32", 4, 8, Const(131)),
                scalar("s_mul_i32", 5, 11, s(7, 1)),
                scalar("s_add_i32", 5, 5, s(4, 1)),
                add(0, 5),
                quarter(0),
                write(0, 0),
            ],
        };
        let defs = check(&body.insts, &ops, defs)?;
        check(&end.insts, &[("s_endpgm", Fields::Sopp { imm: 0 })], defs)?;
        let load = body
            .insts
            .iter()
            .find(|i| i.name() == "buffer_load_format_d16_xyzw")?;
        let store = body.insts.last()?;
        if load.writes.len() != 2 || !store.writes.is_empty() {
            return None;
        }
        for half in 0..2 {
            let reg = Reg::V(data + half);
            if store.read(reg)? != load.write(reg)? {
                return None;
            }
        }
        Some(())
    }

    fn records(
        n: &winmac_shader::NativeProgram,
        p: &Program,
        res: &Resources,
        variant: Variant,
    ) -> Option<Vec<Record>> {
        let (first, source, read, dest, write) = match variant {
            Variant::Bytes | Variant::Blocks => (5, 0, 5, 6, 7),
            Variant::Pairs => (4, 0, 7, 2, 8),
            Variant::Rows => (6, 1, 9, 10, 16),
        };
        if res.scalar.len() != 3
            || res.descriptors.len() != 3 + usize::from(variant == Variant::Rows)
        {
            return None;
        }
        let bound = |site: resource::Site, load: resource::Site, kind, offset| {
            let inst = &p.blocks[site.0].insts[site.1];
            let writes = &p.blocks[load.0].insts[load.1].writes;
            if writes.len() != 4
                || writes.iter().any(|&(reg, id)| inst.read(reg) != Some(id))
                || !res.descriptors.iter().any(|d| {
                    d.site == site
                        && d.role == Role::Resource
                        && d.source == (Source::Loaded { load, first: 0 })
                })
            {
                return None;
            }
            let mut r = Record::new(inst.name())?;
            binding(&mut r, n, res, site, kind, 4)?;
            if (r.table, r.offset) != (4, offset) {
                return None;
            }
            r.block = site.0 as u32;
            r.index = site.1 as u32;
            Some(r)
        };
        let src = bound((1, read), (1, source), ResourceType::Uav, 32)?;
        let dst = bound((1, write), (1, dest), ResourceType::Uav, 0)?;
        let mut header = Record::new("d16_copy")?;
        header.width = 64;
        header.stride = 1;
        header.table = dst.table;
        header.offset = dst.offset;
        header.src[0] = src.table.into();
        header.src[1] = src.offset.into();
        header.displacement = variant as u32;
        let mut out = vec![header];
        // Both loads lack an instruction guard. The pitched extension is
        // still in the active block, not an unconditional entry read.
        let mut cbv = |site: resource::Site, base, displacement| {
            let mut r = bound(site, (0, 3), ResourceType::Cbv, 64)?;
            r.width = 4;
            r.displacement = displacement;
            let inst = &p.blocks[site.0].insts[site.1];
            for j in 0..4 {
                r.dst[j] = inst.write(Reg::S(base + j as u8))?.0;
            }
            out.push(r);
            Some(())
        };
        cbv((0, first), if variant == Variant::Pairs { 0 } else { 8 }, 0)?;
        if variant == Variant::Rows {
            cbv((1, 0), 12, 20)?;
        }
        Some(out)
    }

    pub(super) fn export(
        n: &winmac_shader::NativeProgram,
        p: &Program,
        st: &Structured,
        tracked: Option<&Resources>,
    ) -> Option<Vec<Record>> {
        let StageIo::Cs(cs) = &n.io else {
            return None;
        };
        if n.vgprs != 3 {
            return None;
        }
        guarded(p, st)?;
        if cs.rsrc2 == 142 {
            return zero(n, p, tracked?);
        }
        let [dst, src, cb] = n.used.as_slice() else {
            return None;
        };
        let variant = match (cs.rsrc2, cb.lower_bound) {
            (138, 3) => Variant::Bytes,
            (138, 2) => Variant::Blocks,
            (138, 0) => Variant::Pairs,
            (2442, 1) => Variant::Rows,
            _ => return None,
        };
        for (u, kind, offset, register, stride) in [
            (dst, ResourceType::Uav, 0, 12, 4),
            (src, ResourceType::Uav, 8, 7, 4),
            (cb, ResourceType::Cbv, 16, cb.lower_bound, 0),
        ] {
            if u.kind != kind
                || u.root != RootType::Table
                || (
                    u.user_data,
                    u.slot,
                    u.table_offset_dwords,
                    u.lower_bound,
                    u.stride,
                    u.dwords,
                ) != (4, 0, offset, register, stride, 4)
            {
                return None;
            }
            let mut roots = n.layout.iter().filter(|r| {
                r.root == RootType::Table
                    && r.user_data == 4
                    && r.slot == 0
                    && r.table_offset_dwords == offset
            });
            let root = roots.next()?;
            if root.sgprs != 1 || root.base_register != register || roots.next().is_some() {
                return None;
            }
        }
        code(p, variant)?;
        let io = io::raise(p, n).ok()?;
        let input = |reg| p.inputs.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id);
        let mut expected = vec![(input(Reg::S(5))?, io::Input::GroupId(0))];
        if variant == Variant::Rows {
            expected.push((input(Reg::S(6))?, io::Input::GroupId(1)));
        }
        expected.push((input(Reg::V(0))?, io::Input::ThreadIdInGroup(0)));
        if variant == Variant::Rows {
            expected.push((input(Reg::V(1))?, io::Input::ThreadIdInGroup(1)));
        }
        if io.inputs != expected || !io.exports.is_empty() || !io.interps.is_empty() {
            return None;
        }
        let resources;
        let res = match tracked {
            Some(r) => r,
            None => {
                resources = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
                &resources
            }
        };
        records(n, p, res, variant)
    }
}

// A Wave64 group covers one 16x16 tile. Linkage must validate an immutable
// R32Uint list, nonwrapping base + group, unique tiles and disjoint views.
// Unguarded tiles must fit entirely. For guarded tiles the supplied extent
// must equal the original descriptor's shifted dimensions (no rounding up).
mod tile_fill {
    use super::*;
    use Operand::{Const, Literal};
    use pixel_ops::{check, load, s, sop, v, valu};
    use winmac_shader::ir::Program;
    use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

    type Op = (&'static str, Fields);
    fn scalar(name: &'static str, dst: u8, a: Operand, b: Operand) -> Op {
        (name, sop(s(dst, 1), &[a, b]))
    }
    fn mov(dst: u8, src: Operand) -> Op {
        ("s_mov_b32", sop(s(dst, 1), &[src]))
    }
    fn copy(dst: u8, src: Operand) -> Op {
        ("v_mov_b32", valu(v(dst), &[src]))
    }
    fn list(base: u8) -> Op {
        (
            "buffer_load_format_x",
            Fields::Buffer {
                data: Some(v(2)),
                addr: v(2),
                rsrc: s(base, 4),
                soffset: Const(128),
                offset: 0,
                offen: false,
                idxen: true,
                format: None,
                lds: false,
                tfe: false,
                cache: Default::default(),
            },
        )
    }
    fn store(data: u8, x: u8, y: u8) -> Op {
        (
            "image_store",
            Fields::Image {
                data: Operand::Vector {
                    reg: data,
                    dwords: 4,
                },
                addr: if y == x + 1 {
                    vec![Operand::Vector { reg: x, dwords: 2 }]
                } else {
                    vec![v(x), v(y)]
                },
                rsrc: s(8, 8),
                sampler: None,
                dmask: 15,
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

    // Low and high 16 bits select tile X and Y respectively. Both shifts fit
    // u32. The low two bits of X are zero, so OR adds the store number.
    fn coordinates(word: u8, shifted: u8, low: u8, x: u8, y: u8) -> [Op; 6] {
        [
            ("v_readfirstlane_b32", valu(s(word, 1), &[v(2)])),
            scalar("s_lshl_b32", shifted, s(word, 1), Const(132)),
            scalar("s_bfe_u32", word, s(word, 1), Literal(0x10_0010)),
            scalar("s_and_b32", low, s(shifted, 1), Literal(0xffff0)),
            (
                "v_lshl_add_u32",
                valu(v(y), &[s(word, 1), Const(132), v(1)]),
            ),
            ("v_lshl_add_u32", valu(v(x), &[v(0), Const(130), s(low, 1)])),
        ]
    }
    fn adjacent(x: u8, rest: [u8; 3]) -> [Op; 3] {
        std::array::from_fn(|j| ("v_or_b32", valu(v(rest[j]), &[Const(129 + j as u8), v(x)])))
    }
    fn plain(based: bool, color: Operand) -> Vec<Op> {
        let zero = Const(128);
        let mut ops = if based {
            vec![
                mov(2, s(5, 1)),
                mov(3, zero),
                mov(0, color),
                ("s_load_dwordx4", load(s(16, 4), s(2, 2), 0)),
                ("s_load_dwordx8", load(s(8, 8), s(2, 2), 32)),
                ("s_load_dwordx4", load(s(20, 4), s(2, 2), 64)),
                mov(1, color),
                mov(2, color),
                ("s_buffer_load_dword", load(s(3, 1), s(20, 4), 24)),
                scalar("s_add_i32", 3, s(3, 1), s(6, 1)),
                copy(2, s(3, 1)),
                list(16),
            ]
        } else {
            vec![
                mov(4, s(5, 1)),
                mov(5, zero),
                copy(2, s(6, 1)),
                ("s_load_dwordx4", load(s(0, 4), s(4, 2), 0)),
                ("s_load_dwordx8", load(s(8, 8), s(4, 2), 32)),
                list(0),
                mov(0, color),
                mov(1, color),
            ]
        };
        let [read, shift, high, low, y, x] = coordinates(4, if based { 3 } else { 2 }, 3, 0, 1);
        ops.extend([read, shift, high, low]);
        if based {
            ops.extend([y, x, mov(3, color)]);
        } else {
            ops.extend([mov(2, color), x, mov(3, color), y]);
        }
        ops.extend((0..4).rev().map(|j| copy(2 + j, s(j, 1))));
        ops.extend(adjacent(0, [6, 7, 8]));
        ops.extend([0, 6, 7, 8].map(|x| store(2, x, 1)));
        ops.push(("s_endpgm", Fields::Sopp { imm: 0 }));
        ops
    }

    // Descriptor words 1:2 encode W-1 across the dword boundary, word 2
    // also holds H-1. Shift both by the base mip from word 3, bits 12..15.
    fn guarded_setup(based: bool) -> Vec<Op> {
        let mut ops = vec![mov(4, s(5, 1)), mov(5, Const(128))];
        if !based {
            ops.push(copy(2, s(6, 1)));
        }
        ops.extend([
            ("s_load_dwordx4", load(s(0, 4), s(4, 2), 0)),
            ("s_load_dwordx8", load(s(8, 8), s(4, 2), 32)),
        ]);
        let low = |dst| scalar("s_lshr_b32", dst, s(9, 1), Const(158));
        let high = |dst| scalar("s_lshl_b32", dst, s(10, 1), Const(130));
        let height = |dst| scalar("s_bfe_u32", dst, s(10, 1), Literal(0x10_000e));
        let combine = |a, b| scalar("s_or_b32", b, s(a, 1), s(b, 1));
        let mask = |dst| scalar("s_and_b32", dst, s(dst, 1), Literal(65535));
        let mip = |dst| scalar("s_bfe_u32", dst, s(11, 1), Literal(0x4_000c));
        let inc = |dst, src| scalar("s_add_i32", dst, s(src, 1), Const(129));
        let extent = |dst, src, level| scalar("s_lshr_b32", dst, s(src, 1), s(level, 1));
        if based {
            ops.extend([
                ("s_load_dwordx4", load(s(16, 4), s(4, 2), 64)),
                low(4),
                ("s_buffer_load_dword", load(s(7, 1), s(16, 4), 24)),
                high(5),
                height(16),
                combine(4, 5),
                inc(4, 16),
                mask(5),
                mip(16),
                inc(17, 5),
                extent(5, 4, 16),
                extent(4, 17, 16),
                scalar("s_add_i32", 6, s(7, 1), s(6, 1)),
                copy(2, s(6, 1)),
                list(0),
            ]);
            ops.extend(coordinates(0, 1, 1, 4, 1));
        } else {
            ops.extend([
                list(0),
                low(1),
                high(3),
                height(0),
                combine(1, 3),
                mip(1),
                mask(3),
                inc(0, 0),
                inc(3, 3),
            ]);
            ops.extend(coordinates(2, 4, 4, 9, 10));
            ops.extend([extent(2, 3, 1), extent(3, 0, 1)]);
        }
        ops
    }

    fn guarded(p: &Program, st: &Structured, based: bool, color: Operand) -> Option<()> {
        let mut ops = guarded_setup(based);
        let (w, y, xs) = if based {
            (4, 1, [4, 3, 2, 0])
        } else {
            (2, 10, [9, 3, 2, 1])
        };
        let vcc = s(106, 2);
        let mask = s(0, 2);
        let exec = s(126, 2);
        let row_test = ops.len();
        ops.push(("v_cmp_gt_u32", valu(vcc, &[s(w + 1, 1), v(y)])));
        let row = Atom::Lane(p.blocks[0].insts.get(row_test)?.write(Reg::S(106))?);
        let mut defs = p.inputs.iter().copied().collect();
        for (j, x) in xs.into_iter().enumerate() {
            let b = j * 2;
            let test = &p.blocks[b];
            let body = &p.blocks[b + 1];
            let join = &p.blocks[b + 2];
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[b]
            else {
                return None;
            };
            if taken != b + 2
                || not_taken != b + 1
                || test.exit != (Exit::Branch { taken, not_taken })
                || body.preds != [b]
                || !body.phis.is_empty()
                || body.exit != Exit::Jump(b + 2)
                || st.exits[b + 1] != LaneExit::Jump(b + 2)
                || join.preds != [b, b + 1]
                || st.reach[b] != Bool::TRUE
                || st.reach[b + 2] != Bool::TRUE
            {
                return None;
            }
            // Restore the saved pre-test EXEC, not the previous store mask.
            if j != 0 {
                ops.push(("s_mov_b64", sop(exec, &[mask])));
            }
            let col = Atom::Lane(test.insts.get(ops.len())?.write(Reg::S(0))?);
            ops.push(("v_cmp_gt_u32", valu(mask, &[s(w, 1), v(x)])));
            if j == 0 {
                ops.extend(adjacent(x, [xs[1], xs[2], xs[3]]));
            }
            let args = if j == 0 { [mask, vcc] } else { [vcc, mask] };
            let contiguous = x + 1 == y;
            let skip = if color == Const(128) { 6 } else { 10 };
            ops.extend([
                ("s_and_b64", sop(mask, &args)),
                ("s_and_saveexec_b64", sop(mask, &[mask])),
                (
                    "s_cbranch_execz",
                    Fields::Sopp {
                        imm: skip + u16::from(!contiguous),
                    },
                ),
            ]);
            defs = check(&test.insts, &ops, defs)?;
            ops.clear();
            // Independently verify the structured branch and the store's
            // per-lane reach: (Y < H) && (X + j < W), not just any live lane.
            for (condition, no, yes) in [
                (when, Bool::TRUE, Bool::FALSE),
                (st.reach[b + 1], Bool::FALSE, Bool::TRUE),
            ] {
                let (a, lo, next) = st.bools.node(condition)?;
                if a != row || lo != no || st.bools.node(next)? != (col, no, yes) {
                    return None;
                }
            }
            let data = 5 - j as u8;
            let stores = [
                copy(data, color),
                copy(data + 1, color),
                copy(data + 2, color),
                copy(data + 3, color),
                store(data, x, y),
            ];
            let written = check(&body.insts, &stores, defs.clone())?;
            // Only old values of masked color temporaries may cross a join.
            for phi in &join.phis {
                let Reg::V(reg) = phi.reg else {
                    return None;
                };
                if !(data..data + 4).contains(&reg)
                    || phi.args != [*defs.get(&phi.reg)?, *written.get(&phi.reg)?]
                {
                    return None;
                }
                defs.insert(phi.reg, phi.value);
            }
        }
        let end = &p.blocks[8];
        if end.exit != Exit::End || st.exits[8] != LaneExit::End || !end.phis.is_empty() {
            return None;
        }
        check(&end.insts, &[("s_endpgm", Fields::Sopp { imm: 0 })], defs)?;
        Some(())
    }

    fn bindings(
        n: &winmac_shader::NativeProgram,
        p: &Program,
        res: &Resources,
        mut header: Record,
    ) -> Option<Vec<Record>> {
        let e = &p.blocks[0].insts;
        let based = n.used.len() == 3;
        if res.scalar.len() != n.used.len() || res.descriptors.len() != 5 + usize::from(based) {
            return None;
        }
        // Resolve every descriptor word back to its original static table load.
        let mut cbv = None;
        let mut tiles = None;
        let mut stores = 0;
        for d in &res.descriptors {
            let Source::Loaded { load, first: 0 } = d.source else {
                return None;
            };
            if load.0 != 0 || d.role != Role::Resource {
                return None;
            }
            let i = &p.blocks[d.site.0].insts[d.site.1];
            let mut r = Record::new(i.name())?;
            let (kind, words, offset) = match i.name() {
                "buffer_load_format_x" => (ResourceType::Uav, 4, 0),
                "image_store" => (ResourceType::Uav, 8, 32),
                "s_buffer_load_dword" if based => (ResourceType::Cbv, 4, 64),
                _ => return None,
            };
            binding(&mut r, n, res, d.site, kind, words)?;
            if (r.table, r.offset) != (5, offset)
                || e[load.1].writes.len() != usize::from(words)
                || e[load.1]
                    .writes
                    .iter()
                    .any(|&(reg, id)| i.read(reg) != Some(id))
            {
                return None;
            }
            if offset == 32 {
                if !i.writes.is_empty() {
                    return None;
                }
                header.table = r.table;
                header.offset = r.offset;
                stores += 1;
                continue;
            }
            let [(_, value)] = i.writes.as_slice() else {
                return None;
            };
            r.block = 0;
            r.index = d.site.1 as u32;
            r.width = 1;
            r.dst[0] = value.0;
            if offset == 64 {
                r.displacement = 24;
                cbv = Some(r);
            } else {
                r.src[0] = i.read(Reg::V(2))?.0.into();
                tiles = Some(r);
            }
        }
        if stores != 4 || cbv.is_some() != based {
            return None;
        }
        let mut out = vec![header];
        out.extend(cbv);
        out.push(tiles?);
        Some(out)
    }

    pub(super) fn export(
        n: &winmac_shader::NativeProgram,
        p: &Program,
        st: &Structured,
        tracked: Option<&Resources>,
    ) -> Option<Vec<Record>> {
        let clipped = match p.blocks.len() {
            1 => false,
            9 => true,
            _ => return None,
        };
        let based = match n.used.len() {
            2 => false,
            3 => true,
            _ => return None,
        };
        let entry = &p.blocks[0];
        if n.vgprs != if clipped && !based { 11 } else { 9 }
            || !entry.preds.is_empty()
            || !entry.phis.is_empty()
            || st.reach[0] != Bool::TRUE
            || !st.discards.is_empty()
            || st.guards.iter().flatten().any(Option::is_some)
        {
            return None;
        }
        for (u, (kind, offset, register, stride, words)) in n.used.iter().zip([
            (ResourceType::Uav, 0, 10, 4, 4),
            (ResourceType::Uav, 8, 8, 4, 8),
            (ResourceType::Cbv, 16, 16, 0, 4),
        ]) {
            if u.root != RootType::Table
                || u.kind != kind
                || (
                    u.user_data,
                    u.slot,
                    u.table_offset_dwords,
                    u.lower_bound,
                    u.stride,
                    u.dwords,
                ) != (5, 1, offset, register, stride, words)
            {
                return None;
            }
            let mut slots = n.layout.iter().filter(|r| {
                r.root == RootType::Table
                    && r.user_data == 5
                    && r.slot == 1
                    && r.table_offset_dwords == offset
            });
            let slot = slots.next()?;
            if slot.sgprs != 1 || slot.base_register != register || slots.next().is_some() {
                return None;
            }
        }
        let io = io::raise(p, n).ok()?;
        let input = |reg| p.inputs.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id);
        if io.inputs
            != [
                (input(Reg::S(6))?, io::Input::GroupId(0)),
                (input(Reg::V(0))?, io::Input::ThreadIdInGroup(0)),
                (input(Reg::V(1))?, io::Input::ThreadIdInGroup(1)),
            ]
            || !io.exports.is_empty()
            || !io.interps.is_empty()
        {
            return None;
        }
        let color = if clipped {
            &p.blocks[1].insts.first()?.fields
        } else {
            &entry.insts.get(if based { 2 } else { 6 })?.fields
        };
        let src = match color {
            Fields::Valu(op) => &op.src,
            Fields::Sop { src, .. } => src,
            _ => return None,
        };
        let [color] = src.as_slice() else {
            return None;
        };
        let bits = match (based, *color) {
            (false, Const(128)) => 0,
            (false, Literal(bits @ 0x3f00_8081))
            | (true, Literal(bits @ (0x3f01_8182 | 0x3b80_8081))) => bits,
            _ => return None,
        };
        if clipped {
            guarded(p, st, based, *color)?;
        } else {
            if entry.exit != Exit::End || st.exits != [LaneExit::End] {
                return None;
            }
            check(
                &entry.insts,
                &plain(based, *color),
                p.inputs.iter().copied().collect(),
            )?;
        }
        let mut header = Record::new("tile_fill")?;
        header.width = 4;
        header.stride = 16;
        header.src[0] = (1 << 32) | u64::from(bits);
        header.src[1] = u64::from(clipped);
        let resources;
        let res = match tracked {
            Some(r) => r,
            None => {
                resources = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
                &resources
            }
        };
        bindings(n, p, res, header)
    }
}

fn discard_code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    expected: &[(&str, Fields)],
    survivors: &[(&str, Fields)],
    null: &[(&str, Fields)],
) -> Option<()> {
    use winmac_shader::structure::{Atom, Bool, LaneExit};
    let [entry, live, empty] = p.blocks.as_slice() else {
        return None;
    };
    if entry.exit
        != (Exit::Branch {
            taken: 2,
            not_taken: 1,
        })
        || live.exit != Exit::End
        || empty.exit != Exit::End
        || p.blocks.iter().any(|b| !b.phis.is_empty())
        || st.guards.iter().flatten().any(Option::is_some)
        || st.exits
            != [
                LaneExit::Branch {
                    when: Bool::FALSE,
                    taken: 2,
                    not_taken: 1,
                },
                LaneExit::End,
                LaneExit::End,
            ]
    {
        return None;
    }
    use pixel_ops::check;
    let fork = check(&entry.insts, expected, p.inputs.iter().copied().collect())?;
    check(&live.insts, survivors, fork.clone())?;
    check(&empty.insts, null, fork)?;
    // WinMac folds the empty-wave branch into a per-lane discard, so the
    // false structured branch alone does not establish which lanes survive.
    let [.., cmp, remove, branch] = entry.insts.as_slice() else {
        return None;
    };
    let killed = cmp.write(Reg::S(126))?;
    let discard = *st.discards.get(&(0, entry.insts.len() - 2))?;
    if st.discards.len() != 1
        || st.bools.node(discard)? != (Atom::Lane(killed), Bool::FALSE, Bool::TRUE)
        || branch.read(Reg::Scc)? != remove.write(Reg::Scc)?
    {
        return None;
    }
    Some(())
}

// The only allowed variation is the second descriptor's table offset. Compare
// decoded operands (including modifiers), not encodings or assigned SSA IDs.
fn depth_code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    threshold_offset: u32,
) -> Option<()> {
    use Operand::{Const, Literal};
    use pixel_ops::{load, s, sop, v, valu};
    let exp = |target, x| Fields::Exp {
        target,
        src: [x, None, None, None],
        compr: false,
        done: true,
        vm: true,
    };
    let exec = s(126, 2);
    let saved = s(0, 2);
    let mask = s(10, 2);
    let frame = s(0, 1);
    let threshold = s(2, 1);
    let shift = Literal(0x40b2_d2d8);
    let expected = [
        ("s_mov_b32", sop(s(4, 1), &[s(9, 1)])),
        ("s_mov_b32", sop(s(9, 1), &[Const(128)])),
        ("s_mov_b32", sop(s(5, 1), &[Const(128)])),
        ("s_load_dwordx4", load(s(0, 4), s(8, 2), 1152)),
        (
            "s_load_dwordx4",
            load(s(4, 4), s(4, 2), threshold_offset as i32),
        ),
        ("s_mov_b64", sop(mask, &[exec])),
        ("s_buffer_load_dword", load(frame, s(0, 4), 1520)),
        ("s_buffer_load_dword", load(threshold, s(4, 4), 0)),
        // Convert only the low six bits of frame + 9. Both FMACs accumulate
        // into the original position, not into perspective barycentrics.
        ("s_add_i32", sop(frame, &[frame, Const(137)])),
        ("s_and_b32", sop(frame, &[frame, Const(191)])),
        ("v_cvt_f32_ubyte0", valu(v(0), &[frame])),
        ("s_mov_b64", sop(saved, &[exec])),
        ("v_fmac_f32", valu(v(3), &[shift, v(0)])),
        ("v_fmac_f32", valu(v(2), &[shift, v(0)])),
        (
            "v_mul_legacy_f32",
            valu(v(0), &[Literal(0x3bbf_4590), v(3)]),
        ),
        ("v_fmac_f32", valu(v(0), &[Literal(0x3d89_7143), v(2)])),
        ("v_fract_f32", valu(v(0), &[v(0)])),
        (
            "v_mul_legacy_f32",
            valu(v(0), &[Literal(0x4253_ee82), v(0)]),
        ),
        ("v_fract_f32", valu(v(0), &[v(0)])),
        // CMPX selects killed lanes. ANDN2 removes them from the original
        // mask; SCC is zero only when the entire live mask is empty.
        ("v_cmpx_lt_f32", valu(exec, &[threshold, v(0)])),
        ("s_andn2_b64", sop(mask, &[mask, exec])),
        ("s_cbranch_scc0", Fields::Sopp { imm: 4 }),
    ];
    let depth = [
        ("s_and_b64", sop(exec, &[saved, mask])),
        ("exp", exp(8, Some(v(4)))),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    let null = [
        ("s_mov_b64", sop(exec, &[mask])),
        ("exp", exp(9, None)),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    discard_code(p, st, &expected, &depth, &null)
}

// Candidate only: the backend must prove a frozen finite threshold >= 1
// and bounded raster positions before dropping the dither and its discard.
fn export_depth(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 0x702,
        db_shader_control: 0x51,
        patches,
    } = &n.io
    else {
        return None;
    };
    if !n.wave64
        || n.vgprs != 5
        || !inputs.is_empty()
        || !patches.is_empty()
        || n.used.len() != 2
        || n.used.iter().any(|u| u.kind != ResourceType::Srv)
    {
        return None;
    }
    let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [entry, live, _] = p.blocks.as_slice() else {
        return None;
    };
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    if res.scalar.len() != 2 || res.descriptors.len() != 2 {
        return None;
    }
    let scalar = |index: usize, code, displacement| {
        let site = (0, index);
        let mut r = Record::new("s_buffer_load_dword")?;
        binding(&mut r, n, &res, site, ResourceType::Srv, 4)?;
        r.block = 0;
        r.index = index as u32;
        r.width = 1;
        r.dst[0] = entry.insts.get(index)?.write(Reg::S(code))?.0;
        r.displacement = displacement;
        Some(r)
    };
    let frame = scalar(6, 0, 1520)?;
    let threshold = scalar(7, 2, 0)?;
    if (frame.table, frame.offset, frame.stride) != (8, 1152, 2048)
        || !matches!(
            (threshold.table, threshold.offset, threshold.stride),
            (9, 0 | 32, 128)
        )
        || n.used
            .iter()
            .any(|u| !matches!((u.user_data, u.slot), (8, 0) | (9, 1)))
    {
        return None;
    }
    depth_code(&p, &st, threshold.offset)?;
    let cmp = &entry.insts[19];
    if cmp.read(Reg::S(2))?.0 != threshold.dst[0]
        || cmp.read(Reg::V(0))? != entry.insts[18].write(Reg::V(0))?
    {
        return None;
    }
    let io = io::raise(&p, n).ok()?;
    let x = entry.insts[13].read(Reg::V(2))?;
    let y = entry.insts[12].read(Reg::V(3))?;
    let z = live.insts[1].read(Reg::V(4))?;
    // v0's old value is an implicit masked-write dependency, never an
    // arithmetic operand. There are no interpolated attributes.
    if !io.interps.is_empty()
        || io.inputs
            != [
                (
                    entry.insts[10].read(Reg::V(0))?,
                    io::Input::Barycentric {
                        kind: io::Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                ),
                (x, io::Input::Position(0)),
                (y, io::Input::Position(1)),
                (z, io::Input::Position(2)),
            ]
        || io.exports
            != [
                io::Export {
                    site: (1, 1),
                    target: io::Target::Depth,
                    values: [Some(z), None, None, None],
                    compressed: false,
                    done: true,
                },
                io::Export {
                    site: (2, 1),
                    target: io::Target::Null,
                    values: [None; 4],
                    compressed: false,
                    done: true,
                },
            ]
    {
        return None;
    }
    let mut depth = Record::new("exp")?;
    depth.block = 1;
    depth.index = 1;
    depth.width = 1;
    depth.src[0] = z.0.into();
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(vec![Record::new("depth")?, frame, threshold, depth])
}

// Sites differ because the immediate sampler is assembled around the index
// load. Keep the actual sites with the proof instead of inferring adjacency.
struct AlphaSites {
    first: usize,
    second: usize,
    factor: usize,
    index: usize,
    shift: usize,
    sample: usize,
}

const ALPHA_SAMPLER: [u32; 4] = [0, 0x00c0_0000, 0x1850_0000, 0];

fn alpha_code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    relocated: bool,
    immediate: bool,
    primitive: u8,
    scale: i32,
    threshold: i32,
) -> Option<AlphaSites> {
    use Operand::{Const, Literal};
    use pixel_ops::{load, s, sop, v, valu};
    let exec = s(126, 2);
    // Saved mask, SRV table, index SRV, scale SRV, sampler, texture, heap base.
    let (saved, table, index, factor, sampler, texture, base) = match (immediate, relocated) {
        (false, false) => (18, 24, 0, 8, 28, 0, 14),
        (false, true) => (12, 24, 4, 20, 16, 4, 10),
        (true, false) => (20, 22, 4, 16, 0, 4, 14),
        (true, true) => (18, 20, 0, 8, 12, 0, 4),
    };
    let mask = s(saved, 2);
    let mov = |dst, src| ("s_mov_b32", sop(s(dst, 1), &[src]));
    let zero = Const(128);
    let interp = |src, chan| Fields::Vintrp {
        dst: v(2 + chan),
        src: v(src),
        attr: Operand::Attr {
            index: 0,
            chan,
            high: false,
        },
    };
    let indexed = |data, base, offset| Fields::Smem {
        data: Some(data),
        base,
        offset: 0,
        soffset: s(offset, 1),
        cache: Default::default(),
    };
    let mut ops = vec![
        ("s_mov_b64", sop(mask, &[exec])),
        ("s_wqm_b64", sop(exec, &[exec])),
        mov(table, s(9, 1)),
        mov(9, zero),
        mov(table + 1, zero),
        ("s_load_dwordx4", load(s(index, 4), s(8, 2), 1856)),
    ];
    let factor_load = ("s_load_dwordx4", load(s(factor, 4), s(table, 2), scale));
    let factor_site;
    if immediate {
        factor_site = ops.len();
        ops.push(factor_load);
        if relocated {
            ops.extend([mov(4, s(15, 1)), mov(5, zero), mov(124, s(primitive, 1))]);
        } else {
            ops.extend([mov(2, s(15, 1)), mov(15, zero), mov(124, s(2, 1))]);
        }
        ops.push(mov(sampler, zero));
    } else {
        if relocated {
            ops.extend([mov(2, s(17, 1)), mov(17, zero)]);
        } else {
            ops.extend([mov(4, s(15, 1)), mov(5, zero)]);
        }
        factor_site = ops.len();
        ops.push(factor_load);
        ops.push((
            "s_load_dwordx4",
            load(s(sampler, 4), s(if relocated { 16 } else { 4 }, 2), 1072),
        ));
        if relocated {
            ops.extend([mov(10, s(15, 1)), mov(11, zero), mov(124, s(2, 1))]);
        } else {
            ops.extend([mov(15, zero), mov(124, s(16, 1))]);
        }
    }
    let first = ops.len();
    ops.extend([
        ("v_interp_p1_f32", interp(0, 0)),
        ("v_interp_p1_f32", interp(0, 1)),
    ]);
    let word1 = mov(sampler + 1, Literal(ALPHA_SAMPLER[1]));
    let word2 = mov(sampler + 2, Literal(ALPHA_SAMPLER[2]));
    if immediate {
        ops.extend([
            if relocated {
                word1.clone()
            } else {
                word2.clone()
            },
            mov(sampler + 3, zero),
        ]);
    }
    let second = ops.len();
    ops.extend([
        ("v_interp_p2_f32", interp(1, 0)),
        ("v_interp_p2_f32", interp(1, 1)),
    ]);
    let index_site = ops.len();
    let tmp = u8::from(immediate && !relocated);
    ops.push((
        "s_buffer_load_dword",
        indexed(s(tmp, 1), s(index, 4), 13 + u8::from(relocated)),
    ));
    // s14 must be consumed before sampler word 2 overwrites it. In the
    // other schedule s1 holds the shifted index until the texture load.
    if immediate && relocated {
        ops.push(word2);
    }
    let shift = ops.len();
    ops.extend([
        ("s_lshl_b32", sop(s(tmp, 1), &[s(tmp, 1), Const(133)])),
        ("s_load_dwordx8", indexed(s(texture, 8), s(base, 2), tmp)),
    ]);
    if immediate && !relocated {
        ops.push(word1);
    }
    let sample = ops.len();
    ops.extend([
        (
            "image_sample",
            Fields::Image {
                data: v(0),
                addr: vec![Operand::Vector { reg: 2, dwords: 2 }],
                rsrc: s(texture, 8),
                sampler: Some(s(sampler, 4)),
                dmask: 8,
                dim: 1,
                unorm: false,
                r128: false,
                a16: false,
                d16: false,
                tfe: false,
                lwe: false,
                cache: Default::default(),
            },
        ),
        ("s_load_dwordx4", load(s(0, 4), s(table, 2), threshold)),
        ("s_buffer_load_dword", load(s(4, 1), s(factor, 4), 0)),
        ("s_buffer_load_dword", load(s(2, 1), s(0, 4), 4)),
        ("s_mov_b64", sop(s(0, 2), &[exec])),
        ("v_mul_legacy_f32", valu(v(0), &[s(4, 1), v(0)])),
        ("v_cmpx_gt_f32", valu(exec, &[s(2, 1), v(0)])),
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
    let live = [
        ("s_wqm_b64", sop(s(2, 2), &[mask])),
        ("s_and_b64", sop(exec, &[s(0, 2), s(2, 2)])),
        ("s_and_b64", sop(exec, &[exec, mask])),
        null(),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    let empty = [
        ("s_and_b64", sop(exec, &[exec, mask])),
        ("s_mov_b64", sop(exec, &[mask])),
        null(),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    discard_code(p, st, &ops, &live, &empty)?;
    Some(AlphaSites {
        first,
        second,
        factor: factor_site,
        index: index_site,
        shift,
        sample,
    })
}

// The graph carries all descriptor words (not necessarily consecutive SSA
// numbers). Each binding records its dynamic byte offset in src[0], if any,
// followed by the descriptor or heap pointer in src[1..]. For x8 only the
// first four results fit in dst; consult the original site for all eight.
fn alpha_bindings(
    n: &winmac_shader::NativeProgram,
    entry: &[Inst],
    res: &Resources,
    relocated: bool,
    immediate: bool,
    sites: AlphaSites,
) -> Option<Vec<Record>> {
    let delta = usize::from(relocated);
    let AlphaSites {
        index,
        shift,
        sample,
        factor,
        ..
    } = sites;
    let heap = shift + 1;
    let tmp = Reg::S(u8::from(immediate && !relocated));
    let offset = entry[index].read(Reg::S(13 + delta as u8))?;
    let shifted = entry[shift].write(tmp)?;
    let (_, param, word) = res.params.iter().find(|(v, _, _)| *v == offset)?;
    let root = n.layout.get(*param)?;
    let constants = n.used.last()?;
    if *word != 1
        || root.root != RootType::Constants
        || root.sgprs != 2
        || root.user_data != constants.user_data
        || root.slot != constants.slot
        || root.base_register != constants.lower_bound
        || root.table_offset_dwords != 0
        || res.descriptors.len() != 5
        || res.scalar.len() != 5 - usize::from(immediate)
        || entry[shift].read(tmp)? != entry[index].write(tmp)?
        || entry[heap].read(tmp)? != shifted
    {
        return None;
    }
    let loaded = |site: usize, role, load: usize, width| {
        res.descriptors.iter().any(|d| {
            d.site == (0, site)
                && d.role == role
                && d.source
                    == (Source::Loaded {
                        load: (0, load),
                        first: 0,
                    })
        }) && entry[load].writes.len() == width
            && entry[load]
                .writes
                .iter()
                .all(|&(reg, id)| entry[site].read(reg) == Some(id))
    };
    if !loaded(index, Role::Resource, 5, 4)
        || !loaded(sample, Role::Resource, heap, 8)
        || !loaded(sample + 2, Role::Resource, factor, 4)
        || !loaded(sample + 3, Role::Resource, sample + 1, 4)
    {
        return None;
    }
    let record = |site: usize| {
        let i = &entry[site];
        let mut r = Record::new(i.name())?;
        r.block = 0;
        r.index = site as u32;
        r.width = i.writes.len() as u32;
        for (dst, (_, id)) in r.dst.iter_mut().zip(&i.writes) {
            *dst = id.0;
        }
        Some(r)
    };
    let buffer = |site: usize, load: usize, displacement| {
        let mut r = record(site)?;
        binding(&mut r, n, res, (0, site), ResourceType::Srv, 4)?;
        r.displacement = displacement;
        for (src, (_, id)) in r.src[1..].iter_mut().zip(&entry[load].writes) {
            *src = id.0.into();
        }
        Some(r)
    };
    let mut lookup = buffer(index, 5, 0)?;
    lookup.src[0] = offset.0.into();
    let scale = buffer(sample + 2, factor, 0)?;
    let threshold = buffer(sample + 3, sample + 1, 4)?;
    let heap_load = |site: usize, kind, user, base, offset, dynamic| {
        let (_, a) = res.scalar.iter().find(|(s, _)| *s == (0, site))?;
        let root = n.layout.get(a.param)?;
        if root.root != kind
            || root.user_data != user
            || root.sgprs != 1
            || root.slot != 0
            || root.table_offset_dwords != 0
            || a.offset != offset
            || a.dynamic != dynamic
        {
            return None;
        }
        let mut r = record(site)?;
        r.table = user.into();
        r.offset = offset;
        r.stride = 4 * r.width;
        if let Some(id) = dynamic {
            r.src[0] = id.0.into();
        }
        for j in 0..2 {
            r.src[1 + j] = entry[site].read(Reg::S(base + j as u8))?.0.into();
        }
        Some(r)
    };
    let mut out =
        if immediate {
            if !res.descriptors.iter().any(|d| d.site == (0, sample) && d.role == Role::Sampler
            && matches!(&d.source, Source::Constant(words) if words.as_slice() == ALPHA_SAMPLER)) {
            return None;
        }
            for site in [10, 13, 14, if relocated { 18 } else { 20 }] {
                let [(reg, id)] = entry[site].writes.as_slice() else {
                    return None;
                };
                if entry[sample].read(*reg)? != *id {
                    return None;
                }
            }
            vec![Record::new("immediate_alpha")?]
        } else {
            if !loaded(sample, Role::Sampler, 9, 4) {
                return None;
            }
            let sampler = heap_load(
                9,
                RootType::SamplerHeap,
                15 + delta as u8,
                if relocated { 16 } else { 4 },
                1072,
                None,
            )?;
            vec![Record::new("alpha_depth")?, sampler]
        };
    let base = match (immediate, relocated) {
        (_, false) => 14,
        (true, true) => 4,
        (false, true) => 10,
    };
    let texture = heap_load(
        heap,
        RootType::ResourceHeap,
        14 + delta as u8,
        base,
        0,
        Some(shifted),
    )?;
    out.extend([lookup, texture, scale, threshold]);
    Some(out)
}

// Candidate only. Sampling is unconditional: even a proof that every lane
// survives must validate the original immutable bindings and the UV producer.
fn export_alpha(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    use winmac_shader::native::Usage;
    let StageIo::Ps {
        inputs,
        input_addr: 2,
        db_shader_control: 0x50,
        patches,
    } = &n.io
    else {
        return None;
    };
    let [uv] = inputs.as_slice() else {
        return None;
    };
    let (sampler, resources) = match n.used.as_slice() {
        [sampler, resources @ ..] if sampler.kind == ResourceType::Sampler => {
            (Some(sampler), resources)
        }
        resources => (None, resources),
    };
    let [index, scale, threshold, constants] = resources else {
        return None;
    };
    if !n.wave64
        || n.vgprs != 4
        || !patches.is_empty()
        || uv.usage != Usage::Generic
        || uv.row != 1
        || uv.attr != 0
        || uv.mask != 3
        || uv.flat
        || uv.fp16
        || uv.pack2
        || uv.row2 != 0
        || n.used.iter().any(|u| u.dwords != 4)
        || [index, scale, threshold]
            .iter()
            .any(|u| u.kind != ResourceType::Srv || u.root != RootType::Table)
        || (
            index.user_data,
            index.slot,
            index.table_offset_dwords,
            index.stride,
        ) != (8, 0, 464, 1)
        || (scale.user_data, scale.slot, scale.stride) != (9, 1, 128)
        || (threshold.user_data, threshold.slot, threshold.stride) != (9, 1, 68)
        || constants.kind != ResourceType::Cbv
        || constants.root != RootType::Constants
        || constants.table_offset_dwords != 0
        || constants.stride != 0
    {
        return None;
    }
    let relocated = match (
        constants.user_data,
        constants.slot,
        scale.table_offset_dwords,
        threshold.table_offset_dwords,
    ) {
        (12, 3, 0, 8) => false,
        (13, 4, 0, 8 | 16) | (13, 4, 8, 16) => true,
        _ => return None,
    };
    // Resource tracking identifies the table base, not its individual slots.
    // Resolve each descriptor against the declared register at its byte offset.
    for u in [index, scale, threshold] {
        let mut slots = n.layout.iter().filter(|r| {
            r.root == RootType::Table
                && r.user_data == u.user_data
                && r.slot == u.slot
                && r.table_offset_dwords == u.table_offset_dwords
        });
        let slot = slots.next()?;
        if slot.sgprs != 1 || slot.base_register != u.lower_bound || slots.next().is_some() {
            return None;
        }
    }
    let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let io = io::raise(&p, n).ok()?;
    let primitive = io.initialized_sgprs?.checked_sub(2)?;
    if let Some(u) = sampler {
        if u.root != RootType::ImmediateSampler
            || (u.lower_bound, u.user_data, u.table_offset_dwords, u.stride) != (7, 0, 0, 0)
            || !matches!(
                (
                    relocated,
                    primitive,
                    u.slot,
                    scale.table_offset_dwords,
                    threshold.table_offset_dwords
                ),
                (false, 15, 11 | 12, 0, 8)
                    | (true, 16, 11, 0, 8)
                    | (true, 17, 10, 0, 8 | 16)
                    | (true, 17, 18 | 19, 0, 8)
            )
        {
            return None;
        }
        let mut roots = n
            .layout
            .iter()
            .filter(|r| r.root == RootType::ImmediateSampler && r.slot == u.slot);
        let root = roots.next()?;
        if (
            root.base_register,
            root.user_data,
            root.table_offset_dwords,
            root.sgprs,
        ) != (7, 0, 0, 0)
            || roots.next().is_some()
        {
            return None;
        }
    } else if primitive != 16 + u8::from(relocated) {
        return None;
    }
    let sites = alpha_code(
        &p,
        &st,
        relocated,
        sampler.is_some(),
        primitive,
        (4 * scale.table_offset_dwords) as i32,
        (4 * threshold.table_offset_dwords) as i32,
    )?;
    let entry = &p.blocks[0].insts;
    let AlphaSites {
        first,
        second,
        sample,
        ..
    } = sites;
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
    if io.interps.len() != 2
        || io.inputs
            != [
                (entry[first].read(Reg::V(0))?, bary(0)),
                (entry[second].read(Reg::V(1))?, bary(1)),
            ]
        || io.exports != [null((1, 3)), null((2, 2))]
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
            first: vec![(0, first + j)],
            unless: vec![],
        };
        let reg = Reg::V(2 + j as u8);
        if *site != (0, second + j)
            || *interp != expected
            || entry[sample].read(reg)? != entry[site.1].write(reg)?
        {
            return None;
        }
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let out = alpha_bindings(n, entry, &res, relocated, sampler.is_some(), sites)?;
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}

// Both routes require exact texel centers, frozen point-sampled views and
// unsigned CB[30] >= CB[31] to bypass the layer loop. material_pixel uses
// row-2 fullscreen UVs. raster_material requires CB[4] == width == height
// and (CB[32] & 8) == 0; the x4 control read extends through byte 135.
mod material {
    use super::*;
    use pixel_ops::{Definitions, check, load, s, sop, v, valu};
    use winmac_shader::ir::{Program, Value};
    use winmac_shader::native::{PsInput, Usage};
    use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

    // (CBV byte offset, channel) for each value produced on the selected edge.
    type Channels = std::collections::BTreeMap<Value, (u32, usize)>;

    fn entry(
        n: &winmac_shader::NativeProgram,
        p: &Program,
        st: &Structured,
        io: &io::Io,
        header: &mut Record,
    ) -> Option<(Definitions, Channels)> {
        use Operand::{Const, Literal};
        let block = p.blocks.first()?;
        let e = &block.insts;
        let count = header.width as usize;
        // Register allocation of the pointer copies, CBV, control pair and UV.
        let (table, heap, cb, control, uv) = match count {
            1 => (20, 24, 8, 26, [2, 3]),
            2 => (32, 28, 20, 30, [6, 7]),
            3 => (40, 36, 28, 38, [6, 7]),
            4 => (46, 44, 36, 24, [6, 7]),
            5 => (56, 52, 44, 54, [11, 10]),
            _ => return None,
        };
        let sampler = cb + 4;
        let mov = |dst, src| ("s_mov_b32", sop(s(dst, 1), &[src]));
        let interp = |index, chan, src, dst| {
            (
                if src == 0 {
                    "v_interp_p1_f32"
                } else {
                    "v_interp_p2_f32"
                },
                Fields::Vintrp {
                    dst: v(dst),
                    src: v(src),
                    attr: Operand::Attr {
                        index,
                        chan,
                        high: false,
                    },
                },
            )
        };
        let exec = s(126, 2);
        let zero = Const(128);
        let mut ops = vec![
            ("s_mov_b64", sop(s(18, 2), &[exec])),
            ("s_wqm_b64", sop(exec, &[exec])),
            mov(table, s(9, 1)),
            mov(table + 1, zero),
            mov(heap, s(15, 1)),
            ("s_load_dwordx4", load(s(cb, 4), s(table, 2), 96)),
            mov(heap + 1, zero),
            mov(124, s(17, 1)),
            mov(sampler, zero),
            interp(1, 0, 0, uv[0]),
            interp(1, 1, 0, uv[1]),
            mov(sampler + 1, Literal(0x00c00000)),
            ("s_brev_b32", sop(s(sampler + 2, 1), &[Const(168)])),
            mov(sampler + 3, zero),
            interp(1, 0, 1, uv[0]),
            interp(1, 1, 1, uv[1]),
        ];
        if e.len() != 23 + 4 * count
            || !block.preds.is_empty()
            || !block.phis.is_empty()
            || io.initialized_sgprs != Some(19)
            || st.guards[0].iter().any(Option::is_some)
            || !st.discards.is_empty()
        {
            return None;
        }
        let bary = |index| io::Input::Barycentric {
            kind: io::Barycentric::PerspectiveCenter,
            index,
        };
        if io.inputs
            != [
                (e[9].read(Reg::V(0))?, bary(0)),
                (e[14].read(Reg::V(1))?, bary(1)),
            ]
        {
            return None;
        }
        for (j, &dst) in uv.iter().enumerate() {
            let expected = io::Interp::Interpolated {
                attribute: io::Attribute {
                    usage: Usage::Generic,
                    row: 2,
                    channel: j as u8,
                    high: false,
                },
                barycentric: io::Barycentric::PerspectiveCenter,
                first: vec![(0, 9 + j)],
                unless: vec![],
            };
            if !io.interps.contains(&((0, 14 + j), expected))
                || e[14 + j].read(Reg::V(dst))? != e[9 + j].write(Reg::V(dst))?
            {
                return None;
            }
        }
        // The row-1 interpolation is dead on this edge. It can straddle the samples.
        let split = count == 4 && e[16].name() == "v_interp_p1_f32";
        if count == 5 {
            ops.extend([
                interp(0, 0, 0, 13),
                interp(0, 1, 0, 14),
                interp(0, 0, 1, 13),
                interp(0, 1, 1, 14),
            ]);
        }
        if split {
            ops.extend([interp(0, 1, 0, 11), interp(0, 1, 1, 11)]);
        }
        let indices = ops.len();
        let mut last = 0;
        for j in 0..count {
            let Fields::Smem { offset, .. } = e[indices + j].fields else {
                return None;
            };
            if !matches!(offset, 32 | 48 | 64 | 80 | 96)
                || offset <= last
                || (j == 0 && offset != 32)
            {
                return None;
            }
            last = offset;
            header.src[j] = offset as u64;
            ops.push(("s_buffer_load_dword", load(s(j as u8, 1), s(cb, 4), offset)));
        }
        // Limit the proof to the observed layouts and register bounds.
        let vgprs = match &header.src[..count] {
            [32, 80] => 35,
            [32, 64, 80, 96] => return None,
            _ => 24 + count as u16 * 4,
        };
        if n.vgprs != vgprs {
            return None;
        }
        let pair = ("s_buffer_load_dwordx2", load(s(control, 2), s(cb, 4), 120));
        let cmp = (
            "s_cmp_ge_u32",
            Fields::Sop {
                dst: None,
                src: vec![s(control, 1), s(control + 1, 1)],
                imm: None,
            },
        );
        let mut pair_site = ops.len();
        if count != 4 {
            ops.push(pair.clone());
        }
        let shift_regs = match count {
            3 => [0, 8, 46, 0, 0],
            5 => [0, 8, 30, 28, 62],
            _ => [0, 8, 20, 30, 0],
        };
        for (j, &dst) in shift_regs[..count].iter().enumerate() {
            ops.push(("s_lshl_b32", sop(s(dst, 1), &[s(j as u8, 1), Const(133)])));
        }
        if count == 1 {
            ops.push(cmp.clone());
        }
        let tex_regs = match count {
            3 => [56, 8, 20, 0, 0],
            5 => [72, 8, 20, 88, 36],
            _ => [0, 8, 20, 28, 0],
        };
        for j in 0..count {
            ops.push((
                "s_load_dwordx8",
                Fields::Smem {
                    data: Some(s(tex_regs[j], 8)),
                    base: s(heap, 2),
                    offset: 0,
                    soffset: s(shift_regs[j], 1),
                    cache: Default::default(),
                },
            ));
        }
        if count != 1 && count != 4 {
            ops.push(cmp.clone());
        }
        let samples = ops.len();
        let mut channels = Channels::new();
        for j in 0..count {
            ops.push((
                "image_sample",
                sample_fields(
                    &e[samples + j],
                    n.vgprs,
                    uv,
                    tex_regs[j],
                    sampler,
                    header.src[j] as u32,
                    &mut channels,
                )?,
            ));
        }
        if count == 4 {
            pair_site = ops.len();
            ops.push(pair);
        }
        if split {
            ops.extend([interp(0, 0, 0, 6), interp(0, 0, 1, 6)]);
        } else if count != 5 {
            ops.extend([
                interp(0, 0, 0, uv[0]),
                interp(0, 1, 0, uv[1]),
                interp(0, 0, 1, uv[0]),
                interp(0, 1, 1, uv[1]),
            ]);
        }
        if count == 4 {
            ops.push(cmp);
        }
        let compare = e.iter().find(|i| i.name() == "s_cmp_ge_u32")?;
        let (_, branch) = uniform_edge(p, st, 0, compare)?;
        ops.push(("s_cbranch_scc1", branch));
        let defs = check(e, &ops, p.inputs.iter().copied().collect())?;
        for reg in [Reg::S(control), Reg::S(control + 1)] {
            if compare.read(reg)? != e[pair_site].write(reg)? {
                return None;
            }
        }
        Some((defs, channels))
    }

    // Both families export the sampled channels verbatim except byte 48,
    // whose RGB result must be completed by an explicit one in finish().
    fn sample_fields(
        i: &Inst,
        vgprs: u16,
        uv: [u8; 2],
        texture: u8,
        sampler: u8,
        offset: u32,
        channels: &mut Channels,
    ) -> Option<Fields> {
        let Fields::Image {
            data: Operand::Vector { reg, .. },
            ..
        } = i.fields
        else {
            return None;
        };
        let dwords = if offset == 48 { 3 } else { 4 };
        if u16::from(reg.checked_add(dwords)?) > vgprs {
            return None;
        }
        for k in 0..dwords {
            channels.insert(i.write(Reg::V(reg + k))?, (offset, k as usize));
        }
        let addr = if uv[1] == uv[0] + 1 {
            vec![Operand::Vector {
                reg: uv[0],
                dwords: 2,
            }]
        } else {
            vec![v(uv[0]), v(uv[1])]
        };
        Some(Fields::Image {
            data: Operand::Vector { reg, dwords },
            addr,
            rsrc: s(texture, 8),
            sampler: Some(s(sampler, 4)),
            dmask: if offset == 48 { 7 } else { 15 },
            dim: 1,
            unorm: false,
            r128: false,
            a16: false,
            d16: false,
            tfe: false,
            lwe: false,
            cache: Default::default(),
        })
    }

    fn sites(e: &[Inst], name: &str) -> Vec<usize> {
        e.iter()
            .enumerate()
            .filter_map(|(j, i)| (i.name() == name).then_some(j))
            .collect()
    }

    // Raster variants use position rather than interpolated UVs. Keep the
    // selected normalization condition tied to the original x4 load.
    struct Raster {
        mask: u8,
        flags: (Reg, Value),
    }

    // Check the machine edge and the exact uniform condition in the lane CFG.
    fn uniform_edge(
        p: &Program,
        st: &Structured,
        b: usize,
        compare: &Inst,
    ) -> Option<(usize, Fields)> {
        let block = &p.blocks[b];
        let branch = block.insts.last()?;
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = st.exits[b]
        else {
            return None;
        };
        let scc = compare.write(Reg::Scc)?;
        let delta = p
            .blocks
            .get(taken)?
            .offset
            .checked_sub(branch.machine.offset + 4)?;
        if delta % 4 != 0
            || delta / 4 > i16::MAX as usize
            || not_taken != b + 1
            || block.exit != (Exit::Branch { taken, not_taken })
            || branch.read(Reg::Scc)? != scc
            || st.bools.node(when)? != (Atom::Uniform(scc), Bool::FALSE, Bool::TRUE)
        {
            return None;
        }
        Some((
            taken,
            Fields::Sopp {
                imm: (delta / 4) as u16,
            },
        ))
    }

    // Position.xy * rcp(float(CB[4])) is the same center grid only for a
    // matching square power-of-two viewport. The linker must check CB[4].
    fn raster_entry(
        n: &winmac_shader::NativeProgram,
        p: &Program,
        st: &Structured,
        io: &io::Io,
        header: &mut Record,
    ) -> Option<(Definitions, Channels, Raster)> {
        use Operand::{Const, Literal};
        let block = p.blocks.first()?;
        let e = &block.insts;
        let count = header.width as usize;
        // The narrow SGPR schedule reuses s0:7 for successive descriptors.
        let (mask, cb, control, sampler) = match (count, n.vgprs) {
            (1, 28) => (36, 16, 28, 44),
            (2, 32) => (36, 24, 28, 40),
            (3, 36) => (40, 32, 28, 44),
            (4, 38 | 40) if e.get(4)?.write(Reg::S(8)).is_some() => (52, 44, 40, 56),
            (4, 40) | (5, 42) => (36, 16, 28, 12),
            _ => return None,
        };
        let narrow = sampler == 12;
        if e.len() != 24 + 4 * count
            || !block.preds.is_empty()
            || !block.phis.is_empty()
            || io.initialized_sgprs != Some(14)
            || st.guards[0].iter().any(Option::is_some)
            || !st.discards.is_empty()
        {
            return None;
        }
        let input = |r| {
            p.inputs
                .iter()
                .find(|(reg, _)| *reg == Reg::V(r))
                .map(|(_, id)| *id)
        };
        let bary = |index| io::Input::Barycentric {
            kind: io::Barycentric::PerspectiveCenter,
            index,
        };
        if io.inputs
            != [
                (input(0)?, bary(0)),
                (input(1)?, bary(1)),
                (input(2)?, io::Input::Position(0)),
                (input(3)?, io::Input::Position(1)),
            ]
            || io.interps.len() != 2
        {
            return None;
        }
        let zero = Const(128);
        let mov = |dst, src| ("s_mov_b32", sop(s(dst, 1), &[src]));
        let table = if narrow { 20 } else { 14 };
        let exec = s(126, 2);
        let mut ops = vec![
            ("s_mov_b64", sop(s(mask, 2), &[exec])),
            ("s_wqm_b64", sop(exec, &[exec])),
            mov(table, s(9, 1)),
            mov(table + 1, zero),
            if narrow {
                mov(124, s(12, 1))
            } else {
                mov(8, s(11, 1))
            },
            ("s_load_dwordx4", load(s(cb, 4), s(table, 2), 32)),
        ];
        if narrow {
            ops.extend([mov(8, s(11, 1)), mov(11, zero)]);
        } else {
            ops.push(mov(11, zero));
        }
        let sampler_start = if narrow { 10 } else { 7 };
        let words = [
            mov(sampler, zero),
            mov(sampler + 1, Literal(0x00c00000)),
            ("s_brev_b32", sop(s(sampler + 2, 1), &[Const(168)])),
            mov(sampler + 3, zero),
        ];
        let [flags] = sites(e, "s_buffer_load_dwordx4")[..] else {
            return None;
        };
        let [cmp] = sites(e, "s_cmp_ge_u32")[..] else {
            return None;
        };
        let [convert] = sites(e, "v_cvt_f32_u32")[..] else {
            return None;
        };
        let [rcp] = sites(e, "v_rcp_iflag_f32")[..] else {
            return None;
        };
        let [x, y] = sites(e, "v_mul_legacy_f32")[..] else {
            return None;
        };
        let loads = sites(e, "s_buffer_load_dword");
        if loads.len() != count + 1
            || sites(e, "v_interp_p1_f32").len() != 2
            || sites(e, "v_interp_p2_f32").len() != 2
        {
            return None;
        }
        let dim = u8::from(narrow);
        let tmp = if narrow { 0 } else { 4 };
        let Reg::V(uv) = e[x].writes.first()?.0 else {
            return None;
        };
        if !matches!(uv, 2 | 6 | 9) {
            return None;
        }
        for (site, producer, r) in [
            (convert, loads[0], Reg::S(dim)),
            (rcp, convert, Reg::V(tmp)),
            (x, rcp, Reg::V(tmp)),
            (y, rcp, Reg::V(tmp)),
            (cmp, flags, Reg::S(control)),
            (cmp, flags, Reg::S(control + 1)),
        ] {
            if e[site].read(r)? != e[producer].write(r)? {
                return None;
            }
        }
        if e[x].read(Reg::V(2))? != input(2)? || e[y].read(Reg::V(3))? != input(3)? {
            return None;
        }
        let mut channels = Channels::new();
        let (mut index, mut shift, mut texture, mut sample) = (0, 0, 0, 0);
        let shift_regs = if narrow {
            [0; 5]
        } else if count == 1 {
            [1; 5]
        } else {
            [0, 9, 13, 32, 0]
        };
        let tex_regs = if narrow { [0; 5] } else { [0, 16, 24, 32, 0] };
        let mut indices = [0; 5];
        let (_, branch) = uniform_edge(p, st, 0, &e[cmp])?;
        let mut seen = [false; 2];
        for (j, i) in e.iter().enumerate().take(e.len() - 1).skip(ops.len()) {
            if (sampler_start..sampler_start + 4).contains(&j) {
                ops.push(words[j - sampler_start].clone());
                continue;
            }
            if !narrow && j == 11 {
                ops.push(mov(124, s(12, 1)));
                continue;
            }
            let fields = match i.name() {
                "v_interp_p1_f32" | "v_interp_p2_f32" => {
                    let Fields::Vintrp {
                        dst,
                        attr:
                            Operand::Attr {
                                chan: chan @ 0..=1, ..
                            },
                        ..
                    } = i.fields
                    else {
                        return None;
                    };
                    let Reg::V(d) = reg(dst)? else { return None };
                    if u16::from(d) >= n.vgprs {
                        return None;
                    }
                    let phase = u8::from(i.name() == "v_interp_p2_f32");
                    if phase == 1 {
                        let (
                            _,
                            io::Interp::Interpolated {
                                attribute,
                                barycentric: io::Barycentric::PerspectiveCenter,
                                first,
                                unless,
                            },
                        ) = io.interps.iter().find(|(site, _)| *site == (0, j))?
                        else {
                            return None;
                        };
                        if *attribute
                            != (io::Attribute {
                                usage: Usage::Generic,
                                row: 1,
                                channel: chan,
                                high: false,
                            })
                            || first.len() != 1
                            || first[0].0 != 0
                            || !unless.is_empty()
                            || seen[chan as usize]
                        {
                            return None;
                        }
                        seen[chan as usize] = true;
                    }
                    Fields::Vintrp {
                        dst,
                        src: v(phase),
                        attr: Operand::Attr {
                            index: 0,
                            chan,
                            high: false,
                        },
                    }
                }
                "s_buffer_load_dword" if j == loads[0] => load(s(dim, 1), s(cb, 4), 16),
                "s_buffer_load_dword" if index < count => {
                    let Fields::Smem { offset, .. } = i.fields else {
                        return None;
                    };
                    if !matches!(offset, 32 | 48 | 64 | 80 | 96)
                        || (index == 0 && offset != 32)
                        || (index > 0 && header.src[index - 1] >= offset as u64)
                    {
                        return None;
                    }
                    header.src[index] = offset as u64;
                    let dst = if narrow {
                        if count == 5 {
                            [0, 22, 9, 0, 0][index]
                        } else {
                            [0, 9, 0, 0][index]
                        }
                    } else {
                        index as u8 + 1
                    };
                    indices[index] = dst;
                    index += 1;
                    load(s(dst, 1), s(cb, 4), offset)
                }
                "s_buffer_load_dwordx4" => load(s(control, 4), s(cb, 4), 120),
                "v_cvt_f32_u32" => valu(v(tmp), &[s(dim, 1)]),
                "v_rcp_iflag_f32" => valu(v(tmp), &[v(tmp)]),
                "v_mul_legacy_f32" => {
                    let k = u8::from(j == y);
                    valu(v(uv + k), &[v(2 + k), v(tmp)])
                }
                "s_lshl_b32" if shift < index => {
                    let k = shift;
                    shift += 1;
                    sop(s(shift_regs[k], 1), &[s(indices[k], 1), Const(133)])
                }
                "s_load_dwordx8" if texture < shift => {
                    let k = texture;
                    texture += 1;
                    Fields::Smem {
                        data: Some(s(tex_regs[k], 8)),
                        base: s(10, 2),
                        offset: 0,
                        soffset: s(shift_regs[k], 1),
                        cache: Default::default(),
                    }
                }
                "s_cmp_ge_u32" => Fields::Sop {
                    dst: None,
                    src: vec![s(control, 1), s(control + 1, 1)],
                    imm: None,
                },
                "image_sample" if sample < texture => {
                    for k in [
                        x,
                        y,
                        sampler_start,
                        sampler_start + 1,
                        sampler_start + 2,
                        sampler_start + 3,
                    ] {
                        let [(r, id)] = e[k].writes.as_slice() else {
                            return None;
                        };
                        if i.read(*r) != Some(*id) {
                            return None;
                        }
                    }
                    let j = sample;
                    sample += 1;
                    sample_fields(
                        i,
                        n.vgprs,
                        [uv, uv + 1],
                        tex_regs[j],
                        sampler,
                        header.src[j] as u32,
                        &mut channels,
                    )?
                }
                _ => return None,
            };
            ops.push((i.name(), fields));
        }
        if sample != count || seen != [true, true] {
            return None;
        }
        ops.push(("s_cbranch_scc1", branch));
        let defs = check(e, &ops, p.inputs.iter().copied().collect())?;
        let flag = Reg::S(control + 2);
        Some((
            defs,
            channels,
            Raster {
                mask,
                flags: (flag, e[flags].write(flag)?),
            },
        ))
    }

    // Prove all descriptors used before the branch. The loop's SRV and
    // samplers are deliberately not part of this path's binding contract.
    fn bindings(
        n: &winmac_shader::NativeProgram,
        res: &Resources,
        e: &[Inst],
        header: &Record,
        raster: bool,
    ) -> Option<Vec<Record>> {
        let count = header.width as usize;
        let mut indices = sites(e, "s_buffer_load_dword");
        let shifts = sites(e, "s_lshl_b32");
        let textures = sites(e, "s_load_dwordx8");
        let samples = sites(e, "image_sample");
        if indices.len() != count + usize::from(raster)
            || shifts.len() != count
            || textures.len() != count
            || samples.len() != count
        {
            return None;
        }
        let (table_offset, heap) = if raster { (32, 10) } else { (96, 15) };
        let descriptor = |site, role| {
            res.descriptors
                .iter()
                .find(|d| d.site == (0, site) && d.role == role)
                .map(|d| &d.source)
        };
        let loaded = |site, load| {
            descriptor(site, Role::Resource)
                == Some(&Source::Loaded {
                    load: (0, load),
                    first: 0,
                })
                && e[load]
                    .writes
                    .iter()
                    .all(|&(reg, id)| e[site].read(reg) == Some(id))
        };
        let control = |site: usize, width, displacement| {
            let mut r = Record::new(e[site].name())?;
            binding(&mut r, n, res, (0, site), ResourceType::Cbv, 4)?;
            if (r.table, r.offset, r.stride) != (9, table_offset, 0)
                || !loaded(site, 5)
                || e[site].writes.len() != width
            {
                return None;
            }
            r.block = 0;
            r.index = site as u32;
            r.width = width as u32;
            r.displacement = displacement;
            for (dst, (_, id)) in r.dst.iter_mut().zip(&e[site].writes) {
                *dst = id.0;
            }
            for (src, (_, id)) in r.src.iter_mut().zip(&e[5].writes) {
                *src = id.0.into();
            }
            Some(r)
        };
        let mut records = Vec::new();
        if raster {
            let [flags] = sites(e, "s_buffer_load_dwordx4")[..] else {
                return None;
            };
            if indices[0] >= flags {
                return None;
            }
            records.push(control(indices.remove(0), 1, 16)?);
            records.push(control(flags, 4, 120)?);
        } else {
            let [pair] = sites(e, "s_buffer_load_dwordx2")[..] else {
                return None;
            };
            records.push(control(pair, 2, 120)?);
        }
        for j in 0..count {
            let load = textures[j];
            let sample = samples[j];
            let [(index, index_id)] = e[indices[j]].writes.as_slice() else {
                return None;
            };
            let (_, a) = res.scalar.iter().find(|(site, _)| *site == (0, load))?;
            let root = n.layout.get(a.param)?;
            let (shifted, id) = *e[shifts[j]].writes.first()?;
            if root.root != RootType::ResourceHeap
                || (
                    root.user_data,
                    root.slot,
                    root.sgprs,
                    root.table_offset_dwords,
                ) != (heap, 0, 1, 0)
                || a.offset != 0
                || a.dynamic != Some(id)
                || !loaded(indices[j], 5)
                || e[shifts[j]].read(*index)? != *index_id
                || e[load].read(shifted)? != id
                || !loaded(sample, load)
                || !matches!(descriptor(sample, Role::Sampler), Some(Source::Constant(words))
                    if words.as_slice() == [0, 0x00c00000, 0x14000000, 0])
            {
                return None;
            }
            // Include the noncontiguous UV pair and all four sampler words.
            if raster {
                continue;
            } // raster_entry checks the interleaved producers.
            for k in [8, 11, 12, 13, 14, 15] {
                let [(reg, id)] = e[k].writes.as_slice() else {
                    return None;
                };
                if e[sample].read(*reg) != Some(*id) {
                    return None;
                }
            }
        }
        Some(records)
    }

    // Join either directly or after an edge-local register shuffle. Never
    // import a definition from the unexecuted predecessor, even for EXEC.
    fn finish(
        p: &Program,
        st: &Structured,
        io: &io::Io,
        mut defs: Definitions,
        mut channels: Channels,
        header: &Record,
        raster: Option<Raster>,
    ) -> Option<()> {
        let Exit::Branch { taken, .. } = p.blocks[0].exit else {
            return None;
        };
        let end = p.blocks.len() - 1;
        let count = header.width as usize;
        let join = if raster.is_some() {
            end.checked_sub(2)?
        } else {
            end
        };
        if taken < 2 || taken > join || join - taken > 1 || io.exports.len() != count {
            return None;
        }
        let mut pred = 0;
        let mut target = 0;
        for b in (taken..=join).chain((join != end).then_some(end)) {
            let block = &p.blocks[b];
            if st.guards[b].iter().any(Option::is_some) {
                return None;
            }
            if b == join || b == end {
                if (b == end && (block.exit != Exit::End || st.exits[b] != LaneExit::End))
                    || block.preds.len() != 2
                {
                    return None;
                }
                let edge = block.preds.iter().position(|&x| x == pred)?;
                for phi in &block.phis {
                    let incoming = phi.args[edge];
                    if defs.insert(phi.reg, phi.value) != Some(incoming) {
                        return None;
                    }
                    if let Some(&c) = channels.get(&incoming) {
                        channels.insert(phi.value, c);
                    }
                }
            } else if block.exit != Exit::Jump(join)
                || st.exits[b] != LaneExit::Jump(join)
                || block.preds != [0]
                || !block.phis.is_empty()
            {
                return None;
            }
            let exec = s(126, 2);
            let mut ops = Vec::new();
            if b == taken {
                let mask = raster.as_ref().map_or(18, |r| r.mask);
                ops.push(("s_and_b64", sop(exec, &[exec, s(mask, 2)])));
            }
            // Skip normalization only when bit 3 of CB[32] is clear.
            if let Some(r) = &raster
                && b == join
            {
                let (reg, id) = r.flags;
                let Reg::S(flag) = reg else { return None };
                let [and, cmp, _] = block.insts.get(ops.len()..)? else {
                    return None;
                };
                let (target, branch) = uniform_edge(p, st, b, cmp)?;
                if target != end
                    || and.read(reg)? != id
                    || cmp.read(Reg::S(0))? != and.write(Reg::S(0))?
                {
                    return None;
                }
                ops.extend([
                    (
                        "s_and_b32",
                        sop(s(0, 1), &[s(flag, 1), Operand::Const(136)]),
                    ),
                    (
                        "s_cmp_eq_u32",
                        Fields::Sop {
                            dst: None,
                            src: vec![s(0, 1), Operand::Const(128)],
                            imm: None,
                        },
                    ),
                    ("s_cbranch_scc1", branch),
                ]);
            }
            for (j, i) in block.insts.iter().enumerate().skip(ops.len()) {
                match (&i.fields, i.name()) {
                    (Fields::Valu(op), "v_mov_b32") if target == 0 => {
                        let [src] = op.src.as_slice() else {
                            return None;
                        };
                        let dst = op.dst?;
                        let Reg::V(d) = reg(dst)? else { return None };
                        let c = match *src {
                            Operand::Const(242) if header.src[..count].contains(&48) => (48, 3),
                            Operand::Vector { .. } => *channels.get(&i.read(reg(*src)?)?)?,
                            _ => return None,
                        };
                        channels.insert(i.write(Reg::V(d))?, c);
                        ops.push(("v_mov_b32", valu(dst, &[*src])));
                    }
                    (Fields::Exp { src, .. }, "exp") if b == end => {
                        let export = io.exports.get(target)?;
                        let done = target + 1 == count;
                        if export.site != (b, j)
                            || export.target != io::Target::Color(target as u8)
                            || export.compressed
                            || export.done != done
                        {
                            return None;
                        }
                        for (k, &operand) in src.iter().enumerate() {
                            let id = i.read(reg(operand?)?)?;
                            if export.values[k] != Some(id)
                                || channels.get(&id) != Some(&(header.src[target] as u32, k))
                            {
                                return None;
                            }
                        }
                        ops.push((
                            "exp",
                            Fields::Exp {
                                target: target as u8,
                                src: *src,
                                compr: false,
                                done,
                                vm: done,
                            },
                        ));
                        target += 1;
                    }
                    (_, "s_endpgm")
                        if b == end && j + 1 == block.insts.len() && target == count =>
                    {
                        ops.push(("s_endpgm", Fields::Sopp { imm: 0 }))
                    }
                    _ => return None,
                }
            }
            defs = check(&block.insts, &ops, defs)?;
            pred = b;
        }
        (target == count && p.blocks[end].insts.last()?.name() == "s_endpgm").then_some(())
    }

    pub(super) fn export(
        n: &winmac_shader::NativeProgram,
        report: &mut Report,
    ) -> Option<Vec<Record>> {
        let StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control: 16,
            patches,
        } = &n.io
        else {
            return None;
        };
        let input = |attr, mask| PsInput {
            usage: Usage::Generic,
            row: attr + 1,
            mask,
            attr,
            flat: false,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        let [sampler, layers, cb] = n.used.as_slice() else {
            return None;
        };
        let raster = match (*input_addr, inputs.as_slice()) {
            (2, rows) if rows == [input(0, 7), input(1, 3)] => false,
            (0x302, rows) if rows == [input(0, 15)] => true,
            _ => return None,
        };
        let width = patches.len();
        if !n.wave64
            || !(1..=5).contains(&width)
            || (raster && (layers.lower_bound, sampler.lower_bound, sampler.slot) != (19, 15, 14))
            || n.used.iter().any(|u| u.dwords != 4)
            || sampler.kind != ResourceType::Sampler
            || sampler.root != RootType::ImmediateSampler
            || (
                sampler.user_data,
                sampler.table_offset_dwords,
                sampler.stride,
            ) != (0, 0, 0)
            || !n.layout.iter().any(|r| {
                r.root == RootType::ImmediateSampler
                    && r.slot == sampler.slot
                    && r.base_register == sampler.lower_bound
                    && r.sgprs == 0
            })
            || layers.kind != ResourceType::Srv
            || layers.root != RootType::Table
            || (
                layers.user_data,
                layers.slot,
                layers.table_offset_dwords,
                layers.stride,
            ) != (9, 1, 0, 304)
            || cb.kind != ResourceType::Cbv
            || cb.root != RootType::Table
            || (
                cb.user_data,
                cb.slot,
                cb.table_offset_dwords,
                cb.stride,
                cb.lower_bound,
            ) != if raster {
                (9, 1, 8, 0, 4)
            } else {
                (9, 1, 24, 0, 21)
            }
        {
            return None;
        }
        // Tracking a table pointer alone does not identify its slot.
        for u in [cb, layers] {
            let mut slots = n.layout.iter().filter(|r| {
                r.root == RootType::Table
                    && r.user_data == 9
                    && r.slot == 1
                    && r.table_offset_dwords == u.table_offset_dwords
            });
            let r = slots.next()?;
            if r.sgprs != 1 || r.base_register != u.lower_bound || slots.next().is_some() {
                return None;
            }
        }
        let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
        let st = st.ok()?;
        let io = io::raise(&p, n).ok()?;
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
        let mut header = Record::new(if raster {
            "raster_material"
        } else {
            "material_pixel"
        })?;
        header.width = width as u32;
        let (defs, channels, extra) = if raster {
            let (defs, channels, r) = raster_entry(n, &p, &st, &io, &mut header)?;
            (defs, channels, Some(r))
        } else {
            let (defs, channels) = entry(n, &p, &st, &io, &mut header)?;
            (defs, channels, None)
        };
        let controls = bindings(n, &res, &p.blocks[0].insts, &header, raster)?;
        finish(&p, &st, &io, defs, channels, &header, extra)?;
        for (j, patch) in patches.iter().enumerate() {
            let (block, index) = io.exports[j].site;
            let inst = &p.blocks[block].insts[index];
            // Do not accept branches into the middle of an export patch,
            // even when the decoder drops its leading padding instructions.
            if patch.mrt as usize != j
                || p.blocks[block].offset > patch.offset as usize * 4
                || patch.code.len() != 6
                || patch.code[..4] != [0xbf800000; 4]
                || inst.machine.offset != (patch.offset as usize + 4) * 4
                || inst.machine.words != patch.code[4..]
            {
                return None;
            }
        }
        if report.emit.is_some() {
            report.analyze(&p, Some(&res));
        }
        report.send_graph(&p, Some(&st))?;
        Some(std::iter::once(header).chain(controls).collect())
    }
}

// Both parity programs use the same four-way selector. Save EXEC over
// s[0:1] only after consuming the first two words of the parameter load.
fn parity_select(
    index: Operand,
    selected: Operand,
    descriptor: Operand,
    words: u8,
) -> [(&'static str, Fields); 10] {
    use Operand::Const;
    use pixel_ops::{load, s, sop, valu};
    let exec = s(126, words);
    let vcc = s(106, words);
    let saved = s(0, words);
    let mov = if words == 2 { "s_mov_b64" } else { "s_mov_b32" };
    [
        ("v_cmp_eq_u32", valu(vcc, &[Const(129), index])),
        ("s_buffer_load_dwordx4", load(s(0, 4), descriptor, 16)),
        ("v_mov_b32", valu(selected, &[s(1, 1)])),
        ("v_cndmask_b32", valu(selected, &[s(0, 1), selected, vcc])),
        ("v_cmp_eq_u32", valu(vcc, &[Const(130), index])),
        (mov, sop(saved, &[exec])),
        ("v_cndmask_b32", valu(selected, &[selected, s(2, 1), vcc])),
        ("v_cmp_eq_u32", valu(vcc, &[Const(131), index])),
        ("v_cndmask_b32", valu(index, &[selected, s(3, 1), vcc])),
        // Ordered 1.0 > selected kills the lane. Equality survives.
        ("v_cmpx_gt_f32", valu(exec, &[Const(242), index])),
    ]
}

// Wave size changes both halves of the mask protocol, not the selector.
fn parity_code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
) -> Option<()> {
    use Operand::Const;
    use pixel_ops::{load, s, sop, v, valu};
    let (words, mov, remove, intersect) = if p.wave64 {
        (2, "s_mov_b64", "s_andn2_b64", "s_and_b64")
    } else {
        (1, "s_mov_b32", "s_andn2_b32", "s_and_b32")
    };
    let exec = s(126, words);
    let mask = s(4, words);
    let saved = s(0, words);
    let mut entry = vec![
        ("s_mov_b32", sop(s(2, 1), &[s(9, 1)])),
        ("s_mov_b32", sop(s(3, 1), &[Const(128)])),
        ("v_cvt_u32_f32", valu(v(0), &[v(3)])),
        ("s_load_dwordx4", load(s(0, 4), s(2, 2), 0)),
        ("v_cvt_u32_f32", valu(v(1), &[v(2)])),
        (mov, sop(mask, &[exec])),
        // v0 = ((uint(y) << 1) & 2) | (uint(x) & 1).
        ("v_lshlrev_b32", valu(v(0), &[Const(129), v(0)])),
        ("v_and_b32", valu(v(1), &[Const(129), v(1)])),
        ("v_and_or_b32", valu(v(0), &[v(0), Const(130), v(1)])),
    ];
    entry.extend(parity_select(v(0), v(1), s(0, 4), words));
    entry.extend([
        (remove, sop(mask, &[mask, exec])),
        ("s_cbranch_scc0", Fields::Sopp { imm: 16 }),
    ]);
    let exp = |target, value, done| Fields::Exp {
        target,
        src: [value; 4],
        compr: false,
        done,
        vm: done,
    };
    let live = [
        (intersect, sop(exec, &[saved, mask])),
        ("v_mov_b32", valu(v(4), &[Const(128)])),
        ("v_mov_b32", valu(v(5), &[Const(242)])),
        ("exp", exp(0, Some(v(4)), false)),
        ("exp", exp(1, Some(v(5)), true)),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    let empty = [
        (mov, sop(exec, &[mask])),
        ("exp", exp(9, None, true)),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    discard_code(p, st, &entry, &live, &empty)
}

// Only the parameter load is an operation for the consumer.
fn parity_params(
    n: &winmac_shader::NativeProgram,
    res: &Resources,
    entry: &[Inst],
    descriptor_site: usize,
    index: usize,
    base: u8,
) -> Option<Record> {
    let load = &entry[index];
    let mut params = Record::new(load.name())?;
    binding(&mut params, n, res, (0, index), ResourceType::Srv, 4)?;
    let desc = res
        .descriptors
        .iter()
        .find(|d| d.site == (0, index) && d.role == Role::Resource)?;
    if desc.source
        != (Source::Loaded {
            load: (0, descriptor_site),
            first: 0,
        })
        || (params.table, params.offset, params.stride) != (9, 0, 128)
    {
        return None;
    }
    params.block = 0;
    params.index = index as u32;
    params.width = 4;
    params.displacement = 16;
    for (j, dst) in params.dst.iter_mut().enumerate() {
        let reg = Reg::S(j as u8);
        let descriptor = Reg::S(base + j as u8);
        let word = load.write(reg)?;
        if load.read(descriptor)? != entry[descriptor_site].write(descriptor)?
            || entry[index + [2, 1, 5, 7][j]].read(reg)? != word
        {
            return None;
        }
        *dst = word.0;
    }
    Some(params)
}

fn export_parity(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 0x302,
        db_shader_control: 0x1050,
        patches,
    } = &n.io
    else {
        return None;
    };
    let [u] = n.used.as_slice() else { return None };
    if n.vgprs != 6
        || !inputs.is_empty()
        || !matches!(patches.as_slice(), [a,b] if a.mrt == 0 && b.mrt == 1)
        || u.kind != ResourceType::Srv
        || u.slot != 1
        || !matches!((n.wave64, u.lower_bound), (false, 10 | 12) | (true, 8 | 13))
    {
        return None;
    }
    let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    parity_code(&p, &st)?;
    let entry = &p.blocks[0].insts;
    let live = &p.blocks[1].insts;
    let io = io::raise(&p, n).ok()?;
    // Barycentrics are only old VGPR values of masked conversion writes.
    let bary = |index| io::Input::Barycentric {
        kind: io::Barycentric::PerspectiveCenter,
        index,
    };
    let export = |site, target, value, done| io::Export {
        site,
        target,
        values: [value; 4],
        compressed: false,
        done,
    };
    if !io.interps.is_empty()
        || io.inputs
            != [
                (entry[2].read(Reg::V(0))?, bary(0)),
                (entry[4].read(Reg::V(1))?, bary(1)),
                (entry[4].read(Reg::V(2))?, io::Input::Position(0)),
                (entry[2].read(Reg::V(3))?, io::Input::Position(1)),
            ]
        || io.exports
            != [
                export(
                    (1, 3),
                    io::Target::Color(0),
                    Some(live[1].write(Reg::V(4))?),
                    false,
                ),
                export(
                    (1, 4),
                    io::Target::Color(1),
                    Some(live[2].write(Reg::V(5))?),
                    true,
                ),
                export((2, 1), io::Target::Null, None, true),
            ]
    {
        return None;
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let params = parity_params(n, &res, entry, 3, 10, 0)?;
    if res.scalar.len() != 1 || res.descriptors.len() != 1 {
        return None;
    }
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    // The MRT writes are conditional on surviving the discard. Keep them
    // and the null exit in the graph, never as unconditional operations.
    report.send_graph(&p, Some(&st))?;
    Some(vec![Record::new("parity_pixel")?, params])
}

// Conditional skip only. The caller must freeze the identity SRV and prove
// all four floats at +16 are finite and strictly below 1, with no external
// effects (including depth/stencil, queries, other stages or pass actions).
// Otherwise run the original shader; we do not lower the survivor program.
mod parity_reject {
    use super::*;
    use Operand::Const;
    use pixel_ops::{check, load, s, sop, v, valu};
    use winmac_shader::ir::Program;
    use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

    fn gate(p: &Program, st: &Structured) -> Option<u8> {
        let entry = p.blocks.first()?;
        let code = &entry.insts;
        let taken = p.blocks.len() - 1;
        let empty = &p.blocks[taken];
        if code.len() != 23
            || !entry.phis.is_empty()
            || !entry.preds.is_empty()
            || entry.exit
                != (Exit::Branch {
                    taken,
                    not_taken: 1,
                })
            || st.exits[0]
                != (LaneExit::Branch {
                    when: Bool::FALSE,
                    taken,
                    not_taken: 1,
                })
            || empty.exit != Exit::End
            || st.exits[taken] != LaneExit::End
            || st.guards.iter().flatten().any(Option::is_some)
        {
            return None;
        }
        // Read scratch assignments from SSA, then require the decoded
        // operands below to agree. Keep them disjoint from the live masks.
        let Reg::S(table @ 72..=80) = code[2].writes.first()?.0 else {
            return None;
        };
        let Reg::S(base @ 56..=68) = code[4].writes.first()?.0 else {
            return None;
        };
        let Reg::V(y @ 13..=15) = code[5].writes.first()?.0 else {
            return None;
        };
        let Reg::S(spare @ 72..=82) = code[7].writes.first()?.0 else {
            return None;
        };
        let exec = s(126, 2);
        let mask = s(18, 2);
        let descriptor = s(base, 4);
        let mut prefix = vec![
            // WQM adds helpers, but the mask being cleared is original coverage.
            ("s_mov_b64", sop(mask, &[exec])),
            ("s_wqm_b64", sop(exec, &[exec])),
            ("s_mov_b32", sop(s(table, 1), &[s(9, 1)])),
            ("s_mov_b32", sop(s(table + 1, 1), &[Const(128)])),
            ("s_load_dwordx4", load(descriptor, s(table, 2), 0)),
            ("v_cvt_u32_f32", valu(v(y), &[v(3)])),
            ("v_cvt_u32_f32", valu(v(y + 1), &[v(2)])),
            ("s_mov_b32", sop(s(spare, 1), &[s(15, 1)])),
            ("v_lshlrev_b32", valu(v(5), &[Const(129), v(y)])),
            ("v_and_b32", valu(v(6), &[Const(129), v(y + 1)])),
            ("v_and_or_b32", valu(v(5), &[v(5), Const(130), v(6)])),
        ];
        prefix.extend(parity_select(v(5), v(6), descriptor, 2));
        let delta = empty.offset.checked_sub(code[22].machine.offset + 4)?;
        let imm = i16::try_from(delta / 4).ok()? as u16;
        prefix.extend([
            ("s_andn2_b64", sop(mask, &[mask, exec])),
            ("s_cbranch_scc0", Fields::Sopp { imm }),
        ]);
        let mut defs = check(code, &prefix, p.inputs.iter().copied().collect())?;
        let killed = code[20].write(Reg::S(126))?;
        let discard = *st.discards.get(&(0, 21))?;
        if st.bools.node(discard)? != (Atom::Lane(killed), Bool::FALSE, Bool::TRUE)
            || code[22].read(Reg::Scc)? != code[21].write(Reg::Scc)?
        {
            return None;
        }
        // Later kills share this exit. Follow just the entry edge through
        // both dwords of each phi, not the masks from the survivor subgraph.
        let edge = empty.preds.iter().position(|&b| b == 0)?;
        for phi in &empty.phis {
            if defs.insert(phi.reg, phi.value)? != *phi.args.get(edge)? {
                return None;
            }
        }
        check(
            &empty.insts,
            &[
                ("s_and_b64", sop(exec, &[exec, mask])),
                ("s_mov_b64", sop(exec, &[mask])),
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
            defs,
        )?;
        Some(base)
    }

    // With no survivors, the SCC branch bypasses this entire region. Also
    // exclude memory writes, atomics, messages and indirect transfers globally.
    fn read_only(i: &Inst) -> bool {
        match i.fields {
            Fields::Valu(_) | Fields::Vintrp { .. } | Fields::Exp { .. } => true,
            Fields::Image { .. } => {
                i.name() == "image_load" || i.name().starts_with("image_sample")
            }
            Fields::Smem { .. } => {
                i.name().starts_with("s_load_dword") || i.name().starts_with("s_buffer_load_dword")
            }
            Fields::Ds { gds: false, .. } => i.name() == "ds_swizzle_b32",
            Fields::Sop { .. } => matches!(
                i.name(),
                "s_mov_b32"
                    | "s_mov_b64"
                    | "s_movk_i32"
                    | "s_wqm_b64"
                    | "s_and_saveexec_b64"
                    | "s_and_b32"
                    | "s_and_b64"
                    | "s_andn2_b64"
                    | "s_or_b32"
                    | "s_or_b64"
                    | "s_xor_b64"
                    | "s_lshl_b32"
                    | "s_lshr_b32"
                    | "s_add_i32"
                    | "s_mul_i32"
                    | "s_cmp_eq_u32"
                    | "s_cmp_lg_u32"
                    | "s_cselect_b32"
                    | "s_cselect_b64"
            ),
            Fields::Sopp { .. } => matches!(
                i.name(),
                "s_branch"
                    | "s_cbranch_execz"
                    | "s_cbranch_scc0"
                    | "s_cbranch_scc1"
                    | "s_cbranch_vccnz"
                    | "s_endpgm"
            ),
            _ => false,
        }
    }

    pub(super) fn export(
        n: &winmac_shader::NativeProgram,
        report: &mut Report,
    ) -> Option<Vec<Record>> {
        // Kill enabled, no depth/stencil/mask export or DEPTH_BEFORE_SHADER.
        let StageIo::Ps {
            input_addr: 0x702,
            db_shader_control: 0x50,
            patches,
            ..
        } = &n.io
        else {
            return None;
        };
        let [patch] = patches.as_slice() else {
            return None;
        };
        if !n.wave64
            || !matches!(n.vgprs, 44 | 55)
            || patch.mrt != 0
            || patch.code.len() != 6
            || n.used.iter().any(|u| {
                !matches!(
                    u.kind,
                    ResourceType::Srv | ResourceType::Cbv | ResourceType::Sampler
                )
            })
        {
            return None;
        }
        let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
        let st = st.ok()?;
        let base = gate(&p, &st)?;
        // The full-format patch must replace only packing and a color
        // export. Don't let patching hide a store or another exit.
        let start = patch.offset as usize * 4;
        let original = winmac_shader::gfx10::decode(n.code.get(start..start + 28)?).ok()?;
        let [pad0, pad1, rg, ba, packed, end] = original.as_slice() else {
            return None;
        };
        if [pad0, pad1].iter().any(|i| i.name() != Some("s_nop"))
            || [rg, ba]
                .iter()
                .any(|i| i.name() != Some("v_cvt_pkrtz_f16_f32"))
            || !matches!(
                packed.fields(true),
                Fields::Exp {
                    target: 0,
                    compr: true,
                    done: true,
                    vm: true,
                    ..
                }
            )
            || end.name() != Some("s_endpgm")
        {
            return None;
        }
        let entry = &p.blocks[0].insts;
        let io = io::raise(&p, n).ok()?;
        let [color, null] = io.exports.as_slice() else {
            return None;
        };
        let end = p.blocks.len() - 1;
        let output = &p.blocks[end - 1];
        let [.., exp, stop] = output.insts.as_slice() else {
            return None;
        };
        if !io
            .inputs
            .contains(&(entry[5].read(Reg::V(3))?, io::Input::Position(1)))
            || !io
                .inputs
                .contains(&(entry[6].read(Reg::V(2))?, io::Input::Position(0)))
            || color.site != (end - 1, output.insts.len() - 2)
            || color.target != io::Target::Color(0)
            || color.values.iter().any(Option::is_none)
            || color.compressed
            || !color.done
            || !matches!(exp.fields, Fields::Exp { vm: true, .. })
            || exp.machine.offset != (patch.offset as usize + 4) * 4
            || stop.name() != "s_endpgm"
            || null.site != (end, 2)
            || null.target != io::Target::Null
            || p.blocks.iter().enumerate().any(|(b, block)| {
                (block.exit == Exit::End) != (b >= end - 1)
                    || block.exit == Exit::Indirect
                    || !block.insts.iter().all(read_only)
            })
        {
            return None;
        }
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
        let params = parity_params(n, &res, entry, 4, 12, base)?;
        let (_, addr) = res.scalar.iter().find(|(site, _)| *site == (0, 4))?;
        // Tracking identifies the table via any of its ranges. Resolve
        // the actual descriptor by byte offset, not declaration order.
        let table = n.layout.get(addr.param)?;
        let mut ranges = n.layout.iter().filter(|r| {
            r.root == RootType::Table && r.user_data == 9 && r.table_offset_dwords == 0
        });
        let root = ranges.next()?;
        let mut used = n
            .used
            .iter()
            .filter(|u| u.user_data == 9 && u.table_offset_dwords == 0);
        let u = used.next()?;
        if table.slot != 1
            || table.sgprs != 1
            || root.slot != 1
            || root.sgprs != 1
            || root.base_register != u.lower_bound
            || ranges.next().is_some()
            || u.kind != ResourceType::Srv
            || used.next().is_some()
        {
            return None;
        }
        if report.emit.is_some() {
            report.analyze(&p, Some(&res));
        }
        report.send_graph(&p, Some(&st))?;
        Some(vec![Record::new("parity_reject")?, params])
    }
}

// With bounded row-1 XYZ (including helpers), scale and bias in [1,2],
// |slope| <= 2 and |dither| <= 1, the radial term is finite and >= 1.
// The only correction is nonnegative, so saturation and the bypass both
// give 1. The backend must enforce those bounds and the vertex link.
fn radial_code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    offset: i32,
    primitive: u8,
) -> Option<()> {
    use Operand::{Const, Literal};
    use pixel_ops::{check, load, s, sop, v, valu};
    let [entry, _, _] = p.blocks.as_slice() else {
        return None;
    };
    if !entry.preds.is_empty() || !entry.phis.is_empty() {
        return None;
    }
    let interp = |dst, src, chan| Fields::Vintrp {
        dst: v(dst),
        src: v(src),
        attr: Operand::Attr {
            index: 0,
            chan,
            high: false,
        },
    };
    let modified = |dst, src: &[Operand], abs, clamp| {
        Fields::Valu(Valu {
            dst: Some(dst),
            src: src.to_vec(),
            abs,
            clamp,
            ..Valu::default()
        })
    };
    let exec = s(126, 2);
    let coverage = s(4, 2);
    let quad = s(2, 2);
    let shift = Literal(0x4249_2d33);
    let setup = [
        ("s_mov_b64", sop(coverage, &[exec])),
        ("s_wqm_b64", sop(exec, &[exec])),
        ("s_mov_b32", sop(s(2, 1), &[s(9, 1)])),
        ("s_mov_b32", sop(s(3, 1), &[Const(128)])),
        ("s_mov_b32", sop(s(124, 1), &[s(primitive, 1)])),
        ("s_load_dwordx4", load(s(0, 4), s(2, 2), offset)),
        ("v_interp_p1_f32", interp(4, 0, 0)),
        ("v_interp_p1_f32", interp(7, 0, 1)),
        ("v_interp_p1_f32", interp(11, 0, 2)),
        ("v_add_f32", valu(v(2), &[shift, v(2)])),
        ("v_interp_p2_f32", interp(4, 1, 0)),
        ("v_interp_p2_f32", interp(7, 1, 1)),
        ("v_interp_p2_f32", interp(11, 1, 2)),
        (
            "v_mul_legacy_f32",
            valu(v(1), &[Literal(0x3d89_7143), v(2)]),
        ),
        ("v_add_f32", valu(v(2), &[shift, v(3)])),
        ("v_mul_legacy_f32", valu(v(4), &[v(4), v(4)])),
        ("v_fmac_f32", valu(v(1), &[Literal(0x3bbf_4590), v(2)])),
        ("v_fmac_f32", valu(v(4), &[v(7), v(7)])),
        ("s_buffer_load_dword", load(s(6, 1), s(0, 4), 412)),
        ("s_buffer_load_dwordx4", load(s(0, 4), s(0, 4), 416)),
        ("v_fmac_f32", valu(v(4), &[v(11), v(11)])),
        ("v_fract_f32", valu(v(1), &[v(1)])),
        ("v_sqrt_f32", valu(v(0), &[v(4)])),
        (
            "v_mul_legacy_f32",
            valu(v(1), &[Literal(0x4253_ee82), v(1)]),
        ),
        ("v_fract_f32", valu(v(2), &[v(1)])),
        ("v_mov_b32", valu(v(1), &[Const(242)])),
        ("v_add_f32", valu(v(0), &[s(0, 1), v(0)])),
        ("v_add_f32", modified(v(3), &[s(3, 1), s(3, 1)], 0, true)),
        ("s_mov_b64", sop(quad, &[exec])),
        ("v_mul_legacy_f32", valu(v(0), &[s(6, 1), v(0)])),
        ("v_cmpx_ge_f32", valu(exec, &[v(3), v(2)])),
        ("s_cbranch_execz", Fields::Sopp { imm: 15 }),
    ];
    let defs = check(&entry.insts, &setup, p.inputs.iter().copied().collect())?;
    radial_finish(p, st, defs)
}

// Both programs select between literal one and the same saturated quad
// correction. Only register allocation and the location of the fork differ.
fn radial_finish(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    mut defs: pixel_ops::Definitions,
) -> Option<()> {
    use pixel_ops::{check, s, sop, v, valu};
    use winmac_shader::structure::{Atom, Bool, LaneExit};
    let (start, save, saved_reg, quad_reg, slope_reg, result) = match p.blocks.len() {
        3 => (0, 28, 4, 2, 1, 1),
        5 => (2, 6, 18, 0, 21, 3),
        _ => return None,
    };
    let [entry, slope, end] = &p.blocks[start..] else {
        return None;
    };
    let LaneExit::Branch {
        when,
        taken,
        not_taken,
    } = *st.exits.get(start)?
    else {
        return None;
    };
    if taken != start + 2
        || not_taken != start + 1
        || entry.exit != (Exit::Branch { taken, not_taken })
        || slope.exit != Exit::Jump(taken)
        || end.exit != Exit::End
        || slope.preds != [start]
        || end.preds != [start, start + 1]
        || !slope.phis.is_empty()
        || st.exits[start + 1..] != [LaneExit::Jump(taken), LaneExit::End]
        || !st.discards.is_empty()
        || st.guards.iter().flatten().any(Option::is_some)
    {
        return None;
    }
    let exec = s(126, 2);
    let coverage = s(saved_reg, 2);
    let quad = s(quad_reg, 2);
    let modified = |dst, src: &[Operand], abs, clamp| {
        Fields::Valu(Valu {
            dst: Some(dst),
            src: src.to_vec(),
            abs,
            clamp,
            ..Valu::default()
        })
    };
    let swizzle = |dst, offset0| Fields::Ds {
        dst: Some(v(dst)),
        addr: Some(v(0)),
        data: vec![],
        offset0,
        offset1: 128,
        gds: false,
    };
    let correction = [
        ("ds_swizzle_b32", swizzle(1, 0)),
        ("ds_swizzle_b32", swizzle(2, 85)),
        ("ds_swizzle_b32", swizzle(3, 170)),
        ("v_sub_f32", valu(v(2), &[v(2), v(1)])),
        ("v_sub_f32", valu(v(1), &[v(3), v(1)])),
        ("v_max_f32", modified(v(1), &[v(2), v(1)], 3, false)),
        (
            "v_fmac_f32",
            modified(v(0), &[v(1), s(slope_reg, 1)], 2, true),
        ),
        ("v_mov_b32", valu(v(result), &[v(0)])),
    ];
    let restore = [
        ("s_mov_b64", sop(exec, &[quad])),
        ("s_and_b64", sop(exec, &[exec, coverage])),
        (
            "exp",
            Fields::Exp {
                target: 8,
                src: [Some(v(result)), None, None, None],
                compr: false,
                done: true,
                vm: true,
            },
        ),
        ("s_endpgm", Fields::Sopp { imm: 0 }),
    ];
    let adjusted = check(&slope.insts, &correction, defs.clone())?;
    let [phi] = end.phis.as_slice() else {
        return None;
    };
    let test = Atom::Lane(entry.insts[entry.insts.len() - 2].write(Reg::S(126))?);
    if st.bools.node(when)? != (test, Bool::TRUE, Bool::FALSE)
        || st.bools.node(*st.reach.get(start + 1)?)? != (test, Bool::FALSE, Bool::TRUE)
        || st.reach.get(start + 2) != Some(&Bool::TRUE)
        || phi.reg != Reg::V(result)
        || phi.args != [*defs.get(&phi.reg)?, *adjusted.get(&phi.reg)?]
    {
        return None;
    }
    // Only the depth value joins. In both paths restore EXEC = WQM(original) & original.
    defs.insert(phi.reg, phi.value);
    check(&end.insts, &restore, defs)?;
    for half in 0..2 {
        let exec = Reg::S(126 + half);
        let saved = Reg::S(saved_reg + half);
        let quad = Reg::S(quad_reg + half);
        if p.blocks[0].insts[0].read(exec)? != p.blocks[0].insts[1].read(exec)?
            || entry.insts[save].read(exec)? != p.blocks[0].insts[1].write(exec)?
            || end.insts[0].read(quad)? != entry.insts[save].write(quad)?
            || end.insts[1].read(exec)? != end.insts[0].write(exec)?
            || end.insts[1].read(saved)? != p.blocks[0].insts[0].write(saved)?
            || end.insts[2].read(exec)? != end.insts[1].write(exec)?
        {
            return None;
        }
    }
    Some(())
}

// The extra contract is a frozen finite float at CBV byte 424 <= 0.
// This is an ordered uniform compare, ANDed with WQM EXEC before VCCNZ.
// Every nonempty wave jumps directly to block 2, including its helpers.
fn bypass_code(
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    cbv: i32,
    srv: i32,
    sampler: i32,
) -> Option<()> {
    use Operand::{Const, Literal};
    use pixel_ops::{check, load, s, sop, v, valu};
    use winmac_shader::structure::{Atom, Bool, LaneExit};
    let [entry, sampled, radial, _, _] = p.blocks.as_slice() else {
        return None;
    };
    let [
        LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        },
        LaneExit::Jump(2),
        ..,
    ] = st.exits.as_slice()
    else {
        return None;
    };
    if entry.exit
        != (Exit::Branch {
            taken: 2,
            not_taken: 1,
        })
        || sampled.exit != Exit::Jump(2)
        || !entry.preds.is_empty()
        || sampled.preds != [0]
        || radial.preds != [0, 1]
        || !entry.phis.is_empty()
        || !sampled.phis.is_empty()
        || st.reach.get(2) != Some(&Bool::TRUE)
    {
        return None;
    }
    let interp = |dst, src, index, chan| Fields::Vintrp {
        dst: v(dst),
        src: v(src),
        attr: Operand::Attr {
            index,
            chan,
            high: false,
        },
    };
    let exec = s(126, 2);
    let vcc = s(106, 2);
    let shift = Literal(0x4249_2d33);
    let setup = [
        ("s_mov_b64", sop(s(18, 2), &[exec])),
        ("s_wqm_b64", sop(exec, &[exec])),
        ("s_mov_b32", sop(s(12, 1), &[s(9, 1)])),
        ("s_mov_b32", sop(s(13, 1), &[Const(128)])),
        ("v_add_f32", valu(v(2), &[shift, v(2)])),
        ("s_load_dwordx4", load(s(24, 4), s(12, 2), cbv)),
        ("v_add_f32", valu(v(3), &[shift, v(3)])),
        ("s_mov_b32", sop(s(124, 1), &[s(17, 1)])),
        ("s_mov_b32", sop(s(2, 1), &[s(17, 1)])),
        (
            "v_mul_legacy_f32",
            valu(v(2), &[Literal(0x3d89_7143), v(2)]),
        ),
        ("v_interp_p1_f32", interp(4, 0, 1, 0)),
        ("v_interp_p1_f32", interp(7, 0, 1, 1)),
        ("s_mov_b32", sop(s(10, 1), &[s(15, 1)])),
        ("v_fmac_f32", valu(v(2), &[Literal(0x3bbf_4590), v(3)])),
        ("v_interp_p2_f32", interp(4, 1, 1, 0)),
        ("v_interp_p2_f32", interp(7, 1, 1, 1)),
        ("v_fract_f32", valu(v(2), &[v(2)])),
        (
            "v_mul_legacy_f32",
            valu(v(2), &[Literal(0x4253_ee82), v(2)]),
        ),
        ("s_buffer_load_dwordx4", load(s(20, 4), s(24, 4), 416)),
        ("v_fract_f32", valu(v(2), &[v(2)])),
        (
            "v_add_f32",
            Fields::Valu(Valu {
                dst: Some(v(3)),
                src: vec![s(23, 1), s(23, 1)],
                clamp: true,
                ..Valu::default()
            }),
        ),
        ("v_cmp_le_f32", valu(s(0, 2), &[s(22, 1), Const(128)])),
        ("v_cmp_lt_f32", valu(vcc, &[v(3), v(2)])),
        ("v_cndmask_b32", valu(v(2), &[Const(242), Const(128), vcc])),
        ("s_and_b64", sop(vcc, &[exec, s(0, 2)])),
        ("s_cbranch_vccnz", Fields::Sopp { imm: 29 }),
    ];
    let mut defs = check(&entry.insts, &setup, p.inputs.iter().copied().collect())?;
    let e = &entry.insts;
    let test = Atom::Lane(e[21].write(Reg::S(0))?);
    if st.bools.node(*when)? != (test, Bool::FALSE, Bool::TRUE)
        || st.bools.node(*st.reach.get(1)?)? != (test, Bool::TRUE, Bool::FALSE)
        || e[21].read(Reg::S(22))? != e[18].write(Reg::S(22))?
    {
        return None;
    }
    for half in 0..2 {
        let mask = Reg::S(half);
        let vcc = Reg::S(106 + half);
        let exec = Reg::S(126 + half);
        if e[24].read(mask)? != e[21].write(mask)?
            || e[24].read(exec)? != e[1].write(exec)?
            || e[25].read(vcc)? != e[24].write(vcc)?
        {
            return None;
        }
    }
    let indexed = |data, base, soffset| Fields::Smem {
        data: Some(data),
        base,
        offset: 0,
        soffset,
        cache: Default::default(),
    };
    let sample = [
        ("s_mov_b32", sop(s(9, 1), &[Const(128)])),
        ("s_mov_b32", sop(s(11, 1), &[Const(128)])),
        ("s_load_dwordx4", load(s(4, 4), s(8, 2), 2752)),
        ("s_load_dwordx4", load(s(28, 4), s(12, 2), srv)),
        ("s_mov_b32", sop(s(17, 1), &[Const(128)])),
        ("s_buffer_load_dword", indexed(s(0, 1), s(4, 4), s(14, 1))),
        ("s_lshl_b32", sop(s(0, 1), &[s(0, 1), Const(133)])),
        ("s_load_dwordx4", load(s(12, 4), s(16, 2), sampler)),
        ("s_load_dwordx8", indexed(s(4, 8), s(10, 2), s(0, 1))),
        ("s_buffer_load_dword", load(s(0, 1), s(28, 4), 0)),
        (
            "image_sample",
            Fields::Image {
                data: v(3),
                addr: vec![v(4), v(7)],
                rsrc: s(4, 8),
                sampler: Some(s(12, 4)),
                dmask: 8,
                dim: 1,
                unorm: false,
                r128: false,
                a16: false,
                d16: false,
                tfe: false,
                lwe: false,
                cache: Default::default(),
            },
        ),
        (
            "v_fma_f32",
            Fields::Valu(Valu {
                dst: Some(v(3)),
                src: vec![s(0, 1), v(3), s(22, 1)],
                neg: 4,
                ..Valu::default()
            }),
        ),
        ("v_cmp_lt_f32", valu(vcc, &[Const(128), v(3)])),
        ("v_cndmask_b32", valu(v(3), &[Const(128), Const(242), vcc])),
        ("v_mul_legacy_f32", valu(v(2), &[v(3), v(2)])),
    ];
    let other = check(&sampled.insts, &sample, defs.clone())?;
    if radial.phis.len() != 2 {
        return None;
    }
    for (phi, reg) in radial.phis.iter().zip([Reg::V(2), Reg::V(3)]) {
        if phi.reg != reg || phi.args != [*defs.get(&reg)?, *other.get(&reg)?] {
            return None;
        }
        defs.insert(reg, phi.value);
    }
    // On the direct edge v2 is the dither predicate; v3 is overwritten.
    // Row 2 (v4/v7) feeds only image_sample. The old-destination reads of
    // v4/v7 below are masked merges, overwritten under the same WQM EXEC.
    let body = [
        ("s_mov_b32", sop(s(124, 1), &[s(2, 1)])),
        ("s_buffer_load_dword", load(s(3, 1), s(24, 4), 412)),
        ("v_interp_p1_f32", interp(4, 0, 0, 2)),
        ("v_interp_p1_f32", interp(6, 0, 0, 1)),
        ("v_interp_p1_f32", interp(0, 0, 0, 0)),
        ("v_mov_b32", valu(v(3), &[Const(242)])),
        ("s_mov_b64", sop(s(0, 2), &[exec])),
        ("v_interp_p2_f32", interp(4, 1, 0, 2)),
        ("v_interp_p2_f32", interp(6, 1, 0, 1)),
        ("v_interp_p2_f32", interp(0, 1, 0, 0)),
        ("v_mul_legacy_f32", valu(v(7), &[v(0), v(0)])),
        ("v_fmac_f32", valu(v(7), &[v(6), v(6)])),
        ("v_fmac_f32", valu(v(7), &[v(4), v(4)])),
        ("v_sqrt_f32", valu(v(0), &[v(7)])),
        ("v_add_f32", valu(v(0), &[s(20, 1), v(0)])),
        ("v_mul_legacy_f32", valu(v(0), &[s(3, 1), v(0)])),
        ("v_cmpx_lg_f32", valu(exec, &[Const(128), v(2)])),
        ("s_cbranch_execz", Fields::Sopp { imm: 15 }),
    ];
    let defs = check(&radial.insts, &body, defs)?;
    for (reg, producer, overwrite) in [(Reg::V(4), 14, 2), (Reg::V(7), 15, 10)] {
        let uv = e[producer].write(reg)?;
        if sampled.insts[10].read(reg)? != uv || radial.insts[overwrite].read(reg)? != uv {
            return None;
        }
        for exec in [Reg::S(126), Reg::S(127)] {
            if radial.insts[overwrite].read(exec)? != e[producer].read(exec)? {
                return None;
            }
        }
    }
    radial_finish(p, st, defs)
}

// Prove the only off-path memory operations and their descriptor sources.
// Do not require runtime bindings for the unreachable heaps or SRVs.
fn bypass_bindings(
    n: &winmac_shader::NativeProgram,
    p: &winmac_shader::ir::Program,
    res: &Resources,
) -> Option<(i32, i32)> {
    let [index, alpha, _, constants] = n.used.as_slice() else {
        return None;
    };
    if n.used.iter().any(|u| u.dwords != 4)
        || (
            index.kind,
            index.root,
            index.user_data,
            index.slot,
            index.table_offset_dwords,
            index.stride,
        ) != (ResourceType::Srv, RootType::Table, 8, 0, 688, 1)
        || (
            alpha.kind,
            alpha.root,
            alpha.user_data,
            alpha.slot,
            alpha.stride,
        ) != (ResourceType::Srv, RootType::Table, 9, 1, 128)
        || !matches!(alpha.table_offset_dwords, 0 | 8)
        || (
            constants.kind,
            constants.root,
            constants.user_data,
            constants.slot,
            constants.table_offset_dwords,
            constants.stride,
        ) != (ResourceType::Cbv, RootType::Constants, 13, 4, 0, 0)
        || res.descriptors.len() != 6
        || res.scalar.len() != 5
    {
        return None;
    }
    for (site, role, load) in [
        (5, Role::Resource, 2),
        (9, Role::Resource, 3),
        (10, Role::Resource, 8),
        (10, Role::Sampler, 7),
    ] {
        if !res.descriptors.iter().any(|d| {
            d.site == (1, site)
                && d.role == role
                && d.source
                    == (Source::Loaded {
                        load: (1, load),
                        first: 0,
                    })
        }) {
            return None;
        }
    }
    let address = |site, kind, user| {
        let (_, a) = res.scalar.iter().find(|(s, _)| *s == (1, site))?;
        let root = n.layout.get(a.param)?;
        (root.root == kind && root.user_data == user).then_some(a)
    };
    for (site, table, offset) in [(2, 8, 2752), (3, 9, 4 * alpha.table_offset_dwords)] {
        let a = address(site, RootType::Table, table)?;
        if a.dynamic.is_some() || a.offset != offset {
            return None;
        }
    }
    let heap = address(8, RootType::ResourceHeap, 15)?;
    let sampler = address(7, RootType::SamplerHeap, 16)?;
    if heap.offset != 0
        || heap.dynamic != Some(p.blocks.get(1)?.insts.get(6)?.write(Reg::S(0))?)
        || sampler.dynamic.is_some()
        || !matches!(sampler.offset, 1200 | 1312)
    {
        return None;
    }
    Some((4 * alpha.table_offset_dwords as i32, sampler.offset as i32))
}

fn export_radial(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    use winmac_shader::native::Usage;
    let StageIo::Ps {
        inputs,
        input_addr: 0x302,
        db_shader_control: 0x11,
        patches,
    } = &n.io
    else {
        return None;
    };
    let (u, bypass) = match n.used.as_slice() {
        [u] if n.vgprs == 12 => (u, false),
        [_, _, u, _] if n.vgprs == 8 => (u, true),
        _ => return None,
    };
    let attr = inputs.first()?;
    // Row 1 supplies XYZ. Only the bypass family consumes row 2.
    if !n.wave64
        || !patches.is_empty()
        || attr.usage != Usage::Generic
        || attr.row != 1
        || attr.attr != 0
        || attr.mask != 7
        || attr.flat
        || attr.fp16
        || attr.pack2
        || attr.row2 != 0
        || inputs[1..].iter().any(|a| a.attr == 0 || a.row == 1)
        || u.kind != ResourceType::Cbv
        || u.user_data != 9
        || u.slot != 1
        || u.stride != 0
        || !matches!(u.table_offset_dwords, 16 | 24 | 32 | 40 | 48 | 56 | 64 | 88)
    {
        return None;
    }
    let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let io = io::raise(&p, n).ok()?;
    // The primitive mask follows the user SGPRs, before the collision ID.
    let primitive = io.initialized_sgprs?.checked_sub(2)?;
    if !(14..=17).contains(&primitive) {
        return None;
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let offset = (4 * u.table_offset_dwords) as i32;
    let (header, coords, loads) = if bypass {
        let [_, uv] = inputs.as_slice() else {
            return None;
        };
        if primitive != 17
            || uv.usage != Usage::Generic
            || uv.row != 2
            || uv.attr != 1
            || uv.mask != 3
            || uv.flat
            || uv.fp16
            || uv.pack2
            || uv.row2 != 0
            || u.table_offset_dwords == 16
        {
            return None;
        }
        let (srv, sampler) = bypass_bindings(n, &p, &res)?;
        bypass_code(&p, &st, offset, srv, sampler)?;
        (
            "bypass_depth",
            [10, 14, 4, 6],
            [(0, 18, 20, 4, 416), (2, 1, 3, 1, 412)],
        )
    } else {
        if res.scalar.len() != 1 || res.descriptors.len() != 2 {
            return None;
        }
        radial_code(&p, &st, offset, primitive)?;
        (
            "radial_depth",
            [6, 10, 9, 14],
            [(0, 18, 6, 1, 412), (0, 19, 0, 4, 416)],
        )
    };
    let entry = &p.blocks[0].insts;
    let end = p.blocks.last()?;
    let [i, j, x, y] = coords;
    let bary = |index| io::Input::Barycentric {
        kind: io::Barycentric::PerspectiveCenter,
        index,
    };
    if io.inputs
        != [
            (entry[i].read(Reg::V(0))?, bary(0)),
            (entry[j].read(Reg::V(1))?, bary(1)),
            (entry[x].read(Reg::V(2))?, io::Input::Position(0)),
            (entry[y].read(Reg::V(3))?, io::Input::Position(1)),
        ]
        || end.insts[2].read(end.phis[0].reg)? != end.phis[0].value
        || io.exports
            != [io::Export {
                site: (p.blocks.len() - 1, 2),
                target: io::Target::Depth,
                values: [Some(end.phis[0].value), None, None, None],
                compressed: false,
                done: true,
            }]
    {
        return None;
    }
    let attrs: &[(usize, usize, usize, u8, u8)] = if bypass {
        &[
            (0, 10, 14, 2, 0),
            (0, 11, 15, 2, 1),
            (2, 2, 7, 1, 2),
            (2, 3, 8, 1, 1),
            (2, 4, 9, 1, 0),
        ]
    } else {
        &[(0, 6, 10, 1, 0), (0, 7, 11, 1, 1), (0, 8, 12, 1, 2)]
    };
    if io.interps.len() != attrs.len() {
        return None;
    }
    for ((site, interp), &(block, first, second, row, channel)) in io.interps.iter().zip(attrs) {
        let expected = io::Interp::Interpolated {
            attribute: io::Attribute {
                usage: Usage::Generic,
                row,
                channel,
                high: false,
            },
            barycentric: io::Barycentric::PerspectiveCenter,
            first: vec![(block, first)],
            unless: vec![],
        };
        if *site != (block, second) || *interp != expected {
            return None;
        }
    }
    let mut out = vec![Record::new(header)?];
    for (block, index, base, width, displacement) in loads {
        let i = &p.blocks[block].insts[index];
        let mut r = Record::new(i.name())?;
        binding(&mut r, n, &res, (block, index), ResourceType::Cbv, 4)?;
        if (r.table, r.offset, r.stride) != (9, offset as u32, 0)
            || !res.descriptors.iter().any(|d| {
                d.site == (block, index)
                    && matches!(
                        d.source,
                        Source::Loaded {
                            load: (0, 5),
                            first: 0
                        }
                    )
            })
        {
            return None;
        }
        r.block = block as u32;
        r.index = index as u32;
        r.width = width;
        r.displacement = displacement;
        for j in 0..width {
            r.dst[j as usize] = i.write(Reg::S(base + j as u8))?.0;
        }
        out.push(r);
    }
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}

// The export already names the raised VGPR values. Fold only four identity
// moves from a single static CBV read, retaining their sites in the graph.
fn uniform_pixel(
    n: &winmac_shader::NativeProgram,
    p: &winmac_shader::ir::Program,
    st: &winmac_shader::structure::Structured,
    mut color: Record,
    report: &mut Report,
) -> Option<Vec<Record>> {
    let [u] = n.used.as_slice() else { return None };
    if n.vgprs != 6 || color.width != 4 || u.stride != 0 || !st.discards.is_empty() {
        return None;
    }
    let [setup @ .., descriptor, load, r, g, b, a, _, _] = p.blocks[0].insts.as_slice() else {
        return None;
    };
    let s = |code, dwords| Operand::Scalar { code, dwords };
    let mov = |i: &Inst, dst, src| {
        i.name() == "s_mov_b32"
            && i.fields
                == (Fields::Sop {
                    dst: Some(s(dst, 1)),
                    src: vec![src],
                    imm: None,
                })
    };
    let (base, offset) = match (u.user_data, u.slot, u.lower_bound, setup) {
        (8, 0, 1, [zero]) if mov(zero, 9, Operand::Const(128)) => (8, 32),
        (9, 1, 8, [copy, zero]) if mov(copy, 2, s(9, 1)) && mov(zero, 3, Operand::Const(128)) => {
            (2, 0)
        }
        _ => return None,
    };
    let smem = |base, offset| Fields::Smem {
        data: Some(s(0, 4)),
        base,
        offset,
        soffset: s(125, 1),
        cache: Default::default(),
    };
    if descriptor.name() != "s_load_dwordx4"
        || descriptor.fields != smem(s(base, 2), offset)
        || load.name() != "s_buffer_load_dwordx4"
        || load.fields != smem(s(0, 4), 0)
    {
        return None;
    }
    let res = resource::track(p, &n.layout, n.stage, Some(st)).ok()?;
    let site = (0, setup.len() + 1);
    let mut cbv = Record::new(load.name())?;
    binding(&mut cbv, n, &res, site, ResourceType::Cbv, 4)?;
    if res.scalar.len() != 1
        || res.descriptors.len() != 1
        || res.scalar[0].0 != (0, setup.len())
        || cbv.offset != offset as u32
    {
        return None;
    }
    cbv.block = 0;
    cbv.index = site.1 as u32;
    cbv.width = 4;
    cbv.displacement = 0;
    for (j, copy) in [r, g, b, a].into_iter().enumerate() {
        let scalar = Reg::S(j as u8);
        let vector = j as u8 + 2;
        let word = load.write(scalar)?;
        if load.read(scalar)? != descriptor.write(scalar)?
            || copy.name() != "v_mov_b32"
            || copy.fields
                != Fields::Valu(Valu {
                    dst: Some(Operand::Vector {
                        reg: vector,
                        dwords: 1,
                    }),
                    src: vec![s(j as u8, 1)],
                    ..Valu::default()
                })
            || copy.read(scalar)? != word
            || u64::from(copy.write(Reg::V(vector))?.0) != color.src[j]
        {
            return None;
        }
        cbv.dst[j] = word.0;
        color.src[j] = word.0.into();
    }
    if report.emit.is_some() {
        report.analyze(p, Some(&res));
    }
    report.send_graph(p, Some(st))?;
    Some(vec![Record::new("uniform_pixel")?, cbv, color])
}

// Only unguarded literal or uniform colors reach MRT0. Raise and report
// the same full-width replacement code for packed pixel exports.
fn export_pixel(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 2,
        db_shader_control: 16,
        patches,
    } = &n.io
    else {
        return None;
    };
    if !n.wave64
        || !inputs.is_empty()
        || n.used.len() > 1
        || n.used.iter().any(|u| u.kind != ResourceType::Cbv)
        || !matches!(patches.as_slice(), [patch] if patch.mrt == 0)
    {
        return None;
    }
    let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [block] = p.blocks.as_slice() else {
        return None;
    };
    let [moves @ .., exp, end] = block.insts.as_slice() else {
        return None;
    };
    if block.exit != Exit::End
        || !block.phis.is_empty()
        || st.guards.iter().flatten().any(Option::is_some)
        || (n.used.is_empty() && !(1..=4).contains(&moves.len()))
        || exp.name() != "exp"
        || end.name() != "s_endpgm"
        || end.fields != (Fields::Sopp { imm: 0 })
    {
        return None;
    }
    let Fields::Exp {
        target: 0,
        src,
        compr: false,
        done: true,
        vm: true,
    } = &exp.fields
    else {
        return None;
    };
    let io = io::raise(&p, n).ok()?;
    let [
        io::Export {
            site,
            target: io::Target::Color(0),
            values,
            compressed: false,
            done: true,
        },
    ] = io.exports.as_slice()
    else {
        return None;
    };
    if !io.inputs.is_empty() || !io.interps.is_empty() || *site != (0, moves.len()) {
        return None;
    }
    let mut color = Record::new(exp.name())?;
    color.block = 0;
    color.index = site.1 as u32;
    color.width = match src {
        [Some(_), None, None, None] => 1,
        [Some(_), Some(_), Some(_), Some(_)] => 4,
        _ => return None,
    };
    for j in 0..color.width as usize {
        let value = values[j]?;
        if exp.read(reg(src[j]?)?)? != value {
            return None;
        }
        color.src[j] = value.0.into();
    }
    if !n.used.is_empty() {
        return uniform_pixel(n, &p, &st, color, report);
    }
    let mut out = vec![Record::new("pixel")?];
    for (index, mov) in moves.iter().enumerate() {
        let Fields::Valu(v) = &mov.fields else {
            return None;
        };
        let dst @ Operand::Vector { dwords: 1, .. } = v.dst? else {
            return None;
        };
        if mov.name() != "v_mov_b32"
            || *v
                != (Valu {
                    dst: Some(dst),
                    src: v.src.clone(),
                    ..Valu::default()
                })
        {
            return None;
        }
        // Preserve exact IEEE bits; reject negative zero, subnormals and nonfinite values.
        let bits = match v.src.as_slice() {
            [Operand::Const(128)] => 0,
            [Operand::Const(240)] => 0.5f32.to_bits(),
            [Operand::Const(242)] => 1.0f32.to_bits(),
            [Operand::Literal(bits)] if *bits == 0 || f32::from_bits(*bits).is_normal() => *bits,
            _ => return None,
        };
        let value = mov.write(reg(dst)?)?;
        if !values.contains(&Some(value)) {
            return None;
        }
        let mut constant = Record::new(mov.name())?;
        constant.block = 0;
        constant.index = index as u32;
        constant.width = 1;
        constant.dst[0] = value.0;
        constant.src[0] = (1u64 << 32) | u64::from(bits);
        out.push(constant);
    }
    // Multiple channels may reference the same move, in any order.
    for j in 0..color.width as usize {
        if !out[1..].iter().any(|r| u64::from(r.dst[0]) == color.src[j]) {
            return None;
        }
    }
    out.push(color);
    if report.emit.is_some() {
        let res = resource::track(&p, &n.layout, n.stage, Some(&st));
        report.analyze(&p, res.as_ref().ok());
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}

// attribute_affine reuses src[0..4] (row widths), width=2. src[4] selects
// the XY row, src[5] is 1 for two nested FMAs or 2 for diagonal scale/bias.
// packed_xy is the literal depth (0 or 1). table/offset identify the CBV;
// displacement is the matrix base, stride the entire readable span, in bytes.
// Keep even the parameter-only loads: the original fetch and all CBV reads
// must be valid and immutable. Link only with unobserved parameters, precise
// fused arithmetic and finite normal-or-zero inputs and rounding points.
fn attribute_affine(
    n: &winmac_shader::NativeProgram,
    p: &winmac_shader::ir::Program,
    res: &Resources,
    mut header: Record,
    attributes: &std::collections::BTreeMap<winmac_shader::ir::Value, (u8, u8)>,
) -> Option<Vec<Record>> {
    use Operand::Const;
    use pixel_ops::{load, s, sop, valu};
    use std::collections::BTreeMap;
    let [cb] = n.used.as_slice() else { return None };
    let [((0, descriptor), address)] = res.scalar.as_slice() else {
        return None;
    };
    if cb.kind != ResourceType::Cbv
        || cb.root != RootType::Table
        || cb.stride != 0
        || cb.dwords != 4
        || !matches!((cb.user_data, cb.slot), (8, 0) | (9, 1))
        || cb.table_offset_dwords > 48
        || address.dynamic.is_some()
        || address.offset != cb.table_offset_dwords * 4
        || n.layout.get(address.param)?.sgprs != 1
    {
        return None;
    }
    let mut slots = n.layout.iter().filter(|r| {
        r.root == RootType::Table
            && r.user_data == cb.user_data
            && r.slot == cb.slot
            && r.table_offset_dwords == cb.table_offset_dwords
    });
    let slot = slots.next()?;
    if slot.base_register != cb.lower_bound || slot.sgprs != 1 || slots.next().is_some() {
        return None;
    }
    header.width = 2;
    header.table = cb.user_data.into();
    header.offset = address.offset;
    let insts = &p.blocks[0].insts;
    let desc = insts.get(*descriptor)?;
    let pointer = if cb.user_data == 8 { 8 } else { 2 };
    let mut setup = if pointer == 8 {
        vec![sop(s(9, 1), &[Const(128)])]
    } else {
        vec![sop(s(2, 1), &[s(9, 1)]), sop(s(3, 1), &[Const(128)])]
    }
    .into_iter();
    // Only an attribute can be the independent variable of a position FMA.
    // Other pure arithmetic may feed PARAM, never position. Coefficients are
    // CBV word offsets, not SGPR numbers (loads overlap and can be reordered).
    #[derive(Clone, Copy)]
    enum Term {
        Input(u8, u8),
        Literal(u32),
        Fma(u32, u8, u8, u32),
        Nested(u32, u8),
        Other,
    }
    use Term::*;
    let mut terms: BTreeMap<_, _> = attributes
        .iter()
        .map(|(&id, &(row, c))| (id, Input(row, c)))
        .collect();
    let mut words = BTreeMap::new();
    let mut defs: pixel_ops::Definitions = p.inputs.iter().copied().collect();
    let mut records = Vec::with_capacity(insts.len());
    let mut position = None;
    let mut loaded = [false; 5]; // Eight-word chunks, in CBV order.
    for (site, i) in insts[..insts.len() - 1].iter().enumerate() {
        if i.reads.iter().any(|(reg, id)| defs.get(reg) != Some(id)) {
            return None;
        }
        defs.extend(i.writes.iter().copied());
        let mut r = Record::new(i.name())?;
        r.block = 0;
        r.index = site as u32;
        r.width = i.writes.len() as u32;
        for (dst, (_, id)) in r.dst.iter_mut().zip(&i.writes) {
            *dst = id.0;
        }
        match (i.name(), &i.fields) {
            ("s_swappc_b64", _) if site == 0 => {
                for j in 0..2 {
                    r.src[j] = i.read(Reg::S(4 + j as u8))?.0.into();
                }
            }
            ("s_mov_b32", Fields::Sop { src, .. })
                if site < *descriptor && i.fields == setup.next()? =>
            {
                r.src[0] = read(i, src[0])?;
            }
            (
                "s_load_dwordx4",
                Fields::Smem {
                    data: Some(data), ..
                },
            ) if site == *descriptor => {
                if setup.next().is_some()
                    || !matches!(
                        data,
                        Operand::Scalar {
                            code: 0..=102,
                            dwords: 4
                        }
                    )
                    || i.fields != load(*data, s(pointer, 2), header.offset as i32)
                    || r.width != 4
                {
                    return None;
                }
                r.table = header.table;
                r.offset = header.offset;
                for j in 0..2 {
                    r.src[1 + j] = i.read(Reg::S(pointer + j as u8))?.0.into();
                }
            }
            (
                "s_buffer_load_dwordx8" | "s_buffer_load_dwordx16",
                Fields::Smem {
                    data: Some(data @ Operand::Scalar { code, dwords }),
                    base,
                    offset,
                    ..
                },
            ) => {
                let width = if i.name() == "s_buffer_load_dwordx8" {
                    8
                } else {
                    16
                };
                if site <= *descriptor
                    || !matches!(offset, 0 | 64 | 128)
                    || r.width != width
                    || u32::from(*dwords) != width
                    || *code > 106 - *dwords
                    || i.fields != load(*data, *base, *offset)
                    || !matches!(desc.fields, Fields::Smem { data: Some(d), .. } if d == *base)
                {
                    return None;
                }
                binding(&mut r, n, res, (0, site), ResourceType::Cbv, 4)?;
                r.displacement = *offset as u32;
                for (j, &(reg, id)) in desc.writes.iter().enumerate() {
                    if i.read(reg)? != id {
                        return None;
                    }
                    r.src[1 + j] = id.0.into();
                }
                // The graph retains every result, including those beyond dst[3].
                for j in 0..*dwords {
                    words.insert(
                        i.write(Reg::S(code + j))?,
                        r.displacement / 4 + u32::from(j),
                    );
                }
                header.stride = header.stride.max(r.displacement + 4 * width);
                let first = r.displacement as usize / 32;
                for chunk in loaded.get_mut(first..first + width as usize / 8)? {
                    if *chunk {
                        return None;
                    }
                    *chunk = true;
                }
            }
            ("v_mov_b32" | "v_fma_f32" | "v_fmac_f32", Fields::Valu(op)) => {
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
                let id = |o| i.read(reg(o)?);
                let coefficient = |o| words.get(&id(o)?).copied();
                let term = match (i.name(), op.src.as_slice()) {
                    ("v_mov_b32", [Const(128)]) => Literal(0),
                    ("v_mov_b32", [Const(242)]) => Literal(1),
                    ("v_mov_b32", [src]) => {
                        coefficient(*src)?;
                        Other
                    }
                    ("v_fma_f32", [a, b, c]) => {
                        let (a, c) = (coefficient(*a)?, coefficient(*c)?);
                        match *terms.get(&id(*b)?)? {
                            Input(row, channel) => Fma(a, row, channel, c),
                            _ => Other,
                        }
                    }
                    ("v_fmac_f32", [a, b]) => {
                        let a = coefficient(*a)?;
                        let acc = id(dst)?;
                        r.src[2] = acc.0.into();
                        match (*terms.get(&id(*b)?)?, *terms.get(&acc)?) {
                            (Input(row, 0), Fma(y, other, 1, bias))
                                if other == row && y == a + 1 && bias == a + 3 =>
                            {
                                Nested(a, row)
                            }
                            _ => Other,
                        }
                    }
                    _ => return None,
                };
                for (dst, &src) in r.src.iter_mut().zip(&op.src) {
                    *dst = match src {
                        Const(242) => (1 << 32) | u64::from(1f32.to_bits()),
                        _ => read(i, src)?,
                    };
                }
                terms.insert(i.write(Reg::V(index))?, term);
            }
            ("exp", Fields::Exp { target, src, .. }) => {
                let mut values = [Other; 4];
                r.width = 4;
                for (j, &operand) in src.iter().enumerate() {
                    let value = i.read(reg(operand?)?)?;
                    values[j] = *terms.get(&value)?;
                    r.src[j] = value.0.into();
                }
                if *target == 12 && position.replace(values).is_some() {
                    return None;
                }
            }
            _ => return None,
        }
        records.push(r);
    }
    if !loaded[0] || loaded.windows(2).any(|c| !c[0] && c[1]) {
        return None;
    }
    let [x, y, Literal(depth), Literal(1)] = position? else {
        return None;
    };
    let (row, kind, base) = match (x, y) {
        (Nested(a, row), Nested(b, other))
            if row == other && b == a + 4 && matches!(a, 0 | 8 | 16) =>
        {
            (row, 1, a)
        }
        (Fma(0, row, 0, 2), Fma(1, other, 1, 3)) if row == other => (row, 2, 0),
        _ => return None,
    };
    if header.src[usize::from(row)] != 2
        || header.src[usize::from(row) + 1] != 0
        || (kind == 2) != (cb.user_data == 9)
        || (kind == 2 && (depth != 0 || header.stride != 32))
    {
        return None;
    }
    header.src[4] = row.into();
    header.src[5] = kind;
    header.packed_xy = depth;
    header.displacement = base * 4;
    records.insert(0, header);
    Some(records)
}

// The external fetch body is opaque. Recognize its ABI, not arbitrary calls:
// the draw must independently establish a pure, matching attribute fetch.
// PARAM exports stay in the graph and can be dropped only for an input-free
// fragment with no stream capture or other observer of vertex parameters.
fn attribute_vertex(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    use pixel_ops::{s, sop, valu};
    use winmac_shader::native::Usage;
    let StageIo::Vs { inputs, outputs } = &n.io else {
        return None;
    };
    let affine = !n.used.is_empty();
    let max_params = if affine { 5 } else { 2 };
    if !n.wave64 || !(1..=4).contains(&inputs.len()) || outputs.len() > max_params {
        return None;
    }
    let mut header = Record::new(if affine {
        "attribute_affine"
    } else {
        "attribute_vertex"
    })?;
    for (slot, input) in inputs.iter().enumerate() {
        let row = usize::from(input.row);
        if input.usage != Usage::Generic
            || row >= 4
            || header.src[row] != 0
            || input.vgpr != 4 + 4 * slot as u8
            || !matches!(input.mask, 1 | 3 | 7 | 15)
            || u16::from(input.vgpr) + input.mask.count_ones() as u16 > n.vgprs
        {
            return None;
        }
        header.src[row] = input.mask.count_ones().into();
    }
    if affine {
        // XY is the final row; preceding rows are still fetched.
        if !matches!(
            header.src,
            [2, 0, 0, 0, 0, 0] | [2 | 4, 2, 0, 0, 0, 0] | [4, 2 | 4, 2, 0, 0, 0]
        ) || inputs
            .iter()
            .enumerate()
            .any(|(i, input)| usize::from(input.row) != i)
        {
            return None;
        }
    } else if inputs[0].row != 0 || !matches!(header.src[0], 2 | 3) {
        return None;
    }
    let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [block] = p.blocks.as_slice() else {
        return None;
    };
    let [fetch, first, second, exports @ .., end] = block.insts.as_slice() else {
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
        || (!affine && exports.len() != 1 + outputs.len().max(1))
        || end.name() != "s_endpgm"
        || end.fields != (Fields::Sopp { imm: 0 })
    {
        return None;
    }
    let io = io::raise(&p, n).ok()?;
    if !io.interps.is_empty() || io.exports.len() != 1 + outputs.len().max(1) {
        return None;
    }
    // WinMac models the fetch results as entry SSA values. Never count an
    // implicit old VGPR (e.g. VertexId) as an attribute or constant.
    let mut attributes = std::collections::BTreeMap::new();
    for input in inputs {
        for channel in 0..header.src[usize::from(input.row)] as u8 {
            let reg = Reg::V(input.vgpr + channel);
            let &(_, id) = p.inputs.iter().find(|r| r.0 == reg)?;
            if !io.inputs.contains(&(
                id,
                io::Input::Attribute {
                    row: input.row,
                    channel,
                },
            )) {
                return None;
            }
            attributes.insert(id, (input.row, channel));
        }
    }
    // Affine PARAM exports may be interleaved with ALU and CBV reads.
    let first_row = if affine {
        outputs.first().map_or(0, |o| o.row)
    } else {
        1
    };
    if first_row > 1 {
        return None;
    }
    for (j, export) in io.exports.iter().enumerate() {
        let (0, site) = export.site else { return None };
        let inst = block.insts.get(site)?;
        let Fields::Exp {
            target,
            src,
            compr: false,
            done,
            vm: false,
        } = &inst.fields
        else {
            return None;
        };
        let (expected, semantic) = if j == 0 {
            (12, io::Target::Position(0))
        } else if outputs.is_empty() {
            (32, io::Target::Unread)
        } else {
            let output = outputs[j - 1];
            if output.usage != Usage::Generic
                || output.fp16
                || output.pack2
                || output.param != j as u8 - 1
                || output.row != first_row + output.param
            {
                return None;
            }
            (
                32 + output.param,
                io::Target::Param {
                    usage: Usage::Generic,
                    row: output.row,
                },
            )
        };
        if inst.name() != "exp"
            || *target != expected
            || *done != (j == 0)
            || export.compressed
            || export.done != *done
            || (!affine && site != 3 + j)
            || export.target != semantic
        {
            return None;
        }
        for (c, &source) in src.iter().enumerate() {
            let value = inst.read(reg(source?)?)?;
            if export.values[c] != Some(value) {
                return None;
            }
        }
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let records = if affine {
        attribute_affine(n, &p, &res, header, &attributes)?
    } else {
        if !res.scalar.is_empty() || !res.descriptors.is_empty() {
            return None;
        }
        let mut constants = [None; 2];
        for mov in [first, second] {
            let Fields::Valu(op) = &mov.fields else {
                return None;
            };
            let dst @ Operand::Vector {
                reg: index,
                dwords: 1,
            } = op.dst?
            else {
                return None;
            };
            let [src @ Operand::Const(128 | 242)] = op.src.as_slice() else {
                return None;
            };
            if mov.name() != "v_mov_b32"
                || mov.fields != valu(dst, &[*src])
                || u16::from(index) >= n.vgprs
            {
                return None;
            }
            constants[usize::from(*src == Operand::Const(242))] = Some(mov.write(reg(dst)?)?);
        }
        let [Some(zero), Some(one)] = constants else {
            return None;
        };
        let mut position = Record::new("exp")?;
        position.width = 4;
        position.block = 0;
        position.index = 3;
        for (j, export) in io.exports.iter().enumerate() {
            for (c, &source) in export.values.iter().enumerate() {
                let value = source?;
                let attribute = attributes.get(&value).copied();
                if j != 0 {
                    if attribute.is_none() && value != zero && value != one {
                        return None;
                    }
                    continue;
                }
                match c {
                    0 | 1 if attribute == Some((0, c as u8)) => {}
                    2 if attribute == Some((0, 2)) => header.width = 3,
                    2 if value == zero => header.width = 2,
                    3 if value == one => {}
                    _ => return None,
                }
                position.src[c] = value.0.into();
            }
        }
        vec![header, position]
    };
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(records)
}

// Position-only instanced weathering tiles. This recognizes the original
// calculation; in particular it does NOT replace either reciprocal with '/'.
// Header width = tile type (0..63), src[0..2] = VertexId, InstanceId SSA.
// Sites: dimensions/scales, divisor, packed origin, POS0. The dummy PARAM0
// stays in the graph and must be unobserved, including by stream capture.
mod tile_vertex {
    use super::*;
    use Operand::{Const, Literal};
    use pixel_ops::{load, s, sop, v, valu};
    use winmac_shader::gfx10::Sdwa;

    fn kind(insts: &[Inst]) -> Option<u32> {
        let ty = match insts.len() {
            52 => 0,
            68 => match &insts[27].fields {
                Fields::Valu(op)
                    if insts[27].name() == "v_add_nc_u32" && op.src == [s(13, 1), v(3)] =>
                {
                    1
                }
                Fields::Valu(op) => match op.src.as_slice() {
                    [_, Const(shift @ 129..=133), _] => 1 << (shift - 128),
                    _ => return None,
                },
                _ => return None,
            },
            69 => {
                let Fields::Sop { src, .. } = &insts[27].fields else {
                    return None;
                };
                let [_, Const(c @ 131..=191)] = src.as_slice() else {
                    return None;
                };
                let t = u32::from(c - 128);
                if t.is_power_of_two() {
                    return None;
                }
                t
            }
            _ => return None,
        };
        Some(ty)
    }

    // All schedules use the same three descriptors. Type zero never computes
    // a grid size. Other types index type * tilesX * tilesY + InstanceId,
    // using an add, a shift-add, or an explicit immediate multiply.
    fn code(p: &winmac_shader::ir::Program, ty: u32) -> Option<()> {
        let r = |n| s(n, 1);
        let smov = |dst, src| ("s_mov_b32", sop(r(dst), &[src]));
        let mov = |dst, src| ("v_mov_b32", valu(v(dst), &[src]));
        let desc = |dst, base, offset| ("s_load_dwordx4", load(s(dst, 4), s(base, 2), offset));
        let params = ("s_buffer_load_dwordx4", load(s(0, 4), s(0, 4), 68));
        let divisor = |d| ("s_buffer_load_dword", load(r(d), s(d, 4), 8));
        let list = |addr, base| {
            (
                "buffer_load_dword",
                Fields::Buffer {
                    data: Some(v(addr)),
                    addr: v(addr),
                    rsrc: s(base, 4),
                    soffset: Const(128),
                    offset: 0,
                    offen: false,
                    idxen: true,
                    format: None,
                    lds: false,
                    tfe: false,
                    cache: Default::default(),
                },
            )
        };
        let scalar = |name, dst, a, b| (name, sop(r(dst), &[a, b]));
        let float = |dst, src| ("v_cvt_f32_u32", valu(v(dst), &[r(src)]));
        let uint = |dst| ("v_cvt_u32_f32", valu(v(dst), &[v(dst)]));
        let lane = |dst, src| ("v_readfirstlane_b32", valu(r(dst), &[v(src)]));
        let rcp = |dst, src| ("v_rcp_f32", valu(v(dst), &[r(src)]));
        let iflag = |dst| ("v_rcp_iflag_f32", valu(v(dst), &[v(dst)]));
        let mul = |dst, bits| ("v_mul_legacy_f32", valu(v(dst), &[Literal(bits), v(dst)]));
        let zero = Const(128);
        let one = Const(242);
        let tile = 32f32.to_bits();
        let inv_tile = (1f32 / 32.).to_bits();
        let mut ops = Vec::new();
        if ty == 0 {
            ops.extend([
                smov(4, r(9)),
                smov(9, zero),
                smov(5, zero),
                mov(1, zero),
                desc(0, 4, 32),
                desc(8, 8, 5696),
                desc(4, 4, 0),
                mov(2, one),
                params,
                divisor(8),
                list(3, 4),
                rcp(6, 1),
                float(5, 8),
                rcp(4, 0),
                iflag(5),
                scalar("s_sub_i32", 0, zero, r(8)),
                mul(6, tile),
                mul(4, tile),
            ]);
        } else {
            ops.extend([
                smov(10, r(9)),
                smov(11, zero),
                smov(9, zero),
                desc(0, 10, 32),
                mov(6, zero),
                mov(7, one),
                params,
                ("v_cvt_u32_f32", valu(v(1), &[r(1)])),
                ("v_cvt_u32_f32", valu(v(2), &[r(0)])),
                rcp(4, 1),
                lane(5, 1),
                lane(4, 2),
                scalar("s_add_i32", 5, r(5), Const(159)),
                scalar("s_add_i32", 4, r(4), Const(159)),
                float(2, 5),
                float(1, 4),
                desc(4, 8, 5696),
                desc(8, 10, 0),
                mul(4, tile),
                mul(2, inv_tile),
                mul(1, inv_tile),
                uint(2),
                uint(1),
                lane(12, 2),
                lane(13, 1),
            ]);
            let (grid, other) = if ty == 1 { (13, 12) } else { (12, 13) };
            ops.extend([scalar("s_mul_i32", grid, r(grid), r(other)), divisor(4)]);
            if ty > 1 && ty.is_power_of_two() {
                ops.push((
                    "v_lshl_add_u32",
                    valu(
                        v(1),
                        &[r(grid), Const(128 + ty.trailing_zeros() as u8), v(3)],
                    ),
                ));
            } else {
                if ty != 1 {
                    ops.push(scalar("s_mul_i32", grid, r(grid), Const(128 + ty as u8)));
                }
                ops.push(("v_add_nc_u32", valu(v(1), &[r(grid), v(3)])));
            }
            ops.extend([
                rcp(3, 0),
                list(1, 8),
                mul(3, tile),
                float(2, 4),
                scalar("s_sub_i32", 6, zero, r(4)),
                iflag(2),
            ]);
        }
        // q is the unsigned reciprocal estimate, not the divisor. Preserve
        // the wrapping low product, high-half refinement and both corrections.
        // For d=6 and IDs 0..5 a corner lookup needs hi(5*q)==0 after
        // refinement. A reciprocal one ULP above 0x3e2aaaab fails that test.
        // The independent width/height reciprocals affect the actual FMA bits.
        let (tmp, d, neg, q) = if ty == 0 { (5, 8, 0, 1) } else { (2, 4, 6, 5) };
        let t = v(tmp);
        let vcc = s(106, 2);
        ops.extend([
            mul(tmp, 0x4f7f_fffe),
            uint(tmp),
            lane(q, tmp),
            scalar("s_mul_i32", neg, r(neg), r(q)),
            scalar("s_mul_hi_u32", neg, r(q), r(neg)),
            scalar("s_add_i32", q, r(q), r(neg)),
            ("v_mul_hi_u32", valu(t, &[v(0), r(q)])),
            ("v_mul_lo_u32", valu(t, &[t, r(d)])),
            ("v_sub_nc_u32", valu(v(0), &[v(0), t])),
        ]);
        let select = || ("v_cndmask_b32", valu(v(0), &[v(0), t, vcc]));
        for _ in 0..2 {
            ops.extend([
                ("v_subrev_nc_u32", valu(t, &[r(d), v(0)])),
                ("v_cmp_le_u32", valu(vcc, &[r(d), v(0)])),
                select(),
            ]);
        }
        let (packed, x, y, cx, dx, dy, z, w) = if ty == 0 {
            (3, 7, 8, 10, 4, 6, 1, 2)
        } else {
            (1, 5, 1, 0, 3, 4, 6, 7)
        };
        let two = Const(130);
        // SDWA selects unsigned low/high halfwords; OMOD doubles each
        // converted value BEFORE the first FMA. Both initial biases are -1.
        let unpack = |dst, sel| {
            (
                "v_cvt_f32_u32",
                Fields::Valu(Valu {
                    dst: Some(v(dst)),
                    src: vec![v(packed)],
                    omod: 1,
                    sdwa: Some(Sdwa {
                        dst_sel: 6,
                        dst_unused: 0,
                        src_sel: [sel, 0],
                        sext: 0,
                    }),
                    ..Default::default()
                }),
            )
        };
        let export = |target, regs: [u8; 4]| {
            (
                "exp",
                Fields::Exp {
                    target,
                    src: regs.map(|reg| Some(v(reg))),
                    compr: false,
                    done: target == 12,
                    vm: false,
                },
            )
        };
        ops.extend([
            ("v_add_nc_u32", valu(t, &[two, v(0)])),
            ("v_cmp_lt_u32", valu(vcc, &[two, v(0)])),
            select(),
            ("v_lshlrev_b32", valu(t, &[Const(129), v(0)])),
            ("v_and_b32", valu(v(0), &[two, v(0)])),
            ("v_and_b32", valu(t, &[two, t])),
            ("v_cvt_f32_ubyte0", valu(v(0), &[v(0)])),
            ("v_cvt_f32_ubyte0", valu(t, &[t])),
            ("v_add_f32", valu(v(cx), &[Const(241), v(0)])),
            ("v_sub_f32", valu(t, &[Const(240), t])),
            unpack(x, 4),
            unpack(packed, 5),
            ("v_fma_f32", valu(v(x), &[v(x), r(2), Const(243)])),
            ("v_fma_f32", valu(v(y), &[v(packed), r(3), Const(243)])),
            ("v_fmac_f32", valu(v(x), &[v(cx), v(dx)])),
            ("v_fmac_f32", valu(v(y), &[t, v(dy)])),
            export(12, [x, y, z, w]),
            export(32, [z, z, z, w]),
            ("s_endpgm", Fields::Sopp { imm: 0 }),
        ]);
        pixel_ops::check(&p.blocks[0].insts, &ops, p.inputs.iter().copied().collect())?;
        Some(())
    }

    pub(super) fn export(
        n: &winmac_shader::NativeProgram,
        report: &mut Report,
    ) -> Option<Vec<Record>> {
        let StageIo::Vs { inputs, outputs } = &n.io else {
            return None;
        };
        if !n.wave64
            || !inputs.is_empty()
            || !outputs.is_empty()
            || n.used.len() != 3
            || !matches!(n.vgprs, 8 | 11)
        {
            return None;
        }
        let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
        let st = st.ok()?;
        let [block] = p.blocks.as_slice() else {
            return None;
        };
        let ins = &block.insts;
        let ty = kind(ins)?;
        if block.exit != Exit::End
            || !block.phis.is_empty()
            || !st.discards.is_empty()
            || st.guards.iter().flatten().any(Option::is_some)
            || n.vgprs != if ty == 0 { 11 } else { 8 }
        {
            return None;
        }
        code(&p, ty)?;
        let io = io::raise(&p, n).ok()?;
        let input = |reg| {
            p.inputs
                .iter()
                .find(|(r, _)| *r == Reg::V(reg))
                .map(|&(_, id)| id)
        };
        let vertex = input(0)?;
        let instance = input(3)?;
        // Use the first matching instruction in the checked schedule.
        let site = |name| ins.iter().position(|i| i.name() == name);
        let sites = [
            site("s_buffer_load_dwordx4")?,
            site("s_buffer_load_dword")?,
            site("buffer_load_dword")?,
        ];
        let instance_site = match ty {
            0 => sites[2],
            t if t > 1 && t.is_power_of_two() => site("v_lshl_add_u32")?,
            _ => site("v_add_nc_u32")?,
        };
        let pos = site("exp")?;
        if !io.interps.is_empty()
            || io.inputs
                != [
                    (vertex, io::Input::VertexId),
                    (input(2)?, io::Input::PrimitiveId),
                    (instance, io::Input::InstanceId),
                ]
            || ins[site("v_mul_hi_u32")?].read(Reg::V(0))? != vertex
            || ins[instance_site].read(Reg::V(3))? != instance
            || io.exports.len() != 2
        {
            return None;
        }
        let mut position = Record::new("exp")?;
        position.width = 4;
        position.block = 0;
        position.index = pos as u32;
        let targets = [io::Target::Position(0), io::Target::Unread];
        for (j, e) in io.exports.iter().enumerate() {
            let inst = &ins[pos + j];
            let Fields::Exp { src, .. } = &inst.fields else {
                return None;
            };
            if e.site != (0, pos + j)
                || e.target != targets[j]
                || e.done != (j == 0)
                || e.compressed
            {
                return None;
            }
            for (c, &o) in src.iter().enumerate() {
                let value = inst.read(reg(o?)?)?;
                if e.values[c] != Some(value) {
                    return None;
                }
                if j == 0 {
                    position.src[c] = value.0.into();
                }
            }
        }
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
        if res.scalar.len() != 3 || res.descriptors.len() != 3 {
            return None;
        }
        let mut header = Record::new("tile_vertex")?;
        header.width = ty;
        header.src[0] = vertex.0.into();
        header.src[1] = instance.0.into();
        let mut out = vec![header];
        // Each read must use all four words of its own descriptor. Check the
        // actual slot as well as the table pointer tracked by WinMac.
        use ResourceType::{Cbv, Srv};
        for (j, (kind, table, offset, stride, displacement)) in [
            (Srv, 9, 32, 288, 68),
            (Cbv, 8, 5696, 0, 8),
            (Srv, 9, 0, 4, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let site = sites[j];
            let i = &ins[site];
            let descriptor = res
                .descriptors
                .iter()
                .find(|d| d.role == Role::Resource && d.site == (0, site))?;
            let Source::Loaded {
                load: (0, load),
                first: 0,
            } = descriptor.source
            else {
                return None;
            };
            let desc = ins.get(load)?;
            let mut r = Record::new(i.name())?;
            binding(&mut r, n, &res, (0, site), kind, 4)?;
            let (_, address) = res.scalar.iter().find(|(s, _)| *s == (0, load))?;
            let u = n.used.iter().find(|u| {
                u.root == RootType::Table
                    && u.user_data == table
                    && u.slot == table - 8
                    && u.table_offset_dwords == offset / 4
            })?;
            let mut slots = n.layout.iter().filter(|l| {
                l.root == RootType::Table
                    && l.user_data == table
                    && l.slot == u.slot
                    && l.table_offset_dwords == u.table_offset_dwords
            });
            let slot = slots.next()?;
            if u.kind != kind
                || u.dwords != 4
                || (r.table, r.offset, r.stride) != (table.into(), offset, stride)
                || n.layout.get(address.param)?.sgprs != 1
                || slots.next().is_some()
                || slot.sgprs != 1
                || slot.base_register != u.lower_bound
                || desc.writes.len() != 4
            {
                return None;
            }
            r.block = 0;
            r.index = site as u32;
            r.width = i.writes.len() as u32;
            r.displacement = displacement;
            if let Fields::Buffer { addr, .. } = i.fields {
                r.src[0] = i.read(reg(addr)?)?.0.into();
            }
            for (k, &(reg, id)) in desc.writes.iter().enumerate() {
                if i.read(reg)? != id {
                    return None;
                }
                r.src[1 + k] = id.0.into();
            }
            for (dst, (_, id)) in r.dst.iter_mut().zip(&i.writes) {
                *dst = id.0;
            }
            out.push(r);
        }
        out.push(position);
        if report.emit.is_some() {
            report.analyze(&p, Some(&res));
        }
        report.send_graph(&p, Some(&st))?;
        Some(out)
    }
}

// Position-only specialization for a nonindexed triangle with vertex IDs
// 0,1,2. Preserve PARAM0's proven row in the header for link-time checks.
// Dropping the varying requires a compatible fragment and no stream capture.
fn export_vertex(n: &winmac_shader::NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    use winmac_shader::native::{Usage, VsOutput};
    let StageIo::Vs { inputs, outputs } = &n.io else {
        return None;
    };
    if !n.wave64 || !inputs.is_empty() || !n.used.is_empty() {
        return None;
    }
    // The material producer also exports clip position at row 1 and zeros
    // at row 3. Only its second parameter is the fullscreen UV varying.
    let uv_row = match outputs.len() {
        0 => 0,
        1 => 1,
        3 => 2,
        _ => return None,
    };
    for (j, output) in outputs.iter().enumerate() {
        if *output
            != (VsOutput {
                usage: Usage::Generic,
                row: j as u8 + 1,
                param: j as u8,
                fp16: false,
                pack2: false,
            })
        {
            return None;
        }
    }
    let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [block] = p.blocks.as_slice() else {
        return None;
    };
    if block.exit != Exit::End
        || !block.phis.is_empty()
        || block.insts.len() != 11 + outputs.len().max(1)
        || st.guards.iter().flatten().any(Option::is_some)
    {
        return None;
    }
    let io = io::raise(&p, n).ok()?;
    let [pos, params @ ..] = io.exports.as_slice() else {
        return None;
    };
    if !io.interps.is_empty()
        || pos.target != io::Target::Position(0)
        || !pos.done
        || pos.compressed
        || params.len() != outputs.len().max(1)
        || !matches!(pos.site, (0, 8 | 9))
    {
        return None;
    }
    for (j, param) in params.iter().enumerate() {
        let target = if uv_row == 0 {
            io::Target::Unread
        } else {
            io::Target::Param {
                usage: Usage::Generic,
                row: j as u8 + 1,
            }
        };
        if param.target != target || param.done || param.compressed || param.site != (0, 10 + j) {
            return None;
        }
    }
    // Track expressions by SSA value, not VGPR: the Z=1 variant reuses
    // the position X register for zero after exporting the position.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Expr {
        Id,
        Shifted,
        MaskX,
        MaskY,
        U,
        V,
        X,
        Y,
        Zero,
        One,
    }
    use Expr::*;
    let &(id, _) = io
        .inputs
        .iter()
        .find(|(_, input)| *input == io::Input::VertexId)?;
    let mut values = std::collections::HashMap::from([(id, Id)]);
    for (index, i) in block.insts.iter().enumerate() {
        match (&i.fields, i.name()) {
            (
                Fields::Exp {
                    target,
                    compr: false,
                    done,
                    vm: false,
                    ..
                },
                "exp",
            ) if (*target == 12 && *done && index == pos.site.1)
                || (!*done
                    && params
                        .iter()
                        .enumerate()
                        .any(|(j, p)| *target == 32 + j as u8 && index == p.site.1)) =>
            {
                continue;
            }
            (Fields::Sopp { imm: 0 }, "s_endpgm") if index + 1 == block.insts.len() => continue,
            (Fields::Valu(v), op)
                if *v
                    == (Valu {
                        dst: v.dst,
                        src: v.src.clone(),
                        ..Valu::default()
                    }) =>
            {
                let Reg::V(dst) = reg(v.dst?)? else {
                    return None;
                };
                let arg = |o| values.get(&i.read(reg(o)?)?).copied();
                use Operand::Const;
                // U=float(id & 2), V=float((id << 1) & 2). Both are 0 or 2,
                // so the byte conversions and both float FMAs are exact.
                let expr = match (op, v.src.as_slice()) {
                    ("v_mov_b32", [Const(128)]) => Zero,
                    ("v_mov_b32", [Const(242)]) => One,
                    ("v_lshlrev_b32", [Const(129), a]) if arg(*a)? == Id => Shifted,
                    ("v_and_b32", [Const(130), a]) => match arg(*a)? {
                        Id => MaskX,
                        Shifted => MaskY,
                        _ => return None,
                    },
                    ("v_cvt_f32_ubyte0", [a]) => match arg(*a)? {
                        MaskX => U,
                        MaskY => V,
                        _ => return None,
                    },
                    ("v_fma_f32", [a, Const(244), Const(243)]) if arg(*a)? == U => X,
                    ("v_fma_f32", [a, Const(245), Const(242)]) if arg(*a)? == V => Y,
                    _ => return None,
                };
                values.insert(i.write(Reg::V(dst))?, expr);
            }
            _ => return None,
        }
    }
    let channels = |export: &io::Export| {
        export
            .values
            .map(|v| v.and_then(|id| values.get(&id).copied()))
    };
    let [Some(X), Some(Y), Some(z @ (Zero | One)), Some(One)] = channels(pos) else {
        return None;
    };
    let uv = [Some(U), Some(V), Some(Zero), Some(One)];
    match params {
        [p] if uv_row == 0 && channels(p) == [Some(Zero), Some(Zero), Some(Zero), Some(One)] => {}
        [p] if uv_row == 1 && channels(p) == uv => {}
        [clip, coords, zeros]
            if z == Zero
                && channels(clip) == channels(pos)
                && channels(coords) == uv
                && channels(zeros) == [Some(Zero); 4] => {}
        _ => return None,
    }
    let mut header = Record::new("vertex")?;
    header.offset = uv_row;
    header.displacement = if z == One { 1.0f32.to_bits() } else { 0 };
    let mut position = Record::new("exp")?;
    position.block = pos.site.0 as u32;
    position.index = pos.site.1 as u32;
    position.width = 4;
    for (src, value) in position.src.iter_mut().zip(pos.values) {
        *src = value?.0.into();
    }
    if report.emit.is_some() {
        let res = resource::track(&p, &n.layout, n.stage, Some(&st));
        report.analyze(&p, res.as_ref().ok());
    }
    report.send_graph(&p, Some(&st))?;
    Some(vec![header, position])
}

/// -4: unsupported mesh, -3: unsupported vertex, -2: unsupported pixel, -1: malformed,
/// 0: other stage, 1: compute fallback, >1: record count.
/// Native records require an accepting graph callback, even without `emit`.
///
/// # Safety
/// `data` must be readable for `len` bytes and disjoint from `records`,
/// which must be aligned and writable for `cap` records. Callbacks must
/// accept `ctx` and borrow their input slices only for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn winmac_ssa(
    data: *const u8,
    len: usize,
    records: *mut Record,
    cap: usize,
    ctx: *mut std::ffi::c_void,
    emit: Option<extern "C" fn(*mut std::ffi::c_void, *const u8, usize, usize)>,
    graph: Option<FlowSink>,
    flow_only: bool,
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
        let mut report = Report {
            graph,
            ctx,
            emit,
            reason: "unsupported",
        };
        if report.emit.is_some() && std::env::var("MARTINI_AUDIT").as_deref() == Ok("1") {
            audit::container(&programs, &report);
        }
        let out = match programs.as_slice() {
            [n] if n.stage == HwStage::Ms => {
                let Some(records) = report.mesh(n) else {
                    return -4;
                };
                records
            }
            [n] if n.stage == HwStage::Vs => {
                let Some(out) = export_vertex(n, &mut report)
                    .or_else(|| attribute_vertex(n, &mut report))
                    .or_else(|| tile_vertex::export(n, &mut report))
                    .or_else(|| vbatch::export(n, &mut report))
                    .or_else(|| flow::vertex(n, &mut report))
                else {
                    report.graphics_fallback(n);
                    return -3;
                };
                out
            }
            [n] if n.stage == HwStage::Ps => {
                let Some(out) = export_pixel(n, &mut report)
                    .or_else(|| export_depth(n, &mut report))
                    .or_else(|| export_parity(n, &mut report))
                    .or_else(|| export_radial(n, &mut report))
                    .or_else(|| export_alpha(n, &mut report))
                    .or_else(|| alpha_extra::export(n, &mut report))
                    .or_else(|| material::export(n, &mut report))
                    .or_else(|| parity_reject::export(n, &mut report))
                    .or_else(|| glare::export(n, &mut report))
                    .or_else(|| entity::export(n, &mut report))
                    .or_else(|| flow::pixel(n, &mut report))
                else {
                    report.graphics_fallback(n);
                    return -2;
                };
                out
            }
            [n] if n.stage == HwStage::Cs => {
                let Some(out) = export(n, &mut report, flow_only) else {
                    report.add(report.reason, usize::MAX);
                    return 1;
                };
                out
            }
            _ if programs.iter().any(|n| n.stage == HwStage::Cs) => return 1,
            _ => return 0,
        };
        if out.len() > cap {
            return i32::try_from(out.len()).unwrap_or(1);
        }
        unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), records, out.len()) };
        out.len() as i32
    })
    .unwrap_or(-1)
}

/// Translate one unsupported program. The bulk scan never calls this.
///
/// # Safety
/// `data` must be readable for `len` bytes. `sink` must accept `ctx` and
/// borrow the translated DXIL only for the duration of the callback.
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
