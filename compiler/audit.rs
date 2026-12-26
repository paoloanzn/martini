//! Offline inventory, independent of which (if any) specialization wins.
//! A gap is in general lowering. A need is a proof or contract to check,
//! not evidence that the operation or this particular shader will fail.
use super::*;
use std::collections::{BTreeMap, HashMap};
use winmac_shader::NativeProgram;
use winmac_shader::gfx10::{self, Cache, Dpp};
use winmac_shader::ir::{EXEC, Program, VCC};
use winmac_shader::native::Usage;
use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

// recordStat assigns rather than adds. Combine repeated sites and stages
// before crossing the ABI, including in unsupported multi-program containers.
#[derive(Default)]
struct Audit(BTreeMap<(&'static str, &'static str), usize>);

pub(super) fn container(programs: &[NativeProgram], report: &Report) {
    let mut audit = Audit::default();
    audit.info("programs", programs.len());
    if programs.len() > 1 {
        audit.gap("multiple_programs");
    }
    for n in programs {
        audit.program(n);
    }
    for ((kind, name), count) in audit.0 {
        report.add(&format!("audit.{kind}.{name}"), count);
    }
}

impl Audit {
    fn info(&mut self, name: &'static str, count: usize) {
        *self.0.entry(("info", name)).or_default() += count;
    }
    fn gap(&mut self, family: &'static str) {
        *self.0.entry(("gap", family)).or_default() += 1;
    }
    fn need(&mut self, family: &'static str) {
        *self.0.entry(("need", family)).or_default() += 1;
    }
    fn program(&mut self, n: &NativeProgram) {
        self.stage(n);
        self.layout(n);
        let patched;
        let code = if n.stage == HwStage::Ps {
            patched = n.patched_code();
            &patched
        } else {
            &n.code
        };
        let Ok((p, st)) = range::build(code, n.wave64, n.vgprs) else {
            self.gap("ssa");
            // WinMac can decode an entire program even if one instruction's
            // register effects cannot be represented in SSA.
            if let Ok(list) = gfx10::decode(code) {
                for i in list {
                    self.instruction(n, i.name().unwrap_or_default(), &i.fields(n.wave64));
                }
            } else {
                self.gap("decode");
            }
            return;
        };
        let st = st.as_ref().ok();
        if st.is_none() {
            self.gap("structure");
        }
        match resource::track(&p, &n.layout, n.stage, st) {
            Ok(res) => self.resources(n, &p, &res),
            Err(_) => self.gap("resource_tracking"),
        }
        match io::raise(&p, n) {
            Ok(io) => self.io(&io),
            Err(_) => self.gap("stage_io"),
        }
        self.graph(n, &p, st);
    }

    fn stage(&mut self, n: &NativeProgram) {
        let stage = match n.stage {
            HwStage::Cs => "stage.compute",
            HwStage::Vs => "stage.vertex",
            HwStage::Ps => "stage.pixel",
            HwStage::Ms => "stage.mesh",
            HwStage::Hs => "stage.hull",
            HwStage::Gs => "stage.geometry",
            HwStage::Ls => "stage.local",
            HwStage::Es => "stage.export",
        };
        self.info(stage, 1);
        self.info(if n.wave64 { "wave64" } else { "wave32" }, 1);
        self.info("vgprs", n.vgprs.into());
        match &n.io {
            StageIo::None => self.gap(stage),
            StageIo::Cs(cs) => {
                self.need("full_groups");
                if !matches!(
                    cs.threads.into_iter().try_fold(1u32, u32::checked_mul),
                    Some(1..=1024)
                ) {
                    self.gap("group_size");
                }
                if cs.lds_bytes() != 0 {
                    self.need("threadgroup_memory");
                }
                if cs.rsrc2 & 1 != 0 {
                    self.need("scratch");
                }
            }
            StageIo::Vs { inputs, outputs } => {
                self.need("vertex_draw_state");
                self.need("no_stream_capture");
                if !inputs.is_empty() {
                    self.need("vertex_fetch");
                    self.need("vertex_stream_bounds");
                    self.need("nonindexed_single_instance");
                }
                if inputs.is_empty() || inputs.len() > 32 || outputs.len() > 32 {
                    self.need("vertex_signature");
                }
                for (j, a) in inputs.iter().enumerate() {
                    if a.usage != Usage::Generic
                        || a.row >= 31
                        || usize::from(a.vgpr) != 4 + 4 * j
                        || !matches!(a.mask, 1 | 3 | 7 | 15)
                        || u32::from(a.vgpr) + a.mask.count_ones() > u32::from(n.vgprs)
                    {
                        self.need("vertex_attribute_layout");
                    }
                }
                self.outputs(outputs);
            }
            StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control,
                patches,
            } => {
                self.need("pixel_draw_state");
                self.need("unobserved_raster");
                if *input_addr != 2 {
                    self.need("pixel_system_inputs");
                }
                if *db_shader_control != 16 {
                    self.need("pixel_depth_stencil");
                }
                if db_shader_control & 0x40 != 0 {
                    self.need("pixel_kill");
                }
                if !patches.is_empty() {
                    self.need("render_target_formats");
                    self.need("single_sample");
                    self.need("full_color_writes");
                    self.need("blend_alpha_state");
                }
                if !(1..=8).contains(&patches.len())
                    || patches
                        .iter()
                        .enumerate()
                        .any(|(j, p)| usize::from(p.mrt) != j)
                {
                    self.need("pixel_export_layout");
                }
                for a in inputs {
                    self.need(if a.flat {
                        "provoking_vertex"
                    } else {
                        "interpolation_link"
                    });
                    if a.fp16 || a.pack2 || a.row2 != 0 {
                        self.need("packed_interpolation");
                    }
                    if a.usage != Usage::Generic || a.row >= 32 || !(1..=15).contains(&a.mask) {
                        self.need("pixel_signature");
                    }
                }
            }
            StageIo::Ms(ms) => {
                self.gap("general_mesh");
                self.need("mesh_dispatch");
                self.need("mesh_output_counts");
                if ms.lds_bytes != 0 {
                    self.need("threadgroup_memory");
                }
                if ms.topology != 2 {
                    self.need("mesh_topology");
                }
                if ms.clip_cntl != 0 {
                    self.need("clip_cull_distance");
                }
                self.outputs(&ms.outputs);
            }
        }
    }

    fn outputs(&mut self, outputs: &[winmac_shader::native::VsOutput]) {
        if !outputs.is_empty() {
            self.need("stage_link");
        }
        for a in outputs {
            if a.usage != Usage::Generic || a.row >= 32 {
                self.need("output_signature");
            }
            if a.fp16 || a.pack2 {
                self.need("packed_output");
            }
            if a.param & 128 != 0 {
                self.need("primitive_output");
            }
        }
    }

    fn io(&mut self, io: &io::Io) {
        use io::{Input, Interp, Target};
        self.info("inputs", io.inputs.len());
        self.info("exports", io.exports.len());
        for (_, input) in &io.inputs {
            // The input list includes implicit old VGPR reads. These are
            // requirements to verify, not proof the system value is live.
            self.need(match input {
                Input::GroupId(_)
                | Input::ThreadIdInGroup(_)
                | Input::Attribute { .. }
                | Input::Barycentric {
                    kind: io::Barycentric::PerspectiveCenter,
                    ..
                } => continue,
                Input::VertexId => "vertex_id",
                Input::PrimitiveId => "primitive_id",
                Input::InstanceId => "instance_id",
                Input::Barycentric { .. } => "barycentric_mode",
                Input::Position(_) => "pixel_position",
                Input::FrontFace => "front_face",
                Input::Ancillary => "sample_id",
                Input::SampleCoverage => "sample_coverage",
                Input::FixedPosition => "fixed_position",
                Input::LineStipple => "line_stipple",
                Input::GroupInfo => "group_info",
                Input::MeshGroup => "mesh_group",
                Input::MergedWaveInfo => "merged_wave_info",
            });
        }
        for (_, interp) in &io.interps {
            match interp {
                Interp::Vertex { vertex: 2, .. } => (),
                Interp::Vertex { .. } => self.need("vertex_selection"),
                Interp::Interpolated { first, unless, .. } => {
                    if first.len() != 1 || !unless.is_empty() {
                        self.need("conditional_interpolation");
                    }
                }
            }
        }
        for e in &io.exports {
            match e.target {
                Target::Depth => self.need("depth_export"),
                Target::Null => self.need("null_export"),
                Target::Position(1..) => self.need("extra_position"),
                Target::Primitive => self.need("primitive_export"),
                Target::PrimitiveParam { .. } => self.need("primitive_parameter"),
                Target::Unread => self.need("unread_export"),
                _ => (),
            }
        }
    }

    fn graph(&mut self, n: &NativeProgram, p: &Program, st: Option<&Structured>) {
        let graphics = matches!(n.stage, HwStage::Vs | HwStage::Ps);
        let loops = backedges(p);
        self.info("blocks", p.blocks.len());
        if graphics && p.blocks.len() > 1 {
            self.gap("graphics_cfg");
        }
        if loops != 0 {
            self.info("backedges", loops);
            self.need("loop_termination");
        }
        if let Some(st) = st {
            for &test in st.discards.values() {
                self.gap("discard");
                self.predicate(st, test, false);
            }
        }
        let mut store = false;
        for (block, b) in p.blocks.iter().enumerate() {
            self.info("phis", b.phis.len());
            for phi in &b.phis {
                match phi.reg {
                    Reg::V(_) => self.info("phi.vector", 1),
                    Reg::S(0..=105) => self.need("scalar_phi_uniformity"),
                    _ => self.need("mask_phi"),
                }
                if loops != 0 {
                    self.need("loop_phi");
                }
            }
            match b.exit {
                Exit::Branch { .. } => self.info("branches", 1),
                Exit::Indirect => self.gap("indirect_exit"),
                _ => (),
            }
            if let Some(st) = st
                && let LaneExit::Branch { when, .. } = st.exits[block]
            {
                let uniform = self.predicate(st, when, true);
                let op = b.insts.last().map(Inst::name);
                if matches!(op, Some("s_cbranch_vccz" | "s_cbranch_vccnz")) {
                    if uniform {
                        self.need("vcc_uniform_mask");
                    } else {
                        self.gap("vcc_divergent");
                    }
                }
                if loops != 0
                    && (!uniform || !matches!(op, Some("s_cbranch_scc0" | "s_cbranch_scc1")))
                {
                    self.need("loop_predicate");
                }
            }
            for (index, i) in b.insts.iter().enumerate() {
                self.instruction(n, i.name(), &i.fields);
                store |= i.name().contains("_store") || i.name().contains("_atomic_");
                if let Some(st) = st
                    && let Some(test) = st.guards[block][index]
                {
                    self.info("guards", 1);
                    self.predicate(st, test, false);
                    if graphics {
                        self.gap("graphics_guard");
                    }
                    if loops != 0 {
                        self.need("guarded_loop");
                    }
                    if i.name().starts_with("v_cmp") {
                        self.need("guarded_compare");
                    } else if !i.writes.is_empty() {
                        self.need("guard_old_value");
                        for &(r, _) in &i.writes {
                            if !matches!(r, Reg::V(_)) || i.read(r).is_none() {
                                self.gap("guard_destination");
                            }
                        }
                    }
                }
                if i.writes.iter().any(|(r, _)| matches!(r, Reg::S(126 | 127))) {
                    if graphics {
                        self.gap("graphics_exec_write");
                    }
                    if loops != 0 {
                        self.need("loop_exec_write");
                    }
                }
                for &(r, _) in &i.reads {
                    if r == Reg::Scc {
                        self.need("scc_producer");
                    }
                }
            }
        }
        if !store && n.stage == HwStage::Cs {
            self.need("compute_output");
        }
    }

    // support() visits the entire shared decision DAG, not just its root.
    fn predicate(&mut self, st: &Structured, test: Bool, branch: bool) -> bool {
        let atoms = st.bools.support(test);
        if atoms.len() > 1 {
            self.need("predicate_availability");
        }
        for atom in &atoms {
            match (branch, atom) {
                (true, Atom::Uniform(_)) => self.info("branch.uniform", 1),
                (true, Atom::Lane(_)) => self.info("branch.lane", 1),
                (true, Atom::Phi(_)) => self.gap("branch.phi"),
                (true, Atom::Quad(_)) => self.gap("branch.quad"),
                (true, Atom::Opaque(_)) => self.gap("branch.opaque"),
                (true, Atom::Constant(_)) => self.gap("branch.constant_mask"),
                (false, Atom::Uniform(_)) => self.info("guard.uniform", 1),
                (false, Atom::Lane(_)) => self.info("guard.lane", 1),
                (false, Atom::Phi(_)) => self.gap("guard.phi"),
                (false, Atom::Quad(_)) => self.gap("guard.quad"),
                (false, Atom::Opaque(_)) => self.gap("guard.opaque"),
                (false, Atom::Constant(_)) => self.gap("guard.constant_mask"),
            }
        }
        atoms.iter().all(|a| matches!(a, Atom::Uniform(_)))
    }

    fn layout(&mut self, n: &NativeProgram) {
        self.info("resources", n.used.len());
        // A shared root signature can declare hundreds of unused ranges.
        // Count declarations separately from actual accesses and parameters.
        self.info("layout_entries", n.layout.len());
        for u in &n.used {
            self.need(match u.root {
                RootType::Constants => "frozen_constants",
                RootType::Descriptor => "root_descriptor",
                RootType::Table => "frozen_table",
                RootType::ImmediateSampler => "static_sampler",
                RootType::ResourceHeap => "resource_heap",
                RootType::SamplerHeap => "sampler_heap",
                RootType::Other(_) => "other_root",
            });
            self.need(match u.kind {
                ResourceType::Srv => "srv_view",
                ResourceType::Cbv => "cbv_view",
                ResourceType::Sampler => "sampler_state",
                ResourceType::Uav => "uav_view",
                ResourceType::Other(_) => "other_view",
            });
            if u.root == RootType::Table && !u.table_offset_dwords.is_multiple_of(8) {
                self.need("descriptor_alignment");
            }
            if !matches!(u.dwords, 4 | 8) {
                self.need("descriptor_width");
            }
        }
    }

    fn address(&mut self, n: &NativeProgram, a: &resource::Address) {
        if a.dynamic.is_some() {
            self.need("dynamic_address");
        }
        match a.param {
            resource::CODE => self.gap("code_table"),
            resource::MEMORY => self.gap("title_memory"),
            resource::USER_DATA => self.gap("spilled_user_data"),
            param => match n.layout.get(param).map(|r| r.root) {
                Some(RootType::Table) => {
                    if a.dynamic.is_some() {
                        self.gap("dynamic_descriptor");
                    }
                    if !a.offset.is_multiple_of(32) {
                        self.need("table_offset");
                    }
                }
                Some(RootType::ResourceHeap | RootType::SamplerHeap) => self.gap("heap_address"),
                Some(_) => self.need("non_table_address"),
                None => self.gap("unknown_address"),
            },
        }
    }

    fn resources(&mut self, n: &NativeProgram, p: &Program, res: &Resources) {
        let mut views = HashMap::new();
        let mut loads = std::collections::HashSet::new();
        for &(_, param, word) in &res.params {
            if let Some(r) = n.layout.get(param) {
                match r.root {
                    RootType::Constants => self.need("frozen_constants"),
                    RootType::Table if word == 0 && r.sgprs == 1 => (),
                    RootType::Table => self.need("table_width"),
                    RootType::ResourceHeap => self.need("resource_heap"),
                    RootType::SamplerHeap => self.need("sampler_heap"),
                    _ => self.need("non_table_parameter"),
                }
            }
        }
        for (_, a) in &res.scalar {
            self.address(n, a);
        }
        if !res.waterfall.reads.is_empty()
            || !res.waterfall.compares.is_empty()
            || !res.waterfall.loads.is_empty()
        {
            self.gap("descriptor_waterfall");
        }
        for d in &res.descriptors {
            // Traverse alternatives, including nested selects and per-lane joins.
            let mut work = vec![&d.source];
            while let Some(source) = work.pop() {
                match source {
                    Source::Loaded { load, first } | Source::Fetched { load, first } => {
                        loads.insert(*load);
                        if *first != 0 {
                            self.gap("descriptor_subrange");
                        }
                        if matches!(source, Source::Fetched { .. }) {
                            self.gap("descriptor_fetched");
                        }
                        if d.role == Role::Sampler {
                            self.need("loaded_sampler");
                        }
                    }
                    Source::Built { address, .. } => {
                        self.gap("descriptor_built");
                        self.address(n, address);
                    }
                    Source::Constant(words) => {
                        if d.role != Role::Sampler {
                            self.gap("descriptor_constant");
                        } else if !matches!(
                            words.as_slice(),
                            [146, 12582912, 340787200, 0] | [438, 12582912, 407896064, 0]
                        ) {
                            self.need("sampler_mode");
                        }
                    }
                    Source::Phi { args, .. } => {
                        self.gap("descriptor_phi");
                        work.extend(args);
                    }
                    Source::Select { args, .. } => {
                        self.gap("descriptor_select");
                        work.extend(args);
                    }
                    Source::Lanes { args, .. } => {
                        self.gap("descriptor_lanes");
                        work.extend(args);
                    }
                    Source::LanePhi { args, .. } => {
                        self.gap("descriptor_lane_phi");
                        work.extend(args.iter().flatten());
                    }
                }
            }
            if d.role != Role::Resource || !matches!(d.source, Source::Loaded { first: 0, .. }) {
                continue;
            }
            let i = &p.blocks[d.site.0].insts[d.site.1];
            let store = i.name().contains("_store") || i.name().contains("_atomic_");
            let image = matches!(i.fields, Fields::Image { .. });
            let kind = if store {
                ResourceType::Uav
            } else {
                ResourceType::Srv
            };
            let mut r = Record::new(i.name()).unwrap_or_default();
            if binding(&mut r, n, res, d.site, kind, if image { 8 } else { 4 }).is_none() {
                self.need("descriptor_binding");
                continue;
            }
            let (writes, texture) = *views.entry((r.table, r.offset)).or_insert((store, image));
            if !store {
                self.need("immutable_input");
            }
            if writes != store {
                self.gap("read_write_binding");
            }
            if texture != image {
                self.gap("mixed_view_binding");
            }
            if let Fields::Buffer {
                offen,
                idxen,
                offset,
                ..
            } = i.fields
                && ((offen && r.stride != 1)
                    || (idxen && (r.stride == 0 || !r.stride.is_multiple_of(4)))
                    || (i.name().contains("_format_") && (r.stride != 4 || offset != 0)))
            {
                self.need("buffer_stride");
            }
        }
        for &(site, _) in &res.scalar {
            let i = &p.blocks[site.0].insts[site.1];
            if matches!(i.name(), "s_load_dwordx4" | "s_load_dwordx8") && !loads.contains(&site) {
                self.need("scalar_data_load");
            }
        }
        let textures = views.values().filter(|v| v.1).count();
        let buffers = views.len() - textures;
        if buffers > 31 - usize::from(n.stage == HwStage::Vs) {
            self.gap("buffer_slots");
        }
        if textures > 128 {
            self.gap("texture_slots");
        }
        if n.stage == HwStage::Cs && (buffers > 7 || textures > 8) {
            self.need("bounded_binding_slots");
        }
        if views.len() > 1 {
            self.need("non_aliasing");
        }
    }

    fn operand(&mut self, o: Operand, vgprs: u16) {
        self.info("operands", 1);
        match o {
            Operand::Vector { reg, dwords } => {
                if u16::from(reg) + u16::from(dwords) > vgprs {
                    self.need("vgpr_range");
                }
                if dwords > 1 {
                    self.info("operand.vector_range", 1);
                }
            }
            Operand::Scalar { code, dwords } => {
                if dwords > 1 {
                    self.info("operand.scalar_range", 1);
                }
                match code {
                    106 | 107 => self.need("vcc_pair"),
                    108..=123 => self.gap("trap_register"),
                    124 => self.need("m0"),
                    125 => self.info("operand.null", 1),
                    126 | 127 => self.need("exec_mask"),
                    _ => (),
                }
            }
            Operand::Const(128..=208 | 240..=247) => self.info("operand.inline", 1),
            Operand::Const(248) => self.need("inline_float"),
            Operand::Const(251) => self.gap("vccz_operand"),
            Operand::Const(252) => self.gap("execz_operand"),
            Operand::Const(253) => self.gap("scc_operand"),
            Operand::Const(254) => self.gap("lds_direct"),
            Operand::Const(_) => self.need("special_constant"),
            Operand::Literal(_) => self.info("operand.literal", 1),
            Operand::Attr { high, .. } => {
                if high {
                    self.need("attribute_high");
                }
            }
        }
    }

    fn cache(&mut self, cache: Cache) {
        if cache.glc {
            self.need("glc");
        }
        if cache.slc {
            self.need("slc");
        }
        if cache.dlc {
            self.need("dlc");
        }
    }

    fn instruction(&mut self, n: &NativeProgram, name: &'static str, fields: &Fields) {
        self.info("sites", 1);
        self.opcode(name, fields);
        let mut operands = |ops: &[Operand]| {
            for &o in ops {
                self.operand(o, n.vgprs);
            }
        };
        match fields {
            Fields::Sop { dst, src, imm } => {
                operands(dst.as_slice());
                operands(src);
                if imm.is_some() {
                    self.info("operand.sopk", 1);
                }
                if name == "s_swappc_b64" {
                    self.need("external_call");
                }
                if name.ends_with("_b64") || name.contains("saveexec") {
                    self.need("scalar_mask_or_pair");
                }
            }
            Fields::Sopp { imm } => {
                if name == "s_endpgm" && *imm != 0 {
                    self.gap("endpgm_mode");
                }
                if name == "s_sendmsg" && imm & 15 == 9 {
                    self.need("mesh_allocation");
                }
            }
            Fields::Valu(v) => {
                operands(v.dst.as_slice());
                operands(v.carry.as_slice());
                operands(&v.src);
                if v.carry.is_some() {
                    self.gap("valu_carry");
                }
                if v.clamp {
                    self.gap("clamp");
                }
                if v.omod != 0 {
                    self.gap("omod");
                }
                if v.opsel | v.opsel_hi != 0 {
                    self.gap("opsel");
                }
                if v.neg_hi != 0 {
                    self.gap("neg_hi");
                }
                if v.sdwa.is_some() {
                    self.gap("sdwa");
                }
                if let Some(dpp) = v.dpp {
                    self.gap(match dpp {
                        Dpp::Lanes { .. } => "dpp8",
                        Dpp::Row { .. } => "dpp16",
                    });
                }
                let float = name.contains("f32");
                if float {
                    self.need("fp32_mode_range");
                }
                if name.starts_with("v_cvt_") && name.ends_with("_f32") {
                    self.need("conversion_range");
                }
                if v.abs | v.neg != 0 {
                    // Flow accepts ABS/NEG on explicit float sources only.
                    let allowed = match name {
                        "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_fmaak_f32" | "v_fmamk_f32" => 0,
                        _ if float => (1u8 << v.src.len().min(3)) - 1,
                        _ => 0,
                    };
                    if (v.abs | v.neg) & !allowed != 0 {
                        self.need("source_modifier");
                    }
                    if v.abs != 0 {
                        self.info("abs", 1);
                    }
                    if v.neg != 0 {
                        self.info("neg", 1);
                    }
                }
                if name == "v_cndmask_b32" {
                    self.need("lane_mask_producer");
                }
                if name.starts_with("v_cmp")
                    && let Some(Operand::Scalar { code, dwords }) = v.dst
                {
                    let width = 1 + u8::from(n.wave64);
                    if dwords != width
                        || !code.is_multiple_of(width)
                        || (code > VCC && code != EXEC)
                    {
                        self.need("comparison_mask_width");
                    }
                }
            }
            Fields::Vintrp { dst, src, attr } => {
                operands(&[*dst, *attr]);
                // The provoking vertex selector is not an ALU inline constant.
                if name == "v_interp_mov_f32" {
                    self.info("operands", 1);
                    if *src != Operand::Const(2) {
                        self.need("interpolation_selector");
                    }
                } else {
                    operands(&[*src]);
                }
            }
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                cache,
            } => {
                operands(data.as_slice());
                operands(&[*base, *soffset]);
                self.cache(*cache);
                if *offset < 0 || offset % 4 != 0 {
                    self.need("scalar_offset");
                }
                if *soffset != pixel_ops::s(125, 1) {
                    self.need(if name.starts_with("s_buffer_") {
                        "scalar_byte_offset"
                    } else {
                        "descriptor_offset"
                    });
                }
                if name.starts_with("s_buffer_") {
                    self.need("buffer_bounds");
                    if matches!(data, Some(Operand::Scalar { dwords: 5.., .. })) {
                        self.need("wide_scalar_load");
                    }
                }
            }
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offset,
                offen,
                idxen,
                format,
                lds,
                tfe,
                cache,
            } => {
                operands(data.as_slice());
                operands(&[*rsrc, *soffset]);
                if *offen || *idxen {
                    operands(&[*addr]);
                }
                self.cache(*cache);
                self.need("buffer_bounds");
                if n.stage != HwStage::Cs {
                    self.need("graphics_buffer_access");
                }
                if *offen && *idxen {
                    self.gap("buffer_index_offset");
                }
                if *soffset != Operand::Const(128) {
                    self.need("buffer_soffset");
                }
                if !offset.is_multiple_of(4) {
                    self.need("buffer_alignment");
                }
                if format.is_some() || name.contains("_format_") {
                    self.need("typed_buffer_format");
                }
                if *lds {
                    self.gap("buffer_lds");
                }
                if *tfe {
                    self.gap("tfe");
                }
            }
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                dmask,
                dim,
                unorm,
                r128,
                a16,
                d16,
                tfe,
                lwe,
                cache,
            } => {
                operands(&[*data, *rsrc]);
                operands(addr);
                operands(sampler.as_slice());
                self.cache(*cache);
                self.need("texture_view");
                self.need("texture_bounds");
                if sampler.is_some() {
                    self.need("sampling_coordinates");
                    if n.stage == HwStage::Ps && name == "image_sample_lz" {
                        self.need("rgba32float_exact_centers");
                    } else {
                        self.need("stage_sampling");
                    }
                } else if matches!(name, "image_load" | "image_store") {
                    self.need("r32uint_single_level");
                    if n.stage != HwStage::Cs {
                        self.need("graphics_image_access");
                    }
                }
                if *dim != 1 {
                    self.need(match dim {
                        0 => "image_1d",
                        2 => "image_3d",
                        3 => "image_cube",
                        4 | 5 => "image_array",
                        _ => "image_msaa",
                    });
                }
                if *unorm == sampler.is_some() {
                    self.need("image_normalization");
                }
                if !matches!(
                    (name, *dmask),
                    ("image_load", 1 | 3 | 7 | 15)
                        | ("image_sample_lz", 1 | 7 | 15)
                        | ("image_store", 15)
                ) {
                    self.need("image_dmask");
                }
                if *r128 {
                    self.need("image_r128");
                }
                if *a16 {
                    self.need("image_a16");
                }
                if *d16 {
                    self.need("image_d16");
                }
                if *tfe {
                    self.gap("tfe");
                }
                if *lwe {
                    self.gap("lwe");
                }
            }
            Fields::Ds {
                dst,
                addr,
                data,
                gds,
                ..
            } => {
                operands(dst.as_slice());
                operands(addr.as_slice());
                operands(data);
                if *gds {
                    self.gap("gds");
                }
            }
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                lds,
                cache,
                ..
            } => {
                operands(dst.as_slice());
                operands(addr.as_slice());
                operands(data.as_slice());
                operands(saddr.as_slice());
                self.cache(*cache);
                if *lds {
                    self.gap("flat_lds");
                }
            }
            Fields::Exp {
                src,
                compr,
                target,
                done,
                vm,
            } => {
                for o in src {
                    operands(o.as_slice());
                }
                if *compr {
                    self.need("compressed_export");
                }
                let width = src.iter().flatten().count();
                if src[..width].contains(&None)
                    || (n.stage == HwStage::Ps && !matches!(width, 1 | 2 | 4))
                {
                    self.need("export_channels");
                }
                if (n.stage == HwStage::Ps && (*target > 7 || done != vm))
                    || (n.stage == HwStage::Vs && (*vm || *done != (*target == 12)))
                {
                    self.need("export_control");
                }
            }
        }
        if name.contains("_store") {
            self.need("race_free_output");
        }
        if name.contains("_atomic_") {
            self.need("atomic_ordering");
        }
    }

    // Match opcode support before looking at stage, modifiers, address mode
    // or descriptor provenance. None of those can prove an opcode missing.
    fn opcode(&mut self, name: &'static str, fields: &Fields) {
        if name.is_empty() {
            self.gap("unknown_opcode");
            return;
        }
        if generic(name) {
            return;
        }
        // These have conditional lowerings outside the main flow exporter.
        // A missing proof is not an unsupported ISA operation.
        match name {
            "ds_swizzle_b32" | "v_readlane_b32" | "v_readfirstlane_b32" => {
                self.need("wave_exchange")
            }
            "buffer_atomic_add" => self.need("atomic_add_contract"),
            "buffer_load_format_d16_xyzw" | "buffer_store_format_d16_xyzw" => {
                self.need("buffer_d16")
            }
            "image_sample_l" => self.need("explicit_lod"),
            // Scheduling hints dropped by WinMac (decoded-only fallback).
            "s_nop" | "s_waitcnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt"
            | "s_waitcnt_lgkmcnt" | "s_waitcnt_depctr" | "s_wait_idle" | "s_inst_prefetch"
            | "s_clause" | "s_setprio" | "s_sleep" | "s_ttracedata" | "s_ttracedata_imm"
            | "s_incperflevel" | "s_decperflevel" | "v_nop" | "v_pipeflush" | "v_clrexcp" => (),
            _ => {
                *self.0.entry(("op", name)).or_default() += 1;
                self.gap(match fields {
                    _ if name.contains("_atomic_") => "atomic",
                    _ if name.contains("barrier") || name.starts_with("s_waitcnt") => "barrier",
                    _ if name.starts_with("s_sendmsg") => "sendmsg",
                    _ if name.contains("saveexec")
                        || name.contains("wrexec")
                        || name.contains("wqm") =>
                    {
                        "wave_mask"
                    }
                    _ if name.contains("lane")
                        || name.starts_with("v_mbcnt_")
                        || name.contains("permute") =>
                    {
                        "wave_exchange"
                    }
                    _ if name.contains("movrel") || name.contains("swaprel") => "relative_register",
                    Fields::Ds { .. } => "lds",
                    Fields::Flat { .. } if name.starts_with("scratch_") => "scratch",
                    Fields::Flat { .. } if name.starts_with("global_") => "global_memory",
                    Fields::Flat { .. } => "flat_memory",
                    Fields::Buffer {
                        format: Some(_), ..
                    } => "typed_buffer",
                    Fields::Buffer { .. } if name.contains("_format_") => "buffer_format",
                    Fields::Buffer { .. } => "buffer",
                    Fields::Smem { .. } => "scalar_memory",
                    Fields::Image { .. } if name.starts_with("image_sample") => "image_sample",
                    Fields::Image { .. } if name.starts_with("image_gather") => "image_gather",
                    Fields::Image { .. } if name.starts_with("image_bvh") => "ray_query",
                    Fields::Image { .. } => "image",
                    Fields::Exp { .. } => "export",
                    Fields::Vintrp { .. } => "interpolation",
                    Fields::Sopp { .. } => "control",
                    _ if name.starts_with("s_setreg") || name.starts_with("s_getreg") => {
                        "hardware_register"
                    }
                    _ if name.starts_with("v_pk_") || name.contains("_pk") => "packed_alu",
                    _ if name.contains("f64") => "fp64",
                    _ if name.contains("f16") => "fp16",
                    _ if name.contains("f32") => "fp32",
                    _ if name.contains("64") => "integer64",
                    _ if name.contains("16") => "integer16",
                    Fields::Valu(_) => "vector_alu",
                    Fields::Sop { .. } => "scalar_alu",
                });
            }
        }
    }
}

// Keep this union in sync with flow::{scalar,vector,mask,memory}, the graphics
// exporters and integerExpression/floatExpression. cmpk/cmpx are normalized
// by flow.cpp. Test whole suffixes: e.g. cmp_class_f32 is not an FP predicate.
fn generic(name: &str) -> bool {
    match name {
        "s_endpgm" | "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_execz"
        | "s_cbranch_execnz" | "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_swappc_b64"
        | "s_mov_b64" | "s_and_saveexec_b32" | "s_and_saveexec_b64" | "s_cselect_b64"
        | "s_and_b64" | "s_andn2_b64" | "s_or_b64" => true,
        "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_add_f32"
        | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_fmac_f32"
        | "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_med3_f32" | "v_min3_f32"
        | "v_max3_f32" | "v_max_f32" | "v_min_f32" => true,
        "v_mov_b32" | "v_not_b32" | "v_bfrev_b32" | "v_add_nc_u32" | "v_sub_nc_u32"
        | "v_subrev_nc_u32" | "v_mul_lo_u32" | "v_mul_hi_u32" | "v_and_b32" | "v_or_b32"
        | "v_xor_b32" | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" | "v_min_u32"
        | "v_max_u32" | "v_min_i32" | "v_max_i32" | "v_add3_u32" | "v_lshl_add_u32"
        | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32" | "v_bfe_u32"
        | "v_bfi_b32" | "v_cndmask_b32" | "v_xnor_b32" | "v_xor3_b32" | "v_xad_u32"
        | "v_bcnt_u32_b32" | "v_add_nc_i32" | "v_sub_nc_i32" | "v_mul_lo_i32" | "v_mul_hi_i32"
        | "v_mul_u32_u24" | "v_mad_u32_u24" | "v_bfm_b32" | "v_bfe_i32" => true,
        "s_movk_i32" | "s_mov_b32" | "s_not_b32" | "s_brev_b32" | "s_mul_i32" | "s_add_i32"
        | "s_sub_i32" | "s_add_u32" | "s_sub_u32" | "s_and_b32" | "s_or_b32" | "s_xor_b32"
        | "s_lshr_b32" | "s_lshl_b32" | "s_ashr_i32" | "s_min_u32" | "s_max_u32" | "s_min_i32"
        | "s_max_i32" | "s_bfe_u32" | "s_cselect_b32" | "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32"
        | "s_xnor_b32" | "s_nand_b32" | "s_nor_b32" | "s_andn2_b32" | "s_orn2_b32"
        | "s_mul_hi_i32" | "s_mul_hi_u32" | "s_lshl1_add_u32" | "s_lshl2_add_u32"
        | "s_lshl3_add_u32" | "s_lshl4_add_u32" | "s_bfm_b32" | "s_bfe_i32" => true,
        "s_load_dwordx4"
        | "s_load_dwordx8"
        | "s_buffer_load_dword"
        | "s_buffer_load_dwordx2"
        | "s_buffer_load_dwordx4"
        | "s_buffer_load_dwordx8"
        | "s_buffer_load_dwordx16"
        | "buffer_load_dword"
        | "buffer_load_dwordx2"
        | "buffer_load_dwordx3"
        | "buffer_load_dwordx4"
        | "buffer_store_dword"
        | "buffer_store_dwordx2"
        | "buffer_store_dwordx3"
        | "buffer_store_dwordx4"
        | "buffer_load_format_x"
        | "buffer_store_format_xyzw"
        | "image_load"
        | "image_store"
        | "image_sample_lz"
        | "v_interp_p1_f32"
        | "v_interp_p2_f32"
        | "v_interp_mov_f32"
        | "exp" => true,
        _ => comparison(name),
    }
}

fn comparison(name: &str) -> bool {
    let vector = name
        .strip_prefix("v_cmp_")
        .or_else(|| name.strip_prefix("v_cmpx_"));
    let scalar = name
        .strip_prefix("s_cmp_")
        .or_else(|| name.strip_prefix("s_cmpk_"));
    if let Some(test) = vector.or(scalar) {
        return matches!(
            test,
            "eq_u32"
                | "ne_u32"
                | "lg_u32"
                | "lt_u32"
                | "le_u32"
                | "gt_u32"
                | "ge_u32"
                | "eq_i32"
                | "ne_i32"
                | "lg_i32"
                | "lt_i32"
                | "le_i32"
                | "gt_i32"
                | "ge_i32"
        ) || (vector.is_some()
            && matches!(
                test,
                "f_f32"
                    | "lt_f32"
                    | "eq_f32"
                    | "le_f32"
                    | "gt_f32"
                    | "lg_f32"
                    | "ge_f32"
                    | "o_f32"
                    | "u_f32"
                    | "nge_f32"
                    | "nlg_f32"
                    | "ngt_f32"
                    | "nle_f32"
                    | "neq_f32"
                    | "nlt_f32"
                    | "tru_f32"
            ));
    }
    false
}

// Backward PC order alone doesn't imply a cycle. Count edges to active DFS
// ancestors, including self-loops, without recursive calls on deep shaders.
fn backedges(p: &Program) -> usize {
    let mut state = vec![0; p.blocks.len()];
    let mut work = vec![(0, false)];
    let mut count = 0;
    while let Some((id, exit)) = work.pop() {
        if exit {
            state[id] = 2;
        } else if state[id] == 1 {
            count += 1;
        } else if state[id] == 0 {
            state[id] = 1;
            work.push((id, true));
            work.extend(
                p.blocks[id]
                    .exit
                    .successors()
                    .into_iter()
                    .map(|b| (b, false)),
            );
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_all_programs_and_all_sites_once() {
        let n = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 1,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(winmac_shader::native::ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code: [
                0x7e00_4900u32, // v_floor_f32 v0, v0
                0xbf8a_0000,    // s_barrier
                0x7e00_4900,    // v_floor_f32 v0, v0
                0xbf81_0000,    // s_endpgm
            ]
            .map(u32::to_le_bytes)
            .concat(),
        };
        type Counts = BTreeMap<String, usize>;
        extern "C" fn emit(ctx: *mut std::ffi::c_void, key: *const u8, len: usize, count: usize) {
            let counts = unsafe { &mut *ctx.cast::<Counts>() };
            let key = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(key, len) });
            *counts.entry(key.into_owned()).or_default() += count;
        }
        let mut counts = Counts::new();
        let report = Report {
            ctx: std::ptr::from_mut(&mut counts).cast(),
            emit: Some(emit),
            graph: None,
            reason: "",
        };
        container(
            &[
                n.clone(),
                NativeProgram {
                    stage: HwStage::Gs,
                    io: StageIo::None,
                    ..n
                },
            ],
            &report,
        );
        assert_eq!(counts["audit.info.programs"], 2);
        assert_eq!(counts["audit.info.sites"], 8);
        assert_eq!(counts["audit.gap.stage.geometry"], 1);
        assert_eq!(counts["audit.gap.barrier"], 2);
        assert_eq!(counts["audit.op.v_floor_f32"], 4);
        assert!(!counts.contains_key("audit.op.s_endpgm"));
        assert!(counts.keys().all(|k| !k.contains([' ', '='])));
    }

    #[test]
    fn conditional_forms_are_not_unknown_opcodes() {
        for name in [
            "v_cmpx_neq_f32",
            "v_cndmask_b32",
            "s_cmpk_lg_i32",
            "s_cbranch_vccnz",
            "s_andn2_b64",
            "s_buffer_load_dwordx16",
            "buffer_store_format_xyzw",
            "image_sample_lz",
            "v_interp_p2_f32",
            "s_swappc_b64",
            "v_fmac_f32",
        ] {
            assert!(generic(name), "{name}");
        }
        assert!(!generic("v_cmp_class_f32"));
    }
}
