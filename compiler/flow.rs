//! Per-lane compute IR. The caller exports the original graph once.
//! Use its edge order, branch BDDs and parallel phi assignments, not record
//! adjacency. Guarded ALU writes and loads consume the old value of every
//! destination VGPR from the site's reads. Keep memory accesses inside the
//! guard. Unguarded writes need no initialized value for that implicit read.
//!
//! compute_flow: width/stride/offset = group X/Y/Z. Header displacement 1
//! requires cyclic execution and an independent termination proof. ALU width
//! is source count; s_cmpk retains its opcode and has an extended literal RHS;
//! compares define one raw boolean at dst[0], even for Wave64. A guarded
//! compare has no old VGPR: its Lane atom is raw, but a direct cndmask
//! sees guard && raw. Structured carries cmpx's EXEC effect. v_cndmask_b32
//! sources are false, true, condition; s_cselect_b32 is true, false, SCC.
//! Header packed_xy=1 requires RNE, safe math, normal finite or signed-zero
//! FP32 inputs/intermediates/results and in-range truncating conversions.
//! Keep raw bits in SSA. For FP instructions apply table (abs) then offset
//! (neg) by source bit. Preserve fused operations, legacy multiply's +0 on
//! zero inputs, and the original source order (including reverse subtract).
//! Memory width is dwords. Scalar reads use displacement bytes plus src[0]
//! (an SGPR byte offset, never stride-scaled) only when packed_xy=1 on the
//! load itself. Read-only UAVs require the same immutable input guarantees
//! as SRVs, including no overlap with outputs at other bindings. Vector reads
//! and writes address src[0]*stride + displacement bytes; store data starts
//! at src[1], load results at dst[0]. Typed X loads / XYZW stores require
//! identity R32Uint views (retain all four store operands; only X is stored).
//! Sampler-free 2D images take integer XY in src[0..2]. Loads define an
//! XYZW prefix in dst; XYZW stores keep src[2..6]. The binding stride is metadata,
//! not a multiplier for texel coordinates.
//! Require original full groups, frozen tables/constants and immutable inputs,
//! linear resident views, aligned in-bounds nonwrapping accesses and disjoint,
//! race-free outputs. Unsupported bindings/operations must stay on fallback.
use super::*;
use std::collections::{HashMap, HashSet};
use winmac_shader::NativeProgram;
use winmac_shader::ir::{EXEC, Program, VCC, Value};
use winmac_shader::structure::{Atom, Bool, LaneExit, Structured};

// VCC branches test a whole wave. Prove the mask was made from full
// entry EXEC and a scalar comparison. Guarded regions elsewhere are fine;
// only a proven save/restore can make a modified EXEC full again. Keep
// exact SSA pairs (the same value twice for Wave32) out of scalar data.
struct UniformMasks {
    wave64: bool,
    full: HashSet<(Value, Value)>,
    flags: HashMap<(Value, Value), Bool>,
}

impl UniformMasks {
    fn pair(&self, regs: &[(Reg, Value)], code: u8) -> Option<(Value, Value)> {
        let get = |reg| regs.iter().find(|r| r.0 == Reg::S(reg)).map(|r| r.1);
        let lo = get(code)?;
        let hi = if self.wave64 {
            get(code.checked_add(1)?)?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn new(p: &Program) -> Option<Self> {
        // Even a single half-write must not preserve a Wave64 pair.
        if p.wave64
            && p.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| i.write(Reg::S(EXEC)).is_some() != i.write(Reg::S(EXEC + 1)).is_some())
        {
            return None;
        }
        let mut masks = Self {
            wave64: p.wave64,
            full: HashSet::new(),
            flags: HashMap::new(),
        };
        masks.full.insert(masks.pair(&p.inputs, EXEC)?);
        Some(masks)
    }

    // Called only after mask() validates the save or restore. A saveexec
    // copies the old EXEC, not the narrowed EXEC written at the same site.
    fn copy_exec(&mut self, i: &Inst, dst: u8, src: u8) -> Option<()> {
        if self.full.contains(&self.pair(&i.reads, src)?) {
            self.full.insert(self.pair(&i.writes, dst)?);
        }
        Some(())
    }

    fn handles(&self, i: &Inst) -> bool {
        let supported = if self.wave64 {
            matches!(
                i.name(),
                "s_cselect_b64" | "s_and_b64" | "s_andn2_b64" | "s_or_b64"
            )
        } else {
            matches!(
                i.name(),
                "s_cselect_b32" | "s_and_b32" | "s_andn2_b32" | "s_or_b32"
            )
        };
        // Ordinary scalar integer operations use these same Wave32 opcodes.
        supported
            && i.reads.iter().any(|&(reg, _)| match reg {
                Reg::S(EXEC) => true,
                Reg::S(code) => self
                    .pair(&i.reads, code)
                    .is_some_and(|k| self.flags.contains_key(&k)),
                _ => false,
            })
    }

    fn record(
        &mut self,
        i: &Inst,
        available: &mut HashSet<Value>,
        values: &Values,
        st: &Structured,
    ) -> Option<()> {
        let Fields::Sop {
            dst: Some(Operand::Scalar { code, dwords }),
            src,
            imm: None,
        } = &i.fields
        else {
            return None;
        };
        let [lhs, rhs] = src[..] else { return None };
        let width = if self.wave64 { 2 } else { 1 };
        if *code > VCC || !code.is_multiple_of(width) || *dwords != width {
            return None;
        }
        let words = usize::from(width);
        let pair = self.pair(&i.writes, *code)?;
        let result = *st.masks.get(&pair.0)?;
        if self.wave64 && st.highs.get(&pair.1) != Some(&pair.0) {
            return None;
        }
        let operand = |arg| {
            let Operand::Scalar { code, dwords } = arg else {
                return None;
            };
            if dwords != width || !code.is_multiple_of(width) || (code > VCC && code != EXEC) {
                return None;
            }
            let key = self.pair(&i.reads, code)?;
            if self.full.contains(&key) {
                return Some(Bool::TRUE);
            }
            available.contains(&key.0).then_some(())?;
            self.flags.get(&key).copied()
        };
        let a = operand(lhs)?;
        if i.name().starts_with("s_cselect_") {
            let flag = i.read(Reg::Scc)?;
            if a != Bool::TRUE
                || rhs != Operand::Const(128)
                || i.reads.len() != words + 1
                || i.writes.len() != words
                || !values.uniform.contains(&flag)
                || !available.contains(&flag)
                || st.bools.node(result)? != (Atom::Uniform(flag), Bool::FALSE, Bool::TRUE)
            {
                return None;
            }
        } else {
            let b = operand(rhs)?;
            if i.writes.len() != words + 1 || i.write(Reg::Scc).is_none() {
                return None;
            }
            // Verify WinMac's result against the complete truth table, not
            // just its support. A meet that exhausts its budget rejects.
            for x in [false, true] {
                for y in [false, true] {
                    let expected = match i.name() {
                        "s_and_b64" | "s_and_b32" => x && y,
                        "s_andn2_b64" | "s_andn2_b32" => x && !y,
                        "s_or_b64" | "s_or_b32" => x || y,
                        _ => return None,
                    };
                    if st.bools.meet(&[(a, x), (b, y), (result, !expected)]) {
                        return None;
                    }
                }
            }
        }
        // Both words are defined together. Intersect availability at joins
        // just like comparisons, without ever making either word scalar data.
        available.insert(pair.0);
        self.flags.insert(pair, result);
        Some(())
    }

    fn polarity(i: &Inst) -> Option<bool> {
        match i.name() {
            "s_cbranch_vccnz" => Some(true),
            "s_cbranch_vccz" => Some(false),
            _ => None,
        }
    }

    fn candidate(i: &Inst, st: &Structured, when: Bool, wave64: bool) -> bool {
        if i.reads.len() != 1 + usize::from(wave64) || !i.writes.is_empty() {
            return false;
        }
        Self::polarity(i).is_some()
            && st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
    }

    fn branch(
        &self,
        i: &Inst,
        st: &Structured,
        block: usize,
        available: &HashSet<Value>,
    ) -> Option<()> {
        let nz = Self::polarity(i)?;
        let pair = self.pair(&i.reads, VCC)?;
        let mask = *self.flags.get(&pair)?;
        if !available.contains(&pair.0)
            || !st
                .bools
                .support(mask)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(v) if available.contains(v)))
        {
            return None;
        }
        let LaneExit::Branch { when, .. } = st.exits[block] else {
            return None;
        };
        mask_exit(st, block, mask, when, nz)
    }
}

// A repeated test may fold on the incoming paths. Neither direction of
// disagreement with the original mask is allowed on a reachable lane.
fn mask_exit(st: &Structured, block: usize, mask: Bool, when: Bool, nz: bool) -> Option<()> {
    for set in [false, true] {
        if st
            .bools
            .meet(&[(st.reach[block], true), (mask, set), (when, set != nz)])
        {
            return None;
        }
    }
    Some(())
}

struct Order {
    blocks: Vec<usize>,
    loops: Option<Loops>,
    masks: Option<UniformMasks>,
}

// Kahn order, not file order: forward progress need not mean increasing PC.
fn order(p: &Program, st: &Structured, allow_guards: bool) -> Result<Order, &'static str> {
    let mut pending: Vec<_> = p.blocks.iter().map(|b| b.preds.len()).collect();
    if pending.first() != Some(&0)
        || st.reach.first() != Some(&Bool::TRUE)
        || st.exits.len() != pending.len()
        || st.guards.len() != pending.len()
        || st.reach.len() != pending.len()
        || !st.discards.is_empty()
    {
        return Err("flow-cfg");
    }
    let guarded = st.guards.iter().flatten().any(Option::is_some);
    if guarded && !allow_guards {
        return Err("flow-guard");
    }
    let mut result = vec![0];
    let mut cursor = 0;
    while let Some(&block) = result.get(cursor) {
        cursor += 1;
        let b = &p.blocks[block];
        for next in b.exit.successors() {
            let count = pending.get_mut(next).ok_or("flow-cfg")?;
            *count = count.checked_sub(1).ok_or("flow-cfg")?;
            if *count == 0 {
                result.push(next);
            }
        }
    }
    let branch_error = if guarded {
        "flow-guard-branch"
    } else {
        "flow-branch"
    };
    let mut vcc = false;
    for (block, b) in p.blocks.iter().enumerate() {
        if st.guards[block].len() != b.insts.len()
            || b.preds.iter().any(|&pred| pred >= p.blocks.len())
        {
            return Err("flow-cfg");
        }
        // A synthetic jump block can be empty, with only its CFG edge.
        if matches!((b.exit, st.exits[block]), (Exit::Jump(x), LaneExit::Jump(y)) if x == y) {
            continue;
        }
        let last = b.insts.last().ok_or("flow-cfg")?;
        match (b.exit, st.exits[block]) {
            (Exit::End, LaneExit::End)
                if last.name() == "s_endpgm" && last.fields == (Fields::Sopp { imm: 0 }) => {}
            (
                Exit::Branch { taken, not_taken },
                LaneExit::Branch {
                    taken: t,
                    not_taken: f,
                    ..
                },
            ) if (taken, not_taken) == (t, f)
                && matches!(
                    last.name(),
                    "s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_scc0" | "s_cbranch_scc1"
                ) => {}
            (
                Exit::Branch { taken, not_taken },
                LaneExit::Branch {
                    taken: t,
                    not_taken: f,
                    when,
                },
            ) if (taken, not_taken) == (t, f)
                && allow_guards
                && UniformMasks::candidate(last, st, when, p.wave64) =>
            {
                vcc = true;
            }
            _ => return Err(branch_error),
        }
    }
    let masks = if vcc {
        Some(UniformMasks::new(p).ok_or(branch_error)?)
    } else {
        None
    };
    if result.len() == pending.len() {
        return Ok(Order {
            blocks: result,
            loops: None,
            masks,
        });
    }
    let (blocks, loops) = Loops::prove(p, st).ok_or(if guarded {
        "flow-guard-loop"
    } else {
        "flow-loop"
    })?;
    Ok(Order {
        blocks,
        loops: Some(loops),
        masks,
    })
}

// A reducible graph becomes a DAG when we omit edges to dominating headers.
// Keep those edges in the exported graph and in every phi's argument list.
struct Loops {
    rank: Vec<usize>,
    parent: Vec<usize>,
}

impl Loops {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        while self.rank[b] > self.rank[a] {
            b = self.parent[b];
        }
        a == b
    }

    // A loop may narrow and restore EXEC. A join of such masks needs no
    // runtime phi only if all edges bring the same resolved function. Check
    // both halves on each edge. Never admit a symbolic mask as scalar data.
    fn control(p: &Program, st: &Structured, id: usize) -> Option<()> {
        let b = &p.blocks[id];
        let mut low = None;
        let mut high = None;
        for phi in &b.phis {
            match phi.reg {
                Reg::V(_) | Reg::S(0..=105) => (),
                Reg::S(EXEC) => low = Some(phi),
                Reg::S(127) if p.wave64 => high = Some(phi),
                _ => return None,
            }
        }
        if p.wave64
            && (low.is_some() != high.is_some()
                || b.insts.iter().any(|i| {
                    i.write(Reg::S(EXEC)).is_some() != i.write(Reg::S(EXEC + 1)).is_some()
                }))
        {
            return None;
        }
        if let Some(lo) = low {
            let mask = st.masks.get(&lo.value)?;
            if !st
                .bools
                .support(*mask)
                .iter()
                .all(|atom| matches!(atom, Atom::Uniform(_) | Atom::Lane(_)))
                || lo
                    .args
                    .iter()
                    .any(|arg| st.masks.get(arg).or_else(|| st.joined.get(arg)) != Some(mask))
            {
                return None;
            }
            if let Some(hi) = high
                && (st.highs.get(&hi.value) != Some(&lo.value)
                    || hi
                        .args
                        .iter()
                        .zip(&lo.args)
                        .any(|(h, l)| st.highs.get(h) != Some(l)))
            {
                return None;
            }
        }
        let LaneExit::Branch { when, .. } = st.exits[id] else {
            return Some(());
        };
        let last = b.insts.last()?;
        match last.name() {
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let flag = Atom::Uniform(last.read(Reg::Scc)?);
                let (lo, hi) = if last.name() == "s_cbranch_scc1" {
                    (Bool::FALSE, Bool::TRUE)
                } else {
                    (Bool::TRUE, Bool::FALSE)
                };
                (st.bools.node(when)? == (flag, lo, hi)).then_some(())
            }
            "s_cbranch_execz" | "s_cbranch_execnz" => {
                let low = last.read(Reg::S(EXEC))?;
                if p.wave64 && st.highs.get(&last.read(Reg::S(EXEC + 1))?) != Some(&low) {
                    return None;
                }
                mask_exit(
                    st,
                    id,
                    *st.masks.get(&low)?,
                    when,
                    last.name() == "s_cbranch_execnz",
                )
            }
            // export() verifies the mask producer with dominating comparisons.
            "s_cbranch_vccz" | "s_cbranch_vccnz" => Some(()),
            _ => None,
        }
    }

    fn prove(p: &Program, st: &Structured) -> Option<(Vec<usize>, Self)> {
        let count = p.blocks.len();
        let mut seen = vec![false; count];
        let mut work = vec![(0, false)];
        let mut blocks = Vec::with_capacity(count);
        while let Some((id, finish)) = work.pop() {
            if finish {
                blocks.push(id);
            } else if !std::mem::replace(seen.get_mut(id)?, true) {
                let b = &p.blocks[id];
                Self::control(p, st, id)?;
                work.push((id, true));
                work.extend(b.exit.successors().into_iter().map(|next| (next, false)));
            }
        }
        if blocks.len() != count {
            return None;
        }
        blocks.reverse();
        let mut rank = vec![0; count];
        for (index, &id) in blocks.iter().enumerate() {
            rank[id] = index;
        }
        // Intersect dominator paths in the forward DAG. This is sufficient
        // only if every omitted edge then goes to an ancestor (checked below).
        let mut parent = vec![0; count];
        for &id in &blocks[1..] {
            let mut forward = p.blocks[id]
                .preds
                .iter()
                .copied()
                .filter(|&pred| rank[pred] < rank[id]);
            let mut common = forward.next()?;
            for mut pred in forward {
                while common != pred {
                    if rank[common] > rank[pred] {
                        common = parent[common];
                    } else {
                        pred = parent[pred];
                    }
                }
            }
            parent[id] = common;
        }
        let loops = Self { rank, parent };
        for (id, b) in p.blocks.iter().enumerate() {
            for next in b.exit.successors() {
                if loops.rank[next] <= loops.rank[id] && !loops.dominates(next, id) {
                    return None;
                }
            }
        }
        Some((blocks, loops))
    }

    // An initialized forward input is not proof of the next iteration.
    // Check each admitted phi against the completed data set and require
    // its source definition to be available at the corresponding edge.
    fn validate(&self, p: &Program, values: &Values) -> Option<()> {
        // Position zero is block entry; a result is available only after
        // its instruction, including the implicit old-VGPR reads of guards.
        let mut defs = HashMap::new();
        for &(reg, v) in &p.inputs {
            defs.insert(v, (reg, 0, 0));
        }
        for (id, b) in p.blocks.iter().enumerate() {
            for phi in &b.phis {
                defs.insert(phi.value, (phi.reg, id, 0));
            }
            for (index, i) in b.insts.iter().enumerate() {
                for &(reg, v) in &i.writes {
                    defs.insert(v, (reg, id, index + 1));
                }
            }
        }
        for (id, b) in p.blocks.iter().enumerate() {
            for phi in &b.phis {
                let data = values.data.contains(&phi.value);
                for (&arg, &pred) in phi.args.iter().zip(&b.preds) {
                    let &(reg, origin, _) = defs.get(&arg)?;
                    if reg != phi.reg
                        || (data && !values.data.contains(&arg))
                        || !self.dominates(origin, pred)
                    {
                        return None;
                    }
                }
            }
            for (index, i) in b.insts.iter().enumerate() {
                for &(reg, v) in &i.reads {
                    let &(src, origin, ready) = defs.get(&v)?;
                    if reg != src || !self.dominates(origin, id) || (origin == id && ready > index)
                    {
                        return None;
                    }
                }
            }
        }
        Some(())
    }
}

// Descriptor bits, saved masks, unused SCC results and uninitialized inputs
// are deliberately absent. They cannot escape through a phi or a data use.
#[derive(Default)]
struct Values {
    fp32: bool,
    data: HashSet<Value>,
    tables: HashSet<Value>,
    // Low comparison SSA -> high SSA, if any. Require the exact pair at uses.
    lanes: HashMap<Value, Option<Value>>,
    guarded_lanes: HashMap<Value, Bool>,
    uniform: HashSet<Value>,
    saved: HashMap<Value, Option<Value>>,
}

impl Values {
    // Atom::Lane denotes the raw compare; a direct mask consumer reads
    // EXEC & raw. Verify equality when enabled and zero otherwise, even
    // when the guard has been simplified on the incoming paths.
    fn guarded_compare(
        &mut self,
        st: &Structured,
        reach: Bool,
        guard: Bool,
        low: Value,
    ) -> Option<()> {
        if let Some(high) = self.lanes.get(&low)?
            && st.highs.get(high) != Some(&low)
        {
            return None;
        }
        let mask = *st.masks.get(&low)?;
        if st
            .bools
            .meet(&[(reach, true), (guard, false), (mask, true)])
        {
            return None;
        }
        for bit in [false, true] {
            let facts = [(reach, true), (guard, true), (mask, bit)];
            if st.bools.meet(&facts) && st.bools.decides(&facts, Atom::Lane(low)) != Some(bit) {
                return None;
            }
        }
        self.guarded_lanes.insert(low, guard);
        Some(())
    }

    // Prove every decision path that consults a raw atom implies the
    // producer guard. Walk the two ordered diagrams together. Variables
    // only in the guard must be safe both ways. Bound the product graph.
    fn protected(
        st: &Structured,
        reach: Bool,
        test: Bool,
        atoms: &[Atom],
        target: Atom,
        guard: Bool,
    ) -> bool {
        if !st.bools.meet(&[(reach, true), (guard, false)]) {
            return true;
        }
        let rank: HashMap<_, _> = atoms.iter().enumerate().map(|(j, &a)| (a, j)).collect();
        let mut pending = vec![(test, guard)];
        let mut seen = HashSet::new();
        while let Some((node, gate)) = pending.pop() {
            if gate == Bool::TRUE || !seen.insert((node, gate)) {
                continue;
            }
            let Some((atom, lo, hi)) = st.bools.node(node) else {
                continue;
            };
            if atom == target || seen.len() > 4096 {
                return false;
            }
            if rank[&atom] > rank[&target] {
                continue;
            }
            match st.bools.node(gate) {
                Some((g, no, yes)) if g == atom => pending.extend([(lo, no), (hi, yes)]),
                Some((g, no, yes)) if rank.get(&g).is_none_or(|&j| j < rank[&atom]) => {
                    pending.extend([(node, no), (node, yes)])
                }
                _ => pending.extend([(lo, gate), (hi, gate)]),
            }
        }
        true
    }

    fn predicate(
        &self,
        st: &Structured,
        reach: Bool,
        test: Bool,
        defined: &HashSet<Value>,
    ) -> Option<()> {
        let atoms = st.bools.support(test);
        for &atom in &atoms {
            match atom {
                Atom::Lane(v) if defined.contains(&v) && self.lanes.contains_key(&v) => {
                    if let Some(&guard) = self.guarded_lanes.get(&v)
                        && !Self::protected(st, reach, test, &atoms, atom, guard)
                    {
                        return None;
                    }
                }
                Atom::Uniform(v) if defined.contains(&v) && self.uniform.contains(&v) => (),
                _ => return None,
            }
        }
        Some(())
    }

    // Check before vector() or memory() defines any results. An address or
    // ALU operand may alias a destination. The read is still its old value.
    fn guarded_write(&self, i: &Inst, vgprs: u16) -> Result<(), &'static str> {
        let dst = match &i.fields {
            // vector() checks the complete scalar mask destination. Verify
            // the masked result separately after its SSA ID is known.
            Fields::Valu(_) if i.name().starts_with("v_cmp") => return Ok(()),
            Fields::Valu(v) if i.name().starts_with("v_") && i.writes.len() == 1 => v.dst,
            Fields::Buffer { data, .. } if i.name().starts_with("buffer_load_") => *data,
            Fields::Image { data, .. } if i.name() == "image_load" => Some(*data),
            // memory() still checks the exact opcode, operands and binding.
            Fields::Buffer { .. }
                if i.name().starts_with("buffer_store_") && i.writes.is_empty() =>
            {
                return Ok(());
            }
            Fields::Image { .. } if i.name() == "image_store" && i.writes.is_empty() => {
                return Ok(());
            }
            _ => return Err(i.name()),
        };
        let Some(Operand::Vector { reg, dwords }) = dst else {
            return Err("flow-guard-write");
        };
        Self::vgpr_range(i, reg, dwords, vgprs).ok_or("flow-guard-write")?;
        for &(dst, _) in &i.writes {
            if !i.read(dst).is_some_and(|old| self.data.contains(&old)) {
                return Err("flow-guard-old");
            }
        }
        Ok(())
    }

    fn vgpr_range(i: &Inst, reg: u8, dwords: u8, vgprs: u16) -> Option<()> {
        if !(1..=4).contains(&dwords)
            || i.writes.len() != usize::from(dwords)
            || u16::from(reg) + u16::from(dwords) > vgprs
        {
            return None;
        }
        for (j, &(dst, _)) in (0..dwords).zip(&i.writes) {
            if dst != Reg::V(reg.checked_add(j)?) {
                return None;
            }
        }
        Some(())
    }

    fn load_results(
        &mut self,
        r: &mut Record,
        i: &Inst,
        reg: u8,
        dwords: u8,
        vgprs: u16,
    ) -> Option<()> {
        Self::vgpr_range(i, reg, dwords, vgprs)?;
        for (dst, &(_, value)) in r.dst.iter_mut().zip(&i.writes) {
            self.data.insert(value);
            *dst = value.0;
        }
        Some(())
    }

    fn operand(&self, i: &Inst, o: Operand) -> Option<u64> {
        if let Some(reg) = reg(o)
            && !self.data.contains(&i.read(reg)?)
        {
            return None;
        }
        match o {
            Operand::Const(k @ 241..=247) => {
                let f = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][usize::from(k - 240)];
                Some((1u64 << 32) | u64::from(f.to_bits()))
            }
            _ => read(i, o),
        }
    }

    fn arguments(&self, r: &mut Record, i: &Inst, src: &[Operand], count: usize) -> Option<()> {
        if src.len() != count {
            return None;
        }
        for (d, &o) in r.src.iter_mut().zip(src) {
            *d = self.operand(i, o)?;
        }
        r.width = count as u32;
        Some(())
    }

    fn result(&mut self, r: &mut Record, i: &Inst, reg: Reg) -> Option<()> {
        let v = i.write(reg)?;
        r.dst[0] = v.0;
        self.data.insert(v);
        Some(())
    }
}

fn comparison(name: &str) -> bool {
    matches!(
        name,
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
    )
}

fn vector(i: &Inst, v: &Valu, wave64: bool, values: &mut Values, r: &mut Record) -> Option<()> {
    let name = i.name();
    let test = name
        .strip_prefix("v_cmp_")
        .or_else(|| name.strip_prefix("v_cmpx_"));
    // These opcodes consume raw SSA words, including SGPRs and inline
    // constants. Only explicit floating-point inputs can take modifiers.
    let fp = match name {
        "v_cvt_f32_i32" | "v_cvt_f32_u32" => Some((1, 0)),
        "v_cvt_i32_f32" | "v_cvt_u32_f32" => Some((1, 1)),
        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
        | "v_fmac_f32" => Some((2, 3)),
        "v_fma_f32" | "v_med3_f32" | "v_min3_f32" | "v_max3_f32" => Some((3, 7)),
        "v_max_f32" | "v_min_f32" => Some((2, 3)),
        _ if matches!(
            test,
            Some(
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
            )
        ) =>
        {
            Some((2, 3))
        }
        _ => None,
    };
    let allowed = fp.map_or(0, |(_, mask)| mask);
    if *v
        != (Valu {
            dst: v.dst,
            src: v.src.clone(),
            abs: v.abs & allowed,
            neg: v.neg & allowed,
            ..Default::default()
        })
    {
        return None;
    }
    if let Some((arity, _)) = fp {
        values.fp32 = true;
        r.table = v.abs.into();
        r.offset = v.neg.into();
        if test.is_none() {
            let dst @ Reg::V(_) = reg(v.dst?)? else {
                return None;
            };
            values.arguments(r, i, &v.src, arity)?;
            if name == "v_fmac_f32" {
                // The accumulator is a real input, not a masked-write dependency.
                r.src[2] = values.operand(i, v.dst?)?;
                r.width = 3;
            }
            return values.result(r, i, dst);
        }
    }
    let words = if wave64 { 2 } else { 1 };
    if let Some(test) = test {
        let Operand::Scalar { code, dwords } = v.dst? else {
            return None;
        };
        if (fp.is_none() && !comparison(test))
            || dwords != words
            || (code == EXEC) != name.starts_with("v_cmpx_")
            || (code > VCC && code != EXEC)
            || !code.is_multiple_of(words)
            || i.writes.len() != usize::from(words)
            || !i
                .writes
                .iter()
                .map(|x| x.0)
                .eq((0..words).map(|j| Reg::S(code + j)))
        {
            return None;
        }
        values.arguments(r, i, &v.src, 2)?;
        let low = i.write(Reg::S(code))?;
        let high = if wave64 {
            Some(i.write(Reg::S(code + 1))?)
        } else {
            None
        };
        values.lanes.insert(low, high);
        r.dst[0] = low.0;
        return Some(());
    }
    let dst @ Reg::V(_) = reg(v.dst?)? else {
        return None;
    };
    if name == "v_cndmask_b32" {
        let [a, b, Operand::Scalar { code, dwords }] = v.src[..] else {
            return None;
        };
        if dwords != words || code > VCC || !code.is_multiple_of(words) {
            return None;
        }
        let low = i.read(Reg::S(code))?;
        let high = if wave64 {
            Some(i.read(Reg::S(code + 1))?)
        } else {
            None
        };
        if values.lanes.get(&low) != Some(&high) {
            return None;
        }
        r.src[0] = values.operand(i, a)?;
        r.src[1] = values.operand(i, b)?;
        r.src[2] = low.0.into();
        r.width = 3;
    } else {
        let arity = match name {
            "v_mov_b32" | "v_not_b32" | "v_bfrev_b32" => 1,
            "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" | "v_mul_lo_u32"
            | "v_mul_hi_u32" | "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_lshlrev_b32"
            | "v_lshrrev_b32" | "v_ashrrev_i32" | "v_min_u32" | "v_max_u32" | "v_min_i32"
            | "v_max_i32" => 2,
            "v_add3_u32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32"
            | "v_and_or_b32" | "v_or3_b32" | "v_bfe_u32" | "v_bfi_b32" => 3,
            _ => return None,
        };
        values.arguments(r, i, &v.src, arity)?;
    }
    values.result(r, i, dst)
}

// Only save/restore a complete EXEC, or narrow it with a comparison.
// WinMac has already propagated these operations into exits and guards.
// Never let an SGPR used for a saved mask become an integer by accident.
fn mask(
    i: &Inst,
    wave64: bool,
    values: &mut Values,
    masks: Option<&mut UniformMasks>,
) -> Option<()> {
    let Fields::Sop {
        dst: Some(Operand::Scalar { code: dst, dwords }),
        src,
        imm: None,
    } = &i.fields
    else {
        return None;
    };
    let [
        Operand::Scalar {
            code: src,
            dwords: width,
        },
    ] = src[..]
    else {
        return None;
    };
    if *dwords != width || width != if wave64 { 2 } else { 1 } {
        return None;
    }
    let low = i.read(Reg::S(src))?;
    let high = if wave64 {
        Some(i.read(Reg::S(src.checked_add(1)?))?)
    } else {
        None
    };
    let copy_from = match i.name() {
        "s_mov_b32" | "s_mov_b64" if *dst == EXEC && values.saved.get(&low) == Some(&high) => src,
        "s_mov_b32" | "s_mov_b64" if src == EXEC && *dst <= VCC => EXEC,
        "s_and_saveexec_b32" | "s_and_saveexec_b64"
            if *dst <= VCC && values.lanes.get(&low) == Some(&high) =>
        {
            EXEC
        }
        _ => return None,
    };
    if let Some(masks) = masks {
        masks.copy_exec(i, *dst, copy_from)?;
    }
    if *dst == EXEC {
        return Some(());
    }
    let saved = i.write(Reg::S(*dst))?;
    let high = if wave64 {
        Some(i.write(Reg::S(dst + 1))?)
    } else {
        None
    };
    values.saved.insert(saved, high);
    Some(())
}

fn scalar(i: &Inst, values: &mut Values, r: &mut Record) -> Option<()> {
    let Fields::Sop { dst, src, imm } = &i.fields else {
        return None;
    };
    let name = i.name();
    if let Some(test) = name
        .strip_prefix("s_cmp_")
        .or_else(|| name.strip_prefix("s_cmpk_"))
    {
        if !comparison(test) || dst.is_some() {
            return None;
        }
        match (name.starts_with("s_cmpk_"), imm, src.as_slice()) {
            (false, None, _) => values.arguments(r, i, src, 2)?,
            (true, Some(k), [lhs @ Operand::Scalar { .. }]) => {
                let bits = if test.ends_with("_i32") {
                    *k as i16 as i32 as u32
                } else {
                    u32::from(*k)
                };
                r.width = 2;
                r.src[0] = values.operand(i, *lhs)?;
                r.src[1] = (1u64 << 32) | u64::from(bits);
            }
            _ => return None,
        }
        let cond = i.write(Reg::Scc)?;
        values.uniform.insert(cond);
        r.dst[0] = cond.0;
        return Some(());
    }
    let dst @ Reg::S(_) = reg((*dst)?)? else {
        return None;
    };
    if let Some(k) = imm {
        if name != "s_movk_i32" || !src.is_empty() {
            return None;
        }
        r.src[0] = (1u64 << 32) | u64::from(*k as i16 as i32 as u32);
        r.width = 1;
    } else {
        let count = match name {
            "s_mov_b32" | "s_not_b32" | "s_brev_b32" => 1,
            "s_mul_i32" | "s_add_i32" | "s_sub_i32" | "s_add_u32" | "s_sub_u32" | "s_and_b32"
            | "s_or_b32" | "s_xor_b32" | "s_lshr_b32" | "s_lshl_b32" | "s_ashr_i32"
            | "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" | "s_bfe_u32"
            | "s_cselect_b32" => 2,
            _ => return None,
        };
        values.arguments(r, i, src, count)?;
        if name == "s_cselect_b32" {
            let flag = i.read(Reg::Scc)?;
            if !values.uniform.contains(&flag) {
                return None;
            }
            r.src[2] = flag.0.into();
            r.width = 3;
        }
    }
    values.result(r, i, dst)
}

// A descriptor load is folded only at a static binding. Require the precise
// reaching definitions and an unambiguous layout entry for that SRV,
// CBV or UAV. The whole-program check in export excludes read/write UAVs.
fn descriptor(
    n: &NativeProgram,
    p: &Program,
    res: &Resources,
    i: &Inst,
    base: Operand,
    r: &mut Record,
    store: bool,
) -> Option<ResourceType> {
    let site = (r.block as usize, r.index as usize);
    let Operand::Scalar { code, dwords } = base else {
        return None;
    };
    let load_name = match (&i.fields, dwords) {
        (Fields::Image { .. }, 8) => "s_load_dwordx8",
        (Fields::Smem { .. } | Fields::Buffer { .. }, 4) => "s_load_dwordx4",
        _ => return None,
    };
    let kind = if store {
        ResourceType::Uav
    } else {
        ResourceType::Srv
    };
    binding(r, n, res, site, kind, dwords)?;
    let d = res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)?;
    let Source::Loaded { load, first: 0 } = d.source else {
        return None;
    };
    let producer = p.blocks.get(load.0)?.insts.get(load.1)?;
    if producer.name() != load_name || producer.writes.len() != usize::from(dwords) {
        return None;
    }
    for j in 0..dwords {
        if i.read(Reg::S(code.checked_add(j)?))? != producer.writes[j as usize].1 {
            return None;
        }
    }
    let (_, a) = res.scalar.iter().find(|(s, _)| *s == load)?;
    let root = n.layout.get(a.param)?;
    let u = n.used.iter().find(|u| {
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
    if root.sgprs != 1
        || slots.next().is_some()
        || slot.sgprs != 1
        || slot.base_register != u.lower_bound
        || !(u.kind == kind
            || (!store && u.kind == ResourceType::Uav)
            || (!store && matches!(i.fields, Fields::Smem { .. }) && u.kind == ResourceType::Cbv))
    {
        return None;
    }
    Some(u.kind)
}

// XY can be contiguous or two independent VGPR operands. Resolve both
// before defining any result: a sample can overwrite its own coordinates.
fn image_xy(addr: &[Operand], i: &Inst, values: &Values, r: &mut Record) -> Option<()> {
    let (x, y) = match addr {
        [Operand::Vector { reg: x, dwords: 2 }] => (*x, x.checked_add(1)?),
        [
            Operand::Vector { reg: x, dwords: 1 },
            Operand::Vector { reg: y, dwords: 1 },
        ] => (*x, *y),
        _ => return None,
    };
    for (axis, reg) in [x, y].into_iter().enumerate() {
        r.src[axis] = values.operand(i, Operand::Vector { reg, dwords: 1 })?;
    }
    Some(())
}

fn memory(
    n: &NativeProgram,
    p: &Program,
    res: &Resources,
    i: &Inst,
    values: &mut Values,
    r: &mut Record,
) -> Option<bool> {
    match &i.fields {
        Fields::Smem {
            data: Some(Operand::Scalar { code, dwords }),
            base,
            offset,
            soffset,
            cache,
        } if matches!(
            (i.name(), *dwords),
            ("s_buffer_load_dword", 1)
                | ("s_buffer_load_dwordx2", 2)
                | ("s_buffer_load_dwordx4", 4)
                | ("s_buffer_load_dwordx8", 8)
                | ("s_buffer_load_dwordx16", 16)
        ) && *offset >= 0
            && offset % 4 == 0
            && *cache == Default::default() =>
        {
            let kind = descriptor(n, p, res, i, *base, r, false)?;
            if *dwords > 4 {
                let static_cbv = kind == ResourceType::Cbv && *soffset == pixel_ops::s(125, 1);
                if !(n.stage == HwStage::Vs || (n.stage == HwStage::Cs && static_cbv)) {
                    return None;
                }
            }
            // Resolve before defining the result: the offset register may
            // also be the first destination of this very load.
            match *soffset {
                Operand::Scalar {
                    code: 125,
                    dwords: 1,
                } => {}
                Operand::Scalar {
                    code: 0..=105,
                    dwords: 1,
                } => {
                    r.src[0] = values.operand(i, *soffset)?;
                    r.packed_xy = 1;
                }
                _ => return None,
            }
            r.displacement = *offset as u32;
            r.width = (*dwords).into();
            for j in 0..*dwords {
                let code = code.checked_add(j)?;
                if code > 105 {
                    return None;
                }
                // Wide reads use graph writes in register order, not
                // arithmetic on SSA numbers. Keep the first four in dst.
                let &(reg, value) = i.writes.get(j as usize)?;
                if reg != Reg::S(code) || i.writes.len() != usize::from(*dwords) {
                    return None;
                }
                values.data.insert(value);
                if let Some(dst) = r.dst.get_mut(j as usize) {
                    *dst = value.0;
                }
            }
            Some(false)
        }
        Fields::Image {
            data: Operand::Vector { reg, dwords },
            addr,
            rsrc,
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
        } if *cache == Default::default() => {
            let store = match (i.name(), *dmask, *dwords) {
                ("image_load", 1, 1)
                | ("image_load", 3, 2)
                | ("image_load", 7, 3)
                | ("image_load", 15, 4) => false,
                ("image_store", 15, 4) if i.writes.is_empty() => true,
                _ => return None,
            };
            descriptor(n, p, res, i, *rsrc, r, store)?;
            image_xy(addr, i, values, r)?;
            r.width = (*dwords).into();
            if store {
                let source = |reg| values.operand(i, Operand::Vector { reg, dwords: 1 });
                for j in 0..4 {
                    r.src[2 + usize::from(j)] = source(reg.checked_add(j)?)?;
                }
            } else {
                values.load_results(r, i, *reg, *dwords, n.vgprs)?;
            }
            Some(store)
        }
        Fields::Buffer {
            data: Some(Operand::Vector { reg, dwords }),
            addr,
            rsrc,
            soffset: Operand::Const(128),
            offset,
            offen,
            idxen,
            format: None,
            lds: false,
            tfe: false,
            cache,
        } if !(*offen && *idxen)
            && *offset % 4 == 0
            && (1..=4).contains(dwords)
            && *cache == Default::default() =>
        {
            let store = match (i.name(), *dwords) {
                ("buffer_load_dword" | "buffer_load_format_x", 1)
                | ("buffer_load_dwordx2", 2)
                | ("buffer_load_dwordx3", 3)
                | ("buffer_load_dwordx4", 4) => false,
                ("buffer_store_dword", 1)
                | ("buffer_store_dwordx2", 2)
                | ("buffer_store_dwordx3", 3)
                | ("buffer_store_dwordx4" | "buffer_store_format_xyzw", 4) => true,
                _ => return None,
            };
            descriptor(n, p, res, i, *rsrc, r, store)?;
            if (*offen && r.stride != 1)
                || (*idxen && (r.stride == 0 || !r.stride.is_multiple_of(4)))
                || (i.name().contains("_format_") && (r.stride != 4 || *offset != 0))
                || (store && !i.writes.is_empty())
            {
                return None;
            }
            r.width = (*dwords).into();
            r.displacement = (*offset).into();
            r.src[0] = if *offen || *idxen {
                values.operand(i, *addr)?
            } else {
                1u64 << 32
            };
            if store {
                for j in 0..*dwords {
                    r.src[1 + usize::from(j)] =
                        values.operand(i, pixel_ops::v(reg.checked_add(j)?))?;
                }
            } else {
                values.load_results(r, i, *reg, *dwords, n.vgprs)?;
            }
            Some(store)
        }
        _ => None,
    }
}

fn roots(
    n: &NativeProgram,
    res: &Resources,
    values: &mut Values,
    out: &mut Vec<Record>,
) -> Option<()> {
    for &(v, param, word) in &res.params {
        let root = n.layout.get(param)?;
        let mut r = Record::new(match root.root {
            RootType::Constants => {
                values.data.insert(v);
                "constant"
            }
            RootType::Table if word == 0 && root.sgprs == 1 => {
                values.tables.insert(v);
                "table"
            }
            _ => return None,
        })?;
        r.dst[0] = v.0;
        r.table = u32::from(root.user_data).checked_add(word)?;
        out.push(r);
    }
    Some(())
}

pub(super) fn export(
    n: &NativeProgram,
    p: &Program,
    st: &Structured,
    res: &Resources,
    report: &mut Report,
) -> Option<Vec<Record>> {
    report.reason = "flow-geometry";
    let StageIo::Cs(cs) = &n.io else { return None };
    let [threads, rows, depth] = cs.threads;
    if n.stage != HwStage::Cs
        || p.thread_counts
        || p.wave64 != n.wave64
        || !(1..=1024).contains(&threads.checked_mul(rows)?.checked_mul(depth)?)
    {
        return None;
    }
    let Order {
        blocks,
        loops,
        mut masks,
    } = order(p, st, true)
        .inspect_err(|&reason| report.reason = reason)
        .ok()?;
    let mut header = Record::new("compute_flow")?;
    header.displacement = u32::from(loops.is_some());
    header.width = threads;
    header.stride = rows;
    header.offset = depth;
    let mut out = vec![header];
    let mut values = Values::default();
    report.reason = "flow-input";
    let io = io::raise(p, n).ok()?;
    for (v, input) in io.inputs {
        let mut r = Record::new(match input {
            io::Input::GroupId(0) => "group",
            io::Input::GroupId(1) => "group_y",
            io::Input::GroupId(2) => "group_z",
            io::Input::ThreadIdInGroup(0) => "local",
            io::Input::ThreadIdInGroup(1) => "local_y",
            io::Input::ThreadIdInGroup(2) => "local_z",
            _ => return None,
        })?;
        r.dst[0] = v.0;
        values.data.insert(v);
        out.push(r);
    }
    roots(n, res, &mut values, &mut out)?;
    // BDD atoms must be materialized comparisons on every incoming path.
    let mut defined = vec![HashSet::<Value>::new(); p.blocks.len()];
    let mut access = HashMap::new();
    for block in blocks {
        let b = &p.blocks[block];
        let mut conditions = HashSet::new();
        let forward = |pred: usize| {
            loops
                .as_ref()
                .is_none_or(|cfg| cfg.rank[pred] < cfg.rank[block])
        };
        let mut incoming = b.preds.iter().copied().filter(|&pred| forward(pred));
        if let Some(first) = incoming.next() {
            conditions.clone_from(&defined[first]);
            for pred in incoming {
                conditions.retain(|v| defined[pred].contains(v));
            }
        }
        let uniform = |test| {
            st.bools
                .support(test)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
        };
        // A lane-dependent edge cannot select a scalar: hardware SGPRs
        // are shared even when only some lanes execute the predecessor.
        for phi in &b.phis {
            if phi.args.len() != b.preds.len() || phi.args.is_empty() {
                return None;
            }
            // Provisional loop data: forward edges must already be initialized.
            // Backedge operands are checked after all definitions are known.
            if phi
                .args
                .iter()
                .zip(&b.preds)
                .all(|(v, &pred)| !forward(pred) || values.data.contains(v))
                && (matches!(phi.reg, Reg::V(_))
                    || matches!(phi.reg, Reg::S(0..=105))
                        && b.preds.iter().all(|&pred| {
                            uniform(st.reach[pred])
                                && match st.exits[pred] {
                                    LaneExit::Branch { when, .. } => uniform(when),
                                    _ => true,
                                }
                        }))
            {
                values.data.insert(phi.value);
            }
        }
        for (index, i) in b.insts.iter().enumerate() {
            if let Some(guard) = st.guards[block][index] {
                report.reason = "flow-guard-predicate";
                values.predicate(st, st.reach[block], guard, &conditions)?;
                values
                    .guarded_write(i, n.vgprs)
                    .inspect_err(|&reason| report.reason = reason)
                    .ok()?;
            }
            report.reason = i.name();
            let mut r = Record::new(i.name())?;
            r.block = block as u32;
            r.index = index as u32;
            match &i.fields {
                Fields::Sopp { .. }
                    if index + 1 == b.insts.len() && UniformMasks::polarity(i).is_some() =>
                {
                    report.reason = "flow-branch";
                    masks.as_ref()?.branch(i, st, block, &conditions)?;
                    continue;
                }
                Fields::Sop { .. } if masks.as_ref().is_some_and(|m| m.handles(i)) => {
                    report.reason = "flow-branch";
                    masks.as_mut()?.record(i, &mut conditions, &values, st)?;
                    continue;
                }
                Fields::Sopp { .. }
                    if index + 1 == b.insts.len()
                        && matches!(
                            (i.name(), b.exit),
                            ("s_branch", Exit::Jump(_))
                                | ("s_endpgm", Exit::End)
                                | (
                                    "s_cbranch_execz"
                                        | "s_cbranch_execnz"
                                        | "s_cbranch_scc0"
                                        | "s_cbranch_scc1",
                                    Exit::Branch { .. }
                                )
                        ) =>
                {
                    continue;
                }
                Fields::Smem {
                    data: Some(Operand::Scalar { dwords: 4 | 8, .. }),
                    base: Operand::Scalar { dwords: 2, .. },
                    soffset:
                        Operand::Scalar {
                            code: 125,
                            dwords: 1,
                        },
                    cache,
                    ..
                } if matches!(i.name(), "s_load_dwordx4" | "s_load_dwordx8")
                    && *cache == Default::default() =>
                {
                    if !res.descriptors.iter().any(
                        |d| matches!(d.source,Source::Loaded{load,first:0} if load==(block,index)),
                    ) {
                        return None;
                    }
                    continue;
                }
                Fields::Smem { .. } | Fields::Buffer { .. } | Fields::Image { .. } => {
                    let store = memory(n, p, res, i, &mut values, &mut r)?;
                    // Match backend view identity, not descriptor load site.
                    // Reject either access order, even on disjoint CFG arms.
                    let mode = (store, matches!(i.fields, Fields::Image { .. }));
                    if *access.entry((r.table, r.offset)).or_insert(mode) != mode {
                        report.reason = "flow-read-write";
                        return None;
                    }
                }
                Fields::Valu(v) => vector(i, v, n.wave64, &mut values, &mut r)?,
                Fields::Sop {
                    dst: Some(dst),
                    src,
                    imm: None,
                } if i.name() == "s_mov_b32"
                    && src.len() == 1
                    && reg(src[0])
                        .and_then(|s| i.read(s))
                        .is_some_and(|v| values.tables.contains(&v)) =>
                {
                    // Pointer copies are only available to resource tracking.
                    values.tables.insert(i.write(reg(*dst)?)?);
                    continue;
                }
                Fields::Sop {
                    dst:
                        Some(Operand::Scalar {
                            code: 125,
                            dwords: 1,
                        }),
                    ..
                } if i.name() == "s_mov_b32" && i.writes.is_empty() => continue,
                Fields::Sop { dst, src, .. }
                    if matches!(
                        i.name(),
                        "s_mov_b64" | "s_and_saveexec_b64" | "s_and_saveexec_b32"
                    ) || (i.name() == "s_mov_b32"
                        && (matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                            || matches!(src.first(), Some(Operand::Scalar { code: 126, .. })))) =>
                {
                    // Restoring EXEC before reconvergence can re-enable lanes that
                    // never took this edge. A per-lane Metal branch cannot do so.
                    if matches!(dst, Some(Operand::Scalar { code: 126, .. }))
                        && !uniform(st.reach[block])
                    {
                        return None;
                    }
                    mask(i, n.wave64, &mut values, masks.as_mut())?;
                    continue;
                }
                Fields::Sop { .. } => scalar(i, &mut values, &mut r)?,
                _ => return None,
            }
            // Direct consumers bypass the branch BDD, but still need the
            // comparison on every path (not a previous loop iteration).
            if matches!(i.name(), "v_cndmask_b32" | "s_cselect_b32")
                && !conditions.contains(&Value(u32::try_from(r.src[2]).ok()?))
            {
                report.reason = "flow-condition";
                return None;
            }
            if i.name().starts_with("s_cmp") || i.name().starts_with("v_cmp") {
                let low = Value(r.dst[0]);
                if let Some(guard) = st.guards[block][index] {
                    report.reason = "flow-guard-compare";
                    values.guarded_compare(st, st.reach[block], guard, low)?;
                }
                conditions.insert(low);
            }
            out.push(r);
        }
        if let LaneExit::Branch { when, .. } = st.exits[block] {
            report.reason = "flow-condition";
            values.predicate(st, st.reach[block], when, &conditions)?;
        }
        defined[block] = conditions;
    }
    if let Some(cfg) = loops {
        report.reason = "flow-phi";
        cfg.validate(p, &values)?;
    }
    out[0].packed_xy = u32::from(values.fp32);
    report.reason = "flow-store";
    // Export in original site order even if PC and topological orders differ.
    let first = out.partition_point(|r| r.block == u32::MAX);
    out[first..].sort_unstable_by_key(|r| (r.block, r.index));
    access.values().any(|&(store, _)| store).then_some(out)
}

// Only the raised second half (or the provoking vertex move) is an input.
// Never put the barycentrics, M0 or the partial result into Values::data.
fn pixel_inputs(
    p: &Program,
    io: &io::Io,
    inputs: &[winmac_shader::native::PsInput],
) -> Option<HashMap<usize, Record>> {
    use pixel_ops::{s, v};
    use winmac_shader::native::Usage;
    let insts = &p.blocks[0].insts;
    let input = |reg| p.inputs.iter().find(|(r, _)| *r == reg).map(|&(_, v)| v);
    let primitive = io.initialized_sgprs?.checked_sub(2)?;
    let mut m0 = None;
    let mut first = HashSet::new();
    let mut sites = HashMap::new();
    for (j, a) in inputs.iter().enumerate() {
        if a.usage != Usage::Generic
            || a.fp16
            || a.pack2
            || a.row2 != 0
            || !(1..=15).contains(&a.mask)
            || inputs[..j]
                .iter()
                .any(|b| b.attr == a.attr || b.row == a.row)
        {
            return None;
        }
    }
    for (index, i) in insts.iter().enumerate() {
        if i.write(Reg::S(124)).is_some() {
            if i.name() != "s_mov_b32"
                || i.fields != pixel_ops::sop(s(124, 1), &[s(primitive, 1)])
                || i.read(Reg::S(primitive))? != input(Reg::S(primitive))?
            {
                return None;
            }
            m0 = i.write(Reg::S(124));
        }
        let Fields::Vintrp { dst, src, attr } = i.fields else {
            continue;
        };
        let Operand::Attr {
            index: attr,
            chan,
            high: false,
        } = attr
        else {
            return None;
        };
        let dst @ Reg::V(_) = reg(dst)? else {
            return None;
        };
        let a = inputs.iter().find(|a| a.attr == attr)?;
        if chan >= 4 || a.mask & (1 << chan) == 0 || i.read(Reg::S(124))? != m0? {
            return None;
        }
        let attribute = io::Attribute {
            usage: Usage::Generic,
            row: a.row,
            channel: chan,
            high: false,
        };
        let bary = |k| {
            let value = input(Reg::V(k))?;
            (src == v(k)
                && i.read(Reg::V(k))? == value
                && io.inputs.contains(&(
                    value,
                    io::Input::Barycentric {
                        kind: io::Barycentric::PerspectiveCenter,
                        index: k,
                    },
                )))
            .then_some(())
        };
        if i.name() == "v_interp_p1_f32" && !a.flat {
            bary(0)?;
            first.insert(index);
            continue;
        }
        let (_, raised) = io.interps.iter().find(|(site, _)| *site == (0, index))?;
        match raised {
            io::Interp::Interpolated {
                attribute: actual,
                barycentric: io::Barycentric::PerspectiveCenter,
                first: halves,
                unless,
            } if !a.flat
                && i.name() == "v_interp_p2_f32"
                && *actual == attribute
                && unless.is_empty() =>
            {
                bary(1)?;
                let &[(0, half)] = halves.as_slice() else {
                    return None;
                };
                if !first.remove(&half) || insts[half].write(dst)? != i.read(dst)? {
                    return None;
                }
            }
            io::Interp::Vertex {
                attribute: actual,
                vertex: 2,
            } if a.flat
                && i.name() == "v_interp_mov_f32"
                && src == Operand::Const(2)
                && *actual == attribute => {}
            _ => return None,
        }
        let mut r = Record::new(i.name())?;
        r.block = 0;
        r.index = index as u32;
        r.width = 1;
        r.dst[0] = i.write(dst)?.0;
        r.table = a.row.into();
        r.offset = chan.into();
        r.stride = a.flat.into();
        sites.insert(index, r);
    }
    (first.is_empty() && sites.len() == io.interps.len()).then_some(sites)
}

// Shader stages share arithmetic and immutable, static scalar reads. Only
// the vertex ABI can describe results wider than Record::dst.
fn graphics_op(
    n: &NativeProgram,
    p: &Program,
    res: &Resources,
    i: &Inst,
    values: &mut Values,
    r: &mut Record,
) -> Option<bool> {
    match &i.fields {
        Fields::Sop {
            dst: Some(dst),
            src,
            imm: None,
        } if i.name() == "s_mov_b32"
            && src.len() == 1
            && reg(src[0])
                .and_then(|s| i.read(s))
                .is_some_and(|v| values.tables.contains(&v)) =>
        {
            values.tables.insert(i.write(reg(*dst)?)?);
            return Some(false);
        }
        Fields::Sop { .. } => scalar(i, values, r)?,
        Fields::Valu(v) => vector(i, v, n.wave64, values, r)?,
        Fields::Smem {
            data: Some(Operand::Scalar { dwords, .. }),
            base: Operand::Scalar { dwords: 2, .. },
            soffset:
                Operand::Scalar {
                    code: 125,
                    dwords: 1,
                },
            cache,
            ..
        } if *cache == Default::default()
            && matches!(
                (n.stage, i.name(), *dwords),
                (_, "s_load_dwordx4", 4) | (HwStage::Ps, "s_load_dwordx8", 8)
            ) =>
        {
            if !res.descriptors.iter().any(|d| {
                d.role == Role::Resource
                    && matches!(d.source,Source::Loaded{load,first:0} if load==(0,r.index as usize))
            }) {
                return None;
            }
            return Some(false);
        }
        Fields::Smem { .. } => {
            if memory(n, p, res, i, values, r)? || r.packed_xy != 0 {
                return None;
            }
        }
        _ => return None,
    }
    Some(true)
}

fn export_channels(
    i: &Inst,
    src: &[Option<Operand>; 4],
    export: &io::Export,
    values: &Values,
    r: &mut Record,
) -> Option<()> {
    for (j, operand) in src.iter().enumerate() {
        match (operand, export.values[j]) {
            (Some(o @ Operand::Vector { dwords: 1, .. }), Some(value)) if j == r.width as usize => {
                r.src[j] = values.operand(i, *o)?;
                if r.src[j] != u64::from(value.0) {
                    return None;
                }
                r.width += 1;
            }
            (None, None) => (),
            _ => return None,
        }
    }
    Some(())
}

// An immediate sampler has no table address. Check the declaration against
// its root, but use the actual reaching words at each site for its behavior.
fn pixel_samplers(n: &NativeProgram) -> Option<usize> {
    let mut slots = HashSet::new();
    for u in &n.used {
        match u.kind {
            ResourceType::Srv | ResourceType::Cbv => continue,
            ResourceType::Sampler if u.root == RootType::ImmediateSampler => {}
            _ => return None,
        }
        let mut roots = n
            .layout
            .iter()
            .filter(|l| l.root == RootType::ImmediateSampler && l.slot == u.slot);
        let root = roots.next()?;
        if !slots.insert(u.slot)
            || roots.next().is_some()
            || (u.dwords, u.stride, u.user_data, u.table_offset_dwords) != (4, 0, 0, 0)
            || (root.sgprs, root.user_data, root.table_offset_dwords) != (0, 0, 0)
            || root.base_register != u.lower_bound
        {
            return None;
        }
    }
    Some(slots.len())
}

// Candidate only: certify immutable, resident, identity single-level RGBA32Float
// views disjoint from all targets and exact in-bounds centers for every final
// normalized XY. LOD zero does not by itself make a bilinear sample a read.
fn pixel_sample(
    n: &NativeProgram,
    p: &Program,
    res: &Resources,
    i: &Inst,
    values: &mut Values,
    r: &mut Record,
) -> Option<()> {
    let Fields::Image {
        data: Operand::Vector { reg, dwords },
        addr,
        rsrc,
        sampler: Some(Operand::Scalar {
            code: 0..=102,
            dwords: 4,
        }),
        dmask: mask @ (1 | 7 | 15),
        dim: 1,
        unorm: false,
        r128: false,
        a16: false,
        d16: false,
        tfe: false,
        lwe: false,
        cache,
    } = &i.fields
    else {
        return None;
    };
    if i.name() != "image_sample_lz"
        || *cache != Default::default()
        || mask.count_ones() != u32::from(*dwords)
        || i.writes.len() != usize::from(*dwords)
        || u16::from(*reg) + u16::from(*dwords) > n.vgprs
    {
        return None;
    }
    descriptor(n, p, res, i, *rsrc, r, false)?;
    let sampler = res
        .descriptors
        .iter()
        .find(|d| d.site == (0, r.index as usize) && d.role == Role::Sampler)?;
    let Source::Constant(words) = &sampler.source else {
        return None;
    };
    r.packed_xy = match words.as_slice() {
        [146, 12582912, 340787200, 0] => 1, // clamp to edge, point mip
        [438, 12582912, 407896064, 0] => 2, // transparent black border, linear mip
        _ => return None,
    };
    image_xy(addr, i, values, r)?;
    values.fp32 = true;
    r.width = u32::from(*dwords);
    for j in 0..*dwords {
        let value = i.write(Reg::V(reg.checked_add(j)?))?;
        values.data.insert(value);
        r.dst[usize::from(j)] = value.0;
    }
    Some(())
}

// Header width counts contiguous full-format color targets. Input records
// carry (row, channel, flat) in (table, offset, stride). The draw must link
// those exact channels, including the provoking vertex for flat inputs.
pub(super) fn pixel(n: &NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    let StageIo::Ps {
        inputs,
        input_addr: 2,
        db_shader_control: 16,
        patches,
    } = &n.io
    else {
        return None;
    };
    if n.stage != HwStage::Ps
        || !(1..=8).contains(&patches.len())
        || patches
            .iter()
            .enumerate()
            .any(|(j, patch)| usize::from(patch.mrt) != j)
    {
        return None;
    }
    let samplers = pixel_samplers(n)?;
    let mut modes = 0u32;
    let (p, st) = range::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [block] = p.blocks.as_slice() else {
        return None;
    };
    if !block.phis.is_empty()
        || block.exit != Exit::End
        || order(&p, &st, false).ok()?.loops.is_some()
    {
        return None;
    }
    let io = io::raise(&p, n).ok()?;
    if io.exports.len() != patches.len() {
        return None;
    }
    let mut interps = pixel_inputs(&p, &io, inputs)?;
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let mut out = vec![Record::new("pixel_flow")?];
    let mut values = Values::default();
    roots(n, &res, &mut values, &mut out)?;
    let mut colors = 0;
    let [body @ .., _end] = block.insts.as_slice() else {
        return None;
    };
    for (index, i) in body.iter().enumerate() {
        if colors == patches.len()
            || i.writes
                .iter()
                .any(|(reg, _)| matches!(reg, Reg::S(126 | 127)))
        {
            return None;
        }
        let mut r = Record::new(i.name())?;
        r.block = 0;
        r.index = index as u32;
        match &i.fields {
            Fields::Vintrp { .. } if i.name() == "v_interp_p1_f32" => continue,
            Fields::Vintrp { .. } => {
                r = interps.remove(&index)?;
                values.data.insert(Value(r.dst[0]));
            }
            Fields::Sop {
                dst: Some(Operand::Scalar { code: 124, .. }),
                ..
            } if i.name() == "s_mov_b32" => continue, // M0 verified by pixel_inputs
            Fields::Image { .. } => {
                pixel_sample(n, &p, &res, i, &mut values, &mut r)?;
                modes |= r.packed_xy;
            }
            Fields::Exp {
                target,
                src,
                compr: false,
                done,
                vm,
            } if i.name() == "exp" => {
                let export = &io.exports[colors];
                let last = colors + 1 == patches.len();
                if *target != patches[colors].mrt
                    || *done != last
                    || *vm != last
                    || export.site != (0, index)
                    || export.target != io::Target::Color(*target)
                    || export.compressed
                    || export.done != last
                {
                    return None;
                }
                r.table = (*target).into();
                export_channels(i, src, export, &values, &mut r)?;
                if !matches!(r.width, 1 | 2 | 4) {
                    return None;
                }
                colors += 1;
            }
            _ => {
                if !graphics_op(n, &p, &res, i, &mut values, &mut r)? {
                    continue;
                }
            }
        }
        out.push(r);
    }
    if colors != patches.len() || !interps.is_empty() || modes.count_ones() as usize != samplers {
        return None;
    }
    out[0].width = colors as u32;
    out[0].packed_xy = values.fp32.into();
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}

// A candidate, not proof of the external shader's body. Before using it the
// draw must independently certify a pure fetch of exactly these per-vertex
// float32 channels (layout, stride, index and immutable spans included), no
// other effects or clobbers, and no geometry stage or stream capture.
// Header width counts exports including position. Never expose system VGPRs
// as data just because a masked write reads the old destination.
pub(super) fn vertex(n: &NativeProgram, report: &mut Report) -> Option<Vec<Record>> {
    use pixel_ops::{s, sop};
    use winmac_shader::native::Usage;
    let StageIo::Vs { inputs, outputs } = &n.io else {
        return None;
    };
    if n.stage != HwStage::Vs
        || !(1..=32).contains(&inputs.len())
        || outputs.len() > 32
        || n.used.iter().any(|u| {
            u.root != RootType::Table || !matches!(u.kind, ResourceType::Cbv | ResourceType::Srv)
        })
    {
        return None;
    }
    for (slot, a) in inputs.iter().enumerate() {
        if a.usage != Usage::Generic
            || a.row >= 32
            || inputs[..slot].iter().any(|b| b.row == a.row)
            || a.vgpr != 4 + 4 * slot as u8
            || !matches!(a.mask, 1 | 3 | 7 | 15)
            || u16::from(a.vgpr) + a.mask.count_ones() as u16 > n.vgprs
        {
            return None;
        }
    }
    for (j, o) in outputs.iter().enumerate() {
        if o.usage != Usage::Generic
            || o.fp16
            || o.pack2
            || o.param >= 32
            || o.row >= 32
            || outputs[..j]
                .iter()
                .any(|a| a.row == o.row || a.param == o.param)
        {
            return None;
        }
    }
    let (p, st) = range::build(&n.code, n.wave64, n.vgprs).ok()?;
    let st = st.ok()?;
    let [block] = p.blocks.as_slice() else {
        return None;
    };
    let [fetch, body @ .., _end] = block.insts.as_slice() else {
        return None;
    };
    let pair = s(4, 2);
    let link = [Reg::S(4), Reg::S(5)];
    if !block.phis.is_empty()
        || block.exit != Exit::End
        || order(&p, &st, false).ok()?.loops.is_some()
        || fetch.name() != "s_swappc_b64"
        || fetch.fields != sop(pair, &[pair])
        || !fetch.reads.iter().map(|x| x.0).eq(link)
        || !fetch.writes.iter().map(|x| x.0).eq(link)
        || !fetch.reads.iter().all(|arg| p.inputs.contains(arg))
    {
        return None;
    }
    let io = io::raise(&p, n).ok()?;
    if !io.interps.is_empty() || io.exports.len() != outputs.len() + 1 {
        return None;
    }
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
    let mut out = vec![Record::new("vertex_flow")?];
    let mut values = Values::default();
    for a in inputs {
        for channel in 0..a.mask.count_ones() as u8 {
            let reg = Reg::V(a.vgpr + channel);
            let &(_, value) = p.inputs.iter().find(|x| x.0 == reg)?;
            if !io.inputs.contains(&(
                value,
                io::Input::Attribute {
                    row: a.row,
                    channel,
                },
            )) || !values.data.insert(value)
            {
                return None;
            }
            let mut r = Record::new("fetch")?;
            r.dst[0] = value.0;
            r.table = a.row.into();
            r.offset = channel.into();
            r.width = 1;
            out.push(r);
        }
    }
    roots(n, &res, &mut values, &mut out)?;
    let mut exports = io.exports.iter();
    let mut targets = HashSet::new();
    for (j, i) in body.iter().enumerate() {
        let index = j + 1;
        if i.writes
            .iter()
            .any(|(reg, _)| matches!(reg, Reg::S(126 | 127)))
        {
            return None;
        }
        let mut r = Record::new(i.name())?;
        r.block = 0;
        r.index = index as u32;
        if let Fields::Exp {
            target,
            src,
            compr: false,
            done,
            vm: false,
        } = &i.fields
        {
            let export = exports.next()?;
            if i.name() != "exp"
                || export.site != (0, index)
                || export.compressed
                || export.done != *done
                || !targets.insert(*target)
            {
                return None;
            }
            r.table = match (*target, export.target, *done) {
                (12, io::Target::Position(0), true) => 0,
                (
                    32..=63,
                    io::Target::Param {
                        usage: Usage::Generic,
                        row,
                    },
                    false,
                ) if outputs
                    .iter()
                    .any(|o| o.row == row && o.param + 32 == *target) =>
                {
                    1 + u32::from(row)
                }
                _ => return None,
            };
            export_channels(i, src, export, &values, &mut r)?;
            if r.width == 0 || (r.table == 0 && r.width != 4) {
                return None;
            }
        } else if !graphics_op(n, &p, &res, i, &mut values, &mut r)? {
            continue;
        }
        out.push(r);
    }
    if exports.next().is_some() || !targets.contains(&12) {
        return None;
    }
    out[0].width = targets.len() as u32;
    out[0].packed_xy = values.fp32.into();
    if report.emit.is_some() {
        report.analyze(&p, Some(&res));
    }
    report.send_graph(&p, Some(&st))?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(id: &str) -> (NativeProgram, Program, Structured) {
        let root = std::env::var_os("CONTAINERS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::home_dir()
                    .unwrap()
                    .join("Library/Caches/Martini/shader-containers")
            });
        let file = root.join(&id[..2]).join(format!("{id}.bin"));
        let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let c = Container::parse(&bytes).unwrap();
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).unwrap();
        let [n]: [_; 1] = native_programs(part.data).unwrap().try_into().unwrap();
        let (p, st) = range::build(&n.code, n.wave64, n.vgprs).unwrap();
        (n, p, st.unwrap())
    }

    const UNIFORM: &str = "dfd921deb14c65032d1dd7cdefa093be11a29982b1f22458066cae31b3a75c0e";
    const MIXED: &str = "2bfdc19dc1f25b3a9d260fe19deb9cc9cac6f76d2e52c6d54f086543b7f8241f";

    fn report() -> Report {
        Report {
            graph: None,
            ctx: std::ptr::null_mut(),
            emit: None,
            reason: "",
        }
    }

    fn when(st: &Structured, block: usize) -> Bool {
        let LaneExit::Branch { when, .. } = st.exits[block] else {
            panic!("expected branch in b{block}")
        };
        when
    }

    #[test]
    fn uniform_vcc_and_path_folds() {
        let (_, p, mut st) = fixture(UNIFORM);
        let order = order(&p, &st, true).unwrap();
        assert!(order.loops.is_none());
        let mut masks = order.masks.unwrap();
        // The real shader stops at floor before these sites. Exercise the
        // original mask chain in isolation with the compare's SGPR defined.
        let [cmp, select, and] = &p.blocks[0].insts[85..88] else {
            unreachable!()
        };
        assert_eq!(cmp.name(), "s_cmp_eq_u32");
        let mut values = Values::default();
        values.data.insert(cmp.read(Reg::S(2)).unwrap());
        scalar(cmp, &mut values, &mut Record::default()).unwrap();
        let flag = cmp.write(Reg::Scc).unwrap();
        let mut available = HashSet::from([flag]);
        assert!(
            masks
                .record(select, &mut available, &Values::default(), &st)
                .is_none()
        );
        masks.record(select, &mut available, &values, &st).unwrap();
        let mut split = and.clone();
        split.reads[3].1 = flag;
        assert!(masks.record(&split, &mut available, &values, &st).is_none());
        masks.record(and, &mut available, &values, &st).unwrap();
        assert_eq!(
            st.bools.node(when(&st, 0)),
            Some((Atom::Uniform(flag), Bool::FALSE, Bool::TRUE))
        );
        let branch = |b: usize| p.blocks[b].insts.last().unwrap();
        masks.branch(branch(0), &st, 0, &available).unwrap();
        for (b, folded) in [(3, Bool::FALSE), (7, Bool::FALSE), (10, Bool::TRUE)] {
            assert_eq!(when(&st, b), folded);
            masks.branch(branch(b), &st, b, &available).unwrap();
        }

        let mut split = branch(0).clone();
        split.reads[1].1 = select.write(Reg::S(1)).unwrap();
        assert!(masks.branch(&split, &st, 0, &available).is_none());
        assert!(masks.branch(branch(3), &st, 0, &available).is_none()); // opposite polarity
        st.reach[3] = Bool::TRUE; // no fact to justify a constant
        assert!(masks.branch(branch(3), &st, 3, &available).is_none());
        available.remove(&flag);
        assert!(masks.branch(branch(10), &st, 10, &available).is_none());
    }

    #[test]
    fn vcc_allows_independent_guards_but_not_partial_exec() {
        let (_, mut p, mut st) = fixture(UNIFORM);
        p.wave64 = false;
        assert_eq!(order(&p, &st, true).err(), Some("flow-branch"));
        p.wave64 = true;
        for half in [EXEC, EXEC + 1] {
            p.blocks[0].insts[0].writes.push((Reg::S(half), Value(999)));
            assert_eq!(order(&p, &st, true).err(), Some("flow-branch"));
            p.blocks[0].insts[0].writes.pop();
        }
        st.guards[0][20] = Some(Bool::FALSE);
        assert!(order(&p, &st, true).unwrap().masks.is_some());
    }

    #[test]
    fn all_fp32_comparison_encodings() {
        let predicates = [
            "f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq",
            "nlt", "tru",
        ];
        for wave64 in [false, true] {
            for (base, prefix) in [(0, "v_cmp_"), (16, "v_cmpx_")] {
                for (op, pred) in predicates.iter().enumerate() {
                    let cmp = 0x7c00_0080u32 | ((base + op as u32) << 17);
                    let code = [cmp, 0xbf81_0000].map(u32::to_le_bytes).concat();
                    let (p, _) = range::build(&code, wave64, 1).unwrap();
                    let i = &p.blocks[0].insts[0];
                    assert_eq!(i.name(), format!("{prefix}{pred}_f32"));
                    let Fields::Valu(v) = &i.fields else {
                        unreachable!()
                    };
                    let mut values = Values::default();
                    values.data.insert(i.read(Reg::V(0)).unwrap());
                    let mut r = Record::default();
                    vector(i, v, wave64, &mut values, &mut r).unwrap();
                    assert!(values.fp32);
                    assert_eq!((r.width, r.dst[0]), (2, i.writes[0].1.0));
                    assert_eq!(values.lanes[&Value(r.dst[0])], i.writes.get(1).map(|w| w.1));
                }
            }
        }
    }

    #[test]
    fn guarded_compare_cannot_bypass_exec() {
        for cmp in [0x7c1a_0080u32, 0x7c3a_0080] {
            // cmp / cmpx_neq_f32
            let mut words = vec![0x7da4_0080, cmp]; // narrow EXEC, then compare
            if cmp == 0x7c1a_0080 {
                words.push(0xbe80_3c6a); // s_and_saveexec_b32 s0,vcc
            }
            words.extend([0x7e00_0280, 0xbf81_0000]);
            let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let (p, st) = range::build(&code, false, 1).unwrap();
            let st = st.unwrap();
            let mut values = Values::default();
            let mut defined = HashSet::new();
            values
                .data
                .insert(p.blocks[0].insts[0].read(Reg::V(0)).unwrap());
            for i in &p.blocks[0].insts[..2] {
                let Fields::Valu(v) = &i.fields else {
                    unreachable!()
                };
                let mut r = Record::default();
                vector(i, v, false, &mut values, &mut r).unwrap();
                defined.insert(Value(r.dst[0]));
            }
            let low = p.blocks[0].insts[1].writes[0].1;
            let guard = st.guards[0][1].unwrap();
            values.guarded_compare(&st, Bool::TRUE, guard, low).unwrap();
            let masked = st.guards[0][p.blocks[0].insts.len() - 2].unwrap();
            let (_, _, raw) = st.bools.node(masked).unwrap();
            assert_eq!(st.bools.support(raw), [Atom::Lane(low)]);
            values.predicate(&st, Bool::TRUE, masked, &defined).unwrap();
            values.predicate(&st, guard, raw, &defined).unwrap();
            assert!(values.predicate(&st, Bool::TRUE, raw, &defined).is_none());
            assert!(
                values
                    .guarded_compare(&st, Bool::TRUE, Bool::TRUE, low)
                    .is_none()
            );
            defined.remove(&low);
            assert!(
                values
                    .predicate(&st, Bool::TRUE, masked, &defined)
                    .is_none()
            );
        }
    }

    #[test]
    fn existing_scalar_loops_still_export() {
        for id in [
            "3cfb50ada169b3797e23c779b670270112c574c8c53b2634349fc9ef98e0b301",
            "ee4d2ad5058141a18ac2217ea22222dc17655b28b0d698cda6261b289ac5551a",
        ] {
            let (n, p, st) = fixture(id);
            let res = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
            let mut report = report();
            let out = export(&n, &p, &st, &res, &mut report)
                .unwrap_or_else(|| panic!("{id}: {}", report.reason));
            assert_eq!(out[0].displacement, 1);
        }
    }

    #[test]
    fn guarded_loop_export_requires_termination_and_valid_backedges() {
        let (mut n, _, _) =
            fixture("90cde7f4b4620dfed7819ed44abc0105580e38f56c082de01470f144b1d9bf1f");
        // Prepend a two-trip loop to a real compute store. Restore the
        // saved entry EXEC before the scalar counter is updated.
        let words = [
            0xbed0_047e_u32, // s_mov_b64 s[80:81], exec
            0xbed2_0380,     // s_mov_b32 s82, 0
            0x7da4_0080,     // v_cmpx_eq_u32 exec, 0, v0
            0x7c1a_0080,     // v_cmp_neq_f32 vcc, 0, v0
            0x7c3a_0080,     // v_cmpx_neq_f32 exec, 0, v0
            0x7e00_0300,     // v_mov_b32 v0, v0
            0xbf88_0001,     // s_cbranch_execz -> restore
            0x7e00_0300,     // v_mov_b32 v0, v0
            0xbefe_0450,     // s_mov_b64 exec, s[80:81]
            0x0200_0080,     // v_cndmask_b32 v0, 0, v0, vcc
            0x8052_8152,     // s_add_u32 s82, s82, 1
            0xbf0a_8252,     // s_cmp_lt_u32 s82, 2
            0xbf85_fff5,     // s_cbranch_scc1 -> first cmpx
        ];
        n.code
            .splice(..0, words.into_iter().flat_map(u32::to_le_bytes));
        let (mut p, st) = range::build(&n.code, n.wave64, n.vgprs).unwrap();
        let st = st.unwrap();
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
        let mut report = report();
        let out =
            export(&n, &p, &st, &res, &mut report).unwrap_or_else(|| panic!("{}", report.reason));
        assert_eq!((out[0].displacement, out[0].packed_xy), (1, 1));
        assert!(st.guards[1][1..=3].iter().all(Option::is_some));
        let select = out
            .iter()
            .find(|r| r.name.starts_with(b"v_cndmask_b32"))
            .unwrap();
        assert_eq!(select.src[2], u64::from(p.blocks[1].insts[1].writes[0].1.0));
        assert!(st.guards[select.block as usize][select.index as usize].is_none());
        let mut stale = st.clone();
        stale.guards[1][0] = st.guards[1][3]; // not yet defined on this trip
        assert!(export(&n, &p, &stale, &res, &mut report).is_none());
        assert_eq!(report.reason, "flow-guard-predicate");
        let back = p.blocks[1].preds.iter().position(|&b| b == 3).unwrap();
        let wrong = p.blocks[1].insts[0].writes[0].1;
        let phi = p.blocks[1]
            .phis
            .iter_mut()
            .find(|p| p.reg == Reg::V(0))
            .unwrap();
        phi.args[back] = wrong;
        assert!(export(&n, &p, &st, &res, &mut report).is_none());
        assert_eq!(report.reason, "flow-phi");
    }

    #[test]
    fn general_flow_blockers() {
        for (id, expected) in [
            (UNIFORM, "v_floor_f32"),
            (MIXED, "flow-branch"),
            (
                "b80cd30e37e3fa05f7ea1926c76f0ee37f086b180ee4d3edbee08a3b8df3a7e6",
                "flow-guard-branch",
            ),
            (
                "a64f464c720ebaed29363f244a643eee841b1fcd06e405fcb533969ba06e892e",
                "flow-guard-branch",
            ),
            (
                "df11dcd012cd7382bfa63f42824e72741495b0934aca4c1b88ee86068962785a",
                "flow-guard-branch",
            ),
            (
                "0deb101f3fa107644c737ce605a1379b0c56992feffb948f7311f9db9fd2640d",
                "flow-branch",
            ),
            (
                "0dec87e3f4dc77a58fb8fc6da04be80646027c99ac80ffc0552d02d45bb5d60c",
                "flow-loop",
            ),
            (
                "ddff4833d895caf0dc156e645b0a2227fe53ebd7df846122f2b9cc8971f354c3",
                "s_cselect_b64",
            ),
        ] {
            let (n, p, st) = fixture(id);
            if id == MIXED {
                assert!(matches!(
                    st.bools.support(when(&st, 0))[..],
                    [Atom::Lane(_)]
                ));
                assert!(matches!(
                    st.bools.support(when(&st, 2))[..],
                    [Atom::Uniform(_)]
                ));
            }
            let res = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
            let mut report = report();
            assert!(export(&n, &p, &st, &res, &mut report).is_none());
            assert_eq!(report.reason, expected, "{id}");
        }
    }
    #[test]
    fn compound_vcc_requires_full_exec() {
        let (n, p, st) =
            fixture("3b471c122be79b3e884b68faccfc2d6ed55d7abf59841d5efba8b0446fd684b4");
        assert!(st.guards.iter().flatten().any(Option::is_some));
        let mut masks = order(&p, &st, true).unwrap().masks.unwrap();
        let block = &p.blocks[17];
        // This select reads a cmpx-narrowed EXEC. Even uniform support on
        // the branch does not prove a uniform wave mask.
        let mut values = Values::default();
        let flag = block.insts[0].write(Reg::Scc).unwrap();
        values.uniform.insert(flag);
        assert!(
            masks
                .record(&block.insts[1], &mut HashSet::from([flag]), &values, &st)
                .is_none()
        );

        // Decode the same two scalar selects, OR, and AND at full entry
        // EXEC, with the branch targeting a second exit.
        let mut code = n.code[block.offset..block.insts[5].machine.offset + 4].to_vec();
        for word in [0xbf87_0001_u32, 0xbf81_0000, 0xbf81_0000] {
            code.extend(word.to_le_bytes());
        }
        let (p, st) = range::build(&code, n.wave64, n.vgprs).unwrap();
        let st = st.unwrap();
        let mut masks = order(&p, &st, true).unwrap().masks.unwrap();
        let mut values = Values::default();
        let mut available = HashSet::new();
        let block = &p.blocks[0];
        for i in &block.insts[..6] {
            if i.name() == "s_cmp_eq_u32" {
                values.data.insert(i.read(Reg::S(37)).unwrap());
                scalar(i, &mut values, &mut Record::default()).unwrap();
                available.insert(i.write(Reg::Scc).unwrap());
            } else {
                assert!(masks.handles(i));
                masks.record(i, &mut available, &values, &st).unwrap();
            }
        }
        assert_eq!(st.bools.support(when(&st, 0)).len(), 2);
        masks
            .branch(block.insts.last().unwrap(), &st, 0, &available)
            .unwrap();
    }

    #[test]
    fn wave32_save_guard_restore_then_vcc() {
        let words = [
            0xbe89_037e_u32, // s_mov_b32 s9, exec_lo
            0x7da4_0080,     // v_cmpx_eq_u32 exec_lo, 0, v0
            0x7e00_0280,     // v_mov_b32 v0, 0
            0xbefe_0309,     // s_mov_b32 exec_lo, s9
            0xbf06_8000,     // s_cmp_eq_u32 s0, 0
            0x8503_807e,     // s_cselect_b32 s3, exec_lo, 0
            0x876a_037e,     // s_and_b32 vcc_lo, exec_lo, s3
            0xbf87_0001,     // s_cbranch_vccnz
            0xbf81_0000,
            0xbf81_0000,
        ];
        let (p, st) = range::build(&words.map(u32::to_le_bytes).concat(), false, 1).unwrap();
        let st = st.unwrap();
        let mut masks = order(&p, &st, true).unwrap().masks.unwrap();
        let ops = &p.blocks[0].insts;
        assert!(st.guards[0][2].is_some());
        let mut values = Values::default();
        values.data.insert(ops[4].read(Reg::S(0)).unwrap());
        scalar(&ops[4], &mut values, &mut Record::default()).unwrap();
        let mut available = HashSet::from([ops[4].write(Reg::Scc).unwrap()]);
        assert!(
            masks
                .record(&ops[5], &mut available, &values, &st)
                .is_none()
        );
        for i in [&ops[0], &ops[3]] {
            mask(i, false, &mut values, Some(&mut masks)).unwrap();
        }
        for i in &ops[5..7] {
            assert!(masks.handles(i));
            masks.record(i, &mut available, &values, &st).unwrap();
        }
        masks.branch(&ops[7], &st, 0, &available).unwrap();
    }

    #[test]
    fn every_guarded_load_word_needs_an_old_vgpr() {
        // Exercise the guard proof separately from descriptor and loop support.
        for (id, sites) in [
            (
                "008f3e09ac72b1e032ef5e43541615614501df07ba52ff263af5662a5020c46a",
                [(128, 1), (126, 2), (186, 3)],
            ),
            (
                "1f1fbd86759b3da288e1d6a9af6b9d1917d89113deb21df05410f14028996772",
                [(8, 1), (35, 3), (33, 4)],
            ),
        ] {
            let (n, p, st) = fixture(id);
            for (b, width) in sites {
                let i = &p.blocks[b].insts[3];
                assert!(st.guards[b][3].is_some());
                assert!(i.name().starts_with("buffer_load_") || i.name() == "image_load");
                assert_eq!(i.writes.len(), width);
                let mut values = Values::default();
                for &(dst, _) in &i.writes {
                    values.data.insert(i.read(dst).unwrap());
                }
                values.guarded_write(i, n.vgprs).unwrap();
                for &(dst, _) in &i.writes {
                    let old = i.read(dst).unwrap();
                    values.data.remove(&old);
                    assert_eq!(values.guarded_write(i, n.vgprs), Err("flow-guard-old"));
                    values.data.insert(old);
                }
                // The backend needs the exact SSA IDs, even when only a
                // later component will be live.
                let Reg::V(base) = i.writes[0].0 else {
                    unreachable!()
                };
                let mut out = Record::default();
                values
                    .load_results(&mut out, i, base, width as u8, n.vgprs)
                    .unwrap();
                for (j, &(_, v)) in i.writes.iter().enumerate() {
                    assert_eq!(out.dst[j], v.0);
                    assert!(values.data.contains(&v));
                }
                let mut broken = i.clone();
                broken.writes.pop();
                assert_eq!(
                    values.guarded_write(&broken, n.vgprs),
                    Err("flow-guard-write")
                );
            }
        }
    }

    #[test]
    fn guarded_load_export_preserves_original_site_and_alias() {
        for (id, b, j) in [
            (
                "90cde7f4b4620dfed7819ed44abc0105580e38f56c082de01470f144b1d9bf1f",
                1,
                7,
            ),
            (
                "40652a3ede00185a48eed428e1f171dda4c7e838b92d82a5138924e8c938c7a8",
                0,
                15,
            ),
        ] {
            let (n, p, mut st) = fixture(id);
            let res = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
            let mut report = report();
            // Supply a guard on a load that overwrites its own address. The
            // image's comparison is later in the block and cannot guard it.
            st.guards[b][j] = Some(when(&st, 0));
            if b == 0 {
                assert!(export(&n, &p, &st, &res, &mut report).is_none());
                assert_eq!(report.reason, "flow-guard-predicate");
                st.guards[b][j] = Some(Bool::FALSE);
            }
            let out = export(&n, &p, &st, &res, &mut report).unwrap();
            let site = out
                .iter()
                .find(|r| (r.block, r.index) == (b as u32, j as u32))
                .unwrap();
            let i = &p.blocks[b].insts[j];
            let (dst, value) = i.writes[0];
            assert_eq!(site.dst[0], value.0);
            assert_eq!(site.src[0], u64::from(i.read(dst).unwrap().0));
            if b == 1 {
                // The earlier x2 load writes uninitialized VGPRs.
                st.guards[b][5] = st.guards[b][j];
                assert!(export(&n, &p, &st, &res, &mut report).is_none());
                assert_eq!(report.reason, "flow-guard-old");
            }
        }
    }
}
