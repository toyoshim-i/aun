//! Function-wide cross-block graph-coloring register allocator (#270).
//!
//! Assigns callee-saved register indices (`0..num_regs`) to hot non-escaped scalar
//! local slots and cross-block SSA values (including `Phi` nodes and loop-invariant
//! pointers/accumulators) across basic blocks so 32/64-bit backends (`aun-arm`,
//! `aun-aarch64`) eliminate loop-carried Uchiguri frame loads and stores.

use crate::cfg::Cfg;
use crate::{
    BasicBlock, BlockId, BranchHint, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId,
    TargetArch, Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Result of function-wide cross-block register allocation.
#[derive(Debug, Clone, Default)]
pub struct CrossBlockRegAlloc {
    /// Non-escaped scalar `LocalSlot` -> callee-saved register index `0..num_regs`.
    pub slot_regs: HashMap<SlotId, u8>,
    /// Cross-block scalar SSA `ValueId` -> callee-saved register index `0..num_regs`.
    pub val_regs: HashMap<ValueId, u8>,
    /// Number of distinct callee-saved register indices used (`0..=num_regs`).
    pub num_used: u8,
}

#[derive(Clone)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(bits: usize) -> Self {
        Self {
            words: vec![0u64; bits.div_ceil(64)],
        }
    }

    #[inline]
    fn insert(&mut self, bit: usize) -> bool {
        let w = bit / 64;
        let m = 1u64 << (bit % 64);
        let had = (self.words[w] & m) != 0;
        self.words[w] |= m;
        !had
    }

    #[inline]
    fn remove(&mut self, bit: usize) {
        let w = bit / 64;
        let m = 1u64 << (bit % 64);
        self.words[w] &= !m;
    }

    #[inline]
    fn contains(&self, bit: usize) -> bool {
        let w = bit / 64;
        let m = 1u64 << (bit % 64);
        (self.words[w] & m) != 0
    }

    fn union_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            let next = *a | b;
            if next != *a {
                *a = next;
                changed = true;
            }
        }
        changed
    }

    fn for_each_set(&self, mut f: impl FnMut(usize)) {
        for (wi, &w) in self.words.iter().enumerate() {
            let mut bits = w;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                f(wi * 64 + tz);
                bits &= bits - 1;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum RegObj {
    Slot(SlotId),
    Val(ValueId),
}

fn is_scalar_size(sz: u16, max_scalar_bytes: u16) -> bool {
    sz <= max_scalar_bytes && matches!(sz, 1 | 2 | 4 | 8)
}

/// Collects function-wide scalar `ConstInt` / `ConstBool` values (`dst -> (masked_u64, sz)`)
/// excluding any values in `excluded` (e.g. `must_be_in_ram`).
pub fn collect_fn_consts(
    program: &IrProgram,
    func: &IrFunction,
    max_bytes: u16,
    excluded: &HashSet<ValueId>,
) -> HashMap<ValueId, (u64, u16)> {
    let mut out = HashMap::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            match inst {
                IrInst::ConstInt { dst, val, ty } if !excluded.contains(dst) => {
                    let sz = program.type_size(ty);
                    if is_scalar_size(sz, max_bytes) {
                        let mask = match sz {
                            1 => 0xFFu64,
                            2 => 0xFFFFu64,
                            4 => 0xFFFF_FFFFu64,
                            _ => u64::MAX,
                        };
                        out.insert(*dst, ((*val as u64) & mask, sz));
                    }
                }
                IrInst::ConstBool { dst, val } if !excluded.contains(dst) => {
                    out.insert(*dst, (u64::from(*val), 1));
                }
                _ => {}
            }
        }
    }
    out
}

/// Detects a trailing single-use comparison `BinOp` that can be fused directly into
/// `Terminator::Branch` (#265).
pub fn detect_fused_cmp_branch<'a>(
    blk: &'a BasicBlock,
    total_uses: &HashMap<ValueId, usize>,
) -> Option<(IrBinOp, &'a IrType, ValueId, ValueId)> {
    if let Terminator::Branch { cond, .. } = blk.term
        && let Some(IrInst::BinOp {
            dst,
            op:
                op @ (IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge),
            ty,
            lhs,
            rhs,
            ..
        }) = blk.insts.last()
        && *dst == cond
        && total_uses.get(dst).copied().unwrap_or(0) == 1
    {
        Some((*op, ty, *lhs, *rhs))
    } else {
        None
    }
}

/// Returns true iff `LoadLocal { dst, slot }` at `blk.insts[ii]` can be zero-instruction-aliased
/// to the callee-saved register `fn_r` holding `slot` without being clobbered before `dst`'s
/// last use in `blk` (#270, #272).
pub fn can_alias_load_local_to_fn_reg<R: Copy + Eq>(
    blk: &BasicBlock,
    ii: usize,
    dst: ValueId,
    slot: SlotId,
    fn_r: R,
    slot_regs: &HashMap<SlotId, R>,
    val_regs: &HashMap<ValueId, R>,
) -> bool {
    let mut last_use = 0usize;
    let mut next_clobber = usize::MAX;
    for (jj, inst2) in blk.insts.iter().enumerate().skip(ii + 1) {
        if inst2.uses_val(dst) {
            last_use = jj;
        }
        if next_clobber == usize::MAX {
            let clobbers_fn_r = match inst2 {
                IrInst::StoreLocal { slot: s, .. } => {
                    *s == slot || slot_regs.get(s).copied() == Some(fn_r)
                }
                _ => inst2
                    .dst()
                    .is_some_and(|d| val_regs.get(&d).copied() == Some(fn_r)),
            };
            if clobbers_fn_r {
                next_clobber = jj;
            }
        }
    }
    let used_in_term = match blk.term {
        Terminator::Branch { cond, .. } => cond == dst,
        Terminator::Return(Some(v)) => v == dst,
        _ => false,
    };
    if used_in_term {
        last_use = blk.insts.len();
    }
    last_use < next_clobber
}

/// Target-parameterized heuristics for [`allocate_cross_block_regs_with_policy`].
///
/// Defined exhaustively via [`CrossBlockRegAllocPolicy::for_arch`] so target-specific
/// policies (such as caller-saved inline-asm clobber registers or loop weighting hints)
/// are declared explicitly per ISA without raw architecture string checks in the allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CrossBlockRegAllocPolicy {
    /// Caller-saved register name checked inside inline `asm!` operands/clobbers when
    /// `caller_saved_regs > 0` (e.g. `Some("r12")` on ARM Cortex-M33).
    pub caller_saved_clobber_reg: Option<&'static str>,
    /// Floor inner-loop block weight when entered through an `unlikely` / cold branch so
    /// hot inner loops inside cold outer arms still retain register priority (#520).
    pub floor_cold_nested_loop_weight: bool,
    /// Protect non-unlikely / `likely()` service-path values inside polling loops from
    /// cold-arm base deprioritization (#927, #931).
    pub boost_likely_service_loop_objs: bool,
    /// Strongly prioritize loop-carried mutable slots in large multi-block loops (`body >= 12`).
    pub boost_large_loop_carried_slots: bool,
}

impl CrossBlockRegAllocPolicy {
    /// Explicit per-ISA cross-block register allocation policy (no wildcard arms).
    pub const fn for_arch(arch: TargetArch) -> Self {
        match arch {
            TargetArch::Arm => Self {
                caller_saved_clobber_reg: Some("r12"),
                floor_cold_nested_loop_weight: false,
                boost_likely_service_loop_objs: true,
                boost_large_loop_carried_slots: false,
            },
            TargetArch::Pi32v2 => Self {
                caller_saved_clobber_reg: None,
                floor_cold_nested_loop_weight: true,
                boost_likely_service_loop_objs: false,
                boost_large_loop_carried_slots: true,
            },
            TargetArch::Z80
            | TargetArch::Mcs51
            | TargetArch::Mos6502
            | TargetArch::Wdc65816
            | TargetArch::Spc700
            | TargetArch::M68k
            | TargetArch::I8086
            | TargetArch::Aarch64
            | TargetArch::Wasm32 => Self {
                caller_saved_clobber_reg: None,
                floor_cold_nested_loop_weight: false,
                boost_likely_service_loop_objs: false,
                boost_large_loop_carried_slots: false,
            },
        }
    }
}

/// Allocates up to `num_regs` callee-saved register indices (`0..num_regs`) for
/// non-escaped scalar `LocalSlot`s and cross-block scalar SSA `ValueId`s in `func`.
fn is_caller_saved_clobber_inst(inst: &IrInst, clobber_reg: Option<&str>) -> bool {
    match inst {
        IrInst::Call { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::ExternCall { .. }
        | IrInst::StateTransition { .. }
        | IrInst::StateDispatch { .. } => true,
        IrInst::BinOp {
            op: IrBinOp::Div,
            ty: IrType::Fixed { base, frac_bits },
            ..
        } if *frac_bits > 0 && base.byte_size() == 4 => true,
        IrInst::InlineAsm(asm) => asm.clobbers.as_ref().is_none_or(|cs| {
            let Some(reg) = clobber_reg else {
                return true;
            };
            cs.iter()
                .map(String::as_str)
                .chain(asm.inputs.iter().map(|(r, _, _)| r.as_str()))
                .chain(asm.outputs.iter().map(|(r, _, _)| r.as_str()))
                .chain(asm.dst.iter().map(|(r, _, _)| r.as_str()))
                .any(|r| r == reg)
        }),
        _ => false,
    }
}

/// Runs function-wide cross-block register allocation for up to `num_regs` callee-saved
/// registers (`0..num_regs`).
pub fn allocate_cross_block_regs(
    program: &IrProgram,
    func: &IrFunction,
    val_sizes: &HashMap<ValueId, u16>,
    max_scalar_bytes: u16,
    num_regs: u8,
) -> CrossBlockRegAlloc {
    allocate_cross_block_regs_with_caller_saved(
        program,
        func,
        val_sizes,
        max_scalar_bytes,
        num_regs,
        0,
    )
}

/// Runs function-wide cross-block register allocation with `callee_saved_regs` callee-saved
/// colors (`0..callee_saved_regs`) plus `caller_saved_regs` caller-saved colors
/// (`callee_saved_regs..callee_saved_regs + caller_saved_regs`, e.g. `r12` on ARM) that may
/// hold values whose live range never crosses or participates in a call / clobber (#667).
pub fn allocate_cross_block_regs_with_caller_saved(
    program: &IrProgram,
    func: &IrFunction,
    val_sizes: &HashMap<ValueId, u16>,
    max_scalar_bytes: u16,
    callee_saved_regs: u8,
    caller_saved_regs: u8,
) -> CrossBlockRegAlloc {
    let policy = CrossBlockRegAllocPolicy::for_arch(program.target_arch());
    allocate_cross_block_regs_with_policy(
        program,
        func,
        val_sizes,
        max_scalar_bytes,
        callee_saved_regs,
        caller_saved_regs,
        policy,
    )
}

/// Runs function-wide cross-block register allocation with an explicit [`CrossBlockRegAllocPolicy`].
pub fn allocate_cross_block_regs_with_policy(
    program: &IrProgram,
    func: &IrFunction,
    val_sizes: &HashMap<ValueId, u16>,
    max_scalar_bytes: u16,
    callee_saved_regs: u8,
    caller_saved_regs: u8,
    policy: CrossBlockRegAllocPolicy,
) -> CrossBlockRegAlloc {
    let num_regs = callee_saved_regs.saturating_add(caller_saved_regs);
    if num_regs == 0 || func.blocks.is_empty() {
        return CrossBlockRegAlloc::default();
    }

    let cfg = Cfg::build(func);
    let bb_idx_by_id: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // 1. Compute per-block loop-depth + branch-nesting/hint-discounted weight (#301).
    //    Base weight is `100 * 10^depth` (depth 0 -> 100, depth 1 -> 1000, depth 2 -> 10000).
    //    Within a loop, blocks inside conditional arms are discounted by branch depth
    //    (1/2 per unhinted branch, 1/16 for `unlikely` / cold side of `likely`) so hot
    //    loop-header / shallow-path pointers beat cold once-per-frame branches inside the
    //    same outer loop (e.g. Core 1 ROM read path vs cold DMA path).
    // Group back-edges sharing the same header (keeping 1-block self-loops distinct from
    // enclosing multi-block loops sharing that header, e.g. `loop { while (poll) {} ... }`)
    // so multi-`continue` loops contribute loop depth 1 instead of N (#667).
    // Track all latches per merged loop so `innermost_latch` uses their `dom_lca` (a block
    // is on the loop spine only if it dominates EVERY back-edge latch, not one arbitrary arm).
    let mut merged_loops: Vec<(BlockId, Vec<BlockId>, BTreeSet<BlockId>)> = Vec::new();
    let mut merged_loop_idx: HashMap<(BlockId, bool), usize> = HashMap::new();
    for nl in cfg.natural_loops() {
        let key = (nl.header, nl.body.len() == 1);
        if let Some(&idx) = merged_loop_idx.get(&key) {
            merged_loops[idx].1.push(nl.latch);
            merged_loops[idx].2.extend(nl.body.iter().copied());
        } else {
            let idx = merged_loops.len();
            merged_loop_idx.insert(key, idx);
            merged_loops.push((nl.header, vec![nl.latch], nl.body.clone()));
        }
    }
    let mut loop_depth = vec![0u32; func.blocks.len()];
    let mut innermost_latch: Vec<Option<BlockId>> = vec![None; func.blocks.len()];
    let mut innermost_len: Vec<usize> = vec![usize::MAX; func.blocks.len()];
    let mut simple_loop_bb = vec![false; func.blocks.len()];
    for &(_header, ref latches, ref body) in &merged_loops {
        let len = body.len();
        let spine_lca = cfg.dom_lca(latches);
        let is_simple = len <= 2
            && body.iter().all(|bid| {
                bb_idx_by_id.get(bid).is_some_and(|&bi| {
                    !func.blocks[bi].insts.iter().any(|i| {
                        matches!(
                            i,
                            IrInst::Call { .. }
                                | IrInst::ExternCall { .. }
                                | IrInst::CallIndirect { .. }
                                | IrInst::StateDispatch { .. }
                                | IrInst::StateTransition { .. }
                        )
                    })
                })
            });
        for &bb_id in body {
            if let Some(&bi) = bb_idx_by_id.get(&bb_id) {
                loop_depth[bi] = loop_depth[bi].saturating_add(1);
                if len < innermost_len[bi] {
                    innermost_len[bi] = len;
                    innermost_latch[bi] = spine_lca;
                    simple_loop_bb[bi] = is_simple;
                }
            }
        }
    }
    let mut bb_has_unlikely: Vec<bool> = vec![false; func.blocks.len()];
    let bb_weight: Vec<u64> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, bb)| {
            let d = loop_depth[bi];
            let mut w = 100u64.saturating_mul(10u64.pow(d.min(5)));
            // Discount conditional arms along the full dominator chain to function entry so
            // cold nested loops (e.g. once-per-frame DMA copies inside a cold `if`) are
            // properly discounted below hot outer-loop spine / shallow paths (#301, #302).
            let mut cur_id = bb.id;
            let mut hops = 0u32;
            let mut has_unlikely_ancestor = false;
            while let Some(dom_id) = cfg.idom(cur_id) {
                let Some(&dom_idx) = bb_idx_by_id.get(&dom_id) else {
                    break;
                };
                if let Terminator::Branch {
                    then_bb, else_bb, ..
                } = func.blocks[dom_idx].term
                    && then_bb != else_bb
                {
                    // An inner loop's exit branch (`loop_depth[dom_idx] > d`) unconditionally
                    // reaches its outer-loop continuation `cur_id`, so do not treat it as a
                    // conditional arm (#667).
                    let on_spine = loop_depth[dom_idx] > d
                        || innermost_latch[dom_idx].is_some_and(|l| cfg.dominates(cur_id, l));
                    if !on_spine {
                        let hint = func.branch_hints.get(&dom_id).copied();
                        let is_then = cfg.dominates(then_bb, cur_id);
                        let is_else = cfg.dominates(else_bb, cur_id);
                        match (hint, is_then, is_else) {
                            (Some(BranchHint::Likely), true, false)
                            | (Some(BranchHint::Unlikely), false, true) => {}
                            (Some(BranchHint::Likely), false, true)
                            | (Some(BranchHint::Unlikely), true, false) => {
                                // #520: a cold entry still executes the full inner loop.
                                if loop_depth[dom_idx] < d && policy.floor_cold_nested_loop_weight {
                                    w = w.max(200);
                                } else {
                                    has_unlikely_ancestor = true;
                                    w = (w / 16).max(1);
                                }
                            }
                            _ => {
                                // Keep non-unlikely depth-`d` loop blocks strictly above depth-0
                                // prologue/epilogue blocks (100): outer guards floor at 400*10^(d-1)
                                // (#364) and intra-loop unhinted arms floor at 200*10^(d-1) (#371, #372).
                                let next_w = (w / 2).max(1);
                                if d > 0 && !has_unlikely_ancestor {
                                    let floor_base: u64 =
                                        if loop_depth[dom_idx] < d { 400 } else { 200 };
                                    let floor =
                                        floor_base.saturating_mul(10u64.pow((d - 1).min(4)));
                                    w = next_w.max(floor);
                                } else {
                                    w = next_w;
                                }
                            }
                        }
                    }
                }
                cur_id = dom_id;
                hops += 1;
                if hops >= 16 {
                    break;
                }
            }
            bb_has_unlikely[bi] = has_unlikely_ancestor;
            w
        })
        .collect();

    // 2. Identify escaped locals (address-taken via `AddrLocal`).
    let mut escaped: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                escaped.insert(*slot);
            }
        }
    }

    // 3. Collect access weights and cross-block status for slots and SSA values.
    let mut slot_weight: Vec<u64> = vec![0; func.locals.len()];
    let mut slot_blocks: Vec<HashSet<BlockId>> = vec![HashSet::new(); func.locals.len()];
    let mut slot_accesses: Vec<u32> = vec![0; func.locals.len()];
    let mut slot_loop_reads: Vec<bool> = vec![false; func.locals.len()];
    let mut slot_loop_writes: Vec<bool> = vec![false; func.locals.len()];

    // Parameter slots are written once at entry.
    if let Some(entry_bb) = func.blocks.first() {
        for s in 0..func.param_count.min(func.locals.len()) {
            slot_blocks[s].insert(entry_bb.id);
            slot_weight[s] += bb_weight[0];
            slot_accesses[s] += 1;
        }
    }

    let mut val_def_bb: HashMap<ValueId, BlockId> = HashMap::new();
    let mut val_is_cross_block: HashSet<ValueId> = HashSet::new();
    let mut val_weight: HashMap<ValueId, u64> = HashMap::new();
    let mut addr_global_vals: HashSet<ValueId> = HashSet::new();
    let mut const_vals: HashSet<ValueId> = HashSet::new();
    let mut val_max_use_depth: HashMap<ValueId, u32> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = bb_weight[bi];
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < func.locals.len() {
                        slot_weight[s] = slot_weight[s].saturating_add(w);
                        slot_blocks[s].insert(bb.id);
                        slot_accesses[s] = slot_accesses[s].saturating_add(1);
                        if loop_depth[bi] > 0 {
                            slot_loop_reads[s] = true;
                        }
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < func.locals.len() {
                        slot_weight[s] = slot_weight[s].saturating_add(w);
                        slot_blocks[s].insert(bb.id);
                        slot_accesses[s] = slot_accesses[s].saturating_add(1);
                        if simple_loop_bb[bi] {
                            slot_loop_writes[s] = true;
                        }
                    }
                }
                IrInst::AddrGlobal { dst, .. } => {
                    addr_global_vals.insert(*dst);
                }
                IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                    const_vals.insert(*dst);
                }
                IrInst::Phi { dst, incoming, .. } => {
                    val_def_bb.insert(*dst, bb.id);
                    val_is_cross_block.insert(*dst);
                    *val_weight.entry(*dst).or_insert(0) += w;
                    for &(pred, v) in incoming {
                        val_is_cross_block.insert(v);
                        let (pw, pd) = bb_idx_by_id
                            .get(&pred)
                            .map_or((1, 0), |&pi| (bb_weight[pi], loop_depth[pi]));
                        *val_weight.entry(v).or_insert(0) += pw;
                        let entry = val_max_use_depth.entry(v).or_insert(0);
                        *entry = (*entry).max(pd).max(loop_depth[bi]);
                    }
                }
                _ => {}
            }
            if let Some(d) = inst.dst()
                && !matches!(inst, IrInst::Phi { .. })
            {
                val_def_bb.insert(d, bb.id);
                *val_weight.entry(d).or_insert(0) += w;
            }
        }
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = bb_weight[bi];
        let d = loop_depth[bi];
        for inst in &bb.insts {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            inst.for_each_use(|v| {
                *val_weight.entry(v).or_insert(0) += w;
                let entry = val_max_use_depth.entry(v).or_insert(0);
                *entry = (*entry).max(d);
                if val_def_bb.get(&v).copied() != Some(bb.id) {
                    val_is_cross_block.insert(v);
                }
            });
        }
        match bb.term {
            Terminator::Branch { cond, .. } => {
                *val_weight.entry(cond).or_insert(0) += w;
                let entry = val_max_use_depth.entry(cond).or_insert(0);
                *entry = (*entry).max(d);
                if val_def_bb.get(&cond).copied() != Some(bb.id) {
                    val_is_cross_block.insert(cond);
                }
            }
            Terminator::Return(Some(v)) => {
                *val_weight.entry(v).or_insert(0) += w;
                let entry = val_max_use_depth.entry(v).or_insert(0);
                *entry = (*entry).max(d);
                if val_def_bb.get(&v).copied() != Some(bb.id) {
                    val_is_cross_block.insert(v);
                }
            }
            _ => {}
        }
    }

    // #760: Credit scalar `FieldAddr(ref_param, 0..=4095)` accesses (which fold onto
    // `[rSelf, #imm]` when excluded from `val_sizes`) back to the underlying read-only
    // `&T`/`&mut T` parameter value, and track heavily-used base-pointer parameters so
    // `&mut self` outranks short-lived temporaries for a callee-saved register.
    let mut written_param_slots: HashSet<usize> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, .. } = inst
                && (*slot as usize) < func.param_count
            {
                written_param_slots.insert(*slot as usize);
            }
        }
    }
    let mut ref_param_vals: HashSet<ValueId> = HashSet::new();
    let mut ref_param_val_to_slot: HashMap<ValueId, usize> = HashMap::new();
    let mut folded_field_to_ref_param: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst {
                let s = *slot as usize;
                if s < func.param_count
                    && !written_param_slots.contains(&s)
                    && matches!(func.locals[s].ty, IrType::Ref { .. })
                {
                    ref_param_vals.insert(*dst);
                    ref_param_val_to_slot.insert(*dst, s);
                }
            }
        }
    }
    if !ref_param_vals.is_empty() {
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } = inst
                    && *byte_offset <= 4095
                    && ref_param_vals.contains(base)
                    && !val_sizes.contains_key(dst)
                {
                    folded_field_to_ref_param.insert(*dst, *base);
                }
            }
        }
    }
    let mut ref_param_uses: HashMap<ValueId, usize> = HashMap::new();
    let mut ref_param_use_bbs: HashMap<ValueId, HashSet<BlockId>> = HashMap::new();
    if !ref_param_vals.is_empty() {
        for (bi, bb) in func.blocks.iter().enumerate() {
            let w = bb_weight[bi];
            let d = loop_depth[bi];
            for inst in &bb.insts {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                inst.for_each_use(|v| {
                    if ref_param_vals.contains(&v) {
                        *ref_param_uses.entry(v).or_insert(0) += 1;
                        ref_param_use_bbs.entry(v).or_default().insert(bb.id);
                    } else if let Some(&base) = folded_field_to_ref_param.get(&v) {
                        *val_weight.entry(base).or_insert(0) += w;
                        let entry = val_max_use_depth.entry(base).or_insert(0);
                        *entry = (*entry).max(d);
                        if val_def_bb.get(&base).copied() != Some(bb.id) {
                            val_is_cross_block.insert(base);
                        }
                        *ref_param_uses.entry(base).or_insert(0) += 1;
                        ref_param_use_bbs.entry(base).or_default().insert(bb.id);
                    }
                });
            }
        }
    }

    // 4. Build candidate list:
    //    - Non-escaped scalar local slots with cross-block or loop or >= 2 accesses.
    //    - Cross-block scalar SSA values (including Phi results and incoming values).
    let mut objs: Vec<RegObj> = Vec::new();
    let mut obj_weight: Vec<u64> = Vec::new();
    let mut slot_to_obj: Vec<Option<usize>> = vec![None; func.locals.len()];
    let mut val_to_obj: HashMap<ValueId, usize> = HashMap::new();

    for (s, loc) in func.locals.iter().enumerate() {
        let sid = s as SlotId;
        if escaped.contains(&sid) {
            continue;
        }
        let sz = program.type_size(&loc.ty);
        if !is_scalar_size(sz, max_scalar_bytes) {
            continue;
        }
        if slot_accesses[s] < 2 && slot_weight[s] < 10 && slot_blocks[s].len() < 2 {
            continue;
        }
        let id = objs.len();
        objs.push(RegObj::Slot(sid));
        // `slot_weight[s]` sums `bb_weight` for every load and store (#375).
        // Spilling a loop-carried mutable slot (both read and written in a loop)
        // also breaks intra-block load aliasing and cannot be per-loop hoisted,
        // so weight it 2x relative to read-only invariants (#521).
        let w = if slot_loop_reads[s] && slot_loop_writes[s] {
            slot_weight[s].saturating_mul(2)
        } else {
            slot_weight[s]
        };
        obj_weight.push(w);
        slot_to_obj[s] = Some(id);
    }

    let mut cross_vals: Vec<ValueId> = val_is_cross_block.into_iter().collect();
    cross_vals.sort_unstable();
    for v in cross_vals {
        // Compile-time integer/bool constants are folded or rematerialized cheaply;
        // never occupy a callee-saved register that loop-carried variables need (#276).
        if const_vals.contains(&v) {
            continue;
        }
        let Some(&sz) = val_sizes.get(&v) else {
            continue;
        };
        if !is_scalar_size(sz, max_scalar_bytes) {
            continue;
        }
        let w = val_weight.get(&v).copied().unwrap_or(0);
        if w < 2 {
            continue;
        }
        // Cold depth-0 `AddrGlobal` setup values are cheap to rematerialize / reload;
        // deprioritize them so inner-loop accumulators keep callee-saved registers (#275).
        let is_cold_addr_global =
            addr_global_vals.contains(&v) && val_max_use_depth.get(&v).copied().unwrap_or(0) == 0;
        let rp_uses = ref_param_uses.get(&v).copied().unwrap_or(0);
        let is_hot_ref_param =
            rp_uses >= 6 && ref_param_use_bbs.get(&v).map_or(0, HashSet::len) >= 3;
        let id = objs.len();
        objs.push(RegObj::Val(v));
        obj_weight.push(if is_cold_addr_global {
            1
        } else if is_hot_ref_param {
            w.max((rp_uses as u64).saturating_mul(100))
                .saturating_mul(8)
        } else {
            w
        });
        val_to_obj.insert(v, id);
    }
    let hot_ref_param_objs: HashSet<usize> = ref_param_vals
        .iter()
        .filter_map(|v| {
            let rp_uses = ref_param_uses.get(v).copied().unwrap_or(0);
            if rp_uses >= 6 && ref_param_use_bbs.get(v).map_or(0, HashSet::len) >= 3 {
                val_to_obj.get(v).copied()
            } else {
                None
            }
        })
        .collect();

    let n_objs = objs.len();
    if n_objs == 0 {
        return CrossBlockRegAlloc::default();
    }

    // 5. Build CFG liveness (standard backward dataflow with Phi edge uses).
    let n_bbs = func.blocks.len();
    let mut phi_edge_uses: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut phi_defs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    let mut coalesce_hints: Vec<Vec<usize>> = vec![Vec::new(); n_objs];
    for (&v, &s) in &ref_param_val_to_slot {
        if let (Some(&vo), Some(Some(so))) = (val_to_obj.get(&v), slot_to_obj.get(s))
            && vo != *so
        {
            coalesce_hints[vo].push(*so);
            coalesce_hints[*so].push(vo);
        }
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                let d_obj = val_to_obj.get(dst).copied();
                if let Some(d) = d_obj {
                    phi_defs[bi].push(d);
                }
                for &(pred_id, v) in incoming {
                    if let Some(&v_obj) = val_to_obj.get(&v) {
                        if let Some(&pi) = bb_idx_by_id.get(&pred_id) {
                            phi_edge_uses.entry((pi, bi)).or_default().push(v_obj);
                        }
                        if let Some(d) = d_obj
                            && d != v_obj
                        {
                            coalesce_hints[d].push(v_obj);
                            coalesce_hints[v_obj].push(d);
                        }
                    }
                }
            }
        }
    }

    let mut live_in = vec![BitSet::new(n_objs); n_bbs];
    let mut live_out = vec![BitSet::new(n_objs); n_bbs];

    // Precompute block-level use/def sets (excluding Phi instructions).
    let mut bb_use = vec![BitSet::new(n_objs); n_bbs];
    let mut bb_def = vec![BitSet::new(n_objs); n_bbs];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            // Use before def in forward scan:
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
                && (bb_def[bi].words[*o / 64] & (1u64 << (*o % 64))) == 0
            {
                bb_use[bi].insert(*o);
            }
            inst.for_each_use(|v| {
                if let Some(&o) = val_to_obj.get(&v)
                    && (bb_def[bi].words[o / 64] & (1u64 << (o % 64))) == 0
                {
                    bb_use[bi].insert(o);
                }
            });
            if let Some(d) = inst_def_obj(inst, &slot_to_obj, &val_to_obj) {
                bb_def[bi].insert(d);
            }
        }
        match bb.term {
            Terminator::Branch { cond, .. } => {
                if let Some(&o) = val_to_obj.get(&cond)
                    && (bb_def[bi].words[o / 64] & (1u64 << (o % 64))) == 0
                {
                    bb_use[bi].insert(o);
                }
            }
            Terminator::Return(Some(v)) => {
                if let Some(&o) = val_to_obj.get(&v)
                    && (bb_def[bi].words[o / 64] & (1u64 << (o % 64))) == 0
                {
                    bb_use[bi].insert(o);
                }
            }
            _ => {}
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_bbs).rev() {
            let mut new_out = BitSet::new(n_objs);
            for &succ_id in cfg.succs(func.blocks[bi].id) {
                if let Some(&si) = bb_idx_by_id.get(&succ_id) {
                    new_out.union_from(&live_in[si]);
                    if let Some(pus) = phi_edge_uses.get(&(bi, si)) {
                        for &o in pus {
                            new_out.insert(o);
                        }
                    }
                }
            }
            if live_out[bi].union_from(&new_out) {
                changed = true;
            }
            // live_in = bb_use | (live_out \ bb_def \ phi_defs)
            let mut new_in = bb_use[bi].clone();
            for (wi, (&lo, &bd)) in live_out[bi].words.iter().zip(&bb_def[bi].words).enumerate() {
                new_in.words[wi] |= lo & !bd;
            }
            for &pd in &phi_defs[bi] {
                new_in.remove(pd);
            }
            if live_in[bi].union_from(&new_in) {
                changed = true;
            }
        }
    }

    // 6. Build interference graph (and track objects live at any call / caller-saved clobber).
    let mut adj: Vec<BitSet> = vec![BitSet::new(n_objs); n_objs];
    let mut crosses_call: Vec<bool> = vec![false; n_objs];
    let mut add_edge = |a: usize, b: usize| {
        if a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    };

    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        match bb.term {
            Terminator::Branch { cond, .. } => {
                if let Some(&o) = val_to_obj.get(&cond) {
                    live.insert(o);
                }
            }
            Terminator::Return(Some(v)) => {
                if let Some(&o) = val_to_obj.get(&v) {
                    live.insert(o);
                }
            }
            _ => {}
        }

        // Track block-local `LoadLocal(slot)` alias spans: `can_alias_load_local_to_fn_reg` can
        // keep a block-local `LoadLocal` value directly in `fn_slot_regs[slot]` across later
        // instructions even if `slot` itself is overwritten later in the same BB, so if any
        // call / caller-saved clobber lies between `LoadLocal(slot)` and its last use in `bb`,
        // `slot` itself must not receive a caller-saved register (#667).
        if caller_saved_regs > 0 {
            let mut last_use_in_bb: HashMap<ValueId, usize> = HashMap::new();
            for (ii, inst) in bb.insts.iter().enumerate() {
                inst.for_each_use(|v| {
                    last_use_in_bb.insert(v, ii);
                });
            }
            let term_pos = bb.insts.len();
            match bb.term {
                Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) => {
                    last_use_in_bb.insert(cond, term_pos);
                }
                _ => {}
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && let Some(Some(so)) = slot_to_obj.get(*slot as usize)
                    && let Some(&last_u) = last_use_in_bb.get(dst)
                    && bb.insts[ii + 1..last_u.min(bb.insts.len())]
                        .iter()
                        .any(|i| is_caller_saved_clobber_inst(i, policy.caller_saved_clobber_reg))
                {
                    crosses_call[*so] = true;
                }
                // Also protect `LoadLocal(slot)` consumed BY the clobbering instruction itself.
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && let Some(Some(so)) = slot_to_obj.get(*slot as usize)
                    && let Some(&last_u) = last_use_in_bb.get(dst)
                    && last_u < bb.insts.len()
                    && is_caller_saved_clobber_inst(
                        &bb.insts[last_u],
                        policy.caller_saved_clobber_reg,
                    )
                {
                    crosses_call[*so] = true;
                }
            }
        }

        for inst in bb.insts.iter().rev() {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            let d_opt = inst_def_obj(inst, &slot_to_obj, &val_to_obj);
            let clobbers_caller = caller_saved_regs > 0
                && is_caller_saved_clobber_inst(inst, policy.caller_saved_clobber_reg);
            if clobbers_caller {
                live.for_each_set(|o| crosses_call[o] = true);
                if let Some(d) = d_opt {
                    crosses_call[d] = true;
                }
            }
            if let Some(d) = d_opt {
                // Move-like `LoadLocal` (`dst = slot`) and `StoreLocal` (`slot = val`) can
                // coalesce into the same callee-saved register when the source is not overwritten
                // while the destination is live (#276).
                let copy_src = match inst {
                    IrInst::LoadLocal { slot, .. } => {
                        slot_to_obj.get(*slot as usize).and_then(|&o| o)
                    }
                    IrInst::StoreLocal { val, .. } => val_to_obj.get(val).copied(),
                    _ => None,
                };
                if let Some(src_o) = copy_src
                    && d != src_o
                {
                    coalesce_hints[d].push(src_o);
                    coalesce_hints[src_o].push(d);
                }
                // `d` interferes with everything live after `inst` (except its own copy source)...
                live.for_each_set(|o| {
                    if Some(o) != copy_src {
                        add_edge(d, o);
                    }
                });
                // ...and also with non-copy inputs of `inst` itself (safe for multi-instruction lowering).
                if copy_src.is_none() {
                    if let IrInst::LoadLocal { slot, .. } = inst
                        && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
                    {
                        add_edge(d, *o);
                    }
                    inst.for_each_use(|v| {
                        if let Some(&o) = val_to_obj.get(&v) {
                            add_edge(d, o);
                        }
                    });
                }
                live.remove(d);
            }
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
            {
                live.insert(*o);
            }
            inst.for_each_use(|v| {
                if let Some(&o) = val_to_obj.get(&v) {
                    live.insert(o);
                    if clobbers_caller {
                        crosses_call[o] = true;
                    }
                }
            });
            if clobbers_caller
                && let IrInst::LoadLocal { slot, .. } = inst
                && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
            {
                crosses_call[*o] = true;
            }
        }

        // Phi defs at block entry are defined simultaneously and interfere with each other and `live`.
        for (idx, &pd) in phi_defs[bi].iter().enumerate() {
            live.for_each_set(|o| add_edge(pd, o));
            for &pd2 in &phi_defs[bi][idx + 1..] {
                add_edge(pd, pd2);
            }
        }

        // Entry block: parameters are simultaneously live at function entry.
        if bi == 0 {
            let mut entry_params = Vec::new();
            for &slot_obj in slot_to_obj
                .iter()
                .take(func.param_count.min(func.locals.len()))
            {
                if let Some(o) = slot_obj {
                    entry_params.push(o);
                }
            }
            for (idx, &p) in entry_params.iter().enumerate() {
                live.for_each_set(|o| add_edge(p, o));
                for &p2 in &entry_params[idx + 1..] {
                    add_edge(p, p2);
                }
            }
        }
    }

    // 6b. Avoid pinning cold outer-scope or cold-branch values in callee-saved registers across
    //     high-pressure inner loops where they are never used (#350, #357). Comparing each
    //     object's maximum use-block weight (`max_use_bb_weight[o]`) against `bb_weight[bi]`
    //     catches both prologue-to-epilogue values (depth 0) and values only used in cold
    //     discounted arms inside the same loop, freeing callee-saved regs for hot loop bodies
    //     like `render_voice_block::bb45/bb43` and `reverb_process_24k::bb13/bb14/bb18`.
    let mut max_use_bb_weight: Vec<u64> = vec![0; n_objs];
    let mut max_use_loop_depth: Vec<u32> = vec![0; n_objs];
    for bi in 0..func.blocks.len() {
        let w = bb_weight[bi];
        let ld = loop_depth[bi];
        bb_use[bi].for_each_set(|o| {
            if w > max_use_bb_weight[o] {
                max_use_bb_weight[o] = w;
            }
            if ld > max_use_loop_depth[o] {
                max_use_loop_depth[o] = ld;
            }
        });
        bb_def[bi].for_each_set(|o| {
            if w > max_use_bb_weight[o] {
                max_use_bb_weight[o] = w;
            }
            if ld > max_use_loop_depth[o] {
                max_use_loop_depth[o] = ld;
            }
        });
        for &pd in &phi_defs[bi] {
            if w > max_use_bb_weight[pd] {
                max_use_bb_weight[pd] = w;
            }
            if ld > max_use_loop_depth[pd] {
                max_use_loop_depth[pd] = ld;
            }
        }
    }
    let mut skip_cold_passthrough = vec![false; n_objs];
    let mut deprioritize_passthrough = vec![false; n_objs];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let d = loop_depth[bi];
        if d == 0 {
            continue;
        }
        let val_insts = bb
            .insts
            .iter()
            .filter(|inst| {
                inst.dst().is_some()
                    && !matches!(
                        inst,
                        IrInst::Phi { .. } | IrInst::ConstInt { .. } | IrInst::ConstBool { .. }
                    )
            })
            .count();
        if val_insts < 8 {
            continue;
        }
        let bw = bb_weight[bi];
        let not_unlikely = !bb_has_unlikely[bi];
        // Only hard-evict same-loop sibling-branch passthroughs (e.g. cold side of `likely`)
        // when `bb` is both large enough to need intra-block temp regs (`val_insts >= 12`)
        // and hot within its loop (`bw >= 500 * 10^(d-1)`). Lean or cold-branch blocks
        // (such as `mmc3_loop`'s `bb9` or `bb51`) deprioritize passthroughs instead so idle
        // callee-saved regs stay populated (#667).
        let hot_loop_bw = 500u64.saturating_mul(10u64.pow((d - 1).min(4)));
        let bb_high_pressure = val_insts >= 12 && bw >= hot_loop_bw;
        live_in[bi].for_each_set(|o| {
            if hot_ref_param_objs.contains(&o) {
                return;
            }
            if live_out[bi].contains(o) && !bb_use[bi].contains(o) && !bb_def[bi].contains(o) {
                if not_unlikely && max_use_loop_depth[o] < d {
                    skip_cold_passthrough[o] = true;
                } else if max_use_bb_weight[o] < bw {
                    if bb_high_pressure {
                        skip_cold_passthrough[o] = true;
                    } else {
                        deprioritize_passthrough[o] = true;
                    }
                } else if not_unlikely && val_insts >= 16 && max_use_bb_weight[o] <= bw {
                    // Deprioritize sibling-branch loop passthroughs (e.g. cold phase-wrap bounds)
                    // below values actively used in high-pressure loop bodies like `bb43` (#375).
                    deprioritize_passthrough[o] = true;
                }
            }
        });
    }
    // Never promote a non-parameter `LocalSlot` that is live-in at function entry: a path
    // exists that reads it before any `StoreLocal`, relying on Uchiguri `.bss` zero-init.
    if !live_in.is_empty() {
        for (o, obj) in objs.iter().enumerate() {
            if let RegObj::Slot(sid) = *obj
                && (sid as usize) >= func.param_count
                && live_in[0].contains(o)
            {
                skip_cold_passthrough[o] = true;
            }
        }
    }

    // Whole-loop passthrough eviction (#379): when a non-unlikely natural loop has high
    // register pressure (its own touched objects + live-through objects exceed `num_regs`),
    // avoid pinning objects that are NEVER read or written anywhere inside the loop (e.g.
    // values loaded in prologue for a subsequent sequential loop or epilogue).
    // Uses `merged_loops` (all back-edges to a header unioned) so a cold `continue` arm of
    // a multi-backedge loop never misclassifies hot-arm loop objects as passthroughs (#667).
    for &(header, ref _latches, ref body) in &merged_loops {
        let Some(&h_bi) = bb_idx_by_id.get(&header) else {
            continue;
        };
        if bb_has_unlikely[h_bi] {
            continue;
        }
        let h_depth = loop_depth[h_bi];
        let mut loop_touched = BitSet::new(n_objs);
        let mut loop_val_insts = 0usize;
        for &bb_id in body {
            let Some(&bi) = bb_idx_by_id.get(&bb_id) else {
                continue;
            };
            loop_touched.union_from(&bb_use[bi]);
            loop_touched.union_from(&bb_def[bi]);
            for &pd in &phi_defs[bi] {
                loop_touched.insert(pd);
            }
            loop_val_insts += func.blocks[bi]
                .insts
                .iter()
                .filter(|inst| {
                    inst.dst().is_some()
                        && !matches!(
                            inst,
                            IrInst::Phi { .. } | IrInst::ConstInt { .. } | IrInst::ConstBool { .. }
                        )
                })
                .count();
        }
        if loop_val_insts < 24 {
            continue;
        }
        let mut touched_count = 0usize;
        loop_touched.for_each_set(|_| touched_count += 1);
        let mut passthroughs: Vec<usize> = Vec::new();
        live_in[h_bi].for_each_set(|o| {
            if !loop_touched.contains(o)
                && max_use_loop_depth[o] <= h_depth
                && !hot_ref_param_objs.contains(&o)
            {
                passthroughs.push(o);
            }
        });
        if touched_count + passthroughs.len() > num_regs as usize {
            for o in passthroughs {
                skip_cold_passthrough[o] = true;
            }
        }

        // Intra-block pressure reservation (#385): when a hot loop body (e.g. branchless
        // Catmull-Rom `render_osc_16bit_fast::bb2`) has high peak intra-block SSA liveness
        // (`>= 5` simultaneous block-local temps), spilling 1-use read-only loop invariants
        // (1 load = 2c, 0 stores) frees callee-saved regs for multi-use intra-block temps
        // (saving 4-8c per reg).
        let mut peak_intra_live = 0usize;
        for &bb_id in body {
            let Some(&bi) = bb_idx_by_id.get(&bb_id) else {
                continue;
            };
            let bb = &func.blocks[bi];
            let mut local_defs: HashSet<ValueId> = HashSet::new();
            for inst in &bb.insts {
                if let Some(d) = inst.dst()
                    && !matches!(
                        inst,
                        IrInst::Phi { .. } | IrInst::ConstInt { .. } | IrInst::ConstBool { .. }
                    )
                    && !val_to_obj.contains_key(&d)
                    && val_sizes
                        .get(&d)
                        .is_some_and(|&sz| is_scalar_size(sz, max_scalar_bytes))
                {
                    local_defs.insert(d);
                }
            }
            if local_defs.len() < 5 {
                continue;
            }
            let mut live_local: HashSet<ValueId> = HashSet::new();
            match bb.term {
                Terminator::Branch { cond: v, .. } | Terminator::Return(Some(v))
                    if local_defs.contains(&v) =>
                {
                    live_local.insert(v);
                }
                _ => {}
            }
            for inst in bb.insts.iter().rev() {
                if let Some(d) = inst.dst() {
                    live_local.remove(&d);
                }
                inst.for_each_use(|v| {
                    if local_defs.contains(&v) {
                        live_local.insert(v);
                    }
                });
                if live_local.len() > peak_intra_live {
                    peak_intra_live = live_local.len();
                }
            }
        }
        if peak_intra_live >= 5 && touched_count + 2 > num_regs as usize {
            let reserve = (peak_intra_live.saturating_sub(2)).min(3);
            let mut inv_uses: HashMap<usize, usize> = HashMap::new();
            let mut inv_written: HashSet<usize> = HashSet::new();
            for &bb_id in body {
                let Some(&bi) = bb_idx_by_id.get(&bb_id) else {
                    continue;
                };
                for &pd in &phi_defs[bi] {
                    inv_written.insert(pd);
                }
                for inst in &func.blocks[bi].insts {
                    if matches!(inst, IrInst::Phi { .. }) {
                        continue;
                    }
                    if let Some(d) = inst_def_obj(inst, &slot_to_obj, &val_to_obj) {
                        inv_written.insert(d);
                    }
                    if let IrInst::LoadLocal { slot, .. } = inst
                        && let Some(Some(o)) = slot_to_obj.get(*slot as usize)
                    {
                        *inv_uses.entry(*o).or_insert(0) += 1;
                    }
                    inst.for_each_use(|v| {
                        if let Some(&o) = val_to_obj.get(&v) {
                            *inv_uses.entry(o).or_insert(0) += 1;
                        }
                    });
                }
                match func.blocks[bi].term {
                    Terminator::Branch { cond: v, .. } | Terminator::Return(Some(v)) => {
                        if let Some(&o) = val_to_obj.get(&v) {
                            *inv_uses.entry(o).or_insert(0) += 1;
                        }
                    }
                    _ => {}
                }
            }
            let mut ro_1use: Vec<usize> = inv_uses
                .into_iter()
                .filter_map(|(o, cnt)| {
                    (cnt == 1
                        && !inv_written.contains(&o)
                        && !skip_cold_passthrough[o]
                        && !hot_ref_param_objs.contains(&o))
                    .then_some(o)
                })
                .collect();
            ro_1use.sort_by_key(|&o| (obj_weight[o], o));
            for o in ro_1use.into_iter().take(reserve) {
                skip_cold_passthrough[o] = true;
            }
        }
    }
    for (o, &dep) in deprioritize_passthrough.iter().enumerate() {
        if dep {
            obj_weight[o] = (obj_weight[o] / 2).max(1);
        }
    }

    // #520 / #923: prioritize loop-carried mutable locals over values used only in
    // mutually exclusive cold arms of large multi-exit loops, and deprioritize
    // cold-arm-only `AddrGlobal` bases (cheap to rematerialize in cold blocks) when
    // live-through a hotter loop header.
    // A polling self-loop shares its header with the outer service loop.
    // Its spin frequency is not the frequency of completed requests. Keep
    // bases and values used by the non-unlikely / `likely()` service path
    // ahead of cold-arm-only locals and constants (#927, #931).
    let mut service_bases = HashSet::new();
    let mut likely_hot_objs = HashSet::new();
    if policy.boost_likely_service_loop_objs {
        // Mark blocks reached directly via the hot side of a `BranchHint::Likely`/`Unlikely`.
        let mut is_likely_target = vec![false; n_bbs];
        for (bi, bb) in func.blocks.iter().enumerate() {
            if let Some(&hint) = func.branch_hints.get(&bb.id)
                && let Terminator::Branch {
                    then_bb, else_bb, ..
                } = bb.term
            {
                let hot_bid = match hint {
                    crate::BranchHint::Likely => then_bb,
                    crate::BranchHint::Unlikely => else_bb,
                };
                if let Some(&hbi) = bb_idx_by_id.get(&hot_bid) {
                    is_likely_target[hbi] = true;
                }
            }
            let _ = bi;
        }
        for (header, _, body) in &merged_loops {
            if body.len() <= 1 {
                continue;
            }
            let has_self_spin = merged_loops
                .iter()
                .any(|(h, _, b)| h == header && b.len() == 1);
            for bid in body {
                let bi = bb_idx_by_id[bid];
                if !bb_has_unlikely[bi]
                    && (is_likely_target[bi] || (has_self_spin && bb_weight[bi] >= 500))
                {
                    bb_use[bi].for_each_set(|o| {
                        service_bases.insert(o);
                        if is_likely_target[bi] {
                            likely_hot_objs.insert(o);
                        }
                    });
                }
            }
        }
    }
    let mut cold_loop_addr_globals: HashSet<usize> = HashSet::new();
    for lp in cfg.natural_loops() {
        let header = bb_idx_by_id[&lp.header];
        let header_w = bb_weight[header];
        for (o, obj) in objs.iter().enumerate() {
            if let RegObj::Val(v) = *obj
                && addr_global_vals.contains(&v)
                && live_in[header].contains(o)
                && !service_bases.contains(&o)
                && max_use_bb_weight[o] < header_w
            {
                cold_loop_addr_globals.insert(o);
            }
        }
    }
    for o in cold_loop_addr_globals {
        obj_weight[o] = (obj_weight[o] / 4).max(1);
    }
    for o in likely_hot_objs {
        obj_weight[o] = obj_weight[o].saturating_mul(2);
    }

    if policy.boost_large_loop_carried_slots {
        for lp in cfg.natural_loops() {
            if lp.body.len() < 12 {
                continue;
            }
            let header = bb_idx_by_id[&lp.header];
            for (o, obj) in objs.iter().enumerate() {
                if matches!(obj, RegObj::Slot(_))
                    && live_in[header].contains(o)
                    && lp.body.iter().any(|b| bb_def[bb_idx_by_id[b]].contains(o))
                {
                    obj_weight[o] = obj_weight[o].saturating_mul(4);
                }
            }
        }
    }
    // 7. Priority-ordered greedy graph coloring with Phi coalescing hints.
    for hints in &mut coalesce_hints {
        hints.sort_unstable();
        hints.dedup();
    }
    let mut order: Vec<usize> = (0..n_objs).collect();
    order.sort_by(|&a, &b| obj_weight[b].cmp(&obj_weight[a]).then_with(|| a.cmp(&b)));

    let mut color: Vec<Option<u8>> = vec![None; n_objs];
    let mut max_color_used: u8 = 0;

    let has_call_crossing = crosses_call.iter().any(|&c| c);
    let caller_mask: u32 = if caller_saved_regs > 0 {
        ((1u32 << caller_saved_regs) - 1) << callee_saved_regs
    } else {
        0
    };
    for &u in &order {
        if skip_cold_passthrough[u] {
            continue;
        }
        let mut forbidden: u32 = if crosses_call[u] { caller_mask } else { 0 };
        adj[u].for_each_set(|nb| {
            if let Some(c) = color[nb] {
                forbidden |= 1u32 << c;
            }
        });
        // Try coalescing hint first.
        let mut chosen: Option<u8> = None;
        for &h in &coalesce_hints[u] {
            if let Some(hc) = color[h]
                && (forbidden & (1u32 << hc)) == 0
            {
                chosen = Some(hc);
                break;
            }
        }
        if chosen.is_none() {
            // Biased coloring (#365): avoid stealing a color that an uncolored neighbor
            // wants to coalesce into (e.g. a loop-carried Phi slot color).
            let mut avoid_hints: u32 = 0;
            adj[u].for_each_set(|nb| {
                if color[nb].is_none() {
                    for &h in &coalesce_hints[nb] {
                        if let Some(hc) = color[h] {
                            avoid_hints |= 1u32 << hc;
                        }
                    }
                }
            });
            // When the function has call-crossing objects, prefer caller-saved colors for
            // call-free values so callee-saved registers remain available for call-crossing
            // loop variables (#667). Otherwise keep low/callee-saved colors first.
            let pick_from = |avoid: u32| -> Option<u8> {
                if has_call_crossing && !crosses_call[u] && caller_saved_regs > 0 {
                    for c in callee_saved_regs..num_regs {
                        if (forbidden & (1u32 << c)) == 0 && (avoid & (1u32 << c)) == 0 {
                            return Some(c);
                        }
                    }
                    for c in 0..callee_saved_regs {
                        if (forbidden & (1u32 << c)) == 0 && (avoid & (1u32 << c)) == 0 {
                            return Some(c);
                        }
                    }
                } else {
                    for c in 0..num_regs {
                        if (forbidden & (1u32 << c)) == 0 && (avoid & (1u32 << c)) == 0 {
                            return Some(c);
                        }
                    }
                }
                None
            };
            chosen = pick_from(avoid_hints).or_else(|| pick_from(0));
        }
        if let Some(c) = chosen {
            color[u] = Some(c);
            max_color_used = max_color_used.max(c + 1);
        }
    }

    let mut result = CrossBlockRegAlloc {
        slot_regs: HashMap::new(),
        val_regs: HashMap::new(),
        num_used: max_color_used,
    };
    for (u, obj) in objs.into_iter().enumerate() {
        if let Some(c) = color[u] {
            match obj {
                RegObj::Slot(sid) => {
                    result.slot_regs.insert(sid, c);
                }
                RegObj::Val(vid) => {
                    result.val_regs.insert(vid, c);
                }
            }
        }
    }
    result
}

fn inst_def_obj(
    inst: &IrInst,
    slot_to_obj: &[Option<usize>],
    val_to_obj: &HashMap<ValueId, usize>,
) -> Option<usize> {
    match inst {
        IrInst::StoreLocal { slot, .. } => slot_to_obj.get(*slot as usize).copied().flatten(),
        _ => inst.dst().and_then(|d| val_to_obj.get(&d).copied()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArithMode, BasicBlock, IntType, IrBinOp, IrType, LocalSlot};

    #[test]
    fn colors_disjoint_loop_slots_and_separates_interfering_ones() {
        let u32t = IrType::Int(IntType::U32);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "f".into(),
            param_count: 1,
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            locals: vec![
                LocalSlot::new(0, "n".into(), u32t.clone(), false),
                LocalSlot::new(1, "acc".into(), u32t.clone(), true),
                LocalSlot::new(2, "i".into(), u32t.clone(), true),
            ],
            ret_ty: u32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 0,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 2,
                            ty: u32t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 2,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u32t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 1,
                            ty: u32t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 2,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 5,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 6,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 7,
                            ty: u32t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 5,
                            rhs: 7,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 8,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 9,
                        slot: 1,
                        ty: u32t.clone(),
                    }],
                    term: Terminator::Return(Some(9)),
                },
            ],
            next_val: 10,
            ..Default::default()
        });
        let val_sizes: HashMap<ValueId, u16> = (0..10).map(|v| (v, 4)).collect();
        let alloc = allocate_cross_block_regs(&prog, &prog.functions[0], &val_sizes, 8, 9);
        assert_eq!(alloc.slot_regs.len(), 3);
        let r0 = alloc.slot_regs[&0];
        let r1 = alloc.slot_regs[&1];
        let r2 = alloc.slot_regs[&2];
        assert_ne!(r0, r1);
        assert_ne!(r0, r2);
        assert_ne!(r1, r2);
        assert_eq!(alloc.num_used, 3);
    }

    #[test]
    fn loop_depth_weighting_deprioritizes_cold_addr_global_for_inner_loop_slot() {
        let u32t = IrType::Int(IntType::U32);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "cold_global_vs_loop_acc".into(),
            param_count: 0,
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            locals: vec![LocalSlot::new(0, "acc".into(), u32t.clone(), true)],
            ret_ty: u32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                // bb0 (depth 0): cold AddrGlobal(0) used across bb0 and bb2 (both depth 0)
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 0, global: 0 },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 1,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                // bb1 (depth 1 loop): updates slot 0 while cold AddrGlobal v0 is live across it
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 2,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u32t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 2,
                            rhs: 3,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 4,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u32t.clone(),
                            val: 10,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                // bb2 (depth 0): uses both cold AddrGlobal v0 and loop acc slot 0
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 0,
                            rhs: 7,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(8)),
                },
            ],
            next_val: 9,
            ..Default::default()
        });
        let val_sizes: HashMap<ValueId, u16> = (0..9).map(|v| (v, 4)).collect();
        // With only 1 register available, the inner-loop accumulator slot 0 must win over cold AddrGlobal v0.
        let alloc = allocate_cross_block_regs(&prog, &prog.functions[0], &val_sizes, 4, 1);
        assert_eq!(alloc.slot_regs.get(&0), Some(&0));
        assert!(!alloc.val_regs.contains_key(&0));
    }

    #[test]
    fn issue667_caller_saved_color_assigned_only_to_call_free_live_ranges() {
        let u32t = IrType::Int(IntType::U32);
        let boolt = IrType::Bool;
        // Function with a cold Call in bb2:
        // - slot 0 is live across the Call in bb2 -> MUST get callee-saved color 0 (never color 1)
        // - v1 is defined in bb0 and used in bb1 (call-free path) -> prefers caller-saved color 1
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "callee".into(),
            param_count: 0,
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            locals: vec![],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
            next_val: 0,
            ..Default::default()
        });
        prog.functions.push(IrFunction {
            id: 1,
            name: "caller".into(),
            param_count: 1,
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            locals: vec![
                LocalSlot::new(0, "p".into(), u32t.clone(), false),
                LocalSlot::new(1, "acc".into(), u32t.clone(), true),
            ],
            ret_ty: u32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u32t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Checked,
                            ty: boolt,
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 1,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(5)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::Call {
                            dst: None,
                            func: 0,
                            args: vec![],
                            site_id: None,
                        },
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 1,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Return(Some(6)),
                },
            ],
            next_val: 7,
            ..Default::default()
        });
        let val_sizes: HashMap<ValueId, u16> = (0..7).map(|v| (v, 4)).collect();
        let alloc = allocate_cross_block_regs_with_caller_saved(
            &prog,
            &prog.functions[1],
            &val_sizes,
            4,
            1,
            1,
        );
        // slot 1 (`acc`) crosses the Call in bb2 -> must get callee-saved color 0.
        assert_eq!(alloc.slot_regs.get(&1), Some(&0));
        // v2 never crosses the Call -> takes caller-saved color 1 without spilling!
        assert_eq!(alloc.val_regs.get(&2), Some(&1));
    }

    #[test]
    fn issue923_loop_carried_local_beats_cold_arm_addr_global() {
        let u32t = IrType::Int(IntType::U32);
        let boolt = IrType::Bool;
        let mut prog = IrProgram::default();
        prog.globals.push(crate::IrGlobal {
            name: "MMC1_REGS".into(),
            ty: IrType::Array {
                elem: Box::new(u32t.clone()),
                len: 8,
            },
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 4,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![],
        });
        prog.functions.push(IrFunction {
            id: 0,
            name: "mmc1_poll".into(),
            is_pub: true,
            inline_hint: crate::InlineHint::Auto,
            is_hot: true,
            param_count: 1,
            locals: vec![
                LocalSlot::new(0, "cond".into(), boolt.clone(), false),
                LocalSlot::new(1, "ram_page".into(), u32t.clone(), true),
            ],
            ret_ty: u32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            blocks: vec![
                // bb0 (depth 0): init ram_page = 0, define MMC1_REGS = AddrGlobal(0)
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::AddrGlobal { dst: 1, global: 0 },
                    ],
                    term: Terminator::Goto(1),
                },
                // bb1 (depth 1 hot poll header): reads cond, branches to cold arm bb2 or hot latch bb3
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: boolt.clone(),
                    }],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                // bb2 (depth 1 cold write arm): uses MMC1_REGS 6 times and updates ram_page
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::FieldAddr {
                            dst: 3,
                            base: 1,
                            byte_offset: 0,
                        },
                        IrInst::FieldAddr {
                            dst: 4,
                            base: 1,
                            byte_offset: 4,
                        },
                        IrInst::FieldAddr {
                            dst: 5,
                            base: 1,
                            byte_offset: 8,
                        },
                        IrInst::FieldAddr {
                            dst: 6,
                            base: 1,
                            byte_offset: 12,
                        },
                        IrInst::FieldAddr {
                            dst: 7,
                            base: 1,
                            byte_offset: 16,
                        },
                        IrInst::FieldAddr {
                            dst: 8,
                            base: 1,
                            byte_offset: 20,
                        },
                        IrInst::LoadPtr {
                            dst: 9,
                            addr: 3,
                            ty: u32t.clone(),
                            volatile: false,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 9,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                // bb3 (depth 1 hot latch): reads ram_page and loops back to bb1
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 10,
                            slot: 1,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 11,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Checked,
                            ty: boolt,
                            lhs: 10,
                            rhs: 0,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 11,
                        then_bb: 1,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Return(Some(10)),
                },
            ],
            next_val: 12,
            ..Default::default()
        });
        let val_sizes: HashMap<ValueId, u16> = (0..12).map(|v| (v, 4)).collect();
        // With only 1 register available, loop-carried `ram_page` (slot 1) must beat
        // cold-arm-only `AddrGlobal` (v1) even though v1 has 6 FieldAddr uses in bb2.
        let alloc = allocate_cross_block_regs(&prog, &prog.functions[0], &val_sizes, 4, 1);
        assert_eq!(
            alloc.slot_regs.get(&1),
            Some(&0),
            "loop-carried ram_page must win register over cold-arm AddrGlobal"
        );
    }
}
