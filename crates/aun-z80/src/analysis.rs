//! Single-source-of-truth Z80 whole-program and per-function static analyses.
//!
//! Computed once per compilation unit after Layer 2 (`aun-ir::opt`) and shared across
//! *Uchiguri* static RAM allocation, Z80 codegen, and peephole/SDASZ80 emission.

use crate::regalloc::{self, FnRegAlloc, RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

/// Converts an IR function/method name (which may contain `::`) into a valid Z80 label.
pub fn z80_sym(name: &str) -> String {
    name.replace("::", "__")
}

/// Static struct-array element pointer (`&STATIC_GLOBAL[.field*][idx]`) promoted to `IX`.
#[derive(Debug, Clone)]
pub struct IxStaticElem {
    pub global: u32,
    pub base_offset: u16,
    pub elem_size: u16,
    pub len: u16,
    /// When `Some(param_slot)`, `IX` can be initialized once in the function prologue
    /// (whenever bounds checks are disabled or `len == 0`).
    pub hoist_param: Option<SlotId>,
    /// All `IndexAddr` destination `ValueId`s in `func` promoted to `IX`.
    pub index_vals: BTreeSet<ValueId>,
    /// Non-param local slots (e.g. inlined `&mut T` / field ref args) whose only stores copy `IX + disp`.
    pub alias_slots: BTreeMap<SlotId, i8>,
    /// All `ValueId`s in `func` mapped to `hoist_param` (loads and casts of `hoist_param`).
    pub hoist_param_vals: HashSet<ValueId>,
    /// True iff `hoist_param`'s `LoadLocal` values are consumed exclusively as indices of
    /// `index_vals` (directly or via dead unsigned `Cast`s), allowing fast calls to elide
    /// materializing `hoist_param`.
    pub hoist_param_dead_in_body: bool,
    /// When `hoist_param` is `None` and the single `IndexAddr` reads a local `iv_slot` in
    /// `def_bb`, records `(iv_slot, def_bb)` so dominated calls passing that local index can use
    /// callee fast-`IX` entries without recomputing `idx * elem_size`.
    pub hoist_local: Option<(SlotId, BlockId)>,
    /// Instruction index of the `IndexAddr` in `hoist_local.1`.
    pub hoist_local_inst_idx: Option<usize>,
    /// All `ValueId`s in `func` loaded/cast from `hoist_local.0`.
    pub hoist_local_vals: HashSet<ValueId>,
}

/// Which inner mechanism owns `IX` inside an [`IxInnerRegion`].
#[derive(Debug, Clone)]
pub enum IxInnerKind {
    LocalSlot { init_inst_idx: usize },
    StaticElem(IxStaticElem),
}

/// Inner natural-loop region where a local pointer or inner `IndexAddr` temporarily owns `IX`,
/// bracketed by `push ix` on entry and `pop ix` on exit / inner returns so an outer
/// `ix_static_elem` stays live across the rest of the function (and optionally spills to scratch
/// when outer pointers or fast calls are interleaved inside the inner loop).
#[derive(Debug, Clone)]
pub struct IxInnerRegion {
    pub pre_bb_idx: usize,
    pub header_id: BlockId,
    pub kind: IxInnerKind,
    pub inner_bbs: HashSet<BlockId>,
    pub pure_exit_bbs: HashSet<BlockId>,
    pub mixed_exit_bbs: HashSet<BlockId>,
    pub pre_branch_skip_bb: Option<BlockId>,
    pub spill_outer_ix: bool,
    /// When true, the inner pointer lives in `IY` so the outer `IX` pointer stays live
    /// without `push ix` / RAM spills.
    pub use_iy: bool,
}

/// Natural loop where `ix_local_slot` (`ptr += elem_size`) walks `&STATIC_GLOBAL + base_offset`
/// in lockstep with an integer index variable (`iv = 0; iv += 1`), allowing loop-body calls
/// taking `iv` to invoke callee fast-`IX` entries directly.
#[derive(Debug, Clone)]
pub struct IxLoopLockstep {
    pub global: u32,
    pub base_offset: u16,
    pub elem_size: u16,
    pub iv_slot: SlotId,
    pub iv_vals: HashSet<ValueId>,
    pub loop_bbs: HashSet<BlockId>,
    pub latch_bb: BlockId,
    pub latch_call_limit_ii: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ConstAddrSrc {
    Global(u32),
    Local(SlotId),
}

/// Incoming register for a 1-byte parameter consumed directly in `bb0` without spilling (#150).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntryParamReg {
    A,
    Reg(RegLoc),
}

/// Canonical walking-pointer byte-copy loop (`HL = src`, `DE = dst`, `B/BC = cnt`, `A = ch`)
/// lowered directly to `ld a, (hl); [or a; jr z]; ld (de), a; inc hl; inc e/de; djnz`.
#[derive(Debug, Clone)]
pub struct ByteCopyLoop {
    pub hdr_bb: BlockId,
    pub step_bb: BlockId,
    pub src_slot: SlotId,
    pub dst_slot: SlotId,
    pub cnt_slot: SlotId,
    pub is_u8_cnt: bool,
    pub sentinel: Option<(u8, bool)>,
    pub exit_sentinel_bb: Option<BlockId>,
    pub exit_bound_bb: BlockId,
    pub dst_live_out: bool,
    pub inc_e_fixed: bool,
    pub inc_e_ram_global: bool,
}

/// Per-function static Z80 backend facts derived solely from `IrProgram` + `IrFunction`.
#[derive(Debug, Clone)]
pub struct FnAnalysis {
    pub is_leaf: bool,
    pub is_loop_hot: bool,
    pub has_inline_asm: bool,
    pub uses_reg_param1: bool,
    pub uses_reg_param2: bool,
    /// `(slot, B | D)` for 1-byte params past the third that arrive in a register left free
    /// by params 1 and 2.
    pub extra_reg_params: Vec<(usize, regalloc::RegLoc)>,
    pub ix_param_slot: Option<SlotId>,
    /// Non-escaping local slots that solely alias `IX + disp` for `ix_param_slot`
    /// (e.g. `destruct_ssa` spills of `c` or `FieldAddr(c, disp)`).
    pub ix_param_alias_slots: HashMap<SlotId, i8>,
    pub ix_local_slot: Option<SlotId>,
    /// `(val, disp)` entries from `ix_local_slot` that remain valid at entry to each block
    /// (no `StoreLocal(ix_local_slot)` on any path from def to block entry, #186).
    pub ix_local_entry_addrs: HashMap<BlockId, Vec<(ValueId, i8)>>,
    pub ix_static_elem: Option<IxStaticElem>,
    pub ix_inner_region: Option<IxInnerRegion>,
    pub ix_loop_lockstep: Option<IxLoopLockstep>,
    /// True when private whole-program callers pass `ix_param_slot` directly in `IX`.
    pub ix_in_reg: bool,
    /// True when at least one resident caller passes a matching `ix_static_elem` pointer directly
    /// in `IX` (either sole entry when `ix_static_only_fast`, or dual `{sym}__ix` entry).
    pub has_ix_static_fast_entry: bool,
    /// True when every caller uses the fast `IX` entry and the normal entry can be omitted.
    pub ix_static_only_fast: bool,
    /// Call sites `(bb_idx, inst_idx)` in this function that invoke callee's fast `IX` entry.
    pub ix_static_fast_calls: HashSet<(usize, usize)>,
    /// True when this function must `push ix` / `pop ix` around its own `IX` modifications.
    pub save_ix: bool,
    /// Per-block single-block SSA pointer promoted to `IY` at its definition.
    pub iy_bb_ptrs: HashMap<usize, ValueId>,
    /// Function-wide multi-block local pointer slot promoted to `IY` (`(slot, index_val)`).
    pub iy_local_slot: Option<(SlotId, ValueId)>,
    /// Multi-store loop-carried 2-byte local pointer (e.g. OSR stride pointer) promoted to `IY`
    /// across the whole function when `IX` is already occupied (#124).
    pub iy_stepped_slot: Option<SlotId>,
    /// Function-wide multi-block SSA `IndexAddr` promoted to `IY` at its dominating definition.
    pub iy_fn_ptr: Option<ValueId>,
    pub reg_alloc: FnRegAlloc,
    pub escaped_locals: Vec<bool>,
    pub val_sizes: HashMap<ValueId, u16>,
    pub fused_cmp_dsts: BTreeSet<ValueId>,
    /// Single-use 1B/2B values written directly into a register-allocated `StoreLocal` target.
    pub direct_reg_dsts: HashMap<ValueId, RegLoc>,
    /// Spilled single-def scalar local slots rematerialized directly from a non-volatile
    /// constant-offset global `(global_id, byte_offset)` instead of spilled to Uchiguri RAM (#148).
    pub remat_global_slots: HashMap<SlotId, (u32, u16)>,
    /// `LoadPtr` destination values whose sole consumer was a rematerialized `StoreLocal` (#148).
    pub remat_dead_loads: HashSet<ValueId>,
    /// 1-byte register params consumed directly from their entry register in `bb0` without
    /// spilling to an Uchiguri parameter slot (#150).
    pub entry_direct_params: HashMap<SlotId, EntryParamReg>,
    pub byte_copy_loops: Vec<ByteCopyLoop>,
    /// True when `func` is a pure leaf `fn(v: i16) -> i16 { if v < 0 { 0 -% v } else { v } }`
    /// emitted directly on `HL` without clobbering `BC`/`DE` (#198).
    pub is_abs_i16_leaf: bool,
}

impl FnAnalysis {
    /// Returns the parameter or local slot promoted to `IX`, if any.
    pub fn ix_slot(&self) -> Option<SlotId> {
        self.ix_param_slot.or(self.ix_local_slot)
    }

    /// Returns `true` when this function uses `IX` (parameter, local, or static element pointer).
    pub fn uses_ix(&self) -> bool {
        self.ix_param_slot.is_some()
            || self.ix_local_slot.is_some()
            || self.ix_static_elem.is_some()
    }

    /// Returns the `IX + disp` displacement if `slot` aliases the active `IX` pointer (outer or inner).
    pub fn ix_alias_slot_disp(&self, slot: SlotId) -> Option<i8> {
        self.ix_param_alias_slots
            .get(&slot)
            .copied()
            .or_else(|| {
                self.ix_static_elem
                    .as_ref()
                    .and_then(|ise| ise.alias_slots.get(&slot).copied())
            })
            .or_else(|| {
                self.ix_inner_region.as_ref().and_then(|r| match &r.kind {
                    IxInnerKind::StaticElem(inner) => inner.alias_slots.get(&slot).copied(),
                    IxInnerKind::LocalSlot { .. } => None,
                })
            })
    }

    /// Returns `true` when `slot` is an alias slot of either outer or inner `IX`.
    pub fn is_ix_alias_slot(&self, slot: SlotId) -> bool {
        self.ix_alias_slot_disp(slot).is_some()
    }

    /// Returns the displacement if `slot` aliases the outer `ix_static_elem` specifically.
    pub fn outer_ix_alias_slot_disp(&self, slot: SlotId) -> Option<i8> {
        self.ix_static_elem
            .as_ref()
            .and_then(|ise| ise.alias_slots.get(&slot).copied())
    }

    /// Returns `true` when `dst` is an inner `IxInnerKind::StaticElem` root `IndexAddr`.
    pub fn is_inner_ix_static_val(&self, dst: ValueId) -> bool {
        matches!(
            &self.ix_inner_region,
            Some(r) if matches!(&r.kind, IxInnerKind::StaticElem(inner) if inner.index_vals.contains(&dst))
        )
    }

    /// Returns `true` when `slot` is an internal pointer/counter of a detected `ByteCopyLoop`.
    pub fn is_byte_copy_slot(&self, slot: SlotId) -> bool {
        self.byte_copy_loops
            .iter()
            .any(|b| b.src_slot == slot || b.dst_slot == slot || b.cnt_slot == slot)
    }

    /// Returns `true` when `ix_inner_region` is promoted to `IY` instead of borrowing `IX`.
    pub fn uses_iy_inner_region(&self) -> bool {
        self.ix_inner_region.as_ref().is_some_and(|r| r.use_iy)
    }

    /// Returns `true` when this function uses `IY` and must save/restore it.
    pub fn uses_iy(&self) -> bool {
        !self.iy_bb_ptrs.is_empty()
            || self.uses_iy_inner_region()
            || self.iy_local_slot.is_some()
            || self.iy_stepped_slot.is_some()
            || self.iy_fn_ptr.is_some()
    }

    /// Returns `true` when this function emits a fast static-`IX` entry (`{sym}` or `{sym}__ix`).
    pub fn uses_ix_static_fast_entry(&self, check_bounds: bool) -> bool {
        self.has_ix_static_fast_entry
            && self.ix_static_elem.as_ref().is_some_and(|ise| {
                ise.hoist_param.is_some() && (!check_bounds || ise.len == 0)
            })
    }

    /// Returns `true` when all callers use the fast static-`IX` entry so the wrapper can be omitted.
    pub fn uses_ix_static_only_fast(&self, check_bounds: bool) -> bool {
        self.ix_static_only_fast && !check_bounds
    }
}

/// Whole-program static Z80 analysis shared by `uchiguri`, `codegen`, and `lib`.
#[derive(Debug, Clone)]
pub struct ProgramAnalysis {
    pub fns: Vec<FnAnalysis>,
    pub fn_clobbers: Vec<RegMask>,
    /// `(machine_id, method_name)` pairs on `#[smc]` machines whose unused `self` parameter
    /// was dropped so `StateDispatch` omits loading `self` and passes args in registers (#183).
    pub smc_self_dropped: HashSet<(u32, String)>,
}

impl ProgramAnalysis {
    /// Analyzes every function in `program` once in a single bottom-up pass.
    pub fn analyze(program: &IrProgram) -> Self {
        let n = program.functions.len();
        let mut addr_taken_fns: HashSet<usize> = HashSet::new();
        let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut dispatch_arity: HashMap<(u32, String), usize> = HashMap::new();
        for (i, func) in program.functions.iter().enumerate() {
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrFn {
                            target: IrFnTarget::Fn(fid),
                            ..
                        } => {
                            addr_taken_fns.insert(*fid as usize);
                        }
                        IrInst::Call { func: cid, .. } if (*cid as usize) < n => {
                            callees[i].push(*cid as usize);
                        }
                        IrInst::StateDispatch {
                            machine_id,
                            method,
                            args,
                            ..
                        } => {
                            dispatch_arity
                                .entry((*machine_id, method.clone()))
                                .or_insert(args.len());
                        }
                        _ => {}
                    }
                }
            }
        }
        // Transitive IY safety: a function cannot keep a value in `IY` across calls if it or any
        // transitive callee executes `InlineAsm`, `CallIndirect`, or an `ExternCall` not known to
        // preserve `IY` (those callees do not save/restore `IY`).
        let mut can_use_iy: Vec<bool> = program
            .functions
            .iter()
            .map(|f| can_use_iy_in_fn(program, f))
            .collect();
        loop {
            let mut changed = false;
            for i in 0..n {
                if can_use_iy[i] && callees[i].iter().any(|&c| !can_use_iy[c]) {
                    can_use_iy[i] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut machine_method_fns: HashSet<usize> = HashSet::new();
        for mdef in &program.machines {
            let prefix = format!("{}::", mdef.name);
            for (i, func) in program.functions.iter().enumerate() {
                if func.name.starts_with(&prefix) {
                    machine_method_fns.insert(i);
                }
            }
            for st in &mdef.states {
                if let Some(fid) = st.on_enter {
                    machine_method_fns.insert(fid as usize);
                }
                if let Some(fid) = st.on_exit {
                    machine_method_fns.insert(fid as usize);
                }
                for &fid in st.methods.values() {
                    machine_method_fns.insert(fid as usize);
                }
            }
        }
        if let Some(target) = &program.target {
            for (i, func) in program.functions.iter().enumerate() {
                if target.on_swap_fn.as_deref() == Some(func.name.as_str())
                    || target
                        .overlay_slots
                        .iter()
                        .any(|s| s.load_fn.as_deref() == Some(func.name.as_str()))
                {
                    machine_method_fns.insert(i);
                }
            }
        }

        let mut smc_self_dropped: HashSet<(u32, String)> = HashSet::new();
        let mut smc_self_dropped_fns: HashSet<usize> = HashSet::new();
        for mdef in &program.machines {
            if !mdef.smc {
                continue;
            }
            let mut by_method: HashMap<String, Vec<usize>> = HashMap::new();
            for st in &mdef.states {
                for (mname, &fid) in &st.methods {
                    let list = by_method.entry(mname.clone()).or_default();
                    if !list.contains(&(fid as usize)) {
                        list.push(fid as usize);
                    }
                }
            }
            for (mname, fids) in by_method {
                if fids.is_empty() {
                    continue;
                }
                let dropped = if let Some(&arity) = dispatch_arity.get(&(mdef.id, mname.clone())) {
                    fids.iter().all(|&fid| {
                        program
                            .functions
                            .get(fid)
                            .is_some_and(|f| !f.blocks.is_empty() && f.param_count == arity)
                    })
                } else {
                    fids.iter().all(|&fid| {
                        program
                            .functions
                            .get(fid)
                            .is_some_and(|f| !f.blocks.is_empty() && f.param_count == 0)
                    })
                };
                if dropped {
                    smc_self_dropped.insert((mdef.id, mname));
                    smc_self_dropped_fns.extend(fids);
                }
            }
        }

        let fn_loop_hot = compute_fn_loop_hot(program);

        let n = program.functions.len();
        let mut strict_and_cands: Vec<(Option<IxStaticElem>, Vec<IxStaticElem>)> =
            Vec::with_capacity(n);
        let mut param_idx_vals_all: Vec<HashMap<ValueId, (SlotId, bool)>> = Vec::with_capacity(n);
        let mut ix_param_slots: Vec<(Option<SlotId>, HashMap<SlotId, i8>)> = Vec::with_capacity(n);
        let mut wanted_ix_keys: HashSet<(u32, u16, u16)> = HashSet::new();

        for func in &program.functions {
            let uses_p1 = uses_reg_param1(program, func, &smc_self_dropped_fns);
            let ix_param = detect_ix_param(program, func, uses_p1);
            let has_param = ix_param.is_some();
            ix_param_slots.push(match ix_param {
                Some((s, aliases)) => (Some(s), aliases),
                None => (None, HashMap::new()),
            });
            let pvals = if can_use_ix_in_fn(program, func) {
                collect_param_idx_vals(program, func)
            } else {
                HashMap::new()
            };
            let (strict_ise, cands) = detect_ix_static_elem(program, func);
            if !has_param {
                let callee_is_resident = !func.blocks.is_empty()
                    && func.interrupt_source.is_none()
                    && func.overlay_state.is_none()
                    && func.owner_state.is_none();
                if callee_is_resident {
                    if let Some(ref ise) = strict_ise
                        && ise.hoist_param.is_some()
                    {
                        wanted_ix_keys.insert((ise.global, ise.base_offset, ise.elem_size));
                    }
                    for c in &cands {
                        wanted_ix_keys.insert((c.global, c.base_offset, c.elem_size));
                    }
                }
            }
            param_idx_vals_all.push(pvals);
            strict_and_cands.push((strict_ise, cands));
        }

        let mut wanted_fn_keys: Vec<HashSet<(SlotId, u32, u16, u16)>> = vec![HashSet::new(); n];
        for (fi, func) in program.functions.iter().enumerate() {
            let callee_is_resident = !func.blocks.is_empty()
                && func.interrupt_source.is_none()
                && func.overlay_state.is_none()
                && func.owner_state.is_none();
            if !callee_is_resident {
                continue;
            }
            let (ref strict_ise, ref cands) = strict_and_cands[fi];
            for ise in strict_ise.iter().chain(cands.iter()) {
                if let Some(hp) = ise.hoist_param {
                    wanted_fn_keys[fi].insert((hp, ise.global, ise.base_offset, ise.elem_size));
                }
            }
        }
        for _ in 0..3 {
            let mut wk_changed = false;
            for (caller_idx, caller) in program.functions.iter().enumerate() {
                let caller_is_resident = !caller.blocks.is_empty()
                    && caller.interrupt_source.is_none()
                    && caller.overlay_state.is_none()
                    && caller.owner_state.is_none();
                if !caller_is_resident || param_idx_vals_all[caller_idx].is_empty() {
                    continue;
                }
                for bb in &caller.blocks {
                    for inst in &bb.insts {
                        let IrInst::Call { func: cid, args, .. } = inst else {
                            continue;
                        };
                        let cidx = *cid as usize;
                        if cidx >= n || cidx == caller_idx || wanted_fn_keys[cidx].is_empty() {
                            continue;
                        }
                        let callee_keys: Vec<(SlotId, u32, u16, u16)> =
                            wanted_fn_keys[cidx].iter().copied().collect();
                        for (k_hp, g, off, esz) in callee_keys {
                            if let Some(&arg_v) = args.get(k_hp as usize)
                                && let Some(&(pslot, narrowed)) =
                                    param_idx_vals_all[caller_idx].get(&arg_v)
                                && (!narrowed
                                    || program.type_size(&caller.locals[pslot as usize].ty) == 1)
                                && wanted_fn_keys[caller_idx].insert((pslot, g, off, esz))
                            {
                                wk_changed = true;
                            }
                        }
                    }
                }
            }
            if !wk_changed {
                break;
            }
        }

        let mut fns = Vec::with_capacity(n);
        for (i, func) in program.functions.iter().enumerate() {
            debug_assert_eq!(
                func.id as usize, i,
                "IrFunction.id must match its index in program.functions"
            );
            let is_leaf = is_leaf_fn(func);
            let is_loop_hot = fn_loop_hot[i];
            let has_inline_asm = fn_has_inline_asm(func);
            let uses_p1 = uses_reg_param1(program, func, &smc_self_dropped_fns);
            let uses_p2 =
                uses_reg_param2(program, func, uses_p1, &addr_taken_fns, &machine_method_fns);
            let byte_copy_loops = detect_byte_copy_loops(program, func);
            let (mut ix_param_slot, mut ix_param_alias_slots) = ix_param_slots[i].clone();
            let cand_ix_local = detect_ix_local(
                program,
                func,
                &byte_copy_loops,
                &wanted_ix_keys,
                &wanted_fn_keys,
            );
            let strict_ise = strict_and_cands[i].0.clone();
            let param_can_ix_in_reg = !func.is_pub
                && !func.is_test
                && func.interrupt_source.is_none()
                && func.overlay_state.is_none()
                && func.owner_state.is_none()
                && !addr_taken_fns.contains(&i)
                && !machine_method_fns.contains(&i);
            if let Some(pslot) = ix_param_slot {
                let pstats = ix_param_stats(program, func, pslot, &ix_param_alias_slots);
                let (local_score, local_in_loop) = cand_ix_local
                    .as_ref()
                    .map(|(_, sc, il, _)| (*sc, *il))
                    .unwrap_or((0, false));
                let (ise_score, ise_in_loop) = strict_ise
                    .as_ref()
                    .map(|ise| ix_static_elem_score(func, ise))
                    .unwrap_or((0, false));
                let alt_in_loop = local_in_loop || ise_in_loop;
                let alt_score = if local_in_loop && !ise_in_loop {
                    local_score
                } else if ise_in_loop && !local_in_loop {
                    ise_score
                } else {
                    local_score.max(ise_score)
                };
                let drop_for_hotter_loop = !param_can_ix_in_reg
                    && !pstats.in_loop
                    && !pstats.in_call
                    && alt_in_loop
                    && alt_score > pstats.score;
                let drop_cold_prefix = !param_can_ix_in_reg
                    && !pstats.in_loop
                    && !pstats.in_call
                    && pstats.only_entry_bb
                    && !pstats.has_store
                    && pstats.access_count <= 4
                    && pstats.all_byte_reads;
                if drop_for_hotter_loop || drop_cold_prefix {
                    ix_param_slot = None;
                    ix_param_alias_slots.clear();
                }
            }
            let (mut ix_local_slot, mut ix_local_entry_addrs) = if ix_param_slot.is_none() {
                match cand_ix_local {
                    Some((s, _, _, entry_addrs)) => (Some(s), entry_addrs),
                    None => (None, HashMap::new()),
                }
            } else {
                (None, HashMap::new())
            };
            let mut ix_inner_region = None;
            let ix_static_elem = if ix_param_slot.is_none() {
                if let Some(lslot) = ix_local_slot {
                    // An inlined reference can alias a locally indexed element too.
                    // Keep the element's wider IX lifetime instead of letting its
                    // local alias displace it around just the inlined accesses.
                    if let Some(ref ise) = strict_ise
                        && ise.alias_slots.contains_key(&lslot)
                    {
                        ix_local_slot = None;
                        ix_local_entry_addrs.clear();
                        strict_ise.clone()
                    } else if let Some(ref ise) = strict_ise
                        && ise.hoist_param.is_some()
                        && let Some(region) = detect_ix_inner_region_local(program, func, lslot, ise)
                    {
                        ix_inner_region = Some(region);
                        strict_ise.clone()
                    } else {
                        None
                    }
                } else {
                    strict_ise.clone()
                }
            } else {
                None
            };
            let ix_loop_lockstep = if let Some(lslot) = ix_local_slot
                && ix_inner_region.is_none()
            {
                detect_ix_loop_lockstep(program, func, lslot)
            } else {
                None
            };
            // TODO(#75): callees that take an index, such as bbb88's `step_ball_substep` and
            // `check_target_hit_bi`, still rebuild the element pointer on every call even when
            // the caller already holds it in `IX`.
            let ix_in_reg = ix_param_slot.is_some()
                && !func.is_pub
                && !func.is_test
                && func.interrupt_source.is_none()
                && func.overlay_state.is_none()
                && func.owner_state.is_none()
                && !addr_taken_fns.contains(&i)
                && !machine_method_fns.contains(&i);
            let ix_slot = ix_param_slot.or(ix_local_slot);
            let iy_bb_ptrs = if can_use_iy[i] {
                detect_iy_bb_ptrs(
                    program,
                    func,
                    ix_slot,
                    &ix_param_alias_slots,
                    ix_static_elem.as_ref(),
                    ix_inner_region.as_ref(),
                )
            } else {
                HashMap::new()
            };
            let escaped_locals = func.escaped_locals();
            let val_sizes = collect_val_sizes(program, func);
            let fused_cmp_dsts = collect_fused_cmp_dsts(func);
            // `IX` arguments are placed after the others and would disturb `B` / `D`.
            let extra_reg_params = if uses_p2 && !ix_in_reg {
                extra_reg_params(program, func)
            } else {
                Vec::new()
            };
            let is_abs_i16_leaf = detect_abs_i16_leaf(func);
            fns.push(FnAnalysis {
                extra_reg_params,
                is_leaf,
                is_loop_hot,
                has_inline_asm,
                uses_reg_param1: uses_p1,
                uses_reg_param2: uses_p2,
                ix_param_slot,
                ix_param_alias_slots,
                ix_local_slot,
                ix_local_entry_addrs,
                ix_static_elem,
                ix_inner_region,
                ix_loop_lockstep,
                ix_in_reg,
                has_ix_static_fast_entry: false,
                ix_static_only_fast: false,
                ix_static_fast_calls: HashSet::new(),
                save_ix: false,
                iy_bb_ptrs,
                iy_local_slot: None,
                iy_stepped_slot: None,
                iy_fn_ptr: None,
                reg_alloc: regalloc::FnRegAlloc::default(),
                escaped_locals,
                val_sizes,
                fused_cmp_dsts,
                direct_reg_dsts: HashMap::new(),
                remat_global_slots: HashMap::new(),
                remat_dead_loads: HashSet::new(),
                entry_direct_params: HashMap::new(),
                byte_copy_loops,
                is_abs_i16_leaf,
            });
        }

        // Interprocedural fixpoint: synthesize forwarding-only callers (`step_substep`) and promote
        // low-access / inner-region callees when callers in the same overlay (or calling into
        // resident code) share matching `IX`.
        let can_direct_fast_ix_call = |caller: &IrFunction, callee: &IrFunction| -> bool {
            if caller.blocks.is_empty()
                || callee.blocks.is_empty()
                || callee.interrupt_source.is_some()
            {
                return false;
            }
            let callee_is_resident =
                callee.overlay_state.is_none() && callee.owner_state.is_none();
            callee_is_resident
                || (caller.overlay_state == callee.overlay_state
                    && caller.owner_state == callee.owner_state)
        };
        for _round in 0..4 {
            let mut changed = false;

            // (a) Forwarding-only caller synthesis.
            for caller_idx in 0..n {
                let caller = &program.functions[caller_idx];
                if caller.blocks.is_empty()
                    || fns[caller_idx].ix_param_slot.is_some()
                    || fns[caller_idx].ix_local_slot.is_some()
                    || fns[caller_idx].ix_static_elem.is_some()
                    || !can_use_ix_in_fn(program, caller)
                    || param_idx_vals_all[caller_idx].is_empty()
                {
                    continue;
                }
                let cfg = aun_ir::cfg::Cfg::build(caller);
                let mut in_loop: HashSet<BlockId> = HashSet::new();
                for lp in cfg.natural_loops() {
                    in_loop.extend(lp.body.iter().copied());
                }
                // Key: (caller_pslot, global, base_offset, elem_size) -> (count, any_in_loop, max_len)
                let mut groups: HashMap<(SlotId, u32, u16, u16), (usize, bool, u16)> =
                    HashMap::new();
                for bb in &caller.blocks {
                    if !cfg.is_reachable(bb.id) {
                        continue;
                    }
                    let blk_in_lp = in_loop.contains(&bb.id);
                    for inst in &bb.insts {
                        let IrInst::Call { func: cid, args, .. } = inst else {
                            continue;
                        };
                        let cidx = *cid as usize;
                        if cidx >= n || cidx == caller_idx {
                            continue;
                        }
                        let callee = &program.functions[cidx];
                        if !can_direct_fast_ix_call(caller, callee) {
                            continue;
                        }
                        let mut cands_iter: Vec<&IxStaticElem> = Vec::new();
                        if let Some(ref ise) = fns[cidx].ix_static_elem
                            && ise.hoist_param.is_some()
                        {
                            cands_iter.push(ise);
                        }
                        for c in &strict_and_cands[cidx].1 {
                            cands_iter.push(c);
                        }
                        let mut seen_keys = HashSet::new();
                        for k_ise in cands_iter {
                            let Some(k_hp) = k_ise.hoist_param else {
                                continue;
                            };
                            if !seen_keys.insert((
                                k_ise.global,
                                k_ise.base_offset,
                                k_ise.elem_size,
                                k_hp,
                            )) {
                                continue;
                            }
                            let Some(&arg_v) = args.get(k_hp as usize) else {
                                continue;
                            };
                            let Some(&(pslot, narrowed)) =
                                param_idx_vals_all[caller_idx].get(&arg_v)
                            else {
                                continue;
                            };
                            if narrowed
                                && !(k_ise.len > 0 && k_ise.len <= 256)
                                && program.type_size(&caller.locals[pslot as usize].ty) != 1
                            {
                                continue;
                            }
                            let entry = groups
                                .entry((pslot, k_ise.global, k_ise.base_offset, k_ise.elem_size))
                                .or_insert((0, false, 0));
                            entry.0 += 1;
                            entry.1 |= blk_in_lp;
                            entry.2 = if entry.2 == u16::MAX || k_ise.len == u16::MAX {
                                u16::MAX
                            } else if entry.0 == 1 {
                                k_ise.len
                            } else if (entry.2 == 0) != (k_ise.len == 0) {
                                u16::MAX
                            } else {
                                entry.2.max(k_ise.len)
                            };
                        }
                    }
                }
                if let Some(((pslot, global, base_offset, elem_size), (_, _, max_len))) = groups
                    .into_iter()
                    .filter(|&(_, (cnt, any_lp, _))| any_lp || cnt >= 2)
                    .max_by_key(|&((pslot, global, base_offset, elem_size), (cnt, any_lp, _))| {
                        (any_lp, cnt, std::cmp::Reverse((pslot, global, base_offset, elem_size)))
                    })
                {
                    let allow_narrow = (max_len > 0 && max_len <= 256)
                        || program.type_size(&caller.locals[pslot as usize].ty) == 1;
                    let hoist_param_vals: HashSet<ValueId> = param_idx_vals_all[caller_idx]
                        .iter()
                        .filter_map(|(&v, &(s, narrowed))| {
                            (s == pslot && (!narrowed || allow_narrow)).then_some(v)
                        })
                        .collect();
                    fns[caller_idx].ix_static_elem = Some(IxStaticElem {
                        global,
                        base_offset,
                        elem_size,
                        len: max_len,
                        hoist_param: Some(pslot),
                        index_vals: BTreeSet::new(),
                        alias_slots: BTreeMap::new(),
                        hoist_param_vals,
                        hoist_param_dead_in_body: false,
                        hoist_local: None,
                        hoist_local_inst_idx: None,
                        hoist_local_vals: HashSet::new(),
                    });
                    changed = true;
                }
            }

            // (b) Low-count / inner-region callee promotion from `hoist_param_cands`.
            for cidx in 0..n {
                let callee = &program.functions[cidx];
                if fns[cidx].ix_param_slot.is_some()
                    || callee.blocks.is_empty()
                    || callee.interrupt_source.is_some()
                {
                    continue;
                }
                let caller_matches_cand = |cand: &IxStaticElem, k_hp: SlotId| -> bool {
                    (0..n).any(|caller_idx| {
                        if caller_idx == cidx {
                            return false;
                        }
                        let caller = &program.functions[caller_idx];
                        if !can_direct_fast_ix_call(caller, callee) {
                            return false;
                        }
                        let cfg_opt: Option<aun_ir::cfg::Cfg> = if fns[caller_idx]
                            .ix_static_elem
                            .as_ref()
                            .is_some_and(|ise| ise.hoist_local.is_some())
                        {
                            Some(aun_ir::cfg::Cfg::build(caller))
                        } else {
                            None
                        };
                        caller.blocks.iter().enumerate().any(|(bb_idx, bb)| {
                            bb.insts.iter().enumerate().any(|(inst_idx, inst)| {
                                let IrInst::Call { func: cid, args, .. } = inst else {
                                    return false;
                                };
                                if *cid as usize != cidx {
                                    return false;
                                }
                                call_site_matches_callee_ix(
                                    caller,
                                    &fns[caller_idx],
                                    cfg_opt.as_ref(),
                                    bb_idx,
                                    bb.id,
                                    inst_idx,
                                    args,
                                    cand,
                                    k_hp,
                                )
                            })
                        })
                    })
                };

                for cand in &strict_and_cands[cidx].1 {
                    let Some(k_hp) = cand.hoist_param else {
                        continue;
                    };
                    if let Some(ref cur) = fns[cidx].ix_static_elem
                        && cur.global == cand.global
                        && cur.base_offset == cand.base_offset
                        && cur.elem_size == cand.elem_size
                        && cur.hoist_param == cand.hoist_param
                    {
                        continue;
                    }
                    if !caller_matches_cand(cand, k_hp) {
                        continue;
                    }
                    if let Some(lslot) = fns[cidx].ix_local_slot {
                        if cand.alias_slots.contains_key(&lslot) {
                            fns[cidx].ix_local_slot = None;
                            fns[cidx].ix_local_entry_addrs.clear();
                            fns[cidx].ix_loop_lockstep = None;
                            fns[cidx].ix_static_elem = Some(cand.clone());
                            changed = true;
                            break;
                        } else if let Some(region) =
                            detect_ix_inner_region_local(program, callee, lslot, cand)
                        {
                            fns[cidx].ix_inner_region = Some(region);
                            fns[cidx].ix_loop_lockstep = None;
                            fns[cidx].ix_static_elem = Some(cand.clone());
                            changed = true;
                            break;
                        }
                    } else if let Some(cur) = fns[cidx].ix_static_elem.clone() {
                        if cur.hoist_param.is_none() {
                            if let Some(region) =
                                detect_ix_inner_region_static(program, callee, &cur, cand)
                            {
                                fns[cidx].ix_inner_region = Some(region);
                                fns[cidx].ix_static_elem = Some(cand.clone());
                                changed = true;
                                break;
                            } else if cand.elem_size >= cur.elem_size {
                                fns[cidx].ix_static_elem = Some(cand.clone());
                                changed = true;
                                break;
                            }
                        } else if let Some(cur_hp) = cur.hoist_param
                            && !caller_matches_cand(&cur, cur_hp)
                            && cand.elem_size >= cur.elem_size
                        {
                            fns[cidx].ix_static_elem = Some(cand.clone());
                            changed = true;
                            break;
                        }
                    } else {
                        fns[cidx].ix_static_elem = Some(cand.clone());
                        changed = true;
                        break;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        // Promote inner-loop secondary pointers (`ix_inner_region`) to `IY` when the outer `IX`
        // pointer is also live inside the inner loop (`spill_outer_ix`), keeping the outer `IX`
        // pointer live with zero `push ix`/RAM spills. Otherwise, when `IX` is already taken,
        // try promoting a multi-block secondary pointer (`iy_fn_ptr`) to `IY`, falling back to
        // single-block `iy_bb_ptrs`.
        for (i, func) in program.functions.iter().enumerate() {
            if !can_use_iy[i] {
                continue;
            }
            if let Some(ref mut reg) = fns[i].ix_inner_region
                && reg.spill_outer_ix
            {
                reg.use_iy = true;
                reg.spill_outer_ix = false;
                fns[i].iy_bb_ptrs.clear();
                fns[i].iy_local_slot = None;
                fns[i].iy_stepped_slot = None;
                continue;
            }
            let ix_slot = fns[i].ix_slot();
            if fns[i].uses_ix()
                && let Some(stepped) = detect_iy_stepped_slot(
                    program,
                    func,
                    &fns[i].byte_copy_loops,
                    ix_slot,
                    &fns[i].ix_param_alias_slots,
                    fns[i].ix_static_elem.as_ref(),
                )
            {
                fns[i].iy_stepped_slot = Some(stepped);
                fns[i].iy_bb_ptrs.clear();
                fns[i].iy_local_slot = None;
                continue;
            }
            let bb_ptrs = detect_iy_bb_ptrs(
                program,
                func,
                ix_slot,
                &fns[i].ix_param_alias_slots,
                fns[i].ix_static_elem.as_ref(),
                fns[i].ix_inner_region.as_ref(),
            );
            if fns[i].uses_ix() && bb_ptrs.is_empty() {
                if let Some(pair) = detect_iy_local_slot(
                    program,
                    func,
                    ix_slot,
                    &fns[i].ix_param_alias_slots,
                    fns[i].ix_static_elem.as_ref(),
                ) {
                    fns[i].iy_local_slot = Some(pair);
                    fns[i].iy_bb_ptrs.clear();
                } else if let Some(v) = detect_iy_fn_ptr(
                    program,
                    func,
                    fns[i].ix_static_elem.as_ref(),
                ) {
                    fns[i].iy_fn_ptr = Some(v);
                    fns[i].iy_bb_ptrs.clear();
                } else {
                    fns[i].iy_bb_ptrs = bb_ptrs;
                }
            } else {
                fns[i].iy_bb_ptrs = bb_ptrs;
            }
        }

        // Identify direct call sites (resident->resident, overlay->resident, or same-overlay)
        // where caller and callee share the same hoisted static-struct-array `IX` base and caller
        // passes its hoisted index param/local directly, enabling `{sym}__ix` / direct `IX` ABI.
        let mut fast_call_count = vec![0usize; n];
        let mut normal_call_count = vec![0usize; n];
        for (caller_idx, caller) in program.functions.iter().enumerate() {
            if caller.blocks.is_empty() {
                continue;
            }
            let cfg_opt: Option<aun_ir::cfg::Cfg> = if fns[caller_idx]
                .ix_static_elem
                .as_ref()
                .is_some_and(|ise| ise.hoist_local.is_some())
            {
                Some(aun_ir::cfg::Cfg::build(caller))
            } else {
                None
            };
            let mut caller_fast_calls: HashSet<(usize, usize)> = HashSet::new();
            let mut needs_inner_spill = false;
            for (bb_idx, bb) in caller.blocks.iter().enumerate() {
                for (inst_idx, inst) in bb.insts.iter().enumerate() {
                    let IrInst::Call { func: cid, args, .. } = inst else {
                        continue;
                    };
                    let cidx = *cid as usize;
                    if cidx >= n {
                        continue;
                    }
                    let callee = &program.functions[cidx];
                    let qualified = cidx != caller_idx
                        && can_direct_fast_ix_call(caller, callee)
                        && fns[cidx].ix_static_elem.as_ref().is_some_and(|k_ise| {
                            k_ise.hoist_param.is_some_and(|k_hp| {
                                call_site_matches_callee_ix(
                                    caller,
                                    &fns[caller_idx],
                                    cfg_opt.as_ref(),
                                    bb_idx,
                                    bb.id,
                                    inst_idx,
                                    args,
                                    k_ise,
                                    k_hp,
                                )
                            })
                        });
                    if qualified {
                        caller_fast_calls.insert((bb_idx, inst_idx));
                        fast_call_count[cidx] += 1;
                        if fns[caller_idx]
                            .ix_inner_region
                            .as_ref()
                            .is_some_and(|r| !r.use_iy && r.inner_bbs.contains(&bb.id))
                        {
                            needs_inner_spill = true;
                        }
                    } else {
                        normal_call_count[cidx] += 1;
                    }
                }
            }
            if needs_inner_spill && let Some(ref mut reg) = fns[caller_idx].ix_inner_region {
                reg.spill_outer_ix = true;
            }
            fns[caller_idx].ix_static_fast_calls = caller_fast_calls;
        }
        for (i, func) in program.functions.iter().enumerate() {
            if fast_call_count[i] > 0 {
                fns[i].has_ix_static_fast_entry = true;
                let is_private_direct = !func.is_pub
                    && func.export_name.is_none()
                    && func.name != "main"
                    && !func.is_test
                    && func.interrupt_source.is_none()
                    && !addr_taken_fns.contains(&i)
                    && !machine_method_fns.contains(&i);
                if normal_call_count[i] == 0 && is_private_direct {
                    fns[i].ix_static_only_fast = true;
                }
            }
        }
        // Propagate `hoist_param_dead_in_body` upward across fast-call chains where a caller only
        // forwards its hoisted index param to fast callees that themselves never materialize it.
        for _ in 0..4 {
            let mut dead_changed = false;
            for i in 0..n {
                if !fns[i].has_ix_static_fast_entry {
                    continue;
                }
                let Some((hp, index_vals, caller_len, cur_dead)) =
                    fns[i].ix_static_elem.as_ref().and_then(|ise| {
                        ise.hoist_param.map(|hp| {
                            (
                                hp,
                                ise.index_vals.clone(),
                                ise.len,
                                ise.hoist_param_dead_in_body,
                            )
                        })
                    })
                else {
                    continue;
                };
                if cur_dead {
                    continue;
                }
                let next_dead = is_hoist_param_dead_in_body_with_calls(
                    &program.functions[i],
                    hp,
                    &index_vals,
                    caller_len,
                    &fns[i].ix_static_fast_calls,
                    &fns,
                );
                if next_dead && let Some(ref mut ise) = fns[i].ix_static_elem {
                    ise.hoist_param_dead_in_body = true;
                    dead_changed = true;
                }
            }
            if !dead_changed {
                break;
            }
        }

        // Compute transitive callees of functions where `IX` must remain preserved across calls
        // (`uses_ix()`, `pub`, `addr_taken`, or `machine_method`), and set `save_ix`
        // only on functions that actually modify `IX` in their own prologue/calls.
        let mut must_preserve_ix = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        for (i, func) in program.functions.iter().enumerate() {
            if fns[i].uses_ix()
                || func.is_pub
                || addr_taken_fns.contains(&i)
                || machine_method_fns.contains(&i)
            {
                must_preserve_ix[i] = true;
                stack.push(i);
            }
        }
        while let Some(u) = stack.pop() {
            for &v in &callees[u] {
                if !must_preserve_ix[v] {
                    must_preserve_ix[v] = true;
                    stack.push(v);
                }
            }
        }
        for (i, func) in program.functions.iter().enumerate() {
            let calls_ix_in_reg = callees[i].iter().any(|&c| fns[c].ix_in_reg);
            let pinned_fast_only = fns[i].ix_static_only_fast
                && fns[i].ix_inner_region.as_ref().is_none_or(|r| r.use_iy);
            let modifies_ix = (fns[i].uses_ix() && !fns[i].ix_in_reg && !pinned_fast_only)
                || (!fns[i].uses_ix() && calls_ix_in_reg);
            fns[i].save_ix = modifies_ix && func.interrupt_source.is_none() && must_preserve_ix[i];
        }

        for (i, func) in program.functions.iter().enumerate() {
            if fns[i].is_abs_i16_leaf {
                continue;
            }
            fns[i].reg_alloc = regalloc::allocate_fn_regs_full(
                program,
                func,
                fns[i].uses_reg_param1,
                fns[i].uses_reg_param2,
                &fns[i].extra_reg_params,
                fns[i].ix_slot(),
                fns[i].iy_stepped_slot,
                None,
                &fns[i].byte_copy_loops,
                &fns[i].iy_bb_ptrs,
            );
        }

        let mut fn_clobbers = regalloc::compute_fn_clobbers(program, &fns);
        // Refine register allocation using converged IPRA callee clobber masks so per-register
        // `live_calls` profitability reflects whether callees actually clobber `B` vs `C`.
        for _ in 0..4 {
            for (i, func) in program.functions.iter().enumerate() {
                if fns[i].is_abs_i16_leaf {
                    continue;
                }
                fns[i].reg_alloc = regalloc::allocate_fn_regs_full(
                    program,
                    func,
                    fns[i].uses_reg_param1,
                    fns[i].uses_reg_param2,
                    &fns[i].extra_reg_params,
                    fns[i].ix_slot(),
                    fns[i].iy_stepped_slot,
                    Some(&fn_clobbers),
                    &fns[i].byte_copy_loops,
                    &fns[i].iy_bb_ptrs,
                );
            }
            let next_clobbers = regalloc::compute_fn_clobbers(program, &fns);
            if next_clobbers == fn_clobbers {
                break;
            }
            fn_clobbers = next_clobbers;
        }
        for (i, func) in program.functions.iter().enumerate() {
            fns[i].direct_reg_dsts = collect_direct_reg_dsts(program, func, &fns[i].reg_alloc);
            let (remat_slots, remat_dead_loads) =
                collect_remat_global_slots(program, func, &fns[i]);
            fns[i].remat_global_slots = remat_slots;
            fns[i].remat_dead_loads = remat_dead_loads;
            fns[i].entry_direct_params =
                collect_entry_direct_params(program, func, &fns[i], &smc_self_dropped);
        }
        Self {
            fns,
            fn_clobbers,
            smc_self_dropped,
        }
    }

    /// Returns the set of Z80 function symbols that preserve `B`, `C`, or both across calls,
    /// so `peephole::promote_single_block_spills_to_bc` must NOT introduce new `B`/`C` clobbers.
    pub fn no_bc_fns(&self, program: &IrProgram) -> HashSet<String> {
        let mut out = HashSet::new();
        for (i, func) in program.functions.iter().enumerate() {
            if !func.is_test && !self.fn_clobbers[i].contains(RegMask::BC) {
                let sym = z80_sym(&func.name);
                if self.fns[i].has_ix_static_fast_entry {
                    out.insert(format!("{sym}__ix"));
                }
                out.insert(sym);
            }
        }
        out
    }
}

pub(crate) fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(it) | IrType::Fixed { base: it, .. } => it.is_signed(),
        _ => false,
    }
}

pub(crate) fn bb_uses_val(bb: &BasicBlock, target: ValueId) -> bool {
    if bb.insts.iter().any(|i| i.uses_val(target)) {
        return true;
    }
    matches!(
        bb.term,
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
    )
}

pub(crate) fn count_val_uses(func: &IrFunction, target: ValueId) -> usize {
    let mut n = 0usize;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst.uses_val(target) {
                n += 1;
            }
        }
        if matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
        ) {
            n += 1;
        }
    }
    n
}

pub(crate) fn is_val_used_outside_term(
    func: &IrFunction,
    target: ValueId,
    skip_bb_idx: usize,
) -> bool {
    for (idx, bb) in func.blocks.iter().enumerate() {
        if bb.insts.iter().any(|inst| inst.uses_val(target)) {
            return true;
        }
        if idx != skip_bb_idx
            && matches!(
                bb.term,
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
            )
        {
            return true;
        }
    }
    false
}

/// Checks if a `LoadLocal` of a register-allocated slot (`B`/`C`/`BC`) at
/// `(bb_idx, inst_idx)` can stay in its assigned register without spilling to scratch RAM.
pub(crate) fn can_alias_reg_load(
    program: &IrProgram,
    func: &IrFunction,
    reg_alloc: &FnRegAlloc,
    fn_clobbers: &[RegMask],
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    reg: RegLoc,
) -> bool {
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let reg_sz = reg.byte_size();
    let bb = &func.blocks[bb_idx];
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if !inst.uses_val(dst) {
            continue;
        }
        let supported = match inst {
            IrInst::StoreLocal { val, .. } => *val == dst,
            IrInst::StorePtr { addr, val, .. } => *val == dst && *addr != dst,
            IrInst::LoadPtr { addr, .. } => reg_sz == 2 && *addr == dst,
            IrInst::FieldAddr { base, .. } => reg_sz == 2 && *base == dst,
            IrInst::IndexAddr { base, index, .. } => {
                (reg_sz == 1 && *index == dst && *base != dst)
                    || (reg_sz == 2 && *base == dst && *index != dst)
            }
            IrInst::Cast {
                from_ty, to_ty, val, ..
            } => {
                *val == dst
                    && if reg_sz == 1 {
                        matches!(
                            (program.type_size(from_ty), program.type_size(to_ty)),
                            (1, 1) | (1, 2)
                        )
                    } else {
                        matches!(
                            (program.type_size(from_ty), program.type_size(to_ty)),
                            (2, 1) | (2, 2)
                        )
                    }
            }
            IrInst::Call { args, .. } => {
                // Emitting `a1` into `E`/`DE` precedes loading `a0`/`a2`, so don't keep `a0`/`a2`
                // aliased in `D`/`E` when a second argument is present.
                !(reg.mask().intersects(RegMask::DE)
                    && args.len() >= 2
                    && (args.first() == Some(&dst) || args.get(2) == Some(&dst)))
            }
            IrInst::ExternCall { .. } | IrInst::UnOp { .. } => true,
            IrInst::PortOut { val, port } => reg_sz == 1 && *val == dst && *port != dst,
            IrInst::BinOp {
                op,
                ty,
                lhs,
                rhs,
                ..
            } => {
                // 8-bit fallback ALU/compare uses `D` as scratch (`ld d, a`), so never alias `D`
                // directly into a `BinOp` operand.
                if reg == RegLoc::D {
                    false
                } else {
                    let is_cmp = matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    );
                    if is_cmp {
                        true
                } else if reg_sz == 1 {
                    program.type_size(ty) == 1
                        && (matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                        ) || (matches!(op, IrBinOp::Shl | IrBinOp::Shr)
                            && *lhs == dst
                            && *rhs != dst
                            && func.blocks[bb_idx].insts[..inst_idx]
                                .iter()
                                .any(|pi| matches!(pi, IrInst::ConstInt { dst: cd, .. } if *cd == *rhs))))
                        && !(*lhs == dst && *rhs == dst)
                } else {
                    program.type_size(ty) == 2
                        && matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                        )
                    }
                }
            }
            _ => false,
        };
        if !supported {
            return false;
        }
        last_use = Some(j);
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        lu
    } else {
        return true;
    };
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for pi in &bb.insts[..=inst_idx] {
        if let IrInst::ConstInt { dst: cd, val, .. } = pi {
            const_ints.insert(*cd, *val);
        }
    }
    for (j, inst) in bb.insts.iter().enumerate().take(end_idx).skip(inst_idx + 1) {
        if let IrInst::ConstInt { dst: cd, val, .. } = inst {
            const_ints.insert(*cd, *val);
            continue;
        }
        if regalloc::inst_internal_clobber_mask(program, inst, &const_ints).intersects(reg.mask()) {
            return false;
        }
        match inst {
            IrInst::StoreLocal { slot, .. } => {
                if let Some(other_reg) = reg_alloc.slot_reg(*slot)
                    && other_reg.mask().intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::Call { func: cid, .. } => {
                let cm = fn_clobbers
                    .get(*cid as usize)
                    .copied()
                    .unwrap_or(RegMask::BC);
                if cm.intersects(reg.mask())
                    && !reg_alloc.call_live_mask(bb_idx, j).intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::ExternCall { extern_fn, .. } => {
                let em = regalloc::extern_clobber_mask(&program.externs[*extern_fn as usize]);
                if em.intersects(reg.mask())
                    && !reg_alloc.call_live_mask(bb_idx, j).intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::CallIndirect {
                sig: Some(sig_id), ..
            } => {
                let fm = regalloc::fn_ptr_clobber_mask(&program.fn_ptr_sigs[*sig_id as usize]);
                if fm.intersects(reg.mask())
                    && !reg_alloc.call_live_mask(bb_idx, j).intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::CallIndirect { sig: None, .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. } => {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Checks if `LoadLocal { dst, slot }` at `inst_idx` in `bb_idx` can safely alias `slot_addr`
/// directly (0 instructions emitted!) without being clobbered before its last use.
pub(crate) fn can_alias_local_load(
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    slot: SlotId,
) -> bool {
    let is_slice_slot = matches!(
        func.locals.get(slot as usize).map(|l| &l.ty),
        Some(IrType::Slice { .. } | IrType::ConstSlice(_))
    );
    let slot_truly_escaped = func.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            if let IrInst::AddrLocal { dst: ad, slot: s } = inst
                && *s == slot
            {
                func.blocks.iter().any(|ub| {
                    ub.insts.iter().any(|u| {
                        u.uses_val(*ad)
                            && !matches!(u, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == *ad)
                    }) || matches!(
                        ub.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == *ad
                    )
                })
            } else {
                false
            }
        })
    });
    if is_slice_slot {
        let unmodified_unescaped = !slot_truly_escaped
            && !func.blocks.iter().any(|b| {
                b.insts.iter().any(|inst| {
                    matches!(inst, IrInst::StoreLocal { slot: s, .. } if *s == slot)
                })
            });
        if unmodified_unescaped {
            return true;
        }
    }
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if inst.uses_val(dst) {
            last_use = Some(j);
        }
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        if matches!(bb.insts[lu], IrInst::StateTransition { .. }) {
            return false;
        }
        lu
    } else {
        return true;
    };
    let is_non_escaped = !slot_truly_escaped;
    for inst in &bb.insts[inst_idx + 1..end_idx] {
        match inst {
            IrInst::StoreLocal { slot: s, .. } if *s == slot => return false,
            IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
                if is_non_escaped => {}
            IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::InlineAsm { .. } => return false,
            _ => {}
        }
    }
    true
}

/// Checks if a `LoadPtr` from `(ix + d)` at `(bb_idx, inst_idx)` can be kept as a lazy
/// `ix_val_loads` entry (0 scratch spill!) and loaded directly by every consumer in `bb_idx`.
pub(crate) fn can_alias_ix_load(
    program: &IrProgram,
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    ix_local_slot: Option<SlotId>,
) -> bool {
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    for pi in &bb.insts[..=inst_idx] {
        if let IrInst::ConstInt { dst: cd, .. } = pi {
            const_ints.insert(*cd);
        }
    }
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if let IrInst::ConstInt { dst: cd, .. } = inst {
            const_ints.insert(*cd);
        }
        if !inst.uses_val(dst) {
            continue;
        }
        let supported = match inst {
            IrInst::StoreLocal { val, .. } => *val == dst,
            IrInst::StorePtr { addr, val, .. } => *val == dst && *addr != dst,
            IrInst::LoadPtr { addr, .. } => *addr == dst,
            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => *slice == dst,
            IrInst::FixedInt { val, .. } => *val == dst,
            IrInst::Cast {
                from_ty, to_ty, val, ..
            } => {
                *val == dst
                    && matches!(
                        (program.type_size(from_ty), program.type_size(to_ty)),
                        (1, 1) | (1, 2) | (2, 1) | (2, 2) | (4, 1) | (4, 2) | (4, 4)
                    )
            }
            IrInst::CallIndirect { addr, args, .. } => {
                *addr == dst && !args.iter().any(|(a, _)| *a == dst)
            }
            IrInst::BinOp {
                dst: bd,
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } => {
                if fused_cmp_dsts.contains(bd)
                    || matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    )
                {
                    true
                } else {
                    let sz = program.type_size(ty);
                    match sz {
                        1 => {
                            (*mode != ArithMode::Saturating
                                || matches!(op, IrBinOp::Add | IrBinOp::Sub))
                                && matches!(
                                    op,
                                    IrBinOp::Add
                                        | IrBinOp::Sub
                                        | IrBinOp::BitAnd
                                        | IrBinOp::BitOr
                                        | IrBinOp::BitXor
                                )
                                && !(*lhs == dst && *rhs == dst)
                        }
                        2 => {
                            matches!(
                                op,
                                IrBinOp::Add
                                    | IrBinOp::Sub
                                    | IrBinOp::BitAnd
                                    | IrBinOp::BitOr
                                    | IrBinOp::BitXor
                                    | IrBinOp::Shl
                                    | IrBinOp::Shr
                            ) || (*op == IrBinOp::Mul
                                && ((*lhs == dst && const_ints.contains(rhs))
                                    || (*rhs == dst && const_ints.contains(lhs))))
                        }
                        _ => false,
                    }
                }
            }
            _ => false,
        };
        if !supported {
            return false;
        }
        last_use = Some(j);
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        lu
    } else {
        return true;
    };
    for inst in &bb.insts[inst_idx + 1..end_idx] {
        match inst {
            IrInst::StoreLocal { slot, .. } if ix_local_slot == Some(*slot) => return false,
            IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::InlineAsm { .. } => return false,
            _ => {}
        }
    }
    true
}

/// Checks if a non-volatile `LoadPtr` from a constant address (`AddrGlobal` / `AddrLocal` /
/// constant `FieldAddr` / `IndexAddr`) can be aliased directly by every consumer in `bb_idx`
/// without copying to scratch RAM.
pub(crate) fn can_alias_const_addr_load(
    program: &IrProgram,
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    src: ConstAddrSrc,
) -> bool {
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    for pi in &bb.insts[..=inst_idx] {
        if let IrInst::ConstInt { dst: cd, .. } = pi {
            const_ints.insert(*cd);
        }
    }
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if let IrInst::ConstInt { dst: cd, .. } = inst {
            const_ints.insert(*cd);
        }
        if !inst.uses_val(dst) {
            continue;
        }
        let supported = match inst {
            IrInst::StoreLocal { val, .. } => *val == dst,
            IrInst::StorePtr { addr, val, .. } => *val == dst && *addr != dst,
            IrInst::LoadPtr { addr, .. } => *addr == dst,
            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => *slice == dst,
            IrInst::FieldAddr { base, .. } => *base == dst,
            IrInst::IndexAddr { base, index, .. } => *base == dst && *index != dst,
            IrInst::Cast {
                from_ty, to_ty, val, ..
            } => {
                *val == dst
                    && matches!(
                        (program.type_size(from_ty), program.type_size(to_ty)),
                        (1 | 2 | 4, 1 | 2 | 4)
                    )
            }
            IrInst::UnOp { val, .. } => *val == dst,
            IrInst::PortOut { val, port } => *val == dst && *port != dst,
            IrInst::Assert { cond, .. } => *cond == dst,
            IrInst::Call { .. } | IrInst::ExternCall { .. } | IrInst::CallIndirect { .. } => true,
            IrInst::BinOp {
                op,
                ty,
                lhs,
                rhs,
                ..
            } => {
                if matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                ) {
                    true
                } else {
                    let sz = program.type_size(ty);
                    match sz {
                        1 => true,
                        2 => {
                            *op != IrBinOp::Mul
                                || (*lhs == dst && const_ints.contains(rhs))
                                || (*rhs == dst && const_ints.contains(lhs))
                        }
                        4 => matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                                | IrBinOp::Shl
                                | IrBinOp::Shr
                        ),
                        _ => false,
                    }
                }
            }
            _ => false,
        };
        if !supported {
            return false;
        }
        last_use = Some(j);
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        if matches!(bb.insts[lu], IrInst::StateTransition { .. }) {
            return false;
        }
        lu
    } else {
        return true;
    };
    let fn_bases = collect_global_bases(func);
    let fn_local_addrs = collect_local_addrs(func);
    // If any ISR exists and may write the target global, do not rematerialize across calls/stores.
    let target_gid_opt = match src {
        ConstAddrSrc::Global(gid) => Some(gid),
        ConstAddrSrc::Local(_) => None,
    };
    let isr_may_write_target = target_gid_opt.is_some_and(|gid| {
        program
            .functions
            .iter()
            .any(|f| program.is_isr_root(f) && callee_may_write_global(program, f.id, gid))
    });
    for inst in &bb.insts[inst_idx + 1..end_idx] {
        match inst {
            IrInst::StoreLocal { slot, .. } => {
                if matches!(src, ConstAddrSrc::Local(ls) if ls == *slot) {
                    return false;
                }
            }
            IrInst::StorePtr { addr, .. }
            | IrInst::MemSet { dst_addr: addr, .. }
            | IrInst::MemCopy { dst_addr: addr, .. }
            | IrInst::MemFill { dst_addr: addr, .. } => {
                let safe = target_gid_opt.is_some_and(|gid| {
                    !isr_may_write_target
                        && (fn_local_addrs.contains(addr)
                            || fn_bases
                                .get(addr)
                                .is_some_and(|&wg| globals_disjoint(program, wg, gid)))
                });
                if !safe {
                    return false;
                }
            }
            IrInst::Call { func: cid, .. } => {
                let safe = target_gid_opt.is_some_and(|gid| {
                    !isr_may_write_target && !callee_may_write_global(program, *cid, gid)
                });
                if !safe {
                    return false;
                }
            }
            IrInst::LoadPtr { volatile: true, .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::InlineAsm { .. } => return false,
            _ => {}
        }
    }
    true
}

fn globals_disjoint(program: &IrProgram, g1: u32, g2: u32) -> bool {
    if g1 == g2 {
        return false;
    }
    let d1 = &program.globals[g1 as usize];
    let d2 = &program.globals[g2 as usize];
    if let (Some(a1), Some(a2)) = (d1.fixed_addr, d2.fixed_addr) {
        let s1 = program.type_size(&d1.ty);
        let s2 = program.type_size(&d2.ty);
        let e1 = u32::from(a1) + u32::from(s1);
        let e2 = u32::from(a2) + u32::from(s2);
        return e1 <= u32::from(a2) || e2 <= u32::from(a1);
    }
    // Two non-overlapping globals (at least one Uchiguri-allocated) are disjoint.
    true
}

fn collect_global_bases(f: &IrFunction) -> HashMap<ValueId, u32> {
    let mut bases: HashMap<ValueId, u32> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let IrInst::AddrGlobal { dst, global } = inst {
                bases.insert(*dst, *global);
            }
        }
    }
    loop {
        let mut ch = false;
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::FieldAddr { dst, base, .. }
                    | IrInst::IndexAddr { dst, base, .. } => {
                        if !bases.contains_key(dst)
                            && let Some(&g) = bases.get(base)
                        {
                            bases.insert(*dst, g);
                            ch = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ch {
            break;
        }
    }
    bases
}

fn collect_local_addrs(f: &IrFunction) -> HashSet<ValueId> {
    let mut locals: HashSet<ValueId> = HashSet::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let IrInst::AddrLocal { dst, .. } = inst {
                locals.insert(*dst);
            }
        }
    }
    loop {
        let mut ch = false;
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::FieldAddr { dst, base, .. }
                    | IrInst::IndexAddr { dst, base, .. } => {
                        if !locals.contains(dst) && locals.contains(base) {
                            locals.insert(*dst);
                            ch = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ch {
            break;
        }
    }
    locals
}

fn callee_may_write_global(program: &IrProgram, start_cid: u32, target_gid: u32) -> bool {
    let gdef = &program.globals[target_gid as usize];
    if gdef.volatile || gdef.owned_by_irq.is_some() {
        return true;
    }
    let mut visited: HashSet<u32> = HashSet::new();
    let mut stack: Vec<u32> = vec![start_cid];
    while let Some(cid) = stack.pop() {
        if !visited.insert(cid) {
            continue;
        }
        let Some(cf) = program.functions.get(cid as usize) else {
            return true;
        };
        let cbases = collect_global_bases(cf);
        let clocals = collect_local_addrs(cf);
        for cbb in &cf.blocks {
            for cinst in &cbb.insts {
                match cinst {
                    IrInst::Call { func: next_cid, .. } => {
                        stack.push(*next_cid);
                    }
                    IrInst::StorePtr { addr, .. }
                    | IrInst::MemSet { dst_addr: addr, .. }
                    | IrInst::MemCopy { dst_addr: addr, .. }
                    | IrInst::MemFill { dst_addr: addr, .. }
                    | IrInst::BcdFromInt { out: addr, .. }
                    | IrInst::BcdRight { out: addr, .. }
                    | IrInst::BcdChain { out: addr, .. }
                    | IrInst::BcdChainConst { out: addr, .. }
                    | IrInst::PoolAlloc {
                        pool_addr: addr, ..
                    }
                    | IrInst::PoolFree {
                        pool_addr: addr, ..
                    }
                    | IrInst::QueuePush {
                        queue_addr: addr, ..
                    }
                    | IrInst::QueuePop {
                        queue_addr: addr, ..
                    } => {
                        if !clocals.contains(addr)
                            && !cbases
                                .get(addr)
                                .is_some_and(|&wg| globals_disjoint(program, wg, target_gid))
                        {
                            return true;
                        }
                    }
                    IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::InlineAsm { .. } => return true,
                    _ => {}
                }
            }
        }
    }
    false
}

fn inst_may_write_global(
    program: &IrProgram,
    inst: &IrInst,
    fn_bases: &HashMap<ValueId, u32>,
    fn_local_addrs: &HashSet<ValueId>,
    gid: u32,
) -> bool {
    match inst {
        IrInst::StorePtr { addr, .. }
        | IrInst::MemSet { dst_addr: addr, .. }
        | IrInst::MemCopy { dst_addr: addr, .. }
        | IrInst::MemFill { dst_addr: addr, .. }
        | IrInst::BcdFromInt { out: addr, .. }
        | IrInst::BcdRight { out: addr, .. }
        | IrInst::BcdChain { out: addr, .. }
        | IrInst::BcdChainConst { out: addr, .. }
        | IrInst::PoolAlloc {
            pool_addr: addr, ..
        }
        | IrInst::PoolFree {
            pool_addr: addr, ..
        }
        | IrInst::QueuePush {
            queue_addr: addr, ..
        }
        | IrInst::QueuePop {
            queue_addr: addr, ..
        } => {
            !fn_local_addrs.contains(addr)
                && !fn_bases
                    .get(addr)
                    .is_some_and(|&wg| globals_disjoint(program, wg, gid))
        }
        IrInst::Call { func: cid, .. } => callee_may_write_global(program, *cid, gid),
        IrInst::ExternCall { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::StateDispatch { .. }
        | IrInst::StateTransition { .. }
        | IrInst::InlineAsm { .. }
        | IrInst::BankEnter { .. }
        | IrInst::BankExit { .. } => true,
        _ => false,
    }
}

/// Identifies spilled single-def local slots whose sole `StoreLocal` copies a non-volatile
/// constant-offset resident global that cannot be written while the slot is live (#148).
fn collect_remat_global_slots(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
) -> (HashMap<SlotId, (u32, u16)>, HashSet<ValueId>) {
    let mut remat_slots = HashMap::new();
    let mut dead_loads = HashSet::new();
    let n_slots = func.locals.len();
    if n_slots <= func.param_count || func.blocks.is_empty() {
        return (remat_slots, dead_loads);
    }

    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut const_global_addrs: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut store_sites: Vec<Vec<(usize, usize, ValueId)>> = vec![Vec::new(); n_slots];
    let mut load_sites: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_slots];
    let mut addr_taken = vec![false; n_slots];

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    let g = &program.globals[*global as usize];
                    if !g.in_rom && !g.is_extern && !g.volatile && g.owned_by_irq.is_none() {
                        const_global_addrs.insert(*dst, (*global, 0));
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = const_global_addrs.get(base) {
                        const_global_addrs.insert(*dst, (gid, off.wrapping_add(*byte_offset)));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(gid, off)) = const_global_addrs.get(base)
                        && let Some(&c_idx) = const_ints.get(index)
                    {
                        const_global_addrs.insert(
                            *dst,
                            (gid, off.wrapping_add((c_idx as u16).wrapping_mul(*elem_size))),
                        );
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty,
                    val,
                } => {
                    if program.type_size(from_ty) == 2
                        && program.type_size(to_ty) == 2
                        && let Some(&ga) = const_global_addrs.get(val)
                    {
                        const_global_addrs.insert(*dst, ga);
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        store_sites[s].push((bi, ii, *val));
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        load_sites[s].push((bi, ii));
                    }
                }
                IrInst::AddrLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        addr_taken[s] = true;
                    }
                }
                _ => {}
            }
        }
    }

    let fn_bases = collect_global_bases(func);
    let fn_local_addrs = collect_local_addrs(func);

    for s in func.param_count..n_slots {
        let slot = s as SlotId;
        if addr_taken[s]
            || fa.escaped_locals.get(s).copied().unwrap_or(true)
            || fa.ix_slot() == Some(slot)
            || fa.iy_local_slot.is_some_and(|(is, _)| is == slot)
            || fa.iy_stepped_slot == Some(slot)
            || fa.is_ix_alias_slot(slot)
            || fa.reg_alloc.slot_reg(slot).is_some()
            || fa.byte_copy_loops.iter().any(|bcl| {
                bcl.src_slot == slot || bcl.dst_slot == slot || bcl.cnt_slot == slot
            })
        {
            continue;
        }
        let slot_sz = program.type_size(&func.locals[s].ty);
        if !matches!(slot_sz, 1 | 2 | 4) {
            continue;
        }
        if store_sites[s].len() != 1 || load_sites[s].is_empty() {
            continue;
        }
        let (def_bi, def_ii, val) = store_sites[s][0];
        if fa.direct_reg_dsts.contains_key(&val)
            || fa.iy_bb_ptrs.values().any(|&v| v == val)
            || fa.iy_fn_ptr == Some(val)
        {
            continue;
        }
        let Some((load_ii, gid, byte_off)) =
            func.blocks[def_bi].insts[..def_ii]
                .iter()
                .enumerate()
                .rev()
                .find_map(|(ii, inst)| match inst {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } if *dst == val && program.type_size(ty) == slot_sz => {
                        const_global_addrs.get(addr).map(|&(g, o)| (ii, g, o))
                    }
                    _ => None,
                })
        else {
            continue;
        };

        // Any ISR that may write `gid` forbids rematerializing across live range.
        if program
            .functions
            .iter()
            .any(|f| program.is_isr_root(f) && callee_may_write_global(program, f.id, gid))
        {
            continue;
        }

        // Check whether any write to `gid` can occur between `load_ii` and any `LoadLocal(slot)`.
        let all_in_def_bb_after = load_sites[s]
            .iter()
            .all(|&(lbi, lii)| lbi == def_bi && lii > def_ii);
        let may_write = if all_in_def_bb_after {
            let max_load_ii = load_sites[s].iter().map(|&(_, lii)| lii).max().unwrap();
            func.blocks[def_bi].insts[load_ii + 1..max_load_ii]
                .iter()
                .any(|inst| inst_may_write_global(program, inst, &fn_bases, &fn_local_addrs, gid))
        } else {
            func.blocks.iter().any(|bb| {
                bb.insts.iter().any(|inst| {
                    inst_may_write_global(program, inst, &fn_bases, &fn_local_addrs, gid)
                })
            })
        };
        if may_write {
            continue;
        }

        remat_slots.insert(slot, (gid, byte_off));
        if count_val_uses(func, val) == 1 {
            dead_loads.insert(val);
        }
    }

    (remat_slots, dead_loads)
}

/// Identifies 1-byte register parameters (`A`, `E`, `C`, `B`, `D`) whose sole use in the
/// entire function is in `bb0` before any instruction clobbers their entry register (#150).
/// Skipping the prologue spill lets `put_str` emit `ld b, c; ld c, a` and `fill_box` store
/// incoming registers straight into a struct literal without an Uchiguri round-trip.
fn collect_entry_direct_params(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    smc_self_dropped: &HashSet<(u32, String)>,
) -> HashMap<SlotId, EntryParamReg> {
    let mut out = HashMap::new();
    if func.is_test
        || func.interrupt_source.is_some()
        || func.blocks.is_empty()
        || func.param_count == 0
        || fa.ix_static_elem.is_some()
    {
        return out;
    }

    let size = |s: usize| program.type_size(&func.locals[s].ty);
    let mut raw_cands: Vec<(SlotId, EntryParamReg)> = Vec::new();
    if func.param_count > 0 && size(0) == 1 && fa.ix_param_slot != Some(0) {
        raw_cands.push((0, EntryParamReg::A));
    }
    if fa.uses_reg_param1 && func.param_count > 1 && size(1) == 1 && fa.ix_param_slot != Some(1) {
        raw_cands.push((1, EntryParamReg::Reg(RegLoc::E)));
    }
    if fa.uses_reg_param2 && func.param_count > 2 && size(2) == 1 {
        raw_cands.push((2, EntryParamReg::Reg(RegLoc::C)));
    }
    for &(p, reg) in &fa.extra_reg_params {
        if p < func.locals.len() && size(p) == 1 {
            raw_cands.push((p as SlotId, EntryParamReg::Reg(reg)));
        }
    }
    if raw_cands.is_empty() {
        return out;
    }

    // Track constant addresses and constant ints in bb0.
    let bb0 = &func.blocks[0];
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    let mut const_addrs: HashSet<ValueId> = HashSet::new();
    for inst in &bb0.insts {
        match inst {
            IrInst::ConstInt { dst, .. } => {
                const_ints.insert(*dst);
            }
            IrInst::AddrLocal { dst, .. } => {
                const_addrs.insert(*dst);
            }
            IrInst::AddrGlobal { dst, global } => {
                let g = &program.globals[*global as usize];
                if !g.in_rom && !g.is_extern {
                    const_addrs.insert(*dst);
                }
            }
            IrInst::FieldAddr { dst, base, .. } if const_addrs.contains(base) => {
                const_addrs.insert(*dst);
            }
            IrInst::IndexAddr {
                dst, base, index, ..
            } if const_addrs.contains(base) && const_ints.contains(index) => {
                const_addrs.insert(*dst);
            }
            _ => {}
        }
    }

    // Count slot accesses across the whole function.
    let n_slots = func.locals.len();
    let mut load_sites: Vec<Vec<(usize, usize, ValueId)>> = vec![Vec::new(); n_slots];
    let mut store_count = vec![0usize; n_slots];
    let mut addr_count = vec![0usize; n_slots];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) < n_slots => {
                    load_sites[*slot as usize].push((bi, ii, *dst));
                }
                IrInst::StoreLocal { slot, .. } if (*slot as usize) < n_slots => {
                    store_count[*slot as usize] += 1;
                }
                IrInst::AddrLocal { slot, .. } if (*slot as usize) < n_slots => {
                    addr_count[*slot as usize] += 1;
                }
                _ => {}
            }
        }
    }

    // Filter to eligible single-use-in-bb0 candidates: slot -> (reg, load_ii, load_dst, use_ii).
    let mut eligible: HashMap<SlotId, (EntryParamReg, usize, ValueId, usize)> = HashMap::new();
    for (slot, ep_reg) in raw_cands {
        let s = slot as usize;
        if fa.reg_alloc.slot_reg(slot).is_some()
            || fa.ix_slot() == Some(slot)
            || fa.iy_local_slot.is_some_and(|(is, _)| is == slot)
            || fa.iy_stepped_slot == Some(slot)
            || fa.is_ix_alias_slot(slot)
            || fa.escaped_locals.get(s).copied().unwrap_or(true)
            || fa.byte_copy_loops.iter().any(|bcl| {
                bcl.src_slot == slot || bcl.dst_slot == slot || bcl.cnt_slot == slot
            })
            || store_count[s] != 0
            || addr_count[s] != 0
            || load_sites[s].len() != 1
        {
            continue;
        }
        let (lbi, load_ii, load_dst) = load_sites[s][0];
        if lbi != 0
            || fa.direct_reg_dsts.contains_key(&load_dst)
            || fa.iy_bb_ptrs.values().any(|&v| v == load_dst)
            || fa.iy_fn_ptr == Some(load_dst)
        {
            continue;
        }
        if count_val_uses(func, load_dst) != 1 {
            continue;
        }
        // Check prologue register conflicts for Reg(r): no other param may be moved into `r`.
        if let EntryParamReg::Reg(r) = ep_reg {
            let prologue_clobbers_r = (0..func.param_count).any(|q| {
                q as SlotId != slot
                    && fa
                        .reg_alloc
                        .slot_reg(q as SlotId)
                        .is_some_and(|qr| qr.mask().intersects(r.mask()))
            });
            if prologue_clobbers_r {
                continue;
            }
        }
        // Find the unique consumer in bb0 after load_ii.
        let Some(use_ii) = bb0
            .insts
            .iter()
            .enumerate()
            .skip(load_ii + 1)
            .find_map(|(ii, inst)| inst.uses_val(load_dst).then_some(ii))
        else {
            continue;
        };
        let consumer_ok = match &bb0.insts[use_ii] {
            IrInst::StoreLocal { val, ty, .. } => *val == load_dst && program.type_size(ty) == 1,
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: false,
            } => *val == load_dst && program.type_size(ty) == 1 && const_addrs.contains(addr),
            IrInst::Cast {
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
                ..
            } => matches!(ep_reg, EntryParamReg::A) && *val == load_dst,
            IrInst::StateDispatch {
                machine_id,
                method,
                args,
                ..
            } => {
                matches!(ep_reg, EntryParamReg::A)
                    && args.len() == 1
                    && args[0] == load_dst
                    && smc_self_dropped.contains(&(*machine_id, method.clone()))
            }
            _ => false,
        };
        if !consumer_ok {
            continue;
        }
        eligible.insert(slot, (ep_reg, load_ii, load_dst, use_ii));
    }

    if eligible.is_empty() {
        return out;
    }

    // Track LoadLocal values that are known to live in a register (no A clobber on reg->reg move).
    let mut reg_load_vals: HashSet<ValueId> = HashSet::new();
    for (ii, inst) in bb0.insts.iter().enumerate() {
        if let IrInst::LoadLocal { dst, slot, .. } = inst {
            if fa.reg_alloc.slot_reg(*slot).is_some()
                || eligible.contains_key(slot)
            {
                reg_load_vals.insert(*dst);
            }
        }
        let _ = ii;
    }
    let p0_load_dst = eligible.get(&0).map(|&(_, _, d, _)| d);

    // Pass 1: resolve all non-A candidates (E, C, B, D) by walking bb0 prefix.
    let all_regs = RegMask(0xFF);
    let mut clobbered_regs = RegMask::NONE;
    let mut accepted_non_a: HashSet<SlotId> = HashSet::new();
    let max_use_ii = eligible.values().map(|&(_, _, _, u)| u).max().unwrap_or(0);
    for (ii, inst) in bb0.insts.iter().enumerate().take(max_use_ii + 1) {
        // Accept any non-A candidate whose consumer is at `ii` and whose reg is still intact.
        for (&slot, &(ep_reg, _, _, use_ii)) in &eligible {
            if use_ii == ii
                && let EntryParamReg::Reg(r) = ep_reg
                && !clobbered_regs.intersects(r.mask())
            {
                accepted_non_a.insert(slot);
                out.insert(slot, ep_reg);
            }
        }
        // Update clobbered_regs for `inst`.
        match inst {
            IrInst::AddrLocal { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. } => {}
            IrInst::LoadLocal { dst, slot, .. } => {
                if fa.reg_alloc.slot_reg(*slot).is_none()
                    && !eligible.contains_key(slot)
                    && !can_alias_local_load(func, 0, ii, *dst, *slot)
                {
                    clobbered_regs = all_regs;
                }
            }
            IrInst::StorePtr {
                addr,
                ty,
                volatile: false,
                ..
            } if program.type_size(ty) == 1 && const_addrs.contains(addr) => {
                // `ld (const), a` / `ld a, r; ld (const), a`: does not clobber B/C/D/E.
            }
            IrInst::StoreLocal { slot, ty, .. } if program.type_size(ty) == 1 => {
                if let Some(r_dst) = fa.reg_alloc.slot_reg(*slot) {
                    clobbered_regs = clobbered_regs.union(r_dst.mask());
                }
            }
            _ => {
                clobbered_regs = all_regs;
            }
        }
    }

    // Pass 2: resolve p0 (`A`) if prologue preserves `A` and no instruction in bb0[0..use_ii] clobbers `A`.
    if let Some(&(_, _, _, p0_use_ii)) = eligible.get(&0) {
        let prologue_keeps_a = (!fa.uses_reg_param1
            || fa.ix_param_slot == Some(1)
            || fa.reg_alloc.slot_reg(1).is_some()
            || accepted_non_a.contains(&1)
            || size(1) != 1)
            && fa.extra_reg_params.iter().all(|&(p, reg)| {
                fa.reg_alloc.slot_reg(p as SlotId) == Some(reg)
                    || accepted_non_a.contains(&(p as SlotId))
            });
        if prologue_keeps_a {
            let mut a_ok = true;
            for (ii, inst) in bb0.insts.iter().enumerate().take(p0_use_ii) {
                match inst {
                    IrInst::AddrLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. } => {}
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if fa.reg_alloc.slot_reg(*slot).is_none()
                            && !accepted_non_a.contains(slot)
                            && *slot != 0
                            && !can_alias_local_load(func, 0, ii, *dst, *slot)
                        {
                            a_ok = false;
                            break;
                        }
                    }
                    IrInst::StoreLocal { slot, val, ty } if program.type_size(ty) == 1 => {
                        if fa.reg_alloc.slot_reg(*slot).is_some()
                            && (const_ints.contains(val)
                                || reg_load_vals.contains(val)
                                || Some(*val) == p0_load_dst)
                        {
                            // `ld r, k` or `ld r, r2`: preserves `A`!
                        } else {
                            a_ok = false;
                            break;
                        }
                    }
                    _ => {
                        a_ok = false;
                        break;
                    }
                }
            }
            if a_ok {
                out.insert(0, EntryParamReg::A);
            }
        }
    }

    out
}

pub(crate) fn is_const_always_folded(
    program: &IrProgram,
    func: &IrFunction,
    val: ValueId,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    skip_insts: &HashSet<(usize, usize)>,
) -> bool {
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if skip_insts.contains(&(bi, ii)) || !inst.uses_val(val) {
                continue;
            }
            let folded = match inst {
                IrInst::StoreLocal { val: v, .. } => *v == val,
                IrInst::LoadPtr { addr, .. } => *addr == val,
                IrInst::StorePtr { addr, val: v, .. } => *v == val || *addr == val,
                IrInst::BinOp {
                    dst: _,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    let sz = program.type_size(ty);
                    match op {
                        IrBinOp::Shl | IrBinOp::Shr => {
                            sz == 4
                                || sz == 2
                                || (sz == 1 && (*rhs == val || *lhs == val))
                        }
                        IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor => {
                            sz == 4
                                || sz == 2
                                || (sz == 1
                                    && *mode != ArithMode::Saturating
                                    && ((*rhs == val && *lhs != val)
                                        || (*op == IrBinOp::Sub && *lhs == val && *rhs != val)))
                        }
                        IrBinOp::Mul | IrBinOp::MulFixedTrunc => sz == 4 || sz == 2 || sz == 1,
                        IrBinOp::Div | IrBinOp::Rem => sz == 4,
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge => {
                            let _ = fused_cmp_dsts;
                            sz == 4 || sz == 2 || sz == 1
                        }
                    }
                }
                IrInst::UnOp { val: v, .. } | IrInst::Cast { val: v, .. } => *v == val,
                IrInst::IndexAddr { base, index, .. } => *index == val && *base != val,
                IrInst::PortIn { port, .. } => *port == val,
                IrInst::MemSet { val: v, .. } => *v == val,
                IrInst::MakeSlice { ptr, len, .. } => *len == val && *ptr != val,
                IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => args.contains(&val),
                _ => false,
            };
            if !folded {
                return false;
            }
        }
        if matches!(
            bb.term,
            Terminator::Branch { cond: v, .. } if v == val
        ) {
            return false;
        }
    }
    true
}

/// Returns `true` if every use of a `const_addrs` / `rom_addrs` value `val` across `func`
/// folds the address directly without ever reading `val`'s scratch RAM slot.
pub(crate) fn is_const_addr_always_folded(
    program: &IrProgram,
    func: &IrFunction,
    val: ValueId,
    skip_insts: &HashSet<(usize, usize)>,
) -> bool {
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if skip_insts.contains(&(bi, ii)) || !inst.uses_val(val) {
                continue;
            }
            let folded = match inst {
                IrInst::FieldAddr { base, .. } => *base == val,
                IrInst::IndexAddr { base, index, .. } => *base == val && *index != val,
                IrInst::LoadPtr { addr, .. } => *addr == val,
                IrInst::StorePtr { addr, val: v, ty, .. } => {
                    *addr == val || (*v == val && program.type_size(ty) == 2)
                }
                IrInst::Cast {
                    val: v,
                    from_ty,
                    to_ty,
                    ..
                } if *v == val
                    && program.type_size(from_ty) == 2
                    && program.type_size(to_ty) == 2 =>
                {
                    true
                }
                IrInst::MemSet { dst_addr, val: v, .. } => *dst_addr == val && *v != val,
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } => *dst_addr == val || *src_addr == val,
                IrInst::MemFill { dst_addr, .. } => *dst_addr == val,
                IrInst::MakeSlice { ptr, len, .. } => *ptr == val && *len != val,
                IrInst::PoolElemAddr {
                    pool_addr, handle, ..
                } => *pool_addr == val && *handle != val,
                IrInst::QueuePush {
                    queue_addr,
                    val: qval,
                    elem_ty,
                    ..
                } => *queue_addr == val || (*qval == val && !elem_ty.is_scalar()),
                IrInst::QueuePop {
                    queue_addr,
                    out_addr,
                    ..
                } => *queue_addr == val || *out_addr == val,
                IrInst::QueueIsEmpty { queue_addr, .. } | IrInst::QueueLen { queue_addr, .. } => {
                    *queue_addr == val
                }
                IrInst::StoreLocal { val: v, ty, .. } => {
                    *v == val && program.type_size(ty) == 2
                }
                IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => {
                    args.contains(&val)
                }
                IrInst::StateDispatch {
                    machine_addr, args, ..
                } => *machine_addr == val || args.contains(&val),
                IrInst::CallIndirect { addr, args, .. } => {
                    *addr == val || args.iter().any(|(a, _)| *a == val)
                }
                IrInst::BinOp {
                    op:
                        IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor,
                    ty,
                    ..
                } if program.type_size(ty) == 2 => true,
                _ => false,
            };
            if !folded {
                return false;
            }
        }
        if matches!(
            bb.term,
            Terminator::Branch { cond: v, .. } if v == val
        ) {
            return false;
        }
    }
    true
}

fn can_use_ix_in_fn(program: &IrProgram, func: &IrFunction) -> bool {
    if func.interrupt_source.is_some() {
        return false;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::InlineAsm { .. } => return false,
                IrInst::ExternCall { extern_fn, .. } => {
                    if let Some(ef) = program.externs.get(*extern_fn as usize)
                        && ef
                            .clobbers
                            .as_deref()
                            .is_some_and(|cs| cs.iter().any(|c| c.eq_ignore_ascii_case("ix")))
                    {
                        return false;
                    }
                }
                IrInst::CallIndirect {
                    sig: Some(sig_id), ..
                } => {
                    if let Some(fsig) = program.fn_ptr_sigs.get(*sig_id as usize)
                        && (fsig
                            .clobbers
                            .as_deref()
                            .is_some_and(|cs| cs.iter().any(|c| c.eq_ignore_ascii_case("ix")))
                            || fsig
                                .params
                                .iter()
                                .any(|(_, r)| r.eq_ignore_ascii_case("ix")))
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

fn can_use_iy_in_fn(program: &IrProgram, func: &IrFunction) -> bool {
    if func.interrupt_source.is_some() {
        return false;
    }
    if program.target.as_ref().is_some_and(|t| {
        t.reserved_regs
            .iter()
            .any(|r| r.eq_ignore_ascii_case("iy"))
    }) {
        return false;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                // 32-bit multiply/divide helpers preserve `IY`.
                IrInst::InlineAsm { .. } | IrInst::CallIndirect { .. } => return false,
                IrInst::ExternCall { extern_fn, .. } => {
                    let safe = program.externs.get(*extern_fn as usize).is_some_and(|ef| {
                        ef.clobbers
                            .as_deref()
                            .is_some_and(|cs| !cs.iter().any(|c| c.eq_ignore_ascii_case("iy")))
                    });
                    if !safe {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Promotes a single multi-block local pointer slot (from `demote_cross_block_ssa` on a
/// secondary `IndexAddr`) to `IY` across the whole function (e.g. `&S1_TARGETS[ti]` in
/// `check_target_hit_bi` when `IX` already holds `&BALLS[bi]`).
fn detect_iy_local_slot(
    program: &IrProgram,
    func: &IrFunction,
    ix_slot: Option<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<(SlotId, ValueId)> {
    if func.blocks.len() < 2 {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let escaped = func.escaped_locals();
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    // Collect IndexAddr definitions (elem_size > 1, not already IX-promoted).
    let mut struct_index_vals: HashSet<ValueId> = HashSet::new();
    let mut fn_const_vals: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    fn_const_vals.insert(*dst, *val);
                }
                IrInst::IndexAddr { dst, elem_size, .. }
                    if *elem_size > 1
                        && !ix_static_elem.is_some_and(|ise| ise.index_vals.contains(dst)) =>
                {
                    struct_index_vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
    if struct_index_vals.is_empty() {
        return None;
    }

    // Find non-escaping 2-byte local slots with exactly one StoreLocal whose source is a
    // struct IndexAddr.
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut single_store: HashMap<SlotId, (usize, BlockId, usize, ValueId)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, val, .. } = inst {
                *store_counts.entry(*slot).or_insert(0) += 1;
                single_store.insert(*slot, (bi, bb.id, ii, *val));
            }
        }
    }

    let mut best: Option<((SlotId, ValueId), usize)> = None;
    for (s_idx, local) in func.locals.iter().enumerate() {
        let slot = local.id;
        if s_idx < func.param_count
            || escaped.get(s_idx).copied().unwrap_or(false)
            || program.type_size(&local.ty) != 2
            || ix_slot == Some(slot)
            || ix_param_alias_slots.contains_key(&slot)
            || ix_static_elem.is_some_and(|ise| ise.alias_slots.contains_key(&slot))
            || store_counts.get(&slot).copied() != Some(1)
        {
            continue;
        }
        let Some(&(def_bi, def_bb, def_ii, src_val)) = single_store.get(&slot) else {
            continue;
        };
        if !cfg.is_reachable(def_bb) || !struct_index_vals.contains(&src_val) {
            continue;
        }

        // Collect `src_val`, all LoadLocal(slot) values, and derived FieldAddr/Add values across the function.
        let mut derived_disps: HashMap<ValueId, i32> = HashMap::from([(src_val, 0)]);
        let mut valid = true;
        let mut load_count = 0usize;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::LoadLocal { dst, slot: ls, .. } = inst
                    && *ls == slot
                {
                    if !cfg.dominates(def_bb, bb.id) || (bi == def_bi && ii <= def_ii) {
                        valid = false;
                        break;
                    }
                    derived_disps.insert(*dst, 0);
                    load_count += 1;
                }
            }
            if !valid {
                break;
            }
        }
        if !valid || load_count == 0 {
            continue;
        }

        loop {
            let mut changed = false;
            for bb in &func.blocks {
                if !cfg.is_reachable(bb.id) {
                    continue;
                }
                for inst in &bb.insts {
                    match inst {
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } if derived_disps.contains_key(base)
                            && !derived_disps.contains_key(dst) =>
                        {
                            let nd = derived_disps[base] + (*byte_offset as i32);
                            if !(0..=125).contains(&nd) {
                                valid = false;
                                break;
                            }
                            derived_disps.insert(*dst, nd);
                            changed = true;
                        }
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Add,
                            mode,
                            lhs,
                            rhs,
                            ty,
                            ..
                        } if *mode != ArithMode::Saturating
                            && program.type_size(ty) == 2
                            && !derived_disps.contains_key(dst)
                            && (derived_disps.contains_key(lhs)
                                || derived_disps.contains_key(rhs)) =>
                        {
                            let pair = if let Some(&d) = derived_disps.get(lhs) {
                                fn_const_vals.get(rhs).map(|&c| (d, c))
                            } else if let Some(&d) = derived_disps.get(rhs) {
                                fn_const_vals.get(lhs).map(|&c| (d, c))
                            } else {
                                None
                            };
                            let Some((d, c)) = pair else {
                                valid = false;
                                break;
                            };
                            let nd = d + (c as i16 as i32);
                            if !(0..=125).contains(&nd) {
                                valid = false;
                                break;
                            }
                            derived_disps.insert(*dst, nd);
                            changed = true;
                        }
                        _ => {}
                    }
                }
                if !valid {
                    break;
                }
            }
            if !valid || !changed {
                break;
            }
        }
        if !valid {
            continue;
        }

        let mut accesses = 0usize;
        let mut est_savings = 0usize;
        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            if matches!(
                bb.term,
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                    if derived_disps.contains_key(&v)
            ) {
                valid = false;
                break;
            }
            for inst in &bb.insts {
                if !derived_disps.keys().any(|&v| inst.uses_val(v)) {
                    continue;
                }
                match inst {
                    IrInst::StoreLocal { slot: ss, val, .. }
                        if *ss == slot && *val == src_val => {}
                    IrInst::FieldAddr { dst, .. } | IrInst::BinOp { dst, .. }
                        if derived_disps.contains_key(dst) => {}
                    IrInst::LoadPtr {
                        addr,
                        ty,
                        volatile: false,
                        ..
                    } if derived_disps.contains_key(addr) => {
                        let sz = program.type_size(ty);
                        let d = derived_disps[addr];
                        if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                            valid = false;
                            break;
                        }
                        accesses += 1;
                        est_savings += if d == 0 { 2 } else { 5 };
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if derived_disps.contains_key(addr)
                        && !derived_disps.contains_key(val) =>
                    {
                        let sz = program.type_size(ty);
                        let d = derived_disps[addr];
                        if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                            valid = false;
                            break;
                        }
                        accesses += 1;
                        est_savings += if d == 0 { 2 } else { 5 };
                    }
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                break;
            }
        }
        if !valid || accesses < 2 {
            continue;
        }
        if est_savings > iy_save_overhead && best.is_none_or(|(_, s)| est_savings > s) {
            best = Some(((slot, src_val), est_savings));
        }
    }
    best.map(|(pair, _)| pair)
}

/// Promotes a multi-store loop-carried 2-byte local pointer (e.g. an OSR stride pointer
/// initialized before a loop and stepped by `+elem_size` at the latch) to `IY` when `IX`
/// is already occupied (#124).
fn detect_iy_stepped_slot(
    program: &IrProgram,
    func: &IrFunction,
    byte_copy_loops: &[ByteCopyLoop],
    ix_slot: Option<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<SlotId> {
    if func.blocks.len() < 2 {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    if in_loop.is_empty() {
        return None;
    }
    let escaped = func.escaped_locals();
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    let mut best: Option<((bool, usize), SlotId)> = None;
    for s in func.param_count..func.locals.len() {
        let local = &func.locals[s];
        let cslot = s as SlotId;
        if escaped.get(s).copied().unwrap_or(false)
            || ix_slot == Some(cslot)
            || ix_param_alias_slots.contains_key(&cslot)
            || ix_static_elem.is_some_and(|ise| ise.alias_slots.contains_key(&cslot))
            || byte_copy_loops
                .iter()
                .any(|b| b.src_slot == cslot || b.dst_slot == cslot || b.cnt_slot == cslot)
            || program.type_size(&local.ty) != 2
            || !matches!(local.ty, IrType::Ref { .. } | IrType::Int(IntType::U16))
        {
            continue;
        }
        let mut iy_vals: HashMap<ValueId, (i32, usize, u32)> = HashMap::new();
        let mut step_vals: HashMap<ValueId, (usize, u32)> = HashMap::new();
        let mut store_count = 0usize;
        let mut bad = false;

        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut epoch = 0u32;
            let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_ints.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        iy_vals.insert(*dst, (0, bi, epoch));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if iy_vals.contains_key(base) => {
                        let (d, b, e) = iy_vals[base];
                        if b != bi || e != epoch {
                            bad = true;
                            break;
                        }
                        let new_disp = d + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        iy_vals.insert(*dst, (new_disp, bi, epoch));
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        mode,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *mode != ArithMode::Saturating && program.type_size(ty) == 2 => {
                        let is_step = (iy_vals.get(lhs) == Some(&(0, bi, epoch))
                            && const_ints
                                .get(rhs)
                                .is_some_and(|&k| (-32768..=32767).contains(&k)))
                            || (iy_vals.get(rhs) == Some(&(0, bi, epoch))
                                && const_ints
                                    .get(lhs)
                                    .is_some_and(|&k| (-32768..=32767).contains(&k)));
                        if is_step {
                            step_vals.insert(*dst, (bi, epoch));
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } if *slot == cslot => {
                        store_count += 1;
                        if let Some(&(sb, se)) = step_vals.get(val)
                            && (sb != bi || se != epoch)
                        {
                            bad = true;
                            break;
                        }
                        if let Some(&(_, vb, ve)) = iy_vals.get(val)
                            && (vb != bi || ve != epoch)
                        {
                            bad = true;
                            break;
                        }
                        epoch += 1;
                    }
                    _ => {}
                }
            }
            if bad {
                break;
            }
        }
        if bad || store_count < 2 || step_vals.is_empty() {
            continue;
        }
        if step_vals.keys().any(|&v| count_val_uses(func, v) != 1) {
            continue;
        }

        let mut score = 0usize;
        let mut deref_count = 0usize;
        let mut has_nonzero_field = false;
        let mut est_savings = 0usize;
        for (bi, bb) in func.blocks.iter().enumerate() {
            let weight = if in_loop.contains(&bb.id) { 8 } else { 1 };
            let mut epoch = 0u32;
            for inst in &bb.insts {
                for (&v, &(def_bi, def_ep)) in &step_vals {
                    if inst.uses_val(v) {
                        let ok = bi == def_bi
                            && epoch == def_ep
                            && matches!(
                                inst,
                                IrInst::StoreLocal { slot, val, .. } if *slot == cslot && *val == v
                            );
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
                for (&v, &(disp, def_bi, def_ep)) in &iy_vals {
                    if inst.uses_val(v) {
                        if bi != def_bi || epoch != def_ep {
                            bad = true;
                            break;
                        }
                        if disp != 0 {
                            has_nonzero_field = true;
                        }
                        let ok = match inst {
                            IrInst::FieldAddr {
                                base, byte_offset, ..
                            } => {
                                if *base == v {
                                    if *byte_offset != 0 {
                                        has_nonzero_field = true;
                                    }
                                    score += weight;
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::LoadPtr {
                                addr,
                                ty,
                                volatile: false,
                                ..
                            } => {
                                let sz = program.type_size(ty);
                                if *addr == v
                                    && matches!(sz, 1 | 2 | 4)
                                    && disp + (sz as i32) - 1 <= 127
                                {
                                    score += weight;
                                    deref_count += 1;
                                    est_savings += if disp == 0 { 2 } else { 5 };
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::StorePtr {
                                addr,
                                val,
                                ty,
                                volatile: false,
                            } => {
                                let sz = program.type_size(ty);
                                if *addr == v
                                    && *val != v
                                    && matches!(sz, 1 | 2 | 4)
                                    && disp + (sz as i32) - 1 <= 127
                                {
                                    score += weight;
                                    deref_count += 1;
                                    est_savings += if disp == 0 { 2 } else { 5 };
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::Call { .. } => disp == 0,
                            IrInst::BinOp { dst, .. } if step_vals.contains_key(dst) => disp == 0,
                            IrInst::StoreLocal { val, .. } => *val == v,
                            _ => false,
                        };
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == cslot) {
                    epoch += 1;
                }
            }
            if bad {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && (iy_vals.contains_key(&v) || step_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        if !bad
            && has_nonzero_field
            && deref_count >= 2
            && est_savings > iy_save_overhead
            && !is_scan_loop_ptr_slot(program, func, &cfg, cslot)
        {
            let rank = (has_nonzero_field, score);
            if best.is_none_or(|(br, _)| rank > br) {
                best = Some((rank, cslot));
            }
        }
    }
    best.map(|(_, s)| s)
}

/// Promotes a single multi-block SSA `IndexAddr` (`elem_size > 1`, not already IX-promoted)
/// to `IY` across the whole function when `IX` is already taken.
fn detect_iy_fn_ptr(
    program: &IrProgram,
    func: &IrFunction,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<ValueId> {
    if func.blocks.len() < 2 {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    let mut fn_const_vals: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                fn_const_vals.insert(*dst, *val);
            }
        }
    }

    // Only promote pointers computed in the entry block so rarely-taken cold branches
    // do not pay `push iy` / `pop iy` overhead on fast early-return paths.
    let def_bi = 0usize;
    let def_bb = &func.blocks[0];
    let mut best: Option<(ValueId, usize)> = None;
    {
        for (def_ii, inst) in def_bb.insts.iter().enumerate() {
            let IrInst::IndexAddr { dst, elem_size, .. } = inst else {
                continue;
            };
            let cand_v = *dst;
            if *elem_size <= 1
                || ix_static_elem.is_some_and(|ise| ise.index_vals.contains(&cand_v))
            {
                continue;
            }
            let mut derived_disps: HashMap<ValueId, i32> = HashMap::from([(cand_v, 0)]);
            let mut valid = true;
            loop {
                let mut changed = false;
                for (bi, bb) in func.blocks.iter().enumerate() {
                    if !cfg.is_reachable(bb.id) {
                        continue;
                    }
                    for (ii, uinst) in bb.insts.iter().enumerate() {
                        match uinst {
                            IrInst::FieldAddr {
                                dst,
                                base,
                                byte_offset,
                            } if derived_disps.contains_key(base)
                                && !derived_disps.contains_key(dst) =>
                            {
                                let nd = derived_disps[base] + (*byte_offset as i32);
                                if !(0..=125).contains(&nd)
                                    || !cfg.dominates(def_bb.id, bb.id)
                                    || (bi == def_bi && ii <= def_ii)
                                {
                                    valid = false;
                                    break;
                                }
                                derived_disps.insert(*dst, nd);
                                changed = true;
                            }
                            IrInst::BinOp {
                                dst,
                                op: IrBinOp::Add,
                                mode,
                                lhs,
                                rhs,
                                ty,
                                ..
                            } if *mode != ArithMode::Saturating
                                && program.type_size(ty) == 2
                                && !derived_disps.contains_key(dst)
                                && (derived_disps.contains_key(lhs)
                                    || derived_disps.contains_key(rhs)) =>
                            {
                                let pair = if let Some(&d) = derived_disps.get(lhs) {
                                    fn_const_vals.get(rhs).map(|&c| (d, c))
                                } else if let Some(&d) = derived_disps.get(rhs) {
                                    fn_const_vals.get(lhs).map(|&c| (d, c))
                                } else {
                                    None
                                };
                                let Some((d, c)) = pair else {
                                    valid = false;
                                    break;
                                };
                                let nd = d + (c as i16 as i32);
                                if !(0..=125).contains(&nd)
                                    || !cfg.dominates(def_bb.id, bb.id)
                                    || (bi == def_bi && ii <= def_ii)
                                {
                                    valid = false;
                                    break;
                                }
                                derived_disps.insert(*dst, nd);
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                    if !valid {
                        break;
                    }
                }
                if !valid || !changed {
                    break;
                }
            }
            if !valid {
                continue;
            }
            let mut accesses = 0usize;
            let mut cross_block_accesses = 0usize;
            let mut est_savings = 0usize;
            for (bi, bb) in func.blocks.iter().enumerate() {
                if !cfg.is_reachable(bb.id) {
                    continue;
                }
                if matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if derived_disps.contains_key(&v)
                ) {
                    valid = false;
                    break;
                }
                for (ii, uinst) in bb.insts.iter().enumerate() {
                    if bi == def_bi && ii == def_ii {
                        continue;
                    }
                    if !derived_disps.keys().any(|&v| uinst.uses_val(v)) {
                        continue;
                    }
                    if !cfg.dominates(def_bb.id, bb.id) || (bi == def_bi && ii <= def_ii) {
                        valid = false;
                        break;
                    }
                    match uinst {
                        IrInst::FieldAddr { dst, .. } | IrInst::BinOp { dst, .. }
                            if derived_disps.contains_key(dst) => {}
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } if derived_disps.contains_key(addr) => {
                            let sz = program.type_size(ty);
                            let d = derived_disps[addr];
                            if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                                valid = false;
                                break;
                            }
                            accesses += 1;
                            if bi != def_bi {
                                cross_block_accesses += 1;
                            }
                            est_savings += if d == 0 { 2 } else { 5 };
                        }
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty,
                            volatile: false,
                        } if derived_disps.contains_key(addr)
                            && !derived_disps.contains_key(val) =>
                        {
                            let sz = program.type_size(ty);
                            let d = derived_disps[addr];
                            if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                                valid = false;
                                break;
                            }
                            accesses += 1;
                            if bi != def_bi {
                                cross_block_accesses += 1;
                            }
                            est_savings += if d == 0 { 2 } else { 5 };
                        }
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
                if !valid {
                    break;
                }
            }
            if !valid || cross_block_accesses < 1 || accesses < 3 {
                continue;
            }
            if est_savings > iy_save_overhead + 3 && best.is_none_or(|(_, s)| est_savings > s) {
                best = Some((cand_v, est_savings));
            }
        }
    }
    best.map(|(v, _)| v)
}

fn detect_iy_bb_ptrs(
    program: &IrProgram,
    func: &IrFunction,
    ix_slot: Option<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
    ix_inner_region: Option<&IxInnerRegion>,
) -> HashMap<usize, ValueId> {
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    let mut selected: HashMap<usize, ValueId> = HashMap::new();
    let mut total_est_savings = 0usize;

    // Precompute function-wide constant-address and IX-promoted values so cross-block
    // derived FieldAddr/Cast/IndexAddr values are never shadowed into IY.
    let mut fn_const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut fn_const_addr_vals: HashSet<ValueId> = HashSet::new();
    let mut fn_ix_param_addr_vals: HashSet<ValueId> = HashSet::new();
    let mut fn_ix_vals: HashSet<ValueId> = HashSet::new();
    loop {
        let mut changed = false;
        for bb in &func.blocks {
            let in_inner = ix_inner_region.is_some_and(|r| r.inner_bbs.contains(&bb.id));
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        if fn_const_vals.insert(*dst, *val).is_none() {
                            changed = true;
                        }
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        changed |= fn_const_addr_vals.insert(*dst);
                        if ix_slot == Some(*slot) || ix_param_alias_slots.contains_key(slot) {
                            changed |= fn_ix_param_addr_vals.insert(*dst);
                        }
                    }
                    IrInst::AddrGlobal { dst, .. } | IrInst::AddrFn { dst, .. } => {
                        changed |= fn_const_addr_vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } => {
                        if fn_const_addr_vals.contains(base) {
                            changed |= fn_const_addr_vals.insert(*dst);
                        }
                        if fn_ix_vals.contains(base) {
                            changed |= fn_ix_vals.insert(*dst);
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. }
                        if ix_slot == Some(*slot) || ix_param_alias_slots.contains_key(slot) =>
                    {
                        changed |= fn_ix_vals.insert(*dst);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if fn_ix_param_addr_vals.contains(addr) => {
                        changed |= fn_ix_vals.insert(*dst);
                    }
                    IrInst::Cast { dst, val, .. } if fn_ix_vals.contains(val) => {
                        changed |= fn_ix_vals.insert(*dst);
                    }
                    IrInst::IndexAddr { dst, base, index, .. } => {
                        if ix_static_elem.is_some_and(|ise| ise.index_vals.contains(dst))
                            || (in_inner
                                && ix_inner_region.is_some_and(|r| match &r.kind {
                                    IxInnerKind::StaticElem(ise) => ise.index_vals.contains(dst),
                                    IxInnerKind::LocalSlot { .. } => false,
                                }))
                        {
                            changed |= fn_ix_vals.insert(*dst);
                        } else if fn_const_addr_vals.contains(base)
                            && fn_const_vals.contains_key(index)
                        {
                            changed |= fn_const_addr_vals.insert(*dst);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut best: Option<(ValueId, usize)> = None;

        for (def_ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_vals.insert(*dst, *val);
                continue;
            }
            let inst_dst = match inst {
                IrInst::IndexAddr { dst, .. }
                | IrInst::FieldAddr { dst, .. }
                | IrInst::LoadPtr {
                    dst,
                    volatile: false,
                    ..
                }
                | IrInst::LoadLocal { dst, .. }
                | IrInst::BinOp { dst, .. } => Some(*dst),
                _ => None,
            };
            if inst_dst.is_some_and(|d| fn_const_addr_vals.contains(&d) || fn_ix_vals.contains(&d))
            {
                continue;
            }

            let cand_v = match inst {
                IrInst::IndexAddr { dst, .. } | IrInst::FieldAddr { dst, .. } => Some(*dst),
                IrInst::LoadPtr {
                    dst,
                    ty,
                    volatile: false,
                    ..
                } if program.type_size(ty) == 2 => Some(*dst),
                IrInst::LoadLocal { dst, slot, .. }
                    if program.type_size(&func.locals[*slot as usize].ty) == 2 =>
                {
                    Some(*dst)
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    mode,
                    ty,
                    ..
                } if *mode != ArithMode::Saturating && program.type_size(ty) == 2 => Some(*dst),
                _ => None,
            };

            let Some(cand_v) = cand_v else {
                continue;
            };
            let term_uses_val = |v: ValueId| {
                matches!(
                    bb.term,
                    Terminator::Return(Some(x)) | Terminator::Branch { cond: x, .. } if x == v
                )
            };
            if func
                .blocks
                .iter()
                .enumerate()
                .any(|(bi, b)| bi != bb_idx && bb_uses_val(b, cand_v))
                || term_uses_val(cand_v)
            {
                continue;
            }

            let mut derived_disps: HashMap<ValueId, i32> = HashMap::from([(cand_v, 0)]);
            let mut scan_consts = const_vals.clone();
            let mut accesses = 0usize;
            let mut est_savings = 0usize;
            let mut prev_disp: Option<i32> = None;
            let mut saw_clobber_since_prev = false;
            let mut valid = true;

            for uinst in &bb.insts[def_ii + 1..] {
                if let IrInst::ConstInt { dst, val, .. } = uinst {
                    scan_consts.insert(*dst, *val);
                    continue;
                }
                match uinst {
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if derived_disps.contains_key(base) => {
                        let nd = derived_disps[base] + (*byte_offset as i32);
                        if !(0..=125).contains(&nd)
                            || func
                                .blocks
                                .iter()
                                .enumerate()
                                .any(|(bi, b)| bi != bb_idx && bb_uses_val(b, *dst))
                            || term_uses_val(*dst)
                        {
                            valid = false;
                            break;
                        }
                        derived_disps.insert(*dst, nd);
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        mode,
                        lhs,
                        rhs,
                        ty,
                        ..
                    } if *mode != ArithMode::Saturating
                        && program.type_size(ty) == 2
                        && (derived_disps.contains_key(lhs) || derived_disps.contains_key(rhs)) =>
                    {
                        let pair = if let Some(&d) = derived_disps.get(lhs) {
                            scan_consts.get(rhs).map(|&c| (d, c))
                        } else if let Some(&d) = derived_disps.get(rhs) {
                            scan_consts.get(lhs).map(|&c| (d, c))
                        } else {
                            None
                        };
                        let Some((d, c)) = pair else {
                            valid = false;
                            break;
                        };
                        let nd = d + (c as i32);
                        if !(0..=125).contains(&nd)
                            || func
                                .blocks
                                .iter()
                                .enumerate()
                                .any(|(bi, b)| bi != bb_idx && bb_uses_val(b, *dst))
                            || term_uses_val(*dst)
                        {
                            valid = false;
                            break;
                        }
                        derived_disps.insert(*dst, nd);
                    }
                    IrInst::LoadPtr {
                        addr,
                        ty,
                        volatile: false,
                        ..
                    } if derived_disps.contains_key(addr) => {
                        let d = derived_disps[addr];
                        let sz = program.type_size(ty) as i32;
                        if !(sz == 1 || sz == 2) || d + sz - 1 > 127 {
                            valid = false;
                            break;
                        }
                        if prev_disp.is_some_and(|pd| saw_clobber_since_prev || (d - pd).abs() > 2)
                        {
                            est_savings += 4;
                        }
                        prev_disp = Some(d);
                        saw_clobber_since_prev = false;
                        accesses += 1;
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if derived_disps.contains_key(addr) => {
                        let d = derived_disps[addr];
                        let sz = program.type_size(ty) as i32;
                        if derived_disps.contains_key(val)
                            || !(sz == 1 || sz == 2 || sz == 4)
                            || d + sz - 1 > 127
                        {
                            valid = false;
                            break;
                        }
                        if prev_disp.is_some_and(|pd| saw_clobber_since_prev || (d - pd).abs() > 2)
                        {
                            est_savings += 4;
                        }
                        prev_disp = Some(d);
                        saw_clobber_since_prev = false;
                        accesses += 1;
                    }
                    other if derived_disps.keys().any(|k| other.uses_val(*k)) => {
                        valid = false;
                        break;
                    }
                    IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::StateDispatch { .. } => {
                        saw_clobber_since_prev = true;
                    }
                    _ => {}
                }
            }

            if valid
                && accesses >= 4
                && est_savings >= 8
                && best.is_none_or(|(_, b_sav)| est_savings > b_sav)
            {
                best = Some((cand_v, est_savings));
            }
        }

        if let Some((v, sav)) = best {
            selected.insert(bb_idx, v);
            total_est_savings += sav;
        }
    }

    if total_est_savings > iy_save_overhead {
        selected
    } else {
        HashMap::new()
    }
}

fn compute_fn_loop_hot(program: &IrProgram) -> Vec<bool> {
    let n = program.functions.len();
    let mut loop_hot = vec![false; n];
    let mut callees: Vec<HashSet<usize>> = vec![HashSet::new(); n];

    let is_main_event_loop = |f: &IrFunction,
                              cfg: &aun_ir::cfg::Cfg,
                              loops: &[aun_ir::cfg::NaturalLoop],
                              lp: &aun_ir::cfg::NaturalLoop|
     -> bool {
        let has_exit = lp
            .body
            .iter()
            .any(|&bb| cfg.succs(bb).iter().any(|s| !lp.body.contains(s)));
        if !has_exit {
            return true;
        }
        let is_outermost = !loops
            .iter()
            .any(|other| other.body.len() > lp.body.len() && lp.body.is_subset(&other.body));
        if !is_outermost {
            return false;
        }
        f.blocks.iter().any(|bb| {
            lp.body.contains(&bb.id)
                && bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::ExternCall { .. }
                            | IrInst::StateDispatch { .. }
                            | IrInst::StateTransition { .. }
                    )
                })
        })
    };

    for (fi, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let cfg = aun_ir::cfg::Cfg::build(f);
        let loops = cfg.natural_loops();
        let mut loop_bbs: HashSet<BlockId> = HashSet::new();
        for lp in loops {
            if f.name == "main" && is_main_event_loop(f, &cfg, loops, lp) {
                continue;
            }
            loop_bbs.extend(lp.body.iter().copied());
        }
        for bb in &f.blocks {
            let in_lp = loop_bbs.contains(&bb.id);
            for inst in &bb.insts {
                let mut record_edge = |cid: usize| {
                    if cid < n {
                        callees[fi].insert(cid);
                        if in_lp {
                            loop_hot[cid] = true;
                        }
                    }
                };
                match inst {
                    IrInst::Call { func: cid, .. } => record_edge(*cid as usize),
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            if let Some(enter_fn) = mdef
                                .states
                                .get(*to_state as usize)
                                .and_then(|s| s.on_enter)
                            {
                                record_edge(enter_fn as usize);
                            }
                            if let Some(from) = from_state
                                && let Some(exit_fn) = mdef
                                    .states
                                    .get(*from as usize)
                                    .and_then(|s| s.on_exit)
                            {
                                record_edge(exit_fn as usize);
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    record_edge(fid as usize);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut queue: VecDeque<usize> = loop_hot
        .iter()
        .enumerate()
        .filter_map(|(i, &hot)| hot.then_some(i))
        .collect();
    while let Some(u) = queue.pop_front() {
        for &v in &callees[u] {
            if !loop_hot[v] {
                loop_hot[v] = true;
                queue.push_back(v);
            }
        }
    }
    loop_hot
}

fn is_leaf_fn(func: &IrFunction) -> bool {
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::InlineAsm { .. }
            ) {
                return false;
            }
        }
    }
    true
}

fn fn_has_inline_asm(func: &IrFunction) -> bool {
    func.blocks
        .iter()
        .any(|bb| bb.insts.iter().any(|i| matches!(i, IrInst::InlineAsm { .. })))
}

/// Returns `true` if `func` uses the WPO-ABI 2nd-parameter register convention
/// (`DE` for 2-byte, `E` for 1-byte) instead of passing param 1 through Uchiguri RAM.
/// State-machine methods/hooks keep RAM passing because table-driven dispatch uses `DE`.
fn uses_reg_param1(
    program: &IrProgram,
    func: &IrFunction,
    smc_self_dropped_fns: &HashSet<usize>,
) -> bool {
    if func.blocks.is_empty()
        || func.param_count < 2
        || func.locals.len() < func.param_count
        || func.interrupt_source.is_some()
    {
        return false;
    }
    let p0_sz = program.type_size(&func.locals[0].ty);
    let p1_sz = program.type_size(&func.locals[1].ty);
    if !matches!(p0_sz, 1 | 2) || !matches!(p1_sz, 1 | 2) {
        return false;
    }
    // SDCC `--sdcccall 1` passes `(u16, u8)` as `(HL, stack 1B)` with callee cleanup, not `(HL, E)`.
    if func.is_pub && p0_sz == 2 && p1_sz == 1 {
        return false;
    }
    if smc_self_dropped_fns.contains(&(func.id as usize)) {
        return true;
    }
    for mdef in &program.machines {
        for st in &mdef.states {
            if st.on_enter == Some(func.id)
                || st.on_exit == Some(func.id)
                || st.methods.values().any(|&fid| fid == func.id)
            {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if private resident `func` can pass its 3rd scalar argument (index 2)
/// in Z80 register `C` (1-byte) or `BC` (2-byte) instead of Uchiguri RAM.
fn uses_reg_param2(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    addr_taken_fns: &HashSet<usize>,
    machine_method_fns: &HashSet<usize>,
) -> bool {
    if !reg_p1
        || func.param_count < 3
        || func.locals.len() < 3
        || func.is_pub
        || func.export_name.is_some()
        || func.name == "main"
        || func.is_test
        || func.interrupt_source.is_some()
        || func.overlay_state.is_some()
        || func.owner_state.is_some()
        || addr_taken_fns.contains(&(func.id as usize))
        || machine_method_fns.contains(&(func.id as usize))
    {
        return false;
    }
    let p2_sz = program.type_size(&func.locals[2].ty);
    matches!(p2_sz, 1 | 2)
}

/// Value of `val` in `func` when it is defined by a constant instruction.
pub(crate) fn const_value_of(func: &IrFunction, val: ValueId) -> Option<i64> {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| match i {
            IrInst::ConstInt { dst, val: c, .. } if *dst == val => Some(*c),
            IrInst::ConstBool { dst, val: c } if *dst == val => Some(i64::from(*c)),
            _ => None,
        })
}

/// Registers for 1-byte params 3.. of a function already passing params 1 and 2 in registers:
/// `B` is free beside a 1-byte param 2 (`C`), `D` beside a 1-byte param 1 (`E`).
///
/// A constant argument becomes `ld r, n` (saving 3B over `ld a, n; ld (slot), a`), but a
/// computed one has to wait on the stack while the other arguments are placed (1B worse), and
/// the callee pays 4B to store the register. A param is taken only when that is a net win.
fn extra_reg_params(program: &IrProgram, func: &IrFunction) -> Vec<(usize, regalloc::RegLoc)> {
    let size = |i: usize| program.type_size(&func.locals[i].ty);
    let mut free = Vec::new();
    if size(2) == 1 {
        free.push(regalloc::RegLoc::B);
    }
    if size(1) == 1 {
        free.push(regalloc::RegLoc::D);
    }
    if free.is_empty() {
        return Vec::new();
    }
    let gain = |p: usize| -> i32 {
        program
            .functions
            .iter()
            .flat_map(|caller| {
                caller
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .filter_map(move |i| match i {
                        IrInst::Call { func: cid, args, .. } if *cid == func.id => {
                            let arg = *args.get(p)?;
                            Some(if const_value_of(caller, arg).is_some() { 3 } else { -1 })
                        }
                        _ => None,
                    })
            })
            .sum()
    };
    (3..func.param_count.min(func.locals.len()))
        .filter(|&p| size(p) == 1 && gain(p) > 4)
        .zip(free)
        .collect()
}

/// Returns `Some(slot)` (`0` or `1`) if param `slot` is a 2-byte `&T`/`&mut T` whose value
/// (and every transitive `FieldAddr` derived from it) is strictly consumed by `FieldAddr`
/// (within `-128..=125`), `IndexAddr(base)`, `LoadPtr(addr)`, `StorePtr(addr)`, or `Call` (`disp == 0`).
fn detect_ix_param(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
) -> Option<(SlotId, HashMap<SlotId, i8>)> {
    if !can_use_ix_in_fn(program, func) || func.param_count == 0 {
        return None;
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut addr_local_defs: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { dst, slot } if (*slot as usize) < addr_escaped.len() => {
                    addr_local_defs.insert(*dst, *slot);
                }
                IrInst::StoreLocal { slot, .. } if (*slot as usize) < store_counts.len() => {
                    store_counts[*slot as usize] += 1;
                }
                _ => {}
            }
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            for (&av, &slot) in &addr_local_defs {
                if inst.uses_val(av)
                    && !matches!(inst, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == av)
                {
                    addr_escaped[slot as usize] = true;
                }
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&slot) = addr_local_defs.get(&v)
        {
            addr_escaped[slot as usize] = true;
        }
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut visit_order: Vec<usize> = cfg.rpo_indices().to_vec();
    let mut seen_bi = vec![false; func.blocks.len()];
    for &bi in &visit_order {
        if bi < seen_bi.len() {
            seen_bi[bi] = true;
        }
    }
    for (bi, &visited) in seen_bi.iter().enumerate() {
        if !visited {
            visit_order.push(bi);
        }
    }
    let max_cand = if reg_p1 { func.param_count.min(2) } else { 1 };
    for cand in 0..max_cand {
        let IrType::Ref { ref inner, .. } = func.locals[cand].ty else {
            continue;
        };
        // A slice data pointer is walked element by element, which `(ix + d)` cannot help.
        if matches!(**inner, IrType::Array { len: 0, .. }) {
            continue;
        }
        let cslot = cand as SlotId;
        let mut addr_of_p: HashMap<ValueId, ()> = HashMap::new();
        let mut addr_of_alias: HashMap<ValueId, i8> = HashMap::new();
        let mut ix_vals: HashMap<ValueId, i32> = HashMap::new();
        let mut alias_slots: HashMap<SlotId, i8> = HashMap::new();
        let mut bad_alias_slots: HashSet<SlotId> = HashSet::new();
        let mut bad = false;

        for &bi in &visit_order {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::StoreLocal { slot, .. } if *slot == cslot => {
                        bad = true;
                        break;
                    }
                    IrInst::AddrLocal { dst, slot } if *slot == cslot => {
                        addr_of_p.insert(*dst, ());
                    }
                    IrInst::AddrLocal { dst, slot }
                        if alias_slots.contains_key(slot) && !bad_alias_slots.contains(slot) =>
                    {
                        addr_of_alias.insert(*dst, alias_slots[slot]);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        ix_vals.insert(*dst, 0);
                    }
                    IrInst::LoadLocal { dst, slot, .. }
                        if alias_slots.contains_key(slot) && !bad_alias_slots.contains(slot) =>
                    {
                        ix_vals.insert(*dst, alias_slots[slot] as i32);
                    }
                    IrInst::StoreLocal { slot, val, .. }
                        if (*slot as usize) >= func.param_count
                            && (*slot as usize) < addr_escaped.len()
                            && !addr_escaped[*slot as usize]
                            && store_counts[*slot as usize] == 1
                            && !bad_alias_slots.contains(slot) =>
                    {
                        if let Some(&disp) = ix_vals.get(val)
                            && (-128..=124).contains(&disp)
                        {
                            let d8 = disp as i8;
                            match alias_slots.get(slot) {
                                Some(&prev) if prev != d8 => {
                                    alias_slots.remove(slot);
                                    bad_alias_slots.insert(*slot);
                                }
                                None => {
                                    alias_slots.insert(*slot, d8);
                                }
                                _ => {}
                            }
                        } else if alias_slots.remove(slot).is_some() {
                            bad_alias_slots.insert(*slot);
                        }
                    }
                    IrInst::LoadPtr { dst, addr, .. } if addr_of_p.contains_key(addr) => {
                        ix_vals.insert(*dst, 0);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if addr_of_alias.contains_key(addr) => {
                        ix_vals.insert(*dst, addr_of_alias[addr] as i32);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if ix_vals.contains_key(base) => {
                        let new_disp = ix_vals[base] + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        ix_vals.insert(*dst, new_disp);
                    }
                    _ => {}
                }
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }

        for bb in &func.blocks {
            for inst in &bb.insts {
                for &v in addr_of_p.keys() {
                    if inst.uses_val(v)
                        && !matches!(inst, IrInst::LoadPtr { addr, .. } if *addr == v)
                    {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
                for (&v, &disp) in &ix_vals {
                    if inst.uses_val(v) {
                        let ok = match inst {
                            IrInst::FieldAddr { base, .. } => *base == v,
                            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                            IrInst::LoadPtr { addr, .. } => *addr == v,
                            IrInst::StorePtr { addr, val, .. } => *addr == v && *val != v,
                            IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } => *dst_addr == v || *src_addr == v,
                            IrInst::StateTag { machine_addr, .. } => {
                                *machine_addr == v && disp == 0
                            }
                            IrInst::StateTransition {
                                machine_addr,
                                field_vals,
                                ..
                            } => {
                                *machine_addr == v
                                    && disp == 0
                                    && field_vals.iter().all(|(_, fv, _)| *fv != v)
                            }
                            IrInst::StoreLocal { val, .. } => *val == v,
                            IrInst::Call { .. } => disp == 0,
                            _ => false,
                        };
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
            }
            if bad {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && (addr_of_p.contains_key(&v) || ix_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        if !bad {
            // Ensure no LoadLocal from an alias_slot was seen before its StoreLocal or
            // invalidated by a conflicting later StoreLocal.
            let invalid_alias = func.blocks.iter().any(|bb| {
                bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::LoadLocal { dst, slot, .. }
                            if alias_slots.contains_key(slot) && !ix_vals.contains_key(dst)
                    )
                })
            });
            if !invalid_alias {
                return Some((cslot, alias_slots));
            }
        }
    }
    None
}

/// Promotes a hot non-param 2-byte local pointer (or loop-OSR pointer induction variable)
/// to `IX` when every loaded value and `FieldAddr` derived from it is consumed in the same
/// basic block and before any `StoreLocal` to that slot, and updates are either arbitrary
/// reloads or single-use `p + const_i16` steps.
fn detect_ix_local(
    program: &IrProgram,
    func: &IrFunction,
    byte_copy_loops: &[ByteCopyLoop],
    wanted_ix_keys: &HashSet<(u32, u16, u16)>,
    wanted_fn_keys: &[HashSet<(SlotId, u32, u16, u16)>],
) -> Option<(SlotId, usize, bool, HashMap<BlockId, Vec<(ValueId, i8)>>)> {
    if !can_use_ix_in_fn(program, func) {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst
                && (*slot as usize) < addr_escaped.len()
            {
                addr_escaped[*slot as usize] = true;
            }
        }
    }

    let mut best: Option<(
        (bool, bool, usize),
        SlotId,
        bool,
        HashMap<BlockId, Vec<(ValueId, i8)>>,
    )> = None;
    for s in func.param_count..func.locals.len() {
        let local = &func.locals[s];
        let cslot = s as SlotId;
        if byte_copy_loops
            .iter()
            .any(|b| b.src_slot == cslot || b.dst_slot == cslot || b.cnt_slot == cslot)
        {
            continue;
        }
        if addr_escaped[s]
            || program.type_size(&local.ty) != 2
            || !matches!(local.ty, IrType::Ref { .. } | IrType::Int(IntType::U16))
        {
            continue;
        }
        let mut last_epoch = vec![0u32; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut ep = 0u32;
            for inst in &bb.insts {
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == cslot) {
                    ep += 1;
                }
            }
            last_epoch[bi] = ep;
        }
        // True iff `cslot` (held in `IX`) cannot be modified on any path from
        // `(def_bi, def_ep)` to `(use_bi, use_ep)` (#186).
        let ix_val_valid_at = |def_bi: usize, def_ep: u32, use_bi: usize, use_ep: u32| -> bool {
            if use_bi == def_bi {
                return use_ep == def_ep;
            }
            let def_id = func.blocks[def_bi].id;
            let use_id = func.blocks[use_bi].id;
            if def_ep != last_epoch[def_bi] || use_ep != 0 || !cfg.dominates(def_id, use_id) {
                return false;
            }
            let mut visited = vec![false; func.blocks.len()];
            let mut work = VecDeque::new();
            for &pid in cfg.preds(use_id) {
                if let Some(&p) = id_to_idx.get(&pid)
                    && p != def_bi
                    && !visited[p]
                {
                    visited[p] = true;
                    work.push_back(p);
                }
            }
            while let Some(cur) = work.pop_front() {
                if last_epoch[cur] > 0 {
                    return false;
                }
                for &pid in cfg.preds(func.blocks[cur].id) {
                    if let Some(&p) = id_to_idx.get(&pid)
                        && p != def_bi
                        && !visited[p]
                    {
                        visited[p] = true;
                        work.push_back(p);
                    }
                }
            }
            true
        };

        let mut ix_vals: HashMap<ValueId, (i32, usize, u32)> = HashMap::new();
        let mut step_vals: HashMap<ValueId, (usize, u32)> = HashMap::new();
        let mut store_count = 0usize;
        let mut bad = false;

        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            let mut epoch = 0u32;
            let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_ints.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        ix_vals.insert(*dst, (0, bi, epoch));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if ix_vals.contains_key(base) => {
                        let (d, b, e) = ix_vals[base];
                        if !ix_val_valid_at(b, e, bi, epoch) {
                            bad = true;
                            break;
                        }
                        let new_disp = d + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        ix_vals.insert(*dst, (new_disp, bi, epoch));
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if program.type_size(ty) == 2 => {
                        let is_step = (ix_vals.get(lhs) == Some(&(0, bi, epoch))
                            && const_ints
                                .get(rhs)
                                .is_some_and(|&k| (-32768..=32767).contains(&k)))
                            || (ix_vals.get(rhs) == Some(&(0, bi, epoch))
                                && const_ints
                                    .get(lhs)
                                    .is_some_and(|&k| (-32768..=32767).contains(&k)));
                        if is_step {
                            step_vals.insert(*dst, (bi, epoch));
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } if *slot == cslot => {
                        store_count += 1;
                        if let Some(&(sb, se)) = step_vals.get(val)
                            && (sb != bi || se != epoch)
                        {
                            bad = true;
                            break;
                        }
                        if let Some(&(_, vb, ve)) = ix_vals.get(val)
                            && !ix_val_valid_at(vb, ve, bi, epoch)
                        {
                            bad = true;
                            break;
                        }
                        epoch += 1;
                    }
                    _ => {}
                }
            }
            if bad {
                break;
            }
        }
        if bad || store_count == 0 {
            continue;
        }
        if step_vals.keys().any(|&v| count_val_uses(func, v) != 1) {
            continue;
        }

        let mut score = 0usize;
        let mut deref_or_field_count = 0usize;
        let mut has_nonzero_field = false;
        let mut used_in_loop = false;
        let mut entry_addrs: HashMap<BlockId, Vec<(ValueId, i8)>> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            let bb_in_loop = in_loop.contains(&bb.id);
            let weight = if bb_in_loop { 8 } else { 1 };
            let mut epoch = 0u32;
            for inst in &bb.insts {
                for (&v, &(def_bi, def_ep)) in &step_vals {
                    if inst.uses_val(v) {
                        let ok = bi == def_bi
                            && epoch == def_ep
                            && matches!(
                                inst,
                                IrInst::StoreLocal { slot, val, .. } if *slot == cslot && *val == v
                            );
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
                for (&v, &(disp, def_bi, def_ep)) in &ix_vals {
                    if inst.uses_val(v) {
                        if !ix_val_valid_at(def_bi, def_ep, bi, epoch) {
                            bad = true;
                            break;
                        }
                        if bi != def_bi {
                            let list = entry_addrs.entry(bb.id).or_default();
                            if !list.iter().any(|&(ev, _)| ev == v) {
                                list.push((v, disp as i8));
                            }
                        }
                        if disp != 0 {
                            has_nonzero_field = true;
                        }
                        let ok = match inst {
                            IrInst::FieldAddr {
                                base, byte_offset, ..
                            } => {
                                if *base == v {
                                    if *byte_offset != 0 {
                                        has_nonzero_field = true;
                                    }
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                            IrInst::LoadPtr { addr, .. } => {
                                if *addr == v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::StorePtr { addr, val, .. } => {
                                if *addr == v && *val != v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::MemSet { dst_addr, val, .. } => {
                                if *dst_addr == v && *val != v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } => {
                                if *dst_addr == v || *src_addr == v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::Call { .. } => disp == 0,
                            IrInst::BinOp { dst, .. } if step_vals.contains_key(dst) => disp == 0,
                            // Another local may take a copy (e.g. the start of an inner loop
                            // over a field array); codegen materializes `IX + disp` for it.
                            IrInst::StoreLocal { val, .. } => *val == v,
                            _ => false,
                        };
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == cslot) {
                    epoch += 1;
                }
            }
            if bad {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && (ix_vals.contains_key(&v) || step_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        if !bad && score >= 4 && deref_or_field_count >= 1 {
            let feeds_ix_callee = detect_ix_loop_lockstep(program, func, cslot).is_some_and(|ls| {
                wanted_ix_keys.contains(&(ls.global, ls.base_offset, ls.elem_size))
                    && ls.loop_bbs.iter().any(|&bid| {
                        func.blocks.iter().find(|b| b.id == bid).is_some_and(|b| {
                            let limit = if bid == ls.latch_bb {
                                ls.latch_call_limit_ii
                            } else {
                                b.insts.len()
                            };
                            b.insts[..limit].iter().any(|inst| {
                                let IrInst::Call { func: cid, args, .. } = inst else {
                                    return false;
                                };
                                let cidx = *cid as usize;
                                wanted_fn_keys.get(cidx).is_some_and(|keys| {
                                    keys.iter().any(|&(hp, g, off, esz)| {
                                        g == ls.global
                                            && off == ls.base_offset
                                            && esz == ls.elem_size
                                            && args
                                                .get(hp as usize)
                                                .is_some_and(|v| ls.iv_vals.contains(v))
                                    })
                                })
                            })
                        })
                    })
            });
            // In a scan loop (`header` guards a 1-byte field and jumps directly to `latch`
            // `ptr += stride`), the hot loop already runs in `HL`. With only `(ix + 0)`
            // accesses and no IX callee to feed, promoting to `IX` only adds `push/pop ix`,
            // `HL<->IX` transfers, and 3-4 B indexed encodings in the cold path (#127).
            if !feeds_ix_callee
                && !has_nonzero_field
                && is_scan_loop_ptr_slot(program, func, &cfg, cslot)
            {
                continue;
            }
            let rank = (feeds_ix_callee, has_nonzero_field, score);
            if best.as_ref().is_none_or(|(br, _, _, _)| rank > *br) {
                best = Some((rank, cslot, used_in_loop, entry_addrs));
            }
        }
    }
    best.map(|(rank, s, il, entry_addrs)| (s, rank.2, il, entry_addrs))
}

struct IxParamStats {
    score: usize,
    access_count: usize,
    in_loop: bool,
    in_call: bool,
    only_entry_bb: bool,
    has_store: bool,
    all_byte_reads: bool,
}

fn ix_param_stats(
    program: &IrProgram,
    func: &IrFunction,
    cslot: SlotId,
    alias_slots: &HashMap<SlotId, i8>,
) -> IxParamStats {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop_bbs.extend(lp.body.iter().copied());
    }
    let mut addr_of_p: HashSet<ValueId> = HashSet::new();
    let mut ix_vals: HashSet<ValueId> = HashSet::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { dst, slot }
                    if *slot == cslot || alias_slots.contains_key(slot) =>
                {
                    addr_of_p.insert(*dst);
                }
                IrInst::LoadLocal { dst, slot, .. }
                    if *slot == cslot || alias_slots.contains_key(slot) =>
                {
                    ix_vals.insert(*dst);
                }
                IrInst::LoadPtr { dst, addr, .. } if addr_of_p.contains(addr) => {
                    ix_vals.insert(*dst);
                }
                IrInst::FieldAddr { dst, base, .. } if ix_vals.contains(base) => {
                    ix_vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
    let mut stats = IxParamStats {
        score: 0,
        access_count: 0,
        in_loop: false,
        in_call: false,
        only_entry_bb: true,
        has_store: false,
        all_byte_reads: true,
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        let bb_in_loop = in_loop_bbs.contains(&bb.id);
        let weight = if bb_in_loop { 8 } else { 1 };
        for inst in &bb.insts {
            let mut touches = false;
            match inst {
                IrInst::FieldAddr { base, .. } if ix_vals.contains(base) => {
                    touches = true;
                    stats.score += weight;
                }
                IrInst::LoadPtr { addr, ty, .. } if ix_vals.contains(addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    if program.type_size(ty) != 1 {
                        stats.all_byte_reads = false;
                    }
                }
                IrInst::StorePtr { addr, .. } if ix_vals.contains(addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.has_store = true;
                    stats.all_byte_reads = false;
                }
                IrInst::MemSet { dst_addr, .. } if ix_vals.contains(dst_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.has_store = true;
                    stats.all_byte_reads = false;
                }
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } if ix_vals.contains(dst_addr) || ix_vals.contains(src_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    if ix_vals.contains(dst_addr) {
                        stats.has_store = true;
                    }
                    stats.all_byte_reads = false;
                }
                IrInst::StateTag { machine_addr, .. } if ix_vals.contains(machine_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                }
                IrInst::StateTransition { machine_addr, .. } if ix_vals.contains(machine_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.has_store = true;
                    stats.all_byte_reads = false;
                }
                IrInst::Call { args, .. } if args.iter().any(|a| ix_vals.contains(a)) => {
                    touches = true;
                    stats.in_call = true;
                }
                IrInst::IndexAddr { base, .. } if ix_vals.contains(base) => {
                    touches = true;
                    stats.score += weight;
                    stats.all_byte_reads = false;
                }
                _ => {}
            }
            if touches {
                if bb_in_loop {
                    stats.in_loop = true;
                }
                if bi != 0 {
                    stats.only_entry_bb = false;
                }
            }
        }
    }
    stats
}

fn ix_static_elem_score(func: &IrFunction, ise: &IxStaticElem) -> (usize, bool) {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop_bbs.extend(lp.body.iter().copied());
    }
    let mut vals: HashSet<ValueId> = ise.index_vals.iter().copied().collect();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if ise.alias_slots.contains_key(slot) => {
                    vals.insert(*dst);
                }
                IrInst::FieldAddr { dst, base, .. } if vals.contains(base) => {
                    vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
    let mut score = 0usize;
    let mut used_in_loop = false;
    for bb in &func.blocks {
        let bb_in_loop = in_loop_bbs.contains(&bb.id);
        let weight = if bb_in_loop { 8 } else { 1 };
        for inst in &bb.insts {
            match inst {
                IrInst::FieldAddr { base, .. }
                | IrInst::LoadPtr { addr: base, .. }
                | IrInst::StorePtr { addr: base, .. }
                | IrInst::MemSet { dst_addr: base, .. }
                    if vals.contains(base) =>
                {
                    score += weight;
                    if bb_in_loop {
                        used_in_loop = true;
                    }
                }
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } if vals.contains(dst_addr) || vals.contains(src_addr) => {
                    score += weight;
                    if bb_in_loop {
                        used_in_loop = true;
                    }
                }
                _ => {}
            }
        }
    }
    (score, used_in_loop)
}

/// Returns `true` when `ptr_slot` is the stepped pointer of a scan-loop shape (`header` loads
/// a single 1-byte field from `ptr_slot` and branches directly to `latch`, where `ptr_slot` is
/// incremented by a constant stride), so `detect_scan_loops` will keep it in `HL` on the hot path.
fn is_scan_loop_ptr_slot(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    ptr_slot: SlotId,
) -> bool {
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    for lp in cfg.natural_loops() {
        let (Some(&hdr_bi), Some(&latch_bi)) =
            (id_to_idx.get(&lp.header), id_to_idx.get(&lp.latch))
        else {
            continue;
        };
        if hdr_bi == latch_bi {
            continue;
        }
        let hdr_bb = &func.blocks[hdr_bi];
        let Terminator::Branch {
            then_bb, else_bb, ..
        } = hdr_bb.term
        else {
            continue;
        };
        if then_bb != lp.latch && else_bb != lp.latch {
            continue;
        }
        let latch_bb = &func.blocks[latch_bi];
        let latch_updates_ptr = latch_bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == ptr_slot));
        if !latch_updates_ptr {
            continue;
        }
        // Header reads `ptr_slot` and performs a single 1-byte `LoadPtr` (no calls or stores).
        let mut reads_ptr = false;
        let mut load1_count = 0usize;
        let mut hdr_ok = true;
        for inst in &hdr_bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } if *slot == ptr_slot => reads_ptr = true,
                IrInst::LoadPtr {
                    ty,
                    volatile: false,
                    ..
                } if program.type_size(ty) == 1 => load1_count += 1,
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::BinOp {
                    op: IrBinOp::Eq | IrBinOp::Ne,
                    ..
                } => {}
                _ => {
                    hdr_ok = false;
                    break;
                }
            }
        }
        if hdr_ok && reads_ptr && load1_count == 1 {
            return true;
        }
    }
    false
}

fn is_plain_2b_cast(program: &IrProgram, from_ty: &IrType, to_ty: &IrType) -> bool {
    program.type_size(from_ty) == 2
        && program.type_size(to_ty) == 2
        && !matches!(from_ty, IrType::Fixed { .. })
        && !matches!(to_ty, IrType::Fixed { .. })
}

struct IxStaticCand {
    global: u32,
    base_offset: u16,
    elem_size: u16,
    len: u16,
    hoist_param: Option<SlotId>,
    roots: BTreeSet<ValueId>,
}

fn eval_ix_static_cand(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    in_loop: &HashSet<BlockId>,
    slot_store_vals: &HashMap<SlotId, Vec<ValueId>>,
    slot_addr_vals: &HashMap<SlotId, Vec<ValueId>>,
    cand: &IxStaticCand,
    require_min_accesses: bool,
) -> Option<((usize, bool, usize), IxStaticElem)> {
    let mut ix_vals: HashMap<ValueId, i32> = cand.roots.iter().map(|&r| (r, 0)).collect();
    let mut candidate_alias_slots: BTreeMap<SlotId, i8> = BTreeMap::new();
    let mut alias_addr_vals: HashMap<ValueId, i8> = HashMap::new();

    loop {
        let mut changed = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&d) = candidate_alias_slots.get(slot) {
                            let prev = ix_vals.insert(*dst, d as i32);
                            if prev != Some(d as i32) {
                                changed = true;
                            }
                        }
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } => {
                        if let Some(&d) = alias_addr_vals.get(addr) {
                            let prev = ix_vals.insert(*dst, d as i32);
                            if prev != Some(d as i32) {
                                changed = true;
                            }
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if is_plain_2b_cast(program, from_ty, to_ty) => {
                        if let Some(&d) = ix_vals.get(val) {
                            let prev = ix_vals.insert(*dst, d);
                            if prev != Some(d) {
                                changed = true;
                            }
                        }
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&d) = ix_vals.get(base) {
                            let new_disp = d + (*byte_offset as i32);
                            if !(-128..=124).contains(&new_disp) {
                                return None;
                            }
                            let prev = ix_vals.insert(*dst, new_disp);
                            if prev != Some(new_disp) {
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for (&slot, vals) in slot_store_vals {
            if candidate_alias_slots.contains_key(&slot) || vals.is_empty() {
                continue;
            }
            if let Some(&first_d) = ix_vals.get(&vals[0])
                && (-128..=124).contains(&first_d)
                && vals.iter().all(|v| ix_vals.get(v) == Some(&first_d))
            {
                let addrs = slot_addr_vals.get(&slot).map(Vec::as_slice).unwrap_or(&[]);
                let addrs_only_loadptr = addrs.iter().all(|&av| {
                    func.blocks.iter().all(|b| {
                        b.insts.iter().all(|u| {
                            !u.uses_val(av)
                                || matches!(u, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == av)
                        }) && !matches!(
                            b.term,
                            Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == av
                        )
                    })
                });
                if addrs_only_loadptr {
                    let disp_i8 = first_d as i8;
                    candidate_alias_slots.insert(slot, disp_i8);
                    for &av in addrs {
                        alias_addr_vals.insert(av, disp_i8);
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut access_count = 0usize;
    let mut in_loop_access_count = 0usize;
    let mut access_score = 0usize;
    for bb in &func.blocks {
        let in_lp = in_loop.contains(&bb.id);
        let weight = if in_lp { 8 } else { 1 };
        for inst in &bb.insts {
            for (&v, &disp) in &ix_vals {
                if !inst.uses_val(v) {
                    continue;
                }
                let ok = match inst {
                    IrInst::FieldAddr { base, .. } => *base == v,
                    IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                    IrInst::Cast { dst, val, .. } => *val == v && ix_vals.contains_key(dst),
                    IrInst::StoreLocal { slot, val, .. } => {
                        candidate_alias_slots.get(slot).copied() == Some(disp as i8) && *val == v
                    }
                    IrInst::LoadPtr { addr, .. } => {
                        if *addr == v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::StorePtr { addr, val, .. } => {
                        if *addr == v && *val != v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MemSet { dst_addr, val, .. } => {
                        if *dst_addr == v && *val != v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MemCopy {
                        dst_addr, src_addr, ..
                    } => {
                        if *dst_addr == v || *src_addr == v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MemFill { dst_addr, .. } => {
                        if *dst_addr == v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MakeSlice { ptr, len, .. } => *ptr == v && *len != v,
                    IrInst::StateTag { machine_addr, .. } => *machine_addr == v && disp == 0,
                    IrInst::StateTransition {
                        machine_addr,
                        field_vals,
                        ..
                    } => {
                        *machine_addr == v
                            && disp == 0
                            && field_vals.iter().all(|(_, fv, _)| *fv != v)
                    }
                    IrInst::CallIndirect { addr, .. } => *addr != v,
                    IrInst::Call { .. } | IrInst::ExternCall { .. } => true,
                    _ => false,
                };
                if !ok {
                    return None;
                }
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && ix_vals.contains_key(&v)
        {
            return None;
        }
    }

    let rank = (access_score, cand.hoist_param.is_some(), access_count);
    Some((
        rank,
        IxStaticElem {
            global: cand.global,
            base_offset: cand.base_offset,
            elem_size: cand.elem_size,
            len: cand.len,
            hoist_param: cand.hoist_param,
            index_vals: cand.roots.clone(),
            alias_slots: candidate_alias_slots,
            hoist_param_vals: HashSet::new(),
            hoist_param_dead_in_body: false,
            hoist_local: None,
            hoist_local_inst_idx: None,
            hoist_local_vals: HashSet::new(),
        },
    ))
    .filter(|_| {
        access_count >= 1
            && (!require_min_accesses || access_count >= 3 || in_loop_access_count >= 2)
    })
}

/// Collects mapping `ValueId -> (param SlotId, narrowed)` for unmodified scalar unsigned params and
/// their single-store immutable alias locals within `func`.
fn collect_param_idx_vals(
    program: &IrProgram,
    func: &IrFunction,
) -> HashMap<ValueId, (SlotId, bool)> {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut single_store: Vec<Option<(BlockId, usize, ValueId)>> = vec![None; func.locals.len()];
    let mut load_locs: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); func.locals.len()];
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < store_counts.len() {
                        store_counts[s] += 1;
                        if store_counts[s] == 1 {
                            single_store[s] = Some((bb.id, ii, *val));
                        } else {
                            single_store[s] = None;
                        }
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < load_locs.len() {
                        load_locs[s].push((bb.id, ii));
                    }
                }
                _ => {}
            }
        }
    }

    let mut param_alias_slots: HashMap<SlotId, (SlotId, bool)> = HashMap::new();
    for (s, local) in func.locals.iter().enumerate().take(func.param_count) {
        if !addr_escaped[s]
            && store_counts[s] == 0
            && matches!(program.type_size(&local.ty), 1 | 2)
            && !is_signed_ty(&local.ty)
        {
            param_alias_slots.insert(s as SlotId, (s as SlotId, false));
        }
    }

    let mut param_idx_vals: HashMap<ValueId, (SlotId, bool)> = HashMap::new();
    loop {
        let mut added_slot = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        if let Some(&(slot, narrowed)) = param_idx_vals.get(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                        {
                            let from_sz = program.type_size(from_ty);
                            let to_sz = program.type_size(to_ty);
                            if matches!(from_sz, 1 | 2) && to_sz == 2 {
                                param_idx_vals.insert(*dst, (slot, narrowed));
                            } else if from_sz == 2 && to_sz == 1 {
                                param_idx_vals.insert(*dst, (slot, true));
                            }
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&(pslot, narrowed)) = param_alias_slots.get(slot) {
                            param_idx_vals.insert(*dst, (pslot, narrowed));
                        }
                    }
                    _ => {}
                }
            }
        }
        for s in func.param_count..func.locals.len() {
            let slot = s as SlotId;
            if param_alias_slots.contains_key(&slot)
                || addr_escaped[s]
                || store_counts[s] != 1
                || !matches!(program.type_size(&func.locals[s].ty), 1 | 2)
                || is_signed_ty(&func.locals[s].ty)
            {
                continue;
            }
            if let Some((s_bb, s_ii, sval)) = single_store[s]
                && let Some(&(pslot, narrowed)) = param_idx_vals.get(&sval)
                && cfg.is_reachable(s_bb)
                && load_locs[s].iter().all(|&(l_bb, l_ii)| {
                    !cfg.is_reachable(l_bb)
                        || (if l_bb == s_bb {
                            s_ii < l_ii
                        } else {
                            cfg.dominates(s_bb, l_bb)
                        })
                })
            {
                param_alias_slots.insert(slot, (pslot, narrowed));
                added_slot = true;
            }
        }
        if !added_slot {
            break;
        }
    }
    param_idx_vals
}

/// Promotes a hot invariant `&STATIC_GLOBAL[.field*][idx]` element pointer to `IX` when `IX`
/// is otherwise unused and all derived field accesses fit `-128..=124`.
/// Returns `(strict_elem, hoist_param_cands)` where `strict_elem` requires `>= 3` accesses
/// (or `>= 2` in loop) and `hoist_param_cands` contains the best relaxed (`>= 1` access)
/// candidate for each distinct `(global, base_offset, elem_size, hoist_param)` key.
fn detect_ix_static_elem(
    program: &IrProgram,
    func: &IrFunction,
) -> (Option<IxStaticElem>, Vec<IxStaticElem>) {
    if !can_use_ix_in_fn(program, func) || func.blocks.is_empty() {
        return (None, Vec::new());
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut single_store: Vec<Option<(BlockId, usize, ValueId)>> = vec![None; func.locals.len()];
    let mut load_locs: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); func.locals.len()];
    let mut slot_store_vals: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let mut slot_addr_vals: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                    slot_addr_vals.entry(*slot).or_default().push(*dst);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < store_counts.len() {
                        store_counts[s] += 1;
                        if store_counts[s] == 1 {
                            single_store[s] = Some((bb.id, ii, *val));
                        } else {
                            single_store[s] = None;
                        }
                    }
                    if s >= func.param_count {
                        slot_store_vals.entry(*slot).or_default().push(*val);
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < load_locs.len() {
                        load_locs[s].push((bb.id, ii));
                    }
                }
                _ => {}
            }
        }
    }

    let mut param_alias_slots: HashMap<SlotId, (SlotId, bool)> = HashMap::new();
    for (s, local) in func.locals.iter().enumerate().take(func.param_count) {
        if !addr_escaped[s]
            && store_counts[s] == 0
            && matches!(program.type_size(&local.ty), 1 | 2)
            && !is_signed_ty(&local.ty)
        {
            param_alias_slots.insert(s as SlotId, (s as SlotId, false));
        }
    }

    let mut static_bases: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut static_base_slots: HashMap<SlotId, (u32, u16)> = HashMap::new();
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    let mut param_idx_vals: HashMap<ValueId, (SlotId, bool)> = HashMap::new();

    loop {
        let mut added_slot = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, .. } => {
                        const_ints.insert(*dst);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        static_bases.insert(*dst, (*global, 0));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(gid, off)) = static_bases.get(base)
                            && let Some(new_off) = off.checked_add(*byte_offset)
                        {
                            static_bases.insert(*dst, (gid, new_off));
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        if is_plain_2b_cast(program, from_ty, to_ty)
                            && let Some(&b) = static_bases.get(val)
                        {
                            static_bases.insert(*dst, b);
                        }
                        if let Some(&(slot, narrowed)) = param_idx_vals.get(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                        {
                            let from_sz = program.type_size(from_ty);
                            let to_sz = program.type_size(to_ty);
                            if matches!(from_sz, 1 | 2) && to_sz == 2 {
                                param_idx_vals.insert(*dst, (slot, narrowed));
                            } else if from_sz == 2 && to_sz == 1 {
                                param_idx_vals.insert(*dst, (slot, true));
                            }
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&sb) = static_base_slots.get(slot) {
                            static_bases.insert(*dst, sb);
                        }
                        if let Some(&(pslot, narrowed)) = param_alias_slots.get(slot) {
                            param_idx_vals.insert(*dst, (pslot, narrowed));
                        }
                    }
                    _ => {}
                }
            }
        }
        for s in func.param_count..func.locals.len() {
            let slot = s as SlotId;
            if addr_escaped[s]
                || store_counts[s] != 1
                || !matches!(program.type_size(&func.locals[s].ty), 1 | 2)
            {
                continue;
            }
            let Some((s_bb, s_ii, sval)) = single_store[s] else {
                continue;
            };
            let dom_ok = cfg.is_reachable(s_bb)
                && load_locs[s].iter().all(|&(l_bb, l_ii)| {
                    !cfg.is_reachable(l_bb)
                        || (if l_bb == s_bb {
                            s_ii < l_ii
                        } else {
                            cfg.dominates(s_bb, l_bb)
                        })
                });
            if !dom_ok {
                continue;
            }
            if !static_base_slots.contains_key(&slot)
                && program.type_size(&func.locals[s].ty) == 2
                && let Some(&sb) = static_bases.get(&sval)
            {
                static_base_slots.insert(slot, sb);
                added_slot = true;
            }
            if !param_alias_slots.contains_key(&slot)
                && !is_signed_ty(&func.locals[s].ty)
                && let Some(&(pslot, narrowed)) = param_idx_vals.get(&sval)
            {
                param_alias_slots.insert(slot, (pslot, narrowed));
                added_slot = true;
            }
        }
        if !added_slot {
            break;
        }
    }

    #[derive(Clone, Copy)]
    struct SiteInfo {
        dst: ValueId,
        global: u32,
        base_offset: u16,
        elem_size: u16,
        len: u16,
        param_slot: Option<SlotId>,
    }
    let mut sites: Vec<SiteInfo> = Vec::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        for inst in &bb.insts {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } = inst
                && *elem_size >= 1
                && !const_ints.contains(index)
                && static_bases.contains_key(base)
            {
                let (gid, base_off) = static_bases[base];
                let param_slot = param_idx_vals.get(index).and_then(|&(pslot, narrowed)| {
                    let allow = !narrowed
                        || (*len > 0 && *len <= 256)
                        || program.type_size(&func.locals[pslot as usize].ty) == 1;
                    allow.then_some(pslot)
                });
                sites.push(SiteInfo {
                    dst: *dst,
                    global: gid,
                    base_offset: base_off,
                    elem_size: *elem_size,
                    len: *len,
                    param_slot,
                });
            }
        }
    }

    if sites.is_empty() {
        return (None, Vec::new());
    }

    let mut best: Option<((usize, bool, usize), IxStaticElem)> = None;
    let mut relaxed_by_key: HashMap<(u32, u16, u16, SlotId), ((usize, bool, usize), IxStaticElem)> =
        HashMap::new();
    let mut record_relaxed = |rank: (usize, bool, usize), elem: IxStaticElem| {
        if let Some(hp) = elem.hoist_param {
            let key = (elem.global, elem.base_offset, elem.elem_size, hp);
            if relaxed_by_key.get(&key).is_none_or(|(br, _)| rank > *br) {
                relaxed_by_key.insert(key, (rank, elem));
            }
        }
    };
    let mut valid_single_sites: HashSet<ValueId> = HashSet::new();
    let mut by_param_key: HashMap<(u32, u16, SlotId, u16), Vec<SiteInfo>> = HashMap::new();
    for &s in &sites {
        if let Some(pslot) = s.param_slot {
            by_param_key
                .entry((s.global, s.base_offset, pslot, s.elem_size))
                .or_default()
                .push(s);
        }
        let cand = IxStaticCand {
            global: s.global,
            base_offset: s.base_offset,
            elem_size: s.elem_size,
            len: s.len,
            hoist_param: s.param_slot,
            roots: BTreeSet::from([s.dst]),
        };
        if let Some((rank, elem)) = eval_ix_static_cand(
            program,
            func,
            &cfg,
            &in_loop,
            &slot_store_vals,
            &slot_addr_vals,
            &cand,
            true,
        ) {
            valid_single_sites.insert(s.dst);
            if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                best = Some((rank, elem.clone()));
            }
            record_relaxed(rank, elem);
        } else if let Some((rank, elem)) = eval_ix_static_cand(
            program,
            func,
            &cfg,
            &in_loop,
            &slot_store_vals,
            &slot_addr_vals,
            &cand,
            false,
        ) {
            valid_single_sites.insert(s.dst);
            record_relaxed(rank, elem);
        }
    }

    let make_group_cand = |gid: u32, base_off: u16, pslot: SlotId, esz: u16, group: &[SiteInfo]| {
        let group_len = if group.iter().all(|s| s.len == 0) {
            0
        } else if group.iter().all(|s| s.len > 0) {
            group.iter().map(|s| s.len).max().unwrap_or(1)
        } else {
            u16::MAX
        };
        IxStaticCand {
            global: gid,
            base_offset: base_off,
            elem_size: esz,
            len: group_len,
            hoist_param: Some(pslot),
            roots: group.iter().map(|s| s.dst).collect(),
        }
    };

    for ((gid, base_off, pslot, esz), group) in by_param_key {
        if group.len() < 2 {
            continue;
        }
        let full_cand = make_group_cand(gid, base_off, pslot, esz, &group);
        if let Some((rank, elem)) = eval_ix_static_cand(
            program,
            func,
            &cfg,
            &in_loop,
            &slot_store_vals,
            &slot_addr_vals,
            &full_cand,
            true,
        ) {
            if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                best = Some((rank, elem.clone()));
            }
            record_relaxed(rank, elem);
            continue;
        } else if let Some((rank, elem)) = eval_ix_static_cand(
            program,
            func,
            &cfg,
            &in_loop,
            &slot_store_vals,
            &slot_addr_vals,
            &full_cand,
            false,
        ) {
            record_relaxed(rank, elem);
            continue;
        }
        let filtered: Vec<SiteInfo> = group
            .into_iter()
            .filter(|s| valid_single_sites.contains(&s.dst))
            .collect();
        if filtered.len() >= 2 {
            let sub_cand = make_group_cand(gid, base_off, pslot, esz, &filtered);
            if let Some((rank, elem)) = eval_ix_static_cand(
                program,
                func,
                &cfg,
                &in_loop,
                &slot_store_vals,
                &slot_addr_vals,
                &sub_cand,
                true,
            ) {
                if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                    best = Some((rank, elem.clone()));
                }
                record_relaxed(rank, elem);
            } else if let Some((rank, elem)) = eval_ix_static_cand(
                program,
                func,
                &cfg,
                &in_loop,
                &slot_store_vals,
                &slot_addr_vals,
                &sub_cand,
                false,
            ) {
                record_relaxed(rank, elem);
            }
        }
    }

    let finalize = |mut elem: IxStaticElem, allow_hoist_local: bool| -> IxStaticElem {
        if let Some(hp) = elem.hoist_param {
            let allow_narrow = (elem.len > 0 && elem.len <= 256)
                || program.type_size(&func.locals[hp as usize].ty) == 1;
            elem.hoist_param_vals = param_idx_vals
                .iter()
                .filter_map(|(&vid, &(slot, narrowed))| {
                    (slot == hp && (!narrowed || allow_narrow)).then_some(vid)
                })
                .collect();
            elem.hoist_param_dead_in_body =
                is_hoist_param_dead_in_body(func, hp, &elem.index_vals);
        } else if allow_hoist_local && elem.index_vals.len() == 1 {
            populate_hoist_local(program, func, &addr_escaped, &mut elem);
        }
        elem
    };

    let mut hoist_cands: Vec<((usize, bool, usize), IxStaticElem)> = relaxed_by_key
        .into_values()
        .map(|(rank, elem)| (rank, finalize(elem, false)))
        .collect();
    hoist_cands.sort_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| {
            (a.1.global, a.1.base_offset, a.1.elem_size, a.1.hoist_param)
                .cmp(&(b.1.global, b.1.base_offset, b.1.elem_size, b.1.hoist_param))
        })
    });
    (
        best.map(|(_, elem)| finalize(elem, true)),
        hoist_cands.into_iter().map(|(_, e)| e).collect(),
    )
}

fn populate_hoist_local(
    program: &IrProgram,
    func: &IrFunction,
    addr_escaped: &[bool],
    elem: &mut IxStaticElem,
) {
    let Some(&root_dst) = elem.index_vals.iter().next() else {
        return;
    };
    let mut def_loc: Option<(usize, usize, ValueId)> = None;
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr { dst, index, .. } = inst
                && *dst == root_dst
            {
                def_loc = Some((bi, ii, *index));
                break;
            }
        }
        if def_loc.is_some() {
            break;
        }
    }
    let Some((def_bi, def_ii, mut cur_v)) = def_loc else {
        return;
    };
    let def_bb = &func.blocks[def_bi];
    // Walk backward within `def_bb` through unsigned/plain casts to a `LoadLocal(iv_slot)`.
    let mut cast_end_ii = def_ii;
    let iv_slot = loop {
        let mut next: Option<(usize, ValueId)> = None;
        let mut found_slot: Option<(usize, SlotId)> = None;
        for (ii, inst) in def_bb.insts[..cast_end_ii].iter().enumerate().rev() {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if *dst == cur_v
                    && !is_signed_ty(from_ty)
                    && matches!(program.type_size(from_ty), 1 | 2)
                    && program.type_size(to_ty) == 2
                    && !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. }) =>
                {
                    next = Some((ii, *val));
                    break;
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if *dst == cur_v
                        && !addr_escaped.get(*slot as usize).copied().unwrap_or(true)
                        && !is_signed_ty(ty)
                        && matches!(program.type_size(ty), 1 | 2) =>
                {
                    found_slot = Some((ii, *slot));
                    break;
                }
                _ => {}
            }
        }
        if let Some((load_ii, slot)) = found_slot {
            if def_bb.insts[(load_ii + 1)..def_ii]
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            {
                return;
            }
            break slot;
        } else if let Some((cii, prev_v)) = next {
            cast_end_ii = cii;
            cur_v = prev_v;
        } else {
            return;
        }
    };

    let mut vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && *slot == iv_slot
            {
                vals.insert(*dst);
            } else if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && vals.contains(val)
                && !is_signed_ty(from_ty)
                && matches!(program.type_size(from_ty), 1 | 2)
                && program.type_size(to_ty) == 2
                && !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
            {
                vals.insert(*dst);
            }
        }
    }
    elem.hoist_local = Some((iv_slot, def_bb.id));
    elem.hoist_local_inst_idx = Some(def_ii);
    elem.hoist_local_vals = vals;
}

fn collect_ise_derived_vals(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    ise: &IxStaticElem,
) -> HashSet<ValueId> {
    let mut vals: HashSet<ValueId> = ise.index_vals.iter().copied().collect();
    for _ in 0..4 {
        let mut added = false;
        for &bi in cfg.rpo_indices() {
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if ise.alias_slots.contains_key(slot) => {
                        added |= vals.insert(*dst);
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if vals.contains(val) && is_plain_2b_cast(program, from_ty, to_ty) => {
                        added |= vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if vals.contains(base) => {
                        added |= vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }
    vals
}

fn find_inner_loop_entry(
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    hdr: BlockId,
    inner_bbs: &HashSet<BlockId>,
) -> Option<(usize, Option<BlockId>)> {
    let mut outside_hdr_preds = cfg
        .reachable_preds(hdr)
        .into_iter()
        .filter(|p| !inner_bbs.contains(p));
    let pre_bb_id = outside_hdr_preds.next()?;
    if outside_hdr_preds.next().is_some() {
        return None;
    }
    let non_hdr_outside_pred = inner_bbs.iter().any(|&b| {
        b != hdr
            && cfg
                .reachable_preds(b)
                .into_iter()
                .any(|p| !inner_bbs.contains(&p))
    });
    if non_hdr_outside_pred {
        return None;
    }
    let pre_bb_idx = func.blocks.iter().position(|b| b.id == pre_bb_id)?;
    let skip_bb = match func.blocks[pre_bb_idx].term {
        Terminator::Goto(t) if t == hdr => None,
        Terminator::Branch {
            then_bb, else_bb, ..
        } if then_bb == hdr && !inner_bbs.contains(&else_bb) => Some(else_bb),
        Terminator::Branch {
            then_bb, else_bb, ..
        } if else_bb == hdr && !inner_bbs.contains(&then_bb) => Some(then_bb),
        _ => return None,
    };
    Some((pre_bb_idx, skip_bb))
}

fn partition_inner_exits(
    cfg: &aun_ir::cfg::Cfg,
    inner_bbs: &HashSet<BlockId>,
    pre_branch_skip_bb: Option<BlockId>,
) -> (HashSet<BlockId>, HashSet<BlockId>) {
    let mut pure_exit_bbs = HashSet::new();
    let mut mixed_exit_bbs = HashSet::new();
    for &b in inner_bbs {
        for &succ in cfg.succs(b) {
            if !inner_bbs.contains(&succ) {
                let is_pure = pre_branch_skip_bb != Some(succ)
                    && cfg
                        .reachable_preds(succ)
                        .into_iter()
                        .all(|p| inner_bbs.contains(&p));
                if is_pure {
                    pure_exit_bbs.insert(succ);
                } else {
                    mixed_exit_bbs.insert(succ);
                }
            }
        }
    }
    (pure_exit_bbs, mixed_exit_bbs)
}

/// Checks if an inner loop using `lslot` (`ix_local_slot`) can coexist with outer `outer_ise`
/// by bracketing with `push ix`/`pop ix` (and spilling outer IX to scratch when interleaved).
fn detect_ix_inner_region_local(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
    outer_ise: &IxStaticElem,
) -> Option<IxInnerRegion> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        if !cfg.is_reachable(func.blocks[bi].id) {
            continue;
        }
        if bb
            .insts
            .iter()
            .any(|inst| matches!(inst, IrInst::AddrLocal { slot, .. } if *slot == lslot))
        {
            return None;
        }
    }

    let ise_vals = collect_ise_derived_vals(program, func, &cfg, outer_ise);

    let mut by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for lp in loops {
        by_header
            .entry(lp.header)
            .or_default()
            .extend(lp.body.iter().copied());
    }

    let mut lslot_vals: HashSet<ValueId> = HashSet::new();
    for _ in 0..4 {
        let mut added = false;
        for &bi in cfg.rpo_indices() {
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == lslot => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if lslot_vals.contains(base) => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if lslot_vals.contains(val) && is_plain_2b_cast(program, from_ty, to_ty) => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::BinOp { dst, lhs, rhs, .. }
                        if lslot_vals.contains(lhs) || lslot_vals.contains(rhs) =>
                    {
                        added |= lslot_vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }

    for (hdr, inner_bbs) in by_header {
        let Some((pre_bb_idx, pre_branch_skip_bb)) =
            find_inner_loop_entry(func, &cfg, hdr, &inner_bbs)
        else {
            continue;
        };

        let mut init_inst_idx = None;
        let mut valid_lslot_scope = true;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) || inner_bbs.contains(&bb.id) {
                continue;
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, .. } if *slot == lslot => {
                        if bi == pre_bb_idx && init_inst_idx.is_none() {
                            init_inst_idx = Some(ii);
                        } else {
                            valid_lslot_scope = false;
                            break;
                        }
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == lslot => {
                        valid_lslot_scope = false;
                        break;
                    }
                    _ if lslot_vals.iter().any(|&v| inst.uses_val(v)) => {
                        valid_lslot_scope = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !valid_lslot_scope {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && lslot_vals.contains(&v)
            {
                valid_lslot_scope = false;
                break;
            }
        }
        let Some(init_ii) = init_inst_idx else {
            continue;
        };
        if !valid_lslot_scope {
            continue;
        }

        // Check whether outer `ise` is accessed inside `pre_bb[init_ii..]` (not supported for
        // non-spilled path; if inside `inner_bbs`, mark `spill_outer_ix = true`).
        let pre_after_touches_outer = func.blocks[pre_bb_idx].insts[init_ii..].iter().any(|inst| {
            inst.dst().is_some_and(|d| ise_vals.contains(&d))
                || ise_vals.iter().any(|&v| inst.uses_val(v))
                || matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                        if outer_ise.alias_slots.contains_key(slot)
                )
        });
        if pre_after_touches_outer {
            continue;
        }

        let spill_outer_ix = func.blocks.iter().any(|bb| {
            inner_bbs.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    inst.dst().is_some_and(|d| ise_vals.contains(&d))
                        || ise_vals.iter().any(|&v| inst.uses_val(v))
                        || matches!(
                            inst,
                            IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                                if outer_ise.alias_slots.contains_key(slot)
                        )
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if ise_vals.contains(&v)
                ))
        });

        let (pure_exit_bbs, mixed_exit_bbs) =
            partition_inner_exits(&cfg, &inner_bbs, pre_branch_skip_bb);
        return Some(IxInnerRegion {
            pre_bb_idx,
            header_id: hdr,
            kind: IxInnerKind::LocalSlot {
                init_inst_idx: init_ii,
            },
            inner_bbs,
            pure_exit_bbs,
            mixed_exit_bbs,
            pre_branch_skip_bb,
            spill_outer_ix,
            use_iy: false,
        });
    }
    None
}

/// Checks if an inner loop using a non-hoisted inner `IxStaticElem` (`inner_ise`) can coexist
/// with an outer param-hoisted `outer_ise` via `push ix` on entry and `pop ix` on exit (spilling
/// outer `IX` to cross-block scratch whenever `outer_ise` pointers/calls are interleaved).
fn detect_ix_inner_region_static(
    program: &IrProgram,
    func: &IrFunction,
    inner_ise: &IxStaticElem,
    outer_ise: &IxStaticElem,
) -> Option<IxInnerRegion> {
    if func.blocks.is_empty() || inner_ise.hoist_param.is_some() || outer_ise.hoist_param.is_none()
    {
        return None;
    }
    if inner_ise
        .index_vals
        .iter()
        .any(|v| outer_ise.index_vals.contains(v))
        || inner_ise
            .alias_slots
            .keys()
            .any(|s| outer_ise.alias_slots.contains_key(s))
    {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    let inner_vals = collect_ise_derived_vals(program, func, &cfg, inner_ise);
    let outer_vals = collect_ise_derived_vals(program, func, &cfg, outer_ise);
    if inner_vals.iter().any(|v| outer_vals.contains(v)) {
        return None;
    }

    // Every block defining/using `inner_vals` or accessing `inner_ise.alias_slots` must lie
    // inside the chosen inner loop's blocks.
    let mut required_bbs: HashSet<BlockId> = HashSet::new();
    for bb in &func.blocks {
        if !cfg.is_reachable(bb.id) {
            continue;
        }
        let touches_inner = bb.insts.iter().any(|inst| {
            inst.dst().is_some_and(|d| inner_vals.contains(&d))
                || inner_vals.iter().any(|&v| inst.uses_val(v))
                || matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. }
                        | IrInst::StoreLocal { slot, .. }
                        | IrInst::AddrLocal { slot, .. }
                        if inner_ise.alias_slots.contains_key(slot)
                )
        }) || matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                if inner_vals.contains(&v)
        );
        if touches_inner {
            required_bbs.insert(bb.id);
        }
    }
    if required_bbs.is_empty() {
        return None;
    }

    let mut by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for lp in loops {
        by_header
            .entry(lp.header)
            .or_default()
            .extend(lp.body.iter().copied());
    }

    // Prefer the smallest enclosing loop whose body contains all `required_bbs`.
    let mut cands: Vec<(usize, BlockId, HashSet<BlockId>)> = by_header
        .into_iter()
        .filter(|(_, body)| required_bbs.is_subset(body))
        .map(|(h, body)| (body.len(), h, body))
        .collect();
    cands.sort_by_key(|&(len, h, _)| (len, h));

    for (_, hdr, inner_bbs) in cands {
        let Some((pre_bb_idx, pre_branch_skip_bb)) =
            find_inner_loop_entry(func, &cfg, hdr, &inner_bbs)
        else {
            continue;
        };
        let spill_outer_ix = func.blocks.iter().any(|bb| {
            inner_bbs.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    inst.dst().is_some_and(|d| outer_vals.contains(&d))
                        || outer_vals.iter().any(|&v| inst.uses_val(v))
                        || matches!(
                            inst,
                            IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                                if outer_ise.alias_slots.contains_key(slot)
                        )
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if outer_vals.contains(&v)
                ))
        });
        let (pure_exit_bbs, mixed_exit_bbs) =
            partition_inner_exits(&cfg, &inner_bbs, pre_branch_skip_bb);
        return Some(IxInnerRegion {
            pre_bb_idx,
            header_id: hdr,
            kind: IxInnerKind::StaticElem(inner_ise.clone()),
            inner_bbs,
            pure_exit_bbs,
            mixed_exit_bbs,
            pre_branch_skip_bb,
            spill_outer_ix,
            use_iy: false,
        });
    }
    None
}

/// Detects an outer loop where `lslot` (`ix_local_slot`) steps through `&G[0] + base_offset` by
/// `elem_size` in lockstep with a scalar induction variable `iv_slot` (`0, 1, ...`).
fn detect_ix_loop_lockstep(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
) -> Option<IxLoopLockstep> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    let mut addr_escaped = vec![false; func.locals.len()];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut static_addrs: HashMap<ValueId, (u32, u16)> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    static_addrs.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = static_addrs.get(base)
                        && let Some(no) = off.checked_add(*byte_offset)
                    {
                        static_addrs.insert(*dst, (gid, no));
                    }
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if is_plain_2b_cast(program, from_ty, to_ty) => {
                    if let Some(&sa) = static_addrs.get(val) {
                        static_addrs.insert(*dst, sa);
                    }
                }
                _ => {}
            }
        }
    }

    // Helper: trace a stepped `val` in `bb` back to `LoadLocal(slot) + k` before `store_ii`.
    let match_slot_step =
        |bb: &BasicBlock, target_slot: SlotId, store_ii: usize, val: ValueId| -> Option<i64> {
            let mut slot_loads: HashSet<ValueId> = HashSet::new();
            let mut step_vals: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts[..store_ii] {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == target_slot => {
                        slot_loads.insert(*dst);
                    }
                    IrInst::StoreLocal { slot, .. } if *slot == target_slot => {
                        slot_loads.clear();
                        step_vals.clear();
                    }
                    IrInst::Cast {
                        dst,
                        val: cv,
                        from_ty,
                        to_ty,
                    } if !is_signed_ty(from_ty)
                        && matches!(program.type_size(from_ty), 1 | 2)
                        && matches!(program.type_size(to_ty), 1 | 2) =>
                    {
                        if slot_loads.contains(cv) {
                            slot_loads.insert(*dst);
                        }
                        if let Some(&k) = step_vals.get(cv) {
                            step_vals.insert(*dst, k);
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if slot_loads.contains(lhs)
                            && let Some(&k) = const_ints.get(rhs)
                        {
                            step_vals.insert(*dst, k);
                        } else if slot_loads.contains(rhs)
                            && let Some(&k) = const_ints.get(lhs)
                        {
                            step_vals.insert(*dst, k);
                        }
                    }
                    _ => {}
                }
            }
            step_vals.get(&val).copied()
        };

    let mut by_header: HashMap<BlockId, Vec<&aun_ir::cfg::NaturalLoop>> = HashMap::new();
    for lp in loops {
        by_header.entry(lp.header).or_default().push(lp);
    }

    let mut best: Option<(usize, IxLoopLockstep)> = None;
    for (hdr, grp) in by_header {
        if grp.len() != 1 {
            continue;
        }
        let lp = grp[0];
        let mut outside_hdr_preds = cfg
            .reachable_preds(hdr)
            .into_iter()
            .filter(|p| !lp.body.contains(p));
        let Some(pre_id) = outside_hdr_preds.next() else {
            continue;
        };
        if outside_hdr_preds.next().is_some() {
            continue;
        }
        if lp.body.iter().any(|&b| {
            b != hdr
                && cfg
                    .reachable_preds(b)
                    .into_iter()
                    .any(|p| !lp.body.contains(&p))
        }) {
            continue;
        }
        let Some(pre_bi) = func.blocks.iter().position(|b| b.id == pre_id) else {
            continue;
        };
        let pre_entry_ok = match func.blocks[pre_bi].term {
            Terminator::Goto(t) => t == hdr,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                (then_bb == hdr && !lp.body.contains(&else_bb))
                    || (else_bb == hdr && !lp.body.contains(&then_bb))
            }
            _ => false,
        };
        if !pre_entry_ok {
            continue;
        }
        let Some(latch_bi) = func.blocks.iter().position(|b| b.id == lp.latch) else {
            continue;
        };

        // Preheader must initialize `lslot` to `&STATIC_GLOBAL + base_offset`.
        let pre_ptr_val = func.blocks[pre_bi].insts.iter().rev().find_map(|inst| {
            matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == lslot)
                .then(|| match inst {
                    IrInst::StoreLocal { val, .. } => *val,
                    _ => unreachable!(),
                })
        });
        let Some((global, base_offset)) = pre_ptr_val.and_then(|v| static_addrs.get(&v).copied())
        else {
            continue;
        };

        // Check `lslot` stores across `lp.body`: only in `latch_bi`, exactly once, stepping by `elem_size >= 1`.
        let lslot_clean = lp.body.iter().all(|&bid| {
            bid == lp.latch
                || func
                    .blocks
                    .iter()
                    .find(|b| b.id == bid)
                    .is_some_and(|b| {
                        !b.insts
                            .iter()
                            .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == lslot))
                    })
        });
        if !lslot_clean {
            continue;
        }
        let latch_bb = &func.blocks[latch_bi];
        let lslot_stores: Vec<(usize, ValueId)> = latch_bb
            .insts
            .iter()
            .enumerate()
            .filter_map(|(ii, inst)| match inst {
                IrInst::StoreLocal { slot, val, .. } if *slot == lslot => Some((ii, *val)),
                _ => None,
            })
            .collect();
        if lslot_stores.len() != 1 {
            continue;
        }
        let (lslot_store_ii, lslot_step_v) = lslot_stores[0];
        let Some(step_k) = match_slot_step(latch_bb, lslot, lslot_store_ii, lslot_step_v) else {
            continue;
        };
        let Ok(elem_size) = u16::try_from(step_k) else {
            continue;
        };
        if elem_size == 0 {
            continue;
        }

        // Find a matching `iv_slot` initialized to `0` along `pre_id`'s single-pred chain and
        // stepped by `+1` in `latch_bi`.
        for (s_idx, local) in func.locals.iter().enumerate() {
            let iv_slot = s_idx as SlotId;
            if iv_slot == lslot
                || addr_escaped[s_idx]
                || is_signed_ty(&local.ty)
                || !matches!(program.type_size(&local.ty), 1 | 2)
            {
                continue;
            }
            let pre_iv_zero = {
                let mut found = None;
                let mut cur = pre_id;
                for _ in 0..3 {
                    if let Some(bb) = func.blocks.iter().find(|b| b.id == cur)
                        && let Some(is_zero) = bb.insts.iter().rev().find_map(|inst| {
                            matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                                .then(|| match inst {
                                    IrInst::StoreLocal { val, .. } => {
                                        const_ints.get(val) == Some(&0)
                                    }
                                    _ => unreachable!(),
                                })
                        })
                    {
                        found = Some(is_zero);
                        break;
                    }
                    let preds = cfg.reachable_preds(cur);
                    if preds.len() == 1 {
                        cur = preds[0];
                    } else {
                        break;
                    }
                }
                found
            };
            if pre_iv_zero != Some(true) {
                continue;
            }
            let iv_clean = lp.body.iter().all(|&bid| {
                bid == lp.latch
                    || func
                        .blocks
                        .iter()
                        .find(|b| b.id == bid)
                        .is_some_and(|b| {
                            !b.insts.iter().any(|i| {
                                matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                            })
                        })
            });
            if !iv_clean {
                continue;
            }
            let iv_stores: Vec<(usize, ValueId)> = latch_bb
                .insts
                .iter()
                .enumerate()
                .filter_map(|(ii, inst)| match inst {
                    IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => Some((ii, *val)),
                    _ => None,
                })
                .collect();
            if iv_stores.len() != 1 {
                continue;
            }
            let (iv_store_ii, iv_step_v) = iv_stores[0];
            if match_slot_step(latch_bb, iv_slot, iv_store_ii, iv_step_v) != Some(1) {
                continue;
            }
            let latch_call_limit_ii = lslot_store_ii.min(iv_store_ii);
            if latch_bb.insts[latch_call_limit_ii..].iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { .. } | IrInst::ExternCall { .. } | IrInst::CallIndirect { .. }
                )
            }) {
                continue;
            }

            let mut iv_vals: HashSet<ValueId> = HashSet::new();
            let mut call_cnt = 0usize;
            for &bi in cfg.rpo_indices() {
                let b = &func.blocks[bi];
                if !lp.body.contains(&b.id) {
                    continue;
                }
                let limit = if b.id == lp.latch {
                    latch_call_limit_ii
                } else {
                    b.insts.len()
                };
                for inst in &b.insts[..limit] {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                            iv_vals.insert(*dst);
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } if iv_vals.contains(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                            && matches!(program.type_size(from_ty), 1 | 2)
                            && matches!(program.type_size(to_ty), 1 | 2) =>
                        {
                            iv_vals.insert(*dst);
                        }
                        IrInst::Call { .. } => call_cnt += 1,
                        _ => {}
                    }
                }
            }
            let loop_bbs: HashSet<BlockId> = lp.body.iter().copied().collect();
            if best.as_ref().is_none_or(|(bc, _)| call_cnt > *bc) {
                best = Some((
                    call_cnt,
                    IxLoopLockstep {
                        global,
                        base_offset,
                        elem_size,
                        iv_slot,
                        iv_vals,
                        loop_bbs,
                        latch_bb: lp.latch,
                        latch_call_limit_ii,
                    },
                ));
            }
        }
    }
    best.map(|(_, ls)| ls)
}

#[allow(clippy::too_many_arguments)]
fn call_site_matches_callee_ix(
    caller: &IrFunction,
    caller_fa: &FnAnalysis,
    caller_cfg: Option<&aun_ir::cfg::Cfg>,
    bb_idx: usize,
    bb_id: BlockId,
    inst_idx: usize,
    args: &[ValueId],
    callee_ise: &IxStaticElem,
    callee_hp: SlotId,
) -> bool {
    let Some(&arg_v) = args.get(callee_hp as usize) else {
        return false;
    };
    if let Some(ref reg) = caller_fa.ix_inner_region
        && !reg.use_iy
    {
        if let IxInnerKind::LocalSlot { init_inst_idx } = reg.kind
            && reg.pre_bb_idx == bb_idx
            && inst_idx >= init_inst_idx
        {
            return false;
        }
        // Inside `inner_bbs`, allow fast calls only when outer IX is spilled to scratch
        // (and note `Analyze` sets `spill_outer_ix = true` whenever any call inside `inner_bbs` matches!).
    }
    if let Some(c_ise) = caller_fa.ix_static_elem.as_ref()
        && c_ise.global == callee_ise.global
        && c_ise.base_offset == callee_ise.base_offset
        && c_ise.elem_size == callee_ise.elem_size
    {
        if c_ise.hoist_param.is_some() && c_ise.hoist_param_vals.contains(&arg_v) {
            return true;
        }
        if let (Some((iv_slot, def_bb)), Some(def_ii), Some(cfg)) =
            (c_ise.hoist_local, c_ise.hoist_local_inst_idx, caller_cfg)
            && c_ise.hoist_local_vals.contains(&arg_v)
            && cfg.dominates(def_bb, bb_id)
            && (bb_id != def_bb || inst_idx > def_ii)
        {
            let clobbers = |i: &IrInst| {
                matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot || caller_fa.ix_local_slot == Some(*slot))
                    || matches!(i, IrInst::IndexAddr { dst, .. } if c_ise.index_vals.contains(dst))
            };
            if bb_id == def_bb {
                if !caller.blocks[bb_idx].insts[(def_ii + 1)..inst_idx]
                    .iter()
                    .any(clobbers)
                {
                    return true;
                }
            } else if let Some(def_bi) = caller.blocks.iter().position(|b| b.id == def_bb)
                && !caller.blocks[def_bi].insts[(def_ii + 1)..]
                    .iter()
                    .any(clobbers)
                && !caller.blocks[bb_idx].insts[..inst_idx].iter().any(clobbers)
            {
                let mut visited: HashSet<BlockId> = HashSet::new();
                let mut stack: Vec<BlockId> = Vec::new();
                for p in cfg.reachable_preds(bb_id) {
                    if p != def_bb && visited.insert(p) {
                        stack.push(p);
                    }
                }
                let mut ok = true;
                while let Some(cur) = stack.pop() {
                    if let Some(c_bb) = caller.blocks.iter().find(|b| b.id == cur)
                        && c_bb.insts.iter().any(clobbers)
                    {
                        ok = false;
                        break;
                    }
                    for p in cfg.reachable_preds(cur) {
                        if p != def_bb && visited.insert(p) {
                            stack.push(p);
                        }
                    }
                }
                if ok {
                    return true;
                }
            }
        }
    }
    if let Some(ref ls) = caller_fa.ix_loop_lockstep
        && ls.global == callee_ise.global
        && ls.base_offset == callee_ise.base_offset
        && ls.elem_size == callee_ise.elem_size
        && ls.loop_bbs.contains(&bb_id)
        && (bb_id != ls.latch_bb || inst_idx < ls.latch_call_limit_ii)
        && ls.iv_vals.contains(&arg_v)
    {
        return true;
    }
    false
}

fn is_hoist_param_dead_in_body(
    func: &IrFunction,
    hp: SlotId,
    index_vals: &BTreeSet<ValueId>,
) -> bool {
    static EMPTY_FAST: std::sync::LazyLock<HashSet<(usize, usize)>> =
        std::sync::LazyLock::new(HashSet::new);
    is_hoist_param_dead_in_body_with_calls(func, hp, index_vals, 0, &EMPTY_FAST, &[])
}

fn is_hoist_param_dead_in_body_with_calls(
    func: &IrFunction,
    hp: SlotId,
    index_vals: &BTreeSet<ValueId>,
    caller_len: u16,
    fast_calls: &HashSet<(usize, usize)>,
    fns: &[FnAnalysis],
) -> bool {
    let mut load_vals: Vec<ValueId> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } if *slot == hp => return false,
                IrInst::LoadLocal { dst, slot, .. } if *slot == hp => {
                    load_vals.push(*dst);
                }
                _ => {}
            }
        }
    }
    if load_vals.is_empty() {
        return true;
    }
    let is_dead_call = |bi: usize, ii: usize, cid: u32, args: &[ValueId], v: ValueId| -> bool {
        if !fast_calls.contains(&(bi, ii)) {
            return false;
        }
        let Some(c_fa) = fns.get(cid as usize) else {
            return false;
        };
        let Some(c_ise) = c_fa.ix_static_elem.as_ref() else {
            return false;
        };
        if !c_fa.has_ix_static_fast_entry
            || !c_ise.hoist_param_dead_in_body
            || !(c_ise.len == 0 || caller_len > 0)
        {
            return false;
        }
        let Some(k_hp) = c_ise.hoist_param else {
            return false;
        };
        args.get(k_hp as usize) == Some(&v)
            && args
                .iter()
                .enumerate()
                .all(|(j, &av)| j == k_hp as usize || av != v)
    };
    let is_dead_direct_use = |bi: usize, ii: usize, inst: &IrInst, v: ValueId| -> bool {
        match inst {
            IrInst::IndexAddr { dst, index, .. }
                if index_vals.contains(dst) && *index == v =>
            {
                true
            }
            IrInst::Call { func: cid, args, .. } => is_dead_call(bi, ii, *cid, args, v),
            _ => false,
        }
    };
    let only_used_by_promoted_or_dead_call = |v: ValueId| -> bool {
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if !inst.uses_val(v) {
                    continue;
                }
                match inst {
                    IrInst::Cast { dst, val, .. } if *val == v => {
                        for (bi2, bb2) in func.blocks.iter().enumerate() {
                            for (ii2, inst2) in bb2.insts.iter().enumerate() {
                                if inst2.uses_val(*dst)
                                    && !is_dead_direct_use(bi2, ii2, inst2, *dst)
                                {
                                    return false;
                                }
                            }
                            if matches!(
                                bb2.term,
                                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. }
                                    if tv == *dst
                            ) {
                                return false;
                            }
                        }
                    }
                    _ if is_dead_direct_use(bi, ii, inst, v) => {}
                    _ => return false,
                }
            }
            if matches!(
                bb.term,
                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == v
            ) {
                return false;
            }
        }
        true
    };
    load_vals
        .into_iter()
        .all(only_used_by_promoted_or_dead_call)
}

/// Selects the hottest eligible 1-byte non-escaping local slot in `func` to live permanently
/// in Z80 register `C` (0 bytes of Uchiguri RAM, 1-byte loads/stores/ALU).
fn collect_val_sizes(program: &IrProgram, func: &IrFunction) -> HashMap<ValueId, u16> {
    let mut sizes = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::BcdByte { dst, .. } => { sizes.insert(*dst, 2); }
                IrInst::ConstInt { dst, ty, .. } => {
                    sizes.insert(*dst, program.type_size(ty));
                }
                IrInst::ConstBool { dst, .. } | IrInst::StateTag { dst, .. } | IrInst::BcdShiftByte { dst, .. } | IrInst::BcdChain { dst, .. } | IrInst::BcdCompare { dst, .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::BcdChainConst { dst: Some(dst), .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::BinOp { dst, op, ty, .. } => {
                    let sz = match op {
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge => 1,
                        _ => program.type_size(ty),
                    };
                    sizes.insert(*dst, sz);
                }
                IrInst::UnOp { dst, ty, .. } => {
                    sizes.insert(*dst, program.type_size(ty));
                }
                IrInst::Cast { dst, to_ty, .. }
                | IrInst::MakeSlice { dst, ty: to_ty, .. } => {
                    sizes.insert(*dst, program.type_size(to_ty));
                }
                IrInst::FixedInt { dst, base, .. } => {
                    sizes.insert(*dst, base.byte_size());
                }
                IrInst::LoadLocal { dst, ty, .. }
                | IrInst::LoadPtr { dst, ty, .. }
                | IrInst::Phi { dst, ty, .. } => {
                    sizes.insert(*dst, program.type_size(ty));
                }
                IrInst::AddrLocal { dst, .. }
                | IrInst::AddrGlobal { dst, .. }
                | IrInst::AddrFn { dst, .. }
                | IrInst::FieldAddr { dst, .. }
                | IrInst::IndexAddr { dst, .. }
                | IrInst::SlicePtr { dst, .. }
                | IrInst::SliceLen { dst, .. }
                | IrInst::PoolElemAddr { dst, .. } => {
                    sizes.insert(*dst, 2);
                }
                IrInst::PoolAlloc { dst, .. }
                | IrInst::PortIn { dst, .. }
                | IrInst::QueuePush { dst, .. }
                | IrInst::QueuePop { dst, .. }
                | IrInst::QueueIsEmpty { dst, .. }
                | IrInst::QueueLen { dst, .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::Call {
                    dst: Some(d),
                    func: callee_id,
                    ..
                } => {
                    let sz = program
                        .functions
                        .get(*callee_id as usize)
                        .map(|f| program.type_size(&f.ret_ty))
                        .unwrap_or(2);
                    sizes.insert(*d, sz);
                }
                IrInst::ExternCall {
                    dst: Some(d),
                    extern_fn,
                    ..
                } => {
                    let sz = program
                        .externs
                        .get(*extern_fn as usize)
                        .and_then(|e| e.ret.as_ref())
                        .map(|(ty, _)| program.type_size(ty))
                        .unwrap_or(2);
                    sizes.insert(*d, sz);
                }
                IrInst::CallIndirect {
                    dst: Some(d),
                    sig: Some(sig_id),
                    ..
                } => {
                    let sz = program
                        .fn_ptr_sigs
                        .get(*sig_id as usize)
                        .and_then(|s| s.ret.as_ref())
                        .map(|(ty, _)| program.type_size(ty))
                        .unwrap_or(2);
                    sizes.insert(*d, sz);
                }
                _ => {}
            }
        }
    }
    sizes
}

/// Detects pure leaf `fn(v: i16) -> i16 { if v < 0 { 0 -% v } else { v } }` (or `v >= 0`)
/// so codegen can emit a 10-byte `HL`-only body without clobbering `BC`/`DE` (#198).
fn detect_abs_i16_leaf(func: &IrFunction) -> bool {
    if func.is_test
        || func.interrupt_source.is_some()
        || func.param_count != 1
        || func.locals.is_empty()
        || func.locals[0].ty != IrType::Int(IntType::I16)
        || func.ret_ty != IrType::Int(IntType::I16)
        || !(3..=4).contains(&func.blocks.len())
    {
        return false;
    }
    let bb_map: HashMap<BlockId, &BasicBlock> = func.blocks.iter().map(|b| (b.id, b)).collect();
    let entry = &func.blocks[0];
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = entry.term
    else {
        return false;
    };
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut param0_vals: HashSet<ValueId> = HashSet::new();
    let mut cmp_op: Option<IrBinOp> = None;
    for inst in &entry.insts {
        match inst {
            IrInst::ConstInt { dst, val, .. } => {
                consts.insert(*dst, *val);
            }
            IrInst::LoadLocal { dst, slot: 0, .. } => {
                param0_vals.insert(*dst);
            }
            IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::Lt | IrBinOp::Ge),
                ty: IrType::Int(IntType::I16),
                lhs,
                rhs,
                ..
            } if *dst == cond && param0_vals.contains(lhs) && consts.get(rhs) == Some(&0) => {
                cmp_op = Some(*op);
            }
            _ => return false,
        }
    }
    let Some(op) = cmp_op else {
        return false;
    };
    let (neg_id, pos_id) = match op {
        IrBinOp::Lt => (then_bb, else_bb),
        IrBinOp::Ge => (else_bb, then_bb),
        _ => return false,
    };
    let (Some(&neg_bb), Some(&pos_bb)) = (bb_map.get(&neg_id), bb_map.get(&pos_id)) else {
        return false;
    };

    // Helper: check a block evaluates either `v` (`expect_neg == false`) or `0 -% v` (`expect_neg == true`),
    // returning `Some(None)` if it returns directly, or `Some(Some((ret_slot, join_id)))` if it stores and jumps.
    let check_arm = |bb: &BasicBlock, expect_neg: bool| -> Option<Option<(SlotId, BlockId)>> {
        let mut lconsts = consts.clone();
        let mut lp0 = param0_vals.clone();
        let mut neg_vals: HashSet<ValueId> = HashSet::new();
        let mut stored: Option<(SlotId, ValueId)> = None;
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    lconsts.insert(*dst, *val);
                }
                IrInst::LoadLocal { dst, slot: 0, .. } => {
                    lp0.insert(*dst);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I16),
                    lhs,
                    rhs,
                    ..
                } if expect_neg && lconsts.get(lhs) == Some(&0) && lp0.contains(rhs) => {
                    neg_vals.insert(*dst);
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I16),
                    val,
                    ..
                } if expect_neg && lp0.contains(val) => {
                    neg_vals.insert(*dst);
                }
                IrInst::StoreLocal { slot, val, .. } if *slot != 0 && stored.is_none() => {
                    stored = Some((*slot, *val));
                }
                _ => return None,
            }
        }
        let is_expected = |v: ValueId| {
            if expect_neg {
                neg_vals.contains(&v)
            } else {
                lp0.contains(&v)
            }
        };
        match (stored, &bb.term) {
            (None, &Terminator::Return(Some(v))) if is_expected(v) => Some(None),
            (Some((s, v)), &Terminator::Goto(join)) if is_expected(v) => Some(Some((s, join))),
            _ => None,
        }
    };

    let (Some(neg_res), Some(pos_res)) = (check_arm(neg_bb, true), check_arm(pos_bb, false)) else {
        return false;
    };
    match (neg_res, pos_res) {
        (None, None) => func.blocks.len() == 3,
        (Some((s1, j1)), Some((s2, j2))) if s1 == s2 && j1 == j2 && func.blocks.len() == 4 => {
            let Some(&join_bb) = bb_map.get(&j1) else {
                return false;
            };
            matches!(
                (join_bb.insts.as_slice(), &join_bb.term),
                ([IrInst::LoadLocal { dst, slot, .. }], &Terminator::Return(Some(rv)))
                    if *slot == s1 && *dst == rv
            )
        }
        _ => false,
    }
}

fn collect_fused_cmp_dsts(func: &IrFunction) -> BTreeSet<ValueId> {
    let mut fused_cmp_dsts = BTreeSet::new();
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if let Terminator::Branch { cond, .. } = bb.term
            && let Some(IrInst::BinOp { dst, op, .. }) = bb.insts.last()
            && *dst == cond
            && matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            )
            && !is_val_used_outside_term(func, cond, bb_idx)
        {
            fused_cmp_dsts.insert(*dst);
        }
    }
    fused_cmp_dsts
}

/// Identifies single-use 1B/2B instruction results whose sole use is a same-block `StoreLocal`
/// into a register-allocated slot (`B`/`C`/`BC`), when no intervening instruction reads/writes
/// that slot, uses an aliased value from that slot, or clobbers the target register.
fn collect_direct_reg_dsts(
    program: &IrProgram,
    func: &IrFunction,
    reg_alloc: &FnRegAlloc,
) -> HashMap<ValueId, RegLoc> {
    let mut out = HashMap::new();
    for bb in &func.blocks {
        let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
        let mut load_slot_of: HashMap<ValueId, SlotId> = HashMap::new();
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    load_slot_of.insert(*dst, *slot);
                }
                _ => {}
            }
        }
        for (def_ii, inst) in bb.insts.iter().enumerate() {
            let Some(d) = inst.dst() else {
                continue;
            };
            let eligible_sz = match inst {
                IrInst::BinOp { op, ty, .. } => {
                    if matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    ) {
                        Some(1)
                    } else {
                        Some(program.type_size(ty))
                    }
                }
                IrInst::UnOp { ty, .. } => Some(program.type_size(ty)),
                IrInst::Cast { to_ty, .. } => Some(program.type_size(to_ty)),
                IrInst::LoadPtr { ty, volatile: false, .. } => Some(program.type_size(ty)),
                IrInst::PortIn { .. } => Some(1),
                IrInst::Call { func: cid, .. } => program
                    .functions
                    .get(*cid as usize)
                    .map(|f| program.type_size(&f.ret_ty)),
                _ => None,
            };
            let Some(sz) = eligible_sz.filter(|&s| s == 1 || s == 2) else {
                continue;
            };
            if count_val_uses(func, d) != 1 {
                continue;
            }
            let Some((store_ii, slot, reg)) =
                bb.insts.iter().enumerate().skip(def_ii + 1).find_map(|(j, u)| {
                    if let IrInst::StoreLocal { slot, val, .. } = u
                        && *val == d
                        && let Some(reg) = reg_alloc.slot_reg(*slot)
                        && reg.byte_size() == sz
                    {
                        Some((j, *slot, reg))
                    } else {
                        None
                    }
                })
            else {
                continue;
            };
            // Ensure `reg` and `slot` (including any aliased `LoadLocal(slot)` value) are untouched
            // between `def_ii + 1` and `store_ii`.
            let safe = bb.insts[def_ii + 1..store_ii].iter().all(|mid| {
                if let IrInst::LoadLocal { slot: s, .. } | IrInst::StoreLocal { slot: s, .. } = mid
                    && (*s == slot
                        || reg_alloc
                            .slot_reg(*s)
                            .is_some_and(|r| r.mask().intersects(reg.mask())))
                {
                    return false;
                }
                let mut uses_slot_val = false;
                mid.for_each_use(|uv| {
                    if let Some(&ls) = load_slot_of.get(&uv)
                        && (ls == slot
                            || reg_alloc
                                .slot_reg(ls)
                                .is_some_and(|r| r.mask().intersects(reg.mask())))
                    {
                        uses_slot_val = true;
                    }
                });
                if uses_slot_val {
                    return false;
                }
                if regalloc::inst_internal_clobber_mask(program, mid, &const_ints)
                    .intersects(reg.mask())
                {
                    return false;
                }
                !matches!(
                    mid,
                    IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::InlineAsm { .. }
                )
            });
            if safe {
                out.insert(d, reg);
            }
        }
    }
    out
}

/// Detects canonical walking-pointer byte-copy loops produced by `loop_opt::osr_byte_copy_loops`
/// so Z80 codegen keeps `src` in `HL`, `dst` in `DE`, `cnt` in `B`/`BC`, and `ch` in `A`.
fn detect_byte_copy_loops(program: &IrProgram, func: &IrFunction) -> Vec<ByteCopyLoop> {
    if func.blocks.is_empty() {
        return Vec::new();
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let escaped = func.escaped_locals();
    let bb_map: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }
    let mut out = Vec::new();
    let mut seen_hdrs: HashSet<BlockId> = HashSet::new();

    for lp in cfg.natural_loops() {
        if !seen_hdrs.insert(lp.header) {
            continue;
        }
        if lp.body.len() > 2 || !lp.body.contains(&lp.header) || !lp.body.contains(&lp.latch) {
            continue;
        }
        let hdr_bb = lp.header;
        let step_bb = lp.latch;
        if lp.body.len() == 2 && hdr_bb == step_bb {
            continue;
        }
        let Some(&hdr_idx) = bb_map.get(&hdr_bb) else {
            continue;
        };
        let Some(&step_idx) = bb_map.get(&step_bb) else {
            continue;
        };

        let outside_preds: Vec<BlockId> = cfg
            .preds(hdr_bb)
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if outside_preds.is_empty()
            || !outside_preds.iter().all(|p| {
                bb_map
                    .get(p)
                    .is_some_and(|&pi| matches!(func.blocks[pi].term, Terminator::Goto(t) if t == hdr_bb))
            })
        {
            continue;
        }

        // Match `hdr_bb`:
        //   p_src = LoadLocal(src_slot)
        //   ch = LoadPtr(p_src, u8/i8/bool, volatile=false)
        //   [optional sentinel check + Branch(..., step_bb / exit_sentinel_bb)]
        let hdr_insts = &func.blocks[hdr_idx].insts;
        if hdr_insts.len() < 2 {
            continue;
        }
        let (
            IrInst::LoadLocal {
                dst: p_src,
                slot: src_slot,
                ..
            },
            IrInst::LoadPtr {
                dst: ch_val,
                addr: load_addr,
                ty: load_ty,
                volatile: false,
            },
        ) = (&hdr_insts[0], &hdr_insts[1])
        else {
            continue;
        };
        let src_slot = *src_slot;
        let ch_val = *ch_val;
        if *load_addr != *p_src || program.type_size(load_ty) != 1 {
            continue;
        }

        let (sentinel, exit_sentinel_bb, step_start_idx) = if hdr_bb != step_bb {
            if cfg.preds(step_bb) != [hdr_bb] {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = func.blocks[hdr_idx].term
            else {
                continue;
            };
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs,
                rhs,
                ..
            }) = hdr_insts.last()
            else {
                continue;
            };
            if *cmp_dst != cond || program.type_size(cmp_ty) != 1 || *cmp_ty == IrType::Bool {
                continue;
            }
            // Allow only optional ConstInt between LoadPtr and BinOp
            if !hdr_insts[2..hdr_insts.len() - 1]
                .iter()
                .all(|i| matches!(i, IrInst::ConstInt { .. }))
            {
                continue;
            }
            let sval = if *lhs == ch_val {
                const_ints.get(rhs).copied()
            } else if *rhs == ch_val {
                const_ints.get(lhs).copied()
            } else {
                None
            };
            let Some(sval) = sval.filter(|&v| (0..=255).contains(&v)) else {
                continue;
            };
            let (exit_s, exit_on_eq) = if then_bb == step_bb && !lp.body.contains(&else_bb) {
                (else_bb, *cmp_op == IrBinOp::Ne)
            } else if else_bb == step_bb && !lp.body.contains(&then_bb) {
                (then_bb, *cmp_op == IrBinOp::Eq)
            } else {
                continue;
            };
            (Some((sval as u8, exit_on_eq)), Some(exit_s), 0usize)
        } else {
            (None, None, 2usize)
        };

        // Match `step_bb[step_start_idx..]`:
        //   LoadLocal(p_dst, dst_slot)
        //   StorePtr(p_dst, ch_val, 1B, volatile=false)
        //   LoadLocal(s1, src_slot); ConstInt(1); Add; StoreLocal(src_slot)
        //   LoadLocal(d1, dst_slot); ConstInt(1); Add; StoreLocal(dst_slot)
        //   LoadLocal(c1, cnt_slot); ConstInt(1); Sub; StoreLocal(cnt_slot); ConstInt(0); Ne
        //   Branch(nz, hdr_bb, exit_bound_bb)
        let step_insts = &func.blocks[step_idx].insts[step_start_idx..];
        if step_insts.len() != 16 {
            continue;
        }
        let Terminator::Branch {
            cond: step_cond,
            then_bb: step_then,
            else_bb: exit_bound_bb,
        } = func.blocks[step_idx].term
        else {
            continue;
        };
        if step_then != hdr_bb || lp.body.contains(&exit_bound_bb) {
            continue;
        }
        let (
            IrInst::LoadLocal {
                dst: p_dst,
                slot: dst_slot,
                ..
            },
            IrInst::StorePtr {
                addr: st_addr,
                val: st_val,
                ty: st_ty,
                volatile: false,
            },
        ) = (&step_insts[0], &step_insts[1])
        else {
            continue;
        };
        let dst_slot = *dst_slot;
        if *st_addr != *p_dst || *st_val != ch_val || program.type_size(st_ty) != 1 {
            continue;
        }

        let check_inc1 = |insts: &[IrInst], expected_slot: SlotId| -> bool {
            let [
                IrInst::LoadLocal { dst: l, slot: s1, .. },
                IrInst::ConstInt { dst: o, val: 1, .. },
                IrInst::BinOp {
                    dst: a,
                    op: IrBinOp::Add,
                    lhs,
                    rhs,
                    ..
                },
                IrInst::StoreLocal { slot: s2, val: sv, .. },
            ] = insts
            else {
                return false;
            };
            *s1 == expected_slot
                && *s2 == expected_slot
                && *sv == *a
                && ((*lhs == *l && *rhs == *o) || (*lhs == *o && *rhs == *l))
        };
        if !check_inc1(&step_insts[2..6], src_slot) || !check_inc1(&step_insts[6..10], dst_slot) {
            continue;
        }

        let [
            IrInst::LoadLocal {
                dst: c_cur,
                slot: cnt_slot,
                ty: cnt_ty,
            },
            IrInst::ConstInt { dst: c_one, val: 1, .. },
            IrInst::BinOp {
                dst: c_dec,
                op: IrBinOp::Sub,
                lhs: sub_l,
                rhs: sub_r,
                ..
            },
            IrInst::StoreLocal {
                slot: cnt_s2,
                val: cnt_sv,
                ..
            },
            IrInst::ConstInt { dst: c_zero, val: 0, .. },
            IrInst::BinOp {
                dst: c_nz,
                op: IrBinOp::Ne,
                lhs: ne_l,
                rhs: ne_r,
                ..
            },
        ] = &step_insts[10..16]
        else {
            continue;
        };
        let cnt_slot = *cnt_slot;
        let cnt_sz = program.type_size(cnt_ty);
        if *cnt_s2 != cnt_slot
            || *cnt_sv != *c_dec
            || *sub_l != *c_cur
            || *sub_r != *c_one
            || *c_nz != step_cond
            || !((*ne_l == *c_dec && *ne_r == *c_zero) || (*ne_l == *c_zero && *ne_r == *c_dec))
            || !matches!(cnt_sz, 1 | 2)
        {
            continue;
        }
        if src_slot == dst_slot || src_slot == cnt_slot || dst_slot == cnt_slot {
            continue;
        }
        if [src_slot, dst_slot, cnt_slot].iter().any(|&s| {
            (s as usize) < func.param_count
                || (s as usize) >= escaped.len()
                || escaped[s as usize]
        }) {
            continue;
        }
        if program.type_size(&func.locals[src_slot as usize].ty) != 2
            || program.type_size(&func.locals[dst_slot as usize].ty) != 2
        {
            continue;
        }

        // Verify `src_slot` and `cnt_slot` are never read outside `lp.body`,
        // and no value defined in `lp.body` is used outside `lp.body`.
        let mut outside_reads_src_or_cnt = false;
        let mut dst_live_out = false;
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        for &bid in &lp.body {
            for inst in &func.blocks[bb_map[&bid]].insts {
                if let Some(d) = inst.dst() {
                    body_defs.insert(d);
                }
            }
        }
        for bb in &func.blocks {
            if lp.body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } if *slot == src_slot || *slot == cnt_slot => {
                        outside_reads_src_or_cnt = true;
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == dst_slot => {
                        dst_live_out = true;
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    if body_defs.contains(&v) {
                        outside_reads_src_or_cnt = true;
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && body_defs.contains(&v)
            {
                outside_reads_src_or_cnt = true;
            }
        }
        if outside_reads_src_or_cnt {
            continue;
        }

        let dst_name = &func.locals[dst_slot as usize].name;
        let is_u8_cnt = cnt_sz == 1;
        let inc_e_fixed = is_u8_cnt && dst_name.starts_with("__bcl_dst256_fixed_");
        let inc_e_ram_global = is_u8_cnt && dst_name.starts_with("__bcl_dst256_global_");

        out.push(ByteCopyLoop {
            hdr_bb,
            step_bb,
            src_slot,
            dst_slot,
            cnt_slot,
            is_u8_cnt,
            sentinel,
            exit_sentinel_bb,
            exit_bound_bb,
            dst_live_out,
            inc_e_fixed,
            inc_e_ram_global,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locally_indexed_element_keeps_ix_across_inlined_alias() {
        for index_ty in ["u8", "u16"] {
            let src = format!(
                r#"
                struct Item {{ a: u16, b: u16, c: u16, d: u16 }}
                static mut ITEMS: [Item; 3];
                fn read(p: &Item) -> u16 {{ p.a +% p.b +% p.c +% p.d }}
                pub fn main(input: {index_ty}) -> u16 {{
                    let index: {index_ty} = input +% 1{index_ty};
                    let first: u16 = ITEMS[index].a;
                    let middle: u16 = read(&ITEMS[index]);
                    first +% middle +% ITEMS[index].d
                }}
            "#
            );
            let mut program = aun_front::compile_str(0, &src).unwrap();
            aun_ir::opt::optimize_program(&mut program);
            crate::loop_opt::optimize_z80_program(&mut program, true);
            let analysis = ProgramAnalysis::analyze(&program);
            let i = program
                .functions
                .iter()
                .position(|f| f.name == "main")
                .unwrap();
            let facts = &analysis.fns[i];
            let elem = facts
                .ix_static_elem
                .as_ref()
                .expect("keep element IX lifetime");
            assert!(elem.hoist_param.is_none(), "index is computed locally");
            assert!(
                !elem.alias_slots.is_empty(),
                "inlined reference shares element IX"
            );
            assert!(
                facts.ix_local_slot.is_none(),
                "alias must not displace its element"
            );
        }
    }

    #[test]
    fn ix_param_promotes_through_ssa_alias_slots() {
        let src = std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/suite/mdxnt_drv.aun"),
        )
        .unwrap();
        let mut prog = aun_front::compile_str(0, &src).unwrap();
        aun_ir::opt::optimize_program(&mut prog);
        crate::loop_opt::optimize_z80_program(&mut prog, true);
        let an = ProgramAnalysis::analyze(&prog);
        let idx = prog
            .functions
            .iter()
            .position(|f| f.name == "step_ssg_env")
            .unwrap();
        let fa = &an.fns[idx];
        assert_eq!(fa.ix_param_slot, Some(0));
        assert!(fa.ix_in_reg);
        assert!(!fa.save_ix);
        assert!(!fa.ix_param_alias_slots.is_empty());
    }

    #[test]
    fn iy_bb_ptr_promotes_fm_load_voice_and_skips_ix_only_fns() {
        let src = std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/suite/mdxnt_drv.aun"),
        )
        .unwrap();
        let mut prog = aun_front::compile_str(0, &src).unwrap();
        aun_ir::opt::optimize_program(&mut prog);
        crate::loop_opt::optimize_z80_program(&mut prog, true);
        let an = ProgramAnalysis::analyze(&prog);
        let fm_idx = prog
            .functions
            .iter()
            .position(|f| f.name == "fm_load_voice")
            .unwrap();
        assert_eq!(an.fns[fm_idx].ix_param_slot, Some(1));
        assert!(an.fns[fm_idx].ix_in_reg);
        assert!(!an.fns[fm_idx].iy_bb_ptrs.is_empty());
        let act_idx = prog
            .functions
            .iter()
            .position(|f| f.name == "fm_apply_carrier_tl")
            .unwrap();
        assert_eq!(an.fns[act_idx].ix_param_slot, Some(1));
        assert!(an.fns[act_idx].ix_in_reg);
        let step_idx = prog
            .functions
            .iter()
            .position(|f| f.name == "step_channel")
            .unwrap();
        assert!(an.fns[step_idx].iy_bb_ptrs.is_empty());
    }

    #[test]
    fn target_reserved_regs_iy_disables_iy_promotion() {
        let src = r#"
            target no_iy : z80 {
                space MainRam @ 0x0100..0x7FFF;
                reserved_regs(IY);
                allow_regs(AF', BC', DE', HL');
            }
            struct Pair { a: u8, b: u8, c: u8, d: u8 }
            pub fn sum_two(p: &Pair, q: &Pair) -> u8 {
                let mut s: u8 = p.a +% p.b +% p.c +% p.d;
                s = s +% q.a +% q.b +% q.c +% q.d;
                s
            }
        "#;
        let mut prog = aun_front::compile_str(0, src).unwrap();
        assert_eq!(
            prog.target.as_ref().unwrap().allow_regs,
            vec!["AF'", "BC'", "DE'", "HL'"]
        );
        assert_eq!(prog.target.as_ref().unwrap().reserved_regs, vec!["IY"]);
        aun_ir::opt::optimize_program(&mut prog);
        let an = ProgramAnalysis::analyze(&prog);
        let idx = prog.functions.iter().position(|f| f.name == "sum_two").unwrap();
        assert!(an.fns[idx].iy_bb_ptrs.is_empty());
        assert!(an.fns[idx].iy_stepped_slot.is_none());

        let conflict = r#"
            target bad : z80 {
                space MainRam @ 0x0100..0x7FFF;
                reserved_regs(IY);
                allow_regs(iy);
            }
            pub fn main() {}
        "#;
        assert!(aun_front::compile_str(0, conflict).is_err());
    }
}
