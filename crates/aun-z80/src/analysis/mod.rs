//! Single-source-of-truth Z80 whole-program and per-function static analyses.
//!
//! Computed once per compilation unit after Layer 2 (`aun-ir::opt`) and shared across
//! *Uchiguri* static RAM allocation, Z80 codegen, and peephole/SDASZ80 emission.

mod byte_copy;
pub(crate) use byte_copy::detect_byte_copy_loops;
mod globals;
mod ix;
mod iy;
mod remat_info;

#[cfg(test)]
mod tests;

pub(crate) use byte_copy::*;
pub(crate) use globals::*;
use ix::*;
use iy::*;
pub(crate) use remat_info::*;

use crate::regalloc::{self, FnRegAlloc, RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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
    /// Additional non-overlapping local pointer slots (e.g. in disjoint loops) reusing `IX` (#250).
    pub ix_extra_local_slots: Vec<SlotId>,
    /// Non-escaping local slots that solely alias `IX + disp` for `ix_local_slot` /
    /// `ix_extra_local_slots` (e.g. parameter slots of inlined `&T` helpers, #593).
    pub ix_local_alias_slots: HashMap<SlotId, i8>,
    /// `(val, disp)` entries from `ix_local_slot` that remain valid at entry to each block
    /// (no `StoreLocal(ix_local_slot)` on any path from def to block entry, #186).
    pub ix_local_entry_addrs: HashMap<BlockId, Vec<(ValueId, i8)>>,
    pub ix_static_elem: Option<IxStaticElem>,
    /// Fixed static RAM global base `(global_id, base_offset)` promoted to `IX` for 1-byte
    /// `(ix + d)` accesses when `IX` is otherwise unused (#960).
    pub ix_static_base: Option<(u32, u16)>,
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
    /// Second read-only `&T`/`&mut T` parameter promoted to `IY` across the function (#547).
    pub iy_param_slot: Option<SlotId>,
    /// Non-escaping local slots that solely alias `IY + disp` for `iy_param_slot` (#547).
    pub iy_param_alias_slots: HashMap<SlotId, i8>,
    /// Function-wide multi-block local pointer slot promoted to `IY` (`(slot, index_val)`).
    pub iy_local_slot: Option<(SlotId, ValueId)>,
    /// Multi-store loop-carried 2-byte local pointer (e.g. OSR stride pointer) promoted to `IY`
    /// across the whole function when `IX` is already occupied (#124).
    pub iy_stepped_slot: Option<SlotId>,
    /// Additional disjoint stepped local pointer slots reusing `IY` in separate loops (#251).
    pub iy_extra_stepped_slots: Vec<SlotId>,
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
    /// Spilled SSA values defined by a scalar `LoadPtr` from a non-volatile constant-offset
    /// global `(global_id, byte_offset)` rematerialized directly at each use (#458).
    pub remat_global_vals: HashMap<ValueId, (u32, u16)>,
    /// `LoadPtr` destination values elided because their uses are rematerialized directly
    /// from a global address (#148, #458).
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
    /// Returns the primary parameter or local slot promoted to `IX`, if any.
    pub fn ix_slot(&self) -> Option<SlotId> {
        self.ix_param_slot.or(self.ix_local_slot)
    }

    /// Returns `true` when `slot` is any local pointer slot promoted to `IX` (primary or extra).
    pub fn is_ix_local_slot(&self, slot: SlotId) -> bool {
        self.ix_local_slot == Some(slot) || self.ix_extra_local_slots.contains(&slot)
    }

    /// Returns `true` when `slot` is promoted to `IX` (parameter, primary local, or extra local).
    pub fn is_ix_slot(&self, slot: SlotId) -> bool {
        self.ix_param_slot == Some(slot) || self.is_ix_local_slot(slot)
    }

    /// Iterates over all local pointer slots promoted to `IX` (primary followed by extras).
    pub fn ix_local_slots(&self) -> impl Iterator<Item = SlotId> + '_ {
        self.ix_local_slot
            .into_iter()
            .chain(self.ix_extra_local_slots.iter().copied())
    }

    /// Returns `true` when this function uses `IX` (parameter, local, or static element pointer).
    pub fn uses_ix(&self) -> bool {
        self.ix_param_slot.is_some()
            || self.ix_local_slot.is_some()
            || self.ix_static_elem.is_some()
            || self.ix_static_base.is_some()
    }

    /// Returns the `IX + disp` displacement if `slot` aliases the active `IX` pointer (outer or inner).
    pub fn ix_alias_slot_disp(&self, slot: SlotId) -> Option<i8> {
        self.ix_param_alias_slots
            .get(&slot)
            .copied()
            .or_else(|| self.ix_local_alias_slots.get(&slot).copied())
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

    /// Returns all local/parameter slots promoted to `IX` (primary slot plus outer/inner alias
    /// slots) so Z80 register allocation never phantom-allocates them to `BC`/`DE` (#233).
    pub fn ix_excluded_slots(&self) -> HashSet<SlotId> {
        let mut s = HashSet::new();
        if let Some(slot) = self.ix_slot() {
            s.insert(slot);
        }
        s.extend(self.ix_extra_local_slots.iter().copied());
        s.extend(self.ix_param_alias_slots.keys().copied());
        s.extend(self.ix_local_alias_slots.keys().copied());
        if let Some(slot) = self.iy_param_slot {
            s.insert(slot);
        }
        s.extend(self.iy_param_alias_slots.keys().copied());
        if let Some(ref ise) = self.ix_static_elem {
            s.extend(ise.alias_slots.keys().copied());
        }
        if let Some(ref r) = self.ix_inner_region
            && let IxInnerKind::StaticElem(inner) = &r.kind
        {
            s.extend(inner.alias_slots.keys().copied());
        }
        s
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

    /// Returns `true` when `slot` is promoted to `IY` as a stepped pointer (primary or extra).
    pub fn is_iy_stepped_slot(&self, slot: SlotId) -> bool {
        self.iy_stepped_slot == Some(slot) || self.iy_extra_stepped_slots.contains(&slot)
    }

    /// Iterates over all stepped local pointer slots promoted to `IY` (primary + disjoint extras).
    pub fn iy_stepped_slots(&self) -> impl Iterator<Item = SlotId> + '_ {
        self.iy_stepped_slot
            .into_iter()
            .chain(self.iy_extra_stepped_slots.iter().copied())
    }

    /// Returns `true` when `slot` is an `iy_param_slot` alias local.
    pub fn is_iy_alias_slot(&self, slot: SlotId) -> bool {
        self.iy_param_alias_slots.contains_key(&slot)
    }

    /// Returns the displacement if `slot` aliases `iy_param_slot`.
    pub fn iy_alias_slot_disp(&self, slot: SlotId) -> Option<i8> {
        self.iy_param_alias_slots.get(&slot).copied()
    }

    /// Returns `true` when this function uses `IY` and must save/restore it.
    pub fn uses_iy(&self) -> bool {
        !self.iy_bb_ptrs.is_empty()
            || self.uses_iy_inner_region()
            || self.iy_param_slot.is_some()
            || self.iy_local_slot.is_some()
            || self.iy_stepped_slot.is_some()
            || self.iy_fn_ptr.is_some()
    }

    /// Returns `true` when this function emits a fast static-`IX` entry (`{sym}` or `{sym}__ix`).
    pub fn uses_ix_static_fast_entry(&self, check_bounds: bool) -> bool {
        self.has_ix_static_fast_entry
            && self
                .ix_static_elem
                .as_ref()
                .is_some_and(|ise| ise.hoist_param.is_some() && (!check_bounds || ise.len == 0))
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
    /// Functions compiled through the unified VReg Machine-IR (`vmir`) pipeline (Phase 4.4.3d),
    /// keyed by `func.id`, carrying post-regalloc Uchiguri frame sizes and exact 16-bit clobbers.
    pub vmir_fns: HashMap<u32, crate::vmir::isel::VmirCompiledFn>,
    /// `(machine_id, method_name)` pairs on `#[dispatch(patchable)]` machines whose unused `self` parameter
    /// was dropped so `StateDispatch` omits loading `self` and passes args in registers (#183).
    pub smc_self_dropped: HashSet<(u32, String)>,
    /// `(func_id, param_idx)` for private WPO `bool` parameters whose uses only observe truthiness
    /// (`0` vs non-zero), allowing callers to skip canonicalizing `0`/`1` (#969).
    pub truthy_only_params: HashSet<(u32, usize)>,
}

impl ProgramAnalysis {
    /// Analyzes every function in `program` once in a single bottom-up pass (release defaults).
    pub fn analyze(program: &IrProgram) -> Self {
        Self::analyze_with_options(program, &crate::CompileOptions::release())
    }

    /// Analyzes every function in `program` with resolved `opts` (enabling opt-in shadow-register
    /// VMIR allocation when target `allow_regs(...)` permits shadow registers and `--no-shadow-regs`
    /// is not set).
    pub fn analyze_with_options(program: &IrProgram, opts: &crate::CompileOptions) -> Self {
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
                if func
                    .name
                    .strip_prefix(&prefix)
                    .is_some_and(|rest| !rest.contains("::"))
                {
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
                let all_fixed_abi = fids.iter().all(|&fid| {
                    program
                        .functions
                        .get(fid)
                        .is_some_and(|f| f.is_fixed_abi && !f.blocks.is_empty())
                });
                let dropped = if all_fixed_abi {
                    true
                } else if let Some(&arity) = dispatch_arity.get(&(mdef.id, mname.clone())) {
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

        #[derive(Clone, PartialEq, Eq)]
        enum OverlayKey {
            Resident,
            State(u32, u8),
            Legacy(String, String),
        }
        let fn_overlay_key = |f: &IrFunction| -> OverlayKey {
            if let Some((mid, sid)) = f.owner_state {
                return match program.machines.get(mid as usize) {
                    Some(mdef) => match mdef.enclosing_boundary(sid) {
                        Some(bsid) => OverlayKey::State(mid, bsid),
                        None => OverlayKey::Resident,
                    },
                    None => OverlayKey::State(mid, sid),
                };
            }
            if let Some((ref slot_name, ref state_name)) = f.overlay_state {
                for (mid, mdef) in program.machines.iter().enumerate() {
                    if let Some(st) = mdef.states.iter().find(|s| {
                        s.name == *state_name && s.overlay_slot.as_deref() == Some(slot_name)
                    }) {
                        let bsid = mdef.enclosing_boundary(st.id).unwrap_or(st.id);
                        return OverlayKey::State(mid as u32, bsid);
                    }
                }
                return OverlayKey::Legacy(slot_name.clone(), state_name.clone());
            }
            OverlayKey::Resident
        };

        let is_ancestor_or_same = |anc: &OverlayKey, desc: &OverlayKey| -> bool {
            if anc == desc || matches!(anc, OverlayKey::Resident) {
                return true;
            }
            match (anc, desc) {
                (OverlayKey::State(amid, asid), OverlayKey::State(dmid, dsid)) if amid == dmid => {
                    program
                        .machines
                        .get(*amid as usize)
                        .is_some_and(|m| m.is_ancestor(*asid, *dsid))
                }
                _ => false,
            }
        };

        let n = program.functions.len();
        let fn_overlay_keys: Vec<OverlayKey> =
            program.functions.iter().map(fn_overlay_key).collect();
        let mut has_direct_caller = vec![false; n];
        let mut all_callers_same_overlay = vec![true; n];
        for (caller_idx, caller_callees) in callees.iter().enumerate() {
            for &cidx in caller_callees {
                has_direct_caller[cidx] = true;
                // #851: A child boundary calling an ancestor boundary needs no trampoline because
                // the ancestor overlay is always resident while the descendant runs.
                if !is_ancestor_or_same(&fn_overlay_keys[cidx], &fn_overlay_keys[caller_idx]) {
                    all_callers_same_overlay[cidx] = false;
                }
            }
        }
        // Private same-overlay / ancestor-overlay functions need no cross-overlay trampoline from
        // any direct caller, so they can safely use the WPO private register ABI
        // (`uses_reg_param2`, `extra_reg_params`, `ix_in_reg`, #594, #851).
        let same_overlay_abi_ok: Vec<bool> = (0..n)
            .map(|i| {
                fn_overlay_keys[i] == OverlayKey::Resident
                    || (has_direct_caller[i] && all_callers_same_overlay[i])
            })
            .collect();
        let can_direct_fast_ix_call = |caller_idx: usize, callee_idx: usize| -> bool {
            let caller = &program.functions[caller_idx];
            let callee = &program.functions[callee_idx];
            if caller.blocks.is_empty()
                || callee.blocks.is_empty()
                || callee.interrupt_source.is_some()
            {
                return false;
            }
            is_ancestor_or_same(&fn_overlay_keys[callee_idx], &fn_overlay_keys[caller_idx])
        };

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
            if !has_param && !func.blocks.is_empty() && func.interrupt_source.is_none() {
                if let Some(ref ise) = strict_ise
                    && ise.hoist_param.is_some()
                {
                    wanted_ix_keys.insert((ise.global, ise.base_offset, ise.elem_size));
                }
                for c in &cands {
                    wanted_ix_keys.insert((c.global, c.base_offset, c.elem_size));
                }
            }
            param_idx_vals_all.push(pvals);
            strict_and_cands.push((strict_ise, cands));
        }

        let mut wanted_fn_keys: Vec<HashSet<(SlotId, u32, u16, u16)>> = vec![HashSet::new(); n];
        for (fi, func) in program.functions.iter().enumerate() {
            if func.blocks.is_empty() || func.interrupt_source.is_some() {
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
                if caller.blocks.is_empty()
                    || caller.interrupt_source.is_some()
                    || param_idx_vals_all[caller_idx].is_empty()
                {
                    continue;
                }
                for bb in &caller.blocks {
                    for inst in &bb.insts {
                        let IrInst::Call {
                            func: cid, args, ..
                        } = inst
                        else {
                            continue;
                        };
                        let cidx = *cid as usize;
                        if cidx >= n
                            || cidx == caller_idx
                            || wanted_fn_keys[cidx].is_empty()
                            || !can_direct_fast_ix_call(caller_idx, cidx)
                        {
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
            let uses_p2 = uses_reg_param2(
                program,
                func,
                uses_p1,
                same_overlay_abi_ok[i],
                &addr_taken_fns,
                &machine_method_fns,
            );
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
                && func.export_name.is_none()
                && !func.is_test
                && func.interrupt_source.is_none()
                && same_overlay_abi_ok[i]
                && !addr_taken_fns.contains(&i)
                && !machine_method_fns.contains(&i)
                && !func.is_fixed_abi;
            if let Some(pslot) = ix_param_slot {
                let pstats = ix_param_stats(program, func, pslot, &ix_param_alias_slots);
                let (local_score, local_in_loop) = cand_ix_local
                    .as_ref()
                    .map(|(_, _, sc, il, _)| (*sc, *il))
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
                    && ((!pstats.has_store && pstats.access_count <= 4 && pstats.all_byte_reads)
                        || (pslot == 0 && pstats.access_count <= 1 && pstats.max_disp <= 3));
                // #396: Even for private callees (`param_can_ix_in_reg`), a tiny single-block
                // 2-arg read-only byte-pointer helper (e.g. `put_2ch(col: u8, s: &[u8; 2])`) is
                // smaller when passed in `DE`/`HL` than forcing `push ix`/`pop ix` at call sites.
                let drop_tiny_readonly_ptr = func.param_count <= 2
                    && func.blocks.len() == 1
                    && !pstats.in_loop
                    && !pstats.in_call
                    && pstats.only_entry_bb
                    && !pstats.has_store
                    && pstats.all_byte_reads
                    && pstats.access_count <= 2
                    && pstats.max_disp <= 1
                    && ix_param_alias_slots.is_empty();
                // #591: Single-block leaf functions walking param 0 (`HL`) sequentially at
                // 1-byte offsets (step <= 2, no `HL` clobbers) are smaller and ~2x faster
                // using `(hl)` + `inc hl` than `push ix; push hl; pop ix` + 19 T `(ix+d)`.
                let drop_seq_hl_leaf_ptr = ix_param_alias_slots.is_empty()
                    && ix::is_sequential_hl_leaf_ptr(program, func, pslot);
                // #819: Do not assign a parameter to `IX` under WPO-ABI when it has zero
                // `(ix + d)` accesses (e.g. only copied into a stepped loop cursor after OSR),
                // or is a `&[T; N]` array ref with at most one entry-block `disp == 0` access
                // (e.g. `pal_g[0]` before a sequential loop). Passing it in `HL`/`DE` avoids
                // `push ix; pop iy` and RAM spills in two-cursor loops.
                let is_array_ref_param = matches!(
                    func.locals.get(pslot as usize).map(|l| &l.ty),
                    Some(IrType::Ref { inner, .. }) if matches!(**inner, IrType::Array { .. })
                );
                let drop_no_ix_benefit = !pstats.in_loop
                    && !pstats.in_call
                    && ix_param_alias_slots.is_empty()
                    && (pstats.access_count == 0
                        || (is_array_ref_param
                            && pstats.only_entry_bb
                            && pstats.access_count <= 1
                            && pstats.max_disp == 0)
                        // #960: Tiny cold read-only 16-bit entry-block `pub` params are smaller and
                        // faster via `HL` (`ld e,(hl); inc hl; ld d,(hl)`) than `push ix; push hl; pop ix` + 6 B `(ix+d)`.
                        || (!param_can_ix_in_reg
                            && func.blocks.len() == 1
                            && pstats.byte_access_count == 0
                            && pstats.wide_access_count > 0
                            && !pstats.has_store
                            && pstats.only_entry_bb
                            && pstats.access_count <= 2
                            && pstats.max_disp <= 2));
                // #959: When partial IX promotion leaves far fields (> +124) or non-zero-offset
                // call args materialized via `push ix; pop hl; ld de, off; add hl, de`, only keep
                // IX if in-range accesses clearly outweigh far-field materializations.
                let drop_far_dominated = (pstats.far_field_count > 0
                    || pstats.nonzero_call_count > 0)
                    && (pstats.access_count < 2 || pstats.access_count <= pstats.far_field_count);
                if drop_for_hotter_loop
                    || drop_cold_prefix
                    || drop_tiny_readonly_ptr
                    || drop_seq_hl_leaf_ptr
                    || drop_no_ix_benefit
                    || drop_far_dominated
                    || !func.fixed_abi_stack_params.is_empty()
                {
                    ix_param_slot = None;
                    ix_param_alias_slots.clear();
                }
            }
            let (
                mut ix_local_slot,
                mut ix_extra_local_slots,
                local_score,
                local_in_loop,
                mut ix_local_entry_addrs,
            ) = if ix_param_slot.is_none() {
                match cand_ix_local {
                    Some((s, extras, sc, il, entry_addrs)) => {
                        (Some(s), extras, sc, il, entry_addrs)
                    }
                    None => (None, Vec::new(), 0, false, HashMap::new()),
                }
            } else {
                (None, Vec::new(), 0, false, HashMap::new())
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
                        ix_extra_local_slots.clear();
                        ix_local_entry_addrs.clear();
                        strict_ise.clone()
                    } else if let Some(ref ise) = strict_ise
                        && ise.hoist_param.is_some()
                        && let Some(region) =
                            detect_ix_inner_region_local(program, func, lslot, ise)
                    {
                        ix_inner_region = Some(region);
                        ix_extra_local_slots.clear();
                        strict_ise.clone()
                    } else if let Some(ref ise) = strict_ise
                        && !local_in_loop
                        && {
                            let (ise_score, ise_in_loop) = ix_static_elem_score(func, ise);
                            let lslot_is_sib_ptr = func
                                .locals
                                .get(lslot as usize)
                                .is_some_and(|l| l.name.starts_with("__sib_ptr"));
                            let ise_feeds_callee = ise.hoist_param.is_some_and(|hp| {
                                func.blocks.iter().any(|bb| {
                                    bb.insts.iter().any(|inst| {
                                        let IrInst::Call {
                                            func: cid, args, ..
                                        } = inst
                                        else {
                                            return false;
                                        };
                                        let cidx = *cid as usize;
                                        cidx < n
                                            && cidx != i
                                            && wanted_fn_keys[cidx].iter().any(
                                                |&(k_hp, g, off, esz)| {
                                                    g == ise.global
                                                        && off == ise.base_offset
                                                        && esz == ise.elem_size
                                                        && args.get(k_hp as usize).is_some_and(
                                                            |arg_v| {
                                                                param_idx_vals_all[i]
                                                                    .get(arg_v)
                                                                    .is_some_and(
                                                                        |&(pslot, narrowed)| {
                                                                            pslot == hp
                                                                    && (!narrowed
                                                                        || program.type_size(
                                                                            &func.locals
                                                                                [pslot as usize]
                                                                                .ty,
                                                                        ) == 1)
                                                                        },
                                                                    )
                                                            },
                                                        )
                                                },
                                            )
                                    })
                                })
                            });
                            ise_in_loop
                                || ise_feeds_callee
                                || (lslot_is_sib_ptr && ise.hoist_param.is_some())
                                || ise_score > local_score
                        }
                    {
                        ix_local_slot = None;
                        ix_extra_local_slots.clear();
                        ix_local_entry_addrs.clear();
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
                && func.export_name.is_none()
                && !func.is_test
                && func.interrupt_source.is_none()
                && same_overlay_abi_ok[i]
                && !addr_taken_fns.contains(&i)
                && !machine_method_fns.contains(&i)
                && !func.is_fixed_abi;
            let ix_local_alias_slots = if let Some(lslot) = ix_local_slot
                && ix_inner_region.is_none()
            {
                ix::detect_ix_local_alias_slots(
                    program,
                    func,
                    lslot,
                    &ix_extra_local_slots,
                    &byte_copy_loops,
                    &mut ix_local_entry_addrs,
                )
            } else {
                HashMap::new()
            };
            let ix_slots_set: HashSet<SlotId> = ix_param_slot
                .into_iter()
                .chain(ix_local_slot)
                .chain(ix_extra_local_slots.iter().copied())
                .chain(ix_local_alias_slots.keys().copied())
                .collect();
            let iy_bb_ptrs = if can_use_iy[i] {
                detect_iy_bb_ptrs(
                    program,
                    func,
                    &ix_slots_set,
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
            let extra_reg_params = if uses_p2 {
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
                ix_extra_local_slots,
                ix_local_alias_slots,
                ix_local_entry_addrs,
                ix_static_elem,
                ix_static_base: None,
                ix_inner_region,
                ix_loop_lockstep,
                ix_in_reg,
                has_ix_static_fast_entry: false,
                ix_static_only_fast: false,
                ix_static_fast_calls: HashSet::new(),
                save_ix: false,
                iy_bb_ptrs,
                iy_param_slot: None,
                iy_param_alias_slots: HashMap::new(),
                iy_local_slot: None,
                iy_stepped_slot: None,
                iy_extra_stepped_slots: Vec::new(),
                iy_fn_ptr: None,
                reg_alloc: regalloc::FnRegAlloc::default(),
                escaped_locals,
                val_sizes,
                fused_cmp_dsts,
                direct_reg_dsts: HashMap::new(),
                remat_global_slots: HashMap::new(),
                remat_global_vals: HashMap::new(),
                remat_dead_loads: HashSet::new(),
                entry_direct_params: HashMap::new(),
                byte_copy_loops,
                is_abs_i16_leaf,
            });
        }

        // Interprocedural fixpoint: synthesize forwarding-only callers (`step_substep`) and promote
        // low-access / inner-region callees when callers in the same overlay (or calling into
        // resident code) share matching `IX`.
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
                type GroupKey = (SlotId, u32, u16, u16);
                let mut groups: HashMap<GroupKey, (usize, bool, u16)> = HashMap::new();
                for bb in &caller.blocks {
                    if !cfg.is_reachable(bb.id) {
                        continue;
                    }
                    let blk_in_lp = in_loop.contains(&bb.id);
                    for inst in &bb.insts {
                        let IrInst::Call {
                            func: cid, args, ..
                        } = inst
                        else {
                            continue;
                        };
                        let cidx = *cid as usize;
                        if cidx >= n || cidx == caller_idx {
                            continue;
                        }
                        if !can_direct_fast_ix_call(caller_idx, cidx) {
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
                    .max_by_key(
                        |&((pslot, global, base_offset, elem_size), (cnt, any_lp, _))| {
                            (
                                any_lp,
                                cnt,
                                std::cmp::Reverse((pslot, global, base_offset, elem_size)),
                            )
                        },
                    )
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
                        if !can_direct_fast_ix_call(caller_idx, cidx) {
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
                                let IrInst::Call {
                                    func: cid, args, ..
                                } = inst
                                else {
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
                            fns[cidx].ix_extra_local_slots.clear();
                            fns[cidx].ix_local_alias_slots.clear();
                            fns[cidx].ix_local_entry_addrs.clear();
                            fns[cidx].ix_loop_lockstep = None;
                            fns[cidx].ix_static_elem = Some(cand.clone());
                            changed = true;
                            break;
                        } else if let Some(region) =
                            detect_ix_inner_region_local(program, callee, lslot, cand)
                        {
                            fns[cidx].ix_inner_region = Some(region);
                            fns[cidx].ix_extra_local_slots.clear();
                            fns[cidx].ix_local_alias_slots.clear();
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

        // #960 / #976 / #987: Promote a heavily-mutated static RAM `u8` struct base
        // (`ld ix, STATIC + base_off`) for 1-byte `(ix + d)` accesses when `IX` is unused, or
        // when it clearly beats a low-value single `ix_local_slot` cursor (letting the inner
        // cursor fall back to `IY` / `HL`).
        let ix_in_reg_fns: Vec<bool> = fns.iter().map(|fa| fa.ix_in_reg).collect();
        for (i, func) in program.functions.iter().enumerate() {
            if !fns[i].uses_ix() {
                fns[i].ix_static_base =
                    detect_ix_static_base(program, func, &ix_in_reg_fns).map(|(g, o, _)| (g, o));
            } else if let Some(lslot) = fns[i].ix_local_slot
                && fns[i].ix_param_slot.is_none()
                && fns[i].ix_static_elem.is_none()
                && fns[i].ix_inner_region.is_none()
                && fns[i].ix_extra_local_slots.is_empty()
                && fns[i].ix_local_alias_slots.is_empty()
                && fns[i].ix_loop_lockstep.is_none()
                && let Some((gid, base_off, static_save)) =
                    detect_ix_static_base(program, func, &ix_in_reg_fns)
            {
                let (local_save, has_nonzero_disp) =
                    ix_local_slot_byte_savings(program, func, lslot);
                let speed_goal = program.fn_opt_goal(func.id) == OptGoal::Speed;
                let displace = if speed_goal {
                    !has_nonzero_disp && static_save >= local_save.saturating_add(4)
                } else {
                    static_save >= local_save.saturating_add(6)
                        || (!has_nonzero_disp && static_save >= local_save.saturating_add(4))
                };
                if displace {
                    fns[i].ix_local_slot = None;
                    fns[i].ix_local_entry_addrs.clear();
                    fns[i].ix_static_base = Some((gid, base_off));
                }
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
                fns[i].iy_param_slot = None;
                fns[i].iy_param_alias_slots.clear();
                fns[i].iy_local_slot = None;
                fns[i].iy_stepped_slot = None;
                fns[i].iy_extra_stepped_slots.clear();
                continue;
            }
            let ix_slots_set: HashSet<SlotId> = fns[i]
                .ix_param_slot
                .into_iter()
                .chain(fns[i].ix_local_slots())
                .collect();
            if fns[i].uses_ix()
                && func.fixed_abi_stack_params.is_empty()
                && let Some((iy_p, iy_aliases)) = detect_iy_param(
                    program,
                    func,
                    fns[i].uses_reg_param1,
                    fns[i].uses_reg_param2,
                    &ix_slots_set,
                    &fns[i].ix_param_alias_slots,
                    fns[i].ix_static_elem.as_ref(),
                )
            {
                fns[i].iy_param_slot = Some(iy_p);
                fns[i].iy_param_alias_slots = iy_aliases;
                fns[i].iy_bb_ptrs.clear();
                fns[i].iy_local_slot = None;
                fns[i].iy_stepped_slot = None;
                fns[i].iy_extra_stepped_slots.clear();
                continue;
            }
            let bb_ptrs = detect_iy_bb_ptrs(
                program,
                func,
                &ix_slots_set,
                &fns[i].ix_param_alias_slots,
                fns[i].ix_static_elem.as_ref(),
                fns[i].ix_inner_region.as_ref(),
            );
            if fns[i].uses_ix()
                && let Some((stepped, extras, any_nonzero)) = detect_iy_stepped_slot(
                    program,
                    func,
                    &fns[i].byte_copy_loops,
                    &ix_slots_set,
                    &fns[i].ix_param_alias_slots,
                    fns[i].ix_static_elem.as_ref(),
                )
                && (bb_ptrs.is_empty() || any_nonzero)
            {
                fns[i].iy_stepped_slot = Some(stepped);
                fns[i].iy_extra_stepped_slots = extras;
                fns[i].iy_bb_ptrs.clear();
                fns[i].iy_local_slot = None;
                continue;
            }
            if fns[i].uses_ix() {
                if let Some(pair) = detect_iy_local_slot(
                    program,
                    func,
                    &ix_slots_set,
                    &fns[i].ix_param_alias_slots,
                    fns[i].ix_static_elem.as_ref(),
                ) {
                    fns[i].iy_local_slot = Some(pair);
                    fns[i].iy_bb_ptrs.clear();
                } else if let Some(v) =
                    detect_iy_fn_ptr(program, func, fns[i].ix_static_elem.as_ref())
                {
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
                    let IrInst::Call {
                        func: cid, args, ..
                    } = inst
                    else {
                        continue;
                    };
                    let cidx = *cid as usize;
                    if cidx >= n {
                        continue;
                    }
                    let qualified = cidx != caller_idx
                        && can_direct_fast_ix_call(caller_idx, cidx)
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
                    && !machine_method_fns.contains(&i)
                    && !func.is_fixed_abi;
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
            let calls_ix_in_reg = callees[i].iter().any(|&c| fns[c].ix_in_reg)
                || regalloc::fn_modifies_ix_via_ext_or_indirect(program, func);
            let pinned_fast_only = fns[i].ix_static_only_fast
                && fns[i].ix_inner_region.as_ref().is_none_or(|r| r.use_iy);
            let modifies_ix = (fns[i].uses_ix() && !fns[i].ix_in_reg && !pinned_fast_only)
                || (!fns[i].uses_ix() && calls_ix_in_reg);
            fns[i].save_ix = modifies_ix && func.interrupt_source.is_none() && must_preserve_ix[i];
        }

        {
            let _t_ra =
                aun_ir::timings::phase_detail("z80::analysis_regalloc", || format!("{n} fns"));
            aun_ir::parallel::par_for_each_mut_vec(&mut fns, |i, fa| {
                if fa.is_abs_i16_leaf {
                    return;
                }
                let func = &program.functions[i];
                let ix_excluded = fa.ix_excluded_slots();
                let iy_stepped_set: HashSet<SlotId> = fa.iy_stepped_slots().collect();
                fa.reg_alloc = regalloc::allocate_fn_regs_full(
                    program,
                    func,
                    fa.uses_reg_param1,
                    fa.uses_reg_param2,
                    &fa.extra_reg_params,
                    &ix_excluded,
                    &iy_stepped_set,
                    None,
                    &fa.byte_copy_loops,
                    &fa.iy_bb_ptrs,
                );
            });

            let mut fn_clobbers = regalloc::compute_fn_clobbers(program, &fns);
            let mut prev_clobbers: Option<Vec<RegMask>> = None;
            // Refine register allocation using converged IPRA callee clobber masks so per-register
            // `live_calls` profitability reflects whether callees actually clobber `B` vs `C`.
            // After the first refinement pass, only re-allocate functions that call a callee whose
            // clobber mask changed.
            for _ in 0..4 {
                let clobbers_ref = &fn_clobbers;
                let prev_ref = prev_clobbers.as_deref();
                let callees_ref = &callees;
                aun_ir::parallel::par_for_each_mut_vec(&mut fns, |i, fa| {
                    if fa.is_abs_i16_leaf {
                        return;
                    }
                    if let Some(prev) = prev_ref
                        && !callees_ref[i].iter().any(|&c| clobbers_ref[c] != prev[c])
                    {
                        return;
                    }
                    let func = &program.functions[i];
                    let ix_excluded = fa.ix_excluded_slots();
                    let iy_stepped_set: HashSet<SlotId> = fa.iy_stepped_slots().collect();
                    fa.reg_alloc = regalloc::allocate_fn_regs_full(
                        program,
                        func,
                        fa.uses_reg_param1,
                        fa.uses_reg_param2,
                        &fa.extra_reg_params,
                        &ix_excluded,
                        &iy_stepped_set,
                        Some(clobbers_ref),
                        &fa.byte_copy_loops,
                        &fa.iy_bb_ptrs,
                    );
                });
                let next_clobbers = regalloc::compute_fn_clobbers(program, &fns);
                if next_clobbers == fn_clobbers {
                    break;
                }
                prev_clobbers = Some(fn_clobbers);
                fn_clobbers = next_clobbers;
            }

            // Populate direct-reg, global-remat, and entry-param metadata before VMIR cost
            // probing so single-function legacy probes emit the exact optimized legacy LIR.
            let refresh_legacy_derived = |fns: &mut Vec<FnAnalysis>,
                                          skip_vmir: Option<
                &HashMap<u32, crate::vmir::isel::VmirCompiledFn>,
            >| {
                let smc_ref = &smc_self_dropped;
                aun_ir::parallel::par_for_each_mut_vec(fns, |i, fa| {
                    let func = &program.functions[i];
                    if skip_vmir.is_some_and(|m| m.contains_key(&func.id)) {
                        return;
                    }
                    fa.direct_reg_dsts = collect_direct_reg_dsts(program, func, &fa.reg_alloc);
                    let (remat_slots, remat_vals, remat_dead_loads) =
                        collect_remat_global_slots(program, func, fa);
                    fa.remat_global_slots = remat_slots;
                    fa.remat_global_vals = remat_vals;
                    fa.remat_dead_loads = remat_dead_loads;
                    fa.entry_direct_params =
                        collect_entry_direct_params(program, func, fa, smc_ref);
                });
            };
            refresh_legacy_derived(&mut fns, None);
            let truthy_only_params =
                compute_truthy_only_params(program, &addr_taken_fns, &machine_method_fns);

            let mut analysis = Self {
                fns,
                fn_clobbers,
                vmir_fns: HashMap::new(),
                smc_self_dropped,
                truthy_only_params,
            };

            // Phase 4.4.3d / 4.4.4d / #990 / #995: Compile eligible functions bottom-up via
            // unified VMIR + graph-coloring allocation (both shadow-bank when permitted and
            // Pareto-strict main-bank-only in `--release` / `--no-shadow-regs` / `z80(sm83)`),
            // gating adoption by exact post-peephole LIR `(bytes, weighted_tstates, frame_bytes)`
            // comparison against legacy codegen and feeding exact 16-bit clobbers back into IPRA.
            if let Ok(features) = crate::features::Z80FeatureSet::resolve(program, opts)
                && (features.any_fn_allows_shadow(program) || opts.release)
            {
                let pre_vmir_clobbers = analysis.fn_clobbers.clone();
                let ix_reserved = program
                    .target
                    .as_ref()
                    .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("ix")));
                let iy_reserved = program
                    .target
                    .as_ref()
                    .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy")));
                // Bottom-up DFS post-order so callees are allocated before callers.
                let mut visited = vec![false; n];
                let mut postorder = Vec::with_capacity(n);
                for root in 0..n {
                    if visited[root] {
                        continue;
                    }
                    let mut st = vec![(root, 0usize)];
                    visited[root] = true;
                    while let Some((u, ci)) = st.pop() {
                        if ci < callees[u].len() {
                            st.push((u, ci + 1));
                            let v = callees[u][ci];
                            if !visited[v] {
                                visited[v] = true;
                                st.push((v, 0));
                            }
                        } else {
                            postorder.push(u);
                        }
                    }
                }
                // Compute which normal (non-`using(shadow)`) ISRs transitively reach each
                // function so VmirCostProbe accounts for any newly induced ISR shadow save/restore
                // overhead (+6..+16 B Resident, +37..+116 T/IRQ) (#995).
                let full_call_graph = aun_ir::call_graph::build_call_graph(program);
                let mut normal_isrs_reaching: HashMap<usize, Vec<usize>> = HashMap::new();
                for (isr_idx, isr_fn) in program.functions.iter().enumerate() {
                    if isr_fn.interrupt_source.is_none()
                        || isr_fn.isr_using == Some(aun_ir::ISR_USING_SHADOW)
                    {
                        continue;
                    }
                    let mut seen = vec![false; n];
                    let mut stack = vec![isr_idx];
                    seen[isr_idx] = true;
                    while let Some(u) = stack.pop() {
                        normal_isrs_reaching.entry(u).or_default().push(isr_idx);
                        for &v in &full_call_graph[u] {
                            if !seen[v] {
                                seen[v] = true;
                                stack.push(v);
                            }
                        }
                    }
                }
                let machine_has_boundaries: Vec<bool> = program
                    .machines
                    .iter()
                    .map(|m| {
                        m.states
                            .iter()
                            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
                    })
                    .collect();
                let use_memzero_helper = program
                    .globals
                    .iter()
                    .filter(|g| {
                        g.zero_on_enter
                            && !g.in_rom
                            && !g.is_extern
                            && g.owner_state.is_some()
                            && program.type_size(&g.ty) >= 5
                    })
                    .count()
                    >= 2;
                let mut vmir_clobber_overrides: HashMap<u32, RegMask> = HashMap::new();
                let mut cost_probe =
                    crate::vmir::cost::VmirCostProbe::new(program, &analysis, opts);
                for &fi in &postorder {
                    let func = &program.functions[fi];
                    let fn_shadow_mask = features.fn_allowed_shadow_mask(func);
                    let scope = features.fn_shadow_opt_in_scope(func);
                    if fn_shadow_mask == RegMask::NONE && !opts.release {
                        continue;
                    }
                    // Fast pre-filter for default / main-bank-only candidates: try VMIR on any
                    // function with a natural loop or significant legacy RAM spill pressure,
                    // leaving the final decision to the exact LIR cost probe.
                    if scope == crate::features::ShadowOptIn::Default
                        || fn_shadow_mask == RegMask::NONE
                    {
                        let has_loop = func.blocks.len() >= 2
                            && !aun_ir::cfg::Cfg::build(func).natural_loops().is_empty();
                        let fa = &analysis.fns[fi];
                        let legacy_spilled_bytes: u16 = if has_loop {
                            0
                        } else {
                            func.locals
                                .iter()
                                .enumerate()
                                .filter(|&(s, l)| {
                                    let sid = s as SlotId;
                                    let sz = program.type_size(&l.ty);
                                    sz > 0
                                        && sz <= 2
                                        && !fa.escaped_locals.get(s).copied().unwrap_or(true)
                                        && fa.reg_alloc.slot_reg(sid).is_none()
                                        && !fa.is_ix_slot(sid)
                                        && !fa.is_ix_alias_slot(sid)
                                        && fa.iy_param_slot != Some(sid)
                                        && !fa.is_iy_alias_slot(sid)
                                        && !fa.is_iy_stepped_slot(sid)
                                        && !fa.entry_direct_params.contains_key(&sid)
                                        && !fa.remat_global_slots.contains_key(&sid)
                                })
                                .map(|(_, l)| program.type_size(&l.ty))
                                .sum()
                        };
                        if !has_loop && func.blocks.len() < 3 && legacy_spilled_bytes < 4 {
                            continue;
                        }
                    }
                    let mut cfg = crate::vmir::regalloc::RegAllocConfig::from_features_for_fn(
                        features,
                        func,
                        ix_reserved,
                        must_preserve_ix[fi],
                        iy_reserved,
                    );
                    // Preserve `fn(...) clobbers(AF, BC, DE, HL)` ABI contracts for address-taken
                    // functions unless the user explicitly opted into shadow regs.
                    if scope == crate::features::ShadowOptIn::Default
                        && addr_taken_fns.contains(&fi)
                    {
                        cfg.allowed_shadow_mask = RegMask::NONE;
                    }
                    // `#[interrupt(..., using(shadow))]` swaps main/shadow banks on entry, so
                    // shadow registers hold the interrupted context's main registers.
                    if func.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
                        cfg.allowed_shadow_mask = RegMask::NONE;
                    }
                    // Legacy `compute_fn_clobbers` tracks `{B, C, D, E, IX, IY}` + shadow masks,
                    // implicitly assuming legacy codegen always clobbers `A` and `HL`. Union
                    // `A | HL` onto any non-VMIR callee so VMIR callers never keep live values in
                    // main `A`/`H`/`L` across legacy calls.
                    let vmir_call_clobbers: Vec<RegMask> = analysis
                        .fn_clobbers
                        .iter()
                        .enumerate()
                        .map(|(ci, &m)| {
                            if vmir_clobber_overrides.contains_key(&program.functions[ci].id) {
                                m
                            } else {
                                m.union(RegMask::A).union(RegMask::HL)
                            }
                        })
                        .collect();
                    let goal = program.fn_opt_goal(func.id);
                    let isel_opts = crate::vmir::isel::VmirIselOpts {
                        check_bounds: opts.check_bounds,
                        check_overflow: opts.check_overflow,
                        check_transitions: opts.check_transitions,
                        smc_self_dropped: &analysis.smc_self_dropped,
                        machine_has_boundaries: &machine_has_boundaries,
                        use_memzero_helper: use_memzero_helper
                            && goal == aun_ir::OptGoal::Size
                            && func.cycle_budget.is_none(),
                    };
                    let compiled_opt = crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                        program,
                        func,
                        &analysis.fns[fi],
                        &analysis.fns,
                        &vmir_call_clobbers,
                        &cfg,
                        isel_opts,
                    );
                    let mut chosen: Option<crate::vmir::isel::VmirCompiledFn> = None;
                    let mut rejected_shadow_legacy_cost: Option<crate::vmir::cost::FnLirCost> =
                        None;
                    match compiled_opt {
                        Ok(Some((compiled, _astats, _sstats))) => {
                            if let Some((legacy_cost, mut vmir_cost)) =
                                cost_probe.compare_fn(program, &analysis, opts, fi, &compiled)
                            {
                                let uses_shadow =
                                    compiled.clobber_mask.intersects(RegMask::SHADOW_ALL);
                                let adopt = if uses_shadow {
                                    if (goal == aun_ir::OptGoal::Size
                                        || scope != crate::features::ShadowOptIn::Function)
                                        && let Some(reaching_isrs) = normal_isrs_reaching.get(&fi)
                                    {
                                        let cand_sh = RegMask(
                                            compiled.clobber_mask.0 & RegMask::SHADOW_ALL.0,
                                        );
                                        let mut isr_extra_bytes = 0u32;
                                        let mut isr_extra_ts = 0u64;
                                        for &isr_idx in reaching_isrs {
                                            if isr_idx == fi {
                                                continue;
                                            }
                                            let old_sh = RegMask(
                                                analysis.fn_clobbers[isr_idx].0
                                                    & RegMask::SHADOW_ALL.0,
                                            );
                                            let new_sh = old_sh.union(cand_sh);
                                            if new_sh != old_sh {
                                                let (ob, ot) =
                                                    crate::vmir::cost::isr_shadow_save_cost(old_sh);
                                                let (nb, nt) =
                                                    crate::vmir::cost::isr_shadow_save_cost(new_sh);
                                                isr_extra_bytes = isr_extra_bytes
                                                    .saturating_add(nb.saturating_sub(ob));
                                                isr_extra_ts = isr_extra_ts
                                                    .saturating_add(nt.saturating_sub(ot));
                                            }
                                        }
                                        vmir_cost.bytes =
                                            vmir_cost.bytes.saturating_add(isr_extra_bytes);
                                        vmir_cost.weighted_tstates = vmir_cost
                                            .weighted_tstates
                                            .saturating_add(isr_extra_ts.saturating_mul(10));
                                    }
                                    crate::vmir::cost::should_adopt_vmir(
                                        legacy_cost,
                                        vmir_cost,
                                        goal,
                                        scope,
                                    )
                                } else {
                                    crate::vmir::cost::should_adopt_vmir_main_only(
                                        legacy_cost,
                                        vmir_cost,
                                        goal,
                                    )
                                };
                                if adopt {
                                    chosen = Some(compiled);
                                } else if uses_shadow && opts.release {
                                    // Shadow candidate was rejected (e.g. due to `OptGoal::Size`
                                    // `exx` outlining margin or normal-ISR save cost); fall back
                                    // to evaluating main-bank-only VMIR so default-ON never trails
                                    // `--no-shadow-regs`.
                                    rejected_shadow_legacy_cost = Some(legacy_cost);
                                }
                            }
                        }
                        Err(_) if cfg.allowed_shadow_mask != RegMask::NONE && opts.release => {
                            let mut main_cfg = cfg;
                            main_cfg.allowed_shadow_mask = RegMask::NONE;
                            if let Ok(Some((main_compiled, _, _))) =
                                crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                                    program,
                                    func,
                                    &analysis.fns[fi],
                                    &analysis.fns,
                                    &vmir_call_clobbers,
                                    &main_cfg,
                                    isel_opts,
                                )
                                && let Some((legacy_cost, main_cost)) = cost_probe.compare_fn(
                                    program,
                                    &analysis,
                                    opts,
                                    fi,
                                    &main_compiled,
                                )
                                && crate::vmir::cost::should_adopt_vmir_main_only(
                                    legacy_cost,
                                    main_cost,
                                    goal,
                                )
                            {
                                chosen = Some(main_compiled);
                            }
                        }
                        _ => {}
                    }
                    if chosen.is_none()
                        && let Some(legacy_cost) = rejected_shadow_legacy_cost
                    {
                        let mut main_cfg = cfg;
                        main_cfg.allowed_shadow_mask = RegMask::NONE;
                        if let Ok(Some((main_compiled, _, _))) =
                            crate::vmir::isel::compile_mir_fn_via_vmir_with_opts(
                                program,
                                func,
                                &analysis.fns[fi],
                                &analysis.fns,
                                &vmir_call_clobbers,
                                &main_cfg,
                                isel_opts,
                            )
                            && let Some(main_cost) = cost_probe.measure_vmir_only(
                                program,
                                &analysis,
                                opts,
                                fi,
                                &main_compiled,
                            )
                            && crate::vmir::cost::should_adopt_vmir_main_only(
                                legacy_cost,
                                main_cost,
                                goal,
                            )
                        {
                            chosen = Some(main_compiled);
                        }
                    }
                    if let Some(compiled) = chosen {
                        vmir_clobber_overrides.insert(func.id, compiled.clobber_mask);
                        analysis.fn_clobbers = regalloc::compute_fn_clobbers_with_overrides(
                            program,
                            &analysis.fns,
                            &vmir_clobber_overrides,
                        );
                        analysis.vmir_fns.insert(func.id, compiled);
                    }
                }
                // If any VMIR function was adopted, refine ONLY legacy callers whose callee
                // clobber mask actually changed so unrelated legacy functions stay untouched.
                if !analysis.vmir_fns.is_empty() {
                    let clobbers_ref = &analysis.fn_clobbers;
                    let prev_ref = &pre_vmir_clobbers;
                    let callees_ref = &callees;
                    let vmir_ref = &analysis.vmir_fns;
                    aun_ir::parallel::par_for_each_mut_vec(&mut analysis.fns, |i, fa| {
                        let func = &program.functions[i];
                        if fa.is_abs_i16_leaf
                            || vmir_ref.contains_key(&func.id)
                            || !callees_ref[i]
                                .iter()
                                .any(|&c| clobbers_ref[c] != prev_ref[c])
                        {
                            return;
                        }
                        let ix_excluded = fa.ix_excluded_slots();
                        let iy_stepped_set: HashSet<SlotId> = fa.iy_stepped_slots().collect();
                        fa.reg_alloc = regalloc::allocate_fn_regs_full(
                            program,
                            func,
                            fa.uses_reg_param1,
                            fa.uses_reg_param2,
                            &fa.extra_reg_params,
                            &ix_excluded,
                            &iy_stepped_set,
                            Some(clobbers_ref),
                            &fa.byte_copy_loops,
                            &fa.iy_bb_ptrs,
                        );
                    });
                    analysis.fn_clobbers = regalloc::compute_fn_clobbers_with_overrides(
                        program,
                        &analysis.fns,
                        &vmir_clobber_overrides,
                    );
                    let smc_ref = &analysis.smc_self_dropped;
                    let vmir_ref = &analysis.vmir_fns;
                    aun_ir::parallel::par_for_each_mut_vec(&mut analysis.fns, |i, fa| {
                        let func = &program.functions[i];
                        if vmir_ref.contains_key(&func.id) {
                            return;
                        }
                        fa.direct_reg_dsts = collect_direct_reg_dsts(program, func, &fa.reg_alloc);
                        let (remat_slots, remat_vals, remat_dead_loads) =
                            collect_remat_global_slots(program, func, fa);
                        fa.remat_global_slots = remat_slots;
                        fa.remat_global_vals = remat_vals;
                        fa.remat_dead_loads = remat_dead_loads;
                        fa.entry_direct_params =
                            collect_entry_direct_params(program, func, fa, smc_ref);
                    });
                }
            }
            unlock_bc_for_intra_block_16bit_spills(
                program,
                &analysis.fns,
                &mut analysis.fn_clobbers,
            );

            analysis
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

/// #806: When a function has an intra-block 2-byte SSA value live across a subsequent
/// `DE`-clobbering 2-byte `BinOp` (e.g. `dx = b.x - d.x; dy = b.y - d.y; dx + dy`),
/// keeping `dx` in `BC` saves 10 B of RAM store/exchange/reload. If no transitive caller
/// allocates `B`/`C`/`BC` (so no caller relies on `BC` preservation across this call),
/// mark `RegMask::BC` as clobbered so `peephole::promote_single_block_spills_to_bc` can
/// promote the spill to `BC`.
fn unlock_bc_for_intra_block_16bit_spills(
    program: &IrProgram,
    fns: &[FnAnalysis],
    fn_clobbers: &mut [RegMask],
) {
    let n = program.functions.len();
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, f) in program.functions.iter().enumerate() {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::Call { func: cid, .. } = inst
                    && (*cid as usize) < n
                {
                    callees[i].push(*cid as usize);
                }
            }
        }
    }
    let mut bc_preserved_needed = vec![false; n];
    let mut work: Vec<usize> = Vec::new();
    for (i, fa) in fns.iter().enumerate() {
        if fa.reg_alloc.uses_bc() {
            for &c in &callees[i] {
                if !bc_preserved_needed[c] {
                    bc_preserved_needed[c] = true;
                    work.push(c);
                }
            }
        }
    }
    while let Some(u) = work.pop() {
        for &v in &callees[u] {
            if !bc_preserved_needed[v] {
                bc_preserved_needed[v] = true;
                work.push(v);
            }
        }
    }
    for (i, func) in program.functions.iter().enumerate() {
        if func.is_test || fn_clobbers[i].contains(RegMask::BC) || bc_preserved_needed[i] {
            continue;
        }
        if has_intra_block_16bit_de_overlapping_temp(program, func) {
            fn_clobbers[i] = fn_clobbers[i].union(RegMask::BC);
        }
    }
}

fn has_intra_block_16bit_de_overlapping_temp(program: &IrProgram, func: &IrFunction) -> bool {
    for bb in &func.blocks {
        let mut last_use: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                last_use.insert(v, ii);
            });
        }
        let mut word_binop_at: Vec<usize> = Vec::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::BinOp { ty, .. } = inst
                && program.type_size(ty) == 2
            {
                word_binop_at.push(ii);
            }
        }
        if word_binop_at.len() < 2 {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            let is_2b_val = match inst {
                IrInst::BinOp { op, ty, .. } => {
                    !matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    ) && program.type_size(ty) == 2
                }
                IrInst::LoadPtr { ty, .. } => program.type_size(ty) == 2,
                _ => false,
            };
            if !is_2b_val {
                continue;
            }
            if let Some(d) = inst.dst()
                && let Some(&lu) = last_use.get(&d)
                && word_binop_at.iter().any(|&bi| bi > ii && bi < lu)
            {
                return true;
            }
        }
    }
    false
}

/// Computes whole-program `(func_id, param_idx)` for private internal WPO functions whose `bool`
/// parameters are only ever tested for truthiness (`0` vs non-zero), including transitively
/// through calls to other truthy-only parameters (#969).
fn compute_truthy_only_params(
    program: &IrProgram,
    addr_taken_fns: &HashSet<usize>,
    machine_method_fns: &HashSet<usize>,
) -> HashSet<(u32, usize)> {
    let mut asm_pinned: HashSet<usize> = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::InlineAsm(asm) = inst {
                    let scan = aun_ir::call_graph::scan_asm_call_targets(program, &asm.template);
                    asm_pinned.extend(scan.callees);
                }
            }
        }
    }
    for body in program.naked_bodies.values() {
        let scan = aun_ir::call_graph::scan_asm_call_targets(program, &body.template);
        asm_pinned.extend(scan.callees);
    }

    let mut eligible_fns: Vec<usize> = Vec::new();
    let mut addr_taken_by_fn: Vec<HashSet<SlotId>> = Vec::with_capacity(program.functions.len());
    let mut truthy_params: HashSet<(u32, usize)> = HashSet::new();

    for (i, func) in program.functions.iter().enumerate() {
        let mut taken = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrLocal { slot, .. } = inst {
                    taken.insert(*slot);
                }
            }
        }
        let ok = !func.blocks.is_empty()
            && !func.is_pub
            && func.export_name.is_none()
            && !func.is_fixed_abi
            && !func.is_test
            && func.interrupt_source.is_none()
            && program.entry_fn != Some(func.id)
            && !addr_taken_fns.contains(&i)
            && !machine_method_fns.contains(&i)
            && !asm_pinned.contains(&i);
        if ok {
            let mut any_bool_param = false;
            for (pi, l) in func.locals.iter().enumerate().take(func.param_count) {
                if l.ty == IrType::Bool && !taken.contains(&l.id) {
                    truthy_params.insert((func.id, pi));
                    any_bool_param = true;
                }
            }
            if any_bool_param {
                eligible_fns.push(i);
            }
        }
        addr_taken_by_fn.push(taken);
    }

    loop {
        let mut changed = false;
        for &fi in &eligible_fns {
            let func = &program.functions[fi];
            let taken = &addr_taken_by_fn[fi];
            let mut initial_slots: HashSet<SlotId> = HashSet::new();
            for (idx, l) in func.locals.iter().enumerate() {
                if l.ty != IrType::Bool || taken.contains(&l.id) {
                    continue;
                }
                if idx >= func.param_count || truthy_params.contains(&(func.id, idx)) {
                    initial_slots.insert(l.id);
                }
            }
            let survived =
                crate::codegen::shrink_truthy_only_slots(func, initial_slots, &truthy_params);
            for pi in 0..func.param_count {
                let key = (func.id, pi);
                if truthy_params.contains(&key) && !survived.contains(&func.locals[pi].id) {
                    truthy_params.remove(&key);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    truthy_params
}
