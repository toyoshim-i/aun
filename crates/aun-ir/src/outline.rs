//! Semantic MIR outlining (#100): factors recurring cold SSA instruction slices
//! (e.g., clamped arithmetic, repeated global/pointer updates, multi-step expressions)
//! into private `#[inline(never)]` helper functions before register allocation and
//! Uchiguri RAM layout.
//!
//! Unlike LIR outlining (which runs after register/slot assignment and requires matching
//! physical registers or hoistable loads), MIR outlining matches alpha-equivalent SSA
//! slices regardless of how each caller's values are later allocated.

use crate::cfg::Cfg;
use crate::opt::OptConfig;
use crate::{
    ArithMode, BasicBlock, BlockId, InlineHint, IntType, IrBinOp, IrFunction, IrInst, IrProgram,
    IrType, IrUnOp, LocalSlot, OptGoal, Terminator, ValueId,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

const MIN_SLICE_LEN: usize = 4;
const MAX_SLICE_LEN: usize = 12;
const MAX_PARAMS: usize = 2;
const MIN_BODY_BYTES: usize = 12;
const MIN_NET_SAVINGS: isize = 8;
const MAX_HELPERS: usize = 32;

/// Canonicalized, alpha-normalized representation of an outlinable MIR instruction.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CanonInst {
    ConstInt {
        ty: IrType,
        val: i64,
    },
    ConstBool {
        val: bool,
    },
    BinOp {
        op: IrBinOp,
        mode: ArithMode,
        ty: IrType,
        lhs: u32,
        rhs: u32,
        site_id: u16,
    },
    UnOp {
        op: IrUnOp,
        mode: ArithMode,
        ty: IrType,
        val: u32,
        site_id: u16,
    },
    Cast {
        val: u32,
        from_ty: IrType,
        to_ty: IrType,
    },
    FixedInt {
        val: u32,
        base: IntType,
        frac_bits: u8,
    },
    AddrGlobal {
        global: u32,
    },
    FieldAddr {
        base: u32,
        byte_offset: u16,
    },
    IndexAddr {
        base: u32,
        index: u32,
        elem_size: u16,
        len: u32,
        site_id: u16,
    },
    LoadPtr {
        addr: u32,
        ty: IrType,
        volatile: bool,
    },
    StorePtr {
        addr: u32,
        val: u32,
        ty: IrType,
        volatile: bool,
    },
    Call {
        has_dst: bool,
        func: u32,
        args: Vec<u32>,
    },
    ExternCall {
        has_dst: bool,
        extern_fn: u32,
        args: Vec<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CanonKey {
    /// Overlay/bank isolation key: `(requires_banks, requires_di, intra_fn_scope)`.
    banks: Vec<String>,
    requires_di: bool,
    scope_fn: Option<usize>,
    param_tys: Vec<IrType>,
    ret_ty: IrType,
    ret_idx: Option<u32>,
    insts: Vec<CanonInst>,
}

#[derive(Debug, Clone)]
struct Occurrence {
    fn_idx: usize,
    bb_idx: usize,
    start: usize,
    end: usize,
    live_ins: Vec<ValueId>,
    live_out: Option<ValueId>,
}

fn is_scalar_reg_ty(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Bool
            | IrType::Int(IntType::U8 | IntType::I8 | IntType::U16 | IntType::I16)
            | IrType::Fixed {
                base: IntType::U8 | IntType::I8 | IntType::U16 | IntType::I16,
                ..
            }
            | IrType::Handle(_)
            | IrType::Ref { .. }
    )
}

fn inst_dst(inst: &IrInst) -> Option<ValueId> {
    match inst {
        IrInst::ConstInt { dst, .. }
        | IrInst::ConstBool { dst, .. }
        | IrInst::BinOp { dst, .. }
        | IrInst::UnOp { dst, .. }
        | IrInst::Cast { dst, .. }
        | IrInst::FixedInt { dst, .. }
        | IrInst::AddrGlobal { dst, .. }
        | IrInst::FieldAddr { dst, .. }
        | IrInst::IndexAddr { dst, .. }
        | IrInst::LoadPtr { dst, .. } => Some(*dst),
        IrInst::Call { dst, .. } | IrInst::ExternCall { dst, .. } => *dst,
        _ => None,
    }
}

fn is_outlinable_inst(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::BinOp { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. }
            | IrInst::FixedInt { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. }
            | IrInst::LoadPtr { .. }
            | IrInst::StorePtr { .. }
            | IrInst::Call { .. }
            | IrInst::ExternCall { .. }
    )
}

fn is_wide_ty(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
            | IrType::Fixed {
                base: IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32,
                ..
            }
            | IrType::Ref { .. }
    )
}

fn param_setup_bytes(ty: &IrType) -> usize {
    match ty {
        IrType::Ref { .. } => 4, // `ld ix, #nn` (4 B) or `ld hl/de, #nn` (3 B) + setup
        t if is_wide_ty(t) => 3, // `ld hl/de, #nn` or `(addr)`
        _ => 2,                  // `ld a/e, #k` or reg move
    }
}

fn est_inst_bytes(
    inst: &IrInst,
    const_ints: &HashMap<ValueId, i64>,
    in_helper: bool,
    ref_param_vals: &HashSet<ValueId>,
) -> usize {
    match inst {
        // Constants fold as immediates into consuming Z80 instructions (inc/dec, cp #k, ld #k).
        IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => 0,
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let wide = is_wide_ty(ty);
            if *mode == ArithMode::Saturating {
                return if wide { 10 } else { 6 };
            }
            if matches!(op, IrBinOp::Add | IrBinOp::Sub) {
                let c = const_ints.get(rhs).copied().or_else(|| {
                    if *op == IrBinOp::Add {
                        const_ints.get(lhs).copied()
                    } else {
                        None
                    }
                });
                if let Some(k) = c {
                    if k == 0 {
                        return 0;
                    }
                    if (1..=2).contains(&k.abs()) {
                        // `inc/dec hl` or `inc/dec a` (1 B per step)
                        return k.unsigned_abs() as usize;
                    }
                }
            }
            match op {
                IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem => 6,
                IrBinOp::Shl | IrBinOp::Shr => {
                    if wide {
                        4
                    } else {
                        3
                    }
                }
                _ => {
                    if wide {
                        4
                    } else {
                        2
                    }
                }
            }
        }
        IrInst::UnOp { ty, .. } => match ty {
            IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool => 2,
            _ => 4,
        },
        IrInst::Cast { .. } | IrInst::FixedInt { .. } => 2,
        IrInst::AddrGlobal { .. } => 0, // folds into `(nn)` direct addressing
        IrInst::FieldAddr { byte_offset, .. } => {
            if *byte_offset == 0 {
                0
            } else {
                3
            }
        }
        IrInst::IndexAddr { .. } => 5,
        IrInst::LoadPtr { addr, ty, .. } | IrInst::StorePtr { addr, ty, .. } => {
            if in_helper && ref_param_vals.contains(addr) && is_wide_ty(ty) {
                // Indirect 16-bit load/store through IX: `ld l,(ix+d); ld h,(ix+d+1)` = 6 B
                6
            } else {
                3
            }
        }
        IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => 3 + args.len() * 2,
        _ => 0,
    }
}

fn collect_value_types(program: &IrProgram, func: &IrFunction) -> HashMap<ValueId, IrType> {
    let mut tys = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, ty, .. }
                | IrInst::UnOp { dst, ty, .. }
                | IrInst::LoadLocal { dst, ty, .. }
                | IrInst::LoadPtr { dst, ty, .. }
                | IrInst::Phi { dst, ty, .. } => {
                    tys.insert(*dst, ty.clone());
                }
                IrInst::BinOp { dst, op, ty, .. } => {
                    let out_ty = match op {
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge => IrType::Bool,
                        _ => ty.clone(),
                    };
                    tys.insert(*dst, out_ty);
                }
                IrInst::ConstBool { dst, .. } => {
                    tys.insert(*dst, IrType::Bool);
                }
                IrInst::Cast { dst, to_ty, .. } => {
                    tys.insert(*dst, to_ty.clone());
                }
                IrInst::FixedInt { dst, base, .. } => {
                    tys.insert(*dst, IrType::Int(*base));
                }
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(l) = func.locals.get(*slot as usize) {
                        tys.insert(
                            *dst,
                            IrType::Ref {
                                mutable: l.mutable,
                                inner: Box::new(l.ty.clone()),
                            },
                        );
                    }
                }
                IrInst::AddrGlobal { dst, global } => {
                    if let Some(g) = program.globals.get(*global as usize) {
                        tys.insert(
                            *dst,
                            IrType::Ref {
                                mutable: g.mutable,
                                inner: Box::new(g.ty.clone()),
                            },
                        );
                    }
                }
                IrInst::FieldAddr { dst, .. } | IrInst::IndexAddr { dst, .. } => {
                    tys.insert(
                        *dst,
                        IrType::Ref {
                            mutable: true,
                            inner: Box::new(IrType::Int(IntType::U8)),
                        },
                    );
                }
                IrInst::Call {
                    dst: Some(dst),
                    func: fid,
                    ..
                } => {
                    if let Some(callee) = program.functions.get(*fid as usize) {
                        tys.insert(*dst, callee.ret_ty.clone());
                    }
                }
                IrInst::ExternCall {
                    dst: Some(dst),
                    extern_fn,
                    ..
                } => {
                    if let Some(ext) = program.externs.get(*extern_fn as usize)
                        && let Some((ref rty, _)) = ext.ret
                    {
                        tys.insert(*dst, rty.clone());
                    }
                }
                IrInst::PortIn { dst, .. } | IrInst::StateTag { dst, .. } => {
                    tys.insert(*dst, IrType::Int(IntType::U8));
                }
                IrInst::PortBitIn { dst, .. } => {
                    tys.insert(*dst, IrType::Bool);
                }
                _ => {}
            }
        }
    }
    tys
}

fn collect_term_uses(term: &Terminator, out: &mut Vec<ValueId>) {
    term.for_each_use(|v| out.push(v));
}

fn canon_inst(inst: &IrInst, vmap: &HashMap<ValueId, u32>) -> Option<CanonInst> {
    let m = |v: &ValueId| *vmap.get(v).expect("value must be mapped");
    Some(match inst {
        IrInst::ConstInt { ty, val, .. } => CanonInst::ConstInt {
            ty: ty.clone(),
            val: *val,
        },
        IrInst::ConstBool { val, .. } => CanonInst::ConstBool { val: *val },
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            site_id,
            ..
        } => CanonInst::BinOp {
            op: *op,
            mode: *mode,
            ty: ty.clone(),
            lhs: m(lhs),
            rhs: m(rhs),
            site_id: if *mode == ArithMode::Checked {
                *site_id
            } else {
                0
            },
        },
        IrInst::UnOp {
            op,
            mode,
            ty,
            val,
            site_id,
            ..
        } => CanonInst::UnOp {
            op: *op,
            mode: *mode,
            ty: ty.clone(),
            val: m(val),
            site_id: if *mode == ArithMode::Checked {
                *site_id
            } else {
                0
            },
        },
        IrInst::Cast {
            val,
            from_ty,
            to_ty,
            ..
        } => CanonInst::Cast {
            val: m(val),
            from_ty: from_ty.clone(),
            to_ty: to_ty.clone(),
        },
        IrInst::FixedInt {
            val,
            base,
            frac_bits,
            ..
        } => CanonInst::FixedInt {
            val: m(val),
            base: *base,
            frac_bits: *frac_bits,
        },
        IrInst::AddrGlobal { global, .. } => CanonInst::AddrGlobal { global: *global },
        IrInst::FieldAddr {
            base, byte_offset, ..
        } => CanonInst::FieldAddr {
            base: m(base),
            byte_offset: *byte_offset,
        },
        IrInst::IndexAddr {
            base,
            index,
            elem_size,
            len,
            site_id,
            ..
        } => CanonInst::IndexAddr {
            base: m(base),
            index: m(index),
            elem_size: *elem_size,
            len: *len,
            site_id: *site_id,
        },
        IrInst::LoadPtr {
            addr, ty, volatile, ..
        } => CanonInst::LoadPtr {
            addr: m(addr),
            ty: ty.clone(),
            volatile: *volatile,
        },
        IrInst::StorePtr {
            addr,
            val,
            ty,
            volatile,
        } => CanonInst::StorePtr {
            addr: m(addr),
            val: m(val),
            ty: ty.clone(),
            volatile: *volatile,
        },
        IrInst::Call {
            dst, func, args, ..
        } => CanonInst::Call {
            has_dst: dst.is_some(),
            func: *func,
            args: args.iter().map(m).collect(),
        },
        IrInst::ExternCall {
            dst,
            extern_fn,
            args,
        } => CanonInst::ExternCall {
            has_dst: dst.is_some(),
            extern_fn: *extern_fn,
            args: args.iter().map(m).collect(),
        },
        _ => return None,
    })
}

fn remap_inst(inst: &IrInst, vmap: &HashMap<ValueId, ValueId>) -> IrInst {
    let mut cloned = inst.clone();
    cloned.for_each_use_mut(|v| *v = *vmap.get(v).expect("remapped use must exist"));
    match &mut cloned {
        IrInst::ConstInt { dst, .. }
        | IrInst::ConstBool { dst, .. }
        | IrInst::BinOp { dst, .. }
        | IrInst::UnOp { dst, .. }
        | IrInst::Cast { dst, .. }
        | IrInst::FixedInt { dst, .. }
        | IrInst::AddrGlobal { dst, .. }
        | IrInst::FieldAddr { dst, .. }
        | IrInst::IndexAddr { dst, .. }
        | IrInst::LoadPtr { dst, .. } => {
            *dst = *vmap.get(dst).expect("remapped dst must exist");
        }
        IrInst::Call { dst, .. } | IrInst::ExternCall { dst, .. } => {
            if let Some(d) = dst {
                *d = *vmap.get(d).expect("remapped call dst must exist");
            }
        }
        IrInst::StorePtr { .. } => {}
        _ => unreachable!("non-outlinable instruction in MIR outliner"),
    }
    cloned
}

/// Computes which functions and basic blocks are hot (inside natural loops or transitively
/// reachable from loops / ISRs / cycle-budgeted functions).
fn compute_hotness(program: &IrProgram) -> (Vec<bool>, Vec<HashSet<BlockId>>) {
    let n = program.functions.len();
    let mut loop_blocks: Vec<HashSet<BlockId>> = vec![HashSet::new(); n];
    let mut hot_fn = vec![false; n];
    let mut work = VecDeque::new();
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (fid, func) in program.functions.iter().enumerate() {
        if func.blocks.is_empty() {
            continue;
        }
        let cfg = Cfg::build(func);
        for lp in cfg.natural_loops() {
            for &bid in &lp.body {
                loop_blocks[fid].insert(bid);
            }
        }
        if (func.is_hot
            || func.interrupt_source.is_some()
            || program.is_isr_root(func)
            || func.cycle_budget.is_some())
            && !hot_fn[fid]
        {
            hot_fn[fid] = true;
            work.push_back(fid);
        }
        let mut record_edge = |cid: usize, in_lp: bool| {
            if cid < n {
                callees[fid].push(cid);
                if in_lp && !hot_fn[cid] {
                    hot_fn[cid] = true;
                    work.push_back(cid);
                }
            }
        };
        for bb in &func.blocks {
            let in_lp = loop_blocks[fid].contains(&bb.id);
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func: cid, .. } => {
                        record_edge(*cid as usize, in_lp);
                    }
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            if let Some(enter_fn) =
                                mdef.states.get(*to_state as usize).and_then(|s| s.on_enter)
                            {
                                record_edge(enter_fn as usize, in_lp);
                            }
                            if let Some(from) = from_state
                                && let Some(exit_fn) =
                                    mdef.states.get(*from as usize).and_then(|s| s.on_exit)
                            {
                                record_edge(exit_fn as usize, in_lp);
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&cid) = st.methods.get(method) {
                                    record_edge(cid as usize, in_lp);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    while let Some(fid) = work.pop_front() {
        for &cid in &callees[fid] {
            if !hot_fn[cid] {
                hot_fn[cid] = true;
                work.push_back(cid);
            }
        }
    }
    (hot_fn, loop_blocks)
}

type FnCandidateMap = HashMap<CanonKey, (usize, usize, Vec<Occurrence>)>;

fn collect_fn_candidates(
    program: &IrProgram,
    fid: usize,
    has_overlays: bool,
    is_hot_fn: bool,
    loop_bbs: &HashSet<BlockId>,
    outline_in_speed: bool,
) -> FnCandidateMap {
    let mut candidates: FnCandidateMap = HashMap::new();
    let func = &program.functions[fid];
    if func.blocks.is_empty()
        || func.is_test
        || func.mock_target.is_some()
        || func.inline_hint == InlineHint::Always
        || func.name.starts_with("__aun_mir_out_")
        || is_hot_fn
        || (!outline_in_speed && program.fn_opt_goal(func.id) != OptGoal::Size)
    {
        return candidates;
    }
    let val_tys = collect_value_types(program, func);
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
    let mut use_buf = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
            inst.for_each_use(|v| *total_uses.entry(v).or_insert(0) += 1);
        }
        use_buf.clear();
        collect_term_uses(&bb.term, &mut use_buf);
        for &v in &use_buf {
            *total_uses.entry(v).or_insert(0) += 1;
        }
    }

    let scope_fn = if has_overlays { Some(fid) } else { None };
    let banks = func.requires_banks.clone();
    let requires_di = func.requires_di;

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if loop_bbs.contains(&bb.id) || bb.insts.len() < MIN_SLICE_LEN {
            continue;
        }
        let blen = bb.insts.len();
        let max_w = MAX_SLICE_LEN.min(blen);

        for w in MIN_SLICE_LEN..=max_w {
            for start in 0..=(blen - w) {
                let end = start + w;
                let slice = &bb.insts[start..end];
                if !slice.iter().all(is_outlinable_inst) {
                    continue;
                }
                let empty_refs: HashSet<ValueId> = HashSet::new();
                let est_bytes: usize = slice
                    .iter()
                    .map(|i| est_inst_bytes(i, &const_ints, false, &empty_refs))
                    .sum();
                if est_bytes < MIN_BODY_BYTES {
                    continue;
                }

                // Collect defs and internal uses inside `slice`.
                let mut defs_in_slice: HashSet<ValueId> = HashSet::new();
                let mut slice_use_counts: HashMap<ValueId, usize> = HashMap::new();
                let mut live_ins: Vec<ValueId> = Vec::new();
                let mut live_in_set: HashSet<ValueId> = HashSet::new();
                let mut ok = true;

                for inst in slice {
                    use_buf.clear();
                    inst.for_each_use(|v| use_buf.push(v));
                    for &v in &use_buf {
                        *slice_use_counts.entry(v).or_insert(0) += 1;
                        if !defs_in_slice.contains(&v) && live_in_set.insert(v) {
                            live_ins.push(v);
                            if live_ins.len() > MAX_PARAMS {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        break;
                    }
                    if let Some(d) = inst_dst(inst) {
                        defs_in_slice.insert(d);
                    }
                }
                if !ok {
                    continue;
                }

                // Check parameter types (must fit in scalar Z80 registers).
                let mut param_tys = Vec::with_capacity(live_ins.len());
                for &v in &live_ins {
                    let Some(ty) = val_tys.get(&v) else {
                        ok = false;
                        break;
                    };
                    if !is_scalar_reg_ty(ty) {
                        ok = false;
                        break;
                    }
                    param_tys.push(ty.clone());
                }
                if !ok {
                    continue;
                }

                // Find live-outs: values defined in `slice` with total uses > uses inside `slice`.
                let mut live_outs: Vec<ValueId> = Vec::new();
                for inst in slice {
                    if let Some(d) = inst_dst(inst) {
                        let total = total_uses.get(&d).copied().unwrap_or(0);
                        let inside = slice_use_counts.get(&d).copied().unwrap_or(0);
                        if total > inside {
                            live_outs.push(d);
                            if live_outs.len() > 1 {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if !ok {
                    continue;
                }

                let (live_out, ret_ty) = if let Some(&lo) = live_outs.first() {
                    let Some(ty) = val_tys.get(&lo) else {
                        continue;
                    };
                    if !is_scalar_reg_ty(ty) {
                        continue;
                    }
                    (Some(lo), ty.clone())
                } else {
                    (None, IrType::Unit)
                };

                // Build alpha-normalized value map.
                let mut vmap: HashMap<ValueId, u32> = HashMap::new();
                let mut next_cid = 0u32;
                for &v in &live_ins {
                    vmap.insert(v, next_cid);
                    next_cid += 1;
                }
                let mut canon_insts = Vec::with_capacity(w);
                for inst in slice {
                    let Some(ci) = canon_inst(inst, &vmap) else {
                        ok = false;
                        break;
                    };
                    canon_insts.push(ci);
                    if let Some(d) = inst_dst(inst) {
                        vmap.insert(d, next_cid);
                        next_cid += 1;
                    }
                }
                if !ok {
                    continue;
                }
                let ret_idx = live_out.map(|lo| vmap[&lo]);

                let ref_param_vals: HashSet<ValueId> = live_ins
                    .iter()
                    .zip(param_tys.iter())
                    .filter_map(|(&v, ty)| matches!(ty, IrType::Ref { .. }).then_some(v))
                    .collect();
                let helper_body_bytes: usize = slice
                    .iter()
                    .map(|i| est_inst_bytes(i, &const_ints, true, &ref_param_vals))
                    .sum();

                let key = CanonKey {
                    banks: banks.clone(),
                    requires_di,
                    scope_fn,
                    param_tys,
                    ret_ty,
                    ret_idx,
                    insts: canon_insts,
                };
                let entry = candidates
                    .entry(key)
                    .or_insert_with(|| (est_bytes, helper_body_bytes, Vec::new()));
                let overlaps_last = entry.2.last().is_some_and(|prev| {
                    prev.fn_idx == fid && prev.bb_idx == bb_idx && prev.end > start
                });
                if !overlaps_last {
                    entry.2.push(Occurrence {
                        fn_idx: fid,
                        bb_idx,
                        start,
                        end,
                        live_ins,
                        live_out,
                    });
                }
            }
        }
    }
    candidates
}

/// Outlines recurring cold semantic MIR slices into private helper functions using the
/// default 8-bit configuration. Returns the number of helpers created.
pub fn outline_semantic_mir(program: &mut IrProgram) -> usize {
    outline_semantic_mir_with_config(program, &OptConfig::default())
}

/// Outlines recurring cold semantic MIR slices into private helper functions, respecting
/// target `OptConfig` (`outline_mir_in_speed` and wide-target call/callee-save overhead) (#1008).
/// Returns the number of helpers created.
pub fn outline_semantic_mir_with_config(program: &mut IrProgram, cfg: &OptConfig) -> usize {
    let has_overlays = program.machines.iter().any(|m| {
        m.states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
    });

    let orig_fn_count = program.functions.len();
    let outline_in_speed = cfg.outline_mir_in_speed;
    let wide_call_abi = cfg.data_layout.pointer_bytes >= 4;
    // Outlining only rewrites cold, non-loop basic blocks into calls to new `__aun_mir_out_*`
    // helpers (which are never scanned), so hotness and loop-block sets for `0..orig_fn_count`
    // remain invariant across iterations.
    let (hot_fn, loop_blocks) = compute_hotness(program);
    struct GlobalCandidate {
        /// Per-function `(est_bytes, helper_body_bytes, occs)` keyed by ascending `fn_idx`.
        by_fn: BTreeMap<usize, (usize, usize, Vec<Occurrence>)>,
        total_count: usize,
    }

    #[derive(Clone, Copy)]
    struct BestCandidate<'a> {
        savings: isize,
        est_bytes: usize,
        first_pos: (usize, usize, usize),
        inst_len: usize,
        key: &'a CanonKey,
    }

    let initial_fn_candidates: Vec<FnCandidateMap> =
        crate::parallel::par_map_indexed(&program.functions[..orig_fn_count], |fid, _| {
            collect_fn_candidates(
                program,
                fid,
                has_overlays,
                hot_fn[fid],
                &loop_blocks[fid],
                outline_in_speed,
            )
        });
    let mut global_candidates: HashMap<CanonKey, GlobalCandidate> = HashMap::new();
    let mut per_fn_keys: Vec<Vec<CanonKey>> = vec![Vec::new(); orig_fn_count];
    for (fid, fn_cands) in initial_fn_candidates.into_iter().enumerate() {
        let keys = &mut per_fn_keys[fid];
        keys.reserve(fn_cands.len());
        for (key, (est_bytes, helper_body_bytes, occs)) in fn_cands {
            if occs.is_empty() {
                continue;
            }
            let count = occs.len();
            keys.push(key.clone());
            let entry = global_candidates
                .entry(key)
                .or_insert_with(|| GlobalCandidate {
                    by_fn: BTreeMap::new(),
                    total_count: 0,
                });
            entry.total_count += count;
            entry
                .by_fn
                .insert(fid, (est_bytes, helper_body_bytes, occs));
        }
    }

    let mut helper_count = 0usize;
    for _ in 0..MAX_HELPERS {
        // Pick the candidate with the highest estimated net byte savings (deterministic tie-break).
        let mut best: Option<BestCandidate<'_>> = None;
        for (key, entry) in &global_candidates {
            let count = entry.total_count;
            if count < 2 {
                continue;
            }
            let Some((est_bytes, helper_body_bytes, first_occs)) = entry.by_fn.values().next()
            else {
                continue;
            };
            let est_bytes = *est_bytes;
            let helper_body_bytes = *helper_body_bytes;
            let (call_site_bytes, helper_bytes, extra_overhead) = if wide_call_abi {
                // Wide 16/32-bit targets (M68k, ARM, AArch64, Pi32v2, Wasm32) pay higher
                // per-site call/argument marshaling and callee-saved register prologue/epilogue
                // overhead than Z80's 3B `call` + 1B `ret` (#1008).
                let cs = 6 + key.param_tys.len() * 4 + usize::from(key.ret_idx.is_some()) * 2;
                let hb = helper_body_bytes + 8 + key.param_tys.len() * 8;
                (cs, hb, 0usize)
            } else {
                let cs: usize = 3 + key.param_tys.iter().map(param_setup_bytes).sum::<usize>();
                let has_ref_param = key
                    .param_tys
                    .iter()
                    .any(|ty| matches!(ty, IrType::Ref { .. }));
                let distinct_callers: usize = if has_ref_param { entry.by_fn.len() } else { 0 };
                // Each caller passing a Ref param may need `push ix; pop ix` (4 B) if IX was otherwise unused.
                (cs, helper_body_bytes + 1, 4 * distinct_callers)
            };
            let savings = (count * est_bytes) as isize
                - (count * call_site_bytes + helper_bytes + extra_overhead) as isize;
            if savings < MIN_NET_SAVINGS {
                continue;
            }
            let first = &first_occs[0];
            let first_pos = (first.fn_idx, first.bb_idx, first.start);
            let rank = (
                savings,
                est_bytes,
                std::cmp::Reverse(first_pos),
                key.insts.len(),
            );
            let better = best.is_none_or(|b| {
                rank > (
                    b.savings,
                    b.est_bytes,
                    std::cmp::Reverse(b.first_pos),
                    b.inst_len,
                )
            });
            if better {
                best = Some(BestCandidate {
                    savings,
                    est_bytes,
                    first_pos,
                    inst_len: key.insts.len(),
                    key,
                });
            }
        }

        let Some(best_cand) = best else {
            break;
        };
        let key = best_cand.key.clone();
        let occs: Vec<Occurrence> = global_candidates[&key]
            .by_fn
            .values()
            .flat_map(|(_, _, fn_occs)| fn_occs.iter().cloned())
            .collect();

        // Synthesize the helper function from the first occurrence.
        let helper_id = program.functions.len() as u32;
        let helper_name = format!("__aun_mir_out_{helper_count}");
        helper_count += 1;

        let first = &occs[0];
        let template_slice = program.functions[first.fn_idx].blocks[first.bb_idx].insts
            [first.start..first.end]
            .to_vec();

        let mut locals = Vec::with_capacity(key.param_tys.len());
        let mut body_insts = Vec::with_capacity(key.param_tys.len() + template_slice.len());
        let mut vmap: HashMap<ValueId, ValueId> = HashMap::new();
        let mut next_val: ValueId = 0;

        for (pi, ty) in key.param_tys.iter().enumerate() {
            let slot_id = pi as u32;
            locals.push(LocalSlot::new(slot_id, format!("p{pi}"), ty.clone(), false));
            let dst = next_val;
            next_val += 1;
            body_insts.push(IrInst::LoadLocal {
                dst,
                slot: slot_id,
                ty: ty.clone(),
            });
            vmap.insert(first.live_ins[pi], dst);
        }

        for inst in &template_slice {
            if let Some(d) = inst_dst(inst) {
                let nd = next_val;
                next_val += 1;
                vmap.insert(d, nd);
            }
            body_insts.push(remap_inst(inst, &vmap));
        }
        let ret_val = first.live_out.map(|lo| vmap[&lo]);

        let helper_fn = IrFunction {
            id: helper_id,
            name: helper_name,
            is_pub: false,
            inline_hint: InlineHint::Never,
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: key.param_tys.len(),
            locals,
            ret_ty: key.ret_ty.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: key.banks,
            requires_di: key.requires_di,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: body_insts,
                term: Terminator::Return(ret_val),
            }],
            next_val,
            ..Default::default()
        };
        program.functions.push(helper_fn);

        // Replace occurrences in reverse order per `(fn_idx, bb_idx)` so indices stay valid.
        let mut by_block: BTreeMap<(usize, usize), Vec<Occurrence>> = BTreeMap::new();
        let mut touched_fns: Vec<usize> = Vec::new();
        for occ in occs {
            if !touched_fns.contains(&occ.fn_idx) {
                touched_fns.push(occ.fn_idx);
            }
            by_block
                .entry((occ.fn_idx, occ.bb_idx))
                .or_default()
                .push(occ);
        }
        for ((fn_idx, bb_idx), mut list) in by_block {
            list.sort_by(|a, b| b.start.cmp(&a.start));
            let bb = &mut program.functions[fn_idx].blocks[bb_idx];
            for occ in list {
                let call = IrInst::Call {
                    dst: occ.live_out,
                    func: helper_id,
                    args: occ.live_ins,
                    site_id: None,
                };
                bb.insts.splice(occ.start..occ.end, std::iter::once(call));
            }
        }
        // Only rescan the functions that were modified by this outlining step and update the
        // persistent global candidate map incrementally.
        let rescanned: Vec<FnCandidateMap> =
            crate::parallel::par_map_indexed(&touched_fns, |_, &fid| {
                collect_fn_candidates(
                    program,
                    fid,
                    has_overlays,
                    hot_fn[fid],
                    &loop_blocks[fid],
                    outline_in_speed,
                )
            });
        for (fid, cands) in touched_fns.into_iter().zip(rescanned) {
            for old_key in std::mem::take(&mut per_fn_keys[fid]) {
                if let std::collections::hash_map::Entry::Occupied(mut occ) =
                    global_candidates.entry(old_key)
                {
                    let entry = occ.get_mut();
                    if let Some((_, _, old_occs)) = entry.by_fn.remove(&fid) {
                        entry.total_count -= old_occs.len();
                    }
                    if entry.by_fn.is_empty() {
                        occ.remove();
                    }
                }
            }
            let keys = &mut per_fn_keys[fid];
            keys.reserve(cands.len());
            for (cand_key, (est_bytes, helper_body_bytes, fn_occs)) in cands {
                if fn_occs.is_empty() {
                    continue;
                }
                let count = fn_occs.len();
                keys.push(cand_key.clone());
                let entry = global_candidates
                    .entry(cand_key)
                    .or_insert_with(|| GlobalCandidate {
                        by_fn: BTreeMap::new(),
                        total_count: 0,
                    });
                entry.total_count += count;
                entry
                    .by_fn
                    .insert(fid, (est_bytes, helper_body_bytes, fn_occs));
            }
        }
    }

    helper_count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;

    #[test]
    fn outlines_repeated_cold_semantic_arithmetic_and_verifies_ssa() {
        let make_fn = |id: u32, name: &str| -> IrFunction {
            IrFunction {
                id,
                name: name.to_string(),
                is_pub: true,
                inline_hint: InlineHint::Auto,
                is_hot: false,
                branch_hints: Default::default(),
                unroll_hints: Default::default(),
                param_count: 2,
                locals: vec![
                    LocalSlot::new(0, "a".into(), IrType::Int(IntType::U8), false),
                    LocalSlot::new(1, "b".into(), IrType::Int(IntType::U8), false),
                ],
                ret_ty: IrType::Int(IntType::U8),
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                allow_regs: Vec::new(),
                requires_banks: Vec::new(),
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: HashMap::new(),
                blocks: vec![BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: IrType::Int(IntType::U8),
                            val: 3,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Add,
                            mode: ArithMode::Saturating,
                            ty: IrType::Int(IntType::U8),
                            lhs: 0,
                            rhs: 1,
                            site_id: 1,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Saturating,
                            ty: IrType::Int(IntType::U8),
                            lhs: 3,
                            rhs: 2,
                            site_id: 2,
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Add,
                            mode: ArithMode::Saturating,
                            ty: IrType::Int(IntType::U8),
                            lhs: 4,
                            rhs: 0,
                            site_id: 3,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::BitXor,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(IntType::U8),
                            lhs: 5,
                            rhs: 2,
                            site_id: 4,
                        },
                    ],
                    term: Terminator::Return(Some(6)),
                }],
                next_val: 7,
                ..Default::default()
            }
        };

        let mut prog = IrProgram {
            functions: vec![
                make_fn(0, "cold_a"),
                make_fn(1, "cold_b"),
                make_fn(2, "cold_c"),
            ],
            ..Default::default()
        };
        let helpers = outline_semantic_mir(&mut prog);
        assert_eq!(helpers, 1, "expected 1 semantic MIR helper");
        assert_eq!(prog.functions.len(), 4);
        assert_eq!(prog.functions[3].name, "__aun_mir_out_0");
        verify_program(&prog).expect("outlined MIR program must pass SSA verification");
    }

    #[test]
    fn issue1008_skips_hot_functions_and_wide_speed_targets() {
        let make_fn = |id: u32, name: &str, is_hot: bool| -> IrFunction {
            IrFunction {
                id,
                name: name.to_string(),
                is_pub: true,
                inline_hint: InlineHint::Auto,
                is_hot,
                branch_hints: Default::default(),
                unroll_hints: Default::default(),
                param_count: 2,
                locals: vec![
                    LocalSlot::new(0, "a".into(), IrType::Int(IntType::U8), false),
                    LocalSlot::new(1, "b".into(), IrType::Int(IntType::U8), false),
                ],
                ret_ty: IrType::Int(IntType::U8),
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                allow_regs: Vec::new(),
                requires_banks: Vec::new(),
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: HashMap::new(),
                blocks: vec![BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: IrType::Int(IntType::U8),
                            val: 3,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Add,
                            mode: ArithMode::Saturating,
                            ty: IrType::Int(IntType::U8),
                            lhs: 0,
                            rhs: 1,
                            site_id: 1,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Saturating,
                            ty: IrType::Int(IntType::U8),
                            lhs: 3,
                            rhs: 2,
                            site_id: 2,
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Add,
                            mode: ArithMode::Saturating,
                            ty: IrType::Int(IntType::U8),
                            lhs: 4,
                            rhs: 0,
                            site_id: 3,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::BitXor,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(IntType::U8),
                            lhs: 5,
                            rhs: 2,
                            site_id: 4,
                        },
                    ],
                    term: Terminator::Return(Some(6)),
                }],
                next_val: 7,
                ..Default::default()
            }
        };

        // 1. Even on 8-bit Z80, `#[hot]` functions are never outlined.
        let mut hot_prog = IrProgram {
            functions: vec![
                make_fn(0, "hot_a", true),
                make_fn(1, "hot_b", true),
                make_fn(2, "hot_c", true),
            ],
            ..Default::default()
        };
        assert_eq!(
            outline_semantic_mir_with_config(&mut hot_prog, &OptConfig::z80()),
            0,
            "#[hot] functions must never be MIR-outlined"
        );

        // 2. Wide 16/32-bit targets (e.g. M68k) do not MIR-outline under default `OptGoal::Speed`.
        let mut m68k_prog = IrProgram {
            opt_goal: OptGoal::Speed,
            functions: vec![
                make_fn(0, "speed_a", false),
                make_fn(1, "speed_b", false),
                make_fn(2, "speed_c", false),
            ],
            ..Default::default()
        };
        assert_eq!(
            outline_semantic_mir_with_config(&mut m68k_prog, &OptConfig::m68k()),
            0,
            "wide targets must not MIR-outline under OptGoal::Speed"
        );
    }
}
