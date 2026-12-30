//! MCS-51 / WCH CH559 memory layout, pointer-space inference, and *Uchiguri* frame allocator.

mod xdata;
use aun_ir::*;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PtrSpace {
    Data,
    IData,
    XData,
    Code,
    Mixed,
}

impl PtrSpace {
    pub fn from_addr_space(s: IrAddrSpace) -> Self {
        match s {
            IrAddrSpace::Data | IrAddrSpace::DirectPage => Self::Data,
            IrAddrSpace::IData => Self::IData,
            IrAddrSpace::XData | IrAddrSpace::Flat | IrAddrSpace::Ram | IrAddrSpace::StateFrame => {
                Self::XData
            }
            IrAddrSpace::Code | IrAddrSpace::SramCode => Self::Code,
        }
    }

    pub fn join(self, other: Self) -> Self {
        if self == other { self } else { Self::Mixed }
    }

    pub fn tag_id(self) -> u8 {
        match self {
            Self::Data | Self::IData => 1,
            Self::XData => 2,
            Self::Code => 3,
            Self::Mixed => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotRegion {
    Data(u8),
    IData(u8),
    XData(u16),
}

#[derive(Debug, Clone)]
pub struct GlobalAlloc {
    pub global_id: u32,
    pub space: PtrSpace,
    pub addr: u16,
    pub size: u16,
    pub rom_label: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InitSpan {
    pub dst_addr: u16,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroSpan {
    pub dst_addr: u16,
    pub len: u16,
}

/// Coalesces compiler-allocated global intervals `(start, end, needs_zero)` into minimal
/// zero-fill spans. Contiguous globals collapse into a single span trimmed to the first and
/// last global requiring zero-initialization so leading/trailing initialized data is skipped,
/// interleaved BSS/initialized globals emit one bulk fill before `*_inits` copies run, and
/// fixed-address or unallocated holes are never touched.
fn build_zero_spans(mut intervals: Vec<(u32, u32, bool)>) -> Vec<ZeroSpan> {
    intervals.sort_unstable_by_key(|&(s, e, _)| (s, e));
    let mut out = Vec::new();
    let mut i = 0;
    while i < intervals.len() {
        let mut cluster_end = intervals[i].1;
        let mut first_z: Option<u32> = intervals[i].2.then_some(intervals[i].0);
        let mut last_z: Option<u32> = intervals[i].2.then_some(intervals[i].1);
        i += 1;
        while i < intervals.len() && intervals[i].0 <= cluster_end {
            let (s, e, z) = intervals[i];
            if e > cluster_end {
                cluster_end = e;
            }
            if z {
                first_z.get_or_insert(s);
                last_z = Some(last_z.map_or(e, |prev| prev.max(e)));
            }
            i += 1;
        }
        if let (Some(s), Some(e)) = (first_z, last_z)
            && e > s
        {
            out.push(ZeroSpan {
                dst_addr: s as u16,
                len: (e - s) as u16,
            });
        }
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct ReentrantFrame {
    pub data_base: u8,
    pub data_size: u16,
    pub xdata_base: u16,
    pub xdata_size: u16,
    pub extra_tags: Vec<SlotRegion>,
}

impl ReentrantFrame {
    pub fn total_bytes(&self) -> u16 {
        self.data_size + self.xdata_size + self.extra_tags.len() as u16
    }
}

#[derive(Debug, Clone)]
pub struct Mcs51Layout {
    pub data_start: u8,
    pub data_end: u8,
    pub sp_init: u8,
    pub max_stack_bytes: u16,
    pub xdata_start: u16,
    pub xdata_end: u16,
    pub code_start: u16,
    pub code_end: u16,
    pub globals: Vec<GlobalAlloc>,
    pub data_zeros: Vec<ZeroSpan>,
    pub xdata_zeros: Vec<ZeroSpan>,
    pub data_inits: Vec<InitSpan>,
    pub xdata_inits: Vec<InitSpan>,
    /// `(func_id, slot_id) -> SlotRegion`
    pub slot_locs: HashMap<(u32, SlotId), SlotRegion>,
    /// `(func_id, slot_id) -> optional Data address for 1B PtrSpace tag when Mixed`
    pub slot_ptr_tags: HashMap<(u32, SlotId), SlotRegion>,
    /// `(func_id, val_id) -> SlotRegion`
    pub val_locs: HashMap<(u32, ValueId), SlotRegion>,
    /// `(func_id, val_id) -> optional 1B PtrSpace tag when Mixed`
    pub val_ptr_tags: HashMap<(u32, ValueId), SlotRegion>,
    /// `(func_id, val_id) -> static PtrSpace` (exact unless `Mixed`)
    pub val_ptr_spaces: HashMap<(u32, ValueId), PtrSpace>,
    /// `(func_id, slot_id) -> static PtrSpace` (exact unless `Mixed`)
    pub slot_ptr_spaces: HashMap<(u32, SlotId), PtrSpace>,
    /// Dedicated frame extents for `#[reentrant]` functions (saved/restored on `IStack`).
    pub reentrant_frames: HashMap<u32, ReentrantFrame>,
    /// Call-graph reachable functions per root (`None` = main, `Some(id)` = ISR)
    pub fn_callees: Vec<Vec<usize>>,
}

impl Mcs51Layout {
    pub fn global(&self, id: u32) -> &GlobalAlloc {
        &self.globals[id as usize]
    }
}

fn collect_reachable(roots: &[usize], callees: &[Vec<usize>]) -> HashSet<usize> {
    let mut visited = HashSet::new();
    let mut stack: Vec<usize> = roots.to_vec();
    while let Some(u) = stack.pop() {
        if !visited.insert(u) {
            continue;
        }
        for &v in &callees[u] {
            if !visited.contains(&v) {
                stack.push(v);
            }
        }
    }
    visited
}

fn check_acyclic_and_topo(
    nodes: &HashSet<usize>,
    callees: &[Vec<usize>],
    program: &IrProgram,
) -> Result<Vec<usize>, String> {
    let mut state: HashMap<usize, u8> = HashMap::new(); // 0=unvisited, 1=visiting, 2=done
    let mut order = Vec::new();
    fn dfs(
        u: usize,
        nodes: &HashSet<usize>,
        callees: &[Vec<usize>],
        program: &IrProgram,
        state: &mut HashMap<usize, u8>,
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        state.insert(u, 1);
        for &v in &callees[u] {
            if !nodes.contains(&v) {
                continue;
            }
            match state.get(&v).copied().unwrap_or(0) {
                1 => {
                    if !program.functions[v].is_reentrant {
                        return Err(format!(
                            "non-reentrant recursion involving `{}` is rejected on MCS-51",
                            program.functions[v].name
                        ));
                    }
                }
                0 => dfs(v, nodes, callees, program, state, order)?,
                _ => {}
            }
        }
        state.insert(u, 2);
        order.push(u);
        Ok(())
    }
    let mut sorted: Vec<usize> = nodes.iter().copied().collect();
    sorted.sort_unstable();
    for u in sorted {
        if state.get(&u).copied().unwrap_or(0) == 0 {
            dfs(u, nodes, callees, program, &mut state, &mut order)?;
        }
    }
    order.reverse(); // callers before callees
    Ok(order)
}

fn is_ptr_like_ty(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Ref { .. } | IrType::Slice { .. } | IrType::ConstSlice(_)
    )
}

type PtrSpaceMaps = (
    HashMap<(u32, ValueId), PtrSpace>,
    HashMap<(u32, SlotId), PtrSpace>,
);

fn infer_ptr_spaces(
    program: &IrProgram,
    global_spaces: &[PtrSpace],
    slot_spaces: &HashMap<(u32, SlotId), SlotRegion>,
) -> PtrSpaceMaps {
    let mut val_sp: HashMap<(u32, ValueId), PtrSpace> = HashMap::new();
    let mut slot_sp: HashMap<(u32, SlotId), PtrSpace> = HashMap::new();

    // Pre-collect address-taken functions for `CallIndirect` pointer-space propagation.
    let mut addr_taken_fns: Vec<u32> = Vec::new();
    let mut has_addr_taken_extern = false;
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrFn { target, .. } = inst {
                    match *target {
                        aun_ir::IrFnTarget::Fn(cid) => {
                            if !addr_taken_fns.contains(&cid) {
                                addr_taken_fns.push(cid);
                            }
                        }
                        aun_ir::IrFnTarget::Extern(_) => {
                            has_addr_taken_extern = true;
                        }
                    }
                }
            }
        }
    }

    let join_val =
        |map: &mut HashMap<(u32, ValueId), PtrSpace>, k: (u32, ValueId), sp: PtrSpace| -> bool {
            match map.get(&k).copied() {
                Some(cur) => {
                    let next = cur.join(sp);
                    if next != cur {
                        map.insert(k, next);
                        true
                    } else {
                        false
                    }
                }
                None => {
                    map.insert(k, sp);
                    true
                }
            }
        };
    let join_slot =
        |map: &mut HashMap<(u32, SlotId), PtrSpace>, k: (u32, SlotId), sp: PtrSpace| -> bool {
            match map.get(&k).copied() {
                Some(cur) => {
                    let next = cur.join(sp);
                    if next != cur {
                        map.insert(k, next);
                        true
                    } else {
                        false
                    }
                }
                None => {
                    map.insert(k, sp);
                    true
                }
            }
        };

    let mut addr_of_slot: HashMap<(u32, ValueId), SlotId> = HashMap::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrLocal { dst, slot } = inst {
                    addr_of_slot.insert((f.id, *dst), *slot);
                }
            }
        }
    }

    for _ in 0..32 {
        let mut changed = false;
        for f in &program.functions {
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrGlobal { dst, global } => {
                            let sp = global_spaces[*global as usize];
                            changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                        }
                        IrInst::AddrLocal { dst, slot } => {
                            let sp = match slot_spaces.get(&(f.id, *slot)) {
                                Some(SlotRegion::Data(_)) => PtrSpace::Data,
                                Some(SlotRegion::IData(_)) => PtrSpace::IData,
                                Some(SlotRegion::XData(_)) => PtrSpace::XData,
                                None => PtrSpace::Data,
                            };
                            changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                        }
                        IrInst::FieldAddr { dst, base, .. }
                        | IrInst::IndexAddr { dst, base, .. }
                        | IrInst::PoolElemAddr {
                            dst,
                            pool_addr: base,
                            ..
                        } => {
                            if let Some(&sp) = val_sp.get(&(f.id, *base)) {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::MakeSlice { dst, ptr, .. } => {
                            if let Some(&sp) = val_sp.get(&(f.id, *ptr)) {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::SlicePtr { dst, slice, .. } => {
                            if let Some(&sp) = val_sp.get(&(f.id, *slice)) {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } if is_ptr_like_ty(from_ty) || is_ptr_like_ty(to_ty) => {
                            if let Some(&sp) = val_sp.get(&(f.id, *val)) {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } if program.type_size(from_ty) == 2 && program.type_size(to_ty) == 2 => {
                            if let Some(&sp) = val_sp.get(&(f.id, *val)) {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::LoadLocal { dst, slot, ty }
                            if is_ptr_like_ty(ty) || program.type_size(ty) == 2 =>
                        {
                            if let Some(&sp) = slot_sp.get(&(f.id, *slot)) {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::StoreLocal { slot, val, ty }
                            if is_ptr_like_ty(ty) || program.type_size(ty) == 2 =>
                        {
                            if let Some(&sp) = val_sp.get(&(f.id, *val)) {
                                changed |= join_slot(&mut slot_sp, (f.id, *slot), sp);
                            }
                        }
                        IrInst::LoadPtr { dst, addr, ty, .. }
                            if is_ptr_like_ty(ty) || program.type_size(ty) == 2 =>
                        {
                            if let Some(&slot) = addr_of_slot.get(&(f.id, *addr))
                                && let Some(&sp) = slot_sp.get(&(f.id, slot))
                            {
                                changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                            }
                        }
                        IrInst::StorePtr { addr, val, ty, .. }
                            if is_ptr_like_ty(ty) || program.type_size(ty) == 2 =>
                        {
                            if let Some(&slot) = addr_of_slot.get(&(f.id, *addr))
                                && let Some(&sp) = val_sp.get(&(f.id, *val))
                            {
                                changed |= join_slot(&mut slot_sp, (f.id, slot), sp);
                            }
                        }
                        IrInst::Phi { dst, incoming, ty }
                            if is_ptr_like_ty(ty) || program.type_size(ty) == 2 =>
                        {
                            for (_, v) in incoming {
                                if let Some(&sp) = val_sp.get(&(f.id, *v)) {
                                    changed |= join_val(&mut val_sp, (f.id, *dst), sp);
                                }
                            }
                        }
                        IrInst::Call {
                            dst,
                            func: cid,
                            args,
                            ..
                        } => {
                            for (pi, &av) in args.iter().enumerate() {
                                if let Some(&sp) = val_sp.get(&(f.id, av)) {
                                    changed |= join_slot(&mut slot_sp, (*cid, pi as SlotId), sp);
                                }
                            }
                            if let Some(d) = dst {
                                let callee = &program.functions[*cid as usize];
                                if is_ptr_like_ty(&callee.ret_ty) {
                                    for cbb in &callee.blocks {
                                        if let Terminator::Return(Some(rv)) = cbb.term
                                            && let Some(&sp) = val_sp.get(&(*cid, rv))
                                        {
                                            changed |= join_val(&mut val_sp, (f.id, *d), sp);
                                        }
                                    }
                                }
                            }
                        }
                        IrInst::StateTransition {
                            machine_addr,
                            machine_id,
                            ..
                        } => {
                            if let Some(&sp) = val_sp.get(&(f.id, *machine_addr)) {
                                let mdef = &program.machines[*machine_id as usize];
                                for st in &mdef.states {
                                    if let Some(eid) = st.on_enter {
                                        changed |= join_slot(&mut slot_sp, (eid, 0), sp);
                                    }
                                    if let Some(xid) = st.on_exit {
                                        changed |= join_slot(&mut slot_sp, (xid, 0), sp);
                                    }
                                }
                            }
                        }
                        IrInst::StateDispatch {
                            dst,
                            machine_addr,
                            machine_id,
                            method,
                            args,
                        } => {
                            let mdef = &program.machines[*machine_id as usize];
                            for st in &mdef.states {
                                if let Some(&cid) = st.methods.get(method) {
                                    if let Some(&sp) = val_sp.get(&(f.id, *machine_addr)) {
                                        changed |= join_slot(&mut slot_sp, (cid, 0), sp);
                                    }
                                    for (ai, &av) in args.iter().enumerate() {
                                        if let Some(&sp) = val_sp.get(&(f.id, av)) {
                                            changed |= join_slot(
                                                &mut slot_sp,
                                                (cid, (ai + 1) as SlotId),
                                                sp,
                                            );
                                        }
                                    }
                                    if let Some(d) = dst {
                                        let callee = &program.functions[cid as usize];
                                        if is_ptr_like_ty(&callee.ret_ty) {
                                            for cbb in &callee.blocks {
                                                if let Terminator::Return(Some(rv)) = cbb.term
                                                    && let Some(&sp) = val_sp.get(&(cid, rv))
                                                {
                                                    changed |=
                                                        join_val(&mut val_sp, (f.id, *d), sp);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        IrInst::CallIndirect { dst, args, sig, .. } => {
                            for &cid in &addr_taken_fns {
                                let callee = &program.functions[cid as usize];
                                if callee.param_count != args.len() {
                                    continue;
                                }
                                for (ai, &(av, _)) in args.iter().enumerate() {
                                    if let Some(&sp) = val_sp.get(&(f.id, av)) {
                                        changed |= join_slot(&mut slot_sp, (cid, ai as SlotId), sp);
                                    }
                                }
                                if let Some(d) = dst
                                    && is_ptr_like_ty(&callee.ret_ty)
                                {
                                    for cbb in &callee.blocks {
                                        if let Terminator::Return(Some(rv)) = cbb.term
                                            && let Some(&sp) = val_sp.get(&(cid, rv))
                                        {
                                            changed |= join_val(&mut val_sp, (f.id, *d), sp);
                                        }
                                    }
                                }
                            }
                            if let Some(d) = dst
                                && has_addr_taken_extern
                                && sig.is_some_and(|sid| {
                                    program.fn_ptr_sigs[sid as usize]
                                        .ret
                                        .as_ref()
                                        .is_some_and(|(rty, _)| is_ptr_like_ty(rty))
                                })
                            {
                                changed |= join_val(&mut val_sp, (f.id, *d), PtrSpace::Mixed);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (val_sp, slot_sp)
}

/// Intra-function CFG liveness coloring for non-escaped, non-parameter `Data`-eligible
/// `LocalSlot`s (`locals[param_count..]`).
///
/// Parameters (`0..param_count`) keep distinct non-overlapping offsets `0..param_end`
/// because callers copy arguments directly into `slot_loc(callee, 0..param_count)`.
/// Non-parameter scalar locals that are never simultaneously live reuse the same IRAM
/// byte offsets, dramatically shrinking per-function `Data` frames (e.g. AES / USB / BLE).
fn color_data_locals(
    program: &IrProgram,
    func: &IrFunction,
    escaped: &[bool],
    demote_non_scalars: bool,
) -> (HashMap<SlotId, (bool, u16)>, u16, u16) {
    let n_locals = func.locals.len();
    let n_blocks = func.blocks.len();
    let mut result: HashMap<SlotId, (bool, u16)> = HashMap::new();
    let mut d_off = 0u16;
    let mut x_off = 0u16;

    // Collect any local whose address is taken via `AddrLocal` (even if `escaped_locals()`
    // treats direct LoadPtr/StorePtr as non-escaping): such locals are accessed indirectly
    // and must keep dedicated non-overlapping offsets.
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                addr_taken.insert(*slot);
            }
        }
    }

    // 1. Place parameters, addr-taken Data locals, and XData locals first.
    let mut colorable_locals: Vec<(usize, SlotId, u16)> = Vec::new();
    for (si, sl) in func.locals.iter().enumerate() {
        let sz = program.type_size(&sl.ty).max(1);
        let esc = escaped.get(si).copied().unwrap_or(false);
        let explicit_xdata = sl.space.as_deref().is_some_and(|sp_name| {
            program.target.as_ref().is_some_and(|t| {
                t.spaces
                    .iter()
                    .any(|sd| sd.name == sp_name && sd.kind == IrAddrSpace::XData)
            })
        });
        let demoted = demote_non_scalars
            && (matches!(sl.ty, IrType::Array { .. } | IrType::Struct(_))
                || (sz >= 4 && si >= func.param_count));
        let is_data_eligible = !explicit_xdata
            && !demoted
            && !esc
            && sz <= 4
            && !matches!(
                sl.ty,
                IrType::Machine(_) | IrType::Pool { .. } | IrType::Queue { .. }
            );
        if !is_data_eligible {
            result.insert(sl.id, (false, x_off));
            x_off += sz;
        } else if si < func.param_count || addr_taken.contains(&sl.id) {
            result.insert(sl.id, (true, d_off));
            d_off += sz;
        } else {
            colorable_locals.push((si, sl.id, sz));
        }
    }

    if colorable_locals.is_empty() || n_blocks == 0 {
        for (_, sid, sz) in colorable_locals {
            result.insert(sid, (true, d_off));
            d_off += sz;
        }
        return (result, d_off, x_off);
    }

    let slot_to_idx: HashMap<SlotId, usize> = func
        .locals
        .iter()
        .enumerate()
        .map(|(i, sl)| (sl.id, i))
        .collect();
    let colorable_set: HashSet<usize> = colorable_locals.iter().map(|&(si, _, _)| si).collect();

    // 2. CFG backward liveness on `LoadLocal` / `StoreLocal` for colorable locals.
    let cfg = aun_ir::cfg::Cfg::build(func);
    let bid_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut use_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut def_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut referenced: HashSet<usize> = HashSet::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&si) = slot_to_idx.get(slot)
                        && colorable_set.contains(&si)
                    {
                        referenced.insert(si);
                        if !def_sets[bi].contains(&si) {
                            use_sets[bi].insert(si);
                        }
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&si) = slot_to_idx.get(slot)
                        && colorable_set.contains(&si)
                    {
                        referenced.insert(si);
                        def_sets[bi].insert(si);
                    }
                }
                _ => {}
            }
        }
    }

    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blocks).rev() {
            let mut new_out = HashSet::new();
            for &succ_bid in cfg.succs(func.blocks[bi].id) {
                if let Some(&succ_idx) = bid_to_idx.get(&succ_bid) {
                    new_out.extend(live_in[succ_idx].iter().copied());
                }
            }
            let mut new_in = use_sets[bi].clone();
            for &s in &new_out {
                if !def_sets[bi].contains(&s) {
                    new_in.insert(s);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
    }

    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n_locals];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        for inst in bb.insts.iter().rev() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&si) = slot_to_idx.get(slot)
                        && colorable_set.contains(&si)
                    {
                        for &other in &live {
                            if other != si {
                                adj[si].insert(other);
                                adj[other].insert(si);
                            }
                        }
                        live.remove(&si);
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&si) = slot_to_idx.get(slot)
                        && colorable_set.contains(&si)
                    {
                        for &other in &live {
                            if other != si {
                                adj[si].insert(other);
                                adj[other].insert(si);
                            }
                        }
                        live.insert(si);
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Greedy byte-offset packing for referenced colorable locals; dead locals get offset 0.
    let mut sizes = vec![0u16; n_locals];
    let mut active: Vec<(usize, SlotId, u16)> = Vec::new();
    for (si, sid, sz) in colorable_locals {
        sizes[si] = sz;
        if referenced.contains(&si) {
            active.push((si, sid, sz));
        } else {
            result.insert(sid, (true, 0));
        }
    }
    active.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| adj[b.0].len().cmp(&adj[a.0].len()))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut assigned: HashMap<usize, u16> = HashMap::new();
    let mut max_end = 0u16;
    for (si, sid, sz) in active {
        let mut blocked: Vec<(u16, u16)> = Vec::new();
        for &nbr in &adj[si] {
            if let Some(&n_off) = assigned.get(&nbr) {
                blocked.push((n_off, n_off + sizes[nbr]));
            }
        }
        blocked.sort_unstable();
        let mut off = 0u16;
        for (bs, be) in blocked {
            if off + sz <= bs {
                break;
            }
            if off < be {
                off = be;
            }
        }
        assigned.insert(si, off);
        max_end = max_end.max(off + sz);
        result.insert(sid, (true, d_off + off));
    }

    (result, d_off + max_end, x_off)
}

/// Intra-function SSA liveness interval coloring for `ValueId` slots.
///
/// Computes exact CFG backward liveness (`live_in`/`live_out`) and interference
/// between `ValueId`s, then packs non-interfering `Data` (`<= 4B`) and `XData`
/// (`> 4B`) temporaries into minimal byte offsets so normal functions fit in
/// 128 B IRAM (`Data`) instead of spilling their frames to `XData`.
fn color_ssa_values(
    func: &IrFunction,
    vsizes: &[u16],
    d_base_off: u16,
    x_base_off: u16,
) -> (HashMap<ValueId, (bool, u16)>, u16, u16) {
    let n_vals = vsizes.len();
    let n_blocks = func.blocks.len();
    if n_vals == 0 || n_blocks == 0 {
        return (HashMap::new(), d_base_off, x_base_off);
    }

    let cfg = aun_ir::cfg::Cfg::build(func);
    let bid_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut use_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut def_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];

    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|u| {
                let ui = u as usize;
                if ui < n_vals && !def_sets[bi].contains(&ui) {
                    use_sets[bi].insert(ui);
                }
            });
            if let Some(d) = inst.dst() {
                let di = d as usize;
                if di < n_vals {
                    def_sets[bi].insert(di);
                }
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                let vi = v as usize;
                if vi < n_vals && !def_sets[bi].contains(&vi) {
                    use_sets[bi].insert(vi);
                }
            }
            _ => {}
        }
    }

    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blocks).rev() {
            let mut new_out = HashSet::new();
            for &succ_bid in cfg.succs(func.blocks[bi].id) {
                if let Some(&succ_idx) = bid_to_idx.get(&succ_bid) {
                    new_out.extend(live_in[succ_idx].iter().copied());
                }
            }
            let mut new_in = use_sets[bi].clone();
            for &v in &new_out {
                if !def_sets[bi].contains(&v) {
                    new_in.insert(v);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
    }

    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n_vals];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                let vi = v as usize;
                if vi < n_vals {
                    live.insert(vi);
                }
            }
            _ => {}
        }
        for inst in bb.insts.iter().rev() {
            // Mark `dst` as interfering with all operands of `inst` too so multi-byte
            // byte-by-byte ops never suffer partial overlap between dst and src.
            inst.for_each_use(|u| {
                let ui = u as usize;
                if ui < n_vals {
                    live.insert(ui);
                }
            });
            if let Some(d) = inst.dst() {
                let di = d as usize;
                if di < n_vals {
                    for &other in &live {
                        if other != di {
                            adj[di].insert(other);
                            adj[other].insert(di);
                        }
                    }
                    live.remove(&di);
                }
            }
        }
    }

    let pack_space = |candidates: &mut Vec<usize>, base_off: u16| -> (Vec<(usize, u16)>, u16) {
        candidates.sort_by(|&a, &b| {
            vsizes[b]
                .cmp(&vsizes[a])
                .then_with(|| adj[b].len().cmp(&adj[a].len()))
                .then_with(|| a.cmp(&b))
        });
        let mut assigned: HashMap<usize, u16> = HashMap::new();
        let mut max_end = 0u16;
        let mut out = Vec::with_capacity(candidates.len());
        for &v in candidates.iter() {
            let sz = vsizes[v];
            let mut blocked: Vec<(u16, u16)> = Vec::new();
            for &nbr in &adj[v] {
                if let Some(&n_off) = assigned.get(&nbr) {
                    blocked.push((n_off, n_off + vsizes[nbr]));
                }
            }
            blocked.sort_unstable();
            let mut off = 0u16;
            for (bs, be) in blocked {
                if off + sz <= bs {
                    break;
                }
                if off < be {
                    off = be;
                }
            }
            assigned.insert(v, off);
            max_end = max_end.max(off + sz);
            out.push((v, base_off + off));
        }
        (out, base_off + max_end)
    };

    let mut data_vals = Vec::new();
    let mut xdata_vals = Vec::new();
    for (vi, &vsz) in vsizes.iter().enumerate() {
        if vsz == 0 {
            continue;
        }
        if vsz <= 4 {
            data_vals.push(vi);
        } else {
            xdata_vals.push(vi);
        }
    }

    let (d_assigned, d_end) = pack_space(&mut data_vals, d_base_off);
    let (x_assigned, x_end) = pack_space(&mut xdata_vals, x_base_off);

    let mut result = HashMap::with_capacity(d_assigned.len() + x_assigned.len());
    for (v, off) in d_assigned {
        result.insert(v as ValueId, (true, off));
    }
    for (v, off) in x_assigned {
        result.insert(v as ValueId, (false, off));
    }
    (result, d_end, x_end)
}

/// Collects `LoadLocal { dst, slot, ty }` values whose uses are all `IrInst::Call`
/// arguments and whose source `slot` is guaranteed unmodified between the load and
/// its call use(s), so `Call` can copy directly from `slot` into callee parameter
/// slots without allocating a caller temporary (#230).
pub(crate) fn collect_direct_call_load_locals(
    program: &IrProgram,
    func: &IrFunction,
) -> HashMap<ValueId, SlotId> {
    let mut written_slots: HashSet<SlotId> = HashSet::new();
    let mut escaped_slots: HashSet<SlotId> = HashSet::new();
    let mut total_uses: HashMap<ValueId, u32> = HashMap::new();
    let mut call_uses: HashMap<ValueId, Vec<(usize, usize, u16)>> = HashMap::new();
    let mut load_defs: Vec<(ValueId, SlotId, u16, usize, usize)> = Vec::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadLocal { dst, slot, ty } => {
                    load_defs.push((*dst, *slot, program.type_size(ty), bi, ii));
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                IrInst::AddrLocal { slot, .. } => {
                    escaped_slots.insert(*slot);
                }
                IrInst::Call {
                    func: cid, args, ..
                } => {
                    let callee = &program.functions[*cid as usize];
                    for (pi, &av) in args.iter().enumerate() {
                        let psz = program.type_size(&callee.locals[pi].ty);
                        call_uses.entry(av).or_default().push((bi, ii, psz));
                    }
                }
                _ => {}
            }
            inst.for_each_use(|u| {
                *total_uses.entry(u).or_insert(0) += 1;
            });
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *total_uses.entry(v).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    let is_mem_clobber = |inst: &IrInst| {
        matches!(
            inst,
            IrInst::StorePtr { .. }
                | IrInst::Call { .. }
                | IrInst::ExternCall { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::InlineAsm(_)
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. }
        )
    };

    let mut result = HashMap::new();
    for (dst, slot, load_sz, def_bi, def_ii) in load_defs {
        let Some(uses) = call_uses.get(&dst) else {
            continue;
        };
        if uses.len() as u32 != total_uses.get(&dst).copied().unwrap_or(0) {
            continue;
        }
        if !uses.iter().all(|&(_, _, psz)| psz == load_sz) {
            continue;
        }
        let is_immutable = !written_slots.contains(&slot) && !escaped_slots.contains(&slot);
        if is_immutable {
            result.insert(dst, slot);
            continue;
        }
        if !uses
            .iter()
            .all(|&(ubi, uii, _)| ubi == def_bi && uii > def_ii)
        {
            continue;
        }
        let max_uii = uses.iter().map(|&(_, uii, _)| uii).max().unwrap();
        let is_escaped = escaped_slots.contains(&slot);
        let bb = &func.blocks[def_bi];
        let clean = ((def_ii + 1)..max_uii).all(|k| {
            let inst = &bb.insts[k];
            if matches!(inst, IrInst::StoreLocal { slot: s2, .. } if *s2 == slot) {
                return false;
            }
            if is_escaped && is_mem_clobber(inst) {
                return false;
            }
            true
        });
        if clean {
            result.insert(dst, slot);
        }
    }
    result
}

pub fn val_byte_sizes(program: &IrProgram, func: &IrFunction) -> Vec<u16> {
    let mut sizes = vec![0u16; func.next_val as usize];
    let mut set = |v: ValueId, sz: u16| {
        if let Some(slot) = sizes.get_mut(v as usize) {
            *slot = (*slot).max(sz);
        }
    };
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, ty, .. } => set(*dst, program.type_size(ty)),
                IrInst::ConstBool { dst, .. } => set(*dst, 1),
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
                    set(*dst, sz);
                }
                IrInst::UnOp { dst, ty, .. } => set(*dst, program.type_size(ty)),
                IrInst::Cast { dst, to_ty, .. } => set(*dst, program.type_size(to_ty)),
                IrInst::FixedInt { dst, base, .. } => set(*dst, base.byte_size()),
                IrInst::LoadLocal { dst, ty, .. } | IrInst::LoadPtr { dst, ty, .. } => {
                    set(*dst, program.type_size(ty));
                }
                IrInst::AddrLocal { dst, .. }
                | IrInst::AddrGlobal { dst, .. }
                | IrInst::AddrFn { dst, .. }
                | IrInst::FieldAddr { dst, .. }
                | IrInst::IndexAddr { dst, .. }
                | IrInst::SlicePtr { dst, .. }
                | IrInst::SliceLen { dst, .. }
                | IrInst::PoolElemAddr { dst, .. } => set(*dst, 2),
                IrInst::MakeSlice { dst, ty, .. } => set(*dst, program.type_size(ty)),
                IrInst::StateTag { dst, .. }
                | IrInst::PoolAlloc { dst, .. }
                | IrInst::QueuePush { dst, .. }
                | IrInst::QueuePop { dst, .. }
                | IrInst::QueueIsEmpty { dst, .. }
                | IrInst::QueueLen { dst, .. }
                | IrInst::PortIn { dst, .. }
                | IrInst::PortBitIn { dst, .. } => set(*dst, 1),
                IrInst::Call {
                    dst: Some(d),
                    func: cid,
                    ..
                } => {
                    set(
                        *d,
                        program.type_size(&program.functions[*cid as usize].ret_ty),
                    );
                }
                IrInst::ExternCall {
                    dst: Some(d),
                    extern_fn,
                    ..
                } => {
                    let sz = program.externs[*extern_fn as usize]
                        .ret
                        .as_ref()
                        .map_or(0, |(t, _)| program.type_size(t));
                    set(*d, sz);
                }
                IrInst::CallIndirect {
                    dst: Some(d),
                    sig: Some(sig_id),
                    ..
                } => {
                    let sz = program.fn_ptr_sigs[*sig_id as usize]
                        .ret
                        .as_ref()
                        .map_or(0, |(t, _)| program.type_size(t));
                    set(*d, sz);
                }
                IrInst::StateDispatch {
                    dst: Some(d),
                    machine_id,
                    method,
                    ..
                } => {
                    let mdef = &program.machines[*machine_id as usize];
                    let sz = mdef
                        .states
                        .iter()
                        .find_map(|s| s.methods.get(method))
                        .map_or(0, |&cid| {
                            program.type_size(&program.functions[cid as usize].ret_ty)
                        });
                    set(*d, sz);
                }
                IrInst::Phi { dst, ty, .. } => set(*dst, program.type_size(ty)),
                _ => {}
            }
        }
    }
    sizes
}

struct IrqTree<'a> {
    nodes: Vec<usize>,
    callees: &'a [Vec<usize>],
}

impl<'a> IrqTree<'a> {
    fn compute_call_graph_frames(
        &self,
        nodes_set: &HashSet<usize>,
        local_sizes: &[u16],
        program: &IrProgram,
    ) -> HashMap<usize, u16> {
        // Assign disjoint intervals to caller/callee chains and reuse intervals across siblings.
        // Returns start offset relative to region base for each function in `self.nodes`.
        let mut reaches: Vec<HashSet<usize>> = vec![HashSet::new(); program.functions.len()];
        for &u in self.nodes.iter().rev() {
            let mut r = HashSet::new();
            r.insert(u);
            for &v in &self.callees[u] {
                if nodes_set.contains(&v) && v != u {
                    r.insert(v);
                    let child_r: Vec<usize> = reaches[v].iter().copied().collect();
                    r.extend(child_r);
                }
            }
            reaches[u] = r;
        }
        // Assign bottom-up (leaves first) so hot leaf helpers get the lowest offsets
        // (fastest direct `Data` IRAM `0x08..0x7F`) while cold outer entry functions
        // spill first into `IData` / `XData` (#222).
        let mut assigned: HashMap<usize, (u16, u16)> = HashMap::new(); // fn -> (start, end)
        for &u in self.nodes.iter().rev() {
            let sz = local_sizes[u];
            let mut busy: Vec<(u16, u16)> = Vec::new();
            for &other in &self.nodes {
                if other == u {
                    continue;
                }
                if let Some(&range) = assigned.get(&other)
                    && (reaches[u].contains(&other) || reaches[other].contains(&u))
                {
                    busy.push(range);
                }
            }
            busy.sort_unstable();
            let mut pos = 0u16;
            for (s, e) in busy {
                if pos + sz <= s {
                    break;
                }
                if e > pos {
                    pos = e;
                }
            }
            assigned.insert(u, (pos, pos + sz));
        }
        assigned.into_iter().map(|(k, (s, _))| (k, s)).collect()
    }
}

pub fn compute_layout(
    program: &aun_ir::pipeline::PreparedIr,
    code_origin: u16,
) -> Result<Mcs51Layout, String> {
    let mut data_range = (0x08u16, 0x7Fu16);
    let mut idata_range = (0x80u16, 0xFFu16);
    let mut xdata_range = (0x0000u16, 0x17FFu16);
    let mut code_range = (code_origin, 0xEFFFu16);
    let mut named_xdata_ranges: HashMap<&str, (u16, u16)> = HashMap::new();
    let mut seen_data = false;
    let mut seen_idata = false;
    let mut seen_xdata = false;
    let mut seen_code = false;

    if let Some(t) = &program.target {
        for sp in &t.spaces {
            let (s, e) = (sp.start as u16, sp.end as u16);
            match sp.kind {
                IrAddrSpace::Data => {
                    if !seen_data || sp.name == "Data" {
                        data_range = (s.max(0x08), e.min(0x7F));
                        seen_data = true;
                    }
                }
                IrAddrSpace::IData => {
                    if !seen_idata || sp.name == "IData" {
                        idata_range = (s.max(0x80), e.min(0xFF));
                        seen_idata = true;
                    }
                }
                IrAddrSpace::XData => {
                    named_xdata_ranges.insert(sp.name.as_str(), (s, e));
                    if !seen_xdata || sp.name == "XData" {
                        xdata_range = (s, e);
                        seen_xdata = true;
                    }
                }
                IrAddrSpace::Code => {
                    if !seen_code || sp.name == "Code" {
                        code_range = (s.max(code_origin), e);
                        seen_code = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Reserve register bank 0 (0x00..=0x07) plus any bank used by `#[interrupt(..., using(N))]`.
    let mut reserved_banks = [false; 4];
    reserved_banks[0] = true;
    for f in &program.functions {
        if let Some(b) = f.isr_using
            && (b as usize) < 4
        {
            reserved_banks[b as usize] = true;
        }
    }
    let mut data_used = [false; 256];
    for (b, &used) in reserved_banks.iter().enumerate() {
        if used {
            data_used[b * 8..(b + 1) * 8].fill(true);
        }
    }
    data_used[(data_range.1 as usize + 1)..256].fill(true);

    // Check `#[space(Name)]` lookup helper.
    let space_kind_of = |name: &str| -> Option<IrAddrSpace> {
        program
            .target
            .as_ref()?
            .spaces
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.kind)
    };

    let mut global_allocs: Vec<GlobalAlloc> = Vec::with_capacity(program.globals.len());
    let mut data_global_intervals: Vec<(u32, u32, bool)> = Vec::new();
    let mut xdata_global_intervals: Vec<(u32, u32, bool)> = Vec::new();
    let mut data_inits = Vec::new();
    let mut xdata_inits = Vec::new();
    let mut xdata_used_intervals: Vec<(u32, u32)> = Vec::new();
    let mut xdata_ram_intervals: Vec<(u16, u16)> = Vec::new();

    // First pass: fixed-address & ROM/SFR/Bit globals.
    let mut pending_globals: Vec<usize> = Vec::new();
    for (gid, g) in program.globals.iter().enumerate() {
        let size = program.type_size(&g.ty).max(1);
        let req_space = g
            .space
            .as_deref()
            .and_then(&space_kind_of)
            .or_else(|| g.in_rom.then_some(IrAddrSpace::Code));

        global_allocs.push(GlobalAlloc {
            global_id: gid as u32,
            space: PtrSpace::XData,
            addr: 0,
            size,
            rom_label: None,
        });

        if g.is_extern {
            if let Some(fa) = g.fixed_addr {
                let sp = req_space.map_or(PtrSpace::XData, PtrSpace::from_addr_space);
                global_allocs[gid].space = sp;
                global_allocs[gid].addr = fa as u16;
            }
            continue;
        }

        if g.in_rom || req_space == Some(IrAddrSpace::Code) {
            global_allocs[gid].space = PtrSpace::Code;
            global_allocs[gid].rom_label = Some(format!("__aun_rom_g{gid}"));
            if let Some(fa) = g.fixed_addr {
                global_allocs[gid].addr = fa as u16;
            }
            continue;
        }

        if let Some(fa) = g.fixed_addr {
            let fa = fa as u16;
            let sp = req_space.map_or(PtrSpace::XData, PtrSpace::from_addr_space);
            global_allocs[gid].space = sp;
            global_allocs[gid].addr = fa;
            let has_nonzero_init = g.init.iter().any(|&b| b != 0);
            let needs_zero = !has_nonzero_init || g.init.len() < size as usize;
            match sp {
                PtrSpace::Data => {
                    for off in 0..size {
                        let a = fa as usize + off as usize;
                        if a >= 128 {
                            return Err(format!(
                                "Data global `{}` @ 0x{fa:02X} exceeds Data RAM",
                                g.name
                            ));
                        }
                        data_used[a] = true;
                    }
                    if !g.volatile {
                        data_global_intervals.push((
                            u32::from(fa),
                            u32::from(fa) + u32::from(size),
                            needs_zero,
                        ));
                    }
                    if has_nonzero_init {
                        data_inits.push(InitSpan {
                            dst_addr: fa,
                            bytes: g.init.clone(),
                        });
                    }
                }
                PtrSpace::XData => {
                    xdata_used_intervals.push((u32::from(fa), u32::from(fa) + u32::from(size)));
                    if !g.volatile && fa >= xdata_range.0 && fa <= xdata_range.1 {
                        xdata_ram_intervals.push((fa, fa.saturating_add(size)));
                    }
                    if !g.volatile {
                        xdata_global_intervals.push((
                            u32::from(fa),
                            u32::from(fa) + u32::from(size),
                            needs_zero,
                        ));
                    }
                    if has_nonzero_init {
                        xdata_inits.push(InitSpan {
                            dst_addr: fa,
                            bytes: g.init.clone(),
                        });
                    }
                }
                _ => {}
            }
            continue;
        }
        pending_globals.push(gid);
    }

    fn alloc_data(
        data_used: &mut [bool; 256],
        data_range: (u16, u16),
        sz: u16,
        align: u16,
    ) -> Option<u8> {
        let a = align.max(1) as usize;
        let sz = sz as usize;
        let mut start = data_range.0 as usize;
        while start + sz <= data_range.1 as usize + 1 {
            if !start.is_multiple_of(a) {
                start += a - (start % a);
                continue;
            }
            if (start..start + sz).all(|x| !data_used[x]) {
                for slot in &mut data_used[start..start + sz] {
                    *slot = true;
                }
                return Some(start as u8);
            }
            start += 1;
        }
        None
    }

    fn alloc_xdata(
        xdata_used_intervals: &mut Vec<(u32, u32)>,
        xdata_range: (u16, u16),
        sz: u16,
        align: u16,
    ) -> Result<u16, String> {
        let a = u32::from(align.max(1));
        let sz = u32::from(sz);
        xdata_used_intervals.sort_unstable();
        let mut pos = u32::from(xdata_range.0).next_multiple_of(a);
        for &(s, e) in xdata_used_intervals.iter() {
            if pos + sz <= s {
                break;
            }
            if e > pos {
                pos = e.next_multiple_of(a);
            }
        }
        if pos + sz > u32::from(xdata_range.1) + 1 {
            return Err(format!(
                "MCS-51 XData RAM overflow: need {sz} bytes at 0x{pos:04X}, limit 0x{:04X}",
                xdata_range.1
            ));
        }
        xdata_used_intervals.push((pos, pos + sz));
        Ok(pos as u16)
    }

    for gid in pending_globals {
        let g = &program.globals[gid];
        let size = global_allocs[gid].size;
        let req_space = g.space.as_deref().and_then(&space_kind_of);
        let prefer_data = match req_space {
            Some(IrAddrSpace::Data) => true,
            Some(IrAddrSpace::XData) => false,
            _ => {
                size <= 4
                    && !matches!(
                        g.ty,
                        IrType::Machine(_) | IrType::Pool { .. } | IrType::Queue { .. }
                    )
            }
        };
        let has_nonzero_init = g.init.iter().any(|&b| b != 0);
        let needs_zero = !has_nonzero_init || g.init.len() < size as usize;
        if prefer_data && let Some(addr) = alloc_data(&mut data_used, data_range, size, g.align) {
            global_allocs[gid].space = PtrSpace::Data;
            global_allocs[gid].addr = addr as u16;
            data_global_intervals.push((
                u32::from(addr),
                u32::from(addr) + u32::from(size),
                needs_zero,
            ));
            if has_nonzero_init {
                data_inits.push(InitSpan {
                    dst_addr: addr as u16,
                    bytes: g.init.clone(),
                });
            }
        } else {
            if req_space == Some(IrAddrSpace::Data) {
                return Err(format!(
                    "MCS-51 Data RAM overflow for `{}` ({size} B)",
                    g.name
                ));
            }
            let target_range = g
                .space
                .as_deref()
                .and_then(|n| named_xdata_ranges.get(n).copied())
                .unwrap_or(xdata_range);
            let addr = alloc_xdata(&mut xdata_used_intervals, target_range, size, g.align)?;
            if target_range == xdata_range {
                xdata_ram_intervals.push((addr, addr.saturating_add(size)));
            }
            global_allocs[gid].space = PtrSpace::XData;
            global_allocs[gid].addr = addr;
            xdata_global_intervals.push((
                u32::from(addr),
                u32::from(addr) + u32::from(size),
                needs_zero,
            ));
            if has_nonzero_init {
                xdata_inits.push(InitSpan {
                    dst_addr: addr,
                    bytes: g.init.clone(),
                });
            }
        }
    }

    // Build call trees: Main tree + separate ISR trees via shared `aun_ir::call_graph`.
    let fn_callees = aun_ir::call_graph::build_call_graph(program);
    let mut main_roots = Vec::new();
    let mut isr_roots = Vec::new();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if program.is_isr_root(f) {
            isr_roots.push(f.id as usize);
        } else if f.name == "main" || f.is_pub || f.export_name.is_some() {
            main_roots.push(f.id as usize);
        }
    }
    if main_roots.is_empty() && !program.functions.is_empty() {
        for f in &program.functions {
            if !f.is_test && !f.blocks.is_empty() && !program.is_isr_root(f) {
                main_roots.push(f.id as usize);
            }
        }
    }
    // Public module visibility does not create a second execution context
    // for ISR-only helpers in a standalone firmware. Keep exported and
    // address-taken symbols conservative, and retain library entry points.
    if program
        .functions
        .iter()
        .any(|f| f.name == "main" && !f.blocks.is_empty() && !f.is_test)
    {
        let irq = collect_reachable(&isr_roots, &fn_callees);
        let taken: HashSet<_> = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i {
                IrInst::AddrFn {
                    target: IrFnTarget::Fn(id),
                    ..
                } => Some(*id as usize),
                _ => None,
            })
            .collect();
        main_roots.retain(|&id| {
            let f = &program.functions[id];
            f.name == "main"
                || program.entry_fn == Some(f.id)
                || program.pre_init_fn == Some(f.id)
                || f.export_name.is_some()
                || taken.contains(&id)
                || !irq.contains(&id)
        });
    }
    let main_reach = collect_reachable(&main_roots, &fn_callees);
    let mut trees: Vec<(Option<usize>, HashSet<usize>, Vec<usize>)> = Vec::new();
    if !main_reach.is_empty() {
        let topo = check_acyclic_and_topo(&main_reach, &fn_callees, program)?;
        trees.push((None, main_reach.clone(), topo));
    }
    // Group ISRs by hardware priority level: same-priority ISRs on MCS-51 cannot preempt each
    // other, so they share a single mutually-exclusive Uchiguri call-tree (and can safely share
    // `__isr_p<prio>` clones created by `split_isr_shared_reentrant_fns`).
    let mut isr_groups: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
    for &ir in &isr_roots {
        let prio = program.isr_priority(&program.functions[ir]).unwrap_or(0);
        isr_groups.entry(prio).or_default().push(ir);
    }
    let mut seen_isr_reach: HashMap<usize, (u8, usize)> = HashMap::new();
    for (prio, group_roots) in &isr_groups {
        let reach = collect_reachable(group_roots, &fn_callees);
        let rep_isr = group_roots[0];
        for &fn_id in &reach {
            if main_reach.contains(&fn_id) && !program.functions[fn_id].is_reentrant {
                return Err(format!(
                    "function `{}` is called by both main thread and ISR `{}` without `#[reentrant]`",
                    program.functions[fn_id].name, program.functions[rep_isr].name
                ));
            }
            if let Some(&(prev_prio, prev_isr)) = seen_isr_reach.get(&fn_id)
                && prev_prio != *prio
                && !program.functions[fn_id].is_reentrant
            {
                return Err(format!(
                    "function `{}` is called by multiple ISRs (`{}` and `{}`) at different priorities without `#[reentrant]`",
                    program.functions[fn_id].name,
                    program.functions[prev_isr].name,
                    program.functions[rep_isr].name
                ));
            }
            seen_isr_reach.entry(fn_id).or_insert((*prio, rep_isr));
        }
        let topo = check_acyclic_and_topo(&reach, &fn_callees, program)?;
        trees.push((Some(*prio as usize), reach, topo));
    }

    // Decide per-slot & per-val sizes (escaped / large local aggregates go to XData so IRAM stays free).
    #[derive(Clone, Copy)]
    enum RelRegion {
        Data(u16),
        XData(u16),
    }

    let mut fn_data_sizes = vec![0u16; program.functions.len()];
    let mut fn_xdata_sizes = vec![0u16; program.functions.len()];
    let mut fn_slot_rel: Vec<HashMap<SlotId, (RelRegion, u16)>> =
        vec![HashMap::new(); program.functions.len()];
    let mut fn_val_rel: Vec<HashMap<ValueId, (RelRegion, u16)>> =
        vec![HashMap::new(); program.functions.len()];

    let mut fn_vsizes: Vec<Vec<u16>> = vec![Vec::new(); program.functions.len()];
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let fid = f.id as usize;
        let escaped = f.escaped_locals();
        let (local_colored, d_off, x_off) = color_data_locals(program, f, &escaped, false);
        for sl in &f.locals {
            let sz = program.type_size(&sl.ty).max(1);
            if let Some(&(is_data, off)) = local_colored.get(&sl.id) {
                fn_slot_rel[fid].insert(
                    sl.id,
                    (
                        if is_data {
                            RelRegion::Data(off)
                        } else {
                            RelRegion::XData(off)
                        },
                        sz,
                    ),
                );
            }
        }
        let mut vsizes = val_byte_sizes(program, f);
        let direct_call_loads = collect_direct_call_load_locals(program, f);
        for &v in direct_call_loads.keys() {
            if (v as usize) < vsizes.len() {
                vsizes[v as usize] = 0;
            }
        }
        // Zero out sizes for folded ConstInt/ConstBool, AddrGlobal/AddrLocal, and constant
        // MakeSlice values that codegen never materializes in RAM so they do not waste IRAM/XData
        // slots (#228).
        {
            let mat = analyze_materialization(program, f, &global_allocs);
            for &sdst in mat.const_slices.keys() {
                if !mat.slice_mem_needed.contains(&sdst) && (sdst as usize) < vsizes.len() {
                    vsizes[sdst as usize] = 0;
                }
            }
            for v in mat.const_vals {
                if !mat.const_mem_needed.contains(&v) && (v as usize) < vsizes.len() {
                    vsizes[v as usize] = 0;
                }
            }
            for v in mat
                .const_globals
                .into_iter()
                .chain(mat.local_ptrs)
                .chain(mat.const_field_addrs)
            {
                if !mat.addr_mem_needed.contains(&v) && (v as usize) < vsizes.len() {
                    vsizes[v as usize] = 0;
                }
            }
        }
        let (colored, next_d, next_x) = color_ssa_values(f, &vsizes, d_off, x_off);
        fn_vsizes[fid] = vsizes;
        for (vid, (is_data, off)) in colored {
            let vsz = fn_vsizes[fid][vid as usize];
            fn_val_rel[fid].insert(
                vid,
                (
                    if is_data {
                        RelRegion::Data(off)
                    } else {
                        RelRegion::XData(off)
                    },
                    vsz,
                ),
            );
        }
        fn_data_sizes[fid] = next_d;
        fn_xdata_sizes[fid] = next_x;
    }

    // Color Data frames first; if total Data exceeds budget (leaving 24 bytes for stack), overflow whole Data tree frames to XData.
    let min_stack_reserve = 24u16;
    let first_free_data = data_used[data_range.0 as usize..=data_range.1 as usize]
        .iter()
        .rposition(|&u| u)
        .map_or(data_range.0 as usize, |p| data_range.0 as usize + p + 1);
    let mut data_frame_cursor = first_free_data as u16;
    let high = xdata_ram_intervals
        .iter()
        .map(|&(_, e)| e)
        .max()
        .unwrap_or(xdata_range.0);

    let mut gaps = xdata::Gaps::new(xdata_range, &mut xdata_used_intervals, high);
    let mut slot_locs: HashMap<(u32, SlotId), SlotRegion> = HashMap::new();
    let mut val_locs: HashMap<(u32, ValueId), SlotRegion> = HashMap::new();
    let mut reentrant_frames: HashMap<u32, ReentrantFrame> = HashMap::new();

    // Allocate dedicated contiguous backing frames for `#[reentrant]` functions once
    // (outside Uchiguri overlay) so recursion and main+ISR sharing save/restore them on IStack.
    let mut uchiguri_data_sizes = fn_data_sizes.clone();
    let mut uchiguri_xdata_sizes = fn_xdata_sizes.clone();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() || !f.is_reentrant {
            continue;
        }
        let fid = f.id as usize;
        let d_sz = fn_data_sizes[fid];
        let x_sz = fn_xdata_sizes[fid];
        let use_xdata_for_data = data_frame_cursor + d_sz + min_stack_reserve > idata_range.1 + 1
            || data_frame_cursor + d_sz > data_range.1 + 1;
        let (d_base, x_base, frame_d_sz, frame_x_sz) = if use_xdata_for_data {
            let xb = gaps.alloc(d_sz.checked_add(x_sz).ok_or("MCS-51 XData RAM overflow")?)?;
            (0u8, xb, 0u16, d_sz + x_sz)
        } else {
            let db = data_frame_cursor;
            data_used[db as usize..(db + d_sz) as usize].fill(true);
            data_frame_cursor += d_sz;
            let xb = gaps.alloc(x_sz)?;
            (db as u8, xb, d_sz, x_sz)
        };
        let materialize = |rel: RelRegion| match rel {
            RelRegion::Data(r) if !use_xdata_for_data => SlotRegion::Data(d_base + r as u8),
            RelRegion::Data(r) => SlotRegion::XData(x_base + r),
            RelRegion::XData(r) if use_xdata_for_data => SlotRegion::XData(x_base + d_sz + r),
            RelRegion::XData(r) => SlotRegion::XData(x_base + r),
        };
        for (&sid, &(rel, _)) in &fn_slot_rel[fid] {
            slot_locs.insert((f.id, sid), materialize(rel));
        }
        for (&vid, &(rel, _)) in &fn_val_rel[fid] {
            val_locs.insert((f.id, vid), materialize(rel));
        }
        reentrant_frames.insert(
            f.id,
            ReentrantFrame {
                data_base: d_base,
                data_size: frame_d_sz,
                xdata_base: x_base,
                xdata_size: frame_x_sz,
                extra_tags: Vec::new(),
            },
        );
        uchiguri_data_sizes[fid] = 0;
        uchiguri_xdata_sizes[fid] = 0;
    }

    // Compute worst-case upward call stack depth before allocating call-graph overlay frames
    // so spare upper IDATA (`0x80..=(0xFF - stack_reserve)`) can absorb Data overflows before
    // spilling to XData (#222).
    fn max_call_depth(
        u: usize,
        callees: &[Vec<usize>],
        reentrant_frames: &HashMap<u32, ReentrantFrame>,
        vis: &mut HashSet<usize>,
    ) -> u16 {
        let self_frame = reentrant_frames
            .get(&(u as u32))
            .map_or(0, ReentrantFrame::total_bytes);
        if !vis.insert(u) {
            return 2 + self_frame;
        }
        let sub = callees[u]
            .iter()
            .map(|&v| 2 + max_call_depth(v, callees, reentrant_frames, vis))
            .max()
            .unwrap_or(0);
        vis.remove(&u);
        self_frame + sub
    }
    let main_stack = main_roots
        .iter()
        .map(|&r| 2 + max_call_depth(r, &fn_callees, &reentrant_frames, &mut HashSet::new()))
        .max()
        .unwrap_or(2);
    // Single-level ISR worst case (push PSW,ACC,B,DPL,DPH (+8 if no `using`) + PC + depth)
    let isr_stack: u16 = isr_roots
        .iter()
        .map(|&ir| {
            let f = &program.functions[ir];
            let reg_save = if f.isr_using.is_some() { 7 } else { 15 };
            reg_save + max_call_depth(ir, &fn_callees, &reentrant_frames, &mut HashSet::new())
        })
        .max()
        .unwrap_or(0);
    let max_stack_bytes = main_stack + isr_stack;
    let stack_reserve = max_stack_bytes.max(min_stack_reserve).saturating_add(4);
    let idata_budget_end = (idata_range.1 + 1).saturating_sub(stack_reserve);
    let mut idata_frame_cursor = idata_range.0.max(data_range.1 + 1);

    for (_, reach_set, topo) in &trees {
        let tree = IrqTree {
            nodes: topo.clone(),
            callees: &fn_callees,
        };
        let mut d_offsets =
            tree.compute_call_graph_frames(reach_set, &uchiguri_data_sizes, program);
        let mut d_total = d_offsets
            .iter()
            .map(|(&fid, &s)| s + uchiguri_data_sizes[fid])
            .max()
            .unwrap_or(0);
        // Keep as much of the call-graph Data frame in fast direct Data (`0x08..=0x7F`) as fits,
        // then overflow into spare upper IDATA (`0x80..idata_budget_end`, `@r0` indirect), and
        // only spill remaining bytes into XData (#222).
        let data_budget_end = (data_range.1 + 1).min(idata_budget_end);
        let data_avail = data_budget_end.saturating_sub(data_frame_cursor);
        let idata_avail = idata_budget_end.saturating_sub(idata_frame_cursor);

        // If Data+IData would overflow into XData, demote non-scalar locals (arrays/structs) and
        // 4-byte non-parameter locals to the Uchiguri XData overlay frame first so hot 1-2 byte
        // scalar locals remain in Data/IData (#241).
        if d_total > data_avail + idata_avail {
            for &fid in topo {
                let f = &program.functions[fid];
                if f.is_test || f.blocks.is_empty() || f.is_reentrant {
                    continue;
                }
                let escaped = f.escaped_locals();
                let (local_colored, d_off, x_off) = color_data_locals(program, f, &escaped, true);
                fn_slot_rel[fid].clear();
                for sl in &f.locals {
                    let sz = program.type_size(&sl.ty).max(1);
                    if let Some(&(is_data, off)) = local_colored.get(&sl.id) {
                        fn_slot_rel[fid].insert(
                            sl.id,
                            (
                                if is_data {
                                    RelRegion::Data(off)
                                } else {
                                    RelRegion::XData(off)
                                },
                                sz,
                            ),
                        );
                    }
                }
                let (colored, next_d, next_x) = color_ssa_values(f, &fn_vsizes[fid], d_off, x_off);
                fn_val_rel[fid].clear();
                for (vid, (is_data, off)) in colored {
                    let vsz = fn_vsizes[fid][vid as usize];
                    fn_val_rel[fid].insert(
                        vid,
                        (
                            if is_data {
                                RelRegion::Data(off)
                            } else {
                                RelRegion::XData(off)
                            },
                            vsz,
                        ),
                    );
                }
                uchiguri_data_sizes[fid] = next_d;
                uchiguri_xdata_sizes[fid] = next_x;
            }
            d_offsets = tree.compute_call_graph_frames(reach_set, &uchiguri_data_sizes, program);
            d_total = d_offsets
                .iter()
                .map(|(&fid, &s)| s + uchiguri_data_sizes[fid])
                .max()
                .unwrap_or(0);
        }

        let data_in_iram = d_total.min(data_avail);
        let rem_after_data = d_total.saturating_sub(data_in_iram);

        let data_in_idata = rem_after_data.min(idata_avail);
        let data_overflow = rem_after_data.saturating_sub(data_in_idata);

        let x_offsets = tree.compute_call_graph_frames(reach_set, &uchiguri_xdata_sizes, program);
        let x_total = x_offsets
            .iter()
            .map(|(&fid, &s)| s + uchiguri_xdata_sizes[fid])
            .max()
            .unwrap_or(0);

        let d_iram_base = data_frame_cursor;
        if data_in_iram > 0 {
            data_used[d_iram_base as usize..(d_iram_base + data_in_iram) as usize].fill(true);
            data_frame_cursor += data_in_iram;
        }
        let d_idata_base = idata_frame_cursor;
        if data_in_idata > 0 {
            idata_frame_cursor += data_in_idata;
        }
        let d_spill_base = gaps.alloc(data_overflow)?;
        let x_base = gaps.alloc(x_total)?;

        let iram_plus_idata = data_in_iram + data_in_idata;
        // For any multi-byte slot that straddles a region boundary, place it cleanly in the next region.
        for &fid in topo {
            if program.functions[fid].is_reentrant {
                continue;
            }
            let f_id = fid as u32;
            let f_doff = d_offsets.get(&fid).copied().unwrap_or(0);
            let fxb = x_base + x_offsets.get(&fid).copied().unwrap_or(0);
            let mut materialize = |rel: RelRegion, sz: u16| -> Result<SlotRegion, String> {
                Ok(match rel {
                    RelRegion::Data(r) => {
                        let tree_off = f_doff + r;
                        if tree_off + sz <= data_in_iram {
                            SlotRegion::Data((d_iram_base + tree_off) as u8)
                        } else if tree_off >= data_in_iram && tree_off + sz <= iram_plus_idata {
                            SlotRegion::IData((d_idata_base + (tree_off - data_in_iram)) as u8)
                        } else if tree_off >= iram_plus_idata {
                            SlotRegion::XData(d_spill_base + (tree_off - iram_plus_idata))
                        } else if idata_frame_cursor + sz <= idata_budget_end {
                            // Straddles Data/IData boundary: place cleanly in spare IDATA.
                            let a = idata_frame_cursor as u8;
                            idata_frame_cursor += sz;
                            SlotRegion::IData(a)
                        } else {
                            // Straddles boundary and IDATA full: place cleanly in XData.
                            let a = gaps.alloc(sz)?;
                            SlotRegion::XData(a)
                        }
                    }
                    RelRegion::XData(r) => SlotRegion::XData(fxb + r),
                })
            };
            for (&sid, &(rel, sz)) in &fn_slot_rel[fid] {
                slot_locs.insert((f_id, sid), materialize(rel, sz)?);
            }
            for (&vid, &(rel, sz)) in &fn_val_rel[fid] {
                val_locs.insert((f_id, vid), materialize(rel, sz)?);
            }
        }
    }

    let global_spaces: Vec<PtrSpace> = global_allocs.iter().map(|g| g.space).collect();
    let (val_ptr_spaces, slot_ptr_spaces) = infer_ptr_spaces(program, &global_spaces, &slot_locs);

    // Allocate 1B runtime PtrSpace tags for any `Mixed` pointers.
    let mut slot_ptr_tags = HashMap::new();
    let mut val_ptr_tags = HashMap::new();
    for (&k, &sp) in &slot_ptr_spaces {
        if sp == PtrSpace::Mixed {
            let loc = if let Some(a) = alloc_data(&mut data_used, data_range, 1, 1) {
                if data_frame_cursor <= a as u16 {
                    data_frame_cursor = a as u16 + 1;
                }
                SlotRegion::Data(a)
            } else {
                let a = gaps.alloc(1)?;
                SlotRegion::XData(a)
            };
            slot_ptr_tags.insert(k, loc);
        }
    }
    for (&k, &sp) in &val_ptr_spaces {
        if sp == PtrSpace::Mixed {
            let loc = if let Some(a) = alloc_data(&mut data_used, data_range, 1, 1) {
                if data_frame_cursor <= a as u16 {
                    data_frame_cursor = a as u16 + 1;
                }
                SlotRegion::Data(a)
            } else {
                let a = gaps.alloc(1)?;
                SlotRegion::XData(a)
            };
            val_ptr_tags.insert(k, loc);
        }
    }

    // Track any Mixed ptr tags belonging to `#[reentrant]` functions so they are saved/restored.
    for (&(fid, _), &loc) in &slot_ptr_tags {
        if let Some(rf) = reentrant_frames.get_mut(&fid) {
            rf.extra_tags.push(loc);
        }
    }
    for (&(fid, _), &loc) in &val_ptr_tags {
        if let Some(rf) = reentrant_frames.get_mut(&fid) {
            rf.extra_tags.push(loc);
        }
    }

    let mut highest_iram = 0;
    for (idx, &u) in data_used[..=data_range.1 as usize].iter().enumerate() {
        if u {
            highest_iram = idx + 1;
        }
    }
    let idata_used_end = if idata_frame_cursor > idata_range.0.max(data_range.1 + 1) {
        idata_frame_cursor
    } else {
        0
    };
    let highest_iram = (highest_iram as u16)
        .max(data_frame_cursor)
        .max(idata_used_end) as u8;
    // SP points to highest used byte (since 8051 PUSH pre-increments SP); minimum 0x07.
    let sp_init = highest_iram.saturating_sub(1).max(0x07);

    let stack_avail = idata_range.1.saturating_sub(sp_init as u16);
    if max_stack_bytes > stack_avail {
        return Err(format!(
            "MCS-51 IData stack overflow: need {max_stack_bytes} B above SP=0x{sp_init:02X}, only {stack_avail} B free"
        ));
    }

    let data_zeros = build_zero_spans(data_global_intervals);
    let xdata_zeros = build_zero_spans(xdata_global_intervals);

    Ok(Mcs51Layout {
        data_start: data_range.0 as u8,
        data_end: highest_iram,
        sp_init,
        max_stack_bytes,
        xdata_start: xdata_range.0,
        xdata_end: gaps.high,
        code_start: code_range.0,
        code_end: code_range.1,
        globals: global_allocs,
        data_zeros,
        xdata_zeros,
        data_inits,
        xdata_inits,
        slot_locs,
        slot_ptr_tags,
        val_locs,
        val_ptr_tags,
        val_ptr_spaces,
        slot_ptr_spaces,
        reentrant_frames,
        fn_callees,
    })
}

/// Shared analysis determining which `ConstInt`/`ConstBool`, `AddrGlobal`/`AddrLocal`, and
/// constant `MakeSlice` values must be materialized in RAM (used by both layout and codegen so
/// their assumptions can never drift).
pub(crate) struct MaterializationPlan {
    pub const_vals: HashSet<ValueId>,
    pub const_globals: HashSet<ValueId>,
    pub local_ptrs: HashSet<ValueId>,
    pub const_field_addrs: HashSet<ValueId>,
    pub direct_ptr_vals: HashSet<ValueId>,
    pub const_slices: HashMap<ValueId, (ValueId, ValueId)>,
    pub const_mem_needed: HashSet<ValueId>,
    pub addr_mem_needed: HashSet<ValueId>,
    pub slice_mem_needed: HashSet<ValueId>,
}

pub(crate) fn analyze_materialization(
    program: &IrProgram,
    f: &IrFunction,
    global_allocs: &[GlobalAlloc],
) -> MaterializationPlan {
    let mut const_vals: HashSet<ValueId> = HashSet::new();
    let mut const_globals: HashSet<ValueId> = HashSet::new();
    let mut local_ptrs: HashSet<ValueId> = HashSet::new();
    let mut const_field_addrs: HashSet<ValueId> = HashSet::new();
    let mut direct_ptr_vals: HashSet<ValueId> = HashSet::new();
    let mut numeric_addr_vals: HashSet<ValueId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                    const_vals.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global } => {
                    const_globals.insert(*dst);
                    let ga = &global_allocs[*global as usize];
                    if ga.rom_label.is_none() {
                        numeric_addr_vals.insert(*dst);
                        if matches!(ga.space, PtrSpace::Data | PtrSpace::XData) {
                            direct_ptr_vals.insert(*dst);
                        }
                    }
                }
                IrInst::AddrLocal { dst, .. } => {
                    local_ptrs.insert(*dst);
                    direct_ptr_vals.insert(*dst);
                    numeric_addr_vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
    loop {
        let mut grew = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::FieldAddr { dst, base, .. } = inst
                    && numeric_addr_vals.contains(base)
                    && numeric_addr_vals.insert(*dst)
                {
                    const_field_addrs.insert(*dst);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    let mut const_slices: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::MakeSlice { dst, ptr, len, ty } = inst
                && program.type_size(ty) == 4
                && (const_globals.contains(ptr) || local_ptrs.contains(ptr))
                && const_vals.contains(len)
            {
                const_slices.insert(*dst, (*ptr, *len));
            }
        }
    }
    let mut const_mem_needed: HashSet<ValueId> = HashSet::new();
    let mut addr_mem_needed: HashSet<ValueId> = HashSet::new();
    let mut slice_mem_needed: HashSet<ValueId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::PortIn { .. }
                | IrInst::PortOut { .. }
                | IrInst::PortBitIn { .. }
                | IrInst::PortBitOut { .. } => {}
                IrInst::LoadPtr { addr, .. } => {
                    const_mem_needed.insert(*addr);
                    slice_mem_needed.insert(*addr);
                    if !direct_ptr_vals.contains(addr) {
                        addr_mem_needed.insert(*addr);
                    }
                }
                IrInst::FieldAddr { base, .. } => {
                    const_mem_needed.insert(*base);
                    slice_mem_needed.insert(*base);
                    if !numeric_addr_vals.contains(base) {
                        addr_mem_needed.insert(*base);
                    }
                }
                IrInst::IndexAddr { base, index, .. } => {
                    const_mem_needed.insert(*base);
                    const_mem_needed.insert(*index);
                    slice_mem_needed.insert(*base);
                    slice_mem_needed.insert(*index);
                    addr_mem_needed.insert(*index);
                    if !numeric_addr_vals.contains(base) {
                        addr_mem_needed.insert(*base);
                    }
                }
                IrInst::StoreLocal { val, .. } => {
                    addr_mem_needed.insert(*val);
                    slice_mem_needed.insert(*val);
                }
                IrInst::StorePtr { addr, val, ty, .. } => {
                    if !direct_ptr_vals.contains(addr) {
                        const_mem_needed.insert(*addr);
                        if program.type_size(ty) > 4 {
                            const_mem_needed.insert(*val);
                        }
                        addr_mem_needed.insert(*addr);
                    }
                    addr_mem_needed.insert(*val);
                    slice_mem_needed.insert(*addr);
                    slice_mem_needed.insert(*val);
                }
                IrInst::MakeSlice { dst, ptr, len, .. } => {
                    if !const_slices.contains_key(dst) {
                        const_mem_needed.insert(*ptr);
                        const_mem_needed.insert(*len);
                        addr_mem_needed.insert(*ptr);
                        addr_mem_needed.insert(*len);
                        slice_mem_needed.insert(*ptr);
                        slice_mem_needed.insert(*len);
                    }
                }
                IrInst::Call {
                    func: cid, args, ..
                } => {
                    let callee = &program.functions[*cid as usize];
                    for (i, &av) in args.iter().enumerate() {
                        let sz = program.type_size(&callee.locals[i].ty);
                        let direct_arg = const_vals.contains(&av)
                            || (sz == 2
                                && (const_globals.contains(&av) || local_ptrs.contains(&av)))
                            || (sz == 4 && const_slices.contains_key(&av));
                        if !direct_arg {
                            const_mem_needed.insert(av);
                            addr_mem_needed.insert(av);
                            slice_mem_needed.insert(av);
                        }
                    }
                }
                IrInst::BinOp { op, lhs, rhs, .. } => {
                    addr_mem_needed.insert(*lhs);
                    addr_mem_needed.insert(*rhs);
                    slice_mem_needed.insert(*lhs);
                    slice_mem_needed.insert(*rhs);
                    match op {
                        IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {}
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Add
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor => {
                            if const_vals.contains(rhs) {
                                if const_vals.contains(lhs) {
                                    const_mem_needed.insert(*lhs);
                                }
                            } else if !const_vals.contains(lhs) {
                                const_mem_needed.insert(*lhs);
                                const_mem_needed.insert(*rhs);
                            }
                        }
                        IrBinOp::Sub | IrBinOp::Shl | IrBinOp::Shr => {
                            const_mem_needed.insert(*lhs);
                            if !const_vals.contains(rhs) {
                                const_mem_needed.insert(*rhs);
                            }
                        }
                        _ => {
                            const_mem_needed.insert(*lhs);
                            const_mem_needed.insert(*rhs);
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|u| {
                        const_mem_needed.insert(u);
                        addr_mem_needed.insert(u);
                        slice_mem_needed.insert(u);
                    });
                }
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) => {
                let ret_sz = program.type_size(&f.ret_ty);
                if ret_sz == 0 || ret_sz > 4 {
                    const_mem_needed.insert(v);
                }
                addr_mem_needed.insert(v);
                slice_mem_needed.insert(v);
            }
            Terminator::Branch { cond: v, .. } => {
                const_mem_needed.insert(v);
                addr_mem_needed.insert(v);
                slice_mem_needed.insert(v);
            }
            _ => {}
        }
    }
    for (&sdst, &(ptr_v, len_v)) in &const_slices {
        if slice_mem_needed.contains(&sdst) {
            addr_mem_needed.insert(ptr_v);
            const_mem_needed.insert(len_v);
        }
    }
    MaterializationPlan {
        const_vals,
        const_globals,
        local_ptrs,
        const_field_addrs,
        direct_ptr_vals,
        const_slices,
        const_mem_needed,
        addr_mem_needed,
        slice_mem_needed,
    }
}

#[cfg(test)]
mod tests {
    use super::{ZeroSpan, build_zero_spans};

    #[test]
    fn issue965_build_zero_spans_coalesces_trims_and_preserves_gaps() {
        assert_eq!(build_zero_spans(vec![]), vec![]);
        // Non-zero-only cluster emits nothing.
        assert_eq!(
            build_zero_spans(vec![(0x08, 0x0A, false), (0x0A, 0x0E, false)]),
            vec![]
        );
        // Leading/trailing non-zero globals are trimmed while interleaved BSS collapses to 1 span.
        assert_eq!(
            build_zero_spans(vec![
                (0x0000, 0x0010, false),
                (0x0010, 0x0014, true),
                (0x0014, 0x0018, false),
                (0x0018, 0x0020, true),
                (0x0020, 0x0040, false),
            ]),
            vec![ZeroSpan {
                dst_addr: 0x0010,
                len: 0x0010,
            }]
        );
        // Unallocated or fixed-volatile gaps split clusters so excluded regions stay untouched.
        assert_eq!(
            build_zero_spans(vec![(0x0210, 0x0220, true), (0x0000, 0x0200, true),]),
            vec![
                ZeroSpan {
                    dst_addr: 0x0000,
                    len: 0x0200,
                },
                ZeroSpan {
                    dst_addr: 0x0210,
                    len: 0x0010,
                },
            ]
        );
    }
}
