//! Whole-program transitive write, ROM/volatile, and IX pointer provenance metadata (#619, #724).

use std::collections::{HashMap, HashSet};

use aun_ir::{
    ArithMode, BasicBlock, IntType, IrBinOp, IrFnTarget, IrFunction, IrInst, IrProgram, IrType,
    SlotId, Terminator, ValueId,
};

use super::globals::inst_write_target;
use super::{ProgramAnalysis, z80_sym};
use crate::regalloc::{self, RegMask};

/// Whole-program transitive memory-write and index-register-clobber summary for a callee (#619, #724).
#[derive(Clone, Debug, Default)]
pub(crate) struct FnWriteSummary {
    /// True if this callee (or any transitive callee) may write arbitrary memory.
    pub may_write_any: bool,
    /// Fixed/Uchiguri byte ranges `[start, end)` (inclusive start, exclusive end) this callee may write.
    pub fixed_ranges: Vec<(u32, u32)>,
    /// Global symbol names this callee may write.
    pub written_syms: HashSet<String>,
    /// Field-level writes through pointer parameters: `(param_idx, byte_start, byte_end)` (#724).
    pub param_writes: Vec<(u8, u16, u16)>,
    /// True if calling this symbol may clobber `IX`.
    pub clobbers_ix: bool,
    /// True if calling this symbol may clobber `IY`.
    pub clobbers_iy: bool,
}

impl FnWriteSummary {
    pub(crate) fn may_write_span(&self, addr: u16, width: u16) -> bool {
        if self.may_write_any || !self.param_writes.is_empty() {
            return true;
        }
        let s = u32::from(addr);
        let e = s.saturating_add(u32::from(width.max(1)));
        self.fixed_ranges.iter().any(|&(ws, we)| ws < e && s < we)
    }

    pub(crate) fn may_write_sym_name(&self, sym: &str) -> bool {
        self.may_write_any || !self.param_writes.is_empty() || self.written_syms.contains(sym)
    }

    pub(crate) fn may_write_any_range(
        &self,
        ranges: &[(u32, u32)],
        syms: &HashSet<String>,
    ) -> bool {
        if self.may_write_any {
            return true;
        }
        if self
            .fixed_ranges
            .iter()
            .any(|&(ws, we)| ranges.iter().any(|&(ts, te)| ws < te && ts < we))
        {
            return true;
        }
        // If `fixed_ranges` is empty while `written_syms` is non-empty (e.g. an unlocated
        // global), fall back to symbol-name overlap.
        if self.fixed_ranges.is_empty() && !self.written_syms.is_empty() {
            return self.written_syms.iter().any(|s| syms.contains(s));
        }
        false
    }
}

/// Per-function `IX` pointer provenance for `#724` indexed spill rematerialization.
#[derive(Clone, Debug, Default)]
pub(crate) struct FnIxBaseInfo {
    /// Exact global byte ranges `[start, end)` that `IX` can point to in this function.
    pub target_ranges: Vec<(u32, u32)>,
    /// Global symbol names that `IX` can point to in this function.
    pub target_syms: HashSet<String>,
    /// True when all possible `IX` targets are known non-volatile, non-IRQ global ranges.
    pub known_targets: bool,
    /// Callee Z80 symbols to which this function passes a pointer derived from `IX` at a
    /// non-zero or unknown offset (disabling direct `(ix + disp)` vs `param_writes` matching).
    pub shifted_ix_callees: HashSet<String>,
}

/// Whole-program metadata passed to Z80 LIR peephole rematerialization (#619, #724).
#[derive(Clone, Debug, Default)]
pub(crate) struct RematProgramInfo {
    /// Immutable ROM `const` symbol names (never writable by any store or call).
    pub rom_const_syms: HashSet<String>,
    /// Functions whose `ix_static_elem` targets an immutable ROM `const` global.
    pub rom_ix_fns: HashSet<String>,
    /// Volatile or IRQ-owned fixed byte ranges `[start, end)` (never rematerialize).
    pub volatile_or_irq_ranges: Vec<(u32, u32)>,
    /// Non-volatile, non-IRQ static global byte ranges `[start, end)` (fixed or Uchiguri RAM).
    pub static_global_ranges: Vec<(u32, u32)>,
    /// Volatile or IRQ-owned symbol names (never rematerialize).
    pub volatile_or_irq_syms: HashSet<String>,
    /// Per-callee transitive write and index-clobber summaries keyed by Z80 label name.
    pub fn_writes: HashMap<String, FnWriteSummary>,
    /// Per-function `IX` pointer target ranges and shifted-callee sets keyed by Z80 label name.
    pub fn_ix_bases: HashMap<String, FnIxBaseInfo>,
    /// Public / exported function Z80 symbol names (never delete their definitions as dead thunks).
    pub pub_fn_syms: HashSet<String>,
    /// Function Z80 symbol names referenced from a different overlay/resident blob (never drop
    /// their definitions in per-blob thunk elimination, #803).
    pub cross_blob_fn_syms: HashSet<String>,
    /// Resident single-op 16-bit fixed-point multiply wrappers (`fn_sym -> __aun_mulfix_*`)
    /// so overlay blobs can also bypass the Resident `jp` thunk directly (#803).
    pub resident_jp_thunks: HashMap<String, String>,
}

impl RematProgramInfo {
    pub(crate) fn is_volatile_or_irq_span(&self, addr: u16, width: u16) -> bool {
        let s = u32::from(addr);
        let e = s.saturating_add(u32::from(width.max(1)));
        self.volatile_or_irq_ranges
            .iter()
            .any(|&(vs, ve)| vs < e && s < ve)
    }

    pub(crate) fn is_static_global_span(&self, addr: u16, width: u16) -> bool {
        let s = u32::from(addr);
        let e = s.saturating_add(u32::from(width.max(1)));
        self.static_global_ranges
            .iter()
            .any(|&(gs, ge)| s >= gs && e <= ge)
    }

    pub(crate) fn is_volatile_or_irq_sym(&self, sym: &str) -> bool {
        self.volatile_or_irq_syms.contains(sym)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RematPtrBase {
    Local,
    /// Global `gid` with byte range `[start, end)` relative to global base, and optional exact offset.
    Global {
        gid: u32,
        start: u16,
        end: u16,
        exact_off: Option<u16>,
    },
    /// Pointer parameter `param_idx` with optional exact byte offset from parameter base.
    Param {
        param_idx: u8,
        off: Option<u16>,
    },
}

fn collect_remat_ptr_bases(program: &IrProgram, f: &IrFunction) -> HashMap<ValueId, RematPtrBase> {
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut modified_params: HashSet<SlotId> = HashSet::new();
    for b in &f.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                    if (*slot as usize) < f.param_count =>
                {
                    modified_params.insert(*slot);
                }
                _ => {}
            }
        }
    }

    let mut bases: HashMap<ValueId, RematPtrBase> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    let sz = program
                        .globals
                        .get(*global as usize)
                        .map_or(0, |g| program.type_size(&g.ty));
                    bases.insert(
                        *dst,
                        RematPtrBase::Global {
                            gid: *global,
                            start: 0,
                            end: sz,
                            exact_off: Some(0),
                        },
                    );
                }
                IrInst::AddrLocal { dst, .. } => {
                    bases.insert(*dst, RematPtrBase::Local);
                }
                IrInst::LoadLocal { dst, slot, .. }
                    if (*slot as usize) < f.param_count && !modified_params.contains(slot) =>
                {
                    if let Ok(pidx) = u8::try_from(*slot) {
                        bases.insert(
                            *dst,
                            RematPtrBase::Param {
                                param_idx: pidx,
                                off: Some(0),
                            },
                        );
                    }
                }
                _ => {}
            }
        }
    }

    let mut local_ptr_bases: HashMap<SlotId, Option<RematPtrBase>> = HashMap::new();
    loop {
        let mut ch = false;
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if !bases.contains_key(dst)
                            && let Some(&pb) = bases.get(base)
                        {
                            let next = match pb {
                                RematPtrBase::Local => RematPtrBase::Local,
                                RematPtrBase::Global {
                                    gid,
                                    start,
                                    end,
                                    exact_off,
                                } => {
                                    let next_exact =
                                        exact_off.and_then(|o| o.checked_add(*byte_offset));
                                    let next_start = start.saturating_add(*byte_offset).min(end);
                                    RematPtrBase::Global {
                                        gid,
                                        start: next_start,
                                        end,
                                        exact_off: next_exact,
                                    }
                                }
                                RematPtrBase::Param { param_idx, off } => RematPtrBase::Param {
                                    param_idx,
                                    off: off.and_then(|o| o.checked_add(*byte_offset)),
                                },
                            };
                            bases.insert(*dst, next);
                            ch = true;
                        }
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        len,
                        ..
                    } => {
                        if !bases.contains_key(dst)
                            && let Some(&pb) = bases.get(base)
                        {
                            let next = match pb {
                                RematPtrBase::Local => RematPtrBase::Local,
                                RematPtrBase::Global {
                                    gid,
                                    start,
                                    end,
                                    exact_off,
                                } => {
                                    if let Some(o) = exact_off
                                        && let Some(&c) = const_ints.get(index)
                                        && let Some(delta) = u16::try_from(c)
                                            .ok()
                                            .and_then(|idx| idx.checked_mul(*elem_size))
                                        && let Some(no) = o.checked_add(delta)
                                    {
                                        RematPtrBase::Global {
                                            gid,
                                            start: no,
                                            end: no.saturating_add(*elem_size).min(end),
                                            exact_off: Some(no),
                                        }
                                    } else if let Some(o) = exact_off
                                        && let Ok(span) = u16::try_from(*len)
                                            .ok()
                                            .and_then(|l| l.checked_mul(*elem_size))
                                            .ok_or(())
                                    {
                                        RematPtrBase::Global {
                                            gid,
                                            start: o,
                                            end: o.saturating_add(span).min(end),
                                            exact_off: None,
                                        }
                                    } else {
                                        RematPtrBase::Global {
                                            gid,
                                            start,
                                            end,
                                            exact_off: None,
                                        }
                                    }
                                }
                                RematPtrBase::Param { param_idx, off } => {
                                    let next_off = off.and_then(|o| {
                                        let &c = const_ints.get(index)?;
                                        let delta = u16::try_from(c)
                                            .ok()
                                            .and_then(|idx| idx.checked_mul(*elem_size))?;
                                        o.checked_add(delta)
                                    });
                                    RematPtrBase::Param {
                                        param_idx,
                                        off: next_off,
                                    }
                                }
                            };
                            bases.insert(*dst, next);
                            ch = true;
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } if (*slot as usize) >= f.param_count => {
                        let incoming = bases.get(val).copied();
                        let entry = local_ptr_bases.entry(*slot).or_insert(incoming);
                        if *entry != incoming {
                            *entry = None;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) >= f.param_count => {
                        if !bases.contains_key(dst)
                            && let Some(Some(pb)) = local_ptr_bases.get(slot)
                        {
                            bases.insert(*dst, *pb);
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

impl ProgramAnalysis {
    /// Builds whole-program transitive write/ROM/volatile metadata for `#619` and `#724` rematerialization.
    pub(crate) fn remat_info(
        &self,
        program: &IrProgram,
        layout: &crate::uchiguri::RamLayout,
    ) -> RematProgramInfo {
        let mut info = RematProgramInfo::default();
        for (gid, g) in program.globals.iter().enumerate() {
            let gid_u32 = gid as u32;
            let zsym = z80_sym(&g.name);
            let base = g
                .fixed_addr
                .or_else(|| layout.global_addrs.get(&gid_u32).map(|&a| u32::from(a)));
            let sz = u32::from(program.type_size(&g.ty)).max(1);
            if g.volatile || g.owned_by_irq.is_some() {
                info.volatile_or_irq_syms.insert(g.name.clone());
                info.volatile_or_irq_syms.insert(zsym.clone());
                if let Some(b) = base {
                    info.volatile_or_irq_ranges.push((b, b.saturating_add(sz)));
                }
            } else if let Some(b) = base {
                info.static_global_ranges.push((b, b.saturating_add(sz)));
            }
            if g.in_rom && !g.mutable && !g.volatile && !g.is_extern {
                info.rom_const_syms.insert(g.name.clone());
                info.rom_const_syms.insert(zsym);
            }
        }

        let n = program.functions.len();
        let all_ptr_bases: Vec<HashMap<ValueId, RematPtrBase>> = program
            .functions
            .iter()
            .map(|f| collect_remat_ptr_bases(program, f))
            .collect();
        let mut direct_writes: Vec<FnWriteSummary> = Vec::with_capacity(n);
        let mut direct_calls: Vec<Vec<(usize, Vec<Option<RematPtrBase>>)>> = vec![Vec::new(); n];

        // #850: Protect SMC state methods and `on_exit` hooks on machines with `#[swap_boundary]`
        // overlays from being deleted by `bypass_single_jp_thunks` (which runs before
        // `collapse_smc_forwarding_stubs` and cannot see `.dw` SMC tables in child or co-resident
        // multi-space blobs). `collapse_smc_forwarding_stubs` immediately afterward safely
        // collapses any genuinely local forwarding stubs using `external_smc_table_syms`.
        for mdef in &program.machines {
            if !mdef.smc
                || !mdef
                    .states
                    .iter()
                    .any(|s| s.swap_boundary || s.overlay_slot.is_some())
            {
                continue;
            }
            for st in &mdef.states {
                for &fid in st.methods.values().chain(st.on_exit.iter()) {
                    if let Some(f) = program.functions.get(fid as usize) {
                        info.cross_blob_fn_syms.insert(z80_sym(&f.name));
                    }
                }
            }
        }

        for (i, f) in program.functions.iter().enumerate() {
            let f_sym = z80_sym(&f.name);
            if f.is_pub || f.export_name.is_some() {
                info.pub_fn_syms.insert(f_sym.clone());
                if let Some(ref exp) = f.export_name {
                    info.pub_fn_syms.insert(exp.clone());
                }
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    let target_cid = match inst {
                        IrInst::Call { func: cid, .. } => Some(*cid as usize),
                        IrInst::AddrFn {
                            target: IrFnTarget::Fn(cid),
                            ..
                        } => Some(*cid as usize),
                        _ => None,
                    };
                    if let Some(cid) = target_cid
                        && let Some(callee) = program.functions.get(cid)
                        && (callee.overlay_state != f.overlay_state
                            || callee.owner_state != f.owner_state)
                    {
                        info.cross_blob_fn_syms.insert(z80_sym(&callee.name));
                    }
                }
            }
            if f.overlay_state.is_none()
                && f.owner_state.is_none()
                && f.blocks.len() == 1
                && f.param_count == 2
                && f.interrupt_source.is_none()
                && !f.is_reentrant
                && !self.fns[i].uses_ix()
                && !self.fns[i].uses_iy()
                && program.type_size(&f.locals[0].ty) == 2
                && program.type_size(&f.locals[1].ty) == 2
                && program.type_size(&f.ret_ty) == 2
                && let Some(helper) = detect_single_mulfix_q8_wrapper(program, &f.blocks[0])
            {
                info.resident_jp_thunks.insert(f_sym, helper.to_string());
            }
            if let Some(ise) = &self.fns[i].ix_static_elem
                && let Some(g) = program.globals.get(ise.global as usize)
                && g.in_rom
                && !g.mutable
                && !g.volatile
                && !g.is_extern
            {
                info.rom_ix_fns.insert(z80_sym(&f.name));
            }
            let ptr_bases = &all_ptr_bases[i];
            let ix_in_reg_preserves_ix = self.fns[i].ix_in_reg
                && self.fns[i]
                    .ix_inner_region
                    .as_ref()
                    .is_none_or(|r| r.use_iy)
                && !self.fn_clobbers[i].intersects(RegMask::IX)
                && !f.blocks.iter().any(|b| {
                    b.insts.iter().any(|inst| match inst {
                        IrInst::Call { func: cid, .. } => {
                            let c = *cid as usize;
                            c < n && self.fns[c].ix_in_reg
                        }
                        IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::InlineAsm { .. } => true,
                        _ => false,
                    })
                });
            let mut sum = FnWriteSummary {
                clobbers_ix: self.fn_clobbers[i].intersects(RegMask::IX)
                    || (self.fns[i].ix_in_reg && !ix_in_reg_preserves_ix)
                    || (self.fns[i].uses_ix() && !self.fns[i].ix_in_reg && !self.fns[i].save_ix),
                ..FnWriteSummary::default()
            };
            if f.blocks.is_empty() {
                sum.may_write_any = true;
                sum.clobbers_iy = true;
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let Some((addr, write_sz)) = inst_write_target(program, inst) {
                        match ptr_bases.get(&addr) {
                            Some(RematPtrBase::Local) => {}
                            Some(RematPtrBase::Global {
                                gid,
                                start,
                                end,
                                exact_off,
                            }) => {
                                let g = &program.globals[*gid as usize];
                                sum.written_syms.insert(g.name.clone());
                                sum.written_syms.insert(z80_sym(&g.name));
                                let base = g.fixed_addr.or_else(|| {
                                    layout.global_addrs.get(gid).map(|&a| u32::from(a))
                                });
                                if let Some(b) = base {
                                    let (s, e) = match (exact_off, write_sz) {
                                        (Some(o), Some(sz)) => {
                                            let s = b.saturating_add(u32::from(*o));
                                            (s, s.saturating_add(u32::from(sz)))
                                        }
                                        _ => (
                                            b.saturating_add(u32::from(*start)),
                                            b.saturating_add(u32::from(*end)),
                                        ),
                                    };
                                    if !sum.fixed_ranges.contains(&(s, e)) {
                                        sum.fixed_ranges.push((s, e));
                                    }
                                } else if g.is_extern {
                                    sum.may_write_any = true;
                                }
                            }
                            Some(RematPtrBase::Param {
                                param_idx,
                                off: Some(o),
                            }) if write_sz.is_some() => {
                                let sz = write_sz.unwrap();
                                let entry = (*param_idx, *o, o.saturating_add(sz));
                                if !sum.param_writes.contains(&entry) {
                                    sum.param_writes.push(entry);
                                }
                            }
                            Some(RematPtrBase::Param { .. }) | None => {
                                sum.may_write_any = true;
                            }
                        }
                        continue;
                    }
                    match inst {
                        IrInst::Call {
                            func: cid, args, ..
                        } => {
                            let cidx = *cid as usize;
                            if cidx < n {
                                let arg_bases: Vec<Option<RematPtrBase>> =
                                    args.iter().map(|a| ptr_bases.get(a).copied()).collect();
                                direct_calls[i].push((cidx, arg_bases));
                            }
                        }
                        IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::InlineAsm { .. } => {
                            sum.may_write_any = true;
                            sum.clobbers_iy = true;
                        }
                        IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::BankEnter { .. }
                        | IrInst::BankExit { .. } => {
                            sum.may_write_any = true;
                        }
                        _ => {}
                    }
                }
            }
            direct_writes.push(sum);
        }

        // Fixed-point transitive closure over internal calls.
        loop {
            let mut ch = false;
            for i in 0..n {
                for (cidx, arg_bases) in &direct_calls[i] {
                    let cidx = *cidx;
                    if cidx == i {
                        continue;
                    }
                    let c_any = direct_writes[cidx].may_write_any;
                    let c_ix = direct_writes[cidx].clobbers_ix;
                    let c_iy = direct_writes[cidx].clobbers_iy;
                    if c_any && !direct_writes[i].may_write_any {
                        direct_writes[i].may_write_any = true;
                        ch = true;
                    }
                    if c_ix && !direct_writes[i].clobbers_ix && !self.fns[i].save_ix {
                        direct_writes[i].clobbers_ix = true;
                        ch = true;
                    }
                    if c_iy && !direct_writes[i].clobbers_iy {
                        direct_writes[i].clobbers_iy = true;
                        ch = true;
                    }
                    if !direct_writes[i].may_write_any {
                        let c_ranges = direct_writes[cidx].fixed_ranges.clone();
                        for r in c_ranges {
                            if !direct_writes[i].fixed_ranges.contains(&r) {
                                direct_writes[i].fixed_ranges.push(r);
                                ch = true;
                            }
                        }
                        let c_syms: Vec<String> =
                            direct_writes[cidx].written_syms.iter().cloned().collect();
                        for s in c_syms {
                            if direct_writes[i].written_syms.insert(s) {
                                ch = true;
                            }
                        }
                        let c_pw = direct_writes[cidx].param_writes.clone();
                        for (pidx, ws, we) in c_pw {
                            match arg_bases.get(pidx as usize).copied().flatten() {
                                Some(RematPtrBase::Local) => {}
                                Some(RematPtrBase::Param {
                                    param_idx: cp,
                                    off: Some(co),
                                }) => {
                                    let entry = (cp, co.saturating_add(ws), co.saturating_add(we));
                                    if !direct_writes[i].param_writes.contains(&entry) {
                                        direct_writes[i].param_writes.push(entry);
                                        ch = true;
                                    }
                                }
                                Some(RematPtrBase::Global {
                                    gid,
                                    start,
                                    end,
                                    exact_off,
                                }) => {
                                    let g = &program.globals[gid as usize];
                                    if direct_writes[i].written_syms.insert(g.name.clone()) {
                                        ch = true;
                                    }
                                    if direct_writes[i].written_syms.insert(z80_sym(&g.name)) {
                                        ch = true;
                                    }
                                    let base = g.fixed_addr.or_else(|| {
                                        layout.global_addrs.get(&gid).map(|&a| u32::from(a))
                                    });
                                    if let Some(b) = base {
                                        let r = if let Some(o) = exact_off {
                                            (
                                                b.saturating_add(u32::from(o.saturating_add(ws))),
                                                b.saturating_add(u32::from(o.saturating_add(we))),
                                            )
                                        } else {
                                            (
                                                b.saturating_add(u32::from(start)),
                                                b.saturating_add(u32::from(end)),
                                            )
                                        };
                                        if !direct_writes[i].fixed_ranges.contains(&r) {
                                            direct_writes[i].fixed_ranges.push(r);
                                            ch = true;
                                        }
                                    } else if g.is_extern {
                                        direct_writes[i].may_write_any = true;
                                        ch = true;
                                    }
                                }
                                _ => {
                                    direct_writes[i].may_write_any = true;
                                    ch = true;
                                }
                            }
                        }
                    }
                }
            }
            if !ch {
                break;
            }
        }

        // Collect per-function IX pointer provenance for `#724`.
        let mut addr_taken_fns: HashSet<usize> = HashSet::new();
        for f in &program.functions {
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::AddrFn {
                        target: aun_ir::IrFnTarget::Fn(func),
                        ..
                    } = inst
                    {
                        addr_taken_fns.insert(*func as usize);
                    }
                }
            }
        }
        let mut state_method_fns: HashSet<usize> = HashSet::new();
        for m in &program.machines {
            for st in &m.states {
                for &fid in st.methods.values() {
                    state_method_fns.insert(fid as usize);
                }
                if let Some(fid) = st.on_enter {
                    state_method_fns.insert(fid as usize);
                }
                if let Some(fid) = st.on_exit {
                    state_method_fns.insert(fid as usize);
                }
            }
        }

        for (i, f) in program.functions.iter().enumerate() {
            let sym = z80_sym(&f.name);
            let mut ix_info = FnIxBaseInfo::default();
            if let Some(ise) = &self.fns[i].ix_static_elem
                && let Some(g) = program.globals.get(ise.global as usize)
                && !g.volatile
                && g.owned_by_irq.is_none()
            {
                ix_info.target_syms.insert(g.name.clone());
                ix_info.target_syms.insert(z80_sym(&g.name));
                if let Some(b) = g
                    .fixed_addr
                    .or_else(|| layout.global_addrs.get(&ise.global).map(|&a| u32::from(a)))
                {
                    let sz = u32::from(program.type_size(&g.ty));
                    ix_info.target_ranges.push((b, b.saturating_add(sz)));
                    ix_info.known_targets = true;
                }
            } else if let Some(ix_slot) = self.fns[i].ix_param_slot
                && !f.is_pub
                && f.export_name.is_none()
                && f.interrupt_source.is_none()
                && !addr_taken_fns.contains(&i)
                && !state_method_fns.contains(&i)
            {
                let mut all_known = true;
                let mut saw_caller = false;
                for (caller_idx, calls) in direct_calls.iter().enumerate() {
                    let _ = caller_idx;
                    for (cidx, arg_bases) in calls {
                        if *cidx != i {
                            continue;
                        }
                        saw_caller = true;
                        match arg_bases.get(ix_slot as usize).copied().flatten() {
                            Some(RematPtrBase::Global {
                                gid, start, end, ..
                            }) => {
                                let g = &program.globals[gid as usize];
                                if g.volatile || g.owned_by_irq.is_some() {
                                    all_known = false;
                                    break;
                                }
                                ix_info.target_syms.insert(g.name.clone());
                                ix_info.target_syms.insert(z80_sym(&g.name));
                                if let Some(b) = g.fixed_addr.or_else(|| {
                                    layout.global_addrs.get(&gid).map(|&a| u32::from(a))
                                }) {
                                    let r = (
                                        b.saturating_add(u32::from(start)),
                                        b.saturating_add(u32::from(end)),
                                    );
                                    if !ix_info.target_ranges.contains(&r) {
                                        ix_info.target_ranges.push(r);
                                    }
                                } else {
                                    all_known = false;
                                    break;
                                }
                            }
                            _ => {
                                all_known = false;
                                break;
                            }
                        }
                    }
                    if !all_known {
                        break;
                    }
                }
                if saw_caller && all_known {
                    ix_info.known_targets = true;
                }
            }

            // Record callees that receive a non-zero-offset pointer derived from `ix_param_slot`
            // (or an unknown pointer) so `param_writes` offsets are only matched when sound.
            if let Some(ix_slot) = self.fns[i].ix_param_slot {
                let ix_pidx = ix_slot as u8;
                for (cidx, arg_bases) in &direct_calls[i] {
                    let csym = z80_sym(&program.functions[*cidx].name);
                    let shifted = arg_bases.iter().any(|ab| match ab {
                        Some(RematPtrBase::Param { param_idx, off }) if *param_idx == ix_pidx => {
                            *off != Some(0)
                        }
                        None => true,
                        _ => false,
                    });
                    if shifted {
                        ix_info.shifted_ix_callees.insert(csym);
                    }
                }
            }
            if ix_info.known_targets || !ix_info.shifted_ix_callees.is_empty() {
                info.fn_ix_bases.insert(sym.clone(), ix_info);
            }

            let sum = direct_writes[i].clone();
            let mut fast_sum = sum.clone();
            fast_sum.clobbers_ix = true;
            info.fn_writes.insert(format!("{sym}__ix"), fast_sum);
            info.fn_writes.insert(sym, sum);
        }
        for ef in &program.externs {
            let sum = FnWriteSummary {
                may_write_any: true,
                fixed_ranges: Vec::new(),
                written_syms: HashSet::new(),
                param_writes: Vec::new(),
                clobbers_ix: regalloc::extern_clobber_mask(ef).intersects(RegMask::IX),
                clobbers_iy: true,
            };
            info.fn_writes.insert(ef.name.clone(), sum.clone());
            info.fn_writes.insert(z80_sym(&ef.name), sum);
        }
        info
    }
}

/// Detects a trivial 2-arg 16-bit Q8.8 fixed-point multiply wrapper body whose Z80 codegen
/// reduces to a single tail-jump `jp __aun_mulfix_*` (#803).
fn detect_single_mulfix_q8_wrapper(program: &IrProgram, bb: &BasicBlock) -> Option<&'static str> {
    let mut param_of: HashMap<ValueId, u32> = HashMap::new();
    let mut mul_res: Option<(ValueId, &'static str)> = None;
    for inst in &bb.insts {
        match inst {
            IrInst::LoadLocal { dst, slot, .. } if *slot <= 1 => {
                param_of.insert(*dst, *slot);
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
                && program.type_size(from_ty) == 2
                && program.type_size(to_ty) == 2 =>
            {
                if let Some(&p) = param_of.get(val) {
                    param_of.insert(*dst, p);
                } else if let Some((mv, helper)) = mul_res
                    && mv == *val
                {
                    mul_res = Some((*dst, helper));
                } else {
                    return None;
                }
            }
            IrInst::BinOp {
                dst,
                op,
                mode,
                ty:
                    IrType::Fixed {
                        base: base @ (IntType::I16 | IntType::U16),
                        frac_bits: 8,
                    },
                lhs,
                rhs,
                ..
            } if mul_res.is_none()
                && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc)
                && matches!(mode, ArithMode::Wrapping | ArithMode::Checked) =>
            {
                let (Some(&pl), Some(&pr)) = (param_of.get(lhs), param_of.get(rhs)) else {
                    return None;
                };
                if pl == pr {
                    return None;
                }
                let helper = match (base, op) {
                    (IntType::I16, IrBinOp::MulFixedTrunc) => "__aun_mulfix_s16_trunc",
                    (IntType::I16, IrBinOp::Mul) => "__aun_mulfix_s16",
                    (IntType::U16, _) => "__aun_mulfix_u16",
                    _ => return None,
                };
                mul_res = Some((*dst, helper));
            }
            _ => return None,
        }
    }
    let (res_val, helper) = mul_res?;
    match bb.term {
        Terminator::Return(Some(rv)) if rv == res_val => Some(helper),
        _ => None,
    }
}
