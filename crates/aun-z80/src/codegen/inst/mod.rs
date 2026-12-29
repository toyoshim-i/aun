mod call;
mod local_addr;
mod mem_scalar;
mod state_pool;

use super::runtime::ranges_overlap;
use super::{EmitCtx, HlBase, IndexKey};
use crate::analysis::z80_sym;
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::{
    FnRegAlloc, RegLoc, RegMask, extern_clobber_mask, inst_internal_clobber_mask,
};
use aun_ir::*;
use std::collections::HashMap;

pub(super) use aun_ir::known_bits::{eval_inst_possible_bits, mask_up_to, type_possible_mask};

impl<'a> EmitCtx<'a> {
    pub(super) fn clear_hl_tracking(&mut self) {
        self.hl_ptr = None;
        self.hl_val = None;
    }

    /// Looks up a matching outlined `__aun_bank_{enter,exit}_*` helper for `Size` functions,
    /// preferring the variant that folds an immediately-following `__aun_dyn_bank_<group>` store (#861).
    pub(super) fn lookup_shared_bank_helper(
        &self,
        bb_idx: usize,
        inst_idx: usize,
        is_enter: bool,
        group: &str,
        banks: &[String],
        di_or_ei: bool,
    ) -> Option<&crate::codegen::runtime::SharedBankHelper> {
        if self.program.fn_opt_goal(self.func.id) != aun_ir::OptGoal::Size {
            return None;
        }
        let next_dyn = self.next_dyn_bank_store(bb_idx, inst_idx, group);
        next_dyn
            .and_then(|d| {
                self.shared_bank_helpers
                    .get(&crate::codegen::runtime::BankHelperKey::new(
                        is_enter,
                        group,
                        banks,
                        di_or_ei,
                        Some(d),
                    ))
            })
            .or_else(|| {
                self.shared_bank_helpers
                    .get(&crate::codegen::runtime::BankHelperKey::new(
                        is_enter, group, banks, di_or_ei, None,
                    ))
            })
    }

    /// Detects an immediately-following `StorePtr(__aun_dyn_bank_<group>, const_id)` after
    /// `BankEnter`/`BankExit` at `(bb_idx, inst_idx)` so codegen can call the folded helper (#861).
    pub(super) fn next_dyn_bank_store(
        &self,
        bb_idx: usize,
        inst_idx: usize,
        group: &str,
    ) -> Option<(u32, u8)> {
        let dyn_name = format!("__aun_dyn_bank_{group}");
        let dgid = self
            .program
            .globals
            .iter()
            .position(|g| g.name == dyn_name)? as u32;
        let bb = &self.func.blocks[bb_idx];
        let mut local_addr_gid: Option<(ValueId, u32)> = None;
        let mut local_const_int: Option<(ValueId, i64)> = None;
        for ni in &bb.insts[(inst_idx + 1)..] {
            match ni {
                IrInst::AddrGlobal { dst, global } => {
                    if *global == dgid {
                        local_addr_gid = Some((*dst, *global));
                    }
                }
                IrInst::ConstInt { dst, val, .. } => {
                    local_const_int = Some((*dst, *val));
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty: aun_ir::IrType::Int(aun_ir::IntType::U8),
                    volatile: false,
                } => {
                    let addr_ok = local_addr_gid.is_some_and(|(d, g)| d == *addr && g == dgid)
                        || matches!(
                            self.const_addr_srcs.get(addr),
                            Some(&crate::codegen::ConstAddrSrc::Global(g)) if g == dgid
                        );
                    let val_c = local_const_int
                        .filter(|&(d, _)| d == *val)
                        .map(|(_, v)| v)
                        .or_else(|| self.const_vals.get(val).copied());
                    if addr_ok
                        && let Some(v) = val_c
                        && (0..=255).contains(&v)
                    {
                        return Some((dgid, v as u8));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn invalidate_hl_on_store_ptr(&mut self, addr: ValueId, sz: u16) {
        if let Some((HlBase::RamPtr(ptr_addr), _)) = self.hl_ptr {
            if let Some(&(fixed_addr, true)) = self.const_addrs.get(&addr) {
                self.invalidate_hl_ram(fixed_addr, sz);
            } else if self
                .escaped_slot_ranges
                .iter()
                .any(|&(ea, esz)| ranges_overlap(ptr_addr, 2, ea, esz))
            {
                self.hl_ptr = None;
            }
        }
    }

    pub(super) fn emit_load_ptr_hl(&mut self, ptr: ValueId) {
        if let Some(&disp) = self.ix_addrs.get(&ptr) {
            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            self.emit_add_hl_const(disp as i16 as u16);
        } else {
            self.emit_load_hl_from(ptr);
        }
    }

    pub(super) fn emit_add_hl_const(&mut self, off: u16) {
        if (1..=3).contains(&off) {
            for _ in 0..off {
                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        } else if off > 0 {
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&off)).unwrap();
            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
    }

    pub(super) fn update_possible_bits(&mut self, inst: &IrInst) {
        if let IrInst::StoreLocal { slot, val, ty } = inst
            && !self.addr_taken_locals.contains(slot)
            && let Some(mask) = type_possible_mask(self.program, ty)
        {
            let b = self.possible_bits(*val) & mask;
            self.local_possible_bits.insert(*slot, b);
            return;
        }
        let bits = eval_inst_possible_bits(
            self.program,
            inst,
            self.u8_bound_vals,
            |v| self.const_vals.get(&v).copied(),
            |v| self.possible_bits(v),
            |slot, ty| {
                let mut mask = type_possible_mask(self.program, ty)?;
                if let Some((lo, hi)) = self.func.local_range(slot)
                    && lo >= 0
                    && hi <= 0xFFFF
                {
                    mask &= mask_up_to(hi as u16);
                }
                if let Some(&b) = self.local_possible_bits.get(&slot) {
                    Some(b & mask)
                } else if let Some(&b) = self.fn_slot_possible_bits.get(&slot) {
                    Some(b & mask)
                } else {
                    Some(mask)
                }
            },
        );
        if let (Some(dst), Some(b)) = (inst.dst(), bits) {
            self.possible_bits.insert(dst, b);
        }
    }

    pub(super) fn emit_inst(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        inst: &IrInst,
    ) -> Result<(), String> {
        self.update_possible_bits(inst);
        let val_sizes = &self.fa.val_sizes;
        let preserves_hl = matches!(
            inst,
            IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::LoadLocal { .. }
                | IrInst::StoreLocal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrFn { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::LoadPtr {
                    volatile: false,
                    ..
                }
                | IrInst::StorePtr { .. }
                | IrInst::Cast { .. }
                | IrInst::Assert { .. }
        );
        // 8-bit `BinOp`/`UnOp` instructions rarely touch `HL`; keep `hl_ptr`/`hl_val` across
        // emission and invalidate afterward only if any emitted instruction actually writes
        // `H`/`L` (or `B`/`C` when tracking `HlBase::BcReg`) (#597).
        let check_hl_after = matches!(inst, IrInst::BinOp { .. } | IrInst::UnOp { .. });
        let prev_a_val = self.last_a_val;
        let asm_len_before = self.asm.len();
        if !matches!(inst, IrInst::ExternCall { .. }) {
            self.last_a_val = None;
        }
        if !preserves_hl && !check_hl_after {
            self.clear_hl_tracking();
        }

        // Invalidate same-block shift CSE on any scratch write overlapping `prev_da`
        if let Some(d) = inst.dst()
            && let Some(da) = self.try_val_addr(d)
        {
            let dsz = val_sizes.get(&d).copied().unwrap_or(2).clamp(1, 4);
            self.shift_cse
                .retain(|&(src_a, _, _), &mut (_, pda)| pda != da && src_a != da);
            self.index_cse.retain(|(_, ik, _), &mut res_a| {
                let idx_ok = match *ik {
                    IndexKey::Reg(_) | IndexKey::Const(_) => true,
                    IndexKey::Mem(ia, isz) => !ranges_overlap(ia, isz, da, dsz),
                };
                idx_ok && !ranges_overlap(res_a, 2, da, dsz)
            });
        }
        // Invalidate same-block shift CSE, index CSE, and non-negative IX tracking on memory/local mutations
        match inst {
            IrInst::StoreLocal { slot, ty, .. } => {
                if self.fa.is_ix_slot(*slot) || self.fa.is_ix_alias_slot(*slot) {
                    self.index_cse.retain(|(b, _, _), _| !b.starts_with("ix:"));
                } else if self.fa.iy_local_slot.is_some_and(|(is, _)| is == *slot)
                    || self.fa.is_iy_alias_slot(*slot)
                    || self.fa.is_iy_stepped_slot(*slot)
                {
                    self.index_cse.retain(|(b, _, _), _| !b.starts_with("iy:"));
                } else if let Some(reg) = self.fa.reg_alloc.slot_reg(*slot) {
                    self.index_cse.retain(|(_, ik, _), _| match *ik {
                        IndexKey::Reg(rk) => !rk.mask().intersects(reg.mask()),
                        IndexKey::Mem(..) | IndexKey::Const(_) => true,
                    });
                } else if self.fa.remat_global_slots.contains_key(slot)
                    || self.fa.entry_direct_params.contains_key(slot)
                {
                    // Kept in global/entry register: StoreLocal does not write a RAM slot.
                } else if let Some(&sa) = self.layout.slot_addrs.get(&(self.func.id, *slot)) {
                    let ssz = self.program.type_size(ty).clamp(1, 4);
                    self.shift_cse
                        .retain(|&(src_a, _, _), _| !ranges_overlap(src_a, 2, sa, ssz));
                    self.index_cse.retain(|(_, ik, _), &mut res_a| {
                        let idx_ok = match *ik {
                            IndexKey::Reg(_) | IndexKey::Const(_) => true,
                            IndexKey::Mem(ia, isz) => !ranges_overlap(ia, isz, sa, ssz),
                        };
                        idx_ok && !ranges_overlap(res_a, 2, sa, ssz)
                    });
                }
            }
            IrInst::StorePtr { .. } => {
                self.shift_cse.clear();
                self.block_nonneg_ix = None;
                self.index_cse.retain(|(_, ik, _), _| match *ik {
                    IndexKey::Reg(_) | IndexKey::Const(_) => true,
                    IndexKey::Mem(ia, isz) => !self
                        .escaped_slot_ranges
                        .iter()
                        .any(|&(ea, esz)| ranges_overlap(ia, isz, ea, esz)),
                });
            }
            IrInst::LoadPtr { volatile: true, .. }
            | IrInst::MemSet { .. }
            | IrInst::BcdRight { .. }
            | IrInst::BcdFromInt { .. }
            | IrInst::BcdChain { .. }
            | IrInst::BcdChainConst { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::InlineAsm(_) => {
                self.shift_cse.clear();
                self.index_cse.clear();
                self.block_nonneg_ix = None;
            }
            _ => {}
        }
        match inst {
            IrInst::BcdCompare { .. }
            | IrInst::BcdRight { .. }
            | IrInst::BcdFromInt { .. }
            | IrInst::BcdChain { .. }
            | IrInst::BcdChainConst { .. }
            | IrInst::BcdByte { .. }
            | IrInst::BcdShiftByte { .. }
            | IrInst::Check { .. }
            | IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::StoreLocal { .. }
            | IrInst::AddrLocal { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::AddrFn { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. } => self.emit_inst_local_addr(bb_idx, inst_idx, inst)?,
            IrInst::BitCount {
                dst,
                op,
                src_ty,
                val,
                non_zero,
            } => self.emit_bitcount(*dst, *op, *src_ty, *val, *non_zero),
            IrInst::LoadPtr { .. }
            | IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::MakeSlice { .. }
            | IrInst::SlicePtr { .. }
            | IrInst::SliceLen { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. }
            | IrInst::FixedInt { .. }
            | IrInst::BinOp { .. }
            | IrInst::PortOut { .. }
            | IrInst::PortIn { .. }
            | IrInst::PortBitOut { .. }
            | IrInst::PortBitIn { .. }
            | IrInst::Assert { .. }
            | IrInst::Panic { .. } => self.emit_inst_mem_scalar(bb_idx, inst_idx, inst)?,
            IrInst::Call { .. } | IrInst::CallIndirect { .. } | IrInst::ExternCall { .. } => {
                self.emit_inst_call(bb_idx, inst_idx, inst)?
            }
            IrInst::StateTag { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::PoolElemAddr { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::DelayCycles { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::QueueIsEmpty { .. }
            | IrInst::QueueLen { .. }
            | IrInst::InlineAsm(_) => self.emit_inst_state_pool(bb_idx, inst_idx, inst)?,
            IrInst::Phi { .. } => {
                return Err("unexpected Phi in Z80 codegen (run destruct_ssa first)".to_string());
            }
            IrInst::Select { .. } => {
                return Err("unexpected Select in Z80 codegen".to_string());
            }
        }
        if check_hl_after && (self.hl_ptr.is_some() || self.hl_val.is_some()) {
            use crate::lir::{LirInst, LirItem, RegSet};
            let hl_bits = RegSet::r16(Reg16::HL);
            let bc_bits = RegSet::r16(Reg16::BC);
            let mut hl_clobbered = false;
            let mut bc_clobbered = false;
            for line in &self.asm.lines()[asm_len_before..] {
                if line.inline_asm
                    || line.annotations.barrier
                    || (matches!(
                        line.annotations.region,
                        Some(crate::lir::LirRegion::AsmBegin)
                    ) && line.annotations.clobbers.as_deref() != Some(&[]))
                {
                    hl_clobbered = true;
                    break;
                }
                match &line.item {
                    LirItem::Comment(_) | LirItem::Blank | LirItem::Label(_) => {}
                    LirItem::Inst(li) => {
                        let eff = li.effects();
                        if eff.is_reg_opaque()
                            || matches!(
                                li,
                                LirInst::Call { .. }
                                    | LirInst::Ret(_)
                                    | LirInst::Reti
                                    | LirInst::Retn
                            )
                            || eff.writes.intersects(hl_bits)
                        {
                            hl_clobbered = true;
                            break;
                        }
                        if eff.writes.intersects(bc_bits) {
                            bc_clobbered = true;
                        }
                    }
                    _ => {
                        hl_clobbered = true;
                        break;
                    }
                }
            }
            if hl_clobbered {
                self.clear_hl_tracking();
            } else if bc_clobbered && matches!(self.hl_ptr, Some((HlBase::BcReg, _))) {
                self.hl_ptr = None;
            }
        }
        if self.asm.len() == asm_len_before && self.last_a_val.is_none() {
            self.last_a_val = prev_a_val;
        }
        Ok(())
    }

    pub(super) fn expand_inline_asm_template(&mut self, template: &str) -> String {
        let uid = self.label_counter;
        self.label_counter += 1;
        let fn_sym = z80_sym(&self.func.name);
        expand_asm_template_for_program(self.program, &fn_sym, uid, template)
    }
}

pub(crate) fn expand_asm_template_for_program(
    program: &IrProgram,
    scope_sym: &str,
    uid: u32,
    template: &str,
) -> String {
    // Pass 1: expand `@aun_sym(name)` placeholders to Z80 symbol names.
    let mut pass1 = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(pos) = rest.find("@aun_sym(") {
        pass1.push_str(&rest[..pos]);
        let after = &rest[pos + "@aun_sym(".len()..];
        if let Some(end) = after.find(')') {
            let name = after[..end].trim();
            let resolved = resolve_z80_asm_symbol(program, name);
            pass1.push_str(&resolved);
            rest = &after[end + 1..];
        } else {
            pass1.push_str("@aun_sym(");
            rest = after;
        }
    }
    pass1.push_str(rest);

    // Pass 2: mangle local labels (`1$`, `.Lfoo`) per expansion site, skipping comments & strings.
    let mut out = String::with_capacity(pass1.len() + 32);
    let prefix = format!("__aun_asm_{scope_sym}_{uid}_");
    for (line_idx, line) in pass1.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        let mut in_str = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                out.push(b as char);
                if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if b == b'"' {
                in_str = true;
                out.push('"');
                i += 1;
                continue;
            }
            if b == b';' {
                out.push_str(&line[i..]);
                break;
            }
            let prev_is_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.');
            // Numeric local label: `1$` (not preceded by ident char or `0x` / `#`)
            if !prev_is_ident && b.is_ascii_digit() {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'$' {
                    let next_is_ident = j + 1 < bytes.len()
                        && (bytes[j + 1].is_ascii_alphanumeric() || bytes[j + 1] == b'_');
                    if !next_is_ident {
                        out.push_str(&prefix);
                        out.push('L');
                        out.push_str(&line[i..j]);
                        i = j + 1;
                        continue;
                    }
                }
            }
            // Dot-local label: `.L<ident>`
            if !prev_is_ident
                && b == b'.'
                && i + 2 < bytes.len()
                && bytes[i + 1] == b'L'
                && (bytes[i + 2].is_ascii_alphanumeric() || bytes[i + 2] == b'_')
            {
                let mut j = i + 2;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                out.push_str(&prefix);
                out.push_str(&line[i + 1..j]);
                i = j;
                continue;
            }
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn resolve_z80_asm_symbol(program: &IrProgram, name: &str) -> String {
    if let Some(g) = program.globals.iter().find(|g| g.name == name) {
        return g.export_name.clone().unwrap_or_else(|| z80_sym(&g.name));
    }
    if let Some(f) = program.functions.iter().find(|f| f.name == name) {
        return f.export_name.clone().unwrap_or_else(|| z80_sym(&f.name));
    }
    if let Some(e) = program.externs.iter().find(|e| e.name == name) {
        return e.name.clone();
    }
    z80_sym(name)
}

fn slice_val_only_uses_ptr(func: &IrFunction, v: ValueId) -> bool {
    let mut has_ptr_use = false;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst.uses_val(v) {
                if matches!(inst, IrInst::SlicePtr { slice, .. } if *slice == v) {
                    has_ptr_use = true;
                } else {
                    return false;
                }
            }
        }
        if matches!(
            bb.term,
            Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == v
        ) {
            return false;
        }
    }
    has_ptr_use
}

#[allow(clippy::too_many_arguments)]
fn can_defer_aligned256(
    program: &IrProgram,
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    eff_index: ValueId,
    const_vals: &HashMap<ValueId, i64>,
    val_in_reg: &HashMap<ValueId, RegLoc>,
    val_from_local: &HashMap<ValueId, SlotId>,
    ix_val_loads: &HashMap<ValueId, (i8, u16)>,
    fa: &crate::analysis::FnAnalysis,
    reg_alloc: &FnRegAlloc,
    fn_clobbers: &[RegMask],
    escaped_locals: &[bool],
) -> bool {
    for (bi, b) in func.blocks.iter().enumerate() {
        if bi != bb_idx
            && (b.insts.iter().any(|u| u.uses_val(dst))
                || matches!(
                    b.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == dst
                ))
        {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    if matches!(
        bb.term,
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == dst
    ) {
        return false;
    }
    let mut last_use: Option<usize> = None;
    for (j, u) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if !u.uses_val(dst) {
            continue;
        }
        let ok = match u {
            IrInst::LoadPtr { addr, ty, .. } => *addr == dst && program.type_size(ty) == 1,
            IrInst::StorePtr { addr, val, ty, .. } => {
                *addr == dst && *val != dst && program.type_size(ty) == 1
            }
            _ => false,
        };
        if !ok {
            return false;
        }
        last_use = Some(j);
    }
    let Some(lu) = last_use else {
        return true;
    };
    if const_vals.contains_key(&eff_index) {
        return true;
    }
    if let Some(&reg) = val_in_reg.get(&eff_index) {
        for inst in &bb.insts[inst_idx + 1..lu] {
            match inst {
                IrInst::StoreLocal { slot, .. }
                    if reg_alloc
                        .slot_reg(*slot)
                        .is_some_and(|r| r.mask().intersects(reg.mask())) =>
                {
                    return false;
                }
                IrInst::Call { func: cid, .. }
                    if fn_clobbers
                        .get(*cid as usize)
                        .copied()
                        .unwrap_or(RegMask::BC)
                        .intersects(reg.mask()) =>
                {
                    return false;
                }
                IrInst::CallIndirect { .. } => return false,
                IrInst::ExternCall { extern_fn, .. }
                    if extern_clobber_mask(&program.externs[*extern_fn as usize])
                        .intersects(reg.mask()) =>
                {
                    return false;
                }
                other
                    if inst_internal_clobber_mask(program, other, const_vals)
                        .intersects(reg.mask()) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        return true;
    }
    if let Some(&slot) = val_from_local.get(&eff_index) {
        let is_escaped = escaped_locals.get(slot as usize).copied().unwrap_or(true);
        for inst in &bb.insts[inst_idx + 1..lu] {
            match inst {
                IrInst::StoreLocal { slot: s, .. } if *s == slot => return false,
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
                | IrInst::InlineAsm(_)
                    if is_escaped =>
                {
                    return false;
                }
                _ => {}
            }
        }
        return true;
    }
    if ix_val_loads.contains_key(&eff_index) {
        for inst in &bb.insts[inst_idx + 1..lu] {
            match inst {
                IrInst::StoreLocal { slot, .. } if fa.is_ix_local_slot(*slot) => return false,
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
                | IrInst::InlineAsm(_) => return false,
                _ => {}
            }
        }
        return true;
    }
    false
}

impl<'a> EmitCtx<'a> {
    fn emit_bitcount(
        &mut self,
        dst: ValueId,
        op: aun_ir::BitCountOp,
        src_ty: IntType,
        val: ValueId,
        non_zero: bool,
    ) {
        if let Some(&c) = self.const_vals.get(&val) {
            let r = aun_ir::bitcount::eval_bitcount(op, src_ty, c);
            if r == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(u16::from(r))).unwrap();
            }
            self.emit_store_dst_a(dst);
            return;
        }
        if src_ty.byte_size() == 1 {
            self.emit_load_a_from(val);
        } else {
            self.emit_load_hl_from(val);
        }
        if let Some((flag, sym)) = super::runtime::bitcount_helper_info(op, src_ty, non_zero)
            && (self.size_bitcount_mask & flag) != 0
        {
            self.runtime_needs.bitcount |= flag;
            emit_inst!(self.asm, Call, b::symbol(sym.to_string())).unwrap();
        } else {
            let lp_lbl = self.fresh_label("bclp");
            let done_lbl = self.fresh_label("bcdn");
            super::runtime::emit_bitcount_inline(self.asm, op, src_ty, non_zero, lp_lbl, done_lbl);
        }
        self.emit_store_dst_a(dst);
    }

    pub(super) fn emit_memcopy_body(&mut self, len: u16) {
        let fn_hot = self.func.is_hot || self.func.unroll_hints.values().any(|&p| p > 0);
        if fn_hot && len <= 16 {
            self.asm
                .emit_region(crate::lir::LirRegion::AsmBegin)
                .unwrap();
            for _ in 0..len {
                self.asm.emit_instruction(crate::lir::LirInst::Ldi).unwrap();
            }
            self.asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();
        } else if fn_hot && len > 16 {
            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&len)).unwrap();
            let lp = self.fresh_label("ldi8");
            self.asm
                .emit_region(crate::lir::LirRegion::AsmBegin)
                .unwrap();
            for _ in 0..(len % 8) {
                self.asm.emit_instruction(crate::lir::LirInst::Ldi).unwrap();
            }
            self.asm
                .emit_item(crate::lir::LirItem::Label(lp.clone()))
                .unwrap();
            for _ in 0..8 {
                self.asm.emit_instruction(crate::lir::LirInst::Ldi).unwrap();
            }
            self.asm
                .emit_instruction(crate::lir::LirInst::Jp {
                    cond: Some(crate::lir::Cond::PE),
                    target: lp,
                })
                .unwrap();
            self.asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();
        } else {
            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&len)).unwrap();
            emit_inst!(self.asm, Ldir).unwrap();
        }
    }

    fn val_uses_reg_c(&self, v: ValueId) -> bool {
        matches!(
            self.val_in_reg.get(&v),
            Some(crate::regalloc::RegLoc::C | crate::regalloc::RegLoc::BC)
        )
    }

    /// Resolve a `ValueId` through single-store `LoadLocal` so adjacent port arithmetic
    /// (`port +% 1u8`) is visible even when `port` or `port + 1` was spilled to a local.
    fn peel_port_val(&self, mut v: ValueId) -> ValueId {
        for _ in 0..4 {
            let def = self
                .func
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .find(|i| i.dst() == Some(v));
            match def {
                Some(IrInst::LoadLocal { slot, .. }) => {
                    let mut stores = self
                        .func
                        .blocks
                        .iter()
                        .flat_map(|b| b.insts.iter())
                        .filter_map(|i| match *i {
                            IrInst::StoreLocal { slot: s, val, .. } if s == *slot => Some(val),
                            _ => None,
                        });
                    if let (Some(sole), None) = (stores.next(), stores.next()) {
                        v = sole;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        v
    }

    /// Return `true` if `StoreLocal { slot }` does NOT occur on any path from
    /// `(start_bb, start_idx + 1)` to `(end_bb, end_idx)` that does not pass through
    /// `start_bb` again (allowing outer-loop redefinitions that precede `start_bb`, #936).
    fn local_unmodified_between(
        &self,
        slot: u32,
        start_bb: usize,
        start_idx: usize,
        end_bb: usize,
        end_idx: usize,
    ) -> bool {
        if start_bb == end_bb {
            if start_idx >= end_idx {
                return false;
            }
            return !self.func.blocks[start_bb].insts[start_idx + 1..end_idx]
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot));
        }
        if self.func.blocks[start_bb].insts[start_idx + 1..]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            return false;
        }
        if self.func.blocks[end_bb].insts[..end_idx]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            return false;
        }
        let n = self.func.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, blk) in self.func.blocks.iter().enumerate() {
            blk.term.for_each_succ(|bid| {
                if let Some(pos) = self.func.blocks.iter().position(|b| b.id == bid) {
                    preds[pos].push(bi);
                }
            });
        }
        // Backward reachability from `end_bb` without crossing `start_bb`.
        let mut can_reach_end = vec![false; n];
        let mut bstack = vec![end_bb];
        can_reach_end[end_bb] = true;
        while let Some(b) = bstack.pop() {
            for &p in &preds[b] {
                if p != start_bb && !can_reach_end[p] {
                    can_reach_end[p] = true;
                    bstack.push(p);
                }
            }
        }
        // Forward reachability from `start_bb` restricted to blocks that can reach `end_bb`.
        let mut visited = vec![false; n];
        let mut fstack: Vec<usize> = Vec::new();
        let push_succs = |bb_i: usize, stack: &mut Vec<usize>, visited: &mut [bool]| {
            self.func.blocks[bb_i].term.for_each_succ(|bid| {
                if let Some(pos) = self.func.blocks.iter().position(|b| b.id == bid)
                    && pos != start_bb
                    && can_reach_end[pos]
                    && !visited[pos]
                {
                    visited[pos] = true;
                    stack.push(pos);
                }
            });
        };
        push_succs(start_bb, &mut fstack, &mut visited);
        while let Some(b) = fstack.pop() {
            if b == end_bb {
                continue;
            }
            if self.func.blocks[b]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            {
                return false;
            }
            push_succs(b, &mut fstack, &mut visited);
        }
        true
    }

    fn find_val_def(&self, v: ValueId) -> Option<(usize, usize, &IrInst)> {
        for (bi, b) in self.func.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst.dst() == Some(v) {
                    return Some((bi, ii, inst));
                }
            }
        }
        None
    }

    /// Return `true` if `a` and `b` denote the same runtime value: either identical `ValueId`s
    /// or `LoadLocal`s of the same `LocalId` that is never modified between `a` and `b`.
    fn same_port_base(&self, a: ValueId, b: ValueId) -> bool {
        if a == b {
            return true;
        }
        if let (
            Some((a_bb, a_idx, IrInst::LoadLocal { slot: sa, .. })),
            Some((b_bb, b_idx, IrInst::LoadLocal { slot: sb, .. })),
        ) = (self.find_val_def(a), self.find_val_def(b))
            && sa == sb
            && self.local_unmodified_between(*sa, a_bb, a_idx, b_bb, b_idx)
        {
            return true;
        }
        false
    }

    /// Return `Some(delta)` in `{-1, 0, +1}` if `target == prev + delta (mod 256)`.
    fn port_val_delta(&self, target: ValueId, prev: ValueId) -> Option<i8> {
        let t = self.peel_port_val(target);
        let p = self.peel_port_val(prev);
        if self.same_port_base(t, p) {
            return Some(0);
        }
        let check_add_const = |v: ValueId, base: ValueId| -> Option<i8> {
            let (_, _, def) = self.find_val_def(v)?;
            let IrInst::BinOp { op, lhs, rhs, .. } = *def else {
                return None;
            };
            let lhs_p = self.peel_port_val(lhs);
            let rhs_p = self.peel_port_val(rhs);
            let const_of = |cid: ValueId| -> Option<i64> {
                self.const_vals.get(&cid).copied().or_else(|| {
                    self.find_val_def(cid).and_then(|(_, _, i)| match *i {
                        IrInst::ConstInt { val, .. } => Some(val),
                        _ => None,
                    })
                })
            };
            match op {
                IrBinOp::Add => {
                    let c = if self.same_port_base(lhs_p, base) {
                        const_of(rhs)?
                    } else if self.same_port_base(rhs_p, base) {
                        const_of(lhs)?
                    } else {
                        return None;
                    };
                    match (c & 0xFF) as u8 {
                        1 => Some(1),
                        0xFF => Some(-1),
                        _ => None,
                    }
                }
                IrBinOp::Sub if self.same_port_base(lhs_p, base) => {
                    let c = const_of(rhs)?;
                    match (c & 0xFF) as u8 {
                        1 => Some(-1),
                        0xFF => Some(1),
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        if let Some(d) = check_add_const(t, p) {
            return Some(d);
        }
        check_add_const(p, t).map(|d| -d)
    }

    /// Check if `C` already holds `port` or `port +/- 1` from an earlier dynamic `PortOut`/`PortIn`
    /// in the same basic block with no intervening instruction that can clobber `C` (#936).
    pub(super) fn adjacent_port_c_delta(&self, port: ValueId, bb: usize, idx: usize) -> Option<i8> {
        let insts = &self.func.blocks[bb].insts;
        for prev_inst in insts[..idx].iter().rev() {
            match prev_inst {
                IrInst::PortOut { port: prev_p, .. } => {
                    if self.const_vals.contains_key(prev_p) {
                        continue;
                    }
                    let d = self.port_val_delta(port, *prev_p)?;
                    if d != 0 && self.val_uses_reg_c(*prev_p) {
                        return None;
                    }
                    return Some(d);
                }
                IrInst::PortIn { dst, port: prev_p } => {
                    if self.val_uses_reg_c(*dst) {
                        return None;
                    }
                    if self.const_vals.contains_key(prev_p) {
                        continue;
                    }
                    let d = self.port_val_delta(port, *prev_p)?;
                    if d != 0 && self.val_uses_reg_c(*prev_p) {
                        return None;
                    }
                    return Some(d);
                }
                IrInst::ConstInt { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op:
                        IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitOr | IrBinOp::BitAnd | IrBinOp::BitXor,
                    ty: IrType::Int(IntType::U8 | IntType::I8),
                    ..
                } if !self.val_uses_reg_c(*dst) => continue,
                IrInst::LoadLocal { dst, ty, .. }
                    if ty.byte_size(&self.program.structs) == 1 && !self.val_uses_reg_c(*dst) =>
                {
                    continue;
                }
                IrInst::StoreLocal { ty, .. } if ty.byte_size(&self.program.structs) == 1 => {
                    continue;
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn load_port_c(&mut self, port: ValueId, bb: usize, idx: usize) {
        if let Some(delta) = self.adjacent_port_c_delta(port, bb, idx) {
            match delta {
                0 => return,
                1 => {
                    emit_inst!(self.asm, Inc, b::r8(Reg8::C)).unwrap();
                    return;
                }
                -1 => {
                    emit_inst!(self.asm, Dec, b::r8(Reg8::C)).unwrap();
                    return;
                }
                _ => {}
            }
        }
        if let Some(reg) = self.val_in_reg.get(&port) {
            if reg.reg8_name() != "c" {
                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::arg(&reg.reg8_name())).unwrap();
            }
        } else {
            self.emit_load_a_from(port);
            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
        }
    }
}
