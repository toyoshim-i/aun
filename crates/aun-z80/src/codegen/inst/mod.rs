mod call;
mod local_addr;
mod mem_scalar;
mod state_pool;

use super::runtime::ranges_overlap;
use super::{EmitCtx, HlBase, IndexKey};
use crate::analysis::{is_signed_ty, z80_sym};
use crate::lir::builder as b;
use crate::lir::Reg16;
use crate::regalloc::{
    FnRegAlloc, RegLoc, RegMask, extern_clobber_mask, inst_internal_clobber_mask,
};
use aun_ir::*;
use std::collections::{HashMap, HashSet};

#[inline]
pub(super) fn mask_up_to(n: u16) -> u16 {
    if n == 0 {
        0
    } else {
        0xFFFFu16 >> n.leading_zeros()
    }
}

#[inline]
pub(super) fn type_possible_mask(program: &IrProgram, ty: &IrType) -> Option<u16> {
    if *ty == IrType::Bool {
        Some(1)
    } else {
        match program.type_size(ty) {
            1 => Some(0x00FF),
            2 => Some(0xFFFF),
            _ => None,
        }
    }
}

pub(super) fn eval_inst_possible_bits(
    program: &IrProgram,
    inst: &IrInst,
    u8_bound_vals: &HashSet<ValueId>,
    get_const: impl Fn(ValueId) -> Option<i64>,
    get_bits: impl Fn(ValueId) -> u16,
    get_slot_bits: impl Fn(SlotId, &IrType) -> Option<u16>,
) -> Option<u16> {
    match inst {
        IrInst::ConstInt { ty, val, .. } => {
            if *ty == IrType::Bool {
                Some(((*val != 0) as u16) & 1)
            } else {
                match program.type_size(ty) {
                    1 => Some((*val as u16) & 0x00FF),
                    2 => Some(*val as u16),
                    _ => None,
                }
            }
        }
        IrInst::ConstBool { val, .. } => Some(if *val { 1 } else { 0 }),
        IrInst::Cast {
            val,
            from_ty,
            to_ty,
            ..
        } => {
            let from_sz = program.type_size(from_ty);
            let to_sz = program.type_size(to_ty);
            if matches!(from_ty, IrType::Fixed { .. }) || matches!(to_ty, IrType::Fixed { .. }) {
                return type_possible_mask(program, to_ty);
            }
            if *to_ty == IrType::Bool {
                Some(1)
            } else if to_sz == 1 {
                Some(get_bits(*val) & 0x00FF)
            } else if to_sz == 2 {
                match from_sz {
                    1 if !is_signed_ty(from_ty) => Some(get_bits(*val) & 0x00FF),
                    1 => {
                        let vb = get_bits(*val) & 0x00FF;
                        Some(if (vb & 0x0080) == 0 { vb } else { 0xFFFF })
                    }
                    2 => Some(get_bits(*val)),
                    4 if u8_bound_vals.contains(val) => Some(0x00FF),
                    _ => Some(0xFFFF),
                }
            } else {
                None
            }
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let sz = program.type_size(ty);
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) || *ty == IrType::Bool
            {
                Some(1)
            } else if matches!(ty, IrType::Fixed { .. })
                && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div)
            {
                type_possible_mask(program, ty)
            } else if sz == 1 {
                let signed = is_signed_ty(ty);
                let lb = get_bits(*lhs) & 0x00FF;
                let rb = get_bits(*rhs) & 0x00FF;
                let b = match op {
                    IrBinOp::BitAnd => lb & rb,
                    IrBinOp::BitOr | IrBinOp::BitXor => lb | rb,
                    IrBinOp::Shl => match get_const(*rhs) {
                        Some(k) if k >= 8 => 0,
                        Some(k) if k >= 0 => (lb << (k as u32)) & 0x00FF,
                        _ => 0x00FF,
                    },
                    IrBinOp::Shr if !signed || (lb & 0x0080) == 0 => match get_const(*rhs) {
                        Some(k) if k >= 8 => 0,
                        Some(k) if k >= 0 => lb >> (k as u32),
                        _ => 0x00FF,
                    },
                    IrBinOp::Rem if !signed => match get_const(*rhs) {
                        Some(m) if m > 0 => mask_up_to(((m as u64 - 1).min(255)) as u16),
                        _ => 0x00FF,
                    },
                    IrBinOp::Div if !signed => match get_const(*rhs) {
                        Some(d) if d > 0 => mask_up_to(((lb as u64) / (d as u64)).min(255) as u16),
                        _ => 0x00FF,
                    },
                    IrBinOp::Add if !signed => {
                        let sum = (lb as u32) + (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(sum.min(255) as u16)
                        } else if sum <= 255 {
                            mask_up_to(sum as u16)
                        } else {
                            0x00FF
                        }
                    }
                    IrBinOp::Mul if !signed => {
                        let prod = (lb as u32) * (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(prod.min(255) as u16)
                        } else if prod <= 255 {
                            mask_up_to(prod as u16)
                        } else {
                            0x00FF
                        }
                    }
                    _ => 0x00FF,
                };
                Some(b)
            } else if sz == 2 {
                let signed = is_signed_ty(ty);
                let lb = get_bits(*lhs);
                let rb = get_bits(*rhs);
                let b = match op {
                    IrBinOp::BitAnd => lb & rb,
                    IrBinOp::BitOr | IrBinOp::BitXor => lb | rb,
                    IrBinOp::Shl => match get_const(*rhs) {
                        Some(k) if k >= 16 => 0,
                        Some(k) if k >= 0 => lb.wrapping_shl(k as u32),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Shr if !signed || (lb & 0x8000) == 0 => match get_const(*rhs) {
                        Some(k) if k >= 16 => 0,
                        Some(k) if k >= 0 => lb >> (k as u32),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Rem if !signed => match get_const(*rhs) {
                        Some(m) if m > 0 => mask_up_to(((m as u64 - 1).min(0xFFFF)) as u16),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Div if !signed => match get_const(*rhs) {
                        Some(d) if d > 0 => {
                            mask_up_to(((lb as u64) / (d as u64)).min(0xFFFF) as u16)
                        }
                        _ => 0xFFFF,
                    },
                    IrBinOp::Add if !signed => {
                        let sum = (lb as u32) + (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(sum.min(0xFFFF) as u16)
                        } else if sum <= 0xFFFF {
                            mask_up_to(sum as u16)
                        } else {
                            0xFFFF
                        }
                    }
                    _ => 0xFFFF,
                };
                Some(b)
            } else {
                None
            }
        }
        IrInst::LoadLocal { slot, ty, .. } => get_slot_bits(*slot, ty),
        IrInst::Phi { ty, incoming, .. } => {
            if *ty == IrType::Bool {
                Some(1)
            } else {
                let mask = type_possible_mask(program, ty)?;
                let mut acc = 0u16;
                for &(_, v) in incoming {
                    acc |= get_bits(v);
                }
                Some(acc & mask)
            }
        }
        IrInst::LoadPtr { ty, .. } | IrInst::UnOp { ty, .. } => type_possible_mask(program, ty),
        IrInst::FixedInt {
            base, frac_bits, ..
        } => {
            if base.byte_size() == 1 {
                Some(0x00FF)
            } else if base.byte_size() == 2
                && !base.is_signed()
                && *frac_bits > 0
                && *frac_bits < 16
            {
                Some(0xFFFFu16 >> (*frac_bits as u32))
            } else {
                None
            }
        }
        IrInst::Call { func: cid, .. } => {
            type_possible_mask(program, &program.functions[*cid as usize].ret_ty)
        }
        IrInst::ExternCall { extern_fn: eid, .. } => program.externs[*eid as usize]
            .ret
            .as_ref()
            .and_then(|(rty, _)| type_possible_mask(program, rty)),
        IrInst::PortIn { .. } | IrInst::StateTag { .. } => Some(0x00FF),
        IrInst::QueueIsEmpty { .. } => Some(1),
        _ => None,
    }
}

impl<'a> EmitCtx<'a> {
    pub(super) fn clear_hl_tracking(&mut self) {
        self.hl_ptr = None;
        self.hl_val = None;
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
                let mask = type_possible_mask(self.program, ty)?;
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
                | IrInst::StorePtr {
                    volatile: false,
                    ..
                }
                | IrInst::Cast { .. }
                | IrInst::Assert { .. }
        );
        if !preserves_hl {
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
                if self.fa.ix_local_slot == Some(*slot) {
                    self.index_cse.retain(|(b, _, _), _| !b.starts_with("ix:"));
                } else if let Some(reg) = self.fa.reg_alloc.slot_reg(*slot) {
                    self.index_cse.retain(|(_, ik, _), _| match *ik {
                        IndexKey::Reg(rk) => !rk.mask().intersects(reg.mask()),
                        IndexKey::Mem(..) | IndexKey::Const(_) => true,
                    });
                } else if self.fa.remat_global_slots.contains_key(slot) {
                    // Rematerialized global slot: StoreLocal is elided, no RAM slot written.
                } else {
                    let sa = self.layout.slot_addrs[&(self.func.id, *slot)];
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
            | IrInst::InlineAsm { .. } => {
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
            | IrInst::Assert { .. }
            | IrInst::Panic { .. } => self.emit_inst_mem_scalar(bb_idx, inst_idx, inst)?,
            IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. } => self.emit_inst_call(bb_idx, inst_idx, inst)?,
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
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::QueueIsEmpty { .. }
            | IrInst::QueueLen { .. }
            | IrInst::InlineAsm { .. } => self.emit_inst_state_pool(bb_idx, inst_idx, inst)?,
            IrInst::Phi { .. } => {
                return Err("unexpected Phi in Z80 codegen (run destruct_ssa first)".to_string());
            }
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
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
                {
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
        return g
            .export_name
            .clone()
            .unwrap_or_else(|| z80_sym(&g.name));
    }
    if let Some(f) = program.functions.iter().find(|f| f.name == name) {
        return f
            .export_name
            .clone()
            .unwrap_or_else(|| z80_sym(&f.name));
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
    ix_local_slot: Option<SlotId>,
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
                | IrInst::InlineAsm { .. }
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
        return true;
    }
    false
}
