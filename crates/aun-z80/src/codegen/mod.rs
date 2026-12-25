//! Phase 1 Z80 code generator lowering `aun-ir` + *Uchiguri* static RAM layout to Z80 assembly.
use crate::lir::builder as b;

// Construct instructions directly; strings are reserved for symbol names and
// explicit inline assembly, never reparsed generated instructions.
macro_rules! emit_inst {
    ($out:expr, $op:ident $(, $arg:expr)* $(,)?) => {
        $out.emit_instruction(b::build(b::Opcode::$op, vec![$($arg),*]))
    };
}

mod bcd;
mod binop;
pub(crate) mod func;
mod inst;
mod par_emit;
mod runtime;
pub(crate) use runtime::owned_smc_table_states;

use crate::CompileOptions;
pub use crate::analysis::z80_sym;
use crate::analysis::{ConstAddrSrc, FnAnalysis, ProgramAnalysis};
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::overlay::{ExternalAsm, LoadOpSpec, OverlayOwner, OverlayPlan};
use crate::regalloc::{RegLoc, RegMask};
use crate::uchiguri::RamLayout;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(super) struct TrampolineKey {
    pub machine_id: u32,
    pub from_state: Option<u8>,
    pub to_state: u8,
    pub copy_start: u16,
    pub copy_end: u16,
}

impl TrampolineKey {
    pub(super) fn label(self) -> String {
        match self.from_state {
            Some(f) => format!(
                "__aun_tr_m{}_f{}_t{}_{}_{}",
                self.machine_id, f, self.to_state, self.copy_start, self.copy_end
            ),
            None => format!(
                "__aun_tr_m{}_dyn_t{}_{}_{}",
                self.machine_id, self.to_state, self.copy_start, self.copy_end
            ),
        }
    }
}

/// Resolves a function call/jump target symbol or concrete overlay address.
/// During Pass 1 (before overlays are linked), emits deterministic non-zero `0xF001 + fid`
/// placeholders so Resident instructions keep fixed width across Pass 1 -> Pass 3.
pub(super) fn resolve_fn_target(
    program: &IrProgram,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    fid: u32,
) -> String {
    let sym = z80_sym(&program.functions[fid as usize].name);
    if !plan.is_fn_in_overlay(fid as usize) {
        return sym;
    }
    if let Some(&addr) = resolved_overlay_syms.get(&sym) {
        return format!("0x{addr:04X}");
    }
    if pass1_placeholders {
        return format!("0x{:04X}", 0xF001u16.wrapping_add(fid as u16));
    }
    sym
}

pub(super) fn resolve_extern_target(
    program: &IrProgram,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    eid: u32,
) -> String {
    let ef = &program.externs[eid as usize];
    let sym = program
        .naked_bodies
        .get(&eid)
        .and_then(|b| b.export_name.clone())
        .unwrap_or_else(|| z80_sym(&ef.name));
    let in_overlay = ef
        .owner_state
        .is_some_and(|st| plan.blobs.iter().any(|b| (b.machine_id, b.state_id) == st));
    if !in_overlay {
        return sym;
    }
    if let Some(&addr) = resolved_overlay_syms.get(&sym) {
        return format!("0x{addr:04X}");
    }
    if pass1_placeholders {
        return format!("0x{:04X}", 0xF801u16.wrapping_add(eid as u16));
    }
    sym
}

pub(super) fn resolve_state_method_target(
    program: &IrProgram,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    mdef: &MachineDef,
    st: &StateDef,
    method: &str,
) -> String {
    if let Some(&fid) = st.methods.get(method) {
        return resolve_fn_target(
            program,
            plan,
            resolved_overlay_syms,
            pass1_placeholders,
            fid,
        );
    }
    if let Some(&eid) = program
        .naked_state_methods
        .get(&(mdef.id, method.to_string()))
        .and_then(|mp| mp.get(&st.id))
    {
        return resolve_extern_target(
            program,
            plan,
            resolved_overlay_syms,
            pass1_placeholders,
            eid,
        );
    }
    "__aun_noop_ret".to_string()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum IndexKey {
    Reg(RegLoc),
    Mem(u16, u16), // (addr, byte_size)
    Const(i64),
}

/// Fused 8-bit term `((x_v & mask8) as u16) << k` in a `u16` shift or `BitOr` pack.
#[derive(Clone, Copy, Debug)]
pub(super) struct U8PackTerm {
    pub x_v: ValueId,
    pub k: u8,
    pub mask8: u8,
}

/// Action for an instruction participating in a `DE`-accumulated `u16` bit-pack `BitOr` chain.
#[derive(Clone, Debug)]
pub(super) enum BitPackAction {
    U8Term {
        pre_other: Option<ValueId>,
        term: U8PackTerm,
    },
    Other16 {
        val: ValueId,
        val2: Option<ValueId>,
    },
    Finish {
        tail_u8: Option<U8PackTerm>,
        tail_other1: Option<ValueId>,
        tail_other2: Option<ValueId>,
        const_lo: u8,
        const_hi: u8,
    },
}

/// Tracks optional runtime helpers referenced during Z80 codegen so unused helpers
/// add 0 bytes to emitted programs.
#[derive(Default)]
pub(super) struct RuntimeNeeds {
    pub panic_stub: bool,
    pub jp_iy: bool,
    pub jp_hl: bool,
    pub cmp_s16: bool,
    pub memzero: bool,
    pub memzero8: bool,
    pub mul8: bool,
    pub mul16: bool,
    pub mul16x8: bool,
    pub mul32: bool,
    pub mulu16_32: bool,
    pub muls16_32: bool,
    pub mulfix16_u16: bool,
    pub mulfix16: bool,
    pub mulfix16_trunc: bool,
    pub umulsat: bool,
    pub smulsat: bool,
    pub umulsat32: bool,
    pub smulsat32: bool,
    pub udiv32_8: bool,
    pub udiv32: bool,
    pub sdiv32: bool,
    pub udiv16: bool,
    pub sdiv16: bool,
    pub udiv8: bool,
    pub sdiv8: bool,
    pub bcd_from_int: BTreeSet<(aun_ir::IntType, u8)>,
    pub trampolines: BTreeSet<TrampolineKey>,
}

/// Shared read-only program environment for emitting all functions into Z80 assembly.
pub(super) struct EmitGlobalEnv<'a> {
    pub program: &'a IrProgram,
    pub analysis: &'a ProgramAnalysis,
    pub layout: &'a RamLayout,
    pub opts: CompileOptions,
    pub shared_muls: &'a BTreeSet<u16>,
    pub shared_bank_helpers: &'a HashMap<runtime::BankHelperKey, runtime::SharedBankHelper>,
    pub use_cmp_s16_helper: bool,
    pub use_memzero_helper: bool,
    pub use_mul16_helper: bool,
    pub plan: &'a OverlayPlan,
    pub resolved_overlay_syms: &'a HashMap<String, u16>,
    pub pass1_placeholders: bool,
}

fn count_size_mul16_sites(program: &IrProgram, analysis: &ProgramAnalysis) -> usize {
    let mut sites = 0usize;
    for (fi, f) in program.functions.iter().enumerate() {
        let size_goal =
            program.fn_opt_goal(f.id) == aun_ir::OptGoal::Size && f.cycle_budget.is_none();
        if f.is_test
            || f.blocks.is_empty()
            || f.cycle_budget.is_some()
            || (!size_goal && analysis.fns.get(fi).is_some_and(|fa| fa.is_loop_hot))
        {
            continue;
        }
        let consts: HashSet<ValueId> = f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|inst| match inst {
                IrInst::ConstInt { dst, .. } => Some(*dst),
                _ => None,
            })
            .collect();
        for b in &f.blocks {
            for inst in &b.insts {
                if let IrInst::BinOp {
                    op: IrBinOp::Mul,
                    mode,
                    ty: IrType::Int(IntType::U16 | IntType::I16),
                    lhs,
                    rhs,
                    ..
                } = inst
                    && *mode != ArithMode::Saturating
                    && !consts.contains(lhs)
                    && !consts.contains(rhs)
                {
                    sites += 1;
                }
            }
        }
    }
    sites
}

fn count_size_memzero_sites(program: &IrProgram, layout: &RamLayout) -> (usize, usize) {
    let mut sites_8 = 0usize;
    let mut sites_16 = 0usize;
    for f in &program.functions {
        if f.is_test
            || f.blocks.is_empty()
            || program.fn_opt_goal(f.id) != aun_ir::OptGoal::Size
            || f.cycle_budget.is_some()
        {
            continue;
        }
        let mut zero_vals: HashSet<ValueId> = HashSet::new();
        for b in &f.blocks {
            for inst in &b.insts {
                if let IrInst::ConstInt { dst, val: 0, .. } = inst {
                    zero_vals.insert(*dst);
                }
            }
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if let IrInst::MemSet { val, len, .. } = inst
                    && *len >= 12
                    && zero_vals.contains(val)
                {
                    if *len <= 256 {
                        sites_8 += 1;
                    } else {
                        sites_16 += 1;
                    }
                }
            }
        }
    }
    if program.opt_goal == aun_ir::OptGoal::Size {
        for entry in &layout.global_entries {
            if entry.size < 5 {
                continue;
            }
            if let Some(g) = program.globals.get(entry.global_id as usize)
                && g.zero_on_enter
                && !g.in_rom
                && !g.is_extern
                && g.owner_state.is_some()
            {
                if entry.size <= 256 {
                    sites_8 += 1;
                } else {
                    sites_16 += 1;
                }
            }
        }
    }
    (sites_8, sites_16)
}

/// Returns `true` when all `size` bytes at `(ix/iy + disp)` fit within the signed `i8`
/// displacement range `-128..=127`.
pub(crate) fn index_disp_fits(disp: i8, size: u16) -> bool {
    size > 0 && i32::from(disp) + i32::from(size) - 1 <= 127
}

pub(super) fn emit_add_hl_disp_preserve_de(asm: &mut LirEmission, disp: i8) {
    match disp {
        0 => {}
        1..=3 => {
            for _ in 0..disp {
                emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        }
        -3..=-1 => {
            for _ in 0..(-disp) {
                emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
            }
        }
        _ => {
            emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&(disp as i16 as u16))).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
        }
    }
}

pub(super) fn emit_add_hl_disp_clobber_de(asm: &mut LirEmission, disp: i8) {
    match disp {
        0 => {}
        1..=3 => {
            for _ in 0..disp {
                emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        }
        -3..=-1 => {
            for _ in 0..(-disp) {
                emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
            }
        }
        _ => {
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&(disp as i16 as u16))).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
    }
}

pub(super) fn fmt_uchiguri_imm(ram_base: u16, addr: u16) -> b::Arg {
    if addr >= ram_base {
        b::offset(b::symbol("__aun_ram"), i32::from(addr - ram_base))
    } else {
        b::arg(&addr)
    }
}
pub(super) fn fmt_uchiguri_mem(ram_base: u16, addr: u16) -> b::Arg {
    b::mem(fmt_uchiguri_imm(ram_base, addr))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HlBase {
    RamPtr(u16),
    BcReg,
}

/// Base page representation for deferred 256-byte-aligned byte-table indexing (#825).
#[derive(Clone, Debug)]
pub(crate) enum Aligned256Base {
    /// Fixed address `(hi, lo)` where `lo == 0 || lo + len <= 256`.
    Fixed { hi: u8, lo: u8 },
    /// 256-byte aligned ROM symbol (`.bndry 256`, guaranteed low byte == 0).
    SymHi(crate::lir::SymExpr),
}

/// Mutable per-function / per-basic-block lowering state used while emitting a function.
pub(super) struct EmitCtx<'a> {
    pub program: &'a IrProgram,
    pub analysis: &'a ProgramAnalysis,
    pub func: &'a IrFunction,
    pub fa: &'a FnAnalysis,
    pub layout: &'a RamLayout,
    pub scratch_base: u16,
    pub val_offsets: &'a [u16],
    pub opts: CompileOptions,
    pub shared_muls: &'a BTreeSet<u16>,
    pub shared_bank_helpers: &'a HashMap<runtime::BankHelperKey, runtime::SharedBankHelper>,
    pub last_folded_dyn_bank: Option<(u32, u8)>,
    pub fused_skip_insts: &'a HashSet<(usize, usize)>,
    pub fused_ix_step: &'a HashMap<ValueId, i16>,
    pub fused_reg_step: &'a HashMap<ValueId, i16>,
    pub fused_index_u8_cast: &'a HashMap<ValueId, ValueId>,
    pub fused_xor_shift: &'a HashMap<ValueId, (ValueId, IrBinOp, u8)>,
    pub fused_shr_u8: &'a HashMap<ValueId, (ValueId, u8, bool)>,
    pub fused_u8_avg: &'a HashMap<ValueId, (ValueId, ValueId)>,
    pub fused_rot1_u8: &'a HashMap<ValueId, (ValueId, bool)>,
    pub fused_rot1_carry_branch: &'a HashMap<ValueId, bool>,
    /// Bool comparison results whose uses only inspect truthiness (`0` vs non-zero) (#572).
    pub truthy_only_bools: &'a HashSet<ValueId>,
    pub fused_hi8_u8: &'a HashMap<ValueId, ValueId>,
    pub fused_u8_shl16: &'a HashMap<ValueId, U8PackTerm>,
    pub fused_bitor_u8_term: &'a HashMap<ValueId, (ValueId, U8PackTerm)>,
    pub fused_byte_pack: &'a HashMap<ValueId, (ValueId, ValueId)>,
    pub bitpack_actions: &'a HashMap<ValueId, BitPackAction>,
    pub fused_divrem_partner: &'a HashMap<ValueId, (IrBinOp, ValueId)>,
    pub fused_mul16_32_cast: &'a HashMap<ValueId, (ValueId, u16)>,
    pub fused_bitor_zero_leaves: &'a HashMap<ValueId, Vec<ValueId>>,
    pub fused_sign_diff_cmp: &'a HashMap<ValueId, (ValueId, ValueId, bool)>,
    pub u8_bound_vals: &'a HashSet<ValueId>,
    pub u16_bound_vals: &'a HashSet<ValueId>,
    pub i16_bound_vals: &'a HashSet<ValueId>,
    pub fn_possible_bits: &'a HashMap<ValueId, u16>,
    pub fn_slot_possible_bits: &'a HashMap<SlotId, u16>,
    pub body_save_ix: bool,
    pub addr_taken_locals: &'a HashSet<SlotId>,
    pub escaped_slot_ranges: &'a [(u16, u16)],
    pub block_nonneg_ix: Option<i8>,
    pub nonneg_vals: BTreeSet<ValueId>,
    pub const_vals: HashMap<ValueId, i64>,
    pub possible_bits: HashMap<ValueId, u16>,
    pub local_possible_bits: HashMap<SlotId, u16>,
    pub de_d_init: bool,
    pub de_e_init: bool,
    pub const_addrs: HashMap<ValueId, (u16, bool)>,
    pub const_addr_srcs: HashMap<ValueId, ConstAddrSrc>,
    pub const_addr_loads: HashMap<ValueId, (u16, bool)>,
    /// Single-use `bb0` `LoadLocal` value currently sitting directly in `A` from param 0 (#150).
    pub entry_a_val: Option<ValueId>,
    /// SSA value currently live in `A` right after `emit_store_dst_a` (cleared on any emitted
    /// instruction that does not end with `emit_store_dst_a`, #570).
    pub last_a_val: Option<ValueId>,
    pub rom_addrs: HashMap<ValueId, (String, u16)>,
    pub val_aliases: HashMap<ValueId, u16>,
    pub val_from_local: HashMap<ValueId, SlotId>,
    pub const_slices: HashMap<ValueId, (ValueId, ValueId)>,
    pub ix_addrs: HashMap<ValueId, i8>,
    pub inner_ix_addrs: HashMap<ValueId, i8>,
    pub outer_ix_addrs: HashMap<ValueId, i8>,
    pub ix_param_addr_vals: HashMap<ValueId, i8>,
    pub iy_param_addr_vals: HashMap<ValueId, i8>,
    pub outer_ix_param_addr_vals: HashMap<ValueId, i8>,
    pub in_inner_ix_region: bool,
    pub outer_ix_spill_addr: Option<u16>,
    pub ix_val_loads: HashMap<ValueId, (i8, u16)>,
    pub iy_addrs: HashMap<ValueId, i8>,
    pub iy_bb_ptr_target: Option<ValueId>,
    pub aligned256_addrs: HashMap<ValueId, (Aligned256Base, ValueId)>,
    pub val_in_reg: HashMap<ValueId, RegLoc>,
    pub shift_cse: HashMap<(u16, bool, bool), (u8, u16)>,
    pub index_cse: HashMap<(String, IndexKey, u16), u16>,
    pub hl_ptr: Option<(HlBase, i32)>,
    pub hl_val: Option<ValueId>,
    /// Next `(bb_idx, inst_idx)` `StoreLocal` already emitted directly via `ld (nn), de` in
    /// `LoadPtr` so `HL` stays intact for sequential field walking (#638).
    pub fused_de_store: Option<(usize, usize)>,
    pub label_counter: u32,
    pub plan: &'a OverlayPlan,
    pub resolved_overlay_syms: &'a HashMap<String, u16>,
    pub pass1_placeholders: bool,
    pub cur_bb_is_tail_return_none: bool,
    pub cur_bb_in_loop: bool,
    pub cur_bb_inst_len: usize,
    pub cmp_s16_helper_mode: binop::CmpS16HelperMode,
    pub use_memzero_helper: bool,
    pub use_mul16_helper: bool,
    pub tail_jumped_trampoline: bool,
    pub tail_cold_stubs: LirEmission,
    pub runtime_needs: &'a mut RuntimeNeeds,
    pub asm: &'a mut LirEmission,
}

impl<'a> EmitCtx<'a> {
    pub(super) fn possible_bits(&self, v: ValueId) -> u16 {
        if let Some(&c) = self.const_vals.get(&v) {
            return c as u16;
        }
        match (
            self.possible_bits.get(&v).copied(),
            self.fn_possible_bits.get(&v).copied(),
        ) {
            (Some(a), Some(b)) => a & b,
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => 0xFFFF,
        }
    }

    pub(super) fn iy_target_matches(&self, dst: ValueId) -> bool {
        self.iy_bb_ptr_target == Some(dst)
            || self.fa.iy_local_slot.is_some_and(|(_, v)| v == dst)
            || self.fa.iy_fn_ptr == Some(dst)
    }

    pub(super) fn record_ix_addr(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        dst: ValueId,
        disp: i8,
    ) {
        self.ix_addrs.insert(dst, disp);
        if let Some(ref reg) = self.fa.ix_inner_region
            && !reg.use_iy
        {
            let bb_id = self.func.blocks[bb_idx].id;
            let pre_after_init = matches!(
                reg.kind,
                crate::analysis::IxInnerKind::LocalSlot { init_inst_idx }
                    if reg.pre_bb_idx == bb_idx && inst_idx >= init_inst_idx
            );
            if !reg.inner_bbs.contains(&bb_id) && !pre_after_init {
                self.outer_ix_addrs.insert(dst, disp);
            } else if reg.inner_bbs.contains(&bb_id)
                && matches!(reg.kind, crate::analysis::IxInnerKind::StaticElem(_))
            {
                self.inner_ix_addrs.insert(dst, disp);
            }
        }
    }

    pub(super) fn record_outer_ix_addr(&mut self, dst: ValueId, disp: i8) {
        self.outer_ix_addrs.insert(dst, disp);
    }

    pub(super) fn reset_bb(&mut self, block_nonneg_ix: Option<i8>, bb_id: BlockId) {
        self.shift_cse.clear();
        self.index_cse.clear();
        self.hl_ptr = None;
        self.hl_val = None;
        self.fused_de_store = None;
        let ix_borrowing_inner = self.fa.ix_inner_region.as_ref().filter(|r| !r.use_iy);
        self.in_inner_ix_region = ix_borrowing_inner.is_some_and(|r| r.inner_bbs.contains(&bb_id));
        if self.in_inner_ix_region {
            let inner_is_static = ix_borrowing_inner
                .is_some_and(|r| matches!(r.kind, crate::analysis::IxInnerKind::StaticElem(_)));
            if inner_is_static {
                self.ix_addrs = self.inner_ix_addrs.clone();
            } else {
                self.ix_addrs.clear();
            }
        } else if ix_borrowing_inner.is_some() {
            self.ix_addrs = self.outer_ix_addrs.clone();
        } else if self.fa.ix_local_slot.is_some() && !self.fa.uses_iy_inner_region() {
            self.ix_addrs.clear();
            if let Some(entries) = self.fa.ix_local_entry_addrs.get(&bb_id) {
                for &(v, disp) in entries {
                    self.ix_addrs.insert(v, disp);
                }
            }
        }
        self.ix_val_loads.clear();
        if (self.fa.iy_param_slot.is_none()
            && self.fa.iy_local_slot.is_none()
            && self.fa.iy_fn_ptr.is_none())
            || self.fa.iy_stepped_slot.is_some()
        {
            let keep_iy_inner = self
                .fa
                .ix_inner_region
                .as_ref()
                .is_some_and(|r| r.use_iy && r.inner_bbs.contains(&bb_id));
            if !keep_iy_inner {
                self.iy_addrs.clear();
            }
        }
        self.iy_bb_ptr_target = None;
        self.const_addr_loads.clear();
        self.aligned256_addrs.clear();
        self.val_in_reg.clear();
        self.entry_a_val = None;
        self.last_a_val = None;
        self.nonneg_vals.clear();
        self.local_possible_bits.clear();
        self.de_d_init = false;
        self.de_e_init = false;
        self.block_nonneg_ix = block_nonneg_ix;
        self.tail_jumped_trampoline = false;
    }

    pub(super) fn invalidate_hl_ram(&mut self, addr: u16, sz: u16) {
        if let Some((HlBase::RamPtr(ptr_addr), _)) = self.hl_ptr {
            let p_start = ptr_addr as u32;
            let p_end = p_start + 2;
            let a_start = addr as u32;
            let a_end = a_start + (sz.max(1) as u32);
            if p_start < a_end && a_start < p_end {
                self.hl_ptr = None;
            }
        }
    }

    pub(super) fn try_val_addr(&self, v: ValueId) -> Option<u16> {
        let off = self
            .val_offsets
            .get(v as usize)
            .copied()
            .unwrap_or_else(|| (v as u16).wrapping_mul(2));
        (off != u16::MAX).then(|| self.scratch_base.wrapping_add(off))
    }

    pub(super) fn val_addr(&self, v: ValueId) -> u16 {
        let off = self
            .val_offsets
            .get(v as usize)
            .copied()
            .unwrap_or_else(|| (v as u16).wrapping_mul(2));
        debug_assert_ne!(
            off,
            u16::MAX,
            "codegen tried to materialize no_scratch ValueId {v} in `{}`",
            self.func.name
        );
        self.scratch_base.wrapping_add(off)
    }

    pub(super) fn val_loc(&self, v: ValueId) -> u16 {
        self.val_aliases
            .get(&v)
            .copied()
            .unwrap_or_else(|| self.val_addr(v))
    }

    pub(super) fn fmt_ram_imm(&self, addr: u16) -> b::Arg {
        fmt_uchiguri_imm(self.layout.ram_base, addr)
    }

    pub(super) fn fmt_ram_mem(&self, addr: u16) -> b::Arg {
        fmt_uchiguri_mem(self.layout.ram_base, addr)
    }

    pub(super) fn fmt_addr_imm(&self, addr: u16, is_uchiguri: bool) -> b::Arg {
        if is_uchiguri {
            self.fmt_ram_imm(addr)
        } else {
            b::imm(addr)
        }
    }

    pub(super) fn fmt_addr_mem(&self, addr: u16, is_uchiguri: bool) -> b::Arg {
        if is_uchiguri {
            self.fmt_ram_mem(addr)
        } else {
            b::mem(b::imm(addr))
        }
    }

    pub(super) fn lookup_const_addr_load(&self, v: ValueId) -> Option<(u16, bool)> {
        if let Some(&entry) = self.const_addr_loads.get(&v) {
            return Some(entry);
        }
        if let Some(&(gid, off)) = self.fa.remat_global_vals.get(&v) {
            let g = &self.program.globals[gid as usize];
            let ga = self.layout.global_addrs[&gid].wrapping_add(off);
            let is_u = g.fixed_addr.is_none() && g.space.is_none();
            return Some((ga, is_u));
        }
        None
    }

    pub(super) fn fmt_val_mem(&self, v: ValueId) -> b::Arg {
        self.fmt_val_addr_mem(v, 0)
    }

    pub(super) fn fmt_val_addr_mem(&self, v: ValueId, byte_off: u16) -> b::Arg {
        if let Some((addr, is_u)) = self.lookup_const_addr_load(v) {
            self.fmt_addr_mem(addr.wrapping_add(byte_off), is_u)
        } else {
            self.fmt_ram_mem(self.val_loc(v).wrapping_add(byte_off))
        }
    }

    pub(super) fn fmt_val_addr_imm(&self, v: ValueId, byte_off: u16) -> b::Arg {
        if let Some((addr, is_u)) = self.lookup_const_addr_load(v) {
            self.fmt_addr_imm(addr.wrapping_add(byte_off), is_u)
        } else {
            self.fmt_ram_imm(self.val_loc(v).wrapping_add(byte_off))
        }
    }

    pub(super) fn fmt_dst_mem(&self, dst: ValueId) -> b::Arg {
        self.fmt_ram_mem(self.val_addr(dst))
    }

    pub(super) fn fresh_label(&mut self, tag: &str) -> String {
        let id = self.label_counter;
        self.label_counter += 1;
        format!("{}_{tag}_{id}", z80_sym(&self.func.name))
    }

    pub(super) fn emit_load_a_from(&mut self, v: ValueId) {
        if self.entry_a_val == Some(v) {
            self.entry_a_val = None;
            self.last_a_val = None;
            return;
        }
        if let Some(&c) = self.const_vals.get(&v) {
            let b = (c & 0xFF) as u8;
            if b == 0 {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
            }
        } else if let Some(&reg) = self.val_in_reg.get(&v) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&reg.reg8_name())).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(index_disp_fits(disp, 1));
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::A),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
        } else {
            let va = self.fmt_val_mem(v);
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&va)).unwrap();
        }
    }

    /// Returns the `HlBase` tracking key for a pointer value currently loaded into `HL` (#638).
    pub(super) fn hl_base_for_val(&self, v: ValueId) -> Option<HlBase> {
        if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            Some(HlBase::BcReg)
        } else if let Some(&(fixed_addr, true)) = self.const_addr_loads.get(&v)
            && matches!(self.const_addr_srcs.get(&v), Some(&ConstAddrSrc::Local(_)))
        {
            Some(HlBase::RamPtr(fixed_addr))
        } else if !self.const_vals.contains_key(&v)
            && self.lookup_const_addr_load(v).is_none()
            && !self.ix_val_loads.contains_key(&v)
            && !self.ix_addrs.contains_key(&v)
            && !self.iy_addrs.contains_key(&v)
            && !self.outer_ix_addrs.contains_key(&v)
            && !self.const_addrs.contains_key(&v)
            && !self.rom_addrs.contains_key(&v)
            && !self.val_in_reg.contains_key(&v)
        {
            self.val_aliases
                .get(&v)
                .copied()
                .or_else(|| self.try_val_addr(v))
                .map(HlBase::RamPtr)
        } else {
            None
        }
    }

    pub(super) fn emit_load_hl_from(&mut self, v: ValueId) {
        if self.hl_val == Some(v) {
            return;
        }
        // #591: If `HL` already tracks this base pointer at offset 0 (e.g. a 2-byte `param 0`
        // still live in `HL` from function entry), reuse `HL` without reloading from `BC`/RAM.
        if let Some((cur_bk, 0)) = self.hl_ptr {
            let matches_hl = match cur_bk {
                HlBase::BcReg => self.val_in_reg.get(&v) == Some(&RegLoc::BC),
                HlBase::RamPtr(addr) => {
                    !self.const_vals.contains_key(&v)
                        && !self.val_in_reg.contains_key(&v)
                        && !self.ix_val_loads.contains_key(&v)
                        && !self.ix_addrs.contains_key(&v)
                        && !self.iy_addrs.contains_key(&v)
                        && (self.val_aliases.get(&v) == Some(&addr)
                            || self.try_val_addr(v) == Some(addr))
                }
            };
            if matches_hl {
                self.hl_val = Some(v);
                return;
            }
        }
        self.hl_ptr = None;
        self.hl_val = None;
        self.fused_de_store = None;
        if let Some(&c) = self.const_vals.get(&v) {
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(c as u16))).unwrap();
        } else if let Some(&(addr, is_u)) = self.const_addrs.get(&v) {
            let imm = self.fmt_addr_imm(addr, is_u);
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&imm)).unwrap();
        } else if let Some((sym, off)) = self.rom_addrs.get(&v) {
            if *off == 0 {
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
            } else {
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::HL),
                    b::offset_arg(b::arg(&sym), b::arg(&off), false)
                )
                .unwrap();
            }
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(index_disp_fits(disp, 2));
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::L),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::H),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
        } else if let Some(&disp) = self.ix_addrs.get(&v) {
            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_add_hl_disp_preserve_de(self.asm, disp);
        } else if let Some(&disp) = self.iy_addrs.get(&v) {
            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_add_hl_disp_preserve_de(self.asm, disp);
        } else if self.in_inner_ix_region
            && let Some(&disp) = self.outer_ix_addrs.get(&v)
            && let Some(sa) = self.outer_ix_spill_addr
        {
            let sa_mem = self.fmt_ram_mem(sa);
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
            emit_add_hl_disp_preserve_de(self.asm, disp);
        } else {
            let va = self.fmt_val_mem(v);
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&va)).unwrap();
        }
    }

    pub(super) fn emit_load_de_from(&mut self, v: ValueId) {
        if let Some(&c) = self.const_vals.get(&v) {
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&(c as u16))).unwrap();
        } else if let Some(&(addr, is_u)) = self.const_addrs.get(&v) {
            let imm = self.fmt_addr_imm(addr, is_u);
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&imm)).unwrap();
        } else if let Some((sym, off)) = self.rom_addrs.get(&v) {
            if *off == 0 {
                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&sym)).unwrap();
            } else {
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::offset_arg(b::arg(&sym), b::arg(&off), false)
                )
                .unwrap();
            }
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::B)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
        } else if self.val_in_reg.get(&v) == Some(&RegLoc::DE) {
            // Already in DE.
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(index_disp_fits(disp, 2));
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::E),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::D),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
        } else if let Some(&disp) = self.ix_addrs.get(&v) {
            if disp == 0 {
                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
            } else {
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_add_hl_disp_clobber_de(self.asm, disp);
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
        } else if let Some(&disp) = self.iy_addrs.get(&v) {
            if disp == 0 {
                emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
            } else {
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_add_hl_disp_clobber_de(self.asm, disp);
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
        } else if self.in_inner_ix_region
            && let Some(&disp) = self.outer_ix_addrs.get(&v)
            && let Some(sa) = self.outer_ix_spill_addr
        {
            let sa_mem = self.fmt_ram_mem(sa);
            if disp == 0 {
                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&sa_mem)).unwrap();
            } else {
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                emit_add_hl_disp_clobber_de(self.asm, disp);
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
        } else {
            let va = self.fmt_val_mem(v);
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&va)).unwrap();
        }
    }

    pub(super) fn emit_load_hlde_from(&mut self, v: ValueId) {
        self.hl_ptr = None;
        self.hl_val = None;
        self.fused_de_store = None;
        if let Some(&(ptr, len)) = self.const_slices.get(&v) {
            self.emit_load_de_from(ptr);
            self.emit_load_hl_from(len);
        } else if let Some(&c) = self.const_vals.get(&v) {
            let u = c as u32;
            emit_inst!(
                self.asm,
                Ld,
                b::r16(Reg16::DE),
                b::arg(&((u & 0xFFFF) as u16))
            )
            .unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&((u >> 16) as u16))).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(index_disp_fits(disp, 4));
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::E),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::D),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::L),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 2)), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::H),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 3)), false)
            )
            .unwrap();
        } else if let Some((va, is_u)) = self.lookup_const_addr_load(v) {
            let m0 = self.fmt_addr_mem(va, is_u);
            let m2 = self.fmt_addr_mem(va.wrapping_add(2), is_u);
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&m0)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&m2)).unwrap();
        } else {
            let va = self.val_loc(v);
            let m0 = self.fmt_ram_mem(va);
            let m2 = self.fmt_ram_mem(va.wrapping_add(2));
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&m0)).unwrap();
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&m2)).unwrap();
        }
    }

    pub(super) fn emit_copy32_from_val(&mut self, v: ValueId, dst: u16, dst_uchiguri: bool) {
        if let Some(&c) = self.const_vals.get(&v) {
            self.emit_const32_to(dst, dst_uchiguri, c);
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&v) {
            debug_assert!(index_disp_fits(disp, 4));
            let d0 = self.fmt_addr_mem(dst, dst_uchiguri);
            let d2 = self.fmt_addr_mem(dst.wrapping_add(2), dst_uchiguri);
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::L),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::H),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
            emit_inst!(self.asm, Ld, b::arg(&d0), b::r16(Reg16::HL)).unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::L),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 2)), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::H),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 3)), false)
            )
            .unwrap();
            emit_inst!(self.asm, Ld, b::arg(&d2), b::r16(Reg16::HL)).unwrap();
        } else if let Some((va, is_u)) = self.lookup_const_addr_load(v) {
            self.emit_copy32(va, is_u, dst, dst_uchiguri);
        } else {
            self.emit_copy32(self.val_loc(v), true, dst, dst_uchiguri);
        }
    }

    pub(super) fn emit_store_dst_a(&mut self, dst: ValueId) {
        if let Some(&reg) = self.fa.direct_reg_dsts.get(&dst) {
            match reg {
                RegLoc::B => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                }
                RegLoc::C => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                }
                RegLoc::D => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                }
                RegLoc::E => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                }
                RegLoc::BC | RegLoc::DE => unreachable!("1-byte direct_reg_dst cannot be BC/DE"),
            }
            if matches!(self.hl_ptr, Some((HlBase::BcReg, _))) && reg.mask().intersects(RegMask::BC)
            {
                self.hl_ptr = None;
            }
            self.val_in_reg
                .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
            self.index_cse.retain(|(_, ik, _), _| match *ik {
                IndexKey::Reg(rk) => !rk.mask().intersects(reg.mask()),
                IndexKey::Mem(..) | IndexKey::Const(_) => true,
            });
        } else {
            let da = self.val_addr(dst);
            self.invalidate_hl_ram(da, 1);
            let da_mem = self.fmt_dst_mem(dst);
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
        }
        self.last_a_val = Some(dst);
    }

    pub(super) fn emit_store_dst_hl(&mut self, dst: ValueId) {
        self.hl_ptr = None;
        self.hl_val = None;
        self.fused_de_store = None;
        if self.iy_target_matches(dst) {
            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
            self.iy_addrs.insert(dst, 0);
            if self.iy_bb_ptr_target == Some(dst) {
                self.iy_bb_ptr_target = None;
            }
            return;
        }
        if let Some(&RegLoc::BC) = self.fa.direct_reg_dsts.get(&dst) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
            self.val_in_reg
                .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
            self.index_cse.retain(|(_, ik, _), _| match *ik {
                IndexKey::Reg(rk) => !rk.mask().intersects(RegMask::BC),
                IndexKey::Mem(..) | IndexKey::Const(_) => true,
            });
        } else if let Some(&RegLoc::DE) = self.fa.direct_reg_dsts.get(&dst) {
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
            self.val_in_reg
                .retain(|_, &mut vr| !RegMask::DE.intersects(vr.mask()));
            self.index_cse.retain(|(_, ik, _), _| match *ik {
                IndexKey::Reg(rk) => !rk.mask().intersects(RegMask::DE),
                IndexKey::Mem(..) | IndexKey::Const(_) => true,
            });
        } else {
            let da_mem = self.fmt_dst_mem(dst);
            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
        }
    }

    pub(super) fn emit_store_hlde_to(&mut self, addr: u16, is_uchiguri: bool) {
        let m0 = self.fmt_addr_mem(addr, is_uchiguri);
        let m2 = self.fmt_addr_mem(addr.wrapping_add(2), is_uchiguri);
        emit_inst!(self.asm, Ld, b::arg(&m0), b::r16(Reg16::DE)).unwrap();
        emit_inst!(self.asm, Ld, b::arg(&m2), b::r16(Reg16::HL)).unwrap();
    }

    pub(super) fn emit_const32_to(&mut self, addr: u16, is_uchiguri: bool, val: i64) {
        self.hl_ptr = None;
        self.hl_val = None;
        self.fused_de_store = None;
        let u = val as u32;
        let lo = (u & 0xFFFF) as u16;
        let hi = (u >> 16) as u16;
        let m0 = self.fmt_addr_mem(addr, is_uchiguri);
        let m2 = self.fmt_addr_mem(addr.wrapping_add(2), is_uchiguri);
        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&lo)).unwrap();
        emit_inst!(self.asm, Ld, b::arg(&m0), b::r16(Reg16::HL)).unwrap();
        if hi != lo {
            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&hi)).unwrap();
        }
        emit_inst!(self.asm, Ld, b::arg(&m2), b::r16(Reg16::HL)).unwrap();
    }

    pub(super) fn emit_copy32(
        &mut self,
        src: u16,
        src_uchiguri: bool,
        dst: u16,
        dst_uchiguri: bool,
    ) {
        if src == dst && src_uchiguri == dst_uchiguri {
            return;
        }
        self.hl_ptr = None;
        self.hl_val = None;
        self.fused_de_store = None;
        let s0 = self.fmt_addr_mem(src, src_uchiguri);
        let d0 = self.fmt_addr_mem(dst, dst_uchiguri);
        let s2 = self.fmt_addr_mem(src.wrapping_add(2), src_uchiguri);
        let d2 = self.fmt_addr_mem(dst.wrapping_add(2), dst_uchiguri);
        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&s0)).unwrap();
        emit_inst!(self.asm, Ld, b::arg(&d0), b::r16(Reg16::HL)).unwrap();
        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&s2)).unwrap();
        emit_inst!(self.asm, Ld, b::arg(&d2), b::r16(Reg16::HL)).unwrap();
    }
}

/// Emits Z80 assembly text for all non-test functions in `program` (Debug defaults).
pub fn emit_z80_asm(
    program: &IrProgram,
    layout: &RamLayout,
    code_origin: u16,
) -> Result<String, String> {
    emit_z80_asm_with_options(
        program,
        layout,
        CompileOptions {
            code_origin,
            ..CompileOptions::debug()
        },
    )
}

/// Emits Z80 assembly text with explicit debug/release check options.
pub fn emit_z80_asm_with_options(
    program: &IrProgram,
    layout: &RamLayout,
    opts: CompileOptions,
) -> Result<String, String> {
    let analysis = ProgramAnalysis::analyze(program);
    emit_z80_asm_with_analysis(program, &analysis, layout, opts)
}

/// Emits Z80 assembly text using precomputed `ProgramAnalysis`.
pub fn emit_z80_asm_with_analysis(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
) -> Result<String, String> {
    emit_z80_lir_with_analysis(program, analysis, layout, opts).map(LirEmission::into_text)
}

/// Emits typed instructions and metadata directly; text APIs are listing adapters.
pub fn emit_z80_lir_with_analysis(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
) -> Result<LirEmission, String> {
    let plan = crate::overlay::partition_program(program, &[])?;
    let empty_syms = HashMap::new();
    emit_z80_lir_with_overlays(
        program,
        analysis,
        layout,
        opts,
        &plan,
        &empty_syms,
        &[],
        true,
    )
}

/// Emits Resident Z80 assembly using an `OverlayPlan`, optionally resolving overlay addresses
/// and `(dst, size)` spans on Pass 3 (`pass1_placeholders = false`).
#[allow(clippy::too_many_arguments)]
pub fn emit_z80_asm_with_overlays(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    resolved_blob_spans: &[(u16, u16)],
    pass1_placeholders: bool,
) -> Result<String, String> {
    emit_z80_lir_with_overlays(
        program,
        analysis,
        layout,
        opts,
        plan,
        resolved_overlay_syms,
        resolved_blob_spans,
        pass1_placeholders,
    )
    .map(LirEmission::into_text)
}

/// Emits typed instructions and metadata directly; text APIs are listing adapters.
#[allow(clippy::too_many_arguments)]
pub fn emit_z80_lir_with_overlays(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    plan: &OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    resolved_blob_spans: &[(u16, u16)],
    pass1_placeholders: bool,
) -> Result<LirEmission, String> {
    let mut asm = LirEmission::new();
    let mode = if opts.release { "release" } else { "debug" };
    asm.emit_item(crate::lir::LirItem::Comment(format!(
        "; Generated by aun-z80 ({})",
        mode
    )))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Org(b::number(b::arg(
        &(opts.code_origin),
    ))))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Comment(format!(
        "; Uchiguri RAM: 0x{:04X}..0x{:04X} ({} bytes)",
        layout.ram_base,
        layout.ram_end,
        layout.ram_end.saturating_sub(layout.ram_base)
    )))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Equ(
        "__aun_ram".to_string(),
        b::number(b::arg(&layout.ram_base)),
    ))
    .unwrap();
    for g in &layout.global_entries {
        asm.emit_item(crate::lir::LirItem::Equ(
            g.name.to_string(),
            b::number(b::arg(&g.addr)),
        ))
        .unwrap();
    }

    let mut runtime_needs = RuntimeNeeds::default();
    let mut needs_noop_ret = false;

    // Count non-power-of-two IndexAddr/Pool `elem_size` constants across Resident functions:
    // outline any `k >= 5` used >= 2 times into a shared `__aun_mul_hl_<k>` helper (3B call!).
    let mut mul_counts: HashMap<u16, usize> = HashMap::new();
    for f in &program.functions {
        if f.is_test || plan.is_fn_in_overlay(f.id as usize) {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::IndexAddr { elem_size, len, .. }
                        if *elem_size >= 5
                            && !elem_size.is_power_of_two()
                            && !runtime::is_small_u8_array_mul(*len as u16, *elem_size) =>
                    {
                        *mul_counts.entry(*elem_size).or_default() += 1;
                    }
                    IrInst::PoolElemAddr { elem_size, .. }
                        if *elem_size >= 5 && !elem_size.is_power_of_two() =>
                    {
                        *mul_counts.entry(*elem_size).or_default() += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    let shared_muls: BTreeSet<u16> = mul_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 2)
        .map(|(k, _)| k)
        .collect();
    let shared_bank_helpers = runtime::collect_shared_bank_helpers(program, opts.code_origin);

    let use_cmp_s16_helper = binop::count_cold_signed_i16_cmps(program, analysis, plan) >= 3;
    let (memzero8_sites, memzero16_sites) = count_size_memzero_sites(program, layout);
    let use_memzero_helper = memzero8_sites + memzero16_sites >= 2;
    let use_mul16_helper = count_size_mul16_sites(program, analysis) >= 2;
    let env = EmitGlobalEnv {
        program,
        analysis,
        layout,
        opts: opts.clone(),
        shared_muls: &shared_muls,
        shared_bank_helpers: &shared_bank_helpers,
        use_cmp_s16_helper,
        use_memzero_helper,
        use_mul16_helper,
        plan,
        resolved_overlay_syms,
        pass1_placeholders,
    };

    if let Some(entry_fid) = program.entry_fn {
        let Some(entry_func) = program.functions.iter().find(|f| f.id == entry_fid) else {
            return Err(format!("pinned entry function id {entry_fid} not found"));
        };
        if entry_func.is_test || entry_func.blocks.is_empty() {
            return Err(format!(
                "pinned entry function `{}` cannot be placed at code_origin (empty or test function)",
                entry_func.name
            ));
        }
        if plan.is_fn_in_overlay(entry_func.id as usize) {
            return Err(format!(
                "pinned entry function `{}` is placed in an overlay and cannot be pinned at code_origin",
                entry_func.name
            ));
        }
        func::emit_function(&env, entry_func, &mut runtime_needs, &mut asm)?;
    }

    let res_funcs: Vec<&aun_ir::IrFunction> = program
        .functions
        .iter()
        .filter(|func| {
            !(func.is_test
                || plan.is_fn_in_overlay(func.id as usize)
                || func.blocks.is_empty()
                || program.entry_fn == Some(func.id))
        })
        .collect();
    par_emit::emit_functions_parallel(&env, &res_funcs, &mut runtime_needs, &mut asm)?;

    // Emit only tiny SMC forwarding-stub `#[naked]` methods into LIR so
    // `collapse_smc_forwarding_stubs` can fold them; all other `#[naked]` bodies
    // are appended as opaque raw assembly after LIR optimization (#295).
    let overlay_owner_states: HashSet<(u32, u8)> = plan
        .blobs
        .iter()
        .map(|b| (b.machine_id, b.state_id))
        .collect();
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    for (eid, body) in sorted_naked {
        let ef = &program.externs[eid as usize];
        let in_overlay = ef
            .owner_state
            .is_some_and(|st| overlay_owner_states.contains(&st));
        if !in_overlay && is_inline_smc_naked_stub(program, eid, body) {
            emit_naked_asm_body(&mut asm, program, ef, body);
        }
    }

    if runtime_needs.jp_iy {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::IY);
    }
    if runtime_needs.jp_hl {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::HL);
    }
    if runtime_needs.cmp_s16 || (use_cmp_s16_helper && !plan.blobs.is_empty()) {
        runtime::emit_cmp_s16_helper(&mut asm);
    }
    let need_memzero8 = runtime_needs.memzero8
        || (use_memzero_helper && memzero8_sites > 0 && !plan.blobs.is_empty());
    let need_memzero = runtime_needs.memzero
        || (use_memzero_helper && memzero16_sites > 0 && !plan.blobs.is_empty());
    if need_memzero8 {
        runtime::emit_memzero_helper(&mut asm, true);
    } else if need_memzero {
        runtime::emit_memzero_helper(&mut asm, false);
    }
    if runtime_needs.mul8 {
        runtime::emit_mul8_helper(&mut asm);
    }
    if runtime_needs.mul16 || (use_mul16_helper && !plan.blobs.is_empty()) {
        runtime::emit_mul16_helper(&mut asm);
    }
    if runtime_needs.mul16x8 || (use_mul16_helper && !plan.blobs.is_empty()) {
        runtime::emit_mul16x8_helper(&mut asm);
    }
    if runtime_needs.mul32 {
        runtime::emit_mul32_helper(&mut asm);
    }
    if runtime_needs.mulu16_32 || runtime_needs.muls16_32 {
        runtime::emit_mulu16_32_helper(&mut asm);
    }
    if runtime_needs.muls16_32 {
        runtime::emit_muls16_32_helper(&mut asm);
    }
    runtime::emit_mulfix16_helpers(&mut asm, &runtime_needs, |_| false);
    bcd::emit_bcd_from_int_helpers(
        &mut asm,
        &runtime_needs.bcd_from_int,
        |_| false,
        program.opt_goal == aun_ir::OptGoal::Size,
    );
    if runtime_needs.umulsat {
        runtime::emit_umulsat_helper(&mut asm);
    }
    if runtime_needs.smulsat {
        runtime::emit_smulsat_helper(&mut asm);
    }
    if runtime_needs.umulsat32 || runtime_needs.smulsat32 {
        runtime::emit_umulsat32_helper(&mut asm);
    }
    if runtime_needs.smulsat32 {
        runtime::emit_smulsat32_helper(&mut asm);
    }
    if runtime_needs.udiv32_8 {
        runtime::emit_udiv32_8_helper(&mut asm);
    }
    if runtime_needs.udiv32 || runtime_needs.sdiv32 {
        runtime::emit_udiv32_helper(&mut asm);
    }
    if runtime_needs.sdiv32 {
        runtime::emit_sdiv32_helper(&mut asm);
    }
    if runtime_needs.udiv16 || runtime_needs.sdiv16 {
        runtime::emit_udiv16_helper(&mut asm);
    }
    if runtime_needs.sdiv16 {
        runtime::emit_sdiv16_helper(&mut asm);
    }
    if runtime_needs.udiv8 || runtime_needs.sdiv8 {
        runtime::emit_udiv8_helper(&mut asm);
    }
    if runtime_needs.sdiv8 {
        runtime::emit_sdiv8_helper(&mut asm);
    }

    // Emit shared `__aun_mul_a_<k>` / `__aun_mul_hl_<k>` helpers (clobbers HL, DE; preserves A/BC/IX)
    for &k in &shared_muls {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(format!("__aun_mul_a_{}", k)))
            .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(format!("__aun_mul_hl_{}", k)))
            .unwrap();
        runtime::emit_mul_hl_const(k, &mut asm);
        emit_inst!(asm, Ret).unwrap();
    }
    runtime::emit_shared_bank_helpers(program, layout, &shared_bank_helpers, &mut asm)?;

    // Emit state machine dispatch tables, SMC stubs, and transition bitmasks
    for mdef in &program.machines {
        let has_on_exit = mdef.states.iter().any(|s| s.on_exit.is_some());
        let methods: Vec<String> = runtime::smc_methods(program, mdef);
        // Transition bitmask table (omitted in Release when transition checks are disabled!)
        if opts.check_transitions {
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!("{}_tmask", mdef.name)))
                .unwrap();
            for &mask in &mdef.transitions {
                asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
                    &((mask & 0xFFFF) as u16),
                ))]))
                .unwrap();
            }
        }
        if has_on_exit {
            needs_noop_ret = true;
            runtime::emit_dispatch_stub(
                mdef,
                "on_exit",
                false,
                |st| {
                    st.on_exit
                        .map(|fid| {
                            resolve_fn_target(
                                program,
                                plan,
                                resolved_overlay_syms,
                                pass1_placeholders,
                                fid,
                            )
                        })
                        .unwrap_or_else(|| "__aun_noop_ret".to_string())
                },
                &mut asm,
            );
        }
        let has_boundaries = plan
            .machine_has_boundaries
            .get(mdef.id as usize)
            .copied()
            .unwrap_or(false);
        let use_smc_binder = runtime::smc_uses_table_binder(mdef, methods.len(), has_boundaries);
        if use_smc_binder {
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!(
                "{}_disp_base",
                mdef.name
            )))
            .unwrap();
        }
        for method in &methods {
            needs_noop_ret = true;
            runtime::emit_dispatch_stub(
                mdef,
                method,
                mdef.smc,
                |st| {
                    resolve_state_method_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        mdef,
                        st,
                        method,
                    )
                },
                &mut asm,
            );
        }
        if use_smc_binder {
            runtime::emit_smc_bind_helper(mdef, methods.len(), &mut asm);
            for to_state in runtime::smc_target_states(program, mdef.id) {
                if runtime::smc_table_owner_blob(program, plan, mdef.id, to_state).is_none() {
                    runtime::emit_smc_state_table(
                        mdef,
                        to_state,
                        &methods,
                        |st, method| {
                            resolve_state_method_target(
                                program,
                                plan,
                                resolved_overlay_syms,
                                pass1_placeholders,
                                mdef,
                                st,
                                method,
                            )
                        },
                        &mut asm,
                    );
                }
            }
        }
    }

    if needs_noop_ret {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_noop_ret".to_string()))
            .unwrap();
        emit_inst!(asm, Ret).unwrap();
    }

    // Ensure Resident emits swap trampolines referenced by ANY function (including overlays)
    for func in &program.functions {
        if func.is_test || func.blocks.is_empty() {
            continue;
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::StateTransition {
                    machine_id,
                    from_state,
                    to_state,
                    field_vals,
                    ..
                } = inst
                    && plan.machine_has_boundaries[*machine_id as usize]
                {
                    let mut cs = u16::MAX;
                    let mut ce = 0u16;
                    for (rel_off, _, fty) in field_vals {
                        let fsz = program.type_size(fty);
                        if fsz > 0 {
                            cs = cs.min(*rel_off);
                            ce = ce.max(rel_off.saturating_add(fsz));
                        }
                    }
                    if ce <= cs {
                        cs = 0;
                        ce = 0;
                    }
                    runtime_needs.trampolines.insert(TrampolineKey {
                        machine_id: *machine_id,
                        from_state: *from_state,
                        to_state: *to_state,
                        copy_start: cs,
                        copy_end: ce,
                    });
                }
            }
        }
    }

    if !runtime_needs.trampolines.is_empty() {
        runtime::emit_swap_tables_and_trampolines(
            program,
            layout,
            &opts,
            plan,
            resolved_overlay_syms,
            resolved_blob_spans,
            pass1_placeholders,
            &runtime_needs.trampolines,
            &mut runtime_needs.panic_stub,
            &mut asm,
        );
    }

    // Emit ROM constant tables (`const TABLE: [T; N] = [...]`) owned by Resident code
    let referenced_rom_gids: HashSet<usize> = program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
        .flat_map(|f| f.blocks.iter())
        .flat_map(|bb| bb.insts.iter())
        .filter_map(|inst| match inst {
            IrInst::AddrGlobal { global, .. } => Some(*global as usize),
            _ => None,
        })
        .collect();
    // Collect pairs of resident `#[align(256)]` ROM tables (<= 256 B) referenced in the same
    // function so adjacent pairs can be emitted back-to-back on consecutive 256-byte pages,
    // allowing paired lookups (`LO[y]` then `HI[y]`) to step with a single `inc h` (#825).
    let mut fn_rom_refs: Vec<HashSet<usize>> = Vec::new();
    for f in program
        .functions
        .iter()
        .filter(|f| !f.is_test && !f.blocks.is_empty())
    {
        let mut refs = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrGlobal { global, .. } = inst {
                    refs.insert(*global as usize);
                }
            }
        }
        if refs.len() >= 2 {
            fn_rom_refs.push(refs);
        }
    }
    let resident_rom_gids: Vec<usize> = program
        .globals
        .iter()
        .enumerate()
        .filter(|(gid, g)| {
            g.in_rom
                && !g.is_extern
                && plan.rom_global_owner.get(*gid) == Some(&OverlayOwner::Resident)
                && (!g.name.starts_with("__aun_bcd_lit_") || referenced_rom_gids.contains(gid))
        })
        .map(|(gid, _)| gid)
        .collect();
    let mut skip_next_bndry = false;
    for (pos, &gid) in resident_rom_gids.iter().enumerate() {
        let g = &program.globals[gid];
        if !skip_next_bndry {
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            if g.align > 1 {
                asm.emit_item(crate::lir::LirItem::Bndry(g.align)).unwrap();
            }
        }
        skip_next_bndry = false;
        asm.emit_item(crate::lir::LirItem::Label(g.name.to_string()))
            .unwrap();
        for chunk in g.init.chunks(16) {
            asm.emit_item(crate::lir::LirItem::DataBytes(chunk.to_vec()))
                .unwrap();
        }
        if g.align >= 256
            && g.align.is_multiple_of(256)
            && g.init.len() <= 256
            && let Some(&next_gid) = resident_rom_gids.get(pos + 1)
        {
            let next_g = &program.globals[next_gid];
            if next_g.align >= 256
                && next_g.align.is_multiple_of(256)
                && next_g.init.len() <= 256
                && fn_rom_refs
                    .iter()
                    .any(|refs| refs.contains(&gid) && refs.contains(&next_gid))
            {
                let mut pad = 256 - g.init.len();
                while pad > 0 {
                    let take = pad.min(16);
                    asm.emit_item(crate::lir::LirItem::DataBytes(vec![0u8; take]))
                        .unwrap();
                    pad -= take;
                }
                skip_next_bndry = true;
            }
        }
    }

    let user_defined_panic = program
        .functions
        .iter()
        .any(|f| !f.is_test && f.name == "__aun_panic")
        || program.externs.iter().any(|e| e.name == "__aun_panic");
    if runtime_needs.panic_stub && !user_defined_panic {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_panic".to_string()))
            .unwrap();
        emit_inst!(asm, Di).unwrap();
        emit_inst!(asm, Halt).unwrap();
    }

    Ok(asm)
}

/// Emits Aun-generated Z80 assembly for a single HSM/overlay blob (`LoadOpSpec`) linked
/// at `origin` against `visible_syms` (`resident_symbols ∪ ancestor_blob_symbols`).
/// External `.s` blocks owned by the blob should be appended via `append_overlay_external_asms`
/// after running peephole and LIR optimization passes on the Aun-generated assembly.
/// Emits address-independent overlay blob LIR (fixed RAM equates + functions + ROM globals + SMC tables),
/// omitting link `origin` and external `visible_syms` equates so synthesis can be cached across probe & emit.
pub fn emit_overlay_blob_body_z80_lir(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    plan: &OverlayPlan,
    blob: &LoadOpSpec,
    available_runtime_helpers: &BTreeSet<String>,
) -> Result<LirEmission, String> {
    let blob_layout_owned;
    let layout = if let Some(&(b_base, _)) = layout
        .boundary_ram_regions
        .get(&(blob.machine_id, blob.state_id))
        && b_base < layout.ram_base
    {
        blob_layout_owned = RamLayout {
            ram_base: b_base,
            ..layout.clone()
        };
        &blob_layout_owned
    } else {
        layout
    };
    let mut asm = LirEmission::new();
    asm.emit_item(crate::lir::LirItem::Equ(
        "__aun_ram".to_string(),
        b::number(b::arg(&layout.ram_base)),
    ))
    .unwrap();
    for g in &layout.global_entries {
        asm.emit_item(crate::lir::LirItem::Equ(
            g.name.to_string(),
            b::number(b::arg(&g.addr)),
        ))
        .unwrap();
    }
    let is_primary_blob = plan.is_primary_blob(blob.blob_id as usize);

    let mut runtime_needs = RuntimeNeeds::default();
    let empty_muls = BTreeSet::new();
    let shared_bank_helpers: HashMap<runtime::BankHelperKey, runtime::SharedBankHelper> =
        runtime::collect_shared_bank_helpers(program, opts.code_origin)
            .into_iter()
            .filter(|(_, h)| available_runtime_helpers.contains(&h.sym))
            .collect();
    let empty_resolved: HashMap<String, u16> = HashMap::new();
    let use_cmp_s16_helper = binop::count_cold_signed_i16_cmps(program, analysis, plan) >= 3;
    let (memzero8_sites, memzero16_sites) = count_size_memzero_sites(program, layout);
    let use_memzero_helper = memzero8_sites + memzero16_sites >= 2;
    let use_mul16_helper = count_size_mul16_sites(program, analysis) >= 2;
    let env = EmitGlobalEnv {
        program,
        analysis,
        layout,
        opts: opts.clone(),
        shared_muls: &empty_muls,
        shared_bank_helpers: &shared_bank_helpers,
        use_cmp_s16_helper,
        use_memzero_helper,
        use_mul16_helper,
        plan,
        resolved_overlay_syms: &empty_resolved,
        pass1_placeholders: false,
    };
    let blob_funcs: Vec<&aun_ir::IrFunction> = blob
        .fn_ids
        .iter()
        .map(|&fid| &program.functions[fid])
        .filter(|func| !func.is_test && !func.blocks.is_empty())
        .collect();
    par_emit::emit_functions_parallel(&env, &blob_funcs, &mut runtime_needs, &mut asm)?;
    if is_primary_blob {
        let mut blob_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
            .naked_bodies
            .iter()
            .filter(|&(&eid, body)| {
                program.externs[eid as usize].owner_state == Some((blob.machine_id, blob.state_id))
                    && is_inline_smc_naked_stub(program, eid, body)
            })
            .map(|(&id, b)| (id, b))
            .collect();
        blob_naked.sort_by_key(|(id, _)| *id);
        for (eid, body) in blob_naked {
            emit_naked_asm_body(&mut asm, program, &program.externs[eid as usize], body);
        }
    }

    for &gid in &blob.rom_global_ids {
        let g = &program.globals[gid];
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        if g.align > 1 {
            asm.emit_item(crate::lir::LirItem::Bndry(g.align)).unwrap();
        }
        if let Some(alias) = crate::global_export_alias(g, opts.symbol_prefix.as_deref()) {
            asm.emit_item(crate::lir::LirItem::Label(alias.to_string()))
                .unwrap();
            asm.emit_item(crate::lir::LirItem::Label(g.name.to_string()))
                .unwrap();
        } else {
            asm.emit_item(crate::lir::LirItem::Label(g.name.to_string()))
                .unwrap();
        }
        for chunk in g.init.chunks(16) {
            asm.emit_item(crate::lir::LirItem::DataBytes(chunk.to_vec()))
                .unwrap();
        }
    }

    // Emit overlay-owned #[dispatch(patchable)] per-state handler tables into their innermost overlay blob.
    if let Some(mdef) = program.machines.get(blob.machine_id as usize) {
        let methods = runtime::smc_methods(program, mdef);
        let has_boundaries = plan
            .machine_has_boundaries
            .get(blob.machine_id as usize)
            .copied()
            .unwrap_or(false);
        if runtime::smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
            for to_state in runtime::smc_target_states(program, blob.machine_id) {
                if runtime::smc_table_owner_blob(program, plan, blob.machine_id, to_state)
                    == Some(blob.blob_id as usize)
                {
                    runtime::emit_smc_state_table(
                        mdef,
                        to_state,
                        &methods,
                        |st, method| {
                            resolve_state_method_target(
                                program,
                                plan,
                                &empty_resolved,
                                false,
                                mdef,
                                st,
                                method,
                            )
                        },
                        &mut asm,
                    );
                }
            }
        }
    }

    if runtime_needs.jp_iy && !available_runtime_helpers.contains("__aun_jp_iy") {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::IY);
    }
    if runtime_needs.jp_hl && !available_runtime_helpers.contains("__aun_jp_hl") {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::HL);
    }
    if runtime_needs.cmp_s16 && !available_runtime_helpers.contains("__aun_cmp_s16") {
        runtime::emit_cmp_s16_helper(&mut asm);
    }
    if runtime_needs.memzero8 && !available_runtime_helpers.contains("__aun_memzero8") {
        runtime::emit_memzero_helper(&mut asm, true);
    } else if runtime_needs.memzero && !available_runtime_helpers.contains("__aun_memzero") {
        runtime::emit_memzero_helper(&mut asm, false);
    }
    if runtime_needs.mul8 && !available_runtime_helpers.contains("__aun_mul8") {
        runtime::emit_mul8_helper(&mut asm);
    }
    if runtime_needs.mul16 && !available_runtime_helpers.contains("__aun_mul16") {
        runtime::emit_mul16_helper(&mut asm);
    }
    if runtime_needs.mul16x8 && !available_runtime_helpers.contains("__aun_mul16x8") {
        runtime::emit_mul16x8_helper(&mut asm);
    }
    if runtime_needs.mul32 && !available_runtime_helpers.contains("__aun_mul32") {
        runtime::emit_mul32_helper(&mut asm);
    }
    if (runtime_needs.mulu16_32 || runtime_needs.muls16_32)
        && !available_runtime_helpers.contains("__aun_mulu16_32")
    {
        runtime::emit_mulu16_32_helper(&mut asm);
    }
    if runtime_needs.muls16_32 && !available_runtime_helpers.contains("__aun_muls16_32") {
        runtime::emit_muls16_32_helper(&mut asm);
    }
    runtime::emit_mulfix16_helpers(&mut asm, &runtime_needs, |n| {
        available_runtime_helpers.contains(n)
    });
    bcd::emit_bcd_from_int_helpers(
        &mut asm,
        &runtime_needs.bcd_from_int,
        |name| available_runtime_helpers.contains(name),
        program.opt_goal == aun_ir::OptGoal::Size,
    );
    if runtime_needs.umulsat && !available_runtime_helpers.contains("__aun_umulsat16") {
        runtime::emit_umulsat_helper(&mut asm);
    }
    if runtime_needs.smulsat && !available_runtime_helpers.contains("__aun_smulsat16") {
        runtime::emit_smulsat_helper(&mut asm);
    }
    if (runtime_needs.umulsat32 || runtime_needs.smulsat32)
        && !available_runtime_helpers.contains("__aun_umulsat32")
    {
        runtime::emit_umulsat32_helper(&mut asm);
    }
    if runtime_needs.smulsat32 && !available_runtime_helpers.contains("__aun_smulsat32") {
        runtime::emit_smulsat32_helper(&mut asm);
    }
    if runtime_needs.udiv32_8 && !available_runtime_helpers.contains("__aun_udivrem32_8") {
        runtime::emit_udiv32_8_helper(&mut asm);
    }
    if (runtime_needs.udiv32 || runtime_needs.sdiv32)
        && !available_runtime_helpers.contains("__aun_udiv32")
    {
        runtime::emit_udiv32_helper(&mut asm);
    }
    if runtime_needs.sdiv32 && !available_runtime_helpers.contains("__aun_sdiv32") {
        runtime::emit_sdiv32_helper(&mut asm);
    }
    if (runtime_needs.udiv16 || runtime_needs.sdiv16)
        && !available_runtime_helpers.contains("__aun_udiv16")
    {
        runtime::emit_udiv16_helper(&mut asm);
    }
    if runtime_needs.sdiv16 && !available_runtime_helpers.contains("__aun_sdiv16") {
        runtime::emit_sdiv16_helper(&mut asm);
    }
    if (runtime_needs.udiv8 || runtime_needs.sdiv8)
        && !available_runtime_helpers.contains("__aun_udiv8")
    {
        runtime::emit_udiv8_helper(&mut asm);
    }
    if runtime_needs.sdiv8 && !available_runtime_helpers.contains("__aun_sdiv8") {
        runtime::emit_sdiv8_helper(&mut asm);
    }
    if runtime_needs.panic_stub && !available_runtime_helpers.contains("__aun_panic") {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label("__aun_panic".to_string()))
            .unwrap();
        emit_inst!(asm, Di).unwrap();
        emit_inst!(asm, Halt).unwrap();
    }

    Ok(asm)
}

/// Appends external `.s` modules owned by `blob` after peephole/LIR passes have finished
/// optimizing the Aun-generated portion of the overlay assembly.
pub fn append_overlay_external_asms(
    asm: &mut String,
    blob: &LoadOpSpec,
    external_asms: &[ExternalAsm],
) {
    for &ext_idx in &blob.ext_asm_indices {
        if let Some(ext) = external_asms.get(ext_idx) {
            asm.push_str(&format!(
                "\n        ; external asm `{}`\n        .area _CODE\n; @aun:ext_begin {}\n",
                ext.name, ext_idx
            ));
            asm.push_str(&ext.source);
            if !asm.ends_with('\n') {
                asm.push('\n');
            }
            asm.push_str("; @aun:ext_end\n");
        }
    }
}

/// Emits Z80 assembly for a single `#[overlay(Slot)]` state binary linked at `slot_origin`.
///
/// The overlay starts with a 3-byte-per-method jump table at `slot_origin` (ordered by
/// `on_enter`, `on_exit`, then sorted dispatched methods) so resident code can reference
/// overlay entry points at deterministic addresses, followed by the actual method bodies.
#[allow(clippy::too_many_arguments)]
pub fn emit_overlay_z80_asm(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    slot_name: &str,
    state_name: &str,
    slot_origin: u16,
    resident_symbols: &HashMap<String, u16>,
) -> Result<String, String> {
    emit_overlay_z80_lir(
        program,
        analysis,
        layout,
        opts,
        slot_name,
        state_name,
        slot_origin,
        resident_symbols,
    )
    .map(LirEmission::into_text)
}

/// Emits typed instructions and metadata directly; text APIs are listing adapters.
#[allow(clippy::too_many_arguments)]
pub fn emit_overlay_z80_lir(
    program: &IrProgram,
    analysis: &ProgramAnalysis,
    layout: &RamLayout,
    opts: CompileOptions,
    slot_name: &str,
    state_name: &str,
    slot_origin: u16,
    resident_symbols: &HashMap<String, u16>,
) -> Result<LirEmission, String> {
    let mut asm = LirEmission::new();
    asm.emit_item(crate::lir::LirItem::Comment(format!(
        "; Overlay {}::{} linked at 0x{:04X}",
        slot_name, state_name, slot_origin
    )))
    .unwrap();
    asm.emit_item(crate::lir::LirItem::Org(b::number(b::arg(&slot_origin))))
        .unwrap();

    // Import resident symbols and global RAM addresses as `.equ`
    if !resident_symbols.contains_key("__aun_ram") {
        asm.emit_item(crate::lir::LirItem::Equ(
            "__aun_ram".to_string(),
            b::number(b::arg(&layout.ram_base)),
        ))
        .unwrap();
    }
    let mut sorted_syms: Vec<(&String, &u16)> = resident_symbols.iter().collect();
    sorted_syms.sort_by_key(|(k, _)| k.as_str());
    for (name, addr) in sorted_syms {
        asm.emit_item(crate::lir::LirItem::Equ(
            name.to_string(),
            b::number(b::arg(&addr)),
        ))
        .unwrap();
    }
    for g in &layout.global_entries {
        if !resident_symbols.contains_key(&g.name) {
            asm.emit_item(crate::lir::LirItem::Equ(
                g.name.to_string(),
                b::number(b::arg(&g.addr)),
            ))
            .unwrap();
        }
    }

    let ovl_fns: Vec<&IrFunction> = program
        .functions
        .iter()
        .filter(|f| {
            !f.is_test
                && f.overlay_state
                    .as_ref()
                    .is_some_and(|(sl, st)| sl == slot_name && st == state_name)
        })
        .collect();

    // Fixed jump-table header at `slot_origin`
    asm.emit_item(crate::lir::LirItem::Label(format!(
        "ovl_{}_entry",
        state_name
    )))
    .unwrap();
    if ovl_fns.is_empty() {
        emit_inst!(asm, Ret).unwrap();
        return Ok(asm);
    }
    for f in &ovl_fns {
        emit_inst!(asm, Jp, b::arg(&z80_sym(&f.name))).unwrap();
    }

    let mut runtime_needs = RuntimeNeeds::default();
    let empty_muls = BTreeSet::new();
    let empty_bank_helpers: HashMap<runtime::BankHelperKey, runtime::SharedBankHelper> =
        HashMap::new();
    let plan = crate::overlay::partition_program(program, &[])?;
    let empty_resolved: HashMap<String, u16> = HashMap::new();
    let use_cmp_s16_helper = binop::count_cold_signed_i16_cmps(program, analysis, &plan) >= 3;
    let (memzero8_sites, memzero16_sites) = count_size_memzero_sites(program, layout);
    let use_memzero_helper = memzero8_sites + memzero16_sites >= 2;
    let use_mul16_helper = count_size_mul16_sites(program, analysis) >= 2;
    let env = EmitGlobalEnv {
        program,
        analysis,
        layout,
        opts: opts.clone(),
        shared_muls: &empty_muls,
        shared_bank_helpers: &empty_bank_helpers,
        use_cmp_s16_helper,
        use_memzero_helper,
        use_mul16_helper,
        plan: &plan,
        resolved_overlay_syms: &empty_resolved,
        pass1_placeholders: false,
    };
    par_emit::emit_functions_parallel(&env, &ovl_fns, &mut runtime_needs, &mut asm)?;
    if runtime_needs.jp_iy && !resident_symbols.contains_key("__aun_jp_iy") {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::IY);
    }
    if runtime_needs.jp_hl && !resident_symbols.contains_key("__aun_jp_hl") {
        runtime::emit_indirect_jump(&mut asm, program, Reg16::HL);
    }
    if runtime_needs.cmp_s16 && !resident_symbols.contains_key("__aun_cmp_s16") {
        runtime::emit_cmp_s16_helper(&mut asm);
    }
    if runtime_needs.memzero8 && !resident_symbols.contains_key("__aun_memzero8") {
        runtime::emit_memzero_helper(&mut asm, true);
    } else if runtime_needs.memzero && !resident_symbols.contains_key("__aun_memzero") {
        runtime::emit_memzero_helper(&mut asm, false);
    }
    if runtime_needs.mul8 && !resident_symbols.contains_key("__aun_mul8") {
        runtime::emit_mul8_helper(&mut asm);
    }
    if runtime_needs.mul16 && !resident_symbols.contains_key("__aun_mul16") {
        runtime::emit_mul16_helper(&mut asm);
    }
    if runtime_needs.mul16x8 && !resident_symbols.contains_key("__aun_mul16x8") {
        runtime::emit_mul16x8_helper(&mut asm);
    }
    if runtime_needs.mul32 && !resident_symbols.contains_key("__aun_mul32") {
        runtime::emit_mul32_helper(&mut asm);
    }
    if (runtime_needs.mulu16_32 || runtime_needs.muls16_32)
        && !resident_symbols.contains_key("__aun_mulu16_32")
    {
        runtime::emit_mulu16_32_helper(&mut asm);
    }
    if runtime_needs.muls16_32 && !resident_symbols.contains_key("__aun_muls16_32") {
        runtime::emit_muls16_32_helper(&mut asm);
    }
    runtime::emit_mulfix16_helpers(&mut asm, &runtime_needs, |n| {
        resident_symbols.contains_key(n)
    });
    bcd::emit_bcd_from_int_helpers(
        &mut asm,
        &runtime_needs.bcd_from_int,
        |name| resident_symbols.contains_key(name),
        program.opt_goal == aun_ir::OptGoal::Size,
    );
    if runtime_needs.umulsat && !resident_symbols.contains_key("__aun_umulsat16") {
        runtime::emit_umulsat_helper(&mut asm);
    }
    if runtime_needs.smulsat && !resident_symbols.contains_key("__aun_smulsat16") {
        runtime::emit_smulsat_helper(&mut asm);
    }
    if (runtime_needs.umulsat32 || runtime_needs.smulsat32)
        && !resident_symbols.contains_key("__aun_umulsat32")
    {
        runtime::emit_umulsat32_helper(&mut asm);
    }
    if runtime_needs.smulsat32 && !resident_symbols.contains_key("__aun_smulsat32") {
        runtime::emit_smulsat32_helper(&mut asm);
    }
    if runtime_needs.udiv32_8 && !resident_symbols.contains_key("__aun_udivrem32_8") {
        runtime::emit_udiv32_8_helper(&mut asm);
    }
    if (runtime_needs.udiv32 || runtime_needs.sdiv32)
        && !resident_symbols.contains_key("__aun_udiv32")
    {
        runtime::emit_udiv32_helper(&mut asm);
    }
    if runtime_needs.sdiv32 && !resident_symbols.contains_key("__aun_sdiv32") {
        runtime::emit_sdiv32_helper(&mut asm);
    }
    if (runtime_needs.udiv16 || runtime_needs.sdiv16)
        && !resident_symbols.contains_key("__aun_udiv16")
    {
        runtime::emit_udiv16_helper(&mut asm);
    }
    if runtime_needs.sdiv16 && !resident_symbols.contains_key("__aun_sdiv16") {
        runtime::emit_sdiv16_helper(&mut asm);
    }
    if (runtime_needs.udiv8 || runtime_needs.sdiv8) && !resident_symbols.contains_key("__aun_udiv8")
    {
        runtime::emit_udiv8_helper(&mut asm);
    }
    if runtime_needs.sdiv8 && !resident_symbols.contains_key("__aun_sdiv8") {
        runtime::emit_sdiv8_helper(&mut asm);
    }

    Ok(asm)
}

/// Returns `true` only for tiny non-public `#[naked]` SMC state-method stubs (`<= 4` lines)
/// that `collapse_smc_forwarding_stubs` may fold into a direct table target. All other
/// `#[naked]` bodies bypass the LIR optimization pipeline as opaque raw assembly (#295).
fn is_inline_smc_naked_stub(program: &IrProgram, eid: u32, body: &aun_ir::NakedAsmBody) -> bool {
    if body.is_pub || body.export_name.is_some() || body.template.lines().count() > 4 {
        return false;
    }
    program
        .naked_state_methods
        .iter()
        .any(|((mid, _), st_map)| {
            program.machines.get(*mid as usize).is_some_and(|m| m.smc)
                && st_map.values().any(|&v| v == eid)
        })
}

pub(crate) fn format_naked_asm_body_text(
    out: &mut String,
    program: &IrProgram,
    ef: &aun_ir::IrExternFn,
    body: &aun_ir::NakedAsmBody,
) {
    let sym = body
        .export_name
        .clone()
        .unwrap_or_else(|| z80_sym(&ef.name));
    out.push('\n');
    out.push_str(&sym);
    out.push_str(":\n");
    let expanded = inst::expand_asm_template_for_program(program, &sym, 0, &body.template);
    if expanded.contains('\n') {
        for line in expanded.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.ends_with(':') && !t.starts_with(';') {
                out.push_str(t);
                out.push('\n');
            } else {
                out.push_str("    ");
                out.push_str(t);
                out.push('\n');
            }
        }
    } else {
        for line in expanded.split(';') {
            let t = line.trim();
            if !t.is_empty() {
                out.push_str("    ");
                out.push_str(t);
                out.push('\n');
            }
        }
    }
}

pub(crate) fn is_inline_smc_naked_stub_pub(
    program: &IrProgram,
    eid: u32,
    body: &aun_ir::NakedAsmBody,
) -> bool {
    is_inline_smc_naked_stub(program, eid, body)
}

/// Appends opaque raw assembly for all primary-blob `#[naked]` functions belonging to `blob`
/// after LIR optimization passes (#295).
pub(crate) fn append_overlay_naked_asms(
    out: &mut String,
    program: &IrProgram,
    plan: &OverlayPlan,
    blob: &LoadOpSpec,
) {
    if !plan.is_primary_blob(blob.blob_id as usize) {
        return;
    }
    let mut blob_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| {
            program.externs[eid as usize].owner_state == Some((blob.machine_id, blob.state_id))
                && !is_inline_smc_naked_stub(program, eid, body)
        })
        .map(|(&id, b)| (id, b))
        .collect();
    blob_naked.sort_by_key(|(id, _)| *id);
    for (eid, body) in blob_naked {
        format_naked_asm_body_text(out, program, &program.externs[eid as usize], body);
    }
}

/// Appends opaque raw assembly for all resident `#[naked]` functions after LIR optimization (#295).
pub(crate) fn append_resident_naked_asms(
    out: &mut String,
    program: &IrProgram,
    plan: &OverlayPlan,
) {
    let overlay_owner_states: HashSet<(u32, u8)> = plan
        .blobs
        .iter()
        .map(|b| (b.machine_id, b.state_id))
        .collect();
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| {
            let ef = &program.externs[eid as usize];
            let in_overlay = ef
                .owner_state
                .is_some_and(|st| overlay_owner_states.contains(&st));
            !in_overlay && !is_inline_smc_naked_stub(program, eid, body)
        })
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    if sorted_naked.is_empty() {
        return;
    }
    out.push_str("\n        .area _CODE\n");
    for (eid, body) in sorted_naked {
        format_naked_asm_body_text(out, program, &program.externs[eid as usize], body);
    }
}

/// Appends opaque `#[naked]` `LirItem`s after peephole optimization for sdasz80 output (#295).
pub(crate) fn append_resident_naked_lir_items(
    items: &mut Vec<crate::lir::LirItem>,
    program: &IrProgram,
) {
    let mut sorted_naked: Vec<(u32, &aun_ir::NakedAsmBody)> = program
        .naked_bodies
        .iter()
        .filter(|&(&eid, body)| !is_inline_smc_naked_stub(program, eid, body))
        .map(|(&id, b)| (id, b))
        .collect();
    sorted_naked.sort_by_key(|(id, _)| *id);
    if sorted_naked.is_empty() {
        return;
    }
    let mut tmp = LirEmission::new();
    for (eid, body) in sorted_naked {
        emit_naked_asm_body(&mut tmp, program, &program.externs[eid as usize], body);
    }
    items.extend(tmp.into_lines().into_iter().map(|l| l.item));
}

fn emit_naked_asm_body(
    asm: &mut LirEmission,
    program: &IrProgram,
    ef: &aun_ir::IrExternFn,
    body: &aun_ir::NakedAsmBody,
) {
    let sym = body
        .export_name
        .clone()
        .unwrap_or_else(|| z80_sym(&ef.name));
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(sym.clone()))
        .unwrap();
    let expanded = inst::expand_asm_template_for_program(program, &sym, 0, &body.template);
    asm.emit_region(crate::lir::LirRegion::AsmBegin).unwrap();
    if expanded.contains('\n') {
        for line in expanded.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.ends_with(':') && !t.starts_with(';') {
                asm.emit_inline_fmt(format_args!("{t}")).unwrap();
            } else {
                asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
            }
        }
    } else {
        for line in expanded.split(';') {
            let t = line.trim();
            if !t.is_empty() {
                asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
            }
        }
    }
    asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();
}

#[cfg(test)]
mod tests {
    use super::index_disp_fits;

    #[test]
    fn index_disp_fits_respects_i8_bounds() {
        assert!(index_disp_fits(-128, 1));
        assert!(index_disp_fits(-128, 4));
        assert!(index_disp_fits(127, 1));
        assert!(index_disp_fits(126, 2));
        assert!(!index_disp_fits(127, 2));
        assert!(index_disp_fits(124, 4));
        assert!(!index_disp_fits(125, 4));
        assert!(!index_disp_fits(126, 4));
        assert!(!index_disp_fits(0, 0));
    }

    #[test]
    fn disp_125_4byte_ix_falls_back_to_hl() {
        let src = r#"
            struct Arr125 {
                pad: u8,
                arr: [u32; 32],
            }
            struct Big124 {
                pad: [u8; 124],
                v: u32,
            }
            #[inline(never)]
            pub fn bump125(s: &mut Arr125, x: u32) -> u32 {
                s.arr[31u16] = s.arr[31u16] +% x;
                s.pad = s.pad +% 1u8;
                s.arr[0u16] = s.arr[0u16] +% 1u32;
                s.arr[31u16]
            }
            #[inline(never)]
            pub fn bump124(s: &mut Big124, x: u32) -> u32 {
                s.v = s.v +% x;
                s.pad[0u16] = s.pad[0u16] +% 1u8;
                s.pad[1u16] = s.pad[1u16] +% 1u8;
                s.v
            }
            pub fn main() {}
        "#;
        let prog = aun_front::compile_str(0, src).expect("front");
        for opts in [
            crate::CompileOptions::debug(),
            crate::CompileOptions::release(),
        ] {
            let out = crate::compile_z80_with_options(&prog, &[], opts).expect("z80");
            assert!(
                !out.asm_listing.contains("-128"),
                "unexpected wrapping displacement -128:\n{}",
                out.asm_listing
            );
            let f125 = out
                .asm_listing
                .split("bump125:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                f125.contains("0x007D") && !f125.contains("(ix + 125)"),
                "bump125 should fall back to HL + 0x007D without (ix + 125):\n{f125}"
            );
            let f124 = out
                .asm_listing
                .split("bump124:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                f124.contains("(ix + 124)") && f124.contains("(ix + 127)"),
                "bump124 should still use (ix + 124..127):\n{f124}"
            );
        }
    }
}
