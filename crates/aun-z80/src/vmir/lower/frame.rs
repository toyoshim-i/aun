//! Function prologue/epilogue, `in stack` parameter unpacking, dual-entry `IX` fast-entry
//! wrapper, return `@live=` annotations, and interprocedural `IY` preservation analysis
//! for VMIR -> LIR lowering.

use super::super::*;
use crate::lir::{LirEmission, LirInst, LirItem, Op8};
use std::collections::{BTreeSet, HashMap};

pub(super) fn push_reg8_unique(out: &mut Vec<Reg8>, r: Reg8) {
    if !out.contains(&r) {
        out.push(r);
    }
}

pub(super) fn push_phys_loc_reg8s(loc: PhysLoc, out: &mut Vec<Reg8>) -> bool {
    match loc {
        PhysLoc::Reg8(r) => {
            push_reg8_unique(out, r.base_lir());
            true
        }
        PhysLoc::Reg16(r) => {
            if let Some((hi, lo)) = r.halves() {
                push_reg8_unique(out, hi.base_lir());
                push_reg8_unique(out, lo.base_lir());
            }
            true
        }
        PhysLoc::Frame(_) => false,
    }
}

pub(super) fn push_regmask_reg8s(mask: RegMask, out: &mut Vec<Reg8>) {
    for (bit, r) in [
        (RegMask::A, Reg8::A),
        (RegMask::B, Reg8::B),
        (RegMask::C, Reg8::C),
        (RegMask::D, Reg8::D),
        (RegMask::E, Reg8::E),
        (RegMask::H, Reg8::H),
        (RegMask::L, Reg8::L),
    ] {
        if mask.intersects(bit) {
            push_reg8_unique(out, r);
        }
    }
}

/// Computes exact `@live=` annotation for `VmirTerm::Ret`: all allocated return value registers
/// plus IPRA-preserved `B, C, D, E` (`!func.clobber_mask.contains(bit)`).
///
/// Mirrors legacy `codegen/func/prepass/mod.rs::ret_live_annot` (#899): never marks `A`, `H`, or
/// `L` live-out unless explicitly returned in `vals`, because callers never rely on `A`/`H`/`L`
/// preservation across calls and falsely marking them live blocks downstream peephole folds.
pub(super) fn vmir_ret_live_annot(
    func: &VmirFunction,
    vals: &[(VReg, PhysLoc)],
) -> Option<Vec<Reg8>> {
    let mut regs: Vec<Reg8> = Vec::new();
    for &(v, loc) in vals {
        let phys = func.allocated.get(&v).copied().unwrap_or(loc);
        push_phys_loc_reg8s(phys, &mut regs);
    }
    if func.bank_switched || func.clobber_mask != RegMask::NONE {
        for (bit, r) in [
            (RegMask::B, Reg8::B),
            (RegMask::C, Reg8::C),
            (RegMask::D, Reg8::D),
            (RegMask::E, Reg8::E),
        ] {
            if !func.clobber_mask.contains(bit) {
                push_reg8_unique(&mut regs, r);
            }
        }
    }
    regs.sort_unstable_by_key(|r| r.as_str());
    regs.dedup();
    Some(regs)
}

fn uchiguri_sym_expr(layout: &crate::uchiguri::RamLayout, addr: u16) -> SymExpr {
    if addr >= layout.ram_base && addr < layout.ram_end {
        let delta = addr.wrapping_sub(layout.ram_base);
        if delta == 0 {
            SymExpr::Sym("__aun_ram".into())
        } else if let Ok(d16) = i16::try_from(delta) {
            SymExpr::SymOffset("__aun_ram".into(), d16)
        } else {
            SymExpr::Addr(addr)
        }
    } else {
        SymExpr::Addr(addr)
    }
}

pub(super) fn emit_fixed_stack_prologue(
    program: &aun_ir::IrProgram,
    layout: &crate::uchiguri::RamLayout,
    ir_fn: &aun_ir::IrFunction,
    sp: VmirFixedStackPrologue,
    asm: &mut LirEmission,
) {
    let stack_params = &ir_fn.fixed_abi_stack_params;
    if sp.spill_p0
        && ir_fn.param_count > 0
        && !stack_params.contains(&0)
        && let Some(&p0_addr) = layout.slot_addrs.get(&(ir_fn.id, ir_fn.locals[0].id))
    {
        let m0 = uchiguri_sym_expr(layout, p0_addr);
        match program.type_size(&ir_fn.locals[0].ty) {
            1 => asm
                .emit_instruction(LirInst::StMem8 {
                    addr: m0,
                    src: Reg8::A,
                })
                .unwrap(),
            2 => asm
                .emit_instruction(LirInst::St16Mem {
                    addr: m0,
                    src: Reg16::HL,
                })
                .unwrap(),
            4 => {
                let m2 = uchiguri_sym_expr(layout, p0_addr.wrapping_add(2));
                asm.emit_instruction(LirInst::St16Mem {
                    addr: m0,
                    src: Reg16::DE,
                })
                .unwrap();
                asm.emit_instruction(LirInst::St16Mem {
                    addr: m2,
                    src: Reg16::HL,
                })
                .unwrap();
            }
            _ => {}
        }
    }
    if sp.spill_p1
        && ir_fn.param_count > 1
        && !stack_params.contains(&1)
        && let Some(&p1_addr) = layout.slot_addrs.get(&(ir_fn.id, ir_fn.locals[1].id))
    {
        let m1 = uchiguri_sym_expr(layout, p1_addr);
        match program.type_size(&ir_fn.locals[1].ty) {
            1 => {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::E),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: m1,
                    src: Reg8::A,
                })
                .unwrap();
            }
            2 => asm
                .emit_instruction(LirInst::St16Mem {
                    addr: m1,
                    src: Reg16::DE,
                })
                .unwrap(),
            _ => {}
        }
    }
    asm.emit_instruction(LirInst::Pop(Reg16::HL)).unwrap();
    let mut si = 0usize;
    while si < stack_params.len() {
        let p_idx = stack_params[si];
        let p = &ir_fn.locals[p_idx];
        let sz = program.type_size(&p.ty);
        let addr = layout.slot_addrs.get(&(ir_fn.id, p.id)).copied();
        if sz == 4 {
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a) = addr {
                asm.emit_instruction(LirInst::St16Mem {
                    addr: uchiguri_sym_expr(layout, a),
                    src: Reg16::BC,
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a) = addr {
                asm.emit_instruction(LirInst::St16Mem {
                    addr: uchiguri_sym_expr(layout, a.wrapping_add(2)),
                    src: Reg16::BC,
                })
                .unwrap();
            }
            si += 1;
        } else if sz == 2 {
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a) = addr {
                asm.emit_instruction(LirInst::St16Mem {
                    addr: uchiguri_sym_expr(layout, a),
                    src: Reg16::BC,
                })
                .unwrap();
            }
            si += 1;
        } else if si + 1 < stack_params.len()
            && program.type_size(&ir_fn.locals[stack_params[si + 1]].ty) == 1
        {
            let next_p = &ir_fn.locals[stack_params[si + 1]];
            let next_addr = layout.slot_addrs.get(&(ir_fn.id, next_p.id)).copied();
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            if let Some(a0) = addr {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: uchiguri_sym_expr(layout, a0),
                    src: Reg8::A,
                })
                .unwrap();
            }
            if let Some(a1) = next_addr {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::B),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: uchiguri_sym_expr(layout, a1),
                    src: Reg8::A,
                })
                .unwrap();
            }
            si += 2;
        } else {
            asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
            asm.emit_instruction(LirInst::Dec16(Reg16::SP)).unwrap();
            if let Some(a0) = addr {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                })
                .unwrap();
                asm.emit_instruction(LirInst::StMem8 {
                    addr: uchiguri_sym_expr(layout, a0),
                    src: Reg8::A,
                })
                .unwrap();
            }
            si += 1;
        }
    }
    asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap();
}

pub(super) fn emit_ix_fast_entry_wrapper(
    program: &aun_ir::IrProgram,
    layout: &crate::uchiguri::RamLayout,
    ir_fn: &aun_ir::IrFunction,
    sym: &str,
    fe: &VmirIxFastEntry,
    shared_muls: Option<&BTreeSet<u16>>,
    asm: &mut LirEmission,
) {
    let idx_slot = fe.idx_slot;
    if fe.save_ix {
        asm.emit_instruction(LirInst::Push(Reg16::IX)).unwrap();
    }
    let p0_sz = if ir_fn.param_count > 0 {
        program.type_size(&ir_fn.locals[0].ty)
    } else {
        0
    };
    let preserve_p0 = ir_fn.param_count > 0 && (idx_slot != 0 || !fe.hoist_param_dead_in_body);
    let preserve_p1 =
        (fe.uses_reg_param1 && (idx_slot != 1 || !fe.hoist_param_dead_in_body)) || fe.extra_uses_d;
    let preserve_p2 =
        (fe.uses_reg_param2 && (idx_slot != 2 || !fe.hoist_param_dead_in_body)) || fe.extra_uses_b;
    if preserve_p0 {
        match p0_sz {
            1 => asm.emit_instruction(LirInst::Push(Reg16::AF)).unwrap(),
            2 => asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap(),
            4 => {
                asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap();
                asm.emit_instruction(LirInst::Push(Reg16::DE)).unwrap();
            }
            _ => {}
        }
    }
    if preserve_p1 {
        asm.emit_instruction(LirInst::Push(Reg16::DE)).unwrap();
    }
    if preserve_p2 {
        asm.emit_instruction(LirInst::Push(Reg16::BC)).unwrap();
    }

    let idx_size = program.type_size(&ir_fn.locals[idx_slot as usize].ty);
    let small_u8_mul = crate::codegen::runtime::is_small_u8_array_mul(fe.len as u16, fe.elem_size);
    let use_mul_a =
        idx_size == 1 && !small_u8_mul && shared_muls.is_some_and(|m| m.contains(&fe.elem_size));
    let load_idx_slot_a = |asm: &mut LirEmission| {
        let sa = layout.slot_addrs[&(ir_fn.id, idx_slot)];
        asm.emit_instruction(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: uchiguri_sym_expr(layout, sa),
        })
        .unwrap();
    };
    if small_u8_mul {
        if idx_slot == 0 {
            let (dst, src) = if idx_size == 1 {
                (Reg8::L, Reg8::A)
            } else {
                (Reg8::A, Reg8::L)
            };
            asm.emit_instruction(LirInst::Ld8 {
                dst,
                src: Op8::Reg(src),
            })
            .unwrap();
        } else if idx_slot == 1 && fe.uses_reg_param1 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::E),
            })
            .unwrap();
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap();
        } else if idx_slot == 2 && fe.uses_reg_param2 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::C),
            })
            .unwrap();
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap();
        } else {
            load_idx_slot_a(asm);
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            })
            .unwrap();
        }
        crate::codegen::runtime::emit_mul_u8_const(fe.elem_size, "l", asm);
    } else if use_mul_a {
        if idx_slot == 1 && fe.uses_reg_param1 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::E),
            })
            .unwrap();
        } else if idx_slot == 2 && fe.uses_reg_param2 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::C),
            })
            .unwrap();
        } else if idx_slot != 0 {
            load_idx_slot_a(asm);
        }
        asm.emit_instruction(LirInst::Call {
            cond: None,
            target: format!("__aun_mul_a_{}", fe.elem_size),
        })
        .unwrap();
    } else {
        if idx_size == 1 {
            if idx_slot == 0 {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                })
                .unwrap();
            } else if idx_slot == 1 && fe.uses_reg_param1 {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::E),
                })
                .unwrap();
            } else if idx_slot == 2 && fe.uses_reg_param2 {
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                })
                .unwrap();
            } else {
                load_idx_slot_a(asm);
                asm.emit_instruction(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                })
                .unwrap();
            }
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            })
            .unwrap();
        } else if idx_slot == 1 && fe.uses_reg_param1 {
            asm.emit_instruction(LirInst::ExDeHl).unwrap();
        } else if idx_slot == 2 && fe.uses_reg_param2 {
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::B),
            })
            .unwrap();
            asm.emit_instruction(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C),
            })
            .unwrap();
        } else if idx_slot != 0 {
            let sa = layout.slot_addrs[&(ir_fn.id, idx_slot)];
            asm.emit_instruction(LirInst::Ld16Mem {
                dst: Reg16::HL,
                addr: uchiguri_sym_expr(layout, sa),
            })
            .unwrap();
        }
        if shared_muls.is_some_and(|m| m.contains(&fe.elem_size)) {
            asm.emit_instruction(LirInst::Call {
                cond: None,
                target: format!("__aun_mul_hl_{}", fe.elem_size),
            })
            .unwrap();
        } else {
            crate::codegen::runtime::emit_mul_hl_const(fe.elem_size, asm);
        }
    }

    let g = &program.globals[fe.global as usize];
    let base_sym = if g.in_rom || g.is_extern {
        if fe.base_offset == 0 {
            SymExpr::Sym(g.name.clone())
        } else {
            SymExpr::SymOffset(g.name.clone(), fe.base_offset as i16)
        }
    } else {
        let ga = layout.global_addrs[&fe.global].wrapping_add(fe.base_offset);
        if g.fixed_addr.is_none() && g.space.is_none() {
            uchiguri_sym_expr(layout, ga)
        } else {
            SymExpr::Addr(ga)
        }
    };
    asm.emit_instruction(LirInst::Ld16Imm {
        dst: Reg16::DE,
        val: base_sym,
    })
    .unwrap();
    asm.emit_instruction(LirInst::Add16 {
        dst: Reg16::HL,
        src: Reg16::DE,
    })
    .unwrap();
    asm.emit_instruction(LirInst::Push(Reg16::HL)).unwrap();
    asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();

    if preserve_p2 {
        asm.emit_instruction(LirInst::Pop(Reg16::BC)).unwrap();
    }
    if preserve_p1 {
        asm.emit_instruction(LirInst::Pop(Reg16::DE)).unwrap();
    }
    if preserve_p0 {
        match p0_sz {
            1 => asm.emit_instruction(LirInst::Pop(Reg16::AF)).unwrap(),
            2 => asm.emit_instruction(LirInst::Pop(Reg16::HL)).unwrap(),
            4 => {
                asm.emit_instruction(LirInst::Pop(Reg16::DE)).unwrap();
                asm.emit_instruction(LirInst::Pop(Reg16::HL)).unwrap();
            }
            _ => {}
        }
    }
    if fe.save_ix {
        asm.emit_instruction(LirInst::Call {
            cond: None,
            target: format!("{sym}__ix"),
        })
        .unwrap();
        asm.emit_instruction(LirInst::Pop(Reg16::IX)).unwrap();
        asm.emit_instruction(LirInst::Ret(None)).unwrap();
    }
    asm.emit_item(LirItem::Label(format!("{sym}__ix"))).unwrap();
}

/// Conservative interprocedural check determining whether `func_id` must save/restore `IY`
/// across its body. Returns `false` only when `func_id` and all of its transitive callers are
/// private, non-ISR, non-address-taken, non-HSM-dispatched, non-reentrant, and provably hold
/// zero `>= 2`-byte values or locals live across any call site reaching `func_id`.
pub(super) fn fn_must_preserve_iy(program: &aun_ir::IrProgram, func_id: u32) -> bool {
    use aun_ir::{IrFnTarget, IrInst};
    use std::collections::{HashSet, VecDeque};

    let n = program.functions.len();
    let Some(target_idx) = program.functions.iter().position(|f| f.id == func_id) else {
        return true;
    };

    let is_root_preserving = |idx: usize| -> bool {
        let f = &program.functions[idx];
        f.is_pub
            || f.export_name.is_some()
            || f.interrupt_source.is_some()
            || f.isr_entry.is_some()
            || f.is_test
            || f.is_reentrant
            || f.is_fixed_abi
            || program.pre_init_fn == Some(f.id)
    };

    if is_root_preserving(target_idx) {
        return true;
    }

    let mut addr_taken: HashSet<usize> = HashSet::new();
    let mut machine_methods: HashSet<usize> = HashSet::new();
    for mdef in &program.machines {
        let prefix = format!("{}::", mdef.name);
        for (i, f) in program.functions.iter().enumerate() {
            if f.name
                .strip_prefix(&prefix)
                .is_some_and(|rest| !rest.contains("::"))
            {
                machine_methods.insert(i);
            }
        }
        for st in &mdef.states {
            if let Some(fid) = st.on_enter
                && let Some(pos) = program.functions.iter().position(|f| f.id == fid)
            {
                machine_methods.insert(pos);
            }
            if let Some(fid) = st.on_exit
                && let Some(pos) = program.functions.iter().position(|f| f.id == fid)
            {
                machine_methods.insert(pos);
            }
            for &fid in st.methods.values() {
                if let Some(pos) = program.functions.iter().position(|f| f.id == fid) {
                    machine_methods.insert(pos);
                }
            }
        }
    }
    if let Some(target) = &program.target {
        for (i, f) in program.functions.iter().enumerate() {
            if target.on_swap_fn.as_deref() == Some(f.name.as_str())
                || target
                    .overlay_slots
                    .iter()
                    .any(|s| s.load_fn.as_deref() == Some(f.name.as_str()))
            {
                machine_methods.insert(i);
            }
        }
    }

    let id_to_idx: HashMap<u32, usize> = program
        .functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.id, i))
        .collect();
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut inline_asm_templates: Vec<&str> = Vec::new();
    for (ci, f) in program.functions.iter().enumerate() {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrFn {
                        target: IrFnTarget::Fn(fid),
                        ..
                    } => {
                        if let Some(&idx) = id_to_idx.get(fid) {
                            addr_taken.insert(idx);
                        }
                    }
                    IrInst::Call { func: cid, .. } => {
                        if let Some(&callee_idx) = id_to_idx.get(cid)
                            && !callers[callee_idx].contains(&ci)
                        {
                            callers[callee_idx].push(ci);
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        inline_asm_templates.push(asm.template.as_str());
                    }
                    _ => {}
                }
            }
        }
    }

    if addr_taken.contains(&target_idx) || machine_methods.contains(&target_idx) {
        return true;
    }

    let mut visited = vec![false; n];
    let mut wl = VecDeque::new();
    visited[target_idx] = true;
    wl.push_back(target_idx);

    while let Some(cur) = wl.pop_front() {
        let cur_fn = &program.functions[cur];
        let cur_sym = crate::analysis::z80_sym(&cur_fn.name);
        if inline_asm_templates
            .iter()
            .any(|tpl| tpl.contains(cur_sym.as_str()) || tpl.contains(cur_fn.name.as_str()))
        {
            return true;
        }
        for &caller_idx in &callers[cur] {
            if is_root_preserving(caller_idx)
                || addr_taken.contains(&caller_idx)
                || machine_methods.contains(&caller_idx)
            {
                return true;
            }
            if caller_may_hold_iy_across_call_to(program, &program.functions[caller_idx], cur_fn.id)
            {
                return true;
            }
            if !visited[caller_idx] {
                visited[caller_idx] = true;
                wl.push_back(caller_idx);
            }
        }
    }
    false
}

/// Returns `true` if `caller` could hold any `>= 2`-byte SSA value or local live (or execute
/// `IY`-sensitive `InlineAsm`) across any `Call` targeting `callee_id`.
fn caller_may_hold_iy_across_call_to(
    program: &aun_ir::IrProgram,
    caller: &aun_ir::IrFunction,
    callee_id: u32,
) -> bool {
    use aun_ir::{IrInst, IrType, Terminator};
    use std::collections::HashSet;

    if caller.blocks.is_empty() {
        return false;
    }

    // Identify wide (`>= 2`-byte) local slots and address-taken slots.
    let n_locals = caller.locals.len();
    let mut wide_local = vec![false; n_locals];
    for (i, l) in caller.locals.iter().enumerate() {
        if program.type_size(&l.ty) >= 2 {
            wide_local[i] = true;
        }
    }
    let mut addr_taken_local = vec![false; n_locals];
    let mut narrow_vals: HashSet<aun_ir::ValueId> = HashSet::new();

    for bb in &caller.blocks {
        for inst in &bb.insts {
            if let IrInst::InlineAsm(asm) = inst {
                let touches_iy =
                    |r: &str| matches!(r.to_ascii_lowercase().as_str(), "iy" | "iyh" | "iyl");
                let iy_free = asm.clobbers.as_deref().is_some_and(|cs| {
                    !cs.iter().any(|c| touches_iy(c))
                        && !asm.inputs.iter().any(|(r, _, _)| touches_iy(r))
                        && !asm.outputs.iter().any(|(r, _, _)| touches_iy(r))
                        && !asm.dst.iter().any(|(r, _, _)| touches_iy(r))
                });
                if !iy_free {
                    return true;
                }
            }
            if let IrInst::AddrLocal { slot, .. } = inst
                && (*slot as usize) < n_locals
            {
                addr_taken_local[*slot as usize] = true;
            }
            // Conservatively treat any SSA value as wide (`>= 2` bytes) unless proven <= 1 byte.
            let is_narrow = match inst {
                IrInst::ConstBool { .. }
                | IrInst::PortIn { .. }
                | IrInst::PortBitIn { .. }
                | IrInst::StateTag { .. }
                | IrInst::BcdCompare { .. }
                | IrInst::BcdByte { .. }
                | IrInst::BcdShiftByte { .. }
                | IrInst::BcdChain { .. }
                | IrInst::BcdChainConst { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueueIsEmpty { .. }
                | IrInst::QueueLen { .. } => true,
                IrInst::ConstInt { ty, .. }
                | IrInst::LoadLocal { ty, .. }
                | IrInst::LoadPtr { ty, .. }
                | IrInst::UnOp { ty, .. }
                | IrInst::Select { ty, .. } => program.type_size(ty) <= 1,
                IrInst::BinOp { op, ty, .. } => {
                    matches!(
                        op,
                        aun_ir::IrBinOp::Eq
                            | aun_ir::IrBinOp::Ne
                            | aun_ir::IrBinOp::Lt
                            | aun_ir::IrBinOp::Le
                            | aun_ir::IrBinOp::Gt
                            | aun_ir::IrBinOp::Ge
                    ) || program.type_size(ty) <= 1
                }
                IrInst::Cast { to_ty, .. } => program.type_size(to_ty) <= 1,
                IrInst::FixedInt { base, .. } => program.type_size(&IrType::Int(*base)) <= 1,
                IrInst::BitCount { .. } => true,
                IrInst::AddCarry { ty, .. } => ty.byte_size() <= 1,
                IrInst::Call { func: cid, .. } => program
                    .func(*cid)
                    .is_some_and(|cf| program.type_size(&cf.ret_ty) <= 1),
                IrInst::ExternCall { extern_fn, .. } => {
                    program.externs.get(*extern_fn as usize).is_some_and(|ef| {
                        ef.ret
                            .as_ref()
                            .is_none_or(|(ty, _)| program.type_size(ty) <= 1)
                    })
                }
                IrInst::CallIndirect { sig, .. } => sig
                    .and_then(|sid| program.fn_ptr_sigs.get(sid as usize))
                    .is_some_and(|s| {
                        s.ret
                            .as_ref()
                            .is_none_or(|(ty, _)| program.type_size(ty) <= 1)
                    }),
                IrInst::StateDispatch {
                    machine_id, method, ..
                } => program.machines.get(*machine_id as usize).is_some_and(|m| {
                    let mut saw_any = false;
                    let all_narrow = m.states.iter().all(|st| {
                        let Some(&fid) = st.methods.get(method) else {
                            return true;
                        };
                        saw_any = true;
                        program
                            .func(fid)
                            .is_some_and(|f| program.type_size(&f.ret_ty) <= 1)
                    });
                    saw_any && all_narrow
                }),
                _ => false,
            };
            if is_narrow && let Some(d) = inst.dst() {
                narrow_vals.insert(d);
            }
        }
    }

    let cfg = aun_ir::cfg::Cfg::build(caller);
    let nb = caller.blocks.len();
    let bb_id_to_idx: HashMap<aun_ir::BlockId, usize> = caller
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut use_vals: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut def_vals: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut use_locs: Vec<HashSet<usize>> = vec![HashSet::new(); nb];
    let mut def_locs: Vec<HashSet<usize>> = vec![HashSet::new(); nb];

    for (bi, bb) in caller.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if !narrow_vals.contains(&v) && !def_vals[bi].contains(&v) {
                    use_vals[bi].insert(v);
                }
            });
            match inst {
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && wide_local[si] && !def_locs[bi].contains(&si) {
                        use_locs[bi].insert(si);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && wide_local[si] && !addr_taken_local[si] {
                        def_locs[bi].insert(si);
                    }
                }
                _ => {}
            }
            if let Some(d) = inst.dst()
                && !narrow_vals.contains(&d)
            {
                def_vals[bi].insert(d);
            }
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if !narrow_vals.contains(v) && !def_vals[bi].contains(v) {
                    use_vals[bi].insert(*v);
                }
            }
            Terminator::Switch(sw) => {
                if !narrow_vals.contains(&sw.discr) && !def_vals[bi].contains(&sw.discr) {
                    use_vals[bi].insert(sw.discr);
                }
            }
            _ => {}
        }
    }

    let mut live_in_v: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut live_out_v: Vec<HashSet<aun_ir::ValueId>> = vec![HashSet::new(); nb];
    let mut live_in_l: Vec<HashSet<usize>> = vec![HashSet::new(); nb];
    let mut live_out_l: Vec<HashSet<usize>> = vec![HashSet::new(); nb];

    let max_iters = (cfg.rpo_indices().len() * 4).max(64);
    for _ in 0..max_iters {
        let mut changed = false;
        for &bi in cfg.rpo_indices().iter().rev() {
            for &succ_id in cfg.succs(caller.blocks[bi].id) {
                let Some(&si) = bb_id_to_idx.get(&succ_id) else {
                    continue;
                };
                for &v in &live_in_v[si] {
                    if live_out_v[bi].insert(v) {
                        changed = true;
                    }
                }
                for &l in &live_in_l[si] {
                    if live_out_l[bi].insert(l) {
                        changed = true;
                    }
                }
            }
            for &v in &use_vals[bi] {
                if live_in_v[bi].insert(v) {
                    changed = true;
                }
            }
            for &v in &live_out_v[bi] {
                if !def_vals[bi].contains(&v) && live_in_v[bi].insert(v) {
                    changed = true;
                }
            }
            for &l in &use_locs[bi] {
                if live_in_l[bi].insert(l) {
                    changed = true;
                }
            }
            for &l in &live_out_l[bi] {
                if !def_locs[bi].contains(&l) && live_in_l[bi].insert(l) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Walk each block containing a Call to `callee_id` backward to check exact liveness across it.
    for (bi, bb) in caller.blocks.iter().enumerate() {
        if !bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Call { func: cid, .. } if *cid == callee_id))
        {
            continue;
        }
        let mut lv = live_out_v[bi].clone();
        let mut ll = live_out_l[bi].clone();
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if !narrow_vals.contains(v) {
                    lv.insert(*v);
                }
            }
            Terminator::Switch(sw) => {
                if !narrow_vals.contains(&sw.discr) {
                    lv.insert(sw.discr);
                }
            }
            _ => {}
        }
        for inst in bb.insts.iter().rev() {
            if let Some(d) = inst.dst() {
                lv.remove(&d);
            }
            if let IrInst::Call { func: cid, .. } = inst
                && *cid == callee_id
                && (!lv.is_empty() || !ll.is_empty())
            {
                return true;
            }
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && !addr_taken_local[si] {
                        ll.remove(&si);
                    }
                }
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                    let si = *slot as usize;
                    if si < n_locals && wide_local[si] {
                        ll.insert(si);
                    }
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                if !narrow_vals.contains(&v) {
                    lv.insert(v);
                }
            });
        }
    }
    false
}
