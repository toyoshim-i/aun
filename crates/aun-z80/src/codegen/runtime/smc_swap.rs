use crate::analysis::z80_sym;
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use aun_ir::*;
use std::collections::HashMap;

/// Returns the sorted list of methods on `mdef` that actually require a runtime dispatch
/// stub (`M_disp_<method>`) and (for `#[dispatch(patchable)]`) an entry in each state's
/// SMC table (#820). Methods whose call sites were all devirtualized (e.g. narrowed
/// `match G { B(s) => s.only_b() }`) or never dispatched are omitted.
pub(crate) fn smc_methods(program: &IrProgram, mdef: &MachineDef) -> Vec<String> {
    let mut all_methods: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for st in &mdef.states {
        for m in st.methods.keys() {
            all_methods.insert(m.clone());
        }
    }
    for (mid, mname) in program.naked_state_methods.keys() {
        if *mid == mdef.id {
            all_methods.insert(mname.clone());
        }
    }
    if all_methods.is_empty() {
        return Vec::new();
    }

    let mut used: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let disp_prefix = format!("{}_disp_", mdef.name);
    let scan_asm_template = |template: &str, used: &mut std::collections::BTreeSet<String>| {
        if !template.contains(&disp_prefix) {
            return;
        }
        for m in &all_methods {
            if template.contains(&format!("{disp_prefix}{m}")) {
                used.insert(m.clone());
            }
        }
    };

    for func in &program.functions {
        if func.is_test || func.blocks.is_empty() {
            continue;
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } if *machine_id == mdef.id => {
                        used.insert(method.clone());
                    }
                    IrInst::ExternCall { extern_fn, .. } => {
                        for ((mid, mname), &eid) in &program.naked_dispatch_externs {
                            if *mid == mdef.id && eid == *extern_fn {
                                used.insert(mname.clone());
                            }
                        }
                    }
                    IrInst::InlineAsm(asm) => {
                        scan_asm_template(&asm.template, &mut used);
                    }
                    _ => {}
                }
            }
        }
    }
    for nb in program.naked_bodies.values() {
        scan_asm_template(&nb.template, &mut used);
    }

    all_methods
        .into_iter()
        .filter(|m| used.contains(m))
        .collect()
}

pub(crate) fn smc_uses_table_binder(
    mdef: &MachineDef,
    method_count: usize,
    has_boundaries: bool,
) -> bool {
    mdef.smc && (method_count >= 2 || (has_boundaries && method_count >= 1))
}

pub(crate) fn smc_table_label(mdef: &MachineDef, state_id: u8) -> String {
    format!("{}_smc_tbl_s{state_id}", mdef.name)
}

pub(crate) fn smc_bind_label(mdef: &MachineDef) -> String {
    format!("__aun_smc_bind_{}", mdef.name)
}

pub(crate) fn owned_smc_table_states(
    program: &IrProgram,
    plan: &crate::overlay::OverlayPlan,
    blob: &crate::overlay::LoadOpSpec,
) -> Vec<u8> {
    let Some(mdef) = program.machines.get(blob.machine_id as usize) else {
        return Vec::new();
    };
    let methods = smc_methods(program, mdef);
    let has_boundaries = plan
        .machine_has_boundaries
        .get(blob.machine_id as usize)
        .copied()
        .unwrap_or(false);
    if !smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
        return Vec::new();
    }
    smc_target_states(program, blob.machine_id)
        .into_iter()
        .filter(|&to_state| {
            smc_table_owner_blob(program, plan, blob.machine_id, to_state)
                == Some(blob.blob_id as usize)
        })
        .collect()
}

pub(in crate::codegen) fn smc_table_owner_blob(
    program: &IrProgram,
    plan: &crate::overlay::OverlayPlan,
    machine_id: u32,
    state_id: u8,
) -> Option<usize> {
    plan.blobs_for_enter_chain(program, machine_id, None, state_id)
        .last()
        .copied()
}

pub(in crate::codegen) fn smc_target_states(
    program: &IrProgram,
    machine_id: u32,
) -> std::collections::BTreeSet<u8> {
    let mut out = std::collections::BTreeSet::new();
    for func in &program.functions {
        if func.is_test || func.blocks.is_empty() {
            continue;
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::StateTransition {
                    machine_id: mid,
                    to_state,
                    ..
                } = inst
                    && *mid == machine_id
                {
                    out.insert(*to_state);
                }
            }
        }
    }
    out
}

pub(in crate::codegen) fn emit_smc_bind_helper(
    mdef: &MachineDef,
    method_count: usize,
    asm: &mut LirEmission,
) {
    let bind_lbl = smc_bind_label(mdef);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(bind_lbl.to_string()))
        .unwrap();
    emit_inst!(
        asm,
        Ld,
        b::r16(Reg16::DE),
        b::offset_arg(
            b::symbol(format!("{}_disp_base", mdef.name)),
            b::imm(1),
            false,
        )
    )
    .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::B), b::arg(&method_count)).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(format!("{}_lp", bind_lbl)))
        .unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
    emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
    emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
    emit_inst!(asm, Djnz, b::symbol(format!("{}_lp", bind_lbl))).unwrap();
    emit_inst!(asm, Ret).unwrap();
}

pub(in crate::codegen) fn emit_smc_state_table<F>(
    mdef: &MachineDef,
    state_id: u8,
    methods: &[String],
    resolve_target: F,
    asm: &mut LirEmission,
) where
    F: Fn(&StateDef, &str) -> String,
{
    let tbl_lbl = smc_table_label(mdef, state_id);
    asm.emit_item(crate::lir::LirItem::Blank).unwrap();
    asm.emit_item(crate::lir::LirItem::Label(tbl_lbl.to_string()))
        .unwrap();
    let st = &mdef.states[state_id as usize];
    for method in methods {
        let target = resolve_target(st, method);
        asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
            &(target),
        ))]))
        .unwrap();
    }
}

pub(in crate::codegen) fn emit_dispatch_stub<F>(
    mdef: &MachineDef,
    method: &str,
    use_smc: bool,
    resolve_target: F,
    asm: &mut LirEmission,
) where
    F: Fn(&StateDef) -> String,
{
    let vtbl_lbl = format!("{}_vtbl_{method}", mdef.name);
    let disp_lbl = format!("{}_disp_{method}", mdef.name);

    if !use_smc {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(vtbl_lbl.to_string()))
            .unwrap();
        for st in &mdef.states {
            let target = resolve_target(st);
            asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
                &(target),
            ))]))
            .unwrap();
        }
    }

    asm.emit_item(crate::lir::LirItem::Label(disp_lbl.to_string()))
        .unwrap();
    if use_smc {
        // Self-modifying direct JP (10T, 3B) — patched in RAM on every transition
        let init_target = resolve_target(&mdef.states[mdef.initial_state as usize]);
        emit_inst!(asm, Jp, b::arg(&init_target)).unwrap();
    } else {
        // Table-driven dispatch preserving HL = self
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        if mdef.tag_offset > 0 {
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset)).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&vtbl_lbl)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL))).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    }
}

pub(in crate::codegen) fn emit_bank_switch(
    program: &IrProgram,
    group: &str,
    banks: &[String],
    asm: &mut LirEmission,
) -> Result<(), String> {
    let Some(target) = &program.target else {
        return Ok(());
    };
    let Some(bg) = target.bank_groups.iter().find(|g| g.name == group) else {
        return Ok(());
    };
    let mut sorted_target = banks.to_vec();
    sorted_target.sort();
    if let Some((_, ops)) = bg.switches.iter().find(|(combo, _)| {
        let mut s = combo.clone();
        s.sort();
        s == sorted_target
    }) {
        for op in ops {
            emit_port_write_op(op, asm)?;
        }
    }
    Ok(())
}

pub(in crate::codegen) fn emit_port_write_op(
    op: &PortWriteOp,
    asm: &mut LirEmission,
) -> Result<(), String> {
    fn byte(s: &str) -> Option<u8> {
        let s = s.trim();
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u8::from_str_radix(hex, 16).ok(),
            None => s.parse().ok(),
        }
    }
    let expr = op.val_expr.trim();
    if let Some(val) = byte(expr) {
        if val == 0 {
            emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
        } else {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&val)).unwrap();
        }
    } else {
        let (sym, mask) = expr
            .split_once(['|', '&'])
            .map_or((expr, None), |(s, m)| (s.trim(), Some(m)));
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::arg(&sym))).unwrap();
        if let Some(mask) = mask {
            let val =
                byte(mask).ok_or_else(|| format!("expected byte mask in port write `{expr}`"))?;
            if expr.contains('|') {
                emit_inst!(asm, Or, b::arg(&val)).unwrap();
            } else {
                emit_inst!(asm, And, b::arg(&val)).unwrap();
            }
        }
    }
    emit_inst!(asm, Out, b::mem(b::arg(&op.port)), b::r8(Reg8::A)).unwrap();
    Ok(())
}

/// Returns `true` if `state_id` owns any mutable non-ROM `#[zero_on_enter]` buffer.
pub(crate) fn has_zero_state_buffers(program: &IrProgram, machine_id: u32, state_id: u8) -> bool {
    program.globals.iter().any(|g| {
        g.owner_state == Some((machine_id, state_id))
            && g.zero_on_enter
            && !g.in_rom
            && !g.is_extern
            && program.type_size(&g.ty) > 0
    })
}

/// Emits Z80 zero-initialization sequences for any `#[zero_on_enter]` state buffers
/// belonging to states in `enter_states`. Clobbers `A`, `HL`, `DE`, `BC` when returning `true`.
pub(in crate::codegen) fn emit_zero_state_buffers(
    asm: &mut LirEmission,
    program: &IrProgram,
    layout: &crate::uchiguri::RamLayout,
    machine_id: u32,
    enter_states: &[u8],
    use_memzero_helper: bool,
    runtime_needs: Option<&mut crate::codegen::RuntimeNeeds>,
) -> bool {
    let mut emitted = false;
    let mut needs = runtime_needs;
    for entry in &layout.global_entries {
        if entry.size == 0 {
            continue;
        }
        let Some(g) = program.globals.get(entry.global_id as usize) else {
            continue;
        };
        if !g.zero_on_enter || g.in_rom || g.is_extern {
            continue;
        }
        let Some((mid, sid)) = g.owner_state else {
            continue;
        };
        if mid != machine_id || !enter_states.contains(&sid) {
            continue;
        }
        let (addr_expr, addr_next) = if g.fixed_addr.is_none() && g.space.is_none() {
            (
                crate::codegen::fmt_uchiguri_imm(layout.ram_base, entry.addr),
                crate::codegen::fmt_uchiguri_imm(layout.ram_base, entry.addr.wrapping_add(1)),
            )
        } else {
            (b::imm(entry.addr), b::imm(entry.addr.wrapping_add(1)))
        };
        match entry.size {
            1 => {
                emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::arg(&addr_expr)), b::r8(Reg8::A)).unwrap();
            }
            2 => {
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::arg(&addr_expr)), b::r16(Reg16::HL)).unwrap();
            }
            n if use_memzero_helper && n >= 5 => {
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&addr_expr)).unwrap();
                if n <= 256 {
                    if let Some(rn) = needs.as_deref_mut() {
                        rn.memzero8 = true;
                    }
                    let cnt = ((n - 1) & 0xFF) as u8;
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&cnt)).unwrap();
                    emit_inst!(asm, Call, b::symbol("__aun_memzero8".to_string())).unwrap();
                } else {
                    if let Some(rn) = needs.as_deref_mut() {
                        rn.memzero = true;
                    }
                    emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&(n - 1))).unwrap();
                    emit_inst!(asm, Call, b::symbol("__aun_memzero".to_string())).unwrap();
                }
            }
            n => {
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&addr_expr)).unwrap();
                emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&addr_next)).unwrap();
                emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&(n - 1))).unwrap();
                emit_inst!(asm, Ldir).unwrap();
            }
        }
        // Apply any non-zero declared struct field defaults after zero-filling (#131).
        if g.init.len() == entry.size as usize && g.init.iter().any(|&b| b != 0) {
            let is_u = g.fixed_addr.is_none() && g.space.is_none();
            let fmt_mem = |off: u16| {
                let a = entry.addr.wrapping_add(off);
                if is_u {
                    crate::codegen::fmt_uchiguri_mem(layout.ram_base, a)
                } else {
                    b::mem(b::imm(a))
                }
            };
            let mut i = 0usize;
            while i < g.init.len() {
                if g.init[i] == 0 {
                    i += 1;
                    continue;
                }
                if i + 1 < g.init.len() && g.init[i + 1] != 0 {
                    let w = u16::from_le_bytes([g.init[i], g.init[i + 1]]);
                    let m = fmt_mem(i as u16);
                    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&w)).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m), b::r16(Reg16::HL)).unwrap();
                    i += 2;
                } else {
                    let m = fmt_mem(i as u16);
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&g.init[i])).unwrap();
                    emit_inst!(asm, Ld, b::arg(&m), b::r8(Reg8::A)).unwrap();
                    i += 1;
                }
            }
        }
        emitted = true;
    }
    emitted
}

/// Emits Resident ROM `LoadOp` tables (`__aun_swap_m{mid}_t{to}`) and deduplicated
/// overlay/HSM transition trampolines (`__aun_tr_...`) so cross-overlay and nested
/// transitions execute safely from Resident code without self-overwriting.
#[allow(clippy::too_many_arguments)]
pub(in crate::codegen) fn emit_swap_tables_and_trampolines(
    program: &IrProgram,
    layout: &crate::uchiguri::RamLayout,
    opts: &crate::CompileOptions,
    plan: &crate::overlay::OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    resolved_blob_spans: &[(u16, u16)],
    pass1_placeholders: bool,
    trampolines: &std::collections::BTreeSet<crate::codegen::TrampolineKey>,
    panic_stub: &mut bool,
    asm: &mut LirEmission,
) {
    let swap_fn_sym: Option<String> = program
        .target
        .as_ref()
        .and_then(|t| t.on_swap_fn.as_ref())
        .map(|n| z80_sym(n));

    // 1. Emit per-(machine, target_leaf) ROM LoadOp tables, trimming unreachable ancestor prefixes (#852).
    let mut table_lens: HashMap<(u32, u8), usize> = HashMap::new();
    if swap_fn_sym.is_some() {
        for key in trampolines {
            let mdef = &program.machines[key.machine_id as usize];
            let needed = match key.from_state {
                None => plan
                    .blobs_for_enter_chain(program, key.machine_id, None, key.to_state)
                    .len(),
                Some(from) => {
                    let lca = mdef.lca(from, key.to_state);
                    plan.blobs_for_enter_chain(program, key.machine_id, lca, key.to_state)
                        .len()
                }
            };
            let entry = table_lens
                .entry((key.machine_id, key.to_state))
                .or_insert(0);
            if needed > *entry {
                *entry = needed;
            }
        }
        let mut emitted_tables: std::collections::BTreeSet<(u32, u8)> =
            std::collections::BTreeSet::new();
        for key in trampolines {
            if !emitted_tables.insert((key.machine_id, key.to_state)) {
                continue;
            }
            let all_blobs = plan.blobs_for_enter_chain(program, key.machine_id, None, key.to_state);
            let max_needed = table_lens
                .get(&(key.machine_id, key.to_state))
                .copied()
                .unwrap_or(all_blobs.len())
                .min(all_blobs.len());
            if max_needed == 0 {
                continue;
            }
            let start_idx = all_blobs.len() - max_needed;
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!(
                "__aun_swap_m{}_t{}",
                key.machine_id, key.to_state
            )))
            .unwrap();
            for &bi in &all_blobs[start_idx..] {
                let spec = &plan.blobs[bi];
                let (dst, size) = resolved_blob_spans.get(bi).copied().unwrap_or((0, 0));
                asm.emit_item(crate::lir::LirItem::DataBytes(vec![
                    b::number(b::arg(&spec.blob_id)) as u8,
                    b::number(b::arg(&spec.space_id)) as u8,
                ]))
                .unwrap();
                asm.emit_item(crate::lir::LirItem::DataWords(vec![
                    b::expr(b::arg(&dst)),
                    b::expr(b::arg(&size)),
                ]))
                .unwrap();
            }
        }
    }

    let emit_swap_slice = |asm: &mut LirEmission, mid: u32, to_state: u8, lca: Option<u8>| {
        let enter_blobs = plan.blobs_for_enter_chain(program, mid, lca, to_state);
        if enter_blobs.is_empty() {
            return;
        }
        if let Some(ref ssym) = swap_fn_sym {
            let emitted_len = table_lens
                .get(&(mid, to_state))
                .copied()
                .unwrap_or(enter_blobs.len());
            let skip = emitted_len.saturating_sub(enter_blobs.len());
            let count = enter_blobs.len();
            let tbl_lbl = format!("__aun_swap_m{mid}_t{to_state}");
            if skip == 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&tbl_lbl)).unwrap();
            } else {
                emit_inst!(
                    asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::offset_arg(b::arg(&tbl_lbl), b::arg(&(skip * 6)), false)
                )
                .unwrap();
            }
            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&count)).unwrap();
            emit_inst!(asm, Call, b::arg(&ssym)).unwrap();
        } else {
            for &bi in &enter_blobs {
                let spec = &plan.blobs[bi];
                if let Some(ref load_fn) = spec.load_fn {
                    let has_load_sym = program
                        .functions
                        .iter()
                        .any(|f| !f.is_test && &f.name == load_fn)
                        || program.externs.iter().any(|e| &e.name == load_fn);
                    if has_load_sym {
                        let arg_val = if spec.slot_name.is_some() {
                            spec.state_id
                        } else {
                            spec.blob_id
                        };
                        emit_inst!(asm, Ld, b::r8(Reg8::A), b::arg(&arg_val)).unwrap();
                        emit_inst!(asm, Call, b::arg(&load_fn)).unwrap();
                    }
                }
            }
        }
    };

    let emit_copy_tag_smc = |asm: &mut LirEmission,
                             mdef: &MachineDef,
                             key: crate::codegen::TrampolineKey| {
        if key.copy_end > key.copy_start
            && let Some(stage_base) = layout.machine_stage_addr
        {
            let copy_len = key.copy_end - key.copy_start;
            let src_addr = stage_base.wrapping_add(key.copy_start);
            let dst_off = mdef.payload_offset.wrapping_add(key.copy_start);
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            if dst_off > 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&dst_off)).unwrap();
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(
                asm,
                Ld,
                b::r16(Reg16::HL),
                b::arg(&(crate::codegen::fmt_uchiguri_imm(layout.ram_base, src_addr)))
            )
            .unwrap();
            if copy_len == 1 {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&copy_len)).unwrap();
                emit_inst!(asm, Ldir).unwrap();
            }
        }

        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        if mdef.tag_offset > 0 {
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset)).unwrap();
            emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&key.to_state)).unwrap();
        emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();

        if mdef.smc {
            let methods = smc_methods(program, mdef);
            let has_boundaries = plan.machine_has_boundaries[key.machine_id as usize];
            if smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
                let tbl_sym = smc_table_label(mdef, key.to_state);
                let tbl_ref = if smc_table_owner_blob(program, plan, key.machine_id, key.to_state)
                    .is_some()
                {
                    if pass1_placeholders {
                        format!("0x{:04X}", 0xE001u16.wrapping_add(key.to_state as u16))
                    } else if let Some(&addr) = resolved_overlay_syms.get(&tbl_sym) {
                        format!("0x{addr:04X}")
                    } else {
                        tbl_sym
                    }
                } else {
                    tbl_sym
                };
                emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&tbl_ref)).unwrap();
                emit_inst!(asm, Call, b::arg(&smc_bind_label(mdef))).unwrap();
            } else {
                let st = &mdef.states[key.to_state as usize];
                for method in methods {
                    let target = crate::codegen::resolve_state_method_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        mdef,
                        st,
                        &method,
                    );
                    emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&target)).unwrap();
                    emit_inst!(
                        asm,
                        Ld,
                        b::mem(b::symbol(format!("{}_disp_{}+1", mdef.name, method))),
                        b::r16(Reg16::HL)
                    )
                    .unwrap();
                }
            }
        }
    };

    let emit_enter_chain = |asm: &mut LirEmission, fns: &[u32]| {
        if fns.is_empty() {
            emit_inst!(asm, Ret).unwrap();
            return;
        }
        for (i, &fid) in fns.iter().enumerate() {
            let tgt = crate::codegen::resolve_fn_target(
                program,
                plan,
                resolved_overlay_syms,
                pass1_placeholders,
                fid,
            );
            if i + 1 < fns.len() {
                emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Call, b::arg(&tgt)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            } else {
                emit_inst!(asm, Jp, b::arg(&tgt)).unwrap();
            }
        }
    };

    // 2. Deduplicate static trampolines by effective transition work `(machine_id, lca, to_state,
    // exit_fns, copy_start, copy_end)` and emit a table-driven helper under `OptGoal::Size` (#852).
    type StaticSig = (u32, Option<u8>, u8, Vec<u32>, u16, u16);
    let mut static_groups: std::collections::BTreeMap<
        StaticSig,
        Vec<crate::codegen::TrampolineKey>,
    > = std::collections::BTreeMap::new();
    let mut dynamic_tramps: Vec<crate::codegen::TrampolineKey> = Vec::new();
    for &key in trampolines {
        if let Some(from) = key.from_state {
            let mdef = &program.machines[key.machine_id as usize];
            let lca = mdef.lca(from, key.to_state);
            let exit_fns: Vec<u32> = mdef
                .ancestors(from)
                .into_iter()
                .rev()
                .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                .filter_map(|a| mdef.states[a as usize].on_exit)
                .collect();
            static_groups
                .entry((
                    key.machine_id,
                    lca,
                    key.to_state,
                    exit_fns,
                    key.copy_start,
                    key.copy_end,
                ))
                .or_default()
                .push(key);
        } else {
            dynamic_tramps.push(key);
        }
    }

    let is_compact_eligible = |sig: &StaticSig| -> bool {
        if program.opt_goal != aun_ir::OptGoal::Size || swap_fn_sym.is_none() {
            return false;
        }
        let (mid, lca, to_state, exit_fns, copy_start, copy_end) = sig;
        if !exit_fns.is_empty() || copy_end > copy_start {
            return false;
        }
        let mdef = &program.machines[*mid as usize];
        if mdef.tag_offset != 0 || !mdef.smc {
            return false;
        }
        let methods = smc_methods(program, mdef);
        let has_boundaries = plan.machine_has_boundaries[*mid as usize];
        if !smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
            return false;
        }
        let enter_blobs = plan.blobs_for_enter_chain(program, *mid, *lca, *to_state);
        !enter_blobs.is_empty() && enter_blobs.len() <= u8::MAX as usize
    };

    let mut compact_counts: HashMap<u32, usize> = HashMap::new();
    for sig in static_groups.keys() {
        if is_compact_eligible(sig) {
            *compact_counts.entry(sig.0).or_default() += 1;
        }
    }
    let use_compact_helper = |mid: u32| compact_counts.get(&mid).copied().unwrap_or(0) >= 3;

    // Emit shared table-driven transition executor per qualifying machine (`__aun_tr_exec_m{mid}`).
    if let Some(ref ssym) = swap_fn_sym {
        let mut mids: Vec<u32> = compact_counts
            .iter()
            .filter_map(|(&m, &cnt)| (cnt >= 3).then_some(m))
            .collect();
        mids.sort_unstable();
        for mid in mids {
            let mdef = &program.machines[mid as usize];
            asm.emit_item(crate::lir::LirItem::Blank).unwrap();
            asm.emit_item(crate::lir::LirItem::Label(format!("__aun_tr_exec_m{mid}")))
                .unwrap();
            // In: HL = maddr, DE = &desc { swap_ptr: u16, count: u8, to_state: u8, smc_tbl: u16 }
            // Out: HL = maddr
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::C), b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
            emit_inst!(asm, Call, b::arg(&ssym)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::DE))).unwrap();
            emit_inst!(asm, Inc, b::r16(Reg16::DE)).unwrap();
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();
            emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::mem(b::r16(Reg16::HL))).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Call, b::arg(&smc_bind_label(mdef))).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Ret).unwrap();
        }
    }

    let mut desc_idx = 0usize;
    for (sig, keys) in &static_groups {
        let (mid, lca, to_state, exit_fns, _, _) = sig;
        let rep = keys[0];
        let mdef = &program.machines[*mid as usize];
        let enter_states: Vec<u8> = mdef
            .ancestors(*to_state)
            .into_iter()
            .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
            .collect();
        let enter_fns: Vec<u32> = enter_states
            .iter()
            .filter_map(|&a| mdef.states[a as usize].on_enter)
            .collect();
        let has_zero = enter_states
            .iter()
            .any(|&a| has_zero_state_buffers(program, *mid, a));

        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        for key in keys {
            asm.emit_item(crate::lir::LirItem::Label(key.label()))
                .unwrap();
        }

        if is_compact_eligible(sig) && use_compact_helper(*mid) {
            let desc_lbl = format!("__aun_tr_desc_m{mid}_{desc_idx}");
            desc_idx += 1;
            let exec_lbl = format!("__aun_tr_exec_m{mid}");
            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&desc_lbl)).unwrap();
            if !has_zero && enter_fns.is_empty() {
                emit_inst!(asm, Jp, b::arg(&exec_lbl)).unwrap();
            } else {
                emit_inst!(asm, Call, b::arg(&exec_lbl)).unwrap();
                if has_zero {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_zero_state_buffers(asm, program, layout, *mid, &enter_states, false, None);
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
                emit_enter_chain(asm, &enter_fns);
            }
            // Emit 6-byte transition descriptor right after the stub.
            let enter_blobs = plan.blobs_for_enter_chain(program, *mid, *lca, *to_state);
            let emitted_len = table_lens
                .get(&(*mid, *to_state))
                .copied()
                .unwrap_or(enter_blobs.len());
            let skip = emitted_len.saturating_sub(enter_blobs.len());
            let swap_lbl = format!("__aun_swap_m{mid}_t{to_state}");
            let swap_expr = if skip == 0 {
                b::expr(b::arg(&swap_lbl))
            } else {
                b::expr(b::offset_arg(b::arg(&swap_lbl), b::arg(&(skip * 6)), false))
            };
            let tbl_sym = smc_table_label(mdef, *to_state);
            let tbl_ref = if smc_table_owner_blob(program, plan, *mid, *to_state).is_some() {
                if pass1_placeholders {
                    format!("0x{:04X}", 0xE001u16.wrapping_add(*to_state as u16))
                } else if let Some(&addr) = resolved_overlay_syms.get(&tbl_sym) {
                    format!("0x{addr:04X}")
                } else {
                    tbl_sym
                }
            } else {
                tbl_sym
            };
            asm.emit_item(crate::lir::LirItem::Label(desc_lbl)).unwrap();
            asm.emit_item(crate::lir::LirItem::DataWords(vec![swap_expr]))
                .unwrap();
            asm.emit_item(crate::lir::LirItem::DataBytes(vec![
                enter_blobs.len() as u8,
                *to_state,
            ]))
            .unwrap();
            asm.emit_item(crate::lir::LirItem::DataWords(vec![b::expr(b::arg(
                &tbl_ref,
            ))]))
            .unwrap();
            continue;
        }

        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        for &exit_fn in exit_fns {
            let tgt = crate::codegen::resolve_fn_target(
                program,
                plan,
                resolved_overlay_syms,
                pass1_placeholders,
                exit_fn,
            );
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Call, b::arg(&tgt)).unwrap();
        }
        emit_swap_slice(asm, *mid, *to_state, *lca);
        emit_copy_tag_smc(asm, mdef, rep);
        emit_zero_state_buffers(asm, program, layout, *mid, &enter_states, false, None);
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_enter_chain(asm, &enter_fns);
    }

    // 3. Emit dynamic (`from_state == None`) Resident transition trampolines
    for key in dynamic_tramps {
        let lbl = key.label();
        let mdef = &program.machines[key.machine_id as usize];
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(lbl.to_string()))
            .unwrap();

        // Dynamic `from_state == None`: HL = maddr, DE = site_id (if check_transitions)
        let has_hierarchy = mdef.states.iter().any(|s| s.parent.is_some());
        let exit_cases: Vec<(u8, Vec<u32>)> =
            if has_hierarchy && mdef.states.iter().any(|s| s.on_exit.is_some()) {
                let mut cases = Vec::new();
                for st in mdef.states.iter().filter(|s| s.is_leaf) {
                    let lca = mdef.lca(st.id, key.to_state);
                    let fns: Vec<u32> = mdef
                        .ancestors(st.id)
                        .into_iter()
                        .rev()
                        .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                        .filter_map(|a| mdef.states[a as usize].on_exit)
                        .collect();
                    if !fns.is_empty() {
                        cases.push((st.id, fns));
                    }
                }
                cases
            } else {
                Vec::new()
            };
        let has_flat_exit = !has_hierarchy && mdef.states.iter().any(|s| s.on_exit.is_some());
        let has_exit_call = has_flat_exit || !exit_cases.is_empty();

        let all_blobs = plan.blobs_for_enter_chain(program, key.machine_id, None, key.to_state);
        let ancs = mdef.ancestors(key.to_state);
        let any_enter = ancs
            .iter()
            .any(|&a| mdef.states[a as usize].on_enter.is_some());
        let any_zero = ancs
            .iter()
            .any(|&a| has_zero_state_buffers(program, key.machine_id, a));
        let need_old_state_for_swap = !all_blobs.is_empty();
        let need_old_state_for_enter = has_hierarchy && (any_enter || any_zero);
        let need_old_state_saved = need_old_state_for_swap || need_old_state_for_enter;
        let need_read_tag =
            opts.check_transitions || !exit_cases.is_empty() || need_old_state_saved;

        if !need_read_tag {
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        } else if mdef.tag_offset == 0 && !opts.check_transitions {
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
            if need_old_state_saved {
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
            }
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        } else {
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            if mdef.tag_offset > 0 {
                emit_inst!(asm, Ld, b::r16(Reg16::BC), b::arg(&mdef.tag_offset)).unwrap();
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();

            if opts.check_transitions {
                *panic_stub = true;
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                emit_inst!(asm, Ld, b::r8(Reg8::B), b::imm(0)).unwrap();
                emit_inst!(
                    asm,
                    Ld,
                    b::r16(Reg16::HL),
                    b::symbol(format!("{}_tmask", mdef.name))
                )
                .unwrap();
                emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                let bit = key.to_state;
                if bit < 8 {
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(asm, Bit, b::arg(&bit), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(asm, Bit, b::arg(&(bit - 8)), b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("nz".to_string()),
                    b::symbol(format!("{}_ok", lbl))
                )
                .unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_inst!(asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(
                    asm,
                    Ld,
                    b::r8(Reg8::A),
                    b::arg(&(PanicCode::InvalidTransition as u8))
                )
                .unwrap();
                emit_inst!(asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                asm.emit_item(crate::lir::LirItem::Label(format!("{}_ok", lbl)))
                    .unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
            }

            if need_old_state_saved {
                // Keep Stack as [ret_pc, old_state, maddr] with A = old_state
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
            }
        }

        // Dynamic bottom-up on_exit
        if has_flat_exit {
            emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(asm, Call, b::symbol(format!("{}_disp_on_exit", mdef.name))).unwrap();
        } else if !exit_cases.is_empty() {
            for (ci, (sid, fns)) in exit_cases.iter().enumerate() {
                emit_inst!(asm, Cp, b::arg(&sid)).unwrap();
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("nz".to_string()),
                    b::symbol(format!("{}_ex_nx{}", lbl, ci))
                )
                .unwrap();
                for &fid in fns {
                    let tgt = crate::codegen::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        fid,
                    );
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(asm, Call, b::arg(&tgt)).unwrap();
                }
                emit_inst!(asm, Jp, b::symbol(format!("{}_ex_done", lbl))).unwrap();
                asm.emit_item(crate::lir::LirItem::Label(format!("{}_ex_nx{}", lbl, ci)))
                    .unwrap();
            }
            asm.emit_item(crate::lir::LirItem::Label(format!("{}_ex_done", lbl)))
                .unwrap();
        }

        // Dynamic overlay swap suffix strictly below runtime enclosing-boundary LCA
        if !all_blobs.is_empty() {
            if has_exit_call {
                emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
                emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            }
            for (rev_k, &bi) in all_blobs.iter().enumerate().rev() {
                let b_state = plan.blobs[bi].state_id;
                let st_b = &mdef.states[b_state as usize];
                let (lo, hi) = st_b.leaf_range;
                if lo > 0 {
                    emit_inst!(asm, Cp, b::arg(&lo)).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::r8(Reg8::C),
                        b::symbol(format!("{}_sw_nx{}", lbl, rev_k))
                    )
                    .unwrap();
                }
                if hi < 255 {
                    emit_inst!(asm, Cp, b::arg(&(hi + 1))).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::symbol("nc".to_string()),
                        b::symbol(format!("{}_sw_nx{}", lbl, rev_k))
                    )
                    .unwrap();
                }
                emit_swap_slice(asm, key.machine_id, key.to_state, Some(b_state));
                emit_inst!(asm, Jp, b::symbol(format!("{}_sw_done", lbl))).unwrap();
                asm.emit_item(crate::lir::LirItem::Label(format!(
                    "{}_sw_nx{}",
                    lbl, rev_k
                )))
                .unwrap();
            }
            emit_swap_slice(asm, key.machine_id, key.to_state, None);
            asm.emit_item(crate::lir::LirItem::Label(format!("{}_sw_done", lbl)))
                .unwrap();
        }

        // Staged copy, tag write, SMC patch
        emit_copy_tag_smc(asm, mdef, key);

        // Pop maddr into HL (and old_state into A when saved — stack clean!)
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        if need_old_state_saved {
            emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
        }

        // Dynamic top-down on_enter strictly below runtime LCA
        if !any_enter && !any_zero {
            emit_inst!(asm, Ret).unwrap();
        } else if mdef.states.iter().all(|s| s.parent.is_none()) {
            let enter_fns: Vec<u32> = ancs
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            if any_zero {
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                }
                emit_zero_state_buffers(asm, program, layout, key.machine_id, &ancs, false, None);
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
            }
            emit_enter_chain(asm, &enter_fns);
        } else {
            for (ci, &anc) in ancs.iter().enumerate().rev() {
                let st_anc = &mdef.states[anc as usize];
                let (lo, hi) = st_anc.leaf_range;
                if lo > 0 {
                    emit_inst!(asm, Cp, b::arg(&lo)).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::r8(Reg8::C),
                        b::symbol(format!("{}_en_nx{}", lbl, ci))
                    )
                    .unwrap();
                }
                if hi < 255 {
                    emit_inst!(asm, Cp, b::arg(&(hi + 1))).unwrap();
                    emit_inst!(
                        asm,
                        Jr,
                        b::symbol("nc".to_string()),
                        b::symbol(format!("{}_en_nx{}", lbl, ci))
                    )
                    .unwrap();
                }
                let enter_states: Vec<u8> = ancs
                    .iter()
                    .copied()
                    .filter(|&a| a != anc && mdef.is_ancestor(anc, a))
                    .collect();
                let enter_fns: Vec<u32> = enter_states
                    .iter()
                    .filter_map(|&a| mdef.states[a as usize].on_enter)
                    .collect();
                if enter_states
                    .iter()
                    .any(|&a| has_zero_state_buffers(program, key.machine_id, a))
                {
                    if !enter_fns.is_empty() {
                        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                    }
                    emit_zero_state_buffers(
                        asm,
                        program,
                        layout,
                        key.machine_id,
                        &enter_states,
                        false,
                        None,
                    );
                    if !enter_fns.is_empty() {
                        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                    }
                }
                emit_enter_chain(asm, &enter_fns);
                asm.emit_item(crate::lir::LirItem::Label(format!("{}_en_nx{}", lbl, ci)))
                    .unwrap();
            }
            let enter_fns: Vec<u32> = ancs
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            if any_zero {
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
                }
                emit_zero_state_buffers(asm, program, layout, key.machine_id, &ancs, false, None);
                if !enter_fns.is_empty() {
                    emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
            }
            emit_enter_chain(asm, &enter_fns);
        }
    }
}

#[test]
fn issue659_masked_bank_writes_use_immediates() {
    for (expr, opcode) in [("_base | 0X40", "or"), ("_base & 63", "and")] {
        let mut asm = LirEmission::new();
        emit_port_write_op(
            &PortWriteOp {
                port: 0x32,
                val_expr: expr.into(),
            },
            &mut asm,
        )
        .unwrap();
        let text = asm.into_text();
        assert!(
            text.contains("(_base)") && text.contains(opcode) && text.contains("out ("),
            "{text}"
        );
    }
}

/// Canonical key for a compiler-synthesized `BankEnter` or `BankExit` sequence (#815, #861).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BankHelperKey {
    pub is_enter: bool,
    pub group: String,
    pub banks: Vec<String>,
    pub di_or_ei: bool,
    /// Optional immediately-following `__aun_dyn_bank_<group> = id` store folded into the helper.
    pub dyn_bank_store: Option<(u32, u8)>,
}

impl BankHelperKey {
    pub(in crate::codegen) fn new(
        is_enter: bool,
        group: &str,
        banks: &[String],
        di_or_ei: bool,
        dyn_bank_store: Option<(u32, u8)>,
    ) -> Self {
        let mut sorted = banks.to_vec();
        sorted.sort();
        Self {
            is_enter,
            group: group.to_string(),
            banks: sorted,
            di_or_ei,
            dyn_bank_store,
        }
    }

    pub(in crate::codegen) fn symbol_name(&self) -> String {
        let dir = if self.is_enter { "enter" } else { "exit" };
        let mut sym = format!("__aun_bank_{dir}_{}", self.group);
        for b in &self.banks {
            sym.push('_');
            for ch in b.chars() {
                sym.push(if ch.is_ascii_alphanumeric() || ch == '_' {
                    ch
                } else {
                    '_'
                });
            }
        }
        if self.di_or_ei {
            sym.push_str(if self.is_enter { "_di" } else { "_ei" });
        }
        if let Some((_, id)) = self.dyn_bank_store {
            sym.push_str(&format!("_d{id}"));
        }
        sym
    }
}

fn bank_helper_body_bytes(program: &IrProgram, key: &BankHelperKey) -> Option<usize> {
    let mut tmp = LirEmission::new();
    if key.is_enter && key.di_or_ei {
        emit_inst!(&mut tmp, Di).unwrap();
    }
    emit_bank_switch(program, &key.group, &key.banks, &mut tmp).ok()?;
    if !key.is_enter && key.di_or_ei {
        emit_inst!(&mut tmp, Ei).unwrap();
    }
    let bytes: usize = tmp.lines().iter().map(|l| l.item.byte_len()).sum();
    Some(bytes)
}

/// Outlined `__aun_bank_{enter,exit}_*` helper metadata (#815, #861, #876).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SharedBankHelper {
    pub sym: String,
    /// When every call site immediately updates `__aun_dyn_bank_<group>` to the same constant
    /// bank ID, fold `ld a, id; ld (dyn_bank), a` directly into the helper (#861).
    pub dyn_bank_store: Option<(u32, u8)>,
    /// True when at least one `#[hot]` function calls this helper (#876, #879).
    pub has_hot_caller: bool,
}

/// #815 / #861: Collects `BankEnter`/`BankExit` sequences that appear >= 2 times under
/// `goal = "size"` in functions outside the switched `bank_group` window and where outlining
/// saves bytes, folding uniform `__aun_dyn_bank_<group>` stores into the helper.
pub(in crate::codegen) fn collect_shared_bank_helpers(
    program: &IrProgram,
    code_origin: u16,
) -> std::collections::HashMap<BankHelperKey, SharedBankHelper> {
    plan_bank_helpers(program, code_origin, |_, _, _, _, _| {})
}

pub(crate) fn plan_bank_helpers(
    program: &IrProgram,
    code_origin: u16,
    mut record: impl FnMut(u32, BlockId, usize, Option<usize>, &str),
) -> HashMap<BankHelperKey, SharedBankHelper> {
    let mut sites = Vec::new();
    let mut out = std::collections::HashMap::new();
    let Some(target) = &program.target else {
        return out;
    };
    if target.bank_groups.is_empty() {
        return out;
    }
    let dyn_bank_gids: std::collections::HashMap<&str, u32> = program
        .globals
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            g.name
                .strip_prefix("__aun_dyn_bank_")
                .map(|grp| (grp, i as u32))
        })
        .collect();

    let mut counts: std::collections::BTreeMap<BankHelperKey, usize> =
        std::collections::BTreeMap::new();
    let mut hot_keys: std::collections::HashSet<BankHelperKey> = std::collections::HashSet::new();
    for func in &program.functions {
        if func.is_test
            || func.blocks.is_empty()
            || program.fn_opt_goal(func.id) != aun_ir::OptGoal::Size
        {
            continue;
        }
        let mut addr_globals: std::collections::HashMap<aun_ir::ValueId, u32> =
            std::collections::HashMap::new();
        let mut const_ints: std::collections::HashMap<aun_ir::ValueId, i64> =
            std::collections::HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { dst, global } => {
                        addr_globals.insert(*dst, *global);
                    }
                    IrInst::ConstInt { dst, val, .. } => {
                        const_ints.insert(*dst, *val);
                    }
                    _ => {}
                }
            }
        }
        for bb in &func.blocks {
            for (idx, inst) in bb.insts.iter().enumerate() {
                let raw = match inst {
                    IrInst::BankEnter {
                        group,
                        banks,
                        needs_di,
                    } => Some((true, group.as_str(), banks.as_slice(), *needs_di)),
                    IrInst::BankExit {
                        group,
                        restore_banks,
                        restore_ei,
                    } => Some((false, group.as_str(), restore_banks.as_slice(), *restore_ei)),
                    _ => None,
                };
                if let Some((is_enter, group, banks, di_or_ei)) = raw {
                    // Never place a helper inside the switched bank_group window.
                    let resident_in_window = target
                        .bank_groups
                        .iter()
                        .find(|g| g.name == group)
                        .is_none_or(|g| code_origin >= g.start && code_origin <= g.end);
                    if !resident_in_window {
                        let site_dyn = dyn_bank_gids.get(group).and_then(|&dgid| {
                            let (offset, next) =
                                bb.insts[(idx + 1)..].iter().enumerate().find(|(_, ni)| {
                                    !matches!(
                                        ni,
                                        IrInst::AddrGlobal { .. } | IrInst::ConstInt { .. }
                                    )
                                })?;
                            if let IrInst::StorePtr {
                                addr,
                                val,
                                ty: aun_ir::IrType::Int(aun_ir::IntType::U8),
                                volatile: false,
                            } = next
                                && addr_globals.get(addr) == Some(&dgid)
                                && let Some(&v) = const_ints.get(val)
                                && (0..=255).contains(&v)
                            {
                                Some(((dgid, v as u8), idx + 1 + offset))
                            } else {
                                None
                            }
                        });
                        let k = BankHelperKey::new(
                            is_enter,
                            group,
                            banks,
                            di_or_ei,
                            site_dyn.map(|(store, _)| store),
                        );
                        if func.cycle_budget.is_none() {
                            sites.push((
                                func.id,
                                bb.id,
                                idx,
                                site_dyn.map(|(_, pos)| pos),
                                k.clone(),
                            ));
                        }
                        if func.is_hot {
                            hot_keys.insert(k.clone());
                        }
                        *counts.entry(k).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    for (key, cnt) in counts {
        let dyn_bank_store = key.dyn_bank_store;
        let dyn_bytes = match dyn_bank_store {
            Some((_, 0)) => 4,
            Some(_) => 5,
            None => 0,
        };
        if cnt >= 2
            && let Some(body_bytes) = bank_helper_body_bytes(program, &key)
            && (cnt - 1) * (body_bytes + dyn_bytes) > 3 * cnt + 1
        {
            let sym = key.symbol_name();
            let has_hot_caller = hot_keys.contains(&key);
            out.insert(
                key,
                SharedBankHelper {
                    sym,
                    dyn_bank_store,
                    has_hot_caller,
                },
            );
        }
    }
    for (fid, bid, idx, store, key) in sites {
        if let Some(helper) = out.get(&key) {
            record(fid, bid, idx, store, &helper.sym);
        }
    }
    out
}

/// Emits shared `__aun_bank_{enter,exit}_*` Resident helpers (#815, #861).
pub(in crate::codegen) fn emit_shared_bank_helpers(
    program: &IrProgram,
    layout: &crate::codegen::RamLayout,
    helpers: &std::collections::HashMap<BankHelperKey, SharedBankHelper>,
    asm: &mut LirEmission,
) -> Result<(), String> {
    if helpers.is_empty() {
        return Ok(());
    }
    let mut sorted: Vec<(&BankHelperKey, &SharedBankHelper)> = helpers.iter().collect();
    sorted.sort_by(|a, b| a.1.sym.cmp(&b.1.sym));
    for (key, helper) in sorted {
        asm.emit_item(crate::lir::LirItem::Blank).unwrap();
        asm.emit_item(crate::lir::LirItem::Label(helper.sym.clone()))
            .unwrap();
        // #861 / #876 / #879: When both `exit` and `exit_ei` are emitted with the same bank switch
        // and `dyn_bank_store`, share the non-`ei` body via `call __aun_bank_exit_...; ei; ret`
        // only under global `OptGoal::Size` when no `#[hot]` function calls `exit_ei` (avoiding
        // +27 T call/ret overhead on hot bank exits).
        if !key.is_enter
            && key.di_or_ei
            && !helper.has_hot_caller
            && program.opt_goal == aun_ir::OptGoal::Size
        {
            let non_ei_key = BankHelperKey {
                di_or_ei: false,
                ..key.clone()
            };
            if let Some(non_ei) = helpers.get(&non_ei_key)
                && non_ei.dyn_bank_store == helper.dyn_bank_store
            {
                emit_inst!(asm, Call, b::symbol(non_ei.sym.clone())).unwrap();
                emit_inst!(asm, Ei).unwrap();
                emit_inst!(asm, Ret).unwrap();
                continue;
            }
        }
        if key.is_enter && key.di_or_ei {
            emit_inst!(asm, Di).unwrap();
        }
        emit_bank_switch(program, &key.group, &key.banks, asm)?;
        if let Some((gid, id)) = helper.dyn_bank_store
            && let Some(&ga) = layout.global_addrs.get(&gid)
        {
            if id == 0 {
                emit_inst!(asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(u16::from(id))).unwrap();
            }
            let mem = crate::codegen::fmt_uchiguri_mem(layout.ram_base, ga);
            emit_inst!(asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
        }
        if !key.is_enter && key.di_or_ei {
            emit_inst!(asm, Ei).unwrap();
        }
        emit_inst!(asm, Ret).unwrap();
    }
    Ok(())
}
