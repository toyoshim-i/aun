use crate::lir::LirEmission;
use crate::analysis::z80_sym;
use aun_ir::*;
use std::collections::HashMap;

pub(super) fn smc_methods(mdef: &MachineDef) -> Vec<String> {
    let mut methods: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for st in &mdef.states {
        for m in st.methods.keys() {
            methods.insert(m.clone());
        }
    }
    methods.into_iter().collect()
}

pub(super) fn smc_uses_table_binder(
    mdef: &MachineDef,
    method_count: usize,
    has_boundaries: bool,
) -> bool {
    mdef.smc && (method_count >= 2 || (has_boundaries && method_count >= 1))
}

pub(super) fn smc_table_label(mdef: &MachineDef, state_id: u8) -> String {
    format!("{}_smc_tbl_s{state_id}", mdef.name)
}

pub(super) fn smc_bind_label(mdef: &MachineDef) -> String {
    format!("__aun_smc_bind_{}", mdef.name)
}

pub(super) fn smc_table_owner_blob(
    program: &IrProgram,
    plan: &crate::overlay::OverlayPlan,
    machine_id: u32,
    state_id: u8,
) -> Option<usize> {
    plan.blobs_for_enter_chain(program, machine_id, None, state_id)
        .last()
        .copied()
}

pub(super) fn smc_target_states(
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

pub(super) fn emit_smc_bind_helper(mdef: &MachineDef, method_count: usize, asm: &mut LirEmission) {
    let bind_lbl = smc_bind_label(mdef);
    emit!(asm, "\n{bind_lbl}:").unwrap();
    emit!(asm, "    ld de, {}_disp_base + 1", mdef.name).unwrap();
    emit!(asm, "    ld b, {method_count}").unwrap();
    emit!(asm, "{bind_lbl}_lp:").unwrap();
    emit!(asm, "    ld a, (hl)").unwrap();
    emit!(asm, "    ld (de), a").unwrap();
    emit!(asm, "    inc hl").unwrap();
    emit!(asm, "    inc de").unwrap();
    emit!(asm, "    ld a, (hl)").unwrap();
    emit!(asm, "    ld (de), a").unwrap();
    emit!(asm, "    inc hl").unwrap();
    emit!(asm, "    inc de").unwrap();
    emit!(asm, "    inc de").unwrap();
    emit!(asm, "    djnz {bind_lbl}_lp").unwrap();
    emit!(asm, "    ret").unwrap();
}

pub(super) fn emit_smc_state_table<F>(
    mdef: &MachineDef,
    state_id: u8,
    methods: &[String],
    resolve_fn: F,
    asm: &mut LirEmission,
) where
    F: Fn(u32) -> String,
{
    let tbl_lbl = smc_table_label(mdef, state_id);
    emit!(asm, "\n{tbl_lbl}:").unwrap();
    let st = &mdef.states[state_id as usize];
    for method in methods {
        let target = st
            .methods
            .get(method)
            .map(|&fid| resolve_fn(fid))
            .unwrap_or_else(|| "__aun_noop_ret".to_string());
        emit!(asm, "    .dw {target}").unwrap();
    }
}

pub(super) fn emit_dispatch_stub<F>(
    program: &IrProgram,
    plan: &crate::overlay::OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    pass1_placeholders: bool,
    mdef: &MachineDef,
    method: &str,
    use_smc: bool,
    resolve_fn: F,
    asm: &mut LirEmission,
) where
    F: Fn(&StateDef) -> Option<u32>,
{
    let vtbl_lbl = format!("{}_vtbl_{method}", mdef.name);
    let disp_lbl = format!("{}_disp_{method}", mdef.name);

    if !use_smc {
        emit!(asm, "\n{vtbl_lbl}:").unwrap();
        for st in &mdef.states {
            let target = resolve_fn(st)
                .map(|fid| {
                    super::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        fid,
                    )
                })
                .unwrap_or_else(|| "__aun_noop_ret".to_string());
            emit!(asm, "    .dw {target}").unwrap();
        }
    }

    emit!(asm, "{disp_lbl}:").unwrap();
    if use_smc {
        // Self-modifying direct JP (10T, 3B) — patched in RAM on every transition
        let init_target = resolve_fn(&mdef.states[mdef.initial_state as usize])
            .map(|fid| {
                super::resolve_fn_target(
                    program,
                    plan,
                    resolved_overlay_syms,
                    pass1_placeholders,
                    fid,
                )
            })
            .unwrap_or_else(|| "__aun_noop_ret".to_string());
        emit!(asm, "    jp {init_target}").unwrap();
    } else {
        // Table-driven dispatch preserving HL = self
        emit!(asm, "    push hl").unwrap();
        if mdef.tag_offset > 0 {
            emit!(asm, "    ld de, 0x{:04X}", mdef.tag_offset).unwrap();
            emit!(asm, "    add hl, de").unwrap();
        }
        emit!(asm, "    ld a, (hl)").unwrap();
        emit!(asm, "    add a, a").unwrap();
        emit!(asm, "    ld e, a").unwrap();
        emit!(asm, "    ld d, 0").unwrap();
        emit!(asm, "    ld hl, {vtbl_lbl}").unwrap();
        emit!(asm, "    add hl, de").unwrap();
        emit!(asm, "    ld e, (hl)").unwrap();
        emit!(asm, "    inc hl").unwrap();
        emit!(asm, "    ld d, (hl)").unwrap();
        emit!(asm, "    pop hl").unwrap();
        emit!(asm, "    push de").unwrap();
        emit!(asm, "    ret").unwrap();
    }
}

pub(super) fn emit_bank_switch(
    program: &IrProgram,
    group: &str,
    banks: &[String],
    asm: &mut LirEmission,
) {
    let Some(target) = &program.target else {
        return;
    };
    let Some(bg) = target.bank_groups.iter().find(|g| g.name == group) else {
        return;
    };
    let mut sorted_target = banks.to_vec();
    sorted_target.sort();
    if let Some((_, ops)) = bg.switches.iter().find(|(combo, _)| {
        let mut s = combo.clone();
        s.sort();
        s == sorted_target
    }) {
        for op in ops {
            emit_port_write_op(op, asm);
        }
    }
}

pub(super) fn emit_port_write_op(op: &PortWriteOp, asm: &mut LirEmission) {
    let expr = op.val_expr.trim();
    if let Some(hex) = expr.strip_prefix("0x").or_else(|| expr.strip_prefix("0X"))
        && let Ok(val) = u8::from_str_radix(hex, 16)
    {
        if val == 0 {
            emit!(asm, "    xor a").unwrap();
        } else {
            emit!(asm, "    ld a, 0x{val:02X}").unwrap();
        }
        emit!(asm, "    out (0x{:02X}), a", op.port).unwrap();
    } else if let Ok(val) = expr.parse::<u8>() {
        if val == 0 {
            emit!(asm, "    xor a").unwrap();
        } else {
            emit!(asm, "    ld a, 0x{val:02X}").unwrap();
        }
        emit!(asm, "    out (0x{:02X}), a", op.port).unwrap();
    } else if let Some((sym, mask)) = expr.split_once('|') {
        emit!(asm, "    ld a, ({})", sym.trim()).unwrap();
        emit!(asm, "    or {}", mask.trim()).unwrap();
        emit!(asm, "    out (0x{:02X}), a", op.port).unwrap();
    } else if let Some((sym, mask)) = expr.split_once('&') {
        emit!(asm, "    ld a, ({})", sym.trim()).unwrap();
        emit!(asm, "    and {}", mask.trim()).unwrap();
        emit!(asm, "    out (0x{:02X}), a", op.port).unwrap();
    } else {
        emit!(asm, "    ld a, ({expr})").unwrap();
        emit!(asm, "    out (0x{:02X}), a", op.port).unwrap();
    }
}

/// Returns `true` when `IndexAddr` on a fixed-length array (`len > 0`) with a non-power-of-two
/// `elem_size` has all valid byte offsets fitting in `u8` (`(len - 1) * elem_size <= 255`).
pub(super) fn is_small_u8_array_mul(len: u16, elem_size: u16) -> bool {
    len > 0
        && (2..=255).contains(&elem_size)
        && !elem_size.is_power_of_two()
        && ((len as u32) - 1) * (elem_size as u32) <= 255
}

/// Multiplies `A` (`0..=255`) by a compile-time constant `k` (`1..=255`) using `src_reg`
/// (which must already hold the same initial value as `A`, e.g., `"l"`, `"b"`, or `"c"`),
/// and stores the zero-extended 16-bit result into `HL` (`H = 0`, `L = A * k`).
///
/// Precondition: `(A as u16) * k <= 255` for all valid runtime inputs.
/// Clobbers `A, F, H, L`; preserves `B, C, D, E, IX, IY`.
pub(super) fn emit_mul_u8_const(k: u16, src_reg: &str, asm: &mut LirEmission) {
    debug_assert!((1..=255).contains(&k));
    debug_assert!(src_reg != "a" && src_reg != "h");
    if k == 1 {
        if src_reg != "l" {
            emit!(asm, "    ld l, a").unwrap();
        }
        emit!(asm, "    ld h, 0").unwrap();
        return;
    }
    let msb = 7 - (k as u8).leading_zeros();
    for bit in (0..msb).rev() {
        emit!(asm, "    add a, a").unwrap();
        if ((k >> bit) & 1) != 0 {
            emit!(asm, "    add a, {src_reg}").unwrap();
        }
    }
    emit!(asm, "    ld l, a").unwrap();
    emit!(asm, "    ld h, 0").unwrap();
}

/// Multiplies `HL` by a compile-time constant `k` in-place (clobbers `DE`).
pub(super) fn emit_mul_hl_const(k: u16, asm: &mut LirEmission) {
    match k {
        0 => emit!(asm, "    ld hl, 0").unwrap(),
        1 => {}
        n if n.is_power_of_two() => {
            for _ in 0..n.trailing_zeros() {
                emit!(asm, "    add hl, hl").unwrap();
            }
        }
        n => {
            // Binary shift-and-add: DE = original HL, start from MSB
            emit!(asm, "    ld d, h").unwrap();
            emit!(asm, "    ld e, l").unwrap();
            let msb = 15 - n.leading_zeros();
            for bit in (0..msb).rev() {
                emit!(asm, "    add hl, hl").unwrap();
                if ((n >> bit) & 1) != 0 {
                    emit!(asm, "    add hl, de").unwrap();
                }
            }
        }
    }
}

pub(super) fn emit_cmp_s16_helper(asm: &mut LirEmission) {
    // Compare signed i16 HL < DE -> Carry = 1 (7 bytes, preserves A).
    // `add hl, hl` moves bit 7 of H into C while leaving P/V intact from `sbc hl, de`.
    emit!(asm, "\n__aun_cmp_s16:").unwrap();
    emit!(asm, "    or a").unwrap();
    emit!(asm, "    sbc hl, de").unwrap();
    emit!(asm, "    add hl, hl").unwrap();
    emit!(asm, "    ret po").unwrap();
    emit!(asm, "    ccf").unwrap();
    emit!(asm, "    ret").unwrap();
}

pub(super) fn ranges_overlap(a_start: u16, a_len: u16, b_start: u16, b_len: u16) -> bool {
    let a0 = a_start as u32;
    let a1 = a0 + a_len as u32;
    let b0 = b_start as u32;
    let b1 = b0 + b_len as u32;
    a0 < b1 && b0 < a1
}

/// Writes one assembly line per entry; entries ending in `:` are labels.
fn emit_lines(asm: &mut LirEmission, lines: &[&str]) {
    for line in lines {
        if line.ends_with(':') {
            emit!(asm, "{line}").unwrap();
        } else {
            emit!(asm, "    {line}").unwrap();
        }
    }
}

/// Emits `__aun_umulsat16` / `__aun_umulsat8`: unsigned saturating multiply, integer or fixed.
/// Entry: `DE` = lhs, `BC` = rhs (zero-extended for 8-bit), `A` = fraction bits (0 for integers).
/// Return: `HL` (16-bit) or `A` (8-bit) = `min((lhs * rhs) >> frac, MAX)`.
/// Clobbers `A, BC, DE, HL, F`. Requires `__aun_mulu16_32`.
pub(super) fn emit_umulsat_helper(asm: &mut LirEmission) {
    emit_lines(asm, &[
        "\n__aun_umulsat16:",
        "call __aun_umulsat_wide",
        "ld a, h",
        "or l",
        "ex de, hl",
        "ret z",
        "ld hl, 0xFFFF",
        "ret",
        "__aun_umulsat8:",
        "call __aun_umulsat_wide",
        "ld a, h",
        "or l",
        "or d",
        "ld a, e",
        "ret z",
        "ld a, 0xFF",
        "ret",
        "__aun_umulsat_wide:",
        "push af",
        "call __aun_mulu16_32",
        "pop af",
        "or a",
        "ret z",
        "ld b, a",
        "__aun_umulsat_shr_lp:",
        "srl h",
        "rr l",
        "rr d",
        "rr e",
        "djnz __aun_umulsat_shr_lp",
        "ret",
    ]);
}

/// Emits `__aun_smulsat16` / `__aun_smulsat8`: signed saturating multiply, integer or fixed.
/// Entry: `DE` = lhs, `BC` = rhs (sign-extended for 8-bit), `A` = fraction bits (0 for integers).
/// Return: `HL` (16-bit) or `A` (8-bit) = `clamp((lhs * rhs) >> frac, MIN, MAX)`.
/// Clobbers `A, BC, DE, HL, F`. Requires `__aun_muls16_32`.
pub(super) fn emit_smulsat_helper(asm: &mut LirEmission) {
    emit_lines(asm, &[
        // In range only if `HL` is the sign extension of `DE`.
        "\n__aun_smulsat16:",
        "call __aun_smulsat_wide",
        "ld a, d",
        "add a, a",
        "sbc a, a",
        "cp h",
        "jr nz, __aun_smulsat16_ovf",
        "cp l",
        "jr nz, __aun_smulsat16_ovf",
        "ex de, hl",
        "ret",
        "__aun_smulsat16_ovf:",
        "bit 7, h",
        "ld hl, 0x7FFF",
        "ret z",
        "inc hl",
        "ret",
        // In range only if `HL` and `D` are the sign extension of `E`.
        "__aun_smulsat8:",
        "call __aun_smulsat_wide",
        "ld a, e",
        "add a, a",
        "sbc a, a",
        "cp d",
        "jr nz, __aun_smulsat8_ovf",
        "cp h",
        "jr nz, __aun_smulsat8_ovf",
        "cp l",
        "jr nz, __aun_smulsat8_ovf",
        "ld a, e",
        "ret",
        "__aun_smulsat8_ovf:",
        "bit 7, h",
        "ld a, 0x7F",
        "ret z",
        "inc a",
        "ret",
        "__aun_smulsat_wide:",
        "push af",
        "call __aun_muls16_32",
        "pop af",
        "or a",
        "ret z",
        "ld b, a",
        "__aun_smulsat_shr_lp:",
        "sra h",
        "rr l",
        "rr d",
        "rr e",
        "djnz __aun_smulsat_shr_lp",
        "ret",
    ]);
}

/// Emits `__aun_umulsat32`: 32x32->32 unsigned saturating multiply.
/// ABI matches `__aun_mul32`: `HLDE` = lhs, stacked rhs (destroyed, caller cleans),
/// result in `HLDE`. Clobbers `A, B, C, F, IY`. Preserves `IX`.
pub(super) fn emit_umulsat32_helper(asm: &mut LirEmission) {
    // MSB-first shift-add: the accumulator only grows, so any carry out of it saturates.
    emit_lines(asm, &[
        "\n__aun_umulsat32:",
        "push hl",
        "push de",
        "ld iy, 0",
        "add iy, sp",
        "ld de, 0",
        "ld h, d",
        "ld l, e",
        "ld b, 32",
        "__aun_umulsat32_lp:",
        "sla e",
        "rl d",
        "rl l",
        "rl h",
        "jr c, __aun_umulsat32_ovf",
        "sla (iy + 6)",
        "rl (iy + 7)",
        "rl (iy + 8)",
        "rl (iy + 9)",
        "jr nc, __aun_umulsat32_sk",
        "push hl",
        "ld l, (iy + 0)",
        "ld h, (iy + 1)",
        "add hl, de",
        "ex de, hl",
        "pop hl",
        "ld a, l",
        "adc a, (iy + 2)",
        "ld l, a",
        "ld a, h",
        "adc a, (iy + 3)",
        "ld h, a",
        "jr c, __aun_umulsat32_ovf",
        "__aun_umulsat32_sk:",
        "djnz __aun_umulsat32_lp",
        "jr __aun_umulsat32_done",
        "__aun_umulsat32_ovf:",
        "ld hl, 0xFFFF",
        "ld d, h",
        "ld e, l",
        "__aun_umulsat32_done:",
        "pop bc",
        "pop bc",
        "ret",
    ]);
}

/// Emits `__aun_smulsat32`: 32x32->32 signed saturating multiply (same ABI as `__aun_mul32`).
/// Multiplies magnitudes with `__aun_umulsat32`, then clamps by the sign of the product.
pub(super) fn emit_smulsat32_helper(asm: &mut LirEmission) {
    emit_lines(asm, &[
        "\n__aun_smulsat32:",
        "ld iy, 0",
        "add iy, sp",
        "ld a, h",
        "xor (iy + 5)",
        "push af",
        // |rhs|, negated in place on the stack.
        "bit 7, (iy + 5)",
        "jr z, __aun_smulsat32_rpos",
        "xor a",
        "sub (iy + 2)",
        "ld (iy + 2), a",
        "ld a, 0",
        "sbc a, (iy + 3)",
        "ld (iy + 3), a",
        "ld a, 0",
        "sbc a, (iy + 4)",
        "ld (iy + 4), a",
        "ld a, 0",
        "sbc a, (iy + 5)",
        "ld (iy + 5), a",
        "__aun_smulsat32_rpos:",
        // |lhs|
        "bit 7, h",
        "call nz, __aun_smulsat32_neg",
        "ld c, (iy + 4)",
        "ld b, (iy + 5)",
        "push bc",
        "ld c, (iy + 2)",
        "ld b, (iy + 3)",
        "push bc",
        "call __aun_umulsat32",
        "pop bc",
        "pop bc",
        "pop af",
        "or a",
        "jp m, __aun_smulsat32_minus",
        "bit 7, h",
        "ret z",
        "ld hl, 0x7FFF",
        "ld de, 0xFFFF",
        "ret",
        "__aun_smulsat32_minus:",
        "bit 7, h",
        "jr z, __aun_smulsat32_neg",
        "ld hl, 0x8000",
        "ld de, 0",
        "ret",
        "__aun_smulsat32_neg:",
        "xor a",
        "sub e",
        "ld e, a",
        "ld a, 0",
        "sbc a, d",
        "ld d, a",
        "ld a, 0",
        "sbc a, l",
        "ld l, a",
        "ld a, 0",
        "sbc a, h",
        "ld h, a",
        "ret",
    ]);
}

/// Emits `__aun_mul32`: 32x32->32 wrapping multiply.
/// Entry: `HLDE` = lhs (`HL` hi16, `DE` lo16), `[sp+2..3]` = rhs_lo, `[sp+4..5]` = rhs_hi.
/// Return: `HLDE` = product (caller cleans stacked rhs). Clobbers `A, B, C, F, IY`. Preserves `IX`.
pub(super) fn emit_mul32_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_mul32:").unwrap();
    emit!(asm, "    push hl").unwrap();
    emit!(asm, "    push de").unwrap();
    emit!(asm, "    ld iy, 0").unwrap();
    emit!(asm, "    add iy, sp").unwrap();
    emit!(asm, "    ld de, 0").unwrap();
    emit!(asm, "    ld h, d").unwrap();
    emit!(asm, "    ld l, e").unwrap();
    emit!(asm, "    ld b, 32").unwrap();
    emit!(asm, "__aun_mul32_lp:").unwrap();
    emit!(asm, "    sla e").unwrap();
    emit!(asm, "    rl d").unwrap();
    emit!(asm, "    rl l").unwrap();
    emit!(asm, "    rl h").unwrap();
    emit!(asm, "    sla (iy + 6)").unwrap();
    emit!(asm, "    rl (iy + 7)").unwrap();
    emit!(asm, "    rl (iy + 8)").unwrap();
    emit!(asm, "    rl (iy + 9)").unwrap();
    emit!(asm, "    jr nc, __aun_mul32_sk").unwrap();
    emit!(asm, "    push hl").unwrap();
    emit!(asm, "    ld l, (iy + 0)").unwrap();
    emit!(asm, "    ld h, (iy + 1)").unwrap();
    emit!(asm, "    add hl, de").unwrap();
    emit!(asm, "    ex de, hl").unwrap();
    emit!(asm, "    pop hl").unwrap();
    emit!(asm, "    ld a, l").unwrap();
    emit!(asm, "    adc a, (iy + 2)").unwrap();
    emit!(asm, "    ld l, a").unwrap();
    emit!(asm, "    ld a, h").unwrap();
    emit!(asm, "    adc a, (iy + 3)").unwrap();
    emit!(asm, "    ld h, a").unwrap();
    emit!(asm, "__aun_mul32_sk:").unwrap();
    emit!(asm, "    djnz __aun_mul32_lp").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_mulu16_32`: unsigned widening 16x16->32 multiply.
/// Entry: `DE` = multiplier (u16), `BC` = multiplicand (u16).
/// Return: `HLDE` = product (`HL` hi16, `DE` lo16). Clobbers `A, B, C, F`. Preserves `IX`.
pub(super) fn emit_mulu16_32_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_mulu16_32:").unwrap();
    emit!(asm, "    ld a, d").unwrap();
    emit!(asm, "    or a").unwrap();
    emit!(asm, "    jr z, __aun_mulu16_32_de8").unwrap();
    emit!(asm, "    ld a, b").unwrap();
    emit!(asm, "    or a").unwrap();
    emit!(asm, "    jr nz, __aun_mulu16_32_16x16").unwrap();
    emit!(asm, "__aun_mulu16_32_8x16:").unwrap();
    emit!(asm, "    ld hl, 0").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    ld b, 8").unwrap();
    emit!(asm, "__aun_mulu16_32_8lp:").unwrap();
    emit!(asm, "    add hl, hl").unwrap();
    emit!(asm, "    rla").unwrap();
    emit!(asm, "    sla c").unwrap();
    emit!(asm, "    jr nc, __aun_mulu16_32_8sk").unwrap();
    emit!(asm, "    add hl, de").unwrap();
    emit!(asm, "    adc a, 0").unwrap();
    emit!(asm, "__aun_mulu16_32_8sk:").unwrap();
    emit!(asm, "    djnz __aun_mulu16_32_8lp").unwrap();
    emit!(asm, "    ex de, hl").unwrap();
    emit!(asm, "    ld l, a").unwrap();
    emit!(asm, "    ld h, 0").unwrap();
    emit!(asm, "    ret").unwrap();
    emit!(asm, "__aun_mulu16_32_de8:").unwrap();
    emit!(asm, "    ld d, b").unwrap();
    emit!(asm, "    ld b, e").unwrap();
    emit!(asm, "    ld e, c").unwrap();
    emit!(asm, "    ld c, b").unwrap();
    emit!(asm, "    jr __aun_mulu16_32_8x16").unwrap();
    emit!(asm, "__aun_mulu16_32_16x16:").unwrap();
    emit!(asm, "    ld hl, 0").unwrap();
    emit!(asm, "    ld a, 16").unwrap();
    emit!(asm, "__aun_mulu16_32_lp:").unwrap();
    emit!(asm, "    add hl, hl").unwrap();
    emit!(asm, "    rl e").unwrap();
    emit!(asm, "    rl d").unwrap();
    emit!(asm, "    jr nc, __aun_mulu16_32_sk").unwrap();
    emit!(asm, "    add hl, bc").unwrap();
    emit!(asm, "    jr nc, __aun_mulu16_32_sk").unwrap();
    emit!(asm, "    inc de").unwrap();
    emit!(asm, "__aun_mulu16_32_sk:").unwrap();
    emit!(asm, "    dec a").unwrap();
    emit!(asm, "    jr nz, __aun_mulu16_32_lp").unwrap();
    emit!(asm, "    ex de, hl").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_muls16_32`: signed widening 16x16->32 multiply.
/// Entry: `DE` = lhs (i16), `BC` = rhs (i16).
/// Return: `HLDE` = product (`HL` hi16, `DE` lo16). Clobbers `A, B, C, F`. Preserves `IX`.
pub(super) fn emit_muls16_32_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_muls16_32:").unwrap();
    emit!(asm, "    ld a, d").unwrap();
    emit!(asm, "    xor b").unwrap();
    emit!(asm, "    push af").unwrap();
    emit!(asm, "    bit 7, d").unwrap();
    emit!(asm, "    jr z, __aun_muls16_32_pos1").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    sub e").unwrap();
    emit!(asm, "    ld e, a").unwrap();
    emit!(asm, "    sbc a, a").unwrap();
    emit!(asm, "    sub d").unwrap();
    emit!(asm, "    ld d, a").unwrap();
    emit!(asm, "__aun_muls16_32_pos1:").unwrap();
    emit!(asm, "    bit 7, b").unwrap();
    emit!(asm, "    jr z, __aun_muls16_32_pos2").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    sub c").unwrap();
    emit!(asm, "    ld c, a").unwrap();
    emit!(asm, "    sbc a, a").unwrap();
    emit!(asm, "    sub b").unwrap();
    emit!(asm, "    ld b, a").unwrap();
    emit!(asm, "__aun_muls16_32_pos2:").unwrap();
    emit!(asm, "    call __aun_mulu16_32").unwrap();
    emit!(asm, "    pop af").unwrap();
    emit!(asm, "    rla").unwrap();
    emit!(asm, "    ret nc").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    sub e").unwrap();
    emit!(asm, "    ld e, a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, d").unwrap();
    emit!(asm, "    ld d, a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, l").unwrap();
    emit!(asm, "    ld l, a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, h").unwrap();
    emit!(asm, "    ld h, a").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_mulfix_u16` / `__aun_mulfix_s16`: bits 0..23 of a 16x16 product, which is
/// all that fixed-point multiplication with up to 8 fraction bits needs.
/// Entry: `HL` = lhs, `DE` = rhs.
/// Return: `HL` = bits 8..23 (exact Q8.8 result), `E` = bits 0..7.
/// Clobbers `A, B, C, D, F`. Preserves `IX`, `IY`.
///
/// The signed entry multiplies magnitudes, so small negative operands stay as cheap as
/// positive ones, and negates the 24-bit result, which keeps two's complement truncation
/// (rounding toward minus infinity). Fast paths handle 8x8 (`|a|, |b| < 1.0`), 8x16,
/// zero, raw 1, and 1.0 (`0x0100`); the 8-bit fraction loop is unrolled so `B` stays live
/// without saving `BC`, and the integer loop exits as soon as `srl a` clears `A`.
pub(super) fn emit_mulfix16_helper(asm: &mut LirEmission) {
    asm.emit_text(
        "
__aun_mulfix_s16:
    ld a, h
    or d
    jp p, __aun_mulfix_u16
    ld a, h
    xor d
    push af
    bit 7, h
    jr z, __aun_mulfix_s16_a
    xor a
    sub l
    ld l, a
    sbc a, a
    sub h
    ld h, a
__aun_mulfix_s16_a:
    bit 7, d
    jr z, __aun_mulfix_s16_b
    xor a
    sub e
    ld e, a
    sbc a, a
    sub d
    ld d, a
__aun_mulfix_s16_b:
    call __aun_mulfix_u16
    pop af
    rla
    ret nc
    xor a
    sub e
    ld e, a
    ld a, 0
    sbc a, l
    ld l, a
    ld a, 0
    sbc a, h
    ld h, a
    ret
__aun_mulfix_u16:
    ld a, h
    or d
    jp z, __aun_mulfix_8x8
    ld a, h
    or a
    jr z, __aun_mulfix_hl8
    ld a, d
    or a
    jr z, __aun_mulfix_de8
    ld a, e
    or a
    jr z, __aun_mulfix_swap
    ld a, l
    or a
    jr z, __aun_mulfix_int_only
    ld a, d
    cp h
    jr nc, __aun_mulfix_16x16
__aun_mulfix_swap:
    ex de, hl
    ld a, l
    or a
    jr z, __aun_mulfix_int_only
__aun_mulfix_16x16:
    ld b, h
    ld a, l
    ld hl, 0
    jr __aun_mulfix_u8x16
__aun_mulfix_int_only:
    ld a, h
    dec a
    jr z, __aun_mulfix_mul100
    inc a
    ld c, 0
    ld hl, 0
    jp __aun_mulfix_ilp
__aun_mulfix_mul100:
    ex de, hl
    ld e, 0
    ret
__aun_mulfix_raw1:
    ld l, d
    ret
__aun_mulfix_zero:
    ld e, a
    ret
__aun_mulfix_zero_hl:
    ld l, a
    ret
__aun_mulfix_de8:
    ex de, hl
__aun_mulfix_hl8:
    ld a, l
    or a
    jr z, __aun_mulfix_zero
    dec a
    jr z, __aun_mulfix_raw1
    inc a
    inc e
    dec e
    jr nz, __aun_mulfix_hl8_go
    ld b, a
    ld a, d
    dec a
    ret z
    ld a, b
__aun_mulfix_hl8_go:
    ld b, 0
    ld l, b
__aun_mulfix_u8x16:
    rra
    jr nc, __aun_mulfix_f0
    add hl, de
__aun_mulfix_f0:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f1
    add hl, de
__aun_mulfix_f1:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f2
    add hl, de
__aun_mulfix_f2:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f3
    add hl, de
__aun_mulfix_f3:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f4
    add hl, de
__aun_mulfix_f4:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f5
    add hl, de
__aun_mulfix_f5:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f6
    add hl, de
__aun_mulfix_f6:
    rr h
    rr l
    rra
    jr nc, __aun_mulfix_f7
    add hl, de
__aun_mulfix_f7:
    rr h
    rr l
    rra
    ld c, a
    ld a, b
    or a
    jr nz, __aun_mulfix_ilp
    ld e, c
    ret
__aun_mulfix_ilp:
    srl a
    jr nc, __aun_mulfix_isk
    add hl, de
__aun_mulfix_isk:
    jr z, __aun_mulfix_done
    sla e
    rl d
    jr __aun_mulfix_ilp
__aun_mulfix_done:
    ld e, c
    ret
__aun_mulfix_8x8:
    ld a, l
    or a
    jr z, __aun_mulfix_zero
    ld a, e
    or a
    jr z, __aun_mulfix_zero_hl
    xor a
    rr l
    jr nc, __aun_mulfix_8x8_0
    add a, e
__aun_mulfix_8x8_0:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_1
    add a, e
__aun_mulfix_8x8_1:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_2
    add a, e
__aun_mulfix_8x8_2:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_3
    add a, e
__aun_mulfix_8x8_3:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_4
    add a, e
__aun_mulfix_8x8_4:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_5
    add a, e
__aun_mulfix_8x8_5:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_6
    add a, e
__aun_mulfix_8x8_6:
    rra
    rr l
    jr nc, __aun_mulfix_8x8_7
    add a, e
__aun_mulfix_8x8_7:
    rra
    rr l
    ld e, l
    ld l, a
    ret
",
    );
}

/// Emits `__aun_udiv32` and `__aun_urem32`: unsigned 32-bit div/rem.
/// Unsigned 32-bit shift-and-subtract division.
/// Entry: `HLDE` = dividend, `[sp+2..5]` = divisor (le).
/// Return: `HLDE` = quotient (`__aun_udiv32` / `__aun_udivrem32`) or remainder (`__aun_urem32`).
/// For `__aun_udivrem32`, `[sp+2..5]` (the stacked divisor frame) is overwritten with remainder.
/// Clobbers `A, B, C, F, IY`. Preserves `IX`.
pub(super) fn emit_udiv32_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_udiv32:").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    jr __aun_udivmod32").unwrap();
    emit!(asm, "__aun_urem32:").unwrap();
    emit!(asm, "    ld a, 1").unwrap();
    emit!(asm, "    jr __aun_udivmod32").unwrap();
    emit!(asm, "__aun_udivrem32:").unwrap();
    emit!(asm, "    ld a, 2").unwrap();
    emit!(asm, "__aun_udivmod32:").unwrap();
    emit!(asm, "    ld bc, 0").unwrap();
    emit!(asm, "    push bc").unwrap();
    emit!(asm, "    push bc").unwrap();
    emit!(asm, "    ld iy, 0").unwrap();
    emit!(asm, "    add iy, sp").unwrap();
    emit!(asm, "    ld c, a").unwrap();
    emit!(asm, "    ld b, 32").unwrap();
    emit!(asm, "__aun_udiv32_lp:").unwrap();
    emit!(asm, "    sla e").unwrap();
    emit!(asm, "    rl d").unwrap();
    emit!(asm, "    rl l").unwrap();
    emit!(asm, "    rl h").unwrap();
    emit!(asm, "    rl (iy + 0)").unwrap();
    emit!(asm, "    rl (iy + 1)").unwrap();
    emit!(asm, "    rl (iy + 2)").unwrap();
    emit!(asm, "    rl (iy + 3)").unwrap();
    emit!(asm, "    jr c, __aun_udiv32_do_sub").unwrap();
    emit!(asm, "    ld a, (iy + 3)").unwrap();
    emit!(asm, "    cp (iy + 9)").unwrap();
    emit!(asm, "    jr c, __aun_udiv32_no_sub").unwrap();
    emit!(asm, "    jr nz, __aun_udiv32_do_sub").unwrap();
    emit!(asm, "    ld a, (iy + 2)").unwrap();
    emit!(asm, "    cp (iy + 8)").unwrap();
    emit!(asm, "    jr c, __aun_udiv32_no_sub").unwrap();
    emit!(asm, "    jr nz, __aun_udiv32_do_sub").unwrap();
    emit!(asm, "    ld a, (iy + 1)").unwrap();
    emit!(asm, "    cp (iy + 7)").unwrap();
    emit!(asm, "    jr c, __aun_udiv32_no_sub").unwrap();
    emit!(asm, "    jr nz, __aun_udiv32_do_sub").unwrap();
    emit!(asm, "    ld a, (iy + 0)").unwrap();
    emit!(asm, "    cp (iy + 6)").unwrap();
    emit!(asm, "    jr c, __aun_udiv32_no_sub").unwrap();
    emit!(asm, "__aun_udiv32_do_sub:").unwrap();
    emit!(asm, "    ld a, (iy + 0)").unwrap();
    emit!(asm, "    sub (iy + 6)").unwrap();
    emit!(asm, "    ld (iy + 0), a").unwrap();
    emit!(asm, "    ld a, (iy + 1)").unwrap();
    emit!(asm, "    sbc a, (iy + 7)").unwrap();
    emit!(asm, "    ld (iy + 1), a").unwrap();
    emit!(asm, "    ld a, (iy + 2)").unwrap();
    emit!(asm, "    sbc a, (iy + 8)").unwrap();
    emit!(asm, "    ld (iy + 2), a").unwrap();
    emit!(asm, "    ld a, (iy + 3)").unwrap();
    emit!(asm, "    sbc a, (iy + 9)").unwrap();
    emit!(asm, "    ld (iy + 3), a").unwrap();
    emit!(asm, "    inc e").unwrap();
    emit!(asm, "__aun_udiv32_no_sub:").unwrap();
    emit!(asm, "    djnz __aun_udiv32_lp").unwrap();
    emit!(asm, "    bit 0, c").unwrap();
    emit!(asm, "    jr nz, __aun_udiv32_want_rem").unwrap();
    emit!(asm, "    bit 1, c").unwrap();
    emit!(asm, "    jr z, __aun_udiv32_done").unwrap();
    emit!(asm, "    ld a, (iy + 0)").unwrap();
    emit!(asm, "    ld (iy + 6), a").unwrap();
    emit!(asm, "    ld a, (iy + 1)").unwrap();
    emit!(asm, "    ld (iy + 7), a").unwrap();
    emit!(asm, "    ld a, (iy + 2)").unwrap();
    emit!(asm, "    ld (iy + 8), a").unwrap();
    emit!(asm, "    ld a, (iy + 3)").unwrap();
    emit!(asm, "    ld (iy + 9), a").unwrap();
    emit!(asm, "    jr __aun_udiv32_done").unwrap();
    emit!(asm, "__aun_udiv32_want_rem:").unwrap();
    emit!(asm, "    ld e, (iy + 0)").unwrap();
    emit!(asm, "    ld d, (iy + 1)").unwrap();
    emit!(asm, "    ld l, (iy + 2)").unwrap();
    emit!(asm, "    ld h, (iy + 3)").unwrap();
    emit!(asm, "__aun_udiv32_done:").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_sdiv32` and `__aun_srem32` wrapping `__aun_udiv32`/`__aun_urem32`.
/// Truncates toward zero; remainder carries dividend sign.
pub(super) fn emit_sdiv32_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_sdiv32:").unwrap();
    emit!(asm, "    ld c, 0").unwrap();
    emit!(asm, "    jr __aun_sdivmod32").unwrap();
    emit!(asm, "__aun_srem32:").unwrap();
    emit!(asm, "    ld c, 1").unwrap();
    emit!(asm, "__aun_sdivmod32:").unwrap();
    emit!(asm, "    ld iy, 0").unwrap();
    emit!(asm, "    add iy, sp").unwrap();
    emit!(asm, "    bit 7, h").unwrap();
    emit!(asm, "    jr z, __aun_sdiv_lhs_ok").unwrap();
    emit!(asm, "    set 1, c").unwrap();
    emit!(asm, "    set 2, c").unwrap();
    emit!(asm, "    call __aun_neg_hlde").unwrap();
    emit!(asm, "__aun_sdiv_lhs_ok:").unwrap();
    emit!(asm, "    ld a, (iy + 5)").unwrap();
    emit!(asm, "    bit 7, a").unwrap();
    emit!(asm, "    jr z, __aun_sdiv_rhs_ok").unwrap();
    emit!(asm, "    ld a, c").unwrap();
    emit!(asm, "    xor 4").unwrap();
    emit!(asm, "    ld c, a").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    sub (iy + 2)").unwrap();
    emit!(asm, "    ld (iy + 2), a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, (iy + 3)").unwrap();
    emit!(asm, "    ld (iy + 3), a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, (iy + 4)").unwrap();
    emit!(asm, "    ld (iy + 4), a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, (iy + 5)").unwrap();
    emit!(asm, "    ld (iy + 5), a").unwrap();
    emit!(asm, "__aun_sdiv_rhs_ok:").unwrap();
    emit!(asm, "    push bc").unwrap();
    emit!(asm, "    ld a, c").unwrap();
    emit!(asm, "    ld c, (iy + 4)").unwrap();
    emit!(asm, "    ld b, (iy + 5)").unwrap();
    emit!(asm, "    push bc").unwrap();
    emit!(asm, "    ld c, (iy + 2)").unwrap();
    emit!(asm, "    ld b, (iy + 3)").unwrap();
    emit!(asm, "    push bc").unwrap();
    emit!(asm, "    bit 0, a").unwrap();
    emit!(asm, "    jr nz, __aun_sdiv_call_rem").unwrap();
    emit!(asm, "    call __aun_udiv32").unwrap();
    emit!(asm, "    jr __aun_sdiv_after_call").unwrap();
    emit!(asm, "__aun_sdiv_call_rem:").unwrap();
    emit!(asm, "    call __aun_urem32").unwrap();
    emit!(asm, "__aun_sdiv_after_call:").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    bit 0, c").unwrap();
    emit!(asm, "    jr nz, __aun_sdiv_chk_rem").unwrap();
    emit!(asm, "    bit 2, c").unwrap();
    emit!(asm, "    ret z").unwrap();
    emit!(asm, "    jr __aun_neg_hlde").unwrap();
    emit!(asm, "__aun_sdiv_chk_rem:").unwrap();
    emit!(asm, "    bit 1, c").unwrap();
    emit!(asm, "    ret z").unwrap();
    emit!(asm, "__aun_neg_hlde:").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    sub e").unwrap();
    emit!(asm, "    ld e, a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, d").unwrap();
    emit!(asm, "    ld d, a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, l").unwrap();
    emit!(asm, "    ld l, a").unwrap();
    emit!(asm, "    ld a, 0").unwrap();
    emit!(asm, "    sbc a, h").unwrap();
    emit!(asm, "    ld h, a").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_udiv16` and `__aun_urem16`: unsigned 16-bit div/rem.
/// Entry: `HL` = dividend, `DE` = divisor.
/// Return: `HL` = quotient (`__aun_udiv16`) or remainder (`__aun_urem16`).
/// Clobbers `A, B, C, D, E, H, L, F`. Preserves `IX, IY`.
pub(super) fn emit_udiv16_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_udiv16:").unwrap();
    emit!(asm, "    call __aun_udivmod16").unwrap();
    emit!(asm, "    ld h, b").unwrap();
    emit!(asm, "    ld l, c").unwrap();
    emit!(asm, "    ret").unwrap();
    emit!(asm, "__aun_urem16:").unwrap();
    emit!(asm, "__aun_udivmod16:").unwrap();
    emit!(asm, "    ld b, h").unwrap();
    emit!(asm, "    ld c, l").unwrap();
    emit!(asm, "    ld hl, 0").unwrap();
    emit!(asm, "    ld a, 16").unwrap();
    emit!(asm, "__aun_udiv16_lp:").unwrap();
    emit!(asm, "    sla c").unwrap();
    emit!(asm, "    rl b").unwrap();
    emit!(asm, "    adc hl, hl").unwrap();
    emit!(asm, "    or a").unwrap();
    emit!(asm, "    sbc hl, de").unwrap();
    emit!(asm, "    jr nc, __aun_udiv16_set").unwrap();
    emit!(asm, "    add hl, de").unwrap();
    emit!(asm, "    jr __aun_udiv16_next").unwrap();
    emit!(asm, "__aun_udiv16_set:").unwrap();
    emit!(asm, "    inc c").unwrap();
    emit!(asm, "__aun_udiv16_next:").unwrap();
    emit!(asm, "    dec a").unwrap();
    emit!(asm, "    jr nz, __aun_udiv16_lp").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_sdiv16` and `__aun_srem16` wrapping `__aun_udivmod16`.
/// Entry: `HL` = dividend, `DE` = divisor.
/// Return: `HL` = signed quotient (`__aun_sdiv16`) or remainder (`__aun_srem16`, dividend sign).
/// Clobbers `A, B, C, D, E, H, L, F`. Preserves `IX, IY`.
pub(super) fn emit_sdiv16_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_sdiv16:").unwrap();
    emit!(asm, "    ld a, h").unwrap();
    emit!(asm, "    xor d").unwrap();
    emit!(asm, "    push af").unwrap();
    emit!(asm, "    call __aun_sdivmod16_abs").unwrap();
    emit!(asm, "    ld h, b").unwrap();
    emit!(asm, "    ld l, c").unwrap();
    emit!(asm, "    pop af").unwrap();
    emit!(asm, "    bit 7, a").unwrap();
    emit!(asm, "    ret z").unwrap();
    emit!(asm, "    jr __aun_neg_hl").unwrap();
    emit!(asm, "__aun_srem16:").unwrap();
    emit!(asm, "    ld a, h").unwrap();
    emit!(asm, "    push af").unwrap();
    emit!(asm, "    call __aun_sdivmod16_abs").unwrap();
    emit!(asm, "    pop af").unwrap();
    emit!(asm, "    bit 7, a").unwrap();
    emit!(asm, "    ret z").unwrap();
    emit!(asm, "    jr __aun_neg_hl").unwrap();
    emit!(asm, "__aun_sdivmod16_abs:").unwrap();
    emit!(asm, "    bit 7, h").unwrap();
    emit!(asm, "    jr z, __aun_sdiv16_lhs_ok").unwrap();
    emit!(asm, "    call __aun_neg_hl").unwrap();
    emit!(asm, "__aun_sdiv16_lhs_ok:").unwrap();
    emit!(asm, "    bit 7, d").unwrap();
    emit!(asm, "    jr z, __aun_sdiv16_rhs_ok").unwrap();
    emit!(asm, "    ex de, hl").unwrap();
    emit!(asm, "    call __aun_neg_hl").unwrap();
    emit!(asm, "    ex de, hl").unwrap();
    emit!(asm, "__aun_sdiv16_rhs_ok:").unwrap();
    emit!(asm, "    jp __aun_udivmod16").unwrap();
    emit!(asm, "__aun_neg_hl:").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    sub l").unwrap();
    emit!(asm, "    ld l, a").unwrap();
    emit!(asm, "    sbc a, a").unwrap();
    emit!(asm, "    sub h").unwrap();
    emit!(asm, "    ld h, a").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_udiv8` and `__aun_urem8`: unsigned 8-bit div/rem.
/// Entry: `A` = dividend, `E` = divisor.
/// Return: `A` = quotient (`__aun_udiv8`) or remainder (`__aun_urem8`).
/// Clobbers `A, B, D, E, F`. Preserves `BC`'s `C` (clobbers `B`), `HL, IX, IY`.
pub(super) fn emit_udiv8_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_udiv8:").unwrap();
    emit!(asm, "    call __aun_udivmod8").unwrap();
    emit!(asm, "    ld a, d").unwrap();
    emit!(asm, "    ret").unwrap();
    emit!(asm, "__aun_urem8:").unwrap();
    emit!(asm, "__aun_udivmod8:").unwrap();
    emit!(asm, "    ld d, a").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    ld b, 8").unwrap();
    emit!(asm, "__aun_udiv8_lp:").unwrap();
    emit!(asm, "    sla d").unwrap();
    emit!(asm, "    rla").unwrap();
    emit!(asm, "    cp e").unwrap();
    emit!(asm, "    jr c, __aun_udiv8_next").unwrap();
    emit!(asm, "    sub e").unwrap();
    emit!(asm, "    inc d").unwrap();
    emit!(asm, "__aun_udiv8_next:").unwrap();
    emit!(asm, "    djnz __aun_udiv8_lp").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_sdiv8` and `__aun_srem8` wrapping `__aun_udivmod8`.
/// Entry: `A` = dividend, `E` = divisor.
/// Return: `A` = signed quotient (`__aun_sdiv8`) or remainder (`__aun_srem8`, dividend sign).
/// Clobbers `A, B, C, D, E, F`. Preserves `HL, IX, IY`.
pub(super) fn emit_sdiv8_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_sdiv8:").unwrap();
    emit!(asm, "    ld c, a").unwrap();
    emit!(asm, "    xor e").unwrap();
    emit!(asm, "    push af").unwrap();
    emit!(asm, "    ld a, c").unwrap();
    emit!(asm, "    call __aun_sdivmod8_abs").unwrap();
    emit!(asm, "    ld a, d").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    bit 7, b").unwrap();
    emit!(asm, "    ret z").unwrap();
    emit!(asm, "    neg").unwrap();
    emit!(asm, "    ret").unwrap();
    emit!(asm, "__aun_srem8:").unwrap();
    emit!(asm, "    push af").unwrap();
    emit!(asm, "    call __aun_sdivmod8_abs").unwrap();
    emit!(asm, "    pop bc").unwrap();
    emit!(asm, "    bit 7, b").unwrap();
    emit!(asm, "    ret z").unwrap();
    emit!(asm, "    neg").unwrap();
    emit!(asm, "    ret").unwrap();
    emit!(asm, "__aun_sdivmod8_abs:").unwrap();
    emit!(asm, "    bit 7, a").unwrap();
    emit!(asm, "    jr z, __aun_sdiv8_lhs_ok").unwrap();
    emit!(asm, "    neg").unwrap();
    emit!(asm, "__aun_sdiv8_lhs_ok:").unwrap();
    emit!(asm, "    bit 7, e").unwrap();
    emit!(asm, "    jr z, __aun_sdiv8_rhs_ok").unwrap();
    emit!(asm, "    ld c, a").unwrap();
    emit!(asm, "    ld a, e").unwrap();
    emit!(asm, "    neg").unwrap();
    emit!(asm, "    ld e, a").unwrap();
    emit!(asm, "    ld a, c").unwrap();
    emit!(asm, "__aun_sdiv8_rhs_ok:").unwrap();
    emit!(asm, "    jp __aun_udivmod8").unwrap();
}

/// Emits `__aun_mul8`: unsigned/wrapping 8x8->8 multiply.
/// Entry: `A` = lhs, `E` = rhs.
/// Return: `A` = low 8 bits of product. Clobbers `B, D, E, F`. Preserves `C, HL, IX, IY`.
pub(super) fn emit_mul8_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_mul8:").unwrap();
    emit!(asm, "    ld d, a").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    ld b, 8").unwrap();
    emit!(asm, "__aun_mul8_lp:").unwrap();
    emit!(asm, "    srl d").unwrap();
    emit!(asm, "    jr nc, __aun_mul8_skip").unwrap();
    emit!(asm, "    add a, e").unwrap();
    emit!(asm, "__aun_mul8_skip:").unwrap();
    emit!(asm, "    sla e").unwrap();
    emit!(asm, "    djnz __aun_mul8_lp").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Emits `__aun_udivrem32_8`: register-only unsigned `u32 / u8` div/rem (`divisor` in `1..=255`).
/// Entry: `HLDE` = 32-bit unsigned dividend, `C` = non-zero 8-bit unsigned divisor.
/// Return: `HLDE` = 32-bit quotient, `A` = 8-bit remainder.
/// Clobbers `B, F`. Preserves `C, IX, IY` (0 stack, 0 RAM, 0 `IY`).
pub(super) fn emit_udiv32_8_helper(asm: &mut LirEmission) {
    emit!(asm, "\n__aun_udivrem32_8:").unwrap();
    emit!(asm, "    xor a").unwrap();
    emit!(asm, "    ld b, 32").unwrap();
    emit!(asm, "__aun_udivrem32_8_lp:").unwrap();
    emit!(asm, "    sla e").unwrap();
    emit!(asm, "    rl d").unwrap();
    emit!(asm, "    rl l").unwrap();
    emit!(asm, "    rl h").unwrap();
    emit!(asm, "    rla").unwrap();
    emit!(asm, "    jr c, __aun_udivrem32_8_sub").unwrap();
    emit!(asm, "    cp c").unwrap();
    emit!(asm, "    jr c, __aun_udivrem32_8_next").unwrap();
    emit!(asm, "__aun_udivrem32_8_sub:").unwrap();
    emit!(asm, "    sub c").unwrap();
    emit!(asm, "    inc e").unwrap();
    emit!(asm, "__aun_udivrem32_8_next:").unwrap();
    emit!(asm, "    djnz __aun_udivrem32_8_lp").unwrap();
    emit!(asm, "    ret").unwrap();
}

/// Returns `true` if `state_id` owns any mutable non-ROM `#[zero_on_enter]` buffer.
pub(super) fn has_zero_state_buffers(program: &IrProgram, machine_id: u32, state_id: u8) -> bool {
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
pub(super) fn emit_zero_state_buffers(
    asm: &mut LirEmission,
    program: &IrProgram,
    layout: &crate::uchiguri::RamLayout,
    machine_id: u32,
    enter_states: &[u8],
) -> bool {
    let mut emitted = false;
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
                super::fmt_uchiguri_imm(layout.ram_base, entry.addr),
                super::fmt_uchiguri_imm(layout.ram_base, entry.addr.wrapping_add(1)),
            )
        } else {
            (
                format!("0x{:04X}", entry.addr),
                format!("0x{:04X}", entry.addr.wrapping_add(1)),
            )
        };
        match entry.size {
            1 => {
                emit!(asm, "    xor a").unwrap();
                emit!(asm, "    ld ({addr_expr}), a").unwrap();
            }
            2 => {
                emit!(asm, "    ld hl, 0").unwrap();
                emit!(asm, "    ld ({addr_expr}), hl").unwrap();
            }
            n => {
                emit!(asm, "    ld hl, {addr_expr}").unwrap();
                emit!(asm, "    ld (hl), 0").unwrap();
                emit!(asm, "    ld de, {addr_next}").unwrap();
                emit!(asm, "    ld bc, {}", n - 1).unwrap();
                emit!(asm, "    ldir").unwrap();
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
pub(super) fn emit_swap_tables_and_trampolines(
    program: &IrProgram,
    layout: &crate::uchiguri::RamLayout,
    opts: &crate::CompileOptions,
    plan: &crate::overlay::OverlayPlan,
    resolved_overlay_syms: &HashMap<String, u16>,
    resolved_blob_spans: &[(u16, u16)],
    pass1_placeholders: bool,
    trampolines: &std::collections::BTreeSet<super::TrampolineKey>,
    panic_stub: &mut bool,
    asm: &mut LirEmission,
) {
    let swap_fn_sym: Option<String> = program
        .target
        .as_ref()
        .and_then(|t| t.on_swap_fn.as_ref())
        .map(|n| z80_sym(n));

    // 1. Emit per-(machine, target_leaf) ROM LoadOp tables
    if swap_fn_sym.is_some() {
        let mut emitted_tables: std::collections::BTreeSet<(u32, u8)> =
            std::collections::BTreeSet::new();
        for key in trampolines {
            if !emitted_tables.insert((key.machine_id, key.to_state)) {
                continue;
            }
            let all_blobs = plan.blobs_for_enter_chain(program, key.machine_id, None, key.to_state);
            if all_blobs.is_empty() {
                continue;
            }
            emit!(asm, "\n__aun_swap_m{}_t{}:", key.machine_id, key.to_state).unwrap();
            for &bi in &all_blobs {
                let spec = &plan.blobs[bi];
                let (dst, size) = resolved_blob_spans.get(bi).copied().unwrap_or((0, 0));
                emit!(asm, "    .db 0x{:02X}, 0x{:02X}", spec.blob_id, spec.space_id).unwrap();
                emit!(asm, "    .dw 0x{dst:04X}, 0x{size:04X}").unwrap();
            }
        }
    }

    let emit_swap_slice = |asm: &mut LirEmission, mid: u32, to_state: u8, lca: Option<u8>| {
        let enter_blobs = plan.blobs_for_enter_chain(program, mid, lca, to_state);
        if enter_blobs.is_empty() {
            return;
        }
        if let Some(ref ssym) = swap_fn_sym {
            let all_blobs = plan.blobs_for_enter_chain(program, mid, None, to_state);
            let skip = all_blobs.len().saturating_sub(enter_blobs.len());
            let count = enter_blobs.len();
            let tbl_lbl = format!("__aun_swap_m{mid}_t{to_state}");
            if skip == 0 {
                emit!(asm, "    ld de, {tbl_lbl}").unwrap();
            } else {
                emit!(asm, "    ld de, {tbl_lbl} + {}", skip * 6).unwrap();
            }
            emit!(asm, "    ld hl, {count}").unwrap();
            emit!(asm, "    call {ssym}").unwrap();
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
                        emit!(asm, "    ld a, {arg_val}").unwrap();
                        emit!(asm, "    call {load_fn}").unwrap();
                    }
                }
            }
        }
    };

    let emit_copy_tag_smc = |asm: &mut LirEmission, mdef: &MachineDef, key: super::TrampolineKey| {
        if key.copy_end > key.copy_start
            && let Some(stage_base) = layout.machine_stage_addr
        {
            let copy_len = key.copy_end - key.copy_start;
            let src_addr = stage_base.wrapping_add(key.copy_start);
            let dst_off = mdef.payload_offset.wrapping_add(key.copy_start);
            emit!(asm, "    pop hl").unwrap();
            emit!(asm, "    push hl").unwrap();
            if dst_off > 0 {
                emit!(asm, "    ld de, 0x{dst_off:04X}").unwrap();
                emit!(asm, "    add hl, de").unwrap();
            }
            emit!(asm, "    ex de, hl").unwrap();
            emit!(
                asm,
                "    ld hl, {}",
                super::fmt_uchiguri_imm(layout.ram_base, src_addr)
            )
            .unwrap();
            if copy_len == 1 {
                emit!(asm, "    ld a, (hl)").unwrap();
                emit!(asm, "    ld (de), a").unwrap();
            } else {
                emit!(asm, "    ld bc, {copy_len}").unwrap();
                emit!(asm, "    ldir").unwrap();
            }
        }

        emit!(asm, "    pop hl").unwrap();
        emit!(asm, "    push hl").unwrap();
        if mdef.tag_offset > 0 {
            emit!(asm, "    ld de, 0x{:04X}", mdef.tag_offset).unwrap();
            emit!(asm, "    add hl, de").unwrap();
        }
        emit!(asm, "    ld (hl), {}", key.to_state).unwrap();
        emit!(asm, "    inc hl").unwrap();
        emit!(asm, "    ld (hl), 0").unwrap();

        if mdef.smc {
            let methods = smc_methods(mdef);
            let has_boundaries = plan.machine_has_boundaries[key.machine_id as usize];
            if smc_uses_table_binder(mdef, methods.len(), has_boundaries) {
                let tbl_sym = smc_table_label(mdef, key.to_state);
                let tbl_ref =
                    if smc_table_owner_blob(program, plan, key.machine_id, key.to_state).is_some() {
                        if pass1_placeholders {
                            "0xBEEF".to_string()
                        } else if let Some(&addr) = resolved_overlay_syms.get(&tbl_sym) {
                            format!("0x{addr:04X}")
                        } else {
                            tbl_sym
                        }
                    } else {
                        tbl_sym
                    };
                emit!(asm, "    ld hl, {tbl_ref}").unwrap();
                emit!(asm, "    call {}", smc_bind_label(mdef)).unwrap();
            } else {
                for method in methods {
                    let target = mdef.states[key.to_state as usize]
                        .methods
                        .get(&method)
                        .map(|&fid| {
                            super::resolve_fn_target(
                                program,
                                plan,
                                resolved_overlay_syms,
                                pass1_placeholders,
                                fid,
                            )
                        })
                        .unwrap_or_else(|| "__aun_noop_ret".to_string());
                    emit!(asm, "    ld hl, {target}").unwrap();
                    emit!(asm, "    ld ({}_disp_{method}+1), hl", mdef.name).unwrap();
                }
            }
        }
    };

    let emit_enter_chain = |asm: &mut LirEmission, fns: &[u32]| {
        if fns.is_empty() {
            emit!(asm, "    ret").unwrap();
            return;
        }
        for (i, &fid) in fns.iter().enumerate() {
            let tgt = super::resolve_fn_target(
                program,
                plan,
                resolved_overlay_syms,
                pass1_placeholders,
                fid,
            );
            if i + 1 < fns.len() {
                emit!(asm, "    push hl").unwrap();
                emit!(asm, "    call {tgt}").unwrap();
                emit!(asm, "    pop hl").unwrap();
            } else {
                emit!(asm, "    jp {tgt}").unwrap();
            }
        }
    };

    // 2. Emit each deduplicated Resident transition trampoline
    for &key in trampolines {
        let lbl = key.label();
        let mdef = &program.machines[key.machine_id as usize];
        emit!(asm, "\n{lbl}:").unwrap();

        if let Some(from) = key.from_state {
            emit!(asm, "    push hl").unwrap();
            let lca = mdef.lca(from, key.to_state);
            for anc in mdef.ancestors(from).into_iter().rev() {
                let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                if below_lca && let Some(exit_fn) = mdef.states[anc as usize].on_exit {
                    let tgt = super::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        exit_fn,
                    );
                    emit!(asm, "    pop hl").unwrap();
                    emit!(asm, "    push hl").unwrap();
                    emit!(asm, "    call {tgt}").unwrap();
                }
            }

            emit_swap_slice(asm, key.machine_id, key.to_state, lca);
            emit_copy_tag_smc(asm, mdef, key);
            let enter_states: Vec<u8> = mdef
                .ancestors(key.to_state)
                .into_iter()
                .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                .collect();
            emit_zero_state_buffers(asm, program, layout, key.machine_id, &enter_states);
            emit!(asm, "    pop hl").unwrap();

            let enter_fns: Vec<u32> = enter_states
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            emit_enter_chain(asm, &enter_fns);
            continue;
        }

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
        let need_read_tag = opts.check_transitions || !exit_cases.is_empty() || need_old_state_saved;

        if !need_read_tag {
            emit!(asm, "    push hl").unwrap();
        } else if mdef.tag_offset == 0 && !opts.check_transitions {
            emit!(asm, "    ld a, (hl)").unwrap();
            if need_old_state_saved {
                emit!(asm, "    push af").unwrap();
            }
            emit!(asm, "    push hl").unwrap();
        } else {
            emit!(asm, "    push hl").unwrap();
            if mdef.tag_offset > 0 {
                emit!(asm, "    ld bc, 0x{:04X}", mdef.tag_offset).unwrap();
                emit!(asm, "    add hl, bc").unwrap();
            }
            emit!(asm, "    ld a, (hl)").unwrap();

            if opts.check_transitions {
                *panic_stub = true;
                emit!(asm, "    push af").unwrap();
                emit!(asm, "    add a, a").unwrap();
                emit!(asm, "    ld c, a").unwrap();
                emit!(asm, "    ld b, 0").unwrap();
                emit!(asm, "    ld hl, {}_tmask", mdef.name).unwrap();
                emit!(asm, "    add hl, bc").unwrap();
                let bit = key.to_state;
                if bit < 8 {
                    emit!(asm, "    ld a, (hl)").unwrap();
                    emit!(asm, "    bit {bit}, a").unwrap();
                } else {
                    emit!(asm, "    inc hl").unwrap();
                    emit!(asm, "    ld a, (hl)").unwrap();
                    emit!(asm, "    bit {}, a", bit - 8).unwrap();
                }
                emit!(asm, "    jr nz, {lbl}_ok").unwrap();
                emit!(asm, "    pop af").unwrap();
                emit!(asm, "    pop hl").unwrap();
                emit!(asm, "    ex de, hl").unwrap();
                emit!(asm, "    ld a, {}", PanicCode::InvalidTransition as u8).unwrap();
                emit!(asm, "    call __aun_panic").unwrap();
                emit!(asm, "{lbl}_ok:").unwrap();
                emit!(asm, "    pop af").unwrap();
            }

            if need_old_state_saved {
                // Keep Stack as [ret_pc, old_state, maddr] with A = old_state
                emit!(asm, "    pop bc").unwrap();
                emit!(asm, "    push af").unwrap();
                emit!(asm, "    push bc").unwrap();
            }
        }

        // Dynamic bottom-up on_exit
        if has_flat_exit {
            emit!(asm, "    pop hl").unwrap();
            emit!(asm, "    push hl").unwrap();
            emit!(asm, "    call {}_disp_on_exit", mdef.name).unwrap();
        } else if !exit_cases.is_empty() {
            for (ci, (sid, fns)) in exit_cases.iter().enumerate() {
                emit!(asm, "    cp {sid}").unwrap();
                emit!(asm, "    jr nz, {lbl}_ex_nx{ci}").unwrap();
                for &fid in fns {
                    let tgt = super::resolve_fn_target(
                        program,
                        plan,
                        resolved_overlay_syms,
                        pass1_placeholders,
                        fid,
                    );
                    emit!(asm, "    pop hl").unwrap();
                    emit!(asm, "    push hl").unwrap();
                    emit!(asm, "    call {tgt}").unwrap();
                }
                emit!(asm, "    jp {lbl}_ex_done").unwrap();
                emit!(asm, "{lbl}_ex_nx{ci}:").unwrap();
            }
            emit!(asm, "{lbl}_ex_done:").unwrap();
        }

        // Dynamic overlay swap suffix strictly below runtime enclosing-boundary LCA
        if !all_blobs.is_empty() {
            if has_exit_call {
                emit!(asm, "    pop de").unwrap();
                emit!(asm, "    pop af").unwrap();
                emit!(asm, "    push af").unwrap();
                emit!(asm, "    push de").unwrap();
            }
            for (rev_k, &bi) in all_blobs.iter().enumerate().rev() {
                let b_state = plan.blobs[bi].state_id;
                let st_b = &mdef.states[b_state as usize];
                let (lo, hi) = st_b.leaf_range;
                if lo > 0 {
                    emit!(asm, "    cp {lo}").unwrap();
                    emit!(asm, "    jr c, {lbl}_sw_nx{rev_k}").unwrap();
                }
                if hi < 255 {
                    emit!(asm, "    cp {}", hi + 1).unwrap();
                    emit!(asm, "    jr nc, {lbl}_sw_nx{rev_k}").unwrap();
                }
                emit_swap_slice(asm, key.machine_id, key.to_state, Some(b_state));
                emit!(asm, "    jp {lbl}_sw_done").unwrap();
                emit!(asm, "{lbl}_sw_nx{rev_k}:").unwrap();
            }
            emit_swap_slice(asm, key.machine_id, key.to_state, None);
            emit!(asm, "{lbl}_sw_done:").unwrap();
        }

        // Staged copy, tag write, SMC patch
        emit_copy_tag_smc(asm, mdef, key);

        // Pop maddr into HL (and old_state into A when saved — stack clean!)
        emit!(asm, "    pop hl").unwrap();
        if need_old_state_saved {
            emit!(asm, "    pop af").unwrap();
        }

        // Dynamic top-down on_enter strictly below runtime LCA
        if !any_enter && !any_zero {
            emit!(asm, "    ret").unwrap();
        } else if mdef.states.iter().all(|s| s.parent.is_none()) {
            let enter_fns: Vec<u32> = ancs
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            if any_zero {
                if !enter_fns.is_empty() {
                    emit!(asm, "    push hl").unwrap();
                }
                emit_zero_state_buffers(asm, program, layout, key.machine_id, &ancs);
                if !enter_fns.is_empty() {
                    emit!(asm, "    pop hl").unwrap();
                }
            }
            emit_enter_chain(asm, &enter_fns);
        } else {
            for (ci, &anc) in ancs.iter().enumerate().rev() {
                let st_anc = &mdef.states[anc as usize];
                let (lo, hi) = st_anc.leaf_range;
                if lo > 0 {
                    emit!(asm, "    cp {lo}").unwrap();
                    emit!(asm, "    jr c, {lbl}_en_nx{ci}").unwrap();
                }
                if hi < 255 {
                    emit!(asm, "    cp {}", hi + 1).unwrap();
                    emit!(asm, "    jr nc, {lbl}_en_nx{ci}").unwrap();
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
                        emit!(asm, "    push hl").unwrap();
                    }
                    emit_zero_state_buffers(asm, program, layout, key.machine_id, &enter_states);
                    if !enter_fns.is_empty() {
                        emit!(asm, "    pop hl").unwrap();
                    }
                }
                emit_enter_chain(asm, &enter_fns);
                emit!(asm, "{lbl}_en_nx{ci}:").unwrap();
            }
            let enter_fns: Vec<u32> = ancs
                .iter()
                .filter_map(|&a| mdef.states[a as usize].on_enter)
                .collect();
            if any_zero {
                if !enter_fns.is_empty() {
                    emit!(asm, "    push hl").unwrap();
                }
                emit_zero_state_buffers(asm, program, layout, key.machine_id, &ancs);
                if !enter_fns.is_empty() {
                    emit!(asm, "    pop hl").unwrap();
                }
            }
            emit_enter_chain(asm, &enter_fns);
        }
    }
}
