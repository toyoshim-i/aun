//! Native Z80 bit-counting (`ctz`/`clz` for `u8`/`u16`) inline and size-outlined helpers (#963).
//!
//! All sequences use only `A`, `L` (and `H` for `u16`), and flags, preserving `BC`, `DE`, `IX`,
//! and `IY` without any stack traffic.

use aun_ir::{BitCountOp, IntType, IrInst, IrProgram, OptGoal};

use crate::lir::builder as b;
use crate::lir::{LirEmission, LirItem, Reg8};

pub(in crate::codegen) const BITCOUNT_CTZ8: u8 = 1 << 0;
pub(in crate::codegen) const BITCOUNT_CTZ8_NZ: u8 = 1 << 1;
pub(in crate::codegen) const BITCOUNT_CLZ8: u8 = 1 << 2;
pub(in crate::codegen) const BITCOUNT_CLZ8_NZ: u8 = 1 << 3;
pub(in crate::codegen) const BITCOUNT_CTZ16: u8 = 1 << 4;
pub(in crate::codegen) const BITCOUNT_CTZ16_NZ: u8 = 1 << 5;
pub(in crate::codegen) const BITCOUNT_CLZ16: u8 = 1 << 6;
pub(in crate::codegen) const BITCOUNT_CLZ16_NZ: u8 = 1 << 7;

/// Returns the `BITCOUNT_*` flag and runtime symbol name for `(op, src_ty, non_zero)`.
pub(in crate::codegen) fn bitcount_helper_info(
    op: BitCountOp,
    src_ty: IntType,
    non_zero: bool,
) -> Option<(u8, &'static str)> {
    match (op, src_ty.byte_size(), non_zero) {
        (BitCountOp::Ctz, 1, false) => Some((BITCOUNT_CTZ8, "__aun_ctz8")),
        (BitCountOp::Ctz, 1, true) => Some((BITCOUNT_CTZ8_NZ, "__aun_ctz8_nz")),
        (BitCountOp::Clz, 1, false) => Some((BITCOUNT_CLZ8, "__aun_clz8")),
        (BitCountOp::Clz, 1, true) => Some((BITCOUNT_CLZ8_NZ, "__aun_clz8_nz")),
        (BitCountOp::Ctz, 2, false) => Some((BITCOUNT_CTZ16, "__aun_ctz16")),
        (BitCountOp::Ctz, 2, true) => Some((BITCOUNT_CTZ16_NZ, "__aun_ctz16_nz")),
        (BitCountOp::Clz, 2, false) => Some((BITCOUNT_CLZ16, "__aun_clz16")),
        (BitCountOp::Clz, 2, true) => Some((BITCOUNT_CLZ16_NZ, "__aun_clz16_nz")),
        _ => None,
    }
}

/// Counts `OptGoal::Size` (unbudgeted) `IrInst::BitCount` sites and returns the bitmask of
/// `BITCOUNT_*` helpers whose shared outlined emission strictly saves ROM bytes over inlining.
pub(in crate::codegen) fn count_size_bitcount_mask(program: &IrProgram) -> u8 {
    // [ctz8, clz8, ctz16, clz16] -> (non_zero_false_sites, non_zero_true_sites)
    let mut counts = [(0usize, 0usize); 4];
    for f in &program.functions {
        if f.is_test
            || f.blocks.is_empty()
            || program.fn_opt_goal(f.id) != OptGoal::Size
            || f.cycle_budget.is_some()
        {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                let IrInst::BitCount {
                    op,
                    src_ty,
                    non_zero,
                    ..
                } = inst
                else {
                    continue;
                };
                let idx = match (op, src_ty.byte_size()) {
                    (BitCountOp::Ctz, 1) => 0,
                    (BitCountOp::Clz, 1) => 1,
                    (BitCountOp::Ctz, 2) => 2,
                    (BitCountOp::Clz, 2) => 3,
                    _ => continue,
                };
                if *non_zero {
                    counts[idx].1 += 1;
                } else {
                    counts[idx].0 += 1;
                }
            }
        }
    }

    let mut mask = 0u8;
    let specs: [(usize, u8, u8, usize, usize, usize, usize); 4] = [
        // (idx, z_bit, nz_bit, inline_z, inline_nz, helper_both, helper_nz_only)
        (0, BITCOUNT_CTZ8, BITCOUNT_CTZ8_NZ, 12, 7, 14, 8),
        (1, BITCOUNT_CLZ8, BITCOUNT_CLZ8_NZ, 12, 7, 14, 8),
        (2, BITCOUNT_CTZ16, BITCOUNT_CTZ16_NZ, 19, 14, 22, 15),
        (3, BITCOUNT_CLZ16, BITCOUNT_CLZ16_NZ, 19, 14, 22, 15),
    ];
    for (idx, z_bit, nz_bit, inline_z, inline_nz, helper_both, helper_nz_only) in specs {
        let (nz_false, nz_true) = counts[idx];
        let total = nz_false + nz_true;
        if total == 0 {
            continue;
        }
        let inline_bytes = nz_false * inline_z + nz_true * inline_nz;
        let helper_bytes = if nz_false > 0 {
            helper_both
        } else {
            helper_nz_only
        };
        let outlined_bytes = helper_bytes + total * 3;
        if outlined_bytes < inline_bytes {
            if nz_false > 0 {
                mask |= z_bit;
            }
            if nz_true > 0 {
                mask |= nz_bit;
            }
        }
    }
    mask
}

/// Emits an inline Z80 `ctz`/`clz` sequence for `u8` (input `A`) or `u16` (input `HL`).
/// Result is left in `A`. Clobbers `A`, `L` (and `H` for `u16`), and flags.
pub(in crate::codegen) fn emit_bitcount_inline(
    asm: &mut LirEmission,
    op: BitCountOp,
    src_ty: IntType,
    non_zero: bool,
    lp_lbl: String,
    done_lbl: String,
) {
    match (op, src_ty.byte_size()) {
        (BitCountOp::Ctz | BitCountOp::Clz, 1) => {
            if !non_zero {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(8)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("z".to_string()),
                    b::symbol(done_lbl.clone())
                )
                .unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0xFF)).unwrap();
            asm.emit_item(LirItem::Label(lp_lbl.clone())).unwrap();
            emit_inst!(asm, Inc, b::r8(Reg8::L)).unwrap();
            if op == BitCountOp::Ctz {
                emit_inst!(asm, Rrca).unwrap();
            } else {
                emit_inst!(asm, Rlca).unwrap();
            }
            emit_inst!(asm, Jr, b::symbol("nc".to_string()), b::symbol(lp_lbl)).unwrap();
            if !non_zero {
                asm.emit_item(LirItem::Label(done_lbl)).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        }
        (BitCountOp::Ctz, 2) => {
            // Check L first (counter in L; H remains intact if L == 0).
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0xFF)).unwrap();
            emit_inst!(
                asm,
                Jr,
                b::symbol("nz".to_string()),
                b::symbol(lp_lbl.clone())
            )
            .unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            if !non_zero {
                emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(16)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("z".to_string()),
                    b::symbol(done_lbl.clone())
                )
                .unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(7)).unwrap();
            asm.emit_item(LirItem::Label(lp_lbl.clone())).unwrap();
            emit_inst!(asm, Inc, b::r8(Reg8::L)).unwrap();
            emit_inst!(asm, Rrca).unwrap();
            emit_inst!(asm, Jr, b::symbol("nc".to_string()), b::symbol(lp_lbl)).unwrap();
            if !non_zero {
                asm.emit_item(LirItem::Label(done_lbl)).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        }
        (BitCountOp::Clz, 2) => {
            // Check H first (counter in H; L remains intact if H == 0).
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(0xFF)).unwrap();
            emit_inst!(
                asm,
                Jr,
                b::symbol("nz".to_string()),
                b::symbol(lp_lbl.clone())
            )
            .unwrap();
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            if !non_zero {
                emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(16)).unwrap();
                emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(
                    asm,
                    Jr,
                    b::symbol("z".to_string()),
                    b::symbol(done_lbl.clone())
                )
                .unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::H), b::imm(7)).unwrap();
            asm.emit_item(LirItem::Label(lp_lbl.clone())).unwrap();
            emit_inst!(asm, Inc, b::r8(Reg8::H)).unwrap();
            emit_inst!(asm, Rlca).unwrap();
            emit_inst!(asm, Jr, b::symbol("nc".to_string()), b::symbol(lp_lbl)).unwrap();
            if !non_zero {
                asm.emit_item(LirItem::Label(done_lbl)).unwrap();
            }
            emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        }
        _ => unreachable!("unsupported Z80 native BitCount: {op:?} {src_ty:?}"),
    }
}

/// Emits shared resident/overlay bit-counting runtime helpers requested by `mask`.
pub(in crate::codegen) fn emit_bitcount_helpers(
    asm: &mut LirEmission,
    mask: u8,
    mut already_emitted: impl FnMut(&str) -> bool,
) {
    emit_8bit_pair(
        asm,
        mask & BITCOUNT_CTZ8 != 0,
        mask & BITCOUNT_CTZ8_NZ != 0,
        "__aun_ctz8",
        "__aun_ctz8_nz",
        "__aun_ctz8_lp",
        true,
        &mut already_emitted,
    );
    emit_8bit_pair(
        asm,
        mask & BITCOUNT_CLZ8 != 0,
        mask & BITCOUNT_CLZ8_NZ != 0,
        "__aun_clz8",
        "__aun_clz8_nz",
        "__aun_clz8_lp",
        false,
        &mut already_emitted,
    );
    emit_16bit_pair(
        asm,
        mask & BITCOUNT_CTZ16 != 0,
        mask & BITCOUNT_CTZ16_NZ != 0,
        "__aun_ctz16",
        "__aun_ctz16_nz",
        "__aun_ctz16_lp",
        true,
        &mut already_emitted,
    );
    emit_16bit_pair(
        asm,
        mask & BITCOUNT_CLZ16 != 0,
        mask & BITCOUNT_CLZ16_NZ != 0,
        "__aun_clz16",
        "__aun_clz16_nz",
        "__aun_clz16_lp",
        false,
        &mut already_emitted,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_8bit_pair(
    asm: &mut LirEmission,
    need_z: bool,
    need_nz: bool,
    z_sym: &str,
    nz_sym: &str,
    lp_sym: &str,
    is_ctz: bool,
    already_emitted: &mut impl FnMut(&str) -> bool,
) {
    let emit_z = need_z && !already_emitted(z_sym);
    let nz_exists = already_emitted(nz_sym);
    let emit_nz = (need_nz || emit_z) && !nz_exists;
    if !emit_z && !emit_nz {
        return;
    }
    asm.emit_item(LirItem::Blank).unwrap();
    if emit_z {
        asm.emit_item(LirItem::Label(z_sym.to_string())).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        if nz_exists {
            emit_inst!(
                asm,
                Jp,
                b::symbol("nz".to_string()),
                b::symbol(nz_sym.to_string())
            )
            .unwrap();
        } else {
            emit_inst!(
                asm,
                Jr,
                b::symbol("nz".to_string()),
                b::symbol(nz_sym.to_string())
            )
            .unwrap();
        }
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(8)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    }
    if emit_nz {
        asm.emit_item(LirItem::Label(nz_sym.to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::L), b::imm(0xFF)).unwrap();
        asm.emit_item(LirItem::Label(lp_sym.to_string())).unwrap();
        emit_inst!(asm, Inc, b::r8(Reg8::L)).unwrap();
        if is_ctz {
            emit_inst!(asm, Rrca).unwrap();
        } else {
            emit_inst!(asm, Rlca).unwrap();
        }
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol(lp_sym.to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_16bit_pair(
    asm: &mut LirEmission,
    need_z: bool,
    need_nz: bool,
    z_sym: &str,
    nz_sym: &str,
    lp_sym: &str,
    is_ctz: bool,
    already_emitted: &mut impl FnMut(&str) -> bool,
) {
    let emit_z = need_z && !already_emitted(z_sym);
    let nz_exists = already_emitted(nz_sym);
    let emit_nz = (need_nz || emit_z) && !nz_exists;
    if !emit_z && !emit_nz {
        return;
    }
    asm.emit_item(LirItem::Blank).unwrap();
    if emit_z {
        asm.emit_item(LirItem::Label(z_sym.to_string())).unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::L)).unwrap();
        if nz_exists {
            emit_inst!(
                asm,
                Jp,
                b::symbol("nz".to_string()),
                b::symbol(nz_sym.to_string())
            )
            .unwrap();
        } else {
            emit_inst!(
                asm,
                Jr,
                b::symbol("nz".to_string()),
                b::symbol(nz_sym.to_string())
            )
            .unwrap();
        }
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::imm(16)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    }
    if emit_nz {
        asm.emit_item(LirItem::Label(nz_sym.to_string())).unwrap();
        let (first, second, cnt) = if is_ctz {
            (Reg8::L, Reg8::H, Reg8::L)
        } else {
            (Reg8::H, Reg8::L, Reg8::H)
        };
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(first)).unwrap();
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r8(cnt), b::imm(0xFF)).unwrap();
        emit_inst!(
            asm,
            Jr,
            b::symbol("nz".to_string()),
            b::symbol(lp_sym.to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(second)).unwrap();
        emit_inst!(asm, Ld, b::r8(cnt), b::imm(7)).unwrap();
        asm.emit_item(LirItem::Label(lp_sym.to_string())).unwrap();
        emit_inst!(asm, Inc, b::r8(cnt)).unwrap();
        if is_ctz {
            emit_inst!(asm, Rrca).unwrap();
        } else {
            emit_inst!(asm, Rlca).unwrap();
        }
        emit_inst!(
            asm,
            Jr,
            b::symbol("nc".to_string()),
            b::symbol(lp_sym.to_string())
        )
        .unwrap();
        emit_inst!(asm, Ld, b::r8(Reg8::A), b::r8(cnt)).unwrap();
        emit_inst!(asm, Ret).unwrap();
    }
}
