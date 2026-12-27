//! Typed LIR local ARM32 Thumb-2 peephole passes (#267, #275, #281, #289, #291, #292, #297, #370).
//!
//! Replaces the string-based Pass 1, Pass 2, phi `add`/`sub` folding, countdown loop rotation,
//! and post-increment / `subs`+`bne` folding previously inside `peephole/mod.rs`.

use std::collections::HashMap;

use crate::lir::{
    ArmAddr, ArmCond, ArmInst, ArmMemOp, ArmReg, DpOp, DpRhs, ExtOp, MovSrc, ShiftAmt, ShiftOp,
    ShiftSpec, parse_stream, render_stream,
};
use crate::lir_cfg::{
    as_cmp_imm, as_mov_rr, as_movw_movt_imm, as_r9_mem, as_zero_offset_mem, branch_target,
};

use super::cfg_cleanup::retain_not_deleted;

/// Pass 1: drops fallthrough `b L` before `L:`, folds immediate `[r9, #off]` store-to-reload
/// pairs (`str`->`ldr` / `strb`->`ldrb`/`ldrsb` / `strh`->`ldrh`/`ldrsh`), and drops
/// self-`mov` / back-to-back `mov` ping-pong (#267, #275, #296).
pub(crate) fn pass1_local_store_reload_and_mov_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    let mut out: Vec<ArmInst> = Vec::with_capacity(n);
    let mut prev_mov: Option<(ArmReg, ArmReg)> = None;
    let mut slot_cache: HashMap<u32, (ArmMemOp, ArmReg)> = HashMap::new();
    let mut in_asm = false;

    for i in 0..n {
        match &insts[i] {
            ArmInst::InlineAsmBegin(_) => {
                in_asm = true;
                slot_cache.clear();
                prev_mov = None;
                out.push(insts[i].clone());
                continue;
            }
            ArmInst::InlineAsmEnd(_) => {
                in_asm = false;
                slot_cache.clear();
                prev_mov = None;
                out.push(insts[i].clone());
                continue;
            }
            _ if in_asm => {
                slot_cache.clear();
                prev_mov = None;
                out.push(insts[i].clone());
                continue;
            }
            _ => {}
        }

        // Drop redundant unconditional branch to the immediately following label.
        if let ArmInst::B { target, cond: None } = &insts[i]
            && i + 1 < n
            && matches!(&insts[i + 1], ArmInst::Label(lbl) if lbl == target)
        {
            slot_cache.clear();
            prev_mov = None;
            continue;
        }

        // Frame `[r9, #off]` store-to-reload folding.
        if let Some((op, reg, off)) = as_r9_mem(&insts[i])
            && reg.is_gp()
        {
            if !op.is_load() {
                slot_cache.insert(off, (op, reg));
                prev_mov = None;
                out.push(insts[i].clone());
                continue;
            }
            if let Some(&(smn, sreg)) = slot_cache.get(&off) {
                let folded: Option<Option<ArmInst>> = match (smn, op) {
                    (ArmMemOp::Str, ArmMemOp::Ldr) => {
                        if sreg == reg {
                            Some(None)
                        } else {
                            Some(Some(ArmInst::Mov {
                                dst: reg,
                                src: MovSrc::Reg(sreg),
                                set_flags: false,
                                cond: None,
                            }))
                        }
                    }
                    (ArmMemOp::Strb, ArmMemOp::Ldrb) if sreg.is_low() && reg.is_low() => {
                        Some(Some(ArmInst::Ext {
                            op: ExtOp::Uxtb,
                            dst: reg,
                            src: sreg,
                            cond: None,
                        }))
                    }
                    (ArmMemOp::Strb, ArmMemOp::Ldrsb) if sreg.is_low() && reg.is_low() => {
                        Some(Some(ArmInst::Ext {
                            op: ExtOp::Sxtb,
                            dst: reg,
                            src: sreg,
                            cond: None,
                        }))
                    }
                    (ArmMemOp::Strh, ArmMemOp::Ldrh) if sreg.is_low() && reg.is_low() => {
                        Some(Some(ArmInst::Ext {
                            op: ExtOp::Uxth,
                            dst: reg,
                            src: sreg,
                            cond: None,
                        }))
                    }
                    (ArmMemOp::Strh, ArmMemOp::Ldrsh) if sreg.is_low() && reg.is_low() => {
                        Some(Some(ArmInst::Ext {
                            op: ExtOp::Sxth,
                            dst: reg,
                            src: sreg,
                            cond: None,
                        }))
                    }
                    _ => None,
                };
                if let Some(repl) = folded {
                    if repl.is_some() {
                        slot_cache.retain(|_, &mut (_, sr)| sr != reg);
                    }
                    prev_mov = None;
                    if let Some(new_inst) = repl {
                        out.push(new_inst);
                    }
                    continue;
                }
            }
            slot_cache.retain(|_, &mut (_, sr)| sr != reg);
            prev_mov = None;
            out.push(insts[i].clone());
            continue;
        }

        if let Some((dst, src)) = as_mov_rr(&insts[i]) {
            if dst == src {
                continue;
            }
            if let Some((pdst, psrc)) = prev_mov
                && pdst == src
                && psrc == dst
            {
                continue;
            }
            slot_cache.retain(|_, &mut (_, sr)| sr != dst);
            prev_mov = Some((dst, src));
        } else {
            slot_cache.clear();
            prev_mov = None;
        }
        out.push(insts[i].clone());
    }
    *insts = out;
}

/// Pass 2: intra-BB `movw`/`movt` constant CSE, redundant `uxtb`/`uxth`/`sxtb`/`sxth`
/// elimination, and `lsl` + `add|sub|and|orr|eor` shifted-operand fusion (#281, #289, #292).
pub(crate) fn pass2_const_cse_ext_and_shift_fusion_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    let mut out: Vec<ArmInst> = Vec::with_capacity(n);
    let mut zext_bits = [32u8; 13];
    let mut sext_bits = [32u8; 13];
    let mut known_const: [Option<u32>; 13] = [None; 13];

    let reset = |zext: &mut [u8; 13], sext: &mut [u8; 13], kc: &mut [Option<u32>; 13]| {
        *zext = [32u8; 13];
        *sext = [32u8; 13];
        *kc = [None; 13];
    };

    let mut i = 0usize;
    let mut in_asm = false;
    while i < n {
        match &insts[i] {
            ArmInst::InlineAsmBegin(_) => {
                in_asm = true;
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            ArmInst::InlineAsmEnd(_) => {
                in_asm = false;
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            _ if in_asm => {
                let raw = insts[i].format_asm();
                crate::codegen::inline_asm::track_inline_asm_pass2_state(
                    &raw,
                    &mut zext_bits,
                    &mut sext_bits,
                    &mut known_const,
                );
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) => {
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            ArmInst::Label(_) | ArmInst::Directive(_) => {
                reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            _ => {}
        }

        // 1. CSE `movw rd, #lo` + `movt rd, #hi` pairs (and standalone `movw rd, #lo`).
        if let Some((false, rd, lo)) = as_movw_movt_imm(&insts[i]) {
            let rdi = rd.0 as usize;
            if i + 1 < n
                && let Some((true, rd2, hi)) = as_movw_movt_imm(&insts[i + 1])
                && rd2 == rd
            {
                let full = (hi << 16) | (lo & 0xFFFF);
                if known_const[rdi] == Some(full) {
                    i += 2;
                    continue;
                }
                if let Some(rk) = known_const.iter().position(|&c| c == Some(full)) {
                    out.push(ArmInst::Mov {
                        dst: rd,
                        src: MovSrc::Reg(ArmReg(rk as u8)),
                        set_flags: false,
                        cond: None,
                    });
                    known_const[rdi] = Some(full);
                    zext_bits[rdi] = zext_bits[rk];
                    sext_bits[rdi] = sext_bits[rk];
                    i += 2;
                    continue;
                }
                out.push(insts[i].clone());
                out.push(insts[i + 1].clone());
                known_const[rdi] = Some(full);
                zext_bits[rdi] = if full <= 0xFF {
                    8
                } else if full <= 0xFFFF {
                    16
                } else {
                    32
                };
                let sfull = full as i32;
                sext_bits[rdi] = if (-128..=127).contains(&sfull) {
                    8
                } else if (-32768..=32767).contains(&sfull) {
                    16
                } else {
                    32
                };
                i += 2;
                continue;
            }
            let val = lo & 0xFFFF;
            if known_const[rdi] == Some(val) {
                i += 1;
                continue;
            }
            out.push(insts[i].clone());
            known_const[rdi] = Some(val);
            zext_bits[rdi] = if val <= 0xFF { 8 } else { 16 };
            sext_bits[rdi] = if val <= 0x7F {
                8
            } else if val <= 0x7FFF {
                16
            } else {
                32
            };
            i += 1;
            continue;
        }

        // 2. Strip redundant `uxtb`/`uxth`/`sxtb`/`sxth`.
        if let ArmInst::Ext {
            op,
            dst,
            src,
            cond: None,
        } = insts[i]
            && dst.is_gp()
            && src.is_gp()
        {
            let rdi = dst.0 as usize;
            let rmi = src.0 as usize;
            let redundant = match op {
                ExtOp::Uxtb => zext_bits[rmi] <= 8,
                ExtOp::Uxth => zext_bits[rmi] <= 16,
                ExtOp::Sxtb => sext_bits[rmi] <= 8,
                ExtOp::Sxth => sext_bits[rmi] <= 16 || zext_bits[rmi] <= 8,
                ExtOp::Sxtb16 => false,
            };
            if redundant {
                if dst != src {
                    out.push(ArmInst::Mov {
                        dst,
                        src: MovSrc::Reg(src),
                        set_flags: false,
                        cond: None,
                    });
                    known_const[rdi] = known_const[rmi];
                    zext_bits[rdi] = zext_bits[rmi];
                    sext_bits[rdi] = sext_bits[rmi];
                }
                i += 1;
                continue;
            }
            match op {
                ExtOp::Uxtb => {
                    known_const[rdi] = known_const[rmi].map(|v| v & 0xFF);
                    zext_bits[rdi] = 8;
                    sext_bits[rdi] = 16;
                }
                ExtOp::Uxth => {
                    known_const[rdi] = known_const[rmi].map(|v| v & 0xFFFF);
                    zext_bits[rdi] = 16;
                    sext_bits[rdi] = 32;
                }
                ExtOp::Sxtb => {
                    known_const[rdi] = known_const[rmi].map(|v| (v as i8) as i32 as u32);
                    zext_bits[rdi] = 32;
                    sext_bits[rdi] = 8;
                }
                ExtOp::Sxth => {
                    known_const[rdi] = known_const[rmi].map(|v| (v as i16) as i32 as u32);
                    zext_bits[rdi] = 32;
                    sext_bits[rdi] = 16;
                }
                ExtOp::Sxtb16 => {
                    known_const[rdi] = None;
                    zext_bits[rdi] = 32;
                    sext_bits[rdi] = 32;
                }
            }
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // 3. Fuse `lsl rA, rB, #k` + `add|sub|and|orr|eor rA, rC, rA` into shifted-operand DP (#281, #289).
        if i + 1 < n
            && let ArmInst::Shift {
                op: ShiftOp::Lsl,
                dst: ra,
                lhs: rb,
                amt: ShiftAmt::Imm(sh),
                set_flags: false,
                cond: None,
            } = insts[i]
            && ra.is_gp()
            && rb.is_gp()
            && (1..=31).contains(&sh)
            && let ArmInst::Dp {
                op: dp_op @ (DpOp::Add | DpOp::Sub | DpOp::And | DpOp::Orr | DpOp::Eor),
                dst: od,
                lhs: on,
                rhs: DpRhs::Reg(om, None),
                set_flags: false,
                cond: None,
            } = insts[i + 1]
            && od == ra
            && on.is_gp()
            && om.is_gp()
            && ((om == ra && on != ra) || (dp_op != DpOp::Sub && on == ra && om != ra))
        {
            let other = if om == ra { on } else { om };
            out.push(ArmInst::Dp {
                op: dp_op,
                dst: od,
                lhs: other,
                rhs: DpRhs::Reg(
                    rb,
                    Some(ShiftSpec {
                        op: ShiftOp::Lsl,
                        amt: Some(sh),
                    }),
                ),
                set_flags: false,
                cond: None,
            });
            let odi = od.0 as usize;
            let rbi = rb.0 as usize;
            let oti = other.0 as usize;
            known_const[odi] = None;
            zext_bits[odi] =
                if dp_op == DpOp::Orr && zext_bits[rbi] <= 8 && sh <= 8 && zext_bits[oti] <= 16 {
                    16
                } else {
                    32
                };
            sext_bits[odi] = 32;
            i += 2;
            continue;
        }

        // Update tracked register state on pure data/memory ops; reset on control flow / IT / raw.
        match &insts[i] {
            ArmInst::Mov {
                dst,
                src,
                set_flags: false,
                cond: None,
            } if dst.is_gp() => {
                let rdi = dst.0 as usize;
                match *src {
                    MovSrc::Reg(rs) if rs.is_gp() => {
                        if *dst == rs {
                            i += 1;
                            continue;
                        }
                        let rsi = rs.0 as usize;
                        known_const[rdi] = known_const[rsi];
                        zext_bits[rdi] = zext_bits[rsi];
                        sext_bits[rdi] = sext_bits[rsi];
                    }
                    MovSrc::Imm { val, .. } if val >= 0 => {
                        let imm = val as u32;
                        known_const[rdi] = Some(imm);
                        zext_bits[rdi] = if imm <= 0xFF {
                            8
                        } else if imm <= 0xFFFF {
                            16
                        } else {
                            32
                        };
                        sext_bits[rdi] = if imm <= 0x7F {
                            8
                        } else if imm <= 0x7FFF {
                            16
                        } else {
                            32
                        };
                    }
                    _ => reset(&mut zext_bits, &mut sext_bits, &mut known_const),
                }
            }
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                set_flags: true,
                cond: None,
            } if dst.is_gp() && *val >= 0 => {
                let rdi = dst.0 as usize;
                let imm = *val as u32;
                known_const[rdi] = Some(imm);
                zext_bits[rdi] = if imm <= 0xFF {
                    8
                } else if imm <= 0xFFFF {
                    16
                } else {
                    32
                };
                sext_bits[rdi] = if imm <= 0x7F {
                    8
                } else if imm <= 0x7FFF {
                    16
                } else {
                    32
                };
            }
            ArmInst::Mem {
                op,
                reg,
                addr,
                cond: None,
            } => {
                if op.is_load() && reg.is_gp() && addr.writeback_mask() == 0 {
                    let rdi = reg.0 as usize;
                    known_const[rdi] = None;
                    match op {
                        ArmMemOp::Ldrb => {
                            zext_bits[rdi] = 8;
                            sext_bits[rdi] = 16;
                        }
                        ArmMemOp::Ldrh => {
                            zext_bits[rdi] = 16;
                            sext_bits[rdi] = 32;
                        }
                        ArmMemOp::Ldrsb => {
                            zext_bits[rdi] = 32;
                            sext_bits[rdi] = 8;
                        }
                        ArmMemOp::Ldrsh => {
                            zext_bits[rdi] = 32;
                            sext_bits[rdi] = 16;
                        }
                        ArmMemOp::Ldr => {
                            zext_bits[rdi] = 32;
                            sext_bits[rdi] = 32;
                        }
                        _ => {}
                    }
                } else if op.is_load() {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                } else if addr.writeback_mask() != 0 {
                    let wb = addr.writeback_mask();
                    for r in 0..13usize {
                        if (wb & (1u16 << r)) != 0 {
                            known_const[r] = None;
                            zext_bits[r] = 32;
                            sext_bits[r] = 32;
                        }
                    }
                }
            }
            ArmInst::Cmp { cond: None, .. } => {}
            ArmInst::Dp {
                op,
                dst,
                lhs,
                rhs,
                cond: None,
                ..
            } if dst.is_gp() => {
                let rdi = dst.0 as usize;
                known_const[rdi] = None;
                zext_bits[rdi] = 32;
                sext_bits[rdi] = 32;
                if *op == DpOp::And
                    && let DpRhs::Imm { val, .. } = *rhs
                    && val >= 0
                {
                    let mask = val as u32;
                    if mask <= 0xFF {
                        zext_bits[rdi] = 8;
                        sext_bits[rdi] = 16;
                    } else if mask <= 0xFFFF {
                        zext_bits[rdi] = 16;
                    }
                } else if *op == DpOp::Orr
                    && lhs.is_gp()
                    && let DpRhs::Reg(rm, None) = *rhs
                    && rm.is_gp()
                {
                    zext_bits[rdi] = zext_bits[lhs.0 as usize].max(zext_bits[rm.0 as usize]);
                }
            }
            ArmInst::Shift {
                op,
                dst,
                lhs,
                amt,
                cond: None,
                ..
            } if dst.is_gp() => {
                let rdi = dst.0 as usize;
                known_const[rdi] = None;
                zext_bits[rdi] = 32;
                sext_bits[rdi] = 32;
                if *op == ShiftOp::Lsl
                    && lhs.is_gp()
                    && let ShiftAmt::Imm(sh) = *amt
                    && zext_bits[lhs.0 as usize] <= 8
                    && sh <= 8
                {
                    zext_bits[rdi] = 16;
                }
            }
            ArmInst::Sat {
                signed,
                dst,
                bits,
                cond: None,
                ..
            } if dst.is_gp() => {
                let rdi = dst.0 as usize;
                known_const[rdi] = None;
                if *signed {
                    zext_bits[rdi] = 32;
                    sext_bits[rdi] = if *bits <= 8 {
                        8
                    } else if *bits <= 16 {
                        16
                    } else {
                        32
                    };
                } else {
                    zext_bits[rdi] = if *bits <= 8 {
                        8
                    } else if *bits <= 16 {
                        16
                    } else {
                        32
                    };
                    sext_bits[rdi] = if *bits <= 7 {
                        8
                    } else if *bits <= 15 {
                        16
                    } else {
                        32
                    };
                }
            }
            ArmInst::Mvn {
                dst, cond: None, ..
            }
            | ArmInst::Movt {
                dst, cond: None, ..
            }
            | ArmInst::Mul3 {
                dst, cond: None, ..
            }
            | ArmInst::Mul4 {
                dst, cond: None, ..
            }
            | ArmInst::BitField {
                dst, cond: None, ..
            } if dst.is_gp() => {
                let rdi = dst.0 as usize;
                known_const[rdi] = None;
                zext_bits[rdi] = 32;
                sext_bits[rdi] = 32;
            }
            _ => reset(&mut zext_bits, &mut sext_bits, &mut known_const),
        }

        out.push(insts[i].clone());
        i += 1;
    }

    *insts = out;
}

/// Parses unpredicated non-flag `add`/`sub rD, rN, #imm` (`imm >= 0`, GP regs).
fn as_add_or_sub_imm(inst: &ArmInst) -> Option<(DpOp, ArmReg, ArmReg, u32)> {
    match *inst {
        ArmInst::Dp {
            op: op @ (DpOp::Add | DpOp::Sub),
            dst,
            lhs,
            rhs: DpRhs::Imm { val, .. },
            set_flags: false,
            cond: None,
        } if dst.is_gp() && lhs.is_gp() && val >= 0 => Some((op, dst, lhs, val as u32)),
        _ => None,
    }
}

/// Folds `add/sub rT, rD, #imm` followed by trailing phi-copy `mov`s (including `mov rD, rT`)
/// before an unconditional branch `b L` into in-place `add/sub rD, rD, #imm` (#297, #363, #370).
pub(crate) fn fold_in_place_phi_add_sub_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    let mut delete = vec![false; n];
    for i in 0..n {
        if !matches!(insts[i], ArmInst::B { cond: None, .. }) {
            continue;
        }
        let mut region_start = i;
        while region_start > 0
            && (as_mov_rr(&insts[region_start - 1]).is_some()
                || as_add_or_sub_imm(&insts[region_start - 1]).is_some())
        {
            region_start -= 1;
        }
        for a_idx in region_start..i {
            if delete[a_idx] {
                continue;
            }
            let Some((op, rt, rn, imm)) = as_add_or_sub_imm(&insts[a_idx]) else {
                continue;
            };
            if !rt.is_scratch() {
                continue;
            }
            let match_info = insts[a_idx + 1..i]
                .iter()
                .enumerate()
                .find_map(|(off, ml)| {
                    if delete[a_idx + 1 + off] {
                        return None;
                    }
                    let (md, ms) = as_mov_rr(ml)?;
                    (ms == rt && md != rt).then_some((a_idx + 1 + off, md))
                });
            let Some((m_idx, md)) = match_info else {
                continue;
            };
            let mut safe = true;
            for (k, ml) in insts.iter().enumerate().take(i).skip(a_idx + 1) {
                if delete[k] {
                    continue;
                }
                let rw = as_mov_rr(ml).or_else(|| as_add_or_sub_imm(ml).map(|(_, d, s, _)| (d, s)));
                let Some((od, os)) = rw else {
                    safe = false;
                    break;
                };
                if k < m_idx {
                    if od == md || os == md || od == rt || os == rt {
                        safe = false;
                        break;
                    }
                } else if k > m_idx && os == rt {
                    safe = false;
                    break;
                }
            }
            if safe {
                insts[a_idx] = ArmInst::Dp {
                    op,
                    dst: md,
                    lhs: rn,
                    rhs: DpRhs::Imm {
                        val: i64::from(imm),
                        hex: false,
                    },
                    set_flags: false,
                    cond: None,
                };
                delete[m_idx] = true;
            }
        }
    }
    retain_not_deleted(insts, &delete);
}

/// Rotates top-tested countdown loops into bottom-tested `subs rX, rX, #imm; bne L_body` (#291).
pub(crate) fn rotate_countdown_loops_arm_lir(insts: &mut Vec<ArmInst>) {
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((_, tgt)) = branch_target(inst) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        }
    }
    let n = insts.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 4 < n
            && let ArmInst::Label(hdr_lbl) = &insts[i]
            && ref_counts.get(hdr_lbl).copied().unwrap_or(0) == 1
            && let Some((rx, 0)) = as_cmp_imm(&insts[i + 1])
            && let ArmInst::B {
                target: exit_lbl,
                cond: Some(ArmCond::Eq),
            } = &insts[i + 2]
            && let ArmInst::Label(body_lbl) = &insts[i + 3]
        {
            let mut back_idx = None;
            let mut scan = i + 4;
            while scan < n {
                if matches!(&insts[scan], ArmInst::B { target, cond: None } if target == hdr_lbl) {
                    if scan + 1 < n
                        && matches!(&insts[scan + 1], ArmInst::Label(l) if l == exit_lbl)
                    {
                        back_idx = Some(scan);
                    }
                    break;
                }
                if matches!(&insts[scan], ArmInst::Label(l) if l == exit_lbl) {
                    break;
                }
                scan += 1;
            }
            if let Some(b_idx) = back_idx {
                let mut k = b_idx;
                while k > i + 4 && as_mov_rr(&insts[k - 1]).is_some() {
                    k -= 1;
                }
                if k > i + 4
                    && let Some((DpOp::Sub, rt, srn, imm)) = as_add_or_sub_imm(&insts[k - 1])
                    && srn == rx
                    && crate::asm::encode_thumb_mod_imm(imm).is_some()
                    && (rt == rx || rt.is_scratch())
                {
                    let mut saw_rx_copy = rt == rx;
                    let mut other_movs: Vec<ArmInst> = Vec::new();
                    let mut ok = true;
                    for ml in &insts[k..b_idx] {
                        let Some((md, ms)) = as_mov_rr(ml) else {
                            ok = false;
                            break;
                        };
                        if md == rx && ms == rt && !saw_rx_copy {
                            saw_rx_copy = true;
                            continue;
                        }
                        if md == rx || ms == rx || (rt != rx && (md == rt || ms == rt)) {
                            ok = false;
                            break;
                        }
                        other_movs.push(ml.clone());
                    }
                    if ok && saw_rx_copy {
                        out.extend(insts[i..k - 1].iter().cloned());
                        out.extend(other_movs);
                        out.push(ArmInst::Dp {
                            op: DpOp::Sub,
                            dst: rx,
                            lhs: rx,
                            rhs: DpRhs::Imm {
                                val: i64::from(imm),
                                hex: false,
                            },
                            set_flags: true,
                            cond: None,
                        });
                        out.push(ArmInst::B {
                            target: body_lbl.clone(),
                            cond: Some(ArmCond::Ne),
                        });
                        i = b_idx + 1;
                        continue;
                    }
                }
            }
        }
        out.push(insts[i].clone());
        i += 1;
    }
    *insts = out;
}

/// Folds `ldr/str rt, [rn, #0]; add rn, rn, #imm` into T3 post-increment `[rn], #imm` and
/// folds countdown `sub` + `cmp #0` + `bne`/`beq` into `subs` + `bne`/`beq` (#291).
pub(crate) fn fold_post_inc_and_subs_bne_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        // 1. Post-increment addressing.
        if i + 1 < n
            && let Some((op, rt, rn)) = as_zero_offset_mem(&insts[i])
            && rt != rn
            && rn != ArmReg::R9
            && let Some((DpOp::Add, ard, arn, step)) = as_add_or_sub_imm(&insts[i + 1])
            && ard == rn
            && arn == rn
            && step <= 255
        {
            out.push(ArmInst::Mem {
                op,
                reg: rt,
                addr: ArmAddr::PostIdx {
                    base: rn,
                    off: step as i32,
                },
                cond: None,
            });
            i += 2;
            continue;
        }

        // 2a. Direct countdown: `sub rX, rX, #imm; cmp rX, #0; bne|beq L`
        if i + 2 < n
            && let Some((DpOp::Sub, rd, rn, imm)) = as_add_or_sub_imm(&insts[i])
            && rd == rn
            && crate::asm::encode_thumb_mod_imm(imm).is_some()
            && as_cmp_imm(&insts[i + 1]) == Some((rd, 0))
            && let ArmInst::B {
                target,
                cond: Some(cc @ (ArmCond::Ne | ArmCond::Eq)),
            } = &insts[i + 2]
        {
            out.push(ArmInst::Dp {
                op: DpOp::Sub,
                dst: rd,
                lhs: rd,
                rhs: DpRhs::Imm {
                    val: i64::from(imm),
                    hex: false,
                },
                set_flags: true,
                cond: None,
            });
            out.push(ArmInst::B {
                target: target.clone(),
                cond: Some(*cc),
            });
            i += 3;
            continue;
        }

        // 2b. Countdown with phi copy before/after cmp.
        if i + 3 < n
            && let Some((DpOp::Sub, rt, rx, imm)) = as_add_or_sub_imm(&insts[i])
            && rt != rx
            && rt.is_scratch()
            && crate::asm::encode_thumb_mod_imm(imm).is_some()
            && let ArmInst::B {
                target,
                cond: Some(cc @ (ArmCond::Ne | ArmCond::Eq)),
            } = &insts[i + 3]
        {
            let form1 = as_mov_rr(&insts[i + 1]) == Some((rx, rt))
                && as_cmp_imm(&insts[i + 2]) == Some((rx, 0));
            let form2 = as_cmp_imm(&insts[i + 1]) == Some((rt, 0))
                && as_mov_rr(&insts[i + 2]) == Some((rx, rt));
            if form1 || form2 {
                out.push(ArmInst::Dp {
                    op: DpOp::Sub,
                    dst: rx,
                    lhs: rx,
                    rhs: DpRhs::Imm {
                        val: i64::from(imm),
                        hex: false,
                    },
                    set_flags: true,
                    cond: None,
                });
                out.push(ArmInst::B {
                    target: target.clone(),
                    cond: Some(*cc),
                });
                i += 4;
                continue;
            }
        }

        out.push(insts[i].clone());
        i += 1;
    }
    *insts = out;
}

/// Transitional wrappers used by `peephole/mod.rs` until Phase 4.3.2g unifies all passes onto
/// one single `Vec<ArmInst>` stream per function.
pub(crate) fn run_pass1_and_pass2(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    pass1_local_store_reload_and_mov_lir(&mut insts);
    pass2_const_cse_ext_and_shift_fusion_lir(&mut insts);
    render_stream(&insts, true)
}

pub(crate) fn fold_in_place_phi_add_sub(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    fold_in_place_phi_add_sub_lir(&mut insts);
    render_stream(&insts, true)
}

pub(crate) fn rotate_countdown_loops_arm(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    rotate_countdown_loops_arm_lir(&mut insts);
    render_stream(&insts, true)
}

pub(crate) fn fold_post_inc_and_subs_bne(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    fold_post_inc_and_subs_bne_lir(&mut insts);
    render_stream(&insts, true)
}
