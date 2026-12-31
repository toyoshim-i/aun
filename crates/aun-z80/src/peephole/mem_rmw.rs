//! Memory read-modify-write through `(hl)` (#640).

use crate::lir::{FlagSet, LirInst, LirLine, LirRegion, Op8, Reg8, Reg16, RegSet};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::index_copy::is_dead_at;
use crate::peephole::opt_wave::{inst_of, is_barrier_comment, partition_fn_spans};
use crate::peephole::{RuleKind, rule_view};
use std::collections::HashMap;

fn next_clean_inst(
    lines: &[LirLine],
    kinds: &[RuleKind],
    mut idx: usize,
    end: usize,
) -> Option<usize> {
    while idx < end {
        if is_barrier_comment(&lines[idx]) || is_barrier_comment(&lines[idx]) {
            return None;
        }
        match &kinds[idx] {
            RuleKind::EmptyOrComment => idx += 1,
            RuleKind::Inst { .. } => return Some(idx),
            RuleKind::Label(_) | RuleKind::Directive => return None,
        }
    }
    None
}

/// #640: Rewrite memory read-modify-write `inc/dec` sequences to `inc/dec (hl)` using full CFG
/// liveness (`is_dead_at`, supporting loops, conditional branches, `@uses=`, and `@live=`):
/// - Form 1 (indirect): `ld a, (hl); inc/dec a; ld (hl), a` -> `inc/dec (hl)` (3 B / 18 T -> 1 B / 11 T)
///   when `A` is dead afterward (`inc/dec (hl)` sets the exact same flags as `inc/dec a`).
/// - Form 2 (direct): `ld a, (addr); inc/dec a; ld (addr), a` -> `ld hl, addr; inc/dec (hl)`
///   (7 B / 30 T -> 4 B / 21 T) when both `A` and `HL` are dead afterward.
pub(super) fn fold_mem_inc_dec_to_hl(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut in_asm = false;
        let mut in_volatile = false;
        let mut i = fn_s;
        while i < fn_e {
            match lines[i].annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => in_asm = false,
                Some(LirRegion::VolatileBegin) => in_volatile = true,
                Some(LirRegion::VolatileEnd) => in_volatile = false,
                _ => {}
            }
            if in_asm
                || in_volatile
                || is_barrier_comment(&lines[i])
                || is_barrier_comment(&lines[i])
            {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Form 1: `ld a, (hl); inc/dec a; ld (hl), a` -> `inc/dec (hl)` (plus `ld a, (hl)` if A is live).
            if matches!(
                inst_of(&lines[i]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            ) && let Some(i1) = next_clean_inst(lines, &kinds, i + 1, fn_e)
                && let Some(is_inc) = match inst_of(&lines[i1]) {
                    Some(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
                    Some(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
                    _ => None,
                }
                && let Some(i2) = next_clean_inst(lines, &kinds, i1 + 1, fn_e)
                && matches!(
                    inst_of(&lines[i2]),
                    Some(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    })
                )
            {
                let a_dead = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i2 + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::NONE,
                );
                out.push(LirLine::from(if is_inc {
                    LirInst::Inc8(Op8::HlInd)
                } else {
                    LirInst::Dec8(Op8::HlInd)
                }));
                if !a_dead {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::HlInd,
                    }));
                }
                changed = true;
                i = i2 + 1;
                continue;
            }

            // Form 1b (#987): `ld r, (ix|iy+d); inc/dec r; ld (ix|iy+d), r` -> `inc/dec (ix|iy+d)`
            // for any 8-bit GPR `r` (7B/42T -> 3B/23T when `r` is dead, or 6B/42T with trailing
            // `ld r, (ix|iy+d)` if `r` is live).
            if let Some(LirInst::Ld8 {
                dst: reg,
                src: Op8::Indexed(idx_reg, disp),
            }) = inst_of(&lines[i])
                && let Some(i1) = next_clean_inst(lines, &kinds, i + 1, fn_e)
                && let Some(is_inc) = match inst_of(&lines[i1]) {
                    Some(LirInst::Inc8(Op8::Reg(r))) if r == reg => Some(true),
                    Some(LirInst::Dec8(Op8::Reg(r))) if r == reg => Some(false),
                    _ => None,
                }
                && let Some(i2) = next_clean_inst(lines, &kinds, i1 + 1, fn_e)
                && let Some(LirInst::LdInd8 {
                    reg: st_reg,
                    disp: st_disp,
                    src: Op8::Reg(st_r),
                }) = inst_of(&lines[i2])
                && *st_reg == *idx_reg
                && *st_disp == *disp
                && st_r == reg
            {
                let op8 = Op8::Indexed(*idx_reg, *disp);
                let r_dead = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i2 + 1,
                    RegSet::r8(*reg),
                    FlagSet::NONE,
                );
                out.push(LirLine::from(if is_inc {
                    LirInst::Inc8(op8)
                } else {
                    LirInst::Dec8(op8)
                }));
                if !r_dead {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: *reg,
                        src: op8,
                    }));
                }
                changed = true;
                i = i2 + 1;
                continue;
            }

            // Form 2: `ld a, (addr); inc/dec a; ld (addr), a` -> `ld hl, addr; inc/dec (hl)`
            if let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[i])
                && let Some(i1) = next_clean_inst(lines, &kinds, i + 1, fn_e)
                && let Some(is_inc) = match inst_of(&lines[i1]) {
                    Some(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
                    Some(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
                    _ => None,
                }
                && let Some(i2) = next_clean_inst(lines, &kinds, i1 + 1, fn_e)
                && let Some(LirInst::StMem8 {
                    addr: addr2,
                    src: Reg8::A,
                }) = inst_of(&lines[i2])
                && addr2 == addr
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i2 + 1,
                    RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL),
                    FlagSet::NONE,
                )
            {
                out.push(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: addr.clone(),
                }));
                out.push(LirLine::from(if is_inc {
                    LirInst::Inc8(Op8::HlInd)
                } else {
                    LirInst::Dec8(Op8::HlInd)
                }));
                changed = true;
                i = i2 + 1;
                continue;
            }

            out.push(lines[i].clone());
            i += 1;
        }
    }

    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue640_folds_indirect_and_direct_mem_inc_dec_to_hl_with_cfg_liveness() {
        let run_fold = |asm: &str| -> (String, bool) {
            let lines =
                LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
            let (out, changed) = fold_mem_inc_dec_to_hl(&lines);
            let text = out
                .iter()
                .map(LirLine::render_zilog)
                .collect::<Vec<_>>()
                .join("\n");
            (text, changed)
        };

        // 1. Indirect `(hl)` form before conditional branch (Z/NZ flags preserved, A dead):
        let ind_loop = "\
ind_fn:
    ld hl, 0xC100
ind_fn_lp:
    ld a, (hl)
    dec a
    ld (hl), a
    jr nz, ind_fn_lp
    ret ; @live=-
";
        let (got, changed) = run_fold(ind_loop);
        assert!(changed);
        assert!(
            got.contains("ind_fn_lp:\n    dec (hl)\n    jr nz, ind_fn_lp"),
            "issue #640 Form 1: expected `dec (hl)` preserving NZ flag:\n{got}"
        );

        // 2. Direct `(addr)` form before backward loop `jp nz` (A and HL dead on both paths):
        let dir_loop = "\
__aun_ram = 0xC000
dir_fn:
    ld hl, __aun_ram + 163
    ld (hl), 0x03
dir_fn_lp:
    ld a, (__aun_ram + 164)
    inc a
    ld (__aun_ram + 164), a
    ld a, (__aun_ram + 163)
    dec a
    ld (__aun_ram + 163), a
    jp nz, dir_fn_lp
    ret ; @live=-
";
        let (got_d, changed_d) = run_fold(dir_loop);
        assert!(changed_d);
        assert!(
            got_d.contains("ld hl, __aun_ram + 164\n    inc (hl)")
                && got_d.contains("ld hl, __aun_ram + 163\n    dec (hl)\n    jp nz, dir_fn_lp"),
            "issue #640 Form 2: expected both direct inc/dec folded to ld hl + inc/dec (hl):\n{got_d}"
        );

        // 3. Soundness when A is live afterward (e.g. returned in A):
        //    - Form 1 still folds to `inc (hl); ld a, (hl)` (saves 1 B while preserving A & flags).
        //    - Form 2 MUST NOT fold when A is live.
        let live_a_ind = "\
live_a_ind:
    ld a, (hl)
    inc a
    ld (hl), a
    ret ; @live=a
";
        let (got_la, changed_la) = run_fold(live_a_ind);
        assert!(
            changed_la && got_la.contains("inc (hl)\n    ld a, (hl)\n    ret"),
            "issue #640: Form 1 with live A should fold to `inc (hl); ld a, (hl)`:\n{got_la}"
        );
        let live_a_dir = "\
live_a_dir:
    ld a, (0xECC8)
    inc a
    ld (0xECC8), a
    ret ; @live=a
";
        let (_, changed_lad) = run_fold(live_a_dir);
        assert!(
            !changed_lad,
            "issue #640: Form 2 must not fold when A is live"
        );

        // 4. Soundness: if HL is live afterward (e.g. returned in HL), MUST NOT fold Form 2,
        //    but Form 1 STILL folds because `inc (hl)` preserves HL!
        let live_hl_dir = "\
live_hl_dir:
    ld a, (0xECC8)
    inc a
    ld (0xECC8), a
    ret ; @live=h,l
";
        let (_, changed_lhl) = run_fold(live_hl_dir);
        assert!(!changed_lhl, "issue #640: Form 2 must not clobber live HL");
        let live_hl_ind = "\
live_hl_ind:
    ld a, (hl)
    inc a
    ld (hl), a
    ret ; @live=h,l
";
        let (got_lhi, changed_lhi) = run_fold(live_hl_ind);
        assert!(
            changed_lhi && got_lhi.contains("inc (hl)\n    ret"),
            "issue #640: Form 1 preserves HL and must still fold when HL is live:\n{got_lhi}"
        );

        // 5. Form 1b generalized to arbitrary GPR8 (`c`, `e`, etc.) on `(ix|iy+d)`:
        let gpr_ix = "\
gpr_ix:
    ld c, (ix + 2)
    inc c
    ld (ix + 2), c
    ret ; @live=-
";
        let (got_ix, ch_ix) = run_fold(gpr_ix);
        assert!(
            ch_ix && got_ix.contains("inc (ix + 2)\n    ret") && !got_ix.contains("ld c,"),
            "Form 1b must fold dead GPR8 indexed inc/dec:\n{got_ix}"
        );
    }
}
