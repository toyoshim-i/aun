//! Two-sided `u8` clamps.

use super::lir_query::{inst_of, label_of, next_live_code, reg_dead_after_abi, retain_non_deleted};
use crate::lir::{AluOp8, Cond, LirInst, LirLine, Op8, Reg8, RegSet};
use crate::peephole::size_peep::cond_jump_lir;
use std::collections::HashMap;

/// #571 / #580: Folds scratch-register and direct-store two-sided `u8` clamps into a compact
/// `A`-register clamp.
pub(super) fn fold_two_sided_u8_clamp_in_a(lines: &mut Vec<LirLine>) -> bool {
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        if let Some(
            LirInst::Jr { target, .. } | LirInst::Jp { target, .. } | LirInst::Djnz(target),
        ) = inst_of(line)
        {
            *ref_counts.entry(target.clone()).or_default() += 1;
        }
    }

    let parse_cp_imm = |line: &LirLine| -> Option<u8> {
        match inst_of(line)? {
            LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Imm(v),
            } => Some(*v),
            _ => None,
        }
    };
    let parse_ld_r_imm = |line: &LirLine, r: Reg8| -> Option<u8> {
        match inst_of(line)? {
            LirInst::Ld8 {
                dst,
                src: Op8::Imm(v),
            } if *dst == r => Some(*v),
            _ => None,
        }
    };
    fn uncond_jr_jp(line: &LirLine) -> Option<&str> {
        match inst_of(line)? {
            LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target } => {
                Some(target.as_str())
            }
            _ => None,
        }
    }
    let is_store_a = |line: &LirLine| -> bool {
        matches!(
            inst_of(line),
            Some(
                LirInst::Ld8 {
                    dst: Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L,
                    src: Op8::Reg(Reg8::A)
                } | LirInst::StMem8 { src: Reg8::A, .. }
                    | LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    }
                    | LirInst::LdInd8 {
                        src: Op8::Reg(Reg8::A),
                        ..
                    }
                    | LirInst::StInd16A(_)
            )
        )
    };

    let n = lines.len();
    let mut deleted = vec![false; n];
    let mut changed = false;
    let mut i = 0usize;
    while i < n {
        if deleted[i] {
            i += 1;
            continue;
        }

        // Form 2 (#580.2): Direct-store two-sided clamp duplicating `ld <dst>, a`.
        if let Some(c1) = parse_cp_imm(&lines[i]) {
            let mut idxs = [0usize; 12];
            idxs[0] = i;
            let mut ok_seq = true;
            for slot in 1..12 {
                if let Some(nk) = next_live_code(lines, &deleted, idxs[slot - 1] + 1) {
                    idxs[slot] = nk;
                } else {
                    ok_seq = false;
                    break;
                }
            }
            if ok_seq
                && let Some((cc1, l_mid)) = cond_jump_lir(&lines[idxs[1]])
                && let Some(c2) = parse_cp_imm(&lines[idxs[2]])
                && let Some((cc2, l_st)) = cond_jump_lir(&lines[idxs[3]])
                && let Some(v_fall) = parse_ld_r_imm(&lines[idxs[4]], Reg8::A)
                && let Some(lbl5) = label_of(&lines[idxs[5]])
                && is_store_a(&lines[idxs[6]])
                && let Some(l_jmp) = uncond_jr_jp(&lines[idxs[7]])
                && let Some(lbl8) = label_of(&lines[idxs[8]])
                && let Some(v_mid) = parse_ld_r_imm(&lines[idxs[9]], Reg8::A)
                && inst_of(&lines[idxs[10]]) == inst_of(&lines[idxs[6]])
                && let Some(lbl11) = label_of(&lines[idxs[11]])
                && lbl5 == l_st
                && lbl8 == l_mid
                && lbl11 == l_jmp
                && l_mid != l_st
                && l_mid != l_jmp
                && l_st != l_jmp
                && ref_counts.get(l_mid).copied().unwrap_or(0) == 1
                && ref_counts.get(l_st).copied().unwrap_or(0) == 1
            {
                let bounds = if cc1 == Cond::C
                    && cc2 == Cond::C
                    && v_mid == c1
                    && c1 > 0
                    && v_fall < 255
                    && c2 == v_fall + 1
                    && c1 <= v_fall
                {
                    Some((c1, v_fall))
                } else if cc1 == Cond::NC
                    && cc2 == Cond::NC
                    && v_fall == c2
                    && c2 > 0
                    && v_mid < 255
                    && c1 == v_mid + 1
                    && c2 <= v_mid
                {
                    Some((c2, v_mid))
                } else {
                    None
                };
                if let Some((lo, hi)) = bounds {
                    let hi_plus_1 = hi + 1;
                    let l_mid_s = l_mid.to_string();
                    let l_st_s = l_st.to_string();
                    let l_mid_line = lines[idxs[8]].clone();
                    let l_st_line = lines[idxs[5]].clone();
                    let store_line = lines[idxs[6]].clone();
                    lines[idxs[0]] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Cp,
                        src: Op8::Imm(lo),
                    });
                    lines[idxs[1]] = LirLine::from(LirInst::Jr {
                        cond: Some(Cond::NC),
                        target: l_mid_s,
                    });
                    lines[idxs[2]] = LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Imm(lo),
                    });
                    lines[idxs[3]] = l_mid_line;
                    lines[idxs[4]] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Cp,
                        src: Op8::Imm(hi_plus_1),
                    });
                    lines[idxs[5]] = LirLine::from(LirInst::Jr {
                        cond: Some(Cond::C),
                        target: l_st_s,
                    });
                    lines[idxs[6]] = LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Imm(hi),
                    });
                    lines[idxs[7]] = l_st_line;
                    lines[idxs[8]] = store_line;
                    deleted[idxs[9]] = true;
                    deleted[idxs[10]] = true;
                    changed = true;
                    i = idxs[11] + 1;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        // Form 1 (#571, #580.1): Scratch-register two-sided clamp entered via `ld r, a` or `ld a, r`.
        let (r, entry_from_reg) = match inst_of(&lines[i]) {
            Some(LirInst::Ld8 {
                dst: r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L),
                src: Op8::Reg(Reg8::A),
            }) => (*r, false),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L)),
            }) => (*r, true),
            _ => {
                i += 1;
                continue;
            }
        };
        let mut idxs = [0usize; 11];
        idxs[0] = i;
        let mut ok_seq = true;
        for slot in 1..11 {
            if let Some(nk) = next_live_code(lines, &deleted, idxs[slot - 1] + 1) {
                idxs[slot] = nk;
            } else {
                ok_seq = false;
                break;
            }
        }
        if !ok_seq {
            break;
        }
        let (
            Some(c1),
            Some((cc1, l_mid)),
            Some(c2),
            Some((cc2, l_done)),
            Some(v_fall),
            Some(l_jump),
            Some(lbl7),
            Some(v_mid),
            Some(lbl9),
        ) = (
            parse_cp_imm(&lines[idxs[1]]),
            cond_jump_lir(&lines[idxs[2]]),
            parse_cp_imm(&lines[idxs[3]]),
            cond_jump_lir(&lines[idxs[4]]),
            parse_ld_r_imm(&lines[idxs[5]], r),
            uncond_jr_jp(&lines[idxs[6]]),
            label_of(&lines[idxs[7]]),
            parse_ld_r_imm(&lines[idxs[8]], r),
            label_of(&lines[idxs[9]]),
        )
        else {
            i += 1;
            continue;
        };
        if l_jump != l_done
            || lbl7 != l_mid
            || lbl9 != l_done
            || l_mid == l_done
            || ref_counts.get(l_mid).copied().unwrap_or(0) != 1
            || ref_counts.get(l_done).copied().unwrap_or(0) != 2
        {
            i += 1;
            continue;
        }
        let bounds = if cc1 == Cond::C
            && cc2 == Cond::C
            && v_mid == c1
            && c1 > 0
            && v_fall < 255
            && c2 == v_fall + 1
            && c1 <= v_fall
        {
            Some((c1, v_fall))
        } else if cc1 == Cond::NC
            && cc2 == Cond::NC
            && v_fall == c2
            && c2 > 0
            && v_mid < 255
            && c1 == v_mid + 1
            && c2 <= v_mid
        {
            Some((c2, v_mid))
        } else {
            None
        };
        let Some((lo, hi)) = bounds else {
            i += 1;
            continue;
        };

        let Some(LirInst::Ld8 {
            dst: dst10 @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L),
            src: Op8::Reg(src10),
        }) = inst_of(&lines[idxs[10]])
        else {
            i += 1;
            continue;
        };
        if *src10 != r || !reg_dead_after_abi(lines, idxs[10] + 1, RegSet::r8(r)) {
            i += 1;
            continue;
        }
        let dst10 = *dst10;
        let hi_plus_1 = hi + 1;
        let l_mid_s = l_mid.to_string();
        let l_done_s = l_done.to_string();
        let l_mid_line = lines[idxs[7]].clone();
        let l_done_line = lines[idxs[9]].clone();

        let base = usize::from(entry_from_reg);
        lines[idxs[base]] = LirLine::from(LirInst::Alu8 {
            op: AluOp8::Cp,
            src: Op8::Imm(lo),
        });
        lines[idxs[base + 1]] = LirLine::from(LirInst::Jr {
            cond: Some(Cond::NC),
            target: l_mid_s,
        });
        lines[idxs[base + 2]] = LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(lo),
        });
        lines[idxs[base + 3]] = l_mid_line;
        lines[idxs[base + 4]] = LirLine::from(LirInst::Alu8 {
            op: AluOp8::Cp,
            src: Op8::Imm(hi_plus_1),
        });
        lines[idxs[base + 5]] = LirLine::from(LirInst::Jr {
            cond: Some(Cond::C),
            target: l_done_s,
        });
        lines[idxs[base + 6]] = LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(hi),
        });
        lines[idxs[base + 7]] = l_done_line;
        for del_slot in (base + 8)..10 {
            deleted[idxs[del_slot]] = true;
        }
        if dst10 == Reg8::A {
            deleted[idxs[10]] = true;
        } else {
            lines[idxs[10]] = LirLine::from(LirInst::Ld8 {
                dst: dst10,
                src: Op8::Reg(Reg8::A),
            });
        }
        changed = true;
        i = idxs[10] + 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}
