//! Store of a saturating `u16` decrement (#721).

use crate::lir::{AluOp8, Cond, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16};
use crate::peephole::buffer::LineBuffer;
use std::collections::HashMap;

/// Issue #721: sinks a redundant `ld (M), hl` store after a zero-guarded `u16` decrement
/// (`ld hl, (M); ld a, h; or l; jr/jp z, L; <pure non-branching arm>; L: ld (M), hl`)
/// above `L:` so the saturated zero path skips the no-op store and `optimize_cfg` can fold
/// `jr z, L; ...; L: ret` into `ret z`.
pub(in crate::peephole) fn sink_sat16_store_above_zero_join(
    lines: &[LirLine],
) -> (LineBuffer, bool) {
    if !lines.iter().any(|l| {
        matches!(
            l.item,
            LirItem::Inst(LirInst::St16Mem { src: Reg16::HL, .. })
        )
    }) {
        return (lines.to_vec().into(), false);
    }
    // Count all references to every label across the module so we only sink past a label
    // targeted exclusively by the zero-check branch.
    let mut label_refs: HashMap<&str, usize> = HashMap::new();
    for line in lines {
        if let LirItem::Inst(
            LirInst::Jp { target, .. }
            | LirInst::Jr { target, .. }
            | LirInst::Djnz(target)
            | LirInst::Call { target, .. },
        ) = &line.item
        {
            *label_refs.entry(target.as_str()).or_default() += 1;
        }
    }

    let n = lines.len();
    let mut out_lines: Vec<LirLine> = lines.to_vec();
    let mut changed = false;
    let mut in_guarded = false;

    let next_code = |mut idx: usize, buf: &[LirLine]| -> Option<usize> {
        while idx < n {
            if buf[idx].annotations.region.is_some() {
                return None;
            }
            match &buf[idx].item {
                LirItem::Blank | LirItem::Comment(_) => idx += 1,
                LirItem::Inst(_) => return Some(idx),
                _ => return None,
            }
        }
        None
    };

    let mut i = 0usize;
    while i < n {
        match out_lines[i].annotations.region {
            Some(LirRegion::VolatileBegin | LirRegion::AsmBegin) => {
                in_guarded = true;
                i += 1;
                continue;
            }
            Some(LirRegion::VolatileEnd | LirRegion::AsmEnd) => {
                in_guarded = false;
                i += 1;
                continue;
            }
            _ => {}
        }
        if in_guarded {
            i += 1;
            continue;
        }
        let LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: ref load_addr,
        }) = out_lines[i].item
        else {
            i += 1;
            continue;
        };
        let load_addr = load_addr.clone();
        let Some(i1) = next_code(i + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let Some(i2) = next_code(i1 + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let Some(i3) = next_code(i2 + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let is_hl_zero_test = matches!(
            (&out_lines[i1].item, &out_lines[i2].item),
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }),
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::L),
                })
            ) | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::L),
                }),
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::H),
                })
            )
        );
        if !is_hl_zero_test {
            i += 1;
            continue;
        }
        let target_lbl = match &out_lines[i3].item {
            LirItem::Inst(
                LirInst::Jr {
                    cond: Some(Cond::Z),
                    target,
                }
                | LirInst::Jp {
                    cond: Some(Cond::Z),
                    target,
                },
            ) => target.clone(),
            _ => {
                i += 1;
                continue;
            }
        };
        if label_refs.get(target_lbl.as_str()).copied() != Some(1) {
            i += 1;
            continue;
        }
        // Scan the non-zero arm until `target_lbl:`, ensuring no branches/calls/guarded regions.
        let mut scan = i3 + 1;
        let mut lbl_idx = None;
        while scan < n {
            if out_lines[scan].annotations.region.is_some() {
                break;
            }
            match &out_lines[scan].item {
                LirItem::Blank | LirItem::Comment(_) => {
                    scan += 1;
                }
                LirItem::Label(lbl) if *lbl == target_lbl => {
                    lbl_idx = Some(scan);
                    break;
                }
                LirItem::Inst(inst) => {
                    if matches!(
                        inst,
                        LirInst::Call { .. }
                            | LirInst::Jp { .. }
                            | LirInst::Jr { .. }
                            | LirInst::Djnz(_)
                            | LirInst::JpInd(_)
                            | LirInst::Ret(_)
                            | LirInst::Reti
                            | LirInst::Retn
                            | LirInst::Halt
                            | LirInst::Exx
                            | LirInst::ExAf
                    ) || inst.effects().is_reg_opaque()
                    {
                        break;
                    }
                    scan += 1;
                }
                _ => break,
            }
        }
        let Some(i_lbl) = lbl_idx else {
            i += 1;
            continue;
        };
        let Some(i_st) = next_code(i_lbl + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let is_matching_store = matches!(
            &out_lines[i_st].item,
            LirItem::Inst(LirInst::St16Mem {
                addr,
                src: Reg16::HL,
            }) if *addr == load_addr
        );
        if !is_matching_store {
            i += 1;
            continue;
        }
        // Move `ld (M), hl` immediately before `target_lbl:`.
        let store_line = out_lines.remove(i_st);
        out_lines.insert(i_lbl, store_line);
        changed = true;
        i = i_st + 1;
    }

    (LineBuffer::from(out_lines), changed)
}
