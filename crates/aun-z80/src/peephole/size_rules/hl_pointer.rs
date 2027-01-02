//! Reuse and stepping of a static address or pointer that is already in `HL`.

use crate::lir::{ControlFlow, LirInst, LirItem, LirLine, Reg16, RegSet, SymExpr};
use crate::peephole::buffer::LineBuffer;

/// #504: steps `ld hl, BASE + N` to an adjacent address via `inc hl` / `dec hl`. This hides
/// the address from the RAM-slot passes in the fixed-point loop (dead-store elimination and
/// spill promotion see only direct `(ADDR)` / `ld rr, ADDR` references), so it runs once,
/// after that loop has converged.
pub(in crate::peephole) fn fold_adjacent_hl_sym_addrs_final(buf: &LineBuffer) -> LineBuffer {
    let sym_base_off = |expr: &SymExpr| -> Option<(String, i32)> {
        match expr {
            SymExpr::Sym(s) => Some((s.clone(), 0)),
            SymExpr::SymOffset(s, off) => Some((s.clone(), i32::from(*off))),
            SymExpr::Addr(_) => None,
        }
    };

    let mut out: Vec<LirLine> = Vec::with_capacity(buf.len());
    let mut hl_addr: Option<(String, i32)> = None;
    let mut changed = false;

    for line in buf.iter() {
        if line.inline_asm || line.annotations.barrier || line.annotations.region.is_some() {
            hl_addr = None;
            out.push(line.clone());
            continue;
        }
        match &line.item {
            LirItem::Blank | LirItem::Comment(_) => {
                out.push(line.clone());
            }
            LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val,
            }) => {
                if let Some((base, off)) = sym_base_off(val) {
                    if let Some((ref cur_base, cur_off)) = hl_addr
                        && cur_base == &base
                    {
                        let delta = off - cur_off;
                        if (-2..=2).contains(&delta) {
                            let step = if delta > 0 {
                                LirInst::Inc16(Reg16::HL)
                            } else {
                                LirInst::Dec16(Reg16::HL)
                            };
                            for _ in 0..delta.abs() {
                                out.push(LirLine::from(step.clone()));
                            }
                            hl_addr = Some((base, off));
                            changed = true;
                            continue;
                        }
                    }
                    hl_addr = Some((base, off));
                } else {
                    hl_addr = None;
                }
                out.push(line.clone());
            }
            LirItem::Inst(LirInst::Inc16(Reg16::HL)) => {
                if let Some((_, ref mut off)) = hl_addr {
                    *off += 1;
                }
                out.push(line.clone());
            }
            LirItem::Inst(LirInst::Dec16(Reg16::HL)) => {
                if let Some((_, ref mut off)) = hl_addr {
                    *off -= 1;
                }
                out.push(line.clone());
            }
            LirItem::Inst(inst) => {
                let eff = inst.effects();
                let cond_br = matches!(
                    eff.flow,
                    ControlFlow::Branch {
                        conditional: true,
                        ..
                    }
                );
                if eff.is_reg_opaque()
                    || (!cond_br && eff.flow != ControlFlow::Next)
                    || eff.writes.intersects(RegSet::r16(Reg16::HL))
                {
                    hl_addr = None;
                }
                out.push(line.clone());
            }
            _ => {
                hl_addr = None;
                out.push(line.clone());
            }
        }
    }

    if !changed {
        return LineBuffer::from(buf.to_vec());
    }
    LineBuffer::from(out)
}
