//! Reuse and stepping of a static address or pointer that is already in `HL`.

use super::lir_query::{
    build_label_map, inst_of, inst_reads_hl, inst_writes_hl, next_code, reg_dead_after,
};
use crate::lir::{
    AluOp8, ControlFlow, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr,
};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::line_overlaps_ram_span;
use crate::peephole::size_peep::cond_jump_lir;
use std::collections::HashMap;

/// Hoists `ld hl, ADDR` above a test-and-set of `(ADDR)`, and steps an adjacent `ld hl, BASE + N±1`
/// with `inc hl` / `dec hl` (#460.3).
pub(super) fn fold_hoist_hl_test_and_set(lines: &mut Vec<LirLine>) -> bool {
    let label_pos = build_label_map(lines);
    let mut inserts_before: HashMap<usize, LirLine> = HashMap::new();
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        if let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[i])
            && let Some(i1) = next_code(lines, i + 1)
            && let Some(LirInst::Alu8 {
                op: AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Cp,
                src,
            }) = inst_of(&lines[i1])
            && *src != Op8::HlInd
            && !inst_writes_hl(&lines[i1])
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some((_, tgt)) = cond_jump_lir(&lines[i2])
            && let Some(&tgt_idx) = label_pos.get(tgt)
            && reg_dead_after(lines, tgt_idx + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
            && let Some(i3) = next_code(lines, i2 + 1)
            && let Some(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val,
            }) = inst_of(&lines[i3])
            && val == addr
            && let Some(i4) = next_code(lines, i3 + 1)
            && matches!(
                inst_of(&lines[i4]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            )
        {
            let addr = addr.clone();
            inserts_before.insert(
                i,
                LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: addr,
                }),
            );
            lines[i] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            });
            deleted[i3] = true;
            changed = true;
            i = i4 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        let mut out = Vec::with_capacity(lines.len() + inserts_before.len());
        for (idx, line) in lines.drain(..).enumerate() {
            if let Some(ins) = inserts_before.remove(&idx) {
                out.push(ins);
            }
            if !deleted[idx] {
                out.push(line);
            }
        }
        *lines = out;
    }
    changed
}

/// Hoists `inc hl; ld (MEM), hl` right after `ld hl, (MEM); ld a, (hl)` (#473.5).
pub(super) fn fold_hoist_ptr_inc_across_gap(lines: &mut Vec<LirLine>) -> bool {
    let mut changed = false;
    let mut i = 0usize;

    while i < lines.len() {
        if let Some(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem,
        }) = inst_of(&lines[i])
            && let Some(i1) = next_code(lines, i + 1)
            && matches!(
                inst_of(&lines[i1]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            )
        {
            let mem = mem.clone();
            let mut k = i1 + 1;
            let mut steps = 0usize;
            let mut found = None;
            while steps < 8
                && let Some(cur) = next_code(lines, k)
            {
                if !matches!(lines[cur].item, LirItem::Inst(_)) {
                    break;
                }
                if let Some(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr,
                }) = inst_of(&lines[cur])
                    && addr == &mem
                    && let Some(c_inc) = next_code(lines, cur + 1)
                    && matches!(inst_of(&lines[c_inc]), Some(LirInst::Inc16(Reg16::HL)))
                    && let Some(c_st) = next_code(lines, c_inc + 1)
                    && let Some(LirInst::St16Mem {
                        addr: st_addr,
                        src: Reg16::HL,
                    }) = inst_of(&lines[c_st])
                    && st_addr == &mem
                {
                    found = Some((cur, c_inc, c_st));
                    break;
                }
                if inst_writes_hl(&lines[cur])
                    || inst_reads_hl(&lines[cur])
                    || line_overlaps_ram_span(&lines[cur], &mem, 2, None)
                {
                    break;
                }
                k = cur + 1;
                steps += 1;
            }
            if let Some((cur, c_inc, c_st)) = found
                && reg_dead_after(lines, c_st + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
            {
                let mut out = Vec::with_capacity(lines.len());
                for (idx, line) in lines.drain(..).enumerate() {
                    if idx == cur || idx == c_inc || idx == c_st {
                        continue;
                    }
                    out.push(line);
                    if idx == i1 {
                        out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                        out.push(LirLine::from(LirInst::St16Mem {
                            addr: mem.clone(),
                            src: Reg16::HL,
                        }));
                    }
                }
                *lines = out;
                changed = true;
                i += 3;
                continue;
            }
        }
        i += 1;
    }

    changed
}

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
