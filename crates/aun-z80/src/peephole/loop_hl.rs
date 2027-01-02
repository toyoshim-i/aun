//! Promotes stride loops whose base pointer is kept in `DE` (causing `DE <-> HL`
//! ping-pong and unhoisted `ld de, N` inside the loop) to keep the pointer in `HL`
//! with a hoisted `ld de, N` stride register (#598).

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::context::{is_non_volatile_barrier, local_fn_preserves_reg, next_code_in_block};
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16,
    RegSet, SymExpr,
};

fn is_ld8_reg(line: &LirLine, dst: Reg8, src: Reg8) -> bool {
    matches!(
        &line.item,
        LirItem::Inst(LirInst::Ld8 { dst: d, src: Op8::Reg(s) }) if *d == dst && *s == src
    )
}

pub(super) use super::liveness::is_regpair_dead_from;

fn bias_sym_expr(expr: &SymExpr, disp: i8) -> Option<SymExpr> {
    if disp == 0 {
        return Some(expr.clone());
    }
    match expr {
        SymExpr::Addr(a) => Some(SymExpr::Addr(a.wrapping_add(disp as i16 as u16))),
        SymExpr::Sym(s) => Some(SymExpr::SymOffset(s.clone(), i16::from(disp))),
        SymExpr::SymOffset(s, off) => {
            let next = off.checked_add(i16::from(disp))?;
            Some(if next == 0 {
                SymExpr::Sym(s.clone())
            } else {
                SymExpr::SymOffset(s.clone(), next)
            })
        }
    }
}

/// If `inst` references `IX`, returns `Some((rewritten_hl_inst, opt_disp))` when it is either:
/// - a single `(ix + d)` memory access rewritten to `(hl)` (returning `Some(d)`), or
/// - an `IX` pointer step (`add ix, bc|de|sp|ix`, `inc ix`, `dec ix`) rewritten to `HL` (`None`).
///
/// Returns `None` if `inst` touches `IX` in any other unsupported way.
pub(super) fn rewrite_ix_loop_inst(inst: &LirInst) -> Option<(LirInst, Option<i8>)> {
    match inst {
        LirInst::Ld8 {
            dst,
            src: Op8::Indexed(IndexReg::IX, d),
        } if !matches!(dst, Reg8::H | Reg8::L) => Some((
            LirInst::Ld8 {
                dst: *dst,
                src: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::LdInd8 {
            reg: IndexReg::IX,
            disp,
            src,
        } if !matches!(
            src,
            Op8::Reg(Reg8::H | Reg8::L) | Op8::HlInd | Op8::Indexed(_, _)
        ) =>
        {
            Some((LirInst::StHlInd8 { src: *src }, Some(*disp)))
        }
        LirInst::Alu8 {
            op,
            src: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Alu8 {
                op: *op,
                src: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Inc8(Op8::Indexed(IndexReg::IX, d)) => Some((LirInst::Inc8(Op8::HlInd), Some(*d))),
        LirInst::Dec8(Op8::Indexed(IndexReg::IX, d)) => Some((LirInst::Dec8(Op8::HlInd), Some(*d))),
        LirInst::Shift8 {
            op,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Shift8 {
                op: *op,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Bit {
            bit,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Bit {
                bit: *bit,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Set {
            bit,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Set {
                bit: *bit,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Res {
            bit,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Res {
                bit: *bit,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Add16 {
            dst: Reg16::IX,
            src,
        } => {
            let new_src = match src {
                Reg16::BC => Reg16::BC,
                Reg16::DE => Reg16::DE,
                Reg16::SP => Reg16::SP,
                Reg16::IX => Reg16::HL,
                _ => return None,
            };
            Some((
                LirInst::Add16 {
                    dst: Reg16::HL,
                    src: new_src,
                },
                None,
            ))
        }
        LirInst::Inc16(Reg16::IX) => Some((LirInst::Inc16(Reg16::HL), None)),
        LirInst::Dec16(Reg16::IX) => Some((LirInst::Dec16(Reg16::HL), None)),
        _ => None,
    }
}

fn rewrite_iy_loop_inst_to_de(inst: &LirInst) -> Option<(LirInst, bool)> {
    match inst {
        LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Indexed(IndexReg::IY, 0),
        } => Some((LirInst::LdAInd16(Reg16::DE), false)),
        LirInst::LdInd8 {
            reg: IndexReg::IY,
            disp: 0,
            src: Op8::Reg(Reg8::A),
        } => Some((LirInst::StInd16A(Reg16::DE), false)),
        LirInst::Inc16(Reg16::IY) => Some((LirInst::Inc16(Reg16::DE), true)),
        LirInst::Dec16(Reg16::IY) => Some((LirInst::Dec16(Reg16::DE), true)),
        _ => None,
    }
}

/// Folds `ld r, (ix/iy + d); ld dst, a; ld a, r` -> `ld dst, a; ld a, (ix/iy + d)` when `r`
/// is a dead 8-bit scratch register (`r != dst`), saving 1 B + 4 T and freeing `r` (e.g. `E`
/// in `set_pal`, #672) so `DE` can hold the second array pointer instead of `IY`.
fn fold_dead_indexed_load_through_reg(lines: &[LirLine]) -> Vec<LirLine> {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = Vec::with_capacity(lines.len());
    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut i = start;
        while i < end {
            if i + 2 < end
                && !lines[i].is_barrier()
                && !lines[i].inline_asm
                && !lines[i + 1].is_barrier()
                && !lines[i + 1].inline_asm
                && !lines[i + 2].is_barrier()
                && !lines[i + 2].inline_asm
                && let RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: r,
                            src: Op8::Indexed(idx_reg, disp),
                        },
                    ..
                } = &kinds[i]
                && *r != Reg8::A
                && let RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: mid_dst,
                            src: Op8::Reg(Reg8::A),
                        },
                    ..
                } = &kinds[i + 1]
                && *mid_dst != *r
                && *mid_dst != Reg8::A
                && let RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(r2),
                        },
                    ..
                } = &kinds[i + 2]
                && *r2 == *r
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i + 3,
                    RegSet::r8(*r),
                    FlagSet::NONE,
                )
            {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: *mid_dst,
                    src: Op8::Reg(Reg8::A),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Indexed(*idx_reg, *disp),
                }));
                i += 3;
                continue;
            }
            out.push(lines[i].clone());
            i += 1;
        }
    }
    out
}

/// Demotes single-field `IX` struct-array scan loops (`ld ix, BASE; ... (ix + K) ...; add ix, de; djnz`)
/// to biased `HL = BASE + K` with `(hl)` and `add hl, de` when `HL` is unused inside the loop and
/// both `HL` and `IX` are dead on all loop exits, then strips any now-unused `push ix` / `pop ix`
/// prologue/epilogue pair (#607). Also demotes sequential `push hl; pop ix` (+ optional
/// `ex de, hl; push hl; pop iy`) array-parameter loops into `HL` / `DE` (#672).
pub(super) fn demote_single_field_ix_loop_to_biased_hl(lines: &[LirLine]) -> LineBuffer {
    let folded = fold_dead_indexed_load_through_reg(lines);
    let lines = folded.as_slice();
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut fn_span_map: HashMap<&str, (usize, usize)> = HashMap::with_capacity(fn_spans.len());
    for &(s, e) in &fn_spans {
        if let RuleKind::Label(lbl) = &kinds[s] {
            fn_span_map.insert(lbl.as_str(), (s, e));
        }
    }
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);
    let de_mask = RegSet::r16(Reg16::DE);
    let ix_mask = RegSet::r16(Reg16::IX);
    let iy_mask = RegSet::r16(Reg16::IY);
    let callee_preserves_reg =
        |target: &str, reg: Reg16| local_fn_preserves_reg(lines, &kinds, &fn_span_map, target, reg);
    let callee_preserves_hl = |target: &str| callee_preserves_reg(target, Reg16::HL);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Collect all backward branches `(hdr, backedge)` in this function span.
        let mut backedges: Vec<(usize, usize)> = Vec::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Inst { inst, .. } = kind
                && let Some(target) = match inst {
                    LirInst::Djnz(t)
                    | LirInst::Jr { target: t, .. }
                    | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                    _ => None,
                }
                && let Some(&hdr) = label_pos.get(target)
                && hdr < idx
            {
                backedges.push((hdr, idx));
            }
        }

        let mut replace_line: HashMap<usize, Option<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut claimed_ranges: Vec<(usize, usize)> = Vec::new();

        for (hdr, be) in backedges {
            if claimed_ranges.iter().any(|&(a, b)| !(be < a || hdr > b)) {
                continue;
            }
            // Reject loops with any external entry into `(hdr..=be)` (other than fallthrough at `hdr`).
            let mut has_ext_entry = false;
            for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
                if idx >= hdr && idx <= be {
                    continue;
                }
                if let RuleKind::Inst { inst, .. } = kind
                    && let Some(target) = match inst {
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                        _ => None,
                    }
                    && let Some(&tp) = label_pos.get(target)
                    && tp >= hdr
                    && tp <= be
                {
                    has_ext_entry = true;
                    break;
                }
            }
            if has_ext_entry {
                continue;
            }

            // Scan loop body `(hdr + 1)..=be`:
            // - No calls, barriers, inline asm, or `HL` uses/defs.
            // - All `IX` uses must be a single constant displacement `d` plus `IX` step ops.
            let mut single_disp: Option<i8> = None;
            let mut saw_disp = false;
            let mut saw_step = false;
            let mut loop_rewrites: Vec<(usize, LirLine)> = Vec::new();
            let mut exit_starts: Vec<usize> = Vec::new();
            let mut body_ok = true;
            // Track consecutive 2-store `(ix + 0) = v0; (ix + 1) = v1; inc ix; inc ix` (#691).
            let mut ix_ops: Vec<(usize, LirInst, Option<i8>)> = Vec::new();

            for idx in (hdr + 1)..=be {
                let is_vol_region = matches!(
                    lines[idx].item,
                    LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
                );
                if is_vol_region {
                    continue;
                }
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        // Allow internal `call`s whose body is proven to neither read nor
                        // clobber `HL` (e.g. a leaf `io_in` helper clobbering only `A`/`F`, #684).
                        if let LirInst::Call { target, .. } = inst {
                            if !callee_preserves_hl(target.as_str()) {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        if matches!(inst, LirInst::Ret(_)) {
                            let hl_dead =
                                lines[idx].annotations.live.as_ref().is_some_and(|l| {
                                    !l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                            if !hl_dead {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. })
                            || eff.reads.intersects(hl_mask)
                            || eff.writes.intersects(hl_mask)
                        {
                            body_ok = false;
                            break;
                        }
                        // Collect exits outside `(hdr..=be)`.
                        if let Some(target) = match inst {
                            LirInst::Djnz(t)
                            | LirInst::Jr { target: t, .. }
                            | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                            _ => None,
                        } {
                            match label_pos.get(target) {
                                Some(&tp) if tp >= hdr && tp <= be => {}
                                Some(&tp) => exit_starts.push(tp + 1),
                                None => {
                                    body_ok = false;
                                    break;
                                }
                            }
                        }
                        if eff.reads.intersects(ix_mask) || eff.writes.intersects(ix_mask) {
                            let Some((new_inst, disp_opt)) = rewrite_ix_loop_inst(inst) else {
                                body_ok = false;
                                break;
                            };
                            ix_ops.push((idx, new_inst.clone(), disp_opt));
                            if let Some(d) = disp_opt {
                                if !saw_disp {
                                    saw_disp = true;
                                    single_disp = Some(d);
                                } else if single_disp != Some(d) {
                                    // Defer rejection: may still match 2-store `(ix+0)/(ix+1); inc ix; inc ix`.
                                    single_disp = None;
                                }
                            } else {
                                saw_step = true;
                            }
                            loop_rewrites.push((idx, LirLine::from(new_inst)));
                        }
                    }
                }
            }
            // Check 2-store consecutive `(ix + 0) = v0; (ix + 1) = v1; inc ix; inc ix` ->
            // `ld (hl), v0; inc hl; ld (hl), v1; inc hl` (#691).
            if body_ok
                && single_disp.is_none()
                && ix_ops.len() == 4
                && ix_ops[0].2 == Some(0)
                && ix_ops[1].2 == Some(1)
                && ix_ops[2].2.is_none()
                && ix_ops[3].2.is_none()
                && matches!(ix_ops[0].1, LirInst::StHlInd8 { .. })
                && matches!(ix_ops[1].1, LirInst::StHlInd8 { .. })
                && matches!(ix_ops[2].1, LirInst::Inc16(Reg16::HL))
                && matches!(ix_ops[3].1, LirInst::Inc16(Reg16::HL))
                && ((ix_ops[0].0 + 1)..ix_ops[3].0).all(|k| {
                    k == ix_ops[1].0
                        || k == ix_ops[2].0
                        || matches!(kinds[k], RuleKind::EmptyOrComment)
                })
            {
                single_disp = Some(0);
                saw_step = true;
                loop_rewrites = vec![
                    (ix_ops[0].0, LirLine::from(ix_ops[0].1.clone())),
                    (ix_ops[1].0, LirLine::from(LirInst::Inc16(Reg16::HL))),
                    (ix_ops[2].0, LirLine::from(ix_ops[1].1.clone())),
                    (ix_ops[3].0, LirLine::from(LirInst::Inc16(Reg16::HL))),
                ];
            }
            // #889: 2-store strided `(ix + 0) = v0; (ix + 1) = v1; add ix, de` ->
            // `ld (hl), v0; inc hl; ld (hl), v1; add hl, de` with preheader `ld de, stride - 1`.
            let mut strided_2store: Option<(usize, u16, usize)> = None;
            if body_ok
                && single_disp.is_none()
                && ix_ops.len() == 3
                && ix_ops[0].2 == Some(0)
                && ix_ops[1].2 == Some(1)
                && ix_ops[2].2.is_none()
                && matches!(ix_ops[0].1, LirInst::StHlInd8 { .. })
                && matches!(ix_ops[1].1, LirInst::StHlInd8 { .. })
                && matches!(
                    ix_ops[2].1,
                    LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE
                    }
                )
                && ((ix_ops[0].0 + 1)..ix_ops[2].0)
                    .all(|k| k == ix_ops[1].0 || matches!(kinds[k], RuleKind::EmptyOrComment))
                && ((hdr + 1)..=be).all(|k| {
                    k == ix_ops[2].0
                        || !matches!(&kinds[k], RuleKind::Inst { inst, .. } if {
                            let e = inst.effects();
                            e.reads.intersects(de_mask) || e.writes.intersects(de_mask)
                        })
                })
            {
                let mut q = hdr;
                while q > start {
                    q -= 1;
                    if matches!(kinds[q], RuleKind::EmptyOrComment) {
                        continue;
                    }
                    if let RuleKind::Inst {
                        inst:
                            LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val: SymExpr::Addr(stride),
                            },
                        ..
                    } = &kinds[q]
                        && *stride >= 1
                        && !replace_line.contains_key(&q)
                    {
                        strided_2store = Some((q, *stride - 1, ix_ops[0].0));
                    }
                    break;
                }
                if strided_2store.is_some()
                    && exit_starts
                        .iter()
                        .copied()
                        .chain((be + 1 < end).then_some(be + 1))
                        .all(|es| {
                            is_dead_at(lines, &kinds, end, &label_pos, es, de_mask, FlagSet::NONE)
                        })
                {
                    single_disp = Some(0);
                    saw_step = true;
                    loop_rewrites = ix_ops
                        .iter()
                        .map(|(i, inst, _)| (*i, LirLine::from(inst.clone())))
                        .collect();
                } else {
                    strided_2store = None;
                }
            }
            let Some(disp) = single_disp else {
                continue;
            };
            if !body_ok || !saw_step {
                continue;
            }
            if be + 1 < end {
                exit_starts.push(be + 1);
            }

            // Both `HL` and `IX` must be dead on every loop exit.
            if !exit_starts.iter().all(|&es| {
                is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    es,
                    hl_mask | ix_mask,
                    FlagSet::NONE,
                )
            }) {
                continue;
            }

            // Walk backward in the preheader (same basic block before `hdr`) to find:
            // - `ld ix, BASE` (any single displacement `disp`),
            // - `push hl; pop ix` (when `disp == 0`, #672), or
            // - `push hl; pop ix; ex de, hl; push hl; pop iy` (when `disp == 0`, #672)
            // with no intervening `IX` or `HL` touch.
            enum PreInit {
                Imm(usize, SymExpr),
                Mem(usize, SymExpr),
                PushHlPopIx(usize, usize),
                PushDePopIx(usize, usize),
                DualHlDeToIxIy {
                    push_hl1: usize,
                    pop_ix: usize,
                    ex_de_hl: usize,
                    push_hl2: usize,
                    pop_iy: usize,
                },
                DualHlMemToIxIy {
                    push_hl1: usize,
                    pop_ix: usize,
                    ld_hl_m2: usize,
                    addr_m2: SymExpr,
                    push_hl2: usize,
                    pop_iy: usize,
                },
            }
            let prev_non_empty = |from: usize| -> Option<usize> {
                let mut q = from;
                while q > start {
                    q -= 1;
                    if matches!(kinds[q], RuleKind::EmptyOrComment) {
                        continue;
                    }
                    if is_non_volatile_barrier(&lines[q])
                        || lines[q].inline_asm
                        || replace_line.contains_key(&q)
                    {
                        return None;
                    }
                    return Some(q);
                }
                None
            };
            let mut pre_init: Option<PreInit> = None;
            let mut p = hdr;
            while p > start {
                p -= 1;
                if is_non_volatile_barrier(&lines[p])
                    || lines[p].inline_asm
                    || claimed_ranges.iter().any(|&(a, b)| p >= a && p <= b)
                {
                    break;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        if let LirInst::Pop(Reg16::IY) = inst
                            && disp == 0
                            && !replace_line.contains_key(&p)
                            && let Some(p_hl2) = prev_non_empty(p)
                            && matches!(
                                kinds[p_hl2],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                            && let Some(ex_idx) = prev_non_empty(p_hl2)
                            && matches!(
                                kinds[ex_idx],
                                RuleKind::Inst {
                                    inst: LirInst::ExDeHl,
                                    ..
                                }
                            )
                            && let Some(p_ix) = prev_non_empty(ex_idx)
                            && matches!(
                                kinds[p_ix],
                                RuleKind::Inst {
                                    inst: LirInst::Pop(Reg16::IX),
                                    ..
                                }
                            )
                            && let Some(p_hl1) = prev_non_empty(p_ix)
                            && matches!(
                                kinds[p_hl1],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            pre_init = Some(PreInit::DualHlDeToIxIy {
                                push_hl1: p_hl1,
                                pop_ix: p_ix,
                                ex_de_hl: ex_idx,
                                push_hl2: p_hl2,
                                pop_iy: p,
                            });
                            break;
                        }
                        if let LirInst::Pop(Reg16::IY) = inst
                            && disp == 0
                            && !replace_line.contains_key(&p)
                            && let Some(p_hl2) = prev_non_empty(p)
                            && matches!(
                                kinds[p_hl2],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                            && let Some(ld_idx) = prev_non_empty(p_hl2)
                            && let RuleKind::Inst {
                                inst:
                                    LirInst::Ld16Mem {
                                        dst: Reg16::HL,
                                        addr: m2,
                                    },
                                ..
                            } = &kinds[ld_idx]
                            && let Some(p_ix) = prev_non_empty(ld_idx)
                            && matches!(
                                kinds[p_ix],
                                RuleKind::Inst {
                                    inst: LirInst::Pop(Reg16::IX),
                                    ..
                                }
                            )
                            && let Some(p_hl1) = prev_non_empty(p_ix)
                            && matches!(
                                kinds[p_hl1],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            pre_init = Some(PreInit::DualHlMemToIxIy {
                                push_hl1: p_hl1,
                                pop_ix: p_ix,
                                ld_hl_m2: ld_idx,
                                addr_m2: m2.clone(),
                                push_hl2: p_hl2,
                                pop_iy: p,
                            });
                            break;
                        }
                        if let LirInst::Pop(Reg16::IX) = inst
                            && disp == 0
                            && !replace_line.contains_key(&p)
                        {
                            if let Some(q) = prev_non_empty(p) {
                                match &kinds[q] {
                                    RuleKind::Inst {
                                        inst: LirInst::Push(Reg16::HL),
                                        ..
                                    } => {
                                        pre_init = Some(PreInit::PushHlPopIx(q, p));
                                    }
                                    RuleKind::Inst {
                                        inst: LirInst::Push(Reg16::DE),
                                        ..
                                    } => {
                                        pre_init = Some(PreInit::PushDePopIx(q, p));
                                    }
                                    _ => {}
                                }
                            }
                            break;
                        }
                        // Allow stepping past a preheader zero-trip guard branch (`jr cc, exit`
                        // or `jp cc, exit` or `ret cc`) whose exit path leaves `HL`/`IX` dead (#684).
                        if let Some(target) = match inst {
                            LirInst::Jr {
                                cond: Some(_),
                                target: t,
                            }
                            | LirInst::Jp {
                                cond: Some(_),
                                target: t,
                            } => Some(t.as_str()),
                            _ => None,
                        } {
                            if let Some(&tp) = label_pos.get(target)
                                && (tp < hdr || tp > be)
                                && is_dead_at(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    tp + 1,
                                    hl_mask | ix_mask,
                                    FlagSet::NONE,
                                )
                            {
                                continue;
                            }
                            break;
                        }
                        if matches!(inst, LirInst::Ret(Some(_))) {
                            let hl_dead =
                                lines[p].annotations.live.as_ref().is_some_and(|l| {
                                    !l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                            if hl_dead {
                                continue;
                            }
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(hl_mask)
                            || eff.writes.intersects(hl_mask)
                        {
                            break;
                        }
                        if let LirInst::Ld16Imm {
                            dst: Reg16::IX,
                            val,
                        } = inst
                        {
                            if !replace_line.contains_key(&p) {
                                pre_init = Some(PreInit::Imm(p, val.clone()));
                            }
                            break;
                        }
                        if let LirInst::Ld16Mem {
                            dst: Reg16::IX,
                            addr,
                        } = inst
                        {
                            if disp == 0 && !replace_line.contains_key(&p) {
                                pre_init = Some(PreInit::Mem(p, addr.clone()));
                            }
                            break;
                        }
                        if eff.reads.intersects(ix_mask) || eff.writes.intersects(ix_mask) {
                            break;
                        }
                    }
                }
            }
            let mut iy_rewrites: Vec<(usize, LirLine)> = Vec::new();
            match pre_init {
                Some(PreInit::Imm(init_idx, base_expr)) => {
                    let Some(biased_expr) = bias_sym_expr(&base_expr, disp) else {
                        continue;
                    };
                    replace_line.insert(
                        init_idx,
                        Some(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: biased_expr,
                        })),
                    );
                }
                Some(PreInit::Mem(init_idx, addr)) => {
                    replace_line.insert(
                        init_idx,
                        Some(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        })),
                    );
                }
                Some(PreInit::PushHlPopIx(push_idx, pop_idx)) => {
                    replace_line.insert(push_idx, None);
                    replace_line.insert(pop_idx, None);
                }
                Some(PreInit::PushDePopIx(push_idx, pop_idx)) => {
                    if is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        pop_idx + 1,
                        de_mask,
                        FlagSet::NONE,
                    ) {
                        replace_line.insert(push_idx, Some(LirLine::from(LirInst::ExDeHl)));
                        replace_line.insert(pop_idx, None);
                    } else {
                        replace_line.insert(
                            push_idx,
                            Some(LirLine::from(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Reg(Reg8::D),
                            })),
                        );
                        replace_line.insert(
                            pop_idx,
                            Some(LirLine::from(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::E),
                            })),
                        );
                    }
                }
                Some(PreInit::DualHlDeToIxIy {
                    push_hl1,
                    pop_ix,
                    ex_de_hl,
                    push_hl2,
                    pop_iy,
                }) => {
                    // Check whether `DE` is untouched between `pop_iy` and `hdr` AND inside the
                    // loop, and every `IY` access in the loop can be rewritten to `(de)` / `inc de`.
                    let mut de_clean = true;
                    for kind in kinds.iter().take(hdr).skip(pop_iy + 1) {
                        if let RuleKind::Inst { inst, .. } = kind {
                            let eff = inst.effects();
                            if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                de_clean = false;
                                break;
                            }
                        }
                    }
                    let mut iy_ok = de_clean;
                    let mut iy_saw_deref = false;
                    let mut iy_saw_step = false;
                    if iy_ok {
                        for (idx, kind) in kinds.iter().enumerate().take(be + 1).skip(hdr + 1) {
                            if let RuleKind::Inst { inst, .. } = kind {
                                let eff = inst.effects();
                                if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                    iy_ok = false;
                                    break;
                                }
                                if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                                    if let Some((new_inst, is_step)) =
                                        rewrite_iy_loop_inst_to_de(inst)
                                    {
                                        if is_step {
                                            iy_saw_step = true;
                                        } else {
                                            iy_saw_deref = true;
                                        }
                                        iy_rewrites.push((idx, LirLine::from(new_inst)));
                                    } else {
                                        iy_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if iy_ok
                        && iy_saw_deref
                        && iy_saw_step
                        && exit_starts.iter().all(|&es| {
                            is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                es,
                                de_mask | iy_mask,
                                FlagSet::NONE,
                            )
                        })
                    {
                        replace_line.insert(push_hl1, None);
                        replace_line.insert(pop_ix, None);
                        replace_line.insert(ex_de_hl, None);
                        replace_line.insert(push_hl2, None);
                        replace_line.insert(pop_iy, None);
                    } else {
                        // Still demote `IX -> HL` and replace `ex de, hl; push hl; pop iy` with `push de; pop iy`.
                        iy_rewrites.clear();
                        replace_line.insert(push_hl1, None);
                        replace_line.insert(pop_ix, None);
                        replace_line.insert(ex_de_hl, None);
                        replace_line
                            .insert(push_hl2, Some(LirLine::from(LirInst::Push(Reg16::DE))));
                    }
                }
                Some(PreInit::DualHlMemToIxIy {
                    push_hl1,
                    pop_ix,
                    ld_hl_m2,
                    addr_m2,
                    push_hl2,
                    pop_iy,
                }) => {
                    let mut de_clean = true;
                    for kind in kinds.iter().take(hdr).skip(pop_iy + 1) {
                        if let RuleKind::Inst { inst, .. } = kind {
                            let eff = inst.effects();
                            if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                de_clean = false;
                                break;
                            }
                        }
                    }
                    let mut iy_ok = de_clean;
                    let mut iy_saw_deref = false;
                    let mut iy_saw_step = false;
                    if iy_ok {
                        for (idx, kind) in kinds.iter().enumerate().take(be + 1).skip(hdr + 1) {
                            if let RuleKind::Inst { inst, .. } = kind {
                                let eff = inst.effects();
                                if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                    iy_ok = false;
                                    break;
                                }
                                if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                                    if let Some((new_inst, is_step)) =
                                        rewrite_iy_loop_inst_to_de(inst)
                                    {
                                        if is_step {
                                            iy_saw_step = true;
                                        } else {
                                            iy_saw_deref = true;
                                        }
                                        iy_rewrites.push((idx, LirLine::from(new_inst)));
                                    } else {
                                        iy_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if iy_ok
                        && iy_saw_deref
                        && iy_saw_step
                        && exit_starts.iter().all(|&es| {
                            is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                es,
                                de_mask | iy_mask,
                                FlagSet::NONE,
                            )
                        })
                    {
                        replace_line.insert(push_hl1, None);
                        replace_line.insert(pop_ix, None);
                        replace_line.insert(
                            ld_hl_m2,
                            Some(LirLine::from(LirInst::Ld16Mem {
                                dst: Reg16::DE,
                                addr: addr_m2,
                            })),
                        );
                        replace_line.insert(push_hl2, None);
                        replace_line.insert(pop_iy, None);
                    } else {
                        continue;
                    }
                }
                None => continue,
            }
            if let Some((ld_de_idx, new_stride, inc_after_idx)) = strided_2store {
                let ld_de = LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: SymExpr::Addr(new_stride),
                };
                replace_line.insert(ld_de_idx, Some(LirLine::from(ld_de)));
                insert_after
                    .entry(inc_after_idx)
                    .or_default()
                    .push(LirLine::from(LirInst::Inc16(Reg16::HL)));
            }
            for (idx, rep) in loop_rewrites {
                replace_line.insert(idx, Some(rep));
            }
            for (idx, rep) in iy_rewrites {
                replace_line.insert(idx, Some(rep));
            }
            claimed_ranges.push((hdr, be));
        }

        // Build rewritten span lines, then strip unused `push iy`/`pop iy` and `push ix`/`pop ix`
        // if this pass eliminated every other reference to them in the function.
        let mut fn_lines: Vec<LirLine> = Vec::with_capacity(end - start + insert_after.len());
        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            match replace_line.remove(&i) {
                Some(Some(rep)) => fn_lines.push(rep),
                Some(None) => {}
                None => fn_lines.push(line.clone()),
            }
            if let Some(extra) = insert_after.remove(&i) {
                fn_lines.extend(extra);
            }
        }

        if !claimed_ranges.is_empty() {
            super::hal_cleanups::strip_unused_index_save_restore(
                &mut fn_lines,
                Reg16::IY,
                &callee_preserves_reg,
            );
            super::hal_cleanups::strip_unused_index_save_restore(
                &mut fn_lines,
                Reg16::IX,
                &callee_preserves_reg,
            );
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    super::loop_djnz::demote_whole_fn_disp0_ix_to_hl(&out)
}

/// Keeps a `djnz` loop's 8-bit accumulator directly in `A` instead of reloading/storing a
/// scratch register `r` (`C`/`D`/`E`) on every iteration (`ld r, imm; ... hdr: ld a, r;
/// <A ops>; ld r, a; <non-A/r ops>; djnz hdr` -> `xor a / ld a, imm; ... hdr: <A ops>;
/// <non-A/r ops>; djnz hdr`) when `r` is dead on loop exit (#607).
pub(super) fn keep_djnz_acc_in_a(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let a_mask = RegSet::r8(Reg8::A);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let RuleKind::Inst { inst, .. } = kind else {
                continue;
            };
            let Some(target) = (match inst {
                LirInst::Djnz(t) => Some(t.as_str()),
                LirInst::Jr {
                    cond: Some(_),
                    target: t,
                }
                | LirInst::Jp {
                    cond: Some(_),
                    target: t,
                } => Some(t.as_str()),
                _ => None,
            }) else {
                continue;
            };
            let Some(&hdr) = label_pos.get(target) else {
                continue;
            };
            if hdr >= be {
                continue;
            }
            // Require single-entry straight-line loop body (no other jumps to `hdr`, no inner labels/branches/calls).
            let mut single_entry = true;
            for (idx, k) in kinds.iter().enumerate().take(end).skip(start) {
                if idx == be {
                    continue;
                }
                if let RuleKind::Inst { inst, .. } = k
                    && let Some(t) = match inst {
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                        _ => None,
                    }
                    && label_pos.get(t) == Some(&hdr)
                {
                    single_entry = false;
                    break;
                }
            }
            if !single_entry {
                continue;
            }

            let mut load_i: Option<(usize, Reg8)> = None;
            let mut comm_rewrite: Option<(usize, LirInst)> = None;
            let mut store_i: Option<usize> = None;
            let mut body_ok = true;
            let mut idx = hdr + 1;
            while idx < be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => {
                        idx += 1;
                        continue;
                    }
                    RuleKind::Label(_) | RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        let eff = inst.effects();
                        if eff.is_reg_opaque() || eff.flow != ControlFlow::Next {
                            body_ok = false;
                            break;
                        }
                        if let Some((_, acc_r)) = load_i {
                            let r_mask = RegSet::r8(acc_r);
                            if store_i.is_none() {
                                if let LirInst::Ld8 {
                                    dst,
                                    src: Op8::Reg(Reg8::A),
                                } = inst
                                    && *dst == acc_r
                                {
                                    store_i = Some(idx);
                                    idx += 1;
                                    continue;
                                }
                                if eff.reads.intersects(r_mask) || eff.writes.intersects(r_mask) {
                                    body_ok = false;
                                    break;
                                }
                            } else if eff.reads.intersects(a_mask)
                                || eff.writes.intersects(a_mask)
                                || eff.reads.intersects(r_mask)
                                || eff.writes.intersects(r_mask)
                            {
                                body_ok = false;
                                break;
                            }
                        } else {
                            if let LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(r),
                            } = inst
                                && matches!(r, Reg8::C | Reg8::D | Reg8::E)
                            {
                                load_i = Some((idx, *r));
                                idx += 1;
                                continue;
                            }
                            // Commutative accumulator order:
                            // `ld a, <src>; (add|and|or|xor) r; ld r, a` -> `(add|and|or|xor) <src>`
                            // keeping accumulator directly in `A` (#607).
                            if let LirInst::Ld8 {
                                dst: Reg8::A,
                                src: op_src,
                            } = inst
                                && !matches!(op_src, Op8::Reg(Reg8::A))
                                && let Some(alu_idx) =
                                    next_code_in_block(&kinds, idx + 1, be.saturating_sub(1))
                                && let RuleKind::Inst {
                                    inst:
                                        LirInst::Alu8 {
                                            op,
                                            src: Op8::Reg(r),
                                        },
                                    ..
                                } = &kinds[alu_idx]
                                && matches!(
                                    op,
                                    AluOp8::Add | AluOp8::And | AluOp8::Or | AluOp8::Xor
                                )
                                && matches!(r, Reg8::C | Reg8::D | Reg8::E)
                                && !matches!(op_src, Op8::Reg(sr) if sr == r)
                            {
                                load_i = Some((idx, *r));
                                comm_rewrite = Some((
                                    alu_idx,
                                    LirInst::Alu8 {
                                        op: *op,
                                        src: *op_src,
                                    },
                                ));
                                idx = alu_idx + 1;
                                continue;
                            }
                            if eff.reads.intersects(a_mask) || eff.writes.intersects(a_mask) {
                                body_ok = false;
                                break;
                            }
                        }
                    }
                }
                idx += 1;
            }
            let (Some((load_idx, acc_r)), Some(store_idx)) = (load_i, store_i) else {
                continue;
            };
            if !body_ok {
                continue;
            }
            // Confirm `acc_r` was also untouched in `(hdr + 1)..load_idx`.
            let r_mask = RegSet::r8(acc_r);
            if ((hdr + 1)..load_idx).any(|idx| {
                matches!(&kinds[idx], RuleKind::Inst { inst, .. } if {
                    let eff = inst.effects();
                    eff.reads.intersects(r_mask) || eff.writes.intersects(r_mask)
                })
            }) {
                continue;
            }

            // Check exit liveness of `acc_r` after `djnz` (optionally absorbing a trailing `ld a, r`).
            let mut trailing_load_del: Option<usize> = None;
            let exit_ok = if is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                r_mask,
                FlagSet::NONE,
            ) {
                true
            } else if let Some(nxt) = next_code_in_block(&kinds, be + 1, end.saturating_sub(1))
                && is_ld8_reg(&lines[nxt], Reg8::A, acc_r)
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    nxt + 1,
                    r_mask,
                    FlagSet::NONE,
                )
            {
                trailing_load_del = Some(nxt);
                true
            } else {
                false
            };
            if !exit_ok {
                continue;
            }

            // Walk backward in the preheader (same block before `hdr`) to find `ld r, imm`.
            let mut init_match: Option<(usize, u8)> = None;
            let mut p = hdr;
            while p > start {
                p -= 1;
                if lines[p].is_barrier() || lines[p].inline_asm {
                    break;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        let eff = inst.effects();
                        if eff.is_reg_opaque() || eff.flow != ControlFlow::Next {
                            break;
                        }
                        if let LirInst::Ld8 {
                            dst,
                            src: Op8::Imm(imm),
                        } = inst
                            && *dst == acc_r
                        {
                            init_match = Some((p, *imm));
                            break;
                        }
                        if eff.reads.intersects(a_mask)
                            || eff.writes.intersects(a_mask)
                            || eff.reads.intersects(r_mask)
                            || eff.writes.intersects(r_mask)
                        {
                            break;
                        }
                    }
                }
            }
            let Some((init_idx, init_imm)) = init_match else {
                continue;
            };
            if delete_indices.contains(&init_idx) || replace_line.contains_key(&init_idx) {
                continue;
            }

            let new_init = if init_imm == 0
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    init_idx + 1,
                    RegSet::NONE,
                    FlagSet::ALL,
                ) {
                LirInst::Alu8 {
                    op: AluOp8::Xor,
                    src: Op8::Reg(Reg8::A),
                }
            } else {
                LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(init_imm),
                }
            };
            replace_line.insert(init_idx, LirLine::from(new_init));
            if let Some((alu_idx, new_alu)) = comm_rewrite {
                replace_line.insert(alu_idx, LirLine::from(new_alu));
            }
            delete_indices.insert(load_idx);
            delete_indices.insert(store_idx);
            if let Some(ti) = trailing_load_del {
                delete_indices.insert(ti);
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete_indices.contains(&i) {
                continue;
            }
            if let Some(rep) = replace_line.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
        }
    }

    out
}
