use super::index_copy::{collect_fn_spans, is_dead_at};
use super::loop_u8_spill::{abs_to_sym, sym_to_abs};
use super::{LineBuffer, RuleKind, rule_view};
use crate::lir::{FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use std::collections::{HashMap, HashSet};

/// Promotes inlined cursor fields (`cur.y` -> `E`, `cur.h` -> `C`), optional loop-invariant
/// byte payload (`v` -> `D`), and optional sequential array pointer (`&base[cur.y]` -> `HL`)
/// inside `djnz` run loops that have a rare guarded cold flush arm (`jr/jp nz, skip; ...; skip:`)
/// (#785). On the cold flush path, `E` is reset to `0`, `HL` is reset to `&base[0]`, and `D` / `C`
/// are restored as needed; `E` is written back to `cur.y` once on loop exit.
pub(super) fn promote_djnz_cursor_with_cold_flush(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    use crate::lir::{AluOp8, Cond};
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 32);

    #[derive(Clone, PartialEq, Eq)]
    enum BaseForm {
        /// `ld de, BASE; ld l, a; ld h, 0; add hl, de`
        Full16(SymExpr),
        /// `[add a, lo]; ld l, a; ld h, hi` (256-byte page-local array)
        PageLocal { lo: u8, hi: u8 },
    }
    struct Stage {
        /// Index of the `jr/jp nz, skip` branch instruction.
        branch_idx: usize,
        /// Index of the `skip:` label ending the cold arm.
        skip_label_idx: usize,
        /// Optional `(base_form, val_sym)` for `base[y] = val`.
        store: Option<(BaseForm, SymExpr)>,
        /// Optional index of trailing `xor a` + `ld (Y), a` in the cold arm to replace with `ld e, 0`.
        cold_zero_y: Option<(usize, usize)>,
        /// True if the cold arm may clobber `C` without restoring it.
        cold_clobbers_c: bool,
    }

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        let Some(priv_ranges) = fn_private_ranges.get(fn_name).map(Vec::as_slice) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let is_private_sym = |sym: &SymExpr| -> bool {
            sym_to_abs(sym, uchiguri_base)
                .is_some_and(|abs| priv_ranges.iter().any(|&(lo, hi)| abs >= lo && abs < hi))
        };

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut cursor = 0usize;
        while cursor < fn_lines.len() {
            let (tgt, body_end) = match &fn_lines[cursor].item {
                LirItem::Inst(LirInst::Djnz(t)) => (t.clone(), cursor),
                LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target: t,
                    }
                    | LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target: t,
                    },
                ) => {
                    let prev = (0..cursor).rev().find(|&k| {
                        !matches!(fn_lines[k].item, LirItem::Blank | LirItem::Comment(_))
                    });
                    if prev.is_some_and(|k| {
                        fn_lines[k].item == LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::B)))
                    }) {
                        (t.clone(), prev.unwrap())
                    } else {
                        cursor += 1;
                        continue;
                    }
                }
                _ => {
                    cursor += 1;
                    continue;
                }
            };
            let Some(hdr) = fn_lines[..body_end]
                .iter()
                .rposition(|l| matches!(&l.item, LirItem::Label(lbl) if lbl == &tgt))
            else {
                cursor += 1;
                continue;
            };
            // Reject any external jump into `hdr..=cursor` (other than `cursor` itself).
            let mut loop_labels: HashSet<&str> = HashSet::new();
            for l in &fn_lines[hdr..=cursor] {
                if let LirItem::Label(lbl) = &l.item {
                    loop_labels.insert(lbl.as_str());
                }
            }
            let has_ext_entry = fn_lines.iter().enumerate().any(|(k, l)| {
                if k >= hdr && k <= cursor {
                    return false;
                }
                match &l.item {
                    LirItem::Inst(
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. },
                    ) => loop_labels.contains(t.as_str()),
                    _ => false,
                }
            });
            if has_ext_entry {
                cursor += 1;
                continue;
            }

            // Parse sequential stages inside `(hdr + 1)..body_end`.
            let next_non_trivia = |from: usize, limit: usize| -> Option<usize> {
                (from..limit)
                    .find(|&k| !matches!(fn_lines[k].item, LirItem::Blank | LirItem::Comment(_)))
            };
            let mut stages: Vec<Stage> = Vec::new();
            let mut y_sym_opt: Option<SymExpr> = None;
            let mut h_sym_opt: Option<SymExpr> = None;
            let mut p = hdr + 1;
            let mut parse_ok = true;
            while let Some(s0) = next_non_trivia(p, body_end) {
                let mut cur = s0;
                // Optional store: `base[Y] = V`
                let mut stage_store: Option<(BaseForm, SymExpr)> = None;
                if let LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: st_y,
                }) = &fn_lines[cur].item
                {
                    let st_y = st_y.clone();
                    let next1 = next_non_trivia(cur + 1, body_end);
                    // Form 1: ld de, BASE; ld l, a; ld h, 0; add hl, de; ld a, (V); ld (hl), a
                    let mut matched_store = None;
                    if let Some(k1) = next1
                        && let LirItem::Inst(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: base_sym,
                        }) = &fn_lines[k1].item
                        && let Some(k2) = next_non_trivia(k1 + 1, body_end)
                        && fn_lines[k2].item
                            == LirItem::Inst(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::A),
                            })
                        && let Some(k3) = next_non_trivia(k2 + 1, body_end)
                        && fn_lines[k3].item
                            == LirItem::Inst(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Imm(0),
                            })
                        && let Some(k4) = next_non_trivia(k3 + 1, body_end)
                        && fn_lines[k4].item
                            == LirItem::Inst(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::DE,
                            })
                        && let Some(k5) = next_non_trivia(k4 + 1, body_end)
                        && let LirItem::Inst(LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: v_sym,
                        }) = &fn_lines[k5].item
                        && let Some(k6) = next_non_trivia(k5 + 1, body_end)
                        && fn_lines[k6].item
                            == LirItem::Inst(LirInst::StHlInd8 {
                                src: Op8::Reg(Reg8::A),
                            })
                    {
                        matched_store =
                            Some((BaseForm::Full16(base_sym.clone()), v_sym.clone(), k6 + 1));
                    } else if let Some(k1) = next1 {
                        // Form 2: [add a, lo]; ld l, a; ld h, hi; ld a, (V); ld (hl), a
                        let (lo, k_l) = if let LirItem::Inst(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Imm(lo),
                        }) = fn_lines[k1].item
                        {
                            (lo, next_non_trivia(k1 + 1, body_end))
                        } else {
                            (0u8, Some(k1))
                        };
                        if let Some(kl) = k_l
                            && fn_lines[kl].item
                                == LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::L,
                                    src: Op8::Reg(Reg8::A),
                                })
                            && let Some(kh) = next_non_trivia(kl + 1, body_end)
                            && let LirItem::Inst(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Imm(hi),
                            }) = fn_lines[kh].item
                            && let Some(kv) = next_non_trivia(kh + 1, body_end)
                            && let LirItem::Inst(LirInst::LdMem8 {
                                dst: Reg8::A,
                                addr: v_sym,
                            }) = &fn_lines[kv].item
                            && let Some(kst) = next_non_trivia(kv + 1, body_end)
                            && fn_lines[kst].item
                                == LirItem::Inst(LirInst::StHlInd8 {
                                    src: Op8::Reg(Reg8::A),
                                })
                        {
                            matched_store =
                                Some((BaseForm::PageLocal { lo, hi }, v_sym.clone(), kst + 1));
                        }
                    }
                    if let Some((bf, vs, next_cur)) = matched_store {
                        if let Some(ref prev_y) = y_sym_opt
                            && prev_y != &st_y
                        {
                            parse_ok = false;
                            break;
                        }
                        y_sym_opt = Some(st_y);
                        stage_store = Some((bf, vs));
                        let Some(nc) = next_non_trivia(next_cur, body_end) else {
                            parse_ok = false;
                            break;
                        };
                        cur = nc;
                    }
                }

                // Cursor step & compare:
                // Form A (HL-walked): ld hl, Y; ld a, (hl); inc a; ld e, a; ld (hl), a; inc hl; ld c, (hl); ld a, e; cp c; jr/jp nz, SKIP
                // Form B (direct):    ld a, (Y); inc a; ld e, a; ld (Y), a; ld a, (H); ld c, a; ld a, e; cp c; jr/jp nz, SKIP
                let mut step_matched: Option<(SymExpr, SymExpr, usize, String)> = None;
                if let LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: y_sym,
                }) = &fn_lines[cur].item
                    && let Some(y_abs) = sym_to_abs(y_sym, uchiguri_base)
                    && let Some(k1) = next_non_trivia(cur + 1, body_end)
                    && fn_lines[k1].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::HlInd,
                        })
                    && let Some(k2) = next_non_trivia(k1 + 1, body_end)
                    && fn_lines[k2].item == LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A)))
                    && let Some(k3) = next_non_trivia(k2 + 1, body_end)
                    && fn_lines[k3].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::E,
                            src: Op8::Reg(Reg8::A),
                        })
                    && let Some(k4) = next_non_trivia(k3 + 1, body_end)
                    && fn_lines[k4].item
                        == LirItem::Inst(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::A),
                        })
                    && let Some(k5) = next_non_trivia(k4 + 1, body_end)
                    && fn_lines[k5].item == LirItem::Inst(LirInst::Inc16(Reg16::HL))
                    && let Some(k6) = next_non_trivia(k5 + 1, body_end)
                    && fn_lines[k6].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::C,
                            src: Op8::HlInd,
                        })
                    && let Some(k7) = next_non_trivia(k6 + 1, body_end)
                    && fn_lines[k7].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(Reg8::E),
                        })
                    && let Some(k8) = next_non_trivia(k7 + 1, body_end)
                    && fn_lines[k8].item
                        == LirItem::Inst(LirInst::Alu8 {
                            op: AluOp8::Cp,
                            src: Op8::Reg(Reg8::C),
                        })
                    && let Some(k9) = next_non_trivia(k8 + 1, body_end)
                    && let LirItem::Inst(
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target: skip_lbl,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target: skip_lbl,
                        },
                    ) = &fn_lines[k9].item
                {
                    let h_sym = abs_to_sym(y_abs.wrapping_add(1), uchiguri_base);
                    step_matched = Some((y_sym.clone(), h_sym, k9, skip_lbl.clone()));
                } else if let LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: y_sym,
                }) = &fn_lines[cur].item
                    && let Some(k1) = next_non_trivia(cur + 1, body_end)
                    && fn_lines[k1].item == LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A)))
                    && let Some(k2) = next_non_trivia(k1 + 1, body_end)
                    && fn_lines[k2].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::E,
                            src: Op8::Reg(Reg8::A),
                        })
                    && let Some(k3) = next_non_trivia(k2 + 1, body_end)
                    && fn_lines[k3].item
                        == LirItem::Inst(LirInst::StMem8 {
                            addr: y_sym.clone(),
                            src: Reg8::A,
                        })
                    && let Some(k4) = next_non_trivia(k3 + 1, body_end)
                    && let LirItem::Inst(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: h_sym,
                    }) = &fn_lines[k4].item
                    && let Some(k5) = next_non_trivia(k4 + 1, body_end)
                    && fn_lines[k5].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::C,
                            src: Op8::Reg(Reg8::A),
                        })
                    && let Some(k6) = next_non_trivia(k5 + 1, body_end)
                    && fn_lines[k6].item
                        == LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(Reg8::E),
                        })
                    && let Some(k7) = next_non_trivia(k6 + 1, body_end)
                    && fn_lines[k7].item
                        == LirItem::Inst(LirInst::Alu8 {
                            op: AluOp8::Cp,
                            src: Op8::Reg(Reg8::C),
                        })
                    && let Some(k8) = next_non_trivia(k7 + 1, body_end)
                    && let LirItem::Inst(
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target: skip_lbl,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target: skip_lbl,
                        },
                    ) = &fn_lines[k8].item
                {
                    step_matched = Some((y_sym.clone(), h_sym.clone(), k8, skip_lbl.clone()));
                }

                let Some((y_sym, h_sym, branch_idx, skip_lbl)) = step_matched else {
                    parse_ok = false;
                    break;
                };
                if let Some(ref prev_y) = y_sym_opt
                    && prev_y != &y_sym
                {
                    parse_ok = false;
                    break;
                }
                if let Some(ref prev_h) = h_sym_opt
                    && prev_h != &h_sym
                {
                    parse_ok = false;
                    break;
                }
                y_sym_opt = Some(y_sym.clone());
                h_sym_opt = Some(h_sym.clone());

                let Some(skip_label_idx) = ((branch_idx + 1)..body_end)
                    .find(|&k| matches!(&fn_lines[k].item, LirItem::Label(l) if l == &skip_lbl))
                else {
                    parse_ok = false;
                    break;
                };

                // Validate cold arm `(branch_idx + 1)..skip_label_idx`:
                // - Straight-line (no internal jumps/branches/returns/labels).
                // - Never reads `Y`, never writes `H`, and if it writes `Y`, only via trailing
                //   `xor a; ld (Y), a`.
                let mut cold_zero_y: Option<(usize, usize)> = None;
                let mut cold_ok = true;
                let mut bc_depth: i32 = 0;
                let mut cold_clobbers_c = false;
                let cold_insts: Vec<usize> = ((branch_idx + 1)..skip_label_idx)
                    .filter(|&k| !matches!(fn_lines[k].item, LirItem::Blank | LirItem::Comment(_)))
                    .collect();
                if cold_insts.len() >= 2 {
                    let last = cold_insts[cold_insts.len() - 1];
                    let prev = cold_insts[cold_insts.len() - 2];
                    if fn_lines[prev].item
                        == LirItem::Inst(LirInst::Alu8 {
                            op: AluOp8::Xor,
                            src: Op8::Reg(Reg8::A),
                        })
                        && fn_lines[last].item
                            == LirItem::Inst(LirInst::StMem8 {
                                addr: y_sym.clone(),
                                src: Reg8::A,
                            })
                    {
                        cold_zero_y = Some((prev, last));
                    }
                }
                if cold_zero_y.is_none() {
                    parse_ok = false;
                    break;
                }
                let (zy_xor, zy_st) = cold_zero_y.unwrap();
                for &k in &cold_insts {
                    if k == zy_xor || k == zy_st {
                        continue;
                    }
                    let LirItem::Inst(ref ki) = fn_lines[k].item else {
                        cold_ok = false;
                        break;
                    };
                    match ki {
                        LirInst::Jp { .. }
                        | LirInst::Jr { .. }
                        | LirInst::Djnz(_)
                        | LirInst::Ret(_)
                        | LirInst::Raw(_) => {
                            cold_ok = false;
                            break;
                        }
                        LirInst::Push(Reg16::BC) => bc_depth += 1,
                        LirInst::Pop(Reg16::BC) => bc_depth -= 1,
                        _ => {
                            if bc_depth == 0 && ki.effects().writes.intersects(RegSet::r8(Reg8::C))
                            {
                                cold_clobbers_c = true;
                            }
                        }
                    }
                    // Reject any access to Y or H inside the cold arm (other than trailing zeroing of Y).
                    let touches_yh = match ki {
                        LirInst::LdMem8 { addr, .. }
                        | LirInst::StMem8 { addr, .. }
                        | LirInst::Ld16Mem { addr, .. }
                        | LirInst::St16Mem { addr, .. }
                        | LirInst::Ld16Imm { val: addr, .. } => addr == &y_sym || addr == &h_sym,
                        _ => false,
                    };
                    if touches_yh {
                        cold_ok = false;
                        break;
                    }
                }
                if !cold_ok || bc_depth != 0 {
                    parse_ok = false;
                    break;
                }

                stages.push(Stage {
                    branch_idx,
                    skip_label_idx,
                    store: stage_store,
                    cold_zero_y,
                    cold_clobbers_c,
                });
                p = skip_label_idx + 1;
            }

            if !parse_ok || stages.is_empty() {
                cursor += 1;
                continue;
            }
            let (Some(y_sym), Some(h_sym)) = (y_sym_opt, h_sym_opt) else {
                cursor += 1;
                continue;
            };
            let is_local_unaliased = |sym: &SymExpr| -> bool {
                if is_private_sym(sym) {
                    return true;
                }
                let SymExpr::SymOffset(base, _) = sym else {
                    return false;
                };
                if base != "__aun_ram" {
                    return false;
                }
                let Some(abs) = sym_to_abs(sym, uchiguri_base) else {
                    return false;
                };
                // Reject if any non-HL `Ld16Imm` takes an address in `[abs - 16, abs]`
                // (e.g. passing `&cur` as a call argument).
                !fn_lines.iter().any(|l| {
                    if let LirItem::Inst(LirInst::Ld16Imm { dst, val }) = &l.item
                        && *dst != Reg16::HL
                        && let Some(a) = sym_to_abs(val, uchiguri_base)
                    {
                        a <= abs && abs.wrapping_sub(a) <= 16
                    } else {
                        false
                    }
                })
            };
            if !is_local_unaliased(&y_sym) || !is_local_unaliased(&h_sym) {
                cursor += 1;
                continue;
            }
            // All stages must agree on whether there is a store and its BaseForm.
            let base_form: Option<BaseForm> = stages[0].store.as_ref().map(|(b, _)| b.clone());
            if !stages
                .iter()
                .all(|st| st.store.as_ref().map(|(b, _)| b) == base_form.as_ref())
            {
                cursor += 1;
                continue;
            }
            // Pick at most one private, cold-untouched `V` symbol to promote into `D`.
            let promoted_v: Option<SymExpr> = stages[0].store.as_ref().and_then(|(_, vs)| {
                if !is_private_sym(vs) || vs == &y_sym || vs == &h_sym {
                    return None;
                }
                let cold_writes_v = stages.iter().any(|st| {
                    ((st.branch_idx + 1)..st.skip_label_idx).any(|k| {
                        matches!(
                            &fn_lines[k].item,
                            LirItem::Inst(
                                LirInst::StMem8 { addr, .. }
                                    | LirInst::St16Mem { addr, .. }
                                    | LirInst::Ld16Imm { val: addr, .. }
                            ) if addr == vs
                        )
                    })
                });
                (!cold_writes_v).then(|| vs.clone())
            });

            // Verify exit liveness for registers whose exit values change:
            // `E` (`cur.y`), `C` (`cur.h`), and `A` (`cur.y` after exit writeback) already held
            // those values on hot exit; only `HL` (when used as array cursor) and `D` (when used
            // for `promoted_v`) must be proven dead at `cursor + 1`.
            let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
            let fn_lpos: HashMap<&str, usize> = fn_kinds
                .iter()
                .enumerate()
                .filter_map(|(k, rk)| match rk {
                    RuleKind::Label(lbl) => Some((lbl.as_str(), k)),
                    _ => None,
                })
                .collect();
            let mut exit_check = RegSet::NONE;
            if base_form.is_some() {
                exit_check |= RegSet::r16(Reg16::HL);
            }
            if promoted_v.is_some() {
                exit_check |= RegSet::r8(Reg8::D);
            }
            if exit_check != RegSet::NONE
                && !is_dead_at(
                    &fn_lines,
                    &fn_kinds,
                    fn_lines.len(),
                    &fn_lpos,
                    cursor + 1,
                    exit_check,
                    FlagSet::NONE,
                )
            {
                cursor += 1;
                continue;
            }

            // Build preheader init (inserted right before `hdr`).
            let mut preheader: Vec<LirLine> = Vec::new();
            preheader.push(LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: y_sym.clone(),
            }));
            match &base_form {
                Some(BaseForm::Full16(base_sym)) => {
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    }));
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    }));
                    preheader.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: base_sym.clone(),
                    }));
                    preheader.push(LirLine::from(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    }));
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    }));
                }
                Some(BaseForm::PageLocal { lo, hi }) => {
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    }));
                    if *lo != 0 {
                        preheader.push(LirLine::from(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Imm(*lo),
                        }));
                    }
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    }));
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(*hi),
                    }));
                }
                None => {
                    preheader.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    }));
                }
            }
            preheader.push(LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: h_sym.clone(),
            }));
            preheader.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Reg(Reg8::A),
            }));
            if let Some(ref vs) = promoted_v {
                preheader.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: vs.clone(),
                }));
                preheader.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Reg(Reg8::A),
                }));
            }

            // Build rewritten loop body `(hdr + 1)..body_end`.
            let mut new_body: Vec<LirLine> = Vec::new();
            for st in &stages {
                if let Some((_, ref vs)) = st.store {
                    if promoted_v.as_ref() == Some(vs) {
                        new_body.push(LirLine::from(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::D),
                        }));
                    } else {
                        new_body.push(LirLine::from(LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: vs.clone(),
                        }));
                        new_body.push(LirLine::from(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::A),
                        }));
                    }
                    new_body.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                }
                new_body.push(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::E))));
                new_body.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::E),
                }));
                new_body.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Reg(Reg8::C),
                }));
                new_body.push(fn_lines[st.branch_idx].clone());

                // Emit cold arm without trailing `xor a; ld (Y), a`, then reset `E`, `HL`, `C`, `D`.
                let (zy_xor, zy_st) = st.cold_zero_y.unwrap();
                for (k, line) in fn_lines
                    .iter()
                    .enumerate()
                    .take(st.skip_label_idx)
                    .skip(st.branch_idx + 1)
                {
                    if k == zy_xor || k == zy_st {
                        continue;
                    }
                    new_body.push(line.clone());
                }
                new_body.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Imm(0),
                }));
                match &base_form {
                    Some(BaseForm::Full16(base_sym)) => {
                        new_body.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: base_sym.clone(),
                        }));
                    }
                    Some(BaseForm::PageLocal { lo, hi }) => {
                        new_body.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: SymExpr::Addr((u16::from(*hi) << 8) | u16::from(*lo)),
                        }));
                    }
                    None => {}
                }
                if st.cold_clobbers_c {
                    new_body.push(LirLine::from(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: h_sym.clone(),
                    }));
                    new_body.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A),
                    }));
                }
                if let Some(ref vs) = promoted_v {
                    new_body.push(LirLine::from(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: vs.clone(),
                    }));
                    new_body.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::A),
                    }));
                }
                new_body.push(fn_lines[st.skip_label_idx].clone());
            }

            // Insert exit writeback after `cursor`, splice body, and insert preheader before `hdr`.
            let exit_wb = vec![
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::StMem8 {
                    addr: y_sym,
                    src: Reg8::A,
                }),
            ];
            let new_body_len = new_body.len();
            let old_body_len = body_end - (hdr + 1);
            let pre_len = preheader.len();
            fn_lines.splice((cursor + 1)..(cursor + 1), exit_wb);
            fn_lines.splice((hdr + 1)..body_end, new_body);
            fn_lines.splice(hdr..hdr, preheader);
            cursor = cursor + pre_len + new_body_len + 2 - old_body_len + 1;
        }

        out.extend(fn_lines);
    }
    out
}
