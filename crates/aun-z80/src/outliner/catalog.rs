use std::collections::{HashMap, HashSet};

use crate::lir::{AluOp8, Cond, ControlFlow, LirInst, LirItem, LirRegion, Op8, Reg8, StackEffect};

use super::{BankSwitch, bank_switch_of, is_outlinable};

/// #865: Recognizes recurring 5-6 B Z80 arithmetic idioms (`neg_hl`, `sat_dec_hl`, `sat_inc_hl`)
/// that are profitable to outline under `--opt size` even when shorter than the generic 7 B cutoff.
pub(super) fn is_size_outlined_idiom(seq: &[LirInst]) -> bool {
    matches!(
        seq,
        // 16-bit HL negate (6 B): xor a; sub l; ld l, a; sbc a, a; sub h; ld h, a
        [
            LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            },
            LirInst::Alu8 {
                op: AluOp8::Sub,
                src: Op8::Reg(Reg8::L),
            },
            LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            },
            LirInst::Alu8 {
                op: AluOp8::Sbc,
                src: Op8::Reg(Reg8::A),
            },
            LirInst::Alu8 {
                op: AluOp8::Sub,
                src: Op8::Reg(Reg8::H),
            },
            LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::A),
            },
        ] |
        // Saturating byte decrement via (hl) (5 B): ld a, (hl); sub 1; adc a, 0; ld (hl), a
        [
            LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            },
            LirInst::Alu8 {
                op: AluOp8::Sub,
                src: Op8::Imm(1),
            },
            LirInst::Alu8 {
                op: AluOp8::Adc,
                src: Op8::Imm(0),
            },
            LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            },
        ] |
        // Saturating byte increment via (hl) (5 B): ld a, (hl); add a, 1; sbc a, 0; ld (hl), a
        [
            LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            },
            LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Imm(1),
            },
            LirInst::Alu8 {
                op: AluOp8::Sbc,
                src: Op8::Imm(0),
            },
            LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            },
        ]
    )
}

/// #859: Deduplicates identical compiler-synthesized `__aun_sldi_*` strided-LDI loops within a
/// single Resident or Overlay blob under `OptGoal::Size`, extracting one shared
/// `{helper_prefix}sldi_{id}` subroutine and replacing each site with `call`.
pub(super) fn deduplicate_sldi_loops(
    items: &mut Vec<LirItem>,
    protected_fns: &HashSet<String>,
    helper_prefix: &str,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    if let Some(a) = annots.as_deref_mut() {
        a.resize(items.len(), crate::superopt::Annot::default());
    }
    // Find all `AsmBegin; [ld bc, imm]; Label(__aun_sldi_*); <body...>; dec a; jr nz, <lbl>; AsmEnd` spans.
    type SldiKey = (Option<LirInst>, Vec<LirInst>);
    let mut groups: HashMap<SldiKey, Vec<(usize, usize)>> = HashMap::new();
    let mut order: Vec<SldiKey> = Vec::new();
    let mut cur_fn: Option<String> = None;
    let mut i = 0usize;
    while i < items.len() {
        if let LirItem::Label(l) = &items[i]
            && !crate::peephole::is_intra_fn_label(l, cur_fn.as_deref())
        {
            cur_fn = Some(l.clone());
        }
        if items[i] != LirItem::Region(LirRegion::AsmBegin) {
            i += 1;
            continue;
        }
        if cur_fn
            .as_deref()
            .is_some_and(|fn_name| super::is_protected_fn_label(fn_name, protected_fns))
        {
            i += 1;
            continue;
        }
        let begin_idx = i;
        let mut j = i + 1;
        while j < items.len() && matches!(items[j], LirItem::Blank | LirItem::Comment(_)) {
            j += 1;
        }
        let mut pre_inst: Option<LirInst> = None;
        if let Some(LirItem::Inst(
            inst @ LirInst::Ld16Imm {
                dst: crate::lir::Reg16::BC,
                ..
            },
        )) = items.get(j)
        {
            pre_inst = Some(inst.clone());
            j += 1;
            while j < items.len() && matches!(items[j], LirItem::Blank | LirItem::Comment(_)) {
                j += 1;
            }
        }
        let Some(LirItem::Label(lbl)) = items.get(j) else {
            i += 1;
            continue;
        };
        if !lbl.starts_with("__aun_sldi_") {
            i += 1;
            continue;
        }
        let lbl = lbl.clone();
        j += 1;
        let mut body: Vec<LirInst> = Vec::new();
        let mut matched_end: Option<usize> = None;
        while j < items.len() {
            match &items[j] {
                LirItem::Blank | LirItem::Comment(_) => {
                    j += 1;
                }
                LirItem::Inst(LirInst::Jr {
                    cond: Some(Cond::NZ),
                    target,
                }) if *target == lbl => {
                    if matches!(body.last(), Some(LirInst::Dec8(Op8::Reg(Reg8::A)))) {
                        let mut k = j + 1;
                        while k < items.len()
                            && matches!(items[k], LirItem::Blank | LirItem::Comment(_))
                        {
                            k += 1;
                        }
                        if items.get(k) == Some(&LirItem::Region(LirRegion::AsmEnd)) {
                            matched_end = Some(k);
                        }
                    }
                    break;
                }
                LirItem::Inst(inst) => {
                    body.push(inst.clone());
                    j += 1;
                }
                _ => break,
            }
        }
        if let Some(end_idx) = matched_end
            && body.len() >= 2
        {
            let key = (pre_inst, body);
            if !groups.contains_key(&key) {
                order.push(key.clone());
            }
            groups.entry(key).or_default().push((begin_idx, end_idx));
            i = end_idx + 1;
        } else {
            i += 1;
        }
    }

    // Select profitable groups (net bytes saved > 0).
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    let mut helpers: Vec<LirItem> = Vec::new();
    let mut sldi_id = 0usize;
    for key in order {
        let sites = &groups[&key];
        let count = sites.len();
        if count < 2 {
            continue;
        }
        let (pre_inst, body) = key;
        let pre_bytes = pre_inst.as_ref().map_or(0, LirInst::byte_len);
        let loop_bytes: usize = pre_bytes + body.iter().map(LirInst::byte_len).sum::<usize>() + 2; // +2 for `jr nz`
        let saved = (count * loop_bytes) as isize - (count * 3 + loop_bytes + 1) as isize;
        if saved <= 0 {
            continue;
        }
        let helper_name = format!("{helper_prefix}sldi_{sldi_id}");
        sldi_id += 1;
        for &(s, e) in sites {
            replacements.push((s, e, helper_name.clone()));
        }
        helpers.push(LirItem::Blank);
        helpers.push(LirItem::Label(helper_name.clone()));
        let loop_target = if let Some(pre) = pre_inst {
            let lp_lbl = format!("{helper_name}_lp");
            helpers.push(LirItem::Inst(pre));
            helpers.push(LirItem::Label(lp_lbl.clone()));
            lp_lbl
        } else {
            helper_name
        };
        for inst in body {
            helpers.push(LirItem::Inst(inst));
        }
        helpers.push(LirItem::Inst(LirInst::Jr {
            cond: Some(Cond::NZ),
            target: loop_target,
        }));
        helpers.push(LirItem::Inst(LirInst::Ret(None)));
    }
    if replacements.is_empty() {
        return 0;
    }
    replacements.sort_by_key(|&(s, _, _)| s);
    let mut next_items: Vec<LirItem> = Vec::with_capacity(items.len() + helpers.len());
    let mut next_annots: Option<Vec<crate::superopt::Annot>> = annots
        .as_deref()
        .map(|_| Vec::with_capacity(items.len() + helpers.len()));
    let mut cur = 0usize;
    for (s, e, helper_name) in replacements {
        next_items.extend_from_slice(&items[cur..s]);
        if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
            na.extend_from_slice(&a[cur..s]);
        }
        next_items.push(LirItem::Inst(LirInst::Call {
            cond: None,
            target: helper_name,
        }));
        if let Some(na) = next_annots.as_mut() {
            na.push(crate::superopt::Annot::default());
        }
        cur = e + 1;
    }
    next_items.extend_from_slice(&items[cur..]);
    if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
        na.extend_from_slice(&a[cur..]);
    }
    next_items.extend(helpers);
    if let Some(na) = next_annots.as_mut() {
        na.resize(next_items.len(), crate::superopt::Annot::default());
    }
    *items = next_items;
    if let (Some(na), Some(a)) = (next_annots, annots) {
        *a = na;
    }
    sldi_id
}

/// An already-emitted outliner helper from Resident, an ancestor overlay, or a co-resident
/// primary overlay blob that descendant/secondary blobs can call at 0 B helper cost (#853).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalOutliner {
    pub sym: String,
    pub seq: Vec<LirInst>,
}

/// Extracts reusable `__aun_out_*` helper bodies from already-compiled LIR `items` (#853).
/// Excludes inline-arg helpers (`{helper_prefix}ia_*`), fallthrough helpers, and any helper
/// whose body contains non-outlinable instructions or unbalanced SP adjustments.
pub fn extract_outliner_catalog(
    items: &[LirItem],
    helper_prefix: &str,
    forbidden_calls: &HashSet<String>,
) -> Vec<ExternalOutliner> {
    let ia_prefix = format!("{helper_prefix}ia_");
    let mut out = Vec::new();
    let mut seen_seqs: HashSet<Vec<LirInst>> = HashSet::new();
    let mut i = 0usize;
    while i < items.len() {
        let LirItem::Label(ref lbl) = items[i] else {
            i += 1;
            continue;
        };
        if !lbl.starts_with(helper_prefix) || lbl.starts_with(&ia_prefix) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        let mut seq: Vec<LirInst> = Vec::new();
        let mut depth: i32 = 0;
        let mut af_parity = false;
        let mut gpr_parity = false;
        let mut ok = false;
        while j < items.len() {
            match &items[j] {
                LirItem::Blank | LirItem::Comment(_) => {
                    j += 1;
                }
                LirItem::Inst(LirInst::Ret(None)) => {
                    ok = depth == 0 && !af_parity && !gpr_parity && !seq.is_empty();
                    j += 1;
                    break;
                }
                LirItem::Inst(LirInst::Jp { cond: None, target }) => {
                    if depth == 0
                        && !af_parity
                        && !gpr_parity
                        && !target.starts_with("__aun_out_")
                        && !target.starts_with("__aun_jt_")
                        && !target.starts_with('.')
                        && !forbidden_calls.contains(target.as_str())
                    {
                        seq.push(LirInst::Call {
                            cond: None,
                            target: target.clone(),
                        });
                        ok = true;
                    }
                    j += 1;
                    break;
                }
                LirItem::Inst(inst) => {
                    if !is_outlinable(inst, forbidden_calls) {
                        break;
                    }
                    let effects = inst.effects();
                    if matches!(inst, LirInst::Call { .. }) && (af_parity || gpr_parity) {
                        break;
                    }
                    match bank_switch_of(effects) {
                        BankSwitch::None => {}
                        BankSwitch::Af => af_parity = !af_parity,
                        BankSwitch::Gpr => gpr_parity = !gpr_parity,
                    }
                    let delta = if effects.flow != ControlFlow::Next {
                        Some(0)
                    } else {
                        match effects.stack {
                            StackEffect::Adjust(d) => Some(-i32::from(d)),
                            StackEffect::Assign
                            | StackEffect::Unknown
                            | StackEffect::ConditionalAdjust(_) => None,
                        }
                    };
                    let Some(d) = delta else {
                        break;
                    };
                    depth += d;
                    if depth < 0 || seq.len() >= 16 {
                        break;
                    }
                    seq.push(inst.clone());
                    j += 1;
                }
                _ => break,
            }
        }
        if ok && seq.len() >= 2 && seq.len() <= 16 {
            let seq_bytes: usize = seq.iter().map(LirInst::byte_len).sum();
            if seq_bytes >= 4 && seen_seqs.insert(seq.clone()) {
                out.push(ExternalOutliner {
                    sym: lbl.clone(),
                    seq,
                });
            }
        }
        i = j.max(i + 1);
    }
    out
}
