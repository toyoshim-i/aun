//! Final AC79 load/multiply spacing and independent verifier on typed [`Pi32Inst`],
//! after parallel packing and inline asm expansion (#490, #529).

use crate::lir::{self, Gpr, MemAddr, PackKind, Pi32Inst};

fn consumes(inst: &Pi32Inst, hi: Gpr, lo: Gpr) -> bool {
    (inst.reads_mask() & (hi.mask() | lo.mask())) != 0
}

fn overwrites(inst: &Pi32Inst, hi: Gpr, lo: Gpr) -> bool {
    (inst.writes_mask() & (hi.mask() | lo.mask())) != 0
}

fn predicate_boundary(inst: &Pi32Inst) -> Option<bool> {
    match inst {
        Pi32Inst::PredBegin { .. } => Some(true),
        Pi32Inst::PredEnd => Some(false),
        Pi32Inst::Raw(s) => {
            let t = s.split(';').next()?.trim();
            if t.ends_with('{') {
                Some(true)
            } else if t == "}" {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Fill otherwise idle slots by moving a plain load above at most two independent ALU
/// instructions. Never cross a packet, label, or memory op.
fn schedule(insts: &mut [Pi32Inst]) {
    for i in 1..insts.len() {
        if insts[i].wide_mul_pair().is_none() {
            continue;
        }
        let mut j = i - 1;
        if matches!(insts[j].classify_packable(), Some((PackKind::Alu, ..))) && j > 0 {
            j -= 1;
        }
        let Pi32Inst::Load { dst, addr, .. } = insts[j] else {
            continue;
        };
        if matches!(addr, MemAddr::PostInc { .. }) {
            continue;
        }
        let addr_reads = addr.reads_mask();
        while j > 0 && i - j <= 2 {
            let Some((PackKind::Alu, reads, writes)) = insts[j - 1].classify_packable() else {
                break;
            };
            if ((reads | writes) & dst.mask()) != 0 || (writes & addr_reads) != 0 {
                break;
            }
            insts.swap(j - 1, j);
            j -= 1;
        }
    }
}

/// Enforces AC79 wide-multiply load spacing directly on a typed [`Pi32Inst`] stream.
pub(super) fn enforce(insts: &mut Vec<Pi32Inst>) {
    schedule(insts);
    let mut out = Vec::with_capacity(insts.len());
    let mut gap = 0usize;
    let mut pending: Option<(Gpr, Gpr)> = None;
    let mut skipped = Vec::new();

    for inst in insts.drain(..) {
        if let Some(open) = predicate_boundary(&inst) {
            if let Some((_, lo)) = pending.take() {
                out.push(Pi32Inst::Mov { dst: lo, src: lo });
            }
            if open {
                skipped.push(gap);
            } else {
                gap = gap.max(skipped.pop().unwrap_or_default());
            }
        }
        if inst.is_executable() {
            let is_ld = inst.is_load();
            let pair = inst.wide_mul_pair();
            if let Some((hi, lo)) = pending {
                if !is_ld && consumes(&inst, hi, lo) {
                    pending = None;
                } else if is_ld || pair.is_some() || overwrites(&inst, hi, lo) {
                    // Force a real read of the product before another load. A `nop`
                    // after the multiply does not wait for its result on AC79.
                    out.push(Pi32Inst::Mov { dst: lo, src: lo });
                    gap = gap.saturating_sub(1);
                    pending = None;
                }
            }
            if let Some(p) = pair {
                for _ in 0..gap {
                    out.push(Pi32Inst::Nop);
                }
                gap = 0;
                pending = Some(p);
            }
            gap = if is_ld { 2 } else { gap.saturating_sub(1) };
        }
        out.push(inst);
    }
    *insts = out;
}

/// Audits a typed [`Pi32Inst`] stream independently of [`enforce`] for AC79 load/mul64 safety.
pub(crate) fn verify_typed(insts: &[Pi32Inst]) -> Result<(), String> {
    let mut previous = [false; 2];
    let mut pending: Option<(Gpr, Gpr)> = None;
    let mut skipped = Vec::new();
    for (i, inst) in insts.iter().enumerate() {
        if let Some(open) = predicate_boundary(inst) {
            if pending.is_some() {
                return Err(format!(
                    "AC79 unread wide product at predicate boundary on line {}",
                    i + 1
                ));
            }
            if open {
                skipped.push(previous);
            } else if let Some(before) = skipped.pop() {
                previous[0] |= before[0];
                previous[1] |= before[1];
            }
        }
        if !inst.is_executable() {
            continue;
        }
        let is_ld = inst.is_load();
        let pair = inst.wide_mul_pair();
        if let Some((hi, lo)) = pending
            && !is_ld
            && consumes(inst, hi, lo)
        {
            pending = None;
        }
        if (pair.is_some() && (previous.contains(&true) || is_ld))
            || pending.is_some_and(|(hi, lo)| is_ld || overwrites(inst, hi, lo) || pair.is_some())
        {
            return Err(format!(
                "AC79 unsafe load near wide multiply at assembly line {}: {}",
                i + 1,
                inst.format_core()
            ));
        }
        if let Some(p) = pair {
            pending = Some(p);
        }
        previous = [previous[1], is_ld];
    }
    Ok(())
}

/// Audits a final assembly text listing (e.g. from unit tests) by parsing into typed LIR.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn verify(asm: &str) -> Result<(), String> {
    let insts = lir::parse_stream(asm);
    verify_typed(&insts)
}

#[cfg(test)]
pub(super) fn enforce_text(asm: &str) -> String {
    let mut insts = lir::parse_stream(asm);
    enforce(&mut insts);
    let has_tabs = asm.lines().any(|l| l.starts_with('\t'));
    if has_tabs {
        lir::render_stream(&insts, asm.ends_with('\n'))
    } else {
        let mut out = insts
            .iter()
            .map(Pi32Inst::format_core)
            .collect::<Vec<_>>()
            .join("\n");
        if asm.ends_with('\n') {
            out.push('\n');
        }
        out
    }
}
