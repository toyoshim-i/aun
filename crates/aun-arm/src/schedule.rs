//! Cortex-M33 (RP2350) post-peephole basic-block latency scheduler (#632, #726)
//! operating directly on typed [`crate::lir::ArmInst`].
//!
//! Schedules straight-line instruction regions using hardware-measured Cortex-M33 /
//! RP2350 latencies:
//! - **Early-source shifted operands (`lsl`/`lsr #4..#31`, `asr`/`ror`/`rrx`)**: `+1` RAW latency.
//! - **Multiply latency**: `mul`, `smull`, `umull`, `mla`, `mls`, `smlal`, `umlal`, `smmul`,
//!   `smmla`, `smulwb`/`smlawb`, `smulbb`/`bt`/`tb`/`tt` results have `+1` cycle latency.
//! - **Load latency**: `ldr*` results have `+1` cycle latency for data uses and `+2` cycles
//!   when consumed as an address base or index register.
//! - **Saturation forwarding**: `usat`/`ssat` results forward with `0` extra latency.
//!
//! Regions are strictly separated at labels, branches, calls, `it*` blocks (all 1..=4 slots),
//! stack/special ops, inline `asm!`, and unknown instructions. A region is reordered *only*
//! when the scheduled order strictly reduces simulated RP2350 execution cycles.

use crate::lir::{ArmAddr, ArmInst, ArmReg, BfOp};
use std::cmp::Reverse;

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemClass {
    /// Uchiguri state-frame access `[r9, #off]`.
    FrameSlot { off: i32, size: u32 },
    /// Constant-offset access `[rBase, #off]` (not writeback).
    BaseImm { base: u8, off: i32, size: u32 },
    /// Indexed, writeback, or otherwise unanalyzed memory access.
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemAccess {
    None,
    Load(MemClass),
    Store(MemClass),
}

#[derive(Clone, Copy)]
struct SchedInsn {
    uses: u16,
    defs: u16,
    addr_regs: u16,
    load_data_reg: Option<u8>,
    prod_extra: u8,
    needs_early_sources: bool,
    reads_flags: bool,
    writes_flags: bool,
    mem: MemAccess,
}

/// Classifies a typed [`ArmInst`] into a [`SchedInsn`], or `None` if it is a scheduling
/// barrier (label, branch, call, `it*`, predicated op, `cmp`/`tst`, stack/special op,
/// inline `asm!`, or mentions `sp`/`pc`).
fn classify_sched_insn(inst: &ArmInst) -> Option<SchedInsn> {
    if inst.is_predicated() {
        return None;
    }
    let reject_sp_pc = |mask: u16| (mask & (ArmReg::SP.mask() | ArmReg::PC.mask())) != 0;

    match *inst {
        ArmInst::Mem {
            op,
            reg,
            ref addr,
            cond: None,
        } => {
            if !reg.is_sched_gp() || reject_sp_pc(addr.addr_regs_mask()) {
                return None;
            }
            let size = op.size_bytes();
            let addr_regs = addr.addr_regs_mask();
            let mut uses = addr_regs;
            let mut defs = addr.writeback_mask();
            let needs_early_sources = addr.needs_early_sources();
            let mem_class = match *addr {
                ArmAddr::BaseImm { base, off, .. } => {
                    if base == ArmReg::R9 {
                        MemClass::FrameSlot { off, size }
                    } else {
                        MemClass::BaseImm {
                            base: base.0,
                            off,
                            size,
                        }
                    }
                }
                ArmAddr::PreIdx { .. } | ArmAddr::PostIdx { .. } | ArmAddr::BaseReg { .. } => {
                    MemClass::Unknown
                }
            };
            if op.is_load() {
                defs |= reg.mask();
                Some(SchedInsn {
                    uses,
                    defs,
                    addr_regs,
                    load_data_reg: Some(reg.0),
                    prod_extra: 1,
                    needs_early_sources,
                    reads_flags: false,
                    writes_flags: false,
                    mem: MemAccess::Load(mem_class),
                })
            } else {
                uses |= reg.mask();
                Some(SchedInsn {
                    uses,
                    defs,
                    addr_regs,
                    load_data_reg: None,
                    prod_extra: 0,
                    needs_early_sources,
                    reads_flags: false,
                    writes_flags: false,
                    mem: MemAccess::Store(mem_class),
                })
            }
        }
        ArmInst::Sat {
            dst,
            src,
            shift,
            cond: None,
            ..
        } => {
            if !dst.is_sched_gp() || !src.is_sched_gp() {
                return None;
            }
            Some(SchedInsn {
                uses: src.mask(),
                defs: dst.mask(),
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: shift.is_some_and(|s| s.needs_early_sources()),
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        ArmInst::WideMul {
            op,
            rd_lo,
            rd_hi,
            rn,
            rm,
            cond: None,
        } => {
            let defs = rd_lo.mask() | rd_hi.mask();
            let uses = rn.mask() | rm.mask() | if op.is_acc() { defs } else { 0 };
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 1,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        ArmInst::Mul4 {
            op,
            dst,
            rn,
            rm,
            ra,
            cond: None,
        } if op.is_schedulable_mac() => {
            let uses = rn.mask() | rm.mask() | ra.mask();
            let defs = dst.mask();
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 1,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        ArmInst::Mul3 {
            op,
            dst,
            lhs,
            rhs,
            shift: None,
            cond: None,
        } if op.is_schedulable_mul() => {
            let uses = lhs.mask() | rhs.mask();
            let defs = dst.mask();
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: op.prod_extra_latency(),
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        ArmInst::Dp {
            op,
            dst,
            lhs,
            rhs,
            set_flags,
            cond: None,
        } => {
            let uses = lhs.mask() | rhs.uses_mask();
            let defs = dst.mask();
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: rhs.needs_early_sources(),
                reads_flags: op.reads_flags(),
                writes_flags: set_flags,
                mem: MemAccess::None,
            })
        }
        ArmInst::Shift {
            op: crate::lir::ShiftOp::Lsl | crate::lir::ShiftOp::Lsr | crate::lir::ShiftOp::Asr,
            dst,
            lhs,
            amt,
            set_flags,
            cond: None,
        } => {
            let uses = lhs.mask() | amt.uses_mask();
            let defs = dst.mask();
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: set_flags,
                mem: MemAccess::None,
            })
        }
        ArmInst::Mov {
            dst,
            src,
            set_flags,
            cond: None,
        } => {
            let uses = src.uses_mask();
            let defs = dst.mask();
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: set_flags,
                mem: MemAccess::None,
            })
        }
        ArmInst::Mvn {
            dst,
            src,
            set_flags,
            cond: None,
        } if !src.needs_early_sources() => {
            let uses = src.uses_mask();
            let defs = dst.mask();
            if reject_sp_pc(uses | defs) {
                return None;
            }
            Some(SchedInsn {
                uses,
                defs,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: set_flags,
                mem: MemAccess::None,
            })
        }
        ArmInst::Movw {
            dst, cond: None, ..
        } if dst.is_sched_gp() => Some(SchedInsn {
            uses: 0,
            defs: dst.mask(),
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 0,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        }),
        ArmInst::Movt {
            dst, cond: None, ..
        } if dst.is_sched_gp() => Some(SchedInsn {
            uses: dst.mask(), // preserves lower 16 bits
            defs: dst.mask(),
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 0,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        }),
        ArmInst::Ext {
            dst,
            src,
            cond: None,
            ..
        } if dst.is_sched_gp() && src.is_sched_gp() => Some(SchedInsn {
            uses: src.mask(),
            defs: dst.mask(),
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 0,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        }),
        ArmInst::BitField {
            op,
            dst,
            src,
            cond: None,
            ..
        } if dst.is_sched_gp() && src.is_sched_gp() => {
            let uses = match op {
                BfOp::Bfi => dst.mask() | src.mask(),
                BfOp::Ubfx | BfOp::Sbfx => src.mask(),
            };
            Some(SchedInsn {
                uses,
                defs: dst.mask(),
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        _ => None,
    }
}

fn intervals_disjoint(off1: i32, sz1: u32, off2: i32, sz2: u32) -> bool {
    let end1 = i64::from(off1) + i64::from(sz1);
    let end2 = i64::from(off2) + i64::from(sz2);
    end1 <= i64::from(off2) || end2 <= i64::from(off1)
}

fn mem_must_order(a: MemAccess, b: MemAccess, i: usize, j: usize, insns: &[SchedInsn]) -> bool {
    match (a, b) {
        (MemAccess::None, _) | (_, MemAccess::None) => false,
        (MemAccess::Load(_), MemAccess::Load(_)) => false,
        (MemAccess::Store(_), MemAccess::Store(_)) => true,
        (MemAccess::Load(c1), MemAccess::Store(c2))
        | (MemAccess::Store(c1), MemAccess::Load(c2)) => match (c1, c2) {
            (
                MemClass::FrameSlot { off: o1, size: s1 },
                MemClass::FrameSlot { off: o2, size: s2 },
            ) => !intervals_disjoint(o1, s1, o2, s2),
            (
                MemClass::BaseImm {
                    base: b1,
                    off: o1,
                    size: s1,
                },
                MemClass::BaseImm {
                    base: b2,
                    off: o2,
                    size: s2,
                },
            ) if b1 == b2 => {
                let base_bit = 1u16 << b1;
                let base_modified = insns[i..=j].iter().any(|ins| (ins.defs & base_bit) != 0);
                base_modified || !intervals_disjoint(o1, s1, o2, s2)
            }
            _ => true,
        },
    }
}

fn raw_latency(prod: &SchedInsn, cons: &SchedInsn) -> u8 {
    let overlap = prod.defs & cons.uses;
    if overlap == 0 {
        return 1;
    }
    let prod_extra = if let Some(rt) = prod.load_data_reg
        && (overlap & (1u16 << rt)) != 0
    {
        if (cons.addr_regs & (1u16 << rt)) != 0 {
            2
        } else {
            1
        }
    } else {
        prod.prod_extra
    };
    let cons_extra = u8::from(cons.needs_early_sources);
    (1 + prod_extra + cons_extra).min(3)
}

type DagAdj = Vec<Vec<(usize, u8)>>;

fn build_dag(insns: &[SchedInsn]) -> (DagAdj, DagAdj) {
    let n = insns.len();
    let mut succs: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];

    for i in 0..n {
        for j in (i + 1)..n {
            let a = &insns[i];
            let b = &insns[j];
            let mut lat: Option<u8> = None;

            if (a.defs & b.uses) != 0 {
                let l = raw_latency(a, b);
                lat = Some(lat.map_or(l, |cur| cur.max(l)));
            }
            if (a.uses & b.defs) != 0 || (a.defs & b.defs) != 0 {
                lat = Some(lat.map_or(1, |cur| cur.max(1)));
            }
            if (a.writes_flags && (b.reads_flags || b.writes_flags))
                || (a.reads_flags && b.writes_flags)
            {
                lat = Some(lat.map_or(1, |cur| cur.max(1)));
            }
            if mem_must_order(a.mem, b.mem, i, j, insns) {
                lat = Some(lat.map_or(1, |cur| cur.max(1)));
            }

            if let Some(l) = lat {
                succs[i].push((j, l));
                preds[j].push((i, l));
            }
        }
    }
    (succs, preds)
}

fn simulate_cycles(order: &[usize], preds: &[Vec<(usize, u8)>]) -> u32 {
    let n = order.len();
    let mut issue_cycle = vec![0u32; n];
    let mut cur = 0u32;
    for &u in order {
        let mut ready = cur;
        for &(p, lat) in &preds[u] {
            ready = ready.max(issue_cycle[p] + u32::from(lat));
        }
        issue_cycle[u] = ready;
        cur = ready + 1;
    }
    cur
}

fn schedule_region(insns: &[SchedInsn]) -> Option<Vec<usize>> {
    let n = insns.len();
    if !(3..=96).contains(&n) {
        return None;
    }
    let (succs, preds) = build_dag(insns);
    if !succs.iter().any(|s| s.iter().any(|&(_, l)| l > 1)) {
        return None;
    }

    let orig: Vec<usize> = (0..n).collect();
    let orig_cycles = simulate_cycles(&orig, &preds);
    if orig_cycles <= n as u32 {
        return None;
    }

    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let mut h = 0u32;
        for &(j, lat) in &succs[i] {
            h = h.max(u32::from(lat) + height[j]);
        }
        height[i] = h;
    }

    let max_out_lat: Vec<u8> = succs
        .iter()
        .map(|s| s.iter().map(|&(_, l)| l).max().unwrap_or(0))
        .collect();

    let mut rem_preds: Vec<usize> = preds.iter().map(Vec::len).collect();
    let mut ready_at = vec![0u32; n];
    let mut scheduled = vec![false; n];
    let mut out = Vec::with_capacity(n);
    let mut cycle = 0u32;
    let mut prev_was_mem = false;

    while out.len() < n {
        let mut avail: Vec<usize> = (0..n)
            .filter(|&i| !scheduled[i] && rem_preds[i] == 0)
            .collect();
        if avail.is_empty() {
            return None;
        }
        let stall_free: Vec<usize> = avail
            .iter()
            .copied()
            .filter(|&i| ready_at[i] <= cycle)
            .collect();
        let mem_bonus =
            |i: usize| -> u8 { u8::from(prev_was_mem && !matches!(insns[i].mem, MemAccess::None)) };
        let chosen = if !stall_free.is_empty() {
            stall_free
                .into_iter()
                .max_by_key(|&i| (height[i], max_out_lat[i], mem_bonus(i), Reverse(i)))
                .unwrap()
        } else {
            let min_ready = avail.iter().map(|&i| ready_at[i]).min().unwrap();
            cycle = min_ready;
            avail.retain(|&i| ready_at[i] == min_ready);
            avail
                .into_iter()
                .max_by_key(|&i| (height[i], max_out_lat[i], mem_bonus(i), Reverse(i)))
                .unwrap()
        };

        scheduled[chosen] = true;
        prev_was_mem = !matches!(insns[chosen].mem, MemAccess::None);
        out.push(chosen);
        for &(j, lat) in &succs[chosen] {
            ready_at[j] = ready_at[j].max(cycle + u32::from(lat));
            rem_preds[j] -= 1;
        }
        cycle += 1;
    }

    let new_cycles = simulate_cycles(&out, &preds);
    if new_cycles < orig_cycles {
        Some(out)
    } else {
        None
    }
}

/// Schedules straight-line basic-block regions of a single typed [`ArmInst`] function (#632, #726).
pub(crate) fn schedule_function_lir(fn_insts: Vec<ArmInst>) -> Vec<ArmInst> {
    let mut out: Vec<ArmInst> = Vec::with_capacity(fn_insts.len());
    let mut i = 0usize;
    let mut skip_it = 0usize;
    let mut in_asm = false;

    while i < fn_insts.len() {
        match &fn_insts[i] {
            ArmInst::InlineAsmBegin(_) => {
                in_asm = true;
                out.push(fn_insts[i].clone());
                i += 1;
                continue;
            }
            ArmInst::InlineAsmEnd(_) => {
                in_asm = false;
                out.push(fn_insts[i].clone());
                i += 1;
                continue;
            }
            _ if in_asm => {
                out.push(fn_insts[i].clone());
                i += 1;
                continue;
            }
            _ => {}
        }

        if skip_it > 0 {
            let is_body = !fn_insts[i].is_trivia() && fn_insts[i].label_name().is_none();
            out.push(fn_insts[i].clone());
            if is_body {
                skip_it -= 1;
            }
            i += 1;
            continue;
        }

        let it_slots = fn_insts[i].it_slot_count();
        if it_slots > 0 {
            skip_it = it_slots;
            out.push(fn_insts[i].clone());
            i += 1;
            continue;
        }

        // Collect a maximal straight-line schedulable region.
        let region_start = i;
        let mut parsed: Vec<SchedInsn> = Vec::new();
        while i < fn_insts.len() {
            if let Some(ins) = classify_sched_insn(&fn_insts[i]) {
                parsed.push(ins);
                i += 1;
            } else {
                break;
            }
        }
        if parsed.is_empty() {
            out.push(fn_insts[i].clone());
            i += 1;
            continue;
        }
        if let Some(order) = schedule_region(&parsed) {
            for idx in order {
                out.push(fn_insts[region_start + idx].clone());
            }
        } else {
            out.extend(fn_insts[region_start..i].iter().cloned());
        }
    }
    out
}

/// Runs the Cortex-M33 RP2350 latency-aware scheduler on a typed [`ArmInst`] stream in parallel.
#[cfg(test)]
pub(crate) fn schedule_cortex_m33_lir(insts: Vec<ArmInst>) -> Vec<ArmInst> {
    let units = crate::lir::split_fn_units(insts);
    aun_ir::lir_opt::run_parallel_fn_peephole("arm::schedule", units, schedule_function_lir)
}

/// Runs the Cortex-M33 RP2350 latency-aware scheduler on an assembly text listing (#632).
#[cfg(test)]
pub(crate) fn schedule_cortex_m33_loops(asm: &str) -> String {
    if asm.is_empty() {
        return String::new();
    }
    let insts = crate::lir::parse_stream(asm);
    let scheduled = schedule_cortex_m33_lir(insts);
    crate::lir::render_stream(&scheduled, asm.ends_with('\n'))
}

/// Counts RP2350 stall cycles in a straight-line instruction sequence (for tests/diagnostics).
#[cfg(test)]
pub(crate) fn count_region_stalls(asm_snippet: &str) -> u32 {
    let parsed: Vec<SchedInsn> = crate::lir::parse_stream(asm_snippet)
        .iter()
        .filter_map(classify_sched_insn)
        .collect();
    if parsed.len() < 2 {
        return 0;
    }
    let (_, preds) = build_dag(&parsed);
    let order: Vec<usize> = (0..parsed.len()).collect();
    let cycles = simulate_cycles(&order, &preds);
    cycles.saturating_sub(parsed.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue632_hides_usat_to_lsl16_stall_with_store_in_single_channel_sdm() {
        let asm = "\
// fn sdm_1ch [r9_vals: 0..0]
__sdm_1ch_0:
__sdm_1ch_0__bb1:
    add r0, r4, r6, lsl #1
    sub r0, r0, r7
    usat r3, #7, r0, asr #16
    sub r7, r0, r3, lsl #16
    strh r3, [r2], #2
    add r11, r11, #1
    cmp r11, #24
    blo __sdm_1ch_0__bb1
    bx lr
";
        let before_stalls = count_region_stalls(
            "add r0, r4, r6, lsl #1\n\
             sub r0, r0, r7\n\
             usat r3, #7, r0, asr #16\n\
             sub r7, r0, r3, lsl #16\n\
             strh r3, [r2], #2\n\
             add r11, r11, #1",
        );
        assert_eq!(
            before_stalls, 2,
            "expected 2 stalls (sub->usat and usat->sub lsl #16)"
        );

        let out = schedule_cortex_m33_loops(asm);
        let body: String = out
            .lines()
            .filter(|l| {
                l.starts_with("    ")
                    && !l.contains("cmp ")
                    && !l.contains("blo ")
                    && !l.contains("bx ")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let after_stalls = count_region_stalls(&body);
        assert_eq!(
            after_stalls, 0,
            "issue #632: both shift>=4 stalls should be hidden by strh and add r11:\n{out}"
        );
        let usat_pos = out.find("usat r3, #7, r0, asr #16").unwrap();
        let sub_pos = out.find("sub r7, r0, r3, lsl #16").unwrap();
        let strh_pos = out.find("strh r3, [r2], #2").unwrap();
        assert!(
            strh_pos > usat_pos && strh_pos < sub_pos,
            "expected strh between usat and sub lsl #16:\n{out}"
        );
    }

    #[test]
    fn issue632_interleaves_dual_channel_sdm_to_zero_stalls() {
        let asm = "\
// fn swap_lr_sram [r9_vals: 32..155]
__swap_lr_sram_0:
__swap_lr_sram_0__bb18:
__swap_lr_sram_0__bb19:
    add r3, r11, r5, lsl #1
    sub r3, r3, r7
    usat r2, #7, r3, asr #16
    add r1, r12, r6, lsl #1
    sub r1, r1, r8
    usat r0, #7, r1, asr #16
    sub r7, r3, r2, lsl #16
    orr r3, r2, r0, lsl #16
    str r3, [r4, #0]
    add r3, r11, r7, lsl #1
    sub r3, r3, r5
    usat r2, #7, r3, asr #16
    sub r8, r1, r0, lsl #16
    add r1, r12, r8, lsl #1
    sub r1, r1, r6
    usat r0, #7, r1, asr #16
    sub r5, r3, r2, lsl #16
    sub r6, r1, r0, lsl #16
    orr r2, r2, r0, lsl #16
    str r2, [r4, #4]
    add r10, r10, #1
    add r4, r4, #8
    cmp r10, #12
    blo __swap_lr_sram_0__bb18
    bx lr
";
        let out = schedule_cortex_m33_loops(asm);
        let body: String = out
            .lines()
            .filter(|l| {
                l.starts_with("    ")
                    && !l.contains("cmp ")
                    && !l.contains("blo ")
                    && !l.contains("bx ")
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            count_region_stalls(&body),
            0,
            "issue #632: dual-channel SDM loop must schedule to 0 RP2350 stalls:\n{out}"
        );
    }

    #[test]
    fn issue632_hides_ldr_data_and_addr_and_mul_latencies() {
        let asm = "\
// fn filter_loop [r9_vals: 0..0]
__filter_loop_0:
__filter_loop_0__bb1:
    ldr r0, [r4, #0]
    add r0, r0, r5
    ldr r1, [r4, #4]
    mul r2, r1, r6
    add r7, r7, r2
    add r4, r4, #8
    subs r8, r8, #1
    bne __filter_loop_0__bb1
    bx lr
";
        let out = schedule_cortex_m33_loops(asm);
        let body: String = out
            .lines()
            .filter(|l| l.starts_with("    ") && !l.contains("bne ") && !l.contains("bx "))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            count_region_stalls(&body),
            0,
            "issue #632: ldr and mul latencies should be hidden:\n{out}"
        );

        let ptr_chase_stalls = count_region_stalls("ldr r0, [r0, #0]\nldr r1, [r0, #4]");
        assert_eq!(ptr_chase_stalls, 2, "ldr->addr must model +2 stall cycles");

        let small_shift_stalls = count_region_stalls(
            "add r0, r1, r2\nadd r3, r4, r0, lsl #3\nlsl r5, r3, #16\nadd r6, r6, r5",
        );
        assert_eq!(small_shift_stalls, 0);
    }

    #[test]
    fn issue632_preserves_flags_aliasing_stores_and_it_blocks() {
        let alias_asm = "\
// fn alias_loop [r9_vals: 0..0]
__alias_loop_0:
__alias_loop_0__bb1:
    ldr r0, [r4, #0]
    str r1, [r5, #0]
    ldr r2, [r6, #0]
    add r0, r0, r2
    subs r8, r8, #1
    bne __alias_loop_0__bb1
    bx lr
";
        let out = schedule_cortex_m33_loops(alias_asm);
        let str_pos = out.find("str r1, [r5, #0]").unwrap();
        let ldr2_pos = out.find("ldr r2, [r6, #0]").unwrap();
        assert!(
            str_pos < ldr2_pos,
            "may-alias load must not hoist past store:\n{out}"
        );

        let it_asm = "\
// fn it_loop [r9_vals: 0..0]
__it_loop_0:
__it_loop_0__bb1:
    ldr r0, [r4, #0]
    cmp r0, #0
    ite lt
    movlt r0, #0
    movge r0, #1
    add r7, r7, r0
    subs r8, r8, #1
    bne __it_loop_0__bb1
    bx lr
";
        let out_it = schedule_cortex_m33_loops(it_asm);
        assert!(
            out_it.contains("    ite lt\n    movlt r0, #0\n    movge r0, #1\n"),
            "IT block must remain intact:\n{out_it}"
        );

        let adc_asm = "\
// fn adc_loop [r9_vals: 0..0]
__adc_loop_0:
__adc_loop_0__bb1:
    ldr r0, [r4, #0]
    adds r6, r6, r0
    ldr r1, [r4, #4]
    adc r7, r7, r1
    subs r8, r8, #1
    bne __adc_loop_0__bb1
    bx lr
";
        let out_adc = schedule_cortex_m33_loops(adc_asm);
        let adds_pos = out_adc.find("adds r6, r6, r0").unwrap();
        let adc_pos = out_adc.find("adc r7, r7, r1").unwrap();
        let subs_pos = out_adc.find("subs r8, r8, #1").unwrap();
        assert!(
            adds_pos < adc_pos && adc_pos < subs_pos,
            "adds->adc->subs flag ordering must be preserved:\n{out_adc}"
        );
    }

    #[test]
    fn issue726_schedules_lr_address_use_and_straight_line_functions() {
        let lr_asm = "\
// fn render_voice_mix_ramp [r9_vals: 0..320]
render_voice_mix_ramp:
    ldr r1, [r9, #268]
    ldrsh r3, [r1, r8, lsl #1]
    add r5, r5, lr
    bx lr
";
        let out_lr = schedule_cortex_m33_loops(lr_asm);
        let p_ldr1 = out_lr.find("ldr r1, [r9, #268]").unwrap();
        let p_add = out_lr
            .find("add r5, r5, r14")
            .or_else(|| out_lr.find("add r5, r5, lr"))
            .unwrap();
        let p_ldrsh = out_lr.find("ldrsh r3, [r1, r8, lsl #1]").unwrap();
        assert!(
            p_ldr1 < p_add && p_add < p_ldrsh,
            "issue #726: add r5, r5, lr must fill ldr->ldrsh address-use stall:\n{out_lr}"
        );

        let straight_asm = "\
// fn output_mix_block [r9_vals: 0..0]
output_mix_block:
    ldr r3, [r7, #128]
    add r3, r3, r4
    add r5, r5, #1
    str r3, [r7, #128]
    bx lr
";
        let out_st = schedule_cortex_m33_loops(straight_asm);
        let p_ldr = out_st.find("ldr r3, [r7, #128]").unwrap();
        let p_indep = out_st.find("add r5, r5, #1").unwrap();
        let p_use = out_st.find("add r3, r3, r4").unwrap();
        assert!(
            p_ldr < p_indep && p_indep < p_use,
            "issue #726: independent add r5, r5, #1 must fill load-use stall in non-loop BB:\n{out_st}"
        );
    }
}
