//! Consecutive static byte access `HL` pointer chaining (`ld hl, sym; ld r/(hl), ...; inc/dec hl`).

use super::*;

#[derive(Debug, Clone)]
enum ChainOpKind {
    /// `LoadMem8(a); Mov8(dst, a)` -> `LoadInd8 { dst, base: ptr, disp: 0 }`
    LoadMove { dst: VReg },
    /// `LoadMem8(a); [Mov8(r, a);] Alu8 { op, dst, lhs, rhs: VReg(r|a) }` -> `Alu8 { ..., rhs: Ind { base: ptr, disp: 0 } }`
    LoadAlu {
        op: AluOp8,
        dst: Option<VReg>,
        lhs: VReg,
    },
    /// `LoadMem8(dst)` -> `LoadInd8 { dst, base: ptr, disp: 0 }`
    LoadDirect { dst: VReg },
    /// `Const8(a, imm); StoreMem8(a)` -> `StoreInd8 { base: ptr, disp: 0, src: Imm(imm) }`
    StoreConst { imm: u8 },
    /// `Mov8(a, src); StoreMem8(a)` -> `StoreInd8 { base: ptr, disp: 0, src: VReg(src) }`
    StoreMove { src: VReg },
    /// `Const16(b, sym); RmwInd(b)` -> `RmwInd { base: ptr }`
    Rmw { op: MemRmw },
    /// `StoreMem8(src)` -> `StoreInd8 { base: ptr, disp: 0, src: VReg(src) }`
    StoreDirect { src: VReg },
}

#[derive(Debug, Clone)]
struct ChainOp {
    start: usize,
    end: usize,
    addr: SymExpr,
    base: SymBase,
    off: i32,
    direct_bytes: u32,
    direct_tstates: u32,
    chained_bytes: u32,
    chained_tstates: u32,
    kind: ChainOpKind,
}

fn is_fixed_hl_half(cls: RegClass) -> bool {
    matches!(
        cls,
        RegClass::Fixed8(PhysReg8::H | PhysReg8::L | PhysReg8::HAlt | PhysReg8::LAlt)
    )
}

/// Chains contiguous runs of `>= 2` static byte accesses (`LoadMem8`/`StoreMem8` and their
/// adjacent `Mov8`/`Const8`/`Alu8` consumers/producers) sharing a symbol base within `±2` bytes
/// onto an `Hl16` cursor (`ld hl, sym; ld r/(hl), ...; inc/dec hl`).
pub(super) fn chain_consecutive_static_byte_ops(func: &mut VmirFunction, size_mode: bool) {
    fuse_const_byte_stores(func);
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let nb = func.blocks.len();
    let mut constants: HashMap<VReg, u8> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let VmirInst::Const8 { dst, val } = *inst
            && defs[dst.0 as usize] == 1
        {
            constants.insert(dst, val);
        }
    }

    for bi in 0..nb {
        let n = func.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        // 1. Parse block instructions into candidate `ChainOp` spans.
        // Track whether `A` already holds constant `k` from a preceding `Const8; StoreMem8`
        // sequence so repeated stores of the same constant are priced at their true post-peephole
        // direct cost (3B / 13T for `ld (nn), a`) rather than over-counting `ld a, k` (5B / 20T).
        let mut ops: Vec<ChainOp> = Vec::new();
        let mut prev_const_a: Option<u8> = None;
        let mut in_volatile = 0usize;
        let mut i = 0usize;
        while i < n {
            let insts = &func.blocks[bi].insts;
            match &insts[i] {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    prev_const_a = None;
                    i += 1;
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    prev_const_a = None;
                    i += 1;
                    continue;
                }
                _ if in_volatile > 0 => {
                    prev_const_a = None;
                    i += 1;
                    continue;
                }
                _ => {}
            }
            let mut next_const_a: Option<u8> = None;
            let matched = match &insts[i] {
                VmirInst::LoadMem8 { dst: a, addr } => {
                    let (base, off) = split_sym_expr(addr);
                    // LoadMem8(a); Mov8(r, a); Alu8(lhs, r)
                    if i + 2 < n
                        && let VmirInst::Mov8 { dst: r, src: a2 } = insts[i + 1]
                        && a2 == *a
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                        && let VmirInst::Alu8 {
                            op,
                            dst: alu_dst,
                            lhs,
                            rhs: VOp8::VReg(r2),
                        } = insts[i + 2]
                        && r2 == r
                        && lhs != r
                        && uses[r.0 as usize] == 1
                        && defs[r.0 as usize] == 1
                    {
                        Some(ChainOp {
                            start: i,
                            end: i + 3,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 5,
                            direct_tstates: 21,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadAlu {
                                op,
                                dst: alu_dst,
                                lhs,
                            },
                        })
                    } else if i + 1 < n
                        && let VmirInst::Alu8 {
                            op,
                            dst: alu_dst,
                            lhs,
                            rhs: VOp8::VReg(a2),
                        } = insts[i + 1]
                        && a2 == *a
                        && lhs != *a
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                    {
                        Some(ChainOp {
                            start: i,
                            end: i + 2,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 4,
                            direct_tstates: 17,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadAlu {
                                op,
                                dst: alu_dst,
                                lhs,
                            },
                        })
                    } else if i + 1 < n
                        && let VmirInst::Mov8 { dst: r, src: a2 } = insts[i + 1]
                        && a2 == *a
                        && r != *a
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                        && !is_fixed_hl_half(func.vregs[r.0 as usize].class)
                    {
                        Some(ChainOp {
                            start: i,
                            end: i + 2,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 4,
                            direct_tstates: 17,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadMove { dst: r },
                        })
                    } else if !is_fixed_hl_half(func.vregs[a.0 as usize].class) {
                        Some(ChainOp {
                            start: i,
                            end: i + 1,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 3,
                            direct_tstates: 13,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadDirect { dst: *a },
                        })
                    } else {
                        None
                    }
                }
                VmirInst::Const8 { dst: a, val: imm }
                    if i + 1 < n
                        && matches!(
                            &insts[i + 1],
                            VmirInst::StoreMem8 { src, .. } if src == a
                        )
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1 =>
                {
                    let VmirInst::StoreMem8 { addr, .. } = &insts[i + 1] else {
                        unreachable!()
                    };
                    let (base, off) = split_sym_expr(addr);
                    let same_const = prev_const_a == Some(*imm);
                    next_const_a = Some(*imm);
                    Some(ChainOp {
                        start: i,
                        end: i + 2,
                        addr: addr.clone(),
                        base,
                        off,
                        direct_bytes: if same_const { 3 } else { 5 },
                        direct_tstates: if same_const { 13 } else { 20 },
                        chained_bytes: 2,
                        chained_tstates: 10,
                        kind: ChainOpKind::StoreConst { imm: *imm },
                    })
                }
                VmirInst::Mov8 { dst: a, src }
                    if i + 1 < n
                        && matches!(
                            &insts[i + 1],
                            VmirInst::StoreMem8 { src: s2, .. } if s2 == a
                        )
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                        && !is_fixed_hl_half(func.vregs[src.0 as usize].class) =>
                {
                    let VmirInst::StoreMem8 { addr, .. } = &insts[i + 1] else {
                        unreachable!()
                    };
                    let (base, off) = split_sym_expr(addr);
                    Some(ChainOp {
                        start: i,
                        end: i + 2,
                        addr: addr.clone(),
                        base,
                        off,
                        direct_bytes: 4,
                        direct_tstates: 17,
                        chained_bytes: 1,
                        chained_tstates: 7,
                        kind: ChainOpKind::StoreMove { src: *src },
                    })
                }
                VmirInst::StoreMem8 { addr, src }
                    if !is_fixed_hl_half(func.vregs[src.0 as usize].class) =>
                {
                    next_const_a = constants.get(src).copied();
                    let (base, off) = split_sym_expr(addr);
                    Some(ChainOp {
                        start: i,
                        end: i + 1,
                        addr: addr.clone(),
                        base,
                        off,
                        direct_bytes: 3,
                        direct_tstates: 13,
                        chained_bytes: 1,
                        chained_tstates: 7,
                        kind: ChainOpKind::StoreDirect { src: *src },
                    })
                }
                VmirInst::Const16 { dst, val }
                    if uses[dst.0 as usize] == 1 && defs[dst.0 as usize] == 1 =>
                {
                    let (base, off) = split_sym_expr(val);
                    match insts.get(i + 1) {
                        Some(&VmirInst::RmwInd {
                            op,
                            base: b,
                            disp: 0,
                        }) if b == *dst => {
                            let (bytes, tstates) =
                                if op.writes_flags() { (1, 11) } else { (2, 15) };
                            Some(ChainOp {
                                start: i,
                                end: i + 2,
                                addr: val.clone(),
                                base,
                                off,
                                direct_bytes: 3 + bytes,
                                direct_tstates: 10 + tstates,
                                chained_bytes: bytes,
                                chained_tstates: tstates,
                                kind: ChainOpKind::Rmw { op },
                            })
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            prev_const_a = next_const_a;
            if let Some(op) = matched {
                i = op.end;
                ops.push(op);
            } else {
                i += 1;
            }
        }

        if ops.len() < 2 {
            continue;
        }

        // 2. Partition `ops` into contiguous runs sharing `base` with `|delta| <= 2`.
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        let mut rstart = 0usize;
        while rstart < ops.len() {
            let mut rend = rstart + 1;
            while rend < ops.len() {
                let prev = &ops[rend - 1];
                let cur = &ops[rend];
                let contiguous = prev.end == cur.start;
                let same_base = prev.base == cur.base;
                let delta = cur.off - prev.off;
                let abs_safe = prev.base != SymBase::Abs
                    || (prev.off + delta >= 0 && prev.off + delta <= 0xFFFF);
                if contiguous && same_base && (-2..=2).contains(&delta) && abs_safe {
                    rend += 1;
                } else {
                    break;
                }
            }
            if rend - rstart >= 2 {
                let run = &ops[rstart..rend];
                let gpr_move_count = run
                    .iter()
                    .filter(|o| {
                        matches!(
                            o.kind,
                            ChainOpKind::LoadMove { .. } | ChainOpKind::StoreMove { .. }
                        )
                    })
                    .count();
                // Keep direct `ld r, (hl)` / `ld (hl), r` for <= 3 GPR moves (fits comfortably
                // alongside `HL` without constraining shadow-bank freedom); for >= 4 GPR moves,
                // route through `Acc8` (`ld a, (hl); ld r, a`) so values remain free to color into
                // either Main or Shadow GPRs.
                let via_acc = gpr_move_count >= 4;
                let extra_b = if via_acc { gpr_move_count as u32 } else { 0 };
                let extra_t = if via_acc {
                    (gpr_move_count as u32) * 4
                } else {
                    0
                };
                let direct_bytes: u32 = run.iter().map(|o| o.direct_bytes).sum();
                let direct_tstates: u32 = run.iter().map(|o| o.direct_tstates).sum();
                let steps: u32 = run
                    .windows(2)
                    .map(|w| (w[1].off - w[0].off).unsigned_abs())
                    .sum();
                let chained_bytes =
                    3 + steps + extra_b + run.iter().map(|o| o.chained_bytes).sum::<u32>();
                let chained_tstates =
                    10 + 6 * steps + extra_t + run.iter().map(|o| o.chained_tstates).sum::<u32>();
                let profitable = if size_mode {
                    chained_bytes < direct_bytes
                } else {
                    (chained_bytes < direct_bytes && chained_tstates <= direct_tstates)
                        || (chained_bytes <= direct_bytes && chained_tstates < direct_tstates)
                };
                if profitable {
                    runs.push((rstart, rend, via_acc));
                }
            }
            rstart = rend;
        }

        if runs.is_empty() {
            continue;
        }

        // 3. Materialize rewritten block instructions with fresh `Hl16` cursors.
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut cursor = 0usize;
        for (rs, re, via_acc) in runs {
            let run = &ops[rs..re];
            let span_start = run[0].start;
            let span_end = run[run.len() - 1].end;
            new_insts.extend_from_slice(&old_insts[cursor..span_start]);

            let mut ptr = func.new_vreg(RegClass::Hl16);
            new_insts.push(VmirInst::Const16 {
                dst: ptr,
                val: run[0].addr.clone(),
            });
            for (k, op) in run.iter().enumerate() {
                if k > 0 {
                    let delta = op.off - run[k - 1].off;
                    if delta > 0 {
                        for _ in 0..delta {
                            let next = func.new_vreg(RegClass::Hl16);
                            new_insts.push(VmirInst::Inc16 {
                                dst: next,
                                src: ptr,
                            });
                            ptr = next;
                        }
                    } else if delta < 0 {
                        for _ in 0..(-delta) {
                            let next = func.new_vreg(RegClass::Hl16);
                            new_insts.push(VmirInst::Dec16 {
                                dst: next,
                                src: ptr,
                            });
                            ptr = next;
                        }
                    }
                }
                match op.kind {
                    ChainOpKind::LoadMove { dst } if via_acc => {
                        let tmp = func.new_vreg(RegClass::Acc8);
                        new_insts.push(VmirInst::LoadInd8 {
                            dst: tmp,
                            base: ptr,
                            disp: 0,
                        });
                        new_insts.push(VmirInst::Mov8 { dst, src: tmp });
                    }
                    ChainOpKind::LoadMove { dst } | ChainOpKind::LoadDirect { dst } => {
                        new_insts.push(VmirInst::LoadInd8 {
                            dst,
                            base: ptr,
                            disp: 0,
                        });
                    }
                    ChainOpKind::LoadAlu { op: aop, dst, lhs } => {
                        new_insts.push(VmirInst::Alu8 {
                            op: aop,
                            dst,
                            lhs,
                            rhs: VOp8::Ind { base: ptr, disp: 0 },
                        });
                    }
                    ChainOpKind::Rmw { op } => new_insts.push(VmirInst::RmwInd {
                        op,
                        base: ptr,
                        disp: 0,
                    }),
                    ChainOpKind::StoreConst { imm } => {
                        new_insts.push(VmirInst::StoreInd8 {
                            base: ptr,
                            disp: 0,
                            src: VOp8::Imm(imm),
                        });
                    }
                    ChainOpKind::StoreMove { src } if via_acc => {
                        let tmp = func.new_vreg(RegClass::Acc8);
                        new_insts.push(VmirInst::Mov8 { dst: tmp, src });
                        new_insts.push(VmirInst::StoreInd8 {
                            base: ptr,
                            disp: 0,
                            src: VOp8::VReg(tmp),
                        });
                    }
                    ChainOpKind::StoreMove { src } | ChainOpKind::StoreDirect { src } => {
                        new_insts.push(VmirInst::StoreInd8 {
                            base: ptr,
                            disp: 0,
                            src: VOp8::VReg(src),
                        });
                    }
                }
            }
            cursor = span_end;
        }
        new_insts.extend_from_slice(&old_insts[cursor..]);
        func.blocks[bi].insts = new_insts;
    }
}

/// Fuses two constant byte stores to adjacent static addresses into `ld hl, nn; ld (addr), hl`.
/// Equal constants stay separate when a neighbor stores the same value through `A`.
fn fuse_const_byte_stores(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let once = |v: VReg| uses[v.0 as usize] == 1 && defs[v.0 as usize] == 1;
    for bi in 0..func.blocks.len() {
        let insts = &func.blocks[bi].insts;
        let store = |i: usize| match insts.get(i..i + 2)? {
            [
                VmirInst::Const8 { dst, val },
                VmirInst::StoreMem8 { addr, src },
            ] if dst == src && once(*dst) => Some((*val, split_sym_expr(addr), addr)),
            _ => None,
        };
        let mut pairs = Vec::new();
        let mut volatile = 0usize;
        let mut i = 0;
        while i < insts.len() {
            match insts[i] {
                VmirInst::VolatileBegin => volatile += 1,
                VmirInst::VolatileEnd => volatile = volatile.saturating_sub(1),
                _ => {}
            }
            if volatile == 0
                && let (Some((a, (base_a, off_a), addr_a)), Some((b, (base_b, off_b), addr_b))) =
                    (store(i), store(i + 2))
                && base_a == base_b
                && (off_b - off_a).abs() == 1
                && (a != b
                    || !(i >= 2 && store(i - 2).is_some_and(|s| s.0 == a)
                        || store(i + 4).is_some_and(|s| s.0 == a)))
            {
                let (lo, hi, addr) = if off_a < off_b {
                    (a, b, addr_a)
                } else {
                    (b, a, addr_b)
                };
                pairs.push((i, u16::from_le_bytes([lo, hi]), addr.clone()));
                i += 4;
            } else {
                i += 1;
            }
        }
        for (i, val, addr) in pairs.into_iter().rev() {
            let word = func.new_vreg(RegClass::Hl16);
            func.blocks[bi].insts.splice(
                i..i + 4,
                [
                    VmirInst::Const16 {
                        dst: word,
                        val: SymExpr::Addr(val),
                    },
                    VmirInst::StoreMem16 { addr, src: word },
                ],
            );
        }
    }
}
