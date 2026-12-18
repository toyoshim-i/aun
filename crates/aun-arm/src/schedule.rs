//! Cortex-M33 (RP2350) post-peephole basic-block latency scheduler (#632).
//!
//! Schedules straight-line instruction regions inside hot loop bodies using
//! hardware-measured Cortex-M33 / RP2350 latencies:
//!
//! - **Early-source shifted operands (`lsl #4..#31`, `lsr #4..#31`, `asr #1..#31`, `ror #1..#31`)**:
//!   instructions with an inline register operand shifted by `>= 4` (or any `asr`/`ror`)
//!   require all source registers 1 cycle earlier (`+1` RAW latency). Shifts of `lsl`/`lsr #1..#3`
//!   and standalone shift instructions (`lsl rD, rN, #16`) do not stall.
//! - **Multiply latency**: `mul`, `smull`, `umull`, `mla`, `mls`, `smlal`, `umlal`, `smmul`,
//!   `smmla`, `smulwb`/`smlawb`, `smulbb`/`bt`/`tb`/`tt` results have `+1` cycle latency.
//! - **Load latency**: `ldr`/`ldrh`/`ldrb`/`ldrsh`/`ldrsb` results have `+1` cycle latency
//!   for data uses and `+2` cycles when consumed as an address base or index register.
//! - **Saturation forwarding**: `usat`/`ssat` results forward with `0` extra latency.
//!
//! Regions are strictly separated at labels, branches, calls, `it*` blocks, stack/special
//! ops, and unknown instructions. A region is reordered *only* when the scheduled order
//! strictly reduces simulated RP2350 execution cycles.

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

fn parse_gp_reg(tok: &str) -> Option<u8> {
    match tok.trim() {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        "r4" => Some(4),
        "r5" => Some(5),
        "r6" => Some(6),
        "r7" => Some(7),
        "r8" => Some(8),
        "r9" | "sb" => Some(9),
        "r10" | "sl" => Some(10),
        "r11" | "fp" => Some(11),
        "r12" | "ip" => Some(12),
        "r14" | "lr" => Some(14),
        _ => None,
    }
}

fn parse_imm_i32(tok: &str) -> Option<i32> {
    let s = tok.trim().strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok().map(|v| v as i32)
    } else {
        s.parse::<i32>().ok()
    }
}

/// Returns `true` if a barrel-shifter suffix (e.g. `lsl #16`, `asr #1`, `lsr #4`)
/// triggers the RP2350 Cortex-M33 early-source (+1 cycle) requirement.
fn shift_needs_early_sources(shift_tok: &str) -> bool {
    let mut it = shift_tok.split_whitespace();
    let Some(kind) = it.next() else {
        return false;
    };
    let kind_lc = kind.to_ascii_lowercase();
    let amt = it.next().and_then(parse_imm_i32);
    match kind_lc.as_str() {
        "lsl" | "lsr" => amt.is_some_and(|k| k >= 4),
        "asr" | "ror" => amt.is_none_or(|k| k >= 1),
        "rrx" => true,
        _ => false,
    }
}

/// Splits an instruction's operand list by top-level commas (not inside `[...]`).
fn split_operands(ops: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in ops.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(ops[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = ops[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Parses a single ARM Thumb-2 assembly line into a [`SchedInsn`], or `None` if it is a
/// barrier (label, branch, call, `it*`, stack op, `cmp`/`tst`, special/unknown op, or
/// touches `sp`/`lr`/`pc`).
fn parse_sched_insn(line: &str) -> Option<SchedInsn> {
    let t = line.trim();
    if t.is_empty()
        || t.starts_with("//")
        || t.starts_with('@')
        || t.starts_with('.')
        || t.ends_with(':')
    {
        return None;
    }
    // Strip trailing comment if any.
    let code = t.split('@').next().unwrap_or(t).trim();
    let (raw_mn, ops_str) = code.split_once(char::is_whitespace)?;
    let mn_base = raw_mn.split('.').next().unwrap_or(raw_mn);
    let mn = mn_base.to_ascii_lowercase();
    let ops = split_operands(ops_str);
    if ops.is_empty() {
        return None;
    }

    // Never schedule across branches, calls, IT blocks, comparisons, stack ops, or special regs.
    if matches!(
        mn.as_str(),
        "b" | "bl"
            | "bx"
            | "blx"
            | "cbz"
            | "cbnz"
            | "cmp"
            | "cmn"
            | "tst"
            | "teq"
            | "push"
            | "pop"
            | "ldm"
            | "ldmia"
            | "stm"
            | "stmia"
            | "svc"
            | "dsb"
            | "isb"
            | "dmb"
            | "wfi"
            | "wfe"
            | "sev"
            | "nop"
            | "mrs"
            | "msr"
            | "cpsid"
            | "cpsie"
    ) || mn.starts_with("it")
    {
        return None;
    }

    // Reject anything mentioning `sp`, `pc`, `r13`, `r15` (`lr`/`r14` is a GP reg inside straight-line BBs).
    for op in &ops {
        for word in op.split(|c: char| !c.is_ascii_alphanumeric()) {
            if matches!(
                word.to_ascii_lowercase().as_str(),
                "sp" | "pc" | "r13" | "r15"
            ) {
                return None;
            }
        }
    }

    // Load / Store family.
    if matches!(
        mn.as_str(),
        "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb" | "str" | "strh" | "strb"
    ) {
        let is_load = mn.starts_with("ldr");
        let size: u32 = match mn.as_str() {
            "ldrb" | "ldrsb" | "strb" => 1,
            "ldrh" | "ldrsh" | "strh" => 2,
            _ => 4,
        };
        let rt = parse_gp_reg(ops[0])?;
        if ops.len() < 2 || ops.len() > 3 {
            return None;
        }
        let bracket = ops[1].trim();
        let pre_wb = bracket.ends_with("]!");
        let post_wb = ops.len() == 3;
        let inner = if pre_wb {
            bracket.strip_prefix('[')?.strip_suffix("]!")?
        } else {
            bracket.strip_prefix('[')?.strip_suffix(']')?
        };
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        let base = parse_gp_reg(parts[0])?;
        let mut addr_regs = 1u16 << base;
        let mut uses = addr_regs;
        let mut defs = 0u16;
        let mut mem_class = MemClass::Unknown;
        let mut needs_early_sources = false;

        if post_wb {
            // `ldr/str Rt, [Rn], #step`: modifies `Rn`.
            if parts.len() != 1 || parse_imm_i32(ops[2]).is_none() {
                return None;
            }
            defs |= 1u16 << base;
        } else if pre_wb {
            if parts.len() != 2 || parse_imm_i32(parts[1]).is_none() {
                return None;
            }
            defs |= 1u16 << base;
        } else {
            match parts.len() {
                1 => {
                    mem_class = if base == 9 {
                        MemClass::FrameSlot { off: 0, size }
                    } else {
                        MemClass::BaseImm { base, off: 0, size }
                    };
                }
                2 => {
                    if let Some(off) = parse_imm_i32(parts[1]) {
                        mem_class = if base == 9 {
                            MemClass::FrameSlot { off, size }
                        } else {
                            MemClass::BaseImm { base, off, size }
                        };
                    } else if let Some(idx) = parse_gp_reg(parts[1]) {
                        addr_regs |= 1u16 << idx;
                        uses |= 1u16 << idx;
                    } else {
                        return None;
                    }
                }
                3 => {
                    let idx = parse_gp_reg(parts[1])?;
                    addr_regs |= 1u16 << idx;
                    uses |= 1u16 << idx;
                    if shift_needs_early_sources(parts[2]) {
                        needs_early_sources = true;
                    }
                }
                _ => return None,
            }
        }

        if is_load {
            defs |= 1u16 << rt;
            return Some(SchedInsn {
                uses,
                defs,
                addr_regs,
                load_data_reg: Some(rt),
                prod_extra: 1,
                needs_early_sources,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::Load(mem_class),
            });
        } else {
            uses |= 1u16 << rt;
            return Some(SchedInsn {
                uses,
                defs,
                addr_regs,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::Store(mem_class),
            });
        }
    }

    // Saturation: `usat/ssat Rd, #imm, Rn [, lsl/asr #sh]`
    if matches!(mn.as_str(), "usat" | "ssat") {
        if ops.len() < 3 || ops.len() > 4 {
            return None;
        }
        let rd = parse_gp_reg(ops[0])?;
        parse_imm_i32(ops[1])?;
        let rn = parse_gp_reg(ops[2])?;
        let early = ops.get(3).is_some_and(|s| shift_needs_early_sources(s));
        return Some(SchedInsn {
            uses: 1u16 << rn,
            defs: 1u16 << rd,
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 0, // USAT/SSAT results forward without stall on RP2350.
            needs_early_sources: early,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        });
    }

    // 64-bit long multiplies: `smull/umull/smlal/umlal RdLo, RdHi, Rn, Rm`
    if matches!(mn.as_str(), "smull" | "umull" | "smlal" | "umlal") {
        if ops.len() != 4 {
            return None;
        }
        let rdlo = parse_gp_reg(ops[0])?;
        let rdhi = parse_gp_reg(ops[1])?;
        let rn = parse_gp_reg(ops[2])?;
        let rm = parse_gp_reg(ops[3])?;
        let is_acc = mn == "smlal" || mn == "umlal";
        let defs = (1u16 << rdlo) | (1u16 << rdhi);
        let uses = (1u16 << rn) | (1u16 << rm) | if is_acc { defs } else { 0 };
        return Some(SchedInsn {
            uses,
            defs,
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 1,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        });
    }

    // 4-operand multiply-accumulate: `mla/mls/smmla/smlawb/smlawt/smlabb/bt/tb/tt Rd, Rn, Rm, Ra`
    if matches!(
        mn.as_str(),
        "mla" | "mls" | "smmla" | "smlawb" | "smlawt" | "smlabb" | "smlabt" | "smlatb" | "smlatt"
    ) {
        if ops.len() != 4 {
            return None;
        }
        let rd = parse_gp_reg(ops[0])?;
        let rn = parse_gp_reg(ops[1])?;
        let rm = parse_gp_reg(ops[2])?;
        let ra = parse_gp_reg(ops[3])?;
        return Some(SchedInsn {
            uses: (1u16 << rn) | (1u16 << rm) | (1u16 << ra),
            defs: 1u16 << rd,
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 1,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        });
    }

    // 3-operand multiplies: `mul/smmul/smulwb/smulwt/smulbb/bt/tb/tt Rd, Rn, Rm`
    if matches!(
        mn.as_str(),
        "mul" | "smmul" | "smulwb" | "smulwt" | "smulbb" | "smulbt" | "smultb" | "smultt"
    ) {
        if ops.len() != 3 {
            return None;
        }
        let rd = parse_gp_reg(ops[0])?;
        let rn = parse_gp_reg(ops[1])?;
        let rm = parse_gp_reg(ops[2])?;
        return Some(SchedInsn {
            uses: (1u16 << rn) | (1u16 << rm),
            defs: 1u16 << rd,
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 1,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: false,
            mem: MemAccess::None,
        });
    }

    // Data-processing 3-operand (with optional 4th shift operand).
    if matches!(
        mn.as_str(),
        "add"
            | "adds"
            | "adc"
            | "adcs"
            | "sub"
            | "subs"
            | "sbc"
            | "sbcs"
            | "rsb"
            | "rsbs"
            | "and"
            | "ands"
            | "orr"
            | "orrs"
            | "eor"
            | "eors"
            | "bic"
            | "bics"
            | "orn"
            | "orns"
    ) {
        if ops.len() < 3 || ops.len() > 4 {
            return None;
        }
        let rd = parse_gp_reg(ops[0])?;
        let rn = parse_gp_reg(ops[1])?;
        let mut uses = 1u16 << rn;
        let mut early = false;
        if let Some(rm) = parse_gp_reg(ops[2]) {
            uses |= 1u16 << rm;
            if let Some(sh) = ops.get(3) {
                early = shift_needs_early_sources(sh);
            }
        } else if ops.len() == 3 && parse_imm_i32(ops[2]).is_some() {
            // Immediate operand: no early-source penalty.
        } else {
            return None;
        }
        let reads_flags = matches!(mn.as_str(), "adc" | "adcs" | "sbc" | "sbcs");
        let writes_flags = mn.ends_with('s');
        return Some(SchedInsn {
            uses,
            defs: 1u16 << rd,
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 0,
            needs_early_sources: early,
            reads_flags,
            writes_flags,
            mem: MemAccess::None,
        });
    }

    // Standalone shifts: `lsl/lsr/asr Rd, Rn, #imm | Rm` (0 extra latency on RP2350).
    if matches!(
        mn.as_str(),
        "lsl" | "lsls" | "lsr" | "lsrs" | "asr" | "asrs"
    ) {
        if ops.len() != 3 {
            return None;
        }
        let rd = parse_gp_reg(ops[0])?;
        let rn = parse_gp_reg(ops[1])?;
        let mut uses = 1u16 << rn;
        if let Some(rm) = parse_gp_reg(ops[2]) {
            uses |= 1u16 << rm;
        } else if parse_imm_i32(ops[2]).is_none() {
            return None;
        }
        return Some(SchedInsn {
            uses,
            defs: 1u16 << rd,
            addr_regs: 0,
            load_data_reg: None,
            prod_extra: 0,
            needs_early_sources: false,
            reads_flags: false,
            writes_flags: mn.ends_with('s'),
            mem: MemAccess::None,
        });
    }

    // Moves, sign/zero extend, bitfield extract/insert.
    match mn.as_str() {
        "mov" | "movs" | "mvn" | "mvns" => {
            if ops.len() != 2 {
                return None;
            }
            let rd = parse_gp_reg(ops[0])?;
            let uses = if let Some(rm) = parse_gp_reg(ops[1]) {
                1u16 << rm
            } else if parse_imm_i32(ops[1]).is_some() {
                0
            } else {
                return None;
            };
            Some(SchedInsn {
                uses,
                defs: 1u16 << rd,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: mn.ends_with('s'),
                mem: MemAccess::None,
            })
        }
        "movw" => {
            if ops.len() != 2 {
                return None;
            }
            let rd = parse_gp_reg(ops[0])?;
            Some(SchedInsn {
                uses: 0,
                defs: 1u16 << rd,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        "movt" => {
            if ops.len() != 2 {
                return None;
            }
            let rd = parse_gp_reg(ops[0])?;
            Some(SchedInsn {
                uses: 1u16 << rd, // preserves lower 16 bits
                defs: 1u16 << rd,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        "uxtb" | "uxth" | "sxtb" | "sxth" => {
            if ops.len() != 2 {
                return None;
            }
            let rd = parse_gp_reg(ops[0])?;
            let rm = parse_gp_reg(ops[1])?;
            Some(SchedInsn {
                uses: 1u16 << rm,
                defs: 1u16 << rd,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        "ubfx" | "sbfx" => {
            if ops.len() != 4 {
                return None;
            }
            let rd = parse_gp_reg(ops[0])?;
            let rn = parse_gp_reg(ops[1])?;
            Some(SchedInsn {
                uses: 1u16 << rn,
                defs: 1u16 << rd,
                addr_regs: 0,
                load_data_reg: None,
                prod_extra: 0,
                needs_early_sources: false,
                reads_flags: false,
                writes_flags: false,
                mem: MemAccess::None,
            })
        }
        "bfi" => {
            if ops.len() != 4 {
                return None;
            }
            let rd = parse_gp_reg(ops[0])?;
            let rn = parse_gp_reg(ops[1])?;
            Some(SchedInsn {
                uses: (1u16 << rd) | (1u16 << rn),
                defs: 1u16 << rd,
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
        // Never reorder stores relative to one another (preserves SRAM/MMIO store order).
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

/// Builds the dependency DAG and simulates execution cycles for a given order.
fn build_dag(insns: &[SchedInsn]) -> (DagAdj, DagAdj) {
    let n = insns.len();
    let mut succs: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];

    for i in 0..n {
        for j in (i + 1)..n {
            let a = &insns[i];
            let b = &insns[j];
            let mut lat: Option<u8> = None;

            // RAW register dependency (carries hardware latency).
            if (a.defs & b.uses) != 0 {
                let l = raw_latency(a, b);
                lat = Some(lat.map_or(l, |cur| cur.max(l)));
            }
            // WAR / WAW register dependencies (1 cycle in-order).
            if (a.uses & b.defs) != 0 || (a.defs & b.defs) != 0 {
                lat = Some(lat.map_or(1, |cur| cur.max(1)));
            }
            // APSR flag dependencies.
            if (a.writes_flags && (b.reads_flags || b.writes_flags))
                || (a.reads_flags && b.writes_flags)
            {
                lat = Some(lat.map_or(1, |cur| cur.max(1)));
            }
            // Memory aliasing / store ordering.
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

/// Simulates the RP2350 cycle count of issuing instructions in `order`.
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

/// Runs critical-path list scheduling on `insns`. Returns `Some(order)` iff `order`
/// strictly reduces the simulated RP2350 cycle count compared to the original sequence.
fn schedule_region(insns: &[SchedInsn]) -> Option<Vec<usize>> {
    let n = insns.len();
    if !(3..=96).contains(&n) {
        return None;
    }
    let (succs, preds) = build_dag(insns);

    // Quick check: if there are no latency > 1 edges, original order is already stall-free.
    if !succs.iter().any(|s| s.iter().any(|&(_, l)| l > 1)) {
        return None;
    }

    let orig: Vec<usize> = (0..n).collect();
    let orig_cycles = simulate_cycles(&orig, &preds);
    if orig_cycles <= n as u32 {
        return None;
    }

    // Longest weighted path to end of region.
    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let mut h = 0u32;
        for &(j, lat) in &succs[i] {
            h = h.max(u32::from(lat) + height[j]);
        }
        height[i] = h;
    }

    // Does `i` feed an immediate latency > 1 edge? Starting high-latency chains earlier
    // opens more independent shadows for dual-chain interleaving.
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

/// Schedules straight-line basic-block regions of a single function (#632, #726).
fn schedule_function_lines(fn_lines: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(fn_lines.len());
    let mut i = 0usize;
    let mut skip_it = 0usize;
    let mut in_asm = false;

    while i < fn_lines.len() {
        if crate::codegen::inline_asm::step_inline_asm_state(fn_lines[i], &mut in_asm) {
            out.push(fn_lines[i].to_string());
            i += 1;
            continue;
        }
        let t = fn_lines[i].trim();
        if skip_it > 0 {
            out.push(fn_lines[i].to_string());
            if !t.is_empty() && !t.starts_with("//") && !t.ends_with(':') {
                skip_it -= 1;
            }
            i += 1;
            continue;
        }
        // Detect Thumb-2 `it*` block and preserve its 1..4 predicated instructions untouched.
        if let Some((raw_mn, _)) = t.split_once(char::is_whitespace) {
            let mn = raw_mn.to_ascii_lowercase();
            if mn.starts_with("it")
                && (2..=5).contains(&mn.len())
                && mn[2..].chars().all(|c| c == 't' || c == 'e')
            {
                skip_it = mn.len() - 1;
                out.push(fn_lines[i].to_string());
                i += 1;
                continue;
            }
        }

        // Collect a maximal straight-line schedulable region.
        let region_start = i;
        let mut parsed: Vec<SchedInsn> = Vec::new();
        while i < fn_lines.len() {
            if let Some(ins) = parse_sched_insn(fn_lines[i]) {
                parsed.push(ins);
                i += 1;
            } else {
                break;
            }
        }
        if parsed.is_empty() {
            out.push(fn_lines[i].to_string());
            i += 1;
            continue;
        }
        if let Some(order) = schedule_region(&parsed) {
            for idx in order {
                out.push(fn_lines[region_start + idx].to_string());
            }
        } else {
            for line in &fn_lines[region_start..i] {
                out.push((*line).to_string());
            }
        }
    }
    out
}

/// Runs the Cortex-M33 RP2350 latency-aware scheduler on all loop bodies in `asm` (#632).
pub(crate) fn schedule_cortex_m33_loops(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    if lines.is_empty() {
        return String::new();
    }

    // Partition by `// fn ` markers so label lookup stays function-local and each function
    // schedules independently in parallel.
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    let mut fn_start = 0usize;
    let mut seen_fn = false;

    for (idx, line) in lines.iter().enumerate() {
        if line.starts_with("// fn ") {
            if idx > fn_start {
                spans.push((fn_start, idx, seen_fn));
            }
            fn_start = idx;
            seen_fn = true;
        }
    }
    if fn_start < lines.len() {
        spans.push((fn_start, lines.len(), seen_fn));
    }

    let chunks = aun_ir::parallel::par_map_indexed(&spans, |_, &(s, e, is_fn)| {
        if is_fn {
            schedule_function_lines(&lines[s..e])
        } else {
            lines[s..e].iter().map(|l| (*l).to_string()).collect()
        }
    });
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    for chunk in chunks {
        out.extend(chunk);
    }

    // Ensure any `.end_sram_code` / trailing newline matches input formatting.
    let mut result = out.join("\n");
    if asm.ends_with('\n') {
        result.push('\n');
    }
    result
}

/// Counts RP2350 stall cycles in a straight-line instruction sequence (for tests/diagnostics).
#[cfg(test)]
pub(crate) fn count_region_stalls(asm_snippet: &str) -> u32 {
    let parsed: Vec<SchedInsn> = asm_snippet.lines().filter_map(parse_sched_insn).collect();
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
        // `strh` must appear after `usat` and before `sub r7, r0, r3, lsl #16` (or `add r11` fills one shadow and `strh` the other).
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

        // Verify ldr-to-address models +2 cycle latency (3 cycles total).
        let ptr_chase_stalls = count_region_stalls("ldr r0, [r0, #0]\nldr r1, [r0, #4]");
        assert_eq!(ptr_chase_stalls, 2, "ldr->addr must model +2 stall cycles");

        // Verify small shifts (#1..#3) and standalone lsl #16 do NOT stall.
        let small_shift_stalls = count_region_stalls(
            "add r0, r1, r2\nadd r3, r4, r0, lsl #3\nlsl r5, r3, #16\nadd r6, r6, r5",
        );
        assert_eq!(small_shift_stalls, 0);
    }

    #[test]
    fn issue632_preserves_flags_aliasing_stores_and_it_blocks() {
        // 1. Aliasing store->load must not be reordered.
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

        // 2. IT block stays strictly intact.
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

        // 3. `adds` + `adc` carry chain must preserve order.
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
        // 1. `render_voice_mix_ramp` uses `lr` (`r14`) as a hoisted loop-invariant reg:
        //    `add r5, r5, lr` must fill the address-use stall between `ldr r1` and `ldrsh r3, [r1, ...]`.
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
        let p_add = out_lr.find("add r5, r5, lr").unwrap();
        let p_ldrsh = out_lr.find("ldrsh r3, [r1, r8, lsl #1]").unwrap();
        assert!(
            p_ldr1 < p_add && p_add < p_ldrsh,
            "issue #726: add r5, r5, lr must fill ldr->ldrsh address-use stall:\n{out_lr}"
        );

        // 2. Non-loop straight-line function (e.g. `osc_fm_w` / `output_mix_block`):
        //    independent ALU fills load-use delay slot even without a backward branch.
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
