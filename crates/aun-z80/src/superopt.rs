//! Verified superoptimization of short register-only LIR windows (Phase 1 / D2).
//!
//! For every straight-line window of 2..=[`MAX_WINDOW`] register-only instructions, enumerates
//! replacement sequences of up to [`MAX_REPLACEMENT`] instructions drawn from the window's own
//! registers and immediates, and accepts one only when it is strictly smaller (bytes) without
//! being slower (T-states), or equally small and strictly faster.
//!
//! Correctness does not rest on the search: a candidate that survives random test vectors is
//! checked **exhaustively** over every value of every register (and documented flag bit) that
//! either sequence reads, against the registers and flags that are live after the window. Inputs
//! wider than [`MAX_INPUT_BITS`] are never rewritten. The instruction semantics are cross-checked
//! against the reference emulator in `tests/z80_e2e.rs`.
//!
//! Liveness is a whole-program backward dataflow over the LIR, conservative at every boundary it
//! cannot see through (`call`, `ret`, indirect or unknown jumps, data, inline asm).

use crate::lir::{
    AluOp8, ControlFlow, LirInst, LirItem, Op8, Reg8, Reg16, RegSet, ShiftOp, SymExpr,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{OnceLock, RwLock};

/// Longest window searched.
const MAX_WINDOW: usize = 4;
/// Longest replacement sequence enumerated.
const MAX_REPLACEMENT: usize = 2;
/// Widest input space verified exhaustively (bits of register / flag state read).
const MAX_INPUT_BITS: u32 = 20;
/// Upper bound on applied rewrites per call.
const MAX_REWRITES: usize = 4096;
/// Upper bound on rewrite passes (each pass solves liveness once).
const MAX_PASSES: usize = 8;

// Register indices into [`State::r`].
const RA: usize = 0;
const RF: usize = 1;
const RB: usize = 2;
const RC: usize = 3;
const RD: usize = 4;
const RE: usize = 5;
const RH: usize = 6;
const RL: usize = 7;

// Liveness bits (bit `i` = register index `i` above, plus non-modeled registers).
const LV_ALL: u16 = (1 << 11) - 1;
const LV_F: u16 = 1 << RF;

/// Codegen liveness facts carried by `; @uses=..` / `; @live=..` comments, which LIR parsing
/// drops. Index-aligned with the LIR items parsed from the same text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Annot {
    /// Registers a `call` (or tail `jp`) target may read.
    pub uses: Option<u16>,
    /// Registers live after a `ret` (or tail `jp`) leaves the function.
    pub live: Option<u16>,
}

/// Take codegen/peephole LIR directly, preserving typed liveness metadata.
pub(crate) fn emission_parts(stream: crate::lir::LirEmission) -> (Vec<LirItem>, Vec<Annot>) {
    let mut items = Vec::new();
    let mut annots = Vec::new();
    for line in stream.into_lines() {
        let mask = |regs: Vec<Reg8>| {
            regs.into_iter()
                .fold(0, |bits, reg| bits | RegSet::r8(reg).bits())
        };
        annots.push(Annot {
            uses: line.annotations.uses.map(mask),
            live: line.annotations.live.map(mask),
        });
        items.push(line.item);
    }
    (items, annots)
}

/// Conservatively merges two liveness annotations when control-flow tails are shared.
pub fn merge_annot(a: Annot, b: Annot) -> Annot {
    Annot {
        uses: match (a.uses, b.uses) {
            (Some(u1), Some(u2)) => Some(u1 | u2),
            _ => None,
        },
        live: match (a.live, b.live) {
            (Some(l1), Some(l2)) => Some(l1 | l2),
            _ => None,
        },
    }
}

fn parse_annot_regs(comment: &str, key: &str) -> Option<u16> {
    let pos = comment.find(key)?;
    let list = comment[pos + key.len()..]
        .split_whitespace()
        .next()
        .unwrap_or("");
    let mut mask = 0u16;
    for r in list.split(',') {
        match r.trim().to_ascii_lowercase().as_str() {
            "" | "-" => {}
            "a" => mask |= 1 << RA,
            "b" => mask |= 1 << RB,
            "c" => mask |= 1 << RC,
            "d" => mask |= 1 << RD,
            "e" => mask |= 1 << RE,
            "h" => mask |= 1 << RH,
            "l" => mask |= 1 << RL,
            _ => return None,
        }
    }
    Some(mask)
}

/// Extracts per-line liveness annotations from Aun-emitted assembly (one entry per line, so the
/// result lines up with `lir::parse_zilog_to_lir(src)`).
pub fn parse_annotations(src: &str) -> Vec<Annot> {
    src.lines()
        .map(|line| match line.split_once(';') {
            Some((code, comment)) if !code.trim().is_empty() => Annot {
                uses: parse_annot_regs(comment, "@uses="),
                live: parse_annot_regs(comment, "@live="),
            },
            _ => Annot::default(),
        })
        .collect()
}

// Flag bits.
const FS: u8 = 0x80;
const FZ: u8 = 0x40;
const FH: u8 = 0x10;
const FPV: u8 = 0x04;
const FN: u8 = 0x02;
const FC: u8 = 0x01;
const FXY: u8 = 0x28;
/// Documented flag bits (`S Z H P/V N C`); bits 3 and 5 are never observed by Aun code.
pub const F_DOCUMENTED: u8 = 0xD7;

/// Z80 main register file as `[A, F, B, C, D, E, H, L]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct State {
    pub r: [u8; 8],
}

fn reg_idx(r: Reg8) -> usize {
    match r {
        Reg8::A => RA,
        Reg8::B => RB,
        Reg8::C => RC,
        Reg8::D => RD,
        Reg8::E => RE,
        Reg8::H => RH,
        Reg8::L => RL,
    }
}

fn pair_idx(r: Reg16) -> Option<(usize, usize)> {
    match r {
        Reg16::BC => Some((RB, RC)),
        Reg16::DE => Some((RD, RE)),
        Reg16::HL => Some((RH, RL)),
        _ => None,
    }
}

impl State {
    fn pair(&self, r: Reg16) -> u16 {
        let (h, l) = pair_idx(r).expect("modeled pair");
        u16::from(self.r[h]) << 8 | u16::from(self.r[l])
    }

    fn set_pair(&mut self, r: Reg16, v: u16) {
        let (h, l) = pair_idx(r).expect("modeled pair");
        self.r[h] = (v >> 8) as u8;
        self.r[l] = v as u8;
    }
}

fn parity_even(v: u8) -> bool {
    v.count_ones().is_multiple_of(2)
}

fn szxy(r: u8) -> u8 {
    (r & (FS | FXY)) | if r == 0 { FZ } else { 0 }
}

fn szpxy(r: u8) -> u8 {
    szxy(r) | if parity_even(r) { FPV } else { 0 }
}

fn add8(a: u8, v: u8, cin: u8) -> (u8, u8) {
    let res = u16::from(a) + u16::from(v) + u16::from(cin);
    let r = res as u8;
    let mut f = szxy(r) | ((a ^ v ^ r) & FH);
    if (a ^ !v) & (a ^ r) & 0x80 != 0 {
        f |= FPV;
    }
    if res > 0xFF {
        f |= FC;
    }
    (r, f)
}

fn sub8(a: u8, v: u8, cin: u8) -> (u8, u8) {
    let res = i16::from(a) - i16::from(v) - i16::from(cin);
    let r = res as u8;
    let mut f = szxy(r) | ((a ^ v ^ r) & FH) | FN;
    if (a ^ v) & (a ^ r) & 0x80 != 0 {
        f |= FPV;
    }
    if res < 0 {
        f |= FC;
    }
    (r, f)
}

fn op8_value(src: &Op8, st: &State) -> Option<u8> {
    match src {
        Op8::Reg(r) => Some(st.r[reg_idx(*r)]),
        Op8::Imm(v) => Some(*v),
        Op8::HlInd | Op8::Indexed(_, _) => None,
    }
}

fn is_reg_op(op: &Op8) -> bool {
    matches!(op, Op8::Reg(_) | Op8::Imm(_))
}

/// Whether `inst` only touches the modeled register file (and has no control flow).
pub fn is_supported(inst: &LirInst) -> bool {
    match inst {
        LirInst::Ld8 { src, .. } | LirInst::Alu8 { src, .. } => is_reg_op(src),
        LirInst::Inc8(op) | LirInst::Dec8(op) => matches!(op, Op8::Reg(_)),
        LirInst::Shift8 { target, .. }
        | LirInst::Set { target, .. }
        | LirInst::Res { target, .. } => {
            matches!(target, Op8::Reg(_))
        }
        LirInst::Ld16Imm { dst, val } => {
            pair_idx(*dst).is_some() && matches!(val, SymExpr::Addr(_))
        }
        LirInst::Add16 { dst, src } => *dst == Reg16::HL && pair_idx(*src).is_some(),
        LirInst::SbcHl { src } | LirInst::AdcHl { src } => pair_idx(*src).is_some(),
        LirInst::Inc16(r) | LirInst::Dec16(r) => pair_idx(*r).is_some(),
        LirInst::Neg
        | LirInst::Cpl
        | LirInst::Rla
        | LirInst::Rra
        | LirInst::Rlca
        | LirInst::Rrca
        | LirInst::Ccf
        | LirInst::Scf
        | LirInst::Nop
        | LirInst::ExDeHl => true,
        _ => false,
    }
}

/// Executes one supported instruction on `st`; returns `false` (leaving `st` unspecified) for
/// anything outside the modeled subset.
pub fn exec(inst: &LirInst, st: &mut State) -> bool {
    let f = st.r[RF];
    match inst {
        LirInst::Ld8 { dst, src } => {
            let Some(v) = op8_value(src, st) else {
                return false;
            };
            st.r[reg_idx(*dst)] = v;
        }
        LirInst::Alu8 { op, src } => {
            let Some(v) = op8_value(src, st) else {
                return false;
            };
            let a = st.r[RA];
            let c = f & FC;
            let (r, nf) = match op {
                AluOp8::Add => add8(a, v, 0),
                AluOp8::Adc => add8(a, v, c),
                AluOp8::Sub | AluOp8::Cp => sub8(a, v, 0),
                AluOp8::Sbc => sub8(a, v, c),
                AluOp8::And => (a & v, szpxy(a & v) | FH),
                AluOp8::Xor => (a ^ v, szpxy(a ^ v)),
                AluOp8::Or => (a | v, szpxy(a | v)),
            };
            if *op == AluOp8::Cp {
                st.r[RF] = (nf & !FXY) | (v & FXY);
            } else {
                st.r[RA] = r;
                st.r[RF] = nf;
            }
        }
        LirInst::Inc8(Op8::Reg(r)) => {
            let i = reg_idx(*r);
            let v = st.r[i];
            let n = v.wrapping_add(1);
            let mut nf = (f & FC) | szxy(n);
            if v & 0x0F == 0x0F {
                nf |= FH;
            }
            if v == 0x7F {
                nf |= FPV;
            }
            st.r[i] = n;
            st.r[RF] = nf;
        }
        LirInst::Dec8(Op8::Reg(r)) => {
            let i = reg_idx(*r);
            let v = st.r[i];
            let n = v.wrapping_sub(1);
            let mut nf = (f & FC) | szxy(n) | FN;
            if v & 0x0F == 0 {
                nf |= FH;
            }
            if v == 0x80 {
                nf |= FPV;
            }
            st.r[i] = n;
            st.r[RF] = nf;
        }
        LirInst::Shift8 {
            op,
            target: Op8::Reg(r),
        } => {
            let i = reg_idx(*r);
            let v = st.r[i];
            let cin = f & FC;
            let (n, c) = match op {
                ShiftOp::Rlc => (v.rotate_left(1), v >> 7),
                ShiftOp::Rrc => (v.rotate_right(1), v & 1),
                ShiftOp::Sla => (v << 1, v >> 7),
                ShiftOp::Sra => ((v >> 1) | (v & 0x80), v & 1),
                ShiftOp::Srl => (v >> 1, v & 1),
                ShiftOp::Rl => ((v << 1) | cin, v >> 7),
                ShiftOp::Rr => ((v >> 1) | (cin << 7), v & 1),
            };
            st.r[i] = n;
            st.r[RF] = szpxy(n) | c;
        }
        LirInst::Set {
            bit,
            target: Op8::Reg(r),
        } => st.r[reg_idx(*r)] |= 1 << bit,
        LirInst::Res {
            bit,
            target: Op8::Reg(r),
        } => st.r[reg_idx(*r)] &= !(1 << bit),
        LirInst::Ld16Imm {
            dst,
            val: SymExpr::Addr(v),
        } if pair_idx(*dst).is_some() => st.set_pair(*dst, *v),
        LirInst::Add16 {
            dst: Reg16::HL,
            src,
        } if pair_idx(*src).is_some() => {
            let hl = u32::from(st.pair(Reg16::HL));
            let rr = u32::from(st.pair(*src));
            let res = hl + rr;
            let r16 = res as u16;
            let mut nf = (f & (FS | FZ | FPV)) | (((hl ^ rr ^ res) >> 8) as u8 & FH);
            nf |= (r16 >> 8) as u8 & FXY;
            if res > 0xFFFF {
                nf |= FC;
            }
            st.set_pair(Reg16::HL, r16);
            st.r[RF] = nf;
        }
        LirInst::AdcHl { src } | LirInst::SbcHl { src } if pair_idx(*src).is_some() => {
            let hl = i32::from(st.pair(Reg16::HL));
            let rr = i32::from(st.pair(*src));
            let cin = i32::from(f & FC);
            let sub = matches!(inst, LirInst::SbcHl { .. });
            let res = if sub { hl - rr - cin } else { hl + rr + cin };
            let r16 = res as u16;
            let (uhl, urr, ur) = (hl as u16, rr as u16, r16);
            let mut nf = ((r16 >> 8) as u8 & (FS | FXY)) | if r16 == 0 { FZ } else { 0 };
            nf |= ((uhl ^ urr ^ ur) >> 8) as u8 & FH;
            let ovf = if sub {
                (uhl ^ urr) & (uhl ^ ur) & 0x8000
            } else {
                (uhl ^ !urr) & (uhl ^ ur) & 0x8000
            };
            if ovf != 0 {
                nf |= FPV;
            }
            if sub {
                nf |= FN;
            }
            if !(0..=0xFFFF).contains(&res) {
                nf |= FC;
            }
            st.set_pair(Reg16::HL, r16);
            st.r[RF] = nf;
        }
        LirInst::Inc16(r) if pair_idx(*r).is_some() => {
            let v = st.pair(*r).wrapping_add(1);
            st.set_pair(*r, v);
        }
        LirInst::Dec16(r) if pair_idx(*r).is_some() => {
            let v = st.pair(*r).wrapping_sub(1);
            st.set_pair(*r, v);
        }
        LirInst::ExDeHl => {
            st.r.swap(RD, RH);
            st.r.swap(RE, RL);
        }
        LirInst::Neg => {
            let (r, nf) = sub8(0, st.r[RA], 0);
            st.r[RA] = r;
            st.r[RF] = nf;
        }
        LirInst::Cpl => {
            let a = !st.r[RA];
            st.r[RA] = a;
            st.r[RF] = (f & (FS | FZ | FPV | FC)) | FH | FN | (a & FXY);
        }
        LirInst::Rlca | LirInst::Rrca | LirInst::Rla | LirInst::Rra => {
            let a = st.r[RA];
            let cin = f & FC;
            let (n, c) = match inst {
                LirInst::Rlca => (a.rotate_left(1), a >> 7),
                LirInst::Rrca => (a.rotate_right(1), a & 1),
                LirInst::Rla => ((a << 1) | cin, a >> 7),
                _ => ((a >> 1) | (cin << 7), a & 1),
            };
            st.r[RA] = n;
            st.r[RF] = (f & (FS | FZ | FPV)) | (n & FXY) | c;
        }
        LirInst::Scf => st.r[RF] = (f & (FS | FZ | FPV)) | (st.r[RA] & FXY) | FC,
        LirInst::Ccf => {
            let c = f & FC;
            st.r[RF] = (f & (FS | FZ | FPV)) | (st.r[RA] & FXY) | if c != 0 { FH } else { FC };
        }
        LirInst::Nop => {}
        _ => return false,
    }
    true
}

/// Exact T-states of a supported instruction.
fn tstates(inst: &LirInst) -> u32 {
    match inst {
        LirInst::Ld8 { src, .. } | LirInst::Alu8 { src, .. } => {
            if matches!(src, Op8::Imm(_)) {
                7
            } else {
                4
            }
        }
        LirInst::Inc8(_) | LirInst::Dec8(_) => 4,
        LirInst::Shift8 { .. } | LirInst::Set { .. } | LirInst::Res { .. } | LirInst::Neg => 8,
        LirInst::Ld8SymHi { .. } => 7,
        LirInst::Ld16Imm { .. } => 10,
        LirInst::Add16 { .. } => 11,
        LirInst::SbcHl { .. } | LirInst::AdcHl { .. } => 15,
        LirInst::Inc16(_) | LirInst::Dec16(_) => 6,
        _ => 4,
    }
}

/// Whole-F liveness derived from the shared instruction-local effects.
fn uses_defs(inst: &LirInst) -> (u16, u16) {
    let effects = inst.effects();
    // Preserve this pass's historical conservative boundaries during migration.
    // A CPU-local call description is not a callee ABI summary.
    if effects.is_reg_opaque()
        || effects.io
        || effects.changes_interrupts
        || !matches!(effects.flow, ControlFlow::Next | ControlFlow::Branch { .. })
        || matches!(
            inst,
            LirInst::Daa | LirInst::Rld | LirInst::Rrd | LirInst::ExSpIndex(_)
        )
    {
        return (LV_ALL, 0);
    }
    let (mut uses, defs) = effects.whole_register_uses_defs();
    // Keep the historical extra A dependency for SCF/CCF; undocumented flag
    // dependencies are outside the shared documented-flag model.
    if matches!(inst, LirInst::Ccf | LirInst::Scf) {
        uses |= RegSet::r8(Reg8::A).bits();
    }
    (uses, defs)
}

/// Live registers after each item (whole-program backward dataflow, conservative at boundaries).
fn compute_live_after(items: &[LirItem], annots: &[Annot]) -> Vec<u16> {
    let n = items.len();
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for (i, it) in items.iter().enumerate() {
        if let LirItem::Label(l) = it {
            label_pos.insert(l.as_str(), i);
        }
    }
    let mut in_asm = vec![false; n];
    {
        let mut cur = false;
        for (i, it) in items.iter().enumerate() {
            if let LirItem::Region(region) = it {
                match region {
                    crate::lir::LirRegion::AsmBegin => cur = true,
                    crate::lir::LirRegion::AsmEnd => cur = false,
                    _ => {}
                }
            }
            in_asm[i] = cur;
        }
    }
    let mut live_in = vec![0u16; n];
    let mut live_after = vec![0u16; n];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            let next_in = if i + 1 < n { live_in[i + 1] } else { LV_ALL };
            let (out, inp) = match &items[i] {
                LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) | LirItem::Label(_) => {
                    (next_in, next_in)
                }
                LirItem::Org(_)
                | LirItem::Bndry(_)
                | LirItem::Equ(_, _)
                | LirItem::DataBytes(_)
                | LirItem::DataWords(_) => (LV_ALL, LV_ALL),
                LirItem::Inst(_) if in_asm[i] => (LV_ALL, LV_ALL),
                LirItem::Inst(inst) => {
                    let annot = annots.get(i).copied().unwrap_or_default();
                    // Registers outside the modeled file (and flags) stay conservatively live.
                    let unmodeled = LV_ALL & !0xFF | LV_F;
                    let target_in = |t: &str| label_pos.get(t).map_or(LV_ALL, |&p| live_in[p]);
                    let (out, inp) = match (inst, annot) {
                        (LirInst::Call { cond, .. }, Annot { uses: Some(u), .. }) => {
                            let c = if cond.is_some() { LV_F } else { 0 };
                            (next_in, next_in | u | unmodeled | c)
                        }
                        (LirInst::Ret(None), Annot { live: Some(l), .. }) => {
                            (l | unmodeled, l | unmodeled)
                        }
                        (LirInst::Ret(Some(_)), Annot { live: Some(l), .. }) => {
                            let o = l | unmodeled | next_in;
                            (o, o)
                        }
                        (
                            LirInst::Jp { cond: None, target },
                            Annot {
                                uses: Some(u),
                                live: Some(l),
                            },
                        ) if !label_pos.contains_key(target.as_str()) => {
                            (u | l | unmodeled, u | l | unmodeled)
                        }
                        _ => (0, 0),
                    };
                    if out != 0 || inp != 0 {
                        if out != live_after[i] || inp != live_in[i] {
                            live_after[i] = out;
                            live_in[i] = inp;
                            changed = true;
                        }
                        continue;
                    }
                    let out = match inst {
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                            target_in(target)
                        }
                        LirInst::Jp {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Djnz(target) => target_in(target) | next_in,
                        LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::JpInd(_)
                        | LirInst::Halt => LV_ALL,
                        LirInst::Ret(Some(_)) => LV_ALL,
                        _ => next_in,
                    };
                    let (u, d) = uses_defs(inst);
                    (out, u | (out & !d))
                }
            };
            if out != live_after[i] || inp != live_in[i] {
                live_after[i] = out;
                live_in[i] = inp;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live_after
}

fn seq_cost(seq: &[LirInst]) -> (usize, u32) {
    (
        seq.iter().map(LirInst::byte_len).sum(),
        seq.iter().map(tstates).sum(),
    )
}

/// Registers (as `State` indices, F included) read before being fully written by `seq`.
fn read_set(seq: &[LirInst]) -> u16 {
    let mut reads = 0u16;
    let mut written = 0u16;
    for inst in seq {
        let (u, d) = uses_defs(inst);
        reads |= u & !written;
        written |= d;
    }
    reads & 0xFF
}

/// Small deterministic xorshift for test vectors.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn run(seq: &[LirInst], st: &State) -> State {
    let mut s = *st;
    for inst in seq {
        let ok = exec(inst, &mut s);
        debug_assert!(ok, "unsupported instruction in verified sequence");
    }
    s
}

fn outputs_match(a: &State, b: &State, live: u16) -> bool {
    for i in 0..8 {
        if live & (1 << i) == 0 {
            continue;
        }
        let mask = if i == RF { F_DOCUMENTED } else { 0xFF };
        if (a.r[i] ^ b.r[i]) & mask != 0 {
            return false;
        }
    }
    true
}

/// Exhaustively checks `orig` and `cand` agree on `live` registers for every value of the
/// registers either one reads; registers neither reads are tried with two distinct fills so a
/// pass-through cannot be confused with a constant write. Returns `false` when the input space
/// is wider than [`MAX_INPUT_BITS`].
pub fn verify_equivalent(orig: &[LirInst], cand: &[LirInst], live: u16) -> bool {
    if !orig.iter().chain(cand).all(is_supported) {
        return false;
    }
    let reads = read_set(orig) | read_set(cand);
    let mut fields: Vec<(usize, u8)> = Vec::new();
    for i in 0..8 {
        if reads & (1 << i) != 0 {
            fields.push((i, if i == RF { F_DOCUMENTED } else { 0xFF }));
        }
    }
    let bits: u32 = fields.iter().map(|&(_, m)| m.count_ones()).sum();
    if bits > MAX_INPUT_BITS {
        return false;
    }
    for fill in [0x00u8, 0xFF] {
        let mut base = State { r: [fill; 8] };
        for &(i, m) in &fields {
            base.r[i] &= !m;
        }
        for k in 0u32..(1u32 << bits) {
            let mut st = base;
            let mut rest = k;
            for &(i, m) in &fields {
                for b in 0..8 {
                    if m & (1 << b) != 0 {
                        st.r[i] |= ((rest & 1) as u8) << b;
                        rest >>= 1;
                    }
                }
            }
            if !outputs_match(&run(orig, &st), &run(cand, &st), live) {
                return false;
            }
        }
    }
    true
}

/// Candidate instruction pool built from the registers and immediates a window mentions.
fn build_pool(window: &[LirInst]) -> Vec<LirInst> {
    let mut regs: Vec<Reg8> = vec![Reg8::A];
    let mut imms: Vec<u8> = vec![0, 1];
    let mut pairs: Vec<Reg16> = Vec::new();
    let add_reg = |r: Reg8, regs: &mut Vec<Reg8>| {
        if !regs.contains(&r) {
            regs.push(r);
        }
    };
    for inst in window {
        let (u, d) = uses_defs(inst);
        for (i, r) in [
            (RB, Reg8::B),
            (RC, Reg8::C),
            (RD, Reg8::D),
            (RE, Reg8::E),
            (RH, Reg8::H),
            (RL, Reg8::L),
        ] {
            if (u | d) & (1 << i) != 0 {
                add_reg(r, &mut regs);
            }
        }
        match inst {
            LirInst::Ld8 {
                src: Op8::Imm(v), ..
            }
            | LirInst::Alu8 {
                src: Op8::Imm(v), ..
            } => {
                if !imms.contains(v) {
                    imms.push(*v);
                }
            }
            _ => {}
        }
        if let LirInst::Add16 { src, .. }
        | LirInst::SbcHl { src }
        | LirInst::AdcHl { src }
        | LirInst::Inc16(src)
        | LirInst::Dec16(src) = inst
            && !pairs.contains(src)
        {
            pairs.push(*src);
        }
    }
    let mut pool = Vec::new();
    for &d in &regs {
        for &s in &regs {
            if d != s {
                pool.push(LirInst::Ld8 {
                    dst: d,
                    src: Op8::Reg(s),
                });
            }
        }
        for &v in &imms {
            pool.push(LirInst::Ld8 {
                dst: d,
                src: Op8::Imm(v),
            });
        }
        pool.push(LirInst::Inc8(Op8::Reg(d)));
        pool.push(LirInst::Dec8(Op8::Reg(d)));
        for op in [
            ShiftOp::Sla,
            ShiftOp::Sra,
            ShiftOp::Srl,
            ShiftOp::Rl,
            ShiftOp::Rr,
        ] {
            pool.push(LirInst::Shift8 {
                op,
                target: Op8::Reg(d),
            });
        }
    }
    for op in [
        AluOp8::Add,
        AluOp8::Adc,
        AluOp8::Sub,
        AluOp8::Sbc,
        AluOp8::And,
        AluOp8::Xor,
        AluOp8::Or,
        AluOp8::Cp,
    ] {
        for &s in &regs {
            pool.push(LirInst::Alu8 {
                op,
                src: Op8::Reg(s),
            });
        }
        for &v in &imms {
            pool.push(LirInst::Alu8 {
                op,
                src: Op8::Imm(v),
            });
        }
    }
    pool.extend([
        LirInst::Neg,
        LirInst::Cpl,
        LirInst::Rla,
        LirInst::Rra,
        LirInst::Rlca,
        LirInst::Rrca,
        LirInst::Scf,
        LirInst::Ccf,
    ]);
    let has = |r: Reg8| regs.contains(&r);
    if has(Reg8::H) && has(Reg8::L) {
        pool.push(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::HL,
        });
        pool.push(LirInst::Inc16(Reg16::HL));
        pool.push(LirInst::Dec16(Reg16::HL));
        if has(Reg8::D) && has(Reg8::E) {
            pool.push(LirInst::ExDeHl);
        }
        for &p in &pairs {
            if p != Reg16::HL {
                pool.push(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: p,
                });
                pool.push(LirInst::SbcHl { src: p });
                pool.push(LirInst::AdcHl { src: p });
            }
        }
    }
    for &p in &pairs {
        if p != Reg16::HL {
            pool.push(LirInst::Inc16(p));
            pool.push(LirInst::Dec16(p));
        }
    }
    pool
}

/// Searches for a cheaper sequence equivalent to `window` on `live` registers.
fn search(window: &[LirInst], live: u16) -> Option<Vec<LirInst>> {
    let orig_cost = seq_cost(window);
    let better = |c: (usize, u32), than: (usize, u32)| {
        (c.0 < than.0 && c.1 <= than.1) || (c.0 <= than.0 && c.1 < than.1)
    };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ window.len() as u64);
    let mut vectors: Vec<State> = vec![State { r: [0; 8] }, State { r: [0xFF; 8] }];
    for _ in 0..30 {
        let x = rng.next().to_le_bytes();
        vectors.push(State { r: x });
    }
    let expected: Vec<State> = vectors.iter().map(|v| run(window, v)).collect();
    // Live registers the window observably changes: every candidate must write all of them.
    let mut changed = 0u16;
    for (v, e) in vectors.iter().zip(&expected) {
        for i in 0..8 {
            let mask = if i == RF { F_DOCUMENTED } else { 0xFF };
            if live & (1 << i) != 0 && (v.r[i] ^ e.r[i]) & mask != 0 {
                changed |= 1 << i;
            }
        }
    }
    let passes = |cand: &[&LirInst]| {
        vectors.iter().zip(&expected).all(|(v, e)| {
            let mut st = *v;
            for inst in cand {
                exec(inst, &mut st);
            }
            outputs_match(&st, e, live)
        })
    };

    // Cheap filter first (cost, then random vectors); exhaustive proof only for survivors,
    // cheapest first, stopping at the first one that verifies.
    let mut survivors: Vec<((usize, u32), Vec<LirInst>)> = Vec::new();
    if better((0, 0), orig_cost) && changed == 0 && passes(&[]) {
        survivors.push(((0, 0), Vec::new()));
    }
    let pool = build_pool(window);
    let info: Vec<((usize, u32), u16, u16)> = pool
        .iter()
        .map(|i| {
            let (u, d) = uses_defs(i);
            ((i.byte_len(), tstates(i)), u, d)
        })
        .collect();
    for (a, &(ca, _, da)) in pool.iter().zip(&info) {
        if better(ca, orig_cost) && da & changed == changed && passes(&[a]) {
            survivors.push((ca, vec![a.clone()]));
        }
    }
    if MAX_REPLACEMENT >= 2 && window.len() >= 3 {
        for (a, &(ca, _, da)) in pool.iter().zip(&info) {
            for (b, &(cb, ub, db)) in pool.iter().zip(&info) {
                let c = (ca.0 + cb.0, ca.1 + cb.1);
                // Both halves must matter: `a` feeds `b` or a live register, `b` defines one.
                if !better(c, orig_cost)
                    || (da | db) & changed != changed
                    || da & (ub | live) == 0
                    || db & live == 0
                {
                    continue;
                }
                if passes(&[a, b]) {
                    survivors.push((c, vec![a.clone(), b.clone()]));
                }
            }
        }
    }
    // Stable sort keeps enumeration order among equal costs, so the result is deterministic.
    survivors.sort_by_key(|(c, _)| *c);
    survivors
        .into_iter()
        .find(|(_, cand)| verify_equivalent(window, cand, live))
        .map(|(_, cand)| cand)
}

/// Rewrites register-only windows into verified cheaper equivalents; returns the rewrite count.
/// `annots` must be index-aligned with `items` (see [`parse_annotations`]); it is kept aligned.
const MAX_SHARED_CACHE_ENTRIES: usize = 65_536;
const CACHE_SHARDS: usize = 64;
const MAX_SHARD_ENTRIES: usize = MAX_SHARED_CACHE_ENTRIES / CACHE_SHARDS;
const MAX_L1_CACHE_ENTRIES: usize = 4096;

type SuperoptCacheMap = HashMap<(Vec<LirInst>, u16), Option<Vec<LirInst>>>;

#[repr(align(64))]
struct CacheShard(RwLock<SuperoptCacheMap>);

thread_local! {
    static L1_CACHE: RefCell<SuperoptCacheMap> = RefCell::new(HashMap::new());
}

fn shared_search_shards() -> &'static [CacheShard] {
    static SHARDS: OnceLock<Box<[CacheShard]>> = OnceLock::new();
    SHARDS.get_or_init(|| {
        (0..CACHE_SHARDS)
            .map(|_| CacheShard(RwLock::new(HashMap::new())))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

fn shard_index(key: &(Vec<LirInst>, u16)) -> usize {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    (hasher.finish() as usize) & (CACHE_SHARDS - 1)
}

fn l1_insert(key: (Vec<LirInst>, u16), value: Option<Vec<LirInst>>) {
    L1_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if map.len() >= MAX_L1_CACHE_ENTRIES {
            map.clear();
        }
        map.insert(key, value);
    });
}

fn cached_search(key: (Vec<LirInst>, u16)) -> Option<Vec<LirInst>> {
    if let Some(hit) = L1_CACHE.with(|cell| cell.borrow().get(&key).cloned()) {
        return hit;
    }
    let shard = &shared_search_shards()[shard_index(&key)].0;
    if let Ok(guard) = shard.read()
        && let Some(hit) = guard.get(&key)
    {
        let cloned = hit.clone();
        l1_insert(key, cloned.clone());
        return cloned;
    }
    let result = search(&key.0, key.1);
    if let Ok(mut guard) = shard.write()
        && guard.len() < MAX_SHARD_ENTRIES
    {
        guard.entry(key.clone()).or_insert_with(|| result.clone());
    }
    l1_insert(key, result.clone());
    result
}

/// Runs verified register-only peephole superoptimization on a typed LIR stream.
pub fn optimize_lir(items: &mut Vec<LirItem>, annots: &mut Vec<Annot>) -> usize {
    let _t_sup =
        aun_ir::timings::phase_detail("z80::superopt", || format!("{} items", items.len()));
    optimize_lir_inner(items, annots)
}

/// Quiet variant of [`optimize_lir`] for per-function `VmirCostProbe` workers so parallel
/// probes do not spam `--timings` stderr output (#1016).
pub(crate) fn optimize_lir_quiet(items: &mut Vec<LirItem>, annots: &mut Vec<Annot>) -> usize {
    optimize_lir_inner(items, annots)
}

fn optimize_lir_inner(items: &mut Vec<LirItem>, annots: &mut Vec<Annot>) -> usize {
    annots.resize(items.len(), Annot::default());
    let mut total = 0usize;
    // One liveness solve per pass is sound for every rewrite in the pass: a verified
    // replacement never depends on a register value the original window did not, so rewrites
    // only ever make registers deader than the (stale) solution says.
    for _ in 0..MAX_PASSES {
        let live_after = compute_live_after(items, annots);
        let mut rewrites: Vec<(usize, usize, Vec<LirInst>)> = Vec::new();
        let mut in_asm = false;
        let mut run: Vec<usize> = Vec::new();
        for idx in 0..items.len() {
            let supported = match &items[idx] {
                LirItem::Region(region) => {
                    match region {
                        crate::lir::LirRegion::AsmBegin => in_asm = true,
                        crate::lir::LirRegion::AsmEnd => in_asm = false,
                        _ => {}
                    }
                    false
                }
                LirItem::Inst(inst) => !in_asm && is_supported(inst),
                _ => false,
            };
            if !supported {
                run.clear();
                continue;
            }
            run.push(idx);
            // Windows ending at this instruction, longest first.
            for w in (2..=MAX_WINDOW.min(run.len())).rev() {
                let pos = &run[run.len() - w..];
                let window: Vec<LirInst> = pos
                    .iter()
                    .map(|&p| match &items[p] {
                        LirItem::Inst(i) => i.clone(),
                        _ => unreachable!(),
                    })
                    .collect();
                let key = (window, live_after[idx] & 0xFF);
                let found = cached_search(key);
                if let Some(repl) = found {
                    rewrites.push((pos[0], idx, repl));
                    run.clear();
                    break;
                }
            }
            if rewrites.len() + total >= MAX_REWRITES {
                break;
            }
        }
        if rewrites.is_empty() {
            break;
        }
        total += rewrites.len();
        for (start, end, repl) in rewrites.into_iter().rev() {
            let n = repl.len();
            items.splice(start..=end, repl.into_iter().map(LirItem::Inst));
            annots.splice(start..=end, std::iter::repeat_n(Annot::default(), n));
        }
        if total >= MAX_REWRITES {
            break;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{format_zilog_lir, parse_zilog_to_lir};

    fn insts(src: &str) -> Vec<LirInst> {
        parse_zilog_to_lir(src)
            .into_iter()
            .filter_map(|it| match it {
                LirItem::Inst(i) => Some(i),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn forwards_scratch_register_into_alu_operand_when_dead() {
        // `ld d, c; ld a, 3; sub d` with D dead afterwards -> `ld a, 3; sub c`.
        let src = "f:\n    ld d, c\n    ld a, 0x03\n    sub d\n    ld (0xC000), a\n    jp z, f\n    ld e, 0\n    ld d, 0\n    ret\n";
        let mut items = parse_zilog_to_lir(src);
        assert_eq!(optimize_lir(&mut items, &mut parse_annotations(src)), 1);
        let text = format_zilog_lir(&items);
        assert!(text.contains("ld a, 0x03\n    sub c"), "{text}");
        assert!(!text.contains("ld d, c"), "{text}");
    }

    #[test]
    fn keeps_scratch_register_when_live() {
        let src = "f:\n    ld d, c\n    ld a, 0x03\n    sub d\n    ld (0xC000), a\n    ld a, d\n    ret\n";
        let mut items = parse_zilog_to_lir(src);
        let before = format_zilog_lir(&items);
        optimize_lir(&mut items, &mut parse_annotations(src));
        let text = format_zilog_lir(&items);
        assert!(
            text.contains("ld d, c"),
            "D is read later:\n{before}\n=>\n{text}"
        );
    }

    #[test]
    fn verifier_rejects_flag_mismatch_when_flags_live() {
        // `ld a, 0` and `xor a` agree on A but not on flags.
        let orig = insts("    ld a, 0x00\n");
        let cand = insts("    xor a\n");
        assert!(verify_equivalent(&orig, &cand, 1 << RA));
        assert!(!verify_equivalent(&orig, &cand, 1 << RA | LV_F));
    }

    #[test]
    fn verifier_detects_pass_through_vs_constant() {
        // Leaving D alone is not the same as writing a constant into it.
        let orig = insts("    ld a, b\n");
        let cand = insts("    ld a, b\n    ld d, 0x00\n");
        assert!(!verify_equivalent(&orig, &cand, 1 << RA | 1 << RD));
        assert!(verify_equivalent(&orig, &cand, 1 << RA));
    }

    #[test]
    fn liveness_is_conservative_across_calls_and_returns() {
        let src = "f:\n    ld d, c\n    call g\n    ret\n";
        let items = parse_zilog_to_lir(src);
        let live = compute_live_after(&items, &parse_annotations(src));
        let ld = items
            .iter()
            .position(|it| matches!(it, LirItem::Inst(LirInst::Ld8 { .. })))
            .unwrap();
        assert_eq!(live[ld] & 0xFF, 0xFF, "everything is live before a call");
    }

    #[test]
    fn annotated_call_and_ret_sharpen_liveness() {
        // The callee reads only A and the function returns nothing in D, so `ld d, c` is a
        // dead scratch copy and the window shrinks to `ld a, 3; sub c`.
        let src = "f:\n    ld d, c\n    ld a, 0x03\n    sub d\n    call g ; @uses=a\n    ret ; @live=b,c\n";
        let mut items = parse_zilog_to_lir(src);
        let mut annots = parse_annotations(src);
        assert_eq!(optimize_lir(&mut items, &mut annots), 1);
        let text = format_zilog_lir(&items);
        assert!(text.contains("ld a, 0x03\n    sub c\n    call g"), "{text}");
        assert_eq!(annots.len(), items.len());
        // Without annotations everything is live at the call.
        let mut items = parse_zilog_to_lir(src);
        let mut none = vec![Annot::default(); items.len()];
        assert_eq!(optimize_lir(&mut items, &mut none), 0);
    }

    #[test]
    fn ret_live_annotation_keeps_preserved_registers() {
        // `@live=d,e` (IPRA callers keep D/E) blocks clobbering E even though nothing reads it.
        let src = "f:\n    ld e, c\n    ld a, 0x03\n    sub e\n    ret ; @live=a,d,e\n";
        let mut items = parse_zilog_to_lir(src);
        let mut annots = parse_annotations(src);
        optimize_lir(&mut items, &mut annots);
        let text = format_zilog_lir(&items);
        assert!(text.contains("ld e, c"), "{text}");
    }
}
