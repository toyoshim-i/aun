//! Pure typed Low-level IR (LIR) for the ARM Cortex-M33 (Thumb-2) backend.
//!
//! Replaces ad-hoc assembly string parsing across `schedule.rs` and `peephole*.rs`
//! with a structured representation carrying:
//! - Exact `ArmReg` (`r0..=r12`, `sp`, `lr`, `pc`) and `u16` use/def bitmasks.
//! - Structured [`ArmFnMeta`] (function name, return register liveness mask, and
//!   private `[r9]` scratch range) rather than comment-string encoding.
//! - First-class `It` blocks (explicit 1..=4 slot count), `Tbb` jump tables (carrying
//!   their target labels directly), barrel-shifter modifiers (`ShiftSpec`), and
//!   inline-`asm!` delimiter protection.
//! - Lossless canonical Thumb-2 Unified Assembly rendering via [`render_stream`].

use std::fmt;

/// ARM32 register (`r0..=r12`, `sp=13`, `lr=14`, `pc=15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct ArmReg(pub(crate) u8);

#[allow(dead_code)] // Consumed by Phase 4.3.2b typed CFG/peephole passes.
impl ArmReg {
    pub(crate) const R0: Self = Self(0);
    pub(crate) const R1: Self = Self(1);
    pub(crate) const R9: Self = Self(9);
    pub(crate) const R12: Self = Self(12);
    pub(crate) const SP: Self = Self(13);
    pub(crate) const LR: Self = Self(14);
    pub(crate) const PC: Self = Self(15);

    #[inline]
    pub(crate) const fn mask(self) -> u16 {
        1u16 << self.0
    }

    #[inline]
    pub(crate) const fn is_gp(self) -> bool {
        self.0 <= 12
    }

    /// General-purpose register valid for straight-line scheduling (`r0..=r12` and `lr`).
    #[inline]
    pub(crate) const fn is_sched_gp(self) -> bool {
        self.0 <= 12 || self.0 == 14
    }

    #[inline]
    pub(crate) const fn is_low(self) -> bool {
        self.0 <= 7
    }

    #[inline]
    pub(crate) const fn is_scratch(self) -> bool {
        self.0 <= 3
    }

    pub(crate) fn parse(tok: &str) -> Option<Self> {
        match tok.trim().to_ascii_lowercase().as_str() {
            "r0" => Some(Self(0)),
            "r1" => Some(Self(1)),
            "r2" => Some(Self(2)),
            "r3" => Some(Self(3)),
            "r4" => Some(Self(4)),
            "r5" => Some(Self(5)),
            "r6" => Some(Self(6)),
            "r7" => Some(Self(7)),
            "r8" => Some(Self(8)),
            "r9" | "sb" => Some(Self(9)),
            "r10" | "sl" => Some(Self(10)),
            "r11" | "fp" => Some(Self(11)),
            "r12" | "ip" => Some(Self(12)),
            "r13" | "sp" => Some(Self(13)),
            "r14" | "lr" => Some(Self(14)),
            "r15" | "pc" => Some(Self(15)),
            _ => None,
        }
    }
}

impl fmt::Display for ArmReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            0..=12 => write!(f, "r{}", self.0),
            13 => write!(f, "sp"),
            // General-purpose operands use `r14` canonically (`bx lr` / `push {..., lr}`
            // format `lr` explicitly).
            14 => write!(f, "r14"),
            15 => write!(f, "pc"),
            _ => unreachable!(),
        }
    }
}

/// ARM condition code (`eq`, `ne`, `lt`, `ge`, `lo`, `hs`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ArmCond {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Lo,
    Ls,
    Hi,
    Hs,
    Mi,
    Pl,
    Cs,
    Cc,
    Vs,
    Vc,
}

impl ArmCond {
    #[allow(dead_code)] // Consumed by Phase 4.3.2b typed peephole passes.
    pub(crate) const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Ge => Self::Lt,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Lo => Self::Hs,
            Self::Hs => Self::Lo,
            Self::Ls => Self::Hi,
            Self::Hi => Self::Ls,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Cs => Self::Cc,
            Self::Cc => Self::Cs,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Lo => "lo",
            Self::Ls => "ls",
            Self::Hi => "hi",
            Self::Hs => "hs",
            Self::Mi => "mi",
            Self::Pl => "pl",
            Self::Cs => "cs",
            Self::Cc => "cc",
            Self::Vs => "vs",
            Self::Vc => "vc",
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            "lo" => Some(Self::Lo),
            "ls" => Some(Self::Ls),
            "hi" => Some(Self::Hi),
            "hs" => Some(Self::Hs),
            "mi" => Some(Self::Mi),
            "pl" => Some(Self::Pl),
            "cs" => Some(Self::Cs),
            "cc" => Some(Self::Cc),
            "vs" => Some(Self::Vs),
            "vc" => Some(Self::Vc),
            _ => None,
        }
    }
}

/// Barrel-shifter / standalone shift operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShiftOp {
    Lsl,
    Lsr,
    Asr,
    Ror,
    Rrx,
}

impl ShiftOp {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Lsl => "lsl",
            Self::Lsr => "lsr",
            Self::Asr => "asr",
            Self::Ror => "ror",
            Self::Rrx => "rrx",
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lsl" => Some(Self::Lsl),
            "lsr" => Some(Self::Lsr),
            "asr" => Some(Self::Asr),
            "ror" => Some(Self::Ror),
            "rrx" => Some(Self::Rrx),
            _ => None,
        }
    }
}

/// Inline barrel-shifter modifier (`lsl #k`, `lsr #k`, `asr #k`, `ror #k`, `rrx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ShiftSpec {
    pub(crate) op: ShiftOp,
    pub(crate) amt: Option<u8>,
}

impl ShiftSpec {
    /// Returns `true` if this barrel-shifter modifier triggers the Cortex-M33 (RP2350)
    /// early-source (`+1` cycle RAW) requirement (`lsl`/`lsr #4..31`, any `asr`/`ror`/`rrx`).
    pub(crate) const fn needs_early_sources(self) -> bool {
        match self.op {
            ShiftOp::Lsl | ShiftOp::Lsr => matches!(self.amt, Some(k) if k >= 4),
            ShiftOp::Asr | ShiftOp::Ror => !matches!(self.amt, Some(0)),
            ShiftOp::Rrx => true,
        }
    }

    pub(crate) fn parse(tok: &str) -> Option<Self> {
        let mut it = tok.split_whitespace();
        let op = ShiftOp::parse(it.next()?)?;
        if op == ShiftOp::Rrx {
            return it.next().is_none().then_some(Self { op, amt: None });
        }
        let imm_s = it.next()?;
        if it.next().is_some() {
            return None;
        }
        let amt = parse_imm_i32(imm_s)?;
        let amt = u8::try_from(amt).ok()?;
        Some(Self { op, amt: Some(amt) })
    }
}

impl fmt::Display for ShiftSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.amt {
            Some(k) => write!(f, "{} #{k}", self.op.as_str()),
            None => write!(f, "{}", self.op.as_str()),
        }
    }
}

/// Shift amount for standalone `lsl`/`lsr`/`asr`/`ror` instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShiftAmt {
    Imm(u8),
    Reg(ArmReg),
}

impl ShiftAmt {
    pub(crate) const fn uses_mask(self) -> u16 {
        match self {
            Self::Imm(_) => 0,
            Self::Reg(r) => r.mask(),
        }
    }
}

impl fmt::Display for ShiftAmt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Imm(k) => write!(f, "#{k}"),
            Self::Reg(r) => write!(f, "{r}"),
        }
    }
}

/// Load/store opcode family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ArmMemOp {
    Ldr,
    Ldrh,
    Ldrb,
    Ldrsh,
    Ldrsb,
    Str,
    Strh,
    Strb,
}

impl ArmMemOp {
    pub(crate) const fn is_load(self) -> bool {
        matches!(
            self,
            Self::Ldr | Self::Ldrh | Self::Ldrb | Self::Ldrsh | Self::Ldrsb
        )
    }

    pub(crate) const fn size_bytes(self) -> u32 {
        match self {
            Self::Ldrb | Self::Ldrsb | Self::Strb => 1,
            Self::Ldrh | Self::Ldrsh | Self::Strh => 2,
            Self::Ldr | Self::Str => 4,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ldr => "ldr",
            Self::Ldrh => "ldrh",
            Self::Ldrb => "ldrb",
            Self::Ldrsh => "ldrsh",
            Self::Ldrsb => "ldrsb",
            Self::Str => "str",
            Self::Strh => "strh",
            Self::Strb => "strb",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "ldr" => Some(Self::Ldr),
            "ldrh" => Some(Self::Ldrh),
            "ldrb" => Some(Self::Ldrb),
            "ldrsh" => Some(Self::Ldrsh),
            "ldrsb" => Some(Self::Ldrsb),
            "str" => Some(Self::Str),
            "strh" => Some(Self::Strh),
            "strb" => Some(Self::Strb),
            _ => None,
        }
    }
}

/// Thumb-2 memory addressing mode.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ArmAddr {
    /// `[rB]` or `[rB, #off]` (non-writeback).
    BaseImm {
        base: ArmReg,
        off: i32,
        explicit_zero: bool,
    },
    /// `[rB, #off]!` (pre-indexed writeback).
    PreIdx { base: ArmReg, off: i32 },
    /// `[rB], #off` (post-indexed writeback).
    PostIdx { base: ArmReg, off: i32 },
    /// `[rB, rI]` or `[rB, rI, lsl #k]`.
    BaseReg {
        base: ArmReg,
        idx: ArmReg,
        shift: Option<ShiftSpec>,
    },
}

impl ArmAddr {
    pub(crate) const fn addr_regs_mask(&self) -> u16 {
        match *self {
            Self::BaseImm { base, .. } | Self::PreIdx { base, .. } | Self::PostIdx { base, .. } => {
                base.mask()
            }
            Self::BaseReg { base, idx, .. } => base.mask() | idx.mask(),
        }
    }

    pub(crate) const fn writeback_mask(&self) -> u16 {
        match *self {
            Self::PreIdx { base, .. } | Self::PostIdx { base, .. } => base.mask(),
            _ => 0,
        }
    }

    pub(crate) const fn needs_early_sources(&self) -> bool {
        match *self {
            Self::BaseReg {
                shift: Some(sh), ..
            } => sh.needs_early_sources(),
            _ => false,
        }
    }
}

impl fmt::Display for ArmAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BaseImm {
                base,
                off,
                explicit_zero,
            } => {
                if off == 0 && !explicit_zero {
                    write!(f, "[{base}]")
                } else {
                    write!(f, "[{base}, #{off}]")
                }
            }
            Self::PreIdx { base, off } => write!(f, "[{base}, #{off}]!"),
            Self::PostIdx { base, off } => write!(f, "[{base}], #{off}"),
            Self::BaseReg { base, idx, shift } => match shift {
                Some(sh) => write!(f, "[{base}, {idx}, {sh}]"),
                None => write!(f, "[{base}, {idx}]"),
            },
        }
    }
}

/// Immediate or relocation operand for `movw`/`movt`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Mov16Imm {
    Imm { val: u32, hex: bool },
    Reloc(String),
}

impl fmt::Display for Mov16Imm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Imm { val, hex: true } => write!(f, "#0x{val:04X}"),
            Self::Imm { val, hex: false } => write!(f, "#{val}"),
            Self::Reloc(s) => write!(f, "{s}"),
        }
    }
}

/// Right-hand operand for `mov`/`movs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MovSrc {
    Reg(ArmReg),
    Imm { val: i64, hex: bool },
}

impl MovSrc {
    pub(crate) const fn uses_mask(self) -> u16 {
        match self {
            Self::Reg(r) => r.mask(),
            Self::Imm { .. } => 0,
        }
    }
}

impl fmt::Display for MovSrc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Reg(r) => write!(f, "{r}"),
            Self::Imm { val, hex: true } => write!(f, "#0x{:X}", val as u32),
            Self::Imm { val, hex: false } => write!(f, "#{val}"),
        }
    }
}

/// Right-hand operand for 3-operand data processing / `cmp` / `mvn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DpRhs {
    Imm { val: i64, hex: bool },
    Reg(ArmReg, Option<ShiftSpec>),
}

impl DpRhs {
    pub(crate) const fn uses_mask(self) -> u16 {
        match self {
            Self::Imm { .. } => 0,
            Self::Reg(r, _) => r.mask(),
        }
    }

    pub(crate) const fn needs_early_sources(self) -> bool {
        match self {
            Self::Reg(_, Some(sh)) => sh.needs_early_sources(),
            _ => false,
        }
    }
}

impl fmt::Display for DpRhs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Imm { val, hex: true } => write!(f, "#0x{:X}", val as u32),
            Self::Imm { val, hex: false } => write!(f, "#{val}"),
            Self::Reg(r, None) => write!(f, "{r}"),
            Self::Reg(r, Some(sh)) => write!(f, "{r}, {sh}"),
        }
    }
}

/// 3-operand data-processing opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DpOp {
    Add,
    Adc,
    Sub,
    Sbc,
    Rsb,
    And,
    Orr,
    Eor,
    Bic,
    Orn,
}

impl DpOp {
    pub(crate) const fn reads_flags(self) -> bool {
        matches!(self, Self::Adc | Self::Sbc)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Adc => "adc",
            Self::Sub => "sub",
            Self::Sbc => "sbc",
            Self::Rsb => "rsb",
            Self::And => "and",
            Self::Orr => "orr",
            Self::Eor => "eor",
            Self::Bic => "bic",
            Self::Orn => "orn",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<(Self, bool)> {
        let (base, set_flags) = match mn {
            "adds" => ("add", true),
            "adcs" => ("adc", true),
            "subs" => ("sub", true),
            "sbcs" => ("sbc", true),
            "rsbs" => ("rsb", true),
            "ands" => ("and", true),
            "orrs" => ("orr", true),
            "eors" => ("eor", true),
            "bics" => ("bic", true),
            "orns" => ("orn", true),
            other => (other, false),
        };
        let op = match base {
            "add" => Self::Add,
            "adc" => Self::Adc,
            "sub" => Self::Sub,
            "sbc" => Self::Sbc,
            "rsb" => Self::Rsb,
            "and" => Self::And,
            "orr" => Self::Orr,
            "eor" => Self::Eor,
            "bic" => Self::Bic,
            "orn" => Self::Orn,
            _ => return None,
        };
        Some((op, set_flags))
    }
}

/// 3-operand multiply / DSP / divide / pack opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Mul3Op {
    Mul,
    Muls,
    Sdiv,
    Udiv,
    Smmul,
    Smulwb,
    Smulwt,
    Smulbb,
    Smulbt,
    Smultb,
    Smultt,
    Smuad,
    Smusd,
    Sadd16,
    Ssub16,
    Uadd8,
    Usub8,
    Pkhbt,
    Pkhtb,
}

impl Mul3Op {
    pub(crate) const fn prod_extra_latency(self) -> u8 {
        match self {
            Self::Mul
            | Self::Muls
            | Self::Smmul
            | Self::Smulwb
            | Self::Smulwt
            | Self::Smulbb
            | Self::Smulbt
            | Self::Smultb
            | Self::Smultt
            | Self::Smuad
            | Self::Smusd => 1,
            Self::Sdiv
            | Self::Udiv
            | Self::Sadd16
            | Self::Ssub16
            | Self::Uadd8
            | Self::Usub8
            | Self::Pkhbt
            | Self::Pkhtb => 0,
        }
    }

    pub(crate) const fn is_schedulable_mul(self) -> bool {
        matches!(
            self,
            Self::Mul
                | Self::Smmul
                | Self::Smulwb
                | Self::Smulwt
                | Self::Smulbb
                | Self::Smulbt
                | Self::Smultb
                | Self::Smultt
        )
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Mul => "mul",
            Self::Muls => "muls",
            Self::Sdiv => "sdiv",
            Self::Udiv => "udiv",
            Self::Smmul => "smmul",
            Self::Smulwb => "smulwb",
            Self::Smulwt => "smulwt",
            Self::Smulbb => "smulbb",
            Self::Smulbt => "smulbt",
            Self::Smultb => "smultb",
            Self::Smultt => "smultt",
            Self::Smuad => "smuad",
            Self::Smusd => "smusd",
            Self::Sadd16 => "sadd16",
            Self::Ssub16 => "ssub16",
            Self::Uadd8 => "uadd8",
            Self::Usub8 => "usub8",
            Self::Pkhbt => "pkhbt",
            Self::Pkhtb => "pkhtb",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "mul" => Some(Self::Mul),
            "muls" => Some(Self::Muls),
            "sdiv" => Some(Self::Sdiv),
            "udiv" => Some(Self::Udiv),
            "smmul" => Some(Self::Smmul),
            "smulwb" => Some(Self::Smulwb),
            "smulwt" => Some(Self::Smulwt),
            "smulbb" => Some(Self::Smulbb),
            "smulbt" => Some(Self::Smulbt),
            "smultb" => Some(Self::Smultb),
            "smultt" => Some(Self::Smultt),
            "smuad" => Some(Self::Smuad),
            "smusd" => Some(Self::Smusd),
            "sadd16" => Some(Self::Sadd16),
            "ssub16" => Some(Self::Ssub16),
            "uadd8" => Some(Self::Uadd8),
            "usub8" => Some(Self::Usub8),
            "pkhbt" => Some(Self::Pkhbt),
            "pkhtb" => Some(Self::Pkhtb),
            _ => None,
        }
    }
}

/// 4-operand multiply-accumulate opcodes (`Rd, Rn, Rm, Ra`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Mul4Op {
    Mla,
    Mls,
    Smmla,
    Smlawb,
    Smlawt,
    Smlabb,
    Smlabt,
    Smlatb,
    Smlatt,
    Smlad,
    Smlsd,
}

impl Mul4Op {
    pub(crate) const fn is_schedulable_mac(self) -> bool {
        !matches!(self, Self::Smlad | Self::Smlsd)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Mla => "mla",
            Self::Mls => "mls",
            Self::Smmla => "smmla",
            Self::Smlawb => "smlawb",
            Self::Smlawt => "smlawt",
            Self::Smlabb => "smlabb",
            Self::Smlabt => "smlabt",
            Self::Smlatb => "smlatb",
            Self::Smlatt => "smlatt",
            Self::Smlad => "smlad",
            Self::Smlsd => "smlsd",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "mla" => Some(Self::Mla),
            "mls" => Some(Self::Mls),
            "smmla" => Some(Self::Smmla),
            "smlawb" => Some(Self::Smlawb),
            "smlawt" => Some(Self::Smlawt),
            "smlabb" => Some(Self::Smlabb),
            "smlabt" => Some(Self::Smlabt),
            "smlatb" => Some(Self::Smlatb),
            "smlatt" => Some(Self::Smlatt),
            "smlad" => Some(Self::Smlad),
            "smlsd" => Some(Self::Smlsd),
            _ => None,
        }
    }
}

/// 64-bit long multiply / multiply-accumulate opcodes (`RdLo, RdHi, Rn, Rm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum WideMulOp {
    Smull,
    Umull,
    Smlal,
    Umlal,
}

impl WideMulOp {
    pub(crate) const fn is_acc(self) -> bool {
        matches!(self, Self::Smlal | Self::Umlal)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Smull => "smull",
            Self::Umull => "umull",
            Self::Smlal => "smlal",
            Self::Umlal => "umlal",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "smull" => Some(Self::Smull),
            "umull" => Some(Self::Umull),
            "smlal" => Some(Self::Smlal),
            "umlal" => Some(Self::Umlal),
            _ => None,
        }
    }
}

/// Sign/zero extend opcodes (`uxtb`, `uxth`, `sxtb`, `sxth`, `sxtb16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ExtOp {
    Uxtb,
    Uxth,
    Sxtb,
    Sxth,
    Sxtb16,
}

impl ExtOp {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Uxtb => "uxtb",
            Self::Uxth => "uxth",
            Self::Sxtb => "sxtb",
            Self::Sxth => "sxth",
            Self::Sxtb16 => "sxtb16",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "uxtb" => Some(Self::Uxtb),
            "uxth" => Some(Self::Uxth),
            "sxtb" => Some(Self::Sxtb),
            "sxth" => Some(Self::Sxth),
            "sxtb16" => Some(Self::Sxtb16),
            _ => None,
        }
    }
}

/// Bitfield extract / insert opcodes (`ubfx`, `sbfx`, `bfi`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BfOp {
    Ubfx,
    Sbfx,
    Bfi,
}

impl BfOp {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ubfx => "ubfx",
            Self::Sbfx => "sbfx",
            Self::Bfi => "bfi",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "ubfx" => Some(Self::Ubfx),
            "sbfx" => Some(Self::Sbfx),
            "bfi" => Some(Self::Bfi),
            _ => None,
        }
    }
}

/// Comparison / bit-test opcodes (`cmp`, `cmn`, `tst`, `teq`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CmpOp {
    Cmp,
    Cmn,
    Tst,
    Teq,
}

impl CmpOp {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Cmp => "cmp",
            Self::Cmn => "cmn",
            Self::Tst => "tst",
            Self::Teq => "teq",
        }
    }

    pub(crate) fn parse(mn: &str) -> Option<Self> {
        match mn {
            "cmp" => Some(Self::Cmp),
            "cmn" => Some(Self::Cmn),
            "tst" => Some(Self::Tst),
            "teq" => Some(Self::Teq),
            _ => None,
        }
    }
}

/// Structured per-function metadata (replaces comment-string `[ret: ...]` / `[r9_vals: ...]`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ArmFnMeta {
    pub(crate) name: String,
    /// `0` for void (`[ret: none]`), `0b0001` for 32-bit (`[ret: r0]`), `0b0011` otherwise.
    pub(crate) ret_live_mask: u16,
    /// Private `[r9, #lo..#hi)` SSA scratch frame range (when present).
    pub(crate) r9_vals: Option<(u32, u32)>,
    /// Original header line when parsed from text (for exact formatting preservation).
    pub(crate) raw_header: Option<String>,
}

impl ArmFnMeta {
    pub(crate) fn parse_header_line(line: &str) -> Option<Self> {
        let rest = line.strip_prefix("// fn ")?;
        let name = rest.split_whitespace().next()?.to_string();
        let ret_live_mask = if rest.contains("[ret: none]") {
            0
        } else if rest.contains("[ret: r0]") {
            0b0001
        } else if let Some(idx) = rest.find("[ret_live: ") {
            let tail = &rest[idx + 11..];
            tail.find(']')
                .and_then(|end| {
                    let s = tail[..end].trim();
                    let s = s
                        .strip_prefix("0x")
                        .or_else(|| s.strip_prefix("0X"))
                        .unwrap_or(s);
                    u16::from_str_radix(s, 16).ok()
                })
                .unwrap_or(0b0011)
        } else {
            0b0011
        };
        let r9_vals = rest.find("[r9_vals: ").and_then(|idx| {
            let tail = &rest[idx + 10..];
            let end = tail.find(']')?;
            let (lo_s, hi_s) = tail[..end].split_once("..")?;
            Some((lo_s.trim().parse().ok()?, hi_s.trim().parse().ok()?))
        });
        Some(Self {
            name,
            ret_live_mask,
            r9_vals,
            raw_header: Some(line.to_string()),
        })
    }

    pub(crate) fn format_header(&self) -> String {
        if let Some(raw) = &self.raw_header {
            return raw.clone();
        }
        let rt = match self.ret_live_mask {
            0 => " [ret: none]",
            0b0001 => " [ret: r0]",
            _ => "",
        };
        match self.r9_vals {
            Some((lo, hi)) => format!("// fn {}{rt} [r9_vals: {lo}..{hi}]", self.name),
            None => format!("// fn {}{rt}", self.name),
        }
    }
}

/// Pure typed Thumb-2 Low-level IR instruction / stream item.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ArmInst {
    FnHeader(ArmFnMeta),
    Label(String),
    Directive(String),
    Comment(String),
    Blank,
    InlineAsmBegin(String),
    InlineAsmEnd(String),
    Mov {
        dst: ArmReg,
        src: MovSrc,
        set_flags: bool,
        cond: Option<ArmCond>,
    },
    Mvn {
        dst: ArmReg,
        src: DpRhs,
        set_flags: bool,
        cond: Option<ArmCond>,
    },
    Movw {
        dst: ArmReg,
        imm: Mov16Imm,
        cond: Option<ArmCond>,
    },
    Movt {
        dst: ArmReg,
        imm: Mov16Imm,
        cond: Option<ArmCond>,
    },
    Dp {
        op: DpOp,
        dst: ArmReg,
        lhs: ArmReg,
        rhs: DpRhs,
        set_flags: bool,
        cond: Option<ArmCond>,
    },
    Shift {
        op: ShiftOp,
        dst: ArmReg,
        lhs: ArmReg,
        amt: ShiftAmt,
        set_flags: bool,
        cond: Option<ArmCond>,
    },
    Ext {
        op: ExtOp,
        dst: ArmReg,
        src: ArmReg,
        cond: Option<ArmCond>,
    },
    BitField {
        op: BfOp,
        dst: ArmReg,
        src: ArmReg,
        lsb: u8,
        width: u8,
        cond: Option<ArmCond>,
    },
    Sat {
        signed: bool,
        dst: ArmReg,
        bits: u8,
        src: ArmReg,
        shift: Option<ShiftSpec>,
        cond: Option<ArmCond>,
    },
    Mul3 {
        op: Mul3Op,
        dst: ArmReg,
        lhs: ArmReg,
        rhs: ArmReg,
        shift: Option<ShiftSpec>,
        cond: Option<ArmCond>,
    },
    Mul4 {
        op: Mul4Op,
        dst: ArmReg,
        rn: ArmReg,
        rm: ArmReg,
        ra: ArmReg,
        cond: Option<ArmCond>,
    },
    WideMul {
        op: WideMulOp,
        rd_lo: ArmReg,
        rd_hi: ArmReg,
        rn: ArmReg,
        rm: ArmReg,
        cond: Option<ArmCond>,
    },
    Cmp {
        op: CmpOp,
        lhs: ArmReg,
        rhs: DpRhs,
        cond: Option<ArmCond>,
    },
    Mem {
        op: ArmMemOp,
        reg: ArmReg,
        addr: ArmAddr,
        cond: Option<ArmCond>,
    },
    Push(String),
    Pop(String),
    B {
        target: String,
        cond: Option<ArmCond>,
    },
    Cbz {
        non_zero: bool,
        reg: ArmReg,
        target: String,
    },
    Bl(String),
    Blx(ArmReg),
    Bx(ArmReg),
    /// First-class Thumb-2 byte jump table (`tbb [pc, rIdx]` + table label + target labels).
    Tbb {
        idx: ArmReg,
        table_label: String,
        targets: Vec<String>,
    },
    /// First-class Thumb-2 IT block header (`it`, `itt`, `ite`, ..., up to 4 slots).
    It {
        /// Suffix after `it` (0..=3 `'t'`/`'e'` chars); total predicated slots = `mask.len() + 1`.
        mask: String,
        cond: ArmCond,
    },
    Nop,
    RetPlaceholder,
    /// Fallback for inline `asm!`, system/barrier ops (`dsb`, `isb`, `cpsid`, `ldmia`), or raw text.
    Raw(String),
}

impl ArmInst {
    /// Returns the label name if this item defines a label.
    #[inline]
    pub(crate) fn label_name(&self) -> Option<&str> {
        match self {
            Self::Label(l) => Some(l.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn is_trivia(&self) -> bool {
        matches!(self, Self::Comment(_) | Self::Blank | Self::FnHeader(_))
    }

    /// Number of predicated instructions guarded by an `it*` header (`1..=4`), or `0` otherwise.
    #[inline]
    pub(crate) fn it_slot_count(&self) -> usize {
        match self {
            Self::It { mask, .. } => mask.len() + 1,
            _ => 0,
        }
    }

    /// Returns `true` if this instruction is predicated (carries an IT condition code).
    #[inline]
    pub(crate) fn is_predicated(&self) -> bool {
        match self {
            Self::Mov { cond, .. }
            | Self::Mvn { cond, .. }
            | Self::Movw { cond, .. }
            | Self::Movt { cond, .. }
            | Self::Dp { cond, .. }
            | Self::Shift { cond, .. }
            | Self::Ext { cond, .. }
            | Self::BitField { cond, .. }
            | Self::Sat { cond, .. }
            | Self::Mul3 { cond, .. }
            | Self::Mul4 { cond, .. }
            | Self::WideMul { cond, .. }
            | Self::Cmp { cond, .. }
            | Self::Mem { cond, .. } => cond.is_some(),
            _ => false,
        }
    }

    /// Returns `(uses_mask, defs_mask)` over `r0..=r15`, ignoring IT predication.
    pub(crate) fn unpredicated_use_def_masks(&self) -> (u16, u16) {
        match self {
            Self::FnHeader(_)
            | Self::Label(_)
            | Self::Directive(_)
            | Self::Comment(_)
            | Self::Blank
            | Self::InlineAsmBegin(_)
            | Self::InlineAsmEnd(_)
            | Self::It { .. }
            | Self::Nop
            | Self::RetPlaceholder => (0, 0),
            Self::Mov { dst, src, .. } => (src.uses_mask(), dst.mask()),
            Self::Mvn { dst, src, .. } => (src.uses_mask(), dst.mask()),
            Self::Movw { dst, .. } => (0, dst.mask()),
            Self::Movt { dst, .. } => (dst.mask(), dst.mask()),
            Self::Dp { dst, lhs, rhs, .. } => (lhs.mask() | rhs.uses_mask(), dst.mask()),
            Self::Shift { dst, lhs, amt, .. } => (lhs.mask() | amt.uses_mask(), dst.mask()),
            Self::Ext { dst, src, .. } | Self::Sat { dst, src, .. } => (src.mask(), dst.mask()),
            Self::BitField { op, dst, src, .. } => {
                let u = match op {
                    BfOp::Bfi => dst.mask() | src.mask(),
                    BfOp::Ubfx | BfOp::Sbfx => src.mask(),
                };
                (u, dst.mask())
            }
            Self::Mul3 { dst, lhs, rhs, .. } => (lhs.mask() | rhs.mask(), dst.mask()),
            Self::Mul4 {
                dst, rn, rm, ra, ..
            } => (rn.mask() | rm.mask() | ra.mask(), dst.mask()),
            Self::WideMul {
                op,
                rd_lo,
                rd_hi,
                rn,
                rm,
                ..
            } => {
                let d = rd_lo.mask() | rd_hi.mask();
                let u = rn.mask() | rm.mask() | if op.is_acc() { d } else { 0 };
                (u, d)
            }
            Self::Cmp { lhs, rhs, .. } => (lhs.mask() | rhs.uses_mask(), 0),
            Self::Mem { op, reg, addr, .. } => {
                if op.is_load() {
                    (addr.addr_regs_mask(), reg.mask() | addr.writeback_mask())
                } else {
                    (addr.addr_regs_mask() | reg.mask(), addr.writeback_mask())
                }
            }
            Self::Push(regs) => (reg_list_mask(regs), 0),
            Self::Pop(regs) => {
                let u = if regs.contains("pc") { 0b0011 } else { 0 };
                (u, reg_list_mask(regs))
            }
            Self::B { .. } => (0, 0),
            Self::Cbz { reg, .. } => (reg.mask(), 0),
            Self::Bl(_) => (0b1111, 0b0101_0000_0000_1111), // r0..r3 + r12 + lr
            Self::Blx(r) => (0b1111 | r.mask(), 0b0101_0000_0000_1111),
            Self::Bx(r) => (if *r == ArmReg::LR { 0b0011 } else { r.mask() }, 0),
            Self::Tbb { idx, .. } => (idx.mask(), 0),
            Self::Raw(s) => (raw_mentioned_mask(s), 0),
        }
    }

    /// Returns every register over `r0..=r15` this instruction may overwrite, predicated or not.
    ///
    /// Forward value tracking and "is `rX` still intact?" checks must use this mask. The defs of
    /// [`Self::use_def_masks`] are *kills*: they leave out predicated writes, which keep the old
    /// value alive on the untaken path but still end what was known about the register.
    pub(crate) fn written_mask(&self) -> u16 {
        const ALL_GP_AND_LR: u16 = 0x5FFF;
        match self {
            // Register lists may name ranges (`{r0-r3}`), so assume every register.
            Self::Raw(s) if s.contains('{') => ALL_GP_AND_LR,
            Self::Raw(s) => raw_mentioned_mask(s),
            _ => self.unpredicated_use_def_masks().1,
        }
    }

    /// Returns `(uses_mask, kills_mask)` over `r0..=r15` for liveness. A predicated instruction
    /// kills nothing: its destinations count as uses because the old value may survive.
    /// Use [`Self::written_mask`] to ask whether a register is overwritten.
    pub(crate) fn use_def_masks(&self, in_it: bool) -> (u16, u16) {
        let (u, d) = self.unpredicated_use_def_masks();
        if in_it || self.is_predicated() {
            (u | d, 0)
        } else {
            (u, d)
        }
    }

    /// Format this instruction into its canonical Thumb-2 Unified Assembly text.
    pub(crate) fn format_asm(&self) -> String {
        let fmt_cond = |c: Option<ArmCond>| c.map_or("", ArmCond::as_str);
        match self {
            Self::FnHeader(meta) => meta.format_header(),
            Self::Label(l) => format!("{l}:"),
            Self::Directive(s)
            | Self::Comment(s)
            | Self::InlineAsmBegin(s)
            | Self::InlineAsmEnd(s)
            | Self::Raw(s) => s.clone(),
            Self::Blank => String::new(),
            Self::Mov {
                dst,
                src,
                set_flags,
                cond,
            } => {
                let s = if *set_flags { "s" } else { "" };
                format!("    mov{s}{} {dst}, {src}", fmt_cond(*cond))
            }
            Self::Mvn {
                dst,
                src,
                set_flags,
                cond,
            } => {
                let s = if *set_flags { "s" } else { "" };
                format!("    mvn{s}{} {dst}, {src}", fmt_cond(*cond))
            }
            Self::Movw { dst, imm, cond } => {
                format!("    movw{} {dst}, {imm}", fmt_cond(*cond))
            }
            Self::Movt { dst, imm, cond } => {
                format!("    movt{} {dst}, {imm}", fmt_cond(*cond))
            }
            Self::Dp {
                op,
                dst,
                lhs,
                rhs,
                set_flags,
                cond,
            } => {
                let s = if *set_flags { "s" } else { "" };
                format!(
                    "    {}{s}{} {dst}, {lhs}, {rhs}",
                    op.as_str(),
                    fmt_cond(*cond)
                )
            }
            Self::Shift {
                op,
                dst,
                lhs,
                amt,
                set_flags,
                cond,
            } => {
                let s = if *set_flags { "s" } else { "" };
                format!(
                    "    {}{s}{} {dst}, {lhs}, {amt}",
                    op.as_str(),
                    fmt_cond(*cond)
                )
            }
            Self::Ext { op, dst, src, cond } => {
                format!("    {}{} {dst}, {src}", op.as_str(), fmt_cond(*cond))
            }
            Self::BitField {
                op,
                dst,
                src,
                lsb,
                width,
                cond,
            } => {
                format!(
                    "    {}{} {dst}, {src}, #{lsb}, #{width}",
                    op.as_str(),
                    fmt_cond(*cond)
                )
            }
            Self::Sat {
                signed,
                dst,
                bits,
                src,
                shift,
                cond,
            } => {
                let mn = if *signed { "ssat" } else { "usat" };
                match shift {
                    Some(sh) => format!("    {mn}{} {dst}, #{bits}, {src}, {sh}", fmt_cond(*cond)),
                    None => format!("    {mn}{} {dst}, #{bits}, {src}", fmt_cond(*cond)),
                }
            }
            Self::Mul3 {
                op,
                dst,
                lhs,
                rhs,
                shift,
                cond,
            } => match shift {
                Some(sh) => format!(
                    "    {}{} {dst}, {lhs}, {rhs}, {sh}",
                    op.as_str(),
                    fmt_cond(*cond)
                ),
                None => format!("    {}{} {dst}, {lhs}, {rhs}", op.as_str(), fmt_cond(*cond)),
            },
            Self::Mul4 {
                op,
                dst,
                rn,
                rm,
                ra,
                cond,
            } => format!(
                "    {}{} {dst}, {rn}, {rm}, {ra}",
                op.as_str(),
                fmt_cond(*cond)
            ),
            Self::WideMul {
                op,
                rd_lo,
                rd_hi,
                rn,
                rm,
                cond,
            } => format!(
                "    {}{} {rd_lo}, {rd_hi}, {rn}, {rm}",
                op.as_str(),
                fmt_cond(*cond)
            ),
            Self::Cmp { op, lhs, rhs, cond } => {
                format!("    {}{} {lhs}, {rhs}", op.as_str(), fmt_cond(*cond))
            }
            Self::Mem {
                op,
                reg,
                addr,
                cond,
            } => format!("    {}{} {reg}, {addr}", op.as_str(), fmt_cond(*cond)),
            Self::Push(regs) => format!("    push {regs}"),
            Self::Pop(regs) => format!("    pop {regs}"),
            Self::B { target, cond } => format!("    b{} {target}", fmt_cond(*cond)),
            Self::Cbz {
                non_zero,
                reg,
                target,
            } => {
                let mn = if *non_zero { "cbnz" } else { "cbz" };
                format!("    {mn} {reg}, {target}")
            }
            Self::Bl(sym) => format!("    bl {sym}"),
            Self::Blx(r) => format!("    blx {r}"),
            Self::Bx(r) => {
                if *r == ArmReg::LR {
                    "    bx lr".to_string()
                } else {
                    format!("    bx {r}")
                }
            }
            Self::Tbb {
                idx,
                table_label,
                targets,
            } => {
                let mut s = format!("    tbb [pc, {idx}]\n{table_label}:");
                for tgt in targets {
                    s.push_str(&format!("\n    .byte ({tgt} - {table_label}) / 2"));
                }
                s.push_str("\n    .align 2");
                s
            }
            Self::It { mask, cond } => format!("    it{mask} {}", cond.as_str()),
            Self::Nop => "    nop".to_string(),
            Self::RetPlaceholder => "    __AUN_FN_RET__".to_string(),
        }
    }

    /// Parse a single ARM Thumb-2 assembly line into a typed [`ArmInst`].
    pub(crate) fn parse_line(line: &str) -> Self {
        let t = line.trim();
        if t.is_empty() {
            return Self::Blank;
        }
        if t.starts_with(crate::codegen::inline_asm::INLINE_ASM_BEGIN_PREFIX)
            || t.starts_with("; @aun_inline_asm_begin")
        {
            return Self::InlineAsmBegin(line.to_string());
        }
        if t.starts_with(crate::codegen::inline_asm::INLINE_ASM_END_PREFIX)
            || t.starts_with("; @aun_inline_asm_end")
        {
            return Self::InlineAsmEnd(line.to_string());
        }
        if let Some(meta) = ArmFnMeta::parse_header_line(line) {
            return Self::FnHeader(meta);
        }
        if t.starts_with("//") || t.starts_with('@') || t.starts_with(';') {
            return Self::Comment(line.to_string());
        }
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.is_empty()
            && !lbl.contains(' ')
            && !lbl.contains('\t')
        {
            return Self::Label(lbl.to_string());
        }
        if t.starts_with('.') {
            return Self::Directive(line.to_string());
        }
        if t == "__AUN_FN_RET__" {
            return Self::RetPlaceholder;
        }
        // Preserve lines with inline trailing comments verbatim in `Raw`.
        if t.contains('@') || t.contains("//") {
            return Self::Raw(line.to_string());
        }
        parse_core_arm_inst(t).unwrap_or_else(|| Self::Raw(line.to_string()))
    }
}

/// Parse an entire ARM assembly listing into typed [`ArmInst`] items (preserving inline
/// `asm!` blocks verbatim and folding `tbb` jump tables into first-class [`ArmInst::Tbb`]).
pub(crate) fn parse_stream(asm: &str) -> Vec<ArmInst> {
    let raw_lines: Vec<&str> = asm.lines().collect();
    let mut out = Vec::with_capacity(raw_lines.len());
    let mut in_asm = false;
    let mut i = 0usize;
    while i < raw_lines.len() {
        let line = raw_lines[i];
        let t = line.trim();
        if t.starts_with(crate::codegen::inline_asm::INLINE_ASM_BEGIN_PREFIX)
            || t.starts_with("; @aun_inline_asm_begin")
        {
            in_asm = true;
            out.push(ArmInst::InlineAsmBegin(line.to_string()));
            i += 1;
            continue;
        }
        if t.starts_with(crate::codegen::inline_asm::INLINE_ASM_END_PREFIX)
            || t.starts_with("; @aun_inline_asm_end")
        {
            in_asm = false;
            out.push(ArmInst::InlineAsmEnd(line.to_string()));
            i += 1;
            continue;
        }
        if in_asm {
            out.push(ArmInst::Raw(line.to_string()));
            i += 1;
            continue;
        }

        // Recognize `tbb [pc, rIdx]` + `tbl_lbl:` + `.byte (tgt - tbl_lbl) / 2` + `.align 2`.
        if let Some(rest) = t.strip_prefix("tbb ")
            && let Some(inner) = rest
                .trim()
                .strip_prefix("[pc,")
                .and_then(|s| s.strip_suffix(']'))
            && let Some(idx) = ArmReg::parse(inner.trim())
            && i + 1 < raw_lines.len()
            && let Some(tbl_lbl) = raw_lines[i + 1].trim().strip_suffix(':')
        {
            let mut targets = Vec::new();
            let mut k = i + 2;
            while k < raw_lines.len() {
                let kt = raw_lines[k].trim();
                if let Some(tgt) = parse_tbb_byte_entry(kt, tbl_lbl) {
                    targets.push(tgt.to_string());
                    k += 1;
                } else {
                    break;
                }
            }
            if !targets.is_empty() && k < raw_lines.len() && raw_lines[k].trim() == ".align 2" {
                out.push(ArmInst::Tbb {
                    idx,
                    table_label: tbl_lbl.to_string(),
                    targets,
                });
                i = k + 1;
                continue;
            }
        }

        out.push(ArmInst::parse_line(line));
        i += 1;
    }
    out
}

/// Render a typed [`ArmInst`] stream back to canonical ARM Thumb-2 assembly text.
pub(crate) fn render_stream(insts: &[ArmInst], trailing_newline: bool) -> String {
    let mut out = String::with_capacity(insts.len() * 28);
    for (idx, inst) in insts.iter().enumerate() {
        out.push_str(&inst.format_asm());
        if idx + 1 < insts.len() || trailing_newline {
            out.push('\n');
        }
    }
    out
}

/// Partition an [`ArmInst`] stream into per-function [`aun_ir::lir_opt::FnUnit`] chunks
/// split at [`ArmInst::FnHeader`] boundaries.
#[cfg(test)]
pub(crate) fn split_fn_units(insts: Vec<ArmInst>) -> Vec<aun_ir::lir_opt::FnUnit<ArmInst>> {
    let mut units = Vec::new();
    let mut cur = Vec::new();
    let mut cur_is_code = false;
    for inst in insts {
        if matches!(inst, ArmInst::FnHeader(_)) {
            if !cur.is_empty() {
                units.push(if cur_is_code {
                    aun_ir::lir_opt::FnUnit::code(cur)
                } else {
                    aun_ir::lir_opt::FnUnit::non_code(cur)
                });
                cur = Vec::new();
            }
            cur_is_code = true;
        }
        cur.push(inst);
    }
    if !cur.is_empty() {
        units.push(if cur_is_code {
            aun_ir::lir_opt::FnUnit::code(cur)
        } else {
            aun_ir::lir_opt::FnUnit::non_code(cur)
        });
    }
    units
}

fn parse_tbb_byte_entry<'a>(line: &'a str, table_label: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(".byte (")?;
    let expected_suffix = format!(" - {table_label}) / 2");
    rest.strip_suffix(&expected_suffix)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(crate) fn parse_imm_i32(tok: &str) -> Option<i32> {
    let s = tok.trim().strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok().map(|v| v as i32)
    } else {
        s.parse::<i32>().ok()
    }
}

fn parse_imm_with_hex(tok: &str) -> Option<(i64, bool)> {
    let s = tok.trim().strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16)
            .ok()
            .map(|v| (i64::from(v), true))
    } else {
        s.parse::<i64>()
            .ok()
            .filter(|&v| v >= i64::from(i32::MIN) && v <= i64::from(u32::MAX))
            .map(|v| (v, false))
    }
}

fn split_operands(ops: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in ops.char_indices() {
        match ch {
            '[' | '{' => depth += 1,
            ']' | '}' => depth = depth.saturating_sub(1),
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

/// Strips an optional trailing ARM condition suffix from a mnemonic (excluding mnemonics
/// whose base spelling ends in a condition code like `bics`, `mls`, `smulbt`, `blt`, etc.).
fn split_mn_cond(mn: &str) -> (&str, Option<ArmCond>) {
    // Try base mnemonic directly first; only peel 2-char cond suffix if base didn't match.
    if mn.len() >= 4
        && let Some(c) = ArmCond::parse(&mn[mn.len() - 2..])
    {
        return (&mn[..mn.len() - 2], Some(c));
    }
    (mn, None)
}

fn parse_dp_rhs(ops: &[&str]) -> Option<DpRhs> {
    match ops.len() {
        1 => {
            if let Some(r) = ArmReg::parse(ops[0]) {
                Some(DpRhs::Reg(r, None))
            } else if let Some((val, hex)) = parse_imm_with_hex(ops[0]) {
                Some(DpRhs::Imm { val, hex })
            } else {
                None
            }
        }
        2 => {
            let r = ArmReg::parse(ops[0])?;
            let sh = ShiftSpec::parse(ops[1])?;
            Some(DpRhs::Reg(r, Some(sh)))
        }
        _ => None,
    }
}

fn parse_arm_addr(ops: &[&str]) -> Option<ArmAddr> {
    if ops.is_empty() || ops.len() > 2 {
        return None;
    }
    let bracket = ops[0].trim();
    if ops.len() == 2 {
        // Post-indexed `[rB], #off`
        let inner = bracket.strip_prefix('[')?.strip_suffix(']')?.trim();
        let base = ArmReg::parse(inner)?;
        let off = parse_imm_i32(ops[1])?;
        return Some(ArmAddr::PostIdx { base, off });
    }
    if let Some(inner) = bracket.strip_prefix('[').and_then(|s| s.strip_suffix("]!")) {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() != 2 {
            return None;
        }
        let base = ArmReg::parse(parts[0])?;
        let off = parse_imm_i32(parts[1])?;
        return Some(ArmAddr::PreIdx { base, off });
    }
    let inner = bracket.strip_prefix('[')?.strip_suffix(']')?;
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    let base = ArmReg::parse(parts[0])?;
    match parts.len() {
        1 => Some(ArmAddr::BaseImm {
            base,
            off: 0,
            explicit_zero: false,
        }),
        2 => {
            if let Some(off) = parse_imm_i32(parts[1]) {
                Some(ArmAddr::BaseImm {
                    base,
                    off,
                    explicit_zero: off == 0,
                })
            } else {
                ArmReg::parse(parts[1]).map(|idx| ArmAddr::BaseReg {
                    base,
                    idx,
                    shift: None,
                })
            }
        }
        3 => {
            let idx = ArmReg::parse(parts[1])?;
            let shift = ShiftSpec::parse(parts[2])?;
            Some(ArmAddr::BaseReg {
                base,
                idx,
                shift: Some(shift),
            })
        }
        _ => None,
    }
}

fn parse_core_arm_inst(t: &str) -> Option<ArmInst> {
    if t == "nop" {
        return Some(ArmInst::Nop);
    }
    let (raw_mn, ops_str) = t.split_once(char::is_whitespace)?;
    // Preserve `.w`/`.n` width-qualified mnemonics in `Raw` so formatting never loses `.w`/`.n`.
    if raw_mn.contains('.') {
        return None;
    }
    let mn = raw_mn.to_ascii_lowercase();
    let ops_str = ops_str.trim();

    // IT block header: `it`, `itt`, `ite`, `ittt`, `itte`, `itet`, `itee` (1..=4 slots).
    if let Some(mask) = mn.strip_prefix("it")
        && mask.len() <= 3
        && mask.bytes().all(|b| b == b't' || b == b'e')
        && let Some(cond) = ArmCond::parse(ops_str)
    {
        return Some(ArmInst::It {
            mask: mask.to_string(),
            cond,
        });
    }

    if mn == "push" {
        return Some(ArmInst::Push(ops_str.to_string()));
    }
    if mn == "pop" {
        return Some(ArmInst::Pop(ops_str.to_string()));
    }
    if mn == "b" {
        return (!ops_str.contains(' ')).then(|| ArmInst::B {
            target: ops_str.to_string(),
            cond: None,
        });
    }
    if mn == "bl" {
        return (!ops_str.contains(' ')).then(|| ArmInst::Bl(ops_str.to_string()));
    }
    if mn == "blx" {
        return ArmReg::parse(ops_str).map(ArmInst::Blx);
    }
    if mn == "bx" {
        return ArmReg::parse(ops_str).map(ArmInst::Bx);
    }
    if let Some(cc_s) = mn.strip_prefix('b')
        && let Some(cond) = ArmCond::parse(cc_s)
        && !ops_str.contains(' ')
    {
        return Some(ArmInst::B {
            target: ops_str.to_string(),
            cond: Some(cond),
        });
    }

    let ops = split_operands(ops_str);
    if ops.is_empty() {
        return None;
    }

    if matches!(mn.as_str(), "cbz" | "cbnz") && ops.len() == 2 {
        let reg = ArmReg::parse(ops[0])?;
        return Some(ArmInst::Cbz {
            non_zero: mn == "cbnz",
            reg,
            target: ops[1].to_string(),
        });
    }

    // Try unconditional forms first, then conditional (`<base><cond>`) forms.
    if let Some(inst) = parse_non_branch_with_cond(&mn, None, &ops) {
        return Some(inst);
    }
    let (base, cond) = split_mn_cond(&mn);
    if let Some(c) = cond {
        return parse_non_branch_with_cond(base, Some(c), &ops);
    }
    None
}

fn parse_non_branch_with_cond(mn: &str, cond: Option<ArmCond>, ops: &[&str]) -> Option<ArmInst> {
    // Load / store family.
    if let Some(op) = ArmMemOp::parse(mn)
        && (2..=3).contains(&ops.len())
    {
        let reg = ArmReg::parse(ops[0])?;
        let addr = parse_arm_addr(&ops[1..])?;
        return Some(ArmInst::Mem {
            op,
            reg,
            addr,
            cond,
        });
    }

    // `mov` / `movs`
    if matches!(mn, "mov" | "movs") && ops.len() == 2 {
        let dst = ArmReg::parse(ops[0])?;
        let src = if let Some(r) = ArmReg::parse(ops[1]) {
            MovSrc::Reg(r)
        } else if let Some((val, hex)) = parse_imm_with_hex(ops[1]) {
            MovSrc::Imm { val, hex }
        } else {
            return None;
        };
        return Some(ArmInst::Mov {
            dst,
            src,
            set_flags: mn == "movs",
            cond,
        });
    }

    // `mvn` / `mvns`
    if matches!(mn, "mvn" | "mvns") && (2..=3).contains(&ops.len()) {
        let dst = ArmReg::parse(ops[0])?;
        let src = parse_dp_rhs(&ops[1..])?;
        return Some(ArmInst::Mvn {
            dst,
            src,
            set_flags: mn == "mvns",
            cond,
        });
    }

    // `movw` / `movt`
    if matches!(mn, "movw" | "movt") && ops.len() == 2 {
        let dst = ArmReg::parse(ops[0])?;
        let imm = if let Some((val, hex)) = parse_imm_with_hex(ops[1])
            && (0..=0xFFFF).contains(&val)
        {
            Mov16Imm::Imm {
                val: val as u32,
                hex,
            }
        } else if ops[1].starts_with("#:lower16:") || ops[1].starts_with("#:upper16:") {
            Mov16Imm::Reloc(ops[1].to_string())
        } else {
            return None;
        };
        return Some(if mn == "movw" {
            ArmInst::Movw { dst, imm, cond }
        } else {
            ArmInst::Movt { dst, imm, cond }
        });
    }

    // 2- or 3-operand data processing: `add`/`sub`/`adc`/`sbc`/`rsb`/`and`/`orr`/`eor`/`bic`/`orn`
    if let Some((op, set_flags)) = DpOp::parse(mn)
        && (2..=4).contains(&ops.len())
    {
        let dst = ArmReg::parse(ops[0])?;
        let (lhs, rhs) = if ops.len() == 2 {
            (dst, parse_dp_rhs(&ops[1..])?)
        } else {
            (ArmReg::parse(ops[1])?, parse_dp_rhs(&ops[2..])?)
        };
        return Some(ArmInst::Dp {
            op,
            dst,
            lhs,
            rhs,
            set_flags,
            cond,
        });
    }

    // Standalone shifts: `lsl`/`lsr`/`asr`/`ror` (+ optional `s`)
    if let Some((sh_op, set_flags)) = parse_shift_mn(mn)
        && ops.len() == 3
    {
        let dst = ArmReg::parse(ops[0])?;
        let lhs = ArmReg::parse(ops[1])?;
        let amt = if let Some(r) = ArmReg::parse(ops[2]) {
            ShiftAmt::Reg(r)
        } else if let Some(v) = parse_imm_i32(ops[2])
            && let Ok(k) = u8::try_from(v)
        {
            ShiftAmt::Imm(k)
        } else {
            return None;
        };
        return Some(ArmInst::Shift {
            op: sh_op,
            dst,
            lhs,
            amt,
            set_flags,
            cond,
        });
    }

    // Sign/zero extend: `uxtb`, `uxth`, `sxtb`, `sxth`
    if let Some(op) = ExtOp::parse(mn)
        && ops.len() == 2
    {
        let dst = ArmReg::parse(ops[0])?;
        let src = ArmReg::parse(ops[1])?;
        return Some(ArmInst::Ext { op, dst, src, cond });
    }

    // Bitfield extract / insert: `ubfx`, `sbfx`, `bfi`
    if let Some(op) = BfOp::parse(mn)
        && ops.len() == 4
    {
        let dst = ArmReg::parse(ops[0])?;
        let src = ArmReg::parse(ops[1])?;
        let lsb = u8::try_from(parse_imm_i32(ops[2])?).ok()?;
        let width = u8::try_from(parse_imm_i32(ops[3])?).ok()?;
        return Some(ArmInst::BitField {
            op,
            dst,
            src,
            lsb,
            width,
            cond,
        });
    }

    // Saturation: `ssat`/`usat Rd, #bits, Rn [, shift]`
    if matches!(mn, "ssat" | "usat") && (3..=4).contains(&ops.len()) {
        let dst = ArmReg::parse(ops[0])?;
        let bits = u8::try_from(parse_imm_i32(ops[1])?).ok()?;
        let src = ArmReg::parse(ops[2])?;
        let shift = match ops.get(3) {
            Some(s) => Some(ShiftSpec::parse(s)?),
            None => None,
        };
        return Some(ArmInst::Sat {
            signed: mn == "ssat",
            dst,
            bits,
            src,
            shift,
            cond,
        });
    }

    // 64-bit long multiplies: `smull`/`umull`/`smlal`/`umlal RdLo, RdHi, Rn, Rm`
    if let Some(op) = WideMulOp::parse(mn)
        && ops.len() == 4
    {
        return Some(ArmInst::WideMul {
            op,
            rd_lo: ArmReg::parse(ops[0])?,
            rd_hi: ArmReg::parse(ops[1])?,
            rn: ArmReg::parse(ops[2])?,
            rm: ArmReg::parse(ops[3])?,
            cond,
        });
    }

    // 4-operand MAC: `mla`/`mls`/`smmla`/`smlawb`/...
    if let Some(op) = Mul4Op::parse(mn)
        && ops.len() == 4
    {
        return Some(ArmInst::Mul4 {
            op,
            dst: ArmReg::parse(ops[0])?,
            rn: ArmReg::parse(ops[1])?,
            rm: ArmReg::parse(ops[2])?,
            ra: ArmReg::parse(ops[3])?,
            cond,
        });
    }

    // 3-operand mul / div / DSP / pkhbt
    if let Some(op) = Mul3Op::parse(mn)
        && (3..=4).contains(&ops.len())
    {
        let dst = ArmReg::parse(ops[0])?;
        let lhs = ArmReg::parse(ops[1])?;
        let rhs = ArmReg::parse(ops[2])?;
        let shift = match ops.get(3) {
            Some(s) => Some(ShiftSpec::parse(s)?),
            None => None,
        };
        return Some(ArmInst::Mul3 {
            op,
            dst,
            lhs,
            rhs,
            shift,
            cond,
        });
    }

    // Comparisons: `cmp`, `cmn`, `tst`, `teq`
    if let Some(op) = CmpOp::parse(mn)
        && (2..=3).contains(&ops.len())
    {
        let lhs = ArmReg::parse(ops[0])?;
        let rhs = parse_dp_rhs(&ops[1..])?;
        return Some(ArmInst::Cmp { op, lhs, rhs, cond });
    }

    None
}

fn parse_shift_mn(mn: &str) -> Option<(ShiftOp, bool)> {
    match mn {
        "lsl" => Some((ShiftOp::Lsl, false)),
        "lsls" => Some((ShiftOp::Lsl, true)),
        "lsr" => Some((ShiftOp::Lsr, false)),
        "lsrs" => Some((ShiftOp::Lsr, true)),
        "asr" => Some((ShiftOp::Asr, false)),
        "asrs" => Some((ShiftOp::Asr, true)),
        "ror" => Some((ShiftOp::Ror, false)),
        "rors" => Some((ShiftOp::Ror, true)),
        _ => None,
    }
}

pub(crate) fn reg_list_mask(list: &str) -> u16 {
    let inner = list.trim().trim_start_matches('{').trim_end_matches('}');
    let mut mask = 0u16;
    for part in inner.split(',') {
        let p = part.trim();
        if let Some((a, b)) = p.split_once('-')
            && let (Some(ra), Some(rb)) = (ArmReg::parse(a), ArmReg::parse(b))
        {
            for r in ra.0.min(rb.0)..=ra.0.max(rb.0) {
                mask |= 1u16 << r;
            }
        } else if let Some(r) = ArmReg::parse(p) {
            mask |= r.mask();
        }
    }
    mask
}

pub(crate) fn raw_mentioned_mask(text: &str) -> u16 {
    let mut m = 0u16;
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if let Some(r) = ArmReg::parse(tok) {
            m |= r.mask();
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_lir_roundtrips_thumb2_dsp_it_and_tbb_forms() {
        let sample = "\
// fn mix_step [ret: r0] [r9_vals: 32..160]
mix_step:
    push {r4-r11, lr}
    movw r12, #0x1234
    movt r12, #:upper16:__aun_rom_g0
    ldr r0, [r9, #32]
    ldrsh r3, [r1, r8, lsl #1]
    add r0, r4, r6, lsl #1
    sub r0, r0, r7
    usat r3, #7, r0, asr #16
    smull r0, r1, r4, r5
    smlawb r5, r3, r6, r5
    pkhbt r2, r0, r1, lsl #16
    ubfx r4, r2, #8, #8
    uxth r4, r4
    strh r3, [r2], #2
    cmp r0, #0
    ite lt
    movlt r0, #0
    movge r0, #1
    tbb [pc, r4]
mix_step__tbb_0:
    .byte (mix_step__bb1 - mix_step__tbb_0) / 2
    .byte (mix_step__bb2 - mix_step__tbb_0) / 2
    .align 2
mix_step__bb1:
    subs r8, r8, #1
    bne mix_step__bb1
mix_step__bb2:
    pop {r4-r11, pc}
";
        let insts = parse_stream(sample);
        for inst in &insts {
            assert!(
                !matches!(inst, ArmInst::Raw(_)),
                "unexpected Raw fallback for core Thumb-2 instruction: {inst:?}"
            );
        }
        assert!(matches!(
            &insts[0],
            ArmInst::FnHeader(ArmFnMeta {
                name,
                ret_live_mask: 0b0001,
                r9_vals: Some((32, 160)),
                ..
            }) if name == "mix_step"
        ));
        assert!(insts.iter().any(|i| matches!(
            i,
            ArmInst::Tbb {
                idx: ArmReg(4),
                targets,
                ..
            } if targets == &["mix_step__bb1", "mix_step__bb2"]
        )));
        assert_eq!(render_stream(&insts, true), sample);
    }

    #[test]
    fn arm_lir_it_slot_count_handles_all_four_slots() {
        let it1 = ArmInst::parse_line("    it eq");
        let it2 = ArmInst::parse_line("    ite lt");
        let it4 = ArmInst::parse_line("    itttt ne");
        assert_eq!(it1.it_slot_count(), 1);
        assert_eq!(it2.it_slot_count(), 2);
        assert_eq!(it4.it_slot_count(), 4);
    }

    #[test]
    fn arm_lir_use_def_masks_and_cond_invert() {
        assert_eq!(ArmCond::Lt.invert(), ArmCond::Ge);
        assert_eq!(ArmCond::Eq.invert(), ArmCond::Ne);
        let mov = ArmInst::parse_line("    mov r0, r4");
        assert_eq!(
            mov.use_def_masks(false),
            (ArmReg(4).mask(), ArmReg::R0.mask())
        );
        // Inside an IT block, conditional defs do not kill prior values.
        assert_eq!(
            mov.use_def_masks(true),
            (ArmReg(4).mask() | ArmReg::R0.mask(), 0)
        );
        let call = ArmInst::parse_line("    bl helper");
        let (u, d) = call.use_def_masks(false);
        assert_eq!(u & 0b1111, 0b1111);
        assert_ne!(d & ArmReg::LR.mask(), 0);
    }
}
