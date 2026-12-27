//! Pure typed Low-level IR (LIR) for the JieLi `pi32v2` backend.
//!
//! Every instruction is represented as structured Rust data with exact `u16` GPR
//! read/write bitmasks (`r0..=r15`), typed memory addressing modes, typed
//! comparisons, and structural register renaming. Formatting to JieLi Clang
//! assembly text happens once at emission time via [`render_stream`].

use std::fmt;

/// General-purpose register `r0..=r15` on `pi32v2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Gpr(pub(crate) u8);

impl Gpr {
    pub(crate) const R0: Self = Self(0);
    pub(crate) const R1: Self = Self(1);
    pub(crate) const R14: Self = Self(14);
    pub(crate) const R15: Self = Self(15);

    #[inline]
    pub(crate) const fn new(idx: u8) -> Option<Self> {
        if idx <= 15 { Some(Self(idx)) } else { None }
    }

    #[inline]
    pub(crate) const fn idx(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub(crate) const fn mask(self) -> u16 {
        1u16 << self.0
    }

    /// Intra-BB scratch registers (`r0..=r3`).
    #[inline]
    pub(crate) const fn is_scratch(self) -> bool {
        self.0 <= 3
    }

    /// Short-encoding registers (`r0..=r7`) eligible for VLIW memory slot packing.
    #[inline]
    pub(crate) const fn is_short(self) -> bool {
        self.0 <= 7
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        let rest = s.strip_prefix('r')?;
        let n = rest.parse::<u8>().ok()?;
        Self::new(n)
    }
}

impl fmt::Display for Gpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "r{}", self.0)
    }
}

/// Memory access width (`b[...]`, `h[...]`, `[...]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MemWidth {
    Byte,
    Half,
    Word,
}

impl MemWidth {
    #[inline]
    pub(crate) const fn bytes(self) -> u8 {
        match self {
            Self::Byte => 1,
            Self::Half => 2,
            Self::Word => 4,
        }
    }

    #[inline]
    pub(crate) const fn prefix(self) -> &'static str {
        match self {
            Self::Byte => "b",
            Self::Half => "h",
            Self::Word => "",
        }
    }

    #[inline]
    pub(crate) const fn ext_suffix(self) -> &'static str {
        match self {
            Self::Byte => "b0",
            Self::Half => "l",
            Self::Word => "",
        }
    }
}

/// Addressing mode for `pi32v2` loads, stores, and memory RMW instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MemAddr {
    /// `[rB+off]` (or negative `[rB-off]`).
    BaseOff { base: Gpr, off: i32 },
    /// `[rB+rI]` or `[rB+rI<<shift]` (`shift` in `0..=3`).
    BaseReg { base: Gpr, idx: Gpr, shift: u8 },
    /// `[rB++=step]` post-increment (`step` in `{1, 2, 4}`).
    PostInc { base: Gpr, step: u8 },
    /// `[sp+off]` stack argument slot.
    SpOff(u32),
}

impl MemAddr {
    pub(crate) fn reads_mask(&self) -> u16 {
        match *self {
            Self::BaseOff { base, .. } | Self::PostInc { base, .. } => base.mask(),
            Self::BaseReg { base, idx, .. } => base.mask() | idx.mask(),
            Self::SpOff(_) => 0,
        }
    }

    pub(crate) fn writes_mask(&self) -> u16 {
        match *self {
            Self::PostInc { base, .. } => base.mask(),
            _ => 0,
        }
    }

    pub(crate) fn post_inc_base(&self) -> Option<Gpr> {
        match *self {
            Self::PostInc { base, .. } => Some(base),
            _ => None,
        }
    }

    pub(crate) fn rename_reads(&mut self, from: Gpr, to: Gpr) {
        match self {
            Self::BaseOff { base, .. } => {
                if *base == from {
                    *base = to;
                }
            }
            Self::BaseReg { base, idx, .. } => {
                if *base == from {
                    *base = to;
                }
                if *idx == from {
                    *idx = to;
                }
            }
            Self::PostInc { .. } | Self::SpOff(_) => {}
        }
    }

    pub(crate) fn format_with_width(&self, width: MemWidth) -> String {
        let p = width.prefix();
        match *self {
            Self::BaseOff { base, off } => {
                if off >= 0 {
                    format!("{p}[{base}+{off}]")
                } else {
                    format!("{p}[{base}{off}]")
                }
            }
            Self::BaseReg { base, idx, shift } => {
                if shift == 0 {
                    format!("{p}[{base}+{idx}]")
                } else {
                    format!("{p}[{base}+{idx}<<{shift}]")
                }
            }
            Self::PostInc { base, step } => format!("{p}[{base}++={step}]"),
            Self::SpOff(off) => format!("{p}[sp+{off}]"),
        }
    }
}

/// Comparison relation in `if`/`ifs` branch and predicate instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub(crate) const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "==" => Some(Self::Eq),
            "!=" => Some(Self::Ne),
            "<" => Some(Self::Lt),
            "<=" => Some(Self::Le),
            ">" => Some(Self::Gt),
            ">=" => Some(Self::Ge),
            _ => None,
        }
    }
}

/// Right-hand operand of a comparison condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CmpRhs {
    Reg(Gpr),
    Imm(i32),
}

impl CmpRhs {
    pub(crate) fn reads_mask(self) -> u16 {
        match self {
            Self::Reg(r) => r.mask(),
            Self::Imm(_) => 0,
        }
    }

    pub(crate) fn rename_reg(&mut self, from: Gpr, to: Gpr) {
        if let Self::Reg(r) = self
            && *r == from
        {
            *r = to;
        }
    }
}

impl fmt::Display for CmpRhs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) => write!(f, "{r}"),
            Self::Imm(v) => write!(f, "{v}"),
        }
    }
}

/// Binary ALU operation in `rD = rL op rhs` or `rD = smin(rL, rR)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BinOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Mul,
    Shl,
    ShrU,
    ShrS,
    Smin,
    Smax,
    Min,
    Max,
}

impl BinOp {
    pub(crate) const fn is_call_syntax(self) -> bool {
        matches!(self, Self::Smin | Self::Smax | Self::Min | Self::Max)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::And => "&",
            Self::Or => "|",
            Self::Xor => "^",
            Self::Mul => "*",
            Self::Shl => "<<",
            Self::ShrU => ">>",
            Self::ShrS => ">>>",
            Self::Smin => "smin",
            Self::Smax => "smax",
            Self::Min => "min",
            Self::Max => "max",
        }
    }

    pub(crate) fn parse_infix(s: &str) -> Option<Self> {
        match s {
            "+" => Some(Self::Add),
            "-" => Some(Self::Sub),
            "&" => Some(Self::And),
            "|" => Some(Self::Or),
            "^" => Some(Self::Xor),
            "*" => Some(Self::Mul),
            "<<" => Some(Self::Shl),
            ">>" => Some(Self::ShrU),
            ">>>" => Some(Self::ShrS),
            _ => None,
        }
    }
}

/// Right-hand operand of a binary or compound ALU instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AluRhs {
    Reg(Gpr),
    Imm(i32),
}

impl AluRhs {
    pub(crate) fn reads_mask(self) -> u16 {
        match self {
            Self::Reg(r) => r.mask(),
            Self::Imm(_) => 0,
        }
    }

    pub(crate) fn rename_reg(&mut self, from: Gpr, to: Gpr) {
        if let Self::Reg(r) = self
            && *r == from
        {
            *r = to;
        }
    }
}

impl fmt::Display for AluRhs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reg(r) => write!(f, "{r}"),
            Self::Imm(v) => write!(f, "{v}"),
        }
    }
}

/// Compound read-modify-write operator (`+=`, `-=`, `&=`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CompoundOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Shl,
    ShrU,
    ShrS,
}

impl CompoundOp {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+=",
            Self::Sub => "-=",
            Self::And => "&=",
            Self::Or => "|=",
            Self::Xor => "^=",
            Self::Shl => "<<=",
            Self::ShrU => ">>=",
            Self::ShrS => ">>>=",
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "+=" => Some(Self::Add),
            "-=" => Some(Self::Sub),
            "&=" => Some(Self::And),
            "|=" => Some(Self::Or),
            "^=" => Some(Self::Xor),
            "<<=" => Some(Self::Shl),
            ">>=" => Some(Self::ShrU),
            ">>>=" => Some(Self::ShrS),
            _ => None,
        }
    }
}

/// Unary ALU operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum UnOp {
    /// `rD = 0x0 - rS`
    NegZeroSub,
    /// `rD = -rS`
    Neg,
    /// `rD = ~rS`
    BitNot,
    /// `rD = abs(rS)`
    Abs,
}

/// Interrupt / memory ordering barrier instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BarrierKind {
    Cli,
    Sti,
    Csync,
}

impl BarrierKind {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Sti => "sti",
            Self::Csync => "csync",
        }
    }
}

/// VLIW dual-issue slot classification (`Slot A = Alu`, `Slot B = Mem`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PackKind {
    Alu,
    Mem,
}

/// Accumulate mode for 64-bit wide multiply (`=`, `+=`, `-=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum WideMulAcc {
    Set,
    Add,
    Sub,
}

impl WideMulAcc {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Set => "=",
            Self::Add => "+=",
            Self::Sub => "-=",
        }
    }
}

/// Typed `pi32v2` Low-level IR instruction / stream item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Pi32Inst {
    Label {
        name: String,
        is_local: bool,
    },
    Directive(String),
    Comment(String),
    Blank,
    Mov {
        dst: Gpr,
        src: Gpr,
    },
    LoadImm {
        dst: Gpr,
        imm: i64,
    },
    LoadSym {
        dst: Gpr,
        sym: String,
    },
    Ext {
        dst: Gpr,
        src: Gpr,
        width: MemWidth,
        signed: bool,
    },
    BinAlu {
        dst: Gpr,
        lhs: Gpr,
        op: BinOp,
        rhs: AluRhs,
    },
    Unary {
        dst: Gpr,
        op: UnOp,
        src: Gpr,
    },
    Compound {
        dst: Gpr,
        op: CompoundOp,
        rhs: AluRhs,
    },
    Load {
        dst: Gpr,
        width: MemWidth,
        signed: Option<bool>,
        addr: MemAddr,
    },
    Store {
        width: MemWidth,
        addr: MemAddr,
        src: Gpr,
    },
    MemRmw {
        width: MemWidth,
        addr: MemAddr,
        op: CompoundOp,
        src: Gpr,
    },
    WideMul {
        hi: Gpr,
        lo: Gpr,
        lhs: Gpr,
        rhs: Gpr,
        signed: Option<bool>,
        acc: WideMulAcc,
    },
    WideShift {
        hi: Gpr,
        lo: Gpr,
        arith: bool,
        amt: AluRhs,
    },
    SpAdjust(i32),
    Push(String),
    Pop(String),
    Goto(String),
    CondGoto {
        signed: bool,
        lhs: Gpr,
        op: CmpOp,
        rhs: CmpRhs,
        target: String,
    },
    DjnzGoto {
        reg: Gpr,
        target: String,
    },
    PredBegin {
        signed: bool,
        lhs: Gpr,
        op: CmpOp,
        rhs: CmpRhs,
    },
    PredEnd,
    Call(String),
    CallInd(Gpr),
    Rts,
    Barrier(BarrierKind),
    Nop,
    /// Dual-issue parallel packet (`alu # mem`).
    Packet(Box<Pi32Inst>, Box<Pi32Inst>),
    /// Fallback for user inline `asm!` or uncommon DSP/div/64-bit load instructions.
    Raw(String),
}

impl Pi32Inst {
    /// Returns the label name if this item is any label (`Label { .. }`).
    #[inline]
    pub(crate) fn label_name(&self) -> Option<&str> {
        match self {
            Self::Label { name, .. } => Some(name.as_str()),
            _ => None,
        }
    }

    /// Returns the function label name if this item is a top-level (non-local) label.
    #[inline]
    pub(crate) fn fn_label(&self) -> Option<&str> {
        match self {
            Self::Label {
                name,
                is_local: false,
            } => Some(name.as_str()),
            _ => None,
        }
    }

    /// Returns the local label name (e.g. `.L_f0_bb1`) if this item is a local label.
    #[inline]
    pub(crate) fn local_label(&self) -> Option<&str> {
        match self {
            Self::Label {
                name,
                is_local: true,
            } => Some(name.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn is_trivia(&self) -> bool {
        matches!(self, Self::Comment(_) | Self::Blank)
    }

    /// True if this item is an executable machine instruction (excludes labels,
    /// directives, comments, blank lines, and predicate `{` / `}` markers).
    pub(crate) fn is_executable(&self) -> bool {
        !matches!(
            self,
            Self::Label { .. }
                | Self::Directive(_)
                | Self::Comment(_)
                | Self::Blank
                | Self::PredBegin { .. }
                | Self::PredEnd
        )
    }

    pub(crate) fn is_return(&self) -> bool {
        match self {
            Self::Rts => true,
            Self::Pop(regs) => regs.contains("pc"),
            _ => false,
        }
    }

    /// True if this item transfers control or marks a label/predicate/stack/directive boundary.
    pub(crate) fn is_control(&self) -> bool {
        matches!(
            self,
            Self::Label { .. }
                | Self::Directive(_)
                | Self::Goto(_)
                | Self::CondGoto { .. }
                | Self::DjnzGoto { .. }
                | Self::PredBegin { .. }
                | Self::PredEnd
                | Self::Call(_)
                | Self::CallInd(_)
                | Self::Rts
                | Self::Push(_)
                | Self::Pop(_)
                | Self::Barrier(_)
        )
    }

    /// True if this item is a `pi32v2` memory load (including packets containing a load
    /// or `Raw` inline asm `d[...]` loads).
    pub(crate) fn is_load(&self) -> bool {
        match self {
            Self::Load { .. } => true,
            Self::Packet(a, b) => a.is_load() || b.is_load(),
            Self::Raw(s) => raw_is_load(s),
            _ => false,
        }
    }

    /// Returns `(hi, lo)` if this instruction (or packet) produces a 64-bit wide product.
    pub(crate) fn wide_mul_pair(&self) -> Option<(Gpr, Gpr)> {
        match self {
            Self::WideMul { hi, lo, .. } => Some((*hi, *lo)),
            Self::Packet(a, b) => a.wide_mul_pair().or_else(|| b.wide_mul_pair()),
            Self::Raw(s) => raw_wide_mul_pair(s),
            _ => None,
        }
    }

    /// Returns the post-incremented base register if this instruction has a `[rB++=k]` operand.
    pub(crate) fn post_inc_base(&self) -> Option<Gpr> {
        match self {
            Self::Load { addr, .. } | Self::Store { addr, .. } | Self::MemRmw { addr, .. } => {
                addr.post_inc_base()
            }
            Self::Packet(a, b) => a.post_inc_base().or_else(|| b.post_inc_base()),
            Self::Raw(s) => raw_post_inc_base(s),
            _ => None,
        }
    }

    /// Exact GPR read bitmask (`r0..=r15`). For `Raw` inline asm, conservatively includes
    /// all mentioned GPRs.
    pub(crate) fn reads_mask(&self) -> u16 {
        match self {
            Self::Label { .. }
            | Self::Directive(_)
            | Self::Comment(_)
            | Self::Blank
            | Self::LoadImm { .. }
            | Self::LoadSym { .. }
            | Self::SpAdjust(_)
            | Self::Goto(_)
            | Self::PredEnd
            | Self::Barrier(_)
            | Self::Nop => 0,
            Self::Mov { src, .. } | Self::Ext { src, .. } | Self::Unary { src, .. } => src.mask(),
            Self::BinAlu { lhs, rhs, .. } => lhs.mask() | rhs.reads_mask(),
            Self::Compound { dst, rhs, .. } => dst.mask() | rhs.reads_mask(),
            Self::Load { addr, .. } => addr.reads_mask(),
            Self::Store { addr, src, .. } | Self::MemRmw { addr, src, .. } => {
                addr.reads_mask() | src.mask()
            }
            Self::WideMul {
                hi,
                lo,
                lhs,
                rhs,
                acc,
                ..
            } => {
                let mut m = lhs.mask() | rhs.mask();
                if *acc != WideMulAcc::Set {
                    m |= hi.mask() | lo.mask();
                }
                m
            }
            Self::WideShift { hi, lo, amt, .. } => hi.mask() | lo.mask() | amt.reads_mask(),
            Self::CondGoto { lhs, rhs, .. } | Self::PredBegin { lhs, rhs, .. } => {
                lhs.mask() | rhs.reads_mask()
            }
            Self::DjnzGoto { reg, .. } => reg.mask(),
            Self::Call(_) => 0x000F, // r0..r3 argument registers
            Self::CallInd(r) => 0x000F | r.mask(),
            Self::Rts => Gpr::R0.mask(),
            Self::Push(regs) => reg_list_mask(regs),
            Self::Pop(regs) => {
                if regs.contains("pc") {
                    Gpr::R0.mask()
                } else {
                    0
                }
            }
            Self::Packet(a, b) => a.reads_mask() | b.reads_mask(),
            Self::Raw(s) => raw_reads_mask(s),
        }
    }

    /// Exact GPR write bitmask (`r0..=r15`).
    pub(crate) fn writes_mask(&self) -> u16 {
        match self {
            Self::Label { .. }
            | Self::Directive(_)
            | Self::Comment(_)
            | Self::Blank
            | Self::SpAdjust(_)
            | Self::Push(_)
            | Self::Goto(_)
            | Self::CondGoto { .. }
            | Self::PredBegin { .. }
            | Self::PredEnd
            | Self::Rts
            | Self::Barrier(_)
            | Self::Nop => 0,
            Self::Mov { dst, .. }
            | Self::LoadImm { dst, .. }
            | Self::LoadSym { dst, .. }
            | Self::Ext { dst, .. }
            | Self::BinAlu { dst, .. }
            | Self::Unary { dst, .. }
            | Self::Compound { dst, .. } => dst.mask(),
            Self::Load { dst, addr, .. } => dst.mask() | addr.writes_mask(),
            Self::Store { addr, .. } | Self::MemRmw { addr, .. } => addr.writes_mask(),
            Self::WideMul { hi, lo, .. } | Self::WideShift { hi, lo, .. } => hi.mask() | lo.mask(),
            Self::DjnzGoto { reg, .. } => reg.mask(),
            Self::Call(_) | Self::CallInd(_) => 0x400F, // caller-saved r0..r3 + r14
            Self::Pop(regs) => reg_list_mask(regs),
            Self::Packet(a, b) => a.writes_mask() | b.writes_mask(),
            Self::Raw(s) => raw_writes_mask(s),
        }
    }

    /// Returns `true` if `reg` is read or written by this instruction.
    #[inline]
    pub(crate) fn mentions_reg(&self, reg: Gpr) -> bool {
        (self.reads_mask() | self.writes_mask()) & reg.mask() != 0
    }

    /// Returns `true` if this instruction writes `reg` directly (including post-inc / wide pair).
    #[inline]
    pub(crate) fn writes_reg(&self, reg: Gpr) -> bool {
        self.writes_mask() & reg.mask() != 0
    }

    /// Returns `true` if this instruction reads `reg`.
    #[inline]
    pub(crate) fn reads_reg(&self, reg: Gpr) -> bool {
        self.reads_mask() & reg.mask() != 0
    }

    /// Returns `(dst, width, signed, off)` if this is a direct `[r15+off]` load (`off >= 0`).
    pub(crate) fn r15_imm_load(&self) -> Option<(Gpr, MemWidth, Option<bool>, u32)> {
        if let Self::Load {
            dst,
            width,
            signed,
            addr:
                MemAddr::BaseOff {
                    base: Gpr::R15,
                    off,
                },
        } = *self
            && off >= 0
        {
            return Some((dst, width, signed, off as u32));
        }
        None
    }

    /// Returns `(width, off, src)` if this is a direct `[r15+off] = rS` store (`off >= 0`).
    pub(crate) fn r15_imm_store(&self) -> Option<(MemWidth, u32, Gpr)> {
        if let Self::Store {
            width,
            addr:
                MemAddr::BaseOff {
                    base: Gpr::R15,
                    off,
                },
            src,
        } = *self
            && off >= 0
        {
            return Some((width, off as u32, src));
        }
        None
    }

    /// Returns `(dst, width, signed)` if this is a `[r15+r14]` load.
    pub(crate) fn r15_r14_load(&self) -> Option<(Gpr, MemWidth, bool)> {
        if let Self::Load {
            dst,
            width,
            signed,
            addr:
                MemAddr::BaseReg {
                    base: Gpr::R15,
                    idx: Gpr::R14,
                    shift: 0,
                },
        } = *self
        {
            return Some((dst, width, signed.unwrap_or(false)));
        }
        None
    }

    /// Returns `(width, src)` if this is a `[r15+r14] = rS` store.
    pub(crate) fn r15_r14_store(&self) -> Option<(MemWidth, Gpr)> {
        if let Self::Store {
            width,
            addr:
                MemAddr::BaseReg {
                    base: Gpr::R15,
                    idx: Gpr::R14,
                    shift: 0,
                },
            src,
        } = *self
        {
            return Some((width, src));
        }
        None
    }

    /// Returns `(dst, imm)` for `rX += imm` or `rX = rX + imm`.
    pub(crate) fn as_reg_add_imm(&self) -> Option<(Gpr, i32)> {
        match *self {
            Self::Compound {
                dst,
                op: CompoundOp::Add,
                rhs: AluRhs::Imm(imm),
            } => Some((dst, imm)),
            Self::BinAlu {
                dst,
                lhs,
                op: BinOp::Add,
                rhs: AluRhs::Imm(imm),
            } if dst == lhs => Some((dst, imm)),
            _ => None,
        }
    }

    /// Classifies an instruction for `pi32v2` dual-issue VLIW packing (`Alu # Mem`).
    /// Returns `Some((kind, reads_mask, writes_mask))` if the instruction fits in a short slot.
    pub(crate) fn classify_packable(&self) -> Option<(PackKind, u16, u16)> {
        match *self {
            Self::Store { width, addr, src } => {
                if !src.is_short() {
                    return None;
                }
                let (rmask, wmask) = classify_pack_addr(addr, width, true)?;
                Some((PackKind::Mem, rmask | src.mask(), wmask))
            }
            Self::Load {
                dst,
                width,
                signed,
                addr,
            } => {
                if !dst.is_short() {
                    return None;
                }
                // Short memory slot supports unsigned byte/halfword and 32-bit word loads only.
                if signed == Some(true) {
                    return None;
                }
                let (rmask, wmask) = classify_pack_addr(addr, width, false)?;
                Some((PackKind::Mem, rmask, wmask | dst.mask()))
            }
            Self::Compound {
                dst,
                op: CompoundOp::Add,
                rhs: AluRhs::Imm(imm),
            } if (-8..=7).contains(&imm) => {
                let b = dst.mask();
                Some((PackKind::Alu, b, b))
            }
            Self::LoadImm { dst, imm } if (0..=15).contains(&imm) => {
                Some((PackKind::Alu, 0, dst.mask()))
            }
            Self::Mov { dst, src } => Some((PackKind::Alu, src.mask(), dst.mask())),
            Self::Ext {
                dst,
                src,
                signed: false,
                ..
            } => Some((PackKind::Alu, src.mask(), dst.mask())),
            Self::BinAlu { dst, lhs, op, rhs } => match (op, rhs) {
                (BinOp::Smin | BinOp::Smax, AluRhs::Reg(r)) if lhs == dst => {
                    Some((PackKind::Alu, lhs.mask() | r.mask(), dst.mask()))
                }
                (BinOp::Add | BinOp::Sub | BinOp::And | BinOp::Or | BinOp::Xor, AluRhs::Reg(r)) => {
                    Some((PackKind::Alu, lhs.mask() | r.mask(), dst.mask()))
                }
                (BinOp::Shl | BinOp::ShrU | BinOp::ShrS, AluRhs::Imm(k))
                    if (0..=31).contains(&k) =>
                {
                    Some((PackKind::Alu, lhs.mask(), dst.mask()))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Structurally renames all READ occurrences of `from` to `to` in this instruction
    /// (never altering destination registers except compound ops where `dst` is also read).
    pub(crate) fn rename_reads(&mut self, from: Gpr, to: Gpr) {
        match self {
            Self::Mov { src, .. } | Self::Ext { src, .. } | Self::Unary { src, .. } => {
                if *src == from {
                    *src = to;
                }
            }
            Self::BinAlu { lhs, rhs, .. } => {
                if *lhs == from {
                    *lhs = to;
                }
                rhs.rename_reg(from, to);
            }
            Self::Compound { dst, rhs, .. } => {
                if *dst == from {
                    *dst = to;
                }
                rhs.rename_reg(from, to);
            }
            Self::Load { addr, .. } => {
                addr.rename_reads(from, to);
            }
            Self::Store { addr, src, .. } | Self::MemRmw { addr, src, .. } => {
                addr.rename_reads(from, to);
                if *src == from {
                    *src = to;
                }
            }
            Self::WideMul { lhs, rhs, .. } => {
                if *lhs == from {
                    *lhs = to;
                }
                if *rhs == from {
                    *rhs = to;
                }
            }
            Self::WideShift { amt, .. } => {
                amt.rename_reg(from, to);
            }
            Self::CondGoto { lhs, rhs, .. } | Self::PredBegin { lhs, rhs, .. } => {
                if *lhs == from {
                    *lhs = to;
                }
                rhs.rename_reg(from, to);
            }
            Self::CallInd(r) => {
                if *r == from {
                    *r = to;
                }
            }
            Self::Raw(s) => {
                *s = replace_raw_reg_token(s, from, to);
            }
            _ => {}
        }
    }

    /// Format the instruction core (without leading `\t`) for assembly output or packet slots.
    pub(crate) fn format_core(&self) -> String {
        match self {
            Self::Label { name, .. } => format!("{name}:"),
            Self::Directive(s) | Self::Comment(s) => s.clone(),
            Self::Blank => String::new(),
            Self::Mov { dst, src } => format!("{dst} = {src}"),
            Self::LoadImm { dst, imm } => format!("{dst} = {imm}"),
            Self::LoadSym { dst, sym } => format!("{dst} = {sym}"),
            Self::Ext {
                dst,
                src,
                width,
                signed,
            } => {
                let sfx = if *signed { "(s)" } else { "(u)" };
                format!("{dst} = {src}.{} {sfx}", width.ext_suffix())
            }
            Self::BinAlu { dst, lhs, op, rhs } => {
                if op.is_call_syntax() {
                    format!("{dst} = {}({lhs}, {rhs})", op.as_str())
                } else {
                    format!("{dst} = {lhs} {} {rhs}", op.as_str())
                }
            }
            Self::Unary { dst, op, src } => match op {
                UnOp::NegZeroSub => format!("{dst} = 0x0 - {src}"),
                UnOp::Neg => format!("{dst} = -{src}"),
                UnOp::BitNot => format!("{dst} = ~{src}"),
                UnOp::Abs => format!("{dst} = abs({src})"),
            },
            Self::Compound { dst, op, rhs } => format!("{dst} {} {rhs}", op.as_str()),
            Self::Load {
                dst,
                width,
                signed,
                addr,
            } => {
                let a = addr.format_with_width(*width);
                match signed {
                    Some(true) => format!("{dst} = {a} (s)"),
                    Some(false) => format!("{dst} = {a} (u)"),
                    None => format!("{dst} = {a}"),
                }
            }
            Self::Store { width, addr, src } => {
                format!("{} = {src}", addr.format_with_width(*width))
            }
            Self::MemRmw {
                width,
                addr,
                op,
                src,
            } => format!("{} {} {src}", addr.format_with_width(*width), op.as_str()),
            Self::WideMul {
                hi,
                lo,
                lhs,
                rhs,
                signed,
                acc,
            } => {
                let sfx = match signed {
                    Some(true) => " (s)",
                    Some(false) => " (u)",
                    None => "",
                };
                format!("{hi}_{lo} {} {lhs} * {rhs}{sfx}", acc.as_str())
            }
            Self::WideShift { hi, lo, arith, amt } => {
                let op = if *arith { ">>>=" } else { ">>=" };
                format!("{hi}_{lo} {op} {amt}")
            }
            Self::SpAdjust(delta) => format!("sp += {delta}"),
            Self::Push(regs) => format!("[--sp] = {regs}"),
            Self::Pop(regs) => format!("{regs} = [sp++]"),
            Self::Goto(target) => format!("goto {target}"),
            Self::CondGoto {
                signed,
                lhs,
                op,
                rhs,
                target,
            } => {
                let kw = if *signed { "ifs" } else { "if" };
                format!("{kw} ({lhs} {} {rhs}) goto {target}", op.as_str())
            }
            Self::DjnzGoto { reg, target } => format!("if (--{reg} != 0) goto {target}"),
            Self::PredBegin {
                signed,
                lhs,
                op,
                rhs,
            } => {
                let kw = if *signed { "ifs" } else { "if" };
                format!("{kw} ({lhs} {} {rhs}) {{", op.as_str())
            }
            Self::PredEnd => "}".to_string(),
            Self::Call(sym) => format!("call {sym}"),
            Self::CallInd(r) => format!("call {r}"),
            Self::Rts => "rts".to_string(),
            Self::Barrier(k) => k.as_str().to_string(),
            Self::Nop => "nop".to_string(),
            Self::Packet(a, b) => format!("{} # {}", a.format_core(), b.format_core()),
            Self::Raw(s) => s.clone(),
        }
    }

    /// Format a full assembly line (preserving indentation, tabs, and directives).
    pub(crate) fn format_line(&self, pred_depth: usize) -> String {
        match self {
            Self::Label { name, .. } => format!("{name}:"),
            Self::Directive(s) | Self::Comment(s) => s.clone(),
            Self::Blank => String::new(),
            Self::Raw(s) => s.clone(),
            Self::PredEnd => {
                let indent = "\t".repeat(pred_depth.max(1));
                format!("{indent}}}")
            }
            _ => {
                let indent = "\t".repeat(pred_depth + 1);
                format!("{indent}{}", self.format_core())
            }
        }
    }

    /// Parse a single assembly line into a typed [`Pi32Inst`].
    pub(crate) fn parse_line(line: &str) -> Self {
        let t = line.trim();
        if t.is_empty() {
            return Self::Blank;
        }
        if t.starts_with(';') {
            return Self::Comment(line.to_string());
        }
        if let Some(name) = t.strip_suffix(':')
            && !name.is_empty()
            && !name.contains(' ')
            && !name.contains('\t')
        {
            let is_local = name.starts_with('.');
            return Self::Label {
                name: name.to_string(),
                is_local,
            };
        }
        if t.starts_with('.') {
            return Self::Directive(line.to_string());
        }
        if let Some(inst) = parse_core_inst(t) {
            return inst;
        }
        Self::Raw(line.to_string())
    }
}

/// Parse a whole assembly listing into typed [`Pi32Inst`] items.
pub(crate) fn parse_stream(asm: &str) -> Vec<Pi32Inst> {
    asm.lines().map(Pi32Inst::parse_line).collect()
}

/// Render a typed [`Pi32Inst`] stream back to JieLi Clang-compatible assembly text.
pub(crate) fn render_stream(insts: &[Pi32Inst], trailing_newline: bool) -> String {
    let mut out = String::with_capacity(insts.len() * 24);
    let mut pred_depth = 0usize;
    for (idx, inst) in insts.iter().enumerate() {
        if matches!(inst, Pi32Inst::PredEnd) {
            let line = inst.format_line(pred_depth);
            pred_depth = pred_depth.saturating_sub(1);
            out.push_str(&line);
        } else {
            out.push_str(&inst.format_line(pred_depth));
            if matches!(inst, Pi32Inst::PredBegin { .. }) {
                pred_depth += 1;
            }
        }
        if idx + 1 < insts.len() || trailing_newline {
            out.push('\n');
        }
    }
    out
}

/// Partition a flat [`Pi32Inst`] stream into per-function [`aun_ir::lir_opt::FnUnit`] chunks
/// so peephole passes run in parallel with deterministic canonical ordering.
pub(crate) fn split_fn_units(insts: Vec<Pi32Inst>) -> Vec<aun_ir::lir_opt::FnUnit<Pi32Inst>> {
    let mut units = Vec::new();
    let mut cur: Vec<Pi32Inst> = Vec::new();
    let mut cur_is_code = false;
    for inst in insts {
        if inst.fn_label().is_some() {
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
        // Standalone test snippets without a top-level function label still need optimization.
        units.push(aun_ir::lir_opt::FnUnit::code(cur));
    }
    units
}

fn classify_pack_addr(addr: MemAddr, width: MemWidth, is_store: bool) -> Option<(u16, u16)> {
    let (step, max_off, allow_post_inc) = match (width, is_store) {
        (MemWidth::Byte, _) => (1u32, 15u32, false),
        (MemWidth::Half, true) => (2u32, 30u32, true),
        (MemWidth::Half, false) => (2u32, 30u32, false),
        (MemWidth::Word, _) => (4u32, 60u32, true),
    };
    match addr {
        MemAddr::PostInc { base, step: s }
            if allow_post_inc && base.is_short() && u32::from(s) == step =>
        {
            let b = base.mask();
            Some((b, b))
        }
        MemAddr::BaseOff { base, off }
            if base.is_short()
                && off >= 0
                && (off as u32) <= max_off
                && (off as u32).is_multiple_of(step) =>
        {
            Some((base.mask(), 0))
        }
        _ => None,
    }
}

fn parse_core_inst(t: &str) -> Option<Pi32Inst> {
    // Reject lines with trailing inline comments from structured parsing so comments survive in Raw.
    if t.contains(';') {
        return None;
    }

    // Parallel packet `a # b`
    if let Some((a, b)) = t.split_once('#') {
        let ia = parse_core_inst(a.trim()).unwrap_or_else(|| Pi32Inst::Raw(a.trim().to_string()));
        let ib = parse_core_inst(b.trim()).unwrap_or_else(|| Pi32Inst::Raw(b.trim().to_string()));
        return Some(Pi32Inst::Packet(Box::new(ia), Box::new(ib)));
    }

    match t {
        "}" => return Some(Pi32Inst::PredEnd),
        "rts" => return Some(Pi32Inst::Rts),
        "nop" => return Some(Pi32Inst::Nop),
        "cli" => return Some(Pi32Inst::Barrier(BarrierKind::Cli)),
        "sti" => return Some(Pi32Inst::Barrier(BarrierKind::Sti)),
        "csync" => return Some(Pi32Inst::Barrier(BarrierKind::Csync)),
        _ => {}
    }

    if let Some(target) = t.strip_prefix("goto ") {
        let tgt = target.trim();
        if !tgt.is_empty() && !tgt.contains(' ') {
            return Some(Pi32Inst::Goto(tgt.to_string()));
        }
    }

    if let Some(sym) = t.strip_prefix("call ") {
        let sym = sym.trim();
        if let Some(r) = Gpr::parse(sym) {
            return Some(Pi32Inst::CallInd(r));
        }
        if !sym.is_empty() && !sym.contains(' ') {
            return Some(Pi32Inst::Call(sym.to_string()));
        }
    }

    if let Some(regs) = t.strip_prefix("[--sp] = ") {
        return Some(Pi32Inst::Push(regs.trim().to_string()));
    }
    if let Some(regs) = t.strip_suffix(" = [sp++]") {
        return Some(Pi32Inst::Pop(regs.trim().to_string()));
    }
    if let Some(delta) = t.strip_prefix("sp += ")
        && let Ok(v) = delta.trim().parse::<i32>()
    {
        return Some(Pi32Inst::SpAdjust(v));
    }

    // `if (--rX != 0) goto .L`
    if let Some(rest) = t.strip_prefix("if (--")
        && let Some((reg_s, target)) = rest.split_once(" != 0) goto ")
        && let Some(reg) = Gpr::parse(reg_s.trim())
    {
        return Some(Pi32Inst::DjnzGoto {
            reg,
            target: target.trim().to_string(),
        });
    }

    // `if/ifs (lhs op rhs) goto target` or `if/ifs (lhs op rhs) {`
    if let Some((signed, rest)) = t
        .strip_prefix("ifs (")
        .map(|r| (true, r))
        .or_else(|| t.strip_prefix("if (").map(|r| (false, r)))
    {
        if let Some((cond, target)) = rest.split_once(") goto ")
            && let Some((lhs, op, rhs)) = parse_cmp_cond(cond)
        {
            return Some(Pi32Inst::CondGoto {
                signed,
                lhs,
                op,
                rhs,
                target: target.trim().to_string(),
            });
        }
        if let Some(cond) = rest.strip_suffix(") {")
            && let Some((lhs, op, rhs)) = parse_cmp_cond(cond)
        {
            return Some(Pi32Inst::PredBegin {
                signed,
                lhs,
                op,
                rhs,
            });
        }
    }

    // Wide multiply (`rH_rL =|+=|-= rA * rB [(s)|(u)]`) and wide shift (`rH_rL >>>=|>>= amt`)
    if let Some(wm) = parse_wide_mul_or_shift(t) {
        return Some(wm);
    }

    // Plain assignment `lhs = rhs`
    if let Some((lhs, rhs)) = t.split_once(" = ") {
        let lhs = lhs.trim();
        let rhs = rhs.trim();

        // Memory store: `[addr] = rS` / `h[addr] = rS` / `b[addr] = rS`
        if let Some((width, addr)) = parse_mem_expr(lhs)
            && let Some(src) = Gpr::parse(rhs)
        {
            return Some(Pi32Inst::Store { width, addr, src });
        }

        // GPR destination: `rD = ...`
        if let Some(dst) = Gpr::parse(lhs) {
            if let Some(src) = Gpr::parse(rhs) {
                return Some(Pi32Inst::Mov { dst, src });
            }
            if let Ok(imm) = rhs.parse::<i64>() {
                return Some(Pi32Inst::LoadImm { dst, imm });
            }
            // Subword / word load
            if let Some((width, addr, signed)) = parse_mem_load_rhs(rhs) {
                return Some(Pi32Inst::Load {
                    dst,
                    width,
                    signed,
                    addr,
                });
            }
            // Extension `rS.b0 (u)/(s)` / `rS.l (u)/(s)`
            if let Some((src, width, signed)) = parse_ext_rhs(rhs) {
                return Some(Pi32Inst::Ext {
                    dst,
                    src,
                    width,
                    signed,
                });
            }
            // Unary ops
            if let Some(src_s) = rhs.strip_prefix("0x0 - ")
                && let Some(src) = Gpr::parse(src_s.trim())
            {
                return Some(Pi32Inst::Unary {
                    dst,
                    op: UnOp::NegZeroSub,
                    src,
                });
            }
            if let Some(src_s) = rhs.strip_prefix('~')
                && let Some(src) = Gpr::parse(src_s.trim())
            {
                return Some(Pi32Inst::Unary {
                    dst,
                    op: UnOp::BitNot,
                    src,
                });
            }
            if let Some(src_s) = rhs.strip_prefix('-')
                && let Some(src) = Gpr::parse(src_s.trim())
            {
                return Some(Pi32Inst::Unary {
                    dst,
                    op: UnOp::Neg,
                    src,
                });
            }
            if let Some(inner) = rhs.strip_prefix("abs(").and_then(|s| s.strip_suffix(')'))
                && let Some(src) = Gpr::parse(inner.trim())
            {
                return Some(Pi32Inst::Unary {
                    dst,
                    op: UnOp::Abs,
                    src,
                });
            }
            // Call-syntax binops: `smin(rA, rB)` / `smax(rA, rB)` / `min(...)` / `max(...)`
            for (prefix, op) in [
                ("smin(", BinOp::Smin),
                ("smax(", BinOp::Smax),
                ("min(", BinOp::Min),
                ("max(", BinOp::Max),
            ] {
                if let Some(inner) = rhs.strip_prefix(prefix).and_then(|s| s.strip_suffix(')'))
                    && let Some((a, b)) = inner.split_once(',')
                    && let Some(lhs_r) = Gpr::parse(a.trim())
                    && let Some(rhs_v) = parse_alu_rhs(b.trim())
                {
                    return Some(Pi32Inst::BinAlu {
                        dst,
                        lhs: lhs_r,
                        op,
                        rhs: rhs_v,
                    });
                }
            }
            // Infix binary ops: `rA op rB|imm`
            let parts: Vec<&str> = rhs.split_whitespace().collect();
            if parts.len() == 3
                && let Some(lhs_r) = Gpr::parse(parts[0])
                && let Some(op) = BinOp::parse_infix(parts[1])
                && let Some(rhs_v) = parse_alu_rhs(parts[2])
            {
                return Some(Pi32Inst::BinAlu {
                    dst,
                    lhs: lhs_r,
                    op,
                    rhs: rhs_v,
                });
            }
            // Symbol address load: `rD = sym`
            if is_ident_sym(rhs) {
                return Some(Pi32Inst::LoadSym {
                    dst,
                    sym: rhs.to_string(),
                });
            }
        }
        return None;
    }

    // Compound assignment `rD op= rhs` or memory RMW `[addr] op= rS`
    for op_str in [
        " += ", " -= ", " &= ", " |= ", " ^= ", " <<= ", " >>>= ", " >>= ",
    ] {
        if let Some((lhs, rhs)) = t.split_once(op_str) {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            let op = CompoundOp::parse(op_str.trim())?;
            if let Some(dst) = Gpr::parse(lhs)
                && let Some(rhs_v) = parse_alu_rhs(rhs)
            {
                return Some(Pi32Inst::Compound {
                    dst,
                    op,
                    rhs: rhs_v,
                });
            }
            if let Some((width, addr)) = parse_mem_expr(lhs)
                && let Some(src) = Gpr::parse(rhs)
            {
                return Some(Pi32Inst::MemRmw {
                    width,
                    addr,
                    op,
                    src,
                });
            }
            return None;
        }
    }

    None
}

fn parse_cmp_cond(cond: &str) -> Option<(Gpr, CmpOp, CmpRhs)> {
    let parts: Vec<&str> = cond.split_whitespace().collect();
    if parts.len() != 3 {
        return None;
    }
    let lhs = Gpr::parse(parts[0])?;
    let op = CmpOp::parse(parts[1])?;
    let rhs = if let Some(r) = Gpr::parse(parts[2]) {
        CmpRhs::Reg(r)
    } else if let Ok(v) = parts[2].parse::<i32>() {
        CmpRhs::Imm(v)
    } else {
        return None;
    };
    Some((lhs, op, rhs))
}

fn parse_alu_rhs(s: &str) -> Option<AluRhs> {
    if let Some(r) = Gpr::parse(s) {
        Some(AluRhs::Reg(r))
    } else if let Ok(v) = s.parse::<i32>() {
        Some(AluRhs::Imm(v))
    } else {
        None
    }
}

fn parse_ext_rhs(rhs: &str) -> Option<(Gpr, MemWidth, bool)> {
    let (body, signed) = if let Some(b) = rhs.strip_suffix(" (u)") {
        (b.trim(), false)
    } else if let Some(b) = rhs.strip_suffix(" (s)") {
        (b.trim(), true)
    } else {
        return None;
    };
    if let Some(r) = body.strip_suffix(".b0").and_then(Gpr::parse) {
        return Some((r, MemWidth::Byte, signed));
    }
    if let Some(r) = body.strip_suffix(".l").and_then(Gpr::parse) {
        return Some((r, MemWidth::Half, signed));
    }
    None
}

fn parse_mem_expr(s: &str) -> Option<(MemWidth, MemAddr)> {
    let (width, inner) = if let Some(i) = s.strip_prefix("b[").and_then(|x| x.strip_suffix(']')) {
        (MemWidth::Byte, i)
    } else if let Some(i) = s.strip_prefix("h[").and_then(|x| x.strip_suffix(']')) {
        (MemWidth::Half, i)
    } else if let Some(i) = s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
        (MemWidth::Word, i)
    } else {
        return None;
    };
    let addr = parse_mem_addr_inner(inner.trim())?;
    Some((width, addr))
}

fn parse_mem_load_rhs(rhs: &str) -> Option<(MemWidth, MemAddr, Option<bool>)> {
    let (body, signed) = if let Some(b) = rhs.strip_suffix(" (u)") {
        (b.trim(), Some(false))
    } else if let Some(b) = rhs.strip_suffix(" (s)") {
        (b.trim(), Some(true))
    } else {
        (rhs, None)
    };
    let (width, addr) = parse_mem_expr(body)?;
    Some((width, addr, signed))
}

fn parse_mem_addr_inner(inner: &str) -> Option<MemAddr> {
    if let Some(off_s) = inner.strip_prefix("sp+")
        && let Ok(off) = off_s.trim().parse::<u32>()
    {
        return Some(MemAddr::SpOff(off));
    }
    if let Some((base_s, step_s)) = inner.split_once("++=")
        && let Some(base) = Gpr::parse(base_s.trim())
        && let Ok(step) = step_s.trim().parse::<u8>()
    {
        return Some(MemAddr::PostInc { base, step });
    }
    if let Some((base_s, rest)) = inner.split_once('+') {
        let base = Gpr::parse(base_s.trim())?;
        let rest = rest.trim();
        if let Ok(off) = rest.parse::<i32>() {
            return Some(MemAddr::BaseOff { base, off });
        }
        if let Some((idx_s, sh_s)) = rest.split_once("<<")
            && let Some(idx) = Gpr::parse(idx_s.trim())
            && let Ok(shift) = sh_s.trim().parse::<u8>()
        {
            return Some(MemAddr::BaseReg { base, idx, shift });
        }
        if let Some(idx) = Gpr::parse(rest) {
            return Some(MemAddr::BaseReg {
                base,
                idx,
                shift: 0,
            });
        }
    }
    if let Some((base_s, neg_off)) = inner.split_once('-')
        && let Some(base) = Gpr::parse(base_s.trim())
        && let Ok(abs_off) = neg_off.trim().parse::<i32>()
    {
        return Some(MemAddr::BaseOff {
            base,
            off: -abs_off,
        });
    }
    None
}

fn parse_wide_mul_or_shift(t: &str) -> Option<Pi32Inst> {
    let parse_pair = |lhs: &str| -> Option<(Gpr, Gpr)> {
        let (hi_s, lo_s) = lhs.trim().split_once('_')?;
        Some((Gpr::parse(hi_s)?, Gpr::parse(lo_s)?))
    };
    if let Some((lhs, rhs)) = t.split_once(" >>>= ")
        && let Some((hi, lo)) = parse_pair(lhs)
        && let Some(amt) = parse_alu_rhs(rhs.trim())
    {
        return Some(Pi32Inst::WideShift {
            hi,
            lo,
            arith: true,
            amt,
        });
    }
    if let Some((lhs, rhs)) = t.split_once(" >>= ")
        && let Some((hi, lo)) = parse_pair(lhs)
        && let Some(amt) = parse_alu_rhs(rhs.trim())
    {
        return Some(Pi32Inst::WideShift {
            hi,
            lo,
            arith: false,
            amt,
        });
    }
    for (op_str, acc) in [
        (" += ", WideMulAcc::Add),
        (" -= ", WideMulAcc::Sub),
        (" = ", WideMulAcc::Set),
    ] {
        if let Some((lhs, rhs)) = t.split_once(op_str)
            && let Some((hi, lo)) = parse_pair(lhs)
        {
            let rhs = rhs.trim();
            let (body, signed) = if let Some(b) = rhs.strip_suffix(" (s)") {
                (b.trim(), Some(true))
            } else if let Some(b) = rhs.strip_suffix(" (u)") {
                (b.trim(), Some(false))
            } else {
                (rhs, None)
            };
            if let Some((a, b)) = body.split_once(" * ")
                && let (Some(la), Some(rb)) = (Gpr::parse(a.trim()), Gpr::parse(b.trim()))
            {
                return Some(Pi32Inst::WideMul {
                    hi,
                    lo,
                    lhs: la,
                    rhs: rb,
                    signed,
                    acc,
                });
            }
        }
    }
    None
}

fn is_ident_sym(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_' || first == '.') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

/// Parses a register mask from push/pop lists such as `{rets, r13-r4}` or `{r0}`.
fn reg_list_mask(list: &str) -> u16 {
    let inner = list.trim().trim_start_matches('{').trim_end_matches('}');
    let mut mask = 0u16;
    for part in inner.split(',') {
        let p = part.trim();
        if let Some((a, b)) = p.split_once('-')
            && let (Some(ra), Some(rb)) = (Gpr::parse(a.trim()), Gpr::parse(b.trim()))
        {
            let lo = ra.0.min(rb.0);
            let hi = ra.0.max(rb.0);
            for r in lo..=hi {
                mask |= 1u16 << r;
            }
        } else if let Some(r) = Gpr::parse(p) {
            mask |= r.mask();
        }
    }
    mask
}

// -----------------------------------------------------------------------------
// Conservative fallback helpers for `Pi32Inst::Raw` (user inline `asm!` / rare ops)
// -----------------------------------------------------------------------------

fn raw_mentioned_regs(s: &str) -> u16 {
    let code = s.split(';').next().unwrap_or(s);
    let bytes = code.as_bytes();
    let mut mask = 0u16;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'r' {
            let before_ok =
                i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if before_ok {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let after_ok =
                    j == bytes.len() || !(bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_');
                if j > i + 1
                    && after_ok
                    && let Ok(n) = code[i + 1..j].parse::<u8>()
                    && n <= 15
                {
                    mask |= 1u16 << n;
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
    mask
}

fn raw_reads_mask(s: &str) -> u16 {
    let code = s.split(';').next().unwrap_or(s).trim();
    if let Some((lhs, rhs)) = code.split_once('=') {
        let l = lhs.trim();
        if l.ends_with(['+', '-', '>', '<', '&', '|', '^']) || l.contains('[') {
            raw_mentioned_regs(code)
        } else {
            raw_mentioned_regs(rhs)
        }
    } else {
        raw_mentioned_regs(code)
    }
}

fn raw_writes_mask(s: &str) -> u16 {
    let code = s.split(';').next().unwrap_or(s).trim();
    if let Some((lhs, _)) = code.split_once('=') {
        let l = lhs.trim();
        if !l.contains('[') {
            let mut m = raw_mentioned_regs(l);
            // Pair `rH_rL` has `_` between them: handle explicitly.
            let clean = l
                .trim_end_matches(['+', '-', '>', '<', '&', '|', '^'])
                .trim();
            if let Some((hi_s, lo_s)) = clean.split_once('_')
                && let (Some(hi), Some(lo)) = (Gpr::parse(hi_s.trim()), Gpr::parse(lo_s.trim()))
            {
                m |= hi.mask() | lo.mask();
            }
            return m;
        }
    }
    raw_post_inc_base(code).map_or(0, Gpr::mask)
}

fn raw_is_load(s: &str) -> bool {
    let code = s.split(';').next().unwrap_or(s);
    code.split('#').any(|slot| {
        slot.split_once('=').is_some_and(|(_, rhs)| {
            let rhs = rhs.trim_start();
            ["[", "h[", "b[", "d["]
                .iter()
                .any(|prefix| rhs.starts_with(prefix))
        })
    })
}

fn raw_wide_mul_pair(s: &str) -> Option<(Gpr, Gpr)> {
    let code = s.split(';').next().unwrap_or(s);
    code.split('#').find_map(|slot| {
        let (lhs, rhs) = slot.split_once('=')?;
        let (hi, lo) = lhs
            .trim()
            .trim_end_matches(['+', '-'])
            .trim()
            .split_once('_')?;
        let hi = Gpr::parse(hi)?;
        let lo = Gpr::parse(lo)?;
        rhs.contains('*').then_some((hi, lo))
    })
}

fn raw_post_inc_base(s: &str) -> Option<Gpr> {
    let inner = s.split_once('[')?.1;
    let (reg, _) = inner.split_once("++")?;
    Gpr::parse(reg.trim())
}

fn replace_raw_reg_token(s: &str, from: Gpr, to: Gpr) -> String {
    let from_s = from.to_string();
    let to_s = to.to_string();
    let bytes = s.as_bytes();
    let fb = from_s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(fb) {
            let before_ok =
                i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let after_idx = i + fb.len();
            let after_ok = after_idx == bytes.len()
                || !(bytes[after_idx].is_ascii_alphanumeric() || bytes[after_idx] == b'_');
            if before_ok && after_ok {
                out.push_str(&to_s);
                i = after_idx;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi32_lir_roundtrips_all_core_instruction_forms() {
        let sample = "\
\t.text
foo:
\t[--sp] = {rets, r13-r4}
\tr0 = 42
\tr1 = __aun_ro_3
\tr2 = r0
\tr3 = r2.b0 (u)
\tr4 = r3.l (s)
\tr5 = r4 + r1
\tr6 = r5 + 16
\tr7 = smin(r7, r6)
\tr8 = 0x0 - r7
\tr9 = ~r8
\tr10 += -1
\tr11 = [r15+24]
\tr12 = h[r4+r1<<1] (s)
\tr13 = b[r1++=1] (u)
\t[r15+24] = r11
\th[r5++=2] = r12
\t[r6+0] += r0
\tr1_r0 = r4 * r5 (s)
\tr1_r0 >>>= 15
\tsp += -8
\t[sp+4] = r0
\tcall bar
\tcall r14
\tsp += 8
.L_f0_bb1:
\tif (r5 < r10) {
\t\tr2 = 1
\t}
\tifs (r4 >= 0) goto .L_f0_bb1
\tif (--r3 != 0) goto .L_f0_bb1
\tgoto .L_f0_bb1
\tr3 = r4 + r5 # h[r0++=2] = r3
\tnop
\t{pc, r13-r4} = [sp++]
\trts
";
        let insts = parse_stream(sample);
        for inst in &insts {
            assert!(
                !matches!(inst, Pi32Inst::Raw(_)),
                "unexpected Raw fallback for core instruction: {inst:?}"
            );
        }
        let rendered = render_stream(&insts, true);
        assert_eq!(rendered, sample);
    }

    #[test]
    fn pi32_lir_bitmasks_and_structural_rename() {
        let mut inst = Pi32Inst::parse_line("\tr3 = h[r4+r1<<1] (s)");
        assert_eq!(inst.reads_mask(), Gpr(4).mask() | Gpr(1).mask());
        assert_eq!(inst.writes_mask(), Gpr(3).mask());
        assert!(inst.is_load());

        inst.rename_reads(Gpr(1), Gpr(7));
        assert_eq!(inst.format_core(), "r3 = h[r4+r7<<1] (s)");

        let mul = Pi32Inst::parse_line("\tr3_r2 = r4 * r5 (s)");
        assert_eq!(mul.wide_mul_pair(), Some((Gpr(3), Gpr(2))));
        assert_eq!(mul.reads_mask(), Gpr(4).mask() | Gpr(5).mask());
        assert_eq!(mul.writes_mask(), Gpr(3).mask() | Gpr(2).mask());
    }
}
