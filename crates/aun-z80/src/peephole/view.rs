//! Typed operand views for the existing peephole rule vocabulary. Display text
//! is derived lazily from LIR; no rule reparses an assembly instruction or memory operand.
use super::*;
use crate::lir::{AluOp8, Cond, IndexReg, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, SymExpr};
use std::borrow::Cow;
use std::fmt;
use std::ops::Deref;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Mnemonic(pub &'static str);

impl Mnemonic {
    #[inline]
    pub fn as_str(&self) -> &'static str {
        self.0
    }
}

impl PartialEq<str> for Mnemonic {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for Mnemonic {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl Deref for Mnemonic {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.0
    }
}

impl fmt::Display for Mnemonic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OperandValue {
    Reg8(Reg8),
    Reg16(Reg16),
    Indexed(IndexReg, i8),
    Indirect(Reg16),
    Memory(SymExpr),
    Immediate(SymExpr),
    Imm8(u8),
    Condition(Cond),
    Target(String),
    PortImm(u8),
    PortC,
    Bit(u8),
    ShadowAf,
}

#[derive(Clone, Debug)]
pub(crate) struct Operand {
    pub value: OperandValue,
    text: OnceLock<Cow<'static, str>>,
}

impl PartialEq for Operand {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Eq for Operand {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Ops {
    Zero,
    One([Operand; 1]),
    Two([Operand; 2]),
}

impl Ops {
    pub fn as_slice(&self) -> &[Operand] {
        match self {
            Self::Zero => &[],
            Self::One(a) => a,
            Self::Two(a) => a,
        }
    }
}

impl Deref for Ops {
    type Target = [Operand];
    fn deref(&self) -> &[Operand] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a Ops {
    type Item = &'a Operand;
    type IntoIter = std::slice::Iter<'a, Operand>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

fn format_operand_value(value: &OperandValue) -> Cow<'static, str> {
    match value {
        OperandValue::Reg8(r) => Cow::Borrowed(r.as_str()),
        OperandValue::Reg16(r) => Cow::Borrowed(r.as_str()),
        OperandValue::Indirect(r) => Cow::Borrowed(match r {
            Reg16::BC => "(bc)",
            Reg16::DE => "(de)",
            Reg16::HL => "(hl)",
            Reg16::SP => "(sp)",
            Reg16::AF => "(af)",
            Reg16::IX => "(ix)",
            Reg16::IY => "(iy)",
        }),
        OperandValue::Memory(a) => Cow::Owned(format!("({})", a.format_zilog())),
        OperandValue::Immediate(a) => Cow::Owned(a.format_zilog()),
        OperandValue::Imm8(n) => Cow::Owned(format!("0x{n:02X}")),
        OperandValue::Indexed(r, d) => Cow::Owned(Op8::Indexed(*r, *d).format_zilog()),
        OperandValue::Condition(c) => Cow::Borrowed(c.as_str()),
        OperandValue::Target(s) => Cow::Owned(s.clone()),
        OperandValue::PortImm(n) => Cow::Owned(format!("(0x{n:02X})")),
        OperandValue::PortC => Cow::Borrowed("(c)"),
        OperandValue::Bit(n) => match n {
            0 => Cow::Borrowed("0"),
            1 => Cow::Borrowed("1"),
            2 => Cow::Borrowed("2"),
            3 => Cow::Borrowed("3"),
            4 => Cow::Borrowed("4"),
            5 => Cow::Borrowed("5"),
            6 => Cow::Borrowed("6"),
            7 => Cow::Borrowed("7"),
            _ => Cow::Owned(n.to_string()),
        },
        OperandValue::ShadowAf => Cow::Borrowed("af'"),
    }
}

impl Operand {
    #[inline]
    fn new(value: OperandValue) -> Self {
        Self {
            value,
            text: OnceLock::new(),
        }
    }
    #[inline]
    fn r8(r: Reg8) -> Self {
        Self::new(OperandValue::Reg8(r))
    }
    #[inline]
    fn r16(r: Reg16) -> Self {
        Self::new(OperandValue::Reg16(r))
    }
    #[inline]
    fn indirect(r: Reg16) -> Self {
        Self::new(OperandValue::Indirect(r))
    }
    #[inline]
    fn memory(a: &SymExpr) -> Self {
        Self::new(OperandValue::Memory(a.clone()))
    }
    #[inline]
    fn imm(a: &SymExpr) -> Self {
        Self::new(OperandValue::Immediate(a.clone()))
    }
    #[inline]
    fn target(s: &str) -> Self {
        Self::new(OperandValue::Target(s.into()))
    }
    #[inline]
    fn condition(c: Cond) -> Self {
        Self::new(OperandValue::Condition(c))
    }
    #[inline]
    fn op8(op: Op8) -> Self {
        match op {
            Op8::Reg(r) => Self::r8(r),
            Op8::Imm(n) => Self::new(OperandValue::Imm8(n)),
            Op8::HlInd => Self::indirect(Reg16::HL),
            Op8::Indexed(r, d) => Self::new(OperandValue::Indexed(r, d)),
        }
    }
    #[inline]
    pub fn as_str(&self) -> &str {
        self.text
            .get_or_init(|| format_operand_value(&self.value))
            .as_ref()
    }
    /// Fast case-insensitive comparison that avoids materializing heap-formatted display
    /// strings for `Memory` / `Indexed` / `Immediate` operands on mismatch (#437).
    #[inline]
    pub fn eq_ignore_ascii_case(&self, other: &str) -> bool {
        match &self.value {
            OperandValue::Reg8(r) => r.as_str().eq_ignore_ascii_case(other),
            OperandValue::Reg16(r) => r.as_str().eq_ignore_ascii_case(other),
            OperandValue::Indirect(r) => match r {
                Reg16::BC => "(bc)",
                Reg16::DE => "(de)",
                Reg16::HL => "(hl)",
                Reg16::SP => "(sp)",
                Reg16::AF => "(af)",
                Reg16::IX => "(ix)",
                Reg16::IY => "(iy)",
            }
            .eq_ignore_ascii_case(other),
            OperandValue::Condition(c) => c.as_str().eq_ignore_ascii_case(other),
            OperandValue::PortC => "(c)".eq_ignore_ascii_case(other),
            OperandValue::ShadowAf => "af'".eq_ignore_ascii_case(other),
            OperandValue::Target(s) => s.eq_ignore_ascii_case(other),
            OperandValue::Memory(_) | OperandValue::PortImm(_) => {
                if !other.starts_with('(') {
                    return false;
                }
                if other.eq_ignore_ascii_case("(hl)")
                    || other.eq_ignore_ascii_case("(bc)")
                    || other.eq_ignore_ascii_case("(de)")
                    || other.eq_ignore_ascii_case("(sp)")
                    || other.eq_ignore_ascii_case("(af)")
                    || other.eq_ignore_ascii_case("(ix)")
                    || other.eq_ignore_ascii_case("(iy)")
                    || other.eq_ignore_ascii_case("(c)")
                {
                    return false;
                }
                self.as_str().eq_ignore_ascii_case(other)
            }
            OperandValue::Indexed(..) => {
                if !other.starts_with('(') {
                    return false;
                }
                let b = other.as_bytes();
                if b.len() < 4
                    || !b[1].eq_ignore_ascii_case(&b'i')
                    || !(b[2].eq_ignore_ascii_case(&b'x') || b[2].eq_ignore_ascii_case(&b'y'))
                {
                    return false;
                }
                self.as_str().eq_ignore_ascii_case(other)
            }
            OperandValue::Immediate(_) | OperandValue::Imm8(_) | OperandValue::Bit(_) => {
                if other.starts_with('(') {
                    return false;
                }
                self.as_str().eq_ignore_ascii_case(other)
            }
        }
    }
    #[inline]
    pub fn immediate(&self) -> Option<u16> {
        match self.value {
            OperandValue::Immediate(SymExpr::Addr(n)) => Some(n),
            OperandValue::Imm8(n) => Some(n.into()),
            OperandValue::Bit(n) => Some(n.into()),
            _ => None,
        }
    }
    #[inline]
    pub fn indexed(&self, reg: IndexReg) -> Option<i8> {
        match self.value {
            OperandValue::Indexed(r, d) if r == reg => Some(d),
            _ => None,
        }
    }
    #[inline]
    pub fn memory_ref(&self) -> Option<MemAddr> {
        let OperandValue::Memory(expr) = &self.value else {
            return None;
        };
        expression_address(expr)
    }
    #[inline]
    pub fn uchiguri_immediate(&self) -> Option<u16> {
        let OperandValue::Immediate(expr) = &self.value else {
            return None;
        };
        match expression_address(expr) {
            Some(MemAddr::Uchiguri(n)) => Some(n),
            _ => None,
        }
    }
}

pub(super) fn expression_address(expr: &SymExpr) -> Option<MemAddr> {
    match expr {
        SymExpr::Addr(n) => Some(MemAddr::Fixed(*n)),
        SymExpr::Sym(s) if s == "__aun_ram" => Some(MemAddr::Uchiguri(0)),
        SymExpr::SymOffset(s, n) if s == "__aun_ram" && *n >= 0 => {
            Some(MemAddr::Uchiguri(*n as u16))
        }
        _ => None,
    }
}

impl Deref for Operand {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(f)
    }
}

pub(super) fn view(line: &LirLine) -> RuleKind {
    let inst = match &line.item {
        LirItem::Inst(LirInst::Raw(_)) => return RuleKind::Directive,
        LirItem::Inst(inst) => inst,
        LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {
            return RuleKind::EmptyOrComment;
        }
        LirItem::Label(label) => return RuleKind::Label(label.clone()),
        _ => return RuleKind::Directive,
    };
    let (name, ops) = instruction_view(inst);
    RuleKind::Inst {
        mnemonic: Mnemonic(name),
        ops,
        inst: inst.clone(),
    }
}

pub(crate) fn instruction_view(inst: &LirInst) -> (&'static str, Ops) {
    let (name, ops): (&'static str, Ops) = match inst {
        LirInst::Ld8 { dst, src } => ("ld", Ops::Two([Operand::r8(*dst), Operand::op8(*src)])),
        LirInst::LdAInd16(r) => (
            "ld",
            Ops::Two([Operand::r8(Reg8::A), Operand::indirect(*r)]),
        ),
        LirInst::StInd16A(r) => (
            "ld",
            Ops::Two([Operand::indirect(*r), Operand::r8(Reg8::A)]),
        ),
        LirInst::LdMem8 { dst, addr } => {
            ("ld", Ops::Two([Operand::r8(*dst), Operand::memory(addr)]))
        }
        LirInst::StMem8 { addr, src } => {
            ("ld", Ops::Two([Operand::memory(addr), Operand::r8(*src)]))
        }
        LirInst::LdInd8 { reg, disp, src } => (
            "ld",
            Ops::Two([Operand::op8(Op8::Indexed(*reg, *disp)), Operand::op8(*src)]),
        ),
        LirInst::StHlInd8 { src } => (
            "ld",
            Ops::Two([Operand::indirect(Reg16::HL), Operand::op8(*src)]),
        ),
        LirInst::Ld8SymHi { dst, sym } => (
            "ld",
            Ops::Two([
                Operand::r8(*dst),
                Operand::imm(&SymExpr::Sym(format!(">{}", sym.format_zilog()))),
            ]),
        ),
        LirInst::Ld16Imm { dst, val } => ("ld", Ops::Two([Operand::r16(*dst), Operand::imm(val)])),
        LirInst::Ld16Mem { dst, addr } => {
            ("ld", Ops::Two([Operand::r16(*dst), Operand::memory(addr)]))
        }
        LirInst::St16Mem { addr, src } => {
            ("ld", Ops::Two([Operand::memory(addr), Operand::r16(*src)]))
        }
        LirInst::LdSp(r) => ("ld", Ops::Two([Operand::r16(Reg16::SP), Operand::r16(*r)])),
        LirInst::Alu8 { op, src } => {
            if matches!(op, AluOp8::Add | AluOp8::Adc | AluOp8::Sbc) {
                (
                    op.as_str(),
                    Ops::Two([Operand::r8(Reg8::A), Operand::op8(*src)]),
                )
            } else {
                (op.as_str(), Ops::One([Operand::op8(*src)]))
            }
        }
        LirInst::Add16 { dst, src } => ("add", Ops::Two([Operand::r16(*dst), Operand::r16(*src)])),
        LirInst::SbcHl { src } => (
            "sbc",
            Ops::Two([Operand::r16(Reg16::HL), Operand::r16(*src)]),
        ),
        LirInst::AdcHl { src } => (
            "adc",
            Ops::Two([Operand::r16(Reg16::HL), Operand::r16(*src)]),
        ),
        LirInst::Inc8(op) => ("inc", Ops::One([Operand::op8(*op)])),
        LirInst::Dec8(op) => ("dec", Ops::One([Operand::op8(*op)])),
        LirInst::Inc16(r) => ("inc", Ops::One([Operand::r16(*r)])),
        LirInst::Dec16(r) => ("dec", Ops::One([Operand::r16(*r)])),
        LirInst::Shift8 { op, target } => (op.as_str(), Ops::One([Operand::op8(*target)])),
        LirInst::Bit { bit, target }
        | LirInst::Set { bit, target }
        | LirInst::Res { bit, target } => {
            let name = match inst {
                LirInst::Bit { .. } => "bit",
                LirInst::Set { .. } => "set",
                _ => "res",
            };
            (
                name,
                Ops::Two([Operand::new(OperandValue::Bit(*bit)), Operand::op8(*target)]),
            )
        }
        LirInst::ExDeHl => (
            "ex",
            Ops::Two([Operand::r16(Reg16::DE), Operand::r16(Reg16::HL)]),
        ),
        LirInst::ExSpHl => (
            "ex",
            Ops::Two([Operand::indirect(Reg16::SP), Operand::r16(Reg16::HL)]),
        ),
        LirInst::ExSpIndex(r) => (
            "ex",
            Ops::Two([
                Operand::indirect(Reg16::SP),
                Operand::r16(match r {
                    IndexReg::IX => Reg16::IX,
                    IndexReg::IY => Reg16::IY,
                }),
            ]),
        ),
        LirInst::Push(r) => ("push", Ops::One([Operand::r16(*r)])),
        LirInst::Pop(r) => ("pop", Ops::One([Operand::r16(*r)])),
        LirInst::Jp { cond, target }
        | LirInst::Jr { cond, target }
        | LirInst::Call { cond, target } => {
            let name = match inst {
                LirInst::Jp { .. } => "jp",
                LirInst::Jr { .. } => "jr",
                _ => "call",
            };
            let ops = match cond {
                Some(c) => Ops::Two([Operand::condition(*c), Operand::target(target)]),
                None => Ops::One([Operand::target(target)]),
            };
            (name, ops)
        }
        LirInst::JpInd(r) => ("jp", Ops::One([Operand::indirect(*r)])),
        LirInst::Djnz(target) => ("djnz", Ops::One([Operand::target(target)])),
        LirInst::Ret(cond) => (
            "ret",
            match cond {
                Some(c) => Ops::One([Operand::condition(*c)]),
                None => Ops::Zero,
            },
        ),
        LirInst::InAImm(n) => (
            "in",
            Ops::Two([
                Operand::r8(Reg8::A),
                Operand::new(OperandValue::PortImm(*n)),
            ]),
        ),
        LirInst::InAC => (
            "in",
            Ops::Two([Operand::r8(Reg8::A), Operand::new(OperandValue::PortC)]),
        ),
        LirInst::OutImmA(n) => (
            "out",
            Ops::Two([
                Operand::new(OperandValue::PortImm(*n)),
                Operand::r8(Reg8::A),
            ]),
        ),
        LirInst::OutCA => (
            "out",
            Ops::Two([Operand::new(OperandValue::PortC), Operand::r8(Reg8::A)]),
        ),
        LirInst::Neg => ("neg", Ops::Zero),
        LirInst::Cpl => ("cpl", Ops::Zero),
        LirInst::Daa => ("daa", Ops::Zero),
        LirInst::Rld => ("rld", Ops::Zero),
        LirInst::Rrd => ("rrd", Ops::Zero),
        LirInst::Rla => ("rla", Ops::Zero),
        LirInst::Rra => ("rra", Ops::Zero),
        LirInst::Rlca => ("rlca", Ops::Zero),
        LirInst::Rrca => ("rrca", Ops::Zero),
        LirInst::Ccf => ("ccf", Ops::Zero),
        LirInst::Scf => ("scf", Ops::Zero),
        LirInst::Nop => ("nop", Ops::Zero),
        LirInst::Di => ("di", Ops::Zero),
        LirInst::Ei => ("ei", Ops::Zero),
        LirInst::Halt => ("halt", Ops::Zero),
        LirInst::ExAf => (
            "ex",
            Ops::Two([
                Operand::r16(Reg16::AF),
                Operand::new(OperandValue::ShadowAf),
            ]),
        ),
        LirInst::Exx => ("exx", Ops::Zero),
        LirInst::Ldi => ("ldi", Ops::Zero),
        LirInst::Ldd => ("ldd", Ops::Zero),
        LirInst::Ldir => ("ldir", Ops::Zero),
        LirInst::Lddr => ("lddr", Ops::Zero),
        LirInst::Reti => ("reti", Ops::Zero),
        LirInst::Retn => ("retn", Ops::Zero),
        LirInst::Raw(_) => unreachable!(),
    };
    (name, ops)
}

impl crate::lir::builder::ToArg for Operand {
    fn arg(&self) -> crate::lir::builder::Arg {
        use crate::lir::builder::{self as b, Arg};
        match &self.value {
            OperandValue::Reg8(r) => Arg::R8(*r),
            OperandValue::Reg16(r) => Arg::R16(*r),
            OperandValue::Indexed(r, d) => Arg::Index(*r, *d),
            OperandValue::Indirect(r) => Arg::Ind(*r),
            OperandValue::Memory(e) => Arg::Mem(e.clone()),
            OperandValue::Immediate(e) => Arg::Imm(e.clone()),
            OperandValue::Imm8(n) => b::imm((*n).into()),
            OperandValue::Condition(c) => Arg::Name(c.as_str().into()),
            OperandValue::Target(s) => b::symbol(s.clone()),
            OperandValue::PortImm(n) => b::mem(b::imm((*n).into())),
            OperandValue::PortC => Arg::PortC,
            OperandValue::Bit(n) => b::imm((*n).into()),
            OperandValue::ShadowAf => Arg::Name("af'".into()),
        }
    }
}
