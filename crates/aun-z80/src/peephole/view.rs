//! Typed operand views for the existing peephole rule vocabulary. Display text
//! is derived from LIR; no rule reparses an assembly instruction or memory operand.
use super::*;
use crate::lir::{AluOp8, Cond, IndexReg, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, SymExpr};
use std::fmt;
use std::ops::Deref;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OperandValue {
    Reg8(Reg8),
    Reg16(Reg16),
    Indexed(IndexReg, i8),
    Indirect(Reg16),
    Memory(SymExpr),
    Immediate(SymExpr),
    Condition(Cond),
    Target(String),
    PortImm(u8),
    PortC,
    Bit(u8),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Operand {
    pub value: OperandValue,
    text: String,
}
impl Operand {
    fn new(value: OperandValue, text: String) -> Self {
        Self { value, text }
    }
    fn r8(r: Reg8) -> Self {
        Self::new(OperandValue::Reg8(r), r.as_str().into())
    }
    fn r16(r: Reg16) -> Self {
        Self::new(OperandValue::Reg16(r), r.as_str().into())
    }
    fn indirect(r: Reg16) -> Self {
        Self::new(OperandValue::Indirect(r), format!("({})", r.as_str()))
    }
    fn memory(a: &SymExpr) -> Self {
        Self::new(
            OperandValue::Memory(a.clone()),
            format!("({})", a.format_zilog()),
        )
    }
    fn imm(a: &SymExpr) -> Self {
        Self::new(OperandValue::Immediate(a.clone()), a.format_zilog())
    }
    fn target(s: &str) -> Self {
        Self::new(OperandValue::Target(s.into()), s.into())
    }
    fn condition(c: Cond) -> Self {
        Self::new(OperandValue::Condition(c), c.as_str().into())
    }
    fn op8(op: Op8) -> Self {
        match op {
            Op8::Reg(r) => Self::r8(r),
            Op8::Imm(n) => Self::new(
                OperandValue::Immediate(SymExpr::Addr(n.into())),
                format!("0x{n:02X}"),
            ),
            Op8::HlInd => Self::indirect(Reg16::HL),
            Op8::Indexed(r, d) => Self::new(OperandValue::Indexed(r, d), op.format_zilog()),
        }
    }
    pub fn as_str(&self) -> &str {
        &self.text
    }
    pub fn immediate(&self) -> Option<u16> {
        match self.value {
            OperandValue::Immediate(SymExpr::Addr(n)) => Some(n),
            OperandValue::Bit(n) => Some(n.into()),
            _ => None,
        }
    }
    pub fn indexed(&self, reg: IndexReg) -> Option<i8> {
        match self.value {
            OperandValue::Indexed(r, d) if r == reg => Some(d),
            _ => None,
        }
    }
    pub fn memory_ref(&self) -> Option<MemAddr> {
        let OperandValue::Memory(expr) = &self.value else {
            return None;
        };
        expression_address(expr)
    }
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
    fn deref(&self) -> &str {
        &self.text
    }
}
impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.text.fmt(f)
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
        mnemonic: name.into(),
        ops,
        inst: inst.clone(),
    }
}

pub(crate) fn instruction_view(inst: &LirInst) -> (&'static str, Vec<Operand>) {
    let (name, ops): (&str, Vec<Operand>) = match inst {
        LirInst::Ld8 { dst, src } => ("ld", vec![Operand::r8(*dst), Operand::op8(*src)]),
        LirInst::LdAInd16(r) => ("ld", vec![Operand::r8(Reg8::A), Operand::indirect(*r)]),
        LirInst::StInd16A(r) => ("ld", vec![Operand::indirect(*r), Operand::r8(Reg8::A)]),
        LirInst::LdMem8 { dst, addr } => ("ld", vec![Operand::r8(*dst), Operand::memory(addr)]),
        LirInst::StMem8 { addr, src } => ("ld", vec![Operand::memory(addr), Operand::r8(*src)]),
        LirInst::LdInd8 { reg, disp, src } => (
            "ld",
            vec![Operand::op8(Op8::Indexed(*reg, *disp)), Operand::op8(*src)],
        ),
        LirInst::StHlInd8 { src } => ("ld", vec![Operand::indirect(Reg16::HL), Operand::op8(*src)]),
        LirInst::Ld16Imm { dst, val } => ("ld", vec![Operand::r16(*dst), Operand::imm(val)]),
        LirInst::Ld16Mem { dst, addr } => ("ld", vec![Operand::r16(*dst), Operand::memory(addr)]),
        LirInst::St16Mem { addr, src } => ("ld", vec![Operand::memory(addr), Operand::r16(*src)]),
        LirInst::LdSp(r) => ("ld", vec![Operand::r16(Reg16::SP), Operand::r16(*r)]),
        LirInst::Alu8 { op, src } => {
            let mut ops = vec![Operand::op8(*src)];
            if matches!(op, AluOp8::Add | AluOp8::Adc | AluOp8::Sbc) {
                ops.insert(0, Operand::r8(Reg8::A));
            }
            (op.as_str(), ops)
        }
        LirInst::Add16 { dst, src } => ("add", vec![Operand::r16(*dst), Operand::r16(*src)]),
        LirInst::SbcHl { src } => ("sbc", vec![Operand::r16(Reg16::HL), Operand::r16(*src)]),
        LirInst::AdcHl { src } => ("adc", vec![Operand::r16(Reg16::HL), Operand::r16(*src)]),
        LirInst::Inc8(op) => ("inc", vec![Operand::op8(*op)]),
        LirInst::Dec8(op) => ("dec", vec![Operand::op8(*op)]),
        LirInst::Inc16(r) => ("inc", vec![Operand::r16(*r)]),
        LirInst::Dec16(r) => ("dec", vec![Operand::r16(*r)]),
        LirInst::Shift8 { op, target } => (op.as_str(), vec![Operand::op8(*target)]),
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
                vec![
                    Operand::new(OperandValue::Bit(*bit), bit.to_string()),
                    Operand::op8(*target),
                ],
            )
        }
        LirInst::ExDeHl => ("ex", vec![Operand::r16(Reg16::DE), Operand::r16(Reg16::HL)]),
        LirInst::ExSpHl => (
            "ex",
            vec![Operand::indirect(Reg16::SP), Operand::r16(Reg16::HL)],
        ),
        LirInst::ExSpIndex(r) => (
            "ex",
            vec![
                Operand::indirect(Reg16::SP),
                Operand::r16(match r {
                    IndexReg::IX => Reg16::IX,
                    IndexReg::IY => Reg16::IY,
                }),
            ],
        ),
        LirInst::Push(r) => ("push", vec![Operand::r16(*r)]),
        LirInst::Pop(r) => ("pop", vec![Operand::r16(*r)]),
        LirInst::Jp { cond, target }
        | LirInst::Jr { cond, target }
        | LirInst::Call { cond, target } => {
            let name = match inst {
                LirInst::Jp { .. } => "jp",
                LirInst::Jr { .. } => "jr",
                _ => "call",
            };
            let mut ops = vec![];
            if let Some(c) = cond {
                ops.push(Operand::condition(*c));
            }
            ops.push(Operand::target(target));
            (name, ops)
        }
        LirInst::JpInd(r) => ("jp", vec![Operand::indirect(*r)]),
        LirInst::Djnz(target) => ("djnz", vec![Operand::target(target)]),
        LirInst::Ret(cond) => ("ret", cond.iter().map(|c| Operand::condition(*c)).collect()),
        LirInst::InAImm(n) => (
            "in",
            vec![
                Operand::r8(Reg8::A),
                Operand::new(OperandValue::PortImm(*n), format!("(0x{n:02X})")),
            ],
        ),
        LirInst::InAC => (
            "in",
            vec![
                Operand::r8(Reg8::A),
                Operand::new(OperandValue::PortC, "(c)".into()),
            ],
        ),
        LirInst::OutImmA(n) => (
            "out",
            vec![
                Operand::new(OperandValue::PortImm(*n), format!("(0x{n:02X})")),
                Operand::r8(Reg8::A),
            ],
        ),
        LirInst::OutCA => (
            "out",
            vec![
                Operand::new(OperandValue::PortC, "(c)".into()),
                Operand::r8(Reg8::A),
            ],
        ),
        LirInst::Neg => ("neg", vec![]),
        LirInst::Cpl => ("cpl", vec![]),
        LirInst::Daa => ("daa", vec![]),
        LirInst::Rld => ("rld", vec![]),
        LirInst::Rrd => ("rrd", vec![]),
        LirInst::Rla => ("rla", vec![]),
        LirInst::Rra => ("rra", vec![]),
        LirInst::Rlca => ("rlca", vec![]),
        LirInst::Rrca => ("rrca", vec![]),
        LirInst::Ccf => ("ccf", vec![]),
        LirInst::Scf => ("scf", vec![]),
        LirInst::Nop => ("nop", vec![]),
        LirInst::Di => ("di", vec![]),
        LirInst::Ei => ("ei", vec![]),
        LirInst::Halt => ("halt", vec![]),
        LirInst::Ldir => ("ldir", vec![]),
        LirInst::Lddr => ("lddr", vec![]),
        LirInst::Reti => ("reti", vec![]),
        LirInst::Retn => ("retn", vec![]),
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
            OperandValue::Condition(c) => Arg::Name(c.as_str().into()),
            OperandValue::Target(s) => b::symbol(s.clone()),
            OperandValue::PortImm(n) => b::mem(b::imm((*n).into())),
            OperandValue::PortC => Arg::PortC,
            OperandValue::Bit(n) => b::imm((*n).into()),
        }
    }
}
