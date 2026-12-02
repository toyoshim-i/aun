//! Typed assembler construction; only explicit user assembly uses the text parser.
use super::{AluOp8, Cond, IndexReg, LirInst, Op8, Reg8, Reg16, ShiftOp, SymExpr};
use std::fmt;
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Arg {
    Name(String),
    R8(Reg8),
    R16(Reg16),
    Imm(SymExpr),
    Mem(SymExpr),
    Ind(Reg16),
    Index(IndexReg, i8),
    PortC,
}
pub(crate) trait ToArg {
    fn arg(&self) -> Arg;
}
impl ToArg for Arg {
    fn arg(&self) -> Arg {
        self.clone()
    }
}
impl<T: ToArg + ?Sized> ToArg for &T {
    fn arg(&self) -> Arg {
        (*self).arg()
    }
}
impl ToArg for Reg8 {
    fn arg(&self) -> Arg {
        Arg::R8(*self)
    }
}
impl ToArg for Reg16 {
    fn arg(&self) -> Arg {
        Arg::R16(*self)
    }
}
impl ToArg for str {
    fn arg(&self) -> Arg {
        Arg::Name(self.into())
    }
}
impl ToArg for String {
    fn arg(&self) -> Arg {
        self.as_str().arg()
    }
}
macro_rules! numbers {($($t:ty),*)=>{$(impl ToArg for $t {fn arg(&self)->Arg {imm(*self as u16)}})*};}
numbers!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);
pub(crate) fn arg<T: ToArg + ?Sized>(v: &T) -> Arg {
    v.arg()
}
pub(crate) fn imm(n: u16) -> Arg {
    Arg::Imm(SymExpr::Addr(n))
}
pub(crate) fn symbol(s: impl Into<String>) -> Arg {
    Arg::Imm(SymExpr::Sym(s.into()))
}
pub(crate) fn expr(a: Arg) -> SymExpr {
    match a {
        Arg::Imm(e) => e,
        Arg::Name(s) => SymExpr::Sym(s),
        _ => panic!("expected symbolic/numeric immediate, got {a:?}"),
    }
}
pub(crate) fn offset(a: Arg, n: i32) -> Arg {
    let indexed = match &a {
        Arg::Name(name) if name.eq_ignore_ascii_case("ix") => Some((IndexReg::IX, 0)),
        Arg::Name(name) if name.eq_ignore_ascii_case("iy") => Some((IndexReg::IY, 0)),
        Arg::R16(Reg16::IX) => Some((IndexReg::IX, 0)),
        Arg::R16(Reg16::IY) => Some((IndexReg::IY, 0)),
        Arg::Index(reg, disp) => Some((*reg, i32::from(*disp))),
        _ => None,
    };
    if let Some((reg, disp)) = indexed {
        return Arg::Index(reg, i8::try_from(disp + n).expect("index displacement"));
    }
    if n == 0 {
        return a;
    }
    let memory = matches!(a, Arg::Mem(_));
    let e = match a {
        Arg::Imm(e) | Arg::Mem(e) => e,
        Arg::Name(s) => SymExpr::Sym(s),
        _ => panic!("invalid address offset"),
    };
    let e = match e {
        SymExpr::Addr(a) => SymExpr::Addr(a.wrapping_add(n as u16)),
        SymExpr::Sym(s) => SymExpr::SymOffset(s, n as i16),
        SymExpr::SymOffset(s, o) => SymExpr::SymOffset(s, o.wrapping_add(n as i16)),
    };
    if memory { Arg::Mem(e) } else { Arg::Imm(e) }
}
pub(crate) fn mem(a: Arg) -> Arg {
    match a {
        Arg::Name(s) => {
            if let Some(r) = Reg16::parse(&s) {
                mem(Arg::R16(r))
            } else if s.eq_ignore_ascii_case("c") {
                Arg::PortC
            } else {
                Arg::Mem(SymExpr::Sym(s))
            }
        }
        Arg::Index(reg, disp) => Arg::Index(reg, disp),
        Arg::Imm(e) => Arg::Mem(e),
        Arg::R16(Reg16::IX) => Arg::Index(IndexReg::IX, 0),
        Arg::R16(Reg16::IY) => Arg::Index(IndexReg::IY, 0),
        Arg::R16(r) => Arg::Ind(r),
        Arg::R8(Reg8::C) => Arg::PortC,
        _ => panic!("invalid memory base: {a:?}"),
    }
}
pub(crate) fn index(reg: IndexReg, n: i16) -> Arg {
    Arg::Index(reg, i8::try_from(n).expect("index displacement"))
}
impl fmt::Display for Arg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Arg::Name(s) => write!(f, "{s}"),
            Arg::R8(r) => write!(f, "{}", r.as_str()),
            Arg::R16(r) => write!(f, "{}", r.as_str()),
            Arg::Imm(e) => write!(f, "{}", e.format_zilog()),
            Arg::Mem(e) => write!(f, "({})", e.format_zilog()),
            Arg::Ind(r) => write!(f, "({})", r.as_str()),
            Arg::Index(r, n) => write!(f, "{}", Op8::Indexed(*r, *n).format_zilog()),
            Arg::PortC => write!(f, "(c)"),
        }
    }
}
fn byte(a: Arg) -> Op8 {
    match a {
        Arg::Name(s) => Op8::Reg(Reg8::parse(&s).expect("ABI byte register")),
        Arg::R8(r) => Op8::Reg(r),
        Arg::Imm(SymExpr::Addr(n)) => Op8::Imm(u8::try_from(n).expect("byte immediate")),
        Arg::Ind(Reg16::HL) => Op8::HlInd,
        Arg::Index(r, n) => Op8::Indexed(r, n),
        _ => panic!("invalid byte operand: {a:?}"),
    }
}
fn word(a: Arg) -> Reg16 {
    match a {
        Arg::R16(r) => r,
        Arg::Name(s) => Reg16::parse(&s).expect("ABI register pair"),
        _ => panic!("expected register pair: {a:?}"),
    }
}
fn target(a: Arg) -> String {
    a.to_string()
}
fn condition(a: Arg) -> Cond {
    Cond::parse(&a.to_string()).expect("branch condition")
}
#[derive(Clone, Copy)]
pub(crate) enum Opcode {
    Ld,
    Add,
    Adc,
    Sbc,
    Sub,
    And,
    Or,
    Xor,
    Cp,
    Inc,
    Dec,
    Rl,
    Rr,
    Sla,
    Sra,
    Srl,
    Bit,
    Set,
    Res,
    Ex,
    Push,
    Pop,
    Jp,
    Jr,
    Djnz,
    Call,
    Ret,
    In,
    Out,
    Neg,
    Cpl,
    Daa,
    Rld,
    Rrd,
    Rla,
    Rra,
    Rlca,
    Rrca,
    Ccf,
    Di,
    Ei,
    Halt,
    Ldir,
    Reti,
}
pub(crate) fn build(op: Opcode, mut args: Vec<Arg>) -> LirInst {
    use Opcode::*;
    let first = || args.first().cloned().expect("operand");
    match op {
        Ld => {
            assert_eq!(args.len(), 2);
            let mut src = args.pop().unwrap();
            let mut dst = args.pop().unwrap();
            if let Arg::Name(s) = &dst {
                dst = if let Some(r) = Reg8::parse(s) {
                    Arg::R8(r)
                } else {
                    Arg::R16(Reg16::parse(s).expect("LD destination register"))
                };
            }
            if !matches!(dst,Arg::R16(r) if r!=Reg16::SP) {
                if let Arg::Name(s) = &src {
                    if let Some(r) = Reg8::parse(s) {
                        src = Arg::R8(r);
                    } else if let Some(r) = Reg16::parse(s) {
                        src = Arg::R16(r);
                    }
                }
            }
            match (dst, src) {
                (Arg::R8(dst), Arg::Mem(addr)) => LirInst::LdMem8 { dst, addr },
                (Arg::R8(Reg8::A), Arg::Ind(r @ (Reg16::BC | Reg16::DE))) => LirInst::LdAInd16(r),
                (Arg::R8(dst), src) => LirInst::Ld8 {
                    dst,
                    src: byte(src),
                },
                (Arg::R16(dst), Arg::Mem(addr)) => LirInst::Ld16Mem { dst, addr },
                (Arg::R16(Reg16::SP), Arg::R16(src)) => LirInst::LdSp(src),
                (Arg::R16(dst), src) => LirInst::Ld16Imm {
                    dst,
                    val: expr(src),
                },
                (Arg::Mem(addr), Arg::R8(src)) => LirInst::StMem8 { addr, src },
                (Arg::Mem(addr), Arg::R16(src)) => LirInst::St16Mem { addr, src },
                (Arg::Ind(Reg16::HL), src) => LirInst::StHlInd8 { src: byte(src) },
                (Arg::Ind(r @ (Reg16::BC | Reg16::DE)), Arg::R8(Reg8::A)) => LirInst::StInd16A(r),
                (Arg::Index(reg, disp), src) => LirInst::LdInd8 {
                    reg,
                    disp,
                    src: byte(src),
                },
                pair => panic!("invalid LD operands: {pair:?}"),
            }
        }
        Add | Adc | Sbc | Sub | And | Or | Xor | Cp => {
            if args.len() == 2
                && (matches!(args[0], Arg::R16(_))
                    || matches!(&args[0], Arg::Name(s) if Reg16::parse(s).is_some()))
            {
                let dst = word(args[0].clone());
                let src = word(args[1].clone());
                return match op {
                    Add => LirInst::Add16 { dst, src },
                    Adc if dst == Reg16::HL => LirInst::AdcHl { src },
                    Sbc if dst == Reg16::HL => LirInst::SbcHl { src },
                    _ => panic!("invalid wide ALU"),
                };
            }
            let src = byte(args.pop().expect("ALU source"));
            let op = match op {
                Add => AluOp8::Add,
                Adc => AluOp8::Adc,
                Sbc => AluOp8::Sbc,
                Sub => AluOp8::Sub,
                And => AluOp8::And,
                Or => AluOp8::Or,
                Xor => AluOp8::Xor,
                Cp => AluOp8::Cp,
                _ => unreachable!(),
            };
            LirInst::Alu8 { op, src }
        }
        Inc | Dec => match match first() {
            Arg::Name(name) => Reg16::parse(&name).map(Arg::R16).unwrap_or(Arg::Name(name)),
            other => other,
        } {
            Arg::R16(r) => {
                if matches!(op, Inc) {
                    LirInst::Inc16(r)
                } else {
                    LirInst::Dec16(r)
                }
            }
            a => {
                if matches!(op, Inc) {
                    LirInst::Inc8(byte(a))
                } else {
                    LirInst::Dec8(byte(a))
                }
            }
        },
        Rl | Rr | Sla | Sra | Srl => LirInst::Shift8 {
            op: match op {
                Rl => ShiftOp::Rl,
                Rr => ShiftOp::Rr,
                Sla => ShiftOp::Sla,
                Sra => ShiftOp::Sra,
                Srl => ShiftOp::Srl,
                _ => unreachable!(),
            },
            target: byte(first()),
        },
        Bit | Set | Res => {
            let bit = match first() {
                Arg::Imm(SymExpr::Addr(n)) => u8::try_from(n).expect("bit number"),
                _ => panic!("bit number"),
            };
            assert!(bit < 8);
            let target = byte(args.pop().unwrap());
            match op {
                Bit => LirInst::Bit { bit, target },
                Set => LirInst::Set { bit, target },
                Res => LirInst::Res { bit, target },
                _ => unreachable!(),
            }
        }
        Ex => match (first(), args[1].clone()) {
            (Arg::R16(Reg16::DE), Arg::R16(Reg16::HL))
            | (Arg::R16(Reg16::HL), Arg::R16(Reg16::DE)) => LirInst::ExDeHl,
            (Arg::Ind(Reg16::SP), Arg::R16(Reg16::HL)) => LirInst::ExSpHl,
            (Arg::Ind(Reg16::SP), Arg::R16(Reg16::IX)) => LirInst::ExSpIndex(IndexReg::IX),
            (Arg::Ind(Reg16::SP), Arg::R16(Reg16::IY)) => LirInst::ExSpIndex(IndexReg::IY),
            pair => panic!("invalid EX: {pair:?}"),
        },
        Push => LirInst::Push(word(first())),
        Pop => LirInst::Pop(word(first())),
        Jp | Jr | Call => {
            let dst = args.pop().expect("branch target");
            let cond = if args.is_empty() {
                None
            } else {
                Some(condition(args.remove(0)))
            };
            if matches!(op, Jp) && cond.is_none() {
                match dst {
                    Arg::Ind(r) => return LirInst::JpInd(r),
                    Arg::Index(IndexReg::IX, 0) => return LirInst::JpInd(Reg16::IX),
                    Arg::Index(IndexReg::IY, 0) => return LirInst::JpInd(Reg16::IY),
                    _ => {}
                }
            }
            let target = target(dst);
            match op {
                Jp => LirInst::Jp { cond, target },
                Jr => LirInst::Jr { cond, target },
                Call => LirInst::Call { cond, target },
                _ => unreachable!(),
            }
        }
        Djnz => LirInst::Djnz(target(first())),
        Ret => LirInst::Ret(args.first().cloned().map(condition)),
        In => match args[1] {
            Arg::PortC => LirInst::InAC,
            Arg::Mem(SymExpr::Addr(n)) => LirInst::InAImm(u8::try_from(n).expect("port")),
            _ => panic!("IN operand"),
        },
        Out => match first() {
            Arg::PortC => LirInst::OutCA,
            Arg::Mem(SymExpr::Addr(n)) => LirInst::OutImmA(u8::try_from(n).expect("port")),
            _ => panic!("OUT operand"),
        },
        Neg => LirInst::Neg,
        Cpl => LirInst::Cpl,
        Daa => LirInst::Daa,
        Rld => LirInst::Rld,
        Rrd => LirInst::Rrd,
        Rla => LirInst::Rla,
        Rra => LirInst::Rra,
        Rlca => LirInst::Rlca,
        Rrca => LirInst::Rrca,
        Ccf => LirInst::Ccf,
        Di => LirInst::Di,
        Ei => LirInst::Ei,
        Halt => LirInst::Halt,
        Ldir => LirInst::Ldir,
        Reti => LirInst::Reti,
    }
}

pub(crate) fn number(a: Arg) -> u16 {
    match a {
        Arg::Imm(SymExpr::Addr(n)) => n,
        _ => panic!("numeric operand"),
    }
}
pub(crate) fn offset_arg(base: Arg, amount: Arg, negative: bool) -> Arg {
    let n = i32::from(number(amount));
    offset(base, if negative { -n } else { n })
}
pub(crate) fn index_arg(reg: IndexReg, amount: Arg, negative: bool) -> Arg {
    let n = number(amount) as i16;
    index(
        reg,
        if negative {
            n.checked_neg().expect("index displacement")
        } else {
            n
        },
    )
}

pub(crate) fn r8(reg: Reg8) -> Arg {
    Arg::R8(reg)
}
pub(crate) fn r16(reg: Reg16) -> Arg {
    Arg::R16(reg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_index_addresses_keep_their_addressing_mode() {
        for (name, reg) in [("ix", IndexReg::IX), ("iy", IndexReg::IY)] {
            for disp in [-128, 0, 127] {
                let addr = mem(offset(arg(name), disp));
                assert_eq!(
                    build(Opcode::Ld, vec![addr, imm(1)]),
                    LirInst::LdInd8 {
                        reg,
                        disp: disp as i8,
                        src: Op8::Imm(1)
                    }
                );
            }
        }
    }

    #[test]
    fn dynamic_register_pairs_select_wide_operations() {
        assert_eq!(
            build(Opcode::Inc, vec![arg("ix")]),
            LirInst::Inc16(Reg16::IX)
        );
        assert_eq!(
            build(Opcode::Dec, vec![arg("iy")]),
            LirInst::Dec16(Reg16::IY)
        );
        assert_eq!(
            build(Opcode::Add, vec![arg("ix"), r16(Reg16::DE)]),
            LirInst::Add16 {
                dst: Reg16::IX,
                src: Reg16::DE
            }
        );
        assert_eq!(
            build(Opcode::Ld, vec![r16(Reg16::HL), arg("a")]),
            LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Sym("a".into())
            }
        );
    }

    #[test]
    fn zero_offset_keeps_symbol_identity() {
        assert_eq!(offset(symbol("__aun_ram"), 0), symbol("__aun_ram"));
        assert_eq!(offset(imm(65535), 1), imm(0));
        // An explicit symbol named ix is distinct from the ABI register name.
        assert_eq!(
            mem(offset(symbol("ix"), 1)),
            Arg::Mem(SymExpr::SymOffset("ix".into(), 1))
        );
    }
}

impl ToArg for char {
    fn arg(&self) -> Arg { Arg::R8(Reg8::parse(&self.to_string()).expect("ABI byte register")) }
}
