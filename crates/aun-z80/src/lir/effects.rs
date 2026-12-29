//! Instruction-local effects from the documented Z80 ISA (Zilog UM0080).
//!
//! Calls describe the CPU instruction, not the callee's ABI or transitive
//! effects. Consumers must supply those summaries and handle control flow before
//! treating writes as unconditional kills. Flags cover the six documented bits;
//! undocumented flag bits and refresh-register behavior are outside this model.

use super::{AluOp8, Cond, IndexReg, LirInst, Op8, Reg8, Reg16, ShiftOp, SymExpr};
use std::ops::{BitOr, BitOrAssign};

/// Byte registers and address registers. Bit 1 is reserved for whole-F adapters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegSet(u16);

impl RegSet {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self(0x7fd);

    pub const fn bits(self) -> u16 {
        self.0
    }
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    pub fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn r8(reg: Reg8) -> Self {
        Self(
            1 << match reg {
                Reg8::A => 0,
                Reg8::B => 2,
                Reg8::C => 3,
                Reg8::D => 4,
                Reg8::E => 5,
                Reg8::H => 6,
                Reg8::L => 7,
            },
        )
    }

    /// AF contributes A here; its flag access is described separately.
    pub fn r16(reg: Reg16) -> Self {
        match reg {
            Reg16::BC => Self::r8(Reg8::B) | Self::r8(Reg8::C),
            Reg16::DE => Self::r8(Reg8::D) | Self::r8(Reg8::E),
            Reg16::HL => Self::r8(Reg8::H) | Self::r8(Reg8::L),
            Reg16::AF => Self::r8(Reg8::A),
            Reg16::IX => Self(1 << 8),
            Reg16::IY => Self(1 << 9),
            Reg16::SP => Self(1 << 10),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlagSet(u8);

impl FlagSet {
    pub const NONE: Self = Self(0);
    pub const S: Self = Self(0x80);
    pub const Z: Self = Self(0x40);
    pub const H: Self = Self(0x10);
    pub const PV: Self = Self(0x04);
    pub const N: Self = Self(0x02);
    pub const C: Self = Self(0x01);
    pub const ALL: Self = Self(0xd7);

    pub const fn bits(self) -> u8 {
        self.0
    }
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    pub fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn condition(cond: Cond) -> Self {
        match cond {
            Cond::Z | Cond::NZ => Self::Z,
            Cond::C | Cond::NC => Self::C,
            Cond::PO | Cond::PE => Self::PV,
            Cond::P | Cond::M => Self::S,
        }
    }
}

macro_rules! bitset_ops {
    ($ty:ty) => {
        impl BitOr for $ty {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }
        impl BitOrAssign for $ty {
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }
    };
}
bitset_ops!(RegSet);
bitset_ops!(FlagSet);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryAddress<'a> {
    Fixed(&'a SymExpr),
    /// Relative to the register value before executing the instruction.
    Indirect {
        base: Reg16,
        displacement: i16,
    },
    Block {
        base: Reg16,
        descending: bool,
    },
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemorySize {
    Bytes(u16),
    /// LDIR/LDDR transfer BC bytes, or 65,536 bytes when entry BC is zero.
    BcCount,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAccess<'a> {
    pub address: MemoryAddress<'a>,
    pub size: MemorySize,
    pub kind: MemoryKind,
}

impl MemoryAccess<'_> {
    /// Conservative alias query in one register state. Comparing accesses from
    /// different instructions requires proving any relevant base unchanged.
    /// Symbol names alone never prove disjointness (equates can alias).
    pub fn may_overlap(self, other: Self) -> bool {
        let (MemorySize::Bytes(a_len), MemorySize::Bytes(b_len)) = (self.size, other.size) else {
            return true;
        };
        let offsets = match (self.address, other.address) {
            (MemoryAddress::Fixed(SymExpr::Addr(a)), MemoryAddress::Fixed(SymExpr::Addr(b))) => {
                Some((*a, *b))
            }
            (
                MemoryAddress::Indirect {
                    base: a,
                    displacement: x,
                },
                MemoryAddress::Indirect {
                    base: b,
                    displacement: y,
                },
            ) if a == b => Some((x as u16, y as u16)),
            (MemoryAddress::Fixed(a), MemoryAddress::Fixed(b)) => {
                fn symbol(expr: &SymExpr) -> Option<(&str, u16)> {
                    match expr {
                        SymExpr::Sym(s) => Some((s, 0)),
                        SymExpr::SymOffset(s, off) => Some((s, *off as u16)),
                        _ => None,
                    }
                }
                match (symbol(a), symbol(b)) {
                    (Some((a, x)), Some((b, y))) if a == b => Some((x, y)),
                    _ => None,
                }
            }
            _ => None,
        };
        match offsets {
            Some((a, b)) => {
                a_len != 0 && b_len != 0 && (b.wrapping_sub(a) < a_len || a.wrapping_sub(b) < b_len)
            }
            None => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackEffect {
    /// Signed change to SP (push is -2, pop is +2).
    Adjust(i16),
    /// Change only on a taken conditional call/return.
    ConditionalAdjust(i16),
    Assign,
    Unknown,
}

impl StackEffect {
    /// Maximum immediate stack growth; conditional effects include the taken path.
    /// This excludes callee usage and does not imply a whole-function bound.
    pub fn max_push_bytes(self) -> Option<u16> {
        match self {
            Self::Adjust(delta) | Self::ConditionalAdjust(delta) => {
                Some(if delta < 0 { delta.unsigned_abs() } else { 0 })
            }
            Self::Assign | Self::Unknown => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlFlow<'a> {
    Next,
    Branch { target: &'a str, conditional: bool },
    Indirect { register: Reg16 },
    Call { target: &'a str, conditional: bool },
    Return { conditional: bool },
    Halt,
    Unknown,
}

/// Z80 shadow register bank swap performed by an instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BankSwitch {
    #[default]
    None,
    /// `ex af, af'` (exchanges `A`/`F` with `A'`/`F'`).
    Af,
    /// `exx` (exchanges `BC`/`DE`/`HL` with `BC'`/`DE'`/`HL'`).
    Gpr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstEffects<'a> {
    pub reads: RegSet,
    pub writes: RegSet,
    pub flags_read: FlagSet,
    pub flags_written: FlagSet,
    /// Conditional instructions access memory only on the taken path.
    pub memory: [Option<MemoryAccess<'a>>; 2],
    pub stack: StackEffect,
    pub flow: ControlFlow<'a>,
    pub bank_switch: BankSwitch,
    pub io: bool,
    pub changes_interrupts: bool,
    pub unknown: bool,
}

impl Default for InstEffects<'_> {
    fn default() -> Self {
        Self {
            reads: RegSet::NONE,
            writes: RegSet::NONE,
            flags_read: FlagSet::NONE,
            flags_written: FlagSet::NONE,
            memory: [None, None],
            stack: StackEffect::Adjust(0),
            flow: ControlFlow::Next,
            bank_switch: BankSwitch::None,
            io: false,
            changes_interrupts: false,
            unknown: false,
        }
    }
}

impl<'a> InstEffects<'a> {
    /// Returns `true` if this instruction switches between main and shadow Z80 register banks.
    #[inline]
    pub const fn is_bank_switch(self) -> bool {
        !matches!(self.bank_switch, BankSwitch::None)
    }

    /// Returns `true` if single-bank register/flag analyses must treat this instruction as an
    /// opaque barrier (either truly unknown `Raw` semantics or a main↔shadow bank swap).
    #[inline]
    pub const fn is_reg_opaque(self) -> bool {
        self.unknown || self.is_bank_switch()
    }

    /// Returns `true` if this instruction has truly unknown semantics (such as `Raw` inline
    /// assembly), as opposed to a modeled Z80 main↔shadow bank swap (`exx` / `ex af, af'`).
    #[inline]
    pub const fn is_truly_opaque(self) -> bool {
        self.unknown
    }

    /// Returns `true` if this instruction does not switch the `AF`/`AF'` bank axis and does
    /// not have unknown semantics (`exx` preserves the `AF` axis; `ex af, af'` and `Raw` do not).
    #[inline]
    pub const fn preserves_af_axis(self) -> bool {
        !self.unknown && !matches!(self.bank_switch, BankSwitch::Af)
    }

    /// Returns `true` if this instruction does not switch the `BC`/`DE`/`HL` ↔ `BC'`/`DE'`/`HL'`
    /// bank axis and does not have unknown semantics (`ex af, af'` preserves the GPR axis; `exx`
    /// and `Raw` do not).
    #[inline]
    pub const fn preserves_gpr_axis(self) -> bool {
        !self.unknown && !matches!(self.bank_switch, BankSwitch::Gpr)
    }

    /// Returns `true` if this instruction preserves the bank-independent plane (`IX`, `IY`, `SP`,
    /// and RAM) as a modeled Z80 instruction (i.e., not truly unknown `Raw`). Both `exx` and
    /// `ex af, af'` preserve `IX`, `IY`, `SP`, and RAM.
    #[inline]
    pub const fn preserves_shared_regs(self) -> bool {
        !self.unknown
    }
    fn memory(&mut self, address: MemoryAddress<'a>, size: MemorySize, kind: MemoryKind) {
        *self
            .memory
            .iter_mut()
            .find(|m| m.is_none())
            .expect("at most two memory effects") = Some(MemoryAccess {
            address,
            size,
            kind,
        });
    }

    fn indirect(&mut self, base: Reg16, displacement: i16, size: u16, kind: MemoryKind) {
        self.reads |= RegSet::r16(base);
        self.memory(
            MemoryAddress::Indirect { base, displacement },
            MemorySize::Bytes(size),
            kind,
        );
    }

    fn read_op8(&mut self, op: Op8) {
        match op {
            Op8::Reg(r) => self.reads |= RegSet::r8(r),
            Op8::Imm(_) => {}
            Op8::HlInd => self.indirect(Reg16::HL, 0, 1, MemoryKind::Read),
            Op8::Indexed(reg, disp) => {
                self.indirect(index_reg(reg), i16::from(disp), 1, MemoryKind::Read)
            }
        }
    }

    fn modify_op8(&mut self, op: Op8) {
        match op {
            Op8::Reg(r) => {
                self.reads |= RegSet::r8(r);
                self.writes |= RegSet::r8(r);
            }
            Op8::HlInd => self.indirect(Reg16::HL, 0, 1, MemoryKind::ReadWrite),
            Op8::Indexed(reg, disp) => {
                self.indirect(index_reg(reg), i16::from(disp), 1, MemoryKind::ReadWrite)
            }
            // An immediate destination is not encodable, but keep effects
            // conservative if a manually constructed LIR uses one.
            Op8::Imm(_) => self.unknown = true,
        }
    }

    fn stack_access(&mut self, delta: i16, conditional: bool) {
        self.indirect(
            Reg16::SP,
            if delta < 0 { delta } else { 0 },
            2,
            if delta < 0 {
                MemoryKind::Write
            } else {
                MemoryKind::Read
            },
        );
        self.writes |= RegSet::r16(Reg16::SP);
        self.stack = if conditional {
            StackEffect::ConditionalAdjust(delta)
        } else {
            StackEffect::Adjust(delta)
        };
    }

    /// Adapter for passes that track F as one register, at bit 1. Partial flag
    /// writers read the old F so its preserved bits remain live.
    pub fn whole_register_uses_defs(&self) -> (u16, u16) {
        let partial = self.flags_written != FlagSet::NONE && self.flags_written != FlagSet::ALL;
        let uses_f = self.flags_read != FlagSet::NONE || partial;
        (
            self.reads.bits() | if uses_f { 2 } else { 0 },
            self.writes.bits()
                | if self.flags_written != FlagSet::NONE {
                    2
                } else {
                    0
                },
        )
    }
}

fn index_reg(reg: IndexReg) -> Reg16 {
    match reg {
        IndexReg::IX => Reg16::IX,
        IndexReg::IY => Reg16::IY,
    }
}

impl LirInst {
    /// Local CPU effects. This exhaustive match must grow with the instruction
    /// enum; calls require separate callee summaries and Raw is an opaque barrier.
    pub fn effects(&self) -> InstEffects<'_> {
        use FlagSet as F;
        use MemoryKind::{Read, ReadWrite, Write};
        use RegSet as R;
        let mut e = InstEffects::default();
        match self {
            Self::Ld8 { dst, src } => {
                e.read_op8(*src);
                e.writes |= R::r8(*dst);
            }
            Self::LdAInd16(r) => {
                e.indirect(*r, 0, 1, Read);
                e.writes |= R::r8(Reg8::A);
            }
            Self::StInd16A(r) => {
                e.indirect(*r, 0, 1, Write);
                e.reads |= R::r8(Reg8::A);
            }
            Self::Ld8SymHi { dst, .. } => {
                e.writes |= R::r8(*dst);
            }
            Self::LdMem8 { dst, addr } => {
                e.memory(MemoryAddress::Fixed(addr), MemorySize::Bytes(1), Read);
                e.writes |= R::r8(*dst);
            }
            Self::StMem8 { addr, src } => {
                e.memory(MemoryAddress::Fixed(addr), MemorySize::Bytes(1), Write);
                e.reads |= R::r8(*src);
            }
            Self::LdInd8 { reg, disp, src } => {
                e.indirect(index_reg(*reg), i16::from(*disp), 1, Write);
                e.read_op8(*src);
            }
            Self::StHlInd8 { src } => {
                e.indirect(Reg16::HL, 0, 1, Write);
                e.read_op8(*src);
            }
            Self::Ld16Imm { dst, .. } | Self::Ld16Mem { dst, .. } => {
                e.writes |= R::r16(*dst);
                if *dst == Reg16::SP {
                    e.stack = StackEffect::Assign;
                }
                if let Self::Ld16Mem { addr, .. } = self {
                    e.memory(MemoryAddress::Fixed(addr), MemorySize::Bytes(2), Read);
                }
            }
            Self::St16Mem { addr, src } => {
                e.reads |= R::r16(*src);
                e.memory(MemoryAddress::Fixed(addr), MemorySize::Bytes(2), Write);
            }
            Self::LdSp(src) => {
                e.reads |= R::r16(*src);
                e.writes |= R::r16(Reg16::SP);
                e.stack = StackEffect::Assign;
            }
            Self::Alu8 { op, src } => {
                e.reads |= R::r8(Reg8::A);
                e.read_op8(*src);
                if *op != AluOp8::Cp {
                    e.writes |= R::r8(Reg8::A);
                }
                if matches!(op, AluOp8::Adc | AluOp8::Sbc) {
                    e.flags_read = F::C;
                }
                e.flags_written = F::ALL;
            }
            Self::Add16 { dst, src } => {
                e.reads |= R::r16(*dst) | R::r16(*src);
                e.writes |= R::r16(*dst);
                e.flags_written = F::H | F::N | F::C;
                if *dst == Reg16::SP {
                    e.stack = StackEffect::Assign;
                }
            }
            Self::SbcHl { src } | Self::AdcHl { src } => {
                e.reads |= R::r16(Reg16::HL) | R::r16(*src);
                e.writes |= R::r16(Reg16::HL);
                e.flags_read = F::C;
                e.flags_written = F::ALL;
            }
            Self::Inc8(op) | Self::Dec8(op) => {
                e.modify_op8(*op);
                e.flags_written = F::S | F::Z | F::H | F::PV | F::N;
            }
            Self::Inc16(r) | Self::Dec16(r) => {
                e.reads |= R::r16(*r);
                e.writes |= R::r16(*r);
                if *r == Reg16::SP {
                    e.stack = StackEffect::Adjust(if matches!(self, Self::Inc16(_)) {
                        1
                    } else {
                        -1
                    });
                }
            }
            Self::Shift8 { op, target } => {
                e.modify_op8(*target);
                e.flags_written = F::ALL;
                if matches!(op, ShiftOp::Rl | ShiftOp::Rr) {
                    e.flags_read = F::C;
                }
            }
            Self::Bit { target, .. } => {
                e.read_op8(*target);
                e.flags_written = F::S | F::Z | F::H | F::PV | F::N;
            }
            Self::Set { target, .. } | Self::Res { target, .. } => e.modify_op8(*target),
            Self::Neg => {
                e.reads |= R::r8(Reg8::A);
                e.writes |= R::r8(Reg8::A);
                e.flags_written = F::ALL;
            }
            Self::Cpl => {
                e.reads |= R::r8(Reg8::A);
                e.writes |= R::r8(Reg8::A);
                e.flags_written = F::H | F::N;
            }
            Self::Daa => {
                e.reads |= R::r8(Reg8::A);
                e.writes |= R::r8(Reg8::A);
                e.flags_read = F::H | F::N | F::C;
                e.flags_written = F::S | F::Z | F::H | F::PV | F::C;
            }
            Self::Rld | Self::Rrd => {
                e.reads |= R::r8(Reg8::A);
                e.writes |= R::r8(Reg8::A);
                e.indirect(Reg16::HL, 0, 1, ReadWrite);
                e.flags_written = F::S | F::Z | F::H | F::PV | F::N;
            }
            Self::Rla | Self::Rra | Self::Rlca | Self::Rrca => {
                e.reads |= R::r8(Reg8::A);
                e.writes |= R::r8(Reg8::A);
                e.flags_written = F::H | F::N | F::C;
                if matches!(self, Self::Rla | Self::Rra) {
                    e.flags_read = F::C;
                }
            }
            Self::Ccf | Self::Scf => {
                e.flags_written = F::H | F::N | F::C;
                if matches!(self, Self::Ccf) {
                    e.flags_read = F::C;
                }
            }
            Self::Nop => {}
            Self::Di | Self::Ei => e.changes_interrupts = true,
            Self::Halt => e.flow = ControlFlow::Halt,
            Self::Ldi | Self::Ldd => {
                let r = R::r16(Reg16::BC) | R::r16(Reg16::DE) | R::r16(Reg16::HL);
                e.reads |= r;
                e.writes |= r;
                e.flags_written = F::H | F::PV | F::N;
                e.indirect(Reg16::HL, 0, 1, Read);
                e.indirect(Reg16::DE, 0, 1, Write);
            }
            Self::Ldir | Self::Lddr => {
                let r = R::r16(Reg16::BC) | R::r16(Reg16::DE) | R::r16(Reg16::HL);
                e.reads |= r;
                e.writes |= r;
                e.flags_written = F::H | F::PV | F::N;
                for (base, kind) in [(Reg16::HL, Read), (Reg16::DE, Write)] {
                    e.memory(
                        MemoryAddress::Block {
                            base,
                            descending: matches!(self, Self::Lddr),
                        },
                        MemorySize::BcCount,
                        kind,
                    );
                }
            }
            Self::ExDeHl => {
                let r = R::r16(Reg16::DE) | R::r16(Reg16::HL);
                e.reads |= r;
                e.writes |= r;
            }
            Self::ExAf => {
                let r = R::r8(Reg8::A);
                e.reads |= r;
                e.writes |= r;
                e.flags_read = F::ALL;
                e.flags_written = F::ALL;
                e.bank_switch = BankSwitch::Af;
            }
            Self::Exx => {
                let r = R::r16(Reg16::BC) | R::r16(Reg16::DE) | R::r16(Reg16::HL);
                e.reads |= r;
                e.writes |= r;
                e.bank_switch = BankSwitch::Gpr;
            }
            Self::ExSpHl | Self::ExSpIndex(_) => {
                let reg = match self {
                    Self::ExSpIndex(r) => index_reg(*r),
                    _ => Reg16::HL,
                };
                e.indirect(Reg16::SP, 0, 2, ReadWrite);
                e.reads |= R::r16(reg);
                e.writes |= R::r16(reg);
            }
            Self::Push(r) => {
                e.reads |= R::r16(*r);
                if *r == Reg16::AF {
                    e.flags_read = F::ALL;
                }
                e.stack_access(-2, false);
            }
            Self::Pop(r) => {
                e.writes |= R::r16(*r);
                if *r == Reg16::AF {
                    e.flags_written = F::ALL;
                }
                e.stack_access(2, false);
            }
            Self::Jp { cond, target } | Self::Jr { cond, target } => {
                if let Some(cond) = cond {
                    e.flags_read = F::condition(*cond);
                }
                e.flow = ControlFlow::Branch {
                    target,
                    conditional: cond.is_some(),
                };
            }
            Self::JpInd(reg) => {
                e.reads |= R::r16(*reg);
                e.flow = ControlFlow::Indirect { register: *reg };
            }
            Self::Djnz(target) => {
                e.reads |= R::r8(Reg8::B);
                e.writes |= R::r8(Reg8::B);
                e.flow = ControlFlow::Branch {
                    target,
                    conditional: true,
                };
            }
            Self::Call { cond, target } => {
                if let Some(cond) = cond {
                    e.flags_read = F::condition(*cond);
                }
                e.stack_access(-2, cond.is_some());
                e.flow = ControlFlow::Call {
                    target,
                    conditional: cond.is_some(),
                };
            }
            Self::Ret(cond) => {
                if let Some(cond) = cond {
                    e.flags_read = F::condition(*cond);
                }
                e.stack_access(2, cond.is_some());
                e.flow = ControlFlow::Return {
                    conditional: cond.is_some(),
                };
            }
            Self::Reti | Self::Retn => {
                e.stack_access(2, false);
                e.flow = ControlFlow::Return { conditional: false };
                e.changes_interrupts = true;
            }
            Self::InAImm(_) | Self::InAC => {
                e.reads |= if matches!(self, Self::InAC) {
                    R::r16(Reg16::BC)
                } else {
                    R::r8(Reg8::A)
                };
                e.writes |= R::r8(Reg8::A);
                e.io = true;
                if matches!(self, Self::InAC) {
                    e.flags_written = F::S | F::Z | F::H | F::PV | F::N;
                }
            }
            Self::OutImmA(_) | Self::OutCA => {
                e.reads |= R::r8(Reg8::A);
                e.io = true;
                if matches!(self, Self::OutCA) {
                    e.reads |= R::r16(Reg16::BC);
                }
            }
            Self::Raw(_) => {
                e.reads = R::ALL;
                e.writes = R::ALL;
                e.flags_read = F::ALL;
                e.flags_written = F::ALL;
                e.memory(MemoryAddress::Unknown, MemorySize::Unknown, ReadWrite);
                e.stack = StackEffect::Unknown;
                e.flow = ControlFlow::Unknown;
                e.io = true;
                e.changes_interrupts = true;
                e.unknown = true;
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{LirItem, parse_zilog_to_lir};

    fn inst(text: &str) -> LirInst {
        match parse_zilog_to_lir(text).remove(0) {
            LirItem::Inst(inst) => inst,
            _ => panic!("expected instruction: {text}"),
        }
    }

    #[test]
    fn word_stores_overlap_the_byte_above_and_wrap_at_64k() {
        let word = inst("ld (0xC000), hl");
        let byte = inst("ld a, (0xC001)");
        let next = inst("ld a, (0xC002)");
        let end = inst("ld (0xFFFF), de");
        let zero = inst("ld a, (0x0000)");
        let mem = |i: &LirInst| i.effects().memory[0].unwrap().size;
        assert_eq!(mem(&word), MemorySize::Bytes(2));
        assert_eq!(mem(&byte), MemorySize::Bytes(1));
        assert!(
            word.effects().memory[0]
                .unwrap()
                .may_overlap(byte.effects().memory[0].unwrap())
        );
        assert!(
            byte.effects().memory[0]
                .unwrap()
                .may_overlap(word.effects().memory[0].unwrap())
        );
        assert!(
            !word.effects().memory[0]
                .unwrap()
                .may_overlap(next.effects().memory[0].unwrap())
        );
        assert!(
            end.effects().memory[0]
                .unwrap()
                .may_overlap(zero.effects().memory[0].unwrap())
        );
    }

    #[test]
    fn indexed_and_symbolic_ranges_remain_conservative() {
        let indexed = inst("inc (ix - 2)");
        let e = indexed.effects();
        assert_eq!(e.memory[0].unwrap().kind, MemoryKind::ReadWrite);
        assert!(e.reads.contains(RegSet::r16(Reg16::IX)));
        assert_eq!(e.writes, RegSet::NONE);
        let a = inst("ld (slot), hl");
        let b = inst("ld a, (slot + 1)");
        let c = inst("ld a, (slot + 2)");
        let alias = inst("ld a, (another_equate)");
        let access = a.effects().memory[0].unwrap();
        assert!(access.may_overlap(b.effects().memory[0].unwrap()));
        assert!(!access.may_overlap(c.effects().memory[0].unwrap()));
        assert!(access.may_overlap(alias.effects().memory[0].unwrap()));
    }

    #[test]
    fn partial_flags_and_condition_inputs_are_distinct() {
        let inc_inst = inst("inc a");
        let inc = inc_inst.effects();
        assert!(!inc.flags_written.intersects(FlagSet::C));
        assert!(
            inc.flags_written
                .contains(FlagSet::Z | FlagSet::S | FlagSet::PV)
        );
        assert_eq!(inc.flags_read, FlagSet::NONE);
        assert_ne!(inc.whole_register_uses_defs().0 & 2, 0);
        let add_inst = inst("add hl, de");
        let add = add_inst.effects();
        assert_eq!(add.flags_written, FlagSet::H | FlagSet::N | FlagSet::C);
        assert_eq!(inst("jr z, label").effects().flags_read, FlagSet::Z);
        assert_eq!(inst("jp pe, label").effects().flags_read, FlagSet::PV);
        assert_eq!(inst("djnz label").effects().flags_read, FlagSet::NONE);
        assert_eq!(inst("adc a, b").effects().flags_read, FlagSet::C);
        assert_eq!(inst("pop af").effects().flags_written, FlagSet::ALL);
    }

    #[test]
    fn calls_returns_and_stack_exchange_have_local_cpu_effects() {
        let call_inst = inst("call z, f");
        let call = call_inst.effects();
        assert_eq!(
            call.flow,
            ControlFlow::Call {
                target: "f",
                conditional: true
            }
        );
        assert_eq!(call.stack, StackEffect::ConditionalAdjust(-2));
        assert_eq!(
            call.memory[0].unwrap().address,
            MemoryAddress::Indirect {
                base: Reg16::SP,
                displacement: -2
            }
        );
        assert_eq!(call.reads, RegSet::r16(Reg16::SP));
        assert_eq!(
            inst("ret nz").effects().stack,
            StackEffect::ConditionalAdjust(2)
        );
        assert_eq!(inst("push hl").effects().stack, StackEffect::Adjust(-2));
        assert_eq!(inst("pop hl").effects().stack, StackEffect::Adjust(2));
        assert_eq!(inst("inc sp").effects().stack, StackEffect::Adjust(1));
        assert_eq!(inst("ld sp, hl").effects().stack, StackEffect::Assign);
        let exchange_inst = inst("ex (sp), ix");
        let exchange = exchange_inst.effects();
        assert_eq!(exchange.stack, StackEffect::Adjust(0));
        assert_eq!(exchange.writes, RegSet::r16(Reg16::IX));
        assert_eq!(exchange.memory[0].unwrap().kind, MemoryKind::ReadWrite);
        assert_eq!(exchange.memory[0].unwrap().size, MemorySize::Bytes(2));
    }

    #[test]
    fn block_io_and_unknown_effects_cannot_be_mistaken_for_plain_loads() {
        let copy_inst = inst("lddr");
        let copy = copy_inst.effects();
        assert_eq!(copy.memory[0].unwrap().size, MemorySize::BcCount);
        assert_eq!(copy.memory[1].unwrap().kind, MemoryKind::Write);
        assert_eq!(
            copy.memory[0].unwrap().address,
            MemoryAddress::Block {
                base: Reg16::HL,
                descending: true
            }
        );
        assert!(inst("in a, (c)").effects().io);
        assert!(
            !inst("in a, (0xF0)")
                .effects()
                .flags_written
                .intersects(FlagSet::ALL)
        );
        assert!(inst("di").effects().changes_interrupts);
        let raw = LirInst::Raw("custom".into());
        let unknown = raw.effects();
        assert!(unknown.unknown);
        assert!(unknown.is_reg_opaque());
        assert_eq!(unknown.stack, StackEffect::Unknown);
        assert_eq!(unknown.flow, ControlFlow::Unknown);
        assert_eq!(unknown.memory[0].unwrap().kind, MemoryKind::ReadWrite);
    }

    #[test]
    fn bank_switches_and_block_steps_are_modeled_without_unknown() {
        let exx_inst = inst("exx");
        let exx = exx_inst.effects();
        assert!(!exx.unknown);
        assert_eq!(exx.bank_switch, BankSwitch::Gpr);
        assert!(exx.is_bank_switch());
        assert!(exx.is_reg_opaque());
        assert_eq!(exx.stack, StackEffect::Adjust(0));
        assert_eq!(exx.flow, ControlFlow::Next);

        let ex_af_inst = inst("ex af, af'");
        let ex_af = ex_af_inst.effects();
        assert!(!ex_af.unknown);
        assert_eq!(ex_af.bank_switch, BankSwitch::Af);
        assert!(ex_af.is_bank_switch());
        assert!(ex_af.is_reg_opaque());
        assert_eq!(ex_af.reads, RegSet::r8(Reg8::A));
        assert_eq!(ex_af.writes, RegSet::r8(Reg8::A));
        assert_eq!(ex_af.flags_read, FlagSet::ALL);
        assert_eq!(ex_af.flags_written, FlagSet::ALL);
        assert_eq!(ex_af.stack, StackEffect::Adjust(0));

        for text in ["ldi", "ldd"] {
            let block_inst = inst(text);
            let e = block_inst.effects();
            assert!(!e.unknown);
            assert!(!e.is_bank_switch());
            assert!(!e.is_reg_opaque());
            assert_eq!(
                e.reads,
                RegSet::r16(Reg16::BC) | RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::HL)
            );
            assert_eq!(e.writes, e.reads);
            assert_eq!(e.flags_written, FlagSet::H | FlagSet::PV | FlagSet::N);
            assert!(matches!(
                e.memory,
                [
                    Some(MemoryAccess {
                        address: MemoryAddress::Indirect {
                            base: Reg16::HL,
                            displacement: 0
                        },
                        size: MemorySize::Bytes(1),
                        kind: MemoryKind::Read
                    }),
                    Some(MemoryAccess {
                        address: MemoryAddress::Indirect {
                            base: Reg16::DE,
                            displacement: 0
                        },
                        size: MemorySize::Bytes(1),
                        kind: MemoryKind::Write
                    }),
                ]
            ));
        }
    }

    #[test]
    fn bank_axis_helpers_distinguish_exx_ex_af_raw_and_normal() {
        let exx_inst = inst("exx");
        let exx = exx_inst.effects();
        assert!(exx.is_bank_switch());
        assert!(exx.is_reg_opaque());
        assert!(!exx.is_truly_opaque());
        assert!(exx.preserves_af_axis());
        assert!(!exx.preserves_gpr_axis());
        assert!(exx.preserves_shared_regs());

        let ex_af_inst = inst("ex af, af'");
        let ex_af = ex_af_inst.effects();
        assert!(ex_af.is_bank_switch());
        assert!(ex_af.is_reg_opaque());
        assert!(!ex_af.is_truly_opaque());
        assert!(!ex_af.preserves_af_axis());
        assert!(ex_af.preserves_gpr_axis());
        assert!(ex_af.preserves_shared_regs());

        let raw_inst = LirInst::Raw("custom_op".into());
        let raw = raw_inst.effects();
        assert!(!raw.is_bank_switch());
        assert!(raw.is_reg_opaque());
        assert!(raw.is_truly_opaque());
        assert!(!raw.preserves_af_axis());
        assert!(!raw.preserves_gpr_axis());
        assert!(!raw.preserves_shared_regs());

        for text in ["ld a, b", "add ix, de", "ldi"] {
            let normal_inst = inst(text);
            let normal = normal_inst.effects();
            assert!(!normal.is_bank_switch(), "{text}");
            assert!(!normal.is_reg_opaque(), "{text}");
            assert!(!normal.is_truly_opaque(), "{text}");
            assert!(normal.preserves_af_axis(), "{text}");
            assert!(normal.preserves_gpr_axis(), "{text}");
            assert!(normal.preserves_shared_regs(), "{text}");
        }
    }
}
