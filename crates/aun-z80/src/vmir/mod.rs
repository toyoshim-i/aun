//! Structured virtual-register Machine-IR (`vmir`) for `aun-z80` (Phase 4.4.3).
//!
//! Decouples Z80 instruction selection from concrete *Uchiguri* RAM addresses and enables unified
//! register allocation across main (`A, B, C, D, E, H, L, BC, DE, HL, IX, IY`) and opt-in
//! alternate/shadow (`A', B', C', D', E', H', L', BC', DE', HL'`) banks with lazy mode switching.

pub(crate) mod cost;
mod flags;
pub mod isel;
pub mod liveness;
pub mod lower;
pub mod opt;
pub mod regalloc;
pub mod shadow_bank;
pub mod verify;

#[cfg(test)]
mod tests;

use crate::lir::{AluOp8, Cond, IndexReg, Reg8, Reg16, ShiftOp, SymExpr};
use crate::regalloc::RegMask;
use aun_ir::SlotId;
use std::collections::HashMap;

/// Virtual register identifier scoped to a [`VmirFunction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

/// Abstract stack/Uchiguri frame slot identifier resolved to a concrete RAM address only *after*
/// unified register allocation confirms which slots actually spilled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameSlotId(pub u32);

/// Basic block identifier scoped to a [`VmirFunction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VBlockId(pub u32);

/// Width of a virtual register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VRegWidth {
    W8,
    W16,
}

/// Hardware bank ownership of a Z80 physical register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegBank {
    /// Primary Z80 register bank (`AF`, `BC`, `DE`, `HL`).
    Main,
    /// Alternate/shadow Z80 register bank (`AF'`, `BC'`, `DE'`, `HL'`).
    Alt,
    /// Bank-independent index registers (`IX`, `IY`).
    Shared,
}

/// Physical 8-bit Z80 register across both main and alternate banks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PhysReg8 {
    A,
    B,
    C,
    D,
    E,
    H,
    L,
    AAlt,
    BAlt,
    CAlt,
    DAlt,
    EAlt,
    HAlt,
    LAlt,
}

impl PhysReg8 {
    pub const ALL_MAIN: [Self; 7] = [
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::H,
        Self::L,
    ];
    pub const ALL_MAIN_GPR: [Self; 6] = [Self::B, Self::C, Self::D, Self::E, Self::H, Self::L];
    pub const ALL_ALT_GPR: [Self; 6] = [
        Self::BAlt,
        Self::CAlt,
        Self::DAlt,
        Self::EAlt,
        Self::HAlt,
        Self::LAlt,
    ];

    pub const fn bank(self) -> RegBank {
        match self {
            Self::A | Self::B | Self::C | Self::D | Self::E | Self::H | Self::L => RegBank::Main,
            Self::AAlt
            | Self::BAlt
            | Self::CAlt
            | Self::DAlt
            | Self::EAlt
            | Self::HAlt
            | Self::LAlt => RegBank::Alt,
        }
    }

    pub const fn is_af_bank(self) -> bool {
        matches!(self, Self::A | Self::AAlt)
    }

    pub const fn is_gpr_bank(self) -> bool {
        !self.is_af_bank()
    }

    /// Underlying hardware register operand emitted into Z80 LIR once the matching bank is active.
    pub const fn base_lir(self) -> Reg8 {
        match self {
            Self::A | Self::AAlt => Reg8::A,
            Self::B | Self::BAlt => Reg8::B,
            Self::C | Self::CAlt => Reg8::C,
            Self::D | Self::DAlt => Reg8::D,
            Self::E | Self::EAlt => Reg8::E,
            Self::H | Self::HAlt => Reg8::H,
            Self::L | Self::LAlt => Reg8::L,
        }
    }

    pub const fn mask(self) -> RegMask {
        match self {
            Self::A => RegMask::A,
            Self::B => RegMask::B,
            Self::C => RegMask::C,
            Self::D => RegMask::D,
            Self::E => RegMask::E,
            Self::H => RegMask::H,
            Self::L => RegMask::L,
            Self::AAlt => RegMask::A_ALT,
            Self::BAlt => RegMask::B_ALT,
            Self::CAlt => RegMask::C_ALT,
            Self::DAlt => RegMask::D_ALT,
            Self::EAlt => RegMask::E_ALT,
            Self::HAlt => RegMask::H_ALT,
            Self::LAlt => RegMask::L_ALT,
        }
    }

    pub const fn parent_pair(self) -> Option<PhysReg16> {
        match self {
            Self::B | Self::C => Some(PhysReg16::BC),
            Self::D | Self::E => Some(PhysReg16::DE),
            Self::H | Self::L => Some(PhysReg16::HL),
            Self::BAlt | Self::CAlt => Some(PhysReg16::BCAlt),
            Self::DAlt | Self::EAlt => Some(PhysReg16::DEAlt),
            Self::HAlt | Self::LAlt => Some(PhysReg16::HLAlt),
            Self::A | Self::AAlt => None,
        }
    }
}

/// Physical 16-bit Z80 register pair across main, alternate, and shared index banks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PhysReg16 {
    BC,
    DE,
    HL,
    IX,
    IY,
    BCAlt,
    DEAlt,
    HLAlt,
}

impl PhysReg16 {
    pub const ALL_MAIN_GPR: [Self; 3] = [Self::BC, Self::DE, Self::HL];
    pub const ALL_INDEX: [Self; 2] = [Self::IX, Self::IY];
    pub const ALL_ALT_GPR: [Self; 3] = [Self::BCAlt, Self::DEAlt, Self::HLAlt];

    pub const fn bank(self) -> RegBank {
        match self {
            Self::BC | Self::DE | Self::HL => RegBank::Main,
            Self::BCAlt | Self::DEAlt | Self::HLAlt => RegBank::Alt,
            Self::IX | Self::IY => RegBank::Shared,
        }
    }

    pub const fn is_gpr_bank(self) -> bool {
        !matches!(self, Self::IX | Self::IY)
    }

    pub const fn base_lir(self) -> Reg16 {
        match self {
            Self::BC | Self::BCAlt => Reg16::BC,
            Self::DE | Self::DEAlt => Reg16::DE,
            Self::HL | Self::HLAlt => Reg16::HL,
            Self::IX => Reg16::IX,
            Self::IY => Reg16::IY,
        }
    }

    pub const fn index_reg(self) -> Option<IndexReg> {
        match self {
            Self::IX => Some(IndexReg::IX),
            Self::IY => Some(IndexReg::IY),
            _ => None,
        }
    }

    pub const fn halves(self) -> Option<(PhysReg8, PhysReg8)> {
        match self {
            Self::BC => Some((PhysReg8::B, PhysReg8::C)),
            Self::DE => Some((PhysReg8::D, PhysReg8::E)),
            Self::HL => Some((PhysReg8::H, PhysReg8::L)),
            Self::BCAlt => Some((PhysReg8::BAlt, PhysReg8::CAlt)),
            Self::DEAlt => Some((PhysReg8::DAlt, PhysReg8::EAlt)),
            Self::HLAlt => Some((PhysReg8::HAlt, PhysReg8::LAlt)),
            Self::IX | Self::IY => None,
        }
    }

    pub const fn mask(self) -> RegMask {
        match self {
            Self::BC => RegMask::BC,
            Self::DE => RegMask::DE,
            Self::HL => RegMask::HL,
            Self::IX => RegMask::IX,
            Self::IY => RegMask::IY,
            Self::BCAlt => RegMask::BC_ALT,
            Self::DEAlt => RegMask::DE_ALT,
            Self::HLAlt => RegMask::HL_ALT,
        }
    }
}

/// Concrete location assigned to a [`VReg`] by unified register allocation or ABI pinning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysLoc {
    Reg8(PhysReg8),
    Reg16(PhysReg16),
    Frame(FrameSlotId),
}

impl PhysLoc {
    pub const fn mask(self) -> RegMask {
        match self {
            Self::Reg8(r) => r.mask(),
            Self::Reg16(r) => r.mask(),
            Self::Frame(_) => RegMask::NONE,
        }
    }

    pub const fn width(self) -> Option<VRegWidth> {
        match self {
            Self::Reg8(_) => Some(VRegWidth::W8),
            Self::Reg16(_) => Some(VRegWidth::W16),
            Self::Frame(_) => None,
        }
    }

    pub const fn af_bank(self) -> Option<RegBank> {
        match self {
            Self::Reg8(r) if r.is_af_bank() => Some(r.bank()),
            _ => None,
        }
    }

    pub const fn gpr_bank(self) -> Option<RegBank> {
        match self {
            Self::Reg8(r) if r.is_gpr_bank() => Some(r.bank()),
            Self::Reg16(r) if r.is_gpr_bank() => Some(r.bank()),
            _ => None,
        }
    }
}

/// Register class constraint on a [`VReg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegClass {
    /// Any 8-bit register (`A`, `B`, `C`, `D`, `E`, `H`, `L`, plus enabled shadow regs).
    Any8,
    /// Accumulator (`A`, or `A'` when AF-bank switching is active).
    Acc8,
    /// `djnz` counter register (`B`, or `B'` when GPR-bank switching is active).
    B8,
    /// Any 8-bit GPR (`B`, `C`, `D`, `E`, `H`, `L`, plus enabled shadow GPRs).
    Gpr8,
    /// Pinned to a specific 8-bit physical register.
    Fixed8(PhysReg8),
    /// Any 16-bit register (`BC`, `DE`, `HL`, `IX`, `IY`, plus enabled shadow GPR pairs).
    Any16,
    /// Any 16-bit GPR pair (`BC`, `DE`, `HL`, plus enabled shadow GPR pairs).
    Gpr16,
    /// Non-`HL` 16-bit GPR pair (`BC`, `DE`, plus `BC'`, `DE'`): legal RHS for `add/adc/sbc` when `rhs != lhs`.
    BcDe16,
    /// 16-bit accumulator pair (`HL`, or `HL'` when GPR-bank switching is active).
    Hl16,
    /// Pointer register usable for indirect `(hl)` or `(ix+d)` / `(iy+d)` addressing.
    Ptr16,
    /// Index register (`IX`, `IY`).
    Index16,
    /// Pinned to a specific 16-bit physical register.
    Fixed16(PhysReg16),
}

impl RegClass {
    pub const fn width(self) -> VRegWidth {
        match self {
            Self::Any8 | Self::Acc8 | Self::B8 | Self::Gpr8 | Self::Fixed8(_) => VRegWidth::W8,
            Self::Any16
            | Self::Gpr16
            | Self::BcDe16
            | Self::Hl16
            | Self::Ptr16
            | Self::Index16
            | Self::Fixed16(_) => VRegWidth::W16,
        }
    }

    /// Checks whether `loc` satisfies this register class (ignoring spill slots).
    pub const fn accepts_reg(self, loc: PhysLoc) -> bool {
        match (self, loc) {
            (Self::Any8, PhysLoc::Reg8(_)) => true,
            (Self::Acc8, PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt)) => true,
            (Self::B8, PhysLoc::Reg8(PhysReg8::B | PhysReg8::BAlt)) => true,
            (Self::Gpr8, PhysLoc::Reg8(r)) => r.is_gpr_bank(),
            (Self::Fixed8(want), PhysLoc::Reg8(got)) => want as u8 == got as u8,
            (Self::Any16, PhysLoc::Reg16(_)) => true,
            (Self::Gpr16, PhysLoc::Reg16(r)) => r.is_gpr_bank(),
            (
                Self::BcDe16,
                PhysLoc::Reg16(PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt),
            ) => true,
            (Self::Hl16, PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => true,
            (
                Self::Ptr16,
                PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt | PhysReg16::IX | PhysReg16::IY),
            ) => true,
            (Self::Index16, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => true,
            (Self::Fixed16(want), PhysLoc::Reg16(got)) => want as u8 == got as u8,
            _ => false,
        }
    }

    /// Computes the tightest [`RegClass`] accepted by both `self` and `other`, or `None` if disjoint.
    pub const fn intersect(self, other: Self) -> Option<Self> {
        use RegClass::*;
        match (self, other) {
            (Fixed8(x), Fixed8(y)) => {
                if x as u8 == y as u8 {
                    Some(Fixed8(x))
                } else {
                    None
                }
            }
            (Fixed16(x), Fixed16(y)) => {
                if x as u8 == y as u8 {
                    Some(Fixed16(x))
                } else {
                    None
                }
            }
            (Fixed8(r), c) | (c, Fixed8(r)) => {
                if c.accepts_reg(PhysLoc::Reg8(r)) {
                    Some(Fixed8(r))
                } else {
                    None
                }
            }
            (Fixed16(r), c) | (c, Fixed16(r)) => {
                if c.accepts_reg(PhysLoc::Reg16(r)) {
                    Some(Fixed16(r))
                } else {
                    None
                }
            }
            // 8-bit classes
            (Any8, c) | (c, Any8) if matches!(c.width(), VRegWidth::W8) => Some(c),
            (Acc8, Acc8) => Some(Acc8),
            (B8, B8) => Some(B8),
            (Gpr8, Gpr8) => Some(Gpr8),
            (B8, Gpr8) | (Gpr8, B8) => Some(B8),
            // 16-bit classes
            (Any16, c) | (c, Any16) if matches!(c.width(), VRegWidth::W16) => Some(c),
            (Gpr16, Gpr16) => Some(Gpr16),
            (BcDe16, BcDe16) => Some(BcDe16),
            (Gpr16, BcDe16) | (BcDe16, Gpr16) => Some(BcDe16),
            (Hl16, Hl16) => Some(Hl16),
            (Ptr16, Ptr16) => Some(Ptr16),
            (Index16, Index16) => Some(Index16),
            (Gpr16, Hl16 | Ptr16) | (Hl16 | Ptr16, Gpr16) => Some(Hl16),
            (Hl16, Ptr16) | (Ptr16, Hl16) => Some(Hl16),
            (Ptr16, Index16) | (Index16, Ptr16) => Some(Index16),
            _ => None,
        }
    }

    /// Constraint tightness rank (lower = tighter = colored earlier).
    pub const fn priority_tier(self) -> u8 {
        match self {
            Self::Fixed8(_) | Self::Fixed16(_) => 0,
            Self::Acc8 | Self::B8 | Self::Hl16 | Self::Index16 => 1,
            Self::Ptr16 | Self::BcDe16 => 2,
            Self::Gpr16 | Self::Any16 => 3,
            Self::Gpr8 => 4,
            Self::Any8 => 5,
        }
    }
}

/// Metadata for a virtual register in [`VmirFunction`].
#[derive(Debug, Clone)]
pub struct VRegInfo {
    pub width: VRegWidth,
    pub class: RegClass,
    /// Optional preferred physical location (e.g. ABI entry/return or copy-coalesce hint).
    pub hint: Option<PhysLoc>,
    /// Optional backing abstract frame slot if this vreg mirrors a local variable.
    pub home_slot: Option<FrameSlotId>,
    /// `true` for tiny spill-reload/store/ABI temporaries that must never be re-spilled.
    pub unspillable: bool,
}

/// Kind of abstract frame slot before *Uchiguri* concrete RAM assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameSlotKind {
    /// Backed by a MIR local variable slot (e.g. aggregate, escaped, or spilled local).
    Local(SlotId),
    /// Created by the register allocator when spilling a virtual register.
    Spill,
    /// Temporary scratch slot required by multi-byte lowering.
    Scratch,
}

/// Abstract frame slot metadata in [`VmirFunction`].
#[derive(Debug, Clone)]
pub struct FrameSlotInfo {
    pub id: FrameSlotId,
    pub size: u16,
    pub kind: FrameSlotKind,
    pub name: String,
    /// `true` if the slot's address is taken (`FrameAddr`), pinning it in RAM even without spills.
    pub addr_taken: bool,
}

/// 8-bit RHS operand in VMIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VOp8 {
    VReg(VReg),
    Imm(u8),
    /// Indirect 8-bit memory operand (`(hl)` when `disp == 0`, or `(ix+disp)` / `(iy+disp)`).
    Ind {
        base: VReg,
        disp: i8,
    },
    /// Low byte of a RAM global's address, known once Uchiguri has placed it. `max` is the
    /// largest index added to it, so emission can tell whether the sum stays inside one page.
    GlobalLo {
        gid: u32,
        off: i16,
        max: u8,
    },
    /// High byte matching [`VOp8::GlobalLo`].
    GlobalHi {
        gid: u32,
        off: i16,
        max: u8,
    },
}

impl VOp8 {
    /// `true` for an operand encoded as an 8-bit immediate.
    pub const fn is_imm(self) -> bool {
        matches!(
            self,
            Self::Imm(_) | Self::GlobalLo { .. } | Self::GlobalHi { .. }
        )
    }
}

/// Operation of a [`VmirInst::RmwInd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemRmw {
    Set(u8),
    Res(u8),
    Inc,
    Dec,
}

impl MemRmw {
    /// `inc`/`dec` set S and Z like their register forms; `set`/`res` leave flags alone.
    pub(crate) fn writes_flags(self) -> bool {
        matches!(self, Self::Inc | Self::Dec)
    }

    /// The operation of an 8-bit register instruction, with its destination and source.
    pub(crate) fn of_inst(inst: &VmirInst) -> Option<(Self, VReg, VReg)> {
        match *inst {
            VmirInst::Set { bit, dst, src } => Some((Self::Set(bit), dst, src)),
            VmirInst::Res { bit, dst, src } => Some((Self::Res(bit), dst, src)),
            VmirInst::Inc8 { dst, src } => Some((Self::Inc, dst, src)),
            VmirInst::Dec8 { dst, src } => Some((Self::Dec, dst, src)),
            _ => None,
        }
    }
}

/// Structured virtual-register Z80 machine instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmirInst {
    Mov8 {
        dst: VReg,
        src: VReg,
    },
    Mov16 {
        dst: VReg,
        src: VReg,
    },
    Const8 {
        dst: VReg,
        val: u8,
    },
    /// High byte of an address (`ld r, >sym`).
    ConstHi8 {
        dst: VReg,
        addr: SymExpr,
    },
    Const16 {
        dst: VReg,
        val: SymExpr,
    },
    /// Materialize the concrete RAM address of an abstract frame slot + byte offset.
    FrameAddr {
        dst: VReg,
        slot: FrameSlotId,
        offset: i16,
    },
    LoadFrame8 {
        dst: VReg,
        slot: FrameSlotId,
        offset: i16,
    },
    StoreFrame8 {
        slot: FrameSlotId,
        offset: i16,
        src: VReg,
    },
    LoadFrame16 {
        dst: VReg,
        slot: FrameSlotId,
        offset: i16,
    },
    StoreFrame16 {
        slot: FrameSlotId,
        offset: i16,
        src: VReg,
    },
    LoadMem8 {
        dst: VReg,
        addr: SymExpr,
    },
    StoreMem8 {
        addr: SymExpr,
        src: VReg,
    },
    LoadMem16 {
        dst: VReg,
        addr: SymExpr,
    },
    StoreMem16 {
        addr: SymExpr,
        src: VReg,
    },
    LoadInd8 {
        dst: VReg,
        base: VReg,
        disp: i8,
    },
    StoreInd8 {
        base: VReg,
        disp: i8,
        src: VOp8,
    },
    LoadInd16 {
        dst: VReg,
        base: VReg,
        disp: i8,
    },
    StoreInd16 {
        base: VReg,
        disp: i8,
        src: VReg,
    },
    /// 8-bit accumulator ALU op (`lhs` in `A`/`A'`; `dst` in `A`/`A'` except `Cp` where `dst == None`).
    Alu8 {
        op: AluOp8,
        dst: Option<VReg>,
        lhs: VReg,
        rhs: VOp8,
    },
    Inc8 {
        dst: VReg,
        src: VReg,
    },
    Dec8 {
        dst: VReg,
        src: VReg,
    },
    Inc16 {
        dst: VReg,
        src: VReg,
    },
    Dec16 {
        dst: VReg,
        src: VReg,
    },
    Add16 {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    AdcHl {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    SbcHl {
        dst: VReg,
        lhs: VReg,
        rhs: VReg,
    },
    Shift8 {
        op: ShiftOp,
        dst: VReg,
        src: VReg,
    },
    Bit {
        bit: u8,
        target: VOp8,
    },
    Set {
        bit: u8,
        dst: VReg,
        src: VReg,
    },
    Res {
        bit: u8,
        dst: VReg,
        src: VReg,
    },
    /// In-memory update (`set/res bit, (hl)`, `inc/dec (hl)` when `disp == 0`, or the same on
    /// `(ix+disp)` / `(iy+disp)`).
    RmwInd {
        op: MemRmw,
        base: VReg,
        disp: i8,
    },
    Neg {
        dst: VReg,
        src: VReg,
    },
    Cpl {
        dst: VReg,
        src: VReg,
    },
    Rlca {
        dst: VReg,
        src: VReg,
    },
    Rrca {
        dst: VReg,
        src: VReg,
    },
    Rla {
        dst: VReg,
        src: VReg,
    },
    Rra {
        dst: VReg,
        src: VReg,
    },
    /// Split a 16-bit GPR pair into its `(hi, lo)` 8-bit halves.
    PairSplit {
        hi: VReg,
        lo: VReg,
        src: VReg,
    },
    /// Compose `(hi, lo)` 8-bit registers into a 16-bit GPR pair.
    PairJoin {
        dst: VReg,
        hi: VReg,
        lo: VReg,
    },
    Call {
        target: String,
        args: Vec<(VReg, PhysLoc)>,
        rets: Vec<(VReg, PhysLoc)>,
        clobbers: RegMask,
        caller_save: RegMask,
    },
    CallInd {
        target: VReg,
        helper: String,
        args: Vec<(VReg, PhysLoc)>,
        rets: Vec<(VReg, PhysLoc)>,
        clobbers: RegMask,
    },
    /// Keep `A` on the stack (`push af`) until the matching `RestoreAcc`.
    /// Unlike PushByte8, this is not a stack argument.
    SaveAcc(VReg),
    /// Reload `A`; the flags it overwrites must be dead.
    RestoreAcc(VReg),
    Push16(VReg),
    /// Keep a 16-bit register on the stack until the matching `RestoreWord`.
    /// Unlike Push16, this is not a stack argument.
    SaveWord(VReg),
    RestoreWord(VReg),
    /// Keep the register pair holding an 8-bit value on the stack until the matching
    /// `RestoreByte` of the same vreg. Any value in the other half must stay unchanged.
    SaveByte(VReg),
    RestoreByte(VReg),
    /// Push a 1-byte stack argument (`push af; inc sp`, `src` in `Acc8`).
    PushByte8(VReg),
    Pop16(VReg),
    /// Save `AF` (or `AF'` when `RegBank::Alt`) onto the hardware stack.
    PushAf(RegBank),
    /// Restore `AF` (or `AF'` when `RegBank::Alt`) from the hardware stack.
    PopAf(RegBank),
    /// Clears Z80 carry flag (`and a`) in the active AF bank without modifying any register value.
    ClearCarry,
    ExAf,
    Exx,
    ExDeHl,
    Ldi,
    Ldir,
    Di,
    Ei,
    Nop,
    PortIn {
        port: u8,
        dst: VReg,
    },
    PortOut {
        port: u8,
        src: VReg,
    },
    /// Dynamic port read (`in a, (c)`): reads port in `C`/`C'` into `A`/`A'`.
    PortInReg {
        port: VReg,
        dst: VReg,
    },
    /// Dynamic port write (`out (c), a`): writes `A`/`A'` to port in `C`/`C'`.
    PortOutReg {
        port: VReg,
        src: VReg,
    },
    /// Volatile memory/I/O region begin marker (mirrors `LirRegion::VolatileBegin`).
    VolatileBegin,
    /// Volatile memory/I/O region end marker (mirrors `LirRegion::VolatileEnd`).
    VolatileEnd,
    InlineAsm {
        template: String,
        uses: Vec<(VReg, PhysLoc)>,
        defs: Vec<(VReg, PhysLoc)>,
        clobbers: RegMask,
    },
}

impl VmirInst {
    /// Visits every [`VReg`] read by this instruction.
    pub fn for_each_use(&self, mut f: impl FnMut(VReg)) {
        match self {
            Self::Mov8 { src, .. }
            | Self::Mov16 { src, .. }
            | Self::StoreFrame8 { src, .. }
            | Self::StoreFrame16 { src, .. }
            | Self::StoreMem8 { src, .. }
            | Self::StoreMem16 { src, .. }
            | Self::Inc8 { src, .. }
            | Self::Dec8 { src, .. }
            | Self::Inc16 { src, .. }
            | Self::Dec16 { src, .. }
            | Self::Shift8 { src, .. }
            | Self::Set { src, .. }
            | Self::Res { src, .. }
            | Self::Neg { src, .. }
            | Self::Cpl { src, .. }
            | Self::Rlca { src, .. }
            | Self::Rrca { src, .. }
            | Self::Rla { src, .. }
            | Self::Rra { src, .. }
            | Self::PairSplit { src, .. }
            | Self::SaveAcc(src)
            | Self::Push16(src)
            | Self::SaveWord(src)
            | Self::SaveByte(src)
            | Self::PushByte8(src)
            | Self::PortOut { src, .. } => f(*src),
            Self::PortInReg { port, .. } => f(*port),
            Self::PortOutReg { port, src } => {
                f(*port);
                f(*src);
            }
            Self::LoadInd8 { base, .. }
            | Self::LoadInd16 { base, .. }
            | Self::RmwInd { base, .. } => f(*base),
            Self::StoreInd8 { base, src, .. } => {
                f(*base);
                match *src {
                    VOp8::VReg(v) => f(v),
                    VOp8::Ind { base: ib, .. } => f(ib),
                    VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
                }
            }
            Self::StoreInd16 { base, src, .. } => {
                f(*base);
                f(*src);
            }
            Self::Alu8 { lhs, rhs, .. } => {
                f(*lhs);
                match *rhs {
                    VOp8::VReg(v) => f(v),
                    VOp8::Ind { base: ib, .. } => f(ib),
                    VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
                }
            }
            Self::Add16 { lhs, rhs, .. }
            | Self::AdcHl { lhs, rhs, .. }
            | Self::SbcHl { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Self::Bit { target, .. } => match *target {
                VOp8::VReg(v) => f(v),
                VOp8::Ind { base: ib, .. } => f(ib),
                VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
            },
            Self::PairJoin { hi, lo, .. } => {
                f(*hi);
                f(*lo);
            }
            Self::Call { args, .. } => {
                for &(v, _) in args {
                    f(v);
                }
            }
            Self::CallInd { target, args, .. } => {
                f(*target);
                for &(v, _) in args {
                    f(v);
                }
            }
            Self::InlineAsm { uses, .. } => {
                for &(v, _) in uses {
                    f(v);
                }
            }
            Self::Const8 { .. }
            | Self::ConstHi8 { .. }
            | Self::Const16 { .. }
            | Self::FrameAddr { .. }
            | Self::LoadFrame8 { .. }
            | Self::LoadFrame16 { .. }
            | Self::LoadMem8 { .. }
            | Self::LoadMem16 { .. }
            | Self::RestoreAcc(_)
            | Self::Pop16(_)
            | Self::RestoreWord(_)
            | Self::RestoreByte(_)
            | Self::PushAf(_)
            | Self::PopAf(_)
            | Self::ClearCarry
            | Self::ExAf
            | Self::Exx
            | Self::ExDeHl
            | Self::Ldi
            | Self::Ldir
            | Self::Di
            | Self::Ei
            | Self::Nop
            | Self::PortIn { .. }
            | Self::VolatileBegin
            | Self::VolatileEnd => {}
        }
    }

    /// Visits every [`VReg`] written by this instruction.
    pub fn for_each_def(&self, mut f: impl FnMut(VReg)) {
        match self {
            Self::Mov8 { dst, .. }
            | Self::Mov16 { dst, .. }
            | Self::Const8 { dst, .. }
            | Self::ConstHi8 { dst, .. }
            | Self::Const16 { dst, .. }
            | Self::FrameAddr { dst, .. }
            | Self::LoadFrame8 { dst, .. }
            | Self::LoadFrame16 { dst, .. }
            | Self::LoadMem8 { dst, .. }
            | Self::LoadMem16 { dst, .. }
            | Self::LoadInd8 { dst, .. }
            | Self::LoadInd16 { dst, .. }
            | Self::Inc8 { dst, .. }
            | Self::Dec8 { dst, .. }
            | Self::Inc16 { dst, .. }
            | Self::Dec16 { dst, .. }
            | Self::Add16 { dst, .. }
            | Self::AdcHl { dst, .. }
            | Self::SbcHl { dst, .. }
            | Self::Shift8 { dst, .. }
            | Self::Set { dst, .. }
            | Self::Res { dst, .. }
            | Self::Neg { dst, .. }
            | Self::Cpl { dst, .. }
            | Self::Rlca { dst, .. }
            | Self::Rrca { dst, .. }
            | Self::Rla { dst, .. }
            | Self::Rra { dst, .. }
            | Self::PairJoin { dst, .. }
            | Self::RestoreAcc(dst)
            | Self::Pop16(dst)
            | Self::RestoreWord(dst)
            | Self::RestoreByte(dst)
            | Self::PortIn { dst, .. }
            | Self::PortInReg { dst, .. } => f(*dst),
            Self::Alu8 { dst: Some(d), .. } => f(*d),
            Self::PairSplit { hi, lo, .. } => {
                f(*hi);
                f(*lo);
            }
            Self::Call { rets, .. } | Self::CallInd { rets, .. } => {
                for &(v, _) in rets {
                    f(v);
                }
            }
            Self::InlineAsm { defs, .. } => {
                for &(v, _) in defs {
                    f(v);
                }
            }
            Self::Alu8 { dst: None, .. }
            | Self::StoreFrame8 { .. }
            | Self::StoreFrame16 { .. }
            | Self::StoreMem8 { .. }
            | Self::StoreMem16 { .. }
            | Self::StoreInd8 { .. }
            | Self::StoreInd16 { .. }
            | Self::Bit { .. }
            | Self::RmwInd { .. }
            | Self::SaveAcc(_)
            | Self::Push16(_)
            | Self::SaveWord(_)
            | Self::SaveByte(_)
            | Self::PushByte8(_)
            | Self::PushAf(_)
            | Self::PopAf(_)
            | Self::ClearCarry
            | Self::ExAf
            | Self::Exx
            | Self::ExDeHl
            | Self::Ldi
            | Self::Ldir
            | Self::Di
            | Self::Ei
            | Self::Nop
            | Self::PortOut { .. }
            | Self::PortOutReg { .. }
            | Self::VolatileBegin
            | Self::VolatileEnd => {}
        }
    }

    /// Visits `(dst, src)` pairs that represent two-address in-place Z80 updates where `dst` and
    /// `src` should ideally share the same physical register.
    pub fn for_each_tied_pair(&self, mut f: impl FnMut(VReg, VReg)) {
        match self {
            Self::Alu8 {
                dst: Some(d), lhs, ..
            }
            | Self::Add16 { dst: d, lhs, .. }
            | Self::AdcHl { dst: d, lhs, .. }
            | Self::SbcHl { dst: d, lhs, .. } => f(*d, *lhs),
            Self::Inc8 { dst, src }
            | Self::Dec8 { dst, src }
            | Self::Inc16 { dst, src }
            | Self::Dec16 { dst, src }
            | Self::Shift8 { dst, src, .. }
            | Self::Set { dst, src, .. }
            | Self::Res { dst, src, .. }
            | Self::Neg { dst, src }
            | Self::Cpl { dst, src }
            | Self::Rlca { dst, src }
            | Self::Rrca { dst, src }
            | Self::Rla { dst, src }
            | Self::Rra { dst, src } => f(*dst, *src),
            _ => {}
        }
    }

    /// Returns any abstract [`FrameSlotId`] referenced directly by this instruction.
    pub fn referenced_frame_slot(&self) -> Option<FrameSlotId> {
        match self {
            Self::FrameAddr { slot, .. }
            | Self::LoadFrame8 { slot, .. }
            | Self::StoreFrame8 { slot, .. }
            | Self::LoadFrame16 { slot, .. }
            | Self::StoreFrame16 { slot, .. } => Some(*slot),
            _ => None,
        }
    }

    /// Extra physical register clobbers not already implied by explicit defs (e.g. calls, `ldir`).
    pub fn extra_clobbers(&self) -> RegMask {
        match self {
            Self::Call { clobbers, .. }
            | Self::CallInd { clobbers, .. }
            | Self::InlineAsm { clobbers, .. } => *clobbers,
            Self::Ldi | Self::Ldir => RegMask::BC.union(RegMask::DE).union(RegMask::HL),
            Self::ExDeHl => RegMask::DE.union(RegMask::HL),
            Self::PopAf(RegBank::Main) => RegMask::A,
            Self::PopAf(RegBank::Alt) => RegMask::A_ALT,
            _ => RegMask::NONE,
        }
    }

    /// `true` when this instruction requires both `AF` and GPR banks to be in `Main` before execution.
    pub fn requires_main_bank(&self) -> bool {
        matches!(
            self,
            Self::Call { .. }
                | Self::CallInd { .. }
                | Self::InlineAsm { .. }
                | Self::Ldi
                | Self::Ldir
        )
    }
}

/// Adds `d` to a symbolic constant.
pub(crate) fn offset_sym(val: &SymExpr, d: i16) -> SymExpr {
    match val {
        SymExpr::Addr(a) => SymExpr::Addr(a.wrapping_add_signed(d)),
        SymExpr::Sym(s) if d == 0 => SymExpr::Sym(s.clone()),
        SymExpr::Sym(s) => SymExpr::SymOffset(s.clone(), d),
        SymExpr::SymOffset(s, off) if off.wrapping_add(d) == 0 => SymExpr::Sym(s.clone()),
        SymExpr::SymOffset(s, off) => SymExpr::SymOffset(s.clone(), off.wrapping_add(d)),
    }
}

/// Control-flow terminator of a [`VmirBlock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmirTerm {
    Jump(VBlockId),
    CondJump {
        cond: Cond,
        then_bb: VBlockId,
        else_bb: VBlockId,
    },
    /// Z80 `djnz`: decrements `counter_in` (in `B`/`B'`) into `counter_out` and branches to `target` if non-zero.
    Djnz {
        counter_in: VReg,
        counter_out: VReg,
        target: VBlockId,
        fallthrough: VBlockId,
    },
    Ret {
        cond: Option<Cond>,
        vals: Vec<(VReg, PhysLoc)>,
    },
    Reti,
    JpInd(VReg),
    Unreachable,
}

impl VmirTerm {
    pub fn for_each_succ(&self, mut f: impl FnMut(VBlockId)) {
        match self {
            Self::Jump(t) => f(*t),
            Self::CondJump {
                then_bb, else_bb, ..
            } => {
                f(*then_bb);
                f(*else_bb);
            }
            Self::Djnz {
                target,
                fallthrough,
                ..
            } => {
                f(*target);
                f(*fallthrough);
            }
            Self::Ret { .. } | Self::Reti | Self::JpInd(_) | Self::Unreachable => {}
        }
    }

    pub fn for_each_use(&self, mut f: impl FnMut(VReg)) {
        match self {
            Self::Djnz { counter_in, .. } => f(*counter_in),
            Self::Ret { vals, .. } => {
                for &(v, _) in vals {
                    f(v);
                }
            }
            Self::JpInd(v) => f(*v),
            Self::Jump(_) | Self::CondJump { .. } | Self::Reti | Self::Unreachable => {}
        }
    }

    pub fn for_each_def(&self, mut f: impl FnMut(VReg)) {
        if let Self::Djnz { counter_out, .. } = self {
            f(*counter_out);
        }
    }
}

/// Single basic block inside a [`VmirFunction`].
#[derive(Debug, Clone, PartialEq)]
pub struct VmirBlock {
    pub id: VBlockId,
    /// Optional explicit assembly label (defaults to `{sym}_bb{id}`).
    pub label: Option<String>,
    pub insts: Vec<VmirInst>,
    pub term: VmirTerm,
}

/// Metadata for emitting a dual-entry `{sym}:` -> `{sym}__ix:` wrapper around a VMIR
/// static-array `IX`-hoisted body (mirrors legacy `codegen/func/mod.rs`).
#[derive(Debug, Clone)]
pub struct VmirIxFastEntry {
    pub idx_slot: SlotId,
    pub global: u32,
    pub base_offset: u16,
    pub elem_size: u16,
    pub len: u32,
    pub hoist_param_dead_in_body: bool,
    pub save_ix: bool,
    pub uses_reg_param1: bool,
    pub uses_reg_param2: bool,
    pub extra_uses_b: bool,
    pub extra_uses_d: bool,
}

/// Metadata for emitting a callee-cleanup `in stack` (`fixed_abi_stack_params`) prologue
/// before `bb0` (unpacking incoming register params and popping stack args into Uchiguri slots).
#[derive(Debug, Clone, Copy)]
pub struct VmirFixedStackPrologue {
    pub spill_p0: bool,
    pub spill_p1: bool,
}

/// Where the second arm of an `if` with two arms goes. Inline it costs a jump over it; out of
/// line it costs a jump back, and may push the branch out of `jr` range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArmLayout {
    /// Inline when it is a single block.
    #[default]
    SingleBlockInline,
    /// Inline whatever its size.
    Inline,
    OutOfLine,
}

/// Structured Z80 virtual-register function ready for unified register allocation,
/// shadow-bank mode switching, post-regalloc Uchiguri frame binding, and LIR lowering.
#[derive(Debug, Clone)]
pub struct VmirFunction {
    pub func_id: u32,
    pub name: String,
    pub sym: String,
    pub blocks: Vec<VmirBlock>,
    /// Preferred successor IDs survive condition inversion and block reordering.
    pub hot_successors: HashMap<VBlockId, VBlockId>,
    pub arm_layout: ArmLayout,
    pub vregs: Vec<VRegInfo>,
    pub frame_slots: Vec<FrameSlotInfo>,
    pub entry_params: Vec<(VReg, PhysLoc)>,
    /// Populated by the unified register allocator (`4.4.3b`/`4.4.3c`).
    pub allocated: HashMap<VReg, PhysLoc>,
    /// Full 16-bit physical clobber mask computed from actual allocation + callee clobbers.
    pub clobber_mask: RegMask,
    /// Additional clobbers imposed by function-level prologues (e.g. `in stack` `BC`/`HL`/`A`).
    pub extra_clobbers: RegMask,
    /// `true` once lazy bank-switching (`ExAf`/`Exx`) has been inserted (`4.4.3c`).
    pub bank_switched: bool,
    /// When `true`, emit callee-saved `push ix` at function entry and `pop ix` before every `ret`.
    pub save_ix: bool,
    /// When `true`, emit callee-saved `push iy` at function entry and `pop iy` before every `ret`.
    pub save_iy: bool,
    /// `true` for `#[interrupt]` handlers whose prologue/epilogue are managed by `IsrFramePlan`.
    pub is_isr: bool,
    /// `true` when optimizing this function for ROM size without a cycle budget (`OptGoal::Size`).
    pub size_mode: bool,
    /// Optional `in stack` callee-cleanup prologue emitted before `bb0`.
    pub fixed_stack_prologue: Option<VmirFixedStackPrologue>,
    /// Optional dual-entry `{sym}:` -> `{sym}__ix:` wrapper emitted before `bb0`.
    pub ix_fast_entry: Option<VmirIxFastEntry>,
}

impl VmirFunction {
    pub fn new(func_id: u32, name: impl Into<String>, sym: impl Into<String>) -> Self {
        Self {
            func_id,
            name: name.into(),
            sym: sym.into(),
            blocks: Vec::new(),
            hot_successors: HashMap::new(),
            arm_layout: ArmLayout::default(),
            vregs: Vec::new(),
            frame_slots: Vec::new(),
            entry_params: Vec::new(),
            allocated: HashMap::new(),
            clobber_mask: RegMask::NONE,
            extra_clobbers: RegMask::NONE,
            bank_switched: false,
            save_ix: false,
            save_iy: false,
            is_isr: false,
            size_mode: false,
            fixed_stack_prologue: None,
            ix_fast_entry: None,
        }
    }

    pub fn new_vreg(&mut self, class: RegClass) -> VReg {
        let id = VReg(self.vregs.len() as u32);
        self.vregs.push(VRegInfo {
            width: class.width(),
            class,
            hint: None,
            home_slot: None,
            unspillable: false,
        });
        id
    }

    pub fn new_unspillable_vreg(&mut self, class: RegClass) -> VReg {
        let id = VReg(self.vregs.len() as u32);
        self.vregs.push(VRegInfo {
            width: class.width(),
            class,
            hint: None,
            home_slot: None,
            unspillable: true,
        });
        id
    }

    pub fn new_vreg_with_hint(&mut self, class: RegClass, hint: PhysLoc) -> VReg {
        let id = VReg(self.vregs.len() as u32);
        self.vregs.push(VRegInfo {
            width: class.width(),
            class,
            hint: Some(hint),
            home_slot: None,
            unspillable: false,
        });
        id
    }

    pub fn new_frame_slot(
        &mut self,
        size: u16,
        kind: FrameSlotKind,
        name: impl Into<String>,
        addr_taken: bool,
    ) -> FrameSlotId {
        let id = FrameSlotId(self.frame_slots.len() as u32);
        self.frame_slots.push(FrameSlotInfo {
            id,
            size,
            kind,
            name: name.into(),
            addr_taken,
        });
        id
    }

    pub fn block_label(&self, bid: VBlockId) -> String {
        if let Some(bb) = self.blocks.iter().find(|b| b.id == bid)
            && let Some(ref lbl) = bb.label
        {
            return lbl.clone();
        }
        format!("{}_bb{}", self.sym, bid.0)
    }

    /// Returns the sorted list of abstract [`FrameSlotId`]s still referenced after allocation
    /// (including any `addr_taken` slots and any spilled `VReg` frame assignments), so *Uchiguri*
    /// allocates concrete RAM strictly for slots that actually need RAM.
    pub fn live_frame_slots(&self) -> Vec<FrameSlotId> {
        let mut live = std::collections::BTreeSet::new();
        for slot in &self.frame_slots {
            if slot.addr_taken {
                live.insert(slot.id);
            }
        }
        for bb in &self.blocks {
            for inst in &bb.insts {
                if let Some(sid) = inst.referenced_frame_slot() {
                    live.insert(sid);
                }
            }
        }
        for &loc in self.allocated.values() {
            if let PhysLoc::Frame(sid) = loc {
                live.insert(sid);
            }
        }
        live.into_iter().collect()
    }

    /// Computes the exact 16-bit physical register clobber mask of this allocated function
    /// (covering both main and alternate/shadow registers).
    pub fn compute_allocated_clobbers(&self) -> RegMask {
        let mut mask = self.extra_clobbers;
        for bb in &self.blocks {
            for inst in &bb.insts {
                mask = mask.union(inst.extra_clobbers());
                // Entering Alt AF (`ExAf`) or flag-only `Alu8 { dst: None, lhs: A', .. }` clobbers
                // `AF'` (`A_ALT`) so WPO-IPRA and ISR save analysis always account for it.
                if matches!(inst, VmirInst::ExAf) {
                    mask = mask.union(RegMask::A_ALT);
                } else if let VmirInst::Alu8 { dst: None, lhs, .. } = inst
                    && self.allocated.get(lhs) == Some(&PhysLoc::Reg8(PhysReg8::AAlt))
                {
                    mask = mask.union(RegMask::A_ALT);
                }
                inst.for_each_def(|v| {
                    if let Some(&loc) = self.allocated.get(&v) {
                        mask = mask.union(loc.mask());
                    }
                });
            }
            bb.term.for_each_def(|v| {
                if let Some(&loc) = self.allocated.get(&v) {
                    mask = mask.union(loc.mask());
                }
            });
        }
        mask
    }

    /// Returns `true` when an allocated vreg of this function is defined in `mask`, ignoring
    /// registers clobbered only inside calls or inline asm.
    pub fn assigns_reg(&self, mask: RegMask) -> bool {
        let mut hit = false;
        let mut def = |v: VReg| {
            hit |= self
                .allocated
                .get(&v)
                .is_some_and(|loc| loc.mask().intersects(mask));
        };
        for bb in &self.blocks {
            for inst in &bb.insts {
                inst.for_each_def(&mut def);
            }
            bb.term.for_each_def(&mut def);
        }
        hit
    }

    /// Rewrites abstract global symbol placeholders (`__aun_vmir_g{gid}`) into concrete RAM/ROM
    /// [`SymExpr`]s once *Uchiguri* has assigned final addresses.
    pub fn resolve_global_syms(&mut self, mut resolve: impl FnMut(u32, i16) -> SymExpr) {
        let mut rewrite_sym = |expr: &mut SymExpr| {
            let parsed = match expr {
                SymExpr::Sym(s) => s
                    .strip_prefix("__aun_vmir_g")
                    .and_then(|n| n.parse::<u32>().ok())
                    .map(|gid| (gid, 0i16)),
                SymExpr::SymOffset(s, off) => s
                    .strip_prefix("__aun_vmir_g")
                    .and_then(|n| n.parse::<u32>().ok())
                    .map(|gid| (gid, *off)),
                SymExpr::Addr(_) => None,
            };
            if let Some((gid, off)) = parsed {
                *expr = resolve(gid, off);
            }
        };
        for bb in &mut self.blocks {
            for inst in &mut bb.insts {
                match inst {
                    VmirInst::Const16 { val, .. } => rewrite_sym(val),
                    VmirInst::LoadMem8 { addr, .. }
                    | VmirInst::StoreMem8 { addr, .. }
                    | VmirInst::LoadMem16 { addr, .. }
                    | VmirInst::StoreMem16 { addr, .. } => rewrite_sym(addr),
                    _ => {}
                }
            }
        }
    }

    /// Replaces [`VOp8::GlobalLo`]/[`VOp8::GlobalHi`] with the placed address. When the indexed
    /// object does not cross a page, the carry into the high byte is known to be zero and
    /// `adc a, hi; sub l` becomes a constant.
    pub fn resolve_global_bytes(&mut self, mut addr_of: impl FnMut(u32) -> u16) {
        const MAX_SUB_DIST: usize = 6;
        for bb in &mut self.blocks {
            let mut dead: Vec<usize> = Vec::new();
            for ii in 0..bb.insts.len() {
                let VmirInst::Alu8 { rhs, dst, .. } = &mut bb.insts[ii] else {
                    continue;
                };
                match *rhs {
                    VOp8::GlobalLo { gid, off, .. } => {
                        *rhs = VOp8::Imm(addr_of(gid).wrapping_add_signed(off) as u8);
                    }
                    VOp8::GlobalHi { gid, off, max } => {
                        let [hi, lo] = addr_of(gid).wrapping_add_signed(off).to_be_bytes();
                        *rhs = VOp8::Imm(hi);
                        let sum = *dst;
                        if lo.checked_add(max).is_none() {
                            continue;
                        }
                        let end = bb.insts.len().min(ii + 1 + MAX_SUB_DIST);
                        let sub = bb.insts[ii + 1..end].iter_mut().find(|i| {
                            matches!(i, VmirInst::Alu8 { op: AluOp8::Sub, lhs, .. }
                                if Some(*lhs) == sum)
                        });
                        if let Some(i) = sub
                            && let VmirInst::Alu8 { dst: Some(d), .. } = *i
                        {
                            *i = VmirInst::Const8 { dst: d, val: hi };
                            dead.push(ii);
                        }
                    }
                    _ => {}
                }
            }
            for ii in dead.into_iter().rev() {
                bb.insts.remove(ii);
            }
        }
    }

    /// Rewrites abstract HSM staging placeholders (`__aun_vmir_stage`) into concrete
    /// `layout.machine_stage_addr + offset` expressions once Uchiguri layout is finalized.
    pub fn resolve_stage_syms(&mut self, mut resolve: impl FnMut(i16) -> SymExpr) {
        let mut rewrite_sym = |expr: &mut SymExpr| {
            let off = match expr {
                SymExpr::Sym(s) if s == "__aun_vmir_stage" => Some(0i16),
                SymExpr::SymOffset(s, o) if s == "__aun_vmir_stage" => Some(*o),
                _ => None,
            };
            if let Some(o) = off {
                *expr = resolve(o);
            }
        };
        for bb in &mut self.blocks {
            for inst in &mut bb.insts {
                match inst {
                    VmirInst::Const16 { val, .. } => rewrite_sym(val),
                    VmirInst::LoadMem8 { addr, .. }
                    | VmirInst::StoreMem8 { addr, .. }
                    | VmirInst::LoadMem16 { addr, .. }
                    | VmirInst::StoreMem16 { addr, .. } => rewrite_sym(addr),
                    _ => {}
                }
            }
        }
    }

    /// Rewrites abstract callee memory-parameter placeholders (`__aun_vmir_p{fid}_{slot}`) into
    /// concrete *Uchiguri* parameter slot addresses once layout is finalized.
    pub fn resolve_callee_param_syms(&mut self, mut resolve: impl FnMut(u32, u32) -> SymExpr) {
        let mut rewrite_sym = |expr: &mut SymExpr| {
            let parsed = match expr {
                SymExpr::Sym(s) => s.strip_prefix("__aun_vmir_p").and_then(|rest| {
                    let (f, sl) = rest.split_once('_')?;
                    Some((f.parse::<u32>().ok()?, sl.parse::<u32>().ok()?, 0i16))
                }),
                SymExpr::SymOffset(s, off) => s.strip_prefix("__aun_vmir_p").and_then(|rest| {
                    let (f, sl) = rest.split_once('_')?;
                    Some((f.parse::<u32>().ok()?, sl.parse::<u32>().ok()?, *off))
                }),
                SymExpr::Addr(_) => None,
            };
            if let Some((fid, sid, off)) = parsed {
                let base = resolve(fid, sid);
                *expr = if off == 0 {
                    base
                } else {
                    match base {
                        SymExpr::Addr(a) => SymExpr::Addr(a.wrapping_add(off as u16)),
                        SymExpr::Sym(s) => SymExpr::SymOffset(s, off),
                        SymExpr::SymOffset(s, o2) => SymExpr::SymOffset(s, o2.wrapping_add(off)),
                    }
                };
            }
        };
        for bb in &mut self.blocks {
            for inst in &mut bb.insts {
                match inst {
                    VmirInst::Const16 { val, .. } => rewrite_sym(val),
                    VmirInst::LoadMem8 { addr, .. }
                    | VmirInst::StoreMem8 { addr, .. }
                    | VmirInst::LoadMem16 { addr, .. }
                    | VmirInst::StoreMem16 { addr, .. } => rewrite_sym(addr),
                    _ => {}
                }
            }
        }
    }
}
