//! Structural, typing, allocation-legality, and bank-consistency verifier for [`VmirFunction`].

use super::*;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BankState {
    af: RegBank,
    gpr: RegBank,
}

impl BankState {
    const MAIN: Self = Self {
        af: RegBank::Main,
        gpr: RegBank::Main,
    };

    fn flip_af(self) -> Self {
        Self {
            af: match self.af {
                RegBank::Main => RegBank::Alt,
                _ => RegBank::Main,
            },
            gpr: self.gpr,
        }
    }

    fn flip_gpr(self) -> Self {
        Self {
            af: self.af,
            gpr: match self.gpr {
                RegBank::Main => RegBank::Alt,
                _ => RegBank::Main,
            },
        }
    }
}

fn check_vreg(
    func: &VmirFunction,
    check_allocated: bool,
    v: VReg,
    expected: VRegWidth,
    ctx: &str,
    errs: &mut Vec<String>,
) {
    let Some(info) = func.vregs.get(v.0 as usize) else {
        errs.push(format!(
            "{}: {ctx}: vreg {:?} out of bounds (len={})",
            func.name,
            v,
            func.vregs.len()
        ));
        return;
    };
    if info.width != expected {
        errs.push(format!(
            "{}: {ctx}: vreg {:?} has width {:?}, expected {:?}",
            func.name, v, info.width, expected
        ));
    }
    if check_allocated {
        match func.allocated.get(&v) {
            None => errs.push(format!(
                "{}: {ctx}: vreg {:?} has no physical allocation",
                func.name, v
            )),
            Some(&loc) => {
                if let Some(lw) = loc.width()
                    && lw != expected
                {
                    errs.push(format!(
                        "{}: {ctx}: vreg {:?} allocated {:?} (width {:?}), expected {:?}",
                        func.name, v, loc, lw, expected
                    ));
                }
                if !matches!(loc, PhysLoc::Frame(_)) && !info.class.accepts_reg(loc) {
                    errs.push(format!(
                        "{}: {ctx}: vreg {:?} allocated {:?}, violating class {:?}",
                        func.name, v, loc, info.class
                    ));
                }
            }
        }
    }
}

fn check_abi_pair(
    func: &VmirFunction,
    check_allocated: bool,
    (v, loc): (VReg, PhysLoc),
    ctx: &str,
    role: &str,
    errs: &mut Vec<String>,
) {
    let Some(info) = func.vregs.get(v.0 as usize) else {
        errs.push(format!("{}: {ctx}: {role} vreg {:?} OOB", func.name, v));
        return;
    };
    if let Some(expected_w) = loc.width()
        && info.width != expected_w
    {
        errs.push(format!(
            "{}: {ctx}: {role} vreg {:?} width {:?} mismatches {:?} (expected {:?})",
            func.name, v, info.width, loc, expected_w
        ));
    }
    check_vreg(func, check_allocated, v, info.width, ctx, errs);
}

fn check_acc8(func: &VmirFunction, v: VReg, ctx: &str, role: &str, errs: &mut Vec<String>) {
    if !matches!(
        func.allocated.get(&v),
        Some(PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt))
    ) {
        errs.push(format!(
            "{}: {ctx}: {role} {:?} must be in A/A', got {:?}",
            func.name,
            v,
            func.allocated.get(&v)
        ));
    }
}

fn check_vop8(
    func: &VmirFunction,
    check_allocated: bool,
    op: VOp8,
    ctx: &str,
    errs: &mut Vec<String>,
) {
    match op {
        VOp8::VReg(v) => check_vreg(func, check_allocated, v, VRegWidth::W8, ctx, errs),
        VOp8::Ind { base, disp } => {
            check_vreg(func, check_allocated, base, VRegWidth::W16, ctx, errs);
            if check_allocated {
                match func.allocated.get(&base) {
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => {
                        if disp != 0 {
                            errs.push(format!(
                                "{}: {ctx}: (hl) operand cannot have non-zero disp {disp}",
                                func.name
                            ));
                        }
                    }
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => {}
                    other => errs.push(format!(
                        "{}: {ctx}: VOp8::Ind base {:?} must be HL/HL'/IX/IY, got {:?}",
                        func.name, base, other
                    )),
                }
            }
        }
        VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
    }
}

/// Verifies structural and typing invariants of `func`.
///
/// When `check_allocated` is `true`, also validates that every referenced `VReg` has a legal
/// physical assignment (`PhysLoc`) satisfying zero-hidden-clobber Z80 operand encoding rules;
/// when `func.bank_switched` is also `true`, verifies exact `AF`/`GPR` bank consistency along
/// every reachable CFG path and requires `Main` bank on `Call`/`Ret`/`Reti`.
pub fn verify_vmir(func: &VmirFunction, check_allocated: bool) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    let n_slots = func.frame_slots.len();

    let mut block_ids: HashSet<VBlockId> = HashSet::new();
    for bb in &func.blocks {
        if !block_ids.insert(bb.id) {
            errs.push(format!("{}: duplicate block {:?}", func.name, bb.id));
        }
    }
    if func.blocks.is_empty() {
        return Ok(());
    }

    for &(v, loc) in &func.entry_params {
        if let Some(info) = func.vregs.get(v.0 as usize) {
            if let Some(w) = loc.width()
                && w != info.width
            {
                errs.push(format!(
                    "{}: entry param {:?} width {:?} mismatches {:?}",
                    func.name, v, info.width, loc
                ));
            }
        } else {
            errs.push(format!("{}: entry param {:?} out of bounds", func.name, v));
        }
    }

    for bb in &func.blocks {
        bb.term.for_each_succ(|succ| {
            if !block_ids.contains(&succ) {
                errs.push(format!(
                    "{}: block {:?} targets missing block {:?}",
                    func.name, bb.id, succ
                ));
            }
        });

        let mut saves = Vec::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            let ctx = format!("bb{}:inst{ii}", bb.id.0);
            match inst {
                VmirInst::SaveAcc(_) | VmirInst::SaveWord(_) | VmirInst::SaveByte(_) => {
                    saves.push(ii);
                }
                VmirInst::RestoreAcc(_) | VmirInst::RestoreWord(_) | VmirInst::RestoreByte(_) => {
                    let matched = saves.pop().is_some_and(|at| match (&bb.insts[at], inst) {
                        (VmirInst::SaveAcc(_), VmirInst::RestoreAcc(_))
                        | (VmirInst::SaveWord(_), VmirInst::RestoreWord(_)) => true,
                        (VmirInst::SaveByte(a), VmirInst::RestoreByte(b)) => a == b,
                        _ => false,
                    });
                    if !matched {
                        errs.push(format!("{}: {ctx}: mismatched stack restore", func.name));
                    }
                }
                _ => {}
            }
            if let Some(sid) = inst.referenced_frame_slot()
                && sid.0 as usize >= n_slots
            {
                errs.push(format!(
                    "{}: {ctx}: frame slot {:?} out of bounds (len={n_slots})",
                    func.name, sid
                ));
            }
            verify_inst(func, check_allocated, inst, &ctx, &mut errs);
        }

        if !saves.is_empty() {
            errs.push(format!(
                "{}: {:?}: unbalanced stack saves",
                func.name, bb.id
            ));
        }
        verify_term(func, check_allocated, bb.id, &bb.term, &mut errs);
    }

    if check_allocated && func.bank_switched && errs.is_empty() {
        verify_bank_consistency(func, &mut errs);
    }

    if errs.is_empty() { Ok(()) } else { Err(errs) }
}

fn verify_inst(
    func: &VmirFunction,
    check_allocated: bool,
    inst: &VmirInst,
    ctx: &str,
    errs: &mut Vec<String>,
) {
    match inst {
        VmirInst::Mov8 { dst, src }
        | VmirInst::Inc8 { dst, src }
        | VmirInst::Dec8 { dst, src }
        | VmirInst::Shift8 { dst, src, .. } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W8, ctx, errs);
        }
        VmirInst::Set { bit, dst, src } | VmirInst::Res { bit, dst, src } => {
            if *bit > 7 {
                errs.push(format!("{}: {ctx}: bit index {bit} > 7", func.name));
            }
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W8, ctx, errs);
        }
        VmirInst::RmwInd { op, base, disp } => {
            if let MemRmw::Set(bit) | MemRmw::Res(bit) = op
                && *bit > 7
            {
                errs.push(format!("{}: {ctx}: RmwInd bit index {bit} > 7", func.name));
            }
            check_vreg(func, check_allocated, *base, VRegWidth::W16, ctx, errs);
            if check_allocated {
                match func.allocated.get(base) {
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => {
                        if *disp != 0 {
                            errs.push(format!(
                                "{}: {ctx}: RmwInd via HL cannot have non-zero disp {disp}",
                                func.name
                            ));
                        }
                    }
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => {}
                    other => errs.push(format!(
                        "{}: {ctx}: RmwInd base {:?} must be HL/HL'/IX/IY, got {:?}",
                        func.name, base, other
                    )),
                }
            }
        }
        VmirInst::Neg { dst, src }
        | VmirInst::Cpl { dst, src }
        | VmirInst::Rlca { dst, src }
        | VmirInst::Rrca { dst, src }
        | VmirInst::Rla { dst, src }
        | VmirInst::Rra { dst, src } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W8, ctx, errs);
            if check_allocated {
                check_acc8(func, *dst, ctx, "acc unary dst", errs);
                check_acc8(func, *src, ctx, "acc unary src", errs);
                if func.allocated.get(dst) != func.allocated.get(src) {
                    errs.push(format!(
                        "{}: {ctx}: acc unary dst {:?} and src {:?} must share A/A'",
                        func.name, dst, src
                    ));
                }
            }
        }
        VmirInst::Mov16 { dst, src }
        | VmirInst::Inc16 { dst, src }
        | VmirInst::Dec16 { dst, src } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W16, ctx, errs);
        }
        VmirInst::Const8 { dst, .. } | VmirInst::ConstHi8 { dst, .. } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
        }
        VmirInst::LoadFrame8 { dst, .. }
        | VmirInst::LoadMem8 { dst, .. }
        | VmirInst::PortIn { dst, .. } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
            if check_allocated {
                check_acc8(func, *dst, ctx, "direct 8-bit load/in dst", errs);
            }
        }
        VmirInst::StoreFrame8 { src, .. }
        | VmirInst::StoreMem8 { src, .. }
        | VmirInst::PortOut { src, .. } => {
            check_vreg(func, check_allocated, *src, VRegWidth::W8, ctx, errs);
            if check_allocated {
                check_acc8(func, *src, ctx, "direct 8-bit store/out src", errs);
            }
        }
        VmirInst::PortInReg { port, dst } => {
            check_vreg(func, check_allocated, *port, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
            if check_allocated {
                if !matches!(
                    func.allocated.get(port),
                    Some(PhysLoc::Reg8(PhysReg8::C | PhysReg8::CAlt))
                ) {
                    errs.push(format!(
                        "{}: {ctx}: PortInReg port {:?} must be in C/C', got {:?}",
                        func.name,
                        port,
                        func.allocated.get(port)
                    ));
                }
                check_acc8(func, *dst, ctx, "PortInReg dst", errs);
            }
        }
        VmirInst::PortOutReg { port, src } => {
            check_vreg(func, check_allocated, *port, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W8, ctx, errs);
            if check_allocated {
                if !matches!(
                    func.allocated.get(port),
                    Some(PhysLoc::Reg8(PhysReg8::C | PhysReg8::CAlt))
                ) {
                    errs.push(format!(
                        "{}: {ctx}: PortOutReg port {:?} must be in C/C', got {:?}",
                        func.name,
                        port,
                        func.allocated.get(port)
                    ));
                }
                check_acc8(func, *src, ctx, "PortOutReg src", errs);
            }
        }
        VmirInst::Const16 { dst, .. }
        | VmirInst::FrameAddr { dst, .. }
        | VmirInst::LoadFrame16 { dst, .. }
        | VmirInst::LoadMem16 { dst, .. }
        | VmirInst::Pop16(dst)
        | VmirInst::RestoreWord(dst) => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W16, ctx, errs);
        }
        VmirInst::StoreFrame16 { src, .. }
        | VmirInst::StoreMem16 { src, .. }
        | VmirInst::Push16(src)
        | VmirInst::SaveWord(src) => {
            check_vreg(func, check_allocated, *src, VRegWidth::W16, ctx, errs);
        }
        VmirInst::SaveByte(v) | VmirInst::RestoreByte(v) => {
            check_vreg(func, check_allocated, *v, VRegWidth::W8, ctx, errs);
        }
        VmirInst::SaveAcc(v) | VmirInst::RestoreAcc(v) => {
            check_abi_pair(
                func,
                check_allocated,
                (*v, PhysLoc::Reg8(PhysReg8::A)),
                ctx,
                "stack save",
                errs,
            );
        }
        VmirInst::PushByte8(src) => {
            check_vreg(func, check_allocated, *src, VRegWidth::W8, ctx, errs);
            if check_allocated {
                check_acc8(func, *src, ctx, "PushByte8 src", errs);
            }
        }
        VmirInst::LoadInd8 { dst, base, disp } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *base, VRegWidth::W16, ctx, errs);
            if check_allocated {
                let d = func.allocated.get(dst);
                let b = func.allocated.get(base);
                match b {
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => {
                        if *disp != 0 {
                            errs.push(format!(
                                "{}: {ctx}: LoadInd8 via HL cannot have non-zero disp {disp}",
                                func.name
                            ));
                        }
                    }
                    Some(PhysLoc::Reg16(
                        PhysReg16::BC | PhysReg16::BCAlt | PhysReg16::DE | PhysReg16::DEAlt,
                    )) => {
                        if *disp != 0
                            || !matches!(d, Some(PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt)))
                        {
                            errs.push(format!(
                                "{}: {ctx}: LoadInd8 via BC/DE requires disp==0 and dst in A/A'",
                                func.name
                            ));
                        }
                    }
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => {}
                    other => errs.push(format!(
                        "{}: {ctx}: LoadInd8 illegal base {:?}",
                        func.name, other
                    )),
                }
            }
        }
        VmirInst::StoreInd8 { base, disp, src } => {
            check_vreg(func, check_allocated, *base, VRegWidth::W16, ctx, errs);
            check_vop8(func, check_allocated, *src, ctx, errs);
            if matches!(src, VOp8::Ind { .. }) {
                errs.push(format!(
                    "{}: {ctx}: StoreInd8 cannot copy memory-to-memory directly",
                    func.name
                ));
            }
            if check_allocated {
                match func.allocated.get(base) {
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => {
                        if *disp != 0 {
                            errs.push(format!(
                                "{}: {ctx}: StoreInd8 via HL cannot have non-zero disp {disp}",
                                func.name
                            ));
                        }
                    }
                    Some(PhysLoc::Reg16(
                        PhysReg16::BC | PhysReg16::BCAlt | PhysReg16::DE | PhysReg16::DEAlt,
                    )) => {
                        let is_acc = matches!(
                            src,
                            VOp8::VReg(v)
                                if matches!(
                                    func.allocated.get(v),
                                    Some(PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt))
                                )
                        );
                        if *disp != 0 || !is_acc {
                            errs.push(format!(
                                "{}: {ctx}: StoreInd8 via BC/DE requires disp==0 and src in A/A'",
                                func.name
                            ));
                        }
                    }
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => {}
                    other => errs.push(format!(
                        "{}: {ctx}: StoreInd8 illegal base {:?}",
                        func.name, other
                    )),
                }
            }
        }
        VmirInst::LoadInd16 { dst, base, disp } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *base, VRegWidth::W16, ctx, errs);
            if *disp > 126 {
                errs.push(format!(
                    "{}: {ctx}: LoadInd16 disp {disp} exceeds i8 hi-byte limit 126",
                    func.name
                ));
            }
            if check_allocated {
                match func.allocated.get(base) {
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => {}
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => {
                        if *disp != 0 {
                            errs.push(format!(
                                "{}: {ctx}: LoadInd16 via HL/HL' cannot have non-zero disp {disp}",
                                func.name
                            ));
                        }
                    }
                    other => errs.push(format!(
                        "{}: {ctx}: LoadInd16 requires IX/IY (or HL/HL' with disp==0) base, got {:?}",
                        func.name, other
                    )),
                }
                if !matches!(func.allocated.get(dst), Some(PhysLoc::Reg16(r)) if r.halves().is_some())
                {
                    errs.push(format!(
                        "{}: {ctx}: LoadInd16 dst must be GPR pair with halves, got {:?}",
                        func.name,
                        func.allocated.get(dst)
                    ));
                }
            }
        }
        VmirInst::StoreInd16 { base, disp, src } => {
            check_vreg(func, check_allocated, *base, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W16, ctx, errs);
            if *disp > 126 {
                errs.push(format!(
                    "{}: {ctx}: StoreInd16 disp {disp} exceeds i8 hi-byte limit 126",
                    func.name
                ));
            }
            if check_allocated {
                let b = func.allocated.get(base);
                let s = func.allocated.get(src);
                match b {
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => {}
                    Some(PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt)) => {
                        if *disp != 0 {
                            errs.push(format!(
                                "{}: {ctx}: StoreInd16 via HL/HL' cannot have non-zero disp {disp}",
                                func.name
                            ));
                        }
                        if s == b {
                            errs.push(format!(
                                "{}: {ctx}: StoreInd16 via HL/HL' cannot use same pair {:?} as src",
                                func.name, s
                            ));
                        }
                    }
                    other => errs.push(format!(
                        "{}: {ctx}: StoreInd16 requires IX/IY (or HL/HL' with disp==0) base, got {:?}",
                        func.name, other
                    )),
                }
                if !matches!(s, Some(PhysLoc::Reg16(r)) if r.halves().is_some()) {
                    errs.push(format!(
                        "{}: {ctx}: StoreInd16 src must be GPR pair with halves, got {:?}",
                        func.name, s
                    ));
                }
            }
        }
        VmirInst::Alu8 { dst, lhs, rhs, .. } => {
            if let Some(d) = dst {
                check_vreg(func, check_allocated, *d, VRegWidth::W8, ctx, errs);
            }
            check_vreg(func, check_allocated, *lhs, VRegWidth::W8, ctx, errs);
            check_vop8(func, check_allocated, *rhs, ctx, errs);
            if check_allocated {
                check_acc8(func, *lhs, ctx, "Alu8 lhs", errs);
                if let Some(d) = dst
                    && func.allocated.get(d) != func.allocated.get(lhs)
                {
                    errs.push(format!(
                        "{}: {ctx}: Alu8 dst {:?} ({:?}) must match lhs {:?} ({:?})",
                        func.name,
                        d,
                        func.allocated.get(d),
                        lhs,
                        func.allocated.get(lhs)
                    ));
                }
            }
        }
        VmirInst::Add16 { dst, lhs, rhs } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *lhs, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *rhs, VRegWidth::W16, ctx, errs);
            if check_allocated {
                let d = func.allocated.get(dst);
                let l = func.allocated.get(lhs);
                let r = func.allocated.get(rhs);
                if d != l {
                    errs.push(format!(
                        "{}: {ctx}: Add16 requires dst ({d:?}) == lhs ({l:?})",
                        func.name
                    ));
                }
                let legal = matches!(
                    (d, r),
                    (
                        Some(PhysLoc::Reg16(PhysReg16::HL)),
                        Some(PhysLoc::Reg16(
                            PhysReg16::BC | PhysReg16::DE | PhysReg16::HL
                        ))
                    ) | (
                        Some(PhysLoc::Reg16(PhysReg16::HLAlt)),
                        Some(PhysLoc::Reg16(
                            PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::HLAlt
                        ))
                    ) | (
                        Some(PhysLoc::Reg16(PhysReg16::IX)),
                        Some(PhysLoc::Reg16(
                            PhysReg16::BC
                                | PhysReg16::DE
                                | PhysReg16::BCAlt
                                | PhysReg16::DEAlt
                                | PhysReg16::IX
                        ))
                    ) | (
                        Some(PhysLoc::Reg16(PhysReg16::IY)),
                        Some(PhysLoc::Reg16(
                            PhysReg16::BC
                                | PhysReg16::DE
                                | PhysReg16::BCAlt
                                | PhysReg16::DEAlt
                                | PhysReg16::IY
                        ))
                    )
                );
                if !legal {
                    errs.push(format!(
                        "{}: {ctx}: illegal Add16 operands dst={d:?} rhs={r:?}",
                        func.name
                    ));
                }
            }
        }
        VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *lhs, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *rhs, VRegWidth::W16, ctx, errs);
            if check_allocated {
                let d = func.allocated.get(dst);
                let l = func.allocated.get(lhs);
                let r = func.allocated.get(rhs);
                if d != l {
                    errs.push(format!(
                        "{}: {ctx}: AdcHl/SbcHl requires dst ({d:?}) == lhs ({l:?})",
                        func.name
                    ));
                }
                let legal = matches!(
                    (d, r),
                    (
                        Some(PhysLoc::Reg16(PhysReg16::HL)),
                        Some(PhysLoc::Reg16(
                            PhysReg16::BC | PhysReg16::DE | PhysReg16::HL
                        ))
                    ) | (
                        Some(PhysLoc::Reg16(PhysReg16::HLAlt)),
                        Some(PhysLoc::Reg16(
                            PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::HLAlt
                        ))
                    )
                );
                if !legal {
                    errs.push(format!(
                        "{}: {ctx}: illegal AdcHl/SbcHl operands dst={d:?} rhs={r:?}",
                        func.name
                    ));
                }
            }
        }
        VmirInst::Bit { bit, target } => {
            if *bit > 7 {
                errs.push(format!("{}: {ctx}: bit index {bit} > 7", func.name));
            }
            check_vop8(func, check_allocated, *target, ctx, errs);
        }
        VmirInst::PairSplit { hi, lo, src } => {
            check_vreg(func, check_allocated, *hi, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *lo, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *src, VRegWidth::W16, ctx, errs);
            if check_allocated
                && let (Some(PhysLoc::Reg8(dh)), Some(PhysLoc::Reg8(dl)), Some(PhysLoc::Reg16(sp))) = (
                    func.allocated.get(hi),
                    func.allocated.get(lo),
                    func.allocated.get(src),
                )
                && let Some((sh, sl)) = sp.halves()
                && dh.base_lir() == sl.base_lir()
                && dl.base_lir() == sh.base_lir()
            {
                errs.push(format!(
                    "{}: {ctx}: PairSplit cannot cross-swap halves in place without scratch",
                    func.name
                ));
            }
        }
        VmirInst::PairJoin { dst, hi, lo } => {
            check_vreg(func, check_allocated, *dst, VRegWidth::W16, ctx, errs);
            check_vreg(func, check_allocated, *hi, VRegWidth::W8, ctx, errs);
            check_vreg(func, check_allocated, *lo, VRegWidth::W8, ctx, errs);
            if check_allocated
                && let (Some(PhysLoc::Reg16(dp)), Some(PhysLoc::Reg8(sh)), Some(PhysLoc::Reg8(sl))) = (
                    func.allocated.get(dst),
                    func.allocated.get(hi),
                    func.allocated.get(lo),
                )
                && let Some((dh, dl)) = dp.halves()
                && dh.base_lir() == sl.base_lir()
                && dl.base_lir() == sh.base_lir()
            {
                errs.push(format!(
                    "{}: {ctx}: PairJoin cannot cross-swap halves in place without scratch",
                    func.name
                ));
            }
        }
        VmirInst::Call {
            args,
            rets,
            clobbers,
            caller_save,
            ..
        } => {
            let valid_pairs = RegMask::BC.union(RegMask::DE);
            if (caller_save.0 & !valid_pairs.0) != 0
                || (caller_save.intersects(RegMask::BC) && !caller_save.contains(RegMask::BC))
                || (caller_save.intersects(RegMask::DE) && !caller_save.contains(RegMask::DE))
            {
                errs.push(format!(
                    "{}: {ctx}: Call caller_save {:?} must be whole BC/DE pairs",
                    func.name, caller_save
                ));
            }
            if caller_save.intersects(*clobbers) {
                errs.push(format!(
                    "{}: {ctx}: Call caller_save {:?} overlaps clobbers {:?}",
                    func.name, caller_save, clobbers
                ));
            }
            for &pair in args.iter().chain(rets.iter()) {
                check_abi_pair(func, check_allocated, pair, ctx, "call", errs);
            }
            for &pair in rets {
                if pair.1.mask().intersects(*caller_save) {
                    errs.push(format!(
                        "{}: {ctx}: Call return {:?} overlaps caller_save {:?}",
                        func.name, pair.1, caller_save
                    ));
                }
            }
        }
        VmirInst::CallInd {
            target,
            helper,
            args,
            rets,
            ..
        } => {
            check_vreg(func, check_allocated, *target, VRegWidth::W16, ctx, errs);
            if check_allocated {
                let tloc = func.allocated.get(target);
                if helper.starts_with("__aun_jp_hl") && tloc != Some(&PhysLoc::Reg16(PhysReg16::HL))
                {
                    errs.push(format!(
                        "{}: {ctx}: CallInd helper `{helper}` requires target in HL, got {tloc:?}",
                        func.name
                    ));
                } else if helper.starts_with("__aun_jp_iy")
                    && tloc != Some(&PhysLoc::Reg16(PhysReg16::IY))
                {
                    errs.push(format!(
                        "{}: {ctx}: CallInd helper `{helper}` requires target in IY, got {tloc:?}",
                        func.name
                    ));
                }
            }
            for &pair in args.iter().chain(rets.iter()) {
                check_abi_pair(func, check_allocated, pair, ctx, "callind", errs);
            }
        }
        VmirInst::InlineAsm { uses, defs, .. } => {
            for &pair in uses.iter().chain(defs.iter()) {
                check_abi_pair(func, check_allocated, pair, ctx, "asm", errs);
            }
        }
        VmirInst::PushAf(_)
        | VmirInst::PopAf(_)
        | VmirInst::ClearCarry
        | VmirInst::ExAf
        | VmirInst::Exx
        | VmirInst::ExDeHl
        | VmirInst::Ldi
        | VmirInst::Ldir
        | VmirInst::Di
        | VmirInst::Ei
        | VmirInst::Nop
        | VmirInst::VolatileBegin
        | VmirInst::VolatileEnd => {}
    }
}

fn verify_term(
    func: &VmirFunction,
    check_allocated: bool,
    bid: VBlockId,
    term: &VmirTerm,
    errs: &mut Vec<String>,
) {
    let ctx = format!("bb{}:term", bid.0);
    match term {
        VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } => {
            check_vreg(
                func,
                check_allocated,
                *counter_in,
                VRegWidth::W8,
                &ctx,
                errs,
            );
            check_vreg(
                func,
                check_allocated,
                *counter_out,
                VRegWidth::W8,
                &ctx,
                errs,
            );
            if check_allocated {
                let ci = func.allocated.get(counter_in);
                let co = func.allocated.get(counter_out);
                if !matches!(ci, Some(PhysLoc::Reg8(PhysReg8::B | PhysReg8::BAlt))) || ci != co {
                    errs.push(format!(
                        "{}: {ctx}: Djnz counters must share B/B', got in={ci:?} out={co:?}",
                        func.name
                    ));
                }
            }
        }
        VmirTerm::JpInd(v) => check_vreg(func, check_allocated, *v, VRegWidth::W16, &ctx, errs),
        VmirTerm::Ret { vals, .. } => {
            for &pair in vals {
                check_abi_pair(func, check_allocated, pair, &ctx, "ret", errs);
            }
        }
        VmirTerm::Jump(_) | VmirTerm::CondJump { .. } | VmirTerm::Reti | VmirTerm::Unreachable => {}
    }
}

fn verify_bank_consistency(func: &VmirFunction, errs: &mut Vec<String>) {
    let bb_idx: HashMap<VBlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut entry_state: HashMap<VBlockId, BankState> = HashMap::new();
    let mut worklist = VecDeque::new();
    let entry_id = func.blocks[0].id;
    entry_state.insert(entry_id, BankState::MAIN);
    worklist.push_back(entry_id);

    while let Some(bid) = worklist.pop_front() {
        let mut st = entry_state[&bid];
        let mut flag_bank: Option<RegBank> = None;
        let bb = &func.blocks[bb_idx[&bid]];

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::PushAf(want) => {
                    if *want != st.af {
                        errs.push(format!(
                            "{}: bb{}:inst{ii}: PushAf requires AF bank {:?}, found {:?}",
                            func.name, bid.0, want, st.af
                        ));
                    }
                    continue;
                }
                VmirInst::PopAf(want) => {
                    if *want != st.af {
                        errs.push(format!(
                            "{}: bb{}:inst{ii}: PopAf requires AF bank {:?}, found {:?}",
                            func.name, bid.0, want, st.af
                        ));
                    }
                    flag_bank = None;
                    continue;
                }
                VmirInst::ExAf => {
                    st = st.flip_af();
                    continue;
                }
                VmirInst::Exx => {
                    st = st.flip_gpr();
                    continue;
                }
                _ => {}
            }
            if inst.requires_main_bank() && st != BankState::MAIN {
                errs.push(format!(
                    "{}: bb{}:inst{ii}: instruction requires Main bank, found {:?}",
                    func.name, bid.0, st
                ));
            }
            if super::shadow_bank::inst_reads_flags(inst)
                && let Some(fb) = flag_bank
                && fb != st.af
            {
                errs.push(format!(
                    "{}: bb{}:inst{ii}: flag-reading instruction executed in AF bank {:?} but live flags are in {:?}",
                    func.name, bid.0, st.af, fb
                ));
            }
            let mut check_reg_bank = |v: VReg| {
                if let Some(&loc) = func.allocated.get(&v) {
                    if let Some(af) = loc.af_bank()
                        && af != st.af
                    {
                        errs.push(format!(
                            "{}: bb{}:inst{ii}: vreg {:?} ({:?}) accessed while AF bank is {:?}",
                            func.name, bid.0, v, loc, st.af
                        ));
                    }
                    if let Some(gpr) = loc.gpr_bank()
                        && gpr != st.gpr
                    {
                        errs.push(format!(
                            "{}: bb{}:inst{ii}: vreg {:?} ({:?}) accessed while GPR bank is {:?}",
                            func.name, bid.0, v, loc, st.gpr
                        ));
                    }
                }
            };
            inst.for_each_use(&mut check_reg_bank);
            inst.for_each_def(&mut check_reg_bank);
            if super::shadow_bank::inst_writes_flags(inst) {
                flag_bank = Some(st.af);
            } else if matches!(
                inst,
                VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
            ) {
                flag_bank = None;
            }
        }

        if matches!(
            bb.term,
            VmirTerm::CondJump { .. } | VmirTerm::Ret { cond: Some(_), .. }
        ) && let Some(fb) = flag_bank
            && fb != st.af
        {
            errs.push(format!(
                "{}: bb{}: flag-reading terminator executed in AF bank {:?} but live flags are in {:?}",
                func.name, bid.0, st.af, fb
            ));
        }

        if matches!(bb.term, VmirTerm::Ret { .. } | VmirTerm::Reti) && st != BankState::MAIN {
            errs.push(format!(
                "{}: bb{}: return terminator must execute in Main bank, found {:?}",
                func.name, bid.0, st
            ));
        }
        let mut check_term_bank = |v: VReg| {
            if let Some(&loc) = func.allocated.get(&v) {
                if let Some(af) = loc.af_bank()
                    && af != st.af
                {
                    errs.push(format!(
                        "{}: bb{}:term: vreg {:?} ({:?}) accessed while AF bank is {:?}",
                        func.name, bid.0, v, loc, st.af
                    ));
                }
                if let Some(gpr) = loc.gpr_bank()
                    && gpr != st.gpr
                {
                    errs.push(format!(
                        "{}: bb{}:term: vreg {:?} ({:?}) accessed while GPR bank is {:?}",
                        func.name, bid.0, v, loc, st.gpr
                    ));
                }
            }
        };
        bb.term.for_each_use(&mut check_term_bank);
        bb.term.for_each_def(&mut check_term_bank);

        bb.term.for_each_succ(|succ| {
            if let Some(&prev) = entry_state.get(&succ) {
                if prev != st {
                    errs.push(format!(
                        "{}: bank state mismatch at merge bb{}: {:?} vs {:?}",
                        func.name, succ.0, prev, st
                    ));
                }
            } else {
                entry_state.insert(succ, st);
                worklist.push_back(succ);
            }
        });
    }
}
