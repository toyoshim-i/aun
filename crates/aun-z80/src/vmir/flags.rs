//! Liveness of the CPU flags, tracking carry apart from S/Z/P.

use super::liveness::VmirCfg;
use super::*;

const C: u8 = 1;
const SZP: u8 = 2;
const ALL: u8 = C | SZP;

/// Flags each block reads before it sets them, with its successors taken into account.
pub(super) struct FlagLiveness {
    live_in: Vec<u8>,
}

impl FlagLiveness {
    pub(super) fn build(func: &VmirFunction, vcfg: &VmirCfg) -> Self {
        let mut out = Self {
            live_in: vec![0; func.blocks.len()],
        };
        let mut work = vcfg.rpo.clone();
        let mut queued = vec![true; func.blocks.len()];
        // Each block changes at most once per tracked flag group.
        while let Some(bi) = work.pop() {
            queued[bi] = false;
            let live = out.live_before(func, vcfg, bi, 0);
            if live != out.live_in[bi] {
                out.live_in[bi] = live;
                for &p in &vcfg.preds[bi] {
                    if !std::mem::replace(&mut queued[p], true) {
                        work.push(p);
                    }
                }
            }
        }
        out
    }

    fn live_before(&self, func: &VmirFunction, vcfg: &VmirCfg, bi: usize, ii: usize) -> u8 {
        let bb = &func.blocks[bi];
        let (mut live, mut set) = (0, 0);
        for inst in &bb.insts[ii..] {
            let (reads, sets) = flag_effect(inst);
            live |= reads & !set;
            set |= sets;
            if set == ALL {
                return live;
            }
        }
        let at_end = match bb.term {
            VmirTerm::CondJump { cond, .. }
            | VmirTerm::Ret {
                cond: Some(cond), ..
            } => match cond {
                Cond::C | Cond::NC => C,
                _ => SZP,
            },
            _ => 0,
        };
        let out = vcfg.succs[bi]
            .iter()
            .fold(at_end, |acc, &s| acc | self.live_in[s]);
        live | (out & !set)
    }

    /// `true` when nothing reads the flags that are set after `insts[ii]`.
    pub(super) fn dead_after(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii + 1) == 0
    }

    /// `true` when nothing from `insts[ii]` on reads flags set before it.
    pub(super) fn dead_before(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii) == 0
    }

    /// `true` when nothing from `insts[ii]` on reads the carry flag set before it.
    pub(super) fn carry_dead_before(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii) & C == 0
    }

    /// `true` when no successor of `bi` reads flags set in `bi`.
    pub(super) fn dead_into_successors(&self, vcfg: &VmirCfg, bi: usize) -> bool {
        vcfg.succs[bi].iter().all(|&s| self.live_in[s] == 0)
    }

    /// `true` when S, Z and P/V are dead after `insts[ii]`, even if carry is still read.
    pub(super) fn szp_dead_after(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii + 1) & SZP == 0
    }
}

/// `true` when `inst` leaves every flag as it is.
pub(super) fn keeps_flags(inst: &VmirInst) -> bool {
    flag_effect(inst).1 == 0 && !matches!(inst, VmirInst::InlineAsm { .. }) && !barrier(inst)
}

/// Bank switches and anything else without a known effect.
fn barrier(inst: &VmirInst) -> bool {
    flag_effect(inst) == (ALL, 0)
}

/// Flag groups that `inst` reads and overwrites.
fn flag_effect(inst: &VmirInst) -> (u8, u8) {
    match inst {
        VmirInst::Alu8 {
            op: AluOp8::Add | AluOp8::Sub | AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Cp,
            ..
        }
        | VmirInst::Neg { .. }
        | VmirInst::Shift8 {
            op: ShiftOp::Sla | ShiftOp::Sra | ShiftOp::Srl | ShiftOp::Rlc | ShiftOp::Rrc,
            ..
        }
        | VmirInst::ClearCarry
        | VmirInst::PopAf(_)
        | VmirInst::Call { .. }
        | VmirInst::CallInd { .. } => (0, ALL),
        // `add hl/ix/iy, rr`, `rlca`, `rrca`.
        VmirInst::Add16 { .. } | VmirInst::Rlca { .. } | VmirInst::Rrca { .. } => (0, C),
        // `inc r`, `dec r`, `bit b, r`.
        VmirInst::Inc8 { .. }
        | VmirInst::Dec8 { .. }
        | VmirInst::Bit { .. }
        | VmirInst::RmwInd {
            op: MemRmw::Inc | MemRmw::Dec,
            ..
        } => (0, SZP),
        VmirInst::Rla { .. } | VmirInst::Rra { .. } => (C, C),
        // `adc`/`sbc`, `rl`/`rr`, `adc/sbc hl, rr`.
        VmirInst::Alu8 {
            op: AluOp8::Adc | AluOp8::Sbc,
            ..
        }
        | VmirInst::Shift8 {
            op: ShiftOp::Rl | ShiftOp::Rr,
            ..
        }
        | VmirInst::AdcHl { .. }
        | VmirInst::SbcHl { .. } => (C, ALL),
        VmirInst::Mov8 { .. }
        | VmirInst::Mov16 { .. }
        | VmirInst::Const8 { .. }
        | VmirInst::ConstHi8 { .. }
        | VmirInst::Const16 { .. }
        | VmirInst::FrameAddr { .. }
        | VmirInst::LoadFrame8 { .. }
        | VmirInst::StoreFrame8 { .. }
        | VmirInst::LoadFrame16 { .. }
        | VmirInst::StoreFrame16 { .. }
        | VmirInst::LoadMem8 { .. }
        | VmirInst::StoreMem8 { .. }
        | VmirInst::LoadMem16 { .. }
        | VmirInst::StoreMem16 { .. }
        | VmirInst::LoadInd8 { .. }
        | VmirInst::StoreInd8 { .. }
        | VmirInst::LoadInd16 { .. }
        | VmirInst::StoreInd16 { .. }
        | VmirInst::Inc16 { .. }
        | VmirInst::Dec16 { .. }
        | VmirInst::Cpl { .. }
        | VmirInst::Set { .. }
        | VmirInst::Res { .. }
        | VmirInst::RmwInd { .. }
        | VmirInst::PairSplit { .. }
        | VmirInst::PairJoin { .. }
        | VmirInst::SaveAcc(_)
        | VmirInst::RestoreAcc(_)
        | VmirInst::Push16(_)
        | VmirInst::SaveWord(_)
        | VmirInst::RestoreWord(_)
        | VmirInst::SaveByte(_)
        | VmirInst::RestoreByte(_)
        | VmirInst::PushByte8(_)
        | VmirInst::Pop16(_)
        | VmirInst::Exx
        | VmirInst::ExDeHl
        | VmirInst::Di
        | VmirInst::Ei
        | VmirInst::Nop
        | VmirInst::VolatileBegin
        | VmirInst::VolatileEnd
        | VmirInst::PortIn { .. }
        | VmirInst::PortOut { .. }
        | VmirInst::PortOutReg { .. } => (0, 0),
        // Inline asm receives only its declared operands, never the caller's flags.
        VmirInst::InlineAsm { .. } => (0, 0),
        // AF-bank switches or barriers: stay conservative.
        _ => (ALL, 0),
    }
}
