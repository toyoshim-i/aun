//! Liveness of the CPU flags, tracking carry apart from S/Z/P.

use super::liveness::VmirCfg;
use super::*;

const C: u8 = 1;
const SZ: u8 = 2;
const PV: u8 = 4;
const SZP: u8 = SZ | PV;
const ALL: u8 = C | SZ | PV;

/// Flags each block reads before it sets them, tracking both the active bank (`live_in[bi].0`)
/// and the background `AF'` bank (`live_in[bi].1`) across `ExAf` swaps.
pub(super) struct FlagLiveness {
    live_in: Vec<(u8, u8)>,
}

impl FlagLiveness {
    pub(super) fn build(func: &VmirFunction, vcfg: &VmirCfg) -> Self {
        let mut out = Self {
            live_in: vec![(0, 0); func.blocks.len()],
        };
        let mut work = vcfg.rpo.clone();
        let mut queued = vec![true; func.blocks.len()];
        // Each block changes at most once per tracked flag bit across both banks (<= 6 bits).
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

    fn live_before(&self, func: &VmirFunction, vcfg: &VmirCfg, bi: usize, ii: usize) -> (u8, u8) {
        let bb = &func.blocks[bi];
        let at_end = match bb.term {
            VmirTerm::CondJump { cond, .. }
            | VmirTerm::Ret {
                cond: Some(cond), ..
            } => match cond {
                Cond::C | Cond::NC => C,
                Cond::PO | Cond::PE => PV,
                Cond::Z | Cond::NZ | Cond::P | Cond::M => SZ,
            },
            _ => 0,
        };
        let (mut cur, mut other) = vcfg.succs[bi].iter().fold((at_end, 0u8), |(c, o), &s| {
            let (sc, so) = self.live_in[s];
            (c | sc, o | so)
        });
        for inst in bb.insts[ii..].iter().rev() {
            if matches!(inst, VmirInst::ExAf) {
                std::mem::swap(&mut cur, &mut other);
                continue;
            }
            let (reads, sets) = flag_effect(inst);
            cur = (cur & !sets) | reads;
        }
        (cur, other)
    }

    /// `true` when `bi` reads a flag produced by a predecessor block before overwriting it.
    pub(super) fn has_live_in(&self, bi: usize) -> bool {
        self.live_in[bi].0 != 0
    }

    /// `true` when nothing reads the active bank's flags that are set after `insts[ii]`.
    pub(super) fn dead_after(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii + 1).0 == 0
    }

    /// `true` when nothing from `insts[ii]` on reads the active bank's flags set before it.
    pub(super) fn dead_before(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii).0 == 0
    }

    /// `true` when nothing from `insts[ii]` on reads the active bank's carry flag set before it.
    pub(super) fn carry_dead_before(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii).0 & C == 0
    }

    /// `true` when no successor of `bi` reads the active bank's flags set in `bi`.
    pub(super) fn dead_into_successors(&self, vcfg: &VmirCfg, bi: usize) -> bool {
        vcfg.succs[bi].iter().all(|&s| self.live_in[s].0 == 0)
    }

    /// `true` when S, Z and P/V are dead after `insts[ii]`, even if carry is still read.
    pub(super) fn szp_dead_after(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii + 1).0 & SZP == 0
    }

    /// `true` when P/V (and any barrier flag consumer such as `daa`) are dead after `insts[ii]`,
    /// allowing `sla a` to lower to `add a, a` (1B / 4T) while preserving `S`, `Z`, and `C`.
    pub(super) fn pv_dead_after(
        &self,
        func: &VmirFunction,
        vcfg: &VmirCfg,
        bi: usize,
        ii: usize,
    ) -> bool {
        self.live_before(func, vcfg, bi, ii + 1).0 & PV == 0
    }
}

/// `true` when `inst` leaves every flag as it is and does not read flags.
pub(super) fn ignores_flags(inst: &VmirInst) -> bool {
    flag_effect(inst) == (0, 0) && !matches!(inst, VmirInst::InlineAsm { .. })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ex_af_tracks_active_and_background_flag_banks_separately() {
        // Case 1: `sla a'` followed by `CondJump(NC)` where taken arm switches `ex af, af'`,
        // clobbers Main F (`xor`), switches back `ex af, af'`, and next block overwrites `Alt F`.
        // Active bank `SZ`/`PV` must be dead after `sla a'` (only `C` is read by `CondJump(NC)`).
        let mut f = VmirFunction::new(0, "t1", "t1");
        let a_alt = f.new_vreg(RegClass::Fixed8(PhysReg8::AAlt));
        let a_main = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
        f.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![VmirInst::Shift8 {
                    op: ShiftOp::Sla,
                    dst: a_alt,
                    src: a_alt,
                }],
                term: VmirTerm::CondJump {
                    cond: Cond::NC,
                    then_bb: VBlockId(2),
                    else_bb: VBlockId(1),
                },
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: vec![
                    VmirInst::ExAf,
                    VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(a_main),
                        lhs: a_main,
                        rhs: VOp8::Imm(1),
                    },
                    VmirInst::ExAf,
                ],
                term: VmirTerm::Jump(VBlockId(2)),
            },
            VmirBlock {
                id: VBlockId(2),
                label: None,
                insts: vec![VmirInst::Shift8 {
                    op: ShiftOp::Sla,
                    dst: a_alt,
                    src: a_alt,
                }],
                term: VmirTerm::Ret {
                    cond: None,
                    vals: Vec::new(),
                },
            },
        ];
        let vcfg = VmirCfg::build(&f);
        let fl = FlagLiveness::build(&f, &vcfg);
        assert!(fl.pv_dead_after(&f, &vcfg, 0, 0));
        assert!(fl.szp_dead_after(&f, &vcfg, 0, 0));
        assert!(!fl.dead_after(&f, &vcfg, 0, 0));

        // Case 2: if bb2 reads `Z` without overwriting `Alt F`, `ex af, af' ... ex af, af'` in
        // bb1 preserves `Alt F` in the background bank, so `szp_dead_after` MUST be false!
        f.blocks[2].insts.clear();
        f.blocks[2].term = VmirTerm::Ret {
            cond: Some(Cond::Z),
            vals: Vec::new(),
        };
        let vcfg2 = VmirCfg::build(&f);
        let fl2 = FlagLiveness::build(&f, &vcfg2);
        assert!(!fl2.szp_dead_after(&f, &vcfg2, 0, 0));
        assert!(fl2.pv_dead_after(&f, &vcfg2, 0, 0));
    }
}
