//! #466 / #475 / #480 / #537: Intra-BB constant, shift, extension, `r15 + imm`,
//! and ROM symbol tracking on typed [`Pi32Inst`].

use crate::lir::{AluRhs, BinOp, Gpr, MemWidth, Pi32Inst};

pub(super) fn const_reg_tracking(insts: &mut Vec<Pi32Inst>) {
    let mut out: Vec<Pi32Inst> = Vec::with_capacity(insts.len());
    let mut reg_const: [Option<u32>; 16] = [None; 16];
    let mut reg_shift: [Option<(usize, u8)>; 16] = [None; 16];
    let mut reg_ext_from: [Option<(usize, MemWidth, bool)>; 16] = [None; 16];
    let mut reg_r15_add: [Option<u32>; 16] = [None; 16];
    let mut reg_sym: [Option<String>; 16] = std::array::from_fn(|_| None);
    let mut pred_depth = 0usize;

    let clear_all = |rc: &mut [Option<u32>; 16],
                     rs: &mut [Option<(usize, u8)>; 16],
                     re: &mut [Option<(usize, MemWidth, bool)>; 16],
                     ra: &mut [Option<u32>; 16],
                     ry: &mut [Option<String>; 16]| {
        *rc = [None; 16];
        *rs = [None; 16];
        *re = [None; 16];
        *ra = [None; 16];
        for s in ry.iter_mut() {
            *s = None;
        }
    };

    let inv_mask = |mask: u16,
                    rc: &mut [Option<u32>; 16],
                    rs: &mut [Option<(usize, u8)>; 16],
                    re: &mut [Option<(usize, MemWidth, bool)>; 16],
                    ra: &mut [Option<u32>; 16],
                    ry: &mut [Option<String>; 16]| {
        for rn in 0..16 {
            if mask & (1u16 << rn) == 0 {
                continue;
            }
            rc[rn] = None;
            rs[rn] = None;
            re[rn] = None;
            ra[rn] = None;
            ry[rn] = None;
            if rn == 15 {
                *ra = [None; 16];
            }
            for s in rs.iter_mut() {
                if s.is_some_and(|(src, _)| src == rn) {
                    *s = None;
                }
            }
            for e in re.iter_mut() {
                if e.is_some_and(|(src, _, _)| src == rn) {
                    *e = None;
                }
            }
        }
    };

    for inst in insts.iter() {
        if inst.is_trivia() {
            out.push(inst.clone());
            continue;
        }
        if matches!(inst, Pi32Inst::PredEnd) {
            pred_depth = pred_depth.saturating_sub(1);
            out.push(inst.clone());
            continue;
        }
        if matches!(inst, Pi32Inst::PredBegin { .. }) {
            pred_depth += 1;
            out.push(inst.clone());
            continue;
        }
        if pred_depth > 0 {
            let wm = inst.writes_mask();
            if inst.is_control() || matches!(inst, Pi32Inst::Raw(_)) {
                clear_all(
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
            } else {
                inv_mask(
                    wm,
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
            }
            out.push(inst.clone());
            continue;
        }

        if inst.is_control() || matches!(inst, Pi32Inst::Raw(_)) {
            clear_all(
                &mut reg_const,
                &mut reg_shift,
                &mut reg_ext_from,
                &mut reg_r15_add,
                &mut reg_sym,
            );
            out.push(inst.clone());
            continue;
        }

        // Plain stores and memory RMWs leave all GPRs intact except a post-increment base.
        if matches!(inst, Pi32Inst::Store { .. } | Pi32Inst::MemRmw { .. }) {
            if let Some(pn) = inst.post_inc_base() {
                inv_mask(
                    pn.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
            }
            out.push(inst.clone());
            continue;
        }

        match inst {
            Pi32Inst::LoadImm { dst, imm } if u32::try_from(*imm).is_ok() => {
                let imm = *imm as u32;
                let rn = dst.idx();
                if reg_const[rn] == Some(imm) {
                    continue;
                }
                inv_mask(
                    dst.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
                reg_const[rn] = Some(imm);
            }
            Pi32Inst::BinAlu {
                dst,
                lhs: Gpr::R15,
                op: BinOp::Add,
                rhs: AluRhs::Imm(off),
            } if *dst != Gpr::R15 && *off >= 0 => {
                let off = *off as u32;
                let rn = dst.idx();
                if reg_r15_add[rn] == Some(off) {
                    continue;
                }
                inv_mask(
                    dst.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
                reg_r15_add[rn] = Some(off);
            }
            Pi32Inst::LoadSym { dst, sym } if sym.starts_with("__aun_ro_") => {
                let rn = dst.idx();
                if reg_sym[rn].as_deref() == Some(sym.as_str()) {
                    continue;
                }
                inv_mask(
                    dst.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
                reg_sym[rn] = Some(sym.clone());
            }
            Pi32Inst::Mov { dst, src } => {
                let rn = dst.idx();
                let sn = src.idx();
                let sc = reg_const[sn];
                let ss = reg_shift[sn];
                let se = if rn == sn { None } else { reg_ext_from[sn] };
                let sa = reg_r15_add[sn];
                let sy = reg_sym[sn].clone();
                inv_mask(
                    dst.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
                reg_const[rn] = sc;
                reg_shift[rn] = ss;
                reg_ext_from[rn] = se;
                reg_r15_add[rn] = sa;
                reg_sym[rn] = sy;
            }
            Pi32Inst::BinAlu {
                dst,
                lhs,
                op: BinOp::Shl,
                rhs: AluRhs::Imm(sh),
            } if *dst != *lhs && (0..=255).contains(sh) => {
                let rn = dst.idx();
                let sn = lhs.idx();
                let sh = *sh as u8;
                if reg_shift[rn] == Some((sn, sh)) {
                    continue;
                }
                inv_mask(
                    dst.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
                reg_shift[rn] = Some((sn, sh));
            }
            Pi32Inst::Ext {
                dst,
                src,
                width,
                signed,
            } if *dst != *src => {
                let rn = dst.idx();
                let sn = src.idx();
                if reg_ext_from[rn] == Some((sn, *width, *signed)) {
                    continue;
                }
                inv_mask(
                    dst.mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
                reg_ext_from[rn] = Some((sn, *width, *signed));
            }
            _ => {
                inv_mask(
                    inst.writes_mask(),
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
            }
        }

        out.push(inst.clone());
    }

    *insts = out;
}
