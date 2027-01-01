//! Pre-coloring ABI boundary, operand register-class, and two-address normalization.

use super::super::liveness::{VmirCfg, VmirLiveness};
use super::super::*;
use super::AllocStrategy;
use super::{RegAllocConfig, fixed_class_for, is_acc_class};

fn tighten_class(func: &mut VmirFunction, v: VReg, req: RegClass) {
    let info = &mut func.vregs[v.0 as usize];
    if let Some(inter) = info.class.intersect(req) {
        info.class = inter;
    }
}

/// Tightens every instruction operand's [`RegClass`] to satisfy Z80 hardware encoding rules,
/// inserting `Mov8`/`Mov16` decouplers whenever an instruction requires a class disjoint from
/// the operand's existing class (e.g. `Index16` vs `Gpr16` on a pointer also split or copied).
pub(super) fn enforce_inst_operand_classes(func: &mut VmirFunction, cfg: &RegAllocConfig) {
    let mut updates: Vec<(VReg, RegClass)> = Vec::new();
    let mut port_updates: Vec<(VReg, RegClass)> = Vec::new();
    let mut store_ind16_srcs: Vec<(VReg, VReg, i8)> = Vec::new();
    for &(v, loc) in &func.entry_params {
        match loc {
            PhysLoc::Reg8(r) => updates.push((v, RegClass::Fixed8(r))),
            PhysLoc::Reg16(r) => updates.push((v, RegClass::Fixed16(r))),
            PhysLoc::Frame(_) => {}
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match *inst {
                VmirInst::Alu8 { dst, lhs, rhs, .. } => {
                    updates.push((lhs, RegClass::Acc8));
                    if let Some(d) = dst {
                        updates.push((d, RegClass::Acc8));
                    }
                    match rhs {
                        VOp8::VReg(rv)
                            if rv != lhs && !is_acc_class(func.vregs[rv.0 as usize].class) =>
                        {
                            updates.push((rv, RegClass::Gpr8));
                        }
                        VOp8::Ind { base, disp } => {
                            updates.push((
                                base,
                                if disp != 0 {
                                    RegClass::Index16
                                } else {
                                    RegClass::Ptr16
                                },
                            ));
                        }
                        _ => {}
                    }
                }
                VmirInst::Neg { dst, src }
                | VmirInst::Cpl { dst, src }
                | VmirInst::Rlca { dst, src }
                | VmirInst::Rrca { dst, src }
                | VmirInst::Rla { dst, src }
                | VmirInst::Rra { dst, src } => {
                    updates.push((dst, RegClass::Acc8));
                    updates.push((src, RegClass::Acc8));
                }
                VmirInst::LoadFrame8 { dst, .. }
                | VmirInst::LoadMem8 { dst, .. }
                | VmirInst::PortIn { dst, .. } => updates.push((dst, RegClass::Acc8)),
                VmirInst::StoreFrame8 { src, .. }
                | VmirInst::StoreMem8 { src, .. }
                | VmirInst::PushByte8(src)
                | VmirInst::PortOut { src, .. } => updates.push((src, RegClass::Acc8)),
                VmirInst::PortInReg { port, dst } => {
                    port_updates.push((dst, RegClass::Acc8));
                    port_updates.push((port, RegClass::Fixed8(PhysReg8::C)));
                }
                VmirInst::PortOutReg { port, src } => {
                    port_updates.push((src, RegClass::Acc8));
                    port_updates.push((port, RegClass::Fixed8(PhysReg8::C)));
                }
                VmirInst::LoadInd8 { dst, base, disp } => {
                    if disp != 0 {
                        updates.push((base, RegClass::Index16));
                    } else if is_acc_class(func.vregs[dst.0 as usize].class)
                        || matches!(
                            func.vregs[base.0 as usize].class,
                            RegClass::Fixed16(
                                PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt
                            )
                        )
                    {
                        // `(bc)` / `(de)` are legal when dst is `A`/`A'`.
                        updates.push((base, RegClass::Any16));
                    } else {
                        updates.push((base, RegClass::Ptr16));
                    }
                }
                VmirInst::StoreInd8 { base, disp, src } => {
                    if disp != 0 {
                        updates.push((base, RegClass::Index16));
                    } else {
                        let is_acc_src = matches!(
                            src,
                            VOp8::VReg(v) if is_acc_class(func.vregs[v.0 as usize].class)
                        );
                        if !is_acc_src {
                            updates.push((base, RegClass::Ptr16));
                        }
                    }
                }
                VmirInst::LoadInd16 { dst, base, disp } => {
                    updates.push((dst, RegClass::Gpr16));
                    updates.push((
                        base,
                        if disp != 0 {
                            RegClass::Index16
                        } else {
                            RegClass::Ptr16
                        },
                    ));
                }
                VmirInst::StoreInd16 { base, disp, src } => {
                    updates.push((
                        base,
                        if disp != 0 {
                            RegClass::Index16
                        } else {
                            RegClass::Ptr16
                        },
                    ));
                    store_ind16_srcs.push((base, src, disp));
                }
                VmirInst::Add16 { dst, lhs, rhs } => {
                    let dst_cls = if cfg.has_index_regs {
                        RegClass::Ptr16
                    } else {
                        RegClass::Hl16
                    };
                    updates.push((dst, dst_cls));
                    updates.push((lhs, dst_cls));
                    if rhs != lhs {
                        updates.push((rhs, RegClass::BcDe16));
                    } else {
                        updates.push((rhs, dst_cls));
                    }
                }
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    updates.push((dst, RegClass::Hl16));
                    updates.push((lhs, RegClass::Hl16));
                    if rhs != lhs {
                        updates.push((rhs, RegClass::BcDe16));
                    } else {
                        updates.push((rhs, RegClass::Hl16));
                    }
                }
                VmirInst::Bit {
                    target: VOp8::Ind { base, disp },
                    ..
                }
                | VmirInst::RmwInd { base, disp, .. } => {
                    updates.push((
                        base,
                        if disp != 0 {
                            RegClass::Index16
                        } else {
                            RegClass::Ptr16
                        },
                    ));
                }
                VmirInst::PairSplit { src, .. } => updates.push((src, RegClass::Gpr16)),
                VmirInst::PairJoin { dst, .. } => updates.push((dst, RegClass::Gpr16)),
                _ => {}
            }
        }
        if let VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } = bb.term
        {
            updates.push((counter_in, RegClass::B8));
            updates.push((counter_out, RegClass::B8));
        }
        if let VmirTerm::JpInd(v) = bb.term {
            updates.push((v, RegClass::Ptr16));
        }
    }
    for (v, req) in updates {
        tighten_class(func, v, req);
    }
    for (v, req) in port_updates {
        tighten_class(func, v, req);
    }
    for (base, src, disp) in store_ind16_srcs {
        let base_is_index = disp != 0
            || matches!(
                func.vregs[base.0 as usize].class,
                RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
            );
        tighten_class(
            func,
            src,
            if base_is_index {
                RegClass::Gpr16
            } else {
                RegClass::BcDe16
            },
        );
    }

    // Decouple any operand whose tightened class is still disjoint from an instruction's required
    // class (e.g. a struct pointer used both in `(ix+d)` and in `PairSplit`/`StoreInd16`).
    let nb = func.blocks.len();
    for bi in 0..nb {
        let needs_fix = func.blocks[bi].insts.iter().any(|inst| match *inst {
            VmirInst::Alu8 {
                lhs,
                rhs: VOp8::VReg(rv),
                ..
            } if rv != lhs && is_acc_class(func.vregs[rv.0 as usize].class) => true,
            VmirInst::LoadInd8 { base, disp, .. } if disp != 0 => func.vregs[base.0 as usize]
                .class
                .intersect(RegClass::Index16)
                .is_none(),
            VmirInst::StoreInd8 { base, disp, .. } if disp != 0 => func.vregs[base.0 as usize]
                .class
                .intersect(RegClass::Index16)
                .is_none(),
            VmirInst::Bit {
                target: VOp8::Ind { base, disp },
                ..
            }
            | VmirInst::RmwInd { base, disp, .. } => {
                let req = if disp != 0 {
                    RegClass::Index16
                } else {
                    RegClass::Ptr16
                };
                func.vregs[base.0 as usize].class.intersect(req).is_none()
            }
            VmirInst::LoadInd16 { dst, base, disp } => {
                let base_req = if disp != 0 {
                    RegClass::Index16
                } else {
                    RegClass::Ptr16
                };
                func.vregs[base.0 as usize]
                    .class
                    .intersect(base_req)
                    .is_none()
                    || func.vregs[dst.0 as usize]
                        .class
                        .intersect(RegClass::Gpr16)
                        .is_none()
            }
            VmirInst::StoreInd16 { base, disp, src } => {
                let base_req = if disp != 0 {
                    RegClass::Index16
                } else {
                    RegClass::Ptr16
                };
                let base_needs = func.vregs[base.0 as usize]
                    .class
                    .intersect(base_req)
                    .is_none();
                let base_is_index = disp != 0
                    || (!base_needs
                        && matches!(
                            func.vregs[base.0 as usize].class,
                            RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
                        ));
                let src_req = if base_is_index {
                    RegClass::Gpr16
                } else {
                    RegClass::BcDe16
                };
                base_needs
                    || func.vregs[src.0 as usize]
                        .class
                        .intersect(src_req)
                        .is_none()
                    || (!base_is_index && src == base)
            }
            VmirInst::PairSplit { src, .. } => func.vregs[src.0 as usize]
                .class
                .intersect(RegClass::Gpr16)
                .is_none(),
            VmirInst::PortInReg { port, dst } => {
                func.vregs[port.0 as usize]
                    .class
                    .intersect(RegClass::Fixed8(PhysReg8::C))
                    .is_none()
                    || func.vregs[dst.0 as usize]
                        .class
                        .intersect(RegClass::Acc8)
                        .is_none()
            }
            VmirInst::PortOutReg { port, src } => {
                func.vregs[port.0 as usize]
                    .class
                    .intersect(RegClass::Fixed8(PhysReg8::C))
                    .is_none()
                    || func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Acc8)
                        .is_none()
            }
            _ => false,
        });
        if !needs_fix {
            continue;
        }
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 2);
        for mut inst in old_insts {
            let mut post_inst: Option<VmirInst> = None;
            match &mut inst {
                VmirInst::Alu8 {
                    lhs,
                    rhs: VOp8::VReg(rv),
                    ..
                } if *rv != *lhs && is_acc_class(func.vregs[rv.0 as usize].class) => {
                    let orig = *rv;
                    let tmp = func.new_vreg(RegClass::Gpr8);
                    new_insts.push(VmirInst::Mov8 {
                        dst: tmp,
                        src: orig,
                    });
                    *rv = tmp;
                }
                VmirInst::LoadInd8 { base, disp, .. } | VmirInst::StoreInd8 { base, disp, .. }
                    if *disp != 0
                        && func.vregs[base.0 as usize]
                            .class
                            .intersect(RegClass::Index16)
                            .is_none() =>
                {
                    let orig = *base;
                    let tmp = func.new_vreg(RegClass::Index16);
                    new_insts.push(VmirInst::Mov16 {
                        dst: tmp,
                        src: orig,
                    });
                    *base = tmp;
                }
                VmirInst::Bit {
                    target: VOp8::Ind { base, disp },
                    ..
                }
                | VmirInst::RmwInd { base, disp, .. } => {
                    let base_req = if *disp != 0 {
                        RegClass::Index16
                    } else {
                        RegClass::Ptr16
                    };
                    if func.vregs[base.0 as usize]
                        .class
                        .intersect(base_req)
                        .is_none()
                    {
                        let orig = *base;
                        let tmp = func.new_vreg(base_req);
                        new_insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: orig,
                        });
                        *base = tmp;
                    }
                }
                VmirInst::LoadInd16 { dst, base, disp } => {
                    let base_req = if *disp != 0 {
                        RegClass::Index16
                    } else {
                        RegClass::Ptr16
                    };
                    if func.vregs[base.0 as usize]
                        .class
                        .intersect(base_req)
                        .is_none()
                    {
                        let orig = *base;
                        let tmp = func.new_vreg(base_req);
                        new_insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: orig,
                        });
                        *base = tmp;
                    }
                    if func.vregs[dst.0 as usize]
                        .class
                        .intersect(RegClass::Gpr16)
                        .is_none()
                    {
                        let orig = *dst;
                        let tmp = func.new_vreg(RegClass::Gpr16);
                        *dst = tmp;
                        post_inst = Some(VmirInst::Mov16 {
                            dst: orig,
                            src: tmp,
                        });
                    }
                }
                VmirInst::StoreInd16 { base, disp, src } => {
                    let base_req = if *disp != 0 {
                        RegClass::Index16
                    } else {
                        RegClass::Ptr16
                    };
                    if func.vregs[base.0 as usize]
                        .class
                        .intersect(base_req)
                        .is_none()
                    {
                        let orig = *base;
                        let tmp = func.new_vreg(base_req);
                        new_insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: orig,
                        });
                        *base = tmp;
                    }
                    let base_is_index = *disp != 0
                        || matches!(
                            func.vregs[base.0 as usize].class,
                            RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
                        );
                    let src_req = if base_is_index {
                        RegClass::Gpr16
                    } else {
                        RegClass::BcDe16
                    };
                    if func.vregs[src.0 as usize]
                        .class
                        .intersect(src_req)
                        .is_none()
                        || (!base_is_index && *src == *base)
                    {
                        let orig = *src;
                        let tmp = func.new_vreg(src_req);
                        new_insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: orig,
                        });
                        *src = tmp;
                    }
                }
                VmirInst::PairSplit { src, .. }
                    if func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Gpr16)
                        .is_none() =>
                {
                    let orig = *src;
                    let tmp = func.new_vreg(RegClass::Gpr16);
                    new_insts.push(VmirInst::Mov16 {
                        dst: tmp,
                        src: orig,
                    });
                    *src = tmp;
                }
                VmirInst::PortInReg { port, dst } => {
                    if func.vregs[port.0 as usize]
                        .class
                        .intersect(RegClass::Fixed8(PhysReg8::C))
                        .is_none()
                    {
                        let orig = *port;
                        let tmp = func.new_vreg(RegClass::Fixed8(PhysReg8::C));
                        new_insts.push(VmirInst::Mov8 {
                            dst: tmp,
                            src: orig,
                        });
                        *port = tmp;
                    }
                    if func.vregs[dst.0 as usize]
                        .class
                        .intersect(RegClass::Acc8)
                        .is_none()
                    {
                        let orig = *dst;
                        let tmp = func.new_vreg(RegClass::Acc8);
                        *dst = tmp;
                        post_inst = Some(VmirInst::Mov8 {
                            dst: orig,
                            src: tmp,
                        });
                    }
                }
                VmirInst::PushByte8(src)
                    if func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Acc8)
                        .is_none() =>
                {
                    let orig = *src;
                    let tmp = func.new_vreg(RegClass::Acc8);
                    new_insts.push(VmirInst::Mov8 {
                        dst: tmp,
                        src: orig,
                    });
                    *src = tmp;
                }
                VmirInst::PortOutReg { port, src } => {
                    if func.vregs[port.0 as usize]
                        .class
                        .intersect(RegClass::Fixed8(PhysReg8::C))
                        .is_none()
                    {
                        let orig = *port;
                        let tmp = func.new_vreg(RegClass::Fixed8(PhysReg8::C));
                        new_insts.push(VmirInst::Mov8 {
                            dst: tmp,
                            src: orig,
                        });
                        *port = tmp;
                    }
                    if func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Acc8)
                        .is_none()
                    {
                        let orig = *src;
                        let tmp = func.new_vreg(RegClass::Acc8);
                        new_insts.push(VmirInst::Mov8 {
                            dst: tmp,
                            src: orig,
                        });
                        *src = tmp;
                    }
                }
                _ => {}
            }
            new_insts.push(inst);
            if let Some(post) = post_inst {
                new_insts.push(post);
            }
        }
        func.blocks[bi].insts = new_insts;
    }
}

fn emit_mov(width: VRegWidth, dst: VReg, src: VReg) -> VmirInst {
    match width {
        VRegWidth::W8 => VmirInst::Mov8 { dst, src },
        VRegWidth::W16 => VmirInst::Mov16 { dst, src },
    }
}

/// Instructions in front of a call searched for the constants it takes.
const MAX_CONSTANT_DIST: usize = 12;

/// Removes the definition of the constant `v` from the end of `insts` and returns it for `dst`.
fn take_constant(insts: &mut Vec<VmirInst>, v: VReg, dst: VReg) -> Option<VmirInst> {
    let from = insts.len().saturating_sub(MAX_CONSTANT_DIST);
    let at = from
        + insts[from..].iter().position(|i| {
            matches!(i, VmirInst::Const8 { dst, .. }
                | VmirInst::ConstHi8 { dst, .. }
                | VmirInst::Const16 { dst, .. } if *dst == v)
        })?;
    if insts[at..]
        .iter()
        .any(|i| matches!(i, VmirInst::VolatileBegin | VmirInst::VolatileEnd))
    {
        return None;
    }
    Some(match insts.remove(at) {
        VmirInst::Const8 { val, .. } => VmirInst::Const8 { dst, val },
        VmirInst::ConstHi8 { addr, .. } => VmirInst::ConstHi8 { dst, addr },
        VmirInst::Const16 { val, .. } => VmirInst::Const16 { dst, val },
        _ => return None,
    })
}

/// Emits copies into argument registers, each after the copies that still read its register.
fn push_copies_in_order(
    insts: &mut Vec<VmirInst>,
    mut copies: Vec<(PhysLoc, Option<PhysLoc>, VmirInst)>,
) {
    while !copies.is_empty() {
        let free = copies.iter().enumerate().position(|(i, (dst, ..))| {
            copies.iter().enumerate().all(|(j, (_, src, _))| {
                i == j || src.is_none_or(|s| !s.mask().intersects(dst.mask()))
            })
        });
        insts.push(copies.remove(free.unwrap_or(0)).2);
    }
}

/// Inserts decoupled fixed-class virtual registers at entry-param, `Call`, `CallInd`,
/// `InlineAsm`, and `Ret` ABI boundaries (with hints on user vregs so coalescing removes
/// zero-cost copies) so values crossing clobbering calls or multi-call sites never get trapped
/// in contradictory fixed-class constraints.
pub(super) fn normalize_abi_boundaries(func: &mut VmirFunction, strategy: &AllocStrategy) {
    // Register in which each value arrives from the caller or a callee.
    let mut homes: HashMap<VReg, PhysLoc> = HashMap::new();
    // Decouple entry parameters into fixed-class entry vregs + initial moves at `bb0` start.
    if !func.entry_params.is_empty() && !func.blocks.is_empty() {
        let mut entry_moves = Vec::new();
        let mut entry_params = std::mem::take(&mut func.entry_params);
        for (v, loc) in &mut entry_params {
            if let Some(fcls) = fixed_class_for(*loc)
                && func.vregs[v.0 as usize].class != fcls
            {
                let orig = *v;
                homes.insert(orig, *loc);
                if func.vregs[orig.0 as usize].hint.is_none() {
                    func.vregs[orig.0 as usize].hint = Some(*loc);
                }
                let tmp = func.new_vreg(fcls);
                entry_moves.push(emit_mov(fcls.width(), orig, tmp));
                *v = tmp;
            }
        }
        func.entry_params = entry_params;
        if !entry_moves.is_empty() {
            let old = std::mem::take(&mut func.blocks[0].insts);
            entry_moves.extend(old);
            func.blocks[0].insts = entry_moves;
        }
    }

    let (uses, defs) = crate::vmir::opt::compute_vreg_use_def_counts(func);
    let nb = func.blocks.len();
    for bi in 0..nb {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            let mut post_moves = Vec::new();
            // Constants go straight into their argument register, after the copies that may still
            // read that register.
            let mut constants: Vec<(PhysLoc, VmirInst)> = Vec::new();
            // Register each copy writes, and the one its source is expected in.
            let mut copies: Vec<(PhysLoc, Option<PhysLoc>, VmirInst)> = Vec::new();
            // Spilled bytes reload through `A`, so its own argument comes after the others.
            let mut into_a = None;
            match &mut inst {
                VmirInst::Call { args, rets, .. }
                | VmirInst::CallInd { args, rets, .. }
                | VmirInst::InlineAsm {
                    uses: args,
                    defs: rets,
                    ..
                } => {
                    for (v, loc) in args.iter_mut() {
                        if let Some(fcls) = fixed_class_for(*loc)
                            && func.vregs[v.0 as usize].class != fcls
                        {
                            let orig = *v;
                            if func.vregs[orig.0 as usize].hint.is_none() {
                                func.vregs[orig.0 as usize].hint = Some(*loc);
                            }
                            let tmp = func.new_vreg(fcls);
                            *v = tmp;
                            let once = |c: &[u32]| c.get(orig.0 as usize) == Some(&1);
                            if strategy.constants_last
                                && once(&uses)
                                && once(&defs)
                                && let Some(c) = take_constant(&mut new_insts, orig, tmp)
                            {
                                constants.push((*loc, c));
                                continue;
                            }
                            let copy = emit_mov(fcls.width(), tmp, orig);
                            if strategy.accumulator_last && *loc == PhysLoc::Reg8(PhysReg8::A) {
                                into_a = Some(copy);
                            } else {
                                copies.push((*loc, homes.get(&orig).copied(), copy));
                            }
                        }
                    }
                    push_copies_in_order(&mut new_insts, copies);
                    new_insts.extend(into_a);
                    for (v, loc) in rets.iter_mut() {
                        if let Some(fcls) = fixed_class_for(*loc)
                            && func.vregs[v.0 as usize].class != fcls
                        {
                            let orig = *v;
                            if func.vregs[orig.0 as usize].hint.is_none() {
                                func.vregs[orig.0 as usize].hint = Some(*loc);
                            }
                            homes.insert(orig, *loc);
                            let tmp = func.new_vreg(fcls);
                            post_moves.push(emit_mov(fcls.width(), orig, tmp));
                            *v = tmp;
                        }
                    }
                }
                _ => {}
            }
            // Halves of one pair stay together, and `A` comes last.
            constants.sort_by_key(|(loc, _)| match loc {
                PhysLoc::Reg8(PhysReg8::A) => usize::MAX,
                PhysLoc::Reg8(r) => *r as usize,
                _ => 0,
            });
            new_insts.extend(constants.into_iter().map(|c| c.1));
            new_insts.push(inst);
            new_insts.extend(post_moves);
        }

        let mut term = std::mem::replace(&mut func.blocks[bi].term, VmirTerm::Unreachable);
        if let VmirTerm::Ret { vals, .. } = &mut term {
            for (v, loc) in vals.iter_mut() {
                if let Some(fcls) = fixed_class_for(*loc)
                    && func.vregs[v.0 as usize].class != fcls
                {
                    let orig = *v;
                    if func.vregs[orig.0 as usize].hint.is_none() {
                        func.vregs[orig.0 as usize].hint = Some(*loc);
                    }
                    let tmp = func.new_vreg(fcls);
                    new_insts.push(emit_mov(fcls.width(), tmp, orig));
                    *v = tmp;
                }
            }
        }
        func.blocks[bi].term = term;
        func.blocks[bi].insts = new_insts;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DjnzAction {
    None,
    CopyIn(RegClass),
    ReplaceDeadOut(RegClass),
    CopyInAndReplaceDeadOut,
    LowerToDec,
}

/// Inserts a copy before any two-address hard-tied instruction (`Alu8`, `Add16`, `AdcHl`, `SbcHl`,
/// `Neg`, `Cpl`, rotates, `Djnz`) whenever `lhs` is still live after the instruction (and `lhs !=
/// dst`) or `lhs` has an incompatible register class with `dst` (or the op's required class), and
/// decouples `dst` whenever its class is disjoint from the op's required class.
/// Also decouples `Add16`/`AdcHl`/`SbcHl` `rhs` when `rhs != lhs` is constrained to `HL`/`IX`/`IY`
/// so Z80 never hits an uncolorable `add ix, hl` or `add hl, ix` conflict.
pub(super) fn normalize_two_address_ops(func: &mut VmirFunction, cfg: &RegAllocConfig) {
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);
    let add16_dst_cls = if cfg.has_index_regs {
        RegClass::Ptr16
    } else {
        RegClass::Hl16
    };

    let nb = func.blocks.len();
    for bi in 0..nb {
        // Compute live-after for every instruction in `bi` via a quick reverse pass.
        let n_insts = func.blocks[bi].insts.len();
        let mut live = liveness.live_out[bi].clone();
        let mut djnz_action = DjnzAction::None;
        if let VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } = func.blocks[bi].term
        {
            let ci = counter_in.0 as usize;
            let co = counter_out.0 as usize;
            let ci_cls = func.vregs[ci].class;
            let co_cls = func.vregs[co].class;
            if let Some(co_eff) = co_cls.intersect(RegClass::B8) {
                let class_conflict = co_eff.intersect(ci_cls).is_none();
                if (ci != co && live.contains(ci)) || class_conflict {
                    djnz_action = DjnzAction::CopyIn(co_eff);
                }
            } else if live.contains(co) {
                djnz_action = DjnzAction::LowerToDec;
            } else if let Some(ci_eff) = ci_cls.intersect(RegClass::B8)
                && !live.contains(ci)
            {
                djnz_action = DjnzAction::ReplaceDeadOut(ci_eff);
            } else {
                djnz_action = DjnzAction::CopyInAndReplaceDeadOut;
            }
            live.remove(co);
            live.insert(ci);
        } else {
            func.blocks[bi].term.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }

        let mut need_pre_copy = vec![false; n_insts];
        let mut need_rhs_copy = vec![false; n_insts];
        let mut need_dst_copy: Vec<Option<RegClass>> = vec![None; n_insts];
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            let hard_req: Option<(VReg, VReg, RegClass)> = match *inst {
                VmirInst::Alu8 {
                    dst: Some(d), lhs, ..
                }
                | VmirInst::Neg { dst: d, src: lhs }
                | VmirInst::Cpl { dst: d, src: lhs }
                | VmirInst::Rlca { dst: d, src: lhs }
                | VmirInst::Rrca { dst: d, src: lhs }
                | VmirInst::Rla { dst: d, src: lhs }
                | VmirInst::Rra { dst: d, src: lhs } => Some((d, lhs, RegClass::Acc8)),
                VmirInst::Add16 { dst: d, lhs, rhs } => {
                    if rhs != lhs
                        && func.vregs[rhs.0 as usize]
                            .class
                            .intersect(RegClass::BcDe16)
                            .is_none()
                    {
                        need_rhs_copy[ii] = true;
                    }
                    Some((d, lhs, add16_dst_cls))
                }
                VmirInst::AdcHl { dst: d, lhs, rhs } | VmirInst::SbcHl { dst: d, lhs, rhs } => {
                    if rhs != lhs
                        && func.vregs[rhs.0 as usize]
                            .class
                            .intersect(RegClass::BcDe16)
                            .is_none()
                    {
                        need_rhs_copy[ii] = true;
                    }
                    Some((d, lhs, RegClass::Hl16))
                }
                _ => None,
            };
            if let Some((d, lhs, req_cls)) = hard_req {
                let di = d.0 as usize;
                let li = lhs.0 as usize;
                let d_inter = func.vregs[di].class.intersect(req_cls);
                if d_inter.is_none() {
                    need_dst_copy[ii] = Some(req_cls);
                }
                let d_eff = d_inter.unwrap_or(req_cls);
                let class_conflict = d_eff.intersect(func.vregs[li].class).is_none();
                if (li != di && live.contains(li)) || class_conflict {
                    need_pre_copy[ii] = true;
                }
            }
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }

        if need_pre_copy.iter().any(|&b| b)
            || need_rhs_copy.iter().any(|&b| b)
            || need_dst_copy.iter().any(Option::is_some)
            || djnz_action != DjnzAction::None
        {
            let old_insts = std::mem::take(&mut func.blocks[bi].insts);
            let mut new_insts = Vec::with_capacity(old_insts.len() + 2);
            for (ii, mut inst) in old_insts.into_iter().enumerate() {
                let mut post_inst: Option<VmirInst> = None;
                if need_pre_copy[ii] {
                    match &mut inst {
                        VmirInst::Alu8 {
                            dst: Some(d), lhs, ..
                        }
                        | VmirInst::Neg { dst: d, src: lhs }
                        | VmirInst::Cpl { dst: d, src: lhs }
                        | VmirInst::Rlca { dst: d, src: lhs }
                        | VmirInst::Rrca { dst: d, src: lhs }
                        | VmirInst::Rla { dst: d, src: lhs }
                        | VmirInst::Rra { dst: d, src: lhs } => {
                            let dcls = func.vregs[d.0 as usize]
                                .class
                                .intersect(RegClass::Acc8)
                                .unwrap_or(RegClass::Acc8);
                            let orig = *lhs;
                            let tmp = func.new_vreg(dcls);
                            new_insts.push(VmirInst::Mov8 {
                                dst: tmp,
                                src: orig,
                            });
                            *lhs = tmp;
                        }
                        VmirInst::Add16 { dst: d, lhs, rhs } => {
                            let dcls = func.vregs[d.0 as usize]
                                .class
                                .intersect(add16_dst_cls)
                                .unwrap_or(add16_dst_cls);
                            let orig = *lhs;
                            let tmp = func.new_vreg(dcls);
                            new_insts.push(VmirInst::Mov16 {
                                dst: tmp,
                                src: orig,
                            });
                            *lhs = tmp;
                            if *rhs == orig {
                                *rhs = tmp;
                            }
                        }
                        VmirInst::AdcHl { dst: d, lhs, rhs }
                        | VmirInst::SbcHl { dst: d, lhs, rhs } => {
                            let dcls = func.vregs[d.0 as usize]
                                .class
                                .intersect(RegClass::Hl16)
                                .unwrap_or(RegClass::Hl16);
                            let orig = *lhs;
                            let tmp = func.new_vreg(dcls);
                            new_insts.push(VmirInst::Mov16 {
                                dst: tmp,
                                src: orig,
                            });
                            *lhs = tmp;
                            if *rhs == orig {
                                *rhs = tmp;
                            }
                        }
                        _ => {}
                    }
                }
                if need_rhs_copy[ii] {
                    match &mut inst {
                        VmirInst::Add16 { rhs, .. }
                        | VmirInst::AdcHl { rhs, .. }
                        | VmirInst::SbcHl { rhs, .. } => {
                            let orig = *rhs;
                            let tmp = func.new_vreg(RegClass::BcDe16);
                            new_insts.push(VmirInst::Mov16 {
                                dst: tmp,
                                src: orig,
                            });
                            *rhs = tmp;
                        }
                        _ => {}
                    }
                }
                if let Some(req_cls) = need_dst_copy[ii] {
                    let dst_slot = match &mut inst {
                        VmirInst::Alu8 { dst: Some(d), .. }
                        | VmirInst::Neg { dst: d, .. }
                        | VmirInst::Cpl { dst: d, .. }
                        | VmirInst::Rlca { dst: d, .. }
                        | VmirInst::Rrca { dst: d, .. }
                        | VmirInst::Rla { dst: d, .. }
                        | VmirInst::Rra { dst: d, .. }
                        | VmirInst::Add16 { dst: d, .. }
                        | VmirInst::AdcHl { dst: d, .. }
                        | VmirInst::SbcHl { dst: d, .. } => Some(d),
                        _ => None,
                    };
                    if let Some(d) = dst_slot {
                        let orig_dst = *d;
                        let tmp = func.new_vreg(req_cls);
                        *d = tmp;
                        post_inst = Some(emit_mov(req_cls.width(), orig_dst, tmp));
                    }
                }
                new_insts.push(inst);
                if let Some(post) = post_inst {
                    new_insts.push(post);
                }
            }
            match djnz_action {
                DjnzAction::None => {}
                DjnzAction::CopyIn(dcls) => {
                    if let VmirTerm::Djnz { counter_in, .. } = func.blocks[bi].term {
                        let tmp = func.new_vreg(dcls);
                        new_insts.push(VmirInst::Mov8 {
                            dst: tmp,
                            src: counter_in,
                        });
                        if let VmirTerm::Djnz { counter_in: ci, .. } = &mut func.blocks[bi].term {
                            *ci = tmp;
                        }
                    }
                }
                DjnzAction::ReplaceDeadOut(dcls) => {
                    let tmp = func.new_vreg(dcls);
                    if let VmirTerm::Djnz {
                        counter_out: co, ..
                    } = &mut func.blocks[bi].term
                    {
                        *co = tmp;
                    }
                }
                DjnzAction::CopyInAndReplaceDeadOut => {
                    if let VmirTerm::Djnz { counter_in, .. } = func.blocks[bi].term {
                        let tmp = func.new_vreg(RegClass::B8);
                        new_insts.push(VmirInst::Mov8 {
                            dst: tmp,
                            src: counter_in,
                        });
                        if let VmirTerm::Djnz {
                            counter_in: ci,
                            counter_out: co,
                            ..
                        } = &mut func.blocks[bi].term
                        {
                            *ci = tmp;
                            *co = tmp;
                        }
                    }
                }
                DjnzAction::LowerToDec => {
                    if let VmirTerm::Djnz {
                        counter_in,
                        counter_out,
                        target,
                        fallthrough,
                    } = func.blocks[bi].term
                    {
                        if counter_in != counter_out {
                            new_insts.push(VmirInst::Mov8 {
                                dst: counter_out,
                                src: counter_in,
                            });
                        }
                        new_insts.push(VmirInst::Dec8 {
                            dst: counter_out,
                            src: counter_out,
                        });
                        func.blocks[bi].term = VmirTerm::CondJump {
                            cond: Cond::NZ,
                            then_bb: target,
                            else_bb: fallthrough,
                        };
                    }
                }
            }
            func.blocks[bi].insts = new_insts;
        }
    }
}
