use super::*;

fn mk_bb(id: u32, insts: Vec<VmirInst>, term: VmirTerm) -> VmirBlock {
    VmirBlock {
        id: VBlockId(id),
        label: None,
        insts,
        term,
    }
}
fn m8(dst: VReg, src: VReg) -> VmirInst {
    VmirInst::Mov8 { dst, src }
}
fn m16(dst: VReg, src: VReg) -> VmirInst {
    VmirInst::Mov16 { dst, src }
}
fn c8(dst: VReg, val: u8) -> VmirInst {
    VmirInst::Const8 { dst, val }
}
fn c16(dst: VReg, addr: u16) -> VmirInst {
    VmirInst::Const16 {
        dst,
        val: SymExpr::Addr(addr),
    }
}
fn add16(dst: VReg, lhs: VReg, rhs: VReg) -> VmirInst {
    VmirInst::Add16 { dst, lhs, rhs }
}
fn sf8(slot: FrameSlotId, src: VReg) -> VmirInst {
    VmirInst::StoreFrame8 {
        slot,
        offset: 0,
        src,
    }
}
fn ret_void() -> VmirTerm {
    VmirTerm::Ret {
        cond: None,
        vals: Vec::new(),
    }
}

#[test]
fn chains_consecutive_const_stores_and_loads_onto_hl_cursor() {
    let mut f = VmirFunction::new(0, "chain_demo", "chain_demo");
    let [a0, a1, a2, c0, c1] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    let [r0, r1, r2] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
    let g = |n: &str, o: i16| SymExpr::SymOffset(n.into(), o);
    f.blocks.push(mk_bb(
        0,
        vec![
            VmirInst::LoadMem8 {
                dst: a0,
                addr: g("__aun_vmir_g0", 0),
            },
            m8(r0, a0),
            VmirInst::LoadMem8 {
                dst: a1,
                addr: g("__aun_vmir_g0", 1),
            },
            m8(r1, a1),
            VmirInst::LoadMem8 {
                dst: a2,
                addr: g("__aun_vmir_g0", 2),
            },
            m8(r2, a2),
            c8(c0, 0x11),
            VmirInst::StoreMem8 {
                addr: g("__aun_vmir_g1", 0),
                src: c0,
            },
            c8(c1, 0x22),
            VmirInst::StoreMem8 {
                addr: g("__aun_vmir_g1", 1),
                src: c1,
            },
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(r0, PhysLoc::Reg8(PhysReg8::A))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f, false);
    let insts = &f.blocks[0].insts;
    assert!(
        !insts
            .iter()
            .any(|i| matches!(i, VmirInst::LoadMem8 { .. } | VmirInst::StoreMem8 { .. })),
        "expected all adjacent LoadMem8/StoreMem8 to chain onto HL: {insts:#?}"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(i, VmirInst::LoadInd8 { .. }))
            .count(),
        3
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(
                i,
                VmirInst::StoreInd8 {
                    src: VOp8::Imm(_),
                    ..
                }
            ))
            .count(),
        2
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(i, VmirInst::Inc16 { .. }))
            .count(),
        3
    );
}

#[test]
fn forwards_short_window_store_to_load_and_kills_dead_frame_store() {
    let mut f = VmirFunction::new(0, "fwd_demo", "fwd_demo");
    let s0 = f.new_frame_slot(1, FrameSlotKind::Local(0), "s0", false);
    let [v_in, v_in2, v_ld] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    f.blocks.push(mk_bb(
        0,
        vec![
            c8(v_in, 5),
            sf8(s0, v_in),
            c8(v_in2, 9),
            sf8(s0, v_in2),
            VmirInst::LoadFrame8 {
                dst: v_ld,
                slot: s0,
                offset: 0,
            },
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(v_ld, PhysLoc::Reg8(PhysReg8::A))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f, false);
    let insts = &f.blocks[0].insts;
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(i, VmirInst::StoreFrame8 { .. }))
            .count(),
        1,
        "first overwritten StoreFrame8 must be eliminated: {insts:#?}"
    );
    assert!(
        !insts
            .iter()
            .any(|i| matches!(i, VmirInst::LoadFrame8 { .. })),
        "immediate LoadFrame8 must be forwarded from StoreFrame8: {insts:#?}"
    );
}

#[test]
fn hoists_loop_invariant_add16_stride_and_deduplicates() {
    let mut f = VmirFunction::new(0, "stride_licm", "stride_licm");
    let [p0, p1] = std::array::from_fn(|_| f.new_vreg(RegClass::Ptr16));
    let cnt = f.new_vreg(RegClass::B8);
    let [c0, c1] = std::array::from_fn(|_| f.new_vreg(RegClass::BcDe16));
    let acc = f.new_vreg(RegClass::Acc8);
    f.blocks.push(mk_bb(
        0,
        vec![
            VmirInst::Const16 {
                dst: p0,
                val: SymExpr::Sym("__aun_vmir_g0".into()),
            },
            VmirInst::Const16 {
                dst: p1,
                val: SymExpr::Sym("__aun_vmir_g1".into()),
            },
            c8(cnt, 6),
        ],
        VmirTerm::Jump(VBlockId(1)),
    ));
    f.blocks.push(mk_bb(
        1,
        vec![
            VmirInst::LoadInd8 {
                dst: acc,
                base: p0,
                disp: 0,
            },
            VmirInst::StoreInd8 {
                base: p1,
                disp: 0,
                src: VOp8::VReg(acc),
            },
            c16(c0, 5),
            add16(p0, p0, c0),
            c16(c1, 5),
            add16(p1, p1, c1),
        ],
        VmirTerm::Djnz {
            counter_in: cnt,
            counter_out: cnt,
            target: VBlockId(1),
            fallthrough: VBlockId(2),
        },
    ));
    f.blocks.push(mk_bb(2, Vec::new(), ret_void()));

    optimize_vmir_pre_alloc(&mut f, false);
    verify::verify_vmir(&f, false).expect("post-LICM verify");
    assert!(
        !f.blocks[1].insts.iter().any(|i| matches!(
            i,
            VmirInst::Const16 {
                val: SymExpr::Addr(5),
                ..
            }
        )),
        "stride Const16(5) must be hoisted out of loop bb1: {:#?}",
        f.blocks[1].insts
    );
    assert_eq!(
        f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(
                i,
                VmirInst::Const16 {
                    val: SymExpr::Addr(5),
                    ..
                }
            ))
            .count(),
        1,
        "duplicate loop strides must deduplicate into one preheader Const16: {:#?}",
        f.blocks[0].insts
    );
}

#[test]
fn canonicalizes_commutative_add16_const_lhs_to_bcde_rhs() {
    let mut f = VmirFunction::new(0, "add16_comm", "add16_comm");
    let row_init = f.new_vreg(RegClass::Any16);
    let [h_param, c_param, b_param] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
    f.entry_params.extend([
        (row_init, PhysLoc::Reg16(PhysReg16::HL)),
        (h_param, PhysLoc::Reg8(PhysReg8::E)),
        (c_param, PhysLoc::Reg8(PhysReg8::C)),
        (b_param, PhysLoc::Reg8(PhysReg8::B)),
    ]);
    let s_h = f.new_frame_slot(1, FrameSlotKind::Local(1), "h", false);
    let s_c = f.new_frame_slot(1, FrameSlotKind::Local(2), "c", false);
    let s_b = f.new_frame_slot(1, FrameSlotKind::Local(3), "b", false);
    let [a_h, a_c, a_b] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    let v_c000 = f.new_vreg(RegClass::Any16);
    let out = f.new_vreg(RegClass::Ptr16);
    let r_idx = f.new_vreg(RegClass::BcDe16);
    f.blocks.push(mk_bb(
        0,
        vec![
            m8(a_h, h_param),
            sf8(s_h, a_h),
            m8(a_c, c_param),
            sf8(s_c, a_c),
            m8(a_b, b_param),
            sf8(s_b, a_b),
            c16(v_c000, 0xC000),
            m16(out, v_c000),
            m16(r_idx, row_init),
            add16(out, out, r_idx),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(out, PhysLoc::Reg16(PhysReg16::HL))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f, true);
    verify::verify_vmir(&f, false).expect("post-canon verify");
    let mut cfg = super::regalloc::RegAllocConfig::main_only(true, false);
    cfg.save_ix_if_used = true;
    cfg.save_iy_if_used = true;
    super::regalloc::allocate_vregs(&mut f, &cfg).expect("alloc ok");
    assert!(
        !f.save_ix && !f.save_iy,
        "commuted Add16 must avoid IX/IY: {:?}",
        f.allocated
    );
}

#[test]
fn does_not_hoist_const16_across_call() {
    let mut f = VmirFunction::new(0, "no_licm_call", "no_licm_call");
    let p = f.new_vreg(RegClass::Ptr16);
    let cnt = f.new_vreg(RegClass::B8);
    let c = f.new_vreg(RegClass::BcDe16);
    f.blocks.push(mk_bb(
        0,
        vec![c16(p, 0xC000), c8(cnt, 4)],
        VmirTerm::Jump(VBlockId(1)),
    ));
    f.blocks.push(mk_bb(
        1,
        vec![
            VmirInst::Call {
                target: "side_fx".into(),
                args: Vec::new(),
                rets: Vec::new(),
                clobbers: RegMask::MAIN_CALLER_SAVED,
            },
            c16(c, 5),
            add16(p, p, c),
        ],
        VmirTerm::Djnz {
            counter_in: cnt,
            counter_out: cnt,
            target: VBlockId(1),
            fallthrough: VBlockId(2),
        },
    ));
    f.blocks.push(mk_bb(2, Vec::new(), ret_void()));
    optimize_vmir_pre_alloc(&mut f, false);
    assert!(
        f.blocks[1].insts.iter().any(|i| matches!(
            i,
            VmirInst::Const16 {
                val: SymExpr::Addr(5),
                ..
            }
        )),
        "Const16 stride must not hoist across a loop containing a Call"
    );
}

#[test]
fn issue823_depth2_hl_cursor_and_commuted_base_avoid_ix_iy_save() {
    let mut f = VmirFunction::new(0, "fill_split_live_ptr", "fill_split_live_ptr");
    let row_init = f.new_vreg(RegClass::Any16);
    let [h_p, full_p, trail_p, r_cnt] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
    f.entry_params.extend([
        (row_init, PhysLoc::Reg16(PhysReg16::HL)),
        (h_p, PhysLoc::Reg8(PhysReg8::E)),
        (full_p, PhysLoc::Reg8(PhysReg8::C)),
        (trail_p, PhysLoc::Reg8(PhysReg8::B)),
    ]);
    let [v_c000, row] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
    let [row_base, p, row_tmp] = std::array::from_fn(|_| f.new_vreg(RegClass::Ptr16));
    let [r_idx, stride80] = std::array::from_fn(|_| f.new_vreg(RegClass::BcDe16));
    let [x1, x2] = std::array::from_fn(|_| f.new_vreg(RegClass::B8));
    let a_cmp = f.new_vreg(RegClass::Acc8);
    let vstore = |imm: u8| {
        vec![
            VmirInst::VolatileBegin,
            VmirInst::StoreInd8 {
                base: p,
                disp: 0,
                src: VOp8::Imm(imm),
            },
            VmirInst::VolatileEnd,
            VmirInst::Inc16 { dst: p, src: p },
        ]
    };
    f.blocks.push(mk_bb(
        0,
        vec![
            c16(v_c000, 0xC000),
            m16(row_base, v_c000),
            m16(r_idx, row_init),
            add16(row_base, row_base, r_idx),
            m16(row, row_base),
            c8(r_cnt, 0),
        ],
        VmirTerm::Jump(VBlockId(1)),
    ));
    f.blocks.push(mk_bb(
        1,
        vec![
            m8(a_cmp, r_cnt),
            VmirInst::Alu8 {
                op: AluOp8::Cp,
                dst: None,
                lhs: a_cmp,
                rhs: VOp8::VReg(h_p),
            },
        ],
        VmirTerm::CondJump {
            cond: Cond::C,
            then_bb: VBlockId(2),
            else_bb: VBlockId(7),
        },
    ));
    f.blocks.push(mk_bb(
        2,
        vec![m16(p, row), m8(x1, full_p)],
        VmirTerm::Jump(VBlockId(3)),
    ));
    f.blocks.push(mk_bb(
        3,
        vstore(0xFF),
        VmirTerm::Djnz {
            counter_in: x1,
            counter_out: x1,
            target: VBlockId(3),
            fallthrough: VBlockId(4),
        },
    ));
    let mut b4 = vstore(0x55);
    b4.push(m8(x2, trail_p));
    f.blocks.push(mk_bb(4, b4, VmirTerm::Jump(VBlockId(5))));
    f.blocks.push(mk_bb(
        5,
        vstore(0xAA),
        VmirTerm::Djnz {
            counter_in: x2,
            counter_out: x2,
            target: VBlockId(5),
            fallthrough: VBlockId(6),
        },
    ));
    f.blocks.push(mk_bb(
        6,
        vec![
            m16(row_tmp, row),
            c16(stride80, 80),
            add16(row_tmp, row_tmp, stride80),
            m16(row, row_tmp),
            VmirInst::Inc8 {
                dst: r_cnt,
                src: r_cnt,
            },
        ],
        VmirTerm::Jump(VBlockId(1)),
    ));
    f.blocks.push(mk_bb(7, Vec::new(), ret_void()));

    optimize_vmir_pre_alloc(&mut f, true);
    let mut cfg = super::regalloc::RegAllocConfig::main_only(true, false);
    cfg.save_ix_if_used = true;
    cfg.save_iy_if_used = true;
    super::regalloc::allocate_vregs(&mut f, &cfg).expect("alloc ok");
    assert!(
        !f.save_ix && !f.save_iy,
        "issue #823 must avoid IX/IY: {:?}",
        f.allocated
    );
    assert_eq!(f.allocated.get(&p), Some(&PhysLoc::Reg16(PhysReg16::HL)));
}

#[test]
fn folds_pair_join_split_ping_pong_frame_relay_and_hl_rhs_add16() {
    // 1. PairJoin -> PairSplit folds to Mov8s and drops dead PairJoin.
    let mut f = VmirFunction::new(0, "pjs", "pjs");
    let [hi, lo, h2, l2] = std::array::from_fn(|_| f.new_vreg(RegClass::Gpr8));
    let p = f.new_vreg(RegClass::Gpr16);
    f.blocks.push(mk_bb(
        0,
        vec![
            c8(hi, 1),
            c8(lo, 2),
            VmirInst::PairJoin { dst: p, hi, lo },
            VmirInst::PairSplit {
                hi: h2,
                lo: l2,
                src: p,
            },
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(l2, PhysLoc::Reg8(PhysReg8::A))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f, false);
    assert!(
        !f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::PairJoin { .. } | VmirInst::PairSplit { .. }))
    );

    // 2. Mov16 ping-pong & single-load StoreFrame -> LoadFrame -> StoreFrame relay.
    let mut f2 = VmirFunction::new(0, "relay", "relay");
    let s1 = f2.new_frame_slot(2, FrameSlotKind::Local(0), "s1", false);
    let s2 = f2.new_frame_slot(2, FrameSlotKind::Local(1), "s2", false);
    let [r1, r2, y] = std::array::from_fn(|_| f2.new_vreg(RegClass::Any16));
    f2.blocks.push(mk_bb(
        0,
        vec![
            c16(r1, 0x1234),
            m16(r2, r1),
            m16(r1, r2),
            VmirInst::StoreFrame16 {
                slot: s1,
                offset: 0,
                src: r1,
            },
            VmirInst::LoadFrame16 {
                dst: y,
                slot: s1,
                offset: 0,
            },
            VmirInst::StoreFrame16 {
                slot: s2,
                offset: 0,
                src: y,
            },
        ],
        ret_void(),
    ));
    optimize_vmir_pre_alloc(&mut f2, false);
    assert_eq!(
        f2.blocks[0].insts,
        vec![
            c16(r1, 0x1234),
            VmirInst::StoreFrame16 {
                slot: s2,
                offset: 0,
                src: r1
            }
        ]
    );

    // 3. Commute Add16 when rhs comes from an HL-producing Add16.
    let mut f3 = VmirFunction::new(0, "hl_rhs", "hl_rhs");
    let base = f3.new_vreg(RegClass::Any16);
    let idx = f3.new_vreg(RegClass::Hl16);
    let out = f3.new_vreg(RegClass::Ptr16);
    let rv = f3.new_vreg(RegClass::BcDe16);
    f3.entry_params.extend([
        (base, PhysLoc::Reg16(PhysReg16::DE)),
        (idx, PhysLoc::Reg16(PhysReg16::HL)),
    ]);
    f3.blocks.push(mk_bb(
        0,
        vec![
            add16(idx, idx, idx),
            m16(out, base),
            m16(rv, idx),
            add16(out, out, rv),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(out, PhysLoc::Reg16(PhysReg16::HL))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f3, false);
    verify::verify_vmir(&f3, false).expect("hl_rhs verify");
    assert!(
        f3.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Mov16 { dst, src } if *dst == out && *src == idx)),
        "expected idx (HL producer) commuted onto Add16 lhs: {:#?}",
        f3.blocks[0].insts
    );
}
