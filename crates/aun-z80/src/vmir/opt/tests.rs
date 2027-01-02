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
            vals: vec![
                (r0, PhysLoc::Reg8(PhysReg8::A)),
                (r1, PhysLoc::Reg8(PhysReg8::B)),
                (r2, PhysLoc::Reg8(PhysReg8::C)),
            ],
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
                VmirInst::Const16 {
                    val: SymExpr::Addr(0x2211),
                    ..
                } | VmirInst::StoreMem16 { .. }
            ))
            .count(),
        2,
        "adjacent constant bytes store as one word: {insts:#?}"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(i, VmirInst::Inc16 { .. }))
            .count(),
        2
    );
}

#[test]
fn forwards_short_window_store_to_load_and_kills_dead_frame_store() {
    let mut f = VmirFunction::new(0, "fwd_demo", "fwd_demo");
    let s0 = f.new_frame_slot(1, FrameSlotKind::Local(0), "s0", false);
    let [v_in, v_in2, v_ld] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    let v_addr = f.new_vreg(RegClass::Any16);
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
            // The address escapes, so the slot has to stay in memory.
            VmirInst::FrameAddr {
                dst: v_addr,
                slot: s0,
                offset: 0,
            },
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![
                (v_ld, PhysLoc::Reg8(PhysReg8::A)),
                (v_addr, PhysLoc::Reg16(PhysReg16::HL)),
            ],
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
                caller_save: RegMask::NONE,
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
    let [r1, r2, y, addr] = std::array::from_fn(|_| f2.new_vreg(RegClass::Any16));
    // The address of `s2` escapes, so its store must stay.
    let s2_addr = VmirInst::FrameAddr {
        dst: addr,
        slot: s2,
        offset: 0,
    };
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
            s2_addr.clone(),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(addr, PhysLoc::Reg16(PhysReg16::HL))],
        },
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
            },
            s2_addr,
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

#[test]
fn propagates_single_def_ix_param_aliases_and_chains_across_blocks() {
    let mut f = VmirFunction::new(0, "ix_alias_prop", "ix_alias_prop");
    let v_orb = f.new_vreg(RegClass::Any16);
    let v_alias1 = f.new_vreg(RegClass::Any16);
    let v_alias2 = f.new_vreg(RegClass::Any16);
    let [a0, a1, a2] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    let [b0, b1] = std::array::from_fn(|_| f.new_vreg(RegClass::Gpr8));
    f.entry_params.push((v_orb, PhysLoc::Reg16(PhysReg16::IX)));
    f.blocks.push(mk_bb(
        0,
        vec![
            m16(v_alias1, v_orb),
            VmirInst::LoadInd8 {
                dst: b0,
                base: v_orb,
                disp: 2,
            },
        ],
        VmirTerm::Jump(VBlockId(1)),
    ));
    f.blocks.push(mk_bb(
        1,
        vec![
            m16(v_alias2, v_alias1),
            VmirInst::LoadInd8 {
                dst: b1,
                base: v_alias2,
                disp: 4,
            },
            m8(a0, b0),
            VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(a1),
                lhs: a0,
                rhs: VOp8::VReg(b1),
            },
            VmirInst::StoreInd8 {
                base: v_alias1,
                disp: 6,
                src: VOp8::VReg(a1),
            },
            m8(a2, a1),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![
                (a2, PhysLoc::Reg8(PhysReg8::A)),
                (v_alias2, PhysLoc::Reg16(PhysReg16::IX)),
            ],
        },
    ));

    optimize_vmir_pre_alloc(&mut f, false);
    verify::verify_vmir(&f, false).expect("post-copyprop verify");
    assert!(
        !f.blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, VmirInst::Mov16 { .. })),
        "both single-def IX param alias Mov16s must be propagated & deleted: {:#?}",
        f.blocks
    );
    let mut cfg = super::regalloc::RegAllocConfig::main_only(true, false);
    cfg.save_iy_if_used = true;
    super::regalloc::allocate_vregs(&mut f, &cfg).expect("alloc ok");
    assert!(!f.save_iy, "eliminated IX alias must not spill into IY");
    assert_eq!(
        f.allocated.get(&v_orb),
        Some(&PhysLoc::Reg16(PhysReg16::IX))
    );
}

#[test]
fn copy_prop_guards_ix_clobbers_pinned_classes_and_loop_carries() {
    // 1. Fixed16(IX) must NOT propagate into an alias that crosses a Call clobbering IX.
    let mut f1 = VmirFunction::new(0, "ix_clobber_guard", "ix_clobber_guard");
    let ix_p = f1.new_vreg(RegClass::Fixed16(PhysReg16::IX));
    let saved = f1.new_vreg(RegClass::Any16);
    f1.entry_params.push((ix_p, PhysLoc::Reg16(PhysReg16::IX)));
    f1.blocks.push(mk_bb(
        0,
        vec![
            m16(saved, ix_p),
            VmirInst::Call {
                target: "clobbers_ix".into(),
                args: Vec::new(),
                rets: Vec::new(),
                clobbers: RegMask::IX,
                caller_save: RegMask::NONE,
            },
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(saved, PhysLoc::Reg16(PhysReg16::HL))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f1, false);
    assert!(
        f1.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Mov16 { dst, src } if *dst == saved && *src == ix_p)),
        "Fixed16(IX) copy crossing an IX-clobbering Call must not be propagated"
    );

    // 2. Loop-carried Mov16 where `prev` is live across `def(cur)` must NOT propagate.
    let mut f2 = VmirFunction::new(0, "loop_carry_guard", "loop_carry_guard");
    let [cur, prev] = std::array::from_fn(|_| f2.new_vreg(RegClass::Any16));
    let cnt = f2.new_vreg(RegClass::B8);
    f2.entry_params.push((cnt, PhysLoc::Reg8(PhysReg8::B)));
    f2.blocks
        .push(mk_bb(0, Vec::new(), VmirTerm::Jump(VBlockId(1))));
    f2.blocks.push(mk_bb(
        1,
        vec![
            VmirInst::Call {
                target: "gen".into(),
                args: Vec::new(),
                rets: vec![(cur, PhysLoc::Reg16(PhysReg16::HL))],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
            VmirInst::Call {
                target: "consume".into(),
                args: vec![(prev, PhysLoc::Reg16(PhysReg16::DE))],
                rets: Vec::new(),
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            },
            m16(prev, cur),
        ],
        VmirTerm::Djnz {
            counter_in: cnt,
            counter_out: cnt,
            target: VBlockId(1),
            fallthrough: VBlockId(2),
        },
    ));
    f2.blocks.push(mk_bb(2, Vec::new(), ret_void()));
    optimize_vmir_pre_alloc(&mut f2, false);
    assert!(
        f2.blocks[1]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Mov16 { dst, src } if *dst == prev && *src == cur)),
        "loop-carried Mov16 must not be propagated across def(cur): {:#?}",
        f2.blocks[1].insts
    );
}

#[test]
fn commutes_add16_for_pairjoin_hl_split_intervening_hl_op_and_skips_index() {
    // 1. PairJoin whose hi came from PairSplit(Add16) commutes onto lhs.
    let mut f1 = VmirFunction::new(0, "pairjoin_hl_comm", "pairjoin_hl_comm");
    let base = f1.new_vreg(RegClass::Any16);
    let idx = f1.new_vreg(RegClass::Hl16);
    let [h0, l0, h1] = std::array::from_fn(|_| f1.new_vreg(RegClass::Gpr8));
    let joined = f1.new_vreg(RegClass::Gpr16);
    let out = f1.new_vreg(RegClass::Hl16);
    let rv = f1.new_vreg(RegClass::BcDe16);
    f1.entry_params.extend([
        (base, PhysLoc::Reg16(PhysReg16::DE)),
        (idx, PhysLoc::Reg16(PhysReg16::HL)),
    ]);
    f1.blocks.push(mk_bb(
        0,
        vec![
            add16(idx, idx, idx),
            VmirInst::PairSplit {
                hi: h0,
                lo: l0,
                src: idx,
            },
            VmirInst::Inc8 { dst: h1, src: h0 },
            VmirInst::PairJoin {
                dst: joined,
                hi: h1,
                lo: l0,
            },
            m16(out, base),
            m16(rv, joined),
            add16(out, out, rv),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(out, PhysLoc::Reg16(PhysReg16::HL))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f1, false);
    assert!(
        f1.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Mov16 { dst, src } if *dst == out && *src == joined)),
        "PairJoin from HL PairSplit must commute onto Add16 lhs: {:#?}",
        f1.blocks[0].insts
    );

    // 2. Intervening HL-producing Call between def(lhs) and def(rhs) commutes rhs onto lhs.
    let mut f2 = VmirFunction::new(0, "inter_hl_comm", "inter_hl_comm");
    let [v_lhs, v_call, v_rhs] = std::array::from_fn(|_| f2.new_vreg(RegClass::Any16));
    let out2 = f2.new_vreg(RegClass::Hl16);
    let rv2 = f2.new_vreg(RegClass::BcDe16);
    f2.blocks.push(mk_bb(
        0,
        vec![
            VmirInst::LoadMem16 {
                dst: v_lhs,
                addr: SymExpr::Sym("__aun_vmir_g0".into()),
            },
            VmirInst::Call {
                target: "helper_hl".into(),
                args: Vec::new(),
                rets: vec![(v_call, PhysLoc::Reg16(PhysReg16::HL))],
                clobbers: RegMask::A.union(RegMask::HL),
                caller_save: RegMask::NONE,
            },
            VmirInst::StoreMem16 {
                addr: SymExpr::Sym("__aun_vmir_g2".into()),
                src: v_call,
            },
            VmirInst::LoadMem16 {
                dst: v_rhs,
                addr: SymExpr::Sym("__aun_vmir_g1".into()),
            },
            m16(out2, v_lhs),
            m16(rv2, v_rhs),
            add16(out2, out2, rv2),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(out2, PhysLoc::Reg16(PhysReg16::HL))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f2, false);
    assert!(
        f2.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Mov16 { dst, src } if *dst == out2 && *src == v_rhs)),
        "rhs defined after intervening HL Call must commute onto Add16 lhs: {:#?}",
        f2.blocks[0].insts
    );

    // 3. Index16 dst/lhs must NEVER be commuted.
    let mut f3 = VmirFunction::new(0, "no_idx_comm", "no_idx_comm");
    let ix_dst = f3.new_vreg(RegClass::Index16);
    let hl_rhs = f3.new_vreg(RegClass::Hl16);
    let rv3 = f3.new_vreg(RegClass::BcDe16);
    f3.entry_params.extend([
        (ix_dst, PhysLoc::Reg16(PhysReg16::IX)),
        (hl_rhs, PhysLoc::Reg16(PhysReg16::HL)),
    ]);
    f3.blocks.push(mk_bb(
        0,
        vec![
            add16(hl_rhs, hl_rhs, hl_rhs),
            m16(rv3, hl_rhs),
            add16(ix_dst, ix_dst, rv3),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(ix_dst, PhysLoc::Reg16(PhysReg16::IX))],
        },
    ));
    optimize_vmir_pre_alloc(&mut f3, false);
    assert!(
        f3.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Add16 { dst, lhs, rhs } if *dst == ix_dst && *lhs == ix_dst && *rhs == rv3)),
        "Index16 Add16 must never commute: {:#?}",
        f3.blocks[0].insts
    );
}

#[test]
fn folds_cmp_sub_carry_branch_into_single_sub_reusing_diff_and_carry() {
    let mut f = VmirFunction::new(0, "err_step", "err_step");
    let err = f.new_vreg(RegClass::Gpr8);
    let dy = f.new_vreg(RegClass::Gpr8);
    let dx = f.new_vreg(RegClass::Gpr8);
    let a_cmp = f.new_vreg(RegClass::Acc8);
    let a_lt0 = f.new_vreg(RegClass::Acc8);
    let a_lt1 = f.new_vreg(RegClass::Acc8);
    let a_lt2 = f.new_vreg(RegClass::Acc8);
    let a_ge0 = f.new_vreg(RegClass::Acc8);
    let a_ge1 = f.new_vreg(RegClass::Acc8);
    let ret_a = f.new_vreg(RegClass::Acc8);
    f.entry_params.extend([
        (err, PhysLoc::Reg8(PhysReg8::E)),
        (dy, PhysLoc::Reg8(PhysReg8::D)),
        (dx, PhysLoc::Reg8(PhysReg8::L)),
    ]);
    f.blocks.push(mk_bb(
        0,
        vec![
            VmirInst::Mov8 {
                dst: a_cmp,
                src: err,
            },
            VmirInst::Alu8 {
                op: AluOp8::Cp,
                dst: None,
                lhs: a_cmp,
                rhs: VOp8::VReg(dy),
            },
        ],
        VmirTerm::CondJump {
            cond: Cond::C,
            then_bb: VBlockId(1),
            else_bb: VBlockId(2),
        },
    ));
    f.blocks.push(mk_bb(
        1,
        vec![
            VmirInst::Mov8 {
                dst: a_lt0,
                src: err,
            },
            VmirInst::Alu8 {
                op: AluOp8::Sub,
                dst: Some(a_lt1),
                lhs: a_lt0,
                rhs: VOp8::VReg(dy),
            },
            VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(a_lt2),
                lhs: a_lt1,
                rhs: VOp8::VReg(dx),
            },
            VmirInst::Mov8 {
                dst: err,
                src: a_lt2,
            },
        ],
        VmirTerm::Jump(VBlockId(3)),
    ));
    f.blocks.push(mk_bb(
        2,
        vec![
            VmirInst::Mov8 {
                dst: a_ge0,
                src: err,
            },
            VmirInst::Alu8 {
                op: AluOp8::Sub,
                dst: Some(a_ge1),
                lhs: a_ge0,
                rhs: VOp8::VReg(dy),
            },
            VmirInst::Mov8 {
                dst: err,
                src: a_ge1,
            },
        ],
        VmirTerm::Jump(VBlockId(3)),
    ));
    f.blocks.push(mk_bb(
        3,
        vec![VmirInst::Mov8 {
            dst: ret_a,
            src: err,
        }],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(ret_a, PhysLoc::Reg8(PhysReg8::A))],
        },
    ));

    optimize_vmir_pre_alloc(&mut f, false);

    assert!(
        !f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Alu8 { op: AluOp8::Cp, .. })),
        "bb0 Cp must fold into Sub: {:#?}",
        f.blocks[0].insts
    );
    assert!(
        f.blocks[0].insts.iter().any(|i| matches!(
            i,
            VmirInst::Alu8 {
                op: AluOp8::Sub,
                dst: Some(_),
                ..
            }
        )),
        "bb0 must compute Sub directly: {:#?}",
        f.blocks[0].insts
    );
    assert!(
        !f.blocks[1].insts.iter().any(|i| matches!(
            i,
            VmirInst::Alu8 {
                op: AluOp8::Sub,
                ..
            }
        )) && !f.blocks[2].insts.iter().any(|i| matches!(
            i,
            VmirInst::Alu8 {
                op: AluOp8::Sub,
                ..
            }
        )),
        "duplicate Sub in both arms must be eliminated:\nbb1={:#?}\nbb2={:#?}",
        f.blocks[1].insts,
        f.blocks[2].insts
    );
}

#[test]
fn fold_mem_ops_folds_indirect_bit_test_and_rmw() {
    let mut f = VmirFunction::new(0, "fold_bits", "fold_bits");
    let p_ix = f.new_vreg(RegClass::Any16);
    let p_hl = f.new_vreg(RegClass::Any16);
    f.entry_params.extend([
        (p_hl, PhysLoc::Reg16(PhysReg16::HL)),
        (p_ix, PhysLoc::Reg16(PhysReg16::IX)),
    ]);
    let [v0, v1, v2, v3, v4, v5, v6] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
    let [a0, a1] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    f.blocks.push(mk_bb(
        0,
        vec![
            // 1. LoadInd8 + Bit on (ix+4) -> Bit(3, Ind(p_ix, 4)).
            VmirInst::LoadInd8 {
                dst: v0,
                base: p_ix,
                disp: 4,
            },
            VmirInst::Bit {
                bit: 3,
                target: VOp8::VReg(v0),
            },
        ],
        VmirTerm::CondJump {
            cond: Cond::Z,
            then_bb: VBlockId(1),
            else_bb: VBlockId(2),
        },
    ));
    f.blocks.push(mk_bb(1, vec![], ret_void()));
    f.blocks.push(mk_bb(
        2,
        vec![
            // 2. LoadInd8(Acc8) + Mov8 + Set + Mov8(Acc8) + StoreInd8 on HL param -> RmwInd.
            VmirInst::LoadInd8 {
                dst: a0,
                base: p_hl,
                disp: 0,
            },
            m8(v1, a0),
            VmirInst::Set {
                bit: 5,
                dst: v2,
                src: v1,
            },
            m8(a1, v2),
            VmirInst::StoreInd8 {
                base: p_hl,
                disp: 0,
                src: VOp8::VReg(a1),
            },
            // 3. LoadInd8 + Res + StoreInd8 on (ix+2) -> RmwInd.
            VmirInst::LoadInd8 {
                dst: v3,
                base: p_ix,
                disp: 2,
            },
            VmirInst::Res {
                bit: 1,
                dst: v4,
                src: v3,
            },
            VmirInst::StoreInd8 {
                base: p_ix,
                disp: 2,
                src: VOp8::VReg(v4),
            },
            // 4. Multi-use load (v5 used by Bit AND returned) must NOT fold.
            VmirInst::LoadInd8 {
                dst: v5,
                base: p_ix,
                disp: 6,
            },
            VmirInst::Bit {
                bit: 0,
                target: VOp8::VReg(v5),
            },
            m8(v6, v5),
        ],
        VmirTerm::Ret {
            cond: None,
            vals: vec![(v6, PhysLoc::Reg8(PhysReg8::A))],
        },
    ));

    optimize_vmir_pre_alloc(&mut f, false);
    let insts: Vec<_> = f.blocks.iter().flat_map(|bb| bb.insts.clone()).collect();
    assert!(
        insts.contains(&VmirInst::Bit {
            bit: 3,
            target: VOp8::Ind {
                base: p_ix,
                disp: 4,
            },
        }),
        "expected LoadInd8+Bit to fold to Bit(Ind): {insts:#?}"
    );
    assert!(
        insts.contains(&VmirInst::RmwInd {
            op: MemRmw::Set(5),
            base: p_hl,
            disp: 0,
        }),
        "expected HL Set RMW to fold to RmwInd: {insts:#?}"
    );
    assert!(
        insts.contains(&VmirInst::RmwInd {
            op: MemRmw::Res(1),
            base: p_ix,
            disp: 2,
        }),
        "expected IX Res RMW to fold to RmwInd: {insts:#?}"
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| matches!(i, VmirInst::LoadInd8 { .. }))
            .count(),
        1,
        "only the multi-use LoadInd8(disp=6) should remain: {insts:#?}"
    );
    assert!(
        !insts
            .iter()
            .any(|i| matches!(i, VmirInst::StoreInd8 { .. })),
        "both RMW stores should fold to RmwInd: {insts:#?}"
    );
}

#[test]
fn fold_mem_ops_respects_volatile_barriers_and_bc_de_bases() {
    let mut f = VmirFunction::new(0, "no_fold_bits", "no_fold_bits");
    let p_ix = f.new_vreg(RegClass::Index16);
    let p_de = f.new_vreg(RegClass::Fixed16(PhysReg16::DE));
    f.entry_params.extend([
        (p_ix, PhysLoc::Reg16(PhysReg16::IX)),
        (p_de, PhysLoc::Reg16(PhysReg16::DE)),
    ]);
    let [v_vol, v_vol2, v_de, v_bar] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
    let [a_de, a_wr] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
    f.blocks.push(mk_bb(
        0,
        vec![
            // 1. Volatile region: MUST NOT fold.
            VmirInst::VolatileBegin,
            VmirInst::LoadInd8 {
                dst: v_vol,
                base: p_ix,
                disp: 1,
            },
            VmirInst::Set {
                bit: 2,
                dst: v_vol2,
                src: v_vol,
            },
            VmirInst::StoreInd8 {
                base: p_ix,
                disp: 1,
                src: VOp8::VReg(v_vol2),
            },
            VmirInst::VolatileEnd,
            // 2. DE-fixed base with disp == 0: MUST NOT fold (DE cannot encode bit/set/res (de)).
            VmirInst::LoadInd8 {
                dst: a_de,
                base: p_de,
                disp: 0,
            },
            m8(v_de, a_de),
            VmirInst::Bit {
                bit: 4,
                target: VOp8::VReg(v_de),
            },
            // 3. Intervening memory write between LoadInd8 and Bit: MUST NOT fold.
            VmirInst::LoadInd8 {
                dst: v_bar,
                base: p_ix,
                disp: 3,
            },
            c8(a_wr, 1),
            VmirInst::StoreMem8 {
                addr: SymExpr::Addr(0xC000),
                src: a_wr,
            },
            VmirInst::Bit {
                bit: 6,
                target: VOp8::VReg(v_bar),
            },
        ],
        ret_void(),
    ));

    optimize_vmir_pre_alloc(&mut f, false);
    let insts = &f.blocks[0].insts;
    assert!(
        !insts.iter().any(|i| matches!(i, VmirInst::RmwInd { .. })),
        "volatile RMW must not fold to RmwInd: {insts:#?}"
    );
    assert!(
        !insts.iter().any(|i| matches!(
            i,
            VmirInst::Bit {
                target: VOp8::Ind { .. },
                ..
            }
        )),
        "DE-base and barrier-separated Bit tests must not fold: {insts:#?}"
    );
}

#[test]
fn inplace_rmw_brackets_ptr_store_copy_and_preheader_const_sink() {
    let mut f = VmirFunction::new(0, "rmw_sched", "rmw_sched");
    let b = f.new_vreg(RegClass::Any8);
    let b_tmp = f.new_vreg(RegClass::Gpr8);
    let acc = f.new_vreg(RegClass::Acc8);
    let ptr = f.new_vreg(RegClass::Any16);
    let ptr_tmp = f.new_vreg(RegClass::Hl16);
    let step = f.new_vreg(RegClass::BcDe16);
    let st_copy = f.new_vreg(RegClass::Acc8);
    let cnt = f.new_vreg(RegClass::B8);

    f.blocks = vec![
        mk_bb(
            0,
            vec![c8(b, 0), c16(ptr, 0xC000), c16(step, 40), c8(cnt, 4)],
            VmirTerm::Jump(VBlockId(1)),
        ),
        mk_bb(
            1,
            vec![
                m8(st_copy, b),
                VmirInst::StoreInd8 {
                    base: ptr,
                    disp: 0,
                    src: VOp8::VReg(st_copy),
                },
                m16(ptr_tmp, ptr),
                VmirInst::Add16 {
                    dst: ptr_tmp,
                    lhs: ptr_tmp,
                    rhs: step,
                },
                m16(ptr, ptr_tmp),
                m8(b_tmp, b),
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(acc),
                    lhs: acc,
                    rhs: VOp8::VReg(acc),
                },
                VmirInst::Shift8 {
                    op: ShiftOp::Rl,
                    dst: b_tmp,
                    src: b_tmp,
                },
                m8(b, b_tmp),
            ],
            VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        ),
        mk_bb(2, vec![], ret_void()),
    ];

    optimize_vmir_pre_alloc(&mut f, false);

    // 1. Both the 16-bit pointer `Add16` bracket and 8-bit `Shift8` bracket collapse in place.
    assert_eq!(f.vregs[ptr.0 as usize].class, RegClass::Ptr16);
    assert_eq!(f.vregs[b.0 as usize].class, RegClass::Gpr8);
    assert!(
        f.blocks[1].insts.iter().any(|i| matches!(
            i,
            VmirInst::StoreInd8 {
                base,
                disp: 0,
                src: VOp8::VReg(src),
            } if *base == ptr && *src == b
        )),
        "StoreInd8 must use `b` directly through `Ptr16`: {:?}",
        f.blocks[1].insts
    );
    assert!(
        f.blocks[1].insts.iter().any(|i| matches!(
            i,
            VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst,
                src,
            } if *dst == b && *src == b
        )),
        "Shift8 must operate in-place on `b`: {:?}",
        f.blocks[1].insts
    );
    assert!(
        !f.blocks[1]
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::Mov8 { .. } | VmirInst::Mov16 { .. })),
        "no copy brackets should remain in loop body: {:?}",
        f.blocks[1].insts
    );
}

fn ret_a(v: VReg) -> VmirTerm {
    VmirTerm::Ret {
        cond: None,
        vals: vec![(v, PhysLoc::Reg8(PhysReg8::A))],
    }
}

#[test]
fn static_counter_updates_run_in_memory_on_one_cursor() {
    let mut f = VmirFunction::new(0, "counters", "counters");
    let mut insts = Vec::new();
    for (off, inc) in [(1, true), (0, true), (2, false)] {
        let addr = SymExpr::SymOffset("__aun_vmir_g0".into(), off);
        let [a, b] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
        insts.push(VmirInst::LoadMem8 {
            dst: a,
            addr: addr.clone(),
        });
        insts.push(if inc {
            VmirInst::Inc8 { dst: b, src: a }
        } else {
            VmirInst::Dec8 { dst: b, src: a }
        });
        insts.push(VmirInst::StoreMem8 { addr, src: b });
    }
    f.blocks.push(mk_bb(0, insts, ret_void()));
    optimize_vmir_pre_alloc(&mut f, false);
    let insts = &f.blocks[0].insts;
    let ops: Vec<MemRmw> = insts
        .iter()
        .filter_map(|i| match i {
            VmirInst::RmwInd { op, .. } => Some(*op),
            _ => None,
        })
        .collect();
    assert_eq!(ops, [MemRmw::Inc, MemRmw::Inc, MemRmw::Dec], "{insts:#?}");
    let bases = insts
        .iter()
        .filter(|i| matches!(i, VmirInst::Const16 { .. }))
        .count();
    assert_eq!(bases, 1, "one pointer walks all three: {insts:#?}");
}

#[test]
fn in_memory_step_does_not_move_across_flag_users() {
    for flag_user in [false, true] {
        let mut f = VmirFunction::new(0, "step", "step");
        let p = f.new_vreg(RegClass::Ptr16);
        let [a, b, x] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        f.entry_params = vec![
            (p, PhysLoc::Reg16(PhysReg16::HL)),
            (x, PhysLoc::Reg8(PhysReg8::E)),
        ];
        let mut insts = vec![
            VmirInst::LoadInd8 {
                dst: a,
                base: p,
                disp: 0,
            },
            VmirInst::Dec8 { dst: b, src: a },
        ];
        if flag_user {
            insts.push(VmirInst::Bit {
                bit: 0,
                target: VOp8::VReg(x),
            });
        }
        insts.push(VmirInst::StoreInd8 {
            base: p,
            disp: 0,
            src: VOp8::VReg(b),
        });
        f.blocks.push(mk_bb(0, insts, ret_void()));
        fold_mem_ops(&mut f);
        let folded = f.blocks[0].insts.iter().any(|i| {
            matches!(
                i,
                VmirInst::RmwInd {
                    op: MemRmw::Dec,
                    ..
                }
            )
        });
        assert_eq!(folded, !flag_user, "{:#?}", f.blocks[0].insts);
    }
}

#[test]
fn masks_go_only_when_no_later_use_sees_the_cleared_bits() {
    for (outer, kept) in [(0x01u8, 1), (0x0F, 2)] {
        let mut f = VmirFunction::new(0, "mask", "mask");
        let [x, y, m, r, t] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        f.entry_params = vec![
            (x, PhysLoc::Reg8(PhysReg8::A)),
            (y, PhysLoc::Reg8(PhysReg8::E)),
        ];
        let alu = |op, dst, lhs, rhs| VmirInst::Alu8 {
            op,
            dst: Some(dst),
            lhs,
            rhs,
        };
        f.blocks.push(mk_bb(
            0,
            vec![
                alu(AluOp8::And, m, x, VOp8::Imm(0x03)),
                alu(AluOp8::Xor, r, m, VOp8::VReg(y)),
                alu(AluOp8::And, t, r, VOp8::Imm(outer)),
            ],
            ret_a(t),
        ));
        local::drop_undemanded_masks(&mut f);
        let ands = f.blocks[0]
            .insts
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    VmirInst::Alu8 {
                        op: AluOp8::And,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(ands, kept, "{:#?}", f.blocks[0].insts);
    }
}

#[test]
fn word_steps_shrink_to_a_byte_when_nobody_reads_the_high_half() {
    for high_read in [false, true] {
        let mut f = VmirFunction::new(0, "low", "low");
        let [w, d] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
        let [hi, lo] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        f.entry_params = vec![(w, PhysLoc::Reg16(PhysReg16::HL))];
        f.blocks.push(mk_bb(
            0,
            vec![
                VmirInst::Dec16 { dst: d, src: w },
                VmirInst::PairSplit { hi, lo, src: d },
            ],
            ret_a(if high_read { hi } else { lo }),
        ));
        local::compute_only_low_byte(&mut f, false);
        let insts = &f.blocks[0].insts;
        let wide = insts.iter().any(|i| matches!(i, VmirInst::Dec16 { .. }));
        let narrow = insts.iter().any(|i| matches!(i, VmirInst::Dec8 { .. }));
        assert_eq!((wide, narrow), (high_read, !high_read), "{insts:#?}");
    }
}

#[test]
fn a_store_address_is_computed_after_a_value_that_needs_hl() {
    for needs_hl in [true, false] {
        let mut f = VmirFunction::new(0, "late", "late");
        let [i, a0, lo, a1, a2, hi, x, t] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        for v in [a0, a1, a2] {
            f.vregs[v.0 as usize].class = RegClass::Acc8;
        }
        let addr = f.new_vreg(RegClass::Gpr16);
        let q = f.new_vreg(RegClass::Any16);
        let p = f.new_vreg(RegClass::Ptr16);
        f.entry_params = vec![
            (i, PhysLoc::Reg8(PhysReg8::C)),
            (q, PhysLoc::Reg16(PhysReg16::DE)),
        ];
        let alu = |op, dst, lhs, rhs| VmirInst::Alu8 {
            op,
            dst: Some(dst),
            lhs,
            rhs,
        };
        let mut insts = vec![
            m8(a0, i),
            alu(AluOp8::Add, a1, a0, VOp8::Imm(0x40)),
            m8(lo, a1),
            alu(AluOp8::Adc, a2, a1, VOp8::Imm(0x6A)),
            m8(hi, a2),
            VmirInst::PairJoin { dst: addr, hi, lo },
        ];
        if needs_hl {
            insts.push(add16(p, q, q));
            insts.push(VmirInst::LoadInd8 {
                dst: x,
                base: p,
                disp: 0,
            });
        } else {
            insts.push(c8(x, 7));
        }
        insts.push(VmirInst::StoreInd8 {
            base: addr,
            disp: 0,
            src: VOp8::VReg(x),
        });
        insts.push(m8(t, i));
        f.blocks.push(mk_bb(0, insts, ret_a(t)));
        sink::sink_store_addresses(&mut f);
        let at = |want: VReg| {
            let defines = |inst: &VmirInst| inst_defines_vreg(inst, want);
            f.blocks[0].insts.iter().position(defines).unwrap()
        };
        assert_eq!(at(addr) > at(x), needs_hl, "{:#?}", f.blocks[0].insts);
        assert!(at(a0) < at(a1) && at(a2) < at(addr));
    }
}

#[test]
fn an_argument_behind_a_pointer_is_loaded_after_memory_arguments() {
    for (target, moves) in [("__aun_vmir_p7_3", true), ("g1", false)] {
        let mut f = VmirFunction::new(0, "args", "args");
        let [p, v, w] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
        f.entry_params = vec![(p, PhysLoc::Reg16(PhysReg16::IX))];
        let call = VmirInst::Call {
            target: "f".into(),
            args: vec![(v, PhysLoc::Reg16(PhysReg16::HL))],
            rets: vec![],
            clobbers: RegMask::HL,
            caller_save: RegMask::NONE,
        };
        let load = |dst, disp| VmirInst::LoadInd16 { dst, base: p, disp };
        let store = VmirInst::StoreMem16 {
            addr: SymExpr::Sym(target.into()),
            src: w,
        };
        let insts = vec![load(v, 1), c16(w, 5), store, call, load(w, 3)];
        f.blocks.push(mk_bb(0, insts, ret_void()));
        sink::sink_defs_to_first_use(&mut f, false);
        let first = matches!(f.blocks[0].insts[0], VmirInst::LoadInd16 { .. });
        assert_eq!(!first, moves, "{:#?}", f.blocks[0].insts);
    }
}

#[test]
fn arithmetic_without_a_reader_disappears_with_its_flags() {
    for flags_read in [false, true] {
        let mut f = VmirFunction::new(0, "dead", "dead");
        let [a, sum] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
        f.entry_params = vec![(a, PhysLoc::Reg8(PhysReg8::A))];
        let add = VmirInst::Alu8 {
            op: AluOp8::Add,
            dst: Some(sum),
            lhs: a,
            rhs: VOp8::Imm(1),
        };
        let term = if flags_read {
            VmirTerm::CondJump {
                cond: Cond::C,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            }
        } else {
            VmirTerm::Jump(VBlockId(1))
        };
        f.blocks.push(mk_bb(0, vec![add], term));
        f.blocks.push(mk_bb(1, vec![], ret_void()));
        f.blocks.push(mk_bb(2, vec![], ret_void()));
        let vcfg = crate::vmir::liveness::VmirCfg::build(&f);
        crate::vmir::regalloc::eliminate_dead_pure_defs(&mut f, &vcfg);
        assert_eq!(f.blocks[0].insts.len(), usize::from(flags_read));
    }
}

#[test]
fn a_zero_for_the_accumulator_stays_above_flags_that_are_still_read() {
    for flags_read in [true, false] {
        let mut f = VmirFunction::new(0, "zero", "zero");
        let (b, c) = (f.new_vreg(RegClass::Gpr8), f.new_vreg(RegClass::Gpr8));
        let zero = f.new_vreg(RegClass::Acc8);
        f.entry_params = vec![(b, PhysLoc::Reg8(PhysReg8::B))];
        let step = VmirInst::Dec8 { dst: c, src: b };
        let store = VmirInst::StoreMem8 {
            addr: SymExpr::Addr(0x8000),
            src: zero,
        };
        let term = if flags_read {
            VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            }
        } else {
            VmirTerm::Jump(VBlockId(1))
        };
        f.blocks
            .push(mk_bb(0, vec![c8(zero, 0), step, store], term));
        f.blocks.push(mk_bb(1, vec![], ret_void()));
        f.blocks.push(mk_bb(2, vec![], ret_void()));
        sink::sink_defs_to_first_use(&mut f, false);
        let first = matches!(f.blocks[0].insts[0], VmirInst::Const8 { .. });
        assert_eq!(first, flags_read, "{:#?}", f.blocks[0].insts);
    }
}

#[test]
fn an_argument_in_an_index_register_does_not_pin_the_pointer_it_comes_from() {
    let mut f = VmirFunction::new(0, "arg_ix", "arg_ix");
    let p = f.new_vreg(RegClass::Ptr16);
    let tmp = f.new_vreg(RegClass::Ptr16);
    let byte = f.new_vreg(RegClass::Acc8);
    f.blocks.push(mk_bb(
        0,
        vec![
            c16(p, 0x8000),
            VmirInst::Call {
                target: "takes_ix".into(),
                args: vec![(p, PhysLoc::Reg16(PhysReg16::IX))],
                rets: Vec::new(),
                clobbers: RegMask::A,
                caller_save: RegMask::NONE,
            },
            m16(tmp, p),
            VmirInst::Inc16 { dst: tmp, src: tmp },
            m16(p, tmp),
            VmirInst::LoadInd8 {
                dst: byte,
                base: p,
                disp: 0,
            },
        ],
        ret_void(),
    ));
    schedule::collapse_local_inplace_rmw_brackets(&mut f);
    let insts = &f.blocks[0].insts;
    assert!(
        insts
            .iter()
            .any(|i| matches!(*i, VmirInst::Inc16 { dst, src } if dst == p && src == p)),
        "{insts:#?}"
    );
    assert_eq!(f.vregs[p.0 as usize].class, RegClass::Ptr16);
}

#[test]
fn words_that_are_only_copied_need_no_hl() {
    let mut f = VmirFunction::new(0, "copies", "copies");
    let [from, copied, added] = std::array::from_fn(|_| f.new_vreg(RegClass::Hl16));
    f.blocks = vec![mk_bb(
        0,
        vec![
            c16(from, 0x8000),
            m16(copied, from),
            m16(added, copied),
            add16(added, added, added),
        ],
        ret_void(),
    )];
    free_plain_copies(&mut f);
    let classes = [from, copied, added].map(|v| f.vregs[v.0 as usize].class);
    assert_eq!(classes, [RegClass::Hl16, RegClass::Any16, RegClass::Hl16]);
}

#[test]
fn rows_that_go_on_from_both_copy_ends_step_the_destination_in_de() {
    let pair = |r| PhysLoc::Reg16(r);
    let mut f = VmirFunction::new(0, "rows", "rows");
    let [src, dst, count, by_src, by_dst] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
    let rows = f.new_vreg(RegClass::B8);
    f.blocks = vec![
        mk_bb(
            0,
            vec![c16(src, 0x8000), c16(dst, 0xC000), c8(rows, 9)],
            VmirTerm::Jump(VBlockId(1)),
        ),
        mk_bb(
            1,
            vec![
                c16(count, 10),
                VmirInst::InlineAsm {
                    template: "ldir".into(),
                    uses: vec![
                        (src, pair(PhysReg16::HL)),
                        (dst, pair(PhysReg16::DE)),
                        (count, pair(PhysReg16::BC)),
                    ],
                    defs: vec![],
                    clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
                },
                c16(by_src, 10),
                add16(src, src, by_src),
                c16(by_dst, 80),
                add16(dst, dst, by_dst),
            ],
            VmirTerm::Djnz {
                counter_in: rows,
                counter_out: rows,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        ),
        mk_bb(2, vec![], ret_void()),
    ];
    block_copy::continue_from_copy_ends(&mut f);
    let insts = &f.blocks[1].insts;
    assert!(
        !insts.iter().any(|i| matches!(i, VmirInst::Add16 { .. })),
        "{insts:#?}"
    );
    let gap = insts.iter().find_map(|i| match i {
        VmirInst::InlineAsm { template, uses, .. } if template.contains("add hl, bc") => {
            assert_eq!(uses[0], (dst, pair(PhysReg16::DE)));
            Some(uses[1].0)
        }
        _ => None,
    });
    let gap = gap.expect("the destination steps in DE");
    assert!(insts.contains(&c16(gap, 70)));
}
