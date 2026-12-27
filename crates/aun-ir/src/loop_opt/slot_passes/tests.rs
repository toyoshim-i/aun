use super::*;

fn make_fn(
    locals: Vec<LocalSlot>,
    ret_ty: IrType,
    blocks: Vec<BasicBlock>,
    next_val: ValueId,
) -> IrFunction {
    IrFunction {
        id: 0,
        name: "f".into(),
        is_pub: false,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals,
        ret_ty,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: vec![],
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks,
        next_val,
    }
}

#[test]
fn colocate_div_rem_invalidates_slot_across_store_local() {
    let u8t = IrType::Int(IntType::U8);
    let mut func = make_fn(
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 10,
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 7,
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u8t.clone(),
                    val: 3,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: u8t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 1,
                    ty: u8t.clone(),
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Div,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 3,
                    rhs: 2,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Rem,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 5,
                    rhs: 2,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(6)),
        }],
        7,
    );

    colocate_div_rem(&mut func);
    let rem = func.blocks[0]
        .insts
        .iter()
        .find(|i| {
            matches!(
                i,
                IrInst::BinOp {
                    op: IrBinOp::Rem,
                    ..
                }
            )
        })
        .unwrap();
    match rem {
        IrInst::BinOp { lhs, .. } => assert_eq!(
            *lhs, 5,
            "Rem must keep post-store LoadLocal `v5` instead of stale `v3`"
        ),
        _ => unreachable!(),
    }
}

#[test]
fn rematerialize_cross_block_local_loads_respects_loop_backedge_store() {
    let u8t = IrType::Int(IntType::U8);
    let mut func = make_fn(
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 5,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 3,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstBool { dst: 4, val: false },
                ],
                term: Terminator::Branch {
                    cond: 4,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(3)),
            },
        ],
        5,
    );

    assert!(
        !rematerialize_cross_block_local_loads(&mut func),
        "must not rematerialize preheader LoadLocal into loop header that mutates the slot on its backedge"
    );
}

#[test]
fn issue577_coalesces_adjacent_const_offset_index_addrs_into_field_addrs() {
    let u8t = IrType::Int(IntType::U8);
    let mut func = make_fn(
        vec![LocalSlot {
            id: 0,
            name: "base".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u8t.clone(),
                    val: 2,
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 1,
                    rhs: 2,
                    site_id: 0,
                },
                IrInst::IndexAddr {
                    dst: 4,
                    base: 0,
                    index: 3,
                    elem_size: 1,
                    len: 32,
                    site_id: 0,
                },
                IrInst::LoadPtr {
                    dst: 5,
                    addr: 4,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::IndexAddr {
                    dst: 6,
                    base: 0,
                    index: 1,
                    elem_size: 1,
                    len: 32,
                    site_id: 1,
                },
                IrInst::LoadPtr {
                    dst: 7,
                    addr: 6,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::ConstInt {
                    dst: 8,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: 9,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 1,
                    rhs: 8,
                    site_id: 2,
                },
                IrInst::IndexAddr {
                    dst: 10,
                    base: 0,
                    index: 9,
                    elem_size: 1,
                    len: 32,
                    site_id: 2,
                },
                IrInst::LoadPtr {
                    dst: 11,
                    addr: 10,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::BinOp {
                    dst: 12,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 5,
                    rhs: 7,
                    site_id: 3,
                },
                IrInst::BinOp {
                    dst: 13,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t,
                    lhs: 12,
                    rhs: 11,
                    site_id: 4,
                },
            ],
            term: Terminator::Return(Some(13)),
        }],
        14,
    );

    assert!(coalesce_offset_index_addrs_with_policy(
        &mut func, 127, true
    ));
    let idx_count = func.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i, IrInst::IndexAddr { .. }))
        .count();
    let field_count = func.blocks[0]
        .insts
        .iter()
        .filter(|i| matches!(i, IrInst::FieldAddr { .. }))
        .count();
    assert_eq!(
        idx_count, 1,
        "3 offset IndexAddrs must coalesce to 1 base IndexAddr"
    );
    assert_eq!(field_count, 2, "offsets +1 and +2 must become FieldAddrs");
}

#[test]
fn issue637_promote_reuses_dominated_sole_store_slot_and_rejects_loop_carried() {
    let i16t = IrType::Int(IntType::I16);
    // 1. Positive: `v` computed in bb0, used in bb0 (Call) and stored to sole-store slot `s`
    //    in dominated bb1, with all loads of `s` dominated by bb1 (in bb2). Must reuse `s`
    //    directly without allocating `__ssa_r` or leaving a StoreLocal copy in bb1.
    let mut f_pos = make_fn(
        vec![
            LocalSlot {
                id: 0,
                name: "p".into(),
                ty: i16t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "saved".into(),
                ty: i16t.clone(),
                mutable: false,
            },
        ],
        i16t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: i16t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: i16t.clone(),
                        val: 7,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: i16t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::Call {
                        dst: Some(3),
                        func: 0,
                        args: vec![2],
                        site_id: None,
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: i16t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: i16t.clone(),
                        lhs: 3,
                        rhs: 4,
                        site_id: 1,
                    },
                ],
                term: Terminator::Branch {
                    cond: 5,
                    then_bb: 1,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![IrInst::StoreLocal {
                    slot: 1,
                    val: 2,
                    ty: i16t.clone(),
                }],
                term: Terminator::Goto(2),
            },
            BasicBlock {
                id: 2,
                insts: vec![IrInst::LoadLocal {
                    dst: 6,
                    slot: 1,
                    ty: i16t.clone(),
                }],
                term: Terminator::Return(Some(6)),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::ConstInt {
                    dst: 7,
                    ty: i16t.clone(),
                    val: 0,
                }],
                term: Terminator::Return(Some(7)),
            },
        ],
        8,
    );
    f_pos.param_count = 1;
    let orig_locals = f_pos.locals.len();
    assert!(promote_multi_use_ssa_to_slots(
        &mut f_pos,
        std::slice::from_ref(&i16t),
        &[]
    ));
    assert_eq!(
        f_pos.locals.len(),
        orig_locals,
        "must reuse existing slot 1 instead of allocating a duplicate __ssa_r slot: {:?}",
        f_pos.locals
    );
    assert!(
        f_pos.blocks[1].insts.is_empty(),
        "bb1 must not retain a RAM-to-RAM StoreLocal copy: {:?}",
        f_pos.blocks[1].insts
    );
    assert!(
        f_pos.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::StoreLocal {
                slot: 1,
                val: 2,
                ..
            }
        )),
        "bb0 must store v2 directly into slot 1: {:?}",
        f_pos.blocks[0].insts
    );

    // 2. Negative soundness: if slot 1 is read in bb2 AFTER a branch that can bypass bb1
    //    (e.g. a loop-carried conditional update), bb1 does NOT dominate bb2, so slot 1
    //    must NOT be overwritten unconditionally in bb0.
    let mut f_neg = f_pos.clone();
    // Rebuild f_neg with bb0 -> (bb1 | bb2), bb1 -> bb2 so bb1 does not dominate bb2.
    f_neg.locals.truncate(2);
    f_neg.blocks[0]
        .insts
        .retain(|i| !matches!(i, IrInst::StoreLocal { slot: 1, .. }));
    f_neg.blocks[0].term = Terminator::Branch {
        cond: 5,
        then_bb: 1,
        else_bb: 2,
    };
    f_neg.blocks[1].insts = vec![IrInst::StoreLocal {
        slot: 1,
        val: 2,
        ty: i16t.clone(),
    }];
    f_neg.blocks[0]
        .insts
        .retain(|i| !matches!(i, IrInst::LoadLocal { slot: 1, .. }));
    if let IrInst::Call { args, .. } = &mut f_neg.blocks[0].insts[3] {
        args[0] = 2;
    }
    assert!(promote_multi_use_ssa_to_slots(
        &mut f_neg,
        std::slice::from_ref(&i16t),
        &[]
    ));
    assert!(
        f_neg.blocks[1]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. })),
        "conditional store in non-dominating bb1 must stay in bb1: {:?}",
        f_neg.blocks[1].insts
    );
}
