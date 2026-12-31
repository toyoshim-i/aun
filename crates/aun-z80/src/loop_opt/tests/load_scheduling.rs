//! Placement of loads, guards and spills near their use.

use super::*;

#[test]
fn sinks_cold_guard_spills_and_allows_guarded_iv_in_djnz_loop() {
    let src = r#"
pub struct Slot {
active: u8,
timer: u8,
tag: u8,
pad: u8,
}

static mut SLOTS: [Slot; 6] = [
Slot { active: 0u8, timer: 0u8, tag: 0u8, pad: 0u8 }; 6
];
static mut OUT: [u8; 6] = [0u8; 6];

pub fn step_slots() {
for k in 0u8..6u8 {
    let ki: u16 = k as u16;
    if SLOTS[ki].active != 0u8 {
        SLOTS[ki].timer = SLOTS[ki].timer +% 1u8;
        OUT[k as u16] = k +% SLOTS[ki].timer;
    }
}
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

    let f = prog
        .functions
        .iter()
        .find(|f| f.name == "step_slots")
        .unwrap();
    // Loop header (branch testing `active != 0`) should NOT contain Cast(u8 -> u16) for cold indexing.
    let header_bb = f
        .blocks
        .iter()
        .find(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| matches!(i, IrInst::LoadPtr { .. }))
        })
        .expect("expected guard header block");
    assert!(
        !header_bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Cast { .. })),
        "cold cast `k as u16` should be sunk out of hot guard header:\n{header_bb:?}"
    );
    // Loop latch should be converted to countdown (`Sub 1`, `Ne 0`) despite cold block using `k`.
    assert!(
        f.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Sub,
                            ..
                        }
                    )
                })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Ne,
                            ..
                        }
                    )
                })
        }),
        "guarded use of `k` should still convert loop to countdown:\n{f:?}"
    );
}

fn make_ball_struct() -> StructDef {
    StructDef {
        name: "Ball".into(),
        fields: vec![
            ("active".into(), IrType::Int(IntType::U8), 0),
            (
                "x".into(),
                IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 6,
                },
                1,
            ),
            (
                "y".into(),
                IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 6,
                },
                3,
            ),
            ("x_px".into(), IrType::Int(IntType::U8), 9),
            ("y_px".into(), IrType::Int(IntType::U8), 10),
            ("flag".into(), IrType::Int(IntType::U8), 12),
        ],
        size: 13,
        align: 1,
        export_asm_layout: None,
    }
}

#[test]
fn issue51_sink_cold_loads_and_guard_spills_respects_soundness_barriers() {
    let u8t = IrType::Int(IntType::U8);
    let q10_6 = IrType::Fixed {
        base: IntType::I16,
        frac_bits: 6,
    };
    let ref_ball = IrType::Ref {
        mutable: true,
        inner: Box::new(IrType::Struct(0)),
    };
    let structs = vec![make_ball_struct()];

    // 1. Positive: cold-only LoadPtrs (`orig_x`, `orig_y`) before `if b.flag == 0 { return 0; }`
    //    must sink out of bb0 into bb2 (the cold target).
    let mut f_pos = make_test_fn(
        "step_cold",
        1,
        vec![
            LocalSlot::new(0, "b".into(), ref_ball.clone(), false),
            LocalSlot::new(1, "orig_x".into(), q10_6.clone(), false),
        ],
        IrType::Int(IntType::I16),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 1,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: q10_6.clone(),
                        volatile: false,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 2,
                        ty: q10_6.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 3,
                        base: 0,
                        byte_offset: 3,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 3,
                        ty: q10_6.clone(),
                        volatile: false,
                    },
                    IrInst::FieldAddr {
                        dst: 5,
                        base: 0,
                        byte_offset: 12,
                    },
                    IrInst::LoadPtr {
                        dst: 6,
                        addr: 5,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 7,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 8,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![IrInst::ConstInt {
                    dst: 9,
                    ty: IrType::Int(IntType::I16),
                    val: 0,
                }],
                term: Terminator::Return(Some(9)),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 10,
                        slot: 1,
                        ty: q10_6.clone(),
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: q10_6.clone(),
                        lhs: 10,
                        rhs: 4,
                        site_id: 0,
                    },
                    IrInst::Cast {
                        dst: 12,
                        val: 11,
                        from_ty: q10_6.clone(),
                        to_ty: IrType::Int(IntType::I16),
                    },
                ],
                term: Terminator::Return(Some(12)),
            },
        ],
        13,
    );
    assert!(sink_cold_guard_spills_with_context(
        &mut f_pos,
        &structs,
        &[],
        &[]
    ));
    assert_eq!(
        f_pos.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .count(),
        1,
        "bb0 should only keep the guard LoadPtr (`flag`), sinking `orig_x` and `orig_y`:\n{:?}",
        f_pos.blocks[0]
    );
    assert_eq!(
        f_pos.blocks[2]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .count(),
        2,
        "bb2 should receive both sunk LoadPtrs:\n{:?}",
        f_pos.blocks[2]
    );

    // 2. Positive multi-hop LCA: diamond bb0 -> (bb1 | bb2) -> bb3 (cold merge) -> LoadPtr in bb0
    //    only used in bb3 sinks to bb3 when paths are memory-invariant.
    let mut f_lca = make_test_fn(
        "lca_sink",
        2,
        vec![
            LocalSlot::new(0, "b".into(), ref_ball.clone(), false),
            LocalSlot::new(1, "c".into(), u8t.clone(), false),
        ],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 9,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 3,
                        rhs: 4,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 5,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(Some(2)),
            },
        ],
        6,
    );
    assert!(sink_cold_loads_with_context(&mut f_lca, &structs, &[], &[]));
    assert!(
        !f_lca.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { .. })),
        "bb0 should sink LoadPtr across diamond to bb3:\n{:?}",
        f_lca.blocks[0]
    );
    assert!(
        f_lca.blocks[3]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
        "bb3 should contain sunk LoadPtr:\n{:?}",
        f_lca.blocks[3]
    );

    // 3. Negative soundness tests: aliasing StorePtr, Call, MemSet, PoolAlloc, QueuePush,
    //    StateTransition, InlineAsm, volatile LoadPtr.
    let ptr_u8 = IrType::Ref {
        mutable: true,
        inner: Box::new(u8t.clone()),
    };
    for (label, barrier) in [
        (
            "unknown_store_ptr",
            IrInst::StorePtr {
                addr: 20,
                val: 21,
                ty: u8t.clone(),
                volatile: false,
            },
        ),
        (
            "memset",
            IrInst::MemSet {
                dst_addr: 20,
                val: 21,
                len: 4,
            },
        ),
        (
            "call",
            IrInst::Call {
                dst: None,
                func: 1,
                args: vec![],
                site_id: None,
            },
        ),
        (
            "pool_alloc",
            IrInst::PoolAlloc {
                dst: 22,
                pool_addr: 20,
                init_addr: 20,
                elem_size: 4,
                capacity: 2,
            },
        ),
        (
            "queue_push",
            IrInst::QueuePush {
                dst: 22,
                queue_addr: 20,
                val: 21,
                elem_ty: u8t.clone(),
                capacity: 2,
            },
        ),
        (
            "state_transition",
            IrInst::StateTransition {
                machine_addr: 20,
                machine_id: 0,
                from_state: Some(0),
                to_state: 1,
                field_vals: Vec::new(),
                site_id: 0,
            },
        ),
        (
            "inline_asm",
            IrInst::InlineAsm(Box::new(InlineAsmInst {
                template: "nop".into(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                dst: None,
                clobbers: None,
            })),
        ),
        (
            "volatile_load",
            IrInst::LoadPtr {
                dst: 22,
                addr: 20,
                ty: u8t.clone(),
                volatile: true,
            },
        ),
    ] {
        let mut f_neg = make_test_fn(
            &format!("neg_{label}"),
            2,
            vec![
                LocalSlot::new(0, "b".into(), ref_ball.clone(), false),
                LocalSlot::new(1, "unk".into(), ptr_u8.clone(), false),
            ],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: ref_ball.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 20,
                            slot: 1,
                            ty: ptr_u8.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 21,
                            ty: u8t.clone(),
                            val: 7,
                        },
                        IrInst::FieldAddr {
                            dst: 1,
                            base: 0,
                            byte_offset: 9,
                        },
                        IrInst::LoadPtr {
                            dst: 2,
                            addr: 1,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        barrier,
                        IrInst::FieldAddr {
                            dst: 3,
                            base: 0,
                            byte_offset: 12,
                        },
                        IrInst::LoadPtr {
                            dst: 4,
                            addr: 3,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(7)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(2)),
                },
            ],
            25,
        );
        sink_cold_guard_spills_with_context(&mut f_neg, &structs, &[], &[]);
        sink_cold_loads_with_context(&mut f_neg, &structs, &[], &[]);
        assert!(
            f_neg.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
            "{label}: LoadPtr dst=2 MUST NOT sink past barrier:\n{:?}",
            f_neg.blocks[0]
        );
    }

    // 4. Negative: volatile LoadPtr itself must NEVER sink even with no barriers.
    let mut f_vol = make_test_fn(
        "neg_vol_self",
        1,
        vec![LocalSlot::new(0, "b".into(), ref_ball.clone(), false)],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 9,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: true,
                    },
                    IrInst::FieldAddr {
                        dst: 3,
                        base: 0,
                        byte_offset: 12,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 3,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 6,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![IrInst::ConstInt {
                    dst: 7,
                    ty: u8t.clone(),
                    val: 0,
                }],
                term: Terminator::Return(Some(7)),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(2)),
            },
        ],
        8,
    );
    sink_cold_guard_spills_with_context(&mut f_vol, &structs, &[], &[]);
    sink_cold_loads_with_context(&mut f_vol, &structs, &[], &[]);
    assert!(
        f_vol.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::LoadPtr {
                dst: 2,
                volatile: true,
                ..
            }
        )),
        "volatile LoadPtr must never sink"
    );

    // 5. Negative: LoadPtr outside a loop must NOT sink into the loop header/body.
    let mut f_loop = make_test_fn(
        "neg_into_loop",
        1,
        vec![LocalSlot::new(0, "b".into(), ref_ball.clone(), false)],
        u8t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_ball.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 9,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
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
                term: Terminator::Return(Some(2)),
            },
        ],
        5,
    );
    assert!(!sink_cold_loads_with_context(
        &mut f_loop,
        &structs,
        &[],
        &[]
    ));
    assert!(
        f_loop.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
        "loop-invariant LoadPtr in preheader must NOT sink into loop header"
    );
}

#[test]
fn issue51_schedule_loads_near_use_reorders_independent_and_respects_aliasing() {
    let u8t = IrType::Int(IntType::U8);
    let q10_6 = IrType::Fixed {
        base: IntType::I16,
        frac_bits: 6,
    };
    let ref_ball = IrType::Ref {
        mutable: true,
        inner: Box::new(IrType::Struct(0)),
    };
    let ptr_u8 = IrType::Ref {
        mutable: true,
        inner: Box::new(u8t.clone()),
    };
    let structs = vec![make_ball_struct()];

    // 1. Positive: `b.x` (+1, 2B) and `b.y` (+3, 2B) loaded back-to-back, then `b.x` is
    //    converted & written to `b.x_px` (+9, 1B) before `b.y` is converted & written to `+10`.
    //    `LoadPtr(b.y)` must move after `StorePtr(b.x_px)`.
    let mut f_pos = make_test_fn(
        "sync_px",
        1,
        vec![LocalSlot::new(0, "b".into(), ref_ball.clone(), false)],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: ref_ball.clone(),
                },
                IrInst::FieldAddr {
                    dst: 1,
                    base: 0,
                    byte_offset: 1,
                },
                IrInst::LoadPtr {
                    dst: 2,
                    addr: 1,
                    ty: q10_6.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 3,
                    base: 0,
                    byte_offset: 3,
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: q10_6.clone(),
                    volatile: false,
                },
                IrInst::FixedInt {
                    dst: 5,
                    val: 2,
                    base: IntType::I16,
                    frac_bits: 6,
                },
                IrInst::Cast {
                    dst: 6,
                    val: 5,
                    from_ty: IrType::Int(IntType::I16),
                    to_ty: u8t.clone(),
                },
                IrInst::FieldAddr {
                    dst: 7,
                    base: 0,
                    byte_offset: 9,
                },
                IrInst::StorePtr {
                    addr: 7,
                    val: 6,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::FixedInt {
                    dst: 8,
                    val: 4,
                    base: IntType::I16,
                    frac_bits: 6,
                },
                IrInst::Cast {
                    dst: 9,
                    val: 8,
                    from_ty: IrType::Int(IntType::I16),
                    to_ty: u8t.clone(),
                },
                IrInst::FieldAddr {
                    dst: 10,
                    base: 0,
                    byte_offset: 10,
                },
                IrInst::StorePtr {
                    addr: 10,
                    val: 9,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        }],
        11,
    );
    assert!(schedule_loads_near_use_with_context(
        &mut f_pos,
        &structs,
        &[],
        &[],
        &[]
    ));
    let pos_store_xpx = f_pos.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::StorePtr { addr: 7, .. }))
        .unwrap();
    let pos_load_y = f_pos.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 4, .. }))
        .unwrap();
    assert!(
        pos_load_y > pos_store_xpx,
        "independent LoadPtr(b.y) must be scheduled after disjoint StorePtr(b.x_px):\n{:?}",
        f_pos.blocks[0].insts
    );

    // 2. Negative: StorePtr to an unknown pointer blocks LoadPtr(b.y) from moving past it.
    let mut f_neg = make_test_fn(
        "neg_alias_sched",
        2,
        vec![
            LocalSlot::new(0, "b".into(), ref_ball.clone(), false),
            LocalSlot::new(1, "unk".into(), ptr_u8.clone(), false),
        ],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: ref_ball.clone(),
                },
                IrInst::FieldAddr {
                    dst: 1,
                    base: 0,
                    byte_offset: 9,
                },
                IrInst::LoadPtr {
                    dst: 2,
                    addr: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: ptr_u8.clone(),
                },
                IrInst::ConstInt {
                    dst: 4,
                    ty: u8t.clone(),
                    val: 99,
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 4,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        5,
    );
    schedule_loads_near_use_with_context(&mut f_neg, &structs, &[], &[], &[]);
    let pos_load = f_neg.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. }))
        .unwrap();
    let pos_store = f_neg.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::StorePtr { addr: 3, .. }))
        .unwrap();
    assert!(
        pos_load < pos_store,
        "LoadPtr MUST NOT move past potentially aliasing StorePtr:\n{:?}",
        f_neg.blocks[0].insts
    );
}

#[test]
fn schedule_loads_sinks_extern_in_a_arg_past_sibling_load() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let externs = vec![IrExternFn {
        name: "opn_write".into(),
        params: vec![
            ("reg".into(), u8t.clone(), "A".into()),
            ("val".into(), u8t.clone(), "L".into()),
        ],
        ret: None,
        clobbers: Some(vec!["A".into(), "F".into()]),
        requires_di: false,
        requires_banks: Vec::new(),
        fixed_addr: None,
        no_callback: true,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    }];
    let mut f = make_test_fn(
        "ext_sink",
        2,
        vec![
            LocalSlot::new(0, "off".into(), u8t.clone(), false),
            LocalSlot::new(1, "vp".into(), u16t.clone(), false),
        ],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 0x50,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: u16t.clone(),
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![2, 4],
                },
            ],
            term: Terminator::Return(None),
        }],
        5,
    );
    assert!(schedule_loads_near_use_with_context(
        &mut f,
        &[],
        &[],
        &[],
        &externs
    ));
    let pos_add = f.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::BinOp { dst: 2, .. }))
        .unwrap();
    let pos_load = f.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 4, .. }))
        .unwrap();
    assert!(
        pos_load < pos_add,
        "in-A arg computation must sink past sibling LoadPtr:\n{:?}",
        f.blocks[0].insts
    );
}
