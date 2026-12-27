use super::*;

#[test]
fn prioritizes_small_hot_leaves_before_large_helpers_and_caps_multisite_medium_bloat() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mut prog = IrProgram::default();
    prog.globals.push(crate::IrGlobal {
        name: "G_BALLS".into(),
        ty: IrType::Array {
            elem: Box::new(u16t.clone()),
            len: 4,
        },
        is_pub: false,
        mutable: true,
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_extern: false,
        align: 1,
        soa: false,
        space: None,
        owner_state: None,
        owned_by_irq: None,
        export_name: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: vec![],
    });

    let make_indexed_leaf = |id: u32, name: &str, extra_insts: usize| {
        let mut insts = vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            },
            IrInst::Cast {
                dst: 1,
                val: 0,
                from_ty: u8t.clone(),
                to_ty: u16t.clone(),
            },
            IrInst::AddrGlobal { dst: 2, global: 0 },
            IrInst::IndexAddr {
                dst: 3,
                base: 2,
                index: 1,
                elem_size: 2,
                len: 4,
                site_id: 0,
            },
            IrInst::LoadPtr {
                dst: 4,
                addr: 3,
                ty: u16t.clone(),
                volatile: false,
            },
        ];
        let mut cur_val = 4u32;
        let mut next_v = 5u32;
        for k in 0..extra_insts {
            let c = next_v;
            let sum = next_v + 1;
            next_v += 2;
            insts.push(IrInst::ConstInt {
                dst: c,
                ty: u16t.clone(),
                val: (k as i64) + 1,
            });
            insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: cur_val,
                rhs: c,
                site_id: 0,
            });
            cur_val = sum;
        }
        insts.push(IrInst::StorePtr {
            addr: 3,
            val: cur_val,
            ty: u16t.clone(),
            volatile: true,
        });
        make_test_fn(
            id,
            name,
            false,
            1,
            vec![LocalSlot {
                id: 0,
                name: "bi".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(None),
            }],
            next_v,
        )
    };

    // 0: sync_ball_px (25 insts, <= 36): hot small leaf called AFTER larger helpers.
    prog.functions.push(make_indexed_leaf(0, "sync_ball_px", 9));
    // 1: guard_right_divider (35 insts, <= 36): hot small leaf called AFTER larger helpers.
    prog.functions
        .push(make_indexed_leaf(1, "guard_right_divider", 14));
    // 2: medium_fit_leaf (65 insts, <= 72): larger than small leaves; tight caller budget must
    // inline #0 and #1 BEFORE #2.
    prog.functions
        .push(make_indexed_leaf(2, "medium_fit_leaf", 29));
    // 3: push_and_reflect (77 insts, > MAX_HOT_LEAF_HELPER_INSTS=72): 5 hot sites, must stay out-of-line.
    prog.functions
        .push(make_indexed_leaf(3, "push_and_reflect", 35));
    // 4: collide_defenses (179 insts, > MAX_HOT_SINGLE_CALLER_INSTS=140): 1 hot site, must stay out-of-line.
    prog.functions
        .push(make_indexed_leaf(4, "collide_defenses", 86));

    // 5: hot step_ball_substep (~735 insts before inlining) calls large/medium helpers FIRST,
    // then small leaves LAST. Budget (MAX_HOT_CALLER_INSTS_AFTER_INLINE = 800) only fits #0 + #1
    // (~795), NOT #2 (45 insts -> would starve #0 or #1 if order wasn't sorted by size).
    let mut step_insts = vec![
        IrInst::LoadLocal {
            dst: 0,
            slot: 0,
            ty: u8t.clone(),
        },
        IrInst::AddrGlobal { dst: 1, global: 0 },
        IrInst::ConstInt {
            dst: 2,
            ty: u16t.clone(),
            val: 1,
        },
    ];
    let mut step_v = 3u32;
    for _ in 0..241 {
        let lv = step_v;
        let av = step_v + 1;
        step_v += 2;
        step_insts.push(IrInst::LoadPtr {
            dst: lv,
            addr: 1,
            ty: u16t.clone(),
            volatile: true,
        });
        step_insts.push(IrInst::BinOp {
            dst: av,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: u16t.clone(),
            lhs: lv,
            rhs: 2,
            site_id: 0,
        });
        step_insts.push(IrInst::StorePtr {
            addr: 1,
            val: av,
            ty: u16t.clone(),
            volatile: true,
        });
    }
    // Order in IR: collide_defenses (4), push_and_reflect (3), medium_fit_leaf (2),
    // guard_right_divider (1), sync_ball_px (0).
    for callee_id in [4u32, 3, 2, 1, 0] {
        step_insts.push(IrInst::Call {
            dst: None,
            func: callee_id,
            args: vec![0],
            site_id: None,
        });
    }
    prog.functions.push(make_test_fn(
        5,
        "step_ball_substep",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "bi".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: step_insts,
            term: Terminator::Return(None),
        }],
        step_v,
    ));

    // 6: second hot helper calling push_and_reflect 4 times + medium_fit_leaf + guard_right_divider + sync_ball_px.
    prog.functions.push(make_test_fn(
        6,
        "collide_walls",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "bi".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 2,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 1,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        1,
    ));

    // 7: pub fn physics_step_frame() loop calling #5 and #6 so both are loop_hot.
    prog.functions.push(make_test_fn(
        7,
        "physics_step_frame",
        true,
        0,
        vec![LocalSlot {
            id: 0,
            name: "bi".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        IrType::Unit,
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 0,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 3,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 3,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::Call {
                        dst: None,
                        func: 5,
                        args: vec![4],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 6,
                        args: vec![4],
                        site_id: None,
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 6,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ],
        7,
    ));

    // 8: cold caller keeps medium_fit_leaf multi-caller so it remains subject to caller_limit.
    prog.functions.push(make_test_fn(
        8,
        "cold_medium_user",
        true,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 0,
                },
                IrInst::Call {
                    dst: None,
                    func: 2,
                    args: vec![0],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        1,
    ));

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed);
    verify::verify_program(&prog).expect("MIR must verify after prioritized inlining");

    let count_calls_to = |fn_idx: usize, target: u32| -> usize {
        prog.functions[fn_idx]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::Call { func, .. } if *func == target))
            .count()
    };

    // step_ball_substep must prioritize sync_ball_px (0) and guard_right_divider (1),
    // leaving medium_fit_leaf (2), push_and_reflect (3), and collide_defenses (4) out-of-line.
    assert_eq!(count_calls_to(5, 0), 0, "sync_ball_px must inline first");
    assert_eq!(
        count_calls_to(5, 1),
        0,
        "guard_right_divider must inline before medium_fit_leaf"
    );
    assert_eq!(
        count_calls_to(5, 2),
        1,
        "medium_fit_leaf must stay out-of-line once caller budget is nearly full"
    );
    assert_eq!(
        count_calls_to(5, 3),
        1,
        "5-site medium push_and_reflect must stay out-of-line"
    );
    assert_eq!(
        count_calls_to(5, 4),
        1,
        "oversize single-caller collide_defenses must stay out-of-line"
    );
    assert!(!prog.functions[3].blocks.is_empty());
    assert!(!prog.functions[4].blocks.is_empty());
}

#[test]
fn prevents_resident_helper_inlining_into_overlays_and_respects_inline_hints() {
    let u8t = IrType::Int(IntType::U8);
    let mut prog = IrProgram::default();
    prog.machines.push(crate::MachineDef {
        id: 0,
        name: "Game".into(),
        strict_transitions: false,
        smc: false,
        shared_fields: vec![],
        initial_state: 0,
        transitions: vec![0, 0, 0],
        tag_offset: 0,
        payload_offset: 2,
        total_size: 2,
        states: vec![
            crate::StateDef {
                id: 0,
                name: "Boot".into(),
                parent: None,
                is_leaf: true,
                initial_child: None,
                leaf_range: (0, 0),
                fields: vec![],
                size: 0,
                on_enter: None,
                on_exit: None,
                methods: HashMap::new(),
                overlay_slot: None,
                swap_boundary: false,
                code_space: None,
                extra_code_spaces: vec![],
            },
            crate::StateDef {
                id: 1,
                name: "Stage1".into(),
                parent: None,
                is_leaf: true,
                initial_child: None,
                leaf_range: (1, 1),
                fields: vec![],
                size: 0,
                on_enter: None,
                on_exit: None,
                methods: [("tick".to_string(), 5u32)].into_iter().collect(),
                overlay_slot: None,
                swap_boundary: true,
                code_space: None,
                extra_code_spaces: vec![],
            },
            crate::StateDef {
                id: 2,
                name: "Stage2".into(),
                parent: None,
                is_leaf: true,
                initial_child: None,
                leaf_range: (2, 2),
                fields: vec![],
                size: 0,
                on_enter: None,
                on_exit: None,
                methods: [("tick".to_string(), 6u32)].into_iter().collect(),
                overlay_slot: None,
                swap_boundary: true,
                code_space: None,
                extra_code_spaces: vec![],
            },
        ],
    });

    let make_leaf = |id: u32, name: &str, arith_pairs: usize, hint: InlineHint| {
        let mut insts = vec![IrInst::LoadLocal {
            dst: 0,
            slot: 0,
            ty: u8t.clone(),
        }];
        let mut cur = 0u32;
        let mut nv = 1u32;
        for _ in 0..arith_pairs {
            let c = nv;
            let s = nv + 1;
            nv += 2;
            insts.push(IrInst::ConstInt {
                dst: c,
                ty: u8t.clone(),
                val: 3,
            });
            insts.push(IrInst::BinOp {
                dst: s,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: cur,
                rhs: c,
                site_id: 0,
            });
            cur = s;
        }
        let mut f = make_test_fn(
            id,
            name,
            false,
            1,
            vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            u8t.clone(),
            vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(Some(cur)),
            }],
            nv,
        );
        f.inline_hint = hint;
        f
    };

    // 0: stage_common_flash_target (~20 insts, Resident): called from loops in Stage1 and Stage2.
    prog.functions.push(make_leaf(
        0,
        "stage_common_flash_target",
        9,
        InlineHint::Auto,
    ));
    // 1: tiny_resident_leaf (<= 6 insts, Resident): still allowed inside overlays.
    prog.functions
        .push(make_leaf(1, "tiny_resident_leaf", 1, InlineHint::Auto));
    // 2: explicit_inline_helper (~16 insts, Resident, #[inline]): allowed even in overlays.
    prog.functions.push(make_leaf(
        2,
        "explicit_inline_helper",
        7,
        InlineHint::Always,
    ));
    // 3: never_inline_helper (~4 insts, #[inline(never)]): never inlined anywhere.
    prog.functions
        .push(make_leaf(3, "never_inline_helper", 1, InlineHint::Never));
    // 4: cold_helper (~4 insts, #[cold]): never inlined anywhere.
    prog.functions
        .push(make_leaf(4, "cold_helper", 1, InlineHint::Never));

    // Unannotated overlay helpers reached exclusively from Stage1::tick (5) and Stage2::tick (6)
    // or directly inside Stage1/Stage2 with hot loops.
    let make_ovl_loop_fn = |id: u32, name: &str, owner: (u32, u8), overlay_state: &str| {
        let mut f = make_test_fn(
            id,
            name,
            false,
            1,
            vec![
                LocalSlot {
                    id: 0,
                    name: "x".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "i".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
            ],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 0,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 4,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::Call {
                            dst: Some(5),
                            func: 0,
                            args: vec![4],
                            site_id: None,
                        },
                        IrInst::Call {
                            dst: Some(6),
                            func: 1,
                            args: vec![5],
                            site_id: None,
                        },
                        IrInst::Call {
                            dst: Some(7),
                            func: 2,
                            args: vec![6],
                            site_id: None,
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
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 9,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 10,
                        slot: 1,
                        ty: u8t.clone(),
                    }],
                    term: Terminator::Return(Some(10)),
                },
            ],
            11,
        );
        f.owner_state = Some(owner);
        f.overlay_state = Some(("ovl".into(), overlay_state.into()));
        f
    };
    // 5: Stage1::tick (inherits into overlay loop helper)
    prog.functions
        .push(make_ovl_loop_fn(5, "Stage1::tick", (0, 1), "Stage1"));
    // 6: Stage2::tick
    prog.functions
        .push(make_ovl_loop_fn(6, "Stage2::tick", (0, 2), "Stage2"));

    // 7: unannotated helper called ONLY by Stage2::tick -> placement inferred as Boundary(0, 2)
    let mut s2_helper = make_ovl_loop_fn(7, "s2_try_volt_chain", (0, 2), "Stage2");
    s2_helper.owner_state = None;
    s2_helper.overlay_state = None;
    prog.functions.push(s2_helper);
    prog.functions[6].blocks[2].insts.push(IrInst::Call {
        dst: Some(11),
        func: 7,
        args: vec![4],
        site_id: None,
    });
    prog.functions[6].blocks[3].insts.insert(
        0,
        IrInst::Call {
            dst: Some(12),
            func: 7,
            args: vec![0],
            site_id: None,
        },
    );
    // Define v=0 in bb3 or load slot 0 cleanly:
    prog.functions[6].blocks[3].insts.insert(
        0,
        IrInst::LoadLocal {
            dst: 13,
            slot: 0,
            ty: u8t.clone(),
        },
    );
    prog.functions[6].blocks[3].insts[1] = IrInst::Call {
        dst: Some(12),
        func: 7,
        args: vec![13],
        site_id: None,
    };
    prog.functions[6].next_val = 14;

    // 8: Resident loop calling #[inline(never)] and #[cold]
    let mut res_caller = make_ovl_loop_fn(8, "main", (0, 0), "Boot");
    res_caller.is_pub = true;
    res_caller.owner_state = None;
    res_caller.overlay_state = None;
    res_caller.blocks[2].insts = vec![
        IrInst::LoadLocal {
            dst: 4,
            slot: 0,
            ty: u8t.clone(),
        },
        IrInst::Call {
            dst: Some(5),
            func: 3,
            args: vec![4],
            site_id: None,
        },
        IrInst::Call {
            dst: Some(6),
            func: 4,
            args: vec![5],
            site_id: None,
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
            site_id: 0,
        },
        IrInst::StoreLocal {
            slot: 1,
            val: 9,
            ty: u8t.clone(),
        },
    ];
    prog.functions.push(res_caller);

    inline_functions(&mut prog, &OptConfig::default());
    verify::verify_program(&prog).expect("MIR must verify after placement-aware inlining");

    let calls_to = |fn_idx: usize, target: u32| -> usize {
        prog.functions[fn_idx]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::Call { func, .. } if *func == target))
            .count()
    };

    // stage_common_flash_target (0) must NOT inline into Stage1::tick (5), Stage2::tick (6), or s2_try_volt_chain (7)
    assert_eq!(
        calls_to(5, 0),
        1,
        "Stage1 must keep call to Resident stage_common_flash_target"
    );
    assert_eq!(
        calls_to(6, 0),
        1,
        "Stage2 must keep call to Resident stage_common_flash_target"
    );
    assert_eq!(
        calls_to(7, 0),
        1,
        "unannotated Stage2 helper must keep call to Resident stage_common_flash_target"
    );
    // tiny_resident_leaf (1) and #[inline] explicit_inline_helper (2) DO inline into overlays
    assert_eq!(calls_to(5, 1), 0);
    assert_eq!(calls_to(5, 2), 0);
    assert_eq!(calls_to(7, 1), 0);
    assert_eq!(calls_to(7, 2), 0);
    // #[inline(never)] (3) and #[cold] (4) must NOT inline into Resident main (8)
    assert_eq!(calls_to(8, 3), 1, "#[inline(never)] must stay out-of-line");
    assert_eq!(calls_to(8, 4), 1, "#[cold] must stay out-of-line");
}

#[test]
fn issue140_multi_site_fixed_mul_helper_stays_out_of_line() {
    let q88 = IrType::Fixed {
        base: IntType::I16,
        frac_bits: 8,
    };
    let u8t = IrType::Int(IntType::U8);

    // Build a 7-multiply fixed-point helper (~17 IR insts + 7*3 runtime-call weight = 39 > 36)
    // that must NOT be treated as a leaf or duplicated into 4 hot callers.
    let mut h_insts = vec![
        IrInst::LoadLocal {
            dst: 0,
            slot: 0,
            ty: q88.clone(),
        },
        IrInst::LoadLocal {
            dst: 1,
            slot: 1,
            ty: q88.clone(),
        },
    ];
    let mut cur = 0u32;
    let mut next_v = 2u32;
    for _ in 0..7 {
        let m = next_v;
        next_v += 1;
        h_insts.push(IrInst::BinOp {
            dst: m,
            op: IrBinOp::Mul,
            mode: ArithMode::Wrapping,
            ty: q88.clone(),
            lhs: cur,
            rhs: 1,
            site_id: 0,
        });
        let a = next_v;
        next_v += 1;
        h_insts.push(IrInst::BinOp {
            dst: a,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: q88.clone(),
            lhs: m,
            rhs: 1,
            site_id: 0,
        });
        cur = a;
    }
    let helper = IrFunction {
        id: 0,
        name: "push_and_reflect".into(),
        is_pub: false,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "a".into(),
                ty: q88.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "b".into(),
                ty: q88.clone(),
                mutable: false,
            },
        ],
        ret_ty: q88.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: h_insts,
            term: Terminator::Return(Some(cur)),
        }],
        next_val: next_v,
    };
    assert!(
        !is_leaf_fn(&helper),
        "fixed-point multiply helper must not be classified as leaf"
    );

    let mut functions = vec![helper];
    for ci in 1u32..=4u32 {
        // Each caller calls push_and_reflect inside a bounded loop.
        functions.push(IrFunction {
            id: ci,
            name: format!("caller_{ci}"),
            is_pub: true,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "x".into(),
                    ty: q88.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 1,
                    name: "y".into(),
                    ty: q88.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 2,
                    name: "i".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
            ],
            ret_ty: q88.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 0,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 4,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 0,
                            ty: q88.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 1,
                            ty: q88.clone(),
                        },
                        IrInst::Call {
                            dst: Some(6),
                            func: 0,
                            args: vec![4, 5],
                            site_id: None,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 6,
                            ty: q88.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 2,
                            ty: u8t.clone(),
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
                            lhs: 7,
                            rhs: 8,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 9,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 10,
                        slot: 0,
                        ty: q88.clone(),
                    }],
                    term: Terminator::Return(Some(10)),
                },
            ],
            next_val: 11,
        });
    }

    let mut prog = IrProgram {
        functions,
        opt_goal: OptGoal::Speed,
        ..Default::default()
    };
    inline_functions(&mut prog, &OptConfig::default());
    for ci in 1..=4 {
        let still_calls = prog.functions[ci]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, IrInst::Call { func: 0, .. }));
        assert!(
            still_calls,
            "caller_{ci} must keep call to multi-site fixed-mul helper push_and_reflect"
        );
    }
}

#[test]
fn issue156_two_site_hot_mul32_helper_inlines_in_speed_mode() {
    // #156: A call-free helper containing a 32-bit mul (runtime helper) that has ~42
    // IR insts and is called at 2 sites inside a hot loop should still inline under
    // OptGoal::Speed (hot_dup_sites == 1), unlike 4+-site helpers (#140).
    let i32t = IrType::Int(IntType::I32);
    let u8t = IrType::Int(IntType::U8);

    let mut helper_insts = vec![
        IrInst::LoadLocal {
            dst: 0,
            slot: 0,
            ty: i32t.clone(),
        },
        IrInst::LoadLocal {
            dst: 1,
            slot: 1,
            ty: i32t.clone(),
        },
        IrInst::BinOp {
            dst: 2,
            op: IrBinOp::Mul,
            mode: ArithMode::Wrapping,
            ty: i32t.clone(),
            lhs: 0,
            rhs: 1,
            site_id: 0,
        },
    ];
    let mut prev = 2u32;
    let mut nv = 3u32;
    for _ in 0..38 {
        let d = nv;
        nv += 1;
        helper_insts.push(IrInst::BinOp {
            dst: d,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: i32t.clone(),
            lhs: prev,
            rhs: 0,
            site_id: 0,
        });
        prev = d;
    }
    let helper = IrFunction {
        id: 0,
        name: "seg_proj_tq8".into(),
        is_pub: false,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "a".into(),
                ty: i32t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "b".into(),
                ty: i32t.clone(),
                mutable: false,
            },
        ],
        ret_ty: i32t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: helper_insts,
            term: Terminator::Return(Some(prev)),
        }],
        next_val: nv,
    };
    assert!(!is_leaf_fn(&helper));
    assert!(is_call_free_fn(&helper));

    let caller = IrFunction {
        id: 1,
        name: "collide_walls".into(),
        is_pub: true,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "a".into(),
                ty: i32t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "b".into(),
                ty: i32t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 2,
                name: "i".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            LocalSlot {
                id: 3,
                name: "acc".into(),
                ty: i32t.clone(),
                mutable: true,
            },
        ],
        ret_ty: i32t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: i32t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 3,
                        val: 1,
                        ty: i32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 2,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 4,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 4,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 0,
                        ty: i32t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 1,
                        ty: i32t.clone(),
                    },
                    IrInst::Call {
                        dst: Some(7),
                        func: 0,
                        args: vec![5, 6],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: Some(8),
                        func: 0,
                        args: vec![6, 5],
                        site_id: None,
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: i32t.clone(),
                        lhs: 7,
                        rhs: 8,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 3,
                        val: 9,
                        ty: i32t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 10,
                        slot: 2,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 11,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 12,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 10,
                        rhs: 11,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 12,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::LoadLocal {
                    dst: 13,
                    slot: 3,
                    ty: i32t.clone(),
                }],
                term: Terminator::Return(Some(13)),
            },
        ],
        next_val: 14,
    };

    let mut prog = IrProgram {
        functions: vec![helper, caller],
        opt_goal: OptGoal::Speed,
        ..Default::default()
    };
    inline_functions(&mut prog, &OptConfig::default());
    let still_calls = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::Call { func: 0, .. }));
    assert!(
        !still_calls,
        "collide_walls must inline 2-site hot call-free mul32 helper under OptGoal::Speed"
    );
}

#[test]
fn issue146_size_goal_inlines_small_two_site_leaf_helper() {
    // #146: Under OptGoal::Size, a small private leaf helper called from 2 sites
    // (e.g. `s5b_atk_reset`, ~14 IR insts) should still inline so the out-of-line
    // body + call/ret overhead are eliminated.
    let u8t = IrType::Int(IntType::U8);
    let mut h_insts = vec![IrInst::LoadLocal {
        dst: 0,
        slot: 0,
        ty: u8t.clone(),
    }];
    let mut prev = 0u32;
    let mut nv = 1u32;
    for k in 1..=4 {
        let c = nv;
        nv += 1;
        let d = nv;
        nv += 1;
        h_insts.push(IrInst::ConstInt {
            dst: c,
            ty: u8t.clone(),
            val: k,
        });
        h_insts.push(IrInst::BinOp {
            dst: d,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: u8t.clone(),
            lhs: prev,
            rhs: c,
            site_id: 0,
        });
        prev = d;
    }
    let helper = IrFunction {
        id: 0,
        name: "s5b_atk_reset".into(),
        is_pub: false,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: h_insts,
            term: Terminator::Return(Some(prev)),
        }],
        next_val: nv,
    };
    let caller = IrFunction {
        id: 1,
        name: "stage5b_handler".into(),
        is_pub: true,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        ret_ty: u8t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        requires_banks: Vec::new(),
        requires_di: false,
        overlay_state: None,
        owner_state: None,
        mock_target: None,
        export_name: None,
        cycle_budget: None,
        loop_bounds: HashMap::new(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: Some(2),
                    func: 0,
                    args: vec![1],
                    site_id: None,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        next_val: 3,
    };
    let mut prog = IrProgram {
        functions: vec![helper, caller],
        opt_goal: OptGoal::Size,
        ..Default::default()
    };
    inline_functions(&mut prog, &OptConfig::default());
    let still_calls = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::Call { func: 0, .. }));
    assert!(
        !still_calls,
        "OptGoal::Size must inline small 2-site private leaf helper"
    );
}

#[test]
fn main_event_loop_ignores_unreachable_switch_default_exit() {
    let u8t = IrType::Int(IntType::U8);

    let make_program = |default_term: Terminator| {
        let helper = make_test_fn(
            0,
            "handle_cmd",
            false,
            0,
            vec![],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
            0,
        );
        // main:
        // bb0 -> Goto(bb1)
        // bb1 (header): cond = ConstInt(1); Branch { cond, then_bb: bb2, else_bb: bb3 }
        // bb2: Call(helper); Goto(bb1)
        // bb3: Branch { cond, then_bb: bb4, else_bb: bb5 }
        // bb4: Call(helper); Goto(bb1)
        // bb5: default_term (Unreachable or Return)
        let main_fn = make_test_fn(
            1,
            "main",
            true,
            0,
            vec![],
            IrType::Unit,
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 1,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![],
                        site_id: None,
                    }],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 4,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![],
                        site_id: None,
                    }],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: default_term,
                },
            ],
            1,
        );
        IrProgram {
            functions: vec![helper, main_fn],
            ..Default::default()
        }
    };

    // Exhaustive enum match: default is Terminator::Unreachable -> still an event loop.
    let prog_unreach = make_program(Terminator::Unreachable);
    let info_unreach = compute_loop_hot_info(&prog_unreach);
    assert!(
        info_unreach.loop_bbs[1].is_empty(),
        "main event loop with Switch default -> Unreachable must not be treated as a hot computation loop"
    );
    assert!(
        !info_unreach.loop_hot_fns[0],
        "callees of main event loop with Switch default -> Unreachable must not be marked hot"
    );

    // Real exit: default is Terminator::Return(None) -> computation loop, marks callee hot.
    let prog_ret = make_program(Terminator::Return(None));
    let info_ret = compute_loop_hot_info(&prog_ret);
    assert!(
        info_ret.loop_hot_fns[0],
        "loop with a real Return exit and no ExternCall/StateDispatch must still mark callees hot"
    );
}

#[test]
fn issue249_inlines_same_overlay_always_and_blocks_cross_overlay() {
    let mut prog = IrProgram {
        machines: vec![crate::MachineDef {
            id: 0,
            name: "Game".into(),
            strict_transitions: false,
            smc: false,
            shared_fields: vec![],
            initial_state: 0,
            transitions: vec![0, 0, 0],
            tag_offset: 0,
            payload_offset: 2,
            total_size: 2,
            states: vec![
                crate::StateDef {
                    id: 0,
                    name: "Boot".into(),
                    parent: None,
                    is_leaf: true,
                    initial_child: None,
                    leaf_range: (0, 0),
                    fields: vec![],
                    size: 0,
                    on_enter: None,
                    on_exit: None,
                    methods: HashMap::new(),
                    overlay_slot: None,
                    swap_boundary: false,
                    code_space: None,
                    extra_code_spaces: vec![],
                },
                crate::StateDef {
                    id: 1,
                    name: "Stage1".into(),
                    parent: Some(0),
                    is_leaf: true,
                    initial_child: None,
                    leaf_range: (1, 1),
                    fields: vec![],
                    size: 0,
                    on_enter: None,
                    on_exit: None,
                    methods: HashMap::new(),
                    overlay_slot: Some("ovl".into()),
                    swap_boundary: true,
                    code_space: None,
                    extra_code_spaces: vec![],
                },
                crate::StateDef {
                    id: 2,
                    name: "Stage2".into(),
                    parent: Some(0),
                    is_leaf: true,
                    initial_child: None,
                    leaf_range: (2, 2),
                    fields: vec![],
                    size: 0,
                    on_enter: None,
                    on_exit: None,
                    methods: HashMap::new(),
                    overlay_slot: Some("ovl".into()),
                    swap_boundary: true,
                    code_space: None,
                    extra_code_spaces: vec![],
                },
            ],
        }],
        ..Default::default()
    };

    let u8t = IrType::Int(IntType::U8);

    // 0: #[inline(always)] #[overlay(Game::Stage1)] fn always_s1(x: u8) -> u8 { x }
    let mut always_s1 = make_test_fn(
        0,
        "always_s1",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    always_s1.inline_hint = InlineHint::Always;
    always_s1.owner_state = Some((0, 1));
    always_s1.overlay_state = Some(("ovl".into(), "Stage1".into()));

    // 1: #[overlay(Game::Stage1)] fn tiny_s1(x: u8) -> u8 { x }
    let mut tiny_s1 = make_test_fn(
        1,
        "tiny_s1",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    tiny_s1.owner_state = Some((0, 1));
    tiny_s1.overlay_state = Some(("ovl".into(), "Stage1".into()));

    // 2: pub #[overlay(Game::Stage1)] fn caller_s1(x: u8) -> u8
    let mut caller_s1 = make_test_fn(
        2,
        "caller_s1",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::Call {
                    dst: Some(2),
                    func: 1,
                    args: vec![1],
                    site_id: None,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        3,
    );
    caller_s1.owner_state = Some((0, 1));
    caller_s1.overlay_state = Some(("ovl".into(), "Stage1".into()));

    // 3: pub #[overlay(Game::Stage2)] fn caller_s2(x: u8) -> u8 (calls always_s1 across overlay)
    let mut caller_s2 = make_test_fn(
        3,
        "caller_s2",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: false,
        }],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        2,
    );
    caller_s2.owner_state = Some((0, 2));
    caller_s2.overlay_state = Some(("ovl".into(), "Stage2".into()));

    prog.functions = vec![always_s1, tiny_s1, caller_s1, caller_s2];

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed, "same-overlay functions should inline");

    let s1_calls: Vec<u32> = prog.functions[2]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i {
            IrInst::Call { func, .. } => Some(*func),
            _ => None,
        })
        .collect();
    assert!(
        s1_calls.is_empty(),
        "caller_s1 should inline both always_s1 and tiny_s1, remaining calls: {s1_calls:?}"
    );

    let s2_calls: Vec<u32> = prog.functions[3]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i {
            IrInst::Call { func, .. } => Some(*func),
            _ => None,
        })
        .collect();
    assert_eq!(
        s2_calls,
        vec![0],
        "caller_s2 must not inline cross-overlay always_s1"
    );

    assert!(
        prog.functions[1].blocks.is_empty(),
        "tiny_s1 had all call sites inlined and should be cleared"
    );
    assert!(
        !prog.functions[0].blocks.is_empty(),
        "always_s1 still has a cross-overlay caller and must be kept"
    );
    verify::verify_program(&prog).expect("MIR must verify");
}

#[test]
fn issue280_inlines_pub_asm_leaf_into_hot_speed_caller_only() {
    let i32t = IrType::Int(IntType::I32);
    // 0: pub fn sat16_asm(x: i32) -> i32 (1-insn asm! wrapper)
    let sat16 = make_test_fn(
        0,
        "sat16_asm",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: i32t.clone(),
            mutable: false,
        }],
        i32t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: i32t.clone(),
                },
                IrInst::InlineAsm(Box::new(crate::InlineAsmInst {
                    template: "ssat r0, #16, r0".into(),
                    inputs: vec![("r0".into(), 0, i32t.clone())],
                    outputs: vec![],
                    dst: Some(("r0".into(), 1, i32t.clone())),
                    clobbers: Some(vec!["r0".into()]),
                })),
            ],
            term: Terminator::Return(Some(1)),
        }],
        2,
    );

    // 1: #[hot] pub fn hot_caller(x: i32) -> i32
    let mut hot_caller = make_test_fn(
        1,
        "hot_caller",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: i32t.clone(),
            mutable: false,
        }],
        i32t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: i32t.clone(),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        2,
    );
    hot_caller.is_hot = true;

    // 2: cold pub fn cold_caller(x: i32) -> i32
    let cold_caller = make_test_fn(
        2,
        "cold_caller",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: i32t.clone(),
            mutable: false,
        }],
        i32t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: i32t.clone(),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        2,
    );

    let mut prog = IrProgram {
        opt_goal: OptGoal::Size,
        functions: vec![sat16, hot_caller, cold_caller],
        ..Default::default()
    };
    prog.fn_opt_goals.insert(1, OptGoal::Speed);

    inline_functions(&mut prog, &OptConfig::default());

    let hot_has_call = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::Call { .. }));
    let hot_has_asm = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::InlineAsm(_)));
    let cold_has_call = prog.functions[2]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::Call { .. }));

    assert!(!hot_has_call, "hot_caller must inline pub asm! leaf");
    assert!(hot_has_asm, "hot_caller must contain inlined InlineAsm");
    assert!(
        cold_has_call,
        "cold OptGoal::Size caller must not inline pub leaf"
    );
    assert!(
        !prog.functions[0].blocks.is_empty(),
        "pub callee must remain intact for external callers"
    );
    verify::verify_program(&prog).expect("MIR must verify");
}

#[test]
fn issue293_does_not_auto_inline_loop_callee_into_loop_caller() {
    let u32t = IrType::Int(IntType::U32);
    // Private single-caller callee with a natural loop (e.g. `decode_block`).
    let loop_callee = make_test_fn(
        0,
        "decode_block",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "n".into(),
            ty: u32t.clone(),
            mutable: true,
        }],
        u32t.clone(),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Ne,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 1,
                        mode: ArithMode::Wrapping,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 3,
                        val: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Sub,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 3,
                        mode: ArithMode::Wrapping,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 4,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::ConstInt {
                    dst: 5,
                    val: 0,
                    ty: u32t.clone(),
                }],
                term: Terminator::Return(Some(5)),
            },
        ],
        6,
    );

    // Caller with its own natural loop calling `decode_block`.
    let loop_caller = make_test_fn(
        1,
        "render_frame",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "k".into(),
            ty: u32t.clone(),
            mutable: true,
        }],
        IrType::Unit,
        vec![
            BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Ne,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 1,
                        mode: ArithMode::Wrapping,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::Call {
                        dst: Some(3),
                        func: 0,
                        args: vec![0],
                        site_id: None,
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        val: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Sub,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 4,
                        mode: ArithMode::Wrapping,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 5,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ],
        6,
    );

    let mut prog = IrProgram {
        opt_goal: OptGoal::Speed,
        functions: vec![loop_callee, loop_caller],
        ..Default::default()
    };
    inline_functions(&mut prog, &OptConfig::default());

    let caller_still_calls = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::Call { func: 0, .. }));
    assert!(
        caller_still_calls,
        "issue #293: loop-containing callee must not auto-inline into loop-containing caller"
    );
    assert!(
        !prog.functions[0].blocks.is_empty(),
        "callee body must remain intact"
    );
    verify::verify_program(&prog).expect("MIR must verify");
}

#[test]
fn inlines_tiny_leaf_even_when_caller_exceeds_size_budget() {
    let i32t = IrType::Int(IntType::I32);
    let make_tiny_leaf = |id: u32, name: &str, is_pub: bool| {
        make_test_fn(
            id,
            name,
            is_pub,
            2,
            vec![
                LocalSlot {
                    id: 0,
                    name: "a".into(),
                    ty: i32t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "b".into(),
                    ty: i32t.clone(),
                    mutable: false,
                },
            ],
            i32t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: i32t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: i32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Mul,
                        ty: i32t.clone(),
                        lhs: 0,
                        rhs: 1,
                        mode: ArithMode::Wrapping,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        val: 16,
                        ty: i32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Shr,
                        ty: i32t.clone(),
                        lhs: 2,
                        rhs: 3,
                        mode: ArithMode::Wrapping,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(4)),
            }],
            5,
        )
    };

    let priv_tiny = make_tiny_leaf(0, "priv_mul_shr16", false);
    let pub_tiny = make_tiny_leaf(1, "pub_mul_shr16", true);

    // Build an oversized cold caller (> wide_16_32bit().max_caller_insts_after_inline)
    // that calls both tiny leaves at 2 sites each (so neither is single-caller).
    let policy = InlinePolicy::wide_16_32bit();
    let mut insts = vec![
        IrInst::LoadLocal {
            dst: 0,
            slot: 0,
            ty: i32t.clone(),
        },
        IrInst::LoadLocal {
            dst: 1,
            slot: 1,
            ty: i32t.clone(),
        },
    ];
    let mut cur = 0u32;
    let mut next_v = 2u32;
    for _ in 0..(policy.max_caller_insts_after_inline / 2 + 20) {
        let sum = next_v;
        next_v += 1;
        insts.push(IrInst::BinOp {
            dst: sum,
            op: IrBinOp::BitXor,
            ty: i32t.clone(),
            lhs: cur,
            rhs: 1,
            mode: ArithMode::Wrapping,
            site_id: 0,
        });
        let add = next_v;
        next_v += 1;
        insts.push(IrInst::BinOp {
            dst: add,
            op: IrBinOp::Add,
            ty: i32t.clone(),
            lhs: sum,
            rhs: 1,
            mode: ArithMode::Wrapping,
            site_id: 0,
        });
        cur = add;
    }
    for callee_id in [0u32, 0, 1, 1] {
        let dst = next_v;
        next_v += 1;
        insts.push(IrInst::Call {
            dst: Some(dst),
            func: callee_id,
            args: vec![cur, 1],
            site_id: None,
        });
        cur = dst;
    }
    let big_caller = make_test_fn(
        2,
        "big_caller",
        true,
        2,
        vec![
            LocalSlot {
                id: 0,
                name: "x".into(),
                ty: i32t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "y".into(),
                ty: i32t.clone(),
                mutable: false,
            },
        ],
        i32t.clone(),
        vec![BasicBlock {
            id: 0,
            insts,
            term: Terminator::Return(Some(cur)),
        }],
        next_v,
    );
    assert!(fn_inst_cost(&big_caller) > policy.max_caller_insts_after_inline);

    let mut prog = IrProgram {
        opt_goal: OptGoal::Speed,
        functions: vec![priv_tiny, pub_tiny, big_caller],
        ..Default::default()
    };
    let cfg = OptConfig {
        inline_policy: policy,
        ..OptConfig::default()
    };
    inline_functions(&mut prog, &cfg);

    let remaining_calls: Vec<u32> = prog.functions[2]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i {
            IrInst::Call { func, .. } => Some(*func),
            _ => None,
        })
        .collect();
    assert!(
        remaining_calls.is_empty(),
        "issue #369: tiny leaves must inline even when caller exceeds size budget, remaining calls: {remaining_calls:?}"
    );
    assert!(
        prog.functions[0].blocks.is_empty(),
        "private tiny leaf should be dead-eliminated after inlining all sites"
    );
    assert!(
        !prog.functions[1].blocks.is_empty(),
        "pub tiny leaf must keep its exported body"
    );
    verify::verify_program(&prog).expect("MIR must verify");
}
