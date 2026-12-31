//! Inlining between resident code and overlays.

use super::*;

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
            vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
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
                LocalSlot::new(0, "x".into(), u8t.clone(), false),
                LocalSlot::new(1, "i".into(), u8t.clone(), true),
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
        vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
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
        vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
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
        vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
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
        vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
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
