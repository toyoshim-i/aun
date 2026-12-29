use super::*;

#[test]
fn issue957_addr_taken_local_mutated_via_out_param_is_not_const_folded() {
    let mut p = IrProgram::default();
    // fn read_out(out: &mut u8) -> bool { *out = 2; true }
    let mut callee = IrFunction {
        id: 0,
        name: "read_out".into(),
        ret_ty: IrType::Bool,
        param_count: 1,
        next_val: 3,
        ..Default::default()
    };
    callee.locals.push(LocalSlot {
        id: 0,
        name: "out".into(),
        ty: IrType::Ref {
            mutable: true,
            inner: Box::new(IrType::Int(IntType::U8)),
        },
        mutable: false,
        range: None,
        space: None,
    });
    callee.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: IrType::Ref {
                    mutable: true,
                    inner: Box::new(IrType::Int(IntType::U8)),
                },
            },
            IrInst::ConstInt {
                dst: 1,
                ty: IrType::Int(IntType::U8),
                val: 2,
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            },
            IrInst::ConstBool { dst: 2, val: true },
        ],
        term: Terminator::Return(Some(2)),
    });

    // fn step() -> u8 { let mut len = 0u8; read_out(&mut len); if len != 2 { 1 } else { 2 } }
    let mut caller = IrFunction {
        id: 1,
        name: "step".into(),
        ret_ty: IrType::Int(IntType::U8),
        is_pub: true,
        has_enum_match: true,
        next_val: 8,
        ..Default::default()
    };
    caller.locals.push(LocalSlot {
        id: 0,
        name: "len".into(),
        ty: IrType::Int(IntType::U8),
        mutable: true,
        range: None,
        space: None,
    });
    caller.blocks.push(BasicBlock {
        id: 0,
        insts: vec![
            IrInst::ConstInt {
                dst: 0,
                ty: IrType::Int(IntType::U8),
                val: 0,
            },
            IrInst::StoreLocal {
                slot: 0,
                val: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::AddrLocal { dst: 1, slot: 0 },
            IrInst::Call {
                dst: Some(2),
                func: 0,
                args: vec![1],
                site_id: None,
            },
        ],
        term: Terminator::Goto(1),
    });
    caller.blocks.push(BasicBlock {
        id: 1,
        insts: vec![
            IrInst::LoadLocal {
                dst: 3,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            },
            IrInst::ConstInt {
                dst: 4,
                ty: IrType::Int(IntType::U8),
                val: 2,
            },
            IrInst::BinOp {
                dst: 5,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(IntType::U8),
                lhs: 3,
                rhs: 4,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: 5,
            then_bb: 2,
            else_bb: 3,
        },
    });
    caller.blocks.push(BasicBlock {
        id: 2,
        insts: vec![IrInst::ConstInt {
            dst: 6,
            ty: IrType::Int(IntType::U8),
            val: 1,
        }],
        term: Terminator::Return(Some(6)),
    });
    caller.blocks.push(BasicBlock {
        id: 3,
        insts: vec![IrInst::ConstInt {
            dst: 7,
            ty: IrType::Int(IntType::U8),
            val: 2,
        }],
        term: Terminator::Return(Some(7)),
    });

    p.functions.push(callee);
    p.functions.push(caller);

    let changed = fold_proven_branches(&mut p, &crate::opt::OptConfig::default());
    assert!(
        !changed,
        "branch on &mut out-param local must NOT be folded"
    );
    assert!(
        matches!(
            p.functions[1].blocks[1].term,
            Terminator::Branch {
                then_bb: 2,
                else_bb: 3,
                ..
            }
        ),
        "expected Branch preserved, got {:?}",
        p.functions[1].blocks[1].term
    );
}

/// Builds blocks implementing `match v { 0 => 10, 1 => 20, 2 => 30, _ => InvalidEnum }`
/// where `v` is computed by `setup_insts` into `val_id`.
fn build_three_arm_match(
    setup_insts: Vec<IrInst>,
    val_id: ValueId,
    mut next: ValueId,
) -> (Vec<BasicBlock>, ValueId) {
    let u8t = IrType::Int(IntType::U8);
    let c0 = next;
    let eq0 = next + 1;
    let c1 = next + 2;
    let eq1 = next + 3;
    let c2 = next + 4;
    let eq2 = next + 5;
    let r0 = next + 6;
    let r1 = next + 7;
    let r2 = next + 8;
    next += 9;
    let mut bb0_insts = setup_insts;
    bb0_insts.push(IrInst::ConstInt {
        dst: c0,
        ty: u8t.clone(),
        val: 0,
    });
    bb0_insts.push(IrInst::BinOp {
        dst: eq0,
        op: IrBinOp::Eq,
        mode: ArithMode::Wrapping,
        ty: u8t.clone(),
        lhs: val_id,
        rhs: c0,
        site_id: 0,
    });
    let blocks = vec![
        BasicBlock {
            id: 0,
            insts: bb0_insts,
            term: Terminator::Branch {
                cond: eq0,
                then_bb: 3,
                else_bb: 1,
            },
        },
        BasicBlock {
            id: 1,
            insts: vec![
                IrInst::ConstInt {
                    dst: c1,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: eq1,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: val_id,
                    rhs: c1,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: eq1,
                then_bb: 4,
                else_bb: 2,
            },
        },
        BasicBlock {
            id: 2,
            insts: vec![
                IrInst::ConstInt {
                    dst: c2,
                    ty: u8t.clone(),
                    val: 2,
                },
                IrInst::BinOp {
                    dst: eq2,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: val_id,
                    rhs: c2,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: eq2,
                then_bb: 5,
                else_bb: 6,
            },
        },
        BasicBlock {
            id: 3,
            insts: vec![IrInst::ConstInt {
                dst: r0,
                ty: u8t.clone(),
                val: 10,
            }],
            term: Terminator::Return(Some(r0)),
        },
        BasicBlock {
            id: 4,
            insts: vec![IrInst::ConstInt {
                dst: r1,
                ty: u8t.clone(),
                val: 20,
            }],
            term: Terminator::Return(Some(r1)),
        },
        BasicBlock {
            id: 5,
            insts: vec![IrInst::ConstInt {
                dst: r2,
                ty: u8t,
                val: 30,
            }],
            term: Terminator::Return(Some(r2)),
        },
        BasicBlock {
            id: 6,
            insts: vec![IrInst::Panic {
                code: PanicCode::InvalidEnum,
                site_id: 1,
            }],
            term: Terminator::Unreachable,
        },
    ];
    (blocks, next)
}

fn make_two_sibling_state_program(zero_on_enter: bool) -> IrProgram {
    let u8t = IrType::Int(IntType::U8);
    let mut p = IrProgram::default();
    let make_state = |id: u8, name: &str, parent: Option<u8>, is_leaf: bool| StateDef {
        id,
        name: name.into(),
        parent,
        is_leaf,
        initial_child: None,
        leaf_range: (id, id),
        fields: vec![],
        size: 0,
        on_enter: None,
        on_exit: None,
        methods: HashMap::new(),
        overlay_slot: None,
        swap_boundary: false,
        code_space: None,
        extra_code_spaces: vec![],
    };
    p.machines.push(MachineDef {
        id: 0,
        name: "Game".into(),
        strict_transitions: false,
        smc: false,
        shared_fields: vec![],
        initial_state: 1,
        transitions: vec![],
        tag_offset: 0,
        payload_offset: 2,
        total_size: 2,
        states: vec![
            make_state(0, "Root", None, false),
            make_state(1, "Play", Some(0), true),
            make_state(2, "Title", Some(0), true),
        ],
    });
    // Global 0: state-scoped mode in HighWorkRam owned by Game::Play
    p.globals.push(IrGlobal {
        name: "Play__MODE".into(),
        ty: u8t.clone(),
        mutable: true,
        init: vec![0],
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_pub: false,
        is_extern: false,
        align: 1,
        soa: false,
        space: Some("HighWorkRam".into()),
        owner_state: Some((0, 1)),
        owned_by_irq: None,
        export_name: None,
        export_asm_layout: None,
        zero_on_enter,
    });
    // Global 1: sibling state buffer in the same space owned by Game::Title
    p.globals.push(IrGlobal {
        name: "Title__SCRATCH".into(),
        ty: u8t.clone(),
        mutable: true,
        init: vec![0],
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_pub: false,
        is_extern: false,
        align: 1,
        soa: false,
        space: Some("HighWorkRam".into()),
        owner_state: Some((0, 2)),
        owned_by_irq: None,
        export_name: None,
        export_asm_layout: None,
        zero_on_enter: false,
    });

    // fn set_mode(x: u8) { Play__MODE = if x == 0 { 1 } else { 2 }; }
    let writer = IrFunction {
        id: 0,
        name: "set_mode".into(),
        ret_ty: IrType::Unit,
        is_pub: true,
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
        next_val: 7,
        blocks: vec![BasicBlock {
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
                    val: 0,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u8t.clone(),
                    val: 1,
                },
                IrInst::ConstInt {
                    dst: 4,
                    ty: u8t.clone(),
                    val: 2,
                },
                IrInst::Select {
                    dst: 5,
                    cond: 2,
                    true_val: 3,
                    false_val: 4,
                    ty: u8t.clone(),
                },
                IrInst::AddrGlobal { dst: 6, global: 0 },
                IrInst::StorePtr {
                    addr: 6,
                    val: 5,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        }],
        ..Default::default()
    };

    // pub fn step() -> u8 { match Play__MODE { 0 => 10, 1 => 20, 2 => 30, _ => trap } }
    let (blocks, next_val) = build_three_arm_match(
        vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadPtr {
                dst: 1,
                addr: 0,
                ty: u8t.clone(),
                volatile: false,
            },
        ],
        1,
        2,
    );
    let matcher = IrFunction {
        id: 1,
        name: "step".into(),
        ret_ty: u8t,
        is_pub: true,
        has_enum_match: true,
        next_val,
        blocks,
        ..Default::default()
    };
    p.functions.push(writer);
    p.functions.push(matcher);
    p
}

#[test]
fn issue958_state_scoped_zero_on_enter_and_space_global_proves_enum_match() {
    let mut p = make_two_sibling_state_program(true);
    let cfg = crate::opt::OptConfig {
        prove_private_globals: true,
        ..Default::default()
    };
    assert!(fold_proven_branches(&mut p, &cfg));
    assert!(
        matches!(p.functions[1].blocks[2].term, Terminator::Goto(5)),
        "expected final InvalidEnum branch folded to Goto(5), got {:?}",
        p.functions[1].blocks[2].term
    );
}

#[test]
fn issue958_non_zero_on_enter_sibling_overlaid_state_global_is_not_folded() {
    let mut p = make_two_sibling_state_program(false);
    let cfg = crate::opt::OptConfig {
        prove_private_globals: true,
        ..Default::default()
    };
    assert!(
        !fold_proven_branches(&mut p, &cfg),
        "overlaid sibling state buffer without #[zero_on_enter] must NOT be folded"
    );
}

#[test]
fn issue958_private_call_return_summary_proves_caller_enum_match() {
    let u8t = IrType::Int(IntType::U8);
    let mut p = IrProgram::default();

    // fn choose_mode(x: u8) -> u8 { if x == 0 { 0 } else if x == 1 { 1 } else { 2 } }
    let helper = IrFunction {
        id: 0,
        name: "choose_mode".into(),
        ret_ty: u8t.clone(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
        next_val: 8,
        blocks: vec![
            BasicBlock {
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
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![IrInst::ConstInt {
                    dst: 3,
                    ty: u8t.clone(),
                    val: 0,
                }],
                term: Terminator::Return(Some(3)),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 2,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 4,
                        site_id: 0,
                    },
                    IrInst::Select {
                        dst: 7,
                        cond: 6,
                        true_val: 4,
                        false_val: 5,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Return(Some(7)),
            },
        ],
        ..Default::default()
    };

    // pub fn step(x: u8) -> u8 { match choose_mode(x) { 0 => 10, 1 => 20, 2 => 30, _ => trap } }
    let (blocks, next_val) = build_three_arm_match(
        vec![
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
        1,
        2,
    );
    let caller = IrFunction {
        id: 1,
        name: "step".into(),
        ret_ty: u8t.clone(),
        is_pub: true,
        has_enum_match: true,
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u8t, false)],
        next_val,
        blocks,
        ..Default::default()
    };
    p.functions.push(helper);
    p.functions.push(caller);

    assert!(fold_proven_branches(
        &mut p,
        &crate::opt::OptConfig::default()
    ));
    assert!(
        matches!(p.functions[1].blocks[2].term, Terminator::Goto(5)),
        "expected final InvalidEnum branch on helper return folded to Goto(5), got {:?}",
        p.functions[1].blocks[2].term
    );
}

#[test]
fn issue958_unknown_return_is_not_folded() {
    let u8t = IrType::Int(IntType::U8);
    let mut p = IrProgram::default();
    let passthrough = IrFunction {
        id: 0,
        name: "passthrough".into(),
        ret_ty: u8t.clone(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
        next_val: 1,
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            }],
            term: Terminator::Return(Some(0)),
        }],
        ..Default::default()
    };
    let (blocks, next_val) = build_three_arm_match(
        vec![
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
        1,
        2,
    );
    let caller = IrFunction {
        id: 1,
        name: "step".into(),
        ret_ty: u8t.clone(),
        is_pub: true,
        has_enum_match: true,
        param_count: 1,
        locals: vec![LocalSlot::new(0, "x".into(), u8t, false)],
        next_val,
        blocks,
        ..Default::default()
    };
    p.functions.push(passthrough);
    p.functions.push(caller);

    assert!(
        !fold_proven_branches(&mut p, &crate::opt::OptConfig::default()),
        "unknown helper return must NOT fold InvalidEnum branch"
    );
}

#[test]
fn issue971_state_dispatch_return_union_folds_invalid_enum_and_bails_on_unknown_handler() {
    let u8t = IrType::Int(IntType::U8);
    let make_prog = |handler1_known: bool| -> IrProgram {
        let mut p = IrProgram::default();
        p.machines.push(MachineDef {
            id: 0,
            name: "Game".into(),
            strict_transitions: false,
            smc: true,
            shared_fields: vec![],
            states: vec![
                StateDef {
                    id: 0,
                    name: "Oped".into(),
                    parent: None,
                    is_leaf: true,
                    initial_child: None,
                    leaf_range: (0, 0),
                    fields: vec![],
                    size: 0,
                    on_enter: None,
                    on_exit: None,
                    methods: HashMap::from([("app_run".into(), 0)]),
                    overlay_slot: None,
                    swap_boundary: false,
                    code_space: None,
                    extra_code_spaces: vec![],
                },
                StateDef {
                    id: 1,
                    name: "Play".into(),
                    parent: None,
                    is_leaf: true,
                    initial_child: None,
                    leaf_range: (1, 1),
                    fields: vec![],
                    size: 0,
                    on_enter: None,
                    on_exit: None,
                    methods: HashMap::from([("app_run".into(), 1)]),
                    overlay_slot: None,
                    swap_boundary: false,
                    code_space: None,
                    extra_code_spaces: vec![],
                },
            ],
            initial_state: 0,
            transitions: vec![0b10, 0b01],
            tag_offset: 0,
            payload_offset: 1,
            total_size: 1,
        });
        p.globals.push(IrGlobal {
            name: "G_GAME".into(),
            ty: IrType::Machine(0),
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
            export_asm_layout: None,
            zero_on_enter: false,
            init: vec![0],
        });
        // Handler 0: Oped::app_run -> returns 1
        p.functions.push(IrFunction {
            id: 0,
            name: "Game::Oped::app_run".into(),
            ret_ty: u8t.clone(),
            owner_state: Some((0, 0)),
            next_val: 1,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 1,
                }],
                term: Terminator::Return(Some(0)),
            }],
            ..Default::default()
        });
        // Handler 1: Play::app_run -> returns 2 (if known) or unknown param 0 (if !known)
        let h1_insts = if handler1_known {
            vec![IrInst::ConstInt {
                dst: 0,
                ty: u8t.clone(),
                val: 2,
            }]
        } else {
            vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            }]
        };
        p.functions.push(IrFunction {
            id: 1,
            name: "Game::Play::app_run".into(),
            ret_ty: u8t.clone(),
            owner_state: Some((0, 1)),
            param_count: usize::from(!handler1_known),
            locals: if handler1_known {
                vec![]
            } else {
                vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)]
            },
            next_val: 1,
            blocks: vec![BasicBlock {
                id: 0,
                insts: h1_insts,
                term: Terminator::Return(Some(0)),
            }],
            ..Default::default()
        });
        // Caller (main): calls G_GAME.app_run() via StateDispatch and passes result to `go_mode`
        p.functions.push(IrFunction {
            id: 2,
            name: "main".into(),
            ret_ty: u8t.clone(),
            is_pub: true,
            next_val: 3,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::StateDispatch {
                        dst: Some(1),
                        machine_addr: 0,
                        machine_id: 0,
                        method: "app_run".into(),
                        args: vec![],
                    },
                    IrInst::Call {
                        dst: Some(2),
                        func: 3,
                        args: vec![1],
                        site_id: None,
                    },
                ],
                term: Terminator::Return(Some(2)),
            }],
            ..Default::default()
        });
        // Callee `go_mode(m: u8)` with 3-arm match {0, 1, 2} + InvalidEnum trap
        let (blocks, next_val) = build_three_arm_match(
            vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            }],
            0,
            1,
        );
        p.functions.push(IrFunction {
            id: 3,
            name: "go_mode".into(),
            ret_ty: u8t.clone(),
            has_enum_match: true,
            param_count: 1,
            locals: vec![LocalSlot::new(0, "m".into(), u8t.clone(), false)],
            next_val,
            blocks,
            ..Default::default()
        });
        p
    };

    // When all leaf handlers return proven finite values {1, 2}, go_mode's InvalidEnum folds away.
    let mut p_ok = make_prog(true);
    assert!(
        fold_proven_branches(&mut p_ok, &crate::opt::OptConfig::default()),
        "StateDispatch return union must fold InvalidEnum branch in downstream callee"
    );
    assert!(
        matches!(p_ok.functions[3].blocks[2].term, Terminator::Goto(5)),
        "expected unreachable trap branch folded to Goto(5), got {:?}",
        p_ok.functions[3].blocks[2].term
    );

    // When any leaf handler returns unknown, StateDispatch return union must stay unknown.
    let mut p_bad = make_prog(false);
    assert!(
        !fold_proven_branches(&mut p_bad, &crate::opt::OptConfig::default()),
        "StateDispatch with any unknown leaf handler must NOT fold InvalidEnum branch"
    );
}

#[test]
fn issue971_state_private_helper_and_export_asm_layout_soundness() {
    let u8t = IrType::Int(IntType::U8);
    let make_prog = |inline_asm_tpl: Option<&str>| -> IrProgram {
        let mut p = IrProgram::default();
        p.structs.push(StructDef {
            name: "Stage5BState".into(),
            fields: vec![("atk_mode".into(), u8t.clone(), 0)],
            size: 1,
            align: 1,
            export_asm_layout: None,
        });
        p.machines.push(MachineDef {
            id: 0,
            name: "Game".into(),
            strict_transitions: false,
            smc: false,
            shared_fields: vec![],
            states: vec![StateDef {
                id: 0,
                name: "Stage5B".into(),
                parent: None,
                is_leaf: true,
                initial_child: None,
                leaf_range: (0, 0),
                fields: vec![],
                size: 0,
                on_enter: None,
                on_exit: None,
                methods: HashMap::from([("step".into(), 0)]),
                overlay_slot: None,
                swap_boundary: false,
                code_space: None,
                extra_code_spaces: vec![],
            }],
            initial_state: 0,
            transitions: vec![0],
            tag_offset: 0,
            payload_offset: 1,
            total_size: 1,
        });
        p.globals.push(IrGlobal {
            name: "Game__Stage5B__S5B_STATE".into(),
            ty: IrType::Struct(0),
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: Some((0, 0)),
            owned_by_irq: None,
            export_name: None,
            export_asm_layout: Some("S5B".into()),
            zero_on_enter: true,
            init: vec![0],
        });
        // State dispatch handler `Game::Stage5B::step` passes `&mut S5B_STATE` to private helper fn 1.
        let mut step_insts = vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::Call {
                dst: Some(1),
                func: 1,
                args: vec![0],
                site_id: None,
            },
        ];
        if let Some(tpl) = inline_asm_tpl {
            step_insts.insert(
                0,
                IrInst::InlineAsm(Box::new(InlineAsmInst {
                    template: tpl.into(),
                    inputs: vec![],
                    outputs: vec![],
                    clobbers: None,
                    dst: None,
                })),
            );
        }
        p.functions.push(IrFunction {
            id: 0,
            name: "Game::Stage5B::step".into(),
            ret_ty: u8t.clone(),
            owner_state: Some((0, 0)),
            next_val: 2,
            blocks: vec![BasicBlock {
                id: 0,
                insts: step_insts,
                term: Terminator::Return(Some(1)),
            }],
            ..Default::default()
        });
        // State-owned private helper `Game::Stage5B::step_primary(s: &mut Stage5BState)`
        let ptr_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(IrType::Struct(0)),
        };
        let (blocks, next_val) = build_three_arm_match(
            vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: ptr_ty.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 2,
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::LoadPtr {
                    dst: 2,
                    addr: 0,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            2,
            3,
        );
        p.functions.push(IrFunction {
            id: 1,
            name: "Game::Stage5B::step_primary".into(),
            ret_ty: u8t.clone(),
            owner_state: Some((0, 0)),
            has_enum_match: true,
            param_count: 1,
            locals: vec![LocalSlot::new(0, "s".into(), ptr_ty, false)],
            next_val,
            blocks,
            ..Default::default()
        });
        p
    };

    // 1. No asm reference: state-owned private helper tracks &mut S5B_STATE and folds InvalidEnum.
    let mut p_ok = make_prog(None);
    assert!(
        fold_proven_branches(&mut p_ok, &crate::opt::OptConfig::default()),
        "state-owned private helper + unreferenced #[export_asm_layout] global must fold InvalidEnum"
    );

    // 2. Inline asm referencing short layout equate `S5B_STATE` or `S5B_OFF_ATK_MODE` must invalidate!
    for tpl in ["ld hl, S5B_STATE", "ld a, (ix + S5B_OFF_ATK_MODE)"] {
        let mut p_asm = make_prog(Some(tpl));
        assert!(
            !fold_proven_branches(&mut p_asm, &crate::opt::OptConfig::default()),
            "inline asm `{tpl}` referencing #[export_asm_layout] global must block InvalidEnum folding"
        );
    }
}

#[test]
fn issue973_subfield_scoped_invalidation_and_struct_nested_array_tracking() {
    let u8t = IrType::Int(IntType::U8);
    let make_prog = |mutate_enum_field_via_helper: bool, unknown_proj_store: bool| -> IrProgram {
        let mut p = IrProgram::default();
        // struct Proj { st: u8 (0), x: u8 (1) } (size 2)
        p.structs.push(StructDef {
            name: "Proj".into(),
            fields: vec![("st".into(), u8t.clone(), 0), ("x".into(), u8t.clone(), 1)],
            size: 2,
            align: 1,
            export_asm_layout: None,
        });
        // struct State { mode: u8 (0), a: u8 (1), b: u8 (2), buf: [u8; 4] (3..7), proj: [Proj; 4] (7..15) }
        let arr4 = IrType::Array {
            elem: Box::new(u8t.clone()),
            len: 4,
        };
        let proj_arr = IrType::Array {
            elem: Box::new(IrType::Struct(0)),
            len: 4,
        };
        p.structs.push(StructDef {
            name: "State".into(),
            fields: vec![
                ("mode".into(), u8t.clone(), 0),
                ("a".into(), u8t.clone(), 1),
                ("b".into(), u8t.clone(), 2),
                ("buf".into(), arr4.clone(), 3),
                ("proj".into(), proj_arr.clone(), 7),
            ],
            size: 15,
            align: 1,
            export_asm_layout: None,
        });
        p.globals.push(IrGlobal {
            name: "G_STATE".into(),
            ty: IrType::Struct(1),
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
            export_asm_layout: None,
            zero_on_enter: false,
            init: vec![0; 15],
        });

        // Multi-caller safe helper `dec_u8(p: &mut u8)` taking two different addresses (so not
        // in `ptr_params`), writing an unknown u8 through `p`.
        let ref_mut_u8 = IrType::Ref {
            mutable: true,
            inner: Box::new(u8t.clone()),
        };
        p.functions.push(IrFunction {
            id: 0,
            name: "dec_u8".into(),
            ret_ty: IrType::Unit,
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "p".into(), ref_mut_u8.clone(), false),
                LocalSlot::new(1, "v".into(), u8t.clone(), false),
            ],
            next_val: 2,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_mut_u8.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(None),
            }],
            ..Default::default()
        });

        // Helper taking read-only `&[u8]` slice (simulating `hal_tvram_puts(&S.buf)`).
        let ro_slice = IrType::Slice {
            mutable: false,
            elem: Box::new(u8t.clone()),
        };
        p.functions.push(IrFunction {
            id: 1,
            name: "read_slice".into(),
            ret_ty: IrType::Unit,
            param_count: 1,
            locals: vec![LocalSlot::new(0, "s".into(), ro_slice.clone(), false)],
            next_val: 0,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Return(None),
            }],
            ..Default::default()
        });

        // `step(idx: u8, unk: u8) -> u8`:
        // - calls `dec_u8(&mut G_STATE.cd[0], unk)` and `dec_u8(&mut G_STATE.cd[1], unk)`
        //   (or `&mut G_STATE.mode` when `mutate_enum_field_via_helper` is true)
        // - calls `read_slice(&G_STATE.buf)` via `MakeSlice { mutable: false }`
        // - writes `G_STATE.mode = 1` and `G_STATE.proj[idx].st = 2` (or `unk`)
        // - matches on `G_STATE.mode` (in fn 2) and `G_STATE.proj[idx].st` (in fn 3).
        let target_off = if mutate_enum_field_via_helper { 0 } else { 1 };
        let mut step_insts = vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8t.clone(),
            },
            IrInst::LoadLocal {
                dst: 1,
                slot: 1,
                ty: u8t.clone(),
            },
            IrInst::AddrGlobal { dst: 2, global: 0 },
            IrInst::FieldAddr {
                dst: 3,
                base: 2,
                byte_offset: target_off,
            },
            IrInst::FieldAddr {
                dst: 4,
                base: 2,
                byte_offset: 2,
            },
            IrInst::Call {
                dst: None,
                func: 0,
                args: vec![3, 1],
                site_id: None,
            },
            IrInst::Call {
                dst: None,
                func: 0,
                args: vec![4, 1],
                site_id: None,
            },
            IrInst::FieldAddr {
                dst: 5,
                base: 2,
                byte_offset: 3,
            },
            IrInst::ConstInt {
                dst: 6,
                ty: u8t.clone(),
                val: 4,
            },
            IrInst::MakeSlice {
                dst: 7,
                ptr: 5,
                len: 6,
                ty: ro_slice.clone(),
            },
            IrInst::Call {
                dst: None,
                func: 1,
                args: vec![7],
                site_id: None,
            },
            IrInst::ConstInt {
                dst: 8,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::StorePtr {
                addr: 2,
                val: 8,
                ty: u8t.clone(),
                volatile: false,
            },
            IrInst::ConstInt {
                dst: 13,
                ty: u8t.clone(),
                val: 2,
            },
            IrInst::StorePtr {
                addr: 2,
                val: 13,
                ty: u8t.clone(),
                volatile: false,
            },
            // Struct-nested array dynamic IndexAddr: `&mut G_STATE.proj[idx].st = 1, 2` (or `unk`)
            IrInst::FieldAddr {
                dst: 9,
                base: 2,
                byte_offset: 7,
            },
            IrInst::IndexAddr {
                dst: 10,
                base: 9,
                index: 0,
                elem_size: 2,
                len: 4,
                site_id: 0,
            },
            IrInst::ConstInt {
                dst: 11,
                ty: u8t.clone(),
                val: 2,
            },
            IrInst::StorePtr {
                addr: 10,
                val: 8,
                ty: u8t.clone(),
                volatile: false,
            },
            IrInst::StorePtr {
                addr: 10,
                val: if unknown_proj_store { 1 } else { 11 },
                ty: u8t.clone(),
                volatile: false,
            },
            IrInst::LoadPtr {
                dst: 12,
                addr: 2,
                ty: u8t.clone(),
                volatile: false,
            },
        ];
        let (mode_blocks, mode_next_val) = build_three_arm_match(step_insts.split_off(0), 12, 14);
        p.functions.push(IrFunction {
            id: 2,
            name: "match_mode".into(),
            ret_ty: u8t.clone(),
            is_pub: true,
            has_enum_match: true,
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "idx".into(), u8t.clone(), false),
                LocalSlot::new(1, "unk".into(), u8t.clone(), false),
            ],
            next_val: mode_next_val,
            blocks: mode_blocks,
            ..Default::default()
        });

        let (proj_blocks, proj_next_val) = build_three_arm_match(
            vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u8t.clone(),
                },
                IrInst::AddrGlobal { dst: 1, global: 0 },
                IrInst::FieldAddr {
                    dst: 2,
                    base: 1,
                    byte_offset: 7,
                },
                IrInst::IndexAddr {
                    dst: 3,
                    base: 2,
                    index: 0,
                    elem_size: 2,
                    len: 4,
                    site_id: 0,
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ],
            4,
            5,
        );
        p.functions.push(IrFunction {
            id: 3,
            name: "match_proj_st".into(),
            ret_ty: u8t.clone(),
            is_pub: true,
            has_enum_match: true,
            param_count: 1,
            locals: vec![LocalSlot::new(0, "idx".into(), u8t.clone(), false)],
            next_val: proj_next_val,
            blocks: proj_blocks,
            ..Default::default()
        });
        p
    };

    // 1. Disjoint `&mut G_STATE.cd` + read-only `&G_STATE.buf` + valid `G_STATE.proj[i].st`:
    //    BOTH `match_mode` and `match_proj_st` must fold their `InvalidEnum` traps!
    let mut p_ok = make_prog(false, false);
    assert!(fold_proven_branches(
        &mut p_ok,
        &crate::opt::OptConfig::default()
    ));
    assert!(
        matches!(p_ok.functions[2].blocks[2].term, Terminator::Goto(5)),
        "disjoint sub-field &mut / &slice must preserve G_STATE.mode proof"
    );
    assert!(
        matches!(p_ok.functions[3].blocks[2].term, Terminator::Goto(5)),
        "struct-nested array IndexAddr must prove G_STATE.proj[i].st"
    );

    // 2. Passing `&mut G_STATE.mode` to multi-caller `dec_u8` MUST invalidate `mode` (soundness!),
    //    while still preserving `G_STATE.proj[i].st`!
    let mut p_mut_mode = make_prog(true, false);
    assert!(fold_proven_branches(
        &mut p_mut_mode,
        &crate::opt::OptConfig::default()
    ));
    assert!(
        matches!(
            p_mut_mode.functions[2].blocks[2].term,
            Terminator::Branch { .. }
        ),
        "mutating G_STATE.mode via &mut helper must keep InvalidEnum trap on mode"
    );
    assert!(
        matches!(p_mut_mode.functions[3].blocks[2].term, Terminator::Goto(5)),
        "mutating G_STATE.mode must NOT invalidate disjoint G_STATE.proj[i].st"
    );

    // 3. Storing unknown value to `G_STATE.proj[i].st` MUST invalidate `proj.st`, while preserving `mode`!
    let mut p_unk_proj = make_prog(false, true);
    assert!(fold_proven_branches(
        &mut p_unk_proj,
        &crate::opt::OptConfig::default()
    ));
    assert!(
        matches!(p_unk_proj.functions[2].blocks[2].term, Terminator::Goto(5)),
        "unknown store to G_STATE.proj[i].st must NOT invalidate disjoint G_STATE.mode"
    );
    assert!(
        matches!(
            p_unk_proj.functions[3].blocks[2].term,
            Terminator::Branch { .. }
        ),
        "unknown store to G_STATE.proj[i].st must keep InvalidEnum trap on proj.st"
    );
}

#[test]
fn issue989_bool_fixed_sibling_stores_per_param_escape_and_scalar_enum_param_stores() {
    let u8t = IrType::Int(IntType::U8);
    let q8_8 = IrType::Fixed {
        base: IntType::I16,
        frac_bits: 8,
    };
    let make_prog = |escape_ptr_to_asm: bool, pass_unknown_enum_param: bool| -> IrProgram {
        let mut p = IrProgram::default();
        // struct Sub { x: q8_8 } (size 2)
        p.structs.push(StructDef {
            name: "Sub".into(),
            fields: vec![("x".into(), q8_8.clone(), 0)],
            size: 2,
            align: 1,
            export_asm_layout: None,
        });
        // struct State { flag: bool @ 0, mode: u8 @ 1, sub: Sub @ 2..4, arr: [Sub; 2] @ 4..8 } (size 8)
        let sub_ty = IrType::Struct(0);
        p.structs.push(StructDef {
            name: "State".into(),
            fields: vec![
                ("flag".into(), IrType::Bool, 0),
                ("mode".into(), u8t.clone(), 1),
                ("sub".into(), sub_ty.clone(), 2),
                (
                    "arr".into(),
                    IrType::Array {
                        elem: Box::new(sub_ty.clone()),
                        len: 2,
                    },
                    4,
                ),
            ],
            size: 8,
            align: 1,
            export_asm_layout: None,
        });
        let st_ty = IrType::Struct(1);
        let st_mut = IrType::Ref {
            mutable: true,
            inner: Box::new(st_ty.clone()),
        };
        let sub_mut = IrType::Ref {
            mutable: true,
            inner: Box::new(sub_ty.clone()),
        };

        // g0: static mut G: State (zero-initialized -> mode = 0)
        p.globals.push(IrGlobal {
            name: "G".into(),
            ty: st_ty,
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
            export_asm_layout: None,
            zero_on_enter: false,
            init: vec![0; 8],
            is_pub: false,
        });

        // fn 0: hal_io(v: u8) — contains unrelated InlineAsm (does NOT touch G or any ptr param).
        p.functions.push(IrFunction {
            id: 0,
            name: "hal_io".into(),
            ret_ty: IrType::Unit,
            param_count: 1,
            locals: vec![LocalSlot::new(0, "v".into(), u8t.clone(), false)],
            next_val: 1,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::InlineAsm(Box::new(InlineAsmInst {
                        template: "out (0x30), a".into(),
                        inputs: vec![("a".into(), 0, u8t.clone())],
                        outputs: vec![],
                        dst: None,
                        clobbers: Some(vec![]),
                    })),
                ],
                term: Terminator::Return(None),
            }],
            ..Default::default()
        });

        // fn 1: update_sub(s: &mut Sub, val: q8_8) — writes s.x and calls hal_io(1),
        // OR (when escape_ptr_to_asm=true) passes `s` itself into InlineAsm!
        let mut fn1_insts = vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: sub_mut.clone(),
            },
            IrInst::LoadLocal {
                dst: 1,
                slot: 1,
                ty: q8_8.clone(),
            },
            IrInst::FieldAddr {
                dst: 2,
                base: 0,
                byte_offset: 0,
            },
            IrInst::StorePtr {
                addr: 2,
                val: 1,
                ty: q8_8.clone(),
                volatile: false,
            },
            IrInst::ConstInt {
                dst: 3,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::Call {
                dst: None,
                func: 0,
                args: vec![3],
                site_id: None,
            },
        ];
        if escape_ptr_to_asm {
            fn1_insts.push(IrInst::InlineAsm(Box::new(InlineAsmInst {
                template: "nop".into(),
                inputs: vec![("hl".into(), 0, sub_mut.clone())],
                outputs: vec![],
                dst: None,
                clobbers: Some(vec![]),
            })));
        }
        p.functions.push(IrFunction {
            id: 1,
            name: "update_sub".into(),
            ret_ty: IrType::Unit,
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "s".into(), sub_mut.clone(), false),
                LocalSlot::new(1, "val".into(), q8_8.clone(), false),
            ],
            next_val: 4,
            blocks: vec![BasicBlock {
                id: 0,
                insts: fn1_insts,
                term: Terminator::Return(None),
            }],
            ..Default::default()
        });

        // fn 2: set_mode(st: &mut State, m: u8) — private ptr_params helper writing st.mode = m
        p.functions.push(IrFunction {
            id: 2,
            name: "set_mode".into(),
            ret_ty: IrType::Unit,
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "st".into(), st_mut.clone(), false),
                LocalSlot::new(1, "m".into(), u8t.clone(), false),
            ],
            next_val: 3,
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: st_mut.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::FieldAddr {
                        dst: 2,
                        base: 0,
                        byte_offset: 1,
                    },
                    IrInst::StorePtr {
                        addr: 2,
                        val: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(None),
            }],
            ..Default::default()
        });

        // fn 3: pub fn step(f: bool, fx: q8_8, idx: u8, unk_m: u8) -> u8
        //   - stores `G.flag = f` (bool sibling store)
        //   - stores `G.arr[idx].x = fx` (Fixed sibling store in nested array)
        //   - calls `update_sub(&mut G.sub, fx)` and `update_sub(&mut G.arr[idx], fx)` (multi-offset!)
        //   - calls `set_mode(&mut G, 1)` and `set_mode(&mut G, 2)` (or `unk_m` when negative test)
        //   - matches `G.mode` against {0, 1, 2} with InvalidEnum trap
        let mut head_insts = vec![
            IrInst::AddrGlobal { dst: 0, global: 0 },
            IrInst::LoadLocal {
                dst: 1,
                slot: 0,
                ty: IrType::Bool,
            },
            IrInst::FieldAddr {
                dst: 2,
                base: 0,
                byte_offset: 0,
            },
            IrInst::StorePtr {
                addr: 2,
                val: 1,
                ty: IrType::Bool,
                volatile: false,
            },
            IrInst::LoadLocal {
                dst: 3,
                slot: 1,
                ty: q8_8.clone(),
            },
            IrInst::LoadLocal {
                dst: 4,
                slot: 2,
                ty: u8t.clone(),
            },
            IrInst::FieldAddr {
                dst: 5,
                base: 0,
                byte_offset: 4,
            },
            IrInst::IndexAddr {
                dst: 6,
                base: 5,
                index: 4,
                elem_size: 2,
                len: 2,
                site_id: 0,
            },
            IrInst::FieldAddr {
                dst: 7,
                base: 6,
                byte_offset: 0,
            },
            IrInst::StorePtr {
                addr: 7,
                val: 3,
                ty: q8_8.clone(),
                volatile: false,
            },
            IrInst::FieldAddr {
                dst: 8,
                base: 0,
                byte_offset: 2,
            },
            IrInst::Call {
                dst: None,
                func: 1,
                args: vec![8, 3],
                site_id: None,
            },
            IrInst::Call {
                dst: None,
                func: 1,
                args: vec![6, 3],
                site_id: None,
            },
            IrInst::ConstInt {
                dst: 9,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::Call {
                dst: None,
                func: 2,
                args: vec![0, 9],
                site_id: None,
            },
        ];
        if pass_unknown_enum_param {
            head_insts.push(IrInst::LoadLocal {
                dst: 10,
                slot: 3,
                ty: u8t.clone(),
            });
        } else {
            head_insts.push(IrInst::ConstInt {
                dst: 10,
                ty: u8t.clone(),
                val: 2,
            });
        }
        head_insts.extend([
            IrInst::Call {
                dst: None,
                func: 2,
                args: vec![0, 10],
                site_id: None,
            },
            IrInst::FieldAddr {
                dst: 11,
                base: 0,
                byte_offset: 1,
            },
            IrInst::LoadPtr {
                dst: 12,
                addr: 11,
                ty: u8t.clone(),
                volatile: false,
            },
        ]);
        let (blocks, next_val) = build_three_arm_match(head_insts, 12, 13);
        p.functions.push(IrFunction {
            id: 3,
            name: "step".into(),
            ret_ty: u8t.clone(),
            is_pub: true,
            has_enum_match: true,
            param_count: 4,
            locals: vec![
                LocalSlot::new(0, "f".into(), IrType::Bool, false),
                LocalSlot::new(1, "fx".into(), q8_8.clone(), false),
                LocalSlot::new(2, "idx".into(), u8t.clone(), false),
                LocalSlot::new(3, "unk_m".into(), u8t.clone(), false),
            ],
            next_val,
            blocks,
            ..Default::default()
        });
        p
    };

    // 1. All 3 gaps fixed: bool/Fixed sibling stores, non-escaping &mut helper calling InlineAsm,
    //    and constant-only scalar enum param stores all preserve G.mode in {0, 1, 2}!
    let mut p_ok = make_prog(false, false);
    assert!(
        fold_proven_branches(&mut p_ok, &crate::opt::OptConfig::default()),
        "issue #989: expected G.mode InvalidEnum branch to fold away"
    );
    assert!(
        matches!(p_ok.functions[3].blocks[2].term, Terminator::Goto(5)),
        "issue #989: expected unreachable trap folded to Goto(5), got {:?}",
        p_ok.functions[3].blocks[2].term
    );

    // 2. Soundness: if `update_sub` actually passes its `&mut Sub` parameter into `InlineAsm`,
    //    per-parameter escape MUST invalidate G and keep the InvalidEnum trap.
    let mut p_esc = make_prog(true, false);
    assert!(
        !fold_proven_branches(&mut p_esc, &crate::opt::OptConfig::default()),
        "soundness: passing &mut Sub param directly to InlineAsm must NOT fold G.mode"
    );

    // 3. Soundness: if any call site passes an unknown scalar to `set_mode`, `pure_params` must
    //    drop `m` and keep the InvalidEnum trap on `G.mode`.
    let mut p_unk = make_prog(false, true);
    assert!(
        !fold_proven_branches(&mut p_unk, &crate::opt::OptConfig::default()),
        "soundness: unknown scalar arg to set_mode must NOT fold G.mode"
    );
}
