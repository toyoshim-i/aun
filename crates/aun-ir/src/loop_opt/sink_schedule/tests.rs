use super::*;

fn mk_global(name: &str, owner_state: Option<(u32, u8)>) -> IrGlobal {
    IrGlobal {
        name: name.to_string(),
        ty: IrType::Int(IntType::U8),
        mutable: true,
        in_rom: false,
        volatile: false,
        is_pub: false,
        export_name: None,
        is_extern: false,
        fixed_addr: None,
        space: None,
        align: 1,
        soa: false,
        owner_state,
        owned_by_irq: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: Vec::new(),
    }
}

fn mk_state(id: u8, name: &str, parent: Option<u8>) -> StateDef {
    StateDef {
        id,
        name: name.to_string(),
        parent,
        is_leaf: parent.is_some(),
        initial_child: None,
        leaf_range: (id, id),
        fields: Vec::new(),
        size: 0,
        on_enter: None,
        on_exit: None,
        methods: HashMap::new(),
        overlay_slot: None,
        swap_boundary: false,
        code_space: None,
        extra_code_spaces: Vec::new(),
    }
}

#[test]
fn issue595_state_owned_global_aliasing_rules() {
    let machines = vec![MachineDef {
        id: 0,
        name: "Game".to_string(),
        strict_transitions: false,
        smc: false,
        shared_fields: Vec::new(),
        states: vec![
            mk_state(0, "Play", None),
            mk_state(1, "Stage5A", Some(0)),
            mk_state(2, "Stage5B", Some(0)),
        ],
        initial_state: 1,
        transitions: vec![0; 3],
        tag_offset: 0,
        payload_offset: 2,
        total_size: 2,
    }];
    let globals = vec![
        mk_global("G_RESIDENT", None),
        mk_global("PLAY_STATE", Some((0, 0))),
        mk_global("S5A_STATE", Some((0, 1))),
        mk_global("S5B_STATE", Some((0, 2))),
        mk_global("S5B_TELE_BUF", Some((0, 2))),
        mk_global("OTHER_MACHINE_STATE", Some((1, 0))),
    ];
    let mut origins = HashMap::new();
    for g in 0..6u32 {
        origins.insert(g, PtrOrigin::Global(g, Some(0)));
    }

    // Resident vs state-owned: disjoint.
    assert!(!ptr_may_alias(
        &origins,
        0,
        Some(1),
        3,
        Some(1),
        &globals,
        &machines
    ));
    assert!(!ptr_may_alias(
        &origins,
        3,
        Some(1),
        0,
        Some(1),
        &globals,
        &machines
    ));
    // Distinct globals in the same state: disjoint.
    assert!(!ptr_may_alias(
        &origins,
        3,
        Some(1),
        4,
        Some(1),
        &globals,
        &machines
    ));
    // Ancestor state vs child state: disjoint.
    assert!(!ptr_may_alias(
        &origins,
        1,
        Some(1),
        3,
        Some(1),
        &globals,
        &machines
    ));
    assert!(!ptr_may_alias(
        &origins,
        3,
        Some(1),
        1,
        Some(1),
        &globals,
        &machines
    ));
    // Different machines: disjoint.
    assert!(!ptr_may_alias(
        &origins,
        3,
        Some(1),
        5,
        Some(1),
        &globals,
        &machines
    ));
    // Mutually exclusive sibling states in the same machine: may alias!
    assert!(ptr_may_alias(
        &origins,
        2,
        Some(1),
        3,
        Some(1),
        &globals,
        &machines
    ));
    // Same global at overlapping offset: may alias.
    assert!(ptr_may_alias(
        &origins,
        3,
        Some(1),
        3,
        Some(1),
        &globals,
        &machines
    ));
}

#[test]
fn issue638_schedule_preserves_ascending_field_loads_before_call_barrier() {
    let i16t = IrType::Int(IntType::I16);
    let ref_pair = IrType::Ref {
        mutable: false,
        inner: Box::new(IrType::Struct(0)),
    };
    let structs = vec![StructDef {
        name: "Pair".into(),
        fields: vec![
            ("cos_a".into(), i16t.clone(), 0),
            ("sin_a".into(), i16t.clone(), 2),
        ],
        size: 4,
        align: 1,
        export_asm_layout: None,
    }];
    let mut func = IrFunction {
        id: 0,
        name: "pair_order".into(),
        is_pub: false,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        param_count: 2,
        locals: vec![
            LocalSlot::new(0, "e".into(), ref_pair.clone(), false),
            LocalSlot::new(1, "x".into(), i16t.clone(), false),
        ],
        ret_ty: i16t.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: vec![],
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
                    ty: ref_pair,
                },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: i16t.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 2,
                    base: 0,
                    byte_offset: 2,
                },
                IrInst::LoadPtr {
                    dst: 3,
                    addr: 2,
                    ty: i16t.clone(),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 1,
                    ty: i16t.clone(),
                },
                IrInst::ConstInt {
                    dst: 5,
                    ty: i16t.clone(),
                    val: 66,
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: i16t.clone(),
                    lhs: 4,
                    rhs: 5,
                    site_id: 0,
                },
                IrInst::Call {
                    dst: Some(7),
                    func: 1,
                    args: vec![6, 1],
                    site_id: None,
                },
                IrInst::Call {
                    dst: Some(8),
                    func: 1,
                    args: vec![6, 3],
                    site_id: None,
                },
                IrInst::BinOp {
                    dst: 9,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: i16t,
                    lhs: 7,
                    rhs: 8,
                    site_id: 1,
                },
            ],
            term: Terminator::Return(Some(9)),
        }],
        next_val: 10,
        ..Default::default()
    };
    schedule_loads_near_use_with_context(&mut func, &structs, &[], &[], &[]);
    let pos_cos = func.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 1, .. }))
        .unwrap();
    let pos_sin = func.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 3, .. }))
        .unwrap();
    let pos_sub = func.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::BinOp { dst: 6, .. }))
        .unwrap();
    assert!(
        pos_cos < pos_sin,
        "offset +0 load (cos_a) must remain before offset +2 load (sin_a): {:?}",
        func.blocks[0].insts
    );
    assert!(
        pos_sin < pos_sub,
        "call-barrier-blocked sin_a must stay before unrelated arithmetic: {:?}",
        func.blocks[0].insts
    );
}

#[test]
fn type_size_opt_and_schedule_respect_target_data_layout() {
    let ref_u8 = IrType::Ref {
        mutable: false,
        inner: Box::new(IrType::Int(IntType::U8)),
    };
    let slice_u8 = IrType::Slice {
        mutable: false,
        elem: Box::new(IrType::Int(IntType::U8)),
    };
    assert_eq!(
        type_size_opt(&ref_u8, &[], &[], TargetArch::Z80.data_layout()),
        Some(2)
    );
    assert_eq!(
        type_size_opt(&ref_u8, &[], &[], TargetArch::Arm.data_layout()),
        Some(4)
    );
    assert_eq!(
        type_size_opt(&ref_u8, &[], &[], TargetArch::Aarch64.data_layout()),
        Some(8)
    );
    assert_eq!(
        type_size_opt(&slice_u8, &[], &[], TargetArch::Arm.data_layout()),
        Some(8)
    );

    // On 32-bit ARM, loading a pointer (`ref_u8`, 4 bytes at offset 0) overlaps a u16 store at
    // offset +2 (bytes 2..4), whereas Z80's 2-byte pointer layout would falsely treat [0..2) and
    // [2..4) as disjoint and sink the load past the clobbering store.
    let u16t = IrType::Int(IntType::U16);
    let mut func = IrFunction {
        id: 0,
        name: "arm_ptr_alias".into(),
        is_pub: false,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![LocalSlot::new(0, "p".into(), ref_u8.clone(), false)],
        ret_ty: ref_u8.clone(),
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
        requires_banks: vec![],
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
                    ty: ref_u8.clone(),
                },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: ref_u8.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 2,
                    base: 0,
                    byte_offset: 2,
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u16t.clone(),
                    val: 0x1234,
                },
                IrInst::StorePtr {
                    addr: 2,
                    val: 3,
                    ty: u16t,
                    volatile: false,
                },
                IrInst::ConstInt {
                    dst: 4,
                    ty: IrType::Int(IntType::U8),
                    val: 1,
                },
            ],
            term: Terminator::Return(Some(1)),
        }],
        next_val: 5,
        ..Default::default()
    };

    schedule_loads_near_use_with_layout(
        &mut func,
        &[],
        &[],
        &[],
        &[],
        TargetArch::Arm.data_layout(),
    );
    let pos_load = func.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 1, .. }))
        .unwrap();
    let pos_store = func.blocks[0]
        .insts
        .iter()
        .position(|i| matches!(i, IrInst::StorePtr { addr: 2, .. }))
        .unwrap();
    assert!(
        pos_load < pos_store,
        "ARM 4-byte pointer load at +0 must not sink past overlapping u16 store at +2: {:?}",
        func.blocks[0].insts
    );
}

#[test]
fn memory_operand_moves_past_loads_but_not_past_writes() {
    let u8t = IrType::Int(IntType::U8);
    let load_ptr = |dst, addr| IrInst::LoadPtr {
        dst,
        addr,
        ty: u8t.clone(),
        volatile: false,
    };
    let load_local = IrInst::LoadLocal {
        dst: 2,
        slot: 0,
        ty: u8t.clone(),
    };
    let store = IrInst::StorePtr {
        addr: 0,
        val: 2,
        ty: u8t.clone(),
        volatile: false,
    };
    let compare = |rhs| IrInst::BinOp {
        dst: 4,
        op: IrBinOp::Lt,
        mode: ArithMode::Wrapping,
        ty: u8t.clone(),
        lhs: 2,
        rhs,
        site_id: 0,
    };
    let order = |insts: Vec<IrInst>| -> Vec<_> {
        let mut func = IrFunction {
            blocks: vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(None),
            }],
            ..Default::default()
        };
        place_memory_operands_last(&mut func);
        let insts = &func.blocks[0].insts;
        insts.iter().filter_map(IrInst::dst).collect()
    };
    let locals = || vec![load_ptr(1, 0), load_local.clone()];
    let with = |tail: Vec<IrInst>| [locals(), tail].concat();
    assert_eq!(order(with(vec![compare(1)])), [2, 1, 4]);
    // Not an operand, and a write in between.
    assert_eq!(order(with(vec![compare(3)])), [1, 2, 4]);
    assert_eq!(order(with(vec![store, compare(1)])), [1, 2, 4]);
}

#[test]
fn operand_clone_shared_by_two_sunk_instructions_precedes_both() {
    let u8t = IrType::Int(IntType::U8);
    let bin = |dst, op, lhs, rhs| IrInst::BinOp {
        dst,
        op,
        mode: ArithMode::Wrapping,
        ty: u8t.clone(),
        lhs,
        rhs,
        site_id: 0,
    };
    let konst = |dst, val| IrInst::ConstInt {
        dst,
        ty: u8t.clone(),
        val,
    };
    // `v1 = 7` stays live in bb2, while v3 and v4 are only needed in bb1.
    let mut func = IrFunction {
        param_count: 1,
        locals: vec![LocalSlot::new(0, "p".to_string(), u8t.clone(), false)],
        ret_ty: u8t.clone(),
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    konst(1, 7),
                    bin(2, IrBinOp::Lt, 0, 1),
                    bin(3, IrBinOp::Add, 0, 1),
                    bin(4, IrBinOp::BitXor, 3, 1),
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Return(Some(4)),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(Some(1)),
            },
        ],
        next_val: 5,
        ..Default::default()
    };
    assert!(sink_cold_guard_spills(&mut func));
    let sunk = &func.blocks[1].insts;
    for dst in [3, 4] {
        assert!(sunk.iter().any(|i| i.dst() == Some(dst)), "{sunk:?}");
    }
    crate::verify::verify_function(&IrProgram::default(), &func).expect("valid MIR");
}

#[test]
fn schedule_loads_keeps_load_ptr_before_base_slot_increment() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mut func = IrFunction {
        param_count: 1,
        locals: vec![LocalSlot::new(0, "p".into(), u16t.clone(), true)],
        ret_ty: u8t.clone(),
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: u16t.clone(),
                },
                IrInst::LoadPtr {
                    dst: 1,
                    addr: 0,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 0,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u16t.clone(),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: 2,
                    rhs: 3,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 4,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: 5,
                    ty: u8t.clone(),
                    val: 2,
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Shl,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 1,
                    rhs: 5,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(6)),
        }],
        next_val: 7,
        ..Default::default()
    };
    schedule_loads_near_use(&mut func);
    let insts = &func.blocks[0].insts;
    let load_ptr_pos = insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadPtr { dst: 1, .. }))
        .unwrap();
    let inc_load_pos = insts
        .iter()
        .position(|i| matches!(i, IrInst::LoadLocal { dst: 2, .. }))
        .unwrap();
    let store_pos = insts
        .iter()
        .position(|i| matches!(i, IrInst::StoreLocal { slot: 0, .. }))
        .unwrap();
    assert!(
        load_ptr_pos < inc_load_pos && inc_load_pos < store_pos,
        "LoadPtr must not sink across its base slot's increment: {insts:?}"
    );
}

#[test]
fn hoist_local_stores_near_def_shrinks_live_ranges_and_respects_same_slot_reads() {
    let u8t = IrType::Int(IntType::U8);
    let mut func = IrFunction {
        name: "hoist_stores".to_string(),
        locals: vec![
            LocalSlot {
                id: 0,
                name: "acc".to_string(),
                ty: u8t.clone(),
                mutable: true,
                space: None,
                range: None,
            },
            LocalSlot {
                id: 1,
                name: "other".to_string(),
                ty: u8t.clone(),
                mutable: true,
                space: None,
                range: None,
            },
            LocalSlot {
                id: 2,
                name: "out".to_string(),
                ty: u8t.clone(),
                mutable: true,
                space: None,
                range: None,
            },
        ],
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
                    val: 1,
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
                    ty: u8t.clone(),
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 3,
                    rhs: 1,
                    site_id: 0,
                },
                // Reads old `other` (slot 1) before overwriting it: `StoreLocal(1, 4)` must NOT move above.
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 1,
                    ty: u8t.clone(),
                },
                IrInst::StoreLocal {
                    slot: 2,
                    val: 5,
                    ty: u8t.clone(),
                },
                // `slot 0` is untouched after `BinOp(2)`: must hoist right after `BinOp(2)`.
                IrInst::StoreLocal {
                    slot: 0,
                    val: 2,
                    ty: u8t.clone(),
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 4,
                    ty: u8t.clone(),
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 6,
        ..Default::default()
    };
    schedule_loads_near_use(&mut func);
    let insts = &func.blocks[0].insts;
    let def_acc = insts
        .iter()
        .position(|i| matches!(i, IrInst::BinOp { dst: 2, .. }))
        .unwrap();
    let store_acc = insts
        .iter()
        .position(|i| {
            matches!(
                i,
                IrInst::StoreLocal {
                    slot: 0,
                    val: 2,
                    ..
                }
            )
        })
        .unwrap();
    let read_other = insts
        .iter()
        .position(|i| {
            matches!(
                i,
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 1,
                    ..
                }
            )
        })
        .unwrap();
    let store_other = insts
        .iter()
        .position(|i| {
            matches!(
                i,
                IrInst::StoreLocal {
                    slot: 1,
                    val: 4,
                    ..
                }
            )
        })
        .unwrap();
    assert_eq!(
        store_acc,
        def_acc + 1,
        "independent StoreLocal must hoist right after def: {insts:?}"
    );
    assert!(
        store_other > read_other,
        "StoreLocal must not hoist above an intervening LoadLocal of the same slot: {insts:?}"
    );
}
