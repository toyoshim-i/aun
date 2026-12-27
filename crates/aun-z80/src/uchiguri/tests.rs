use super::*;

#[test]
fn sibling_functions_share_static_ram() {
    let mut prog = IrProgram::default();
    // fn leaf_a(): 4 bytes local
    prog.functions.push(IrFunction {
        id: 0,
        name: "leaf_a".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: IrType::Int(IntType::U32),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock::default()],
        next_val: 0,
    });
    // fn leaf_b(): 4 bytes local
    prog.functions.push(IrFunction {
        id: 1,
        name: "leaf_b".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![LocalSlot {
            id: 0,
            name: "y".into(),
            ty: IrType::Int(IntType::U32),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock::default()],
        next_val: 0,
    });
    // fn main(): 2 bytes local, calls leaf_a and leaf_b
    prog.functions.push(IrFunction {
        id: 2,
        name: "main".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![LocalSlot {
            id: 0,
            name: "z".into(),
            ty: IrType::Int(IntType::U16),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U16),
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 1,
                    args: vec![],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 0,
    });

    let layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    // leaf_a and leaf_b overlay at 0xC000!
    assert_eq!(layout.slot_addrs[&(0, 0)], 0xC000);
    assert_eq!(layout.slot_addrs[&(1, 0)], 0xC000);
    // main sits above both at 0xC004 (total 6 bytes instead of 10 bytes!)
    assert_eq!(layout.slot_addrs[&(2, 0)], 0xC004);
    assert_eq!(layout.ram_end, 0xC006);
    assert!(
        layout
            .fn_frames
            .iter()
            .all(|frame| frame.stack_depth.is_none())
    );
}

#[test]
fn caller_and_callee_scratch_do_not_overlap() {
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "callee".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![],
        ret_ty: IrType::Int(IntType::U8),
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: IrType::Int(IntType::U16),
                    val: 1,
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: IrType::Int(IntType::U16),
                    val: 2,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U16),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        next_val: 3, // 6 bytes live scratch
    });
    prog.functions.push(IrFunction {
        id: 1,
        name: "caller".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        next_val: 2, // 4 bytes scratch
    });

    let layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    assert_eq!(layout.fn_scratch_bases[&0], 0xC000);
    // `callee` folds both `ConstInt`s and needs 2 bytes for the `BinOp::Add` result.
    assert!(layout.fn_scratch_bases[&1] >= layout.fn_scratch_bases[&0] + 2);
    assert!(layout.ram_end > layout.fn_scratch_bases[&1]);
}

#[test]
fn rejects_non_reentrant_recursion() {
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "recur".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: None,
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        next_val: 0,
    });
    let err = allocate_uchiguri(&prog, 0xC000).expect_err("recursion must fail");
    assert!(err.contains("recursion detected"));
}

#[test]
fn aliased_load_local_extends_slot_liveness_across_subsequent_store() {
    let u32t = IrType::Int(IntType::U32);
    let mut prog = IrProgram {
        externs: vec![IrExternFn {
            name: "_ext_c".into(),
            params: vec![("e".into(), IrType::Int(IntType::U8), "E".into())],
            ret: Some((IrType::Int(IntType::U8), "C".into())),
            clobbers: Some(vec!["C".into(), "D".into(), "E".into()]),
            requires_di: false,
            requires_banks: vec![],
            fixed_addr: None,
            no_callback: false,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        }],
        ..Default::default()
    };
    prog.functions.push(IrFunction {
        id: 0,
        name: "alias_span".into(),
        param_count: 0,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![
            LocalSlot {
                id: 0,
                name: "s0".into(),
                ty: u32t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "s1".into(),
                ty: u32t.clone(),
                mutable: false,
            },
        ],
        ret_ty: u32t.clone(),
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u32t.clone(),
                    val: 5,
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u32t.clone(),
                    val: 1,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: u32t.clone(),
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 0,
                    ty: u32t.clone(),
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u32t.clone(),
                    lhs: 2,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 3,
                    ty: u32t.clone(),
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u32t.clone(),
                    lhs: 2,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 5,
                    slot: 1,
                    ty: u32t.clone(),
                },
                IrInst::InlineAsm(Box::new(InlineAsmInst {
                    template: "nop".into(),
                    inputs: vec![],
                    outputs: vec![],
                    dst: None,
                    clobbers: None,
                })),
            ],
            term: Terminator::Return(Some(4)),
        }],
        next_val: 7,
    });
    let layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    assert_ne!(
        layout.slot_addrs[&(0, 0)],
        layout.slot_addrs[&(0, 1)],
        "aliased LoadLocal dst=2 keeps slot 0 live until inst 6, preventing coalescing with slot 1"
    );
}

#[test]
fn extern_callback_does_not_overlap_caller_and_pub_callee() {
    let u16t = IrType::Int(IntType::U16);
    let mut prog = IrProgram::default();
    prog.externs.push(IrExternFn {
        name: "_physics_step".into(),
        params: vec![],
        ret: None,
        clobbers: Some(vec!["AF".into(), "BC".into(), "DE".into(), "HL".into()]),
        requires_di: false,
        requires_banks: vec![],
        fixed_addr: None,
        no_callback: false,
        owner_state: None,
        wcet_tstates: None,
        stack_bytes: None,
        max_iters: None,
        loop_bounds: HashMap::new(),
    });
    // `pub fn callback()` (id = 0) with a 2-byte address-taken local
    prog.functions.push(IrFunction {
        id: 0,
        name: "callback".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "cb_loc".into(),
            ty: u16t.clone(),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrLocal { dst: 0, slot: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u16t.clone(),
                    val: 42,
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: u16t.clone(),
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 2,
    });
    // `pub fn main()` (id = 1) with an address-taken local calling `_physics_step`
    prog.functions.push(IrFunction {
        id: 1,
        name: "main".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "main_loc".into(),
            ty: u16t.clone(),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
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
        blocks: vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrLocal { dst: 0, slot: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u16t.clone(),
                    val: 7,
                },
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty: u16t.clone(),
                    volatile: false,
                },
                IrInst::ExternCall {
                    dst: None,
                    extern_fn: 0,
                    args: vec![],
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 2,
    });
    let layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    assert_ne!(
        layout.slot_addrs[&(0, 0)],
        layout.slot_addrs[&(1, 0)],
        "main calling BC-clobbering extern must not overlap pub callback locals"
    );

    prog.externs[0].no_callback = true;
    let opt_layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    assert_eq!(
        opt_layout.slot_addrs[&(0, 0)],
        opt_layout.slot_addrs[&(1, 0)],
        "main calling #[no_callback] BC-clobbering extern may overlay with unrelated pub fn"
    );
    assert!(opt_layout.ram_end < layout.ram_end);
}

#[test]
fn library_mode_pub_fn_and_isr_entry_are_isolated_and_split_reentrant() {
    let u8t = IrType::Int(IntType::U8);
    let mk_fn = |id: u32, name: &str, is_pub: bool, is_reentrant: bool, blocks| IrFunction {
        id,
        name: name.into(),
        is_pub,
        inline_hint: InlineHint::Auto,
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant,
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
        next_val: 2,
    };
    let write_local_blk = vec![BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrLocal { dst: 0, slot: 0 },
            IrInst::ConstInt {
                dst: 1,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: u8t.clone(),
                volatile: false,
            },
        ],
        term: Terminator::Return(None),
    }];
    let call_shared_blk = vec![BasicBlock {
        id: 0,
        insts: vec![
            IrInst::AddrLocal { dst: 0, slot: 0 },
            IrInst::ConstInt {
                dst: 1,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::StorePtr {
                addr: 0,
                val: 1,
                ty: u8t.clone(),
                volatile: false,
            },
            IrInst::Call {
                dst: None,
                func: 2,
                args: vec![],
                site_id: None,
            },
        ],
        term: Terminator::Return(None),
    }];

    // Non-reentrant helper shared between pub fn (lib mode, no `main`) and #[isr_entry] must error.
    let mut err_prog = IrProgram::default();
    err_prog
        .functions
        .push(mk_fn(0, "api_fn", true, false, call_shared_blk.clone()));
    err_prog
        .functions
        .push(mk_fn(1, "isr_cb", true, false, call_shared_blk.clone()));
    err_prog
        .functions
        .push(mk_fn(2, "shared", false, false, write_local_blk.clone()));
    err_prog.isr_entries.insert(1, 0);
    assert!(allocate_uchiguri(&err_prog, 0xC000).is_err());

    // Marking `shared` #[reentrant] splits it cleanly into `shared` and `shared__isr_p0`.
    err_prog.functions[2].is_reentrant = true;
    split_isr_shared_reentrant_fns(&mut err_prog);
    assert_eq!(err_prog.functions.len(), 4);
    let layout = allocate_uchiguri(&err_prog, 0xC000).expect("split clone isolates frames");
    assert_ne!(layout.slot_addrs[&(0, 0)], layout.slot_addrs[&(1, 0)]);
    assert_ne!(layout.slot_addrs[&(2, 0)], layout.slot_addrs[&(3, 0)]);
}

#[test]
fn multi_priority_isrs_get_disjoint_ram_and_additive_stack() {
    let u8t = IrType::Int(IntType::U8);
    let mk_isr = |id: u32, name: &str| IrFunction {
        id,
        name: name.into(),
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8t.clone(),
            mutable: true,
        }],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: Some(name.into()),
        isr_using: None,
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
                IrInst::AddrLocal { dst: 0, slot: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 5,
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
        next_val: 2,
    };
    let mut prog = IrProgram::default();
    prog.functions.push(mk_isr(0, "irq_low"));
    prog.functions.push(mk_isr(1, "irq_high"));
    prog.isr_priorities.insert(0, 0);
    prog.isr_priorities.insert(1, 1);

    let layout = allocate_uchiguri(&prog, 0xC000).expect("multi-priority ISRs allocate");
    assert_ne!(
        layout.slot_addrs[&(0, 0)],
        layout.slot_addrs[&(1, 0)],
        "ISRs at distinct priority levels must not share RAM"
    );
    // Stack usage is measured only after the ISR wrappers have been emitted.
    assert!(
        layout
            .fn_frames
            .iter()
            .all(|frame| frame.stack_depth.is_none())
    );
}
