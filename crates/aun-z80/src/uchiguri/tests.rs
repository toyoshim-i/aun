use super::*;

#[test]
fn sibling_functions_share_static_ram() {
    let src = r#"
static mut OUT: u8 = 0u8;

#[inline(never)]
fn leaf_a(i: u8) {
    let mut x: [u8; 4] = [0u8; 4];
    x[i] = 1u8;
    OUT = x[i ^ 1u8];
}
#[inline(never)]
fn leaf_b(i: u8) {
    let mut y: [u8; 4] = [0u8; 4];
    y[i] = 2u8;
    OUT = y[i ^ 1u8];
}
pub fn main(i: u8) -> u8 {
    let mut z: [u8; 2] = [0u8; 2];
    z[i] = 3u8;
    leaf_a(i);
    leaf_b(i);
    z[i ^ 1u8]
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    // Speed mode trades +2 B in `main` for -18 T by holding `i` in `E'` across calls.
    crate::tests::assert_code_size(&prog, 111);
    let mut prog_sz = prog.clone();
    prog_sz.opt_goal = aun_ir::OptGoal::Size;
    crate::tests::assert_code_size(&prog_sz, 109);
    let layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    let addr = |func: &str, local: &str| {
        let f = prog.functions.iter().find(|f| f.name == func).unwrap();
        let l = f.locals.iter().find(|l| l.name == local).unwrap();
        layout.slot_addrs[&(f.id, l.id)]
    };
    // The two leaves are never live together, so they use the same bytes.
    assert_eq!(addr("leaf_a", "x"), addr("leaf_b", "y"));
    // `main` is live across both calls and sits above them.
    assert!(addr("main", "z") >= addr("leaf_a", "x") + 4);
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
        ret_ty: IrType::Int(IntType::U16),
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
        next_val: 3, // 6 bytes live scratch,
        ..Default::default()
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
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        next_val: 2, // 4 bytes scratch,
        ..Default::default()
    });

    let layout = allocate_uchiguri(&prog, 0xC000).expect("uchiguri should succeed");
    // Both functions keep everything in registers.
    assert!(layout.fn_frames.iter().all(|f| f.locals_size == 0));
    assert_eq!(layout.ram_end, 0xC000);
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
            insts: vec![IrInst::Call {
                dst: None,
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        next_val: 0,
        ..Default::default()
    });
    let err = allocate_uchiguri(&prog, 0xC000).expect_err("recursion must fail");
    assert!(err.contains("recursion detected"));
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
        locals: vec![LocalSlot::new(0, "cb_loc".into(), u16t.clone(), true)],
        ret_ty: IrType::Unit,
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
                    volatile: true,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 2,
        ..Default::default()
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
        locals: vec![LocalSlot::new(0, "main_loc".into(), u16t.clone(), true)],
        ret_ty: IrType::Unit,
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
                    volatile: true,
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
        ..Default::default()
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
        locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), true)],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant,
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
        blocks,
        next_val: 2,
        ..Default::default()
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
                volatile: true,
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
                volatile: true,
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
    err_prog.functions[1].isr_entry = Some(0);
    assert!(allocate_uchiguri(&err_prog, 0xC000).is_err());

    // Marking `shared` #[reentrant] splits it cleanly into `shared` and `shared__isr_p0`.
    err_prog.functions[2].is_reentrant = true;
    aun_ir::call_graph::split_isr_shared_reentrant_fns(&mut err_prog);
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
        locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), true)],
        ret_ty: IrType::Unit,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: Some(name.into()),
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
                    volatile: true,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 2,
        ..Default::default()
    };
    let mut prog = IrProgram::default();
    prog.functions.push(mk_isr(0, "irq_low"));
    prog.functions.push(mk_isr(1, "irq_high"));
    prog.functions[0].isr_priority = Some(0);
    prog.functions[1].isr_priority = Some(1);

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

#[test]
fn issue1015_unallocated_reg_locals_omitted_from_slot_addrs_and_private_ranges() {
    let src = r#"
target pc88sr : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF00..0xBFFF;
}
static mut COND: u8 = 1u8;
static mut OUT: u8 = 0u8;

#[inline(never)]
fn pick(r4: u8) {
    let mut cand: [u8; 4] = [0u8; 4];
    let mut n: u8 = 0u8;
    if COND < 2u8 {
        cand[n] = 7u8;
        n = n +% 1u8;
    }
    if n > 0u8 {
        let mut idx: u8 = r4;
        while idx >= n { idx = idx -% n; }
        OUT = cand[idx];
    }
}
fn main() { pick(0u8); }
"#;
    let prog = aun_front::compile_str(0, src).expect("front compile #1015");
    let mut opts = crate::CompileOptions::release();
    opts.no_shadow_regs = true;
    let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(&prog, &opts);
    let layout = allocate_uchiguri_with_analysis(&prog, &analysis, 0xC000).expect("uchiguri #1015");
    let fi = prog
        .functions
        .iter()
        .position(|f| f.name == "pick")
        .expect("pick fn");
    let func = &prog.functions[fi];

    // Escaped array `cand` must occupy RAM, while register-allocated locals (`n`, `idx`) must NOT
    // receive phantom entries in `slot_addrs` overlapping `cand`.
    let cand_idx = func
        .locals
        .iter()
        .position(|l| l.name == "cand")
        .expect("cand local");
    let cand_addr = layout
        .slot_addrs
        .get(&(func.id, func.locals[cand_idx].id))
        .copied()
        .expect("escaped cand must have a RAM slot");
    let cand_end = cand_addr + 4;
    for l in func.locals.iter().filter(|l| l.name != "cand") {
        if let Some(&addr) = layout.slot_addrs.get(&(func.id, l.id)) {
            assert!(
                addr >= cand_end || addr + prog.type_size(&l.ty) <= cand_addr,
                "local `{}` overlaps `cand`",
                l.name
            );
        }
    }

    // `build_fn_private_ranges` must never overlap the escaped `cand[0..4]` range.
    let priv_ranges = crate::peephole::build_fn_private_ranges(&prog, &analysis, &layout);
    let pick_priv = priv_ranges
        .get(&crate::analysis::z80_sym(&func.name))
        .expect("pick private ranges");
    for &(ps, pe) in pick_priv {
        assert!(
            !(ps < cand_end && pe > cand_addr),
            "private range [{ps:#06X}..{pe:#06X}) overlaps escaped cand [{cand_addr:#06X}..{cand_end:#06X})"
        );
    }
}
