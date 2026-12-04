use super::*;
use std::collections::HashMap;

#[test]
fn colocates_u32_rem_and_div_across_intervening_store_ptr() {
    let u32t = IrType::Int(IntType::U32);
    let u16t = IrType::Int(IntType::U16);
    let mut f = IrFunction {
        id: 0,
        name: "draw".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "s".into(),
                ty: u32t.clone(),
                mutable: true,
            },
            LocalSlot {
                id: 1,
                name: "p".into(),
                ty: u16t.clone(),
                mutable: false,
            },
        ],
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
                    ty: u32t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u32t.clone(),
                    val: 10,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Rem,
                    mode: ArithMode::Checked,
                    ty: u32t.clone(),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
                IrInst::LoadLocal {
                    dst: 3,
                    slot: 1,
                    ty: u16t,
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 2,
                    ty: u32t.clone(),
                    volatile: false,
                },
                IrInst::LoadLocal {
                    dst: 4,
                    slot: 0,
                    ty: u32t.clone(),
                },
                IrInst::ConstInt {
                    dst: 5,
                    ty: u32t.clone(),
                    val: 10,
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Div,
                    mode: ArithMode::Checked,
                    ty: u32t.clone(),
                    lhs: 4,
                    rhs: 5,
                    site_id: 1,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 6,
                    ty: u32t,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 7,
    };

    colocate_div_rem(&mut f);
    assert!(matches!(
        f.blocks[0].insts[2],
        IrInst::BinOp {
            dst: 2,
            op: IrBinOp::Rem,
            ..
        }
    ));
    assert!(matches!(
        f.blocks[0].insts[3],
        IrInst::BinOp {
            dst: 6,
            op: IrBinOp::Div,
            lhs: 0,
            rhs: 1,
            ..
        }
    ));
}

#[test]
fn osr_replaces_grouped_loop_index_addr_with_strided_ptr() {
    let mut prog = IrProgram::default();
    prog.globals.push(IrGlobal {
        name: "ARR".into(),
        ty: IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: 8,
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
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    prog.functions.push(IrFunction {
        id: 0,
        name: "clear_structs".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "i".into(),
            ty: u8t.clone(),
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
        blocks: vec![
            // bb0: i = 0; goto bb1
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
            // bb1 (header): if i < 8 goto bb2 else goto bb3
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
                        val: 8,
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
            // bb2 (body/latch): ARR[i as u16] twice (elem_size 6), i += 1
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::AddrGlobal { dst: 4, global: 0 },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::Cast {
                        dst: 6,
                        val: 5,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                    },
                    IrInst::IndexAddr {
                        dst: 7,
                        base: 4,
                        index: 6,
                        elem_size: 6,
                        len: 8,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 8,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::StorePtr {
                        addr: 7,
                        val: 8,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::IndexAddr {
                        dst: 9,
                        base: 4,
                        index: 6,
                        elem_size: 6,
                        len: 8,
                        site_id: 1,
                    },
                    IrInst::StorePtr {
                        addr: 9,
                        val: 8,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 10,
                        slot: 0,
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
                        site_id: 2,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 12,
                        ty: u8t,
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
        next_val: 13,
    });

    let changed = reduce_loop_index_addrs(&mut prog.functions[0], false);
    assert!(changed);
    assert!(
        !prog.functions[0].blocks[2]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::IndexAddr { .. })),
        "both grouped IndexAddrs must be replaced by pointer OSR"
    );
    // Only ONE __osr_ptr local should have been created for both sites.
    assert_eq!(prog.functions[0].locals.len(), 2);
    assert!(
        prog.functions[0].blocks[2]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { val: 6, .. })),
        "pointer increment must use stride step*elem_size = 6"
    );
    aun_ir::verify::verify_program(&prog).expect("OSR output must pass MIR verifier");
}

#[test]
fn rotate_and_convert_counted_loop_to_countdown() {
    let mut prog = IrProgram::default();
    prog.globals.push(IrGlobal {
        name: "BUF".into(),
        ty: IrType::Array {
            elem: Box::new(IrType::Int(IntType::U16)),
            len: 8,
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
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    prog.functions.push(IrFunction {
        id: 0,
        name: "zero_buf".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "i".into(),
            ty: u8t.clone(),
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
                        val: 8,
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
                    IrInst::AddrGlobal { dst: 4, global: 0 },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::Cast {
                        dst: 6,
                        val: 5,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                    },
                    IrInst::IndexAddr {
                        dst: 7,
                        base: 4,
                        index: 6,
                        elem_size: 2,
                        len: 8,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 8,
                        ty: u16t.clone(),
                        val: 0,
                    },
                    IrInst::StorePtr {
                        addr: 7,
                        val: 8,
                        ty: u16t,
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 9,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 10,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 9,
                        rhs: 10,
                        site_id: 1,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 11,
                        ty: u8t,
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
        next_val: 12,
    });

    optimize_z80_program(&mut prog, true);
    let f = &prog.functions[0];
    // Preheader sets countdown = 8, latch subtracts 1 and branches `!= 0` directly to bb2.
    assert!(
        f.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { val: 8, .. })),
        "preheader must initialize trip counter to 8"
    );
    let latch = f.blocks.iter().find(|b| b.id == 2).expect("bb2 retained");
    assert!(matches!(
        latch.term,
        Terminator::Branch {
            then_bb: 2,
            else_bb: 3,
            ..
        }
    ));
    assert!(latch.insts.iter().any(|i| matches!(
        i,
        IrInst::BinOp {
            op: IrBinOp::Sub,
            ..
        }
    )));
    aun_ir::verify::verify_program(&prog).expect("rotated countdown loop must pass MIR verifier");
}

#[test]
fn lowers_constant_fill_and_copy_loops_to_memset_and_memcpy_and_skips_volatile_or_overlap() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mk_arr = |name: &str, len: u16| IrGlobal {
        name: name.into(),
        ty: IrType::Array {
            elem: Box::new(u8t.clone()),
            len,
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
    };

    // 1. Byte fill loop -> MemSet
    let mut fill_prog = IrProgram::default();
    fill_prog.globals.push(mk_arr("DST", 64));
    fill_prog.functions.push(IrFunction {
        id: 0,
        name: "fill64".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "i".into(),
            ty: u8t.clone(),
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
                        val: 64,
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
                    IrInst::AddrGlobal { dst: 4, global: 0 },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::Cast {
                        dst: 6,
                        val: 5,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                    },
                    IrInst::IndexAddr {
                        dst: 7,
                        base: 4,
                        index: 6,
                        elem_size: 1,
                        len: 64,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 8,
                        ty: u8t.clone(),
                        val: 0xAA,
                    },
                    IrInst::StorePtr {
                        addr: 7,
                        val: 8,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 9,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 10,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 9,
                        rhs: 10,
                        site_id: 1,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 11,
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
        next_val: 12,
    });
    assert!(lower_memset_memcpy_loops(
        &mut fill_prog.functions[0],
        false
    ));
    assert!(fill_prog.functions[0].blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, IrInst::MemSet { len: 64, .. }))
    }));
    aun_ir::verify::verify_program(&fill_prog).expect("MemSet lowered prog verifies");

    // 2. Disjoint copy loop -> MemCopy; same-global overlapping copy -> NOT lowered.
    let mut copy_prog = IrProgram::default();
    copy_prog.globals.push(mk_arr("SRC", 32));
    copy_prog.globals.push(mk_arr("DST", 32));
    copy_prog.functions.push(IrFunction {
        id: 0,
        name: "copy32".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "i".into(),
            ty: u8t.clone(),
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
                        val: 32,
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
                    IrInst::AddrGlobal { dst: 4, global: 0 },
                    IrInst::AddrGlobal { dst: 5, global: 1 },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::IndexAddr {
                        dst: 7,
                        base: 4,
                        index: 6,
                        elem_size: 1,
                        len: 32,
                        site_id: 0,
                    },
                    IrInst::LoadPtr {
                        dst: 8,
                        addr: 7,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::IndexAddr {
                        dst: 9,
                        base: 5,
                        index: 6,
                        elem_size: 1,
                        len: 32,
                        site_id: 1,
                    },
                    IrInst::StorePtr {
                        addr: 9,
                        val: 8,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 10,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 10,
                        site_id: 2,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 11,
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
        next_val: 12,
    });
    assert!(lower_memset_memcpy_loops(
        &mut copy_prog.functions[0],
        false
    ));
    assert!(copy_prog.functions[0].blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, IrInst::MemCopy { len: 32, .. }))
    }));
    aun_ir::verify::verify_program(&copy_prog).expect("MemCopy lowered prog verifies");

    // Same global copy (could overlap) and volatile fill must NOT lower.
    let mut alias_copy = copy_prog.clone();
    // Rebuild original function targeting global 0 -> global 0 before lowering
    alias_copy.functions[0] = IrFunction {
        id: 0,
        name: "overlap".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot {
            id: 0,
            name: "i".into(),
            ty: u8t.clone(),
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
                        val: 32,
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
                    IrInst::AddrGlobal { dst: 4, global: 0 },
                    IrInst::FieldAddr {
                        dst: 5,
                        base: 4,
                        byte_offset: 1,
                    },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::IndexAddr {
                        dst: 7,
                        base: 4,
                        index: 6,
                        elem_size: 1,
                        len: 32,
                        site_id: 0,
                    },
                    IrInst::LoadPtr {
                        dst: 8,
                        addr: 7,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::IndexAddr {
                        dst: 9,
                        base: 5,
                        index: 6,
                        elem_size: 1,
                        len: 32,
                        site_id: 1,
                    },
                    IrInst::StorePtr {
                        addr: 9,
                        val: 8,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 10,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 10,
                        site_id: 2,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 11,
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
        next_val: 12,
    };
    assert!(!lower_memset_memcpy_loops(
        &mut alias_copy.functions[0],
        false
    ));
}

#[test]
fn reduces_loop_bitmask_shifts_and_coalesces_zero_field_stores() {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mut mask_prog = IrProgram::default();
    mask_prog.functions.push(IrFunction {
        id: 0,
        name: "mask_loop".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot {
                id: 0,
                name: "acc".into(),
                ty: u8t.clone(),
                mutable: true,
            },
            LocalSlot {
                id: 1,
                name: "op".into(),
                ty: u8t.clone(),
                mutable: true,
            },
        ],
        ret_ty: u8t.clone(),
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
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Shl,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::LoadLocal {
                        dst: 7,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::BitOr,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 7,
                        rhs: 6,
                        site_id: 1,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 8,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 9,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 10,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 5,
                        rhs: 9,
                        site_id: 2,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 10,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::LoadLocal {
                    dst: 11,
                    slot: 0,
                    ty: u8t.clone(),
                }],
                term: Terminator::Return(Some(11)),
            },
        ],
        next_val: 12,
    });
    assert!(reduce_loop_bitmask_shifts(&mut mask_prog.functions[0]));
    assert!(
        !mask_prog.functions[0].blocks[2]
            .insts
            .iter()
            .take(3)
            .any(|i| matches!(
                i,
                IrInst::BinOp {
                    op: IrBinOp::Shl,
                    ..
                }
            )),
        "body Shl by iv should be replaced with LoadLocal(_osr_mask)"
    );
    aun_ir::verify::verify_program(&mask_prog).expect("bitmask OSR prog verifies");

    // Zero-field StorePtr coalescing -> MemSet(len = 8) on global struct pointer
    let mut zf_prog = IrProgram::default();
    zf_prog.globals.push(IrGlobal {
        name: "STRUCT".into(),
        ty: IrType::Array {
            elem: Box::new(u8t.clone()),
            len: 32,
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
    zf_prog.functions.push(IrFunction {
        id: 0,
        name: "zero_fields".into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count: 0,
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
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 0,
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u16t.clone(),
                    val: 0,
                },
                IrInst::FieldAddr {
                    dst: 3,
                    base: 0,
                    byte_offset: 13,
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 4,
                    base: 0,
                    byte_offset: 14,
                },
                IrInst::StorePtr {
                    addr: 4,
                    val: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 5,
                    base: 0,
                    byte_offset: 15,
                },
                IrInst::StorePtr {
                    addr: 5,
                    val: 2,
                    ty: u16t.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 6,
                    base: 0,
                    byte_offset: 17,
                },
                IrInst::StorePtr {
                    addr: 6,
                    val: 2,
                    ty: u16t,
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 7,
                    base: 0,
                    byte_offset: 19,
                },
                IrInst::StorePtr {
                    addr: 7,
                    val: 1,
                    ty: u8t.clone(),
                    volatile: false,
                },
                IrInst::FieldAddr {
                    dst: 8,
                    base: 0,
                    byte_offset: 20,
                },
                IrInst::StorePtr {
                    addr: 8,
                    val: 1,
                    ty: u8t,
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        }],
        next_val: 9,
    });
    assert!(coalesce_zero_field_stores(&mut zf_prog.functions[0]));
    assert!(
        zf_prog.functions[0].blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::MemSet { len: 8, .. }))
    );
    aun_ir::verify::verify_program(&zf_prog).expect("coalesced zero-field prog verifies");
}

#[test]
fn lower_mem_write_u8_and_mem_read_u8_copy_loops() {
    let src = r#"
struct Hud {
line: [u8; 44],
}

#[align(256)]
static mut G_HUD: Hud = Hud { line: [0u8; 44] };

pub fn tvram_flush(dst: u16) {
let col0: u16 = 2u16;
for i in 0u8..44u8 {
    unsafe { mem_write_u8(dst +% col0 +% (i as u16), G_HUD.line[i as u16]) };
}
}

pub fn read_vram_loop(src: u16) {
for i in 0u8..44u8 {
    G_HUD.line[i as u16] = unsafe { mem_read_u8(src +% (i as u16)) };
}
}

pub fn fill_vram_loop(dst: u16) {
for i in 0u8..32u8 {
    unsafe { mem_write_u8(dst +% (i as u16), 0x20u8) };
}
}

pub fn fixed_overlap_copy() {
for i in 0u8..16u8 {
    unsafe { mem_write_u8(0xD001u16 +% (i as u16), mem_read_u8(0xD000u16 +% (i as u16))) };
}
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    let globals = prog.globals.clone();

    // 1. tvram_flush: mem_write_u8(dst + col0 + i, G_HUD.line[i]) -> MemCopy(len = 44)
    let f_flush = prog
        .functions
        .iter_mut()
        .find(|f| f.name == "tvram_flush")
        .unwrap();
    assert!(lower_memset_memcpy_loops_with_globals(
        f_flush, &globals, true
    ));
    assert!(
        f_flush
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, IrInst::MemCopy { len: 44, .. })),
        "tvram_flush should lower to MemCopy(len=44)"
    );

    // 2. read_vram_loop: G_HUD.line[i] = mem_read_u8(src + i) -> MemCopy(len = 44)
    let f_read = prog
        .functions
        .iter_mut()
        .find(|f| f.name == "read_vram_loop")
        .unwrap();
    assert!(lower_memset_memcpy_loops_with_globals(
        f_read, &globals, true
    ));
    assert!(
        f_read
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, IrInst::MemCopy { len: 44, .. })),
        "read_vram_loop should lower to MemCopy(len=44)"
    );

    // 3. fill_vram_loop: mem_write_u8(dst + i, 0x20) -> MemSet(len = 32)
    let f_fill = prog
        .functions
        .iter_mut()
        .find(|f| f.name == "fill_vram_loop")
        .unwrap();
    assert!(lower_memset_memcpy_loops_with_globals(
        f_fill, &globals, true
    ));
    assert!(
        f_fill
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, IrInst::MemSet { len: 32, .. })),
        "fill_vram_loop should lower to MemSet(len=32)"
    );

    // 4. fixed_overlap_copy: overlapping fixed addresses must NOT lower to MemCopy
    let f_alias = prog
        .functions
        .iter_mut()
        .find(|f| f.name == "fixed_overlap_copy")
        .unwrap();
    assert!(!lower_memset_memcpy_loops_with_globals(
        f_alias, &globals, true
    ));
    assert!(
        !f_alias
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, IrInst::MemCopy { .. })),
        "fixed_overlap_copy must not lower overlapping fixed addresses to MemCopy"
    );

    aun_ir::verify::verify_program(&prog).expect("lowered MIR must pass verifier");
}

#[test]
fn osr_slice_loadptr_and_u16_countdown() {
    let src = r#"
struct Hud {
line: [u8; 44],
}

#[align(256)]
static mut G_HUD: Hud = Hud { line: [0u8; 44] };

pub fn put_str(col: u8, s: &const [u8]) {
let mut c: u8 = col;
let mut i: u16 = 0u16;
while i < s.len() {
    G_HUD.line[c as u16] = s[i];
    c = c +% 1u8;
    i = i +% 1u16;
}
}

pub fn put_str_for(col: u8, s: &const [u8]) {
let mut c: u8 = col;
for i in 0u16..s.len() {
    G_HUD.line[c as u16] = s[i];
    c = c +% 1u8;
}
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

    for fname in ["put_str", "put_str_for"] {
        let f = prog.functions.iter().find(|f| f.name == fname).unwrap();
        assert!(
            f.locals.iter().any(|l| l.name.starts_with("__osr_ptr_")),
            "{fname} should promote slice iteration to __osr_ptr_*"
        );
        assert!(
            !f.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, IrInst::IndexAddr { len: 0, .. })),
            "{fname} should eliminate slice IndexAddr via OSR"
        );
        assert!(
            f.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Sub,
                        ..
                    }
                )
            }) && f.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Ne,
                        ..
                    }
                )
            }),
            "{fname} should convert u16 countup loop to countdown"
        );
    }
}

#[test]
fn osr_byte_copy_loop_put_str_nul_and_col_cap() {
    let src = r#"
pub fn put_str(col: u8, s: &const [u8]) -> u8 {
let mut c: u8 = col;
let mut i: u16 = 0u16;
while i < s.len() && c < 44u8 {
    let ch: u8 = s[i];
    if ch == 0u8 {
        return c;
    }
    unsafe { mem_write_u8(0xF100u16 +% (c as u16), ch) };
    c = c +% 1u8;
    i = i +% 1u16;
}
c
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

    let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
    let fa = &analysis.fns[0];
    assert_eq!(
        fa.byte_copy_loops.len(),
        1,
        "put_str should be recognized as a ByteCopyLoop:\n{:?}",
        prog.functions[0].blocks
    );
    let bcl = &fa.byte_copy_loops[0];
    assert!(bcl.is_u8_cnt, "col < 44 cap guarantees u8 djnz trip count");
    assert!(
        matches!(bcl.sentinel, Some((0, _))),
        "ch == 0 early exit must be preserved, got {:?}",
        bcl.sentinel
    );
    assert!(bcl.inc_e_fixed, "0xF100 + c stays within a 256-byte page");
}

#[test]
fn osr_byte_copy_loop_iv_bound_exit_and_256b_static_struct_field() {
    let src = r#"
const HUD_WIDTH: u8 = 44u8;

pub struct HudWork {
line: [u8; 44],
dirty: u8,
}

static mut G_HUD: HudWork @ 0xF100;

pub struct HudOffset {
pad: [u8; 256],
line: [u8; 44],
}

static mut G_HUD_OFF: HudOffset @ 0xF000;

#[align(256)]
static mut G_HUD_RAM: HudWork = HudWork { line: [0u8; 44], dirty: 0u8 };

static mut G_PLAIN_ARR: [u8; 44] @ 0xF300;

pub struct UnalignedHud {
pad: [u8; 4],
line: [u8; 44],
}

static mut G_HUD_UNALIGNED: UnalignedHud @ 0xF100;

pub fn put_str_hud(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_offset256(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_OFF.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_ram256(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_RAM.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_plain_arr(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_PLAIN_ARR[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn put_str_unaligned(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD_UNALIGNED.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

// Negative soundness tests: MUST NOT become ByteCopyLoop!
pub fn bad_wrong_bound_assign(pos_in: u8, s: &const [u8], m: u16) {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = m;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn bad_iv_live_out(pos_in: u8, s: &const [u8]) -> u16 {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
i
}

pub fn bad_inclusive_equal_exit(pos_in: u8, s: &const [u8]) {
let mut pos: u8 = pos_in;
let mut i: u16 = 0u16;
while i <= 10u16 && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        i = 10u16;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
}

pub fn bad_side_effect_in_early_arm(pos_in: u8, s: &const [u8]) -> u8 {
let mut pos: u8 = pos_in;
let n: u16 = s.len();
let mut i: u16 = 0u16;
while i < n && pos < HUD_WIDTH {
    let ch: u8 = s[i];
    if ch == 0u8 {
        pos = pos +% 1u8;
        i = n;
    } else {
        G_HUD.line[pos as u16] = ch;
        pos = pos +% 1u8;
        i = i +% 1u16;
    }
}
pos
}
"#;
    for is_release in [false, true] {
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, is_release);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
        let get_fa = |name: &str| {
            let idx = prog.functions.iter().position(|f| f.name == name).unwrap();
            (&prog.functions[idx], &analysis.fns[idx])
        };

        let (f_hud, fa_hud) = get_fa("put_str_hud");
        assert_eq!(
            fa_hud.byte_copy_loops.len(),
            1,
            "put_str_hud (release={is_release}) should trigger ByteCopyLoop:\n{:?}",
            f_hud.blocks
        );
        let bcl_hud = &fa_hud.byte_copy_loops[0];
        assert!(bcl_hud.is_u8_cnt);
        assert!(matches!(bcl_hud.sentinel, Some((0, true))));
        assert!(bcl_hud.inc_e_fixed, "0xF100 + 0 is 256B-aligned fixed");
        assert!(!bcl_hud.dst_live_out);

        let (_, fa_off) = get_fa("put_str_offset256");
        assert_eq!(fa_off.byte_copy_loops.len(), 1);
        assert!(
            fa_off.byte_copy_loops[0].inc_e_fixed,
            "0xF000 + 256 is 256B-aligned fixed"
        );

        let (_, fa_ram) = get_fa("put_str_ram256");
        assert_eq!(fa_ram.byte_copy_loops.len(), 1);
        assert!(
            fa_ram.byte_copy_loops[0].inc_e_ram_global,
            "#[align(256)] G_HUD_RAM.line at offset 0 should set inc_e_ram_global"
        );

        let (_, fa_arr) = get_fa("put_str_plain_arr");
        assert_eq!(fa_arr.byte_copy_loops.len(), 1);
        assert!(
            fa_arr.byte_copy_loops[0].inc_e_fixed,
            "0xF300 plain static array should set inc_e_fixed"
        );

        let (_, fa_unaligned) = get_fa("put_str_unaligned");
        assert_eq!(fa_unaligned.byte_copy_loops.len(), 1);
        assert!(
            !fa_unaligned.byte_copy_loops[0].inc_e_fixed,
            "0xF100 + 4 is NOT 256B-aligned, must use inc de"
        );

        for bad in [
            "bad_wrong_bound_assign",
            "bad_iv_live_out",
            "bad_inclusive_equal_exit",
            "bad_side_effect_in_early_arm",
        ] {
            let (_, fa_bad) = get_fa(bad);
            assert!(
                fa_bad.byte_copy_loops.is_empty(),
                "{bad} (release={is_release}) must NOT trigger ByteCopyLoop"
            );
        }
    }
}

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

#[test]
fn rewrites_or_aborts_countdown_on_early_exit_iv_uses() {
    let src = r#"
struct Slot { active: u8, val: u8 }
static mut SLOTS: [Slot; 3] = [Slot { active: 0u8, val: 0u8 }; 3];
static mut FOUND: u8 = 0xFFu8;

pub fn find_return(v: u8) {
for i in 0u8..3u8 {
    let ii: u16 = i as u16;
    if SLOTS[ii].active == 0u8 {
        SLOTS[ii].active = 1u8;
        SLOTS[ii].val = v;
        FOUND = i;
        return;
    }
}
}

pub fn reuse_after_break(stop: u8) -> u8 {
let mut i: u8 = 0u8;
while i < 4u8 {
    if i == stop {
        break;
    }
    i = i +% 1u8;
}
while i < 6u8 {
    i = i +% 1u8;
}
i
}

pub fn find_u16_return(n: u16, want: u16) -> u16 {
for i in 0u16..n {
    if i == want {
        return i;
    }
}
0xFFFFu16
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front compile");
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

    // 1. `find_return` converts to countdown AND rewrites early-exit LoadLocal(iv) to `3 - rem` (never raw `rem`).
    let f_ret = prog
        .functions
        .iter()
        .find(|f| f.name == "find_return")
        .unwrap();
    assert!(
        f_ret.blocks.iter().any(|b| {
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
        "find_return should still convert to countdown:\n{f_ret:?}"
    );
    let has_3_sub = f_ret.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Return(_))
            && b.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Sub,
                        ..
                    }
                )
            })
    });
    assert!(
        has_3_sub,
        "find_return early-exit block must compute `3 - rem`:\n{f_ret:?}"
    );

    // 2. `reuse_after_break` must NOT convert loop 1 (first `i < 4u8` loop) to countdown
    // because `i` is later read & mutated by the second loop!
    let f_reuse = prog
        .functions
        .iter()
        .find(|f| f.name == "reuse_after_break")
        .unwrap();
    assert!(
        !f_reuse.blocks.iter().any(|b| {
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
        "reuse_after_break must abort countdown conversion when `i` is live & mutated after break:\n{f_reuse:?}"
    );

    // 3. `find_u16_return` must NOT convert `u16` loop to countdown because early-return reads `i`.
    let f_u16 = prog
        .functions
        .iter()
        .find(|f| f.name == "find_u16_return")
        .unwrap();
    assert!(
        !f_u16.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::BinOp {
                            op: IrBinOp::Ne,
                            ty: IrType::Int(IntType::U16),
                            ..
                        }
                    )
                })
        }),
        "find_u16_return must abort u16 countdown conversion when early return reads `i`:\n{f_u16:?}"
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
        export_asm_layout: None,
    }
}

fn make_test_fn(
    name: &str,
    param_count: usize,
    locals: Vec<LocalSlot>,
    ret_ty: IrType,
    blocks: Vec<BasicBlock>,
    next_val: ValueId,
) -> IrFunction {
    IrFunction {
        id: 0,
        name: name.into(),
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        param_count,
        locals,
        ret_ty,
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
        blocks,
        next_val,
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
            LocalSlot {
                id: 0,
                name: "b".into(),
                ty: ref_ball.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "orig_x".into(),
                ty: q10_6.clone(),
                mutable: false,
            },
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
            LocalSlot {
                id: 0,
                name: "b".into(),
                ty: ref_ball.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "c".into(),
                ty: u8t.clone(),
                mutable: false,
            },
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
            IrInst::InlineAsm {
                template: "nop".into(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                clobbers: Vec::new(),
            },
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
                LocalSlot {
                    id: 0,
                    name: "b".into(),
                    ty: ref_ball.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "unk".into(),
                    ty: ptr_u8.clone(),
                    mutable: false,
                },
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
        vec![LocalSlot {
            id: 0,
            name: "b".into(),
            ty: ref_ball.clone(),
            mutable: false,
        }],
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
        vec![LocalSlot {
            id: 0,
            name: "b".into(),
            ty: ref_ball.clone(),
            mutable: false,
        }],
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
        vec![LocalSlot {
            id: 0,
            name: "b".into(),
            ty: ref_ball.clone(),
            mutable: false,
        }],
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
            LocalSlot {
                id: 0,
                name: "b".into(),
                ty: ref_ball.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "unk".into(),
                ty: ptr_u8.clone(),
                mutable: false,
            },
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
            LocalSlot {
                id: 0,
                name: "off".into(),
                ty: u8t.clone(),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "vp".into(),
                ty: u16t.clone(),
                mutable: false,
            },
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

#[test]
fn ch_reset_multi_memset_and_span_coalesces() {
    let src = r#"
struct Ch {
active: u8,
ptr: u16,
base: u16,
voice_tbl: u16,
wait: u16,
gate: u16,
q: u8,
vol: u8,
f1: u8,
f2: u8,
f3: u8,
f4: u8,
f5: u8,
f6: u8,
f7: u8,
f8: u8,
ssg_nfreq: u8,
detune: i16,
sweep: i16,
cur_freq: u16,
cur_blk: u8,
fm_con: u8,
fm_tl: [u8; 4],
rep_sp: u8,
rep_cnt: [u8; 4],
lfo: [u8; 12],
}
pub fn ch_reset_test(c: &mut Ch, base: u16, vtbl: u16, off: u16) {
c.active = if off != 0u16 { 1u8 } else { 0u8 };
c.base = base;
c.ptr = base +% off;
c.voice_tbl = vtbl;
c.wait = 1u16;
c.gate = 0u16;
c.q = 7u8;
c.vol = 12u8;
c.f1 = 0u8;
c.f2 = 0u8;
c.f3 = 0u8;
c.f4 = 0u8;
c.f5 = 0u8;
c.f6 = 0u8;
c.f7 = 0u8;
c.f8 = 0u8;
c.ssg_nfreq = 12u8;
c.detune = 0i16;
c.sweep = 0i16;
c.cur_freq = 256u16;
c.cur_blk = 4u8;
c.fm_con = 4u8;
let mut i: u8 = 0u8;
while i < 4u8 {
    c.fm_tl[i] = 0u8;
    c.rep_cnt[i] = 0u8;
    i = i +% 1u8;
}
c.rep_sp = 0u8;
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("ch_reset_test IR verifies");
    let f = &prog.functions[0];
    let memsets: Vec<_> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::MemSet { .. }))
        .collect();
    assert!(
        memsets
            .iter()
            .any(|i| matches!(i, IrInst::MemSet { len, .. } if *len >= 30)),
        "blocks={:#?}",
        f.blocks
    );
}

#[test]
fn reassociate_base_disp_folds_hoisted_offsets() {
    let src = r#"
pub fn sum_cols(base: u16) -> u8 {
let p4: u16 = base +% 4u16;
let p8: u16 = base +% 8u16;
let mut acc: u8 = 0u8;
let mut i: u8 = 0u8;
while i < 4u8 {
    let i16: u16 = i as u16;
    acc = acc +% unsafe { mem_read_u8(base +% i16) };
    acc = acc +% unsafe { mem_read_u8(p4 +% i16) };
    acc = acc +% unsafe { mem_read_u8(p8 +% i16) };
    i = i +% 1u8;
}
acc
}
"#;
    let mut prog = aun_front::compile_str(0, src).unwrap();
    aun_ir::opt::optimize_program(&mut prog);
    optimize_z80_program(&mut prog, true);
    aun_ir::verify::verify_program(&prog).expect("reassociated IR verifies");
    let f = &prog.functions[0];
    let fa_offs: Vec<u16> = f
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|i| match i {
            IrInst::FieldAddr { byte_offset, .. } if *byte_offset > 0 => Some(*byte_offset),
            _ => None,
        })
        .collect();
    assert!(
        fa_offs.contains(&4) && fa_offs.contains(&8),
        "expected FieldAddr(+4, +8), got {fa_offs:?} in {:?}",
        f.blocks
    );
}

#[test]
fn issue72_phi_copy_coalescing_respects_interference() {
    let u8t = IrType::Int(IntType::U8);
    let slot = |id: u32, name: &str| LocalSlot {
        id,
        name: name.into(),
        ty: u8t.clone(),
        mutable: true,
    };
    let konst = |dst, val| IrInst::ConstInt {
        dst,
        ty: u8t.clone(),
        val,
    };
    let load = |dst, slot| IrInst::LoadLocal {
        dst,
        slot,
        ty: u8t.clone(),
    };
    let store = |slot, val| IrInst::StoreLocal {
        slot,
        val,
        ty: u8t.clone(),
    };
    // bb0 initialises the header slot 0; bb1 copies it to the join slot 1, which bb2
    // copies back, as destructed SSA does around a `continue`. `extra` runs in bb1
    // after the first copy.
    let build = |extra: Vec<IrInst>| {
        let mut body = vec![load(1, 0), store(1, 1)];
        body.extend(extra);
        make_test_fn(
            "f",
            0,
            vec![slot(0, "x"), slot(1, "__phi_9"), slot(2, "out")],
            IrType::Unit,
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![konst(0, 1), store(0, 0)],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: body,
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![load(2, 1), store(0, 2)],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![load(3, 0), store(2, 3)],
                    term: Terminator::Return(None),
                },
            ],
            16,
        )
    };

    let mut plain = build(vec![]);
    assert!(coalesce_phi_copies(&mut plain));
    assert!(
        !plain.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
            i,
            IrInst::LoadLocal { slot: 1, .. } | IrInst::StoreLocal { slot: 1, .. }
        )),
        "join slot merged into the header slot: {:?}",
        plain.blocks
    );
    assert!(plain.blocks[1].insts.is_empty() && plain.blocks[2].insts.is_empty());

    // The header slot is overwritten while the join slot still holds the old value.
    let mut written = build(vec![konst(4, 7), store(0, 4)]);
    assert!(!coalesce_phi_copies(&mut written), "{:?}", written.blocks);

    // A value read from the header slot is used after the join slot is overwritten.
    let mut lazy = build(vec![load(5, 0), konst(6, 7), store(1, 6), store(2, 5)]);
    assert!(!coalesce_phi_copies(&mut lazy), "{:?}", lazy.blocks);
}
