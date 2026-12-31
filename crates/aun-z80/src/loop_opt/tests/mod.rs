mod induction_vars;
mod load_scheduling;
mod memory_idioms;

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
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot::new(0, "s".into(), u32t.clone(), true),
            LocalSlot::new(1, "p".into(), u16t.clone(), false),
        ],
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
        ..Default::default()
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
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot::new(0, "i".into(), u8t.clone(), true)],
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
        ..Default::default()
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
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot::new(0, "i".into(), u8t.clone(), true)],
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
                        val: 0x1234,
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
        ..Default::default()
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
    let mk_arr = |name: &str, len: u32| IrGlobal {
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
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot::new(0, "i".into(), u8t.clone(), true)],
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
        ..Default::default()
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
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot::new(0, "i".into(), u8t.clone(), true)],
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
        ..Default::default()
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
        unroll_hints: Default::default(),
        param_count: 0,
        locals: vec![LocalSlot::new(0, "i".into(), u8t.clone(), true)],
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
        ..Default::default()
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
        unroll_hints: Default::default(),
        param_count: 1,
        locals: vec![
            LocalSlot::new(0, "acc".into(), u8t.clone(), true),
            LocalSlot::new(1, "op".into(), u8t.clone(), true),
        ],
        ret_ty: u8t.clone(),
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
        ..Default::default()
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
        unroll_hints: Default::default(),
        param_count: 0,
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
        ..Default::default()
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
            f.locals
                .iter()
                .any(|l| l.name.starts_with("__osr_ptr_") || l.name.starts_with("__bcl_src")),
            "{fname} should promote slice iteration to __osr_ptr_* or __bcl_src (#412)"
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
        unroll_hints: Default::default(),
        param_count,
        locals,
        ret_ty,
        is_test: false,
        expected_panic: None,
        is_reentrant: false,
        interrupt_source: None,
        isr_using: None,
        allow_regs: Vec::new(),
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
        ..Default::default()
    }
}
