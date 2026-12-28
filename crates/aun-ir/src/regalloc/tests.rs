use super::*;
use crate::{ArithMode, BasicBlock, IntType, IrBinOp, IrType, LocalSlot};

#[test]
fn colors_disjoint_loop_slots_and_separates_interfering_ones() {
    let u32t = IrType::Int(IntType::U32);
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "f".into(),
        param_count: 1,
        is_pub: false,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![
            LocalSlot::new(0, "n".into(), u32t.clone(), false),
            LocalSlot::new(1, "acc".into(), u32t.clone(), true),
            LocalSlot::new(2, "i".into(), u32t.clone(), true),
        ],
        ret_ty: u32t.clone(),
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
                        ty: u32t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 0,
                        ty: u32t.clone(),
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
                        ty: u32t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Checked,
                        ty: u32t.clone(),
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
                        slot: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 2,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 6,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 7,
                        ty: u32t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 5,
                        rhs: 7,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 8,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::LoadLocal {
                    dst: 9,
                    slot: 1,
                    ty: u32t.clone(),
                }],
                term: Terminator::Return(Some(9)),
            },
        ],
        next_val: 10,
        ..Default::default()
    });
    let val_sizes: HashMap<ValueId, u16> = (0..10).map(|v| (v, 4)).collect();
    let alloc = allocate_cross_block_regs(&prog, &prog.functions[0], &val_sizes, 8, 9);
    assert_eq!(alloc.slot_regs.len(), 3);
    let r0 = alloc.slot_regs[&0];
    let r1 = alloc.slot_regs[&1];
    let r2 = alloc.slot_regs[&2];
    assert_ne!(r0, r1);
    assert_ne!(r0, r2);
    assert_ne!(r1, r2);
    assert_eq!(alloc.num_used, 3);
}

#[test]
fn loop_depth_weighting_deprioritizes_cold_addr_global_for_inner_loop_slot() {
    let u32t = IrType::Int(IntType::U32);
    let mut prog = IrProgram::default();
    prog.functions.push(IrFunction {
        id: 0,
        name: "cold_global_vs_loop_acc".into(),
        param_count: 0,
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![LocalSlot::new(0, "acc".into(), u32t.clone(), true)],
        ret_ty: u32t.clone(),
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
            // bb0 (depth 0): cold AddrGlobal(0) used across bb0 and bb2 (both depth 0)
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u32t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 1,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            },
            // bb1 (depth 1 loop): updates slot 0 while cold AddrGlobal v0 is live across it
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u32t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 4,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u32t.clone(),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Checked,
                        ty: u32t.clone(),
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
            // bb2 (depth 0): uses both cold AddrGlobal v0 and loop acc slot 0
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 7,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 7,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(8)),
            },
        ],
        next_val: 9,
        ..Default::default()
    });
    let val_sizes: HashMap<ValueId, u16> = (0..9).map(|v| (v, 4)).collect();
    // With only 1 register available, the inner-loop accumulator slot 0 must win over cold AddrGlobal v0.
    let alloc = allocate_cross_block_regs(&prog, &prog.functions[0], &val_sizes, 4, 1);
    assert_eq!(alloc.slot_regs.get(&0), Some(&0));
    assert!(!alloc.val_regs.contains_key(&0));
}

#[test]
fn issue667_caller_saved_color_assigned_only_to_call_free_live_ranges() {
    let u32t = IrType::Int(IntType::U32);
    let boolt = IrType::Bool;
    // Function with a cold Call in bb2:
    // - slot 0 is live across the Call in bb2 -> MUST get callee-saved color 0 (never color 1)
    // - v1 is defined in bb0 and used in bb1 (call-free path) -> prefers caller-saved color 1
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
            insts: vec![],
            term: Terminator::Return(None),
        }],
        next_val: 0,
        ..Default::default()
    });
    prog.functions.push(IrFunction {
        id: 1,
        name: "caller".into(),
        param_count: 1,
        is_pub: true,
        inline_hint: Default::default(),
        is_hot: false,
        branch_hints: Default::default(),
        unroll_hints: Default::default(),
        locals: vec![
            LocalSlot::new(0, "p".into(), u32t.clone(), false),
            LocalSlot::new(1, "acc".into(), u32t.clone(), true),
        ],
        ret_ty: u32t.clone(),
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
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u32t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Checked,
                        ty: boolt,
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 3,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 4,
                        rhs: 2,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(5)),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![],
                        site_id: None,
                    },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 1,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Return(Some(6)),
            },
        ],
        next_val: 7,
        ..Default::default()
    });
    let val_sizes: HashMap<ValueId, u16> = (0..7).map(|v| (v, 4)).collect();
    let alloc =
        allocate_cross_block_regs_with_caller_saved(&prog, &prog.functions[1], &val_sizes, 4, 1, 1);
    // slot 1 (`acc`) crosses the Call in bb2 -> must get callee-saved color 0.
    assert_eq!(alloc.slot_regs.get(&1), Some(&0));
    // v2 never crosses the Call -> takes caller-saved color 1 without spilling!
    assert_eq!(alloc.val_regs.get(&2), Some(&1));
}

#[test]
fn issue923_loop_carried_local_beats_cold_arm_addr_global() {
    let u32t = IrType::Int(IntType::U32);
    let boolt = IrType::Bool;
    let mut prog = IrProgram::default();
    prog.globals.push(crate::IrGlobal {
        name: "MMC1_REGS".into(),
        ty: IrType::Array {
            elem: Box::new(u32t.clone()),
            len: 8,
        },
        is_pub: false,
        mutable: true,
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_extern: false,
        align: 4,
        soa: false,
        space: None,
        owner_state: None,
        owned_by_irq: None,
        export_name: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: vec![],
    });
    prog.functions.push(IrFunction {
        id: 0,
        name: "mmc1_poll".into(),
        is_pub: true,
        inline_hint: crate::InlineHint::Auto,
        is_hot: true,
        param_count: 1,
        locals: vec![
            LocalSlot::new(0, "cond".into(), boolt.clone(), false),
            LocalSlot::new(1, "ram_page".into(), u32t.clone(), true),
        ],
        ret_ty: u32t.clone(),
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
        branch_hints: HashMap::new(),
        unroll_hints: Default::default(),
        blocks: vec![
            // bb0 (depth 0): init ram_page = 0, define MMC1_REGS = AddrGlobal(0)
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u32t.clone(),
                        val: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::AddrGlobal { dst: 1, global: 0 },
                ],
                term: Terminator::Goto(1),
            },
            // bb1 (depth 1 hot poll header): reads cond, branches to cold arm bb2 or hot latch bb3
            BasicBlock {
                id: 1,
                insts: vec![IrInst::LoadLocal {
                    dst: 2,
                    slot: 0,
                    ty: boolt.clone(),
                }],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            // bb2 (depth 1 cold write arm): uses MMC1_REGS 6 times and updates ram_page
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::FieldAddr {
                        dst: 3,
                        base: 1,
                        byte_offset: 0,
                    },
                    IrInst::FieldAddr {
                        dst: 4,
                        base: 1,
                        byte_offset: 4,
                    },
                    IrInst::FieldAddr {
                        dst: 5,
                        base: 1,
                        byte_offset: 8,
                    },
                    IrInst::FieldAddr {
                        dst: 6,
                        base: 1,
                        byte_offset: 12,
                    },
                    IrInst::FieldAddr {
                        dst: 7,
                        base: 1,
                        byte_offset: 16,
                    },
                    IrInst::FieldAddr {
                        dst: 8,
                        base: 1,
                        byte_offset: 20,
                    },
                    IrInst::LoadPtr {
                        dst: 9,
                        addr: 3,
                        ty: u32t.clone(),
                        volatile: false,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 9,
                        ty: u32t.clone(),
                    },
                ],
                term: Terminator::Goto(3),
            },
            // bb3 (depth 1 hot latch): reads ram_page and loops back to bb1
            BasicBlock {
                id: 3,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 10,
                        slot: 1,
                        ty: u32t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Checked,
                        ty: boolt,
                        lhs: 10,
                        rhs: 0,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 11,
                    then_bb: 1,
                    else_bb: 4,
                },
            },
            BasicBlock {
                id: 4,
                insts: vec![],
                term: Terminator::Return(Some(10)),
            },
        ],
        next_val: 12,
        ..Default::default()
    });
    let val_sizes: HashMap<ValueId, u16> = (0..12).map(|v| (v, 4)).collect();
    // With only 1 register available, loop-carried `ram_page` (slot 1) must beat
    // cold-arm-only `AddrGlobal` (v1) even though v1 has 6 FieldAddr uses in bb2.
    let alloc = allocate_cross_block_regs(&prog, &prog.functions[0], &val_sizes, 4, 1);
    assert_eq!(
        alloc.slot_regs.get(&1),
        Some(&0),
        "loop-carried ram_page must win register over cold-arm AddrGlobal"
    );
}

#[test]
fn shared_intra_fn_use_summary_and_trunc_casts_handle_switch_terminator() {
    let u8t = IrType::Int(IntType::U8);
    let u32t = IrType::Int(IntType::U32);
    let mut prog = IrProgram::default();
    let f = IrFunction {
        id: 0,
        name: "sw".into(),
        param_count: 1,
        locals: vec![
            LocalSlot::new(0, "x".into(), u32t.clone(), false),
            LocalSlot::new(1, "out".into(), u8t.clone(), true),
        ],
        ret_ty: IrType::Unit,
        blocks: vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::Cast {
                        dst: 1,
                        val: 0,
                        from_ty: u32t.clone(),
                        to_ty: u8t.clone(),
                    },
                    IrInst::Cast {
                        dst: 2,
                        val: 0,
                        from_ty: u32t.clone(),
                        to_ty: u8t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 2,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Switch(Box::new(crate::SwitchTerm {
                    discr: 1,
                    ty: u8t,
                    cases: vec![(0, 1)],
                    default_bb: 1,
                })),
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ],
        next_val: 3,
        ..Default::default()
    };
    prog.functions.push(f);
    let fref = &prog.functions[0];
    let summary = collect_fn_use_summary(fref, true);
    assert_eq!(summary.total_uses.get(&1).copied(), Some(1));
    assert_eq!(summary.total_uses.get(&2).copied(), Some(1));
    // v1 is used by Switch terminator -> NOT store-only; v2 is used only by u8 StoreLocal -> IS store-only!
    let truncs = collect_trunc_store_only_casts(&prog, fref, &HashSet::new());
    assert!(!truncs.contains(&1));
    assert!(truncs.contains(&2));
}
