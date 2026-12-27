mod part2;

use super::*;
use crate::{ArithMode, BasicBlock, IntType, IrBinOp, verify};

#[allow(clippy::too_many_arguments)]
fn make_test_fn(
    id: u32,
    name: &str,
    is_pub: bool,
    param_count: usize,
    locals: Vec<LocalSlot>,
    ret_ty: IrType,
    blocks: Vec<BasicBlock>,
    next_val: ValueId,
) -> IrFunction {
    IrFunction {
        id,
        name: name.into(),
        is_pub,
        inline_hint: InlineHint::Auto,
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
        requires_banks: vec![],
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
fn inlines_single_caller_multi_return_and_eliminates_callee() {
    let mut prog = IrProgram::default();
    // fn helper(x: u8) -> u8 { if x > 10 { return 10; } return x +% 1; }
    prog.functions.push(make_test_fn(
        0,
        "helper",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Int(IntType::U8),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Gt,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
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
                    ty: IrType::Int(IntType::U8),
                    val: 10,
                }],
                term: Terminator::Return(Some(3)),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: IrType::Int(IntType::U8),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(6)),
            },
        ],
        7,
    ));

    // pub fn caller(v: u8) -> u8 { helper(v) +% 2 }
    prog.functions.push(make_test_fn(
        1,
        "caller",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "v".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Int(IntType::U8),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: IrType::Int(IntType::U8),
                    val: 2,
                },
                IrInst::BinOp {
                    dst: 3,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs: 1,
                    rhs: 2,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(3)),
        }],
        4,
    ));

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed);
    assert!(
        prog.functions[0].blocks.is_empty(),
        "single-caller helper eliminated"
    );
    assert!(
        !prog.functions[1]
            .blocks
            .iter()
            .any(|bb| bb.insts.iter().any(|i| matches!(i, IrInst::Call { .. }))),
        "call must be inlined into caller"
    );
    verify::verify_program(&prog).expect("MIR must verify after inlining");
}

#[test]
fn preserves_public_tiny_leaf_and_inlines_tiny_private_leaf_at_multiple_sites() {
    let mut prog = IrProgram::default();
    // fn tiny(x: u8) -> u8 { x +% 1 }
    prog.functions.push(make_test_fn(
        0,
        "tiny",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Int(IntType::U8),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: IrType::Int(IntType::U8),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: 2,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs: 0,
                    rhs: 1,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(2)),
        }],
        3,
    ));
    // pub fn use2(a: u8, b: u8) -> u8 { tiny(a) +% tiny(b) }
    prog.functions.push(make_test_fn(
        1,
        "use2",
        true,
        2,
        vec![
            LocalSlot {
                id: 0,
                name: "a".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "b".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
        ],
        IrType::Int(IntType::U8),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::Call {
                    dst: Some(1),
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 1,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::Call {
                    dst: Some(3),
                    func: 0,
                    args: vec![2],
                    site_id: None,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs: 1,
                    rhs: 3,
                    site_id: 0,
                },
            ],
            term: Terminator::Return(Some(4)),
        }],
        5,
    ));

    inline_functions(&mut prog, &OptConfig::default());
    assert!(prog.functions[0].blocks.is_empty());
    assert!(
        !prog.functions[1].blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Call { .. }))
    );
    verify::verify_program(&prog).expect("MIR must verify after multi-site tiny inlining");
}

#[test]
fn inlines_multi_caller_small_helper_in_loop_and_triggers_cse() {
    let mut prog = IrProgram::default();
    prog.globals.push(crate::IrGlobal {
        name: "ARR".into(),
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

    // fn helper(idx: u8) (> MAX_TINY_LEAF_INSTS = 6, ~11 insts):
    // ARR[idx as u16] = ARR[idx as u16] +% 1;
    prog.functions.push(make_test_fn(
        0,
        "helper",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "idx".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: IrType::Int(IntType::U8),
                },
                IrInst::Cast {
                    dst: 1,
                    val: 0,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                },
                IrInst::AddrGlobal { dst: 2, global: 0 },
                IrInst::IndexAddr {
                    dst: 3,
                    base: 2,
                    index: 1,
                    elem_size: 2,
                    len: 8,
                    site_id: 0,
                },
                IrInst::LoadPtr {
                    dst: 4,
                    addr: 3,
                    ty: IrType::Int(IntType::U16),
                    volatile: false,
                },
                IrInst::ConstInt {
                    dst: 5,
                    ty: IrType::Int(IntType::U16),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: 6,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U16),
                    lhs: 4,
                    rhs: 5,
                    site_id: 0,
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 6,
                    ty: IrType::Int(IntType::U16),
                    volatile: false,
                },
            ],
            term: Terminator::Return(None),
        }],
        7,
    ));

    // pub fn hot_loop(n: u8) -> u16: loops and calls helper(i) twice per iteration
    prog.functions.push(make_test_fn(
        1,
        "hot_loop",
        true,
        1,
        vec![
            LocalSlot {
                id: 0,
                name: "n".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            },
            LocalSlot {
                id: 1,
                name: "i".into(),
                ty: IrType::Int(IntType::U8),
                mutable: true,
            },
        ],
        IrType::Int(IntType::U16),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstInt {
                    dst: 0,
                    ty: IrType::Int(IntType::U8),
                    val: 0,
                }],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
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
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::Cast {
                        dst: 5,
                        val: 4,
                        from_ty: IrType::Int(IntType::U8),
                        to_ty: IrType::Int(IntType::U16),
                    },
                    IrInst::AddrGlobal { dst: 6, global: 0 },
                    IrInst::IndexAddr {
                        dst: 7,
                        base: 6,
                        index: 5,
                        elem_size: 2,
                        len: 8,
                        site_id: 0,
                    },
                    IrInst::LoadPtr {
                        dst: 8,
                        addr: 7,
                        ty: IrType::Int(IntType::U16),
                        volatile: false,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![4],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![4],
                        site_id: None,
                    },
                    IrInst::ConstInt {
                        dst: 9,
                        ty: IrType::Int(IntType::U8),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 10,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 4,
                        rhs: 9,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 10,
                        ty: IrType::Int(IntType::U8),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![IrInst::ConstInt {
                    dst: 11,
                    ty: IrType::Int(IntType::U16),
                    val: 0,
                }],
                term: Terminator::Return(Some(11)),
            },
        ],
        12,
    ));

    // pub fn cold_caller_a(x: u8) and cold_caller_b(x: u8): outside any loop, stay outlined!
    for (fid, name) in [(2u32, "cold_caller_a"), (3u32, "cold_caller_b")] {
        prog.functions.push(make_test_fn(
            fid,
            name,
            true,
            1,
            vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            }],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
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
    }

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed);
    // hot_loop should have zero Calls left and CSE all 3 IndexAddrs into 1!
    let hot_calls: usize = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::Call { .. }))
        .count();
    assert_eq!(hot_calls, 0, "hot_loop calls to helper must inline");
    let hot_index_addrs: usize = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::IndexAddr { .. }))
        .count();
    assert_eq!(
        hot_index_addrs, 1,
        "repeated IndexAddr in hot_loop + inlined helper must CSE to 1"
    );
    // cold callers keep their calls, so helper remains defined.
    for cold_idx in [2usize, 3usize] {
        assert!(
            prog.functions[cold_idx]
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, IrInst::Call { func: 0, .. })),
            "cold caller {cold_idx} should keep call to multi-caller medium helper"
        );
    }
    assert!(!prog.functions[0].blocks.is_empty());
    verify::verify_program(&prog).expect("MIR must verify");
}

#[test]
fn respects_inlining_invariants_in_hot_loops() {
    let mut prog = IrProgram::default();

    // 0: pub fn pub_leaf(x: u8) -> u8 { x +% 1 }
    let pub_leaf = make_test_fn(
        0,
        "pub_leaf",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Int(IntType::U8),
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: IrType::Int(IntType::U8),
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    prog.functions.push(pub_leaf);

    // 1: #[reentrant] fn reent_leaf()
    let mut reent_leaf = make_test_fn(
        1,
        "reent_leaf",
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
    reent_leaf.is_reentrant = true;
    prog.functions.push(reent_leaf);

    // 2: #[requires(di)] fn di_leaf()
    let mut di_leaf = make_test_fn(
        2,
        "di_leaf",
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
    di_leaf.requires_di = true;
    prog.functions.push(di_leaf);

    // 3: #[overlay(M::S)] fn ovl_leaf()
    let mut ovl_leaf = make_test_fn(
        3,
        "ovl_leaf",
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
    ovl_leaf.owner_state = Some((0, 0));
    prog.functions.push(ovl_leaf);

    // 4, 5: mutually recursive small functions ping <-> pong (must not infinitely expand)
    let ping = make_test_fn(
        4,
        "ping",
        false,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: None,
                func: 5,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        0,
    );
    let pong = make_test_fn(
        5,
        "pong",
        false,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: None,
                func: 4,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        0,
    );
    prog.functions.push(ping);
    prog.functions.push(pong);

    // 6: pub fn driver() with loop calling all of 0..=4
    prog.functions.push(make_test_fn(
        6,
        "driver",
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
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: IrType::Int(IntType::U8),
                        val: 1,
                    },
                    IrInst::Call {
                        dst: Some(1),
                        func: 0,
                        args: vec![0],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 1,
                        args: vec![],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 2,
                        args: vec![],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 3,
                        args: vec![],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 4,
                        args: vec![],
                        site_id: None,
                    },
                    IrInst::ConstBool { dst: 2, val: true },
                ],
                term: Terminator::Branch {
                    cond: 2,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ],
        3,
    ));

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(
        !changed,
        "protected functions and cycles must not be inlined"
    );
    for fid in 0..=5 {
        assert!(!prog.functions[fid].blocks.is_empty());
    }
    verify::verify_program(&prog).expect("MIR must verify");
}

#[test]
fn main_event_loop_does_not_mark_cold_callees_loop_hot() {
    let mut prog = IrProgram::default();
    // Function 0: cold helper called from main's infinite outer event loop.
    let cold_fn = make_test_fn(
        0,
        "ui_screen",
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
    prog.functions.push(cold_fn);

    // Function 1: inner compute helper called from an inner loop inside main.
    let inner_fn = make_test_fn(
        1,
        "inner_compute",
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
    prog.functions.push(inner_fn);

    // Function 2: main() with outer infinite loop { call ui_screen; inner bounded loop { call inner_compute } }.
    let main_fn = make_test_fn(
        2,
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
                insts: vec![IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                }],
                term: Terminator::Goto(2),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::Call {
                        dst: None,
                        func: 1,
                        args: vec![],
                        site_id: None,
                    },
                    IrInst::ConstBool { dst: 0, val: true },
                ],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 2,
                    else_bb: 1,
                },
            },
        ],
        1,
    );
    prog.functions.push(main_fn);

    let info = compute_loop_hot_info(&prog);
    assert!(
        !info.loop_hot_fns[0],
        "cold callee called from main's infinite outer loop must NOT be loop_hot"
    );
    assert!(
        info.loop_hot_fns[1],
        "inner bounded compute loop callee inside main must STILL be loop_hot"
    );
}

#[test]
fn bounded_main_loop_with_external_call_is_not_an_event_loop() {
    for header_tested in [false, true] {
        let branch = Terminator::Branch {
            cond: 0,
            then_bb: 2,
            else_bb: 3,
        };
        let f = make_test_fn(
            0,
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
                    insts: vec![],
                    term: if header_tested {
                        branch.clone()
                    } else {
                        Terminator::Goto(2)
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::ExternCall {
                        dst: None,
                        extern_fn: 0,
                        args: vec![],
                    }],
                    term: if header_tested {
                        Terminator::Goto(1)
                    } else {
                        Terminator::Branch {
                            cond: 0,
                            then_bb: 1,
                            else_bb: 3,
                        }
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            1,
        );
        let cfg = Cfg::build(&f);
        let loops = cfg.natural_loops();
        assert_eq!(loops.len(), 1);
        assert!(
            !is_main_event_loop(&f, &cfg, loops, &loops[0]),
            "an external call must not exempt a header/latch-tested computation loop"
        );
    }
}

#[test]
fn main_event_loop_continue_edges_share_one_region() {
    let f = make_test_fn(
        0,
        "main",
        true,
        0,
        vec![],
        IrType::Unit,
        vec![
            BasicBlock {
                id: 0,
                insts: vec![IrInst::ConstBool { dst: 0, val: true }],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Goto(1),
            },
        ],
        1,
    );
    let cfg = Cfg::build(&f);
    let loops = cfg.natural_loops();
    assert_eq!(loops.len(), 2);
    for lp in loops {
        assert!(
            is_main_event_loop(&f, &cfg, loops, lp),
            "continue/back edges share one closed event-loop body"
        );
    }
}

#[test]
fn inlines_multi_caller_phi_helper_in_loop_and_verifies() {
    let mut prog = IrProgram::default();

    // 0: fn clamp_hi(x: u8) -> u8 {
    //   if x > 10 { return 10 +% 1; } else { return x +% 1; }
    //   (expressed with Phi referencing callee_entry bb0 directly and bb1)
    // }
    // Size > MAX_TINY_LEAF_INSTS (6) and <= MAX_HOT_HELPER_INSTS (40).
    prog.functions.push(make_test_fn(
        0,
        "clamp_hi",
        false,
        1,
        vec![LocalSlot {
            id: 0,
            name: "x".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Int(IntType::U8),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Gt,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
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
                    ty: IrType::Int(IntType::U8),
                    val: 10,
                }],
                term: Terminator::Goto(2),
            },
            BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::Phi {
                        dst: 4,
                        ty: IrType::Int(IntType::U8),
                        incoming: vec![(0, 0), (1, 3)],
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: IrType::Int(IntType::U8),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 4,
                        rhs: 5,
                        site_id: 1,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::BitXor,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 6,
                        rhs: 5,
                        site_id: 2,
                    },
                ],
                term: Terminator::Return(Some(7)),
            },
        ],
        8,
    ));

    // 1: pub fn hot_loop(n: u8) -> u8 with SSA loop Phi and two calls to clamp_hi(iv)
    prog.functions.push(make_test_fn(
        1,
        "hot_loop",
        true,
        1,
        vec![LocalSlot {
            id: 0,
            name: "n".into(),
            ty: IrType::Int(IntType::U8),
            mutable: false,
        }],
        IrType::Int(IntType::U8),
        vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: IrType::Int(IntType::U8),
                        val: 0,
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![
                    IrInst::Phi {
                        dst: 2,
                        ty: IrType::Int(IntType::U8),
                        incoming: vec![(0, 0), (2, 7)],
                    },
                    IrInst::Phi {
                        dst: 3,
                        ty: IrType::Int(IntType::U8),
                        incoming: vec![(0, 0), (2, 8)],
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Lt,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 2,
                        rhs: 1,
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
                    IrInst::Call {
                        dst: Some(5),
                        func: 0,
                        args: vec![2],
                        site_id: None,
                    },
                    IrInst::ConstInt {
                        dst: 6,
                        ty: IrType::Int(IntType::U8),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 2,
                        rhs: 6,
                        site_id: 1,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::U8),
                        lhs: 3,
                        rhs: 5,
                        site_id: 2,
                    },
                ],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(Some(3)),
            },
        ],
        9,
    ));

    // 2, 3: cold callers outside loops keep clamp_hi multi-caller
    for (fid, name) in [(2u32, "cold_a"), (3u32, "cold_b")] {
        prog.functions.push(make_test_fn(
            fid,
            name,
            true,
            1,
            vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            }],
            IrType::Int(IntType::U8),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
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
        ));
    }

    // First test direct inline_one_call_site before destruct_ssa to verify raw Phi remapping
    let mut direct_prog = prog.clone();
    let callee_snap = direct_prog.functions[0].clone();
    inline_one_call_site(
        &mut direct_prog.functions[1],
        &callee_snap,
        2,
        0,
        &mut direct_prog.local_ranges,
        None,
    );
    verify::verify_program(&direct_prog).expect(
        "MIR with both caller and callee Phis must verify immediately after inline_one_call_site",
    );

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed, "Phi-bearing hot helper must be inlined");
    let hot_calls: usize = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::Call { .. }))
        .count();
    assert_eq!(
        hot_calls, 0,
        "hot_loop call to Phi-bearing helper must inline"
    );
    for cold_idx in [2usize, 3usize] {
        assert!(
            prog.functions[cold_idx]
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, IrInst::Call { func: 0, .. })),
            "cold caller {cold_idx} should keep call to multi-caller helper"
        );
    }
    verify::verify_program(&prog).expect("MIR must verify after Phi inlining");
}

#[test]
fn selective_hot_caller_inlines_nine_site_helper_and_large_hot_callees_without_deleting_callee() {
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

    let make_indexed_fn = |id: u32, name: &str, extra_insts: usize| {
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
            volatile: false,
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

    // 0: sync_ball_px (~25 insts, > MAX_TINY_LEAF_INSTS, <= MAX_HOT_HELPER_INSTS):
    // 9 total call sites (4 hot + 5 cold) would exceed MAX_HOT_HELPER_TOTAL_DUP_INSTS if cold sites counted.
    prog.functions.push(make_indexed_fn(0, "sync_ball_px", 12));
    // 1: guard_right_divider (~47 insts, > 40, <= MAX_HOT_HELPER_INSTS): 2 hot call sites.
    prog.functions
        .push(make_indexed_fn(1, "guard_right_divider", 20));
    // 2: clamp_ball_speed (~127 insts, > 96, <= MAX_HOT_SINGLE_CALLER_INSTS): 1 hot call site.
    prog.functions
        .push(make_indexed_fn(2, "clamp_ball_speed", 60));

    // 3: step_ball_substep (~210+ insts): calls guard_right_divider, clamp_ball_speed, sync_ball_px x2.
    let mut step_insts = vec![IrInst::LoadLocal {
        dst: 0,
        slot: 0,
        ty: u8t.clone(),
    }];
    let mut step_v = 1u32;
    for _ in 0..105 {
        let c1 = step_v;
        let c2 = step_v + 1;
        step_v += 2;
        step_insts.push(IrInst::ConstInt {
            dst: c1,
            ty: u16t.clone(),
            val: 1,
        });
        step_insts.push(IrInst::BinOp {
            dst: c2,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: u16t.clone(),
            lhs: c1,
            rhs: c1,
            site_id: 0,
        });
        // Keep side effect via StoreLocal? Use AddrGlobal + StorePtr so DCE doesn't remove pre-pass.
        step_insts.push(IrInst::AddrGlobal {
            dst: step_v,
            global: 0,
        });
        step_insts.push(IrInst::StorePtr {
            addr: step_v,
            val: c2,
            ty: u16t.clone(),
            volatile: true,
        });
        step_v += 1;
    }
    step_insts.push(IrInst::Call {
        dst: None,
        func: 1,
        args: vec![0],
        site_id: None,
    });
    step_insts.push(IrInst::Call {
        dst: None,
        func: 2,
        args: vec![0],
        site_id: None,
    });
    step_insts.push(IrInst::Call {
        dst: None,
        func: 0,
        args: vec![0],
        site_id: None,
    });
    step_insts.push(IrInst::Call {
        dst: None,
        func: 0,
        args: vec![0],
        site_id: None,
    });
    prog.functions.push(make_test_fn(
        3,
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

    // 4: collide_walls: calls guard_right_divider + sync_ball_px.
    prog.functions.push(make_test_fn(
        4,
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

    // 5: collide_flipper_one: calls sync_ball_px.
    prog.functions.push(make_test_fn(
        5,
        "collide_flipper_one",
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
                    func: 0,
                    args: vec![0],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        1,
    ));

    // 6: pub fn physics_step_frame(): loop calling step_ball_substep, collide_walls, collide_flipper_one.
    prog.functions.push(make_test_fn(
        6,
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
                        func: 3,
                        args: vec![4],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 4,
                        args: vec![4],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: None,
                        func: 5,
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

    // 7: pub fn physics_init_game(): cold caller calling sync_ball_px 3 times outside loops.
    // 8: pub fn physics_spawn_ball(): cold caller calling sync_ball_px 2 times outside loops.
    for (fid, name, n_calls) in [
        (7u32, "physics_init_game", 3usize),
        (8u32, "physics_spawn_ball", 2usize),
    ] {
        let mut insts = vec![IrInst::ConstInt {
            dst: 0,
            ty: u8t.clone(),
            val: 0,
        }];
        for _ in 0..n_calls {
            insts.push(IrInst::Call {
                dst: None,
                func: 0,
                args: vec![0],
                site_id: None,
            });
        }
        prog.functions.push(make_test_fn(
            fid,
            name,
            true,
            0,
            vec![],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(None),
            }],
            1,
        ));
    }

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed);
    verify::verify_program(&prog).expect("MIR must verify after selective hot inlining");

    let count_calls_to = |fn_idx: usize, target: u32| -> usize {
        prog.functions[fn_idx]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::Call { func, .. } if *func == target))
            .count()
    };

    // Hot callers must inline sync_ball_px, guard_right_divider, and clamp_ball_speed.
    for hot_idx in [3usize, 4usize, 5usize] {
        for helper_id in [0u32, 1u32, 2u32] {
            assert_eq!(
                count_calls_to(hot_idx, helper_id),
                0,
                "hot fn {} must inline helper {helper_id}",
                prog.functions[hot_idx].name
            );
        }
    }
    // Cold callers keep their out-of-line calls to sync_ball_px, and sync_ball_px remains defined.
    assert_eq!(
        count_calls_to(7, 0),
        3,
        "cold physics_init_game keeps 3 calls"
    );
    assert_eq!(
        count_calls_to(8, 0),
        2,
        "cold physics_spawn_ball keeps 2 calls"
    );
    assert!(
        !prog.functions[0].blocks.is_empty(),
        "sync_ball_px must remain in program.functions while cold callers exist"
    );
    assert!(
        prog.functions[1].blocks.is_empty() && prog.functions[2].blocks.is_empty(),
        "guard_right_divider and clamp_ball_speed have no remaining callers and must be eliminated"
    );
}

#[test]
fn issue550_inlines_multi_arg_forwarding_wrapper_across_all_sites_in_size_mode() {
    let u8t = IrType::Int(IntType::U8);
    // 0: private 5-arg forwarding wrapper calling extern `_update_reticle_slot`
    let mut wrap_insts = Vec::new();
    let mut wrap_locals = Vec::new();
    let mut args = Vec::new();
    for i in 0..5u32 {
        wrap_locals.push(LocalSlot {
            id: i,
            name: format!("p{i}"),
            ty: u8t.clone(),
            mutable: false,
        });
        wrap_insts.push(IrInst::LoadLocal {
            dst: i,
            slot: i,
            ty: u8t.clone(),
        });
        args.push(i);
    }
    wrap_insts.push(IrInst::ExternCall {
        dst: None,
        extern_fn: 0,
        args,
    });
    let wrapper = make_test_fn(
        0,
        "s1_reticle",
        false,
        5,
        wrap_locals,
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: wrap_insts,
            term: Terminator::Return(None),
        }],
        5,
    );

    // 1: pub caller under OptGoal::Size invoking `s1_reticle` 6 times
    let mut caller_insts = Vec::new();
    let mut nv = 0u32;
    for site in 0..6u8 {
        let mut cargs = Vec::new();
        for a in 0..5u8 {
            caller_insts.push(IrInst::ConstInt {
                dst: nv,
                val: (site + a) as i64,
                ty: u8t.clone(),
            });
            cargs.push(nv);
            nv += 1;
        }
        caller_insts.push(IrInst::Call {
            dst: None,
            func: 0,
            args: cargs,
            site_id: None,
        });
    }
    let caller = make_test_fn(
        1,
        "render_reticles",
        true,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: caller_insts,
            term: Terminator::Return(None),
        }],
        nv,
    );

    let mut prog = IrProgram {
        opt_goal: OptGoal::Size,
        externs: vec![crate::IrExternFn {
            name: "_update_reticle_slot".into(),
            params: vec![
                ("slot".into(), u8t.clone(), "a".into()),
                ("tidx".into(), u8t.clone(), "c".into()),
                ("active".into(), u8t.clone(), "b".into()),
                ("c_hi".into(), u8t.clone(), "d".into()),
                ("c_lo".into(), u8t.clone(), "e".into()),
            ],
            ret: None,
            clobbers: None,
            requires_di: false,
            requires_banks: vec![],
            fixed_addr: None,
            no_callback: true,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        }],
        functions: vec![wrapper, caller],
        ..Default::default()
    };

    let changed = inline_functions(&mut prog, &OptConfig::default());
    assert!(changed);
    verify::verify_program(&prog).expect("MIR must verify");

    let remaining_wrapper_calls = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::Call { func: 0, .. }))
        .count();
    let extern_calls = prog.functions[1]
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, IrInst::ExternCall { extern_fn: 0, .. }))
        .count();
    assert_eq!(
        remaining_wrapper_calls, 0,
        "all 6 calls to 5-arg forwarding wrapper must be inlined"
    );
    assert_eq!(
        extern_calls, 6,
        "all 6 sites must forward directly to extern"
    );
    assert!(
        prog.functions[0].blocks.is_empty(),
        "dead private wrapper must be eliminated"
    );
}

#[test]
fn issue553_memset_helper_not_inlined_as_tiny_leaf_under_size_or_cross_overlay() {
    let u8t = IrType::Int(IntType::U8);
    let arr_ty = IrType::Array {
        elem: Box::new(u8t.clone()),
        len: 44,
    };

    // fn hud_fill_blank() { G_HUD = [b' '; 44]; }
    let helper = make_test_fn(
        0,
        "hud_fill_blank",
        false,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 0x20,
                },
                IrInst::MemSet {
                    dst_addr: 0,
                    val: 1,
                    len: 44,
                },
            ],
            term: Terminator::Return(None),
        }],
        2,
    );

    // Caller 1: Resident under OptGoal::Size calling hud_fill_blank twice.
    let res_caller = make_test_fn(
        1,
        "res_caller",
        true,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        0,
    );

    // Caller 2: Overlay caller (even under OptGoal::Speed) calling resident hud_fill_blank.
    let mut ovl_caller = make_test_fn(
        2,
        "ovl_caller",
        true,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: None,
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(None),
        }],
        0,
    );
    ovl_caller.overlay_state = Some(("Stage".into(), "S1".into()));

    let mut fn_opt_goals = HashMap::new();
    fn_opt_goals.insert(1, OptGoal::Size);
    fn_opt_goals.insert(2, OptGoal::Speed);

    let mut prog = IrProgram {
        opt_goal: OptGoal::Size,
        fn_opt_goals,
        globals: vec![crate::IrGlobal {
            name: "G_HUD".into(),
            ty: arr_ty,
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
        }],
        functions: vec![helper, res_caller, ovl_caller],
        ..Default::default()
    };

    let changed = inline_functions(&mut prog, &OptConfig::z80());
    assert!(
        !changed,
        "MemSet helper must not be inlined as is_tiny_leaf into Size or Overlay callers"
    );
    assert!(
        !prog.functions[0].blocks.is_empty(),
        "hud_fill_blank must remain out-of-line"
    );
    for caller_idx in [1, 2] {
        let calls = prog.functions[caller_idx]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::Call { func: 0, .. }))
            .count();
        assert!(
            calls >= 1,
            "caller {} must retain call to hud_fill_blank",
            prog.functions[caller_idx].name
        );
    }
}

#[test]
fn issue553_custom_target_cost_model_controls_tiny_leaf_inlining() {
    struct ZeroCostModel;
    impl crate::TargetCostModel for ZeroCostModel {
        fn inst_bytes(
            &self,
            _callee: &IrFunction,
            _inst: &IrInst,
            _const_ints: &HashMap<ValueId, i64>,
        ) -> usize {
            1
        }
    }

    let u8t = IrType::Int(IntType::U8);
    let arr_ty = IrType::Array {
        elem: Box::new(u8t.clone()),
        len: 44,
    };
    let helper = make_test_fn(
        0,
        "fill",
        false,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::AddrGlobal { dst: 0, global: 0 },
                IrInst::ConstInt {
                    dst: 1,
                    ty: u8t.clone(),
                    val: 0x20,
                },
                IrInst::MemSet {
                    dst_addr: 0,
                    val: 1,
                    len: 44,
                },
            ],
            term: Terminator::Return(None),
        }],
        2,
    );
    let caller = make_test_fn(
        1,
        "caller",
        true,
        0,
        vec![],
        IrType::Unit,
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                },
            ],
            term: Terminator::Return(None),
        }],
        0,
    );

    let mut prog = IrProgram {
        opt_goal: OptGoal::Size,
        globals: vec![crate::IrGlobal {
            name: "G".into(),
            ty: arr_ty,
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
        }],
        functions: vec![helper, caller],
        ..Default::default()
    };

    // With a custom cost model reporting 1 byte per instruction (3 bytes total <= 7),
    // the inliner honors the backend hook and inlines both call sites.
    let changed = inline_functions_with_cost_model(&mut prog, &OptConfig::z80(), &ZeroCostModel);
    assert!(changed);
    assert!(prog.functions[0].blocks.is_empty());
}

#[test]
fn issue692_overlay_small_leaf_inlining_governed_by_cost_model() {
    let i32t = IrType::Int(IntType::I32);
    let build_prog = |goal: OptGoal| {
        // 0: Resident `pub fn sat16(x: i32) -> i32` with `asm!` (1 inst, ~6 B on ARM).
        let mut sat16 = make_test_fn(
            0,
            "sat16",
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
                        template: "ssat {out}, #16, {x}".into(),
                        inputs: vec![("x".into(), 0, i32t.clone())],
                        outputs: vec![],
                        dst: Some(("out".into(), 1, i32t.clone())),
                        clobbers: None,
                    })),
                ],
                term: Terminator::Return(Some(1)),
            }],
            2,
        );
        sat16.is_hot = true;

        // 1: Overlay function `synth` calling `sat16` inside a hot loop.
        let mut synth = make_test_fn(
            1,
            "synth",
            true,
            1,
            vec![LocalSlot {
                id: 0,
                name: "n".into(),
                ty: i32t.clone(),
                mutable: true,
            }],
            i32t.clone(),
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
                            ty: i32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            val: 0,
                            ty: i32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Ne,
                            ty: i32t.clone(),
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
                            ty: i32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Sub,
                            ty: i32t.clone(),
                            lhs: 3,
                            rhs: 4,
                            mode: ArithMode::Wrapping,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 5,
                            ty: i32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 6,
                        slot: 0,
                        ty: i32t.clone(),
                    }],
                    term: Terminator::Return(Some(6)),
                },
            ],
            7,
        );
        synth.overlay_state = Some(("FcMode".into(), "Synth".into()));

        IrProgram {
            opt_goal: goal,
            functions: vec![sat16, synth],
            ..Default::default()
        }
    };

    // 1. 32-bit ARM (`OptGoal::Speed`): TargetCostModel allows small leaf inlining into overlay.
    let mut arm_prog = build_prog(OptGoal::Speed);
    let arm_cfg = OptConfig::arm();
    let changed = inline_functions(&mut arm_prog, &arm_cfg);
    assert!(changed, "ARM Speed overlay must inline pub hot asm! leaf");
    assert!(
        !arm_prog.functions[1]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, IrInst::Call { .. })),
        "ARM Speed overlay must have no remaining call to sat16"
    );
    verify::verify_program(&arm_prog).expect("ARM MIR must verify");

    // 2. 8-bit Z80 (`OptGoal::Speed`): tight overlay budget keeps Resident hot leaf out-of-line.
    let mut z80_prog = build_prog(OptGoal::Speed);
    let changed = inline_functions(&mut z80_prog, &OptConfig::z80());
    assert!(
        !changed,
        "Z80 Speed overlay must keep Resident pub hot asm! leaf out-of-line"
    );
}

#[test]
fn issue948_inlines_requires_bank_di_callee_when_caller_satisfies_requirements() {
    let u8t = IrType::Int(IntType::U8);
    // 0: #[inline] #[requires(bank(VramB | VramR | VramG), di)] fn sp_getb() -> u8
    let mut sp_getb = make_test_fn(
        0,
        "sp_getb",
        false,
        0,
        vec![],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::ConstInt {
                dst: 0,
                val: 42,
                ty: u8t.clone(),
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    sp_getb.inline_hint = InlineHint::Always;
    sp_getb.requires_banks = vec!["VramB | VramR | VramG".into()];
    sp_getb.requires_di = true;

    // 1: pub #[hot] #[requires(bank(VramB | VramR | VramG), di)] fn sp_apply_plane() -> u8
    let mut sp_apply_plane = make_test_fn(
        1,
        "sp_apply_plane",
        true,
        0,
        vec![],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );
    sp_apply_plane.is_hot = true;
    sp_apply_plane.requires_banks = vec!["VramB | VramR | VramG".into()];
    sp_apply_plane.requires_di = true;

    // 2: pub fn scoped_caller() -> u8 { with bank(VramB) [di] { sp_getb() } }
    let scoped_caller = make_test_fn(
        2,
        "scoped_caller",
        true,
        0,
        vec![],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![
                IrInst::BankEnter {
                    group: "vram".into(),
                    banks: vec!["VramB".into()],
                    needs_di: true,
                },
                IrInst::Call {
                    dst: Some(0),
                    func: 0,
                    args: vec![],
                    site_id: None,
                },
                IrInst::BankExit {
                    group: "vram".into(),
                    restore_banks: vec!["Main".into()],
                    restore_ei: true,
                },
            ],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );

    // 3: pub fn incompatible_caller() -> u8 (no bank/di -> must NOT inline sp_getb)
    let incompatible_caller = make_test_fn(
        3,
        "incompatible_caller",
        true,
        0,
        vec![],
        u8t.clone(),
        vec![BasicBlock {
            id: 0,
            insts: vec![IrInst::Call {
                dst: Some(0),
                func: 0,
                args: vec![],
                site_id: None,
            }],
            term: Terminator::Return(Some(0)),
        }],
        1,
    );

    let mut prog = IrProgram {
        opt_goal: OptGoal::Speed,
        functions: vec![sp_getb, sp_apply_plane, scoped_caller, incompatible_caller],
        ..Default::default()
    };
    let changed = inline_functions(&mut prog, &OptConfig::z80());
    assert!(changed, "compatible bank/di call sites should be inlined");
    let has_call = |fid: usize| {
        prog.functions[fid]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, IrInst::Call { func: 0, .. }))
    };
    assert!(
        !has_call(1),
        "sp_apply_plane with matching #[requires(bank(...), di)] must inline sp_getb"
    );
    assert!(
        !has_call(2),
        "scoped_caller inside BankEnter(VramB, needs_di) must inline sp_getb"
    );
    assert!(
        has_call(3),
        "incompatible_caller without bank/di must NOT inline sp_getb"
    );
    verify::verify_program(&prog).expect("MIR must verify after #948 inlining");
}
