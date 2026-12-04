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
                    },
                    IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![4],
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
                    },
                    IrInst::Call {
                        dst: None,
                        func: 1,
                        args: vec![],
                    },
                    IrInst::Call {
                        dst: None,
                        func: 2,
                        args: vec![],
                    },
                    IrInst::Call {
                        dst: None,
                        func: 3,
                        args: vec![],
                    },
                    IrInst::Call {
                        dst: None,
                        func: 4,
                        args: vec![],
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
    inline_one_call_site(&mut direct_prog.functions[1], &callee_snap, 2, 0);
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
    });
    step_insts.push(IrInst::Call {
        dst: None,
        func: 2,
        args: vec![0],
    });
    step_insts.push(IrInst::Call {
        dst: None,
        func: 0,
        args: vec![0],
    });
    step_insts.push(IrInst::Call {
        dst: None,
        func: 0,
        args: vec![0],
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
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![0],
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
                    },
                    IrInst::Call {
                        dst: None,
                        func: 4,
                        args: vec![4],
                    },
                    IrInst::Call {
                        dst: None,
                        func: 5,
                        args: vec![4],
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
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                },
                IrInst::Call {
                    dst: None,
                    func: 3,
                    args: vec![0],
                },
                IrInst::Call {
                    dst: None,
                    func: 2,
                    args: vec![0],
                },
                IrInst::Call {
                    dst: None,
                    func: 1,
                    args: vec![0],
                },
                IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![0],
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
                    },
                    IrInst::Call {
                        dst: None,
                        func: 6,
                        args: vec![4],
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
                        },
                        IrInst::Call {
                            dst: Some(6),
                            func: 1,
                            args: vec![5],
                        },
                        IrInst::Call {
                            dst: Some(7),
                            func: 2,
                            args: vec![6],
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
    });
    prog.functions[6].blocks[3].insts.insert(
        0,
        IrInst::Call {
            dst: Some(12),
            func: 7,
            args: vec![0],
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
        },
        IrInst::Call {
            dst: Some(6),
            func: 4,
            args: vec![5],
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
                    },
                    IrInst::Call {
                        dst: Some(8),
                        func: 0,
                        args: vec![6, 5],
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
                },
                IrInst::Call {
                    dst: Some(2),
                    func: 0,
                    args: vec![1],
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
