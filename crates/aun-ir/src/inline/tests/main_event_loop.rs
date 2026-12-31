//! The main event loop does not make its callees loop-hot.

use super::*;

#[test]
fn main_event_loop_ignores_unreachable_switch_default_exit() {
    let u8t = IrType::Int(IntType::U8);

    let make_program = |default_term: Terminator| {
        let helper = make_test_fn(
            0,
            "handle_cmd",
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
        // main:
        // bb0 -> Goto(bb1)
        // bb1 (header): cond = ConstInt(1); Branch { cond, then_bb: bb2, else_bb: bb3 }
        // bb2: Call(helper); Goto(bb1)
        // bb3: Branch { cond, then_bb: bb4, else_bb: bb5 }
        // bb4: Call(helper); Goto(bb1)
        // bb5: default_term (Unreachable or Return)
        let main_fn = make_test_fn(
            1,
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
                    insts: vec![IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 1,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![],
                        site_id: None,
                    }],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 4,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::Call {
                        dst: None,
                        func: 0,
                        args: vec![],
                        site_id: None,
                    }],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: default_term,
                },
            ],
            1,
        );
        IrProgram {
            functions: vec![helper, main_fn],
            ..Default::default()
        }
    };

    // Exhaustive enum match: default is Terminator::Unreachable -> still an event loop.
    let prog_unreach = make_program(Terminator::Unreachable);
    let info_unreach = compute_loop_hot_info(&prog_unreach);
    assert!(
        info_unreach.loop_bbs[1].is_empty(),
        "main event loop with Switch default -> Unreachable must not be treated as a hot computation loop"
    );
    assert!(
        !info_unreach.loop_hot_fns[0],
        "callees of main event loop with Switch default -> Unreachable must not be marked hot"
    );

    // Real exit: default is Terminator::Return(None) -> computation loop, marks callee hot.
    let prog_ret = make_program(Terminator::Return(None));
    let info_ret = compute_loop_hot_info(&prog_ret);
    assert!(
        info_ret.loop_hot_fns[0],
        "loop with a real Return exit and no ExternCall/StateDispatch must still mark callees hot"
    );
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
