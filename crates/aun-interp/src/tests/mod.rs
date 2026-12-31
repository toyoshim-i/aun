pub use super::*;

#[test]
fn e2e_fixed_point_saturating_wrapping_and_borrows() {
    let src = r#"
        struct Ball {
            x: q8_8,
            vx: q8_8,
        }

        fn step_ball(b: &mut Ball) {
            b.x = b.x + b.vx;
        }

        #[test]
        fn test_physics_and_ops() {
            let mut b: Ball = Ball { x: 10.5q8_8, vx: 1.5q8_8 };
            step_ball(&mut b);
            assert!(b.x.int() == 12i16);

            // Saturating vs wrapping u8
            let a: u8 = 250u8;
            assert!((a +| 20u8) == 255u8);
            assert!((a +% 10u8) == 4u8);

            // Loop + array + port I/O
            let mut arr: [u8; 4] = [0u8; 4];
            for i in 0u8..4u8 {
                arr[i] = i * 2u8;
            }
            assert!(arr[3] == 6u8);
            io_out(0xFE, arr[3]);
        }

        #[test]
        #[should_panic(Overflow)]
        fn test_checked_overflow_traps() {
            let x: u8 = 250u8;
            let _y: u8 = x + 10u8;
        }

        #[test]
        #[should_panic(Bounds)]
        fn test_array_bounds_traps() {
            let arr: [u8; 2] = [1u8, 2u8];
            let i: u8 = 2u8;
            let _v: u8 = arr[i];
        }
    "#;

    let program = aun_front::compile_str(0, src).expect("compile should succeed");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 3);
    for (name, outcome) in &outcomes {
        assert_eq!(outcome, &TestOutcome::Passed, "test `{name}` failed");
    }
    assert_eq!(interp.port_out_log, vec![(0xFE, 6)]);
    assert_translation_valid(src);
}

#[test]
fn e2e_phase2_state_machine_and_pool() {
    let src = r#"
        struct Input { plunger: u8 }

        machine Ball {
            x: q8_8,

            state Inactive;
            state InShooter { power: u8 };
            state InPlay { vx: q8_8, timer: u16 };
            state MagnetHeld { hold: u8 };

            transitions {
                Inactive   -> InShooter;
                InShooter  -> InPlay | Inactive;
                InPlay     -> MagnetHeld | Inactive;
                MagnetHeld -> InPlay | Inactive;
            }

            on InShooter {
                fn on_enter(&mut self) {
                    self.x = 1.0q8_8;
                }
                fn step(&mut self, inp: &Input) {
                    if inp.plunger == 0u8 && self.power > 0u8 {
                        transit InPlay {
                            vx: 2.5q8_8,
                            timer: 120u16,
                        };
                    }
                }
            }

            on InPlay {
                fn step(&mut self, inp: &Input) {
                    self.x = self.x + self.vx;
                }
            }
        }

        // TODO(#103): restore `#[layout(soa)] #[align(256)]` once SoA pools are implemented.
        #[align(256)]
        static mut BALLS: Pool<Ball, 4>;

        #[test]
        fn test_ball_lifecycle_and_pool() {
            let h: Handle<Ball> = BALLS.alloc(Ball::new());
            let b: &mut Ball = BALLS.get_mut(h);
            assert!(is_state!(b, Ball::Inactive));

            b.transit(InShooter { power: 5u8 });
            assert!(is_state!(b, Ball::InShooter));
            assert!(b.x.int() == 1i16);

            let inp: Input = Input { plunger: 0u8 };
            b.step(&inp);
            assert!(is_state!(b, Ball::InPlay));

            b.step(&inp);
            assert!(b.x.int() == 3i16);

            BALLS.free(h);
        }

        #[test]
        #[should_panic(InvalidTransition)]
        fn test_dynamic_illegal_transition_traps() {
            let mut b: Ball = Ball::new();
            b.transit(MagnetHeld { hold: 10u8 });
        }

        #[test]
        #[should_panic(InvalidHandle)]
        fn test_pool_use_after_free_traps() {
            let h: Handle<Ball> = BALLS.alloc(Ball::new());
            BALLS.free(h);
            let _dead: &Ball = BALLS.get(h);
        }
    "#;

    let program = aun_front::compile_str(0, src).expect("Phase 2 compile should succeed");
    // Verify Uchiguri RAM overlay: InPlay (4B) and MagnetHeld (1B) share payload!
    let mdef = &program.machines[0];
    assert_eq!(
        mdef.total_size,
        2 /* x */ + 2 /* tag */ + 4 /* max(0,1,4,1) */
    );

    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 3);
    for (name, outcome) in &outcomes {
        assert_eq!(outcome, &TestOutcome::Passed, "test `{name}` failed");
    }
    assert_eq!(
        interp.transition_log,
        vec!["Ball: Inactive -> InShooter", "Ball: InShooter -> InPlay",]
    );
    assert_translation_valid(src);
}

fn assert_translation_valid(src: &str) {
    let prog_raw = aun_front::compile_str(0, src).expect("compile should succeed");
    aun_ir::verify::verify_program(&prog_raw).expect("raw MIR must verify");

    let mut interp_raw = Interpreter::new();
    let outcomes_raw = interp_raw.run_tests(&prog_raw);

    // 1. After mem2reg (SSA with Phi nodes)
    let mut prog_ssa = prog_raw.clone();
    for f in &mut prog_ssa.functions {
        aun_ir::ssa::mem2reg(f);
    }
    aun_ir::verify::verify_program(&prog_ssa).expect("SSA MIR after mem2reg must verify");
    let mut interp_ssa = Interpreter::new();
    let outcomes_ssa = interp_ssa.run_tests(&prog_ssa);
    assert_eq!(outcomes_ssa, outcomes_raw, "mem2reg changed test outcomes");
    assert_eq!(
        interp_ssa.port_out_log, interp_raw.port_out_log,
        "mem2reg changed port_out_log"
    );

    // 2. After destruct_ssa (Phi elimination)
    let mut prog_destruct = prog_ssa.clone();
    for f in &mut prog_destruct.functions {
        aun_ir::ssa::destruct_ssa(f);
    }
    aun_ir::verify::verify_program(&prog_destruct).expect("MIR after destruct_ssa must verify");
    for f in &prog_destruct.functions {
        assert!(
            !f.blocks
                .iter()
                .any(|b| b.insts.iter().any(|i| matches!(i, IrInst::Phi { .. }))),
            "fn `{}` still contains Phi after destruct_ssa",
            f.name
        );
    }
    let mut interp_destruct = Interpreter::new();
    let outcomes_destruct = interp_destruct.run_tests(&prog_destruct);
    assert_eq!(
        outcomes_destruct, outcomes_raw,
        "destruct_ssa changed test outcomes"
    );
    assert_eq!(
        interp_destruct.port_out_log, interp_raw.port_out_log,
        "destruct_ssa changed port_out_log"
    );

    // 3. After existing Layer 2 MIR optimizer
    let mut prog_opt = prog_raw.clone();
    let opt_cfg = aun_ir::opt::OptConfig {
        keep_test_roots: true,
        ..aun_ir::opt::OptConfig::for_target(prog_opt.target.as_ref())
    };
    aun_ir::opt::optimize_program_with_config(&mut prog_opt, &opt_cfg);
    aun_ir::verify::verify_program(&prog_opt).expect("MIR after optimize_program must verify");
    let mut interp_opt = Interpreter::new();
    let outcomes_opt = interp_opt.run_tests(&prog_opt);
    assert_eq!(
        outcomes_opt, outcomes_raw,
        "optimize_program changed test outcomes"
    );
    assert_eq!(
        interp_opt.port_out_log, interp_raw.port_out_log,
        "optimize_program changed port_out_log"
    );

    // 4. After SSA + SCCP + GVN + LICM + OSR + DCE (both with Phi and after destruct_ssa)
    let mut prog_ssa_opt = prog_ssa.clone();
    for f in &mut prog_ssa_opt.functions {
        for _ in 0..4 {
            let mut changed = false;
            changed |= aun_ir::sccp::sccp(f);
            changed |= aun_ir::gvn::gvn(f);
            changed |= aun_ir::licm::licm(f);
            changed |= aun_ir::osr::osr(f);
            changed |= aun_ir::opt::dce(f);
            if !changed {
                break;
            }
        }
    }
    aun_ir::verify::verify_program(&prog_ssa_opt)
        .expect("MIR after SSA+SCCP+GVN+LICM+OSR must verify");
    let mut interp_sg = Interpreter::new();
    let outcomes_sg = interp_sg.run_tests(&prog_ssa_opt);
    assert_eq!(
        outcomes_sg, outcomes_raw,
        "SCCP+GVN+LICM+OSR changed test outcomes"
    );
    assert_eq!(
        interp_sg.port_out_log, interp_raw.port_out_log,
        "SCCP+GVN+LICM+OSR changed port_out_log"
    );

    let mut prog_sg_destruct = prog_ssa_opt;
    for f in &mut prog_sg_destruct.functions {
        aun_ir::ssa::destruct_ssa(f);
    }
    aun_ir::verify::verify_program(&prog_sg_destruct)
        .expect("MIR after SSA opts + destruct_ssa must verify");
    for f in &prog_sg_destruct.functions {
        assert!(
            !f.blocks
                .iter()
                .any(|b| b.insts.iter().any(|i| matches!(i, IrInst::Phi { .. }))),
            "fn `{}` still contains Phi after destruct_ssa",
            f.name
        );
    }
    let mut interp_sgd = Interpreter::new();
    let outcomes_sgd = interp_sgd.run_tests(&prog_sg_destruct);
    assert_eq!(
        outcomes_sgd, outcomes_raw,
        "SCCP+GVN+LICM+OSR+destruct_ssa changed test outcomes"
    );
    assert_eq!(
        interp_sgd.port_out_log, interp_raw.port_out_log,
        "SCCP+GVN+LICM+OSR+destruct_ssa changed port_out_log"
    );

    // 5. Combined `optimize_function_ssa` + `optimize_function`
    let mut prog_full_ssa = prog_raw.clone();
    for f in &mut prog_full_ssa.functions {
        aun_ir::opt::optimize_function_ssa(f);
        aun_ir::opt::optimize_function(f);
    }
    aun_ir::verify::verify_program(&prog_full_ssa)
        .expect("MIR after optimize_function_ssa + optimize_function must verify");
    let mut interp_full_ssa = Interpreter::new();
    let outcomes_full_ssa = interp_full_ssa.run_tests(&prog_full_ssa);
    assert_eq!(
        outcomes_full_ssa, outcomes_raw,
        "optimize_function_ssa changed test outcomes"
    );
    assert_eq!(
        interp_full_ssa.port_out_log, interp_raw.port_out_log,
        "optimize_function_ssa changed port_out_log"
    );
}

#[test]
fn formal_exhaustive_8bit_sccp_gvn_osr_equivalence() {
    use aun_ir::sccp::{ConstVal, eval_binop as sccp_eval_binop};

    let interp = Interpreter::new();
    let modes = [
        ArithMode::Wrapping,
        ArithMode::Saturating,
        ArithMode::Checked,
    ];
    let full_ops = [
        IrBinOp::Add,
        IrBinOp::Sub,
        IrBinOp::Mul,
        IrBinOp::BitAnd,
        IrBinOp::BitOr,
        IrBinOp::BitXor,
        IrBinOp::Eq,
        IrBinOp::Ne,
        IrBinOp::Lt,
        IrBinOp::Le,
        IrBinOp::Gt,
        IrBinOp::Ge,
    ];

    // 1. Exhaustive 8-bit equivalence of SCCP constant evaluation vs Interpreter semantics.
    for it in [IntType::U8, IntType::I8] {
        let ty = IrType::Int(it);
        let range = it.min_i64()..=it.max_i64();
        for &mode in &modes {
            for a in range.clone() {
                for b in range.clone() {
                    let cv_a = ConstVal::Int(it, a);
                    let cv_b = ConstVal::Int(it, b);
                    for &op in &full_ops {
                        let expected = interp.eval_binop(op, mode, &ty, a, b, 0);
                        let actual = sccp_eval_binop(op, mode, &ty, cv_a, cv_b);
                        match (expected, actual) {
                            (Ok(ev), Some(ConstVal::Int(rt, av))) => {
                                assert_eq!(rt, it);
                                assert_eq!(av, ev, "mismatch {it} {mode:?} {op:?}({a},{b})");
                            }
                            (Ok(ev), Some(ConstVal::Bool(ab))) => {
                                assert_eq!(
                                    if ab { 1 } else { 0 },
                                    ev,
                                    "cmp mismatch {it} {op:?}({a},{b})"
                                );
                            }
                            (Err(_), None) => {}
                            (e, act) => panic!(
                                "trap/fold divergence on {it} {mode:?} {op:?}({a},{b}): interp={e:?}, sccp={act:?}"
                            ),
                        }
                    }
                    if b != 0 {
                        for &op in &[IrBinOp::Div, IrBinOp::Rem] {
                            let expected = interp.eval_binop(op, mode, &ty, a, b, 0);
                            let actual = sccp_eval_binop(op, mode, &ty, cv_a, cv_b);
                            match (expected, actual) {
                                (Ok(ev), Some(ConstVal::Int(rt, av))) => {
                                    assert_eq!(rt, it);
                                    assert_eq!(av, ev);
                                }
                                (Err(_), None) => {}
                                (e, act) => panic!(
                                    "div/rem divergence on {it} {mode:?} {op:?}({a},{b}): interp={e:?}, sccp={act:?}"
                                ),
                            }
                        }
                    }
                }
                for sh in 0..8i64 {
                    let cv_a = ConstVal::Int(it, a);
                    let cv_s = ConstVal::Int(it, sh);
                    for &op in &[IrBinOp::Shl, IrBinOp::Shr] {
                        let ev = interp.eval_binop(op, mode, &ty, a, sh, 0).unwrap();
                        let Some(ConstVal::Int(rt, av)) =
                            sccp_eval_binop(op, mode, &ty, cv_a, cv_s)
                        else {
                            panic!("expected const fold for valid 8-bit shift {op:?}({a}, {sh})");
                        };
                        assert_eq!(rt, it);
                        assert_eq!(av, ev);
                    }
                }
            }
        }

        // 2. Exhaustive 8-bit algebraic identities used by GVN.
        for x in it.min_i64()..=it.max_i64() {
            for &mode in &[
                ArithMode::Wrapping,
                ArithMode::Saturating,
                ArithMode::Checked,
            ] {
                assert_eq!(
                    interp.eval_binop(IrBinOp::Add, mode, &ty, x, 0, 0).unwrap(),
                    x
                );
                assert_eq!(
                    interp.eval_binop(IrBinOp::Sub, mode, &ty, x, 0, 0).unwrap(),
                    x
                );
                assert_eq!(
                    interp.eval_binop(IrBinOp::Mul, mode, &ty, x, 1, 0).unwrap(),
                    x
                );
                assert_eq!(
                    interp.eval_binop(IrBinOp::Mul, mode, &ty, x, 0, 0).unwrap(),
                    0
                );
                assert_eq!(
                    interp.eval_binop(IrBinOp::Sub, mode, &ty, x, x, 0).unwrap(),
                    0
                );
            }
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::BitAnd, ArithMode::Wrapping, &ty, x, 0, 0)
                    .unwrap(),
                0
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::BitAnd, ArithMode::Wrapping, &ty, x, x, 0)
                    .unwrap(),
                x
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::BitOr, ArithMode::Wrapping, &ty, x, 0, 0)
                    .unwrap(),
                x
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::BitOr, ArithMode::Wrapping, &ty, x, x, 0)
                    .unwrap(),
                x
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::BitXor, ArithMode::Wrapping, &ty, x, 0, 0)
                    .unwrap(),
                x
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::BitXor, ArithMode::Wrapping, &ty, x, x, 0)
                    .unwrap(),
                0
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::Shl, ArithMode::Wrapping, &ty, x, 0, 0)
                    .unwrap(),
                x
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::Shr, ArithMode::Wrapping, &ty, x, 0, 0)
                    .unwrap(),
                x
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::Eq, ArithMode::Checked, &ty, x, x, 0)
                    .unwrap(),
                1
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::Ne, ArithMode::Checked, &ty, x, x, 0)
                    .unwrap(),
                0
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::Lt, ArithMode::Checked, &ty, x, x, 0)
                    .unwrap(),
                0
            );
            assert_eq!(
                interp
                    .eval_binop(IrBinOp::Le, ArithMode::Checked, &ty, x, x, 0)
                    .unwrap(),
                1
            );
        }
    }

    // 3. OSR induction-variable ring homomorphism for all 8-bit init values.
    let steps: [u8; 5] = [1, 2, 3, 255, 253];
    let factors: [u8; 7] = [2, 3, 5, 6, 7, 16, 51];
    for init in 0u8..=255 {
        for &step in &steps {
            for &k in &factors {
                let mut iv = init;
                let mut sr = init.wrapping_mul(k);
                let sr_step = step.wrapping_mul(k);
                for _iter in 0..=16 {
                    assert_eq!(sr, iv.wrapping_mul(k));
                    assert_eq!(sr as i8, (iv as i8).wrapping_mul(k as i8));
                    iv = iv.wrapping_add(step);
                    sr = sr.wrapping_add(sr_step);
                }
            }
        }
    }
}

#[test]
fn translation_validation_ssa_and_opt() {
    let src = r#"
        fn mix_params(a: u8, b: u8, c: bool) -> u8 {
            let mut res: u8 = a +% b;
            if c {
                res = res +% 10u8;
            }
            if a == 0u8 {
                return res;
            }
            res +% a
        }

        #[test]
        fn test_loop_swap_and_critical_edge() {
            let mut a: u8 = 1u8;
            let mut b: u8 = 2u8;
            let mut i: u8 = 0u8;
            while i < 5u8 {
                let t: u8 = a;
                a = b;
                b = t +% 1u8;
                if (i & 1u8) == 0u8 {
                    a = a +% 3u8;
                }
                i = i +% 1u8;
            }
            io_out(0x10, a);
            io_out(0x11, b);
            io_out(0x12, mix_params(4u8, 5u8, true));
            io_out(0x13, mix_params(0u8, 7u8, false));

            // Escaped mutable borrow alongside promotable local
            let mut escaped: u8 = 10u8;
            let mut acc: u8 = 0u8;
            let p: &mut u8 = &mut escaped;
            *p = *p +% 5u8;
            acc = acc +% *p;
            io_out(0x14, acc);

            // Loop-invariant arithmetic and induction-variable Mul/Shl strength reduction
            let base_k: u8 = mix_params(2u8, 3u8, false);
            let mut sum: u8 = 0u8;
            let mut j: u8 = 0u8;
            while j < 6u8 {
                let inv: u8 = base_k +% 7u8;
                let scaled: u8 = j *% 3u8;
                let shifted: u8 = j << 2u8;
                sum = sum +% inv +% scaled +% shifted;
                j = j +% 1u8;
            }
            io_out(0x15, sum);
        }
    "#;
    assert_translation_valid(src);
}

#[test]
fn mem_write_and_fixed_addr_static_interp() {
    let src = r#"
        struct State {
            x: u8,
            y: u16,
        }

        static mut G_STATE: State @ 0xEC00;

        #[test]
        fn test_mmio_and_fixed_static() {
            G_STATE.x = 42u8;
            G_STATE.y = 0x1234u16;
            assert!(unsafe { mem_read_u8(0xEC00) } == 42u8);
            assert!(unsafe { mem_read_u16(0xEC01) } == 0x1234u16);

            unsafe { mem_write_u8(0xF3C8, 0x5Au8) };
            unsafe { mem_write_u16(0xF3CA, 0xBEEFu16) };
            assert!(unsafe { mem_read_u8(0xF3C8) } == 0x5Au8);
            assert!(unsafe { mem_read_u16(0xF3CA) } == 0xBEEFu16);
        }
    "#;
    let program = aun_front::compile_str(0, src).expect("compile should succeed");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);
}

#[test]
fn if_else_struct_value_copy_interp() {
    let src = r#"
        struct Pair {
            a: i16,
            b: i16,
        }

        struct State {
            left: Pair,
            right: Pair,
        }

        static mut G: State @ 0xEC00;

        fn pick_pair(flag: bool) -> i16 {
            let p: Pair = if flag { G.right } else { G.left };
            p.a +% p.b
        }

        #[test]
        fn test_if_struct_copy() {
            G.left.a = 10i16;
            G.left.b = 20i16;
            G.right.a = 30i16;
            G.right.b = 40i16;

            let p0: Pair = if false { G.right } else { G.left };
            assert!(p0.a == 10i16 && p0.b == 20i16);

            let p1 = if true { G.right } else { G.left };
            assert!(p1.a == 30i16 && p1.b == 40i16);

            let lit: Pair = if false {
                Pair { a: 1i16, b: 2i16 }
            } else {
                Pair { a: 5i16, b: 6i16 }
            };
            assert!(lit.a == 5i16 && lit.b == 6i16);
            assert!(pick_pair(false) == 30i16);
            assert!(pick_pair(true) == 70i16);
        }
    "#;
    let program = aun_front::compile_str(0, src).expect("compile should succeed");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);
}

#[test]
fn mem_fill_and_symbolic_slice_interp() {
    let src = r#"
        struct Pair { a: u8, b: u8 }

        fn sum_slice(s: &[u8]) -> u16 {
            let mut acc: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < s.len() {
                acc = acc +% (s[i] as u16);
                i = i +% 1u16;
            }
            acc
        }

        #[test]
        fn test_memfill_and_slice() {
            let arr16: [u16; 6] = [0x1234u16; 6];
            assert!(arr16[0] == 0x1234u16 && arr16[5] == 0x1234u16);

            let pairs: [Pair; 4] = [Pair { a: 7u8, b: 9u8 }; 4];
            assert!(pairs[0].a == 7u8 && pairs[3].a == 7u8);
            assert!(pairs[0].b == 9u8 && pairs[3].b == 9u8);

            let buf: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
            assert!(sum_slice(&buf) == 104u16);
        }
    "#;
    let program = aun_front::compile_str(0, src).expect("compile should succeed");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);

    let mut opt_program = program.clone();
    let opt_cfg = aun_ir::opt::OptConfig {
        keep_test_roots: true,
        ..aun_ir::opt::OptConfig::for_target(opt_program.target.as_ref())
    };
    aun_ir::opt::optimize_program_with_config(&mut opt_program, &opt_cfg);
    let mut opt_interp = Interpreter::new();
    let opt_outcomes = opt_interp.run_tests(&opt_program);
    assert_eq!(opt_outcomes.len(), 1);
    assert_eq!(opt_outcomes[0].1, TestOutcome::Passed);
}

#[test]
fn nested_hsm_lca_hooks_and_inherited_fields_interp() {
    let src = r#"
        machine App {
            score: u16,

            state Title { cursor: u8 };

            state InGame {
                lives: u8,
                state Stage1 { wave: u8 };
                state Stage2 { boss_hp: u8 };
                initial Stage1;
            };

            transitions {
                Title          -> InGame::Stage1;
                InGame::Stage1 -> InGame::Stage2;
                InGame         -> Title;
            }

            on Title {
                fn on_enter(&mut self) { io_out(0x10u8, 1u8); }
                fn on_exit(&mut self)  { io_out(0x11u8, 1u8); }
                fn step(&mut self) {
                    transit InGame::Stage1 { lives: 3u8, wave: 7u8 };
                }
            }

            on InGame {
                fn on_enter(&mut self) { io_out(0x20u8, 1u8); }
                fn on_exit(&mut self)  { io_out(0x21u8, 1u8); }
                fn ping(&mut self) {
                    self.score = self.score +% (self.lives as u16);
                    io_out(0x30u8, self.lives);
                }
            }

            on InGame::Stage1 {
                fn on_enter(&mut self) { io_out(0x22u8, self.wave); }
                fn on_exit(&mut self)  { io_out(0x23u8, self.wave); }
                fn step(&mut self) {
                    self.lives = self.lives -| 1u8;
                    transit InGame::Stage2 { boss_hp: 50u8 };
                }
            }

            on InGame::Stage2 {
                fn on_enter(&mut self) { io_out(0x24u8, self.boss_hp); }
                fn on_exit(&mut self)  { io_out(0x25u8, self.boss_hp); }
                fn step(&mut self) {
                    self.score = self.score +% (self.boss_hp as u16);
                    transit Title { cursor: 0u8 };
                }
            }
        }

        #[test]
        fn test_hsm_lca() {
            let mut app: App = App::new();
            assert!(is_state!(app, App::Title));
            assert!(!is_state!(app, App::InGame));

            app.step(); // Title -> InGame::Stage1
            assert!(is_state!(app, App::InGame));
            assert!(is_state!(app, App::InGame::Stage1));

            app.ping(); // Inherited from on InGame: score += 3, out(0x30, 3)

            app.step(); // InGame::Stage1 -> InGame::Stage2 (lives becomes 2, kept!)
            assert!(is_state!(app, App::InGame));
            assert!(is_state!(app, App::InGame::Stage2));

            app.ping(); // Inherited from on InGame: score += 2, out(0x30, 2)

            app.step(); // InGame::Stage2 -> Title (bottom-up Stage2::on_exit -> InGame::on_exit -> Title::on_enter)
            assert!(is_state!(app, App::Title));
            assert!(app.score == 55u16);
        }
    "#;
    let program = aun_front::compile_str(0, src).expect("HSM interp compile");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);
    assert_eq!(
        interp.port_out_log,
        vec![
            (0x10, 1),  // App::new() -> initial Title on_enter
            (0x11, 1),  // Title on_exit
            (0x20, 1),  // InGame on_enter (parent)
            (0x22, 7),  // Stage1 on_enter (child)
            (0x30, 3),  // ping(): lives = 3
            (0x23, 7),  // Stage1 on_exit (LCA = InGame, so InGame NOT exited)
            (0x24, 50), // Stage2 on_enter (InGame NOT re-entered)
            (0x30, 2),  // ping(): lives = 2 preserved!
            (0x25, 50), // Stage2 on_exit (bottom-up child)
            (0x21, 1),  // InGame on_exit (bottom-up parent)
            (0x10, 1),  // Title on_enter
        ]
    );
    assert_translation_valid(src);
}

#[test]
fn resolves_mock_attrs_pub_impls_shared_extern_globals_and_strict_externs() {
    let src = r#"
        extern "asm" {
            fn _alpha(x: u8 in a) -> u8 in a;
            fn _beta(x: u8 in a) -> u8 in a;
            fn _gamma(x: u8 in a) -> u8 in a;
            fn _unmocked(x: u8 in a) -> u8 in a;
            static mut _g_acc: u8;
        }

        // Priority 1: #[mock("_alpha")] overrides both `pub fn _alpha` and `pub fn alpha`.
        #[cfg(test)]
        #[mock("_alpha")]
        fn override_alpha(x: u8) -> u8 {
            _g_acc = _g_acc +% x;
            x +% 100u8
        }

        #[cfg(test)]
        pub fn _alpha(x: u8) -> u8 { x +% 1u8 }

        // Priority 2: exact `_beta` beats `pub fn beta`.
        #[cfg(test)]
        pub fn _beta(x: u8) -> u8 { x +% 20u8 }

        #[cfg(test)]
        pub fn beta(x: u8) -> u8 { x +% 2u8 }

        // Priority 3: `pub fn gamma` matches `_gamma` via strip_prefix('_').
        #[cfg(test)]
        pub fn gamma(x: u8) -> u8 { x +% 30u8 }

        #[cfg(test)]
        static mut _g_acc: u8 = 5u8;

        #[test]
        fn test_extern_resolution() {
            assert!(_alpha(3u8) == 103u8);
            assert!(_g_acc == 8u8);
            assert!(_beta(3u8) == 23u8);
            assert!(_gamma(3u8) == 33u8);
            assert!(_unmocked(9u8) == 0u8);
        }
    "#;

    // Production compile strips #[cfg(test)], leaving only test_extern_resolution + externs.
    let prod = aun_front::compile_str(0, src).expect("prod compile");
    assert_eq!(prod.functions.len(), 1);
    let mut prod_interp = Interpreter::new();
    prod_interp.strict_externs = true;
    let prod_res = prod_interp.run_tests(&prod);
    assert!(matches!(
        &prod_res[0].1,
        TestOutcome::Failed(msg) if msg.contains("unmocked extern `_alpha`")
    ));

    // Test compile retains mocks; default non-strict falls back to 0 for `_unmocked`.
    let test_prog = aun_front::compile_str_for_test(0, src).expect("test compile");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&test_prog);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);

    // strict_externs traps on `_unmocked`.
    let mut strict_interp = Interpreter::new();
    strict_interp.strict_externs = true;
    let strict_outcomes = strict_interp.run_tests(&test_prog);
    assert!(matches!(
        &strict_outcomes[0].1,
        TestOutcome::Failed(msg) if msg.contains("unmocked extern `_unmocked`")
    ));
}

#[test]
fn multi_file_extern_globals_and_functions_share_host_memory() {
    let tmp = std::env::temp_dir().join(format!("aun_interp_multifile_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    std::fs::write(
        tmp.join("stage1.aun"),
        r#"
            extern "asm" {
                static mut _g_score: u16;
                fn _add_score(delta: u16 in hl) -> u16 in hl;
                fn _scale(v: u8 in a) -> u8 in a;
            }

            pub fn tick(bonus: u8) -> u16 {
                let scaled: u16 = (_scale(bonus) as u16);
                _add_score(scaled)
            }
        "#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("physics.aun"),
        r#"
            pub static mut _g_score: u16 = 100u16;

            pub fn scale(v: u8) -> u8 {
                v *% 3u8
            }
        "#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("harness.aun"),
        r#"
            #[cfg(test)]
            #[mock("_add_score")]
            fn mock_add_score(delta: u16) -> u16 {
                physics::_g_score = physics::_g_score +% delta;
                physics::_g_score
            }

            #[cfg(test)]
            #[test]
            fn test_shared_extern_state() {
                let s1: u16 = stage1::tick(4u8);
                assert!(s1 == 112u16);
                assert!(physics::_g_score == 112u16);
                physics::_g_score = 200u16;
                let s2: u16 = stage1::tick(5u8);
                assert!(s2 == 215u16);
            }
        "#,
    )
    .unwrap();

    let p1 = tmp.join("stage1.aun");
    let p2 = tmp.join("physics.aun");
    let p3 = tmp.join("harness.aun");
    let (_, prog) = aun_front::compile_files_for_test(&[p1.as_path(), p2.as_path(), p3.as_path()])
        .expect("multi-file test compile");

    let mut interp = Interpreter::new();
    interp.strict_externs = true;
    let outcomes = interp.run_tests(&prog);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn spsc_queue_wrap_around_and_critical_interp() {
    let src = r#"
        struct Event {
            kind: u8,
            arg: u16,
        }

        #[owned_by(Vrtc)]
        static mut ISR_VAL: u16 = 10u16;

        static mut BYTE_Q: Queue<u8, 4>;
        static mut EV_Q: Queue<Event, 4>;

        #[interrupt(Vrtc)]
        fn vrtc_isr() {
            ISR_VAL = ISR_VAL +% 5u16;
        }

        #[test]
        fn test_queue_and_critical() {
            let got_isr: u16 = critical {
                ISR_VAL = ISR_VAL +% 2u16;
                ISR_VAL
            };
            assert!(got_isr == 12u16);

            // u8 Queue<u8, 4>: usable capacity = N - 1 = 3
            assert!(BYTE_Q.is_empty());
            assert!(BYTE_Q.len() == 0u8);
            assert!(BYTE_Q.push(11u8));
            assert!(BYTE_Q.push(22u8));
            assert!(BYTE_Q.push(33u8));
            assert!(!BYTE_Q.push(44u8)); // full!
            assert!(!BYTE_Q.is_empty());
            assert!(BYTE_Q.len() == 3u8);

            let mut b: u8 = 0u8;
            assert!(BYTE_Q.pop(&mut b) && b == 11u8);
            assert!(BYTE_Q.len() == 2u8);
            // Wrap around tail & head
            assert!(BYTE_Q.push(44u8));
            assert!(BYTE_Q.len() == 3u8);
            assert!(BYTE_Q.pop(&mut b) && b == 22u8);
            assert!(BYTE_Q.pop(&mut b) && b == 33u8);
            assert!(BYTE_Q.pop(&mut b) && b == 44u8);
            assert!(!BYTE_Q.pop(&mut b));
            assert!(BYTE_Q.is_empty());
            assert!(BYTE_Q.len() == 0u8);

            // struct Event Queue<Event, 4> wrap-around FIFO
            assert!(EV_Q.is_empty());
            assert!(EV_Q.push(Event { kind: 1u8, arg: 0x1001u16 }));
            assert!(EV_Q.push(Event { kind: 2u8, arg: 0x2002u16 }));
            assert!(EV_Q.push(Event { kind: 3u8, arg: 0x3003u16 }));
            assert!(!EV_Q.push(Event { kind: 4u8, arg: 0x4004u16 }));
            assert!(EV_Q.len() == 3u8);

            let mut ev: Event = Event { kind: 0u8, arg: 0u16 };
            assert!(EV_Q.pop(&mut ev) && ev.kind == 1u8 && ev.arg == 0x1001u16);
            assert!(EV_Q.pop(&mut ev) && ev.kind == 2u8 && ev.arg == 0x2002u16);
            assert!(EV_Q.push(Event { kind: 4u8, arg: 0x4004u16 }));
            assert!(EV_Q.push(Event { kind: 5u8, arg: 0x5005u16 }));
            assert!(EV_Q.len() == 3u8);
            assert!(EV_Q.pop(&mut ev) && ev.kind == 3u8 && ev.arg == 0x3003u16);
            assert!(EV_Q.pop(&mut ev) && ev.kind == 4u8 && ev.arg == 0x4004u16);
            assert!(EV_Q.pop(&mut ev) && ev.kind == 5u8 && ev.arg == 0x5005u16);
            assert!(!EV_Q.pop(&mut ev));
            assert!(EV_Q.is_empty());
        }
    "#;
    let program = aun_front::compile_str(0, src).expect("queue interp compile");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);

    let mut opt_program = program.clone();
    let opt_cfg = aun_ir::opt::OptConfig {
        keep_test_roots: true,
        ..aun_ir::opt::OptConfig::for_target(opt_program.target.as_ref())
    };
    aun_ir::opt::optimize_program_with_config(&mut opt_program, &opt_cfg);
    let mut opt_interp = Interpreter::new();
    let opt_outcomes = opt_interp.run_tests(&opt_program);
    assert_eq!(opt_outcomes.len(), 1);
    assert_eq!(opt_outcomes[0].1, TestOutcome::Passed);

    assert_translation_valid(src);
}

#[test]
fn aggregate_by_value_returns_work_for_structs_arrays_and_machines() {
    let src = r#"
        struct S1 { a: u8 }
        struct S2 { a: u8, b: u8 }
        struct S3 { a: u8, b: u16 }
        struct S4 { a: u16, b: u16 }
        struct DiskOp {
            drv: u8,
            flags: u8,
            lba: u16,
            count: u16,
        }

        machine Loader {
            count: u8,
            state Idle;
            state Ready {
                bias: u16,
            };
            initial Idle;
            transitions {
                Idle -> Ready;
            }

            fn snap(&self) -> S3 {
                S3 { a: self.count, b: 0x0102u16 }
            }

            on Idle {
                fn next_op(&mut self, lba: u16) -> DiskOp {
                    self.count = self.count +% 1u8;
                    DiskOp { drv: 0u8, flags: self.count, lba: lba, count: 3u16 }
                }
            }
            on Ready {
                fn next_op(&mut self, lba: u16) -> DiskOp {
                    self.count = self.count +% 2u8;
                    DiskOp { drv: 1u8, flags: self.count, lba: lba +% self.bias, count: 5u16 }
                }
            }
        }

        fn make_s1(v: u8) -> S1 { S1 { a: v } }
        fn make_s2(a: u8, b: u8) -> S2 { S2 { a: a, b: b } }
        fn make_s3(a: u8, b: u16) -> S3 { S3 { a: a, b: b } }
        fn make_s4(a: u16, b: u16) -> S4 { S4 { a: a, b: b } }

        fn make_op(drv: u8, lba: u16) -> DiskOp {
            if drv == 0u8 {
                return DiskOp { drv: 0u8, flags: 0x11u8, lba: lba, count: 1u16 };
            }
            DiskOp { drv: drv, flags: 0x22u8, lba: lba +% 10u16, count: 4u16 }
        }

        fn make_op_cond(flag: bool) -> DiskOp {
            if flag {
                make_op(0u8, 100u16)
            } else {
                make_op(2u8, 200u16)
            }
        }

        fn chain_op(drv: u8, lba: u16) -> DiskOp {
            return make_op(drv, lba);
        }

        fn make_arr3(x: u8) -> [u8; 3] {
            [x, x +% 1u8, x +% 2u8]
        }

        fn make_arr5(x: u8) -> [u8; 5] {
            [x, x +% 1u8, x +% 2u8, x +% 3u8, x +% 4u8]
        }

        fn make_arr16(x: u16) -> [u16; 3] {
            [x, x +% 10u16, x +% 20u16]
        }

        fn sum_op(op: &DiskOp) -> u16 {
            (op.drv as u16) +% (op.flags as u16) +% op.lba +% op.count
        }

        #[test]
        fn test_issue47_aggregate_returns() {
            let s1: S1 = make_s1(0x5Au8);
            assert!(s1.a == 0x5Au8);

            let s2: S2 = make_s2(0x12u8, 0x34u8);
            assert!(s2.a == 0x12u8 && s2.b == 0x34u8);

            let s3: S3 = make_s3(0x77u8, 0xCAFEu16);
            assert!(s3.a == 0x77u8 && s3.b == 0xCAFEu16);

            let s4: S4 = make_s4(0x1122u16, 0x3344u16);
            assert!(s4.a == 0x1122u16 && s4.b == 0x3344u16);

            let op0: DiskOp = make_op(0u8, 0x1234u16);
            assert!(op0.drv == 0u8 && op0.flags == 0x11u8 && op0.lba == 0x1234u16 && op0.count == 1u16);

            let op1: DiskOp = chain_op(3u8, 0x0100u16);
            assert!(op1.drv == 3u8 && op1.flags == 0x22u8 && op1.lba == 0x010Au16 && op1.count == 4u16);

            let opc: DiskOp = make_op_cond(false);
            assert!(opc.drv == 2u8 && opc.lba == 210u16 && opc.count == 4u16);

            // Rvalue field access and indexing
            assert!(make_op(1u8, 50u16).lba == 60u16);
            assert!(make_arr3(10u8)[2] == 12u8);

            let a5: [u8; 5] = make_arr5(20u8);
            assert!(a5[0] == 20u8 && a5[4] == 24u8);

            let a16: [u16; 3] = make_arr16(300u16);
            assert!(a16[0] == 300u16 && a16[1] == 310u16 && a16[2] == 320u16);

            // Element assignment from struct-returning call + passing local ref
            let mut ops: [DiskOp; 2] = [make_op(0u8, 1u16), make_op(0u8, 2u16)];
            ops[1] = chain_op(4u8, 1000u16);
            assert!(sum_op(&ops[0]) == (0u16 + 0x11u16 + 1u16 + 1u16));
            assert!(ops[1].drv == 4u8 && ops[1].lba == 1010u16 && ops[1].count == 4u16);

            // Machine shared & state-dispatched aggregate returns
            let mut ldr: Loader = Loader::new();
            let m0: DiskOp = ldr.next_op(0x2000u16);
            assert!(m0.drv == 0u8 && m0.flags == 1u8 && m0.lba == 0x2000u16 && m0.count == 3u16);
            let sn: S3 = ldr.snap();
            assert!(sn.a == 1u8 && sn.b == 0x0102u16);
            ldr.transit(Ready { bias: 0x0040u16 });
            let m1: DiskOp = ldr.next_op(0x2000u16);
            assert!(m1.drv == 1u8 && m1.flags == 3u8 && m1.lba == 0x2040u16 && m1.count == 5u16);
        }
    "#;

    let program = aun_front::compile_str(0, src).expect("aggregate returns compile");
    aun_ir::verify::verify_program(&program).expect("IR verify before opt");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);

    let mut opt_program = program.clone();
    let opt_cfg = aun_ir::opt::OptConfig {
        keep_test_roots: true,
        ..aun_ir::opt::OptConfig::for_target(opt_program.target.as_ref())
    };
    aun_ir::opt::optimize_program_with_config(&mut opt_program, &opt_cfg);
    aun_ir::verify::verify_program(&opt_program).expect("IR verify after opt");
    let mut opt_interp = Interpreter::new();
    let opt_outcomes = opt_interp.run_tests(&opt_program);
    assert_eq!(opt_outcomes.len(), 1);
    assert_eq!(opt_outcomes[0].1, TestOutcome::Passed);

    assert_translation_valid(src);
}

#[test]
fn issue56_zero_on_enter_zeroes_state_buffer_before_on_enter() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam @ 0x0100..0xEBFF;
            space HighMainRam @ 0xED00..0xF0FF;
        }
        struct Stage2State {
            boss_hp: u8,
            timer: u16,
        }
        static mut OBSERVED_BEFORE_INIT: u16 = 0xFFFFu16;
        machine Game {
            initial S1;
            state S1 {
                dummy: u8,
            }
            state S2 {
                #[zero_on_enter]
                #[space(HighMainRam)]
                static mut S2_BUF: Stage2State;
            }
            transitions {
                S1 -> S2;
                S2 -> S1;
            }
            on S2 {
                fn on_enter(&mut self) {
                    OBSERVED_BEFORE_INIT = (S2_BUF.boss_hp as u16) +% S2_BUF.timer;
                    S2_BUF.boss_hp = 55u8;
                    S2_BUF.timer = 1000u16;
                }
                fn read_sum(&mut self) -> u16 {
                    (S2_BUF.boss_hp as u16) +% S2_BUF.timer
                }
            }
        }

        #[test]
        fn test_zero_on_enter() {
            let mut g: Game = Game::new();
            g.transit(S2 {});
            assert!(OBSERVED_BEFORE_INIT == 0u16);
            assert!(g.read_sum() == 1055u16);
            g.transit(S1 { dummy: 1u8 });
            OBSERVED_BEFORE_INIT = 0x9999u16;
            g.transit(S2 {});
            assert!(OBSERVED_BEFORE_INIT == 0u16);
            assert!(g.read_sum() == 1055u16);
        }
    "#;
    let program = aun_front::compile_str(0, src).expect("compile");
    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].1, TestOutcome::Passed);
}

#[cfg(test)]
mod match_regression_tests {
    #[test]
    fn issue77_match_values_single_evaluation_scopes_and_machine_views() {
        let src = r#"
        enum E: u8 { A = 0, B = 1 }
        static mut COUNT: u8;
        fn next() -> E { COUNT = COUNT +% 1u8; E::B }
        struct Pair { a: u8, b: u16 }
        #[strict_transitions]
        machine M {
            state Idle { x: u8 }; state Active { y: u8 };
            transitions { Idle -> Active; Active -> Idle; }
        }
        fn step(m: &mut M) {
            match m {
                Idle(s) => transit Active { y: s.x +% 1u8 },
                Active(s) => s.transit(Idle { x: s.y +% 1u8 }),
            }
        }
        #[test] fn values() {
            COUNT = 0u8;
            let n: u16 = match next() { E::A => 10u16, E::B => 20u16 };
            assert!(n == 20u16); assert!(COUNT == 1u8);
            let p: Pair = match true {
                true => Pair { a: 7u8, b: 258u16 },
                false => Pair { a: 0u8, b: 0u16 },
            };
            assert!(p.a == 7u8); assert!(p.b == 258u16);
            let n: u8 = match 255u8 { 0u8 => 1u8, _ => match 3u8 { 3u8 => 9u8, _ => 0u8 } };
            assert!(n == 9u8);
            let n: u8 = match (-127i8 -% 1i8) { -128i8 => 8u8, _ => 0u8 };
            assert!(n == 8u8);
        }
        #[test] #[should_panic(InvalidEnum)] fn invalid_discriminant() {
            let e: E = 255u8 as E;
            let _v: u8 = match e { E::A => 0u8, E::B => 1u8 };
        }
        mod nested {
            pub machine Tree {
                state Group { p: u8, state A; state B; }
            }
        }
        #[test] fn parent_view() {
            let tree = nested::Tree::new();
            let v: u8 = match tree { nested::Tree::Group(s) => s.p };
            assert!(v == 0u8);
        }
        #[test] fn machine_views() {
            let mut m = M::new();
            step(&mut m); assert!(is_state!(m, M::Active));
            let y: u8 = match m { Active(s) => s.y, _ => 0u8 };
            assert!(y == 1u8);
            step(&mut m); assert!(is_state!(m, M::Idle));
            let x: u8 = match m { Idle(s) => s.x, _ => 0u8 };
            assert!(x == 2u8);
        }
    "#;
        let p = aun_front::compile_str(0, src).expect("front");
        for optimize in [false, true] {
            let mut p = p.clone();
            if optimize {
                aun_ir::opt::optimize_program(&mut p);
            }
            aun_ir::verify::verify_program(&p).expect("MIR");
            let outcomes = super::Interpreter::new().run_tests(&p);
            assert_eq!(outcomes.len(), 4);
            for (_, outcome) in outcomes {
                assert!(matches!(outcome, super::TestOutcome::Passed), "{outcome:?}");
            }
        }
    }
}

#[cfg(test)]
mod ref_field_regression_tests {
    #[test]
    fn field_access_through_a_returned_reference() {
        let src = r#"
        struct E { v: u8, w: u16 }
        static mut P: Pool<E, 2>;
        #[test] fn direct() {
            let a = P.alloc(E { v: 11u8, w: 500u16 });
            assert!(P.get(a).v == 11u8);
            assert!(P.get(a).w == 500u16);
            P.get_mut(a).w = 600u16;
            let r = P.get(a);
            assert!(r.w == 600u16);
            assert!(r.v == 11u8);
        }
    "#;
        let p = aun_front::compile_str(0, src).expect("front");
        for (name, result) in super::Interpreter::new().run_tests(&p) {
            assert!(
                matches!(result, super::TestOutcome::Passed),
                "{name}: {result:?}"
            );
        }
    }
}

#[cfg(test)]
mod pool_allocation_regression_tests {
    #[test]
    fn issue90_pool_none_and_alloc_or_panic_in_checked_and_unchecked_modes() {
        let src = r#"
        struct E { v: u8 }
        static mut P: Pool<E, 2>;
        static EMPTY: Handle<E> = Handle::NONE;
        #[test] fn allocate() {
            assert!(EMPTY == Handle::NONE);
            let a = P.alloc_or_panic(E { v: 11u8 });
            let b = P.alloc_or_panic(E { v: 22u8 });
            assert!(a != Handle::NONE); assert!(Handle::NONE != b);
            assert!(P.get(a).v == 11u8); assert!(P.get(b).v == 22u8);
            let c = P.alloc(E { v: 33u8 });
            assert!(c == Handle::NONE);
            P.free(a);
            let d = P.alloc_or_panic(E { v: 44u8 });
            assert!(d == a); assert!(P.get(d).v == 44u8);
        }
        #[test] #[should_panic(InvalidHandle)] fn full() {
            let a = P.alloc(E { v: 1u8 });
            let b = P.alloc(E { v: 2u8 });
            P.alloc_or_panic(E { v: 3u8 });
        }
    "#;
        let p = aun_front::compile_str(0, src).expect("front");
        for checked in [false, true] {
            let mut p = p.clone();
            aun_ir::opt::optimize_program(&mut p);
            let mut interp = super::Interpreter::new();
            interp.check_bounds = checked;
            interp.check_overflow = checked;
            let outcomes = interp.run_tests(&p);
            assert_eq!(outcomes.len(), 2);
            for (_, result) in outcomes {
                assert!(
                    matches!(result, super::TestOutcome::Passed),
                    "checked={checked}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn issue90_pool_iteration_visits_live_slots_in_ascending_order() {
        let src = r#"
        struct E { v: u8, w: u16 }
        static mut P: Pool<E, 10>;
        static mut BYTES: Pool<u8, 3>;
        fn total(pool: &Pool<E, 10>) -> u16 {
            let mut sum: u16 = 0u16;
            for h in pool.iter_handles() { sum = sum +% pool.get(h).w; }
            sum
        }
        fn bump(pool: &mut Pool<E, 10>) {
            for item in pool.iter_mut() { item.w = item.w +% 100u16; }
        }
        #[test] fn walk() {
            for h in P.iter_handles() { assert!(false); }
            for i in 0u8..10u8 { P.alloc_or_panic(E { v: i, w: i as u16 }); }
            // Freeing the visited slot keeps the traversal going.
            for h in P.iter_handles() {
                if P.get(h).v % 3u8 == 0u8 { P.free(h); }
            }
            bump(&mut P);
            // Remaining: 1 2 4 5 7 8
            assert!(total(&P) == 627u16);
            let mut order: u16 = 0u16;
            for item in P.iter_mut() {
                if item.v == 2u8 { continue; }
                if item.v == 7u8 { break; }
                order = order *% 10u16 +% (item.v as u16);
            }
            assert!(order == 145u16);
            let mut pairs: u8 = 0u8;
            for a in P.iter_handles() {
                for b in P.iter_handles() { if a != b { pairs = pairs +% 1u8; } }
            }
            assert!(pairs == 30u8);
            BYTES.alloc_or_panic(3u8);
            BYTES.alloc_or_panic(4u8);
            for b in BYTES.iter_mut() { *b = *b *% 2u8; }
            let mut n: u8 = 0u8;
            for h in BYTES.iter_handles() { n = n +% *BYTES.get(h); }
            assert!(n == 14u8);
        }
    "#;
        let p = aun_front::compile_str(0, src).expect("front");
        aun_ir::verify::verify_program(&p).expect("verify");
        for checked in [false, true] {
            let mut p = p.clone();
            aun_ir::opt::optimize_program(&mut p);
            let mut interp = super::Interpreter::new();
            interp.check_bounds = checked;
            interp.check_overflow = checked;
            for (name, result) in interp.run_tests(&p) {
                assert!(
                    matches!(result, super::TestOutcome::Passed),
                    "{name} checked={checked}: {result:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod pool_free_hook_tests {
    #[test]
    fn issue102_pool_free_runs_on_exit() {
        let src = r#"
        static mut TRACE: [u16; 4];
        static mut LOG: u16;
        machine M {
            state Idle { x: u8 };
            state Busy {
                y: u8,
                state Working { z: u8 };
                state Waiting { w: u8 };
                initial Working;
            };
            state Quiet { q: u8 };
            initial Idle;
            transitions { Idle -> Busy::Working; Idle -> Busy::Waiting; Idle -> Quiet; }
            on Idle { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% 9u16; } }
            on Busy { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% 3u16; } }
            on Busy::Working { fn on_exit(&mut self) { LOG = LOG *% 10u16 +% (self.z as u16); } }
        }
        static mut P: Pool<M, 4>;
        static mut IDS: [u8; 4];
        fn setup() {
            for i in 0u8..4u8 { P.alloc_or_panic(M::new()); }
            let mut n: u8 = 0u8;
            for h in P.iter_handles() {
                if n == 1u8 { P.get_mut(h).transit(Busy::Working { y: 1u8, z: 2u8 }); }
                if n == 2u8 { P.get_mut(h).transit(Busy::Waiting { y: 1u8, w: 4u8 }); }
                if n == 3u8 { P.get_mut(h).transit(Quiet { q: 5u8 }); }
                n = n +% 1u8;
            }
        }
        #[test] fn free_runs_the_current_exit_chain_innermost_first() {
            setup();
            let mut n: u8 = 0u8;
            for h in P.iter_handles() {
                LOG = 0u16;
                P.free(h);
                TRACE[n] = LOG;
                n = n +% 1u8;
            }
            assert!(TRACE[0] == 9u16);
            assert!(TRACE[1] == 23u16);
            assert!(TRACE[2] == 3u16);
            assert!(TRACE[3] == 0u16);
            for h in P.iter_handles() { assert!(false); }
        }
        #[test] #[should_panic(InvalidHandle)] fn double_free() {
            let h = P.alloc_or_panic(M::new());
            P.free(h);
            P.free(h);
        }
    "#;
        let p = aun_front::compile_str(0, src).expect("front");
        aun_ir::verify::verify_program(&p).expect("verify");
        for optimize in [false, true] {
            let mut p = p.clone();
            if optimize {
                let mut cfg = aun_ir::opt::OptConfig::for_target(p.target.as_ref());
                cfg.keep_test_roots = true;
                aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            }
            let mut interp = super::Interpreter::new();
            interp.check_bounds = true;
            let outcomes = interp.run_tests(&p);
            assert_eq!(outcomes.len(), 2);
            for (name, result) in outcomes {
                assert!(
                    matches!(result, super::TestOutcome::Passed),
                    "{name} optimize={optimize}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn issue104_child_machine_on_exit_and_pool_free_recursive() {
        let src = r#"
        static mut TRACE: [u16; 32];
        static mut LEN: u8;

        fn log(code: u16) {
            let i: u8 = LEN;
            TRACE[i as u16] = code;
            LEN = i +% 1u8;
        }
        fn reset_log() { LEN = 0u8; }

        machine GrandChild {
            id: u8,
            state Run { v: u8 };
            state Done;
            initial Done;
            transitions { Run -> Done; Done -> Run; }
            on Run {
                fn on_enter(&mut self) { log(100u16 +% (self.id as u16)); }
                fn on_exit(&mut self) { log(200u16 +% (self.id as u16) *% 10u16 +% (self.v as u16)); }
            }
            on Done {
                fn on_exit(&mut self) { log(290u16 +% (self.id as u16)); }
            }
        }

        machine Child {
            id: u8,
            shared_gc: GrandChild,
            state A { val: u8 };
            state B;
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { log(10u16 +% (self.id as u16)); }
                fn on_exit(&mut self) { log(20u16 +% (self.id as u16)); }
            }
            on B {
                fn on_exit(&mut self) { log(30u16 +% (self.id as u16)); }
            }
        }

        fn mk_child(id: u8, gv: u8) -> Child {
            let mut c: Child = Child::new();
            c.id = id;
            c.shared_gc = GrandChild::new();
            c.shared_gc.id = id;
            c.shared_gc.transit(Run { v: gv });
            c
        }

        struct Wrapper {
            mid: Child,
            arr: [Child; 2],
        }

        // 1. Hierarchical parent with nested struct/array fields and a shared Child field
        machine Parent {
            shared_c: Child,
            state Idle;
            state Busy {
                first: Child,
                wrap: Wrapper,
            };
            state InGame {
                hud: Child,
                state Stage1 { boss: Child };
                state Stage2;
                initial Stage1;
            };
            initial Idle;
            transitions {
                Idle -> Busy;
                Busy -> Idle;
                Idle -> InGame::Stage1;
                InGame::Stage1 -> InGame::Stage2;
                InGame -> Idle;
            }
            on Busy {
                fn on_exit(&mut self) { log(900u16); }
            }
            on InGame {
                fn on_exit(&mut self) { log(901u16); }
            }
            on InGame::Stage1 {
                fn on_exit(&mut self) { log(902u16); }
                fn next(&mut self) { transit InGame::Stage2; }
            }
            on InGame::Stage2 {
                fn on_enter(&mut self) { log(802u16); }
                fn on_exit(&mut self) { log(903u16); }
            }
        }

        static mut P_PARENT: Pool<Parent, 2>;
        static mut P_WRAP: Pool<Wrapper, 2>;
        static mut P_ARR: Pool<[Child; 2], 2>;

        #[test]
        fn issue104_transition_order_lca_and_recursion() {
            reset_log();
            let mut p: Parent = Parent::new();
            p.shared_c = mk_child(9u8, 9u8);
            // Entering Busy constructs children (mk_child calls Child::new -> on_enter, plus shared_gc -> Run).
            // Transition Busy -> Idle must exit:
            //   first (21, then its shared_gc 211)
            //   wrap.mid (22, 222)
            //   wrap.arr[0] (23, 233)
            //   wrap.arr[1] (24, 244)
            //   Parent::Busy::on_exit (900)
            // Does NOT re-run child on_enter and does NOT exit p.shared_c on transit!
            p.transit(Busy {
                first: mk_child(1u8, 1u8),
                wrap: Wrapper {
                    mid: mk_child(2u8, 2u8),
                    arr: [mk_child(3u8, 3u8), mk_child(4u8, 4u8)],
                },
            });
            // Check constructor hooks happened once per mk_child:
            // each mk_child runs Child::A::on_enter, GrandChild::Done::on_exit, GrandChild::Run::on_enter (5 * 3 = 15).
            assert!(LEN == 15u8);
            reset_log();

            p.transit(Idle);
            // Order:
            // c1(21,211), c2(22,222), c3(23,233), c4(24,244), Parent::Busy(900)
            assert!(LEN == 9u8);
            assert!(TRACE[0] == 21u16);
            assert!(TRACE[1] == 211u16);
            assert!(TRACE[2] == 22u16);
            assert!(TRACE[3] == 222u16);
            assert!(TRACE[4] == 23u16);
            assert!(TRACE[5] == 233u16);
            assert!(TRACE[6] == 24u16);
            assert!(TRACE[7] == 244u16);
            assert!(TRACE[8] == 900u16);

            // Test HSM LCA preservation: InGame::Stage1 -> InGame::Stage2 keeps InGame.hud alive!
            p.transit(InGame::Stage1 {
                hud: mk_child(5u8, 5u8),
                boss: mk_child(6u8, 6u8),
            });
            reset_log();
            p.next();
            assert!(LEN == 4u8);
            assert!(TRACE[0] == 26u16);  // boss A on_exit
            assert!(TRACE[1] == 266u16); // boss shared_gc on_exit
            assert!(TRACE[2] == 902u16); // Stage1 on_exit
            assert!(TRACE[3] == 802u16); // Stage2 on_enter

            reset_log();
            p.transit(Idle);
            assert!(LEN == 4u8);
            assert!(TRACE[0] == 903u16); // Stage2 on_exit
            assert!(TRACE[1] == 25u16);  // InGame.hud A on_exit
            assert!(TRACE[2] == 255u16); // InGame.hud shared_gc on_exit
            assert!(TRACE[3] == 901u16); // InGame on_exit
        }

        #[test]
        fn issue104_pool_free_shared_fields_struct_and_array() {
            reset_log();
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8, 7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.get_mut(h).transit(Busy {
                first: mk_child(1u8, 1u8),
                wrap: Wrapper {
                    mid: mk_child(2u8, 2u8),
                    arr: [mk_child(3u8, 3u8), mk_child(4u8, 4u8)],
                },
            });
            reset_log();
            P_PARENT.free(h);
            // State Busy exits (first, mid, arr[0], arr[1], Busy::on_exit=900) BEFORE shared_c (27, 277)
            assert!(LEN == 11u8);
            assert!(TRACE[0] == 21u16);
            assert!(TRACE[8] == 900u16);
            assert!(TRACE[9] == 27u16);
            assert!(TRACE[10] == 277u16);

            let hw = P_WRAP.alloc_or_panic(Wrapper {
                mid: mk_child(1u8, 1u8),
                arr: [mk_child(2u8, 2u8), mk_child(3u8, 3u8)],
            });
            reset_log();
            P_WRAP.free(hw);
            assert!(LEN == 6u8);
            assert!(TRACE[0] == 21u16);
            assert!(TRACE[1] == 211u16);
            assert!(TRACE[2] == 22u16);
            assert!(TRACE[3] == 222u16);
            assert!(TRACE[4] == 23u16);
            assert!(TRACE[5] == 233u16);

            let ha = P_ARR.alloc_or_panic([mk_child(4u8, 4u8), mk_child(5u8, 5u8)]);
            reset_log();
            P_ARR.free(ha);
            assert!(LEN == 4u8);
            assert!(TRACE[0] == 24u16);
            assert!(TRACE[1] == 244u16);
            assert!(TRACE[2] == 25u16);
            assert!(TRACE[3] == 255u16);
        }

        #[test] #[should_panic(InvalidHandle)]
        fn issue104_pool_free_double_free_traps_before_child_hooks() {
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8, 7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.free(h);
            reset_log();
            P_PARENT.free(h);
        }
    "#;
        let p = aun_front::compile_str(0, src).expect("front");
        aun_ir::verify::verify_program(&p).expect("verify");
        for optimize in [false, true] {
            let mut p = p.clone();
            if optimize {
                let mut cfg = aun_ir::opt::OptConfig::for_target(p.target.as_ref());
                cfg.keep_test_roots = true;
                aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            }
            let mut interp = super::Interpreter::new();
            interp.check_bounds = true;
            let outcomes = interp.run_tests(&p);
            assert_eq!(outcomes.len(), 3);
            for (name, result) in outcomes {
                assert!(
                    matches!(result, super::TestOutcome::Passed),
                    "{name} optimize={optimize}: {result:?}"
                );
            }
        }
    }
}

mod bcd_and_tail;
mod multi_target;

#[test]
fn pipeline_prepare_preserves_semantics_across_all_target_arches() {
    let src = r#"
        static mut ARR: [u8; 8] = [0u8; 8];

        fn sum_scaled(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < n {
                ARR[i] = i *% 4u8;
                acc = acc +% (ARR[i] as u16);
                i = i +% 1u8;
            }
            return acc;
        }

        #[test]
        fn verify_all_arches() {
            let total: u16 = sum_scaled(6u8);
            // 0 + 4 + 8 + 12 + 16 + 20 = 60
            assert!(total == 60u16);
            assert!(ARR[5] == 20u8);
        }
    "#;
    let base = aun_front::compile_str(0, src).expect("front");
    for &arch in aun_ir::TargetArch::ALL {
        for release in [false, true] {
            let mut opts = aun_ir::pipeline::PrepareOptions::from_checks(
                release, !release, !release, !release, !release, true, !release,
            );
            opts.keep_test_roots = true;
            opts.whole_program_bin_dce = Some(false);
            let prepared = aun_ir::pipeline::prepare(&base, arch, &opts);
            let mut interp = Interpreter::new();
            let outcomes = interp.run_tests(&prepared);
            assert_eq!(outcomes.len(), 1, "{arch:?} release={release}");
            assert!(
                matches!(outcomes[0].1, TestOutcome::Passed),
                "{arch:?} release={release}: {:?}",
                outcomes[0].1
            );
        }
    }
}

#[test]
fn saturating_mir_lowering_matches_interpreter_semantics_all_widths() {
    let src = r#"
        fn add_u8(a: u8, b: u8) -> u8 { return a +| b; }
        fn sub_u8(a: u8, b: u8) -> u8 { return a -| b; }
        fn mul_u8(a: u8, b: u8) -> u8 { return a *| b; }
        fn add_i8(a: i8, b: i8) -> i8 { return a +| b; }
        fn sub_i8(a: i8, b: i8) -> i8 { return a -| b; }
        fn mul_i8(a: i8, b: i8) -> i8 { return a *| b; }
        fn add_u16(a: u16, b: u16) -> u16 { return a +| b; }
        fn sub_u16(a: u16, b: u16) -> u16 { return a -| b; }
        fn mul_u16(a: u16, b: u16) -> u16 { return a *| b; }
        fn add_i16(a: i16, b: i16) -> i16 { return a +| b; }
        fn sub_i16(a: i16, b: i16) -> i16 { return a -| b; }
        fn mul_i16(a: i16, b: i16) -> i16 { return a *| b; }
        fn add_u32(a: u32, b: u32) -> u32 { return a +| b; }
        fn sub_u32(a: u32, b: u32) -> u32 { return a -| b; }
        fn mul_u32(a: u32, b: u32) -> u32 { return a *| b; }
        fn add_i32(a: i32, b: i32) -> i32 { return a +| b; }
        fn sub_i32(a: i32, b: i32) -> i32 { return a -| b; }
        fn mul_i32(a: i32, b: i32) -> i32 { return a *| b; }

        #[test]
        fn verify_saturating_lowering() {
            assert!(add_u8(200u8, 100u8) == 255u8);
            assert!(add_u8(10u8, 20u8) == 30u8);
            assert!(sub_u8(5u8, 10u8) == 0u8);
            assert!(sub_u8(25u8, 10u8) == 15u8);
            assert!(mul_u8(20u8, 20u8) == 255u8);
            assert!(mul_u8(12u8, 10u8) == 120u8);

            let i8_min: i8 = -127i8 -% 1i8;
            let i16_min: i16 = -32767i16 -% 1i16;
            let i32_min: i32 = -2147483647i32 -% 1i32;

            assert!(add_i8(100i8, 50i8) == 127i8);
            assert!(add_i8(-100i8, -50i8) == i8_min);
            assert!(sub_i8(100i8, -50i8) == 127i8);
            assert!(sub_i8(-100i8, 50i8) == i8_min);
            assert!(mul_i8(20i8, 20i8) == 127i8);
            assert!(mul_i8(-20i8, 20i8) == i8_min);
            assert!(mul_i8(i8_min, -1i8) == 127i8);

            assert!(add_u16(60000u16, 10000u16) == 65535u16);
            assert!(sub_u16(10u16, 20u16) == 0u16);
            assert!(mul_u16(1000u16, 100u16) == 65535u16);
            assert!(add_i16(30000i16, 10000i16) == 32767i16);
            assert!(sub_i16(-30000i16, 10000i16) == i16_min);
            assert!(mul_i16(i16_min, -1i16) == 32767i16);

            assert!(add_u32(4000000000u32, 1000000000u32) == 4294967295u32);
            assert!(sub_u32(10u32, 20u32) == 0u32);
            assert!(mul_u32(100000u32, 100000u32) == 4294967295u32);
            assert!(mul_u32(100000u32, 0u32) == 0u32);
            assert!(add_i32(2000000000i32, 1000000000i32) == 2147483647i32);
            assert!(sub_i32(-2000000000i32, 1000000000i32) == i32_min);
            assert!(mul_i32(100000i32, 100000i32) == 2147483647i32);
            assert!(mul_i32(-100000i32, 100000i32) == i32_min);
            assert!(mul_i32(i32_min, -1i32) == 2147483647i32);
            assert!(mul_i32(-12345i32, 0i32) == 0i32);
        }
    "#;
    let base = aun_front::compile_str(0, src).expect("front");
    let mut lowered = base.clone();
    aun_ir::saturating::lower_saturating_ops(&mut lowered);
    aun_ir::verify::verify_program(&lowered).expect("verify lowered");

    // Ensure no saturating BinOp remains in non-test helper functions.
    for f in &lowered.functions {
        if f.is_test {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                assert!(
                    !matches!(
                        inst,
                        aun_ir::IrInst::BinOp {
                            mode: aun_ir::ArithMode::Saturating,
                            ..
                        }
                    ),
                    "saturating BinOp survived lowering in `{}`",
                    f.name
                );
            }
        }
    }

    for prog in [&base, &lowered] {
        let mut interp = Interpreter::new();
        let outcomes = interp.run_tests(prog);
        assert_eq!(outcomes.len(), 1);
        assert!(
            matches!(outcomes[0].1, TestOutcome::Passed),
            "{:?}",
            outcomes[0].1
        );
    }
}

#[test]
fn issue752_by_value_struct_and_bits_params_preserve_values() {
    let src = r#"
        struct Plain { v: u8 }

        #[bits]
        struct Bits { a: bool, b: bool, c: bool }

        struct Pair { x: u16, y: u8 }

        static mut G_PAIR: Pair = Pair { x: 0x1234u16, y: 0x56u8 };

        #[inline(never)]
        fn take_plain(p: Plain) -> u8 { p.v }

        #[inline(never)]
        fn take_bits(f: Bits) -> u8 {
            let mut r: u8 = 0u8;
            if f.a { r = r | 1u8; }
            if f.b { r = r | 2u8; }
            if f.c { r = r | 4u8; }
            r
        }

        #[inline(never)]
        fn make_bits() -> Bits {
            Bits { a: true, b: false, c: true }
        }

        #[inline(never)]
        fn take_pair_and_mutate_global(p: Pair) -> u16 {
            G_PAIR.x = 0x9999u16;
            G_PAIR.y = 0xFFu8;
            p.x +% (p.y as u16)
        }

        #[test]
        fn verify_by_value_structs() {
            let p: Plain = Plain { v: 42u8 };
            assert!(take_plain(p) == 42u8);
            assert!(take_plain(Plain { v: 99u8 }) == 99u8);

            let f: Bits = Bits { a: false, b: true, c: true };
            assert!(take_bits(f) == 6u8);
            assert!(take_bits(Bits { a: true, b: false, c: true }) == 5u8);
            assert!(take_bits(make_bits()) == 5u8);

            G_PAIR = Pair { x: 0x1234u16, y: 0x56u8 };
            assert!(take_pair_and_mutate_global(G_PAIR) == 0x1234u16 +% 0x56u16);
            assert!(G_PAIR.x == 0x9999u16);
        }
    "#;
    let base = aun_front::compile_str(0, src).expect("front #752");
    aun_ir::verify::verify_program(&base).expect("verify #752");
    for optimize in [false, true] {
        let mut p = base.clone();
        if optimize {
            let mut cfg = aun_ir::opt::OptConfig::for_target(p.target.as_ref());
            cfg.keep_test_roots = true;
            aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            aun_ir::verify::verify_program(&p).expect("verify opt #752");
        }
        let mut interp = Interpreter::new();
        let outcomes = interp.run_tests(&p);
        assert_eq!(outcomes.len(), 1);
        assert!(
            matches!(outcomes[0].1, TestOutcome::Passed),
            "optimize={optimize}: {:?}",
            outcomes[0].1
        );
    }
}

#[test]
fn issue773_inclusive_range_ending_at_type_max_terminates() {
    let src = r#"
        static mut BUF: [u8; 256];
        static mut COUNT: u16;

        #[inline(never)]
        fn fill_u8_full() {
            for i in 0u8..=255u8 {
                BUF[i] = i;
                COUNT = COUNT +% 1u16;
            }
        }

        #[inline(never)]
        fn count_runtime_u8(lo: u8, hi: u8) -> u16 {
            let mut n: u16 = 0u16;
            for _i in lo..=hi {
                n = n +% 1u16;
            }
            n
        }

        #[inline(never)]
        fn count_i8_full() -> u16 {
            let mut n: u16 = 0u16;
            let mut sum: i16 = 0i16;
            for i in (-127i8 -% 1i8)..=127i8 {
                n = n +% 1u16;
                sum = sum +% (i as i16);
            }
            assert!(sum == -128i16);
            n
        }

        #[inline(never)]
        fn count_u16_tail() -> u16 {
            let mut n: u16 = 0u16;
            for _i in 65530u16..=65535u16 {
                n = n +% 1u16;
            }
            n
        }

        #[test]
        fn inclusive_max_ranges() {
            COUNT = 0u16;
            fill_u8_full();
            assert!(COUNT == 256u16);
            assert!(BUF[0] == 0u8 && BUF[127] == 127u8 && BUF[255] == 255u8);

            assert!(count_runtime_u8(0u8, 255u8) == 256u16);
            assert!(count_runtime_u8(255u8, 255u8) == 1u16);
            assert!(count_runtime_u8(250u8, 255u8) == 6u16);
            assert!(count_runtime_u8(10u8, 5u8) == 0u16);

            assert!(count_i8_full() == 256u16);
            assert!(count_u16_tail() == 6u16);

            // continue / break inside 0u8..=255u8
            let mut evens: u16 = 0u16;
            for i in 0u8..=255u8 {
                if (i & 1u8) != 0u8 {
                    continue;
                }
                evens = evens +% 1u16;
            }
            assert!(evens == 128u16);
        }
    "#;
    let base = aun_front::compile_str(0, src).expect("front #773");
    aun_ir::verify::verify_program(&base).expect("verify #773");
    for optimize in [false, true] {
        let mut p = base.clone();
        if optimize {
            let mut cfg = aun_ir::opt::OptConfig::for_target(p.target.as_ref());
            cfg.keep_test_roots = true;
            aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            aun_ir::verify::verify_program(&p).expect("verify opt #773");
        }
        let mut interp = Interpreter::new();
        let outcomes = interp.run_tests(&p);
        assert_eq!(outcomes.len(), 1);
        assert!(
            matches!(outcomes[0].1, TestOutcome::Passed),
            "optimize={optimize}: {:?}",
            outcomes[0].1
        );
    }
}

#[test]
fn hierarchical_transitions_match_the_program_shared_by_the_backends() {
    let src = format!(
        "target t : z80 {{ space Main @ 0x8000..0xEFFF; }}\n{}\n#[test] fn t() {{ assert!(run_transitions() == 3230u16); }}",
        include_str!("../../../aun-ir/testdata/state_transitions.aun")
    );
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    let results = Interpreter::new().run_tests(&prog);
    assert!(
        matches!(results[..], [(_, TestOutcome::Passed)]),
        "{results:?}"
    );
}

#[test]
fn transitions_end_the_handlers_of_the_states_they_leave() {
    let src = format!(
        "target t : z80 {{ space Main @ 0x8000..0xEFFF; }}\n{}\n#[test] fn t() {{ assert!(run_state_exit() == 24228u16); }}",
        include_str!("../../../aun-ir/testdata/state_exit.aun")
    );
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    let results = Interpreter::new().run_tests(&prog);
    assert!(
        matches!(results[..], [(_, TestOutcome::Passed)]),
        "{results:?}"
    );
}

#[test]
fn self_transitions_leave_the_state_and_enter_it_again() {
    let src = format!(
        "target t : z80 {{ space Main @ 0x8000..0xEFFF; }}\n{}\n#[test] fn t() {{ assert!(run_self_transition() == 53408u16); }}",
        include_str!("../../../aun-ir/testdata/self_transition.aun")
    );
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    let results = Interpreter::new().run_tests(&prog);
    assert!(
        matches!(results[..], [(_, TestOutcome::Passed)]),
        "{results:?}"
    );
}
