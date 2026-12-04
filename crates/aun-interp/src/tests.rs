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
                        goto InPlay {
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

        // TODO(#103): restore `#[layout(soa, align(256))]` once SoA pools are implemented.
        #[layout(align(256))]
        static mut BALLS: Pool<Ball, 4>;

        #[test]
        fn test_ball_lifecycle_and_pool() {
            let h: Handle<Ball> = BALLS.alloc(Ball::new());
            let b: &mut Ball = BALLS.get_mut(h);
            assert!(is_state!(b, Ball::Inactive));

            b.goto(InShooter { power: 5u8 });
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
            b.goto(MagnetHeld { hold: 10u8 });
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
    assert_eq!(mdef.total_size, 2 /* x */ + 2 /* tag */ + 4 /* max(0,1,4,1) */);

    let mut interp = Interpreter::new();
    let outcomes = interp.run_tests(&program);
    assert_eq!(outcomes.len(), 3);
    for (name, outcome) in &outcomes {
        assert_eq!(outcome, &TestOutcome::Passed, "test `{name}` failed");
    }
    assert_eq!(
        interp.transition_log,
        vec![
            "Ball: Inactive -> InShooter",
            "Ball: InShooter -> InPlay",
        ]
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
    use aun_ir::sccp::{eval_binop as sccp_eval_binop, ConstVal};

    let interp = Interpreter::new();
    let modes = [ArithMode::Wrapping, ArithMode::Saturating, ArithMode::Checked];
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
            for &mode in &[ArithMode::Wrapping, ArithMode::Saturating, ArithMode::Checked] {
                assert_eq!(interp.eval_binop(IrBinOp::Add, mode, &ty, x, 0, 0).unwrap(), x);
                assert_eq!(interp.eval_binop(IrBinOp::Sub, mode, &ty, x, 0, 0).unwrap(), x);
                assert_eq!(interp.eval_binop(IrBinOp::Mul, mode, &ty, x, 1, 0).unwrap(), x);
                assert_eq!(interp.eval_binop(IrBinOp::Mul, mode, &ty, x, 0, 0).unwrap(), 0);
                assert_eq!(interp.eval_binop(IrBinOp::Sub, mode, &ty, x, x, 0).unwrap(), 0);
            }
            assert_eq!(interp.eval_binop(IrBinOp::BitAnd, ArithMode::Wrapping, &ty, x, 0, 0).unwrap(), 0);
            assert_eq!(interp.eval_binop(IrBinOp::BitAnd, ArithMode::Wrapping, &ty, x, x, 0).unwrap(), x);
            assert_eq!(interp.eval_binop(IrBinOp::BitOr, ArithMode::Wrapping, &ty, x, 0, 0).unwrap(), x);
            assert_eq!(interp.eval_binop(IrBinOp::BitOr, ArithMode::Wrapping, &ty, x, x, 0).unwrap(), x);
            assert_eq!(interp.eval_binop(IrBinOp::BitXor, ArithMode::Wrapping, &ty, x, 0, 0).unwrap(), x);
            assert_eq!(interp.eval_binop(IrBinOp::BitXor, ArithMode::Wrapping, &ty, x, x, 0).unwrap(), 0);
            assert_eq!(interp.eval_binop(IrBinOp::Shl, ArithMode::Wrapping, &ty, x, 0, 0).unwrap(), x);
            assert_eq!(interp.eval_binop(IrBinOp::Shr, ArithMode::Wrapping, &ty, x, 0, 0).unwrap(), x);
            assert_eq!(interp.eval_binop(IrBinOp::Eq, ArithMode::Checked, &ty, x, x, 0).unwrap(), 1);
            assert_eq!(interp.eval_binop(IrBinOp::Ne, ArithMode::Checked, &ty, x, x, 0).unwrap(), 0);
            assert_eq!(interp.eval_binop(IrBinOp::Lt, ArithMode::Checked, &ty, x, x, 0).unwrap(), 0);
            assert_eq!(interp.eval_binop(IrBinOp::Le, ArithMode::Checked, &ty, x, x, 0).unwrap(), 1);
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
                    goto InGame::Stage1 { lives: 3u8, wave: 7u8 };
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
                    goto InGame::Stage2 { boss_hp: 50u8 };
                }
            }

            on InGame::Stage2 {
                fn on_enter(&mut self) { io_out(0x24u8, self.boss_hp); }
                fn on_exit(&mut self)  { io_out(0x25u8, self.boss_hp); }
                fn step(&mut self) {
                    self.score = self.score +% (self.boss_hp as u16);
                    goto Title { cursor: 0u8 };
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
    let (_, prog) =
        aun_front::compile_files_for_test(&[p1.as_path(), p2.as_path(), p3.as_path()])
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
            ldr.goto(Ready { bias: 0x0040u16 });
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
                static mut S2_BUF: Stage2State in HighMainRam;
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
            g.goto(S2 {});
            assert!(OBSERVED_BEFORE_INIT == 0u16);
            assert!(g.read_sum() == 1055u16);
            g.goto(S1 { dummy: 1u8 });
            OBSERVED_BEFORE_INIT = 0x9999u16;
            g.goto(S2 {});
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
                Idle(s) => goto Active { y: s.x +% 1u8 },
                Active(s) => s.goto(Idle { x: s.y +% 1u8 }),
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
        if optimize { aun_ir::opt::optimize_program(&mut p); }
        aun_ir::verify::verify_program(&p).expect("MIR");
        let outcomes = super::Interpreter::new().run_tests(&p);
        assert_eq!(outcomes.len(), 4);
        for (_, outcome) in outcomes { assert!(matches!(outcome, super::TestOutcome::Passed), "{outcome:?}"); }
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
        assert!(matches!(result, super::TestOutcome::Passed), "{name}: {result:?}");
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
        let mut p = p.clone(); aun_ir::opt::optimize_program(&mut p);
        let mut interp = super::Interpreter::new();
        interp.check_bounds = checked; interp.check_overflow = checked;
        let outcomes = interp.run_tests(&p);
        assert_eq!(outcomes.len(), 2);
        for (_, result) in outcomes { assert!(matches!(result, super::TestOutcome::Passed), "checked={checked}: {result:?}"); }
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
            assert!(matches!(result, super::TestOutcome::Passed), "{name} checked={checked}: {result:?}");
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
                if n == 1u8 { P.get_mut(h).goto(Busy::Working { y: 1u8, z: 2u8 }); }
                if n == 2u8 { P.get_mut(h).goto(Busy::Waiting { y: 1u8, w: 4u8 }); }
                if n == 3u8 { P.get_mut(h).goto(Quiet { q: 5u8 }); }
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
            assert!(matches!(result, super::TestOutcome::Passed), "{name} optimize={optimize}: {result:?}");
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
            c.shared_gc.goto(Run { v: gv });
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
                fn next(&mut self) { goto InGame::Stage2; }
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
            // Does NOT re-run child on_enter and does NOT exit p.shared_c on goto!
            p.goto(Busy {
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

            p.goto(Idle);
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
            p.goto(InGame::Stage1 {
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
            p.goto(Idle);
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
            P_PARENT.get_mut(h).goto(Busy {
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
            assert!(matches!(result, super::TestOutcome::Passed), "{name} optimize={optimize}: {result:?}");
        }
    }
}
}

#[cfg(test)]
mod bcd_tests {
pub use super::*;
const SOURCE: &str = r#"
    const LARGE:bcd<16>=9999999999999999 as bcd<16>;
    const SMALL:bcd<3>=LARGE as bcd<3>;
    const BINARY:u16=SMALL as u16;
    const NESTED:bcd<3>=(12345 as bcd<5>) as bcd<3>;
    static mut G:bcd<3>=999 as bcd<3>;
    fn copy(v:bcd<3>)->bcd<3>{v+%1}
    #[test] fn arithmetic(){
        let a:bcd<3>=999; let b:bcd<3>=1;
        assert!((a+%b) as u16==0u16);
        assert!((b-%a) as u16==2u16);
        assert!((a+|b) as u16==999u16);
        assert!((b-|a) as u16==0u16);
        assert!(a>b); assert!(a==a);assert!(b<=a);
        let c:bcd<3>=copy(a);assert!(c as u16==0u16);assert!(a as u16==999u16);
        G=G+%b;assert!(G as u16==0u16);
        assert!((LARGE as bcd<3>) as u16==999u16);
        assert!(SMALL as u16==BINARY);assert!(NESTED as u16==345u16);
    }
    #[test] fn shifts(){let a:bcd<3>=123;assert!((a>>1u8) as u16==12u16);assert!((a>>255u8) as u16==0u16);assert!((a<<1u8) as u16==230u16);}
    fn mutate()->bcd<3>{G=2;3 as bcd<3>}
    #[test] fn evaluation_snapshot(){G=1;let sum:bcd<3>=G+mutate();assert!(sum as u8==4u8);}
    #[test] fn direct_destination_aliases(){G=1;G=G+%mutate();assert!(G as u16==4u16);G=999;G=G+|mutate();assert!(G as u16==999u16);let mut a:bcd<3>=500;a=a+%a;assert!(a as u16==0u16);}
    #[test] fn conversion(){
        let n:i16=32768u16 as i16;let a:bcd<5>=n as bcd<5>;assert!(a as u32==67232u32);
        let n:u32=4294967295u32;let a:bcd<16>=n as bcd<16>;assert!(a as u32==n);
        let a:bcd<5>=65537;assert!(a as u16==1u16);
        let a:bcd<3>=123;assert!(a.digit(0u8)==3u8);assert!(a.digit(2u8)==1u8);assert!(a.digit(3u8)==0u8);
        let mut text:[u8;3]=[0u8;3];a.to_ascii(&mut text);assert!(text[0u8]==49u8);assert!(text[1u8]==50u8);assert!(text[2u8]==51u8);
    }
"#;
#[test]
fn bcd_host_and_portable() {
    let raw = aun_front::compile_str(0, SOURCE).unwrap_or_else(|e| panic!("{e:#?}"));
    for portable in [false, true] {
        for optimize in [false, true] {
            let mut p = raw.clone();
            if portable {
                aun_ir::bcd::lower_portable(&mut p);
            }
            if optimize {
                let cfg = aun_ir::opt::OptConfig {
                    keep_test_roots: true,
                    ..Default::default()
                };
                aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            }
            aun_ir::verify::verify_program(&p).unwrap();
            let mut i = Interpreter::new();
            i.check_overflow = false;
            for (name, result) in i.run_tests(&p) {
                assert_eq!(
                    result,
                    TestOutcome::Passed,
                    "{name}: portable={portable} optimize={optimize}"
                );
            }
        }
    }
}
#[test]
fn bcd_checked_overflow_and_validity() {
    let src = r#"
    #[test] #[should_panic(Overflow)] fn add(){let a:bcd<3>=999;let b:bcd<3>=1;let c:bcd<3>=a+b;}
    #[test] #[should_panic(Overflow)] fn sub(){let a:bcd<3>=0;let b:bcd<3>=1;let c:bcd<3>=a-b;}
    #[test] #[should_panic(Overflow)] fn shift(){let a:bcd<3>=123;let c:bcd<3>=a<<1u8;}
    #[test] #[should_panic(InvalidBcd)] fn invalid(){let raw:[u8;2]=[250u8,0u8];let a:bcd<3>=bcd<3>::from(&raw);let v:u16=a as u16;}
    #[test] #[should_panic(InvalidBcd)] fn padding(){let raw:[u8;2]=[1u8,16u8];let a:bcd<3>=bcd<3>::from(&raw);let v:u16=a as u16;}
    "#;
    let p = aun_front::compile_str(0, src).unwrap_or_else(|e| panic!("{e:#?}"));
    for (name, result) in Interpreter::new().run_tests(&p) {
        assert_eq!(result, TestOutcome::Passed, "{name}");
    }
}
}

#[cfg(test)]
mod bcd_width_tests {
pub use super::*;
#[test]
fn bcd_all_widths_and_shift_boundaries() {
    for digits in 1..=16u8 {
        let modulus = aun_ir::bcd::modulus(digits);
        let mut src = format!(
            "struct Pair{{a:bcd<{digits}>,b:bcd<{digits}>}} fn copy(v:bcd<{digits}>)->bcd<{digits}>{{v}} #[test] fn all(){{let a:bcd<{digits}>={} as bcd<{digits}>;let one:bcd<{digits}>=1;assert!((a+%one) as u32==0u32);assert!((one-%a) as u32==2u32);let mut pair:Pair=Pair{{a:a,b:one}};pair.a=copy(pair.b);pair.a+=one;assert!(pair.a as u8==2u8);let array:[bcd<{digits}>;2]=[a,one];assert!(array[1u8] as u8==1u8);",
            modulus - 1
        );
        for count in [0, 1, 2, 3, digits, digits + 1, 255] {
            let a = modulus - 1;
            let expected = if count >= digits {
                0
            } else {
                a / 10u64.pow(u32::from(count))
            };
            let left = if count >= digits {
                0
            } else {
                (u128::from(a) * 10u128.pow(u32::from(count)) % u128::from(modulus)) as u64
            };
            src.push_str(&format!("assert!((a>>{count}u8)==({expected} as bcd<{digits}>));assert!((a<<{count}u8)==({left} as bcd<{digits}>));let count:u8={count}u8;assert!((a>>count)==({expected} as bcd<{digits}>));assert!((a<<count)==({left} as bcd<{digits}>));"));
        }
        src.push('}');
        let raw = aun_front::compile_str(0, &src)
            .unwrap_or_else(|e| panic!("digits={digits}: {e:#?}"));
        for portable in [false, true] {
            let mut p = raw.clone();
            if portable {
                aun_ir::bcd::lower_portable(&mut p);
            }
            let cfg = aun_ir::opt::OptConfig {
                keep_test_roots: true,
                ..Default::default()
            };
            aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            aun_ir::verify::verify_program(&p).unwrap();
            let mut interp = Interpreter::new();
            interp.check_overflow = false;
            for (name, res) in interp.run_tests(&p) {
                assert_eq!(
                    res,
                    TestOutcome::Passed,
                    "{name} digits={digits} portable={portable}"
                );
            }
        }
    }
}
}

#[cfg(test)]
mod bcd_iteration_tests {
pub use super::*;
#[test]
fn bcd_digit_iteration_widths_order_and_snapshot() {
    for n in 1u8..=16 {
        let text: String = (0..n)
            .map(|i| char::from(b'0' + (i * 3 + 1) % 10))
            .collect();
        let digits = text
            .chars()
            .map(|c| format!("{}u8", c.to_digit(10).unwrap()))
            .collect::<Vec<_>>()
            .join(",");
        let src = format!(
            r#"
            #[test] fn run(){{
                let value:bcd<{n}>={text};let expected:[u8;{n}]=[{digits}];
                let mut i:u8=0u8;for d in value.digits_msd(){{assert!(d==expected[i]);i=i+%1u8;}}assert!(i=={n}u8);
                let mut i:u8={n}u8;for d in (&value).digits_lsd(){{i=i-%1u8;assert!(d==expected[i]);}}assert!(i==0u8);
                let zero:bcd<{n}>=0;let mut count:u8=0u8;for d in zero.digits_msd_padded(){{assert!(d==0u8);count=count+%1u8;}}assert!(count=={n}u8);
            }}
        "#
        );
        let raw = aun_front::compile_str(0, &src).unwrap_or_else(|e| panic!("{e:#?}"));
        for optimize in [false, true] {
            let mut p = raw.clone();
            if optimize {
                let cfg = aun_ir::opt::OptConfig {
                    keep_test_roots: true,
                    ..Default::default()
                };
                aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
            }
            aun_ir::verify::verify_program(&p).unwrap();
            for (name, result) in Interpreter::new().run_tests(&p) {
                assert_eq!(
                    result,
                    TestOutcome::Passed,
                    "width={n} optimize={optimize} {name}"
                );
            }
        }
    }
    let src = r#"
        static mut G:bcd<5>=12345;static mut CALLS:u8;
        fn get()->bcd<5>{CALLS=CALLS+%1u8;G}
        #[test] fn flow(){
            let mut result:u32=0u32;
            for d in get().digits_lsd(){G=0;result=result*%10u32+%(d as u32);}
            assert!(result==54321u32);assert!(CALLS==1u8);
            let value:bcd<5>=12345;let mut result:u16=0u16;
            for d in value.digits_msd(){if d==2u8{continue;}if d==5u8{break;}result=result*%10u16+%(d as u16);}
            assert!(result==134u16);
            let padded:bcd<8>=123;let mut count:u8=0u8;for d in padded.digits_lsd(){count=count+%1u8;}assert!(count==3u8);
            let mut count:u8=0u8;for d in padded.digits_msd_padded(){count=count+%1u8;}assert!(count==8u8);
            let zero:bcd<8>=0;let mut count:u8=0u8;for d in zero.digits_msd(){assert!(d==0u8);count=count+%1u8;}assert!(count==1u8);
            let small:bcd<2>=12;let mut sum:u8=0u8;for d in small.digits_msd(){for d in small.digits_lsd(){sum=sum+%d;}}assert!(sum==6u8);
        }
        #[test] #[should_panic(InvalidBcd)] fn invalid(){let raw:[u8;3]=[69u8,35u8,16u8];let value:bcd<5>=bcd<5>::from(&raw);for d in value.digits_lsd(){break;}}
    "#;
    let mut p = aun_front::compile_str(0, src).unwrap_or_else(|e| panic!("{e:#?}"));
    let cfg = aun_ir::opt::OptConfig {
        keep_test_roots: true,
        ..Default::default()
    };
    aun_ir::opt::optimize_program_with_config(&mut p, &cfg);
    let mut interp = Interpreter::new();
    interp.check_overflow = false;
    for (name, result) in interp.run_tests(&p) {
        assert_eq!(result, TestOutcome::Passed, "{name}");
    }
}
}

#[cfg(test)]
mod bcd_fast_boundary_tests {
pub use super::*;
#[test]
fn packed_from_checks_all_bytes_once_and_owns_the_result(){
    let src=r#"
        pub fn low(x:u8)->u16{let bytes:[u8;1]=[x];let value:bcd<2>=bcd<2>::from(&bytes);value as u16}
        pub fn top(x:u8)->u16{let bytes:[u8;2]=[0u8,x];let value:bcd<3>=bcd<3>::from(&bytes);value as u16}
        #[test] fn owns(){let mut bytes:[u8;2]=[35u8,1u8];let value:bcd<3>=bcd<3>::from(&bytes);bytes[0u8]=255u8;assert!(value as u16==123u16);}
    "#;
    let raw=aun_front::compile_str(0,src).unwrap();
    for portable in [false,true]{let mut p=raw.clone();if portable{aun_ir::bcd::lower_portable(&mut p);}let cfg=aun_ir::opt::OptConfig{keep_test_roots:true,..Default::default()};aun_ir::opt::optimize_program_with_config(&mut p,&cfg);
        for (name,result) in Interpreter::new().run_tests(&p){assert_eq!(result,TestOutcome::Passed,"{name}");}
        for byte in 0..=255u8 {for (name,valid,expected) in [("low",byte&15<=9 && byte>>4<=9,u16::from(byte>>4)*10+u16::from(byte&15)),("top",byte<=9,u16::from(byte)*100)] {
            let fid=p.functions.iter().find(|f|f.name==name).unwrap().id;let result=Interpreter::new().exec_function(&p,fid,&[i64::from(byte)]);
            if valid{assert_eq!(result.unwrap(),Some(i64::from(expected)));}else{assert_eq!(result.unwrap_err().code,PanicCode::InvalidBcd);}
        }}
    }
}
#[test]
fn numeric_conversion_portable_signed_boundaries_all_precisions(){
    for n in 1..=16u8 {
        let mut src=String::new();for ty in ["i8","u8","i16","u16","i32","u32"]{src.push_str(&format!("pub fn cv_{ty}(x:{ty})->u32{{let value:bcd<{n}>=x as bcd<{n}>;{}value as u32}}",if n%2==1{format!("assert!(unsafe {{ mem_read_u8(addr_of(value)+%{}u16) }}<=9u8);",n/2)}else{String::new()}));}
        let raw=aun_front::compile_str(0,&src).unwrap();
        for portable in [false,true]{let mut p=raw.clone();if portable{aun_ir::bcd::lower_portable(&mut p);}aun_ir::opt::optimize_program(&mut p);aun_ir::verify::verify_program(&p).unwrap();
            for ty in ["i8","u8","i16","u16","i32","u32"]{let fid=p.functions.iter().find(|f|f.name==format!("cv_{ty}")).unwrap().id;
                for bits in [0u32,1,127,128,255,32767,32768,65535,0x7fff_ffff,0x8000_0000,u32::MAX]{let value=match ty{"i8"=>bits as i8 as i64,"u8"=>bits as u8 as i64,"i16"=>bits as i16 as i64,"u16"=>bits as u16 as i64,"i32"=>bits as i32 as i64,_=>i64::from(bits)};let mut interp=Interpreter::new();interp.check_overflow=false;let result=interp.exec_function(&p,fid,&[value]).unwrap();assert_eq!(result,Some(i64::from(value.rem_euclid(aun_ir::bcd::modulus(n) as i64) as u32)),"{ty} n={n} portable={portable} value={value}");}
            }
        }
    }
}

#[test]
fn issue105_machine_new_runs_parent_on_enter_top_down() {
    let src = r#"
        static mut LOG: u16;
        machine M {
            state Busy {
                y: u8,
                state Working { z: u8 };
                initial Working;
            };
            initial Busy;
            transitions {}
            on Busy { fn on_enter(&mut self) { LOG = LOG *% 10u16 +% 7u16; } }
            on Busy::Working { fn on_enter(&mut self) { LOG = LOG *% 10u16 +% 8u16; } }
        }
        #[test]
        fn new_runs_parents_first() {
            LOG = 0u16;
            let _m = M::new();
            assert!(LOG == 78u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn phase3_struct_defaults_update_and_zero_on_enter_interp() {
    let src = r#"
        enum Mode: u8 { Normal = 2, Hard = 5 }

        #[bits]
        struct Flags {
            active: bool = true,
            vol: u8 in 0..=7 = 4u8,
        }

        struct Pair { a: u8 = 1u8, b: u8 = 2u8, c: u8 = 3u8 }

        struct StageState {
            mode: Mode,
            hp: u8 = 7u8,
            flags: Flags,
            buf: [u8; 16],
        }

        machine Game {
            state A {};
            state B {
                #[zero_on_enter]
                static mut S: StageState;
            };
            initial A;
            transitions { A -> B; B -> A; }
            on A { fn go(&mut self) { goto B; } }
            on B {
                fn check(&mut self) -> u8 {
                    let ok: u8 = if S.mode == Mode::Normal && S.hp == 7u8 && S.flags.active && S.flags.vol == 4u8 && S.buf[15u8] == 0u8 { 1u8 } else { 0u8 };
                    S.hp = 99u8;
                    S.buf[15u8] = 88u8;
                    ok
                }
                fn back(&mut self) { goto A; }
            }
        }

        #[test]
        fn test_defaults_update_and_reset() {
            let mut p: Pair = Pair { .. };
            assert!(p.a == 1u8 && p.b == 2u8 && p.c == 3u8);
            // Self-update swapping fields must evaluate overrides before writing `p`
            p = Pair { a: p.b, b: p.a, ..p };
            assert!(p.a == 2u8 && p.b == 1u8 && p.c == 3u8);

            let f0 = Flags { .. };
            let f1 = Flags { active: false, ..f0 };
            assert!(!f1.active && f1.vol == 4u8);

            let mut st = StageState { hp: 20u8, .. };
            assert!(st.mode == Mode::Normal && st.hp == 20u8 && st.flags.active && st.flags.vol == 4u8 && st.buf[0u8] == 0u8);
            st.buf[5u8] = 42u8;
            st = StageState { .. };
            assert!(st.hp == 7u8 && st.buf[5u8] == 0u8);

            let mut g = Game::new();
            g.go();
            assert!(g.check() == 1u8);
            g.back();
            g.go();
            // Re-entering B re-applies zero_on_enter + non-zero defaults
            assert!(g.check() == 1u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue157_high_fixed_addr_does_not_truncate_refs_or_overflow_state_buffers() {
    let src = r#"
        static mut HI: [u8; 16] @ 0xF380u16;
        static mut BUF: [u8; 4096];
        static mut G: M;

        machine M {
            state Boot {};
            state Play {
                state System {
                    #[zero_on_enter]
                    static mut S1_PACK: [u8; 20000];
                };
                state Stage2 {
                    #[zero_on_enter]
                    static mut S2_PACK: [u8; 20000];
                };
                state Stage3 {
                    #[zero_on_enter]
                    static mut S3_PACK: [u8; 20000];
                };
                initial System;
            };
            initial Boot;
            transitions {
                Boot -> Play::System;
                Play::System -> Play::Stage2;
                Play::Stage2 -> Play::Stage3;
            }
            on Boot { fn enter_play(&mut self) { goto Play::System; } }
            on Play::System {
                fn touch(&mut self) { S1_PACK[19999u16] = 11u8; goto Play::Stage2; }
            }
            on Play::Stage2 {
                fn touch2(&mut self) -> u8 {
                    let z: u8 = S2_PACK[19999u16];
                    S2_PACK[19999u16] = 22u8;
                    goto Play::Stage3;
                    z
                }
            }
        }

        fn go() {
            match G {
                Boot(s) => s.goto(Play::System {}),
                Play::System(_) => {},
                Play::Stage2(_) => {},
                Play::Stage3(_) => {},
            }
        }

        #[test]
        fn repro_ref_truncation() {
            HI[0u8] = 7u8;
            BUF[0u8] = 9u8;
            G = M::new();
            go();
            assert!(is_state!(G, M::Play::System));
            assert!(HI[0u8] == 7u8 && BUF[0u8] == 9u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue168_array_equality_in_aun_test() {
    let src = r#"
        static mut M: [u8; 4] = [0x42u8, 0x38u8, 0x38u8, 0x54u8];
        static mut BIG_A: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];
        static mut BIG_B: [u8; 12] = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8, 11u8, 12u8];

        #[test]
        fn test_array_eq() {
            assert!(M == [0x42u8, 0x38u8, 0x38u8, 0x54u8]);
            assert!(M != [0x42u8, 0x38u8, 0x38u8, 0x00u8]);
            assert!(BIG_A == BIG_B);
            M[1] = 0xFFu8;
            assert!(M != [0x42u8, 0x38u8, 0x38u8, 0x54u8]);
            let eq: bool = M == [0x42u8, 0xFFu8, 0x38u8, 0x54u8];
            assert!(eq);
            BIG_B[11] = 99u8;
            assert!(BIG_A != BIG_B);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue115_subslice_interp() {
    let src = r#"
        const MSG: [u8; 8] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8];
        static mut BUF: [u8; 6];

        fn sum(s: &const [u8]) -> u16 {
            let mut acc: u16 = 0u16;
            for i in 0u16..s.len() { acc = acc +% (s[i] as u16); }
            acc
        }

        fn inc_slice(s: &mut [u8]) {
            for i in 0u16..s.len() { s[i] = s[i] +% 1u8; }
        }

        #[test]
        fn test_subslice() {
            assert!(sum(&MSG[2..5]) == 120u16);
            assert!(sum(&MSG[2..=4]) == 120u16);
            assert!(sum(&MSG[..3]) == 60u16);
            assert!(sum(&MSG[6..]) == 150u16);
            let sub: &const [u8] = &MSG[1..6];
            assert!(sum(&sub[1..4]) == 120u16);
            let a: u8 = 2u8;
            let b: u8 = 5u8;
            assert!(sum(&MSG[a..b]) == 120u16);
            inc_slice(&mut BUF[1..4]);
            assert!(BUF[0] == 0u8 && BUF[1] == 1u8 && BUF[3] == 1u8 && BUF[4] == 0u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue173_struct_lit_keeps_self_field_and_update_in_place() {
    let src = r#"
        struct Relics {
            counts: [u8; 10],
            hits: u8,
            cd: u8,
            warp: u8,
            icd: u16,
            bx: u8,
            by: u16,
            chakra: [u8; 3],
            parry: [u8; 2],
            draft: u8,
            last: u8,
            active: u8,
            deck: u8,
            pend: u8,
        }
        static mut R: Relics;

        #[inline(never)]
        fn reset_keep_counts() {
            R = Relics { counts: R.counts, .. };
            R.active = 0xFFu8;
        }

        #[inline(never)]
        fn update_self_base() {
            R = Relics { hits: 7u8, last: 3u8, ..R };
        }

        #[test]
        fn test_keep_counts() {
            R.counts = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];
            R.hits = 5u8;
            R.last = 9u8;
            reset_keep_counts();
            assert!(R.counts[0] == 1u8 && R.counts[9] == 10u8);
            assert!(R.hits == 0u8 && R.last == 0u8 && R.active == 0xFFu8);
            update_self_base();
            assert!(R.counts[0] == 1u8 && R.counts[9] == 10u8);
            assert!(R.hits == 7u8 && R.last == 3u8 && R.active == 0xFFu8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue169_typed_fn_ptr_struct_and_volatile_ref_interp() {
    let src = r#"
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        type AddFn = extern "asm" fn(a: u8 in A, b: u8 in E) -> u8 in A clobbers(AF, BC, DE, HL);

        struct ClearTallyApi {
            sfx_play: SfxPlayFn,
            add_fn: AddFn,
            vblank: &volatile u8,
            ctrl: &mut volatile u8,
        }

        static mut SFX_LOG: u8 = 0u8;
        static volatile mut VBLANK_FLAG: u8 = 0u8;
        static volatile mut CTRL_REG: u8 = 0u8;

        fn mock_sfx(id: u8) {
            SFX_LOG = SFX_LOG +% id;
        }

        fn mock_add(a: u8, b: u8) -> u8 {
            a +% b
        }

        fn run_tally(api: &ClearTallyApi) -> u8 {
            api.sfx_play(10u8);
            api.sfx_play(5u8);
            api.ctrl.write(0x33u8);
            let sum: u8 = api.add_fn(api.vblank.read(), 20u8);
            sum
        }

        #[test]
        fn test_api_table() {
            SFX_LOG = 0u8;
            VBLANK_FLAG = 7u8;
            CTRL_REG = 0u8;
            let api: ClearTallyApi = ClearTallyApi {
                sfx_play: mock_sfx,
                add_fn: mock_add,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            };
            let r: u8 = run_tally(&api);
            assert!(r == 27u8);
            assert!(SFX_LOG == 15u8);
            assert!(CTRL_REG == 0x33u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue114_fixed_rounding_trunc_vs_floor_interp() {
    let src = r#"
        fn mul_floor(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[fixed_rounding(trunc)]
        fn mul_trunc(a: q8_8, b: q8_8) -> q8_8 {
            a *% b
        }

        #[test]
        fn test_rounding() {
            // raw(-1) * raw(128) = -128 -> floor: -1 (0xFFFF), trunc: 0
            let neg_lsb: q8_8 = (-1i16) as q8_8;
            let half: q8_8 = 0.5q8_8;
            // Wait: (-1i16) as q8_8 is -1.0 (-256). Use -1.0 * 0.5 = -0.5 (-128) and (-0.5) * (1/256):
            let neg_half: q8_8 = -0.5q8_8;
            let tiny: q8_8 = 0.004q8_8; // raw = 1
            let _ = neg_lsb;
            let _ = half;
            let fl: i16 = mul_floor(neg_half, tiny).raw();
            let tr: i16 = mul_trunc(neg_half, tiny).raw();
            assert!(fl == -1i16);
            assert!(tr == 0i16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue103_soa_pool_alloc_iter_get_and_free_interp() {
    let src = r#"
        struct Bullet {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[layout(soa, align(256))]
        static mut BULLETS: Pool<Bullet, 8>;

        #[test]
        fn test_soa_pool() {
            let h0: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 10u8, y: 20u8, vx: 3u8 });
            let h1: Handle<Bullet> = BULLETS.alloc_or_panic(Bullet { x: 40u8, y: 50u8, vx: 5u8 });
            for b in BULLETS.iter_mut() {
                b.x = b.x +% b.vx;
            }
            assert!(BULLETS.get(h0).x == 13u8);
            assert!(BULLETS.get(h1).x == 45u8);
            BULLETS.get_mut(h0).y = 99u8;
            assert!(BULLETS.get(h0).y == 99u8);
            BULLETS.free(h0);
            let mut sum: u8 = 0u8;
            for h in BULLETS.iter_handles() {
                sum = sum +% BULLETS.get(h).x;
            }
            assert!(sum == 45u8);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let results = Interpreter::new().run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
}

#[test]
fn issue130_recursion_budget_enforced_and_profiled_interp() {
    let src = r#"
        #[reentrant(max_depth = 4)]
        fn count_down(n: u8) -> u16 {
            if !recursion_budget_ok() {
                return 0xFFFFu16;
            }
            if n == 0u8 {
                return 0u16;
            }
            let sub: u16 = count_down(n -% 1u8);
            if sub == 0xFFFFu16 {
                return 0xFFFFu16;
            }
            sub +% (n as u16)
        }

        #[test]
        fn test_budget_ok_and_exhausted() {
            // Depth 4 fits within max_depth = 4: 3 + 2 + 1 + 0 = 6.
            assert!(count_down(3u8) == 6u16);
            // Depth 6 exceeds max_depth = 4 -> returns fallback sentinel cleanly.
            assert!(count_down(5u8) == 0xFFFFu16);
            // Counter must have unwound back to 0 so subsequent calls succeed.
            assert!(count_down(3u8) == 6u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let mut interp = Interpreter::new();
    let results = interp.run_tests(&prog);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, TestOutcome::Passed, "{:?}", results);
    assert_eq!(
        interp.observed_max_recursion_depth.get("count_down").copied(),
        Some(5),
        "4 active frames + 1 rejected entry frame must be profiled"
    );
}
}
