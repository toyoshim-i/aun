//! Runtime checks, their removal when a value is proven, and cycle/stack budgets.

use super::*;

#[test]
fn z80_e2e_issue96_assert_facts_require_retained_checks() {
    let src = r#"
        static mut TOUCH:u8;
        pub fn masked(x:u16)->u16 { assert!(x < 16u16); x & 15u16 }
        pub fn across(x:u16)->u16 {
            assert!(x < 16u16);
            if (x & 1u16) == 0u16 { TOUCH=TOUCH+%1u8; }
            x % 16u16
        }
        pub fn changed(x:u16)->u16 {
            let mut y:u16=x;
            assert!(y < 16u16);
            y=y+%32u16;
            y & 15u16
        }
        pub fn before(x:u16)->u16 {
            let prior:u16=x & 15u16;
            assert!(x < 16u16);
            prior
        }
    "#;
    let p = aun_front::compile_str(0, src).unwrap();
    for enabled in [false, true] {
        let mut opt = p.clone();
        let mut config = aun_ir::opt::OptConfig::z80();
        config.assertions_enabled = enabled;
        aun_ir::opt::optimize_program_with_config(&mut opt, &config);
        aun_ir::verify::verify_program(&opt).unwrap();
        for name in ["masked", "across", "changed", "before"] {
            let f = opt.functions.iter().find(|f| f.name == name).unwrap();
            let consts: std::collections::HashMap<_, _> = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter_map(|i| {
                    if let aun_ir::IrInst::ConstInt { dst, val, .. } = i {
                        Some((*dst, *val))
                    } else {
                        None
                    }
                })
                .collect();
            let mask = f.blocks.iter().flat_map(|b| &b.insts).any(|i| match i {
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::BitAnd,
                    lhs,
                    rhs,
                    ..
                } => consts.get(lhs) == Some(&15) || consts.get(rhs) == Some(&15),
                aun_ir::IrInst::BinOp {
                    op: aun_ir::IrBinOp::Rem,
                    rhs,
                    ..
                } => consts.get(rhs) == Some(&16),
                _ => false,
            });
            // `across` still has its unrelated parity mask. `changed` refers to
            // a new value, and `before` precedes the assertion in the same BB.
            if name == "masked" || name == "across" {
                assert_eq!(mask, !enabled);
            }
            if name == "changed" || name == "before" {
                assert!(mask, "{name}: {f:#?}");
            }
            assert!(
                f.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i, aun_ir::IrInst::Assert { .. }))
            );
        }
    }
    let mut debug_no_checks = CompileOptions::debug();
    debug_no_checks.check_bounds = false;
    debug_no_checks.check_overflow = false;
    let mut release_overflow = CompileOptions::release();
    release_overflow.check_overflow = true;
    let single = aun_front::compile_str(
        0,
        "pub fn masked(x:u16)->u16 { assert!(x < 16u16); x & 15u16 }",
    )
    .unwrap();
    for opts in [
        CompileOptions::debug(),
        debug_no_checks,
        CompileOptions::release(),
        release_overflow,
    ] {
        let checks = !opts.release;
        let out = aun_z80::compile_z80_with_options(&p, &[], opts.clone()).unwrap();
        let (sdas, _, _) = aun_z80::compile_z80_sdasz80("assert_facts", &single, opts).unwrap();
        let masked = &sdas[sdas.find("\nmasked:").unwrap()..];
        let masked = &masked[..masked.find("\n\n").unwrap_or(masked.len())];
        assert!(
            !masked.contains("and #0x0F"),
            "assert!(x < 16u16) must fold x & 15u16 in both debug and release (checks={checks}):\n{masked}"
        );
        for name in ["masked", "across", "changed", "before"] {
            for x in (0..=255u16).chain([256, 1023, 32767, 65535]) {
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                cpu.ram
                    [out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                    .copy_from_slice(&out.resident_bin);
                if checks && x >= 16 {
                    cpu.sp = 0xF000;
                    cpu.push16(0xFFFF);
                    cpu.set_hl(x);
                    cpu.pc = out.symbols[name];
                    while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                        assert!(cpu.steps < 100_000);
                        cpu.step(&mut hal);
                    }
                    assert!(!cpu.halted, "{name}({x}) must trap");
                    assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
                } else if !checks && x >= 16 && (name == "masked" || name == "across") {
                    // Release treats `assert!(x < 16u16)` as an optimization assumption;
                    // out-of-contract inputs are outside the asserted domain.
                    continue;
                } else {
                    cpu.call(&mut hal, out.symbols[name], x, 100_000);
                    assert_eq!(cpu.hl(), x & 15, "{name}({x}) checks={checks}");
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue136_proven_enum_params_drop_invalid_enum_trap() {
    let proven_src = r#"
        pub enum Tier : u8 { Minor = 0, Major = 1, Rare = 2 }
        static mut OUT: u8 = 0u8;

        #[inline(never)]
        fn reward(tier: Tier, v: u8) {
            let k: u8 = match tier {
                Tier::Rare => 7u8,
                Tier::Major => v & 1u8,
                Tier::Minor => 0u8,
            };
            OUT = OUT +% k;
        }

        #[inline(never)]
        fn mid(tier: Tier, v: u8) {
            reward(tier, v);
        }

        pub fn a(v: u8) { reward(Tier::Minor, v); }
        pub fn b(v: u8) { mid(Tier::Major, v); }
        pub fn c(v: u8) { mid(Tier::Rare, v); }
        pub fn main() -> u8 {
            OUT = 0u8;
            a(1u8);
            b(3u8);
            c(2u8);
            OUT
        }
    "#;
    let prog = aun_front::compile_str(0, proven_src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");
    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "private enum param proven across all callers should drop InvalidEnum trap:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["main"], 0, 50_000);
    // 0 + (3 & 1) + 7 = 8
    assert_eq!(cpu.a, 8);

    // A public callee (or a private callee passed an unproven value) must keep the trap.
    let unproven_src = r#"
        pub enum Tier : u8 { Minor = 0, Major = 1, Rare = 2 }
        static mut OUT: u8 = 0u8;

        #[inline(never)]
        pub fn reward_pub(tier: Tier, v: u8) {
            let k: u8 = match tier {
                Tier::Rare => 7u8,
                Tier::Major => v & 1u8,
                Tier::Minor => 0u8,
            };
            OUT = OUT +% k;
        }

        pub fn main() {
            reward_pub(Tier::Minor, 1u8);
        }
    "#;
    let prog2 = aun_front::compile_str(0, unproven_src).expect("front2");
    let out2 = aun_z80::compile_z80_with_options(&prog2, &[], CompileOptions::release())
        .expect("compile_z80 2");
    assert!(
        out2.asm_listing.contains("__aun_panic"),
        "public enum param must retain InvalidEnum trap:\n{}",
        out2.asm_listing
    );
}

#[test]
fn z80_e2e_issue130_enforced_recursion_budget_and_partial_stack_analysis() {
    // 1. Enforced recursion budget: proves a finite stack bound with zero unknowns/assumptions
    //    and enforces max_depth at runtime on Z80.
    let bounded_src = r#"
        static mut ACC: u8 = 0u8;

        #[reentrant(max_depth = 4)]
        fn step_down(n: u8) -> u8 {
            if !recursion_budget_ok() {
                return 0xEEu8;
            }
            if n == 0u8 {
                return ACC;
            }
            ACC = ACC +% 1u8;
            step_down(n -% 1u8)
        }

        pub fn main() -> u16 {
            ACC = 0u8;
            let a: u8 = step_down(3u8);
            let b: u8 = step_down(6u8);
            ACC = 10u8;
            let c: u8 = step_down(2u8);
            // a == 3 (fits in depth 4), b == 0xEE (rejected at depth 5), c == 12 (counter unwound)
            if b != 0xEEu8 {
                return 0xBAD0u16;
            }
            return ((a as u16) << 8u16) | (c as u16);
        }
    "#;
    let prog = aun_front::compile_str(0, bounded_src).expect("front compile bounded");
    let out = compile_z80(&prog).expect("z80 compile bounded");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "enforced #[reentrant(max_depth = 4)] must yield a proven stack bound, unknowns: {:?}",
        out.stack_analysis.unknowns
    );
    assert!(
        out.stack_analysis.assumptions.is_empty(),
        "enforced recursion budget is compiler-enforced, not an unchecked assumption: {:?}",
        out.stack_analysis.assumptions
    );
    assert!(
        out.stack_analysis
            .enforced_recursions
            .iter()
            .any(|r| r.symbol == "step_down" && r.max_depth == 4 && r.per_frame_bytes >= 2),
        "expected enforced recursion record for step_down, got: {:?}",
        out.stack_analysis.enforced_recursions
    );
    assert!(
        out.stack_analysis
            .function_local_bounds
            .contains_key("step_down"),
        "expected local stack bound for step_down"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(
            cpu.steps < 50_000,
            "Z80 timeout on #130:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x030C,
        "Z80 mismatch on #130:\n{}",
        out.asm_listing
    );

    // 2. Unbounded recursion: remains unknown, but partial stack analysis still reports
    //    per-function local max stack bytes.
    let unbounded_src = r#"
        #[reentrant]
        fn walk_unbounded(n: u8) -> u8 {
            if n == 0u8 {
                return 0u8;
            }
            walk_unbounded(n -% 1u8) +% 1u8
        }

        pub fn main() -> u8 {
            walk_unbounded(3u8)
        }
    "#;
    let uprog = aun_front::compile_str(0, unbounded_src).expect("front compile unbounded");
    let uout = compile_z80(&uprog).expect("z80 compile unbounded");
    assert!(uout.stack_analysis.max_stack_bytes.is_none());
    assert!(
        uout.stack_analysis
            .unknowns
            .iter()
            .any(|u| u.symbol == "walk_unbounded" && u.reason.contains("recursively")),
        "expected recursion unknown, got: {:?}",
        uout.stack_analysis.unknowns
    );
    assert!(
        uout.stack_analysis
            .function_local_bounds
            .contains_key("walk_unbounded"),
        "partial stack analysis must still report local bound for walk_unbounded"
    );
}

#[test]
fn z80_e2e_issue182_release_strips_dead_param_range_check() {
    let src = r#"
        static mut ARR: [u8; 3] = [0u8, 0u8, 0u8];
        pub fn hit(tidx: u8, bi: u8 in 0..=2) {
            if bi < 3u8 {
                ARR[bi] = tidx;
            }
        }
        pub fn noop(_tidx: u8, _bi: u8 in 0..=2) {}
        pub fn main() -> u8 {
            hit(0x42u8, 1u8);
            noop(0u8, 2u8);
            ARR[1]
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #182");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #182");

    // Extract asm bodies of `hit` and `noop`.
    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in out.asm_listing.lines() {
            if line == format!("{name}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    let hit_asm = extract_fn("hit");
    assert!(
        !hit_asm.contains("cp 0x03") && !hit_asm.contains("cp 3"),
        "issue #182: release build should not emit dead `cp 0x03` range check in `hit`:\n{hit_asm}"
    );
    let noop_asm = extract_fn("noop");
    let noop_insts: Vec<&str> = noop_asm
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        noop_insts,
        vec!["ret"],
        "issue #182: empty fn with ranged param should compile to just `ret` in release:\n{noop_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let main_addr = *out.symbols.get("main").expect("main symbol");
    cpu.pc = main_addr;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76); // HALT return
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 10_000, "Z80 timeout on #182");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0x42, "hit(0x42, 1) must write ARR[1]");
}

#[test]
fn issue738_mdxnt_bits_enum_match_and_noreturn_panic_stack_depth() {
    // 1. Mirrors mdxnt_drv.aun (#738): `#[bits]` enum inside a struct array with u16 fields,
    //    nested `[u8; 4]` arrays, `#[isr_entry]`, constant-index `&mut S_CH[6]`, `if/else`
    //    enum assignment, and a local `let ch: &Ch = &S_CH[idx];` binding.
    let src = r#"
        target pc88 : z80 {
            space Rom @ 0x0000..0x7FFF;
            space Ram @ 0xC000..0xEFFF;
            stack Stack @ 0xF000..0xF0FF;
        }
        enum EnvPhase: u8 { Off = 0u8, Atk = 1u8, Dec = 2u8, Sus = 3u8, Rel = 4u8 }
        #[bits]
        struct ChFlags {
            env_phase: EnvPhase,
            active: bool,
        }
        struct Ch {
            flags: ChFlags,
            ptr: u16,
            tl: [u8; 4],
            lvl: u8,
        }
        static mut S_CH: [Ch; 8];

        #[inline(never)]
        fn read_ptr(c: &Ch) -> u16 { c.ptr }

        #[inline(never)]
        fn ch_reset(c: &mut Ch, off: u16) {
            c.flags = ChFlags { active: off != 0u16, env_phase: EnvPhase::Off };
            c.ptr = off;
            for i in 0u8..4u8 { c.tl[i] = 0u8; }
        }

        #[inline(never)]
        fn step_env(c: &mut Ch, cond: bool) {
            let phase: EnvPhase = c.flags.env_phase;
            match phase {
                EnvPhase::Off => {}
                EnvPhase::Atk => {
                    c.flags.env_phase = if cond { EnvPhase::Dec } else { EnvPhase::Sus };
                }
                EnvPhase::Dec => { c.flags.env_phase = EnvPhase::Sus; }
                EnvPhase::Sus => { c.flags.env_phase = EnvPhase::Rel; }
                EnvPhase::Rel => { c.flags.env_phase = EnvPhase::Off; }
            }
        }

        #[isr_entry]
        pub fn isr_tb() {
            let idx: u8 = io_in(1u8) & 7u8;
            let ch: &Ch = &S_CH[idx];
            io_out(2u8, read_ptr(ch) as u8);
            step_env(&mut S_CH[idx], io_in(3u8) != 0u8);
        }

        pub fn main() {
            ch_reset(&mut S_CH[6], 0x1234u16);
            S_CH[6].flags.env_phase = EnvPhase::Atk;
            let i: u8 = io_in(4u8) & 7u8;
            ch_reset(&mut S_CH[i], 0u16);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #738");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #738");
    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "issue #738: exhaustive bits-enum match in struct array must not keep __aun_panic:\n{}",
        out.asm_listing
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #738: stack analysis must resolve a finite bound: {:?}",
        out.stack_analysis.unknowns
    );

    // 2. Even when a legitimate `__aun_panic` site remains and a custom `__aun_panic` handler
    //    pops/adjusts the return address (looking like inline-arg skipping), stack analysis
    //    must treat `__aun_panic` as noreturn instead of giving up on the enclosing function.
    let src_panic = r#"
        target pc88 : z80 {
            space Rom @ 0x0000..0x7FFF;
            space Ram @ 0xC000..0xEFFF;
            stack Stack @ 0xF000..0xF0FF;
        }
        pub fn main() {
            let x: u8 = io_in(1u8);
            assert!(x < 10u8);
            io_out(2u8, x);
        }
    "#;
    let prog_p = aun_front::compile_str(0, src_panic).expect("front #738 panic");
    let handler = "__aun_panic:\n    pop hl\n    ld de, 5\n    add hl, de\n    jp (hl)\n";
    let out_p = aun_z80::compile_z80_with_options(&prog_p, &[handler], CompileOptions::debug())
        .expect("z80 #738 panic");
    assert!(
        !out_p
            .stack_analysis
            .unknowns
            .iter()
            .any(|u| u.reason.contains("inline argument")),
        "issue #738: __aun_panic must be treated as noreturn by stack analysis, got: {:?}",
        out_p.stack_analysis.unknowns
    );
}

#[test]
fn z80_e2e_issue87_budget_bounds_compiler_generated_loops() {
    // (label, per-site declarations, body). `@` is the site number. With four identical sites
    // the outliner moves the loop counter setup into a shared helper; a single site keeps it.
    let cases: &[(&str, &str, &str)] = &[
        (
            "u16 mul",
            "static mut A@: u16 = 0u16; static mut B@: u16 = 0u16;",
            "A@ = A@ *% B@;",
        ),
        (
            "u16 x u8 mul",
            "static mut A@: u16 = 0u16; static mut B@: u8 = 0u8; static mut R@: u32 = 0u32;",
            "R@ = (A@ as u32) *% (B@ as u32);",
        ),
        (
            "fixed div, frac 5",
            "static mut A@: fixed<i16, 5> = 1.0;",
            "A@ = A@ / A@;",
        ),
        (
            "fixed div, frac 11",
            "static mut A@: fixed<i16, 11> = 1.0;",
            "A@ = A@ / A@;",
        ),
        (
            "u32 shl 13",
            "static mut A@: u32 = 0u32;",
            "A@ = A@ << 13u32;",
        ),
        (
            "u8 shl variable",
            "static mut A@: u8 = 0u8; static mut N@: u8 = 0u8;",
            "A@ = A@ << N@;",
        ),
        (
            "u16 shr variable",
            "static mut A@: u16 = 0u16; static mut N@: u16 = 0u16;",
            "A@ = A@ >> N@;",
        ),
        (
            "u32 shl variable",
            "static mut A@: u32 = 0u32; static mut N@: u32 = 0u32;",
            "A@ = A@ << N@;",
        ),
    ];
    let source = |decls: &str, body: &str, sites: usize| -> String {
        let mut src = String::new();
        for i in 1..=sites {
            src.push_str(&format!(
                "{}\n#[inline(never)]\n#[budget(60000T)]\nfn f{i}() {{ {} }}\n",
                decls.replace('@', &i.to_string()),
                body.replace('@', &i.to_string())
            ));
        }
        let calls: String = (1..=sites).map(|i| format!("f{i}(); ")).collect();
        src.push_str(&format!("pub fn main() {{ {calls}}}\n"));
        src
    };
    for &(label, decls, body) in cases {
        let prog = aun_front::compile_str(0, &source(decls, body, 4)).expect("front");
        let single = aun_front::compile_str(0, &source(decls, body, 1)).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // All-ones operands: every multiplier bit set, and the largest shift count.
            for g in &out.globals {
                for i in 0..g.size {
                    cpu.write8(g.addr + i, 0xFF);
                }
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f1"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: {label} [{mode}]");
                cpu.step(&mut hal);
            }
            // The trailing HALT sentinel is not part of `f1`.
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f1"]);
            assert!(
                measured <= bound,
                "{label} [{mode}]: measured {measured} T > bound {bound} T"
            );
            // Outlining may only add its own call and return overhead to the bound.
            let (_, single_opts) = [
                ("debug", CompileOptions::debug()),
                ("release", CompileOptions::release()),
            ]
            .into_iter()
            .find(|(m, _)| *m == mode)
            .unwrap();
            let one = aun_z80::compile_z80_with_options(&single, &[], single_opts)
                .unwrap_or_else(|e| panic!("{label} [{mode}] single: {e}"));
            let one_bound = u64::from(one.fn_wcet_tstates["f1"]);
            // Debug arithmetic guards add further outlining opportunities and calls.
            let outline_allowance = if mode == "debug" { 600 } else { 120 };
            assert!(
                bound >= one_bound && bound <= one_bound + outline_allowance,
                "{label} [{mode}]: bound {bound} T with shared helpers, {one_bound} T without"
            );
        }
    }
}

#[test]
fn z80_e2e_issue87_budget_bounds_pool_scan_loops() {
    // Capacities on both sides of the single-byte bitmap specialization.
    for cap in [4u16, 8, 16, 20] {
        let src = format!(
            "struct E {{ v: u8 }}\nstatic mut P: Pool<E, {cap}>;\n\
             #[inline(never)]\n#[budget(60000T)]\n\
             fn f() {{ let h: Handle<E> = P.alloc(E {{ v: 1u8 }}); {{ let e: &mut E = P.get_mut(h); e.v = 2u8; }} P.free(h); }}\n\
             pub fn main() {{ f(); }}\n"
        );
        let prog = aun_front::compile_str(0, &src).expect("front");
        for (mode, opts) in [
            ("debug", CompileOptions::debug()),
            ("release", CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("cap {cap} [{mode}]: {e}"));
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            // Every slot but the last is taken, so the scan runs its full length. The alive
            // bitmap follows the `cap` one-byte elements.
            let pool = out.globals.iter().find(|g| g.name == "P").unwrap().addr;
            for slot in 0..cap - 1 {
                let byte = pool + cap + slot / 8;
                let v = cpu.ram[byte as usize] | (1 << (slot % 8));
                cpu.write8(byte, v);
            }
            cpu.sp = 0xF000;
            cpu.write8(0xFFFF, 0x76);
            cpu.push16(0xFFFF);
            cpu.pc = out.symbols["f"];
            while !cpu.halted {
                assert!(cpu.steps < 100_000, "timeout: cap {cap} [{mode}]");
                cpu.step(&mut hal);
            }
            assert_eq!(cpu.sp, 0xF000, "stack imbalance: cap {cap} [{mode}]");
            assert_eq!(
                cpu.ram[(pool + cap - 1) as usize],
                2,
                "last slot not used: cap {cap} [{mode}]"
            );
            let measured = cpu.tstates - 4;
            let bound = u64::from(out.fn_wcet_tstates["f"]);
            assert!(
                measured <= bound,
                "cap {cap} [{mode}]: measured {measured} T > bound {bound} T"
            );
            // Loose upper limit: catches a scan bounded far above the capacity.
            assert!(
                bound <= measured * 2,
                "cap {cap} [{mode}]: bound {bound} T is far above the measured {measured} T"
            );
        }
    }
}

#[test]
fn z80_e2e_issue82_rejects_unimplemented_fixed32_mul_and_div() {
    for base in ["i32", "u32"] {
        for frac in [1, 16, 31] {
            for op in ["*", "*%", "*|", "/"] {
                for rhs in ["B", "0.0"] {
                    let src = format!(
                        "static mut A: fixed<{base}, {frac}> = 0.0; static mut B: fixed<{base}, {frac}> = 0.0; pub fn main() {{ A = A {op} {rhs}; }}"
                    );
                    let prog = aun_front::compile_str(0, &src).expect("front");
                    for opts in [CompileOptions::debug(), CompileOptions::release()] {
                        let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone())
                            .unwrap_err();
                        let sdas_err = compile_z80_sdasz80("fixed32", &prog, opts).unwrap_err();
                        for err in [bin_err, sdas_err] {
                            assert!(err.contains("64-bit intermediate is required"), "{err}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_arithmetic_traps_match_wide_integer_model() {
    // Exercise dynamic operands so neither constant folding nor host evaluation
    // can hide target checks. Record traps before running the panic handler.
    for (ty, zero, bytes, signed, frac) in [
        ("u8", "0u8", 1usize, false, 0u32),
        ("i8", "0i8", 1, true, 0),
        ("u16", "0u16", 2, false, 0),
        ("i16", "0i16", 2, true, 0),
        ("u32", "0u32", 4, false, 0),
        ("i32", "0i32", 4, true, 0),
        ("fixed<u8, 4>", "0.0", 1, false, 4),
        ("fixed<i8, 4>", "0.0", 1, true, 4),
        ("fixed<u16, 8>", "0.0", 2, false, 8),
        ("fixed<i16, 8>", "0.0", 2, true, 8),
        ("fixed<u32, 16>", "0.0", 4, false, 16),
        ("fixed<i32, 16>", "0.0", 4, true, 16),
    ] {
        let bits = bytes * 8;
        let min = if signed { -(1i64 << (bits - 1)) } else { 0 };
        let max = if signed {
            (1i64 << (bits - 1)) - 1
        } else {
            (1i64 << bits) - 1
        };
        let mut values = vec![
            min,
            min + 1,
            max,
            max - 1,
            0,
            1,
            2,
            3,
            7,
            8,
            15,
            16,
            31,
            32,
            63,
            64,
            100,
        ];
        if bytes > 1 {
            values.extend([255, 256, 257]);
        }
        if signed {
            values.extend([-1, -2, -3, -7, -16]);
        }
        values.retain(|&v| v >= min && v <= max);
        values.sort_unstable();
        values.dedup();
        let mut ops = vec!["+", "-", "*", "/", "%", "<<", ">>"];
        if bytes == 4 && frac > 0 {
            ops.retain(|op| !["*", "/"].contains(op));
        }
        // Fixed-point shift counts are not part of the source language.
        if frac > 0 {
            ops.retain(|op| !["<<", ">>", "%"].contains(op));
        }
        let mut src = format!(
            "static mut A: {ty} = {zero}; static mut B: {ty} = {zero}; static mut R: {ty} = {zero};\n"
        );
        for (i, op) in ops.iter().enumerate() {
            src.push_str(&format!("pub fn op{i}() {{ R = A {op} B; }}\n"));
        }
        if signed {
            src.push_str("pub fn neg() { R = -A; }\n");
        }
        let prog = aun_front::compile_str(0, &src).expect("front");
        for opts in [
            CompileOptions::debug(),
            CompileOptions {
                check_overflow: true,
                ..CompileOptions::release()
            },
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
                .unwrap_or_else(|e| panic!("{ty}: {e}"));
            let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            let mut run = |entry: &str, a: i64, b: i64| -> (Option<u8>, i64) {
                for (name, value) in [("A", a), ("B", b)] {
                    for i in 0..bytes {
                        cpu.write8(addr(name) + i as u16, (value >> (i * 8)) as u8);
                    }
                }
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols[entry];
                cpu.halted = false;
                let start = cpu.steps;
                let mut min_sp = cpu.sp;
                while !cpu.halted && cpu.pc != out.symbols["__aun_panic"] {
                    assert!(cpu.steps - start < 100_000, "{ty} {entry} timeout");
                    cpu.step(&mut hal);
                    if !cpu.halted {
                        min_sp = min_sp.min(cpu.sp);
                    }
                }
                assert!(
                    0xF000 - min_sp
                        <= out
                            .max_stack_bytes
                            .expect("complete final-code stack bound"),
                    "{ty} {entry}: checks exceed static stack bound"
                );
                let trap = (!cpu.halted).then_some(cpu.a);
                if trap.is_some() {
                    let f = prog.functions.iter().find(|f| f.name == entry).unwrap();
                    let site = f
                        .blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .find_map(|i| match i {
                            aun_ir::IrInst::BinOp { site_id, .. }
                            | aun_ir::IrInst::UnOp { site_id, .. } => Some(*site_id),
                            _ => None,
                        })
                        .unwrap();
                    assert_eq!(cpu.hl(), site, "{ty} {entry}: panic site");
                }
                let mut result = 0i64;
                for i in 0..bytes {
                    result |= i64::from(cpu.read8(addr("R") + i as u16)) << (8 * i);
                }
                if signed && result & (1i64 << (bits - 1)) != 0 {
                    result -= 1i64 << bits;
                }
                (trap, result)
            };
            for (i, &op) in ops.iter().enumerate() {
                for &a in &values {
                    for &b in &values {
                        let raw = match op {
                            "+" => Some(a as i128 + b as i128),
                            "-" => Some(a as i128 - b as i128),
                            "*" => Some((a as i128 * b as i128) >> frac),
                            "/" if b != 0 => Some(((a as i128) << frac) / b as i128),
                            "%" if b != 0 => Some(a as i128 % b as i128),
                            _ => None,
                        };
                        let trap = if ["/", "%"].contains(&op) && b == 0 {
                            Some(5)
                        } else if ["<<", ">>"].contains(&op) {
                            if b < 0 || b >= bits as i64 {
                                Some(4)
                            } else {
                                None
                            }
                        } else if raw.is_some_and(|r| r < min as i128 || r > max as i128) {
                            Some(4)
                        } else {
                            None
                        };
                        let (actual, result) = run(&format!("op{i}"), a, b);
                        assert_eq!(actual, trap, "{ty}: {a} {op} {b}");
                        if trap.is_none() {
                            let r = raw.unwrap_or_else(|| {
                                if op == "<<" {
                                    (a as i128) << b
                                } else {
                                    (a as i128) >> b
                                }
                            });
                            let mut expected = (r & ((1i128 << bits) - 1)) as i64;
                            if signed && expected & (1i64 << (bits - 1)) != 0 {
                                expected -= 1i64 << bits;
                            }
                            assert_eq!(result, expected, "{ty}: {a} {op} {b}\n{}", out.asm_listing);
                        }
                    }
                }
            }
            if signed {
                for &a in &values {
                    let (actual, result) = run("neg", a, 0);
                    assert_eq!(
                        actual,
                        if a == min { Some(4) } else { None },
                        "{ty}: -({a})"
                    );
                    if a != min {
                        assert_eq!(result, -a);
                    }
                }
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_constant_operands_and_wrapping_modes() {
    for (ty, min, max, bytes, signed) in [
        ("u8", 0i64, 255i64, 1, false),
        ("i8", -128, 127, 1, true),
        ("u16", 0, 65535, 2, false),
        ("i16", -32768, 32767, 2, true),
        ("u32", 0, 4294967295, 4, false),
        ("i32", -2147483648, 2147483647, 4, true),
    ] {
        let source = format!(
            r#"
            static mut A: {ty} = 0{ty}; static mut R: {ty} = 0{ty};
            pub fn inc() {{ R = A + 1{ty}; }}
            pub fn dec() {{ R = A - 1{ty}; }}
            pub fn mul() {{ R = A * 2{ty}; }}
            pub fn zero_div() {{ R = A / 0{ty}; }}
            pub fn shift() {{ R = A << {bits}{ty}; }}
            pub fn constant_shift() {{ R = 1{ty} << {bits}{ty}; }}
            pub fn wrap() {{ R = A +% 1{ty}; }}
            pub fn sat() {{ R = A +| 1{ty}; }}
        "#,
            bits = bytes * 8
        );
        let prog = aun_front::compile_str(0, &source).expect("front");
        for (checks, opts) in [
            (true, CompileOptions::debug()),
            (false, CompileOptions::release()),
        ] {
            let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("z80");
            let a_addr = out.globals.iter().find(|g| g.name == "A").unwrap().addr;
            let mut cpu = Z80::new();
            let mut hal = MockHal::default();
            cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
                .copy_from_slice(&out.resident_bin);
            for (name, value, expected) in [
                ("inc", max, 4),
                ("dec", min, 4),
                ("mul", max, 4),
                ("zero_div", 1, 5),
                ("shift", 1, 4),
                ("constant_shift", 1, 4),
                ("wrap", max, 0),
                ("sat", max, 0),
            ] {
                for i in 0..bytes {
                    cpu.write8(a_addr + i as u16, (value >> (8 * i)) as u8);
                }
                cpu.sp = 0xF000;
                cpu.write8(0xFFFF, 0x76);
                cpu.push16(0xFFFF);
                cpu.pc = out.symbols[name];
                cpu.halted = false;
                let start = cpu.steps;
                while !cpu.halted && Some(&cpu.pc) != out.symbols.get("__aun_panic") {
                    assert!(cpu.steps - start < 100_000, "{ty} {name}");
                    cpu.step(&mut hal);
                }
                let actual = if cpu.halted { 0 } else { cpu.a };
                assert_eq!(
                    actual,
                    if checks { expected } else { 0 },
                    "{ty} {name}, checks={checks}, signed={signed}"
                );
            }
        }
    }
}

#[test]
fn z80_e2e_issue89_guard_spill_survives_failure_edge() {
    // A value copied from BB scratch into a persistent slot must remain live
    // on the guard's success edge, even when the failure block terminates.
    let src = r#"
        .org 0x0100
        __aun_ram = 0xC000
        guard:
            ld hl, (0x8000)
            ld (__aun_ram + 2), hl
            ld hl, (__aun_ram + 2)
            ld (__aun_ram), hl
            ld hl, (__aun_ram)
            ld (__aun_ram + 2), hl
            ld hl, (__aun_ram + 2)
            ld de, 0x8000
            or a
            sbc hl, de
            jp nz, guard_bb2
        guard_bb1:
            halt
        guard_bb2:
            ld hl, (__aun_ram)
            ret
    "#;
    let private = HashMap::from([("guard".to_string(), vec![(0xC000, 0xC004)])]);
    let sb = HashMap::from([("guard".to_string(), (0xC002, 0xC004))]);
    let asm = aun_z80::peephole::optimize_asm_full(src, &private, &sb, &Default::default());
    let out = aun_z80::asm::assemble_z80(&asm, 0x0100).expect("assemble");
    for value in [0x0200u16, 0x1234, 0xDEAD] {
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[0x0100..0x0100 + out.bytes.len()].copy_from_slice(&out.bytes);
        cpu.write8(0x8000, value as u8);
        cpu.write8(0x8001, (value >> 8) as u8);
        cpu.call(&mut hal, out.symbols["guard"], 0, 1000);
        assert_eq!(cpu.hl(), value, "{asm}");
    }
}

#[test]
fn z80_e2e_phase3_range_annotations_casts_and_vrp() {
    let src = r#"
        type Vol = u8 in 0..=15;
        pub fn clamp_vol(x: u16) -> u8 {
            let v: Vol = x as| _;
            v
        }
        pub fn wrap_pow2(x: u8) -> u8 {
            let v: Vol = x as% _;
            v
        }
        pub fn wrap_ten(x: u8) -> u8 {
            let v: u8 in 0..=9 = x as% _;
            v
        }
        pub fn wrap_signed(x: i8) -> i8 {
            let v: i8 in -3..=3 = x as% _;
            v
        }
        pub fn checked_vol(x: u8) -> u8 {
            let v: Vol = x as! _;
            v & 15u8
        }
        pub fn ranged_param_vrp(v: Vol) -> u8 {
            v & 15u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out_rel = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile");
    // In release, ranged_param_vrp receives a callee-entry assert that VRP uses to fold `v & 15u8`!
    let rpv = out_rel
        .asm_listing
        .split("\nranged_param_vrp:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !rpv.contains("and 0x0F") && !rpv.contains("and 15"),
        "ranged_param_vrp should fold redundant `v & 15u8` via VRP in release:\n{rpv}"
    );
    // Power-of-two `as% Vol` should lower to `and 0x0F` without division/remainder!
    let wp2 = out_rel
        .asm_listing
        .split("\nwrap_pow2:\n")
        .nth(1)
        .unwrap()
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !wp2.contains("__aun_udiv"),
        "wrap_pow2 must use bitwise mask, not division:\n{wp2}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [out_rel.code_origin as usize..out_rel.code_origin as usize + out_rel.resident_bin.len()]
        .copy_from_slice(&out_rel.resident_bin);
    for &(x, exp) in &[
        (0u16, 0u8),
        (7, 7),
        (15, 15),
        (16, 15),
        (300, 15),
        (65535, 15),
    ] {
        cpu.call(&mut hal, out_rel.symbols["clamp_vol"], x, 100_000);
        assert_eq!(cpu.a, exp, "clamp_vol({x})");
    }
    for x in [0u8, 1, 15, 16, 31, 255] {
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["wrap_pow2"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x & 15, "wrap_pow2({x})");
        cpu.a = x;
        cpu.call(&mut hal, out_rel.symbols["wrap_ten"], u16::from(x), 100_000);
        assert_eq!(cpu.a, x % 10, "wrap_ten({x})");
    }
    for x in [-10i8, -4, -3, -1, 0, 1, 3, 4, 10] {
        cpu.a = x as u8;
        cpu.call(
            &mut hal,
            out_rel.symbols["wrap_signed"],
            u16::from(x as u8),
            100_000,
        );
        let expected = ((i16::from(x) + 3).rem_euclid(7) - 3) as i8;
        assert_eq!(cpu.a as i8, expected, "wrap_signed({x})");
    }
    for x in 0u8..=15 {
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["checked_vol"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x, "checked_vol({x})");
        cpu.a = x;
        cpu.call(
            &mut hal,
            out_rel.symbols["ranged_param_vrp"],
            u16::from(x),
            100_000,
        );
        assert_eq!(cpu.a, x, "ranged_param_vrp({x})");
    }

    // In debug mode, out-of-range inputs to `checked_vol` and `ranged_param_vrp` must trap!
    let out_dbg = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::debug())
        .expect("z80 debug compile");
    for name in ["checked_vol", "ranged_param_vrp"] {
        let mut cpu = Z80::new();
        cpu.ram[out_dbg.code_origin as usize
            ..out_dbg.code_origin as usize + out_dbg.resident_bin.len()]
            .copy_from_slice(&out_dbg.resident_bin);
        cpu.sp = 0xF000;
        cpu.push16(0xFFFF);
        cpu.a = 16;
        cpu.pc = out_dbg.symbols[name];
        while !cpu.halted && cpu.pc != out_dbg.symbols["__aun_panic"] {
            assert!(cpu.steps < 100_000);
            cpu.step(&mut hal);
        }
        assert!(!cpu.halted, "debug {name}(16) must trap");
        assert_eq!(cpu.a, aun_ir::PanicCode::AssertionFailed as u8);
    }
}

#[test]
fn z80_e2e_granular_assert_and_range_checks_in_release() {
    let src = r#"
        pub fn check_user(x: u8) -> u8 {
            assert!(x < 10u8);
            x
        }
        pub fn check_ranged(x: u8 in 0..=2) -> u8 {
            x
        }
        pub fn main() -> u8 {
            check_user(1u8) + check_ranged(2u8)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile granular checks");

    let extract_fn = |asm: &str, name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        for line in asm.lines() {
            if line == format!("{name}:") {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&format!("{name}_"))
                    && line.ends_with(':')
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };

    // 1. --release default: both stripped.
    let out_none = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("release default");
    assert!(!extract_fn(&out_none.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_none.asm_listing, "check_ranged").contains("__aun_panic"));

    // 2. --release + check_asserts only: user assert kept, range check stripped.
    let out_assert = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts");
    assert!(extract_fn(&out_assert.asm_listing, "check_user").contains("__aun_panic"));
    assert!(!extract_fn(&out_assert.asm_listing, "check_ranged").contains("__aun_panic"));

    // 3. --release + check_range only: range check kept, user assert stripped.
    let out_range = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_range");
    assert!(!extract_fn(&out_range.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_range.asm_listing, "check_ranged").contains("__aun_panic"));

    // 4. --release + both: both kept.
    let out_both = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            check_asserts: true,
            check_range: true,
            ..CompileOptions::release()
        },
    )
    .expect("release + check_asserts + check_range");
    assert!(extract_fn(&out_both.asm_listing, "check_user").contains("__aun_panic"));
    assert!(extract_fn(&out_both.asm_listing, "check_ranged").contains("__aun_panic"));
}

#[test]
fn issue880_ldi8_jp_iy_exempt_in_stack_depth_analysis() {
    let src = r#"
        static mut SRC: [u8; 64] = [0u8; 64];
        static mut DST: [u8; 64] = [0u8; 64];

        #[inline(never)]
        #[hot]
        fn copy_bytes_hot(n: u8) {
            for i in 0u8..n {
                DST[i as u16] = SRC[i as u16];
            }
        }

        pub fn main() -> u8 {
            SRC[0] = 0x42u8;
            copy_bytes_hot(19u8);
            if DST[0] == 0x42u8 { 1u8 } else { 0u8 }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #880");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile #880");
    assert!(
        out.asm_listing.contains("jp (iy)") && out.asm_listing.contains("__aun_ldi8_"),
        "issue #880: copy_bytes_hot must emit __aun_ldi8_* jp (iy) slide:\n{}",
        out.asm_listing
    );
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "issue #880: __aun_ldi8_* jp (iy) must not break static stack-bound verification: {:?}",
        out.stack_analysis
    );
}

#[test]
fn z80_e2e_issue88_sdasz80_enforces_cycle_and_stack_budgets() {
    let cycles = r#"
        static mut A: u16 = 0u16;
        #[budget(10T)]
        pub fn f() { A = A +% 1u16; A = A +% A; }
        pub fn main() { f(); }
    "#;
    let unbounded = r#"
        static mut A: u8 = 0u8;
        #[budget(10000T)]
        pub fn f() { while A != 0u8 { A = A -% 1u8; } }
        pub fn main() { f(); }
    "#;
    let stack = r#"
        target t : z80 {
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7FFC..0x7FFF;
        }
        static mut A: u8 = 0u8;
        #[inline(never)] fn d() { A = A +% 1u8; }
        #[inline(never)] fn c() { d(); d(); A = A +% 1u8; }
        #[inline(never)] fn b() { c(); c(); A = A +% 1u8; }
        #[inline(never)] fn a() { b(); b(); A = A +% 1u8; }
        pub fn main() { a(); }
    "#;
    for (src, diagnostic) in [
        (cycles, "exceeds cycle budget"),
        (unbounded, "contains unbounded loop"),
        (stack, "exceeds stack `MainStack` budget (4 bytes)"),
    ] {
        let prog = aun_front::compile_str(0, src).expect("front");
        for opts in [CompileOptions::debug(), CompileOptions::release()] {
            let bin_err = aun_z80::compile_z80_with_options(&prog, &[], opts.clone()).unwrap_err();
            assert!(bin_err.contains(diagnostic), "bin: {bin_err}");
            let err = compile_z80_sdasz80("budget", &prog, opts).unwrap_err();
            assert!(err.contains(diagnostic), "sdasz80: {err}");
        }
    }
    // Accept sufficiently large limits as well as rejecting small ones.
    for src in [
        cycles.replace("10T", "10000T"),
        stack.replace("0x7FFC", "0x7F00"),
    ] {
        let prog = aun_front::compile_str(0, &src).expect("front");
        compile_z80_sdasz80("budget_ok", &prog, CompileOptions::release())
            .expect("adequate budget");
    }
}

#[test]
fn z80_e2e_issue88_sdasz80_requires_external_budget_contracts() {
    let source = |attr: &str, budget: u32| {
        format!(
            r#"
        extern "asm" {{ {attr} fn ext(); }}
        #[budget({budget}T)] pub fn f() {{ ext(); }}
        pub fn main() {{ f(); }}
    "#
        )
    };
    for attr in ["", "#[max_iters(8)]"] {
        let prog = aun_front::compile_str(0, &source(attr, 10000)).expect("front");
        let err = compile_z80_sdasz80("unknown", &prog, CompileOptions::release()).unwrap_err();
        assert!(err.contains("supply #[wcet(...)]"), "{err}");
    }
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 100)).expect("front");
    let err = compile_z80_sdasz80("tight", &prog, CompileOptions::release()).unwrap_err();
    assert!(err.contains("exceeds cycle budget"), "{err}");
    let prog = aun_front::compile_str(0, &source("#[wcet(1200T)]", 2000)).expect("front");
    compile_z80_sdasz80("contract", &prog, CompileOptions::release()).expect("WCET contract");
    // An unavailable external body must not make a declared stack limit look verified.
    let src = format!(
        r#"
        target t : z80 {{
            space MainRam @ 0x0100..0x7FFF;
            stack MainStack @ 0x7E00..0x7FFF;
        }}
        {}
    "#,
        source("#[wcet(1200T)]", 2000)
    );
    let prog = aun_front::compile_str(0, &src).expect("front");
    let (_, _, stack) =
        compile_z80_sdasz80("unknown_stack", &prog, CompileOptions::release()).unwrap();
    assert!(stack.max_stack_bytes.is_none());
    assert!(stack.unknowns.iter().any(|unknown| unknown.symbol == "ext"));
    // Without a declared budget, external assembly remains usable without a contract.
    let prog = aun_front::compile_str(0, "extern \"asm\" { fn ext(); } pub fn main() { ext(); }")
        .expect("front");
    compile_z80_sdasz80("no_budget", &prog, CompileOptions::release()).expect("no budget");
}
