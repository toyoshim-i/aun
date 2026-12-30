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
fn z80_e2e_fourth_and_fifth_u8_params_use_b_and_d() {
    let src = r#"
        static mut LOG: [u8; 8] = [0u8; 8];
        const T: [u8; 4] = [11u8, 22u8, 33u8, 44u8];

        #[inline(never)]
        fn put(a: u8, b: u8, c: u8, d: u8, e: u8) {
            LOG[0u16] = a;
            LOG[1u16] = b;
            LOG[2u16] = c;
            LOG[3u16] = d;
            LOG[4u16] = e;
        }

        #[inline(never)]
        fn wide_first(p: u16, b: u8, c: u8, d: u8) {
            LOG[5u16] = (p as u8) +% b;
            LOG[6u16] = c;
            LOG[7u16] = d;
        }

        #[inline(never)]
        fn mix() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..8u8 {
                h = (h *% 31u16) +% (LOG[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            let mut h: u16 = 0u16;
            put(1u8, 2u8, 3u8, 4u8, 5u8);
            wide_first(0x1234u16, 1u8, 2u8, 3u8);
            h = h +% mix();
            put(6u8, 7u8, 8u8, 9u8, 10u8);
            wide_first(0x0102u16, 4u8, 5u8, 6u8);
            h = h +% mix();
            for i in 0u8..4u8 {
                let x: u8 = seed +% i;
                let y: u8 = x *% 3u8;
                put(i, x, y, y +% 1u8, T[i as u16]);
                wide_first(seed as u16, x, y, x ^ y);
                h = (h *% 7u16) +% mix() +% (x as u16) +% (y as u16);
            }
            put(1u8, 1u8, 1u8, 1u8, 1u8);
            put(2u8, 2u8, 2u8, 2u8, 2u8);
            h +% mix()
        }
    "#;
    let expected = |seed: u8| {
        let mix = |log: &[u8; 8]| {
            log.iter()
                .fold(0u16, |h, &v| h.wrapping_mul(31).wrapping_add(v.into()))
        };
        let mut log = [1, 2, 3, 4, 5, 0x35, 2, 3];
        let mut h = mix(&log);
        log = [6, 7, 8, 9, 10, 0x06, 5, 6];
        h = h.wrapping_add(mix(&log));
        for i in 0u8..4 {
            let x = seed.wrapping_add(i);
            let y = x.wrapping_mul(3);
            let t = [11, 22, 33, 44][usize::from(i)];
            log = [
                i,
                x,
                y,
                y.wrapping_add(1),
                t,
                seed.wrapping_add(x),
                y,
                x ^ y,
            ];
            h = h
                .wrapping_mul(7)
                .wrapping_add(mix(&log))
                .wrapping_add(x.into())
                .wrapping_add(y.into());
        }
        log[..5].fill(2);
        h.wrapping_add(mix(&log))
    };
    for (tag, opts) in [
        ("regarg_rel", CompileOptions::release()),
        ("regarg_dbg", CompileOptions::default()),
    ] {
        let (sdas, got) = run_seeds(tag, src, opts, &[0, 5, 200]);
        assert_eq!(got, [expected(0), expected(5), expected(200)], "{tag}");
        assert!(
            sdas.contains("ld b, #0x04") || sdas.contains("ld bc, #0x0403"),
            "{tag}:\n{sdas}"
        );
        assert!(sdas.contains("ld d, #0x05"), "{tag}:\n{sdas}");
        // #627: Computed 4th/5th arguments load directly into B/D without stack staging when
        // non-conflicting (in release mode `ex (sp), hl` is completely eliminated).
        if tag == "regarg_rel" {
            assert!(!sdas.contains("ex (sp), hl"), "{tag}:\n{sdas}");
        }
    }
}

#[test]
fn z80_e2e_byte_sized_u16_locals_and_entry_param_shuffles() {
    let src = r#"
        static mut LINE: [u8; 44] = [0u8; 44];

        #[inline(never)]
        fn put(pos_in: u8, s: &const [u8]) {
            let mut pos: u8 = pos_in;
            let n: u16 = s.len();
            let mut i: u16 = 0u16;
            while i < n && pos < 44u8 {
                let ch: u8 = s[i];
                if ch == 0u8 {
                    i = n;
                } else {
                    LINE[pos as u16] = ch;
                    pos = pos +% 1u8;
                    i = i +% 1u16;
                }
            }
        }

        #[inline(never)]
        fn pick(a: u8, b: u8) -> u16 {
            // A byte-valued `u16` copied into another local must stay 16-bit.
            let t: u16 = if a != 0u8 { 2u16 } else if b != 0u8 { 1u16 } else { 0u16 };
            let u: u16 = t;
            (u << 8u16) +% t
        }

        #[inline(never)]
        fn row(r: u8, s: &const [u8], x: u8) -> u16 {
            ((r as u16) << 8u16) +% s.len() +% (x as u16)
        }

        #[inline(never)]
        fn sum() -> u16 {
            let mut h: u16 = 0u16;
            for i in 0u8..44u8 {
                h = (h *% 3u16) +% (LINE[i as u16] as u16);
            }
            h
        }

        pub fn run(seed: u8) -> u16 {
            for i in 0u8..44u8 {
                LINE[i as u16] = 0u8;
            }
            put(seed, b"HELLO");
            put(40u8, b"WORLD");
            put(2u8, b"A\x00B");
            put(9u8, b"");
            sum() +% pick(seed & 1u8, seed & 2u8) +% row(seed, b"xyz", seed)
        }
    "#;
    let expected = |seed: u8| {
        let mut line = [0u8; 44];
        let mut put = |pos: u8, s: &[u8]| {
            for (k, &ch) in s.iter().enumerate() {
                let p = usize::from(pos) + k;
                if p >= 44 || ch == 0 {
                    break;
                }
                line[p] = ch;
            }
        };
        put(seed, b"HELLO");
        put(40, b"WORLD");
        put(2, b"A\0B");
        let sum = line
            .iter()
            .fold(0u16, |h, &v| h.wrapping_mul(3).wrapping_add(v.into()));
        let t: u16 = if seed & 1 != 0 {
            2
        } else if seed & 2 != 0 {
            1
        } else {
            0
        };
        let row = (u16::from(seed) << 8) + 3 + u16::from(seed);
        sum.wrapping_add((t << 8) + t).wrapping_add(row)
    };
    for (tag, opts) in [
        ("narrow_rel", CompileOptions::release()),
        ("narrow_dbg", CompileOptions::default()),
    ] {
        let seeds = [0u8, 1, 2, 3, 41, 43, 44, 200];
        let (sdas, got) = run_seeds(tag, src, opts, &seeds);
        let want: Vec<u16> = seeds.iter().map(|&s| expected(s)).collect();
        assert_eq!(got, want, "{tag}");
        if tag == "narrow_rel" {
            // The byte-sized length is compared as a byte.
            let put = sdas
                .split("\nput:")
                .nth(1)
                .unwrap()
                .split("\n\n")
                .next()
                .unwrap();
            assert!(!put.contains("sbc hl"), "{put}");
        }
    }
}

#[test]
fn z80_e2e_issue104_child_machine_on_exit_and_pool_free() {
    let src = r#"
        static mut TRACE: [u16; 32];
        static mut LEN: u8;

        fn log(code: u16) {
            let i: u8 = LEN;
            TRACE[i as u16] = code;
            LEN = i +% 1u8;
        }

        machine Child {
            id: u8,
            state A;
            state B { v: u8 };
            initial A;
            transitions { A -> B; B -> A; }
            on A {
                fn on_enter(&mut self) { log(10u16 +% (self.id as u16)); }
                fn on_exit(&mut self) { log(20u16 +% (self.id as u16)); }
            }
            on B {
                fn on_exit(&mut self) { log(30u16 +% (self.id as u16) +% (self.v as u16)); }
            }
        }

        fn mk_child(id: u8) -> Child {
            let mut c: Child = Child::new();
            c.id = id;
            c
        }

        struct Wrapper {
            mid: Child,
            arr: [Child; 2],
        }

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
                fn on_exit(&mut self) { log(903u16); }
            }
        }

        static mut P_PARENT: Pool<Parent, 2>;
        static mut P_WRAP: Pool<Wrapper, 2>;

        pub fn main() {
            let mut p: Parent = Parent::new();
            p.shared_c = mk_child(9u8);
            p.transit(Busy {
                first: mk_child(1u8),
                wrap: Wrapper {
                    mid: mk_child(2u8),
                    arr: [mk_child(3u8), mk_child(4u8)],
                },
            });
            LEN = 0u8;
            // Transition Busy -> Idle: first(21), mid(22), arr[0](23), arr[1](24), Busy(900)
            p.transit(Idle);
            // HSM LCA preservation: Stage1 -> Stage2 exits boss(26), Stage1(902) only
            p.transit(InGame::Stage1 {
                hud: mk_child(5u8),
                boss: mk_child(6u8),
            });
            // Skip constructor logs by recording only from here:
            p.next();
            // Stage2 -> Idle exits Stage2(903), hud(25), InGame(901)
            p.transit(Idle);

            // Pool<Parent, 2> free: exits Busy children + Busy(900) BEFORE shared_c(27)
            let mut pm: Parent = Parent::new();
            pm.shared_c = mk_child(7u8);
            let h = P_PARENT.alloc_or_panic(pm);
            P_PARENT.get_mut(h).transit(Busy {
                first: mk_child(8u8),
                wrap: Wrapper {
                    mid: mk_child(1u8),
                    arr: [mk_child(2u8), mk_child(3u8)],
                },
            });
            P_PARENT.free(h);

            // Pool<Wrapper, 2> free: exits mid(24), arr[0](25), arr[1](26)
            let hw = P_WRAP.alloc_or_panic(Wrapper {
                mid: mk_child(4u8),
                arr: [mk_child(5u8), mk_child(6u8)],
            });
            P_WRAP.free(hw);
        }
    "#;
    let p = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&p).expect("verify");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&p, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
        let read16 = |cpu: &Z80, a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
        cpu.call(&mut hal, out.code_origin, 0, 400_000);
        let len = cpu.read8(addr("LEN")) as usize;
        let trace: Vec<u16> = (0..len)
            .map(|i| read16(&cpu, addr("TRACE") + (i as u16) * 2))
            .collect();
        // Filter out Child::new() on_enter(10) logs to check exact exit sequence:
        let exits: Vec<u16> = trace.iter().copied().filter(|&v| v != 10).collect();
        assert_eq!(
            exits,
            vec![
                // Busy -> Idle
                21, 22, 23, 24, 900, // InGame::Stage1 -> InGame::Stage2
                26, 902, // InGame::Stage2 -> Idle
                903, 25, 901, // P_PARENT.free (Busy -> shared_c)
                28, 21, 22, 23, 900, 27, // P_WRAP.free
                24, 25, 26,
            ],
            "[{mode}] full trace={trace:?}"
        );
    }
}

#[test]
fn z80_e2e_issue104_swap_boundary_child_machine_on_exit() {
    let src = r#"
        target pc88sr : z80 {
            space MainRam   @ 0x0100..0x9FFF;
            stack MainStack @ 0x9E00..0x9FFF;
            on_swap(ops: &const [LoadOp]) => mock_swap(ops);
        }
        static mut TRACE: [u16; 8];
        static mut TRACE_LEN: u8;

        extern "asm" {
            fn hal_copy_blob(blob_id: u8 in A, dst: u16 in DE) clobbers(AF, BC, DE, HL);
            fn hal_set_copy_len(len: u16 in HL) clobbers(HL);
        }

        fn log_step(v: u16) {
            let idx: u8 = TRACE_LEN;
            TRACE[idx as u16] = v;
            TRACE_LEN = idx +% 1u8;
        }

        fn mock_swap(ops: &const [LoadOp]) {
            let n: u16 = ops.len();
            let mut i: u16 = 0u16;
            while i < n {
                let op: LoadOp = ops[i];
                hal_set_copy_len(op.size);
                hal_copy_blob(op.blob_id, op.dst);
                i = i +% 1u16;
            }
        }

        machine Sub {
            state Active { tag: u8 };
            initial Active;
            on Active {
                fn on_exit(&mut self) { log_step(200u16 +% (self.tag as u16)); }
            }
        }

        machine App {
            state Home;
            #[swap_boundary]
            state Screen { sub: Sub };
            initial Home;
            transitions {
                Home -> Screen;
                Screen -> Home;
            }
            on Screen {
                fn on_enter(&mut self) { log_step(100u16); }
                fn on_exit(&mut self) { log_step(900u16); }
            }
        }

        pub fn main() {
            let mut app: App = App::new();
            let mut s: Sub = Sub::new();
            s.transit(Active { tag: 7u8 });
            app.transit(Screen { sub: s });
            app.transit(Home);
        }
    "#;
    let hal_res_s = r#"
__mock_copy_len:
    .dw 0
hal_set_copy_len:
    ld (__mock_copy_len), hl
    ret
hal_copy_blob:
    add a, a
    add a, a
    add a, 0xA0
    ld h, a
    ld l, 0
    ld bc, (__mock_copy_len)
    ld a, b
    or c
    ret z
    ldir
    ret
"#;
    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");
    let ext_asms = vec![aun_z80::ExternalAsm {
        name: "hal_disk.s".to_string(),
        source: hal_res_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext_asms, CompileOptions::release())
        .expect("z80 overlay compile");
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    for ovl in &out.overlays {
        let disk_addr = 0xA000usize + (ovl.id as usize) * 0x0400;
        cpu.ram[disk_addr..disk_addr + ovl.bin.len()].copy_from_slice(&ovl.bin);
    }
    cpu.sp = 0x9FFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["main"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout");
        cpu.step(&mut hal);
    }
    let addr = |name: &str| out.globals.iter().find(|g| g.name == name).unwrap().addr;
    let read16 = |a: u16| u16::from_le_bytes([cpu.read8(a), cpu.read8(a + 1)]);
    let len = cpu.read8(addr("TRACE_LEN")) as usize;
    let trace: Vec<u16> = (0..len)
        .map(|i| read16(addr("TRACE") + (i as u16) * 2))
        .collect();
    // 200: s.transit(Active { tag: 7 }) self-exits initial Active(tag=0)
    // 100: App::Screen::on_enter
    // 207: Sub::Active::on_exit (tag=7) inside Screen before overlay swap
    // 900: App::Screen::on_exit
    assert_eq!(trace, vec![200, 100, 207, 900]);
}

#[test]
fn z80_e2e_phase3_bits_packed_structs_emit_bit_set_res() {
    let src = r#"
        enum EnvPhase: u8 { Off = 0u8, Attack = 1u8, Decay = 2u8, Hold = 3u8 }

        #[bits]
        struct ChFlags {
            active: bool,     // bit 0
            key_on: bool,     // bit 1
            muted: bool,      // bit 2
            phase: EnvPhase,  // bits 3..4 (2b)
            vol: u8 in 0..=7, // bits 5..7 (3b) -> 1 byte total
        }

        struct Ch {
            flags: ChFlags,
            acc: u8,
        }

        static mut CHS: [Ch; 2] = [
            Ch {
                flags: ChFlags {
                    active: true,
                    key_on: false,
                    muted: true,
                    phase: EnvPhase::Attack,
                    vol: 5u8,
                },
                acc: 10u8,
            },
            Ch {
                flags: ChFlags {
                    active: false,
                    key_on: false,
                    muted: false,
                    phase: EnvPhase::Off,
                    vol: 0u8,
                },
                acc: 0u8,
            },
        ];

        #[inline(never)]
        fn set_key_on(ch: &mut Ch) -> u8 {
            ch.flags.key_on = true;
            ch.acc
        }

        #[inline(never)]
        fn clear_muted(ch: &mut Ch) -> u8 {
            ch.flags.muted = false;
            ch.acc
        }

        #[inline(never)]
        fn update_ch(ch: &mut Ch, new_vol: u8 in 0..=7) -> u8 {
            if ch.flags.active {
                ch.flags.vol = new_vol;
                ch.flags.phase = EnvPhase::Hold;
                let _ = set_key_on(ch);
                let _ = clear_muted(ch);
            }
            let mut res: u8 = ch.acc;
            if ch.flags.key_on && !ch.flags.muted {
                res = res +% ch.flags.vol;
            }
            if ch.flags.phase == EnvPhase::Hold {
                res = res +% 100u8;
            }
            res
        }

        pub fn run(idx: u8, v: u8) -> u8 {
            let rv: u8 in 0..=7 = v & 7u8;
            update_ch(&mut CHS[idx], rv)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    for (mode, opts) in [
        ("debug", CompileOptions::debug()),
        ("release", CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts)
            .unwrap_or_else(|e| panic!("[{mode}]: {e}"));
        if mode == "release" {
            let body = out
                .asm_listing
                .split("update_ch:\n")
                .nth(1)
                .expect("update_ch")
                .split("\n\n")
                .next()
                .unwrap();
            let set_body = out
                .asm_listing
                .split("set_key_on:\n")
                .nth(1)
                .expect("set_key_on")
                .split("\n\n")
                .next()
                .unwrap();
            let res_body = out
                .asm_listing
                .split("clear_muted:\n")
                .nth(1)
                .expect("clear_muted")
                .split("\n\n")
                .next()
                .unwrap();
            assert!(
                (body.contains("bit 0, (ix + 0)")
                    || (body.contains("(ix + 0)") && body.contains("and 0x01")))
                    && (body.contains("bit 1, (ix + 0)") || body.contains("and 0x02"))
                    && (set_body.contains("set 1, (ix + 0)") || set_body.contains("set 1, (hl)"))
                    && (res_body.contains("res 2, (ix + 0)") || res_body.contains("res 2, (hl)")),
                "expected bit/set/res on packed #[bits] struct:\n{body}\n---\n{set_body}\n---\n{res_body}"
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        if let Some(&init) = out.symbols.get("__aun_startup_init") {
            cpu.call(&mut hal, init, 0, 50_000);
        }
        // CHS[0]: active=true -> key_on=true, muted=false, vol=6, phase=Hold
        // res = 10 + 6 + 100 = 116
        cpu.a = 0;
        cpu.e = 6;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 116, "[{mode}] run(0, 6)");

        // CHS[1]: active=false -> unchanged (key_on=false, phase=Off, acc=0) -> 0
        cpu.a = 1;
        cpu.e = 7;
        cpu.call(&mut hal, out.symbols["run"], 0, 100_000);
        assert_eq!(cpu.a, 0, "[{mode}] run(1, 7)");
    }
}

#[test]
fn z80_e2e_issue149_4th_arg_enum_match_and_select() {
    // #149:
    // 1. 4th u8 arg of a function with `ix_static_elem` is passed in `B` instead of RAM at every call site.
    // 2. Exhaustive match on a private struct-field enum proves domain and drops `__aun_panic`.
    // 3. Redundant `or a; jr z` after `or a; ret z; ld c, a` is eliminated.
    // 4. Constant select diamond folds to `ld r, k2; jr <cc>, L2; ld r, k1`.
    let src = r#"
        struct Row { hud: [u8; 8], attr: [u8; 6] }
        static mut ROWS: [Row; 4] @ 0xD100u16;
        static mut LINE: [u8; 8] = [1u8; 8];

        #[inline(never)]
        fn flush(row: u8, a_main: u8, split: u8, a_split: u8) {
            let r: &mut Row = &mut ROWS[row];
            r.hud = LINE;
            r.attr[1u8] = a_main;
            r.attr[2u8] = split;
            r.attr[3u8] = a_split;
        }

        pub fn draw() -> u8 {
            flush(0u8, 0xE8u8, 40u8, 0xC8u8);
            flush(1u8, 0xA8u8, 41u8, 0x68u8);
            flush(2u8, 0x48u8, 42u8, 0xE8u8);
            ROWS[0u8].attr[3u8] +% ROWS[1u8].attr[3u8] +% ROWS[2u8].attr[3u8]
        }

        enum Step : u8 { Idle, Clear, Line1, Line2 }
        struct Hud { pad: u8, step: Step, evt: u8, acc: u8 }
        static mut H: Hud = Hud { pad: 0u8, step: Step::Idle, evt: 0u8, acc: 0u8 };

        #[inline(never)]
        fn draw_line(col: u8, y: u8) {
            H.acc = H.acc +% col +% y;
        }

        fn step() {
            let idx: u8 = H.evt;
            match H.step {
                Step::Idle => {}
                Step::Clear => { H.acc = H.acc +% 1u8; H.step = Step::Line1; }
                Step::Line1 => {
                    let c: u8 = if idx == 3u8 { 2u8 } else { 7u8 };
                    draw_line(c, idx);
                    H.step = Step::Line2;
                }
                Step::Line2 => { draw_line(7u8, idx); H.step = Step::Idle; }
            }
        }

        pub fn tick(e: u8) -> u8 {
            H.acc = 0u8;
            H.evt = e;
            H.step = Step::Clear;
            while H.step != Step::Idle { step(); }
            H.acc
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    // 1. draw passes 4th arg in B (`ld b, 0xC8` / `ld b, 0x68` / `ld b, 0xE8`)
    let draw_body = out
        .asm_listing
        .split("draw:\n")
        .nth(1)
        .expect("draw")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        (draw_body.contains("ld b, 0xC8") || draw_body.contains("ld bc, 0xC828"))
            && (draw_body.contains("ld b, 0x68") || draw_body.contains("ld bc, 0x6829")),
        "expected 4th arg passed in B (or combined BC) in draw:\n{draw_body}"
    );

    // 2. tick drops __aun_panic on exhaustive private struct-field enum match
    let tick_body = out
        .asm_listing
        .split("tick:\n")
        .nth(1)
        .expect("tick")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        !tick_body.contains("__aun_panic"),
        "exhaustive match on private struct-field enum must not keep __aun_panic:\n{tick_body}"
    );

    // Runtime verification
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }
    cpu.call(&mut hal, out.symbols["draw"], 0, 100_000);
    assert_eq!(cpu.a, 0xC8u8.wrapping_add(0x68).wrapping_add(0xE8));

    // tick(3): Clear(+1) -> Line1(c=2, +2+3) -> Line2(+7+3) = 16
    cpu.a = 3;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 16);
    // tick(1): Clear(+1) -> Line1(c=7, +7+1) -> Line2(+7+1) = 17
    cpu.a = 1;
    cpu.call(&mut hal, out.symbols["tick"], 0, 100_000);
    assert_eq!(cpu.a, 17);
}

#[test]
fn z80_e2e_issue153_two_consecutive_clamps_on_extern_return() {
    // #153: VRP must not drop the second of two consecutive clamps on an extern "asm"
    // return value (whose SSA value has TOP/unknown interval before the Phi).
    let src = r#"
        static mut OUT_I: i16 = 0i16;
        static mut OUT_U: u16 = 0u16;
        #[no_callback]
        extern "asm" {
            fn ext_i(a: i16 in HL) -> i16 in DE clobbers(A, B, C, D, E, H, L, F);
            fn ext_u(a: u16 in HL) -> u16 in DE clobbers(A, B, C, D, E, H, L, F);
        }
        pub fn run_i(a: i16) {
            let mut x: i16 = ext_i(a);
            if x > 100i16 { x = 100i16; }
            if x < -100i16 { x = -100i16; }
            OUT_I = x;
        }
        pub fn run_u(a: u16) {
            let mut x: u16 = ext_u(a);
            if x < 10u16 { x = 10u16; }
            if x > 200u16 { x = 200u16; }
            OUT_U = x;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let ext_asm = "ext_i:\n    ex de, hl\n    ret\next_u:\n    ex de, hl\n    ret\n";
    let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
        .expect("compile_z80");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    let out_i_addr = out.symbols["OUT_I"] as usize;
    for &(input, expected) in &[
        (250i16, 100i16),
        (42i16, 42i16),
        (-42i16, -42i16),
        (-250i16, -100i16),
    ] {
        cpu.call(&mut hal, out.symbols["run_i"], input as u16, 50_000);
        let got = i16::from_le_bytes([cpu.ram[out_i_addr], cpu.ram[out_i_addr + 1]]);
        assert_eq!(got, expected, "run_i({input})\n{}", out.asm_listing);
    }

    let out_u_addr = out.symbols["OUT_U"] as usize;
    for &(input, expected) in &[(0u16, 10u16), (50u16, 50u16), (500u16, 200u16)] {
        cpu.call(&mut hal, out.symbols["run_u"], input, 50_000);
        let got = u16::from_le_bytes([cpu.ram[out_u_addr], cpu.ram[out_u_addr + 1]]);
        assert_eq!(got, expected, "run_u({input})\n{}", out.asm_listing);
    }
}

#[test]
fn z80_e2e_phase3_struct_defaults_update_and_compact_reset() {
    // Phase 3-4 / #131:
    // 1. Resetting a large mostly-zero struct (`STATE = BigState { hp: 10u8, .. };`)
    //    lowers to a single compact `ldir` zero-fill + non-zero patch stores.
    // 2. Struct update syntax (`p = Pair { a: p.b, b: p.a, ..p }`) evaluates scalar
    //    overrides before overwriting `p`.
    // 3. `#[zero_on_enter]` state buffers apply non-zero declared struct field defaults.
    let src = r#"
        enum Mode: u8 { Normal = 3, Hard = 7 }

        struct BigState {
            mode: Mode,
            hp: u8 = 5u8,
            buf: [u8; 40],
        }

        struct Pair { a: u8 = 10u8, b: u8 = 20u8, c: u8 = 30u8 }

        static mut STATE: BigState;
        static mut PAIR: Pair;

        #[inline(never)]
        pub fn reset_state() {
            STATE = BigState { hp: 12u8, .. };
        }

        #[inline(never)]
        pub fn swap_pair() -> u8 {
            PAIR = Pair { a: PAIR.b, b: PAIR.a, ..PAIR };
            PAIR.a +% PAIR.c
        }

        machine M {
            state A {};
            state B {
                #[zero_on_enter]
                static mut S: BigState;
            };
            initial A;
            transitions { A -> B; B -> A; }
            on A { fn enter_b(&mut self) { transit B; } }
            on B {
                fn read_and_dirty(&mut self) -> u8 {
                    let sum: u8 = (S.mode as u8) +% S.hp +% S.buf[39u8];
                    S.hp = 99u8;
                    S.buf[39u8] = 77u8;
                    sum
                }
                fn leave_b(&mut self) { transit A; }
            }
        }

        static mut G_M: M;

        pub fn run_machine() -> u8 {
            G_M = M::new();
            G_M.enter_b();
            let r1: u8 = G_M.read_and_dirty();
            G_M.leave_b();
            G_M.enter_b();
            let r2: u8 = G_M.read_and_dirty();
            r1 +% r2
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    let reset_body = out
        .asm_listing
        .split("reset_state:\n")
        .nth(1)
        .expect("reset_state")
        .split("\n\n")
        .next()
        .unwrap();
    assert!(
        reset_body.contains("ldir"),
        "reset_state should lower mostly-zero BigState reset to compact `ldir`:\n{reset_body}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    if let Some(&init) = out.symbols.get("__aun_startup_init") {
        cpu.call(&mut hal, init, 0, 50_000);
    }

    // Dirty STATE, then reset_state()
    let st_addr = out.symbols["STATE"] as usize;
    for i in 0..42 {
        cpu.ram[st_addr + i] = 0xAA;
    }
    cpu.call(&mut hal, out.symbols["reset_state"], 0, 50_000);
    assert_eq!(cpu.ram[st_addr], 3); // Mode::Normal default
    assert_eq!(cpu.ram[st_addr + 1], 12); // explicit hp override
    assert_eq!(cpu.ram[st_addr + 2], 0);
    assert_eq!(cpu.ram[st_addr + 41], 0);

    // swap_pair: initial PAIR = {10, 20, 30} -> after swap {20, 10, 30}, returns 20 + 30 = 50
    cpu.call(&mut hal, out.symbols["swap_pair"], 0, 50_000);
    assert_eq!(cpu.a, 50);
    let pair_addr = out.symbols["PAIR"] as usize;
    assert_eq!(cpu.ram[pair_addr], 20);
    assert_eq!(cpu.ram[pair_addr + 1], 10);
    assert_eq!(cpu.ram[pair_addr + 2], 30);

    // run_machine: enter B twice -> both times S.mode(3) + S.hp(5) + S.buf[39](0) = 8 -> 16
    cpu.call(&mut hal, out.symbols["run_machine"], 0, 100_000);
    assert_eq!(cpu.a, 16);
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
fn z80_e2e_issue164_unaliased_struct_lit_stores_fields_directly() {
    let src = r#"
        struct Span { trk: u8, sec: u8, nsec: u8 }
        struct Op { trk: u8, sec: u8, nsec: u8, dst: u16 }

        const SPANS: [Span; 2] = [
            Span { trk: 1u8, sec: 2u8, nsec: 3u8 },
            Span { trk: 4u8, sec: 5u8, nsec: 6u8 },
        ];

        extern "asm" {
            fn _load(op: u16 in HL) clobbers(A, B, C, D, E, H, L, F);
        }

        #[inline(never)]
        fn load(sp: &Span, dst: u16) {
            let op: Op = Op { trk: sp.trk, sec: sp.sec, nsec: sp.nsec, dst: dst };
            _load(addr_of(op));
        }

        pub fn main() {
            load(&SPANS[0], 0xC000u16);
            load(&SPANS[1], 0xD000u16);
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let (sdas, ram_bytes, _) =
        aun_z80::compile_z80_sdasz80("issue164", &prog, CompileOptions::release())
            .expect("sdasz80");
    // Unaliased fresh local `op` (5 B) must not allocate extra RAM staging temporaries.
    assert!(
        ram_bytes <= 7,
        "expected RAM <= 7 B without staging temporaries, got {ram_bytes} B:\n{sdas}"
    );
    // Count loads from `__aun_ram` inside `load:`: there should be none (only stores into `op`).
    let load_body = sdas.split("load:\n").nth(1).unwrap_or("");
    let load_fn = load_body.split("\n\n").next().unwrap_or(load_body);
    assert!(
        !load_fn.contains("ld a, (__aun_ram"),
        "fresh struct literal should not reload staged temporaries from __aun_ram:\n{load_fn}"
    );
}

#[test]
fn z80_e2e_issue173_struct_lit_keeps_self_field_and_zeroes_only_tail() {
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

        pub fn main() -> u16 {
            R.counts = [1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8, 9u8, 10u8];
            R.hits = 5u8;
            R.last = 9u8;
            R.pend = 4u8;
            reset_keep_counts();
            if R.counts[0] != 1u8 || R.counts[5] != 6u8 || R.counts[9] != 10u8 {
                return 0xFF01u16;
            }
            if R.hits != 0u8 || R.last != 0u8 || R.pend != 0u8 || R.active != 0xFFu8 {
                return 0xFF02u16;
            }
            0x0073u16
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    // `reset_keep_counts` must zero only the 18-byte tail (R + 10..R + 28, bc = 17), not all 28 bytes (bc = 27).
    let fn_body = out
        .asm_listing
        .split("reset_keep_counts:\n")
        .nth(1)
        .unwrap_or("");
    let fn_body = fn_body.split("\n\n").next().unwrap_or(fn_body);
    assert!(
        !fn_body.contains("0x001B") && !fn_body.contains("27"),
        "reset_keep_counts must not zero all 28 bytes:\n{fn_body}"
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #173");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0073,
        "Z80 mismatch on #173:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue165_exhaustive_machine_match_elides_invalid_enum_panic() {
    let src = r#"
        machine Game {
            state Boot {
                x: u8,
            }
            state Play {
                state System {}
                state Stage1 { s: u8 }
                state Stage2 { s: u8 }
                initial System;
            }
            initial Boot;
            transitions {
                Boot -> Play::System;
                Play::Stage1 -> Play::System;
                Play::Stage2 -> Play::System;
            }
        }
        static mut G: Game;

        #[inline(never)]
        fn go_system() {
            match G {
                Boot(s) => s.transit(Play::System {}),
                Play::System(_) => {}
                Play::Stage1(s) => s.transit(Play::System {}),
                Play::Stage2(s) => s.transit(Play::System {}),
            }
        }

        pub fn main() -> u16 {
            G = Game::new();
            go_system();
            if is_state!(G, Game::Play::System) { 0x0065u16 } else { 0u16 }
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80");

    assert!(
        !out.asm_listing.contains("__aun_panic"),
        "exhaustive machine match in release build must not emit __aun_panic:\n{}",
        out.asm_listing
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
        assert!(cpu.steps < 50_000, "Z80 timeout on #165");
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x0065,
        "Z80 mismatch on #165:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue169_typed_fn_ptr_api_table_and_volatile_ref() {
    let src = r#"
        #[stack(16)]
        type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
        #[stack(16)]
        type ReadPtrFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);

        struct ClearTallyApi {
            sfx_play: SfxPlayFn,
            read_ptr: ReadPtrFn,
            vblank: &volatile u8,
            ctrl: &mut volatile u8,
        }

        static mut SFX_ACC: u8 = 0u8;
        volatile static mut VBLANK_FLAG: u8 = 0u8;
        volatile static mut CTRL_REG: u8 = 0u8;
        static SAMPLE: u8 = 40u8;

        #[inline(never)]
        fn sfx_impl(id: u8) {
            SFX_ACC = SFX_ACC +% id;
        }

        #[inline(never)]
        fn read_ptr_impl(p: &u8) -> u8 {
            *p +% 2u8
        }

        #[inline(never)]
        fn run_tally(api: &ClearTallyApi, s: &u8) -> u8 {
            api.sfx_play(10u8);
            api.sfx_play(5u8);
            api.ctrl.write(0x22u8);
            let a: u8 = api.read_ptr(s);
            let b: u8 = api.vblank.read();
            a +% b +% SFX_ACC
        }

        pub fn main() -> u16 {
            SFX_ACC = 0u8;
            VBLANK_FLAG = 7u8;
            CTRL_REG = 0u8;
            let api: ClearTallyApi = ClearTallyApi {
                sfx_play: sfx_impl,
                read_ptr: read_ptr_impl,
                vblank: &VBLANK_FLAG,
                ctrl: &mut CTRL_REG,
            };
            let res: u8 = run_tally(&api, &SAMPLE);
            // res = (40 + 2) + 7 + 15 = 64 = 0x40; CTRL_REG = 0x22 -> 0x2240
            ((CTRL_REG as u16) << 8u16) | (res as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x9000,
            ..CompileOptions::release()
        },
    )
    .expect("z80");
    assert!(
        out.max_stack_bytes.is_some(),
        "#[stack(16)] on FnPtr type alias should keep static stack depth bounded; unknowns={:?}\n{}",
        out.stack_analysis.unknowns,
        out.asm_listing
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
            "Z80 timeout on #169:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x2240,
        "Z80 mismatch on #169:\n{}",
        out.asm_listing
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
fn z80_e2e_issue176_fn_ptr_stack_arg_no_spill() {
    let src = r#"
        pub type BlipFn = extern "asm" fn(
            ch: u8 in A,
            tp: u16 in DE,
            vol_ticks: u16 in stack
        ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);

        pub struct Api {
            pad: u16,
            blip: BlipFn,
        }

        extern "asm" {
            fn _blip(
                ch: u8 in A,
                tp: u16 in DE,
                vol_ticks: u16 in stack
            ) -> u16 in HL clobbers(A, B, C, D, E, H, L, F);
        }

        static mut API: Api;

        pub fn call_via_global(pct: u8) -> u16 {
            let tp: u16 = 340u16 -% ((pct as u16) << 1u16);
            API.blip(3u8, tp, 0x020Bu16)
        }

        pub fn main() -> u16 {
            API.blip = _blip;
            call_via_global(10u8)
        }
    "#;
    let ext_asm = r#"
        .globl _blip
        _blip:
            pop hl        ; ret_addr
            pop bc        ; vol_ticks = 0x020B
            push hl       ; restore ret_addr
            ; Return (A + DE + BC) in HL: 3 + (340 - 20) + 0x020B = 3 + 320 + 523 = 846 = 0x034E
            ld l, a
            ld h, 0
            add hl, de
            add hl, bc
            ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #176");
    let opts = CompileOptions {
        check_bounds: false,
        check_overflow: false,
        ..CompileOptions::default()
    };
    let ext = aun_z80::ExternalAsm {
        name: "blip.s".to_string(),
        source: ext_asm.to_string(),
        owner_state: None,
        is_startup: false,
    };
    let out =
        aun_z80::compile_z80_with_external_asms(&prog, &[ext], opts).expect("z80 compile #176");

    // Extract `call_via_global` assembly and verify the fn pointer is NOT spilled to RAM.
    let fn_asm = out
        .asm_listing
        .split("call_via_global:")
        .nth(1)
        .and_then(|s| s.split("\nmain:").next())
        .expect("call_via_global in asm_listing");
    let hl_stores = fn_asm
        .lines()
        .filter(|l| l.trim().starts_with("ld (") && l.trim().ends_with(", hl"))
        .count();
    assert_eq!(
        hl_stores, 0,
        "issue #176: fn pointer must not be spilled to RAM in call_via_global:\n{fn_asm}"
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
            "Z80 timeout on #176:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x034E,
        "Z80 mismatch on #176:\n{}",
        out.asm_listing
    );
}

#[test]
fn z80_e2e_issue177_phase_b_naked_fn_abi_fn_ptr_and_inline_data() {
    let src = r#"
        struct Ball {
            x: u8,
            y: u8,
            vx: u8,
        }

        #[stack(4)]
        pub type StepFn = extern "asm" fn(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F);

        #[naked]
        #[stack(4)]
        #[wcet(120T)]
        pub fn step_ball(b: &mut Ball in HL, k: u8 in A) -> u8 in A clobbers(A, B, C, H, L, F) {
            asm!(
                "ld b, a\n",
                "push hl\n",
                "ld c, {offset_of(Ball, vx)}\n",
                "ld a, l\n",
                "add a, c\n",
                "ld l, a\n",
                "jr nc, 1$\n",
                "inc h\n",
                "1$:\n",
                "ld c, (hl)\n",
                "pop hl\n",
                "ld a, (hl)\n",
                "2$:\n",
                "add a, c\n",
                "djnz 2$\n",
                "ld c, a\n",
                "ld a, (.Lbonus)\n",
                "add a, c\n",
                "ld (hl), a\n",
                "ret\n",
                ".Lbonus:\n",
                ".db 0x05\n",
            );
        }

        static mut G_BALL: Ball;

        pub fn main() -> u16 {
            G_BALL.x = 10u8;
            G_BALL.y = 20u8;
            G_BALL.vx = 3u8;
            // Direct call: x = 10 + 3*2 + 5 = 21 (0x15)
            let r1: u8 = step_ball(&mut G_BALL, 2u8);
            // Indirect call via typed fn ptr (#169): x = 21 + 3*3 + 5 = 35 (0x23)
            let fp: StepFn = step_ball;
            let r2: u8 = fp(&mut G_BALL, 3u8);
            ((r1 as u16) << 8u16) | (r2 as u16)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile #177 Phase B");
    let out = compile_z80(&prog).expect("z80 compile #177 Phase B");
    assert!(
        out.stack_analysis.max_stack_bytes.is_some(),
        "#[naked] with #[stack(4)] must keep stack depth bounded, unknowns={:?}",
        out.stack_analysis.unknowns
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
            "Z80 timeout on #177 Phase B:\n{}",
            out.asm_listing
        );
        cpu.step(&mut hal);
    }
    assert_eq!(
        cpu.hl(),
        0x1523,
        "Z80 mismatch on #177 Phase B:\n{}",
        out.asm_listing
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
fn z80_e2e_issue183_smc_singleton_methods_drop_self_and_use_reg_args() {
    let src = r#"
        static mut HITS: u8 = 0u8;

        #[dispatch(patchable)]
        machine M {
            acc: u8,
            state A;
            state B;
            transitions { A -> B; B -> A; }
            on A {
                fn nudge(&mut self, dir: u8) { HITS = HITS +% dir; }
                fn tick(&mut self) { HITS = HITS +% 1u8; }
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc +% x +% y;
                }
                fn flip(&mut self) { transit B; }
            }
            on B {
                fn nudge(&mut self, dir: u8) { HITS = HITS -% dir; }
                fn tick(&mut self) {}
                fn add2(&mut self, x: u8, y: u8) {
                    self.acc = self.acc -% x +% y;
                }
                fn flip(&mut self) { transit A; }
            }
            initial A;
        }

        static mut G_M: M = M::new();

        #[inline(never)]
        pub fn asm_nudge(dir: u8) { G_M.nudge(dir); }
        #[inline(never)]
        pub fn asm_tick() { G_M.tick(); }
        #[inline(never)]
        pub fn asm_add2(x: u8, y: u8) { G_M.add2(x, y); }

        pub fn main() -> u8 {
            asm_tick();           // A: HITS = 1
            asm_nudge(10u8);      // A: HITS = 11
            asm_add2(4u8, 7u8);   // A: acc = 11
            G_M.flip();           // A -> B
            asm_tick();           // B: HITS = 11
            asm_nudge(3u8);       // B: HITS = 8
            asm_add2(2u8, 5u8);   // B: acc = 11 - 2 + 5 = 14
            if HITS != 8u8 { return 1u8; }
            if G_M.acc != 14u8 { return 2u8; }
            0u8
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #183");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("z80 release compile #183");

    let extract_fn = |name: &str| -> String {
        let mut body = Vec::new();
        let mut in_fn = false;
        let label = format!("{name}:");
        let prefix = format!("{name}_");
        for line in out.asm_listing.lines() {
            if line == label {
                in_fn = true;
                continue;
            }
            if in_fn {
                if !line.is_empty()
                    && !line.starts_with(' ')
                    && !line.starts_with(&prefix)
                    && line.ends_with(':')
                {
                    break;
                }
                if !line.trim().is_empty() {
                    body.push(line.trim());
                }
            }
        }
        body.join("\n")
    };

    let nudge_asm = extract_fn("asm_nudge");
    let tick_asm = extract_fn("asm_tick");
    assert_eq!(
        nudge_asm, "jp M_disp_nudge",
        "issue #183: asm_nudge must tail-call directly without self load or arg spill:\n{nudge_asm}"
    );
    assert_eq!(
        tick_asm, "jp M_disp_tick",
        "issue #183: asm_tick must tail-call directly without self load:\n{tick_asm}"
    );

    // Runtime verification.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.pc = out.code_origin;
    cpu.sp = 0xBFFF;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #183");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.a, 0, "issue #183 runtime failed at step {}", cpu.a);
}

#[test]
fn z80_e2e_issue585_loop_iv_in_a_across_non_const_extern_call() {
    // Reproduces #585 (`render_reticles` in bbb88):
    // 1. Loop IV `s` passed ONLY in `A` while `B` is RAM-sourced and `C, D, E` are `(ix + d)`
    //    struct fields. `s` must stay in a register (0 `__aun_ram` ops) AND eager scheduling of
    //    non-conflicting RAM args avoids `push af / pop af`.
    // 2. Loop IV `s` passed ONLY in `A` while ALL four non-A args (`B, C, D, E`) are RAM-sourced
    //    globals. `s` still stays in a register via `ld a, src_r; push af; ...; pop af` with
    //    exact Z80 runtime behavior when the extern clobbers `BC` and `DE`.
    let src = r#"
extern "asm" {
    fn _update_reticle_slot(
        slot: u8 in A,
        show: u8 in B,
        tidx: u8 in C,
        clr0: u8 in D,
        clr1: u8 in E,
    );
}

struct RetDef {
    tidx: u8,
    c1: u8,
    c2: u8,
}

const RET_DEFS: [RetDef; 6] = [
    RetDef { tidx: 1, c1: 2, c2: 3 },
    RetDef { tidx: 4, c1: 5, c2: 6 },
    RetDef { tidx: 7, c1: 8, c2: 9 },
    RetDef { tidx: 2, c1: 3, c2: 4 },
    RetDef { tidx: 5, c1: 6, c2: 7 },
    RetDef { tidx: 8, c1: 9, c2: 1 },
];

static mut G_LOG_SUM: u16 = 0;
static mut G_SHOW: u8 = 0;
static mut G_B: u8 = 0;
static mut G_C: u8 = 0;
static mut G_D: u8 = 0;
static mut G_E: u8 = 0;

#[inline(never)]
pub fn render_reticles_ix() {
    for s in 0u8..6u8 {
        let rd: &RetDef = &RET_DEFS[s];
        _update_reticle_slot(s, G_SHOW, rd.tidx, rd.c1, rd.c2);
    }
}

#[inline(never)]
pub fn render_reticles_all_ram() {
    for s in 0u8..6u8 {
        _update_reticle_slot(s, G_B, G_C, G_D, G_E);
    }
}

pub fn main() -> u8 {
    G_LOG_SUM = 0u16;
    G_SHOW = 3u8;
    render_reticles_ix();
    // Weighted sum: A + 2*B + 3*C + 4*D + 5*E
    // sum(s) = 15
    // sum(show) = 6*3 = 18 -> *2 = 36
    // sum(tidx) = 1+4+7+2+5+8 = 27 -> *3 = 81
    // sum(c1) = 2+5+8+3+6+9 = 33 -> *4 = 132
    // sum(c2) = 3+6+9+4+7+1 = 30 -> *5 = 150
    // total = 15 + 36 + 81 + 132 + 150 = 414
    if G_LOG_SUM != 414u16 {
        return 1u8;
    }

    G_LOG_SUM = 0u16;
    G_B = 2u8;
    G_C = 5u8;
    G_D = 7u8;
    G_E = 11u8;
    render_reticles_all_ram();
    // sum(s) = 15
    // per-iter non-A = 2*2 + 3*5 + 4*7 + 5*11 = 4 + 15 + 28 + 55 = 102
    // total = 15 + 6 * 102 = 627
    if G_LOG_SUM != 627u16 {
        return 2u8;
    }
    0u8
}
"#;
    let ext_asm = r#"
_update_reticle_slot:
    ; Accumulate A + 2*B + 3*C + 4*D + 5*E into G_LOG_SUM, and clobber BC/DE.
    push de
    ld h, 0x00
    ld l, a
    ld d, 0x00
    ld e, b
    add hl, de
    add hl, de
    ld e, c
    add hl, de
    add hl, de
    add hl, de
    pop bc          ; B = orig D, C = orig E
    ld e, b
    add hl, de
    add hl, de
    add hl, de
    add hl, de
    ld e, c
    add hl, de
    add hl, de
    add hl, de
    add hl, de
    add hl, de
    ex de, hl
    ld hl, (G_LOG_SUM)
    add hl, de
    ld (G_LOG_SUM), hl
    ld bc, 0xA55A
    ld de, 0x5AA5
    ret
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #585");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        let out = aun_z80::compile_z80_with_options(&prog, &[ext_asm], CompileOptions::release())
            .expect("z80 #585");

        let extract = |fn_name: &str| -> String {
            let label = format!("{fn_name}:");
            let prefix = format!("{fn_name}_");
            out.asm_listing
                .lines()
                .skip_while(|l| l.trim() != label)
                .skip(1)
                .take_while(|l| {
                    let t = l.trim();
                    !t.ends_with(':') || t.starts_with(&prefix)
                })
                .collect::<Vec<_>>()
                .join("\n")
        };

        let ix_body = extract("render_reticles_ix");
        // Only the 1 global read (`G_SHOW`) should touch `__aun_ram`; zero spills/stores of `s`!
        let ix_ram_stores = ix_body
            .lines()
            .filter(|l| l.trim().starts_with("ld (__aun_ram"))
            .count();
        let ix_ram_ops = ix_body.lines().filter(|l| l.contains("__aun_ram")).count();
        let ix_push_af = ix_body.lines().filter(|l| l.trim() == "push af").count();
        assert_eq!(
            ix_ram_stores, 0,
            "issue #585 ({goal:?}): expected 0 __aun_ram stores (spills) in render_reticles_ix:\n{ix_body}"
        );
        assert_eq!(
            ix_ram_ops, 1,
            "issue #585 ({goal:?}): expected only 1 __aun_ram access (G_SHOW) in render_reticles_ix:\n{ix_body}"
        );
        assert_eq!(
            ix_push_af, 0,
            "issue #585 ({goal:?}): expected 0 push af in render_reticles_ix:\n{ix_body}"
        );

        let all_ram_body = extract("render_reticles_all_ram");
        // Only the 4 global reads (`G_B`, `G_C`, `G_D`, `G_E`) should touch `__aun_ram`;
        // zero spills/stores of `s`!
        let all_ram_stores = all_ram_body
            .lines()
            .filter(|l| l.trim().starts_with("ld (__aun_ram"))
            .count();
        let all_ram_ops = all_ram_body
            .lines()
            .filter(|l| l.contains("__aun_ram"))
            .count();
        assert_eq!(
            all_ram_stores, 0,
            "issue #585 ({goal:?}): expected 0 __aun_ram stores (spills) in render_reticles_all_ram:\n{all_ram_body}"
        );
        assert!(
            all_ram_ops <= 4,
            "issue #585 ({goal:?}): expected at most 4 __aun_ram accesses (G_B..G_E, or fewer via #623 HL walk) in render_reticles_all_ram, got {all_ram_ops}:\n{all_ram_body}"
        );

        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 100_000);
        assert_eq!(
            cpu.a, 0,
            "issue #585 ({goal:?}) Z80 runtime failed at check {}:\nix:\n{ix_body}\nall_ram:\n{all_ram_body}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue606_ranged_u8_widened_to_u16_avoids_mul16() {
    let src = r#"
#[inline(never)]
pub fn s5b_tele_lerp_pair(p0: u8, p1: u8, k: u8 in 0..=7) -> u16 {
    let neg: bool = p1 < p0;
    let diff: u16 = (if neg { p0 -% p1 } else { p1 -% p0 }) as u16;
    let prod0: u16 = diff *% (k as u16);
    let q: u16 = prod0 >> 3u16;
    if neg {
        (p0 as u16) -% q
    } else {
        (p0 as u16) +% q
    }
}

#[inline(never)]
pub fn mul_u16_by_ranged_u8_15(x: u16, k: u8 in 0..=15) -> u16 {
    x *% (k as u16)
}

pub fn main() -> u8 {
    let mut k: u8 in 0..=7 = 0u8;
    loop {
        let a = s5b_tele_lerp_pair(20u8, 180u8, k);
        let exp_a: u16 = 20u16 +% ((160u16 *% (k as u16)) >> 3u16);
        if a != exp_a {
            return 1u8;
        }
        let b = s5b_tele_lerp_pair(220u8, 60u8, k);
        let exp_b: u16 = 220u16 -% ((160u16 *% (k as u16)) >> 3u16);
        if b != exp_b {
            return 2u8;
        }
        if k == 7u8 {
            break;
        }
        k = (k +% 1u8) as| u8 in 0..=7;
    }
    if mul_u16_by_ranged_u8_15(1234u16, 13u8) != 16042u16 {
        return 3u8;
    }
    if mul_u16_by_ranged_u8_15(1234u16, 0u8) != 0u16 {
        return 4u8;
    }
    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #606");
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        prog.opt_goal = goal;
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #606");
        let fn_body = |name: &str| {
            out.asm_listing
                .lines()
                .skip_while(|l| l.trim() != format!("{name}:"))
                .skip(1)
                .take_while(|l| {
                    !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_"))
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let b1 = fn_body("s5b_tele_lerp_pair");
        let b2 = fn_body("mul_u16_by_ranged_u8_15");
        assert!(
            !b1.contains("__aun_mul16"),
            "issue #606 ({goal:?}): s5b_tele_lerp_pair must avoid __aun_mul16:\n{b1}"
        );
        assert!(
            !b2.contains("__aun_mul16"),
            "issue #606 ({goal:?}): mul_u16_by_ranged_u8_15 must avoid __aun_mul16:\n{b2}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(
            cpu.a, 0,
            "issue #606 ({goal:?}) runtime failed at check {}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue609_clamp16_to_u8_uses_h_zero_fast_path() {
    let src = r#"
#[inline(never)]
pub fn clamp_i16_mid(v: i16) -> u8 {
    v as| u8 in 20..=224
}

#[inline(never)]
pub fn clamp_i16_full(v: i16) -> u8 {
    v as| u8 in 0..=255
}

#[inline(never)]
pub fn clamp_i16_lo_only(v: i16) -> u8 {
    v as| u8 in 10..=255
}

#[inline(never)]
pub fn clamp_i16_hi_only(v: i16) -> u8 {
    v as| u8 in 0..=200
}

#[inline(never)]
pub fn clamp_u16_mid(v: u16) -> u8 {
    v as| u8 in 10..=200
}

#[inline(never)]
pub fn clamp_u16_hi_only(v: u16) -> u8 {
    v as| u8 in 0..=200
}

static mut G_OUT: u8 = 0u8;

#[inline(never)]
pub fn clamp_i16_store_mid(v: i16) -> u8 {
    let x: u8 = (v >> 6i16) as| u8 in 24..=248;
    G_OUT = x;
    x +% 1u8
}

pub fn main() -> u8 {
    if clamp_i16_mid(-32767i16 -% 1i16) != 20u8 { return 1u8; }
    if clamp_i16_mid(-1i16) != 20u8 { return 2u8; }
    if clamp_i16_mid(0i16) != 20u8 { return 3u8; }
    if clamp_i16_mid(19i16) != 20u8 { return 4u8; }
    if clamp_i16_mid(20i16) != 20u8 { return 5u8; }
    if clamp_i16_mid(100i16) != 100u8 { return 6u8; }
    if clamp_i16_mid(224i16) != 224u8 { return 7u8; }
    if clamp_i16_mid(225i16) != 224u8 { return 8u8; }
    if clamp_i16_mid(255i16) != 224u8 { return 9u8; }
    if clamp_i16_mid(256i16) != 224u8 { return 10u8; }
    if clamp_i16_mid(32767i16) != 224u8 { return 11u8; }

    if clamp_i16_full(-100i16) != 0u8 { return 12u8; }
    if clamp_i16_full(0i16) != 0u8 { return 13u8; }
    if clamp_i16_full(123i16) != 123u8 { return 14u8; }
    if clamp_i16_full(255i16) != 255u8 { return 15u8; }
    if clamp_i16_full(256i16) != 255u8 { return 16u8; }

    if clamp_i16_lo_only(-1i16) != 10u8 { return 17u8; }
    if clamp_i16_lo_only(9i16) != 10u8 { return 18u8; }
    if clamp_i16_lo_only(10i16) != 10u8 { return 19u8; }
    if clamp_i16_lo_only(255i16) != 255u8 { return 20u8; }
    if clamp_i16_lo_only(500i16) != 255u8 { return 21u8; }

    if clamp_i16_hi_only(-1i16) != 0u8 { return 22u8; }
    if clamp_i16_hi_only(0i16) != 0u8 { return 23u8; }
    if clamp_i16_hi_only(200i16) != 200u8 { return 24u8; }
    if clamp_i16_hi_only(201i16) != 200u8 { return 25u8; }
    if clamp_i16_hi_only(300i16) != 200u8 { return 26u8; }

    if clamp_u16_mid(0u16) != 10u8 { return 27u8; }
    if clamp_u16_mid(9u16) != 10u8 { return 28u8; }
    if clamp_u16_mid(10u16) != 10u8 { return 29u8; }
    if clamp_u16_mid(200u16) != 200u8 { return 30u8; }
    if clamp_u16_mid(201u16) != 200u8 { return 31u8; }
    if clamp_u16_mid(256u16) != 200u8 { return 32u8; }
    if clamp_u16_mid(65535u16) != 200u8 { return 33u8; }

    if clamp_u16_hi_only(0u16) != 0u8 { return 34u8; }
    if clamp_u16_hi_only(200u16) != 200u8 { return 35u8; }
    if clamp_u16_hi_only(201u16) != 200u8 { return 36u8; }
    if clamp_u16_hi_only(65535u16) != 200u8 { return 37u8; }

    if clamp_i16_store_mid(-640i16) != 25u8 || G_OUT != 24u8 { return 38u8; }
    if clamp_i16_store_mid(6400i16) != 101u8 || G_OUT != 100u8 { return 39u8; }
    if clamp_i16_store_mid(20000i16) != 249u8 || G_OUT != 248u8 { return 40u8; }
    0u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #609");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #609");
    let fn_body = |name: &str| {
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != format!("{name}:"))
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_")))
            .collect::<Vec<_>>()
            .join("\n")
    };
    for name in [
        "clamp_i16_mid",
        "clamp_i16_full",
        "clamp_i16_lo_only",
        "clamp_i16_hi_only",
        "clamp_u16_mid",
        "clamp_u16_hi_only",
        "clamp_i16_store_mid",
    ] {
        let body = fn_body(name);
        assert!(
            !body.contains("__aun_cmp_s16"),
            "issue #609: {name} must not call __aun_cmp_s16:\n{body}"
        );
        assert!(
            !body.contains("sbc hl, de"),
            "issue #609: {name} must not emit 16-bit sbc hl, de compare:\n{body}"
        );
    }
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 500_000);
    assert_eq!(cpu.a, 0, "issue #609 runtime failed at check {}", cpu.a);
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
