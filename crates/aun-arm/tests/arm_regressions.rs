use aun_arm::{CompileOptions, compile_arm};

#[test]
fn issue910_hot_byte_copy_is_unrolled() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        static mut BUF: [u8; 64];
        #[hot]
        #[inline(never)]
        fn shift_scope() {
            for i in 0u8..48u8 { BUF[i] = BUF[i +% 16u8]; }
        }
        pub fn main() { shift_scope(); }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let body = out.asm_listing.split("// fn shift_scope").nth(1).unwrap();
    let body = body.split("// fn ").next().unwrap();
    assert!(body.matches("    str").count() >= 4, "{body}");
}

#[test]
fn issue911_avoid_materializing_shifted_mask() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        volatile static mut OUT: u32 @ 0x20040100;
        #[inline(never)]
        pub fn pack(x: u32) {
            OUT = 0x007F5304u32 | (((x >> 8u32) & 0xFFu32) << 24u32);
        }
        pub fn main() { pack(OUT); }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let body = out
        .asm_listing
        .split("// fn pack")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(!body.contains("0xFF00") && body.contains("lsl"), "{body}");
}

#[allow(dead_code)]
#[path = "support/thumb_vm.rs"]
mod thumb_vm;

#[test]
fn issue915_predicate_wrapping_negate_for_abs() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        volatile static mut IN: i32 @ 0x20040100;
        volatile static mut OUT: [i32;4] @ 0x20040200;
        #[inline(never)]
        pub fn magnitude(x:i32)->i32 { let a = if x < 0i32 {0i32 -% x} else {x}; IN = a; a }
        pub fn main() {
            IN = -23i32;
            OUT[0] = magnitude(IN);
            IN = 17i32;
            OUT[1] = magnitude(IN);
            IN = 0i32;
            OUT[2] = magnitude(IN);
            IN = 0x80000000u32 as i32;
            OUT[3] = magnitude(IN);
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    let body = out
        .asm_listing
        .split("// fn magnitude")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(body.contains("it lt\n    rsblt"), "{body}");
    let mut vm = thumb_vm::ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    assert!(matches!(vm.run(100000), thumb_vm::StopReason::HaltLoop(_)));
    for (i, v) in [23, 17, 0, 0x80000000].into_iter().enumerate() {
        assert_eq!(vm.read32(0x20040200 + i as u32 * 4), v);
    }
}

#[test]
fn issue927_spin_header_does_not_make_request_base_cold() {
    use aun_ir::{BasicBlock, IntType, IrInst, IrType, Terminator};
    let mut p = aun_front::compile_str(
        0,
        r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp @ 0x20081000..0x20081FFF;
        }
        static mut DATA: u32;
        pub fn main() {}
    "#,
    )
    .unwrap();
    // One free register. The buffer base is used twice per request, the
    // captured value once. Neither is accessed while waiting for the FIFO.
    let ty = IrType::Int(IntType::U32);
    let load = |dst| IrInst::LoadPtr {
        dst,
        addr: 0,
        ty: ty.clone(),
        volatile: true,
    };
    let f = &mut p.functions[0];
    f.next_val = 5;
    f.blocks = vec![
        BasicBlock {
            id: 0,
            insts: vec![IrInst::AddrGlobal { dst: 0, global: 0 }, load(1)],
            term: Terminator::Goto(1),
        },
        BasicBlock {
            id: 1,
            insts: vec![IrInst::ConstBool { dst: 2, val: false }],
            term: Terminator::Branch {
                cond: 2,
                then_bb: 1,
                else_bb: 2,
            },
        },
        BasicBlock {
            id: 2,
            insts: vec![
                load(3),
                IrInst::StorePtr {
                    addr: 0,
                    val: 1,
                    ty,
                    volatile: true,
                },
            ],
            term: Terminator::Goto(1),
        },
    ];
    let alloc = aun_ir::regalloc::allocate_cross_block_regs(
        &p,
        &p.functions[0],
        &[(0, 4), (1, 4), (2, 1), (3, 4)].into(),
        4,
        1,
    );
    assert_eq!(alloc.val_regs.get(&0), Some(&0), "{alloc:?}");
}

#[test]
fn unroll_goal_and_local_overrides() {
    use aun_ir::OptGoal::{Size, Speed};
    let stores = |goal, file_goal: Option<aun_ir::OptGoal>, attr: &str, hint: &str| {
        let src = format!(
            r#"
            target pico2 : arm(cortex_m33) {{
                space XipFlash @ 0x10000000..0x103FFFFF;
                space SramCode @ 0x20000000..0x2003FFFF;
                space SramData @ 0x20040000..0x2007FFFF;
                stack Msp @ 0x20081000..0x20081FFF;
            }}
            static mut BUF: [u32; 64];
            {attr}
            #[inline(never)]
            pub fn shift_scope() {{
                {hint}
                for i in 0u32..25u32 {{ BUF[i] = BUF[i +% 25u32] ^ i; }}
            }}
            pub fn main() {{ shift_scope(); }}
        "#
        );
        let mut prog = aun_front::compile_str(0, &src).unwrap();
        prog.opt_goal = goal;
        if let Some(g) = file_goal {
            prog.functions
                .iter_mut()
                .find(|f| f.name == "shift_scope")
                .unwrap()
                .opt_goal = Some(g);
        }
        let out = compile_arm(&prog, CompileOptions::release()).unwrap();
        let body = out
            .asm_listing
            .split("// fn shift_scope")
            .nth(1)
            .unwrap()
            .split("// fn ")
            .next()
            .unwrap();
        body.matches("    str").count()
    };
    let speed = stores(Speed, None, "", "");
    let size = stores(Size, None, "", "");
    assert!(speed > size, "speed={speed}, size={size}");
    assert_eq!(stores(Size, None, "#[hot]", ""), speed);
    assert_eq!(stores(Speed, Some(Size), "", ""), size);
    assert_eq!(stores(Size, Some(Speed), "", ""), speed);
    assert_eq!(stores(Size, None, "", "#[unroll(95%)]"), speed);
    assert_eq!(stores(Size, None, "#[hot]", "#[unroll(0%)]"), size);
}

#[test]
fn issue929_fast_burst_startup_and_pre_init_hook() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        // Fixed-address MMIO log (allowed inside `#[pre_init]`).
        volatile static mut CLK_CTRL: u32 @ 0xD0000010;
        // Fixed-address result output.
        static mut OUT: [u32; 6] @ 0x20040800;

        // Large `.bss` array with non-32B-aligned tail (101 bytes = 3*32 + 1*4 + 1).
        static mut BSS_BUF: [u8; 101];
        // Large initialized `.data` array with non-32B-aligned tail (39 bytes = 1*32 + 1*4 + 3).
        static mut INIT_BUF: [u8; 39] = [
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8,
            25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            33u8, 34u8, 35u8, 36u8, 37u8, 38u8, 39u8,
        ];
        const PLL_CFG: u32 = 0xCAFE_1500u32;

        fn xip_helper(v: u32) -> u32 {
            v ^ 0x55u32
        }

        #[pre_init]
        fn early_clock_setup() {
            CLK_CTRL = xip_helper(PLL_CFG);
        }

        #[hot]
        #[inline(never)]
        fn sram_compute(a: u32, b: u32) -> u32 {
            let mut acc: u32 = a;
            for i in 0u32..8u32 {
                acc = (acc *% 3u32) +% b +% i;
            }
            acc
        }

        pub fn main() {
            CLK_CTRL = 0xDEAD_BEEFu32;
            let mut bss_or: u32 = 0u32;
            for i in 0u32..101u32 {
                bss_or = bss_or | (BSS_BUF[i] as u32);
            }
            let mut init_sum: u32 = 0u32;
            for i in 0u32..39u32 {
                init_sum = init_sum +% (INIT_BUF[i] as u32);
            }
            OUT[0] = bss_or;
            OUT[1] = init_sum;
            OUT[2] = INIT_BUF[0] as u32;
            OUT[3] = INIT_BUF[38] as u32;
            OUT[4] = sram_compute(7u32, 11u32);
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm compile");
    let startup = out
        .asm_listing
        .split("__aun_start:")
        .nth(1)
        .unwrap()
        .split("__aun_halt:")
        .next()
        .unwrap();
    assert!(
        startup.contains("stmia r0!, {r2-r9}"),
        "expected 32-byte stmia burst for .bss zero-fill:\n{startup}"
    );
    assert!(
        startup.contains("ldmia r0!, {r3-r10}") && startup.contains("stmia r1!, {r3-r10}"),
        "expected 32-byte ldmia/stmia burst for SRAM code & .data copy:\n{startup}"
    );
    let pre_init_pos = startup
        .find("early_clock_setup")
        .expect("pre_init call in __aun_start");
    let stmia_pos = startup.find("stmia ").expect("stmia burst in __aun_start");
    assert!(
        pre_init_pos < stmia_pos,
        "`#[pre_init]` must run before SRAM code copy and .bss zero-fill:\n{startup}"
    );

    let mut vm = thumb_vm::ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    // Pre-poison SRAM `.bss` area with 0xA5 so we verify every single byte is cleared!
    for addr in 0x2004_0000u32..0x2004_0200u32 {
        vm.write8(addr, 0xA5);
    }
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, thumb_vm::StopReason::HaltLoop(_)),
        "expected HaltLoop, got {stop:?}"
    );
    // Verify `#[pre_init]` wrote MMIO before `main`.
    assert_eq!(
        vm.mmio_writes,
        vec![
            (0xD000_0010, 0xCAFE_1500 ^ 0x55),
            (0xD000_0010, 0xDEAD_BEEF),
        ]
    );
    // Verify `.bss` was completely zeroed (all 101 bytes).
    assert_eq!(vm.read32(0x2004_0800), 0);
    // Verify `.data` was copied intact (sum 1..=39 = 780, first=1, last=39).
    assert_eq!(vm.read32(0x2004_0804), 780);
    assert_eq!(vm.read32(0x2004_0808), 1);
    assert_eq!(vm.read32(0x2004_080C), 39);
    // Verify SRAM-resident `#[hot]` function copied and executed accurately.
    let mut expected = 7u32;
    for i in 0u32..8u32 {
        expected = expected.wrapping_mul(3).wrapping_add(11).wrapping_add(i);
    }
    assert_eq!(vm.read32(0x2004_0810), expected);
}

#[test]
fn issue929_pre_init_rejects_sram_callee_and_bss_global_access() {
    let base_target = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
    "#;

    // 1. Calling a `#[hot]` (SRAM-resident) function from `#[pre_init]` must fail.
    let sram_src = format!(
        "{base_target}\n#[hot]\n#[inline(never)]\nfn hot_helper() {{}}\n#[pre_init]\nfn early() {{ hot_helper(); }}\npub fn main() {{}}"
    );
    let prog = aun_front::compile_str(0, &sram_src).expect("front-end compile");
    let err = compile_arm(&prog, CompileOptions::release())
        .expect_err("pre_init calling SRAM function must be rejected");
    assert!(err.contains("SRAM-resident"), "unexpected error: {err}");

    // 2. Accessing a non-fixed `.bss` global from `#[pre_init]` must fail.
    let bss_src = format!(
        "{base_target}\nstatic mut FLAG: u32;\n#[pre_init]\nfn early() {{ FLAG = 1u32; }}\npub fn main() {{}}"
    );
    let prog = aun_front::compile_str(0, &bss_src).expect("front-end compile");
    let err = compile_arm(&prog, CompileOptions::release())
        .expect_err("pre_init touching .bss global must be rejected");
    assert!(err.contains("FLAG"), "unexpected error: {err}");

    // 3. `#[pre_init]` with parameters must fail at front-end check.
    let sig_src = format!(
        "{base_target}\n#[pre_init]\nfn early(x: u32) {{ let _ = x; }}\npub fn main() {{}}"
    );
    assert!(
        aun_front::compile_str(0, &sig_src).is_err(),
        "pre_init with parameters must be rejected"
    );
}

#[test]
fn issue930_shifted_mask_ubfx_and_ldrb_mov_coalesce() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        static mut READ_MAP: [u8; 16];
        static mut PRG_CACHE: [u8; 4096];
        volatile static mut PIO0_TXF1: u32 @ 0x50200014;
        volatile static mut PIO0_RXF0: u32 @ 0x50200020;

        #[hot]
        #[inline(never)]
        pub fn read_step(bus: u32) {
            let block: u32 = READ_MAP[(bus >> 12u32) & 15u32] as u32;
            if likely(block != 255u32) {
                PIO0_TXF1 = PRG_CACHE[((block << 8u32) +% (bus & 0xFFu32)) & 0xFFFu32] as u32;
            }
        }

        pub fn main() {
            READ_MAP[3] = 2u8;
            PRG_CACHE[0x234u32] = 0xABu8;
            read_step(0x3034u32);
            read_step(PIO0_RXF0);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm compile");
    let body = out
        .asm_listing
        .split("// fn read_step")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(
        body.contains("ubfx ") && body.contains(", #12, #4"),
        "#930: expected `ubfx rD, rX, #12, #4` instead of shifted `and`:\n{body}"
    );
    assert!(
        !body.contains("lsr #12"),
        "#930: shifted `and ..., lsr #12` should be lowered to `ubfx`:\n{body}"
    );
    // Ensure no `ldrb rT, ...; mov rD, rT; cmp rD, #255` copy between ldrb and cmp.
    let lines: Vec<&str> = body.lines().map(str::trim).collect();
    for w in lines.windows(3) {
        assert!(
            !(w[0].starts_with("ldrb ") && w[1].starts_with("mov ") && w[2].starts_with("cmp ")),
            "#930: unexpected mov between ldrb and cmp:\n{body}"
        );
    }
}

#[test]
fn issue931_bus_loop_sinks_cold_pending_load_and_keeps_likely_base_in_reg() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        static mut BANK_MAP: [u8; 4];
        static mut PCM: [u8; 32768];
        static mut REGS: [u32; 8];
        volatile static mut PIO_FSTAT: u32 @ 0x50200004;
        volatile static mut PIO_TXF: u32 @ 0x50200010;
        volatile static mut PIO_RXF: u32 @ 0x50200020;

        #[hot]
        #[inline(never)]
        pub fn bus_loop() {
            let mut pending: u32 = 0u32;
            let mut sreg: u32 = 0x10u32;
            let mut mask: u32 = 0xE000u32;
            while true {
                let st: u32 = PIO_FSTAT;
                let bus: u32 = PIO_RXF;
                if (st & 0x0100_0000u32) == 0u32 {
                    if pending != 0u32 {
                        REGS[0] = pending ^ sreg;
                        pending = 0u32;
                    }
                    continue;
                }
                if likely((bus & 0x8000u32) == 0u32) {
                    let blk: u32 = BANK_MAP[(bus >> 13u32) & 3u32] as u32;
                    let idx: u32 = (blk << 13u32) +% (bus & 0x1FFFu32);
                    PIO_TXF = PCM[idx & 0x7FFFu32] as u32;
                } else {
                    pending = (pending << 1u32) | (bus & 1u32);
                    sreg = (sreg >> 1u32) ^ (bus & mask);
                    mask = mask ^ 0x2000u32;
                    REGS[1] = sreg;
                    REGS[2] = pending;
                }
            }
        }

        pub fn main() { bus_loop(); }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm compile");
    let body = out
        .asm_listing
        .split("// fn bus_loop")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    // Verify the hot poll header has no `mov` copy of untouched `pending`, and the `likely()`
    // read block keeps PCM/BANK_MAP bases in registers with zero `[r9, #...]` reloads.
    let poll_blk = body
        .split("\n__bus_loop_0__bb")
        .find(|blk| blk.contains("#16777216"))
        .unwrap_or_else(|| panic!("expected poll header block:\n{body}"));
    assert!(
        !poll_blk.contains("    mov "),
        "#931: hot poll header should not copy untouched `pending`:\n{poll_blk}"
    );
    let likely_blk = body
        .split("\n__bus_loop_0__bb")
        .find(|blk| blk.contains(", #13, #2"))
        .unwrap_or_else(|| panic!("expected likely read block with ubfx #13, #2:\n{body}"));
    assert!(
        !likely_blk.contains("[r9,"),
        "#931: likely() read path should keep PCM/BANK_MAP bases in registers without [r9] reload:\n{likely_blk}\n--- full ---\n{body}"
    );
}

#[test]
fn issue937_leaf_loop_hoists_movw_movt_mask_and_falls_through_to_latch() {
    let src = r#"
        target RP2350: arm(cortex_m33) {
            space Xip      @ 0x10000000..0x100FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        static mut BUF: [u32; 4096] = [0u32; 4096];
        volatile static mut OUT: [u32; 2] @ 0x2004_0200;

        #[inline(never)]
        pub fn scan(pos: u32, limit: u32) -> u32 {
            let mut n: u32 = 0u32;
            while n < limit {
                if (BUF[(pos +% n) & 4095u32] & 0x0100_FFE0u32) == 0x0000_C000u32 {
                    return n;
                }
                n = n +% 1u32;
            }
            limit
        }

        pub fn main() {
            BUF[15] = 0x0000_C000u32;
            OUT[0] = scan(10u32, 32u32);
            OUT[1] = scan(20u32, 32u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #937");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #937");
    let body = out
        .asm_listing
        .split("// fn scan")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    let lines: Vec<&str> = body.lines().collect();
    let backedge_idx = lines
        .iter()
        .rposition(|l| l.trim().starts_with("blo "))
        .expect("expected blo backedge");
    let hdr_lbl = format!(
        "{}:",
        lines[backedge_idx].trim().strip_prefix("blo ").unwrap()
    );
    let loop_hdr_idx = lines
        .iter()
        .position(|l| l.trim() == hdr_lbl)
        .expect("expected loop header label");
    let loop_body = lines[loop_hdr_idx..=backedge_idx].join("\n");
    assert!(
        !loop_body.contains("movw ") && !loop_body.contains("movt "),
        "#937: movw/movt mask must be hoisted out of the scan loop:\n{body}"
    );
    assert!(
        !loop_body.contains("bne "),
        "#937: loop should fall through to latch instead of taking `bne` over early return:\n{body}"
    );
    let mut vm = thumb_vm::ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    assert!(matches!(vm.run(100_000), thumb_vm::StopReason::HaltLoop(_)));
    assert_eq!(vm.read32(0x2004_0200), 5, "#937: scan(10, 32) == 5");
    assert_eq!(vm.read32(0x2004_0204), 32, "#937: scan(20, 32) == 32");
}

#[test]
fn issue938_dead_frame_store_elim_follows_tbb_targets() {
    let src = r#"
        target repro : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramData : ram         @ 0x20000000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }
        volatile static mut IN: u32 @ 0x50200004;
        volatile static mut IN2: u32 @ 0x50300004;
        volatile static mut OUT: [u32; 4] @ 0x50400128;
        static mut A: [u32; 64];
        static mut E: u32 = 0u32;
        static mut F: u32 = 0u32;

        #[inline(never)]
        fn other(x: u32) -> u32 { E = E +% x; E }

        pub fn main() {
            let mut p: u32 = 0u32;
            let mut q: u32 = 0u32;
            let mut r: u32 = 0u32;
            let mut s: u32 = 0u32;
            loop {
                let x: u32 = IN;
                let y: u32 = IN2;
                q = q +% x;
                r = r ^ y;
                s = s +% (x ^ p);
                if x >= 8u32 { p = other(q); }
                else if x == 1u32 { p = other(r); }
                else if x == 4u32 { p = other(s); }
                else if x == 2u32 { p = other(p); }
                else {
                    OUT[0u32] = A[2u32] | E;
                    OUT[1u32] = A[3u32] | F;
                }
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #938");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #938");
    let body = out
        .asm_listing
        .split("// fn main")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(body.contains("tbb "), "#938: expected tbb table:\n{body}");
    // Every `[r9, #off]` loaded in `main` must also be stored somewhere in `main`!
    let mut loaded: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut stored: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for line in body.lines() {
        let t = line.trim();
        if let Some(bracket) = t.find("[r9, #") {
            let slot = t[bracket..].to_string();
            if t.starts_with("ldr") {
                loaded.insert(slot);
            } else if t.starts_with("str") {
                stored.insert(slot);
            }
        }
    }
    let missing: Vec<_> = loaded.difference(&stored).cloned().collect();
    assert!(
        missing.is_empty(),
        "#938: frame slots loaded via tbb arm without matching store: {missing:?}\n{body}"
    );
}

#[test]
fn issue941_arm_codegen_is_deterministic_across_repeated_runs() {
    let src = r#"
        target repro : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramData : ram         @ 0x20000000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }
        struct Apu {
            regs: [u8; 256],
            ctrl: u8,
            status: u8,
            cnt: u32,
        }
        static mut APU: Apu = Apu { regs: [0u8; 256], ctrl: 0u8, status: 0u8, cnt: 0u32 };

        #[inline(never)]
        fn apu_write(a: &mut Apu, addr: u32, val: u8) {
            let idx: u32 = addr & 3u32;
            let cur: u8 = a.regs[165u32];
            if idx == 0u32 {
                a.regs[165u32] = val ^ cur;
                a.ctrl = val;
            } else if idx == 1u32 {
                a.regs[166u32] = val +% cur;
                a.status = val;
            } else if idx == 2u32 {
                a.regs[167u32] = val & cur;
                a.cnt = a.cnt +% (val as u32);
            } else {
                a.regs[168u32] = val | cur;
                a.cnt = a.cnt ^ (addr +% (val as u32));
            }
        }

        pub fn main() {
            for i in 0u32..16u32 {
                apu_write(&mut APU, i, (i & 255u32) as u8);
            }
        }
    "#;
    let mut baseline: Option<(String, Vec<u8>)> = None;
    for run in 0..8 {
        let prog = aun_front::compile_str(0, src).expect("front #941");
        let out = compile_arm(&prog, CompileOptions::release()).expect("arm #941");
        if let Some((ref exp_asm, ref exp_bin)) = baseline {
            assert_eq!(
                &out.asm_listing, exp_asm,
                "#941: asm_listing differed on run {run}"
            );
            assert_eq!(
                &out.resident_bin, exp_bin,
                "#941: resident_bin differed on run {run}"
            );
        } else {
            baseline = Some((out.asm_listing, out.resident_bin));
        }
    }
}

#[test]
fn issue939_dense_match_with_calls_in_loop_lowers_to_tbb() {
    let src = r#"
        target repro : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramData : ram         @ 0x20000000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }
        volatile static mut IN: u32 @ 0x50200004;
        volatile static mut OUT: u32 @ 0x20040200;
        static mut ACC: u32 = 0u32;

        #[inline(never)] fn f1(x: u32) -> u32 { ACC = ACC +% x +% 1u32; ACC }
        #[inline(never)] fn f2(x: u32) -> u32 { ACC = ACC +% x +% 2u32; ACC }
        #[inline(never)] fn f3(x: u32) -> u32 { ACC = ACC +% x +% 3u32; ACC }
        #[inline(never)] fn f4(x: u32) -> u32 { ACC = ACC +% x +% 4u32; ACC }
        #[inline(never)] fn f5(x: u32) -> u32 { ACC = ACC +% x +% 5u32; ACC }
        #[inline(never)] fn f6(x: u32) -> u32 { ACC = ACC +% x +% 6u32; ACC }

        #[inline(never)]
        pub fn dispatch_loop(n: u32) -> u32 {
            let mut sum: u32 = 0u32;
            let mut i: u32 = 0u32;
            while i < n {
                let d: u32 = i;
                if d == 1u32 { sum = sum +% f1(i); }
                else if d == 2u32 { sum = sum +% f2(i); }
                else if d == 3u32 { sum = sum +% f3(i); }
                else if d == 4u32 { sum = sum +% f4(i); }
                else if d == 5u32 { sum = sum +% f5(i); }
                else if d == 6u32 { sum = sum +% f6(i); }
                else { sum = sum +% 10u32; }
                i = i +% 1u32;
            }
            sum
        }

        pub fn main() {
            OUT = dispatch_loop(8u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #939");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #939");
    let body = out
        .asm_listing
        .split("// fn dispatch_loop")
        .nth(1)
        .unwrap()
        .split("// fn ")
        .next()
        .unwrap();
    assert!(
        body.contains("tbb [pc, "),
        "#939: dense 6-arm match with calls in loop should lower to tbb:\n{body}"
    );
    let mut vm = thumb_vm::ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    assert!(matches!(vm.run(200_000), thumb_vm::StopReason::HaltLoop(_)));
    // i=0: +10
    // i=1: ACC=2, sum=12
    // i=2: ACC=6, sum=18
    // i=3: ACC=12, sum=30
    // i=4: ACC=20, sum=50
    // i=5: ACC=30, sum=80
    // i=6: ACC=42, sum=122
    // i=7: +10 -> 132
    assert_eq!(vm.read32(0x2004_0200), 132, "#939: dispatch_loop(8) == 132");
}

/// A register that held a rail constant must not be reused as that constant once a predicated
/// move has replaced its value.
#[test]
fn issue1039_unrolled_clamp_keeps_its_rail_constants() {
    let src = r#"
        target repro : arm(cortex_m33) {
            space XipFlash : code        @ 0x10000000..0x103FFFFF;
            space SramData : ram         @ 0x20000000..0x2007FFFF;
            space ScratchX : state_frame @ 0x20080000..0x200807FF;
            stack Msp                    @ 0x20080800..0x20080FFF;
        }
        // Startup clears plain statics, so the inputs arrive through volatile ones.
        volatile static mut IN: [i32; 32] @ 0x20040000;
        volatile static mut IN_LEFT: [i32; 32] @ 0x20040100;
        static mut SRC: [i32; 32];
        static mut LEFT: [i32; 32];
        static mut OUT: [i16; 32] @ 0x20040200;
        static mut MIX_L: [i32; 32] @ 0x20040300;
        static mut MIX_R: [i32; 32] @ 0x20040400;
        static mut DC: i32 = 0i32;
        static mut DC_L: i32 = 0i32;
        static mut DC_R: i32 = 0i32;

        #[inline(never)]
        fn block(mono: &mut [i16; 32], mix_l: &mut [i32; 32], mix_r: &mut [i32; 32]) {
            let mut dc: i32 = DC;
            let mut dc_l: i32 = DC_L;
            let mut dc_r: i32 = DC_R;
            for i in 0u32..16u32 {
                let ac: i32 = SRC[i] -% (dc >> 9i32);
                dc = dc +% ac;
                mono[i] = (if ac > 32767i32 { 32767i32 } else if ac < -32767i32 { -32767i32 } else { ac }) as i16;
                let sl: i32 = LEFT[i] -% (dc_l >> 9i32);
                dc_l = dc_l +% sl;
                mix_l[i] = mix_l[i] +% (sl >> 1i32);
                let sr: i32 = LEFT[i] -% (dc_r >> 9i32);
                dc_r = dc_r +% sr;
                mix_r[i] = mix_r[i] +% (sr >> 1i32);
            }
            DC = dc;
            DC_L = dc_l;
            DC_R = dc_r;
        }

        pub fn main() {
            for i in 0u32..32u32 {
                SRC[i] = IN[i];
                LEFT[i] = IN_LEFT[i];
            }
            block(&mut OUT, &mut MIX_L, &mut MIX_R);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #1039");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #1039");
    let falling = |i: i32| 5000 - 300 * i;
    let rails = |i: i32| (i * 7919 % 16 - 8) * 9000;
    for input in [&falling as &dyn Fn(i32) -> i32, &rails] {
        let mut vm = thumb_vm::ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        for i in 0..32 {
            vm.write32(0x2004_0000 + 4 * i, input(i as i32) as u32);
            vm.write32(0x2004_0100 + 4 * i, (input(i as i32) / 2) as u32);
        }
        assert!(matches!(vm.run(200_000), thumb_vm::StopReason::HaltLoop(_)));
        let (mut dc, mut dc_l) = (0i32, 0i32);
        for i in 0..16u32 {
            let ac = input(i as i32) - (dc >> 9);
            dc += ac;
            let sl = input(i as i32) / 2 - (dc_l >> 9);
            dc_l += sl;
            assert_eq!(
                vm.read16(0x2004_0200 + 2 * i) as i16,
                ac.clamp(-32767, 32767) as i16,
                "mono[{i}]"
            );
            assert_eq!(vm.read32(0x2004_0300 + 4 * i) as i32, sl >> 1, "mix_l[{i}]");
            assert_eq!(vm.read32(0x2004_0400 + 4 * i) as i32, sl >> 1, "mix_r[{i}]");
        }
    }
}
