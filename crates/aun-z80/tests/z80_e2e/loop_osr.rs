use super::*;

#[test]
fn z80_e2e_addr_of_fn_fixed_indirect_call_sdcccall_stack_and_volatile() {
    let ext_c = r#"
#include <stdint.h>
uint16_t ext_stack_calc(uint8_t a, uint8_t b, uint8_t c_stack, uint16_t d_stack) {
    return (uint16_t)a + ((uint16_t)b << 1) + ((uint16_t)c_stack * 3u) + d_stack;
}
"#;
    let ext_asm = r#"
        .module issue10_ext
        .optsdcc -mz80 sdcccall(1)
        .area   _DATA
_VDP_TICK::
        .ds     1
        .area   _CODE
        .globl  _ext_cb
_ext_cb::
        add     a, #10
        ld      (0xF201), a
        ret
"#;
    let src = r#"
        struct Pair {
            a: u16,
            b: u16,
        }

        volatile static mut ISR_ACC: u8 @ 0xF208;

        extern "asm" {
            volatile static mut _VDP_TICK: u8;
            fn _ext_cb(x: u8 in a);
            fn _bios_poke(v: u8 in a) @ 0x4000;
            fn _ext_stack_calc(a: u8 in a, b: u8 in l, c: u8 in stack, d: u16 in stack) -> u16 in de;
        }
        extern "asm" {
            const _ext_cb: u8;
        }

        fn bump_pair(p: &mut Pair) {
            p.a = p.a +% 5u16;
            p.b = p.b +% (ISR_ACC as u16);
        }

        fn helper_u16(v: u16) {
            unsafe { mem_write_u16_volatile(0xF202u16, v +% (_VDP_TICK as u16)) };
        }

        type U8Fn = extern "asm" fn(u8 in a);
        type U16Fn = fn(u16);
        type PairFn = fn(&mut Pair);

        pub fn check_issue10(flag: u8) -> u16 {
            _bios_poke(0x42u8);
            let poke_fn: U8Fn = _bios_poke;
            poke_fn(0x77u8);

            let cb_fn: U8Fn = unsafe { U8Fn::from_raw(addr_of(_ext_cb)) };
            cb_fn(5u8);

            let h_fn: U16Fn = helper_u16;
            h_fn(0x1200u16);

            let mut p = Pair { a: 10u16, b: 20u16 };
            let bp_fn: PairFn = bump_pair;
            bp_fn(&mut p);

            let mut acc: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 3u8 {
                acc = acc +% _ext_stack_calc(1u8, i, flag, 0x0100u16);
                i = i +% 1u8;
            }
            let r1 = unsafe { mem_read_u8_volatile(0xF210u16) };
            let r2 = unsafe { mem_read_u8_volatile(0xF210u16) };
            acc +% p.a +% p.b +% (r1 as u16) +% (r2 as u16)
        }
"#;
    let prog = aun_front::compile_str(0, src).expect("Issue #10 front compile");
    let (sdas, _ram_bytes, _max_stack) = compile_z80_sdasz80(
        "issue10_e2e",
        &prog,
        CompileOptions {
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_sdasz80 should succeed");

    // 1. Fixed-addr extern fn does NOT emit `.globl`, duplicate `_ext_cb` `.globl` deduplicates to 1.
    assert!(
        !sdas.contains(".globl  _bios_poke") && sdas.contains("0x4000"),
        "expected fixed address call 0x4000 without `.globl _bios_poke`:\n{sdas}"
    );
    assert_eq!(
        sdas.lines()
            .filter(|l| l.trim() == ".globl  _ext_cb")
            .count(),
        1,
        "expected deduplicated `.globl _ext_cb`:\n{sdas}"
    );
    // 2. Both consecutive volatile reads from 0xF210 are preserved in final assembly!
    assert_eq!(
        sdas.matches("ld\ta, (0xF210)").count()
            + sdas.matches("ld      a, (0xF210)").count()
            + sdas.matches("ld a, (0xF210)").count(),
        2,
        "both consecutive volatile reads must survive optimization:\n{sdas}"
    );

    let tmp = TempDirGuard::new("aun_e2e_issue10");
    let c_path = tmp.path.join("ext.c");
    let c_rel = tmp.path.join("ext.rel");
    fs::write(&c_path, ext_c).unwrap();
    let sdcc_out = Command::new("sdcc")
        .args(["-mz80", "--sdcccall", "1", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&c_rel)
        .output()
        .expect("run sdcc");
    assert!(
        sdcc_out.status.success(),
        "sdcc failed: {}",
        String::from_utf8_lossy(&sdcc_out.stderr)
    );

    let ext_s = tmp.path.join("ext_asm.s");
    let ext_rel = tmp.path.join("ext_asm.rel");
    fs::write(&ext_s, ext_asm).unwrap();
    assemble_sdasz80(&ext_s, &ext_rel);

    let aun_s = tmp.path.join("issue10_e2e.s");
    let aun_rel = tmp.path.join("issue10_e2e.rel");
    fs::write(&aun_s, &sdas).unwrap();
    assemble_sdasz80(&aun_s, &aun_rel);

    let img = link_sdldz80(
        &tmp.path.join("issue10_img"),
        &[c_rel.as_path(), ext_rel.as_path(), aun_rel.as_path()],
    );
    let mut vm = DriverVm::from_image(img);
    let fn_addr = vm.sym("_check_issue10");
    let vdp_addr = vm.sym("_VDP_TICK");

    // Place fixed-address routine at 0x4000: `ld (0xF200), a; ret`
    vm.cpu.write8(0x4000, 0x32);
    vm.cpu.write8(0x4001, 0x00);
    vm.cpu.write8(0x4002, 0xF2);
    vm.cpu.write8(0x4003, 0xC9);
    vm.cpu.write8(vdp_addr, 0x07);
    vm.cpu.write8(0xF208, 3);
    vm.cpu.write8(0xF210, 0x11);

    vm.cpu.sp = 0xF000;
    vm.cpu.write8(0xFFFF, 0x76);
    vm.cpu.push16(0xFFFF);
    vm.cpu.a = 4; // flag = 4
    vm.cpu.pc = fn_addr;
    vm.cpu.halted = false;
    while !vm.cpu.halted {
        assert!(vm.cpu.steps < 1_000_000, "Z80 step timeout");
        vm.cpu.step(&mut vm.hal);
    }
    assert_eq!(vm.cpu.sp, 0xF000);
    assert_eq!(vm.cpu.read8(0xF200), 0x77);
    assert_eq!(vm.cpu.read8(0xF201), 15);
    assert_eq!(vm.cpu.read16(0xF202), 0x1207);
    // acc = sum_{i=0..3} (1 + 2*i + 3*4 + 0x0100) = 269 + 271 + 273 = 813
    // p.a = 10 + 5 = 15, p.b = 20 + 3 = 23, r1 + r2 = 0x11 + 0x11 = 34
    assert_eq!(vm.cpu.de(), 813 + 15 + 23 + 34);
}

#[test]
fn z80_e2e_wave2_divrem_mul16x8_osr_and_countdown() {
    let aun_src = r#"
        extern "asm" {
            fn _emit_row(reg: u8 in A, val: u8 in C);
        }

        struct Item { a: u8, b: u16 }
        static mut ITEMS: [Item; 8];

        fn helper_mul(x: u16, y: u8) -> u32 {
            (x as u32) *% (y as u32)
        }

        pub fn run_wave2(mult: u8, base_val: u16) -> u32 {
            let mut i: u8 = 0u8;
            while i < 8u8 {
                ITEMS[i as u16].a = i +% 1u8;
                ITEMS[i as u16].b = base_val +% ((i as u16) *% 10u16);
                i = i +% 1u8;
            }
            let mut sum_b: u16 = 0u16;
            let mut j: u8 = 0u8;
            while j < 8u8 {
                sum_b = sum_b +% ITEMS[j as u16].b;
                j = j +% 1u8;
            }
            let prod: u32 = helper_mul(sum_b, mult);
            let mut s: u32 = prod;
            let mut k: u8 = 0u8;
            while k < 4u8 {
                let d: u8 = (s % 10u32) as u8;
                _emit_row(k, d);
                s = s / 10u32;
                k = k +% 1u8;
            }
            prod
        }
    "#;
    let ext_s = r#"
        .globl _emit_row
_emit_row:
        ld l, c
        out (0xF0), a
        ret
    "#;

    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    // 1. Single-caller helper_mul inlined & eliminated; u16*u8 avoids __aun_mul32; Div/Rem fused.
    assert!(!out.symbols.contains_key("helper_mul"));
    assert!(
        !out.symbols.contains_key("__aun_mul32"),
        "u16 * u8 -> u32 must use inline 16x8->32 loop instead of __aun_mul32"
    );
    assert!(
        out.asm_listing.contains("__aun_udivrem32"),
        "adjacent % 10 / 10 must fuse to __aun_udivrem32:\n{}",
        out.asm_listing
    );
    assert!(
        out.asm_listing.contains("djnz ") || out.asm_listing.contains("dec b"),
        "expected djnz or dec b countdown in:\n{}",
        out.asm_listing
    );

    // 2. Verify runtime execution on Z80 emulator:
    // base_val = 100, mult = 250 -> items.b = [100,110,120,130,140,150,160,170], sum_b = 1080
    // prod = 1080 * 250 = 270000 (0x00041EB0 -> HL=0x0004, DE=0x1EB0)
    // low 4 decimal digits of 270000 emitted via _emit_row: 0, 0, 0, 0 (next would be 7, 2)
    // Try base_val = 123, mult = 19 -> items.b sum = 8*123 + 280 = 1264, prod = 1264 * 19 = 24016
    // digits from LSB: 6, 1, 0, 4
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    let fn_addr = *out.symbols.get("run_wave2").expect("run_wave2 sym");

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.a = 19;
    cpu.set_de(123);
    cpu.pc = fn_addr;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 500_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    let ret32 = ((cpu.hl() as u32) << 16) | (cpu.de() as u32);
    assert_eq!(ret32, 1264 * 19);
    // 1264 * 19 = 24016 -> low 4 decimal digits emitted: 6, 1, 0, 4
    assert_eq!(hal.opn_writes, vec![(0, 6), (1, 1), (2, 0), (3, 4)]);
}

#[test]
fn z80_e2e_aligned256_index_ldir_loops_and_index_cse() {
    let src = r#"
        struct Pair {
            a: u8,
            b: u8,
        }

        static mut VRAM: [u8; 256] @ 0xD000 = [0u8; 256];
        static mut FILL_BUF: [u8; 64] = [0u8; 64];
        static mut COPY_DST: [u8; 32] = [0u8; 32];
        static mut PAIRS: [Pair; 8] = [Pair { a: 0u8, b: 0u8 }; 8];

        pub fn run(idx: u8, branch_flag: u8) -> u8 {
            VRAM[idx] = 0x5Au8;
            let mut i: u8 = 0u8;
            while i < 64u8 {
                FILL_BUF[i] = 0x3Cu8;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 32u8 {
                COPY_DST[j] = FILL_BUF[j] +% j;
                j = j +% 1u8;
            }
            let mut k: u8 = 0u8;
            while k < 32u8 {
                COPY_DST[k] = FILL_BUF[k];
                k = k +% 1u8;
            }
            PAIRS[idx].a = 0x11u8;
            if branch_flag != 0u8 {
                PAIRS[idx].b = PAIRS[idx].a +% 0x22u8;
            } else {
                PAIRS[idx].b = PAIRS[idx].a +% 0x44u8;
            }
            VRAM[idx] +% COPY_DST[31] +% PAIRS[idx].b
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options should succeed");

    // 1. 256B-aligned fixed address 0xD000 folds into `ld h, 0xD0` without `add hl, de` / `ld de, 0xD000`.
    assert!(
        out.asm_listing.contains("ld h, 0xD0"),
        "expected 256B-aligned VRAM index to emit `ld h, 0xD0`:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("ld de, 0xD000"),
        "256B-aligned VRAM index should not add 0xD000 via DE:\n{}",
        out.asm_listing
    );
    // 2. Both the constant fill loop (len=64 >= 16) and copy loop (len=32) lower to `ldir`.
    assert!(
        out.asm_listing.matches("    ldir").count() >= 2,
        "expected >= 2 `ldir` instructions from fill64 + copy32 loops:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.a = 3;
    cpu.e = 1;
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["run"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 step timeout");
        cpu.step(&mut hal);
    }

    assert_eq!(cpu.read8(0xD003), 0x5A);
    let fill_addr = out
        .globals
        .iter()
        .find(|g| g.name == "FILL_BUF")
        .unwrap()
        .addr;
    let copy_addr = out
        .globals
        .iter()
        .find(|g| g.name == "COPY_DST")
        .unwrap()
        .addr;
    assert_eq!(
        &cpu.ram[fill_addr as usize..fill_addr as usize + 64],
        &[0x3Cu8; 64]
    );
    assert_eq!(
        &cpu.ram[copy_addr as usize..copy_addr as usize + 32],
        &[0x3Cu8; 32]
    );
    assert_eq!(cpu.a, 0x5Au8.wrapping_add(0x3C).wrapping_add(0x33));
}

#[test]
fn z80_e2e_wcet_path_sensitive_loops_budgets_and_machine_dispatch() {
    // (a) if/else takes max(then, else) instead of sum
    let if_src = r#"
        static mut OUT_A: u8 = 0u8;
        pub fn branch_cmp(flag: bool, x: u8) -> u8 {
            if flag {
                let a = x +% 1u8;
                let b = a +% 2u8;
                let c = b +% 3u8;
                OUT_A = c;
                c
            } else {
                1u8
            }
        }
    "#;
    let if_prog = aun_front::compile_str(0, if_src).expect("if_src front");
    let if_out = aun_z80::compile_z80_with_options(&if_prog, &[], CompileOptions::release())
        .expect("if_src z80");
    let flat_ts = *if_out
        .fn_tstates
        .get("branch_cmp")
        .expect("branch_cmp fn_tstates");
    let wcet_ts = *if_out
        .fn_wcet_tstates
        .get("branch_cmp")
        .expect("branch_cmp wcet");
    assert!(
        wcet_ts < flat_ts,
        "path-sensitive WCET ({wcet_ts}T) must be strictly less than flat sum ({flat_ts}T) for if/else"
    );

    // (b) `for i in 0u8..8u8` automatically multiplies body WCET by 8 (and `0u8..=7u8` matches)
    let for_src = r#"
        static mut ACC: u8 = 0u8;
        #[budget(1000T)]
        pub fn sum_eight() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..8u8 {
                s = s +% i;
            }
            ACC = s;
            s
        }
        #[budget(1000T)]
        pub fn sum_eight_incl() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..=7u8 {
                s = s +% i;
            }
            ACC = s;
            s
        }
    "#;
    let for_prog = aun_front::compile_str(0, for_src).expect("for_src front");
    assert_eq!(
        for_prog.functions[0]
            .loop_bounds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![8]
    );
    assert_eq!(
        for_prog.functions[1]
            .loop_bounds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![8]
    );
    let for_out = aun_z80::compile_z80_with_options(&for_prog, &[], CompileOptions::release())
        .expect("for_src under 1000T budget");
    let sum8_wcet = *for_out.fn_wcet_tstates.get("sum_eight").unwrap();
    let sum8_flat = *for_out.fn_tstates.get("sum_eight").unwrap();
    assert!(
        sum8_wcet > sum8_flat * 3,
        "for 0u8..8u8 WCET ({sum8_wcet}T) should reflect 8x loop iterations vs flat code ({sum8_flat}T)"
    );

    // (c) `#[max_iters(16)] while ...` multiplies body by 16
    let while_src = r#"
        #[budget(4000T)]
        pub fn wait_loop(n_in: u8) -> u8 {
            let mut n: u8 = n_in;
            let mut acc: u8 = 0u8;
            #[max_iters(16)]
            while n > 0u8 {
                acc = acc +% n;
                n = n -% 1u8;
            }
            acc
        }
        pub fn wait_loop_1(n_in: u8) -> u8 {
            let mut n: u8 = n_in;
            let mut acc: u8 = 0u8;
            #[max_iters(1)]
            while n > 0u8 {
                acc = acc +% n;
                n = n -% 1u8;
            }
            acc
        }
    "#;
    let mut while_prog = aun_front::compile_str(0, while_src).expect("while_src front");
    // Keep the pure loops intact to test #[max_iters] WCET scaling (speed mode tabulates pure u8->u8 loops).
    while_prog.opt_goal = aun_ir::OptGoal::Size;
    let while_out = aun_z80::compile_z80_with_options(&while_prog, &[], CompileOptions::release())
        .expect("while_src under 4000T budget");
    let wait_wcet = *while_out.fn_wcet_tstates.get("wait_loop").unwrap();
    let wait1_wcet = *while_out.fn_wcet_tstates.get("wait_loop_1").unwrap();
    assert!(wait_wcet > wait1_wcet);
    assert_eq!(
        (wait_wcet - wait1_wcet) % 15,
        0,
        "#[max_iters(16)] ({wait_wcet}T) - #[max_iters(1)] ({wait1_wcet}T) must be 15x body WCET"
    );

    // (d) `#[budget(500T)]` passes when under limit and rejects when over limit
    let tight_ok = r#"
        #[budget(500T)]
        pub fn fast_fn(x: u8) -> u8 {
            x +% 1u8
        }
    "#;
    let ok_prog = aun_front::compile_str(0, tight_ok).expect("tight_ok front");
    let ok_out = aun_z80::compile_z80_with_options(&ok_prog, &[], CompileOptions::release())
        .expect("fast_fn should fit under 500T");
    assert!(*ok_out.fn_wcet_tstates.get("fast_fn").unwrap() <= 500);

    let tight_fail = r#"
        #[budget(vblank = 100T)]
        pub fn slow_fn() -> u8 {
            let mut s: u8 = 0u8;
            for i in 0u8..8u8 {
                s = s +% i;
            }
            s
        }
    "#;
    let fail_prog = aun_front::compile_str(0, tight_fail).expect("tight_fail front");
    let fail_err =
        aun_z80::compile_z80_with_options(&fail_prog, &[], CompileOptions::release()).unwrap_err();
    assert!(
        fail_err.contains("slow_fn") && fail_err.contains("vblank") && fail_err.contains("100"),
        "expected cycle budget exceeded error, got: {fail_err}"
    );

    // (e) Unbounded `while` inside `#[budget(...)]` rejects requesting `#[max_iters(N)]`
    let unb_src = r#"
        #[budget(5000)]
        pub fn unb_fn(x_in: u8) -> u8 {
            let mut x: u8 = x_in;
            while x > 0u8 {
                x = x -% 1u8;
            }
            x
        }
    "#;
    let unb_prog = aun_front::compile_str(0, unb_src).expect("unb_src front");
    let unb_err =
        aun_z80::compile_z80_with_options(&unb_prog, &[], CompileOptions::release()).unwrap_err();
    assert!(
        unb_err.contains("unb_fn") && unb_err.contains("#[max_iters(N)]"),
        "expected unbounded loop error asking for #[max_iters(N)], got: {unb_err}"
    );

    // (f) Dispatched `machine` method takes `max` across state handlers (both #[dispatch(patchable)] and vtable)
    let mach_src = r#"
        #[dispatch(patchable)]
        machine Actor {
            initial Idle;
            state Idle { x: u8 }
            state Heavy { x: u8 }
            transitions {
                Idle -> Heavy;
                Heavy -> Idle;
            }
            on Idle {
                fn step(&mut self) -> u8 {
                    1u8
                }
            }
            on Heavy {
                fn step(&mut self) -> u8 {
                    let mut s: u8 = 0u8;
                    for i in 0u8..8u8 {
                        s = s +% i;
                    }
                    self.x = s;
                    s
                }
            }
        }

        pub fn drive(a: &mut Actor) -> u8 {
            a.step()
        }
    "#;
    let mach_prog = aun_front::compile_str(0, mach_src).expect("mach_src front");
    let mach_out = aun_z80::compile_z80_with_options(&mach_prog, &[], CompileOptions::release())
        .expect("mach_src z80");
    let idle_wcet = *mach_out.fn_wcet_tstates.get("Actor::Idle::step").unwrap();
    let heavy_wcet = *mach_out.fn_wcet_tstates.get("Actor::Heavy::step").unwrap();
    let disp_wcet = *mach_out.fn_wcet_tstates.get("Actor_disp_step").unwrap();
    let drive_wcet = *mach_out.fn_wcet_tstates.get("drive").unwrap();
    assert!(heavy_wcet > idle_wcet);
    assert!(
        disp_wcet >= heavy_wcet,
        "dispatcher WCET ({disp_wcet}T) must be >= max state handler Heavy::step ({heavy_wcet}T)"
    );
    assert!(
        disp_wcet < heavy_wcet + idle_wcet,
        "dispatcher WCET ({disp_wcet}T) must take max, not sum ({}T)",
        heavy_wcet + idle_wcet
    );
    assert!(drive_wcet >= disp_wcet);
}

#[test]
fn z80_e2e_issue33_hot_inlining_and_outliner_loop_suppression() {
    let aun_src = r#"
        extern "asm" {
            fn _hw_tick(tag: u8 in A, val: u8 in L) clobbers(F);
        }

        struct Ball {
            x: u16,
            y: u16,
            vx: i16,
            vy: i16,
            px: u8,
            py: u8,
            active: bool,
        }

        struct State {
            balls: [Ball; 4],
            bounces: u16,
            scratch_sum: u16,
        }

        static mut G_STATE: State;

        fn sync_ball_px(bi: u8) {
            G_STATE.balls[bi as u16].px = (G_STATE.balls[bi as u16].x >> 4u16) as u8;
            G_STATE.balls[bi as u16].py = (G_STATE.balls[bi as u16].y >> 4u16) as u8;
        }

        fn guard_right_divider(bi: u8) {
            if G_STATE.balls[bi as u16].x > 1600u16 && G_STATE.balls[bi as u16].vx > 0i16 {
                G_STATE.balls[bi as u16].x = 1600u16;
                G_STATE.balls[bi as u16].vx = -G_STATE.balls[bi as u16].vx;
                G_STATE.bounces = G_STATE.bounces +% 1u16;
            }
        }

        // Larger loop-hot callee (> 100B, calls extern so not a tiny leaf) containing repeated
        // patterns that must NOT be outlined because it is reachable from physics_step_frame's loop.
        fn collide_hull(bi: u8) {
            if G_STATE.balls[bi as u16].y > 1200u16 {
                G_STATE.balls[bi as u16].y = 1200u16;
                G_STATE.balls[bi as u16].vy = -G_STATE.balls[bi as u16].vy;
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
                G_STATE.scratch_sum = G_STATE.scratch_sum +% G_STATE.balls[bi as u16].x;
            } else {
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
                G_STATE.scratch_sum = G_STATE.scratch_sum +% G_STATE.balls[bi as u16].y;
            }
            if G_STATE.balls[bi as u16].x < 16u16 {
                G_STATE.balls[bi as u16].x = 16u16;
                _hw_tick(1u8, G_STATE.balls[bi as u16].px);
                _hw_tick(2u8, G_STATE.balls[bi as u16].py);
                _hw_tick(3u8, bi);
            }
        }

        fn step_ball_substep(bi: u8) {
            G_STATE.balls[bi as u16].x = G_STATE.balls[bi as u16].x +% (G_STATE.balls[bi as u16].vx as u16);
            G_STATE.balls[bi as u16].y = G_STATE.balls[bi as u16].y +% (G_STATE.balls[bi as u16].vy as u16);
            guard_right_divider(bi);
            sync_ball_px(bi);
        }

        pub fn init_balls() {
            let mut bi: u8 = 0u8;
            while bi < 4u8 {
                G_STATE.balls[bi as u16].x = 1580u16 +% ((bi as u16) *% 16u16);
                G_STATE.balls[bi as u16].y = 1180u16 +% ((bi as u16) *% 16u16);
                G_STATE.balls[bi as u16].vx = 32i16;
                G_STATE.balls[bi as u16].vy = 32i16;
                G_STATE.balls[bi as u16].active = true;
                sync_ball_px(bi);
                bi = bi +% 1u8;
            }
            G_STATE.bounces = 0u16;
            G_STATE.scratch_sum = 0u16;
        }

        pub fn physics_step_frame() -> u16 {
            let mut bi: u8 = 0u8;
            while bi < 4u8 {
                if G_STATE.balls[bi as u16].active {
                    step_ball_substep(bi);
                    step_ball_substep(bi);
                    collide_hull(bi);
                }
                bi = bi +% 1u8;
            }
            let mut total: u16 = G_STATE.bounces;
            let mut j: u8 = 0u8;
            while j < 4u8 {
                total = total +% (G_STATE.balls[j as u16].px as u16) +% (G_STATE.balls[j as u16].py as u16);
                j = j +% 1u8;
            }
            total
        }

        // Cold functions outside any loop with repeated >= 10B blocks must still outline.
        pub fn cold_stage_a() {
            _hw_tick(0x10u8, 0x21u8);
            _hw_tick(0x11u8, 0x22u8);
            _hw_tick(0x12u8, 0x23u8);
            _hw_tick(0x13u8, 0x24u8);
        }

        pub fn cold_stage_b() {
            _hw_tick(0x10u8, 0x21u8);
            _hw_tick(0x11u8, 0x22u8);
            _hw_tick(0x12u8, 0x23u8);
            _hw_tick(0x13u8, 0x24u8);
            _hw_tick(0x14u8, 0x25u8);
        }
    "#;
    let ext_s = r#"
        .module hw_tick
        .optsdcc -mz80 sdcccall(1)
        .area   _CODE
        .globl  _hw_tick
_hw_tick::
        out     (0xF0), a
        ret
    "#;

    let prog = aun_front::compile_str(0, aun_src).expect("front compile");
    let out = aun_z80::compile_z80_with_options(
        &prog,
        &[ext_s],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0xC000,
            ..CompileOptions::release()
        },
    )
    .expect("compile_z80_with_options should succeed");

    // 1. Small private helpers called in hot physics path must inline & vanish.
    assert!(
        !out.symbols.contains_key("guard_right_divider"),
        "guard_right_divider must inline into step_ball_substep:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("call sync_ball_px"),
        "sync_ball_px must inline inside hot callers:\n{}",
        out.asm_listing
    );
    // All pub fn exports remain intact.
    for pub_sym in [
        "init_balls",
        "physics_step_frame",
        "cold_stage_a",
        "cold_stage_b",
    ] {
        assert!(
            out.symbols.contains_key(pub_sym),
            "missing pub fn {pub_sym}"
        );
    }

    // 2. Outliner must NOT extract __aun_out_* calls inside physics_step_frame or its loop-hot callees,
    // while cold_stage_a / cold_stage_b still outline cleanly.
    let extract_fn_body = |label: &str| -> String {
        let mut body = Vec::new();
        let mut active = false;
        let prefix = format!("{label}_");
        for line in out.asm_listing.lines() {
            let t = line.trim();
            if t == format!("{label}:") {
                active = true;
                continue;
            }
            if active {
                if let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && !lbl.starts_with(&prefix)
                {
                    break;
                }
                body.push(line);
            }
        }
        body.join("\n")
    };
    for hot_fn in ["physics_step_frame", "step_ball_substep", "collide_hull"] {
        if out.symbols.contains_key(hot_fn) {
            let body = extract_fn_body(hot_fn);
            assert!(
                !body.contains("__aun_out_") && !body.contains("__aun_mir_out_"),
                "loop-hot function {hot_fn} must not call outlined helpers:\n{body}"
            );
        }
    }
    assert!(
        out.symbols
            .keys()
            .any(|k| k.starts_with("__aun_out_") || k.starts_with("__aun_mir_out_")),
        "cold_stage_a/b should still emit an outlined helper:\n{}",
        out.asm_listing
    );

    // 3. Also verify sdasz80 preserves all pub fn exports.
    let (sdas, _, _) =
        compile_z80_sdasz80("issue33_phys", &prog, CompileOptions::release()).expect("sdasz80");
    for c_sym in [
        "_init_balls::",
        "_physics_step_frame::",
        "_cold_stage_a::",
        "_cold_stage_b::",
    ] {
        assert!(sdas.contains(c_sym), "sdasz80 missing {c_sym}");
    }

    // 4. Execute on Z80 emulator and verify correctness + cycle count.
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);

    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["init_balls"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout in init_balls");
        cpu.step(&mut hal);
    }

    let t0 = cpu.tstates;
    cpu.sp = 0xF000;
    cpu.push16(0xFFFF);
    cpu.pc = out.symbols["physics_step_frame"];
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 200_000, "Z80 timeout in physics_step_frame");
        cpu.step(&mut hal);
    }
    let step_tstates = cpu.tstates - t0;
    assert_eq!(cpu.sp, 0xF000);
    // Initial:
    // b0: x=1580, y=1180 -> +2*32 -> x=1644 (>1600 -> 1600, vx=-32, bounce #1), then 1600-32=1568 (px=98); y=1244 (py=77, collide_hull clamps y=1200)
    // b1: x=1596, y=1196 -> +32 -> 1628 (>1600 -> 1600, vx=-32, bounce #2) -> -32 -> 1568 (px=98); y=1260 (py=78)
    // b2: x=1612, y=1212 -> +32 -> 1644 (>1600 -> 1600, vx=-32, bounce #3) -> -32 -> 1568 (px=98); y=1276 (py=79)
    // b3: x=1628, y=1228 -> +32 -> 1660 (>1600 -> 1600, vx=-32, bounce #4) -> -32 -> 1568 (px=98); y=1292 (py=80)
    // total = 4 bounces + 4*98 + (77 + 78 + 79 + 80) = 4 + 392 + 314 = 710
    assert_eq!(cpu.hl(), 710, "unexpected physics_step_frame return value");
    eprintln!("[z80_e2e] issue33 physics_step_frame T-states = {step_tstates}");
}

#[test]
fn z80_e2e_loop_phi_reg_no_ram_roundtrip_and_swap_cycles() {
    // 1. put_2d-style loop: register-allocated loop variables must not round-trip to __aun_ram.
    let put_2d_src = r#"
pub fn put_2d(v_in: u8) -> u16 {
    let mut v: u8 = v_in;
    let mut d: u8 = 0u8;
    while v >= 10u8 {
        v = v -% 10u8;
        d = d +% 1u8;
    }
    ((d as u16) << 8u16) | (v as u16)
}
"#;
    let put_prog = aun_front::compile_str(0, put_2d_src).expect("front");
    let put_out = aun_z80::compile_z80_with_options(
        &put_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile put_2d");
    assert!(
        !put_out.asm_listing.contains("(0x800"),
        "put_2d loop should not access __aun_ram:\n{}",
        put_out.asm_listing
    );

    let put_sdas = aun_z80::compile_z80_sdasz80("put_2d", &put_prog, CompileOptions::release())
        .expect("sdasz80 compile put_2d");
    assert!(
        !put_sdas.0.contains("__aun_ram"),
        "put_2d must not access __aun_ram per iteration:\n{}",
        put_sdas.0
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [put_out.code_origin as usize..put_out.code_origin as usize + put_out.resident_bin.len()]
        .copy_from_slice(&put_out.resident_bin);
    for v_in in [0u8, 1, 9, 10, 11, 19, 42, 99, 100, 200, 255] {
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.a = v_in;
        cpu.pc = put_out.symbols["put_2d"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in put_2d({v_in})");
            cpu.step(&mut hal);
        }
        let expected = (((v_in / 10) as u16) << 8) | ((v_in % 10) as u16);
        assert_eq!(cpu.hl(), expected, "put_2d({v_in}) failed");
    }

    // 2. Swap cycle (a, b = b, a) and 3-way rotation cycle (a, b, c = b, c, a) + u16 Phi accumulators.
    let cycle_src = r#"
static mut C_A: u8 = 0u8;
static mut C_B: u8 = 0u8;
static mut C_C: u8 = 0u8;
static mut C_N: u8 = 0u8;
static mut C_STEP: u16 = 0u16;

pub fn run_swap2() -> u16 {
    let mut a: u8 = C_A;
    let mut b: u8 = C_B;
    let mut n: u8 = C_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | (b as u16)
}

pub fn run_rot3() -> u16 {
    let mut a: u8 = C_A;
    let mut b: u8 = C_B;
    let mut c: u8 = C_C;
    let mut n: u8 = C_N;
    while n > 0u8 {
        let t: u8 = a;
        a = b;
        b = c;
        c = t;
        n = n -% 1u8;
    }
    ((a as u16) << 8u16) | ((b as u16) << 4u16) | (c as u16)
}

pub fn run_accum16() -> u16 {
    let mut acc: u16 = 0x1000u16;
    let step: u16 = C_STEP;
    let mut n: u8 = C_N;
    while n > 0u8 {
        acc = acc +% step;
        n = n -% 1u8;
    }
    acc
}
"#;
    let cyc_prog = aun_front::compile_str(0, cycle_src).expect("front");
    let cyc_out = aun_z80::compile_z80_with_options(
        &cyc_prog,
        &[],
        CompileOptions {
            code_origin: 0x0100,
            ram_base: 0x8000,
            ..CompileOptions::release()
        },
    )
    .expect("Z80 compile phi cycle tests");

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram
        [cyc_out.code_origin as usize..cyc_out.code_origin as usize + cyc_out.resident_bin.len()]
        .copy_from_slice(&cyc_out.resident_bin);
    let g = |name: &str| -> usize {
        cyc_out
            .globals
            .iter()
            .find(|g| g.name == name)
            .unwrap()
            .addr as usize
    };

    for n in 0u8..=5 {
        cpu.ram[g("C_A")] = 0x12;
        cpu.ram[g("C_B")] = 0xA7;
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_swap2"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_swap2({n})");
            cpu.step(&mut hal);
        }
        let exp2 = if n % 2 == 0 { 0x12A7u16 } else { 0xA712u16 };
        assert_eq!(cpu.hl(), exp2, "run_swap2(n={n}) failed");

        cpu.ram[g("C_A")] = 1;
        cpu.ram[g("C_B")] = 2;
        cpu.ram[g("C_C")] = 3;
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_rot3"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_rot3({n})");
            cpu.step(&mut hal);
        }
        let exp3 = match n % 3 {
            0 => (1 << 8) | (2 << 4) | 3,
            1 => (2 << 8) | (3 << 4) | 1,
            _ => (3 << 8) | (1 << 4) | 2,
        };
        assert_eq!(cpu.hl(), exp3, "run_rot3(n={n}) failed");

        let step = 0x0123u16;
        cpu.ram[g("C_STEP")..g("C_STEP") + 2].copy_from_slice(&step.to_le_bytes());
        cpu.ram[g("C_N")] = n;
        cpu.sp = 0x7FFF;
        cpu.push16(0xFFFF);
        cpu.pc = cyc_out.symbols["run_accum16"];
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 5_000, "Z80 timeout in run_accum16({n})");
            cpu.step(&mut hal);
        }
        assert_eq!(
            cpu.hl(),
            0x1000u16.wrapping_add(step.wrapping_mul(n as u16)),
            "run_accum16(n={n}) failed"
        );
    }
}

#[test]
fn z80_e2e_issue39_main_event_loop_retains_cold_outlining() {
    // Standalone `main() { loop { ... } }` event loops call every scene/menu handler in the
    // binary; transitive `loop_hot` must NOT suppress cold outlining across those handlers, while
    // running inside Z80 emulation with exact semantics.
    let src = r#"
        extern "asm" {
            fn _hw_sync(tick: u8 in A) clobbers(A, B, C, D, E, H, L, F);
        }

        static mut ACC: u16 = 0u16;
        static mut DONE: u8 = 0u8;
        static mut SX: u16 = 10u16;
        static mut SY: u16 = 20u16;
        static mut SZ: u16 = 30u16;

        pub fn scene_cold_a(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 7u16;
        }

        pub fn scene_cold_b(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 9u16;
        }

        pub fn scene_cold_c(x: u16, y: u16, z: u16) {
            ACC = ACC + (x ^ 0x13u16) + (y ^ 0x29u16) + (z ^ 0x37u16) + 11u16;
        }

        pub fn main() -> u16 {
            let mut phase: u8 = 0u8;
            loop {
                _hw_sync(phase);
                if phase == 0u8 {
                    scene_cold_a(SX, SY, SZ);
                } else if phase == 1u8 {
                    scene_cold_b(SX, SY, SZ);
                } else if phase == 2u8 {
                    scene_cold_c(SX, SY, SZ);
                } else {
                    DONE = 1u8;
                    break;
                }
                phase = phase + 1u8;
            }
            ACC
        }
    "#;
    let ext_s = r#"
        .area _CODE
        .globl _hw_sync
    _hw_sync:
        ret
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");

    let (sdas_txt, _, _) =
        aun_z80::compile_z80_sdasz80("issue39", &prog, CompileOptions::release()).expect("sdasz80");
    assert!(
        sdas_txt.contains("__aun_out_"),
        "cold handlers called from main() event loop must still emit `__aun_out_*` helpers:\n{sdas_txt}"
    );

    let ext = vec![aun_z80::ExternalAsm {
        name: "sync.s".to_string(),
        source: ext_s.to_string(),
        owner_state: None,
        is_startup: false,
    }];
    let out = aun_z80::compile_z80_with_external_asms(&prog, &ext, CompileOptions::release())
        .expect("bin");
    assert!(
        out.asm_listing.contains("__aun_out_"),
        "bin mode must also emit `__aun_out_*` helpers under main() event loop:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 50_000, "Z80 timeout on #39");
        cpu.step(&mut hal);
    }
    // (10^0x13) + (20^0x29) + (30^0x37) = 25 + 61 + 41 = 127
    // phase 0: 127 + 7 = 134; phase 1: 127 + 9 = 136; phase 2: 127 + 11 = 138 => total 408
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 408);
}

#[test]
fn z80_e2e_issue42_u8_rot_shifts_u16_bitpack_and_ldir_memset() {
    let src = r#"
        struct PackInput {
            f0: u8,
            f1: u8,
            f2: u8,
            f3: u8,
            f4: u8,
            f5: u8,
            f6: u8,
            f7: u8,
        }

        static mut INPUT: PackInput = PackInput {
            f0: 0u8,
            f1: 0u8,
            f2: 0u8,
            f3: 0u8,
            f4: 0u8,
            f5: 0u8,
            f6: 0u8,
            f7: 0u8,
        };
        static mut GUARD_PRE: u8 = 0xAAu8;
        static mut BUF44: [u8; 44] = [0u8; 44];
        static mut GUARD_POST: u8 = 0x55u8;
        static mut BUF8: [u8; 8] = [0u8; 8];
        static mut SHIFT_OUT: [u8; 9] = [0u8; 9];

        pub fn run_u8_shifts(u: u8, s: i8) {
            SHIFT_OUT[0] = u << 5;
            SHIFT_OUT[1] = u << 6;
            SHIFT_OUT[2] = u << 7;
            SHIFT_OUT[3] = u >> 5;
            SHIFT_OUT[4] = u >> 6;
            SHIFT_OUT[5] = u >> 7;
            SHIFT_OUT[6] = (s >> 5) as u8;
            SHIFT_OUT[7] = (s >> 6) as u8;
            SHIFT_OUT[8] = (s >> 7) as u8;
        }

        pub fn pack_u16_key(p: &PackInput) -> u16 {
            ((p.f0 as u16))
                | (((p.f1 & 0x07u8) as u16) << 2)
                | ((p.f2 as u16) << 5)
                | ((p.f3 as u16) << 6)
                | ((p.f4 as u16) << 7)
                | ((p.f5 as u16) << 8)
                | ((p.f6 as u16) << 12)
                | ((p.f7 as u16) << 15)
        }

        pub fn fill_buffers(v44: u8, v8: u8) {
            let mut i: u8 = 0u8;
            while i < 44u8 {
                BUF44[i] = v44;
                i = i +% 1u8;
            }
            let mut j: u8 = 0u8;
            while j < 8u8 {
                BUF8[j] = v8;
                j = j +% 1u8;
            }
        }

        pub fn main() -> u16 {
            // Test edge values for u8 << 5..7, u8 >> 5..7, and i8 >> 5..7
            let vals: [u8; 6] = [0x00u8, 0xFFu8, 0xA5u8, 0x81u8, 0x5Au8, 0x01u8];
            let mut idx: u8 = 0u8;
            while idx < 6u8 {
                let v = vals[idx];
                let sv = v as i8;
                run_u8_shifts(v, sv);
                if SHIFT_OUT[0] != (v << 5)
                    || SHIFT_OUT[1] != (v << 6)
                    || SHIFT_OUT[2] != (v << 7)
                    || SHIFT_OUT[3] != (v >> 5)
                    || SHIFT_OUT[4] != (v >> 6)
                    || SHIFT_OUT[5] != (v >> 7)
                    || SHIFT_OUT[6] != ((sv >> 5) as u8)
                    || SHIFT_OUT[7] != ((sv >> 6) as u8)
                    || SHIFT_OUT[8] != ((sv >> 7) as u8)
                {
                    return 0xEE00u16 +% (idx as u16);
                }
                idx = idx +% 1u8;
            }

            // Test 44-byte LDIR memset and 8-byte short memset without buffer overrun
            fill_buffers(0x3Cu8, 0x7Eu8);
            if GUARD_PRE != 0xAAu8 || GUARD_POST != 0x55u8 {
                return 0xEE10u16;
            }
            let mut k: u8 = 0u8;
            while k < 44u8 {
                if BUF44[k] != 0x3Cu8 {
                    return 0xEE20u16 +% (k as u16);
                }
                k = k +% 1u8;
            }
            let mut m: u8 = 0u8;
            while m < 8u8 {
                if BUF8[m] != 0x7Eu8 {
                    return 0xEE30u16 +% (m as u16);
                }
                m = m +% 1u8;
            }

            // Test bit-packed u16 key across edge inputs
            INPUT.f0 = 0x03u8;
            INPUT.f1 = 0x05u8; // (0x05 & 7) << 2 = 0x0014
            INPUT.f2 = 0x02u8; // << 5 = 0x0040
            INPUT.f3 = 0x03u8; // << 6 = 0x00C0
            INPUT.f4 = 0x05u8; // << 7 = 0x0280
            INPUT.f5 = 0x0Au8; // << 8 = 0x0A00
            INPUT.f6 = 0x06u8; // << 12 = 0x6000
            INPUT.f7 = 0x01u8; // << 15 = 0x8000
            // 0x0003 | 0x0014 | 0x0040 | 0x00C0 | 0x0280 | 0x0A00 | 0x6000 | 0x8000 = 0xEAD7
            let p1 = pack_u16_key(&INPUT);
            if p1 != 0xEAD7u16 {
                return p1;
            }

            INPUT.f0 = 0x00u8;
            INPUT.f1 = 0xFFu8; // &7 << 2 = 0x001C
            INPUT.f2 = 0xA5u8; // << 5 = 0x14A0
            INPUT.f3 = 0x81u8; // << 6 = 0x2040
            INPUT.f4 = 0xFFu8; // << 7 = 0x7F80
            INPUT.f5 = 0x01u8; // << 8 = 0x0100
            INPUT.f6 = 0x02u8; // << 12 = 0x2000
            INPUT.f7 = 0x00u8;
            // 0x001C | 0x14A0 | 0x2040 | 0x7F80 | 0x0100 | 0x2000 = 0x7FFC
            pack_u16_key(&INPUT)
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80_with_options");

    let fn_asm = |label: &str| -> String {
        let mut inside = false;
        let mut lines = Vec::new();
        for line in out.asm_listing.lines() {
            let trimmed = line.trim();
            if trimmed == format!("{label}:") {
                inside = true;
            } else if inside && trimmed.ends_with(':') && !trimmed.starts_with(&format!("{label}_"))
            {
                break;
            }
            if inside {
                lines.push(line);
            }
        }
        lines.join("\n")
    };

    let sh_asm = fn_asm("run_u8_shifts");
    assert!(
        sh_asm.contains("rrca") && sh_asm.contains("rlca"),
        "run_u8_shifts must use rrca/rlca for u8 << 5..7 and >> 5..7:\n{sh_asm}"
    );
    assert!(
        sh_asm.contains("sra a"),
        "run_u8_shifts must preserve exact sra a for signed i8 >> 5..7:\n{sh_asm}"
    );

    let fill_asm = fn_asm("fill_buffers");
    assert!(
        fill_asm.contains("    ldir"),
        "fill_buffers must lower 44-byte memset to overlapping ldir:\n{fill_asm}"
    );
    assert!(
        fill_asm.contains("djnz fill_buffers_"),
        "fill_buffers must preserve djnz for 8-byte short memset:\n{fill_asm}"
    );

    let pack_asm = fn_asm("pack_u16_key");
    let pack_body = pack_asm
        .split_once("pop ix")
        .map(|(_, rest)| rest)
        .unwrap_or(&pack_asm);
    assert!(
        !pack_body.contains("push hl") && !pack_body.contains("pop hl"),
        "pack_u16_key must not emit push hl / pop hl across bit-pack chain:\n{pack_asm}"
    );
    assert!(
        pack_body.contains("ex de, hl")
            && (pack_body.contains("or e") || pack_body.contains("or l"))
            && (pack_body.contains("or d") || pack_body.contains("or h"))
            && !pack_body.contains("__aun_ram"),
        "pack_u16_key should use DE/HL half-word ORs without __aun_ram:\n{pack_asm}"
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 100_000, "Z80 timeout on #42");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(cpu.hl(), 0x7FFC);

    // Explicitly verify every shift result in SHIFT_OUT for the last iteration (v = 0x01, s = 1)
    let out_addr = out
        .globals
        .iter()
        .find(|g| g.name == "SHIFT_OUT")
        .unwrap()
        .addr;
    assert_eq!(cpu.read8(out_addr), 0x01u8 << 5);
    assert_eq!(cpu.read8(out_addr + 1), 0x01u8 << 6);
    assert_eq!(cpu.read8(out_addr + 2), 0x01u8 << 7);
    assert_eq!(cpu.read8(out_addr + 3), 0x01u8 >> 5);
    assert_eq!(cpu.read8(out_addr + 4), 0x01u8 >> 6);
    assert_eq!(cpu.read8(out_addr + 5), 0x01u8 >> 7);

    // Explicitly verify all 44 bytes of BUF44 and the pre/post guard bytes in emulator RAM
    let guard_pre = out
        .globals
        .iter()
        .find(|g| g.name == "GUARD_PRE")
        .unwrap()
        .addr;
    let buf44 = out.globals.iter().find(|g| g.name == "BUF44").unwrap().addr;
    let guard_post = out
        .globals
        .iter()
        .find(|g| g.name == "GUARD_POST")
        .unwrap()
        .addr;
    assert_eq!(cpu.read8(guard_pre), 0xAA);
    for i in 0..44u16 {
        assert_eq!(cpu.read8(buf44 + i), 0x3C, "BUF44[{i}] mismatch");
    }
    assert_eq!(cpu.read8(guard_post), 0x55);
}

#[test]
fn z80_e2e_issue43_signed_cmp_fallthrough_high_byte_spills_and_scan() {
    let src = r#"
        struct Ball {
            pad0: u8,
            active: u8,
            x: i16,
            vx: i16,
            ticks: u8,
            last_idx: u8,
        }

        static mut BALLS: [Ball; 6] = [
            Ball { pad0: 0u8, active: 0u8, x: 0i16, vx: 0i16, ticks: 0u8, last_idx: 0u8 }; 6
        ];

        struct Node {
            f0: u16,
            f1: u16,
        }

        pub fn branch_masks(x: i16, y: i16) -> u16 {
            let mut m: u16 = 0u16;
            if x < y { m = m | 0x0001u16; }
            if x <= y { m = m | 0x0002u16; }
            if x > y { m = m | 0x0004u16; }
            if x >= y { m = m | 0x0008u16; }
            if x < 0x0400i16 { m = m | 0x0010u16; }
            if x >= 0x0400i16 { m = m | 0x0020u16; }
            if x <= 0x03FFi16 { m = m | 0x0040u16; }
            if x > 0x03FFi16 { m = m | 0x0080u16; }
            if x < -1024i16 { m = m | 0x0100u16; }
            if x >= -1024i16 { m = m | 0x0200u16; }
            if x <= -1025i16 { m = m | 0x0400u16; }
            if x > -1025i16 { m = m | 0x0800u16; }
            if x <= 0x0400i16 { m = m | 0x1000u16; }
            if x > 0x0400i16 { m = m | 0x2000u16; }
            if x < 0i16 { m = m | 0x4000u16; }
            if x >= -1i16 { m = m | 0x8000u16; }
            m
        }

        pub fn bool_masks(x: i16, y: i16) -> u16 {
            let c0: bool = x < y;
            let c1: bool = x <= y;
            let c2: bool = x > y;
            let c3: bool = x >= y;
            let c4: bool = x < 0x0400i16;
            let c5: bool = x >= 0x0400i16;
            let c6: bool = x <= 0x03FFi16;
            let c7: bool = x > 0x03FFi16;
            let c8: bool = x < -1024i16;
            let c9: bool = x >= -1024i16;
            let c10: bool = x <= -1025i16;
            let c11: bool = x > -1025i16;
            let c12: bool = x <= 0x0400i16;
            let c13: bool = x > 0x0400i16;
            let c14: bool = x < 0i16;
            let c15: bool = x >= -1i16;
            (c0 as u16)
                | ((c1 as u16) << 1)
                | ((c2 as u16) << 2)
                | ((c3 as u16) << 3)
                | ((c4 as u16) << 4)
                | ((c5 as u16) << 5)
                | ((c6 as u16) << 6)
                | ((c7 as u16) << 7)
                | ((c8 as u16) << 8)
                | ((c9 as u16) << 9)
                | ((c10 as u16) << 10)
                | ((c11 as u16) << 11)
                | ((c12 as u16) << 12)
                | ((c13 as u16) << 13)
                | ((c14 as u16) << 14)
                | ((c15 as u16) << 15)
        }

        pub fn ref_masks(n: &mut Node, delta: i16) -> u16 {
            let v: u16 = n.f0 +% n.f1;
            let s1: u16 = n.f0 >> 1;
            n.f1 = v +% (delta as u16);
            s1 +% n.f1
        }

        pub fn step_balls() {
            for k in 0u8..6u8 {
                let ki: u16 = k as u16;
                if BALLS[ki].active != 0u8 {
                    let next_x: i16 = BALLS[ki].x +% BALLS[ki].vx;
                    if next_x < -1024i16 || next_x >= 0x0400i16 {
                        BALLS[ki].vx = 0i16 -% BALLS[ki].vx;
                    } else {
                        BALLS[ki].x = next_x;
                    }
                    BALLS[ki].ticks = BALLS[ki].ticks +% 1u8;
                    BALLS[ki].last_idx = k;
                }
            }
        }

        pub fn verify_signed_cmps() -> u16 {
            let xs: [i16; 10] = [
                (-32767i16 -% 1i16), -1025i16, -1024i16, -1023i16, -1i16,
                0i16, 1023i16, 1024i16, 1025i16, 32767i16,
            ];
            let ys: [i16; 7] = [
                (-32767i16 -% 1i16), -30000i16, -1024i16, -1i16, 0i16, 1024i16, 32767i16,
            ];
            let mut errs: u16 = 0u16;
            for i in 0u8..10u8 {
                let x: i16 = xs[i as u16];
                for j in 0u8..7u8 {
                    let y: i16 = ys[j as u16];
                    let bm: u16 = branch_masks(x, y);
                    let lm: u16 = bool_masks(x, y);
                    if bm != lm {
                        errs = errs +% 1u16;
                    }
                    // Verify exact partitioning invariants:
                    if ((bm & 0x0010u16) ^ ((bm & 0x0020u16) >> 1)) != 0x0010u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0040u16) ^ ((bm & 0x0080u16) >> 1)) != 0x0040u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0100u16) ^ ((bm & 0x0200u16) >> 1)) != 0x0100u16 { errs = errs +% 1u16; }
                    if ((bm & 0x0400u16) ^ ((bm & 0x0800u16) >> 1)) != 0x0400u16 { errs = errs +% 1u16; }
                    if ((bm & 0x1000u16) ^ ((bm & 0x2000u16) >> 1)) != 0x1000u16 { errs = errs +% 1u16; }
                    // Verify 0x0400 <= vs < consistency (< 1024 == <= 1023, and 1025 fails <= 0x0400)
                    if (bm & 0x0010u16) != ((bm & 0x0040u16) >> 2) { errs = errs +% 1u16; }
                    if (bm & 0x0100u16) != ((bm & 0x0400u16) >> 2) { errs = errs +% 1u16; }
                }
            }
            // Also spot-check exact bitmasks on edge inputs via runtime reference
            if branch_masks(1024i16, (-32767i16 -% 1i16)) != 0x9AACu16 { errs = errs +% 100u16; }
            if branch_masks(1025i16, 1025i16) != 0xAAAAu16 { errs = errs +% 1000u16; }
            if branch_masks(1023i16, 1024i16) != 0x9A53u16 { errs = errs +% 10000u16; }
            errs
        }

        pub fn main() -> u16 {
            let cmp_errs: u16 = verify_signed_cmps();
            if cmp_errs != 0u16 {
                return cmp_errs;
            }
            // Specific boundary sanity check for overflow + aligned constants:
            if !(branch_masks((-32767i16 -% 1i16), 30000i16) == 0x5553u16) {
                return 0xEE01u16;
            }
            if !(branch_masks(32767i16, -30000i16) == 0xAAACu16) {
                return 0xEE02u16;
            }
            if !(branch_masks(-1025i16, -1024i16) == 0x5553u16) {
                return 0xEE03u16;
            }
            if !(branch_masks(-1024i16, -1024i16) == 0x5A5Au16) {
                return 0xEE04u16;
            }

            let mut nd: Node = Node { f0: 20u16, f1: 7u16 };
            let r_sum: u16 = ref_masks(&mut nd, -3i16);
            // s1 = 10, n.f1 = 27 - 3 = 24, r_sum = 34
            if r_sum != 34u16 || nd.f1 != 24u16 {
                return 0xEE05u16;
            }

            // Initialize active balls at index 0, 2, 5; indices 1, 3, 4 remain inactive.
            BALLS[0].active = 1u8;
            BALLS[0].x = 1020i16;
            BALLS[0].vx = 5i16;   // bounces at >= 0x0400 (1025 >= 1024)
            BALLS[2].active = 1u8;
            BALLS[2].x = -1020i16;
            BALLS[2].vx = -4i16;  // hits -1024 (>= -1024): moves to -1024
            BALLS[5].active = 1u8;
            BALLS[5].x = -1024i16;
            BALLS[5].vx = -1i16;  // bounces at < -1024 (-1025 < -1024)

            step_balls();

            if BALLS[0].vx != -5i16 || BALLS[0].x != 1020i16 || BALLS[0].ticks != 1u8 || BALLS[0].last_idx != 0u8 {
                return 0xEE06u16;
            }
            if BALLS[1].ticks != 0u8 || BALLS[3].ticks != 0u8 || BALLS[4].ticks != 0u8 {
                return 0xEE07u16;
            }
            if BALLS[2].x != -1024i16 || BALLS[2].vx != -4i16 || BALLS[2].ticks != 1u8 || BALLS[2].last_idx != 2u8 {
                return 0xEE08u16;
            }
            if BALLS[5].vx != 1i16 || BALLS[5].x != -1024i16 || BALLS[5].ticks != 1u8 || BALLS[5].last_idx != 5u8 {
                return 0xEE09u16;
            }
            0x4343u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
        .expect("compile_z80");

    assert!(
        out.asm_listing.contains("_cmp_ovf_") || out.asm_listing.contains("__aun_cmp_s16"),
        "expected out-of-line _cmp_ovf_ stubs or cold __aun_cmp_s16 helper in listing:\n{}",
        out.asm_listing
    );
    assert!(
        (out.asm_listing.contains("ld a, (hl)") || out.asm_listing.contains("ld a, (ix + 1)"))
            && out.asm_listing.contains("djnz "),
        "expected HL/IX + djnz scan loop lowering for step_balls:\n{}",
        out.asm_listing
    );

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.sp = 0xF000;
    cpu.write8(0xFFFF, 0x76);
    cpu.push16(0xFFFF);
    cpu.pc = out.code_origin;
    cpu.halted = false;
    while !cpu.halted {
        assert!(cpu.steps < 500_000, "Z80 timeout on #43");
        cpu.step(&mut hal);
    }
    assert_eq!(cpu.sp, 0xF000);
    assert_eq!(
        cpu.hl(),
        0x4343,
        "unexpected result 0x{:04X} (err code or checksum mismatch)",
        cpu.hl()
    );
}

#[test]
fn z80_e2e_issue48_countdown_early_exit_iv_rewrite() {
    let src = r#"
        struct Slot { active: u8, val: u8 }
        static mut SLOTS3: [Slot; 3] = [Slot { active: 0u8, val: 0u8 }; 3];
        static mut GUARD3: [u8; 4] = [0xA5u8; 4];
        static mut FOUND: u8 = 0xFFu8;

        static mut SLOTS6: [Slot; 6] = [Slot { active: 0u8, val: 0u8 }; 6];
        static mut CAPS: [u8; 4] = [0u8; 4];
        static mut CAPS_OUT: [u8; 4] = [0u8; 4];
        static mut CAPS_GUARD: [u8; 4] = [0x5Au8; 4];

        pub fn find_return(v: u8) {
            for i in 0u8..3u8 {
                let ii: u16 = i as u16;
                if SLOTS3[ii].active == 0u8 {
                    SLOTS3[ii].active = 1u8;
                    SLOTS3[ii].val = v;
                    FOUND = i;
                    return;
                }
            }
        }

        pub fn find_break() -> u8 {
            let mut found: u8 = 0xFFu8;
            for i in 0u8..6u8 {
                let ii: u16 = i as u16;
                if SLOTS6[ii].active == 0u8 {
                    found = i;
                    break;
                }
            }
            found
        }

        pub fn collect_capsule() {
            for i in 0u8..4u8 {
                let ii: u16 = i as u16;
                if CAPS[ii] == 0u8 {
                    CAPS[ii] = 1u8;
                    CAPS_OUT[ii] = i +% 10u8;
                    break;
                }
            }
        }

        pub fn find_u16_return(n: u16, want: u16) -> u16 {
            for i in 0u16..n {
                if i == want {
                    return i;
                }
            }
            0xFFFFu16
        }

        pub fn find_u16_break(n: u16, want: u16) -> u16 {
            let mut out: u16 = 0xFFFFu16;
            for i in 0u16..n {
                if i == want {
                    out = i +% 100u16;
                    break;
                }
            }
            out
        }

        pub fn reuse_iv_after_break(stop: u8) -> u8 {
            let mut i: u8 = 0u8;
            while i < 3u8 {
                if i == stop {
                    break;
                }
                i = i +% 1u8;
            }
            while i < 5u8 {
                i = i +% 1u8;
            }
            i
        }

        pub fn main() -> u16 {
            // 1. Sequential find_return: fills slots 0, 1, 2 in order without touching GUARD3.
            find_return(0x11u8);
            if FOUND != 0u8 || SLOTS3[0].active != 1u8 || SLOTS3[0].val != 0x11u8 || SLOTS3[1].active != 0u8 {
                return 0xEE01u16;
            }
            find_return(0x22u8);
            if FOUND != 1u8 || SLOTS3[1].active != 1u8 || SLOTS3[1].val != 0x22u8 || SLOTS3[2].active != 0u8 {
                return 0xEE02u16;
            }
            find_return(0x33u8);
            if FOUND != 2u8 || SLOTS3[2].active != 1u8 || SLOTS3[2].val != 0x33u8 {
                return 0xEE03u16;
            }
            FOUND = 0xFFu8;
            find_return(0x44u8);
            if FOUND != 0xFFu8 || GUARD3[0] != 0xA5u8 || GUARD3[3] != 0xA5u8 {
                return 0xEE04u16;
            }

            // 2. find_break: returns first free index 0..5 or 0xFF.
            if find_break() != 0u8 { return 0xEE05u16; }
            SLOTS6[0].active = 1u8;
            SLOTS6[1].active = 1u8;
            if find_break() != 2u8 { return 0xEE06u16; }
            SLOTS6[2].active = 1u8;
            SLOTS6[3].active = 1u8;
            SLOTS6[4].active = 1u8;
            if find_break() != 5u8 { return 0xEE07u16; }
            SLOTS6[5].active = 1u8;
            if find_break() != 0xFFu8 { return 0xEE08u16; }

            // 3. collect_capsule: writes ascending index into CAPS_OUT[ii] inside break arm.
            collect_capsule();
            collect_capsule();
            if CAPS_OUT[0] != 10u8 || CAPS_OUT[1] != 11u8 || CAPS_OUT[2] != 0u8 || CAPS_GUARD[0] != 0x5Au8 {
                return 0xEE09u16;
            }

            // 4. u16 early return/break & post-loop i reuse.
            if find_u16_return(5u16, 1u16) != 1u16 || find_u16_return(5u16, 9u16) != 0xFFFFu16 {
                return 0xEE0Au16;
            }
            if find_u16_break(6u16, 2u16) != 102u16 || find_u16_break(6u16, 8u16) != 0xFFFFu16 {
                return 0xEE0Bu16;
            }
            if reuse_iv_after_break(1u8) != 5u8 || reuse_iv_after_break(9u8) != 5u8 {
                return 0xEE0Cu16;
            }
            0x4848u16
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front");
    aun_ir::verify::verify_program(&prog).expect("verify");

    for (is_release, opts) in [
        (false, CompileOptions::debug()),
        (true, CompileOptions::release()),
    ] {
        let out = aun_z80::compile_z80_with_options(&prog, &[], opts).expect("compile_z80");
        if is_release {
            assert!(
                out.asm_listing.contains("djnz "),
                "expected scan loops with early exit to still use djnz in release:\n{}",
                out.asm_listing
            );
        }
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.sp = 0xF000;
        cpu.write8(0xFFFF, 0x76);
        cpu.push16(0xFFFF);
        cpu.pc = out.code_origin;
        cpu.halted = false;
        while !cpu.halted {
            assert!(cpu.steps < 500_000, "Z80 timeout on #48");
            cpu.step(&mut hal);
        }
        assert_eq!(cpu.sp, 0xF000);
        assert_eq!(
            cpu.hl(),
            0x4848,
            "unexpected result 0x{:04X} (is_release={is_release})",
            cpu.hl()
        );
    }
}

#[test]
fn z80_e2e_issue588_zero_struct_array_loop_and_ptr_reset() {
    // Reproduces #588:
    // 1. `for i in 0..10 { S5B_TELE_BUF[i] = S5bTeleSlot { .. }; }` (6B struct) -> single `__aun_memzero8` (60B).
    // 2. `for i in 0..8 { SMALL_BUF[i].a = 0; SMALL_BUF[i].b = 0; }` (3B struct) -> single `__aun_memzero8` (24B).
    // 3. `*sl = S5bTeleSlot { .. }` and explicit all-zero literal -> compact `__aun_memzero8` (6B), no temp copy.
    let src = r#"
struct S5bTeleSlot {
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    e: u8,
    f: u8,
}

struct SmallSlot {
    a: u8,
    b: u16,
}

static mut G_GUARD_BEFORE: u8 = 0xA5;
static mut S5B_TELE_BUF: [S5bTeleSlot; 10] = [S5bTeleSlot { .. }; 10];
static mut G_GUARD_MID: u8 = 0x5A;
static mut SMALL_BUF: [SmallSlot; 8] = [SmallSlot { .. }; 8];
static mut G_GUARD_AFTER: u8 = 0x3C;

#[inline(never)]
pub fn clear_tele_buf() {
    for i in 0u8..10u8 {
        S5B_TELE_BUF[i] = S5bTeleSlot { .. };
    }
}

#[inline(never)]
pub fn clear_small_buf() {
    for i in 0u8..8u8 {
        SMALL_BUF[i].a = 0u8;
        SMALL_BUF[i].b = 0u16;
    }
}

#[inline(never)]
pub fn reset_slot_default(sl: &mut S5bTeleSlot) {
    *sl = S5bTeleSlot { .. };
}

#[inline(never)]
pub fn reset_slot_explicit(sl: &mut S5bTeleSlot) {
    *sl = S5bTeleSlot { a: 0u8, b: 0u8, c: 0u8, d: 0u8, e: 0u8, f: 0u8 };
}

pub fn main() -> u8 {
    G_GUARD_BEFORE = 0xA5u8;
    G_GUARD_MID = 0x5Au8;
    G_GUARD_AFTER = 0x3Cu8;

    for i in 0u8..10u8 {
        S5B_TELE_BUF[i].a = i +% 1u8;
        S5B_TELE_BUF[i].f = 0xFFu8;
    }
    for i in 0u8..8u8 {
        SMALL_BUF[i].a = 0x77u8;
        SMALL_BUF[i].b = 0xBEEFu16;
    }

    clear_tele_buf();
    clear_small_buf();

    if G_GUARD_BEFORE != 0xA5u8 || G_GUARD_MID != 0x5Au8 || G_GUARD_AFTER != 0x3Cu8 {
        return 1u8;
    }
    for i in 0u8..10u8 {
        if S5B_TELE_BUF[i].a != 0u8 || S5B_TELE_BUF[i].f != 0u8 {
            return 2u8;
        }
    }
    for i in 0u8..8u8 {
        if SMALL_BUF[i].a != 0u8 || SMALL_BUF[i].b != 0u16 {
            return 3u8;
        }
    }

    S5B_TELE_BUF[3u8] = S5bTeleSlot { a: 1u8, b: 2u8, c: 3u8, d: 4u8, e: 5u8, f: 6u8 };
    reset_slot_default(&mut S5B_TELE_BUF[3u8]);
    if S5B_TELE_BUF[3u8].a != 0u8 || S5B_TELE_BUF[3u8].d != 0u8 || S5B_TELE_BUF[3u8].f != 0u8 {
        return 4u8;
    }

    S5B_TELE_BUF[7u8] = S5bTeleSlot { a: 9u8, b: 8u8, c: 7u8, d: 6u8, e: 5u8, f: 4u8 };
    reset_slot_explicit(&mut S5B_TELE_BUF[7u8]);
    if S5B_TELE_BUF[7u8].a != 0u8 || S5B_TELE_BUF[7u8].c != 0u8 || S5B_TELE_BUF[7u8].f != 0u8 {
        return 5u8;
    }

    0u8
}
"#;
    let mut prog = aun_front::compile_str(0, src).expect("front #588");
    prog.opt_goal = aun_ir::OptGoal::Size;
    let cfg = aun_ir::opt::OptConfig::z80();
    aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
    aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
    aun_ir::verify::verify_program(&prog).expect("verify #588");

    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #588");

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

    for (fn_name, expected_cnt) in [
        ("clear_tele_buf", "0x3B"),
        ("clear_small_buf", "0x17"),
        ("reset_slot_default", "0x05"),
        ("reset_slot_explicit", "0x05"),
    ] {
        let body = extract(fn_name);
        assert!(
            body.contains("call __aun_memzero8") || body.contains("jp __aun_memzero8"),
            "issue #588: {fn_name} should use __aun_memzero8:\n{body}"
        );
        assert!(
            body.contains(&format!("ld a, {expected_cnt}")),
            "issue #588: {fn_name} should pass count {expected_cnt} to __aun_memzero8:\n{body}"
        );
        assert!(
            !body.contains("djnz"),
            "issue #588: {fn_name} should not keep a loop:\n{body}"
        );
    }

    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #588 Z80 runtime failed at check {}", cpu.a);
}

#[test]
fn z80_e2e_issue592_hoist_ix_stride_and_leaf_hl_accumulator() {
    // Reproduces #592 (`s5b_cap_busy_mask` in bbb88):
    // 1. Loop-invariant `ld de, 0x0005` before `add ix, de` must be hoisted before the loop label.
    // 2. Call-free leaf-loop `u8` accumulator `mask` must live in `L`/`H` instead of `__aun_ram`.
    let src = r#"
struct Capsule {
    active: u8,
    x: u8,
    y: u8,
    vx: u8,
    vy: u8,
}

static mut G_CAPSULES: [Capsule; 6] = [Capsule { .. }; 6];
static mut G_CAP_BUSY: [u8; 6] = [0u8; 6];

#[inline(never)]
pub fn s5b_cap_busy_mask() -> u8 {
    let mut mask: u8 = 0u8;
    let mut bit: u8 = 1u8;
    for k in 0u8..6u8 {
        if G_CAPSULES[k].active != 0u8 || G_CAP_BUSY[k] != 0u8 {
            mask = mask | bit;
        }
        bit = bit << 1u8;
    }
    mask
}

pub fn main() -> u8 {
    for i in 0u8..6u8 {
        G_CAPSULES[i].active = 0u8;
        G_CAP_BUSY[i] = 0u8;
    }
    G_CAPSULES[0u8].active = 1u8; // bit 0 = 1
    G_CAP_BUSY[2u8] = 1u8;        // bit 2 = 4
    G_CAPSULES[4u8].active = 1u8; // bit 4 = 16
    G_CAP_BUSY[4u8] = 1u8;
    G_CAP_BUSY[5u8] = 1u8;        // bit 5 = 32
    // Expected mask = 1 | 4 | 16 | 32 = 53 (0x35)
    if s5b_cap_busy_mask() != 0x35u8 {
        return 1u8;
    }
    G_CAPSULES[0u8].active = 0u8;
    G_CAP_BUSY[2u8] = 0u8;
    G_CAPSULES[4u8].active = 0u8;
    G_CAP_BUSY[4u8] = 0u8;
    G_CAP_BUSY[5u8] = 0u8;
    if s5b_cap_busy_mask() != 0u8 {
        return 2u8;
    }
    0u8
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #592");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        // Verify `--no-shadow-regs` hoists `ld de, 0x0005` out of the djnz loop and keeps mask in reg.
        let out_no = aun_z80::compile_z80_with_options(
            &prog,
            &[],
            CompileOptions {
                no_shadow_regs: true,
                ..CompileOptions::release()
            },
        )
        .expect("z80 #592 (--no-shadow-regs)");
        let extract_fn = |asm: &str| -> String {
            asm.lines()
                .skip_while(|l| l.trim() != "s5b_cap_busy_mask:")
                .skip(1)
                .take_while(|l| {
                    !l.trim().ends_with(':') || l.trim().starts_with("s5b_cap_busy_mask_")
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let body_no = extract_fn(&out_no.asm_listing);
        let djnz_no = body_no
            .find("djnz ")
            .unwrap_or_else(|| panic!("expected djnz loop ({goal:?}):\n{body_no}"));
        let lbl_no = body_no[djnz_no + 5..]
            .lines()
            .next()
            .unwrap()
            .trim()
            .to_string();
        let hdr_no = body_no
            .find(&format!("{lbl_no}:"))
            .unwrap_or_else(|| panic!("missing loop header {lbl_no}:\n{body_no}"));
        assert!(
            !body_no[hdr_no..djnz_no].contains("ld de, 0x0005"),
            "issue #592 ({goal:?}, --no-shadow-regs): ld de, 0x0005 must be hoisted out of loop:\n{body_no}"
        );
        assert!(
            !body_no.contains("ld (__aun_ram") && !body_no.contains("ld hl, __aun_ram"),
            "issue #592 ({goal:?}, --no-shadow-regs): mask accumulator must live in a register:\n{body_no}"
        );

        // Default-ON shadow mode must never bloat vs `--no-shadow-regs`, keep mask in registers,
        // and execute identically on the Z80 VM.
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #592");
        let body = extract_fn(&out.asm_listing);
        assert!(
            !body.contains("ld (__aun_ram"),
            "issue #592 ({goal:?}, default-ON): mask accumulator must not spill to __aun_ram:\n{body}"
        );
        assert!(
            out.resident_bin.len() <= out_no.resident_bin.len(),
            "issue #592 ({goal:?}): default-ON ({}B) must not bloat vs --no-shadow-regs ({}B):\n{body}",
            out.resident_bin.len(),
            out_no.resident_bin.len()
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(
            cpu.a, 0,
            "issue #592 ({goal:?}) Z80 runtime failed at check {}:\n{body}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue598_stride_loop_keeps_ptr_in_hl_with_hoisted_de() {
    let src = r#"
struct Cap { active: u8, x: u8, y: u8, kind: u8, pad: u8 }
static mut CAPS: [Cap; 6] = [
    Cap { active: 0u8, x: 0u8, y: 0u8, kind: 0u8, pad: 0u8 }; 6
];
static mut BUSY: [u8; 6] = [0u8; 6];

#[inline(never)]
pub fn pre_cap_guard() -> u8 {
    let mut i: u8 = 0u8;
    while i < 6u8 {
        if CAPS[i].active != 0u8 && BUSY[i] == 0u8 {
            return 1u8;
        }
        i = i +% 1u8;
    }
    0u8
}

pub fn main() -> u8 {
    CAPS[0u8].active = 1u8;
    BUSY[0u8] = 1u8;
    CAPS[3u8].active = 1u8;
    BUSY[3u8] = 0u8;
    if pre_cap_guard() != 1u8 {
        return 1u8;
    }
    BUSY[3u8] = 1u8;
    if pre_cap_guard() != 0u8 {
        return 2u8;
    }
    0u8
}
"#;
    for goal in [aun_ir::OptGoal::Size, aun_ir::OptGoal::Speed] {
        let mut prog = aun_front::compile_str(0, src).expect("front #598");
        prog.opt_goal = goal;
        let cfg = aun_ir::opt::OptConfig::z80();
        aun_ir::opt::optimize_program_with_config(&mut prog, &cfg);
        aun_ir::opt::strip_disabled_asserts(&mut prog, &cfg, |_| false);
        let out = aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release())
            .expect("z80 #598");
        let body: String = out
            .asm_listing
            .lines()
            .skip_while(|l| l.trim() != "pre_cap_guard:")
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("pre_cap_guard_"))
            .collect::<Vec<_>>()
            .join("\n");
        let djnz_pos = body
            .find("djnz ")
            .unwrap_or_else(|| panic!("expected djnz loop ({goal:?}):\n{body}"));
        let loop_lbl = body[djnz_pos + 5..]
            .lines()
            .next()
            .unwrap()
            .trim()
            .to_string();
        let hdr_pos = body
            .find(&format!("{loop_lbl}:"))
            .unwrap_or_else(|| panic!("missing loop header {loop_lbl}:\n{body}"));
        let loop_slice = &body[hdr_pos..djnz_pos];
        assert!(
            !loop_slice.contains("ex de, hl")
                && !loop_slice.contains("ld h, d")
                && !loop_slice.contains("ld de, 0x0005"),
            "issue #598 ({goal:?}): loop must keep base pointer in HL with hoisted DE stride:\n{body}"
        );
        let mut cpu = Z80::new();
        let mut hal = MockHal::default();
        cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
            .copy_from_slice(&out.resident_bin);
        cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
        assert_eq!(
            cpu.a, 0,
            "issue #598 ({goal:?}) Z80 runtime failed at check {}:\n{body}",
            cpu.a
        );
    }
}

#[test]
fn z80_e2e_issue605_iy_second_loop_ptr_and_cse_reverse_iv() {
    let src = r#"
struct Orb { alive: u8, x: u8, y: u8 }
struct Meta { active: u8, tag: u8, pad: u8 }
static mut ORBS: [Orb; 4] = [Orb { alive: 0u8, x: 0u8, y: 0u8 }; 4];
static mut METAS: [Meta; 4] = [Meta { active: 0u8, tag: 0u8, pad: 0u8 }; 4];
static mut FLAGS: [u8; 4] = [0u8; 4];
static mut ACC: u8 = 0u8;

#[inline(never)]
pub fn draw_orb(x: u8, y: u8, idx: u8) {
    ACC = ACC +% x +% y +% idx;
}

#[inline(never)]
pub fn render_orbs_dual_ptr(mode: u8) -> u8 {
    if mode == 0u8 {
        return 0u8;
    }
    if mode == 1u8 {
        return 1u8;
    }
    let mut i: u8 = 0u8;
    while i < 4u8 {
        let a = ORBS[i].alive;
        let b = METAS[i].active;
        if a != 0u8 && b != 0u8 {
            draw_orb(ORBS[i].x +% METAS[i].tag, ORBS[i].y, i);
        }
        i = i +% 1u8;
    }
    ACC
}

#[inline(never)]
pub fn render_orbs_rev_iv(mode: u8) -> u8 {
    if mode == 0u8 {
        return 0u8;
    }
    let mut i: u8 = 0u8;
    while i < 4u8 {
        if ORBS[i].alive != 0u8 && FLAGS[i] != 0u8 {
            draw_orb(ORBS[i].x, ORBS[i].y, i);
        }
        i = i +% 1u8;
    }
    ACC
}

pub fn main() -> u8 {
    ORBS[0u8] = Orb { alive: 1u8, x: 10u8, y: 20u8 };
    METAS[0u8] = Meta { active: 1u8, tag: 3u8, pad: 0u8 };
    FLAGS[0u8] = 1u8;
    ORBS[2u8] = Orb { alive: 1u8, x: 5u8, y: 7u8 };
    METAS[2u8] = Meta { active: 1u8, tag: 1u8, pad: 0u8 };
    FLAGS[2u8] = 1u8;
    ORBS[3u8] = Orb { alive: 1u8, x: 99u8, y: 99u8 };
    METAS[3u8] = Meta { active: 0u8, tag: 9u8, pad: 0u8 };
    FLAGS[3u8] = 0u8;
    let r1 = render_orbs_dual_ptr(2u8);
    if r1 != (13u8 +% 20u8 +% 0u8 +% 6u8 +% 7u8 +% 2u8) {
        return 1u8;
    }
    ACC = 0u8;
    let r2 = render_orbs_rev_iv(2u8);
    if r2 != (10u8 +% 20u8 +% 0u8 +% 5u8 +% 7u8 +% 2u8) {
        return 2u8;
    }
    if render_orbs_dual_ptr(0u8) != 0u8 || render_orbs_dual_ptr(1u8) != 1u8 {
        return 3u8;
    }
    0u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #605");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #605");
    let fn_body = |name: &str| {
        out.asm_listing
            .lines()
            .skip_while(|l| l.trim() != format!("{name}:"))
            .skip(1)
            .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with(&format!("{name}_")))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let b_dual = fn_body("render_orbs_dual_ptr");
    let b_rev = fn_body("render_orbs_rev_iv");
    assert!(
        b_dual.contains("ix") && b_dual.contains("iy"),
        "issue #605: dual parallel array pointers in call-containing loop must allocate both IX and IY:\n{b_dual}"
    );
    assert_eq!(
        b_rev.matches("sub b").count(),
        1,
        "issue #605: reverse-IV (N - b) in djnz loop must be CSE'd to a single sub b:\n{b_rev}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(
        cpu.a, 0,
        "issue #605 Z80 runtime failed at check {}:\n{b_dual}\n---\n{b_rev}",
        cpu.a
    );
}

#[test]
fn z80_e2e_issue607_single_field_struct_scan_uses_biased_hl_and_acc_in_a() {
    let src = r#"
struct TeleSlot {
    x: u8,
    y: u8,
    vx: u8,
    vy: u8,
    meta: u8,
    mask: u8,
}

static mut S5B_TELE_BUF: [TeleSlot; 10] = [TeleSlot {
    x: 0u8,
    y: 0u8,
    vx: 0u8,
    vy: 0u8,
    meta: 0u8,
    mask: 0u8,
}; 10];

#[inline(never)]
pub fn s5b_tele_any_drawn() -> bool {
    let mut acc: u8 = 0u8;
    for i in 0u8..10u8 {
        acc = acc | S5B_TELE_BUF[i].mask;
    }
    acc != 0u8
}

pub fn main() -> u8 {
    if s5b_tele_any_drawn() {
        return 1u8;
    }
    S5B_TELE_BUF[7u8].mask = 0x40u8;
    if !s5b_tele_any_drawn() {
        return 2u8;
    }
    S5B_TELE_BUF[7u8].mask = 0u8;
    S5B_TELE_BUF[0u8].mask = 0x01u8;
    if !s5b_tele_any_drawn() {
        return 3u8;
    }
    S5B_TELE_BUF[0u8].mask = 0u8;
    if s5b_tele_any_drawn() {
        return 4u8;
    }
    0u8
}
"#;
    let prog = aun_front::compile_str(0, src).expect("front #607");
    let out =
        aun_z80::compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("z80 #607");
    let body: String = out
        .asm_listing
        .lines()
        .skip_while(|l| l.trim() != "s5b_tele_any_drawn:")
        .skip(1)
        .take_while(|l| !l.trim().ends_with(':') || l.trim().starts_with("s5b_tele_any_drawn_"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !body.contains("ix"),
        "issue #607: s5b_tele_any_drawn must not use IX:\n{body}"
    );
    assert!(
        body.contains("or (hl)") && body.contains("add hl, de"),
        "issue #607: s5b_tele_any_drawn must use biased HL with or (hl) + add hl, de:\n{body}"
    );
    assert!(
        !body.contains("ld a, c") && !body.contains("ld c, a"),
        "issue #607: s5b_tele_any_drawn must keep accumulator in A without C spill:\n{body}"
    );
    let mut cpu = Z80::new();
    let mut hal = MockHal::default();
    cpu.ram[out.code_origin as usize..out.code_origin as usize + out.resident_bin.len()]
        .copy_from_slice(&out.resident_bin);
    cpu.call(&mut hal, out.symbols["main"], 0, 200_000);
    assert_eq!(cpu.a, 0, "issue #607 runtime failed at check {}", cpu.a);
}
