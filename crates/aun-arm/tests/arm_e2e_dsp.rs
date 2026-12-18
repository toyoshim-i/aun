//! End-to-end Cortex-M33 DSP lowering tests (`smulwb` / `smlawb` selection) on `ThumbVm`.

#[path = "support/thumb_vm.rs"]
#[allow(dead_code)]
mod thumb_vm;

use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

#[test]
fn rp2350_e2e_issue503_ranged_wrapping_mul_shr16_lowers_to_smulwb_smlawb() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 8] @ 0x20011900;

        // `g` is range-annotated, so `x * g` provably fits in i32: wrapping == exact.
        #[inline(never)]
        fn ranged_mul(x: i16, g: i32 in 0..=65536) -> i32 {
            ((x as i32) *% g) >> 16i32
        }

        #[inline(never)]
        fn ranged_mac(acc: i32, x: i16, g: i32 in 0..=65536) -> i32 {
            acc +% (((x as i32) *% g) >> 16i32)
        }

        // No range on `g`: the 32-bit product may wrap and must keep wrapping semantics.
        #[inline(never)]
        fn wrapping_mul(x: i16, g: i32) -> i32 {
            ((x as i32) *% g) >> 16i32
        }

        pub fn main() {
            OUT[0] = ranged_mul(-32767i16, 65536i32) as u32;
            OUT[1] = ranged_mul(12345i16, 40000i32) as u32;
            OUT[2] = ranged_mac(1000i32, -20000i16, 65536i32) as u32;
            OUT[3] = wrapping_mul(30000i16, 0x7FFF_FFFFi32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #503");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #503");
    let asm = &out.asm_listing;
    let body = |name: &str| -> String {
        let start = asm.find(&format!("// fn {name}")).expect(name);
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    assert!(
        body("ranged_mul").contains("smulwb "),
        "issue #503: expected `smulwb` for ranged (x *% g) >> 16:\n{asm}"
    );
    assert!(
        body("ranged_mac").contains("smlawb "),
        "issue #503: expected `smlawb` for acc + ranged (x *% g) >> 16:\n{asm}"
    );
    assert!(
        !body("wrapping_mul").contains("smulwb "),
        "issue #503: unranged (x *% g) >> 16 must keep 32-bit wrapping semantics:\n{asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_1900) as i32, -32767);
    assert_eq!(
        vm.read32(0x2001_1904) as i32,
        ((12345i64 * 40000) >> 16) as i32
    );
    assert_eq!(vm.read32(0x2001_1908) as i32, 1000 - 20000);
    assert_eq!(
        vm.read32(0x2001_190C) as i32,
        30000i32.wrapping_mul(0x7FFF_FFFF) >> 16
    );
}

#[test]
fn rp2350_e2e_issue503_asm_with_clobber_list_keeps_r2_r3_temps() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut IN: [i16; 4] @ 0x20011800;
        static mut OUT: [i32; 8] @ 0x20011900;

        fn sat16(x: i32) -> i16 {
            let mut res: i32 = 0i32;
            unsafe { asm!("ssat r0, #16, r0", in("r0") x, out("r0") res, clobbers(r0)); }
            res as i16
        }

        // The block names r3 and overwrites it: values cached there must survive.
        fn sat16_r3(x: i32) -> i16 {
            let mut res: i32 = 0i32;
            unsafe {
                asm!("mov r3, #0", "ssat r0, #16, r0", in("r0") x, out("r0") res, clobbers(r0, r3));
            }
            res as i16
        }

        #[inline(never)]
        fn mix(g: i32 in 0..=65536) {
            for n in 0u32..4u32 {
                let filt: i32 = IN[n] as i32;
                let y: i16 = sat16((filt *% g) >> 15i32);
                OUT[n] = OUT[n] +% (filt >> 1i32) +% (y as i32);
            }
        }

        #[inline(never)]
        fn mix_r3(g: i32 in 0..=65536) {
            for n in 0u32..4u32 {
                let filt: i32 = IN[n] as i32;
                let y: i16 = sat16_r3((filt *% g) >> 15i32);
                OUT[n +% 4u32] = OUT[n +% 4u32] +% (filt >> 1i32) +% (y as i32);
            }
        }

        pub fn main() {
            IN[0] = 32767i16; IN[1] = -32767i16; IN[2] = 1234i16; IN[3] = -5i16;
            mix(65536i32);
            mix_r3(40000i32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #503 asm");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #503 asm");
    let asm = &out.asm_listing;
    let start = asm.find("// fn mix ").expect("mix");
    let rest = &asm[start + 1..];
    let mix_body = &rest[..rest.find("// fn ").unwrap_or(rest.len())];
    // The loop body (its back edge is the only `blo`): no spill stores and no copies around
    // the asm block.
    let loop_end = mix_body.find("    blo ").expect("rotated loop");
    let loop_start = mix_body[..loop_end].rfind("__bb").expect("loop label");
    let loop_body = &mix_body[loop_start..loop_end];
    assert!(
        !loop_body
            .lines()
            .any(|l| l.trim_start().starts_with("mov ") || l.contains("[r9,")),
        "issue #503: values live across a clobbers(r0) asm block must stay in registers:\n{mix_body}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(400_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    let input = [32767i32, -32767, 1234, -5];
    for (n, &x) in input.iter().enumerate() {
        let sat = |v: i32| v.clamp(-32768, 32767);
        assert_eq!(
            vm.read32(0x2001_1900 + 4 * n as u32) as i32,
            (x >> 1) + sat((x * 65536) >> 15),
            "mix n={n}"
        );
        assert_eq!(
            vm.read32(0x2001_1910 + 4 * n as u32) as i32,
            (x >> 1) + sat(((x as i64 * 40000) >> 15) as i32),
            "mix_r3 n={n}"
        );
    }
}

#[test]
fn rp2350_e2e_issue536_isr_preserves_high_callee_saved_asm_clobbers() {
    let make_src = |isr_body: &str| {
        format!(
            r#"
        target pico2 : arm(cortex_m33) {{
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
            interrupt_controller Nvic {{
                disable => asm!("cpsid i");
                enable  => asm!("cpsie i");
                source TimerIrq0 @ vector(0x0040);
            }}
        }}

        static mut TICK: u32 @ 0x20011A00;

        #[interrupt(TimerIrq0)]
        fn timer_isr() {{
            {isr_body}
            TICK = TICK +% 1u32;
        }}

        pub fn main() {{
            TICK = 0u32;
        }}
    "#
        )
    };

    let plain_prog = aun_front::compile_str(0, &make_src("")).expect("front-end plain isr");
    let plain_out = compile_arm(&plain_prog, CompileOptions::release()).expect("compile plain isr");
    let plain_isr = plain_out
        .asm_listing
        .split("// fn timer_isr")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        plain_isr.contains("push {r4, r5, r6, r7, r9, lr}")
            && plain_isr.contains("pop {r4, r5, r6, r7, r9, pc}"),
        "plain ISR should keep standard save/restore list:\n{plain_isr}"
    );

    let clob_body = r#"
        unsafe {
            asm!("mov r8, #1", "mov r10, #2", clobbers(r8, r10));
            asm!("mov r11, #3");
        }
    "#;
    let clob_prog = aun_front::compile_str(0, &make_src(clob_body)).expect("front-end clob isr");
    let clob_out = compile_arm(&clob_prog, CompileOptions::release()).expect("compile clob isr");
    let clob_isr = clob_out
        .asm_listing
        .split("// fn timer_isr")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        clob_isr.contains("push {r4, r5, r6, r7, r8, r9, r10, r11, lr}")
            && clob_isr.contains("pop {r4, r5, r6, r7, r8, r9, r10, r11, pc}"),
        "#536: ISR must save and restore clobbered r8/r10/r11:\n{clob_isr}"
    );
    assert_eq!(
        clob_out.max_stack_bytes,
        plain_out.max_stack_bytes + 12,
        "#536: static stack bound must account for 3 extra saved high registers"
    );
}

#[test]
fn rp2350_e2e_issue535_memset_and_memcpy_loop_idiom_lowering() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut BUF_ZERO: [u8; 35] @ 0x20011B00;
        static mut BUF_FILL: [u8; 10] @ 0x20011B40;
        static mut BUF_SRC:  [u8; 35] @ 0x20011B60;
        static mut BUF_DST:  [u8; 35] @ 0x20011BA0;

        #[inline(never)]
        fn zero_buf() {
            let mut i: u32 = 0u32;
            while i < 35u32 {
                BUF_ZERO[i] = 0u8;
                i += 1u32;
            }
        }

        #[inline(never)]
        fn fill_small(v: u8) {
            let mut i: u32 = 0u32;
            while i < 10u32 {
                BUF_FILL[i] = v;
                i += 1u32;
            }
        }

        #[inline(never)]
        fn copy_buf() {
            let mut i: u32 = 0u32;
            while i < 35u32 {
                BUF_DST[i] = BUF_SRC[i];
                i += 1u32;
            }
        }

        pub fn main() {
            let mut i: u32 = 0u32;
            while i < 35u32 {
                BUF_ZERO[i] = 0xAAu8;
                BUF_SRC[i] = (i +% 1u32) as u8;
                i += 1u32;
            }
            zero_buf();
            fill_small(0x5Au8);
            copy_buf();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #535");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #535");
    let asm = &out.asm_listing;
    let body = |name: &str| -> String {
        let start = asm.find(&format!("// fn {name}")).expect(name);
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        rest[..end].to_string()
    };
    let z = body("zero_buf");
    assert!(
        z.contains("str r0, [r1], #4") && z.contains("subs r3, r3, #1"),
        "#535: expected word-stride MemSet loop in zero_buf:\n{z}"
    );
    let f = body("fill_small");
    assert!(
        f.contains("str r0, [r1, #0]") && f.contains("strb r0, [r1, #9]") && !f.contains("bne "),
        "#535: expected unrolled small MemSet in fill_small:\n{f}"
    );
    let c = body("copy_buf");
    assert!(
        c.contains("ldr r0, [r1], #4") && c.contains("str r0, [r2], #4"),
        "#535: expected word-stride MemCopy loop in copy_buf:\n{c}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    for i in 0..35u32 {
        assert_eq!(vm.read8(0x2001_1B00 + i), 0, "BUF_ZERO[{i}]");
        assert_eq!(vm.read8(0x2001_1BA0 + i), (i + 1) as u8, "BUF_DST[{i}]");
    }
    for i in 0..10u32 {
        assert_eq!(vm.read8(0x2001_1B40 + i), 0x5A, "BUF_FILL[{i}]");
    }
}

/// Issue #533: `#[reentrant(max_depth = N)]` functions allocate hardware SP-relative frames,
/// supporting direct recursion (`fact`, branching `fib`), `recursion_budget_ok()` enforcement,
/// local arrays / address-taken locals (`add rD, sp, #off`), >4 stack-passed arguments, and
/// mutual recursion while keeping static `r9`-pinned Uchiguri frames for non-reentrant functions.
#[test]
fn rp2350_e2e_issue533_reentrant_sp_frames_recursion_and_budget() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT_FACT:   u32 @ 0x20012000;
        static mut OUT_FIB:    u32 @ 0x20012004;
        static mut OUT_CAP:    u32 @ 0x20012008;
        static mut OUT_ARR:    u32 @ 0x2001200C;
        static mut OUT_SUM6:   u32 @ 0x20012010;
        static mut OUT_MUTUAL: u32 @ 0x20012014;
        static mut OUT_LEAF:   u32 @ 0x20012018;
        static mut OUT_PAIR_A: u32 @ 0x2001201C;
        static mut OUT_PAIR_B: u32 @ 0x20012020;
        static mut OUT_SLICE:  u32 @ 0x20012024;

        struct Pair {
            a: u32,
            b: u32,
        }

        #[reentrant(max_depth = 8)]
        fn pair_rec(a: u32, b: u32, n: u32) -> Pair {
            if !recursion_budget_ok() || n == 0u32 {
                return Pair { a: a, b: b };
            }
            let sub = pair_rec(a +% n, b +% (n *% 10u32), n -% 1u32);
            Pair { a: sub.a, b: sub.b }
        }

        #[reentrant(max_depth = 8)]
        fn sum_slice_rec(s: &[u32], idx: u32) -> u32 {
            if !recursion_budget_ok() || idx >= (s.len() as u32) {
                return 0u32;
            }
            s[idx] +% sum_slice_rec(s, idx +% 1u32)
        }

        #[inline(never)]
        fn touch_pair(p: &mut [u32; 4], idx: u32, delta: u32) -> u32 {
            p[idx] = p[idx] +% delta;
            p[idx]
        }

        #[inline(never)]
        fn non_reentrant_leaf(x: u32) -> u32 {
            let mut tmp: [u32; 2] = [x, x +% 3u32];
            tmp[0] +% tmp[1]
        }

        #[reentrant(max_depth = 12)]
        fn fact(n: u32) -> u32 {
            if !recursion_budget_ok() {
                return 0xFFFFu32;
            }
            if n <= 1u32 {
                return 1u32;
            }
            n *% fact(n -% 1u32)
        }

        #[reentrant(max_depth = 12)]
        fn fib(n: u32) -> u32 {
            if !recursion_budget_ok() {
                return 0u32;
            }
            if n <= 1u32 {
                return n;
            }
            let a = fib(n -% 1u32);
            let b = fib(n -% 2u32);
            a +% b
        }

        #[reentrant(max_depth = 4)]
        fn capped_depth(n: u32) -> u32 {
            if !recursion_budget_ok() {
                return 999u32;
            }
            if n == 0u32 {
                return 0u32;
            }
            1u32 +% capped_depth(n -% 1u32)
        }

        #[reentrant(max_depth = 8)]
        fn arr_rec(depth: u32) -> u32 {
            if !recursion_budget_ok() {
                return 0u32;
            }
            let mut local_arr: [u32; 4] = [depth, depth +% 10u32, depth +% 20u32, depth +% 30u32];
            let sub = if depth > 0u32 { arr_rec(depth -% 1u32) } else { 0u32 };
            // Verify outer local_arr was untouched by inner recursive frames.
            let v0 = touch_pair(&mut local_arr, 1u32, 5u32);
            let v3 = local_arr[3];
            sub +% v0 +% v3
        }

        #[reentrant(max_depth = 8)]
        fn sum6(depth: u32, a: u32, b: u32, c: u32, d: u32, e: u32) -> u32 {
            if !recursion_budget_ok() {
                return 0u32;
            }
            let here = a +% b +% c +% d +% e;
            if depth == 0u32 {
                return here;
            }
            here +% sum6(depth -% 1u32, a +% 1u32, b +% 2u32, c +% 3u32, d +% 4u32, e +% 5u32)
        }

        #[reentrant(max_depth = 10)]
        fn ping(n: u32) -> u32 {
            if !recursion_budget_ok() {
                return 0u32;
            }
            if n == 0u32 {
                return 1u32;
            }
            n +% pong(n -% 1u32)
        }

        #[reentrant]
        fn pong(n: u32) -> u32 {
            if n == 0u32 {
                return 2u32;
            }
            (n *% 2u32) +% ping(n -% 1u32)
        }

        pub fn main() {
            OUT_FACT = fact(6u32);
            OUT_FIB = fib(10u32);
            OUT_CAP = capped_depth(10u32);
            OUT_ARR = arr_rec(4u32);
            OUT_SUM6 = sum6(3u32, 1u32, 2u32, 3u32, 4u32, 5u32);
            OUT_MUTUAL = ping(5u32);
            OUT_LEAF = non_reentrant_leaf(20u32);
            let pr = pair_rec(1u32, 2u32, 4u32);
            OUT_PAIR_A = pr.a;
            OUT_PAIR_B = pr.b;
            let data: [u32; 4] = [10u32, 20u32, 30u32, 40u32];
            OUT_SLICE = sum_slice_rec(&data[0..4], 0u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #533");
    for (mode, opts) in [
        ("release", CompileOptions::release()),
        ("debug", CompileOptions::debug()),
    ] {
        let out =
            compile_arm(&prog, opts).unwrap_or_else(|e| panic!("compile_arm #533 {mode}: {e}"));
        let asm = &out.asm_listing;
        let body = |name: &str| -> String {
            let start = asm.find(&format!("// fn {name}")).expect(name);
            let rest = &asm[start + 1..];
            let end = rest.find("// fn ").unwrap_or(rest.len());
            rest[..end].to_string()
        };

        // Reentrant functions with local stack slots must use SP-relative frames and [r9_vals: 0..0].
        let arr_asm = body("arr_rec");
        assert!(
            arr_asm.contains("[r9_vals: 0..0]")
                && arr_asm.contains("sub sp, sp, #")
                && arr_asm.contains("add sp, sp, #")
                && (arr_asm.contains("[sp, #") || arr_asm.contains(", sp, #")),
            "#533 ({mode}): expected SP frame in arr_rec:\n{arr_asm}"
        );
        let sum6_asm = body("sum6");
        assert!(
            sum6_asm.contains("[r9_vals: 0..0]")
                && sum6_asm.contains("sub sp, sp, #")
                && sum6_asm.contains("add sp, sp, #")
                && sum6_asm.contains("[sp, #"),
            "#533 ({mode}): expected SP frame + stack-arg reads in sum6:\n{sum6_asm}"
        );
        // Non-reentrant leaf must still use static r9-relative Uchiguri frame (no sub sp / add sp).
        let leaf_asm = body("non_reentrant_leaf");
        assert!(
            !leaf_asm.contains("sub sp, sp,") && !leaf_asm.contains("add sp, sp,"),
            "#533 ({mode}): non_reentrant_leaf should keep static r9 Uchiguri frame:\n{leaf_asm}"
        );

        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        let stop = vm.run(500_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "{mode}: got {stop:?}"
        );

        // fact(6) = 720
        assert_eq!(vm.read32(0x2001_2000), 720, "{mode}: OUT_FACT");
        // fib(10) = 55
        assert_eq!(vm.read32(0x2001_2004), 55, "{mode}: OUT_FIB");
        // capped_depth(10) with max_depth=4: depths 0..3 enter (+1 each = 4), depth 4 returns 999 => 1003
        assert_eq!(vm.read32(0x2001_2008), 1003, "{mode}: OUT_CAP");
        // arr_rec(d): for d in 0..=4, contributes (d + 10 + 5) + (d + 30) = 2*d + 45
        // sum_{d=0..=4} (2*d + 45) = 45 + 47 + 49 + 51 + 53 = 245
        assert_eq!(vm.read32(0x2001_200C), 245, "{mode}: OUT_ARR");
        // sum6(3, 1, 2, 3, 4, 5):
        // d=3: 1+2+3+4+5 = 15
        // d=2: 2+4+6+8+10 = 30
        // d=1: 3+6+9+12+15 = 45
        // d=0: 4+8+12+16+20 = 60 => total 150
        assert_eq!(vm.read32(0x2001_2010), 150, "{mode}: OUT_SUM6");
        // ping(5) = 5 + pong(4) = 5 + 8 + ping(3) = 13 + 3 + pong(2) = 16 + 4 + ping(1)
        //         = 20 + 1 + pong(0) = 21 + 2 = 23
        assert_eq!(vm.read32(0x2001_2014), 23, "{mode}: OUT_MUTUAL");
        // non_reentrant_leaf(20) = 20 + 23 = 43
        assert_eq!(vm.read32(0x2001_2018), 43, "{mode}: OUT_LEAF");
        // pair_rec(1, 2, 4) = {1 + 4+3+2+1 = 11, 2 + 40+30+20+10 = 102}
        assert_eq!(vm.read32(0x2001_201C), 11, "{mode}: OUT_PAIR_A");
        assert_eq!(vm.read32(0x2001_2020), 102, "{mode}: OUT_PAIR_B");
        // sum_slice_rec(&[10, 20, 30, 40], 0) = 100
        assert_eq!(vm.read32(0x2001_2024), 100, "{mode}: OUT_SLICE");
    }
}

/// Issue #533: verify compile-time rejection of non-reentrant recursion (direct and mutual),
/// proportional `max_stack_bytes` scaling with `max_depth`, and stack-budget overflow detection.
#[test]
fn rp2350_issue533_recursion_diagnostics_and_stack_budget() {
    // 1. Direct non-reentrant recursion must still fail.
    let bad_direct = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        #[inline(never)]
        fn bad(n: u32) -> u32 {
            if n == 0u32 { return 0u32; }
            1u32 +% bad(n -% 1u32)
        }
        pub fn main() { let _ = bad(4u32); }
    "#;
    let prog = aun_front::compile_str(0, bad_direct).expect("front-end");
    let err = compile_arm(&prog, CompileOptions::release()).unwrap_err();
    assert!(
        err.contains("recursive call detected without #[reentrant]"),
        "expected non-reentrant recursion error, got: {err}"
    );

    // 2. Mutual recursion with one non-reentrant participant must fail.
    let bad_mutual = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }
        #[reentrant(max_depth = 4)]
        fn a(n: u32) -> u32 {
            if !recursion_budget_ok() || n == 0u32 { return 0u32; }
            b(n -% 1u32)
        }
        #[inline(never)]
        fn b(n: u32) -> u32 {
            if n == 0u32 { return 1u32; }
            a(n -% 1u32)
        }
        pub fn main() { let _ = a(4u32); }
    "#;
    let prog = aun_front::compile_str(0, bad_mutual).expect("front-end");
    let err = compile_arm(&prog, CompileOptions::release()).unwrap_err();
    assert!(
        err.contains("recursive call detected without #[reentrant]"),
        "expected mutual non-reentrant recursion error, got: {err}"
    );

    // 3. Stack budget scales with `max_depth` and overflows cleanly when budget is exceeded.
    let mk_sized = |depth: u32| {
        format!(
            r#"
        target pico2 : arm(cortex_m33) {{
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }}
        #[reentrant(max_depth = {depth})]
        fn deep(n: u32) -> u32 {{
            if !recursion_budget_ok() {{ return 0u32; }}
            let mut buf: [u32; 16] = [0u32; 16];
            buf[0] = n;
            if n == 0u32 {{ return buf[0]; }}
            buf[0] +% deep(n -% 1u32)
        }}
        pub fn main() {{ let _ = deep(2u32); }}
    "#
        )
    };
    let out4 = compile_arm(
        &aun_front::compile_str(0, &mk_sized(4)).expect("front-end d=4"),
        CompileOptions::release(),
    )
    .expect("d=4 should fit in 4 KiB MSP");
    let out8 = compile_arm(
        &aun_front::compile_str(0, &mk_sized(8)).expect("front-end d=8"),
        CompileOptions::release(),
    )
    .expect("d=8 should fit in 4 KiB MSP");
    assert!(
        out8.max_stack_bytes > out4.max_stack_bytes + 4 * 64,
        "expected max_stack_bytes to scale with max_depth: d=4 -> {}, d=8 -> {}",
        out4.max_stack_bytes,
        out8.max_stack_bytes
    );
    let err_ovf = compile_arm(
        &aun_front::compile_str(0, &mk_sized(60)).expect("front-end d=60"),
        CompileOptions::release(),
    )
    .unwrap_err();
    assert!(
        err_ovf.contains("ARM hardware stack overflow"),
        "expected stack overflow error for max_depth=60, got: {err_ovf}"
    );
}

#[test]
fn rp2350_e2e_issue610_deferred_index_addr_load_store_preserves_base_and_index() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut GUARD_LO: [u8; 16] @ 0x2005E990;
        static mut V_PEND_OFF: [bool; 16] @ 0x2005E9AC;
        static mut V_ACTIVE: [bool; 16] @ 0x2005E9BC;
        static mut V_KEY_HELD: [bool; 16] @ 0x2005E9CC;
        static mut GUARD_HI: [u8; 16] @ 0x2005E9DC;
        static mut V_VOL_EG_MASK: [u8; 16] @ 0x20060200;
        static mut V_IS_NOISE: [bool; 16] @ 0x20060210;
        static mut V_S_FLAGS: [u8; 16] @ 0x20060220;
        static mut RESULT: u32 @ 0x20040100;

        #[inline(never)]
        fn trigger_key_off(v: u8 in 0..=15) {
            let was_held: bool = V_KEY_HELD[v];
            V_KEY_HELD[v] = false;
            if V_ACTIVE[v] {
                if V_VOL_EG_MASK[v] == 0u8 && (V_IS_NOISE[v] || (V_S_FLAGS[v] & 1u8) != 0u8) {
                    V_ACTIVE[v] = false;
                } else if was_held {
                    V_PEND_OFF[v] = true;
                }
            }
        }

        pub fn main() {
            for i in 0u8..16u8 {
                GUARD_LO[i] = 0x5Au8;
                GUARD_HI[i] = 0xA5u8;
                V_VOL_EG_MASK[i] = 1u8;
                V_IS_NOISE[i] = false;
                V_S_FLAGS[i] = 0u8;
            }
            // Pass 1: initial V_KEY_HELD = true, V_ACTIVE = true -> clears V_KEY_HELD and sets V_PEND_OFF.
            for v in 0u8..16u8 {
                V_ACTIVE[v] = true;
                V_KEY_HELD[v] = true;
                V_PEND_OFF[v] = false;
                trigger_key_off(v);
                if V_KEY_HELD[v] || !V_PEND_OFF[v] || !V_ACTIVE[v] {
                    RESULT = 100u32 +% (v as u32);
                    return;
                }
            }
            // Pass 2: initial V_KEY_HELD = false, V_ACTIVE = true -> keeps V_KEY_HELD false, V_PEND_OFF false.
            for v in 0u8..16u8 {
                V_ACTIVE[v] = true;
                V_KEY_HELD[v] = false;
                V_PEND_OFF[v] = false;
                trigger_key_off(v);
                if V_KEY_HELD[v] || V_PEND_OFF[v] || !V_ACTIVE[v] {
                    RESULT = 200u32 +% (v as u32);
                    return;
                }
            }
            for i in 0u8..16u8 {
                if GUARD_LO[i] != 0x5Au8 || GUARD_HI[i] != 0xA5u8 {
                    RESULT = 300u32 +% (i as u32);
                    return;
                }
            }
            RESULT = 0x1234_5678u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #610");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #610");
    let asm = &out.asm_listing;
    // Audit every function in the listing for undefined `[r9, #off]` scratch loads.
    for chunk in asm.split("// fn ").skip(1) {
        let hdr = chunk.lines().next().unwrap_or("");
        let Some(rest) = hdr.split("[r9_vals: ").nth(1) else {
            continue;
        };
        let Some(inner) = rest.strip_suffix(']') else {
            continue;
        };
        let Some((lo_s, hi_s)) = inner.split_once("..") else {
            continue;
        };
        let (lo, hi): (u32, u32) = (lo_s.parse().unwrap(), hi_s.parse().unwrap());
        let mut loads = std::collections::HashSet::new();
        let mut stores = std::collections::HashSet::new();
        for l in chunk.lines() {
            let t = l.trim();
            if let Some(after) = t.split("[r9, #").nth(1)
                && let Some(off_s) = after.strip_suffix(']')
                && let Ok(off) = off_s.parse::<u32>()
                && off >= lo
                && off < hi
            {
                if t.starts_with("ldr") {
                    loads.insert(off);
                } else if t.starts_with("str") {
                    stores.insert(off);
                }
            }
        }
        let undef: Vec<u32> = loads.difference(&stores).copied().collect();
        assert!(
            undef.is_empty(),
            "issue #610: undefined [r9, #off] load(s) {undef:?} in {hdr}:\n{chunk}"
        );
    }

    for poison in [0x00u8, 0xA5u8] {
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        for off in 0..0x1000u32 {
            vm.write8(0x2008_0000 + off, poison);
        }
        let stop = vm.run(200_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "issue #610 (poison=0x{poison:02X}): unexpected stop {stop:?}"
        );
        assert_eq!(
            vm.read32(0x2004_0100),
            0x1234_5678,
            "issue #610 (poison=0x{poison:02X}): check failed with code {}",
            vm.read32(0x2004_0100)
        );
    }
}

#[test]
fn rp2350_e2e_issue611_ldrsh_sub_offset_tap0() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut PCM_BYTES: [u8; 32] @ 0x20040200;
        static mut OUT: [i32; 8] @ 0x20040100;

        #[inline(always)]
        fn read_s16_le(off: u32) -> i32 {
            let lo: u16 = PCM_BYTES[off] as u16;
            let hi: u16 = PCM_BYTES[off +% 1u32] as u16;
            (((lo | (hi << 8u16)) as i16) as i32)
        }

        #[inline(never)]
        fn read_four_taps(idx: u32, len: u32) -> i32 {
            let mut s0: i32 = 0i32;
            let mut s1: i32 = 0i32;
            let mut s2: i32 = 0i32;
            let mut s3: i32 = 0i32;
            if idx >= 1u32 && (idx +% 2u32) < len {
                let b: u32 = idx << 1u32;
                s0 = read_s16_le(b -% 2u32);
                s1 = read_s16_le(b);
                s2 = read_s16_le(b +% 2u32);
                s3 = read_s16_le(b +% 4u32);
            } else {
                let b: u32 = idx << 1u32;
                s0 = read_s16_le(b);
                s1 = s0;
                s2 = s0;
                s3 = s0;
            }
            s0 +% s1 *% 2i32 +% s2 *% 3i32 +% s3 *% 4i32
        }

        pub fn main() {
            // Write 8 signed 16-bit samples in little-endian: [-1000, -1, 0, 1234, -32767, 32767, 500, -250]
            let vals: [i16; 8] = [-1000i16, -1i16, 0i16, 1234i16, -32767i16, 32767i16, 500i16, -250i16];
            for i in 0u32..8u32 {
                let u: u16 = vals[i] as u16;
                PCM_BYTES[i << 1u32] = u as u8;
                PCM_BYTES[(i << 1u32) +% 1u32] = (u >> 8u16) as u8;
            }
            OUT[0] = read_four_taps(2u32, 8u32); // [-1, 0, 1234, -32767]
            OUT[1] = read_four_taps(3u32, 8u32); // [0, 1234, -32767, 32767]
            OUT[2] = read_four_taps(0u32, 8u32); // boundary fallback: [-1000]*4
            OUT[3] = read_four_taps(6u32, 8u32); // boundary fallback: [500]*4
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #611");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #611");
    let asm = &out.asm_listing;
    let start = asm.find("// fn read_four_taps").expect("read_four_taps");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];
    let ldrsh_cnt = body.matches("ldrsh ").count();
    assert!(
        ldrsh_cnt >= 4 && !body.contains("ldrb "),
        "issue #611: expected >=4 ldrsh and 0 ldrb in read_four_taps (got {ldrsh_cnt} ldrsh):\n{body}"
    );
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2004_0100) as i32, -1 + 1234 * 3 + (-32767) * 4);
    assert_eq!(
        vm.read32(0x2004_0104) as i32,
        1234 * 2 + (-32767) * 3 + 32767 * 4
    );
    assert_eq!(vm.read32(0x2004_0108) as i32, -1000 * 10);
    assert_eq!(vm.read32(0x2004_010C) as i32, 500 * 10);
}

#[test]
fn rp2350_e2e_issue612_fm_phase_carry_adds_adc_shifted() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut MOD_BUF: [i16; 8] @ 0x20040200;
        static mut OUT_LO: [u32; 8] @ 0x20040100;
        static mut OUT_HI: [i32; 8] @ 0x20040140;

        #[inline(never)]
        fn fm_phase_step(ph_hi: i32, ph_lo: u32, base: i32, idx: u32) -> i32 {
            let m: i32 = MOD_BUF[idx] as i32;
            let m_lo: u32 = (m as u32) << 29u32;
            let eff_lo: u32 = ph_lo +% m_lo;
            OUT_LO[idx] = eff_lo;
            let carry: i32 = if eff_lo < m_lo { 1i32 } else { 0i32 };
            let eff_hi: i32 = ((ph_hi -% base) +% (m >> 3i32)) +% carry;
            let clamped: i32 = if eff_hi < 0i32 { eff_hi +% 64i32 } else { eff_hi };
            OUT_HI[idx] = clamped;
            clamped
        }

        pub fn main() {
            // Test positive/negative modulation, wrap and no-wrap across low 32 bits.
            MOD_BUF[0] = 0i16;
            MOD_BUF[1] = 1i16;      // m_lo = 0x2000_0000, m >> 3 = 0
            MOD_BUF[2] = -1i16;     // m_lo = 0xE000_0000, m >> 3 = -1
            MOD_BUF[3] = 7i16;      // m_lo = 0xE000_0000, m >> 3 = 0
            MOD_BUF[4] = -8i16;     // m_lo = 0x0000_0000, m >> 3 = -1
            MOD_BUF[5] = 32767i16;  // max positive i16
            MOD_BUF[6] = -32767i16; // near-min negative i16

            let _ = fm_phase_step(10i32, 0x1000_0000u32, 2i32, 0u32);
            let _ = fm_phase_step(10i32, 0xF000_0000u32, 2i32, 1u32); // wraps! carry=1
            let _ = fm_phase_step(10i32, 0x1000_0000u32, 2i32, 2u32); // no wrap, m>>3=-1
            let _ = fm_phase_step(10i32, 0x3000_0000u32, 2i32, 2u32); // wraps! carry=1, m>>3=-1
            let _ = fm_phase_step(10i32, 0x4000_0000u32, 2i32, 3u32); // wraps! carry=1
            let _ = fm_phase_step(10i32, 0xFFFF_FFFFu32, 2i32, 4u32); // m_lo=0, no wrap
            let _ = fm_phase_step(10i32, 0xFFFF_FFFFu32, 2i32, 5u32); // wraps!
            let _ = fm_phase_step(1000i32, 0x1000_0000u32, 2i32, 6u32); // negative eff_hi
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #612");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #612");
    let asm = &out.asm_listing;
    let start = asm.find("// fn fm_phase_step").expect("fm_phase_step");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];
    assert!(
        body.contains("adds ") && body.contains("adc ") && !body.contains("ite "),
        "issue #612: expected adds + adc without ite in fm_phase_step:\n{body}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let cases: [(i32, u32, i32, i16, usize); 7] = [
        (10, 0x1000_0000, 2, 0, 0),
        (10, 0xF000_0000, 2, 1, 1),
        (10, 0x3000_0000, 2, -1, 2), // overwritten by second call with idx=2
        (10, 0x4000_0000, 2, 7, 3),
        (10, 0xFFFF_FFFF, 2, -8, 4),
        (10, 0xFFFF_FFFF, 2, 32767, 5),
        (1000, 0x1000_0000, 2, -32767, 6),
    ];
    for (ph_hi, ph_lo, base, m, idx) in cases {
        let m32 = i32::from(m);
        let m_lo = (m32 as u32) << 29;
        let (eff_lo, carry) = ph_lo.overflowing_add(m_lo);
        let eff_hi = (ph_hi - base) + (m32 >> 3) + i32::from(carry);
        let exp_hi = if eff_hi < 0 { eff_hi + 64 } else { eff_hi };
        assert_eq!(
            vm.read32(0x2004_0100 + (idx as u32) * 4),
            eff_lo,
            "idx {idx} eff_lo mismatch"
        );
        assert_eq!(
            vm.read32(0x2004_0140 + (idx as u32) * 4) as i32,
            exp_hi,
            "idx {idx} eff_hi mismatch"
        );
    }
}

#[test]
fn rp2350_e2e_issue613_svf_retains_operands_across_smull_smlal() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type Q28 = fixed<i32, 28>;

        static mut IN_BUF: [i16; 16] @ 0x20040200;
        static mut OUT_HP: [i32; 16] @ 0x20040300;
        static mut OUT_STATE: [i32; 2] @ 0x20040400;

        #[inline(always)]
        fn mac_shr28_i32(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
            let mut res: i32 = 0i32;
            unsafe {
                asm!(
                    "smull r12, r0, r0, r1\nsmlal r12, r0, r2, r3\nlsr r12, r12, #28\nlsl r0, r0, #4\norr r0, r0, r12",
                    in("r0") a1,
                    in("r1") b1,
                    in("r2") a2,
                    in("r3") b2,
                    out("r0") res,
                    clobbers(r0, r1, r2, r3, r12)
                );
            }
            res
        }

        #[inline(always)]
        fn mul_shr28_i32(a: i32, b: i32) -> i32 {
            (Q28::from_raw(a) * Q28::from_raw(b)).raw()
        }

        #[inline(never)]
        fn run_svf_hp(a1: i32, a2: i32, a3: i32, k: i32, n: u32) {
            let mut ic1: i32 = OUT_STATE[0];
            let mut ic2: i32 = OUT_STATE[1];
            for i in 0u32..n {
                let x: i32 = (IN_BUF[i] as i32) << 8i32;
                let v3: i32 = x -% ic2;
                let v1: i32 = mac_shr28_i32(a1, ic1, a2, v3);
                let v2: i32 = ic2 +% mac_shr28_i32(a2, ic1, a3, v3);
                ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                let kv: i32 = mul_shr28_i32(k, v1);
                OUT_HP[i] = (x -% kv -% v2) >> 8i32;
            }
            OUT_STATE[0] = ic1;
            OUT_STATE[1] = ic2;
        }

        pub fn main() {
            IN_BUF[0] = 16000i16;
            IN_BUF[1] = 8000i16;
            IN_BUF[2] = -12000i16;
            IN_BUF[3] = 24000i16;
            IN_BUF[4] = -32000i16;
            IN_BUF[5] = 4000i16;
            IN_BUF[6] = -6000i16;
            IN_BUF[7] = 18000i16;
            IN_BUF[8] = -2000i16;
            IN_BUF[9] = 30000i16;
            IN_BUF[10] = -15000i16;
            IN_BUF[11] = 1000i16;
            IN_BUF[12] = -28000i16;
            IN_BUF[13] = 12000i16;
            IN_BUF[14] = 500i16;
            IN_BUF[15] = -9000i16;
            OUT_STATE[0] = 12345i32;
            OUT_STATE[1] = -54321i32;
            run_svf_hp(214748364i32, 42949673i32, 10737418i32, 134217728i32, 8u32);
            run_svf_hp(214748364i32, 42949673i32, 10737418i32, 134217728i32, 16u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #613");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #613");
    let asm = &out.asm_listing;
    let start = asm.find("// fn run_svf_hp").expect("run_svf_hp");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];
    let first_smull = body.find("smull ").expect("first smull");
    let second_smull = body[first_smull + 6..]
        .find("smull ")
        .map(|o| first_smull + 6 + o)
        .expect("second smull");
    let between = &body[first_smull..second_smull];
    // At most 1 fresh coefficient load (`a3`); shared `a2`, `ic1`, and `v3` must stay in regs
    // (a separate store of the first MAC result `v1` is allowed).
    let between_frame_loads = between
        .lines()
        .filter(|l| l.trim_start().starts_with("ldr ") && l.contains("[r9,"))
        .count();
    assert!(
        between_frame_loads <= 1,
        "issue #613: unexpected frame reloads between adjacent smull/smlal pairs:\n{body}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let samples: [i16; 16] = [
        16000, 8000, -12000, 24000, -32000, 4000, -6000, 18000, -2000, 30000, -15000, 1000, -28000,
        12000, 500, -9000,
    ];
    let (a1, a2, a3, k): (i64, i64, i64, i64) = (214_748_364, 42_949_673, 10_737_418, 134_217_728);
    let mut ic1: i32 = 12345;
    let mut ic2: i32 = -54321;
    let mut exp_hp = [0i32; 16];
    for block_len in [8usize, 16usize] {
        for (idx, &s) in samples.iter().enumerate().take(block_len) {
            let x = i32::from(s) << 8;
            let v3 = x.wrapping_sub(ic2);
            let v1 = ((a1 * i64::from(ic1) + a2 * i64::from(v3)) >> 28) as i32;
            let v2_inc = ((a2 * i64::from(ic1) + a3 * i64::from(v3)) >> 28) as i32;
            let v2 = ic2.wrapping_add(v2_inc);
            ic1 = v1
                .wrapping_mul(2)
                .wrapping_sub(ic1)
                .clamp(-1_073_741_824, 1_073_741_823);
            ic2 = v2
                .wrapping_mul(2)
                .wrapping_sub(ic2)
                .clamp(-1_073_741_824, 1_073_741_823);
            let kv = ((k * i64::from(v1)) >> 28) as i32;
            exp_hp[idx] = x.wrapping_sub(kv).wrapping_sub(v2) >> 8;
        }
    }
    for (idx, &exp) in exp_hp.iter().enumerate() {
        assert_eq!(
            vm.read32(0x2004_0300 + (idx as u32) * 4) as i32,
            exp,
            "sample {idx} hp mismatch"
        );
    }
    assert_eq!(vm.read32(0x2004_0400) as i32, ic1, "final ic1 mismatch");
    assert_eq!(vm.read32(0x2004_0404) as i32, ic2, "final ic2 mismatch");
}

#[test]
fn rp2350_e2e_issue614_const_unsigned_fixed_div_udiv() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type UQ20 = fixed<u32, 20>;
        type UQ4 = fixed<u32, 4>;

        static mut INPUTS: [u32; 14] @ 0x20040100;
        static mut OUT_FAST: [u32; 14] @ 0x20040200;
        static mut OUT_HELPER: [u32; 14] @ 0x20040280;
        static mut OUT_MISC: [u32; 8] @ 0x20040300;

        #[inline(never)]
        fn div_q20_const48000(n: u32) -> u32 {
            (UQ20::from_raw(n) / UQ20::from_raw(48000u32)).raw()
        }

        #[inline(never)]
        fn div_q20_dynamic(n: u32, d: u32) -> u32 {
            (UQ20::from_raw(n) / UQ20::from_raw(d)).raw()
        }

        #[inline(never)]
        fn div_q20_large_odd_const(n: u32) -> u32 {
            // (100001 - 1) << 20 > u32::MAX: must fall back to __aun_div_fixed_u32.
            (UQ20::from_raw(n) / UQ20::from_raw(100001u32)).raw()
        }

        #[inline(never)]
        fn div_q4_const48(n: u32) -> u32 {
            // tz=4, k=0, m=3 -> single udiv
            (UQ4::from_raw(n) / UQ4::from_raw(48u32)).raw()
        }

        #[inline(never)]
        fn div_q20_const128(n: u32) -> u32 {
            // tz=7, k=13, m=1 -> single lsl #13
            (UQ20::from_raw(n) / UQ20::from_raw(128u32)).raw()
        }

        pub fn main() {
            INPUTS[0] = 0u32;
            INPUTS[1] = 1u32;
            INPUTS[2] = 374u32;
            INPUTS[3] = 375u32;
            INPUTS[4] = 376u32;
            INPUTS[5] = 749u32;
            INPUTS[6] = 750u32;
            INPUTS[7] = 751u32;
            INPUTS[8] = 47999u32;
            INPUTS[9] = 48000u32;
            INPUTS[10] = 48001u32;
            INPUTS[11] = 96000u32;
            INPUTS[12] = 0xFFFF_FFFEu32;
            INPUTS[13] = 0xFFFF_FFFFu32;

            for i in 0u32..14u32 {
                let x: u32 = INPUTS[i];
                OUT_FAST[i] = div_q20_const48000(x);
                OUT_HELPER[i] = div_q20_dynamic(x, 48000u32);
            }
            OUT_MISC[0] = div_q20_large_odd_const(0u32);
            OUT_MISC[1] = div_q20_large_odd_const(100000u32);
            OUT_MISC[2] = div_q20_large_odd_const(100001u32);
            OUT_MISC[3] = div_q20_large_odd_const(0xFFFF_FFFFu32);
            OUT_MISC[4] = div_q4_const48(0xFFFF_FFFFu32);
            OUT_MISC[5] = div_q4_const48(1234567u32);
            OUT_MISC[6] = div_q20_const128(12345u32);
            OUT_MISC[7] = div_q20_const128(0xFFFF_FFFFu32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #614");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #614");
    let asm = &out.asm_listing;

    let fn_body = |name: &str| {
        let needle = format!("// fn {name}");
        let start = asm
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        &rest[..end]
    };

    let fast = fn_body("div_q20_const48000");
    assert!(
        fast.matches("udiv ").count() == 2
            && fast.contains("mls ")
            && !fast.contains("__aun_div_fixed_u32"),
        "issue #614: expected 2 udivs + mls and no helper call:\n{fast}"
    );
    let fallback = fn_body("div_q20_large_odd_const");
    assert!(
        fallback.contains("bl __aun_div_fixed_u32"),
        "issue #614: expected fallback to __aun_div_fixed_u32 for large odd divisor:\n{fallback}"
    );
    let k0 = fn_body("div_q4_const48");
    assert!(
        k0.matches("udiv ").count() == 1 && !k0.contains("__aun_div_fixed_u32"),
        "issue #614: expected single udiv for k==0:\n{k0}"
    );
    let m1 = fn_body("div_q20_const128");
    assert!(
        (m1.contains("lsl ") || m1.contains("lsls "))
            && !m1.contains("udiv ")
            && !m1.contains("__aun_div_fixed_u32"),
        "issue #614: expected single lsl for power-of-two divisor:\n{m1}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(500_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let inputs: [u32; 14] = [
        0,
        1,
        374,
        375,
        376,
        749,
        750,
        751,
        47_999,
        48_000,
        48_001,
        96_000,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
    ];
    for (i, &n) in inputs.iter().enumerate() {
        let expected = ((u64::from(n) << 20) / 48_000) as u32;
        let fast_val = vm.read32(0x2004_0200 + (i as u32) * 4);
        let helper_val = vm.read32(0x2004_0280 + (i as u32) * 4);
        assert_eq!(fast_val, expected, "input {n}: fast != expected");
        assert_eq!(fast_val, helper_val, "input {n}: fast != helper");
    }
    assert_eq!(vm.read32(0x2004_0300), 0);
    assert_eq!(
        vm.read32(0x2004_0304),
        ((100_000u64 << 20) / 100_001) as u32
    );
    assert_eq!(
        vm.read32(0x2004_0308),
        ((100_001u64 << 20) / 100_001) as u32
    );
    assert_eq!(
        vm.read32(0x2004_030C),
        ((u64::from(u32::MAX) << 20) / 100_001) as u32
    );
    assert_eq!(vm.read32(0x2004_0310), u32::MAX / 3);
    assert_eq!(vm.read32(0x2004_0314), 1_234_567u32 / 3);
    assert_eq!(vm.read32(0x2004_0318), 12_345u32.wrapping_shl(13));
    assert_eq!(vm.read32(0x2004_031C), u32::MAX.wrapping_shl(13));
}

#[test]
fn rp2350_e2e_issue615_cubic_interp_free_r0_addend() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type Q16 = fixed<i32, 16>;

        static mut PCM: [i16; 16] @ 0x20040100;
        static mut OUT: [i16; 16] @ 0x20040200;

        #[inline(always)]
        fn mul_shr16_i32(a: i32, b: i32) -> i32 {
            (Q16::from_raw(a) * Q16::from_raw(b)).raw()
        }

        #[inline(never)]
        fn osc_cubic_run(cnt: u32, pos_hi_in: u32, pos_lo_in: u32, inc_hi: u32, inc_lo: u32) {
            let mut pos_hi: u32 = pos_hi_in;
            let mut pos_lo: u32 = pos_lo_in;
            for n in 0u32..cnt {
                let t: i32 = (pos_lo >> 17u32) as i32;
                let a: i32 = PCM[pos_hi -% 1u32] as i32;
                let b: i32 = PCM[pos_hi] as i32;
                let c: i32 = PCM[pos_hi +% 1u32] as i32;
                let d: i32 = PCM[pos_hi +% 2u32] as i32;

                let c1: i32 = c -% a;
                let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
                let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
                let u0: i32 = mul_shr16_i32(c3 << 1i32, t);
                let u1: i32 = mul_shr16_i32((u0 +% c2) << 1i32, t);
                let y: i32 = b +% mul_shr16_i32(u1 +% c1, t);
                OUT[n] = y as| i16;

                let lo1: u32 = pos_lo +% inc_lo;
                let carry: u32 = if lo1 < pos_lo { 1u32 } else { 0u32 };
                pos_hi = pos_hi +% inc_hi +% carry;
                pos_lo = lo1;
            }
        }

        pub fn main() {
            // Signed PCM extremes + ramps to stress Catmull-Rom overshoot, clamping, and signs.
            PCM[0] = (-32768i32) as i16;
            PCM[1] = 32767i16;
            PCM[2] = -32767i16;
            PCM[3] = 32767i16;
            PCM[4] = 0i16;
            PCM[5] = (-32768i32) as i16;
            PCM[6] = (-32768i32) as i16;
            PCM[7] = 32767i16;
            PCM[8] = 32767i16;
            PCM[9] = 16384i16;
            PCM[10] = -16384i16;
            PCM[11] = 12345i16;
            PCM[12] = -23456i16;
            PCM[13] = 0i16;
            PCM[14] = 32767i16;
            PCM[15] = (-32768i32) as i16;

            // Step by 0.25 sample (inc_lo = 0x4000_0000) across 12 outputs, plus 32767/32768 edge.
            osc_cubic_run(12u32, 1u32, 0u32, 0u32, 0x4000_0000u32);
            // Also test fractional position 32767/32768 (pos_lo = 0xFFFE_0000) stepping by 1 sample.
            let mut n: u32 = 12u32;
            let mut ph: u32 = 5u32;
            while n < 16u32 {
                let t: i32 = (0xFFFE_0000u32 >> 17u32) as i32;
                let a: i32 = PCM[ph -% 1u32] as i32;
                let b: i32 = PCM[ph] as i32;
                let c: i32 = PCM[ph +% 1u32] as i32;
                let d: i32 = PCM[ph +% 2u32] as i32;
                let c1: i32 = c -% a;
                let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
                let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
                let u0: i32 = mul_shr16_i32(c3 << 1i32, t);
                let u1: i32 = mul_shr16_i32((u0 +% c2) << 1i32, t);
                OUT[n] = (b +% mul_shr16_i32(u1 +% c1, t)) as| i16;
                ph = ph +% 2u32;
                n = n +% 1u32;
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #615");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #615");
    let asm = &out.asm_listing;
    let start = asm.find("// fn osc_cubic_run").expect("osc_cubic_run");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];
    // Verify the cubic interpolation block has zero [r9, ...] spills between first ldrsh and strh.
    let first_ldrsh = body.find("ldrsh ").expect("ldrsh");
    let strh = body[first_ldrsh..]
        .find("strh ")
        .map(|o| first_ldrsh + o)
        .expect("strh");
    let interp_body = &body[first_ldrsh..strh];
    assert!(
        !interp_body.contains("[r9,"),
        "issue #615: unexpected [r9, ...] spill inside cubic interpolation body:\n{body}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let pcm: [i16; 16] = [
        -32768, 32767, -32767, 32767, 0, -32768, -32768, 32767, 32767, 16384, -16384, 12345,
        -23456, 0, 32767, -32768,
    ];
    let cubic = |ph: usize, pos_lo: u32| -> i16 {
        let t = (pos_lo >> 17) as i32;
        let a = i32::from(pcm[ph - 1]);
        let b = i32::from(pcm[ph]);
        let c = i32::from(pcm[ph + 1]);
        let d = i32::from(pcm[ph + 2]);
        let c1 = c.wrapping_sub(a);
        let c2 = a
            .wrapping_mul(2)
            .wrapping_sub(b.wrapping_mul(5))
            .wrapping_add(c.wrapping_mul(4))
            .wrapping_sub(d);
        let c3 = d
            .wrapping_sub(a)
            .wrapping_add(b.wrapping_sub(c).wrapping_mul(3));
        let u0 = ((i64::from(c3 << 1) * i64::from(t)) >> 16) as i32;
        let u1 = ((i64::from(u0.wrapping_add(c2) << 1) * i64::from(t)) >> 16) as i32;
        let y = b.wrapping_add(((i64::from(u1.wrapping_add(c1)) * i64::from(t)) >> 16) as i32);
        y.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    };

    let mut pos_hi = 1usize;
    let mut pos_lo = 0u32;
    for i in 0..12usize {
        let exp = cubic(pos_hi, pos_lo);
        let got = vm.read16(0x2004_0200 + (i as u32) * 2) as i16;
        assert_eq!(got, exp, "cubic sample {i} mismatch");
        let (lo1, carry) = pos_lo.overflowing_add(0x4000_0000);
        pos_hi += usize::from(carry);
        pos_lo = lo1;
    }
    for (k, i) in (12..16usize).enumerate() {
        let exp = cubic(5 + k * 2, 0xFFFE_0000);
        let got = vm.read16(0x2004_0200 + (i as u32) * 2) as i16;
        assert_eq!(got, exp, "edge cubic sample {i} mismatch");
    }
}

#[test]
fn rp2350_e2e_issue616_svf_shared_base_preserved_across_all_filter_modes() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type Q28 = fixed<i32, 28>;

        // Contiguous 64-byte-strided voice arrays matching TSC SVF layout so the
        // SharedPtrCluster optimizer groups A1/A2/A3 at offsets +0/+64/+128.
        static mut V_IC1:    [i32; 16] @ 0x20040100;
        static mut V_IC2:    [i32; 16] @ 0x20040140;
        static mut V_SVF_K:  [i32; 16] @ 0x20040180;
        static mut V_SVF_A1: [i32; 16] @ 0x200401C0;
        static mut V_SVF_A2: [i32; 16] @ 0x20040200;
        static mut V_SVF_A3: [i32; 16] @ 0x20040240;
        static mut VOICE_OSC: [i16; 8] @ 0x20040300;
        static mut OUT_MODES: [i16; 48] @ 0x20040400;

        #[inline(always)]
        fn mac_shr28_i32(a1: i32, b1: i32, a2: i32, b2: i32) -> i32 {
            let mut res: i32 = 0i32;
            unsafe {
                asm!(
                    "smull r12, r0, r0, r1\nsmlal r12, r0, r2, r3\nlsr r12, r12, #28\nlsl r0, r0, #4\norr r0, r0, r12",
                    in("r0") a1,
                    in("r1") b1,
                    in("r2") a2,
                    in("r3") b2,
                    out("r0") res,
                    clobbers(r0, r1, r2, r3, r12)
                );
            }
            res
        }

        #[inline(always)]
        fn mul_shr28_i32(a: i32, b: i32) -> i32 {
            (Q28::from_raw(a) * Q28::from_raw(b)).raw()
        }

        #[inline(never)]
        fn render_voice_svf(v: u8, fmode: u8, len: u32) {
            let mut ic1: i32 = V_IC1[v as u32];
            let mut ic2: i32 = V_IC2[v as u32];
            let svf_a1: i32 = V_SVF_A1[v as u32];
            let svf_a2: i32 = V_SVF_A2[v as u32];
            let svf_a3: i32 = V_SVF_A3[v as u32];
            if fmode == 1u8 {
                for n in 0u32..len {
                    let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                    let v3: i32 = x -% ic2;
                    let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                    let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                    ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                    ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                    VOICE_OSC[n] = (v2 >> 8i32) as| i16;
                }
            } else if fmode == 2u8 {
                for n in 0u32..len {
                    let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                    let v3: i32 = x -% ic2;
                    let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                    let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                    ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                    ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                    VOICE_OSC[n] = (v1 >> 8i32) as| i16;
                }
            } else {
                let svf_k: i32 = V_SVF_K[v as u32];
                if fmode == 3u8 {
                    for n in 0u32..len {
                        let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                        let v3: i32 = x -% ic2;
                        let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                        let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                        ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                        ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                        let kv: i32 = mul_shr28_i32(svf_k, v1);
                        VOICE_OSC[n] = ((x -% kv -% v2) >> 8i32) as| i16;
                    }
                } else if fmode == 4u8 {
                    for n in 0u32..len {
                        let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                        let v3: i32 = x -% ic2;
                        let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                        let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                        ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                        ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                        let kv: i32 = mul_shr28_i32(svf_k, v1);
                        VOICE_OSC[n] = ((x -% kv) >> 8i32) as| i16;
                    }
                } else {
                    for n in 0u32..len {
                        let x: i32 = (VOICE_OSC[n] as i32) << 8i32;
                        let v3: i32 = x -% ic2;
                        let v1: i32 = mac_shr28_i32(svf_a1, ic1, svf_a2, v3);
                        let v2: i32 = ic2 +% mac_shr28_i32(svf_a2, ic1, svf_a3, v3);
                        ic1 = ((v1 *% 2i32) -% ic1) as| i32 in -1073741824..=1073741823;
                        ic2 = ((v2 *% 2i32) -% ic2) as| i32 in -1073741824..=1073741823;
                        VOICE_OSC[n] = (x >> 8i32) as| i16;
                    }
                }
            }
            V_IC1[v as u32] = ic1;
            V_IC2[v as u32] = ic2;
        }

        fn fill_input() {
            VOICE_OSC[0] = 16000i16;
            VOICE_OSC[1] = -12000i16;
            VOICE_OSC[2] = 24000i16;
            VOICE_OSC[3] = -28000i16;
            VOICE_OSC[4] = 8000i16;
            VOICE_OSC[5] = 4000i16;
            VOICE_OSC[6] = -16000i16;
            VOICE_OSC[7] = 12000i16;
        }

        pub fn main() {
            // Voice 0: zero-initialized coefficients (would fault at 0x80 if base clobbered!).
            V_IC1[0] = 0i32;
            V_IC2[0] = 0i32;
            V_SVF_K[0] = 0i32;
            V_SVF_A1[0] = 0i32;
            V_SVF_A2[0] = 0i32;
            V_SVF_A3[0] = 0i32;
            fill_input();
            render_voice_svf(0u8, 1u8, 8u32);
            for i in 0u32..8u32 {
                OUT_MODES[i] = VOICE_OSC[i];
            }

            // Voices 1..=5: distinct non-address coefficients across all 5 filter modes.
            for m in 1u32..6u32 {
                V_IC1[m] = 10000i32 *% (m as i32);
                V_IC2[m] = -20000i32 *% (m as i32);
                V_SVF_K[m] = 100000000i32 +% (m as i32) *% 11111111i32;
                V_SVF_A1[m] = 190000000i32 +% (m as i32) *% 3333333i32;
                V_SVF_A2[m] = 35000000i32 +% (m as i32) *% 2222222i32;
                V_SVF_A3[m] = 7000000i32 +% (m as i32) *% 1111111i32;
                fill_input();
                render_voice_svf(m as u8, m as u8, 8u32);
                let base: u32 = m *% 8u32;
                for i in 0u32..8u32 {
                    OUT_MODES[base +% i] = VOICE_OSC[i];
                }
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #616");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #616");
    let asm = &out.asm_listing;
    let start = asm
        .find("// fn render_voice_svf")
        .expect("render_voice_svf");
    let rest = &asm[start + 1..];
    let end = rest.find("// fn ").unwrap_or(rest.len());
    let body = &rest[..end];
    // Verify no `ldr rX, [rX, #64]` clobbers the shared base before `[rX, #128]`.
    for pair in body.lines().collect::<Vec<_>>().windows(2) {
        let a = pair[0].trim();
        let b = pair[1].trim();
        if let Some(ra) = a.strip_prefix("ldr ").and_then(|s| s.split(',').next())
            && a.contains(&format!("[{ra}, #64]"))
            && b.contains(&format!("[{ra}, #128]"))
        {
            panic!("issue #616: shared base {ra} clobbered before #128 load:\n{body}");
        }
    }

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(500_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let input: [i16; 8] = [16000, -12000, 24000, -28000, 8000, 4000, -16000, 12000];
    // Voice 0 (all-zero coefficients, mode 1 LP): all outputs and states must be 0.
    for i in 0..8u32 {
        assert_eq!(vm.read16(0x2004_0400 + i * 2) as i16, 0, "v0 sample {i}");
    }
    assert_eq!(vm.read32(0x2004_0100) as i32, 0, "v0 ic1");
    assert_eq!(vm.read32(0x2004_0140) as i32, 0, "v0 ic2");

    // Voices 1..=5: verify bit-exact outputs and final filter states for every mode.
    for m in 1..=5u32 {
        let mut ic1 = 10_000i32 * (m as i32);
        let mut ic2 = -20_000i32 * (m as i32);
        let k = i64::from(100_000_000i32 + (m as i32) * 11_111_111);
        let a1 = i64::from(190_000_000i32 + (m as i32) * 3_333_333);
        let a2 = i64::from(35_000_000i32 + (m as i32) * 2_222_222);
        let a3 = i64::from(7_000_000i32 + (m as i32) * 1_111_111);
        for (i, &s) in input.iter().enumerate() {
            let x = i32::from(s) << 8;
            let v3 = x.wrapping_sub(ic2);
            let v1 = ((a1 * i64::from(ic1) + a2 * i64::from(v3)) >> 28) as i32;
            let v2 = ic2.wrapping_add(((a2 * i64::from(ic1) + a3 * i64::from(v3)) >> 28) as i32);
            ic1 = v1
                .wrapping_mul(2)
                .wrapping_sub(ic1)
                .clamp(-1_073_741_824, 1_073_741_823);
            ic2 = v2
                .wrapping_mul(2)
                .wrapping_sub(ic2)
                .clamp(-1_073_741_824, 1_073_741_823);
            let raw = match m {
                1 => v2 >> 8,
                2 => v1 >> 8,
                3 => {
                    let kv = ((k * i64::from(v1)) >> 28) as i32;
                    x.wrapping_sub(kv).wrapping_sub(v2) >> 8
                }
                4 => {
                    let kv = ((k * i64::from(v1)) >> 28) as i32;
                    x.wrapping_sub(kv) >> 8
                }
                _ => x >> 8,
            };
            let exp = raw.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            let got = vm.read16(0x2004_0400 + (m * 8 + i as u32) * 2) as i16;
            assert_eq!(got, exp, "mode {m} sample {i} mismatch");
        }
        assert_eq!(
            vm.read32(0x2004_0100 + m * 4) as i32,
            ic1,
            "mode {m} final ic1 mismatch"
        );
        assert_eq!(
            vm.read32(0x2004_0140 + m * 4) as i32,
            ic2,
            "mode {m} final ic2 mismatch"
        );
    }
}

#[test]
fn rp2350_e2e_issue617_saturating_i32_to_i16_lowers_to_ssat() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut INPUTS: [i32; 11] @ 0x20040100;
        static mut OUT_SAT_FN: [i16; 11] @ 0x20040200;
        static mut OUT_SAT_LOOP: [i16; 11] @ 0x20040240;
        static mut OUT_WRAP: [i16; 11] @ 0x20040280;
        static mut OUT_U32_SAT: [u16; 4] @ 0x200402C0;

        #[inline(never)]
        fn sat16_direct(x: i32) -> i16 {
            x as| i16
        }

        #[inline(never)]
        fn wrap16_direct(x: i32) -> i16 {
            x as i16
        }

        #[inline(never)]
        fn sat16_loop(n: u32) {
            for i in 0u32..n {
                OUT_SAT_LOOP[i] = INPUTS[i] as| i16;
            }
        }

        #[inline(never)]
        fn sat_u32_to_u16(x: u32) -> u16 {
            x as| u16
        }

        pub fn main() {
            INPUTS[0] = (-2147483647i32 -% 1i32); // i32::MIN
            INPUTS[1] = -32769i32;
            INPUTS[2] = -32768i32;
            INPUTS[3] = -32767i32;
            INPUTS[4] = -1i32;
            INPUTS[5] = 0i32;
            INPUTS[6] = 1i32;
            INPUTS[7] = 32766i32;
            INPUTS[8] = 32767i32;
            INPUTS[9] = 32768i32;
            INPUTS[10] = 2147483647i32; // i32::MAX

            for i in 0u32..11u32 {
                let x: i32 = INPUTS[i];
                OUT_SAT_FN[i] = sat16_direct(x);
                OUT_WRAP[i] = wrap16_direct(x);
            }
            sat16_loop(11u32);

            // Soundness: unsigned u32 -> u16 must NOT use signed USAT (which would clamp MSB-set to 0).
            OUT_U32_SAT[0] = sat_u32_to_u16(0u32);
            OUT_U32_SAT[1] = sat_u32_to_u16(65535u32);
            OUT_U32_SAT[2] = sat_u32_to_u16(65536u32);
            OUT_U32_SAT[3] = sat_u32_to_u16(0x8000_0000u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #617");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #617");
    let asm = &out.asm_listing;
    let fn_body = |name: &str| {
        let needle = format!("// fn {name}");
        let start = asm
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        &rest[..end]
    };

    let sat_fn = fn_body("sat16_direct");
    assert!(
        sat_fn.contains("ssat ")
            && sat_fn.contains("#16")
            && !sat_fn.contains("cmp ")
            && !sat_fn.contains("0x8000")
            && !sat_fn.contains("0x7FFF"),
        "issue #617: expected direct branchless ssat #16 in sat16_direct:\n{sat_fn}"
    );
    let sat_lp = fn_body("sat16_loop");
    assert!(
        sat_lp.contains("ssat ")
            && sat_lp.contains("#16")
            && !sat_lp.contains("0x8000")
            && !sat_lp.contains("0x7FFF"),
        "issue #617: expected direct ssat #16 in sat16_loop:\n{sat_lp}"
    );
    let wrap_fn = fn_body("wrap16_direct");
    assert!(
        !wrap_fn.contains("ssat "),
        "issue #617: ordinary wrapping cast must not emit ssat:\n{wrap_fn}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let inputs: [i32; 11] = [
        i32::MIN,
        -32769,
        -32768,
        -32767,
        -1,
        0,
        1,
        32766,
        32767,
        32768,
        i32::MAX,
    ];
    for (i, &x) in inputs.iter().enumerate() {
        let exp_sat = x.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let exp_wrap = x as i16;
        assert_eq!(
            vm.read16(0x2004_0200 + (i as u32) * 2) as i16,
            exp_sat,
            "sat16_direct({x}) mismatch"
        );
        assert_eq!(
            vm.read16(0x2004_0240 + (i as u32) * 2) as i16,
            exp_sat,
            "sat16_loop({x}) mismatch"
        );
        assert_eq!(
            vm.read16(0x2004_0280 + (i as u32) * 2) as i16,
            exp_wrap,
            "wrap16_direct({x}) mismatch"
        );
    }
    assert_eq!(vm.read16(0x2004_02C0), 0);
    assert_eq!(vm.read16(0x2004_02C2), 65535);
    assert_eq!(vm.read16(0x2004_02C4), 65535);
    assert_eq!(vm.read16(0x2004_02C6), 65535);
}

#[test]
fn rp2350_e2e_issue618_signed_fixed_const_mul_add_fuses_to_smmla() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type Q15 = fixed<i32, 15>;

        static mut H_IN: [i32; 12] @ 0x20040100;
        static mut INJ_IN: [i32; 12] @ 0x20040140;
        static mut OUT_MLA: [i32; 12] @ 0x20040180;
        static mut OUT_SAT: [i16; 12] @ 0x200401C0;
        static mut OUT_MISC: [i32; 6] @ 0x20040200;

        #[inline(never)]
        fn fdn_mul_add(h: i32, inj: i32) -> i32 {
            (Q15::from_raw(h) * Q15::from_raw(11585i32)).raw() +% inj
        }

        #[inline(never)]
        fn fdn_mul_add_sat(h: i32, inj: i32) -> i16 {
            ((Q15::from_raw(h) * Q15::from_raw(11585i32)).raw() +% inj) as| i16
        }

        #[inline(never)]
        fn unrepresentable_coeff(h: i32, inj: i32) -> i32 {
            // 65536 << 17 overflows signed i32 -> must fall back to smull.
            (Q15::from_raw(h) * Q15::from_raw(65536i32)).raw() +% inj
        }

        #[inline(never)]
        fn wrapping_mul_add(h: i32, inj: i32) -> i32 {
            (h *% 11585i32) +% inj
        }

        #[inline(never)]
        fn live_intermediate(h: i32, inj: i32) -> i32 {
            let m: i32 = (Q15::from_raw(h) * Q15::from_raw(11585i32)).raw();
            OUT_MISC[4] = m;
            m +% inj
        }

        pub fn main() {
            H_IN[0] = 0i32;
            INJ_IN[0] = 0i32;
            H_IN[1] = 1i32;
            INJ_IN[1] = 10i32;
            H_IN[2] = -1i32; // negative product with nonzero discarded bits: -11585 >> 15 == -1
            INJ_IN[2] = 0i32;
            H_IN[3] = -3i32; // -34755 >> 15 == -2
            INJ_IN[3] = 5i32;
            H_IN[4] = -32767i32;
            INJ_IN[4] = -21183i32; // saturation boundary around -32768
            H_IN[5] = 32767i32;
            INJ_IN[5] = 21183i32;  // saturation boundary around +32767
            H_IN[6] = 32768i32;
            INJ_IN[6] = 21183i32;  // just over +32767
            H_IN[7] = -32769i32;
            INJ_IN[7] = -21183i32; // just under -32768
            H_IN[8] = (-2147483647i32 -% 1i32); // i32::MIN
            INJ_IN[8] = (-2147483647i32 -% 1i32); // wraps!
            H_IN[9] = 2147483647i32; // i32::MAX
            INJ_IN[9] = 2147483647i32; // wraps!
            H_IN[10] = (-2147483647i32 -% 1i32);
            INJ_IN[10] = 123456i32;
            H_IN[11] = 2147483647i32;
            INJ_IN[11] = -123456i32;

            for i in 0u32..12u32 {
                let h: i32 = H_IN[i];
                let inj: i32 = INJ_IN[i];
                OUT_MLA[i] = fdn_mul_add(h, inj);
                OUT_SAT[i] = fdn_mul_add_sat(h, inj);
            }
            OUT_MISC[0] = unrepresentable_coeff(-12345i32, 77i32);
            OUT_MISC[1] = unrepresentable_coeff(100000i32, -55i32);
            OUT_MISC[2] = wrapping_mul_add(-12345i32, 77i32);
            OUT_MISC[3] = wrapping_mul_add(200000i32, 100000i32);
            OUT_MISC[5] = live_intermediate(-98765i32, 4321i32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #618");
    let out = compile_arm(&prog, CompileOptions::release()).expect("arm #618");
    let asm = &out.asm_listing;
    let fn_body = |name: &str| {
        let needle = format!("// fn {name}");
        let start = asm
            .find(&needle)
            .unwrap_or_else(|| panic!("missing {name}"));
        let rest = &asm[start + 1..];
        let end = rest.find("// fn ").unwrap_or(rest.len());
        &rest[..end]
    };

    let mla = fn_body("fdn_mul_add");
    assert!(
        mla.contains("smmla ") && !mla.contains("smull "),
        "issue #618: expected smmla without smull in fdn_mul_add:\n{mla}"
    );
    let mla_sat = fn_body("fdn_mul_add_sat");
    assert!(
        mla_sat.contains("smmla ") && mla_sat.contains("ssat ") && !mla_sat.contains("smull "),
        "issue #618: expected smmla + ssat in fdn_mul_add_sat:\n{mla_sat}"
    );
    let unrep = fn_body("unrepresentable_coeff");
    assert!(
        unrep.contains("smull ") && !unrep.contains("smmla "),
        "issue #618: unrepresentable scaled coeff must fall back to smull:\n{unrep}"
    );
    let wrap = fn_body("wrapping_mul_add");
    assert!(
        !wrap.contains("smmla ") && !wrap.contains("smmul "),
        "issue #618: ordinary wrapping multiply must stay distinct from smmla:\n{wrap}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let pairs: [(i32, i32); 12] = [
        (0, 0),
        (1, 10),
        (-1, 0),
        (-3, 5),
        (-32767, -21183),
        (32767, 21183),
        (32768, 21183),
        (-32769, -21183),
        (i32::MIN, i32::MIN),
        (i32::MAX, i32::MAX),
        (i32::MIN, 123456),
        (i32::MAX, -123456),
    ];
    for (i, &(h, inj)) in pairs.iter().enumerate() {
        let exp = (((i64::from(h) * 11585i64) >> 15) as i32).wrapping_add(inj);
        let exp_sat = exp.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        assert_eq!(
            vm.read32(0x2004_0180 + (i as u32) * 4) as i32,
            exp,
            "pair {i} ({h}, {inj}) fdn_mul_add mismatch"
        );
        assert_eq!(
            vm.read16(0x2004_01C0 + (i as u32) * 2) as i16,
            exp_sat,
            "pair {i} ({h}, {inj}) fdn_mul_add_sat mismatch"
        );
    }
    assert_eq!(
        vm.read32(0x2004_0200) as i32,
        (((i64::from(-12345i32) * 65536i64) >> 15) as i32).wrapping_add(77)
    );
    assert_eq!(
        vm.read32(0x2004_0204) as i32,
        (((i64::from(100000i32) * 65536i64) >> 15) as i32).wrapping_add(-55)
    );
    assert_eq!(
        vm.read32(0x2004_0208) as i32,
        (-12345i32).wrapping_mul(11585).wrapping_add(77)
    );
    assert_eq!(
        vm.read32(0x2004_020C) as i32,
        200000i32.wrapping_mul(11585).wrapping_add(100000)
    );
    let m_live = ((i64::from(-98765i32) * 11585i64) >> 15) as i32;
    assert_eq!(vm.read32(0x2004_0210) as i32, m_live);
    assert_eq!(vm.read32(0x2004_0214) as i32, m_live.wrapping_add(4321));
}

#[test]
fn arm_e2e_issue628_fold_asr_into_ssat_in_filter_loop() {
    let src = r#"
        target test : arm(cortex_m33) {
            space Flash : code        @ 0x10000000..0x1003FFFF;
            space Ram   : ram         @ 0x20000000..0x2007FFFF;
            space Frame : state_frame @ 0x20080000..0x200807FF;
            stack Msp                 @ 0x20080800..0x20080FFF;
        }

        static mut BUF: [i16; 8] @ 0x20040000;
        static mut GAIN: i32 @ 0x20040020;

        #[inline(never)]
        fn filter_svf(buf: &mut [i16; 8], g: i32) {
            let mut st: i32 = 0i32;
            for i in 0u32..8u32 {
                let x: i32 = (buf[i] as i32) << 8i32;
                let y: i32 = st +% (((x -% st) *% g) >> 8i32);
                st = y;
                buf[i] = (y >> 8i32) as| i16;
            }
        }

        pub fn main() {
            BUF[0] = -32767i16 -% 1i16;
            BUF[1] = -20000i16;
            BUF[2] = -1i16;
            BUF[3] = 0i16;
            BUF[4] = 1i16;
            BUF[5] = 20000i16;
            BUF[6] = 32767i16;
            BUF[7] = -12345i16;
            GAIN = 512i32;
            filter_svf(&mut BUF, GAIN);
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #628");
    let out = aun_arm::compile_arm(&prog, CompileOptions::release()).expect("arm #628");
    let asm = &out.asm_listing;
    let fn_start = asm.find("filter_svf").expect("filter_svf");
    let body = &asm[fn_start..];
    let fn_end = body[1..].find("// fn ").map_or(body.len(), |i| i + 1);
    let fn_asm = &body[..fn_end];
    assert!(
        fn_asm.contains("ssat ") && fn_asm.contains(", asr #8"),
        "issue #628: expected `asr #8` folded into `ssat`:\n{fn_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let init: [i16; 8] = [-32768, -20000, -1, 0, 1, 20000, 32767, -12345];
    let g = 512i32;
    let mut st = 0i32;
    for (i, &sample) in init.iter().enumerate() {
        let x = i32::from(sample) << 8;
        let y = st.wrapping_add(x.wrapping_sub(st).wrapping_mul(g) >> 8);
        st = y;
        let exp = (y >> 8).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        assert_eq!(
            vm.read16(0x2004_0000 + (i as u32) * 2) as i16,
            exp,
            "sample {i} mismatch"
        );
    }
}

#[test]
fn arm_e2e_issue629_and_630_sdm_5way_no_redundant_store_or_counter_mov() {
    let src = r#"
        target test : arm(cortex_m33) {
            space Flash : code        @ 0x10000000..0x1003FFFF;
            space Ram   : ram         @ 0x20000000..0x2007FFFF;
            space Frame : state_frame @ 0x20080000..0x200807FF;
            stack Msp                 @ 0x20080800..0x20080FFF;
        }

        static mut PCM: [i16; 4] @ 0x20040000;
        static mut PWM: [u16; 100] @ 0x20040040;
        static mut ERR: [i32; 2] @ 0x20040200;

        #[inline(never)]
        fn sdm_5way(pcm: &[i16; 4], dst: &mut [u16; 100], err: &mut [i32; 2]) {
            let mut e1: i32 = err[0u32];
            let mut e2: i32 = err[1u32];
            let mut out_pos: u32 = 0u32;
            for s in 0u32..4u32 {
                let x: i32 = (62i32 << 16i32) +% ((pcm[s] as i32) *% 122i32);
                let mut k: u32 = 0u32;
                while k < 25u32 {
                    let u0: i32 = x +% (e1 << 1i32) -% e2;
                    let q0: i32 = ((u0 +% 32768i32) >> 16i32) as| i32 in 0..=127;
                    dst[out_pos] = q0 as u16;
                    let e0: i32 = u0 -% (q0 << 16i32);

                    let u1: i32 = x +% (e0 << 1i32) -% e1;
                    let q1: i32 = ((u1 +% 32768i32) >> 16i32) as| i32 in 0..=127;
                    dst[out_pos +% 1u32] = q1 as u16;
                    let e1n: i32 = u1 -% (q1 << 16i32);

                    let u2: i32 = x +% (e1n << 1i32) -% e0;
                    let q2: i32 = ((u2 +% 32768i32) >> 16i32) as| i32 in 0..=127;
                    dst[out_pos +% 2u32] = q2 as u16;
                    let e2n: i32 = u2 -% (q2 << 16i32);

                    let u3: i32 = x +% (e2n << 1i32) -% e1n;
                    let q3: i32 = ((u3 +% 32768i32) >> 16i32) as| i32 in 0..=127;
                    dst[out_pos +% 3u32] = q3 as u16;
                    let e3n: i32 = u3 -% (q3 << 16i32);

                    let u4: i32 = x +% (e3n << 1i32) -% e2n;
                    let q4: i32 = ((u4 +% 32768i32) >> 16i32) as| i32 in 0..=127;
                    dst[out_pos +% 4u32] = q4 as u16;
                    e2 = e3n;
                    e1 = u4 -% (q4 << 16i32);

                    out_pos = out_pos +% 5u32;
                    k = k +% 5u32;
                }
            }
            err[0u32] = e1;
            err[1u32] = e2;
        }

        pub fn main() {
            PCM[0] = 0i16;
            PCM[1] = 16000i16;
            PCM[2] = -16000i16;
            PCM[3] = 32767i16;
            ERR[0] = 0i32;
            ERR[1] = 0i32;
            sdm_5way(&PCM, &mut PWM, &mut ERR);
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #629/#630");
    let out = aun_arm::compile_arm(&prog, CompileOptions::release()).expect("arm #629/#630");
    let asm = &out.asm_listing;
    let fn_start = asm.find("sdm_5way").expect("sdm_5way");
    let body = &asm[fn_start..];
    let fn_end = body[1..].find("// fn ").map_or(body.len(), |i| i + 1);
    let fn_asm = &body[..fn_end];
    // Verify no `mov rX, rY` immediately before `strh rX, [...]` (#629) and loop counter `add rK, rK, #5` (#630).
    let lines: Vec<&str> = fn_asm.lines().collect();
    for w in lines.windows(2) {
        let a = w[0].trim();
        let b = w[1].trim();
        if let Some(rest) = a.strip_prefix("mov ")
            && let Some((rd, _)) = rest.split_once(',')
            && b.starts_with(&format!("strh {},", rd.trim()))
        {
            panic!("issue #629: redundant mov before strh survived:\n{a}\n{b}\nfull:\n{fn_asm}");
        }
    }
    assert!(
        fn_asm.lines().any(|l| {
            let t = l.trim();
            if let Some(rest) = t.strip_prefix("add ").or_else(|| t.strip_prefix("adds ")) {
                let p: Vec<&str> = rest.split(',').map(str::trim).collect();
                p.len() == 3 && p[0] == p[1] && p[2] == "#5"
            } else {
                false
            }
        }),
        "issue #630: expected in-place `add rK, rK, #5` in sdm_5way:\n{fn_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let pcm = [0i16, 16000, -16000, 32767];
    let mut e1 = 0i32;
    let mut e2 = 0i32;
    let mut idx = 0u32;
    for &sample in &pcm {
        let x = (62i32 << 16).wrapping_add(i32::from(sample).wrapping_mul(122));
        for _ in 0..25 {
            let u = x.wrapping_add(e1 << 1).wrapping_sub(e2);
            let q = (u.wrapping_add(32768) >> 16).clamp(0, 127);
            assert_eq!(vm.read16(0x2004_0040 + idx * 2), q as u16, "pwm[{idx}]");
            e2 = e1;
            e1 = u.wrapping_sub(q << 16);
            idx += 1;
        }
    }
    assert_eq!(vm.read32(0x2004_0200) as i32, e1);
    assert_eq!(vm.read32(0x2004_0204) as i32, e2);
}

#[test]
fn rp2350_e2e_issue652_render_voice_mix_gain_ramp_no_temp_spills_and_hoists_r14() {
    let src = r#"
        target test : arm(cortex_m33) {
            space Flash : code        @ 0x10000000..0x1003FFFF;
            space Ram   : ram         @ 0x20000000..0x2007FFFF;
            space Frame : state_frame @ 0x20080000..0x200807FF;
            stack Msp                 @ 0x20080800..0x20080FFF;
        }

        static mut BUS_L: [i32; 32] @ 0x20040000;
        static mut BUS_R: [i32; 32] @ 0x20040080;
        static mut BUS_M: [i32; 32] @ 0x20040100;
        static mut BUS_S: [i32; 32] @ 0x20040180;
        static mut VOICE_OSC: [i16; 32] @ 0x20040200;
        static mut PREV_Y: [i16; 32] @ 0x20040240;
        static mut V_PREV_GL: [i32; 2] @ 0x20040280;
        static mut V_PREV_GR: [i32; 2] @ 0x20040288;
        static mut V_PREV_GM: [i32; 2] @ 0x20040290;
        static mut V_PREV_GS: [i32; 2] @ 0x20040298;
        static mut V_TGT_GL: [i32; 2] @ 0x200402A0;
        static mut V_TGT_GR: [i32; 2] @ 0x200402A8;
        static mut V_TGT_GM: [i32; 2] @ 0x200402B0;
        static mut V_TGT_GS: [i32; 2] @ 0x200402B8;

        #[inline(always)]
        fn sat16(x: i32) -> i16 {
            x as| i16
        }

        #[hot]
        #[inline(never)]
        fn render_voice_mix(v: u8 in 0..=1, len: u32, is_mod_voice: bool) {
            let p_gl: i32 in 0..=65536 = V_PREV_GL[v] as! _;
            let p_gr: i32 in 0..=65536 = V_PREV_GR[v] as! _;
            let p_gm: i32 in 0..=65536 = V_PREV_GM[v] as! _;
            let p_gs: i32 in 0..=65536 = V_PREV_GS[v] as! _;
            let d_gl: i32 = V_TGT_GL[v] -% p_gl;
            let d_gr: i32 = V_TGT_GR[v] -% p_gr;
            let d_gm: i32 = V_TGT_GM[v] -% p_gm;
            let d_gs: i32 = V_TGT_GS[v] -% p_gs;

            if (d_gm | d_gl | d_gr | d_gs) == 0i32 {
                if is_mod_voice {
                    for n in 0u32..len {
                        PREV_Y[n] = sat16(((VOICE_OSC[n] as i32) *% p_gm) >> 16i32);
                    }
                } else {
                    for n in 0u32..len {
                        let filt: i32 = VOICE_OSC[n] as i32;
                        let y: i16 = sat16((filt *% p_gm) >> 16i32);
                        BUS_L[n] = BUS_L[n] +% ((filt *% p_gl) >> 16i32);
                        BUS_R[n] = BUS_R[n] +% ((filt *% p_gr) >> 16i32);
                        BUS_M[n] = BUS_M[n] +% (y as i32);
                        BUS_S[n] = BUS_S[n] +% ((filt *% p_gs) >> 16i32);
                    }
                }
            } else {
                for n in 0u32..len {
                    let filt: i32 = VOICE_OSC[n] as i32;
                    let n1: i32 = (n +% 1u32) as i32;
                    let gm_n: i32 in 0..=65536 = (p_gm +% ((d_gm *% n1) >> 5i32)) as! _;
                    let y: i16 = sat16((filt *% gm_n) >> 16i32);
                    if is_mod_voice {
                        PREV_Y[n] = y;
                    } else {
                        let gl_n: i32 in 0..=65536 = (p_gl +% ((d_gl *% n1) >> 5i32)) as! _;
                        let gr_n: i32 in 0..=65536 = (p_gr +% ((d_gr *% n1) >> 5i32)) as! _;
                        let gs_n: i32 in 0..=65536 = (p_gs +% ((d_gs *% n1) >> 5i32)) as! _;
                        BUS_L[n] = BUS_L[n] +% ((filt *% gl_n) >> 16i32);
                        BUS_R[n] = BUS_R[n] +% ((filt *% gr_n) >> 16i32);
                        BUS_M[n] = BUS_M[n] +% (y as i32);
                        BUS_S[n] = BUS_S[n] +% ((filt *% gs_n) >> 16i32);
                    }
                }
            }
        }

        pub fn main() {
            for i in 0u32..8u32 {
                VOICE_OSC[i] = ((i as i32) *% 3000i32 -% 9000i32) as i16;
                BUS_L[i] = 100i32;
                BUS_R[i] = 200i32;
                BUS_M[i] = 300i32;
                BUS_S[i] = 400i32;
            }
            V_PREV_GL[0] = 16384;
            V_PREV_GR[0] = 32768;
            V_PREV_GM[0] = 20000;
            V_PREV_GS[0] = 8192;
            V_TGT_GL[0] = 49152;
            V_TGT_GR[0] = 16384;
            V_TGT_GM[0] = 52000;
            V_TGT_GS[0] = 40960;
            render_voice_mix(0u8, 8u32, false);
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front #652");
    let out = aun_arm::compile_arm(&prog, CompileOptions::release()).expect("arm #652");
    let asm = &out.asm_listing;
    let fn_start = asm.find("render_voice_mix").expect("render_voice_mix");
    let body = &asm[fn_start..];
    let fn_end = body[1..].find("// fn ").map_or(body.len(), |i| i + 1);
    let fn_asm = &body[..fn_end];
    // Locate the non-modulator gain-ramp loop body (second loop with `asr #5` and `smlawb`).
    let ramp_pos = fn_asm
        .rfind("asr #5")
        .expect("expected gain-ramp loop with asr #5");
    let loop_start = fn_asm[..ramp_pos].rfind(":\n").unwrap_or(0);
    let loop_end = fn_asm[ramp_pos..]
        .find("blo ")
        .map_or(fn_asm.len(), |i| ramp_pos + i + 40);
    let loop_asm = &fn_asm[loop_start..loop_end.min(fn_asm.len())];
    assert!(
        !loop_asm.contains("str ")
            || !loop_asm.lines().any(|l| {
                let t = l.trim();
                (t.starts_with("str ") || t.starts_with("strh ") || t.starts_with("strb "))
                    && t.contains("[r9,")
            }),
        "issue #652: gain-ramp loop must not spill temporaries to [r9]:\n{loop_asm}"
    );
    assert_eq!(
        loop_asm.matches("smlawb ").count(),
        3,
        "issue #652: all 3 ramped bus MACs (BUS_L/R/S) must fuse to smlawb:\n{loop_asm}"
    );
    assert!(
        loop_asm.contains("r14"),
        "issue #652: gain-ramp loop must hoist a loop invariant into saved lr (r14):\n{loop_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let bus_l_addr = 0x2004_0000u32;
    let bus_r_addr = 0x2004_0080u32;
    let bus_m_addr = 0x2004_0100u32;
    let bus_s_addr = 0x2004_0180u32;
    let (p_gl, p_gr, p_gm, p_gs) = (16384i32, 32768i32, 20000i32, 8192i32);
    let (d_gl, d_gr, d_gm, d_gs) = (49152 - p_gl, 16384 - p_gr, 52000 - p_gm, 40960 - p_gs);
    for n in 0u32..8u32 {
        let filt = (n as i32) * 3000 - 9000;
        let n1 = (n + 1) as i32;
        let gm_n = p_gm + ((d_gm * n1) >> 5);
        let gl_n = p_gl + ((d_gl * n1) >> 5);
        let gr_n = p_gr + ((d_gr * n1) >> 5);
        let gs_n = p_gs + ((d_gs * n1) >> 5);
        let y = ((filt * gm_n) >> 16).clamp(-32768, 32767) as i16;
        assert_eq!(
            vm.read32(bus_l_addr + n * 4) as i32,
            100 + ((filt * gl_n) >> 16),
            "BUS_L[{n}]"
        );
        assert_eq!(
            vm.read32(bus_r_addr + n * 4) as i32,
            200 + ((filt * gr_n) >> 16),
            "BUS_R[{n}]"
        );
        assert_eq!(
            vm.read32(bus_m_addr + n * 4) as i32,
            300 + i32::from(y),
            "BUS_M[{n}]"
        );
        assert_eq!(
            vm.read32(bus_s_addr + n * 4) as i32,
            400 + ((filt * gs_n) >> 16),
            "BUS_S[{n}]"
        );
    }
}

#[test]
fn issue660_single_use_bus_masks_branch_with_tst() {
    let src = r#"
target r : arm(cortex_m33) {
    space XipFlash : code        @ 0x10000000..0x103FFFFF;
    space SramCode : sram_code   @ 0x20000000..0x2000FFFF;
    space SramData : ram         @ 0x20010000..0x2007FFFF;
    space ScratchX : state_frame @ 0x20080000..0x200807FF;
    stack Msp                    @ 0x20080800..0x20080FFF;
}
volatile static mut FSTAT: u32 @ 0x50200004;
volatile static mut RX: u32 @ 0x50200020;
volatile static mut OUT: u32 @ 0x50200014;
pub fn main() {
 loop {
   while (FSTAT & (1u32 << 8u32)) != 0u32 {}
   let bus = RX;
   if (bus & 0x8000u32) != 0u32 {OUT = bus;}
   if (bus & 0x01000000u32) == 0u32 {OUT = 9u32;}
 }
}
"#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    for mask in [256, 32768, 16777216] {
        assert!(
            out.asm_listing
                .lines()
                .any(|l| l.trim().starts_with("tst ") && l.ends_with(&format!(", #{mask}"))),
            "{}",
            out.asm_listing
        );
    }
}

#[test]
fn issue660_narrow_masks_ignore_high_bits_and_keep_live_results() {
    let src = r#"
        target pico : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp @ 0x20081000..0x20081FFF;
        }
        volatile static mut INPUT: u32 @ 0x20071000;
        volatile static mut OUT: u32 @ 0x20072000;
        pub fn main() {
            let x = INPUT;
            let masked = x & 0xFF00u32;
            if masked != 0u32 { OUT = masked; }
            if ((x as u8) & 128u8) != 0u8 { OUT = 7u32; }
        }
    "#;
    let prog = aun_front::compile_str(0, src).unwrap();
    let out = compile_arm(&prog, CompileOptions::release()).unwrap();
    for (x, expected) in [(0xFFFF5A01, 0x5A00), (0xFFFF5A80, 7)] {
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        vm.write32(0x20071000, x);
        assert!(matches!(vm.run(10000), StopReason::HaltLoop(_)));
        assert_eq!(vm.read32(0x20072000), expected);
    }
}
