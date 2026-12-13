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
