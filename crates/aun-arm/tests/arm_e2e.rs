//! End-to-end Raspberry Pi Pico 2 (RP2350 / ARM Cortex-M33) tests running on `ThumbVm`.

#[path = "support/thumb_vm.rs"]
mod thumb_vm;

use aun_arm::{CompileOptions, compile_arm};
use thumb_vm::{StopReason, ThumbVm};

#[test]
fn rp2350_e2e_xip_and_sram_resident_hot_code_scratch_x_state_frame_and_irq() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;

            interrupt_controller Nvic {
                disable => asm!("cpsid i");
                enable  => asm!("cpsie i");
                source TimerIrq0 @ vector(0x0040);
            }
        }

        struct Big6 { a: u16, b: u16, c: u16 }
        struct OddPair { tag: u8, val: u32 }

        const PAIR: OddPair = OddPair { tag: 0x5Au8, val: 0x12345678u32 };
        volatile static mut SIO_GPIO_OUT: u32 @ 0xD0000010;
        static mut IRQ_TICKS: u32 @ 0x20040100;
        static mut OUT: [u32; 10] @ 0x20040200;

        #[hot]
        #[inline(never)]
        fn fast_sram_mac(a: u32, b: u32, c: u32) -> u32 {
            a *% b +% c
        }

        fn make_big(x: u16) -> Big6 {
            Big6 { a: x, b: x +% 0x0100u16, c: x +% 0x0200u16 }
        }

        #[interrupt(TimerIrq0)]
        fn on_timer0() {
            IRQ_TICKS = IRQ_TICKS +% 1u32;
            SIO_GPIO_OUT = IRQ_TICKS;
        }

        pub fn main() {
            // Cross-space XIP -> SRAM call to #[hot] function
            OUT[0] = fast_sram_mac(70000u32, 3u32, 42u32); // 210042

            // Hardware 32-bit signed/unsigned div & rem
            let sn: i32 = -210007i32;
            OUT[1] = (sn / 1000i32) as u32; // -210
            OUT[2] = (sn % 1000i32) as u32; // -7

            // Saturating arithmetic (via aun-ir::saturating)
            let s1: u8 = 250u8 +| 20u8;  // 255
            let s2: i8 = -100i8 -| 50i8; // -128
            OUT[3] = ((s1 as u32) << 8u32) | ((s2 as u8) as u32); // 0xFF80

            // Unaligned u32 read from packed ROM struct (native on Cortex-M33!)
            OUT[4] = PAIR.tag as u32;
            OUT[5] = PAIR.val;

            // >4B aggregate return via r9-relative ret_buf_addr
            let b: Big6 = make_big(0x1234u16);
            OUT[6] = ((b.a as u32) << 16u32) | (b.c as u32); // 0x12341434

            // Portable BCD<4>
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            OUT[7] = (sc as u16) as u32; // 1012

            // RP2350 SIO GPIO MMIO write
            SIO_GPIO_OUT = 0x0200_0000u32;
            assert!(OUT[0] == 210042u32);
            OUT[8] = 0xCAFE_BABEu32;
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile pico2");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_arm(&prog, opts).expect("compile_arm");

        // Verify complete 5-word RP2350 PICOBIN IMAGE_DEF block (4-byte aligned, within first 4 KiB).
        let bin = &out.resident_bin;
        assert!(bin.len() > 280);
        let expected_picobin: [u8; 20] = [
            0xFFFF_DED3u32.to_le_bytes(),
            0x1021_0142u32.to_le_bytes(),
            0x0000_01FFu32.to_le_bytes(),
            0x0000_0000u32.to_le_bytes(),
            0xAB12_3579u32.to_le_bytes(),
        ]
        .concat()
        .try_into()
        .unwrap();
        let picobin_off = bin[..bin.len().min(4096)]
            .windows(20)
            .position(|w| w == expected_picobin)
            .expect("missing complete 5-word RP2350 PICOBIN IMAGE_DEF block in first 4 KiB");
        assert_eq!(picobin_off % 4, 0, "PICOBIN block must be 4-byte aligned");

        // Verify UF2 round-trip: every 512-byte block has valid headers, family ID, and payload.
        let uf2 = out.uf2_bytes.as_ref().expect("uf2_bytes");
        assert_eq!(uf2.len() % 512, 0);
        let num_blocks = (uf2.len() / 512) as u32;
        assert!(num_blocks > 0);
        let mut reconstructed = Vec::new();
        for (i, blk) in uf2.chunks_exact(512).enumerate() {
            assert_eq!(
                u32::from_le_bytes(blk[0..4].try_into().unwrap()),
                0x0A32_4655
            );
            assert_eq!(
                u32::from_le_bytes(blk[4..8].try_into().unwrap()),
                0x9E5D_5157
            );
            assert_eq!(
                u32::from_le_bytes(blk[8..12].try_into().unwrap()),
                0x0000_2000
            );
            let target_addr = u32::from_le_bytes(blk[12..16].try_into().unwrap());
            assert_eq!(target_addr, 0x1000_0000 + (i as u32) * 256);
            assert_eq!(u32::from_le_bytes(blk[16..20].try_into().unwrap()), 256);
            assert_eq!(
                u32::from_le_bytes(blk[20..24].try_into().unwrap()),
                i as u32
            );
            assert_eq!(
                u32::from_le_bytes(blk[24..28].try_into().unwrap()),
                num_blocks
            );
            assert_eq!(
                u32::from_le_bytes(blk[28..32].try_into().unwrap()),
                aun_link::Uf2Config::RP2350_ARM_S.family_id
            );
            assert_eq!(
                u32::from_le_bytes(blk[508..512].try_into().unwrap()),
                0x0AB1_6F30
            );
            reconstructed.extend_from_slice(&blk[32..288]);
        }
        assert_eq!(&reconstructed[..bin.len()], bin.as_slice());
        // Verify SRAM code section was emitted for #[hot] + #[interrupt] functions.
        assert!(
            out.sram_code_bytes > 0,
            "expected #[hot]/#[interrupt] code in SRAM (release={release})"
        );
        // Verify r9 base-relative addressing was used for ScratchX Uchiguri frames.
        assert!(
            out.asm_listing.contains("[r9, #"),
            "expected r9-relative Uchiguri accesses:\n{}",
            out.asm_listing
        );

        let mut vm = ThumbVm::new();
        vm.load_flash(bin);
        let stop = vm.run(200_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "expected HaltLoop (release={release}), got {stop:?}"
        );

        // Verify BOTH XIP Flash and SRAM code actually executed!
        assert!(vm.xip_exec_count > 0, "expected XIP execution");
        assert!(
            vm.sram_exec_count > 0,
            "expected #[hot] function to execute from SRAM (release={release})"
        );
        // Verify r9 is pinned to ScratchX (0x2008_0000).
        assert_eq!(vm.r[9], 0x2008_0000, "r9 must hold ScratchX frame_base");

        assert_eq!(vm.read32(0x2004_0200), 210_042, "release={release}");
        assert_eq!(
            vm.read32(0x2004_0204),
            (-210i32) as u32,
            "release={release}"
        );
        assert_eq!(vm.read32(0x2004_0208), (-7i32) as u32, "release={release}");
        assert_eq!(vm.read32(0x2004_020C), 0xFF80, "release={release}");
        assert_eq!(vm.read32(0x2004_0210), 0x5A, "release={release}");
        assert_eq!(vm.read32(0x2004_0214), 0x1234_5678, "release={release}");
        assert_eq!(vm.read32(0x2004_0218), 0x1234_1434, "release={release}");
        assert_eq!(vm.read32(0x2004_021C), 1012, "release={release}");
        assert_eq!(vm.read32(0x2004_0220), 0xCAFE_BABE, "release={release}");
        assert!(
            vm.mmio_writes.contains(&(0xD000_0010, 0x0200_0000)),
            "expected SIO_GPIO_OUT write"
        );

        // Fire NVIC IRQ 0 (vector 0x0040 -> on_timer0 in SRAM) 3 times and verify execution!
        let sram_before = vm.sram_exec_count;
        for _ in 0..3 {
            vm.trigger_irq(0);
            let _ = vm.run(10_000);
        }
        assert_eq!(vm.read32(0x2004_0100), 3, "expected 3 TimerIrq0 ticks");
        assert!(
            vm.sram_exec_count > sram_before,
            "expected on_timer0 ISR to execute from SRAM"
        );
    }
}

#[test]
fn rp2350_e2e_example_pico2_arm_boots_and_blinks() {
    let src = include_str!("../../../examples/pico2_arm.aun");
    let prog = aun_front::compile_str(0, src).expect("front-end compile pico2_arm.aun");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile pico2_arm.aun");
    assert!(out.uf2_bytes.is_some());
    assert!(out.sram_code_bytes > 0);

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(100_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)));
    // Verify RP2350 peripheral bring-up: PADS_BANK0 (ISO cleared), IO_BANK0 FUNCSEL=5, SIO OE.
    assert!(
        vm.mmio_writes
            .iter()
            .any(|&(a, v)| a == 0x4003_8068 && (v & (1 << 8)) == 0),
        "expected PADS_BANK0_GPIO25 ISO bit cleared"
    );
    assert!(
        vm.mmio_writes
            .iter()
            .any(|&(a, v)| a == 0x4002_80CC && v == 5),
        "expected IO_BANK0_GPIO25_CTRL FUNCSEL=5"
    );
    assert!(
        vm.mmio_writes
            .iter()
            .any(|&(a, v)| a == 0xD000_0038 && v == (1u32 << 25)),
        "expected SIO GPIO_OE_SET for LED pin 25: {:?}",
        vm.mmio_writes
    );
    for _ in 0..2 {
        vm.trigger_irq(0);
        let _ = vm.run(10_000);
    }
    assert!(
        vm.mmio_writes
            .iter()
            .filter(|&&(a, v)| a == 0xD000_0028 && v == (1u32 << 25))
            .count()
            >= 10,
        "expected SIO GPIO_OUT_XOR toggles from main loop and SRAM ISR"
    );
}

#[test]
fn rp2350_e2e_fixed_point_sram_assert_bss_zero_and_state_hooks() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut BSS_COUNTER: u32 = 0u32;
        static mut HOOK_LOG: u32 = 0u32;
        static mut OUT: [u32; 6] @ 0x20040400;

        machine Link {
            state Idle;
            state Active;
            transitions {
                Idle -> Active;
            }
            on Idle {
                fn start(&mut self) {
                    goto Active;
                }
                fn on_exit(&mut self) {
                    HOOK_LOG = HOOK_LOG +% 10u32;
                }
            }
            on Active {
                fn start(&mut self) {}
                fn on_enter(&mut self) {
                    HOOK_LOG = HOOK_LOG +% 5u32;
                }
            }
        }

        static mut LINK: Link = Link::Idle;

        #[hot]
        #[inline(never)]
        fn sram_checked_add(a: u32, b: u32) -> u32 {
            assert!(a < 1000u32);
            a + b
        }

        #[fixed_rounding(trunc)]
        fn mul_trunc(a: q8_8, b: q8_8) -> q8_8 {
            a * b
        }

        pub fn main() {
            // 1. Verify .bss global was zeroed against 0xA5-poisoned SRAM.
            OUT[0] = BSS_COUNTER;
            BSS_COUNTER = BSS_COUNTER +% 7u32;
            OUT[1] = BSS_COUNTER;

            // 2. Verify assert! + checked add inside SramCode uses local __aun_sram_halt.
            OUT[2] = sram_checked_add(123u32, 456u32);

            // 3. Verify q8_8 fixed-point Mul, MulFixedTrunc (negative), and Div.
            let a: q8_8 = 2.5q8_8;
            let b: q8_8 = 3.0q8_8;
            let p: q8_8 = a * b; // 7.5 = 1920 raw
            let q: q8_8 = p / 2.0q8_8; // 3.75 = 960 raw
            let neg_t: q8_8 = mul_trunc(-1.5q8_8, 0.5q8_8); // -0.75 = -192 raw
            OUT[3] = ((p.raw() as u16) as u32) | (((q.raw() as u16) as u32) << 16u32);
            OUT[4] = (neg_t.raw() as i32) as u32;

            // 4. Verify StateTransition invokes on_exit and on_enter hooks.
            LINK.start();
            OUT[5] = HOOK_LOG; // 10 + 5 = 15
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_arm(&prog, opts).expect("compile_arm");
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        let stop = vm.run(200_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "expected HaltLoop (release={release}), got {stop:?}"
        );
        assert_eq!(vm.read32(0x2004_0400), 0, "BSS must start at 0");
        assert_eq!(vm.read32(0x2004_0404), 7);
        assert_eq!(vm.read32(0x2004_0408), 579);
        assert_eq!(vm.read32(0x2004_040C), (960u32 << 16) | 1920u32);
        assert_eq!(vm.read32(0x2004_0410), (-192i32) as u32);
        assert_eq!(vm.read32(0x2004_0414), 15, "on_exit + on_enter hooks");
    }
}

#[test]
fn rp2350_e2e_fixed32_div_mul_trunc_and_reassoc_shift() {
    // Regression test for #254 (reassoc_shift on u16 index) and #255 (32-bit fixed<i32/u32, F>
    // division widening to 64-by-32 and MulFixedTrunc for sz == 4).
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type Q28 = fixed<i32, 28>;
        type UQ20 = fixed<u32, 20>;
        type Q16 = fixed<i32, 16>;

        static mut V_PBUF: [u8; 128] = [0u8; 128];
        static mut OUT: [u32; 6] @ 0x20040500;

        #[fixed_rounding(trunc)]
        #[inline(never)]
        fn mul32_trunc(a: Q16, b: Q16) -> Q16 {
            a * b
        }

        #[inline(never)]
        fn mul32_floor(a: Q16, b: Q16) -> Q16 {
            a * b
        }

        #[inline(never)]
        fn div_q28_s(a: Q28, b: Q28) -> Q28 {
            a / b
        }

        #[inline(never)]
        fn div_q20_u(a: UQ20, b: UQ20) -> UQ20 {
            a / b
        }

        #[inline(never)]
        fn scan_pairs(pbase: u16) -> u32 {
            let mut si: u8 = 0u8;
            while si < 8u8 {
                V_PBUF[pbase +% 49u16 +% ((si as u16) << 1u16)] = si +% 1u8;
                V_PBUF[pbase +% 50u16 +% ((si as u16) << 1u16)] = si +% 10u8;
                si = si +% 1u8;
            }
            let mut total: u32 = 0u32;
            let mut ri: u8 = 0u8;
            while ri < 8u8 {
                let dst: u8 = V_PBUF[pbase +% 49u16 +% ((ri as u16) << 1u16)];
                let dep: u8 = V_PBUF[pbase +% 50u16 +% ((ri as u16) << 1u16)];
                total = total +% (dst as u32) +% (dep as u32);
                ri = ri +% 1u8;
            }
            total
        }

        pub fn main() {
            // 1. Q28 signed division where lhs << 28 overflows 32 bits:
            //    (1 << 28) / (3 << 28) => raw ((1<<28) << 28) / (3<<28) = (1<<28)/3 = 89478485
            let one_q28: Q28 = Q28::from_raw(1i32 << 28i32);
            let three_q28: Q28 = Q28::from_raw(3i32 * (1i32 << 28i32));
            let neg_one_q28: Q28 = Q28::from_raw(-(1i32 << 28i32));
            OUT[0] = div_q28_s(one_q28, three_q28).raw() as u32;
            OUT[1] = div_q28_s(neg_one_q28, three_q28).raw() as u32;

            // 2. Q20 unsigned division where lhs << 20 overflows 32 bits:
            //    raw lhs = 48000, rhs = 48000 => ((48000 << 20) / 48000) = 1 << 20 = 1048576
            let rate_q20: UQ20 = UQ20::from_raw(48000u32);
            OUT[2] = div_q20_u(rate_q20, rate_q20).raw();

            // 3. 32-bit MulFixedTrunc vs floor on negative product:
            //    raw(-1) * raw(1) = -1; floor(-1 >> 16) = -1, trunc(-1 >> 16) = 0
            let neg_lsb: Q16 = Q16::from_raw(-1i32);
            let pos_lsb: Q16 = Q16::from_raw(1i32);
            OUT[3] = mul32_floor(neg_lsb, pos_lsb).raw() as u32;
            OUT[4] = mul32_trunc(neg_lsb, pos_lsb).raw() as u32;

            // 4. #254 reassoc_shift on u16 index
            OUT[5] = scan_pairs(4u16);
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_arm(&prog, opts).expect("compile_arm");
        let mut vm = ThumbVm::new();
        vm.load_flash(&out.resident_bin);
        let stop = vm.run(200_000);
        assert!(
            matches!(stop, StopReason::HaltLoop(_)),
            "expected HaltLoop (release={release}), got {stop:?}"
        );
        assert_eq!(vm.read32(0x2004_0500), 89_478_485, "Q28 1/3");
        assert_eq!(vm.read32(0x2004_0504), (-89_478_485i32) as u32, "Q28 -1/3");
        assert_eq!(vm.read32(0x2004_0508), 1 << 20, "Q20 48000/48000");
        assert_eq!(
            vm.read32(0x2004_050C),
            (-1i32) as u32,
            "32-bit floor mul(-1, 1)"
        );
        assert_eq!(vm.read32(0x2004_0510), 0, "32-bit trunc mul(-1, 1)");
        assert_eq!(vm.read32(0x2004_0514), 144, "reassoc_shift scan_pairs");
    }
}

#[test]
fn rp2350_e2e_space_sram_code_recursive_propagates_and_stops_at_cold() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: u32 @ 0x20040600;

        #[inline(never)]
        fn leaf_dsp(x: u32) -> u32 {
            (x +% 3u32) *% 5u32
        }

        #[cold]
        fn cold_helper(x: u32) -> u32 {
            x +% 100u32
        }

        #[inline(never)]
        fn mid_dsp(x: u32) -> u32 {
            leaf_dsp(x) +% cold_helper(x)
        }

        #[space(SramCode, recursive)]
        pub fn main() {
            OUT = mid_dsp(7u32); // (7+3)*5 + (7+100) = 50 + 107 = 157
        }
    "#;

    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm");

    // Verify `main`, `mid_dsp`, and `leaf_dsp` landed in SramCode (0x2000_0000..),
    // while `#[cold] fn cold_helper` stayed in XipFlash (0x1000_0000..).
    let find_sym = |sub: &str| {
        out.symbols
            .iter()
            .find(|(k, _)| k.contains(sub))
            .map(|(_, &v)| v)
            .unwrap_or_else(|| panic!("missing symbol containing `{sub}`"))
    };
    assert!(find_sym("main") >= 0x2000_0000, "main in SRAM");
    assert!(find_sym("mid_dsp") >= 0x2000_0000, "mid_dsp in SRAM");
    assert!(find_sym("leaf_dsp") >= 0x2000_0000, "leaf_dsp in SRAM");
    assert!(
        find_sym("cold_helper") < 0x2000_0000,
        "#[cold] cold_helper must stay in XIP Flash"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2004_0600), 157);
}

#[test]
fn rp2350_e2e_256kib_array_and_16bit_target_rejection() {
    // Regression test for #261: >64 KiB arrays work on 32-bit ARM (RP2350 512 KiB SRAM)
    // and are rejected on 16-bit targets (Z80).
    let z80_src = r#"
        target msx : z80 {}
        static mut TOO_BIG: [u8; 70000] = [0u8; 70000];
        pub fn main() {}
    "#;
    let err = aun_front::compile_str(0, z80_src)
        .expect_err("16-bit Z80 target must reject >64 KiB array");
    assert!(
        err.iter().any(|d| d.message.contains("65535")),
        "expected 65535-byte limit error, got {err:?}"
    );

    let arm_src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut PCM: [u8; 262144] = [0u8; 262144];
        static mut OUT: [u32; 3] @ 0x2007F000;

        pub fn main() {
            PCM[0u32] = 0x11u8;
            PCM[65536u32] = 0x22u8;
            PCM[262143u32] = 0x33u8;
            OUT[0] = (PCM[0u32] as u32) | ((PCM[65536u32] as u32) << 8u32) | ((PCM[262143u32] as u32) << 16u32);
            OUT[1] = PCM.len();
            OUT[2] = PCM[131072u32] as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, arm_src).expect("front-end compile 256 KiB ARM array");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm 256 KiB");
    assert!(
        out.sram_data_bytes >= 262_144,
        "expected >= 262144B SRAM data, got {}",
        out.sram_data_bytes
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(2_000_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2007_F000), 0x0033_2211);
    assert_eq!(vm.read32(0x2007_F004), 262_144);
    assert_eq!(vm.read32(0x2007_F008), 0);
}

#[test]
fn rp2350_e2e_inline_asm_with_input_output_operands() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 2] @ 0x20001000;

        #[inline(never)]
        fn mul64_hi_lo(a: i32, b: i32) {
            let mut lo: u32 = 0u32;
            let mut hi: i32 = 0i32;
            unsafe {
                asm!(
                    "smull r0, r1, r2, r3",
                    in("r2") a,
                    in("r3") b,
                    out("r0") lo,
                    out("r1") hi,
                    clobbers(r0, r1, r2, r3)
                );
            }
            OUT[0] = lo;
            OUT[1] = hi as u32;
        }

        pub fn main() {
            // 0x1000_0000 * 0x20 = 0x2_0000_0000 -> lo = 0, hi = 2
            mul64_hi_lo(0x10000000i32, 0x20i32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile ARM inline asm");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm inline asm");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2000_1000), 0);
    assert_eq!(vm.read32(0x2000_1004), 2);
}

#[test]
fn rp2350_e2e_addr_fn_and_sev_wfe_wfi_hints() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2000FFFF;
            space SramData @ 0x20010000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 3] @ 0x20011000;

        #[space(SramCode)]
        #[inline(never)]
        pub fn core1_trampoline() {
            unsafe {
                asm!("sev");
                asm!("wfe");
            }
        }

        #[inline(never)]
        pub fn xip_entry() {
            unsafe {
                asm!("wfi");
            }
        }

        pub fn main() {
            let p_sram: u32 = addr_of(core1_trampoline);
            let p_xip: u32 = addr_of(xip_entry);
            unsafe {
                asm!("sev");
                asm!("wfe");
                asm!("wfi");
                asm!("dmb");
            }
            OUT[0] = p_sram;
            OUT[1] = p_xip;
            OUT[2] = 0xCAFEBABEu32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #271");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #271");
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    let p_sram = vm.read32(0x2001_1000);
    let p_xip = vm.read32(0x2001_1004);
    assert_eq!(vm.read32(0x2001_1008), 0xCAFE_BABE);
    // Both function pointers must have Thumb bit 0 set and point into their respective spaces.
    assert_eq!(
        p_sram & 1,
        1,
        "SramCode fn addr must set Thumb bit 0: 0x{p_sram:08X}"
    );
    assert_eq!(
        p_xip & 1,
        1,
        "XipFlash fn addr must set Thumb bit 0: 0x{p_xip:08X}"
    );
    assert!(
        (0x2000_0000..0x2001_0000).contains(&p_sram),
        "core1_trampoline must reside in SramCode: 0x{p_sram:08X}"
    );
    assert!(
        (0x1000_0000..0x1040_0000).contains(&p_xip),
        "xip_entry must reside in XipFlash: 0x{p_xip:08X}"
    );
}

#[test]
fn rp2350_e2e_issue275_ite_bool_r12_global_sharing_and_no_immediate_spill_reload() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2000FFFF;
            space SramData @ 0x20010000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        // Four nearby SoA arrays in SramData (outside ScratchX r9 frame range)
        // to exercise intra-block r12 global base sharing.
        static mut A: [i32; 8] @ 0x20011000;
        static mut B: [i32; 8] @ 0x20011040;
        static mut C: [i32; 8] @ 0x20011080;
        static mut D: [i32; 8] @ 0x200110C0;
        static mut OUT: [u32; 4] @ 0x20012000;

        #[space(SramCode)]
        #[inline(never)]
        pub fn cmp_materialized(a: i32, b: i32, ua: u32, ub: u32) -> u32 {
            let b0: u32 = (a < b) as u32;
            let b1: u32 = ((a >= b) as u32) << 1u32;
            let b2: u32 = ((ua > ub) as u32) << 2u32;
            let b3: u32 = ((ua == ub) as u32) << 3u32;
            return b0 | b1 | b2 | b3;
        }

        #[space(SramCode)]
        #[inline(never)]
        pub fn touch_soa(idx: u32, v: i32) -> i32 {
            let i: u32 = idx & 7u32;
            A[i] = v;
            B[i] = v +% 1i32;
            C[i] = v +% 2i32;
            D[i] = v +% 3i32;
            return A[i] +% B[i] +% C[i] +% D[i];
        }

        pub fn main() {
            let m0: u32 = cmp_materialized(-5i32, 3i32, 10u32, 2u32);
            let m1: u32 = cmp_materialized(7i32, 7i32, 4u32, 4u32);
            let s: i32 = touch_soa(2u32, 10i32);
            OUT[0] = m0;
            OUT[1] = m1;
            OUT[2] = s as u32;
            OUT[3] = 0x2750_0275u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #275");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #275");

    // 1. Branchless ITE boolean materialization must be emitted.
    assert!(
        out.asm_listing.contains("    ite "),
        "expected branchless Thumb-2 `ite` in ARM listing:\n{}",
        out.asm_listing
    );
    // 2. Nearby SramData globals should share r12 base via `add ..., r12, #...`.
    assert!(
        out.asm_listing.contains(", r12, #"),
        "expected r12 global base sharing (`add/sub ..., r12, #...`) in ARM listing:\n{}",
        out.asm_listing
    );
    // 3. No immediate `str rX, [r9, #off]` followed directly by `ldr rY, [r9, #off]`.
    let lines: Vec<&str> = out.asm_listing.lines().map(str::trim).collect();
    for pair in lines.windows(2) {
        if let Some(s_rest) = pair[0].strip_prefix("str ")
            && let Some(l_rest) = pair[1].strip_prefix("ldr ")
            && let Some((_, s_addr)) = s_rest.split_once(',')
            && let Some((_, l_addr)) = l_rest.split_once(',')
            && s_addr.trim().starts_with("[r9, #")
        {
            assert_ne!(
                s_addr.trim(),
                l_addr.trim(),
                "found redundant immediate str->ldr reload on {}: `{}` / `{}`",
                s_addr.trim(),
                pair[0],
                pair[1]
            );
        }
    }

    // 4. Execute in ThumbVm and verify exact runtime results.
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // m0: (-5 < 3)=1, (-5 >= 3)=0, (10 > 2)=1, (10 == 2)=0 -> 1 | 4 = 5
    assert_eq!(vm.read32(0x2001_2000), 5);
    // m1: (7 < 7)=0, (7 >= 7)=1, (4 > 4)=0, (4 == 4)=1 -> 2 | 8 = 10
    assert_eq!(vm.read32(0x2001_2004), 10);
    // s: 10 + 11 + 12 + 13 = 46
    assert_eq!(vm.read32(0x2001_2008), 46);
    assert_eq!(vm.read32(0x2001_200C), 0x2750_0275);
}

#[test]
fn rp2350_e2e_issue276_sdm_inner_loop_imm_shifts_and_zero_spills() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2000FFFF;
            space SramData @ 0x20010000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut SAMPLES: [i32; 4] @ 0x20011000;
        static mut DST: [u32; 100] @ 0x20011100;
        static mut E1: i32 @ 0x20011400;
        static mut E2: i32 @ 0x20011404;
        static mut OUT: [u32; 4] @ 0x20011500;

        #[space(SramCode)]
        #[inline(never)]
        pub fn modulate_sdm(
            samples: &[i32; 4],
            dst: &mut [u32; 100],
            e1_out: &mut i32,
            e2_out: &mut i32,
        ) {
            let mut e1: i32 = *e1_out;
            let mut e2: i32 = *e2_out;
            let mut pos: u16 = 0u16;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                let x: i32 = samples[i];
                let mut os: u8 = 0u8;
                while os < 25u8 {
                    let u: i32 = (x +% (e1 << 1i32)) -% e2;
                    let mut q: i32 = (u +% 32768i32) >> 16i32;
                    if q < 1i32 {
                        q = 1i32;
                    }
                    if q > 123i32 {
                        q = 123i32;
                    }
                    e2 = e1;
                    e1 = u -% (q << 16i32);
                    dst[pos] = q as u32;
                    pos = pos +% 1u16;
                    os = os +% 1u8;
                }
                i = i +% 1u8;
            }
            *e1_out = e1;
            *e2_out = e2;
        }

        pub fn main() {
            SAMPLES[0] = 62i32 << 16i32;
            SAMPLES[1] = 62i32 << 16i32;
            SAMPLES[2] = 62i32 << 16i32;
            SAMPLES[3] = 62i32 << 16i32;
            E1 = 0i32;
            E2 = 0i32;
            modulate_sdm(&SAMPLES, &mut DST, &mut E1, &mut E2);
            OUT[0] = DST[0];
            OUT[1] = DST[99];
            OUT[2] = E1 as u32;
            OUT[3] = 0x2760_0276u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #276");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #276");

    let sdm_asm = out
        .asm_listing
        .split("// fn modulate_sdm")
        .nth(1)
        .unwrap_or("")
        .split(".end_sram_code")
        .next()
        .unwrap_or("");

    // 1. Constant shifts must lower to immediate shifts (`lsl ..., #1`, `asr ..., #16`, `lsl ..., #16`)
    //    with zero `and r1, ..., #31` masking.
    assert!(
        !sdm_asm.contains(", #31"),
        "issue #276: constant shifts must not emit `& 31` register-shift masking:\n{sdm_asm}"
    );
    assert!(
        sdm_asm.contains("lsl ")
            && sdm_asm.contains(", #1\n")
            && sdm_asm.contains("asr ")
            && sdm_asm.contains(", #16\n"),
        "issue #276: expected immediate shifts `#1` and `#16`:\n{sdm_asm}"
    );

    // 2. Small constant comparisons (`cmp ..., #25`, `cmp ..., #1`, `cmp ..., #123`) and
    //    small constant adds (`add ..., #1`) must use immediates directly.
    assert!(
        sdm_asm.contains(", #25\n")
            && sdm_asm.contains(", #123\n")
            && sdm_asm.contains("add ")
            && sdm_asm.contains(", #1\n"),
        "issue #276: expected immediate cmp `#25`/`#123` and `add ..., #1`:\n{sdm_asm}"
    );

    // 3. Execute on ThumbVm and verify exact SDM output (constant 62.0 input -> q = 62, e1 = 0).
    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_1500), 62);
    assert_eq!(vm.read32(0x2001_1504), 62);
    assert_eq!(vm.read32(0x2001_1508), 0);
    assert_eq!(vm.read32(0x2001_150C), 0x2760_0276);
}

#[test]
fn rp2350_e2e_issue292_ldrsh_ssat_usat_and_smull_orr_fusion() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static SAMPLES: [i16; 4] = [-1000i16, 2000i16, -32768i16, 32767i16];
        static mut OUT: [i32; 6] @ 0x20011600;

        #[inline(never)]
        fn sum_signed(buf: &[i16], n: u32) -> i32 {
            let mut acc: i32 = 0i32;
            let mut i: u32 = 0u32;
            while i < n {
                acc = acc +% (buf[i] as i32);
                i = i +% 1u32;
            }
            acc
        }

        #[inline(never)]
        fn sat_i16(x: i32) -> i16 {
            x as| i16
        }

        #[inline(never)]
        fn sat_u8(x: i32) -> u8 {
            x as| u8
        }

        type Q16 = fixed<i32, 16>;

        #[inline(never)]
        fn mul_q16(a: Q16, b: Q16) -> Q16 {
            a *% b
        }

        pub fn main() {
            OUT[0] = sum_signed(&SAMPLES, 4u32);
            OUT[1] = sat_i16(-50000i32) as i32;
            OUT[2] = sat_i16(50000i32) as i32;
            OUT[3] = sat_u8(-10i32) as i32;
            OUT[4] = sat_u8(999i32) as i32;
            let p: Q16 = mul_q16(2.5, 3.0);
            OUT[5] = p.raw();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #292");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #292");

    let asm = &out.asm_listing;
    assert!(
        asm.contains("ldrsh "),
        "issue #292: expected ldrsh for signed i16 load:\n{asm}"
    );
    assert!(
        asm.contains("ssat "),
        "issue #292: expected ssat for `as| i16`:\n{asm}"
    );
    assert!(
        asm.contains("usat "),
        "issue #292: expected usat for `as| u8`:\n{asm}"
    );
    assert!(
        asm.contains("orr r0, r12, r0, lsl #16") || asm.contains("orr r0, r0, r1, lsl #16"),
        "issue #292/#297/#757: expected fused `orr` with `lsl #16` after smull:\n{asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_1600) as i32, -1000 + 2000 - 32768 + 32767);
    assert_eq!(vm.read32(0x2001_1604) as i32, -32768);
    assert_eq!(vm.read32(0x2001_1608) as i32, 32767);
    assert_eq!(vm.read32(0x2001_160C) as i32, 0);
    assert_eq!(vm.read32(0x2001_1610) as i32, 255);
    assert_eq!(vm.read32(0x2001_1614), 0x0007_8000); // 2.5 * 3.0 = 7.5 in Q16.16
}

#[test]
fn rp2350_e2e_issue291_mod_imm_subs_bne_and_post_inc() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 4] @ 0x20011700;

        #[inline(never)]
        fn mask_and_bias(x: u32) -> u32 {
            let m = (x & 0x3E0000u32) | 0x8000u32;
            let a = m +% 0x10000u32;
            if a >= 0x8000u32 { a } else { 0u32 }
        }

        #[inline(never)]
        fn countdown_sum(n_in: u32) -> u32 {
            let mut n: u32 = n_in;
            let mut acc: u32 = 0u32;
            while n != 0u32 {
                acc = acc +% n;
                n = n -% 1u32;
            }
            acc
        }

        pub fn main() {
            OUT[0] = mask_and_bias(0x1234_5678u32);
            OUT[1] = countdown_sum(10u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #291");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #291");

    let mask_asm = out
        .asm_listing
        .split("// fn mask_and_bias")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        mask_asm.contains("and ") && mask_asm.contains("#4063232"),
        "issue #291: expected Thumb-2 mod-imm for `& 0x3E0000` (4063232):\n{mask_asm}"
    );
    assert!(
        mask_asm.contains("orr ") && mask_asm.contains("#32768"),
        "issue #291: expected Thumb-2 mod-imm for `| 0x8000` (32768):\n{mask_asm}"
    );
    assert!(
        mask_asm.contains("add ") && mask_asm.contains("#65536"),
        "issue #291: expected Thumb-2 mod-imm for `+ 0x10000` (65536):\n{mask_asm}"
    );
    assert!(
        !mask_asm.contains("movw "),
        "issue #291: mod-imm constants should not need movw/movt:\n{mask_asm}"
    );

    let cd_asm = out
        .asm_listing
        .split("// fn countdown_sum")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        cd_asm.contains("subs ") && cd_asm.contains(", #1\n    bne "),
        "issue #291: expected `subs rX, rX, #1; bne` in countdown loop:\n{cd_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    let expected_mask = ((0x1234_5678u32 & 0x3E0000u32) | 0x8000u32).wrapping_add(0x10000u32);
    assert_eq!(vm.read32(0x2001_1700), expected_mask);
    assert_eq!(vm.read32(0x2001_1704), 55);
}

#[test]
fn rp2350_e2e_issue293_loop_inliner_guard_and_r12_intra_temp() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static LUT: [u16; 8] = [10u16, 20u16, 30u16, 40u16, 50u16, 60u16, 70u16, 80u16];
        static mut OUT: [u32; 2] @ 0x20011800;

        fn inner_loop(tbl: &[u16], n: u32) -> u32 {
            let mut acc: u32 = 0u32;
            let mut i: u32 = 0u32;
            while i < n {
                let a = tbl[i & 7u32] as u32;
                let b = tbl[(i +% 1u32) & 7u32] as u32;
                let c = tbl[(i +% 2u32) & 7u32] as u32;
                acc = acc +% a +% b +% c;
                i = i +% 1u32;
            }
            acc
        }

        #[inline(never)]
        fn outer_loop(tbl: &[u16], k: u32) -> u32 {
            let mut total: u32 = 0u32;
            let mut j: u32 = 0u32;
            while j < k {
                total = total +% inner_loop(tbl, 4u32);
                j = j +% 1u32;
            }
            total
        }

        pub fn main() {
            OUT[0] = outer_loop(&LUT, 3u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #293");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #293");

    let outer_asm = out
        .asm_listing
        .split("// fn outer_loop")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        outer_asm.contains("bl __inner_loop"),
        "issue #293: loop-containing inner_loop must stay out-of-line in loop-containing outer_loop:\n{outer_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // i=0: 10+20+30=60, i=1: 20+30+40=90, i=2: 30+40+50=120, i=3: 40+50+60=150 -> sum=420 * 3 = 1260
    assert_eq!(vm.read32(0x2001_1800), 1260);
}

#[test]
fn rp2350_e2e_issue298_cortex_m33_dsp_instructions_and_codegen() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        type Q16 = fixed<i32, 16>;
        static mut OUT: [u32; 8] @ 0x20011900;

        #[inline(never)]
        fn dsp_smulwb(x: i32, y: i16) -> i32 {
            (Q16::from_raw(x) * Q16::from_raw(y as i32)).raw()
        }

        #[inline(never)]
        fn dsp_smlawb(acc: i32, x: i32, y: i16) -> i32 {
            acc +% (Q16::from_raw(x) * Q16::from_raw(y as i32)).raw()
        }

        #[inline(never)]
        fn dsp_ssat_asr(x: i32) -> i16 {
            (x >> 8i32) as| i16
        }

        #[inline(never)]
        fn dsp_pkhbt(lo: u32, hi: u32) -> u32 {
            (lo & 0xFFFFu32) | (hi << 16u32)
        }

        #[inline(never)]
        fn dsp_rsb_lsl(x: i32, y: i32) -> i32 {
            (x << 2i32) -% y
        }

        #[inline(never)]
        fn dsp_inline_top_and_pkhtb(word: i32, packed: i32, acc: i32) -> i32 {
            let mut r0_val: i32 = 0i32;
            unsafe {
                asm!(
                    "smulwt r0, r0, r1",
                    "smlawt r0, r0, r1, r2",
                    "pkhtb r0, r1, r0, asr #16",
                    in("r0") word,
                    in("r1") packed,
                    in("r2") acc,
                    out("r0") r0_val,
                    clobbers(r0)
                );
            }
            r0_val
        }

        pub fn main() {
            OUT[0] = dsp_smulwb(0x0002_0000i32, 16384i16) as u32;
            OUT[1] = dsp_smlawb(1000i32, -0x0004_0000i32, 8192i16) as u32;
            OUT[2] = (dsp_ssat_asr(10_000_000i32) as i32) as u32;
            OUT[3] = (dsp_ssat_asr(-10_000_000i32) as i32) as u32;
            OUT[4] = dsp_pkhbt(0xAAAA_1234u32, 0xBBBB_5678u32);
            OUT[5] = dsp_rsb_lsl(100i32, 35i32) as u32;
            OUT[6] = dsp_inline_top_and_pkhtb(0x0002_0000i32, 0x4000_1234i32, 0x0005_0000i32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #298");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #298");
    let asm = &out.asm_listing;

    assert!(
        asm.contains("smulwb "),
        "issue #298: expected `smulwb` in pure-Aun Q16*i16 multiply:\n{asm}"
    );
    assert!(
        asm.contains("smlawb "),
        "issue #298: expected `smlawb` in pure-Aun acc + Q16*i16:\n{asm}"
    );
    assert!(
        asm.contains("ssat ") && asm.contains("asr #8"),
        "issue #298: expected `ssat ..., asr #8` in pure-Aun `(x >> 8) as| i16`:\n{asm}"
    );
    assert!(
        asm.contains("pkhbt ") && asm.contains("lsl #16"),
        "issue #298: expected `pkhbt ..., lsl #16` in pure-Aun `(lo & 0xFFFF) | (hi << 16)`:\n{asm}"
    );
    assert!(
        asm.contains("rsb ") && asm.contains("lsl #2"),
        "issue #298: expected `rsb ..., lsl #2` in pure-Aun `(x << 2) -% y`:\n{asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    // smulwb(0x20000, 16384) = (131072 * 16384) >> 16 = 32768
    assert_eq!(vm.read32(0x2001_1900) as i32, 32768);
    // smlawb(1000, -0x40000, 8192) = 1000 + ((-262144 * 8192) >> 16) = 1000 - 32768 = -31768
    assert_eq!(vm.read32(0x2001_1904) as i32, -31768);
    // ssat((10_000_000 >> 8), 16) = 32767
    assert_eq!(vm.read32(0x2001_1908) as i32, 32767);
    // ssat((-10_000_000 >> 8), 16) = -32768
    assert_eq!(vm.read32(0x2001_190C) as i32, -32768);
    // pkhbt(0xAAAA1234, 0xBBBB5678, lsl #16) = 0x56781234
    assert_eq!(vm.read32(0x2001_1910), 0x5678_1234);
    // rsb(35, 100, lsl #2) = 400 - 35 = 365
    assert_eq!(vm.read32(0x2001_1914) as i32, 365);
    // smulwt(0x20000, 0x4000_1234) = (131072 * 16384) >> 16 = 32768
    // smlawt(32768, 0x4000_1234, 0x50000) = 0x50000 + ((32768 * 16384) >> 16) = 0x52000
    // pkhtb(0x4000_1234, 0x52000, asr #16) = 0x4000_0005
    assert_eq!(vm.read32(0x2001_1918), 0x4000_0005);
}

#[test]
fn rp2350_e2e_issue299_svf_sroa_osc_sdm_and_unroll() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static SAMPLES: [i16; 8] = [100i16, -200i16, 300i16, -400i16, 500i16, -600i16, 700i16, -800i16];
        static mut OUT: [u32; 8] @ 0x20011A00;

        // Item 2: Local array SROA (`h: [i32; 8]`) for 8-point Hadamard stage.
        #[inline(never)]
        fn hadamard8_sroa(a: i32, b: i32) -> i32 {
            let mut h: [i32; 8] = [0i32; 8];
            h[0u8] = a;
            h[1u8] = b;
            h[2u8] = a +% b;
            h[3u8] = a -% b;
            h[4u8] = h[0u8] +% h[2u8];
            h[5u8] = h[1u8] +% h[3u8];
            h[6u8] = h[4u8] -% h[5u8];
            h[7u8] = h[4u8] +% h[5u8];
            h[6u8] +% h[7u8]
        }

        // Item 3: 4 contiguous `ldrsh` loads folded into `[rBase, #0/#2/#4/#6]`.
        #[inline(never)]
        fn load4_samples(buf: &[i16]) -> i32 {
            let y0: i32 = buf[0u32] as i32;
            let y1: i32 = buf[1u32] as i32;
            let y2: i32 = buf[2u32] as i32;
            let y3: i32 = buf[3u32] as i32;
            y0 +% y1 +% y2 +% y3
        }

        // Item 1: `asm!` clobbering only caller-saved r0/r1 keeps callee-saved loop state in regs.
        #[inline(never)]
        fn asm_loop_keep_state(init: i32, n: u32) -> i32 {
            let mut acc: i32 = init;
            let mut i: u32 = 0u32;
            while i < n {
                let mut t: i32 = 0i32;
                unsafe {
                    asm!(
                        "add r0, r0, #3",
                        in("r0") acc,
                        out("r0") t,
                        clobbers(r0, r1)
                    );
                }
                acc = t +% 1i32;
                i = i +% 1u32;
            }
            acc
        }

        // Item 4 & 5: 25-iteration constant-trip error-feedback loop (5x unrolled in SSA).
        #[inline(never)]
        fn sdm_25_unroll(x: i32) -> i32 {
            let mut e1: i32 = 0i32;
            let mut e2: i32 = 0i32;
            let mut sum: i32 = 0i32;
            let mut os: u32 = 0u32;
            while os < 25u32 {
                let v: i32 = x +% (e1 << 1i32) -% e2;
                let q: i32 = v >> 8i32;
                e2 = e1;
                e1 = v -% (q << 8i32);
                sum = sum +% q;
                os = os +% 1u32;
            }
            sum
        }

        pub fn main() {
            OUT[0] = hadamard8_sroa(10i32, 3i32) as u32;
            OUT[1] = load4_samples(&SAMPLES) as u32;
            OUT[2] = asm_loop_keep_state(5i32, 4u32) as u32;
            OUT[3] = sdm_25_unroll(128i32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #299");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #299");

    let had_asm = out
        .asm_listing
        .split("// fn hadamard8_sroa")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !had_asm.contains("[r9,"),
        "issue #299: SROA should eliminate all [r9] ScratchX accesses for h: [i32; 8]:\n{had_asm}"
    );

    let ld4_asm = out
        .asm_listing
        .split("// fn load4_samples")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        ld4_asm.contains(", #2]") && ld4_asm.contains(", #4]") && ld4_asm.contains(", #6]"),
        "issue #299: expected folded [rBase, #2/#4/#6] offsets in load4_samples:\n{ld4_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    // hadamard8_sroa(10, 3): h0=10, h1=3, h2=13, h3=7, h4=23, h5=10, h6=13, h7=33 -> 46
    assert_eq!(vm.read32(0x2001_1A00) as i32, 46);
    // load4_samples: 100 - 200 + 300 - 400 = -200
    assert_eq!(vm.read32(0x2001_1A04) as i32, -200);
    // asm_loop_keep_state(5, 4): 5 + 4 * 4 = 21
    assert_eq!(vm.read32(0x2001_1A08) as i32, 21);
    // Verify sdm_25_unroll(128) against reference Rust loop
    let mut e1 = 0i32;
    let mut e2 = 0i32;
    let mut expected_sdm = 0i32;
    for _ in 0..25 {
        let v = 128i32.wrapping_add(e1 << 1).wrapping_sub(e2);
        let q = v >> 8;
        e2 = e1;
        e1 = v.wrapping_sub(q << 8);
        expected_sdm = expected_sdm.wrapping_add(q);
    }
    assert_eq!(vm.read32(0x2001_1A0C) as i32, expected_sdm);
}

#[test]
fn rp2350_e2e_issue301_core1_tst_ubfx_uxt_elision_and_hot_regalloc() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static PRG_SLOTS: [u8; 8] = [0u8, 1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8];
        static mut OUT: [u32; 4] @ 0x20011B00;

        #[inline(never)]
        fn bus_decode_rom(pkt: u32) -> u32 {
            let is_rom: bool = (pkt & 0x8000u32) == 0u32;
            let is_rd: bool = (pkt & 0x0100_0000u32) != 0u32;
            if is_rom {
                if is_rd {
                    let addr15: u16 = (pkt & 0x7FFFu32) as u16;
                    let slot: u8 = ((addr15 >> 13u16) as u8) +% 1u8;
                    let off: u16 = addr15 & 0x1FFFu16;
                    let pg: u32 = PRG_SLOTS[slot as u32] as u32;
                    (pg << 13u32) +% (off as u32)
                } else {
                    0xEEEEu32
                }
            } else {
                0xFFFFu32
            }
        }

        pub fn main() {
            OUT[0] = bus_decode_rom(0x0100_4123u32);
            OUT[1] = bus_decode_rom(0x0000_4123u32);
            OUT[2] = bus_decode_rom(0x0100_8123u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #301");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #301");
    let bus_asm = out
        .asm_listing
        .split("// fn bus_decode_rom")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");

    assert!(
        bus_asm.contains("tst "),
        "issue #301: expected `tst` for bit-flag checks in bus_decode_rom:\n{bus_asm}"
    );
    assert!(
        bus_asm.contains("ubfx "),
        "issue #301: expected `ubfx` for 13/15-bit mask extraction in bus_decode_rom:\n{bus_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // pkt=0x0100_4123: addr15=0x4123, slot=(0x4123>>13)+1=2+1=3, bank=PRG_SLOTS[3]=3, off=0x0123 -> (3<<13)+0x123 = 0x6123
    assert_eq!(vm.read32(0x2001_1B00), 0x6123);
    assert_eq!(vm.read32(0x2001_1B04), 0xEEEE);
    assert_eq!(vm.read32(0x2001_1B08), 0xFFFF);
}

#[test]
fn rp2350_e2e_issue300_reverb_sroa_sdm_unroll_and_rsb() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static IN_TAP: [i32; 8] = [1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32, 8i32];
        static mut OUT: [u32; 8] @ 0x20011C00;

        // Item 1: `h: [i32; 8]` populated & consumed by `0..8` loops around unrolled Hadamard.
        #[inline(never)]
        fn reverb_hadamard_sroa(gain: i32) -> i32 {
            let mut h: [i32; 8] = [0i32; 8];
            let mut j: u32 = 0u32;
            while j < 8u32 {
                h[j] = IN_TAP[j] +% gain;
                j = j +% 1u32;
            }
            let a0: i32 = h[0u32] +% h[1u32];
            let a1: i32 = h[0u32] -% h[1u32];
            h[0u32] = a0;
            h[1u32] = a1;
            let mut sum: i32 = 0i32;
            let mut k: u32 = 0u32;
            while k < 8u32 {
                sum = sum +% h[k];
                k = k +% 1u32;
            }
            sum
        }

        // Item 2: Multi-block 25-iteration SDM loop (branch inside body).
        #[inline(never)]
        fn sdm_multiblock_25(x: i32) -> i32 {
            let mut e1: i32 = 0i32;
            let mut e2: i32 = 0i32;
            let mut sum: i32 = 0i32;
            let mut os: u32 = 0u32;
            while os < 25u32 {
                let v: i32 = x +% (e1 << 1i32) -% e2;
                let q: i32 = if v >= 0i32 { 1i32 } else { -1i32 };
                e2 = e1;
                e1 = v -% (q << 8i32);
                sum = sum +% q;
                os = os +% 1u32;
            }
            sum
        }

        // Item 3: `rsb ..., lsl #8` and `ssat ..., asr #8` in SVF-style loop.
        #[inline(never)]
        fn svf_rsb_step(x: i32, ic2: i32) -> i16 {
            let v: i32 = (x << 8i32) -% ic2;
            (v >> 8i32) as| i16
        }

        pub fn main() {
            OUT[0] = reverb_hadamard_sroa(10i32) as u32;
            OUT[1] = sdm_multiblock_25(64i32) as u32;
            OUT[2] = (svf_rsb_step(200i32, 512i32) as i32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #300");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #300");

    let rev_asm = out
        .asm_listing
        .split("// fn reverb_hadamard_sroa")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !rev_asm.contains("[r9,"),
        "issue #300: unrolling 0..8 loops + SROA should eliminate all [r9] accesses for h:[i32;8]:\n{rev_asm}"
    );

    let svf_asm = out
        .asm_listing
        .split("// fn svf_rsb_step")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        svf_asm.contains("rsb ") && svf_asm.contains("lsl #8"),
        "issue #300: expected `rsb ..., lsl #8` in svf_rsb_step:\n{svf_asm}"
    );
    assert!(
        svf_asm.contains("ssat ") && svf_asm.contains("asr #8"),
        "issue #300: expected `ssat ..., asr #8` in svf_rsb_step:\n{svf_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    // h = [11,12,13,14,15,16,17,18]; h0=23, h1=-1 -> sum = 23 - 1 + 13+14+15+16+17+18 = 115
    assert_eq!(vm.read32(0x2001_1C00) as i32, 115);
    let mut e1 = 0i32;
    let mut e2 = 0i32;
    let mut expected_sdm = 0i32;
    for _ in 0..25 {
        let v = 64i32.wrapping_add(e1 << 1).wrapping_sub(e2);
        let q = if v >= 0 { 1i32 } else { -1i32 };
        e2 = e1;
        e1 = v.wrapping_sub(q << 8);
        expected_sdm = expected_sdm.wrapping_add(q);
    }
    assert_eq!(vm.read32(0x2001_1C04) as i32, expected_sdm);
    // ((200 << 8) - 512) >> 8 = 198
    assert_eq!(vm.read32(0x2001_1C08) as i32, 198);
}

#[test]
fn rp2350_e2e_issue304_catmull_rom_high_pressure_regalloc() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 8] @ 0x20011D00;

        static PCM: [i16; 16] = [
            1200i16, -3400i16, 7800i16, -2100i16,
            5600i16, 9100i16, -6500i16, 4300i16,
            -8200i16, 2700i16, 6100i16, -1500i16,
            3900i16, -7200i16, 1800i16, 4900i16,
        ];

        type Q16 = fixed<i32, 16>;

        fn sat16(x: i32) -> i16 {
            if x > 32767i32 {
                return 32767i16;
            }
            if x < -32768i32 {
                return (-32768i32) as i16;
            }
            return x as i16;
        }

        fn mul_shr16_i32(x: i32, y: i32) -> i32 {
            let fx: Q16 = x as Q16;
            let fy: Q16 = y as Q16;
            return (fx * fy) as i32;
        }

        #[inline(never)]
        fn render_catmull_rom(count: u32, step: u32, base_phase: u32, extra_a: i32, extra_b: i32) -> i32 {
            let mut phase: u32 = base_phase;
            let mut acc: i32 = 0i32;
            let mut k1: i32 = extra_a;
            let mut k2: i32 = extra_b;
            let mut k3: i32 = extra_a +% extra_b;
            let mut n: u32 = 0u32;
            while n < count {
                let idx: u32 = (phase >> 16u32) & 7u32;
                let t: i32 = ((phase & 65535u32) >> 1u32) as i32;
                let a: i32 = PCM[idx] as i32;
                let b: i32 = PCM[idx + 1u32] as i32;
                let c: i32 = PCM[idx + 2u32] as i32;
                let d: i32 = PCM[idx + 3u32] as i32;

                let c1: i32 = c -% a;
                let c2: i32 = (a *% 2i32) -% (b *% 5i32) +% (c *% 4i32) -% d;
                let c3: i32 = (d -% a) +% ((b -% c) *% 3i32);
                let u0: i32 = mul_shr16_i32(c3 << 1i32, t);
                let u1: i32 = mul_shr16_i32((u0 +% c2) << 1i32, t);
                let out_osc: i16 = sat16(b +% mul_shr16_i32(u1 +% c1, t));

                acc = acc +% (out_osc as i32) +% (k1 & 7i32) +% (k2 & 7i32) +% (k3 & 7i32);
                k1 = k1 +% 1i32;
                k2 = k2 +% 3i32;
                k3 = k3 -% 1i32;
                phase = phase +% step;
                n = n + 1u32;
            }
            return acc;
        }

        pub fn main() {
            OUT[0] = render_catmull_rom(8u32, 0x0001_4000u32, 0x0000_2000u32, 5i32, 9i32) as u32;
            OUT[1] = render_catmull_rom(6u32, 0x0000_C000u32, 0x0002_6000u32, 11i32, -3i32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #304");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #304");

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");

    let pcm: [i16; 16] = [
        1200, -3400, 7800, -2100, 5600, 9100, -6500, 4300, -8200, 2700, 6100, -1500, 3900, -7200,
        1800, 4900,
    ];
    let ref_eval = |count: u32, step: u32, base_phase: u32, extra_a: i32, extra_b: i32| -> i32 {
        let mut phase = base_phase;
        let mut acc = 0i32;
        let mut k1 = extra_a;
        let mut k2 = extra_b;
        let mut k3 = extra_a.wrapping_add(extra_b);
        for _ in 0..count {
            let idx = ((phase >> 16) & 7) as usize;
            let t = ((phase & 65535) >> 1) as i32;
            let a = pcm[idx] as i32;
            let b = pcm[idx + 1] as i32;
            let c = pcm[idx + 2] as i32;
            let d = pcm[idx + 3] as i32;
            let c1 = c.wrapping_sub(a);
            let c2 = a
                .wrapping_mul(2)
                .wrapping_sub(b.wrapping_mul(5))
                .wrapping_add(c.wrapping_mul(4))
                .wrapping_sub(d);
            let c3 = d
                .wrapping_sub(a)
                .wrapping_add(b.wrapping_sub(c).wrapping_mul(3));
            let mul_shr16 = |x: i32, y: i32| -> i32 { (((x as i64) * (y as i64)) >> 16) as i32 };
            let u0 = mul_shr16(c3.wrapping_shl(1), t);
            let u1 = mul_shr16(u0.wrapping_add(c2).wrapping_shl(1), t);
            let raw = b.wrapping_add(mul_shr16(u1.wrapping_add(c1), t));
            let out_osc = raw.clamp(-32768, 32767) as i16;
            acc = acc
                .wrapping_add(out_osc as i32)
                .wrapping_add(k1 & 7)
                .wrapping_add(k2 & 7)
                .wrapping_add(k3 & 7);
            k1 = k1.wrapping_add(1);
            k2 = k2.wrapping_add(3);
            k3 = k3.wrapping_sub(1);
            phase = phase.wrapping_add(step);
        }
        acc
    };

    assert_eq!(
        vm.read32(0x2001_1D00) as i32,
        ref_eval(8, 0x0001_4000, 0x0000_2000, 5, 9),
        "issue #304 case 0 mismatch:\n{}",
        out.asm_listing
    );
    assert_eq!(
        vm.read32(0x2001_1D04) as i32,
        ref_eval(6, 0x0000_C000, 0x0002_6000, 11, -3),
        "issue #304 case 1 mismatch:\n{}",
        out.asm_listing
    );
}

#[test]
fn rp2350_e2e_issue305_voice_mix_base_sharing_and_pcm_base_disp_loads() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut BUS_L: [i32; 32] @ 0x20012000;
        static mut BUS_R: [i32; 32] @ 0x20012080;
        static mut BUS_M: [i32; 32] @ 0x20012100;
        static mut BUS_S: [i32; 32] @ 0x20012180;
        static mut OUT: [u32; 8] @ 0x20012200;

        static PCM: [i16; 16] = [
            100i16, 200i16, 300i16, 400i16,
            500i16, 600i16, 700i16, 800i16,
            -100i16, -200i16, -300i16, -400i16,
            1000i16, 2000i16, 3000i16, 4000i16,
        ];

        #[inline(never)]
        fn mix_four_buses(gl: i32, gr: i32, gm: i32, gs: i32) {
            let mut n: u32 = 0u32;
            while n < 32u32 {
                let s: i32 = (n as i32) +% 1i32;
                BUS_L[n] = BUS_L[n] +% (s *% gl);
                BUS_R[n] = BUS_R[n] +% (s *% gr);
                BUS_M[n] = BUS_M[n] +% (s *% gm);
                BUS_S[n] = BUS_S[n] +% (s *% gs);
                n = n + 1u32;
            }
        }

        #[inline(never)]
        fn fetch_pcm_quad(b0: u32) -> i32 {
            let a: i32 = PCM[b0] as i32;
            let b: i32 = PCM[b0 + 1u32] as i32;
            let c: i32 = PCM[b0 + 2u32] as i32;
            let d: i32 = PCM[b0 + 3u32] as i32;
            return (a *% 1i32) +% (b *% 2i32) +% (c *% 3i32) +% (d *% 4i32);
        }

        pub fn main() {
            mix_four_buses(1i32, 2i32, 3i32, 4i32);
            OUT[0] = BUS_L[3] as u32;
            OUT[1] = BUS_R[3] as u32;
            OUT[2] = BUS_M[3] as u32;
            OUT[3] = BUS_S[3] as u32;
            OUT[4] = fetch_pcm_quad(4u32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #305");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #305");

    let mix_asm = out
        .asm_listing
        .split("// fn mix_four_buses")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        mix_asm.contains("#128]") && mix_asm.contains("#256]") && mix_asm.contains("#384]"),
        "issue #305: expected contiguous static-array base sharing (#128/#256/#384) in mix_four_buses:\n{mix_asm}"
    );

    let pcm_asm = out
        .asm_listing
        .split("// fn fetch_pcm_quad")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        pcm_asm.contains("ldrsh ")
            && pcm_asm.contains("#0]")
            && pcm_asm.contains("#2]")
            && pcm_asm.contains("#4]")
            && pcm_asm.contains("#6]"),
        "issue #305: expected immediate-offset base+disp ldrsh (#0/#2/#4/#6) in fetch_pcm_quad:\n{pcm_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // n=3 -> s=4 -> BUS_L[3]=4, BUS_R[3]=8, BUS_M[3]=12, BUS_S[3]=16
    assert_eq!(vm.read32(0x2001_2200) as i32, 4);
    assert_eq!(vm.read32(0x2001_2204) as i32, 8);
    assert_eq!(vm.read32(0x2001_2208) as i32, 12);
    assert_eq!(vm.read32(0x2001_220C) as i32, 16);
    // PCM[4..8] = [500, 600, 700, 800] -> 500 + 1200 + 2100 + 3200 = 7000
    assert_eq!(vm.read32(0x2001_2210) as i32, 7000);
}

#[test]
fn rp2350_e2e_issues313_314_315_316_core1_bus_opts() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        // Simulated PIO0 MMIO block (+0 = FSTAT, +16 = TXF1, +28 = RXF0)
        static mut PIO0_FSTAT: u32 @ 0x20012400;
        static mut PIO0_TXF1:  u32 @ 0x20012410;
        static mut PIO0_RXF0:  u32 @ 0x2001241C;
        static mut WR_LOG:     u32 @ 0x20012440;
        static mut OUT:   [u32; 4] @ 0x20012450;

        static PRG_SLOTS: [u8; 4] = [1u8, 2u8, 3u8, 4u8];

        #[inline(never)]
        fn bus_step_loop(iters: u32) -> u32 {
            let mut acc: u32 = 0u32;
            let mut i: u32 = 0u32;
            while i < iters {
                let fstat: u32 = PIO0_FSTAT;
                if (fstat & 1u32) == 0u32 {
                    let bus: u32 = PIO0_RXF0;
                    let mreq_n: bool = (bus & 0x0200_0000u32) == 0u32;
                    let rd_n: bool = (bus & 0x0400_0000u32) == 0u32;
                    let data: u8 = ((bus >> 16u32) & 0xFFu32) as u8;
                    let addr15: u16 = (bus & 0x7FFFu32) as u16;
                    let addr16: u16 = (bus & 0xFFFFu32) as u16;
                    if mreq_n {
                        if rd_n {
                            let slot: u8 = ((addr15 >> 13u16) & 3u16) as u8;
                            let prg_bank: u32 = PRG_SLOTS[slot as u32] as u32;
                            let off: u32 = (addr15 & 0x1FFFu16) as u32;
                            let val: u32 = (prg_bank << 13u32) | off;
                            PIO0_TXF1 = val;
                            acc = acc +% val;
                        } else {
                            WR_LOG = (addr16 as u32) | ((data as u32) << 16u32);
                            acc = acc +% (data as u32);
                        }
                    }
                }
                i = i + 1u32;
            }
            return acc;
        }

        pub fn main() {
            PIO0_FSTAT = 0u32;
            // mreq_n=true (bit25=0), rd_n=true (bit26=0), addr15=0x4123 (slot=2, off=0x0123)
            PIO0_RXF0 = 0x00AB_4123u32;
            OUT[0] = bus_step_loop(1u32);
            OUT[1] = PIO0_TXF1;
            // mreq_n=true (bit25=0), rd_n=false (bit26=1), data=0xCD, addr16=0x8234
            PIO0_RXF0 = 0x04CD_8234u32;
            OUT[2] = bus_step_loop(1u32);
            OUT[3] = WR_LOG;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #313-#316");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #313-#316");

    let bus_asm = out
        .asm_listing
        .split("// fn bus_step_loop")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    // #313: single-use bit-test booleans sink into BrIf as `tst` without `ite` materialization.
    assert!(
        bus_asm.contains("tst ") && !bus_asm.contains("ite eq") && !bus_asm.contains("ite ne"),
        "issue #313: expected `tst` without `ite` boolean materialization in bus_step_loop:\n{bus_asm}"
    );
    // #316: `bus & 0xFFFF` lowers to `uxth` without `movw ..., #65535`.
    assert!(
        !bus_asm.contains("#65535"),
        "issue #316: expected `x & 0xFFFF` to lower to `uxth` without `movw #65535`:\n{bus_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    // slot = (0x4123 >> 13) & 3 = 2 -> PRG_SLOTS[2] = 3 -> (3 << 13) | 0x0123 = 0x6123
    assert_eq!(vm.read32(0x2001_2450), 0x6123);
    assert_eq!(vm.read32(0x2001_2454), 0x6123);
    // write path: data = 0xCD, WR_LOG = 0x00CD_8234
    assert_eq!(vm.read32(0x2001_2458), 0xCD);
    assert_eq!(vm.read32(0x2001_245C), 0x00CD_8234);
}

#[test]
fn rp2350_e2e_issues317_318_319_320_321_arm_p1_wave() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static PCM_BYTES: [u8; 16] = [
            0x64u8, 0x00u8, 0xC8u8, 0x00u8, 0x2Cu8, 0x01u8, 0x90u8, 0x01u8,
            0x9Cu8, 0xFFu8, 0x38u8, 0xFFu8, 0xD4u8, 0xFEu8, 0x70u8, 0xFEu8,
        ];
        static PRG_SLOTS: [u8; 8] = [0u8, 10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8];
        static mut OUT: [u32; 8] @ 0x20012600;

        // #317 (multi-use bit-test) + #319 (ubfx/lsr/add bit-width)
        #[inline(never)]
        fn multi_use_bittest_and_slot(bus: u32) -> u32 {
            let is_read: bool = (bus & 0x0100_0000u32) != 0u32;
            let addr15: u16 = (bus & 0x7FFFu32) as u16;
            if (bus & 0x0200_0000u32) == 0u32 {
                if is_read {
                    let slot: u8 = ((addr15 >> 13u16) as u8) +% 1u8;
                    return PRG_SLOTS[slot as u32] as u32;
                }
                return 0x1111u32;
            }
            if is_read {
                return 0x2222u32;
            }
            return 0x3333u32;
        }

        // #320: `sub rD, rN, rM, lsl #16`
        #[inline(never)]
        fn sub_lsl16_step(acc: i32, q: i32) -> i32 {
            return acc -% (q << 16i32);
        }

        // #321: 4 contiguous pure-Aun LE16 PCM loads -> clustered ldrsh [rPtr, #0/#2/#4/#6] with zero ldrb
        #[inline(never)]
        fn load_le16_quad(b0: u32) -> i32 {
            let a: i32 = ((((PCM_BYTES[b0] as u16) | ((PCM_BYTES[b0 +% 1u32] as u16) << 8u16)) as i16)) as i32;
            let b: i32 = ((((PCM_BYTES[b0 +% 2u32] as u16) | ((PCM_BYTES[b0 +% 3u32] as u16) << 8u16)) as i16)) as i32;
            let c: i32 = ((((PCM_BYTES[b0 +% 4u32] as u16) | ((PCM_BYTES[b0 +% 5u32] as u16) << 8u16)) as i16)) as i32;
            let d: i32 = ((((PCM_BYTES[b0 +% 6u32] as u16) | ((PCM_BYTES[b0 +% 7u32] as u16) << 8u16)) as i16)) as i32;
            return a +% b +% c +% d;
        }

        pub fn main() {
            // bit25=0, bit24=1 (is_read=true), addr15=0x4000 -> slot = (0x4000>>13)+1 = 3 -> PRG_SLOTS[3] = 30
            OUT[0] = multi_use_bittest_and_slot(0x0100_4000u32);
            // bit25=1, bit24=1 -> 0x2222
            OUT[1] = multi_use_bittest_and_slot(0x0300_0000u32);
            // bit25=1, bit24=0 -> 0x3333
            OUT[2] = multi_use_bittest_and_slot(0x0200_0000u32);
            // 0x0005_0000 - (2 << 16) = 0x0003_0000
            OUT[3] = sub_lsl16_step(0x0005_0000i32, 2i32) as u32;
            // PCM_BYTES[0..8] LE16 = 100 + 200 + 300 + 400 = 1000
            OUT[4] = load_le16_quad(0u32) as u32;
            // PCM_BYTES[8..16] LE16 = -100 + -200 + -300 + -400 = -1000
            OUT[5] = load_le16_quad(8u32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #317-#321");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #317-#321");

    let bt_asm = out
        .asm_listing
        .split("// fn multi_use_bittest_and_slot")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        bt_asm.contains("tst ") && !bt_asm.contains("ite ne") && !bt_asm.contains("ite eq"),
        "issue #317: multi-use bit-test should duplicate into `tst` without `ite`:\n{bt_asm}"
    );
    assert!(
        !bt_asm.contains("uxth ") && !bt_asm.contains("uxtb "),
        "issue #319: known bit-width after ubfx/lsr/add should elide all uxth/uxtb:\n{bt_asm}"
    );

    let sub_asm = out
        .asm_listing
        .split("// fn sub_lsl16_step")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        sub_asm.contains("sub ") && sub_asm.contains("lsl #16"),
        "issue #320: expected fused `sub rD, rN, rM, lsl #16`:\n{sub_asm}"
    );

    let le_asm = out
        .asm_listing
        .split("// fn load_le16_quad")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !le_asm.contains("ldrb ")
            && !le_asm.contains("strb ")
            && le_asm.contains("ldrsh ")
            && le_asm.contains("#0]")
            && le_asm.contains("#2]")
            && le_asm.contains("#4]")
            && le_asm.contains("#6]"),
        "issue #321: expected clustered ldrsh [rPtr, #0/#2/#4/#6] with zero dead ldrb/strb:\n{le_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_2600), 30);
    assert_eq!(vm.read32(0x2001_2604), 0x2222);
    assert_eq!(vm.read32(0x2001_2608), 0x3333);
    assert_eq!(vm.read32(0x2001_260C), 0x0003_0000);
    assert_eq!(vm.read32(0x2001_2610) as i32, 1000);
    assert_eq!(vm.read32(0x2001_2614) as i32, -1000);
}

#[test]
fn rp2350_e2e_issues326_to_332_arm_p1_wave() {
    // Regression test for P1 ARM optimization wave #326-#332:
    // - #326: LE16 cluster skips dead b0+2/4/6 add+spill when all uses are in le16_skip.
    // - #327: Greedy BB layout puts cold side-arm out of line and hot continuation inline.
    // - #329: Multi-use FieldAddr/Add(base, 4) for RMW (`out[1] |= ...`) folds into [rBase, #4].
    // - #332: 0..8 loop with runtime assert over local `[i32; 8]` unrolls and SROAs cleanly.
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        struct Pair {
            lo: u32,
            hi: u32,
        }

        static mut PCM: [u8; 16] = [
            0x10u8, 0x00u8, 0x20u8, 0x00u8, 0x30u8, 0x00u8, 0x40u8, 0x00u8,
            0x01u8, 0x00u8, 0x02u8, 0x00u8, 0x03u8, 0x00u8, 0x04u8, 0x00u8,
        ];
        static mut RMW_PAIR: [Pair; 2] = [Pair { lo: 0u32, hi: 0u32 }, Pair { lo: 0u32, hi: 0u32 }];
        static mut OUT: [u32; 4] @ 0x20012700;

        #[inline(never)]
        fn load_le16_quad_clean(idx: u32) -> i32 {
            let b0 = idx << 1u32;
            let s0 = ((PCM[b0] as u16) | ((PCM[b0 + 1u32] as u16) << 8u16)) as i16 as i32;
            let s1 = ((PCM[b0 + 2u32] as u16) | ((PCM[b0 + 3u32] as u16) << 8u16)) as i16 as i32;
            let s2 = ((PCM[b0 + 4u32] as u16) | ((PCM[b0 + 5u32] as u16) << 8u16)) as i16 as i32;
            let s3 = ((PCM[b0 + 6u32] as u16) | ((PCM[b0 + 7u32] as u16) << 8u16)) as i16 as i32;
            s0 + s1 + s2 + s3
        }

        #[inline(never)]
        fn rmw_field_hi(p: &mut Pair, q: u32) {
            p.hi = p.hi | (q << 16u32);
        }

        #[inline(never)]
        fn reverb_unroll_with_assert(seed: i32) -> i32 {
            let mut h: [i32; 8] = [0i32; 8];
            let mut i: u32 = 0u32;
            while i < 8u32 {
                assert!(i < 8u32);
                h[i] = seed + (i as i32) * 3i32;
                i += 1u32;
            }
            let mut sum: i32 = 0i32;
            let mut j: u32 = 0u32;
            while j < 8u32 {
                assert!(j < 8u32);
                sum += h[j];
                j += 1u32;
            }
            sum
        }

        #[inline(never)]
        fn cold_sidearm_trace(x: u32) -> u32 {
            let mut acc: u32 = x;
            if (x & 1u32) != 0u32 {
                acc += 100u32;
            }
            acc + 1u32
        }

        pub fn main() {
            OUT[0] = load_le16_quad_clean(0u32) as u32;
            RMW_PAIR[0].hi = 0x0000_1234u32;
            rmw_field_hi(&mut RMW_PAIR[0], 0x5678u32);
            OUT[1] = RMW_PAIR[0].hi;
            OUT[2] = reverb_unroll_with_assert(10i32) as u32;
            OUT[3] = cold_sidearm_trace(4u32) + cold_sidearm_trace(5u32);
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #326-#332");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #326-#332");

    // #326: zero dead `add rX, rY, #2/#4/#6` in load_le16_quad_clean.
    let le_asm = out
        .asm_listing
        .split("// fn load_le16_quad_clean")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !le_asm.contains(", #2\n") && !le_asm.contains(", #4\n") && !le_asm.contains(", #6\n"),
        "issue #326: dead b0+2/4/6 add instructions should be elided:\n{le_asm}"
    );
    assert!(
        !le_asm.contains("[r9,"),
        "issue #326: expected zero [r9] spills in load_le16_quad_clean:\n{le_asm}"
    );

    // #329: RMW `RMW_BUF[idx + 1] |= ...` uses `[rBase, #4]` directly with zero `add ..., #4`.
    let rmw_asm = out
        .asm_listing
        .split("// fn rmw_field_hi")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        rmw_asm.contains(", #4]") && !rmw_asm.contains(", #4\n"),
        "issue #329: expected [rBase, #4] folding without separate add #4:\n{rmw_asm}"
    );

    // #332: 0..8 loop with assert unrolls and SROAs cleanly with zero [r9] stack/frame accesses.
    let rev_asm = out
        .asm_listing
        .split("// fn reverb_unroll_with_assert")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !rev_asm.contains("[r9,"),
        "issue #332: expected unrolled + SROA'd 0..8 loop with zero [r9] accesses:\n{rev_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_2700), 0x10 + 0x20 + 0x30 + 0x40);
    assert_eq!(vm.read32(0x2001_2704), 0x5678_1234);
    assert_eq!(
        vm.read32(0x2001_2708),
        8 * 10 + 3 * (1 + 2 + 3 + 4 + 5 + 6 + 7)
    );
    assert_eq!(vm.read32(0x2001_270C), (4 + 1) + (5 + 100 + 1));
}

#[test]
fn rp2350_e2e_issues333_to_339_arm_p1_wave() {
    // Regression test for ARM P1 optimization wave #333-#339:
    // - #333: chained +1 increments fold into a single `add ..., #5`.
    // - #334: bounded u8 loop induction variable propagates ZeroExt8 (zero `uxtb` in loop).
    // - #339: tight spin-loop emits single conditional back-edge branch.
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut ARR: [u32; 8] = [1u32, 2u32, 3u32, 4u32, 5u32, 6u32, 7u32, 8u32];
        pub static mut FSTAT: u32 = 0u32;
        static mut OUT: [u32; 3] @ 0x20012800;

        #[inline(never)]
        fn chain_add_five(x: u32) -> u32 {
            let a = x + 1u32;
            let b = a + 1u32;
            let c = b + 1u32;
            let d = c + 1u32;
            d + 1u32
        }

        #[inline(never)]
        fn u8_loop_no_uxtb(scale: u32) -> u32 {
            let mut sum: u32 = 0u32;
            let mut i: u8 = 0u8;
            while i < 8u8 {
                let idx = i as u32;
                sum += ARR[idx] * scale + ARR[idx];
                i += 1u8;
            }
            sum
        }

        #[inline(never)]
        fn spin_wait_zero() -> u32 {
            while (FSTAT & 256u32) != 0u32 {}
            42u32
        }

        pub fn main() {
            OUT[0] = chain_add_five(10u32);
            OUT[1] = u8_loop_no_uxtb(2u32);
            OUT[2] = spin_wait_zero();
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #333-#339");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #333-#339");

    // #333: chained +1 folds to single `#5`.
    let add5_asm = out
        .asm_listing
        .split("// fn chain_add_five")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        add5_asm.contains(", #5") && !add5_asm.contains(", #1"),
        "issue #333: expected chained +1 to fold into add #5:\n{add5_asm}"
    );

    // #334: bounded u8 induction variable elides redundant `uxtb`.
    let u8_asm = out
        .asm_listing
        .split("// fn u8_loop_no_uxtb")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !u8_asm.contains("uxtb "),
        "issue #334: expected zero uxtb in bounded u8 loop:\n{u8_asm}"
    );

    // #339: spin loop has a single conditional back-edge `bne` and no unconditional `b` back-edge.
    let spin_asm = out
        .asm_listing
        .split("// fn spin_wait_zero")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        spin_asm.contains("bne ") && !spin_asm.contains("\n    b "),
        "issue #339: expected single conditional bne spin-loop without unconditional b:\n{spin_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_2800), 15);
    assert_eq!(vm.read32(0x2001_2804), 3 * 36);
    assert_eq!(vm.read32(0x2001_2808), 42);
}

#[test]
fn rp2350_e2e_issues343_to_346_arm_p1_wave() {
    // Regression test for ARM P1 wave #343-#346:
    // - #343: 4-sample LE16 load with chained +2/+4/+6 offsets coalesces all 4 to `ldrsh` (0 `ldrb`).
    // - #344: 1-instruction clamp `if q < 1 { q = 1; } else if q > 124 { q = 124; }` if-converts
    //         to Thumb-2 IT blocks (`it lt; movlt` / `it gt; movgt`).
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut PCM: [u8; 16] = [
            0x01u8, 0x00u8, 0x02u8, 0x00u8, 0x03u8, 0x00u8, 0x04u8, 0x00u8,
            0x05u8, 0x00u8, 0x06u8, 0x00u8, 0x07u8, 0x00u8, 0x08u8, 0x00u8,
        ];
        static mut OUT: [u32; 4] @ 0x20012900;

        #[inline(never)]
        fn catmull_four_samples(pos: u32) -> i32 {
            let b0 = pos << 1u32;
            let b2 = b0 + 2u32;
            let b4 = b2 + 2u32;
            let b6 = b4 + 2u32;
            let s0 = ((PCM[b0] as u16) | ((PCM[b0 + 1u32] as u16) << 8u16)) as i16 as i32;
            let s1 = ((PCM[b2] as u16) | ((PCM[b2 + 1u32] as u16) << 8u16)) as i16 as i32;
            let s2 = ((PCM[b4] as u16) | ((PCM[b4 + 1u32] as u16) << 8u16)) as i16 as i32;
            let s3 = ((PCM[b6] as u16) | ((PCM[b6 + 1u32] as u16) << 8u16)) as i16 as i32;
            s0 + s1 + s2 + s3
        }

        #[inline(never)]
        fn sdm_clamp(x: i32, bias: i32) -> i32 {
            let mut q = x;
            if q < 1i32 {
                q = 1i32;
            }
            if q > 124i32 {
                q = 124i32;
            }
            q + bias
        }

        pub fn main() {
            OUT[0] = catmull_four_samples(1u32) as u32;
            OUT[1] = sdm_clamp(-5i32, 10i32) as u32;
            OUT[2] = sdm_clamp(50i32, 10i32) as u32;
            OUT[3] = sdm_clamp(200i32, 10i32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #343-#346");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #343-#346");

    let cat_asm = out
        .asm_listing
        .split("// fn catmull_four_samples")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        !cat_asm.contains("ldrb ") && cat_asm.matches("ldrsh ").count() >= 4,
        "issue #343: expected 4 coalesced ldrsh and zero ldrb:\n{cat_asm}"
    );

    let clamp_asm = out
        .asm_listing
        .split("// fn sdm_clamp")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    assert!(
        (clamp_asm.contains("it lt") || clamp_asm.contains("ite lt"))
            && (clamp_asm.contains("it gt") || clamp_asm.contains("ite gt")),
        "issue #344: expected IT if-converted clamp in sdm_clamp:\n{clamp_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_2900), 2 + 3 + 4 + 5);
    assert_eq!(vm.read32(0x2001_2904), 11);
    assert_eq!(vm.read32(0x2001_2908), 60);
    assert_eq!(vm.read32(0x2001_290C), 134);
}

#[test]
fn rp2350_e2e_issues348_to_350_arm_p1_wave() {
    let src = r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramData @ 0x20000000..0x2007FFFF;
            space ScratchX @ 0x20080000..0x20080FFF;
            stack Msp      @ 0x20081000..0x20081FFF;
        }

        static mut OUT: [u32; 5] @ 0x20012A00;
        static mut VOICE_OSC: [i16; 16] = [10, 20, 30, 40, -10, -20, 5, 15, 0, 0, 0, 0, 0, 0, 0, 0];
        static mut PREV_Y: [i16; 16] = [0; 16];
        static mut BUS_L: [i32; 16] = [0; 16];
        static mut BUS_R: [i32; 16] = [0; 16];
        static mut BUS_C: [i32; 16] = [0; 16];
        static mut BUS_S: [i32; 16] = [0; 16];

        // #348: two-step `if / else if` SDM clamp
        #[inline(never)]
        fn sdm_else_if_clamp(x: i32) -> i32 {
            let mut q: i32 = x;
            if q < 1i32 {
                q = 1i32;
            } else if q > 123i32 {
                q = 123i32;
            }
            q
        }

        // #349: VOICE_OSC[i] loop with &mut param should strength-reduce to running pointer + end_ptr
        #[inline(never)]
        fn svf_scan(acc_out: &mut i32, len: u32, gain: i32) -> i32 {
            let mut sum: i32 = 0;
            let mut i: u32 = 0;
            while i < len {
                let x = VOICE_OSC[i] as i32;
                let y = (x *% gain) >> 1;
                VOICE_OSC[i] = y as i16;
                sum = sum +% y;
                i = i +% 1u32;
            }
            *acc_out = sum;
            sum
        }

        // #356: 6-array loop (> MAX_OSR_PTRS_PER_LOOP=3) must keep integer IV `i` intact!
        #[inline(never)]
        fn mix_six_arrays(len: u32, flag: u32) -> i32 {
            let mut i: u32 = 0;
            while i < len {
                let x = VOICE_OSC[i] as i32;
                PREV_Y[i] = x as i16;
                BUS_L[i] = BUS_L[i] +% x;
                BUS_R[i] = BUS_R[i] +% x;
                BUS_C[i] = BUS_C[i] +% x;
                if flag != 0u32 {
                    BUS_S[i] = BUS_S[i] +% x;
                }
                i = i +% 1u32;
            }
            BUS_L[0] +% BUS_S[1] +% (PREV_Y[2] as i32)
        }

        pub fn main() {
            let mut acc: i32 = 0;
            OUT[0] = sdm_else_if_clamp(-10i32) as u32;
            OUT[1] = sdm_else_if_clamp(50i32) as u32;
            OUT[2] = sdm_else_if_clamp(999i32) as u32;
            OUT[3] = svf_scan(&mut acc, 8u32, 4i32) as u32;
            OUT[4] = mix_six_arrays(8u32, 1u32) as u32;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #348-#350");
    let out = compile_arm(&prog, CompileOptions::release()).expect("compile_arm #348-#350");

    let svf_asm = out
        .asm_listing
        .split("// fn svf_scan")
        .nth(1)
        .unwrap_or("")
        .split("// fn ")
        .next()
        .unwrap_or("");
    // #349.2: running pointer increments by #2 without `lsl ..., #1` inside loop body.
    assert!(
        svf_asm.contains("#2") && !svf_asm.contains("lsl r1, r"),
        "issue #349.2: expected running pointer += 2 in svf_scan:\n{svf_asm}"
    );

    let mut vm = ThumbVm::new();
    vm.load_flash(&out.resident_bin);
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)), "got {stop:?}");
    assert_eq!(vm.read32(0x2001_2A00), 1);
    assert_eq!(vm.read32(0x2001_2A04), 50);
    assert_eq!(vm.read32(0x2001_2A08), 123);
    // (10+20+30+40-10-20+5+15) * 4 / 2 = 90 * 2 = 180
    assert_eq!(vm.read32(0x2001_2A0C), 180);
    // VOICE_OSC after svf_scan: [20, 40, 60, ...]; BUS_L[0]+BUS_S[1]+PREV_Y[2] = 20+40+60 = 120
    assert_eq!(vm.read32(0x2001_2A10), 120);
}
