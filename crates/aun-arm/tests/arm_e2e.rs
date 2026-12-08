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

        // Verify RP2350 PICOBIN IMAGE_DEF marker is present within first 4 KiB of Flash.
        let bin = &out.resident_bin;
        assert!(bin.len() > 280);
        assert!(
            bin[..bin.len().min(4096)]
                .windows(4)
                .any(|w| w == 0xFFFF_DED3u32.to_le_bytes()),
            "missing RP2350 PICOBIN IMAGE_DEF marker in first 4 KiB"
        );
        // Verify UF2 output has RP2350 ARM-S family ID.
        let uf2 = out.uf2_bytes.as_ref().expect("uf2_bytes");
        assert_eq!(uf2.len() % 512, 0);
        assert_eq!(
            u32::from_le_bytes(uf2[28..32].try_into().unwrap()),
            aun_link::Uf2Config::RP2350_ARM_S.family_id
        );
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
    let _ = vm.run(100_000);
    // Verify LED GPIO25 OE + initial toggle and fire 2 timer IRQs.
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
            >= 2,
        "expected SIO GPIO_OUT_XOR toggles from SRAM ISR"
    );
}
