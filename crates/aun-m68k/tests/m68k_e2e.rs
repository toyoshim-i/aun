mod support;

use aun_m68k::{CompileOptions, compile_m68k};
use support::m68k_vm::{M68kVm, StopReason};

#[test]
fn m68k_e2e_hw_mul_div_be_tables_bcd_and_vblank_irq() {
    let src = r#"
        target md_board : m68k {
            space Rom @ 0x000000..0x03FFFF;
            space Ram @ 0xFF0000..0xFFF7FF;
            stack Ssp @ 0xFFF800..0xFFFFFE;

            interrupt_controller MdInt {
                disable => asm!("ori.w #$0700, sr");
                enable  => asm!("andi.w #$F8FF, sr");
                source VBlank @ vector(0x0078);
            }
        }

        const PAL: [u16; 4] = [0x0E00u16, 0x00E0u16, 0x000Eu16, 0x0EEEu16];
        volatile static mut VDP_DATA: u16 @ 0xC00000;
        static mut IRQ_COUNT: u8 @ 0xFF0400;
        static mut OUT: [u16; 4] @ 0xFF0500;

        #[interrupt(VBlank)]
        fn on_vblank() {
            IRQ_COUNT = IRQ_COUNT +% 1u8;
        }

        pub fn main() {
            // Hardware MULU.W & DIVU.W
            let a: u16 = 300u16;
            let b: u16 = 7u16;
            OUT[0] = a *% b; // 2100
            OUT[1] = (a *% b) / 10u16; // 210
            // Big-endian ROM u16 table + VDP word write
            let c: u16 = PAL[1]; // 0x00E0
            VDP_DATA = c;
            OUT[2] = c;
            // Portable BCD<4>
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            OUT[3] = sc as u16; // 1012
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile m68k");
    let mut opts = CompileOptions::release();
    opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN M68K E2E"));
    let out = compile_m68k(&prog, opts).expect("compile m68k");
    let md = out.md_rom.as_ref().expect("md_rom");
    assert_eq!(md.len(), 65536);

    let mut vm = M68kVm::new();
    vm.load_rom(md).expect("load md rom");
    let stop = vm.run(100_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)));
    assert_eq!(vm.read16(0xFF0500), 2100);
    assert_eq!(vm.read16(0xFF0502), 210);
    assert_eq!(vm.read16(0xFF0504), 0x00E0);
    assert_eq!(vm.read16(0xFF0506), 1012);
    assert!(
        vm.vdp_writes
            .iter()
            .any(|&(a, v, sz)| a == 0xC00000 && v == 0x00E0 && sz == 2)
    );

    // Unmask IRQs and fire Level 6 (VBlank) autovector.
    vm.sr &= !0x0700;
    vm.trigger_irq(6);
    let _ = vm.run(10_000);
    assert_eq!(vm.read8(0xFF0400), 1);
}

#[test]
fn m68k_e2e_example_megadrive_boots_inits_vdp_psg_and_scrolls_over_vblank() {
    let src = include_str!("../../../examples/megadrive.aun");
    let prog = aun_front::compile_str(0, src).expect("front-end compile megadrive.aun");
    let mut opts = CompileOptions::release();
    opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN MEGADRIVE"));
    let out = compile_m68k(&prog, opts).expect("compile megadrive.aun");
    let md = out.md_rom.as_ref().expect("md_rom");
    assert_eq!(md.len(), 65536);
    assert_eq!(&md[0x100..0x110], b"SEGA MEGA DRIVE ");

    let mut vm = M68kVm::new();
    vm.load_rom(md).expect("load megadrive.md");
    let _ = vm.run(500_000);

    // Verify VDP reg + CRAM + VRAM Plane A uploads and PSG init writes.
    assert!(
        vm.vdp_writes.len() > 2000,
        "expected VDP uploads, got {}",
        vm.vdp_writes.len()
    );
    assert!(vm.psg_writes.contains(&0x92));

    // Fire 3 VBlank (Level 6) IRQs and verify HScroll + PSG note writes occur.
    let before = vm.psg_writes.len();
    for _ in 0..3 {
        vm.trigger_irq(6);
        let _ = vm.run(20_000);
    }
    assert!(
        vm.psg_writes.len() > before,
        "expected PSG note write on VBlank frame (sr=0x{:04X}, pc=0x{:06X}, vflag={}, tag={}, psg={:?})",
        vm.sr,
        vm.pc,
        vm.read8(0xFF0000),
        vm.read8(0xFF0002),
        vm.psg_writes,
    );
}

#[test]
fn m68k_e2e_saturating_arith_large_and_3byte_returns_and_check() {
    let src = r#"
        target md_board : m68k {
            space Rom @ 0x000000..0x03FFFF;
            space Ram @ 0xFF0000..0xFFF7FF;
            stack Ssp @ 0xFFF800..0xFFFFFE;
        }

        struct Tri { a: u8, b: u8, c: u8 }
        struct Big6 { a: u16, b: u16, c: u16 }

        static mut OUT: [u8; 16] @ 0xFF0600;

        fn make_tri(x: u8) -> Tri {
            Tri { a: x, b: x +% 1u8, c: x +% 2u8 }
        }

        fn make_big(x: u16) -> Big6 {
            Big6 { a: x, b: x +% 0x0100u16, c: x +% 0x0200u16 }
        }

        pub fn main() {
            let s1: u8 = 250u8 +| 20u8;      // 255
            let s2: u8 = 5u8 -| 20u8;        // 0
            let s3: u8 = 20u8 *| 20u8;       // 255
            let s4: i8 = 100i8 +| 50i8;      // 127
            let s5: i8 = -100i8 -| 50i8;     // -128
            OUT[0] = s1;
            OUT[1] = s2;
            OUT[2] = s3;
            OUT[3] = s4 as u8;
            OUT[4] = s5 as u8;

            let t: Tri = make_tri(0x30u8);
            OUT[5] = t.a;
            OUT[6] = t.b;
            OUT[7] = t.c;

            let b: Big6 = make_big(0x1234u16);
            OUT[8] = (b.a >> 8u16) as u8;
            OUT[9] = (b.a & 0xFFu16) as u8;
            OUT[10] = (b.b >> 8u16) as u8;
            OUT[11] = (b.b & 0xFFu16) as u8;
            OUT[12] = (b.c >> 8u16) as u8;
            OUT[13] = (b.c & 0xFFu16) as u8;

            assert!(s1 == 255u8);
            OUT[14] = 0xAAu8;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile m68k");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN M68K P3A"));
        let out = compile_m68k(&prog, opts).expect("compile m68k");
        let md = out.md_rom.as_ref().expect("md_rom");
        let mut vm = M68kVm::new();
        vm.load_rom(md).expect("load md rom");
        let stop = vm.run(100_000);
        assert!(matches!(stop, StopReason::HaltLoop(_)), "release={release}");
        assert_eq!(vm.read8(0xFF0600), 255, "release={release}");
        assert_eq!(vm.read8(0xFF0601), 0, "release={release}");
        assert_eq!(vm.read8(0xFF0602), 255, "release={release}");
        assert_eq!(vm.read8(0xFF0603), 127, "release={release}");
        assert_eq!(vm.read8(0xFF0604), 0x80, "release={release}");
        assert_eq!(vm.read8(0xFF0605), 0x30, "release={release}");
        assert_eq!(vm.read8(0xFF0606), 0x31, "release={release}");
        assert_eq!(vm.read8(0xFF0607), 0x32, "release={release}");
        assert_eq!(vm.read8(0xFF0608), 0x12, "release={release}");
        assert_eq!(vm.read8(0xFF0609), 0x34, "release={release}");
        assert_eq!(vm.read8(0xFF060A), 0x13, "release={release}");
        assert_eq!(vm.read8(0xFF060B), 0x34, "release={release}");
        assert_eq!(vm.read8(0xFF060C), 0x14, "release={release}");
        assert_eq!(vm.read8(0xFF060D), 0x34, "release={release}");
        assert_eq!(vm.read8(0xFF060E), 0xAA, "release={release}");
    }
}

#[test]
fn m68k_rejects_isr_shared_helper_frame() {
    let src = r#"
        target md_board : m68k {
            space Rom @ 0x000000..0x03FFFF;
            space Ram @ 0xFF0000..0xFFF7FF;
            stack Ssp @ 0xFFF800..0xFFFFFE;
            interrupt_controller MdInt {
                disable => asm!("ori.w #$0700, sr");
                enable  => asm!("andi.w #$F8FF, sr");
                source VBlank @ vector(0x0078);
            }
        }
        static mut G: u8 @ 0xFF0400;
        fn shared(x: u8) -> u8 { x +% 1u8 }
        #[interrupt(VBlank)]
        fn on_vblank() { G = shared(G); }
        pub fn main() { G = shared(G); }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let err = compile_m68k(&prog, CompileOptions::debug())
        .expect_err("shared main+ISR helper must be rejected");
    assert!(err.contains("shared"), "unexpected error: {err}");
}

#[test]
fn m68k_e2e_negative_const_32bit_mul_div_be_struct_and_odd_field() {
    let src = r#"
        target md_board : m68k {
            space Rom @ 0x000000..0x03FFFF;
            space Ram @ 0xFF0000..0xFFF7FF;
            stack Ssp @ 0xFFF800..0xFFFFFE;
        }

        struct OddPair { tag: u8, val: u16 }
        const PAIR: OddPair = OddPair { tag: 0x5Au8, val: 0x1234u16 };

        static mut OUT32: [u32; 6] @ 0xFF0700;
        static mut OUT16: [u16; 2] @ 0xFF0720;

        pub fn main() {
            // Negative constants (previously overflowed M68k asm hex parser)
            let neg_s: i32 = -123456i32;
            OUT32[0] = neg_s as u32;

            // Full 32-bit unsigned mul / div / rem (> 16-bit operands)
            let a: u32 = 70000u32;
            let b: u32 = 3u32;
            let prod: u32 = a *% b;            // 210000
            let q: u32 = (prod +% 7u32) / 1000u32; // 210
            let r: u32 = (prod +% 7u32) % 1000u32; // 7
            OUT32[1] = prod;
            OUT32[2] = q;
            OUT32[3] = r;

            // Full 32-bit signed div / rem
            let sn: i32 = -210007i32;
            OUT32[4] = (sn / 1000i32) as u32;  // -210
            OUT32[5] = (sn % 1000i32) as u32;  // -7

            // Big-endian const struct + odd-offset u16 field read
            OUT16[0] = PAIR.tag as u16;
            OUT16[1] = PAIR.val;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile m68k");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN M68K P3C"));
        let out = compile_m68k(&prog, opts).expect("compile m68k");
        let md = out.md_rom.as_ref().expect("md_rom");
        let mut vm = M68kVm::new();
        vm.load_rom(md).expect("load md rom");
        let stop = vm.run(200_000);
        assert!(matches!(stop, StopReason::HaltLoop(_)), "release={release}");
        let read32 = |vm: &M68kVm, addr: u32| -> u32 {
            ((vm.read16(addr) as u32) << 16) | (vm.read16(addr + 2) as u32)
        };
        assert_eq!(
            read32(&vm, 0xFF0700),
            (-123456i32) as u32,
            "release={release}"
        );
        assert_eq!(read32(&vm, 0xFF0704), 210_000, "release={release}");
        assert_eq!(read32(&vm, 0xFF0708), 210, "release={release}");
        assert_eq!(read32(&vm, 0xFF070C), 7, "release={release}");
        assert_eq!(read32(&vm, 0xFF0710), (-210i32) as u32, "release={release}");
        assert_eq!(read32(&vm, 0xFF0714), (-7i32) as u32, "release={release}");
        assert_eq!(vm.read16(0xFF0720), 0x005A, "release={release}");
        assert_eq!(vm.read16(0xFF0722), 0x1234, "release={release}");
    }
}

#[test]
fn m68k_e2e_issue700_memset_coalesced_zero_and_nonzero_fill() {
    let src = r#"
        target md : m68k {
            space Rom @ 0x000000..0x3FFFFF;
            space Ram @ 0xFF0000..0xFFFFFF;
        }
        struct Ch {
            a: u8,
            b: u8,
            c: u16,
            d: u16,
            e: u16,
            f: u16,
            g: u16,
            tail: u8,
        }
        static mut CH: Ch @ 0xFF0800;
        static mut BUF: [u8; 16] @ 0xFF0820;

        #[inline(never)]
        fn reset_ch(ch: &mut Ch) {
            ch.a = 0u8;
            ch.b = 0u8;
            ch.c = 0u16;
            ch.d = 0u16;
            ch.e = 0u16;
            ch.f = 0u16;
            ch.g = 0u16;
        }

        pub fn main() {
            CH.a = 0x11u8;
            CH.b = 0x22u8;
            CH.c = 0x3344u16;
            CH.d = 0x5566u16;
            CH.e = 0x7788u16;
            CH.f = 0x99AAu16;
            CH.g = 0xBBCBu16;
            CH.tail = 0xEEu8;
            reset_ch(&mut CH);

            BUF[0] = 0x12u8;
            BUF[15] = 0x34u8;
            for i in 1u8..13u8 {
                BUF[i] = 0xA5u8;
            }
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile m68k");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN M68K MEMSET"));
        let out = compile_m68k(&prog, opts).expect("compile m68k");
        if release {
            assert!(
                out.asm_listing.contains("mset"),
                "expected MemSet lowering in release m68k asm:\n{}",
                out.asm_listing
            );
        }
        let md = out.md_rom.as_ref().expect("md_rom");
        let mut vm = M68kVm::new();
        vm.load_rom(md).expect("load md rom");
        let stop = vm.run(200_000);
        assert!(matches!(stop, StopReason::HaltLoop(_)), "release={release}");
        for off in 0u32..12u32 {
            assert_eq!(vm.read8(0xFF0800 + off), 0, "CH+{off} release={release}");
        }
        assert_eq!(vm.read8(0xFF0800 + 12), 0xEE, "CH.tail release={release}");
        assert_eq!(vm.read8(0xFF0820), 0x12, "BUF[0] release={release}");
        for off in 1u32..13u32 {
            assert_eq!(
                vm.read8(0xFF0820 + off),
                0xA5,
                "BUF[{off}] release={release}"
            );
        }
        assert_eq!(vm.read8(0xFF0820 + 15), 0x34, "BUF[15] release={release}");
    }
}
