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
                out.asm_listing.contains("mset") || out.asm_listing.contains("clr.l (a0)+"),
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

#[test]
fn m68k_e2e_x68k_format_x_relocation_bss_dos_iocs_and_dynamic_isr() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;

            interrupt_controller Mfp {
                disable => asm!("ori.w #$0700, sr");
                enable  => asm!("andi.w #$F8FF, sr");
                source Vdisp @ vector(0x46);
            }
        }

        const LUT: [u16; 4] = [0x1122u16, 0x3344u16, 0x5566u16, 0x7788u16];
        volatile static mut CRTC_R00: u16 @ 0xE80000;
        volatile static mut CRTC_R02: u16 @ 0xE80002;
        volatile static mut CRTC_R04: u16 @ 0xE80004;
        static mut INIT_VAL: u32 = 0xCAFE_BABEu32;
        static mut BIG_BSS: [u8; 32768];
        #[owned_by(Vdisp)]
        static mut VDISP_TICKS: u32 = 0u32;
        static mut BARE_TICKS: u32 = 0u32;

        #[interrupt(Vdisp)]
        fn on_vdisp() {
            VDISP_TICKS = VDISP_TICKS +% 1u32;
            CRTC_R02 = VDISP_TICKS as u16;
        }

        #[interrupt]
        fn on_timer() {
            BARE_TICKS = BARE_TICKS +% 10u32;
            CRTC_R04 = BARE_TICKS as u16;
        }

        fn iocs_crtmod(mode: i32) -> i32 {
            let mut ret: i32 = 0;
            unsafe {
                asm!("trap #15",
                     in("d0") 0x10i32,
                     in("d1") mode,
                     out("d0") ret,
                     clobbers(a0, d1));
            }
            ret
        }

        fn dos_intvcs(vec: u16, handler: u32) -> u32 {
            let mut old: u32 = 0u32;
            unsafe {
                asm!("move.l d2, -(sp)\nmove.w d1, -(sp)\n.word $FF25\naddq.l #6, sp",
                     in("d1") vec,
                     in("d2") handler,
                     out("d0") old,
                     clobbers(d1, d2));
            }
            old
        }

        pub fn main() -> u16 {
            // Verify .bss zero-initialization and .data initialization.
            if BIG_BSS[0u16] != 0u8 || BIG_BSS[32767u16] != 0u8 {
                return 90u16;
            }
            if INIT_VAL != 0xCAFE_BABEu32 {
                return 91u16;
            }
            // Verify ROM table read & fixed MMIO write (must stay at $E80000, unrelocated).
            CRTC_R00 = LUT[2u8];
            // Verify IOCS TRAP #15 register I/O.
            let mode_res: i32 = iocs_crtmod(0x000Ci32);
            if mode_res != 0x0010_000Ci32 {
                return 92u16;
            }
            // Install both named #[interrupt(Vdisp)] and bare #[interrupt] dynamically via DOS _INTVCS.
            let h_vdisp: fn() = on_vdisp;
            let h_timer: fn() = on_timer;
            let _ = dos_intvcs(0x0046u16, h_vdisp.addr());
            let _ = dos_intvcs(0x0045u16, h_timer.addr());
            // Write into .bss and verify.
            BIG_BSS[1000u16] = 0x5Au8;
            if BIG_BSS[1000u16] != 0x5Au8 {
                return 93u16;
            }
            42u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile x68000");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile x68000 .X");
    let x = out.x68k_x.as_ref().expect("x68k_x executable");

    // Verify 68060-safe clean ISA (no MOVEP, no bare-metal vector table / SR lock at startup).
    assert!(
        !out.asm_listing.to_ascii_uppercase().contains("MOVEP"),
        "must not emit MOVEP (unimplemented on 68060)"
    );
    assert!(
        !out.asm_listing.contains("__aun_irq6:"),
        "--format x must not emit static Mega Drive autovector wrappers"
    );
    // Verify .X file size does NOT include the 32 KiB BSS array!
    assert!(
        x.len() < 8192,
        "Human68k .X file ({} B) should not store 32 KiB zero-initialized BSS",
        x.len()
    );

    // Load and execute the exact same .X binary at TWO completely different runtime load bases!
    for load_base in [0x0004_2000u32, 0x000A_8000u32] {
        let mut vm = M68kVm::new();
        let hdr = vm
            .load_x68k_x(x, load_base)
            .expect("load & relocate Human68k .X");
        assert!(
            hdr.bss_size >= 32768,
            "expected >=32 KiB BSS in .X header, got {}",
            hdr.bss_size
        );
        assert_eq!(hdr.data_size, 4, "INIT_VAL (u32) should live in .data");
        assert!(hdr.reloc_size > 0, "expected non-empty relocation table");

        let stop = vm.run(2_000_000);
        assert_eq!(
            stop,
            StopReason::DosExit(42),
            "load_base=0x{load_base:08X} asm:\n{}",
            out.asm_listing
        );
        // Fixed MMIO write hit exact $00E80000 with LUT[2] = 0x5566 (NOT relocated!).
        assert!(
            vm.x68k_mmio_writes
                .iter()
                .any(|&(a, v, sz)| a == 0xE80000 && v == 0x5566 && sz == 2),
            "expected unrelocated CRTC MMIO write to 0xE80000, got {:?}",
            vm.x68k_mmio_writes
        );
        // IOCS TRAP #15 received exact d0=0x10, d1=0x0C.
        assert_eq!(vm.x68k_iocs_calls, vec![(0x10, 0x0C)]);
        // DOS _INTVCS installed both relocated ISR addresses.
        let expected_vdisp = load_base + out.symbols["__fn_on_vdisp"];
        let expected_timer = load_base + out.symbols["__fn_on_timer"];
        assert_eq!(vm.x68k_vectors.get(&0x46), Some(&expected_vdisp));
        assert_eq!(vm.x68k_vectors.get(&0x45), Some(&expected_timer));

        // Fire both dynamically installed RTE ISRs and verify register preservation + execution!
        let saved_d = [
            0x1111_1111,
            0x2222_2222,
            0x3333_3333,
            0x4444_4444,
            0x5555_5555,
            0x6666_6666,
            0x7777_7777,
            0x8888_8888,
        ];
        vm.d = saved_d;
        let saved_a = vm.a;
        vm.invoke_x68k_vector(0x46, 50_000);
        vm.invoke_x68k_vector(0x46, 50_000);
        vm.invoke_x68k_vector(0x45, 50_000);
        assert_eq!(vm.d, saved_d, "RTE ISR must preserve all D0..D7");
        assert_eq!(vm.a, saved_a, "RTE ISR must preserve all A0..A7");
        // Verify ISR bodies mutated relocated .bss counters and wrote exact values to MMIO!
        assert!(
            vm.x68k_mmio_writes.contains(&(0xE80002, 1, 2))
                && vm.x68k_mmio_writes.contains(&(0xE80002, 2, 2)),
            "expected VDISP_TICKS 1 -> 2 at 0xE80002, got {:?}",
            vm.x68k_mmio_writes
        );
        assert!(
            vm.x68k_mmio_writes.contains(&(0xE80004, 10, 2)),
            "expected BARE_TICKS == 10 at 0xE80004, got {:?}",
            vm.x68k_mmio_writes
        );
    }
}

#[test]
fn m68k_e2e_bare_interrupt_enforces_uchiguri_isr_isolation() {
    let bad_src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x0FFFFF;
        }
        static mut ACC: u32 = 0u32;
        #[inline(never)]
        fn shared_helper(x: u32) { ACC = ACC +% x; }

        #[interrupt]
        fn on_irq() { shared_helper(1u32); }

        pub fn main() {
            let h: fn() = on_irq;
            let _ = h.addr();
            shared_helper(2u32);
        }
    "#;
    let prog = aun_front::compile_str(0, bad_src).expect("front-end compile");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let err = compile_m68k(&prog, opts)
        .expect_err("non-reentrant helper shared between main and bare #[interrupt] must fail");
    assert!(
        err.contains("re-entrancy") || err.contains("ISR") || err.contains("shared"),
        "unexpected error: {err}"
    );
}

#[test]
fn m68k_e2e_issue982_struct_zero_init_memset_in_release_md_and_x() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x0FFFFF;
        }
        struct Regs {
            a: u8,
            x: u8,
            y: u8,
            sp: u8,
            pc: u16,
            flags: [u8; 11],
        }
        static mut CPU: Regs;

        #[inline(never)]
        fn init_cpu() {
            CPU = Regs { a: 0u8, x: 0u8, y: 0u8, sp: 0u8, pc: 0u16, flags: [0u8; 11] };
        }

        pub fn main() -> u16 {
            CPU.a = 0x77u8;
            CPU.flags[10u8] = 0x99u8;
            init_cpu();
            if CPU.a != 0u8 || CPU.flags[10u8] != 0u8 {
                return 1u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #982");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #982 .X in release mode");
    assert!(
        out.asm_listing.contains("mset") || out.asm_listing.contains("clr.l (a0)+"),
        "expected IrInst::MemSet lowering for 17-byte struct zero-init:\n{}",
        out.asm_listing
    );
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x0005_0000)
        .expect("load .X");
    assert_eq!(vm.run(200_000), StopReason::DosExit(0));
}

#[test]
fn m68k_e2e_issue983_64kib_and_larger_globals_do_not_clamp_in_layout() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }
        static mut MAIN_RAM: [u8; 65536];
        static mut AUX_RAM: [u8; 65536];

        pub fn main() -> u16 {
            MAIN_RAM[65535u32] = 0xAAu8;
            AUX_RAM[0u32] = 0x55u8;
            AUX_RAM[65535u32] = 0x77u8;
            if MAIN_RAM[65535u32] != 0xAAu8 || AUX_RAM[0u32] != 0x55u8 || AUX_RAM[65535u32] != 0x77u8 {
                return 1u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile 128KiB m68k");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile 128KiB .X");
    let x = out.x68k_x.as_ref().expect("x68k_x");
    assert!(
        x.len() < 4096,
        "128 KiB BSS must not bloat .X ({} B)",
        x.len()
    );
    let mut vm = M68kVm::new();
    let hdr = vm.load_x68k_x(x, 0x0004_0000).expect("load 128KiB .X");
    assert!(
        hdr.bss_size >= 131_072,
        "expected >=128 KiB BSS (not u16-clamped 65535), got {}",
        hdr.bss_size
    );
    assert_eq!(vm.run(5_000_000), StopReason::DosExit(0));
}

#[test]
fn m68k_e2e_relaxes_out_of_range_branches_in_relocated_x68k_exec() {
    // Exercise both taken and not-taken paths of a conditional branch spanning >36 KiB
    // inside a relocated Human68k `.X` executable, plus propagation of the performance warning.
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }

        #[inline(never)]
        fn far_branch(flag: u8) -> u16 {
            let mut acc: u16 = 10u16;
            if flag == 0u8 {
                acc = acc + 5u16;
            } else {
                unsafe {
                    asm!("bra.w __skip_pad\n.res 36000\n__skip_pad:");
                }
                acc = acc + 20u16;
            }
            acc
        }

        pub fn main() -> u16 {
            let a: u16 = far_branch(0u8);
            let b: u16 = far_branch(1u8);
            if a != 15u16 || b != 30u16 {
                return 1u16;
            }
            0u16
        }
    "#;
    let mut prog = aun_front::compile_str(0, src).expect("front-end compile far branch");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile relaxed .X");
    assert!(
        !out.warnings.is_empty() && out.warnings[0].contains("relaxed"),
        "expected branch relaxation warning, got: {:?}",
        out.warnings
    );

    // Also verify TargetBackend::build forwards warnings to BuildArtifacts::warnings.
    let mut bopts = aun_ir::backend::BuildOptions::release("far_branch");
    bopts.output_format = Some(aun_ir::backend::OutputFormat::X);
    let artifacts =
        aun_ir::backend::TargetBackend::build(&aun_m68k::M68kBackend, &mut prog, &bopts)
            .expect("TargetBackend::build");
    assert!(
        !artifacts.warnings.is_empty() && artifacts.warnings[0].contains("relaxed"),
        "expected BuildArtifacts::warnings to contain relaxation warning, got: {:?}",
        artifacts.warnings
    );

    // Load at two different non-zero base addresses to verify 32-bit relocations on relaxed JMPs.
    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0003_4000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load relaxed .X");
        assert_eq!(
            vm.run(5_000_000),
            StopReason::DosExit(0),
            "relaxed branches failed at load_base=0x{load_base:08X}"
        );
    }
}

#[test]
fn m68k_e2e_issue986_dense_u8_match_151_arm_jump_table_in_relocated_x68k() {
    // Generate a realistic 151-opcode dense `u8` match (like a 6502 CPU interpreter) spanning
    // 0x00..=0xFE with sparse holes, shared OR-pattern arms, constant reuse across arms (GVN),
    // and stateful side effects, plus a second non-zero-min_v switch (0x20..=0x2F).
    let mut arms_src = String::new();
    let mut expected_151 = [0u16; 256];
    let mut expected_state: u16 = 0;
    let mut active_count = 0usize;
    for op in 0u16..=255u16 {
        // Select 151 active opcodes across 0x00..=0xFE (151 * 2 = 302 >= 255).
        let is_active = op == 254 || (op % 5 != 3 && active_count < 150);
        if is_active {
            active_count += 1;
            let delta = (op * 7 + 3) & 0xFF;
            let res = delta.wrapping_add(op & 3);
            expected_151[op as usize] = res;
            expected_state = expected_state.wrapping_add(res);
            use std::fmt::Write;
            let _ = writeln!(
                arms_src,
                "                0x{op:02X}u8 => {{ STATE = STATE +% {delta}u16 +% ((op & 3u8) as u16); return {delta}u16 +% ((op & 3u8) as u16); }}"
            );
        } else {
            expected_151[op as usize] = 0xBEEFu16;
            expected_state = expected_state.wrapping_add(1);
        }
    }
    assert_eq!(active_count, 151);

    let expected_tbl: String = expected_151
        .iter()
        .map(|v| format!("0x{v:04X}u16"))
        .collect::<Vec<_>>()
        .join(", ");

    let src = format!(
        r#"
        target x68000 : m68k {{
            space Ram @ 0x000000..0x1FFFFF;
        }}

        static EXPECTED_151: [u16; 256] = [{expected_tbl}];
        static mut STATE: u16 = 0u16;

        #[inline(never)]
        fn decode_151(op: u8) -> u16 {{
            match op {{
{arms_src}                _ => {{
                    STATE = STATE +% 1u16;
                    0xBEEFu16
                }}
            }}
        }}

        #[inline(never)]
        fn decode_offset(op: u8) -> u16 {{
            match op {{
                0x20u8 => 10u16,
                0x21u8 => 20u16,
                0x22u8 | 0x24u8 => 30u16,
                0x25u8 => 40u16,
                0x26u8 => 50u16,
                0x28u8 => 60u16,
                0x29u8 => 70u16,
                0x2Au8 => 80u16,
                _ => 999u16,
            }}
        }}

        pub fn main() -> u16 {{
            STATE = 0u16;
            let mut i: u16 = 0u16;
            while i < 256u16 {{
                let v: u8 = i as u8;
                if decode_151(v) != EXPECTED_151[i as u32] {{
                    return 1u16 +% i;
                }}
                let got: u16 = decode_offset(v);
                let exp: u16 = if v == 0x20u8 {{ 10u16 }}
                    else if v == 0x21u8 {{ 20u16 }}
                    else if v == 0x22u8 || v == 0x24u8 {{ 30u16 }}
                    else if v == 0x25u8 {{ 40u16 }}
                    else if v == 0x26u8 {{ 50u16 }}
                    else if v == 0x28u8 {{ 60u16 }}
                    else if v == 0x29u8 {{ 70u16 }}
                    else if v == 0x2Au8 {{ 80u16 }}
                    else {{ 999u16 }};
                if got != exp {{
                    return 0x0500u16 +% i;
                }}
                i = i +% 1u16;
            }}
            if STATE != 0x{expected_state:04X}u16 {{
                return 0x0999u16;
            }}
            0u16
        }}
        "#
    );

    let prog = aun_front::compile_str(0, &src).expect("front-end compile 151-arm match");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts)
            .unwrap_or_else(|e| panic!("compile #986 (release={release}): {e}"));

        // Verify decode_151, decode_offset (and even the dense else-if chain in main)
        // lowered via O(1) 16-bit jump tables instead of linear compare chains.
        let dec151_start = out
            .asm_listing
            .find("__fn_decode_151:")
            .expect("__fn_decode_151 label");
        let decoff_start = out
            .asm_listing
            .find("__fn_decode_offset:")
            .expect("__fn_decode_offset label");
        let main_start = out.asm_listing.find("\nmain:\n").expect("main label");
        let dec151_asm = &out.asm_listing[dec151_start..decoff_start];
        let decoff_asm = &out.asm_listing[decoff_start..main_start];
        assert!(
            dec151_asm.contains("move.w (a0, d0.w), d0")
                && dec151_asm.contains("__swtbl_")
                && !dec151_asm.contains("bhi "),
            "expected O(1) jump table in decode_151 (release={release})"
        );
        assert!(
            decoff_asm.contains("move.w (a0, d0.w), d0")
                && decoff_asm.contains("subi.w #$0020, d0")
                && decoff_asm.contains("cmpi.w #$000A, d0")
                && !decoff_asm.contains("bcs "),
            "expected biased O(1) jump table in decode_offset (release={release})"
        );

        let x = out.x68k_x.as_ref().expect("x68k_x");
        for load_base in [0x0001_0000u32, 0x0003_8000u32] {
            let mut vm = M68kVm::new();
            vm.load_x68k_x(x, load_base)
                .expect("load 151-arm switch .X");
            assert_eq!(
                vm.run(20_000_000),
                StopReason::DosExit(0),
                "151-arm jump table failed (release={release}, load_base=0x{load_base:08X})"
            );
        }
    }
}

#[test]
fn m68k_e2e_fixed_point_bool_cast_large_index_and_u32_div() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }

        struct Tri { a: u8, b: u8, c: u8 }

        static mut BIG_U16: [u16; 70000] = [0u16; 70000];
        static mut BIG_TRI: [Tri; 70000] = [Tri { a: 0u8, b: 0u8, c: 0u8 }; 70000];

        #[inline(never)]
        fn check_fixed_16(a: q8_8, b: q8_8) -> i16 {
            let prod: q8_8 = a *% b;
            let quot: q8_8 = a / b;
            let pi: i16 = prod.int();
            let qi: i16 = quot.int();
            pi +% (qi *% 10i16)
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn check_fixed_trunc_16(a: q8_8, b: q8_8) -> i16 {
            let p: q8_8 = a *% b;
            p.int()
        }

        #[inline(never)]
        fn check_fixed_32(a: fixed<i32, 16>, b: fixed<i32, 16>) -> i32 {
            let prod: fixed<i32, 16> = a *% b;
            let quot: fixed<i32, 16> = a / b;
            let pi: i32 = prod.int();
            let qi: i32 = quot.int();
            pi +% (qi *% 100i32)
        }

        #[inline(never)]
        #[fixed_rounding(trunc)]
        fn check_fixed_trunc_32(a: fixed<i32, 16>, b: fixed<i32, 16>) -> i32 {
            let p: fixed<i32, 16> = a *% b;
            p.int()
        }

        #[inline(never)]
        fn check_bool_casts(x16: u16, x32: u32, z: u16) -> u16 {
            let b1: bool = x16 as bool;
            let b2: bool = x32 as bool;
            let b3: bool = z as bool;
            let mut acc: u16 = 0u16;
            if b1 { acc = acc +% 1u16; }
            if b2 { acc = acc +% 2u16; }
            if !b3 { acc = acc +% 4u16; }
            acc
        }

        #[inline(never)]
        fn check_large_indices(i: u32) -> u16 {
            BIG_U16[i] = 0x5A3Cu16;
            BIG_TRI[i].a = 0x11u8;
            BIG_TRI[i].b = 0x22u8;
            BIG_TRI[i].c = 0x33u8;
            let v: u16 = BIG_U16[i];
            let s: u16 = (BIG_TRI[i].a as u16) +% (BIG_TRI[i].b as u16) +% (BIG_TRI[i].c as u16);
            if v == 0x5A3Cu16 && s == 0x66u16 { 1u16 } else { 0u16 }
        }

        #[inline(never)]
        fn check_u32_high_div(a: u32, b: u32) -> u32 {
            (a / b) +% (a % b)
        }

        pub fn main() -> u16 {
            // 1. q8_8: a = -3.5 (-896), b = 1.5 (384)
            //    prod = -5.25 -> .int() = -6 (arithmetic floor >> 8)
            //    quot = -3.5 / 1.5 = -2.333... (-597) -> .int() = -3
            let a8: q8_8 = (-7i16 as q8_8) / (2i16 as q8_8);
            let b8: q8_8 = (3i16 as q8_8) / (2i16 as q8_8);
            if a8.int() != -4i16 { return 1u16; }
            if b8.int() != 1i16 { return 2u16; }
            if check_fixed_16(a8, b8) != -36i16 { return 3u16; }

            // 1b. MulFixedTrunc on q8_8: (-1/256) * (1/256) -> trunc = 0, floor = -1
            let eps_neg8: q8_8 = ((-1i16 as q8_8) / (16i16 as q8_8)) / (16i16 as q8_8);
            let eps_pos8: q8_8 = ((1i16 as q8_8) / (16i16 as q8_8)) / (16i16 as q8_8);
            if check_fixed_trunc_16(eps_neg8, eps_pos8) != 0i16 { return 11u16; }

            // 2. Fixed <-> Fixed and Fixed <-> Int casts
            let up: fixed<i32, 16> = a8 as fixed<i32, 16>;
            if up.int() != -4i32 { return 4u16; }
            let back: q8_8 = up as q8_8;
            if back.int() != -4i16 { return 5u16; }

            // 3. fixed<i32, 16>: a = -5.5, b = 2.0 -> prod = -11.0 (-11), quot = -2.75 (-3)
            let a16: fixed<i32, 16> = (-11i32 as fixed<i32, 16>) / (2i32 as fixed<i32, 16>);
            let b16: fixed<i32, 16> = 2i32 as fixed<i32, 16>;
            if check_fixed_32(a16, b16) != -311i32 { return 6u16; }

            // 4. Negative tiny fixed<i32, 16> floor vs trunc multiply
            let neg_tiny: fixed<i32, 16> = (-1i32 as fixed<i32, 16>) / (4i32 as fixed<i32, 16>); // -0.25
            let pos_tiny: fixed<i32, 16> = (1i32 as fixed<i32, 16>) / (2i32 as fixed<i32, 16>);  // +0.5
            let floor_p: fixed<i32, 16> = neg_tiny *% pos_tiny; // -0.125 -> .int() = -1
            if floor_p.int() != -1i32 { return 7u16; }
            let tiny_neg32: fixed<i32, 16> = ((-1i32 as fixed<i32, 16>) / (256i32 as fixed<i32, 16>)) / (256i32 as fixed<i32, 16>);
            let tiny_pos32: fixed<i32, 16> = ((1i32 as fixed<i32, 16>) / (256i32 as fixed<i32, 16>)) / (256i32 as fixed<i32, 16>);
            if check_fixed_trunc_32(tiny_neg32, tiny_pos32) != 0i32 { return 12u16; }
            let floor_tiny32: fixed<i32, 16> = tiny_neg32 *% tiny_pos32;
            if floor_tiny32.int() != -1i32 { return 13u16; }

            // 5. Non-zero high-byte values cast to bool must normalize to true (1)
            if check_bool_casts(0x1200u16, 0x0001_0000u32, 0u16) != 7u16 { return 8u16; }

            // 6. 32-bit IndexAddr >= 65536 for both elem_size=2 (pow2) and elem_size=3 (non-pow2)
            if check_large_indices(66000u32) != 1u16 { return 9u16; }

            // 7. u32 division with divisor >= 0x8000_0000
            //    0xFFFF_FFFF / 0x8000_0001 = 1, rem = 0x7FFF_FFFE -> sum = 0x7FFF_FFFF
            if check_u32_high_div(0xFFFF_FFFFu32, 0x8000_0001u32) != 0x7FFF_FFFFu32 {
                return 10u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile fixed/cast/index");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts)
            .unwrap_or_else(|e| panic!("compile fixed/cast/index (release={release}): {e}"));
        let x = out.x68k_x.as_ref().expect("x68k_x");
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, 0x0001_0000).expect("load .X");
        assert_eq!(
            vm.run(5_000_000),
            StopReason::DosExit(0),
            "fixed/cast/index failed (release={release})"
        );
    }
}

#[test]
fn m68k_e2e_debug_bounds_and_overflow_traps() {
    let bounds_src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }
        static mut ARR: [u16; 4] = [10u16, 20u16, 30u16, 40u16];
        #[inline(never)]
        fn read_at(i: u16) -> u16 {
            ARR[i]
        }
        pub fn main() -> u16 {
            read_at(4u16)
        }
    "#;
    let prog = aun_front::compile_str(0, bounds_src).expect("front-end bounds");
    let mut opts = CompileOptions::debug();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile debug bounds");
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x0001_0000)
        .expect("load .X");
    assert_eq!(
        vm.run(200_000),
        StopReason::DosExit(1),
        "out-of-bounds array index must trap in debug mode"
    );

    let ovf_src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }
        #[inline(never)]
        fn add_u8(a: u8, b: u8) -> u8 {
            a + b
        }
        pub fn main() -> u16 {
            add_u8(200u8, 100u8) as u16
        }
    "#;
    let prog = aun_front::compile_str(0, ovf_src).expect("front-end overflow");
    let mut opts = CompileOptions::debug();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile debug overflow");
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x0001_0000)
        .expect("load .X");
    assert_eq!(
        vm.run(200_000),
        StopReason::DosExit(1),
        "checked u8 addition overflow must trap in debug mode"
    );
}

#[test]
fn m68k_e2e_pool_queue_delay_cycles_and_typed_fn_ptrs() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }

        struct Entity { tag: u8, hp: u16 }
        struct Event { kind: u8, arg: u16 }
        struct Big6 { a: u16, b: u16, c: u16 }

        static mut ENTITIES: Pool<Entity, 4>;
        static mut U16_Q: Queue<u16, 4>;
        static mut EV_Q: Queue<Event, 4>;

        #[inline(never)]
        fn op_add(a: u8, b: u16) -> u16 {
            (a as u16) +% b
        }

        #[inline(never)]
        fn op_mul(a: u8, b: u16) -> u16 {
            (a as u16) *% b
        }

        #[inline(never)]
        fn make_big_a(a: u8, b: u16, c: u32, d: u16, e: Event) -> Big6 {
            Big6 {
                a: (a as u16) +% b,
                b: (c as u16) +% d,
                c: (e.kind as u16) +% e.arg,
            }
        }

        #[inline(never)]
        fn make_big_b(a: u8, b: u16, c: u32, d: u16, e: Event) -> Big6 {
            Big6 {
                a: b -% (a as u16),
                b: d -% (c as u16),
                c: e.arg -% (e.kind as u16),
            }
        }

        #[inline(never)]
        fn invoke_bin(f: fn(u8, u16) -> u16, x: u8, y: u16) -> u16 {
            f(x, y)
        }

        #[inline(never)]
        fn invoke_big(
            f: fn(u8, u16, u32, u16, Event) -> Big6,
            a: u8,
            b: u16,
            c: u32,
            d: u16,
            e: Event,
        ) -> Big6 {
            f(a, b, c, d, e)
        }

        pub fn main() -> u16 {
            // 1. Pool<Entity, 4> alloc / get / get_mut / iter_mut / full / free / reuse
            let h0: Handle<Entity> = ENTITIES.alloc(Entity { tag: 1u8, hp: 100u16 });
            let h1: Handle<Entity> = ENTITIES.alloc(Entity { tag: 2u8, hp: 200u16 });
            let h2: Handle<Entity> = ENTITIES.alloc(Entity { tag: 3u8, hp: 300u16 });
            let h3: Handle<Entity> = ENTITIES.alloc(Entity { tag: 4u8, hp: 400u16 });
            let hfull: Handle<Entity> = ENTITIES.alloc(Entity { tag: 9u8, hp: 999u16 });
            if (hfull as u8) != 0xFFu8 { return 1u16; }

            for ent in ENTITIES.iter_mut() {
                ent.hp = ent.hp +% 10u16;
            }
            if ENTITIES.get(h1).hp != 210u16 { return 2u16; }
            if ENTITIES.get(h3).hp != 410u16 { return 3u16; }

            ENTITIES.free(h1);
            let h1b: Handle<Entity> = ENTITIES.alloc(Entity { tag: 5u8, hp: 555u16 });
            if (h1b as u8) == 0xFFu8 { return 4u16; }
            if ENTITIES.get(h1b).hp != 555u16 { return 5u16; }
            if ENTITIES.get(h0).hp != 110u16 || ENTITIES.get(h2).hp != 310u16 { return 6u16; }

            // 2. Scalar Queue<u16, 4> wrap-around FIFO
            if !U16_Q.is_empty() || U16_Q.len() != 0u8 { return 10u16; }
            if !U16_Q.push(0x1111u16) || !U16_Q.push(0x2222u16) || !U16_Q.push(0x3333u16) {
                return 11u16;
            }
            if U16_Q.push(0x4444u16) { return 12u16; }
            if U16_Q.is_empty() || U16_Q.len() != 3u8 { return 13u16; }
            let mut v: u16 = 0u16;
            if !U16_Q.pop(&mut v) || v != 0x1111u16 { return 14u16; }
            if !U16_Q.pop(&mut v) || v != 0x2222u16 { return 15u16; }
            if !U16_Q.push(0x4444u16) || !U16_Q.push(0x5555u16) { return 16u16; }
            if U16_Q.len() != 3u8 { return 17u16; }
            if !U16_Q.pop(&mut v) || v != 0x3333u16 { return 18u16; }
            if !U16_Q.pop(&mut v) || v != 0x4444u16 { return 19u16; }
            if !U16_Q.pop(&mut v) || v != 0x5555u16 { return 20u16; }
            if U16_Q.pop(&mut v) || !U16_Q.is_empty() { return 21u16; }

            // 3. Aggregate struct Queue<Event, 4> (odd 3-byte size!)
            if !EV_Q.push(Event { kind: 7u8, arg: 0xBEEFu16 }) { return 22u16; }
            if !EV_Q.push(Event { kind: 8u8, arg: 0xCAFEu16 }) { return 23u16; }
            let mut ev: Event = Event { kind: 0u8, arg: 0u16 };
            if !EV_Q.pop(&mut ev) || ev.kind != 7u8 || ev.arg != 0xBEEFu16 { return 24u16; }
            if !EV_Q.pop(&mut ev) || ev.kind != 8u8 || ev.arg != 0xCAFEu16 { return 25u16; }
            if !EV_Q.is_empty() { return 26u16; }

            // 4. delay_cycles (both small nop path and dbra loop path)
            delay_cycles(12u32);
            delay_cycles(200u32);

            // 5. Typed fn(...) indirect calls: 2-arg register + 5-arg register+stack+sret
            let r1: u16 = invoke_bin(op_add, 7u8, 300u16);
            let r2: u16 = invoke_bin(op_mul, 7u8, 300u16);
            if r1 != 307u16 || r2 != 2100u16 { return 30u16; }

            let ev_arg: Event = Event { kind: 5u8, arg: 1000u16 };
            let b1: Big6 = invoke_big(make_big_a, 10u8, 200u16, 30u32, 400u16, ev_arg);
            if b1.a != 210u16 || b1.b != 430u16 || b1.c != 1005u16 { return 31u16; }
            let b2: Big6 = invoke_big(make_big_b, 10u8, 200u16, 30u32, 400u16, ev_arg);
            if b2.a != 190u16 || b2.b != 370u16 || b2.c != 995u16 { return 32u16; }

            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile pool/queue/fnptr");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.x68k_exec = true;
        opts.code_origin = 0;
        let out = compile_m68k(&prog, opts)
            .unwrap_or_else(|e| panic!("compile pool/queue/fnptr (release={release}): {e}"));
        let x = out.x68k_x.as_ref().expect("x68k_x");
        for load_base in [0x0001_0000u32, 0x0002_C000u32] {
            let mut vm = M68kVm::new();
            vm.load_x68k_x(x, load_base).expect("load .X");
            assert_eq!(
                vm.run(5_000_000),
                StopReason::DosExit(0),
                "pool/queue/delay/fnptr failed (release={release}, load_base=0x{load_base:08X})"
            );
        }
    }

    // Debug use-after-free trap on PoolElemAddr
    let uaf_src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }
        struct Item { v: u16 }
        static mut ITEMS: Pool<Item, 4>;
        pub fn main() -> u16 {
            let h: Handle<Item> = ITEMS.alloc(Item { v: 42u16 });
            ITEMS.free(h);
            ITEMS.get(h).v
        }
    "#;
    let prog = aun_front::compile_str(0, uaf_src).expect("front-end uaf");
    let mut opts = CompileOptions::debug();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile debug pool uaf");
    let mut vm = M68kVm::new();
    vm.load_x68k_x(out.x68k_x.as_ref().unwrap(), 0x0001_0000)
        .expect("load .X");
    assert_eq!(
        vm.run(200_000),
        StopReason::DosExit(1),
        "Pool use-after-free must trap in debug mode"
    );
}

#[test]
fn m68k_e2e_scc_shift_fast_paths_dbra_and_hsm_jump_table() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }

        static mut ACC: u16 = 0u16;

        machine Stage {
            state S0;
            state S1;
            state S2;
            state S3;
            transitions {
                S0 -> S1;
                S1 -> S2;
                S2 -> S3;
                S3 -> S0;
            }
            on S0 { fn step(&mut self, x: u16) { ACC = ACC +% x; transit S1; } }
            on S1 { fn step(&mut self, x: u16) { ACC = ACC +% (x *% 2u16); transit S2; } }
            on S2 { fn step(&mut self, x: u16) { ACC = ACC +% (x *% 3u16); transit S3; } }
            on S3 { fn step(&mut self, x: u16) { ACC = ACC +% (x *% 4u16); transit S0; } }
        }

        static mut STAGE: Stage = Stage::new();
        static mut STAGE2: Stage = Stage::new();
        static mut BUF_A: [u8; 20] = [0u8; 20];
        static mut BUF_B: [u8; 20] = [0u8; 20];

        #[inline(never)]
        fn drive_stage(m: &mut Stage, x: u16) -> u16 {
            m.step(x);
            ACC
        }

        #[inline(never)]
        fn drive_stage_alt(m: &mut Stage, x: u16) -> u16 {
            m.step(x);
            ACC
        }

        #[inline(never)]
        fn cmp_flags(a: i16, b: i16, u: u16, v: u16) -> u8 {
            let mut m: u8 = 0u8;
            if a < b { m = m | 1u8; }
            if a <= b { m = m | 2u8; }
            if a > b { m = m | 4u8; }
            if a >= b { m = m | 8u8; }
            if u < v { m = m | 16u8; }
            if u > v { m = m | 32u8; }
            if u == v { m = m | 64u8; }
            m
        }

        #[inline(never)]
        fn shift_tests(x: u32, sx: i32, w: u16) -> u32 {
            let a: u32 = x << 16u32;
            let b: u32 = x >> 16u32;
            let c: i32 = sx >> 16i32;
            let d: u32 = x >> 12u32;
            let e: u32 = x << 27u32;
            let f: u16 = w >> 11u16;
            a +% b +% (c as u32) +% d +% e +% (f as u32)
        }

        pub fn main() -> u16 {
            // 1. Scc branchless comparisons (signed & unsigned)
            if cmp_flags(-5i16, 3i16, 10u16, 20u16) != (1u8 | 2u8 | 16u8) { return 1u16; }
            if cmp_flags(7i16, 7i16, 0x9000u16, 0x1000u16) != (2u8 | 8u8 | 32u8) { return 2u16; }
            if cmp_flags(10i16, -2i16, 42u16, 42u16) != (4u8 | 8u8 | 64u8) { return 3u16; }

            // 2. Shift fast paths (swap 16, two-step 9..16, moveq 17..31)
            //    x = 0x12345678, sx = -0x00020000 (-131072), w = 0xF800
            //    a = 0x56780000, b = 0x00001234, c = -2 (0xFFFFFFFE),
            //    d = 0x00012345, e = 0xC0000000, f = 0x001F
            //    sum = 0x56780000 + 0x1234 + 0xFFFFFFFE + 0x12345 + 0xC0000000 + 0x1F = 0x16793596
            if shift_tests(0x1234_5678u32, -131072i32, 0xF800u16) != 0x1679_3596u32 {
                return 4u16;
            }

            // 3. MemSet + MemCopy via dbra loops
            BUF_A = [0x5Au8; 20];
            BUF_B = BUF_A;
            if BUF_B[0] != 0x5Au8 || BUF_B[19] != 0x5Au8 { return 5u16; }
            BUF_B = [0u8; 20];
            if BUF_B[0] != 0u8 || BUF_B[19] != 0u8 { return 6u16; }

            // 4. 4-state HSM StateDispatch via O(1) jump table
            let r0: u16 = drive_stage(&mut STAGE, 10u16); // +10 -> 10
            let r1: u16 = drive_stage(&mut STAGE, 10u16); // +20 -> 30
            let r2: u16 = drive_stage(&mut STAGE, 10u16); // +30 -> 60
            let r3: u16 = drive_stage(&mut STAGE, 10u16); // +40 -> 100
            let r4: u16 = drive_stage(&mut STAGE, 5u16);  // +5  -> 105
            let r5: u16 = drive_stage_alt(&mut STAGE2, 2u16); // +2  -> 107
            if r0 != 10u16 || r1 != 30u16 || r2 != 60u16 || r3 != 100u16 || r4 != 105u16 || r5 != 107u16 {
                return 7u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile B1");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile B1");

    // Verify Scc, swap-16, dbra, and HSM jump table are actually emitted.
    assert!(
        out.asm_listing.contains("swap d0") && out.asm_listing.contains("ext.l d0"),
        "expected swap+ext.l for 32-bit >> 16 shift"
    );
    assert!(
        out.asm_listing.contains("dbra d0,"),
        "expected dbra loop for MemSet/MemCopy"
    );
    assert!(
        out.asm_listing.contains("__sdtbl_"),
        "expected O(1) StateDispatch jump table for 4-state machine"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0003_2000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load B1 .X");
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "B1 test failed at load_base=0x{load_base:08X}\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn m68k_e2e_even_alignment_shared_helpers_and_const_div() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
        }

        struct OddPacked { pad: u8, w: u16, l: u32 }

        static mut EVEN_U32: [u32; 4] = [0u32; 4];
        static mut ODD_S: OddPacked = OddPacked { pad: 0u8, w: 0u16, l: 0u32 };
        static mut COPY_SRC: [u8; 23] = [0u8; 23];
        static mut COPY_DST: [u8; 23] = [0u8; 23];

        #[inline(never)]
        fn read_u16_ref(p: &u16) -> u16 {
            *p
        }

        #[inline(never)]
        fn write_even_u32(i: u16, j: u16, v: u32) -> u32 {
            EVEN_U32[i] = v;
            EVEN_U32[j]
        }

        #[inline(never)]
        fn const_udiv_rem(n: u32) -> u32 {
            (n / 3u32) +% (n % 7u32) +% (n / 10u32) +% (n % 10u32) +% (n / 0x8000_0001u32) +% (n / 8u32) +% (n % 8u32)
        }

        #[inline(never)]
        fn const_sdiv_rem(n: i32) -> i32 {
            (n / 3i32) +% (n / -7i32) +% (n % 10i32) +% (n % -7i32) +% (n / 4i32) +% (n / -4i32) +% (n % 4i32) +% (n % -4i32)
        }

        #[inline(never)]
        fn dyn_mul_div(a: u32, b: u32, sa: i32, sb: i32) -> u32 {
            (a *% b) +% (a / b) +% (a % b) +% ((sa / sb) as u32) +% ((sa % sb) as u32)
        }

        pub fn main() -> u16 {
            // 1. Even-aligned array u32 access + odd-aligned struct fields + &u16 ref to odd field
            if write_even_u32(2u16, 2u16, 0xCAFE_BABEu32) != 0xCAFE_BABEu32 { return 1u16; }
            ODD_S.pad = 0xAAu8;
            ODD_S.w = 0x1234u16;
            ODD_S.l = 0x89AB_CDEFu32;
            if ODD_S.w != 0x1234u16 || ODD_S.l != 0x89AB_CDEFu32 { return 2u16; }
            if read_u16_ref(&ODD_S.w) != 0x1234u16 { return 3u16; }

            // 2. Longword-accelerated even MemSet + MemCopy with odd 23-byte length (5 longs + 1 word + 1 byte)
            COPY_SRC = [0x6Du8; 23];
            COPY_DST = COPY_SRC;
            if COPY_DST[0] != 0x6Du8 || COPY_DST[20] != 0x6Du8 || COPY_DST[22] != 0x6Du8 {
                return 4u16;
            }
            COPY_DST = [0u8; 23];
            if COPY_DST[0] != 0u8 || COPY_DST[21] != 0u8 || COPY_DST[22] != 0u8 {
                return 5u16;
            }

            // 3. Unsigned 32-bit constant division/remainder (const_div::magic_u32 + pow2)
            //    n = 0xFFFF_FFFF:
            //      /3 = 0x5555_5555, %7 = 3, /10 = 429496729 (0x1999_9999), %10 = 5,
            //      /0x80000001 = 1, /8 = 0x1FFF_FFFF, %8 = 7
            //      sum = 0x55555555 + 3 + 0x19999999 + 5 + 1 + 0x1FFFFFFF + 7 = 0x8EEEEEFD
            if const_udiv_rem(0xFFFF_FFFFu32) != 0x8EEE_EEFDu32 { return 6u16; }
            //    n = 123456: /3=41152, %7=4, /10=12345, %10=6, /high=0, /8=15432, %8=0 -> 68939
            if const_udiv_rem(123456u32) != 68939u32 { return 7u16; }

            // 4. Signed 32-bit constant division/remainder (const_div::magic_i32 + signed pow2)
            //    n = -1000: /3=-333, /-7=142, %10=0, %-7=-6, /4=-250, /-4=250, %4=0, %-4=0 -> -197
            if const_sdiv_rem(-1000i32) != -197i32 { return 8u16; }
            //    n = -7: /3=-2, /-7=1, %10=-7, %-7=0, /4=-1, /-4=1, %4=-3, %-4=-3 -> -14
            if const_sdiv_rem(-7i32) != -14i32 { return 9u16; }
            //    n = 1000: /3=333, /-7=-142, %10=0, %-7=6, /4=250, /-4=-250, %4=0, %-4=0 -> 197
            if const_sdiv_rem(1000i32) != 197i32 { return 10u16; }
            //    n = -2147483648 (i32::MIN):
            //      /3 = -715827882, /-7 = 306783378, %10 = -8, %-7 = -2,
            //      /4 = -536870912, /-4 = 536870912, %4 = 0, %-4 = 0 -> -409044514
            if const_sdiv_rem(-2147483647i32 -% 1i32) != -409044514i32 { return 11u16; }

            // 5. Dynamic 32-bit mul/udiv/sdiv shared helpers
            //    a=100000, b=333 -> mul=33300000, udiv=300, urem=100
            //    sa=-100000, sb=333 -> sdiv=-300, srem=-100 -> sum = 33300000
            if dyn_mul_div(100000u32, 333u32, -100000i32, 333i32) != 33300000u32 { return 12u16; }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile B2");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile B2");

    // Verify direct aligned longword access, longword MemCopy/MemSet, shared helpers, and const_div.
    let write_even_start = out.asm_listing.find("__fn_write_even_u32:").unwrap();
    let const_udiv_start = out.asm_listing.find("__fn_const_udiv_rem:").unwrap();
    let const_sdiv_start = out.asm_listing.find("__fn_const_sdiv_rem:").unwrap();
    let dyn_start = out.asm_listing.find("__fn_dyn_mul_div:").unwrap();
    assert!(
        [
            "move.l (a0),",
            "move.l (a2),",
            "move.l (a3),",
            "move.l (a4),",
            "move.l 0(a2, d0.l),"
        ]
        .iter()
        .any(|pat| out.asm_listing[write_even_start..const_udiv_start].contains(pat)),
        "expected direct move.l (aN) for statically even u32 array load"
    );
    assert!(
        out.asm_listing[const_udiv_start..const_sdiv_start].contains("jsr __aun_mulhi_u32")
            && !out.asm_listing[const_udiv_start..const_sdiv_start].contains("jsr __aun_udiv32"),
        "expected const_div magic_u32 helper without slow __aun_udiv32"
    );
    assert!(
        out.asm_listing[const_sdiv_start..dyn_start].contains("jsr __aun_mulhi_s32")
            && !out.asm_listing[const_sdiv_start..dyn_start].contains("jsr __aun_sdiv32"),
        "expected const_div magic_i32 helper without slow __aun_sdiv32"
    );
    assert!(
        out.asm_listing.contains("__aun_mul32:")
            && out.asm_listing.contains("__aun_udiv32:")
            && out.asm_listing.contains("__aun_sdiv32:")
            && out.asm_listing.contains("move.l (a0)+, (a1)+")
            && out.asm_listing.contains("clr.l (a0)+"),
        "expected shared 32-bit helpers and longword MemCopy/MemSet"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0002_8000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load B2 .X");
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "B2 test failed at load_base=0x{load_base:08X}"
        );
    }
}

#[test]
fn m68k_e2e_a5_bss_base_direct_slot_regs_and_clobber_recovery() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        volatile static mut MMIO_OUT: u16 @ 0xE80010;
        static mut NEAR_ACC: u32 = 0u32;
        static mut ISR_COUNT: u32 = 0u32;
        static mut HUGE_PAD: [[u8; 256]; 260];
        static mut FAR_TAIL: [[u32; 64]; 260];

        #[interrupt]
        fn on_irq() {
            ISR_COUNT = ISR_COUNT +% 3u32;
            MMIO_OUT = ISR_COUNT as u16;
        }

        #[inline(never)]
        fn sum_loop(n: u32) -> u32 {
            let mut acc: u32 = 0u32;
            let mut i: u32 = 0u32;
            while i < n {
                acc = acc +% i;
                i = i +% 1u32;
            }
            acc
        }

        #[inline(never)]
        fn clobber_a5_explicit(x: u32) -> u32 {
            NEAR_ACC = x;
            unsafe {
                asm!("movea.l #$DEAD0000, a5", clobbers(a5));
            }
            NEAR_ACC +% 1u32
        }

        #[inline(never)]
        fn clobber_a5_default(x: u32) -> u32 {
            NEAR_ACC = x;
            unsafe {
                asm!("movea.l #$BEEF0000, a5");
            }
            NEAR_ACC +% 2u32
        }

        fn dos_intvcs(vec: u16, handler: u32) -> u32 {
            let mut old: u32 = 0u32;
            unsafe {
                asm!(
                    "move.l d2, -(sp)\nmove.w d1, -(sp)\n.word $FF25\naddq.l #6, sp",
                    in("d1") vec,
                    in("d2") handler,
                    out("d0") old,
                    clobbers(d1, d2)
                );
            }
            old
        }

        pub fn main() -> u16 {
            let h_irq: fn() = on_irq;
            let _ = dos_intvcs(0x0046u16, h_irq.addr());
            // 1. Hot loop kept in callee-saved registers without RAM round-trips.
            if sum_loop(100u32) != 4950u32 { return 1u16; }

            // 2. asm! that clobbers a5 (both explicit and default clobbers) reloads a5.
            if clobber_a5_explicit(40u32) != 41u32 { return 2u16; }
            if clobber_a5_default(40u32) != 42u32 { return 3u16; }

            // 3. >64 KiB .bss globals fall back cleanly to absolute addressing alongside d16(a5).
            HUGE_PAD[0u16][0u8] = 0x11u8;
            HUGE_PAD[259u16][255u8] = 0x22u8;
            FAR_TAIL[0u16][0u8] = 0x55AA_33CCu32;
            FAR_TAIL[259u16][63u8] = 0x7788_99AAu32;
            if HUGE_PAD[0u16][0u8] != 0x11u8
                || HUGE_PAD[259u16][255u8] != 0x22u8
                || FAR_TAIL[0u16][0u8] != 0x55AA_33CCu32
                || FAR_TAIL[259u16][63u8] != 0x7788_99AAu32
            {
                return 4u16;
            }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile C1");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile C1");

    // Verify a5 base setup, base-relative d16(a5) addressing, and in-place register loop.
    assert!(
        out.asm_listing.contains("lea __aun_bss_base+$00008000, a5")
            && out.asm_listing.contains("(a5)"),
        "expected a5 base setup and d16(a5) addressing"
    );
    let sum_start = out.asm_listing.find("__fn_sum_loop:").unwrap();
    let sum_end = out.asm_listing.find("__fn_clobber_a5_explicit:").unwrap();
    let sum_asm = &out.asm_listing[sum_start..sum_end];
    assert!(
        sum_asm.contains("addq.l #1, d") && !sum_asm.contains("__aun_bss_base"),
        "expected in-place addq.l #1 on callee-saved loop counter with d16(a5) frame:\n{sum_asm}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0003_2000u32] {
        let mut vm = M68kVm::new();
        let hdr = vm.load_x68k_x(x, load_base).expect("load C1 .X");
        // Most near .bss accesses use d16(a5), keeping .X relocations tiny.
        assert!(
            hdr.reloc_size <= 40,
            "expected compact .X reloc table with a5-relative .bss, got {} bytes",
            hdr.reloc_size
        );
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "C1 test failed at load_base=0x{load_base:08X}"
        );
        // Corrupt a5 before invoking the RTE ISR and verify ISR reloads a5 AND restores caller a5!
        vm.a[5] = 0xDEAD_BEEF;
        let saved_a = vm.a;
        vm.invoke_x68k_vector(0x46, 50_000);
        vm.invoke_x68k_vector(0x46, 50_000);
        assert_eq!(vm.a, saved_a, "RTE ISR must restore corrupted caller a5");
        assert!(
            vm.x68k_mmio_writes.contains(&(0xE80010, 3, 2))
                && vm.x68k_mmio_writes.contains(&(0xE80010, 6, 2)),
            "expected ISR to reload a5 and update ISR_COUNT 3 -> 6, got {:?}",
            vm.x68k_mmio_writes
        );
    }
}

#[test]
fn m68k_e2e_intra_regalloc_reg_abi_and_peephole() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        struct Vec3 { x: u32, y: u32, z: u32 }
        struct BigPayload { bytes: [u8; 20] }

        static mut VEC: Vec3 = Vec3 { x: 0u32, y: 0u32, z: 0u32 };
        static mut CB_TABLE: [fn(u32, u16, u8) -> u32; 2];

        #[inline(never)]
        fn mix3(a: u32, b: u16, c: u8) -> u32 {
            a +% (b as u32) +% (c as u32)
        }

        #[inline(never)]
        fn mix3_alt(a: u32, b: u16, c: u8) -> u32 {
            a -% (b as u32) +% ((c as u32) << 4u32)
        }

        #[inline(never)]
        fn mix_many_and_big(a: u32, b: u16, c: u8, d: u16, p: BigPayload) -> u32 {
            a +% (b as u32) +% (c as u32) +% (d as u32)
                +% (p.bytes[0] as u32) +% (p.bytes[19] as u32)
        }

        #[inline(never)]
        fn update_vec3(dx: u32, dy: u32, dz: u32) -> u32 {
            VEC.x = VEC.x +% dx;
            VEC.y = VEC.y +% dy;
            VEC.z = VEC.z +% dz;
            VEC.x +% VEC.y +% VEC.z
        }

        #[inline(never)]
        fn call_via_table(idx: u8, a: u32, b: u16, c: u8) -> u32 {
            let f: fn(u32, u16, u8) -> u32 = CB_TABLE[idx];
            f(a, b, c)
        }

        pub fn main() -> u16 {
            CB_TABLE[0] = mix3;
            CB_TABLE[1] = mix3_alt;
            // 1. Struct field updates keep base/field addresses in a2..a4 and scalars in d2.
            if update_vec3(10u32, 20u32, 30u32) != 60u32 { return 1u16; }
            if update_vec3(1u32, 2u32, 3u32) != 66u32 { return 2u16; }

            // 2. Direct & indirect 3-arg scalar calls share identical d0..d2 ABI (no __ind_ thunk).
            if mix3(1000u32, 200u16, 34u8) != 1234u32 { return 3u16; }
            if call_via_table(0u8, 1000u32, 200u16, 34u8) != 1234u32 { return 4u16; }
            if call_via_table(1u8, 1000u32, 200u16, 3u8) != 848u32 { return 5u16; }

            // 3. >3 args + >16B aggregate exercises __ind_ thunk d0 preservation around dbra copy.
            let mut bp: BigPayload = BigPayload { bytes: [0u8; 20] };
            bp.bytes[0] = 7u8;
            bp.bytes[19] = 9u8;
            if mix_many_and_big(100u32, 20u16, 3u8, 40u16, bp) != 179u32 { return 6u16; }
            let fbig: fn(u32, u16, u8, u16, BigPayload) -> u32 = mix_many_and_big;
            if fbig(200u32, 30u16, 4u8, 50u16, bp) != 300u32 { return 7u16; }

            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile C2");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile C2");

    // Verify:
    // - Direct calls use PC-relative `bsr` instead of absolute `jsr`.
    // - `<= 3` scalar-param address-taken functions (`mix3`) need no `__ind_` thunk.
    // - `> 3` + aggregate address-taken function (`mix_many_and_big`) emits `__ind_` thunk.
    // - Intra-block pointer regalloc (`a2`) and scalar regalloc (`d2`) fire in `update_vec3`.
    assert!(
        out.asm_listing.contains("bsr __fn_update_vec3")
            && out.asm_listing.contains("bsr __fn_mix3"),
        "expected PC-relative bsr for direct calls:\n{}",
        out.asm_listing
    );
    assert!(
        !out.asm_listing.contains("__ind___fn_mix3:")
            && out.asm_listing.contains("__ind___fn_mix_many_and_big:"),
        "expected zero thunk for <=3-scalar fn() and thunk for stack-param fn()"
    );
    let upd_start = out.asm_listing.find("__fn_update_vec3:").unwrap();
    let upd_end = out.asm_listing.find("__fn_call_via_table:").unwrap();
    let upd_asm = &out.asm_listing[upd_start..upd_end];
    assert!(
        upd_asm.contains(", a2") && upd_asm.contains("(a2)") && upd_asm.contains("d2"),
        "expected intra-block a2 pointer and d2 scalar allocation in update_vec3:\n{upd_asm}"
    );
    assert!(
        !out.asm_listing.contains("movea.l a2, a2"),
        "peephole should remove redundant self movea.l"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0004_0000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load C2 .X");
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "C2 test failed at load_base=0x{load_base:08X}\n{}",
            out.asm_listing
        );
    }
}

#[test]
fn m68k_e2e_issue991_elides_dead_const_slot_stores() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        volatile static mut MMIO_REG: u16 @ 0xE80020;

        struct MiniCpu {
            a: u8,
            x: u8,
            y: u8,
            p: u8,
        }

        struct PackedOdd {
            pad: u8,
            val16: u16,
        }

        static mut CPU: MiniCpu = MiniCpu { a: 0u8, x: 0u8, y: 0u8, p: 0u8 };
        static mut ODD: PackedOdd = PackedOdd { pad: 0u8, val16: 0u16 };
        static mut Q: Queue<u8, 4>;

        #[inline(never)]
        fn step(cpu: &mut MiniCpu, op: u8, imm: u8) -> u8 {
            let mut p: u8 = cpu.p;
            match op {
                0u8 => {
                    cpu.a = imm;
                    p = (p & 0x7Du8) | (if imm == 0u8 { 0x02u8 } else { 0u8 }) | (imm & 0x80u8);
                }
                1u8 => {
                    cpu.x = imm;
                    p = (p & 0x7Du8) | (if imm == 0u8 { 0x02u8 } else { 0u8 }) | (imm & 0x80u8);
                }
                2u8 => {
                    cpu.y = imm;
                    p = (p & 0xFEu8) | (imm & 0x01u8);
                }
                3u8 => {
                    p = (p | 0x20u8 | 0x40u8) ^ 0x08u8;
                }
                _ => {
                    p = p & 0x30u8;
                }
            }
            cpu.p = p;
            p
        }

        #[inline(never)]
        fn write_mmio_zero() {
            MMIO_REG = 0u16;
        }

        #[inline(never)]
        fn write_odd_const(o: &mut PackedOdd) {
            o.val16 = 0x1234u16;
        }

        pub fn main() -> u16 {
            write_mmio_zero();
            write_odd_const(&mut ODD);
            if ODD.val16 != 0x1234u16 { return 1u16; }
            if !Q.push(0x5Au8) { return 2u16; }
            let mut qv: u8 = 0u8;
            if !Q.pop(&mut qv) || qv != 0x5Au8 { return 3u16; }

            let p0 = step(&mut CPU, 0u8, 0x80u8);
            if CPU.a != 0x80u8 || p0 != 0x80u8 { return 4u16; }
            let p1 = step(&mut CPU, 1u8, 0x00u8);
            if CPU.x != 0x00u8 || p1 != 0x02u8 { return 5u16; }
            let p2 = step(&mut CPU, 2u8, 0x03u8);
            if CPU.y != 0x03u8 || p2 != 0x03u8 { return 6u16; }
            let p3 = step(&mut CPU, 3u8, 0u8);
            if p3 != 0x6Bu8 { return 7u16; }
            let p4 = step(&mut CPU, 9u8, 0u8);
            if p4 != 0x20u8 { return 8u16; }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #991");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #991");

    let step_start = out.asm_listing.find("__fn_step:").unwrap();
    let step_end = out.asm_listing.find("__fn_write_mmio_zero:").unwrap();
    let step_asm = &out.asm_listing[step_start..step_end];
    // No dead constant-to-.bss-slot materializations for immediate masks like 0x7D, 0x80, 0xFE.
    for dead_pat in [
        "move.b #$0000007D, -",
        "move.b #$00000080, -",
        "move.b #$000000FE, -",
        "move.b #$00000008, -",
        "move.b #$00000030, -",
    ] {
        assert!(
            !step_asm.contains(dead_pat),
            "unexpected dead constant store `{dead_pat}` in step:\n{step_asm}"
        );
    }

    // Volatile MMIO zero store must NOT use `clr.w` (plain 68000 `clr` reads before writing).
    let mmio_start = out.asm_listing.find("__fn_write_mmio_zero:").unwrap();
    let mmio_end = out.asm_listing.find("__fn_write_odd_const:").unwrap();
    let mmio_asm = &out.asm_listing[mmio_start..mmio_end];
    assert!(
        !mmio_asm.contains("clr.w"),
        "volatile zero store must not emit 68000 RMW clr.w:\n{mmio_asm}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    let mut vm = M68kVm::new();
    vm.load_x68k_x(x, 0x0002_0000).expect("load #991 .X");
    assert_eq!(
        vm.run(2_000_000),
        StopReason::DosExit(0),
        "#991 test failed:\n{step_asm}"
    );
    assert!(
        vm.x68k_mmio_writes.contains(&(0xE80020, 0, 2)),
        "expected volatile MMIO zero write"
    );
}

#[test]
fn m68k_e2e_issue992_elides_redundant_tst_and_preserves_signed_overflow_cmp() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        static mut LAST_FLAGS: u8 = 0u8;

        #[inline(never)]
        fn nz_flags(v: u8) -> u8 {
            let mut f: u8 = 0u8;
            if v == 0u8 {
                f = f | 0x02u8;
            }
            if (v & 0x80u8) != 0u8 {
                f = f | 0x80u8;
            }
            LAST_FLAGS = f;
            f
        }

        #[inline(never)]
        fn wrapped_add_is_neg(a: i8, b: i8) -> u8 {
            // 127 +% 1 wraps to -128 (V=1, N=1): `tst.b` MUST NOT be dropped before `blt`/`bge`!
            let s: i8 = a +% b;
            if s < 0i8 { 1u8 } else { 0u8 }
        }

        pub fn main() -> u16 {
            if nz_flags(0u8) != 0x02u8 { return 1u16; }
            if nz_flags(0x80u8) != 0x80u8 { return 2u16; }
            if nz_flags(0x41u8) != 0x00u8 { return 3u16; }
            if wrapped_add_is_neg(127i8, 1i8) != 1u8 { return 4u16; }
            if wrapped_add_is_neg(-127i8 -% 1i8, -1i8) != 0u8 { return 5u16; }
            if wrapped_add_is_neg(10i8, 5i8) != 0u8 { return 6u16; }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #992");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #992");

    let nz_start = out.asm_listing.find("__fn_nz_flags:").unwrap();
    let nz_end = out.asm_listing.find("__fn_wrapped_add_is_neg:").unwrap();
    let nz_asm = &out.asm_listing[nz_start..nz_end];
    assert!(
        !nz_asm.contains("andi.b #$00000080") && nz_asm.contains("bmi "),
        "bit-7 sign test in nz_flags should lower directly to tst.b + bmi (#1001):\n{nz_asm}"
    );
    let lines: Vec<&str> = out.asm_listing.lines().map(str::trim).collect();
    for pair in lines.windows(2) {
        let moved = pair[0]
            .strip_prefix("move.b ")
            .and_then(|m| m.rsplit_once(", "));
        assert!(
            moved.is_none_or(|(_, dst)| pair[1] != format!("tst.b {dst}")),
            "redundant tst.b after move.b should be elided (#992): {pair:?}"
        );
    }

    let x = out.x68k_x.as_ref().expect("x68k_x");
    let mut vm = M68kVm::new();
    vm.load_x68k_x(x, 0x0002_0000).expect("load #992 .X");
    assert_eq!(
        vm.run(1_000_000),
        StopReason::DosExit(0),
        "#992 test failed:\n{}",
        out.asm_listing
    );
}

#[test]
fn m68k_e2e_issue993_folds_field_addr_to_d16_an_and_pins_base_ptrs() {
    let src = r#"
        target x68000 : m68k {
            space Ram @ 0x000000..0x1FFFFF;
            stack UserStack @ 0x000000..0x003FFF;
        }

        struct SubReg {
            lo: u8,
            hi: u8,
        }

        struct CpuState {
            pc: u16,
            a: u8,
            x: u8,
            y: u8,
            sp: u8,
            p: u8,
            odd_u16: u16,
            sub: SubReg,
            cycles: u32,
        }

        struct BusState {
            reads: u32,
            last_addr: u16,
            last_val: u8,
        }

        struct AuxCounters {
            n0: u16,
            n1: u16,
        }

        static mut CPU: CpuState = CpuState {
            pc: 0x0200u16,
            a: 0u8,
            x: 0u8,
            y: 0u8,
            sp: 0xFDu8,
            p: 0x24u8,
            odd_u16: 0u16,
            sub: SubReg { lo: 0u8, hi: 0u8 },
            cycles: 0u32,
        };
        static mut BUS: BusState = BusState { reads: 0u32, last_addr: 0u16, last_val: 0u8 };
        static mut AUX: AuxCounters = AuxCounters { n0: 0u16, n1: 0u16 };

        #[inline(never)]
        fn bus_read(bus: &mut BusState, addr: u16) -> u8 {
            bus.reads = bus.reads +% 1u32;
            bus.last_addr = addr;
            let v: u8 = ((addr & 0xFFu16) as u8) ^ 0x5Au8;
            bus.last_val = v;
            v
        }

        #[inline(never)]
        fn cpu_step(cpu: &mut CpuState, bus: &mut BusState, aux: &mut AuxCounters, op: u8) -> u8 {
            match op {
                0u8 => {
                    let v: u8 = bus_read(bus, cpu.pc);
                    cpu.pc = cpu.pc +% 1u16;
                    cpu.a = v;
                    cpu.p = (cpu.p & 0x7Du8) | (if v == 0u8 { 0x02u8 } else { 0u8 }) | (v & 0x80u8);
                    cpu.cycles = cpu.cycles +% 2u32;
                    aux.n0 = aux.n0 +% 1u16;
                }
                1u8 => {
                    let v: u8 = bus_read(bus, cpu.pc);
                    cpu.pc = cpu.pc +% 1u16;
                    cpu.x = v;
                    cpu.sub.lo = v;
                    cpu.sub.hi = cpu.a;
                    cpu.odd_u16 = (cpu.pc +% 0x0101u16);
                    cpu.cycles = cpu.cycles +% 3u32;
                    aux.n1 = aux.n1 +% 2u16;
                }
                2u8 => {
                    cpu.y = cpu.a +% cpu.x;
                    cpu.sp = cpu.sp -% 1u8;
                    cpu.cycles = cpu.cycles +% 4u32;
                }
                3u8 => {
                    cpu.a = cpu.sub.lo ^ cpu.sub.hi;
                    cpu.cycles = cpu.cycles +% 2u32;
                }
                _ => {
                    cpu.cycles = cpu.cycles +% 1u32;
                }
            }
            cpu.a
        }

        #[inline(never)]
        fn touch_with_asm_clobber(cpu: &mut CpuState) -> u8 {
            let before: u8 = cpu.a;
            unsafe {
                asm!("movea.l #$12345678, a6\nmovea.l #$87654321, a4", clobbers(a4, a6));
            }
            cpu.x +% before
        }

        pub fn main() -> u16 {
            // op=0: bus_read(0x0200) -> 0x00 ^ 0x5A = 0x5A
            if cpu_step(&mut CPU, &mut BUS, &mut AUX, 0u8) != 0x5Au8 { return 1u16; }
            if CPU.pc != 0x0201u16 || CPU.a != 0x5Au8 || CPU.cycles != 2u32 || AUX.n0 != 1u16 {
                return 2u16;
            }
            // op=1: bus_read(0x0201) -> 0x01 ^ 0x5A = 0x5B; pc -> 0x0202; odd_u16 -> 0x0303
            if cpu_step(&mut CPU, &mut BUS, &mut AUX, 1u8) != 0x5Au8 { return 3u16; }
            if CPU.x != 0x5Bu8
                || CPU.sub.lo != 0x5Bu8
                || CPU.sub.hi != 0x5Au8
                || CPU.odd_u16 != 0x0303u16
                || CPU.cycles != 5u32
                || AUX.n1 != 2u16
            {
                return 4u16;
            }
            // op=2: y = 0x5A +% 0x5B = 0xB5; sp = 0xFC; cycles = 9
            let _ = cpu_step(&mut CPU, &mut BUS, &mut AUX, 2u8);
            if CPU.y != 0xB5u8 || CPU.sp != 0xFCu8 || CPU.cycles != 9u32 { return 5u16; }
            // op=3: a = 0x5B ^ 0x5A = 0x01; cycles = 11
            if cpu_step(&mut CPU, &mut BUS, &mut AUX, 3u8) != 0x01u8 { return 6u16; }
            if CPU.cycles != 11u32 || BUS.reads != 2u32 { return 7u16; }
            // asm! clobbering a4/a6 must not corrupt cpu pointer.
            if touch_with_asm_clobber(&mut CPU) != 0x5Cu8 { return 8u16; }
            0u16
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile #993");
    let mut opts = CompileOptions::release();
    opts.x68k_exec = true;
    opts.code_origin = 0;
    let out = compile_m68k(&prog, opts).expect("compile #993");

    let step_start = out.asm_listing.find("__fn_cpu_step:").unwrap();
    let step_end = out
        .asm_listing
        .find("__fn_touch_with_asm_clobber:")
        .unwrap();
    let step_asm = &out.asm_listing[step_start..step_end];
    // `cpu` (`&mut CpuState`) must be pinned in callee-saved `a6` (saved via `move.l` or
    // `movem.l` #1004) and its fields accessed directly via native `d16(a6)` displacement
    // addressing without `addi.l` pointer math.
    assert!(
        (step_asm.contains("move.l a6, -(sp)") || step_asm.contains("a6, -(sp)"))
            && step_asm.contains("2(a6)")
            && step_asm.contains("6(a6)"),
        "expected callee-saved a6 base pointer with d16(a6) field accesses in cpu_step:\n{step_asm}"
    );
    assert!(
        !step_asm.contains("addi.l #$00000002") && !step_asm.contains("addi.l #$00000006"),
        "expected FieldAddr offsets to fold into d16(An) instead of addi.l:\n{step_asm}"
    );

    let x = out.x68k_x.as_ref().expect("x68k_x");
    for load_base in [0x0001_0000u32, 0x0003_8000u32] {
        let mut vm = M68kVm::new();
        vm.load_x68k_x(x, load_base).expect("load #993 .X");
        assert_eq!(
            vm.run(2_000_000),
            StopReason::DosExit(0),
            "#993 test failed at load_base=0x{load_base:08X}:\n{step_asm}"
        );
    }
}
