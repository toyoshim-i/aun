//! End-to-end MOS 6502 / Ricoh RP2A03 (Famicom) tests running on the built-in `mos6502_vm`.

#[path = "support/mos6502_vm.rs"]
mod mos6502_vm;

use aun_6502::{CompileOptions, Mos6502Output, compile_mos6502};
use aun_ir::Mos6502Variant;
use mos6502_vm::{Mos6502Vm, StopReason};

fn compile_and_run_nes(src: &str, release: bool) -> (Mos6502Output, Mos6502Vm) {
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let mut opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    opts.nes_header = Some(aun_link::NesHeaderConfig::nrom_32k(0));
    let out = compile_mos6502(&prog, opts).expect("mos6502 compile");
    let mut vm = Mos6502Vm::new(out.variant);
    let nes = out.nes_rom.as_ref().expect("nes_rom emitted");
    vm.load_nes(nes).expect("load .nes into mos6502_vm");
    let stop = vm.run(300_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "expected HaltLoop on mos6502_vm, got {stop:?}\nasm:\n{}",
        out.asm_listing
    );
    (out, vm)
}

#[test]
fn rp2a03_e2e_arithmetic_loops_signed_cmp_and_zero_page_uchiguri() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
        }

        static mut OUT: [u8; 12] @ 0x0400;

        fn sum_loop(n: u8) -> u16 {
            #[space(ZeroPage)]
            let mut acc: u16 = 0u16;
            #[space(ZeroPage)]
            let mut i: u8 = 1u8;
            while i <= n {
                acc = acc +% (i as u16);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() {
            let m: u8 = 13u8 *% 17u8; // 221
            let q: u8 = m / 10u8;     // 22
            let r: u8 = m % 10u8;     // 1
            let s: u16 = sum_loop(10u8); // 55

            OUT[0] = m;
            OUT[1] = q;
            OUT[2] = r;
            OUT[3] = (s & 0xFFu16) as u8;
            OUT[4] = (s >> 8u16) as u8;

            // Signed i8 comparisons across overflow boundary
            let a: i8 = (-127i8) -% 1i8;
            let b: i8 = 127i8;
            let c: i8 = -1i8;
            let cmp_bits: u8 = (if a < b { 1u8 } else { 0u8 })
                | (if b > c { 2u8 } else { 0u8 })
                | (if c >= a { 4u8 } else { 0u8 })
                | (if b <= c { 8u8 } else { 0u8 });
            OUT[5] = cmp_bits; // 7

            // u32 add/eq
            let u0: u32 = 0x0001_00FFu32;
            let u1: u32 = u0 +% 5u32;
            OUT[6] = if u1 == 0x0001_0104u32 { 1u8 } else { 0u8 };
        }
    "#;
    for release in [false, true] {
        let (out, vm) = compile_and_run_nes(src, release);
        assert_eq!(out.variant, Mos6502Variant::Rp2a03);
        assert!(
            !out.asm_listing.to_ascii_lowercase().contains("sed"),
            "RP2A03 must never emit SED"
        );
        assert_eq!(vm.ram[0x0400], 221, "release={release}");
        assert_eq!(vm.ram[0x0401], 22, "release={release}");
        assert_eq!(vm.ram[0x0402], 1, "release={release}");
        assert_eq!(vm.ram[0x0403], 55, "release={release}");
        assert_eq!(vm.ram[0x0404], 0, "release={release}");
        assert_eq!(vm.ram[0x0405], 7, "release={release}");
        assert_eq!(vm.ram[0x0406], 1, "release={release}");
    }
}

#[test]
fn rp2a03_e2e_bcd_works_without_hardware_decimal_mode() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
        }

        static mut SCORE_OUT: [u8; 4] @ 0x0420;

        pub fn main() {
            let mut score: bcd<4> = 995;
            score = score +% (17 as bcd<4>);
            let raw: u16 = score as u16;
            SCORE_OUT[0] = (raw & 0xFFu16) as u8;
            SCORE_OUT[1] = (raw >> 8u16) as u8;
        }
    "#;
    let (out, vm) = compile_and_run_nes(src, true);
    assert!(
        !out.asm_listing.to_ascii_lowercase().contains("sed"),
        "RP2A03 BCD must not use SED"
    );
    let score = (vm.ram[0x0420] as u16) | ((vm.ram[0x0421] as u16) << 8);
    assert_eq!(score, 1012);
}

#[test]
fn rp2a03_e2e_ppu_oam_mmio_nmi_and_state_machine() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space OamRam   @ 0x0200..0x02FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;

            interrupt_controller NesInt {
                disable => asm!("sei");
                enable  => asm!("cli");
                source Nmi @ vector(0xFFFA);
            }
        }

        volatile static mut PPUCTRL: u8 @ 0x2000;
        volatile static mut OAMDMA:  u8 @ 0x4014;
        #[space(OamRam)] static mut OAM_BUF: [u8; 4] @ 0x0200;
        static mut NMI_COUNT: u8 @ 0x0440;
        static mut RESULT: u8 @ 0x0441;

        machine Phase {
            state Title { ticks: u8 }
            state Play  { score: u8 }

            transitions {
                Title -> Play;
            }

            on Title {
                fn step(&mut self) {
                    self.ticks = self.ticks +% 1u8;
                    if self.ticks >= 2u8 {
                        transit Play { score: 42u8 };
                    }
                }
                fn shown(&self) -> u8 { self.ticks }
            }

            on Play {
                fn step(&mut self) {
                    self.score = self.score +% 1u8;
                }
                fn shown(&self) -> u8 { self.score }
            }
        }

        static mut GAME: Phase = Phase::Title { ticks: 0u8 };

        #[interrupt(Nmi)]
        fn on_nmi() {
            NMI_COUNT = NMI_COUNT +% 1u8;
            OAMDMA = 0x02u8;
        }

        pub fn main() {
            OAM_BUF[0] = 0x55u8;
            OAM_BUF[1] = 0xAAu8;
            PPUCTRL = 0x80u8;
            GAME.step();
            GAME.step();
            GAME.step(); // Play.score -> 43
            RESULT = GAME.shown();
        }
    "#;
    let (out, mut vm) = compile_and_run_nes(src, true);
    assert_eq!(vm.ram[0x0441], 43);
    assert_eq!(vm.ppu_writes, vec![(0x2000, 0x80)]);

    // Trigger an NMI on the VM and run until RTI returns back to halt loop.
    vm.trigger_nmi();
    let stop = vm.run(10_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)));
    assert_eq!(vm.ram[0x0440], 1, "NMI handler must increment NMI_COUNT");
    assert_eq!(vm.oam[0], 0x55, "OAM DMA must copy OAM_BUF[0]");
    assert_eq!(vm.oam[1], 0xAA, "OAM DMA must copy OAM_BUF[1]");
    assert!(out.max_stack_bytes <= 256);
    let wrapper = out
        .asm_listing
        .split("__aun_nmi:")
        .nth(1)
        .unwrap()
        .split("__aun_irq:")
        .next()
        .unwrap();
    assert!(!wrapper.contains("isr_save"), "{wrapper}");
}

#[test]
fn rp2a03_e2e_uxrom_mapper2_bank_switching_via_aun_link_vma_lma() {
    // Build a 3-bank UxROM (Mapper 2, 48KB -> 4x16KB = 64KB PRG) image via aun-link:
    // - Bank 0 (VMA $8000, LMA 0x0000): data byte 0x11
    // - Bank 1 (VMA $8000, LMA 0x4000): data byte 0x22
    // - Fixed Bank 3 (VMA $C000, LMA 0xC000): switches bank 0 -> reads $8000 -> stores $0300,
    //   switches bank 1 -> reads $8000 -> stores $0301, then halts.
    let mut bank0 = aun_link::RelocObject::new("bank0.o", aun_link::Arch::Mos6502);
    let mut b0_sec = aun_link::Section::progbits(".bank0", vec![0x11]);
    b0_sec.bank = Some("PrgBank0".into());
    b0_sec.fixed_addr = Some(0x8000);
    bank0.sections.push(b0_sec);

    let mut bank1 = aun_link::RelocObject::new("bank1.o", aun_link::Arch::Mos6502);
    let mut b1_sec = aun_link::Section::progbits(".bank1", vec![0x22]);
    b1_sec.bank = Some("PrgBank1".into());
    b1_sec.fixed_addr = Some(0x8000);
    bank1.sections.push(b1_sec);

    // Fixed bank code at $C000:
    //   LDA #$00; STA $8000; LDA $8000; STA $0300
    //   LDA #$01; STA $8000; LDA $8000; STA $0301
    //   halt: JMP halt ($C014)
    let fixed_code = vec![
        0xA9, 0x00, 0x8D, 0x00, 0x80, 0xAD, 0x00, 0x80, 0x8D, 0x00, 0x03, // bank 0 -> $0300
        0xA9, 0x01, 0x8D, 0x00, 0x80, 0xAD, 0x00, 0x80, 0x8D, 0x01, 0x03, // bank 1 -> $0301
        0x4C, 0x16, 0xC0, // JMP $C016 (self)
    ];
    let mut fixed = aun_link::RelocObject::new("fixed.o", aun_link::Arch::Mos6502);
    let mut fx_sec = aun_link::Section::progbits(".text", fixed_code);
    fx_sec.bank = Some("PrgFixed".into());
    fx_sec.fixed_addr = Some(0xC000);
    fixed.sections.push(fx_sec);

    let mut vecs =
        aun_link::Section::progbits(".vectors", vec![0x16, 0xC0, 0x00, 0xC0, 0x16, 0xC0]);
    vecs.bank = Some("PrgFixed".into());
    vecs.fixed_addr = Some(0xFFFA);
    fixed.sections.push(vecs);

    let mut r_b0 = aun_link::MemoryRegion::new("PrgBank0", 0x8000, 0xBFFF);
    r_b0.lma_base = Some(0x0000);
    let mut r_b1 = aun_link::MemoryRegion::new("PrgBank1", 0x8000, 0xBFFF);
    r_b1.lma_base = Some(0x4000);
    let mut r_fx = aun_link::MemoryRegion::new("PrgFixed", 0xC000, 0xFFFF);
    r_fx.lma_base = Some(0xC000);

    let cfg = aun_link::LinkConfig {
        arch: aun_link::Arch::Mos6502,
        regions: vec![r_b0, r_b1, r_fx],
        default_region: "PrgFixed".into(),
        entry_symbol: None,
    };
    let linked = aun_link::link_objects(&[bank0, bank1, fixed], &cfg).expect("link UxROM");
    let hdr = aun_link::NesHeaderConfig {
        mapper: 2, // UxROM
        prg_rom_16k_banks: 4,
        chr_rom_8k_banks: 0,
        mirroring: aun_link::NesMirroring::Horizontal,
        battery: false,
        nes2: false,
        prg_base_lma: 0x0000,
    };
    let nes = aun_link::to_nes_rom(&linked, &hdr).expect("pack UxROM .nes");
    assert_eq!(nes.len(), 16 + 4 * 16384);

    let mut vm = Mos6502Vm::new(Mos6502Variant::Rp2a03);
    vm.load_nes(&nes).expect("load UxROM .nes");
    let stop = vm.run(10_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)));
    assert_eq!(vm.ram[0x0300], 0x11, "read from UxROM PRG bank 0");
    assert_eq!(vm.ram[0x0301], 0x22, "read from UxROM PRG bank 1");
}

#[test]
fn rp2a03_e2e_example_famicom_nrom_boots_uploads_ppu_and_animates_over_nmi() {
    let src = include_str!("../../../examples/famicom_nrom.aun");
    let prog = aun_front::compile_str(0, src).expect("front-end compile famicom_nrom.aun");
    let mut opts = CompileOptions::release();
    opts.nes_header = Some(aun_link::NesHeaderConfig::nrom_32k(0));
    let out = compile_mos6502(&prog, opts).expect("mos6502 compile famicom_nrom.aun");
    let nes = out.nes_rom.as_ref().expect("nes_rom");

    let mut vm = Mos6502Vm::new(Mos6502Variant::Rp2a03);
    vm.load_nes(nes).expect("load famicom_nrom.nes");

    // Boot through PPU init into main loop (waiting for NMI_READY).
    let _ = vm.run(1_000_000);
    assert!(
        vm.ppu_writes.len() > 1000,
        "expected CHR-RAM + palette + nametable PPU uploads, got {}",
        vm.ppu_writes.len()
    );

    // Run 5 VBlank NMI frames and verify OAM DMA updates the hero sprite position.
    let mut hero_xs = Vec::new();
    for _ in 0..5 {
        vm.trigger_nmi();
        let _ = vm.run(30_000);
        hero_xs.push(vm.oam[3]); // Sprite 0 X
    }
    assert_eq!(vm.oam[1], 0x02, "Hero sprite tile should be 0x02");
    assert_eq!(vm.oam[5], 0x03, "Star sprite tile should be 0x03");
    assert!(
        hero_xs.last().unwrap() > hero_xs.first().unwrap(),
        "Hero X should advance across NMI frames: {hero_xs:?}"
    );
}

#[test]
fn huc6280_e2e_zp_at_2000_tii_init_and_io_writes() {
    let src = r#"
        target pce : mos6502(huc6280) {
            space ZeroPage @ 0x2000..0x20FF;
            stack HwStack  @ 0x2100..0x21FF;
            space Ram      @ 0x2200..0x3FFF;
            space PrgRom   @ 0x8000..0xFFCF;
        }

        volatile static mut VDC_REG: u8 @ 0x0000;
        volatile static mut VCE_CTRL: u8 @ 0x0400;
        static mut INIT_ARR: [u8; 4] = [10u8, 20u8, 30u8, 40u8];
        static mut OUT: [u8; 4] @ 0x2500;

        pub fn main() {
            VDC_REG = 0x05u8;
            VCE_CTRL = 0x00u8;
            OUT[0] = INIT_ARR[0] +% INIT_ARR[3]; // 50
            OUT[1] = INIT_ARR[1] +% INIT_ARR[2]; // 50
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            let raw: u16 = sc as u16;
            OUT[2] = (raw & 0xFFu16) as u8;
            OUT[3] = (raw >> 8u16) as u8;
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile huc6280");
    let mut opts = CompileOptions::release();
    opts.pce_header = Some(aun_link::PceHeaderConfig::default());
    let out = compile_mos6502(&prog, opts).expect("mos6502(huc6280) compile");
    let pce = out.pce_rom.as_ref().expect("pce_rom");
    assert_eq!(pce.len(), 32768);

    let mut vm = Mos6502Vm::new(Mos6502Variant::HuC6280);
    vm.load_pce(pce).expect("load .pce ROM");
    let stop = vm.run(200_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)));
    assert!(vm.high_speed, "boot trampoline must enable 7.16 MHz (CSH)");
    assert_eq!(vm.mpr[0], 0xFF);
    assert_eq!(vm.mpr[1], 0xF8);
    assert_eq!(vm.pce_ram[0x0500], 50);
    assert_eq!(vm.pce_ram[0x0501], 50);
    let sc = (vm.pce_ram[0x0502] as u16) | ((vm.pce_ram[0x0503] as u16) << 8);
    assert_eq!(sc, 1012);
    assert!(
        vm.pce_io_writes
            .iter()
            .any(|&(a, v)| a == 0x0000 && v == 0x05),
        "expected VDC_REG ($0000) write via forced absolute addressing"
    );
}

#[test]
fn huc6280_e2e_example_pce_hucard_boots_inits_vdc_vce_psg() {
    let src = include_str!("../../../examples/pce_hucard.aun");
    let prog = aun_front::compile_str(0, src).expect("front-end compile pce_hucard.aun");
    let mut opts = CompileOptions::release();
    opts.pce_header = Some(aun_link::PceHeaderConfig::default());
    let out = compile_mos6502(&prog, opts).expect("mos6502(huc6280) compile pce_hucard.aun");
    let pce = out.pce_rom.as_ref().expect("pce_rom");
    assert_eq!(pce.len(), 32768);

    let mut vm = Mos6502Vm::new(Mos6502Variant::HuC6280);
    vm.load_pce(pce).expect("load pce_hucard.pce");
    let _ = vm.run(500_000);

    assert!(vm.high_speed);
    // Verify VCE palette writes ($0404), VDC VRAM uploads ($0002/$0003), and PSG enable ($0804).
    assert!(vm.pce_io_writes.iter().any(|&(a, _)| a == 0x0404));
    assert!(vm.pce_io_writes.iter().any(|&(a, _)| a == 0x0002));
    assert!(
        vm.pce_io_writes
            .iter()
            .any(|&(a, v)| a == 0x0804 && v == 0x9A)
    );
}

#[test]
fn rp2a03_e2e_saturating_arith_large_return_and_check() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
        }

        struct Big6 { a: u16, b: u16, c: u16 }

        static mut OUT: [u8; 16] @ 0x0450;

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

            let b: Big6 = make_big(0x1234u16);
            OUT[5] = (b.a & 0xFFu16) as u8;
            OUT[6] = (b.a >> 8u16) as u8;
            OUT[7] = (b.b & 0xFFu16) as u8;
            OUT[8] = (b.b >> 8u16) as u8;
            OUT[9] = (b.c & 0xFFu16) as u8;
            OUT[10] = (b.c >> 8u16) as u8;

            assert!(s1 == 255u8);
            OUT[11] = 0x77u8;
        }
    "#;
    for release in [false, true] {
        let (_out, vm) = compile_and_run_nes(src, release);
        assert_eq!(vm.ram[0x0450], 255, "release={release}");
        assert_eq!(vm.ram[0x0451], 0, "release={release}");
        assert_eq!(vm.ram[0x0452], 255, "release={release}");
        assert_eq!(vm.ram[0x0453], 127, "release={release}");
        assert_eq!(vm.ram[0x0454], 0x80, "release={release}");
        assert_eq!(vm.ram[0x0455], 0x34, "release={release}");
        assert_eq!(vm.ram[0x0456], 0x12, "release={release}");
        assert_eq!(vm.ram[0x0457], 0x34, "release={release}");
        assert_eq!(vm.ram[0x0458], 0x13, "release={release}");
        assert_eq!(vm.ram[0x0459], 0x34, "release={release}");
        assert_eq!(vm.ram[0x045A], 0x14, "release={release}");
        assert_eq!(vm.ram[0x045B], 0x77, "release={release}");
    }
}

#[test]
fn issue901_shift_in_keeps_high_bit_tests() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
        }
        volatile static mut INPUT: u8 @ 0x0400;
        volatile static mut OUT: u8 @ 0x0401;

        fn read_bits() -> u8 {
            let mut bits: u8 = 0u8;
            let mut i: u8 = 0u8;
            while i < 8u8 {
                bits = bits << 1u8;
                if (INPUT & 3u8) != 0u8 { bits = bits | 1u8; }
                i = i +% 1u8;
            }
            bits
        }

        pub fn main() {
            INPUT = 1u8;
            let bits = read_bits();
            OUT = 0u8;
            if (bits & 0x80u8) != 0u8 { OUT = 1u8; }
            if (bits & 0x40u8) != 0u8 { OUT = OUT | 2u8; }
        }
    "#;
    let (_, vm) = compile_and_run_nes(src, true);
    assert_eq!(vm.ram[0x0401], 3);
}

#[test]
fn issue902_to_909_direct_indexed_copy_and_bit_tests() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
        }
        volatile static mut INPUT: u8 @ 0x0400;
        volatile static mut OUT: u8 @ 0x0401;
        static mut SRC: [u8; 64] @ 0x0500;
        volatile static mut DST: [u8; 64] @ 0x0600;
        pub fn main() {
            INPUT = 0xC1u8;
            SRC[17u8] = INPUT >> 5u8;
            for i in 0u8..64u8 { DST[i] = SRC[i]; }
            if (INPUT & 0x80u8) != 0u8 { OUT = DST[17u8]; }
            if (INPUT & 0x40u8) != 0u8 { OUT = OUT +% 1u8; }
        }
    "#;
    let (out, vm) = compile_and_run_nes(src, true);
    let main = out
        .asm_listing
        .split("main:")
        .nth(1)
        .unwrap()
        .split("__aun_nmi:")
        .next()
        .unwrap();
    assert!(
        main.contains("lda !$0500,x") && main.contains("sta !$0600,x"),
        "{main}"
    );
    assert!(main.contains("inx\n    cpx #$40\n    bne"), "{main}");
    assert!(
        main.contains("bit $0400\n    bpl") && main.contains("bit $0400\n    bvc"),
        "{main}"
    );
    assert_eq!(main.matches("lsr a").count(), 5);
    assert!(!main.contains("($00),y"), "{main}");
    assert_eq!(vm.ram[0x0401], 7);
    assert_eq!(vm.ram[0x0611], 6);
}

#[test]
fn issue908_shift_word_across_byte_boundary() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
        }
        volatile static mut WORD: u16 @ 0x0400;
        static mut OUT: [u16;6] @ 0x0410;
        pub fn main() {
            WORD=0xA5CBu16;
            let x=WORD;
            OUT[0]=x << 6u16;
            OUT[1]=x << 7u16;
            OUT[2]=x << 8u16;
            OUT[3]=x >> 6u16;
            OUT[4]=x >> 7u16;
            OUT[5]=x >> 8u16;
        }
    "#;
    let (out, vm) = compile_and_run_nes(src, true);
    for i in 0..6 {
        let addr = 0x410 + i * 2;
        let got = u16::from_le_bytes([vm.ram[addr], vm.ram[addr + 1]]);
        let x = 0xA5CBu16;
        assert_eq!(
            got,
            if i < 3 { x << (6 + i) } else { x >> (3 + i) },
            "{}",
            out.asm_listing
        );
    }
}

#[test]
fn issue907_inline_isr_saves_sparse_scratch_and_falls_back_for_indirect_writes() {
    let src = r#"
        target famicom : mos6502(rp2a03) {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
            interrupt_controller NesInt {
                disable => asm!("sei");
                enable  => asm!("cli");
                source Nmi @ vector(0xFFFA);
            }
        }
        #[interrupt(Nmi)]
        fn on_nmi() { unsafe { asm!("
            sta $00
            sta $02
            inc $0400
        "); } }
        pub fn main() {}
    "#;
    for indirect in [false, true] {
        let input = if indirect {
            src.replace("sta $02", "sta ($02),y")
        } else {
            src.to_owned()
        };
        let (out, _) = compile_and_run_nes(&input, true);
        let wrapper = out
            .asm_listing
            .split("__aun_nmi:")
            .nth(1)
            .unwrap()
            .split("__aun_irq:")
            .next()
            .unwrap();
        if indirect {
            assert!(wrapper.contains("cpx #$10"), "{wrapper}");
        } else {
            assert!(
                wrapper.contains("lda $00\n    pha\n    lda $02\n    pha"),
                "{wrapper}"
            );
            assert!(
                wrapper.contains("pla\n    sta $02\n    pla\n    sta $00"),
                "{wrapper}"
            );
        }
    }
}

#[test]
fn bank_switches_are_rejected() {
    let src = r#"
        target board : mos6502 {
            space ZeroPage @ 0x0000..0x00FF;
            stack HwStack  @ 0x0100..0x01FF;
            space Ram      @ 0x0300..0x07FF;
            space PrgRom   @ 0x8000..0xFFFF;
            bank_group W @ 0x4000..0x5FFF {
                bank B0 @ 0x4000..0x5FFF;
                bank B1 @ 0x4000..0x5FFF;
                switch(to) {
                    B0 => io_out(0x20, 0x00);
                    B1 => io_out(0x20, 0x01);
                }
            }
        }
        #[space(B1)] static mut V: u8;
        fn main() {
            with bank(B1) { V = 5u8; }
            loop {}
        }
    "#;
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let err = compile_mos6502(&prog, opts).expect_err("must be rejected");
        assert!(err.contains("bank group `W`"), "{err}");
    }
}
