//! End-to-end WDC 65C816 / Ricoh 5A22 (SNES) tests running on the built-in `wdc65816_vm`.

#[path = "support/wdc65816_vm.rs"]
mod wdc65816_vm;

use aun_65816::{CompileOptions, Wdc65816Output, compile_wdc65816};
use aun_ir::Wdc65816Variant;
use wdc65816_vm::{StopReason, Wdc65816Vm};

fn compile_and_run_sfc(src: &str, release: bool) -> (Wdc65816Output, Wdc65816Vm) {
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let mut opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    opts.sfc_header = Some(aun_link::SfcHeaderConfig::lorom_32k("AUN SNES E2E"));
    let out = compile_wdc65816(&prog, opts).expect("wdc65816 compile");
    let sfc = out.sfc_rom.as_ref().expect("sfc_rom emitted");
    let mut vm = Wdc65816Vm::new(out.variant);
    vm.load_sfc(sfc).expect("load .sfc into wdc65816_vm");
    let stop = vm.run(300_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "expected HaltLoop on wdc65816_vm, got {stop:?}\nasm:\n{}",
        out.asm_listing
    );
    (out, vm)
}

#[test]
fn snes_5a22_e2e_native_mode_arithmetic_hw_mul_and_nmi() {
    let src = r#"
        target sfc : wdc65816(5a22) {
            space DirectPage @ 0x0000..0x00FF;
            space WRam       @ 0x0200..0x1DFF;
            stack HwStack    @ 0x1E00..0x1FFF;
            space LoRom      @ 0x8000..0xFFFF;

            interrupt_controller SnesInt {
                disable => asm!("sei");
                enable  => asm!("cli");
                source Nmi @ vector(0xFFEA);
            }
        }

        // Ricoh 5A22 hardware 8x8 multiplier MMIO
        volatile static mut WRMPYA: u8 @ 0x4202;
        volatile static mut WRMPYB: u8 @ 0x4203;
        volatile static mut RDMPYL: u8 @ 0x4216;
        volatile static mut RDMPYH: u8 @ 0x4217;

        static mut OUT: [u8; 8] @ 0x0400;
        static mut NMI_COUNT: u8 @ 0x0410;

        #[interrupt(Nmi)]
        fn on_nmi() {
            NMI_COUNT = NMI_COUNT +% 1u8;
        }

        pub fn main() {
            // Test 5A22 hardware 8x8 multiplier: 25 * 13 = 325 (0x0145)
            WRMPYA = 25u8;
            WRMPYB = 13u8;
            OUT[0] = RDMPYL; // 0x45
            OUT[1] = RDMPYH; // 0x01

            // Test portable BCD<4>
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            let raw: u16 = sc as u16;
            OUT[2] = (raw & 0xFFu16) as u8;
            OUT[3] = (raw >> 8u16) as u8;
        }
    "#;
    let (out, mut vm) = compile_and_run_sfc(src, true);
    assert_eq!(out.variant, Wdc65816Variant::Ricoh5a22);
    assert!(!vm.emul, "65C816 must boot into native mode (E=0)");
    assert_eq!(vm.wram[0x0400], 0x45);
    assert_eq!(vm.wram[0x0401], 0x01);
    let score = (vm.wram[0x0402] as u16) | ((vm.wram[0x0403] as u16) << 8);
    assert_eq!(score, 1012);

    vm.trigger_nmi();
    let stop = vm.run(10_000);
    assert!(matches!(stop, StopReason::HaltLoop(_)));
    assert_eq!(
        vm.wram[0x0410], 1,
        "Native NMI ($FFEA) must increment NMI_COUNT"
    );
}

#[test]
fn snes_5a22_e2e_example_sfc_lorom_boots_uploads_ppu_and_animates_over_nmi() {
    let src = include_str!("../../../examples/sfc_lorom.aun");
    let prog = aun_front::compile_str(0, src).expect("front-end compile sfc_lorom.aun");
    let mut opts = CompileOptions::release();
    opts.sfc_header = Some(aun_link::SfcHeaderConfig::lorom_32k("SFC_LOROM"));
    let out = compile_wdc65816(&prog, opts).expect("wdc65816 compile sfc_lorom.aun");
    let sfc = out.sfc_rom.as_ref().expect("sfc_rom");

    let mut vm = Wdc65816Vm::new(Wdc65816Variant::Ricoh5a22);
    vm.load_sfc(sfc).expect("load sfc_lorom.sfc");

    // Boot through S-PPU init into main loop (waiting for NMI_READY).
    let _ = vm.run(1_500_000);
    assert!(!vm.emul, "SNES ROM must run in 65C816 native mode");
    assert!(
        vm.ppu_writes.len() > 2000,
        "expected VRAM + CGRAM + OAM PPU uploads, got {}",
        vm.ppu_writes.len()
    );

    let mut hero_xs = Vec::new();
    for _ in 0..5 {
        vm.trigger_nmi();
        let _ = vm.run(40_000);
        hero_xs.push(vm.oam[0]); // SNES OAM sprite 0 X is byte 0
    }
    assert_eq!(vm.oam[2], 0x02, "Hero OBJ tile should be 0x02");
    assert_eq!(vm.oam[6], 0x03, "Star OBJ tile should be 0x03");
    assert!(
        hero_xs.last().unwrap() > hero_xs.first().unwrap(),
        "Hero X should advance across NMI frames: {hero_xs:?}"
    );
}
