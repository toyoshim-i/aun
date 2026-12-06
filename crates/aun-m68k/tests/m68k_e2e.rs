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
