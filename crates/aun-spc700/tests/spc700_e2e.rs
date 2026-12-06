//! End-to-end Sony SPC700 (S-SMP + S-DSP) tests running on the built-in `spc700_vm`.

#[path = "support/spc700_vm.rs"]
mod spc700_vm;

use aun_spc700::{CompileOptions, Spc700Output, compile_spc700};
use spc700_vm::{Spc700Vm, StopReason};

fn compile_and_run_spc(src: &str, release: bool) -> (Spc700Output, Spc700Vm) {
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let mut opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    opts.spc_header = Some(aun_link::SpcHeaderConfig::new("AUN SPC700 E2E", 0x0200));
    let out = compile_spc700(&prog, opts).expect("spc700 compile");
    let spc = out.spc_file.as_ref().expect("spc_file emitted");
    let mut vm = Spc700Vm::new();
    vm.load_spc(spc).expect("load .spc into spc700_vm");
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "expected HaltLoop on spc700_vm, got {stop:?}\nasm:\n{}",
        out.asm_listing
    );
    (out, vm)
}

#[test]
fn spc700_e2e_hw_mul_div_sdsp_writes_and_bcd() {
    let src = r#"
        target snes_apu : spc700 {
            space DirectPage @ 0x0000..0x00EF;
            stack HwStack    @ 0x0100..0x01FF;
            space Code       @ 0x0200..0x3FFF;
            space ARam       @ 0x4000..0xFFBF;
        }

        volatile static mut DSPADDR: u8 @ 0x00F2;
        volatile static mut DSPDATA: u8 @ 0x00F3;
        static mut OUT: [u8; 8] @ 0x5000;

        fn dsp_write(reg: u8, val: u8) {
            DSPADDR = reg;
            DSPDATA = val;
        }

        pub fn main() {
            // Hardware MUL YA & DIV YA, X
            let m: u8 = 13u8 *% 17u8; // 221
            let q: u8 = m / 10u8;     // 22
            let r: u8 = m % 10u8;     // 1
            OUT[0] = m;
            OUT[1] = q;
            OUT[2] = r;

            // S-DSP register writes (MVOLL $0C, MVOLR $1C, KON $4C)
            dsp_write(0x0Cu8, 0x7Fu8);
            dsp_write(0x1Cu8, 0x7Fu8);
            dsp_write(0x4Cu8, 0x01u8);

            // Portable BCD<4>
            let mut sc: bcd<4> = 995;
            sc = sc +% (17 as bcd<4>);
            let raw: u16 = sc as u16;
            OUT[3] = (raw & 0xFFu16) as u8;
            OUT[4] = (raw >> 8u16) as u8;
        }
    "#;
    let (_out, vm) = compile_and_run_spc(src, true);
    assert_eq!(vm.aram[0x5000], 221);
    assert_eq!(vm.aram[0x5001], 22);
    assert_eq!(vm.aram[0x5002], 1);
    assert_eq!(vm.dsp_regs[0x0C], 0x7F);
    assert_eq!(vm.dsp_regs[0x1C], 0x7F);
    assert_eq!(vm.dsp_regs[0x4C], 0x01);
    let sc = (vm.aram[0x5003] as u16) | ((vm.aram[0x5004] as u16) << 8);
    assert_eq!(sc, 1012);
}

#[test]
fn spc700_e2e_example_snes_spc700_initializes_brr_and_keys_on_notes() {
    let src = include_str!("../../../examples/snes_spc700.aun");
    let prog = aun_front::compile_str(0, src).expect("front-end compile snes_spc700.aun");
    let mut opts = CompileOptions::release();
    opts.spc_header = Some(aun_link::SpcHeaderConfig::new("SNES_SPC700", 0x0200));
    let out = compile_spc700(&prog, opts).expect("spc700 compile snes_spc700.aun");
    let spc = out.spc_file.as_ref().expect("spc_file");
    assert_eq!(spc[256 + 0x00F0], 0x0A, "TEST ($00F0) must default to 0x0A");
    assert_eq!(
        spc[256 + 65536 + 0x6C],
        0x60,
        "initial DSP FLG ($6C) must disable echo writes"
    );

    let mut vm = Spc700Vm::new();
    vm.load_spc(spc).expect("load snes_spc700.spc");
    let _ = vm.run(100_000);

    // Verify BRR directory ($3000 -> $3100), BRR header (0xB3), S-DSP DIR ($5D = 0x30), and KON ($4C = 0x01).
    assert_eq!(vm.aram[0x3000], 0x00);
    assert_eq!(vm.aram[0x3001], 0x31);
    assert_eq!(vm.aram[0x3100], 0xB3);
    assert_eq!(vm.dsp_regs[0x5D], 0x30);
    assert_eq!(vm.dsp_regs[0x6C], 0x20);
    assert!(
        vm.dsp_writes.iter().any(|&(r, v)| r == 0x4C && v == 0x01),
        "expected S-DSP Voice 0 Key-On ($4C = 0x01)"
    );
}
