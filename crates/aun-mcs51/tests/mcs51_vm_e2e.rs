//! Self-contained MCS-51 / CH559 E2E tests running compiled ELF32 outputs on the built-in `mcs51_vm`.

#[path = "support/mcs51_vm.rs"]
mod mcs51_vm;

use aun_mcs51::{CompileOptions, compile_mcs51};
use mcs51_vm::{Mcs51Vm, StopReason};

fn run_elf_on_vm(src: &str, release: bool) -> Mcs51Vm {
    let prog = aun_front::compile_str(0, src).expect("front-end compile");
    let opts = if release {
        CompileOptions::release()
    } else {
        CompileOptions::debug()
    };
    let out = compile_mcs51(&prog, opts).expect("mcs51 compile");
    let mut vm = Mcs51Vm::new();
    vm.load_elf(&out.elf_bytes)
        .expect("load ELF32 into mcs51_vm");
    // Poison IRAM and XRAM before boot to mirror uninitialized real CH559 RAM (#965).
    vm.iram.fill(0xA5);
    vm.xram[..0x1800].fill(0xA5);
    let stop = vm.run(200_000);
    assert!(
        matches!(stop, StopReason::HaltLoop(_)),
        "expected HaltLoop, got {stop:?}\nasm:\n{}",
        out.asm_listing
    );
    vm
}

#[test]
fn mcs51_vm_e2e_variant_ch559_arithmetic_loops_and_bcd() {
    let src = r#"
        target board : mcs51(ch559) {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 8] @ 0x0100;

        fn sum_to(n: u8) -> u16 {
            let mut acc: u16 = 0u16;
            let mut i: u8 = 1u8;
            while i <= n {
                acc = acc +% (i as u16);
                i = i +% 1u8;
            }
            acc
        }

        pub fn main() {
            let m: u8 = 13u8 *% 17u8; // 221
            let s: u16 = sum_to(10u8); // 55
            OUT_X[0] = m;
            OUT_X[1] = m / 10u8; // 22
            OUT_X[2] = m % 10u8; // 1
            OUT_X[3] = (s & 0xFFu16) as u8; // 55
            OUT_X[4] = (s >> 8u16) as u8;   // 0
        }
    "#;
    for release in [false, true] {
        let vm = run_elf_on_vm(src, release);
        assert_eq!(vm.xram[0x0100], 221, "release={release}");
        assert_eq!(vm.xram[0x0101], 22, "release={release}");
        assert_eq!(vm.xram[0x0102], 1, "release={release}");
        assert_eq!(vm.xram[0x0103], 55, "release={release}");
        assert_eq!(vm.xram[0x0104], 0, "release={release}");
    }
}

#[test]
fn mcs51_vm_e2e_machine_pool_and_mixed_slices() {
    let src = r#"
        target board : mcs51(ch559) {
            space Data  : data  @ 0x08..0x7F;
            space IData : idata @ 0x80..0xFF;
            space XData : xdata @ 0x0000..0x17FF;
            stack IStack @ 0x80..0xFF;
        }

        #[space(XData)] static mut OUT_X: [u8; 4] @ 0x0120;

        fn sum_bytes(s: &const [u8]) -> u8 {
            let mut acc: u8 = 0u8;
            let mut i: u16 = 0u16;
            while i < s.len() {
                acc = acc +% s[i];
                i = i +% 1u16;
            }
            acc
        }

        pub fn main() {
            #[space(XData)]
            let mut buf: [u8; 3] = [10u8, 20u8, 30u8];
            let rom_s: &const [u8] = b"\x01\x02\x03\x04";
            OUT_X[0] = sum_bytes(rom_s);
            OUT_X[1] = sum_bytes(&buf);
        }
    "#;
    for release in [false, true] {
        let vm = run_elf_on_vm(src, release);
        assert_eq!(vm.xram[0x0120], 10, "release={release}");
        assert_eq!(vm.xram[0x0121], 60, "release={release}");
    }
}
