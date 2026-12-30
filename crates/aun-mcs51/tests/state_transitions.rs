//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

#[path = "support/mcs51_vm.rs"]
mod mcs51_vm;

use aun_mcs51::{CompileOptions, compile_mcs51};
use mcs51_vm::{Mcs51Vm, StopReason};

const TARGET: &str = r#"
target board : mcs51(ch559) {
    space Data  : data  @ 0x08..0x7F;
    space IData : idata @ 0x80..0xFF;
    space XData : xdata @ 0x0000..0x17FF;
    stack IStack @ 0x80..0xFF;
}
#[space(XData)] static mut OUT: [u8; 2] @ 0x0100;
pub fn main() {
    let r: u16 = run_transitions();
    OUT[0] = (r & 0xFFu16) as u8;
    OUT[1] = (r >> 8u16) as u8;
}
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    let src = format!("{TARGET}{PROGRAM}");
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_mcs51(&prog, opts).expect("compile_mcs51");
        let mut vm = Mcs51Vm::new();
        vm.load_elf(&out.elf_bytes).expect("load");
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(
            u16::from_le_bytes([vm.xram[0x100], vm.xram[0x101]]),
            3230,
            "release={release}"
        );
    }
}
