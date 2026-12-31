//! Hooks, payloads, and state statics of machine transitions, with the program all backends share.

mod support;

use aun_m68k::{CompileOptions, compile_m68k};
use support::m68k_vm::{M68kVm, StopReason};

const TARGET: &str = r#"
target md : m68k {
    space Rom @ 0x000000..0x03FFFF;
    space Ram @ 0xFF0000..0xFFF7FF;
    stack Ssp @ 0xFFF800..0xFFFFFE;
}
static mut OUT: u16 @ 0xFF0500;
pub fn main() { OUT = run_transitions(); }
"#;
const PROGRAM: &str = include_str!("../../aun-ir/testdata/state_transitions.aun");
const STATE_EXIT: &str = include_str!("../../aun-ir/testdata/state_exit.aun");
const CONCAT: &str = include_str!("../../aun-ir/testdata/concat.aun");
const SELF_TRANSITION: &str = include_str!("../../aun-ir/testdata/self_transition.aun");

fn check(program: &str, entry: &str, expected: u16) {
    let src = format!("{}{program}", TARGET.replace("run_transitions", entry));
    let prog = aun_front::compile_str(0, &src).expect("front-end compile");
    for release in [false, true] {
        let mut opts = if release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        opts.md_header = Some(aun_link::MdHeaderConfig::new("AUN M68K E2E"));
        let out = compile_m68k(&prog, opts).expect("compile_m68k");
        let mut vm = M68kVm::new();
        vm.load_rom(out.md_rom.as_ref().unwrap()).expect("load");
        assert!(matches!(vm.run(400_000), StopReason::HaltLoop(_)));
        assert_eq!(vm.read16(0xFF0500), expected, "release={release}");
    }
}

#[test]
fn hierarchical_transitions_run_hooks_and_copy_payloads() {
    check(PROGRAM, "run_transitions", 3230);
}

#[test]
fn transitions_end_the_handlers_of_the_states_they_leave() {
    check(STATE_EXIT, "run_state_exit", 24228);
}

#[test]
fn self_transitions_leave_the_state_and_enter_it_again() {
    check(SELF_TRANSITION, "run_self_transition", 53408);
}

#[test]
fn concatenation_carry_sums_and_rotates_match_the_interpreter() {
    check(CONCAT, "run_carry_sums", 57550);
    check(CONCAT, "run_rotates", 26995);
    check(CONCAT, "run_rotate_counts", 11932);
    check(CONCAT, "run_carry_chains", 63554);
    check(CONCAT, "run_concat_places", 26625);
}

#[test]
fn byte_carry_and_four_arguments() {
    let src = format!(
        "{}{}",
        TARGET.replace("run_transitions", "run"),
        r#"
 #[inline(never)]
 fn right_packed(x:u8,p:u8)->u16{ let mut a=x;
 let mut c:u1=p as u1;
 {c,a} >|>= 1u8;
 ((c as u16)<<8u16)|(a as u16)
 }
 #[inline(never)]
 fn adc_packed(a:u8,b:u8,p:u8)->u16{
 let c:u1=p as u1;
 let {co:u1,r:u8}=a+b+c;
 ((co as u16)<<8u16)|(r as u16)
 }
 #[inline(never)]
 fn mix(a:u8,b:u8,c:u8,d:u16)->u16{
 (a as u16)+%(b as u16)+%((c as u16)<<8u16)+%d
 }
 fn run()->u16{
 if mix(1,2,3,4)!=775 {return 1;}
 if right_packed(3,254)!=257 || right_packed(2,255)!=129 {return 2;}
 if adc_packed(254,1,255)!=256 || adc_packed(1,2,254)!=3 {return 3;}
 0
 }
 "#
    );
    let prog = aun_front::compile_str(0, &src).unwrap();
    let out = compile_m68k(&prog, CompileOptions::release()).unwrap();
    let body = |name: &str| {
        out.asm_listing
            .split_once(&format!("__fn_{name}:"))
            .unwrap()
            .1
            .split("    rts")
            .next()
            .unwrap()
    };
    let right = body("right_packed");
    assert!(
        right.contains("roxr.b #1") && !right.contains("lsl.b #7"),
        "{right}"
    );
    let adc = body("adc_packed");
    assert!(
        adc.contains("lsr.b #1") && !adc.contains("sne ") && !adc.contains("(a5)"),
        "{adc}"
    );
    let prologue = body("mix").split("_bb0:").next().unwrap();
    assert!(
        prologue.find("move.l d2,").unwrap() < prologue.find("(a5)").unwrap(),
        "{prologue}"
    );
    let mut vm = M68kVm::new();
    vm.load_rom(&out.resident_bin).unwrap();
    assert!(matches!(vm.run(400000), StopReason::HaltLoop(_)));
    assert_eq!(vm.read16(0xff0500), 0);
}
