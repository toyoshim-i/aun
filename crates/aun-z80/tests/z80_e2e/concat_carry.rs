//! `u1`, bit concatenation, carry sums and rotates, with the program all backends share.

use super::*;

const CONCAT: &str = include_str!("../../../aun-ir/testdata/concat.aun");

const TARGET: &str = r#"
target board : z80 {
    space MainRam   @ 0x0100..0x9FFF;
    stack MainStack @ 0x9E00..0x9FFF;
}
"#;

fn check(entry: &str, expected: u16) {
    let src = format!("{TARGET}{CONCAT}\npub fn main() -> u16 {{ {entry}() }}\n");
    for goal in [aun_ir::OptGoal::Speed, aun_ir::OptGoal::Size] {
        let mut prog = aun_front::compile_str(0, &src).expect("front compile");
        prog.opt_goal = goal;
        for mut opts in [CompileOptions::debug(), CompileOptions::release()] {
            for no_shadow_regs in [false, true] {
                opts.no_shadow_regs = no_shadow_regs;
                let out = aun_z80::compile_z80_with_options(&prog, &[], opts.clone())
                    .expect("z80 compile");
                let mut cpu = Z80::new();
                let mut hal = MockHal::default();
                let start = out.code_origin as usize;
                cpu.ram[start..start + out.resident_bin.len()].copy_from_slice(&out.resident_bin);
                if let Some(&init) = out.symbols.get("__aun_startup_init") {
                    cpu.call(&mut hal, init, 0, 500_000);
                }
                cpu.call(&mut hal, out.symbols["main"], 0, 4_000_000);
                assert_eq!(cpu.hl(), expected, "{entry} {goal:?} {no_shadow_regs}");
            }
        }
    }
}

#[test]
fn carry_sums_match_the_interpreter() {
    check("run_carry_sums", 57550);
}

#[test]
fn rotates_match_the_interpreter() {
    check("run_rotates", 26995);
    check("run_rotate_counts", 11932);
}

#[test]
fn concatenated_places_match_the_interpreter() {
    check("run_concat_places", 26625);
}
