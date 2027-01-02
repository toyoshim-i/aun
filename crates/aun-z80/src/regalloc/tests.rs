use super::*;
use crate::analysis::ProgramAnalysis;
use aun_ir::IrProgram;
use std::collections::HashMap;

fn compile(src: &str) -> IrProgram {
    aun_front::compile_str(0, src).expect("front")
}

fn index_of(prog: &IrProgram, name: &str) -> usize {
    prog.functions.iter().position(|f| f.name == name).unwrap()
}

#[test]
fn clobbers_are_exact_for_compiled_functions() {
    let prog = compile(
        r#"
        static mut OUT: u8;
        #[inline(never)]
        fn leaf(x: u8) -> u8 { x +% 1u8 }
        #[inline(never)]
        fn store(x: u8) { OUT = leaf(x); }
        pub fn main() { store(3u8); }
        "#,
    );
    let analysis = ProgramAnalysis::analyze(&prog);
    for name in ["leaf", "store"] {
        let mask = analysis.fn_clobbers[index_of(&prog, name)];
        assert!(!mask.intersects(RegMask::BC), "{name}: {mask:?}");
        assert!(analysis.no_bc_fns(&prog).contains(name), "{name}");
    }
}

#[test]
fn an_uncompiled_function_on_a_call_cycle_changes_everything() {
    let prog = compile(
        r#"
        #[reentrant]
        #[inline(never)]
        fn down(x: u8) -> u8 { if x == 0u8 { 0u8 } else { across(x -% 1u8) } }
        #[reentrant]
        #[inline(never)]
        fn across(x: u8) -> u8 { down(x) +% 1u8 }
        #[inline(never)]
        fn leaf(x: u8) -> u8 { x +% 1u8 }
        pub fn main() -> u8 { down(3u8) +% leaf(1u8) }
        "#,
    );
    let analysis = ProgramAnalysis::analyze(&prog);
    let mut preserve_ix = vec![false; prog.functions.len()];
    let (down, across, leaf) = (
        index_of(&prog, "down"),
        index_of(&prog, "across"),
        index_of(&prog, "leaf"),
    );
    preserve_ix[across] = true;
    let masks = compute_fn_clobbers(&prog, &analysis.fns, &preserve_ix, &HashMap::new());
    let common = RegMask::MAIN_CALLER_SAVED
        .union(RegMask::SHADOW_ALL)
        .union(RegMask::IY);
    assert!(masks[down].contains(common.union(RegMask::IX)));
    assert!(masks[across].contains(common));
    // `leaf` is compiled before its callers, so nobody has to guess about it.
    assert!(!masks[leaf].intersects(RegMask::BC));

    // Once both are compiled, only what they really change is left.
    let compiled: HashMap<u32, RegMask> =
        prog.functions.iter().map(|f| (f.id, RegMask::A)).collect();
    let masks = compute_fn_clobbers(&prog, &analysis.fns, &preserve_ix, &compiled);
    assert!(!masks[down].intersects(RegMask::BC.union(RegMask::SHADOW_ALL)));
}
