//! Self-contained Z80 machine-code E2E verification test suite.

use aun_z80::{CompileOptions, compile_z80, compile_z80_sdasz80};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../support/z80_vm.rs"]
mod z80_vm;

use z80_vm::*;

fn release_no_shadow() -> CompileOptions {
    CompileOptions {
        no_shadow_regs: true,
        ..CompileOptions::release()
    }
}

fn slice_fn<'a>(asm: &'a str, label: &str, next_sep: &str) -> &'a str {
    let start = asm.find(label).expect(label);
    let end = asm[start + 1..]
        .find(next_sep)
        .map_or(asm.len(), |o| start + 1 + o);
    &asm[start..end]
}

fn check_pack_effort(
    src: &str,
    compile: impl Fn(&aun_ir::IrProgram, bool) -> Result<aun_z80::LinkOutput, String>,
) {
    // #662: one byte of secondary capacity cannot hold an aligned image.
    let tight = aun_front::compile_str(0, &src.replace("0xD6FF", "0xD600")).unwrap();
    for max in [false, true] {
        let err = compile(&tight, max).expect_err("impossible overlay should fail");
        assert!(err.contains("exceeds"), "{err}");
        assert_eq!(err.contains("--pack-effort=max"), !max, "{err}");
    }
}

fn fn_span_bytes(out: &aun_z80::LinkOutput, name: &str) -> u16 {
    let start = out.symbols[name];
    let next = out
        .symbols
        .values()
        .copied()
        .filter(|&a| a > start)
        .min()
        .unwrap_or(out.code_origin + out.resident_bin.len() as u16);
    next - start
}

/// Checks that the whole image (resident part and overlays) is at most `max` bytes.
///
/// This replaces checks for particular instructions: how the code is made may change, but the
/// result must not get worse. Lower `max` when the output gets smaller. `--nocapture` shows the
/// current sizes. A "was N" comment gives the size that the direct codegen, which VMIR replaced,
/// reached for the same program.
#[track_caller]
fn assert_code_size(out: &aun_z80::LinkOutput, max: usize) {
    let size = out.resident_bin.len() + out.overlays.iter().map(|o| o.bin.len()).sum::<usize>();
    let at = std::panic::Location::caller();
    eprintln!("code size {}:{}: {size} (max {max})", at.file(), at.line());
    assert!(
        size <= max,
        "the output grew to {size} bytes (at most {max} expected):\n{}",
        out.asm_listing
    );
}

mod abi_call_layout;
mod arith_bit_bcd;
mod bcd;
mod bits_and_aggregates;
mod blit_loops;
mod bresenham_loops;
mod call_args;
mod checks_and_budgets;
mod code_size;
mod compare;
mod concat_carry;
mod countdown_loops;
mod enums_and_structs;
mod fixed_point;
mod index_reg_cursors;
mod index_reg_params;
mod inline_asm;
mod inlining_and_outlining;
mod interrupts;
mod io_and_bank;
mod ix_iy_array;
mod ldir_copies;
mod linking_and_startup;
mod loop_carried_values;
mod loop_osr;
mod mul_div_shift;
mod overlay_asm;
mod overlay_clone_opt;
mod overlay_spaces;
mod page_aligned_tables;
mod register_reuse;
mod saturate_and_clamp;
mod short_circuit_bool;
mod state_machines;
mod static_memory_access;
mod volatile_loops;

#[path = "../support/tracking_bench.rs"]
mod tracking_bench;

#[path = "../support/lir_effects.rs"]
mod lir_effects;
mod shadow_regs;
mod state_exit;
mod swap_boundary;
mod vmir_complete;
mod vmir_coverage;
mod vmir_loops;
mod volatile_copy;
