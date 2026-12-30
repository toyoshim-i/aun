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

mod abi_call_layout;
mod abi_call_layout_2;
mod arith_bit_bcd;
mod arith_bit_bcd_2;
mod bits_and_aggregates;
mod ix_iy_array;
mod ix_iy_array_2;
mod loop_osr;
mod loop_osr_2;
mod opt_misc;
mod opt_misc_2;
mod opt_misc_3;
mod opt_misc_4;
mod opt_misc_5;
mod opt_misc_6;
mod opt_misc_7;
mod opt_misc_8;
mod overlay_asm;
mod overlay_asm_2;
mod overlay_clone_opt;

#[path = "../support/tracking_bench.rs"]
mod tracking_bench;

mod issue659_665;
#[path = "../support/lir_effects.rs"]
mod lir_effects;
mod shadow_regs;
mod state_exit;
mod swap_boundary;
mod vmir_complete;
mod vmir_coverage;
mod volatile_copy;
