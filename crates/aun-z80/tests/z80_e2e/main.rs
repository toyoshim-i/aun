//! Self-contained Z80 machine-code E2E verification test suite.

use aun_z80::{CompileOptions, compile_z80, compile_z80_sdasz80};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../support/z80_vm.rs"]
mod z80_vm;

use z80_vm::*;

mod abi_call_layout;
mod arith_bit_bcd;
mod ix_iy_array;
mod loop_osr;
mod opt_misc;
mod overlay_asm;

#[path = "../support/tracking_bench.rs"]
mod tracking_bench;

#[path = "../support/lir_effects.rs"]
mod lir_effects;
