//! ARM Cortex-M33 (ARMv8-M Mainline Thumb-2) backend for Raspberry Pi Pico 2 (RP2350)
//! and other Cortex-M targets.
//!
//! Architecture highlights:
//! - **State-frame (*Uchiguri*) model via `r9` base register**: static call-tree overlay frames
//!   live in SRAM (e.g. RP2350's zero-contention 4 KiB `SCRATCH_X` bank) and are accessed in
//!   1 cycle via `ldr`/`str [r9, #imm12]`, keeping hardware `sp` strictly for exceptions and
//!   `#[reentrant]` functions.
//! - **XIP Flash + SRAM-resident hot code (`VMA != LMA`)**: when an SRAM code space (such as
//!   `SramCode`) is declared, `#[hot]` functions, `#[interrupt]` handlers, and functions placed
//!   in that space execute at zero wait-states from SRAM while cold code stays in XIP Flash.
//!   Calls within the same space use 1-instruction `bl`; cross-space XIP ↔ SRAM calls use
//!   `movw r12` / `movt r12` / `blx r12`.
//! - **RP2350 boot & UF2 packaging**: emits an ARMv8-M vector table (with Thumb bit 0 set),
//!   a PICOBIN `IMAGE_DEF` block within the first 4 KiB of Flash, ELF32 (`EM_ARM`), flat `.bin`,
//!   and optional `.uf2` (RP2350 ARM-S family `0xE48BFF59`).

pub mod asm;
pub mod backend;
pub mod codegen;
pub mod layout;
pub(crate) mod lir;
pub(crate) mod lir_cfg;
mod overlay;
mod peephole;
mod peephole_cfg;
mod peephole_dsp;
mod peephole_loop;
mod peephole_post;
mod schedule;

pub use asm::{ArmAssembled, assemble_arm};
pub use backend::ArmBackend;
pub use codegen::{ArmOutput, CompileOptions, compile_arm};
pub use layout::{CodeSpace, GlobalLoc, LayoutArm, compute_layout};
