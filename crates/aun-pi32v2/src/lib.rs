//! JieLi `pi32v2` (32-bit RISC/DSP, e.g. AC791N / WL82 / M-VAVE FM-1) linkable module backend.
//!
//! Architecture highlights:
//! - **Uchiguri static state frames via `r15`**: preserves Aun's stack-frame-free static
//!   overlay model on 32-bit `pi32v2`. All locals, SSA temporaries, and mutable globals
//!   live in a single statically sized buffer accessed via `[r15+offset]` (or register-indexed
//!   for offsets beyond immediate range).
//! - **Two state-management modes**:
//!   - [`StateModel::StaticBss`] *(default)*: places `__aun_ram` in `.data`/`.bss` and loads
//!     its address via `r15 = __aun_ram` on `pub fn` entry. C callers use the exact Aun
//!     function signatures with zero extra arguments.
//!   - [`StateModel::Context`]: takes `void *ctx` as the first argument (`r15 = r0`) and
//!     emits `aun_state_init(void *ctx)`, enabling multiple instances and dual-core safety
//!     with zero heap allocation.
//! - **`.ram_text` placement (`SramCode` + `recursive`)**: matches `aun-arm` (Pico 2) —
//!   when an `sram_code` space is declared, `#[space(SramCode)]`, `#[space(SramCode, recursive)]`
//!   (stopping at `#[cold]` or explicit `#[space(XipFlash)]`), and `#[hot]` functions are
//!   emitted into `.section .ram_text,"ax",@progbits`.
//! - **AC79 `mul64` erratum mitigation**: the final listing separates wide multiplies
//!   from preceding loads and waits for the product before subsequent loads.

pub mod backend;
pub mod codegen;
mod const_div;
pub mod header;
pub mod layout;
pub(crate) mod lir;
mod peephole;
mod phi_copy;
mod regalloc;
mod select_fuse;

pub use backend::Pi32v2Backend;

pub use codegen::{CompileOptions, Pi32v2Output, StateModel, compile_pi32v2};
pub use layout::{CodeSpace, GlobalLoc, LayoutPi32v2, compute_layout};
