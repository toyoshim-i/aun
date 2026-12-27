//! AArch64 (64-bit ARMv8-A) linkable module backend for macOS (Apple Silicon / Darwin)
//! and Linux AArch64.
//!
//! Architecture highlights:
//! - **Uchiguri static state frames via `x19`**: preserves Aun's stack-frame-free static
//!   overlay model on 64-bit AArch64. All locals, SSA temporaries, and mutable globals
//!   live in a single statically sized buffer accessed via `[x19, #offset]`.
//! - **Two state-management modes**:
//!   - [`StateModel::StaticBss`] *(default)*: places `__aun_ram` in `.data`/`.bss` and loads
//!     its PIC address via `adrp`/`add` on `pub fn` entry. C callers use the exact Aun
//!     function signatures with zero extra arguments.
//!   - [`StateModel::Context`]: takes `void *ctx` as the first AAPCS64 argument (`x0 -> x19`)
//!     and emits `aun_state_init(void *ctx)`, enabling multiple instances and full thread
//!     safety with zero heap allocation.
//! - **OS / object-format separation**: the target ISA is plain `target <name> : aarch64`;
//!   assembly dialect is selected via [`AsmDialect::Darwin`] (`--format darwin-s`, macOS
//!   Mach-O `_` prefix & `@PAGE`/`@PAGEOFF`) or [`AsmDialect::Elf`] (`--format elf-s`,
//!   Linux ELF `:lo12:`). Also generates a matching C99/C11 header (`.h`).

pub mod backend;
pub mod codegen;
pub mod header;
pub mod layout;
mod peephole;
mod util;

pub use backend::Aarch64Backend;

pub use codegen::{Aarch64Output, AsmDialect, CompileOptions, StateModel, compile_aarch64};
pub use layout::{GlobalLoc, LayoutAarch64, compute_layout};
