//! Self-contained WebAssembly (`wasm32`) backend for Aun (#284).
//!
//! Emits both:
//! - **Standalone `.wasm` modules** (`--format wasm`, default) with optional `.wat` text,
//!   `.d.ts` TypeScript bindings, and `.h` C99 headers — ready for browsers, AudioWorklet,
//!   and Wasmtime with zero external toolchains.
//! - **Relocatable `.o` object files** (`--format wasm-o`) following the WebAssembly Object
//!   File Linking Convention (`linking` v2 + `reloc.CODE` + `env.__linear_memory`), plus Rust
//!   `extern "C"` FFI declarations (`.rs`) for direct linking into `wasm32-unknown-unknown`
//!   crates via `rust-lld` (`wasm-ld`).
//!
//! Architecture highlights:
//! - **Wasm `local`s + Linear Memory *Uchiguri***: non-escaped scalar locals and SSA values
//!   map directly to Wasm `local` (`i32`), delegating hardware register allocation to the host
//!   JIT; mutable globals, escaped locals, aggregates, `machine`s, and `Pool`s live in linear
//!   memory (`StaticBss` or `--context`).
//! - **Native 64-bit fixed-point arithmetic**: `fixed<i32, N>` multiply/divide lowers directly
//!   to Wasm `i64.mul` / `i64.shr_s` / `i64.shr_u` / `i64.div_s`.

pub mod backend;
pub mod bindings;
pub(crate) mod cfg_struct;
pub mod codegen;
pub mod layout;
pub(crate) mod locals;
pub(crate) mod simd;
pub mod vm;
pub mod wasm_enc;

pub use backend::WasmBackend;

pub use codegen::{CompileOptions, StateModel, WasmOutput, WasmOutputFormat, compile_wasm};
pub use layout::{GlobalLoc, LayoutWasm, compute_layout};
