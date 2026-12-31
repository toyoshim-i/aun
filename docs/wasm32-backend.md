---
id: wasm32-backend
title: WebAssembly (wasm32) Backend
summary: WebAssembly 1.0 MVP codegen, standalone .wasm and relocatable .o output, linear-memory Uchiguri state frames (StaticBss and --context), and C header generation.
category: guide
---
# WebAssembly (`wasm32`) Backend

The `aun-wasm` backend compiles Aun programs directly into self-contained WebAssembly 1.0 MVP binaries (`.wasm`) and relocatable object files (`.o`) with zero external C/Emscripten toolchain dependencies.

## Target Declaration

```aun
target web : wasm32 {}
```

- **Data layout**: 32-bit little-endian linear memory (`pointer_bytes = 4`, `slice_bytes = 8`).
- **Variant**: `wasm32` / `wasm32(mvp)` (Core WebAssembly 1.0 MVP).

## State Models

Matching `aun-aarch64` and `aun-pi32v2`, `aun-wasm` supports two state models:

1. **`StaticBss`** *(default)*:
   - Places immutable ROM tables in `.rodata` (starting at linear-memory address `1024`, preserving a 1 KiB null-guard) and mutable globals + *Uchiguri* static frames in `__aun_ram`.
   - Exported functions (`#[export]` / `#[export("alias")]`, `main`, `#[entry]`) keep their exact Aun parameter signatures. Plain `pub fn` controls Aun module visibility only; non-exported helpers across linked modules are kept internal and eligible for whole-program optimization and DCE.
2. **`--context`** (`StateModel::Context`):
   - Every function receives `ctx: i32` (linear-memory pointer to a caller-provided state buffer of `total_ram_bytes` bytes) as its first argument.
   - Exports `aun_state_init(ctx: i32)` to initialize non-zero mutable globals and zero-fill the BSS tail, enabling multi-instance and zero-heap AudioWorklet / worker usage.

## Output Formats

| CLI Flag | Format | Artifacts | Use Case |
| --- | --- | --- | --- |
| `--format wasm` *(default)* | Standalone `.wasm` | `.wasm`, `.wat`, `.d.ts`, `.h` | Browser JS, AudioWorklet, Wasmtime |
| `--format wasm-o` | Relocatable `.o` (`linking` v2 + `reloc.CODE`) | `.o`, `.rs`, `.h` | Direct static linking into Rust `wasm32-unknown-unknown` via `build.rs` + `rust-lld` |

## ABI & Codegen

- **Scalar locals & SSA values** (`u8`/`i8`/`u16`/`i16`/`u32`/`i32`/`bool`/`&T`/`fixed<*, N>`): mapped directly to Wasm `local` (`i32`), delegating hardware register allocation to the host Wasm JIT (V8 / Cranelift).
- **Slices (`&[T]` / `&mut [T]`)**: passed as `(ptr: i32, len: i32)` parameter pairs.
- **32-bit fixed-point (`fixed<i32, N>` / `fixed<u32, N>`)**: lowered to native Wasm `i64` arithmetic (`i64.mul`, `i64.shr_s`/`i64.shr_u`, `i64.div_s`/`i64.div_u`).
- **Control flow**: structured `if`/`else` and natural `loop` reconstruction via `aun-ir::cfg` dominator/loop analysis, with a universal `loop { block { br_table } }` fallback for irreducible CFGs.
- **Indirect calls (`fn(...)` pointers)**: lowered via Wasm `funcref` Table + Element section (`call_indirect`).
- **Explicit Exports & DCE**: Only `#[export]` / `#[export("alias")]`, `main`, `#[entry]` (plus `aun_state_init` under `--context`) are exported in `.wasm` / `.o` / `.d.ts` / `.h` / `.rs`. Unused `pub fn` helpers and dead globals across linked modules are stripped by whole-program DCE.
- **Imports**: `extern "C"` functions are imported from module `"env"`.
