<p align="center">
  <img src="docs/assets/aun-icon.png" alt="Aun — Z80 Systems Programming Language" width="160" />
</p>

# Aun

**Aun** is a systems programming language and integrated toolchain designed for 8-bit retro/embedded targets — **Z80** and **MCS-51 (WCH CH559 / E8051)** (with future support for 8086 and 68000) — centered on **first-class state machines** and **static memory layout**.

## Overview

- **8-Bit-First Type System**: Strict integer widths (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `bool`) with no implicit 16-bit promotion, first-class fixed-point types (`q8_8`, `q10_6`, `fixed<Base, FracBits>`), packed `bcd<N>`, second-class references (`&T` / `&mut T`), ROM slices (`&const [T]`), and SoA-capable `Pool<T, N>` with 1-byte `Handle<T>`.
- **First-Class State Machines**: Built-in `machine`, `state`, and `transitions` with zero-overhead static transition verification and optional debug-only dynamic checks.
- **Static RAM Overlay (*Uchiguri*)**: Whole-program call-graph and state-tree interference analysis assigns non-overlapping static RAM addresses without stack frames.
- **Guaranteed Stack Bound**: With no stack frames, the stack only holds return addresses, register saves and interrupt entry, so the compiler proves the program's worst-case stack depth at compile time from the code it finally emits, including interrupt priorities that can nest, and fails the build if it exceeds the target's declared `stack` region. Recursion is rejected unless bounded via `#[reentrant(max_depth = N)]`. External assembly routines can declare explicit `#[stack(N)]` contracts.
- **Hardware-Aware Target Definitions**: Declarative memory spaces (flat/banked Z80 spaces or Harvard MCS-51 `Data`/`IData`/`XData`/`Code`/`Sfr`/`Sbit`), bank groups, interrupt controllers, and code overlay slots checked at compile time.
- **Integrated Toolchain**: Written in Rust with a built-in IR interpreter (`aun test`), whole-program optimizing Z80 (`aun-z80`) and MCS-51 (`aun-mcs51`) backends, and integrated assemblers/linkers (flat `.bin`, relocatable SDASZ80, and Intel HEX `.ihx`).

## Documentation

- [Design Specification v1.0](docs/design-spec.md) — Architectural decisions, overview, and roadmap
- [Compiler Internals](docs/internals.md) — 5-layer compiler pipeline, MIR optimizer, *Uchiguri* RAM overlay, register promotion, peephole, and relocatable SDASZ80 emitter
- [Language Reference v0.1](docs/language-reference.md) — Grammar, types, fixed-point, borrow rules, `Pool`/`Handle`, state machines, and FFI
- [Idiomatic Aun & Practical Cookbook](docs/idiomatic-aun.md) — Patterns for hierarchical state machines, `#[swap_boundary]` / `on_swap` overlays, `Pool`/`Handle` data modeling, banking/ISRs, and C/ASM migration
- [Target & Memory Specification v0.1](docs/target-and-memory.md) — Target DSL, *Uchiguri* static RAM overlay, bank/interrupt safety, and code overlays
- [IR & Interpreter Specification v0.1](docs/ir-and-interpreter.md) — `aun-ir`, optimization passes, and `aun test` host interpreter
- [Z80 Backend & Assembler Specification v0.1](docs/z80-backend.md) — WPO-ABI, Z80 codegen, built-in SDASZ80-compatible assembler, linker, and T-state estimator
- [MCS-51 / WCH CH559 Backend Specification v0.1](docs/mcs51-backend.md) — E8051 1T codegen, Harvard pointer-space inference, *Uchiguri* IRAM/XData layout, and built-in Intel HEX assembler

## Examples & Benchmarks

Dual-purpose benchmarks/samples under [bench/suite/](bench/suite/) and application examples under `examples/` are verified on every test run:

- [bench/suite/entity_pool.aun](bench/suite/entity_pool.aun) (vs [C](bench/suite/entity_pool.c)) — <!-- TODO(#103): call this an SoA pool again once `soa` is implemented. --> Idiomatic `machine` + `Pool<Actor, 8>` + `Handle<T>` + `q8_8`/`q10_6` fixed-point + ROM `&const [q8_8]` tables + `#[test]`
- [bench/suite/mdxnt_drv.aun](bench/suite/mdxnt_drv.aun) (vs [C](bench/suite/mdxnt_drv.c)) — Full 1,080-line PC-88 YM2203 FM+SSG sound driver benchmark & ISR/C-ABI sample
- [bench/suite/game_tally.aun](bench/suite/game_tally.aun) (vs [C](bench/suite/game_tally.c)) & [bench/suite/sfx_dispatch.aun](bench/suite/sfx_dispatch.aun) (vs [C](bench/suite/sfx_dispatch.c)) — Shared-RAM struct & state-dispatch samples
- [examples/pc88_pinball_mvp.aun](examples/pc88_pinball_mvp.aun) — Single-file PC-88 target DSL, `Pool<Ball, 4>`, state machine, banks, and `#[test]` (`aun test examples/pc88_pinball_mvp.aun`)
- [examples/hsm_overlay_app/aun.toml](examples/hsm_overlay_app/aun.toml) — Multi-file 2-level nested HSM with `#[swap_boundary]`, `on_swap(ops: &const [LoadOp])`, state-scoped bank buffers, and `[overlay_asm]` (`aun build examples/hsm_overlay_app/aun.toml`)

Performance history is tracked separately with `./bench/run_bench.sh`: eight
workload families each have plain and idiomatic Aun variants, checked runtime
inputs, and CODE/RAM/stack/T-state measurements. MDXNT has a frozen assembly
reference as a separate long-term target. See [Benchmark tracking](bench/README.md)
for baselines, regression checks, and measurement definitions. SDCC comparisons
are no longer part of the tracking runner.

## Status

Phases 1–3, Layer 2 MIR optimization (`aun-ir::opt`), *Uchiguri* static RAM overlay + register promotion, relocatable `--format sdasz80` output (SDCC `--sdcccall(1)` C ABI compatible), and the MCS-51 / WCH CH559 backend (`aun-mcs51` with built-in Intel HEX assembler) are implemented and verified on real PC-8801 software (`bbb88` and the `mdxnt` YM2203 OPN sound driver) as well as CH559 firmware validated on `sim559`. See [Compiler Internals](docs/internals.md) and [MCS-51 Backend](docs/mcs51-backend.md) for the current architecture.
