<p align="center">
  <img src="docs/assets/aun-icon.png" alt="Aun — Z80 Systems Programming Language" width="160" />
</p>

# Aun

**Aun** is a systems programming language and integrated toolchain designed for 8/16-bit retro/embedded targets — **Z80**, **MCS-51 (WCH CH559 / E8051)**, **MOS 6502 / Ricoh RP2A03 (Famicom / NES)**, **WDC 65C816 / Ricoh 5A22 (Super Famicom / SNES)**, and **Sony SPC700 (SNES S-SMP)** (with future support for 8086 and 68000) — centered on **first-class state machines** and **static memory layout**.

## Overview

- **8-Bit-First Type System**: Strict integer widths (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `bool`) with no implicit 16-bit promotion, first-class fixed-point types (`q8_8`, `q10_6`, `fixed<Base, FracBits>`), packed `bcd<N>`, second-class references (`&T` / `&mut T`), ROM slices (`&const [T]`), and SoA-capable `Pool<T, N>` with 1-byte `Handle<T>`.
- **First-Class State Machines**: Built-in `machine`, `state`, and `transitions` with zero-overhead static transition verification and optional debug-only dynamic checks.
- **Static RAM Overlay (*Uchiguri*)**: Whole-program call-graph and state-tree interference analysis assigns non-overlapping static RAM addresses without stack frames.
- **Guaranteed Stack Bound**: With no stack frames, the stack only holds return addresses, register saves and interrupt entry, so the compiler proves the program's worst-case stack depth at compile time from the code it finally emits, including interrupt priorities that can nest, and fails the build if it exceeds the target's declared `stack` region. Recursion is rejected unless bounded via `#[reentrant(max_depth = N)]`. External assembly routines can declare explicit `#[stack(N)]` contracts.
- **Hardware-Aware Target Definitions**: Declarative CPU variants (`target <name> : <arch>(<variant>)`), memory spaces (flat/banked Z80 spaces, Harvard MCS-51 `Data`/`IData`/`XData`/`Code`, or MOS 6502 `ZeroPage`/`Ram`/`PrgRom`), bank groups, interrupt controllers, and code overlay slots checked at compile time.
- **Integrated Toolchain**: Written in Rust with a built-in IR interpreter (`aun test`), whole-program optimizing Z80 (`aun-z80`), MCS-51 (`aun-mcs51`), MOS 6502 / RP2A03 / HuC6280 (`aun-6502`), WDC 65C816 / 5A22 (`aun-65816`), and Sony SPC700 (`aun-spc700`) backends, shared ELF32 linker & image converters (`aun-link`: `.elf`, flat `.bin`, relocatable SDASZ80, Intel HEX `.ihx`, iNES / NES 2.0 `.nes`, PC Engine HuCard `.pce`, SNES LoROM `.sfc`, and `.spc`), and built-in lightweight test VMs for all five ISAs.

## Documentation

- [Design Specification v1.0](docs/design-spec.md) — Architectural decisions, overview, and roadmap
- [Compiler Internals](docs/internals.md) — 5-layer compiler pipeline, MIR optimizer, *Uchiguri* RAM overlay, register promotion, peephole, and relocatable SDASZ80 emitter
- [Language Reference v0.1](docs/language-reference.md) — Grammar, types, fixed-point, borrow rules, `Pool`/`Handle`, state machines, and FFI
- [Idiomatic Aun & Practical Cookbook](docs/idiomatic-aun.md) — Patterns for hierarchical state machines, `#[swap_boundary]` / `on_swap` overlays, `Pool`/`Handle` data modeling, banking/ISRs, and C/ASM migration
- [Target & Memory Specification v0.1](docs/target-and-memory.md) — Target DSL, CPU variants, *Uchiguri* static RAM overlay, bank/interrupt safety, and code overlays
- [IR & Interpreter Specification v0.1](docs/ir-and-interpreter.md) — `aun-ir`, optimization passes, and `aun test` host interpreter
- [Common Linker & ELF32 Interchange](docs/linker-and-elf.md) — Post-WPO compile/link separation (`aun-link`), ELF32 `ET_REL`/`ET_EXEC`, and `.bin`/`.ihx`/`.nes` converters
- [Z80 Backend & Assembler Specification v0.1](docs/z80-backend.md) — WPO-ABI, Z80 codegen, built-in SDASZ80-compatible assembler, linker, and T-state estimator
- [MCS-51 / WCH CH559 Backend Specification v0.1](docs/mcs51-backend.md) — E8051 1T codegen, Harvard pointer-space inference, *Uchiguri* IRAM/XData layout, and built-in Intel HEX assembler
- [MOS 6502 / Famicom (RP2A03) Backend Specification v0.1](docs/mos6502-backend.md) — MOS 6502 / RP2A03 codegen, unified Zero Page / RAM *Uchiguri* layout, built-in assembler, and Famicom NROM/mapper `.nes` packaging
- [WDC 65C816 / Super Famicom (Ricoh 5A22) Backend Specification v0.1](docs/wdc65816-backend.md) — Native-mode 65C816 codegen, Direct Page / WRAM *Uchiguri* layout, built-in assembler, and SNES LoROM `.sfc` packaging
- [Sony SPC700 / SNES S-SMP Backend Specification v0.1](docs/spc700-backend.md) — SPC700 codegen with hardware `MUL YA` / `DIV YA, X`, Direct Page / ARAM *Uchiguri* layout, built-in assembler, and `.spc` audio output

## Examples & Benchmarks

Dual-purpose benchmarks/samples under [bench/suite/](bench/suite/) and application examples under `examples/` are verified on every test run:

- [bench/suite/entity_pool.aun](bench/suite/entity_pool.aun) (vs [C](bench/suite/entity_pool.c)) — <!-- TODO(#103): call this an SoA pool again once `soa` is implemented. --> Idiomatic `machine` + `Pool<Actor, 8>` + `Handle<T>` + `q8_8`/`q10_6` fixed-point + ROM `&const [q8_8]` tables + `#[test]`
- [bench/suite/mdxnt_drv.aun](bench/suite/mdxnt_drv.aun) (vs [C](bench/suite/mdxnt_drv.c)) — Full 1,080-line PC-88 YM2203 FM+SSG sound driver benchmark & ISR/C-ABI sample
- [bench/suite/game_tally.aun](bench/suite/game_tally.aun) (vs [C](bench/suite/game_tally.c)) & [bench/suite/sfx_dispatch.aun](bench/suite/sfx_dispatch.aun) (vs [C](bench/suite/sfx_dispatch.c)) — Shared-RAM struct & state-dispatch samples
- [examples/pc88_pinball_mvp.aun](examples/pc88_pinball_mvp.aun) — Single-file PC-88 target DSL, `Pool<Ball, 4>`, state machine, banks, and `#[test]` (`aun test examples/pc88_pinball_mvp.aun`)
- [examples/hsm_overlay_app/aun.toml](examples/hsm_overlay_app/aun.toml) — Multi-file 2-level nested HSM with `#[swap_boundary]`, `on_swap(ops: &const [LoadOp])`, state-scoped bank buffers, and `[overlay_asm]` (`aun build examples/hsm_overlay_app/aun.toml`)
- [examples/famicom_nrom.aun](examples/famicom_nrom.aun) — Playable Famicom / NES (`mos6502(rp2a03)`, NROM Mapper 0, CHR-RAM) demo with PPU/OAM DMA, `#[interrupt(Nmi)]`, `machine` (`Boot -> Attract -> Play`), joypad input, and live `bcd<4>` HUD score (`aun build --release examples/famicom_nrom.aun`)
- [examples/sfc_lorom.aun](examples/sfc_lorom.aun) — Playable Super Famicom / SNES (`wdc65816(5a22)`, LoROM 32 KB) demo in native 65C816 mode with S-PPU Mode 0 BG1 + OBJ sprites, BGR555 CGRAM palettes, `#[interrupt(Nmi)]`, Auto-Joypad, and live `bcd<4>` HUD score (`aun build --release examples/sfc_lorom.aun`)
- [examples/snes_spc700.aun](examples/snes_spc700.aun) — Playable Sony SPC700 (`spc700`) audio driver emitting a 66,048-byte `.spc` file with looping BRR square-wave sample, S-DSP ADSR envelope, Timer 0 sequencing, and `machine` state control (`aun build --release examples/snes_spc700.aun`)
- [examples/pce_hucard.aun](examples/pce_hucard.aun) — Playable PC Engine / TurboGrafx-16 (`mos6502(huc6280)`, 32 KiB HuCard `.pce`) demo with 7.16 MHz `CSH` boot, MPR banking, VCE 9-bit GRB palette, VDC 256×224 BG tilemap scrolling, and PSG waveform arpeggio (`aun build --release examples/pce_hucard.aun`)

Performance history is tracked separately with `./bench/run_bench.sh`: eight
workload families each have plain and idiomatic Aun variants, checked runtime
inputs, and CODE/RAM/stack/T-state measurements. MDXNT has a frozen assembly
reference as a separate long-term target. See [Benchmark tracking](bench/README.md)
for baselines, regression checks, and measurement definitions. SDCC comparisons
are no longer part of the tracking runner.

## Status

Phases 1–3, Layer 2 MIR optimization (`aun-ir::opt`), *Uchiguri* static RAM overlay + register promotion, relocatable `--format sdasz80` output (SDCC `--sdcccall(1)` C ABI compatible), the shared ELF32 linker & image converter crate (`aun-link`), the MCS-51 / WCH CH559 backend (`aun-mcs51`), and the MOS 6502 / Famicom RP2A03 backend (`aun-6502` with iNES `.nes` output) are implemented and verified on real PC-8801 software (`bbb88` and the `mdxnt` YM2203 OPN sound driver), CH559 firmware (`sim559` + built-in `mcs51_vm`), and Famicom NROM / UxROM E2E tests (built-in `mos6502_vm`). See [Compiler Internals](docs/internals.md), [Common Linker & ELF32](docs/linker-and-elf.md), [MCS-51 Backend](docs/mcs51-backend.md), and [MOS 6502 Backend](docs/mos6502-backend.md) for the current architecture.
