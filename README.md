<p align="center">
  <img src="docs/assets/aun-icon.png" alt="Aun — Retro & Embedded Systems Programming Language" width="160" />
</p>

# Aun

**Aun** is a systems programming language and integrated toolchain designed for 8/16/32/64-bit retro, embedded, and WebAssembly targets, centered on **first-class state machines**, **static memory layout (*Uchiguri*)**, and **whole-program optimizing ABIs (WPO-ABI)**.

## Supported Targets

| Architecture | Target Syntax / Variants | Example Platforms | Outputs | Status |
| --- | --- | --- | --- | :---: |
| **Z80** | `z80` | PC-8801, MSX, generic Z80 | `.bin`, `.elf`, SDASZ80 `.s` | ◎ |
| **MCS-51** | `mcs51`, `mcs51(ch559)` | WCH CH559, E8051 1T | `.ihx`, `.bin`, `.elf` | ◎ |
| **MOS 6502** | `mos6502`, `mos6502(rp2a03)`, `mos6502(huc6280)` | Famicom / NES, PC Engine / TG-16 | `.nes`, `.pce`, `.bin`, `.elf` | ○ |
| **WDC 65C816** | `wdc65816`, `wdc65816(5a22)` | Super Famicom / SNES | `.sfc`, `.bin`, `.elf` | △ |
| **Sony SPC700** | `spc700` | SNES S-SMP Audio CPU | `.spc`, `.bin`, `.elf` | △ |
| **Motorola 68000** | `m68k` | Mega Drive / Genesis, MVS, X68000 | `.bin`, `.elf`, `.md` (`--format md`) | ○ |
| **Intel 8086** | `i8086` | IBM PC / MS-DOS (`.COM`) | `.bin`, `.elf`, `.com` (`--format com`) | △ |
| **ARM Cortex-M33** | `arm(cortex_m33)` | Raspberry Pi Pico 2 (RP2350) | `.uf2`, `.bin`, `.elf` | ◎ |
| **AArch64** | `aarch64` | macOS (Apple Silicon) / Linux linkable modules | `.s` (`--format darwin-s`, `elf-s`), `.h` | ○ |
| **JieLi pi32v2** | `pi32v2`, `pi32v2(r3)` | M-VAVE FM-1 (AC791N / WL82) linkable modules | `.s`, `.h` | ◎ |
| **WebAssembly** | `wasm32`, `wasm32(mvp)` | Web / AudioWorklet / WASI modules | `.wasm`, `.o`, `.h` | ◎ |

- **◎ Production-proven**: Refined end-to-end through developing a complete original title (`bbb88`), a real-world YM2203 sound driver (`mdxnt`), WCH CH559 firmware libraries ([toyoshim/chlib](https://github.com/toyoshim/chlib)), and an RP2350/FM-1/Web synthesizer firmware ([toyoshim-i/tsc](https://github.com/toyoshim-i/tsc)).
- **○ Active / Real-world verified**: Validated on active real-world projects, including the Famicom/NES player and VST3 plugin in [toyoshim-i/tsc](https://github.com/toyoshim-i/tsc) and [toyoshim-i/RinGoTo](https://github.com/toyoshim-i/RinGoTo) (an Apple IIe emulator for X68000).
- **△ Experimental**: Playable sample demos build and run on emulators/players and built-in test VMs, though broader real-world verification and deeper codegen optimization are still in progress.

## Overview

- **8-Bit-First Type System**: Strict integer widths (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `bool`) with no implicit 16-bit promotion, first-class fixed-point types (`q8_8`, `q10_6`, `fixed<Base, FracBits>`), packed `bcd<N>`, second-class references (`&T` / `&mut T`), ROM slices (`&const [T]`), and SoA-capable `Pool<T, N>` with 1-byte `Handle<T>`.
- **First-Class State Machines**: Built-in `machine`, `state`, and `transitions` with zero-overhead static transition verification and optional debug-only dynamic checks.
- **Static RAM Overlay (*Uchiguri*)**: Whole-program call-graph and state-tree interference analysis assigns non-overlapping static RAM addresses without stack frames.
- **Whole-Program Optimizing ABI (WPO-ABI)**: Instead of enforcing a fixed C-style calling convention on internal functions, each backend synthesizes target-appropriate per-function register conventions and *Uchiguri* static parameter slots across the entire call graph—combined with interprocedural register clobber propagation (IPRA) and, on register-scarce targets like Z80, shared pointer-register conventions (such as keeping a struct pointer live in `IX` across helper calls with zero `push`/`pop` or argument shuffling). Small helpers stay clean and out-of-line without traditional call-frame overhead, while `pub fn` exports automatically bridge to standard platform C ABIs (such as SDCC `--sdcccall(1)`, AAPCS, or WebAssembly module exports).
- **Guaranteed Stack Bound**: With no stack frames, the stack only holds return addresses, register saves and interrupt entry, so the compiler proves the program's worst-case stack depth at compile time from the code it finally emits, including interrupt priorities that can nest, and fails the build if it exceeds the target's declared `stack` region. Recursion is rejected unless bounded via `#[reentrant(max_depth = N)]`. External assembly routines can declare explicit `#[stack(N)]` contracts.
- **Hardware-Aware Target Definitions**: Declarative CPU variants (`target <name> : <arch>(<variant>)`), memory spaces (flat/banked Z80 spaces, Harvard MCS-51 `Data`/`IData`/`XData`/`Code`, or MOS 6502 `ZeroPage`/`Ram`/`PrgRom`), bank groups, interrupt controllers, and code overlay slots checked at compile time.
- **Integrated Toolchain**: Written in Rust with a built-in IR interpreter (`aun test`), whole-program optimizing Z80 (`aun-z80`), MCS-51 (`aun-mcs51`), MOS 6502 / RP2A03 / HuC6280 (`aun-6502`), WDC 65C816 / 5A22 (`aun-65816`), Sony SPC700 (`aun-spc700`), Motorola 68000 (`aun-m68k`), Intel 8086 (`aun-i8086`), ARM Cortex-M33 (`aun-arm`), AArch64 (`aun-aarch64`), JieLi `pi32v2` (`aun-pi32v2`), and WebAssembly `wasm32` (`aun-wasm`) backends, shared ELF32 linker & image converters (`aun-link`: `.elf`, flat `.bin`, relocatable SDASZ80, Intel HEX `.ihx`, iNES / NES 2.0 `.nes`, PC Engine HuCard `.pce`, SNES LoROM `.sfc`, `.spc`, Mega Drive `.md`, MS-DOS `.com`, and RP2350/RP2040 `.uf2`), Darwin/ELF AArch64 and JieLi `pi32v2` `.s` + C `.h` emission, standalone `.wasm` / relocatable `.o` emission, and built-in lightweight test VMs for all eleven ISAs.

## Documentation

- [Design Specification](docs/design-spec.md) — Architectural decisions, overview, and roadmap
- [Compiler Internals](docs/internals.md) — 5-layer compiler pipeline, MIR optimizer, auto-clustering & parallel compilation, 2-level disk cache, *Uchiguri* RAM overlay, peephole, and linkers
- [Language Reference](docs/language-reference.md) — Grammar, types, fixed-point, borrow rules, `Pool`/`Handle`, state machines, and FFI
- [Idiomatic Aun & Practical Cookbook](docs/idiomatic-aun.md) — Patterns for hierarchical state machines, `#[swap_boundary]` / `on_swap` overlays, `Pool`/`Handle` data modeling, banking/ISRs, and C/ASM migration
- [Target & Memory Specification](docs/target-and-memory.md) — Target DSL, CPU variants, *Uchiguri* static RAM overlay, bank/interrupt safety, and code overlays
- [IR & Interpreter Specification](docs/ir-and-interpreter.md) — `aun-ir`, optimization passes, and `aun test` host interpreter
- [Common Linker & ELF32 Interchange](docs/linker-and-elf.md) — Post-WPO compile/link separation (`aun-link`), ELF32 `ET_REL`/`ET_EXEC`, and target image converters
- [Z80 Backend & Assembler Specification](docs/z80-backend.md) — Z80 WPO-ABI, Z80 codegen, built-in SDASZ80-compatible assembler, linker, and T-state estimator
- [MCS-51 / WCH CH559 Backend Specification](docs/mcs51-backend.md) — E8051 1T codegen, Harvard pointer-space inference, *Uchiguri* IRAM/XData layout, and built-in Intel HEX assembler
- [MOS 6502 / Famicom (RP2A03) / PC Engine (HuC6280) Backend Specification](docs/mos6502-backend.md) — MOS 6502 / RP2A03 / HuC6280 codegen, unified Zero Page / RAM *Uchiguri* layout, built-in assembler, and `.nes` / `.pce` packaging
- [WDC 65C816 / Super Famicom (Ricoh 5A22) Backend Specification](docs/wdc65816-backend.md) — Native-mode 65C816 codegen, Direct Page / WRAM *Uchiguri* layout, built-in assembler, and SNES LoROM `.sfc` packaging
- [Sony SPC700 / SNES S-SMP Backend Specification](docs/spc700-backend.md) — SPC700 codegen with hardware `MUL YA` / `DIV YA, X`, Direct Page / ARAM *Uchiguri* layout, built-in assembler, and `.spc` audio output
- [Motorola 68000 Backend Specification](docs/m68k-backend.md) — Big-endian 68000 codegen, 32-bit address space, even-aligned *Uchiguri* RAM layout, built-in assembler, and `--format md` Mega Drive ROM packaging
- [Intel 8086 Backend Specification](docs/i8086-backend.md) — Real-mode Tiny-model 8086 codegen, automatic `ES` far-segment inference for 20-bit physical addresses, built-in assembler, and `--format com` MS-DOS `.COM` packaging
- [ARM Cortex-M33 Backend Specification](docs/arm-backend.md) — ARMv8-M Thumb-2 codegen for Raspberry Pi Pico 2 (RP2350), `r9`-pinned *Uchiguri* state frames, XIP Flash + SRAM-resident (`VMA != LMA`) hot/ISR code, PICOBIN `IMAGE_DEF`, and `.uf2` packaging
- [AArch64 Linkable Module Backend Specification](docs/aarch64-backend.md) — 64-bit ARMv8-A codegen for macOS (Apple Silicon) and Linux linkable modules (`--format darwin-s` / `elf-s`), `x19`-pinned *Uchiguri* state frames (`StaticBss` + `--context` multi-instance mode), and C header `.h` generation
- [JieLi pi32v2 Linkable Module Backend Specification](docs/pi32v2-backend.md) — 32-bit JieLi `pi32v2` (`r3`, M-VAVE FM-1 / AC791N) linkable modules (`.s` + `.h`), `r15`-pinned *Uchiguri* state frames (`StaticBss` + `--context`), `.ram_text` placement via `#[space(SramCode, recursive)]` / `#[hot]`, and AC79 `mul64` erratum mitigation
- [WebAssembly (`wasm32`) Backend Specification](docs/wasm32-backend.md) — Self-contained WebAssembly 1.0 MVP (`.wasm`) and relocatable `.o` codegen with zero external C/Emscripten dependencies, linear-memory *Uchiguri* state frames (`StaticBss` + `--context`), and C header `.h` generation

## Examples & Benchmarks

Dual-purpose benchmarks/samples under [bench/suite/](bench/suite/) and application examples under `examples/` are verified on every test run:

- [bench/suite/entity_pool.aun](bench/suite/entity_pool.aun) (vs [C](bench/suite/entity_pool.c)) — <!-- TODO(#103): call this an SoA pool again once `soa` is implemented. --> Idiomatic `machine` + `Pool<Actor, 8>` + `Handle<T>` + `q8_8`/`q10_6` fixed-point + ROM `&const [q8_8]` tables + `#[test]`
- [bench/suite/game_tally.aun](bench/suite/game_tally.aun) (vs [C](bench/suite/game_tally.c)) & [bench/suite/sfx_dispatch.aun](bench/suite/sfx_dispatch.aun) (vs [C](bench/suite/sfx_dispatch.c)) — Shared-RAM struct & state-dispatch samples
- [examples/pc88_pinball_mvp.aun](examples/pc88_pinball_mvp.aun) — Single-file PC-88 target DSL, `Pool<Ball, 4>`, state machine, banks, and `#[test]` (`aun test examples/pc88_pinball_mvp.aun`)
- [examples/hsm_overlay_app/aun.toml](examples/hsm_overlay_app/aun.toml) — Multi-file 2-level nested HSM with `#[swap_boundary]`, `on_swap(ops: &const [LoadOp])`, state-scoped bank buffers, and `[overlay_asm]` (`aun build examples/hsm_overlay_app/aun.toml`)
- [examples/famicom_nrom.aun](examples/famicom_nrom.aun) — Playable Famicom / NES (`mos6502(rp2a03)`, NROM Mapper 0, CHR-RAM) demo with PPU/OAM DMA, `#[interrupt(Nmi)]`, `machine` (`Boot -> Attract -> Play`), joypad input, and live `bcd<4>` HUD score (`aun build --release examples/famicom_nrom.aun`)
- [examples/sfc_lorom.aun](examples/sfc_lorom.aun) — Playable Super Famicom / SNES (`wdc65816(5a22)`, LoROM 32 KB) demo in native 65C816 mode with S-PPU Mode 0 BG1 + OBJ sprites, BGR555 CGRAM palettes, `#[interrupt(Nmi)]`, Auto-Joypad, and live `bcd<4>` HUD score (`aun build --release examples/sfc_lorom.aun`)
- [examples/snes_spc700.aun](examples/snes_spc700.aun) — Playable Sony SPC700 (`spc700`) audio driver emitting a 66,048-byte `.spc` file with looping BRR square-wave sample, S-DSP ADSR envelope, Timer 0 sequencing, and `machine` state control (`aun build --release examples/snes_spc700.aun`)
- [examples/pce_hucard.aun](examples/pce_hucard.aun) — Playable PC Engine / TurboGrafx-16 (`mos6502(huc6280)`, 32 KiB HuCard `.pce`) demo with 7.16 MHz `CSH` boot, MPR banking, VCE 9-bit GRB palette, VDC 256×224 BG tilemap scrolling, and PSG waveform arpeggio (`aun build --release examples/pce_hucard.aun`)
- [examples/megadrive.aun](examples/megadrive.aun) — Playable Sega Mega Drive / Genesis (`m68k`, `--format md`) demo with TMSS unlock, VDP Mode 5 Plane A scrolling, CRAM palette cycling, SN76489 PSG arpeggio, and Level 6 `#[interrupt(VBlank)]` (`aun build --release --format md examples/megadrive.aun`)
- [examples/dos_vga.aun](examples/dos_vga.aun) — Playable MS-DOS VGA Mode 13h (`i8086`, `--format com`) demo with automatic `ES = 0xA000` far-segment framebuffer rendering, `INT 10h` mode switching, `INT 16h` key wait, and clean `INT 21h` exit (`aun build --release --format com examples/dos_vga.aun`)
- [examples/pico2_arm.aun](examples/pico2_arm.aun) — Raspberry Pi Pico 2 (`arm(cortex_m33)`, RP2350 `.uf2`) demo with XIP Flash cold code, `SramCode`-resident `#[hot]` / `#[interrupt]` routines, `r9`-pinned `ScratchX` state frame, and SIO GPIO25 LED blinking (`aun build --release examples/pico2_arm.aun`)
- [examples/macos_aarch64_lib.aun](examples/macos_aarch64_lib.aun) — Apple Silicon macOS / Linux AArch64 (`aarch64`, `--format darwin-s` / `elf-s`, optional `--context`) linkable synth-voice module emitting `.s` + C header `.h` (`aun build --release --format darwin-s examples/macos_aarch64_lib.aun`)
- [examples/fm1_pi32v2_lib.aun](examples/fm1_pi32v2_lib.aun) — M-VAVE FM-1 (`pi32v2(r3)`, optional `--context`) linkable synth module with `#[space(SramCode, recursive)]` `.ram_text` placement emitting `.s` + C header `.h` for `fm1-base` (`aun build --release examples/fm1_pi32v2_lib.aun`)
- [examples/wasm_synth_lib.aun](examples/wasm_synth_lib.aun) — WebAssembly (`wasm32`, optional `--context`) standalone synth module emitting `.wasm` / relocatable `.o` + C header `.h` (`aun build --release examples/wasm_synth_lib.aun`)

Performance history is tracked separately with `./bench/run_bench.sh`: eight
workload families each have plain and idiomatic Aun variants, checked runtime
inputs, and CODE/RAM/stack/T-state measurements. See [Benchmark tracking](bench/README.md)
for baselines, regression checks, and measurement definitions. SDCC comparisons
are no longer part of the tracking runner.

## Editor Support (LSP & VS Code)

Aun includes a built-in Language Server (`aun lsp`) and a VS Code extension under [editors/vscode/](editors/vscode/) providing syntax highlighting, real-time diagnostics with embedded rule guides (`E001`–`E009`, `O001`, `W001`), Quick Fixes, Document Symbols, Go to Definition, and Hover.

### Install the `aun` CLI & Language Server

```bash
cargo install --path crates/aun-cli
```

Any LSP-capable editor (Neovim, Helix, Zed, etc.) can launch `aun lsp` over stdio.

### Install the VS Code Extension

```bash
cd editors/vscode
npm install
npx --yes @vscode/vsce package
code --install-extension aun-lang-*.vsix
```

To install into a specific VS Code profile only:

```bash
code --profile "<ProfileName>" --install-extension aun-lang-*.vsix
```

If `aun` is not on your `PATH`, set `aun.server.path` in VS Code settings to the path of the `aun` binary. See [editors/vscode/README.md](editors/vscode/README.md) for development and uninstall instructions.

## Status

Phases 1–3, Layer 2 MIR optimization (`aun-ir::opt`), *Uchiguri* static RAM overlay + register promotion, relocatable `--format sdasz80` output (SDCC `--sdcccall(1)` C ABI compatible), the shared ELF32 linker & image converter crate (`aun-link`), and all eleven ISA backends (`aun-z80`, `aun-mcs51`, `aun-6502` with RP2A03 & HuC6280, `aun-65816`, `aun-spc700`, `aun-m68k`, `aun-i8086`, `aun-arm`, `aun-aarch64`, `aun-pi32v2`, and `aun-wasm`) are implemented with built-in test VMs and end-to-end tests. See [Compiler Internals](docs/internals.md), [Common Linker & ELF32](docs/linker-and-elf.md), and the per-architecture backend guides above for details.
