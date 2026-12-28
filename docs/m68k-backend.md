---
id: m68k-backend
title: Motorola 68000 (m68k) Backend Design
summary: Motorola 68000 big-endian codegen, 32-bit address space, even-aligned Uchiguri RAM layout, built-in assembler, lightweight 68000 VM, and --format md / --format x (Human68k) packaging.
category: guide
---
# Aun Motorola 68000 Backend (`aun-m68k`)

`aun-m68k` targets the plain **Motorola 68000** CPU (`target <board> : m68k`). Board- and OS-specific differences (Mega Drive / Genesis, Neo Geo MVS, Sharp X68000 / Human68k, Amiga, etc.) are expressed through target memory spaces, `volatile static mut` MMIO addresses, inline `asm!` register I/O, and output packaging formats (`--format bin`, `--format md`, `--format x`).

## 1. Architecture & Data Layout

- **Target Syntax**: `target <board> : m68k` (default variant `68000`; future CPU generations such as `68010`/`68020` will use `m68k(<variant>)`).
- **68000–68060 Compatibility**: Avoids instructions unimplemented on 68060 (such as `MOVEP`) and self-modifying code so generated images run cleanly from 10 MHz 68000 through 68060.
- **Big-Endian & 32-Bit Addresses**: `DataLayout { pointer_bytes: 4, slice_bytes: 8 }`. `space` ranges and `@ 0xXXXXXXXX` fixed MMIO addresses accept full 32-bit values (e.g. `$00C00000` VDP/GVRAM, `$00E80000` X68000 I/O, `$00FF0000..$00FFFFFF` Work RAM).
- **Even Alignment**: All 16-bit and 32-bit globals, locals, SSA values, ROM tables, and stack frames are automatically aligned to even addresses to satisfy 68000 hardware alignment rules. Multi-byte ROM/RAM initializers are converted to big-endian byte order automatically.
- **Hardware Arithmetic**: `MULU.W`/`MULS.W` and `DIVU.W`/`DIVS.W` are emitted natively; `bcd<N>` uses portable IR lowering.
- **Dense `u8` Jump Tables (`Terminator::Switch`)**: `aun-ir` promotes dense `u8` equality chains (`match` / `else if`, `>= 4` arms and `>= 50%` density) into `Terminator::Switch`, which `aun-m68k` lowers to an $O(1)$ 32-bit absolute jump table (`movea.l (a0, d0.w), a0; jmp (a0)`). Each `.long` table entry is automatically relocated under `--format x` and is free of ±32 KiB displacement limits.
- **Automatic Branch Relaxation**: Whenever a 16-bit PC-relative `BRA.W`, `BSR.W`, `Bcc.W`, or `DBRA` target exceeds ±32 KiB, the built-in assembler automatically relaxes it to a 32-bit `JMP`/`JSR` sequence (recording `.X` relocations for relocatable labels) and emits a compiler warning noting the size/cycle overhead.
- **Inline Assembly (`asm!`)**: Supports register-bound inputs and outputs on `d0`..`d7` (1, 2, or 4 bytes) and `a0`..`a6` (2 or 4 bytes), plus `TRAP #0..#15` (e.g. Human68k IOCS `trap #15`), `.word $FFxx` (Human68k DOS calls), general `MOVEM.{W,L}` register lists, `PEA`, `MOVE SR/CCR/USP`, `BTST`/`BCHG`/`BCLR`/`BSET`, `LINK`/`UNLK`, `EXG`, `label(pc)` PC-relative addressing, and `d8(An, Xn.W|L)` indexed addressing.

## 2. Vector Table, Interrupts, and Static Stack Proof

- **Bare-Metal (`--format bin`, `--format md`)**:
  - Emits the standard 256-byte 68000 vector table at `$000000..=$0000FF` (initial SSP, initial PC `__aun_start`, autovector IRQs Level 1..7 at `$000064..=$00007C`).
  - `#[interrupt(VBlank)]` (Level 6, `$000078`), `#[interrupt(HBlank)]` (Level 4, `$000070`), and `#[interrupt(Ext)]` (Level 2, `$000068`) save and restore `D0-D7/A0-A6` via `MOVEM.L`, run in disjoint *Uchiguri* RAM partitions, and return via `RTE`.
- **Dynamic OS-Hosted ISRs (`--format x`, or bare `#[interrupt]`)**:
  - No static `$000000` vector table is emitted under `--format x`.
  - Any `#[interrupt(Source)]` or bare `#[interrupt]` function emits `movem.l d0-d7/a0-a6, -(sp)` at its own entry symbol and `movem.l (sp)+, d0-d7/a0-a6; rte` on return, while retaining full *Uchiguri* ISR RAM isolation (and `#[owned_by]` / `critical` checking for named sources).
  - Its runtime 32-bit relocated address can be taken via a function pointer (`let h: fn() = on_vdisp; let addr: u32 = h.addr();`) and installed at runtime (e.g. via Human68k DOS `_INTVCS` `$FF25` or direct vector table update in supervisor mode).
- Worst-case stack depth (4 bytes per `JSR` + 66 bytes per IRQ) is statically checked against the declared `stack` budget.

## 3. Packaging (`--format md` & `--format x`)

- Default `aun build` emits `.bin`, `.elf` (`EM_68K = 4`), `.asm`, and `.sym`.
- **`--format md` (Mega Drive / Genesis)**: `aun build --release --format md examples/megadrive.aun` packages a Sega Mega Drive / Genesis `.md` ROM (`SEGA MEGA DRIVE` header at `$000100..=$0001FF`, 64 KiB padding, big-endian 16-bit checksum at `$00018E..=$00018F`).
- **`--format x` (Sharp X68000 / Human68k `.X`)**:
  - Emits a standard 64-byte big-endian `HU` (`0x4855`) header, contiguous relocatable `.text` + `.data`, Human68k delta relocation table (16-bit even deltas and `0x0001` + 32-bit long-delta escapes), and `.bss` size header field without storing zero-filled BSS bytes in the `.X` file.
  - Enters in Human68k user mode (no `$000000` vector table, no privileged `ori.w #$0700, sr`, preserves Human68k's stack pointer), zeroes `.bss`, calls `main`, and exits via DOS `_EXIT` (`$FF00`, or `_EXIT2` `$FF4C` when `main` returns an integer or on panic/assert failure).
  - Fixed MMIO addresses (`@ 0xE80000`, `@ 0xC00000`, etc.) are never added to the relocation table.
- Built-in lightweight 68000 VM (`crates/aun-m68k/tests/support/m68k_vm.rs`) enforces even alignment on every 16/32-bit memory access and verifies both Mega Drive ROM execution and relocated Human68k `.X` execution under `cargo test -p aun-m68k`.
