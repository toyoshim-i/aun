---
id: m68k-backend
title: Motorola 68000 (m68k) Backend Design
summary: Motorola 68000 big-endian codegen, 32-bit address space, even-aligned Uchiguri RAM layout, built-in assembler, lightweight 68000 VM, and --format md packaging.
category: guide
---
# Aun Motorola 68000 Backend (`aun-m68k`) v0.1

`aun-m68k` targets the plain **Motorola 68000** CPU (`target <board> : m68k`). Board-specific differences (Mega Drive / Genesis, Neo Geo MVS, Sharp X68000, Amiga, etc.) are expressed purely through target memory spaces, `volatile static mut` MMIO addresses, and output packaging formats (such as `--format md`).

## 1. Architecture & Data Layout

- **Target Syntax**: `target <board> : m68k` (default variant `68000`; future CPU generations such as `68010`/`68020` will use `m68k(<variant>)`).
- **Big-Endian & 32-Bit Addresses**: `DataLayout { pointer_bytes: 4, slice_bytes: 8 }`. `space` ranges and `@ 0xXXXXXXXX` fixed MMIO addresses accept full 32-bit values (e.g. `$00C00000` VDP, `$00FF0000..$00FFFFFF` Work RAM).
- **Even Alignment**: All 16-bit and 32-bit globals, locals, SSA values, ROM tables, and stack frames are automatically aligned to even addresses to satisfy 68000 hardware alignment rules. Multi-byte ROM/RAM initializers are converted to big-endian byte order automatically.
- **Hardware Arithmetic**: `MULU.W`/`MULS.W` and `DIVU.W`/`DIVS.W` are emitted natively; `bcd<N>` uses portable IR lowering.

## 2. Vector Table, Interrupts, and Static Stack Proof

- Emits the standard 256-byte 68000 vector table at `$000000..=$0000FF` (initial SSP, initial PC `__aun_start`, autovector IRQs Level 1..7 at `$000064..=$00007C`).
- `#[interrupt(VBlank)]` (Level 6, `$000078`), `#[interrupt(HBlank)]` (Level 4, `$000070`), and `#[interrupt(Ext)]` (Level 2, `$000068`) save and restore `D0-D7/A0-A6` via `MOVEM.L`, run in disjoint *Uchiguri* RAM partitions, and return via `RTE`.
- Worst-case stack depth (4 bytes per `JSR` + 66 bytes per IRQ level) is statically checked against the declared `stack` budget.

## 3. Packaging & Mega Drive Demo

- Default `aun build` emits `.bin`, `.elf` (`EM_68K = 4`), `.asm`, and `.sym`.
- `aun build --release --format md examples/megadrive.aun` additionally packages a Sega Mega Drive / Genesis `.md` ROM (`SEGA MEGA DRIVE` header at `$000100..=$0001FF`, 64 KiB padding, big-endian 16-bit checksum at `$00018E..=$00018F`).
- Built-in lightweight 68000 VM (`crates/aun-m68k/tests/support/m68k_vm.rs`) enforces even alignment on every 16/32-bit memory access and verifies ROM boot, hardware mul/div, VDP/PSG writes, and Level 6 VBlank IRQs under `cargo test -p aun-m68k`.
