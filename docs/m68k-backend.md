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
- **Even Alignment & Static Alignment Proof**: All 16-bit and 32-bit globals, locals, SSA values, ROM tables, and stack frames are aligned to even addresses to satisfy 68000 hardware alignment rules. Multi-byte ROM/RAM initializers are converted to big-endian byte order automatically. Per-function static even-alignment proof emits direct `MOVE.W`/`MOVE.L` pointer loads/stores and longword `MOVE.L`/`CLR.L` bulk copies/clears whenever alignment is proven, while safely falling back to byte-wise sequences for packed odd struct fields and unaligned pointer parameters.
- **`A5`-Relative 64 KiB `.bss`/RAM Addressing**: Startup and ISR entries pin `a5` to `ram_start + 0x8000` (`__aun_bss_base + $8000` under `--format x`), placing *Uchiguri* function frames first followed by main-RAM/`.bss` globals sorted by ascending size so hot frames and small globals use compact, relocation-free `d16(a5)` / `(a5)` addressing (automatically falling back to 32-bit absolute addressing for buffers past 64 KiB and reloading `a5` whenever `asm!`, `extern`, or register-bound indirect calls touch or clobber `a5`).
- **Calling Convention & Register Allocation**:
  - Direct calls (`BSR`), HSM `StateDispatch`, and typed `fn(...)` indirect calls share a uniform ABI: the first up-to-3 scalar/pointer arguments are passed in `d0`, `d1`, `d2` (scalar return in `d0`; aggregates by pointer / hidden `__sret`). Address-taken functions with `<= 3` scalar parameters require no indirect thunk; larger signatures emit a minimal `__ind_*` stack-copy fall-through thunk.
  - Cross-block scalar local slots and hot cross-block SSA values (such as loop- or branch-spanning arguments and values) are allocated into callee-saved `d3`..`d7` (with physical-register-aware zero-copy `LoadLocal` aliasing and direct `StoreLocal` fusion), and hot cross-block base pointers (such as `&mut self`) are pinned into callee-saved address registers `a6`/`a4`. Functions saving `>= 3` callee-saved registers use compact `MOVEM.L <reglist>, -(sp)` / `MOVEM.L (sp)+, <reglist>` prologues and epilogues, and eligible tail calls lower directly to `BRA` after register restoration.
  - Struct `FieldAddr` offsets fitting signed 16-bit displacement fold directly into native `d16(An)` loads/stores, and 1-byte array `IndexAddr` operations fold into native 68000 indexed addressing `d8(An, Xn.w|l)` (using `.l` for unsigned `u8`/`u16` indices to avoid 68000 sign-extension on values `>= 0x8000`, and `.w` for signed `i16`).
  - Intra-block SSA temporaries use caller-saved `a2`/`a3` for block-local pointer chains and `d2` for scalar temporaries with zero prologue overhead. Immediate scalar constants and constant/static/MMIO pointer expressions (`GlobalAddr`, `ConstInt -> Ref`, `FieldAddr`) are rematerialized directly at uses without `.bss` frame spills; zero-extension widths (`zext_reg_bits`) are tracked across narrow loads, casts, and calls to eliminate redundant clearing (`moveq #0` / `andi.l`) and register shuffles.
  - Single-bit branch tests lower to `TST.{B,W,L}` + `BMI`/`BPL` for sign-bit masks (`0x80`/`0x8000`/`0x80000000`) and `BTST #k, <ea>` + `BEQ`/`BNE` for other single-bit masks on both registers and memory EAs. Memory read-modify-write patterns lower directly to in-place `ADDQ`/`SUBQ`, `BSET`/`BCLR`/`BCHG`, `ANDI`/`ORI`/`EORI`, and memory-dest ALU instructions, and non-volatile load-then-store sequences lower to single-instruction 68000 memory-to-memory `MOVE.{B,W,L} <src_ea>, <dst_ea>`.
  - A strictly local per-function encoding peephole (`aun-m68k::peephole` via `aun_ir::lir_opt::run_parallel_text_peephole`) folds `clr.l dN -> moveq #0, dN`, `moveq`, register ping-pong, `d16(a5)` store-to-reload pairs, direct `bsr; rts -> bra` tail calls, and redundant `tst.{b,w,l}` instructions after CCR-setting ops.
- **Arithmetic, Fixed-Point, Pool/Queue & Timing**:
  - Hardware `MULU.W`/`MULS.W` and `DIVU.W`/`DIVS.W` for 16-bit integer ops; shared on-demand 32-bit runtime helpers (`__aun_mul32`, `__aun_udiv32`, `__aun_sdiv32`, `__aun_mulhi_u32`, `__aun_mulhi_s32`) that preserve `d3-d7/a0-a6`; Granlund–Montgomery constant 32-bit division (`aun_ir::const_div`) and power-of-two shift/mask fast paths; shift fast paths (`SWAP`+`CLR.W`/`EXT.L` for `<< 16`/`>> 16`, two-step `9..=16`, `MOVEQ` `17..=31`); branchless `Scc` comparisons and `-> bool` casts; `DBRA` loops for `MemCopy`/`MemSet`/`MemFill`.
  - Full lowering for 16-bit and 32-bit `fixed<T, N>` arithmetic/casts/integer extraction, `Pool<T, N>` (with debug bounds/UAF/double-free traps), lock-free SPSC `Queue<T, N>`, `delay_cycles`, and `bcd<N>` (via portable IR lowering).
- **Dense Jump Tables (`Terminator::Switch` & HSM `StateDispatch`)**: `aun-ir` promotes dense `u8` equality chains (`>= 4` arms and `>= 50%` density) into `Terminator::Switch`, and `>= 4`-state HSM dispatch tables lower identically to $O(1)$ 32-bit absolute jump tables (`movea.l (a0, d0.w), a0; jmp (a0)`). Each `.long` entry is automatically relocated under `--format x` and is free of ±32 KiB displacement limits.
- **3-Tier Branch Sizing & Automatic Relaxation**: Unsized `BRA`, `BSR`, and `Bcc` start at 2-byte `Short` (`disp8`), monotonically promote to 4-byte `Word` (`disp16`), and automatically relax to 32-bit `JMP`/`JSR` (recording `.X` relocations and emitting a compiler warning) only when a target exceeds ±32 KiB. Explicit `.s`/`.w` suffixes in inline `asm!` are preserved verbatim.
- **Inline Assembly (`asm!`)**: Supports register-bound inputs and outputs on `d0`..`d7` (1, 2, or 4 bytes) and `a0`..`a6` (2 or 4 bytes), plus `TRAP #0..#15` (e.g. Human68k IOCS `trap #15`), `.word $FFxx` (Human68k DOS calls), `Scc`, general `MOVEM.{W,L}` register lists, `PEA`, `MOVE SR/CCR/USP`, `BTST`/`BCHG`/`BCLR`/`BSET`, `LINK`/`UNLK`, `EXG`, `label(pc)` PC-relative addressing, and `d8(An, Xn.W|L)` indexed addressing.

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
