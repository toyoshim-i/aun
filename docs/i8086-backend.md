---
id: i8086-backend
title: Intel 8086 (i8086) Backend Design
summary: Intel 8086 real-mode Tiny-model codegen, automatic ES far-segment inference for 20-bit physical addresses, Uchiguri RAM layout, built-in assembler, 1 MiB 8086 VM, and DOS .COM packaging.
category: guide
---
# Aun Intel 8086 Backend (`aun-i8086`)

`aun-i8086` targets the **Intel 8086 / 8088** 16-bit real-mode CPU (`target <board> : i8086`), starting with the **MS-DOS Tiny model** (`CS = DS = SS`, 64 KiB `.COM` executable at `ORG 0x0100`) combined with **automatic `ES` far-segment inference** for 20-bit physical hardware addresses (`0x10000..=0xFFFFF`).

## 1. Architecture & Memory Model

- **Target Syntax**: `target <board> : i8086` (aliases `8086`, `x86_16`).
- **Tiny Model (`CS = DS = SS`)**: `DataLayout { pointer_bytes: 2, slice_bytes: 4 }`. Normal code, constants, static *Uchiguri* RAM, and stack all live in a single 64 KiB segment (`CS = DS = SS`), keeping pointers 16-bit and fast.
- **Automatic `ES` Far-Segment Inference**: `volatile static mut` declarations accept 20-bit physical addresses (`@ 0xA0000` for VGA Mode 13h, `@ 0xB8000` for CGA/VGA text, etc.). Any fixed address `>= 0x10000` is decomposed into a paragraph-aligned `seg:off` pair (`seg = addr >> 4`, `off = addr & 0x0F`). Whole-program dataflow analysis propagates that segment across `FieldAddr`, `IndexAddr`, `Cast`, `Phi`, and local slots so `LoadPtr`, `StorePtr`, and `MemCopy` automatically emit `mov ax, 0xA000; mov es, ax; ... es:[bx]` and restore `ES = DS` afterward.
- **Authentic 8086 Branching & Arithmetic**:
  - Conditional branches use a 5-byte inverted-short-skip + near-`JMP` sequence (`J!cc skip; JMP target`) so branches reach anywhere in the 64 KiB segment on real 8086/8088 CPUs (which lack 386's `0F 8x rel16`).
  - Hardware `MUL`/`IMUL` and `DIV`/`IDIV` are emitted natively for 8-bit and 16-bit operands; `bcd<N>` uses portable IR lowering.
  - Dedicated 16-bit x86 I/O port space (`io_in(port: u16)` / `io_out(port: u16, val: u8)`) lowers directly to `IN AL, DX` and `OUT DX, AL`.

## 2. Startup, Static Stack Proof, and DOS Exit

- Entry point `__aun_start` at `ORG 0x0100` clears DF (`CLD`), sets `DS = ES = SS = CS`, sets `SP = 0xFFFE`, zeroes the *Uchiguri* static RAM range via `REP STOSB`, copies non-zero static initializers via `REP MOVSB`, calls `main`, and exits cleanly to DOS via `MOV AX, 0x4C00; INT 0x21`.
- Worst-case call-graph stack depth (2 bytes per near `CALL` plus conservative scratch headroom) is statically checked against the declared `stack` region.

## 3. Packaging & DOS VGA Demo

- Default `aun build` emits `.bin`, `.elf` (`EM_386 = 3`), `.asm`, and `.sym`.
- `aun build --release --format com examples/dos_vga.aun` additionally packages a runnable MS-DOS `.COM` executable (`target/aun/dos_vga.com`, verified `<= 65,280` bytes at `ORG 0x0100`).
- Built-in 1 MiB real-mode 8086 VM (`crates/aun-i8086/tests/support/i8086_vm.rs`) loads `.COM` images at `CS=DS=ES=SS=0x1000, IP=0x0100, SP=0xFFFE`, mocks `INT 10h` / `INT 16h` / `INT 21h` and port I/O, and verifies both hardware arithmetic / automatic `ES` VGA writes and the full 320×200 `dos_vga.com` demo under `cargo test -p aun-i8086`.
