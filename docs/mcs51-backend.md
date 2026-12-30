---
id: mcs51-backend
title: MCS-51 / WCH CH559 Backend and Built-in Assembler
summary: MCS-51 / E8051 1T codegen, Harvard memory spaces, pointer-space inference, Uchiguri IRAM/XData layout, and implemented optimizations.
category: guide
---
# Aun MCS-51 / WCH CH559 Backend (`aun-mcs51`)

This document specifies how `aun-mcs51` lowers `aun-ir` to MCS-51 / WCH CH559 (`E8051` 1T) machine code, partitions Harvard memory spaces via pointer-space inference and *Uchiguri* call-graph coloring, assembles Intel HEX binaries with its built-in assembler, and summarizes the implemented optimization passes and hardware verification status.

For Z80 specifics see [Z80 Backend](z80-backend.md); for target declarations and space syntax see [Target & Memory Model](target-and-memory.md).

---

## 1. Architectural Differences vs Z80

While `aun-z80` targets a flat 64 KB Von Neumann address space (optionally with banked windows and index registers `IX`/`IY`), CH559 (`E8051` 1T) is a strict Harvard microcontroller with tiny internal RAM and rich bit/SFR instructions:

| Dimension | Z80 / PC-88 (`aun-z80`) | WCH CH559 / E8051 (`aun-mcs51`) |
| --- | --- | --- |
| **Address spaces** | Flat 64 KB + SW/HW banks, `io_in`/`io_out` ports | 4 Harvard memory spaces: `Data` (128B IRAM), `IData` (128B upper RAM + `IStack`), `XData` (6 KB ERAM), `Code` (ROM); SFR & bit-addressable SFRs via `io_in`/`io_out`/`io_bit_in`/`io_bit_out` |
| **Working registers** | `A`, `B`, `C`, `D`, `E`, `H`, `L`, `IX`, `IY` | `A`, `B`, `DPTR` (CH559 dual `DPTR0`/`DPTR1`), plus 4 hardware register banks (`R0`..`R7` at IRAM `0x00`..`0x1F`) |
| **Register transfers** | `LD r, r'` directly between any pair | **No `mov rX, rY`**: register-to-register transfers must route through `A` |
| **Hardware math** | No `MUL`/`DIV`; relies on helper/constant shifts | 1T `MUL AB` and `DIV AB` hardware 8-bit multiply/divide (`OptConfig::mcs51()` preserves `u8` pow2 mul/div) |
| **Pointer width & indirection** | Uniform 16-bit `HL`/`IX` | Tagged by memory space (`Data` `@r0/@r1` `mov`, `XData` `@dptr` `movx`, `Code` `@a+dptr` `movc`, or 1-byte `Mixed` tag) |
| **Special restrictions** | `#[dispatch(patchable)]` self-modifying code allowed in RAM | `#[dispatch(patchable)]` forbidden (Harvard ROM); SFR addresses in `io_in`/`io_out`/`io_bit_*` must be compile-time constants in `0x80..=0xFF` |
| **Stack growth** | Downward `PUSH`/`POP` in arbitrary RAM | Upward `PUSH`/`POP` (`SP` pre-increments) inside internal `Data`/`IData` (`sp_init..=0xFF`) |

---

## 2. Memory Model, Pointer-Space Inference, and *Uchiguri* Layout

### 2.1 Memory Spaces and `Mixed` Pointers
`crates/aun-mcs51/src/layout.rs` assigns every global, parameter/local slot, and pointer value one of `PtrSpace`:
- **`Data` (`0x08..=0x7F`)**: Direct internal RAM (register bank 0 reserves `0x00..=0x07`; any `#[interrupt(..., using(bankN))]` reserves `N*8 .. N*8+7`). Zero-init or non-zero initialized via `data_inits` ROM tables.
- **`IData` (`0x80..=0xFF`)**: Indirect-only upper IRAM holding the hardware `IStack`. `sp_init` is placed immediately above allocated `Data` variables and checked statically against worst-case call depth plus ISR register/PSW/PC saves.
- **`XData` (`0x0000..=0x17FF`)**: CH559 6 KB external/on-chip ERAM for larger buffers, state machines, pools, queues, escaped locals, locals explicitly pinned with `#[space(XData)] let [mut] buf: [u8; N] = ...;`, and overflowed call frames.
- **`Code`**: ROM constants and `__aun_rom_g*` tables read via `movc a, @a+dptr`.
- **SFR & Bit-Addressable SFRs (`io_in` / `io_out` / `io_bit_in` / `io_bit_out`)**: 8051 Special Function Registers (`0x80..=0xFF`) are accessed through the target I/O intrinsics rather than memory-space statics:
  ```aun
  const P1: u8 = 0x90u8;
  io_out(P1, io_in(P1) | 0x04u8); // fused to `orl 0x90, #0x04`
  io_bit_out(P1, 5u8, true);      // `setb 0x95`
  if io_bit_in(P1, 5u8) { ... }   // `jb 0x95, ...`
  ```
- **`Mixed`**: Result of joining pointers/slices across distinct static spaces (e.g. passing `&const [u8]` from both a ROM byte-string literal `Code` and a local RAM buffer `XData`/`Data`). Fixpoint `infer_ptr_spaces` tracks flows through `AddrGlobal`, `AddrLocal` (including `LoadPtr`/`StorePtr` across slice slots), `FieldAddr`, `IndexAddr`, `MakeSlice`/`SlicePtr`, `Cast`, `Phi`, `Call`, `StateTransition`, and `StateDispatch`, allocating 1-byte runtime space tags (`tag_id`: `1=Data/IData`, `2=XData`, `3=Code`) in IRAM/XData.

### 2.2 Call-Graph *Uchiguri* Coloring & Startup Initialization
- Call trees are partitioned into the main execution tree and separate ISR trees (sharing without `#[reentrant]` is rejected).
- Functions in an acyclic call tree reuse IRAM/XData offsets across non-concurrent sibling subtrees via `IrqTree::compute_call_graph_frames`.
- `LoadLocal` results are read directly from their slot when `aun_ir::regalloc::stable_local_loads` proves that no store to that slot reaches a use. Slot coloring extends the slot's lifetime to those uses.
- When a call tree's `Data` frame demand approaches the `IStack` headroom floor, non-scalar and 4-byte locals are preferentially demoted to `XData` before spilling hot 1–2 byte scalar locals, and locals annotated with `#[space(XData)]` are placed directly in `XData` from the start. If the tree still does not fit, `layout/spill.rs` moves the frame bytes with the lowest loop-weighted access count per byte saved. Any remaining overflow spills cleanly into `XData` (with `RelRegion::Data(u16)` preventing `u8` offset wrap-around when frames exceed 255 bytes).
- Startup (`__aun_start` at `code_origin.max(0x0080)` after the interrupt vector table `0x0000..=0x007F`) sets `SP`, copies `data_inits` and `xdata_inits`, calls `main`, and halts in `__aun_halt: sjmp __aun_halt`.

---

## 3. Calling Convention, Interrupts, and FFI

- **Internal WPO-ABI**: Parameters and *Uchiguri* slots reside in static function frames (`slot_locs`); 8-bit returns pass in `A`, 16-bit returns in `R2:R3` (`lo:hi`), and 32-bit returns in `R2..R5`.
- **Interrupt Handlers (`#[interrupt(Source, using(bank1..bank3))]`)**: Vector table entries at `0x0003 + irq * 8` emit `ljmp <isr_label>`. Entry pushes `PSW`, `ACC`, `B`, `DPL`, `DPH`, sets `PSW` RS1:RS0 if `using(bankN)` is present (or saves `0x00..=0x07` on `IStack`), and exits with `reti`.
- **External ASM FFI (`extern "asm"`)**: Direct calls bind single 1B/2B arguments into `A`, `DPL`, `R0`, `R1`, `R7`, `B`, or `DPTR` and call `_<name>`.

---

## 4. Built-in 2-Pass Assembler and `sim559` Verification

- `crates/aun-mcs51/src/asm.rs` implements a built-in 2-pass MCS-51 assembler supporting standard 8051 mnemonics, symbolic labels, `lo(...)` / `hi(...)` byte selectors, `.org` / `.db` / `.equ` directives, named CH559 SFR/Bit registers (`ACC`, `B`, `PSW`, `SP`, `DPL`, `DPH`, `EA`, `TR0`, `ET0`, etc.), linking through `aun-link` to emit **ELF32 (`.elf`)**, raw flat `.bin`, and **Intel HEX (`.ihx`)** outputs.
- CLI commands `aun build` and `aun inspect` dispatch automatically to `aun-mcs51` when the file declares `target <name> : mcs51` or `target <name> : mcs51(ch559)` (deprecated top-level aliases `ch559` and `8051` are rejected with a migration diagnostic).
- `aun build --memory-report[=full]` prints region usage, `XData` gaps, globals, per-call-tree frames, and function code sizes. It also works when RAM or ROM budgets are exceeded.
- End-to-end tests run on both the built-in lightweight 8051/CH559 VM (`crates/aun-mcs51/tests/support/mcs51_vm.rs`, loading `.elf` directly) and the cycle-accurate WCH CH559 simulator ([`sim559`](https://github.com/toyoshim-i/sim559)), asserting real hardware Timer0 IRQs, GPIO port latches, `XRAM`, `Machine`, `Pool`, and `Mixed` slice behavior.

---

## 5. Implementation Status & Verification

All three planned bring-up phases are implemented in `aun-mcs51`:

### Frontend & Core Correctness
- **Resident `XData` non-zero `static mut` initializers**: Non-zero globals in `Data` and `XData` are packed into ROM init tables and copied during `__aun_start`.
- **Bank-independent 32-bit math helpers**: Full `__aun_mul32`, `__aun_udiv32`, and `__aun_sdiv32` runtime helpers (supporting baud-rate divisor math and 32-bit timers).
- **Indirect calls, `#[reentrant]`, and multi-arg `ExternCall`**: `CallIndirect`, `#[reentrant]` IRAM `IStack` frame spilling, and conflict-free multi-argument `extern "asm"` staging.

### IRAM Pressure & 8051-Native Instruction Selection
- **Intra-function liveness coloring & `Data` prioritization (`layout.rs`)**: Dead temporary slots are reused, short-lived temporaries use register bank `R2..R7`, explicit `#[space(XData)] let ...` pins buffers out of IRAM, and overflow demotion moves non-scalar / 4-byte locals to `XData` before touching hot 1–2 byte scalars.
- **Immediate folding & native 8051 lowering**: Known `ConstInt` values fold directly into `#imm` operands; `io_bit_in` branches lower to `jb`/`jnb`; `io_bit_out` lowers to `setb`/`clr`; same-SFR `io_out(addr, io_in(addr) op #imm)` read-modify-write lowers to single-instruction `orl`/`anl`/`xrl direct, #imm`; bounded countdown loops use `djnz`; and MIR passes narrow `u16` induction/countdown variables to `u8`, fuse `DPTR` slice/struct GEP steps, and sink sparse-branch computations.

### Typed MCS-51 LIR, Peepholes & CH559 Hardware Features
- **LIR & Peephole Pass**: Tracks `A`/`DPTR`/`R0..R7` across instructions to eliminate redundant `mov dptr` and store-then-reload sequences, removes dead stores, and relaxes `ljmp`/`lcall` to `sjmp`/`ajmp`/`acall`.
- **`CompileOptions::release` & CH559 acceleration**: Release builds enable full MIR optimization (`OptConfig::mcs51()`), LIR peepholes, and CH559 `XBUS_AUX` dual-`DPTR` auto-increment (`0xA5` `MOVX @DPTR1++, A`) for `__aun_memcpy_xx`.

### Verification on `sim559`
- End-to-end tests in `crates/aun-mcs51/tests/ch559_e2e.rs` and `crates/aun-mcs51/tests/ch559_opt_e2e.rs` compile Aun programs to Intel HEX (`.ihx`) and verify execution on [`sim559`](https://github.com/toyoshim-i/sim559), covering Timer0/Bank1 ISRs, GPIO/SFR/Sbit peripherals, `XRAM`, `Machine` dispatch, `Pool`, `Queue`, `Mixed` slices, and MIR/LIR optimizations.
- Full CH559 HAL firmware stacks (clock/PLL, Delay, UART, GPIO, Timer, PWM, SPI, USB, and BLE HID) compile and pass hardware-level validation on `sim559`.

For broader compiler pipeline details, see [Compiler Internals](internals.md).

## Packed decimal values

`bcd<1>` through `bcd<16>` use the shared [BCD semantics](bcd.md). Decimal byte
arithmetic and nibble rotations expand into portable integer IR before
optimization and instruction selection. No Z80 instructions enter this
backend. Invalid packed input retains an unconditional runtime trap;
optional decimal overflow checks follow the compile options.
