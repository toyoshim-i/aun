---
id: arm-backend
title: ARM Cortex-M33 (arm) Backend Design
summary: ARMv8-M Mainline (Thumb-2) codegen for RP2350 / Raspberry Pi Pico 2, r9-pinned Uchiguri state frames, XIP Flash + SRAM-resident code (VMA != LMA), PICOBIN boot block, UF2 output, and built-in Thumb-2 VM.
category: guide
---
# Aun ARM Cortex-M33 Backend (`aun-arm`)

`aun-arm` targets **ARMv8-M Mainline (Thumb-2)** microcontrollers, starting with the **ARM Cortex-M33** (`target <board> : arm(cortex_m33)`, e.g. Raspberry Pi Pico 2 / RP2350). Board-specific memory maps, peripherals, and SRAM-resident regions are declared in the target DSL.

## 1. Architecture, State Frames, and Data Layout

- **Target Syntax**: `target <board> : arm(cortex_m33)` (extensible to future variants such as `arm(cortex_m0plus)`).
- **Little-Endian & 32-Bit Addresses**: `DataLayout { pointer_bytes: 4, slice_bytes: 8 }`. `space` ranges and `@ 0xXXXXXXXX` fixed MMIO addresses accept full 32-bit values (e.g. `0x1000_0000` XIP Flash, `0x2000_0000` SRAM, `0x2008_0000` RP2350 ScratchX, `0xD000_0000` SIO).
- **Uchiguri Static State Frames via `r9`**: Rather than switching to SP-relative stack frames, `aun-arm` pins `r9` (Static Base) to the static state-frame base (for example RP2350 `ScratchX @ 0x2008_0000`). Function locals, parameters, and state-machine slots live in non-overlapping *Uchiguri* offsets accessed in a single cycle via `ldr/str [r9, #imm12]` across a 4 KiB window. Hardware `sp` is reserved strictly for exception stacking and `#[reentrant]` functions.
- **Thumb-2 Encoding without Literal Pools**: 32-bit constants and addresses are materialized via `movw`/`movt`, eliminating literal pools and constant-island alignment constraints. Hardware 32-bit `mul` and `udiv`/`sdiv` are emitted natively (constant division keeps hardware `sdiv`/`udiv` early-termination rather than unhoisted multiply-inverse sequences, while power-of-2 division strength-reduces to shifts); `bcd<N>` uses portable IR lowering.
- **Power-of-2 Struct Array Indexing & `&mut self` Pinning**: Indexing struct arrays whose element size is a power of 2 (e.g. 16 B, 32 B, 64 B) lowers to a single shifted-add (`add dst, base, idx, lsl #k`) with zero multiply or scratch clobber. Non-escaping `&T`/`&mut T` parameters (such as `&mut self`) stay in callee-saved registers and fold scalar `self.field` accesses (offsets `0..=4095`) directly into `[rSelf, #imm]`.
- **Hot-Loop Alignment (`.balign 4`)**: In `speed` mode, 32-bit Thumb-2 hot loop headers are automatically 4-byte aligned with `.balign 4`, while 16-bit loop headers, loop-exit fallthroughs, and tiny (`<= 4`-instruction) volatile spin-wait poll loops skip padding to avoid wasted bytes/cycles.
- **Q16 × i16 DSP Multiplies**: `fixed<i32, 16>` multiplies with one operand known to be 16-bit lower to 1-cycle `smulwb` (and `acc +% ...` to `smlawb`). The plain-integer form `((x as i32) *% g) >> 16` (with `x` an `i8`/`u8`/`i16`) lowers the same way only when VRP proves the 32-bit product cannot wrap, e.g. via a range annotation on `g` (`let g: i32 in 0..=65536 = G as! _;`, a ranged parameter, or `assert!`). Without a range, the wrapping semantics are kept (`mul` + `asr`).

## 2. XIP Flash + SRAM-Resident Code (`VMA != LMA`)

Spaces can declare their architectural role explicitly via `space Name : <role> @ start..end` (`code`, `sram_code`, `ram`, `state_frame`; conventional names like `XipFlash`, `SramCode`, `SramData`, `ScratchX` also work as defaults):

- **Explicit & Automatic Placement**: Functions annotated with `#[space(SramCode)]` (or `#[space(XipFlash)]`) are placed explicitly in that code space. When an `sram_code` space is declared, `#[hot]` functions and `#[interrupt]` handlers also default to `VMA` in `SramCode` (zero-wait-state SRAM execution) and `LMA` in XIP Flash, while cold code executes directly in place from XIP Flash.
- **Startup Copy & `.bss` Zero-Fill**: `__aun_start` optionally calls `#[pre_init]` (XIP-resident, before RAM/SRAM init — e.g. for PLL clock setup), then copies the SRAM-resident code section from Flash (`LMA`) to `SramCode` (`VMA`) using 32-byte `ldmia`/`stmia` bursts, executes `dsb` / `isb`, zero-fills `.bss` with 32-byte `stmia` bursts, copies `.data` initializers (using `ldmia`/`stmia` when 4-byte aligned), and loads `r9` with the `state_frame` base before entering `main` (or `#[entry]`). `#[pre_init]` and its transitive callees are statically checked to reside in XIP Flash, avoid indirect calls, and not touch non-fixed RAM globals.
- **Automatic Short vs. Cross-Space Calls**: Calls within the same code space emit PC-relative `bl`; calls crossing between XIP Flash and `SramCode` automatically emit a veneer sequence (`movw r12; movt r12; orr r12, r12, #1; blx r12`). To avoid both XIP wait states and veneer overhead on hot paths, keep hot callees in `SramCode` alongside their callers.
- **Indirect Calls in `asm!`**: `blx`/`bx` through a register that the block sets up itself counts as a call to every function whose address is taken. This affects frame placement and may keep the callers out of overlay images. A register that only receives an integer `in("rN")` operand is taken for an address outside the program, such as a ROM routine. Pass Aun functions as typed `fn` pointers.
- **Dual-Core SRAM Bank Placement (RP2350)**: On dual-core targets, place Core 0 and Core 1 hot data, LUTs, and scratch buffers in separate SRAM banks (for example, dedicated SRAM banks or `ScratchX` vs. `ScratchY`) to avoid bus-matrix contention wait states.

## 3. RP2350 Boot, Vector Table, and Interrupts

- Emits an ARMv8-M vector table at the start of XIP Flash (initial MSP, Reset handler `__aun_start`, core exceptions, and external NVIC IRQ slots with Thumb bit 0 set).
- Automatically embeds an RP2350 **PICOBIN `IMAGE_DEF`** block (`ARM_S`, Cortex-M33 executable) within the first 4 KiB of the Flash image so the RP2350 bootrom recognizes and boots the binary directly.
- `#[interrupt(...)]` handlers execute in disjoint *Uchiguri* partitions, rely on hardware exception stacking for caller-saved registers, preserve callee-saved state as needed, and return via `EXC_RETURN` (`bx lr`). Critical sections use `cpsid i` / `cpsie i`.

## 4. Packaging & Verification

- `aun build examples/pico2_arm.aun` emits `.bin`, `.uf2` (`Uf2Config::RP2350_ARM_S = 0xE48BFF59`, ready to drag-and-drop onto a Pico 2 in BOOTSEL mode), `.elf` (`EM_ARM = 40`), `.asm`, and `.sym`.
- Built-in ARMv8-M Thumb-2 VM (`crates/aun-arm/tests/support/thumb_vm.rs`) models XIP Flash, 520 KiB SRAM (including `ScratchX`), SIO MMIO, vector-table reset boot, NVIC exception stacking / `EXC_RETURN`, and XIP vs. SRAM execution counters. End-to-end tests in `crates/aun-arm/tests/arm_e2e.rs` verify PICOBIN layout, XIP→SRAM calls, `ScratchX` state frames, and IRQ dispatch in both debug and release builds under `cargo test -p aun-arm`.
