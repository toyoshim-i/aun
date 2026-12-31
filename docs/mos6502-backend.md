---
id: mos6502-backend
title: MOS 6502, Famicom (RP2A03) and PC Engine (HuC6280) Backend
summary: MOS 6502 / RP2A03 codegen, unified Zero Page and RAM Uchiguri model, built-in assembler, lightweight 6502 VM, and Famicom NROM / PC Engine HuCard packaging.
category: guide
---
# Aun MOS 6502 / Famicom (RP2A03) / PC Engine (HuC6280) Backend (`aun-6502`)

This document describes `aun-6502`, which links through `aun-link` (see [Common Linker & ELF32 Design](linker-and-elf.md)).

---

## 1. Supported CPU Variants

Declared via the unified Target DSL variant syntax:

```aun
target famicom : mos6502(rp2a03) { ... }
target pce : mos6502(huc6280) { ... }
target generic6502 : mos6502 { ... } // default: nmos6502
```

| Variant | Decimal Mode (`SED`/`CLD`) | Zero Page / Stack | Primary Target |
| --- | --- | --- | --- |
| `nmos6502` (default) | Supported (hardware BCD) | `$0000` / `$0100` | Generic 6502 systems (C64, Apple II, etc.) |
| `rp2a03` | **Disabled in hardware** (`SED` never emitted) | `$0000` / `$0100` | Famicom / NES (Ricoh RP2A03 / RP2A07) |
| `huc6280` | Supported (65C02 superset + `CSH`/`TAM`/`TII`/`TIA`/`ST0..2`) | `$2000` / `$2100` (MPR1 = `$F8`) | PC Engine / TurboGrafx-16 (Hudson HuC6280, `.pce` HuCard) |

### Packed BCD (`bcd<N>`) on RP2A03

On Ricoh RP2A03, the decimal-mode adder circuitry is disconnected: `SED` sets the `D` flag, but `ADC`/`SBC` always execute binary arithmetic. Because Aun's `bcd<N>` already lowers to portable integer IR in `aun-ir` (the same path used by `aun-mcs51`), `bcd<N>` works identically on `mos6502(rp2a03)` without relying on `SED`.

---

## 2. Unified Memory Model & Zero Page *Uchiguri* Layout

Following the same unified-space philosophy as `aun-mcs51`, programmers declare explicit spaces only when hardware placement matters (e.g. Zero Page hot variables, 256-byte aligned OAM DMA shadow buffer, or fixed MMIO registers). Everything else is clustered and placed automatically by the compiler.

### 2.1 Famicom / NES Target Example (NROM)

```aun
target famicom : mos6502(rp2a03) {
    space ZeroPage @ 0x0000..0x00FF;
    stack HwStack  @ 0x0100..0x01FF; // fixed 256-byte 6502 hardware stack
    space OamRam   @ 0x0200..0x02FF; // optional 256B-aligned OAM DMA buffer
    space Ram      @ 0x0300..0x07FF; // general work RAM
    space PrgRom   @ 0x8000..0xFFFF; // 32 KB NROM PRG-ROM (or 0xC000..0xFFFF for 16 KB)

    interrupt_controller NesInt {
        disable => asm!("sei");
        enable  => asm!("cli");
        source Nmi   @ vector(0xFFFA);
        source Reset @ vector(0xFFFC);
        source Irq   @ vector(0xFFFE);
    }
}
```

### 2.2 Automatic Clustering & *Uchiguri* Placement

1. **Zero Page (`$0000–$00FF`) Priority Tiers**:
   - **Tier 0 (Reserved Compiler Scratch)**: The first 16 bytes of the Zero Page: two pointers for indirect indexed addressing `(zp),Y` (`$00..$03`), 8 scratch bytes for 16/32-bit arithmetic and the mul/div helpers (`$04..$0B`), and the return value (`$0C..$0F`).
   - **Tier 1 (Explicitly Pinned)**: Globals and locals marked `#[space(ZeroPage)]`.
   - **Tier 2 (Scalars & Pointers)**: Call-graph *Uchiguri* coloring packs scalar and pointer locals and temporaries of non-concurrent function frames into `ZeroPage`, up to a limit per function.
   - **Tier 3 (Spill / Demotion to `Ram`)**: Arrays, structs, `Pool<T, N>`, `machine` states, and any call-frame locals that exceed the `ZeroPage` budget are placed in `Ram` (`$0200–$07FF`) using the same *Uchiguri* coloring.
2. **Fixed Hardware Stack (`$0100–$01FF`)**:
   - Because Aun has no stack frames (except `#[reentrant]`), the 6502 hardware stack only holds return addresses (`JSR`/`RTS` = 2B), occasional `PHA`/`PLA` spills, and NMI/IRQ frames (3B hardware push + saved `A`/`X`/`Y` + ISR ZP scratch saves).
   - The compiler statically proves `MaxStack <= size(HwStack)` (256 bytes) at compile time, including NMI/IRQ nesting.
3. **Memory-Mapped I/O (PPU / APU / Joypad)**:
   - Famicom peripherals are memory-mapped (`PPUCTRL @ 0x2000`, `PPUMASK @ 0x2001`, `PPUSTATUS @ 0x2002`, `OAMADDR @ 0x2003`, `PPUSCROLL @ 0x2005`, `PPUADDR @ 0x2006`, `PPUDATA @ 0x2007`, `OAMDMA @ 0x4014`, `JOY1 @ 0x4016`), accessed via Aun's existing `volatile static mut ... @ 0xXXXX` declarations.

---

## 3. Code Generation, WPO-ABI, and Interrupts

### 3.1 Registers & Internal WPO-ABI

The 6502 has only three 8-bit registers (`A`, `X`, `Y`), so Zero Page acts as an extended register file and calls pass values in memory:

- **Parameters & Returns**:
  - Arguments -> the callee's *Uchiguri* ZP (or RAM) parameter slots.
  - Return values: up to 4 bytes -> ZP return slots `$0C..$0F`; larger ones -> a shared RAM buffer.
- **Clobbers**: No value stays in `A`, `X`, or `Y` across a call, so callers save nothing.
- **Indexing**:
  - Byte loads and stores indexed by a loop counter that stays in `X` use `LDA base,X`; other dynamic addresses go through a ZP pointer and `LDA (zp),Y`.
  - Such counted loops keep the counter in `X`.
- **Peephole (`peephole.rs`)**: Removes repeated `LDY #imm`, reloads of a private slot that was just stored, and `CMP #0` after an instruction that already set the flags, and shortens inverted branches over `JMP` when the target is in range. Functions with inline assembly are left alone.

### 3.2 Interrupts & Startup (`RESET`, `NMI`, `IRQ`)

- Hardware vectors are emitted in a fixed `.vectors` section at `$FFFA–$FFFF`:
  - `$FFFA`: `NMI` handler (or default `RTI` stub)
  - `$FFFC`: `__aun_reset` startup routine (`SEI`, `CLD` for safety on clones/generic 6502, `LDX #$FF; TXS`, RAM/BSS init, copy initialized `.data` from PRG-ROM, jump to `main`)
  - `$FFFE`: `IRQ/BRK` handler (or default `RTI` stub)
- `#[interrupt(Nmi)]` / `#[interrupt(Irq)]` handlers save `A`, `X`, `Y` and the ZP scratch bytes that their call tree uses, and exit with `RTI`. ISR call trees get disjoint *Uchiguri* ZP/RAM partitions from `main`.

---

## 4. Built-in 6502 Assembler & Built-in Lightweight VM

### 4.1 Built-in Assembler (`crates/aun-6502/src/asm.rs`)

- Supports all official NMOS 6502 mnemonics and addressing modes (`#imm`, `zp`, `zp,X`, `zp,Y`, `abs`, `abs,X`, `abs,Y`, `(abs)`, `(zp,X)`, `(zp),Y`, accumulator `A`, relative branches).
- Supports `<expr` (low byte) and `>expr` (high byte), local labels, `.byte`/`.word`/`.res`, and inline `asm!()`.
- Emits `aun_link::RelocObject` directly into `aun-link` (no separate bespoke linker inside `aun-6502`).

### 4.2 Built-in Lightweight 6502 / RP2A03 VM (`crates/aun-6502/tests/support/mos6502_vm.rs`)

Aligned with `crates/aun-z80/tests/support/z80_vm.rs` and `crates/aun-mcs51/tests/support/mcs51_vm.rs`:

- Pure-Rust 6502 CPU core with configurable `Variant::{Nmos6502, Rp2a03}` (verifying that `Rp2a03` ignores the `D` flag during `ADC`/`SBC` while `Nmos6502` performs hardware BCD).
- 64 KB address bus with pluggable hooks for Famicom RAM mirroring (`$0000–$07FF` mirrored to `$1FFF`), PRG-ROM, minimal PPU/OAM/Joypad register mocks, NMI/IRQ injection, and cycle counting.
- Loads linked `.nes` / `.elf` outputs directly for fast, deterministic `cargo test` E2E verification.

---

## 5. Famicom / NES Packaging

### 5.1 NROM (Mapper 0) & `.nes` Output

- `aun_link::to_nes_rom` packages the linked image into an **iNES / NES 2.0 `.nes`** file:
  - `aun build` emits a 32 KB PRG-ROM (`$8000–$FFFF`, vectors at the end) with CHR-RAM.
  - `aun_link::NesHeaderConfig` also describes 16 KB PRG-ROM, CHR-ROM banks, and other mapper numbers for library users.

### 5.2 Bank Switching

Bank switching is not implemented for this backend: no mapper code is generated for `with bank(...)`, and all code and data must fit the 32 KB PRG-ROM and the RAM.

---

## 6. PC Engine / TurboGrafx-16 (`mos6502(huc6280)`) & `.pce` HuCard Output

When targeting `mos6502(huc6280)` (aliases: `pce`, `tg16`):

- **Memory Map**: Zero Page is placed at `$2000..=$20FF` and the hardware stack at `$2100..=$21FF` inside the 8 KiB Work RAM bank (`MPR1 = $F8`, `$2000..=$3FFF`). Hardware I/O (`VDC` `$0000`, `VCE` `$0400`, `PSG` `$0800`, `IRQ` `$1400`) lives in `MPR0 = $FF` (`$0000..=$1FFF`); accesses to `$0000..=$00FF` automatically emit forced 16-bit absolute instructions (`!$00xx`).
- **Boot Trampoline & Vectors**: On HuC6280 reset, `MPR7` (`$E000..=$FFFF`) maps to ROM bank `$00` (file offset `0x0000..0x1FFF`). `aun-6502` emits a compact `__aun_boot` trampoline at `$FFD0` that enables 7.16 MHz (`CSH`), maps `MPR0=$FF`, `MPR1=$F8`, and `MPR4..6=$01..$03`, and jumps to `__aun_reset`, followed by the 5 hardware vectors at `$FFF6..=$FFFF` (`IRQ2`, `IRQ1`, `TIMER`, `NMI`, `RESET`).
- **HuC6280 Extensions**: Static non-zero RAM initializers use hardware block transfer (`TII`), and the built-in assembler supports 65C02 + HuC6280 instructions (`BRA`, `STZ`, `PHX/PHY/PLX/PLY`, `CSH`/`CSL`, `TAM`/`TMA`, `ST0`/`ST1`/`ST2`, `TII`/`TDD`/`TIN`/`TIA`/`TAI`).
- **Packaging**: `aun-link::to_pce_rom` outputs a headerless 32 KiB `.pce` HuCard ROM (see `examples/pce_hucard.aun`).
