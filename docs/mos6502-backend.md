---
id: mos6502-backend
title: MOS 6502 and Famicom (RP2A03) Backend Design
summary: MOS 6502 / RP2A03 codegen, unified Zero Page and RAM Uchiguri model, built-in assembler, lightweight 6502 VM, and Famicom NROM/mapper support.
category: guide
---
# Aun MOS 6502 / Famicom (RP2A03) / PC Engine (HuC6280) Backend (`aun-6502`)

This document specifies `aun-6502`, the third backend built on top of the unified CPU variant syntax and `aun-link` ELF32 linker foundation (see [Common Linker & ELF32 Design](linker-and-elf.md)).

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
   - **Tier 0 (Reserved Compiler Scratch)**: A small set of ZP scratch bytes (`__aun_zp_ptr0`, `__aun_zp_ptr1`, `__aun_zp_tmp0..3`) required for 6502 indirect indexed addressing `(zp),Y`, 16-bit/32-bit helpers, and mul/div routines.
   - **Tier 1 (Explicitly Pinned)**: Globals and locals marked `#[space(ZeroPage)]`.
   - **Tier 2 (Auto-Promoted Hot Locals & Pointers)**: Call-graph *Uchiguri* coloring packs non-concurrent function frames into `ZeroPage`, prioritizing:
     1. Pointer/slice locals (which require ZP for `(zp),Y` indirection without extra copies).
     2. Loop induction variables and frequently accessed 1–2 byte scalars.
   - **Tier 3 (Spill / Demotion to `Ram`)**: Arrays, structs, `Pool<T, N>`, `machine` states, and any call-frame locals that exceed the `ZeroPage` budget are placed in `Ram` (`$0200–$07FF`) using the same *Uchiguri* coloring.
2. **Fixed Hardware Stack (`$0100–$01FF`)**:
   - Because Aun has no stack frames (except `#[reentrant]`), the 6502 hardware stack only holds return addresses (`JSR`/`RTS` = 2B), occasional `PHA`/`PLA` spills, and NMI/IRQ frames (3B hardware push + saved `A`/`X`/`Y` + ISR ZP scratch saves).
   - The compiler statically proves `MaxStack <= size(HwStack)` (256 bytes) at compile time, including NMI/IRQ nesting.
3. **Memory-Mapped I/O (PPU / APU / Joypad)**:
   - Famicom peripherals are memory-mapped (`PPUCTRL @ 0x2000`, `PPUMASK @ 0x2001`, `PPUSTATUS @ 0x2002`, `OAMADDR @ 0x2003`, `PPUSCROLL @ 0x2005`, `PPUADDR @ 0x2006`, `PPUDATA @ 0x2007`, `OAMDMA @ 0x4014`, `JOY1 @ 0x4016`), accessed via Aun's existing `volatile static mut ... @ 0xXXXX` declarations.

---

## 3. Code Generation, WPO-ABI, and Interrupts

### 3.1 Registers & Internal WPO-ABI

The 6502 has only three 8-bit registers (`A`, `X`, `Y`), so Zero Page acts as an extended register file:

- **Parameters & Returns**:
  - 1st `u8`/`i8`/`bool` arg -> `A`; 2nd -> `X`; 3rd -> `Y` (when call-site analysis benefits).
  - 1st `u16`/`i16` arg -> `A` (lo), `X` (hi).
  - Remaining args and aggregates -> callee's *Uchiguri* ZP (or RAM) parameter slots.
  - Return values: 8-bit -> `A`; 16-bit -> `A:X` (`lo:hi`); 32-bit -> ZP return slots (`__aun_ret0..3`).
- **Clobber Propagation**: Bottom-up IPRA tracks modified registers (`A`, `X`, `Y`) and ZP scratch slots to minimize saves across calls.
- **Indexing Idioms**:
  - Constant-stride / small array indexing (`len <= 256`) uses `LDA base,X` / `LDA base,Y` (4 cycles, no pointer math).
  - Slice / dynamic pointer indexing uses `LDA (zp_ptr),Y`.
  - Countdown loops lower cleanly to `DEX; BNE loop` / `DEY; BNE loop`.
- **Peephole & LIR**:
  - Typed 6502 LIR with redundant load/transfer elimination (`TAX; TXA`, dead `LDA`, `CMP #0` elimination when `N`/`Z` flags are already set by preceding `LDA`/`DEX`/`INY`), tail-call `JSR foo; RTS -> JMP foo`, and branch-range handling (inverting out-of-range `Bcc` into `B!cc +3; JMP target`).

### 3.2 Interrupts & Startup (`RESET`, `NMI`, `IRQ`)

- Hardware vectors are emitted in a fixed `.vectors` section at `$FFFA–$FFFF`:
  - `$FFFA`: `NMI` handler (or default `RTI` stub)
  - `$FFFC`: `__aun_reset` startup routine (`SEI`, `CLD` for safety on clones/generic 6502, `LDX #$FF; TXS`, RAM/BSS init, copy initialized `.data` from PRG-ROM, jump to `main`)
  - `$FFFE`: `IRQ/BRK` handler (or default `RTI` stub)
- `#[interrupt(Nmi)]` / `#[interrupt(Irq)]` handlers save only the registers and ZP scratch bytes actually clobbered by their call tree (via WPO), and exit with `RTI`. ISR call trees get disjoint *Uchiguri* ZP/RAM partitions from `main`.

---

## 4. Built-in 6502 Assembler & Built-in Lightweight VM (Phase 3)

### 4.1 Built-in Assembler (`crates/aun-6502/src/asm.rs`)

- Supports all official NMOS 6502 mnemonics and addressing modes (`#imm`, `zp`, `zp,X`, `zp,Y`, `abs`, `abs,X`, `abs,Y`, `(abs)`, `(zp,X)`, `(zp),Y`, accumulator `A`, relative branches).
- Supports `<expr` (low byte) and `>expr` (high byte), local labels, `.byte`/`.word`/`.res`, inline `asm!()`, and external `.s` files.
- Emits `aun_link::RelocObject` directly into `aun-link` (no separate bespoke linker inside `aun-6502`).

### 4.2 Built-in Lightweight 6502 / RP2A03 VM (`crates/aun-6502/tests/support/mos6502_vm.rs`)

Aligned with `crates/aun-z80/tests/support/z80_vm.rs` and `crates/aun-mcs51/tests/support/mcs51_vm.rs`:

- Pure-Rust 6502 CPU core with configurable `Variant::{Nmos6502, Rp2a03}` (verifying that `Rp2a03` ignores the `D` flag during `ADC`/`SBC` while `Nmos6502` performs hardware BCD).
- 64 KB address bus with pluggable hooks for Famicom RAM mirroring (`$0000–$07FF` mirrored to `$1FFF`), PRG-ROM, minimal PPU/OAM/Joypad register mocks, NMI/IRQ injection, and cycle counting.
- Loads linked `.nes` / `.elf` outputs directly for fast, deterministic `cargo test` E2E verification.

---

## 5. Famicom / NES Packaging & Bank-Switching Mappers (Phase 4)

### 5.1 Phase 4a: NROM (Mapper 0) & `.nes` Output

- `aun-link::format::nes` packages the linked ELF32 into an **iNES / NES 2.0 `.nes`** file:
  - 16-byte header (mapper number, PRG-ROM 16 KB bank count, CHR-ROM 8 KB bank count, mirroring flags, battery/WRAM flags configured via `aun.toml` / target attributes).
  - Contiguous PRG-ROM banks (`$8000–$FFFF` for 32 KB or `$C000–$FFFF` for 16 KB, with `$FFFA–$FFFF` vectors at the end of the last PRG bank).
  - Optional CHR-ROM data linked from `.chr` binary asset files (or CHR-RAM when `chr_banks = 0`).

### 5.2 Phase 4b: Bank-Switching Mappers via Existing `bank_group` & `on_swap`

Aun's existing `bank_group` and hierarchical state-machine swap mechanism (`#[swap_boundary]` / `on_swap`) map naturally onto NES hardware mappers — replacing disk/RAM overlay loads with mapper register writes:

- **UxROM (Mapper 2)**: Fixed upper bank (`$C000–$FFFF`) + switchable 16 KB lower bank (`$8000–$BFFF`), switched in `bank_group::switch(to)` or `on_swap` via a PRG-ROM bus-conflict-safe write.
- **MMC1 (Mapper 1) / MMC3 (Mapper 4)**: Multiple PRG/CHR bank windows with `requires di` safety checks if an NMI handler accesses a bankable window, and automatic bank-ID assignment by `aun-link` into the `.nes` PRG-ROM image.

---

## 6. PC Engine / TurboGrafx-16 (`mos6502(huc6280)`) & `.pce` HuCard Output

When targeting `mos6502(huc6280)` (aliases: `pce`, `tg16`):

- **Memory Map**: Zero Page is placed at `$2000..=$20FF` and the hardware stack at `$2100..=$21FF` inside the 8 KiB Work RAM bank (`MPR1 = $F8`, `$2000..=$3FFF`). Hardware I/O (`VDC` `$0000`, `VCE` `$0400`, `PSG` `$0800`, `IRQ` `$1400`) lives in `MPR0 = $FF` (`$0000..=$1FFF`); accesses to `$0000..=$00FF` automatically emit forced 16-bit absolute instructions (`!$00xx`).
- **Boot Trampoline & Vectors**: On HuC6280 reset, `MPR7` (`$E000..=$FFFF`) maps to ROM bank `$00` (file offset `0x0000..0x1FFF`). `aun-6502` emits a compact `__aun_boot` trampoline at `$FFD0` that enables 7.16 MHz (`CSH`), maps `MPR0=$FF`, `MPR1=$F8`, and `MPR4..6=$01..$03`, and jumps to `__aun_reset`, followed by the 5 hardware vectors at `$FFF6..=$FFFF` (`IRQ2`, `IRQ1`, `TIMER`, `NMI`, `RESET`).
- **HuC6280 Extensions**: Static non-zero RAM initializers use hardware block transfer (`TII`), and the built-in assembler supports 65C02 + HuC6280 instructions (`BRA`, `STZ`, `PHX/PHY/PLX/PLY`, `CSH`/`CSL`, `TAM`/`TMA`, `ST0`/`ST1`/`ST2`, `TII`/`TDD`/`TIN`/`TIA`/`TAI`).
- **Packaging**: `aun-link::to_pce_rom` outputs a headerless 32 KiB `.pce` HuCard ROM (see `examples/pce_hucard.aun`).
