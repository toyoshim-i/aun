---
id: wdc65816-backend
title: WDC 65C816 and Super Famicom (Ricoh 5A22) Backend
summary: WDC 65C816 / Ricoh 5A22 native-mode codegen, Direct Page and WRAM Uchiguri layout, built-in assembler, lightweight 65C816 VM, and SNES LoROM .sfc packaging.
category: guide
---
# Aun WDC 65C816 / Super Famicom (Ricoh 5A22) Backend (`aun-65816`) v0.1

This document specifies `aun-65816`, the independent WDC 65C816 / Ricoh 5A22 (Super Famicom / SNES) backend built on top of Aun's unified CPU variant syntax and `aun-link` ELF32 linker foundation (see [Common Linker & ELF32 Design](linker-and-elf.md)).

---

## 1. Supported CPU Variants

```aun
target sfc : wdc65816(5a22) { ... }    // Ricoh 5A22 (Super Famicom / SNES)
target generic816 : wdc65816 { ... }   // default: 65c816
```

- **`65c816`** (default): Generic WDC 65C816 native-mode target.
- **`5a22`** (aliases: `ricoh5a22`, `snes`, `sfc`): Super Famicom / SNES Ricoh 5A22 target; `aun build` automatically emits a headerless LoROM `.sfc` ROM alongside `.elf`, `.bin`, `.asm`, and `.sym`.

---

## 2. Native Mode, Unified Direct Page / WRAM Layout, and 16-bit Stack

```aun
target sfc : wdc65816(5a22) {
    space DirectPage @ 0x0000..0x00FF;
    space WRam       @ 0x0200..0x1DFF;
    stack HwStack    @ 0x1E00..0x1FFF; // 16-bit native hardware stack in WRAM
    space LoRom      @ 0x8000..0xFFFF;

    interrupt_controller SnesInt {
        disable => asm!("sei");
        enable  => asm!("cli");
        source Nmi @ vector(0xFFEA);
    }
}
```

- **Native-Mode Boot (`__aun_reset`)**: Executes `SEI; CLC; XCE` to leave 6502 emulation mode, sets the 16-bit hardware stack pointer (`REP #$10; LDX #$1FFF; TXS; SEP #$30`), initializes Direct Page `D = $0000` (`PEA $0000; PLD`) and Data Bank `DBR = PBR` (`PHK; PLB`), clears Direct Page/WRAM via `STZ` and `__aun_memset`, copies non-zero static initializers, and calls `main`.
- **Unified Direct Page & WRAM *Uchiguri***: Programmers only annotate `#[space(DirectPage)]` when desired; pointers, slices, and hot scalars are automatically clustered into Direct Page (`$10..=$FF`, with `$00..=$0F` reserved for compiler scratch) via call-graph *Uchiguri* coloring, while arrays, machines, and overflow spill to `WRam`.
- **Native Hardware Vectors**: Emits both native vectors (`$FFE4..=$FFEF`, including `NMI @ $FFEA` and `IRQ @ $FFEE`) and emulation vectors (`$FFF4..=$FFFF`, including `RESET @ $FFFC`), leaving `$FFC0..=$FFDF` clean for the SNES internal header.
- **Native 65C816 Idioms**: Uses `STZ` for zero-stores, `BRA` for unconditional short branches, and `PHX`/`PHY`/`PLX`/`PLY` in `#[interrupt(Nmi)]` / `#[interrupt(Irq)]` wrappers.

---

## 3. Built-in 65C816 Assembler, `.sfc` Packaging, and Built-in VM

- **Built-in Assembler (`crates/aun-65816/src/asm.rs`)**: Supports 6502/65C02/65C816 mnemonics including `.a8`/`.a16`/`.i8`/`.i16` immediate width directives, emitting `aun_link::RelocObject` (`Arch::Wdc65816`).
- **Headerless LoROM `.sfc` (`aun-link::to_sfc_rom`)**: Stamps the 32-byte internal SNES header at `$FFC0..=$FFDF` (21-byte title, LoROM map mode `$20`, ROM size byte, and exact 16-bit checksum + complement at `$FFDC..=$FFDF`).
- **Built-in Lightweight 65C816 / 5A22 VM (`crates/aun-65816/tests/support/wdc65816_vm.rs`)**: Pure-Rust 65C816 core with Emulation/Native mode, 16-bit `S`/`D`/`X`/`Y`, S-PPU VRAM/CGRAM/OAM capture, 5A22 hardware 8x8 multiplier (`$4202/$4203 -> $4216/$4217`), and SNES checksum verification.
- **Playable Demo**: See `examples/sfc_lorom.aun` (`aun build --release examples/sfc_lorom.aun` -> `target/aun/sfc_lorom.sfc`).
