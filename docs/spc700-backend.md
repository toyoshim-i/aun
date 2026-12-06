---
id: spc700-backend
title: Sony SPC700 (SNES S-SMP) Audio CPU Backend
summary: Sony SPC700 codegen with hardware MUL YA / DIV YA,X, Direct Page and ARAM Uchiguri layout, built-in assembler, lightweight SPC700/S-DSP VM, and .spc output.
category: guide
---
# Aun Sony SPC700 / SNES S-SMP Backend (`aun-spc700`) v0.1

This document specifies `aun-spc700`, the Sony SPC700 (Super Famicom / SNES S-SMP audio CPU) backend built on Aun's unified CPU variant syntax and `aun-link` ELF32 foundation (see [Common Linker & ELF32 Design](linker-and-elf.md)).

---

## 1. Target Declaration & Memory Map

```aun
target snes_apu : spc700 {
    space DirectPage @ 0x0000..0x00EF; // $00F0..=$00FF are S-SMP MMIO registers
    stack HwStack    @ 0x0100..0x01FF; // 256-byte hardware stack
    space Code       @ 0x0200..0x2FFF; // Audio RAM code & ROM tables
    space ARam       @ 0x4000..0xFFBF; // Audio RAM data / BRR buffers ($FFC0..=$FFFF = IPL ROM)
}
```

- **Direct Page (`$00..=$EF`)**: `$00..=$0F` is reserved for compiler scratch (`DP_PTR0/1`, `DP_TMP0..7`, `DP_RET0..3`); `$10..=$EF` hosts *Uchiguri* call-graph frames and hot scalars, leaving `$F0..=$FF` strictly free for S-SMP MMIO (`CONTROL $F1`, `DSPADDR $F2`, `DSPDATA $F3`, `CPUIO0..3 $F4..$F7`, `T0TARGET..T2TARGET $FA..$FC`, `T0OUT..T2OUT $FD..$FF`).
- **Hardware Stack (`$0100..=$01FF`)**: Worst-case stack depth is statically proven (`MaxStack <= 256`).
- **Hardware 8-bit Math**: `u8 * u8` lowers directly to `MUL YA`, and `u8 / u8` / `u8 % u8` lower directly to `DIV YA, X`.

---

## 2. Built-in Assembler, `.spc` Output, and Built-in VM

- **Built-in Assembler (`crates/aun-spc700/src/asm.rs`)**: Supports official Sony SPC700 syntax (`MOV`, `MOVW`, `MUL YA`, `DIV YA, X`, `(dp)+Y`, `!abs`, `dp+X`, `CLRP`, `CLRC`, `SETC`, `BRA`, `CALL`, `RET`) and links through `aun-link`.
- **`.spc` Audio Output (`aun-link::to_spc_file`)**: Emits standard 66,048-byte `SNES-SPC700 Sound File Data v0.30` files playable directly in SPC700 music players, alongside `.elf`, `.bin`, `.asm`, and `.sym`.
- **Built-in Lightweight SPC700 / S-DSP VM (`crates/aun-spc700/tests/support/spc700_vm.rs`)**: Executes `.spc` images directly, capturing S-DSP register writes (`$F2`/`$F3`), CPUIO ports (`$F4..$F7`), and Timer 0 (`$FD`).
- **Playable Demo**: See `examples/snes_spc700.aun` (`aun build --release examples/snes_spc700.aun` -> `target/aun/snes_spc700.spc`).
