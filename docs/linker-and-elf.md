---
id: linker-and-elf
title: Common Linker, ELF32 Interchange, and CPU Variants
summary: Phase-separated compile/link architecture (aun-link), ELF32 object and executable interchange, target image converters, and unified CPU variant syntax.
category: guide
---
# Common Linker (`aun-link`), ELF32 Interchange, and CPU Variants

This document describes the CPU variant syntax of target declarations, the split between whole-program compilation and linking, and `aun-link`, the linker and image packager that the backends with a built-in assembler share.

---

## 1. CPU Variant Syntax

### 1.1 Target DSL Grammar

A target declaration is `target <name> : <arch>` with an optional CPU variant in parentheses:

```aun
target pc88sr  : z80 { ... }
target ch559   : mcs51(ch559) { ... }
target famicom : mos6502(rp2a03) { ... }
target c64     : mos6502 { ... }          // default variant: nmos6502
```

### 1.2 Canonical Architecture & Variant Mapping (`aun-ir`)

`TargetDef` stores `arch: String` and `variant: Option<String>` and resolves them into a strongly typed `TargetCpu`:

| `arch` | Allowed `variant` (default in **bold**) | Notes |
| --- | --- | --- |
| `z80` | **`z80`**, `sm83` | `sm83` is the Game Boy CPU |
| `mcs51` | **`8051`**, `ch559` | `ch559` enables WCH CH559 dual-DPTR (`XBUS_AUX`) and CH559 SFR names |
| `mos6502` (or `6502`) | **`nmos6502`**, `rp2a03`, `huc6280` | `rp2a03` has no hardware BCD; `huc6280` enables PC Engine instructions & MPR banking |
| `wdc65816` | **`65c816`**, `5a22` | `5a22` is the Super Famicom / SNES CPU |
| `spc700` | **`spc700`** | SNES S-SMP audio CPU |
| `m68k` | **`68000`** | |
| `i8086` | **`8086`** | 16-bit real mode |
| `arm` | **`cortex_m33`** | ARMv8-M Mainline (Thumb-2) for RP2350 / Raspberry Pi Pico 2 |
| `aarch64` | **`armv8a`** | Apple Silicon and Linux AArch64 |
| `pi32v2` | **`r3`** | JieLi AC791N |
| `wasm32` | **`mvp`**, `simd128` | |

### 1.3 Removed Architecture Names

The former top-level names are rejected at compile time with a migration diagnostic:

- `ch559` -> error: `target architecture 'ch559' is deprecated; use 'mcs51(ch559)'`
- `8051` -> error: `target architecture '8051' is deprecated; use 'mcs51'`

---

## 2. Compile / Link Phase Separation

### 2.1 Why the Boundary Sits *After* WPO

Aun's core optimizations — *Uchiguri* call-graph/state-tree static RAM overlay, WPO-ABI register assignment, cross-function clobber propagation, pointer-space inference (`Data`/`XData`/`Code` or `ZeroPage`/`Ram`/`Rom`), and static stack-depth proofs — require whole-program visibility across all `.aun` modules.

Splitting individual `.aun` files into relocatable `.o` files *before* WPO would discard those facts unless full MIR were embedded in every object (LTO). For 8-bit targets (typically 1–64 KB), single-shot compilation across all `.aun` sources already finishes in milliseconds.

Therefore, the phase boundary is placed **after WPO and ISA code generation/assembly**:

```mermaid
flowchart LR
    AUN["All .aun sources\n+ Target DSL"] --> WPO["Compile Phase\naun-front -> aun-ir (WPO)\n-> ISA backend + assembler"]
    WPO --> OBJ["RelocObject\n(assembled segments + symbols)"]
    OBJ --> LINK["Link Phase (aun-link)\nPlacement, Packing,\nRelocation, Budget Checks"]
    LINK --> IMG["LinkedImage"]
    IMG --> ELF["ELF32 executable"]
    IMG --> CONV["Target images\n(.bin, .ihx, .nes, .uf2, ...)"]
```

- **Zero WPO loss**: All `.aun` modules remain analyzed together, and internal branch relaxation (`JP -> JR`, `LJMP -> SJMP/AJMP`, etc.) completes inside the compile phase.
- AArch64, `pi32v2`, and `--format sdasz80` output is assembly text for the platform's own assembler and linker, and `wasm32` writes its own `.wasm` / `.o`. They do not use `aun-link`.

---

## 3. `crates/aun-link` Architecture

### 3.1 Core Data Model (`aun_link::obj`)

Backends emit an ISA-agnostic `RelocObject`, which round-trips with ELF32 `ET_REL`:

- **`Section`**:
  - `name: String` (e.g. `.text`, `.rodata`, `.data`, `.bss`, `.vectors`)
  - `kind: SectionKind` (`ProgBits`, `NoBits`, `Note`)
  - `space`, `bank`, `overlay`: optional names of the target region
  - `fixed_addr: Option<u32>` (hardware vectors like `$FFFA`, `.org` regions)
  - `align: u32` (e.g. 256 for SoA tables, OAM DMA buffers, LUTs)
  - `data: Vec<u8>`, or `nobits_size: u32` for `NoBits`
  - `relocs: Vec<Reloc>`
- **`Symbol`**: `name`, `binding` (`Local`, `Global`, `Weak`), `location` (section and offset, `Absolute`, or `Undefined`), `size`.
- **`Reloc`**: `offset`, `symbol` (by name), `addend`, `kind: RelocKind`.

### 3.2 ELF32 Encoding (`aun_link::elf`)

`aun-link` writes and reads standard 32-bit ELF, little-endian except for `m68k`:

- **Machine IDs (`e_machine`)**: `EM_Z80` (`220`), `EM_8051` (`165`), `EM_6502` (`257`, matching `llvm-mos`), `EM_65816` (`258`), `EM_SPC700` (`259`), `EM_68K` (`4`), `EM_386` (`3`, for `i8086`), `EM_ARM` (`40`).
- **Relocation kinds**: `Abs32`, `Abs16`, `Abs8` (ZP / IRAM), `Lo8`, `Hi8`, `Rel8` (signed PC-relative branch), and MCS-51 `Ajmp11` for `AJMP`/`ACALL`.
- **Aun metadata**: the `SHT_NOTE` section `.note.aun.secmeta` carries each section's space, bank, and overlay names and its load address.

### 3.3 Common Linker Core (`aun_link::link`)

1. **Symbol Resolution**: Merge all input `RelocObject`s; reject duplicate globals and unresolved externals.
2. **Placement & Packing**:
   - Place fixed-address sections first (e.g. interrupt vectors `$0000..$007F` on 8051, `$FFFA..$FFFF` on 6502).
   - Place the others at the lowest free, suitably aligned gap of their region.
   - A region can have a load address (LMA) different from its virtual address (VMA).
3. **Relocation Patching**: Resolve all `Reloc` entries with range checking (e.g. `Abs8` must fit `0x00..=0xFF`, `Rel8` must fit `-128..=127`).
4. **Budget Verification**: Reject sections that overflow their region, reporting the overflow in bytes.
5. **Output**: Produce a `LinkedImage`, the input of the ELF writer and the image converters.

`aun-z80` places and packs its resident and overlay blobs itself (`packer.rs`) and uses `aun-link` for the ELF output.

### 3.4 Target Image Converters (`aun_link::format`)

| Format | Function | Output | Used By |
| --- | --- | --- | --- |
| ELF32 | `write_exec_elf` | `.elf` | All targets that link through `aun-link`, and Z80 |
| Flat binary | `to_flat_bin` | `.bin` | MCS-51, 6502, 65C816, SPC700, M68K, i8086, ARM |
| Intel HEX | `to_intel_hex` | `.ihx` | MCS-51 |
| iNES / NES 2.0 | `to_nes_rom` | `.nes` | `mos6502(rp2a03)` |
| HuCard | `to_pce_rom` | `.pce` | `mos6502(huc6280)` |
| SNES LoROM | `to_sfc_rom` | `.sfc` | 65C816 |
| SPC700 sound file | `to_spc_file` | `.spc` | SPC700 |
| Mega Drive ROM | `to_md_rom` | `.md` | M68K |
| Human68k executable | `to_x68k_x` | `.x` | M68K (X68000) |
| MS-DOS executable | `to_dos_com` | `.com` | i8086 |
| UF2 | `to_uf2` | `.uf2` (RP2350 / RP2040 family IDs) | ARM Cortex-M33 |

`.sym` and `.manifest.json` are written by the backends.

---

## 4. Test VMs

Each backend has a built-in VM for its end-to-end tests, so they need no external simulator: `crates/aun-<isa>/tests/support/*_vm.rs`, and `crates/aun-wasm/src/vm.rs` for WebAssembly. The `sim559` tests of `aun-mcs51` additionally run on [`sim559`](https://github.com/toyoshim-i/sim559).
