---
id: linker-and-elf
title: Common Linker, ELF32 Object Interchange, and CPU Variant Design
summary: Phase-separated compile/link architecture (aun-link), ELF32 object and executable interchange, target image converters, and unified CPU variant syntax.
category: guide
---
# Common Linker (`aun-link`), ELF32 Interchange, and CPU Variant Design

This document specifies the target architecture cleanup that precedes the MOS 6502 / Famicom backend:

1. **Unified CPU variant syntax** in the Target DSL (`target <name> : <arch>(<variant>)`).
2. **Clear phase separation** between whole-program compilation (WPO + ISA codegen/assembly) and linking / image packaging (`aun-link`).
3. **Standard ELF32** as the relocatable object and linked executable interchange format, avoiding custom binary object formats.
4. **Built-in lightweight test VMs** across all backends (`z80_vm.rs`, `mcs51_vm.rs`, `mos6502_vm.rs`).

---

## 1. Unified CPU Variant Syntax (Phase 1)

### 1.1 Target DSL Grammar

Target declarations generalize from `target <name> : <arch>` to an optional parenthesized CPU variant:

```aun
target pc88sr  : z80 { ... }
target ch559   : mcs51(ch559) { ... }
target famicom : mos6502(rp2a03) { ... }
target c64     : mos6502 { ... }          // default variant: nmos6502
// Future:
target x68030  : m68k(68030) { ... }
```

### 1.2 Canonical Architecture & Variant Mapping (`aun-ir`)

`TargetDef` stores `arch: String` and `variant: Option<String>` and resolves them into a strongly typed `TargetCpu`:

| `arch` | Allowed `variant` (default in **bold**) | Notes |
| --- | --- | --- |
| `z80` | **`z80`** | Standard Zilog Z80 (future: `r800`, `z180`) |
| `mcs51` | **`8051`**, `ch559` | `ch559` enables WCH CH559 dual-DPTR (`XBUS_AUX`) and CH559 SFR names |
| `mos6502` (or `6502`) | **`nmos6502`**, `rp2a03`, `huc6280` | `rp2a03` disables hardware BCD (`SED` never emitted); `huc6280` enables PC Engine instructions & MPR banking |
| `arm` | **`cortex_m33`** | ARMv8-M Mainline (Thumb-2) for RP2350 / Raspberry Pi Pico 2 (future: `cortex_m0plus`) |

### 1.3 Deprecation Policy (No Legacy Aliases)

Legacy top-level architecture aliases (`target foo : ch559`, `target foo : 8051`) are **rejected at compile time** with an explicit migration diagnostic rather than kept as silent aliases:

- `ch559` -> error: `target architecture 'ch559' is deprecated; use 'mcs51(ch559)'`
- `8051` -> error: `target architecture '8051' is deprecated; use 'mcs51'`

All in-tree tests, examples, and docs are updated to the new syntax in the same phase.

---

## 2. Compile / Link Phase Separation & WPO Preservation (Phase 2)

### 2.1 Why the Boundary Sits *After* WPO

Aun's core optimizations — *Uchiguri* call-graph/state-tree static RAM overlay, WPO-ABI register assignment, cross-function clobber propagation, pointer-space inference (`Data`/`XData`/`Code` or `ZeroPage`/`Ram`/`Rom`), and static stack-depth proofs — require whole-program visibility across all `.aun` modules.

Splitting individual `.aun` files into relocatable `.o` files *before* WPO would discard those facts unless full MIR were embedded in every object (LTO). For 8-bit targets (typically 1–64 KB), single-shot compilation across all `.aun` sources already finishes in milliseconds.

Therefore, the phase boundary is placed **after WPO and ISA code generation/assembly**:

```mermaid
flowchart LR
    AUN["All .aun sources\n+ Target DSL"] --> WPO["Compile Phase\naun-front -> aun-ir (WPO)\n-> ISA backend + assembler"]
    EXT["External .s sources"] --> ASM["ISA Assembler"]
    BIN["Binary assets\n(e.g. .chr ROM)"] --> ASSET["Asset Wrapper"]

    WPO --> OBJ1["Relocatable Object\n(ELF32)"]
    ASM --> OBJ2["Relocatable Object\n(ELF32)"]
    ASSET --> OBJ3["Relocatable Object\n(ELF32)"]

    OBJ1 --> LINK["Link Phase (aun-link)\nPlacement, Packing,\nRelocation, Budget Checks"]
    OBJ2 --> LINK
    OBJ3 --> LINK

    LINK --> ELF["Linked Executable\n(ELF32 + .note.aun.*)"]
    ELF --> C1[".bin + ovl_*.bin"]
    ELF --> C2[".ihx (Intel HEX)"]
    ELF --> C3[".nes (iNES / NES 2.0)"]
    ELF --> C4[".sym / .manifest.json"]
```

- **Zero WPO loss**: All `.aun` modules remain analyzed together, and internal branch relaxation (`JP -> JR`, `LJMP -> SJMP/AJMP`, etc.) completes inside the compile phase.
- **Forward-compatible with future LTO**: If a future high-end target ever needs per-module compilation with WPO, an optional `.aun.mir` section can be added to the exact same ELF32 `.o` container (FatLTO style) without changing the surrounding toolchain.

---

## 3. `crates/aun-link` Architecture

### 3.1 Core Data Model (`aun_link::obj`)

Backends emit a clean, ISA-agnostic `RelocObject` (which round-trips 1:1 with ELF32 `ET_REL`):

- **`Section`**:
  - `name: String` (e.g. `.text`, `.rodata`, `.data`, `.bss`, `.zp`, `.vectors`, `.chr`, `.ovl.<state>`)
  - `kind: SectionKind` (`ProgBits`, `NoBits`, `Note`)
  - `space: Option<String>` / `bank: Option<String>` / `overlay: Option<OverlayTag>`
  - `fixed_addr: Option<u32>` (for hardware vectors like `$0000`, `$FFFA`, `.org` regions)
  - `align: u32` (e.g. 256 for SoA tables, OAM DMA buffers, LUTs)
  - `data: Vec<u8>` (or `size: u32` for `NoBits`)
  - `relocs: Vec<Reloc>`
- **`Symbol`**: `name`, `binding` (`Local`, `Global`, `Weak`), `section` (or `Absolute(u32)` / `Undefined`), `value: u32`, `size: u32`.
- **`Reloc`**: `offset: u32`, `symbol: SymbolId`, `addend: i32`, `kind: RelocKind`.

### 3.2 ELF32 Encoding (`aun_link::elf`)

Rather than inventing a proprietary object format, `aun-link` serializes and parses standard 32-bit little-endian ELF (`ELFCLASS32`, `ELFDATA2LSB`):

- **Machine IDs (`e_machine`)**:
  - `EM_Z80` (`220`)
  - `EM_8051` (`165`)
  - `EM_6502` (`257` — matching `llvm-mos` convention)
  - `EM_68K` (`4`, big-endian `ELFDATA2MSB`)
  - `EM_386` (`3`, 16-bit real-mode `i8086`)
  - `EM_ARM` (`40`, ARMv8-M Thumb-2)
- **Relocation Kinds**:
  - Shared/common byte-level kinds mapped per `e_machine`: `Abs16`, `Abs8` (ZP / IRAM), `Lo8`, `Hi8`, `Rel8` (signed PC-relative branch), plus ISA-specific kinds (e.g. MCS-51 `Ajmp11` for `AJMP`/`ACALL`).
- **Aun Metadata (`.note.aun.*`)**:
  - Target space/bank/overlay layout descriptors, stack-depth analysis summary, and panic-site table are carried in standard ELF `SHT_NOTE` sections so image converters and inspection tools have full fidelity without non-standard ELF headers.

### 3.3 Common Linker Core (`aun_link::link`)

1. **Symbol Resolution**: Merge all input `RelocObject`s; reject duplicate globals and unresolved externals.
2. **Placement & Packing**:
   - Place fixed-address sections first (e.g. interrupt vectors `$0000..$007F` on 8051, `$FFFA..$FFFF` on 6502, `_HEADER` on Z80).
   - Place aligned sections (e.g. 256-byte page boundaries) and backfill pre-boundary alignment gaps with smaller relocatable sections (preserving `aun-z80::packer`'s gap-filling quality).
   - Place bank-scoped and overlay-scoped sections at their declared virtual addresses (VMA) while assigning distinct load/file offsets (LMA) for ROM banks and overlay binaries.
3. **Relocation Patching**: Resolve all `Reloc` entries with range checking (e.g. `Abs8` must fit `0x00..=0xFF`, `Rel8` must fit `-128..=127`).
4. **Budget Verification**: Check every declared `space`, `bank`, and `overlay_slot` against its bounds, reporting exact overflow byte counts.
5. **Output**: Produce a `LinkedImage` convertible directly to `ET_EXEC` ELF32.

### 3.4 Target Image Converters (`aun_link::format`)

All converters consume `LinkedImage` / linked ELF32:

| Format | Module | Output | Used By |
| --- | --- | --- | --- |
| Flat binary + overlays | `format::bin` | `{stem}.bin`, `ovl_*.bin` | Z80, MCS-51, 6502 |
| Intel HEX | `format::ihx` | `{stem}.ihx` | MCS-51, Z80 |
| iNES / NES 2.0 | `format::nes` | `{stem}.nes` (16-byte header + PRG-ROM + CHR-ROM) | 6502 / Famicom |
| UF2 | `format::to_uf2` | `{stem}.uf2` (512-byte UF2 blocks with `RP2350_ARM_S` / `RP2040` family IDs) | ARM Cortex-M33 / Pico 2 |
| Symbol & Manifest | `format::sym`, `format::manifest` | `{stem}.sym`, `{stem}.manifest.json` | All targets |
| ELF32 | `elf::write_exec` | `{stem}.elf` | All targets (optional `--emit-elf` or default) |

---

## 4. Migration of Existing Backends & Built-in Test VMs (Phase 2)

Existing ISAs are migrated onto `aun-link` **before** adding `aun-6502`, so the third backend builds on a proven foundation:

1. **`aun-mcs51` migration + built-in lightweight 8051 VM**:
   - Refactor `aun-mcs51::asm` to emit `aun_link::RelocObject` and link through `aun-link` to produce `.elf` / `.ihx` / `.bin` / `.sym`.
   - Add a built-in lightweight MCS-51 / CH559 test VM at `crates/aun-mcs51/tests/support/mcs51_vm.rs` (matching `crates/aun-z80/tests/support/z80_vm.rs`), covering core 8051 instructions, IRAM/XRAM/ROM Harvard spaces, SFR/sbit latches, Timer0 IRQ, and CH559 dual-DPTR (`XBUS_AUX`). Existing `sim559` tests remain compatible while compiler E2E tests no longer depend on an external simulator binary.
2. **`aun-z80` migration**:
   - Route `aun-z80` assembled sections (Aun LIR + external `.s` + overlays) through `aun-link` while preserving `JP -> JR` relaxation, 256B gap packing, `--format sdasz80`, and all `z80_e2e` / `bench` results.
3. **`aun-cli` unification**:
   - Replace per-architecture output plumbing in `crates/aun-cli/src/cmd/build.rs` with a single pipeline: `compile -> aun-link -> format converters`.
