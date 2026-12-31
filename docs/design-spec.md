---
id: design-spec
title: Aun Language and Compiler Design Specification
summary: High-level design principles, architectural decisions, and target goals for Aun.
category: guide
---
# Aun Language and Compiler Design Specification

> [!NOTE]
> **Aun** (Japanese: 阿吽) is a systems programming language and integrated development toolchain designed for 8/16/32/64-bit retro, embedded, and WebAssembly targets (**Z80**, **MCS-51**, **MOS 6502 / RP2A03 / HuC6280**, **WDC 65C816 / 5A22**, **Sony SPC700**, **Motorola 68000**, **Intel 8086**, **ARM Cortex-M33**, **AArch64**, **JieLi pi32v2**, and **WebAssembly `wasm32`**), centered on **first-class state machines**, **static memory layout (*Uchiguri*)**, and **whole-program optimizing ABIs (WPO-ABI)**.
>
> The name draws from three ideas: the Buddhist sculptor's tradition of *ichiboku-zukuri* (carving a statue directly out of a single tree trunk, hollowing out the interior via *uchiguri*), the paired *Kongōrikishi* temple guardians (*Agyō* and *Ungyō*) standing watch against invalid state (representing static and dynamic checks), and *A-Un*—the beginning and the end—expressing state machines operating in seamless harmony with the hardware.

---

## 1. Architectural Decisions (Finalized)

| ID | Area | Decision |
| :-: | :--- | :--- |
| **AD-1** | Language Name, CLI, Extension | **`Aun`** / CLI: `aun` / File extension: `.aun` |
| **AD-2** | Compiler Implementation Language | **Rust** (multi-crate workspace) |
| **AD-3** | Static Memory Safety (Borrow Model) | **Second-Class References** (`&T` / `&mut T` allowed in function parameters, local scopes, and [Level-1 returns](language-reference.md); prohibited in `struct` or `state` fields) + **static constant slices (`&const [T]`)** + **1-byte `Handle<T>` for `Pool`**. Statically prevents dangling references and aliasing with zero lifetime annotations |
| **AD-4** | FFI with Existing Assets | **Register-explicit FFI** (declaring arguments, return registers, and `clobbers`) supported from the start to allow incremental migration alongside existing assembly such as `bbb88`'s `hal_pc88.s` and `mdxnt` |
| **AD-5** | Code Generation & Linking | **Built-in per-ISA assemblers and shared ELF32 linker (`aun-link`)** (full control over WPO, static RAM overlays, multi-overlay binaries, and target image packaging). Emits `.asm` dumps, `.elf`, symbol tables, and manifests for inspection |
| **AD-6** | Dynamic Check Traps & Granularity | **User-defined panic handler** (defaults to emulator trap port output / `RST` + halt loop). Checks can be toggled **build-wide as well as per module or function** |
| **AD-7** | Host Test Execution | Executed via a **built-in IR interpreter** (no external C compiler required; provides rich diagnostics for state transition history and check violations) |
| **AD-8** | First MVP Goal | **Rewrite part of `bbb88`'s `physics` / `stage1`** and benchmark code size and T-states on QUASI88 against the SDCC and hand-written ASM versions |
| **AD-9** | Existing ASM Interop | Built-in Z80 assembler includes an **SDASZ80 (`.s`) compatible parser**, allowing existing assembly files (e.g., `hal_pc88.s`, `mdxnt`) to be assembled and linked directly |
| **AD-10** | Overflow & Saturation Operators | Separated by operator: standard (`+`, `-`, `*`) traps in Debug and wraps in Release; `+|`, `-|`, `*|` saturate; `+%`, `-%`, `*%` explicitly wrap without trapping |
| **AD-11** | State `transit` Control Flow | `transit TargetState { ... }` ends **all active handlers of the states that are left** (a state-level non-local exit), then runs `on_exit` -> state update -> `on_enter`. Handlers of a surviving ancestor and code outside the machine continue. Code after it in a handler that ends, and passing a value out of a left state, are compile-time errors |
| **AD-12** | `Pool<T, N>` Handle Layout | `Handle<T>` is **always 1 byte (`u8`)** (`N <= 255`) in both Debug and Release; Debug uses a separate side table for UAF/bounds checks, eliminated (0 bytes) in Release |

### Detailed Specifications
- [Compiler Internals](internals.md) — 5-layer pipeline, MIR optimizer, parallelism, caching, and backend architecture
- [Language Reference](language-reference.md) — Syntax, type system, borrows, `Pool`/`Handle`, state machines, and FFI
- [Target Definitions, *Uchiguri* Memory, Banks, and Overlays](target-and-memory.md) — Target DSL, memory spaces, banking, ISRs, and overlays
- [IR (`aun-ir`) and Host Interpreter (`aun-interp`)](ir-and-interpreter.md) — Target-independent IR, middle-end passes, and host test runner
- [Common Linker & ELF32 Interchange (`aun-link`)](linker-and-elf.md) — Post-WPO linking, ELF32 `ET_REL`/`ET_EXEC`, and target image packaging
- **ISA Backend Specifications**:
  - 8-bit: [Z80 (`aun-z80`)](z80-backend.md) · [MCS-51 (`aun-mcs51`)](mcs51-backend.md) · [MOS 6502 / RP2A03 / HuC6280 (`aun-6502`)](mos6502-backend.md) · [Sony SPC700 (`aun-spc700`)](spc700-backend.md)
  - 16-bit: [WDC 65C816 / 5A22 (`aun-65816`)](wdc65816-backend.md) · [Intel 8086 (`aun-i8086`)](i8086-backend.md)
  - 32/64-bit & WebAssembly: [Motorola 68000 (`aun-m68k`)](m68k-backend.md) · [ARM Cortex-M33 (`aun-arm`)](arm-backend.md) · [AArch64 (`aun-aarch64`)](aarch64-backend.md) · [JieLi pi32v2 (`aun-pi32v2`)](pi32v2-backend.md) · [WebAssembly `wasm32` (`aun-wasm`)](wasm32-backend.md)

---

## 2. Overall Compiler Architecture

```mermaid
flowchart TD
    Src["Application (.aun) + Target Definition (board.aun)"] --> FE["aun-front (Lexer / Parser / Type & Borrow Checker)"]
    FE --> SA["Static Analysis Layer (Target-Independent)"]
    subgraph SA["Static Analysis Layer"]
        SM["State Machine Transition Verification"]
        OV["Uchiguri: Call Graph + State Tree RAM Overlay Allocation"]
        BK["Bank, Interrupt, and Overlay Consistency Checks"]
    end
    SA --> IR["aun-ir (Middle-End Optimizations)"]
    subgraph IR["aun-ir"]
        SOA["Automatic Pool SoA Expansion / 256B Alignment"]
        OPT["Bank Switch & DI/EI Hoisting / Redundancy Elimination"]
        CHK["Dynamic Check Node Insertion (Eliminated in Release)"]
    end
    IR --> Interp["aun-interp (Host Test Execution)"]
    IR --> Backends["ISA Backends (11 Targets: WPO-ABI, Uchiguri / Frame Layout, RegAlloc, Peephole)\naun-{z80, mcs51, 6502, 65816, spc700, m68k, i8086, arm, aarch64, pi32v2, wasm}"]
    Backends --> Link["aun-link & Target Packagers\n(.bin / .elf / .ihx / .nes / .pce / .sfc / .spc / .md / .x / .com / .uf2 / .s / .wasm / .h / manifest.json)"]
```

---

## 3. Core Language Specification (Syntax and Semantics)

### 3.1 Type System (8-Bit-First)

* **Strict integer types (no implicit 16-bit promotion)**: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `bool`. Mixed-width operations require explicit `as` casts.
* **First-class fixed-point types**: `q8_8` (signed 16-bit, 8 fractional bits), `q10_6` (signed 16-bit, 6 fractional bits), and generic `fixed<Base, FracBits>`.
  - Byte-aligned fractional widths such as `q8_8::int()` lower to a zero-shift high-byte extraction on 8-bit targets (and a single arithmetic right shift on 16/32/64-bit targets); `q10_6::int()` lowers to minimal target-specific shift sequences.
* **References and handles (AD-3)**:
  - `&T` / `&mut T`: Permitted for function parameters, local variables, and Level-1 returns (storing them in `struct` or `state` fields is a compile-time error). `&mut T` is exclusive within its scope (aliasing is forbidden).
  - `&const [T]`: Read-only slice pointing to ROM / static constant data. May be stored in `struct` and `state` fields.
  - `Pool<T, N>` and `Handle<T>`: Static object pool holding up to `N` elements (`Handle<T>` is a 1-byte `u8` when `N <= 255`). `#[layout(soa)]` stores each field in its own array; add `#[align(256)]` to align the arrays to 256 bytes.

### 3.2 First-Class State Machines (`machine` / `state` / `transitions`)

A state machine is defined as a language-native tagged union with an explicit table of permitted transitions and lifecycle hooks. Nesting another `machine` inside a `state` field uniformly expresses both **Hierarchical State Machines (HSM)** and **orthogonal (parallel) states**.

```aun
machine Ball {
    // Fields shared across all states
    x: q10_6,
    y: q10_6,

    // State-local fields (RAM automatically overlaid across mutually exclusive states = Uchiguri)
    state Inactive;
    state InShooter { power: u8 };
    state InPlay { vx: q8_8, vy: q8_8, skill_timer: u16 };
    state MagnetHeld { hold_timer: u8 };

    // Permitted transition declarations (all other transitions are forbidden)
    transitions {
        Inactive   -> InShooter;
        InShooter  -> InPlay | Inactive;
        InPlay     -> MagnetHeld | Inactive;
        MagnetHeld -> InPlay | Inactive;
    }

    // Per-state handlers (current state is statically known inside each block)
    on InShooter {
        fn on_enter(&mut self) {
            self.power = 0;
        }

        fn step(&mut self, inp: &InputState) {
            if inp.plunger == 0 && self.power > 0 {
                // [Static transition] Verified at compile time against `InShooter -> InPlay` (0 runtime cost).
                // For example, writing `transit MagnetHeld { ... }` is a compile-time error.
                transit InPlay {
                    vx: 0.0,
                    vy: -(self.power as q8_8),
                    skill_timer: 120,
                };
            }
        }
    }

    on InPlay {
        fn step(&mut self, inp: &InputState) {
            // Physics update...
        }
    }
}
```

#### Clear Boundary Between Static and Dynamic Checks

1. **Static transitions (100% compile-time verified, zero overhead)**
   - Inside an `on StateA { ... }` block or a `match ball { StateA(s) => ... }` arm, the current state is statically known to be `StateA` at the type level.
   - Any `transit StateB { ... }` in this context is checked against the transition table at compile time; disallowed transitions are **compile-time errors**.
2. **Dynamic transitions (checked in Debug builds, 0 bytes in Release builds)**
   - When calling `ball.transit(StateB { ... })` from an external event or generic function where the current state is not statically known:
     - **Debug builds**: Dynamically checks whether `(cur, StateB)` is permitted by the transition bitmask, invoking the panic handler (`PanicCode::InvalidTransition`) on violation.
     - **Release builds**: Eliminates the check completely, emitting only the `on_exit` -> state update -> `on_enter` sequence.
   - Adding `#[strict_transitions]` to a module or `machine` forbids dynamic transitions altogether, requiring every transition to occur in a statically narrowed (`on` / `match`) context.

#### Target Code Generation Example (Z80)
* The state tag stores the **state ID**, which indexes a table of handler addresses. When running from RAM with `#[dispatch(patchable)]`, a transition instead patches the target of a `JP xxxx` instruction.

---

### 3.3 Static Memory Allocation & *Uchiguri* (RAM Overlay)

* Non-reentrant local variables, global variables, and state machines are placed in **static *Uchiguri* frames** rather than per-call stack frames—at fixed addresses on 8/16-bit targets (zero stack-frame indexing overhead) or base-register-relative frames (`r9` on ARM Cortex-M33, `x19` on AArch64, `r15` on JieLi `pi32v2`, linear-memory base on `wasm32`) to support both static-BSS and `--context` multi-instance modes.
* The compiler constructs a unified interference graph combining the **function call graph** and the **state machine exclusivity tree**, using graph coloring to assign the same RAM addresses/offsets to variables that can never be live simultaneously.
* Interrupt service routine (ISR) call graphs are treated as always interfering with the main thread, guaranteeing 100% separation from main-thread RAM regions.
* Only functions explicitly annotated with `#[reentrant]` use stack frames for recursion.
* At link time, the compiler statically computes the maximum stack depth from the final emitted code (return addresses, register saves, and interrupt nesting) and fails the build if it exceeds the declared `stack` budget.

### 3.4 Whole-Program Optimizing ABI (WPO-ABI)

Because Aun compiles all `.aun` modules of a program together (AD-5), **internal functions are not bound to a rigid, stack-heavy C calling convention**. Instead, each backend synthesizes a target-appropriate **WPO-ABI** across the whole call graph:

* **Per-function internal conventions**: Internal functions pass hot arguments in target registers and place overflow arguments in the callee's *Uchiguri* static parameter slots (never pushing to the hardware stack unless `#[reentrant]`). Backends with scarce registers (most aggressively `aun-z80`, and also `aun-6502`, `aun-mcs51`, `aun-65816`, `aun-spc700`, `aun-i8086`, `aun-m68k`, `aun-arm`) combine this with pointer-register sharing (e.g., keeping a struct pointer live in `IX` across helper calls on Z80) and **bottom-up interprocedural register clobber propagation (IPRA)** so callers only save registers that are both live and actually clobbered by the callee.
* **Standard ABI boundaries**: Explicit exports (`#[export]` / `#[export("...")]`), `extern` FFI routines, and linkable library targets (`--format sdasz80`, `darwin-s`/`elf-s`, `pi32v2`, `wasm32`) automatically bridge to the platform's standard C / host ABI (such as SDCC `--sdcccall(1)` on Z80, AAPCS on ARM/AArch64, or WebAssembly module exports).
* See each backend specification (for example [Z80](z80-backend.md#1-z80-wpo-abi-calling-conventions), [MOS 6502](mos6502-backend.md#3-1-registers-internal-wpo-abi), [MCS-51](mcs51-backend.md), [ARM Cortex-M33](arm-backend.md)) for exact per-ISA register assignments.

---

### 3.5 Target Definitions: Memory Spaces, Banks, Interrupts, and Overlays

Hardware-specific details are declared once in a target definition file (e.g., `board/pc88sr.aun`).

```aun
// board/pc88sr.aun (PC-8801mkIISR standard: 64KB + 4KB High-Speed RAM)
target pc88sr : z80 {
    space MainRam       @ 0x0100..0xBFFF;
    stack MainStack     @ 0xBE00..0xBFFF; // Max 512B statically verified

    // Multi-banked window at 0xC000..0xFFFF
    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam  @ 0xC000..0xEFFF; // Back Main RAM (g_state, ANM2)
        bank HighSpeedRam @ 0xF000..0xFFFF; // High-Speed RAM front (g_cap, TVRAM)
        bank HiddenBgmRam @ 0xF000..0xFFFF requires di; // Hidden 4KB (Port 0x32 bit4=1)
        bank VramAlu      @ 0xC000..0xFFFF requires di; // GVRAM ALU (GAM=1)
        bank VramB        @ 0xC000..0xFFFF requires di;
        bank VramR        @ 0xC000..0xFFFF requires di;
        bank VramG        @ 0xC000..0xFFFF requires di;

        default HighMainRam + HighSpeedRam;

        switch(to) {
            HighMainRam + HighSpeedRam => { io_out(0x35, 0x00); io_out(0x5F, 0); }
            HiddenBgmRam               => { io_out(0x32, shadow_32 | 0x10); }
            VramAlu                    => { io_out(0x32, shadow_32 | 0x40); io_out(0x35, 0x80); }
            VramB                      => { io_out(0x5C, 0); }
            VramR                      => { io_out(0x5D, 0); }
            VramG                      => { io_out(0x5E, 0); }
        }
    }

    interrupt_controller Pc88Int {
        disable => asm!("di");
        enable  => asm!("ei");
        source Vrtc  @ im2(0xF302) { rearm => io_out(0xE4, shadow_e4); }
        source Sound @ im2(0xF308) { rearm => io_out(0xE4, shadow_e4); }
    }

    // Tree Uchiguri memory swap callback (receives LCA differential &const [LoadOp] slice)
    on_swap(ops: &const [LoadOp]) => hal_swap_overlays(ops);
}
```

#### Compiler Safety Guarantees and Optimizations
* **Static bank conflict detection**: Accessing a variable `in HighMainRam` directly inside a `with bank(VramAlu) { ... }` scope is a compile-time error because `VramAlu` shadows `0xC000..0xFFFF`.
* **Redundant switch elimination**: Hoists `with bank(...)` out of loops to minimize unnecessary `OUT` and `DI`/`EI` instructions.
* **Hierarchical state x tree overlay integration (`#[swap_boundary]` / `#[overlay]`)**:
  ```aun
  machine App {
      total_score: u32, // Placed in resident MainRam

      #[swap_boundary] state Title { cursor: u8 };
      #[swap_boundary]
      state InGame {
          lives: u8,
          #[space(HighMainRam)]
          static mut BUF: [u8; 64];
          #[swap_boundary] state Stage1 { wave: u8 };
          #[swap_boundary] state Stage2 { boss_hp: u8 };
          initial Stage1;
      }

      transitions {
          Title          -> InGame;
          InGame::Stage1 -> InGame::Stage2;
          InGame         -> Title;
      }
  }
  ```
  - Automatically partitions code, ROM constants, sub-machines, and external `.s` modules (`--asm StatePath=file.s`, `[overlay_asm]`, `#[overlay(State)] extern "asm"`) by call-graph LCA and lays out mutually exclusive subtrees using tree *Uchiguri* packing without manual slot base addresses.
  - Emits Resident transition trampolines with LCA differential `on_exit` / `on_swap(ops)` / `on_enter` hooks and tail-jump exit protection so active overlays never overwrite themselves mid-execution.
  - Links resident code and all overlay blobs together in a 3-pass flow, exporting `ovl_*.bin` and `spaces` / `blobs` / `states` / `state_buffers` in `manifest.json`.

---

### 3.6 Register-Explicit FFI (Existing Assembly Interop)

Declaration syntax for safely calling existing assembly routines such as `bbb88`'s `hal_pc88.s` or `mdxnt`:

```aun
extern "asm" {
    fn hal_wait_vsync(prev: u8 in A) -> u16 in DE
        clobbers(BC, HL, F);

    fn gfx_fill_rect_alu(col: u8 in A, y: u8 in L, w: u8 in B, h: u8 in C)
        requires bank(VramAlu), di
        clobbers(AF, BC, DE, HL);
}
```

* Explicit `clobbers(...)` annotations preserve caller-side register allocation optimizations.
* `requires bank(...), di` can also be attached to FFI functions so calling preconditions of existing assembly are checked at compile time.

---

### 3.7 Dynamic Checks (Debug) and Panic Handler

| Check Category | What Is Detected | Release Behavior |
| :--- | :--- | :--- |
| `bounds` | Out-of-bounds array/slice/`Pool` indexing, invalid `Handle<T>` dereference | Eliminated (0 bytes) |
| `transition` | Disallowed state transition from a statically unknown state | Eliminated (0 bytes) |
| `overflow` | Integer and fixed-point overflow/underflow | Eliminated (0 bytes) |
| `bank` | Bank state mismatch at dynamic boundaries that cannot be statically resolved | Eliminated (0 bytes) |
| `assert` | User-written `assert!(cond)` failures | Eliminated after VRP (0 bytes) |
| `range` | Value-range annotation violations (`T in lo..=hi` on params, returns, assignments, `as!`) | Eliminated after VRP (0 bytes) |

* **Granular control**: In addition to CLI flags (`aun build --release` / `--checks=bounds,transition,assert,range`, plus `all` and `none`), checks can be configured per module or function with `#[checks(off)]` or `#[checks(overflow = off)]`.
* **Testing with release builds**: If your project does not run tests on a full debug build (for example, when debug checks exceed tight ROM/RAM or frame-cycle budgets), it is recommended to enable `--checks=assert,range` on top of `--release` (e.g. `aun build --release --checks=assert,range`) during testing so that release optimizations remain active while `assert!` and `T in a..=b` invariants are still verified at runtime.
* **Panic handler**:
  ```aun
  #[panic_handler]
  fn on_panic(code: PanicCode, site_id: u16) -> ! {
      // Default: write code/site_id to emulator monitor port and halt
      io_out(0xFE, code as u8);
      asm!("di; halt");
  }
  ```
  `site_id` is matched against the `.sym` manifest emitted at build time, allowing the emulator to report the exact source file and line number.

---

## 4. Workspace Layout

The compiler is organized as a multi-crate Rust workspace:

* **Frontend & Middle-End**:
  * `crates/aun-front` — Parallel lexer, parser, AST, strict-width type checker, second-class borrow checker, and static state machine verifier
  * `crates/aun-ir` — Target-independent MIR, unified SSA/optimization pipeline (`SCCP`, `GVN`, `LICM`, `OSR`, `VRP`, auto-clustering, inliner, `finite`, `specialize`), parallel/LIR helpers, and 2-level disk cache
  * `crates/aun-interp` — Host IR interpreter (`aun test`, state transition tracing, and translation validation)
* **ISA Backends (11 Targets — WPO-ABI, *Uchiguri* / Frame Layout, RegAlloc, Peephole & Target Assemblers)**:
  * 8-bit: `crates/aun-z80`, `crates/aun-mcs51`, `crates/aun-6502`, `crates/aun-spc700`
  * 16-bit: `crates/aun-65816`, `crates/aun-i8086`
  * 32/64-bit & WebAssembly: `crates/aun-m68k`, `crates/aun-arm`, `crates/aun-aarch64`, `crates/aun-pi32v2`, `crates/aun-wasm`
* **Linking & Tooling**:
  * `crates/aun-link` — Shared ELF32 (`ET_REL`/`ET_EXEC`) linker and target image converters (`.bin`, `.ihx`, `.nes`, `.pce`, `.sfc`, `.spc`, `.md`, `.x`, `.com`, `.uf2`, `.sym`)
  * `crates/aun-asm-core` — Shared parts of the built-in assemblers (lexing, expressions, segments)
  * `crates/aun-lsp` — Language Server Protocol implementation (`aun lsp`)
  * `crates/aun-cli` — CLI driver (`aun build`, `aun test`, `aun inspect`, `aun cache`, `aun guide`, `aun explain`)

For detailed implementation notes on each layer, see [Compiler Internals](internals.md).
