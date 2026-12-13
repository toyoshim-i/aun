---
id: pi32v2-backend
title: JieLi pi32v2 (pi32v2) Linkable Module Backend Design
summary: 32-bit JieLi pi32v2 (AC791N / M-VAVE FM-1) linkable module codegen, r15-pinned Uchiguri state frames (StaticBss and --context modes), .ram_text placement via #[space(SramCode, recursive)] / #[hot], AC79 mul64 erratum mitigation, C99/C11 header generation, and built-in pi32v2 VM.
category: guide
---
# Aun JieLi `pi32v2` Linkable Module Backend (`aun-pi32v2`)

`aun-pi32v2` targets **JieLi `pi32v2`** 32-bit RISC/DSP microcontrollers (`target <name> : pi32v2` or `pi32v2(r3)`, e.g. **M-VAVE FM-1** / AC791N / WL82) to build zero-heap, stack-bounded linkable native modules (`.s` + `.h`) that assemble with the JieLi `clang -target pi32v2 -mcpu=r3` toolchain and link directly into `fm1-base` / `felucca-bsp` firmware via `fm1.toml`'s `asm = [...]`.

## 1. Architecture, ABI, and State Frames

- **Target Syntax**: `target <name> : pi32v2` or `target <name> : pi32v2(r3)`.
- **Little-Endian & 32-Bit Addresses**: `DataLayout { pointer_bytes: 4, slice_bytes: 8 }`.
- **JieLi `pi32v2` Calling Convention** (verified against JieLi `clang -target pi32v2 -mcpu=r3`):
  - `r0`–`r3`: first 4 integer/pointer arguments and caller-saved scratch; `r0` holds the return value. Arguments 5+ are passed on the stack at `[sp + saved_bytes + (i - 4) * 4]`.
  - `r4`–`r15`: callee-saved GPRs, saved/restored in a single instruction via `[--sp] = {rets, rN-r4}` / `{pc, rN-r4} = [sp++]` (leaf functions return with `rts`).
  - Hardware `sp` is a dedicated SFR (not aliased to `r15`).
- **Uchiguri Static State Frames via `r15`**:
  - `r15` is pinned to the *Uchiguri* static state-frame base.
  - **Default (`StaticBss`)**: Places `__aun_ram` in `.data`/`.bss`. Exported `pub fn` wrappers save callee-saved registers (including `r15`), load `__aun_ram` into `r15` via `r15 = __aun_ram`, and keep the exact C signature.
  - **Multi-Instance / Dual-Core (`--context`)**: Emits no static `__aun_ram`. Each exported `pub fn` accepts `void *ctx` in `r0` (`r15 = r0`) and shifts user arguments to `r1..r3` (and stack). Emits `void aun_state_init(void *ctx)` to zero-fill and copy non-zero initializers from `.rodata`.
- **Memory Offset Ranges**:
  - Immediate indexed offsets on `pi32v2` are 8-bit unsigned scaled immediates: word `[rB+imm]` (`0..=1020`, 4-byte aligned), halfword `h[rB+imm]` (`0..=510`, 2-byte aligned), byte `b[rB+imm]` (`0..=255`). Out-of-range or unaligned offsets materialize the address in a scratch register first.

## 2. `.ram_text` Placement (`SramCode` + `recursive`)

Following `aun-arm` (Pico 2 / RP2350), when a target declares an `sram_code` space (e.g. `space SramCode : sram_code @ ...`):

- Functions annotated with `#[space(SramCode)]`, `#[space(SramCode, recursive)]` (transitively propagating across the call graph, stopping at `#[cold]` or explicit `#[space(XipFlash)]`), or `#[hot]` are emitted into `.section .ram_text,"ax",@progbits`.
- All other functions are emitted into `.text` (XIP Flash).
- This aligns with `fm1-base`'s `ram_code` verifier, which checks that `.ram_text` functions do not call out to XIP Flash during audio interrupts.

## 3. AC79 Silicon Erratum Mitigations (`mul64` and `ifs`)

### `mul64` load spacing (#529)

On FM-1 hardware, loads near 32×32→64-bit multiplies can cause intermittent
register corruption. Fixed-point multiplies can remain inline. After parallel
packing, the backend checks the assembly listing, including inline assembly
and all register pairs. It moves a plain load ahead of up to two independent
ALU instructions, then pads any remaining gap so neither of the two packets
before a wide multiply or multiply-accumulate contains a byte, halfword,
word or doubleword load. A predicated packet may be skipped, so the check
also considers the path around it. If a load, product overwrite or predicate
boundary would occur before a completed product read, a self-move reads
the low word first. A parallel load and read do not count as a prior read.
A trailing nop alone does not
provide that dependency. A packet combining a load and a wide multiply is
rejected. This is a static spacing check on the emitted listing. The exact
silicon failure conditions and effectiveness on hardware remain unverified.

### Predicated `ifs` select (`floor_div_i32`, #528)

On M-VAVE FM-1 hardware, a predicated `ifs (rX >= rY) { rD = rS }` select
emitted for inlined signed floor-division (`if r < 0 { q -% 1 } else { q }` in
`core__update_voice_control`) deterministically failed to execute its `ifs`
body for every non-negative remainder, leaving `rD = q - 1`. The exact same
instruction sequence runs correctly both in the built-in `pi32v2` VM (including
the original TSC-16 assembly) and in a standalone `asm!` function on hardware,
indicating a context-dependent hardware/placement issue rather than a standalone
encoding error.

Because the silicon trigger is not yet confirmed, `aun-ir`
(`fold_sign_decrements` in `crates/aun-ir/src/schedule.rs`) currently avoids
emitting predicated `ifs` for signed conditional decrements (`r < 0 ? q -% 1 : q`
and reversed/shared-value forms) by lowering them to a branchless sign-mask add
(`q +% (r >> 31)`). Other predicated `ifs` selects are still emitted; if a
general hardware rule for `ifs` placement or neighbours is later identified on
hardware, it should be enforced in `aun-pi32v2` alongside `mul64` spacing.

## 4. Building & Linking with `fm1-base`

```bash
# Default static .bss mode -> emits target/aun/<name>.{s,h}
aun build --release examples/fm1_pi32v2_lib.aun

# Assemble directly with JieLi clang
clang -target pi32v2 -mcpu=r3 -integrated-as -c target/aun/fm1_pi32v2_lib.s -o fm1_pi32v2_lib.o
```

In an `fm1-base` project's `fm1.toml`, add `asm = ["fm1_pi32v2_lib.s"]` and `#include "fm1_pi32v2_lib.h"` from `app.c`.

## 5. Verification

- Built-in `pi32v2` assembly VM (`crates/aun-pi32v2/tests/support/pi32v2_vm.rs`) executes the emitted `.s` subset directly under `cargo test -p aun-pi32v2`, verifying `StaticBss` and `--context` modes, `r4`–`r15` callee-save preservation, `.ram_text` section placement, and fixed-point DSP kernels.
- When `JIELI_TOOLCHAIN` is set in the environment (pointing at the JieLi Linux toolchain root containing `pi32v2/bin/clang`), `cargo test -p aun-pi32v2` also verifies that all generated `.s` files assemble cleanly with `-target pi32v2 -mcpu=r3 -integrated-as`.
