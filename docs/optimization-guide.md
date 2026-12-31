---
id: optimization-guide
title: Speed/Size Optimization Goals & Optimizer-Friendly Aun
summary: Speed-first default, per-file size-priority workflow when code overflows, and writing patterns that let the Aun optimizer approach hand-written assembly.
category: guide
---
# Speed/Size Optimization Goals & Optimizer-Friendly Aun

This guide is for anyone (human or agent) who writes or maintains Aun code and needs to trade code size against speed. It explains:

1. The **optimization goal model** (speed-first by default, size-priority on request, chosen per file).
2. The **workflow when code no longer fits** (`E006`), including how to ask the user which files can be switched to size priority.
3. **Writing patterns** that help the optimizer, kept up to date as optimizer and language features land.

Every item has a **Status** label. `available` means the current compiler accepts it. `planned` means it is designed but **not yet accepted**: do not write it in source or pass it on the command line yet.

---

## 1. Optimization Goal Model

**Status:** `available`.

| Goal | Selected by | Behavior |
|---|---|---|
| `speed` (default) | nothing (default) | Runs every optimization, including speed-oriented passes that may trade code size for speed as they land. |
| `size` | `--opt=size` (whole build) or per file in `aun.toml` | Runs every optimization that is size-neutral or size-reducing, suppressing size-sacrificing transformations and favoring outlining and shared helpers. |

Selection syntax:

```sh
aun build --release --opt=size game.aun        # whole build in size priority
```

```toml
# aun.toml: speed is the default; list the files that use size priority
[opt]
goal = "speed"
size = ["src/title.aun", "src/options_menu.aun"]
```

```toml
# aun.toml: size is the default; list the files that use speed priority
[opt]
goal = "size"
speed = ["src/sound.aun", "src/physics.aun"]
```

Validation rules:
- `size` and `speed` are mutually exclusive, and the list must name the goal opposite to `goal`.
- Every path listed in `size` or `speed` must exist and be part of the build.
- `--opt=speed|size` on the command line forces one goal for the whole build and ignores per-file `[opt]` lists (with a warning).
- The goal is applied **per source file**. Each function inherits the goal of the file that defines it. If a function is inlined into a caller, the caller's goal applies to the inlined copy.
- Optimizations that never increase size (register allocation, addressing-mode selection, dead store elimination, struct-initialization lowering, etc.) run under both goals.
- ISRs and functions with `#[budget(...)]` keep their WCET checks under both goals. If switching a file to `size` breaks a budget, the build reports `E008`.

---

## 2. Workflow: Code Does Not Fit (`E006`)

Follow these steps **in order**.

1. **Structural fixes first.** Work through [Memory & Overlay Budget Optimization Playbook](memory-optimization.md) Steps 1–4 (`--memory-report`, dead code, LCA demotion, `#[swap_boundary]` splitting). These cost no speed.
2. **Collect size-priority candidates.** (`available`) Run `aun build --memory-report` (or `--memory-report=full` for every symbol per region). Its **Optimization-goal candidates** section lists, per source file, bytes under the current goal, estimated bytes under `size`, and speed-relevance indicators (`isr`, `budget`, `loop`, or `cold`), ordered from **least** to **most** speed-relevant.
3. **Ask the user. Do not choose yourself.** Show the candidate list and let the user pick which files switch to `size`, starting from files where speed does not matter (title screens, menus, initialization, error paths). An agent must **not** add files to `[opt] size` without the user's confirmation, because only the user knows which code is timing-critical.
4. **Apply and rebuild.** Add the chosen files to `[opt] size` and rebuild. If it still overflows, repeat from step 2 with the remaining files.
5. **Last resort.** Only if every acceptable file is already in `size` and the build still overflows, consider moving a measured hotspot to `extern "asm"` (Playbook Step 5).

> **Anti-pattern:** switching the whole build to `--opt=size` to silence an overflow. That gives up speed in timing-critical code (ISRs, sound drivers, per-frame physics) that the user wanted fast.

---

## 3. Writing Patterns That Help the Optimizer

These patterns let the optimizer produce code close to hand-written assembly. Target-specific details (registers, instructions) are deliberately left out: the backend maps these patterns to the best instructions on each target.

### 3.1 Patterns that work today (`available`)

- **Pass the context struct by reference (or as a `&self` / `&mut self` receiver method).**
  Writing `impl T { fn step(&mut self, ...) { self.helper(...); } }` or passing `&T` / `&mut T` in parameter position 0 or 1 makes the pointer eligible for promotion to the backend's base-pointer register (such as `IX` on Z80 or a callee-saved register on ARM), turning field accesses (`self.field`) directly into cheap displacement addressing (`[rSelf, #imm]`) without spilling derived field pointers, and pinning it across the call subtree. Forward `self` (the same reference) unchanged down the call tree; do not re-derive it (`&mut S_CH[i]` again) inside callees. Note that by-value `struct` parameters (including `#[bits]` structs) are fully supported via pointer-ABI + callee entry copy, but on hot paths or for larger structs prefer `&T` / `&mut T` to guarantee zero copy overhead. In very large functions with heavy register pressure, splitting hot helpers and keeping temporary live ranges short helps prevent `self` from spilling.
- **Align hot struct array element sizes to a power of 2 when indexing dynamically.**
  When indexing `static mut ITEMS: [Item; N]` by a runtime index, keeping `sizeof(Item)` a power of 2 (16 B, 32 B, 64 B, etc.) lets wide backends strength-reduce `&ITEMS[i]` to a single shifted-add (`add dst, base, idx, lsl #k`) instead of a multi-instruction multiply.
- **Access struct fields in declaration order when scanning a struct once.**
  On 8-bit targets like Z80, reading or writing consecutive fields in struct-layout order lets the backend walk a single `HL` pointer (`inc hl`) instead of allocating `IX` or reloading the base pointer.
- **Use the narrowest integer width that holds the value.** `u8` arithmetic is far cheaper than `u16`/`u32` on 8-bit targets. Avoid widening to `u16` just to compare or clamp when the operands' known ranges already fit in 8 bits.
- **Prefer `+|` / `-|` saturating operators and `as|` ranged clamps (`x as| u8 in lo..=hi`) over manual `if` clamps.** `+|` / `-|` saturate cleanly to type limits, and `as|` replaces hand-written `if` clamp chains with equal-or-smaller code (including skipping redundant store-backs on one-sided field clamps when the value is already in bounds).
- **Keep hot struct arrays compact** and put the most frequently accessed fields first. Pack boolean flags, small enums, and narrow ranged integers (`u8 in 0..=7`) into a **`#[bits]` struct** so multiple flags share a single byte and single-bit reads/writes lower directly to bit-test/set/reset instructions.
- **Access nearby fields or offsets of a secondary pointer in the same block or across consecutive branches**: base+displacement reassociation, secondary base-pointer promotion, and cross-block pointer walking turn them into direct displacement addressing or short pointer increments.
  - **Z80 size trade-off (`IY` vs local copy)**: promoting a second reference (`&T`) to `IY` saves RAM, but each `(iy + d)` byte read/write carries a 3-byte `FD`-prefixed encoding (6 B per 16-bit field). For a small struct read repeatedly in size-critical code, a local copy (`let d: T = TABLE[i];`) can still be smaller in ROM than repeated `IY` reads (and a third live pointer spills to RAM once both `IX` and `IY` are occupied). Measure with `--opt size` when choosing between a secondary reference and a local copy.
- **Write affine loop index expressions (`(t << 1) +% 1`, `base +% i +% k`) for IV strength reduction, and watch register pressure when indexing many arrays in one loop**:
  - Loop induction-variable (IV) strength reduction and adjacent-array pointer sharing match affine expressions (`i`, `i +% k`, `(t << s) +% c`) and fold them into a stepped base+displacement pointer (`[ptr, #off]`). Bit-manipulation idioms such as `(t << 1) | 1` are not recognized as affine and fall back to base+index addressing.
  - Caveat on high-pressure loops: when a single loop writes or reads many independent arrays at both `n0` and `n0 +% 1`, pointer CSE can materialize separate per-array derived pointers and spill them, breaking sibling-array base-offset sharing. Verify with disassembly/benchmarks when refactoring dense multi-array loops.
- **Initialize or reset structs with `S { field: val, .. }` (and declared field defaults `field: T = const`)** rather than manual field-by-field zeroing or raw `zero_bytes` loops: mostly-zero structs lower to a single bulk zero-fill (`ldir`) followed by stores only for non-zero fields, and `#[zero_on_enter]` state buffers apply non-zero field defaults the same way. For modifying a few fields of an existing value, use struct update syntax `S { field: val, ..base }`.
- **Guard narrow ranges with `T in a..=b`, `if x < N`, `& mask`, or `assert!(x < N)` before downstream math, and hoist early zero-trip returns**: SSA Value Range Propagation (VRP) and bool algebraic simplification automatically fold redundant comparisons, low-bit masks, remainders, and overflow/saturation checks in the guarded continuation, and narrow 16-bit operations to 8-bit when proven in range. Placing an early return such as `if w == 0u8 || h == 0u8 { return; }` before nested loops also eliminates inner zero-trip guards and duplicate zero-count loop paths. `T in a..=b` parameters are checked statically at the call site: callers must pass an argument proven to be in range, or convert explicitly with `as!` (checked conversion: traps in debug/`aun test`, zero-cost VRP assumption in release), `as|` (saturate), or `as%` (wrap). Prefer putting the range on the data source (struct field, table element type, or local) so callers prove containment for free. Like `as!`, `assert!` traps in debug/`aun test` and acts as a zero-cost VRP assumption in release builds. If you do not test with a debug build, running release tests with `--release --checks=assert,range` is recommended so those `assert!` and `as!` VRP assumptions are still verified at runtime while keeping release optimizations.
- **Declare exact `clobbers(...)` on both `extern "asm"` and inline `asm!`, and use typed reference parameters on `extern "asm"`**: interprocedural register allocation (IPRA) tracks preserved registers across calls, allowing hot loop locals to stay in registers across external calls with zero spill/reload cost. Similarly, an inline `asm!` without `clobbers(...)` conservatively assumes all GP registers are clobbered (forcing spills of live values around it), except templates containing only known register-preserving instructions (`nop`, `di`, `ei`, `halt`), which automatically derive empty clobbers. Always list the exact `clobbers(...)` for inline `asm!` blocks that touch only a subset of registers. Type pointer parameters on `extern "asm"` as `&T` (read-only) or `&mut T` (writable) rather than `u16` + `addr_of(...)` — codegen is identical, the boundary is type-checked, and `&T` tells the optimizer the routine does not mutate the struct.
- **Keep small hot helpers call-free (leaf functions) where practical**: call-free leaf functions with 2–3 parameters keep arguments in registers/stack (including `BC` promotion and in-place pointer RMW on Z80) with zero Uchiguri RAM spill overhead.
- **Use `#[naked]` state methods on `#[dispatch(patchable)]` machines for direct inline-`asm!` dispatch**: when a hot per-state handler is implemented directly in assembly (`asm!`), marking the state method `#[naked]` lets SMC dispatch jump straight into the assembly with zero prologue or wrapper overhead. Regular Aun-implemented `#[dispatch(patchable)]` singleton methods already omit `self` and pass arguments in registers automatically.
- **Pass compile-time constants to reusable helpers (`speed` mode) or use `#[specialize(param, ...)]`**: automatic call-context specialization clones and simplifies functions in `speed` mode when constant arguments fold `*`/`/`/`%` or shrink the body by ≥25%. When you want deterministic specialization for fixed channel indices, strides, shift counts, or array sizes (even under `size` mode or `#[inline(never)]`), annotate the callee with `#[specialize(ch)]` or `#[specialize(ch, stride)]`. Each distinct constant combination generates a specialized clone (capped at 8 clones per callee / 32 total) with the constant parameter dropped — trading ROM size for zero-overhead constant folding, shift/stride elimination, and tighter register allocation.
- **Write pure finite-domain helpers directly (`speed` mode)**: small pure `bool`/`u8` → scalar functions are automatically tabulated into ROM lookup tables in `speed` mode when profitable (compact ≤32-entry domains, or larger domains containing loops or `*`/`/`/`%`), while `size` mode preserves the code.
- **Use `#[hot]` and `likely(cond)` / `unlikely(cond)` for deterministic hot-path layout**: mark speed-critical non-loop entry functions with `#[hot]` (mutually exclusive with `#[cold]`) to prioritize inlining of their callees under `speed` mode. Wrap rare error/fallback conditions in `unlikely(cond)` or common fast-path conditions in `likely(cond)` inside `if`/`while` to keep the hot arm as a zero-jump fallthrough and sink the cold arm to the function tail (identity on `bool` at runtime, zero semantic change).
- **Understand `speed` vs `size` inlining and branch threading**:
  - `speed` mode enables size-trading optimizations: hot-loop inlining of small helpers, call-context specialization, automatic LUT tabulation, and correlated branch jump-threading.
  - `size` mode suppresses those size-trading passes while still allowing inlining that is intended to be size-neutral or size-reducing (single-caller private functions, tiny leaves, and small 2–3 site private leaves where call overhead outweighs the body).
- **Understand code-sharing scope in overlay programs**:
  - **Runtime helpers (`__aun_*`)** live in `Resident` and are shared across every overlay blob.
  - **The MIR/LIR outliner (`__aun_out_N`)** operates **per blob** (`Resident` alone, or one overlay blob alone) so no overlay ever depends on another sibling overlay. An idiom repeated multiple times inside the same blob can be outlined, whereas an inline expansion that appears once per overlay is paid in each blob independently unless factored into a shared `Resident` or parent `#[swap_boundary]` helper.
- **Group fields by phase into compact power-of-2 structs and keep per-phase working sets small**: group fields accessed together in the same pass into compact power-of-2 structs (e.g. 16 B / 32 B) passed via `&mut self` so the base pointer stays pinned across loads/stores. Avoid bundling unrelated phases into one register-heavy inner loop, which inflates live ranges and introduces spills.
- **Use portable DSP arithmetic idioms (`as|`, `fixed<i32, 16>`, reciprocal multiply)**:
  - Prefer `x as| i16` / `x as| i32` (and `v as| F in lo..=hi` on fixed-point types) over manual `if` clamps so backends lower directly to hardware saturation instructions (such as `ssat` on ARM) or compact branch-minimal clamps.
  - For Q16 × 16-bit multiplies, use `fixed<i32, 16>` or VRP-ranged operands (`let g: i32 in 0..=65536 = ...; ((x as i32) *% g) >> 16`) so the optimizer proves non-wrapping semantics and fuses into single-cycle DSP multiply/MAC (`smulwb` / `smlawb` on ARM).
  - Avoid runtime division in hot loops: multiply by a precomputed reciprocal in 32-bit fixed point (`x *% recip` on `fixed<u32, F>` / `fixed<i32, F>`). The 64-bit intermediate product lowers directly to a hardware widening multiply (`umull` / `smull`) on 32-bit targets.
- **Hoist a non-wrapping contiguous fast path for fixed-block ring buffers**: for delay lines or ring buffers (`buf[(pos + i) % LEN]` over `0..N`), check `if pos + N <= LEN` once outside the inner loop and run a wrap-free indexed loop on the common path so the inner loop lowers to a linear post-increment pointer walk without per-element modulo/mask/branch overhead.
- **Iterate sparse active sets with a bitmask**: when scanning a fixed-size pool of voices/channels/entities where only a subset is active, maintain a `u16`/`u32` bitmask and iterate set bits (`while mask != 0 { let i = ctz(mask); mask &= mask - 1; ... }`) instead of branching on `if active[i]` across every slot `0..N`.
- **Hoist block-level identity/zero fast paths and prefer typed burst helpers**: check common block-level fast paths (`gain == UNITY`, `send == 0`, `active_mask == 0`) once outside inner loops to skip entire multiply/mix passes. When hot internal paths update multiple fields of an object together, call a typed helper (`update_voice(&mut v, ...)`) rather than dispatching through a generic byte-register switch per field.
- **Choose a loop efficiency target**. On targets with automatic unrolling, `speed` and `#[hot]` target 95% useful work for eligible constant-trip loops. `size` defaults to 0%. Use `#[unroll(0%)]` to keep a loop compact inside a hot function, or `#[unroll(95%)]` to opt in locally in a size build. The percentage describes useful work after amortizing loop control, not the fraction of iterations to duplicate. The compiler selects an exact divisor within expansion limits. Runtime-count loops support at most two iterations per step.
- **Weigh `#[unroll(P%)]` against register pressure**. Unrolling helps short, low-register-pressure inner loops by amortizing branch overhead and exposing ILP, but unrolling register-heavy inner loops can exceed available registers and introduce spills. Always verify with measurements or disassembly before keeping `#[unroll(P%)]`.

### 3.2 Z80 byte copies (plain RAM and volatile VRAM)

Prefer typed `[u8; N]` arrays (plain `static mut` or fixed-address `volatile static mut`) and safe indexed element copies for forward transfers (for example, RAM row shifts or PC-88 ALU VRAM copies). In Z80 release builds, the compiler hoists invariant base offsets and selects block-copy instructions automatically:

- **Plain RAM byte copies (`BUF[d +% i] = BUF[s +% i]`)**: under `size` mode (or unbounded counts), lowers to `ldir` without using `IX`/`IY`. Under `speed` mode with a small constant count or a ranged width such as `w: u8 in 1..=8`, lowers to an unrolled `ldi` sequence or a preheader-hoisted computed-entry `ldi` run (`jp (iy)` into `N × ldi`), avoiding `ldir` per-byte loop overhead.
- **Volatile VRAM / MMIO byte copies**: selects `ldir` behind the existing zero-trip guard (elided when a dominating early return such as `if w == 0u8 { return; }` proves `w != 0`):

```aun
#[space(VramAlu)]
volatile static mut GVRAM: [u8; 16000] @ 0xC000;

with bank(VramAlu) {
    for i in 0u8..w {
        GVRAM[d +% (i as u16)] = GVRAM[s +% (i as u16)];
    }
}
```

The same `ldir` selection also applies when copying between two different `[u8; N]` statics, and the index offset hoisting applies to non-volatile fixed-address array statics (such as direct VRAM plane writes) so inner loops walk a single pointer register instead of recomputing `base + d + i` each byte.

For raw 16-bit addresses that do not correspond to a typed static, both the
indexed and cursor `unsafe` `mem_*_volatile` forms also select `ldir`:

```aun
// Indexed form
for i in 0u8..w {
    unsafe {
        mem_write_u8_volatile(dst +% (i as u16), mem_read_u8_volatile(src +% (i as u16)));
    }
}

// Cursor form
let mut sp: u16 = src;
let mut dp: u16 = dst;
for _i in 0u16..n {
    unsafe {
        let px: u8 = mem_read_u8_volatile(sp);
        mem_write_u8_volatile(dp, px);
    }
    sp = sp +% 1u16;
    dp = dp +% 1u16;
}
```

Keep the loop body to a single volatile read followed by a write of the same
byte with unit stride, and do not read the final cursor values after the loop.
Overlapping ranges retain forward byte-by-byte behavior.

To require this instruction explicitly, use register operands and guard
the count. A zero count in `BC` would transfer 65536 bytes.

```aun
if n != 0u16 {
    unsafe {
        asm!("ldir", in("de") dst, in("hl") src, in("bc") n,
            clobbers(B, C, D, E, H, L, F));
    }
}
```

### 3.3 Carry sums and rotates

Write multi-byte sums, 9-bit shifts and rotates with the `u1`, concatenation and rotate syntax of the [language reference](language-reference.md#2-3-arithmetic-operators-and-overflow-semantics). The operation then reaches the backend whole. For a single step, write `let {carry: u1, mut sum: u8} = a + b;`. On Z80, branch on the carry immediately so the selector can reuse the flags from `add` or `sub`. Intervening flag changes may require another comparison.

```aun
let mut c: u1 = 0;
for i in 0u8..4 {
    {c, X[i]} = X[i] + Y[i] + c;   // one add-with-carry per step
}
{hi, lo} <<= 1;                    // 16-bit shift across two bytes
crc = crc <|< 1;                   // rotate
```

- **Use a plain wide type where one fits**: a `u16` or `u32` sum is better than a byte chain of the same width. Use a chain for wider numbers, or when the carry itself is needed.
- **Choose a step width that the target supports** (see the table). Such a step uses the CPU's add-with-carry instruction. The Z80 does so only for steps with a carry-in. Other widths, and steps with an unused carry-out, use additions and comparisons.
- **Rotate by a constant where possible**: a run-time count needs a loop on the Z80, 6502 family, SPC700 and MCS-51.
- **Choose a rotate width that the target supports**:

| Target | Native rotate | Native carry step |
|---|---|---|
| Z80 | `u8`, and `u16` by a constant | `u8` |
| 6502, 65816, SPC700, MCS-51, 8086, m68k | `u8`, `u16`, `u32` | `u8`, `u16`, `u32` |
| ARM, AArch64 | `u32` | `u32` |
| WASM | `u32` | none |
| pi32v2 | none | none |

On m68k, use `let mut c: u1 = flags as u1;` to take bit zero of a status byte.
When only a carry step consumes it, the compiler can seed X with `lsr.b #1`.
For a one-bit right rotation of a byte through carry, write `{c, value} >|>= 1u8;`.
This can use `roxr.b`. If you also need the outgoing bit, consume it after the
rotation so the compiler can capture X with `addx.b`. A general Boolean
comparison such as `flags != 0` tests all bits and has different semantics.

A rotate of another width gives the same result with two shifts and an OR. `(x << 3) | (x >> 5)` on an unsigned `x` is recognized as a rotate, so existing code needs no rewrite.

### 3.4 Shifting bits between bytes on Z80

Use a concatenated shift when bits should move from one byte to another.
For example, to append successive two-bit fields of a six-bit value to
three byte accumulators, start with the first field in bits 7 and 6.

```aun
let mut t: u8 = line[k] << 2u8;
{x, t} <<= 2;
{y, t} <<= 2;
{z, t} <<= 2;
```

Here `x`, `y` and `z` are mutable `u8` values. They receive original bits
5–4, 3–2 and 1–0 respectively. Each step also advances `t`. A rotate
would feed discarded bits back into the low end.

For constant shifts of one or two bits, the Z80 selector can use
`add a, a` and `rl r` per bit. This leaves HL available to walk the input.
Keep a `u16` if the next operation needs the whole word. When tuning a
loop, inspect the release assembly for repeated pair setup and RAM
loads or stores inside the loop. See [Z80 instruction selection](z80-backend.md#shifting-two-bytes-through-carry).

See also: [Compiler Internals](internals.md), [Z80 Backend](z80-backend.md), [E006: Code & Overlay Budget Overflow](rules/E006.md).
