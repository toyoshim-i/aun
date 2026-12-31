---
id: memory-optimization
title: Memory & Overlay Budget Optimization Playbook
summary: Structured workflow for resolving overlay, resident code, RAM, and stack overflows in idiomatic Aun before considering hand-written assembly.
category: guide
---
# Memory & Overlay Budget Optimization Playbook

When a build fails with `E006` (code/overlay budget overflow) or `E007` (RAM/stack overflow), follow this decision tree **in order**.

> **Anti-pattern: Do NOT jump to rewriting `.aun` into `.s` assembly first.**
> Most overflows on retro/embedded targets come from architectural placement (functions/data accidentally pinned in Resident or a parent FSM, unused/demo data, or unshared RAM buffers), not instruction-level code density. Inspecting `.asm` before checking structural placement wastes time and introduces brittle assembly.

## Step 1: Run `--memory-report` (Works Even When Over Budget)

Re-run `aun build` with `--memory-report`:

```sh
aun build --memory-report ...
```

Unlike manually grepping `.asm` or `.sym`, `--memory-report` uses compiler-internal call-graph and overlay ownership data to show:

- **Per-space budget breakdown**: how much of `MainRam` (or another `space`) is consumed by `Resident`, each ancestor `#[swap_boundary]`, and each leaf overlay.
- **Top symbols per region**: largest functions, `const` tables, and external `.s` modules (use `--memory-report=full` or `manifest.json` `resident_symbol_sizes` / `symbol_sizes` for every symbol).
- **Optimization-goal candidates**: per-source-file sizes and speed-relevance indicators (`isr`, `budget`, `loop`, `cold`) for choosing `[opt] size` exceptions with the user (see [Speed/Size Optimization Goals](optimization-guide.md)).
- **LCA promotion callers**: *why* a function or `const` landed in `Resident` or a parent overlay (for example, a single call from `Title` pulling a 1 KB gameplay helper out of `InGame` into `Resident`).
- **RAM & stack breakdown**: largest globals, state buffers, Uchiguri frame peaks, and static stack bounds (including any unresolved symbols or user-declared stack assumptions).
  - Linked external `.s` modules (`asm_sources` / `[overlay_asm]` / `--asm`) are analyzed automatically for stack depth alongside Aun's own generated code.
  - For out-of-image targets (such as fixed-address ROM/overlay binaries or custom startup files like `crt0.s`) and indirect dispatch sites (`jp (iy)` / `jp (hl)`), declare stack contracts via `#[stack(N)]` on `extern "asm"` or `[stack.externs]` / `[stack.indirect]` in `aun.toml`:
    ```toml
    [stack.externs]
    "0xC000" = 24
    "0xF200" = 8
    "<startup:crt0.s>" = 0

    [stack.switch]
    launch = "noreturn"

    [stack.indirect]
    _dispatch_fn = 16
    _table_call = ["_handler_a", "_handler_b"]
    ```
    For a typed callback, `#[stack(N)]` excludes the two-byte return address. The Z80 backend checks known target functions against this limit and reports E007 on overflow. The manifest lists checked targets under `stack_verified_targets`. Unknown bounds produce warnings. Calls through mutable memory or externally supplied pointers can still require an assumption, listed under `stack_assumptions`.

    After `ld sp, imm16`, each path must have known stack effects and end in a halt, a balanced loop, or a jump to a contracted external target. For external handoffs, declare the loader entry in `[stack.switch]` as shown above. The declaration promises that the external target never returns. A return or an unbounded path leaves the old stack bound unknown.

    The memory report and `manifest.json` list fresh stacks separately. Each `stack_roots` entry gives the function symbol, initial SP and peak bytes used below it. Reserve that space in the loader memory map.

On MCS-51, the report instead lists `Data`, `IData`, stack, and `XData` usage with free gaps, globals by space, the static frames of the main and per-priority ISR call trees, and function code sizes.

## Step 2: Remove Dead Code and Demo/Unused Data

- Check `warning[W001]` messages: in `--format bin`, Aun automatically eliminates unreferenced functions (including unreferenced `pub fn` not referenced by external `.s`) and unreferenced `const`/`static` globals, reporting the bytes reclaimed.
- Look for large `const` tables or debug/demo helpers in `--memory-report` that are still reachable only from a single demo/test branch and remove or gate them behind `#[cfg(test)]`.
- Use `pub(crate)` for helpers shared across Aun modules, and reserve `pub` (or `#[export]` / `#[export("...")]`) strictly for entry points called from `.s` files or separately built units. On explicit-export targets like `wasm32`, only `#[export]` items are exported externally while plain `pub` stays internal to the Aun module tree.

### Budget text by encoded byte length

Count the bytes the consumer reads. For example, `"日本語"` occupies
nine bytes in UTF-8 and six in Shift_JIS. An explicit `\0` adds one byte
in either encoding. These are payload sizes before placement and alignment.
The compiler converts literals on the host, so the target needs no conversion
table or scratch buffer.

- Size a fixed `[u8; N]` initializer for its encoded length. For shared UI
  code, prefer a slice and use its `.len()` so the same source works with
  both lengths.
- Check that truncation falls on a character boundary. A byte limit can
  split a multibyte character in either encoding.
- If the display and a file use different encodings, budget for both
  representations of non-ASCII labels. See [target defaults](target-and-memory.md#choosing-the-default-text-encoding).

## Step 3: Fix Resident & Parent FSM Bloat

Every byte in `Resident` (or a parent `#[swap_boundary]` such as `InGame`) shrinks the remaining window for **every** child overlay sharing that `space`.

- Unannotated internal helpers called only from incomparable sibling boundaries (`LCA(S) ∉ S`) are automatically cloned into their minimal covering boundaries so they do not bloat `Resident` or non-calling parents.
- Inspect the **LCA-promoted to Resident** section of `--memory-report` for remaining Resident items (`pub` / `#[export]` / ISR / `AddrFn` / asm-called functions, ROM `const` tables, or helpers also called directly from `Resident`).
- Prefer `pub(crate)` or private `fn` over `pub fn` for internal utilities so they are eligible for minimal-cover cloning instead of being pinned in `Resident`.
- Put state-specific private helpers, ROM `const` tables, and `extern "asm"` declarations in `state S { ... }` or `impl Machine::State { ... }` (rather than pinning them to a parent or `Resident`), and only place a helper in a parent `impl Machine::Parent { ... }` when you intentionally want ROM/disk deduplication across all children of `Parent`.
- Move scene-specific logic, `const` tables, and external `.s` modules (`[overlay_asm]`) out of Resident / parent states into deeper `#[swap_boundary]` leaf states so siblings reuse the same address window.
- For singleton scene FSMs, mark the machine `#[dispatch(patchable)]`: Aun places per-state handler tables inside each overlay blob and drops unused `*_vtbl_*` tables from Resident.

## Step 4: Share RAM via Uchiguri State-Scoped Buffers (`E007`)

- Move scene-only `static mut` arrays inside `state S { static mut BUF: ...; }` (optionally with `#[zero_on_enter]`) so mutually exclusive states overlap in RAM automatically.
- Place large buffers into secondary `space` or switchable `bank` windows where the target hardware allows.
- Keep hot struct arrays compact (`u8`/`i8` where range permits) and avoid unnecessary deep call chains to stay within stack budgets.

## Step 5: Only Then Consider Local Code-Size Tuning or `extern "asm"`

Only after Steps 1–4 are clean and a single measured leaf overlay or hot loop still exceeds its budget:

- Check for repeated large arithmetic or wide (`u32`) expressions that can stay `u16`/`u8`.
- Factor shared cold code into a common ancestor `#[swap_boundary]` helper.
- Move only the specific measured bottleneck into `extern "asm"` with an explicit `[overlay_asm]` owner state.

See [E006: Code & Overlay Budget Overflow](rules/E006.md), [E007: RAM & Stack Budget Overflow](rules/E007.md), and [Target Definitions and Uchiguri RAM](target-and-memory.md).
