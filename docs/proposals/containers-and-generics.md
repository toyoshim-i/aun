---
id: proposal-containers-and-generics
title: "[Design Spec / Implemented v0.9.9] Static Containers, Generics, and Abstraction Primitives"
summary: "Implemented design specification & phased plan for static containers, target-independent fn pointers, Level-1 reference returns, traitless AST generics, and compiler primitives."
category: guide
---
# Static Containers, Generics, and Abstraction Primitives (Design Proposal)

> [!NOTE]
> **Status: Steps 1–5 Complete as of v0.9.9.**
> Target-independent `fn(...) -> ...` pointers, Level-1 reference returns & active borrow tracking, core primitives (`const_assert!`, `if const`, `TARGET_PTR_BITS`/`TARGET_PTR_BYTES`, `sizeof`, `enum_count` including type-level const expressions, `enum_is_dense_zero`, `default`, `reset_value`, `unsafe exit_value`, struct `fn on_exit`, `ctz`/`clz`/`popcnt`, `hash_u32` for scalar and `[u8; M]` keys), `#[track_caller]`, field-level `#[align(N)]` with global alignment propagation, generalized `#[layout(soa, align(256))]` on `[Struct; N]` static arrays, traitless AST generics (`<T, const N: Int>`), scalar-state `#[iterable]`, LSP generic formatting, and 13 bundled on-demand static containers (`Vec`, `Ring`, `BitSet`, `EnumMap`, `EnumSet`, `LinearMap`, `SortedMap`, `BinaryHeap`, `IndexedHeap`, `HashMap`, `HashSet`, `FenwickTree`, `DisjointSet`) are implemented and verified.
>
> **Future Extensions (Deferred Beyond Steps 1–5)**: `BTreeMap<K, V, N>`, `HierarchicalBitSet<N>`, `u16`-indexed large-capacity (`N > 255`) container variants, and `bounds_assert!`. See [Language Reference](../language-reference.md) for current normative syntax.

---

## 1. Motivation & Design Constraints

Aun is designed around strict static guarantees across 11 targets spanning 8-bit (`z80`, `mcs51`, `mos6502`, `spc700`), 16-bit (`wdc65816`, `i8086`), and 32/64-bit / WebAssembly (`m68k`, `arm`, `aarch64`, `pi32v2`, `wasm32`):

1. **No Heap / Static Memory Layout (*Uchiguri*)**: Every container has a compile-time constant capacity `N`. Containers declared inside a `state` automatically participate in *Uchiguri* RAM overlay across mutually exclusive states.
2. **Second-Class References (AD-3, Zero Lifetime Annotations)**: `&T`, `&mut T`, `&[T]`, `&mut [T]`, and `Cursor`/`CursorMut` cannot be stored in structs or statics, and currently cannot be returned from functions.
3. **No Traits or Dynamic Dispatch (`dyn Trait`)**: Containers requiring ordering or hashing must work without user-defined traits (by restricting keys to comparable/hashable scalar types or fixed `[u8; M]` byte arrays).
4. **11-Backend Maintainability**: New container and abstraction features should lower cleanly inside `aun-front` (and target-independent MIR) without adding per-container IR instructions or modifying all 11 ISA backends.
5. **Single-File Ergonomics**: `aun build foo.aun` should continue to work out of the box without external standard-library installation steps.

---

## 2. Static Container Landscape

### 2.1 Existing Built-ins (Kept Built-in by Design)

The existing built-in containers rely on deep compiler analyses that would be lost if rewritten as ordinary generic `.aun` structs. They remain compiler built-ins:

| Container | Role | Compiler Privileges Retained |
| :--- | :--- | :--- |
| `[T; N]` | Fixed-size array | Core primitive |
| `Pool<T, N>` + `Handle<T>` | Dynamic spawn/free entity pool | 1-byte `Handle<T>`, external Debug UAF side-table with 0-byte Release layout (AD-12), `#[layout(soa, align(256))]`, recursive `machine` `on_exit` on `free`, `for` iteration |
| `Queue<T, N>` | ISR ↔ main SPSC ring buffer | SPSC producer/consumer checks (see §5.1 for an existing gap), IR-level lock-free ordering guarantees |
| `Cursor` / `CursorMut` | Sequential byte-stream cursor | Holds second-class slice reference (impossible under Level-1 rules), Release dead-length elimination & direct pointer stepping |

### 2.2 Proposed Linear & Bit Containers (Implemented in `.aun`)

| Container | Complexity | Typical Use Cases | Design Notes |
| :--- | :--- | :--- | :--- |
| `Vec<T, N>` (also covers `Stack<T, N>`) | Push/pop/index $O(1)$ | Draw command lists, collision candidates, particles, MIDI note stacks | `[T; N]` + `len: u8 in 0..=N` (feeds VRP) for `N <= 255` (see capacity-width note below). See §3.1.1 for removal and exit semantics |
| `Ring<T, N>` | Push/index-ago $O(1)$ | DSP delay lines, moving averages, input history, motion trails | Single-context ring supporting `push_overwrite` and relative access `ring.get(ago)`. Power-of-two `N` uses `& (N - 1)` via `if const` |
| `BitSet<N>` | Set/test/toggle $O(1)$ | Flag sets, visited maps, active channel masks, key bitmasks | `ceil(N / 8)` bytes. Uses `ctz` intrinsic + `#[iterable]` for fast `iter_ones` |
| `EnumMap<E, V>` / `EnumSet<E>` | Access $O(1)$ | Zero-overhead enum-indexed tables & flag sets | Initially restricted to dense, zero-based discriminants. Backed by `[V; enum_count::<E>()]` / `BitSet<enum_count::<E>()>` |
| `LinearMap<K, V, N>` | Lookup/update $O(N)$ | Small (`N <= 16`) sparse key-value maps | Scalar key `K`; internal SoA layout (`keys: [K; N]`, `vals: [V; N]`) |

### 2.3 Proposed Complexity-Reducing Containers ($O(1)$ / $O(\log N)$, Array-Backed)

All structures below are **heap-free and pointer-free** (implemented purely over fixed arrays and `u8`/`u16` indices), making them suitable for 32/64-bit / Wasm workloads as well as algorithmic bottlenecks on 8/16-bit targets:

| Container | Complexity | Static Representation | Typical Use Cases |
| :--- | :--- | :--- | :--- |
| `HashMap<K, V, N>` / `HashSet<K, N>` | Lookup/insert/remove expected $O(1)$, worst-case $O(N)$ for fixed-size keys | Power-of-two open addressing with **Robin Hood hashing + backward-shift deletion** (no tombstones). Scalar / `[u8; M]` keys with built-in hash | ID-to-state tables, caches, routing tables |
| `BinaryHeap<K, V, N>` | Push/pop-min $O(\log N)$, peek $O(1)$ | Implicit binary tree in `[K; N]` + `[V; N]` (0 pointer overhead) | Event/timer schedulers, A* search, synth voice priority |
| `IndexedHeap<K, N>` | Push/pop/update-key/remove $O(\log N)$ | Binary heap + inverse index table `pos: [u8; N]` (reserve 255 for absent entries, $N \le 255$) | Dijkstra / A* `decrease_key`, cancellable/reschedulable timers |
| `SortedMap<K, V, N>` | Lookup $O(\log N)$, range scan $O(\log N + k)$, insert $O(N)$ | Sorted array + length + binary search | Low-churn lookup tables, interval queries |
| `BTreeMap<K, V, N>` | Lookup/insert/remove $O(\log N)$, range scan $O(\log N + k)$ | Fixed node array linked by `u8`/`u16` indices | Dynamic ordered maps and range scans |
| `HierarchicalBitSet<N>` | Next-set / first-free $O(1)$ for fixed depth | 2–3 level summary bitmasks over `BitSet` (classic RTOS $O(1)$ scheduler layout) | Fast free-slot search in large pools (`N = 256..4096`), priority queues |
| `FenwickTree<T, N>` | Point update / prefix sum $O(\log N)$ | Single array `[T; N]` | Weighted random sampling, real-time prefix statistics |
| `DisjointSet<N>` (Union-Find) | Union/find amortized $O(\alpha(N))$ with path compression and union by rank | `parent` + `rank` arrays (lightweight even on 8-bit) | Puzzle chain detection, connected components, maze generation |

Here $k$ counts returned entries. WCET analysis must account for worst-case work, including a full probe cluster during insertion or deletion. Bound probing even when the table is full. Enforce representation limits with `const_assert!` at instantiation. For enum indexing, reject sparse or nonzero-based enums and apply the usual bounds checks to the converted index, since unchecked enum casts exist.

**Capacity widths (`u8` vs. `u16`)**: 1-byte indices (`N <= 255`) remain the default fast path for 8-bit targets. For containers that may need `N > 255` on 32/64-bit or WebAssembly targets (e.g., `Vec`, `Ring` DSP delay lines, `HashMap`, `BTreeMap`, `HierarchicalBitSet`), decide before Step 4 whether to accept `const N: u16` with `if const`-selected 8-bit/16-bit index storage or keep `N <= 255` and provide separate large-capacity variants.

### 2.4 Explicitly Out of Scope
- Pointer-linked `LinkedList` and heap-allocated trees: incompatible with AD-3 and static memory. Build intrusive lists/trees using `Pool<Node, N>` + 1-byte `Handle<Node>`.

---

## 3. Architecture: Bundled `.aun` Implementations + Small Compiler Primitives

Implementing complex containers (such as Robin Hood `HashMap`, `IndexedHeap`, or `BTreeMap`) by hand-constructing MIR in Rust is error-prone and hard to test. Instead, the proposed model splits responsibility cleanly:

- **Container logic lives in `.aun`** (unit-tested with `aun test`), embedded in the compiler binary via `include_str!` and loaded on demand when referenced so single-file builds remain self-contained.
- **The compiler provides a small set of orthogonal primitives and attributes** that give `.aun`-written containers the same safety, ergonomics, and performance as built-ins—and allow user code to build custom containers with the exact same tools.
- **No privileged "stdlib-only" mode**: Every primitive below is designed to be safe for general use (with only `exit_value` marked `unsafe`), keeping compiler rules uniform and simple.
- **Role relative to composition and callbacks**: Shared data/behavior without type parameterization continues to use plain `struct` composition (zero monomorphization ROM growth), and runtime callback substitution uses target-independent `fn(...) -> ...` (§4.1); generics and the primitives below specifically cover static containers and zero-cost static duck typing.

### 3.1 Proposed Compiler Primitives & Metadata

| Primitive / Attribute | Purpose |
| :--- | :--- |
| **`const_assert!(cond, "msg")`** | Compile-time invariant check during monomorphization (e.g., power-of-two capacity) with clear domain-specific error messages. |
| **Scalar-state `#[iterable]`** | Enables `for x in c` without Level-2 reference-holding iterators. A container declares a scalar cursor state (e.g., `u8`) and `__iter_init` / `__iter_has` / `__iter_get` / `__iter_get_mut` / `__iter_next`; the frontend lowers `for` directly into a zero-allocation `while` loop that obeys AD-3, `break`, `continue`, and `#[max_iters(N)]`. |
| **`reset_value(&mut x)` / `unsafe exit_value(&mut x)` + struct `fn on_exit(&mut self)`** | `reset_value` runs recursive `machine` `on_exit` hooks and overwrites `x` with its default value (always safe). `unsafe exit_value` runs only `on_exit` (no-op when `T` has no applicable hooks), avoiding unnecessary zero-fills when discarding entries. Allowing a struct to define a custom `fn on_exit(&mut self)` lets containers exit only live slots (`0..self.len`) when an enclosing `state` or `Pool` slot exits—preventing both double `on_exit` and wasted zeroing. |
| **Bit & type intrinsics** | `ctz(x)`, `clz(x)`, `popcnt(x)` (use native instructions where available and benchmark fallback sequences per target), plus `default::<T>()`, `sizeof::<T>()`, and `enum_count::<E>()`. |
| **`#[track_caller]`** | Reports `assert!` failures and instantiation diagnostics at the call site rather than inside container internals. |
| **On-demand bundled stdlib (`include_str!`)** | Loads and monomorphizes only referenced standard containers, preserving zero-setup single-file builds. |

#### 3.1.1 Proposed container exit rules

Follow the [existing state and pool exit rules](../language-reference.md) and ordinary value-copy semantics. No general move or scope-based destruction mechanism is required.

- A custom struct `on_exit` replaces automatic field traversal for that struct. It must recursively exit each live child exactly once, including any live fields outside the backing array. Without a custom hook, retain declaration order and array index order.
- `push`, swaps and internal relocation copy values without running hooks. After relocation, exclude stale source slots from traversal.
- Extraction (`pop_into` or removal returning a value) copies the value out and retires the slot without exiting the extracted value. Ordinary output assignment does not implicitly exit a previous value.
- Discard (`clear`, removal without extraction, or overwrite of a live ring slot) exits each discarded value once before reuse. After `unsafe exit_value`, the caller must exclude that slot from reads and further exits until reinitialized.

### 3.2 Achieving Hand-Written Assembly Quality

Use existing MIR passes (VRP, OSR, GVN, LICM, inlining) as the baseline for code-quality measurements. To match hand-written assembly on 8-bit targets as well, two additional features are proposed:

1. **`if const (cond) { ... } else { ... }` + target constants (`TARGET_PTR_BITS`, etc.)**
   - Type-checks only the taken branch (like C++ `if constexpr` / Zig `comptime if`).
   - Enables choosing power-of-two bitmasking vs. compare-wrap in `Ring`, 8/16-bit hash vs. 32-bit Fibonacci hashing in `HashMap`, and scalar vs. bulk copy paths based on `sizeof::<T>()` within a single `.aun` implementation.
2. **Field-level `#[align(256)]` and generalized SoA (`#[layout(soa, align(256))]`)**
   - Extends the 256-byte-aligned zero-multiply indexing pattern (e.g., Z80 `LD H, hi(BASE); LD L, A` in 18 T-states) from `Pool` to array fields inside structs/containers when statically addressable.

*(Implementation idioms that require no language changes: use `pop_into(&mut out) -> bool` instead of returning large `T` by value to avoid `sret` copies, and cache `let len = self.len;` in hot loops so SSA keeps it in a register.)*

---

## 4. Proposed Language Specification

### 4.1 Target-Independent Function Pointers (`fn(...) -> ...`) — Implemented (Step 1)

Previously, function pointers required explicit register bindings via `extern "asm" fn(...)` (e.g., `extern "asm" fn(id: u8 in A) clobbers(...)`), which tied pure Aun callbacks to a single ISA.

- **Syntax**:
  ```aun
  type ByteSink = fn(u8);
  type Comparator = fn(u8, u8) -> bool;
  ```
- **Semantics**:
  - Uses the target's standard register-passing indirect ABI automatically (e.g., Z80 `A`/`HL`, `E`/`DE`; ARM `r0`/`r1`; Wasm `call_indirect`) with default clobbers.
  - Supports existing `#[stack(N)]`, `#[wcet(...)]`, and `requires bank(...), di` contracts.
  - Address-taken Aun functions are compiled with the target's standard indirect ABI instead of a custom WPO-ABI.
  - ***Uchiguri* soundness**: Reuse the [existing candidate analysis](../../crates/aun-ir/src/call_graph.rs#L543) for matching address-taken functions. Preserve its conservative fallback for unknown signatures. Propagate indirect edges through ISR reachability and SPSC checks (§5.1).
  - `extern "asm" fn(...)` remains available for explicit-register assembly FFI.

### 4.2 Level-1 Reference Returns (Minimal AD-3 Extension) — Implemented (Step 2)

Extending references is divided into three clear levels; this proposal intentionally stops at **Level 1**:

- **Level 0 (Current)**: References allowed only in parameters and locals.
- **Level 1 (Proposed)**:
  - **Allowed signatures**: An internal function or method taking `&self` / `&mut self`, or taking **exactly one** reference parameter (`&T`, `&mut T`, `&[T]`, `&mut [T]`), may return `&R`, `&mut R`, `&[R]`, or `&mut [R]`.
  - **Mutability preservation**: Returning `&mut R` / `&mut [R]` from an immutable `&self` / `&T` is a compile-time error.
  - **Zero lifetime annotations**: The returned reference is implicitly tied to the sole input reference. Functions with 0 or 2+ reference inputs cannot return references (`&const [T]` remains unrestricted as static ROM data).
  - **Callee verification**: Every returned reference path must root at the sole input reference (returning a reference to a local or `static mut` is rejected).
  - **Caller verification**: Local reference bindings (`let r = v.get_mut(i);`) track their originating `BorrowPlace` (`v`) through aliases and reborrows until the last use on every reachable path (including loop back edges), rejecting conflicting mutations or overlapping borrows while `r` is live.
  - **ABI restriction**: Disallowed on C-ABI `pub fn` exports, `extern "asm"`, and `#[naked]`.
- **Level 2 (Explicitly Rejected)**: Storing `&T` / `&mut T` in struct fields (such as `struct Iter<'a, T>`). This would require lifetime annotations and variance checking, undermining AD-3. Scalar-state `#[iterable]` removes the primary need for Level 2.

### 4.3 Traitless Generics via AST Monomorphization — Implemented (Step 3b)

- **Supported items**: `struct`, `impl`, `fn`, and `type` aliases with type parameters `T` and constant parameters `const N: IntType` (`u8`, `u16`, `u32`, `i8`, `i16`, `i32`, `bool`).
- **Syntax**:
  ```aun
  struct Vec<T, const N: u8> {
      buf: [T; N],
      len: u8 in 0..=N,
  }

  impl<T, const N: u8> Vec<T, N> {
      pub(crate) fn get_mut(&mut self, i: u8) -> &mut T {
          assert!(i < self.len);
          &mut self.buf[i]
      }
      pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
          &mut self.buf[0..self.len]
      }
  }
  ```
The example follows [AD-6](../design-spec.md). The logical bound `i < self.len` uses the `assert` check and the physical array bound uses `bounds`. Default Release builds omit both traps. Violating the assertion is undefined behavior even when the index fits in the backing array. Note that `assert!` ties logical-length checks to `--checks=assert` rather than `--checks=bounds`; if containers should participate in `--checks=bounds` alongside `[T; N]` and `Pool`, introduce a category-tagged check intrinsic (e.g., `bounds_assert!`) before Step 4.

- **Instantiation & Type Inference**:
  - Type positions: `Vec<u8, 16>`, `Vec<u8 in 0..=15, 8>`.
  - Call positions: Arguments infer `T` and `const N` via unification (`clamp(x, lo, hi)`, `write_hex(&mut w, val)`). When inference is ambiguous, explicit turbofish `::<...>` is used (`Vec::<u8, 16>::new()`, `default::<T>()`).
- **Static Duck Typing**:
  - No trait bounds. Monomorphization substitutes `TypeExpr` and `const` arguments at the **AST level** before running the existing `Checker`.
  - Methods (`.write_u8()`), operators (`<`, `+`, `==`), range annotations (`u8 in 0..=15`), `#[bits]`, and `machine` `on_exit` hooks all work naturally after substitution.
  - Diagnostics attach an instantiation stack (`note: while instantiating ... at file:line`) to keep duck-typing errors readable.
- **Determinism & Recursion Limits**:
  - Canonical, deterministic mangled names and source-order emission preserve `--jobs 1` vs. `--jobs N` bit-for-bit determinism and L2 disk cache hit rates.
  - Recursive instantiation depth is capped (e.g., 32) to reject infinite types/functions.
- **Disallowed on Generic Definitions**: C ABI `pub fn` exports, `#[export_name]`, `#[export_asm_layout]`, `#[naked]`, `#[interrupt]`, `#[isr_entry]`, `extern "asm"`, and generic `static`/`const` items.

### 4.4 Runtime Overhead Evaluation

- **Speed & RAM**: Aim for no extra runtime cost from specialization relative to equivalent concrete Aun code. [Scalar IR classification](../../crates/aun-ir/src/lib.rs#L306-L320) alone does not guarantee register returns or inlining. Verify slice return conventions, spills and copies per target. Measure parity with hand-written assembly separately.
- **Code Size (8-bit Consideration)**: Monomorphization duplicates functions per `(T, N)` pair. Heavy logic that does not depend on `N` should delegate to `&mut [T]` helpers so duplication scales only with `T`; small slice-returning accessors should carry `#[inline(always)]` for `size` builds.

---

## 5. Phased Implementation Plan

All core language work stays inside `crates/aun-front` (and `crates/aun-lsp` for IDE support); `aun-ir` and the 11 ISA backends require minimal or zero changes outside optional intrinsics (`ctz`/`clz`/`popcnt`) and `CallIndirect` call-graph edges.

| Phase | Scope | Primary Crates / Modules | Verification |
| :--- | :--- | :--- | :--- |
| **Step 1: Target-Independent `fn(...)` (Implemented)** | Parse `fn(T, ...) -> R` type syntax; map to target standard indirect ABI; reuse shared indirect targets for *Uchiguri* and SPSC reachability. | `aun-front/{ast,parser,check}`, `aun-lsp` | SPSC regression (§5.1), host `aun test` + multi-target codegen/VM tests (Z80, Wasm) confirming non-overlapping *Uchiguri* frames |
| **Step 2: Level-1 Reference Returns (Implemented)** | Allow single-input reference returns in `check/items/functions.rs`; enforce callee root provenance and caller block-level active-borrow tracking (`check/borrow.rs`). | `aun-front/src/check/{borrow,items,stmt,expr}` | Alias regression (§5.1), positive tests (`get`, `get_mut`, `as_mut_slice`, chained returns), negative tests (dangling local return, `&self -> &mut R`, overlapping mutation while local ref is live, loop back-edges), and Z80/Wasm VM tests |
| **Step 3a: Core Primitives (Implemented)** | Implement `const_assert!`, `if const`, `TARGET_PTR_BITS`/`TARGET_PTR_BYTES`, `sizeof`/`enum_count`/`default`, `reset_value`/`unsafe exit_value`, custom struct `fn on_exit`, and bit intrinsics (`ctz`/`clz`/`popcnt`). | `aun-front/{ast,parser,resolve,check}` | Frontend type/rejection tests + Wasm VM runtime verification of bit intrinsics, `if const` dead-branch skipping, and custom struct `on_exit` hook counts |
| **Step 3b: Traitless AST Generics (Implemented)** | Add `<T, const N: Int>` to `struct`/`impl`/`fn`/`type`; implement deterministic AST monomorphizer (`monomorph.rs`), argument type inference, turbofish, and instantiation-trace diagnostics. | `aun-front/{ast,parser,resolve,monomorph,check}` | Frontend positive/negative tests (ranged type args, const-expr array lengths, static duck typing, recursion/ABI rejections) + Wasm VM runtime verification of generic `Vec<T, N>`, `BitSet<N>`, and `clamp<T>` |
| **Step 4: `#[iterable]` & Bundled Containers (Implemented)** | Implement scalar-state `#[iterable]` lowering (`check/stmt/iterable.rs`); embed on-demand stdlib `.aun` modules via `include_str!` (`stdlib.rs`, `std/containers.aun`); implement `Vec`, `Ring`, `BitSet`, `EnumMap`, `EnumSet`, `LinearMap`, `BinaryHeap`, `HashMap`, and `DisjointSet`, plus `#[track_caller]` call-site reporting. | `aun-front/{stdlib,check/stmt/iterable}`, `aun-ir/src/inline`, `aun-interp`, `aun-front/std/containers.aun` | Frontend rejection tests (non-power-of-two `HashMap`, sparse/nonzero `EnumMap`/`EnumSet`, non-`#[iterable]` `for`), `aun-interp` `machine` `on_exit` hook-count & `#[track_caller]` tests, and Wasm VM runtime verification |
| **Step 5: LSP, Field-Level `#[align(256)]` & Container Suite Completion (Implemented)** | Format generic parameters in `aun-lsp` signatures (`symbols.rs`) while hiding synthesized monomorphized items; add `IndexedHeap`, `SortedMap`, and `FenwickTree` (12 bundled containers total); support field-level `#[align(N)]` with global alignment propagation. | `aun-lsp`, `aun-front`, `aun-z80`, `docs/` | `aun-lsp` generic integration test, Z80 `--jobs 1` vs `--jobs 4` determinism test, Z80/Wasm concrete-vs-generic `Vec<u8, 8>` byte-for-byte size parity tests, Z80 256B-aligned `PageVec` codegen test, and `aun-cli docs` link verification |

### 5.1 Existing checker gaps and regression tests

Both gaps below reproduced on the pre-proposal compiler with `aun test` and have since been fixed on `main` (`d7c9770`, `a893fdc`). Keep both cases as regression coverage for Step 1 (`fn()` types) and Step 2 (Level-1 accessors).

**Step 1 — SPSC reachability (fixed in `d7c9770`).** The [SPSC checker](../../crates/aun-front/src/check/items/functions.rs#L1581) must continue to emit the same SPSC diagnostic for both direct and indirect ISR calls, including with the new `fn()` type. Keep a single-producer case as a positive control.

```aun
type F = extern "asm" fn() clobbers(AF, BC, DE, HL);
static mut Q: Queue<u8, 4>;
fn send() { let _ = Q.push(1u8); }
#[interrupt(Vrtc)]
fn isr() { let cb: F = send; cb(); }
fn main() { let _ = Q.push(2u8); }
#[test] fn t() {}
```

**Step 2 — AD-3 exclusivity (fixed in `a893fdc`).** The [call checker](../../crates/aun-front/src/check/expr/call.rs#L12) must continue to reject local reference aliases with E002 and extend the same check to aliases returned by Level-1 accessors while preserving acceptance of disjoint fields.

```aun
fn f(x: &mut u8, y: &mut u8) { *x = 2; *y = 3; }
#[test]
fn t() {
    let mut a: u8 = 1;
    let r = &mut a;
    f(r, &mut a);
}
```
