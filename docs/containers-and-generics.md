---
id: containers-and-generics
title: Static Containers, Generics, and Abstraction Guide
summary: Built-in and bundled static containers, traitless AST generics, Level-1 reference returns, target-independent fn pointers, #[iterable], #[align(N)] / #[layout(soa)], and OOP best practices without a heap.
category: guide
---
# Static Containers, Generics, and Abstraction Guide

Aun provides heap-free static containers, traitless AST generics, Level-1 reference returns, and target-independent function pointers designed around strict static guarantees across 8-bit, 16-bit, 32/64-bit, and WebAssembly targets:

1. **Static Memory Layout (*Uchiguri*)**: Every container has a compile-time constant capacity `N`. Containers declared inside a `state` automatically participate in *Uchiguri* RAM overlay across mutually exclusive states.
2. **Second-Class References (AD-3, Zero Lifetime Annotations)**: References (`&T`, `&mut T`, `&[T]`, `&mut [T]`) are short-lived borrow views and may be returned from single-input functions (Level 1), but cannot be stored inside structs or statics.
3. **Zero-Cost Static Dispatch**: Generics monomorphize at the AST level before type-checking, so range annotations (`u8 in 0..=N`), `#[bits]`, `if const`, `machine` `on_exit`, and all ISA backends work without runtime overhead or `dyn Trait` vtables.
4. **Single-File Ergonomics**: Bundled containers are embedded in the compiler and injected on demand only when referenced (unless shadowed by user definitions).

---

## 1. Static Container Landscape

### 1.1 Compiler Built-ins

These containers rely on compiler-level analyses and remain built into the language:

| Container | Role | Compiler Guarantees |
| :--- | :--- | :--- |
| `[T; N]` | Fixed-size array | Core primitive; supports `#[layout(soa)]` + `#[align(256)]` on `static mut [Struct; N]` |
| `Pool<T, N>` + `Handle<T>` | Dynamic spawn/free entity pool | 1-byte `Handle<T>`, external Debug UAF side-table with 0-byte Release layout (AD-12), `#[layout(soa)]` + `#[align(256)]`, recursive `machine` `on_exit` on `free`, `for` iteration |
| `Queue<T, N>` | ISR ↔ main SPSC ring buffer | Compile-time SPSC producer/consumer ownership checks and lock-free ordering |
| `Cursor` / `CursorMut` | Sequential byte-stream cursor | Holds a second-class slice view with Release dead-length elimination and direct pointer stepping |

### 1.2 Bundled On-Demand Static Containers

All 13 containers below are implemented in `.aun` over fixed arrays and `u8` indices (`N <= 255`) and loaded automatically when referenced:

| Container | Complexity | Typical Use Cases | Notes |
| :--- | :--- | :--- | :--- |
| `Vec<T, N>` | Push/pop/index $O(1)$ | Draw command lists, collision candidates, particles, stacks | `[T; N]` + `len: u8 in 0..=N` (feeds VRP), `#[iterable]`, `get`/`get_mut`/`as_slice`/`as_mut_slice`, `pop_into`/`pop_discard`/`clear`/`on_exit` |
| `Ring<T, N>` | Push/get-ago $O(1)$ | DSP delay lines, moving averages, input history | `push_overwrite`, `get_ago(ago)`, `clear`/`on_exit`. Power-of-two `N` uses `& (N - 1)` via `if const` |
| `BitSet<N>` | Set/test/clear $O(1)$ | Flag sets, visited maps, active channel masks | `ceil(N / 8)` bytes; `ctz`-accelerated `#[iterable]` traversal and `popcnt` `count_ones` |
| `EnumMap<E, V>` | Access $O(1)$ | Enum-indexed lookup tables | Requires dense, zero-based enum (`const_assert!(enum_is_dense_zero::<E>())`); backed by `[V; enum_count::<E>()]` |
| `EnumSet<E>` | Access $O(1)$ | Enum flag sets | Requires dense, zero-based enum; backed by `BitSet<enum_count::<E>()>` with `#[iterable]` yielding `E` |
| `LinearMap<K, V, N>` | Lookup/update $O(N)$ | Small (`N <= 16`) sparse maps | Internal SoA layout (`keys: [K; N]`, `vals: [V; N]`), `on_exit` |
| `SortedMap<K, V, N>` | Lookup $O(\log N)$, insert/remove $O(N)$ | Low-churn ordered tables | Binary search over sorted parallel arrays, `on_exit` |
| `BinaryHeap<K, V, N>` | Push/pop-min $O(\log N)$, peek $O(1)$ | Event/timer schedulers, voice priority | Implicit binary tree in `[K; N]` + `[V; N]`, `on_exit` |
| `IndexedHeap<K, N>` | Push/pop/update-key/remove $O(\log N)$ | Dijkstra/A* `decrease_key`, cancellable timers | Binary heap + inverse `pos: [u8; N]` table (`255` = absent) |
| `HashMap<K, V, N>` | Expected $O(1)$, worst $O(N)$ | ID/tag-to-state tables, caches | Power-of-two open addressing with backward-shift deletion (no tombstones); supports scalar and `[u8; M]` keys via `hash_u32`, `on_exit` |
| `HashSet<K, N>` | Expected $O(1)$, worst $O(N)$ | Unique ID/tag sets | Power-of-two open addressing with backward-shift deletion and `#[iterable]`; supports scalar and `[u8; M]` keys via `hash_u32` |
| `FenwickTree<T, N>` | Point update / prefix sum $O(\log N)$ | Weighted sampling, real-time prefix sums | Single `[T; N]` array |
| `DisjointSet<N>` | Union/find amortized $O(\alpha(N))$ | Connected components, puzzle chains, mazes | Path halving + union by rank |

Pointer-linked lists and heap-allocated trees are intentionally out of scope; model intrusive graphs with `Pool<Node, N>` + 1-byte `Handle<Node>`.

---

## 2. Container Lifecycle & Compiler Primitives

All primitives used by bundled containers are available to user code (no stdlib-only privileges):

- **Compile-time invariants & specialization**: `const_assert!(cond, "msg")`, `if const (cond) { ... } else { ... }` (type-checks only the taken branch), `TARGET_PTR_BITS` / `TARGET_PTR_BYTES`, `sizeof::<T>()`, `enum_count::<E>()` (also valid in type-level const expressions such as `[V; enum_count::<E>()]`), `enum_is_dense_zero::<E>()`, and `default::<T>()`.
- **Scalar-state `#[iterable]`**: Annotating an `impl` block with `#[iterable]` and defining `__iter_init`, `__iter_has`, `__iter_next`, `__iter_get` (and optional `__iter_get_mut`) enables zero-allocation `for x in c` / `for x in c.iter_mut()` loops without Level-2 reference-holding iterators.
- **Bit & hash intrinsics**: `ctz(x)`, `clz(x)`, `popcnt(x)`, and `hash_u32(k)` (Knuth multiplicative hash for scalars; FNV-1a for `[u8; M]` byte arrays).
- **Caller-site diagnostics (`#[track_caller]`)**: Propagates the caller's source location into `assert!` / panic traps both in host `aun test` and across MIR inlining. All bundled container bounds-checked accessors carry `#[track_caller]`.
- **Custom struct `on_exit` & exit primitives**:
  - A struct may define `fn on_exit(&mut self)` to replace automatic field traversal during `Pool::free`, enclosing `state` exits, `reset_value(&mut x)`, and `unsafe { exit_value(&mut x) }`.
  - Extraction (`pop_into`) copies out without running `on_exit`; discard (`pop_discard`, `clear`, `Ring::push_overwrite` on a full ring, `HashMap::remove`) exits each discarded live element once before reuse.
- **8-bit page alignment & SoA**:
  - Field-level `#[align(N)]` (e.g. `#[align(256)] buf: [u8; 16]`) pads the field offset to `N` and propagates alignment to enclosing `static`, `const`, and state-scoped `static` globals.
  - `#[layout(soa)]` with `#[align(256)]` applies to both `Pool<Struct, N>` and `static mut ARR: [Struct; N]`, splitting struct fields into 256-byte-aligned per-field arrays (`__soa_<NAME>_<field>`) accessed via `ARR[i].field` for zero-add Z80 indexing.

---

## 3. Language Features for Abstraction

### 3.1 Target-Independent Function Pointers (`fn(...) -> ...`)

```aun
type ByteSink = fn(u8);
type Comparator = fn(u8, u8) -> bool;
```

- Automatically uses the target's standard indirect-call ABI (no ISA-specific register bindings).
- Supports `#[stack(N)]`, `#[wcet(...)]`, and `requires bank(...), di` contracts, and participates in *Uchiguri* call-graph and SPSC ISR analysis.
- Keep `extern "asm" fn(...)` for explicit-register assembly FFI.

### 3.2 Level-1 Reference Returns

An internal function or method taking `&self` / `&mut self`, or taking **exactly one** reference parameter, may return `&R`, `&mut R`, `&[R]`, or `&mut [R]` without lifetime annotations:

- Mutability is preserved (`&self` cannot return `&mut R`).
- Every returned reference must root at the sole input reference (returning a reference to a local or `static mut` is rejected).
- Callers track active borrows through aliases, reborrows, and loop back-edges, rejecting conflicting mutations while a returned reference is live (see [E002](rules/E002.md)).

### 3.3 Traitless AST Generics

`struct`, `impl`, `fn`, and `type` aliases support `<T, const N: IntType>` parameters:

```aun
fn clamp<T>(x: T, lo: T, hi: T) -> T {
    if x < lo { lo } else if x > hi { hi } else { x }
}
```

- Call-site arguments infer `T` and `const N` automatically; use turbofish (`Vec::<u8, 16>::new()`) when ambiguous.
- Monomorphization runs at the AST level in deterministic order, preserving `--jobs 1` vs. `--jobs N` bit-for-bit determinism and matching concrete code size byte-for-byte.
- Generic definitions cannot carry C-ABI `pub fn` exports or hardware ABI attributes (`#[export]`, `#[export_asm_layout]`, `#[naked]`, `#[interrupt]`, `#[isr_entry]`, `#[entry]`).

---

## 4. OOP and Modular Abstraction Best Practices in Aun

Aun intentionally omits class inheritance, interfaces, and `dyn Trait` vtables so RAM layout, stack depth, and WCET remain statically known. Instead, choose the lightest mechanism that matches your abstraction need:

| Need | Recommended Pattern in Aun | ROM / RAM Cost |
| :--- | :--- | :--- |
| **Shared state & behavior across types** | Plain `struct` composition + helper functions | **0 duplication** (single code copy) |
| **Runtime-swappable strategy / callback** | `fn(Args...) -> Ret` function pointer | **0 monomorphization** (1 indirect call) |
| **Closed set of entity/scene variants with lifecycle** | `machine` states + `Pool<T, N>` + `Handle<T>` | **Overlaid RAM** (*Uchiguri*), `on_enter`/`on_exit` |
| **Parameterized containers & zero-cost duck typing** | Traitless generics `<T, const N: Int>` | Monomorphized per `(T, N)` (0 runtime overhead) |

### 4.1 Prefer Composition Over Inheritance (Zero ROM Growth)

When multiple entity types share common fields and update logic, factor the common part into a plain `struct` and write non-generic functions over `&mut Common`:

```aun
struct Body {
    x: q10_6,
    y: q10_6,
    vx: q10_6,
    vy: q10_6,
}

fn integrate(b: &mut Body) {
    b.x = b.x +% b.vx;
    b.y = b.y +% b.vy;
}

struct Player { body: Body, hp: u8 }
struct Bullet { body: Body, ttl: u8 }

fn step_player(p: &mut Player) {
    integrate(&mut p.body);
}
```

Because `integrate` is non-generic, it compiles once regardless of how many entity types embed `Body`.

### 4.2 Use `fn(...)` for Runtime Polymorphism & Callbacks

When behavior must vary at runtime (e.g. enemy AI behavior, audio envelope callbacks, custom sort comparators, UI button handlers), store a target-independent `fn(...)` pointer inside a struct or pass it as a parameter:

```aun
type UpdateFn = fn(&mut Body, u8);

struct Actor {
    body: Body,
    on_tick: UpdateFn,
}
```

This avoids monomorphizing callers per callback and stays portable across Z80, ARM, PI32V2, and Wasm while remaining visible to *Uchiguri* frame analysis.

### 4.3 Keep Generics Focused on Containers and Hot Static Duck Typing

Reserve generics for cases where the element type or capacity genuinely changes layout or must inline completely:

- **Static containers**: `Vec<T, N>`, `Ring<T, N>`, `HashMap<K, V, N>`, or custom fixed-capacity buffers.
- **Static duck typing**: tiny helpers like `fn write_hex<W>(w: &mut W, val: u8)` that call `w.write_u8(...)` without indirect-call overhead.
- **Preventing 8-bit ROM bloat**: When a generic container `MyBuf<T, const N: u8>` has non-trivial logic that does not depend on `N`, delegate it to a `&mut [T]` helper (`fn sort_slice<T>(s: &mut [T])`) so code is instantiated once per `T` rather than once per `(T, N)` pair.

### 4.4 Model Variant Lifecycles with `machine` and `Pool`

Instead of base-class destructors or heap-allocated subclasses, represent closed-set polymorphic objects with `machine` (for state-specific fields, `on_enter`/`on_exit`, and *Uchiguri* overlay) and store dynamic instances in `Pool<T, N>` referenced by 1-byte `Handle<T>`.

---

## 5. Related Documentation

- [Language Reference](language-reference.md) — Normative syntax and built-in intrinsics.
- [Idiomatic Aun](idiomatic-aun.md) — Day-to-day patterns for memory, fixed-point, and incremental C/ASM migration.
- [Target Definitions & Uchiguri RAM](target-and-memory.md) — Static overlay layout, banks, and `#[space(...)]`.
