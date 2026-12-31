---
id: proposal-containers-and-generics-future
title: "[Proposal / Future Work] Static Container & Generic Extensions"
summary: "UNIMPLEMENTED FUTURE EXTENSIONS: Deferred static container and generic extensions beyond the v0.9.9 implementation."
category: guide
---
# Static Container & Generic Extensions (Future Work)

> [!NOTE]
> The core static container, generic, Level-1 reference return, `#[iterable]`, `#[track_caller]`, `hash_u32`, field-level `#[align(N)]`, and generalized `#[layout(soa)]` + `#[align(N)]` design (Steps 1–5) is **implemented as of v0.9.9**.
> See [Static Containers, Generics, and Abstraction Guide](../containers-and-generics.md) and [Language Reference](../language-reference.md) for current normative documentation.

This file tracks deferred future extensions that were intentionally kept outside the v0.9.9 core scope.

---

## 1. Large-Capacity (`N > 255`) Container Variants

- Current bundled containers (`Vec`, `Ring`, `BitSet`, `HashMap`, `HashSet`, `IndexedHeap`, etc.) use 1-byte `u8` indices (`N <= 255`) for minimal 8-bit register and RAM overhead.
- For 32/64-bit and WebAssembly workloads (e.g. long DSP delay lines or large maps with `N > 255`), evaluate either:
  - Accepting `const N: u16` with `if const (N <= 255)`-selected 8-bit vs. 16-bit index storage, or
  - Providing explicit `u16`-indexed variants (`Vec16`, `Ring16`, `HashMap16`, etc.) to keep 8-bit APIs unambiguous.

## 2. Additional Complexity-Reducing Containers

| Container | Complexity | Static Representation | Typical Use Cases |
| :--- | :--- | :--- | :--- |
| `BTreeMap<K, V, N>` | Lookup/insert/remove $O(\log N)$, range scan $O(\log N + k)$ | Fixed node array linked by `u8`/`u16` indices | Dynamic ordered maps and range scans |
| `HierarchicalBitSet<N>` | Next-set / first-free $O(1)$ for fixed depth | 2–3 level summary bitmasks over `BitSet` (RTOS $O(1)$ scheduler layout) | Fast free-slot search in large pools (`N = 256..4096`), priority queues |

## 3. Category-Tagged Bounds Assertions (`bounds_assert!`)

- Bundled containers currently check logical bounds (`i < self.len`) with `assert!`, which maps to `--checks=assert` (`AssertKind::User`).
- If container logical bounds should be toggleable independently under `--checks=bounds` alongside `[T; N]` and `Pool`, introduce a `bounds_assert!(cond)` intrinsic lowering to `AssertKind::Bounds`.
