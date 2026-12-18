---
id: scalability-and-parallelism-plan
title: Compiler Scalability, Parallelism & Auto-Clustering Plan
summary: Target-independent architectural plan for eliminating superlinear bottlenecks, introducing deterministic multi-core parallelism, and structuring whole-program optimization as hierarchical partitioning, placement, parallel local synthesis, and cross-cluster linking across all Aun backends.
category: design
---
# Compiler Scalability, Parallelism & Auto-Clustering Plan

## 1. Background & Problem Statement

Aun's compilation pipeline currently runs **single-threaded** over a **monolithic whole-program representation** across all targets (`aun-z80`, `aun-arm`, `aun-aarch64`, `aun-m68k`, `aun-mcs51`, `aun-6502`, `aun-65816`, `aun-spc700`, `aun-i8086`, `aun-pi32v2`, `aun-wasm`). As real-world programs grow (for example, multi-stage HSM overlay images with embedded drivers), release build times scale superlinearly — routinely reaching 4–10+ minutes on a single core and risking effective hangs when multi-space placement triggers repeated full re-compilation (`#707`).

Even when two functions, two HSM overlay states, or two independent subsystems share no call edges, a local change in one currently forces whole-program re-scans. Because source size grows linearly over a project's lifetime, any $O(N^2)$ or $O(N^3)$ whole-program pass will inevitably hit a wall regardless of constant-factor tuning.

### Core Insight: Hierarchical Place-and-Route

Whole-program compilation for embedded/retro targets with tight RAM, ROM, bank, and branch-range constraints has the same structure as **EDA Place-and-Route (P&R)**:

1. **Partitioning (Auto-Clustering)**: Discover natural low-cut clusters from the call graph (HSM overlay states, ISR priority subgraphs, tightly coupled SCCs) rather than requiring users to manually split compilation units.
2. **Global Floorplanning / Placement**: Assign static RAM frames (Uchiguri), memory spaces/banks, overlay splits, and cross-cluster ABI contracts using **compact per-function/per-cluster summaries** in $O(F + E)$ — without re-running full codegen on every speculative placement.
3. **Parallel Local Synthesis**: Run heavy intraprocedural and intra-cluster passes (IR optimization, register allocation, codegen, peephole, local superopt) **independently in parallel across all CPU cores**.
4. **Global Routing & Post-Placement Refinement**: Resolve cross-cluster edges (branch/call range relaxation such as Z80 `JP -> JR` or ARM direct `bl` range checks, shared resident helpers, frameless ISR clone dedup, outliner, final linking) and re-run only the small subset of blocks affected by a boundary shift.

---

## 2. Current Bottleneck Inventory

### Target-Independent Bottlenecks (All Backends)

| Layer | Crate / Component | Current Limitation |
|---|---|---|
| **Frontend** | `crates/aun-front` | Lexing, parsing, and per-function type/borrow checking & IR lowering run sequentially on one core. |
| **MIR Passes** | `crates/aun-ir` | Intraprocedural passes (SSA `mem2reg`, SCCP, GVN, VRP, LICM, OSR, loop opts, `destruct_ssa`) run sequentially across all functions; whole-program inlining and finite-value analysis iterate over the full program without cluster boundaries. |
| **Observability** | `aun-cli`, `aun-ir`, backends | No built-in phase timing trace (`--timings` / `AUN_TIMINGS=1`), making hangs and slow phases opaque. |

### Backend Bottlenecks (Common Pattern + Z80 Proving Ground)

Every backend currently emits and peephole-optimizes functions sequentially on one core. On `aun-z80` — currently the deepest backend and the first proving ground (`bbb88` / `#707`) — four specific passes amplify the problem into $O(N^2) \sim O(N^3)$ behavior:

| Component (`aun-z80`) | Location | Current Complexity | Root Cause |
|---|---|---|---|
| **Outliner Tail Merging** | `crates/aun-z80/src/outliner/mod.rs` (`merge_common_tails`) | $O(\min(256, R) \cdot R^2)$ | Recomputes whole-program hotness and checks all pairs `(a, b)` of $R$ tail runs every iteration, merging one pair at a time. |
| **Outliner Main Loop** | `crates/aun-z80/src/outliner/mod.rs` (`outline_lir_with_options`) | $O(\min(128, H) \cdot 16 N)$ | Rebuilds hotness and 2..16-instruction window maps across the entire stream for each extracted helper. |
| **Monolithic Peephole Loop** | `crates/aun-z80/src/peephole/mod.rs` (`optimize_lines`) | $O(24 \cdot P \cdot N)$ (degrades with $F$) | Runs ~30 passes up to 24 iterations over the **concatenated whole-program LIR**; a 1-line change in any function re-scans and clones every other function. |
| **Multi-Space Overlay Spill** | `crates/aun-z80/src/pipeline.rs` (`run_multi_space_spill`) | $O(S \cdot C \cdot T_{\text{full}})$ | Invokes full `probe_blob` (codegen + 24-pass peephole + jumptable + outliner + superopt + assemble) per candidate item and per refinement iteration across overflowing states, then retries on convergence. |
| **Superoptimizer Liveness** | `crates/aun-z80/src/superopt.rs` (`optimize_lir`) | $O(\text{passes} \cdot N)$ | Runs whole-program backward liveness per pass over the monolithic item stream. |

Other backends (`aun-arm`, `aun-aarch64`, `aun-m68k`, `aun-mcs51`, `aun-6502`, `aun-65816`, `aun-spc700`, `aun-i8086`, `aun-pi32v2`, `aun-wasm`) share the same sequential per-function codegen/peephole structure and benefit directly from the shared parallel framework and placement architecture.

---

## 3. Design Principles

1. **Preserve Whole-Program Code Quality**
   - Keep **WPO-ABI** (dynamic register calling conventions), **Uchiguri** static RAM overlay, **ISR isolation**, and cross-space placement intact.
   - Avoid forcing C-style per-file fixed ABIs; instead separate **lightweight global summary passes** ($O(F + E)$) from **heavy local optimization passes** (parallel per function / cluster / blob).
2. **Bit-for-Bit Determinism Across Thread Counts**
   - `--jobs 1` and `--jobs N` must produce **identical** binaries, ELF/relocatable objects, symbol tables, assembly listings, and diagnostics.
   - Parallel workers return outputs keyed by canonical index (`FileId`, `FuncId`, `ClusterId`, `BlobId`); merging and symbol numbering always occur in deterministic order.
3. **Target-Independent Shared Primitives**
   - Build timing (`--timings` / `AUN_TIMINGS=1`), deterministic parallel execution (`--jobs` / `AUN_JOBS`, backed by `std::thread::scope` with zero external crate requirement), and call-graph auto-clustering in shared crates (`aun-ir`, `aun-front`, `aun-cli`) so **all backends** inherit them automatically.

---

## 4. Target Architecture

```mermaid
flowchart LR
    S1["1. Parallel Frontend (aun-front)\nPer-file lex & parse\nGlobal item/sig collection\nParallel per-fn check & lower"]
    S2["2. Partitioning (aun-ir)\nO(F + E) call graph\nAuto-cluster into:\n- HSM overlay states\n- ISR priority subgraphs\n- Resident SCC clusters"]
    S3["3. Parallel Cluster Opt (aun-ir)\nPer-cluster MIR opt & inlining\nCompact per-fn summaries\n(ABI, frame, banks, calls)"]
    S4["4. Global Placement (Backend)\nSummary-driven WPO-ABI,\nUchiguri RAM overlay,\nmulti-space / overlay floorplan"]
    S5["5. Parallel Local Synthesis & Link\nPer-fn codegen, peephole, superopt\nPer-blob outliner O(R) & assemble\nCross-cluster routing & final link"]
    S1 --> S2 --> S3 --> S4 --> S5
```

### How Each Stage Scales

- **Stage 1 (Parallel Frontend)**: File lexing/parsing is embarrassingly parallel; after merging module-level item signatures, function body type-checking and IR lowering can run per function.
- **Stage 2 (Partitioning)**: Builds the call graph once in $O(F + E)$ and partitions `IrProgram` into low-cut clusters:
  - One cluster per HSM overlay state (mutually exclusive code spaces).
  - One cluster per ISR priority group (isolated after `split_isr_shared_reentrant_fns`).
  - Resident functions grouped by SCC and call affinity (bounded cluster size).
- **Stage 3 (Parallel Cluster MIR Opt)**: Runs intraprocedural passes (SSA, SCCP, GVN, VRP, LICM, OSR, loop opts) and intra-cluster inlining/specialization in parallel per cluster, emitting compact summaries for cross-cluster passes.
- **Stage 4 (Global Placement)**: Solves global constraints (WPO-ABI, Uchiguri static RAM layout, multi-space code/overlay placement, bank/DI propagation) over compact summaries in $O(F + E)$ before invoking detailed codegen.
- **Stage 5 (Parallel Local Synthesis & Routing)**: Runs per-function codegen, peephole, and superopt in parallel; runs per-blob/per-space outlining ($O(R)$), jump-table compression, branch relaxation, and assembly in parallel; then links final images and checks cross-space budgets.

---

## 5. Phased Implementation Roadmap

### Phase 0: Shared Instrumentation & Active Bug Fixes
**Scope**: `aun-cli`, `aun-ir`, all backend entry points (`aun-z80` first).

1. **Phase Timing & Progress Trace (`--timings` / `AUN_TIMINGS=1`)**:
   - Shared lightweight timer utility emitting `START` / `DONE (X ms)` per pipeline stage to `stderr` (plus counters such as probe count / peephole iterations).
   - Immediately exposes hangs (`#707`) and exact time breakdown on any target.
2. **Resolve Blocking Bugs (`#707`, `#709`)**:
   - Pinpoint and fix the post-ISR hang in `#707` and fix split-overlay overflow reporting in `#709`.

### Phase 1: Shared Parallel Primitives & Eliminating $O(N^2) / O(N^3)$ Hotspots
**Scope**: Shared `par_map_indexed` utility (`aun-ir` / workspace), plus `aun-z80` proving-ground algorithmic fixes.

1. **Deterministic Scoped Parallel Helper (`--jobs N` / `AUN_JOBS`)**:
   - Zero-dependency `std::thread::scope` worker pool collecting results in canonical index order; defaults to `available_parallelism()`, overridable to `1` for debugging and CI determinism checks.
2. **Linearize Superlinear Backend Passes (Starting with `aun-z80`)**:
   - **Per-function peephole**: Partition LIR by function span before the 24-iteration fixed-point loop so converged functions are never re-scanned; keep cross-function passes (`collapse_smc_forwarding_stubs`, `fold_identical_isr_clones`) outside.
   - **Linear outliner tail-merging**: Hash-bucket tail runs by trailing 2-instruction fingerprint ($O(R^2) \to O(R)$) and batch disjoint merges per iteration; narrow hotness/window rebuilds in the main outliner loop.
   - **Summary-driven overlay spill placement**: Measure each spillable function/item once (post-peephole size), floorplan candidate splits using exact item sizes, and run full blob optimization (`outliner` + `superopt` + `assemble`) only on the chosen split (with blob caching across convergence passes).

### Phase 2: Multi-Core Parallelism Across Frontend, MIR & All Backends
**Scope**: `aun-front`, `aun-ir`, `aun-z80`, and rollout across all remaining backends.

1. **Parallel Frontend (`aun-front`)**: Parallel per-file lexing and parsing into canonical module order.
2. **Parallel MIR (`aun-ir`)**: Parallel per-function intraprocedural optimization passes (SSA, SCCP, GVN, VRP, LICM, OSR, loop opts, `destruct_ssa`).
3. **Parallel Backend Synthesis (All ISAs)**:
   - Roll out per-function parallel codegen + peephole (and per-blob/per-space parallel assembly) starting with `aun-z80`, then applying the same pattern to `aun-arm`, `aun-aarch64`, `aun-m68k`, `aun-mcs51`, `aun-6502`, `aun-65816`, `aun-spc700`, `aun-i8086`, `aun-pi32v2`, and `aun-wasm`.

### Phase 3: Call-Graph Auto-Clustering & Cross-Cluster Optimization
**Scope**: `aun-ir` + all backends.

1. **Auto-Clustering Pass (`aun-ir::call_graph`)**: Partition `IrProgram` into HSM overlay state clusters, ISR clusters, and bounded Resident SCC clusters.
2. **Cluster-Local Optimization + Compact Global WPO**:
   - Run cluster-local inlining, specialization, and finite-value analysis in parallel per cluster.
   - Run cross-cluster inlining, WPO-ABI, and Uchiguri placement over compact per-function summaries.

### Phase 4 (Future): Incremental Cluster Caching & Optional Coarse-Grained CUs
- **Content-Addressed Cluster/Function Cache**: Reuse codegen/peephole artifacts when `(cluster IR, resolved ABI, relative frame layout)` is unchanged — enabling fast incremental rebuilds without manual CU splitting.
- **Coarse-Grained Explicit CUs (Optional)**: First-class library summary workflow (e.g. for standalone drivers or shared kernels) for teams that want explicit subsystem boundaries while keeping full WPO inside each subsystem.

---

## 6. Verification & Success Criteria

1. **Bit-for-Bit Determinism**:
   - Automated tests across targets verifying `--jobs 1` and `--jobs 4` produce identical `.bin`, `.elf`, `.s`, `.sym`, and `--memory-report` outputs.
2. **Scaling Benchmark**:
   - Synthetic multi-ISA benchmark scaling program size by $1\times, 2\times, 4\times, 8\times$, verifying near-linear scaling ($< 1.2\times$ per-function cost growth) and multi-core speedup.
3. **Real-World Validation (`bbb88` `game.bin` & Multi-ISA Suites)**:
   - Phase 0: Unblock `#707` and capture baseline per-phase timings.
   - Phase 1 + 2: Reduce `bbb88` release build from ~4–10+ minutes to well under 1 minute (target: ~10–30 s on an 8-core machine) with **zero regression** in generated code size or cycle counts across all targets.

---

## 7. Implementation Status & Measured Results

| Phase | Status | Key Shipped Components |
|---|---|---|
| **Phase 0** | ✅ Done | `--timings` / `AUN_TIMINGS=1` (`aun_ir::timings`), split-overlay overflow diagnostics (`#709`). |
| **Phase 1** | ✅ Done | `aun_ir::parallel` (`--jobs` / `--jobs=auto` / `AUN_JOBS=auto` + nested-worker guard), `aun_ir::lir_opt` ($O(1)$ `LabelIndex`/`IndexedView` + parallel per-function peephole runner), `aun_ir::blob_synth` (`BlobSynthCache` + HSM depth-wave scheduler), Z80 linear outliner tail-merging, summary-driven multi-space spill refinement, elimination of $O(N^3)$ `compute_callee_entry_dead_regs` (`#730`, `#731`). |
| **Phase 2** | ✅ Done | Parallel file reading/lexing/parsing (`aun-front`), parallel MIR intraprocedural & loop/inliner/specialize/finite/semantic-outliner passes (`aun-ir`), and deterministic per-function parallel codegen/peephole across **all 11 ISA backends** (`z80`, `arm`, `pi32v2`, `aarch64`, `mcs51`, `m68k`, `6502`, `65816`, `spc700`, `i8086`, `wasm`). |
| **Phase 3** | ✅ Done | `aun_ir::cluster` ($O(F + E)$ HSM overlay / ISR / Tarjan SCC bounded resident auto-clustering + parallel `FnSummary`, exposed via `PreparedIr::clusters()`), cluster-local parallel MIR inlining (`aun_ir::inline::cluster_inline`, controlled via `--cluster-opt=<auto\|on\|off>` / `AUN_CLUSTER_OPT` and included in Level 1 build cache keys), parallel `finite::param_values` reusing `ssa_fns`, parallel Z80 regalloc + dirty-callee IPRA refinement, and determinism/scaling regression tests (`scaling_determinism.rs`). |
| **Phase 4** | ✅ Done | Content-addressed Level 1 whole-build disk cache (`aun_ir::disk_cache`, `aun cache status/clean`, `--no-cache`, `--cache-dir`), Level 2 Z80 per-blob Stage 1 LIR disk cache (`blobs/`), and Level 2 per-function peephole disk cache (`fns/`, shared via `aun_ir::lir_opt::run_parallel_text_peephole_cached[_with_key]` for ARM/AArch64/Pi32v2 and `aun_z80::peephole::fn_cache` for Z80). |

### Real-World Benchmark (`bbb88` 9-Overlay PC-88 Game, ~700 Functions, `--release --format bin`)
- **Baseline (`0f8531f`)**: 5.5–9 minutes
- **After Phase 1 + 2 (`ae9ead9`)**: 2 min 38 s (code size also reduced in every overlay, up to −184 B)
- **After `aun_ir::lir_opt` $O(1)$ index + `BlobSynthCache` (`4219348` / `f8e8e65`)**: **26.6 s** (**12×–20× speedup**, meeting the 10–30 s target)
