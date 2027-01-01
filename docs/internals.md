---
id: internals
title: Aun Compiler Internals
summary: Workspace crate graph, 5-layer compilation pipeline, auto-clustering, parallelism, and content-addressed disk caching.
category: guide
---
# Aun Compiler Internals

This document describes the internal architecture of the **Aun** (`aun`) compiler toolchain: its workspace crate layout, 5-layer compilation and optimization pipeline, shared MIR preparation driver (`aun-ir::pipeline`), call-graph auto-clustering and parallel execution model (`aun-ir::{parallel, cluster, lir_opt, blob_synth}`), 2-level content-addressed disk cache (`aun-ir::disk_cache`), and detailed backend walkthrough (using `aun-z80` as the reference backend; see the individual backend guides for `aun-mcs51`, `aun-6502`, `aun-65816`, `aun-spc700`, `aun-m68k`, `aun-i8086`, `aun-arm`, `aun-aarch64`, `aun-pi32v2`, and `aun-wasm`).

---

## 1. Workspace & Pipeline Overview (5-Layer Architecture)

```mermaid
flowchart LR
    SRC[".aun Sources"] --> L1["Layer 1: aun-front\nParallel File Read/Lex/Parse,\nType/Borrow/Bank/DI Check,\nShort-Circuit Lowering"]
    L1 --> IR["aun-ir\nTarget-Independent IR"]
    IR --> INTERP["aun-interp\nHost Test Runner +\nTranslation Validation"]
    IR --> L2["Layer 2: aun-ir::pipeline\nSSA (SCCP/GVN/LICM/OSR/VRP),\nAuto-Clustering & Cluster-Local Inline,\nParallel Finite/Specialize/Loop Opts"]
    L2 --> L3["Layer 3: ISA Backends (11 Targets)\nAnalysis + Uchiguri / Frame Layout +\nWPO-ABI + Parallel RegAlloc & Codegen"]
    L3 --> L4["Layer 4: Parallel LIR / Peephole\nO(1) IndexedView, Per-Function Peephole,\nL2 Disk Cache, Outliner / Superopt"]
    L4 --> L5["Layer 5: aun-link & Target Assemblers\n.bin / .elf / .ihx / .nes / .pce / .sfc /\n.spc / .md / .x / .com / .uf2 / .s / .wasm"]
```

| Layer | Crate / Module | Input -> Output | Core Responsibilities |
|---|---|---|---|
| **1. Frontend** | `crates/aun-front/src/{lexer,ast,diag}.rs`, `parser/`, `check/` | `.aun` -> `IrProgram` | Parallel file reading, lexing, and parsing; recursive-descent AST; strict-width typing; second-class borrow/aliasing checks; bank/DI safety; state machine transition verification; direct short-circuit `&&`/`||`/`!` CFG lowering (`lower_cond`). |
| **2. Middle-End MIR** | `crates/aun-ir/src/{lib,pipeline,cfg,verify,ssa,sccp,gvn,licm,osr,vrp,finite,specialize,cluster,inline/,opt/,loop_opt/}` | `IrProgram` -> `PreparedIr` | Shared target-profiled preparation (`aun-ir::pipeline`), Dominator Tree + Natural Loops (`cfg.rs`), MIR Verifier (`verify.rs`), Pruned SSA (`ssa.rs`), SCCP, GVN, LICM, OSR, VRP, call-graph auto-clustering (`cluster.rs`), cluster-local + cross-cluster inlining (`inline/`), parallel finite value-set proofs (`finite.rs`), call-context specialization (`specialize.rs`), and target-configured loop/select/BCD passes. |
| **3. Backend Synthesis** | `aun-{z80,mcs51,6502,65816,spc700,m68k,i8086,arm,aarch64,pi32v2,wasm}` | `PreparedIr` -> LIR / ASM + `RamLayout` | Whole-program analysis, *Uchiguri* call-graph static RAM overlay (or stack-frame allocation), ISR isolation, static stack depth verification, WPO-ABI, parallel per-function regalloc & codegen, and HSM overlay depth-wave synthesis (`aun-ir::blob_synth`). |
| **4. Peephole & Compression** | `aun-ir::lir_opt` + per-backend peephole/LIR passes | LIR / ASM -> Optimized LIR / ASM | Shared $O(1)$ `LabelIndex`/`IndexedView`, parallel per-function peephole (`run_parallel_fn_peephole` / `run_parallel_text_peephole_cached_with_key`), target idioms, `RegCache`, dead-store DCE, jump tables, LIR machine outliner, verified superoptimizer (Z80), and exact fixed-point branch relaxation. |
| **5. Linking & Packaging** | `crates/aun-link` + built-in target assemblers | Optimized LIR / ASM -> Artifacts | Shared ELF32 (`ET_REL`/`ET_EXEC`) linker and image converters (`.bin`, `.ihx`, `.nes`, `.pce`, `.sfc`, `.spc`, `.md`, `.x`, `.com`, `.uf2`, `.sym`), plus relocatable SDASZ80 (`.s`), Darwin/ELF AArch64 `.s`, JieLi `pi32v2` `.s` + `.h`, and `.wasm` / `.o`. |
| **Tooling & Verification** | `aun-interp`, `aun-lsp`, `aun-cli` | `IrProgram` / `.aun` -> Tests / IDE / CLI | Host IR interpreter (`aun test`, translation validation), Language Server Protocol (`aun lsp`), CLI driver (`aun build`, `aun test`, `aun inspect`, `aun cache`, `aun guide`, `aun explain`, `--timings`, `--memory-report`). |

---

## 2. Layer 1: Frontend (`crates/aun-front`)

- **Parallel Multi-File Front-End (`lexer.rs`, `parser/`, `ast.rs`)**:
  - Multi-file projects read, lex, and parse `.aun` source files in parallel via `aun-ir::parallel`, then merge ASTs in canonical file order so diagnostics and symbol IDs remain strictly deterministic.
  - Parses Aun's Rust-like syntax plus hardware-first declarations: `target`, `machine` (with `on <State>` methods, `#[swap_boundary]`, `#[dispatch(patchable)]`), `extern "asm"` with explicit register bindings (`in A`, `in HL`, `clobbers(...)`), `with bank(...)`, `#[interrupt(...)]`, `#[overlay(...)]`, `#[align(N)]`, `const`, and `static mut`.
- **3-Pass Semantic Analysis & Lowering (`check/`)**:
  - **Declarations**: Resolves `target` memory/bank/stack/interrupt specs, structs/enums, state machines, `extern "asm"` signatures, scalar `const`s vs. ROM `const` aggregates (`[T; N]` / structs lowered to `IrGlobal { in_rom: true }` with 0 RAM), `static` RAM globals, and functions.
  - **Strict Typing & Coercion**: Rejects implicit integer widening/narrowing (`as` required); allows implicit `&mut T -> &T` coercion and `if`/`match` arm slice coercion.
  - **Second-Class Borrow & Aliasing Checker**: Ensures `&T` / `&mut T` cannot escape into structs or globals, allows them as return values only in the Level-1 form, and rejects overlapping mutable borrows while permitting disjoint struct fields.
  - **Bank & Interrupt Safety**: Verifies `requires(bank(...))` and `requires(di)` across `with bank(...)` scopes and `#[interrupt]` ISRs.
  - **Direct Short-Circuit Lowering (`lower_cond`)**: Lowers `&&`, `||`, and `!` inside `if` and `while` conditions directly into `Terminator::Branch` edges, avoiding temporary boolean locals.

---

## 3. Layer 2: Middle-End IR & Shared MIR Pipeline (`crates/aun-ir`)

### IR Representation (`crates/aun-ir/src/lib.rs`)
- `IrProgram` holds `target`, `structs`, `enums`, `machines`, `globals` (`in_rom`, `soa`, `align`, `space`, `init`), `externs`, `functions` (with an optional per-function `opt_goal`), the default `opt_goal`, and interned source `sites: Vec<Span>`.
- Target architecture and CPU variant resolution (`TargetCpu::parse` / `TargetDef::resolved_cpu`) and target `DataLayout` (`pointer_bytes`, `slice_bytes`) are centralized across all 11 ISAs in `aun-ir`.
- `IrFunction` is a CFG of `BasicBlock`s (`Vec<IrInst>` + `Terminator::{Unreachable, Return, Goto, Branch, Switch}`).
- Safety metadata (`ArithMode::{Checked, Wrapping, Saturating}`, `AssertKind::{User, Range, Bounds}`, `site_id`, array `len`, pool `capacity`) is embedded directly on instructions so debug/release check elimination is a clean switch.

### Unified Staged Preparation (`crates/aun-ir/src/pipeline.rs`)
All 11 backends invoke `aun_ir::pipeline::prepare_with_cost_model_and_hook` with the target's `TargetOptProfile` and `TargetCostModel`, producing a `PreparedIr` (`program`, `arch`). [IR and Host Interpreter](ir-and-interpreter.md) lists all steps in order; the main ones are:

*Before the pipeline*, the front end runs **State Exit (`state_exit.rs`)** on the lowered program. It decides for every transition which callers are handlers of a left state. A transition that ends only its own handler stays in place. Otherwise it is recorded (payload, object, and a pending byte in private globals), each ending caller returns after its scopes are restored, and the first caller that goes on performs it. Programs without such transitions are unchanged. Undecidable cases and values that would leave an ended state are reported here.

0. **State-Transition Expansion (`transition.rs`)**: Expands each `StateTransition` into the documented order of `on_exit` calls below the LCA, tag write, payload copies, `#[zero_on_enter]` resets, and `on_enter` calls, dispatching on the tag when the source state is unknown. Backends lower only the remaining payload-free `StateTransition` (overlay image load and tag write). Z80 keeps its own lowering (`has_native_transitions`).
1. **Per-Function Parallel MIR Optimization (`opt/mod.rs`)**: Runs SSA (`mem2reg`), SCCP, GVN, VRP, LICM, OSR, copy coalescing, CFG simplification, and DCE in parallel across all functions.
2. **Inlining & Specialization (`inline/`, `specialize.rs`, `tabulate.rs`)**:
   - **Stage A — Cluster-Local Parallel Inlining** (`inline/cluster_inline.rs`): When `--cluster-opt` is active (`auto` for `>= 2` clusters and `>= 32` functions, or `on`), partitions the program via `cluster::partition_program` and runs intra-cluster inlining + per-caller cleanup in parallel across disjoint clusters, cloning only each cluster's member functions and allocating proportional local duplication budgets. Results merge in canonical cluster-ID order.
   - **Stage B — Cross-Cluster Inlining** (`inline/mod.rs`): Runs the remaining duplication budget across cross-cluster call sites (or runs globally when `--cluster-opt=off`).
   - **Call-Context Specialization & Pure Tabulation**: Builds and optimizes specialized clones in parallel (`specialize.rs`) and tabulates small pure functions into ROM LUTs (`tabulate.rs`).
3. **Finite Value-Set Proofs (`finite.rs`)**: Computes bounded value sets for private globals and parameters (in parallel per fixed-point iteration) to fold proven `InvalidEnum` / `StateTag` branches.
4. **Assert Stripping, Loop Optimizations, Select Formation & Scheduling**: Strips disabled `--checks=...` assertions after VRP/finite proofs, runs slice-param splitting, MIR loop optimizations (including one pointer that runs on through nested loops when its index cannot wrap), native `Select` formation, scalar scheduling, ISR reentrant splitting (`split_isr_shared_reentrant_fns`), and whole-program binary DCE.

---

## 4. Parallelism, Auto-Clustering, Determinism & Caching

Aun is designed for **near-linear scaling** on multi-core hosts while preserving **bit-for-bit determinism** (`--jobs 1` and `--jobs N` produce byte-identical binaries, ELF files, assembly listings, symbol tables, and memory reports).

### 4.1 Deterministic Worker Pool (`crates/aun-ir/src/parallel.rs`)
- Controlled via `--jobs <N|auto>` (`-j <N|auto>`) or `AUN_JOBS` (default: `auto`, capped to available hardware parallelism).
- `par_map_indexed` and `par_for_each_mut_vec` execute over disjoint slices/indices with a **nested-worker guard** (preventing thread oversubscription when an outer wave scheduler calls an inner parallel pass) and always collect results in canonical index order.

### 4.2 Call-Graph Auto-Clustering (`crates/aun-ir/src/cluster.rs`)
- Partitions any `IrProgram` in $O(F + E)$ into low-cut clusters:
  1. **`ClusterKind::OverlayState`**: HSM overlay states and their exclusive private helpers.
  2. **`ClusterKind::Isr`**: Interrupt handlers and helpers exclusively reachable from a single interrupt source.
  3. **`ClusterKind::Resident`**: Tarjan strongly connected components greedily packed by call-graph affinity up to bounded limits (`DEFAULT_MAX_CLUSTER_FNS = 32`, `DEFAULT_MAX_CLUSTER_INSTS = 2048`).
- Controlled via `--cluster-opt=<auto|on|off>` or `AUN_CLUSTER_OPT` (default: `auto`), enabling direct A/B comparison and bisecting against global whole-program inlining.

### 4.3 $O(1)$ LIR Indexing & Parallel Peephole (`crates/aun-ir/src/lir_opt.rs`)
- Shared `LabelIndex` / `IndexedView` provides $O(1)$ label-to-index and call-target lookups, preventing accidental $O(N^2)$/$O(N^3)$ whole-module scans inside backend peephole passes.
- `run_parallel_fn_peephole` (typed LIR, used by `aun-z80` and `aun-mcs51`) and `run_parallel_text_peephole_cached[_with_key]` (text LIR, used by `aun-arm`, `aun-aarch64`, and `aun-pi32v2`) split code at function boundaries, preserve non-code sections verbatim, optimize functions in parallel, and reassemble in canonical order.

### 4.4 HSM Depth-Wave Synthesis (`crates/aun-ir/src/blob_synth.rs`)
- For multi-overlay HSM programs (e.g. `aun-z80` `--format bin`), resident + overlay blobs are scheduled in dependency depth waves so independent overlay blobs synthesize in parallel, backed by `BlobSynthCache` to reuse identical Stage 1 LIR across probe and emit phases.

### 4.5 2-Level Content-Addressed Disk Cache (`crates/aun-ir/src/disk_cache.rs`)
- Keyed by SHA-256 over the compiler binary fingerprint (`compiler_fingerprint()`) plus canonical inputs — safe across `git bisect` and compiler upgrades without manual invalidation.
- **Level 1 (`builds/<2hex>/<sha256>/`)**: Whole-build artifact cache in `aun-cli` (`compute_level1_build_key` hashes compiler fingerprint, all `.aun`/`.s` sources, target arch, `CompileOptions`, the default and per-function `opt_goal`, and resolved `ClusterOptMode`). Restores outputs atomically on exact hit.
- **Level 2 (`blobs/` & `fns/`)**:
  - `blobs/`: Z80 Stage 1 per-blob LIR cache (`BlobSynthCache`).
  - `fns/`: Per-function peephole cache for Z80 (`aun-z80::peephole::fn_cache`, hashing chunk LIR + referenced callee summaries + private ranges), ARM, AArch64, and Pi32v2 (`run_parallel_text_peephole_cached_with_key`, hashing chunk text + sorted `fn_ssa_offs`).
- Managed via `aun cache status`, `aun cache clean`, `--no-cache`, and `--cache-dir <dir>` (default: `$XDG_CACHE_HOME/aun` or `~/.cache/aun`).

### 4.6 Per-Phase Timing Instrumentation (`crates/aun-ir/src/timings.rs`)
- `--timings` / `AUN_TIMINGS=1` records wall-clock durations and item/cache-hit notes for every frontend, MIR, clustering, codegen, peephole, and link phase.

---

## 5. Layer 3: Backend Synthesis — WPO-ABI, *Uchiguri* Layout & Codegen

All eleven ISA backends share the same whole-program Layer 3 structure—single-pass analysis, static *Uchiguri* frame layout (or base-relative context frames), target-specific WPO-ABI & IPRA, ISR isolation, and static stack-depth verification—while adapting storage and calling conventions to each CPU:

| Backend Family | *Uchiguri* / Frame Model | Internal WPO-ABI & Register Strategy |
|---|---|---|
| **Z80 (`aun-z80`)** | Fixed flat/banked RAM overlay + per-boundary HSM overlay packing | Deepest WPO-ABI: register args (`A`/`HL`, `E`/`DE`, `C`/`B`/`D`), shared `IX` param promotion (`ix_in_reg`), `IY` secondary ptrs, multi-local `B`/`C`/`BC`/`D`/`E`/`DE` coloring + bottom-up `RegMask` IPRA |
| **MCS-51 (`aun-mcs51`)** | Harvard `Data`/`IData`/`XData` *Uchiguri* overlay + pointer-space inference | Static frame param slots + `A` / `R2..R5` returns, `DPTR` / bank-register locals |
| **6502 / 65C816 / SPC700** | Unified Zero/Direct Page + RAM *Uchiguri* overlay | Hot locals & pointers promoted into Zero/Direct Page; register returns (`A`/`X`/`Y`, `YA`) |
| **M68K / i8086** | Even-aligned 32-bit RAM (`m68k`) / Tiny-model `CS=DS=SS` with `ES` far-segment inference (`i8086`) | Static *Uchiguri* frames + register allocation for hot scalars/pointers |
| **ARM Cortex-M33 / AArch64 / JieLi `pi32v2`** | Base-register-relative *Uchiguri* state frames (`r9`, `x19`, `r15`) supporting `StaticBss` and `--context` multi-instance | Register-first internal calls + AAPCS / platform C ABI at `pub` / `.h` boundaries; `SramCode` (`VMA != LMA` / `.ram_text`) for `#[hot]` and ISRs |
| **WebAssembly (`aun-wasm`)** | Linear-memory *Uchiguri* state frames (`StaticBss` + `--context`) | Wasm typed value stack / locals with C `.h` & `.wasm`/`.o` exports |

Below is the deepest reference implementation in `crates/aun-z80`:

### Reference Implementation: Single-Pass Whole-Program Analysis (`crates/aun-z80/src/analysis/`)
- `ProgramAnalysis::analyze` computes per-function `FnAnalysis` (`is_leaf`, `has_inline_asm`, `uses_reg_param1`, `ix_param_slot`, `reg_alloc`, `escaped_locals`, `val_sizes`, `fused_cmp_dsts`) plus whole-program `fn_clobbers` once after Layer 2, breaking any circular dependency between `uchiguri` and `codegen`.
- Multi-local interval coloring (`B`/`C`/`BC`/`D`/`E`/`DE`) and bottom-up dirty-callee `RegMask` IPRA (`regalloc/`) run in parallel across functions.

### Reference Implementation: *Uchiguri* Static RAM Overlay (`crates/aun-z80/src/uchiguri/`)
Because 8/16-bit CPUs like the Z80 have no cheap stack-frame addressing (`(ix+d)` is 3 bytes / 19 T-states), Aun places non-reentrant function frames in static RAM overlaid by the static call graph:

- **Global Placement**: ROM `const` aggregates (`in_rom: true`) occupy 0 RAM; banked globals are placed within their declared `bank_group` bounds; unbanked globals are packed sequentially from `ram_base` (automatically shifted out of switchable bank windows if needed).
- **Intra-Function Coloring**:
  - `color_fn_locals`: Non-escaping locals (and eligible 0-cost register-passed params after their last use) are byte-range interval-colored across flattened instruction positions (conservatively extended across loop back-edges). Locals promoted to `IX` or `C` allocate 0 RAM.
  - `color_fn_scratch`: Byte-packed (1 B vs. 2 B) interval coloring for single-block SSA values (shared across all blocks and exported as `fn_sb_scratch_ranges`), plus dedicated slots for cross-block SSA values. Always-folded constants/addresses, aliased local/`IX`/`C` loads, and fused compare-branches allocate 0 scratch bytes.
- **Call-Graph Overlay & ISR Isolation**:
  - Bottom-up DFS computes `fn_overlay_offset[u] = max(child_end)` so sibling functions share the exact same RAM addresses; non-`#[reentrant]` recursion is rejected at compile time.
  - ISR-reachable functions are placed strictly above `main_end` (zero RAM overlap with main-thread code); non-`#[reentrant]` functions reachable from both `main` and an `#[interrupt]` ISR are rejected.
  - Stack usage comes strictly from the final typed code (`stack_depth.rs`), including pushes/pops, SP changes, nested call return addresses, outlined helpers, and C entry wrappers. `max_stack_bytes` is `Option<u16>`: recursion, opaque instructions, unknown indirect/absolute targets, SP assignments, or unavailable external bodies leave it unknown rather than substituting an estimate.

### Reference Implementation: Z80 WPO-ABI, Register Promotion & Typed LIR Codegen (`crates/aun-z80/src/codegen/`)
- **Calling Convention (WPO-ABI)**:
  - Parameter 0: `A` (1 B) or `HL` (2 B); Parameter 1: `E` (1 B) or `DE` (2 B); additional byte parameters use `C`/`B`/`D` when eligible, otherwise the callee's *Uchiguri* parameter slots.
  - Return value: `A` (1 B) or `HL` (2 B).
- **Register Promotion**:
  - **`IX` Reference-Parameter Promotion** (`detect_ix_param`): Promotes `&T`/`&mut T` params to `IX`, lowering struct field accesses to `(ix + d)` and lazy same-block `ix_val_loads`.
  - **Hot-local registers** (`regalloc/`): Colors non-escaping locals into `B`/`C`/`D`/`E` and their pairs, and skips saves around calls whose clobber mask leaves them alone.
- **Virtual-register path (`vmir/`)**: A function is first selected into a machine IR with virtual registers, which is allocated over the main and, where allowed, the shadow registers. Functions that it does not support, or where it costs more, use the direct MIR-to-LIR code generator. Both emit the same typed LIR.
  - After coloring, the size-oriented block layout treats a jump containing only coalesced copies as a possible path to a join. On otherwise tied, unhinted conditional edges it prefers to lay out the other arm first while the join still has multiple incoming paths. Copies across banks and explicit exchanges still count as instructions.
  - To assess VMIR independently of the adoption heuristic, compare the main-bank-only allocation with direct codegen first. Use the same prepared function, callee summaries, clobber masks and optimization goal for each pair. Include small functions normally skipped by the probe and report unsupported functions separately. Compare encoded bytes and loop-weighted T-states after peepholes and branch relaxation. These estimates do not establish runtime parity or final overlay fit. Verify behavior and linked sizes separately with the fallback disabled.
  - To isolate the benefit of shadow registers, keep VMIR fixed and compare main-only with shadow-enabled allocation. An allocation can change even when no exchange survives. Account for block and edge exchanges, spills, and any additional ISR saves before attributing a speed difference to the extra registers.
- **Typed LIR Emission (`lir/builder.rs`, `lir/effects.rs`)**:
  - Codegen constructs typed `LirInst` / `LirLine` streams directly (carrying `@uses`/`@live` register sets and inline-asm/volatile region markers); generated instructions are never formatted and reparsed.
  - `LirInst::effects()` (`lir/effects.rs`) is the single source of truth for peephole liveness, stack/memory barriers, superoptimizer liveness, outliner footprints, jump-table checks, WCET invalidation, and final stack analysis.

---

## 6. Layer 4: Parallel Peephole Optimization, Outlining & Branch Relaxation

Backends run per-function peephole passes in parallel over `aun-ir::lir_opt`'s shared $O(1)$ `LabelIndex` / `IndexedView` and content-addressed L2 cache (`run_parallel_fn_peephole` / `run_parallel_text_peephole_cached_with_key`). As the deepest example, `crates/aun-z80/src/peephole/` precomputes whole-module callee summaries (`compute_module_callee_summaries` and `compute_callee_entry_dead_regs`) once in linear time before dispatching per-function peephole (with `fn_cache` disk caching) across worker threads. Each Z80 function runs up to 24 fixed-point iterations over modular typed passes:

1. **`local::run_pass`**: Z80 local idioms (`ld r, r`, `cp 0` -> `or a`, `ld a, 0` -> `xor a`, `inc/dec (ix+d)`, `inc/dec (hl)`, `call f; ret` -> `jp f`).
2. **`reg_cache::eliminate_redundant_reg_reloads`**: CFG-aware `RegCache` tracking `(0xXXXX)` and `(ix + d)` across forward-DAG edges via predecessor intersection.
3. **`spill` & `hal_cleanups`**: Dead private/single-block scratch DCE, `BC` & LIFO `PUSH/POP` spill promotion, `IY`/`IX` cursor demotion to `HL` (including `push hl; call; pop hl` when smaller), loop-invariant private-RAM byte hoisting, and outer-loop `IX`/`IY` cursor preservation.
4. **`loop_hl` / `loop_ldir` / `pair_copy`**: Keeps `ldir`/`ldi` row cursors in `HL`, hoists invariant counts, and eliminates redundant unbias/rebias joins.
5. **`cfg::optimize_cfg`**: Typed tail merging, pure-return branch rewriting, unreachable-block removal, identical-block deduplication, label stripping, branch inversion, and JP threading.

After per-function peephole, whole-blob LIR passes run in order:
1. **`jumptable::compress_jump_tables`**: Dense compare chains -> jump tables.
2. **`outliner::outline_lir`**: Extracts repeated non-loop straight-line sequences into `__aun_out_<n>` helpers (including parameterized immediate hoisting).
3. **`outliner::merge_shared_tails`**: Linear-time cross-jumping of shared `>= 5`-byte suffixes outside hot loops.
4. **`superopt::optimize_lir`**: Exhaustively verified 2–4 instruction register-only window superoptimizer (checked against the reference Z80 emulator semantics).
5. **`relax_jp_to_jr`**: Exact fixed-point `JP -> JR` relaxation using `LirInst::byte_len()`.

---

## 7. Layer 5: Linker, Target Assemblers & Tooling

- **Shared ELF32 Linker & Image Converters (`crates/aun-link`)**: Handles post-WPO `ET_REL`/`ET_EXEC` linking and target packaging (`.bin`, `.ihx`, `.nes`, `.pce`, `.sfc`, `.spc`, `.md`, `.x`, `.com`, `.uf2`, `.sym`).
- **Relocatable SDASZ80 Emitter (`crates/aun-z80/src/sdasz80.rs`, `--format sdasz80`)**: Emits SDCC `--sdcccall(1)`-compatible `.s` modules directly from relaxed typed `LirItem`s.
- **Built-in Assemblers**: Self-contained two-pass assemblers (sharing lexing, expressions, and segments through `aun-asm-core`) for Z80, MCS-51, 6502, 65C816, SPC700, M68K, i8086, Thumb-2 ARM (`aun-arm`, including `.balign 4` 32-bit hot-loop alignment with 16-bit `0xBF00` NOP padding), and direct binary emission for WebAssembly (`aun-wasm`).
- **Host IR Interpreter (`crates/aun-interp`)**: Executes `IrProgram` in a flat virtual byte address space for `aun test` and translation validation.
- **LSP & CLI (`crates/aun-lsp`, `crates/aun-cli`)**: Provides IDE diagnostics/navigation (`aun lsp`) and CLI subcommands (`aun build`, `aun test`, `aun inspect`, `aun cache`, `aun guide`, `aun explain`, with per-command `--help`).
