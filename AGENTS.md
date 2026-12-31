# Agent Guidelines for `aun`

This file is the single source of truth for architectural judgment, language-specification governance, compiler layering, and code quality rules in the `aun` workspace.

## Workspace Map

- **Frontend & Tooling**: `crates/aun-front` (lexer, parser, type/bank/borrow/HSM checker, MIR lowering), `crates/aun-lsp`, `crates/aun-cli`, `crates/aun-interp`, `crates/aun-link`, `crates/aun-asm-core` (shared parts of the built-in assemblers).
- **Middle-End**: `crates/aun-ir` (shared MIR, SSA passes, loop optimizations, inlining, call graph, *Uchiguri* primitives, `PreparedIr` pipeline).
- **Backends**: `aun-z80`, `aun-mcs51`, `aun-6502`, `aun-65816`, `aun-spc700`, `aun-m68k`, `aun-i8086`, `aun-arm`, `aun-aarch64`, `aun-pi32v2`, `aun-wasm`.
- **Key Docs**: [docs/internals.md](docs/internals.md) (5-layer pipeline), [docs/language-reference.md](docs/language-reference.md), [docs/target-and-memory.md](docs/target-and-memory.md), [docs/design-spec.md](docs/design-spec.md), and per-ISA `docs/*-backend.md`.
- **Benchmark Repos**: Directories under `bench/` (e.g., `bench/bbb88`, `bench/mdxnt`) are separate Git repositories; never mix commits or confuse application workarounds with compiler design.

---

## 1. Governance: Language Spec Changes & Issue Triage

### 1.1 Always Obtain Explicit User Approval for Language Specification Changes

**Never change the `aun` language specification unilaterally.** Always present the proposed change, rationale, trade-offs, and alternatives to the user and obtain explicit approval before editing compiler code or docs whenever a change affects:

- Surface syntax, grammar, keywords, or operator precedence.
- Type system rules, integer/pointer semantics, borrow checking, bank/DI static safety rules, or HSM (`machine` / `state` / `transit`) semantics.
- Attributes (`#[...]`), `target` / `bank_group` / `interrupt_controller` / `on_swap` DSL syntax or semantics, or built-in intrinsics.
- Calling convention / ABI / FFI (`extern "asm"`, `asm!`, `#[export_name]`, generated C headers) contracts.
- Diagnostic error-code contracts (`docs/rules/*.md`) or user-facing CLI flags / manifest formats.

### 1.2 Critically Evaluate GitHub Issues & External Requests (Never Overfit)

**Do not treat GitHub Issues, PR comments, or benchmark reports as blind implementation prompts.** An issue describes a *symptom or request*, not an unconditional design decision. Before writing code, evaluate all three questions independently:

1. **Ownership — Should `aun` solve this at all?**
   - Decide whether the problem genuinely belongs in the compiler or is better solved in application code (algorithm/data-structure design, HAL layout, or targeted inline `asm!` in projects such as `bbb88` or `mdxnt`).
2. **Architectural Health — Is the proposed fix the best design for `aun`?**
   - Reject ad-hoc patches that violate compiler layering or mask a root cause in MIR, register allocation, or instruction selection behind another peephole rule.
3. **Generality — Does this avoid workload overfitting?**
   - **Never add benchmark- or app-specific matchers to the compiler** (e.g., fixed multi-instruction windows, magic strides/bit-planes, or specialized kernels that only recognize one application's Bresenham or graphics loop).
   - Compiler optimizations must express general algebraic, CFG, dataflow, register-allocation, or ISA-encoding principles that benefit arbitrary `aun` programs.

If a requested change fails any of these checks, **do not implement it as requested**. Explain why it is unhealthy or overfitted for `aun`, and propose either a general root-cause fix or an application-side alternative for the user to decide.

---

## 2. IR-First Optimization Layering

Even when a performance or code-size issue is reported for a specific target ISA (e.g., ARM Cortex-M33, Z80, WASM, pi32v2), **place every target-independent optimization in `aun-ir` rather than in a backend's codegen or peephole pass**.

### Where an optimization belongs

| Layer | What belongs here | Examples |
| --- | --- | --- |
| **`aun-ir` (Middle-End MIR)** | Any transformation expressible on SSA/CFG/IR values, types, ranges, loops, memory addresses, or call graphs — even if only one target originally reported the need. | Constant folding, VRP / known-bits narrowing, shift-pair folding, LICM, GVN, OSR / cluster OSR, loop rotation & countdown conversion, BB emit ordering, cross-block register allocation (`aun_ir::regalloc`), inlining, `Select`/`Clamp` recognition. |
| **Backend `codegen` (`aun-<isa>`)** | Instruction selection, calling convention / ABI lowering, target-specific register file constraints, addressing-mode selection, and lowering of optional MIR intrinsics. | Thumb-2 `movw`/`movt` CSE, `r12` global base caching, `it`/`ite` predication, Z80 IX/IY vs HL trade-offs, ARM `smulwb`/`smlawb` selection. |
| **Backend `peephole*.rs`** | **Strictly local**, ISA-encoding-level cleanups that cannot be expressed cleanly in MIR or during instruction selection. | Eliminating back-to-back `mov` ping-pong, fusing adjacent instructions into an ISA-specific encoding (`lsl`+`add`, `asr`+`ssat`, `pkhbt`), immediate store-to-reload cleanup. |

### Concrete rules

1. **Ask "Can this live in `aun-ir`?" first.**
   - If the pattern depends only on IR semantics (CFG, dominance, loop invariants, integer ranges, induction variables, algebraic identities, BB layout), implement it in `aun-ir` so all backends benefit automatically.
2. **Use `TargetOptProfile` + portable fallback lowering for target-parameterized MIR passes.**
   - Every target declares its capabilities explicitly in `TargetArch::opt_profile` (`crates/aun-ir/src/pipeline.rs`) without wildcard (`_ =>`) arms.
   - When introducing a new MIR optimization or IR instruction that only some backends lower natively, provide a portable fallback lowering in `aun-ir::pipeline` (as done for `has_hw_bcd` and `has_native_saturating`) or parameterize the pass by target properties (e.g., `max_disp: u32`).
3. **Do not reconstruct multi-BB CFGs, loops, or liveness in assembly `peephole*.rs` passes.**
   - If an optimization needs CFG dominance, loop hoisting, loop rotation, or cross-block liveness, it belongs in `aun-ir` (or `aun_ir::regalloc`), not on assembly text.
4. **Keep backend peepholes small and local.**
   - Prefer fixing the root cause in `aun-ir`, register allocation, or instruction selection over adding another assembly rewrite rule.

---

## 3. Scalability, Parallelism & Backend Guardrails

Every backend must use the shared target-independent primitives in `aun-ir` so superlinear scans, monolithic peepholes, and redundant probe/emit synthesis cannot creep into any ISA:

- **Per-function parallel peepholes & $O(1)$ label lookup (`aun_ir::lir_opt`)**:
  - Run backend peephole pipelines per function via `aun_ir::lir_opt::run_parallel_fn_peephole` (typed LIR) or `aun_ir::lir_opt::run_parallel_text_peephole` (assembly text). These automatically guarantee canonical ordering, `--jobs` determinism, and accurate per-stream `(lines, fns)` `--timings`.
  - Never linearly scan a multi-function stream to resolve branch/call targets (`lines.iter().position(...)`). Build an `aun_ir::lir_opt::LabelIndex` or `IndexedView` once in $O(N)$ for $O(1)$ lookups and called-target filtering.
- **Two-stage overlay/multi-space synthesis (`aun_ir::blob_synth`)**:
  - Keep address-independent LIR synthesis separate from address-dependent assembly (`origin` / resolved symbol tables), cache synthesized blobs in `aun_ir::blob_synth::BlobSynthCache`, and schedule HSM overlay waves via `aun_ir::blob_synth::partition_hsm_depth_waves`.
- **Deterministic parallelism (`aun_ir::parallel`)**:
  - Always use `aun_ir::parallel::{par_map_indexed, par_map_into, par_for_each_mut_vec}` so `--jobs 1` and `--jobs N` produce bit-for-bit identical outputs and nested workers never oversubscribe.
- **Time complexity ($O(N)$ / $O(N \log N)$ per pass)**:
  - Keep per-function analyses and rewrites linear or $O(N \log N)$ with bounded constant iterations. Never rebuild CFG, liveness, `rule_view`, or linear scans inside an inner loop over instructions or basic blocks ($O(N^2)$).
  - Use worklists or change-set tracking with an explicit maximum iteration cap on every fixed-point loop (dataflow, optimization, inlining, register allocation).
- **Space complexity & dense matrix bounds**:
  - Prefer sparse representations (adjacency lists, sorted `Vec`, compact maps) over dense $O(N^2)$ matrices (such as $V \times V$ interference bitsets) whenever $N$ can grow dynamically across rewrite passes.
  - Whenever a dense representation is used, enforce an explicit hard element/memory budget (e.g., `MAX_VREGS` / node cap) that fails fast with an error rather than allocating unbounded memory.
- **Termination & bounded growth for iterative rewrites**:
  - Iterative rewrite loops (spill rewriting, CFG transforms, inlining, specialization) must enforce both a non-re-rewritable invariant (e.g., marking tiny spill temporaries `unspillable`) and an explicit node/instruction growth cap so exponential IR blowup and OOM are structurally impossible.

---

## 4. File Length Limit (2,500 Lines), Module Structure & Anti-Bypass Rules

### Why the 2,500-line hard limit exists

Every `.rs` source file MUST stay **`<= 2500` lines**. Oversized files consume excessive agent context, trigger premature context compaction, and degrade reasoning accuracy. When your primary task is complete and `.githooks/pre-commit` rejects an oversized file, shift intentionally into a clean refactoring pass while the file's context is still warm and finish the split properly before committing.

### Forbidden bypasses (do NOT do these)

- **No mechanical suffix/overflow filenames**: Never create files such as `*_ext.rs`, `*_ext2.rs`, `*_part2.rs`, `part2.rs`, `*_extra.rs`, `*_more.rs`, `*_2.rs`, or issue-numbered files such as `*_742.rs` / `issue123.rs` (newly added files matching these patterns are rejected by `.githooks/pre-commit`).
- **No parking helpers in unrelated files**: Never dump functions or passes into another module solely because that file has spare lines below 2,500.

### Required refactoring order when a file exceeds 2,500 lines

1. **Extract tests first**: If the file contains a `#[cfg(test)]` block, move unit tests into a sibling or submodule `tests.rs` (or a topic-named `tests/` directory, never `part2.rs`).
2. **Split by domain responsibility**: Convert `<module>.rs` into `<module>/mod.rs` and extract cohesive submodules named after what they own (e.g., `analysis.rs`, `lowering.rs`, `encoding.rs`, `frame.rs`, `validation.rs`).
3. **Hoist or fix root causes (for backend peepholes)**: Before splitting an oversized `peephole*.rs` file, verify against Section 2 whether CFG, loop, range, or IR-level logic should be hoisted to `aun-ir` or resolved in register allocation / instruction selection instead.

---

## 5. Verification & Pre-Commit Checks

This repository configures `core.hooksPath = .githooks`. Never bypass `.githooks/pre-commit` with `--no-verify`. All commits must pass:

- **File length & naming checks**: Every staged `.rs` file `<= 2500` lines, and no newly added mechanical overflow/issue-numbered filenames (Section 4).
- **Formatting**: `cargo fmt --all -- --check` (Rust edition 2024) with zero diffs.
- **Linting**: `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings.
- **Tests**: Run unit and end-to-end tests for all affected crates (and `cargo test -p aun-ir` whenever touching the middle-end pipeline).
