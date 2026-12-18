# Contributing to `aun`

This document defines the architectural conventions and code quality rules for developing the `aun` compiler toolchain.

## 1. IR-First Optimization Layering

Even when a performance or code-size issue is reported for a specific target ISA (e.g., ARM Cortex-M33, Z80, WASM, pi32v2), **place every target-independent optimization in `aun-ir` rather than in a backend's codegen or peephole pass**.

### Where an optimization belongs

| Layer | What belongs here | Examples |
| --- | --- | --- |
| **`aun-ir` (Middle-End MIR)** | Any transformation expressible on SSA/CFG/IR values, types, ranges, loops, memory addresses, or call graphs — even if only one target originally reported the need. | Constant folding, VRP / known-bits narrowing, shift-pair folding, LICM, GVN, OSR / cluster OSR, loop rotation & countdown conversion, BB emit ordering, cross-block register allocation (`aun_ir::regalloc`), inlining, `Select`/`Clamp`/`AddCarry` recognition. |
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
   - Prefer fixing the root cause in `aun-ir` or backend instruction selection over adding another assembly-text rewrite rule.

## 2. Scalability, Parallelism & Backend Guardrails

Every backend must use the shared target-independent primitives in `aun-ir` so superlinear scans, monolithic peepholes, and redundant probe/emit synthesis cannot creep into any ISA:

- **Per-function parallel peepholes & $O(1)$ label lookup (`aun_ir::lir_opt`)**:
  - Run backend peephole pipelines per function via `aun_ir::lir_opt::run_parallel_fn_peephole` (typed LIR) or `aun_ir::lir_opt::run_parallel_text_peephole` (assembly text). These automatically guarantee canonical ordering, `--jobs` determinism, and accurate per-stream `(lines, fns)` `--timings`.
  - Never linearly scan a multi-function stream to resolve branch/call targets (`lines.iter().position(...)`). Build an `aun_ir::lir_opt::LabelIndex` or `IndexedView` once in $O(N)$ for $O(1)$ lookups and called-target filtering.
- **Two-stage overlay/multi-space synthesis (`aun_ir::blob_synth`)**:
  - Keep address-independent LIR synthesis separate from address-dependent assembly (`origin` / resolved symbol tables), cache synthesized blobs in `aun_ir::blob_synth::BlobSynthCache`, and schedule HSM overlay waves via `aun_ir::blob_synth::partition_hsm_depth_waves`.
- **Deterministic parallelism (`aun_ir::parallel`)**:
  - Always use `aun_ir::parallel::{par_map_indexed, par_map_into, par_for_each_mut_vec}` so `--jobs 1` and `--jobs N` produce bit-for-bit identical outputs and nested workers never oversubscribe.

## 3. Code Style & Pre-Commit Checks

All commits must pass the repository's pre-commit checks:

- **File length limit**: Every `.rs` source file must be **`<= 2500` lines**. Split large modules cleanly by responsibility rather than letting a single file grow past the cap.
- **Formatting**: `cargo fmt --all -- --check` must pass with zero diffs.
- **Linting**: `cargo clippy --workspace --all-targets -- -D warnings` must pass with zero warnings.
- **Tests**: Run unit and end-to-end tests for affected crates (and `aun-ir` whenever touching the middle-end pipeline).

## 4. Architecture Reference

For an overview of the 5-layer compiler pipeline (`Frontend -> HIR/MIR -> Uchiguri Layout -> Backend -> Assembler/Linker`), see [docs/internals.md](docs/internals.md).
