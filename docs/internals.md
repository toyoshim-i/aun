---
id: internals
title: Aun Compiler Internals
summary: Workspace crate graph and 5-layer compilation pipeline implementation notes.
category: guide
---
# Aun Compiler Internals

This document describes the internal architecture of the **Aun** (`aun`) compiler toolchain: its 5-layer compilation and optimization pipeline, its target-independent frontend (`aun-front`), MIR optimizer (`aun-ir`), host interpreter (`aun-interp`), shared ELF32 linker (`aun-link`), and detailed backend walkthrough (using `aun-z80` as the reference backend; see the individual backend guides for `aun-mcs51`, `aun-6502`, `aun-65816`, `aun-spc700`, `aun-m68k`, `aun-i8086`, `aun-arm`, `aun-aarch64`, and `aun-pi32v2`).

---

## 1. Pipeline Overview (5-Layer Architecture)

```mermaid
flowchart LR
    SRC[".aun Source"] --> L1["Layer 1: aun-front\nLex, Parse, Type/Borrow/Bank/DI Check,\nShort-Circuit Lowering"]
    L1 --> IR["aun-ir\nTarget-Independent IR"]
    IR --> INTERP["aun-interp\nHost Test Runner + Translation Validation"]
    IR --> L2["Layer 2: aun-ir\nDomTree/Loops/Verifier + Pruned SSA\n(SCCP, GVN, LICM, OSR, CFG/Local Opt)"]
    L2 --> AN["ProgramAnalysis\n(Single-Pass Z80 Facts + RegMask IPRA)"]
    AN --> L3["Layer 3: aun-z80\nUchiguri Static RAM Overlay +\nWPO-ABI + RegAlloc (IX/B/C/BC) + Z80 Codegen"]
    L3 --> L4["Layer 4: aun-z80::peephole + lir\nRegCache, Dead Store DCE, BC & LIFO PUSH/POP Spills,\nJump Tables, LIR Outliner, JP->JR"]
    L4 --> L5A["Layer 5a: aun-z80::asm\nTwo-Pass Z80 Assembler & Linker\n(.bin / .asm / .sym / ovl_*.bin)"]
    L4 --> L5B["Layer 5b: aun-z80::sdasz80\nRelocatable SDASZ80 Emitter\n(--format sdasz80 -> .s / .rel)"]
```

| Layer | Crate / Module | Input -> Output | Core Responsibilities |
|---|---|---|---|
| **1. Frontend** | `crates/aun-front/src/{lexer,parser,ast,diag}.rs`, `check/{mod,items,stmt,expr,tests}.rs` | `.aun` -> `IrProgram` | Lexing, recursive-descent parsing, strict-width typing, second-class borrow/aliasing checks, bank/DI safety, state machine transition verification, direct short-circuit `&&`/`||`/`!` CFG lowering (`lower_cond`). |
| **2. MIR & SSA Passes** | `crates/aun-ir/src/{lib,cfg,verify,ssa,sccp,gvn,licm,osr,opt}.rs` | `IrProgram` -> `IrProgram` | Cooper-Harvey-Kennedy Dominator Tree + Natural Loops (`cfg.rs`), SSA/CFG MIR Verifier (`verify.rs`), Pruned SSA `mem2reg` + critical-edge `destruct_ssa` (`ssa.rs`), Wegman-Zadeck SCCP (`sccp.rs`), Dominator-Tree GVN/CSE (`gvn.rs`), Preheader LICM (`licm.rs`), Induction-Variable OSR (`osr.rs`), and fixed-point CFG/local/DCE optimization (`opt.rs`). |
| **3. Allocation & Codegen** | `crates/aun-z80/src/{analysis,regalloc,uchiguri}.rs`, `codegen/{mod,func,inst,binop,runtime}.rs` | `IrProgram` -> `LirEmission` + `RamLayout` | Single-pass `ProgramAnalysis`, multi-local interval coloring (`B`/`C`/`BC`) + bottom-up `RegMask` IPRA (`regalloc.rs`), *Uchiguri* call-graph static RAM overlay, ISR isolation, static stack depth verification, WPO-ABI (`A`/`HL`, `E`/`DE`), `IX` reference-param promotion, shared `__aun_mul_{a,hl}_<K>` helpers, check elimination (`--release`). |
| **4. Peephole, LIR & Compression** | `crates/aun-z80/src/peephole/{mod,reg_cache,spill,local,cfg,tests}.rs`, `{lir,jumptable,outliner}.rs` | `LirEmission` -> relaxed `Vec<LirItem>` | Local Z80 idioms, CFG-aware `RegCache`, dead private/single-block scratch DCE, `BC` & LIFO-nested `PUSH/POP` spill promotion, `ret`-tail merging, jump threading, typed Z80 LIR (`lir.rs`), dense jump-table compression (`jumptable.rs`), LIR machine outliner (`outliner.rs`), and exact fixed-point `JP -> JR` relaxation. |
| **5. Emission & Linking** | `crates/aun-z80/src/{asm,sdasz80,lib}.rs` | `Vec<LirItem>` / Z80 ASM -> `.bin` / `.s` | Built-in Zilog+SDASZ80 two-pass assembler, T-state accounting, multi-binary `#[overlay(Slot)]` linking, or typed-LIR relocatable SDCC `--sdcccall(1)` SDASZ80 `.s` emission (`--format sdasz80`). |
| **Host Interpreter & Formal Checks** | `crates/aun-interp/src/lib.rs` | `IrProgram` -> Test & Equivalence Results | Flat virtual memory execution of `#[test]` / `#[should_panic(...)]`, end-to-end Translation Validation across SSA/opt stages, and exhaustive 8-bit equivalence proofs for SCCP, GVN, and OSR. |

---

## 2. Layer 1: Frontend (`crates/aun-front`)

- **Lexing & Parsing** (`lexer.rs`, `parser.rs`, `ast.rs`):
  - Parses Aun's Rust-like syntax plus hardware-first declarations: `target`, `machine` (with `on <State>` methods and `#[dispatch(patchable)]`), `extern "asm"` with explicit register bindings (`in A`, `in HL`, `clobbers(...)`), `with bank(...)`, `#[interrupt(...)]`, `#[overlay(...)]`, `#[layout(align(N))]` (TODO(#103): `soa`), `const`, and `static mut`.
- **3-Pass Semantic Analysis & Lowering** (`check/{mod,items,stmt,expr,tests}.rs`):
  - **Declarations**: Resolves `target` memory/bank/stack/interrupt specs, structs/enums, state machines, `extern "asm"` signatures, scalar `const`s vs. ROM `const` aggregates (`[T; N]` / structs lowered to `IrGlobal { in_rom: true }` with 0 RAM), `static` RAM globals, and functions.
  - **Strict Typing & Coercion**: Rejects implicit integer widening/narrowing (`as` required); allows implicit `&mut T -> &T` coercion at function call sites.
  - **Second-Class Borrow & Aliasing Checker**: Ensures `&T` / `&mut T` cannot escape into structs, globals, or return values, and rejects overlapping mutable borrows while permitting disjoint struct fields.
  - **Bank & Interrupt Safety**: Verifies `requires(bank(...))` and `requires(di)` across `with bank(...)` scopes and `#[interrupt]` ISRs.
  - **Direct Short-Circuit Lowering (`lower_cond`)**: Lowers `&&`, `||`, and `!` inside `if` and `while` conditions directly into `Terminator::Branch` edges, avoiding temporary boolean locals and materialization code.
  - **Intrinsics**: Lowers `io_in`, `io_out`, `mem_read_u8`, `mem_read_u16`, `addr_of`, `is_state!`, `assert!`, and `asm!`.

---

## 3. Layer 2: Middle-End IR & MIR Optimizer (`crates/aun-ir`)

### IR Representation (`crates/aun-ir/src/lib.rs`)
- `IrProgram` holds `target`, `structs`, `machines`, `globals` (`in_rom`, `soa`, `align`, `space`, `init`), `externs`, `functions`, and interned source `sites: Vec<Span>`.
- Target architecture and CPU variant resolution (`TargetCpu::parse` / `TargetDef::resolved_cpu`, supporting `z80`, `mcs51` / `mcs51(ch559)`, and `mos6502` / `mos6502(rp2a03)`) and the 16-bit address-model `DataLayout` (`pointer_bytes = 2`, `slice_bytes = 4`) are centralized in `aun-ir`; unknown or deprecated target ISAs are rejected.
- Post-WPO linking and ELF32 (`ET_REL`/`ET_EXEC`) interchange live in `crates/aun-link`, which also provides the `.bin`, `.ihx`, `.nes`, and `.sym` format converters shared by `aun-z80`, `aun-mcs51`, and `aun-6502`.
- `IrFunction` is a CFG of `BasicBlock`s (`Vec<IrInst>` + `Terminator::{Unreachable, Return, Goto, Branch}`).
- Safety metadata (`ArithMode::{Checked, Wrapping, Saturating}`, `AssertKind::{User, Range, Bounds}`, `site_id`, array `len`, pool `capacity`) is embedded directly on instructions so debug/release check elimination is a clean codegen switch.

### Fixed-Point MIR Optimizer & Target Policy (`crates/aun-ir/src/opt.rs`, `inline.rs`)
Backends supply their own `OptConfig` (including `InlinePolicy` thresholds and target-biased pass toggles) via `z80_opt_config()` / `mcs51_opt_config()` and run a unified staged preparation pipeline (`prepare_z80_mir` / `prepare_mcs51_mir`: check retention -> common MIR optimization -> disabled-assert stripping -> target MIR preparation -> MIR verification) shared across all output formats. `optimize_program` runs up to 8 fixed-point iterations per function before *Uchiguri* and backend codegen:

1. **`fold_constants`**: Folds `UnOp::Not` on `ConstBool`, `Cast` on `ConstInt`, and `BinOp` (comparisons, bitwise ops, and wrapping `Add`/`Sub`) on `ConstInt` pairs with exact integer-width truncation.
2. **`simplify_cfg`**:
   - Folds constant `Branch(ConstBool)` and identical-target `Branch(t, t)` into `Goto`.
   - Threads empty `Goto` trampoline blocks with cycle guards.
   - Prunes unreachable blocks via BFS from entry block `0`.
   - Merges single-predecessor `Goto` chains (`A -> B` when `in_deg(B) == 1 && B != entry`), exposing intra-BB forwarding and CSE across former block boundaries.
3. **`forward_and_coalesce_locals`**:
   - Intra-BB `StoreLocal -> LoadLocal` forwarding and dead same-BB overwrite removal for non-address-taken locals.
   - **Unbounded liveness-verified copy coalescing**: Rewrites single-read temporary locals (`__if_tmp -> dst`) directly in MIR in an unbounded inner loop after verifying via backward CFG liveness that no `StoreLocal(tmp, ...)` can execute while `dst` is live.
   - **Tail-return forwarding & dead-store-before-return**: Forwards tail blocks `[v = LoadLocal(tmp); Return(Some(v))]` directly into predecessor `StoreLocal(tmp, val); Goto(bb)` sites as `Return(Some(val))`, and removes dead non-escaping `StoreLocal` writes before `Return`.
4. **`dce`**: Eliminates side-effect-free SSA instructions with 0 uses (preserving trapping `Checked` arithmetic, `Div`/`Rem`, `IndexAddr`, `Call`, `ExternCall`, `PortIn`, and `Pool*` operations).

---

## 4. Layer 3: Shared Analysis, *Uchiguri* Allocator & Z80 Codegen (`crates/aun-z80`)

### Single-Pass Whole-Program Analysis (`crates/aun-z80/src/analysis.rs`)
- `ProgramAnalysis::analyze` computes per-function `FnAnalysis` (`is_leaf`, `has_inline_asm`, `uses_reg_param1`, `ix_param_slot`, `reg_c_slot`, `escaped_locals`, `val_sizes`, `fused_cmp_dsts`) plus whole-program `fn_clobbers_c` and `any_nonleaf_uses_ix` once after Layer 2 (`aun-ir::opt`), breaking any circular dependency between `uchiguri` and `codegen`.

### *Uchiguri* Static RAM Overlay (`crates/aun-z80/src/uchiguri.rs`)
Because the Z80 has no cheap stack-frame addressing (`(ix+d)` is 3 bytes / 19 T-states), Aun places non-reentrant function frames in static RAM overlaid by the static call graph:

- **Global Placement**: ROM `const` aggregates (`in_rom: true`) occupy 0 RAM; banked globals are placed within their declared `bank_group` bounds; unbanked globals are packed sequentially from `ram_base` (automatically shifted out of switchable bank windows if needed).
- **Intra-Function Coloring**:
  - `color_fn_locals`: Non-escaping locals (and eligible 0-cost register-passed params after their last use) are byte-range interval-colored across flattened instruction positions (conservatively extended across loop back-edges). Locals promoted to `IX` or `C` allocate 0 RAM.
  - `color_fn_scratch`: Byte-packed (1 B vs. 2 B) interval coloring for single-block SSA values (shared across all blocks and exported as `fn_sb_scratch_ranges`), plus dedicated slots for cross-block SSA values. Always-folded constants/addresses, aliased local/`IX`/`C` loads, and fused compare-branches allocate 0 scratch bytes.
- **Call-Graph Overlay & ISR Isolation**:
  - Bottom-up DFS computes `fn_overlay_offset[u] = max(child_end)` so sibling functions share the exact same RAM addresses; non-`#[reentrant]` recursion is rejected at compile time.
  - ISR-reachable functions are placed strictly above `main_end` (zero RAM overlap with main-thread code); non-`#[reentrant]` functions reachable from both `main` and an `#[interrupt]` ISR are rejected.
  - Stack usage comes only from the final typed code (`stack_depth.rs`), including pushes/pops, SP changes, nested call return addresses, outlined helpers and C entry wrappers. The separate IR/codegen estimate and outliner stack surcharge have been removed. `max_stack_bytes` is optional: recursion, opaque instructions, unknown indirect/absolute targets, SP assignments or unavailable external bodies leave it unknown instead of substituting an estimate. Known function bounds and the known contribution are reported separately from unresolved symbols/reasons; a partial contribution is never a whole-program upper bound. A known contribution above a declared stack budget is rejected, while an unknown full bound leaves the budget explicitly unverified and produces a warning. RAM allocation computes no stack values. Recursion budgets, runtime enforcement and profiling remain follow-up #130.

### WPO-ABI, Register Promotion & Codegen (`crates/aun-z80/src/codegen/{mod,func,inst,binop,runtime}.rs`)
- **Calling Convention (WPO-ABI)**:
  - Parameter 0: `A` (1 B) or `HL` (2 B).
  - Parameter 1 (regular functions): `E` (1 B) or `DE` (2 B).
  - Remaining parameters: written directly into the callee's *Uchiguri* parameter slots.
  - Return value: `A` (1 B) or `HL` (2 B).
- **Register Promotion**:
  - **`IX` Reference-Parameter Promotion** (`detect_ix_param`): Promotes a `&T`/`&mut T` param 0 or 1 to `IX`, lowering struct field accesses to `(ix + d)` and lazy same-block `ix_val_loads` (direct `add/sub/and/or/xor/cp (ix + d)` and 16-bit `ld e,(ix+d); ld d,(ix+d+1)`). Callee-saved (`push ix`/`pop ix`) whenever non-leaf, `pub`, or any non-leaf function uses `IX`.
  - **`C` Hot-Local Allocator** (`compute_reg_c_slot`) + **WPO `clobbers_c`** (`compute_fn_clobbers_c`): Promotes the hottest eligible 1-byte non-escaping local per function to register `C` (0 RAM, 1-byte `ld a, c` / `cp c` / `add a, c` / `inc c` / `dec c`). Whole-program call-graph analysis (honoring `extern "asm"` `clobbers`) skips `push bc`/`pop bc` around internal and external calls that do not clobber `C`.
- **Codegen Architecture & Optimizations**:
  - Stateful `EmitCtx<'a>` and `EmitGlobalEnv<'a>` split across `func.rs` (block ordering & terminators), `inst.rs` (instruction lowering), `binop.rs` (ALU & fused compare-branches), and `runtime.rs` (dispatch/bank/mul helpers).
  - Codegen constructs instructions and data directly through typed builders (`lir/builder.rs`) and appends them to `LirEmission`; generated instructions are never formatted and reparsed. Each `LirLine` carries a `LirItem`, typed `@uses`/`@live` register sets, typed inline-assembly/volatile boundaries, and assembly provenance. Symbol and ABI register names remain strings at their respective boundaries. Only explicit user inline assembly and target-defined interrupt-controller snippets enter through the assembly parser and may remain `Raw`. Deferred cold stubs also remain typed. The compiler passes this stream directly through peephole and into the final LIR analyses. Legacy text APIs remain compatibility wrappers. Peephole replacements also construct typed instructions and carry tail-jump annotations directly; production output buffers reject string instructions. The built-in assembler consumes typed generated instructions directly, including packed chunks and startup helpers; only external `.s` modules and opaque inline assembly use its text parser. The listing and assembler input come from the same typed segments. WCET consumes the same typed resident/overlay inputs and uses shared instruction effects for register invalidation; text entry points remain compatibility wrappers. Instruction effects are shared as described below.
  - Dominance-preserving greedy fallthrough BB layout (`compute_bb_order`).
  - Fused compare-branch (`emit_fused_cmp_branch`) with Z80 idioms (`or a`, `ld a, h; or l`, `bit 7`, signed 8-bit `x > 0` via `dec a; cp 0x7F`, unsigned `x > C` via `cp C+1`).
  - ROM `AddrGlobal` / `FieldAddr` / constant-index `IndexAddr` folding (`ld de, #(SYM + off)`).
  - Same-BB `IndexAddr` CSE (`IndexKey::RegC | IndexKey::Mem(addr, size)`) and 16-bit constant shift CSE.
  - Shared `__aun_mul_a_<K>` / `__aun_mul_hl_<K>` outlined helpers for repeated non-power-of-two struct strides (`k >= 5`, count >= 2).
  - `CompileOptions` (`--release` / `--checks=bounds,transition,overflow,bank,assert,range`) strips disabled bounds, handle, overflow, transition, user `assert!`, and range checks (after VRP) plus `_tmask` tables and `__aun_panic`.

---

## 5. Layer 4: Z80 Peephole Optimizer & Typed LIR (`crates/aun-z80/src/peephole/`, `lir.rs`)

`optimize_lir_full` keeps a typed `LirLine` stream from codegen through all peephole passes; the public text API is an ingress/egress adapter. It iterates up to 10 passes until convergence across modular passes (`local`, `reg_cache`, `spill`, `cfg`), consuming `fn_private_ranges`, `fn_sb_scratch_ranges`, and `no_bc_fns`:

1. **`local::run_pass`**: Local Z80 idioms (`ld r, r` removal, `cp 0` -> `or a`, flag-dead `ld a, 0` -> `xor a`, `inc/dec (ix+d)` with Z-flag test fusion, zero-run `(ix+d)` clearing via `B=0` / `ld (ix+d), b`, `inc/dec (hl)`, `inc/dec c`, `call f; ret` -> `jp f`).
2. **`reg_cache::eliminate_redundant_reg_reloads`**: CFG-aware `RegCache` tracking `(0xXXXX)` in `HL`/`DE`/`A` and `(ix + d)` in `HL` across forward-DAG `_bb<N>` edges via predecessor intersection; preserves `hl_ix_disp` across writes to the current function's private RAM (`cur_private`).
3. **`spill::{eliminate_dead_scratch_stores, eliminate_dead_bb_scratch_stores}`**: Removes stores to unread private slots and backward-dead single-block scratch stores (conservative across synthetic intra-block labels and conditional branches).
4. **`spill::promote_single_block_spills_to_bc`**: Replaces single-block `ld (addr), hl` / `ld hl, (addr)` pairs with `ld b, h; ld c, l` / `ld h, b; ld l, c` in functions not using `C`/`BC` and not in `no_bc_fns`.
5. **`cfg::optimize_cfg`**: Tail merging, pure-return branch rewriting, unreachable-block removal, identical-block deduplication, label stripping, branch inversion and JP threading run on one parsed `LirLine` stream (`cfg/typed.rs`). Tail profitability uses exact `LirInst::byte_len()` and block identity uses typed instruction equality, eliminating the former text size estimator and classifier. Opaque instructions are not merged. Label references come from typed control flow, symbol/data expressions and memory effects, with token scanning confined to opaque assembly and expressions. Listing adapters retain unchanged spelling only for compatibility text APIs. Short edges and jump-table references pin duplicate blocks; JR edges are not threaded before relaxation. Branch inversion keeps a short edge only when both original edges were short and the condition is encodable; indirect jumps are excluded.
6. **Typed Z80 LIR & Exact Relaxation (`crates/aun-z80/src/lir.rs`)**: Represents Z80 instructions and data tables via strongly typed `LirItem`/`LirInst` (`Raw(String)` escape hatch for inline asm), providing exact `byte_len()` per instruction and sound fixed-point `relax_jp_to_jr` relaxation.

The local/cache/spill rules use typed operand views (`peephole/view.rs`) derived from `LirInst`. Fixed/relocatable memory, numeric immediates and IX/IY displacements are queried from operand values, rather than reparsed from spelling. The rule vocabulary provides display names, but pass inputs/outputs and operand queries are typed. Region guards and liveness annotations are typed metadata. The old text classifiers and operand parsers are removed.

`LirInst::effects()` (`lir/effects.rs`) is the shared instruction-local description for peephole liveness, stack and memory barriers, superoptimizer liveness, outliner register footprints and stack tracking, jump-table deadness checks, WCET register invalidation, and final-code stack analysis. It covers byte/address register reads and writes, the six documented flags, fixed/index/pointer-relative memory accesses with byte widths, block copies, signed SP changes, control flow, I/O and interrupt-state changes. Partial flag writers retain preserved bits through the whole-F liveness adapter. Conditional call/return stack changes are explicit; callee ABI and transitive usage remain separate. `Raw` is opaque. Memory alias queries include word/byte overlap and 16-bit wrapping, and do not assume different symbols are disjoint. Undocumented flags and refresh-register effects are outside this model, as in the existing superoptimizer. The migration retains each pass's conservative boundaries and value-sensitive transfer rules (such as `xor a` producing zero), rather than enabling new transformations. Effects follow the [Zilog Z80 CPU User Manual](https://www.zilog.com/docs/z80/um0080.pdf).

After the typed peephole, the LIR passes run in this order:

1. **`jumptable::compress_jump_tables`**: Dense compare chains -> jump tables.
2. **`outliner::outline_lir`**: Extracts repeated straight-line sequences into `__aun_out_<n>` helpers when net bytes decrease. Occurrences that differ only in immediate loads which can be hoisted to the start of the sequence (no earlier instruction in it touches their register) share one helper, with each call site keeping its own `ld r, imm` (parameterized outlining). Nothing is outlined from a loop body or from a function reachable from a loop (`loop_hot`), where the `call`/`ret` would cost 27T per iteration. Loop bodies are natural loops on the intra-function CFG: the header dominates each latch, and predecessor traversal stops at the header. Back edges to the same header are merged, independently of textual instruction order. This includes out-of-line stubs such as `__scan_cold_save_*` without letting an inner loop absorb an outer event loop. As in the MIR inliner, only outermost scheduling loops in `main` are exempt from seeding `loop_hot`; header/latch-tested computation loops stay hot even when they call external routines. This is a static heuristic, not profile-derived critical-path information.
3. **`outliner::merge_shared_tails`** (cross-jumping): When two runs ending in the same unconditional `ret` / `jp` / `jr` share an identical suffix (`>= 5` bytes), one copy becomes `jp` into the other (`{fn}_tail<N>` label), including across functions (e.g. a shared `call leave_crit; pop ix; ret` epilogue). The rewritten copy pays one `jp` (10T), so only copies outside loops and loop-hot functions are rewritten. `wcet` evaluates a jump into another unit's label as that unit's CFG re-rooted at the label.
4. **`superopt::optimize_lir`** (verified superoptimizer): Runs after jump-table compression and outlining (keeping `; @uses=` / `; @live=` annotations aligned and conservatively merged across shared tails) so site-specific liveness rewrites do not break cross-site sequence identity for the outliner. For every straight-line window of 2-4 register-only instructions, enumerates replacements of up to 2 instructions built from the window's own registers and immediates. A replacement is accepted only if it is smaller without being slower (or equally small and faster), and only after an **exhaustive** proof over every value of every register and documented flag bit either sequence reads (inputs wider than 20 bits are never rewritten), against the registers and flags live after the window. Liveness is a whole-program backward dataflow over LIR that honors the codegen `; @uses=` / `; @live=` call/ret annotations and is conservative everywhere else (unannotated calls, indirect jumps, data, inline asm). The instruction semantics are cross-checked against the reference emulator in `tests/z80_e2e.rs`. Typical wins: forwarding a scratch copy into an ALU operand (`ld d, c; ld a, 3; sub d` -> `ld a, 3; sub c`), dropping dead register copies, `ld a, b; add a, a; ld b, a` -> `sla b` when `A` and flags are dead.
5. **`relax_jp_to_jr`**.

---

## 6. Layer 5: Relocatable Emitter, Assembler & Linker

- **Relocatable SDASZ80 Emitter** (`crates/aun-z80/src/sdasz80.rs`, `--format sdasz80`):
  - Emits directly from relaxed typed `LirItem`s (`emit_sdasz80_lir`).
  - Outputs `.module`, `.optsdcc -mz80 sdcccall(1)`, `.area _DATA` (`__aun_ram: .ds N`), `.area _CODE`, and `.globl` directives.
  - Renders relocatable *Uchiguri* RAM references (`(__aun_ram + off)`) and SDASZ80 operands (`#imm`, `#(SYM + off)`, `d(ix)`) directly from typed `LirInst::format_sdasz80`.
  - Generates SDCC `--sdcccall(1)` C ABI `_name::` wrappers for `pub fn`s (`ex de, hl` for 2-byte returns, general `iy`/`bc` stack-arg unpacker for `param_count > 2`).
- **Built-in Z80 Assembler & Multi-Binary Linker** (`crates/aun-z80/src/{asm,lib}.rs`):
  - Two-pass Zilog + SDASZ80 `.s` assembler with fixed-point `JP`->`JR` relaxation and per-function T-state accounting.
  - Assembles resident code plus per-state `#[overlay(Slot)]` binaries and validates overlay slot capacities.

---

## 7. Host IR Interpreter & CLI Driver

- **`crates/aun-interp/src/lib.rs`**: Executes `IrProgram` directly in a flat virtual byte address space for `aun test`, validating `#[test]`, `#[should_panic(expected = "...")]`, fixed-point/saturating/wrapping semantics, bounds/handle/transition traps, and virtual port I/O.
- **`crates/aun-cli/src/main.rs`**: Provides `aun build` (`--release`, `--checks=...`, `--format bin|sdasz80`, `-o <dir>`), `aun test`, and `aun inspect`.
