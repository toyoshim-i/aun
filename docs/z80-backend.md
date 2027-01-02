---
id: z80-backend
title: Z80 Backend and Built-in Assembler/Linker
summary: Z80 WPO-ABI, codegen, register allocation, peephole/outliner, SDCC --sdcccall 1 FFI, and external .s linking.
category: guide
---
# Aun Z80 Backend and Built-in Assembler/Linker (`aun-z80`)

This document specifies how `aun-z80` lowers `aun-ir` to Z80 machine code, implements Aun's [WPO-ABI](design-spec.md#3-4-whole-program-optimizing-abi-wpo-abi) on the Z80 register set, assembles both Aun-generated code and existing SDASZ80 (`.s`) files, and links resident and overlay binaries in one pass.

---

## 1. Z80 WPO-ABI & Calling Conventions

Aun's [WPO-ABI](design-spec.md#3-4-whole-program-optimizing-abi-wpo-abi) is a compiler-wide principle shared across backends; on Z80, where GP registers are scarce and `(ix + d)` stack frames are expensive, `aun-z80` applies it aggressively across internal functions while bridging `pub fn` exports to standard C ABIs (such as SDCC `--sdcccall(1)`).

### 1.1 Internal Calling Convention
- **Register-first parameter passing**:
  - 1st 8-bit arg -> `A`; 2nd -> `E` (or `B`/`C`); 1st 16-bit arg -> `HL`; 2nd -> `DE`; 3rd -> `BC`.
  - Return values: 8-bit -> `A`; 16-bit -> `HL`; 32-bit -> `DEHL`.
  - 4th and later 8-bit args of private functions may use `B` (when the 3rd arg is 8-bit) and `D` (when the 2nd is 8-bit), when enough call sites pass constants to pay for it. A computed value for one of these waits on the stack while args 1-3 are placed.
  - Slice params (`&[T]`, `&const [T]`) of private functions are split into separate pointer and length params before register assignment. The length is 8-bit when every call site's slice length is statically at most 255, so a literal call is `ld de, #str; ld a, #pos; ld c, #len; call`.
  - Remaining arguments (if registers are exhausted) are placed in the callee's *Uchiguri* static parameter slots (never pushed to the stack unless `#[reentrant]`).
- **Whole-Program Register Clobber Propagation**:
  - Bottom-up traversal of the call graph computes the exact 16-bit `clobbers` set of every internal function across both main registers (`A, B, C, D, E, H, L, IX, IY`) and Z80 alternate/shadow registers (`AF', BC', DE', HL'`).
  - Callers only preserve registers that are *both* live across the call and actually modified by the callee—eliminating redundant `PUSH`/`POP` pairs. Normal `#[interrupt]` ISRs similarly save/restore only the main and shadow registers present in their call-tree clobber mask (zero overhead for shadow registers when untouched).
  - VMIR can save `BC` or `DE` after setting register arguments. For example, a loop can keep its counter in `B` while passing a byte in `C` to a routine that destroys both. The allocator compares the cost of saving the pair with spilling the live value to RAM. Stack arguments and results in the saved pair prevent this transformation. Consecutive calls that read the pair must each see their input, even when no argument moves separate them.
  - After allocation, a VMIR spill slot with exactly one store and one load in the same block becomes `push`/`pop` when spans nest and no stack arguments or inline asm that names `SP` intervene. This trades a static RAM slot for hardware stack.
  - When an argument needs the register of a value that lives through the call, VMIR can push that value before the argument setup and pop it after the call. A byte is pushed as its whole pair, so the other half must not change in between. The value may stay parked over several calls until its next use, and a byte may wait in a register that those calls leave alone. If a value that found no register is needed between the call and that next use, the restore moves down behind it so that the register can serve both. A loop counter that would otherwise go to RAM because the loop body overwrites `B`, as `ldi` and `ldir` do, counts down with `dec r` in a register that the body spares. A pointer that arrives in or leaves through `IX` as an argument is copied to another pair when the prefixes of its accesses and steps cost more than the copy.
  - Release builds allocate each VMIR function several ways and keep the variant with the lowest measured bytes and loop-weighted T-states. The measurement includes the time spent inside shared fixed-latency helpers such as `__aun_cmp_s16`. The first choices are whether pointers step through nearby offsets, whether copies are coalesced, and whether a value leaves a register that a neighbor wants for a copy. Then one setting changes at a time: where constants for arguments are loaded, `IX`/`IY`, stack parking around calls, direct spill copies, whether the argument in `A` is copied last, short live ranges first, whether arguments stay in the registers they arrive in, whether bytes leave room for the pairs they will join, whether copies are merged more eagerly, and whether a short-lived word keeps off the last pair that fixed operands leave to another word. Last, values that were parked on the stack get a RAM home one after another for as long as that is cheaper. Some functions enter this search in more than one version, because the better one shows only after allocation: with one pointer that steps between nearby offsets or with a pointer for each, and with or without the option to keep a computed address in an index register over a call. A version that starts out more than about 3% behind is not searched further, except for the one that may keep addresses in an index register. Variants that could not change anything are skipped, and functions with `#[unroll]` keep their index registers because an unrolled copy is entered through `IY`.
  - Before allocation, VMIR joins blocks that only follow each other, and then reuses what the program computed a few instructions earlier: a load from the same address, a sum that differs by at most two, or a loop variable instead of its copy. A shift that moves bit 0 or 7 into carry also answers a branch on that bit. Comparisons whose result is only tested against zero skip the conversion to `0`/`1`. A word step whose high half nobody reads becomes a byte step. The halved sum of two bytes is `add a, r` and `rra`.
  - VMIR also walks memory at nearby offsets by stepping one pointer, tests several words for zero with one `or` chain, routes bit fields through carry (starting from a rotated copy of the source if there is one), and lets a block copy start where the previous one ended. A pointer that only reaches its first four bytes is walked through a copy in `HL` when a pointer with a wider reach needs the index register.
  - A constant, parameter, spilled value or copy from another register, possibly of the shadow bank, that a VMIR loop would fetch on every pass is fetched once before the loop when its register has no other use inside the loop. This also works in front of the test that skips the loop.
  - A commutative byte operation on a register and a static byte starts from the byte (`ld a, (nn)` / `xor r`), so that it needs no pointer.
  - VMIR places the second arm of an `if` with two arms in front of the join, so that it falls through, unless a branch hint says that the arm is cold. Release builds also measure both the layout with that arm out of line and the one with larger arms inline. An arm that only returns becomes `ret cc`.
  - The address of a byte store is computed after the value when the value needs `HL` as well, and loads through a pointer wait until the arguments that a call takes in memory are stored.
  - After allocation, a reload, constant or copy disappears when a register already holds its value, including bytes of non-volatile statics. Local rewrites then use what the registers happen to hold: `inc hl` instead of a neighboring address, `(hl)` instead of an absolute address, memory operands instead of a load and an operation, and `rrca`/`rlca` for tests of bits 0 and 7. A byte that is tested for one bit and then updated in that arm stays in memory (`bit 3, (hl)`, `res 3, (hl)`). Writes that nothing reads are dropped at the end.
  - Callers skip writing a static parameter slot that a visible callee never reads.
  - Fast shadow-bank ISRs (`#[interrupt(Source, using(shadow))]`) swap into the alternate bank (`ex af, af'; exx`) on entry and swap back (`exx; ex af, af'; ei; reti`) on exit instead of pushing `AF`/`BC`/`DE`/`HL`, pushing `IX`/`IY` only if used by the ISR call tree.
  - On standard `z80`, alternate/shadow registers (`AF'`, `BC'`, `DE'`, `HL'`) are enabled by default for high-pressure loops (minus any listed in `target { reserved_regs(...); }`, and automatically disabled for normal code when `using(shadow)` is declared). Passing `--no-shadow-regs` (or `no_shadow_regs = true` in `aun.toml`) flips the default to main-bank only, while explicit local overrides (`target { allow_regs(...); }`, per-function/module `#[allow_regs(...)]`, and `#[interrupt(..., using(shadow))]`) still take precedence locally. Targeting `z80(sm83)` disables shadow registers and rejects all shadow opt-ins.
  - The temporary `--vmir-only` build flag compiles every function with VMIR instead of keeping the cheaper of VMIR and direct codegen; combine it with `--no-shadow-regs` to measure main-bank VMIR alone. A function VMIR cannot compile is reported as a warning. The flag goes away together with direct codegen.
- **Leaf & Single-Caller Functions**:
  - Leaf functions with few live values avoid RAM entirely.
  - Single-caller functions are candidates for automatic inlining when size/speed trade-offs are favorable.
- **Register-Explicit FFI (`extern "asm"`)**:
  - Uses the exact register bindings and `clobbers(...)` declared in the `extern "asm"` signature (including Z80 shadow registers `AF'`, `BC'`, `DE'`, `HL'`; omitted `clobbers(...)` conservatively clobbers all main + shadow registers, whereas an explicit `clobbers(...)` specifies the exact set).

### 1.2 `#[reentrant]` Functions
- Functions explicitly annotated `#[reentrant]` (or `#[reentrant(max_depth = N)]`) are reserved for recursive / main+ISR-shared routines that save/restore locals on the hardware stack frame so they can be re-entered safely while preserving static stack bounds when `max_depth` is specified. Non-`#[reentrant]` recursion and main/ISR sharing are rejected at compile time.

---

## 2. Z80 Instruction Selection & Idioms

### 2.1 Fixed-Point Arithmetic (`q8_8`, `q10_6`, `fixed<B, F>`)
- **32-bit fixed-point limitation**: Z80 rejects `*`, `*%`, `*|` and `/` on `fixed<i32, F>` / `fixed<u32, F>` when `F > 0`, because their required 64-bit intermediates are not implemented. Add/subtract, comparisons and integer-based `F = 0` arithmetic remain supported.
- **`q8_8::int()`**: Direct read of high byte (`LD A, H` or `LD A, (addr + 1)`) — **0T shift**.
- **`q10_6::int()`**: Optimized 2-bit left shift (`ADD HL, HL; ADD HL, HL`) followed by sign-preserving extraction of `H` (or 16-bit shift when full `i16` range `[-512, 511]` is needed).
- **`fixed` multiply (`q8_8 * q8_8`)**: 16-bit bases with up to 8 fraction bits call `__aun_mulfix_u16` / `__aun_mulfix_s16`, which compute only the low 24 bits of the product. Nonnegative signed inputs bypass sign normalization. For an 8-bit magnitude multiplier, a dedicated path avoids saving `BC` and processing an integer byte; raw one returns the multiplicand directly. Other signed inputs multiply magnitudes and negate the full 24-bit result, preserving rounding toward minus infinity even when the discarded fraction is nonzero. Zero fraction/integer bytes skip their loops. Constant powers of two become shifts; more than 8 fraction bits use the 32-bit widening multiply.

For the isolated `R = A *% B` Q8.8 emulator fixture (including loads, store,
return and test sentinel), `0.5 * 1.5` takes 653 T versus 746 T with the first
24-bit helper and 699 T with the preceding widening helper. The documented
18-value small-magnitude test set averages about 539 T versus 578 T and 897 T,
respectively. This is a measured test set, not a workload-independent typical
cost. The linked fixture grows from 126 to 159 bytes versus the first 24-bit
helper; some full-width negative paths pay additional dispatch cost. The
performance test caps representative cases against the widening baseline.

`aun inspect --tstates` defaults to debug compilation: use `--release` when
comparing unchecked release arithmetic. Its first T-state number is a **static
layout-span instruction sum**, not an executed path or a typical-case timing;
following runtime helpers can be included in that span, and loop iterations
are not execution-weighted. Branch-specific speed claims require emulator or
hardware measurements. The separately reported WCET is the CFG-based bound.
- **Saturating arithmetic (`+|`, `-|`)**:
  - Unsigned `u8 +|`: `ADD A, r; JR NC, $+4; LD A, 0xFF` (compact 4 bytes).
  - Unsigned `u8 -|`: `SUB r; JR NC, $+3; XOR A` (3 bytes).
  - Signed `i8`/`i16` saturating ops check the `P/V` overflow flag (`JP PO, ...`) and clamp to `0x7F`/`0x80` (`0x7FFF`/`0x8000`).

Debug builds and `--checks=overflow` lower checked arithmetic into MIR guards before register allocation. Overflow, zero-divisor and full-width shift-count checks call `__aun_panic` with the original operation's panic code and site. Integer multiplication checks operand magnitudes against the representable range without overflowing the check itself; small fixed-point operations use widened integer intermediates. These checks can add runtime calls, RAM and cycles, all included in the normal analyses. Release builds without the overflow check retain wrapping behavior, and explicit wrapping/saturating arithmetic keeps its selected mode.

### 2.2 State Machine Dispatch
- **Standard (handler table)**:
  - The state tag field stores the state ID in its first byte (2 bytes are reserved for it).
  - Each dispatched method has one table of handler addresses and one shared dispatch entry, which the call sites call:
    ```z80
    Ball_disp_step:            ; HL = &machine
        PUSH HL
        LD A, (HL)             ; state ID (at the tag's offset)
        ADD A, A
        LD E, A
        LD D, 0
        LD HL, Ball_vtbl_step
        ADD HL, DE
        LD E, (HL)
        INC HL
        LD D, (HL)
        POP HL                 ; the handler gets the machine in HL
        PUSH DE
        RET                    ; jump to the handler
    ```
- **Self-Modifying Code (`#[dispatch(patchable)]` in RAM)**:
  - When a `machine` is marked `#[dispatch(patchable)]` and resides in writable RAM, the transition updates the 2-byte immediate target of a `JP xxxx` instruction directly:
    ```z80
    Ball_disp_step:
        JP Ball__InShooter__step  ; 10T, 3B (overwritten on transition)
    ```
  - Dispatch needs no table lookup.

### 2.3 SoA Indexing (`#[layout(soa)]` + `#[align(256)]`)

- Each field of the pool or array has its own array (`__soa_<NAME>_<field>`), placed at a 256-byte boundary `0xXX00`.
- A 1-byte field with the index or `Handle<T>` in `A` needs no address arithmetic:
  ```z80
  LD L, A
  LD H, hi(__soa_BALLS_ttl)
  LD (HL), 3
  ```
- The bytes of a 2-byte field are adjacent, so its access scales the index by two.

### 2.4 Peephole Optimizer
Post-selection Z80 peephole pass optimizes common sequences:
- `LD A, 0` -> `XOR A` (when flags are dead)
- `CP 0` -> `OR A`
- `CALL foo; RET` -> `JP foo` (tail-call optimization)
- `LD HL, (x); LD DE, (y)` / `EX DE, HL` elimination
- Redundant `LD r, r` and dead flag/register stores
- `JP cc, label` -> `JR cc, label` branch relaxation when displacement fits in `[-128, +127]` (iterated to fixed point during assembly).

After the text peephole, jump-table compression, and outlining, a **verified superoptimizer** (`crates/aun-z80/src/superopt.rs`) rewrites short register-only windows into cheaper equivalents (for example `LD D, C; LD A, 3; SUB D` -> `LD A, 3; SUB C` when `D` is dead). Running it after outlining preserves cross-site sequence identity for the outliner. Every rewrite is proven equivalent by exhaustive evaluation over all inputs it reads, on the registers and flags live afterwards, and never adds T-states.

---

## 3. Built-in Z80 Assembler (with SDASZ80 `.s` Compatibility)

Per AD-5 and our assembly interop decision, `aun-z80` embeds a complete Z80 assembler supporting both Aun's internal assembly IR and **existing SDASZ80 / ASXXXX (`.s`) source files** (such as `bbb88`'s `hal_pc88.s` and `mdxnt`).

### 3.1 Supported Z80 Instruction Set
- Full documented Z80 ISA (8-bit/16-bit loads, ALU, rotates/shifts, bit ops `CB`, block ops `ED`, `IX`/`IY` indexed ops `DD`/`FD`, `DDCB`/`FDCB` indexed bit/rotate ops, `IM 0/1/2`, `LD I, A` / `LD R, A` / `LD A, I` / `LD A, R`, `RETI`/`RETN`).
- Undocumented half-index register ops (`IXH`, `IXL`, `IYH`, `IYL`) and `SLL` supported optionally via flag (useful for hand-written Z80 libraries).

### 3.2 SDASZ80 (`.s`) Compatibility Layer
To assemble existing `.s` files directly without manual conversion, the assembler parser supports core SDASZ80 / ASXXXX syntax and directives:
- **Directives**: `.area` (including `_HEADER` / `_CODE` / `_DATA` / `_BSS`), `.module`, `.globl`, `.local`, `.org`, `.align`, `.bndry`, `.db` / `.byte`, `.dw` / `.word`, `.ds` / `.blkb` (with constant expressions), `.ascii`, `.asciz`, `.equ` / `=`, `.include` (resolved via `-I` / `asm_include_dirs`), `.if` / `.else` / `.endif`, `.macro` / `.endm`.
- **Syntax conventions**:
  - Immediate prefix `#expr` (e.g., `ld a, #0x40`, `ld hl, #_label`) alongside standard Zilog syntax (`ld a, 0x40`).
  - Full constant expression evaluator supporting arithmetic, bitwise ops, shifts, `<expr` / `>expr` high/low bytes, and current-PC `.` references.
  - Indexed offset syntax `offset(ix)` / `offset(iy)` alongside `(ix + offset)` / `(iy + offset)`.
  - Local numeric labels (`1$:`, `2$:`) scoped between non-local labels.
  - Hex literals `0xNN` and `$NN`.
- **Area Mapping, Label Scoping & Startup Linking**: `.area _CODE`, `_DATA`, `_BSS`, `_HEADER`, etc. are mapped to Aun target `space` / `bank` regions via `aun.toml` (with sensible defaults: `_CODE` -> resident code, `_DATA`/`_BSS` -> resident RAM), with optional `startup_asm` / `crt0` files and synthesized linker symbols (`s__INITIALIZER`, `s__INITIALIZED`, `l__INITIALIZER`, `s__DATA`, `l__DATA`, `s__BSS`, `l__BSS`, `__aun_ram_end`, `__aun_ram_size`, plus default `__aun_startup_init` / `__aun_start` when no `startup_asm` is supplied). Single-colon `label:` definitions and local `.equ`s in external `.s` inputs are scoped per file while `::`, `==`, and `.globl` share the global namespace, and `--symbol-prefix` / `symbol_prefix` / `#[export]` emit prefixed/aliased symbols for mixed C/ASM builds.

---

## 4. Whole-Program Linker & T-State Estimator

### 4.1 Single-Pass Multi-Binary Linking
1. **Symbol Resolution**: Merges Aun-generated object sections and assembled `.s` object sections into one global symbol table.
2. **Placement**:
   - Places fixed-address sections (`@ 0xXXXX`, interrupt vector entries, `.area _HEADER`) first.
   - Places 256B-aligned SoA `Pool` arrays on page boundaries with minimal padding waste (backfilling smaller data into alignment gaps!).
   - Places resident code/data in `MainRam` (and designated banks), and each `#[overlay(Slot)]` state's private code/data at the slot's base address.
3. **Branch Relaxation**: Iteratively shrinks `JP` to `JR` where safe, recalculating addresses until convergence.
4. **Verification**:
   - Checks every `space`, `bank`, and `overlay_slot` against its upper bound (failing with exact overflow byte count if exceeded).
   - Verifies static stack budget (`MaxStack <= size(stack)`).
5. **Output**: Emits `resident.bin`, `ovl_*.bin`, `.asm` listing, `.sym`, and `manifest.json`.

### 4.2 Static T-State Estimator & Path-Sensitive WCET (`aun inspect`)
- Every assembled Z80 instruction has exact base T-state costs (taken/not-taken for conditional branches `JR`/`JP`/`CALL`/`RET`, and M1 wait-state profile configurable per target, e.g., PC-8801mkIISR 4MHz + VRAM wait).
- `aun-z80` computes both the flat static instruction sum (`fn_tstates`) and a **path-sensitive CFG / natural-loop / call-graph WCET** (`fn_wcet_tstates`, using `djnz` / constant `#[max_iters(N)]` loop bounds, with counters in either register bank, and `max` across exclusive branches/`match`/machine states), displayed by `aun inspect` and enforced at compile time via `#[budget(cyclesT)]` / `#[budget(name = cyclesT)]`.

---

## 5. Relocatable SDASZ80 Output (`--format sdasz80`) & Implemented Optimizations

For incremental migration into existing SDCC / `sdldz80` Z80 projects, `aun build --format sdasz80 [--release] [-o <dir>] <file.aun>` emits relocatable SDASZ80 `.s` assembly (`crates/aun-z80/src/sdasz80.rs`):

- **Budget checks**: `#[budget(...)]` is verified against the final relaxed, outlined code, and declared stack limits include outliner overhead. External ASM callees reachable from a cycle-budgeted function require `#[wcet(...)]`; `#[max_iters(...)]` alone cannot bound an unavailable body. The stack need of an external ASM callee comes from its `#[stack(N)]` contract or `aun.toml [stack]`; without one the build reports the stack budget as unverified, because the body is unavailable until linking.
- **Areas**: `.area _DATA` with a single `__aun_ram: .ds N` reservation (all fixed *Uchiguri* RAM references rewritten to `(__aun_ram + off)`), and `.area _CODE` containing ROM `const` tables, functions, and `.globl` exports.
- **SDCC `--sdcccall(1)` C ABI Wrappers**: Each `pub fn` exports `_name::` with automatic `ex de, hl` for 2-byte returns and a general `iy`/`bc` stack-arg unpacker for functions with >2 parameters, preserving callee-saved `IX`.
- **Register Promotion & WPO**:
  - `IX` reference-parameter promotion (`detect_ix_param`) and invariant static struct-array element promotion (`detect_ix_static_elem` + preheader hoisting) with interprocedural shared-`IX` WPO-ABI (`ix_in_reg` + caller-site spill elimination) and lazy same-block `(ix + d)` loads (`add/sub/and/or/xor/cp (ix + d)`, 16-bit `ld e,(ix+d); ld d,(ix+d+1)`).
  - Multi-local `B`/`C`/`BC` interval coloring (`allocate_fn_regs`), direct-register Phi/ALU/cast writeback (`direct_reg_dsts` + acyclic SSA Phi sequentialization), and bottom-up `RegMask` IPRA (`compute_fn_clobbers`) to elide caller `push bc`/`pop bc` around clean callees.
  - Shared `__aun_mul_{a,hl}_<K>` helpers for repeated non-power-of-two struct strides (`k >= 5`).
- **Arithmetic, Comparisons & Copy Lowering**:
  - Native Z80 signed `i16` comparisons via `or a; sbc hl, de` overflow/sign (`S`/`P/V`) flags and zero-compare idioms (`add hl, hl` / `bit 7, h`), plus direct 16-bit half-word `u32`/`i32` equality without `__aun_ram` scratch copies.
  - Dynamic 8×16 `djnz` fast path in `__aun_mulu16_32` / `__aun_muls16_32`.
  - Loop `IndexAddr` & slice `LoadPtr` pointer-stride OSR, counted-loop rotation, `u8`/`u16` countdown conversion (`djnz` / `dec r` / `dec bc`), `mem_write_u8` / `mem_read_u8` copy-loop `LDIR` lowering (`crates/aun-z80/src/loop_opt/`), and 256B-aligned load/store folding (`ld h, 0xXX; ld l, reg` in flat `--format bin`).
- **MIR Inliner & Call-Graph `outline_lir`**:
  - Hot-loop / multi-caller small-helper MIR inlining (`crates/aun-ir/src/inline/`), `__aun_udivrem32` 32-bit `Div`/`Rem` fusion, and inline 16×8→32-bit `u16 * u8` multiplication.
  - Call-graph `loop_hot` propagation (CFG-based loop bodies, including out-of-line loop stubs) and tiny (`<= 9 B`) fragment suppression in `outline_lir` (`crates/aun-z80/src/outliner/`).
  - Parameterized outlining: sequences that differ only in hoistable immediate loads share one helper, with each call site keeping its own `ld r, imm`.
  - Cross-function tail sharing (`merge_shared_tails`): identical `ret` / `jp` tails outside loops and loop-hot functions become a `jp` into one shared copy; WCET follows the jump into the shared tail.
- **Peephole Convergence Loop**: fixed-point optimizer (`crates/aun-z80/src/peephole/`, at most 24 iterations) including CFG-aware `RegCache`, dead private/single-block scratch store elimination, `inc/dec (ix+d)` / `inc/dec (hl)` / `inc/dec c` / `inc/dec bc`, `BC` spill promotion, `ret`-tail merging, and `jp`->`jr` relaxation.

For full implementation details across all 5 compiler layers, see [Compiler Internals](internals.md).

## Shifting two bytes through carry

For a one- or two-bit left shift such as `{hi, lo} <<= 2`, the VMIR
selector can keep the low byte in A and the high byte in a general
register. Each step uses `add a, a` followed by `rl r`. This frees HL
for a pointer when several destinations consume successive bits from
one source. The MIR analysis requires the packed intermediates to be
private to the shift and its byte extractions within one block.

## Carry sums

A `u8` step such as `{c, x} = x + y + c` selects `adc`/`sbc`. The `u1` carry is an ordinary value
between steps: `rra` moves it into the flag, and `ld a, 0` / `rla` takes it out. Steps without a
carry-in, or with an unused carry-out, use plain `add`/`sub`. A subsequent unsigned branch can reuse C for a borrow or for a sum smaller than either operand when only register copies intervene.

## Packed decimal instructions

[BCD values](bcd.md) use shared whole-value IR helpers. Decimal byte addition
and subtraction select `ADC`/`SBC` plus `DAA`, retaining decimal carry or
borrow. Decimal digit shifts select `RLD`/`RRD`. The built-in assembler
encodes these instructions and reports their 4/18/18 T-state costs.
Odd widths additionally mask the unused high nibble and check it for
left-shift/add overflow; even widths avoid that padding work. BCD is passed
by address with value-copy semantics, rather than through a wide integer ABI.

Multi-byte `BcdChain` selection loads the three byte pointers once and keeps
carry/borrow in the flag across the packed bytes. Pointer increments and
stores preserve that flag; only the final byte materializes the result flag.
An odd-width final store masks padding and accounts for decimal overflow
before publishing the byte. Operand setup uses at most four stack bytes and
clobbers BC/DE/HL/A, which are included in allocation and stack accounting.
The common frontend may direct wrapping/saturating output to its final
place, while checked syntax retains staging for failure preservation.


### Final-code stack reporting

Stack figures are derived from the final typed instructions, including optimizer
helpers and C entry wrappers. No IR-level estimate is used as a floor or fallback.
The manifest field `max_stack_bytes` is a number only when a whole-program upper
bound is available; otherwise it is `null`. `known_stack_bytes`,
`stack_function_bounds`, and `stack_function_local_bounds` (per-function local
frame + transient push max, excluding callee bodies) retain the known
contributions, `stack_enforced_recursions` records compiler-enforced recursion
bounds, `stack_assumptions` records user-declared stack contracts (`#[stack(N)]`
/ `aun.toml [stack]`), and `stack_unknowns` lists unresolved symbols with
reasons. Function RAM records also use `null` for an unknown `stack_depth`. When
a call graph reaches unmanaged code (such as external assembly without a stack
contract), human-readable reports still accumulate the proven Aun-managed stack
depth along all reachable paths and display `unknown (<N> + unmanaged)` so
Aun-side stack growth remains visible.

External assembly has no implicit zero-stack contract. Unbounded recursion, an
unknown target, return-address manipulation (including return-based dispatch),
opaque assembly or an untracked SP assignment can leave a bound unknown. Such a
build reports that its stack budget is unverified; a known contribution already
above the budget still fails. `--memory-report` and `inspect` show the details
(including per-function local stack for unresolved symbols).

To statically bound a recursive function without a user-declared assumption,
annotate it with `#[reentrant(max_depth = N)]` (`1..=255`) and place a
terminating entry guard `if !recursion_budget_ok() { return ...; }` as its first
statement. The compiler synthesizes a depth counter, rejects calls once active
depth reaches `N` (returning the ordinary fallback value without entering the
body), decrements the counter on all exits, and proves a finite stack bound of
`max_depth * per_frame_bytes + body_bytes` in `stack_depth.rs`. During
`aun test`, the interpreter also profiles and prints observed peak recursion
depths (explicitly labeled as a test profile, not a static proof).

### Binary Image Entry Point (`--format bin`)

In `--format bin` builds, code is laid out starting at `code_origin` as follows:

1. If `startup_asm` / `crt0` `.s` files are provided, they are placed first at `code_origin`.
2. Otherwise, the first emitted resident Aun function lands directly at `code_origin`.
   By default, resident functions are emitted in source declaration order—so adding
   a helper above an unpinned entry function will move that helper to `code_origin`.
3. To **pin** a specific resident function at `code_origin` regardless of declaration
   order (with zero trampoline overhead), mark it with `#[entry]` on `pub fn`, or
   set `entry_fn = "<name>"` in `aun.toml` (or pass `--entry-fn <name>` to `aun build`).
   The pinned function is kept live as a root, must remain resident (not in an overlay),
   and the build fails if it cannot be placed at `code_origin`.

### Assembly Layout Equates (`#[export_asm_layout]`)

Annotating a `static` / state buffer, `struct` type, or `enum` type with
`#[export_asm_layout]` or `#[export_asm_layout("PREFIX")]` emits matching
**assembly equates** (`NAME = 0x....`) into linked `.s` inputs (`--format bin`)
and `<stem>.layout.inc` (`--format sdasz80`):

- **`static` / state buffer**: emits an equate for the symbol address (into
  linked `.s` files in `--format bin` and `<stem>.layout.inc` in
  `--format sdasz80`), plus `<NAME>_SIZE`, and—if its type or array element is
  a `struct`—`<PFX>_SIZE` and `<PFX>_OFF_<FIELD>`. In `--format sdasz80`,
  `#[export_asm_layout]`, `pub static` / `pub const`, and `#[export]`
  globals also emit a linker-visible `.globl` symbol (`NAME == ...` for RAM /
  fixed / spaced statics, or `NAME::` for ROM tables) so external assembly and
  other Aun translation units can bind to them at link time.
- **`struct` type**: emits `<PFX>_SIZE` and `<PFX>_OFF_<FIELD>` for each field
  (using `PREFIX` uppercased when provided, or the `UPPER_SNAKE_CASE` struct
  name otherwise).
- **`enum` type**: emits `<PFX>_<UPPER_SNAKE_VARIANT>` for every variant whose
  discriminant fits in 16 bits (e.g., `#[export_asm_layout("SFX")] enum Sfx : u8 { StageClear = 10u8 }` emits `SFX_STAGE_CLEAR = 10`).

External assembly modules using `--format sdasz80` should `.include` the
generated `<stem>.layout.inc` file to read these equates.

### Sharing Globals Across Translation Units

Each independent `aun build --format sdasz80` invocation lays out its own
`__aun_ram` area independently. Do **not** rely on duplicating `static mut`
declarations across separately compiled units and hoping declaration order
assigns the same RAM address.

Supported patterns for sharing globals across modules/units:

1. **Whole-program build (preferred)**: pass all `.aun` units together in a
   single `aun build` / `aun.toml` invocation so Aun allocates one unified
   Uchiguri RAM layout across all modules.
2. **Fixed-address shared RAM**: for globals shared between separately linked
   binaries or standalone units, declare an explicit fixed address
   (`static mut SHARED: T @ 0xC600;`) in each unit.
3. **Cross-unit `extern` static (Aun-owned or assembly-owned)**:
   - **Aun-owned**: mark the owning declaration in one unit with `pub static` /
     `pub const`, `#[export_asm_layout]`, or `#[export]`. In
     `--format sdasz80`, the owner emits `.globl NAME` and a linker-visible
     global definition (`NAME == 0x....` for fixed/spaced statics,
     `NAME == __aun_init + 0x....` / `NAME == __aun_ram + 0x....` for
     relocatable RAM statics, or `NAME::` for ROM tables) and keeps the
     storage live even if only external units reference it. Consuming units
     bind it with `extern { static mut NAME: T [in Space]; }` (or inside
     `extern "asm" { ... }`), which emits `.globl NAME` and resolves at link
     time.
   - **Assembly-owned**: define and export the storage in an external `.s`
     file (`.globl NAME`) and bind it in Aun with
     `extern "asm" { static mut NAME: T; }` (or `extern { static mut NAME: T; }`).

### Recent Z80 Codegen Optimizations

- **16-bit `DE` register allocation**: `regalloc` allocates `RegLoc::DE`
  alongside `BC` under IPRA clobber tracking, preferring `DE` for 16-bit second
  parameters (zero entry copy) while guarding against starving 8-bit `D`/`E`
  loop locals.
- **Cross-BB `HL` pointer walking**: known `(HlBase, disp)` pointer state is
  propagated across basic-block boundaries whenever all predecessors agree on
  the exit pointer, and `FieldAddr` walks `HL` with `inc hl`/`dec hl` up to
  `|delta| <= 4` when strictly smaller than reloading `base + offset`.
- **Semantic MIR outlining & fallthrough layout**: recurring cold SSA slices
  are factored into private helpers under a Z80-aware byte-cost model, and
  function units are ordered so single-tail-jump chains fall through with zero
  jump overhead.
