---
id: target-and-memory
title: Target Definitions, Uchiguri RAM, Banks, and Overlays
summary: Hardware target blocks, static call-graph RAM overlay allocation, bank/DI safety, and overlays.
category: guide
---
# Aun Target Definitions, Static Memory (*Uchiguri*), Banks, and Overlays

This document specifies how hardware targets are described in Aun, how the compiler performs static RAM overlay allocation (*Uchiguri*), how bank and interrupt safety are verified statically, and how multi-binary code overlays are linked and emitted.

---

## 1. Target Definition DSL (`board/*.aun`)

A target file defines the physical address map, banking hardware, interrupt controller, and code overlay slots for a specific machine (e.g., `board/pc88sr.aun`).

### Choosing the default text encoding

Set `encoding sjis;` inside a board's `target` block if its display API
expects Shift_JIS. Use `encoding utf8;` or omit the setting for UTF-8.
The choice applies to ordinary string expressions throughout the build,
including shared modules. Selecting `m68k` or `--format x` alone leaves
the UTF-8 default intact. See [sharing text between targets](idiomatic-aun.md#sharing-text-between-targets)
for per-literal overrides.

### 1.1 Address Spaces, CPU Variants, and Stack Budget
```aun
target pc88sr  : z80 {
    space MainRam   @ 0x0100..0xBFFF;
    space WorkRam   @ 0xC000..0xEFFF; // optional non-banked or default view
    stack MainStack @ 0xBE00..0xBFFF; // 512 bytes reserved for hardware SP
}

// Optional CPU variant syntax: target <name> : <arch>(<variant>)
// Supported ISAs & variants: z80 / z80(sm83), mcs51 / mcs51(ch559), mos6502 / mos6502(rp2a03) / mos6502(huc6280), wdc65816 / wdc65816(5a22), spc700, m68k, i8086, arm(cortex_m33), aarch64, pi32v2 / pi32v2(r3), wasm32 / wasm32(simd128)
target famicom : mos6502(rp2a03) {
    space ZeroPage @ 0x0000..0x00FF;
    stack HwStack  @ 0x0100..0x01FF;
    space Ram      @ 0x0200..0x07FF;
    space PrgRom   @ 0x8000..0xFFFF;
}
```
- `space <Name> [: <role>] @ <start>..<end>` defines a contiguous inclusive address range (`u16` on 16-bit address targets, `u32` on `m68k` and `arm`). Optional roles include `code` (`rom`/`flash`/`xip`), `ram` (`sram`), `sram_code`, `state_frame`, `direct_page` (`zero_page`/`zp`/`dp`), `data`, `idata`, `xdata`, and `flat`.
- **XIP Flash + SRAM-resident code (`arm(cortex_m33)`)**: Declaring an `sram_code` space alongside `code` (XIP Flash) lets functions opt in explicitly via `#[space(SramCode)] fn ...` (with `#[hot]` functions and `#[interrupt]` handlers also defaulting to `VMA` in SRAM and `LMA` in Flash, copied during `__aun_start`), while keeping cold code executing from XIP Flash. See [ARM Cortex-M33 Backend](arm-backend.md).
- `stack <Name> @ <start>..<end>` reserves hardware stack space. The linker initializes `SP = end + 1` (or `end` per target convention) and statically verifies that worst-case stack depth fits within `end - start + 1`.
- Variables and functions default to the primary resident RAM/code space unless annotated with `#[space(Name)]` (where `Name` must be explicitly declared as a `space` or `bank` in the `target` block):
  - Persistent globals: `#[space(HighMainRam)] static mut SCORE: u32;`
  - Fixed-address memory-mapped peripherals: `#[space(XData)] volatile static mut UEP4_1_MOD: u8 @ 0x2446;`
  - Local bindings (on targets supporting per-local space placement): `#[space(XData)] let mut buf: [u8; 31] = [0u8; 31];`
- **Harvard targets (e.g. MCS-51 / WCH CH559)**: Declare target-specific memory spaces such as `Data`, `IData`, `XData`, and `Code` (dedicated CPU I/O and bit-addressable registers such as 8051 SFRs are accessed via `io_in` / `io_out` / `io_bit_in` / `io_bit_out` rather than `#[space]`):
  ```aun
  #[space(XData)]
  static mut EP0_BUF: [u8; 64];

  fn build_packet() {
      #[space(XData)]
      let mut buf: [u8; 31] = [0u8; 31];
      ...
  }
  ```
  See [MCS-51 Backend](mcs51-backend.md) for Harvard pointer-space inference and IRAM/XData *Uchiguri* layout rules.

### 1.1b Register Reservations and Opt-In Registers (`reserved_regs` / `allow_regs`)
```aun
target msx : z80 {
    space MainRam   @ 0x4000..0xBFFF;
    stack MainStack @ 0xF380..0xF3FF;
    reserved_regs(IY);                   // forbid compiler use of IY (or specific shadow regs like AF', BC')
    allow_regs(AF', BC', DE', HL');      // explicitly allow listed registers (overrides --no-shadow-regs)
}
```
- `reserved_regs(REG, ...);` forbids the backend from allocating or promoting the listed registers (on Z80, supports `IY` and shadow registers `AF'`, `BC'`, `DE'`, `HL'`, subtracting listed shadow registers from the default-ON shadow set).
- `allow_regs(REG, ...);` (at `target` scope) and `#[allow_regs(REG, ...)]` (on `fn` or `mod`) explicitly allow the listed registers, acting as a local override even when `--no-shadow-regs` (`no_shadow_regs = true` in `aun.toml`) sets the default to main-bank only. On standard `z80`, alternate/shadow registers `{AF', BC', DE', HL'}` are enabled by default (minus `reserved_regs`, and automatically disabled for normal code when `#[interrupt(..., using(shadow))]` is declared). Listing the same register in both `reserved_regs` and `allow_regs` / `#[allow_regs]`, or opting into shadow registers on `z80(sm83)`, is a compile-time error.

### 1.2 Bank Groups (`bank_group`)
```aun
bank_group HighWindow @ 0xC000..0xFFFF {
    bank HighMainRam  @ 0xC000..0xEFFF;
    bank HighSpeedRam @ 0xF000..0xFFFF;
    bank HiddenBgmRam @ 0xF000..0xFFFF requires di;
    bank VramAlu      @ 0xC000..0xFFFF requires di;
    bank VramB        @ 0xC000..0xFFFF requires di;
    bank VramR        @ 0xC000..0xFFFF requires di;
    bank VramG        @ 0xC000..0xFFFF requires di;

    default HighMainRam + HighSpeedRam;

    switch(to) {
        HighMainRam + HighSpeedRam => { io_out(0x35, 0x00); io_out(0x5F, 0); }
        HiddenBgmRam               => { io_out(0x32, shadow_32 | 0x10); }
        VramAlu                    => { io_out(0x32, shadow_32 | 0x40); io_out(0x35, 0x80); }
        VramB                      => { io_out(0x5C, 0); }
        VramR                      => { io_out(0x5D, 0); }
        VramG                      => { io_out(0x5E, 0); }
    }
}
```
- **Bank combinations**: Non-overlapping banks within the same `bank_group` may be active simultaneously (written `BankA + BankB`). Overlapping banks (e.g., `VramAlu` covering `0xC000..0xFFFF`) mutually exclude any bank whose range intersects theirs.
- **Target support**: Only the Z80 backend generates bank switches. On other targets `with bank(...)` is a compile-time error.
- **`requires di`**: Declares that interrupts must be disabled whenever this bank is mapped (e.g., because an ISR accesses `HighMainRam` or `HighSpeedRam` that would be shadowed).
- **Shadow registers**: Hardware write-only I/O port shadow variables (like `shadow_32`) are normal resident `static mut` variables declared in the target or HAL module and referenced directly by `switch(to)` arms.

### 1.3 Interrupt Controllers (`interrupt_controller`)
```aun
interrupt_controller Pc88Int {
    disable => asm!("di");
    enable  => asm!("ei");
    source Vrtc  @ im2(0xF302) { rearm => io_out(0xE4, shadow_e4); }
    source Sound @ im2(0xF308) { rearm => io_out(0xE4, shadow_e4); }
}
```
- An ISR is bound via `#[interrupt(Vrtc)] fn on_vrtc() { ... }`. On OS-hosted or dynamically vectored environments (such as Sharp X68000 / Human68k `--format x`), bare `#[interrupt] fn on_irq() { ... }` is also allowed without an `interrupt_controller` source declaration: it still receives full hardware ISR register save/restore, `RTE`/`RETI` epilogue, and *Uchiguri* ISR RAM isolation, and its runtime address can be obtained via `let h: fn() = on_irq; let addr = h.addr();`.
- On targets with hardware register banks (such as MCS-51 / 8051), `#[interrupt(Source, using(bank1))]` (through `bank3`) switches to the named hardware register bank on ISR entry instead of saving bank-0 registers on the stack, and reserves that bank's IRAM bytes (`N*8 .. N*8+7`) from *Uchiguri* `Data` allocation.
- On standard Z80 (`target ... : z80`), `#[interrupt(Source, using(shadow))]` switches to the alternate register bank on ISR entry (`ex af, af'; exx`) instead of saving `AF`/`BC`/`DE`/`HL` on the stack, and restores it on exit (`exx; ex af, af'; ei; reti`), pushing/popping `IX`/`IY` only if used by the ISR call tree. Because Z80 has a single alternate bank, declaring `using(shadow)` automatically disables default shadow register usage in normal code, and is allowed as an explicit local override even when `--no-shadow-regs` is set; it remains mutually exclusive with explicit shadow registers in target `allow_regs(...)` or function/module `#[allow_regs(...)]`, with `z80(sm83)`, with multiple `using(shadow)` ISRs in one program, and with shadow-clobbering `extern "asm"` / `asm!` inside the ISR call tree.
- The compiler automatically wraps the ISR with:
  1. Minimal register save/restore (only registers actually clobbered by the ISR call tree, determined via WPO!).
  2. `rearm` code before `EI; RETI` (or `RETI` per controller config).
  3. Vector table entry generation at the declared address (`0xF302`, `0xF308`).

### 1.4 Memory Swap Handlers (`on_swap`) & Legacy Code Overlay Slots (`overlay_slot`)

For hierarchical overlays managed automatically by the compiler's tree *Uchiguri* code layout, declare an application callback on `target`:
```aun
on_swap(ops: &const [LoadOp]) => hal_swap_overlays(ops);
```
where the compiler pre-registers:
```aun
struct LoadOp {
    blob_id: u8,
    space: u8,   // Matches generated `SPACE_<Name>` u8 constants
    dst: u16,    // Exact linked destination address (0xYYYY)
    size: u16,   // Binary size in bytes
}
```
Custom disk/ROM loading, decompression (e.g. ZX0/RLE), and direct VRAM asset transfers remain inside user callbacks (`on_swap`, `on_enter`) while the compiler guarantees exact static addresses and conflict-free layout across spaces and banks.

On ARM Cortex-M33, sibling `#[swap_boundary(SramCode)]` states in one
machine share a word-aligned window after permanently resident SRAM code.
Each machine has its own window sized for its largest image. The compiler
keeps shared functions and callers that can trigger a swap resident. ROM
constants stay in XIP. Nested boundaries, multiple spaces per boundary and
reentrant swap callbacks are unsupported on ARM.

The ARM runtime copies the selected image from Flash before calling
`on_swap` and before the new state's `on_enter`. The callback receives one
built-in `LoadOp`. On ARM, `dst` is a **byte offset from the start of
SramCode**. Add the region base to recover the 32-bit address. Both the
offset and the padded image size must fit in 16 bits. The first word of
each image holds its Flash load address, which the runtime checks before
dispatch to avoid copying an already loaded image. Serialize access to
the same overlay window across cores and interrupts.

The BIN, ELF and UF2 include the Flash payloads. The ARM build also writes
`<stem>.overlay.m<machine-id>_s<state-id>.bin` files, including the header
and alignment padding. The corresponding `__aun_overlay_m<M>_s<S>_lma`,
`_vma` and `_size` symbols identify the Flash source, SRAM destination and
byte count.

---

## 2. Static Memory Allocation & *Uchiguri* (RAM Overlay)

Aun eliminates stack frames by placing local variables, temporaries, and state-machine fields at fixed RAM addresses, then overlaying non-simultaneous lifetimes.

### 2.1 Allocation Classes
1. **Persistent Globals (`static` / `static mut`)**: Live for the entire program (or entire state lifetime if scoped inside a `state S { ... }` block). Never overlaid with anything else.
2. **State-Local Fields**: Fields declared inside `state S { ... }` of a `machine`. Mutually exclusive states of the same `machine` do not interfere with each other and share the same base RAM slice (`sizeof(machine) = sizeof(shared) + sizeof(tag) + max_i(sizeof(state_i))`).
   - Nested HSMs apply this rule recursively at every level of the state tree.
3. **Function Locals & Call-Frame Temporaries**:
   - Every non-`#[reentrant]` function gets a static activation record (excluding values kept entirely in registers).
   - Two functions `f` and `g` **interfere** iff one is reachable from the other in the static call graph (including indirect calls via state dispatch), OR one is reachable from an ISR while the other is reachable from the main thread (or another nested ISR).
   - Non-interfering functions can share the exact same RAM addresses for their static locals!

### 2.2 Unified Interference Graph & Coloring
The *Uchiguri* allocator constructs a weighted interference graph $G = (V, E)$:
- **Vertices $V$**: Every static local variable / spill slot / call-frame block, plus state-local memory regions.
- **Edges $E$**:
  - `(u, v) in E` if `u` and `v` can be live simultaneously along any call path.
  - `(u, v) in E` if `u` is reachable from `main` and `v` is reachable from any `#[interrupt]` ISR (100% ISR isolation).
  - `(u, v) in E` if `u` and `v` belong to active sibling fields of the same state or struct.
- **Interval / Block Packing**:
  - For call-tree locals, Aun computes a topological bottom-up offset (classic call-tree overlay) refined by graph-coloring interval packing so arbitrarily sized variables (`u8`, `u16`, `[u8; 32]`) pack with zero fragmentation while respecting `#[align(N)]` constraints.
  - Recursion without `#[reentrant]` is detected as a cycle in the call graph and reported as a compile-time error.

### 2.2.1 Call-Graph Boundaries: ISRs, Indirect Calls, External Callbacks, and `#[reentrant]`
- **ISR Isolation**: Functions reachable from `#[interrupt(...)]` ISRs are placed in an isolated RAM region strictly above `main_end`; sharing any non-`#[reentrant]` function across main-thread code and an ISR is a compile-time error (`E004`). C-called ISR roots marked `#[isr_entry]` / `#[isr_entry(prio = N)]` are isolated the same way.
- **Indirect Calls & State Dispatch**: Taking a function pointer via `addr_of(fn)` conservatively adds call-graph edges from every `CallIndirect` site to all address-taken functions; dispatched `machine` methods add edges to every implementing state's handler.
- **External C Callbacks (`--format sdasz80`)**: Functions that transitively invoke external `extern "asm"` / C routines conservatively avoid overlapping any `pub fn` callback frame so C-to-Aun re-entry cannot corrupt caller locals. Mark an `extern "asm"` function that never calls back into Aun `#[no_callback]` to opt out.
- **`#[reentrant]` Status**: Non-`#[reentrant]` recursion and main/ISR function sharing are rejected at compile time. Bounded recursion uses `#[reentrant(max_depth = N)]` (guarded by `recursion_budget_ok()`).

### 2.3 Static Stack Depth Verification
Even with static locals, targets use the hardware stack for call return addresses, register saves, `#[reentrant]` frames, and ISR entry/saves.
- At link time, the compiler computes:
  $$\text{MaxStack} = \max_{\text{path from main}} \text{stack\_bytes}(\text{path}) + \sum_{\text{nestable ISRs}} \text{isr\_stack\_bytes}$$
- If `MaxStack > size(stack_region)`, the build fails with the exact worst-case call chain.
- Functions annotated `#[reentrant(max_depth = N)]` bound their recursion depth statically so the worst-case stack budget remains provable.

---

## 3. Static Bank & Interrupt Effect System

Every function and block has a static **hardware state** `(BankState, IrqState)`:
- `BankState`: map from each `bank_group` to either a known active bank set (e.g., `HighMainRam + HighSpeedRam`), or `Unknown` (at dynamic boundaries).
- `IrqState`: `Enabled`, `Disabled` (`di`), or `Unknown`.

### 3.1 Scoped Bank Switching (`with bank(...)`)
```aun
with bank(VramAlu) {
    // Compiler emits:
    //   1. di (because VramAlu requires di, unless already statically di)
    //   2. switch(VramAlu)
    gfx_fill_rect_alu(0, 16, 40, 80);
    // On scope exit (including early return / transit):
    //   3. restore previous bank
    //   4. ei (only if this scope disabled interrupts)
}
```
- **Static conflict detection**: Accessing any variable `in B` where `B` is not mapped in the current `BankState` is a **compile-time error**.
- **Precondition checking**: Calling a function (Aun or `extern "asm"`) with `requires bank(B), di` requires `BankState` to include `B` and `IrqState == Disabled`; otherwise it is a compile-time error.
- **ISR bank safety**: Every ISR assumes the default bank mapping (because any bank that shadows ISR memory must declare `requires di`, guaranteeing the ISR cannot fire while that bank is active!). If an ISR itself switches banks, it must restore the default bank before returning.

### 3.2 Bank / DI Optimization
- **Hoisting**: When a loop body contains `with bank(B)` and performs no accesses conflicting with `B`, `aun-ir` hoists the bank switch and `di`/`ei` pair outside the loop.
- **Coalescing**: Adjacent `with bank(B) { ... } with bank(B) { ... }` blocks are merged into a single switch.
- **Dynamic boundary checks**: If a function is called with `BankState == Unknown`, Debug builds emit a lightweight shadow-state assertion (`PanicCode::BankMismatch`), eliminated in Release.

---

## 4. Top-Level State x Code Overlay Integration

```aun
machine App {
    total_score: u32, // Resident in MainRam

    #[swap_boundary] state Title { cursor: u8 };
    #[swap_boundary]
    state InGame {
        lives: u8,
        #[space(HighMainRam)]
        static mut ITEM_BUF: [u8; 64];

        #[swap_boundary]
        state Stage1 {
            wave: u8,
            #[space(HighMainRam)]
            static mut STAGE_BUF: [u8; 32];
        };
        #[swap_boundary]
        state Stage2 {
            boss_hp: u8,
            #[space(HighMainRam)]
            static mut STAGE_BUF: [u8; 48]; // Shares address with Stage1's STAGE_BUF
        };

        initial Stage1;
    }

    transitions {
        Title          -> InGame;
        InGame::Stage1 -> InGame::Stage2;
        InGame         -> Title;
    }
}
```

### 4.1 Placement, Auto-Layout, and Safety Rules
1. **Resident core & swap trampolines**: Shared `App` fields, the active leaf state tag, `on_swap` handlers, ISRs, ROM `LoadOp` tables (`__aun_swap_m*_t*`), and deduplicated Resident transition trampolines (`__aun_tr_*`) are placed in resident `MainRam`.
2. **Minimal-cover overlay placement & tree *Uchiguri* code layout**:
   - **State-owned items**: `on <State>` methods, state-scoped items inside `state S { ... }` or `impl Machine::State { ... }` (`fn`, `#[naked] fn`, `const`, `extern "asm"`), and external `.s` modules (`--asm StatePath=file.s`, or `[overlay_asm]` in `aun.toml`) are placed in their owning state's enclosing `#[swap_boundary]` / `#[swap_boundary(SpaceA, SpaceB, ...)]` blob.
   - **Unannotated internal helpers** (`owner_state == None`, non-`pub`, non-ISR, non-`#[entry]`, non-`#[export]`, non-`AddrFn`, non-asm-called): let `S` be the set of calling boundaries (treating `Resident` as root).
     - If `S` has a single minimum ancestor `P ∈ S` (e.g. `Resident ∈ S`, or `InGame ∈ S` with all other callers under `InGame`), a single copy is placed in `P` (zero cloning).
     - Otherwise (`LCA(S) ∉ S`, i.e., incomparable sibling boundaries such as `Front::Oped` and `Play::System`, or `Stage5A` and `Stage5B`), the compiler automatically clones the helper (and chains of such helpers, in fixed-point order) into the **minimal covering subset of `S`** and drops the original so `Resident` / non-calling parent overlays pay **0 B code and 0 B Uchiguri frame RAM**.
     - To intentionally share a helper in a parent overlay for ROM/disk deduplication when the parent itself does not call it, define it inside `state Parent { fn ... }` / `impl Machine::Parent { fn ... }`.
   - Single-address-required items (`pub`, ISR, `AddrFn` targets, asm-called functions) and ROM constants follow call-graph LCA placement.
   - Code and constants are linked top-down in primary `space` immediately after resident code (`res_end`) or in their requested secondary space/bank (`Space`), so mutually exclusive siblings (such as `InGame::Stage1` and `InGame::Stage2`) share exact execution addresses below their parent `InGame` without manual slot addresses.
   - **Multi-space co-resident boundaries (`#[swap_boundary(PrimarySpace, SpillSpace, ...)]`)**: A single boundary state may declare multiple disjoint code spaces. All segments of that state are loaded together in one `on_swap(ops)` call and can call each other bidirectionally without triggering cross-overlay errors (`E005`). When `PrimarySpace` overflows, bank-safe pure functions and ROM `const` tables automatically bin-pack into `SpillSpace`, while bank-switching (`requires bank(...)` / `with bank(...)`), `requires(di)`, inline asm, I/O port, and `[overlay_asm]` items remain pinned in `PrimarySpace`.
     Z80 builds use `--pack-effort=fast` by default. This skips moves when
     the estimated overflow exceeds the remaining secondary capacity and
     limits retries after failed placements. If a tight layout reports E006,
     use `aun build --pack-effort=max` to retry with the full search budget.
     Both modes verify the assembled sizes before accepting a placement.
   - Direct calls or external `.s` references across mutually exclusive boundary subtrees are **compile-time errors**.
   - State-scoped `static mut` buffers (`state S { #[space(Bank)] static mut BUF: ...; }`) obey the same sibling-sharing tree layout inside their target RAM space/bank and are accessible only inside `S` and its descendants.
3. **LCA Differential Transition Sequence (generated in resident memory)**:
   1. Evaluate and stage transition payload fields into dedicated Uchiguri staging RAM outside any overlay window.
   2. Return from every active handler of the states that are left, so no return address points into code that is replaced. A `transit` that ends only its own handler tail-jumps (`jp __aun_tr_*`) out of the overlay, so the return PC on the hardware stack always stays in intact Resident/Ancestor code.
   3. Run bottom-up `on_exit()` hooks from the active leaf up to `LCA(from, to)`.
   4. Invoke `target.on_swap(ops)` once with the contiguous `&const [LoadOp]` suffix slice covering `(LCA(from, to) .. to]` (skipping shared ancestors such as `InGame` during `Stage1 -> Stage2`).
   5. Copy staged payload fields via `ldir`, write the new leaf tag, patch `#[dispatch(patchable)]` dispatch stubs if enabled, and run top-down `on_enter()` hooks along `(LCA(from, to) .. to]`.

---

## 5. Build Artifacts & Manifests

A successful `aun build` produces:
- `<stem>.bin`: Resident binary image linked at its target base address.
- `ovl_<sanitized_state>.bin` / `ovl_<sanitized_state>.asm`: One binary and assembly image per `#[swap_boundary]` blob (`::` sanitized to `__`).
- `<stem>.asm`: Complete human-readable target assembly listing (with source line comments and backend-specific annotations such as Z80 T-states).
- `<stem>.sym`: Symbol table mapping every function, static variable, state handler, and panic `site_id` to its address, bank/overlay ID, and source location (`file:line:col`).
- `<stem>.manifest.json`: Machine-readable build report containing:
  - `spaces`: All target spaces and banks with IDs, kinds, and hardware ranges
  - `blobs`: Overlay blob metadata (`id`, `state`, `parent_state`, `slot`, `space`, `space_id`, `origin`, `size`, `budget_end`, `file`, `asm_files`)
  - `states`: Complete flattened HSM tree per machine (`id`, `name`, `parent`, `is_leaf`, `swap_boundary`, `space`, `blob_id`)
  - `state_buffers`: State-scoped RAM/bank buffers with owning state, space, address, and size
  - *Uchiguri* RAM map, function T-state breakdowns, static worst-case stack depth, and panic `site_id` lookup table
