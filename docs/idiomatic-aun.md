---
id: idiomatic-aun
title: Idiomatic Aun & Practical Cookbook
summary: How to design programs the Aun way—hierarchical state machines, swap boundaries and LoadOp callbacks, Pool/Handle data modeling, hardware banking/ISRs, and incremental C/ASM adoption.
category: guide
---
# Idiomatic Aun & Practical Cookbook

Aun is built around **explicit state**, **static lifetimes**, and **declarative hardware boundaries**. Rather than forcing C idioms (deep call stacks, heap allocation, global mode booleans) onto small systems, Aun works best when program structure reflects what is live at each point in time.

---

## 1. Thinking in State Machines

### Replace Boolean Mode Flags with `machine` / `state`

Instead of carrying several independent globals (`in_game`, `paused`, `boss_active`) alongside mutually exclusive buffers, model lifecycle states directly in a `machine`. Mutually exclusive state fields share the exact same RAM region automatically via *Uchiguri* without manual unions or casts.

```aun
machine Ball {
    // Shared across all states
    x: q10_6,
    y: q10_6,

    // Exclusive per-state fields (RAM overlaid automatically)
    state Inactive;
    state InShooter { power: u8 };
    state InPlay    { vx: q8_8, vy: q8_8, timer: u16 };

    transitions {
        Inactive  -> InShooter;
        InShooter -> InPlay | Inactive;
        InPlay    -> Inactive;
    }

    on InShooter {
        fn on_enter(&mut self) { self.power = 0u8; }
        fn step(&mut self, fire: bool) {
            if fire {
                transit InPlay { vx: 0.0q8_8, vy: -2.0q8_8, timer: 120u16 };
            }
        }
    }
}
```

### Nested HSM vs. Orthogonal Child Machines

Choose between **hierarchical nesting (`state Parent { state Child ... }`)** and **composition (`struct` / `state` fields)** based on exclusivity:

- **Use a nested `state` subtree** when child states represent sub-modes of the parent and **share parent context and lifetime** (for example `App::InGame::{Stage1, Stage2, Boss}` all sharing `score`, `lives`, and an `ITEM_BUF`).
  - Moving from `InGame::Stage1` to `InGame::Stage2` keeps `InGame`'s fields and `InGame`'s code/buffers live—only `Stage1`'s `on_exit` and `Stage2`'s `on_enter` run (LCA differential hooks).
  - **Model cross-transition carry-over and mutually exclusive scratch data with parent/sibling state-scoped `static mut` buffers** rather than manually overlaying structs onto a resident `[u8; N]` scratch array with `unsafe`. Placing a carry-over record in a shared parent state (e.g. `state Stage5 { #[space(WorkRam)] static mut CARRY: FusionCarry; state Stage5A { ... } state Stage5B { ... } }`) keeps it alive across `Stage5A -> Stage5B` while *Uchiguri* automatically overlays it with sibling states' buffers in the same RAM space with zero `unsafe`.
- **Use separate `machine` fields** when behaviors run **concurrently and independently** (for example `player_move: MoveMachine` alongside `weapon: WeaponMachine` inside an `InGame` state).

### Static `transit` vs. Dynamic `.transit()` and `#[strict_transitions]`

- **Prefer `transit NextState { ... };` inside `on <State>`** or inside narrowed `match m { ... }` arms whenever the outgoing state is known at compile time. The transition is verified statically against `transitions { ... }` with zero runtime validation cost.
- Use `m.transit(...)` (such as from an external controller or `main`) when callers legitimately cannot know which leaf state `m` is currently in.
- **A transition ends every handler of the states it leaves**, also when a helper performs it. Write it last, and keep work that must follow in a handler of the surviving parent state or in the caller outside the machine. Put results that outlive the state in a shared field of the machine or parent instead of returning them from the method that transits.
- Add `#[strict_transitions]` on `machine` or `mod` when you want the compiler to forbid dynamic `m.transit(...)` altogether.

---

## 2. Overlays & Memory Boundaries (`#[swap_boundary]` + `on_swap`)

### Responsibility Split: Language vs. Application

Aun splits overlay management cleanly between what static analysis can prove and what depends on target hardware/storage formats:

- **Compiler / Linker (static)**:
  - Places state-owned code (`on <State>`, `state S { fn / const / extern "asm" }`, `impl Machine::State { fn / const / extern "asm" }`, `[overlay_asm]`) into its owning `#[swap_boundary]` blob.
  - For unannotated internal helpers called from multiple boundaries `S`: keeps one shared copy when a single minimum ancestor `P ∈ S` calls it (including `Resident`), and automatically clones into the **minimal covering subset of `S`** when `LCA(S) ∉ S` (incomparable sibling boundaries) so unrelated sibling overlays never pay code or *Uchiguri* RAM for helpers they do not call.
  - Packs mutually exclusive sibling blobs top-down into the same target `space` / bank without manual slot addresses.
  - Lays out state-scoped `static mut` buffers (`state S { #[space(Bank)] static mut BUF: ...; }`) as a sibling-sharing tree inside their target RAM/bank space.
  - Emits safe Resident transition trampolines (`__aun_tr_*`) that tail-jump out of an active overlay before swapping, ensuring running code never overwrites itself.
- **Application / HAL (runtime)**:
  - Reads data from disk, cartridge ROM, or RAM disk.
  - Handles decompression (ZX0, LZ, RLE) and direct VRAM/hardware transfers.
  - Implements `on_swap(ops: &const [LoadOp])` to fulfill the exact `&const [LoadOp]` list passed by each transition, and uses `on_enter` for state-specific VRAM or custom binary resource setup.

### Organizing State Helpers: `on State` vs. `state S` / `impl Machine::State` vs. Top-Level `fn`

| Placement | Use for | Overlay & RAM behavior |
| :--- | :--- | :--- |
| `on <State> { fn ... }` | Dispatched machine methods (`&self`/`&mut self`) and `on_enter` / `on_exit` hooks | Enters dispatch / SMC table; placed in `State`'s enclosing `#[swap_boundary]` |
| `state S { ... }` / `impl Machine::State { ... }` | Private `fn` / `#[naked] fn`, ROM `const`, and `extern "asm"` owned by `S` (use `impl Machine::State` for separate files) | Does **not** pollute SMC tables; placed once in `S`'s overlay; can directly access `S`'s `static mut` buffers; hidden from `Resident` and sibling states |
| `impl Machine::Parent { ... }` / `state Parent { ... }` | Helpers and ROM `const` tables intentionally shared across all children of `Parent` for disk/ROM deduplication (even if `Parent` itself does not reference them) | Placed once in `Parent`'s overlay; children call helpers and read tables directly with full WPO register ABI (no trampoline) |
| Unannotated top-level `fn` / ROM `const`, `impl Struct { fn ... }`, and `impl Machine { fn ... }` (outside `on`) | General utilities and lookup tables shared across unrelated sibling scenes (e.g. `Front::Oped` and `Play::System`) | All have `owner_state = None`: single copy if a minimum ancestor `P ∈ S` references it (incl. `Resident`), or when pinned via `pub const` / `#[export]`; otherwise automatically cloned into the minimal covering boundaries so `Resident` and non-referencing siblings pay **0 B** code, ROM, and RAM |

### Where to Place `#[swap_boundary]`

Mark scenes or coarse modes—**not** every tiny inner state—with `#[swap_boundary]` (or `#[swap_boundary(SpaceName)]` to target a secondary memory space/bank):

```aun
target pc88sr : z80 {
    space MainRam   @ 0x0100..0xBFFF;
    stack MainStack @ 0xBE00..0xBFFF;

    bank_group HighWindow @ 0xC000..0xFFFF {
        bank HighMainRam @ 0xC000..0xEFFF;
        default HighMainRam;
    }

    on_swap(ops: &const [LoadOp]) => app_swap(ops);
}

machine App {
    state Title { cursor: u8 }; // Resident (fast instant UI)

    #[swap_boundary]
    state InGame {
        score: u16,
        #[space(HighMainRam)]
        static mut STAGE_SHARED: [u8; 256]; // Shared across Stage1/Stage2

        #[swap_boundary]
        state Stage1 {
            hp: u8,
            #[space(HighMainRam)]
            static mut ENEMY_SCRATCH: [u8; 512];
        };

        #[swap_boundary]
        state Stage2 {
            wave: u8,
            #[space(HighMainRam)]
            static mut BOSS_SCRATCH: [u8; 512]; // Overlaid with ENEMY_SCRATCH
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

With this tree:
1. `Title -> InGame::Stage1` invokes `app_swap(ops)` once with `[LoadOp(InGame), LoadOp(Stage1)]`.
2. `Stage1 -> Stage2` invokes `app_swap(ops)` once with `[LoadOp(Stage2)]` only—`InGame`'s code, `score`, and `STAGE_SHARED` stay intact in memory.
3. Moving shared helpers into a common parent state (`on InGame { ... }`) or Resident avoids cross-overlay call errors (see [E005](rules/E005.md)).

### Consuming `manifest.json` in Your Asset/Disk Pipeline

Running `aun build` emits `<stem>.bin`, `ovl_<sanitized_state>.bin`, and `<stem>.manifest.json`. A disk-image or ROM-pack script should consume the JSON manifest rather than hardcoding offsets:

- `blobs`: each `{ id, state, parent_state, space, space_id, origin, size, budget_end, file, asm_files }` tells your disk builder which `ovl_*.bin` corresponds to `op.blob_id`, so `app_swap(ops)` only needs `op.blob_id`, `op.space` (compare against generated `SPACE_<Name>` constants), `op.dst`, and `op.size`.
- `spaces`: verifies target memory windows (`id`, `name`, `kind`, `start`, `end`).
- `states` and `state_buffers`: provides full visibility into the HSM hierarchy and bank/RAM buffer placements.

---

## 3. Data Modeling Without a Heap

### Second-Class References & `Pool<T, N>` / `Handle<T>`

Aun forbids storing `&T` / `&mut T` inside structs or long-lived state fields, and rejects mutable aliasing. Use references purely as short-lived **borrow views**, and store persistent entity links using `Handle<T>` backed by a fixed-capacity `Pool<T, N>`:

```aun
#[layout(soa)]
#[align(256)]
static mut ACTORS: Pool<Actor, 16>;

fn tick_actor(h: Handle<Actor>, world_tick: u8) {
    ACTORS.get_mut(h).age = world_tick; // SoA elements are accessed by field
}
```

Using `Handle<T>` inside entities and state payloads keeps lifetimes explicit, prevents dangling pointers (generational/liveness checks in Debug builds), and eliminates dynamic allocation.

### Choosing Static Containers

Aun combines compiler built-ins with on-demand bundled `.aun` containers (all heap-free and compatible with state-scoped *Uchiguri* overlays):

- **Dynamic spawn/free entities**: `Pool<T, N>` + 1-byte `Handle<T>` (built-in; supports Debug UAF checks and SoA).
- **ISR ↔ main communication**: `Queue<T, N>` (built-in; compile-time SPSC safety).
- **Sequential lists / stacks / overwriting history**: `Vec<T, N>` (`#[iterable]`, Level-1 `get_mut`/`as_mut_slice`) and `Ring<T, N>` (`push_overwrite`, `get_ago`).
- **Flag sets & enum tables**: `BitSet<N>` (`#[iterable]` fast `ctz` traversal), `EnumMap<E, V>`, and `EnumSet<E>` (`#[iterable]`, dense zero-based enums).
- **Key-value lookups & sets**: `LinearMap<K, V, N>` (small `N <= 16`), `SortedMap<K, V, N>` ($O(\log N)$ binary search), or `HashMap<K, V, N>` / `HashSet<K, N>` (power-of-two open addressing with backward-shift deletion; supports scalar and `[u8; M]` keys via `hash_u32`).
- **Priority queues & algorithmic structures**: `BinaryHeap<K, V, N>`, `IndexedHeap<K, N>` ($O(\log N)$ `decrease_key` & removal), `FenwickTree<T, N>` ($O(\log N)$ prefix sums), and `DisjointSet<N>` (Union-Find).
- **Page-aligned 8-bit buffers & SoA arrays**: Annotate hot byte-array fields inside custom structs/containers with `#[align(256)]`, or annotate `static mut ARR: [Struct; N]` with `#[layout(soa)]` and `#[align(256)]`, to enable zero-add page-aligned indexing on Z80.

For the full container catalog, `on_exit` rules, generics, and OOP abstraction patterns (composition, `fn(...)` callbacks, static duck typing), see [Static Containers, Generics, and Abstraction Guide](containers-and-generics.md).

### Sharing text between targets

Keep the source file in UTF-8. Choose the board's display encoding for
user-facing messages, and spell out the encoding of data exchanged with
other programs. For example, put `encoding sjis;` in the X68000 target
and leave the WebAssembly target at its UTF-8 default. Both builds can
use these functions unchanged.

```aun
fn menu_label() -> &const [u8] { "設定" }
fn json_label() -> &const [u8] { utf8"設定" }
```

The menu label takes four bytes on the X68000 and six on the web.
The JSON label always takes six. Keep translated messages in source
text so an unrepresentable character is caught at compile time. Use
`b"\x93\xfa"` when the exact bytes are the contract. In particular,
`b"日"` preserves the source UTF-8 bytes even on an SJIS target.

When migrating old code, check each `b"..."` workaround for mojibake.
Remove the `b` for board-dependent text or replace it with `utf8` for
a fixed UTF-8 format. See [literal syntax](language-reference.md#1-3-literals)
and [ROM budgeting](memory-optimization.md).

### Explicit Widths, Overflow Semantics, and Fixed Point

- **Always state integer widths explicitly** (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`); widen deliberately with `as` rather than relying on hidden C promotion rules (see [E001](rules/E001.md)).
- Choose the arithmetic operator that matches the domain invariant:
  - `+` / `-` / `*`: traps on overflow in Debug builds (best for invariants and array/game state where silent wrap would be a bug).
  - `+%` / `-%` / `*%`: explicit modular wrap-around (counters, hash/LFSR, ring indices).
  - `+|` / `-|` / `*|` / `<<|`: saturating arithmetic (clamping HP, timers, velocities, palette fade).
- Prefer fixed-point (`q8_8`, `q10_6`, or `fixed<Base, Frac>`) for sub-pixel kinematics and sound envelopes so host `aun test` and hardware execution match bit-for-bit.
- Use `const TABLE: [u8; N] = [ ... ];` for read-only lookup tables and `&const [T]` for table parameters so constant data stays out of RAM.
- Split a returned word with `let {hi: u8, lo: u8} = read_pair();` to call the function once and avoid dummy initializers. Mark only the parts you update, as in `let {borrow: u1, mut e: u8} = x - y;`.
- Write `{c, x} = x + y + c`, `{hi, lo} = w` and `x <|< 3` for carries, split words and rotates instead of masks, shifts and wrap comparisons. The [optimization guide](optimization-guide.md#3-3-carry-sums-and-rotates) lists their cost per target.

---

## 4. Hardware Safety & Incremental Migration

### Bank Switching and Interrupt Discipline

- Bind banked globals/buffers (`#[space(HighMainRam)] static mut ...;`) and bank-dependent `extern "asm"` routines (`requires bank(VramAlu), di`) cleanly so bank mismatches become compile-time errors (see [E004](rules/E004.md)).
- Protect ISR-owned shared state with `#[owned_by(IrqSource)]` so main-thread reads/writes require `critical { ... }` (which automatically elides redundant `di`/`ei` when nested or already inside an ISR), and use lock-free `Queue<T, N>` rings (`push`/`pop`/`is_empty`/`len`) for zero-`di` single-producer/single-consumer ISR-to-main communication.
- Annotate time-critical entry points (such as VBlank handlers) with `#[budget(8000T)]` or `#[budget(vblank = 4500T)]` and bound loops with `#[max_iters(N)]` so static WCET verification catches timing regressions at compile time.
- If two mutually exclusive routines share a switchable window, keep `with bank(...)` tightly scoped around the hardware access rather than holding an overlapping bank across unrelated logic.

### Incremental Adoption in C (`SDCC`) and `.s` Projects

You do not need to rewrite an entire retro project in Aun at once:

1. **Wrap existing assembly cleanly** with `extern "asm"` declaring exact register parameters/returns (`in A`, `in HL`, `in DE`) and accurate `clobbers(...)` (see [E003](rules/E003.md)):
   - **Type pointer parameters as `&T` / `&mut T`** (e.g. `fn _gfx_fill_rect(op: &mut GfxFillOp in HL)` called with `&mut op`) instead of `u16` + `addr_of(op)`. The generated code is identical and the ASM side does not change, while the boundary becomes type-checked (`&mut` when the routine may write the struct, `&` when read-only).
   - **Omit legacy C ABI parameters the assembly ignores.** If a legacy routine never reads a fixed-address context pointer (such as `GameState *gs`), drop it from the `extern "asm"` declaration so callers do not emit a dead register load at every call site.
2. **Share struct layouts with assembly only through `#[export_asm_layout]`**:
   - Mark structs shared between Aun and `.s` with `#[export_asm_layout]` and reference only the generated `*_OFF_*` equates and enum values in `.s` files — never hand-written byte offsets.
   - Avoid layout-transforming features (`machine`, SoA `Pool`, `#[bits]`) on types whose memory layout is accessed directly by assembly.
3. **Assign assembly files to overlay subtrees** when migrating banked/overlay scenes:
   - In source: `#[overlay(App::InGame)] extern "asm" { ... }`
   - In `aun.toml`: `[overlay_asm]` mapping `"App::InGame" = ["asm/ingame.s"]`
   - On CLI: `aun build --asm App::InGame=asm/ingame.s ...`
   - Configure `.s` `.include` search roots (`asm_include_dirs` / `-I <dir>`) and optional `startup_asm` / `crt0` startup files in `aun.toml` or on the CLI.
   - **Call same-overlay Aun handlers directly from `[overlay_asm]`** rather than routing through a resident relay and machine dispatch that lands back in the same overlay. If the handler only needs an index the assembly already holds (e.g. an entity index), pass the index directly instead of passing a pointer and converting it back.
4. **Pass typed callbacks and API tables cleanly**:
   - For pure Aun callbacks and portable dispatch tables, prefer target-independent **`fn(T, ...) -> R`** function pointers (e.g. `type ByteSink = fn(u8);`) so callers do not hardcode target register bindings.
   - When a resident image hands assembly services to a separately linked scene, define a typed struct using `extern "asm" fn(...) -> ... clobbers(...)` function pointers and `&volatile T` references (e.g. `struct Api { wait_vsync: extern "asm" fn(prev: u8 in A) -> u16 in DE clobbers(..), vrtc_ticks: &volatile u16, .. }`) instead of raw `u16` addresses with `unsafe { call_u16(..) }` and ASM call shims.
5. **Export Aun modules to an existing C linker (`--format sdasz80`)**: mark C-facing entry points as `pub fn` (keep Aun-only cross-module helpers `pub(crate)`), and annotate any C-called interrupt routine `#[isr_entry]` so *Uchiguri* isolates its RAM completely from main-thread frames.

### Optional driver logging with `#[weak]`

Use a weak default when the firmware build determines whether a driver
records transactions. Keep the default next to the driver and include the
override only in builds that need logging. For a logger that users can
toggle at runtime, put the runtime check inside the override.

```aun
mod usb {
    #[weak(usb_send)]
    pub fn trace(ep: u8, buf: &[u8]) {}

    pub fn send(ep: u8, buf: &[u8]) {
        trace(ep, buf);
        // Start the transfer here.
    }
}

mod logger {
    static mut LAST_EP: u8 = 0u8;

    #[override(usb_send)]
    fn record(ep: u8, buf: &[u8]) { LAST_EP = ep; }

    pub fn last_endpoint() -> u8 { LAST_EP }
}
```

Choose a driver-specific key such as `usb_send` when the two modules use
different function names. For a shared public symbol, plain `#[weak]`
and a matching public definition suffice.

Pass values the driver already has. A volatile register read in a call
argument still runs even if the hook is empty. Keep diagnostic reads,
formatting and buffer copies inside the override. To check the cost on
your target, compare release builds with the empty hook call present and
removed. See [Optional hooks](language-reference.md#8-4-optional-hooks)
for signature and selection rules.

### Suggested Development Loop

1. Write `#[test]`, `#[cfg(test)]`, and `#[mock("extern_sym")]` unit tests (with optional multi-file `test_sources = [...]` in `aun.toml`) and run **`aun test`** (or **`aun test --strict-externs`**) on the host interpreter for fast logic, extern-mocking, and state-transition verification (including full LCA `on_enter`/`on_exit` hook traces).
2. Run **`aun build`** (with `aun.toml` for multi-file and overlay `.s` projects) to produce binary/overlay images and `manifest.json`.
3. Inspect memory layout, stack worst-case depth, path-sensitive WCET, and symbol maps with **`aun inspect`**, tightening state splits, `#[max_iters(N)]` bounds, or bank buffers whenever budgets grow.
4. **Synchronize emulator/hardware integration tests to frame boundaries**: optimizer improvements shift per-frame timing, so tests that poke RAM mid-frame can have writes overwritten by the in-flight frame. Wait for a frame/tick boundary before mutating test state, and hold inputs until the game observes them rather than for a fixed number of frames.

For full syntax rules, see [Language Reference](language-reference.md) and [Target Definitions and Uchiguri RAM](target-and-memory.md).

## Decimal scores and display

Prefer [packed BCD](bcd.md) when a score or counter primarily uses decimal
addition, clamping and display. For example, `let score: bcd<8> = 0;` supports
`score = score +| bonus`, decimal `score >> 2u8`, and
`score.to_ascii(&mut digits)` with `digits: [u8; 8]`. A bonus must have the
same BCD width, or be explicitly converted with `as bcd<8>`.
All widths 1 through 16 work. When either width meets the required range,
consider an even digit count: `bcd<7>` and `bcd<8>` both use four bytes, while
the even width avoids unused-nibble masking. Keep binary integer math for
multiplication and division, and measure the full workload before converting
an existing counter.

For a right-aligned score, walk `score.digits_lsd()` and move the drawing
position left after each numeric digit. There is no preliminary application
length pass or conversion buffer. Use `digits_msd()` for a forward display,
and the `_padded` forms when all declared digits, including zeroes, are wanted.
The compiler snapshots and validates once and reuses packed bytes across
adjacent digits; repeated `.digit(i)` calls cannot provide that same cost.
