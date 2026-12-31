---
id: m68k-backend
title: Motorola 68000 (m68k) Backend Design
summary: Motorola 68000 big-endian codegen, 32-bit address space, even-aligned Uchiguri RAM layout, built-in assembler, lightweight 68000 VM, and --format md / --format x (Human68k) packaging.
category: guide
---
# Aun Motorola 68000 Backend (`aun-m68k`)

`aun-m68k` targets the plain **Motorola 68000** CPU (`target <board> : m68k`). Board- and OS-specific differences (Mega Drive / Genesis, Neo Geo MVS, Sharp X68000 / Human68k, Amiga, etc.) are expressed through target memory spaces, `volatile static mut` MMIO addresses, inline `asm!` register I/O, and output packaging formats (`--format bin`, `--format md`, `--format x`).

## 1. Architecture & Data Layout

- **Target Syntax**: `target <board> : m68k` (default variant `68000`; future CPU generations such as `68010`/`68020` will use `m68k(<variant>)`).
- **68000–68060 Compatibility**: Avoids instructions unimplemented on 68060 (such as `MOVEP`) and self-modifying code so generated images run cleanly from 10 MHz 68000 through 68060.
- **Big-Endian & 32-Bit Addresses**: `DataLayout { pointer_bytes: 4, slice_bytes: 8 }`. `space` ranges and `@ 0xXXXXXXXX` fixed MMIO addresses accept full 32-bit values (e.g. `$00C00000` VDP/GVRAM, `$00E80000` X68000 I/O, `$00FF0000..$00FFFFFF` Work RAM).
- **Even Alignment & Static Alignment Proof**: All 16-bit and 32-bit globals, locals, SSA values, ROM tables, and stack frames are aligned to even addresses to satisfy 68000 hardware alignment rules. Multi-byte ROM/RAM initializers are converted to big-endian byte order automatically. Whole-program greatest fixed-point alignment propagation (`compute_program_even_params`) plus explicit `#[align(N)]` struct metadata and per-function static even-alignment proof emit direct `MOVE.W`/`MOVE.L` pointer loads/stores and longword `MOVE.L`/`CLR.L` bulk copies/clears whenever alignment is proven, while safely falling back to byte-wise sequences for odd packed struct fields and unaligned pointer callers.
- **`A5`-Relative 64 KiB `.data`/`.bss`/RAM Addressing**: Startup and ISR entries pin `a5` 32 KiB into its window: at `ram_start + 0x8000`, or under `--format x` at `__aun_bss_base + $8000` minus up to 16 KiB so that the end of `.data`, which holds the smallest initialized globals, is covered too. The layout places *Uchiguri* function frames first followed by main-RAM/`.bss` globals sorted by ascending size so hot frames and small globals use compact, relocation-free `d16(a5)` / `(a5)` addressing (automatically falling back to 32-bit absolute addressing for buffers past 64 KiB and reloading `a5` whenever `asm!`, `extern`, or register-bound indirect calls touch or clobber `a5`).
- **Calling Convention & Register Allocation**:
  - Direct calls (`BSR`), HSM `StateDispatch`, and typed `fn(...)` indirect calls share a uniform ABI: the first up-to-3 scalar/pointer arguments are passed in `d0`, `d1`, `d2` (scalar return in `d0`; aggregates by pointer / hidden `__sret`). Address-taken functions with `<= 3` scalar parameters require no indirect thunk; larger signatures emit a minimal `__ind_*` stack-copy fall-through thunk.
  - Cross-block scalar local slots and hot cross-block SSA values prefer caller-saved `d2` (and `a3`/`a2` for call-free base pointers) whenever live ranges never cross a call or clobber, falling back to callee-saved `d3`..`d7` and `a6`/`a4` (with physical-register-aware zero-copy `LoadLocal` aliasing and direct `StoreLocal` fusion). Functions saving `>= 3` callee-saved registers use compact `MOVEM.L <reglist>, -(sp)` / `MOVEM.L (sp)+, <reglist>` prologues and epilogues, CFG shrink-wrapping (`codegen/shrink_wrap.rs`) moves cold-only saves/restores off fast paths into disjoint cold subgraphs while preserving exact LIFO stack discipline, and eligible tail calls lower directly to `BRA` after register restoration.
  - Struct `FieldAddr` offsets fitting signed 16-bit displacement fold directly into native `d16(An)` loads/stores, and 1-byte array `IndexAddr` operations fold into native 68000 indexed addressing `d8(An, Xn.w|l)` (using `.l` for unsigned `u8`/`u16` indices to avoid 68000 sign-extension on values `>= 0x8000`, and `.w` for signed `i16`).
  - Intra-block SSA temporaries use caller-saved `a2`/`a3` for block-local pointer chains and `d2` for scalar temporaries with zero prologue overhead. Immediate scalar constants and constant/static/MMIO pointer expressions (`GlobalAddr`, `ConstInt -> Ref`, `FieldAddr`) are rematerialized directly at uses without `.bss` frame spills; zero-extension widths (`zext_reg_bits`) are tracked across narrow loads, casts, and calls to eliminate redundant clearing (`moveq #0` / `andi.l`) and register shuffles.
  - Single-bit branch tests lower to `TST.{B,W,L}` + `BMI`/`BPL` for sign-bit masks (`0x80`/`0x8000`/`0x80000000`) and `BTST #k, <ea>` + `BEQ`/`BNE` for other single-bit masks on both registers and memory EAs. Memory read-modify-write patterns lower directly to in-place `ADDQ`/`SUBQ`, `BSET`/`BCLR`/`BCHG`, `ANDI`/`ORI`/`EORI`, and memory-dest ALU instructions, and non-volatile load-then-store sequences lower to single-instruction 68000 memory-to-memory `MOVE.{B,W,L} <src_ea>, <dst_ea>`.
  - A strictly local per-function encoding peephole (`aun-m68k::peephole` via `aun_ir::lir_opt::run_parallel_text_peephole`) folds `clr.l dN -> moveq #0, dN`, `moveq`, register ping-pong, `d16(a5)` store-to-reload pairs, direct `bsr; rts -> bra` tail calls, and redundant `tst.{b,w,l}` instructions after CCR-setting ops. Each function body starts with a `; frame lo..=hi` comment naming its own static frame: within that range the pass lets straight-line readers use the register just stored, and drops stores the function never reads back.
- **Arithmetic, Fixed-Point, Pool/Queue & Timing**:
  - Hardware `MULU.W`/`MULS.W` and `DIVU.W`/`DIVS.W` for 16-bit integer ops with direct immediate/register/memory `<ea>` operands and same-block `Div`+`Rem` CSE (including VRP-narrowed `u8`/`u16` pairs) producing both quotient and remainder (`SWAP D0`) from a single division; single-use non-volatile `LoadPtr` values fold directly as 68000 memory-source operands into `ADD`/`SUB`/`AND`/`OR`/`MUL`/`DIV`/`CMP`/`CMPI`/`TST`; shared on-demand 32-bit runtime helpers (`__aun_mul32`, `__aun_udiv32`, `__aun_sdiv32`, `__aun_mulhi_u32`, `__aun_mulhi_s32`) that preserve `d3-d7/a0-a6`; Granlund–Montgomery constant 32-bit division (`aun_ir::const_div`) and power-of-two shift/mask fast paths; shift fast paths (`SWAP`+`CLR.W`/`EXT.L` for `<< 16`/`>> 16`, two-step `9..=16`, `MOVEQ` `17..=31`); branchless `Scc` comparisons and `-> bool` casts; `DBRA` loops for `MemCopy`/`MemSet`/`MemFill`.
  - Full lowering for 16-bit and 32-bit `fixed<T, N>` arithmetic/casts/integer extraction, `Pool<T, N>` (with debug bounds/UAF/double-free traps), lock-free SPSC `Queue<T, N>`, `delay_cycles`, and `bcd<N>` (via portable IR lowering).
- **Dense Jump Tables (`Terminator::Switch` & HSM `StateDispatch`)**: `aun-ir` promotes dense `u8` equality chains (`>= 4` arms and `>= 50%` density) into `Terminator::Switch`, and `>= 4`-state HSM dispatch tables lower identically to $O(1)$ tables of 16-bit offsets from the table (`lea tbl(pc), a0; move.w (a0, d0.w), d0; jmp (a0, d0.w)`), which need no relocation. A function too large for 16-bit offsets uses 32-bit `.long` addresses instead, relocated under `--format x`.
- **3-Tier Branch Sizing & Automatic Relaxation**: Unsized `BRA`, `BSR`, and `Bcc` start at 2-byte `Short` (`disp8`), monotonically promote to 4-byte `Word` (`disp16`), and automatically relax to 32-bit `JMP`/`JSR` (recording `.X` relocations and emitting a compiler warning) only when a target exceeds ±32 KiB. Explicit `.s`/`.w` suffixes in inline `asm!` are preserved verbatim.
- **Inline Assembly (`asm!`)**: Supports register-bound inputs and outputs on `d0`..`d7` (1, 2, or 4 bytes) and `a0`..`a6` (2 or 4 bytes), plus `TRAP #0..#15` (e.g. Human68k IOCS `trap #15`), `.word $FFxx` (Human68k DOS calls), `Scc`, all 16 `DBcc` conditions (including the `DBRA`, `DBHS` and `DBLO` aliases), general `MOVEM.{W,L}` register lists, `PEA`, `MOVE SR/CCR/USP`, `BTST`/`BCHG`/`BCLR`/`BSET`, `LINK`/`UNLK`, `EXG`, `label(pc)` PC-relative addressing, and `d8(An, Xn.W|L)` indexed addressing.

## 2. Vector Table, Interrupts, and Static Stack Proof

- **Bare-Metal (`--format bin`, `--format md`)**:
  - Emits the standard 256-byte 68000 vector table at `$000000..=$0000FF` (initial SSP, initial PC `__aun_start`, autovector IRQs Level 1..7 at `$000064..=$00007C`).
  - `#[interrupt(VBlank)]` (Level 6, `$000078`), `#[interrupt(HBlank)]` (Level 4, `$000070`), and `#[interrupt(Ext)]` (Level 2, `$000068`) save and restore `D0-D7/A0-A6` via `MOVEM.L`, run in disjoint *Uchiguri* RAM partitions, and return via `RTE`.
- **Dynamic OS-Hosted ISRs, Register-Bound Traps & External Entries (`--format x`, bare `#[interrupt]`, `#[isr_entry]`, `#[naked]`)**:
  - No static `$000000` vector table is emitted under `--format x`.
  - Any `#[interrupt(Source)]` or bare `#[interrupt]` function emits `movem.l <mask>, -(sp)` at its own entry symbol, reloads `a5`, and returns via `movem.l (sp)+, <mask>; rte` while retaining full *Uchiguri* ISR RAM isolation (and `#[owned_by]` / `critical` checking for named sources).
  - Non-naked `#[interrupt]`, `#[isr_entry]`, and `#[export]` functions on `m68k` may bind custom register ABIs (`in d0..d7` / `in a0..a6`, `-> T in REG`): all registers except the declared return register are automatically saved/restored, `a5` is reloaded on entry, and `rte` (for `#[interrupt]`) or `rts` (for external entries) is emitted.
  - `#[naked]` functions emit raw `asm!` bodies with `@aun_sym(...)` symbol expansion as a low-level ABI escape hatch.
  - Its runtime 32-bit relocated address can be taken via a function pointer (`let h: fn() = on_vdisp; let addr: u32 = h.addr();`) and installed at runtime (e.g. via Human68k DOS `_INTVCS` `$FF25` or direct vector table update in supervisor mode).
- Worst-case stack depth (4 bytes per `JSR` + 66 bytes per IRQ) is statically checked against the declared `stack` budget.

## 3. Packaging (`--format md` & `--format x`)

- Default `aun build` emits `.bin`, `.elf` (`EM_68K = 4`), `.asm`, and `.sym`.
- **`--format md` (Mega Drive / Genesis)**: `aun build --release --format md examples/megadrive.aun` packages a Sega Mega Drive / Genesis `.md` ROM (`SEGA MEGA DRIVE` header at `$000100..=$0001FF`, 64 KiB padding, big-endian 16-bit checksum at `$00018E..=$00018F`).
- **`--format x` (Sharp X68000 / Human68k `.X`)**:
  - Emits a standard 64-byte big-endian `HU` (`0x4855`) header, contiguous relocatable `.text` + `.data`, Human68k delta relocation table (16-bit even deltas and `0x0001` + 32-bit long-delta escapes), and `.bss` size header field without storing zero-filled BSS bytes in the `.X` file.
  - Enters in Human68k user mode (no `$000000` vector table, no privileged `ori.w #$0700, sr`, preserves Human68k's stack pointer), zeroes `.bss`, calls `main`, and exits via DOS `_EXIT` (`$FF00`, or `_EXIT2` `$FF4C` when `main` returns an integer or on panic/assert failure).
  - Dual-mode `CONFIG.SYS` (`DEVICE=`) / command-line `.X` device drivers: defining `#[naked] #[export("__aun_x68k_header")]` places the device driver header at `.text` offset `0` before `__aun_start` (with `HU` `entry_addr` automatically pointing to `__aun_start`, and `.long {fn}` pointers relocated). Inline `asm!` may also reference `__aun_bss_base` and `__aun_bss_end` to compute resident sizes or clear `.bss` during `CONFIG.SYS` `INIT`.
  - Fixed MMIO addresses (`@ 0xE80000`, `@ 0xC00000`, etc.) are never added to the relocation table.
- Built-in lightweight 68000 VM (`crates/aun-m68k/tests/support/m68k_vm.rs`) enforces even alignment on every 16/32-bit memory access and verifies both Mega Drive ROM execution and relocated Human68k `.X` execution under `cargo test -p aun-m68k`.

## 4. Bundled m68k / X68000 Thin Wrapper Libraries (`lib/m68k/`)

Reusable low-level `.aun` thin wrappers live under `lib/m68k/`:

- `lib/m68k/mem.aun`: Direct 68000 raw-address reads and writes (`read_{u,i}{8,16,32}`, `write_{u,i}{8,16,32}`) for runtime 32-bit pointers (e.g., OS-provided buffers or dynamically discovered structures).
- `lib/m68k/x68k/dos.aun`: Thin F-Line (`$FFxx`) wrappers for Sharp X68000 Human68k DOS calls (`_EXIT`, `_EXIT2`, `_KFLUSH`, `_PUTCHAR`, `_PRINT`, `_SUPER`, `_INTVCS`, `_KEEPPR`, `_INTVCG`, `_CHDIR`, `_OPEN`, `_CLOSE`, `_READ`, `_WRITE`, `_SEEK`, `_CURDIR`, `_MFREE`, `_FILES`, `_NFILES`, `_GETPDB`).
- `lib/m68k/x68k/iocs.aun`: Thin `TRAP #15` wrappers for X68000 IOCS calls (`_B_INTVCS`, `_B_SUPER`, `_B_KEYINP`, `_B_KEYSNS`, `_BITSNS`, `_CRTMOD`, `_B_CURON`, `_B_CUROFF`, `_JOYGET`, `_VDISPST`, `_ONTIME`, `_G_CLR_ON`, and `_SCSIDRV` `$F5` subfunctions `s_reset`/`s_select`/`s_cmdout`/`s_datain`/`s_dataini`/`s_dataout`/`s_stsin`/`s_msgin`/`s_phase`/`s_inquiry`).

For Human68k console text, set `encoding sjis;` in the target or use
an explicit literal such as `sjis"設定\r\n\0"`. The DOS `print(ptr: u32)`
wrapper takes the address of a NUL-terminated buffer. Supply the final
`\0` yourself and avoid embedded NULs. For `write(handle, buf_ptr, len)`,
omit the terminator and pass the encoded byte count. For example,
`sjis"設定\r\n"` is six bytes including CR and LF. Verify that the intended
machine has glyphs for any CP932 extension characters you use.

Use `dos::kflush(0u16)` to discard queued input after polling the key
matrix. The one-word wrapper ignores mode 10 because it requires a line buffer.
For IOCS supervisor switching, `iocs::b_super(0u32)` passes zero in A1.
Save the returned SSP and pass it back to leave supervisor mode only
if the call actually entered it (a return value of -1 means already privileged).

When polling one byte, branch directly on a mask such as
`(PORT & 0x20u8) != 0u8`. A single-use volatile byte read can become
a memory `btst` without an intermediate RAM store. A wider volatile
read must retain its original access width.

Projects can pull the tree into a local module with `include!`:

```rust
mod m68k {
    include!("../third_party/aun/lib/m68k/mod.aun");
}
```

### Human68k device drivers

For a dual-mode driver, put the header in a naked export. Use symbol
references so the loader relocates both pointers at the actual load base.

```aun
#[naked]
#[export("__aun_x68k_header")]
pub fn header() clobbers() {
    asm!(
        ".long $FFFFFFFF\n.word $8000\n",
        ".long {strategy}\n.long {dispatch}\n",
        ".byte $41,$55,$4E,$20,$20,$20,$20,$20\n",
    );
}
```

Declare the strategy callback as `#[export] fn strategy(req: u32 in a5)`
and the dispatch callback as `#[isr_entry] fn dispatch()`. Both return
with `rts`. Use `#[interrupt]` for a trap handler that returns with `rte`.

Command-line launch enters `__aun_start` after the header. Under
`CONFIG.SYS DEVICE=`, startup is skipped. Preserve the request pointer
before clearing `[__aun_bss_base, __aun_bss_end)` in INIT. Keep that
pointer and the clear loop in registers because static local frames are
also inside BSS. Report the relocated `__aun_bss_end` to the OS. For
`dos::keeppr`, subtract the loaded image base to obtain a byte count.
The executable test in `crates/aun-m68k/tests/m68k_driver.rs` exercises
both paths at two load addresses.
