---
id: ir-and-interpreter
title: Middle-End IR and Host Interpreter
summary: Target-independent MIR/SSA representation, optimization pipeline, and aun test interpreter.
category: guide
---
# Aun Intermediate Representation (`aun-ir`) and Host Interpreter (`aun-interp`)

This document specifies the target-independent middle-end IR (`aun-ir`), its optimization pipeline, and the built-in host interpreter (`aun-interp`) powering `aun test`.

---

## 1. Design Goals of `aun-ir`

1. **Target-independent**: Represents programs for all 11 architectures without naming CPU registers (except in `extern "asm"` declarations and `InlineAsm`).
2. **SSA values plus explicit memory**: Values are SSA registers (`ValueId`). Locals (`SlotId`) and globals are memory places with their own instructions, so *Uchiguri* RAM allocation can work on them. SSA construction (`ssa.rs`) promotes locals to values and introduces `Phi`; its destruction returns to locals before code generation.
3. **First-class domain operations**: State transitions, bank scopes, critical sections, pools, queues, and dynamic checks stay visible in the IR, so passes can optimize or remove them before they become machine code.

---

## 2. IR Structure (`crates/aun-ir/src/lib.rs`)

### 2.1 Program Module (`IrProgram`)
- `target`: Parsed memory spaces, bank groups, interrupt controllers, stacks, and overlay slots.
- `structs`, `enums`, `machines`: Type layouts. A `MachineDef` has the shared fields, the state tree, the transition bitmask per source state, and the offsets of the state tag and of the overlaid state payload.
- `globals` (`IrGlobal`): Static variables with type, placement (`space`, `fixed_addr`, `align`, `in_rom`, `soa`), owning state, and initial bytes.
- `functions` (`IrFunction`): A CFG of `BasicBlock`s with local slots and function attributes (`#[reentrant]`, `#[interrupt]`, `requires`, space, inline hint, per-function `opt_goal`, loop bounds, ...).
- `externs`, `fn_ptr_sigs`: Register-explicit FFI declarations and function-pointer signatures. `naked_*` fields hold `#[naked]` bodies and their dispatch entries.
- `sites`, `source_files`: Source spans. A `site_id` is an index into `sites`.
- `opt_goal`, `entry_fn`, `pre_init_fn`: Default optimization goal, and the pinned entry and pre-initialization functions.

`IrType` covers `Unit`, `Never`, `Bool`, `Int`, `Enum`, `Fixed`, `Bcd`, `Struct`, `Machine`, `Array`, `Pool`, `Queue`, `Handle`, `Ref`, `VolatileRef`, `FnPtr`, `Slice`, and `ConstSlice`.

### 2.2 Instructions (`IrInst`)

| Group | Instructions |
| --- | --- |
| Constants and arithmetic | `ConstInt`, `ConstBool`, `BinOp`, `UnOp`, `AddCarry`, `BitCount`, `Cast`, `FixedInt`, `Select` |
| Packed decimal | `BcdCompare`, `BcdRight`, `BcdFromInt`, `BcdChain`, `BcdChainConst`, `BcdByte`, `BcdShiftByte` |
| Locals and memory | `LoadLocal`, `StoreLocal`, `AddrLocal`, `AddrGlobal`, `FieldAddr` (constant byte offset), `IndexAddr`, `LoadPtr`, `StorePtr`, `MemSet`, `MemCopy`, `MemFill` |
| Slices | `MakeSlice`, `SlicePtr`, `SliceLen` |
| Calls | `Call`, `ExternCall`, `AddrFn`, `CallIndirect`, `InlineAsm` |
| State machines | `StateTransition`, `StateDispatch`, `StateTag` |
| Pools and queues | `PoolAlloc`, `PoolFree`, `PoolElemAddr`, `QueuePush`, `QueuePop`, `QueueIsEmpty`, `QueueLen` |
| Hardware | `PortIn`, `PortOut`, `PortBitIn`, `PortBitOut`, `BankEnter`, `BankExit`, `CriticalEnter`, `CriticalExit`, `DelayCycles` |
| Checks | `Check`, `Assert`, `Panic` |
| SSA | `Phi` |

- `BinOp` has an `ArithMode`: `Checked` (default), `Wrapping`, or `Saturating`.
- `AddCarry` yields either the sum or the outgoing carry of `lhs + rhs + carry` (or the difference and borrow). A backend declares the widths it selects itself in `TargetOptProfile::native_add_carry`. It receives those steps when their carry-out is used, with the two halves adjacent, and emits both at once (`add_carry::Steps`). All others become wrapping additions and comparisons in MIR.
- `IrBinOp::RotL` appears only after the rotate pass below. Before it, a rotate is a pair of shifts.
- `StateTransition { from_state, to_state, field_vals, .. }`: `from_state` is `Some` when the source state is known statically, which needs no runtime check.
- A `#[layout(soa)]` pool or array has no instruction of its own. The front end lowers it to one global array per field (`__soa_<NAME>_<field>`).

#### Dynamic checks
Every check carries a `site_id` that maps to `file:line:col` in `.sym`.
- `Check { cond, code, kind, .. }` traps with a `PanicCode` when the condition is false. `kind` is a `CheckKind` (`Bounds`, `Transition`, `Overflow`, `Bank`), or none for checks that are never disabled.
- `Assert` has an `AssertKind`: `User` (`assert!`), `Range` (range annotations), or `Bounds` (sub-slices).
- Checked arithmetic, indexing, and pool access are checked by their own instructions, from the operation's mode, array length, or pool capacity.

#### Terminators (`Terminator`)
`Goto(BlockId)`, `Branch { cond, then_bb, else_bb }`, `Switch`, `Return(Option<ValueId>)`, and `Unreachable`.

---

## 3. Middle-End Pipeline (`crates/aun-ir/src/pipeline.rs`)

Every backend calls the same preparation function. A `TargetOptProfile` states what the target can do natively; anything it cannot do is lowered to portable IR. The passes run in this order:

1. **State-transition expansion** (`transition.rs`): exit hooks, tag write, payload copies, and entry hooks (skipped on Z80, which lowers transitions itself).
2. **Critical sections** (`critical_context.rs`): removes nested ones.
3. **Check selection** (`checks.rs`): drops the check categories that the build disables and turns enabled overflow checks into guards.
4. **Portable lowering** of saturating (`saturating.rs`), carry (`add_carry.rs`) and decimal (`bcd.rs`) operations that the target lacks.
5. **Main optimizer** (`opt/`, `ssa.rs`, `sccp.rs`, `gvn.rs`, `licm.rs`, `osr.rs`, `vrp.rs`, `inline/`, `finite.rs`, `specialize.rs`, `tabulate.rs`).
6. **Assertion stripping**: disabled `Assert`s are removed only now, so that the optimizer can use the ranges they state.
7. **Portable bit counting** (`bitcount.rs`), then **parameter splitting** (`slice_params.rs`): slices become a pointer and a length.
8. **Overlay helper cloning** (`overlay.rs`): copies helpers that several overlays need into each of them.
9. **Loop optimization** (`loop_opt/`), and in release builds merging of adjacent bank scopes and `Select` formation (`select.rs`).
10. **Target hook and scheduling** (`schedule.rs`, `loop_shadow.rs`), then **rotate formation** (`rotate.rs`): `(x << a) | (x >> b)` becomes `RotL` for the widths the target supports.
11. **ISR splitting** (`call_graph.rs`): gives an ISR its own copy of reentrant functions it shares with the main thread.
12. **Switch lowering**: `Switch` becomes branches on targets without a native lowering. The others also get dense compare chains promoted to `Switch`.
13. **Whole-program dead code elimination**.

RAM layout and stack verification are not part of this pipeline. Each backend does them in its own layout pass. See [Compiler Internals](internals.md) for details of the passes and of the backends.

---

## 4. Host Interpreter (`aun-interp`) & `aun test`

`aun-interp` executes `aun-ir` directly on the host machine (before target-specific lowering) with zero external dependencies.

### 4.1 Test Syntax
```aun
#[test]
fn ball_launches_from_shooter() {
    let mut ball = Ball::new();
    ball.transit(InShooter { power: 10 });
    let inp = InputState { plunger: 0 };
    ball.step(&inp);
    assert!(matches!(ball, Ball::InPlay(_)));
}

#[test]
#[should_panic(InvalidTransition)]
fn reject_illegal_ball_transition() {
    let mut ball = Ball::new(); // starts in Inactive
    ball.transit(MagnetHeld { hold_timer: 10 }); // must trap
}
```

### 4.2 Mocking Hardware I/O and `extern "asm"` FFI
To test hardware-facing logic on the host without an emulator:
- **Mock FFI**: Functions marked `#[mock(hal_wait_vsync)]` inside `#[cfg(test)]` modules substitute for `extern "asm"` declarations during `aun test`.
- **Mock I/O Ports**: `aun-interp` maintains a virtual 256-port I/O bus; tests can register port read/write hooks or inspect recorded `io_out(port, val)` sequences.
- **Virtual Memory Spaces & Banks**: `aun-interp` enforces bank mapping state dynamically, catching any out-of-bank access even across dynamic boundaries.

### 4.3 Rich Diagnostics & Transition Traces
When a test fails or traps:
- Prints the exact `PanicCode`, `site_id`, source file/line, and Aun call stack.
- Prints a **state transition history** for every active `machine` (e.g., `Ball: Inactive -> InShooter (step 1) -> InPlay (step 4) -> [INVALID: MagnetHeld]`).
- `aun test --trace` dumps full state transition logs and virtual port I/O events for debugging.

## Packed decimal lowering

`IrType::Bcd { digits }` has aggregate storage of `ceil(digits/2)` bytes.
The frontend shares whole-value helpers for [BCD](bcd.md), with value-copy
parameters and hidden result pointers. `BcdByte` computes a canonical packed
byte plus decimal carry/borrow in bit 8; `BcdShiftByte` rotates one nibble
through a byte pointer and returns the outgoing digit. It writes memory and
must invalidate aliasing load facts. `Check` carries a boolean condition,
runtime source-site value, panic code and optional check category. Disabled
category checks are removed before optimization; validity checks have no
optional category. Constant decimal byte operations and proven successful
checks can be folded away. The interpreter implements the decimal semantics
directly. `aun_ir::bcd::lower_portable` expands the byte primitives for backends
without native decimal instructions; Z80 selects its native instructions.

`BcdChain` performs low-to-high multi-byte addition/subtraction at the declared
decimal precision and returns a u8 overflow/borrow flag. It reads each pair
of input bytes before the corresponding output store. Frontend operands are
snapshots, so redirecting wrapping/saturating results to their destination
preserves value semantics even with aliases. Every output byte is canonical,
including the odd-width final nibble. This memory-writing operation must
invalidate aliasing load facts and participate in register-clobber/stack
analysis. Z80 selects a continuous flag carry chain; portable lowering expands
it into byte arithmetic and ordinary memory operations. Checked failure policy
and input validation remain outside the instruction-selection operation.
