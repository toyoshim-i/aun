---
id: language-reference
title: Aun Language Reference
summary: Lexical structure, grammar, types, second-class references, state machines, modules, and FFI.
category: guide
---
# Aun Language Reference

This document specifies the lexical structure, grammar, type system, borrow rules, first-class state machines, and FFI semantics of **Aun** (`.aun`).

---

## 1. Lexical Structure

### 1.1 Comments and Whitespace
- Line comments: `// ...`
- Block comments (nestable): `/* ... */`
- Whitespace: ASCII space, tab, `\r`, `\n`.

### 1.2 Identifiers and Keywords
- Identifiers match `[A-Za-z_][A-Za-z0-9_]*`.
- Reserved keywords (`di` and `volatile` are contextual identifiers rather than reserved keywords; `goto` is reserved but unused):
  ```text
  as       asm      bank     bank_group  bool     break    const
  continue default  else     enum        extern   false    fn
  for      goto     if       impl        in       interrupt_controller
  let      loop     machine  match       mod      mut      on
  overlay_slot      pub      requires    return   self     Self
  space    stack    state    static      struct   switch   target
  transit  transitions       true     type        unsafe   use
  while    with
  ```

### 1.3 Literals
- **Integer**: decimal (`42`, `1_000`), hex (`0xFF`, `0xC000`), binary (`0b1010_0101`). Optional type suffix (`42u8`, `-12i16`, `0x8000u16`).
- **Fixed-point**: decimal with fractional part (`0.0`, `1.5`, `-0.25`). Type is inferred from context (`q8_8`, `q10_6`, or `fixed<Base, FracBits>`) or suffixed (`1.5q8_8`, `0.25q10_6`). Rounded to nearest representable value at compile time; out-of-range literals are compile-time errors.
- **Boolean**: `true`, `false`.
- **Byte / String**: `b'A'` (`u8`), `"hello"` (`&const [u8]`, not null-terminated unless explicitly written `"hello\0"`).
- **Byte strings**: `b"ABC"` preserves source bytes after escape processing.
  A target encoding only affects text literals. For example, `sjis"表"`
  emits `95 5C` in hex. The trailing byte is produced after lexing and
  cannot start an escape.

#### String encoding

Source files use UTF-8. A target can set the default encoding for string
expressions, including static byte array initializers.

```aun
target x68000 : m68k { encoding sjis; }
fn message() -> &const [u8] { "日本語\0" }
```

Use `encoding utf8;` (the default) or `encoding sjis;` (CP932-compatible
Shift_JIS using the WHATWG encoder). The prefixes `utf8"日本語"` and
`sjis"日本語"` override the target. Conversion happens at compile time.
Unrepresentable characters are errors. Compiler inputs such as paths,
attributes and inline assembly remain source text.

Each `\xNN` inserts one raw byte, even in a UTF-8 string. Byte strings
such as `b"\xff"` bypass conversion entirely. Slice lengths count the
encoded bytes, including any explicit `\0`. For example, the message above
occupies seven bytes on this target and ten with UTF-8.

---

## 2. Type System

### 2.1 Primitive Types
| Type | Size | Representation | Notes |
| :--- | :---: | :--- | :--- |
| `u8` / `i8` | 1 B | Unsigned / two's-complement signed 8-bit | Native 8-bit scalar width |
| `u16` / `i16` | 2 B | Little-endian 16-bit | Register pair (`HL`, `DE`, `BC`) |
| `u32` / `i32` | 4 B | Little-endian 32-bit | Software / paired ops |
| `bool` | 1 B | `0` (`false`) or `1` (`true`) | |
| `u1` | 1 B | `0` or `1` | One-bit integer for carries and flags; see 2.3.2 in [Arithmetic Operators](#2-3-arithmetic-operators-and-overflow-semantics) |
| `()` | 0 B | Unit type | Zero-sized |
| `!` | 0 B | Never type (diverging) | Produced by `return`, `break`, `continue`, `transit`, panic |

**Strict width rule**: No implicit integer promotion or narrowing. Binary operators require both operands to have the exact same type. Explicit casts use `expr as Type`.

### 2.2 Fixed-Point Types
- `fixed<Base, FracBits>` where `Base` is a signed or unsigned integer type (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`), with `0 < FracBits < bits(Base)` for signed `Base` and `0 < FracBits <= bits(Base)` for unsigned `Base` (e.g. `fixed<u32, 32>` is UQ0.32 in `[0, 1)`, whose `*` / `*%` returns the high 32 bits of the 32×32→64 unsigned product).
- Standard aliases:
  - `q8_8 = fixed<i16, 8>` (range `[-128.0, 127.99609375]`, step `1/256`)
  - `q10_6 = fixed<i16, 6>` (range `[-512.0, 511.984375]`, step `1/64`)
- Built-in methods:
  - `v.raw() -> Base`: returns the underlying scaled integer.
  - `Type::from_raw(raw: Base) -> Self`: constructs from a scaled integer.
  - `v.int() -> Base` (or narrowed integer via `v.int_i8()` / `v.int_i16()`): arithmetic right shift by `FracBits` (floor towards $-\infty$). On 8-bit targets, `q8_8::int()` directly reads the high byte with zero shift cost.
  - `v.frac_raw() -> u8` / `u16`: extracts the low `FracBits` bits.
- Arithmetic:
  - `a + b`, `a - b`: same `fixed<Base, FracBits>` type; direct integer add/sub.
  - `a * b`: widened intermediate product shifted right by `FracBits`. Signed products round toward $-\infty$ (arithmetic right shift), including negative products with a nonzero discarded fraction; unsigned products discard the low fractional bits.
  - `a / b`: widened dividend `(a << FracBits) / b` (Debug checks division by zero).
  - Casting `int as fixed<B, F>` shifts left by `F`; `fixed as int` performs arithmetic shift right by `F`.

### 2.3 Arithmetic Operators and Overflow Semantics
Packed decimal is available as `bcd<N>` for every `N` in `1..=16`, including
odd widths. It stores unsigned values `0..=10^N-1` in `ceil(N/2)` bytes.
See [packed BCD decimal values](bcd.md) for the normative layout, arithmetic,
decimal shifts, conversions, digit access, ASCII formatting and ABI rules.
BCD `+`/`-` use the same overflow-check defaults as integers, `+%`/`-%` wrap
modulo `10^N`, and `+|`/`-|` saturate. Its `<<`/`>>` operators shift decimal
digits, with a `u8` count. Multiplication, division and bitwise operators are
not supported. Invalid packed data triggers `InvalidBcd` (panic code 10),
even in release mode. When the overflow range permits either width, an even
digit count can avoid odd-width padding work without using more bytes.

All integer and fixed-point arithmetic operators follow three explicit modes:

| Mode | Operators | Debug Build | Release Build |
| :--- | :--- | :--- | :--- |
| **Standard (Checked)** | `+`, `-`, `*`, `/` | Traps (`PanicCode::Overflow` / `DivByZero`) | Two's-complement wrapping (`/` UB-free; div-by-zero traps only if `overflow` check enabled) |
| **Wrapping** | `+%`, `-%`, `*%` | Two's-complement wrapping (never traps) | Two's-complement wrapping |
| **Saturating** | `+|`, `-|`, `*|` | Clamps to `[MIN, MAX]` | Clamps to `[MIN, MAX]` |

Bitwise operators (`&`, `|`, `^`, `!`, `<<`, `>>`) operate on integers. Shift amounts `>= bit_width` trap in Debug (`PanicCode::Overflow`).

#### 2.3.1 Shifts and Rotates
The operand type selects the kind of right shift, so there is no separate operator for it:

| Operation | Syntax | Bits shifted in |
| :--- | :--- | :--- |
| Logical right shift | `x >> n` with an unsigned `x` | `0` |
| Arithmetic right shift | `x >> n` with a signed `x` | Copies of the sign bit |
| Left shift | `x << n` | `0` |
| Rotate left / right | `x <\|< n` / `x >\|> n` | The bits that leave at the other end |

Cast to use the other right shift: `((x as i8) >> 1i8) as u8`.

Rotates have the precedence of shifts, the compound forms `<|<=` and `>|>=`, and accept only unsigned operands. The count is taken modulo the bit width, so it never traps. Their `|` is in the middle of the operator; a trailing `|`, as in `+|`, means saturation.

A rotate written by hand as `(x << 3) | (x >> 5)` compiles to the same instructions. The Z80, 6502 family and MCS-51 repeat one-bit rotates, the shorter way round for a constant count. A run-time count needs a loop there, and a `u32` rotate is slow on the Z80.

#### 2.3.2 `u1` and Bit Concatenation
`u1` is a one-bit unsigned integer. It supports `==`, `!=`, `&`, `|`, `^`, `!`, `match` and `as` casts. It is not a `bool`: write `if c == 1 { ... }`. `flag as u1` converts a `bool`, `x as u1` takes bit 0 of an integer, and `c as u8` gives `0` or `1`. As a `#[bits]` field it takes one bit.

`{high, ..., low}` joins unsigned integers (`u1`, `u8`, `u16`, `u32`), high bits first. It is both a value and an assignment target:

```aun
w = {hi, lo};                      // u16 from two u8
{hi, lo} = w;                      // split
{hi, lo} <<= 1;                    // 16-bit shift across two u8
{hi, lo} += 1;                     // 16-bit addition
p = {n, v, 1u1, b, d, i, z, c};    // u8 from eight u1
```

- A concatenation of 8, 16 or 32 bits is an ordinary `u8`, `u16` or `u32`, with the usual overflow checks.
- One of 9, 17 or 33 bits has a `u1` as its first or last element. It can only be assigned to, shifted into or rotated into another concatenation of the same width. Other widths are errors.
- Literals inside a concatenation need a type suffix (`0u1`, `0u8`).
- The whole right side is computed before anything is written, so `{x, y} = {y, x};` swaps. Elements are then written from left to right. The same place may not appear twice, and an element's index may not be assigned by an earlier element of the same target.
- A compound assignment to a concatenation may not call a function in its target.
- Assignment writes existing places. A `let` pattern introduces distinct local names, each with an explicit type. The initializer is evaluated once in the outer scope. Each name is immutable unless marked `mut`. The same width and carry rules apply to both forms.

```aun
let {hi: u8, lo: u8} = w;
let {borrow: u1, mut e: u8} = hi - lo;
if borrow == 1 { e = e +% 10u8; }
```

**Carry arithmetic.** When the first element of the target is the extra `u1`, it receives the carry of `+` or the borrow of `-`. Such a sum never overflows, so it never traps:

```aun
{c, a} = a + v;                    // add
{c, a} = a + v + c;                // add with carry
{c, a} = a - v - c;                // subtract with borrow (c is the borrow)
{c, a} = a + !v + c;               // 6502/ARM subtract (c is "no borrow")
{c, lo} = lo + x;                  // a wide sum in steps
{c, hi} = hi + y + c;
```

The right side is `x + y`, `x + c` or `x + y + c`, or the same with `-`. `x` and `y` have the type of the elements below the `u1`, and at most one `u1` comes last. Each operand is computed at its own width first, so `!v` inverts only the bits of `v`.

**Shifts and rotates through the extra bit.** `<<`, `>>`, `<|<` and `>|>` treat the `u1` as part of the value. The count is a `u8`:

```aun
{c, a} <|<= 1;                     // rotate left through carry (Z80 RL)
{c, a} >|>= 1;                     // rotate right through carry (Z80 RR)
{c, a} <<= 1;                      // shift left; the bit that leaves goes to c
{a, c} >>= 1;                      // shift right; the bit that leaves goes to c
```

### 2.4 Compound Types
- **Structs**: `struct Vec2 { x: q8_8, y: q8_8 }`. Layout is packed in declaration order by default (no hidden padding unless `#[align(N)]` is specified; note that word-aligned targets such as `m68k` require even addresses for multi-byte accesses).
- **Enums (C-like / fieldless)**: `enum Dir : u8 { Up = 0, Down = 1, Left = 2, Right = 3 }`. Backing integer defaults to `u8`. Each enum is a distinct type: conversions to/from integers or another enum require an explicit `as` cast. The backing representation determines its layout and register ABI; it does not permit implicit conversions.
  - **Safe integer-to-enum conversions**: `Enum::from_u8(x)` (for `u8`-backed enums) and `x as! Enum` validate that `x` matches a declared variant discriminant and trap with `InvalidEnum` otherwise (retained even in release builds). `x as| Enum` saturates out-of-range values to the nearest declared variant bound (clamping to the minimum/maximum variant). Plain `x as Enum` performs an unchecked bit-preserving conversion.
- **Fixed-size arrays**: `[T; N]`. Indexing `arr[i]` checks `i < N` in Debug (`PanicCode::Bounds`) and is unchecked in Release. Two arrays of the same type `[T; N]` support value equality (`==` / `!=`) whenever `T` is a comparable scalar (`bool`, integer, `enum`, fixed-point, `Handle<T>`) or recursively a comparable fixed-size array; comparison is short-circuiting element-by-element (small arrays unroll directly without materializing pure literal arrays in RAM; larger arrays lower to a loop). Ordering (`<`, `<=`, `>`, `>=`) and arithmetic operators are not supported on arrays, and binary operators (including `==` / `!=`) are rejected on structs, slices, and other non-scalar compound types.
- **Static constant slices**: `&const [T]`. Fat pointer `(addr: u16, len: u16)` (or `len: u8` when statically bounded) referencing immutable ROM / constant data. May be stored in `struct` and `state` fields.
- **Sub-slice syntax**: `&X[a..b]`, `&X[a..=b]`, `&X[a..]`, `&X[..b]`, `&X[..=b]`, and `&X[..]` (and `&mut X[...]` for mutable arrays/slices) produce a slice (`&const [T]`, `&[T]`, or `&mut [T]`) with pointer `addr + a * size_of(T)` and length `b - a`. Constant bounds on fixed-size arrays are bounds-checked at compile time and fold to a constant fat pointer `(base + offset, const_len)`. Runtime bounds are checked via `assert` (`a <= b <= len`).
- **Byte-stream cursors (`Cursor` / `CursorMut`)**: Second-class local sequential byte-stream cursors created via `Cursor::new(buf)` (from `&[u8]`, `&const [u8]`, or `&[u8; N]`) and `CursorMut::new(buf)` (from `&mut [u8]` or `&mut [u8; N]`). Like slices, they cannot be stored in structs, statics, or returned (AD-3). Methods: `.peek_u8() -> u8`, `.next_u8() -> u8`, `.write_u8(v: u8)` (`CursorMut` only), `.skip(n: u8 | u16)`, `.remaining() -> u16`, and `.is_empty() -> bool`. Bounds checks run in debug / `--checks=bounds`; in `--release`, cursor advancement lowers directly to sequential pointer increments (`inc hl` on Z80, direct `PtrSpace` stepping on MCS-51) and unused remaining-length tracking is eliminated by DCE.

### 2.5 Inherent `impl` Blocks, Receiver Methods, and Traitless Generics
Structs, enums, and state machines (`machine`) may define inherent methods and associated functions in one or more `impl` blocks (including in other modules within the same compilation unit). `struct`, `impl`, `fn`, and `type` aliases also support **traitless generics** (`<T, const N: Int>`) lowered via deterministic AST monomorphization:

```aun
struct Vec<T, const N: u8> {
    buf: [T; N],
    len: u8 in 0..=N,
}

impl<T, const N: u8> Vec<T, N> {
    pub fn new() -> Self { Self { .. } }
    pub fn get_mut(&mut self, i: u8) -> &mut T {
        assert!(i < self.len);
        &mut self.buf[i]
    }
}

fn clamp<T>(x: T, lo: T, hi: T) -> T {
    if x < lo { lo } else if x > hi { hi } else { x }
}
```

- **Parameters & Arguments**: Type parameters (`T`) and integer const parameters (`const N: u8` / `u16` / `u32` / `i8` / `i16` / `i32` / `bool`) are substituted at the AST level before type checking, preserving range annotations (`u8 in 0..=N`), const-expression array lengths (`[u8; (N + 7) / 8]`), `#[bits]`, `if const`, `const_assert!`, and `machine` `on_exit` hooks with zero downstream IR or backend overhead.
- **Inference & Turbofish**: Generic function calls infer type and const arguments from call arguments (`clamp(x, 0u8, 10u8)`); explicit turbofish (`Vec::<u8, 16>::new()`, `clamp::<u8>(...)`) is supported when needed.
- **Static Duck Typing**: No trait bounds are required; methods and operators are verified on each concrete instantiation, with instantiation traces attached to diagnostics.
- **Restrictions**: Generic functions cannot be public C-ABI exports (`pub fn` at module root) or carry `#[export]`, `#[naked]`, `#[interrupt]`, `#[isr_entry]`, or `#[entry]`. Generic structs cannot carry `#[export_asm_layout]`. Recursive instantiation depth is capped at 32.

```rust
impl MdxntCh {
    pub fn new(vol: u8 in 0..=15) -> Self {
        Self { vol: vol, acc: 0u16 }
    }
    pub fn peek(&self) -> u16 { self.acc +% (self.vol as u16) }
    pub fn step(&mut self, d: u16) {
        self.acc = self.acc +% d;
    }
}
```

- **Receivers**: Methods may take `&self`, `&mut self`, or `self` (by value) as their first parameter. Inside an `impl` block, `Self` refers to the target type in parameter types, return types, struct literals (`Self { ... }`), enum variants (`Self::Variant`), and associated calls (`Self::new(...)`).
- **Method calls**: `x.method(args...)` automatically borrows `x` (or auto-dereferences a `&T` / `&mut T` receiver) to match `&self` / `&mut self`, enforcing mutability (`&mut self` requires a mutable place). Associated functions without a `self` receiver are called as `Type::func(args...)` (or `Self::func(args...)`).
- **Visibility and ABI**: `impl` blocks themselves are not marked `pub`; `pub fn` on an individual method controls module visibility, while keeping the lowered function eligible for whole-program optimization and base-register receiver pinning across call subtrees.

### 2.6 Bit-Packed Structs (`#[bits]`)
Annotating a `struct` with `#[bits]` packs its fields sequentially (LSB-first, without splitting any field across a byte boundary) into compact backing bytes:

```rust
#[bits]
struct ChFlags {
    active: bool,          // bit 0 (1 bit)
    key_on: bool,          // bit 1 (1 bit)
    muted: bool,           // bit 2 (1 bit)
    phase: EnvPhase,       // bits 3..4 (2 bits)
    vol: u8 in 0..=7,      // bits 5..7 (3 bits) — total: 1 byte
}
```

- **Supported field types**: `bool` (1 bit), `u8` (8 bits, or `ceil(log2(max + 1))` bits when range-annotated `u8 in 0..=max`), `u16 in 0..=max` (with `max <= 255`), and `enum` types whose variants are all in `0..=255`.
- **Operations**: Fields are read, written (including compound assignments), initialized in struct literals, `const`/`static` items, and accessed inside `impl` methods just like ordinary struct fields. Taking `&s.field` or `&mut s.field` on a bitfield is a compile-time error. Values of the same `#[bits]` struct type (and arrays thereof) support `==` and `!=` equality (including in `const` / `const_assert!` expressions), lowering directly to unmasked backing-byte comparison.
- **Zero-padding validity invariant**: Safe Aun initializes and maintains all unused (padding) bits in a `#[bits]` struct as `0` (and rejects raw `as` casts to/from aggregate types). Any code introducing a `#[bits]` value across an `unsafe` boundary (MMIO fixed addresses, external assembly, or FFI) is responsible for preserving this invariant, matching the validity contract of `bool` and `enum`.
- **Range guarantees**: Reading a bitfield automatically yields its packed range to frontend range inference and SSA VRP; writing a range-annotated bitfield enforces the same narrowing rules as regular range-annotated fields.

### 2.7 Default Values, Struct Field Defaults, and Struct Update Syntax
Every value type has a well-defined default value, and `struct` (including `#[bits]`) field declarations may specify a compile-time constant default initializer:

```rust
enum Mode: u8 { Normal = 1, Hard = 2 }

struct StageState {
    mode: Mode,                 // defaults to first variant (Mode::Normal = 1)
    hp: u8 = 3u8,               // declared constant field default
    score: u16,                 // type default (0)
    buf: [u8; 32],              // element-wise default ([0; 32])
}

static mut STATE: StageState;   // initialized using declared + type defaults

fn reset_stage() {
    STATE = StageState { hp: 5u8, .. };     // explicit override + defaults
    let next = StageState { score: 10u16, ..STATE }; // copy remaining fields from STATE
}
```

- **Universal type defaults**:
  - Integer and fixed-point types: `0` (or the range lower bound `a` for a range-annotated field `T in a..=b` when `0` is outside `a..=b`).
  - `bool`: `false`.
  - `bcd<N>`: `0` (all-zero packed bytes).
  - `enum`: the first declared variant.
  - `[T; N]`: element-wise default repeated `N` times.
  - `struct` / `#[bits]`: each field uses its declared `= const_expr` initializer if present, otherwise its field type's default.
  - `Pool<T, N>` / `Queue<T, N>`: empty (all-zero) storage.
- **Struct literal field init shorthand**:
  - `S { a, b: 0u8 }` / `S { a }` is shorthand for `S { a: a, b: 0u8 }` / `S { a: a }`, binding the field from a same-named variable in scope. It composes with both rest forms (e.g. `S { a, .. }` and `S { a, b: 0u8, ..base }`).
- **Struct literal rest forms**:
  - `S { f1: v1, .. }` / `S { .. }`: initializes all omitted fields using declared field defaults or type defaults. For mostly-zero structs assigned directly to a place (such as `STATE = StageState { hp: 5u8, .. };`), the compiler emits a single bulk zero-fill followed by stores only for non-zero fields.
  - `S { f1: v1, ..base }`: copies all omitted fields from `base` (of type `S`). Scalar override expressions are evaluated before writing the destination, so self-updates such as `s = Pair { a: s.b, b: s.a, ..s };` are safe.
- **State buffers (`#[zero_on_enter]`)**: State-scoped `#[zero_on_enter]` buffers zero-fill their storage on state entry and then apply any non-zero declared struct field defaults consistently.

### 2.8 `unsafe` Blocks and `unsafe fn`
Operations that bypass static type or bounds safety must be enclosed in an `unsafe { ... }` block or an `unsafe fn` (including `unsafe` methods in `impl` / `machine` blocks):

```rust
unsafe fn poke(addr: u16, val: u8) {
    mem_write_u8(addr, val);
}

pub fn update_vram(addr: u16, cb_addr: u16) -> u8 {
    type CbFn = extern "asm" fn();
    unsafe {
        poke(addr, 0x20u8);
        let cb: CbFn = CbFn::from_raw(cb_addr);
        cb();
        mem_read_u8(addr)
    }
}
```

- **Operations requiring `unsafe`** (see [E009](rules/E009.md) / `aun explain E009`):
  - Raw untyped memory reads/writes: `mem_read_u8`, `mem_read_u8_volatile`, `mem_read_u16`, `mem_read_u16_volatile`, `mem_read_u32`, `mem_read_u32_volatile`, `mem_write_u8`, `mem_write_u8_volatile`, `mem_write_u16`, `mem_write_u16_volatile`, `mem_write_u32`, `mem_write_u32_volatile`.
  - Constructing a typed function pointer (`extern "asm" fn(...)`) or storable volatile pointer (`&volatile T` / `&mut volatile T`) from a raw `u16` address via `Alias::from_raw(addr)`.
  - Calling any user-defined `unsafe fn` or `unsafe` method.
- **Operations that remain safe**:
  - `addr_of(lvalue)` (computing a 16-bit address does not dereference memory).
  - Calling `extern "asm"` functions and typed `extern "asm" fn(...)` function pointers (register bindings, `clobbers(...)`, and `requires bank(...), di` are checked at the declaration / type boundary).
  - Reading/writing through `&volatile T` / `&mut volatile T` via `.read()` / `.write(val)` (validated at pointer construction).
- **Prefer safe primitives**: Use typed references (`&T` / `&mut T`), `&const [T]` slices, typed `extern "asm" fn(...)` function pointers, storable `&volatile T` / `&mut volatile T` pointers, fixed-address typed statics (`static mut X: T @ CONST_ADDR`, accepting any compile-time integer constant expression in `0..=0xFFFF`), `#[zero_on_enter]` state buffers, and compact default resets (`STATE = StageState { .. };`) instead of raw memory loops; confine remaining hardware/ABI accesses to small `unsafe fn` helpers or minimal `unsafe { ... }` blocks.

---

## 3. Second-Class References & Borrow Rules (AD-3)

Aun achieves static memory safety with **zero lifetime annotations** by restricting `&T` and `&mut T` to second-class values:

1. **Scope restriction**: `&T` and `&mut T` may appear as function parameters, local `let` bindings, temporary expressions, or **Level-1 reference returns**.
   - Storing `&T` or `&mut T` inside a `struct`, `state`, `machine`, `Pool`, array, or `static` is a **compile-time error**.
   - **Level-1 reference returns**: An internal function or `impl` method taking `&self` / `&mut self`, or taking **exactly one** reference parameter (`&T`, `&mut T`, `&[T]`, `&mut [T]`), may return `&R`, `&mut R`, `&[R]`, or `&mut [R]` derived from that sole input reference (with zero lifetime annotations). Returning `&mut` from an immutable input, returning a reference to a local or `static mut`, returning a reference from a function with 0 or 2+ reference parameters, or returning a reference across a public C ABI / hardware ABI boundary (`pub fn`, `extern "asm"`, `#[naked]`, `#[interrupt]`) is a **compile-time error**.
2. **Exclusivity (Aliasing XOR Mutability)**:
   - While a `&mut T` borrow of place `p` is live (including local reference bindings returned by Level-1 accessors until their last reachable use, across loop back-edges), no other `&T` or `&mut T` borrow or mutation of `p` (or any overlapping sub-place) may occur in the same scope or be passed to the same function/method call.
   - Disjoint struct fields (`&mut s.a` and `&mut s.b`) may be borrowed simultaneously.
3. **No dangling references**:
   - Because references cannot escape their lexical scope and all storage is statically allocated (or scoped to a `state` whose handler holds `&mut self`), a reference can never outlive its referent.
   - Performing `transit` inside a state handler terminates every handler of the states that are left (Section 5.3), ensuring no local reference to old state fields can be used after a transition.
4. **Mutable slices (`&mut [T]` / `&[T]`)**:
   - Follow the exact same second-class rules as `&mut T` / `&T`.

---

## 4. `Pool<T, N>` and `Handle<T>`

`Pool<T, N>` is a statically allocated fixed-capacity object pool. The current implementation supports `1 <= N <= 255`; capacities of 256 or more and 2-byte handles are not yet implemented and are rejected.

```aun
#[layout(soa)]
#[align(256)]
static mut BALLS: Pool<Ball, 16>;
```

### 4.1 Handle Representation
- `Handle<T>` is **always 1 byte (`u8`)** for `N <= 255` in both Debug and Release builds so struct and RAM layouts remain identical across build modes.
- Sentinel value `Handle::NONE` is `0xFF`; valid indices are `0..N-1`, at most `0..254`. It requires a `Handle<T>` type context, such as `let h: Handle<E> = Handle::NONE`, a function return type, or comparison with a typed handle.
- **Debug UAF / Bounds Detection**:
  - In Debug builds, the compiler allocates a separate side table (`alive_bits` bitmap and, on host/debug, optional slot epoch metadata) outside the `Pool`'s element storage.
  - Every `pool.get(h)` / `pool.get_mut(h)` / `pool.free(h)` verifies `h < N` and `alive[h] == true`, trapping with `PanicCode::InvalidHandle` on failure.
  - In Release builds, the side table and all checks are completely eliminated (0 bytes RAM, 0 bytes code). Because `Handle<T>` intentionally has no generation tag to fit in 1 byte, ABA reuse of a freed slot is caught in Debug but unchecked in Release by design (AD-12).

### 4.2 Pool Operations
- `pool.alloc(init: T) -> Handle<T>` returns `Handle::NONE` if full. `pool.alloc_or_panic(init)` instead traps with `PanicCode::InvalidHandle` when full, including in release builds.
- `pool.free(h: Handle<T>)` releases the slot. Before freeing, it runs exit hooks recursively for `T` (if `T` is a `machine`, `struct`, or fixed array `[M; N]` containing `machine` values): inside a `machine`, it first runs active-state `on_exit` hooks innermost-out (including state-local child machines) and then exits any shared `machine`/`struct`/array fields; inside a `struct` or fixed array, fields are exited in declaration order and elements in `0..len` index order. In Debug builds an invalid or already freed handle traps before any hook runs.
- `pool.get(h: Handle<T>) -> &T` / `pool.get_mut(h: Handle<T>) -> &mut T` (second-class references).
- `for h in pool.iter_handles() { ... }` / `for item in pool.iter_mut() { ... }` visit the live slots in ascending index order. `h` is a `Handle<T>`; `item` is a `&mut T` and needs a mutable pool. `break`, `continue` and `#[max_iters(N)]` work as in other loops.
  - Liveness is read when the traversal reaches a slot, so the body may free the current slot (do not use `item` after freeing its slot), and a slot allocated ahead of the traversal is visited.

### 4.3 `#[layout(soa)]` + `#[align(N)]`

- `#[layout(soa)]` transforms `Pool<Struct, N>` or `[Struct; N]` (for non-`#[bits]` structs) into a bitmap global (for `Pool`) plus one contiguous array per struct field; pair with `#[align(N)]` (e.g. `#[align(256)]`) to align each field array to a 256-byte boundary `0xXX00`.
- Individual fields are accessed via `pool.get(h).field`, `pool.get_mut(h).field`, or `for b in pool.iter_mut() { b.field ... }`. Because fields are stored in separate arrays, taking a whole-struct `&Struct` / `&mut Struct` reference to an SoA pool element is rejected at compile time.
- Example (Z80): accessing `pool[h].field` compiles to:
  ```z80
  LD H, hi(POOL_FIELD_BASE)
  LD L, A          ; A = 1-byte Handle<T>
  LD A, (HL)       ; 18 T-states total, zero 16-bit multiply
  ```

---

## 5. First-Class State Machines (`machine` / `state` / `transitions`)

### 5.1 Declaration Syntax
```aun
#[strict_transitions] // optional: forbid dynamic .transit()
machine Ball {
    // Shared fields (live across all states)
    x: q10_6,
    y: q10_6,

    // Exclusive states (state-local fields are RAM-overlaid via Uchiguri)
    state Inactive;
    state InShooter { power: u8 };
    state InPlay { vx: q8_8, vy: q8_8, skill_timer: u16 };
    state MagnetHeld { hold_timer: u8 };

    // Initial state (optional; defaults to the first declared state)
    initial Inactive;

    // Permitted transition graph
    transitions {
        Inactive   -> InShooter;
        InShooter  -> InPlay | Inactive;
        InPlay     -> MagnetHeld | Inactive;
        MagnetHeld -> InPlay | Inactive;
    }

    // Shared methods (current state is unknown unless narrowed via `match`)
    fn reset(&mut self) {
        self.transit(Inactive); // Dynamic transition (checked in Debug unless strict)
    }

    // State-specific handler blocks (current state is statically known)
    on InShooter {
        fn on_enter(&mut self) { self.power = 0; }
        fn on_exit(&mut self)  { }
        fn step(&mut self, inp: &InputState) {
            if inp.plunger == 0 && self.power > 0 {
                transit InPlay {
                    vx: 0.0,
                    vy: -(self.power as q8_8),
                    skill_timer: 120,
                };
            }
        }
    }
}
```

### 5.2 Handler Signatures and Dispatch
- Methods with the same name and signature across multiple `on <State>` blocks form a **dispatched method** callable on `&mut Machine` (e.g., `ball.step(&inp)`).
- **Multi-state and wildcard handler sharing**:
  - `on StateA | StateB { ... }` shares source syntax across the listed states (only shared machine fields and transitions permitted from every listed state are accessible inside the block). At parse time the compiler duplicates the handler per listed state, placing each copy in its respective `#[swap_boundary]` overlay rather than hoisting it to their LCA. Note that calling a dispatched method (`m.method()`) incurs SMC dispatch-stub overhead (`3 B` Resident + `2 B` per state) unless devirtualized, whereas calling an unannotated helper or `impl Struct` method directly incurs `0 B` stub overhead.
  - `on _ { ... }` defines a fallback handler block for any state that does not provide a more specific `on <State>` handler for a dispatched method.
- **Splitting handlers across modules (`impl Machine`)**: `on <State> { ... }` blocks (including `on StateA | StateB` and `on _`) and shared `fn` methods may also be written outside the `machine` body in one or more `impl Machine { ... }` blocks in the same or other modules (`use game::Game; impl Game { on Play::Stage1 { ... } }` or `impl game::Game { ... }`). Multiple `on <State>` blocks for the same state merge cleanly across the `machine` body and `impl` blocks; defining the same method (or `on_enter`/`on_exit`) twice for the same state is a compile-time error. Methods in external `impl Machine { on <State> { ... } }` blocks inherit identical state narrowing, state-scoped `static mut` visibility, static `transit` checking, and automatic `#[swap_boundary]` overlay placement.
- **State-scoped items (`state S { ... }` / `impl Machine::State { ... }`)**: Keep `on <State> { ... }` strictly for dispatched methods and `on_enter`/`on_exit` lifecycle hooks. State-scoped private helper functions (`fn` / `#[naked] fn`, without `self`), ROM `const` tables, and `extern "asm" { ... }` blocks may be declared directly inside `state S { ... }` (symmetric with `state S { static mut ...; }`) or in a separate `impl Machine::State { ... }` block (for multi-file state modules). State-scoped items:
  - Do **not** enter the machine's dispatch/SMC table; state-private `fn` helpers cannot be `pub` or take `self` (use `#[export]` / `#[export("...")]` when a state-owned `.s` file needs to call a state helper by linker symbol).
  - Automatically receive `owner_state = Some((Machine, State))`, placing them in `State`'s `#[swap_boundary]` overlay.
  - Can directly access `State` and ancestor state-scoped `static` / `const` items and call other state-scoped helpers / `extern "asm"` routines in `State` or its ancestors.
  - Are callable/accessible directly by bare name from `State` and its descendant states; accessing them from `Resident` or sibling states is a compile-time error.
- If a state does not define a dispatched method `step`, either an `on _ { ... }` wildcard handler or a shared `fn step(&mut self, ...)` in the `machine` body is called; otherwise missing handlers are a compile-time error (exhaustiveness).
- Special lifecycle hooks:
  - `fn on_enter(&mut self)`: runs after the state tag and state-local fields are initialized.
  - `fn on_exit(&mut self)`: runs before the state tag changes and while old state-local fields are still valid.
  - Neither `on_enter` nor `on_exit` may trigger another `transit` directly (prevents re-entrant transition loops; compile-time error).

### 5.3 `transit` Control Flow Semantics
- `transit TargetState { field: expr, ... }` changes the state of a machine and **ends all processing of the states that are left**: every active handler of a left state ends, not only the one that contains the `transit`. Handlers of an ancestor state that stays active, and code outside the machine, continue.
- Evaluation order:
  1. Evaluate all initializer expressions for `TargetState` (while `self`'s old state fields are still readable; constructing any `Child::new()` value here runs its `on_enter` as part of initializing that child).
  2. End the handlers of the states that are left, as if each of them returned: their bank and `critical` scopes are restored.
  3. Call `on_exit` bottom-up from the current leaf to `LCA`. Inside each exited state, child `machine` fields (including those nested in `struct` or fixed array `[M; N]` fields, traversed in declaration and `0..len` index order) run their `on_exit` hooks innermost-out before the enclosing state's own `on_exit`.
  4. Replace the code of `#[swap_boundary]` states, write `TargetState` fields into the overlaid state memory, and update the state tag/dispatch pointer.
  5. Call `on_enter` of the newly entered target states top-down (`LCA .. TargetState`). Child `machine` fields do not run `on_enter` again here (`Child::new()` handles child initialization in step 1).
  6. Continue in the first caller that does not end.
- **State-Union Overlap Safety**: Because step 1 materializes every initializer expression (e.g., `transit InPlay { vx: f(self.power) }`) into temporary SSA slots *before* `on_exit` or step 4 runs, reading fields of the outgoing state while initializing overlaid fields of `TargetState` never aliases or overwrites live data.
- **What ends**: with `state P { state X; state Y; }`, `P::X -> P::Y` ends the handlers of `P::X`, and a handler `on P` that called them goes on. `P::X -> A` ends the handlers of `P` as well. A self-transition ends the handlers of that state. A shared `fn` in the machine body belongs to no state and ends only when it runs for a handler that ends.
- **`m.transit(...)` follows the same rule.** It ends the callers that are handlers of the states `m` leaves. If there are none, as in `main` or an event dispatcher, execution continues with the next statement.
- In a handler that ends, `transit` has type `!`. It can be a branch of `if` or `match`, and **code after it is a compile-time error**. This includes code after an `if`/`else` or `match` whose branches all transit.
- **Values**: `transit` may be used in a function with a return value, because the callers that would receive the value end too. If a caller that goes on uses the value, the `transit` is a **compile-time error**: there is no value to pass out of a state that has ended. Store the result in a field that outlives the state, or return it from a separate method.
- The compiler decides at compile time which callers end. These cases are errors:
  - It cannot tell whether the transition ends a caller, for example when handlers of one `Pool` element change the state of another.
  - A function would end on some calls but not on others, unless nothing follows the transition in it.
  - The transition would end a lifecycle hook, a recursive function, or a function that code outside the program may call and that still has work to do.
  - The transition would leave a `with bank` scope whose bank is selected at run time.
- `goto`, the former name of `transit`, stays reserved and reports an error.
- **Self-transitions** (`StateA -> StateA` when explicitly listed in `transitions`): leaves only the leaf state itself and enters it again. Runs its `on_exit`, re-initializes its fields (the initializer must list all of them) and `#[zero_on_enter]` buffers, then runs its `on_enter`. Ancestor states stay active.

### 5.4 Static vs. Dynamic Transitions
- **Static transition**: `transit StateB { ... }` inside `on StateA { ... }` or `match m { StateA(s) => ... }`. Checked against `transitions` at compile time (0 runtime overhead).
- **Dynamic transition**: `m.transit(StateB { ... })` when `m`'s current state is not statically narrowed.
  - Debug: checks `TRANSITION_MASK[cur_state] & (1 << target_state) != 0`; traps with `PanicCode::InvalidTransition` on failure.
  - Release: check eliminated (0 bytes).
  - Forbidden at compile time when `#[strict_transitions]` is applied to the `machine` or enclosing module.

### 5.5 Hierarchical & Orthogonal State Machines
- **Hierarchical (HSM)**:
  - **Nested `state` blocks**: A `state` may declare child `state` declarations, `initial <Child>;`, and state-scoped RAM/bank buffers (`#[space(Bank)] static mut BUF: [T; N];`). Descendant blocks inherit ancestor shared fields, ancestor state methods (`on Parent { fn ... }`), and access to ancestor state-scoped buffers.
  - States and transitions use `::` paths (`InGame::Stage1`, `App::InGame::Stage1`). Transitions run `on_exit` bottom-up from the active leaf to `LCA(from, to)`, then swap overlays (if crossing `#[swap_boundary]` / `#[overlay]`), then run `on_enter` top-down along `(LCA(from, to) .. to]`.
  - **Child `machine` fields**: A `state` field (directly, or inside a `struct` or fixed array `[M; N]` field) may hold another `machine`. On parent exit, child `machine` `on_exit` hooks run recursively innermost-out before the enclosing state's own `on_exit` (multiple fields in declaration order, array elements in `0..len` order); child `on_enter` is handled by `Child::new()`, not automatically re-run on parent transition.
- **Orthogonal (Parallel)**: A `struct` or `state` may hold multiple independent `machine` fields side-by-side (e.g., `movement: MoveMachine, weapon: WeaponMachine`).

---

## 6. Control Flow & Expressions

- Local bindings (see also [typed concatenation patterns](#2-3-arithmetic-operators-and-overflow-semantics)): `let [mut] x: T = expr;` (or `#[space(Name)] let [mut] x: T = expr;` to pin a local variable into a target-declared memory `space` on targets that support per-local placement; see [Target & Memory Model](target-and-memory.md)).
- `if cond { ... } else if cond2 { ... } else { ... }` (usable as statement or expression).
- `match expr { Pattern => expr, ... }` — exhaustive pattern matching over integers, `bool`, `enum`, and `machine` states. The scrutinee is evaluated once; patterns are single constant values, enum variants, `_`, or machine states such as `StateA(s)`. Arms must have compatible result types; duplicate/unreachable arms and missing cases are errors. Integer matches normally need `_` unless every value is covered. An explicit cast can construct an undeclared enum value; an exhaustive enum match traps with `InvalidEnum` (panic code 9) if it encounters such a value, including in release builds. An explicit `_` arm can handle undeclared values instead.
- Enum typing alone does not establish a valid discriminant. The common IR optimizer removes the fallback only when finite-value analysis proves it unreachable (for example, selections between declared variants or an explicit value guard). It can also use the initializer and all proven writes of an unescaped private scalar global (single-byte globals remain provable when ISRs exist, while multi-byte globals do not). Volatile, fixed-address, exported, escaping or opaquely written globals are not assumed valid, and inline or linked external assembly invalidates only globals whose symbols it references (or all private globals if it references `__aun_ram`). Proof limits conservatively retain the trap.
- In a machine arm, `StateA(s)` binds a scoped reference with the scrutinee's mutability, exposing that state's payload and ancestor fields. Parent-state patterns cover their leaf states. `transit StateB { ... }` and `s.transit(StateB { ... })` are statically checked transitions, including under `#[strict_transitions]`, and return immediately from the enclosing unit-returning helper. A wildcard arm does not narrow the state.
- Loops: `loop { ... }`, `while cond { ... }`, `for i in 0..N { ... }` (half-open `..` and inclusive `..=`), supporting `break` and `continue`.
- No exceptions, no closures with captured environments, no dynamic dispatch (`dyn Trait`).

---

## 7. Modules, Visibility, and Compilation Unit

- A project is configured by `aun.toml` specifying:
  - `entry = "src/main.aun"`
  - `target = "board/pc88sr.aun"`
  - `asm_sources = ["asm/hal_pc88.s", ...]` (optional SDASZ80-compatible assembly inputs)
- Rust-style module tree: `mod physics;` loads `src/physics.aun` or `src/physics/mod.aun`.
- Items are private to their module by default.
  - `pub` makes an item visible to parent/sibling modules **and**, when declared in a compilation unit's root module (including files pulled in via `include!`), exports a linker-visible symbol under `--format sdasz80` (`_name::` for `pub fn`, `.globl` for `pub static` / `pub const`).
  - `pub(crate)` (alias `pub(mod)`) makes an item visible across modules within the same compilation unit **without** exporting a linker symbol in `--format sdasz80` (use `pub(crate)` for shared helpers or constants in files that may be both `mod`-imported and `include!`-shared across multiple separately linked units).
  - `#[export]` and `#[export("alias")]` are the target-independent explicit ABI export attributes (used for WebAssembly exports, future DLL/DSO shared-library symbol tables, linker symbols, and whole-program DCE roots). Bare `#[export]` exports the item under its own unmangled declaration name; `#[export("alias")]` exports it under `"alias"`. Both may be placed on `fn` (including private `fn` and `#[naked]`), `static`, or aggregate `const` items, and duplicate exported symbol names across a program are rejected at compile time.
  - On explicit-export targets such as `wasm32`, only `#[export]` / `#[export("alias")]`, `main`, and `#[entry]` are exported externally; plain `pub` controls Aun module visibility only, allowing whole-program DCE and optimization of non-exported `pub` helpers across linked modules.
- `use physics::Ball;` brings symbols into scope.

---

## 8. FFI, Inline Assembly, and Port I/O

### 8.1 Register-Explicit FFI (`extern "asm"`)
```aun
extern "asm" {
    fn hal_wait_vsync(prev: u8 in A) -> u16 in DE
        clobbers(BC, HL, F);

    fn gfx_fill_rect_alu(col: u8 in A, y: u8 in L, w: u8 in B, h: u8 in C)
        requires bank(VramAlu), di
        clobbers(AF, BC, DE, HL);

    static HAL_TABLE: [u8; 16];
    static mut HAL_FRAME_COUNT: u8;
    #[space(VramAlu)]
    static mut VRAM_BUF: [u8; 256];
}
```
- Register bindings are target-specific (for example, on Z80: `A`, `B`, `C`, `D`, `E`, `H`, `L` (8-bit); `BC`, `DE`, `HL`, `IX`, `IY` (16-bit); `DEHL` (32-bit); `F` / `AF` plus alternate/shadow registers `AF'`, `BC'`, `DE'`, `HL'`, `A'`, `B'`, `C'`, `D'`, `E'`, `H'`, `L'` in `clobbers(...)`; see each backend guide for its register set).
  - **Symmetric `clobbers(...)` contract**: When `clobbers(...)` is omitted on `extern "asm"`, `#[naked]`, `extern "asm" fn(...)`, or `asm!`, the compiler conservatively assumes all caller-saved main registers **and** all Z80 shadow registers (`AF'`, `BC'`, `DE'`, `HL'`) may be clobbered. When `clobbers(...)` is written explicitly (including `clobbers()`), it specifies the exact clobber set with no implicit shadow clobbers.
- `requires bank(...), di` attaches compile-time hardware preconditions checked at every call site.
- **`extern` / `extern "asm"` statics (`static` / `static mut` / `const`)**: declare typed globals whose storage and linker symbol are defined by another translation unit — either external assembly or another separately compiled Aun unit that exports the symbol via `pub static` / `pub const`, `#[export_asm_layout]`, or `#[export]` / `#[export("...")]` (optionally annotated with `#[space(Space)]` for bank checking). Plain `extern { ... }` accepts `static` and `const` declarations; register-bound `fn` declarations require `extern "asm" { ... }`. During host `aun test` runs, an unresolved `extern` static is backed by a zero-initialized host buffer of `sizeof(T)` (or aliases a matching non-`extern` definition if present in the test sources). See [Z80 Backend](z80-backend.md) for cross-unit linking details.
- **Typed Function Pointers (`fn(...)` and `extern "asm" fn(...)`)** (pointer-sized scalar: 2 bytes on 16-bit targets, 4 bytes on `m68k`/`arm`/`pi32v2`/`wasm32`, storable in `struct` / `state` / arrays / `static`):
  ```aun
  // Target-independent Aun function pointers (automatic target indirect ABI):
  type ByteOp = fn(u8, u8) -> u8;
  type BankedCb = fn(id: u8) requires bank(VramAlu), di;

  // Register-explicit assembly FFI function pointers:
  #[stack(16)]
  #[wcet(200T)]
  type SfxPlayFn = extern "asm" fn(id: u8 in A) clobbers(AF, BC, DE, HL);
  type ReadByteFn = extern "asm" fn(p: &u8 in HL) -> u8 in A clobbers(AF, BC, DE, HL);

  struct ApiTable {
      combine: ByteOp,
      sfx_play: SfxPlayFn,
      read_byte: ReadByteFn,
      vblank_flag: &volatile u8,
      ctrl_reg: &mut volatile u8,
  }
  ```
  - **Target-independent `fn(T, ...) -> R` pointers** omit register bindings and `clobbers(...)`, automatically using the target's standard indirect calling convention (on Z80: up to 2 register parameters `A`/`HL` [, `E`/`DE`], register return `A`/`HL`/`DEHL`, clobbering `AF, BC, DE, HL`; on 32/64-bit and `wasm32`: arbitrary scalar/reference parameter counts). Use `fn(...)` for pure Aun callbacks and portable API tables, and reserve `extern "asm" fn(...)` for register-explicit assembly FFI.
  - Calls (`fp(args...)` or struct-field calls `api.sfx_play(args...)`) are **safe** (no `unsafe`), load arguments into their ABI registers, check `requires bank(...), di`, honor `clobbers(...)` in IPRA/regalloc, and capture any declared return register.
  - Matching Aun functions (and matching `extern "asm" fn` items) coerce safely to the function pointer type (bare or via `addr_of(fn)`).
  - `unsafe { Alias::from_raw(addr) }` constructs a function pointer from a raw address (`u16` on 16-bit targets, `u32` on 32-bit targets); `.addr()` extracts the underlying target-width address.
  - Optional `#[stack(N)]` and `#[wcet(cyclesT)]` attributes on a function-pointer `type` alias attach static stack/WCET contracts to indirect calls through that type.
- **Storable Volatile Pointers (`&volatile T` / `&mut volatile T`)** (pointer-sized scalar, storable in `struct` / `state` / arrays / `static` for scalar `T` — `bool`, integers, enums, fixed-point, `Handle`):
  - Created safely via `&X` / `&mut X` on a `volatile static mut` global (with `&mut volatile T` coercing to `&volatile T`), or via `unsafe { Alias::from_raw(addr) }`.
  - Accessed safely via `.read() -> T`, `.write(val: T)` (`&mut volatile T` only), and `.addr()` (emitting volatile loads/stores that are never cached or elided).

### 8.2 Hardware I/O & Raw Memory Intrinsics
- `io_out(addr, val: u8)` / `io_in(addr) -> u8` — accesses the target's dedicated I/O instruction space (`addr: u8` on Z80 `OUT`/`IN` and MCS-51 direct SFRs `0x80..=0xFF`; `addr: u16` on Intel 8086 `OUT DX, AL` / `IN AL, DX`).
- `io_bit_out(addr: u8, bit: u8, val: bool)` / `io_bit_in(addr: u8, bit: u8) -> bool` — single-bit I/O operations on bit-addressable I/O targets (e.g. MCS-51 bit-addressable SFRs where `addr` is a compile-time constant in `0x80..=0xFF` divisible by 8 and `bit` is in `0..=7`, lowering to `setb`/`clr` and `jb`/`jnb`). Rejected on targets without bit-addressable I/O instructions (such as Z80).
- `mem_read_u8`, `mem_read_u16`, `mem_read_u32` (and `_volatile` variants) / `mem_write_u8`, `mem_write_u16`, `mem_write_u32` (and `_volatile` variants) — `unsafe` raw memory loads/stores taking `addr: u16` on 16-bit address targets and `addr: u32` on 32-bit address targets (`m68k`, `arm`).
- All I/O intrinsics are intercepted cleanly by `aun-interp` during host testing via mock handlers.

### 8.3 Inline Assembly & `#[naked]` Functions
```aun
asm!("di");
asm!(
    "ld b, a\n",
    "1$: add a, ({G_BALL.vx})\n",
    "djnz 1$\n",
    in("a") count,
    out("a") result,
    clobbers(B, F),
);

#[naked]
#[stack(4)]
#[wcet(80T)]
pub fn step_ball_fast(b: &mut Ball in HL) -> u8 in A clobbers(A, B, C, H, L, F) {
    asm!(
        "ld a, (hl)\n",
        "ret\n",
    );
}
```
- `asm!` accepts one or more string literals (joined with newlines), `in("reg") expr`, `out("reg") mut_place`, and `clobbers(...)`.
  - When `clobbers(...)` is omitted, the compiler assumes a conservative target-dependent default clobber set (on Z80: `AF, BC, DE, HL, IX, IY` plus all shadow registers `AF', BC', DE', HL'` — forcing live register-allocated values to spill around the block), **except** when every instruction in the template is a known register-preserving instruction (`nop`, `di`, `ei`, `halt` on Z80), in which case an empty clobber set (`clobbers()`) is derived automatically. Write `clobbers(...)` (including `clobbers()`) explicitly whenever exact register preservation is required; an explicit list declares the exact set (list `AF'`, `BC'`, `DE'`, `HL'` explicitly if the assembly executes `ex af, af'` or `exx`).
- `{N}` names the `N`-th `in`/`out` operand in source order: a pinned operand becomes its register name. On pi32v2, `in(reg) expr` / `out(reg) place` let the backend pick the register (an input stays in its home register when possible), e.g. `asm!("r1_r0 = {0} * {1} (s)\nr1_r0 >>>= 28", in(reg) a, in(reg) b, out("r0") r, clobbers(r0, r1))`. A `reg` input must not be written by the template. Without operands, `{N}` is still a constant interpolation.
- Template interpolations resolve at compile time: `{G_STATE}`, `{G_STATE.field}`, `{offset_of(Type, field)}`, `{sizeof(Type)}`, `{CONST}`, `{Enum::Variant}`, `{fn_name}`, and `{Machine::method}` (for dispatched state methods on a `#[dispatch(patchable)]` machine that have an explicit ABI: `#[naked]` with register annotations, a non-naked `self`-less state method with explicit Z80 standard register annotations `in REG` / `-> T in REG`, or a 0-argument void method without `self`, resolving to the patchable dispatch entry symbol). Module imports and qualified paths (e.g. `use game::Game; asm!("call {Game::step}")` or `asm!("call {game::Game::step}")`) are supported in `{...}` interpolations.
- On m68k, `#[interrupt]`, `#[interrupt(Source)]`, `#[isr_entry]` and `#[export]` entries can specify an external register convention. Bind every scalar parameter and any non-unit result with `in REG`. Use distinct input registers from `d0`–`d7` (8, 16 or 32 bits) or `a0`–`a6` (16 or 32 bits). The result may reuse an input register. The compiler saves the other registers, establishes its own `a5` base and returns with `rte` for interrupts or `rts` for callbacks. Take the function address for OS registration. A normal Aun call does not implement a custom external register convention.
- On m68k, `#[naked]` leaves register preservation and the return instruction to the assembly body. In Human68k `.X` builds, `__aun_x68k_header` names the optional naked header at offset zero and `__aun_bss_end` denotes the first byte beyond BSS. See [m68k driver entry points](m68k-backend.md#human68k-device-drivers).
- Non-naked Z80 functions and `#[dispatch(patchable)]` `self`-less state methods may pin the fixed Z80 standard register ABI via `in REG` on all parameters and `-> T in REG` on non-unit returns (up to 2 scalar parameters: param 0 in `A` / `HL` / `DEHL`, param 1 in `E` / `DE` when param 0 is 1–2 bytes; return in `A` / `HL` / `DEHL`). Clobbers remain compiler-computed (`clobbers(...)` and custom register placements still require `#[naked]`).
- Numeric (`1$:`) and dot-local (`.Ldone:`) labels are mangled uniquely per expansion site, and `;` comments are preserved in multi-line templates.
- `#[naked]` functions declare an explicit register ABI (`p: T in REG`, `-> R in REG`, `clobbers(...)`), emit no prologue/epilogue, support inline `.db`/`.dw` data, `#[stack(N)]`, `#[wcet(NT)]`, `#[requires(...)]`, `#[export]` / `#[export("...")]`, state-scoped placement inside `state S` / `impl Machine::State`, typed `extern "asm" fn` pointers, and direct `#[dispatch(patchable)]` `machine` state method dispatch (without passing `self` in `HL` or spilling arguments to *Uchiguri* RAM).

---

### 8.4 Optional hooks

A free function marked `#[weak]` supplies a whole-program default. A public
definition of the same symbol takes precedence regardless of source order.
Use an explicit hook name when the functions live in different modules.

```aun
mod usb {
    #[weak(usb_send)]
    pub fn trace(ep: u8, buf: &[u8]) {}
}

mod logger {
    #[override(usb_send)]
    fn record(ep: u8, buf: &[u8]) { /* record the transaction */ }
}
```

With plain `#[weak]`, the key is the resolved function name. A hook may
have one default and one implementation. Their parameter and return types,
range constraints and safety must agree. Selection happens before call
lowering. No runtime dispatch table or C export is required for the default.
In release builds an unused empty default and pure argument setup disappear.
Argument expressions with side effects still run.

## 9. Attributes Summary

| Attribute | Target | Effect |
| :--- | :--- | :--- |
| `#[weak]` / `#[weak(key)]` | Free function | Supplies a [default hook](#8-4-optional-hooks) selected when no strong definition exists |
| `#[override(key)]` | Free function | Implements the named hook across modules. See [optional driver logging](idiomatic-aun.md#optional-driver-logging-with-weak) |
| `#[layout(soa)]` | `Pool` / `static` array | Lays out each struct field of `Pool<Struct, N>` or `[Struct; N]` as a separate contiguous array (combine with `#[align(N)]` for page-aligned indexing; see 4.3) |
| `#[align(N)]` | `static` / `const` / `struct` / field | Forces address or field-offset alignment to power-of-two `N` |
| `#[strict_transitions]` | `mod` / `machine` | Forbids dynamic `.transit()`; requires statically narrowed transitions |
| `#[dispatch(patchable)]` | `machine` | Permits RAM-resident patchable jump-table dispatch (`JP xxxx` on Z80; rejected on Harvard ROM targets such as MCS-51) |
| `#[naked]` | `fn` / `state` method | Emits a raw assembly body with declared register ABI (`p: T in REG`, `-> R in REG`, `clobbers(...)`), usable as `pub fn`, state-scoped helper, typed fn pointer target, and direct `#[dispatch(patchable)]` state method |
| `#[inline]` / `#[inline(always\|never)]` | `fn` | Overrides automatic inlining heuristic (`always` forces inlining up to budget; `never` keeps out-of-line) |
| `#[hot]` / `#[cold]` | `fn` | Marks a function as speed-critical (`#[hot]`, prioritizes inlining in `speed` mode) or rarely executed (`#[cold]`, never inlined); mutually exclusive |
| `#[specialize(p1, ...)]` | `fn` | Explicitly specializes a function per compile-time constant argument for the named scalar (`bool`, integer, `enum`) parameter(s) under both `speed` and `size` goals (up to 8 clones per callee); supported on resident and state-scoped functions; incompatible with `#[reentrant]`, `#[interrupt]`, and `on State` methods |
| `#[reentrant]` / `#[reentrant(max_depth = N)]` | `fn` | Allows recursion / main+ISR sharing; with `max_depth = N` (`1..=255`) and a terminating entry `if !recursion_budget_ok() { return ...; }` guard, enforces a finite recursion depth counter so static stack analysis proves a finite stack bound |
| `#[swap_boundary]` / `#[swap_boundary(Space, ...)]` | `state` | Marks an automatic tree *Uchiguri* code/const/asm swap boundary (one or more co-resident target spaces/banks). Unannotated internal helpers called from incomparable sibling boundaries (`LCA(S) ∉ S`) are automatically cloned into their minimal covering boundaries rather than hoisted into `Resident` or a non-calling parent; helpers with a single minimum ancestor caller (`P ∈ S`) remain a single copy in `P` |
| `#[isr_entry]` | `fn` | Marks an external ISR root for *Uchiguri* RAM isolation in SDASZ80 builds or an m68k callback returning via `rts` |
| `#[entry]` | `pub fn` | Pins the resident function as the first function at `code_origin` in `--format bin` builds (at most one per program; also configurable via `entry_fn = "..."` in `aun.toml` or `--entry-fn`) |
| `#[pre_init]` | `fn() -> ()` | Runs an XIP-resident hook at startup before SRAM code copy, `.bss` zero-fill, and `.data` initializer copy (e.g., PLL/clock bringup on ARM Cortex-M). At most one per program; must stay in XIP Flash, make no indirect calls, and access only ROM constants, locals, or fixed-address MMIO (no `.bss`/`.data` globals) |
| `#[space(Name)]` | `static` / `static mut` / `const` / `let` / `fn` | Places a static global, aggregate const, local binding, or function in a `space` / `bank` explicitly declared in the `target` block |
| `#[export]` / `#[export("alias")]` | `fn` / `static` / aggregate `const` | Explicitly exports the item across the target ABI boundary (WebAssembly, future DLL/DSO, C headers, linker symbols, and whole-program DCE roots) under its own unmangled name or `"alias"` |
| `#[export_asm_layout]` / `#[export_asm_layout("PREFIX")]` | `static` / `struct` / `enum` | Exports assembly equates into linked `.s` files (`--format bin`) and `<stem>.layout.inc` (`--format sdasz80`): addresses & `{PFX}_SIZE` / `{PFX}_OFF_{FIELD}` for statics/structs, and `{PFX}_{UPPER_SNAKE_VARIANT}` (16-bit range) for enums |
| `#[owned_by(Source)]` | `static mut` | Grants direct access to the named `#[interrupt(Source)]` ISR; requires `critical { ... }` (or `di`) elsewhere |
| `#[requires(di)]` | `fn` | Requires interrupts disabled at every call site (`critical { ... }`, `with bank(... requires di)`, or ISR) |
| `#[budget(cyclesT)]` / `#[budget(name = cyclesT)]` | `fn` | Enforces static path-sensitive WCET cycle budget (checked by `aun-z80`) |
| `#[wcet(cyclesT)]` | `extern "asm" fn` / `FnPtr` `type` alias | Declares worst-case T-state cost of an external assembly routine or typed function pointer for WCET analysis |
| `#[stack(N)]` | `extern "asm" fn` / `FnPtr` `type` alias | Declares worst-case stack usage in bytes (excluding caller's 2-byte `CALL` return address) for an external assembly routine or typed function pointer (recorded as a user assumption in stack analysis) |
| `#[fixed_mul(Type)]` | `extern "asm" fn` | Binds fixed-point `*` / `*%` for `Type` (e.g. `q8_8`, `q10_6`, or `fixed<i16, 8>`) to the declared external assembly routine (preserving its register ABI, `clobbers`, and rounding) |
| `#[fixed_rounding(trunc\|floor)]` | `mod` / `fn` | Selects signed fixed-point multiplication rounding: `floor` (default, arithmetic shift toward −∞) or `trunc` (truncate magnitude toward zero) |
| `#[allow_regs(REG, ...)]` | `mod` / `fn` | Explicitly allows the named target registers locally (e.g. Z80 shadow registers `AF'`, `BC'`, `DE'`, `HL'`), overriding `--no-shadow-regs` (`no_shadow_regs = true`) for that module or function; conflicts with target `reserved_regs(...)`, `z80(sm83)`, and `#[interrupt(..., using(shadow))]` |
| `#[max_iters(N)]` | `while` / `loop` / `for` / `extern "asm" fn` | Provides a compile-time iteration upper bound for WCET analysis |
| `#[unroll(P%)]` | `while` / `loop` / `for` | Sets a local loop-unrolling efficiency target (`P` in `0..=100`): `0%` disables unrolling, `100%` requests full unrolling, and `1%..=99%` chooses the smallest exact divisor achieving at least `P%` useful work (`B / (B + J/U)`). For eligible constant-trip loops on targets with automatic unrolling, `speed` and `#[hot]` default to 95% and `size` to 0%. An explicit percentage takes precedence |
| `#[checks(off)]` / `#[checks(overflow = off)]` | `mod` / `fn` | Overrides dynamic check generation locally |
| `#[interrupt]` / `#[interrupt(SourceName)]` / `#[interrupt(SourceName, using(RegSet))]` | `fn` | Marks an ISR (either bare/dynamically installed without an `interrupt_controller` source, or bound to a named `interrupt_controller` source) with hardware register save/restore, `RTE`/`RETI` return, and *Uchiguri* RAM isolation; optional `using(RegSet)` selects a hardware register set on targets with banked ISR register files (`using(bank1)`..`using(bank3)` on MCS-51; `using(shadow)` on Z80) |
| `#[test]` | `fn` | Marks a host unit test executed by `aun test` (excluded from target builds) |
| `#[cfg(test)]` | any item | Includes the item only under `aun test` builds |
| `#[mock("sym")]` | `fn` (with `#[cfg(test)]`) | Overrides an `extern "asm"` symbol during `aun test` host execution |

A user-provided `__aun_panic` assembly symbol replaces the default
`di; halt` stub. Declare the symbol in Aun and provide its implementation in a
linked `.s` file:

```aun
extern "asm" {
    fn __aun_panic(code: u8 in A, site: u16 in HL) clobbers();
}
```

The runtime passes the panic reason in `A` and the source site ID in `HL`.
The handler must not return: it may report the fault, reset the machine or stop
execution. Use a match `_` arm for recoverable handling of an invalid enum.
The host test interpreter reports the panic code and site as a test outcome;
it does not execute a target assembly handler. Disabling bounds or overflow
checks does not disable explicit enum traps or BCD validity traps.

---

## 10. Implemented Low-Level Extensions & C Interop

The following features are implemented in the toolchain for real-world module migration and mixed C/ASM builds:

- **ROM Constant Aggregates**: `const TABLE: [T; N] = [...]` and `const` struct declarations lower to `IrGlobal { in_rom: true }`, emitted as `.db` bytes in `_CODE` (0 bytes of RAM). Scalar `const` items remain compile-time constants.
- **Static RAM Globals, Fixed-Address MMIO & Initialization**: `static` / `static mut` declarations allocate persistent globals, optionally placed in a target-declared `space` or `bank` via `#[space(Name)]`, and optionally bound to a fixed address with `[volatile] static mut NAME: T @ <const_addr>;` (see [Target & Memory Model](target-and-memory.md)). Unbanked non-zero `static mut` initializers are packed into ROM (`s__INITIALIZER` / `__aun_init_rom` -> `s__INITIALIZED`, with `s__DATA` starting at `init_ram_end`) and copied on startup by `crt0` `gsinit` or `--format bin`'s `__aun_startup_init`; non-zero initializers on banked or state-scoped `static mut` items are rejected at compile time.
- **Critical Sections & SPSC `Queue<T, N>`**: `critical { ... }` evaluates a block with interrupts disabled via the target `interrupt_controller` (eliding inner `di`/`ei` when nested or already in an ISR, including in helpers reached through direct calls); `Queue<T, N>` provides a lock-free single-producer / single-consumer ring buffer (`.push(val)`, `.pop(&mut out) -> bool`, `.is_empty() -> bool`, `.len() -> u8`) with compile-time SPSC ownership checks.
- **Multi-File `aun test` & Extern Mocking**: Additional test harnesses can be listed in `aun.toml` `test_sources = [...]` or passed on the CLI; `#[cfg(test)]` items, `pub fn` implementations, and `#[mock("sym")]` overrides resolve `extern "asm"` symbols during host execution (`--strict-externs` rejects any unmocked call).
- **Call-Site `&mut T -> &T` Coercion**: Passing `&mut T` to a parameter expecting `&T` coerces implicitly at call sites.
- **Built-in Intrinsics Summary**:

  | Intrinsic | Signature | `unsafe`? | `aun test` behavior |
  | :--- | :--- | :---: | :--- |
  | `addr_of` | `addr_of(lvalue) -> u16` | No | Returns virtual address of local/global/field/element |
  | `mem_read_u8` / `mem_read_u8_volatile` | `(addr: u16) -> u8` | **Yes** | Reads byte from interpreter virtual memory (not mockable) |
  | `mem_read_u16` / `mem_read_u16_volatile` | `(addr: u16) -> u16` | **Yes** | Reads little-endian `u16` from interpreter virtual memory (not mockable) |
  | `mem_write_u8` / `mem_write_u8_volatile` | `(addr: u16, val: u8)` | **Yes** | Writes byte to interpreter virtual memory (not mockable) |
  | `mem_write_u16` / `mem_write_u16_volatile` | `(addr: u16, val: u16)` | **Yes** | Writes little-endian `u16` to interpreter virtual memory (not mockable) |
  | `io_in` | `io_in(addr: u8) -> u8` | No | Interceptable via interpreter I/O handler / mock |
  | `io_out` | `io_out(addr: u8, val: u8)` | No | Interceptable via interpreter I/O handler / mock |
  | `io_bit_in` | `io_bit_in(addr: u8, bit: u8) -> bool` | No | Interceptable via interpreter I/O handler / mock |
  | `io_bit_out` | `io_bit_out(addr: u8, bit: u8, val: bool)` | No | Interceptable via interpreter I/O handler / mock |
  | `assert!` | `assert!(cond: bool)` | No | Traps test on `false` (also feeds VRP) |
  | `const_assert!` | `const_assert!(cond [, "msg"])` | No | Compile-time constant assertion (fails compilation on `false`) |
  | `if const` | `if const cond { ... } else { ... }` | No | Compile-time branch; only the taken branch is type-checked and lowered |
  | `TARGET_PTR_BITS` / `TARGET_PTR_BYTES` | `u8` compile-time constants | No | Target pointer width in bits (`16`/`32`/`64`) or bytes (`2`/`4`/`8`) |
  | `sizeof::<T>()` / `enum_count::<E>()` / `enum_is_dense_zero::<E>()` | `() -> u16` / `() -> bool` (const-evaluable) | No | Byte size of `T` / variant count of enum `E` (also usable in type-level const expressions) / whether `E` has dense `0..N` discriminants |
  | `default::<T>()` | `() -> T` | No | Constructs the universal default value of `T` |
  | `reset_value` | `reset_value(p: &mut T)` | No | Runs recursive `on_exit` hooks for `T` and overwrites `*p` with `default::<T>()` |
  | `exit_value` | `exit_value(p: &mut T)` | **Yes** | Runs recursive `on_exit` hooks only (0-instruction no-op if `T` has no exit hooks; caller must not re-read/re-exit before reinitialization) |
  | `ctz` / `clz` / `popcnt` | `(x: u8 \| u16 \| u32) -> u8` | No | Trailing zeros (`ctz(0) == bits`), leading zeros (`clz(0) == bits`), population count |
  | `hash_u32` | `(k: K \| &K) -> u32` | No | Built-in 32-bit hash for scalar keys (Knuth multiplicative) and `[u8; M]` byte-array keys (FNV-1a); used by `HashMap` and `HashSet` |
  | `is_state!` | `is_state!(expr, Machine::State) -> bool` | No | Evaluates current FSM state tag |
- **Scalar-State `#[iterable]` Protocol & Bundled Static Containers**:
  - Annotating a struct's `impl` block with `#[iterable]` and defining `__iter_init(&self) -> S`, `__iter_has(&self, st: S) -> bool`, `__iter_next(&self, st: S) -> S`, and `__iter_get(&self, st: S) -> Item` (plus optional `__iter_get_mut(&mut self, st: S) -> &mut Item`) enables zero-allocation `for x in c` / `for x in c.iter()` / `for x in c.iter_mut()` loops without Level-2 reference-holding iterators.
  - The compiler bundles on-demand static containers (loaded automatically when referenced unless shadowed by user definitions): `Vec<T, N>`, `Ring<T, N>`, `BitSet<N>`, `EnumMap<E, V>`, `EnumSet<E>` (dense zero-based enums), `LinearMap<K, V, N>`, `SortedMap<K, V, N>`, `BinaryHeap<K, V, N>`, `IndexedHeap<K, N>`, `HashMap<K, V, N>` / `HashSet<K, N>` (power-of-two open addressing with backward-shift deletion), `FenwickTree<T, N>`, and `DisjointSet<N>` (Union-Find).
- **Caller-Site Diagnostics (`#[track_caller]`)**: Annotating a function or method with `#[track_caller]` propagates the caller's source location into `assert!` / panic traps both during host `aun test` execution and across MIR inlining (used by bundled container accessors such as `Vec::get`, `BitSet::set`, `EnumMap::get`, and `EnumSet::insert`).
- **Field-Level Alignment (`#[align(N)]`) & Generalized `#[layout(soa)]`**: Struct fields may carry a power-of-two `#[align(N)]` attribute (e.g. `#[align(256)] buf: [u8; 16]`), padding the field offset to `N` and propagating alignment to `static`, `const`, and state-scoped `static` globals. `#[layout(soa)]` (optionally paired with `#[align(256)]`) applies to both `Pool<Struct, N>` and `[Struct; N]` static arrays, synthesizing per-field aligned arrays (`__soa_<NAME>_<field>`) accessed via `ARR[i].field` (enabling zero-add page-aligned byte indexing on 8-bit targets such as Z80).
- **Custom Struct `on_exit` Hooks**: A `struct` may define `fn on_exit(&mut self)` in an `impl` block. When present, `Pool::free`, enclosing `state` exits, `reset_value`, and `exit_value` call that custom hook instead of automatically traversing every field (allowing containers to exit only live slots `0..self.len`).
- **State Inspection & Assertions**: `is_state!(expr, Machine::State)` and `assert!(cond)`. `assert!(cond)` traps on violation in debug builds and `aun test`, and the optimizer uses the asserted condition to refine subsequent value ranges (including across control-flow edges) in **both** debug and release builds. It does not apply facts before the assertion or to changed/reloaded values. Violating an `assert!` in a release build (where runtime traps are stripped) is undefined behavior.
- **Range Annotations (`T in a..=b` / `T in a..b`) & Type Aliases (`type Name = ...;`)**: Any integer or fixed-point type position (parameters, return types, locals, struct fields, and `type` aliases such as `type Vol = u8 in 0..=15;` or `type Unit = q8_8 in -1.0..=1.0;`) accepts a closed (`a..=b`) or half-open (`a..b`) range annotation, with literals or `const` identifiers (optionally negated) as bounds. Range annotations are refinement constraints on the underlying representation (operators still compute in the base width). Widening assignments are implicit; narrowing assignments require the frontend's fixed range inference (constants, ranged values, `& mask`, `>> n`, `% k`, interval arithmetic, and constant-comparison `if` narrowing) to prove containment, or an explicit conversion:
  - `x as| T` — saturating clamp to the target range (supports `_` to infer from context).
  - `x as% T` — Euclidean wrap into the target range (power-of-two `0..=2^k-1` lowers to a single `&` mask; arbitrary widths supported).
  - `x as! T` — checked conversion (traps in debug/`aun test`, VRP assumption in release).
  Ranged parameters emit a callee-entry range check in debug builds and feed the range directly to VRP in release builds.
- **C ABI Exports & Symbol Prefixing (`pub fn`, `#[export]`)**: Under `aun build --format sdasz80`, every `pub fn name(...)` or `#[export]` function is exported as a C-compatible `_name::` symbol adhering to SDCC `--sdcccall(1)`. Under `--format bin` mixed `.aun` + `.s` builds, `--symbol-prefix <pfx>` / `aun.toml` `symbol_prefix` and `#[export]` / `#[export("...")]` emit matching prefixed/aliased symbols cleanly without manual `.equ` shims.
- **Overlay Swap Descriptor & Space IDs**: `target` declarations pre-register built-in `struct LoadOp { blob_id: u8, space: u8, dst: u16, size: u16 }` and `SPACE_<Name>: u8` constants for `on_swap(ops: &const [LoadOp])` callbacks.
- **`extern "asm"` Register Bindings**: Every parameter and return type specifies its register (`in A`, `in HL`, `in DE`, `in L`, etc.), and `clobbers(...)` may be empty.

### BCD digit traversal

`for digit in value.digits_msd()` / `.digits_lsd()` traverse significant
numeric digits (`u8`), with zero represented by one zero digit. The `_padded`
forms (`digits_msd_padded`, `digits_lsd_padded`) traverse exactly the declared
BCD width. The receiver is evaluated, copied and validated once before the
loop; its original may change without affecting traversal. These bounded
`for` forms support `break` and `continue` and need no allocated iterator.
See [BCD digit traversal](bcd.md#walking-digits-without-a-conversion-buffer)
for right-aligned rendering and the fixed-width alternatives.
