---
id: bcd
title: Packed BCD Decimal Values
summary: bcd<1> through bcd<16>, decimal arithmetic and shifts, integer conversions, digit access, ASCII formatting, and layout advice.
category: guide
---
# Packed BCD decimal values

`bcd<N>` is an unsigned decimal value with `N` decimal digits, for every
integer `N` from 1 through 16. Its range is `0..=10^N-1`. Odd digit counts
are supported. Use this type for counters, scores and decimal displays that
need a decimal representation rather than binary or fixed-point arithmetic.

```aun
let score: bcd<7> = 1234567;
let increment: bcd<7> = 100;
let next: bcd<7> = score +% increment;
let units: u8 = next.digit(0u8);
let mut display: [u8; 7] = [0u8; 7];
next.to_ascii(&mut display); // "1234667", without a trailing NUL
```

## Representation and copies

Storage occupies `ceil(N / 2)` bytes, with the least significant byte first
and the least significant digit in each byte's low nibble. For example,
`12345 as bcd<5>` occupies `[0x45, 0x23, 0x01]`. Every used nibble must be
`0..=9`. For odd `N`, the unused high nibble of the last byte must be zero.
There is no sign nibble or implicit terminator.

Values can be local variables, constants, statics, array elements and struct
fields. Assignment, function parameters and function results have value
semantics. Generated IR passes a BCD parameter by address and copies it into
callee storage; aggregate results use a hidden output pointer. For assembly
interfaces, pass an explicit `&bcd<N>` or `&mut bcd<N>`; a by-value
`extern "asm"` parameter or result is rejected. Do not assume a scalar integer
register ABI for this type.

## Operations

Both operands of addition, subtraction and comparison must have the same
`bcd<N>` type. Use an explicit cast to resize a value first.

| Operation | Meaning |
| --- | --- |
| `+`, `-` | Trap with `Overflow` when overflow checks are enabled; otherwise wrap modulo `10^N` |
| `+%`, `-%` | Always wrap modulo `10^N` |
| `+\|`, `-\|` | Saturate at `10^N-1` or zero |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | Unsigned numeric comparison |
| `<<`, `>>` | Shift by **decimal digits**, with a `u8` count |
| `+=`, `-=`, `<<=`, `>>=` | Corresponding checked operation followed by assignment |

Overflow checks normally follow debug/release settings, as for integer
arithmetic. A left shift appends zero digits and discards digits beyond the
width; discarding a nonzero digit traps when overflow checks are enabled.
A right shift discards low digits without an overflow trap. Counts of `N`
or more produce zero, with the same left-shift overflow rule. A zero shifted
left by any count remains zero. Multiplication, division, remainder, bitwise
operations and unary operators are rejected.

`value.digit(index: u8) -> u8` returns the digit counted from the least
significant position, starting at zero. An index of `N` or more returns zero.
`value.to_ascii(&mut [u8; N])` writes exactly `N` bytes, most significant digit
first, with leading ASCII zeroes and no NUL. The destination length must
match the digit count exactly.

## Numeric conversions

A contextual, unsuffixed integer literal such as `let x: bcd<3> = 123;` must
fit the decimal width. There is no BCD literal suffix.

Explicit integer-to-BCD casts convert the numeric value modulo `10^N`:
`12345 as bcd<3>` is 345, and `(-1i16) as bcd<3>` is 999. All six built-in
integer types are supported. An unsuffixed literal explicitly cast to BCD
can use the full 16-digit decimal range without an intermediate narrow
integer value.

A BCD-to-integer cast converts the number modulo the destination integer
width; signed destinations interpret those bits using two's complement.
For example, `(65537 as bcd<5>) as u16` is 1. A cast between BCD widths keeps
the low destination digits when narrowing and zero-extends when widening.
Boolean, enum, fixed-point and reference conversions require a separate
supported conversion; they do not reinterpret BCD storage as an integer.

## External data and traps

`bcd<N>` values constructed by literals, integer casts, arithmetic, shifts, or
`bcd<N>::from(&bytes)` are always canonical packed BCD. To import raw packed
bytes from external memory or assembly, call `bcd<N>::from(&raw)` where `raw`
has type `[u8; ceil(N / 2)]`. `bcd<N>::from` validates every used decimal
nibble (`0..=9`) and checks that any unused odd-width high nibble is zero,
trapping with `InvalidBcd` (panic code 10) on invalid input, including in
release builds. Operations on already-canonical `bcd<N>` values do not repeat
that validation on every use.
The Z80 `__aun_panic` hook receives the caller's source-site ID. As with other
panic reasons, the hook must not return; see the
[language reference](language-reference.md#9-attributes-summary).

## Choosing a digit count and backend behavior

Choose the width required by the application. If either an odd or even width
is suitable, consider the even width: the same byte storage can hold one
additional digit, and byte arithmetic avoids odd-width masking and the
extra high-nibble overflow test. For example, both `bcd<7>` and `bcd<8>` occupy
four bytes. Increasing the width changes the overflow limit, so it is a
semantic choice. Even widths are an optimization opportunity, not a universal
cycle-count guarantee; measure the relevant workload and generated code.

Whole-value algorithms are lowered through canonical IR operations
(`BcdChain`, `BcdCompare`, `BcdRight`, `BcdFromInt`) and shared helper
functions. Z80 selects `ADC`/`SBC` followed by `DAA` for decimal byte
arithmetic and integer-to-BCD conversion, MSB-to-LSB byte comparisons for
`==`/`!=`/`<`/`<=`/`>`/`>=`, and `LDIR`/`RLD`/`RRD` for digit shifts. Constant
even digit shifts use byte copy/zero-fill; constant odd shifts add one
nibble-rotation pass; shifts by `N` or more zero-fill directly. Runtime counts
use a bounded digit loop. The host interpreter executes the same semantics;
MCS-51 uses a portable expansion into ordinary integer IR. This keeps the
decimal rules independent of an ISA.

## Walking digits without a conversion buffer

Use `for digit in value.digits_msd()` for most-significant-first traversal,
or `.digits_lsd()` for least-significant-first traversal. Both yield numeric
`u8` digits, omit leading zeroes, and yield one zero for a zero value.
Use `.digits_msd_padded()` or `.digits_lsd_padded()` to yield exactly `N`
digits, including leading zeroes. These are compiler-supported `for` forms;
they do not create a general iterator object and cannot be stored in a local.

```aun
// Right-aligned decimal display, without first counting significant digits.
let mut x: u8 = 19u8;
for digit in score.digits_lsd() {
    draw_digit(x, digit); // application function, digit is 0..=9
    x = x -% 1u8;
}

// Fixed-width display from left to right, including zero padding.
let mut x: u8 = 0u8;
for digit in score.digits_msd_padded() {
    draw_digit(x, digit);
    x = x +% 1u8;
}
```

The receiver (a BCD value or reference) is evaluated and snapshotted once.
Changing the original in the body does not change the sequence. The digit
binding is immutable; `break`, `continue` and nested loops work as for other
`for` loops. The inferred WCET iteration bound is `N`, including for
significant-digit traversal.

Traversal has O(N) work and uses one cached packed byte for its two digits.
It avoids the repeated snapshots and index dispatch of calling `.digit(i)` for
every position. Significant-digit traversal first
finds the highest nonzero digit in the already validated snapshot. Choose
`_padded` when the complete width is wanted, avoiding that length scan.

## Arithmetic cost and direct destinations

The common IR keeps a full-width packed-decimal carry chain explicit. Z80
keeps carry/borrow in the CPU flag between successive `ADC`/`SBC` and `DAA`
instructions, instead of converting it to an integer after every byte.
Odd-width final stores mask the unused nibble and return decimal overflow,
so visible output bytes remain canonical throughout the operation.

Wrapping and saturating addition/subtraction and right shifts (`>>`) can write
directly into an assignment, initializer or aggregate return destination. The
frontend emits operand snapshots by default for aliasing safety, and MIR
snapshot elision (`elide_bcd_operand_snapshots`) removes redundant `ldir`
operand copies whenever no intervening write can modify the source and the
destination is proven either disjoint from or identical to the source (such as
`a = a +| b`, `a > b`, or `a = a >> 1u8`). On Z80, an in-place 1-digit right
shift (`>> 1u8`) skips copying entirely and emits direct `rrd` instructions.
Checked syntax retains result staging so a failed overflow check leaves the
destination unchanged; this staging is currently retained even when a release
build disables the check.

An isolated Z80 release fixture `R = A +% B`, with `A` all nines and `B = 1`,
has the following before/after costs. These include validation, snapshots and
result handling, rather than only the decimal instruction sequence:

| Digits | Executed T-states | Code bytes |
| --- | --- | --- |
| 3 | 1262 → 1047 | 275 → 236 |
| 8 | 3433 → 2714 | 546 → 433 |
| 16 | 6890 → 5468 | 996 → 801 |

The worst-case carry chain remains O(N). These paths do not special-case
all-nine scores or add per-byte early-exit branches. Small-constant dispatch
and further removal of checked-syntax temporaries are separate optimization
opportunities. Runtime binary-to-BCD conversion still has its own cost;
keep accumulated values in BCD across updates when that suits the workload.

Further constant-update and checked-destination work is tracked in
[issue #120](https://github.com/toyoshim-i/aun/issues/120).
