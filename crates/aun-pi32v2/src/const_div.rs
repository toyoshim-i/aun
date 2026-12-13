//! Constant integer division and remainder lowering via Granlund–Montgomery
//! multiply-high (`r1_r0 = a * b (u|s)`) + shifts for pi32v2 (#538).
//!
//! Replaces ~65-cycle hardware `/` instructions with 3–6 cycle branchless sequences
//! that are bit-exact across the entire 32-bit unsigned and signed domains.

use crate::codegen::CodegenPi32v2;
use aun_ir::{IrBinOp, IrType, ValueId};
use std::fmt::Write as _;

/// Hacker's Delight (2nd ed., Fig. 10-2) magic multiplier for 32-bit unsigned division `n / d`
/// (`d >= 3`, `!d.is_power_of_two()`).
///
/// Returns `(magic, add_indicator, shift)`:
/// - If `!add_indicator`: `n / d == mulhi_u(n, magic) >> shift`
/// - If `add_indicator`: `q = mulhi_u(n, magic); n / d == (q + ((n - q) >> 1)) >> (shift - 1)`
pub(crate) fn magic_u32(d: u32) -> (u32, bool, u32) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let d64 = u64::from(d);
    let two31: u64 = 1u64 << 31;
    let two32: u64 = 1u64 << 32;
    // nc = 2^32 - (2^32 % d) - 1 = floor(2^32 / d) * d - 1
    let nc = two32 - (two32 % d64) - 1;
    let mut p: u32 = 31;
    let mut add = false;
    let mut q1 = two31 / nc;
    let mut r1 = two31 - q1 * nc;
    let mut q2 = (two31 - 1) / d64;
    let mut r2 = (two31 - 1) - q2 * d64;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = 2 * q1 + 1;
            r1 = 2 * r1 - nc;
        } else {
            q1 *= 2;
            r1 *= 2;
        }
        if r2 + 1 >= d64 - r2 {
            if q2 >= two31 - 1 {
                add = true;
            }
            q2 = 2 * q2 + 1;
            r2 = 2 * r2 + 1 - d64;
        } else {
            if q2 >= two31 {
                add = true;
            }
            q2 *= 2;
            r2 = 2 * r2 + 1;
        }
        let delta = d64 - 1 - r2;
        if !(p < 64 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    let m = ((q2 + 1) & 0xFFFF_FFFF) as u32;
    let s = p - 32;
    (m, add, s)
}

/// Hacker's Delight (2nd ed., Fig. 10-1) magic multiplier for 32-bit signed division `n / d`
/// (`|d| >= 3`, `!d.unsigned_abs().is_power_of_two()`, `d != i32::MIN`).
///
/// Returns `(magic, shift)`:
/// 1. `q = mulhi_s(n, magic)`
/// 2. If `d > 0 && magic < 0`: `q = q.wrapping_add(n)`
///    Else if `d < 0 && magic > 0`: `q = q.wrapping_sub(n)`
/// 3. `q >>= shift` (arithmetic)
/// 4. `q = q.wrapping_add((q as u32) >> 31 as i32)` (truncate toward zero)
pub(crate) fn magic_i32(d: i32) -> (i32, u32) {
    debug_assert!(d != i32::MIN && d.unsigned_abs() >= 3 && !d.unsigned_abs().is_power_of_two());
    let two31: u64 = 1u64 << 31;
    let ad = u64::from(d.unsigned_abs());
    let t = two31 + u64::from((d as u32) >> 31);
    let anc = t - 1 - (t % ad);
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31 - q1 * anc;
    let mut q2 = two31 / ad;
    let mut r2 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 *= 2;
        r1 *= 2;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 *= 2;
        r2 *= 2;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = (q2 + 1) as i32;
    if d < 0 {
        m = m.wrapping_neg();
    }
    let s = p - 32;
    (m, s)
}

impl CodegenPi32v2<'_> {
    /// Emits a branchless multiply-high / shift lowering for integer `Div` or `Rem` by a
    /// non-zero compile-time constant (#538). Returns `true` if handled.
    ///
    /// Clobbers only `r0`, `r1`, `r2` (matching `inst_clobbers_r2` in `regalloc.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_emit_const_div_rem(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        sz: u16,
        signed: bool,
    ) -> bool {
        if matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0) {
            return false;
        }
        let Some(raw_d) = self.const_val_ext(rhs, sz, signed) else {
            return false;
        };
        if raw_d == 0 {
            return false;
        }
        if signed && (raw_d as i32) == i32::MIN {
            return false;
        }

        let is_rem = op == IrBinOp::Rem;

        // Trivial divisors: d == 1 (signed/unsigned) or d == -1 (signed).
        if raw_d == 1 {
            if is_rem {
                let dr = self.dst_reg_or(dst, 0);
                let _ = writeln!(self.asm, "\tr{dr} = 0");
                self.finish_dst(dr, fid, dst, sz);
            } else {
                let dr = self.dst_reg_or(dst, 0);
                self.emit_load_val(dr, fid, lhs, sz, signed);
                self.finish_dst(dr, fid, dst, sz);
            }
            return true;
        }
        if signed && (raw_d as i32) == -1 {
            let dr = self.dst_reg_or(dst, 0);
            if is_rem {
                let _ = writeln!(self.asm, "\tr{dr} = 0");
            } else {
                let lr = self.load_val_or_reg(0, fid, lhs, sz, true);
                let _ = writeln!(self.asm, "\tr{dr} = 0x0 - r{lr}");
            }
            self.finish_dst(dr, fid, dst, sz);
            return true;
        }

        if !signed {
            // Unsigned constant division / remainder.
            if raw_d.is_power_of_two() {
                let dr = self.dst_reg_or(dst, 0);
                let lr = self.load_val_or_reg(0, fid, lhs, sz, false);
                if is_rem {
                    let mask = raw_d - 1;
                    if mask <= 65535 {
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr} & {mask}");
                    } else {
                        self.emit_mov_u32(1, mask);
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr} & r1");
                    }
                } else {
                    let k = raw_d.trailing_zeros();
                    let _ = writeln!(self.asm, "\tr{dr} = r{lr} >> {k}");
                }
                self.finish_dst(dr, fid, dst, sz);
                return true;
            }

            let (m, add, s) = magic_u32(raw_d);
            let need_lhs_preserved = add || is_rem;
            let nr = self.load_lhs_for_div(fid, lhs, sz, false, need_lhs_preserved);
            self.emit_mov_u32(1, m);
            let _ = writeln!(self.asm, "\tr1_r0 = r{nr} * r1 (u)");
            if !add {
                if is_rem {
                    if s > 0 {
                        let _ = writeln!(self.asm, "\tr0 = r1 >> {s}");
                    } else {
                        let _ = writeln!(self.asm, "\tr0 = r1");
                    }
                    self.emit_mul_by_const(0, raw_d, false);
                    let dr = self.dst_reg_or(dst, 0);
                    let _ = writeln!(self.asm, "\tr{dr} = r{nr} - r0");
                    self.finish_dst(dr, fid, dst, sz);
                } else {
                    let dr = self.dst_reg_or(dst, 0);
                    if s > 0 {
                        let _ = writeln!(self.asm, "\tr{dr} = r1 >> {s}");
                    } else {
                        let _ = writeln!(self.asm, "\tr{dr} = r1");
                    }
                    self.finish_dst(dr, fid, dst, sz);
                }
            } else {
                // Overflow-free: q = r1; r0 = (q + ((n - q) >> 1)) >> (s - 1).
                let _ = writeln!(self.asm, "\tr0 = r{nr} - r1");
                let _ = writeln!(self.asm, "\tr0 = r0 >> 1");
                if is_rem {
                    let _ = writeln!(self.asm, "\tr0 = r0 + r1");
                    if s > 1 {
                        let _ = writeln!(self.asm, "\tr0 = r0 >> {}", s - 1);
                    }
                    self.emit_mul_by_const(0, raw_d, false);
                    let dr = self.dst_reg_or(dst, 0);
                    let _ = writeln!(self.asm, "\tr{dr} = r{nr} - r0");
                    self.finish_dst(dr, fid, dst, sz);
                } else {
                    let dr = self.dst_reg_or(dst, 0);
                    if s > 1 {
                        let _ = writeln!(self.asm, "\tr0 = r0 + r1");
                        let _ = writeln!(self.asm, "\tr{dr} = r0 >> {}", s - 1);
                    } else {
                        let _ = writeln!(self.asm, "\tr{dr} = r0 + r1");
                    }
                    self.finish_dst(dr, fid, dst, sz);
                }
            }
            return true;
        }

        // Signed constant division / remainder (truncating toward zero).
        let d = raw_d as i32;
        let abs_d = d.unsigned_abs();
        if abs_d.is_power_of_two() {
            let k = abs_d.trailing_zeros();
            let nr = self.load_lhs_for_div(fid, lhs, sz, true, true);
            if k == 1 {
                let _ = writeln!(self.asm, "\tr1 = r{nr} >> 31");
            } else {
                let _ = writeln!(self.asm, "\tr1 = r{nr} >>> {}", k - 1);
                let _ = writeln!(self.asm, "\tr1 = r1 >> {}", 32 - k);
            }
            let _ = writeln!(self.asm, "\tr0 = r{nr} + r1");
            if is_rem {
                let _ = writeln!(self.asm, "\tr0 = r0 >>> {k}");
                let _ = writeln!(self.asm, "\tr0 = r0 << {k}");
                // Note: x % (-2^k) == x % (2^k) == x - ((x / 2^k) * 2^k)
                let dr = self.dst_reg_or(dst, 0);
                let _ = writeln!(self.asm, "\tr{dr} = r{nr} - r0");
                self.finish_dst(dr, fid, dst, sz);
            } else {
                let dr = self.dst_reg_or(dst, 0);
                if d > 0 {
                    let _ = writeln!(self.asm, "\tr{dr} = r0 >>> {k}");
                } else {
                    let _ = writeln!(self.asm, "\tr0 = r0 >>> {k}");
                    let _ = writeln!(self.asm, "\tr{dr} = 0x0 - r0");
                }
                self.finish_dst(dr, fid, dst, sz);
            }
            return true;
        }

        let (m, s) = magic_i32(d);
        let need_add = d > 0 && m < 0;
        let need_sub = d < 0 && m > 0;
        let need_lhs_preserved = need_add || need_sub || is_rem;
        let nr = self.load_lhs_for_div(fid, lhs, sz, true, need_lhs_preserved);
        self.emit_mov_u32(1, m as u32);
        let _ = writeln!(self.asm, "\tr1_r0 = r{nr} * r1 (s)");
        if need_add {
            let _ = writeln!(self.asm, "\tr1 = r1 + r{nr}");
        } else if need_sub {
            let _ = writeln!(self.asm, "\tr1 = r1 - r{nr}");
        }
        if s > 0 {
            let _ = writeln!(self.asm, "\tr0 = r1 >>> {s}");
            let _ = writeln!(self.asm, "\tr1 = r0 >> 31");
            if is_rem {
                let _ = writeln!(self.asm, "\tr0 = r0 + r1");
                self.emit_mul_by_const(0, raw_d, true);
                let dr = self.dst_reg_or(dst, 0);
                let _ = writeln!(self.asm, "\tr{dr} = r{nr} - r0");
                self.finish_dst(dr, fid, dst, sz);
            } else {
                let dr = self.dst_reg_or(dst, 0);
                let _ = writeln!(self.asm, "\tr{dr} = r0 + r1");
                self.finish_dst(dr, fid, dst, sz);
            }
        } else {
            let _ = writeln!(self.asm, "\tr0 = r1 >> 31");
            if is_rem {
                let _ = writeln!(self.asm, "\tr0 = r1 + r0");
                self.emit_mul_by_const(0, raw_d, true);
                let dr = self.dst_reg_or(dst, 0);
                let _ = writeln!(self.asm, "\tr{dr} = r{nr} - r0");
                self.finish_dst(dr, fid, dst, sz);
            } else {
                let dr = self.dst_reg_or(dst, 0);
                let _ = writeln!(self.asm, "\tr{dr} = r1 + r0");
                self.finish_dst(dr, fid, dst, sz);
            }
        }
        true
    }

    /// Loads `lhs` into a register that will survive `r1_r0 = r{nr} * r1` when `preserve` is true
    /// (keeping an existing `r4..r13` register or loading into `r2`), or into `r0` otherwise.
    fn load_lhs_for_div(
        &mut self,
        fid: u32,
        lhs: ValueId,
        sz: u16,
        signed: bool,
        preserve: bool,
    ) -> u8 {
        if !preserve {
            return self.load_val_or_reg(0, fid, lhs, sz, signed);
        }
        let r = self.load_val_or_reg(2, fid, lhs, sz, signed);
        if r <= 1 {
            let _ = writeln!(self.asm, "\tr2 = r{r}");
            2
        } else {
            r
        }
    }

    /// Emits `r{reg} = r{reg} * d` using immediate multiply when `d` fits in `0..=127`.
    fn emit_mul_by_const(&mut self, reg: u8, raw_d: u32, signed: bool) {
        if !signed && raw_d <= 127 {
            let _ = writeln!(self.asm, "\tr{reg} = r{reg} * {raw_d}");
        } else if signed && (raw_d as i32) > 0 && (raw_d as i32) <= 127 {
            let _ = writeln!(self.asm, "\tr{reg} = r{reg} * {}", raw_d as i32);
        } else {
            self.emit_mov_u32(1, raw_d);
            let _ = writeln!(self.asm, "\tr{reg} = r{reg} * r1");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_u32_div(n: u32, d: u32) -> u32 {
        let (m, add, s) = magic_u32(d);
        let q = ((u64::from(n) * u64::from(m)) >> 32) as u32;
        if !add {
            q >> s
        } else {
            let t = (n.wrapping_sub(q)) >> 1;
            q.wrapping_add(t) >> (s - 1)
        }
    }

    fn eval_i32_div(n: i32, d: i32) -> i32 {
        let (m, s) = magic_i32(d);
        let mut q = ((i64::from(n) * i64::from(m)) >> 32) as i32;
        if d > 0 && m < 0 {
            q = q.wrapping_add(n);
        } else if d < 0 && m > 0 {
            q = q.wrapping_sub(n);
        }
        q >>= s;
        q.wrapping_add(((q as u32) >> 31) as i32)
    }

    #[test]
    fn magic_u32_exact_across_tsc16_and_boundary_divisors() {
        let divisors: &[u32] = &[
            3,
            5,
            6,
            7,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            24,
            100,
            1000,
            3072,
            16129,
            32512,
            32767,
            65535,
            129032,
            0x7FFF_FFFF,
            0x8000_0001,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ];
        for &d in divisors {
            let mut edges = vec![
                0u32,
                1,
                2,
                d.saturating_sub(2),
                d.saturating_sub(1),
                d,
                d.saturating_add(1),
                d.saturating_mul(2).saturating_sub(1),
                d.saturating_mul(2),
                0x7FFF_FFFF,
                0x8000_0000,
                u32::MAX - 1,
                u32::MAX,
            ];
            let mut x = 0x1234_5678u32 ^ d;
            for _ in 0..512 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                edges.push(x);
            }
            for n in edges {
                assert_eq!(eval_u32_div(n, d), n / d, "u32 {n} / {d}");
            }
        }
    }

    #[test]
    fn magic_i32_exact_across_tsc16_and_boundary_divisors() {
        let divisors: &[i32] = &[
            3,
            -3,
            5,
            -5,
            6,
            -6,
            7,
            -7,
            9,
            -9,
            10,
            -10,
            14,
            -14,
            100,
            -100,
            3072,
            -3072,
            16129,
            -16129,
            32512,
            -32512,
            129032,
            -129032,
            i32::MAX,
            i32::MIN + 1,
        ];
        for &d in divisors {
            let ad = d.unsigned_abs() as i64;
            let mut edges = vec![
                0i32,
                1,
                -1,
                2,
                -2,
                i32::MIN,
                i32::MIN + 1,
                i32::MAX - 1,
                i32::MAX,
            ];
            for off in [-2i64, -1, 0, 1, 2] {
                for base in [ad, -ad, 2 * ad, -2 * ad] {
                    let v = base + off;
                    if (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v) {
                        edges.push(v as i32);
                    }
                }
            }
            let mut x = 0x9E37_79B9u32 ^ (d as u32);
            for _ in 0..512 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                edges.push(x as i32);
            }
            for n in edges {
                assert_eq!(eval_i32_div(n, d), n / d, "i32 {n} / {d}");
            }
        }
    }
}
