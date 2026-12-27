//! Granlund–Montgomery magic multipliers for constant integer division and remainder.
//!
//! Shared across 32/64-bit backends so slow hardware division instructions can be lowered
//! into branchless multiply-high + shift sequences that are bit-exact across the entire
//! `u32` and `i32` domains.

/// Hacker's Delight (2nd ed., Fig. 10-2) magic multiplier for 32-bit unsigned division `n / d`
/// (`d >= 3`, `!d.is_power_of_two()`).
///
/// Returns `(magic, add_indicator, shift)`:
/// - If `!add_indicator`: `n / d == mulhi_u(n, magic) >> shift`
/// - If `add_indicator`: `q = mulhi_u(n, magic); n / d == (q + ((n - q) >> 1)) >> (shift - 1)`
pub fn magic_u32(d: u32) -> (u32, bool, u32) {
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
/// 4. `q = q.wrapping_add(((q as u32) >> 31) as i32)` (truncate toward zero)
pub fn magic_i32(d: i32) -> (i32, u32) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_magic_u32(n: u32, d: u32) -> u32 {
        let (m, add, s) = magic_u32(d);
        let q = ((u64::from(n) * u64::from(m)) >> 32) as u32;
        if !add {
            q >> s
        } else {
            let t = ((n - q) >> 1) + q;
            t >> (s - 1)
        }
    }

    fn eval_magic_i32(n: i32, d: i32) -> i32 {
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
    fn magic_u32_matches_exact_division_on_edge_cases() {
        let divisors = [
            3u32,
            5,
            6,
            7,
            9,
            10,
            12,
            100,
            1000,
            65535,
            0x8000_0001,
            u32::MAX,
        ];
        let dividends = [
            0u32,
            1,
            2,
            3,
            7,
            9,
            10,
            99,
            100,
            65535,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            u32::MAX - 1,
            u32::MAX,
        ];
        for d in divisors {
            for n in dividends {
                assert_eq!(eval_magic_u32(n, d), n / d, "n={n}, d={d}");
            }
            for k in [d - 1, d, d.saturating_add(1)] {
                assert_eq!(eval_magic_u32(k, d), k / d, "k={k}, d={d}");
            }
        }
    }

    #[test]
    fn magic_i32_matches_exact_division_on_edge_cases() {
        let divisors = [
            3i32,
            -3,
            5,
            -5,
            7,
            -7,
            10,
            -10,
            100,
            -100,
            i32::MAX,
            -i32::MAX,
        ];
        let dividends = [
            i32::MIN,
            i32::MIN + 1,
            -1000,
            -10,
            -7,
            -3,
            -1,
            0,
            1,
            3,
            7,
            10,
            1000,
            i32::MAX - 1,
            i32::MAX,
        ];
        for d in divisors {
            for n in dividends {
                assert_eq!(eval_magic_i32(n, d), n / d, "n={n}, d={d}");
            }
        }
    }
}
