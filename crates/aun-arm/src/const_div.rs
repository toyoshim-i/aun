//! Granlund–Montgomery / Hacker's Delight (Ch. 10) constant-divisor
//! strength reduction for 32-bit signed and unsigned integer division (#737).

/// Signed 32-bit division magic multiplier and right-shift amount.
///
/// For any `d` with `|d| >= 3` and `|d|` not a power of two, returns `(m, shift)` such that
/// for every `n: i32`:
/// - `q0 = ((n as i64 * m as i64) >> 32) as i32` (`smmul`)
/// - `q1 = if d > 0 && m < 0 { q0.wrapping_add(n) } else if d < 0 && m > 0 { q0.wrapping_sub(n) } else { q0 }`
/// - `q2 = q1 >> shift` (`asr`)
/// - `q = q2.wrapping_add(((q2 as u32) >> 31) as i32)` (`add q, q, q, lsr #31`)
///
/// The resulting `q` equals `n / d` (truncating toward zero) for all `n in i32::MIN..=i32::MAX`.
pub(crate) fn magic_signed_32(d: i32) -> (i32, u32) {
    debug_assert!(d.unsigned_abs() >= 3 && !d.unsigned_abs().is_power_of_two());
    let two31: u32 = 0x8000_0000;
    let ad = d.unsigned_abs();
    let t = two31.wrapping_add((d as u32) >> 31);
    let anc = t - 1 - (t % ad);
    let mut p: u32 = 31;
    let mut q1 = two31 / anc;
    let mut r1 = two31 - q1 * anc;
    let mut q2 = two31 / ad;
    let mut r2 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 <<= 1;
        r1 <<= 1;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 <<= 1;
        r2 <<= 1;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = q2.wrapping_add(1) as i32;
    if d < 0 {
        m = m.wrapping_neg();
    }
    let shift = p - 32;
    (m, shift)
}

/// Unsigned 32-bit division magic multiplier, add-indicator, and right-shift amount.
///
/// For any `d >= 3` not a power of two, returns `(m, add_indicator, shift)` such that
/// for every `n: u32`:
/// - `q0 = ((n as u64 * m as u64) >> 32) as u32` (`umull`)
/// - if `!add_indicator`: `q = q0 >> shift`
/// - if `add_indicator`: `shift >= 1` and `q = (q0 + ((n - q0) >> 1)) >> (shift - 1)`
///
/// The resulting `q` equals `n / d` for all `n in 0..=u32::MAX`.
pub(crate) fn magic_unsigned_32(d: u32) -> (u32, bool, u32) {
    debug_assert!(d >= 3 && !d.is_power_of_two());
    let mut add_indicator = false;
    let d64 = u64::from(d);
    let two31: u64 = 1u64 << 31;
    let two32: u64 = 1u64 << 32;
    let nc = two32 - 1 - (two32 % d64);
    let mut p: u32 = 31;
    let mut q1 = two31 / nc;
    let mut r1 = two31 - q1 * nc;
    let mut q2 = (two31 - 1) / d64;
    let mut r2 = (two31 - 1) - q2 * d64;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = (q1 << 1) + 1;
            r1 = (r1 << 1) - nc;
        } else {
            q1 <<= 1;
            r1 <<= 1;
        }
        if r2 + 1 >= d64 - r2 {
            if q2 >= 0x7FFF_FFFF {
                add_indicator = true;
            }
            q2 = (q2 << 1) + 1;
            r2 = (r2 << 1) + 1 - d64;
        } else {
            if q2 >= two31 {
                add_indicator = true;
            }
            q2 <<= 1;
            r2 = (r2 << 1) + 1;
        }
        let delta = d64 - 1 - r2;
        if !(p < 64 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    let m = (q2 + 1) as u32;
    let shift = p - 32;
    (m, add_indicator, shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_signed(n: i32, d: i32) -> i32 {
        let (m, shift) = magic_signed_32(d);
        let q0 = ((i64::from(n) * i64::from(m)) >> 32) as i32;
        let q1 = if d > 0 && m < 0 {
            q0.wrapping_add(n)
        } else if d < 0 && m > 0 {
            q0.wrapping_sub(n)
        } else {
            q0
        };
        let q2 = q1 >> shift;
        q2.wrapping_add(((q2 as u32) >> 31) as i32)
    }

    fn eval_unsigned(n: u32, d: u32) -> u32 {
        let (m, add, shift) = magic_unsigned_32(d);
        let q0 = ((u64::from(n) * u64::from(m)) >> 32) as u32;
        if !add {
            q0 >> shift
        } else {
            assert!(shift >= 1);
            let t = n - q0;
            (q0 + (t >> 1)) >> (shift - 1)
        }
    }

    #[test]
    fn issue737_magic_signed_32_exact_across_divisors_and_edges() {
        let divisors = [
            3,
            5,
            6,
            7,
            9,
            10,
            12,
            15,
            100,
            1000,
            16129,
            32512,
            129032,
            0x7FFF_FFFF,
            -3,
            -5,
            -6,
            -7,
            -10,
            -16129,
            -32512,
            -129032,
            i32::MIN + 1,
        ];
        for &d in &divisors {
            let mut edges = vec![
                i32::MIN,
                i32::MIN + 1,
                -1_000_000,
                -100,
                -2,
                -1,
                0,
                1,
                2,
                100,
                1_000_000,
                i32::MAX - 1,
                i32::MAX,
            ];
            for k in -4..=4 {
                edges.push(d.wrapping_mul(k));
                edges.push(d.wrapping_mul(k).wrapping_sub(1));
                edges.push(d.wrapping_mul(k).wrapping_add(1));
            }
            for &n in &edges {
                assert_eq!(eval_signed(n, d), n / d, "signed mismatch for {n} / {d}");
            }
            // Pseudo-random sweep
            let mut x = 0x1234_5678u32;
            for _ in 0..2000 {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = x as i32;
                assert_eq!(eval_signed(n, d), n / d, "signed mismatch for {n} / {d}");
            }
        }
    }

    #[test]
    fn issue737_magic_unsigned_32_exact_across_divisors_and_edges() {
        let divisors = [
            3,
            5,
            6,
            7, // add_indicator == true
            9,
            10,
            12,
            14, // add_indicator == true
            15,
            100,
            1000,
            16129,
            32512,
            129032,
            0x7FFF_FFFF,
            0x8000_0001,
            u32::MAX - 1,
            u32::MAX,
        ];
        for &d in &divisors {
            let mut edges = vec![
                0,
                1,
                2,
                d - 1,
                d,
                d.saturating_add(1),
                0x7FFF_FFFF,
                0x8000_0000,
                u32::MAX - 1,
                u32::MAX,
            ];
            for k in 1u32..=6 {
                let p = d.saturating_mul(k);
                edges.push(p.saturating_sub(1));
                edges.push(p);
                edges.push(p.saturating_add(1));
            }
            for &n in &edges {
                assert_eq!(
                    eval_unsigned(n, d),
                    n / d,
                    "unsigned mismatch for {n} / {d}"
                );
            }
            let mut x = 0xDEAD_BEEFu32;
            for _ in 0..2000 {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                assert_eq!(
                    eval_unsigned(x, d),
                    x / d,
                    "unsigned mismatch for {x} / {d}"
                );
            }
        }
    }
}
