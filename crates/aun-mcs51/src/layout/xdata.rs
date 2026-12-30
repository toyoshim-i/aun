//! Contiguous, byte-aligned backing storage for static frames.
use std::collections::BTreeSet;

pub(super) struct Gaps {
    // Key by available length then address, for deterministic O(log n) best fit.
    free: BTreeSet<(u32, u32)>,
    start: u16,
    end: u32,
    pub(super) high: u16,
}
impl Gaps {
    pub(super) fn new((start, last): (u16, u16), used: &mut [(u32, u32)], high: u16) -> Self {
        let end = u32::from(last) + 1;
        let mut free = BTreeSet::new();
        let mut cursor = u32::from(start);
        used.sort_unstable();
        for &(a, b) in used.iter() {
            let a = a.min(end);
            if cursor < a {
                free.insert((a - cursor, cursor));
            }
            cursor = cursor.max(b);
        }
        if cursor < end {
            free.insert((end - cursor, cursor));
        }
        Self {
            free,
            start,
            end,
            high,
        }
    }
    pub(super) fn alloc(&mut self, size: u16) -> Result<u16, String> {
        if size == 0 {
            return Ok(self.start);
        }
        let n = u32::from(size);
        let Some(&(len, base)) = self.free.range((n, 0)..).next() else {
            return Err(format!(
                "MCS-51 XData RAM overflow: need {size} contiguous bytes, largest gap {} bytes, limit 0x{:04X}",
                self.free.last().map_or(0, |p| p.0),
                self.end - 1
            ));
        };
        self.free.remove(&(len, base));
        if n < len {
            self.free.insert((len - n, base + n));
        }
        self.high = self.high.max((base + n).min(65535) as u16);
        Ok(base as u16)
    }
}

#[test]
fn gap_before_dma_and_exact_upper_boundary() {
    let mut g = Gaps::new((0, 0x17ff), &mut [(0x1600, 0x1700), (0, 0xc00)], 0x1700);
    assert_eq!(g.alloc(0xa00), Ok(0xc00));
    assert_eq!(g.alloc(256), Ok(0x1700));
    assert!(g.alloc(1).is_err());
    assert_eq!(g.high, 0x1800);
}
