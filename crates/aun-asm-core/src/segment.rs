//! Contiguous fixed-origin segment emitter and alignment helpers for built-in assemblers.

/// Returns the number of padding bytes needed to align `pc` up to `align` (0 if already aligned or `align <= 1`).
pub const fn align_pad(pc: u32, align: u32) -> u32 {
    if align <= 1 {
        return 0;
    }
    let rem = pc % align;
    if rem == 0 { 0 } else { align - rem }
}

/// Accumulates fixed-address byte segments during pass 2 of a two-pass assembler.
#[derive(Debug, Clone)]
pub struct SegmentEmitter {
    pc: u32,
    cur_start: u32,
    cur_bytes: Vec<u8>,
    segments: Vec<(u32, Vec<u8>)>,
    max_end: u32,
}

impl SegmentEmitter {
    pub fn new(origin: u32) -> Self {
        Self {
            pc: origin,
            cur_start: origin,
            cur_bytes: Vec::new(),
            segments: Vec::new(),
            max_end: origin,
        }
    }

    pub const fn pc(&self) -> u32 {
        self.pc
    }

    pub const fn max_end(&self) -> u32 {
        self.max_end
    }

    fn flush(&mut self) {
        if !self.cur_bytes.is_empty() {
            self.segments
                .push((self.cur_start, std::mem::take(&mut self.cur_bytes)));
        }
    }

    /// Sets the current location counter to `addr`, starting a new segment when discontinuous.
    pub fn org(&mut self, addr: u32) {
        if addr != self.pc {
            self.flush();
            self.pc = addr;
            self.cur_start = addr;
        }
    }

    /// Aligns the current location counter up to `align`, emitting `pad_byte` bytes.
    pub fn align(&mut self, align: u32, pad_byte: u8) {
        let pad = align_pad(self.pc, align);
        if pad > 0 {
            self.reserve(pad as usize, pad_byte);
        }
    }

    pub fn push_u8(&mut self, b: u8) {
        self.cur_bytes.push(b);
        self.pc = self.pc.wrapping_add(1);
        self.max_end = self.max_end.max(self.pc);
    }

    pub fn push_u16_le(&mut self, v: u16) {
        self.push_bytes(&v.to_le_bytes());
    }

    pub fn push_u16_be(&mut self, v: u16) {
        self.push_bytes(&v.to_be_bytes());
    }

    pub fn push_u32_le(&mut self, v: u32) {
        self.push_bytes(&v.to_le_bytes());
    }

    pub fn push_u32_be(&mut self, v: u32) {
        self.push_bytes(&v.to_be_bytes());
    }

    pub fn push_bytes(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.cur_bytes.extend_from_slice(data);
        self.pc = self.pc.wrapping_add(data.len() as u32);
        self.max_end = self.max_end.max(self.pc);
    }

    pub fn reserve(&mut self, count: usize, fill: u8) {
        if count == 0 {
            return;
        }
        self.cur_bytes.resize(self.cur_bytes.len() + count, fill);
        self.pc = self.pc.wrapping_add(count as u32);
        self.max_end = self.max_end.max(self.pc);
    }

    /// Finishes emission and returns all non-empty `(start_addr, bytes)` segments.
    pub fn finish(mut self) -> Vec<(u32, Vec<u8>)> {
        self.flush();
        self.segments
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_disjoint_segments_and_alignment() {
        let mut em = SegmentEmitter::new(0x8000);
        em.push_u8(0xEA);
        em.align(4, 0x00);
        assert_eq!(em.pc(), 0x8004);
        em.push_u16_be(0x1234);
        em.org(0xFFFA);
        em.push_u16_le(0x8000);
        let segs = em.finish();
        assert_eq!(
            segs,
            vec![
                (0x8000, vec![0xEA, 0x00, 0x00, 0x00, 0x12, 0x34]),
                (0xFFFA, vec![0x00, 0x80]),
            ]
        );
    }
}
