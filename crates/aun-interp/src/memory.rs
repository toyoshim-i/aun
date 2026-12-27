//! Multi-target paged/sparse memory model, target-endian value encoding, and
//! non-colliding function handle table for `aun-interp`.

use crate::Trap;
use aun_ir::{DataLayout, IntType, IrFnTarget, IrProgram, IrType, PanicCode, TargetArch};
use std::collections::HashMap;

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;

/// Target data layout and endianness parameters resolved from [`IrProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetMemConfig {
    pub arch: TargetArch,
    pub layout: DataLayout,
    pub big_endian: bool,
    pub max_addr: u64,
}

impl TargetMemConfig {
    pub fn from_program(program: &IrProgram) -> Self {
        let arch = program
            .target
            .as_ref()
            .and_then(|t| t.resolved_arch().ok())
            .unwrap_or(TargetArch::Z80);
        let layout = arch.data_layout();
        let max_addr = match layout.pointer_bytes {
            2 => 0xFFFF,
            4 => 0xFFFF_FFFF,
            _ => u64::MAX,
        };
        Self {
            arch,
            layout,
            big_endian: arch.is_big_endian(),
            max_addr,
        }
    }

    pub fn mask_ptr(self, v: u64) -> u64 {
        v & self.max_addr
    }

    /// Converts an interpreter value into a target address, trapping with [`PanicCode::Bounds`]
    /// if the value falls outside the target's unsigned address range (`0..=max_addr`).
    pub fn addr_from_val(self, val: Val, site_id: u16) -> Result<u64, Trap> {
        let raw = val.as_i64();
        if self.layout.pointer_bytes >= 8 {
            return Ok(raw as u64);
        }
        if raw < 0 || (raw as u64) > self.max_addr {
            return Err(Trap {
                code: PanicCode::Bounds,
                site_id,
                message: format!(
                    "memory address {raw} (0x{:X}) outside target `{}` address space 0..=0x{:X}",
                    raw as u64,
                    self.arch.canonical_name(),
                    self.max_addr
                ),
            });
        }
        Ok(raw as u64)
    }
}

/// Runtime SSA value in `aun-interp`, keeping slice `(ptr, len)` pairs width-independent
/// across 16-bit, 32-bit, and 64-bit targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Val {
    Int(i64),
    Slice { ptr: u64, len: u64 },
}

impl Default for Val {
    fn default() -> Self {
        Self::Int(0)
    }
}

impl Val {
    pub fn as_i64(self) -> i64 {
        match self {
            Self::Int(v) => v,
            Self::Slice { ptr, .. } => ptr as i64,
        }
    }

    pub fn as_slice(self) -> (u64, u64) {
        match self {
            Self::Slice { ptr, len } => (ptr, len),
            Self::Int(v) => (v as u64, 0),
        }
    }
}

/// Paged sparse memory supporting 16-bit, 32-bit, and 64-bit target address spaces without
/// eagerly allocating unused address gaps (e.g. ARM `0x2000_0000` SRAM / `0x4000_0000` MMIO).
#[derive(Debug)]
pub struct SparseMemory {
    cfg: TargetMemConfig,
    pages: HashMap<u64, Box<[u8; PAGE_SIZE]>>,
}

impl SparseMemory {
    pub fn new(cfg: TargetMemConfig) -> Self {
        Self {
            cfg,
            pages: HashMap::new(),
        }
    }

    pub fn config(&self) -> TargetMemConfig {
        self.cfg
    }

    #[cfg(test)]
    pub fn allocated_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn check_range(&self, addr: u64, len: usize, site_id: u16) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let last = addr
            .checked_add((len as u64) - 1)
            .filter(|&end| end <= self.cfg.max_addr);
        if last.is_none() {
            return Err(Trap {
                code: PanicCode::Bounds,
                site_id,
                message: format!(
                    "memory access 0x{addr:X}..+0x{len:X} out of bounds for `{}` (max 0x{:X})",
                    self.cfg.arch.canonical_name(),
                    self.cfg.max_addr
                ),
            });
        }
        Ok(())
    }

    pub fn read_byte(&self, addr: u64, site_id: u16) -> Result<u8, Trap> {
        if addr > self.cfg.max_addr {
            return Err(Trap {
                code: PanicCode::Bounds,
                site_id,
                message: format!(
                    "memory read at 0x{addr:X} out of bounds for `{}` (max 0x{:X})",
                    self.cfg.arch.canonical_name(),
                    self.cfg.max_addr
                ),
            });
        }
        let page_idx = addr >> PAGE_SHIFT;
        let off = (addr & PAGE_MASK) as usize;
        Ok(self.pages.get(&page_idx).map_or(0, |p| p[off]))
    }

    pub fn write_byte(&mut self, addr: u64, val: u8, site_id: u16) -> Result<(), Trap> {
        if addr > self.cfg.max_addr {
            return Err(Trap {
                code: PanicCode::Bounds,
                site_id,
                message: format!(
                    "memory write at 0x{addr:X} out of bounds for `{}` (max 0x{:X})",
                    self.cfg.arch.canonical_name(),
                    self.cfg.max_addr
                ),
            });
        }
        let page_idx = addr >> PAGE_SHIFT;
        let off = (addr & PAGE_MASK) as usize;
        if val == 0 && !self.pages.contains_key(&page_idx) {
            return Ok(());
        }
        let page = self
            .pages
            .entry(page_idx)
            .or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
        page[off] = val;
        Ok(())
    }

    pub fn read_bytes(&self, addr: u64, len: usize, site_id: u16) -> Result<Vec<u8>, Trap> {
        self.check_range(addr, len, site_id)?;
        let mut out = vec![0u8; len];
        let mut cur = addr;
        let mut done = 0usize;
        while done < len {
            let page_idx = cur >> PAGE_SHIFT;
            let off = (cur & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE - off).min(len - done);
            if let Some(page) = self.pages.get(&page_idx) {
                out[done..done + chunk].copy_from_slice(&page[off..off + chunk]);
            }
            done += chunk;
            cur = cur.wrapping_add(chunk as u64);
        }
        Ok(out)
    }

    pub fn write_bytes(&mut self, addr: u64, data: &[u8], site_id: u16) -> Result<(), Trap> {
        self.check_range(addr, data.len(), site_id)?;
        let mut cur = addr;
        let mut done = 0usize;
        while done < data.len() {
            let page_idx = cur >> PAGE_SHIFT;
            let off = (cur & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE - off).min(data.len() - done);
            let slice = &data[done..done + chunk];
            if self.pages.contains_key(&page_idx) || slice.iter().any(|&b| b != 0) {
                let page = self
                    .pages
                    .entry(page_idx)
                    .or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
                page[off..off + chunk].copy_from_slice(slice);
            }
            done += chunk;
            cur = cur.wrapping_add(chunk as u64);
        }
        Ok(())
    }

    pub fn fill_zero(&mut self, addr: u64, len: usize, site_id: u16) -> Result<(), Trap> {
        self.check_range(addr, len, site_id)?;
        let mut cur = addr;
        let mut done = 0usize;
        while done < len {
            let page_idx = cur >> PAGE_SHIFT;
            let off = (cur & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE - off).min(len - done);
            if let Some(page) = self.pages.get_mut(&page_idx) {
                page[off..off + chunk].fill(0);
            }
            done += chunk;
            cur = cur.wrapping_add(chunk as u64);
        }
        Ok(())
    }

    pub fn fill_byte(&mut self, addr: u64, byte: u8, len: usize, site_id: u16) -> Result<(), Trap> {
        if byte == 0 {
            return self.fill_zero(addr, len, site_id);
        }
        self.check_range(addr, len, site_id)?;
        let mut cur = addr;
        let mut done = 0usize;
        while done < len {
            let page_idx = cur >> PAGE_SHIFT;
            let off = (cur & PAGE_MASK) as usize;
            let chunk = (PAGE_SIZE - off).min(len - done);
            let page = self
                .pages
                .entry(page_idx)
                .or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
            page[off..off + chunk].fill(byte);
            done += chunk;
            cur = cur.wrapping_add(chunk as u64);
        }
        Ok(())
    }

    /// Ascending byte-by-byte copy matching Z80 `ldir` semantics (including overlapping fills).
    pub fn copy_ascending(
        &mut self,
        dst: u64,
        src: u64,
        len: usize,
        site_id: u16,
    ) -> Result<(), Trap> {
        self.check_range(dst, len, site_id)?;
        self.check_range(src, len, site_id)?;
        // Non-overlapping fast path copies whole page chunks directly.
        let src_end = src.saturating_add(len as u64);
        let dst_end = dst.saturating_add(len as u64);
        if dst_end <= src || src_end <= dst {
            let buf = self.read_bytes(src, len, site_id)?;
            return self.write_bytes(dst, &buf, site_id);
        }
        for i in 0..len {
            let b = self.read_byte(src + i as u64, site_id)?;
            self.write_byte(dst + i as u64, b, site_id)?;
        }
        Ok(())
    }

    fn read_uint_width(&self, addr: u64, width: u16, site_id: u16) -> Result<u64, Trap> {
        let bytes = self.read_bytes(addr, width as usize, site_id)?;
        Ok(match width {
            1 => bytes[0] as u64,
            2 => {
                let arr = [bytes[0], bytes[1]];
                if self.cfg.big_endian {
                    u16::from_be_bytes(arr) as u64
                } else {
                    u16::from_le_bytes(arr) as u64
                }
            }
            4 => {
                let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
                if self.cfg.big_endian {
                    u32::from_be_bytes(arr) as u64
                } else {
                    u32::from_le_bytes(arr) as u64
                }
            }
            8 => {
                let arr = [
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ];
                if self.cfg.big_endian {
                    u64::from_be_bytes(arr)
                } else {
                    u64::from_le_bytes(arr)
                }
            }
            _ => 0,
        })
    }

    fn write_uint_width(
        &mut self,
        addr: u64,
        width: u16,
        val: u64,
        site_id: u16,
    ) -> Result<(), Trap> {
        match width {
            1 => self.write_byte(addr, (val & 0xFF) as u8, site_id),
            2 => {
                let b = if self.cfg.big_endian {
                    (val as u16).to_be_bytes()
                } else {
                    (val as u16).to_le_bytes()
                };
                self.write_bytes(addr, &b, site_id)
            }
            4 => {
                let b = if self.cfg.big_endian {
                    (val as u32).to_be_bytes()
                } else {
                    (val as u32).to_le_bytes()
                };
                self.write_bytes(addr, &b, site_id)
            }
            8 => {
                let b = if self.cfg.big_endian {
                    val.to_be_bytes()
                } else {
                    val.to_le_bytes()
                };
                self.write_bytes(addr, &b, site_id)
            }
            _ => Ok(()),
        }
    }

    pub fn read_val(&self, addr: u64, ty: &IrType, site_id: u16) -> Result<Val, Trap> {
        let ptr_w = self.cfg.layout.pointer_bytes;
        match ty {
            IrType::Bool | IrType::Int(IntType::U8) | IrType::Handle(_) => {
                Ok(Val::Int(self.read_byte(addr, site_id)? as i64))
            }
            IrType::Int(IntType::I8) => Ok(Val::Int((self.read_byte(addr, site_id)? as i8) as i64)),
            IrType::Int(IntType::U16) => {
                Ok(Val::Int(self.read_uint_width(addr, 2, site_id)? as i64))
            }
            IrType::Int(IntType::I16) => Ok(Val::Int(
                (self.read_uint_width(addr, 2, site_id)? as i16) as i64,
            )),
            IrType::Int(IntType::U32) => {
                Ok(Val::Int(self.read_uint_width(addr, 4, site_id)? as i64))
            }
            IrType::Int(IntType::I32) => Ok(Val::Int(
                (self.read_uint_width(addr, 4, site_id)? as i32) as i64,
            )),
            IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => {
                Ok(Val::Int(self.read_uint_width(addr, ptr_w, site_id)? as i64))
            }
            IrType::Slice { .. } | IrType::ConstSlice(_) => {
                let ptr = self.read_uint_width(addr, ptr_w, site_id)?;
                let len_addr = addr.checked_add(ptr_w as u64).ok_or_else(|| Trap {
                    code: PanicCode::Bounds,
                    site_id,
                    message: format!("slice length address overflow at 0x{addr:X}"),
                })?;
                let len = self.read_uint_width(len_addr, ptr_w, site_id)?;
                Ok(Val::Slice { ptr, len })
            }
            IrType::Fixed { base, .. } => self.read_val(addr, &IrType::Int(*base), site_id),
            IrType::Enum { repr, .. } => self.read_val(addr, &IrType::Int(*repr), site_id),
            _ => Ok(Val::Int(0)),
        }
    }

    pub fn write_val(
        &mut self,
        addr: u64,
        ty: &IrType,
        val: Val,
        site_id: u16,
    ) -> Result<(), Trap> {
        let ptr_w = self.cfg.layout.pointer_bytes;
        match ty {
            IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) | IrType::Handle(_) => {
                self.write_uint_width(addr, 1, val.as_i64() as u64, site_id)
            }
            IrType::Int(IntType::U16 | IntType::I16) => {
                self.write_uint_width(addr, 2, val.as_i64() as u64, site_id)
            }
            IrType::Int(IntType::U32 | IntType::I32) => {
                self.write_uint_width(addr, 4, val.as_i64() as u64, site_id)
            }
            IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => {
                self.write_uint_width(addr, ptr_w, val.as_i64() as u64, site_id)
            }
            IrType::Slice { .. } | IrType::ConstSlice(_) => {
                let (ptr, len) = val.as_slice();
                self.write_uint_width(addr, ptr_w, ptr, site_id)?;
                let len_addr = addr.checked_add(ptr_w as u64).ok_or_else(|| Trap {
                    code: PanicCode::Bounds,
                    site_id,
                    message: format!("slice length address overflow at 0x{addr:X}"),
                })?;
                self.write_uint_width(len_addr, ptr_w, len, site_id)
            }
            IrType::Fixed { base, .. } => self.write_val(addr, &IrType::Int(*base), val, site_id),
            IrType::Enum { repr, .. } => self.write_val(addr, &IrType::Int(*repr), val, site_id),
            _ => Ok(()),
        }
    }
}

/// Allocates the next contiguous low-RAM span `[cand, cand + size)` disjoint from `fixed_ranges`.
pub fn alloc_low(
    cursor: &mut u64,
    fixed_ranges: &[(u64, u64)],
    size: u64,
    align: u64,
    max_addr: u64,
) -> Option<u64> {
    let align = align.max(1);
    let sz = size.max(1);
    let mut cand = (*cursor).checked_next_multiple_of(align)?;
    loop {
        let end_incl = cand.checked_add(sz - 1)?;
        if end_incl > max_addr {
            return None;
        }
        let end_excl = cand.saturating_add(sz);
        if let Some(&(_, fend)) = fixed_ranges
            .iter()
            .find(|&&(fs, fe)| cand < fe && end_excl > fs)
        {
            cand = fend.checked_next_multiple_of(align)?;
        } else {
            *cursor = end_excl;
            return Some(cand);
        }
    }
}

/// Reserves a high-address span disjoint from `fixed_ranges` (for non-colliding function handles).
fn alloc_high(top_excl: u64, fixed_ranges: &[(u64, u64)], size: u64, align: u64) -> Option<u64> {
    let align = align.max(1);
    let sz = size.max(1);
    if top_excl < sz {
        return None;
    }
    let mut cand = (top_excl - sz) & !(align - 1);
    loop {
        if cand < 0x0010 {
            return None;
        }
        let end_excl = cand + sz;
        if let Some(&(fs, _)) = fixed_ranges
            .iter()
            .find(|&&(fs, fe)| cand < fe && end_excl > fs)
        {
            if fs < sz {
                return None;
            }
            cand = (fs - sz) & !(align - 1);
        } else {
            return Some(cand);
        }
    }
}

/// Synthetic non-colliding function pointer table mapping [`IrFnTarget`] <-> pointer handle.
///
/// The table's reserved address range is inserted into `fixed_ranges` before globals and stack
/// frames are placed, guaranteeing `AddrFn` pointers never collide with RAM globals or locals.
#[derive(Debug, Default)]
pub struct FnTable {
    fn_addrs: HashMap<u32, u64>,
    extern_addrs: Vec<u64>,
    addr_to_target: HashMap<u64, IrFnTarget>,
}

impl FnTable {
    pub fn build(
        program: &IrProgram,
        cfg: TargetMemConfig,
        fixed_ranges: &mut Vec<(u64, u64)>,
    ) -> Result<Self, Trap> {
        let total_entries = (program.functions.len() + program.externs.len()) as u64;
        if total_entries == 0 {
            return Ok(Self::default());
        }
        let stride: u64 = match cfg.layout.pointer_bytes {
            2 => 2,
            4 => 4,
            _ => 8,
        };
        let table_bytes = total_entries.checked_mul(stride).ok_or_else(|| Trap {
            code: PanicCode::Bounds,
            site_id: 0,
            message: "function pointer table size overflow".into(),
        })?;
        // Pick a high synthetic region well away from low RAM and common MMIO/PPB ranges.
        let top_excl: u64 = match cfg.layout.pointer_bytes {
            2 => 0x1_0000,
            4 => 0xFF00_0000,
            _ => 0x7FFF_0000_0000_0000,
        };
        let base = alloc_high(top_excl, fixed_ranges, table_bytes, stride).ok_or_else(|| Trap {
            code: PanicCode::Bounds,
            site_id: 0,
            message: format!(
                "interpreter address space exhausted reserving {table_bytes}-byte function table"
            ),
        })?;
        fixed_ranges.push((base, base + table_bytes));

        let mut fn_addrs = HashMap::with_capacity(program.functions.len());
        let mut extern_addrs = Vec::with_capacity(program.externs.len());
        let mut addr_to_target = HashMap::with_capacity(total_entries as usize);
        let mut next = base;
        for f in &program.functions {
            fn_addrs.insert(f.id, next);
            addr_to_target.insert(next, IrFnTarget::Fn(f.id));
            next += stride;
        }
        for eid in 0..program.externs.len() {
            extern_addrs.push(next);
            addr_to_target.insert(next, IrFnTarget::Extern(eid as u32));
            next += stride;
        }
        Ok(Self {
            fn_addrs,
            extern_addrs,
            addr_to_target,
        })
    }

    pub fn addr_of(&self, target: IrFnTarget) -> Option<u64> {
        match target {
            IrFnTarget::Fn(fid) => self.fn_addrs.get(&fid).copied(),
            IrFnTarget::Extern(eid) => self.extern_addrs.get(eid as usize).copied(),
        }
    }

    pub fn resolve(&self, addr: u64) -> Option<IrFnTarget> {
        self.addr_to_target.get(&addr).copied()
    }
}
