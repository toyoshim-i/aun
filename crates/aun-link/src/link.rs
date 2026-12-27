//! Common ISA-agnostic linker core: section placement, alignment gap packing,
//! symbol resolution, relocation patching, and region budget checking.

use crate::obj::{
    Arch, LinkedImage, PlacedSection, RelocKind, RelocObject, SectionKind, SymbolBinding,
    SymbolLocation,
};
use std::collections::{BTreeMap, HashMap};

/// A target memory region (space, bank, or overlay window).
#[derive(Debug, Clone)]
pub struct MemoryRegion {
    pub name: String,
    pub start: u32,
    pub end: u32,
    /// Optional separate LMA base (e.g. ROM bank offset for NES mappers).
    pub lma_base: Option<u32>,
}

impl MemoryRegion {
    pub fn new(name: impl Into<String>, start: u32, end: u32) -> Self {
        Self {
            name: name.into(),
            start,
            end,
            lma_base: None,
        }
    }
}

/// Configuration for [`link_objects`].
#[derive(Debug, Clone)]
pub struct LinkConfig {
    pub arch: Arch,
    pub regions: Vec<MemoryRegion>,
    pub default_region: String,
    pub entry_symbol: Option<String>,
}

#[derive(Debug, Clone)]
struct RegionCursor {
    region: MemoryRegion,
    /// Sorted, non-overlapping occupied intervals `[start, end_exclusive)`.
    occupied: Vec<(u32, u32)>,
}

impl RegionCursor {
    fn new(region: MemoryRegion) -> Self {
        Self {
            region,
            occupied: Vec::new(),
        }
    }

    fn reserve_fixed(&mut self, addr: u32, len: u32, sec_name: &str) -> Result<(), String> {
        let end_excl = addr.saturating_add(len);
        let region_end_excl = self.region.end.saturating_add(1);
        if addr < self.region.start || end_excl > region_end_excl {
            return Err(format!(
                "fixed section `{sec_name}` at 0x{addr:04X}..0x{:04X} exceeds region `{}` (0x{:04X}..0x{:04X})",
                end_excl.saturating_sub(1),
                self.region.name,
                self.region.start,
                self.region.end
            ));
        }
        if len == 0 {
            return Ok(());
        }
        for &(s, e) in &self.occupied {
            if addr < e && end_excl > s {
                return Err(format!(
                    "fixed section `{sec_name}` at 0x{addr:04X}..0x{:04X} overlaps existing placement 0x{s:04X}..0x{:04X} in region `{}`",
                    end_excl - 1,
                    e - 1,
                    self.region.name
                ));
            }
        }
        self.occupied.push((addr, end_excl));
        self.occupied.sort_by_key(|&(s, _)| s);
        Ok(())
    }

    /// Allocates the lowest free gap in `[region.start, region.end]` satisfying `align`
    /// (first-fit gap backfilling).
    fn alloc_aligned(&mut self, len: u32, align: u32, sec_name: &str) -> Result<u32, String> {
        let align = align.max(1);
        let region_end_excl = self.region.end.saturating_add(1);
        let mut cur = self.region.start;

        for &(occ_s, occ_e) in &self.occupied {
            let aligned = align_up(cur, align);
            if aligned.saturating_add(len) <= occ_s {
                if len > 0 {
                    self.occupied.push((aligned, aligned + len));
                    self.occupied.sort_by_key(|&(s, _)| s);
                }
                return Ok(aligned);
            }
            if occ_e > cur {
                cur = occ_e;
            }
        }

        let aligned = align_up(cur, align);
        let end_excl = aligned.saturating_add(len);
        if end_excl > region_end_excl {
            let overflow = end_excl - region_end_excl;
            return Err(format!(
                "section `{sec_name}` ({len} bytes, align {align}) overflows region `{}` (0x{:04X}..0x{:04X}) by {overflow} byte(s)",
                self.region.name, self.region.start, self.region.end
            ));
        }
        if len > 0 {
            self.occupied.push((aligned, end_excl));
            self.occupied.sort_by_key(|&(s, _)| s);
        }
        Ok(aligned)
    }
}

fn align_up(addr: u32, align: u32) -> u32 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 { addr } else { addr + (align - rem) }
}

/// Links one or more [`RelocObject`]s according to `cfg`, returning a [`LinkedImage`].
pub fn link_objects(objects: &[RelocObject], cfg: &LinkConfig) -> Result<LinkedImage, String> {
    for obj in objects {
        if obj.arch != cfg.arch {
            return Err(format!(
                "object `{}` has architecture {:?}, expected {:?}",
                obj.name, obj.arch, cfg.arch
            ));
        }
    }

    let mut cursors: HashMap<String, RegionCursor> = HashMap::new();
    for r in &cfg.regions {
        cursors.insert(r.name.clone(), RegionCursor::new(r.clone()));
    }

    // Flatten sections with `(obj_idx, sec_idx)` identity.
    #[derive(Clone, Copy)]
    struct SecRef {
        obj_idx: usize,
        sec_idx: usize,
    }
    let mut fixed_secs = Vec::new();
    let mut aligned_secs = Vec::new();
    let mut reloc_secs = Vec::new();
    let mut note_secs = Vec::new();

    for (obj_idx, obj) in objects.iter().enumerate() {
        for (sec_idx, sec) in obj.sections.iter().enumerate() {
            let r = SecRef { obj_idx, sec_idx };
            if sec.kind == SectionKind::Note {
                note_secs.push(r);
            } else if sec.fixed_addr.is_some() {
                fixed_secs.push(r);
            } else if sec.align > 1 {
                aligned_secs.push(r);
            } else {
                reloc_secs.push(r);
            }
        }
    }

    // Higher alignment placed first so smaller unaligned sections can backfill gaps.
    aligned_secs.sort_by(|a, b| {
        let sa = &objects[a.obj_idx].sections[a.sec_idx];
        let sb = &objects[b.obj_idx].sections[b.sec_idx];
        sb.align.cmp(&sa.align)
    });

    let mut placed_vma: HashMap<(usize, usize), (u32, u32)> = HashMap::new();

    // 1. Place fixed-address sections.
    for r in &fixed_secs {
        let sec = &objects[r.obj_idx].sections[r.sec_idx];
        let addr = sec.fixed_addr.unwrap();
        let region_name = sec
            .bank
            .as_deref()
            .or(sec.space.as_deref())
            .unwrap_or(&cfg.default_region);
        let lma = if let Some(cur) = cursors.get_mut(region_name) {
            cur.reserve_fixed(addr, sec.byte_len(), &sec.name)?;
            cur.region
                .lma_base
                .map(|b| b + (addr - cur.region.start))
                .unwrap_or(addr)
        } else {
            addr
        };
        placed_vma.insert((r.obj_idx, r.sec_idx), (addr, lma));
    }

    // 2. Place aligned relocatable sections, then unaligned relocatable sections (gap backfill).
    for r in aligned_secs.iter().chain(reloc_secs.iter()) {
        let sec = &objects[r.obj_idx].sections[r.sec_idx];
        let region_name = sec
            .bank
            .as_deref()
            .or(sec.space.as_deref())
            .unwrap_or(&cfg.default_region);
        let cur = cursors.get_mut(region_name).ok_or_else(|| {
            format!(
                "section `{}` targets unknown memory region `{region_name}`",
                sec.name
            )
        })?;
        let vma = cur.alloc_aligned(sec.byte_len(), sec.align, &sec.name)?;
        let lma = cur
            .region
            .lma_base
            .map(|b| b + (vma - cur.region.start))
            .unwrap_or(vma);
        placed_vma.insert((r.obj_idx, r.sec_idx), (vma, lma));
    }

    // 3. Resolve symbols (global table + per-object local tables).
    let mut global_syms: BTreeMap<String, (u32, SymbolBinding)> = BTreeMap::new();
    let mut local_syms: Vec<HashMap<String, u32>> = vec![HashMap::new(); objects.len()];

    for (obj_idx, obj) in objects.iter().enumerate() {
        for sym in &obj.symbols {
            let addr = match sym.location {
                SymbolLocation::Undefined => continue,
                SymbolLocation::Absolute(a) => a,
                SymbolLocation::Section {
                    section_idx,
                    offset,
                } => {
                    let (vma, _) = placed_vma
                        .get(&(obj_idx, section_idx))
                        .copied()
                        .ok_or_else(|| {
                            format!(
                                "symbol `{}` in `{}` references unplaced section {section_idx}",
                                sym.name, obj.name
                            )
                        })?;
                    vma + offset
                }
            };
            match sym.binding {
                SymbolBinding::Local => {
                    local_syms[obj_idx].insert(sym.name.clone(), addr);
                }
                SymbolBinding::Global => {
                    if let Some((_, existing_bind)) = global_syms.get(&sym.name)
                        && *existing_bind == SymbolBinding::Global
                    {
                        return Err(format!("duplicate global symbol `{}`", sym.name));
                    }
                    global_syms.insert(sym.name.clone(), (addr, SymbolBinding::Global));
                }
                SymbolBinding::Weak => {
                    global_syms
                        .entry(sym.name.clone())
                        .or_insert((addr, SymbolBinding::Weak));
                }
            }
        }
    }

    // 4. Build placed sections and apply relocations.
    let mut placed_sections = Vec::new();
    for (obj_idx, obj) in objects.iter().enumerate() {
        for (sec_idx, sec) in obj.sections.iter().enumerate() {
            if sec.kind == SectionKind::Note {
                placed_sections.push(PlacedSection {
                    name: sec.name.clone(),
                    kind: SectionKind::Note,
                    space: sec.space.clone(),
                    bank: sec.bank.clone(),
                    overlay: sec.overlay.clone(),
                    vma: 0,
                    lma: 0,
                    align: sec.align.max(1),
                    data: sec.data.clone(),
                    nobits_size: 0,
                });
                continue;
            }
            let (vma, lma) = placed_vma[&(obj_idx, sec_idx)];
            let mut data = sec.data.clone();
            for rel in &sec.relocs {
                let sym_addr = local_syms[obj_idx]
                    .get(&rel.symbol)
                    .copied()
                    .or_else(|| global_syms.get(&rel.symbol).map(|&(a, _)| a))
                    .ok_or_else(|| {
                        format!(
                            "undefined symbol `{}` referenced from `{}` section `{}`",
                            rel.symbol, obj.name, sec.name
                        )
                    })?;
                let target = (sym_addr as i64) + (rel.addend as i64);
                let off = rel.offset as usize;
                let place_addr = (vma as i64) + (rel.offset as i64);
                match rel.kind {
                    RelocKind::Abs16 => {
                        if off + 2 > data.len() {
                            return Err(format!(
                                "Abs16 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        let val = (target & 0xFFFF) as u16;
                        let bytes = if cfg.arch.is_big_endian() {
                            val.to_be_bytes()
                        } else {
                            val.to_le_bytes()
                        };
                        data[off] = bytes[0];
                        data[off + 1] = bytes[1];
                    }
                    RelocKind::Abs8 => {
                        if off + 1 > data.len() {
                            return Err(format!(
                                "Abs8 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        if !(0..=0xFF).contains(&target) {
                            return Err(format!(
                                "Abs8 relocation for `{}` = 0x{target:X} does not fit in 0x00..=0xFF",
                                rel.symbol
                            ));
                        }
                        data[off] = target as u8;
                    }
                    RelocKind::Lo8 => {
                        if off + 1 > data.len() {
                            return Err(format!(
                                "Lo8 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        data[off] = (target & 0xFF) as u8;
                    }
                    RelocKind::Hi8 => {
                        if off + 1 > data.len() {
                            return Err(format!(
                                "Hi8 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        data[off] = ((target >> 8) & 0xFF) as u8;
                    }
                    RelocKind::Rel8 => {
                        if off + 1 > data.len() {
                            return Err(format!(
                                "Rel8 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        let disp = target - (place_addr + 1);
                        if !(-128..=127).contains(&disp) {
                            return Err(format!(
                                "Rel8 branch to `{}` out of range (disp = {disp}) in `{}`",
                                rel.symbol, sec.name
                            ));
                        }
                        data[off] = (disp as i8) as u8;
                    }
                    RelocKind::Ajmp11 => {
                        if off + 2 > data.len() {
                            return Err(format!(
                                "Ajmp11 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        let next_pc = place_addr + 2;
                        if (target & !0x7FF) != (next_pc & !0x7FF) {
                            return Err(format!(
                                "Ajmp11 target `{}` (0x{target:04X}) crosses 2KB page boundary from 0x{next_pc:04X}",
                                rel.symbol
                            ));
                        }
                        let hi3 = (((target >> 8) & 0x07) as u8) << 5;
                        data[off] = (data[off] & 0x1F) | hi3;
                        data[off + 1] = (target & 0xFF) as u8;
                    }
                    RelocKind::Abs32 => {
                        if off + 4 > data.len() {
                            return Err(format!(
                                "Abs32 relocation at 0x{off:x} out of bounds in `{}`",
                                sec.name
                            ));
                        }
                        let val = (target as u64 & 0xFFFF_FFFF) as u32;
                        let bytes = if cfg.arch.is_big_endian() {
                            val.to_be_bytes()
                        } else {
                            val.to_le_bytes()
                        };
                        data[off..off + 4].copy_from_slice(&bytes);
                    }
                }
            }
            placed_sections.push(PlacedSection {
                name: sec.name.clone(),
                kind: sec.kind,
                space: sec.space.clone(),
                bank: sec.bank.clone(),
                overlay: sec.overlay.clone(),
                vma,
                lma,
                align: sec.align.max(1),
                data,
                nobits_size: sec.nobits_size,
            });
        }
    }

    let symbols: BTreeMap<String, u32> =
        global_syms.into_iter().map(|(k, (a, _))| (k, a)).collect();
    let entry = cfg
        .entry_symbol
        .as_deref()
        .and_then(|name| symbols.get(name).copied());

    // Keep deterministic order by LMA/VMA for ProgBits sections.
    placed_sections.sort_by_key(|s| (s.kind != SectionKind::ProgBits, s.lma, s.vma));

    Ok(LinkedImage {
        arch: cfg.arch,
        entry,
        sections: placed_sections,
        symbols,
    })
}
