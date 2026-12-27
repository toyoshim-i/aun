//! Shared `aun-link` packaging helper for fixed-address assembled segments.

use aun_link::{
    Arch, LinkConfig, LinkedImage, MemoryRegion, RelocObject, Section, Symbol, SymbolBinding,
    SymbolLocation, link_objects,
};

/// Extra fixed section (such as NES `ChrRom`) included alongside primary assembled segments.
#[derive(Debug, Clone)]
pub struct ExtraSection<'a> {
    pub name: &'a str,
    pub space: &'a str,
    pub fixed_addr: u32,
    pub data: Vec<u8>,
    pub region_limit: Option<u32>,
}

/// Inputs for linking fixed-address assembled segments through `aun-link`.
#[derive(Debug)]
pub struct FixedLinkSpec<'a> {
    pub obj_name: &'a str,
    pub arch: Arch,
    pub space_name: &'a str,
    pub region_start: u32,
    pub region_end: u32,
    pub segments: Vec<(u32, Vec<u8>)>,
    pub extra_sections: Vec<ExtraSection<'a>>,
    pub symbols: Vec<(String, u32)>,
    pub entry_symbol: Option<String>,
}

/// Wraps fixed-address assembled segments and symbols into a [`RelocObject`] and links via [`link_objects`].
pub fn link_fixed_segments(spec: FixedLinkSpec<'_>) -> Result<LinkedImage, String> {
    let mut obj = RelocObject::new(spec.obj_name, spec.arch);
    for (idx, (addr, data)) in spec.segments.into_iter().enumerate() {
        let mut sec = Section::progbits(format!(".text.{idx}"), data);
        sec.space = Some(spec.space_name.to_string());
        sec.fixed_addr = Some(addr);
        obj.sections.push(sec);
    }

    let mut regions = vec![MemoryRegion::new(
        spec.space_name,
        spec.region_start,
        spec.region_end,
    )];

    for extra in spec.extra_sections {
        if let Some(limit) = extra.region_limit {
            regions.push(MemoryRegion::new(extra.space, extra.fixed_addr, limit));
        }
        let mut sec = Section::progbits(extra.name, extra.data);
        sec.space = Some(extra.space.to_string());
        sec.fixed_addr = Some(extra.fixed_addr);
        obj.sections.push(sec);
    }

    for (name, addr) in spec.symbols {
        obj.symbols.push(Symbol {
            name,
            binding: SymbolBinding::Global,
            location: SymbolLocation::Absolute(addr),
            size: 0,
        });
    }

    let cfg = LinkConfig {
        arch: spec.arch,
        regions,
        default_region: spec.space_name.to_string(),
        entry_symbol: spec.entry_symbol,
    };
    link_objects(&[obj], &cfg)
}
