//! Shared relocatable object model, ELF32 interchange, common linker, and target image converters.

pub mod elf;
pub mod format;
pub mod link;
pub mod obj;

pub use elf::{read_exec_elf, read_reloc_elf, write_exec_elf, write_reloc_elf};
pub use format::{
    MdHeaderConfig, NesHeaderConfig, NesMirroring, PceHeaderConfig, SfcHeaderConfig,
    SpcHeaderConfig, Uf2Config, to_dos_com, to_flat_bin, to_intel_hex, to_md_rom, to_nes_rom,
    to_pce_rom, to_sfc_rom, to_spc_file, to_sym_file, to_uf2,
};
pub use link::{LinkConfig, MemoryRegion, link_objects};
pub use obj::{
    Arch, LinkedImage, PlacedSection, Reloc, RelocKind, RelocObject, Section, SectionKind, Symbol,
    SymbolBinding, SymbolLocation,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elf32_reloc_roundtrip_preserves_sections_symbols_relocs_and_meta() {
        let mut obj = RelocObject::new("test.o", Arch::Mos6502);
        let mut text = Section::progbits(".text", vec![0xAD, 0x00, 0x00, 0x60]);
        text.space = Some("PrgRom".into());
        text.align = 2;
        text.relocs.push(Reloc {
            offset: 1,
            symbol: "zp_var".into(),
            addend: 0,
            kind: RelocKind::Abs16,
        });
        obj.sections.push(text);

        let mut vecs = Section::progbits(".vectors", vec![0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        vecs.space = Some("PrgRom".into());
        vecs.fixed_addr = Some(0xFFFA);
        obj.sections.push(vecs);

        obj.symbols.push(Symbol {
            name: "main".into(),
            binding: SymbolBinding::Global,
            location: SymbolLocation::Section {
                section_idx: 0,
                offset: 0,
            },
            size: 4,
        });
        obj.symbols.push(Symbol {
            name: "zp_var".into(),
            binding: SymbolBinding::Global,
            location: SymbolLocation::Absolute(0x0010),
            size: 1,
        });

        let elf_bytes = write_reloc_elf(&obj);
        let decoded = read_reloc_elf("test.o", &elf_bytes).expect("ELF32 reloc decode");
        assert_eq!(decoded.arch, Arch::Mos6502);
        assert_eq!(decoded.sections, obj.sections);
        assert_eq!(decoded.symbols, obj.symbols);
    }

    #[test]
    fn link_gap_backfill_relocations_and_nes_rom_packaging() {
        let mut obj = RelocObject::new("nes_app.o", Arch::Mos6502);

        // Unaligned 3-byte code section (should backfill before 256B-aligned table).
        let mut code = Section::progbits(".text", vec![0x4C, 0x00, 0x00]); // JMP main_loop
        code.space = Some("PrgRom".into());
        code.relocs.push(Reloc {
            offset: 1,
            symbol: "lut".into(),
            addend: 0,
            kind: RelocKind::Abs16,
        });
        obj.sections.push(code);

        // 256-byte aligned lookup table.
        let mut lut = Section::progbits(".rodata.lut", vec![0x11, 0x22, 0x33, 0x44]);
        lut.space = Some("PrgRom".into());
        lut.align = 256;
        obj.sections.push(lut);

        // Fixed hardware vector table at $FFFA.
        let mut vecs = Section::progbits(".vectors", vec![0; 6]);
        vecs.space = Some("PrgRom".into());
        vecs.fixed_addr = Some(0xFFFA);
        vecs.relocs.push(Reloc {
            offset: 2,
            symbol: "reset".into(),
            addend: 0,
            kind: RelocKind::Abs16,
        });
        obj.sections.push(vecs);

        // 8KB CHR-ROM asset.
        let mut chr = Section::progbits(".chr", vec![0xAA; 8192]);
        chr.space = Some("ChrRom".into());
        chr.fixed_addr = Some(0x0000);
        obj.sections.push(chr);

        obj.symbols.push(Symbol {
            name: "reset".into(),
            binding: SymbolBinding::Global,
            location: SymbolLocation::Section {
                section_idx: 0,
                offset: 0,
            },
            size: 3,
        });
        obj.symbols.push(Symbol {
            name: "lut".into(),
            binding: SymbolBinding::Global,
            location: SymbolLocation::Section {
                section_idx: 1,
                offset: 0,
            },
            size: 4,
        });

        let cfg = LinkConfig {
            arch: Arch::Mos6502,
            regions: vec![
                MemoryRegion::new("PrgRom", 0x8000, 0xFFFF),
                MemoryRegion::new("ChrRom", 0x0000, 0x1FFF),
            ],
            default_region: "PrgRom".into(),
            entry_symbol: Some("reset".into()),
        };
        let linked = link_objects(&[obj], &cfg).expect("link succeeds");
        assert_eq!(linked.symbols["lut"], 0x8000);
        assert_eq!(linked.symbols["reset"], 0x8004);

        // Exec ELF round-trip.
        let exec_elf = write_exec_elf(&linked);
        let decoded = read_exec_elf(&exec_elf).expect("ELF32 exec decode");
        assert_eq!(decoded.arch, Arch::Mos6502);
        assert_eq!(decoded.entry, Some(0x8004));
        assert_eq!(decoded.symbols, linked.symbols);

        // NES ROM output.
        let nes = to_nes_rom(&decoded, &NesHeaderConfig::nrom_32k(1)).expect("NES ROM");
        assert_eq!(nes.len(), 16 + 32768 + 8192);
        assert_eq!(&nes[0..4], b"NES\x1A");
        assert_eq!(nes[4], 2); // 32KB PRG
        assert_eq!(nes[5], 1); // 8KB CHR
        // Reset vector at $FFFC => file offset 16 + (0xFFFC - 0x8000) = 16 + 0x7FFC
        assert_eq!(nes[16 + 0x7FFC], 0x04);
        assert_eq!(nes[16 + 0x7FFD], 0x80);
        // CHR byte
        assert_eq!(nes[16 + 32768], 0xAA);
    }

    #[test]
    fn intel_hex_and_ajmp11_relocation_work() {
        let mut obj = RelocObject::new("mcs51.o", Arch::Mcs51);
        let mut sec = Section::progbits(".text", vec![0x01, 0x00, 0x00, 0x80, 0xFE]); // AJMP target; NOP; SJMP $
        sec.fixed_addr = Some(0x0100);
        sec.relocs.push(Reloc {
            offset: 0,
            symbol: "target".into(),
            addend: 0,
            kind: RelocKind::Ajmp11,
        });
        obj.sections.push(sec);
        obj.symbols.push(Symbol {
            name: "target".into(),
            binding: SymbolBinding::Global,
            location: SymbolLocation::Section {
                section_idx: 0,
                offset: 3,
            },
            size: 2,
        });

        let cfg = LinkConfig {
            arch: Arch::Mcs51,
            regions: vec![MemoryRegion::new("Code", 0x0000, 0xFFFF)],
            default_region: "Code".into(),
            entry_symbol: None,
        };
        let linked = link_objects(&[obj], &cfg).expect("mcs51 link");
        // target is 0x0103 => hi3 = 1 => opcode = 0x01 | (1 << 5) = 0x21, lo = 0x03
        assert_eq!(linked.sections[0].data[0], 0x21);
        assert_eq!(linked.sections[0].data[1], 0x03);

        let ihx = to_intel_hex(&linked);
        assert!(ihx.starts_with(":0501000021030080FE"));
        assert!(ihx.ends_with(":00000001FF\n"));
    }
}
