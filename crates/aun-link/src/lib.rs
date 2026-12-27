//! Shared object model, ELF32 interchange (`ET_REL` / `ET_EXEC`), fixed-segment linker,
//! and target image/ROM packagers for Aun.
//!
//! ## Role in the Compiler Pipeline
//! - **Single-module built-in backends** (`z80`, `mcs51`, `6502`, `65816`, `spc700`, `m68k`,
//!   `i8086`, `arm`) currently perform intra-module relaxation and final address resolution in
//!   their two-pass assemblers (`aun-asm-core`), then wrap placed segments into a [`LinkedImage`]
//!   via [`link_objects`] to emit canonical ELF32 executables (`ET_EXEC`), Intel HEX, flat
//!   binaries, UF2, and console ROM formats (`.nes`, `.sfc`, `.spc`, `.pce`, `.md`, `.com`).
//! - **Multi-object & external ELF32 interchange** (`write_reloc_elf` / `read_reloc_elf` +
//!   [`RelocKind`]) remains supported for multi-bank objects and external tool integration
//!   (see `docs/linker-and-elf.md`). [`Arch`] is unified directly with [`aun_ir::TargetArch`].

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
        assert!(!ihx.contains(":02000004"));
    }

    #[test]
    fn abs16_respects_big_endian_for_m68k_and_little_endian_for_z80() {
        let make_obj = |arch: Arch| {
            let mut obj = RelocObject::new("t.o", arch);
            let mut sec = Section::progbits(".text", vec![0x00, 0x00]);
            sec.fixed_addr = Some(0x0100);
            sec.relocs.push(Reloc {
                offset: 0,
                symbol: "sym".into(),
                addend: 0,
                kind: RelocKind::Abs16,
            });
            obj.sections.push(sec);
            obj.symbols.push(Symbol {
                name: "sym".into(),
                binding: SymbolBinding::Global,
                location: SymbolLocation::Absolute(0x1234),
                size: 2,
            });
            obj
        };

        let m68k_cfg = LinkConfig {
            arch: Arch::M68k,
            regions: vec![MemoryRegion::new("Rom", 0x0000, 0xFFFF)],
            default_region: "Rom".into(),
            entry_symbol: None,
        };
        let m68k_img = link_objects(&[make_obj(Arch::M68k)], &m68k_cfg).expect("m68k link");
        assert_eq!(m68k_img.sections[0].data, vec![0x12, 0x34]);

        let z80_cfg = LinkConfig {
            arch: Arch::Z80,
            regions: vec![MemoryRegion::new("Rom", 0x0000, 0xFFFF)],
            default_region: "Rom".into(),
            entry_symbol: None,
        };
        let z80_img = link_objects(&[make_obj(Arch::Z80)], &z80_cfg).expect("z80 link");
        assert_eq!(z80_img.sections[0].data, vec![0x34, 0x12]);
    }

    #[test]
    fn intel_hex_emits_extended_linear_address_records_above_64kib() {
        // Section 1 crosses the 0x0000_FFFF -> 0x0001_0000 64 KiB boundary;
        // Section 2 lives at 0x1000_0000 (e.g. ARM XIP Flash).
        let img = LinkedImage {
            arch: Arch::Arm,
            entry: None,
            sections: vec![
                PlacedSection {
                    name: ".cross".into(),
                    kind: SectionKind::ProgBits,
                    space: None,
                    bank: None,
                    overlay: None,
                    vma: 0x0000_FFFE,
                    lma: 0x0000_FFFE,
                    align: 1,
                    data: vec![0xAA, 0xBB, 0xCC, 0xDD],
                    nobits_size: 0,
                },
                PlacedSection {
                    name: ".flash".into(),
                    kind: SectionKind::ProgBits,
                    space: None,
                    bank: None,
                    overlay: None,
                    vma: 0x1000_0000,
                    lma: 0x1000_0000,
                    align: 1,
                    data: vec![0x01, 0x02],
                    nobits_size: 0,
                },
            ],
            symbols: std::collections::BTreeMap::new(),
        };
        let ihx = to_intel_hex(&img);
        let lines: Vec<&str> = ihx.lines().collect();
        // 0x0000_FFFE..0x0001_0000: 2 bytes at FFFE (no ELA needed yet)
        assert_eq!(lines[0], ":02FFFE00AABB9C");
        // Crossed into upper word 0x0001: ELA record 0x0001 (checksum: -(2+4+0+1) = 0xF9)
        assert_eq!(lines[1], ":020000040001F9");
        // Remaining 2 bytes at 0x0001_0000
        assert_eq!(lines[2], ":02000000CCDD55");
        // Jump to upper word 0x1000: ELA record 0x1000 (checksum: -(2+4+0x10+0) = 0xEA)
        assert_eq!(lines[3], ":020000041000EA");
        assert_eq!(lines[4], ":020000000102FB");
        assert_eq!(lines[5], ":00000001FF");
    }

    #[test]
    fn abs32_relocation_and_reloc_elf_roundtrip_respect_endianness() {
        let make_obj = |arch: Arch| {
            let mut obj = RelocObject::new("abs32.o", arch);
            let mut sec = Section::progbits(".vectors", vec![0x00, 0x00, 0x00, 0x00]);
            sec.fixed_addr = Some(0x0000);
            sec.relocs.push(Reloc {
                offset: 0,
                symbol: "entry".into(),
                addend: 4,
                kind: RelocKind::Abs32,
            });
            obj.sections.push(sec);
            obj.symbols.push(Symbol {
                name: "entry".into(),
                binding: SymbolBinding::Global,
                location: SymbolLocation::Absolute(0x1020_3040),
                size: 4,
            });
            obj
        };

        for (arch, expected_bytes, expected_sym_line) in [
            (Arch::M68k, vec![0x10, 0x20, 0x30, 0x44], "10203040 entry\n"),
            (Arch::Arm, vec![0x44, 0x30, 0x20, 0x10], "10203040 entry\n"),
        ] {
            let obj = make_obj(arch);
            let reloc_elf = write_reloc_elf(&obj);
            let decoded_obj = read_reloc_elf("abs32.o", &reloc_elf).expect("reloc ELF roundtrip");
            assert_eq!(decoded_obj.arch, arch);
            assert_eq!(decoded_obj.sections[0].relocs[0].kind, RelocKind::Abs32);

            let cfg = LinkConfig {
                arch,
                regions: vec![MemoryRegion::new("Rom", 0x0000, 0xFFFF)],
                default_region: "Rom".into(),
                entry_symbol: Some("entry".into()),
            };
            let img = link_objects(&[decoded_obj], &cfg).expect("link succeeds");
            assert_eq!(img.sections[0].data, expected_bytes);
            assert_eq!(to_sym_file(&img), expected_sym_line);
        }
    }
}
