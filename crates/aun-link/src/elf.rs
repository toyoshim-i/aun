//! Standard ELF32 (`ELFCLASS32`, `ELFDATA2LSB` / `ELFDATA2MSB`) reader and writer
//! for relocatable objects (`ET_REL`) and linked executables (`ET_EXEC`).

use crate::obj::{
    Arch, LinkedImage, PlacedSection, Reloc, RelocKind, RelocObject, Section, SectionKind, Symbol,
    SymbolBinding, SymbolLocation,
};
use std::collections::{BTreeMap, HashMap};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const EV_CURRENT: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElfEndian {
    Little,
    Big,
}

impl ElfEndian {
    fn for_arch(arch: Arch) -> Self {
        if arch.is_big_endian() {
            Self::Big
        } else {
            Self::Little
        }
    }

    fn ei_data(self) -> u8 {
        match self {
            Self::Little => ELFDATA2LSB,
            Self::Big => ELFDATA2MSB,
        }
    }

    fn push_u16(self, buf: &mut Vec<u8>, v: u16) {
        match self {
            Self::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Self::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    fn push_u32(self, buf: &mut Vec<u8>, v: u32) {
        match self {
            Self::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Self::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    fn push_i32(self, buf: &mut Vec<u8>, v: i32) {
        match self {
            Self::Little => buf.extend_from_slice(&v.to_le_bytes()),
            Self::Big => buf.extend_from_slice(&v.to_be_bytes()),
        }
    }

    fn read_u16(self, buf: &[u8], off: usize) -> Result<u16, String> {
        let slice = buf
            .get(off..off + 2)
            .ok_or_else(|| format!("ELF truncated reading u16 at 0x{off:x}"))?;
        Ok(match self {
            Self::Little => u16::from_le_bytes([slice[0], slice[1]]),
            Self::Big => u16::from_be_bytes([slice[0], slice[1]]),
        })
    }

    fn read_u32(self, buf: &[u8], off: usize) -> Result<u32, String> {
        let slice = buf
            .get(off..off + 4)
            .ok_or_else(|| format!("ELF truncated reading u32 at 0x{off:x}"))?;
        Ok(match self {
            Self::Little => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
            Self::Big => u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]),
        })
    }

    fn read_i32(self, buf: &[u8], off: usize) -> Result<i32, String> {
        let slice = buf
            .get(off..off + 4)
            .ok_or_else(|| format!("ELF truncated reading i32 at 0x{off:x}"))?;
        Ok(match self {
            Self::Little => i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
            Self::Big => i32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]),
        })
    }
}

const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;

const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOTE: u32 = 7;
const SHT_NOBITS: u32 = 8;

const SHF_WRITE: u32 = 0x1;
const SHF_ALLOC: u32 = 0x2;
const SHF_EXECINSTR: u32 = 0x4;

const SHN_UNDEF: u16 = 0;
const SHN_ABS: u16 = 0xFFF1;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;

const ELF32_EHDR_SIZE: usize = 52;
const ELF32_PHDR_SIZE: usize = 32;
const ELF32_SHDR_SIZE: usize = 40;
const ELF32_SYM_SIZE: usize = 16;
const ELF32_RELA_SIZE: usize = 12;

const AUN_SECMETA_SECTION: &str = ".note.aun.secmeta";

struct StrTab {
    buf: Vec<u8>,
    index: HashMap<String, u32>,
}

impl StrTab {
    fn new() -> Self {
        Self {
            buf: vec![0],
            index: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&off) = self.index.get(s) {
            return off;
        }
        let off = self.buf.len() as u32;
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        self.index.insert(s.to_string(), off);
        off
    }
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("ELF truncated reading u32 at 0x{off:x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_cstr(table: &[u8], off: usize) -> Result<String, String> {
    if off >= table.len() {
        return Err(format!("ELF string table offset 0x{off:x} out of range"));
    }
    let end = table[off..]
        .iter()
        .position(|&b| b == 0)
        .map(|p| off + p)
        .unwrap_or(table.len());
    String::from_utf8(table[off..end].to_vec())
        .map_err(|e| format!("invalid UTF-8 in ELF string table: {e}"))
}

fn encode_opt_str(buf: &mut Vec<u8>, s: &Option<String>) {
    match s {
        Some(v) => {
            buf.push(1);
            push_u32(buf, v.len() as u32);
            buf.extend_from_slice(v.as_bytes());
        }
        None => buf.push(0),
    }
}

fn decode_opt_str(buf: &[u8], pos: &mut usize) -> Result<Option<String>, String> {
    let tag = *buf
        .get(*pos)
        .ok_or_else(|| "truncated aun secmeta tag".to_string())?;
    *pos += 1;
    if tag == 0 {
        return Ok(None);
    }
    let len = read_u32(buf, *pos)? as usize;
    *pos += 4;
    let bytes = buf
        .get(*pos..*pos + len)
        .ok_or_else(|| "truncated aun secmeta string".to_string())?;
    *pos += len;
    let s = String::from_utf8(bytes.to_vec())
        .map_err(|e| format!("invalid UTF-8 in aun secmeta: {e}"))?;
    Ok(Some(s))
}

#[derive(Debug, Clone)]
struct SectionMetaEntry {
    space: Option<String>,
    bank: Option<String>,
    overlay: Option<String>,
    fixed_addr: Option<u32>,
    lma: Option<u32>,
}

fn encode_secmeta(entries: &[(u32, SectionMetaEntry)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_u32(&mut out, entries.len() as u32);
    for (shndx, meta) in entries {
        push_u32(&mut out, *shndx);
        encode_opt_str(&mut out, &meta.space);
        encode_opt_str(&mut out, &meta.bank);
        encode_opt_str(&mut out, &meta.overlay);
        match meta.fixed_addr {
            Some(a) => {
                out.push(1);
                push_u32(&mut out, a);
            }
            None => out.push(0),
        }
        match meta.lma {
            Some(a) => {
                out.push(1);
                push_u32(&mut out, a);
            }
            None => out.push(0),
        }
    }
    out
}

fn decode_secmeta(buf: &[u8]) -> Result<HashMap<u32, SectionMetaEntry>, String> {
    let mut pos = 0usize;
    let count = read_u32(buf, pos)? as usize;
    pos += 4;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let shndx = read_u32(buf, pos)?;
        pos += 4;
        let space = decode_opt_str(buf, &mut pos)?;
        let bank = decode_opt_str(buf, &mut pos)?;
        let overlay = decode_opt_str(buf, &mut pos)?;
        let fixed_addr = match *buf
            .get(pos)
            .ok_or_else(|| "truncated aun secmeta fixed_addr".to_string())?
        {
            0 => {
                pos += 1;
                None
            }
            _ => {
                pos += 1;
                let a = read_u32(buf, pos)?;
                pos += 4;
                Some(a)
            }
        };
        let lma = match *buf
            .get(pos)
            .ok_or_else(|| "truncated aun secmeta lma".to_string())?
        {
            0 => {
                pos += 1;
                None
            }
            _ => {
                pos += 1;
                let a = read_u32(buf, pos)?;
                pos += 4;
                Some(a)
            }
        };
        map.insert(
            shndx,
            SectionMetaEntry {
                space,
                bank,
                overlay,
                fixed_addr,
                lma,
            },
        );
    }
    Ok(map)
}

#[derive(Debug, Clone)]
struct RawShdr {
    sh_name: u32,
    sh_type: u32,
    sh_flags: u32,
    sh_addr: u32,
    sh_offset: u32,
    sh_size: u32,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u32,
    sh_entsize: u32,
}

impl RawShdr {
    fn null() -> Self {
        Self {
            sh_name: 0,
            sh_type: SHT_NULL,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0,
            sh_entsize: 0,
        }
    }

    fn write_to(&self, buf: &mut Vec<u8>, endian: ElfEndian) {
        endian.push_u32(buf, self.sh_name);
        endian.push_u32(buf, self.sh_type);
        endian.push_u32(buf, self.sh_flags);
        endian.push_u32(buf, self.sh_addr);
        endian.push_u32(buf, self.sh_offset);
        endian.push_u32(buf, self.sh_size);
        endian.push_u32(buf, self.sh_link);
        endian.push_u32(buf, self.sh_info);
        endian.push_u32(buf, self.sh_addralign);
        endian.push_u32(buf, self.sh_entsize);
    }

    fn read_from(buf: &[u8], off: usize, endian: ElfEndian) -> Result<Self, String> {
        Ok(Self {
            sh_name: endian.read_u32(buf, off)?,
            sh_type: endian.read_u32(buf, off + 4)?,
            sh_flags: endian.read_u32(buf, off + 8)?,
            sh_addr: endian.read_u32(buf, off + 12)?,
            sh_offset: endian.read_u32(buf, off + 16)?,
            sh_size: endian.read_u32(buf, off + 20)?,
            sh_link: endian.read_u32(buf, off + 24)?,
            sh_info: endian.read_u32(buf, off + 28)?,
            sh_addralign: endian.read_u32(buf, off + 32)?,
            sh_entsize: endian.read_u32(buf, off + 36)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ehdr(
    buf: &mut Vec<u8>,
    e_type: u16,
    arch: Arch,
    e_entry: u32,
    e_phoff: u32,
    e_shoff: u32,
    e_phnum: u16,
    e_shnum: u16,
    e_shstrndx: u16,
) {
    let endian = ElfEndian::for_arch(arch);
    buf.extend_from_slice(&ELF_MAGIC);
    buf.push(ELFCLASS32);
    buf.push(endian.ei_data());
    buf.push(EV_CURRENT);
    buf.extend_from_slice(&[0u8; 9]); // OSABI + padding
    endian.push_u16(buf, e_type);
    endian.push_u16(buf, arch.elf_machine());
    endian.push_u32(buf, 1); // e_version
    endian.push_u32(buf, e_entry);
    endian.push_u32(buf, e_phoff);
    endian.push_u32(buf, e_shoff);
    let e_flags = if arch == Arch::Arm {
        0x0500_0000 // EF_ARM_EABI_VER5
    } else {
        0
    };
    endian.push_u32(buf, e_flags); // e_flags
    endian.push_u16(buf, ELF32_EHDR_SIZE as u16);
    endian.push_u16(
        buf,
        if e_phnum > 0 {
            ELF32_PHDR_SIZE as u16
        } else {
            0
        },
    );
    endian.push_u16(buf, e_phnum);
    endian.push_u16(buf, ELF32_SHDR_SIZE as u16);
    endian.push_u16(buf, e_shnum);
    endian.push_u16(buf, e_shstrndx);
}

fn parse_ehdr(
    bytes: &[u8],
    expected_type: u16,
) -> Result<(Arch, ElfEndian, u32, usize, u16, u16), String> {
    if bytes.len() < ELF32_EHDR_SIZE {
        return Err("ELF file smaller than 52-byte header".to_string());
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err("invalid ELF magic".to_string());
    }
    if bytes[4] != ELFCLASS32 {
        return Err("only ELF32 is supported".to_string());
    }
    let endian = match bytes[5] {
        ELFDATA2LSB => ElfEndian::Little,
        ELFDATA2MSB => ElfEndian::Big,
        other => return Err(format!("unsupported ELF data encoding {other}")),
    };
    let e_type = endian.read_u16(bytes, 16)?;
    if e_type != expected_type {
        return Err(format!(
            "unexpected ELF e_type {e_type} (expected {expected_type})"
        ));
    }
    let e_machine = endian.read_u16(bytes, 18)?;
    let arch = Arch::from_elf_machine(e_machine)
        .ok_or_else(|| format!("unsupported ELF e_machine {e_machine}"))?;
    let e_entry = endian.read_u32(bytes, 24)?;
    let e_shoff = endian.read_u32(bytes, 32)? as usize;
    let e_shnum = endian.read_u16(bytes, 48)?;
    let e_shstrndx = endian.read_u16(bytes, 50)?;
    Ok((arch, endian, e_entry, e_shoff, e_shnum, e_shstrndx))
}

/// Serializes a [`RelocObject`] into a standard ELF32 `ET_REL` byte buffer.
pub fn write_reloc_elf(obj: &RelocObject) -> Vec<u8> {
    let endian = ElfEndian::for_arch(obj.arch);
    let mut shstrtab = StrTab::new();
    let mut strtab = StrTab::new();

    // Order symbols: null (0), then Local, then Global/Weak (ELF requirement).
    let mut ordered_syms: Vec<&Symbol> = Vec::with_capacity(obj.symbols.len());
    for sym in &obj.symbols {
        if sym.binding == SymbolBinding::Local {
            ordered_syms.push(sym);
        }
    }
    let first_non_local = (ordered_syms.len() + 1) as u32;
    for sym in &obj.symbols {
        if sym.binding != SymbolBinding::Local {
            ordered_syms.push(sym);
        }
    }

    // Ensure every relocation target symbol exists in the symbol table (add synthetic
    // Undefined globals if a caller only listed relocations by name).
    let mut sym_name_to_idx: HashMap<String, u32> = HashMap::new();
    let mut symtab_bytes = vec![0u8; ELF32_SYM_SIZE]; // index 0 = STN_UNDEF
    for (i, sym) in ordered_syms.iter().enumerate() {
        let idx = (i + 1) as u32;
        sym_name_to_idx.entry(sym.name.clone()).or_insert(idx);
        let st_name = strtab.intern(&sym.name);
        let (st_value, st_shndx) = match sym.location {
            SymbolLocation::Section {
                section_idx,
                offset,
            } => (offset, (section_idx + 1) as u16),
            SymbolLocation::Absolute(addr) => (addr, SHN_ABS),
            SymbolLocation::Undefined => (0, SHN_UNDEF),
        };
        let bind = match sym.binding {
            SymbolBinding::Local => STB_LOCAL,
            SymbolBinding::Global => STB_GLOBAL,
            SymbolBinding::Weak => STB_WEAK,
        };
        endian.push_u32(&mut symtab_bytes, st_name);
        endian.push_u32(&mut symtab_bytes, st_value);
        endian.push_u32(&mut symtab_bytes, sym.size);
        symtab_bytes.push(bind << 4); // st_info
        symtab_bytes.push(0); // st_other
        endian.push_u16(&mut symtab_bytes, st_shndx);
    }

    // Add any relocation symbols missing from obj.symbols as Undefined Globals.
    for sec in &obj.sections {
        for rel in &sec.relocs {
            if !sym_name_to_idx.contains_key(&rel.symbol) {
                let idx = (symtab_bytes.len() / ELF32_SYM_SIZE) as u32;
                sym_name_to_idx.insert(rel.symbol.clone(), idx);
                let st_name = strtab.intern(&rel.symbol);
                endian.push_u32(&mut symtab_bytes, st_name);
                endian.push_u32(&mut symtab_bytes, 0);
                endian.push_u32(&mut symtab_bytes, 0);
                symtab_bytes.push(STB_GLOBAL << 4);
                symtab_bytes.push(0);
                endian.push_u16(&mut symtab_bytes, SHN_UNDEF);
            }
        }
    }

    // Build section payloads.
    let mut payload = Vec::new();
    let mut shdrs = vec![RawShdr::null()];
    let mut meta_entries = Vec::new();

    for (sec_idx, sec) in obj.sections.iter().enumerate() {
        let shndx = (sec_idx + 1) as u32;
        let sh_name = shstrtab.intern(&sec.name);
        let (sh_type, sh_flags, sh_offset, sh_size) = match sec.kind {
            SectionKind::ProgBits => {
                let off = (ELF32_EHDR_SIZE + payload.len()) as u32;
                payload.extend_from_slice(&sec.data);
                (
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_EXECINSTR | SHF_WRITE,
                    off,
                    sec.data.len() as u32,
                )
            }
            SectionKind::NoBits => {
                let off = (ELF32_EHDR_SIZE + payload.len()) as u32;
                (SHT_NOBITS, SHF_ALLOC | SHF_WRITE, off, sec.nobits_size)
            }
            SectionKind::Note => {
                let off = (ELF32_EHDR_SIZE + payload.len()) as u32;
                payload.extend_from_slice(&sec.data);
                (SHT_NOTE, 0, off, sec.data.len() as u32)
            }
        };
        shdrs.push(RawShdr {
            sh_name,
            sh_type,
            sh_flags,
            sh_addr: sec.fixed_addr.unwrap_or(0),
            sh_offset,
            sh_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: sec.align.max(1),
            sh_entsize: 0,
        });
        if sec.space.is_some()
            || sec.bank.is_some()
            || sec.overlay.is_some()
            || sec.fixed_addr.is_some()
        {
            meta_entries.push((
                shndx,
                SectionMetaEntry {
                    space: sec.space.clone(),
                    bank: sec.bank.clone(),
                    overlay: sec.overlay.clone(),
                    fixed_addr: sec.fixed_addr,
                    lma: None,
                },
            ));
        }
    }

    // Reserve indices for .note.aun.secmeta (optional), .rela.*, .symtab, .strtab, .shstrtab.
    if !meta_entries.is_empty() {
        let bytes = encode_secmeta(&meta_entries);
        let sh_name = shstrtab.intern(AUN_SECMETA_SECTION);
        let off = (ELF32_EHDR_SIZE + payload.len()) as u32;
        payload.extend_from_slice(&bytes);
        shdrs.push(RawShdr {
            sh_name,
            sh_type: SHT_NOTE,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: off,
            sh_size: bytes.len() as u32,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        });
    }

    let rela_count = obj.sections.iter().filter(|s| !s.relocs.is_empty()).count();
    let symtab_shndx = (shdrs.len() + rela_count) as u32;
    let strtab_shndx = symtab_shndx + 1;
    let shstrtab_shndx = symtab_shndx + 2;

    for (sec_idx, sec) in obj.sections.iter().enumerate() {
        if sec.relocs.is_empty() {
            continue;
        }
        let sh_name = shstrtab.intern(&format!(".rela{}", sec.name));
        let off = (ELF32_EHDR_SIZE + payload.len()) as u32;
        for rel in &sec.relocs {
            let sym_idx = sym_name_to_idx[&rel.symbol];
            let r_info = (sym_idx << 8) | (rel.kind.to_elf_type() & 0xFF);
            endian.push_u32(&mut payload, rel.offset);
            endian.push_u32(&mut payload, r_info);
            endian.push_i32(&mut payload, rel.addend);
        }
        shdrs.push(RawShdr {
            sh_name,
            sh_type: SHT_RELA,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: off,
            sh_size: (sec.relocs.len() * ELF32_RELA_SIZE) as u32,
            sh_link: symtab_shndx,
            sh_info: (sec_idx + 1) as u32,
            sh_addralign: 4,
            sh_entsize: ELF32_RELA_SIZE as u32,
        });
    }

    // .symtab
    let symtab_name = shstrtab.intern(".symtab");
    let symtab_off = (ELF32_EHDR_SIZE + payload.len()) as u32;
    payload.extend_from_slice(&symtab_bytes);
    shdrs.push(RawShdr {
        sh_name: symtab_name,
        sh_type: SHT_SYMTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: symtab_off,
        sh_size: symtab_bytes.len() as u32,
        sh_link: strtab_shndx,
        sh_info: first_non_local,
        sh_addralign: 4,
        sh_entsize: ELF32_SYM_SIZE as u32,
    });

    // .strtab
    let strtab_name = shstrtab.intern(".strtab");
    let strtab_off = (ELF32_EHDR_SIZE + payload.len()) as u32;
    payload.extend_from_slice(&strtab.buf);
    shdrs.push(RawShdr {
        sh_name: strtab_name,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: strtab_off,
        sh_size: strtab.buf.len() as u32,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    // .shstrtab
    let shstrtab_name = shstrtab.intern(".shstrtab");
    let shstrtab_off = (ELF32_EHDR_SIZE + payload.len()) as u32;
    payload.extend_from_slice(&shstrtab.buf);
    shdrs.push(RawShdr {
        sh_name: shstrtab_name,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: shstrtab_off,
        sh_size: shstrtab.buf.len() as u32,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    let shoff = (ELF32_EHDR_SIZE + payload.len()) as u32;
    let mut out = Vec::with_capacity(shoff as usize + shdrs.len() * ELF32_SHDR_SIZE);
    write_ehdr(
        &mut out,
        ET_REL,
        obj.arch,
        0,
        0,
        shoff,
        0,
        shdrs.len() as u16,
        shstrtab_shndx as u16,
    );
    out.extend_from_slice(&payload);
    for sh in &shdrs {
        sh.write_to(&mut out, endian);
    }
    out
}

/// Parses an ELF32 `ET_REL` byte buffer back into a [`RelocObject`].
pub fn read_reloc_elf(name: impl Into<String>, bytes: &[u8]) -> Result<RelocObject, String> {
    let (arch, endian, _, shoff, shnum, shstrndx) = parse_ehdr(bytes, ET_REL)?;
    let mut raw_shdrs = Vec::with_capacity(shnum as usize);
    for i in 0..shnum as usize {
        raw_shdrs.push(RawShdr::read_from(
            bytes,
            shoff + i * ELF32_SHDR_SIZE,
            endian,
        )?);
    }
    let shstr_sh = raw_shdrs
        .get(shstrndx as usize)
        .ok_or_else(|| "invalid e_shstrndx".to_string())?;
    let shstrtab = bytes
        .get(shstr_sh.sh_offset as usize..(shstr_sh.sh_offset + shstr_sh.sh_size) as usize)
        .ok_or_else(|| "truncated .shstrtab".to_string())?;

    // Find .note.aun.secmeta and .symtab.
    let mut secmeta: HashMap<u32, SectionMetaEntry> = HashMap::new();
    let mut symtab_idx: Option<usize> = None;
    for (idx, sh) in raw_shdrs.iter().enumerate() {
        let sname = read_cstr(shstrtab, sh.sh_name as usize)?;
        if sh.sh_type == SHT_NOTE && sname == AUN_SECMETA_SECTION {
            let slice = bytes
                .get(sh.sh_offset as usize..(sh.sh_offset + sh.sh_size) as usize)
                .ok_or_else(|| "truncated .note.aun.secmeta".to_string())?;
            secmeta = decode_secmeta(slice)?;
        } else if sh.sh_type == SHT_SYMTAB {
            symtab_idx = Some(idx);
        }
    }

    // Reconstruct payload sections and map ELF section index -> RelocObject section index.
    let mut sections = Vec::new();
    let mut elf_sh_to_obj: HashMap<u32, usize> = HashMap::new();
    for (idx, sh) in raw_shdrs.iter().enumerate() {
        if idx == 0 {
            continue;
        }
        let sname = read_cstr(shstrtab, sh.sh_name as usize)?;
        if sname == AUN_SECMETA_SECTION {
            continue;
        }
        let kind = match sh.sh_type {
            SHT_PROGBITS => SectionKind::ProgBits,
            SHT_NOBITS => SectionKind::NoBits,
            SHT_NOTE => SectionKind::Note,
            _ => continue,
        };
        let data = if kind == SectionKind::NoBits {
            Vec::new()
        } else {
            bytes
                .get(sh.sh_offset as usize..(sh.sh_offset + sh.sh_size) as usize)
                .ok_or_else(|| format!("truncated section `{sname}`"))?
                .to_vec()
        };
        let meta = secmeta.get(&(idx as u32));
        let obj_idx = sections.len();
        elf_sh_to_obj.insert(idx as u32, obj_idx);
        sections.push(Section {
            name: sname,
            kind,
            space: meta.and_then(|m| m.space.clone()),
            bank: meta.and_then(|m| m.bank.clone()),
            overlay: meta.and_then(|m| m.overlay.clone()),
            fixed_addr: meta.and_then(|m| m.fixed_addr),
            align: sh.sh_addralign.max(1),
            data,
            nobits_size: if kind == SectionKind::NoBits {
                sh.sh_size
            } else {
                0
            },
            relocs: Vec::new(),
        });
    }

    // Decode .symtab.
    let mut symbols = Vec::new();
    let mut elf_sym_names: Vec<String> = Vec::new();
    if let Some(st_idx) = symtab_idx {
        let st_sh = &raw_shdrs[st_idx];
        let str_sh = raw_shdrs
            .get(st_sh.sh_link as usize)
            .ok_or_else(|| "invalid .symtab sh_link".to_string())?;
        let strtab = bytes
            .get(str_sh.sh_offset as usize..(str_sh.sh_offset + str_sh.sh_size) as usize)
            .ok_or_else(|| "truncated .strtab".to_string())?;
        let count = st_sh.sh_size as usize / ELF32_SYM_SIZE;
        for i in 0..count {
            let off = st_sh.sh_offset as usize + i * ELF32_SYM_SIZE;
            let st_name = endian.read_u32(bytes, off)?;
            let st_value = endian.read_u32(bytes, off + 4)?;
            let st_size = endian.read_u32(bytes, off + 8)?;
            let st_info = bytes[off + 12];
            let st_shndx = endian.read_u16(bytes, off + 14)?;
            let sym_name = read_cstr(strtab, st_name as usize)?;
            elf_sym_names.push(sym_name.clone());
            if i == 0 {
                continue;
            }
            let binding = match st_info >> 4 {
                STB_LOCAL => SymbolBinding::Local,
                STB_WEAK => SymbolBinding::Weak,
                _ => SymbolBinding::Global,
            };
            let location = match st_shndx {
                SHN_UNDEF => SymbolLocation::Undefined,
                SHN_ABS => SymbolLocation::Absolute(st_value),
                shndx => {
                    let obj_sec = *elf_sh_to_obj.get(&(shndx as u32)).ok_or_else(|| {
                        format!("symbol `{sym_name}` references unknown shndx {shndx}")
                    })?;
                    SymbolLocation::Section {
                        section_idx: obj_sec,
                        offset: st_value,
                    }
                }
            };
            symbols.push(Symbol {
                name: sym_name,
                binding,
                location,
                size: st_size,
            });
        }
    }

    // Decode .rela.* sections.
    for sh in &raw_shdrs {
        if sh.sh_type != SHT_RELA {
            continue;
        }
        let target_sec = *elf_sh_to_obj
            .get(&sh.sh_info)
            .ok_or_else(|| format!("RELA references unknown target section {}", sh.sh_info))?;
        let count = sh.sh_size as usize / ELF32_RELA_SIZE;
        for i in 0..count {
            let off = sh.sh_offset as usize + i * ELF32_RELA_SIZE;
            let r_offset = endian.read_u32(bytes, off)?;
            let r_info = endian.read_u32(bytes, off + 4)?;
            let r_addend = endian.read_i32(bytes, off + 8)?;
            let sym_idx = (r_info >> 8) as usize;
            let r_type = r_info & 0xFF;
            let kind = RelocKind::from_elf_type(r_type)
                .ok_or_else(|| format!("unsupported relocation type {r_type}"))?;
            let sym_name = elf_sym_names
                .get(sym_idx)
                .ok_or_else(|| format!("relocation references out-of-range symbol {sym_idx}"))?
                .clone();
            sections[target_sec].relocs.push(Reloc {
                offset: r_offset,
                symbol: sym_name,
                addend: r_addend,
                kind,
            });
        }
    }

    Ok(RelocObject {
        name: name.into(),
        arch,
        sections,
        symbols,
    })
}

/// Serializes a [`LinkedImage`] into a standard ELF32 `ET_EXEC` byte buffer.
pub fn write_exec_elf(img: &LinkedImage) -> Vec<u8> {
    let endian = ElfEndian::for_arch(img.arch);
    let mut shstrtab = StrTab::new();
    let mut strtab = StrTab::new();

    let loadable_count = img
        .sections
        .iter()
        .filter(|s| s.kind == SectionKind::ProgBits && !s.data.is_empty())
        .count();
    let phoff = if loadable_count > 0 {
        ELF32_EHDR_SIZE as u32
    } else {
        0
    };
    let payload_base = ELF32_EHDR_SIZE + loadable_count * ELF32_PHDR_SIZE;

    let mut payload = Vec::new();
    let mut phdrs = Vec::new();
    let mut shdrs = vec![RawShdr::null()];
    let mut meta_entries = Vec::new();

    for (sec_idx, sec) in img.sections.iter().enumerate() {
        let shndx = (sec_idx + 1) as u32;
        let sh_name = shstrtab.intern(&sec.name);
        let (sh_type, sh_flags, sh_offset, sh_size) = match sec.kind {
            SectionKind::ProgBits => {
                let off = (payload_base + payload.len()) as u32;
                payload.extend_from_slice(&sec.data);
                if !sec.data.is_empty() {
                    phdrs.push((
                        off,
                        sec.vma,
                        sec.lma,
                        sec.data.len() as u32,
                        sec.data.len() as u32,
                        sec.align.max(1),
                    ));
                }
                (
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_EXECINSTR | SHF_WRITE,
                    off,
                    sec.data.len() as u32,
                )
            }
            SectionKind::NoBits => {
                let off = (payload_base + payload.len()) as u32;
                (SHT_NOBITS, SHF_ALLOC | SHF_WRITE, off, sec.nobits_size)
            }
            SectionKind::Note => {
                let off = (payload_base + payload.len()) as u32;
                payload.extend_from_slice(&sec.data);
                (SHT_NOTE, 0, off, sec.data.len() as u32)
            }
        };
        shdrs.push(RawShdr {
            sh_name,
            sh_type,
            sh_flags,
            sh_addr: sec.vma,
            sh_offset,
            sh_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: sec.align.max(1),
            sh_entsize: 0,
        });
        meta_entries.push((
            shndx,
            SectionMetaEntry {
                space: sec.space.clone(),
                bank: sec.bank.clone(),
                overlay: sec.overlay.clone(),
                fixed_addr: None,
                lma: Some(sec.lma),
            },
        ));
    }

    if !meta_entries.is_empty() {
        let bytes = encode_secmeta(&meta_entries);
        let sh_name = shstrtab.intern(AUN_SECMETA_SECTION);
        let off = (payload_base + payload.len()) as u32;
        payload.extend_from_slice(&bytes);
        shdrs.push(RawShdr {
            sh_name,
            sh_type: SHT_NOTE,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: off,
            sh_size: bytes.len() as u32,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        });
    }

    let mut symtab_bytes = vec![0u8; ELF32_SYM_SIZE];
    for (name, &addr) in &img.symbols {
        let st_name = strtab.intern(name);
        endian.push_u32(&mut symtab_bytes, st_name);
        endian.push_u32(&mut symtab_bytes, addr);
        endian.push_u32(&mut symtab_bytes, 0);
        symtab_bytes.push(STB_GLOBAL << 4);
        symtab_bytes.push(0);
        endian.push_u16(&mut symtab_bytes, SHN_ABS);
    }

    let symtab_shndx = shdrs.len() as u32;
    let strtab_shndx = symtab_shndx + 1;
    let shstrtab_shndx = symtab_shndx + 2;

    let symtab_name = shstrtab.intern(".symtab");
    let symtab_off = (payload_base + payload.len()) as u32;
    payload.extend_from_slice(&symtab_bytes);
    shdrs.push(RawShdr {
        sh_name: symtab_name,
        sh_type: SHT_SYMTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: symtab_off,
        sh_size: symtab_bytes.len() as u32,
        sh_link: strtab_shndx,
        sh_info: 1,
        sh_addralign: 4,
        sh_entsize: ELF32_SYM_SIZE as u32,
    });

    let strtab_name = shstrtab.intern(".strtab");
    let strtab_off = (payload_base + payload.len()) as u32;
    payload.extend_from_slice(&strtab.buf);
    shdrs.push(RawShdr {
        sh_name: strtab_name,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: strtab_off,
        sh_size: strtab.buf.len() as u32,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    let shstrtab_name = shstrtab.intern(".shstrtab");
    let shstrtab_off = (payload_base + payload.len()) as u32;
    payload.extend_from_slice(&shstrtab.buf);
    shdrs.push(RawShdr {
        sh_name: shstrtab_name,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: shstrtab_off,
        sh_size: shstrtab.buf.len() as u32,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    let shoff = (payload_base + payload.len()) as u32;
    let mut out = Vec::with_capacity(shoff as usize + shdrs.len() * ELF32_SHDR_SIZE);
    write_ehdr(
        &mut out,
        ET_EXEC,
        img.arch,
        img.entry.unwrap_or(0),
        phoff,
        shoff,
        phdrs.len() as u16,
        shdrs.len() as u16,
        shstrtab_shndx as u16,
    );
    for (p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align) in phdrs {
        endian.push_u32(&mut out, PT_LOAD);
        endian.push_u32(&mut out, p_offset);
        endian.push_u32(&mut out, p_vaddr);
        endian.push_u32(&mut out, p_paddr);
        endian.push_u32(&mut out, p_filesz);
        endian.push_u32(&mut out, p_memsz);
        endian.push_u32(&mut out, PF_R | PF_W | PF_X);
        endian.push_u32(&mut out, p_align);
    }
    out.extend_from_slice(&payload);
    for sh in &shdrs {
        sh.write_to(&mut out, endian);
    }
    out
}

/// Parses an ELF32 `ET_EXEC` byte buffer back into a [`LinkedImage`].
pub fn read_exec_elf(bytes: &[u8]) -> Result<LinkedImage, String> {
    let (arch, endian, e_entry, shoff, shnum, shstrndx) = parse_ehdr(bytes, ET_EXEC)?;
    let mut raw_shdrs = Vec::with_capacity(shnum as usize);
    for i in 0..shnum as usize {
        raw_shdrs.push(RawShdr::read_from(
            bytes,
            shoff + i * ELF32_SHDR_SIZE,
            endian,
        )?);
    }
    let shstr_sh = raw_shdrs
        .get(shstrndx as usize)
        .ok_or_else(|| "invalid e_shstrndx".to_string())?;
    let shstrtab = bytes
        .get(shstr_sh.sh_offset as usize..(shstr_sh.sh_offset + shstr_sh.sh_size) as usize)
        .ok_or_else(|| "truncated .shstrtab".to_string())?;

    let mut secmeta: HashMap<u32, SectionMetaEntry> = HashMap::new();
    let mut symtab_idx: Option<usize> = None;
    for (idx, sh) in raw_shdrs.iter().enumerate() {
        let sname = read_cstr(shstrtab, sh.sh_name as usize)?;
        if sh.sh_type == SHT_NOTE && sname == AUN_SECMETA_SECTION {
            let slice = bytes
                .get(sh.sh_offset as usize..(sh.sh_offset + sh.sh_size) as usize)
                .ok_or_else(|| "truncated .note.aun.secmeta".to_string())?;
            secmeta = decode_secmeta(slice)?;
        } else if sh.sh_type == SHT_SYMTAB {
            symtab_idx = Some(idx);
        }
    }

    let mut sections = Vec::new();
    for (idx, sh) in raw_shdrs.iter().enumerate() {
        if idx == 0 {
            continue;
        }
        let sname = read_cstr(shstrtab, sh.sh_name as usize)?;
        if sname == AUN_SECMETA_SECTION {
            continue;
        }
        let kind = match sh.sh_type {
            SHT_PROGBITS => SectionKind::ProgBits,
            SHT_NOBITS => SectionKind::NoBits,
            SHT_NOTE => SectionKind::Note,
            _ => continue,
        };
        let data = if kind == SectionKind::NoBits {
            Vec::new()
        } else {
            bytes
                .get(sh.sh_offset as usize..(sh.sh_offset + sh.sh_size) as usize)
                .ok_or_else(|| format!("truncated section `{sname}`"))?
                .to_vec()
        };
        let meta = secmeta.get(&(idx as u32));
        sections.push(PlacedSection {
            name: sname,
            kind,
            space: meta.and_then(|m| m.space.clone()),
            bank: meta.and_then(|m| m.bank.clone()),
            overlay: meta.and_then(|m| m.overlay.clone()),
            vma: sh.sh_addr,
            lma: meta.and_then(|m| m.lma).unwrap_or(sh.sh_addr),
            align: sh.sh_addralign.max(1),
            data,
            nobits_size: if kind == SectionKind::NoBits {
                sh.sh_size
            } else {
                0
            },
        });
    }

    let mut symbols = BTreeMap::new();
    if let Some(st_idx) = symtab_idx {
        let st_sh = &raw_shdrs[st_idx];
        let str_sh = raw_shdrs
            .get(st_sh.sh_link as usize)
            .ok_or_else(|| "invalid .symtab sh_link".to_string())?;
        let strtab = bytes
            .get(str_sh.sh_offset as usize..(str_sh.sh_offset + str_sh.sh_size) as usize)
            .ok_or_else(|| "truncated .strtab".to_string())?;
        let count = st_sh.sh_size as usize / ELF32_SYM_SIZE;
        for i in 1..count {
            let off = st_sh.sh_offset as usize + i * ELF32_SYM_SIZE;
            let st_name = endian.read_u32(bytes, off)?;
            let st_value = endian.read_u32(bytes, off + 4)?;
            let sym_name = read_cstr(strtab, st_name as usize)?;
            if !sym_name.is_empty() {
                symbols.insert(sym_name, st_value);
            }
        }
    }

    Ok(LinkedImage {
        arch,
        entry: if e_entry != 0 || symbols.values().any(|&v| v == 0) {
            Some(e_entry)
        } else {
            None
        },
        sections,
        symbols,
    })
}

#[cfg(test)]
mod endian_tests {
    use super::*;

    #[test]
    fn m68k_elf_uses_elfdata2msb_and_roundtrips() {
        let mut obj = RelocObject::new("m68k_test.o", Arch::M68k);
        obj.sections
            .push(Section::progbits(".text", vec![0x4E, 0x75]));
        obj.symbols.push(Symbol {
            name: "main".to_string(),
            binding: SymbolBinding::Global,
            location: SymbolLocation::Section {
                section_idx: 0,
                offset: 0,
            },
            size: 2,
        });
        let rel_bytes = write_reloc_elf(&obj);
        assert_eq!(rel_bytes[5], ELFDATA2MSB, "M68k ET_REL must be ELFDATA2MSB");
        assert_eq!(&rel_bytes[18..20], &Arch::M68k.elf_machine().to_be_bytes());
        let parsed = read_reloc_elf("m68k_test.o", &rel_bytes).expect("read_reloc_elf");
        assert_eq!(parsed.arch, Arch::M68k);
        assert_eq!(parsed.symbols.len(), 1);

        let img = LinkedImage {
            arch: Arch::M68k,
            entry: Some(0x0000_0200),
            sections: vec![PlacedSection {
                name: ".text".to_string(),
                kind: SectionKind::ProgBits,
                space: Some("Rom".to_string()),
                bank: None,
                overlay: None,
                vma: 0x0000_0200,
                lma: 0x0000_0200,
                align: 2,
                data: vec![0x4E, 0x75],
                nobits_size: 0,
            }],
            symbols: BTreeMap::from([("main".to_string(), 0x0000_0200)]),
        };
        let exec_bytes = write_exec_elf(&img);
        assert_eq!(
            exec_bytes[5], ELFDATA2MSB,
            "M68k ET_EXEC must be ELFDATA2MSB"
        );
        let parsed_img = read_exec_elf(&exec_bytes).expect("read_exec_elf");
        assert_eq!(parsed_img.arch, Arch::M68k);
        assert_eq!(parsed_img.entry, Some(0x0000_0200));
        assert_eq!(parsed_img.symbols.get("main"), Some(&0x0000_0200));
    }
}
