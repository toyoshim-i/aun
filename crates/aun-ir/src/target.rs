//! Target architectures, their CPU variants, and target definitions.

use super::*;

/// Supported target instruction-set architectures.
///
/// All ISA name/alias resolution goes through [`TargetArch::parse`] / [`TargetCpu::parse`]
/// so front-end, IR, CLI, and backend code share one canonical mapping and reject unknown
/// or deprecated ISAs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetArch {
    Z80,
    Mcs51,
    Mos6502,
    Wdc65816,
    Spc700,
    M68k,
    I8086,
    Arm,
    Aarch64,
    Pi32v2,
    Wasm32,
}

/// Z80 CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z80Variant {
    Z80,
    Sm83,
}

/// Sentinel stored in [`IrFunction::isr_using`] for Z80 `#[interrupt(Source, using(shadow))]`.
pub const ISR_USING_SHADOW: u8 = 0x80;

/// MCS-51 CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mcs51Variant {
    Standard8051,
    Ch559,
}

/// MOS 6502 CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mos6502Variant {
    /// Standard NMOS 6502 with hardware BCD decimal mode.
    Nmos6502,
    /// Ricoh RP2A03 / RP2A07 (Famicom / NES): hardware BCD decimal mode disabled.
    Rp2a03,
    /// Hudson HuC6280 (PC Engine / TurboGrafx-16): 65C02 superset, ZP at `$2000`, MPR banking.
    HuC6280,
}

/// WDC 65C816 CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Wdc65816Variant {
    /// Generic WDC 65C816.
    W65c816,
    /// Ricoh 5A22 (Super Famicom / SNES): 65C816 core + DMA + hardware mul/div MMIO.
    Ricoh5a22,
}

/// Sony SPC700 (SNES S-SMP) CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Spc700Variant {
    /// Sony SPC700 / S-SMP audio CPU.
    Spc700,
}

/// Motorola 68000 family CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum M68kVariant {
    /// Plain Motorola 68000 (Mega Drive, Neo Geo MVS, X68000, Amiga, etc.).
    M68000,
}

/// Intel 8086 / x86 real-mode CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum I8086Variant {
    /// Standard Intel 8086 / 8088 (16-bit real mode).
    I8086,
}

/// ARM Cortex-M (Thumb / Thumb-2) CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArmVariant {
    /// ARM Cortex-M33 (ARMv8-M Mainline Thumb-2, e.g. Raspberry Pi Pico 2 / RP2350).
    CortexM33,
}

/// 64-bit ARM (AArch64) CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Aarch64Variant {
    /// Generic ARMv8-A 64-bit (Apple Silicon / Linux AArch64; OS/object format selected via `--format`).
    Armv8A,
}

/// JieLi `pi32v2` 32-bit RISC/DSP CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pi32v2Variant {
    /// JieLi `pi32v2` rev 3 (`-mcpu=r3`, e.g. AC791N / WL82 / M-VAVE FM-1).
    R3,
}

/// WebAssembly (`wasm32`) CPU variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Wasm32Variant {
    /// Core WebAssembly 1.0 MVP (32-bit linear memory).
    Mvp,
    /// WebAssembly Fixed-Width SIMD (`simd128` / `v128`, `0xFD` prefix).
    Simd128,
}

/// Fully resolved target architecture and CPU variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetCpu {
    Z80(Z80Variant),
    Mcs51(Mcs51Variant),
    Mos6502(Mos6502Variant),
    Wdc65816(Wdc65816Variant),
    Spc700(Spc700Variant),
    M68k(M68kVariant),
    I8086(I8086Variant),
    Arm(ArmVariant),
    Aarch64(Aarch64Variant),
    Pi32v2(Pi32v2Variant),
    Wasm32(Wasm32Variant),
}

impl TargetCpu {
    pub const fn arch(self) -> TargetArch {
        match self {
            Self::Z80(_) => TargetArch::Z80,
            Self::Mcs51(_) => TargetArch::Mcs51,
            Self::Mos6502(_) => TargetArch::Mos6502,
            Self::Wdc65816(_) => TargetArch::Wdc65816,
            Self::Spc700(_) => TargetArch::Spc700,
            Self::M68k(_) => TargetArch::M68k,
            Self::I8086(_) => TargetArch::I8086,
            Self::Arm(_) => TargetArch::Arm,
            Self::Aarch64(_) => TargetArch::Aarch64,
            Self::Pi32v2(_) => TargetArch::Pi32v2,
            Self::Wasm32(_) => TargetArch::Wasm32,
        }
    }

    pub const fn canonical_variant(self) -> &'static str {
        match self {
            Self::Z80(Z80Variant::Z80) => "z80",
            Self::Z80(Z80Variant::Sm83) => "sm83",
            Self::Mcs51(Mcs51Variant::Standard8051) => "8051",
            Self::Mcs51(Mcs51Variant::Ch559) => "ch559",
            Self::Mos6502(Mos6502Variant::Nmos6502) => "nmos6502",
            Self::Mos6502(Mos6502Variant::Rp2a03) => "rp2a03",
            Self::Mos6502(Mos6502Variant::HuC6280) => "huc6280",
            Self::Wdc65816(Wdc65816Variant::W65c816) => "65c816",
            Self::Wdc65816(Wdc65816Variant::Ricoh5a22) => "5a22",
            Self::Spc700(Spc700Variant::Spc700) => "spc700",
            Self::M68k(M68kVariant::M68000) => "68000",
            Self::I8086(I8086Variant::I8086) => "8086",
            Self::Arm(ArmVariant::CortexM33) => "cortex_m33",
            Self::Aarch64(Aarch64Variant::Armv8A) => "armv8a",
            Self::Pi32v2(Pi32v2Variant::R3) => "r3",
            Self::Wasm32(Wasm32Variant::Mvp) => "mvp",
            Self::Wasm32(Wasm32Variant::Simd128) => "simd128",
        }
    }

    /// Parses `<arch>` and optional `<variant>` into a [`TargetCpu`], rejecting deprecated
    /// top-level arch aliases (`ch559`, `8051`) and unknown architectures or variants.
    pub fn parse(arch: &str, variant: Option<&str>) -> Result<Self, String> {
        let parsed_arch = TargetArch::parse_checked(arch)?;
        match (parsed_arch, variant) {
            (TargetArch::Z80, None | Some("z80")) => Ok(Self::Z80(Z80Variant::Z80)),
            (TargetArch::Z80, Some("sm83")) => Ok(Self::Z80(Z80Variant::Sm83)),
            (TargetArch::Z80, Some(v)) => {
                Err(format!("unknown z80 variant `{v}` (supported: z80, sm83)"))
            }
            (TargetArch::Mcs51, None | Some("8051") | Some("mcs51")) => {
                Ok(Self::Mcs51(Mcs51Variant::Standard8051))
            }
            (TargetArch::Mcs51, Some("ch559")) => Ok(Self::Mcs51(Mcs51Variant::Ch559)),
            (TargetArch::Mcs51, Some(v)) => Err(format!(
                "unknown mcs51 variant `{v}` (supported: 8051, ch559)"
            )),
            (TargetArch::Mos6502, None | Some("nmos6502") | Some("6502")) => {
                Ok(Self::Mos6502(Mos6502Variant::Nmos6502))
            }
            (TargetArch::Mos6502, Some("rp2a03") | Some("2a03")) => {
                Ok(Self::Mos6502(Mos6502Variant::Rp2a03))
            }
            (TargetArch::Mos6502, Some("huc6280") | Some("pce") | Some("tg16")) => {
                Ok(Self::Mos6502(Mos6502Variant::HuC6280))
            }
            (TargetArch::Mos6502, Some(v)) => Err(format!(
                "unknown mos6502 variant `{v}` (supported: nmos6502, rp2a03, huc6280)"
            )),
            (TargetArch::Wdc65816, None | Some("65c816") | Some("wdc65816") | Some("65816")) => {
                Ok(Self::Wdc65816(Wdc65816Variant::W65c816))
            }
            (
                TargetArch::Wdc65816,
                Some("5a22") | Some("ricoh5a22") | Some("snes") | Some("sfc"),
            ) => Ok(Self::Wdc65816(Wdc65816Variant::Ricoh5a22)),
            (TargetArch::Wdc65816, Some(v)) => Err(format!(
                "unknown wdc65816 variant `{v}` (supported: 65c816, 5a22)"
            )),
            (TargetArch::Spc700, None | Some("spc700") | Some("s_smp") | Some("smp")) => {
                Ok(Self::Spc700(Spc700Variant::Spc700))
            }
            (TargetArch::Spc700, Some(v)) => {
                Err(format!("unknown spc700 variant `{v}` (supported: spc700)"))
            }
            (
                TargetArch::M68k,
                None | Some("68000") | Some("m68000") | Some("mc68000") | Some("m68k"),
            ) => Ok(Self::M68k(M68kVariant::M68000)),
            (TargetArch::M68k, Some(v)) => {
                Err(format!("unknown m68k variant `{v}` (supported: 68000)"))
            }
            (TargetArch::I8086, None | Some("8086") | Some("i8086") | Some("8088")) => {
                Ok(Self::I8086(I8086Variant::I8086))
            }
            (TargetArch::I8086, Some(v)) => {
                Err(format!("unknown i8086 variant `{v}` (supported: 8086)"))
            }
            (
                TargetArch::Arm,
                None | Some("cortex_m33") | Some("m33") | Some("rp2350") | Some("pico2"),
            ) => Ok(Self::Arm(ArmVariant::CortexM33)),
            (TargetArch::Arm, Some(v)) => {
                Err(format!("unknown arm variant `{v}` (supported: cortex_m33)"))
            }
            (
                TargetArch::Aarch64,
                None | Some("armv8a") | Some("armv8") | Some("arm64") | Some("aarch64"),
            ) => Ok(Self::Aarch64(Aarch64Variant::Armv8A)),
            (TargetArch::Aarch64, Some(v)) => {
                Err(format!("unknown aarch64 variant `{v}` (supported: armv8a)"))
            }
            (
                TargetArch::Pi32v2,
                None | Some("r3") | Some("ac791n") | Some("wl82") | Some("fm1"),
            ) => Ok(Self::Pi32v2(Pi32v2Variant::R3)),
            (TargetArch::Pi32v2, Some(v)) => {
                Err(format!("unknown pi32v2 variant `{v}` (supported: r3)"))
            }
            (TargetArch::Wasm32, None | Some("mvp") | Some("wasm32")) => {
                Ok(Self::Wasm32(Wasm32Variant::Mvp))
            }
            (TargetArch::Wasm32, Some("simd128") | Some("simd")) => {
                Ok(Self::Wasm32(Wasm32Variant::Simd128))
            }
            (TargetArch::Wasm32, Some(v)) => Err(format!(
                "unknown wasm32 variant `{v}` (supported: mvp, simd128)"
            )),
        }
    }
}

/// Target address-model and layout constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataLayout {
    pub pointer_bytes: u16,
    pub slice_bytes: u16,
}

impl TargetArch {
    /// All supported target architectures. Used by exhaustive cross-target tests
    /// so newly added ISAs are automatically verified through [`crate::pipeline::prepare`].
    pub const ALL: &'static [TargetArch] = &[
        Self::Z80,
        Self::Mcs51,
        Self::Mos6502,
        Self::Wdc65816,
        Self::Spc700,
        Self::M68k,
        Self::I8086,
        Self::Arm,
        Self::Aarch64,
        Self::Pi32v2,
        Self::Wasm32,
    ];

    /// Parses a canonical target architecture name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "z80" => Some(Self::Z80),
            "mcs51" => Some(Self::Mcs51),
            "mos6502" | "6502" => Some(Self::Mos6502),
            "wdc65816" | "65816" | "65c816" => Some(Self::Wdc65816),
            "spc700" => Some(Self::Spc700),
            "m68k" | "68k" | "68000" | "mc68000" => Some(Self::M68k),
            "i8086" | "8086" | "x86_16" => Some(Self::I8086),
            "arm" | "arm_thumb" | "thumb" | "cortex_m" => Some(Self::Arm),
            "aarch64" | "arm64" => Some(Self::Aarch64),
            "pi32v2" => Some(Self::Pi32v2),
            "wasm32" | "wasm" => Some(Self::Wasm32),
            _ => None,
        }
    }

    /// Parses a target architecture name, returning an explicit deprecation diagnostic
    /// for removed legacy aliases (`"ch559"`, `"8051"`).
    pub fn parse_checked(name: &str) -> Result<Self, String> {
        match name {
            "z80" => Ok(Self::Z80),
            "mcs51" => Ok(Self::Mcs51),
            "mos6502" | "6502" => Ok(Self::Mos6502),
            "wdc65816" | "65816" | "65c816" => Ok(Self::Wdc65816),
            "spc700" => Ok(Self::Spc700),
            "m68k" | "68k" | "68000" | "mc68000" => Ok(Self::M68k),
            "i8086" | "8086" | "x86_16" => Ok(Self::I8086),
            "arm" | "arm_thumb" | "thumb" | "cortex_m" => Ok(Self::Arm),
            "aarch64" | "arm64" => Ok(Self::Aarch64),
            "pi32v2" => Ok(Self::Pi32v2),
            "wasm32" | "wasm" => Ok(Self::Wasm32),
            other => Err(format!(
                "unknown target architecture `{other}` (supported: z80, mcs51, mos6502, wdc65816, spc700, m68k, i8086, arm, aarch64, pi32v2, wasm32)"
            )),
        }
    }

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Z80 => "z80",
            Self::Mcs51 => "mcs51",
            Self::Mos6502 => "mos6502",
            Self::Wdc65816 => "wdc65816",
            Self::Spc700 => "spc700",
            Self::M68k => "m68k",
            Self::I8086 => "i8086",
            Self::Arm => "arm",
            Self::Aarch64 => "aarch64",
            Self::Pi32v2 => "pi32v2",
            Self::Wasm32 => "wasm32",
        }
    }

    /// Default `(disable, enable)` inline assembly instructions for critical sections.
    pub const fn default_interrupt_asm(self) -> (&'static str, &'static str) {
        match self {
            Self::Z80 | Self::Spc700 => ("di", "ei"),
            Self::Mcs51 => ("clr EA", "setb EA"),
            Self::Mos6502 | Self::Wdc65816 => ("sei", "cli"),
            Self::M68k => ("ori.w #$0700, sr", "andi.w #$F8FF, sr"),
            Self::I8086 => ("cli", "sti"),
            Self::Arm => ("cpsid i", "cpsie i"),
            Self::Aarch64 => ("msr daifset, #2", "msr daifclr, #2"),
            Self::Pi32v2 => ("cli", "csync\n\tsti"),
            Self::Wasm32 => ("nop", "nop"),
        }
    }

    pub const fn data_layout(self) -> DataLayout {
        match self {
            Self::Z80
            | Self::Mcs51
            | Self::Mos6502
            | Self::Wdc65816
            | Self::Spc700
            | Self::I8086 => DataLayout {
                pointer_bytes: 2,
                slice_bytes: 4,
            },
            Self::M68k | Self::Arm | Self::Pi32v2 | Self::Wasm32 => DataLayout {
                pointer_bytes: 4,
                slice_bytes: 8,
            },
            Self::Aarch64 => DataLayout {
                pointer_bytes: 8,
                slice_bytes: 16,
            },
        }
    }
}

/// Complete hardware target specification (`target <name> : <arch>[(<variant>)] { ... }`).
#[derive(Debug, Clone)]
pub struct TargetDef {
    pub name: String,
    pub arch: String,
    pub variant: Option<String>,
    pub spaces: Vec<SpaceDef>,
    pub stacks: Vec<SpaceDef>,
    pub bank_groups: Vec<BankGroupDef>,
    pub interrupt_controllers: Vec<IntCtrlDef>,
    pub overlay_slots: Vec<OverlaySlotDef>,
    pub on_swap_fn: Option<String>,
    pub reserved_regs: Vec<String>,
    pub allow_regs: Vec<String>,
}

impl TargetDef {
    /// Resolves `self.arch` and `self.variant` via [`TargetCpu::parse`], returning an error
    /// for deprecated aliases, unknown ISAs, or unknown variants.
    pub fn resolved_cpu(&self) -> Result<TargetCpu, String> {
        TargetCpu::parse(&self.arch, self.variant.as_deref())
    }

    /// Resolves `self.arch` (and validates `self.variant`), returning the [`TargetArch`].
    pub fn resolved_arch(&self) -> Result<TargetArch, String> {
        self.resolved_cpu().map(TargetCpu::arch)
    }

    pub fn data_layout(&self) -> DataLayout {
        self.resolved_arch()
            .unwrap_or(TargetArch::Z80)
            .data_layout()
    }
}

impl TargetDef {
    /// Returns all spaces and banked windows in deterministic 0-based ID order:
    /// `(name, start, end, is_bank)`.
    pub fn all_space_names(&self) -> Vec<(String, u32, u32, bool)> {
        let mut out = Vec::new();
        for s in &self.spaces {
            out.push((s.name.clone(), s.start, s.end, false));
        }
        for bg in &self.bank_groups {
            for b in &bg.banks {
                out.push((b.name.clone(), b.start as u32, b.end as u32, true));
            }
        }
        out
    }

    /// Resolves the 0-based `space_id` for a space or bank name.
    pub fn space_id(&self, name: &str) -> Option<u8> {
        self.all_space_names()
            .iter()
            .position(|(n, _, _, _)| n == name)
            .map(|i| i as u8)
    }
}
