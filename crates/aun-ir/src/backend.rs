//! Shared backend contract, target capabilities, and unified artifact/report types (`aun-ir::backend`).
//!
//! All 11 target backends implement [`TargetBackend`] and declare their CLI/format capabilities
//! exhaustively in [`TargetArch::spec`], allowing `aun-cli` and tooling to drive `build` and
//! `inspect` uniformly without target-specific option-carrier abuse or silent flag ignoring.

use crate::pipeline::PrepareOptions;
use crate::{IrProgram, TargetArch, Z80Variant};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

impl Z80Variant {
    /// `true` when this Z80-family CPU provides the alternate register set (`AF'`, `BC'`, `DE'`, `HL'`).
    pub const fn has_shadow_regs(self) -> bool {
        match self {
            Self::Z80 => true,
            Self::Sm83 => false,
        }
    }

    /// `true` when this Z80-family CPU provides index registers (`IX`, `IY`).
    pub const fn has_index_regs(self) -> bool {
        match self {
            Self::Z80 => true,
            Self::Sm83 => false,
        }
    }
}

/// Returns `true` if `reg` names a Z80 alternate accumulator/flags register (`AF'`, `A'`, `F'`).
pub fn is_z80_shadow_af(reg: &str) -> bool {
    matches!(reg.to_ascii_lowercase().as_str(), "af'" | "a'" | "f'")
}

/// Returns `true` if `reg` names a Z80 alternate general-purpose register
/// (`BC'`, `DE'`, `HL'`, `B'`, `C'`, `D'`, `E'`, `H'`, `L'`).
pub fn is_z80_shadow_gpr(reg: &str) -> bool {
    matches!(
        reg.to_ascii_lowercase().as_str(),
        "bc'" | "de'" | "hl'" | "b'" | "c'" | "d'" | "e'" | "h'" | "l'"
    )
}

/// Returns `true` if `reg` names any Z80 alternate/shadow register (`AF'`, `BC'`, `DE'`, `HL'`, or halves).
pub fn is_z80_shadow_reg(reg: &str) -> bool {
    is_z80_shadow_af(reg) || is_z80_shadow_gpr(reg)
}
use std::path::PathBuf;

/// Runtime safety-check toggles shared by all backends and [`PrepareOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckOptions {
    pub bounds: bool,
    pub transitions: bool,
    pub overflow: bool,
    pub bank: bool,
    pub asserts: bool,
    pub range: bool,
}

impl CheckOptions {
    pub const fn debug() -> Self {
        Self {
            bounds: true,
            transitions: true,
            overflow: true,
            bank: true,
            asserts: true,
            range: true,
        }
    }

    pub const fn release() -> Self {
        Self {
            bounds: false,
            transitions: false,
            overflow: false,
            bank: false,
            asserts: false,
            range: false,
        }
    }

    pub const fn for_release(release: bool) -> Self {
        if release {
            Self::release()
        } else {
            Self::debug()
        }
    }

    /// Parses a `--checks=<list>` comma-separated specification (e.g. `bounds,overflow` or `all`).
    pub fn apply_list(&mut self, list: &str) -> Result<(), String> {
        *self = Self::release();
        for item in list.split(',') {
            match item.trim() {
                "bounds" => self.bounds = true,
                "transition" => self.transitions = true,
                "overflow" => self.overflow = true,
                "bank" => self.bank = true,
                "assert" => self.asserts = true,
                "range" => self.range = true,
                "all" => *self = Self::debug(),
                "none" | "" => {}
                other => return Err(format!("unknown check category `{other}`")),
            }
        }
        Ok(())
    }

    pub fn to_prepare_options(self, release: bool) -> PrepareOptions {
        PrepareOptions::from_checks(
            release,
            self.overflow,
            self.bounds,
            self.transitions,
            self.bank,
            self.asserts,
            self.range,
        )
    }
}

/// Output artifact format selected via `--format <fmt>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputFormat {
    Bin,
    Sdasz80,
    Md,
    X,
    Com,
    DarwinS,
    ElfS,
    Wasm,
    WasmObj,
}

impl OutputFormat {
    pub fn parse(fmt: &str) -> Result<Self, String> {
        match fmt {
            "sdasz80" => Ok(Self::Sdasz80),
            "bin" => Ok(Self::Bin),
            "md" | "megadrive" | "genesis" => Ok(Self::Md),
            "x" | "x68k" | "human68k" => Ok(Self::X),
            "com" | "dos" => Ok(Self::Com),
            "darwin-s" | "macos-s" => Ok(Self::DarwinS),
            "elf-s" | "linux-s" => Ok(Self::ElfS),
            "wasm" => Ok(Self::Wasm),
            "wasm-o" | "wasm-obj" => Ok(Self::WasmObj),
            other => Err(format!(
                "unknown format `{other}` (expected `bin`, `sdasz80`, `md`, `x`, `com`, `darwin-s`, `elf-s`, `wasm`, or `wasm-o`)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bin => "bin",
            Self::Sdasz80 => "sdasz80",
            Self::Md => "md",
            Self::X => "x",
            Self::Com => "com",
            Self::DarwinS => "darwin-s",
            Self::ElfS => "elf-s",
            Self::Wasm => "wasm",
            Self::WasmObj => "wasm-o",
        }
    }
}

/// Static RAM base configuration (`--ram-base <addr|auto>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamBaseSetting {
    Fixed(u16),
    Auto,
}

/// How a linkable module's *Uchiguri* static state buffer is supplied at runtime
/// (shared across `aun-aarch64`, `aun-pi32v2`, and `aun-wasm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateModel {
    /// Default: static `.data`/`.bss` (or linear-memory) buffer; exported `pub fn`s keep exact signatures.
    #[default]
    StaticBss,
    /// Multi-instance / reentrant: caller passes `void *ctx` as the first argument;
    /// module exports `aun_state_init(void *ctx)`.
    Context,
}

/// User-declared stack contracts (from `#[stack(N)]` on `extern "asm"` or
/// `[stack.externs]` / `[stack.indirect]` in `aun.toml`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StackContract {
    /// Entries allowed to hand off to a fresh stack without returning.
    pub noreturn_switches: BTreeSet<String>,
    /// Declared max stack bytes (excluding caller's 2-byte CALL return address)
    /// for out-of-image symbols, normalized absolute addresses (e.g. `"0xC000"`),
    /// or external startup modules (e.g. `"<startup:crt0.s>"` or `"crt0.s"`).
    pub extern_bytes: BTreeMap<String, u16>,
    /// Declared max stack bytes for indirect dispatch inside a given function symbol.
    pub indirect_max_bytes: BTreeMap<String, u16>,
    /// Declared complete target set for indirect dispatch inside a given function symbol.
    pub indirect_targets: BTreeMap<String, Vec<String>>,
}

impl StackContract {
    pub fn is_empty(&self) -> bool {
        self.noreturn_switches.is_empty()
            && self.extern_bytes.is_empty()
            && self.indirect_max_bytes.is_empty()
            && self.indirect_targets.is_empty()
    }
}

/// Pre-loaded external assembly source linked alongside compiled Aun IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalAsmSource {
    pub name: String,
    pub source: String,
    pub owner_state: Option<String>,
    pub is_startup: bool,
}

/// Target-independent build configuration passed to [`TargetBackend::build`].
#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub release: bool,
    pub checks: CheckOptions,
    /// `None` selects [`TargetSpec::default_format`]; `Some(fmt)` enforces support on the target.
    pub output_format: Option<OutputFormat>,
    /// Base filename stem for generated outputs (e.g. `"main"` -> `main.bin`, `main.sym`).
    pub stem: String,
    /// Display output directory used when formatting human-readable summary paths.
    pub display_out_dir: Option<PathBuf>,
    /// Primary source path (used for symbol/manifest panic-site attribution).
    pub source_path: Option<String>,
    /// Primary source text (used for panic-site `line:col` attribution).
    pub source_text: Option<String>,
    pub code_origin: Option<u16>,
    pub ram_base: Option<RamBaseSetting>,
    pub external_asms: Vec<ExternalAsmSource>,
    /// `true` if external assembly include directories (`-I`) were explicitly supplied.
    pub has_asm_include_dirs: bool,
    pub overlay_load_align: Option<u16>,
    pub overlay_main_reserve: Option<usize>,
    /// `Some(true)` for `--pack-effort=max`, `Some(false)` for `--pack-effort=fast`, `None` default.
    pub max_pack_effort: Option<bool>,
    pub symbol_prefix: Option<String>,
    pub no_startup: bool,
    pub no_shadow_regs: bool,
    /// Temporary: no function falls back to direct codegen (`--vmir-only`, Z80).
    pub vmir_only: bool,
    pub stack_contract: StackContract,
    pub memory_report: bool,
    pub memory_report_full: bool,
    pub context_mode: bool,
    pub sram_section: Option<String>,
    pub disk_cache_dir: Option<PathBuf>,
}

impl BuildOptions {
    pub fn debug(stem: impl Into<String>) -> Self {
        Self {
            release: false,
            checks: CheckOptions::debug(),
            output_format: None,
            stem: stem.into(),
            display_out_dir: None,
            source_path: None,
            source_text: None,
            code_origin: None,
            ram_base: None,
            external_asms: Vec::new(),
            has_asm_include_dirs: false,
            overlay_load_align: None,
            overlay_main_reserve: None,
            max_pack_effort: None,
            symbol_prefix: None,
            no_startup: false,
            no_shadow_regs: false,
            vmir_only: false,
            stack_contract: StackContract::default(),
            memory_report: false,
            memory_report_full: false,
            context_mode: false,
            sram_section: None,
            disk_cache_dir: None,
        }
    }

    pub fn release(stem: impl Into<String>) -> Self {
        Self {
            release: true,
            checks: CheckOptions::release(),
            ..Self::debug(stem)
        }
    }
}

/// Single output file produced by [`TargetBackend::build`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedFile {
    /// Relative filename inside the build output directory.
    pub filename: String,
    pub contents: Vec<u8>,
    /// Optional human-readable label printed in `aun build` output (e.g. `"bin"`, `"asm"`).
    pub display_label: Option<String>,
}

impl EmittedFile {
    pub fn new(
        filename: impl Into<String>,
        contents: impl Into<Vec<u8>>,
        display_label: Option<&str>,
    ) -> Self {
        Self {
            filename: filename.into(),
            contents: contents.into(),
            display_label: display_label.map(str::to_string),
        }
    }
}

/// Unified build output returned by [`TargetBackend::build`].
#[derive(Debug, Clone, Default)]
pub struct BuildArtifacts {
    pub files: Vec<EmittedFile>,
    pub summary: String,
    pub warnings: Vec<String>,
    /// Optional diagnostic report (e.g. `--memory-report`) printed before checking `budget_errors`.
    pub report: Option<String>,
    /// Budget overflow errors reported after printing `report`. When non-empty, the build fails.
    pub budget_errors: Vec<String>,
}

/// Target-independent inspection options passed to [`TargetBackend::inspect`].
#[derive(Debug, Clone)]
pub struct InspectOptions {
    pub release: bool,
    pub source_path: String,
    pub tstates_fn: Option<String>,
}

/// Unified inspection output returned by [`TargetBackend::inspect`].
#[derive(Debug, Clone)]
pub struct InspectReport {
    pub text: String,
}

/// Declarative per-ISA CLI/output capability specification.
///
/// Defined via an exhaustive `match` in [`TargetArch::spec`] so adding a new [`TargetArch`]
/// forces declaring its supported formats and CLI flags explicitly at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetSpec {
    pub arch: TargetArch,
    pub default_format: OutputFormat,
    pub supported_formats: &'static [OutputFormat],
    pub supports_code_origin: bool,
    pub supports_ram_base: bool,
    pub supports_external_asm: bool,
    pub supports_overlay_pack_opts: bool,
    pub supports_symbol_prefix: bool,
    pub supports_no_startup: bool,
    pub supports_no_shadow_regs: bool,
    pub supports_stack_contract: bool,
    pub supports_memory_report: bool,
    pub supports_context_mode: bool,
    pub supports_sram_section: bool,
    pub supports_inspect_tstates: bool,
    pub sym_addr_hex_width: usize,
}

impl TargetSpec {
    /// Validates target-specific options in `opts` and resolves the effective [`OutputFormat`].
    pub fn validate_build_options(&self, opts: &BuildOptions) -> Result<OutputFormat, String> {
        let arch_name = self.arch.canonical_name();
        let effective_format = match opts.output_format {
            None => self.default_format,
            Some(fmt) => {
                if !self.supported_formats.contains(&fmt) {
                    let supported: Vec<&str> =
                        self.supported_formats.iter().map(|f| f.as_str()).collect();
                    return Err(format!(
                        "unsupported `--format {}` for target `{arch_name}` (supported: {})",
                        fmt.as_str(),
                        supported.join(", ")
                    ));
                }
                fmt
            }
        };

        if opts.code_origin.is_some() && !self.supports_code_origin {
            return Err(format!(
                "`--code-origin` is not supported for target `{arch_name}` (supported targets: z80, mcs51, mos6502, wdc65816, spc700, m68k, i8086)"
            ));
        }
        if opts.ram_base.is_some() && !self.supports_ram_base {
            return Err(format!(
                "`--ram-base` is only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if (!opts.external_asms.is_empty() || opts.has_asm_include_dirs)
            && !self.supports_external_asm
        {
            return Err(format!(
                "external `.s` assembly inputs (`--asm` / `--startup-asm` / `-I`) are only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if effective_format == OutputFormat::Sdasz80 && !opts.external_asms.is_empty() {
            return Err(
                "external .s inputs are only supported with --format bin (for --format sdasz80, link .rel files with sdldz80)"
                    .to_string(),
            );
        }
        if (opts.overlay_load_align.is_some()
            || opts.overlay_main_reserve.is_some()
            || opts.max_pack_effort.is_some())
            && !self.supports_overlay_pack_opts
        {
            return Err(format!(
                "overlay packing flags (`--overlay-load-align` / `--overlay-main-reserve` / `--pack-effort`) are only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if opts.symbol_prefix.is_some() && !self.supports_symbol_prefix {
            return Err(format!(
                "`--symbol-prefix` is only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if opts.no_startup && !self.supports_no_startup {
            return Err(format!(
                "`--no-startup` is only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if opts.no_shadow_regs && !self.supports_no_shadow_regs {
            return Err(format!(
                "`--no-shadow-regs` is only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if opts.vmir_only && !self.supports_no_shadow_regs {
            return Err(format!(
                "`--vmir-only` is only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if !opts.stack_contract.is_empty() && !self.supports_stack_contract {
            return Err(format!(
                "`[stack]` contracts in `aun.toml` are only supported for target `z80` (current target: `{arch_name}`)"
            ));
        }
        if (opts.memory_report || opts.memory_report_full) && !self.supports_memory_report {
            return Err(format!(
                "`--memory-report` is only supported for targets `z80` and `mcs51` (current target: `{arch_name}`)"
            ));
        }
        if (opts.memory_report || opts.memory_report_full)
            && effective_format == OutputFormat::Sdasz80
        {
            return Err(
                "`--memory-report` is only supported with `--format bin` on target `z80`"
                    .to_string(),
            );
        }
        if opts.context_mode && !self.supports_context_mode {
            return Err(format!(
                "`--context` is only supported for targets `aarch64`, `pi32v2`, and `wasm32` (current target: `{arch_name}`)"
            ));
        }
        if opts.sram_section.is_some() && !self.supports_sram_section {
            return Err(format!(
                "`--sram-section` is only supported for target `pi32v2` (current target: `{arch_name}`)"
            ));
        }

        Ok(effective_format)
    }

    /// Validates target-specific options for `aun inspect`.
    pub fn validate_inspect_options(&self, opts: &InspectOptions) -> Result<(), String> {
        if opts.tstates_fn.is_some() && !self.supports_inspect_tstates {
            return Err(format!(
                "`--tstates` is only supported for targets `z80` and `mcs51` (current target: `{}`)",
                self.arch.canonical_name()
            ));
        }
        Ok(())
    }
}

static SPEC_Z80: TargetSpec = TargetSpec {
    arch: TargetArch::Z80,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin, OutputFormat::Sdasz80],
    supports_code_origin: true,
    supports_ram_base: true,
    supports_external_asm: true,
    supports_overlay_pack_opts: true,
    supports_symbol_prefix: true,
    supports_no_startup: true,
    supports_no_shadow_regs: true,
    supports_stack_contract: true,
    supports_memory_report: true,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: true,
    sym_addr_hex_width: 4,
};

static SPEC_MCS51: TargetSpec = TargetSpec {
    arch: TargetArch::Mcs51,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin],
    supports_code_origin: true,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: true,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: true,
    sym_addr_hex_width: 4,
};

static SPEC_MOS6502: TargetSpec = TargetSpec {
    arch: TargetArch::Mos6502,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin],
    supports_code_origin: true,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 4,
};

static SPEC_WDC65816: TargetSpec = TargetSpec {
    arch: TargetArch::Wdc65816,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin],
    supports_code_origin: true,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 4,
};

static SPEC_SPC700: TargetSpec = TargetSpec {
    arch: TargetArch::Spc700,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin],
    supports_code_origin: true,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 4,
};

static SPEC_M68K: TargetSpec = TargetSpec {
    arch: TargetArch::M68k,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin, OutputFormat::Md, OutputFormat::X],
    supports_code_origin: true,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 6,
};

static SPEC_I8086: TargetSpec = TargetSpec {
    arch: TargetArch::I8086,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin, OutputFormat::Com],
    supports_code_origin: true,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 4,
};

static SPEC_ARM: TargetSpec = TargetSpec {
    arch: TargetArch::Arm,
    default_format: OutputFormat::Bin,
    supported_formats: &[OutputFormat::Bin],
    supports_code_origin: false,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: false,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 8,
};

static SPEC_AARCH64: TargetSpec = TargetSpec {
    arch: TargetArch::Aarch64,
    default_format: OutputFormat::DarwinS,
    supported_formats: &[OutputFormat::DarwinS, OutputFormat::ElfS],
    supports_code_origin: false,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: true,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 8,
};

static SPEC_PI32V2: TargetSpec = TargetSpec {
    arch: TargetArch::Pi32v2,
    default_format: OutputFormat::ElfS,
    supported_formats: &[OutputFormat::ElfS],
    supports_code_origin: false,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: true,
    supports_sram_section: true,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 8,
};

static SPEC_WASM32: TargetSpec = TargetSpec {
    arch: TargetArch::Wasm32,
    default_format: OutputFormat::Wasm,
    supported_formats: &[OutputFormat::Wasm, OutputFormat::WasmObj],
    supports_code_origin: false,
    supports_ram_base: false,
    supports_external_asm: false,
    supports_overlay_pack_opts: false,
    supports_symbol_prefix: false,
    supports_no_startup: false,
    supports_no_shadow_regs: false,
    supports_stack_contract: false,
    supports_memory_report: false,
    supports_context_mode: true,
    supports_sram_section: false,
    supports_inspect_tstates: false,
    sym_addr_hex_width: 8,
};

impl TargetArch {
    /// Returns the declarative capability specification for this target architecture.
    ///
    /// **Do not add wildcard arms (`_ =>`) here**: every ISA must declare its supported
    /// formats and CLI options explicitly.
    pub const fn spec(self) -> &'static TargetSpec {
        match self {
            Self::Z80 => &SPEC_Z80,
            Self::Mcs51 => &SPEC_MCS51,
            Self::Mos6502 => &SPEC_MOS6502,
            Self::Wdc65816 => &SPEC_WDC65816,
            Self::Spc700 => &SPEC_SPC700,
            Self::M68k => &SPEC_M68K,
            Self::I8086 => &SPEC_I8086,
            Self::Arm => &SPEC_ARM,
            Self::Aarch64 => &SPEC_AARCH64,
            Self::Pi32v2 => &SPEC_PI32V2,
            Self::Wasm32 => &SPEC_WASM32,
        }
    }

    /// Standard or vendor-assigned ELF `e_machine` value for this target architecture.
    pub const fn elf_machine(self) -> u16 {
        match self {
            Self::Z80 => 220,      // EM_Z80
            Self::Mcs51 => 165,    // EM_8051
            Self::Mos6502 => 257,  // EM_6502
            Self::Wdc65816 => 258, // EM_65816
            Self::Spc700 => 259,   // EM_SPC700
            Self::M68k => 4,       // EM_68K
            Self::I8086 => 3,      // EM_386
            Self::Arm => 40,       // EM_ARM
            Self::Aarch64 => 183,  // EM_AARCH64
            Self::Pi32v2 => 0x5032,
            Self::Wasm32 => 0x4157,
        }
    }

    /// Decodes an ELF `e_machine` code back into a [`TargetArch`].
    pub const fn from_elf_machine(e_machine: u16) -> Option<Self> {
        match e_machine {
            220 => Some(Self::Z80),
            165 => Some(Self::Mcs51),
            257 => Some(Self::Mos6502),
            258 => Some(Self::Wdc65816),
            259 => Some(Self::Spc700),
            4 => Some(Self::M68k),
            3 => Some(Self::I8086),
            40 => Some(Self::Arm),
            183 => Some(Self::Aarch64),
            0x5032 => Some(Self::Pi32v2),
            0x4157 => Some(Self::Wasm32),
            _ => None,
        }
    }

    /// Returns `true` for big-endian target architectures.
    pub const fn is_big_endian(self) -> bool {
        match self {
            Self::M68k => true,
            Self::Z80
            | Self::Mcs51
            | Self::Mos6502
            | Self::Wdc65816
            | Self::Spc700
            | Self::I8086
            | Self::Arm
            | Self::Aarch64
            | Self::Pi32v2
            | Self::Wasm32 => false,
        }
    }

    /// Declarative inline-assembly call/jump syntax used by [`crate::call_graph`] when
    /// scanning `asm!` templates and `#[naked]` bodies for interprocedural call edges.
    pub const fn asm_call_syntax(self) -> &'static AsmCallSyntax {
        match self {
            Self::Z80 => &ASM_SYNTAX_Z80,
            Self::Mcs51 => &ASM_SYNTAX_MCS51,
            Self::Mos6502 => &ASM_SYNTAX_MOS6502,
            Self::Wdc65816 => &ASM_SYNTAX_WDC65816,
            Self::Spc700 => &ASM_SYNTAX_SPC700,
            Self::M68k => &ASM_SYNTAX_M68K,
            Self::I8086 => &ASM_SYNTAX_I8086,
            Self::Arm => &ASM_SYNTAX_ARM,
            Self::Aarch64 => &ASM_SYNTAX_AARCH64,
            Self::Pi32v2 => &ASM_SYNTAX_PI32V2,
            Self::Wasm32 => &ASM_SYNTAX_WASM32,
        }
    }
}

/// Per-ISA inline-assembly control-transfer syntax used by call-graph scanning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsmCallSyntax {
    /// Trap / software-interrupt mnemonics whose target is unknown (e.g. `rst`, `svc`, `int`).
    pub unknown_branch_mnems: &'static [&'static str],
    /// Direct call/jump mnemonics whose final operand may reference a function symbol.
    pub call_or_jump_mnems: &'static [&'static str],
    /// Short local-branch mnemonics where unresolved non-function labels are local (not unknown).
    pub local_branch_mnems: &'static [&'static str],
    /// Indirect branch/call mnemonics (e.g. `blx`, `bx`, `blr`, `br`, `call_indirect`).
    pub indirect_branch_mnems: &'static [&'static str],
    /// Indirect operand spellings that mark a `call_or_jump_mnems` instruction as indirect.
    pub indirect_operands: &'static [&'static str],
    /// Return register excluded from indirect call detection on `bx`/`br` (e.g. `Some("lr")`).
    pub indirect_return_reg: Option<&'static str>,
    /// Treat parenthesized branch targets (e.g. `jmp ($1234)`) as indirect transfers.
    pub paren_indirect_target: bool,
}

static ASM_SYNTAX_Z80: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["rst"],
    call_or_jump_mnems: &["call", "jp", "jr"],
    local_branch_mnems: &["jr"],
    indirect_branch_mnems: &[],
    indirect_operands: &["(hl)", "(ix)", "(iy)"],
    indirect_return_reg: None,
    paren_indirect_target: false,
};

static ASM_SYNTAX_MCS51: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &[],
    call_or_jump_mnems: &["lcall", "acall", "ljmp", "ajmp", "sjmp"],
    local_branch_mnems: &["sjmp"],
    indirect_branch_mnems: &[],
    indirect_operands: &["@a+dptr"],
    indirect_return_reg: None,
    paren_indirect_target: false,
};

static ASM_SYNTAX_MOS6502: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["brk"],
    call_or_jump_mnems: &["jsr", "jmp"],
    local_branch_mnems: &[],
    indirect_branch_mnems: &[],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: true,
};

static ASM_SYNTAX_WDC65816: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["brk", "cop"],
    call_or_jump_mnems: &["jsr", "jsl", "jmp", "jml", "bra", "brl"],
    local_branch_mnems: &["bra", "brl"],
    indirect_branch_mnems: &[],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: true,
};

static ASM_SYNTAX_SPC700: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["brk", "tcall", "pcall"],
    call_or_jump_mnems: &["call", "jmp", "bra"],
    local_branch_mnems: &["bra"],
    indirect_branch_mnems: &[],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: true,
};

static ASM_SYNTAX_M68K: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["trap"],
    call_or_jump_mnems: &[
        "jsr", "bsr", "bsr.s", "bsr.w", "jmp", "bra", "bra.s", "bra.w",
    ],
    local_branch_mnems: &["bra", "bra.s", "bra.w"],
    indirect_branch_mnems: &[],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: true,
};

static ASM_SYNTAX_I8086: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["int", "into"],
    call_or_jump_mnems: &["call", "jmp"],
    local_branch_mnems: &[],
    indirect_branch_mnems: &[],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: false,
};

static ASM_SYNTAX_ARM: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["svc", "bkpt"],
    call_or_jump_mnems: &["bl", "b", "b.w"],
    local_branch_mnems: &[],
    indirect_branch_mnems: &["blx", "bx"],
    indirect_operands: &[],
    indirect_return_reg: Some("lr"),
    paren_indirect_target: false,
};

static ASM_SYNTAX_AARCH64: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["svc", "brk"],
    call_or_jump_mnems: &["bl", "b"],
    local_branch_mnems: &[],
    indirect_branch_mnems: &["blr", "br"],
    indirect_operands: &[],
    indirect_return_reg: Some("x30"),
    paren_indirect_target: false,
};

static ASM_SYNTAX_PI32V2: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &["swi"],
    call_or_jump_mnems: &["call", "goto"],
    local_branch_mnems: &[],
    indirect_branch_mnems: &[],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: false,
};

static ASM_SYNTAX_WASM32: AsmCallSyntax = AsmCallSyntax {
    unknown_branch_mnems: &[],
    call_or_jump_mnems: &["call"],
    local_branch_mnems: &[],
    indirect_branch_mnems: &["call_indirect"],
    indirect_operands: &[],
    indirect_return_reg: None,
    paren_indirect_target: false,
};

impl IrProgram {
    /// Resolves this program's target architecture, defaulting to [`TargetArch::Z80`] when no
    /// explicit `target` block is attached (e.g. synthetic unit-test IR).
    pub fn target_arch(&self) -> TargetArch {
        self.target
            .as_ref()
            .and_then(|t| t.resolved_arch().ok())
            .unwrap_or(TargetArch::Z80)
    }
}

/// Uniform backend entrypoint implemented by all 11 ISA crates.
pub trait TargetBackend: Sync {
    fn arch(&self) -> TargetArch;

    fn spec(&self) -> &'static TargetSpec {
        self.arch().spec()
    }

    fn build(&self, program: &mut IrProgram, opts: &BuildOptions)
    -> Result<BuildArtifacts, String>;

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String>;
}

/// Formats a sorted plain-text `.sym` table (`<ADDR> <name>\n`) shared across backends.
pub fn format_plain_sym_table<'a>(
    symbols: impl IntoIterator<Item = (&'a str, u32)>,
    hex_width: usize,
) -> String {
    let mut entries: Vec<(&'a str, u32)> = symbols.into_iter().collect();
    entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
    let mut out = String::new();
    for (name, addr) in entries {
        let _ = writeln!(out, "{addr:0hex_width$X} {name}");
    }
    out
}

/// Converts a byte offset in `src` to 1-based `(line, col)`.
pub fn offset_to_line_col(src: &str, byte_offset: u32) -> (usize, usize) {
    let clamped = (byte_offset as usize).min(src.len());
    let prefix = &src[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = prefix
        .rfind('\n')
        .map(|nl| clamped - nl)
        .unwrap_or(clamped + 1);
    (line, col)
}

/// Escapes a string for JSON string literals.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Formats `#[export_asm_layout]` equates into an assembly `.layout.inc` include file.
pub fn format_layout_inc(equates: &[(String, u16)]) -> String {
    let mut out = String::from("; Generated by aun build (#[export_asm_layout])\n");
    for (name, val) in equates {
        let _ = writeln!(out, "{name} = 0x{val:04X}");
    }
    out
}

/// Converts little-endian initializer bytes produced by `aun-front` into big-endian
/// target byte order according to `ty` and `program.data_layout()`.
///
/// Packed BCD (`IrType::Bcd`) is always LSB-first byte-addressed in Aun IR regardless
/// of target scalar endianness and is therefore preserved verbatim.
pub fn to_big_endian_init_bytes(
    program: &IrProgram,
    ty: &crate::IrType,
    le_bytes: &[u8],
) -> Vec<u8> {
    use crate::IrType;
    let sz = program.type_size_u32(ty) as usize;
    let mut raw = vec![0u8; sz];
    let n = le_bytes.len().min(sz);
    raw[..n].copy_from_slice(&le_bytes[..n]);
    let ptr_bytes = program.data_layout().pointer_bytes as usize;
    match ty {
        IrType::Int(i) | IrType::Enum { repr: i, .. } | IrType::Fixed { base: i, .. } => {
            let b = i.byte_size() as usize;
            if b > 1 && b <= raw.len() {
                raw[..b].reverse();
            }
            raw
        }
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => {
            if ptr_bytes > 1 && ptr_bytes <= raw.len() {
                raw[..ptr_bytes].reverse();
            }
            raw
        }
        IrType::Slice { .. } | IrType::ConstSlice(_) => {
            if ptr_bytes > 1 && ptr_bytes * 2 <= raw.len() {
                raw[..ptr_bytes].reverse();
                raw[ptr_bytes..ptr_bytes * 2].reverse();
            }
            raw
        }
        IrType::Bcd { .. } => raw,
        IrType::Array { elem, len } => {
            let esz = program.type_size_u32(elem) as usize;
            if esz == 0 {
                return raw;
            }
            let mut out = Vec::with_capacity(sz);
            for i in 0..(*len as usize) {
                let slice = raw.get(i * esz..(i + 1) * esz).unwrap_or(&[]);
                out.extend_from_slice(&to_big_endian_init_bytes(program, elem, slice));
            }
            out
        }
        IrType::Struct(sid) => {
            if let Some(sdef) = program.structs.get(*sid as usize) {
                let mut out = raw.clone();
                for (_, fty, foff) in &sdef.fields {
                    let off = *foff as usize;
                    let fsz = program.type_size_u32(fty) as usize;
                    if off + fsz <= raw.len() {
                        let converted =
                            to_big_endian_init_bytes(program, fty, &raw[off..off + fsz]);
                        out[off..off + fsz].copy_from_slice(&converted);
                    }
                }
                out
            } else {
                raw
            }
        }
        _ => raw,
    }
}

/// Encodes canonical little-endian `aun-front` initializer bytes into the target's
/// native byte order (little-endian for all targets except `TargetArch::M68k`).
pub fn encode_target_init_bytes(
    program: &IrProgram,
    ty: &crate::IrType,
    le_bytes: &[u8],
) -> Vec<u8> {
    let arch = program
        .target
        .as_ref()
        .and_then(|t| t.resolved_arch().ok())
        .unwrap_or(TargetArch::Z80);
    if arch.is_big_endian() {
        to_big_endian_init_bytes(program, ty, le_bytes)
    } else {
        let sz = program.type_size_u32(ty) as usize;
        let mut raw = vec![0u8; sz];
        let n = le_bytes.len().min(sz);
        raw[..n].copy_from_slice(&le_bytes[..n]);
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_target_arch_spec_is_self_consistent() {
        for &arch in TargetArch::ALL {
            let spec = arch.spec();
            assert_eq!(spec.arch, arch);
            assert!(
                spec.supported_formats.contains(&spec.default_format),
                "{arch:?} default format must be in supported_formats"
            );
            let opts = BuildOptions::release("test");
            assert_eq!(
                spec.validate_build_options(&opts),
                Ok(spec.default_format),
                "default BuildOptions must validate for {arch:?}"
            );
        }
    }

    #[test]
    fn validate_build_options_rejects_unsupported_target_flags() {
        let mut arm_opts = BuildOptions::release("app");
        arm_opts.ram_base = Some(RamBaseSetting::Fixed(0xC000));
        let err = TargetArch::Arm
            .spec()
            .validate_build_options(&arm_opts)
            .unwrap_err();
        assert!(err.contains("--ram-base") && err.contains("arm"), "{err}");

        let mut z80_ctx = BuildOptions::release("app");
        z80_ctx.context_mode = true;
        let err = TargetArch::Z80
            .spec()
            .validate_build_options(&z80_ctx)
            .unwrap_err();
        assert!(err.contains("--context") && err.contains("z80"), "{err}");

        let mut a64_fmt = BuildOptions::release("app");
        a64_fmt.output_format = Some(OutputFormat::Sdasz80);
        let err = TargetArch::Aarch64
            .spec()
            .validate_build_options(&a64_fmt)
            .unwrap_err();
        assert!(err.contains("sdasz80") && err.contains("aarch64"), "{err}");

        let mut z80_sdas_report = BuildOptions::release("app");
        z80_sdas_report.output_format = Some(OutputFormat::Sdasz80);
        z80_sdas_report.memory_report = true;
        assert!(
            TargetArch::Z80
                .spec()
                .validate_build_options(&z80_sdas_report)
                .is_err()
        );

        let inspect_arm_tstates = InspectOptions {
            release: true,
            source_path: "app.aun".into(),
            tstates_fn: Some("main".into()),
        };
        assert!(
            TargetArch::Arm
                .spec()
                .validate_inspect_options(&inspect_arm_tstates)
                .is_err()
        );
        assert!(
            TargetArch::Z80
                .spec()
                .validate_inspect_options(&inspect_arm_tstates)
                .is_ok()
        );
        assert!(
            TargetArch::Mcs51
                .spec()
                .validate_inspect_options(&inspect_arm_tstates)
                .is_ok()
        );

        // `--no-shadow-regs` is Z80-only
        let mut z80_no_shadow = BuildOptions::release("app");
        z80_no_shadow.no_shadow_regs = true;
        assert!(
            TargetArch::Z80
                .spec()
                .validate_build_options(&z80_no_shadow)
                .is_ok()
        );
        let err = TargetArch::Arm
            .spec()
            .validate_build_options(&z80_no_shadow)
            .unwrap_err();
        assert!(
            err.contains("--no-shadow-regs") && err.contains("arm"),
            "{err}"
        );
    }

    #[test]
    fn z80_variant_sm83_and_shadow_reg_helpers() {
        assert_eq!(
            crate::TargetCpu::parse("z80", Some("sm83")),
            Ok(crate::TargetCpu::Z80(Z80Variant::Sm83))
        );
        assert_eq!(
            crate::TargetCpu::Z80(Z80Variant::Sm83).canonical_variant(),
            "sm83"
        );
        assert!(Z80Variant::Z80.has_shadow_regs());
        assert!(Z80Variant::Z80.has_index_regs());
        assert!(!Z80Variant::Sm83.has_shadow_regs());
        assert!(!Z80Variant::Sm83.has_index_regs());

        assert!(is_z80_shadow_af("AF'"));
        assert!(is_z80_shadow_af("a'"));
        assert!(is_z80_shadow_gpr("BC'"));
        assert!(is_z80_shadow_gpr("hl'"));
        assert!(is_z80_shadow_reg("DE'"));
        assert!(!is_z80_shadow_reg("AF"));
        assert!(!is_z80_shadow_reg("HL"));
    }

    #[test]
    fn format_plain_sym_table_sorts_by_address_then_name() {
        let out = format_plain_sym_table([("z", 0x100), ("a", 0x100), ("init", 0x0)], 4);
        assert_eq!(out, "0000 init\n0100 a\n0100 z\n");
    }

    #[test]
    fn elf_machine_roundtrip_and_uniqueness_across_all_targets() {
        let mut seen = BTreeSet::new();
        for &arch in TargetArch::ALL {
            let code = arch.elf_machine();
            assert!(
                seen.insert(code),
                "duplicate ELF e_machine 0x{code:X} for {arch:?}"
            );
            assert_eq!(TargetArch::from_elf_machine(code), Some(arch));
            assert_eq!(arch.is_big_endian(), arch == TargetArch::M68k);
        }
    }
}
