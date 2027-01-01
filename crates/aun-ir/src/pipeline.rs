//! Unified, type-enforced middle-end MIR preparation pipeline (`aun-ir::pipeline`).
//!
//! Backends accept [`PreparedIr`] (whose fields are private to this module) rather than a raw
//! `&IrProgram` for layout and codegen, ensuring at compile time that every ISA — including
//! newly added ones — runs through the full shared MIR optimization, check-lowering, loop-opt,
//! ISR-splitting, and verification pipeline.
//!
//! **IR-First Policy (see `AGENTS.md`)**: Target-independent optimizations belong here in
//! `aun-ir` (parameterized via [`TargetOptProfile`] with portable fallback lowering when needed),
//! not in backend `peephole*.rs` passes.

use crate::loop_opt::LoopOptPolicy;
use crate::opt::OptConfig;
use crate::*;
use std::collections::HashSet;
use std::ops::Deref;

/// Strategy for lowering short diamond branches into `IrInst::Select`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectFormMode {
    /// Form selects directly without re-promoting destroyed slots to SSA.
    Basic,
    /// Re-promote slots to SSA around select formation so multi-branch selects fold cleanly.
    SsaRepromote {
        /// Preserve local load rematerialization behavior from `OptConfig`.
        use_opt_remat: bool,
        /// Allow promoting constant-only branches into selects.
        promote_consts: bool,
    },
}

/// Strategy for scalar expression scheduling after loop optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarScheduleMode {
    None,
    /// Sink product chains, hoist butterfly pairs, and share cubic differences (32-bit DSP/ARM).
    ProductAndButterfly,
    /// Split loop shadows, fold sign decrements, and sink scalar temps.
    LoopShadowAndSink,
}

/// Maximum integer byte width per bit-counting intrinsic natively lowered by a backend
/// (`0` = unsupported; `1` = `u8`; `2` = `u8`/`u16`; `4` = `u8`/`u16`/`u32`).
/// Unsupported `(op, src_ty)` pairs are lowered to portable MIR loops in [`prepare`] (#963).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeBitCountSupport {
    pub ctz_max_bytes: u8,
    pub clz_max_bytes: u8,
    pub popcnt_max_bytes: u8,
}

impl NativeBitCountSupport {
    pub const NONE: Self = Self {
        ctz_max_bytes: 0,
        clz_max_bytes: 0,
        popcnt_max_bytes: 0,
    };

    pub const fn supports(self, op: crate::BitCountOp, ty: crate::IntType) -> bool {
        let sz = ty.byte_size() as u8;
        let max = match op {
            crate::BitCountOp::Ctz => self.ctz_max_bytes,
            crate::BitCountOp::Clz => self.clz_max_bytes,
            crate::BitCountOp::Popcnt => self.popcnt_max_bytes,
        };
        sz <= max
    }
}

/// Declarative per-ISA middle-end optimization profile.
///
/// Defined via an exhaustive `match` in [`TargetArch::opt_profile`] so adding a new
/// [`TargetArch`] variant requires explicitly choosing every target policy knob at
/// compile time rather than accidentally inheriting another ISA's defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetOptProfile {
    pub opt_config: OptConfig,
    pub loop_opt: LoopOptPolicy,
    /// `true` if the backend lowers packed BCD ops directly to hardware BCD instructions
    /// (e.g. Z80 `DAA`/`RLD`/`RRD`). When `false`, [`prepare`] runs `bcd::lower_portable`.
    pub has_hw_bcd: bool,
    /// `true` if the backend natively lowers `ArithMode::Saturating` ops in codegen.
    /// When `false`, [`prepare`] runs `saturating::lower_saturating_ops` before MIR opt.
    pub has_native_saturating: bool,
    /// The [`IrInst::AddCarry`] steps the backend lowers natively. [`prepare`] runs
    /// `add_carry::lower_portable` on all others before MIR opt.
    pub native_add_carry: crate::add_carry::NativeAddCarry,
    /// `true` if the backend lowers `StateTransition` with its hooks, payload, and state statics.
    /// When `false`, [`prepare`] expands all but the tag write (and overlay loads) in MIR.
    pub has_native_transitions: bool,
    /// When `!has_hw_bcd`, lower portable BCD before `optimize_program_with_config` (preserves
    /// MCS-51's existing inlining/XData folding behavior). Otherwise lowers after MIR opt + cleanup.
    pub lower_bcd_before_opt: bool,
    /// Split 4-byte slice parameters into `(ptr, len)` scalar parameters.
    pub split_slice_params: bool,
    /// Clone non-recursive `#[reentrant]` helpers shared between `main` and ISRs for static
    /// *Uchiguri* RAM frame isolation.
    pub uses_uchiguri_static_frames: bool,
    /// Disable MIR function inlining in debug (`!opts.release`) builds.
    pub disable_inlining_in_debug: bool,
    /// Run `eliminate_dead_whole_program_bin` by default when `PrepareOptions::whole_program_bin_dce`
    /// is not explicitly overridden.
    pub default_whole_program_bin_dce: bool,
    /// Only items explicitly marked with `#[export]` / `#[export("...")]` (plus `main`,
    /// `#[entry]`, `#[pre_init]`, and ISRs) form external ABI boundaries; plain `pub`
    /// controls Aun module visibility only, leaving non-exported `pub` items eligible for
    /// whole-program optimization and dead-code elimination (#964).
    pub explicit_exports_only: bool,
    /// Maximum scalar byte width for MIR `IrInst::Select` if-conversion (`0` = disabled).
    /// Backends that lower `IrInst::Select` natively (e.g. WASM `select`, AArch64 `csel`,
    /// ARM `it`/`ite`) set this to their native scalar width (`4` or `8`).
    pub max_native_select_bytes: u16,
    /// Strategy used when `max_native_select_bytes > 0` in release builds.
    pub select_form_mode: SelectFormMode,
    /// Scalar arithmetic scheduler run after `post_loop_hook` in release builds.
    pub scalar_schedule_mode: ScalarScheduleMode,
    /// Whether the backend natively lowers [`Terminator::Switch`]. When `false`, [`prepare`]
    /// runs portable fallback lowering [`crate::switch_detect::lower_switches_to_branches`].
    pub has_native_switch: bool,
    /// Per-op maximum integer width natively lowered from [`IrInst::BitCount`] (#963).
    /// Unsupported operations are lowered to portable MIR loops in [`prepare`].
    pub native_bitcount: NativeBitCountSupport,
    /// Operand sizes for which [`crate::rotate::form_rotates`] may form `IrBinOp::RotL`.
    pub native_rotate: crate::rotate::NativeRotateSupport,
    /// Optional default target variant synthesized when preparing a target-less program.
    pub default_target_variant: Option<&'static str>,
}

impl TargetArch {
    /// Returns the explicit middle-end optimization profile for this architecture.
    ///
    /// **Do not add wildcard arms (`_ =>`) here**: every ISA must declare its own profile
    /// explicitly so new architectures cannot silently inherit mismatched policies.
    pub const fn opt_profile(self) -> TargetOptProfile {
        match self {
            TargetArch::Z80 => TargetOptProfile {
                opt_config: OptConfig::z80(),
                loop_opt: LoopOptPolicy::full_8bit(),
                has_hw_bcd: true,
                has_native_saturating: true,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1],
                    without_carry_in: false,
                },
                has_native_transitions: true,
                lower_bcd_before_opt: false,
                split_slice_params: true,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: false,
                default_whole_program_bin_dce: false,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport {
                    ctz_max_bytes: 2,
                    clz_max_bytes: 2,
                    popcnt_max_bytes: 0,
                },
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2],
                    variable: &[1],
                },
                default_target_variant: None,
            },
            TargetArch::Mcs51 => TargetOptProfile {
                opt_config: OptConfig::mcs51(),
                loop_opt: LoopOptPolicy::mcs51(),
                has_hw_bcd: false,
                has_native_saturating: true,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1, 2, 4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2, 4],
                    variable: &[1, 2, 4],
                },
                default_target_variant: None,
            },
            TargetArch::Mos6502 => TargetOptProfile {
                opt_config: OptConfig::mos6502(),
                // Keep u8 indices available for absolute indexed addressing (#903).
                loop_opt: LoopOptPolicy {
                    pointer_osr: false,
                    ..LoopOptPolicy::accumulator_8bit()
                },
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1, 2, 4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2, 4],
                    variable: &[1, 2, 4],
                },
                default_target_variant: None,
            },
            TargetArch::Wdc65816 => TargetOptProfile {
                opt_config: OptConfig::wdc65816(),
                loop_opt: LoopOptPolicy::accumulator_8bit(),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1, 2, 4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2, 4],
                    variable: &[1, 2, 4],
                },
                default_target_variant: None,
            },
            TargetArch::Spc700 => TargetOptProfile {
                opt_config: OptConfig::spc700(),
                loop_opt: LoopOptPolicy::accumulator_8bit(),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1, 2, 4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2, 4],
                    variable: &[1, 2, 4],
                },
                default_target_variant: None,
            },
            TargetArch::M68k => TargetOptProfile {
                opt_config: OptConfig::m68k(),
                loop_opt: LoopOptPolicy::m68k(),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1, 2, 4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: true,
                native_bitcount: NativeBitCountSupport {
                    ctz_max_bytes: 4,
                    ..NativeBitCountSupport::NONE
                },
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2, 4],
                    variable: &[1, 2, 4],
                },
                default_target_variant: None,
            },
            TargetArch::I8086 => TargetOptProfile {
                opt_config: OptConfig::i8086(),
                // i8086 does not yet lower `IrInst::MemSet`; flip to `true` once implemented.
                loop_opt: LoopOptPolicy::wide_16_32bit(false),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[1, 2, 4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 0,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[1, 2, 4],
                    variable: &[1, 2, 4],
                },
                default_target_variant: None,
            },
            TargetArch::Arm => TargetOptProfile {
                opt_config: OptConfig::arm(),
                loop_opt: LoopOptPolicy::wide_16_32bit(true),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                default_whole_program_bin_dce: true,
                explicit_exports_only: false,
                max_native_select_bytes: 4,
                select_form_mode: SelectFormMode::SsaRepromote {
                    use_opt_remat: true,
                    promote_consts: false,
                },
                scalar_schedule_mode: ScalarScheduleMode::ProductAndButterfly,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[4],
                    variable: &[4],
                },
                default_target_variant: None,
            },
            TargetArch::Aarch64 => TargetOptProfile {
                opt_config: OptConfig::aarch64(),
                loop_opt: LoopOptPolicy::wide_16_32bit(false),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry {
                    widths: &[4],
                    without_carry_in: true,
                },
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                // Hosted library modules export all `pub fn`s without requiring `main`.
                default_whole_program_bin_dce: false,
                explicit_exports_only: false,
                max_native_select_bytes: 8,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[4],
                    variable: &[4],
                },
                default_target_variant: None,
            },
            TargetArch::Pi32v2 => TargetOptProfile {
                opt_config: OptConfig::pi32v2(),
                loop_opt: LoopOptPolicy::pi32v2(),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry::NONE,
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                // Linkable firmware modules export all `pub fn`s without requiring `main`.
                default_whole_program_bin_dce: false,
                explicit_exports_only: false,
                max_native_select_bytes: 4,
                select_form_mode: SelectFormMode::SsaRepromote {
                    use_opt_remat: false,
                    promote_consts: true,
                },
                scalar_schedule_mode: ScalarScheduleMode::LoopShadowAndSink,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport::NONE,
                native_rotate: crate::rotate::NativeRotateSupport::NONE,
                default_target_variant: Some("r3"),
            },
            TargetArch::Wasm32 => TargetOptProfile {
                opt_config: OptConfig::wasm32(),
                loop_opt: LoopOptPolicy::wide_16_32bit(false),
                has_hw_bcd: false,
                has_native_saturating: false,
                native_add_carry: crate::add_carry::NativeAddCarry::NONE,
                has_native_transitions: false,
                lower_bcd_before_opt: false,
                split_slice_params: false,
                uses_uchiguri_static_frames: true,
                disable_inlining_in_debug: true,
                // Standalone/linkable Wasm modules export only `#[export]` / `#[export("...")]`,
                // `main`, and `#[entry]`, enabling whole-program DCE across linked modules (#964).
                default_whole_program_bin_dce: true,
                explicit_exports_only: true,
                max_native_select_bytes: 4,
                select_form_mode: SelectFormMode::Basic,
                scalar_schedule_mode: ScalarScheduleMode::None,
                has_native_switch: false,
                native_bitcount: NativeBitCountSupport {
                    ctz_max_bytes: 4,
                    clz_max_bytes: 4,
                    popcnt_max_bytes: 4,
                },
                native_rotate: crate::rotate::NativeRotateSupport {
                    constant: &[4],
                    variable: &[4],
                },
                default_target_variant: None,
            },
        }
    }
}

/// Compile-time token proving an [`IrProgram`] has been prepared and verified by
/// [`prepare`] (or [`prepare_with_hook`]) for a specific [`TargetArch`].
///
/// Backends should accept `&PreparedIr` in their layout and codegen entrypoints so
/// bypassing the shared MIR pipeline is a compile error.
#[derive(Debug, Clone)]
pub struct PreparedIr {
    program: IrProgram,
    arch: TargetArch,
}

impl PreparedIr {
    /// Returns the target architecture this program was prepared for.
    pub fn arch(&self) -> TargetArch {
        self.arch
    }

    /// Borrows the prepared [`IrProgram`].
    pub fn as_program(&self) -> &IrProgram {
        &self.program
    }

    /// Mutably borrows the prepared [`IrProgram`] for backend-specific post-layout IR passes.
    pub fn as_program_mut(&mut self) -> &mut IrProgram {
        &mut self.program
    }

    /// Consumes the token and returns the underlying [`IrProgram`].
    pub fn into_program(self) -> IrProgram {
        self.program
    }
}

impl Deref for PreparedIr {
    type Target = IrProgram;

    fn deref(&self) -> &Self::Target {
        &self.program
    }
}

/// Runtime check, release, and FFI-visibility knobs for [`prepare`].
#[derive(Debug, Clone)]
pub struct PrepareOptions {
    pub release: bool,
    pub check_overflow: bool,
    pub check_bounds: bool,
    pub check_transitions: bool,
    pub check_bank: bool,
    pub check_asserts: bool,
    pub check_range: bool,
    pub keep_test_roots: bool,
    pub prove_private_globals: bool,
    pub excluded_private_globals: Vec<u32>,
    pub excluded_private_fns: Vec<u32>,
    /// Override whether `eliminate_dead_whole_program_bin` runs (`None` uses the profile default).
    pub whole_program_bin_dce: Option<bool>,
    /// Internalize unexported whole-program `pub fn` helpers with `>= 3` args or slice params
    /// before `split_slice_params`, overlay cloning, and loop optimization (#404, #972).
    pub internalize_whole_program_pub_fns: bool,
}

impl PrepareOptions {
    /// Constructs options for standard release or debug compilation.
    pub fn from_checks(
        release: bool,
        check_overflow: bool,
        check_bounds: bool,
        check_transitions: bool,
        check_bank: bool,
        check_asserts: bool,
        check_range: bool,
    ) -> Self {
        Self {
            release,
            check_overflow,
            check_bounds,
            check_transitions,
            check_bank,
            check_asserts,
            check_range,
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            whole_program_bin_dce: None,
            internalize_whole_program_pub_fns: false,
        }
    }
}

/// Runs the unified middle-end MIR preparation pipeline for `arch` and returns a [`PreparedIr`]
/// token.
pub fn prepare(program: &IrProgram, arch: TargetArch, opts: &PrepareOptions) -> PreparedIr {
    prepare_with_hook(program, arch, opts, |_| {})
}

/// Runs the unified middle-end MIR preparation pipeline for `arch`, invoking `post_loop_hook`
/// after common `loop_opt` and before ISR splitting and final MIR verification.
pub fn prepare_with_hook<F>(
    program: &IrProgram,
    arch: TargetArch,
    opts: &PrepareOptions,
    post_loop_hook: F,
) -> PreparedIr
where
    F: FnOnce(&mut IrProgram),
{
    let default_model =
        crate::cost_model::DefaultCostModel::from_config(&arch.opt_profile().opt_config);
    prepare_with_cost_model_and_hook(program, arch, opts, &default_model, post_loop_hook)
}

/// Runs the unified middle-end MIR preparation pipeline for `arch` with an explicit backend
/// [`crate::TargetCostModel`] and `post_loop_hook` (#553).
pub fn prepare_with_cost_model_and_hook<F>(
    program: &IrProgram,
    arch: TargetArch,
    opts: &PrepareOptions,
    cost_model: &dyn crate::TargetCostModel,
    post_loop_hook: F,
) -> PreparedIr
where
    F: FnOnce(&mut IrProgram),
{
    let _t_prep = crate::timings::phase_detail("ir::prepare_mir", || {
        format!("{arch:?}, {} fns", program.functions.len())
    });
    let profile = arch.opt_profile();
    let mut prog = program.clone();
    if profile.explicit_exports_only {
        let entry_fn = prog.entry_fn;
        let pre_init_fn = prog.pre_init_fn;
        for i in 0..prog.functions.len() {
            let is_isr = prog.is_isr_root(&prog.functions[i]);
            let f = &mut prog.functions[i];
            f.is_pub = f.export_name.is_some()
                || f.name == "main"
                || entry_fn == Some(f.id)
                || pre_init_fn == Some(f.id)
                || f.interrupt_source.is_some()
                || is_isr;
        }
        for g in &mut prog.globals {
            g.is_pub = g.export_name.is_some();
        }
    }
    if prog.target.is_none()
        && let Some(variant) = profile.default_target_variant
    {
        let canonical = arch.canonical_name().to_string();
        prog.target = Some(crate::TargetDef {
            name: canonical.clone(),
            arch: canonical,
            variant: Some(variant.to_string()),
            spaces: Vec::new(),
            stacks: Vec::new(),
            bank_groups: Vec::new(),
            interrupt_controllers: Vec::new(),
            overlay_slots: Vec::new(),
            on_swap_fn: None,
            reserved_regs: Vec::new(),
            allow_regs: Vec::new(),
        });
    }

    if !profile.has_native_transitions {
        crate::transition::lower_state_transitions(&mut prog, opts.check_transitions);
    }

    // Before inlining, which would copy an inner `CriticalExit` into the outer section.
    crate::critical_context::elide_nested_critical_sections(&mut prog);

    crate::bcd::retain_checks(&mut prog, |k| match k {
        CheckKind::Overflow => opts.check_overflow,
        CheckKind::Bounds => opts.check_bounds,
        CheckKind::Transition => opts.check_transitions,
        CheckKind::Bank => opts.check_bank,
    });

    if opts.check_overflow {
        crate::checks::lower_arithmetic_checks(&mut prog);
    }

    if !profile.has_native_saturating {
        crate::saturating::lower_saturating_ops(&mut prog);
    }

    crate::add_carry::lower_portable(
        &mut prog,
        arch.data_layout().pointer_bytes >= 4,
        profile.native_add_carry,
    );

    if !profile.has_hw_bcd && profile.lower_bcd_before_opt {
        crate::bcd::lower_portable(&mut prog);
    }

    let mut opt_config = profile.opt_config;
    opt_config.assertions_enabled = true;
    opt_config.check_bounds = opts.check_bounds;
    opt_config.keep_test_roots = opts.keep_test_roots;
    opt_config.prove_private_globals = opts.prove_private_globals;
    opt_config.excluded_private_globals = opts.excluded_private_globals.clone();
    opt_config.excluded_private_fns = opts.excluded_private_fns.clone();
    if !opts.release {
        opt_config.specialize_singleton_refs = false;
    }
    if profile.disable_inlining_in_debug && !opts.release {
        if arch == TargetArch::Mcs51
            && prog
                .functions
                .iter()
                .any(|f| f.inline_hint == crate::InlineHint::Always)
        {
            opt_config.inline_policy.explicit_only = true;
        } else {
            opt_config.inline_policy.max_inline_rounds = 0;
        }
    }

    if profile.loop_opt.pre_opt_smc_fold && opts.release {
        crate::loop_opt::specialize_smc_singleton_methods(&mut prog);
        crate::loop_opt::fold_const_return_state_dispatches(&mut prog);
        crate::loop_opt::lower_single_caller_state_dispatches(&mut prog);
    }

    {
        let _t = crate::timings::phase("ir::optimize_program");
        crate::opt::optimize_program_with_cost_model(&mut prog, &opt_config, cost_model);
    }

    if !profile.has_hw_bcd && !profile.lower_bcd_before_opt {
        crate::bcd::lower_portable(&mut prog);
        crate::parallel::par_for_each_mut_vec(&mut prog.functions, |_, func| {
            crate::opt::run_cleanup_loop(func, &opt_config);
        });
    }

    crate::opt::strip_disabled_asserts(&mut prog, &opt_config, |k| match k {
        AssertKind::User => opts.check_asserts,
        AssertKind::Range => opts.check_range,
        AssertKind::Bounds => opts.check_bounds,
    });

    if crate::bitcount::lower_portable(&mut prog, |op, ty| profile.native_bitcount.supports(op, ty))
    {
        crate::parallel::par_for_each_mut_vec(&mut prog.functions, |_, func| {
            crate::opt::run_cleanup_loop(func, &opt_config);
        });
    }

    if opts.internalize_whole_program_pub_fns {
        crate::opt::internalize_whole_program_pub_fns(&mut prog, &opts.excluded_private_fns);
    }

    if profile.split_slice_params {
        let _t = crate::timings::phase("ir::slice_params");
        crate::slice_params::split_slice_params(&mut prog, &opt_config);
        crate::slice_params::scalarize_small_sret(&mut prog, &opt_config);
        crate::slice_params::scalarize_small_ref_params(&mut prog, &opt_config);
    }

    // Clone multi-boundary overlay helpers and run post-clone specialization/inlining BEFORE
    // `optimize_mir_loops_with_policy` and `post_loop_hook` (#972). Running SSA construction/
    // destruction after `loop_opt` splits rotated single-block back-edges into trampoline blocks,
    // breaking LDIR / volatile-copy / DJNZ / deinterleave recognition and skipping `post_loop_hook`.
    if prog.machines.iter().any(|m| {
        m.states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
    }) {
        let _t = crate::timings::phase("ir::overlay_clone");
        let first_clone_idx = prog.functions.len();
        let clones_created = crate::overlay::clone_overlay_helpers(&mut prog);
        if clones_created > 0 && opts.release {
            let mut modified = crate::specialize::specialize_cloned_overlay_params(
                &mut prog,
                first_clone_idx,
                &opt_config,
            );
            let inlined_callers = crate::inline::inline_cloned_callees_with_cost_model(
                &mut prog,
                &opt_config,
                cost_model,
                first_clone_idx,
            );
            modified.extend(inlined_callers);
            let more_spec = crate::specialize::specialize_cloned_overlay_params(
                &mut prog,
                first_clone_idx,
                &opt_config,
            );
            modified.extend(more_spec);
            if !modified.is_empty() {
                crate::opt::fold_const_rom_loads(&mut prog, &opt_config);
                crate::parallel::par_for_each_mut_vec(&mut prog.functions, |fi, func| {
                    if modified.contains(&fi) && !func.blocks.is_empty() {
                        crate::opt::run_cleanup_loop(func, &opt_config);
                    }
                });
            }
        }
    }

    {
        let _t = crate::timings::phase_detail("ir::loop_opt", || {
            format!("{} fns", prog.functions.len())
        });
        crate::loop_opt::optimize_mir_loops_with_policy(&mut prog, &profile.loop_opt, opts.release);
        if opts.release {
            crate::opt::coalesce_bank_regions(&mut prog);
        }
    }

    if opts.release && profile.max_native_select_bytes > 0 {
        let _t = crate::timings::phase("ir::form_selects");
        match profile.select_form_mode {
            SelectFormMode::Basic => {
                crate::select::form_selects(&mut prog, profile.max_native_select_bytes);
            }
            SelectFormMode::SsaRepromote {
                use_opt_remat: false,
                promote_consts: true,
            } => {
                crate::select::form_selects_with_ssa_repromote(
                    &mut prog,
                    profile.max_native_select_bytes,
                );
            }
            SelectFormMode::SsaRepromote {
                use_opt_remat,
                promote_consts,
            } => {
                crate::select::form_selects_with_ssa_repromote_opts(
                    &mut prog,
                    profile.max_native_select_bytes,
                    use_opt_remat && opt_config.rematerialize_local_loads,
                    promote_consts,
                );
            }
        }
    }

    post_loop_hook(&mut prog);

    if opts.release && profile.scalar_schedule_mode != ScalarScheduleMode::None {
        let mode = profile.scalar_schedule_mode;
        crate::parallel::par_for_each_mut_vec(&mut prog.functions, |_, func| match mode {
            ScalarScheduleMode::None => {}
            ScalarScheduleMode::ProductAndButterfly => {
                crate::schedule::sink_product_chains(func);
                crate::schedule::hoist_butterfly_pairs(func);
                crate::cubic::share_differences(func);
            }
            ScalarScheduleMode::LoopShadowAndSink => {
                crate::loop_shadow::split(func);
                crate::schedule::fold_sign_decrements(func);
                crate::schedule::sink_scalar_temps(func);
            }
        });
    }

    // Earlier passes may have moved arithmetic behind a call but not the loads that it reads.
    if opts.release && opt_config.rematerialize_local_loads {
        crate::opt::load_globals_after_calls(&mut prog);
    }

    crate::parallel::par_for_each_mut_vec(&mut prog.functions, |_, func| {
        crate::add_carry::settle_native(func, profile.native_add_carry);
        crate::rotate::form_rotates(func, profile.native_rotate);
    });

    if profile.uses_uchiguri_static_frames {
        let _t = crate::timings::phase("ir::split_isr");
        crate::call_graph::split_isr_shared_reentrant_fns(&mut prog);
    }

    if !profile.has_native_switch {
        crate::switch_detect::lower_switches_to_branches(&mut prog);
    }

    if cfg!(debug_assertions)
        && let Err(errs) = crate::verify::verify_program(&prog)
    {
        panic!(
            "MIR verification failed for `{arch:?}`:\n{}",
            errs.join("\n")
        );
    }

    let run_bin_dce = opts
        .whole_program_bin_dce
        .unwrap_or(profile.default_whole_program_bin_dce);
    if run_bin_dce {
        let empty_syms = HashSet::new();
        if !crate::opt::eliminate_dead_whole_program_bin(&mut prog, &empty_syms, None).is_empty()
            && crate::finite::fold_proven_branches(&mut prog, &opt_config)
        {
            let goal = prog.opt_goal;
            crate::parallel::par_for_each_mut_vec(&mut prog.functions, |_, func| {
                let fn_goal = func.opt_goal.unwrap_or(goal);
                crate::opt::optimize_function_for_goal(func, &opt_config, fn_goal);
            });
            crate::opt::eliminate_dead_whole_program_bin(&mut prog, &empty_syms, None);
            if cfg!(debug_assertions)
                && let Err(errs) = crate::verify::verify_program(&prog)
            {
                panic!(
                    "MIR verification failed after post-DCE branch folding for `{arch:?}`:\n{}",
                    errs.join("\n")
                );
            }
        }
    }

    if profile.has_native_switch {
        let _t = crate::timings::phase("ir::promote_switches");
        if crate::switch_detect::promote_dense_u8_switches(&mut prog, 4, 256) > 0
            && cfg!(debug_assertions)
        {
            for func in &prog.functions {
                if !func.blocks.is_empty()
                    && let Err(errs) = crate::verify::verify_function(&prog, func)
                {
                    panic!(
                        "MIR verification failed after switch promotion for `{arch:?}`:\n{}",
                        errs.join("\n")
                    );
                }
            }
        }
    }

    PreparedIr {
        program: prog,
        arch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn sample_program() -> IrProgram {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let func = IrFunction {
            id: 0,
            name: "main".into(),
            is_pub: true,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot::new(0, "n".into(), u8t.clone(), false),
                LocalSlot::new(1, "acc".into(), u16t.clone(), true),
            ],
            ret_ty: u16t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 4,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::Cast {
                        dst: 3,
                        val: 2,
                        from_ty: u8t,
                        to_ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 3,
                        ty: u16t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 1,
                        ty: u16t,
                    },
                ],
                term: Terminator::Return(Some(4)),
            }],
            next_val: 5,
            ..Default::default()
        };
        let mut prog = IrProgram::default();
        prog.functions.push(func);
        prog
    }

    #[test]
    fn prepare_verifies_cleanly_for_all_target_arches_debug_and_release() {
        let prog = sample_program();
        for &arch in TargetArch::ALL {
            for release in [false, true] {
                let opts = PrepareOptions::from_checks(
                    release, !release, !release, !release, !release, !release, !release,
                );
                let prepared = prepare(&prog, arch, &opts);
                assert_eq!(prepared.arch(), arch);
                assert!(
                    crate::verify::verify_program(&prepared).is_ok(),
                    "verify_program failed for {arch:?} (release={release})"
                );
            }
        }
    }

    #[test]
    fn wide_targets_disable_8bit_pessimizations_and_enable_pow2_mul_reduction() {
        for arch in [TargetArch::M68k, TargetArch::I8086] {
            let p = arch.opt_profile();
            assert!(p.opt_config.reduce_u8_pow2_mul_div);
            assert!(p.opt_config.enable_osr_u8);
            assert!(!p.opt_config.pack_bool_locals);
            assert!(!p.loop_opt.narrow_u16_to_u8);
        }
        let spc = TargetArch::Spc700.opt_profile();
        assert!(spc.opt_config.reduce_u8_pow2_mul_div);
        assert!(spc.opt_config.enable_osr_u8);
    }
}
