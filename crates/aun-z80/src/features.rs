//! Resolved Z80 ISA feature flags and shadow-register policy (`Z80FeatureSet`).

use crate::CompileOptions;
use crate::regalloc::RegMask;
use aun_ir::backend::is_z80_shadow_reg;
use aun_ir::{ISR_USING_SHADOW, IrFunction, IrProgram, TargetCpu, Z80Variant};

/// Scope at which Z80 shadow registers were enabled for a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowOptIn {
    /// Default-ON on standard Z80 (no explicit `allow_regs` on target or function).
    Default,
    /// Explicitly enabled at target level (`target { allow_regs(...); }`).
    Target,
    /// Explicitly enabled on this specific function (`#[allow_regs(...)]`).
    Function,
}

/// Resolved hardware capabilities and shadow-register allocation policy for a Z80 compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Z80FeatureSet {
    pub variant: Z80Variant,
    /// `true` when the target CPU hardware has alternate/shadow registers (`false` on `z80(sm83)`).
    pub has_shadow_regs: bool,
    /// `true` when `IX`/`IY` index registers exist (`false` on `z80(sm83)`).
    pub has_index_regs: bool,
    /// `true` when `--no-shadow-regs` / `no_shadow_regs = true` defaults allocation to main bank only.
    pub no_shadow_regs: bool,
    /// Shadow registers reserved via target `reserved_regs(...)`.
    pub reserved_shadow_mask: RegMask,
    /// `true` when target `allow_regs(...)` explicitly opted in to any Z80 shadow register.
    pub explicit_target_shadow: bool,
    /// `true` when the effective target-level shadow mask includes `AF'`.
    pub allow_af_shadow: bool,
    /// `true` when the effective target-level shadow mask includes any of `{BC', DE', HL'}`.
    pub allow_gpr_shadow: bool,
    /// Effective target-level bitmask of shadow registers available to normal functions without
    /// a per-function `#[allow_regs(...)]` override:
    /// - `RegMask::NONE` on `z80(sm83)` or when `#[interrupt(..., using(shadow))]` is declared;
    /// - explicit target `allow_regs(...)` shadow mask when declared (overrides `--no-shadow-regs`);
    /// - `RegMask::NONE` when `--no-shadow-regs` is set without target shadow `allow_regs(...)`;
    /// - `RegMask::SHADOW_ALL` minus `reserved_shadow_mask` by default on standard `z80`.
    pub allowed_shadow_mask: RegMask,
    /// `true` when the program declares a `#[interrupt(..., using(shadow))]` handler.
    pub has_using_shadow_isr: bool,
}

fn shadow_reg_mask(reg: &str) -> RegMask {
    match reg.trim().to_ascii_uppercase().as_str() {
        "AF'" | "A'" => RegMask::SHADOW_AF,
        "BC'" => RegMask::BC_ALT,
        "B'" => RegMask::B_ALT,
        "C'" => RegMask::C_ALT,
        "DE'" => RegMask::DE_ALT,
        "D'" => RegMask::D_ALT,
        "E'" => RegMask::E_ALT,
        "HL'" => RegMask::HL_ALT,
        "H'" => RegMask::H_ALT,
        "L'" => RegMask::L_ALT,
        _ => RegMask::NONE,
    }
}

impl Z80FeatureSet {
    /// Resolves and validates Z80 ISA capabilities and shadow-register policy against `program` and `opts`.
    pub fn resolve(program: &IrProgram, opts: &CompileOptions) -> Result<Self, String> {
        let variant = match program.target.as_ref().map(|t| t.resolved_cpu()) {
            Some(Ok(TargetCpu::Z80(v))) => v,
            Some(Err(e)) => return Err(e),
            _ => Z80Variant::Z80,
        };
        let has_index_regs = variant.has_index_regs();
        let has_shadow_regs = variant.has_shadow_regs();

        let mut reserved_shadow_mask = RegMask::NONE;
        let mut target_explicit_mask = RegMask::NONE;
        if let Some(target) = &program.target {
            for reg in &target.reserved_regs {
                if is_z80_shadow_reg(reg) {
                    if !has_shadow_regs {
                        return Err(format!(
                            "target `z80({})` does not have shadow registers; `reserved_regs({reg})` is not supported",
                            TargetCpu::Z80(variant).canonical_variant()
                        ));
                    }
                    reserved_shadow_mask = reserved_shadow_mask.union(shadow_reg_mask(reg));
                }
            }
            for reg in &target.allow_regs {
                if is_z80_shadow_reg(reg) {
                    if !has_shadow_regs {
                        return Err(format!(
                            "target `z80({})` does not have shadow registers; `allow_regs({reg})` is not supported",
                            TargetCpu::Z80(variant).canonical_variant()
                        ));
                    }
                    let m = shadow_reg_mask(reg);
                    if reserved_shadow_mask.intersects(m) {
                        return Err(format!(
                            "register `{reg}` cannot appear in both `reserved_regs` and `allow_regs`"
                        ));
                    }
                    target_explicit_mask = target_explicit_mask.union(m);
                }
            }
        }
        let explicit_target_shadow = target_explicit_mask != RegMask::NONE;

        let mut any_fn_explicit_shadow = false;
        let mut using_shadow_isrs: Vec<&str> = Vec::new();
        for f in &program.functions {
            if f.is_test {
                continue;
            }
            for reg in &f.allow_regs {
                if is_z80_shadow_reg(reg) {
                    if !has_shadow_regs {
                        return Err(format!(
                            "target `z80({})` does not have shadow registers; `#[allow_regs({reg})]` on `{}` is not supported",
                            TargetCpu::Z80(variant).canonical_variant(),
                            f.name
                        ));
                    }
                    let m = shadow_reg_mask(reg);
                    if reserved_shadow_mask.intersects(m) {
                        return Err(format!(
                            "register `{reg}` cannot appear in both `reserved_regs` and `#[allow_regs(...)]` on `{}`",
                            f.name
                        ));
                    }
                    any_fn_explicit_shadow = true;
                }
            }
            if f.isr_using == Some(ISR_USING_SHADOW) {
                using_shadow_isrs.push(&f.name);
            }
        }
        let has_using_shadow_isr = !using_shadow_isrs.is_empty();
        if has_using_shadow_isr {
            if !has_shadow_regs {
                return Err(format!(
                    "`#[interrupt(..., using(shadow))]` is not supported on `z80({})`",
                    TargetCpu::Z80(variant).canonical_variant()
                ));
            }
            if explicit_target_shadow || any_fn_explicit_shadow {
                return Err(
                    "`#[interrupt(..., using(shadow))]` cannot be combined with shadow registers in `allow_regs(...)`"
                        .to_string(),
                );
            }
            if using_shadow_isrs.len() > 1 {
                return Err(format!(
                    "multiple `#[interrupt(..., using(shadow))]` handlers declared ({}) (Z80 has only one alternate register bank)",
                    using_shadow_isrs.join(", ")
                ));
            }
        }

        let allowed_shadow_mask = if !has_shadow_regs || has_using_shadow_isr {
            RegMask::NONE
        } else if explicit_target_shadow {
            target_explicit_mask
        } else if opts.no_shadow_regs {
            RegMask::NONE
        } else {
            RegMask(RegMask::SHADOW_ALL.0 & !reserved_shadow_mask.0)
        };
        let allow_af_shadow = allowed_shadow_mask.intersects(RegMask::SHADOW_AF);
        let allow_gpr_shadow = allowed_shadow_mask.intersects(RegMask::SHADOW_GPR);

        Ok(Self {
            variant,
            has_shadow_regs,
            has_index_regs,
            no_shadow_regs: opts.no_shadow_regs,
            reserved_shadow_mask,
            explicit_target_shadow,
            allow_af_shadow,
            allow_gpr_shadow,
            allowed_shadow_mask,
            has_using_shadow_isr,
        })
    }

    /// Effective shadow register mask for `func`: per-function `#[allow_regs(...)]` overrides
    /// `--no-shadow-regs` and the target default locally.
    pub fn fn_allowed_shadow_mask(&self, func: &IrFunction) -> RegMask {
        if !self.has_shadow_regs || self.has_using_shadow_isr {
            return RegMask::NONE;
        }
        let mut fn_mask = RegMask::NONE;
        for reg in &func.allow_regs {
            if is_z80_shadow_reg(reg) {
                fn_mask = fn_mask.union(shadow_reg_mask(reg));
            }
        }
        if fn_mask != RegMask::NONE {
            RegMask(fn_mask.0 & !self.reserved_shadow_mask.0)
        } else {
            self.allowed_shadow_mask
        }
    }

    /// `true` when `func` has an explicit shadow opt-in via `#[allow_regs(...)]` or target `allow_regs(...)`.
    pub fn fn_has_explicit_shadow_opt_in(&self, func: &IrFunction) -> bool {
        self.explicit_target_shadow || func.allow_regs.iter().any(|r| is_z80_shadow_reg(r))
    }

    /// Returns the opt-in scope governing shadow-register adoption for `func`.
    pub fn fn_shadow_opt_in_scope(&self, func: &IrFunction) -> ShadowOptIn {
        if func.allow_regs.iter().any(|r| is_z80_shadow_reg(r)) {
            ShadowOptIn::Function
        } else if self.explicit_target_shadow {
            ShadowOptIn::Target
        } else {
            ShadowOptIn::Default
        }
    }

    /// `true` when at least one non-test function in `program` may allocate shadow registers.
    pub fn any_fn_allows_shadow(&self, program: &IrProgram) -> bool {
        self.has_shadow_regs
            && !self.has_using_shadow_isr
            && (self.allowed_shadow_mask != RegMask::NONE
                || program
                    .functions
                    .iter()
                    .any(|f| !f.is_test && f.allow_regs.iter().any(|r| is_z80_shadow_reg(r))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_enforces_precedence_overrides_and_using_shadow_exclusivity() {
        // 1. Plain standard z80 enables SHADOW_ALL by default; --no-shadow-regs flips default to NONE.
        let src_default = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
            }
            pub fn main() {}
        "#;
        let prog_def = aun_front::compile_str(0, src_default).unwrap();
        let fs_def = Z80FeatureSet::resolve(&prog_def, &CompileOptions::release()).unwrap();
        assert!(fs_def.has_shadow_regs);
        assert_eq!(fs_def.allowed_shadow_mask, RegMask::SHADOW_ALL);
        let mut no_shadow = CompileOptions::release();
        no_shadow.no_shadow_regs = true;
        let fs_no = Z80FeatureSet::resolve(&prog_def, &no_shadow).unwrap();
        assert!(fs_no.has_shadow_regs);
        assert_eq!(fs_no.allowed_shadow_mask, RegMask::NONE);

        // 2. target reserved_regs subtracts from default SHADOW_ALL.
        let src_res = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
                reserved_regs(BC', AF');
            }
            pub fn main() {}
        "#;
        let prog_res = aun_front::compile_str(0, src_res).unwrap();
        let fs_res = Z80FeatureSet::resolve(&prog_res, &CompileOptions::release()).unwrap();
        assert_eq!(
            fs_res.allowed_shadow_mask,
            RegMask::DE_ALT.union(RegMask::HL_ALT)
        );

        // 3. target allow_regs overrides --no-shadow-regs locally.
        let src_allow = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
                allow_regs(AF', HL');
            }
            pub fn main() {}
        "#;
        let prog = aun_front::compile_str(0, src_allow).unwrap();
        let fs = Z80FeatureSet::resolve(&prog, &CompileOptions::release()).unwrap();
        assert!(fs.has_shadow_regs);
        assert!(fs.allow_af_shadow);
        assert!(fs.allow_gpr_shadow);
        assert_eq!(
            fs.allowed_shadow_mask,
            RegMask::SHADOW_AF.union(RegMask::HL_ALT)
        );
        let fs_override = Z80FeatureSet::resolve(&prog, &no_shadow).unwrap();
        assert_eq!(
            fs_override.allowed_shadow_mask,
            RegMask::SHADOW_AF.union(RegMask::HL_ALT)
        );

        // 4. Per-function #[allow_regs(...)] overrides --no-shadow-regs only for that function.
        let src_fn_allow = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
            }
            #[allow_regs(BC', DE')]
            fn hot() {}
            pub fn main() { hot(); }
        "#;
        let prog_fn = aun_front::compile_str(0, src_fn_allow).unwrap();
        let fs_fn = Z80FeatureSet::resolve(&prog_fn, &no_shadow).unwrap();
        assert_eq!(fs_fn.allowed_shadow_mask, RegMask::NONE);
        assert!(fs_fn.any_fn_allows_shadow(&prog_fn));
        let hot_fn = prog_fn.functions.iter().find(|f| f.name == "hot").unwrap();
        let main_fn = prog_fn.functions.iter().find(|f| f.name == "main").unwrap();
        assert_eq!(
            fs_fn.fn_allowed_shadow_mask(hot_fn),
            RegMask::BC_ALT.union(RegMask::DE_ALT)
        );
        assert_eq!(fs_fn.fn_allowed_shadow_mask(main_fn), RegMask::NONE);

        // 5. using(shadow) auto-disables normal shadow default AND overrides --no-shadow-regs.
        let src_isr = r#"
            target pc88 : z80 {
                space MainRam @ 0x0100..0x7FFF;
                interrupt_controller Ic { source Vrtc @ im2(0xF302) {} }
            }
            #[interrupt(Vrtc, using(shadow))]
            fn on_vrtc() {}
            pub fn main() {}
        "#;
        let prog_isr = aun_front::compile_str(0, src_isr).unwrap();
        let fs_isr = Z80FeatureSet::resolve(&prog_isr, &CompileOptions::release()).unwrap();
        assert!(fs_isr.has_using_shadow_isr);
        assert_eq!(fs_isr.allowed_shadow_mask, RegMask::NONE);
        let fs_isr_no = Z80FeatureSet::resolve(&prog_isr, &no_shadow).unwrap();
        assert!(fs_isr_no.has_using_shadow_isr);
        assert_eq!(fs_isr_no.allowed_shadow_mask, RegMask::NONE);
    }
}
