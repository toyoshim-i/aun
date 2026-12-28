//! Resolved Z80 ISA feature flags and shadow-register policy (`Z80FeatureSet`).

use crate::CompileOptions;
use crate::regalloc::RegMask;
use aun_ir::backend::{is_z80_shadow_af, is_z80_shadow_gpr, is_z80_shadow_reg};
use aun_ir::{ISR_USING_SHADOW, IrProgram, TargetCpu, Z80Variant};

/// Resolved hardware capabilities and shadow-register allocation policy for a Z80 compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Z80FeatureSet {
    pub variant: Z80Variant,
    /// `true` when alternate/shadow registers may be emitted (standard `z80` and not `--no-shadow-regs`).
    pub has_shadow_regs: bool,
    /// `true` when `IX`/`IY` index registers exist (`false` on `z80(sm83)`).
    pub has_index_regs: bool,
    /// `true` when normal code opted in to `AF'` via target `allow_regs(...)`.
    pub allow_af_shadow: bool,
    /// `true` when normal code opted in to `{BC', DE', HL'}` via target `allow_regs(...)`.
    pub allow_gpr_shadow: bool,
    /// Exact bitmask of shadow registers opted in via target `allow_regs(...)` (`RegMask::NONE`
    /// when not opted in, under `--no-shadow-regs`, on `z80(sm83)`, or under `using(shadow)`).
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
        let has_shadow_regs = variant.has_shadow_regs() && !opts.no_shadow_regs;

        let mut allow_af_shadow = false;
        let mut allow_gpr_shadow = false;
        let mut allowed_shadow_mask = RegMask::NONE;
        if let Some(target) = &program.target {
            for reg in &target.allow_regs {
                if is_z80_shadow_reg(reg) {
                    if !variant.has_shadow_regs() {
                        return Err(format!(
                            "target `z80({})` does not have shadow registers; `allow_regs({reg})` is not supported",
                            TargetCpu::Z80(variant).canonical_variant()
                        ));
                    }
                    if opts.no_shadow_regs {
                        return Err(format!(
                            "`--no-shadow-regs` forbids target shadow register opt-in `allow_regs({reg})`"
                        ));
                    }
                    if is_z80_shadow_af(reg) {
                        allow_af_shadow = true;
                    }
                    if is_z80_shadow_gpr(reg) {
                        allow_gpr_shadow = true;
                    }
                    allowed_shadow_mask = allowed_shadow_mask.union(shadow_reg_mask(reg));
                }
            }
        }

        let mut using_shadow_isrs: Vec<&str> = Vec::new();
        for f in &program.functions {
            if !f.is_test && f.isr_using == Some(ISR_USING_SHADOW) {
                using_shadow_isrs.push(&f.name);
            }
        }
        let has_using_shadow_isr = !using_shadow_isrs.is_empty();
        if has_using_shadow_isr {
            if !variant.has_shadow_regs() {
                return Err(format!(
                    "`#[interrupt(..., using(shadow))]` is not supported on `z80({})`",
                    TargetCpu::Z80(variant).canonical_variant()
                ));
            }
            if opts.no_shadow_regs {
                return Err(
                    "`--no-shadow-regs` forbids `#[interrupt(..., using(shadow))]`".to_string(),
                );
            }
            if allow_af_shadow || allow_gpr_shadow {
                return Err(
                    "`#[interrupt(..., using(shadow))]` cannot be combined with shadow registers in target `allow_regs(...)`"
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

        Ok(Self {
            variant,
            has_shadow_regs,
            has_index_regs,
            allow_af_shadow,
            allow_gpr_shadow,
            allowed_shadow_mask,
            has_using_shadow_isr,
        })
    }

    /// Whether the legacy DI-leaf `exx` spill-promotion peephole (`peephole/exx_shadow.rs`) may run.
    /// Disabled under `--no-shadow-regs`, `z80(sm83)`, or when `using(shadow)` owns the alternate bank.
    pub const fn allow_legacy_di_exx_shadow(self) -> bool {
        self.has_shadow_regs && !self.has_using_shadow_isr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_enforces_no_shadow_regs_and_using_shadow_exclusivity() {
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
        assert!(!fs.has_using_shadow_isr);

        let mut no_shadow = CompileOptions::release();
        no_shadow.no_shadow_regs = true;
        let err = Z80FeatureSet::resolve(&prog, &no_shadow).unwrap_err();
        assert!(err.contains("--no-shadow-regs"), "{err}");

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
        assert!(!fs_isr.allow_legacy_di_exx_shadow());
        let err_isr = Z80FeatureSet::resolve(&prog_isr, &no_shadow).unwrap_err();
        assert!(err_isr.contains("--no-shadow-regs"), "{err_isr}");
    }
}
