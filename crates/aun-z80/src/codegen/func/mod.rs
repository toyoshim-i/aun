use super::{EmitGlobalEnv, RuntimeNeeds};
use crate::lir::builder as b;
use crate::lir::{LirEmission, LirInst, Reg16};
use crate::regalloc::RegMask;
use aun_ir::*;

/// Resolved prologue/epilogue save plan for a Z80 `#[interrupt]` handler.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IsrFramePlan {
    pub(crate) using_shadow: bool,
    pub(crate) save_ix: bool,
    pub(crate) save_iy: bool,
    pub(crate) save_shadow_af: bool,
    pub(crate) save_shadow_bc: bool,
    pub(crate) save_shadow_de: bool,
    pub(crate) save_shadow_hl: bool,
}

impl IsrFramePlan {
    pub(crate) fn compute(
        func: &IrFunction,
        fn_clobber_mask: RegMask,
        uses_ix_hint: bool,
        uses_iy_hint: bool,
        may_interrupt_shadow: bool,
    ) -> Result<Self, String> {
        if func.isr_using == Some(aun_ir::ISR_USING_SHADOW) {
            if fn_clobber_mask.intersects(RegMask::SHADOW_ALL) {
                return Err(format!(
                    "`#[interrupt(..., using(shadow))]` handler `{}` (or its callees) clobbers shadow registers, which hold the interrupted context's main registers; add explicit `clobbers(...)` on any `extern \"asm\"` or `asm!` that preserves shadow registers",
                    func.name
                ));
            }
            Ok(Self {
                using_shadow: true,
                save_ix: fn_clobber_mask.intersects(RegMask::IX) || uses_ix_hint,
                save_iy: fn_clobber_mask.intersects(RegMask::IY) || uses_iy_hint,
                ..Default::default()
            })
        } else {
            Ok(Self {
                using_shadow: false,
                save_ix: true,
                save_iy: true,
                save_shadow_af: may_interrupt_shadow
                    && fn_clobber_mask.intersects(RegMask::SHADOW_AF),
                save_shadow_bc: may_interrupt_shadow && fn_clobber_mask.intersects(RegMask::BC_ALT),
                save_shadow_de: may_interrupt_shadow && fn_clobber_mask.intersects(RegMask::DE_ALT),
                save_shadow_hl: may_interrupt_shadow && fn_clobber_mask.intersects(RegMask::HL_ALT),
            })
        }
    }

    pub(crate) fn emit_prologue(self, asm: &mut LirEmission) {
        if self.using_shadow {
            asm.emit_instruction(LirInst::ExAf).unwrap();
            asm.emit_instruction(LirInst::Exx).unwrap();
            if self.save_ix {
                emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
            }
            if self.save_iy {
                emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
            }
            return;
        }
        // Preserve main registers + IY (even when only a transitive callee or runtime helper writes it).
        emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Push, b::r16(Reg16::IY)).unwrap();
        if self.save_shadow_af {
            asm.emit_instruction(LirInst::ExAf).unwrap();
            emit_inst!(asm, Push, b::r16(Reg16::AF)).unwrap();
            asm.emit_instruction(LirInst::ExAf).unwrap();
        }
        if self.save_shadow_bc || self.save_shadow_de || self.save_shadow_hl {
            asm.emit_instruction(LirInst::Exx).unwrap();
            if self.save_shadow_bc {
                emit_inst!(asm, Push, b::r16(Reg16::BC)).unwrap();
            }
            if self.save_shadow_de {
                emit_inst!(asm, Push, b::r16(Reg16::DE)).unwrap();
            }
            if self.save_shadow_hl {
                emit_inst!(asm, Push, b::r16(Reg16::HL)).unwrap();
            }
            asm.emit_instruction(LirInst::Exx).unwrap();
        }
    }

    pub(crate) fn emit_epilogue(self, asm: &mut LirEmission) {
        if self.using_shadow {
            if self.save_iy {
                emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
            }
            if self.save_ix {
                emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
            }
            asm.emit_instruction(LirInst::Exx).unwrap();
            asm.emit_instruction(LirInst::ExAf).unwrap();
            return;
        }
        if self.save_shadow_bc || self.save_shadow_de || self.save_shadow_hl {
            asm.emit_instruction(LirInst::Exx).unwrap();
            if self.save_shadow_hl {
                emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
            if self.save_shadow_de {
                emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
            }
            if self.save_shadow_bc {
                emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
            }
            asm.emit_instruction(LirInst::Exx).unwrap();
        }
        if self.save_shadow_af {
            asm.emit_instruction(LirInst::ExAf).unwrap();
            emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
            asm.emit_instruction(LirInst::ExAf).unwrap();
        }
        emit_inst!(asm, Pop, b::r16(Reg16::IY)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::DE)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::BC)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::AF)).unwrap();
    }
}

pub(super) fn emit_function(
    env: &EmitGlobalEnv<'_>,
    func: &IrFunction,
    runtime_needs: &mut RuntimeNeeds,
    asm: &mut LirEmission,
) -> Result<(), String> {
    let program = env.program;
    let analysis = env.analysis;
    let layout = env.layout;
    let fa = &analysis.fns[func.id as usize];
    if super::bcd::try_emit_bcd_fast_fn(&env.opts, func, fa, layout, asm) {
        return Ok(());
    }
    if let Some(compiled) = analysis.vmir_fns.get(&func.id) {
        runtime_needs.record_vmir_fn(&compiled.vmir);
        let isr_frame = if func.interrupt_source.is_some() {
            let features = crate::features::Z80FeatureSet::resolve(program, &env.opts)?;
            let fn_clobber_mask = analysis
                .fn_clobbers
                .get(func.id as usize)
                .copied()
                .unwrap_or(compiled.clobber_mask);
            Some(IsrFramePlan::compute(
                func,
                fn_clobber_mask,
                false,
                false,
                features.any_fn_allows_shadow(program),
            )?)
        } else {
            None
        };
        let ovl_ctx = crate::vmir::lower::VmirOverlayCtx {
            plan: env.plan,
            resolved_overlay_syms: env.resolved_overlay_syms,
            pass1_placeholders: env.pass1_placeholders,
        };
        let emit_ctx = crate::vmir::lower::VmirEmitCtx {
            overlay: Some(&ovl_ctx),
            isr_frame,
            shared_muls: Some(env.shared_muls),
        };
        return crate::vmir::lower::emit_vmir_compiled_fn_with_ctx(
            program, compiled, layout, &emit_ctx, asm,
        );
    }
    Err(analysis
        .vmir_errors
        .get(&func.id)
        .cloned()
        .unwrap_or_else(|| format!("`{}` has no compiled code", func.name)))
}
