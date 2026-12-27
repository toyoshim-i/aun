//! [`TargetBackend`] implementation for `aun-arm`.

use crate::{CompileOptions, compile_arm};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, TargetBackend,
    format_plain_sym_table,
};
use aun_ir::{IrProgram, TargetArch};
use std::path::Path;

pub struct ArmBackend;

impl TargetBackend for ArmBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::Arm
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let _fmt = self.spec().validate_build_options(opts)?;
        let mut arm_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        arm_opts.check_bounds = opts.checks.bounds;
        arm_opts.check_transitions = opts.checks.transitions;
        arm_opts.check_overflow = opts.checks.overflow;
        arm_opts.check_bank = opts.checks.bank;
        arm_opts.check_asserts = opts.checks.asserts;
        arm_opts.check_range = opts.checks.range;
        let out = compile_arm(program, arm_opts)?;
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), v)),
            self.spec().sym_addr_hex_width,
        );
        let mut files = Vec::new();
        files.push(EmittedFile::new(
            format!("{stem}.bin"),
            out.resident_bin,
            None,
        ));
        for (name, bytes) in out.overlay_images {
            files.push(EmittedFile::new(
                format!("{stem}.overlay.{name}.bin"),
                bytes,
                None,
            ));
        }
        if let Some(uf2) = out.uf2_bytes {
            files.push(EmittedFile::new(format!("{stem}.uf2"), uf2, None));
        }
        files.push(EmittedFile::new(format!("{stem}.elf"), out.elf_bytes, None));
        files.push(EmittedFile::new(
            format!("{stem}.asm"),
            out.asm_listing.into_bytes(),
            None,
        ));
        files.push(EmittedFile::new(
            format!("{stem}.sym"),
            sym_txt.into_bytes(),
            None,
        ));
        let out_dir = opts.display_out_dir.as_deref().unwrap_or(Path::new("."));
        let uf2_path = out_dir.join(format!("{stem}.uf2"));
        Ok(BuildArtifacts {
            files,
            summary: format!(
                "built arm({:?}): {} ({} B XIP, {} B SRAM code, {} B SRAM data, {} B max stack)",
                out.variant,
                uf2_path.display(),
                out.xip_used_bytes,
                out.sram_code_bytes,
                out.sram_data_bytes,
                out.max_stack_bytes,
            ),
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let arm_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_arm(program, arm_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: arm ({:?})\n  XIP code:  {} bytes\n  SRAM code: {} bytes\n  SRAM data: {} bytes\n  MaxStack:  {} bytes\n",
                out.variant,
                out.xip_used_bytes,
                out.sram_code_bytes,
                out.sram_data_bytes,
                out.max_stack_bytes,
            ),
        })
    }
}
