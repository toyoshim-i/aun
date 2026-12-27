//! [`TargetBackend`] implementation for `aun-aarch64`.

use crate::{AsmDialect, CompileOptions, StateModel, compile_aarch64};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, OutputFormat,
    TargetBackend,
};
use aun_ir::{IrProgram, TargetArch};
use std::path::Path;

pub struct Aarch64Backend;

impl TargetBackend for Aarch64Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::Aarch64
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let fmt = self.spec().validate_build_options(opts)?;
        let dialect = match fmt {
            OutputFormat::ElfS => AsmDialect::Elf,
            OutputFormat::DarwinS => AsmDialect::Darwin,
            other => {
                return Err(format!(
                    "unsupported `--format {}` for target `aarch64` (supported: darwin-s, elf-s)",
                    other.as_str()
                ));
            }
        };
        let state_model = if opts.context_mode {
            StateModel::Context
        } else {
            StateModel::StaticBss
        };
        let a64_opts = CompileOptions {
            release: opts.release,
            dialect,
            state_model,
            module_name: opts.stem.clone(),
            check_overflow: opts.checks.overflow,
            check_bounds: opts.checks.bounds,
            check_transitions: opts.checks.transitions,
            check_bank: opts.checks.bank,
            check_asserts: opts.checks.asserts,
            check_range: opts.checks.range,
        };
        let out = compile_aarch64(program, a64_opts)?;
        let stem = &opts.stem;
        let out_dir = opts.display_out_dir.as_deref().unwrap_or(Path::new("."));
        let asm_path = out_dir.join(format!("{stem}.s"));
        let hdr_path = out_dir.join(format!("{stem}.h"));
        Ok(BuildArtifacts {
            files: vec![
                EmittedFile::new(format!("{stem}.s"), out.asm_listing.into_bytes(), None),
                EmittedFile::new(format!("{stem}.h"), out.c_header.into_bytes(), None),
            ],
            summary: format!(
                "built aarch64({:?}, {:?}, {:?}): {}, {} ({} B state, {} B max stack)",
                out.variant,
                out.dialect,
                out.state_model,
                asm_path.display(),
                hdr_path.display(),
                out.state_size_bytes,
                out.max_stack_bytes,
            ),
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let a64_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_aarch64(program, a64_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: aarch64 ({:?}, {:?})\n  State RAM: {} bytes\n  MaxStack:  {} bytes\n",
                out.variant, out.state_model, out.state_size_bytes, out.max_stack_bytes,
            ),
        })
    }
}
