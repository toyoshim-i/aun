//! [`TargetBackend`] implementation for `aun-spc700`.

use crate::{CompileOptions, compile_spc700};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, TargetBackend,
    format_plain_sym_table,
};
use aun_ir::{IrProgram, TargetArch};

pub struct Spc700Backend;

impl TargetBackend for Spc700Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::Spc700
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let _fmt = self.spec().validate_build_options(opts)?;
        let mut spc_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        spc_opts.check_bounds = opts.checks.bounds;
        spc_opts.check_transitions = opts.checks.transitions;
        spc_opts.check_overflow = opts.checks.overflow;
        spc_opts.check_bank = opts.checks.bank;
        spc_opts.check_asserts = opts.checks.asserts;
        spc_opts.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            spc_opts.code_origin = addr;
        }
        spc_opts.spc_header = Some(aun_link::SpcHeaderConfig::new(
            opts.stem.to_ascii_uppercase(),
            spc_opts.code_origin,
        ));
        let out = compile_spc700(program, spc_opts)?;
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), u32::from(v))),
            self.spec().sym_addr_hex_width,
        );
        let mut files = Vec::new();
        if let Some(spc) = out.spc_file {
            files.push(EmittedFile::new(format!("{stem}.spc"), spc, Some("spc")));
        }
        let bin_len = out.resident_bin.len();
        files.push(EmittedFile::new(
            format!("{stem}.bin"),
            out.resident_bin,
            Some("bin"),
        ));
        files.push(EmittedFile::new(
            format!("{stem}.elf"),
            out.elf_bytes,
            Some("elf"),
        ));
        files.push(EmittedFile::new(
            format!("{stem}.asm"),
            out.asm_listing.into_bytes(),
            Some("asm"),
        ));
        files.push(EmittedFile::new(
            format!("{stem}.sym"),
            sym_txt.into_bytes(),
            Some("sym"),
        ));
        Ok(BuildArtifacts {
            files,
            summary: format!(
                "aun build (spc700): {bin_len} bytes (DP {} B, ARAM {} B, max stack {} B)",
                out.dp_bytes, out.aram_bytes, out.max_stack_bytes,
            ),
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let spc_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_spc700(program, spc_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: spc700 ({:?})\n  Code size: {} bytes\n  DirectPg:  {} bytes\n  ARAM:      {} bytes\n  MaxStack:  {} bytes\n",
                out.variant,
                out.resident_bin.len(),
                out.dp_bytes,
                out.aram_bytes,
                out.max_stack_bytes,
            ),
        })
    }
}
