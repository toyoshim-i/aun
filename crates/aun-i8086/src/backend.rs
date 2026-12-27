//! [`TargetBackend`] implementation for `aun-i8086`.

use crate::{CompileOptions, compile_i8086};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, OutputFormat,
    TargetBackend, format_plain_sym_table,
};
use aun_ir::{IrProgram, TargetArch};

pub struct I8086Backend;

impl TargetBackend for I8086Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::I8086
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let fmt = self.spec().validate_build_options(opts)?;
        let mut x86_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        x86_opts.check_bounds = opts.checks.bounds;
        x86_opts.check_transitions = opts.checks.transitions;
        x86_opts.check_overflow = opts.checks.overflow;
        x86_opts.check_bank = opts.checks.bank;
        x86_opts.check_asserts = opts.checks.asserts;
        x86_opts.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            x86_opts.code_origin = addr;
        }
        if fmt == OutputFormat::Com {
            x86_opts.emit_dos_com = true;
        }
        let out = compile_i8086(program, x86_opts)?;
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), u32::from(v))),
            self.spec().sym_addr_hex_width,
        );
        let mut files = Vec::new();
        if let Some(com) = out.dos_com {
            files.push(EmittedFile::new(format!("{stem}.com"), com, Some("com")));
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
                "aun build (i8086/{:?}): {bin_len} bytes (RAM {} B, max stack {} B)",
                out.variant, out.ram_bytes, out.max_stack_bytes,
            ),
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let x86_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_i8086(program, x86_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: i8086 ({:?})\n  Code size: {} bytes\n  RAM:       {} bytes\n  MaxStack:  {} bytes\n",
                out.variant,
                out.resident_bin.len(),
                out.ram_bytes,
                out.max_stack_bytes,
            ),
        })
    }
}
