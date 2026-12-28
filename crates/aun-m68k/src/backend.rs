//! [`TargetBackend`] implementation for `aun-m68k`.

use crate::{CompileOptions, compile_m68k};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, OutputFormat,
    TargetBackend, format_plain_sym_table,
};
use aun_ir::{IrProgram, TargetArch};

pub struct M68kBackend;

impl TargetBackend for M68kBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::M68k
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let fmt = self.spec().validate_build_options(opts)?;
        let mut m68_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        m68_opts.check_bounds = opts.checks.bounds;
        m68_opts.check_transitions = opts.checks.transitions;
        m68_opts.check_overflow = opts.checks.overflow;
        m68_opts.check_bank = opts.checks.bank;
        m68_opts.check_asserts = opts.checks.asserts;
        m68_opts.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            m68_opts.code_origin = u32::from(addr);
        }
        if fmt == OutputFormat::Md {
            m68_opts.md_header = Some(aun_link::MdHeaderConfig::new(
                opts.stem.to_ascii_uppercase(),
            ));
        } else if fmt == OutputFormat::X {
            m68_opts.x68k_exec = true;
            if opts.code_origin.is_none() {
                m68_opts.code_origin = 0;
            }
        }
        let out = compile_m68k(program, m68_opts)?;
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), v)),
            self.spec().sym_addr_hex_width,
        );
        let mut files = Vec::new();
        let x68k_len = out.x68k_x.as_ref().map(Vec::len);
        if let Some(x_exe) = out.x68k_x {
            files.push(EmittedFile::new(format!("{stem}.x"), x_exe, Some("x")));
        }
        if let Some(md) = out.md_rom {
            files.push(EmittedFile::new(format!("{stem}.md"), md, Some("md")));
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
        let summary = if let Some(xlen) = x68k_len {
            format!(
                "aun build (m68k/{:?}, Human68k .X): {xlen} bytes (image {bin_len} B, RAM {} B, max stack {} B)",
                out.variant, out.ram_bytes, out.max_stack_bytes,
            )
        } else {
            format!(
                "aun build (m68k/{:?}): {bin_len} bytes (RAM {} B, max stack {} B)",
                out.variant, out.ram_bytes, out.max_stack_bytes,
            )
        };
        Ok(BuildArtifacts {
            files,
            summary,
            warnings: out.warnings,
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let m68_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_m68k(program, m68_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: m68k ({:?})\n  Code size: {} bytes\n  RAM:       {} bytes\n  MaxStack:  {} bytes\n",
                out.variant,
                out.resident_bin.len(),
                out.ram_bytes,
                out.max_stack_bytes,
            ),
        })
    }
}
