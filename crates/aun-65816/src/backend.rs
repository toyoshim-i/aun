//! [`TargetBackend`] implementation for `aun-65816`.

use crate::{CompileOptions, compile_wdc65816};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, TargetBackend,
    format_plain_sym_table,
};
use aun_ir::{IrProgram, TargetArch, TargetCpu, Wdc65816Variant};

pub struct Wdc65816Backend;

impl TargetBackend for Wdc65816Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::Wdc65816
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let _fmt = self.spec().validate_build_options(opts)?;
        let mut s_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        s_opts.check_bounds = opts.checks.bounds;
        s_opts.check_transitions = opts.checks.transitions;
        s_opts.check_overflow = opts.checks.overflow;
        s_opts.check_bank = opts.checks.bank;
        s_opts.check_asserts = opts.checks.asserts;
        s_opts.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            s_opts.code_origin = addr;
        }
        if matches!(
            program.target.as_ref().and_then(|t| t.resolved_cpu().ok()),
            Some(TargetCpu::Wdc65816(Wdc65816Variant::Ricoh5a22))
        ) {
            s_opts.sfc_header = Some(aun_link::SfcHeaderConfig::lorom_32k(
                opts.stem.to_ascii_uppercase(),
            ));
        }
        let out = compile_wdc65816(program, s_opts)?;
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), u32::from(v))),
            self.spec().sym_addr_hex_width,
        );
        let mut files = Vec::new();
        if let Some(sfc) = out.sfc_rom {
            files.push(EmittedFile::new(format!("{stem}.sfc"), sfc, Some("sfc")));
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
                "aun build (wdc65816/{:?}): {bin_len} bytes (DP {} B, WRAM {} B, max stack {} B)",
                out.variant, out.dp_bytes, out.ram_bytes, out.max_stack_bytes,
            ),
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let s_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_wdc65816(program, s_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: wdc65816 ({:?})\n  ROM size: {} bytes\n  DirectPg: {} bytes\n  WRAM:     {} bytes\n  MaxStack: {} bytes\n",
                out.variant,
                out.resident_bin.len(),
                out.dp_bytes,
                out.ram_bytes,
                out.max_stack_bytes,
            ),
        })
    }
}
