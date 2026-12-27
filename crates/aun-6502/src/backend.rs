//! [`TargetBackend`] implementation for `aun-6502`.

use crate::{CompileOptions, compile_mos6502};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, TargetBackend,
    format_plain_sym_table,
};
use aun_ir::{IrProgram, Mos6502Variant, TargetArch, TargetCpu};

pub struct Mos6502Backend;

impl TargetBackend for Mos6502Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::Mos6502
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let _fmt = self.spec().validate_build_options(opts)?;
        let mut m65_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        m65_opts.check_bounds = opts.checks.bounds;
        m65_opts.check_transitions = opts.checks.transitions;
        m65_opts.check_overflow = opts.checks.overflow;
        m65_opts.check_bank = opts.checks.bank;
        m65_opts.check_asserts = opts.checks.asserts;
        m65_opts.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            m65_opts.code_origin = addr;
        }
        match program.target.as_ref().and_then(|t| t.resolved_cpu().ok()) {
            Some(TargetCpu::Mos6502(Mos6502Variant::Rp2a03)) => {
                m65_opts.nes_header = Some(aun_link::NesHeaderConfig::nrom_32k(0));
            }
            Some(TargetCpu::Mos6502(Mos6502Variant::HuC6280)) => {
                m65_opts.pce_header = Some(aun_link::PceHeaderConfig::default());
            }
            _ => {}
        }
        let out = compile_mos6502(program, m65_opts)?;
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), u32::from(v))),
            self.spec().sym_addr_hex_width,
        );
        let mut files = Vec::new();
        if let Some(nes) = out.nes_rom {
            files.push(EmittedFile::new(format!("{stem}.nes"), nes, Some("nes")));
        }
        if let Some(pce) = out.pce_rom {
            files.push(EmittedFile::new(format!("{stem}.pce"), pce, Some("pce")));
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
                "aun build (mos6502/{:?}): {bin_len} bytes (ZP {} B, RAM {} B, max stack {} B)",
                out.variant, out.zp_bytes, out.ram_bytes, out.max_stack_bytes,
            ),
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let m65_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_mos6502(program, m65_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: mos6502 ({:?})\n  PRG size: {} bytes\n  ZeroPage: {} bytes\n  RAM:      {} bytes\n  MaxStack: {} bytes\n",
                out.variant,
                out.resident_bin.len(),
                out.zp_bytes,
                out.ram_bytes,
                out.max_stack_bytes,
            ),
        })
    }
}
