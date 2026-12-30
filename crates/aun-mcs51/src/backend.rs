//! [`TargetBackend`] implementation for `aun-mcs51`.

use crate::{CompileOptions, compile_mcs51};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, TargetBackend,
    format_plain_sym_table,
};
use aun_ir::{IrProgram, TargetArch};
use std::fmt::Write as _;

pub struct Mcs51Backend;

impl TargetBackend for Mcs51Backend {
    fn arch(&self) -> TargetArch {
        TargetArch::Mcs51
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let _fmt = self.spec().validate_build_options(opts)?;
        let mut mcs_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        mcs_opts.check_bounds = opts.checks.bounds;
        mcs_opts.check_transitions = opts.checks.transitions;
        mcs_opts.check_overflow = opts.checks.overflow;
        mcs_opts.check_bank = opts.checks.bank;
        mcs_opts.check_asserts = opts.checks.asserts;
        mcs_opts.check_range = opts.checks.range;
        if let Some(addr) = opts.code_origin {
            mcs_opts.code_origin = addr;
        }
        mcs_opts.allow_budget_overflow = opts.memory_report || opts.memory_report_full;
        let out = compile_mcs51(program, mcs_opts)?;
        let report = (opts.memory_report || opts.memory_report_full)
            .then(|| out.memory_report.format(opts.memory_report_full));
        if !out.memory_report.budget_errors.is_empty() {
            return Ok(BuildArtifacts {
                report,
                budget_errors: out.memory_report.budget_errors,
                ..Default::default()
            });
        }
        let stem = &opts.stem;
        let sym_txt = format_plain_sym_table(
            out.symbols.iter().map(|(k, &v)| (k.as_str(), u32::from(v))),
            self.spec().sym_addr_hex_width,
        );
        Ok(BuildArtifacts {
            files: vec![
                EmittedFile::new(
                    format!("{stem}.ihx"),
                    out.intel_hex.into_bytes(),
                    Some("ihx"),
                ),
                EmittedFile::new(format!("{stem}.bin"), out.resident_bin.clone(), Some("bin")),
                EmittedFile::new(format!("{stem}.elf"), out.elf_bytes, Some("elf")),
                EmittedFile::new(
                    format!("{stem}.asm"),
                    out.asm_listing.into_bytes(),
                    Some("asm"),
                ),
                EmittedFile::new(format!("{stem}.sym"), sym_txt.into_bytes(), Some("sym")),
            ],
            summary: format!(
                "aun build (mcs51): {} bytes (Data {} B, XData {} B, max stack {} B, SP=0x{:02X})",
                out.resident_bin.len(),
                out.data_bytes,
                out.xdata_bytes,
                out.idata_stack_bytes,
                out.sp_init,
            ),
            report,
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let mcs_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_mcs51(program, mcs_opts)?;
        let mut text = String::new();
        if let Some(ref target_fn) = opts.tstates_fn {
            let cyc_opt = out.fn_cycles.get(target_fn).copied();
            let wcet_opt = out.fn_wcet_cycles.get(target_fn).copied();
            if cyc_opt.is_none() && wcet_opt.is_none() {
                return Err(format!(
                    "function `{target_fn}` not found in `{}`",
                    opts.source_path
                ));
            }
            let addr = out
                .symbols
                .get(target_fn)
                .or_else(|| {
                    out.symbols
                        .get(&format!("__fn_{}", target_fn.replace("::", "__")))
                })
                .copied()
                .unwrap_or(0);
            match (cyc_opt, wcet_opt) {
                (Some(c), Some(w)) => {
                    let _ = writeln!(
                        text,
                        "{target_fn} @ 0x{addr:04X}: {c} 1T-cycles static span sum (WCET: {w} 1T-cycles)"
                    );
                }
                (Some(c), None) => {
                    let _ = writeln!(
                        text,
                        "{target_fn} @ 0x{addr:04X}: {c} 1T-cycles static span sum (WCET: unbounded)"
                    );
                }
                (None, Some(w)) => {
                    let _ = writeln!(text, "{target_fn} @ 0x{addr:04X}: WCET {w} 1T-cycles");
                }
                (None, None) => unreachable!(),
            }
            return Ok(InspectReport { text });
        }

        let _ = writeln!(
            text,
            "=== Aun Inspect (MCS-51 / CH559): {} ===",
            opts.source_path
        );
        let _ = writeln!(text, "Code ROM:    {} bytes", out.resident_bin.len());
        let _ = writeln!(
            text,
            "Data RAM:    {} bytes (SP init @ 0x{:02X})",
            out.data_bytes, out.sp_init
        );
        let _ = writeln!(text, "IData Stack: {} bytes max", out.idata_stack_bytes);
        let _ = writeln!(text, "XData RAM:   {} bytes", out.xdata_bytes);
        if !out.fn_cycles.is_empty() {
            let _ = writeln!(text, "\nFunctions (1T E8051 cycles):");
            let mut fns: Vec<(&String, &u32)> = out.fn_cycles.iter().collect();
            fns.sort_by(|a, b| a.0.cmp(b.0));
            for (name, cyc) in fns {
                match out.fn_wcet_cycles.get(name) {
                    Some(w) => {
                        let _ = writeln!(text, "  {name:<24} {cyc} cycles (WCET: {w})");
                    }
                    None => {
                        let _ = writeln!(text, "  {name:<24} {cyc} cycles (WCET: unbounded)");
                    }
                }
            }
        }
        let _ = writeln!(text, "\nSymbols:");
        let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
        syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
        for (name, addr) in syms {
            let _ = writeln!(text, "  0x{addr:04X}  {name}");
        }
        Ok(InspectReport { text })
    }
}
