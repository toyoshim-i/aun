//! [`TargetBackend`] implementation for `aun-wasm`.

use crate::{CompileOptions, StateModel, WasmOutputFormat, compile_wasm};
use aun_ir::backend::{
    BuildArtifacts, BuildOptions, EmittedFile, InspectOptions, InspectReport, OutputFormat,
    TargetBackend,
};
use aun_ir::{IrProgram, TargetArch};
use std::path::Path;

pub struct WasmBackend;

impl TargetBackend for WasmBackend {
    fn arch(&self) -> TargetArch {
        TargetArch::Wasm32
    }

    fn build(
        &self,
        program: &mut IrProgram,
        opts: &BuildOptions,
    ) -> Result<BuildArtifacts, String> {
        let fmt = self.spec().validate_build_options(opts)?;
        let wasm_fmt = match fmt {
            OutputFormat::Wasm => WasmOutputFormat::Standalone,
            OutputFormat::WasmObj => WasmOutputFormat::RelocatableObj,
            other => {
                return Err(format!(
                    "unsupported `--format {}` for target `wasm32` (supported: wasm, wasm-o)",
                    other.as_str()
                ));
            }
        };
        let state_model = if opts.context_mode {
            StateModel::Context
        } else {
            StateModel::StaticBss
        };
        let wasm_opts = CompileOptions {
            release: opts.release,
            state_model,
            format: wasm_fmt,
            module_stem: opts.stem.clone(),
            check_overflow: opts.checks.overflow,
            check_bounds: opts.checks.bounds,
            check_transitions: opts.checks.transitions,
            check_bank: opts.checks.bank,
            check_asserts: opts.checks.asserts,
            check_range: opts.checks.range,
        };
        let out = compile_wasm(program, wasm_opts)?;
        let stem = &opts.stem;
        let out_dir = opts.display_out_dir.as_deref().unwrap_or(Path::new("."));
        let hdr_path = out_dir.join(format!("{stem}.h"));
        let mut files = vec![EmittedFile::new(
            format!("{stem}.h"),
            out.c_header.into_bytes(),
            None,
        )];
        let wasm_len = out.wasm_bytes.len();
        let summary = match wasm_fmt {
            WasmOutputFormat::Standalone => {
                let wasm_path = out_dir.join(format!("{stem}.wasm"));
                let wat_path = out_dir.join(format!("{stem}.wat"));
                let dts_path = out_dir.join(format!("{stem}.d.ts"));
                files.push(EmittedFile::new(
                    format!("{stem}.wasm"),
                    out.wasm_bytes,
                    None,
                ));
                files.push(EmittedFile::new(
                    format!("{stem}.wat"),
                    out.wat_text.into_bytes(),
                    None,
                ));
                files.push(EmittedFile::new(
                    format!("{stem}.d.ts"),
                    out.dts_text.into_bytes(),
                    None,
                ));
                format!(
                    "built wasm32({:?}, {:?}): {} ({wasm_len} B), {}, {}, {} ({} B state, {} pages)",
                    out.variant,
                    out.state_model,
                    wasm_path.display(),
                    wat_path.display(),
                    dts_path.display(),
                    hdr_path.display(),
                    out.state_bytes,
                    out.initial_pages,
                )
            }
            WasmOutputFormat::RelocatableObj => {
                let obj_path = out_dir.join(format!("{stem}.o"));
                let rs_path = out_dir.join(format!("{stem}.rs"));
                files.push(EmittedFile::new(format!("{stem}.o"), out.wasm_bytes, None));
                files.push(EmittedFile::new(
                    format!("{stem}.rs"),
                    out.rust_ffi.into_bytes(),
                    None,
                ));
                format!(
                    "built wasm32({:?}, {:?}, relocatable): {} ({wasm_len} B), {}, {} ({} B state)",
                    out.variant,
                    out.state_model,
                    obj_path.display(),
                    rs_path.display(),
                    hdr_path.display(),
                    out.state_bytes,
                )
            }
        };
        Ok(BuildArtifacts {
            files,
            summary,
            ..Default::default()
        })
    }

    fn inspect(&self, program: &IrProgram, opts: &InspectOptions) -> Result<InspectReport, String> {
        self.spec().validate_inspect_options(opts)?;
        let w_opts = if opts.release {
            CompileOptions::release()
        } else {
            CompileOptions::debug()
        };
        let out = compile_wasm(program, w_opts)?;
        Ok(InspectReport {
            text: format!(
                "Target: wasm32 ({:?}, {:?})\n  Wasm:      {} bytes\n  RoData:    {} bytes\n  State RAM: {} bytes ({} pages)\n",
                out.variant,
                out.state_model,
                out.wasm_bytes.len(),
                out.rodata_bytes,
                out.state_bytes,
                out.initial_pages,
            ),
        })
    }
}
