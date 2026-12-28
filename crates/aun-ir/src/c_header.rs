//! Shared C99/C11 header generator for linkable Aun modules (`aun-aarch64`, `aun-pi32v2`, `aun-wasm`).

use crate::backend::StateModel;
use crate::{IntType, IrProgram, IrType};
use std::fmt::Write as _;

/// Target-specific configuration for [`generate_c_header`].
#[derive(Debug, Clone)]
pub struct CHeaderConfig<'a> {
    /// Top-of-file comment text (without `/* ... */` delimiters).
    pub generator_banner: &'a str,
    /// Include guard prefix (e.g. `"AUN"` -> `AUN_<MODULE>_H`, `"AUN_WASM"` -> `AUN_WASM_<MODULE>_H`).
    pub guard_prefix: &'a str,
    pub module_name: &'a str,
    pub state_model: StateModel,
    pub total_state_size: u32,
    pub state_align: Option<u32>,
    pub max_stack_bytes: Option<u32>,
    /// Optional comment emitted above `typedef struct { ... } AunState;` in `StateModel::Context`.
    pub context_struct_comment: Option<&'a str>,
    /// `(element_c_type, element_bytes)` for `AunState._align[...]` in `StateModel::Context`.
    pub context_align_elem: Option<(&'a str, u32)>,
    pub cpp_extern_c: bool,
    pub include_stdbool: bool,
    /// When `true`, `IrType::Bool` maps to C99 `bool`; otherwise `uint8_t`.
    pub bool_as_c_bool: bool,
    /// When `true`, `Ref`/`VolatileRef` preserve element/const/volatile qualifiers; otherwise `void *`/`const void *`.
    pub typed_refs: bool,
    /// Fallback C type for unmapped aggregate/opaque IR types.
    pub fallback_ty: &'a str,
    /// When `true`, replaces `::` with `__` in unannotated exported function names.
    pub mangle_colons: bool,
    /// When `true`, lowers `IrType::Slice` parameters into `void *<name>_ptr, uint32_t <name>_len`.
    pub expand_slices: bool,
    /// Optional byte threshold above which return values use a hidden `void *sret` parameter.
    pub sret_threshold: Option<u32>,
}

fn c_type(ty: &IrType, cfg: &CHeaderConfig<'_>) -> String {
    match ty {
        IrType::Unit => "void".to_string(),
        IrType::Bool => if cfg.bool_as_c_bool {
            "bool"
        } else {
            "uint8_t"
        }
        .to_string(),
        IrType::Int(IntType::U8) => "uint8_t".to_string(),
        IrType::Int(IntType::I8) => "int8_t".to_string(),
        IrType::Int(IntType::U16) => "uint16_t".to_string(),
        IrType::Int(IntType::I16) => "int16_t".to_string(),
        IrType::Int(IntType::U32) => "uint32_t".to_string(),
        IrType::Int(IntType::I32) => "int32_t".to_string(),
        IrType::Fixed { base, .. } => c_type(&IrType::Int(*base), cfg),
        IrType::Handle(_) if cfg.typed_refs => "uint8_t".to_string(),
        IrType::Ref {
            mutable: true,
            inner,
        } => {
            if cfg.typed_refs {
                format!("{} *", c_pointee_type(inner, cfg))
            } else {
                "void *".to_string()
            }
        }
        IrType::Ref {
            mutable: false,
            inner,
        } => {
            if cfg.typed_refs {
                format!("const {} *", c_pointee_type(inner, cfg))
            } else {
                "const void *".to_string()
            }
        }
        IrType::VolatileRef {
            mutable: true,
            inner,
        } if cfg.typed_refs => format!("volatile {} *", c_pointee_type(inner, cfg)),
        IrType::VolatileRef {
            mutable: false,
            inner,
        } if cfg.typed_refs => format!("const volatile {} *", c_pointee_type(inner, cfg)),
        _ => cfg.fallback_ty.to_string(),
    }
}

fn c_pointee_type(ty: &IrType, cfg: &CHeaderConfig<'_>) -> String {
    match ty {
        IrType::Int(_) | IrType::Bool | IrType::Fixed { .. } | IrType::Handle(_) => c_type(ty, cfg),
        IrType::Array { elem, .. } => c_pointee_type(elem, cfg),
        _ => "uint8_t".to_string(),
    }
}

/// Generates a C99/C11 header describing the module's *Uchiguri* state buffer and exported `pub fn`s.
pub fn generate_c_header(program: &IrProgram, cfg: &CHeaderConfig<'_>) -> String {
    let guard_stem: String = cfg
        .module_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    let guard = format!("{}_{guard_stem}_H", cfg.guard_prefix);

    let mut out = String::new();
    let _ = writeln!(out, "/* {} */", cfg.generator_banner);
    let _ = writeln!(out, "#ifndef {guard}");
    let _ = writeln!(out, "#define {guard}");

    if cfg.include_stdbool {
        let _ = writeln!(out);
        let _ = writeln!(out, "#include <stdbool.h>");
        let _ = writeln!(out, "#include <stddef.h>");
        let _ = writeln!(out, "#include <stdint.h>\n");
    } else {
        let _ = writeln!(out, "#include <stdint.h>");
        let _ = writeln!(out, "#include <stddef.h>\n");
    }

    if cfg.cpp_extern_c {
        let _ = writeln!(out, "#ifdef __cplusplus");
        let _ = writeln!(out, "extern \"C\" {{");
        let _ = writeln!(out, "#endif\n");
    }

    let _ = writeln!(out, "#define AUN_STATE_SIZE {}u", cfg.total_state_size);
    if let Some(align) = cfg.state_align {
        let _ = writeln!(out, "#define AUN_STATE_ALIGN {align}u");
    }
    if let Some(max_stack) = cfg.max_stack_bytes {
        let _ = writeln!(out, "#define AUN_MAX_STACK_BYTES {max_stack}u");
    }
    let _ = writeln!(out);

    if cfg.state_model == StateModel::Context {
        if let Some((elem_ty, elem_bytes)) = cfg.context_align_elem {
            if let Some(comment) = cfg.context_struct_comment {
                let _ = writeln!(out, "/* {comment} */");
            }
            let _ = writeln!(out, "typedef struct {{");
            let _ = writeln!(
                out,
                "    {elem_ty} _align[{}];",
                cfg.total_state_size.div_ceil(elem_bytes)
            );
            let _ = writeln!(out, "}} AunState;\n");
            let _ = writeln!(out, "void aun_state_init(void *ctx);\n");
        } else {
            let _ = writeln!(out, "void aun_state_init(void *ctx);");
        }
    }

    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() || !(f.is_pub || f.export_name.is_some()) {
            continue;
        }
        let export = match &f.export_name {
            Some(name) => name.clone(),
            None if cfg.mangle_colons => f.name.replace("::", "__"),
            None => f.name.clone(),
        };
        let is_sret = cfg
            .sret_threshold
            .is_some_and(|limit| u32::from(program.type_size(&f.ret_ty)) > limit);
        let ret = if is_sret {
            "void".to_string()
        } else {
            c_type(&f.ret_ty, cfg)
        };
        let mut params = Vec::new();
        if cfg.state_model == StateModel::Context {
            params.push("void *ctx".to_string());
        }
        if is_sret {
            params.push("void *sret".to_string());
        }
        for i in 0..f.param_count {
            let loc = &f.locals[i];
            if cfg.expand_slices && matches!(loc.ty, IrType::Slice { .. }) {
                params.push(format!("void *{}_ptr", loc.name));
                params.push(format!("uint32_t {}_len", loc.name));
            } else {
                params.push(format!("{} {}", c_type(&loc.ty, cfg), loc.name));
            }
        }
        let param_list = if params.is_empty() {
            "void".to_string()
        } else {
            params.join(", ")
        };
        let _ = writeln!(out, "{ret} {export}({param_list});");
    }

    if cfg.cpp_extern_c {
        let _ = writeln!(out, "\n#ifdef __cplusplus");
        let _ = writeln!(out, "}}");
        let _ = writeln!(out, "#endif");
    }
    let _ = writeln!(out, "\n#endif /* {guard} */");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IrFunction, LocalSlot, Terminator};

    fn sample_program() -> IrProgram {
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "dsp::step".to_string(),
            param_count: 2,
            ret_ty: IrType::Bool,
            locals: vec![
                LocalSlot::new(
                    0,
                    "buf".to_string(),
                    IrType::Slice {
                        elem: Box::new(IrType::Int(IntType::I16)),
                        mutable: true,
                    },
                    false,
                ),
                LocalSlot::new(1, "gain".to_string(), IrType::Int(IntType::U16), false),
            ],
            blocks: vec![BasicBlock {
                id: 0,
                insts: Vec::new(),
                term: Terminator::Return(None),
            }],
            is_pub: true,
            ..Default::default()
        });
        prog
    }

    #[test]
    fn generates_native_context_header_with_aun_state_and_extern_c() {
        let prog = sample_program();
        let hdr = generate_c_header(
            &prog,
            &CHeaderConfig {
                generator_banner: "Generated by aun-aarch64 — do not edit manually.",
                guard_prefix: "AUN",
                module_name: "my-synth",
                state_model: StateModel::Context,
                total_state_size: 24,
                state_align: Some(16),
                max_stack_bytes: Some(64),
                context_struct_comment: Some("Caller-owned Uchiguri state buffer."),
                context_align_elem: Some(("uint64_t", 8)),
                cpp_extern_c: true,
                include_stdbool: true,
                bool_as_c_bool: true,
                typed_refs: true,
                fallback_ty: "void *",
                mangle_colons: false,
                expand_slices: false,
                sret_threshold: None,
            },
        );
        assert!(hdr.contains("#ifndef AUN_MY_SYNTH_H"));
        assert!(hdr.contains("#define AUN_STATE_SIZE 24u"));
        assert!(hdr.contains("#define AUN_STATE_ALIGN 16u"));
        assert!(hdr.contains("#define AUN_MAX_STACK_BYTES 64u"));
        assert!(hdr.contains("uint64_t _align[3];"));
        assert!(hdr.contains("void aun_state_init(void *ctx);"));
        assert!(hdr.contains("bool dsp::step(void *ctx, void * buf, uint16_t gain);"));
        assert!(hdr.contains("extern \"C\" {"));
    }

    #[test]
    fn generates_wasm_header_with_slice_expansion_and_colons_mangled() {
        let prog = sample_program();
        let hdr = generate_c_header(
            &prog,
            &CHeaderConfig {
                generator_banner: "Generated by aun-wasm (WebAssembly wasm32)",
                guard_prefix: "AUN_WASM",
                module_name: "synth",
                state_model: StateModel::StaticBss,
                total_state_size: 16,
                state_align: None,
                max_stack_bytes: None,
                context_struct_comment: None,
                context_align_elem: None,
                cpp_extern_c: false,
                include_stdbool: false,
                bool_as_c_bool: false,
                typed_refs: false,
                fallback_ty: "uint32_t",
                mangle_colons: true,
                expand_slices: true,
                sret_threshold: Some(4),
            },
        );
        assert!(hdr.contains("#ifndef AUN_WASM_SYNTH_H"));
        assert!(hdr.contains("#define AUN_STATE_SIZE 16u"));
        assert!(hdr.contains("uint8_t dsp__step(void *buf_ptr, uint32_t buf_len, uint16_t gain);"));
    }
}
