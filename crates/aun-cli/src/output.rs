use crate::diag::offset_to_line_col;
use aun_ir::IrProgram;
use aun_z80::LinkOutput;
use std::fmt::Write as _;

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn format_sym_file(
    path: &str,
    src: &str,
    program: &IrProgram,
    out: &LinkOutput,
) -> String {
    let mut buf = String::new();
    let _ = writeln!(buf, "; Aun symbol table for {path}");
    let _ = writeln!(buf, "; Code symbols");
    let mut syms: Vec<(&String, &u16)> = out.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    for (name, addr) in syms {
        let _ = writeln!(buf, "0x{addr:04X} {name}");
    }

    if !out.globals.is_empty() {
        let _ = writeln!(buf, "\n; Globals (RAM)");
        for g in &out.globals {
            let _ = writeln!(buf, "0x{:04X} {} ; {} bytes", g.addr, g.name, g.size);
        }
    }

    if !program.sites.is_empty() {
        let _ = writeln!(buf, "\n; Panic sites");
        for (idx, span) in program.sites.iter().enumerate() {
            let (line, col) = offset_to_line_col(src, span.start);
            let _ = writeln!(
                buf,
                "site {idx} {path}:{line}:{col} span={}..{}",
                span.start, span.end
            );
        }
    }

    buf
}

pub(crate) fn overlay_file_stem(
    ovl: &aun_z80::OverlayOutput,
    all: &[aun_z80::OverlayOutput],
) -> String {
    let san = ovl.state_name.replace("::", "__").to_ascii_lowercase();
    let is_first = all
        .iter()
        .find(|o| o.state_name == ovl.state_name)
        .is_some_and(|first| first.id == ovl.id);
    if is_first {
        format!("ovl_{san}")
    } else {
        let sp_san = ovl.space_name.to_ascii_lowercase();
        format!("ovl_{san}_{sp_san}")
    }
}

pub(crate) fn stack_json(value: Option<u16>) -> String {
    value.map_or_else(|| "null".into(), |n| n.to_string())
}
pub(crate) fn stack_text(value: Option<u16>) -> String {
    aun_z80::stack_depth::format_bound(value)
}

pub(crate) fn format_manifest_json(
    path: &str,
    src: &str,
    program: &IrProgram,
    out: &LinkOutput,
) -> String {
    let mut buf = String::new();
    let _ = writeln!(buf, "{{");
    let _ = writeln!(buf, "  \"source\": \"{}\",", json_escape(path));
    let _ = writeln!(buf, "  \"code_origin\": \"0x{:04X}\",", out.code_origin);
    let _ = writeln!(buf, "  \"binary_size\": {},", out.resident_bin.len());
    let _ = writeln!(
        buf,
        "  \"max_stack_bytes\": {},",
        stack_json(out.max_stack_bytes)
    );
    let _ = writeln!(buf, "  \"total_tstates\": {},", out.total_tstates);

    let mut res_sym_sizes: Vec<(&str, usize)> = out
        .memory_report
        .resident_all
        .iter()
        .map(|e| (e.name.as_str(), e.bytes))
        .collect();
    res_sym_sizes.sort_by_key(|&(n, _)| n);
    let _ = writeln!(buf, "  \"resident_symbol_sizes\": {{");
    for (i, (name, bytes)) in res_sym_sizes.iter().enumerate() {
        let comma = if i + 1 == res_sym_sizes.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(buf, "    \"{}\": {bytes}{comma}", json_escape(name));
    }
    let _ = writeln!(buf, "  }},");

    let _ = writeln!(
        buf,
        "  \"known_stack_bytes\": {},",
        out.stack_analysis.known_stack_bytes
    );
    let _ = writeln!(buf, "  \"stack_function_bounds\": {{");
    for (i, (symbol, bytes)) in out.stack_analysis.function_bounds.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.function_bounds.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(buf, "    \"{}\": {}{comma}", json_escape(symbol), bytes);
    }
    let _ = writeln!(buf, "  }},");
    let _ = writeln!(buf, "  \"stack_function_local_bounds\": {{");
    for (i, (symbol, bytes)) in out.stack_analysis.function_local_bounds.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.function_local_bounds.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(buf, "    \"{}\": {}{comma}", json_escape(symbol), bytes);
    }
    let _ = writeln!(buf, "  }},");
    let _ = writeln!(buf, "  \"stack_enforced_recursions\": [");
    for (i, r) in out.stack_analysis.enforced_recursions.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.enforced_recursions.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"symbol\": \"{}\", \"max_depth\": {}, \"per_frame_bytes\": {}, \"total_bytes\": {} }}{comma}",
            json_escape(&r.symbol),
            r.max_depth,
            r.per_frame_bytes,
            r.total_bytes
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_unknowns\": [");
    for (i, unknown) in out.stack_analysis.unknowns.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.unknowns.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"symbol\": \"{}\", \"reason\": \"{}\" }}{comma}",
            json_escape(&unknown.symbol),
            json_escape(&unknown.reason)
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_verified_targets\": [");
    for (i, (sym, limit)) in out.stack_analysis.verified_targets.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.verified_targets.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"sym\": \"{}\", \"limit\": {limit} }}{comma}",
            json_escape(sym)
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_roots\": [");
    for (i, ((sym, sp), bytes)) in out.stack_analysis.switch_roots.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.switch_roots.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"sym\": \"{}\", \"sp\": {sp}, \"bytes\": {bytes} }}{comma}",
            json_escape(sym)
        );
    }
    let _ = writeln!(buf, "  ],");
    let _ = writeln!(buf, "  \"stack_assumptions\": [");
    for (i, assumption) in out.stack_analysis.assumptions.iter().enumerate() {
        let comma = if i + 1 == out.stack_analysis.assumptions.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            buf,
            "    {{ \"symbol\": \"{}\", \"detail\": \"{}\" }}{comma}",
            json_escape(&assumption.symbol),
            json_escape(&assumption.detail)
        );
    }
    let _ = writeln!(buf, "  ],");

    // Uchiguri RAM section
    let _ = writeln!(buf, "  \"uchiguri_ram\": {{");
    let _ = writeln!(buf, "    \"base\": \"0x{:04X}\",", out.ram_base);
    let _ = writeln!(buf, "    \"overlay_base\": \"0x{:04X}\",", out.overlay_base);
    let _ = writeln!(buf, "    \"end\": \"0x{:04X}\",", out.ram_end);
    let _ = writeln!(buf, "    \"bytes\": {},", out.ram_bytes);

    let _ = writeln!(buf, "    \"globals\": [");
    for (i, g) in out.globals.iter().enumerate() {
        let comma = if i + 1 < out.globals.len() { "," } else { "" };
        let _ = writeln!(
            buf,
            "      {{ \"name\": \"{}\", \"addr\": \"0x{:04X}\", \"size\": {} }}{comma}",
            json_escape(&g.name),
            g.addr,
            g.size
        );
    }
    let _ = writeln!(buf, "    ],");

    let _ = writeln!(buf, "    \"functions\": [");
    for (i, f) in out.fn_frames.iter().enumerate() {
        let comma = if i + 1 < out.fn_frames.len() { "," } else { "" };
        let _ = writeln!(
            buf,
            "      {{ \"name\": \"{}\", \"locals_base\": \"0x{:04X}\", \"locals_size\": {}, \"scratch_base\": \"0x{:04X}\", \"scratch_size\": {}, \"stack_depth\": {} }}{comma}",
            json_escape(&f.name),
            f.locals_base,
            f.locals_size,
            f.scratch_base,
            f.scratch_size,
            stack_json(f.stack_depth)
        );
    }
    let _ = writeln!(buf, "    ]");
    let _ = writeln!(buf, "  }},");

    // Function T-states
    let mut fn_ts: Vec<(&String, &u32)> = out.fn_tstates.iter().collect();
    fn_ts.sort_by(|a, b| a.0.cmp(b.0));
    let _ = writeln!(buf, "  \"function_tstates\": {{");
    for (i, (name, ts)) in fn_ts.iter().enumerate() {
        let comma = if i + 1 < fn_ts.len() { "," } else { "" };
        let _ = writeln!(buf, "    \"{}\": {ts}{comma}", json_escape(name));
    }
    let _ = writeln!(buf, "  }},");

    // Panic sites
    let _ = writeln!(buf, "  \"panic_sites\": [");
    for (i, span) in program.sites.iter().enumerate() {
        let (line, col) = offset_to_line_col(src, span.start);
        let comma = if i + 1 < program.sites.len() { "," } else { "" };
        let _ = writeln!(
            buf,
            "    {{ \"site_id\": {i}, \"file\": \"{}\", \"line\": {line}, \"col\": {col}, \"start\": {}, \"end\": {} }}{comma}",
            json_escape(path),
            span.start,
            span.end
        );
    }
    let _ = writeln!(buf, "  ],");

    // Memory spaces and switchable banks
    let mut space_items = Vec::new();
    if let Some(ref td) = program.target {
        for (idx, (sp_name, sp_start, sp_end, is_bank)) in
            td.all_space_names().into_iter().enumerate()
        {
            let kind = if is_bank {
                "bank".to_string()
            } else {
                td.spaces
                    .iter()
                    .find(|s| s.name == sp_name)
                    .map(|s| format!("{:?}", s.kind).to_ascii_lowercase())
                    .unwrap_or_else(|| "flat".to_string())
            };
            space_items.push(format!(
                "    {{ \"id\": {idx}, \"name\": \"{}\", \"kind\": \"{kind}\", \"start\": \"0x{sp_start:04X}\", \"end\": \"0x{sp_end:04X}\" }}",
                json_escape(&sp_name)
            ));
        }
    }
    let _ = writeln!(buf, "  \"spaces\": [");
    if !space_items.is_empty() {
        let _ = writeln!(buf, "{}", space_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ],");

    // Overlay / HSM code+const blobs
    let mut blob_items = Vec::new();
    for ovl in &out.overlays {
        let file = format!("{}.bin", overlay_file_stem(ovl, &out.overlays));
        let parent_json = match &ovl.parent_state {
            Some(p) => format!("\"{}\"", json_escape(p)),
            None => "null".to_string(),
        };
        let asm_list: Vec<String> = ovl
            .asm_files
            .iter()
            .map(|f| format!("\"{}\"", json_escape(f)))
            .collect();
        let aligned_end: u32 = (ovl.origin as u32) + (ovl.aligned_size as u32);
        let mut sym_pairs: Vec<(&str, usize)> = out
            .memory_report
            .overlays
            .get(ovl.id as usize)
            .map(|entry| {
                entry
                    .all_symbols
                    .iter()
                    .map(|e| (e.name.as_str(), e.bytes))
                    .collect()
            })
            .unwrap_or_default();
        sym_pairs.sort_by_key(|&(n, _)| n);
        let sym_sizes_json: Vec<String> = sym_pairs
            .iter()
            .map(|(n, b)| format!("\"{}\": {b}", json_escape(n)))
            .collect();
        blob_items.push(format!(
            "    {{ \"id\": {}, \"state\": \"{}\", \"parent_state\": {parent_json}, \"slot\": \"{}\", \"space\": \"{}\", \"space_id\": {}, \"origin\": \"0x{:04X}\", \"size\": {}, \"aligned_size\": {}, \"aligned_end\": \"0x{:04X}\", \"budget_end\": \"0x{:04X}\", \"file\": \"{}\", \"asm_files\": [{}], \"symbol_sizes\": {{ {} }} }}",
            ovl.id,
            json_escape(&ovl.state_name),
            json_escape(&ovl.slot_name),
            json_escape(&ovl.space_name),
            ovl.space_id,
            ovl.origin,
            ovl.bin.len(),
            ovl.aligned_size,
            aligned_end,
            ovl.budget_end,
            json_escape(&file),
            asm_list.join(", "),
            sym_sizes_json.join(", ")
        ));
    }
    let _ = writeln!(buf, "  \"blobs\": [");
    if !blob_items.is_empty() {
        let _ = writeln!(buf, "{}", blob_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ],");

    // Hierarchical state machine state trees
    let mut state_items = Vec::new();
    for mdef in &program.machines {
        for st in &mdef.states {
            let parent_json = match st.parent {
                Some(p) => p.to_string(),
                None => "null".to_string(),
            };
            let space_json = match &st.code_space {
                Some(sp) => format!("\"{}\"", json_escape(sp)),
                None => "null".to_string(),
            };
            let blob_ids: Vec<String> = out
                .overlays
                .iter()
                .filter(|o| o.state_name == st.name)
                .map(|o| o.id.to_string())
                .collect();
            let blob_json = blob_ids
                .first()
                .cloned()
                .unwrap_or_else(|| "null".to_string());
            state_items.push(format!(
                "    {{ \"machine\": \"{}\", \"id\": {}, \"name\": \"{}\", \"parent\": {parent_json}, \"is_leaf\": {}, \"swap_boundary\": {}, \"space\": {space_json}, \"blob_id\": {blob_json}, \"blob_ids\": [{}] }}",
                json_escape(&mdef.name),
                st.id,
                json_escape(&st.name),
                st.is_leaf,
                st.swap_boundary || st.overlay_slot.is_some(),
                blob_ids.join(", ")
            ));
        }
    }
    let _ = writeln!(buf, "  \"states\": [");
    if !state_items.is_empty() {
        let _ = writeln!(buf, "{}", state_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ],");

    // State-scoped bank/RAM buffers
    let mut buf_items = Vec::new();
    for g in &out.globals {
        if let Some(ref owner) = g.owner_state {
            let sp_json = match &g.space {
                Some(sp) => format!("\"{}\"", json_escape(sp)),
                None => "null".to_string(),
            };
            buf_items.push(format!(
                "    {{ \"name\": \"{}\", \"owner_state\": \"{}\", \"space\": {sp_json}, \"addr\": \"0x{:04X}\", \"size\": {} }}",
                json_escape(&g.name),
                json_escape(owner),
                g.addr,
                g.size
            ));
        }
    }
    let _ = writeln!(buf, "  \"state_buffers\": [");
    if !buf_items.is_empty() {
        let _ = writeln!(buf, "{}", buf_items.join(",\n"));
    }
    let _ = writeln!(buf, "  ]");
    let _ = writeln!(buf, "}}");
    buf
}

pub(crate) fn format_layout_inc(equates: &[(String, u16)]) -> String {
    use std::fmt::Write;
    let mut out = String::from("; Generated by aun build (#[export_asm_layout])\n");
    for (name, val) in equates {
        let _ = writeln!(out, "{name} = 0x{val:04X}");
    }
    out
}
