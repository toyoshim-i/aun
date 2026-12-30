use super::z80_sym;
use aun_ir::IrProgram;
pub(crate) fn expand_asm_template_for_program(
    program: &IrProgram,
    scope_sym: &str,
    uid: u32,
    template: &str,
) -> String {
    // Pass 1: expand `@aun_sym(name)` placeholders to Z80 symbol names.
    let mut pass1 = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(pos) = rest.find("@aun_sym(") {
        pass1.push_str(&rest[..pos]);
        let after = &rest[pos + "@aun_sym(".len()..];
        if let Some(end) = after.find(')') {
            let name = after[..end].trim();
            let resolved = resolve_z80_asm_symbol(program, name);
            pass1.push_str(&resolved);
            rest = &after[end + 1..];
        } else {
            pass1.push_str("@aun_sym(");
            rest = after;
        }
    }
    pass1.push_str(rest);

    // Pass 2: mangle local labels (`1$`, `.Lfoo`) per expansion site, skipping comments & strings.
    let mut out = String::with_capacity(pass1.len() + 32);
    let prefix = format!("__aun_asm_{scope_sym}_{uid}_");
    for (line_idx, line) in pass1.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        let mut in_str = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                out.push(b as char);
                if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if b == b'"' {
                in_str = true;
                out.push('"');
                i += 1;
                continue;
            }
            if b == b';' {
                out.push_str(&line[i..]);
                break;
            }
            let prev_is_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.');
            // Numeric local label: `1$` (not preceded by ident char or `0x` / `#`)
            if !prev_is_ident && b.is_ascii_digit() {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'$' {
                    let next_is_ident = j + 1 < bytes.len()
                        && (bytes[j + 1].is_ascii_alphanumeric() || bytes[j + 1] == b'_');
                    if !next_is_ident {
                        out.push_str(&prefix);
                        out.push('L');
                        out.push_str(&line[i..j]);
                        i = j + 1;
                        continue;
                    }
                }
            }
            // Dot-local label: `.L<ident>`
            if !prev_is_ident
                && b == b'.'
                && i + 2 < bytes.len()
                && bytes[i + 1] == b'L'
                && (bytes[i + 2].is_ascii_alphanumeric() || bytes[i + 2] == b'_')
            {
                let mut j = i + 2;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                out.push_str(&prefix);
                out.push_str(&line[i + 1..j]);
                i = j;
                continue;
            }
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn resolve_z80_asm_symbol(program: &IrProgram, name: &str) -> String {
    if let Some(g) = program.globals.iter().find(|g| g.name == name) {
        return g.export_name.clone().unwrap_or_else(|| z80_sym(&g.name));
    }
    if let Some(f) = program.functions.iter().find(|f| f.name == name) {
        return f.export_name.clone().unwrap_or_else(|| z80_sym(&f.name));
    }
    if let Some(e) = program.externs.iter().find(|e| e.name == name) {
        return e.name.clone();
    }
    z80_sym(name)
}
