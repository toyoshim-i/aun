//! Local rewrites on compiler-generated instructions only. Functions containing
//! inline assembly bypass this pass, since they can observe registers and flags.
use std::collections::{HashMap, HashSet};

fn inverse(op: &str) -> Option<&'static str> {
    Some(match op {
        "beq" => "bne",
        "bne" => "beq",
        "bcc" => "bcs",
        "bcs" => "bcc",
        "bmi" => "bpl",
        "bpl" => "bmi",
        "bvc" => "bvs",
        "bvs" => "bvc",
        _ => return None,
    })
}

fn relax(lines: &mut Vec<String>) {
    loop {
        let mut pc = 0;
        let mut offsets = Vec::new();
        let mut labels = HashMap::new();
        let mut refs = HashMap::new();
        for line in lines.iter() {
            offsets.push(pc);
            if let Some(label) = line.strip_suffix(':') {
                labels.insert(label.to_owned(), pc);
            } else {
                let Some(n) = crate::asm::instruction_size(line) else {
                    return;
                };
                pc += n;
                if let Some((_, arg)) = line.split_once(' ') {
                    *refs.entry(arg.to_owned()).or_insert(0) += 1;
                }
            }
        }
        let mut changed = false;
        for i in (0..lines.len()).rev() {
            let Some(target) = lines[i].strip_prefix("jmp ") else {
                continue;
            };
            let Some(&dest) = labels.get(target) else {
                continue;
            };
            if dest == offsets[i] + 3 {
                lines[i].clear();
                changed = true;
                continue;
            }
            if i == 0 || i + 1 >= lines.len() {
                continue;
            }
            let Some((op, skip)) = lines[i - 1].split_once(' ') else {
                continue;
            };
            let Some(inv) = inverse(op) else { continue };
            if lines[i + 1].strip_suffix(':') != Some(skip) || refs.get(skip) != Some(&1) {
                continue;
            }
            // Removing JMP moves a forward destination three bytes closer.
            let disp = dest - offsets[i] - if dest > offsets[i] { 3 } else { 0 };
            if (-128..=127).contains(&disp) {
                lines[i - 1] = format!("{inv} {target}");
                lines[i].clear();
                lines[i + 1].clear();
                changed = true;
            }
        }
        if !changed {
            break;
        }
        lines.retain(|s| !s.is_empty());
    }
}

pub(super) fn optimize(src: &str, private: &HashSet<String>) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut y = None;
    for line in src.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let (op, arg) = line.split_once(' ').unwrap_or((line, ""));
        if op == "ldy" && arg.starts_with('#') {
            if y == Some(arg) {
                continue;
            }
            y = Some(arg);
        } else if line.ends_with(':') || matches!(op, "jsr" | "ldy" | "iny" | "dey" | "tay") {
            y = None;
        }
        let n = lines.len();
        if op == "lda"
            && private.contains(arg)
            && lines
                .last()
                .is_some_and(|s| s.strip_prefix("sta ") == Some(arg))
        {
            continue;
        }
        if matches!(op, "beq" | "bne" | "bmi" | "bpl")
            && n >= 2
            && lines[n - 1] == "cmp #$00"
            && matches!(
                lines[n - 2].split_whitespace().next(),
                Some("lda" | "adc" | "sbc" | "and" | "ora" | "eor" | "pla" | "txa" | "tya")
            )
        {
            lines.pop();
        }
        lines.push(line.to_owned());
    }
    relax(&mut lines);
    let mut out = String::new();
    for line in lines {
        if !line.ends_with(':') {
            out.push_str("    ")
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue906_signed_branch_limits() {
        for (padding, forward, short) in [
            (127, true, true),
            (128, true, false),
            (126, false, true),
            (127, false, false),
        ] {
            let mut lines = vec!["bne skip".to_owned(), "jmp target".into(), "skip:".into()];
            let mut span = vec!["nop".to_owned(); padding];
            if forward {
                lines.append(&mut span);
                lines.push("target:".into());
            } else {
                span.insert(0, "target:".into());
                lines.splice(0..0, span);
            }
            relax(&mut lines);
            assert_eq!(
                lines.iter().any(|l| l == "beq target"),
                short,
                "padding={padding}, forward={forward}"
            );
        }
    }

    #[test]
    fn issue905_forward_only_private_stores() {
        let private = HashSet::from(["$10".to_owned()]);
        let got = optimize(
            "sta $10\nlda $10\nsta $2002\nlda $2002\ncmp #$00\nbne end\nldy #$00\nlda ($00),y\nldy #$00\nend:\nrts",
            &private,
        );
        assert!(!got.contains("lda $10") && !got.contains("cmp #$00"));
        assert!(got.contains("lda $2002"));
        assert_eq!(got.matches("ldy #$00").count(), 1);
    }
}
