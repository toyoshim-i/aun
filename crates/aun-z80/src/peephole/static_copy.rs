//! Adjacent static-to-static copies (#899).

use crate::lir::{FlagSet, LirInst, LirLine, LirRegion, Reg8, Reg16, RegSet, SymExpr};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::index_copy::{collect_fn_spans, is_dead_at};
use crate::peephole::opt_wave::inst_of;
use crate::peephole::{RuleKind, detect_uchiguri_base, rule_view};
use std::collections::HashMap;

/// Post-layout Z80 static copy coalescing (#899):
/// 1. Merges adjacent non-overlapping `ld hl, S1; ld de, D1; ld bc, N1; ldir` +
///    `ld hl, S1+N1; ld de, D1+N1; ld bc, N2; ldir` into a single `ld bc, N1+N2; ldir`
///    (handles distinct locals that become contiguous after Z80 static-frame layout).
/// 2. Folds adjacent non-overlapping 2-byte static byte copies
///    `ld a, (S); ld (D), a; ld a, (S+1); ld (D+1), a` (12 B, 52 T) into
///    `ld hl, (S); ld (D), hl` (6 B, 32 T) when `A` and `HL` are dead afterward.
pub(super) fn coalesce_adjacent_static_copies(lines: &[LirLine]) -> (LineBuffer, bool) {
    fn sym_delta(a: &SymExpr, b: &SymExpr) -> Option<i32> {
        match (a, b) {
            (SymExpr::Addr(x), SymExpr::Addr(y)) => Some(i32::from(*y) - i32::from(*x)),
            (SymExpr::Sym(s1), SymExpr::Sym(s2)) if s1 == s2 => Some(0),
            (SymExpr::Sym(s1), SymExpr::SymOffset(s2, o2)) if s1 == s2 => Some(i32::from(*o2)),
            (SymExpr::SymOffset(s1, o1), SymExpr::Sym(s2)) if s1 == s2 => Some(-i32::from(*o1)),
            (SymExpr::SymOffset(s1, o1), SymExpr::SymOffset(s2, o2)) if s1 == s2 => {
                Some(i32::from(*o2) - i32::from(*o1))
            }
            _ => None,
        }
    }

    fn ranges_disjoint(
        a: &SymExpr,
        len_a: u32,
        b: &SymExpr,
        len_b: u32,
        uchiguri_base: Option<u16>,
    ) -> bool {
        enum Loc<'a> {
            Fixed(u32),
            Ram(u32),
            Named(&'a str, i32),
        }
        fn resolve<'a>(e: &'a SymExpr, uchiguri_base: Option<u16>) -> Option<Loc<'a>> {
            match e {
                SymExpr::Addr(v) => Some(Loc::Fixed(u32::from(*v))),
                SymExpr::Sym(s) if s == "__aun_ram" => Some(match uchiguri_base {
                    Some(base) => Loc::Fixed(u32::from(base)),
                    None => Loc::Ram(0),
                }),
                SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
                    Some(match uchiguri_base {
                        Some(base) => Loc::Fixed(u32::from(base.wrapping_add(*off as u16))),
                        None => Loc::Ram(*off as u32),
                    })
                }
                SymExpr::Sym(s) => Some(Loc::Named(s.as_str(), 0)),
                SymExpr::SymOffset(s, off) => Some(Loc::Named(s.as_str(), i32::from(*off))),
            }
        }
        let (Some(la), Some(lb)) = (resolve(a, uchiguri_base), resolve(b, uchiguri_base)) else {
            return false;
        };
        match (la, lb) {
            (Loc::Fixed(x), Loc::Fixed(y)) | (Loc::Ram(x), Loc::Ram(y)) => {
                x + len_a <= y || y + len_b <= x
            }
            // Private `__aun_ram` never overlaps fixed static global addresses.
            (Loc::Fixed(_), Loc::Ram(_)) | (Loc::Ram(_), Loc::Fixed(_)) => true,
            (Loc::Named(s1, o1), Loc::Named(s2, o2)) if s1 == s2 => {
                let x = i64::from(o1);
                let y = i64::from(o2);
                x + i64::from(len_a) <= y || y + i64::from(len_b) <= x
            }
            _ => false,
        }
    }

    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut protected = vec![false; fn_e - fn_s];
        let mut in_asm = false;
        let mut in_vol = false;
        for (off, line) in lines[fn_s..fn_e].iter().enumerate() {
            match line.annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => {
                    protected[off] = true;
                    in_asm = false;
                    continue;
                }
                Some(LirRegion::VolatileBegin) => in_vol = true,
                Some(LirRegion::VolatileEnd) => {
                    protected[off] = true;
                    in_vol = false;
                    continue;
                }
                None => {}
            }
            if in_asm || in_vol || line.inline_asm || line.is_barrier() {
                protected[off] = true;
            }
        }

        let next_inst = |from: usize| -> Option<usize> {
            let mut k = from;
            while k < fn_e {
                if protected[k - fn_s] {
                    return None;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment => k += 1,
                    RuleKind::Inst { .. } => return Some(k),
                    _ => return None,
                }
            }
            None
        };

        let mut i = fn_s;
        while i < fn_e {
            if protected[i - fn_s] {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Rule A: Merge adjacent contiguous `ld hl, S; ld de, D; ld bc, N; ldir` runs.
            if let Some(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: s1,
            }) = inst_of(&lines[i])
                && let Some(i2) = next_inst(i + 1)
                && let Some(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: d1,
                }) = inst_of(&lines[i2])
                && let Some(i3) = next_inst(i2 + 1)
                && let Some(LirInst::Ld16Imm {
                    dst: Reg16::BC,
                    val: SymExpr::Addr(n1),
                }) = inst_of(&lines[i3])
                && *n1 > 0
                && let Some(i4) = next_inst(i3 + 1)
                && matches!(inst_of(&lines[i4]), Some(LirInst::Ldir))
            {
                let mut total_n = i32::from(*n1);
                let mut last_ldir = i4;
                let mut merged = false;
                while let Some(j1) = next_inst(last_ldir + 1)
                    && let Some(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: s2,
                    }) = inst_of(&lines[j1])
                    && let Some(j2) = next_inst(j1 + 1)
                    && let Some(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: d2,
                    }) = inst_of(&lines[j2])
                    && let Some(j3) = next_inst(j2 + 1)
                    && let Some(LirInst::Ld16Imm {
                        dst: Reg16::BC,
                        val: SymExpr::Addr(n2),
                    }) = inst_of(&lines[j3])
                    && *n2 > 0
                    && total_n + i32::from(*n2) <= 0xFFFF
                    && let Some(j4) = next_inst(j3 + 1)
                    && matches!(inst_of(&lines[j4]), Some(LirInst::Ldir))
                    && sym_delta(s1, s2) == Some(total_n)
                    && sym_delta(d1, d2) == Some(total_n)
                    && ranges_disjoint(
                        s1,
                        (total_n + i32::from(*n2)) as u32,
                        d1,
                        (total_n + i32::from(*n2)) as u32,
                        uchiguri_base,
                    )
                {
                    total_n += i32::from(*n2);
                    last_ldir = j4;
                    merged = true;
                }
                if merged {
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: s1.clone(),
                    }));
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: d1.clone(),
                    }));
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::BC,
                        val: SymExpr::Addr(total_n as u16),
                    }));
                    out.push(LirLine::from(LirInst::Ldir));
                    changed = true;
                    i = last_ldir + 1;
                    continue;
                }
            }

            // Rule B: Fold adjacent 2-byte static byte copy into `ld hl, (S); ld (D), hl`.
            if let Some(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s1,
            }) = inst_of(&lines[i])
                && let Some(i2) = next_inst(i + 1)
                && let Some(LirInst::StMem8 {
                    addr: d1,
                    src: Reg8::A,
                }) = inst_of(&lines[i2])
                && let Some(i3) = next_inst(i2 + 1)
                && let Some(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: s2,
                }) = inst_of(&lines[i3])
                && let Some(i4) = next_inst(i3 + 1)
                && let Some(LirInst::StMem8 {
                    addr: d2,
                    src: Reg8::A,
                }) = inst_of(&lines[i4])
                && sym_delta(s1, s2) == Some(1)
                && sym_delta(d1, d2) == Some(1)
                && ranges_disjoint(s1, 2, d1, 2, uchiguri_base)
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i4 + 1,
                    RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL),
                    FlagSet::NONE,
                )
            {
                out.push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: s1.clone(),
                }));
                out.push(LirLine::from(LirInst::St16Mem {
                    addr: d1.clone(),
                    src: Reg16::HL,
                }));
                changed = true;
                i = i4 + 1;
                continue;
            }

            out.push(lines[i].clone());
            i += 1;
        }
    }

    (out, changed)
}

#[cfg(test)]
mod tests {
    #[test]
    fn issue636_e2e_minimal_repro_coalesces_to_single_9byte_ldir() {
        let src = r#"
            target repro : z80 {
                space Rom : code @ 0x0000..0x7FFF;
                space Ram : ram  @ 0xC000..0xFFFF;
            }
            struct Src { a: u8, b: u8, c: u8, d: u8, e: [u8; 5] }
            struct Dst { a: u8, b: u8, c: u8, d: u8, e: [u8; 5] }
            static mut S: Src @ 0xC100;
            static mut D: Dst @ 0xC200;

            #[inline(never)]
            pub fn copy_fields() {
                D.a = S.a;
                D.b = S.b;
                D.c = S.c;
                D.d = S.d;
                D.e = S.e;
            }

            pub fn main() {
                S.a = 1u8;
                S.b = 2u8;
                S.c = 3u8;
                S.d = 4u8;
                S.e[0] = 5u8;
                S.e[1] = 6u8;
                S.e[2] = 7u8;
                S.e[3] = 8u8;
                S.e[4] = 9u8;
                copy_fields();
            }
        "#;
        let mut prog = aun_front::compile_str(0, src).expect("front #636");
        prog.opt_goal = aun_ir::OptGoal::Size;
        let opts = crate::CompileOptions {
            release: true,
            ..Default::default()
        };
        let out = crate::compile_z80_with_options(&prog, &[], opts).expect("compile_z80 #636");
        let asm = &out.asm_listing;
        let fn_start = asm.find("copy_fields:").expect("copy_fields label");
        let fn_rest = &asm[fn_start..];
        let fn_end = fn_rest.find("\n    ret").map_or(fn_rest.len(), |p| p + 8);
        let body = &fn_rest[..fn_end];
        assert!(
            body.contains("ld hl, 0xC100")
                && body.contains("ld de, 0xC200")
                && body.contains("ld bc, 0x0009")
                && body.contains("ldir")
                && !body.contains("ld a,"),
            "issue #636 E2E: expected single 9-byte ldir in copy_fields:\n{body}"
        );
    }
}
