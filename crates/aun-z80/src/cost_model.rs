//! Z80-specific implementation of [`aun_ir::TargetCostModel`] (#553).
//!
//! Supplies Z80 machine-code byte estimates (including `ldir` loops for `MemSet`/`MemCopy`/
//! `MemFill`, 16-bit shifts, signed comparisons, and 3-byte `call` overhead) so MIR passes such
//! as the inliner make target-accurate size and cross-overlay decisions without embedding Z80
//! constants inside `aun-ir`.

use aun_ir::cost_model::{TargetCostModel, inline_asm_inst_count};
use aun_ir::{
    ArithMode, IntType, IrBinOp, IrFunction, IrInst, IrType, OptGoal, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Z80 machine-code cost model supplied to `aun-ir` middle-end passes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Z80CostModel;

impl Z80CostModel {
    fn ty_bytes(ty: &IrType) -> usize {
        match ty {
            IrType::Int(it) => it.byte_size() as usize,
            IrType::Fixed { base, .. } => base.byte_size() as usize,
            IrType::Bool | IrType::Enum { .. } => 1,
            IrType::Ref { .. }
            | IrType::VolatileRef { .. }
            | IrType::FnPtr(_)
            | IrType::Handle(_) => 2,
            _ => 4,
        }
    }
}

impl TargetCostModel for Z80CostModel {
    fn inst_bytes(
        &self,
        callee: &IrFunction,
        inst: &IrInst,
        const_ints: &HashMap<ValueId, i64>,
    ) -> usize {
        match inst {
            IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::Phi { .. } => 0,
            IrInst::LoadLocal { slot, .. } if (*slot as usize) < callee.param_count => 0,
            IrInst::LoadLocal { ty, .. } | IrInst::StoreLocal { ty, .. } => {
                if Self::ty_bytes(ty) <= 1 { 2 } else { 3 }
            }
            IrInst::BinOp {
                op, mode, ty, rhs, ..
            } => {
                let w = Self::ty_bytes(ty);
                let is_signed = matches!(
                    ty,
                    IrType::Int(IntType::I8 | IntType::I16 | IntType::I32)
                        | IrType::Fixed {
                            base: IntType::I8 | IntType::I16 | IntType::I32,
                            ..
                        }
                );
                let sat_extra = if matches!(mode, ArithMode::Saturating) {
                    if w <= 1 { 4 } else { 8 }
                } else {
                    0
                };
                match op {
                    IrBinOp::Shl | IrBinOp::Shr | IrBinOp::RotL => {
                        let shift_amt = const_ints
                            .get(rhs)
                            .copied()
                            .filter(|&v| (0..=16).contains(&v))
                            .map(|v| v as usize);
                        if w <= 1 {
                            shift_amt.map_or(8, |k| k * 2)
                        } else if w == 2 {
                            shift_amt.map_or(12, |k| k * 4)
                        } else {
                            16
                        }
                    }
                    IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge => {
                        if w <= 1 {
                            if is_signed { 6 } else { 3 }
                        } else if w == 2 {
                            if is_signed { 10 } else { 6 }
                        } else {
                            14
                        }
                    }
                    IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem => 10,
                    IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor => {
                        let base = if w <= 1 {
                            2
                        } else if w == 2 {
                            if matches!(op, IrBinOp::Sub) { 5 } else { 4 }
                        } else {
                            10
                        };
                        base + sat_extra
                    }
                }
            }
            IrInst::UnOp { ty, .. } => {
                let w = Self::ty_bytes(ty);
                if w <= 1 {
                    2
                } else if w == 2 {
                    5
                } else {
                    10
                }
            }
            IrInst::BitCount {
                src_ty, non_zero, ..
            } => match (src_ty.byte_size(), *non_zero) {
                (1, true) => 7,
                (1, false) => 12,
                (2, true) => 14,
                (2, false) => 19,
                _ => 24,
            },
            IrInst::Cast { to_ty, .. } => {
                if Self::ty_bytes(to_ty) <= 1 {
                    2
                } else {
                    4
                }
            }
            IrInst::LoadPtr { ty, .. } | IrInst::StorePtr { ty, .. } => {
                let w = Self::ty_bytes(ty);
                if w <= 1 {
                    3
                } else if w == 2 {
                    6
                } else {
                    12
                }
            }
            IrInst::AddrGlobal { .. }
            | IrInst::AddrLocal { .. }
            | IrInst::AddrFn { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. } => 4,
            // Z80 `ld hl; ld de; ld bc; ldir` expands to ~13-15 bytes for `len > 2`.
            IrInst::MemCopy { len, .. } | IrInst::MemSet { len, .. } => {
                if *len <= 2 {
                    6
                } else {
                    13
                }
            }
            IrInst::MemFill {
                elem_size, count, ..
            } => {
                if elem_size.saturating_mul(*count) <= 2 {
                    6
                } else {
                    13
                }
            }
            IrInst::InlineAsm(asm) => {
                inline_asm_inst_count(&asm.template) * 2
                    + (asm.inputs.len() + asm.outputs.len() + usize::from(asm.dst.is_some())) * 2
            }
            _ => 10,
        }
    }

    fn direct_static_mem_bytes(&self, ty: &IrType, _is_store: bool) -> Option<usize> {
        match Self::ty_bytes(ty) {
            // Z80 `ld a,(nn)` / `ld (nn),a` / `ld hl,(nn)` / `ld (nn),hl` are all 3 bytes.
            1 | 2 => Some(3),
            _ => None,
        }
    }

    fn term_bytes(&self, term: &Terminator) -> usize {
        match term {
            Terminator::Branch { .. } => 5,
            Terminator::Switch(sw) => 6 + sw.cases.len().saturating_mul(2),
            Terminator::Goto(_) => 2,
            Terminator::Return(_) | Terminator::Unreachable => 0,
        }
    }

    fn call_site_bytes(&self, callee: &IrFunction) -> usize {
        // Z80 `call nn` is 3 bytes plus register/slot setup per argument.
        3 + callee.param_count.saturating_mul(2)
    }

    fn max_tiny_leaf_bytes(
        &self,
        callee: &IrFunction,
        caller_in_overlay: bool,
        goal: OptGoal,
    ) -> Option<usize> {
        if goal == OptGoal::Size || caller_in_overlay {
            Some(self.call_site_bytes(callee).saturating_add(4))
        } else {
            None
        }
    }

    fn is_runtime_call_inst(&self, inst: &IrInst, consts: &HashSet<ValueId>) -> bool {
        match inst {
            IrInst::BinOp {
                op: IrBinOp::Mul | IrBinOp::MulFixedTrunc,
                ty,
                lhs,
                rhs,
                ..
            } => {
                let wide_or_fixed = matches!(
                    ty,
                    IrType::Fixed { .. }
                        | IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
                );
                wide_or_fixed && !consts.contains(lhs) && !consts.contains(rhs)
            }
            IrInst::BinOp {
                op: IrBinOp::Div | IrBinOp::Rem,
                ty,
                rhs,
                ..
            } => {
                let wide_or_fixed = matches!(
                    ty,
                    IrType::Fixed { .. }
                        | IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
                );
                wide_or_fixed && !consts.contains(rhs)
            }
            IrInst::BcdFromInt { .. } | IrInst::BcdChain { .. } | IrInst::BcdChainConst { .. } => {
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Z80CostModel;
    use aun_ir::TargetCostModel;

    #[test]
    fn z80_cost_model_keeps_memset_helper_out_of_line_in_size_mode() {
        let src = r#"
static mut G_LINE: [u8; 44] = [0u8; 44];

fn fill_blank() {
    G_LINE = [32u8; 44];
}

pub fn f1() -> u8 {
    fill_blank();
    G_LINE[0u8]
}

pub fn f2() -> u8 {
    fill_blank();
    G_LINE[1u8]
}

pub fn f3() -> u8 {
    fill_blank();
    G_LINE[2u8]
}
"#;
        let mut ir = aun_front::compile_str(0, src).expect("compile_str");
        ir.opt_goal = aun_ir::OptGoal::Size;
        let out = crate::compile_z80_with_options(&ir, &[], crate::CompileOptions::release())
            .expect("compile_z80");
        assert!(
            out.asm_listing.contains("call fill_blank"),
            "OptGoal::Size must keep multi-caller MemSet helper out-of-line:\n{}",
            out.asm_listing
        );
        // Verify Z80CostModel reports MemSet(44) as well above a 0-arg call site.
        let helper = ir
            .functions
            .iter()
            .find(|f| f.name == "fill_blank")
            .expect("fill_blank");
        let body = Z80CostModel.fn_body_bytes(helper);
        let limit = Z80CostModel
            .max_tiny_leaf_bytes(helper, false, aun_ir::OptGoal::Size)
            .expect("size mode limit");
        assert!(
            body > limit,
            "expected MemSet body ({body}B) > tiny-leaf limit ({limit}B)"
        );
    }

    #[test]
    fn issue955_inlines_single_load_getter_and_rematerializes_i16_static_in_size_mode() {
        let src = r#"
struct Work { pad: u8, ball_r: i16 }
static mut WORK: Work @ 0xEDFA = Work { pad: 0u8, ball_r: 256i16 };

fn ball_r() -> i16 { WORK.ball_r }

#[inline(never)]
fn ext(x: i16) -> i16 { x +% 1i16 }

#[inline(never)]
fn mutate_work(v: i16) -> i16 {
    WORK.ball_r = v;
    v
}

pub fn test_fn(a: i16, b: i16) -> i16 {
    let r: i16 = ball_r();
    let x: i16 = ext(a);
    let y: i16 = ext(b);
    if x < r { r -% y } else { y -% r }
}

pub fn test_fn2(a: i16) -> i16 {
    ball_r() +% a
}

pub fn test_fn3(a: i16) -> i16 {
    ball_r() -% a
}

pub fn test_fn4(a: i16) -> i16 {
    let r: i16 = ball_r();
    let x: i16 = mutate_work(a);
    r +% x
}
"#;
        let mut ir = aun_front::compile_str(0, src).expect("compile_str");
        ir.opt_goal = aun_ir::OptGoal::Size;

        let getter = ir
            .functions
            .iter()
            .find(|f| f.name == "ball_r")
            .expect("ball_r");
        let body = Z80CostModel.fn_body_bytes(getter);
        assert_eq!(
            body, 3,
            "1-load i16 static field getter should cost 3 bytes (ld hl, (nn)), got {body}"
        );

        let out = crate::compile_z80_with_options(&ir, &[], crate::CompileOptions::release())
            .expect("compile_z80");
        assert!(
            !out.asm_listing.contains("call ball_r"),
            "issue #955: trivial 1-load getter must inline in size mode:\n{}",
            out.asm_listing
        );

        let extract_fn = |name: &str| -> String {
            let mut body = String::new();
            let mut in_fn = false;
            for line in out.asm_listing.lines() {
                let t = line.trim();
                if t == format!("{name}:") {
                    in_fn = true;
                } else if in_fn
                    && t.ends_with(':')
                    && !t.starts_with('.')
                    && !t.starts_with("__")
                    && !t.starts_with(&format!("{name}_"))
                {
                    break;
                }
                if in_fn {
                    body.push_str(line);
                    body.push('\n');
                }
            }
            body
        };

        let test_fn_asm = extract_fn("test_fn");
        // `ball_r` (at 0xEDFB = 0xEDFA + 1) must be reloaded directly across `ext` calls
        // without spilling `r` to a private `__aun_ram` slot.
        assert!(
            test_fn_asm.contains("(0xEDFB)") && !test_fn_asm.contains("ld (0xEDFB)"),
            "issue #955: expected direct rematerialized loads from (0xEDFB) in test_fn:\n{test_fn_asm}"
        );
        // Count how many 16-bit loads from `(0xEDFB)` appear after `call ext`: at least 1!
        let after_ext = test_fn_asm
            .rsplit("call ext")
            .next()
            .expect("test_fn must call ext");
        assert!(
            after_ext.contains("(0xEDFB)"),
            "issue #955: expected rematerialized (0xEDFB) load after call ext:\n{test_fn_asm}"
        );

        // Soundness: `test_fn4` calls `mutate_work`, which writes `WORK.ball_r` (`0xEDFB`).
        // `r` MUST NOT be rematerialized from `(0xEDFB)` after `call mutate_work`.
        let test_fn4_asm = extract_fn("test_fn4");
        let after_mut = test_fn4_asm
            .split("call mutate_work")
            .nth(1)
            .expect("test_fn4 must call mutate_work");
        assert!(
            !after_mut.contains("(0xEDFB)"),
            "issue #955 soundness: must NOT rematerialize (0xEDFB) after mutate_work writes it:\n{test_fn4_asm}"
        );
    }
}
