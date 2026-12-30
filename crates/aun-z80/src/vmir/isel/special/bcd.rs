//! Hardware Z80 BCD lowering (`BcdCompare`, `BcdRight`, `BcdFromInt`, `BcdChain`,
//! `BcdChainConst`, `BcdByte`, `BcdShiftByte`) for MIR -> VMIR instruction selection.

use super::super::*;
use super::{CLOB_ADEHL, CLOB_AHL, R_A, R_BC, R_D, R_DE, R_E, R_HL, push_asm};

/// Appends Z80 inline-asm testing odd-digit BCD carry + high-nibble overflow, masking the
/// final packed byte to `0x0F`, storing via `store`, and leaving `0`/`1` overflow in `A`.
fn push_bcd_odd_overflow(lines: &mut Vec<String>, hi: &str, lo: &str, store: &str, lbl: &str) {
    lines.push(format!(
        "ld {lo}, a\nld a, 0\nadc a, 0\nld {hi}, a\nld a, {lo}\nand 0xF0\nor {hi}\n\
         ld {hi}, 0\njr z, {lbl}\ninc {hi}\n{lbl}:\nld a, {lo}\nand 0x0F\n{store}\nld a, {hi}"
    ));
}

fn push_repeated_asm(lines: &mut Vec<String>, body: &str, step: &str, count: u8) {
    for i in 0..count {
        lines.push(body.to_string());
        if i + 1 < count {
            lines.push(step.to_string());
        }
    }
}

impl<'a> IselCtx<'a> {
    pub(in crate::vmir::isel) fn lower_bcd_compare(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        op: IrBinOp,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (eq_inst, diff_seq) = match op {
            IrBinOp::Eq => ("ld a, 1", "xor a"),
            IrBinOp::Ne => ("xor a", "ld a, 1"),
            IrBinOp::Gt => ("xor a", "ld a, 0\nadc a, 0"),
            IrBinOp::Ge => ("ld a, 1", "ld a, 0\nadc a, 0"),
            IrBinOp::Lt => ("xor a", "ld a, 0\nadc a, 0\nxor 1"),
            IrBinOp::Le => ("ld a, 1", "ld a, 0\nadc a, 0\nxor 1"),
            _ => return None,
        };
        let n = digits.div_ceil(2);
        if n == 0 {
            return None;
        }
        let top_off = u16::from(n - 1);
        let lhs_top = self.materialize_addr_plus_const(lhs, top_off, insts)?;
        let rhs_top = self.materialize_addr_plus_const(rhs, top_off, insts)?;

        let mut lines = Vec::new();
        if n >= 3 {
            lines.push(format!(
                "ld b, {n}\n3$:\nld a, (de)\ncp (hl)\njr nz, 1$\ndec hl\ndec de\ndjnz 3$"
            ));
        } else {
            push_repeated_asm(
                &mut lines,
                "ld a, (de)\ncp (hl)\njr nz, 1$",
                "dec hl\ndec de",
                n,
            );
        }
        lines.push(format!("{eq_inst}\njr 2$\n1$:\n{diff_seq}\n2$:"));

        let clobbers = match n {
            0..=1 => RegMask::A,
            2 => CLOB_ADEHL,
            _ => CLOB_ADEHL.union(RegMask::B),
        };
        self.sp_asm_def(
            dst,
            R_A,
            lines.join("\n"),
            &[(lhs_top, R_HL), (rhs_top, R_DE)],
            clobbers,
            insts,
        )
    }

    pub(in crate::vmir::isel) fn lower_bcd_right(
        &mut self,
        out: ValueId,
        val: ValueId,
        digits: u8,
        amount: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let n = digits.div_ceil(2);
        if n == 0 {
            return Some(());
        }
        let hl_clob = if n > 1 { CLOB_AHL } else { RegMask::A };
        if amount >= digits {
            let out_v = self.materialize_vreg(out, insts)?;
            let mut lines = vec!["xor a".to_string()];
            push_repeated_asm(&mut lines, "ld (hl), a", "inc hl", n);
            push_asm(insts, lines.join("\n"), &[(out_v, R_HL)], &[], hl_clob);
            return Some(());
        }

        let offset = amount / 2;
        if self.same_val_addr(out, val) && offset == 0 {
            if amount % 2 == 1 {
                let top_v = self.materialize_addr_plus_const(out, u16::from(n - 1), insts)?;
                let mut lines = vec!["xor a".to_string()];
                push_repeated_asm(&mut lines, "rrd", "dec hl", n);
                push_asm(insts, lines.join("\n"), &[(top_v, R_HL)], &[], hl_clob);
            }
            return Some(());
        }

        let src_v = self.materialize_addr_plus_const(val, u16::from(offset), insts)?;
        let dst_v = self.materialize_vreg(out, insts)?;
        let copy = n - offset;
        let mut lines = vec![if copy == 1 {
            "ld a, (hl)\nld (de), a\ninc de\nex de, hl\nxor a".to_string()
        } else {
            format!("ld bc, {copy}\nldir\nex de, hl\nxor a")
        }];
        lines.extend(std::iter::repeat_n(
            "ld (hl), a\ninc hl".into(),
            offset as usize,
        ));
        if amount % 2 == 1 {
            lines.push("dec hl".into());
            push_repeated_asm(&mut lines, "rrd", "dec hl", n);
        }
        let clobbers = if copy > 1 {
            CLOB_ADEHL.union(RegMask::BC)
        } else {
            CLOB_ADEHL
        };
        push_asm(
            insts,
            lines.join("\n"),
            &[(src_v, R_HL), (dst_v, R_DE)],
            &[],
            clobbers,
        );
        Some(())
    }

    pub(in crate::vmir::isel) fn lower_bcd_from_int(
        &mut self,
        out: ValueId,
        val: ValueId,
        int: IntType,
        digits: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let ty = match int {
            IntType::U8 => "u8",
            IntType::I8 => "i8",
            IntType::U16 => "u16",
            IntType::I16 => "i16",
            IntType::U32 => "u32",
            IntType::I32 => "i32",
        };
        let out_v = self.materialize_vreg(out, insts)?;
        if int.byte_size() == 4 {
            let (lo, hi) = self.materialize_pair32(val, insts)?;
            insts.push(VmirInst::Push16(out_v));
            insts.push(VmirInst::Call {
                target: format!("__aun_bcd_from_{digits}_{ty}"),
                args: vec![(hi, R_HL), (lo, R_DE)],
                rets: Vec::new(),
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            });
            let trash = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
            insts.push(VmirInst::Pop16(trash));
            return Some(());
        }
        let raw_v = self.materialize_vreg(val, insts)?;
        let val_hl = if int.byte_size() == 1 {
            self.emit_ext8_to_16(raw_v, false, insts)
        } else {
            raw_v
        };
        insts.push(VmirInst::Call {
            target: format!("__aun_bcd_from_{digits}_{ty}"),
            args: vec![(out_v, R_DE), (val_hl, R_HL)],
            rets: Vec::new(),
            clobbers: RegMask::MAIN_CALLER_SAVED,
            caller_save: RegMask::NONE,
        });
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vmir::isel) fn lower_bcd_chain(
        &mut self,
        dst: ValueId,
        out: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        subtract: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bytes = digits.div_ceil(2);
        if bytes == 0 {
            return None;
        }
        let lhs_v = self.materialize_vreg(lhs, insts)?;
        let rhs_v = self.materialize_vreg(rhs, insts)?;
        let out_v = self.materialize_vreg(out, insts)?;

        let op_hl = if subtract {
            "sbc a, (hl)"
        } else {
            "adc a, (hl)"
        };
        let is_odd = digits % 2 == 1;
        let mut lines = vec!["or a".to_string()];
        for i in 0..bytes {
            lines.push(format!("ld a, (bc)\n{op_hl}\ndaa"));
            if i + 1 == bytes && is_odd {
                push_bcd_odd_overflow(&mut lines, "h", "l", "ld (de), a", "1$");
            } else if i + 1 < bytes {
                lines.push("ld (de), a\ninc bc\ninc hl\ninc de".into());
            } else {
                lines.push("ld (de), a".into());
            }
        }
        if !is_odd {
            lines.push("ld a, 0\nadc a, 0".into());
        }

        self.sp_asm_def(
            dst,
            R_A,
            lines.join("\n"),
            &[(lhs_v, R_BC), (rhs_v, R_HL), (out_v, R_DE)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::vmir::isel) fn lower_bcd_chain_const(
        &mut self,
        dst: Option<ValueId>,
        out: ValueId,
        lhs: ValueId,
        imm0: u8,
        digits: u8,
        subtract: bool,
        in_place: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let bytes = digits.div_ceil(2);
        if bytes == 0 {
            return None;
        }
        let is_odd = digits % 2 == 1;
        let early_exit = in_place && bytes > 1 && dst.is_none();

        let mut clobbers = RegMask::A;
        let uses = if in_place {
            if bytes > 1 {
                clobbers = CLOB_AHL;
            }
            vec![(self.materialize_vreg(out, insts)?, R_HL)]
        } else {
            if bytes > 1 {
                clobbers = CLOB_ADEHL;
            }
            vec![
                (self.materialize_vreg(lhs, insts)?, R_HL),
                (self.materialize_vreg(out, insts)?, R_DE),
            ]
        };

        let store_dst = if in_place { "ld (hl), a" } else { "ld (de), a" };
        let mut lines = Vec::new();
        for i in 0..bytes {
            if i > 0 {
                lines.push(if in_place { "inc hl" } else { "inc hl\ninc de" }.into());
            }
            let alu = match (i == 0, subtract) {
                (true, true) => format!("sub {imm0}"),
                (true, false) => format!("add a, {imm0}"),
                (false, true) => "sbc a, 0".into(),
                (false, false) => "adc a, 0".into(),
            };
            lines.push(format!("ld a, (hl)\n{alu}\ndaa"));
            if i + 1 == bytes && is_odd {
                if dst.is_some() {
                    clobbers = clobbers.union(RegMask::BC);
                    push_bcd_odd_overflow(&mut lines, "b", "c", store_dst, "2$");
                } else {
                    lines.push(format!("and 0x0F\n{store_dst}"));
                }
            } else {
                lines.push(store_dst.into());
            }
            if early_exit && i + 1 < bytes {
                lines.push("jr nc, 1$".into());
            }
        }
        if early_exit {
            lines.push("1$:".into());
        }
        if dst.is_some() && !is_odd {
            lines.push("ld a, 0\nadc a, 0".into());
        }

        let res = dst.map(|d| (d, self.vmir.new_vreg(RegClass::Any8)));
        let defs = res.map(|(_, rv)| (rv, R_A)).into_iter().collect();
        insts.push(VmirInst::InlineAsm {
            template: lines.join("\n"),
            uses,
            defs,
            clobbers,
        });
        if let Some((d, rv)) = res {
            self.sp_bind(d, VRegWidth::W8, rv);
        }
        Some(())
    }

    pub(in crate::vmir::isel) fn lower_bcd_byte(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        carry: ValueId,
        subtract: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let lhs_v = self.materialize_vreg(lhs, insts)?;
        let rhs_v = self.materialize_vreg(rhs, insts)?;
        let carry_v = self.materialize_vreg(carry, insts)?;
        let op = if subtract { "sbc a, e" } else { "adc a, e" };
        let tpl = format!("rra\nld a, d\n{op}\ndaa\nld l, a\nld a, 0\nadc a, 0\nld h, a");
        self.sp_asm_def(
            dst,
            R_HL,
            tpl,
            &[(lhs_v, R_D), (rhs_v, R_E), (carry_v, R_A)],
            CLOB_AHL,
            insts,
        )
    }

    pub(in crate::vmir::isel) fn lower_bcd_shift_byte(
        &mut self,
        dst: ValueId,
        addr: ValueId,
        carry: ValueId,
        left: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let addr_v = self.materialize_vreg(addr, insts)?;
        let carry_v = self.materialize_vreg(carry, insts)?;
        let op = if left { "rld" } else { "rrd" };
        self.sp_asm_def(
            dst,
            R_A,
            op,
            &[(addr_v, R_HL), (carry_v, R_A)],
            RegMask::A,
            insts,
        )
    }
}
