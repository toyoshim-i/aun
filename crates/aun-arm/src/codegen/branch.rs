use super::*;

pub(super) struct BranchPlan<'b> {
    op: IrBinOp,
    ty: &'b IrType,
    lhs: ValueId,
    rhs: ValueId,
    test: Option<(ValueId, u32)>,
}

impl Codegen<'_> {
    pub(super) fn branch_plan<'b>(
        &self,
        blk: &'b aun_ir::BasicBlock,
        uses: &HashMap<ValueId, usize>,
    ) -> (Option<BranchPlan<'b>>, usize) {
        let Some((op, ty, lhs, rhs)) = aun_ir::regalloc::detect_fused_cmp_branch(blk, uses) else {
            return (None, blk.insts.len());
        };
        let mut plan = BranchPlan {
            op,
            ty,
            lhs,
            rhs,
            test: None,
        };
        let mut end = blk.insts.len() - 1;
        // Use the SSA use count before physical register assignment obscures
        // whether the masked value is live on either outgoing edge (#660).
        // Only cross constants. init_bb_loop_reg_opts extends the operands
        // of the first omitted instruction through the terminator.
        let size = type_size(self.program, ty);
        if matches!(op, IrBinOp::Eq | IrBinOp::Ne)
            && matches!(ty, IrType::Int(_))
            && matches!(size, 1 | 2 | 4)
            && let Some((
                i,
                IrInst::BinOp {
                    op: IrBinOp::BitAnd,
                    dst,
                    lhs: a,
                    rhs: b,
                    ..
                },
            )) = blk.insts[..end]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, inst)| !matches!(inst, IrInst::ConstInt { dst, .. } if self.fn_consts.contains_key(dst)))
            && uses.get(dst) == Some(&1)
            && ((lhs == *dst && self.const_val_ext(rhs, size, false) == Some(0))
                || (rhs == *dst && self.const_val_ext(lhs, size, false) == Some(0)))
            && let Some(test) = [(*a, *b), (*b, *a)].into_iter().find_map(|(value, m)| {
                let mask = self.const_val_ext(m, size, false)?;
                crate::asm::encode_thumb_mod_imm(mask).map(|_| (value, mask))
            })
        {
            plan.test = Some(test);
            end = i;
        }
        (Some(plan), end)
    }

    pub(super) fn emit_branch_cmp(
        &mut self,
        fid: u32,
        plan: BranchPlan<'_>,
    ) -> (&'static str, &'static str) {
        let BranchPlan {
            op,
            ty,
            lhs,
            rhs,
            test,
        } = plan;
        let signed = is_signed_ty(ty);
        let l_sz = self.val_size(fid, lhs);
        let eff_op = if let Some((value, mask)) = test {
            let r = self.read_val_reg_raw("r0", fid, value, type_size(self.program, ty));
            let _ = writeln!(self.asm, "    tst {r}, #{mask}");
            op
        } else if let Some(rc) = self
            .const_val_ext(rhs, l_sz, signed)
            .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
        {
            let lr = self.read_val_reg("r0", fid, lhs, l_sz, signed);
            let _ = writeln!(self.asm, "    cmp {lr}, #{rc}");
            op
        } else if let Some(lc) = self
            .const_val_ext(lhs, l_sz, signed)
            .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
        {
            let rr = self.read_val_reg("r0", fid, rhs, l_sz, signed);
            let _ = writeln!(self.asm, "    cmp {rr}, #{lc}");
            match op {
                IrBinOp::Lt => IrBinOp::Gt,
                IrBinOp::Le => IrBinOp::Ge,
                IrBinOp::Gt => IrBinOp::Lt,
                IrBinOp::Ge => IrBinOp::Le,
                other => other,
            }
        } else {
            let lr = self.read_val_reg("r0", fid, lhs, l_sz, signed);
            let rr = self.read_val_reg("r1", fid, rhs, l_sz, signed);
            let _ = writeln!(self.asm, "    cmp {lr}, {rr}");
            op
        };
        match (eff_op, signed) {
            (IrBinOp::Eq, _) => ("beq", "bne"),
            (IrBinOp::Ne, _) => ("bne", "beq"),
            (IrBinOp::Lt, false) => ("blo", "bhs"),
            (IrBinOp::Le, false) => ("bls", "bhi"),
            (IrBinOp::Gt, false) => ("bhi", "bls"),
            (IrBinOp::Ge, false) => ("bhs", "blo"),
            (IrBinOp::Lt, true) => ("blt", "bge"),
            (IrBinOp::Le, true) => ("ble", "bgt"),
            (IrBinOp::Gt, true) => ("bgt", "ble"),
            (IrBinOp::Ge, true) => ("bge", "blt"),
            _ => unreachable!(),
        }
    }

    pub(super) fn speed_fn_labels(&self) -> std::collections::HashSet<String> {
        self.program
            .functions
            .iter()
            .filter(|f| self.program.fn_opt_goal(f.id) == aun_ir::OptGoal::Speed)
            .map(|f| super::fn_label(self.program, f.id))
            .collect()
    }

    pub(super) fn all_fn_labels(&self) -> std::collections::HashSet<String> {
        self.program
            .functions
            .iter()
            .map(|f| super::fn_label(self.program, f.id))
            .collect()
    }
}
