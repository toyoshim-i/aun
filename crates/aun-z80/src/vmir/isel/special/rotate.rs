//! 16-bit constant rotates in `HL`, with the leaving bit fed back through the carry.

use super::*;

impl IselCtx<'_> {
    pub(in crate::vmir::isel) fn lower_rotl16_const(
        &mut self,
        lhs: ValueId,
        count: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        let count = self.const_val(count, VRegWidth::W8)?;
        let (bytes, bits) = aun_ir::rotate::split_count(2, u32::from(count));
        let src = self.materialize_vreg(lhs, insts)?;
        let mut lines = Vec::new();
        if bytes == 1 {
            lines.push("ld a, h\nld h, l\nld l, a");
        }
        let step = if bits > 0 {
            "ld a, h\nrlca\nadc hl, hl"
        } else {
            "ld a, l\nrrca\nrr h\nrr l"
        };
        lines.extend(std::iter::repeat_n(step, usize::from(bits.unsigned_abs())));
        if lines.is_empty() {
            return Some(ValBinding::VReg(src));
        }
        let dst = self.sp_vreg_for_width(VRegWidth::W16);
        push_asm(
            insts,
            lines.join("\n"),
            &[(src, R_HL)],
            &[(dst, R_HL)],
            CLOB_AHL,
        );
        Some(ValBinding::VReg(dst))
    }
}

impl IselCtx<'_> {
    pub(in crate::vmir::isel) fn lower_byte_shift(
        &mut self,
        step: aun_ir::byte_shift::ByteOp,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let s = match step {
            aun_ir::byte_shift::ByteOp::Shift(s) => s,
            aun_ir::byte_shift::ByteOp::Join { hi, lo, dst } => {
                let h = self.materialize_vreg(hi, insts)?;
                let l = self.materialize_vreg(lo, insts)?;
                let pair = self.emit_pair_join(h, l, insts);
                self.sp_bind(dst, VRegWidth::W16, pair);
                return Some(());
            }
        };
        let hi = self.materialize_vreg(s.hi, insts)?;
        let lo = self.materialize_vreg(s.lo, insts)?;
        let h = self.emit_mov8(RegClass::Gpr8, hi, insts);
        let l = self.emit_mov8(RegClass::Acc8, lo, insts);
        for _ in 0..s.count {
            Self::emit_alu8_in(AluOp8::Add, l, VOp8::VReg(l), insts);
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: h,
                src: h,
            });
        }
        self.sp_bind(s.high_result, VRegWidth::W8, h);
        if let Some(dst) = s.low_result {
            self.sp_bind(dst, VRegWidth::W8, l);
        }
        Some(())
    }
}
