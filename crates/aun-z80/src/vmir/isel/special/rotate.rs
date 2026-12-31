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
