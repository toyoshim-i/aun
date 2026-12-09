//! Thin ARM wrapper around [`aun_ir::le16::detect_le16_loads`] supplying ARM register/RAM
//! storage conflict checking.

use super::*;
pub(super) use aun_ir::le16::CoalescedLe16;
use std::collections::{HashMap, HashSet};

pub(super) fn detect_le16_loads(
    program: &IrProgram,
    layout: &LayoutArm,
    fid: u32,
    insts: &[IrInst],
    total_uses: &HashMap<ValueId, usize>,
    fn_consts: &HashMap<ValueId, (u32, u16)>,
    fn_val_regs: &HashMap<ValueId, &'static str>,
) -> (HashSet<usize>, HashMap<usize, CoalescedLe16>) {
    aun_ir::le16::detect_le16_loads(program, insts, total_uses, fn_consts, 4095, |d, target| {
        let d_reg = fn_val_regs.get(&d).copied();
        let t_reg = fn_val_regs.get(&target).copied();
        if d_reg.is_some() && d_reg == t_reg {
            return true;
        }
        if t_reg.is_none()
            && let (Some(da), Some(ta)) = (
                layout.val_addrs.get(&(fid, d)).copied(),
                layout.val_addrs.get(&(fid, target)).copied(),
            )
        {
            let dsz = u32::from(layout.val_sizes.get(&(fid, d)).copied().unwrap_or(4));
            let tsz = u32::from(layout.val_sizes.get(&(fid, target)).copied().unwrap_or(4));
            if da < ta + tsz && ta < da + dsz {
                return true;
            }
        }
        false
    })
}
