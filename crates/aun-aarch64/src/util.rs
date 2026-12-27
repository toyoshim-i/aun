//! Shared codegen helper routines for the AArch64 backend.

use crate::layout::LayoutAarch64;
pub(crate) use aun_ir::codegen_util::{PhiCopyMap, is_signed_ty};
use aun_ir::le16::CoalescedLe16;
use aun_ir::{IrInst, IrProgram, ValueId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

pub(crate) fn emit_byte_directives(asm: &mut String, bytes: &[u8]) {
    for chunk in bytes.chunks(16) {
        let _ = write!(asm, "    .byte ");
        for (i, &b) in chunk.iter().enumerate() {
            if i > 0 {
                let _ = write!(asm, ", ");
            }
            let _ = write!(asm, "0x{b:02X}");
        }
        let _ = writeln!(asm);
    }
}

pub(crate) fn collect_phi_copies(program: &IrProgram, fid: u32) -> PhiCopyMap {
    aun_ir::codegen_util::collect_phi_copies(program, &program.functions[fid as usize])
}

pub(crate) fn detect_aarch64_le16(
    program: &IrProgram,
    layout: &LayoutAarch64,
    fid: u32,
    insts: &[IrInst],
    total_uses: &HashMap<ValueId, usize>,
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    fn_val_regs: &HashMap<ValueId, u8>,
) -> (HashSet<usize>, HashMap<usize, CoalescedLe16>) {
    let fn_consts_u32: HashMap<ValueId, (u32, u16)> = fn_consts
        .iter()
        .map(|(&v, &(c, sz))| (v, (c as u32, sz)))
        .collect();
    aun_ir::le16::detect_le16_loads(
        program,
        insts,
        total_uses,
        &fn_consts_u32,
        4095,
        |d, target| {
            let dr = fn_val_regs.get(&d).copied();
            let tr = fn_val_regs.get(&target).copied();
            if dr.is_some() && dr == tr {
                return true;
            }
            if tr.is_none()
                && let (Some(da), Some(ta)) = (
                    layout.val_offs.get(&(fid, d)).copied(),
                    layout.val_offs.get(&(fid, target)).copied(),
                )
            {
                let dsz = u32::from(layout.val_sizes.get(&(fid, d)).copied().unwrap_or(1));
                let tsz = u32::from(layout.val_sizes.get(&(fid, target)).copied().unwrap_or(1));
                if da < ta + tsz && ta < da + dsz {
                    return true;
                }
            }
            false
        },
    )
}
