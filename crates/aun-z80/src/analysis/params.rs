//! Parameter usage queries shared by the call lowerings.

use aun_ir::*;

/// `true` when `callee` has a visible body that never reads `param`, so callers may leave its RAM
/// slot unwritten.
pub(crate) fn ignores_ram_param(program: &IrProgram, callee: &IrFunction, param: SlotId) -> bool {
    !callee.blocks.is_empty()
        && !program.naked_bodies.contains_key(&callee.id)
        && !callee
            .blocks
            .iter()
            .flat_map(|bb| &bb.insts)
            .any(|inst| match inst {
                IrInst::InlineAsm(_) => true,
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => *slot == param,
                _ => false,
            })
}
