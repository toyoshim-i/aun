//! Deterministic parallel per-function Z80 LIR emission.

use aun_ir::IrFunction;

use super::{EmitGlobalEnv, RuntimeNeeds, func};
use crate::lir::LirEmission;

impl RuntimeNeeds {
    pub(super) fn merge(&mut self, other: Self) {
        self.panic_stub |= other.panic_stub;
        self.jp_iy |= other.jp_iy;
        self.jp_hl |= other.jp_hl;
        self.cmp_s16 |= other.cmp_s16;
        self.memzero |= other.memzero;
        self.memzero8 |= other.memzero8;
        self.mul8 |= other.mul8;
        self.mul16 |= other.mul16;
        self.mul16x8 |= other.mul16x8;
        self.mul32 |= other.mul32;
        self.mulu16_32 |= other.mulu16_32;
        self.muls16_32 |= other.muls16_32;
        self.mulfix16_u16 |= other.mulfix16_u16;
        self.mulfix16 |= other.mulfix16;
        self.mulfix16_trunc |= other.mulfix16_trunc;
        self.umulsat |= other.umulsat;
        self.smulsat |= other.smulsat;
        self.umulsat32 |= other.umulsat32;
        self.smulsat32 |= other.smulsat32;
        self.udiv32_8 |= other.udiv32_8;
        self.udiv32 |= other.udiv32;
        self.sdiv32 |= other.sdiv32;
        self.udiv16 |= other.udiv16;
        self.sdiv16 |= other.sdiv16;
        self.udiv8 |= other.udiv8;
        self.sdiv8 |= other.sdiv8;
        self.bitcount |= other.bitcount;
        self.bcd_from_int.extend(other.bcd_from_int);
        self.trampolines.extend(other.trampolines);
        self.const_muls.extend(other.const_muls);
    }
}

/// Emits `funcs` into `asm` (and merges `runtime_needs`) in canonical order,
/// using scoped worker threads when `funcs.len() > 1` and `jobs() > 1`.
pub(super) fn emit_functions_parallel(
    env: &EmitGlobalEnv<'_>,
    funcs: &[&IrFunction],
    runtime_needs: &mut RuntimeNeeds,
    asm: &mut LirEmission,
) -> Result<(), String> {
    if funcs.len() <= 1 || aun_ir::parallel::jobs() <= 1 {
        for &f in funcs {
            func::emit_function(env, f, runtime_needs, asm)?;
        }
        return Ok(());
    }

    let results = aun_ir::parallel::par_map_indexed(funcs, |_, &f| {
        let mut local_needs = RuntimeNeeds::default();
        let mut local_asm = LirEmission::new();
        func::emit_function(env, f, &mut local_needs, &mut local_asm)?;
        Ok::<_, String>((local_needs, local_asm))
    });

    for res in results {
        let (local_needs, mut local_asm) = res?;
        runtime_needs.merge(local_needs);
        asm.append(&mut local_asm);
    }
    Ok(())
}
