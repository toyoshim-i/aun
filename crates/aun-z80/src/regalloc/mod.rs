//! Register masks and interprocedural register clobber analysis (IPRA).

mod clobbers;
mod mask;
pub use clobbers::compute_fn_clobbers;
pub use mask::{RegLoc, RegMask, extern_clobber_mask, fn_ptr_clobber_mask};
pub(crate) use mask::{inline_asm_can_caller_save, inline_asm_clobber_mask};

#[cfg(test)]
mod tests;
