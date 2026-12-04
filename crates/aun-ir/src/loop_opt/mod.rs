//! Target-independent MIR loop, sinking, and SMC specialization passes (`aun-ir`).

mod countdown;
mod countdown_u16;
mod iv_reduce;
mod osr_byte_copy;
mod reassoc_shift;
mod sink_schedule;
mod smc;

pub use countdown::*;
pub use countdown_u16::*;
pub use iv_reduce::*;
pub use osr_byte_copy::*;
pub use reassoc_shift::*;
pub use sink_schedule::*;
pub use smc::*;
