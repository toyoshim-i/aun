//! Target-independent MIR loop, sinking, and SMC specialization passes (`aun-ir`).

mod iv_reduce;
mod sink_schedule;
mod smc;

pub use iv_reduce::*;
pub use sink_schedule::*;
pub use smc::*;
