//! Lightweight, zero-overhead-when-disabled phase timing & progress tracing
//! activated via `--timings` or `AUN_TIMINGS=1`.
//!
//! Emits `START` immediately on phase entry (so hangs pinpoint the exact stage)
//! and `DONE (<ms> ms)` on drop.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static FORCE_ENABLED: AtomicBool = AtomicBool::new(false);
static ENV_ENABLED: OnceLock<bool> = OnceLock::new();

/// Explicitly enables phase timings for the current process (used by `--timings`).
pub fn enable() {
    FORCE_ENABLED.store(true, Ordering::Relaxed);
}

/// Returns `true` when `--timings` was passed or `AUN_TIMINGS` is set to a non-zero value.
#[inline]
pub fn is_enabled() -> bool {
    if FORCE_ENABLED.load(Ordering::Relaxed) {
        return true;
    }
    *ENV_ENABLED.get_or_init(|| {
        std::env::var("AUN_TIMINGS")
            .ok()
            .is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

/// RAII guard that prints `START` on creation and `DONE (<elapsed> ms)` on drop.
pub struct PhaseGuard {
    name: &'static str,
    detail: Option<String>,
    start: Instant,
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1000.0;
        match &self.detail {
            Some(d) => eprintln!("[aun:timing] DONE  {} ({}) [{:.1} ms]", self.name, d, ms),
            None => eprintln!("[aun:timing] DONE  {} [{:.1} ms]", self.name, ms),
        }
    }
}

/// Starts a timed phase if timings are enabled; returns `None` with zero allocations otherwise.
#[inline]
pub fn phase(name: &'static str) -> Option<PhaseGuard> {
    if !is_enabled() {
        return None;
    }
    eprintln!("[aun:timing] START {}", name);
    Some(PhaseGuard {
        name,
        detail: None,
        start: Instant::now(),
    })
}

/// Starts a timed phase with lazily-formatted context detail if timings are enabled.
#[inline]
pub fn phase_detail(name: &'static str, detail: impl FnOnce() -> String) -> Option<PhaseGuard> {
    if !is_enabled() {
        return None;
    }
    let d = detail();
    eprintln!("[aun:timing] START {} ({})", name, d);
    Some(PhaseGuard {
        name,
        detail: Some(d),
        start: Instant::now(),
    })
}

/// Emits a one-line timing/progress note if timings are enabled.
#[inline]
pub fn note(msg: impl FnOnce() -> String) {
    if is_enabled() {
        eprintln!("[aun:timing] NOTE  {}", msg());
    }
}
