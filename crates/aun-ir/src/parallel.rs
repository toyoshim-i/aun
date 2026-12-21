//! Deterministic, zero-dependency scoped parallel helpers backed by `std::thread::scope`.
//!
//! Concurrency defaults to `std::thread::available_parallelism()` and can be overridden via
//! `--jobs N` (`-j N`) or the `AUN_JOBS` environment variable (set to `1` for serial execution
//! and CI determinism checks).
//!
//! Every helper uses a dynamic `AtomicUsize` work-stealing cursor so uneven items (such as one
//! large function alongside many small helpers) balance across workers, while collecting outputs
//! into their canonical index order to guarantee bit-for-bit determinism.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

thread_local! {
    /// True while executing inside a scoped parallel worker thread, preventing nested
    /// `par_map_*` calls from oversubscribing CPU cores.
    static IN_PARALLEL_WORKER: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn in_parallel_worker() -> bool {
    IN_PARALLEL_WORKER.with(Cell::get)
}

struct WorkerGuard;
impl WorkerGuard {
    fn enter() -> Self {
        IN_PARALLEL_WORKER.with(|c| c.set(true));
        Self
    }
}
impl Drop for WorkerGuard {
    fn drop(&mut self) {
        IN_PARALLEL_WORKER.with(|c| c.set(false));
    }
}

/// Explicit `--jobs` override (`0` means unset).
static FORCE_JOBS: AtomicUsize = AtomicUsize::new(0);
static ENV_OR_DEFAULT_JOBS: OnceLock<usize> = OnceLock::new();

/// Returns the detected logical CPU count (`>= 1`) via `std::thread::available_parallelism()`.
#[inline]
pub fn default_jobs() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .max(1)
}

/// Parses a `--jobs` / `AUN_JOBS` value: `"auto"` (case-insensitive) or `"0"` selects
/// automatic CPU-count detection (returned as `0`), and any positive integer selects that
/// exact worker count.
pub fn parse_jobs_spec(val: &str) -> Result<usize, String> {
    let trimmed = val.trim();
    if trimmed.eq_ignore_ascii_case("auto") || trimmed == "0" {
        return Ok(0);
    }
    trimmed
        .parse::<usize>()
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| format!("invalid `--jobs` value `{val}` (expected `auto`, `0`, or >= 1)"))
}

/// Explicitly sets the worker thread count for the current process (`--jobs N`).
/// Passing `0` selects automatic CPU-count detection (`default_jobs()`), overriding `AUN_JOBS`.
pub fn set_jobs(n: usize) {
    let target = if n == 0 { default_jobs() } else { n };
    FORCE_JOBS.store(target, Ordering::Relaxed);
}

/// Explicitly selects automatic CPU-count detection (`default_jobs()`), overriding `AUN_JOBS`.
pub fn set_jobs_auto() {
    FORCE_JOBS.store(default_jobs(), Ordering::Relaxed);
}

/// Returns the active worker thread count (`>= 1`).
#[inline]
pub fn jobs() -> usize {
    let forced = FORCE_JOBS.load(Ordering::Relaxed);
    if forced > 0 {
        return forced;
    }
    *ENV_OR_DEFAULT_JOBS.get_or_init(|| {
        if let Ok(v) = std::env::var("AUN_JOBS") {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("auto") || trimmed == "0" {
                return default_jobs();
            }
            if let Ok(parsed) = trimmed.parse::<usize>() {
                return parsed.max(1);
            }
        }
        default_jobs()
    })
}

/// Maps `items` in parallel with `f(index, &item)`, returning results in canonical index order.
pub fn par_map_indexed<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let n = items.len();
    let workers = jobs().min(n);
    if n <= 1 || workers <= 1 || in_parallel_worker() {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }

    let next_idx = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let parent_cache_dir = crate::disk_cache::active_cache_dir();

    std::thread::scope(|s| {
        for _ in 0..workers {
            let next_idx = &next_idx;
            let slots = &slots;
            let f = &f;
            let cache_dir = parent_cache_dir.clone();
            s.spawn(move || {
                let _guard = WorkerGuard::enter();
                crate::disk_cache::with_active_cache_dir(cache_dir, || {
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let val = f(i, &items[i]);
                        *slots[i].lock().unwrap() = Some(val);
                    }
                });
            });
        }
    });

    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("worker populated slot"))
        .collect()
}

/// Consumes `items` in parallel with `f(index, item)`, returning results in canonical index order.
pub fn par_map_into<T, R, F>(items: Vec<T>, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(usize, T) -> R + Sync,
{
    let n = items.len();
    let workers = jobs().min(n);
    if n <= 1 || workers <= 1 || in_parallel_worker() {
        return items
            .into_iter()
            .enumerate()
            .map(|(i, x)| f(i, x))
            .collect();
    }

    let next_idx = AtomicUsize::new(0);
    let in_slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|x| Mutex::new(Some(x))).collect();
    let out_slots: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let parent_cache_dir = crate::disk_cache::active_cache_dir();

    std::thread::scope(|s| {
        for _ in 0..workers {
            let next_idx = &next_idx;
            let in_slots = &in_slots;
            let out_slots = &out_slots;
            let f = &f;
            let cache_dir = parent_cache_dir.clone();
            s.spawn(move || {
                let _guard = WorkerGuard::enter();
                crate::disk_cache::with_active_cache_dir(cache_dir, || {
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let item = in_slots[i]
                            .lock()
                            .unwrap()
                            .take()
                            .expect("unique index taken once");
                        let val = f(i, item);
                        *out_slots[i].lock().unwrap() = Some(val);
                    }
                });
            });
        }
    });

    out_slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("worker populated slot"))
        .collect()
}

/// Mutates each element of `items` in parallel with `f(index, &mut item)`, preserving canonical
/// index order and bit-for-bit determinism.
pub fn par_for_each_mut_vec<T, F>(items: &mut Vec<T>, f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Sync,
{
    let n = items.len();
    if n <= 1 || jobs() <= 1 {
        for (i, item) in items.iter_mut().enumerate() {
            f(i, item);
        }
        return;
    }
    let taken = std::mem::take(items);
    *items = par_map_into(taken, |i, mut item| {
        f(i, &mut item);
        item
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_map_indexed_and_into_are_deterministic_across_worker_counts() {
        let input: Vec<u32> = (0..64).collect();
        let prev = FORCE_JOBS.load(Ordering::Relaxed);

        set_jobs(1);
        let serial_ref = par_map_indexed(&input, |i, &x| (i as u32) * 100 + x * x);
        let serial_into = par_map_into(input.clone(), |i, x| (i as u32) * 100 + x * x);

        set_jobs(4);
        let par_ref = par_map_indexed(&input, |i, &x| (i as u32) * 100 + x * x);
        let par_into = par_map_into(input, |i, x| (i as u32) * 100 + x * x);

        FORCE_JOBS.store(prev, Ordering::Relaxed);

        assert_eq!(serial_ref, par_ref);
        assert_eq!(serial_into, par_into);
        assert_eq!(serial_ref, serial_into);
        assert!(par_map_indexed::<u32, u32, _>(&[], |_, &x| x).is_empty());
        assert_eq!(par_map_into(vec![42u32], |i, x| (i, x)), vec![(0, 42)]);
    }

    #[test]
    fn parse_jobs_spec_and_auto_override() {
        assert_eq!(parse_jobs_spec("auto"), Ok(0));
        assert_eq!(parse_jobs_spec("AUTO"), Ok(0));
        assert_eq!(parse_jobs_spec(" 0 "), Ok(0));
        assert_eq!(parse_jobs_spec("1"), Ok(1));
        assert_eq!(parse_jobs_spec("8"), Ok(8));
        assert!(parse_jobs_spec("").is_err());
        assert!(parse_jobs_spec("-1").is_err());
        assert!(parse_jobs_spec("fast").is_err());

        let prev = FORCE_JOBS.load(Ordering::Relaxed);
        set_jobs(1);
        assert_eq!(jobs(), 1);
        set_jobs(0);
        assert_eq!(jobs(), default_jobs());
        set_jobs_auto();
        assert_eq!(jobs(), default_jobs());
        FORCE_JOBS.store(prev, Ordering::Relaxed);
    }
}
