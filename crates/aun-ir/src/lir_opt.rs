//! Target-independent per-function LIR peephole runner and $O(1)$ label index (`aun-ir::lir_opt`).
//!
//! Structural guardrails shared across all ISA backends:
//! 1. [`LabelIndex`] & [`IndexedView`] replace ad-hoc $O(N)$ linear label scans with a single
//!    $O(N)$ index build and $O(1)$ lookups (plus the set of actually-called targets for
//!    interprocedural summaries).
//! 2. [`run_parallel_fn_peephole`] runs per-function peephole optimization in parallel across
//!    [`FnUnit`] chunks, preserves canonical order across `--jobs`, and emits accurate per-unit
//!    `(lines, fns)` `--timings` automatically.

use std::collections::{HashMap, HashSet};

/// $O(1)$ map from label name to its line/item index within an LIR stream.
#[derive(Debug, Clone)]
pub struct LabelIndex<'a> {
    map: HashMap<&'a str, usize>,
}

impl<'a> LabelIndex<'a> {
    /// Builds a label index in a single $O(N)$ pass over `items`.
    pub fn build<T>(items: &'a [T], mut label_of: impl FnMut(&'a T) -> Option<&'a str>) -> Self {
        let mut map = HashMap::new();
        for (idx, item) in items.iter().enumerate() {
            if let Some(lbl) = label_of(item) {
                map.entry(lbl).or_insert(idx);
            }
        }
        Self { map }
    }

    /// Returns the index of `label` in $O(1)$ time.
    #[inline]
    pub fn get(&self, label: &str) -> Option<usize> {
        self.map.get(label).copied()
    }

    /// Returns `true` if `label` is defined in this stream.
    #[inline]
    pub fn contains(&self, label: &str) -> bool {
        self.map.contains_key(label)
    }

    /// Returns the number of indexed labels.
    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns `true` if no labels were indexed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// Read-only indexed view over a full LIR stream for interprocedural summary passes.
///
/// Combines `items` with an $O(1)$ [`LabelIndex`] and the set of symbols actually targeted
/// by direct calls so summary passes never linearly scan the stream or analyze uncalled
/// internal basic-block labels.
#[derive(Debug)]
pub struct IndexedView<'a, T> {
    pub items: &'a [T],
    pub labels: LabelIndex<'a>,
    pub called_targets: HashSet<&'a str>,
}

impl<'a, T> IndexedView<'a, T> {
    /// Builds an [`IndexedView`] in a single $O(N)$ pass.
    pub fn build(
        items: &'a [T],
        mut label_of: impl FnMut(&'a T) -> Option<&'a str>,
        mut call_target_of: impl FnMut(&'a T) -> Option<&'a str>,
    ) -> Self {
        let mut map = HashMap::new();
        let mut called_targets = HashSet::new();
        for (idx, item) in items.iter().enumerate() {
            if let Some(lbl) = label_of(item) {
                map.entry(lbl).or_insert(idx);
            }
            if let Some(tgt) = call_target_of(item) {
                called_targets.insert(tgt);
            }
        }
        Self {
            items,
            labels: LabelIndex { map },
            called_targets,
        }
    }

    /// Looks up `label` in $O(1)$ time.
    #[inline]
    pub fn label_idx(&self, label: &str) -> Option<usize> {
        self.labels.get(label)
    }
}

/// A single function (or non-code data/header) unit partitioned out of an LIR stream.
#[derive(Debug, Clone)]
pub struct FnUnit<T> {
    pub items: Vec<T>,
    pub is_code: bool,
}

impl<T> FnUnit<T> {
    pub fn code(items: Vec<T>) -> Self {
        Self {
            items,
            is_code: true,
        }
    }

    pub fn non_code(items: Vec<T>) -> Self {
        Self {
            items,
            is_code: false,
        }
    }
}

/// Runs `opt_fn` over each code [`FnUnit`] in parallel, preserving canonical unit order and
/// reporting exact per-stream `(lines, fns)` counts to `--timings`.
pub fn run_parallel_fn_peephole<T, F>(
    phase_name: &'static str,
    units: Vec<FnUnit<T>>,
    opt_fn: F,
) -> Vec<T>
where
    T: Send,
    F: Fn(Vec<T>) -> Vec<T> + Sync,
{
    let total_items: usize = units.iter().map(|u| u.items.len()).sum();
    let code_fn_count: usize = units.iter().filter(|u| u.is_code).count();
    let _t = crate::timings::phase_detail(phase_name, || {
        format!("{total_items} lines, {code_fn_count} fns")
    });

    let optimized = crate::parallel::par_map_into(units, |_, unit| {
        if unit.is_code {
            opt_fn(unit.items)
        } else {
            unit.items
        }
    });

    let total_out: usize = optimized.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total_out);
    for mut chunk in optimized {
        out.append(&mut chunk);
    }
    out
}

/// Splits an assembly text listing on function-boundary lines (matched by `is_fn_boundary`)
/// and runs `opt_chunk` in parallel per function chunk, preserving canonical order,
/// bit-for-bit determinism across `--jobs`, and accurate per-stream `(lines, fns)` `--timings`.
pub fn run_parallel_text_peephole(
    phase_name: &'static str,
    asm: &str,
    mut is_fn_boundary: impl FnMut(&str) -> bool,
    opt_chunk: impl Fn(&str) -> String + Sync,
) -> String {
    let mut chunks: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut offset = 0usize;
    let mut total_lines = 0usize;
    let mut fn_count = 0usize;
    for line in asm.split_inclusive('\n') {
        total_lines += 1;
        if is_fn_boundary(line) {
            fn_count += 1;
            if offset > start {
                chunks.push(&asm[start..offset]);
                start = offset;
            }
        }
        offset += line.len();
    }
    if start < asm.len() {
        chunks.push(&asm[start..]);
    }
    let _t = crate::timings::phase_detail(phase_name, || {
        format!("{total_lines} lines, {fn_count} fns")
    });
    if chunks.len() <= 1 || crate::parallel::jobs() <= 1 {
        return opt_chunk(asm);
    }
    let parts = crate::parallel::par_map_indexed(&chunks, |_, &chunk| opt_chunk(chunk));
    let total_len: usize = parts.iter().map(String::len).sum();
    let mut out = String::with_capacity(total_len);
    for p in parts {
        out.push_str(&p);
    }
    out
}

/// Like [`run_parallel_text_peephole`], with content-addressed per-function disk caching
/// when [`crate::disk_cache::active_cache_dir`] is active.
///
/// Only use when `opt_chunk` is a pure function of `(phase_name, chunk)` (no unhashed
/// captured configuration flags).
pub fn run_parallel_text_peephole_cached(
    phase_name: &'static str,
    asm: &str,
    is_fn_boundary: impl FnMut(&str) -> bool,
    opt_chunk: impl Fn(&str) -> String + Sync,
) -> String {
    run_parallel_text_peephole_cached_with_key(
        phase_name,
        asm,
        is_fn_boundary,
        |_, _| {},
        opt_chunk,
    )
}

/// Like [`run_parallel_text_peephole_cached`], allowing the caller to mix per-chunk
/// external metadata (e.g. `fn_ssa_offs` in `aun-pi32v2`) into each chunk's SHA-256 key.
pub fn run_parallel_text_peephole_cached_with_key(
    phase_name: &'static str,
    asm: &str,
    mut is_fn_boundary: impl FnMut(&str) -> bool,
    extra_key: impl Fn(&str, &mut crate::disk_cache::Sha256) + Sync,
    opt_chunk: impl Fn(&str) -> String + Sync,
) -> String {
    let mut chunks: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut offset = 0usize;
    let mut total_lines = 0usize;
    let mut fn_count = 0usize;
    for line in asm.split_inclusive('\n') {
        total_lines += 1;
        if is_fn_boundary(line) {
            fn_count += 1;
            if offset > start {
                chunks.push(&asm[start..offset]);
                start = offset;
            }
        }
        offset += line.len();
    }
    if start < asm.len() {
        chunks.push(&asm[start..]);
    }
    let cache_dir = crate::disk_cache::active_cache_dir();
    let hits = std::sync::atomic::AtomicUsize::new(0);
    let misses = std::sync::atomic::AtomicUsize::new(0);
    let _t = crate::timings::phase_detail(phase_name, || {
        format!("{total_lines} lines, {fn_count} fns")
    });

    let run_one = |chunk: &str| -> String {
        if let Some(ref dir) = cache_dir
            && chunk.len() >= 64
        {
            let mut h = crate::disk_cache::Sha256::new();
            h.update_str("aun-fn-text-v1");
            h.update_str(crate::disk_cache::compiler_fingerprint());
            h.update_str(phase_name);
            extra_key(chunk, &mut h);
            h.update_str(chunk);
            let key = h.finalize_hex();
            if let Some(bytes) = crate::disk_cache::read_fn_bytes(dir, &key)
                && let Ok(text) = String::from_utf8(bytes)
            {
                hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return text;
            }
            let res = opt_chunk(chunk);
            let _ = crate::disk_cache::write_fn_bytes(dir, &key, res.as_bytes());
            misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return res;
        }
        opt_chunk(chunk)
    };

    let parts: Vec<String> = if chunks.len() <= 1 || crate::parallel::jobs() <= 1 {
        chunks.iter().map(|&c| run_one(c)).collect()
    } else {
        crate::parallel::par_map_indexed(&chunks, |_, &chunk| run_one(chunk))
    };
    if cache_dir.is_some() {
        let h = hits.load(std::sync::atomic::Ordering::Relaxed);
        let m = misses.load(std::sync::atomic::Ordering::Relaxed);
        if h + m > 0 {
            crate::timings::note(|| format!("{phase_name}::fn_cache hits={h} misses={m}"));
        }
    }
    let total_len: usize = parts.iter().map(String::len).sum();
    let mut out = String::with_capacity(total_len);
    for p in parts {
        out.push_str(&p);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_view_resolves_labels_and_calls_in_o1() {
        let lines = vec![
            "fn_a:".to_string(),
            "  call fn_b".to_string(),
            "  ret".to_string(),
            "fn_b:".to_string(),
            "  xor a".to_string(),
            "  ret".to_string(),
        ];
        let view = IndexedView::build(
            &lines,
            |l| l.trim().strip_suffix(':'),
            |l| l.trim().strip_prefix("call ").map(str::trim),
        );
        assert_eq!(view.label_idx("fn_a"), Some(0));
        assert_eq!(view.label_idx("fn_b"), Some(3));
        assert_eq!(view.label_idx("missing"), None);
        assert!(view.called_targets.contains("fn_b"));
        assert!(!view.called_targets.contains("fn_a"));
    }

    #[test]
    fn parallel_fn_peephole_preserves_order_across_job_counts() {
        let make_units = || {
            vec![
                FnUnit::non_code(vec![".org 0".to_string()]),
                FnUnit::code(vec!["f0:".to_string(), "nop".to_string()]),
                FnUnit::code(vec!["f1:".to_string(), "nop".to_string()]),
                FnUnit::code(vec!["f2:".to_string(), "nop".to_string()]),
            ]
        };
        let prev = crate::parallel::jobs();
        crate::parallel::set_jobs(1);
        let r1 = run_parallel_fn_peephole("test::peephole", make_units(), |mut v| {
            v.retain(|s| s != "nop");
            v
        });
        crate::parallel::set_jobs(4);
        let r4 = run_parallel_fn_peephole("test::peephole", make_units(), |mut v| {
            v.retain(|s| s != "nop");
            v
        });
        crate::parallel::set_jobs(prev);
        assert_eq!(r1, r4);
        assert_eq!(r1, vec![".org 0", "f0:", "f1:", "f2:"]);
    }
}
