//! Target-independent two-stage overlay blob synthesis cache & HSM wave scheduler
//! (`aun-ir::blob_synth`).
//!
//! Enforces a structural separation between:
//! 1. **Address-independent synthesis** (`BlobContentKey -> Arc<SynthesizedBlob<Lir>>`):
//!    heavy codegen, peephole, jump-table compression, outlining, and superopt. Because
//!    [`BlobContentKey`] intentionally excludes link origin and external symbol addresses,
//!    size probes (`probe_blob`) and final emission (`overlay_blob`) automatically share
//!    a single cached synthesis pass per unique blob content.
//! 2. **Address-dependent assembly**: lightweight encoding/relocation at a concrete `origin`
//!    with resolved `visible_syms`.

use crate::IrProgram;
use crate::overlay::{LoadOpSpec, OverlayPlan};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Canonical, address-independent key identifying the contents of an overlay blob.
///
/// Intentionally omits `origin` and external symbol addresses so probe and emit phases
/// share cached LIR synthesis whenever a blob's membership and optimization flags match.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlobContentKey {
    pub blob_id: u8,
    pub machine_id: u32,
    pub state_id: u8,
    pub space_name: String,
    pub is_primary: bool,
    pub fn_ids: Vec<usize>,
    pub rom_global_ids: Vec<usize>,
    pub ext_asm_indices: Vec<usize>,
    /// Backend-defined boolean/enum flags affecting LIR synthesis (e.g. `reuse_dispatch`,
    /// `size_mode`), packed into a bitmask.
    pub extra_flags: u64,
}

impl BlobContentKey {
    /// Constructs a canonical content key from a [`LoadOpSpec`].
    pub fn from_spec(blob: &LoadOpSpec, is_primary: bool, extra_flags: u64) -> Self {
        Self {
            blob_id: blob.blob_id,
            machine_id: blob.machine_id,
            state_id: blob.state_id,
            space_name: blob.space_name.clone(),
            is_primary,
            fn_ids: blob.fn_ids.clone(),
            rom_global_ids: blob.rom_global_ids.clone(),
            ext_asm_indices: blob.ext_asm_indices.clone(),
            extra_flags,
        }
    }
}

/// Immutable, address-independent synthesized LIR artifact for a single overlay blob.
#[derive(Debug)]
pub struct SynthesizedBlob<Lir> {
    pub key: BlobContentKey,
    pub lir: Lir,
}

/// Thread-safe cache of address-independent [`SynthesizedBlob`] artifacts shared across
/// overlay probing, multi-space spill refinement, and final emission waves.
pub struct BlobSynthCache<Lir> {
    entries: Mutex<HashMap<BlobContentKey, Arc<SynthesizedBlob<Lir>>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl<Lir> Default for BlobSynthCache<Lir> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Lir> BlobSynthCache<Lir> {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }
    }

    /// Returns the cached [`SynthesizedBlob`] for `key`, or runs `synth(&key)` without
    /// holding the cache lock so parallel workers synthesize distinct blobs concurrently.
    pub fn get_or_synthesize<E>(
        &self,
        key: BlobContentKey,
        synth: impl FnOnce(&BlobContentKey) -> Result<Lir, E>,
    ) -> Result<Arc<SynthesizedBlob<Lir>>, E> {
        {
            let guard = self.entries.lock().expect("blob synth cache poisoned");
            if let Some(existing) = guard.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(existing));
            }
        }
        let lir = synth(&key)?;
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.entries.lock().expect("blob synth cache poisoned");
        let entry = guard
            .entry(key.clone())
            .or_insert_with(|| Arc::new(SynthesizedBlob { key, lir }));
        Ok(Arc::clone(entry))
    }

    /// Returns `(hits, misses)` recorded by this cache.
    pub fn stats(&self) -> (usize, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

/// Partitions `0..plan.blobs.len()` into HSM ancestor-depth waves.
///
/// Each wave contains groups of blob indices keyed by `(machine_id, state_id)` in
/// canonical order. Distinct groups within a wave belong to different states at the
/// same HSM depth, so they have no ancestor/descendant dependencies and can be probed
/// or emitted in parallel; segments within a single multi-space state group run in
/// ascending `bi` order so sibling segments observe earlier segment symbols.
pub fn partition_hsm_depth_waves(program: &IrProgram, plan: &OverlayPlan) -> Vec<Vec<Vec<usize>>> {
    type StateGroup = ((u32, u8), Vec<usize>);
    let mut by_depth: BTreeMap<usize, Vec<StateGroup>> = BTreeMap::new();
    for (bi, blob) in plan.blobs.iter().enumerate() {
        let depth = program.machines[blob.machine_id as usize]
            .ancestors(blob.state_id)
            .len();
        let state_key = (blob.machine_id, blob.state_id);
        let groups = by_depth.entry(depth).or_default();
        if let Some((_, indices)) = groups.iter_mut().find(|(k, _)| *k == state_key) {
            indices.push(bi);
        } else {
            groups.push((state_key, vec![bi]));
        }
    }
    by_depth
        .into_values()
        .map(|groups| groups.into_iter().map(|(_, indices)| indices).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_synth_cache_reuses_identical_content_across_probe_and_emit() {
        let cache: BlobSynthCache<Vec<u8>> = BlobSynthCache::new();
        let key = BlobContentKey {
            blob_id: 3,
            machine_id: 0,
            state_id: 2,
            space_name: "MainRam".to_string(),
            is_primary: true,
            fn_ids: vec![1, 2, 3],
            rom_global_ids: vec![0],
            ext_asm_indices: vec![],
            extra_flags: 1,
        };
        let mut synth_calls = 0usize;
        let first = cache
            .get_or_synthesize(key.clone(), |_| -> Result<Vec<u8>, String> {
                synth_calls += 1;
                Ok(vec![0xC9])
            })
            .unwrap();
        let second = cache
            .get_or_synthesize(key, |_| -> Result<Vec<u8>, String> {
                synth_calls += 1;
                Ok(vec![0x00])
            })
            .unwrap();
        assert_eq!(synth_calls, 1);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(cache.stats(), (1, 1));
    }
}
