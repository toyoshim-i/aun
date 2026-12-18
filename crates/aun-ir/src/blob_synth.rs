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
use std::path::PathBuf;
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
///
/// Optionally backed by a Level 2 content-addressed disk directory (`<cache_dir>/blobs/`)
/// so unchanged overlay blobs survive across separate compiler invocations.
pub struct BlobSynthCache<Lir> {
    entries: Mutex<HashMap<BlobContentKey, Arc<SynthesizedBlob<Lir>>>>,
    disk_dir: Option<PathBuf>,
    hits: AtomicUsize,
    disk_hits: AtomicUsize,
    misses: AtomicUsize,
}

impl<Lir> Default for BlobSynthCache<Lir> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Lir> BlobSynthCache<Lir> {
    pub fn new() -> Self {
        Self::with_disk_dir(None)
    }

    /// Creates a cache optionally backed by a Level 2 content-addressed disk directory.
    pub fn with_disk_dir(disk_dir: Option<PathBuf>) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            disk_dir,
            hits: AtomicUsize::new(0),
            disk_hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }
    }

    /// Returns `true` if a Level 2 disk cache directory is configured.
    pub fn has_disk_dir(&self) -> bool {
        self.disk_dir.is_some()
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

    /// Like [`Self::get_or_synthesize`], but checks and populates the Level 2 disk cache
    /// under `disk_key` when a disk directory is configured.
    pub fn get_or_synthesize_with_disk<E>(
        &self,
        key: BlobContentKey,
        disk_key: Option<&str>,
        encode: impl FnOnce(&Lir) -> Vec<u8>,
        decode: impl FnOnce(&[u8]) -> Option<Lir>,
        synth: impl FnOnce(&BlobContentKey) -> Result<Lir, E>,
    ) -> Result<Arc<SynthesizedBlob<Lir>>, E> {
        {
            let guard = self.entries.lock().expect("blob synth cache poisoned");
            if let Some(existing) = guard.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(existing));
            }
        }
        if let (Some(dir), Some(dk)) = (&self.disk_dir, disk_key)
            && let Some(bytes) = crate::disk_cache::read_blob_bytes(dir, dk)
            && let Some(lir) = decode(&bytes)
        {
            self.disk_hits.fetch_add(1, Ordering::Relaxed);
            let mut guard = self.entries.lock().expect("blob synth cache poisoned");
            let entry = guard
                .entry(key.clone())
                .or_insert_with(|| Arc::new(SynthesizedBlob { key, lir }));
            return Ok(Arc::clone(entry));
        }
        let lir = synth(&key)?;
        self.misses.fetch_add(1, Ordering::Relaxed);
        if let (Some(dir), Some(dk)) = (&self.disk_dir, disk_key) {
            let encoded = encode(&lir);
            let _ = crate::disk_cache::write_blob_bytes(dir, dk, &encoded);
        }
        let mut guard = self.entries.lock().expect("blob synth cache poisoned");
        let entry = guard
            .entry(key.clone())
            .or_insert_with(|| Arc::new(SynthesizedBlob { key, lir }));
        Ok(Arc::clone(entry))
    }

    /// Returns `(in_memory_hits, misses)` recorded by this cache.
    pub fn stats(&self) -> (usize, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// Returns the number of Level 2 disk cache hits recorded by this cache.
    pub fn disk_hits(&self) -> usize {
        self.disk_hits.load(Ordering::Relaxed)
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

    #[test]
    fn blob_synth_cache_persists_to_disk_across_instances() {
        let tmp = std::env::temp_dir().join(format!(
            "aun_blob_synth_disk_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let key = BlobContentKey {
            blob_id: 1,
            machine_id: 0,
            state_id: 1,
            space_name: "MainRam".to_string(),
            is_primary: true,
            fn_ids: vec![0],
            rom_global_ids: vec![],
            ext_asm_indices: vec![],
            extra_flags: 0,
        };
        let dk = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        let c1: BlobSynthCache<Vec<u8>> = BlobSynthCache::with_disk_dir(Some(tmp.clone()));
        let mut calls1 = 0usize;
        let b1 = c1
            .get_or_synthesize_with_disk(
                key.clone(),
                Some(dk),
                |v| v.clone(),
                |b| Some(b.to_vec()),
                |_| -> Result<Vec<u8>, String> {
                    calls1 += 1;
                    Ok(vec![0x3E, 0x42, 0xC9])
                },
            )
            .unwrap();
        assert_eq!(calls1, 1);
        assert_eq!(c1.stats(), (0, 1));
        assert_eq!(c1.disk_hits(), 0);
        assert_eq!(b1.lir, vec![0x3E, 0x42, 0xC9]);

        // Second fresh instance should hit disk without calling synth!
        let c2: BlobSynthCache<Vec<u8>> = BlobSynthCache::with_disk_dir(Some(tmp.clone()));
        let mut calls2 = 0usize;
        let b2 = c2
            .get_or_synthesize_with_disk(
                key,
                Some(dk),
                |v| v.clone(),
                |b| Some(b.to_vec()),
                |_| -> Result<Vec<u8>, String> {
                    calls2 += 1;
                    Ok(vec![0x00])
                },
            )
            .unwrap();
        assert_eq!(calls2, 0);
        assert_eq!(c2.stats(), (0, 0));
        assert_eq!(c2.disk_hits(), 1);
        assert_eq!(b2.lir, vec![0x3E, 0x42, 0xC9]);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
