//! Content-addressed per-function disk cache for Z80 peephole optimization (Phase 4).
//!
//! Each function chunk's cache key hashes:
//! - `compiler_fingerprint()`
//! - `size_mode` and `__aun_ram` equate (if present)
//! - The chunk's exact pre-peephole `(inline_asm, spelling)` lines
//! - Metadata for labels defined in this chunk (`fn_private_ranges`, `fn_sb_ranges`, `no_bc_fns`,
//!   `remat_info.rom_ix_fns`, `remat_info.fn_ix_bases`)
//! - Summaries ONLY for symbols/callees referenced in this chunk (`multi_fn_ram_syms`,
//!   `hal_callee_summaries`, `callee_dead_regs`, `remat_info.{rom_const_syms, volatile_or_irq_syms,
//!   fn_writes}`) plus `remat_info.volatile_or_irq_ranges`.
//!
//! Because unrelated functions are excluded from the key, editing 1 function inside Resident or an
//! overlay lets all unchanged sibling functions hit the disk cache with bit-for-bit identical LIR.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aun_ir::disk_cache::{Sha256, compiler_fingerprint};

use super::context::ModuleCalleeSummaries;
use crate::analysis::{FnIxBaseInfo, FnWriteSummary, RematProgramInfo};
use crate::lir::{LirItem, LirLine};

const CACHE_MAGIC: &[u8; 5] = b"AUNL1";
const MAX_STAGE1_CACHE_ENTRIES: usize = 16_384;

/// Thread-safe per-compilation in-memory cache for Stage-1 intra-procedural peephole chunks.
///
/// Stores typed [`LirLine`] slices directly under the content-addressed [`compute_z80_fn_key`]
/// hash so repeated passes within a compilation (Resident Pass 1 -> Pass 3, multi-space spill
/// probes, overlay re-synthesis) reuse Stage-1 outputs with zero Zilog roundtrip.
#[derive(Default)]
pub(crate) struct Stage1FnCache {
    entries: Mutex<HashMap<String, Arc<[LirLine]>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl Stage1FnCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn get(&self, key: &str) -> Option<Vec<LirLine>> {
        let hit = {
            let guard = self.entries.lock().expect("stage1 fn cache poisoned");
            guard.get(key).cloned()
        };
        if let Some(lines) = hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(lines.to_vec())
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    pub(crate) fn insert(&self, key: String, lines: &[LirLine]) {
        let value: Arc<[LirLine]> = Arc::from(lines);
        let mut guard = self.entries.lock().expect("stage1 fn cache poisoned");
        if guard.len() < MAX_STAGE1_CACHE_ENTRIES {
            guard.entry(key).or_insert(value);
        }
    }

    pub(crate) fn stats(&self) -> (usize, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

fn hash_write_summary(h: &mut Sha256, w: &FnWriteSummary) {
    h.update_bool(w.may_write_any);
    h.update_bool(w.clobbers_ix);
    h.update_bool(w.clobbers_iy);
    h.update_u32(w.fixed_ranges.len() as u32);
    for &(s, e) in &w.fixed_ranges {
        h.update_u32(s);
        h.update_u32(e);
    }
    let mut syms: Vec<&str> = w.written_syms.iter().map(String::as_str).collect();
    syms.sort_unstable();
    h.update_u32(syms.len() as u32);
    for s in syms {
        h.update_str(s);
    }
    h.update_u32(w.param_writes.len() as u32);
    for &(p, s, e) in &w.param_writes {
        h.update(&[p]);
        h.update_u16(s);
        h.update_u16(e);
    }
}

fn hash_ix_base_info(h: &mut Sha256, ix: &FnIxBaseInfo) {
    h.update_bool(ix.known_targets);
    h.update_u32(ix.target_ranges.len() as u32);
    for &(s, e) in &ix.target_ranges {
        h.update_u32(s);
        h.update_u32(e);
    }
    let mut syms: Vec<&str> = ix.target_syms.iter().map(String::as_str).collect();
    syms.sort_unstable();
    h.update_u32(syms.len() as u32);
    for s in syms {
        h.update_str(s);
    }
    let mut callees: Vec<&str> = ix.shifted_ix_callees.iter().map(String::as_str).collect();
    callees.sort_unstable();
    h.update_u32(callees.len() as u32);
    for c in callees {
        h.update_str(c);
    }
}

fn collect_ident_tokens(text: &str, out: &mut BTreeSet<String>) {
    let code = text.split(';').next().unwrap_or(text);
    let bytes = code.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let tok = &code[start..i];
            if tok.len() >= 2 {
                out.insert(tok.to_string());
            }
        } else {
            i += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_z80_fn_key(
    chunk: &[LirLine],
    uchiguri_equ: Option<&LirLine>,
    size_mode: bool,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    multi_fn_ram_syms: &HashSet<String>,
    hal_callee_summaries: &ModuleCalleeSummaries,
    callee_dead_regs: &HashMap<String, u8>,
    remat_info: Option<&RematProgramInfo>,
) -> String {
    let mut h = Sha256::new();
    h.update_str("aun-z80-fn-peep-v3");
    h.update_str(compiler_fingerprint());
    h.update_bool(size_mode);
    if let Some(eq) = uchiguri_equ {
        h.update_bool(true);
        h.update_str(&eq.render_zilog());
    } else {
        h.update_bool(false);
    }

    let mut defined_labels: BTreeSet<&str> = BTreeSet::new();
    let mut referenced_tokens: BTreeSet<String> = BTreeSet::new();
    h.update_u32(chunk.len() as u32);
    for line in chunk {
        h.update_bool(line.inline_asm);
        h.update_bool(line.annotations.stack_args);
        let rendered = line.render_zilog();
        h.update_str(&rendered);
        if let LirItem::Label(lbl) = &line.item {
            defined_labels.insert(lbl.as_str());
        }
        collect_ident_tokens(&rendered, &mut referenced_tokens);
    }

    // Per-function metadata for labels defined in this chunk.
    h.update_u32(defined_labels.len() as u32);
    for lbl in &defined_labels {
        h.update_str(lbl);
        if let Some(ranges) = fn_private_ranges.get(*lbl) {
            h.update_u32(ranges.len() as u32);
            for &(s, e) in ranges {
                h.update_u16(s);
                h.update_u16(e);
            }
        } else {
            h.update_u32(0);
        }
        if let Some(&(s, e)) = fn_sb_ranges.get(*lbl) {
            h.update_bool(true);
            h.update_u16(s);
            h.update_u16(e);
        } else {
            h.update_bool(false);
        }
        h.update_bool(no_bc_fns.contains(*lbl));
        if let Some(ri) = remat_info {
            h.update_bool(ri.rom_ix_fns.contains(*lbl));
            if let Some(ix) = ri.fn_ix_bases.get(*lbl) {
                h.update_bool(true);
                hash_ix_base_info(&mut h, ix);
            } else {
                h.update_bool(false);
            }
        }
    }

    // Formatted `(__aun_ram ...)` keys referenced in this chunk that also appear in another chunk
    // (`multi_fn_ram_syms` stores expressions like `"__aun_ram + 12"` that identifier-only
    // `collect_ident_tokens` cannot match).
    let multi_ram_keys: BTreeSet<String> = if multi_fn_ram_syms.is_empty() {
        BTreeSet::new()
    } else {
        super::collect_ram_keys_in_chunk(chunk)
            .into_iter()
            .filter(|k| multi_fn_ram_syms.contains(k))
            .collect()
    };
    h.update_u32(multi_ram_keys.len() as u32);
    for key in &multi_ram_keys {
        h.update_str(key);
    }

    // Callee and referenced-symbol metadata (only for tokens appearing in this chunk).
    for tok in &referenced_tokens {
        let tok = tok.as_str();
        let in_multi = multi_fn_ram_syms.contains(tok);
        let clob = hal_callee_summaries.fn_clobbers.get(tok);
        let kills_a = hal_callee_summaries.fn_kills_a.contains(tok);
        let pres = hal_callee_summaries.fn_preserves_regs.get(tok);
        let no_hl = hal_callee_summaries.fn_no_hl_input.contains(tok);
        let no_mw = hal_callee_summaries.fn_no_mem_write.contains(tok);
        let dead = callee_dead_regs.get(tok);
        let ri_rom = remat_info.is_some_and(|ri| ri.rom_const_syms.contains(tok));
        let ri_vol = remat_info.is_some_and(|ri| ri.volatile_or_irq_syms.contains(tok));
        let ri_wr = remat_info.and_then(|ri| ri.fn_writes.get(tok));
        if in_multi
            || clob.is_some()
            || kills_a
            || pres.is_some()
            || no_hl
            || no_mw
            || dead.is_some()
            || ri_rom
            || ri_vol
            || ri_wr.is_some()
        {
            h.update_str(tok);
            h.update_bool(in_multi);
            h.update_u16(clob.map_or(0xFFFF, |r| r.bits()));
            h.update_bool(clob.is_some());
            h.update_bool(kills_a);
            h.update_u16(pres.map_or(0, |r| r.bits()));
            h.update_bool(pres.is_some());
            h.update_bool(no_hl);
            h.update_bool(no_mw);
            h.update(&[dead.copied().unwrap_or(0), u8::from(dead.is_some())]);
            h.update_bool(ri_rom);
            h.update_bool(ri_vol);
            if let Some(w) = ri_wr {
                h.update_bool(true);
                hash_write_summary(&mut h, w);
            } else {
                h.update_bool(false);
            }
        }
    }

    if let Some(ri) = remat_info {
        h.update_bool(true);
        h.update_u32(ri.volatile_or_irq_ranges.len() as u32);
        for &(s, e) in &ri.volatile_or_irq_ranges {
            h.update_u32(s);
            h.update_u32(e);
        }
        h.update_u32(ri.static_global_ranges.len() as u32);
        for &(s, e) in &ri.static_global_ranges {
            h.update_u32(s);
            h.update_u32(e);
        }
    } else {
        h.update_bool(false);
    }

    h.finalize_hex()
}

pub(super) fn encode_lir_lines(lines: &[LirLine]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + lines.len() * 24);
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&(lines.len() as u32).to_le_bytes());
    for line in lines {
        out.push(u8::from(line.inline_asm));
        let rendered = line.render_zilog();
        let b = rendered.as_bytes();
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    out
}

pub(super) fn decode_lir_lines(bytes: &[u8]) -> Option<Vec<LirLine>> {
    if bytes.len() < 9 || &bytes[..5] != CACHE_MAGIC {
        return None;
    }
    let count = u32::from_le_bytes(bytes[5..9].try_into().ok()?) as usize;
    let mut pos = 9usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 5 > bytes.len() {
            return None;
        }
        let inline_asm = bytes[pos] != 0;
        let len = u32::from_le_bytes(bytes[pos + 1..pos + 5].try_into().ok()?) as usize;
        pos += 5;
        if pos + len > bytes.len() {
            return None;
        }
        let spelling = std::str::from_utf8(&bytes[pos..pos + len])
            .ok()?
            .to_string();
        pos += len;
        out.push(LirLine::from_cached_spelling(spelling, inline_asm));
    }
    if pos != bytes.len() {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn z80_per_function_disk_cache_reuses_unchanged_fns_and_matches_uncached() {
        let make_src = |c_val: u8| {
            format!(
                r#"
                target pc88 : z80 {{
                    space Rom @ 0x0000..0x7FFF;
                    space Ram @ 0xC000..0xEFFF;
                    stack Stack @ 0xF000..0xF0FF;
                }}
                #[inline(never)]
                fn fn_a(x: u8) -> u8 {{
                    let y: u8 = (x +% 3u8) ^ 0x5Au8;
                    io_out(1u8, y);
                    y +% 1u8
                }}
                #[inline(never)]
                fn fn_b(x: u8) -> u8 {{
                    let y: u8 = (x +% 7u8) ^ 0xA5u8;
                    io_out(2u8, y);
                    y +% 2u8
                }}
                #[inline(never)]
                fn fn_c(x: u8) -> u8 {{
                    let y: u8 = (x +% {c_val}u8) ^ 0x3Cu8;
                    io_out(3u8, y);
                    y +% 3u8
                }}
                pub fn main() {{
                    let v: u8 = io_in(0u8);
                    let r: u8 = fn_a(v) +% fn_b(v) +% fn_c(v);
                    io_out(4u8, r);
                }}
                "#
            )
        };

        let cache_dir =
            std::env::temp_dir().join(format!("aun-z80-fn-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        let prog1 = aun_front::compile_str(0, &make_src(11)).expect("front1");
        let out1 = aun_ir::disk_cache::with_active_cache_dir(Some(cache_dir.clone()), || {
            crate::compile_z80_with_options(&prog1, &[], crate::CompileOptions::release())
                .expect("z80 build 1")
        });
        let stats1 = aun_ir::disk_cache::cache_stats(&cache_dir);
        assert!(
            stats1.fn_entries >= 3,
            "expected at least 3 cached Z80 functions, got {}",
            stats1.fn_entries
        );

        // Edit ONLY fn_c: fn_a and fn_b must hit the per-function disk cache!
        let prog2 = aun_front::compile_str(0, &make_src(29)).expect("front2");
        let out2_cached =
            aun_ir::disk_cache::with_active_cache_dir(Some(cache_dir.clone()), || {
                crate::compile_z80_with_options(&prog2, &[], crate::CompileOptions::release())
                    .expect("z80 build 2 cached")
            });
        let stats2 = aun_ir::disk_cache::cache_stats(&cache_dir);
        assert_eq!(
            stats2.fn_entries,
            stats1.fn_entries + 1,
            "editing only fn_c should add exactly 1 new fn cache entry (before={}, after={})",
            stats1.fn_entries,
            stats2.fn_entries
        );

        // Uncached build of prog2 must be bit-for-bit identical to cached build.
        let out2_uncached = aun_ir::disk_cache::with_active_cache_dir(None, || {
            crate::compile_z80_with_options(&prog2, &[], crate::CompileOptions::release())
                .expect("z80 build 2 uncached")
        });
        assert_eq!(out2_cached.resident_bin, out2_uncached.resident_bin);
        assert_eq!(out2_cached.asm_listing, out2_uncached.asm_listing);
        assert_ne!(out1.resident_bin, out2_cached.resident_bin);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn multi_fn_ram_syms_formatted_key_invalidates_fn_key() {
        use super::*;
        let chunk = LirLine::parse_legacy_lines(&[
            "foo:".to_string(),
            "    ld a, (__aun_ram + 12)".to_string(),
            "    inc a".to_string(),
            "    ld (__aun_ram + 12), a".to_string(),
            "    ret".to_string(),
        ]);
        let empty_priv = HashMap::new();
        let empty_sb = HashMap::new();
        let empty_no_bc = HashSet::new();
        let empty_summaries = ModuleCalleeSummaries::default();
        let empty_dead = HashMap::new();

        let multi_empty = HashSet::new();
        let mut multi_hit = HashSet::new();
        multi_hit.insert("__aun_ram + 12".to_string());
        let mut multi_other = HashSet::new();
        multi_other.insert("__aun_ram + 99".to_string());

        let k_empty = compute_z80_fn_key(
            &chunk,
            None,
            false,
            &empty_priv,
            &empty_sb,
            &empty_no_bc,
            &multi_empty,
            &empty_summaries,
            &empty_dead,
            None,
        );
        let k_hit = compute_z80_fn_key(
            &chunk,
            None,
            false,
            &empty_priv,
            &empty_sb,
            &empty_no_bc,
            &multi_hit,
            &empty_summaries,
            &empty_dead,
            None,
        );
        let k_other = compute_z80_fn_key(
            &chunk,
            None,
            false,
            &empty_priv,
            &empty_sb,
            &empty_no_bc,
            &multi_other,
            &empty_summaries,
            &empty_dead,
            None,
        );

        assert_ne!(
            k_empty, k_hit,
            "formatted multi_fn_ram_syms entry '__aun_ram + 12' must change fn cache key"
        );
        assert_eq!(
            k_empty, k_other,
            "unrelated multi_fn_ram_syms entry must not invalidate fn cache key"
        );
    }

    #[test]
    fn stage1_fn_cache_roundtrips_typed_lines_and_tracks_stats() {
        use super::*;
        let cache = Stage1FnCache::new();
        let lines = LirLine::parse_legacy_lines(&[
            "foo:".to_string(),
            "    ld a, 1".to_string(),
            "    ret".to_string(),
        ]);

        assert!(cache.get("k1").is_none());
        assert_eq!(cache.stats(), (0, 1));

        cache.insert("k1".to_string(), &lines);
        assert_eq!(cache.get("k1"), Some(lines));
        assert_eq!(cache.stats(), (1, 1));
    }
}
