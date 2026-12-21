//! Zero-dependency content-addressed disk cache (`aun-ir::disk_cache`).
//!
//! Entries are keyed by `SHA-256(compiler_fingerprint || inputs)` so bisecting across
//! both source commits and compiler builds hits previously synthesized artifacts without
//! stale-cache collisions. Entries are never auto-evicted on compiler version change;
//! users clear them explicitly via `aun cache clean`.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// Minimal FIPS 180-4 SHA-256 streaming hasher (zero external dependencies).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Feeds a length-prefixed byte slice to prevent domain-boundary collisions.
    pub fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    /// Feeds a length-prefixed string.
    pub fn update_str(&mut self, s: &str) {
        self.update_len_prefixed(s.as_bytes());
    }

    pub fn update_u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    pub fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    pub fn update_u16(&mut self, v: u16) {
        self.update(&v.to_le_bytes());
    }

    pub fn update_bool(&mut self, v: bool) {
        self.update(&[u8::from(v)]);
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.update(&[0x80]);
        let pad_zero = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        let zeros = [0u8; 64];
        let mut rem = pad_zero;
        while rem > 0 {
            let chunk = rem.min(64);
            self.update(&zeros[..chunk]);
            rem -= chunk;
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }
}

/// Computes the SHA-256 hex digest of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        fs::File::open(path).map_err(|e| format!("failed to open `{}`: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Returns a stable SHA-256 fingerprint of the currently executing compiler binary.
///
/// Computed once per process. Any change to the compiler binary (including uncommitted
/// local rebuilds or `git bisect` across compiler commits) automatically yields a distinct
/// fingerprint while preserving older entries for fast round-trip bisects.
pub fn compiler_fingerprint() -> &'static str {
    static FINGERPRINT: OnceLock<String> = OnceLock::new();
    FINGERPRINT.get_or_init(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| sha256_file(&p).ok())
            .unwrap_or_else(|| {
                let mut h = Sha256::new();
                h.update_str(env!("CARGO_PKG_VERSION"));
                h.finalize_hex()
            })
    })
}

/// Resolves the default disk cache directory (`AUN_CACHE_DIR`, `$XDG_CACHE_HOME/aun`,
/// or `$HOME/.cache/aun`). Returns `None` when `AUN_CACHE_DIR` is explicitly set to
/// `"0"`, `"off"`, or `"none"`, or when no home directory is available.
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(val) = std::env::var("AUN_CACHE_DIR") {
        let t = val.trim();
        if t.is_empty()
            || t == "0"
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("none")
        {
            return None;
        }
        return Some(PathBuf::from(t));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("aun"));
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Some(PathBuf::from(home).join(".cache").join("aun"));
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return Some(PathBuf::from(local).join("aun").join("cache"));
    }
    None
}

/// Summary of disk cache usage reported by `aun cache status`.
#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub dir: PathBuf,
    pub build_entries: usize,
    pub blob_entries: usize,
    pub fn_entries: usize,
    pub total_bytes: u64,
}

fn count_files_recursive(path: &Path) -> usize {
    let Ok(rd) = fs::read_dir(path) else {
        return 0;
    };
    let mut count = 0usize;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(meta) = entry.metadata() {
            if meta.is_dir() {
                count = count.saturating_add(count_files_recursive(&p));
            } else if meta.is_file() {
                count = count.saturating_add(1);
            }
        }
    }
    count
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(path) else {
        return 0;
    };
    let mut sum = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(meta) = entry.metadata() {
            if meta.is_dir() {
                sum = sum.saturating_add(dir_size_bytes(&p));
            } else {
                sum = sum.saturating_add(meta.len());
            }
        }
    }
    sum
}

/// Computes entry counts and total disk usage for `cache_dir`.
pub fn cache_stats(cache_dir: &Path) -> CacheStats {
    let builds_dir = cache_dir.join("builds");
    let blobs_dir = cache_dir.join("blobs");
    let fns_dir = cache_dir.join("fns");
    let build_entries = fs::read_dir(&builds_dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().join("files").is_dir())
                .count()
        })
        .unwrap_or(0);
    let blob_entries = fs::read_dir(&blobs_dir)
        .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
        .unwrap_or(0);
    let fn_entries = count_files_recursive(&fns_dir);
    let total_bytes = dir_size_bytes(&builds_dir)
        .saturating_add(dir_size_bytes(&blobs_dir))
        .saturating_add(dir_size_bytes(&fns_dir));
    CacheStats {
        dir: cache_dir.to_path_buf(),
        build_entries,
        blob_entries,
        fn_entries,
        total_bytes,
    }
}

/// Explicitly deletes all cached entries under `cache_dir` (`aun cache clean`).
pub fn cache_clean(cache_dir: &Path) -> Result<CacheStats, String> {
    let before = cache_stats(cache_dir);
    for sub in ["builds", "blobs", "fns", "tmp"] {
        let p = cache_dir.join(sub);
        if p.exists() {
            fs::remove_dir_all(&p)
                .map_err(|e| format!("failed to remove `{}`: {e}", p.display()))?;
        }
    }
    Ok(before)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<usize, String> {
    fs::create_dir_all(dst).map_err(|e| format!("failed to create `{}`: {e}", dst.display()))?;
    let mut count = 0usize;
    let rd = fs::read_dir(src).map_err(|e| format!("failed to read `{}`: {e}", src.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("failed to read dir entry: {e}"))?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        let ty = entry
            .file_type()
            .map_err(|e| format!("failed to stat `{}`: {e}", sp.display()))?;
        if ty.is_dir() {
            count += copy_dir_recursive(&sp, &dp)?;
        } else if ty.is_file() {
            fs::copy(&sp, &dp).map_err(|e| {
                format!(
                    "failed to copy `{}` to `{}`: {e}",
                    sp.display(),
                    dp.display()
                )
            })?;
            count += 1;
        }
    }
    Ok(count)
}

/// Creates a unique temporary staging directory under `<cache_dir>/tmp/` for an atomic
/// Level 1 build-cache miss.
pub fn create_staging_dir(cache_dir: &Path) -> Result<PathBuf, String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp_root = cache_dir.join("tmp");
    fs::create_dir_all(&tmp_root)
        .map_err(|e| format!("failed to create `{}`: {e}", tmp_root.display()))?;
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = tmp_root.join(format!("stage-{pid}-{seq}-{nanos}"));
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create `{}`: {e}", dir.display()))?;
    Ok(dir)
}

/// Restores all cached build outputs for `key` into `out_dir`, returning `Ok(Some(file_count))`
/// on a cache hit or `Ok(None)` on a miss.
pub fn restore_build_entry(
    cache_dir: &Path,
    key: &str,
    out_dir: &Path,
) -> Result<Option<usize>, String> {
    let files_dir = cache_dir.join("builds").join(key).join("files");
    if !files_dir.is_dir() {
        return Ok(None);
    }
    let count = copy_dir_recursive(&files_dir, out_dir)?;
    Ok(Some(count))
}

/// Copies all build artifacts from `stage_dir` into `out_dir` and atomically publishes
/// `stage_dir` into `<cache_dir>/builds/<key>/files`.
pub fn store_build_entry(
    cache_dir: &Path,
    key: &str,
    stage_dir: &Path,
    out_dir: &Path,
) -> Result<(), String> {
    copy_dir_recursive(stage_dir, out_dir)?;
    let entry_dir = cache_dir.join("builds").join(key);
    let final_files = entry_dir.join("files");
    if final_files.is_dir() {
        let _ = fs::remove_dir_all(stage_dir);
        return Ok(());
    }
    fs::create_dir_all(&entry_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", entry_dir.display()))?;
    if fs::rename(stage_dir, &final_files).is_err() {
        // Another concurrent process may have raced and published the same key, or
        // stage_dir may be on a different filesystem; fall back to copy + cleanup.
        if !final_files.is_dir() {
            let _ = copy_dir_recursive(stage_dir, &final_files);
        }
        let _ = fs::remove_dir_all(stage_dir);
    }
    Ok(())
}

/// Reads raw bytes for a Level 2 blob cache entry `<cache_dir>/blobs/<key>.bin`.
pub fn read_blob_bytes(cache_dir: &Path, key: &str) -> Option<Vec<u8>> {
    let path = cache_dir.join("blobs").join(format!("{key}.bin"));
    fs::read(path).ok()
}

/// Atomically writes raw bytes for a Level 2 blob cache entry `<cache_dir>/blobs/<key>.bin`.
pub fn write_blob_bytes(cache_dir: &Path, key: &str, data: &[u8]) -> Result<(), String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let blobs_dir = cache_dir.join("blobs");
    fs::create_dir_all(&blobs_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", blobs_dir.display()))?;
    let final_path = blobs_dir.join(format!("{key}.bin"));
    if final_path.is_file() {
        return Ok(());
    }
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = blobs_dir.join(format!(".tmp-{key}-{pid}-{seq}"));
    fs::write(&tmp_path, data)
        .map_err(|e| format!("failed to write `{}`: {e}", tmp_path.display()))?;
    if fs::rename(&tmp_path, &final_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

fn fn_entry_dir(cache_dir: &Path, key: &str) -> PathBuf {
    let shard = if key.len() >= 2 { &key[..2] } else { "00" };
    cache_dir.join("fns").join(shard)
}

/// Reads raw bytes for a per-function disk cache entry `<cache_dir>/fns/<k[0..2]>/<key>.bin`.
pub fn read_fn_bytes(cache_dir: &Path, key: &str) -> Option<Vec<u8>> {
    let path = fn_entry_dir(cache_dir, key).join(format!("{key}.bin"));
    fs::read(path).ok()
}

/// Atomically writes raw bytes for a per-function disk cache entry
/// `<cache_dir>/fns/<k[0..2]>/<key>.bin`.
pub fn write_fn_bytes(cache_dir: &Path, key: &str, data: &[u8]) -> Result<(), String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let shard_dir = fn_entry_dir(cache_dir, key);
    fs::create_dir_all(&shard_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", shard_dir.display()))?;
    let final_path = shard_dir.join(format!("{key}.bin"));
    if final_path.is_file() {
        return Ok(());
    }
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = shard_dir.join(format!(".tmp-{key}-{pid}-{seq}"));
    fs::write(&tmp_path, data)
        .map_err(|e| format!("failed to write `{}`: {e}", tmp_path.display()))?;
    if fs::rename(&tmp_path, &final_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

thread_local! {
    /// Per-thread override installed by [`with_active_cache_dir`] (and inherited by scoped
    /// `parallel::par_*` worker threads) so concurrent tests never pollute each other's cache dir.
    static TLS_CACHE_DIR: std::cell::RefCell<Option<Option<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

fn active_cache_lock() -> &'static RwLock<Option<PathBuf>> {
    static ACTIVE: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();
    ACTIVE.get_or_init(|| RwLock::new(None))
}

/// Returns the active disk cache directory for the current build scope, if enabled.
pub fn active_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = TLS_CACHE_DIR.with(|c| c.borrow().clone()) {
        return dir;
    }
    active_cache_lock().read().ok()?.clone()
}

/// Runs `f` with `dir` installed as the thread-scoped active disk cache directory
/// (inherited by scoped parallel worker threads) and restores the previous value on exit.
pub fn with_active_cache_dir<T>(dir: Option<PathBuf>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<Option<PathBuf>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TLS_CACHE_DIR.with(|c| {
                *c.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = TLS_CACHE_DIR.with(|c| c.borrow_mut().replace(dir));
    let _guard = Guard(prev);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_fips_vectors() {
        let h_empty = Sha256::new().finalize_hex();
        assert_eq!(
            h_empty,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            h_abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn build_cache_store_restore_stats_and_clean_round_trip() {
        let root = std::env::temp_dir().join(format!("aun-disk-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cache_dir = root.join("cache");
        let out_a = root.join("out_a");
        let out_b = root.join("out_b");

        let key = "deadbeef01234567";
        assert_eq!(restore_build_entry(&cache_dir, key, &out_a).unwrap(), None);

        let stage = create_staging_dir(&cache_dir).unwrap();
        fs::write(stage.join("game.bin"), b"\x00\xC9").unwrap();
        fs::write(stage.join("game.sym"), b"main = 0x0100\n").unwrap();
        store_build_entry(&cache_dir, key, &stage, &out_a).unwrap();

        assert_eq!(fs::read(out_a.join("game.bin")).unwrap(), b"\x00\xC9");
        let stats = cache_stats(&cache_dir);
        assert_eq!(stats.build_entries, 1);
        assert!(stats.total_bytes >= 16);

        let restored = restore_build_entry(&cache_dir, key, &out_b).unwrap();
        assert_eq!(restored, Some(2));
        assert_eq!(fs::read(out_b.join("game.bin")).unwrap(), b"\x00\xC9");
        assert_eq!(
            fs::read(out_b.join("game.sym")).unwrap(),
            b"main = 0x0100\n"
        );

        let cleaned = cache_clean(&cache_dir).unwrap();
        assert_eq!(cleaned.build_entries, 1);
        assert_eq!(cache_stats(&cache_dir).build_entries, 0);
        let _ = fs::remove_dir_all(&root);
    }
}
