//! Project root (`aun.toml`) discovery and source list parsing (delegated to `aun_front::manifest`).

use std::path::{Path, PathBuf};

/// Discover the compilation unit roots for a given `.aun` file.
pub fn resolve_project_sources(file_path: &Path) -> Vec<PathBuf> {
    aun_front::manifest::resolve_project_sources(file_path)
}

/// Like [`resolve_project_sources`], also returning the discovered `aun.toml` path (if any).
pub fn resolve_project_sources_with_manifest(file_path: &Path) -> (Vec<PathBuf>, Option<PathBuf>) {
    aun_front::manifest::resolve_project_sources_with_manifest(file_path)
}
