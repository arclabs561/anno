//! Hugging Face cache layout shared by native readers.
use std::path::{Path, PathBuf};

#[cfg(not(feature = "hub-downloads"))]
pub(crate) fn hub_cache_dir() -> PathBuf {
    for key in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Some(path) = std::env::var_os(key) {
            return PathBuf::from(path);
        }
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs::home_dir()
                .unwrap_or_else(std::env::temp_dir)
                .join(".cache")
        });
    cache.join("huggingface").join("hub")
}

/// Directory of a model's local exports, named refs and snapshots.
pub(crate) fn model_cache_dir(cache: &Path, model: &str) -> PathBuf {
    cache.join(format!("models--{}", model.replace('/', "--")))
}
