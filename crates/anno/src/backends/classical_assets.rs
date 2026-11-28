//! Verified parameters for the native classical readers.
use super::hf_loader;
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::{path::Path, sync::OnceLock};

const REPO: &str = "arclabs561/anno-classical-ner";
const REVISION: &str = "d0432ebd218a5e1434f40a2d8903ae207729122a";

fn read_verified<T: DeserializeOwned>(path: &Path, digest: &str) -> crate::Result<T> {
    let bytes = std::fs::read(path)?;
    let actual: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if actual != digest {
        return Err(crate::Error::Retrieval(format!(
            "SHA-256 mismatch for {}",
            path.display()
        )));
    }
    serde_json::from_slice(&bytes).map_err(|e| crate::Error::Retrieval(e.to_string()))
}

/// Cache successful parses. A later constructor can retry a failed first download.
pub(super) fn load<T: DeserializeOwned + Clone>(
    cache: &OnceLock<T>,
    file: &str,
    digest: &str,
) -> Option<T> {
    if let Some(value) = cache.get() {
        return Some(value.clone());
    }
    let path = hf_loader::model_cache_dir(&hf_loader::hub_cache_dir(), REPO)
        .join("snapshots")
        .join(REVISION)
        .join(file);
    let result = read_verified(&path, digest);
    #[cfg(feature = "hub-downloads")]
    let result = result.or_else(|error| {
        if hf_loader::no_downloads() {
            return Err(error);
        }
        let repo = hf_loader::hub_model(&hf_loader::model_source()?, REPO);
        let downloaded = if path.is_file() {
            // Replace an unreadable or corrupt cached file using the Hub's blob lock.
            repo.download_file()
                .filename(file)
                .revision(REVISION)
                .force_download(true)
                .send()?
        } else {
            hf_loader::download_model_file_at_revision(&repo, Some(REVISION), &[file])?
        };
        read_verified(&downloaded, digest)
    });
    match result {
        Ok(value) => Some(cache.get_or_init(|| value).clone()),
        Err(error) => {
            log::warn!("Using heuristic parameters: {file}: {error}");
            None
        }
    }
}
