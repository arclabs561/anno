//! Verified parameters for the native classical readers.
use super::hf_loader;
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const REPO: &str = "arclabs561/anno-classical-ner";
const REVISION: &str = "d0432ebd218a5e1434f40a2d8903ae207729122a";

/// Cache successful parses. A later constructor can retry a failed first download.
pub(super) fn load<T: DeserializeOwned + Clone>(
    cache: &OnceLock<T>,
    file: &str,
    digest: &str,
) -> Option<T> {
    if let Some(value) = cache.get() {
        return Some(value.clone());
    }
    let read = || -> crate::Result<T> {
        #[cfg(feature = "hub-downloads")]
        let path = {
            let repo = hf_loader::hub_model(&hf_loader::model_source()?, REPO);
            hf_loader::download_model_file_at_revision(&repo, Some(REVISION), &[file])?
        };
        #[cfg(not(feature = "hub-downloads"))]
        let path = hf_loader::model_cache_dir(&hf_loader::hub_cache_dir(), REPO)
            .join("snapshots")
            .join(REVISION)
            .join(file);
        let bytes = std::fs::read(path)?;
        let actual: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if actual != digest {
            return Err(crate::Error::Retrieval(format!(
                "SHA-256 mismatch for {file}"
            )));
        }
        serde_json::from_slice(&bytes).map_err(|e| crate::Error::Retrieval(e.to_string()))
    };
    match read() {
        Ok(value) => Some(cache.get_or_init(|| value).clone()),
        Err(error) => {
            log::warn!("Using heuristic parameters: {file}: {error}");
            None
        }
    }
}
