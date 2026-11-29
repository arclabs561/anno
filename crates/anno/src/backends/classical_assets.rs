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

pub(super) fn cached_path(file: &str) -> std::path::PathBuf {
    hf_loader::model_cache_dir(&hf_loader::hub_cache_dir(), REPO)
        .join("snapshots")
        .join(REVISION)
        .join(file)
}

/// Cache successful parses. A later constructor can retry a failed first download.
pub(super) fn load<T: DeserializeOwned + Clone>(
    cache: &OnceLock<T>,
    file: &str,
    digest: &str,
) -> crate::Result<T> {
    if let Some(value) = cache.get() {
        return Ok(value.clone());
    }
    let path = cached_path(file);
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
    let value = result.map_err(|error| crate::Error::Retrieval(format!(
        "Cannot load {REPO}/{file} at {REVISION}: {error}. To prepare the cache, run `hf download {REPO} {file} --revision {REVISION}`."
    )))?;
    Ok(cache.get_or_init(|| value).clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_corrupt_or_missing_cached_tables_before_parsing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("table.json");
        let json = b"[1,2]";
        let digest = "49a64717d5d4cb19952e6eac2946415cf6879adacf9908e7d872332d32c6e684";
        assert!(read_verified::<Vec<u8>>(&path, digest).is_err());
        std::fs::write(&path, json).unwrap();
        assert_eq!(read_verified::<Vec<u8>>(&path, digest).unwrap(), [1, 2]);
        std::fs::write(&path, b"[3,4]").unwrap();
        let error = read_verified::<Vec<u8>>(&path, digest).unwrap_err();
        assert!(error.to_string().contains("SHA-256 mismatch"));
    }
}
