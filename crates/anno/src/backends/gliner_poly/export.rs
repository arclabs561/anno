//! Read the lightweight inventory emitted by the GLiNER exporter without opening ONNX sessions.
use crate::{Error, Result};
use serde::Deserialize;
use std::path::{Component, Path, PathBuf};

pub(super) const FILE: &str = "anno_poly_export.json";

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum LabelInput {
    TokenIds,
    Embeddings,
}

#[derive(Deserialize)]
pub(super) struct Export {
    schema_version: u32,
    #[serde(default)]
    pub(super) quantized: bool,
    label_input: LabelInput,
    external_data: Vec<String>,
}

impl Export {
    pub(super) fn graphs(quantized: bool) -> (&'static str, &'static str) {
        if quantized {
            ("model_quantized.onnx", "label_encoder_quantized.onnx")
        } else {
            ("model.onnx", "label_encoder.onnx")
        }
    }

    pub(super) fn split(&self) -> bool {
        matches!(self.label_input, LabelInput::Embeddings)
    }

    pub(super) fn read(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join(FILE);
        let file = match std::fs::File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(Error::Retrieval(format!("Read {FILE}: {error}"))),
        };
        use std::io::Read;
        let mut bytes = Vec::new();
        file.take(65537)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::Retrieval(format!("Read {FILE}: {e}")))?;
        if bytes.len() > 65536 {
            return Err(Error::Retrieval(format!("{FILE} exceeds 64 KiB")));
        }
        let export: Self = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Retrieval(format!("Invalid {FILE}: {e}")))?;
        if !matches!(
            (export.schema_version, export.quantized),
            (1, false) | (2, true)
        ) {
            return Err(Error::Retrieval(format!("Unknown {FILE} schema version")));
        }
        let (model, encoder) = Self::graphs(export.quantized);
        let mut required = vec![model, "tokenizer.json", "label_tokenizer.json"];
        if export.split() {
            required.push(encoder);
        }
        required.extend(export.external_data.iter().map(String::as_str));
        for name in required {
            let relative = Path::new(name);
            if name.is_empty()
                || name.contains(['\\', ':'])
                || !relative
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
            {
                return Err(Error::Retrieval(format!(
                    "Invalid relative asset path in {FILE}"
                )));
            }
            if !dir.join(relative).is_file() {
                return Err(Error::Retrieval(format!(
                    "Missing GLiNER Poly export asset: {name}"
                )));
            }
        }
        Ok(Some(export))
    }

    pub(super) fn ready(dir: &Path) -> bool {
        matches!(Self::read(dir), Ok(Some(_)))
    }

    /// The shared directory is the installation selected for the default backend.
    /// A named request may reuse it only when its export metadata confirms that ID.
    fn shared_dir(model: &str, candidates: &[PathBuf], legacy: bool) -> Option<PathBuf> {
        candidates
            .iter()
            .find(|dir| {
                if model != crate::models::GLINER_POLY {
                    let recorded = std::fs::File::open(dir.join("gliner_config.json"))
                        .ok()
                        .and_then(|f| serde_json::from_reader::<_, serde_json::Value>(f).ok());
                    if recorded.as_ref().and_then(|c| c["model_id"].as_str()) != Some(model) {
                        return false;
                    }
                }
                Self::ready(dir)
                    || (legacy
                        && !dir.join(FILE).exists()
                        && dir.join("model.onnx").is_file()
                        && dir.join("tokenizer.json").is_file())
            })
            .cloned()
    }

    pub(super) fn discover(
        model: &str,
        shared: &[PathBuf],
        hub: &Path,
        legacy: bool,
    ) -> Option<PathBuf> {
        let prepared = Self::shared_dir(model, shared, false).or_else(|| Self::hub_dir(hub, model));
        if prepared.is_some() {
            return prepared;
        }
        if model == crate::models::GLINER_POLY {
            if let Some(dir) = Self::hub_dir(hub, crate::models::GLINER_BI_LARGE_V1) {
                return Some(dir);
            }
        }
        if legacy {
            Self::shared_dir(model, shared, true)
        } else {
            None
        }
    }

    /// Published PyTorch sources need conversion, but a previously converted Hub
    /// snapshot may still be usable through the pre-inventory loader.
    pub(super) fn hub_source<'a>(model: &'a str, cache: &Path) -> Result<&'a str> {
        use crate::backends::hf_loader;
        use crate::models::{GLINER_BI_BASE, GLINER_BI_LARGE, GLINER_BI_LARGE_V1};
        if !matches!(
            model,
            GLINER_BI_BASE
                | GLINER_BI_LARGE
                | GLINER_BI_LARGE_V1
                | "knowledgator/gliner-bi-edge-v2.0"
                | "knowledgator/gliner-bi-small-v2.0"
        ) {
            return Ok(model);
        }
        let cached = |id| {
            let repo = hf_loader::model_cache_dir(cache, id);
            hf_loader::QUANTIZED_ONNX_PATHS
                .iter()
                .chain(hf_loader::FP32_ONNX_PATHS)
                .any(|name| hf_loader::cached_main_file(&repo, name).is_some())
        };
        if cached(model) {
            return Ok(model);
        }
        if model == GLINER_BI_LARGE && cached(GLINER_BI_LARGE_V1) {
            return Ok(GLINER_BI_LARGE_V1);
        }
        Err(Error::Retrieval(format!(
            "{model} requires a prepared ONNX export. Run uv run scripts/export_gliner_poly_onnx.py --model {model} --strategy manual and set GLINER_POLY_MODEL_PATH to its output directory."
        )))
    }

    pub(super) fn hub_dir(cache: &std::path::Path, model: &str) -> Option<PathBuf> {
        let repo = crate::backends::hf_loader::model_cache_dir(cache, model);
        [FILE.to_owned(), format!("onnx/{FILE}")]
            .into_iter()
            .find_map(|name| {
                let receipt = crate::backends::hf_loader::cached_main_file(&repo, &name)?;
                // Keep the snapshot directory so data files resolve beside the graph.
                let root = receipt.parent()?;
                Self::ready(root).then(|| root.to_owned())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::gliner_poly::GLiNERPoly;
    use std::fs;

    #[test]
    fn named_sources_do_not_borrow_an_unrelated_shared_installation() {
        use crate::models::{GLINER_BI_LARGE, GLINER_BI_LARGE_V1, GLINER_POLY};
        assert_eq!(GLINER_POLY, GLINER_BI_LARGE);
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("shared");
        let hub = tmp.path().join("hub");
        let shared = std::slice::from_ref(&dir);
        fs::create_dir(&dir).unwrap();
        for name in ["model.onnx", "tokenizer.json", "label_tokenizer.json"] {
            fs::write(dir.join(name), []).unwrap();
        }
        // Older user-installed defaults sometimes have neither an inventory nor a source ID.
        assert_eq!(
            Export::discover(GLINER_POLY, shared, &hub, true),
            Some(dir.clone())
        );
        assert!(Export::discover("different/model", shared, &hub, true).is_none());
        assert!(Export::discover(GLINER_POLY, shared, &hub, false).is_none());

        fs::write(
            dir.join("gliner_config.json"),
            serde_json::json!({"model_id":GLINER_BI_LARGE_V1}).to_string(),
        )
        .unwrap();
        assert_eq!(
            Export::discover(GLINER_BI_LARGE_V1, shared, &hub, true),
            Some(dir.clone())
        );
        fs::write(
            dir.join(FILE),
            r#"{"schema_version":1,"label_input":"token_ids","external_data":[]}"#,
        )
        .unwrap();
        assert!(Export::discover("different/model", shared, &hub, true).is_none());
        assert_eq!(
            Export::discover(GLINER_BI_LARGE_V1, shared, &hub, false),
            Some(dir.clone())
        );

        let snapshot = |id| {
            let root = crate::backends::hf_loader::model_cache_dir(&hub, id);
            let snapshot = root.join("snapshots/ready");
            fs::create_dir_all(&snapshot).unwrap();
            fs::create_dir_all(root.join("refs")).unwrap();
            fs::write(root.join("refs/main"), "ready").unwrap();
            for name in [FILE, "model.onnx", "tokenizer.json", "label_tokenizer.json"] {
                fs::copy(dir.join(name), snapshot.join(name)).unwrap();
            }
            snapshot
        };
        for size in ["edge", "small", "base", "large"] {
            let id = format!("knowledgator/gliner-bi-{size}-v2.0");
            assert!(Export::hub_source(&id, &hub)
                .unwrap_err()
                .to_string()
                .contains(&format!("--model {id} --strategy manual")));
        }
        assert_eq!(
            Export::hub_source("publisher/custom-onnx", &hub).unwrap(),
            "publisher/custom-onnx"
        );
        let v1 = snapshot(GLINER_BI_LARGE_V1);
        assert_eq!(
            Export::hub_source(GLINER_POLY, &hub).unwrap(),
            GLINER_BI_LARGE_V1
        );
        assert_eq!(
            Export::discover(GLINER_POLY, &[], &hub, false),
            Some(v1.clone())
        );
        let v2 = snapshot(GLINER_BI_LARGE);
        assert_eq!(
            Export::hub_source(GLINER_POLY, &hub).unwrap(),
            GLINER_BI_LARGE
        );
        assert_eq!(Export::discover(GLINER_POLY, &[], &hub, false), Some(v2));
        assert_eq!(
            Export::discover(GLINER_BI_LARGE_V1, &[], &hub, false),
            Some(v1)
        );
    }

    #[test]
    fn fused_hub_export_requires_its_declared_sidecar_and_no_label_graph() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path();
        let id = crate::models::GLINER_POLY;
        let hf = crate::backends::hf_loader::model_cache_dir(cache, id);
        let dir = hf.join("snapshots/fixtures").join("onnx");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(hf.join("refs")).unwrap();
        fs::write(hf.join("refs/main"), "fixtures").unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bughunt7_data");
        let assets = fixtures.join("gliner_poly_split");
        fs::copy(assets.join("fused.onnx"), dir.join("model.onnx")).unwrap();
        let tok =
            fixtures.join("hf_home/hub/models--bh7--gliner-span/snapshots/fixture/tokenizer.json");
        for file in ["tokenizer.json", "label_tokenizer.json"] {
            fs::copy(&tok, dir.join(file)).unwrap();
        }
        fs::write(
            dir.join(FILE),
            r#"{"schema_version":1,"label_input":"token_ids","external_data":["fused.weights"]}"#,
        )
        .unwrap();
        assert!(Export::hub_dir(cache, id).is_none());
        fs::copy(assets.join("fused.weights"), dir.join("fused.weights")).unwrap();
        assert_eq!(Export::hub_dir(cache, id), Some(dir.clone()));
        let model = GLiNERPoly::from_dir(&dir).unwrap();
        let out = model
            .extract("À John   Smith", &["location", "person"], 0.5)
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "John   Smith");
        assert_eq!(out[0].entity_type, crate::EntityType::Person);

        // A pre-inventory bi-encoder config still describes the source tokenizer.
        fs::remove_file(dir.join(FILE)).unwrap();
        fs::write(
            dir.join("gliner_config.json"),
            r#"{"labels_encoder":"test/labels"}"#,
        )
        .unwrap();
        assert!(Export::hub_dir(cache, id).is_none());
        let explicit = GLiNERPoly::from_dir(&dir).unwrap();
        assert!(explicit.source_only_text);
        assert_eq!(
            explicit
                .extract("À John   Smith", &["person"], 0.5)
                .unwrap()[0]
                .text,
            "John   Smith"
        );
    }

    #[test]
    fn quantized_inventory_requires_and_loads_both_selected_graphs() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bughunt7_data");
        let assets = fixtures.join("gliner_poly_split");
        let tokenizer =
            fixtures.join("hf_home/hub/models--bh7--gliner-span/snapshots/fixture/tokenizer.json");
        for file in ["tokenizer.json", "label_tokenizer.json"] {
            fs::copy(&tokenizer, dir.join(file)).unwrap();
        }
        for file in ["model.onnx", "label_encoder.onnx"] {
            fs::write(dir.join(file), b"other precision").unwrap();
        }
        fs::write(dir.join(FILE), r#"{"schema_version":2,"quantized":true,"label_input":"embeddings","external_data":[]}"#).unwrap();
        fs::copy(assets.join("model.onnx"), dir.join("model_quantized.onnx")).unwrap();
        assert!(!Export::ready(dir));
        fs::copy(
            assets.join("label_encoder.onnx"),
            dir.join("label_encoder_quantized.onnx"),
        )
        .unwrap();
        assert!(GLiNERPoly::from_dir(dir).unwrap().is_quantized);

        // Re-publishing FP32 must ignore leftover INT8 sidecars.
        fs::write(
            dir.join(FILE),
            r#"{"schema_version":1,"label_input":"embeddings","external_data":[]}"#,
        )
        .unwrap();
        assert!(GLiNERPoly::from_dir(dir).is_err());
        for file in ["model.onnx", "label_encoder.onnx"] {
            fs::copy(assets.join(file), dir.join(file)).unwrap();
        }
        assert!(!GLiNERPoly::from_dir(dir).unwrap().is_quantized);
    }

    #[test]
    fn inventory_rejects_escaping_paths_and_malformed_contents() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("export");
        fs::create_dir(&dir).unwrap();
        for file in ["model.onnx", "label_tokenizer.json", "tokenizer.json"] {
            fs::write(dir.join(file), []).unwrap();
        }
        let outside = tmp.path().join("outside");
        fs::write(&outside, []).unwrap();
        for location in [
            outside.to_str().unwrap(),
            "../outside",
            r"C:\assets\weights",
        ] {
            let data = serde_json::json!({"schema_version":1,"label_input":"token_ids","external_data":[location]});
            fs::write(dir.join(FILE), data.to_string()).unwrap();
            assert!(Export::read(&dir).is_err());
        }
        fs::write(dir.join(FILE), "{invalid").unwrap();
        assert!(Export::read(&dir).is_err());
    }
}
