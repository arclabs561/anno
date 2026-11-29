//! GLiNER poly-encoder backend for zero-shot NER with inter-label interactions.
//!
//! The poly-encoder architecture uses a shared text+entity encoder with attention-based
//! fusion, rather than the separate bi-encoder heads used by standard GLiNER. This allows
//! entity type labels to attend to each other and to the text context jointly, which can
//! improve extraction quality when labels are semantically related.
//!
//! ## ONNX Model Format
//!
//! The ONNX model is exported by a companion Python script. Inputs:
//!
//! - `input_ids`: `[batch, seq_len]` (i64)
//! - `attention_mask`: `[batch, seq_len]` (i64)
//! - `words_mask`: `[batch, seq_len]` (i64) -- maps subword tokens to word indices
//! - `text_lengths`: `[batch, 1]` (i64) -- number of words in each text
//! - `span_idx`: `[batch, num_spans, 2]` (i64) -- start/end word indices per span
//! - `span_mask`: `[batch, num_spans]` (bool) -- which spans are valid
//!
//! The split export sends label IDs and masks to `label_encoder.onnx`, then passes
//! its `labels_embeddings` output to `model.onnx`. The loaded model reuses the
//! latest ordered label schema across documents when its key and tensor fit in 4 MiB.
//! Fused graphs accept label IDs directly.
//!
//! - `labels_input_ids`: `[num_labels, label_seq_len]` (i64) -- tokenized entity labels
//! - `labels_attention_mask`: `[num_labels, label_seq_len]` (i64)
//!
//! Output:
//!
//! - `logits`: `[batch, seq_len, num_spans, num_classes]` (f32) -- span logits
//!
//! ## Usage
//!
//! ```rust,ignore
//! use anno::backends::gliner_poly::GLiNERPoly;
//! use anno::backends::inference::ZeroShotNER;
//!
//! let model = GLiNERPoly::new("knowledgator/gliner-bi-large-v1.0")?;
//! let entities = model.extract_with_types(
//!     "John works at Apple in Cupertino",
//!     &["person", "organization", "location"],
//!     0.5,
//! )?;
//! ```

#![allow(unused_imports)] // EntityType used conditionally

#[cfg(feature = "onnx-local")]
mod export;
#[cfg(feature = "onnx-local")]
mod inference;

use crate::backends::inference::ZeroShotNER;
use crate::EntityCategory;
use crate::{Entity, EntityType, Error, Language, Result};

/// Default entity types for zero-shot GLiNERPoly when used via the Model trait.
const DEFAULT_POLY_LABELS: &[&str] = &[
    "person",
    "organization",
    "location",
    "date",
    "time",
    "money",
    "percent",
    "product",
    "event",
    "facility",
];

/// Local cache directories where exported ONNX models may reside.
///
/// The export script writes to `~/.cache/anno/models/gliner-poly/` by default;
/// `cache_dir()` may resolve to a platform-specific location (e.g. `~/Library/Caches/anno`
/// on macOS).
#[cfg(feature = "onnx-local")]
fn local_model_cache_candidates() -> [std::path::PathBuf; 2] {
    [
        crate::env::cache_dir().join("models/gliner-poly"),
        dirs::home_dir()
            .unwrap_or_default()
            .join(".cache/anno/models/gliner-poly"),
    ]
}

// =============================================================================
// ONNX-enabled implementation
// =============================================================================

#[cfg(feature = "onnx-local")]
use std::sync::Mutex;

/// Poly-Encoder GLiNER backend for zero-shot NER with inter-label interactions.
///
/// Unlike the bi-encoder GLiNER (`GLiNEROnnx`), the poly-encoder fuses text and
/// entity type representations through cross-attention before scoring spans. This
/// allows label-to-label and label-to-text interactions during encoding.
///
/// Requires the `onnx` feature and a compatible ONNX export.
#[cfg(feature = "onnx-local")]
pub struct GLiNERPoly {
    session: Mutex<ort::session::Session>,
    /// The repository exporter emits a separate model producing label embeddings.
    label_encoder: Option<Mutex<SplitLabelEncoder>>,
    source_only_text: bool,
    /// Text tokenizer (DeBERTa-v3 vocab, ~128k tokens).
    tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
    /// Label tokenizer (BGE vocab, 30522 tokens) -- separate because the bi-encoder
    /// uses different encoders for text and entity labels.
    label_tokenizer: std::sync::Arc<tokenizers::Tokenizer>,
    model_name: String,
    is_quantized: bool,
}

#[cfg(feature = "onnx-local")]
struct SplitLabelEncoder {
    session: ort::session::Session,
    latest: Option<(Vec<String>, std::sync::Arc<ort::value::DynValue>)>,
}

#[cfg(feature = "onnx-local")]
impl SplitLabelEncoder {
    fn new(session: ort::session::Session) -> Self {
        Self {
            session,
            latest: None,
        }
    }
}

#[cfg(feature = "onnx-local")]
impl std::fmt::Debug for GLiNERPoly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GLiNERPoly")
            .field("model_name", &self.model_name)
            .field("is_quantized", &self.is_quantized)
            .finish_non_exhaustive()
    }
}

// =============================================================================
// Model trait (ONNX)
// =============================================================================

#[cfg(feature = "onnx-local")]
impl crate::Model for GLiNERPoly {
    fn extract_entities(&self, text: &str, _language: Option<Language>) -> Result<Vec<Entity>> {
        self.extract(text, DEFAULT_POLY_LABELS, 0.5)
    }

    fn supported_types(&self) -> Vec<EntityType> {
        DEFAULT_POLY_LABELS
            .iter()
            .map(|label| EntityType::Custom {
                name: (*label).to_string(),
                category: EntityCategory::Misc,
            })
            .collect()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "gliner_poly"
    }

    fn description(&self) -> &'static str {
        "Poly-Encoder GLiNER for zero-shot NER with inter-label interactions (ONNX)"
    }

    fn as_zero_shot(&self) -> Option<&dyn crate::backends::inference::ZeroShotNER> {
        Some(self)
    }

    fn version(&self) -> String {
        format!(
            "gliner-poly-{}-{}",
            self.model_name,
            if self.is_quantized { "q" } else { "fp32" }
        )
    }
}

// =============================================================================
// ZeroShotNER trait (ONNX)
// =============================================================================

#[cfg(feature = "onnx-local")]
impl ZeroShotNER for GLiNERPoly {
    fn extract_with_types(
        &self,
        text: &str,
        entity_types: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        self.extract(text, entity_types, threshold)
    }

    fn extract_with_descriptions(
        &self,
        text: &str,
        descriptions: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        // Poly-encoder encodes labels as text, so descriptions work the same way.
        self.extract(text, descriptions, threshold)
    }

    fn default_types(&self) -> &[&'static str] {
        DEFAULT_POLY_LABELS
    }
}

// =============================================================================
// Stub when feature disabled
// =============================================================================

#[cfg(not(feature = "onnx-local"))]
#[derive(Debug)]
/// GLiNERPoly stub (requires `onnx` feature).
pub struct GLiNERPoly {
    _private: (),
}

#[cfg(not(feature = "onnx-local"))]
impl GLiNERPoly {
    /// Create a new Poly-Encoder GLiNER model (stub -- requires `onnx` feature).
    pub fn new(_model_name: &str) -> Result<Self> {
        Err(Error::FeatureNotAvailable(
            "GLiNERPoly requires the 'onnx' feature. \
             Build with: cargo build --features onnx"
                .to_string(),
        ))
    }
}

#[cfg(not(feature = "onnx-local"))]
impl crate::Model for GLiNERPoly {
    fn extract_entities(&self, _text: &str, _language: Option<Language>) -> Result<Vec<Entity>> {
        Err(Error::FeatureNotAvailable(
            "GLiNERPoly requires the 'onnx' feature".to_string(),
        ))
    }

    fn supported_types(&self) -> Vec<EntityType> {
        vec![]
    }

    fn is_available(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "gliner_poly"
    }

    fn description(&self) -> &'static str {
        "Poly-Encoder GLiNER (requires 'onnx' feature)"
    }
}

#[cfg(not(feature = "onnx-local"))]
impl ZeroShotNER for GLiNERPoly {
    fn extract_with_types(
        &self,
        _text: &str,
        _entity_types: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Entity>> {
        Err(Error::FeatureNotAvailable(
            "GLiNERPoly requires the 'onnx' feature".to_string(),
        ))
    }

    fn extract_with_descriptions(
        &self,
        _text: &str,
        _descriptions: &[&str],
        _threshold: f32,
    ) -> Result<Vec<Entity>> {
        Err(Error::FeatureNotAvailable(
            "GLiNERPoly requires the 'onnx' feature".to_string(),
        ))
    }

    fn default_types(&self) -> &[&'static str] {
        DEFAULT_POLY_LABELS
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Test 1: construction without onnx returns FeatureNotAvailable ----
    #[test]
    #[cfg(not(feature = "onnx-local"))]
    fn test_gliner_poly_creation_no_onnx() {
        let err = GLiNERPoly::new("knowledgator/gliner-bi-large-v1.0").unwrap_err();
        assert!(
            matches!(err, Error::FeatureNotAvailable(_)),
            "expected FeatureNotAvailable, got: {err:?}"
        );
    }

    // ---- Test 2: name is stable across feature configurations ----
    #[test]
    #[cfg(not(feature = "onnx-local"))]
    fn test_gliner_poly_name_stable() {
        use crate::Model;
        let model = GLiNERPoly { _private: () };
        assert_eq!(model.name(), "gliner_poly");
    }

    // ---- Test 3: error message mentions onnx when feature disabled ----
    #[test]
    #[cfg(not(feature = "onnx-local"))]
    fn test_gliner_poly_error_mentions_onnx() {
        let err = GLiNERPoly::new("test-model").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("onnx"),
            "error should mention 'onnx', got: {msg}"
        );
    }

    // ---- Test 4: supported_types returns empty without onnx ----
    #[test]
    #[cfg(not(feature = "onnx-local"))]
    fn test_gliner_poly_supported_types_empty() {
        use crate::Model;
        let model = GLiNERPoly { _private: () };
        assert!(model.supported_types().is_empty());
    }

    // ---- Test 5: is_available returns false without onnx ----
    #[test]
    #[cfg(not(feature = "onnx-local"))]
    fn test_gliner_poly_is_not_available() {
        use crate::Model;
        let model = GLiNERPoly { _private: () };
        assert!(!model.is_available());
    }

    // ---- Test 6: ZeroShotNER returns error without onnx ----
    #[test]
    #[cfg(not(feature = "onnx-local"))]
    fn test_gliner_poly_zero_shot_error() {
        let model = GLiNERPoly { _private: () };
        let err = model
            .extract_with_types("hello", &["person"], 0.5)
            .unwrap_err();
        assert!(matches!(err, Error::FeatureNotAvailable(_)));
    }

    // ---- Tests with onnx feature enabled ----

    #[cfg(feature = "onnx-local")]
    #[test]
    #[ignore = "requires the prepared gliner-bi-edge-v2.0 FP32 export"]
    fn time_edge_split_label_reuse() {
        use std::{path::Path, time::Instant};
        let path = std::env::var_os("GLINER_POLY_MODEL_PATH").expect("set GLINER_POLY_MODEL_PATH");
        let model = GLiNERPoly::from_dir_with_options(Path::new(&path), 3, 1).unwrap();
        let labels = [
            "person",
            "organization",
            "location",
            "date",
            "product",
            "work of art",
            "disease",
            "event",
        ];
        let mut reversed = labels;
        reversed.reverse();
        let extract = |schema: &[&str]| {
            model
                .extract("Marie Curie worked in Paris.", schema, 0.35)
                .unwrap()
        };
        for schema in [&labels[..], &reversed, &["location", "product"]] {
            let scores = |entities: Vec<Entity>| {
                entities
                    .into_iter()
                    .map(|e| {
                        (
                            e.start(),
                            e.end(),
                            e.entity_type,
                            e.confidence.value().to_bits(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let fresh = scores(extract(schema));
            assert!(!fresh.is_empty());
            assert_eq!(fresh, scores(extract(schema)));
        }
        for alternate in [false, true, false, true] {
            let mut times = Vec::new();
            for i in 0..31 {
                let schema = if alternate && i % 2 == 1 {
                    &reversed
                } else {
                    &labels
                };
                let start = Instant::now();
                std::hint::black_box(extract(schema));
                if i > 0 {
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "alternate={alternate} p50={:.3} ms",
                (times[14] + times[15]) / 2.0
            );
        }
    }

    #[cfg(feature = "onnx-local")]
    #[test]
    fn split_export_routes_label_embeddings_and_preserves_source_offsets() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bughunt7_data");
        let dir = tempfile::tempdir().unwrap();
        for file in ["model.onnx", "label_encoder.onnx"] {
            std::fs::copy(
                fixtures.join("gliner_poly_split").join(file),
                dir.path().join(file),
            )
            .unwrap();
        }
        let tokenizer =
            fixtures.join("hf_home/hub/models--bh7--gliner-span/snapshots/fixture/tokenizer.json");
        for filename in ["tokenizer.json", "label_tokenizer.json"] {
            std::fs::copy(&tokenizer, dir.path().join(filename)).unwrap();
        }
        assert!(!export::Export::ready(dir.path()));
        std::fs::write(
            dir.path().join(export::FILE),
            r#"{"schema_version":1,"label_input":"embeddings","external_data":[]}"#,
        )
        .unwrap();
        assert!(export::Export::ready(dir.path()));
        let model = GLiNERPoly::from_dir(dir.path()).unwrap();
        let (ids, attention, words) = model.encode_source_words(&["À", "John", "Smith"]).unwrap();
        assert_eq!(ids, [3, 7, 8]);
        assert_eq!(attention, [1, 1, 1]);
        assert_eq!(words, [1, 2, 3]);
        let text = "À John   Smith!";
        let cached_value = |model: &GLiNERPoly| {
            let encoder = model.label_encoder.as_ref().unwrap().lock().unwrap();
            std::sync::Arc::clone(&encoder.latest.as_ref().unwrap().1)
        };
        let mut previous = None;
        for (labels, expect_hit) in [
            (["location", "person"], false),
            (["location", "person"], true),
            (["person", "location"], false),
            (["person", "location"], true),
            (["John", "location"], false),
            (["location", "person"], false),
        ] {
            let entities = model.extract(text, &labels, 0.5).unwrap();
            assert_eq!(entities.len(), 1);
            let entity = &entities[0];
            assert_eq!((entity.start(), entity.end()), (2, 14));
            assert_eq!(entity.text, "John   Smith");

            let current = cached_value(&model);
            assert_eq!(
                previous
                    .as_ref()
                    .is_some_and(|value| std::sync::Arc::ptr_eq(value, &current)),
                expect_hit
            );
            previous = Some(current);

            // A freshly loaded instance always encodes the schema; compare the
            // selected label and exact score after a hit, change, or permutation.
            let fresh = GLiNERPoly::from_dir(dir.path()).unwrap();
            let expected = fresh.extract(text, &labels, 0.5).unwrap();
            assert_eq!(entity.entity_type, expected[0].entity_type);
            assert_eq!(entity.confidence, expected[0].confidence);
            assert!(!std::sync::Arc::ptr_eq(
                &cached_value(&model),
                &cached_value(&fresh)
            ));
            if labels.contains(&"person") {
                assert_eq!(entity.entity_type, EntityType::Person);
            }
        }
        assert!(model.extract(text, &["location"], 0.5).unwrap().is_empty());
        let large_label = "x".repeat(4 * 1024 * 1024);
        let entities = model.extract(text, &[&large_label, "person"], 0.5).unwrap();
        assert_eq!(entities[0].entity_type, EntityType::Person);
        assert!(model
            .label_encoder
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .latest
            .is_none());
        std::fs::remove_file(dir.path().join("label_encoder.onnx")).unwrap();
        assert!(!export::Export::ready(dir.path()));
        assert!(GLiNERPoly::from_dir(dir.path()).is_err());
    }

    #[test]
    #[cfg(feature = "onnx-local")]
    fn test_gliner_poly_name_onnx() {
        // Verify that GLiNERPoly::new fails gracefully with a bad model name.
        // Skip if a local cache exists, because new() finds the cached model
        // before ever consulting the model_name argument.
        for cache in &local_model_cache_candidates() {
            if cache.join("model.onnx").exists() && cache.join("tokenizer.json").exists() {
                eprintln!(
                    "skipping: local gliner-poly cache exists at {}",
                    cache.display()
                );
                return;
            }
        }
        let err = GLiNERPoly::new("nonexistent/model-that-does-not-exist").unwrap_err();
        assert!(
            matches!(err, Error::Retrieval(_)),
            "expected Retrieval error, got: {err:?}"
        );
    }

    #[test]
    #[cfg(feature = "onnx-local")]
    fn test_gliner_poly_capabilities() {
        // Verify capabilities are reported correctly by checking the default labels.
        assert!(!DEFAULT_POLY_LABELS.is_empty());
        assert!(DEFAULT_POLY_LABELS.contains(&"person"));
        assert!(DEFAULT_POLY_LABELS.contains(&"organization"));
    }

    // ---- Pure logic tests (work regardless of feature flags) ----

    #[test]
    fn test_default_poly_labels_complete() {
        assert!(DEFAULT_POLY_LABELS.contains(&"person"));
        assert!(DEFAULT_POLY_LABELS.contains(&"organization"));
        assert!(DEFAULT_POLY_LABELS.contains(&"location"));
        assert!(DEFAULT_POLY_LABELS.contains(&"date"));
        // Should have a reasonable number of default labels
        assert!(
            DEFAULT_POLY_LABELS.len() >= 8,
            "expected >= 8 labels, got {}",
            DEFAULT_POLY_LABELS.len()
        );
    }

    #[cfg(feature = "onnx-local")]
    #[test]
    fn test_make_span_tensors_empty() {
        let (span_idx, span_mask) = GLiNERPoly::make_span_tensors(0);
        assert!(span_idx.is_empty());
        assert!(span_mask.is_empty());
    }

    #[cfg(feature = "onnx-local")]
    #[test]
    fn test_make_span_tensors_single_word() {
        let (span_idx, span_mask) = GLiNERPoly::make_span_tensors(1);
        // 1 word -> 1 span: (0, 0), padded to MAX_SPAN_WIDTH slots
        let max_w = inference::MAX_SPAN_WIDTH;
        assert_eq!(span_mask.len(), max_w);
        assert!(span_mask[0]); // first span is valid
                               // Remaining should be false
        for m in &span_mask[1..] {
            assert!(!m, "extra span slots should be masked");
        }
        // First span: start=0, end=0
        assert_eq!(span_idx[0], 0);
        assert_eq!(span_idx[1], 0);
    }

    #[cfg(feature = "onnx-local")]
    #[test]
    fn test_make_span_tensors_three_words() {
        let (span_idx, span_mask) = GLiNERPoly::make_span_tensors(3);
        let max_w = inference::MAX_SPAN_WIDTH;
        let num_spans = 3 * max_w;
        assert_eq!(span_mask.len(), num_spans);
        assert_eq!(span_idx.len(), num_spans * 2);

        // First word (start=0): spans (0,0), (0,1), (0,2) -> 3 valid
        assert!(span_mask[0]); // (0,0)
        assert!(span_mask[1]); // (0,1)
        assert!(span_mask[2]); // (0,2)

        // Verify span values for first word
        assert_eq!((span_idx[0], span_idx[1]), (0, 0));
        assert_eq!((span_idx[2], span_idx[3]), (0, 1));
        assert_eq!((span_idx[4], span_idx[5]), (0, 2));

        // Second word (start=1): spans (1,1), (1,2) -> 2 valid
        let base = max_w;
        assert!(span_mask[base]); // (1,1)
        assert!(span_mask[base + 1]); // (1,2)
        if max_w > 2 {
            assert!(!span_mask[base + 2]); // no (1,3)
        }

        // Third word (start=2): only (2,2) -> 1 valid
        let base = 2 * max_w;
        assert!(span_mask[base]); // (2,2)
        if max_w > 1 {
            assert!(!span_mask[base + 1]);
        }
    }

    #[cfg(feature = "onnx-local")]
    #[test]
    fn test_local_model_cache_candidates() {
        let paths = local_model_cache_candidates();
        assert!(paths.len() >= 2, "should have at least 2 candidate paths");
        for p in &paths {
            assert!(
                p.to_string_lossy().contains("gliner-poly") || p.to_string_lossy().contains("anno"),
                "cache path should reference gliner-poly or anno: {:?}",
                p
            );
        }
    }
}
