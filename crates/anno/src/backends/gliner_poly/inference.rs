//! GLiNER poly-encoder ONNX inference engine.
//!
//! Handles model loading from HuggingFace Hub, tokenization, tensor construction,
//! and output decoding. Follows the same patterns as `gliner_onnx::inference`.

use super::export::Export;
use super::*;

/// Special token IDs for GLiNER poly-encoder models.
///
/// These match the standard GLiNER tokenizer vocabulary. If the poly-encoder
/// export uses a different tokenizer, these values may need adjustment.
const TOKEN_START: u32 = 1;
const TOKEN_END: u32 = 2;
const TOKEN_ENT: u32 = 128002;
const TOKEN_SEP: u32 = 128003;

/// Default max span width from GLiNER config.
pub(super) const MAX_SPAN_WIDTH: usize = 12;

#[cfg(feature = "onnx-local")]
impl GLiNERPoly {
    /// Is a self-contained bi-encoder export ready for offline sampling?
    #[must_use]
    pub fn local_export_available() -> bool {
        Self::prepared_export_dir(crate::models::GLINER_POLY).is_some()
    }

    fn prepared_export_dir(model_name: &str) -> Option<std::path::PathBuf> {
        if let Some(path) = std::env::var_os("GLINER_POLY_MODEL_PATH").filter(|p| !p.is_empty()) {
            let dir = std::path::PathBuf::from(path);
            return Export::ready(&dir).then_some(dir);
        }
        super::local_model_cache_candidates()
            .into_iter()
            .find(|dir| Export::ready(dir))
            .or_else(|| Export::hub_dir(&crate::backends::hf_loader::hub_cache_dir(), model_name))
    }

    fn uses_label_encoder(session: &ort::session::Session) -> Result<bool> {
        let has = |name| session.inputs().iter().any(|input| input.name() == name);
        if has("labels_embeddings") {
            Ok(true)
        } else if has("labels_input_ids") {
            Ok(false)
        } else {
            Err(Error::Retrieval(
                "GLiNER Poly graph requires a labels_embeddings or labels_input_ids input".into(),
            ))
        }
    }

    /// Create a new poly-encoder GLiNER model.
    ///
    /// Checks the local anno cache (`~/.cache/anno/models/gliner-poly/`) first.
    /// The default checkpoint needs an ONNX export. Custom Hub models may supply ONNX directly.
    ///
    /// # Arguments
    ///
    /// * `model_name` - HuggingFace model ID
    ///   (e.g., `"knowledgator/gliner-bi-large-v1.0"`)
    pub fn new(model_name: &str) -> Result<Self> {
        if let Some(path) = std::env::var_os("GLINER_POLY_MODEL_PATH").filter(|p| !p.is_empty()) {
            return Self::from_dir(path.as_ref());
        }
        if let Some(dir) = Self::prepared_export_dir(model_name) {
            return Self::from_dir(&dir);
        }
        // Explicit callers may also load older exports with a separately cached tokenizer.
        for dir in &super::local_model_cache_candidates() {
            if dir.join("model.onnx").exists() && dir.join("tokenizer.json").exists() {
                log::info!("[GLiNERPoly] Found local model in {}", dir.display());
                return Self::from_dir(dir);
            }
        }
        // The upstream default publishes PyTorch weights only. Preserve pre-exported
        // Hub caches and custom Hub models without probing six absent files on a cold run.
        if model_name == crate::models::GLINER_POLY {
            use crate::backends::hf_loader::{FP32_ONNX_PATHS, QUANTIZED_ONNX_PATHS};
            let repo = crate::backends::hf_loader::model_cache_dir(
                &crate::backends::hf_loader::hub_cache_dir(),
                model_name,
            );
            if !QUANTIZED_ONNX_PATHS
                .iter()
                .chain(FP32_ONNX_PATHS)
                .any(|name| crate::backends::hf_loader::cached_main_file(&repo, name).is_some())
            {
                return Err(Error::Retrieval(
                    "GLiNER Poly requires a prepared ONNX export. Run uv run scripts/export_gliner_poly_onnx.py --strategy manual and set GLINER_POLY_MODEL_PATH to its output directory.".into()
                ));
            }
        }
        Self::with_options(model_name, true, 3, 4)
    }

    /// Load from a local directory containing `model.onnx` and `tokenizer.json`.
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        Self::from_dir_with_options(dir, 3, 4)
    }

    /// Load from a local directory with explicit ONNX session options.
    pub fn from_dir_with_options(
        dir: &std::path::Path,
        optimization_level: u8,
        num_threads: usize,
    ) -> Result<Self> {
        use crate::backends::hf_loader::{create_onnx_session, OnnxSessionConfig};

        let receipt = Export::read(dir)?;
        let is_quantized = receipt.as_ref().is_some_and(|export| export.quantized);
        let (model_file, label_file) = Export::graphs(is_quantized);
        let model_path = dir.join(model_file);
        let tokenizer_path = dir.join("tokenizer.json");

        if !model_path.exists() {
            return Err(Error::Retrieval(format!(
                "{model_file} not found in {}",
                dir.display()
            )));
        }
        if !tokenizer_path.exists() {
            return Err(Error::Retrieval(format!(
                "tokenizer.json not found in {}",
                dir.display()
            )));
        }

        let options = || OnnxSessionConfig {
            optimization_level,
            num_threads,
            use_cpu_provider: true,
            ..Default::default()
        };
        let session = create_onnx_session(&model_path, options())?;
        let split = Self::uses_label_encoder(&session)?;
        if receipt
            .as_ref()
            .is_some_and(|export| export.split() != split)
        {
            return Err(Error::Retrieval(
                "GLiNER Poly label inputs differ from its export inventory".into(),
            ));
        }
        let label_encoder = if split {
            Some(Mutex::new(SplitLabelEncoder::new(create_onnx_session(
                &dir.join(label_file),
                options(),
            )?)))
        } else {
            None
        };

        let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| Error::Retrieval(format!("Tokenizer load: {}", e)))?;

        // Load label tokenizer from gliner_config.json -> labels_encoder field.
        let configured_encoder = Self::configured_label_encoder(&dir.join("gliner_config.json"))?;
        let label_tokenizer = Self::load_label_tokenizer(dir, configured_encoder.as_deref())?;

        log::info!(
            "[GLiNERPoly] Loaded from {} (quantized={})",
            dir.display(),
            is_quantized
        );

        Ok(Self {
            session: Mutex::new(session),
            source_only_text: split || receipt.is_some() || configured_encoder.is_some(),
            label_encoder,
            tokenizer: std::sync::Arc::new(tokenizer),
            label_tokenizer: std::sync::Arc::new(label_tokenizer),
            model_name: dir.display().to_string(),
            is_quantized,
        })
    }

    fn configured_label_encoder(config_path: &std::path::Path) -> Result<Option<String>> {
        if !config_path.is_file() {
            return Ok(None);
        }
        let file = std::fs::File::open(config_path)
            .map_err(|e| Error::Retrieval(format!("Read gliner_config.json: {e}")))?;
        let config: serde_json::Value = serde_json::from_reader(file)
            .map_err(|e| Error::Retrieval(format!("Parse gliner_config.json: {e}")))?;
        Ok(config
            .get("labels_encoder")
            .and_then(|id| id.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned))
    }

    /// Older exports use a separately cached label tokenizer.
    fn load_label_tokenizer(
        dir: &std::path::Path,
        encoder: Option<&str>,
    ) -> Result<tokenizers::Tokenizer> {
        let local = dir.join("label_tokenizer.json");
        if local.is_file() {
            return crate::backends::hf_loader::load_tokenizer(&local);
        }
        let labels_encoder_name = encoder.unwrap_or("BAAI/bge-base-en-v1.5");
        log::info!(
            "[GLiNERPoly] Downloading label tokenizer from {}",
            labels_encoder_name
        );

        let api = crate::backends::hf_loader::model_source()?;
        let repo = crate::backends::hf_loader::hub_model(&api, labels_encoder_name);
        let tok_path = crate::backends::hf_loader::download_model_file(&repo, &["tokenizer.json"])?;
        crate::backends::hf_loader::load_tokenizer(&tok_path)
    }

    /// Create a new poly-encoder GLiNER model with explicit options.
    ///
    /// # Arguments
    ///
    /// * `model_name` - HuggingFace model ID
    /// * `prefer_quantized` - Try quantized (INT8) model first for faster CPU inference
    /// * `optimization_level` - ONNX graph optimization (1-3)
    /// * `num_threads` - Intra-op thread count (0 = auto)
    pub fn with_options(
        model_name: &str,
        prefer_quantized: bool,
        optimization_level: u8,
        num_threads: usize,
    ) -> Result<Self> {
        use crate::backends::hf_loader;

        if let Some(dir) = Export::hub_dir(&crate::backends::hf_loader::hub_cache_dir(), model_name)
        {
            return Self::from_dir_with_options(&dir, optimization_level, num_threads);
        }
        let api = hf_loader::model_source()?;
        let repo = crate::backends::hf_loader::hub_model(&api, model_name);

        // Download model -- try quantized variants first if preferred.
        let (model_path, is_quantized) = hf_loader::download_onnx_model(&repo, prefer_quantized)?;

        // Download tokenizer.
        let tokenizer_path = hf_loader::download_model_file(&repo, &["tokenizer.json"])?;

        // Build ONNX session.
        let session = hf_loader::create_onnx_session(
            &model_path,
            hf_loader::OnnxSessionConfig {
                optimization_level,
                num_threads,
                use_cpu_provider: true,
                ..Default::default()
            },
        )?;

        let tokenizer = hf_loader::load_tokenizer(&tokenizer_path)?;

        let label_encoder = if Self::uses_label_encoder(&session)? {
            let path = hf_loader::download_model_file(
                &repo,
                &["label_encoder.onnx", "onnx/label_encoder.onnx"],
            )?;
            Some(Mutex::new(SplitLabelEncoder::new(
                hf_loader::create_onnx_session(
                    &path,
                    hf_loader::OnnxSessionConfig {
                        optimization_level,
                        num_threads,
                        use_cpu_provider: true,
                        ..Default::default()
                    },
                )?,
            )))
        } else {
            None
        };

        // Download label encoder tokenizer from gliner_config.json.
        let config_path = hf_loader::download_model_file(&repo, &["gliner_config.json"]).ok();
        let configured_encoder = config_path
            .as_deref()
            .and_then(|path| Self::configured_label_encoder(path).ok().flatten());
        let labels_encoder_name = configured_encoder
            .as_deref()
            .unwrap_or("BAAI/bge-base-en-v1.5");

        let label_repo = crate::backends::hf_loader::hub_model(&api, labels_encoder_name);
        let label_tok_path = hf_loader::download_model_file(&label_repo, &["tokenizer.json"])?;
        let label_tokenizer = hf_loader::load_tokenizer(&label_tok_path)?;

        log::info!(
            "[GLiNERPoly] Loaded {} (quantized={}, labels_encoder={})",
            model_name,
            is_quantized,
            labels_encoder_name
        );

        Ok(Self {
            session: Mutex::new(session),
            source_only_text: label_encoder.is_some() || configured_encoder.is_some(),
            label_encoder,
            tokenizer: std::sync::Arc::new(tokenizer),
            label_tokenizer: std::sync::Arc::new(label_tokenizer),
            model_name: model_name.to_string(),
            is_quantized,
        })
    }

    /// Check if a quantized model was loaded.
    #[must_use]
    pub fn is_quantized(&self) -> bool {
        self.is_quantized
    }

    /// Get the model name.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Extract entities from text using poly-encoder GLiNER zero-shot NER.
    ///
    /// # Arguments
    ///
    /// * `text` - Input text
    /// * `entity_types` - Entity type labels to detect (e.g., `["person", "organization"]`)
    /// * `threshold` - Confidence threshold (0.0-1.0, recommended: 0.5)
    pub fn extract(
        &self,
        text: &str,
        entity_types: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        if text.is_empty() || entity_types.is_empty() {
            return Ok(vec![]);
        }

        let source = SourceWords::new(text, self.source_only_text);
        let text_words: Vec<_> = source
            .words
            .iter()
            .map(|range| &text[range.clone()])
            .collect();
        let num_text_words = text_words.len();
        if num_text_words == 0 {
            return Ok(vec![]);
        }

        // The bi-encoder's text tokenizer sees the source words alone.
        let (input_ids, attention_mask, words_mask) = if self.source_only_text {
            self.encode_source_words(&text_words)?
        } else {
            self.encode_prompt(&text_words, entity_types)?
        };

        // Generate span tensors (same layout as GLiNEROnnx).
        let (span_idx, span_mask) = Self::make_span_tensors(num_text_words);
        let num_spans = num_text_words * MAX_SPAN_WIDTH;

        // Build ONNX tensors.
        use ndarray::{Array2, Array3};

        let seq_len = input_ids.len();

        let input_ids_arr = Array2::from_shape_vec((1, seq_len), input_ids)
            .map_err(|e| Error::Parse(format!("Array: {}", e)))?;
        let attention_mask_arr = Array2::from_shape_vec((1, seq_len), attention_mask)
            .map_err(|e| Error::Parse(format!("Array: {}", e)))?;
        let words_mask_arr = Array2::from_shape_vec((1, seq_len), words_mask)
            .map_err(|e| Error::Parse(format!("Array: {}", e)))?;
        let text_lengths_arr = Array2::from_shape_vec((1, 1), vec![num_text_words as i64])
            .map_err(|e| Error::Parse(format!("Array: {}", e)))?;
        let span_idx_arr = Array3::from_shape_vec((1, num_spans, 2), span_idx)
            .map_err(|e| Error::Parse(format!("Array: {}", e)))?;
        let span_mask_arr = Array2::from_shape_vec((1, num_spans), span_mask)
            .map_err(|e| Error::Parse(format!("Array: {}", e)))?;
        let input_ids_t = crate::backends::ort_compat::tensor_from_ndarray(input_ids_arr)
            .map_err(|e| Error::Parse(format!("Tensor: {}", e)))?;
        let attention_mask_t = crate::backends::ort_compat::tensor_from_ndarray(attention_mask_arr)
            .map_err(|e| Error::Parse(format!("Tensor: {}", e)))?;
        let words_mask_t = crate::backends::ort_compat::tensor_from_ndarray(words_mask_arr)
            .map_err(|e| Error::Parse(format!("Tensor: {}", e)))?;
        let text_lengths_t = crate::backends::ort_compat::tensor_from_ndarray(text_lengths_arr)
            .map_err(|e| Error::Parse(format!("Tensor: {}", e)))?;
        let span_idx_t = crate::backends::ort_compat::tensor_from_ndarray(span_idx_arr)
            .map_err(|e| Error::Parse(format!("Tensor: {}", e)))?;
        let span_mask_t = crate::backends::ort_compat::tensor_from_ndarray(span_mask_arr)
            .map_err(|e| Error::Parse(format!("Tensor: {}", e)))?;
        let mut inputs = ort::inputs![
            "input_ids" => input_ids_t.into_dyn(),
            "attention_mask" => attention_mask_t.into_dyn(),
            "words_mask" => words_mask_t.into_dyn(),
            "text_lengths" => text_lengths_t.into_dyn(),
            "span_idx" => span_idx_t.into_dyn(),
            "span_mask" => span_mask_t.into_dyn(),
        ];
        let embeddings;
        if let Some(encoder) = &self.label_encoder {
            embeddings = self.label_embeddings(encoder, entity_types)?;
            inputs.push(("labels_embeddings".into(), embeddings.as_ref().into()));
        } else {
            let (labels_ids_t, labels_mask_t) = self.label_tensors(entity_types)?;
            inputs.push(("labels_input_ids".into(), labels_ids_t.into()));
            inputs.push(("labels_attention_mask".into(), labels_mask_t.into()));
        }
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        // ONNX export may prune unused inputs from the traced text graph.
        inputs.retain(|(name, _)| {
            session
                .inputs()
                .iter()
                .any(|input| input.name() == name.as_ref())
        });
        let outputs = session
            .run(inputs)
            .map_err(|e| Error::Inference(format!("ONNX inference failed: {}", e)))?;

        // Decode output.
        let entities = self.decode_output(&outputs, &source, entity_types, threshold)?;
        drop(outputs);
        drop(session);

        Ok(entities)
    }

    fn label_tensors(
        &self,
        labels: &[&str],
    ) -> Result<(ort::value::Tensor<i64>, ort::value::Tensor<i64>)> {
        let (ids, mask) = self.encode_labels(labels)?;
        let shape = [labels.len(), ids.len() / labels.len()];
        let tensor = |data: Vec<i64>| {
            ort::value::Tensor::from_array((shape, data))
                .map_err(|e| Error::Parse(format!("Label tensor: {e}")))
        };
        Ok((tensor(ids)?, tensor(mask)?))
    }

    fn label_embeddings(
        &self,
        encoder: &Mutex<SplitLabelEncoder>,
        labels: &[&str],
    ) -> Result<std::sync::Arc<ort::value::DynValue>> {
        use std::sync::Arc;
        let mut encoder = encoder.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_labels, embeddings)) = &encoder.latest {
            if cached_labels.as_slice() == labels {
                return Ok(Arc::clone(embeddings));
            }
        }
        let (ids, mask) = self.label_tensors(labels)?;
        let value = encoder
            .session
            .run(ort::inputs!["labels_input_ids" => ids, "labels_attention_mask" => mask])
            .map_err(|e| Error::Inference(format!("GLiNER label encoder: {e}")))?
            .remove("labels_embeddings")
            .ok_or_else(|| {
                Error::Inference("Label encoder has no labels_embeddings output".into())
            })?;
        let embeddings = Arc::new(value);

        // Large custom schemas still run, without retaining their key or tensor.
        const MAX_CACHE_BYTES: usize = 4 * 1024 * 1024;
        let cacheable = match embeddings.dtype() {
            ort::value::ValueType::Tensor { ty, shape, .. } => {
                let bytes = ty.byte_size(shape.num_elements());
                let key_bytes = labels.iter().fold(0usize, |total, label| {
                    total
                        .saturating_add(size_of::<String>())
                        .saturating_add(label.len())
                });
                bytes > 0 && bytes.saturating_add(key_bytes) <= MAX_CACHE_BYTES
            }
            _ => false,
        };
        encoder.latest = cacheable.then(|| {
            (
                labels.iter().map(|label| (*label).to_owned()).collect(),
                Arc::clone(&embeddings),
            )
        });
        Ok(embeddings)
    }

    /// Generate span tensors following the GLiNER span layout.
    ///
    /// Returns `(span_idx, span_mask)` where:
    /// - `span_idx`: `[num_words * max_width, 2]` flattened — start/end word indices per span
    /// - `span_mask`: `[num_words * max_width]` — which spans are valid
    pub(super) fn make_span_tensors(num_words: usize) -> (Vec<i64>, Vec<bool>) {
        let num_spans = num_words * MAX_SPAN_WIDTH;
        let mut span_idx: Vec<i64> = vec![0; num_spans * 2];
        let mut span_mask: Vec<bool> = vec![false; num_spans];

        for start in 0..num_words {
            let remaining = num_words - start;
            let actual_max = MAX_SPAN_WIDTH.min(remaining);
            for width in 0..actual_max {
                let dim = start * MAX_SPAN_WIDTH + width;
                if dim < num_spans {
                    span_idx[dim * 2] = start as i64;
                    span_idx[dim * 2 + 1] = (start + width) as i64;
                    span_mask[dim] = true;
                }
            }
        }

        (span_idx, span_mask)
    }

    /// Tokenize entity type labels for the bi-encoder's label encoder input.
    ///
    /// Returns `(labels_input_ids, labels_attention_mask)` where each label is
    /// tokenized and padded to the same length.
    fn encode_labels(&self, entity_types: &[&str]) -> Result<(Vec<i64>, Vec<i64>)> {
        let encodings = self
            .label_tokenizer
            .encode_batch(entity_types.to_vec(), true)
            .map_err(|e| Error::Parse(format!("Label tokenizer error: {e}")))?;
        let max_len = encodings
            .iter()
            .map(|encoding| encoding.len())
            .max()
            .unwrap_or(0);
        let pad_id = self
            .label_tokenizer
            .get_padding()
            .map_or(0, |params| i64::from(params.pad_id));
        let mut labels_input_ids = Vec::with_capacity(encodings.len() * max_len);
        let mut labels_attention_mask = Vec::with_capacity(encodings.len() * max_len);
        for encoding in encodings {
            labels_input_ids.extend(encoding.get_ids().iter().copied().map(i64::from));
            labels_attention_mask
                .extend(encoding.get_attention_mask().iter().copied().map(i64::from));
            let extra = max_len - encoding.len();
            labels_input_ids.resize(labels_input_ids.len() + extra, pad_id);
            labels_attention_mask.resize(labels_attention_mask.len() + extra, 0);
        }
        Ok((labels_input_ids, labels_attention_mask))
    }

    pub(super) fn encode_source_words(
        &self,
        words: &[&str],
    ) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>)> {
        let encoding = self
            .tokenizer
            .encode(words, true)
            .map_err(|e| Error::Parse(format!("Text tokenizer error: {e}")))?;
        let mut previous = None;
        let word_mask = encoding
            .get_word_ids()
            .iter()
            .map(|id| {
                let first = if *id != previous {
                    id.map_or(0, |i| i64::from(i) + 1)
                } else {
                    0
                };
                previous = *id;
                first
            })
            .collect();
        Ok((
            encoding.get_ids().iter().copied().map(i64::from).collect(),
            encoding
                .get_attention_mask()
                .iter()
                .copied()
                .map(i64::from)
                .collect(),
            word_mask,
        ))
    }

    /// Encode prompt following the GLiNER format: word-by-word encoding.
    ///
    /// Structure: `[START] <<ENT>> type1 <<ENT>> type2 <<SEP>> word1 word2 ... [END]`
    fn encode_prompt(
        &self,
        text_words: &[&str],
        entity_types: &[&str],
    ) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>)> {
        let mut input_ids: Vec<i64> = Vec::new();
        let mut word_mask: Vec<i64> = Vec::new();

        // Start token.
        input_ids.push(TOKEN_START as i64);
        word_mask.push(0);

        // Entity types: <<ENT>> type1 <<ENT>> type2 ...
        for entity_type in entity_types {
            input_ids.push(TOKEN_ENT as i64);
            word_mask.push(0);

            let encoding = self
                .tokenizer
                .encode(entity_type.to_string(), false)
                .map_err(|e| Error::Parse(format!("Tokenizer error: {}", e)))?;
            for token_id in encoding.get_ids() {
                input_ids.push(*token_id as i64);
                word_mask.push(0);
            }
        }

        // <<SEP>> token.
        input_ids.push(TOKEN_SEP as i64);
        word_mask.push(0);

        // Text words (word_mask starts counting from 1).
        for (word_idx, word) in text_words.iter().enumerate() {
            let encoding = self
                .tokenizer
                .encode(word.to_string(), false)
                .map_err(|e| Error::Parse(format!("Tokenizer error: {}", e)))?;

            let word_id = (word_idx + 1) as i64;
            for (token_idx, token_id) in encoding.get_ids().iter().enumerate() {
                input_ids.push(*token_id as i64);
                // First subword token gets the word ID, rest get 0.
                word_mask.push(if token_idx == 0 { word_id } else { 0 });
            }
        }

        // End token.
        input_ids.push(TOKEN_END as i64);
        word_mask.push(0);

        let seq_len = input_ids.len();
        let attention_mask: Vec<i64> = vec![1; seq_len];

        Ok((input_ids, attention_mask, word_mask))
    }

    /// Decode model output into entities.
    ///
    /// Supports two output shapes:
    /// - `[batch, num_words, max_width, num_entity_types]` (span-level)
    /// - `[3, batch, num_words, num_entity_types]` (BIO token-level)
    fn decode_output(
        &self,
        outputs: &ort::session::SessionOutputs,
        source: &SourceWords<'_>,
        entity_types: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        let output = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| Error::Parse("No output from poly-encoder model".to_string()))?;

        let (shape, logits) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Parse(format!("Failed to extract output tensor: {}", e)))?;
        Self::decode_logits(shape, logits, source, entity_types, threshold)
    }

    fn decode_logits(
        shape: &[i64],
        output_data: &[f32],
        source: &SourceWords<'_>,
        entity_types: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        log::debug!(
            "[GLiNERPoly] Output shape: {:?}, data len: {}",
            shape,
            output_data.len()
        );

        if output_data.is_empty() || shape.contains(&0) {
            return Err(Error::Inference(
                "GLiNERPoly returned empty/degenerate output tensor. \
                 Check ONNX export compatibility."
                    .to_string(),
            ));
        }

        let num_words = source.words.len();
        let mut entities = Vec::with_capacity(32);

        // Span-level output: [batch, num_words, max_width, num_entity_types].
        // `max_width` is an export property: accept `1` (single-word spans)
        // here instead of falling through to the BIO branch, which expects a
        // leading dimension of 3 and would misread span logits as BIO logits.
        if shape.len() == 4 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0 {
            let out_num_words = shape[1] as usize;
            let out_max_width = shape[2] as usize;
            let num_classes = shape[3] as usize;

            if num_classes == 0 {
                return Err(Error::Inference(
                    "GLiNERPoly model produced num_classes=0.".to_string(),
                ));
            }
            if out_max_width == 1 {
                log::warn!(
                    "[GLiNERPoly] Span export has max_width=1: only single-word entities \
                     can be produced. Re-export with max_width>=12 (see docs/BACKENDS.md)."
                );
            }

            for word_idx in 0..out_num_words.min(num_words) {
                for width in 0..out_max_width {
                    let end_word = word_idx + width;
                    if end_word >= num_words {
                        continue;
                    }

                    for class_idx in 0..num_classes.min(entity_types.len()) {
                        let idx = (word_idx * out_max_width * num_classes)
                            + (width * num_classes)
                            + class_idx;

                        if idx < output_data.len() {
                            let logit = output_data[idx];
                            let score = 1.0 / (1.0 + (-logit).exp());

                            if score >= threshold {
                                let Some((span_text, char_start, char_end)) =
                                    source.span(word_idx, end_word)
                                else {
                                    continue;
                                };

                                let entity_type_str =
                                    entity_types.get(class_idx).unwrap_or(&"OTHER");
                                let entity_type =
                                    crate::schema::map_to_canonical(entity_type_str, None);

                                entities.push(Entity::new(
                                    span_text,
                                    entity_type,
                                    char_start,
                                    char_end,
                                    score as f64,
                                ));
                            }
                        }
                    }
                }
            }
        }
        // BIO token-level output: [3, batch, num_words, num_entity_types]
        else if shape.len() == 4 && shape[0] == 3 && shape[1] == 1 {
            let out_num_words = shape[2] as usize;
            let num_classes = shape[3] as usize;
            let word_class_size = out_num_words * num_classes;

            let b_offset = 0_usize;
            let i_offset = word_class_size;

            for class_idx in 0..num_classes.min(entity_types.len()) {
                let mut current_start: Option<(usize, f32)> = None;

                for word_idx in 0..out_num_words.min(num_words) {
                    let b_idx = b_offset + word_idx * num_classes + class_idx;
                    let i_idx = i_offset + word_idx * num_classes + class_idx;

                    let b_logit = output_data.get(b_idx).copied().unwrap_or(-100.0);
                    let i_logit = output_data.get(i_idx).copied().unwrap_or(-100.0);

                    let b_score = 1.0 / (1.0 + (-b_logit).exp());
                    let i_score = 1.0 / (1.0 + (-i_logit).exp());

                    if b_score >= threshold {
                        // Emit any in-progress entity.
                        if let Some((start_word, avg_score)) = current_start.take() {
                            let end_word = word_idx.saturating_sub(1);
                            let label = entity_types.get(class_idx).unwrap_or(&"OTHER");
                            if let Some(e) = Self::build_bio_entity(
                                source, label, start_word, end_word, avg_score,
                            ) {
                                entities.push(e);
                            }
                        }
                        current_start = Some((word_idx, b_score));
                    } else if i_score >= threshold && current_start.is_some() {
                        if let Some((sw, score)) = current_start {
                            current_start = Some((sw, (score + i_score) / 2.0));
                        }
                    } else if let Some((start_word, avg_score)) = current_start.take() {
                        let end_word = word_idx.saturating_sub(1);
                        let label = entity_types.get(class_idx).unwrap_or(&"OTHER");
                        if let Some(e) =
                            Self::build_bio_entity(source, label, start_word, end_word, avg_score)
                        {
                            entities.push(e);
                        }
                    }
                }

                // Handle entity at end of text.
                if let Some((start_word, avg_score)) = current_start.take() {
                    let end_word = out_num_words.min(num_words).saturating_sub(1);
                    let label = entity_types.get(class_idx).unwrap_or(&"OTHER");
                    if let Some(e) =
                        Self::build_bio_entity(source, label, start_word, end_word, avg_score)
                    {
                        entities.push(e);
                    }
                }
            }
        } else {
            // TODO: Verify the actual poly-encoder output shape against the exported model.
            // If the shape doesn't match either known layout, return a descriptive error.
            return Err(Error::Inference(format!(
                "Unsupported GLiNERPoly output shape: {:?}. \
                 Expected [1,words,width,classes] (span) or [3,1,words,classes] (BIO).",
                shape
            )));
        }

        // Sort by position, deduplicate.
        entities.sort_unstable_by(|a, b| {
            a.start()
                .cmp(&b.start())
                .then_with(|| b.end().cmp(&a.end()))
                .then_with(|| b.confidence.total_cmp(&a.confidence))
        });
        entities.dedup_by(|a, b| a.start() == b.start() && a.end() == b.end());

        // Strip trailing/leading punctuation.
        let entities: Vec<Entity> = entities
            .into_iter()
            .filter_map(|mut e| {
                let (cleaned, head, tail) = textprep::spans::clean_span_boundary(&e.text);
                if cleaned.is_empty() {
                    return None;
                }
                let new_start = e.start() + head;
                let new_end = e.end() - tail;
                let cleaned_text = cleaned.to_string();
                e.set_start(new_start);
                e.set_end(new_end);
                e.text = cleaned_text;
                (e.start() < e.end()).then_some(e)
            })
            .collect();

        Ok(entities)
    }

    /// Build a BIO-decoded entity if the span is valid, or return `None`.
    fn build_bio_entity(
        source: &SourceWords<'_>,
        entity_type_str: &str,
        start_word: usize,
        end_word: usize,
        score: f32,
    ) -> Option<Entity> {
        let (raw_span, start, end) = source.span(start_word, end_word)?;
        let (span_text, trimmed_chars) = textprep::spans::clean_span_tail(raw_span);
        if span_text.is_empty() {
            return None;
        }
        let adj_end = end - trimmed_chars;

        let entity_type = crate::schema::map_to_canonical(entity_type_str, None);
        Some(Entity::new(
            span_text,
            entity_type,
            start,
            adj_end,
            score as f64,
        ))
    }
}

// Both output layouts refer to word indices from the same source tokenizer.
struct SourceWords<'a> {
    text: &'a str,
    words: Vec<std::ops::Range<usize>>,
    offsets: crate::SpanConverter,
}

impl<'a> SourceWords<'a> {
    fn new(text: &'a str, source_only: bool) -> Self {
        use std::sync::LazyLock;
        static WHITESPACE_WORDS: LazyLock<regex::Regex> =
            LazyLock::new(|| regex::Regex::new(r"\S+").expect("constant word regex"));
        let words = if source_only {
            crate::backends::inference::span::gliner_word_ranges(text).collect()
        } else {
            WHITESPACE_WORDS
                .find_iter(text)
                .map(|word| word.range())
                .collect()
        };
        Self {
            text,
            words,
            offsets: crate::SpanConverter::new(text),
        }
    }

    fn span(&self, first: usize, last: usize) -> Option<(&'a str, usize, usize)> {
        let range = self.words.get(first..=last)?;
        let start = range.first()?.start;
        let end = range.last()?.end;
        Some((
            &self.text[start..end],
            self.offsets.byte_to_char(start),
            self.offsets.byte_to_char(end),
        ))
    }
}

#[cfg(test)]
mod word_span_tests {
    use super::*;

    #[test]
    fn model_word_ranges_slice_original_text_and_count_scalars() {
        let text = "🐟 New York City in 北京.";
        let words = SourceWords::new(text, true);
        assert_eq!(words.span(1, 3), Some(("New York City", 2, 15)));
        assert_eq!(words.span(5, 5), Some(("北京", 19, 21)));
        assert_eq!(words.span(4, 3), None);
        assert_eq!(words.span(1, usize::MAX), None);
        assert_eq!(SourceWords::new("", false).span(0, 0), None);
    }

    #[test]
    fn both_logit_layouts_preserve_original_whitespace_and_offsets() {
        for gap in [" ", "   ", "\t", "\n", "\u{a0}"] {
            let name = format!("Zoë{gap}Smith");
            let text = format!("🛶 {name}, left");
            for source_only in [true, false] {
                let words = SourceWords::new(&text, source_only);
                let len = words.words.len();
                let mut bio = vec![-10.0; 3 * len];
                bio[1] = 10.0; // begin on Zoë
                bio[len + 2] = 10.0; // continue through Smith
                let mut spans = vec![-10.0; 2 * len];
                spans[3] = 10.0; // start at word 1, width 2
                for (shape, logits) in
                    [([3, 1, len as i64, 1], bio), ([1, len as i64, 2, 1], spans)]
                {
                    let entities =
                        GLiNERPoly::decode_logits(&shape, &logits, &words, &["person"], 0.5)
                            .unwrap();
                    assert_eq!(entities.len(), 1);
                    assert_eq!(entities[0].text, name);
                    assert_eq!(
                        (entities[0].start(), entities[0].end()),
                        (2, 2 + name.chars().count())
                    );
                }
            }
        }
    }
}
