//! GLiNER Bi Candle model: loading, label encoding and span scoring.

use super::bert::{Bert, BertConfig};
use super::modernbert::{ModernBert, ModernBertConfig};
use super::*;
use crate::backends::gliner_candle::layers::{Lin, Mlp, Weights};
use crate::backends::gliner_candle::prompt::{candidates, greedy_flat, span_grid, split_words};

/// Prefix of the text encoder tensors inside a GLiNER Bi checkpoint.
const TEXT_PREFIX: &str = "token_rep_layer.bert_layer.model";
/// Prefix of the label encoder tensors inside a GLiNER Bi checkpoint.
const LABEL_PREFIX: &str = "token_rep_layer.labels_encoder.model";

/// Settings read from `gliner_config.json`.
#[derive(Debug, Clone)]
pub(super) struct BiConfig {
    pub hidden_size: usize,
    pub max_width: usize,
    pub max_len: usize,
    pub labels_encoder: Option<String>,
    pub encoder_config: Option<serde_json::Value>,
    pub labels_encoder_config: Option<serde_json::Value>,
}

impl BiConfig {
    pub(super) fn parse(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Parse(format!("config JSON: {e}")))?;
        if !v.is_object() {
            return Err(Error::Parse("config JSON: expected an object".into()));
        }
        let str_of = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
        let usize_of = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        if let Some(mode) = str_of("span_mode") {
            if mode != "markerV0" {
                return Err(Error::Retrieval(format!(
                    "GLiNER Bi Candle implements span_mode markerV0; this checkpoint uses {mode}"
                )));
            }
        }
        if v.get("labels_encoder").is_none_or(|x| x.is_null()) {
            return Err(Error::Retrieval(
                "GLiNER Bi Candle needs a bi-encoder checkpoint (labels_encoder is not set); \
                 use GLiNERCandle for uni-encoder checkpoints"
                    .into(),
            ));
        }
        if v.get("num_post_fusion_layers")
            .and_then(|x| x.as_u64())
            .is_some_and(|n| n > 0)
            && v.get("post_fusion_schema")
                .and_then(|x| x.as_str())
                .is_some_and(|s| !s.is_empty())
        {
            return Err(Error::Retrieval(
                "GLiNER Bi Candle does not implement post-fusion layers".into(),
            ));
        }
        if v.get("fuse_layers").and_then(|x| x.as_bool()) == Some(true) {
            return Err(Error::Retrieval(
                "GLiNER Bi Candle does not implement fused encoder layers".into(),
            ));
        }
        if let Some(pool) = str_of("subtoken_pooling") {
            if pool != "first" {
                return Err(Error::Retrieval(format!(
                    "GLiNER Bi Candle implements first-subtoken pooling; this checkpoint uses {pool}"
                )));
            }
        }
        Ok(Self {
            hidden_size: usize_of("hidden_size").unwrap_or(512),
            max_width: usize_of("max_width").unwrap_or(12).max(1),
            max_len: usize_of("max_len").unwrap_or(384).max(1),
            labels_encoder: str_of("labels_encoder"),
            encoder_config: v.get("encoder_config").filter(|x| x.is_object()).cloned(),
            labels_encoder_config: v
                .get("labels_encoder_config")
                .filter(|x| x.is_object())
                .cloned(),
        })
    }
}

/// Label embeddings computed once by [`GLiNERBiCandle::encode_labels`] and reused for
/// any number of passages.
///
/// Each row is the label encoder's mean-pooled output after GLiNER's label projection
/// (`prompt_rep_layer`), the vector each span is scored against.
#[derive(Clone)]
pub struct LabelEmbeddings {
    labels: Vec<String>,
    /// `[labels, hidden]` F32.
    pub(super) matrix: Tensor,
}

impl std::fmt::Debug for LabelEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabelEmbeddings")
            .field("labels", &self.labels)
            .field("dims", &self.matrix.dims())
            .finish()
    }
}

impl LabelEmbeddings {
    /// The labels, in the order their scores are computed.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Number of labels.
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// Whether there are no labels.
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// Width of each embedding.
    pub fn dim(&self) -> usize {
        self.matrix.dims().get(1).copied().unwrap_or(0)
    }

    /// The embeddings as row-major `[len, dim]` F32 values.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        Ok(self.matrix.flatten_all()?.to_vec1::<f32>()?)
    }
}

/// GLiNER bi-encoder span model (`gliner` 0.2.x `BiEncoderSpanModel`, `span_mode:
/// markerV0`) on Candle.
///
/// Passage words go through a ModernBERT text encoder; each label goes separately
/// through a BERT label encoder and is mean-pooled. Spans are built from projected
/// start and end states of each word's first subtoken, and a span-label score is the
/// sigmoid of the dot product with the projected label embedding.
pub struct GLiNERBiCandle {
    text_encoder: ModernBert,
    pub(super) label_encoder: Bert,
    projection: Option<Lin>,
    labels_projection: Option<Lin>,
    span_start: Mlp,
    span_end: Mlp,
    span_out: Mlp,
    prompt_rep: Mlp,
    text_tokenizer: Tokenizer,
    label_tokenizer: Tokenizer,
    max_width: usize,
    max_len: usize,
    model_name: String,
    hidden_size: usize,
    /// The most recent label set used by [`Self::extract`].
    label_cache: std::sync::Mutex<Option<LabelEmbeddings>>,
    pub(super) device: Device,
}

impl std::fmt::Debug for GLiNERBiCandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GLiNERBiCandle")
            .field("model_name", &self.model_name)
            .field("hidden_size", &self.hidden_size)
            .field("device", &format!("{:?}", self.device))
            .finish_non_exhaustive()
    }
}

/// Pinned revisions of the default checkpoint and its label tokenizer.
#[cfg(not(target_arch = "wasm32"))]
const PINNED: &[(&str, &str)] = &[
    (
        "knowledgator/gliner-bi-edge-v2.0",
        "3a401e4902d93df04971c795fb1f42f37801aced",
    ),
    (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
];

#[cfg(not(target_arch = "wasm32"))]
fn pinned_revision(model: &str) -> Option<&'static str> {
    PINNED.iter().find(|(m, _)| *m == model).map(|(_, r)| *r)
}

impl GLiNERBiCandle {
    #[cfg(not(target_arch = "wasm32"))]
    const CONFIG_FILES: &[&str] = &["gliner_config.json"];
    #[cfg(not(target_arch = "wasm32"))]
    const TOKENIZER_FILES: &[&str] = &["tokenizer.json"];
    #[cfg(not(target_arch = "wasm32"))]
    const NATIVE_WEIGHTS: &[&str] = &["model.safetensors", "gliner_model.safetensors"];

    /// Whether the checkpoint and its label tokenizer are in the local Hub cache, at the
    /// pinned revisions for the default checkpoint and at `main` otherwise.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn cached_assets_available(model: &str) -> bool {
        use crate::backends::hf_loader::{cached_main_file, hub_cache_dir, model_cache_dir};
        let cache = hub_cache_dir();
        let cached = |repo: &str, name: &str| -> Option<std::path::PathBuf> {
            let dir = model_cache_dir(&cache, repo);
            match pinned_revision(repo) {
                Some(rev) => {
                    let file = dir.join("snapshots").join(rev).join(name);
                    file.is_file().then_some(file)
                }
                None => cached_main_file(&dir, name),
            }
        };
        let any = |repo: &str, names: &[&str]| names.iter().any(|n| cached(repo, n).is_some());
        let labels_repo = cached(model, "gliner_config.json")
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| BiConfig::parse(&b).ok())
            .and_then(|c| c.labels_encoder);
        let Some(labels_repo) = labels_repo else {
            return false;
        };
        any(model, Self::TOKENIZER_FILES)
            && any(&labels_repo, Self::TOKENIZER_FILES)
            && (any(model, Self::NATIVE_WEIGHTS)
                || any(model, crate::backends::hf_loader::PYTORCH_WEIGHTS))
    }

    /// Load a GLiNER Bi checkpoint from the Hugging Face Hub (or its local cache).
    ///
    /// Reads `gliner_config.json`, `tokenizer.json` and `model.safetensors` (memory-mapped)
    /// or `pytorch_model.bin` (Candle's pickle reader, no Python) from `model_id`, and
    /// `tokenizer.json` from the label encoder repository named by `labels_encoder` in
    /// the configuration. The default checkpoint and its label tokenizer are fetched at
    /// the revisions listed in `docs/BACKENDS.md`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(model_id: &str) -> Result<Self> {
        use crate::backends::hf_loader::{
            download_model_file_at_revision, hub_model, model_source,
        };
        let device = best_device()?;
        let api = model_source()?;
        let repo = hub_model(&api, model_id);
        let rev = pinned_revision(model_id);
        let fetch = |names: &[&str], what: &str| {
            download_model_file_at_revision(&repo, rev, names)
                .map_err(|e| Error::Retrieval(format!("{model_id}: {what}: {e}")))
        };
        let config = std::fs::read(fetch(Self::CONFIG_FILES, "gliner_config.json")?)
            .map_err(|e| Error::Retrieval(format!("config: {e}")))?;
        let cfg = BiConfig::parse(&config)?;
        let labels_repo_id = cfg.labels_encoder.clone().ok_or_else(|| {
            Error::Retrieval(format!("{model_id}: config names no labels_encoder"))
        })?;
        let text_tokenizer = std::fs::read(fetch(Self::TOKENIZER_FILES, "tokenizer.json")?)
            .map_err(|e| Error::Retrieval(format!("tokenizer: {e}")))?;
        let labels_repo = hub_model(&api, &labels_repo_id);
        let label_tokenizer_path = download_model_file_at_revision(
            &labels_repo,
            pinned_revision(&labels_repo_id),
            Self::TOKENIZER_FILES,
        )
        .map_err(|e| Error::Retrieval(format!("{labels_repo_id}: tokenizer.json: {e}")))?;
        let label_tokenizer = std::fs::read(label_tokenizer_path)
            .map_err(|e| Error::Retrieval(format!("label tokenizer: {e}")))?;
        let weights = match download_model_file_at_revision(&repo, rev, Self::NATIVE_WEIGHTS) {
            Ok(path) => Weights::from_safetensors_file(&path, &device)?,
            Err(first) => {
                let pytorch = fetch(crate::backends::hf_loader::PYTORCH_WEIGHTS, "weights")
                    .map_err(|second| {
                        Error::Retrieval(format!(
                            "{model_id}: no safetensors weights ({first}); {second}"
                        ))
                    })?;
                let converted = crate::backends::hf_loader::converted_pytorch_weights(&pytorch);
                if converted.is_file() {
                    Weights::from_safetensors_file(&converted, &device)?
                } else {
                    Weights::from_pytorch_file(&pytorch, &device)?
                }
            }
        };
        Self::from_weights(
            model_id,
            cfg,
            None,
            None,
            &text_tokenizer,
            &label_tokenizer,
            weights,
            device,
        )
    }

    /// Load a pretrained model using the native Hugging Face cache.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(model_name: &str) -> Result<Self> {
        Self::from_pretrained(model_name)
    }

    /// Load a GLiNER Bi model from assets already held in memory, on any target.
    ///
    /// - `config`: the checkpoint's `gliner_config.json`, with nested `encoder_config`
    ///   (ModernBERT) and `labels_encoder_config` (BERT), as the published v2 checkpoints
    ///   carry;
    /// - `text_tokenizer`: the checkpoint's `tokenizer.json`;
    /// - `label_tokenizer`: the label encoder's `tokenizer.json` (for Edge,
    ///   `sentence-transformers/all-MiniLM-L6-v2`);
    /// - `weights`: one complete safetensors file (F32, F16 or BF16).
    ///
    /// Each tensor is copied out of `weights` once and the buffer is dropped before the
    /// model is assembled. Reduced-precision weights stay in their stored type and are cast
    /// to F32 as each layer runs.
    pub fn from_assets(
        model_name: &str,
        config: &[u8],
        text_tokenizer: &[u8],
        label_tokenizer: &[u8],
        weights: Vec<u8>,
    ) -> Result<Self> {
        Self::from_assets_with_encoder_configs(
            model_name,
            config,
            None,
            None,
            text_tokenizer,
            label_tokenizer,
            weights,
        )
    }

    /// [`Self::from_assets`] with explicit Hugging Face `config.json` files for the text
    /// encoder and the label encoder. Their fields override the nested configurations.
    pub fn from_assets_with_encoder_configs(
        model_name: &str,
        config: &[u8],
        text_config: Option<&[u8]>,
        label_config: Option<&[u8]>,
        text_tokenizer: &[u8],
        label_tokenizer: &[u8],
        weights: Vec<u8>,
    ) -> Result<Self> {
        for (bytes, what) in [
            (config, "config"),
            (text_tokenizer, "text tokenizer"),
            (label_tokenizer, "label tokenizer"),
            (weights.as_slice(), "safetensors weights"),
        ] {
            if bytes.is_empty() {
                return Err(Error::Retrieval(format!("GLiNER Bi {what} asset is empty")));
            }
        }
        let json = |b: Option<&[u8]>, what: &str| -> Result<Option<serde_json::Value>> {
            b.map(|b| {
                serde_json::from_slice(b).map_err(|e| Error::Parse(format!("{what} JSON: {e}")))
            })
            .transpose()
        };
        let text_config = json(text_config, "text encoder config")?;
        let label_config = json(label_config, "label encoder config")?;
        let cfg = BiConfig::parse(config)?;
        let device = best_device()?;
        let weights_map = Weights::from_safetensors_bytes(&weights, &device)?;
        drop(weights);
        Self::from_weights(
            model_name,
            cfg,
            text_config,
            label_config,
            text_tokenizer,
            label_tokenizer,
            weights_map,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights(
        model_name: &str,
        cfg: BiConfig,
        text_config: Option<serde_json::Value>,
        label_config: Option<serde_json::Value>,
        text_tokenizer: &[u8],
        label_tokenizer: &[u8],
        weights: Weights,
        device: Device,
    ) -> Result<Self> {
        let tok = |bytes: &[u8], what: &str| -> Result<Tokenizer> {
            let mut t = Tokenizer::from_bytes(bytes)
                .map_err(|e| Error::Retrieval(format!("{what}: {e}")))?;
            t.with_truncation(None)
                .map_err(|e| Error::Retrieval(format!("{what}: {e}")))?;
            t.with_padding(None);
            Ok(t)
        };
        // Words are mapped to tokens explicitly; truncation or padding would break that map.
        let text_tokenizer = tok(text_tokenizer, "text tokenizer")?;
        let mut label_tokenizer = tok(label_tokenizer, "label tokenizer")?;

        let root = weights.root();
        let text_vb = root.pp(TEXT_PREFIX);
        if !text_vb.contains("embeddings.tok_embeddings.weight") {
            let sample: Vec<&str> = weights.names().take(5).collect();
            return Err(Error::Retrieval(format!(
                "no ModernBERT text encoder under {TEXT_PREFIX} (found e.g. {sample:?}); \
                 GLiNER Bi Candle supports the ModernBERT (Ettin) GLiNER Bi v2 checkpoints"
            )));
        }
        let label_vb = root.pp(LABEL_PREFIX);
        if !label_vb.contains("embeddings.word_embeddings.weight") {
            return Err(Error::Retrieval(format!(
                "no BERT label encoder under {LABEL_PREFIX}"
            )));
        }

        let mut text_cfg = ModernBertConfig::from_weights(&text_vb)?;
        let mut text_heads = false;
        for extra in [cfg.encoder_config.as_ref(), text_config.as_ref()]
            .into_iter()
            .flatten()
        {
            text_heads |= extra.get("num_attention_heads").is_some();
            text_cfg.apply_json(extra)?;
        }
        let mut label_cfg = BertConfig::from_weights(&label_vb)?;
        let mut label_heads = false;
        for extra in [cfg.labels_encoder_config.as_ref(), label_config.as_ref()]
            .into_iter()
            .flatten()
        {
            label_heads |= extra.get("num_attention_heads").is_some();
            label_cfg.apply_json(extra)?;
        }
        if !text_heads || !label_heads {
            return Err(Error::Retrieval(
                "the GLiNER config has no encoder_config / labels_encoder_config with \
                 num_attention_heads; pass the encoders' config.json files explicitly"
                    .into(),
            ));
        }
        // Label tokens beyond the absolute position table are cut, like the Python
        // tokenizer's `truncation=True`.
        label_tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: label_cfg.max_position_embeddings,
                ..Default::default()
            }))
            .map_err(|e| Error::Retrieval(format!("label tokenizer: {e}")))?;

        let text_encoder = ModernBert::load(&text_vb, text_cfg)?;
        let label_encoder = Bert::load(&label_vb, label_cfg)?;

        let hidden = cfg.hidden_size;
        let projection = Self::optional_projection(
            &root,
            "token_rep_layer.projection",
            text_encoder.hidden_size(),
            hidden,
        )?;
        let labels_projection = Self::optional_projection(
            &root,
            "token_rep_layer.labels_projection",
            label_encoder.hidden_size(),
            hidden,
        )?;
        let span = root.pp("span_rep_layer.span_rep_layer");
        let model = Self {
            text_encoder,
            label_encoder,
            projection,
            labels_projection,
            span_start: Mlp::load(&span.pp("project_start"), hidden, hidden)?,
            span_end: Mlp::load(&span.pp("project_end"), hidden, hidden)?,
            span_out: Mlp::load(&span.pp("out_project"), hidden * 2, hidden)?,
            prompt_rep: Mlp::load(&root.pp("prompt_rep_layer"), hidden, hidden)?,
            text_tokenizer,
            label_tokenizer,
            max_width: cfg.max_width,
            max_len: cfg.max_len,
            model_name: model_name.to_string(),
            hidden_size: hidden,
            label_cache: std::sync::Mutex::new(None),
            device,
        };
        log::info!(
            "[GLiNER-Bi-Candle] Loaded {} (text {}, labels {}, hidden {}) on {:?}",
            model.model_name,
            model.text_encoder.hidden_size(),
            model.label_encoder.hidden_size(),
            hidden,
            model.device
        );
        Ok(model)
    }

    fn optional_projection(
        root: &crate::backends::gliner_candle::layers::WeightsView<'_>,
        name: &str,
        from: usize,
        to: usize,
    ) -> Result<Option<Lin>> {
        if root.contains(&format!("{name}.weight")) {
            Ok(Some(Lin::load(&root.pp(name), from, to)?))
        } else if from != to {
            Err(Error::Retrieval(format!(
                "encoder width {from} differs from GLiNER hidden_size {to} and the checkpoint \
                 has no {name}"
            )))
        } else {
            Ok(None)
        }
    }

    /// Encode `labels` once for use with [`Self::extract_with_label_embeddings`].
    ///
    /// Each label is tokenized on its own, encoded, mean-pooled over its tokens
    /// (including `[CLS]` and `[SEP]`, as GLiNER's attention-mask pooling does) and
    /// projected.
    pub fn encode_labels(&self, labels: &[&str]) -> Result<LabelEmbeddings> {
        if labels.is_empty() {
            return Ok(LabelEmbeddings {
                labels: vec![],
                matrix: Tensor::zeros((0, self.hidden_size), DType::F32, &self.device)?,
            });
        }
        let encodings = labels
            .iter()
            .map(|label| self.label_tokenizer.encode(*label, true))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| Error::Parse(format!("label tokenization: {e}")))?;
        let ids: Vec<&[u32]> = encodings.iter().map(|e| e.get_ids()).collect();
        // All labels go through the encoder as one padded batch.
        let mut pooled = self.label_encoder.mean_pooled(&ids, &self.device)?; // [C, label hidden]
        if let Some(p) = &self.labels_projection {
            pooled = p.forward(&pooled)?;
        }
        let matrix = self.prompt_rep.forward(&pooled)?;
        Ok(LabelEmbeddings {
            labels: labels.iter().map(|s| s.to_string()).collect(),
            matrix,
        })
    }

    /// Extract entities with custom labels (zero-shot).
    ///
    /// The most recent label list is kept encoded, so calling this repeatedly with the
    /// same labels encodes them once. Spans with probability above `threshold` are kept
    /// greedily without overlap, as in GLiNER's flat decoding. Entity offsets are
    /// character (Unicode scalar) offsets. Text longer than the checkpoint's `max_len`
    /// words is processed in consecutive windows of that many words; a mention crossing
    /// a window boundary is not found.
    pub fn extract(&self, text: &str, labels: &[&str], threshold: f32) -> Result<Vec<Entity>> {
        if labels.is_empty() {
            return Ok(vec![]);
        }
        let cached = {
            let guard = self.label_cache.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .filter(|c| {
                    c.labels
                        .iter()
                        .map(String::as_str)
                        .eq(labels.iter().copied())
                })
                .cloned()
        };
        let embeddings = match cached {
            Some(e) => e,
            None => {
                let e = self.encode_labels(labels)?;
                *self.label_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(e.clone());
                e
            }
        };
        self.extract_with_label_embeddings(text, &embeddings, threshold)
    }

    /// Extract entities for labels encoded earlier with [`Self::encode_labels`].
    pub fn extract_with_label_embeddings(
        &self,
        text: &str,
        labels: &LabelEmbeddings,
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        if labels.is_empty() {
            return Ok(vec![]);
        }
        if labels.dim() != self.hidden_size {
            return Err(Error::InvalidInput(format!(
                "label embeddings have width {}, the model uses {}",
                labels.dim(),
                self.hidden_size
            )));
        }
        let words = split_words(text);
        if words.is_empty() {
            return Ok(vec![]);
        }
        let converter = crate::offset::SpanConverter::new(text);
        let mut entities = Vec::new();
        for window in words.chunks(self.max_len) {
            let window_words: Vec<&str> = window.iter().map(|r| &text[r.clone()]).collect();
            let probs = self.span_probabilities(&labels.matrix, &window_words)?;
            let spans = greedy_flat(candidates(
                &probs,
                window_words.len(),
                self.max_width,
                labels.len(),
                threshold,
            ));
            for s in spans {
                let start = window[s.start_word].start;
                let end = window[s.end_word].end;
                entities.push(Entity::new(
                    &text[start..end],
                    map_label(&labels.labels[s.class_idx]),
                    converter.byte_to_char(start),
                    converter.byte_to_char_ceil(end),
                    f64::from(s.score),
                ));
            }
        }
        Ok(entities)
    }

    /// Token ids of `words` and the token index of each word's first subtoken.
    pub(super) fn tokenize_words(&self, words: &[&str]) -> Result<(Vec<u32>, Vec<Option<u32>>)> {
        let enc = self
            .text_tokenizer
            .encode(words.to_vec(), true)
            .map_err(|e| Error::Parse(format!("GLiNER Bi tokenization: {e}")))?;
        let ids = enc.get_ids().to_vec();
        let mut positions = vec![None; words.len()];
        let mut prev = None;
        for (i, w) in enc.get_word_ids().iter().enumerate() {
            if let Some(w) = *w {
                let w = w as usize;
                if prev != Some(w) {
                    if let Some(slot) = positions.get_mut(w) {
                        if slot.is_none() {
                            *slot = Some(i as u32);
                        }
                    }
                }
            }
            prev = w.map(|w| w as usize);
        }
        Ok((ids, positions))
    }

    /// Span probabilities laid out `[num_words, max_width, num_labels]`.
    pub(crate) fn span_probabilities(&self, labels: &Tensor, words: &[&str]) -> Result<Vec<f32>> {
        let dev = &self.device;
        let (ids, positions) = self.tokenize_words(words)?;
        let mut h = self.text_encoder.forward(&ids, dev)?; // [n, enc_hidden]
        if let Some(p) = &self.projection {
            h = p.forward(&h)?;
        }
        let n = ids.len();
        // Words without a token read an appended zero row, as GLiNER's zero-initialised
        // word embeddings do.
        let zero_row = Tensor::zeros((1, self.hidden_size), DType::F32, dev)?;
        let h = Tensor::cat(&[&h, &zero_row], 0)?;
        let word_idx: Vec<u32> = positions.iter().map(|p| p.unwrap_or(n as u32)).collect();
        // gliner 0.2.30's BiEncoderSpanModel does not run the checkpoint's LSTM.
        let word_emb = h.index_select(&Tensor::new(word_idx.as_slice(), dev)?, 0)?;

        let start = self.span_start.forward(&word_emb)?;
        let end = self.span_end.forward(&word_emb)?;
        let (si, ei) = span_grid(words.len(), self.max_width);
        let start = start.index_select(&Tensor::new(si.as_slice(), dev)?, 0)?;
        let end = end.index_select(&Tensor::new(ei.as_slice(), dev)?, 0)?;
        let spans = self
            .span_out
            .forward(&Tensor::cat(&[start, end], D::Minus1)?.relu()?)?; // [L*K, hidden]
        let logits = spans.matmul(&labels.t()?)?;
        Ok(candle_nn::ops::sigmoid(&logits)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    /// Get device as a string.
    pub fn device(&self) -> String {
        match &self.device {
            Device::Cpu => "cpu".to_string(),
            Device::Metal(_) => "metal".to_string(),
            Device::Cuda(_) => "cuda".to_string(),
        }
    }

    /// Get model name.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
}

pub(super) fn map_label(label: &str) -> EntityType {
    crate::backends::gliner_candle::GLiNERCandle::map_label(label)
}
