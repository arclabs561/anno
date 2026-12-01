//! GLiNER Candle model: loading and inference.

use super::deberta::{Deberta, DebertaConfig};
use super::layers::{BiLstm, Lin, Mlp, Weights};
use super::prompt::{build_prompt, candidates, greedy_flat, span_grid, split_words};
use super::*;

/// Prefix of the encoder tensors inside a GLiNER checkpoint.
const ENCODER_PREFIX: &str = "token_rep_layer.bert_layer.model";

/// Settings read from `gliner_config.json`.
#[derive(Debug, Clone)]
struct GlinerConfig {
    hidden_size: usize,
    max_width: usize,
    max_len: usize,
    ent_token: String,
    sep_token: String,
    model_name: Option<String>,
    encoder_config: Option<serde_json::Value>,
}

impl GlinerConfig {
    fn parse(bytes: &[u8]) -> Result<Self> {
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
                    "GLiNER Candle implements span_mode markerV0; this checkpoint uses {mode}"
                )));
            }
        }
        if v.get("labels_encoder").is_some_and(|x| !x.is_null()) {
            return Err(Error::Retrieval(
                "GLiNER Candle implements the uni-encoder model; this checkpoint has a separate \
                 labels encoder (bi-encoder; use GLiNERBiCandle)"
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
                "GLiNER Candle does not implement post-fusion layers".into(),
            ));
        }
        if let Some(pool) = str_of("subtoken_pooling") {
            if pool != "first" {
                return Err(Error::Retrieval(format!(
                    "GLiNER Candle implements first-subtoken pooling; this checkpoint uses {pool}"
                )));
            }
        }
        Ok(Self {
            hidden_size: usize_of("hidden_size").unwrap_or(512),
            max_width: usize_of("max_width").unwrap_or(12).max(1),
            max_len: usize_of("max_len").unwrap_or(384).max(1),
            ent_token: str_of("ent_token").unwrap_or_else(|| "<<ENT>>".into()),
            sep_token: str_of("sep_token").unwrap_or_else(|| "<<SEP>>".into()),
            model_name: str_of("model_name"),
            encoder_config: v.get("encoder_config").filter(|x| x.is_object()).cloned(),
        })
    }
}

/// GLiNER uni-encoder span model (`gliner` 0.2.x, `span_mode: markerV0`) on Candle.
///
/// The labels and the words share one prompt through a DeBERTa encoder. Each label is
/// represented by its `<<ENT>>` marker state and each word by its first subtoken; the word
/// states pass through a BiLSTM, spans are built from projected start and end states, and a
/// span-label score is the sigmoid of their dot product.
pub struct GLiNERCandle {
    encoder: Deberta,
    projection: Option<Lin>,
    rnn: Option<BiLstm>,
    span_start: Mlp,
    span_end: Mlp,
    span_out: Mlp,
    prompt_rep: Mlp,
    tokenizer: Tokenizer,
    ent_token: String,
    sep_token: String,
    ent_id: u32,
    max_width: usize,
    max_len: usize,
    model_name: String,
    hidden_size: usize,
    pub(super) device: Device,
}

impl std::fmt::Debug for GLiNERCandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GLiNERCandle")
            .field("model_name", &self.model_name)
            .field("hidden_size", &self.hidden_size)
            .field("device", &format!("{:?}", self.device))
            .finish_non_exhaustive()
    }
}

impl GLiNERCandle {
    #[cfg(not(target_arch = "wasm32"))]
    const CONFIG_FILES: &[&str] = &["gliner_config.json", "config.json"];
    #[cfg(not(target_arch = "wasm32"))]
    const TOKENIZER_FILES: &[&str] = &["tokenizer.json"];
    #[cfg(not(target_arch = "wasm32"))]
    const NATIVE_WEIGHTS: &[&str] = &["model.safetensors", "gliner_model.safetensors"];

    /// Repository that supplies `tokenizer.json` when the checkpoint repository has none.
    ///
    /// The original `urchade/*` GLiNER repositories ship only `pytorch_model.bin` and
    /// `gliner_config.json`; the `onnx-community` export of the same checkpoint carries the
    /// DeBERTa tokenizer with the `<<ENT>>` and `<<SEP>>` tokens added.
    #[cfg(not(target_arch = "wasm32"))]
    fn tokenizer_companion(model: &str) -> Option<String> {
        let (owner, name) = model.split_once('/')?;
        (owner != "onnx-community" && !name.contains('/')).then(|| format!("onnx-community/{name}"))
    }

    /// Whether the required assets already exist in the local Hub cache.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn cached_assets_available(model: &str) -> bool {
        use crate::backends::hf_loader::{cached_main_file, hub_cache_dir, model_cache_dir};
        let cache = hub_cache_dir();
        let repo = model_cache_dir(&cache, model);
        let any =
            |dir: &Path, names: &[&str]| names.iter().any(|n| cached_main_file(dir, n).is_some());
        let tokenizer = any(&repo, Self::TOKENIZER_FILES)
            || Self::tokenizer_companion(model)
                .is_some_and(|c| any(&model_cache_dir(&cache, &c), Self::TOKENIZER_FILES));
        any(&repo, Self::CONFIG_FILES)
            && tokenizer
            && (any(&repo, Self::NATIVE_WEIGHTS)
                || any(&repo, crate::backends::hf_loader::PYTORCH_WEIGHTS))
    }

    /// Check prerequisites for this Hub constructor without reading weights.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn hub_assets_available(model: &str) -> bool {
        if !crate::backends::hf_loader::no_downloads() {
            return true;
        }
        Self::cached_assets_available(model)
    }

    /// Load GLiNER from the Hugging Face Hub (or its local cache).
    ///
    /// Reads `HF_TOKEN` from the process environment if set. Weights are read from
    /// `model.safetensors` (memory-mapped) or, for repositories that only ship
    /// `pytorch_model.bin`, from that file with Candle's pickle reader (no Python needed).
    /// When the repository has no `tokenizer.json`, the one from `onnx-community/<name>`
    /// is used.
    ///
    /// # Arguments
    /// * `model_id` - HuggingFace model ID (e.g., "urchade/gliner_small-v2.1")
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_pretrained(model_id: &str) -> Result<Self> {
        use crate::backends::hf_loader::{download_model_file, hub_model, model_source};
        let device = best_device()?;
        let api = model_source()?;
        let repo = hub_model(&api, model_id);

        let config_path = download_model_file(&repo, Self::CONFIG_FILES).map_err(|e| {
            Error::Retrieval(format!(
                "{model_id}: config (tried gliner_config.json and config.json): {e}"
            ))
        })?;
        let tokenizer_path = match download_model_file(&repo, Self::TOKENIZER_FILES) {
            Ok(path) => path,
            Err(first) => {
                let Some(companion) = Self::tokenizer_companion(model_id) else {
                    return Err(Error::Retrieval(format!(
                        "{model_id}: tokenizer.json: {first}"
                    )));
                };
                let companion_repo = hub_model(&api, &companion);
                download_model_file(&companion_repo, Self::TOKENIZER_FILES).map_err(|second| {
                    Error::Retrieval(format!(
                        "{model_id}: tokenizer.json not found ({first}); \
                         fallback {companion}: {second}"
                    ))
                })?
            }
        };
        let weights = match download_model_file(&repo, Self::NATIVE_WEIGHTS) {
            Ok(path) => Weights::from_safetensors_file(&path, &device)?,
            Err(first) => {
                let pytorch =
                    download_model_file(&repo, crate::backends::hf_loader::PYTORCH_WEIGHTS)
                        .map_err(|second| {
                            Error::Retrieval(format!(
                        "{model_id}: no safetensors weights ({first}) and no pytorch_model.bin \
                         ({second})"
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

        let config =
            std::fs::read(&config_path).map_err(|e| Error::Retrieval(format!("config: {e}")))?;
        let tokenizer = std::fs::read(&tokenizer_path)
            .map_err(|e| Error::Retrieval(format!("tokenizer: {e}")))?;
        Self::from_weights(model_id, &config, None, &tokenizer, weights, device)
    }

    /// Load GLiNER from model assets already held in memory, on any target.
    ///
    /// `config` is `gliner_config.json`, `tokenizer` is a `tokenizer.json` with the `<<ENT>>`
    /// and `<<SEP>>` tokens, and `weights` is one complete safetensors file (F32, F16 or BF16).
    /// The encoder configuration is taken from a nested `encoder_config` when present and is
    /// otherwise derived from the DeBERTa-v3 defaults and the tensor shapes; use
    /// [`Self::from_assets_with_encoder_config`] to supply it explicitly.
    ///
    /// Each tensor is copied out of `weights` once and the buffer is dropped before the
    /// model is assembled. Reduced-precision weights stay in their stored type and are cast
    /// to F32 as each layer runs.
    pub fn from_assets(
        model_name: &str,
        config: &[u8],
        tokenizer: &[u8],
        weights: Vec<u8>,
    ) -> Result<Self> {
        Self::from_assets_with_encoder_config(model_name, config, None, tokenizer, weights)
    }

    /// [`Self::from_assets`] with an explicit Hugging Face encoder `config.json`
    /// (for example `microsoft/deberta-v3-small`). Its fields override the defaults.
    pub fn from_assets_with_encoder_config(
        model_name: &str,
        config: &[u8],
        encoder_config: Option<&[u8]>,
        tokenizer: &[u8],
        weights: Vec<u8>,
    ) -> Result<Self> {
        if config.is_empty() {
            return Err(Error::Retrieval("GLiNER config asset is empty".into()));
        }
        if tokenizer.is_empty() {
            return Err(Error::Retrieval("GLiNER tokenizer asset is empty".into()));
        }
        if weights.is_empty() {
            return Err(Error::Retrieval(
                "GLiNER safetensors weights asset is empty".into(),
            ));
        }
        let encoder_config = match encoder_config {
            Some(bytes) => Some(
                serde_json::from_slice::<serde_json::Value>(bytes)
                    .map_err(|e| Error::Parse(format!("encoder config JSON: {e}")))?,
            ),
            None => None,
        };
        let device = best_device()?;
        let weights_map = Weights::from_safetensors_bytes(&weights, &device)?;
        drop(weights);
        Self::from_weights(
            model_name,
            config,
            encoder_config,
            tokenizer,
            weights_map,
            device,
        )
    }

    fn from_weights(
        model_name: &str,
        config: &[u8],
        encoder_config: Option<serde_json::Value>,
        tokenizer: &[u8],
        weights: Weights,
        device: Device,
    ) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(tokenizer)
            .map_err(|e| Error::Retrieval(format!("tokenizer: {e}")))?;
        let cfg = GlinerConfig::parse(config)?;
        // Words are mapped to tokens explicitly; truncation or padding would break that map.
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::Retrieval(format!("tokenizer: {e}")))?;
        tokenizer.with_padding(None);
        let ent_id = tokenizer.token_to_id(&cfg.ent_token).ok_or_else(|| {
            Error::Retrieval(format!(
                "tokenizer has no {} token; use the tokenizer exported with the GLiNER checkpoint",
                cfg.ent_token
            ))
        })?;
        if tokenizer.token_to_id(&cfg.sep_token).is_none() {
            return Err(Error::Retrieval(format!(
                "tokenizer has no {} token",
                cfg.sep_token
            )));
        }

        let root = weights.root();
        let enc_vb = root.pp(ENCODER_PREFIX);
        if !enc_vb.contains("encoder.layer.0.attention.self.query_proj.weight") {
            let sample: Vec<&str> = weights.names().take(5).collect();
            return Err(Error::Retrieval(format!(
                "no DeBERTa encoder under {ENCODER_PREFIX} (found e.g. {sample:?}); \
                 GLiNER Candle supports DeBERTa-based uni-encoder checkpoints"
            )));
        }
        if let Some(name) = &cfg.model_name {
            if cfg.encoder_config.is_none()
                && encoder_config.is_none()
                && !name.to_lowercase().contains("deberta")
            {
                log::warn!(
                    "[GLiNER-Candle] model_name {name} is not DeBERTa; using DeBERTa-v3 defaults"
                );
            }
        }
        let mut enc_cfg = DebertaConfig::v3_from_weights(&enc_vb)?;
        // The checkpoint's embedding table is authoritative (GLiNER resizes it for its
        // added tokens), whatever the base model config says.
        let (vocab_size, embedding_size) = (enc_cfg.vocab_size, enc_cfg.embedding_size);
        for extra in [cfg.encoder_config.as_ref(), encoder_config.as_ref()]
            .into_iter()
            .flatten()
        {
            enc_cfg.apply_json(extra)?;
        }
        enc_cfg.vocab_size = vocab_size;
        enc_cfg.embedding_size = embedding_size;
        let encoder = Deberta::load(&enc_vb, enc_cfg)?;

        let hidden = cfg.hidden_size;
        let enc_hidden = encoder.hidden_size();
        let projection = if root.contains("token_rep_layer.projection.weight") {
            Some(Lin::load(
                &root.pp("token_rep_layer.projection"),
                enc_hidden,
                hidden,
            )?)
        } else if enc_hidden != hidden {
            return Err(Error::Retrieval(format!(
                "encoder width {enc_hidden} differs from GLiNER hidden_size {hidden} and the \
                 checkpoint has no token_rep_layer.projection"
            )));
        } else {
            None
        };
        let rnn = if root.contains("rnn.lstm.weight_ih_l0") {
            if hidden % 2 != 0 {
                return Err(Error::Retrieval(format!(
                    "odd hidden_size {hidden} cannot split across BiLSTM directions"
                )));
            }
            Some(BiLstm::load(&root.pp("rnn.lstm"), hidden, hidden / 2)?)
        } else {
            None
        };
        let span = root.pp("span_rep_layer.span_rep_layer");
        let model = Self {
            encoder,
            projection,
            rnn,
            span_start: Mlp::load(&span.pp("project_start"), hidden, hidden)?,
            span_end: Mlp::load(&span.pp("project_end"), hidden, hidden)?,
            span_out: Mlp::load(&span.pp("out_project"), hidden * 2, hidden)?,
            prompt_rep: Mlp::load(&root.pp("prompt_rep_layer"), hidden, hidden)?,
            tokenizer,
            ent_token: cfg.ent_token,
            sep_token: cfg.sep_token,
            ent_id,
            max_width: cfg.max_width,
            max_len: cfg.max_len,
            model_name: model_name.to_string(),
            hidden_size: hidden,
            device,
        };
        log::info!(
            "[GLiNER-Candle] Loaded {} (encoder {}, hidden {}) on {:?}",
            model.model_name,
            enc_hidden,
            hidden,
            model.device
        );
        Ok(model)
    }

    /// Load a pretrained model using the native Hugging Face cache.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(model_name: &str) -> Result<Self> {
        Self::from_pretrained(model_name)
    }

    /// Extract entities with custom labels (zero-shot).
    ///
    /// Spans with probability above `threshold` are kept greedily without overlap, as in
    /// GLiNER's flat decoding. Entity offsets are character (Unicode scalar) offsets.
    /// Text longer than the checkpoint's `max_len` words is processed in consecutive
    /// windows of that many words; a mention crossing a window boundary is not found.
    ///
    /// # Arguments
    /// * `text` - Input text
    /// * `labels` - Entity types to detect (e.g., ["person", "organization"])
    /// * `threshold` - Confidence threshold (0.0-1.0)
    pub fn extract(&self, text: &str, labels: &[&str], threshold: f32) -> Result<Vec<Entity>> {
        if labels.is_empty() {
            return Ok(vec![]);
        }
        let words = split_words(text);
        if words.is_empty() {
            return Ok(vec![]);
        }
        let converter = crate::offset::SpanConverter::new(text);
        let mut entities = Vec::new();
        for window in words.chunks(self.max_len) {
            let window_words: Vec<&str> = window.iter().map(|r| &text[r.clone()]).collect();
            let probs = self.span_probabilities(labels, &window_words)?;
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
                    Self::map_label(labels[s.class_idx]),
                    converter.byte_to_char(start),
                    converter.byte_to_char_ceil(end),
                    f64::from(s.score),
                ));
            }
        }
        Ok(entities)
    }

    /// Span probabilities laid out `[num_words, max_width, num_labels]`.
    pub(crate) fn span_probabilities(&self, labels: &[&str], words: &[&str]) -> Result<Vec<f32>> {
        let prompt = build_prompt(
            &self.tokenizer,
            &self.ent_token,
            &self.sep_token,
            self.ent_id,
            labels,
            words,
        )?;
        let dev = &self.device;
        let mut h = self.encoder.forward(&prompt.ids, dev)?; // [n, enc_hidden]
        if let Some(p) = &self.projection {
            h = p.forward(&h)?; // [n, hidden]
        }
        let n = prompt.ids.len();
        // Words without a token read an appended zero row, as GLiNER's zero-initialised
        // word embeddings do.
        let zero_row = Tensor::zeros((1, self.hidden_size), DType::F32, dev)?;
        let h = Tensor::cat(&[&h, &zero_row], 0)?;
        let word_idx: Vec<u32> = prompt
            .word_positions
            .iter()
            .map(|p| p.unwrap_or(n as u32))
            .collect();
        let mut word_emb = h.index_select(&Tensor::new(word_idx.as_slice(), dev)?, 0)?;
        let label_emb = h.index_select(&Tensor::new(prompt.label_positions.as_slice(), dev)?, 0)?;
        if let Some(rnn) = &self.rnn {
            word_emb = rnn.forward(&word_emb)?;
        }

        let start = self.span_start.forward(&word_emb)?;
        let end = self.span_end.forward(&word_emb)?;
        let (si, ei) = span_grid(words.len(), self.max_width);
        let start = start.index_select(&Tensor::new(si.as_slice(), dev)?, 0)?;
        let end = end.index_select(&Tensor::new(ei.as_slice(), dev)?, 0)?;
        let spans = self
            .span_out
            .forward(&Tensor::cat(&[start, end], D::Minus1)?.relu()?)?; // [L*K, hidden]
        let prompts = self.prompt_rep.forward(&label_emb)?; // [C, hidden]
        let logits = spans.matmul(&prompts.t()?)?;
        Ok(candle_nn::ops::sigmoid(&logits)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    pub(crate) fn map_label(label: &str) -> EntityType {
        match label.to_lowercase().as_str() {
            "person" | "per" => EntityType::Person,
            "organization" | "org" | "company" => EntityType::Organization,
            "location" | "loc" | "place" | "gpe" => EntityType::Location,
            "date" => EntityType::Date,
            "time" => EntityType::Time,
            "money" | "currency" => EntityType::Money,
            "percent" | "percentage" => EntityType::Percent,
            other => EntityType::custom(other, crate::EntityCategory::Misc),
        }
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
