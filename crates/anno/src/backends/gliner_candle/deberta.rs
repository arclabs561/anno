//! DeBERTa-v2/v3 encoder for one unpadded sequence.
//!
//! Follows Hugging Face `modeling_deberta_v2.py` and the Candle port in
//! `candle_transformers::models::debertav2` (MIT/Apache-2.0), restricted to
//! inference on a single sequence without padding:
//!
//! - every position attends to every position, so no attention mask is built and the
//!   masked-softmax path (`where_cond` over a broadcast fill value) is never taken;
//! - relative-position buckets are computed once per call in plain Rust;
//! - weights stay in their stored dtype and run in F32 (see [`super::layers::Lin`]).
//!
//! Disentangled attention (c2p and p2c), log-bucketed relative positions, shared or separate
//! position projections, absolute position embeddings, token-type embeddings and an
//! embedding projection are supported. The optional convolution layer of DeBERTa-v2-xlarge
//! is not.

use super::layers::{Emb, Lin, Norm, WeightsView};
use super::*;

/// Encoder hyper-parameters (a subset of Hugging Face `DebertaV2Config`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DebertaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f64,
    pub relative_attention: bool,
    pub max_relative_positions: isize,
    pub position_buckets: isize,
    pub position_biased_input: bool,
    pub share_att_key: bool,
    pub c2p: bool,
    pub p2c: bool,
    pub norm_rel_ebd: bool,
    pub embedding_size: usize,
    pub gelu_approximate: bool,
}

impl DebertaConfig {
    /// DeBERTa-v3 defaults (shared by xsmall, small, base, large and mDeBERTa-v3), with the
    /// sizes read from the checkpoint tensors under `vb` (the encoder root).
    pub(crate) fn v3_from_weights(vb: &WeightsView<'_>) -> Result<Self> {
        let emb = vb
            .shape_of("embeddings.word_embeddings.weight")
            .ok_or_else(|| Error::Retrieval("missing DeBERTa word embeddings".into()))?;
        let (vocab_size, embedding_size) = (emb[0], emb[1]);
        let hidden_size = vb
            .shape_of("encoder.layer.0.attention.self.query_proj.weight")
            .map(|s| s[0])
            .ok_or_else(|| Error::Retrieval("missing DeBERTa layer 0".into()))?;
        let intermediate_size = vb
            .shape_of("encoder.layer.0.intermediate.dense.weight")
            .map(|s| s[0])
            .ok_or_else(|| Error::Retrieval("missing DeBERTa intermediate layer".into()))?;
        let mut num_hidden_layers = 0;
        while vb.contains(&format!(
            "encoder.layer.{num_hidden_layers}.attention.self.query_proj.weight"
        )) {
            num_hidden_layers += 1;
        }
        let position_buckets = vb
            .shape_of("encoder.rel_embeddings.weight")
            .map(|s| (s[0] / 2) as isize)
            .unwrap_or(256);
        Ok(Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            // DeBERTa-v3 uses 64-wide heads; other widths need an explicit config.
            num_attention_heads: if hidden_size % 64 == 0 {
                hidden_size / 64
            } else {
                0
            },
            intermediate_size,
            max_position_embeddings: 512,
            type_vocab_size: 0,
            layer_norm_eps: 1e-7,
            relative_attention: true,
            max_relative_positions: -1,
            position_buckets,
            position_biased_input: false,
            share_att_key: true,
            c2p: true,
            p2c: true,
            norm_rel_ebd: true,
            embedding_size,
            gelu_approximate: false,
        })
    }

    /// Override fields present in a Hugging Face `config.json` object.
    pub(crate) fn apply_json(&mut self, v: &serde_json::Value) -> Result<()> {
        if let Some(mt) = v.get("model_type").and_then(|m| m.as_str()) {
            if !mt.starts_with("deberta") {
                return Err(Error::Retrieval(format!(
                    "GLiNER Candle supports DeBERTa encoders; encoder config has model_type {mt}"
                )));
            }
        }
        let usize_of = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let isize_of = |k: &str| v.get(k).and_then(|x| x.as_i64()).map(|x| x as isize);
        let bool_of = |k: &str| v.get(k).and_then(|x| x.as_bool());
        if let Some(x) = usize_of("hidden_size") {
            self.hidden_size = x;
            self.embedding_size = x;
        }
        if let Some(x) = usize_of("embedding_size") {
            self.embedding_size = x;
        }
        if let Some(x) = usize_of("num_hidden_layers") {
            self.num_hidden_layers = x;
        }
        if let Some(x) = usize_of("num_attention_heads") {
            self.num_attention_heads = x;
        }
        if let Some(x) = usize_of("intermediate_size") {
            self.intermediate_size = x;
        }
        if let Some(x) = usize_of("max_position_embeddings") {
            self.max_position_embeddings = x;
        }
        if let Some(x) = usize_of("type_vocab_size") {
            self.type_vocab_size = x;
        }
        if let Some(x) = v.get("layer_norm_eps").and_then(|x| x.as_f64()) {
            self.layer_norm_eps = x;
        }
        if let Some(x) = bool_of("relative_attention") {
            self.relative_attention = x;
        }
        if let Some(x) = isize_of("max_relative_positions") {
            self.max_relative_positions = x;
        }
        if let Some(x) = isize_of("position_buckets") {
            self.position_buckets = x;
        }
        if let Some(x) = bool_of("position_biased_input") {
            self.position_biased_input = x;
        }
        if let Some(x) = bool_of("share_att_key") {
            self.share_att_key = x;
        }
        if let Some(p) = v.get("pos_att_type") {
            let kinds: Vec<String> = match p {
                serde_json::Value::String(s) => s.split('|').map(|s| s.trim().into()).collect(),
                serde_json::Value::Array(a) => a
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                    .collect(),
                _ => Vec::new(),
            };
            self.c2p = kinds.iter().any(|k| k == "c2p");
            self.p2c = kinds.iter().any(|k| k == "p2c");
        }
        if let Some(n) = v.get("norm_rel_ebd").and_then(|x| x.as_str()) {
            self.norm_rel_ebd = n.contains("layer_norm");
        }
        if let Some(act) = v.get("hidden_act").and_then(|x| x.as_str()) {
            self.gelu_approximate = match act {
                "gelu" => false,
                "gelu_new" | "gelu_pytorch_tanh" | "gelu_approximate" => true,
                other => {
                    return Err(Error::Retrieval(format!(
                        "unsupported DeBERTa hidden_act {other}"
                    )))
                }
            };
        }
        if usize_of("conv_kernel_size").unwrap_or(0) > 0 {
            return Err(Error::Retrieval(
                "DeBERTa convolution layers (conv_kernel_size) are not supported".into(),
            ));
        }
        Ok(())
    }

    fn max_relative(&self) -> isize {
        if self.max_relative_positions < 1 {
            self.max_position_embeddings as isize
        } else {
            self.max_relative_positions
        }
    }

    /// Number of relative-embedding rows on each side of zero.
    fn att_span(&self) -> usize {
        if self.position_buckets > 0 {
            self.position_buckets as usize
        } else {
            self.max_relative() as usize
        }
    }
}

/// Hugging Face `make_log_bucket_position` for one relative distance.
pub(crate) fn log_bucket_position(rel: i64, bucket_size: i64, max_position: i64) -> i64 {
    if bucket_size <= 0 || max_position <= 0 {
        return rel;
    }
    let mid = bucket_size / 2;
    let abs_pos = if rel < mid && rel > -mid {
        mid - 1
    } else {
        rel.abs()
    };
    if abs_pos <= mid {
        return rel;
    }
    // Same F32 arithmetic as the reference implementation.
    let log_pos = ((abs_pos as f32 / mid as f32).ln()
        / ((max_position - 1) as f32 / mid as f32).ln()
        * (mid - 1) as f32)
        .ceil()
        + mid as f32;
    (log_pos * rel.signum() as f32) as i64
}

struct Attention {
    query: Lin,
    key: Lin,
    value: Lin,
    pos_query: Option<Lin>,
    pos_key: Option<Lin>,
    out: Lin,
    out_norm: Norm,
}

struct Layer {
    attention: Attention,
    intermediate: Lin,
    output: Lin,
    output_norm: Norm,
}

/// DeBERTa-v2/v3 encoder weights.
pub(crate) struct Deberta {
    cfg: DebertaConfig,
    word_embeddings: Emb,
    position_embeddings: Option<Emb>,
    token_type_embeddings: Option<Emb>,
    embed_proj: Option<Lin>,
    embeddings_norm: Norm,
    layers: Vec<Layer>,
    rel_embeddings: Option<Emb>,
    rel_norm: Option<Norm>,
}

impl Deberta {
    /// Load from tensors under `vb` (the model root holding `embeddings.*` and `encoder.*`).
    pub(crate) fn load(vb: &WeightsView<'_>, cfg: DebertaConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        if cfg.num_attention_heads == 0 {
            return Err(Error::Retrieval(format!(
                "cannot infer DeBERTa attention heads for hidden size {h}; \
                 supply an encoder config with num_attention_heads"
            )));
        }
        if !h.is_multiple_of(cfg.num_attention_heads) {
            return Err(Error::Retrieval(format!(
                "hidden size {h} is not a multiple of {} attention heads",
                cfg.num_attention_heads
            )));
        }
        if cfg.num_hidden_layers == 0 {
            return Err(Error::Retrieval("DeBERTa encoder has no layers".into()));
        }
        let e = vb.pp("embeddings");
        let word_embeddings =
            Emb::load(&e.pp("word_embeddings"), cfg.vocab_size, cfg.embedding_size)?;
        let position_embeddings = if cfg.position_biased_input {
            Some(Emb::load(
                &e.pp("position_embeddings"),
                cfg.max_position_embeddings,
                cfg.embedding_size,
            )?)
        } else {
            None
        };
        let token_type_embeddings = if cfg.type_vocab_size > 0 {
            Some(Emb::load(
                &e.pp("token_type_embeddings"),
                cfg.type_vocab_size,
                h,
            )?)
        } else {
            None
        };
        let embed_proj = if cfg.embedding_size != h {
            Some(Lin::load_no_bias(
                &e.pp("embed_proj"),
                cfg.embedding_size,
                h,
            )?)
        } else {
            None
        };
        let embeddings_norm = Norm::load(&e.pp("LayerNorm"), h, cfg.layer_norm_eps)?;

        let enc = vb.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let l = enc.pp(format!("layer.{i}"));
            let s = l.pp("attention.self");
            let separate = cfg.relative_attention && !cfg.share_att_key;
            let attention = Attention {
                query: Lin::load(&s.pp("query_proj"), h, h)?,
                key: Lin::load(&s.pp("key_proj"), h, h)?,
                value: Lin::load(&s.pp("value_proj"), h, h)?,
                pos_query: if separate && cfg.p2c {
                    Some(Lin::load(&s.pp("pos_query_proj"), h, h)?)
                } else {
                    None
                },
                pos_key: if separate && cfg.c2p {
                    Some(Lin::load(&s.pp("pos_key_proj"), h, h)?)
                } else {
                    None
                },
                out: Lin::load(&l.pp("attention.output.dense"), h, h)?,
                out_norm: Norm::load(&l.pp("attention.output.LayerNorm"), h, cfg.layer_norm_eps)?,
            };
            layers.push(Layer {
                attention,
                intermediate: Lin::load(&l.pp("intermediate.dense"), h, cfg.intermediate_size)?,
                output: Lin::load(&l.pp("output.dense"), cfg.intermediate_size, h)?,
                output_norm: Norm::load(&l.pp("output.LayerNorm"), h, cfg.layer_norm_eps)?,
            });
        }
        let (rel_embeddings, rel_norm) = if cfg.relative_attention {
            let rows = 2 * cfg.att_span();
            let rel = Emb::load(&enc.pp("rel_embeddings"), rows, h)?;
            let norm = if cfg.norm_rel_ebd {
                Some(Norm::load(&enc.pp("LayerNorm"), h, cfg.layer_norm_eps)?)
            } else {
                None
            };
            (Some(rel), norm)
        } else {
            (None, None)
        };
        Ok(Self {
            cfg,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            embed_proj,
            embeddings_norm,
            layers,
            rel_embeddings,
            rel_norm,
        })
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.word_embeddings.rows()
    }

    /// Encode one sequence of token ids to `[n, hidden]` F32 hidden states.
    pub(crate) fn forward(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        let n = ids.len();
        if n == 0 {
            return Err(Error::InvalidInput("empty token sequence".into()));
        }
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.vocab_size()) {
            return Err(Error::InvalidInput(format!(
                "token id {bad} is outside the encoder vocabulary of {}",
                self.vocab_size()
            )));
        }
        let ids_t = Tensor::new(ids, device)?;
        let mut x = self.word_embeddings.forward(&ids_t)?;
        if let Some(pos) = &self.position_embeddings {
            if n > self.cfg.max_position_embeddings {
                return Err(Error::InvalidInput(format!(
                    "{n} tokens exceed {} absolute positions",
                    self.cfg.max_position_embeddings
                )));
            }
            let p = Tensor::arange(0u32, n as u32, device)?;
            x = (x + pos.forward(&p)?)?;
        }
        if let Some(tt) = &self.token_type_embeddings {
            let z = Tensor::zeros(n, DType::U32, device)?;
            x = x.broadcast_add(&tt.forward(&z)?)?;
        }
        if let Some(p) = &self.embed_proj {
            x = p.forward(&x)?;
        }
        x = self.embeddings_norm.forward(&x)?;

        let rel = match (&self.rel_embeddings, &self.rel_norm) {
            (Some(e), Some(norm)) => Some(norm.forward(&e.head(2 * self.cfg.att_span())?)?),
            (Some(e), None) => Some(e.head(2 * self.cfg.att_span())?),
            _ => None,
        };
        let idx = if self.cfg.relative_attention {
            Some(self.relative_indices(n, device)?)
        } else {
            None
        };
        for layer in &self.layers {
            x = self.layer_forward(layer, &x, rel.as_ref(), idx.as_ref())?;
        }
        Ok(x)
    }

    /// Gather indices for c2p and p2c, each `[heads, n, n]` u32.
    fn relative_indices(&self, n: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let span = self.cfg.att_span() as i64;
        let buckets = self.cfg.position_buckets as i64;
        let max_rel = self.cfg.max_relative() as i64;
        let mut c2p = Vec::with_capacity(n * n);
        let mut p2c = Vec::with_capacity(n * n);
        for i in 0..n as i64 {
            for j in 0..n as i64 {
                let rel = log_bucket_position(i - j, buckets, max_rel);
                c2p.push((rel + span).clamp(0, 2 * span - 1) as u32);
                p2c.push((-rel + span).clamp(0, 2 * span - 1) as u32);
            }
        }
        let heads = self.cfg.num_attention_heads;
        let expand = |v: Vec<u32>| -> Result<Tensor> {
            Ok(Tensor::from_vec(v, (1, n, n), device)?
                .broadcast_as((heads, n, n))?
                .contiguous()?)
        };
        Ok((expand(c2p)?, expand(p2c)?))
    }

    /// `[n, h]` to `[heads, n, d]`.
    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (n, _) = x.dims2()?;
        let heads = self.cfg.num_attention_heads;
        Ok(x.reshape((n, heads, ()))?.transpose(0, 1)?.contiguous()?)
    }

    fn layer_forward(
        &self,
        layer: &Layer,
        x: &Tensor,
        rel: Option<&Tensor>,
        idx: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let a = &layer.attention;
        let n = x.dim(0)?;
        let q = self.split_heads(&a.query.forward(x)?)?;
        let k = self.split_heads(&a.key.forward(x)?)?;
        let v = self.split_heads(&a.value.forward(x)?)?;
        let d = q.dim(2)?;
        let mut factor = 1usize;
        if self.cfg.relative_attention {
            factor += usize::from(self.cfg.c2p) + usize::from(self.cfg.p2c);
        }
        let scale = ((d * factor) as f64).sqrt();
        let mut scores = (q.matmul(&k.t()?)? / scale)?;

        if let (Some(rel), Some((c2p_idx, p2c_idx))) = (rel, idx) {
            if self.cfg.c2p {
                let pos_k = match &a.pos_key {
                    Some(l) => l.forward(rel)?,
                    None => a.key.forward(rel)?,
                };
                let pos_k = self.split_heads(&pos_k)?; // [H, 2s, d]
                let c2p = q.matmul(&pos_k.t()?)?.contiguous()?; // [H, n, 2s]
                let c2p = c2p.gather(c2p_idx, 2)?;
                scores = (scores + (c2p / scale)?)?;
            }
            if self.cfg.p2c {
                let pos_q = match &a.pos_query {
                    Some(l) => l.forward(rel)?,
                    None => a.query.forward(rel)?,
                };
                let pos_q = self.split_heads(&pos_q)?;
                let p2c = k.matmul(&pos_q.t()?)?.contiguous()?; // [H, n, 2s]
                let p2c = p2c.gather(p2c_idx, 2)?.transpose(1, 2)?;
                scores = (scores + (p2c / scale)?)?;
            }
        }
        // No padding: a plain softmax equals the reference masked softmax.
        let probs = candle_nn::ops::softmax_last_dim(&scores.contiguous()?)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, ()))?;
        let attn = a.out_norm.forward(&(a.out.forward(&ctx)? + x)?)?;
        let inter = layer.intermediate.forward(&attn)?;
        let inter = if self.cfg.gelu_approximate {
            inter.gelu()?
        } else {
            inter.gelu_erf()?
        };
        layer
            .output_norm
            .forward(&(layer.output.forward(&inter)? + attn)?)
    }
}
