//! ModernBERT encoder for one unpadded sequence.
//!
//! Follows Hugging Face `modeling_modernbert.py` (transformers 5.x) for inference on a
//! single sequence: token embeddings and a layer norm, then pre-norm layers with fused
//! QKV attention under rotary position embeddings and a GeGLU MLP, then a final norm.
//! Every `global_attn_every_n_layers`-th layer (starting with layer 0) attends globally;
//! the others attend within `local_attention / 2` positions on each side.
//!
//! Weights stay in their stored dtype and run in F32 (see
//! [`crate::backends::gliner_candle::layers::Lin`]). There is no padding, so global
//! layers build no attention mask; a local layer builds one only when the sequence is
//! longer than its window.

use super::*;
use crate::backends::gliner_candle::layers::{Emb, Lin, Norm, WeightsView};

/// Encoder hyper-parameters (a subset of Hugging Face `ModernBertConfig`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub norm_eps: f64,
    pub global_attn_every_n_layers: usize,
    pub local_attention: usize,
    pub global_rope_theta: f64,
    pub local_rope_theta: f64,
    /// Explicit per-layer types (`full_attention` or `sliding_attention`), if given.
    pub layer_types: Option<Vec<bool>>,
    pub gelu_approximate: bool,
}

impl ModernBertConfig {
    /// Sizes from the checkpoint tensors under `vb` (the encoder root) and ModernBERT's
    /// defaults for everything else.
    pub(crate) fn from_weights(vb: &WeightsView<'_>) -> Result<Self> {
        let emb = vb
            .shape_of("embeddings.tok_embeddings.weight")
            .ok_or_else(|| Error::Retrieval("missing ModernBERT token embeddings".into()))?;
        let (vocab_size, hidden_size) = (emb[0], emb[1]);
        let wi = vb
            .shape_of("layers.0.mlp.Wi.weight")
            .ok_or_else(|| Error::Retrieval("missing ModernBERT layer 0".into()))?;
        let mut num_hidden_layers = 0;
        while vb.contains(&format!("layers.{num_hidden_layers}.attn.Wqkv.weight")) {
            num_hidden_layers += 1;
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            // Head width 64, as in every published ModernBERT and Ettin size.
            num_attention_heads: (hidden_size / 64).max(1),
            intermediate_size: wi[0] / 2,
            norm_eps: 1e-5,
            global_attn_every_n_layers: 3,
            local_attention: 128,
            global_rope_theta: 160_000.0,
            local_rope_theta: 10_000.0,
            layer_types: None,
            gelu_approximate: false,
        })
    }

    /// Override fields from a Hugging Face `config.json` value.
    pub(crate) fn apply_json(&mut self, v: &serde_json::Value) -> Result<()> {
        if let Some(t) = v.get("model_type").and_then(|x| x.as_str()) {
            if t != "modernbert" {
                return Err(Error::Retrieval(format!(
                    "text encoder model_type is {t}; GLiNER Bi Candle implements ModernBERT"
                )));
            }
        }
        let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
        if let Some(x) = u("num_attention_heads") {
            self.num_attention_heads = x.max(1);
        }
        if let Some(x) = u("global_attn_every_n_layers") {
            self.global_attn_every_n_layers = x.max(1);
        }
        if let Some(x) = u("local_attention") {
            self.local_attention = x;
        }
        if let Some(x) = f("norm_eps").or_else(|| f("layer_norm_eps")) {
            self.norm_eps = x;
        }
        if let Some(x) = f("global_rope_theta") {
            self.global_rope_theta = x;
        }
        if let Some(x) = f("local_rope_theta") {
            self.local_rope_theta = x;
        }
        // transformers 5.x stores the two thetas under rope_parameters.
        if let Some(rp) = v.get("rope_parameters").and_then(|x| x.as_object()) {
            let theta = |k: &str| {
                rp.get(k)
                    .and_then(|x| x.get("rope_theta"))
                    .and_then(|x| x.as_f64())
            };
            if let Some(x) = theta("full_attention") {
                self.global_rope_theta = x;
            }
            if let Some(x) = theta("sliding_attention") {
                self.local_rope_theta = x;
            }
        }
        if let Some(types) = v.get("layer_types").and_then(|x| x.as_array()) {
            let parsed: Option<Vec<bool>> = types
                .iter()
                .map(|t| match t.as_str() {
                    Some("full_attention") => Some(true),
                    Some("sliding_attention") => Some(false),
                    _ => None,
                })
                .collect();
            self.layer_types = Some(parsed.ok_or_else(|| {
                Error::Retrieval("ModernBERT layer_types holds an unknown type".into())
            })?);
        }
        if let Some(act) = v.get("hidden_activation").and_then(|x| x.as_str()) {
            self.gelu_approximate = match act {
                "gelu" => false,
                "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => true,
                other => {
                    return Err(Error::Retrieval(format!(
                        "ModernBERT hidden_activation {other} is not supported"
                    )))
                }
            };
        }
        if v.get("attention_bias").and_then(|x| x.as_bool()) == Some(true)
            || v.get("mlp_bias").and_then(|x| x.as_bool()) == Some(true)
        {
            log::debug!("[GLiNER-Bi-Candle] ModernBERT linear biases are loaded when present");
        }
        Ok(())
    }

    /// Whether layer `i` attends globally.
    pub(crate) fn is_global(&self, i: usize) -> bool {
        match &self.layer_types {
            Some(t) => t.get(i).copied().unwrap_or(true),
            None => i.is_multiple_of(self.global_attn_every_n_layers),
        }
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

struct Layer {
    attn_norm: Option<Norm>,
    wqkv: Lin,
    wo: Lin,
    mlp_norm: Norm,
    wi: Lin,
    mlp_wo: Lin,
    global: bool,
}

/// ModernBERT backbone (`ModernBertModel`), returning the last hidden state.
pub(crate) struct ModernBert {
    cfg: ModernBertConfig,
    tok_embeddings: Emb,
    embeddings_norm: Norm,
    layers: Vec<Layer>,
    final_norm: Norm,
}

impl ModernBert {
    pub(crate) fn load(vb: &WeightsView<'_>, cfg: ModernBertConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        if cfg.num_attention_heads == 0 || !h.is_multiple_of(cfg.num_attention_heads) {
            return Err(Error::Retrieval(format!(
                "ModernBERT hidden size {h} does not split into {} heads",
                cfg.num_attention_heads
            )));
        }
        if !cfg.head_dim().is_multiple_of(2) {
            return Err(Error::Retrieval(format!(
                "ModernBERT head width {} is odd; rotary embeddings need an even width",
                cfg.head_dim()
            )));
        }
        if cfg.num_hidden_layers == 0 {
            return Err(Error::Retrieval("ModernBERT has no layers".into()));
        }
        let eps = cfg.norm_eps;
        let i = cfg.intermediate_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lv = vb.pp(format!("layers.{l}"));
            // Layer 0 has no attention norm (`nn.Identity`); the embedding norm precedes it.
            let attn_norm = if lv.contains("attn_norm.weight") {
                Some(Norm::load_opt_bias(&lv.pp("attn_norm"), h, eps)?)
            } else {
                None
            };
            layers.push(Layer {
                attn_norm,
                wqkv: Lin::load_opt_bias(&lv.pp("attn.Wqkv"), h, 3 * h)?,
                wo: Lin::load_opt_bias(&lv.pp("attn.Wo"), h, h)?,
                mlp_norm: Norm::load_opt_bias(&lv.pp("mlp_norm"), h, eps)?,
                wi: Lin::load_opt_bias(&lv.pp("mlp.Wi"), h, 2 * i)?,
                mlp_wo: Lin::load_opt_bias(&lv.pp("mlp.Wo"), i, h)?,
                global: cfg.is_global(l),
            });
        }
        Ok(Self {
            tok_embeddings: Emb::load(&vb.pp("embeddings.tok_embeddings"), cfg.vocab_size, h)?,
            embeddings_norm: Norm::load_opt_bias(&vb.pp("embeddings.norm"), h, eps)?,
            final_norm: Norm::load_opt_bias(&vb.pp("final_norm"), h, eps)?,
            layers,
            cfg,
        })
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// Rotary `(cos, sin)`, each `[n, head_dim / 2]`.
    fn rope(&self, n: usize, theta: f64, device: &Device) -> Result<(Tensor, Tensor)> {
        let d = self.cfg.head_dim();
        let half = d / 2;
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        let inv: Vec<f64> = (0..half)
            .map(|k| 1.0 / theta.powf((2 * k) as f64 / d as f64))
            .collect();
        for p in 0..n {
            for &f in &inv {
                // PyTorch computes the angle in F32 (`position.float() @ inv_freq.float()`).
                let angle = (p as f32) * (f as f32);
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Ok((
            Tensor::from_vec(cos, (n, half), device)?,
            Tensor::from_vec(sin, (n, half), device)?,
        ))
    }

    /// Additive `[n, n]` mask hiding keys more than `local_attention / 2` positions away,
    /// or `None` when the whole sequence fits in the window.
    fn local_mask(&self, n: usize, device: &Device) -> Result<Option<Tensor>> {
        let w = self.cfg.local_attention / 2;
        if n <= w + 1 {
            return Ok(None);
        }
        let mut m = vec![0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                if i.abs_diff(j) > w {
                    m[i * n + j] = f32::NEG_INFINITY;
                }
            }
        }
        Ok(Some(Tensor::from_vec(m, (n, n), device)?))
    }

    /// Encode one sequence of token ids to `[n, hidden]` F32 hidden states.
    pub(crate) fn forward(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        let n = ids.len();
        if n == 0 {
            return Err(Error::InvalidInput("empty token sequence".into()));
        }
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
            return Err(Error::InvalidInput(format!(
                "token id {bad} is outside the encoder vocabulary of {}",
                self.cfg.vocab_size
            )));
        }
        let ids_t = Tensor::new(ids, device)?;
        let mut x = self
            .embeddings_norm
            .forward(&self.tok_embeddings.forward(&ids_t)?)?;
        let global_rope = self.rope(n, self.cfg.global_rope_theta, device)?;
        let local_rope = if self.cfg.local_rope_theta == self.cfg.global_rope_theta {
            None
        } else {
            Some(self.rope(n, self.cfg.local_rope_theta, device)?)
        };
        let local_mask = if self.layers.iter().any(|l| !l.global) {
            self.local_mask(n, device)?
        } else {
            None
        };
        for layer in &self.layers {
            let (rope, mask) = if layer.global {
                (&global_rope, None)
            } else {
                (
                    local_rope.as_ref().unwrap_or(&global_rope),
                    local_mask.as_ref(),
                )
            };
            x = self.layer_forward(layer, &x, rope, mask)?;
        }
        self.final_norm.forward(&x)
    }

    fn layer_forward(
        &self,
        layer: &Layer,
        x: &Tensor,
        (cos, sin): &(Tensor, Tensor),
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let n = x.dim(0)?;
        let heads = self.cfg.num_attention_heads;
        let d = self.cfg.head_dim();
        let normed = match &layer.attn_norm {
            Some(norm) => norm.forward(x)?,
            None => x.clone(),
        };
        // [n, 3h] -> [3, heads, n, d]
        let qkv = layer
            .wqkv
            .forward(&normed)?
            .reshape((n, 3, heads, d))?
            .permute((1, 2, 0, 3))?;
        let q = qkv.get(0)?.contiguous()?.unsqueeze(0)?;
        let k = qkv.get(1)?.contiguous()?.unsqueeze(0)?;
        let v = qkv.get(2)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, cos, sin)?.squeeze(0)?;
        let k = candle_nn::rotary_emb::rope(&k, cos, sin)?.squeeze(0)?;
        let scale = (d as f64).powf(-0.5);
        let mut scores = (q.matmul(&k.t()?)? * scale)?; // [heads, n, n]
        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores.contiguous()?)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, ()))?;
        let x = (layer.wo.forward(&ctx)? + x)?;

        let inner = layer.wi.forward(&layer.mlp_norm.forward(&x)?)?;
        let i = self.cfg.intermediate_size;
        let input = inner.narrow(1, 0, i)?;
        let gate = inner.narrow(1, i, i)?;
        let act = if self.cfg.gelu_approximate {
            input.gelu()?
        } else {
            input.gelu_erf()?
        };
        Ok((layer.mlp_wo.forward(&(act * gate)?)? + x)?)
    }
}
