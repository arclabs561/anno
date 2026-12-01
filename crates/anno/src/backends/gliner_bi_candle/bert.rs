//! BERT encoder for one unpadded sequence (the GLiNER Bi label encoder).
//!
//! Follows Hugging Face `modeling_bert.py` for inference: word, absolute position and
//! token-type-0 embeddings with a layer norm, then post-norm layers of self-attention
//! and a GELU MLP. This covers the sentence-transformers label encoders of the GLiNER
//! Bi v2 family (`all-MiniLM-L6-v2`, `all-MiniLM-L12-v2`, `bge-small-en-v1.5`,
//! `bge-base-en-v1.5`).

use super::*;
use crate::backends::gliner_candle::layers::{Emb, Lin, Norm, WeightsView};

/// Encoder hyper-parameters (a subset of Hugging Face `BertConfig`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f64,
    pub gelu_approximate: bool,
}

impl BertConfig {
    /// Sizes from the checkpoint tensors under `vb` (the encoder root) and BERT's
    /// defaults for everything else.
    pub(crate) fn from_weights(vb: &WeightsView<'_>) -> Result<Self> {
        let shape = |name: &str| {
            vb.shape_of(name)
                .ok_or_else(|| Error::Retrieval(format!("missing BERT tensor {name}")))
        };
        let emb = shape("embeddings.word_embeddings.weight")?;
        let pos = shape("embeddings.position_embeddings.weight")?;
        let types = shape("embeddings.token_type_embeddings.weight")?;
        let inter = shape("encoder.layer.0.intermediate.dense.weight")?;
        let mut num_hidden_layers = 0;
        while vb.contains(&format!(
            "encoder.layer.{num_hidden_layers}.attention.self.query.weight"
        )) {
            num_hidden_layers += 1;
        }
        Ok(Self {
            vocab_size: emb[0],
            hidden_size: emb[1],
            num_hidden_layers,
            num_attention_heads: (emb[1] / 64).max(1),
            intermediate_size: inter[0],
            max_position_embeddings: pos[0],
            type_vocab_size: types[0],
            layer_norm_eps: 1e-12,
            gelu_approximate: false,
        })
    }

    /// Override fields from a Hugging Face `config.json` value.
    pub(crate) fn apply_json(&mut self, v: &serde_json::Value) -> Result<()> {
        if let Some(t) = v.get("model_type").and_then(|x| x.as_str()) {
            if t != "bert" {
                return Err(Error::Retrieval(format!(
                    "label encoder model_type is {t}; GLiNER Bi Candle implements BERT"
                )));
            }
        }
        if let Some(x) = v.get("num_attention_heads").and_then(|x| x.as_u64()) {
            self.num_attention_heads = (x as usize).max(1);
        }
        if let Some(x) = v.get("layer_norm_eps").and_then(|x| x.as_f64()) {
            self.layer_norm_eps = x;
        }
        if let Some(pe) = v.get("position_embedding_type").and_then(|x| x.as_str()) {
            if pe != "absolute" {
                return Err(Error::Retrieval(format!(
                    "BERT position_embedding_type {pe} is not supported"
                )));
            }
        }
        if let Some(act) = v.get("hidden_act").and_then(|x| x.as_str()) {
            self.gelu_approximate = match act {
                "gelu" => false,
                "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => true,
                other => {
                    return Err(Error::Retrieval(format!(
                        "BERT hidden_act {other} is not supported"
                    )))
                }
            };
        }
        Ok(())
    }
}

struct Layer {
    query: Lin,
    key: Lin,
    value: Lin,
    attn_out: Lin,
    attn_norm: Norm,
    intermediate: Lin,
    output: Lin,
    output_norm: Norm,
}

/// BERT backbone (`BertModel`), returning the last hidden state (the pooler is unused).
pub(crate) struct Bert {
    cfg: BertConfig,
    word_embeddings: Emb,
    position_embeddings: Emb,
    token_type_0: Tensor,
    embeddings_norm: Norm,
    layers: Vec<Layer>,
}

impl Bert {
    pub(crate) fn load(vb: &WeightsView<'_>, cfg: BertConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        if cfg.num_attention_heads == 0 || !h.is_multiple_of(cfg.num_attention_heads) {
            return Err(Error::Retrieval(format!(
                "BERT hidden size {h} does not split into {} heads",
                cfg.num_attention_heads
            )));
        }
        let eps = cfg.layer_norm_eps;
        let i = cfg.intermediate_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lv = vb.pp(format!("encoder.layer.{l}"));
            layers.push(Layer {
                query: Lin::load(&lv.pp("attention.self.query"), h, h)?,
                key: Lin::load(&lv.pp("attention.self.key"), h, h)?,
                value: Lin::load(&lv.pp("attention.self.value"), h, h)?,
                attn_out: Lin::load(&lv.pp("attention.output.dense"), h, h)?,
                attn_norm: Norm::load(&lv.pp("attention.output.LayerNorm"), h, eps)?,
                intermediate: Lin::load(&lv.pp("intermediate.dense"), h, i)?,
                output: Lin::load(&lv.pp("output.dense"), i, h)?,
                output_norm: Norm::load(&lv.pp("output.LayerNorm"), h, eps)?,
            });
        }
        let ev = vb.pp("embeddings");
        let token_type_0 = ev
            .get_f32("token_type_embeddings.weight", &[cfg.type_vocab_size, h])?
            .narrow(0, 0, 1)?;
        Ok(Self {
            word_embeddings: Emb::load(&ev.pp("word_embeddings"), cfg.vocab_size, h)?,
            position_embeddings: Emb::load(
                &ev.pp("position_embeddings"),
                cfg.max_position_embeddings,
                h,
            )?,
            token_type_0,
            embeddings_norm: Norm::load(&ev.pp("LayerNorm"), h, eps)?,
            layers,
            cfg,
        })
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// Encode one sequence of token ids to `[n, hidden]` F32 hidden states.
    #[cfg(test)]
    pub(crate) fn forward(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        let (x, _) = self.forward_batch(&[ids], device)?;
        Ok(x.squeeze(0)?)
    }

    /// Mean of each sequence's last hidden states over its own tokens, `[batch, hidden]`.
    ///
    /// This is sentence-transformers / GLiNER attention-mask mean pooling: the special
    /// tokens count, padding does not.
    pub(crate) fn mean_pooled(&self, batch: &[&[u32]], device: &Device) -> Result<Tensor> {
        let (x, mask) = self.forward_batch(batch, device)?; // [b, t, h], [b, t]
        let lengths: Vec<f32> = batch.iter().map(|ids| ids.len() as f32).collect();
        let lengths = Tensor::from_vec(lengths, (batch.len(), 1), device)?;
        let summed = x.broadcast_mul(&mask.unsqueeze(2)?)?.sum(1)?;
        Ok(summed.broadcast_div(&lengths)?)
    }

    /// Encode sequences padded to a common length in one pass, so each stored weight is
    /// cast once per call rather than once per sequence.
    ///
    /// Returns `[batch, len, hidden]` hidden states and the `[batch, len]` 0/1 token mask.
    /// Padded keys get `-inf` before the softmax, so each real token's state equals that
    /// of an unpadded run.
    fn forward_batch(&self, batch: &[&[u32]], device: &Device) -> Result<(Tensor, Tensor)> {
        let b = batch.len();
        let t = batch.iter().map(|ids| ids.len()).max().unwrap_or(0);
        if b == 0 || batch.iter().any(|ids| ids.is_empty()) {
            return Err(Error::InvalidInput("empty token sequence".into()));
        }
        if t > self.cfg.max_position_embeddings {
            return Err(Error::InvalidInput(format!(
                "{t} tokens exceed {} absolute positions",
                self.cfg.max_position_embeddings
            )));
        }
        let mut flat = vec![0u32; b * t];
        let mut mask = vec![0f32; b * t];
        for (row, ids) in batch.iter().enumerate() {
            if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
                return Err(Error::InvalidInput(format!(
                    "token id {bad} is outside the label encoder vocabulary of {}",
                    self.cfg.vocab_size
                )));
            }
            flat[row * t..row * t + ids.len()].copy_from_slice(ids);
            mask[row * t..row * t + ids.len()].fill(1.0);
        }
        let pos: Vec<u32> = (0..b).flat_map(|_| 0..t as u32).collect();
        let x = (self
            .word_embeddings
            .forward(&Tensor::from_vec(flat, b * t, device)?)?
            + self
                .position_embeddings
                .forward(&Tensor::from_vec(pos, b * t, device)?)?)?
        .broadcast_add(&self.token_type_0)?;
        let mut x = self.embeddings_norm.forward(&x)?; // [b*t, h]
        let additive: Vec<f32> = mask
            .iter()
            .map(|&m| if m > 0.0 { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        let additive = Tensor::from_vec(additive, (b, 1, 1, t), device)?;
        for layer in &self.layers {
            x = self.layer_forward(layer, &x, b, t, &additive)?;
        }
        Ok((
            x.reshape((b, t, ()))?,
            Tensor::from_vec(mask, (b, t), device)?,
        ))
    }

    /// One layer over `[b*t, h]` states.
    fn layer_forward(
        &self,
        layer: &Layer,
        x: &Tensor,
        b: usize,
        t: usize,
        additive: &Tensor,
    ) -> Result<Tensor> {
        let heads = self.cfg.num_attention_heads;
        // [b*t, h] -> [b, heads, t, d]
        let split = |y: Tensor| -> Result<Tensor> {
            Ok(y.reshape((b, t, heads, ()))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let q = split(layer.query.forward(x)?)?;
        let k = split(layer.key.forward(x)?)?;
        let v = split(layer.value.forward(x)?)?;
        let d = q.dim(3)?;
        let scores = (q.matmul(&k.t()?)? / (d as f64).sqrt())?.broadcast_add(additive)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores.contiguous()?)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b * t, ()))?;
        let attn = layer
            .attn_norm
            .forward(&(layer.attn_out.forward(&ctx)? + x)?)?;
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
