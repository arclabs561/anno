//! Offline tests with tiny random weights. Score parity with a real checkpoint is
//! checked in `tests/integration/gliner_bi_candle_parity.rs`.

use super::inference::{BiConfig, GLiNERBiCandle};
use super::modernbert::{ModernBert, ModernBertConfig};
use super::*;
use crate::backends::gliner_candle::layers::Weights;
use std::collections::HashMap;

/// WordPiece tokenizer with a `[CLS] $A [SEP]` template, used for both encoders.
const TOKENIZER: &str = r###"{
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
        {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ],
    "normalizer": {"type": "Lowercase"},
    "pre_tokenizer": {"type": "BertPreTokenizer"},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
        "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}, {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
        "special_tokens": {
            "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
            "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}
        }
    },
    "decoder": null,
    "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {
            "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "person": 4, "place": 5,
            "vessel": 6, "west": 7, "ber": 8, "##th": 9, "the": 10, ",": 11, ".": 12,
            "café": 13, "tide": 14, "salt": 15
        }
    }
}"###;

const VOCAB: usize = 16;
/// Text encoder (ModernBERT): width 8, two heads of 4, intermediate 6, two layers.
const TEXT_HIDDEN: usize = 8;
const TEXT_INTER: usize = 6;
const TEXT_LAYERS: usize = 2;
/// Label encoder (BERT): width 4, two heads, intermediate 8, one layer, 16 positions.
const LABEL_HIDDEN: usize = 4;
const LABEL_INTER: usize = 8;
const LABEL_POSITIONS: usize = 16;
/// GLiNER width after both projections.
const HIDDEN: usize = 6;
const MAX_WIDTH: usize = 3;

fn config(max_len: usize) -> String {
    format!(
        r#"{{
        "hidden_size": {HIDDEN}, "max_width": {MAX_WIDTH}, "max_len": {max_len},
        "span_mode": "markerV0", "subtoken_pooling": "first",
        "labels_encoder": "tiny/labels", "post_fusion_schema": "", "num_post_fusion_layers": 1,
        "encoder_config": {{
            "model_type": "modernbert", "num_attention_heads": 2, "local_attention": 4,
            "global_attn_every_n_layers": 2, "global_rope_theta": 160000.0,
            "local_rope_theta": 10000.0, "norm_eps": 1e-5, "hidden_activation": "gelu"
        }},
        "labels_encoder_config": {{
            "model_type": "bert", "num_attention_heads": 2, "layer_norm_eps": 1e-12,
            "hidden_act": "gelu", "position_embedding_type": "absolute"
        }}
    }}"#
    )
}

/// Deterministic pseudo-random values in [-0.5, 0.5).
fn values(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// Random GLiNER Bi tensors with the checkpoint's names and shapes.
fn tiny_tensors(dtype: DType) -> Vec<(String, Tensor)> {
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    let mut add = |name: String, shape: &[usize]| shapes.push((name, shape.to_vec()));
    let t = "token_rep_layer.bert_layer.model";
    add(
        format!("{t}.embeddings.tok_embeddings.weight"),
        &[VOCAB, TEXT_HIDDEN],
    );
    add(format!("{t}.embeddings.norm.weight"), &[TEXT_HIDDEN]);
    add(format!("{t}.final_norm.weight"), &[TEXT_HIDDEN]);
    for i in 0..TEXT_LAYERS {
        let l = format!("{t}.layers.{i}");
        if i > 0 {
            add(format!("{l}.attn_norm.weight"), &[TEXT_HIDDEN]);
        }
        add(
            format!("{l}.attn.Wqkv.weight"),
            &[3 * TEXT_HIDDEN, TEXT_HIDDEN],
        );
        add(format!("{l}.attn.Wo.weight"), &[TEXT_HIDDEN, TEXT_HIDDEN]);
        add(format!("{l}.mlp_norm.weight"), &[TEXT_HIDDEN]);
        add(format!("{l}.mlp.Wi.weight"), &[2 * TEXT_INTER, TEXT_HIDDEN]);
        add(format!("{l}.mlp.Wo.weight"), &[TEXT_HIDDEN, TEXT_INTER]);
    }
    let b = "token_rep_layer.labels_encoder.model";
    add(
        format!("{b}.embeddings.word_embeddings.weight"),
        &[VOCAB, LABEL_HIDDEN],
    );
    add(
        format!("{b}.embeddings.position_embeddings.weight"),
        &[LABEL_POSITIONS, LABEL_HIDDEN],
    );
    add(
        format!("{b}.embeddings.token_type_embeddings.weight"),
        &[2, LABEL_HIDDEN],
    );
    add(format!("{b}.embeddings.LayerNorm.weight"), &[LABEL_HIDDEN]);
    add(format!("{b}.embeddings.LayerNorm.bias"), &[LABEL_HIDDEN]);
    let l = format!("{b}.encoder.layer.0");
    for (name, out, inp) in [
        ("attention.self.query", LABEL_HIDDEN, LABEL_HIDDEN),
        ("attention.self.key", LABEL_HIDDEN, LABEL_HIDDEN),
        ("attention.self.value", LABEL_HIDDEN, LABEL_HIDDEN),
        ("attention.output.dense", LABEL_HIDDEN, LABEL_HIDDEN),
        ("intermediate.dense", LABEL_INTER, LABEL_HIDDEN),
        ("output.dense", LABEL_HIDDEN, LABEL_INTER),
    ] {
        add(format!("{l}.{name}.weight"), &[out, inp]);
        add(format!("{l}.{name}.bias"), &[out]);
    }
    for n in ["attention.output.LayerNorm", "output.LayerNorm"] {
        add(format!("{l}.{n}.weight"), &[LABEL_HIDDEN]);
        add(format!("{l}.{n}.bias"), &[LABEL_HIDDEN]);
    }
    for (name, from) in [
        ("token_rep_layer.projection", TEXT_HIDDEN),
        ("token_rep_layer.labels_projection", LABEL_HIDDEN),
    ] {
        add(format!("{name}.weight"), &[HIDDEN, from]);
        add(format!("{name}.bias"), &[HIDDEN]);
    }
    // Present in the published checkpoints and unused by gliner 0.2.30's bi-encoder.
    let h = HIDDEN / 2;
    for sfx in ["", "_reverse"] {
        add(format!("rnn.lstm.weight_ih_l0{sfx}"), &[4 * h, HIDDEN]);
        add(format!("rnn.lstm.weight_hh_l0{sfx}"), &[4 * h, h]);
    }
    for (prefix, input) in [
        ("span_rep_layer.span_rep_layer.project_start", HIDDEN),
        ("span_rep_layer.span_rep_layer.project_end", HIDDEN),
        ("span_rep_layer.span_rep_layer.out_project", 2 * HIDDEN),
        ("prompt_rep_layer", HIDDEN),
    ] {
        add(format!("{prefix}.0.weight"), &[4 * HIDDEN, input]);
        add(format!("{prefix}.0.bias"), &[4 * HIDDEN]);
        add(format!("{prefix}.3.weight"), &[HIDDEN, 4 * HIDDEN]);
        add(format!("{prefix}.3.bias"), &[HIDDEN]);
    }
    let mut seed = 11u64;
    shapes
        .into_iter()
        .map(|(name, shape)| {
            let n = shape.iter().product();
            let mut v = values(&mut seed, n);
            if name.ends_with("norm.weight") || name.ends_with("LayerNorm.weight") {
                v.iter_mut().for_each(|x| *x += 1.0);
            }
            // Rounded through F16 so F32 and F16 checkpoints hold identical numbers.
            let t = Tensor::from_vec(v, shape, &Device::Cpu)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            (name, t)
        })
        .collect()
}

fn safetensors_bytes(tensors: &[(String, Tensor)]) -> Vec<u8> {
    safetensors::serialize(tensors.iter().map(|(n, t)| (n.as_str(), t)), None).unwrap()
}

fn model_with(config: &str, dtype: DType) -> Result<GLiNERBiCandle> {
    GLiNERBiCandle::from_assets(
        "tiny",
        config.as_bytes(),
        TOKENIZER.as_bytes(),
        TOKENIZER.as_bytes(),
        safetensors_bytes(&tiny_tensors(dtype)),
    )
}

fn tiny_model(dtype: DType) -> GLiNERBiCandle {
    model_with(&config(384), dtype).unwrap()
}

const TEXT: &str = "The vessel, the café, the west berth. The tide, the salt.";
const LABELS: &[&str] = &["person", "place", "vessel"];

fn words(text: &str) -> Vec<&str> {
    crate::backends::gliner_candle::prompt::split_words(text)
        .into_iter()
        .map(|r| &text[r])
        .collect()
}

#[test]
fn config_reads_bi_encoder_settings() {
    let cfg = BiConfig::parse(config(77).as_bytes()).unwrap();
    assert_eq!(
        (cfg.hidden_size, cfg.max_width, cfg.max_len),
        (HIDDEN, MAX_WIDTH, 77)
    );
    assert_eq!(cfg.labels_encoder.as_deref(), Some("tiny/labels"));
    assert!(cfg.encoder_config.is_some() && cfg.labels_encoder_config.is_some());
}

#[test]
fn words_map_to_their_first_subtoken() {
    let model = tiny_model(DType::F32);
    // [CLS] the west ber ##th [SEP]
    let (ids, positions) = model.tokenize_words(&["the", "west", "berth"]).unwrap();
    assert_eq!(ids, [2, 10, 7, 8, 9, 3]);
    assert_eq!(positions, [Some(1), Some(2), Some(3)]);
}

#[test]
fn tiny_model_scores_every_span_and_label() {
    let model = tiny_model(DType::F32);
    let labels = model.encode_labels(LABELS).unwrap();
    assert_eq!((labels.len(), labels.dim()), (3, HIDDEN));
    let w = words(TEXT);
    let probs = model.span_probabilities(&labels.matrix, &w).unwrap();
    assert_eq!(probs.len(), w.len() * MAX_WIDTH * LABELS.len());
    assert!(probs.iter().all(|p| p.is_finite() && *p > 0.0 && *p < 1.0));
    let (lo, hi) = probs
        .iter()
        .fold((1f32, 0f32), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    assert!(hi - lo > 0.1, "scores do not vary: {lo}..{hi}");
}

#[test]
fn f16_weights_compute_like_f32_weights() {
    let w = words(TEXT);
    let grid = |dtype| {
        let m = tiny_model(dtype);
        let l = m.encode_labels(LABELS).unwrap();
        m.span_probabilities(&l.matrix, &w).unwrap()
    };
    let (a, b) = (grid(DType::F32), grid(DType::F16));
    let max = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(max < 1e-5, "F16 storage changed scores by {max}");
}

#[test]
fn labels_are_encoded_independently_of_each_other() {
    let model = tiny_model(DType::F32);
    // Different token counts, so the batched encoder pads the shorter labels.
    let labels = ["person", "west berth", "the vessel, the tide"];
    let all = model.encode_labels(&labels).unwrap().to_vec().unwrap();
    for (i, label) in labels.iter().enumerate() {
        let one = model.encode_labels(&[label]).unwrap().to_vec().unwrap();
        let row = &all[i * HIDDEN..(i + 1) * HIDDEN];
        let max = row
            .iter()
            .zip(&one)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(max < 1e-6, "{label}: {max}");
    }
}

#[test]
fn padded_label_batches_match_single_sequences() {
    let model = tiny_model(DType::F32);
    let seqs: [&[u32]; 3] = [&[2, 4, 3], &[2, 7, 8, 9, 3], &[2, 3]];
    let batch = model
        .label_encoder
        .mean_pooled(&seqs, &Device::Cpu)
        .unwrap();
    for (i, ids) in seqs.iter().enumerate() {
        let single = model
            .label_encoder
            .forward(ids, &Device::Cpu)
            .unwrap()
            .mean(0)
            .unwrap();
        let row = batch.get(i).unwrap();
        let max = (row - single)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max < 1e-5, "row {i}: {max}");
    }
}

#[test]
fn precomputed_and_cached_labels_give_the_same_entities() {
    let model = tiny_model(DType::F32);
    let labels = model.encode_labels(LABELS).unwrap();
    let key = |v: Vec<Entity>| -> Vec<(usize, usize, String, String)> {
        v.into_iter()
            .map(|e| {
                (
                    e.start(),
                    e.end(),
                    e.entity_type.as_label().to_string(),
                    format!("{:.6}", e.confidence),
                )
            })
            .collect()
    };
    let pre = key(model
        .extract_with_label_embeddings(TEXT, &labels, 0.0)
        .unwrap());
    let first = key(model.extract(TEXT, LABELS, 0.0).unwrap());
    let cached = key(model.extract(TEXT, LABELS, 0.0).unwrap());
    assert!(!pre.is_empty());
    assert_eq!(pre, first);
    assert_eq!(pre, cached);
    // A different label list replaces the cached one.
    let other = model.extract(TEXT, &["salt"], 0.0).unwrap();
    assert!(other
        .iter()
        .all(|e| e.entity_type.as_label().eq_ignore_ascii_case("salt")));
    assert!(model.extract(TEXT, &[], 0.0).unwrap().is_empty());
    assert!(model
        .extract_with_label_embeddings(TEXT, &model.encode_labels(&[]).unwrap(), 0.0)
        .unwrap()
        .is_empty());
}

#[test]
fn entities_use_character_offsets_and_do_not_overlap() {
    let model = tiny_model(DType::F32);
    let entities = model.extract(TEXT, LABELS, 0.0).unwrap();
    assert!(!entities.is_empty());
    let chars: Vec<char> = TEXT.chars().collect();
    for e in &entities {
        let span: String = chars[e.start()..e.end()].iter().collect();
        assert_eq!(span, e.text);
    }
    let mut sorted: Vec<_> = entities.iter().map(|e| (e.start(), e.end())).collect();
    sorted.sort();
    assert!(sorted.windows(2).all(|w| w[0].1 <= w[1].0), "{sorted:?}");
}

#[test]
fn long_text_is_processed_in_windows() {
    let model = model_with(&config(4), DType::F32).unwrap();
    let entities = model.extract(TEXT, LABELS, 0.0).unwrap();
    let n = TEXT.chars().count();
    assert!(entities.iter().any(|e| e.start() > n / 2));
    // No entity crosses a four-word window boundary.
    let w = crate::backends::gliner_candle::prompt::split_words(TEXT);
    let starts: Vec<usize> = w.chunks(4).map(|c| c[0].start).collect();
    let conv = crate::offset::SpanConverter::new(TEXT);
    for e in &entities {
        for &s in &starts[1..] {
            let s = conv.byte_to_char(s);
            assert!(!(e.start() < s && e.end() > s), "{e:?} crosses {s}");
        }
    }
}

#[test]
fn local_layers_attend_within_their_window() {
    let tensors: HashMap<String, Tensor> = tiny_tensors(DType::F32).into_iter().collect();
    let weights = Weights::new(tensors);
    let root = weights.root();
    let vb = root.pp("token_rep_layer.bert_layer.model");
    let encode = |layer_types: &str, ids: &[u32]| -> Vec<f32> {
        let mut cfg = ModernBertConfig::from_weights(&vb).unwrap();
        let json: serde_json::Value = serde_json::from_str(&format!(
            r#"{{"num_attention_heads": 2, "local_attention": 4, "layer_types": {layer_types}}}"#
        ))
        .unwrap();
        cfg.apply_json(&json).unwrap();
        let m = ModernBert::load(&vb, cfg).unwrap();
        m.forward(ids, &Device::Cpu)
            .unwrap()
            .narrow(0, 0, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    };
    let a = [2, 4, 5, 6, 7, 8, 9, 10, 11, 3];
    let mut b = a;
    b[7] = 14; // five or more positions from token 0
    let diff = |x: Vec<f32>, y: Vec<f32>| {
        x.iter()
            .zip(&y)
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max)
    };
    // Two local layers with a half-window of 2 see at most 4 positions away.
    let local = r#"["sliding_attention", "sliding_attention"]"#;
    assert!(diff(encode(local, &a), encode(local, &b)) < 1e-6);
    let global = r#"["full_attention", "full_attention"]"#;
    assert!(diff(encode(global, &a), encode(global, &b)) > 1e-4);
}

#[test]
fn layer_types_default_to_every_nth_layer_global() {
    let tensors: HashMap<String, Tensor> = tiny_tensors(DType::F32).into_iter().collect();
    let weights = Weights::new(tensors);
    let root = weights.root();
    let mut cfg =
        ModernBertConfig::from_weights(&root.pp("token_rep_layer.bert_layer.model")).unwrap();
    cfg.global_attn_every_n_layers = 3;
    let global: Vec<bool> = (0..7).map(|i| cfg.is_global(i)).collect();
    assert_eq!(global, [true, false, false, true, false, false, true]);
}

#[test]
fn unsupported_checkpoints_are_rejected() {
    let base: serde_json::Value = serde_json::from_str(&config(384)).unwrap();
    let with = |key: &str, value: serde_json::Value| {
        let mut v = base.clone();
        v[key] = value;
        v.to_string()
    };
    let cases = [
        (
            with("labels_encoder", serde_json::Value::Null),
            "uni-encoder",
        ),
        (with("span_mode", "token_level".into()), "span_mode"),
        (with("subtoken_pooling", "mean".into()), "pooling"),
        (with("post_fusion_schema", "l2l-l2t".into()), "post-fusion"),
        (with("fuse_layers", true.into()), "fused"),
    ];
    for (cfg, what) in cases {
        let err = model_with(&cfg, DType::F32).unwrap_err().to_string();
        assert!(!err.is_empty(), "{what}");
    }
    let mut no_heads = base.clone();
    no_heads["labels_encoder_config"] = serde_json::json!({"model_type": "bert"});
    let err = model_with(&no_heads.to_string(), DType::F32)
        .unwrap_err()
        .to_string();
    assert!(err.contains("num_attention_heads"), "{err}");
    let mut wrong_type = base;
    wrong_type["encoder_config"]["model_type"] = "deberta-v2".into();
    let err = model_with(&wrong_type.to_string(), DType::F32)
        .unwrap_err()
        .to_string();
    assert!(err.contains("ModernBERT"), "{err}");
}

#[test]
fn assets_reject_missing_or_mismatched_inputs() {
    let cfg = config(384);
    let weights = safetensors_bytes(&tiny_tensors(DType::F32));
    let load =
        |c: &[u8], t: &[u8], l: &[u8], w: Vec<u8>| GLiNERBiCandle::from_assets("tiny", c, t, l, w);
    let tok = TOKENIZER.as_bytes();
    assert!(load(b"", tok, tok, weights.clone()).is_err());
    assert!(load(cfg.as_bytes(), b"", tok, weights.clone()).is_err());
    assert!(load(cfg.as_bytes(), tok, b"", weights.clone()).is_err());
    assert!(load(cfg.as_bytes(), tok, tok, vec![]).is_err());
    assert!(load(b"[]", tok, tok, weights.clone()).is_err());
    // A uni-encoder layout has no ModernBERT text encoder.
    let uni: Vec<(String, Tensor)> = tiny_tensors(DType::F32)
        .into_iter()
        .filter(|(n, _)| !n.starts_with("token_rep_layer.bert_layer"))
        .collect();
    let err = load(cfg.as_bytes(), tok, tok, safetensors_bytes(&uni))
        .unwrap_err()
        .to_string();
    assert!(err.contains("ModernBERT"), "{err}");
    // Explicit encoder configs override the nested ones.
    let explicit = GLiNERBiCandle::from_assets_with_encoder_configs(
        "tiny",
        cfg.as_bytes(),
        Some(br#"{"model_type": "bert"}"#),
        None,
        tok,
        tok,
        weights,
    )
    .unwrap_err()
    .to_string();
    assert!(explicit.contains("ModernBERT"), "{explicit}");
}

#[test]
fn model_trait_reports_the_backend() {
    use crate::Model;
    let model = tiny_model(DType::F32);
    assert_eq!(model.name(), "GLiNER-Bi-Candle");
    assert!(model.is_available());
    assert!(model.as_zero_shot().is_some());
    assert!(model.extract_entities(TEXT, None).is_ok());
}
