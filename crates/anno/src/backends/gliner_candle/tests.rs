use super::*;

#[test]
fn test_stub_without_feature() {
    #[cfg(not(feature = "candle"))]
    {
        let result = GLiNERCandle::new("test");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("candle"));
    }
}

#[cfg(feature = "candle")]
mod candle_tests {
    use super::super::deberta::log_bucket_position;
    use super::super::layers::{BiLstm, Weights};
    use super::super::prompt::{build_prompt, candidates, greedy_flat, span_grid, split_words};
    use super::*;
    use crate::backends::inference::span::ScoredSpan;
    use std::collections::HashMap;

    /// WordPiece tokenizer with GLiNER's marker tokens and a `[CLS] $A [SEP]` template.
    const TOKENIZER: &str = r###"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "<<ENT>>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "<<SEP>>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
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
                "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "<<ENT>>": 4, "<<SEP>>": 5,
                "person": 6, "place": 7, "vessel": 8, "west": 9, "ber": 10, "##th": 11,
                "the": 12, ",": 13, ".": 14, "café": 15
            }
        }
    }"###;

    /// Tiny DeBERTa: width 8, two heads, two layers, four position buckets.
    const ENC_HIDDEN: usize = 8;
    const INTER: usize = 16;
    const VOCAB: usize = 16;
    const BUCKETS: usize = 4;
    const LAYERS: usize = 2;
    /// GLiNER width after the projection.
    const HIDDEN: usize = 6;

    const CONFIG: &str = r#"{
        "hidden_size": 6, "max_width": 3, "max_len": 384, "span_mode": "markerV0",
        "subtoken_pooling": "first", "model_name": "microsoft/deberta-v3-small",
        "encoder_config": {"model_type": "deberta-v2", "num_attention_heads": 2}
    }"#;

    fn tokenizer() -> Tokenizer {
        Tokenizer::from_bytes(TOKENIZER.as_bytes()).unwrap()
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

    /// Random GLiNER tensors with the checkpoint's names and shapes.
    fn tiny_tensors(dtype: DType) -> Vec<(String, Tensor)> {
        let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
        let mut add = |name: String, shape: &[usize]| shapes.push((name, shape.to_vec()));
        let e = "token_rep_layer.bert_layer.model";
        add(
            format!("{e}.embeddings.word_embeddings.weight"),
            &[VOCAB, ENC_HIDDEN],
        );
        for p in ["weight", "bias"] {
            add(format!("{e}.embeddings.LayerNorm.{p}"), &[ENC_HIDDEN]);
            add(format!("{e}.encoder.LayerNorm.{p}"), &[ENC_HIDDEN]);
        }
        add(
            format!("{e}.encoder.rel_embeddings.weight"),
            &[2 * BUCKETS, ENC_HIDDEN],
        );
        for i in 0..LAYERS {
            let l = format!("{e}.encoder.layer.{i}");
            for (name, out, inp) in [
                ("attention.self.query_proj", ENC_HIDDEN, ENC_HIDDEN),
                ("attention.self.key_proj", ENC_HIDDEN, ENC_HIDDEN),
                ("attention.self.value_proj", ENC_HIDDEN, ENC_HIDDEN),
                ("attention.output.dense", ENC_HIDDEN, ENC_HIDDEN),
                ("intermediate.dense", INTER, ENC_HIDDEN),
                ("output.dense", ENC_HIDDEN, INTER),
            ] {
                add(format!("{l}.{name}.weight"), &[out, inp]);
                add(format!("{l}.{name}.bias"), &[out]);
            }
            for n in ["attention.output.LayerNorm", "output.LayerNorm"] {
                add(format!("{l}.{n}.weight"), &[ENC_HIDDEN]);
                add(format!("{l}.{n}.bias"), &[ENC_HIDDEN]);
            }
        }
        add(
            "token_rep_layer.projection.weight".into(),
            &[HIDDEN, ENC_HIDDEN],
        );
        add("token_rep_layer.projection.bias".into(), &[HIDDEN]);
        let h = HIDDEN / 2;
        for sfx in ["", "_reverse"] {
            add(format!("rnn.lstm.weight_ih_l0{sfx}"), &[4 * h, HIDDEN]);
            add(format!("rnn.lstm.weight_hh_l0{sfx}"), &[4 * h, h]);
            add(format!("rnn.lstm.bias_ih_l0{sfx}"), &[4 * h]);
            add(format!("rnn.lstm.bias_hh_l0{sfx}"), &[4 * h]);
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
        let mut seed = 7u64;
        shapes
            .into_iter()
            .map(|(name, shape)| {
                let n = shape.iter().product();
                let mut v = values(&mut seed, n);
                if name.contains("LayerNorm.weight") {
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

    fn tiny_model(dtype: DType) -> GLiNERCandle {
        GLiNERCandle::from_assets(
            "tiny",
            CONFIG.as_bytes(),
            TOKENIZER.as_bytes(),
            safetensors_bytes(&tiny_tensors(dtype)),
        )
        .unwrap()
    }

    #[test]
    fn words_follow_the_gliner_splitter() {
        let text = "Brackwater Packet Co.'s west-berth_2, 3.5 km — naïve";
        let words: Vec<&str> = split_words(text).into_iter().map(|r| &text[r]).collect();
        assert_eq!(
            words,
            [
                "Brackwater",
                "Packet",
                "Co",
                ".",
                "'",
                "s",
                "west-berth_2",
                ",",
                "3",
                ".",
                "5",
                "km",
                "—",
                "naïve"
            ]
        );
        assert!(split_words(" \n\t ").is_empty());
    }

    #[test]
    fn prompt_marks_labels_and_first_subtokens() {
        let tok = tokenizer();
        let p = build_prompt(
            &tok,
            "<<ENT>>",
            "<<SEP>>",
            4,
            &["person", "place"],
            &["the", "west", "berth"],
        )
        .unwrap();
        // [CLS] <<ENT>> person <<ENT>> place <<SEP>> the west ber ##th [SEP]
        assert_eq!(p.ids, [2, 4, 6, 4, 7, 5, 12, 9, 10, 11, 3]);
        assert_eq!(p.label_positions, [1, 3]);
        assert_eq!(p.word_positions, [Some(6), Some(7), Some(8)]);
    }

    #[test]
    fn prompt_requires_marker_tokens() {
        let tok = tokenizer();
        let err = build_prompt(&tok, "<<LBL>>", "<<SEP>>", 4, &["person"], &["the"]).unwrap_err();
        assert!(err.to_string().contains("markers"), "{err}");
    }

    #[test]
    fn span_grid_pads_out_of_range_spans() {
        let (s, e) = span_grid(3, 2);
        assert_eq!(s, [0, 0, 1, 1, 2, 0]);
        assert_eq!(e, [0, 1, 1, 2, 2, 0]);
    }

    #[test]
    fn candidates_skip_padded_spans_and_apply_a_strict_threshold() {
        // 2 words, width 2, 1 label: (0,0) (0,1) (1,1) (pad)
        let probs = [0.9, 0.5, 0.7, 0.99];
        let c = candidates(&probs, 2, 2, 1, 0.5);
        let got: Vec<_> = c.iter().map(|s| (s.start_word, s.end_word)).collect();
        assert_eq!(got, [(0, 0), (1, 1)]);
    }

    #[test]
    fn greedy_decoding_keeps_best_non_overlapping_spans() {
        let span = |s, e, c, score| ScoredSpan {
            start_word: s,
            end_word: e,
            class_idx: c,
            score,
        };
        let kept = greedy_flat(vec![
            span(0, 1, 0, 0.6),
            span(1, 1, 1, 0.8),
            span(1, 1, 0, 0.7),
            span(3, 4, 0, 0.55),
            span(2, 2, 1, 0.51),
            span(4, 5, 1, 0.9),
        ]);
        let got: Vec<_> = kept
            .iter()
            .map(|s| (s.start_word, s.end_word, s.class_idx))
            .collect();
        assert_eq!(got, [(1, 1, 1), (2, 2, 1), (4, 5, 1)]);
    }

    #[test]
    fn log_buckets_match_the_reference_formula() {
        for rel in [-127, -1, 0, 1, 64, 128] {
            assert_eq!(log_bucket_position(rel, 256, 512), rel);
        }
        // Values from transformers' make_log_bucket_position(rel, 256, 512).
        assert_eq!(log_bucket_position(200, 256, 512), 169);
        assert_eq!(log_bucket_position(-200, 256, 512), -169);
        assert_eq!(log_bucket_position(500, 256, 512), 254);
        assert_eq!(log_bucket_position(1000, 256, 512), 317);
        assert_eq!(log_bucket_position(1000, -1, 512), 1000);
    }

    #[test]
    fn bilstm_matches_candle_lstm_in_both_directions() {
        use candle_nn::rnn::{Direction, LSTMConfig, RNN};
        let (input, hidden, len) = (5, 3, 4);
        let mut seed = 11u64;
        let mut map = HashMap::new();
        for sfx in ["", "_reverse"] {
            for (name, shape) in [
                (format!("weight_ih_l0{sfx}"), vec![4 * hidden, input]),
                (format!("weight_hh_l0{sfx}"), vec![4 * hidden, hidden]),
                (format!("bias_ih_l0{sfx}"), vec![4 * hidden]),
                (format!("bias_hh_l0{sfx}"), vec![4 * hidden]),
            ] {
                let n = shape.iter().product();
                let t = Tensor::from_vec(values(&mut seed, n), shape, &Device::Cpu).unwrap();
                map.insert(name, t);
            }
        }
        let x =
            Tensor::from_vec(values(&mut seed, len * input), (len, input), &Device::Cpu).unwrap();
        let ours = BiLstm::load(&Weights::new(map.clone()).root(), input, hidden)
            .unwrap()
            .forward(&x)
            .unwrap();

        let vb = candle_nn::VarBuilder::from_tensors(map, DType::F32, &Device::Cpu);
        let run = |direction, x: &Tensor| {
            let cfg = LSTMConfig {
                direction,
                ..LSTMConfig::default()
            };
            let lstm = candle_nn::rnn::lstm(input, hidden, cfg, vb.clone()).unwrap();
            let states = lstm.seq(&x.unsqueeze(0).unwrap()).unwrap();
            lstm.states_to_tensor(&states).unwrap().squeeze(0).unwrap()
        };
        let forward = run(Direction::Forward, &x);
        let rev_idx = Tensor::new(&[3u32, 2, 1, 0], &Device::Cpu).unwrap();
        let backward = run(Direction::Backward, &x.index_select(&rev_idx, 0).unwrap())
            .index_select(&rev_idx, 0)
            .unwrap();
        let expected = Tensor::cat(&[forward, backward], 1).unwrap();
        let diff = (ours - expected)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "max difference {diff}");
    }

    #[test]
    fn tiny_model_scores_every_span_and_label() {
        let model = tiny_model(DType::F32);
        let probs = model
            .span_probabilities(&["person", "place"], &["the", "west", "berth", "."])
            .unwrap();
        assert_eq!(probs.len(), 4 * 3 * 2);
        assert!(probs.iter().all(|p| (0.0..=1.0).contains(p)));
    }

    #[test]
    fn f16_weights_compute_like_f32_weights() {
        let labels = ["person", "place", "vessel"];
        let words = ["café", "west", "berth", ",", "the", "vessel"];
        let a = tiny_model(DType::F32)
            .span_probabilities(&labels, &words)
            .unwrap();
        let b = tiny_model(DType::F16)
            .span_probabilities(&labels, &words)
            .unwrap();
        let max = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(max < 1e-5, "max difference {max}");
    }

    #[test]
    fn entities_use_character_offsets_and_do_not_overlap() {
        let model = tiny_model(DType::F32);
        let text = "Café west berth, the vessel.";
        let entities = model.extract(text, &["person", "place"], 0.0).unwrap();
        assert!(!entities.is_empty());
        let chars: Vec<char> = text.chars().collect();
        for e in &entities {
            let slice: String = chars[e.start()..e.end()].iter().collect();
            assert_eq!(slice, e.text);
        }
        for pair in entities.windows(2) {
            assert!(pair[0].end() <= pair[1].start(), "{entities:?}");
        }
        assert!(model.extract(text, &[], 0.0).unwrap().is_empty());
        assert!(model.extract("  ", &["person"], 0.0).unwrap().is_empty());
    }

    #[test]
    fn long_text_is_processed_in_windows() {
        let config = CONFIG.replace("\"max_len\": 384", "\"max_len\": 4");
        let model = GLiNERCandle::from_assets(
            "tiny",
            config.as_bytes(),
            TOKENIZER.as_bytes(),
            safetensors_bytes(&tiny_tensors(DType::F32)),
        )
        .unwrap();
        let text = "the west berth . the west berth . the";
        let entities = model.extract(text, &["place"], 0.0).unwrap();
        // Spans never cross a 4-word window boundary.
        let words = split_words(text);
        for e in &entities {
            let first = words.iter().position(|r| r.start == e.start()).unwrap();
            let last = words.iter().position(|r| r.end == e.end()).unwrap();
            assert_eq!(first / 4, last / 4, "{e:?}");
        }
    }

    #[test]
    fn checkpoints_without_a_deberta_encoder_are_rejected() {
        let tensors: Vec<_> = tiny_tensors(DType::F32)
            .into_iter()
            .filter(|(n, _)| !n.contains("query_proj"))
            .collect();
        let err = GLiNERCandle::from_assets(
            "tiny",
            CONFIG.as_bytes(),
            TOKENIZER.as_bytes(),
            safetensors_bytes(&tensors),
        )
        .unwrap_err();
        assert!(err.to_string().contains("DeBERTa"), "{err}");
    }

    #[test]
    fn unsupported_span_modes_are_rejected() {
        let config = CONFIG.replace("markerV0", "token_level");
        let err = GLiNERCandle::from_assets(
            "tiny",
            config.as_bytes(),
            TOKENIZER.as_bytes(),
            safetensors_bytes(&tiny_tensors(DType::F32)),
        )
        .unwrap_err();
        assert!(err.to_string().contains("markerV0"), "{err}");
    }

    #[test]
    fn encoder_heads_come_from_the_encoder_config() {
        let config = r#"{"hidden_size": 6, "max_width": 3}"#;
        let weights = safetensors_bytes(&tiny_tensors(DType::F32));
        let err = GLiNERCandle::from_assets(
            "tiny",
            config.as_bytes(),
            TOKENIZER.as_bytes(),
            weights.clone(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("num_attention_heads"), "{err}");
        GLiNERCandle::from_assets_with_encoder_config(
            "tiny",
            config.as_bytes(),
            Some(br#"{"model_type": "deberta-v2", "num_attention_heads": 2}"#),
            TOKENIZER.as_bytes(),
            weights,
        )
        .unwrap();
    }

    const MINIMAL_CONFIG: &[u8] = br#"{"hidden_size": 6}"#;

    fn empty_safetensors() -> Vec<u8> {
        // An eight-byte little-endian header length followed by an empty JSON map.
        let mut bytes = Vec::from(2_u64.to_le_bytes());
        bytes.extend_from_slice(b"{}");
        bytes
    }

    #[test]
    fn candle_assets_reject_missing_inputs() {
        let missing_config =
            GLiNERCandle::from_assets("fixture", &[], TOKENIZER.as_bytes(), empty_safetensors())
                .unwrap_err();
        assert!(missing_config.to_string().contains("config asset is empty"));

        let missing_tokenizer =
            GLiNERCandle::from_assets("fixture", MINIMAL_CONFIG, &[], empty_safetensors())
                .unwrap_err();
        assert!(missing_tokenizer
            .to_string()
            .contains("tokenizer asset is empty"));

        let missing_weights =
            GLiNERCandle::from_assets("fixture", MINIMAL_CONFIG, TOKENIZER.as_bytes(), Vec::new())
                .unwrap_err();
        assert!(missing_weights
            .to_string()
            .contains("weights asset is empty"));
    }

    #[test]
    fn candle_assets_reject_malformed_inputs() {
        let malformed_tokenizer =
            GLiNERCandle::from_assets("fixture", MINIMAL_CONFIG, b"not json", empty_safetensors())
                .unwrap_err();
        assert!(malformed_tokenizer.to_string().contains("tokenizer:"));

        let malformed_weights =
            GLiNERCandle::from_assets("fixture", MINIMAL_CONFIG, TOKENIZER.as_bytes(), vec![0])
                .unwrap_err();
        assert!(malformed_weights.to_string().contains("safetensors:"));

        let malformed_config = GLiNERCandle::from_assets(
            "fixture",
            b"not json",
            TOKENIZER.as_bytes(),
            empty_safetensors(),
        )
        .unwrap_err();
        assert!(malformed_config.to_string().contains("config JSON:"));
    }

    #[test]
    fn labels_map_to_core_entity_types() {
        assert_eq!(GLiNERCandle::map_label("person"), EntityType::Person);
        assert_eq!(GLiNERCandle::map_label("PER"), EntityType::Person);
        assert_eq!(
            GLiNERCandle::map_label("organization"),
            EntityType::Organization
        );
        assert_eq!(GLiNERCandle::map_label("place"), EntityType::Location);
        assert_eq!(GLiNERCandle::map_label("GPE"), EntityType::Location);
        assert_eq!(GLiNERCandle::map_label("money"), EntityType::Money);
        assert!(matches!(
            GLiNERCandle::map_label("vessel"),
            EntityType::Custom { .. }
        ));
    }
}
