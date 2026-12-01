//! GLiNER Bi Candle against reference scores for `knowledgator/gliner-bi-edge-v2.0`.
//!
//! The reference is an FP32 ONNX graph of the same checkpoint with the label encoder
//! inside (`kucukkanat/gliner-bi-edge-v2.0-onnx`, `onnx/model.onnx`, revision
//! 9778be9bb5bd1e92fc5eac10e42fe15d4c638020), run with ONNX Runtime and gliner 0.2.30
//! preprocessing: regex word splitter, words tokenized as pre-split input, labels
//! tokenized with `all-MiniLM-L6-v2`, greedy flat decoding at 0.5. Over every span and
//! label of this passage the Candle F32 probabilities differed from that graph by at
//! most 5e-7, and F16-stored weights by at most 2e-4.
//!
//! The test runs when weights are available locally and is skipped otherwise:
//!
//! - `GLINER_BI_CANDLE_MODEL_DIR`: a directory with `gliner_config.json`,
//!   `tokenizer.json`, the label tokenizer as `labels_tokenizer/tokenizer.json` or
//!   `labels_tokenizer.json`, and `model.safetensors` or `model-f16.safetensors`; or
//! - a populated Hub cache for `knowledgator/gliner-bi-edge-v2.0` and
//!   `sentence-transformers/all-MiniLM-L6-v2`.
//!
//! Run: `GLINER_BI_CANDLE_MODEL_DIR=/path cargo test -p anno --no-default-features
//!       --features candle --test integration gliner_bi_candle`

use anno::backends::gliner_bi_candle::GLiNERBiCandle;

const TEXT: &str = "At low water the mail road runs across the salt. Iona Vale brought the \
Petrel in from Low Bell for the Brackwater Packet Company. She tied up at the west berth \
before noon, and the Kestrel waited for the tide.";

const LABELS: &[&str] = &["person", "vessel", "place", "organization"];

/// (char start, char end, text, label, ONNX FP32 probability)
const REFERENCE: &[(usize, usize, &str, &str, f64)] = &[
    (49, 58, "Iona Vale", "person", 0.62058),
    (71, 77, "Petrel", "vessel", 0.69781),
    (86, 94, "Low Bell", "place", 0.53466),
    (
        103,
        128,
        "Brackwater Packet Company",
        "organization",
        0.70180,
    ),
    (181, 188, "Kestrel", "vessel", 0.65260),
];

fn load() -> Option<GLiNERBiCandle> {
    if let Ok(dir) = std::env::var("GLINER_BI_CANDLE_MODEL_DIR") {
        let dir = std::path::Path::new(&dir);
        let read = |name: &str| std::fs::read(dir.join(name)).expect(name);
        let first = |names: &[&'static str]| -> &'static str {
            names
                .iter()
                .copied()
                .find(|n| dir.join(n).is_file())
                .unwrap_or_else(|| panic!("none of {names:?} in GLINER_BI_CANDLE_MODEL_DIR"))
        };
        let labels = first(&["labels_tokenizer/tokenizer.json", "labels_tokenizer.json"]);
        let weights = first(&["model.safetensors", "model-f16.safetensors"]);
        return Some(
            GLiNERBiCandle::from_assets(
                "gliner-bi-edge-v2.0",
                &read("gliner_config.json"),
                &read("tokenizer.json"),
                &read(labels),
                read(weights),
            )
            .expect("load from GLINER_BI_CANDLE_MODEL_DIR"),
        );
    }
    if GLiNERBiCandle::cached_assets_available(anno::models::GLINER_BI_CANDLE) {
        return Some(
            GLiNERBiCandle::from_pretrained(anno::models::GLINER_BI_CANDLE)
                .expect("load from the Hub cache"),
        );
    }
    eprintln!(
        "SKIP: set GLINER_BI_CANDLE_MODEL_DIR or cache {}",
        anno::models::GLINER_BI_CANDLE
    );
    None
}

fn check(entities: &[anno::Entity]) {
    let got: Vec<_> = entities
        .iter()
        .map(|e| (e.start(), e.end(), e.text.as_str(), f64::from(e.confidence)))
        .collect();
    assert_eq!(got.len(), REFERENCE.len(), "{got:?}");
    for (g, r) in got.iter().zip(REFERENCE) {
        assert_eq!((g.0, g.1, g.2), (r.0, r.1, r.2), "{got:?}");
        // F32 weights agree to about 1e-6; F16 weights to a few 1e-4.
        assert!(
            (g.3 - r.4).abs() < 1e-3,
            "{} scored {} vs {}",
            g.2,
            g.3,
            r.4
        );
    }
}

#[test]
fn gliner_bi_candle_matches_onnx_reference_scores() {
    let Some(model) = load() else { return };
    let entities = model.extract(TEXT, LABELS, 0.5).expect("extract");
    check(&entities);
    for (e, r) in entities.iter().zip(REFERENCE) {
        assert!(
            e.entity_type.as_label().eq_ignore_ascii_case(r.3)
                || matches!(
                    (r.3, e.entity_type.as_label()),
                    ("person", "PER") | ("place", "LOC") | ("organization", "ORG")
                ),
            "{} typed {}",
            e.text,
            e.entity_type.as_label()
        );
    }
    // Precomputed label embeddings give the same result.
    let labels = model.encode_labels(LABELS).expect("encode labels");
    check(
        &model
            .extract_with_label_embeddings(TEXT, &labels, 0.5)
            .expect("extract with label embeddings"),
    );
}
