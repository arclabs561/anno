//! GLiNER Candle against reference scores for a real checkpoint.
//!
//! The reference is `onnx-community/gliner_small-v2.1` (`onnx/model.onnx`, FP32) run with
//! ONNX Runtime and gliner 0.2.30 preprocessing (regex word splitter, `<<ENT>>` prompt,
//! greedy flat decoding at 0.5). It runs when weights are available locally and is skipped
//! otherwise:
//!
//! - `GLINER_CANDLE_MODEL_DIR`: a directory with `gliner_config.json`, `tokenizer.json`
//!   and `model.safetensors` (F32, F16 or BF16), or
//! - a populated Hub cache for `urchade/gliner_small-v2.1` (plus the tokenizer from
//!   `onnx-community/gliner_small-v2.1`).
//!
//! Run: `GLINER_CANDLE_MODEL_DIR=/path cargo test -p anno --no-default-features
//!       --features candle --test integration gliner_candle`

use anno::backends::gliner_candle::GLiNERCandle;

const TEXT: &str = "At low water the mail road runs across the salt. Iona Vale brought the \
Petrel in from Low Bell for the Brackwater Packet Company. She tied up at the west berth \
before noon, and the Kestrel waited for the tide.";

/// (char start, char end, text, ONNX FP32 probability)
const REFERENCE: &[(usize, usize, &str, f64)] = &[
    (71, 77, "Petrel", 0.95137),
    (86, 94, "Low Bell", 0.83512),
    (103, 128, "Brackwater Packet Company", 0.93916),
    (149, 159, "west berth", 0.69456),
    (181, 188, "Kestrel", 0.93740),
];

fn load() -> Option<GLiNERCandle> {
    if let Ok(dir) = std::env::var("GLINER_CANDLE_MODEL_DIR") {
        let dir = std::path::Path::new(&dir);
        let read = |name: &str| std::fs::read(dir.join(name)).expect(name);
        let weights = ["model.safetensors", "model-f16.safetensors"]
            .iter()
            .find(|n| dir.join(n).is_file())
            .expect("no model.safetensors in GLINER_CANDLE_MODEL_DIR");
        return Some(
            GLiNERCandle::from_assets(
                "gliner_small-v2.1",
                &read("gliner_config.json"),
                &read("tokenizer.json"),
                read(weights),
            )
            .expect("load from GLINER_CANDLE_MODEL_DIR"),
        );
    }
    if GLiNERCandle::cached_assets_available(anno::DEFAULT_GLINER_CANDLE_MODEL) {
        return Some(
            GLiNERCandle::from_pretrained(anno::DEFAULT_GLINER_CANDLE_MODEL)
                .expect("load from the Hub cache"),
        );
    }
    eprintln!(
        "SKIP: set GLINER_CANDLE_MODEL_DIR or cache {}",
        anno::DEFAULT_GLINER_CANDLE_MODEL
    );
    None
}

#[test]
fn gliner_candle_matches_onnx_reference_scores() {
    let Some(model) = load() else { return };
    let labels = ["person", "vessel", "place", "organization"];
    let entities = model.extract(TEXT, &labels, 0.5).expect("extract");
    let got: Vec<_> = entities
        .iter()
        .map(|e| (e.start(), e.end(), e.text.as_str(), f64::from(e.confidence)))
        .collect();
    assert_eq!(got.len(), REFERENCE.len(), "{got:?}");
    for (g, r) in got.iter().zip(REFERENCE) {
        assert_eq!((g.0, g.1, g.2), (r.0, r.1, r.2), "{got:?}");
        // F16 weights stay within a few 1e-4 of the FP32 reference.
        assert!(
            (g.3 - r.3).abs() < 2e-3,
            "{} scored {} vs {}",
            g.2,
            g.3,
            r.3
        );
    }
}
