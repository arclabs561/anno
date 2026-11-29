use super::*;
use serde_json::{json, Value};
use std::io::Write;

fn artifact(checkpoint: &str) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(checkpoint.as_bytes()).unwrap();
    file
}

fn load(value: &Value) -> Result<CrfNER> {
    let file = artifact(&value.to_string());
    CrfNER::with_weights(file.path().to_str().unwrap())
}

fn fitted(labels: Value, weights: Value) -> Value {
    json!({"format": "anno-crf-v2", "tokenization": "word_punct", "labels": labels, "weights": weights})
}

#[test]
fn extraction_preserves_a_decoded_initial_across_tokenizers() {
    // Force a continuous name so that only the source-based boundary guard
    // can change its endpoints. The second name starts across a real stop.
    for tokenizer in ["whitespace", "word_punct", "word_punct_han"] {
        let mut checkpoint = fitted(json!(["I-PER"]), json!({"bias:I-PER": 1.0}));
        checkpoint["tokenization"] = json!(tokenizer);
        let model = load(&checkpoint).unwrap();
        let text = "Mira A. Noor. Next";
        let entities = model.extract_entities(text, None).unwrap();
        assert_eq!(entities.len(), 1, "{tokenizer}");
        assert_eq!(
            (
                entities[0].text.as_str(),
                entities[0].start(),
                entities[0].end()
            ),
            ("Mira A. Noor", 0, 12),
            "{tokenizer}"
        );
    }
}

#[test]
fn fitted_projection_recovers_unpaired_inside_tags_without_retagging() {
    // CRFsuite L-BFGS fit on this sequence with word.lower features, c1=0, c2=0.1.
    // These raw labels are also the reference tagger's predictions.
    let file = artifact(include_str!("fitted_bio_recovery.json"));
    let fitted = CrfNER::from_file(file.path()).unwrap();
    let text = "Lima Sur 🙂 Lima Ada Lima Sur";
    let tokens: Vec<_> = text.split_whitespace().collect();
    let tags = fitted.tag_tokens(&tokens);
    assert_eq!(
        tags,
        ["I-LOC", "I-LOC", "O", "I-LOC", "B-PER", "I-LOC", "I-LOC"]
    );
    assert_eq!(
        fitted.supported_types(),
        [EntityType::Location, EntityType::Person]
    );
    let actual = fitted.extract_entities(text, None).unwrap();
    assert_eq!(
        actual
            .iter()
            .map(|e| (e.text.as_str(), &e.entity_type, e.start(), e.end()))
            .collect::<Vec<_>>(),
        [
            ("Lima Sur", &EntityType::Location, 0, 8),
            ("Lima", &EntityType::Location, 11, 15),
            ("Ada", &EntityType::Person, 16, 19),
            ("Lima Sur", &EntityType::Location, 20, 28),
        ]
    );
    let legacy = load(&json!({"bias:O": 0.0}))
        .unwrap()
        .labels_to_entities(text, &tokens, &tags);
    assert_eq!(legacy.len(), 1);
    assert_eq!(
        (legacy[0].text.as_str(), &legacy[0].entity_type),
        ("Ada Lima Sur", &EntityType::Person)
    );
}

#[test]
fn fitted_float_literals_keep_all_binary64_bits() {
    // The fast serde_json parser rounds this coefficient one ULP away.
    let checkpoint = r#"{"format":"anno-crf-v2","tokenization":"whitespace","labels":["O"],"weights":{"bias:O":-1.4605948754167575}}"#;
    let file = artifact(checkpoint);
    let weights = CrfNER::load_weights(file.path().to_str().unwrap()).unwrap();
    assert_eq!(weights["bias:O"].to_bits(), 13832628790564088885);
}

#[test]
fn fitted_round_trip_uses_ordered_labels_scores_and_actual_supported_types() {
    let checkpoint = fitted(
        json!(["B-DATE", "O", "B-PER"]),
        json!({"word.lower=ana:B-PER":0.25}),
    );
    let model = load(&checkpoint).unwrap();
    assert_eq!(
        model.supported_types(),
        [EntityType::Date, EntityType::Person]
    );
    assert_eq!(
        model.tag_text("Ana!"),
        [("Ana", "B-PER".into()), ("!", "B-DATE".into())]
    );
    assert!(model.version().starts_with("anno-crf-v2;sha256="));
    assert!(model.version().ends_with("tokenization=word_punct"));
    let preds = model.extract_entities("Ana!", None).unwrap();
    assert_eq!(
        (preds[0].start(), preds[0].end(), &preds[0].entity_type),
        (0, 3, &EntityType::Person)
    );
    assert_eq!(&preds[1].entity_type, &EntityType::Date);
    let file = artifact(&checkpoint.to_string());
    assert_eq!(
        CrfNER::load_weights(file.path().to_str().unwrap()).unwrap()["word.lower=ana:B-PER"],
        0.25
    );
}

#[test]
fn fitted_keeps_label_order_at_ties_and_never_predicts_an_untrained_state() {
    for first in ["O", "B-PER", "I-LOC"] {
        let model = load(&fitted(json!([first]), json!({}))).unwrap();
        assert_eq!(model.tag_tokens(&["a", "b"]), [first, first]);
    }
    let model = load(&fitted(
        json!(["B-ORG", "O"]),
        json!({"bias:B-ORG":-2.0,"bias:O":-2.0}),
    ))
    .unwrap();
    assert_eq!(model.tag_tokens(&["a", "b"]), ["B-ORG", "B-ORG"]);
    assert!(model.tag_tokens(&[]).is_empty());
}

#[test]
fn historical_formats_keep_charset_prior_and_full_label_inventory() {
    let weights = json!({"word.isupper=True:B-PER":1.0,"word.lower=ana:B-PER":0.25});
    let model = load(&weights).unwrap();
    assert_eq!(model.tag_tokens(&["Ana", "A-1"]), ["O", "O"]);
    assert_eq!(model.supported_types().len(), 4);
    assert!(model.version().starts_with("sha256:"));
    let fitted = load(&fitted(json!(["O", "B-PER"]), weights)).unwrap();
    assert_eq!(fitted.tag_tokens(&["Ana", "A-1"]), ["B-PER", "B-PER"]);
}

#[test]
fn reject_invalid_inventory_or_weights() {
    for labels in [
        json!([]),
        json!(["O", "O"]),
        json!(["B-"]),
        json!(["PER"]),
        json!(["B-A B"]),
        json!(["B-A:B"]),
        json!(["B-X->Y"]),
    ] {
        assert!(load(&fitted(labels, json!({}))).is_err());
    }
    for weights in [
        json!({"bias:B-OTHER":0}),
        json!({"trans:O->B-PER":0}),
        json!({"bias":1}),
    ] {
        assert!(load(&fitted(json!(["O"]), weights)).is_err());
    }
    for value in ["1e400", "NaN", "-Infinity"] {
        let data = format!(
            r#"{{"format":"anno-crf-v2","labels":["O"],"tokenization":"whitespace","weights":{{"bias:O":{value}}}}}"#
        );
        let file = artifact(&data);
        assert!(CrfNER::with_weights(file.path().to_str().unwrap()).is_err());
    }
    let mut v2 = fitted(json!(["O"]), json!({}));
    v2.as_object_mut().unwrap().remove("tokenization");
    assert!(load(&v2).is_err());
}

#[test]
fn unicode_features_match_the_trainer_at_current_and_neighbor_positions() {
    // Python word2features/word_shape, in the order shape, digit, title, upper.
    let cases = [
        ("", "", false, false, false),
        ("٣۳३", "0", true, false, false),
        ("²₉", "0", true, false, false),
        ("½", "½", false, false, false),
        ("Ⅹ", "X", false, true, true),
        ("ǅuro", "ǅx", false, true, false),
        ("O’Neill", "X’Xx", false, true, false),
        ("2A", "0X", false, true, true),
        ("A-B", "X-X", false, true, true),
        ("a-B", "x-X", false, false, false),
        ("A\u{301}b", "X\u{301}x", false, false, false),
        ("ԱԲ9", "X0", false, false, true),
        ("四", "四", false, false, false),
    ];
    let model = load(&fitted(json!(["O"]), json!({}))).unwrap();
    let bool_text = |flag| if flag { "True" } else { "False" };
    for (word, shape, digit, title, upper) in cases {
        let tokens = ["outside", word, "outside"];
        for (position, prefix) in [(0, "+1:"), (1, ""), (2, "-1:")] {
            let features = model.extract_features(&tokens, position);
            for (name, expected) in [
                ("shape", shape),
                ("istitle", bool_text(title)),
                ("isupper", bool_text(upper)),
            ] {
                let key = format!("{prefix}word.{name}={expected}");
                assert!(features.contains(&key), "{word:?}: missing {key}");
            }
            if position == 1 {
                assert!(features.contains(&format!("word.isdigit={}", bool_text(digit))));
            }
        }
    }
}

proptest::proptest! {
    #[test]
    fn uncased_separators_start_a_new_title_segment(
        first in "[A-Z][a-z]{1,5}",
        second in "[A-Z][a-z]{1,5}",
        separator in proptest::sample::select(vec!["’", "-", "_", "٣", "²", "\u{301}"]),
    ) {
        let model = load(&fitted(json!(["O"]), json!({}))).unwrap();
        let title = format!("{first}{separator}{second}");
        let broken = format!("{first}{separator}{}", second.to_lowercase());
        let upper = title.to_uppercase();
        for (word, expected_title, expected_upper) in [
            (title.as_str(), "True", "False"),
            (broken.as_str(), "False", "False"),
            (upper.as_str(), "False", "True"),
        ] {
            let features = model.extract_features(&[word], 0);
            proptest::prop_assert!(features.contains(&format!("word.istitle={}", expected_title)), "word {:?}", word);
            proptest::prop_assert!(features.contains(&format!("word.isupper={}", expected_upper)), "word {:?}", word);
        }
    }
}

#[test]
fn legacy_feature_encoding_preserves_checkpoint_predictions() {
    let model = load(&json!({})).unwrap();
    let tokens = ["O’Neill", "٣", "A-B"];
    let middle = model.extract_features(&tokens, 1);
    for feature in [
        "word.isdigit=False",
        "word.shape=٣",
        "-1:word.istitle=False",
        "+1:word.isupper=False",
    ] {
        assert!(middle.iter().any(|key| key == feature), "{feature}");
    }
}

proptest::proptest! {
    #[test]
    fn fitted_decoder_agrees_with_all_paths_including_ordered_ties(
        coeffs in proptest::array::uniform8(-3i8..=3),
        tokens in proptest::collection::vec(proptest::sample::select(vec!["a", "b"]), 1..7),
        swap_order in proptest::bool::ANY,
    ) {
        let labels = if swap_order { ["B-PER", "O"] } else { ["O", "B-PER"] };
        let mut weights = HashMap::new();
        for (j, tag) in labels.iter().enumerate() {
            for (k, word) in ["a", "b"].iter().enumerate() {
                weights.insert(format!("word.lower={word}:{tag}"), coeffs[2*j+k]);
            }
            for (k, next) in labels.iter().enumerate() {
                weights.insert(format!("trans:{tag}->{next}"), coeffs[4+2*j+k]);
            }
        }
        let model = load(&fitted(json!(labels), json!(weights))).unwrap();
        // With increasing masks, the earliest tied path has the lowest final
        // label index, then the lowest predecessor index, recursively.
        let mut top = i32::MIN;
        let mut best = Vec::new();
        for mask in 0usize..(1 << tokens.len()) {
            let path: Vec<_> = (0..tokens.len()).map(|i| (mask >> i) & 1).collect();
            let mut score = 0;
            for (i, (tag, word)) in path.iter().zip(&tokens).enumerate() {
                score += i32::from(coeffs[2*tag + usize::from(*word == "b")]);
                if i > 0 {
                    score += i32::from(coeffs[4 + 2*path[i-1] + tag]);
                }
            }
            if score > top {
                top = score;
                best = path.into_iter().map(|j| labels[j]).collect();
            }
        }
        proptest::prop_assert_eq!(model.tag_tokens(&tokens), best);
    }
}

#[test]
fn exported_crfsuite_model_matches_all_synthetic_tagger_paths() {
    // Generated by fit_synthetic in scripts/test_crf_fitted_export.py. CRFsuite
    // supplied each reference tag, including decisions on unknown tokens.
    #[derive(serde::Deserialize)]
    struct Fixture<'a> {
        #[serde(borrow)]
        checkpoint: &'a serde_json::value::RawValue,
        org_labels: &'a str,
    }
    let fixture: Fixture<'_> = serde_json::from_str(include_str!("fitted_synthetic.json")).unwrap();
    let file = artifact(fixture.checkpoint.get());
    let model = CrfNER::with_weights(file.path().to_str().unwrap()).unwrap();
    let mut expected = fixture.org_labels.bytes();
    let words = ["a", "b", "unknown"];
    for length in 1..=4 {
        for index in 0..3usize.pow(length) {
            let tokens: Vec<_> = (0..length)
                .rev()
                .map(|p| words[index / 3usize.pow(p) % 3])
                .collect();
            for tag in model.tag_tokens(&tokens) {
                let reference = match expected.next() {
                    Some(b'1') => "B-ORG",
                    Some(b'0') => "O",
                    _ => panic!("incomplete synthetic reference"),
                };
                assert_eq!(tag, reference, "tokens: {tokens:?}");
            }
        }
    }
    assert!(expected.next().is_none());
}
