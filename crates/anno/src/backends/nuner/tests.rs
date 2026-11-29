use super::*;

#[test]
fn test_nuner_creation() {
    let ner = NuNER::new();
    assert_eq!(ner.model_id(), "numind/NuNER_Zero");
    assert!((ner.threshold() - 0.5).abs() < f64::EPSILON);
}

#[test]
fn test_nuner_with_custom_model() {
    let ner = NuNER::with_model("custom/model")
        .with_threshold(0.7)
        .with_labels(vec!["technology".to_string()]);

    assert_eq!(ner.model_id(), "custom/model");
    assert!((ner.threshold() - 0.7).abs() < f64::EPSILON);
    assert_eq!(ner.default_labels.len(), 1);
    assert_eq!(ner.max_input_chars(), super::MAX_INPUT_CHARS_512);
}

#[test]
fn test_nuner_4k_creation() {
    let ner = NuNER::new_4k();
    assert_eq!(ner.model_id(), "numind/NuNER_Zero-4k");
    assert_eq!(ner.max_input_chars(), super::MAX_INPUT_CHARS_4K);
}

#[test]
fn test_nuner_with_model_auto_detects_4k() {
    let ner = NuNER::with_model("numind/NuNER_Zero-4k");
    assert_eq!(ner.max_input_chars(), super::MAX_INPUT_CHARS_4K);

    let ner = NuNER::with_model("some-user/custom-nuner-4k-onnx");
    assert_eq!(ner.max_input_chars(), super::MAX_INPUT_CHARS_4K);

    let ner = NuNER::with_model("numind/NuNER_Zero");
    assert_eq!(ner.max_input_chars(), super::MAX_INPUT_CHARS_512);
}

proptest::proptest! {
    #[test]
    fn configured_context_ignores_ancestor_names(parent in "[a-zA-Z0-9_-]{1,32}") {
        for separator in ["/", "\\"] {
            for (name, limit) in [
                ("NuNER_Zero", super::MAX_INPUT_CHARS_512),
                ("custom-NuNER-4K-onnx", super::MAX_INPUT_CHARS_4K),
            ] {
                let nested = format!("cache-4k{separator}{parent}{separator}{name}");
                let equivalent = format!("{nested}{separator}old-4k{separator}child{separator}..{separator}..");
                proptest::prop_assert_eq!(NuNER::with_model(nested).max_input_chars(), limit);
                proptest::prop_assert_eq!(NuNER::with_model(equivalent).max_input_chars(), limit);
                let hub_id = format!("{parent}-4K/{name}");
                proptest::prop_assert_eq!(NuNER::with_model(hub_id).max_input_chars(), limit);
            }
        }
    }
}

#[cfg(feature = "onnx-local")]
#[test]
fn loaded_export_uses_its_encoder_and_ignores_ancestor_names() {
    let root = tempfile::tempdir().unwrap();
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/bughunt7_data/hf_home/hub/models--bh7--gliner-span/snapshots/fixture");
    for (relative, encoder, expected) in [
        ("ordinary/stock", None, super::MAX_INPUT_CHARS_512),
        ("old-4k-job/stock", None, super::MAX_INPUT_CHARS_512),
        ("ordinary/exported-4K", None, super::MAX_INPUT_CHARS_4K),
        (
            "exports/legacy-4K/inner/..",
            None,
            super::MAX_INPUT_CHARS_4K,
        ),
        (
            "ordinary/stock",
            Some("allenai/longformer-large-4096"),
            super::MAX_INPUT_CHARS_4K,
        ),
        (
            "old-4k-job/stock",
            Some("allenai/longformer-large-4096"),
            super::MAX_INPUT_CHARS_4K,
        ),
        (
            "ordinary/exported-4K",
            Some("microsoft/deberta-v3-large"),
            super::MAX_INPUT_CHARS_512,
        ),
    ] {
        let export = root.path().join(relative);
        std::fs::create_dir_all(&export).unwrap();
        std::fs::copy(fixture.join("onnx/model.onnx"), export.join("model.onnx")).unwrap();
        std::fs::copy(
            fixture.join("tokenizer.json"),
            export.join("tokenizer.json"),
        )
        .unwrap();
        let metadata = serde_json::json!({"max_width": 12, "model_name": encoder});
        std::fs::write(export.join("gliner_config.json"), metadata.to_string()).unwrap();
        let model = NuNER::from_pretrained(export.to_str().unwrap()).unwrap();
        assert_eq!(
            model.max_input_chars(),
            expected,
            "{relative} with {encoder:?}"
        );
    }
    #[cfg(unix)]
    {
        // Resolving the symlink before `..` reaches the 4k export, while
        // lexical cancellation alone would select the ordinary directory.
        let alias = root.path().join("ordinary/alias");
        std::os::unix::fs::symlink(root.path().join("exports/legacy-4K/inner"), &alias).unwrap();
        let model = NuNER::from_pretrained(alias.join("..").to_str().unwrap()).unwrap();
        assert_eq!(model.max_input_chars(), super::MAX_INPUT_CHARS_4K);
    }
}

#[test]
fn test_label_mapping() {
    assert_eq!(
        NuNER::map_label_to_entity_type("person"),
        EntityType::Person
    );
    assert_eq!(NuNER::map_label_to_entity_type("PER"), EntityType::Person);
    assert_eq!(
        NuNER::map_label_to_entity_type("organization"),
        EntityType::Organization
    );
    assert_eq!(
        NuNER::map_label_to_entity_type("custom"),
        EntityType::custom("custom", EntityCategory::Misc)
    );
}

#[test]
fn test_supported_types() {
    let ner = NuNER::new();
    let types = ner.supported_types();
    assert!(types.contains(&EntityType::Person));
    assert!(types.contains(&EntityType::Organization));
    assert!(types.contains(&EntityType::Location));
}

#[test]
fn test_empty_input() {
    let ner = NuNER::new();
    let entities = ner.extract_entities("", None).unwrap();
    assert!(entities.is_empty());
}

#[test]
fn test_not_available_without_model() {
    let ner = NuNER::new();
    assert!(!ner.is_available());
}

#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_converts_byte_offsets_to_char_offsets() {
    let ner = NuNER::new();
    let text = "北京 Beijing";
    let word_positions = vec![(0usize, 6usize), (7usize, 14usize)]; // byte offsets
    let entity_types = ["loc"];
    let span_converter = crate::offset::SpanConverter::new(text);

    // Select the second word ("Beijing"): start_word=1, end_word=2 (exclusive)
    let e = ner
        .create_entity(
            text,
            &span_converter,
            &word_positions,
            1,
            2,
            0,
            0.9,
            &entity_types,
        )
        .expect("expected entity");

    assert_eq!(e.text, "Beijing");
    assert_eq!(
        (e.start(), e.end()),
        (3, 10),
        "expected char offsets for Beijing"
    );
}

#[test]
fn test_nuner_threshold_clamping() {
    let ner = NuNER::new().with_threshold(1.5);
    assert!(
        (ner.threshold() - 1.0).abs() < f64::EPSILON,
        "threshold should be clamped to 1.0"
    );

    let ner = NuNER::new().with_threshold(-0.5);
    assert!(
        ner.threshold().abs() < f64::EPSILON,
        "threshold should be clamped to 0.0"
    );
}

#[test]
fn test_nuner_with_labels_replaces() {
    let ner = NuNER::new().with_labels(vec!["custom_type".to_string()]);
    assert_eq!(ner.default_labels.len(), 1);
    assert_eq!(ner.default_labels[0], "custom_type");
}

#[test]
fn test_label_mapping_aliases() {
    // Test all documented aliases
    assert_eq!(NuNER::map_label_to_entity_type("per"), EntityType::Person);
    assert_eq!(
        NuNER::map_label_to_entity_type("PERSON"),
        EntityType::Person
    );
    assert_eq!(
        NuNER::map_label_to_entity_type("org"),
        EntityType::Organization
    );
    assert_eq!(
        NuNER::map_label_to_entity_type("company"),
        EntityType::Organization
    );
    assert_eq!(NuNER::map_label_to_entity_type("loc"), EntityType::Location);
    assert_eq!(
        NuNER::map_label_to_entity_type("place"),
        EntityType::Location
    );
    assert_eq!(NuNER::map_label_to_entity_type("gpe"), EntityType::Location);
    assert_eq!(NuNER::map_label_to_entity_type("date"), EntityType::Date);
    assert_eq!(NuNER::map_label_to_entity_type("money"), EntityType::Money);
    assert_eq!(
        NuNER::map_label_to_entity_type("currency"),
        EntityType::Money
    );
    assert_eq!(
        NuNER::map_label_to_entity_type("percent"),
        EntityType::Percent
    );
    assert_eq!(NuNER::map_label_to_entity_type("time"), EntityType::Time);
}

#[test]
fn test_label_mapping_unknown() {
    let et = NuNER::map_label_to_entity_type("vehicle");
    assert!(matches!(et, EntityType::Custom { .. }));
}

#[test]
fn test_nuner_model_metadata() {
    let ner = NuNER::new();
    assert_eq!(ner.name(), "nuner");
    assert!(!ner.description().is_empty());
    assert!(!ner.version().is_empty());
}

#[test]
fn test_nuner_capabilities() {
    let ner = NuNER::new();
    let caps = ner.capabilities();
    assert_eq!(caps.zero_shot, cfg!(feature = "onnx-local"));
    assert_eq!(caps.zero_shot, ner.as_zero_shot().is_some());
}

#[test]
fn test_nuner_4k_auto_detection_case_insensitive() {
    let ner = NuNER::with_model("SomeUser/NuNER-4K-Custom");
    assert_eq!(ner.max_input_chars(), super::MAX_INPUT_CHARS_4K);
}

#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_first_word() {
    let ner = NuNER::new();
    let text = "Apple Inc is a company";
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut word_positions = Vec::new();
    let mut pos = 0;
    for word in &words {
        let start = text[pos..].find(word).unwrap() + pos;
        word_positions.push((start, start + word.len()));
        pos = start + word.len();
    }
    let entity_types = ["organization"];
    let span_converter = crate::offset::SpanConverter::new(text);

    let e = ner
        .create_entity(
            text,
            &span_converter,
            &word_positions,
            0,
            2,
            0,
            0.9,
            &entity_types,
        )
        .expect("expected entity");
    assert_eq!(e.text, "Apple Inc");
    assert_eq!((e.start(), e.end()), (0, 9));
}

/// Build the entity spanning every whitespace-delimited word in `text`.
///
/// This mirrors what the tokenizer/word-boundary path hands to
/// `NuNER::create_entity` and keeps the byte offsets honest for non-ASCII
/// input.
#[cfg(feature = "onnx-local")]
fn create_entity_for_whole_span(text: &str) -> Entity {
    let ner = NuNER::new();
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut word_positions = Vec::new();
    let mut pos = 0;
    for word in &words {
        let start = text[pos..].find(word).unwrap() + pos;
        word_positions.push((start, start + word.len()));
        pos = start + word.len();
    }
    let span_converter = crate::offset::SpanConverter::new(text);

    ner.create_entity(
        text,
        &span_converter,
        &word_positions,
        0,
        words.len(),
        0,
        0.9,
        &["organization"],
    )
    .expect("expected entity")
}

/// "thrive capital." -> "thrive capital": word-boundary tokenization leaks the
/// sentence period into the span, so `create_entity` must trim it and adjust
/// the char end offset to match.
#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_strips_trailing_period() {
    let e = create_entity_for_whole_span("thrive capital.");
    assert_eq!(e.text, "thrive capital");
    // The char span must follow the trimmed text, not the raw token span.
    assert_eq!((e.start(), e.end()), (0, 14));
}

/// "Google," -> "Google".
#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_strips_trailing_comma() {
    let e = create_entity_for_whole_span("Google,");
    assert_eq!(e.text, "Google");
    assert_eq!((e.start(), e.end()), (0, 6));
}

/// "marie curie's" -> "marie curie".
#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_strips_possessive() {
    let e = create_entity_for_whole_span("marie curie's");
    assert_eq!(e.text, "marie curie");
    assert_eq!((e.start(), e.end()), (0, 11));
}

/// "musk’s" -> "musk" (Unicode right single quote possessive).
#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_strips_smart_quote_possessive() {
    let e = create_entity_for_whole_span("musk\u{2019}s");
    assert_eq!(e.text, "musk");
    assert_eq!((e.start(), e.end()), (0, 4));
}

#[test]
#[cfg(feature = "onnx-local")]
fn test_create_entity_out_of_bounds() {
    let ner = NuNER::new();
    let text = "hello";
    let word_positions = vec![(0, 5)];
    let entity_types = ["misc"];
    let span_converter = crate::offset::SpanConverter::new(text);

    // start_word beyond word_positions should return None
    let e = ner.create_entity(
        text,
        &span_converter,
        &word_positions,
        5,
        6,
        0,
        0.9,
        &entity_types,
    );
    assert!(e.is_none());
}

#[cfg(feature = "onnx-local")]
#[test]
fn span_checkpoint_uses_its_trained_width_and_unicode_offsets() {
    let export = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/bughunt7_data/hf_home/hub/models--bh7--gliner-span/snapshots/fixture");
    let model = NuNER::from_pretrained(export.to_str().unwrap()).unwrap();
    let entities = model.extract("☎ John Smith now", &["person"], 0.5).unwrap();
    assert_eq!(entities.len(), 1);
    assert_eq!(
        (&*entities[0].text, entities[0].start(), entities[0].end()),
        ("John Smith", 2, 12)
    );
}

#[cfg(feature = "onnx-local")]
#[test]
fn encode_prompt_uses_the_exported_tokenizer_marker_ids() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/bughunt7_data/hf_home/hub/models--bh7--gliner-span/snapshots/fixture");
    let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let (ids, _, mask, words) = NuNER::new_4k()
        .encode_prompt(&tokenizer, &["John"], &["person"])
        .unwrap();
    // [CLS], <<ENT>>, person, <<SEP>>, John, [SEP]
    assert_eq!(ids, [1, 4, 10, 5, 7, 2]);
    assert_eq!(mask, [0, 0, 0, 0, 1, 0]);
    assert_eq!(words, 1);
}
