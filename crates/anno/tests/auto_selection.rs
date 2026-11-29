//! Exercise the public learned-model defaults in an isolated process cache.

#[cfg(feature = "onnx-local")]
#[test]
fn cached_defaults_run_in_priority_order_and_skip_bad_weights() {
    use anno::{auto, extract, extract_batch, models, Error};
    use std::{env, fs, path::Path};

    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path().join("hub");
    env::set_var("HF_HOME", tmp.path());
    env::set_var("HF_HUB_CACHE", &cache);
    env::set_var("ANNO_NO_DOWNLOADS", "1");
    env::set_var("HF_HUB_OFFLINE", "1");

    let failure = || match auto() {
        Err(Error::ModelInit(message)) => message,
        Err(other) => panic!("unexpected error: {other}"),
        Ok(model) => panic!("unexpected model: {}", model.name()),
    };
    let cold = failure();
    assert!(cold.find(models::BERT_ONNX).unwrap() < cold.find(models::GLINER).unwrap());
    assert!(!cold.contains(models::NUNER));
    assert!(extract("Marie Curie").is_err());

    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bughunt7_data");
    let install = |id: &str, fixture: &str, files: &[(&str, &str)]| {
        let repo = cache.join(format!("models--{}", id.replace('/', "--")));
        let snapshot = repo.join("snapshots/test");
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::create_dir_all(snapshot.join("onnx")).unwrap();
        fs::write(repo.join("refs/main"), "test").unwrap();
        for (source, dest) in files {
            fs::copy(fixtures.join(fixture).join(source), snapshot.join(dest)).unwrap();
        }
        snapshot
    };

    #[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
    {
        let repo = cache.join("models--dslim--bert-base-NER");
        let snapshot = repo.join("snapshots/test");
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(repo.join("refs/main"), "test").unwrap();
        for file in ["config.json", "vocab.txt", "model.safetensors"] {
            fs::write(snapshot.join(file), "invalid fixture").unwrap();
        }
        let candle_first = failure();
        assert!(candle_first.starts_with("Could not load"));
        assert!(
            candle_first.find(models::CANDLE).unwrap()
                < candle_first.find(models::BERT_ONNX).unwrap()
        );
        assert_eq!(
            candle_first
                .matches(&format!("{}: ", models::CANDLE))
                .count(),
            1
        );
        fs::remove_dir_all(&repo).unwrap();
    }
    let gliner = install(
        models::GLINER,
        "hf_home/hub/models--bh7--gliner-span/snapshots/fixture",
        &[
            ("onnx/model.onnx", "onnx/model_quantized.onnx"),
            ("tokenizer.json", "tokenizer.json"),
            ("gliner_config.json", "gliner_config.json"),
        ],
    );
    assert_eq!(auto().unwrap().name(), "GLiNER-ONNX");

    // A broken cached GLiNER must be attempted before an uncached BERT.
    // A final successful selection alone would not reveal that ordering.
    let gliner_graph = gliner.join("onnx/model_quantized.onnx");
    let graph_bytes = fs::read(&gliner_graph).unwrap();
    fs::write(&gliner_graph, "bad graph").unwrap();
    let gliner_first = failure();
    assert!(
        gliner_first.find(models::GLINER).unwrap() < gliner_first.find(models::BERT_ONNX).unwrap()
    );
    fs::write(gliner_graph, graph_bytes).unwrap();

    let nuner = install(
        models::NUNER,
        "hf_home/hub/models--bh7--nuner-4k/snapshots/fixture",
        &[
            ("onnx/model.onnx", "onnx/model.onnx"),
            ("tokenizer.json", "tokenizer.json"),
        ],
    );
    assert_eq!(auto().unwrap().name(), "nuner");

    let bert = install(
        models::BERT_ONNX,
        "bert_cjk",
        &[
            ("model.onnx", "onnx/model_int8.onnx"),
            ("tokenizer.json", "tokenizer.json"),
            ("config.json", "config.json"),
        ],
    );
    assert_eq!(auto().unwrap().name(), "bert-onnx");
    let text = "我在北京工作。";
    assert!(extract(text).unwrap().iter().any(|e| e.text == "北京"));
    let doc = anno::annotate(text).unwrap();
    let location = doc.entities.iter().find(|e| e.text == "北京").unwrap();
    assert_eq!(location.entity_type, anno::EntityType::Location);
    assert_eq!((location.start(), location.end()), (2, 4));
    assert!(doc.relations.is_empty());
    assert!(doc.coref_chains.is_empty());
    let results = extract_batch(&["", text]);
    assert!(results[0].as_ref().unwrap().is_empty());
    assert!(results[1]
        .as_ref()
        .unwrap()
        .iter()
        .any(|e| e.text == "北京"));

    fs::write(bert.join("onnx/model_int8.onnx"), "bad graph").unwrap();
    assert_eq!(auto().unwrap().name(), "nuner");
    fs::write(nuner.join("onnx/model.onnx"), "bad graph").unwrap();
    assert_eq!(auto().unwrap().name(), "GLiNER-ONNX");
    fs::write(gliner.join("onnx/model_quantized.onnx"), "bad graph").unwrap();
    let broken = failure();
    for model in [models::BERT_ONNX, models::NUNER, models::GLINER] {
        assert_eq!(broken.matches(&format!("{model}: ")).count(), 1, "{broken}");
    }
}

#[cfg(not(any(
    feature = "onnx-local",
    all(feature = "candle", not(target_arch = "wasm32"))
)))]
#[test]
fn missing_neural_features_are_reported_on_all_default_entry_points() {
    use anno::{auto, extract, extract_batch, Error};
    assert!(
        matches!(auto(), Err(Error::FeatureNotAvailable(message)) if message.contains("onnx-local"))
    );
    assert!(matches!(
        extract("Marie Curie"),
        Err(Error::FeatureNotAvailable(_))
    ));
    let batch = extract_batch(&["", "Marie Curie"]);
    assert!(batch[0].as_ref().unwrap().is_empty());
    assert!(matches!(&batch[1], Err(Error::FeatureNotAvailable(_))));
}
