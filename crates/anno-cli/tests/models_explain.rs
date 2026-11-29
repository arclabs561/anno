//! Exercise model routing preflight with no usable neural weights or interpreters.
use serde_json::Value;
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

fn command(root: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_anno"));
    cmd.args(args)
        .env("HF_HOME", root)
        .env("HF_HUB_CACHE", root.join("hub"))
        .env("ANNO_CONFIG_DIR", root)
        .env("ANNO_NO_DOWNLOADS", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env_remove("GLINER_MODEL_DIR")
        .env_remove("GLINER25_MODEL_DIR")
        .env("ANNO_GLINEREL_MODEL_DIR", root.join("glinerel"))
        .env("ANNO_GLINEREL_PYTHON", root.join("missing-python"))
        .env("OTTER_CROSS_MODEL_DIR", root.join("otter-cross"))
        .env("OTTER_BI_MODEL_DIR", root.join("otter-bi"))
        .env("GLINER2_PII_MODEL_DIR", root.join("pii"));
    cmd
}

fn plan(root: &Path, args: &[&str]) -> Value {
    read_plan(&mut command(root, args))
}

fn read_plan(cmd: &mut Command) -> Value {
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(value["runtime_checked"], false);
    value
}

#[test]
fn auto_preserves_command_and_profile_sources_while_using_the_automatic_plan() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("saved.toml"), "model = \"auto\"\n").unwrap();
    for operation in [
        vec!["extract"],
        vec!["extract", "--extract-types", "musician,instrument"],
        vec!["extract", "--extract-relations"],
        vec!["privacy", "--types", "CONTACT"],
        vec!["privacy", "--types", "CONTACT,ID_NUMBER"],
        vec!["privacy", "--types", "PERSON,CONTACT"],
        vec!["privacy"],
    ] {
        let mut args = vec!["models", "explain", "--json"];
        args.extend(operation);
        let automatic = plan(dir.path(), &args);
        let mut profiled = vec!["--config", "saved"];
        profiled.extend(&args);
        let saved = plan(dir.path(), &profiled);
        args.extend(["--model", "auto"]);
        let explicit = plan(dir.path(), &args);
        assert_eq!(automatic["selection_source"], "automatic");
        assert_eq!(saved["selection_source"], "profile");
        assert_eq!(explicit["selection_source"], "command_line");
        for field in [
            "planned_first_attempt",
            "candidates",
            "notes",
            "stacked_layers",
        ] {
            assert_eq!(saved[field], automatic[field], "{args:?}: {field}");
            assert_eq!(explicit[field], automatic[field], "{args:?}: {field}");
        }
    }
}

#[test]
fn batch_and_single_document_requests_share_the_general_backend() {
    let dir = tempdir().unwrap();
    let inputs = dir.path().join("inputs");
    fs::create_dir(&inputs).unwrap();
    let text = "Mira plays cello in London.";
    fs::write(inputs.join("note.txt"), text).unwrap();
    let inputs = inputs.to_str().unwrap();
    for selector in [vec![], vec!["--model", "auto"], vec!["--model", "stacked"]] {
        let run = |mut args: Vec<&str>| {
            args.extend(["--quiet", "--format", "json"]);
            args.extend(selector.iter().copied());
            command(dir.path(), &args)
                .env("BERT_ONNX_MODEL_PATH", dir.path().join("missing-bert"))
                .output()
                .unwrap()
        };
        let single = run(vec!["extract", "--text", text]);
        let batch = run(vec!["batch", "--dir", inputs]);
        assert_eq!(
            batch.status.success(),
            single.status.success(),
            "{selector:?}"
        );
        if !single.status.success() {
            let single_error = String::from_utf8_lossy(&single.stderr);
            let batch_error = String::from_utf8_lossy(&batch.stderr);
            assert!(!single_error.trim().is_empty());
            assert_eq!(batch_error.trim(), single_error.trim());
            continue;
        }
        let single: Value = serde_json::from_slice(&single.stdout).unwrap();
        let batch: Value = serde_json::from_slice(&batch.stdout).unwrap();
        assert_eq!(batch[0]["model"], single["provenance"]["model"]);
        assert_eq!(
            batch[0]["runtime_model"],
            single["provenance"]["runtime_model"]
        );
        if selector.contains(&"stacked") {
            assert_eq!(batch[0]["model"], "stacked");
        } else {
            assert_ne!(batch[0]["model"], "auto");
        }
    }
}

#[test]
fn general_workflows_require_a_learned_model_for_raw_text_only() {
    let dir = tempdir().unwrap();
    let text = "Contact mira@example.org.";
    let input = dir.path().join("notes");
    fs::create_dir(&input).unwrap();
    let file = input.join("note.txt");
    fs::write(&file, text).unwrap();
    let destination = dir.path().join("exported");
    for args in [
        vec!["pipeline", text],
        vec!["singleton", "--text", text],
        #[cfg(feature = "eval")]
        vec!["cross-doc", input.to_str().unwrap()],
        vec![
            "watch",
            "--directory",
            input.to_str().unwrap(),
            "--initial",
            "--max-files",
            "1",
        ],
        vec!["explain", "--text", text],
        vec!["debug", "--text", text],
        vec!["dataset", "context", "--text", text],
        vec![
            "export",
            "--input",
            file.to_str().unwrap(),
            "--output",
            destination.to_str().unwrap(),
            "--format",
            "brat",
        ],
    ] {
        let offline = command(dir.path(), &args)
            .env("BERT_ONNX_MODEL_PATH", dir.path().join("missing-bert"))
            .env("NUNER_MODEL_PATH", dir.path().join("missing-nuner"))
            .output()
            .unwrap();
        assert!(!offline.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&offline.stderr);
        assert!(
            stderr.contains("Automatic entity extraction requires a trained neural model"),
            "{args:?}: {stderr}"
        );
        let explicit = command(dir.path(), &args)
            .args(["--model", "pattern"])
            .output()
            .unwrap();
        assert!(
            explicit.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&explicit.stderr)
        );
    }

    let annotated = dir.path().join("saved.json");
    let docs = command(
        dir.path(),
        &[
            "extract", "--model", "pattern", "--text", text, "--format", "grounded",
        ],
    )
    .output()
    .unwrap();
    assert!(docs.status.success());
    fs::write(&annotated, docs.stdout).unwrap();
    let converted = command(
        dir.path(),
        &[
            "export",
            "--input",
            annotated.to_str().unwrap(),
            "--output",
            destination.to_str().unwrap(),
            "--format",
            "brat",
        ],
    )
    .output()
    .unwrap();
    assert!(
        converted.status.success(),
        "{}",
        String::from_utf8_lossy(&converted.stderr)
    );
    assert!(fs::read_to_string(destination.join("saved.ann"))
        .unwrap()
        .contains("mira@example.org"));
}

#[test]
fn auto_custom_labels_cannot_silently_emit_heuristic_locations() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("saved.toml"), "model = \"auto\"\n").unwrap();
    for mut args in [
        vec!["extract"],
        vec!["extract", "--model", "auto"],
        vec!["--config", "saved", "extract"],
    ] {
        args.extend([
            "--text",
            "Mira plays cello in London.",
            "--extract-types",
            "musician,instrument",
            "--quiet",
            "--format",
            "json",
        ]);
        let output = command(dir.path(), &args).output().unwrap();
        assert!(
            !output.status.success(),
            "{args:?}: unexpected successful extraction"
        );
        assert!(output.stdout.is_empty(), "{args:?}: unexpected entities");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Custom entity labels require a zero-shot model"),
            "{args:?}: {stderr}"
        );
    }
}

#[test]
fn explains_empty_and_prepared_schema_routes_without_starting_workers() {
    let dir = tempdir().unwrap();
    let args = [
        "models",
        "explain",
        "extract",
        "--extract-types",
        "city",
        "--json",
    ];
    let empty = plan(dir.path(), &args);
    assert!(empty["planned_first_attempt"].is_null());
    assert_eq!(empty["candidates"][0]["model"], "otter-cross");
    let checkpoint = dir.path().join("glinerel");
    fs::create_dir_all(checkpoint.join("encoder_config")).unwrap();
    for file in [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "encoder_config/config.json",
    ] {
        fs::write(checkpoint.join(file), b"invalid model; preflight only").unwrap();
    }
    let prepared = plan(dir.path(), &args);
    assert_eq!(prepared["planned_first_attempt"], "glinerel-72m");
    let joint = plan(
        dir.path(),
        &[
            "models",
            "explain",
            "extract",
            "--extract-relations",
            "--json",
        ],
    );
    assert_eq!(joint["candidates"][0]["model"], "glinerel-72m");
    let filtered = plan(
        dir.path(),
        &["models", "explain", "extract", "--types", "city", "--json"],
    );
    assert_eq!(filtered["planned_first_attempt"], "glinerel-72m");
}

#[cfg(feature = "onnx-local")]
#[test]
fn native_schema_route_uses_a_provisioned_hub_snapshot_offline() {
    let dir = tempdir().unwrap();
    let args = [
        "models",
        "explain",
        "extract",
        "--extract-types",
        "city",
        "--json",
    ];
    let empty = plan(dir.path(), &args);
    let gliner = empty["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|candidate| candidate["model"] == "gliner")
        .unwrap();
    assert_eq!(gliner["eligible"], false);
    assert_eq!(gliner["local_assets"], "missing");

    let repo = dir.path().join("hub").join(format!(
        "models--{}",
        anno::DEFAULT_GLINER_MODEL.replace('/', "--")
    ));
    let snapshot = repo.join("snapshots/revision1");
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(repo.join("refs/main"), "revision1").unwrap();
    for name in ["model.onnx", "tokenizer.json"] {
        fs::write(snapshot.join(name), b"preflight only").unwrap();
    }
    let cached = plan(dir.path(), &args);
    assert_eq!(cached["planned_first_attempt"], "gliner");
}

#[cfg(feature = "onnx-local")]
#[test]
fn local_gliner_directory_routes_schema_requests_independently_of_the_stock_stack() {
    let root = tempdir().unwrap();
    let export = root.path().join("local gliner");
    let args = [
        "models",
        "explain",
        "extract",
        "--extract-types",
        "product",
        "--json",
    ];
    let local_plan =
        |args: &[&str]| read_plan(command(root.path(), args).env("GLINER_MODEL_DIR", &export));
    let missing = local_plan(&args);
    let gliner = missing["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["model"] == "gliner")
        .unwrap();
    assert_eq!(gliner["eligible"], false);
    assert_eq!(gliner["checkpoint_override"], export.to_str().unwrap());

    fs::create_dir_all(export.join("onnx")).unwrap();
    for file in ["onnx/model.onnx", "tokenizer.json", "gliner_config.json"] {
        fs::write(export.join(file), b"preflight only").unwrap();
    }
    assert_eq!(local_plan(&args)["planned_first_attempt"], "gliner");
    let stack = local_plan(&[
        "models", "explain", "extract", "--model", "stacked", "--json",
    ]);
    let layer = stack["stacked_layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["model"] == "gliner")
        .unwrap();
    assert_eq!(layer["eligible"], false);
    assert!(layer.get("checkpoint_override").is_none());
}

#[test]
fn automatic_privacy_requires_trained_person_detection_and_preserves_structured_masks() {
    let dir = tempdir().unwrap();
    let text = "Marie Curie. 1990-05-04. 10 Main Street. ada@example.org. 123-45-6789.";
    let target = dir.path().join("redacted");
    fs::write(&target, "previous output").unwrap();
    for types in [None, Some("person"), Some("CONTACT,PERSON")] {
        let mut operation = vec!["privacy"];
        if let Some(types) = types {
            operation.extend(["--types", types]);
        }
        let args = ["models", "explain", "--json"];
        let mut explanation = args.to_vec();
        explanation.extend(&operation);
        let mut explain = command(dir.path(), &explanation);
        let mut redact = command(dir.path(), &operation);
        for cmd in [&mut explain, &mut redact] {
            cmd.env("BERT_ONNX_MODEL_PATH", dir.path().join("missing-bert"))
                .env("NUNER_MODEL_PATH", dir.path().join("missing-nuner"))
                .env("GLINER_POLY_MODEL_PATH", dir.path().join("missing-poly"));
        }
        assert!(read_plan(&mut explain)["planned_first_attempt"].is_null());
        let result = redact
            .args(["--text", text, "--action", "redact", "--output"])
            .arg(&target)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("requires a trained neural model"));
        assert_eq!(fs::read_to_string(&target).unwrap(), "previous output");
    }
    let categories = "dob,ADDRESS,CONTACT,ID_NUMBER";
    let planned = plan(
        dir.path(),
        &[
            "models", "explain", "privacy", "--types", categories, "--json",
        ],
    );
    assert_eq!(planned["planned_first_attempt"], "pattern");
    let result = command(
        dir.path(),
        &[
            "privacy", "--types", categories, "--action", "redact", "--text", text,
        ],
    )
    .output()
    .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        String::from_utf8(result.stdout).unwrap().trim_end(),
        "Marie Curie. [DOB_1]. [ADDRESS_1]. [CONTACT_1]. [ID_NUMBER_1]."
    );
}

#[test]
fn explains_contact_rules_and_honors_profile_and_cli_precedence() {
    let dir = tempdir().unwrap();
    let contact = plan(
        dir.path(),
        &[
            "models", "explain", "privacy", "--types", "CONTACT", "--json",
        ],
    );
    assert_eq!(contact["planned_first_attempt"], "contact-rules");
    fs::write(dir.path().join("saved.toml"), "model = \"pattern\"\n").unwrap();
    let saved = plan(
        dir.path(),
        &[
            "--config", "saved", "models", "explain", "privacy", "--types", "CONTACT", "--json",
        ],
    );
    assert_eq!(saved["planned_first_attempt"], "pattern");
    assert_eq!(saved["selection_source"], "profile");
    let explicit = plan(
        dir.path(),
        &[
            "--config",
            "saved",
            "models",
            "explain",
            "extract",
            "--model",
            "otter-cross",
            "--json",
        ],
    );
    assert_eq!(explicit["selection_source"], "command_line");
    assert_eq!(explicit["planned_first_attempt"], "otter-cross");
    assert_eq!(explicit["candidates"][0]["eligible"], false);
}

#[test]
fn explicit_hub_models_respect_download_policy_and_local_overrides() {
    let dir = tempdir().unwrap();
    let backends = [
        ("glinerel-72m", "ANNO_GLINEREL_MODEL_DIR"),
        #[cfg(feature = "gliner2-fastino")]
        ("gliner2-pii", "GLINER2_PII_MODEL_DIR"),
    ];
    for (model, var) in backends {
        let args = ["models", "explain", "extract", "--model", model, "--json"];
        for online in [false, true] {
            let mut cmd = command(dir.path(), &args);
            cmd.env_remove(var).env("HF_ENDPOINT", "http://127.0.0.1:1");
            if online {
                cmd.env_remove("ANNO_NO_DOWNLOADS")
                    .env_remove("HF_HUB_OFFLINE");
            }
            let result = read_plan(&mut cmd);
            assert_eq!(result["planned_first_attempt"], model);
            let candidate = &result["candidates"][0];
            assert_eq!(candidate["local_assets"], "missing");
            assert_eq!(candidate["eligible"], online, "{model}, online={online}");

            cmd.env(var, dir.path().join("absent-local-export"));
            let local = read_plan(&mut cmd);
            assert_eq!(local["planned_first_attempt"], model);
            assert_eq!(local["candidates"][0]["eligible"], false);
        }
    }
}

#[test]
fn crf_plan_uses_the_configured_checkpoint_file() {
    let dir = tempdir().unwrap();
    let args = ["models", "explain", "extract", "--model", "crf", "--json"];
    let mut cmd = command(dir.path(), &args);
    let default = read_plan(cmd.env_remove("ANNO_CRF_MODEL_PATH"));
    let actual = command(dir.path(), &["extract", "--model", "crf", "--text", "Lima"])
        .env_remove("ANNO_CRF_MODEL_PATH")
        .output()
        .unwrap();
    let bundled = actual.status.success();
    let candidate = &default["candidates"][0];
    assert_eq!(candidate["eligible"], bundled);
    assert_eq!(
        candidate["local_assets"],
        if bundled { "present" } else { "missing" }
    );
    if !bundled {
        assert!(String::from_utf8_lossy(&actual.stderr).contains("ANNO_CRF_MODEL_PATH"));
    }

    let file = dir.path().join("crf model.json");
    cmd.env("ANNO_CRF_MODEL_PATH", &file);
    let missing = read_plan(&mut cmd);
    assert_eq!(missing["planned_first_attempt"], "crf");
    assert_eq!(
        missing["candidates"][0]["checkpoint_override"],
        file.to_str().unwrap()
    );
    assert_eq!(missing["candidates"][0]["eligible"], false);
    fs::write(&file, b"{}").unwrap();
    let prepared = read_plan(&mut cmd);
    assert_eq!(prepared["candidates"][0]["eligible"], true);
    assert_eq!(prepared["candidates"][0]["local_assets"], "present");
    assert_eq!(
        read_plan(cmd.env("ANNO_CRF_MODEL_PATH", ""))["candidates"][0]["eligible"],
        false
    );
}

#[cfg(feature = "candle")]
#[test]
fn candle_bert_is_discovered_for_general_extraction_only() {
    let dir = tempdir().unwrap();
    let ordinary = ["models", "explain", "extract", "--json"];
    let online = |args: &[&str]| {
        let mut cmd = command(dir.path(), args);
        cmd.env_remove("ANNO_NO_DOWNLOADS")
            .env_remove("HF_HUB_OFFLINE")
            .env("HF_ENDPOINT", "http://127.0.0.1:1");
        read_plan(&mut cmd)
    };
    let candle = |plan: Value| {
        plan["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["model"] == "candle-ner")
            .cloned()
            .unwrap()
    };
    assert_eq!(candle(plan(dir.path(), &ordinary))["eligible"], false);
    let cold = candle(online(&ordinary));
    assert_eq!(cold["eligible"], true);
    assert_eq!(cold["local_assets"], "missing");

    let repo = dir.path().join("hub/models--dslim--bert-base-NER");
    let snapshot = repo.join("snapshots/fixture");
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(repo.join("refs/main"), "fixture").unwrap();
    for file in ["config.json", "vocab.txt"] {
        fs::write(snapshot.join(file), "").unwrap();
    }
    assert_eq!(candle(plan(dir.path(), &ordinary))["eligible"], false);
    fs::write(snapshot.join("model.safetensors"), "").unwrap();
    for prepared in [plan(dir.path(), &ordinary), online(&ordinary)] {
        assert_eq!(prepared["planned_first_attempt"], "candle-ner");
        assert_eq!(candle(prepared)["local_assets"], "present");
    }
    for request in [
        vec!["--extract-types", "musician"],
        vec!["--extract-relations"],
    ] {
        let mut args = ordinary.to_vec();
        args.extend(request);
        let custom = plan(dir.path(), &args);
        assert!(!custom["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["model"] == "candle-ner"));
    }
}
