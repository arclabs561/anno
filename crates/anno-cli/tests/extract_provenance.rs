use std::process::Command;

fn anno() -> Command {
    Command::new(env!("CARGO_BIN_EXE_anno"))
}

#[test]
fn deprecated_heuristic_crf_preserves_its_scorer_and_json_output() {
    let dir = tempfile::tempdir().unwrap();
    let run = anno()
        .args([
            "extract",
            "--model",
            "heuristic-crf",
            "--text",
            "John works at Google.",
            "--format",
            "json",
        ])
        .env("ANNO_CRF_MODEL_PATH", dir.path().join("missing.json"))
        .output()
        .unwrap();
    assert!(run.status.success(), "{:?}", run.stderr);
    let notice = anno::backends::catalog::HEURISTIC_CRF_DEPRECATION;
    assert!(String::from_utf8_lossy(&run.stderr).contains(notice));
    let doc: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(doc["provenance"]["runtime_model"], "heuristic-crf");
    let entities = doc["entities"].as_array().unwrap();
    assert_eq!(entities.len(), 1);
    assert_eq!(entities[0]["text"], "John");
    assert_eq!(entities[0]["type"], "PER");
    assert_eq!(entities[0]["start"], 0);
    assert_eq!(entities[0]["end"], 4);

    let info = anno()
        .args(["models", "info", "heuristic-crf"])
        .output()
        .unwrap();
    assert!(info.status.success());
    assert!(String::from_utf8_lossy(&info.stdout).contains(notice));
}

fn email_entity(entities: &[serde_json::Value]) -> &serde_json::Value {
    entities
        .iter()
        .find(|entity| entity["text"] == "alice@example.com")
        .expect("pattern extraction should emit the email")
}

// The existing fixed-logit graph tags the third and fourth CJK characters as
// B-LOC and I-LOC. Use a space to make the third character a source-word start.
#[cfg(feature = "onnx-local")]
#[test]
fn bert_source_word_policy_changes_emitted_span_and_runtime_version() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../anno/tests/bughunt7_data/bert_cjk");
    for (policy, surface, end) in [
        (None, "北京", 5),
        (Some("first-whitespace"), "北京工作。", 8),
    ] {
        let mut command = anno();
        command.env_remove("ANNO_BERT_AGGREGATION");
        if let Some(policy) = policy {
            command.env("ANNO_BERT_AGGREGATION", policy);
        }
        let result = command
            .args([
                "extract",
                "--model",
                "bert-onnx",
                "--format",
                "json",
                "--text",
                "我在 北京工作。",
            ])
            .env("BERT_ONNX_MODEL_PATH", &fixture)
            .env("ANNO_NO_DOWNLOADS", "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let json: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        let entities = json["entities"].as_array().unwrap();
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0]["text"], surface);
        assert_eq!(entities[0]["start"], 3);
        assert_eq!(entities[0]["end"], end);
        assert_eq!(entities[0]["type"], "LOC");
        let version = json["provenance"]["runtime_model_version"]
            .as_str()
            .unwrap();
        assert_eq!(
            version.ends_with(";aggregation=first-whitespace"),
            policy.is_some()
        );
    }
}

#[cfg(all(feature = "instrument", feature = "onnx-local"))]
#[test]
fn opted_in_model_logs_keep_json_stdout_parseable() {
    let empty_cache = tempfile::tempdir().unwrap();
    let output = anno()
        .current_dir(empty_cache.path())
        .env("HF_HOME", empty_cache.path())
        .env("HF_HUB_CACHE", empty_cache.path())
        .env("ANNO_NO_DOWNLOADS", "1")
        .env("RUST_LOG", "anno::backends::stacked=warn")
        .args([
            "extract",
            "--model",
            "stacked",
            "--format",
            "json",
            "--text",
            "alice@example.com",
        ])
        .output()
        .unwrap();
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{diagnostics}");
    assert!(
        diagnostics.contains("anno::backends::stacked"),
        "{diagnostics}"
    );
    let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(document["entities"].is_array());
}

#[test]
fn json_and_jsonl_preserve_emitted_entity_provenance_with_unicode_offsets() {
    let text = "🧪\r\nalice@example.com";
    let expected_start = text.chars().position(|character| character == 'a').unwrap();
    let expected_end = expected_start + "alice@example.com".chars().count();

    let json_output = anno()
        .args([
            "extract", "--model", "pattern", "--format", "json", "--text", text,
        ])
        .env("ANNO_NO_DOWNLOADS", "1")
        .output()
        .unwrap();
    assert!(
        json_output.status.success(),
        "JSON extraction failed: {}",
        String::from_utf8_lossy(&json_output.stderr)
    );

    let json: serde_json::Value = serde_json::from_slice(&json_output.stdout).unwrap();
    assert_eq!(json["provenance"]["model"], "pattern");
    assert_eq!(json["provenance"]["runtime_model"], "regex");
    assert_eq!(
        json["provenance"]["runtime_model_version"],
        anno::Model::version(&anno::RegexNER::new())
    );
    assert_eq!(
        json["provenance"]["entity_sources"],
        serde_json::json!(["pattern"])
    );
    assert!(json.get("text").is_none());
    let map: anno::SourceMap = serde_json::from_value(json["source_map"].clone()).unwrap();
    map.verify(text.as_bytes(), text).unwrap();
    let entities = json["entities"].as_array().unwrap();
    let entity = email_entity(entities);
    assert_eq!(entity["start"], expected_start);
    assert_eq!(entity["end"], expected_end);
    let extracted: String = text
        .chars()
        .skip(expected_start)
        .take(expected_end - expected_start)
        .collect();
    assert_eq!(entity["text"], extracted);
    assert_eq!(
        entity["analyzed_byte_ranges"],
        serde_json::json!([{
            "start": text.find("alice@example.com").unwrap(),
            "end": text.len(),
        }])
    );
    assert_eq!(entity["provenance"]["source"], "pattern");
    assert_eq!(entity["provenance"]["method"], "Pattern");
    assert_eq!(entity["provenance"]["pattern"], "EMAIL");

    let jsonl_output = anno()
        .args([
            "extract", "--model", "pattern", "--format", "jsonl", "--text", text,
        ])
        .env("ANNO_NO_DOWNLOADS", "1")
        .output()
        .unwrap();
    assert!(
        jsonl_output.status.success(),
        "JSONL extraction failed: {}",
        String::from_utf8_lossy(&jsonl_output.stderr)
    );

    let lines: Vec<serde_json::Value> = String::from_utf8(jsonl_output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines[0]["provenance"]["model"], "pattern");
    assert!(lines[0].get("text").is_none());
    assert_eq!(lines[0]["source_map"], json["source_map"]);
    assert!(lines[1..].iter().all(|row| row.get("source_map").is_none()));
    assert_eq!(lines[0]["provenance"]["runtime_model"], "regex");
    assert_eq!(
        lines[0]["provenance"]["runtime_model_version"],
        json["provenance"]["runtime_model_version"]
    );
    let text_hash = format!("xxh3:{:016x}", xxhash_rust::xxh3::xxh3_64(text.as_bytes()));
    assert_eq!(json["provenance"]["text_hash"], text_hash);
    assert_eq!(lines[0]["provenance"]["text_hash"], text_hash);
    assert!(json["provenance"].get("source_url").is_none());
    assert_eq!(
        lines[0]["provenance"]["entity_sources"],
        serde_json::json!(["pattern"])
    );
    let entity = email_entity(&lines[1..]);
    assert_eq!(entity["start"], expected_start);
    assert_eq!(entity["end"], expected_end);
    assert_eq!(entity["provenance"]["source"], "pattern");
}

#[test]
fn provenance_does_not_invent_entity_sources_when_nothing_is_emitted() {
    let output = anno()
        .args([
            "extract",
            "--model",
            "pattern",
            "--format",
            "json",
            "--text",
            "plain words only",
        ])
        .env("ANNO_NO_DOWNLOADS", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "empty extraction failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["provenance"]["model"], "pattern");
    assert_eq!(json["provenance"]["runtime_model"], "regex");
    assert_eq!(json["entities"], serde_json::json!([]));
    assert!(json["provenance"].get("entity_sources").is_none());
}

#[cfg(all(
    feature = "extractor-html2text",
    not(feature = "extractor-readability")
))]
#[test]
fn full_page_extraction_keeps_a_table_contact_intact() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("directory.html");
    let export = dir.path().join("document.json");
    let email = "management-team@example.invalid";
    std::fs::write(
        &input,
        format!(
            "<html><body><table>
        <tr><th>Department and contact</th><th>Primary contact for account inquiries</th>
        <th>Discretionary account control status</th><th>Current escalation instructions</th></tr>
        <tr><td>Café supervision</td><td>{email}</td><td>Current review scheduled weekly</td>
        <td>Contact the department supervisor</td></tr></table></body></html>"
        ),
    )
    .unwrap();
    let output = anno()
        .args([
            "extract", "--model", "pattern", "--format", "json", "--file",
        ])
        .arg(input)
        .args(["--export-format", "minimal", "--export"])
        .arg(&export)
        .env("ANNO_NO_DOWNLOADS", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(export).unwrap()).unwrap();
    assert!(doc.get("source_map").is_some());
    let text = doc["text"].as_str().unwrap();
    let signal = doc["signals"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["surface"] == email)
        .unwrap();
    assert_eq!(signal["label"], "EMAIL");
    let prefix = text.split_once(email).unwrap().0;
    assert_eq!(signal["start"], prefix.chars().count());
    assert_eq!(signal["end"], prefix.chars().count() + email.len());
}

#[test]
fn grounded_html_maps_unicode_split_tags_entities_and_synthetic_text() {
    use anno::core::grounded::html_source::source_sha256;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("contact.html");
    let export = dir.path().join("grounded.json");
    let html = "<p>🔬 Contact al<b>ice</b>&#64;example.org or alice@example.org today.</p><p><img alt='team@example.org' src='logo.png'></p>";
    std::fs::write(&path, html).unwrap();
    let output = anno()
        .args([
            "extract",
            "--model",
            "pattern",
            "--html-source-spans",
            "--file",
        ])
        .arg(&path)
        .arg("--export")
        .arg(&export)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let exported: serde_json::Value =
        serde_json::from_slice(&std::fs::read(export).unwrap()).unwrap();
    assert_eq!(json, exported);
    let doc: anno::GroundedDocument = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(serde_json::to_value(&doc).unwrap(), json);

    let rendered = doc.text();
    let source = doc.html_source().unwrap();
    assert_eq!(source.source_sha256, source_sha256(html));
    assert_eq!(source.rendered_sha256, source_sha256(rendered));
    assert_eq!(source.source_byte_length, html.len());
    assert_eq!(doc.signals().len(), 3);
    assert_eq!(source.spans.len(), 3);
    let mut fragments = Vec::new();
    for signal in doc.signals() {
        let (start, end) = signal.text_offsets().unwrap();
        let span = source
            .spans
            .iter()
            .find(|span| span.rendered_chars == (start..end))
            .unwrap();
        assert_eq!(
            rendered
                .chars()
                .skip(start)
                .take(end - start)
                .collect::<String>(),
            signal.surface()
        );
        let reconstructed: String = span
            .fragments
            .iter()
            .map(|fragment| &rendered[fragment.rendered_bytes.clone()])
            .collect();
        assert_eq!(reconstructed, signal.surface());
    }
    for span in &source.spans {
        fragments.push(
            span.fragments
                .iter()
                .map(|fragment| (fragment.kind, &html[fragment.source_bytes.clone().unwrap()]))
                .collect::<Vec<_>>(),
        );
    }
    use anno::core::grounded::html_source::HtmlFragmentKind::{Direct, EntityDecoded, Synthetic};
    assert_eq!(
        fragments[0],
        [
            (Direct, "al"),
            (Direct, "ice"),
            (EntityDecoded, "&#64;"),
            (Direct, "example.org")
        ]
    );
    assert_eq!(fragments[1], [(Direct, "alice@example.org")]);
    assert_eq!(
        fragments[2],
        [(Synthetic, "<img alt='team@example.org' src='logo.png'>")]
    );
    assert_eq!(
        source.spans[1].fragments[0]
            .source_bytes
            .as_ref()
            .unwrap()
            .start,
        html.rfind("alice@example.org").unwrap()
    );

    let mut stale = json.clone();
    stale["text"] = serde_json::json!(format!("{rendered} "));
    assert!(serde_json::from_value::<anno::GroundedDocument>(stale)
        .unwrap_err()
        .to_string()
        .contains("SHA-256"));
    let mut invalid = json;
    invalid["html_source"]["spans"][0]["fragments"][0]["source_bytes"]["end"] =
        serde_json::json!(html.len() + 1);
    assert!(serde_json::from_value::<anno::GroundedDocument>(invalid).is_err());
}

#[test]
fn mapped_html_records_both_identities_for_empty_extractions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.html");
    std::fs::write(&path, "<p>plain words here</p>").unwrap();
    for mapped in [false, true] {
        let mut command = anno();
        command
            .args([
                "extract", "--model", "pattern", "--format", "grounded", "--file",
            ])
            .arg(&path);
        if mapped {
            command.arg("--html-source-spans");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let doc: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(doc["signals"], serde_json::json!([]));
        if mapped {
            assert_eq!(doc["html_source"]["renderer"], "deformat_strip");
            assert_eq!(doc["html_source"]["spans"], serde_json::json!([]));
            assert_ne!(
                doc["html_source"]["source_sha256"],
                doc["html_source"]["rendered_sha256"]
            );
        } else {
            assert!(doc.get("html_source").is_none());
        }
    }
}

#[test]
fn mapped_html_rejects_incompatible_inputs_and_output_formats() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.html");
    std::fs::write(&path, "<p>test</p>").unwrap();
    for args in [
        &["--format", "tsv"][..],
        &["--url", "https://example.invalid"],
    ] {
        let output = anno()
            .args(["extract", "--html-source-spans", "--file"])
            .arg(&path)
            .args(args)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
    std::fs::write(&path, b"<p>\xff</p>").unwrap();
    let output = anno()
        .args(["extract", "--html-source-spans", "--file"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("UTF-8"));
}

#[test]
fn offline_backends_ground_occurrences_in_the_same_multiscript_document() {
    let cache = tempfile::tempdir().unwrap();
    let email = "mail@example.org";
    let blocks = ["اَلْعَرَبِيَّة", "東京", "नमस्ते", "A\u{30a}", "🧑🏽‍💻"];
    let text = blocks
        .iter()
        .map(|prefix| format!("{prefix} {email}"))
        .collect::<Vec<_>>()
        .join("\r\n");
    let expected: Vec<_> = text.match_indices(email).map(|(byte, _)| byte).collect();

    for model in [
        "pattern",
        "heuristic",
        "stacked",
        "crf",
        "hmm",
        "heuristic-crf",
        "ensemble",
        "tplinker",
    ] {
        let mut command = anno();
        if model == "crf" {
            command.env(
                "ANNO_CRF_MODEL_PATH",
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../anno/tests/fixtures/wikiann-en-crf.json"),
            );
        }
        let output = command
            .args([
                "extract", "--model", model, "--format", "json", "--text", &text,
            ])
            .env("ANNO_NO_DOWNLOADS", "1")
            .env("XDG_CACHE_HOME", cache.path())
            .env("HF_HOME", cache.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{model}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["provenance"]["model"], model);
        let runtime = report["provenance"]["runtime_model"].as_str().unwrap();
        assert!(!runtime.is_empty() && runtime != "unknown", "{model}");
        assert!(report["provenance"].get("relation_producer").is_none());
        let mut observed = Vec::new();
        let mut ids = std::collections::HashSet::new();
        for entity in report["entities"].as_array().unwrap() {
            let start = entity["start"].as_u64().unwrap() as usize;
            let end = entity["end"].as_u64().unwrap() as usize;
            let surface = entity["text"].as_str().unwrap();
            assert!(
                start < end && end <= text.chars().count(),
                "{model}: {entity}"
            );
            assert_eq!(
                text.chars()
                    .skip(start)
                    .take(end - start)
                    .collect::<String>(),
                surface,
                "{model}: {entity}"
            );
            let ranges = entity["analyzed_byte_ranges"].as_array().unwrap();
            assert_eq!(ranges.len(), 1, "{model}: {entity}");
            let byte_start = ranges[0]["start"].as_u64().unwrap() as usize;
            let byte_end = ranges[0]["end"].as_u64().unwrap() as usize;
            assert_eq!(
                text.get(byte_start..byte_end),
                Some(surface),
                "{model}: {entity}"
            );
            if surface == email {
                assert!(
                    ids.insert(entity["id"].as_str().unwrap()),
                    "{model}: {entity}"
                );
                observed.push(byte_start);
            }
        }
        if model == "pattern" || model == "stacked" {
            observed.sort_unstable();
            assert_eq!(observed, expected, "{model}");
        }
    }
}

#[test]
fn crf_checkpoint_drives_raw_extraction_and_reports_its_tokenizer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.json");
    let model = serde_json::json!({
        "format": "anno-crf-v2", "tokenization": "word_punct_han",
        "labels": ["O", "B-LOC", "I-LOC"],
        "weights": {"word.lower=北:B-LOC": 8.0, "word.lower=京:I-LOC": 8.0}
    });
    std::fs::write(&path, model.to_string()).unwrap();
    let extract = || {
        anno()
            .env("ANNO_CRF_MODEL_PATH", &path)
            .env("ANNO_NO_DOWNLOADS", "1")
            .args([
                "extract",
                "--model",
                "crf",
                "--text",
                "去北京。",
                "--format",
                "json",
            ])
            .output()
            .unwrap()
    };
    let output = extract();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["provenance"]["checkpoint"], path.to_str().unwrap());
    let entities = result["entities"].as_array().unwrap();
    assert_eq!(entities.len(), 1);
    assert_eq!(entities[0]["text"], "北京");
    assert_eq!(entities[0]["type"], "LOC");
    assert_eq!(entities[0]["start"], 1);
    assert_eq!(entities[0]["end"], 3);
    assert!(result["provenance"]["runtime_model_version"]
        .as_str()
        .unwrap()
        .contains("word_punct_han"));

    std::fs::write(&path, b"invalid checkpoint").unwrap();
    assert!(!extract().status.success());
}

#[test]
fn crf_offline_requires_the_pinned_snapshot_or_an_explicit_file() {
    let home = tempfile::tempdir().unwrap();
    let run = |path: Option<&std::path::Path>| {
        let mut cmd = anno();
        cmd.env_remove("ANNO_CRF_MODEL_PATH")
            .env("ANNO_NO_DOWNLOADS", "1")
            .env("HF_HUB_CACHE", home.path())
            .env("HF_HOME", home.path());
        if let Some(path) = path {
            cmd.env("ANNO_CRF_MODEL_PATH", path);
        }
        cmd.args([
            "extract",
            "--model",
            "crf",
            "--format",
            "json",
            "--text",
            "Barack Obama visited Paris and Microsoft.",
        ])
        .output()
        .unwrap()
    };
    let missing = run(None);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("ANNO_CRF_MODEL_PATH"));
    assert!(missing.stdout.is_empty());
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../anno/tests/fixtures/wikiann-en-crf.json");
    let explicit = run(Some(&path));
    assert!(
        explicit.status.success(),
        "{}",
        String::from_utf8_lossy(&explicit.stderr)
    );
    let pinned: serde_json::Value = serde_json::from_slice(&explicit.stdout).unwrap();
    assert!(!pinned["entities"].as_array().unwrap().is_empty());
    #[cfg(feature = "hub-crf-weights")]
    {
        let snapshot = home.path().join("models--arclabs561--anno-classical-ner/snapshots/d0432ebd218a5e1434f40a2d8903ae207729122a");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::copy(&path, snapshot.join("crf_weights.json")).unwrap();
        let cached = run(None);
        assert!(
            cached.status.success(),
            "{}",
            String::from_utf8_lossy(&cached.stderr)
        );
        let cached: serde_json::Value = serde_json::from_slice(&cached.stdout).unwrap();
        assert_eq!(cached["entities"], pinned["entities"]);
    }
}
