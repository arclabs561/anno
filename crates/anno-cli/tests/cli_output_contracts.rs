//! Exercise command boundaries with only local models and temporary files.
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn invoke(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_anno"))
        .args(args)
        .current_dir(dir)
        .env("ANNO_NO_DOWNLOADS", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env("XDG_CACHE_HOME", dir)
        .env("ANNO_CONFIG_DIR", dir)
        .output()
        .unwrap()
}
fn ok(dir: &Path, args: &[&str]) -> Vec<u8> {
    let out = invoke(dir, args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[test]
fn export_preserves_edits_without_starting_the_selected_model() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let saved = ok(
        dir,
        &[
            "extract",
            "--text",
            "Marie works for Acme Inc.",
            "--model",
            "tplinker",
            "--extract-relations",
            "--relation-types",
            "WORKS_FOR",
            "--threshold",
            "0.1",
            "--format",
            "grounded",
        ],
    );
    let mut doc: Value = serde_json::from_slice(&saved).unwrap();
    let edge = &mut doc["relation_evidence"]["mentions"][0]["relation"];
    assert_eq!(edge["relation_type"], "WORKS_FOR");
    edge["relation_type"] = "REVIEWED".into();
    // Both records retain the same original document ID and must get distinct files.
    let row = doc.to_string();
    fs::write(dir.join("review.jsonl"), format!("{row}\n{row}\n")).unwrap();
    for fmt in ["brat", "graph-csv", "jsonl"] {
        ok(
            dir,
            &[
                "export",
                "-i",
                "review.jsonl",
                "-o",
                "out",
                "--model",
                "universal-ner",
                "-f",
                fmt,
            ],
        );
    }
    for number in [1, 2] {
        let prefix = format!("out/review-{number}");
        let label = format!("review.jsonl#record={number}");
        let rows = fs::read_to_string(dir.join(format!("{prefix}.jsonl"))).unwrap();
        assert!(!rows.is_empty());
        for row in rows.lines() {
            assert_eq!(serde_json::from_str::<Value>(row).unwrap()["source"], label);
        }
        let nodes = fs::read_to_string(dir.join(format!("{prefix}-nodes.csv"))).unwrap();
        assert!(nodes.lines().count() > 1);
        assert!(nodes.lines().skip(1).all(|row| row.ends_with(&label)));
        let ann = fs::read_to_string(dir.join(format!("{prefix}.ann"))).unwrap();
        assert!(ann.contains("REVIEWED Arg1:T1 Arg2:T2"), "{ann}");
        let edges = fs::read_to_string(dir.join(format!("{prefix}-edges.csv"))).unwrap();
        assert!(edges.contains("Marie,org:1_Acme_Inc,REVIEWED,"), "{edges}");
        assert!(edges.lines().skip(1).all(|edge| edge.ends_with(&label)));
        assert!(!edges.contains("CO_OCCURS"));
    }
}

#[test]
fn direct_and_saved_brat_writers_agree_on_repeated_unicode_spans() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("notice.txt"), "猫 hi@example.org / hi@example.org").unwrap();
    ok(
        dir,
        &[
            "extract",
            "--model",
            "pattern",
            "--file",
            "notice.txt",
            "--format",
            "brat",
            "--export",
            "direct",
        ],
    );
    fs::write(
        dir.join("notice.json"),
        ok(
            dir,
            &[
                "extract",
                "--model",
                "pattern",
                "--file",
                "notice.txt",
                "--format",
                "grounded",
            ],
        ),
    )
    .unwrap();
    ok(
        dir,
        &[
            "export",
            "-i",
            "notice.json",
            "-o",
            "converted",
            "-f",
            "brat",
        ],
    );
    for ext in ["ann", "txt", "anno-pair"] {
        let name = format!("notice.{ext}");
        assert_eq!(
            fs::read(dir.join("direct").join(&name)).unwrap(),
            fs::read(dir.join("converted").join(name)).unwrap()
        );
    }
}

#[test]
fn line_based_exports_concatenate_into_whole_records() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir(dir.join("in")).unwrap();
    fs::write(dir.join("in/a.txt"), "Write to a@example.org").unwrap();
    fs::write(dir.join("in/b.txt"), "Due 2026-12-04, ask b@example.org").unwrap();
    for format in ["jsonl", "ntriples", "brat", "conll"] {
        ok(
            dir,
            &[
                "export", "-i", "in", "-o", format, "-f", format, "-m", "pattern",
            ],
        );
    }
    let read = |path: &str| fs::read_to_string(dir.join(path)).unwrap();

    for path in ["brat/a.ann", "brat/b.ann", "conll/a.conll", "conll/b.conll"] {
        assert!(read(path).ends_with('\n'), "{path} lacks a final newline");
    }
    let records = read("jsonl/a.jsonl") + &read("jsonl/b.jsonl");
    assert_eq!(records.lines().count(), 3);
    for line in records.lines() {
        serde_json::from_str::<Value>(line).unwrap_or_else(|e| panic!("{line}: {e}"));
    }
    let triples = read("ntriples/a.nt") + &read("ntriples/b.nt");
    for line in triples.lines() {
        assert!(
            line.ends_with(" .") && line.matches(" <urn:anno:/mention/").count() == 0,
            "two statements share a line: {line}"
        );
    }
}

#[test]
fn file_output_and_format_are_observable() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let stdout = ok(
        dir,
        &[
            "pipeline",
            "--model",
            "pattern",
            "--format",
            "jsonl",
            "--output",
            "documents.jsonl",
            "--quiet",
            "first",
            "second",
        ],
    );
    assert!(stdout.is_empty());
    let data = fs::read_to_string(dir.join("documents.jsonl")).unwrap();
    let rows: Vec<Value> = data
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["text"], "first");
    fs::write(dir.join("notice.txt"), "One hi@example.org").unwrap();
    ok(
        dir,
        &[
            "watch",
            "--directory",
            ".",
            "--output",
            "out",
            "--format",
            "jsonl",
            "--model",
            "pattern",
            "--initial",
            "--max-files",
            "1",
            "--quiet",
        ],
    );
    let out = fs::read_to_string(dir.join("out/notice.txt.jsonl")).unwrap();
    assert_eq!(out.lines().count(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&out).unwrap()["entity_count"],
        1
    );
    assert!(
        !invoke(dir, &["watch", "--directory", ".", "--format", "tsv"])
            .status
            .success()
    );
}

use proptest::prelude::*;

// Derive expected BRAT coordinates from the original characters, independently of
// both serializers. Writer parity alone would miss a shared byte-offset bug.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn saved_and_direct_spans_match_the_source(
        pieces in prop::collection::vec(prop::sample::select(vec!["猫", "👩‍🔬", "e\u{301}", "\r\n", "\t", " "]), 0..16),
        repetitions in 1usize..5,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let email = "hi@example.org";
        let gap = format!(" {} ", pieces.concat());
        let text = format!("{gap}{}{gap}", vec![email; repetitions].join(&gap));
        fs::write(dir.join("record.txt"), &text).unwrap();
        ok(dir, &["extract","-m","pattern","-f","record.txt","--format","brat","--export","direct"]);
        let doc = ok(dir, &["extract","-m","pattern","-f","record.txt","--format","grounded"]);
        fs::write(dir.join("record.json"), doc).unwrap();
        ok(dir, &["export","-i","record.json","-o","saved","-f","brat"]);
        let expected: Vec<_> = text.match_indices(email).map(|(byte, _)| {
            let start = text[..byte].chars().count();
            format!("EMAIL {start} {}\t{email}", start + email.len())
        }).collect();
        for folder in ["direct", "saved"] {
            let source = fs::read_to_string(dir.join(folder).join("record.txt")).unwrap();
            prop_assert_eq!(&source, &text);
            let records = fs::read_to_string(dir.join(folder).join("record.ann")).unwrap();
            let mentions: Vec<_> = records.lines().filter_map(|line| line.split_once('\t'))
                .filter(|(_, body)| body.starts_with("EMAIL ")).map(|(_, body)| body.to_owned()).collect();
            prop_assert_eq!(&mentions, &expected);
        }
    }
}

#[test]
fn rejected_options_exit_before_processing_and_leave_no_output() {
    let tmp = tempfile::tempdir().unwrap();
    for (args, reason) in [
        (
            vec!["batch", "--stdin", "--dir", "missing"],
            "cannot be used with",
        ),
        (
            vec!["domain", "--text", "one", "--input", "missing"],
            "cannot be used with",
        ),
        (vec!["dataset", "check", "--fix"], "unexpected argument"),
        (vec!["eval", "--html", "--json"], "cannot be used with"),
        (
            vec!["compare", "absent", "--format", "yaml"],
            "invalid value",
        ),
        (
            vec!["enhance", "absent", "--format", "tsv"],
            "invalid value",
        ),
        (
            vec!["watch", "--directory", ".", "--interval", "0"],
            "invalid value",
        ),
        (
            vec![
                "pipeline", "--format", "human", "--output", "result", "text",
            ],
            "--output",
        ),
        (
            vec!["debug", "--output", "result", "--text", "text"],
            "--output",
        ),
    ] {
        let output = invoke(tmp.path(), &args);
        assert!(!output.status.success(), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?} emitted data");
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(diagnostic.contains(reason), "{args:?}: {diagnostic}");
        assert!(!tmp.path().join("result").exists());
    }
}

#[test]
fn explain_uses_the_selected_occurrence_and_its_actual_rule() {
    let tmp = tempfile::tempdir().unwrap();
    let text = "猫 hi@example.org or hi@example.org";
    let data = ok(
        tmp.path(),
        &["extract", "-m", "pattern", "-t", text, "--format", "json"],
    );
    let compact: Value = serde_json::from_slice(&data).unwrap();
    let hits = compact["entities"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_ne!(hits[0]["id"], hits[1]["id"]);
    for hit in hits {
        let output = ok(
            tmp.path(),
            &[
                "explain",
                "-m",
                "pattern",
                "-t",
                text,
                "--entity-id",
                hit["id"].as_str().unwrap(),
            ],
        );
        let report = String::from_utf8(output).unwrap();
        assert_eq!(report.matches("character offset)").count(), 2, "{report}");
        assert!(
            report.contains(&format!("start: {} (", hit["start"])),
            "{report}"
        );
        assert!(report.contains("rule: EMAIL"));
        assert!(!report.contains("Features:"));
    }
    assert!(!invoke(
        tmp.path(),
        &[
            "explain",
            "-m",
            "pattern",
            "-t",
            text,
            "--entity-id",
            "unknown"
        ]
    )
    .status
    .success());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn any_conflicting_artifact_blocks_the_entire_saved_batch(
        n in 2usize..7,
        conflict in 0usize..6,
        extension in prop::sample::select(vec!["ann","txt","anno-pair"]),
        array in any::<bool>(),
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let saved = ok(dir, &["extract", "-m", "pattern", "-t", "x@example.org", "--format","grounded"]);
        let document: Value = serde_json::from_slice(&saved).unwrap();
        let documents = vec![document; n];
        let input = if array {
            serde_json::to_string(&documents).unwrap()
        } else {
            documents.iter().map(Value::to_string).collect::<Vec<_>>().join("\n")
        };
        fs::write(dir.join("batch.json"), input).unwrap();
        let out = dir.join("out");
        fs::create_dir(&out).unwrap();
        let existing = out.join(format!("batch-{}.{}", 1 + conflict % n, extension));
        fs::write(&existing, b"reviewed content").unwrap();
        let result = invoke(dir, &["export","-i","batch.json","-o","out","-f","brat"]);
        prop_assert!(!result.status.success());
        prop_assert!(String::from_utf8_lossy(&result.stderr).contains("already exists"));
        prop_assert_eq!(fs::read(&existing).unwrap(), b"reviewed content");
        prop_assert_eq!(out.read_dir().unwrap().count(), 1);
    }
}

#[test]
fn model_comparison_json_and_jsonl_have_the_same_rows() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("input.txt"), "Contact hi@example.org").unwrap();
    let run = |format: &str| {
        ok(
            tmp.path(),
            &[
                "compare",
                "input.txt",
                "--models",
                "--model-list",
                "pattern,heuristic",
                "--format",
                format,
            ],
        )
    };
    let rows: Vec<Value> = serde_json::from_slice(&run("json")).unwrap();
    let lines = String::from_utf8(run("jsonl")).unwrap();
    let streamed: Vec<Value> = lines
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows, streamed);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["model"], "pattern");
    assert_eq!(rows[0]["entities"][0]["text"], "hi@example.org");
}

#[test]
fn saved_queries_and_evaluation_respect_the_destination_and_payload() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let text = "x@y.com and a@b.com";
    fs::write(
        dir.join("saved.json"),
        ok(
            dir,
            &[
                "extract", "-m", "pattern", "-t", text, "--format", "grounded",
            ],
        ),
    )
    .unwrap();
    for format in ["summary", "human", "json"] {
        let args = ["query", "saved.json", "--format", format];
        let expected = ok(dir, &args);
        let mut to_file = args.to_vec();
        to_file.extend(["-o", "report"]);
        assert!(ok(dir, &to_file).is_empty());
        let report = fs::read_to_string(dir.join("report")).unwrap();
        assert_eq!(
            report.trim_end(),
            std::str::from_utf8(&expected).unwrap().trim_end()
        );
        match format {
            "json" => assert_eq!(
                serde_json::from_str::<Vec<Value>>(&report).unwrap().len(),
                2
            ),
            "summary" => assert_eq!(report.trim(), "Found 2 entities:"),
            _ => assert!(report.contains(text.split_whitespace().next().unwrap())),
        }
    }
    let stdout = ok(
        dir,
        &[
            "eval",
            "-m",
            "pattern",
            "-t",
            "x@y.com",
            "--gold",
            "x@y.com:EMAIL:0:7",
            "--json",
            "--output",
            "score.json",
        ],
    );
    assert!(stdout.is_empty());
    let score: Value = serde_json::from_slice(&fs::read(dir.join("score.json")).unwrap()).unwrap();
    assert_eq!(score["f1"], 1.0);
    ok(
        dir,
        &["export", "-i", "saved.json", "-o", "out", "-f", "graph-csv"],
    );
    let edges = fs::read_to_string(dir.join("out/saved-edges.csv")).unwrap();
    assert_eq!(edges.lines().count(), 1, "invented edges: {edges}");
}

#[test]
fn compact_predictions_and_malformed_late_records_fail_before_writing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for format in ["json", "grounded"] {
        let record = ok(
            dir,
            &[
                "extract",
                "-m",
                "pattern",
                "-t",
                "🌍 x@y.com",
                "--format",
                format,
            ],
        );
        let mut data = serde_json::from_slice::<Value>(&record)
            .unwrap()
            .to_string();
        if format == "grounded" {
            data.push_str("\n{broken");
        }
        fs::write(dir.join("in.jsonl"), data).unwrap();
        let output = invoke(dir, &["export", "-i", "in.jsonl", "-o", "files"]);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("grounded"));
        assert!(!dir.join("files").exists());
    }
}

#[test]
fn profile_errors_precede_work_and_explicit_alias_invocations_override_them() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("review.toml"),
        "model = 'pattern'\nformat = 'tree'\n",
    )
    .unwrap();
    for command in ["extract", "x"] {
        let args = ["--config", "review", command, "--file", "absent.txt"];
        let output = invoke(dir, &args);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("format"));
        let output = ok(
            dir,
            &[
                command,
                "-t",
                "hi@example.org",
                "--config",
                "review",
                "--format",
                "json",
            ],
        );
        let data: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(data["provenance"]["model"], "pattern");
    }
    for spelling in ["dataset", "ds"] {
        let output = ok(
            dir,
            &[
                spelling,
                "ctx",
                "--model",
                "pattern",
                "-t",
                "hi@example.org",
                "--format",
                "json",
                "--config",
                "review",
            ],
        );
        assert!(String::from_utf8(output)
            .unwrap()
            .contains("hi@example.org"));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn query_bounds_and_labels_intersect(
        prefix in prop::sample::select(vec!["猫 ", "👩‍🔬 ", "e\u{301} ", ""]),
        lower in prop::option::of(0usize..28),
        upper in prop::option::of(0usize..28),
        label in prop::sample::select(vec![None, Some("EMAIL"), Some("DATE")]),
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let text = format!("{prefix}x@y.com and a@b.com");
        fs::write(dir.join("doc.json"), ok(dir, &["extract","-m","pattern","-t",&text,"--format","grounded"])).unwrap();
        let mut args = vec!["query","doc.json","--format","json"];
        let start = lower.map(|n| n.to_string());
        let end = upper.map(|n| n.to_string());
        if let Some(v) = &start { args.extend(["--start-offset",v]); }
        if let Some(v) = &end { args.extend(["--end-offset",v]); }
        if let Some(v) = label { args.extend(["--type",v]); }
        let out = invoke(dir,&args);
        if lower.zip(upper).is_some_and(|(a,b)| a>b) {
            prop_assert!(!out.status.success());
            prop_assert!(out.stdout.is_empty());
            prop_assert!(String::from_utf8_lossy(&out.stderr).contains("--start-offset"));
        } else {
            prop_assert!(out.status.success());
            let rows:Vec<Value> = serde_json::from_slice(&out.stdout).unwrap();
            let actual:Vec<_> = rows.iter().map(|r| r["surface"].as_str().unwrap()).collect();
            let expected:Vec<_> = ["x@y.com","a@b.com"].into_iter().filter(|email| {
                let offset = text[..text.find(email).unwrap()].chars().count();
                label != Some("DATE") && lower.is_none_or(|n| offset>=n) && upper.is_none_or(|n| offset+email.len()<=n)
            }).collect();
            prop_assert_eq!(actual,expected);
        }
    }
}

#[test]
fn query_keeps_one_sided_bounds_and_composes_type_with_range() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("doc.json"),
        ok(
            dir,
            &[
                "extract",
                "-m",
                "pattern",
                "-t",
                "猫 x@y.com and a@b.com",
                "--format",
                "grounded",
            ],
        ),
    )
    .unwrap();
    for (filters, expected) in [
        (vec!["--start-offset", "14"], vec!["a@b.com"]),
        (vec!["--end-offset", "9"], vec!["x@y.com"]),
        (
            vec![
                "--type",
                "DATE",
                "--start-offset",
                "0",
                "--end-offset",
                "21",
            ],
            vec![],
        ),
        (vec!["--start-offset", "2", "--end-offset", "8"], vec![]),
    ] {
        let mut args = vec!["query", "doc.json", "--format", "json"];
        args.extend(filters);
        let rows: Vec<Value> = serde_json::from_slice(&ok(dir, &args)).unwrap();
        assert_eq!(
            rows.iter()
                .map(|r| r["surface"].as_str().unwrap())
                .collect::<Vec<_>>(),
            expected
        );
    }
    for invalid in ["NaN", "inf", "1.01", "-0.01"] {
        let flag = format!("--min-confidence={invalid}");
        let result = invoke(dir, &["query", "doc.json", &flag, "--output", "report"]);
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(!dir.join("report").exists());
    }
}

// Exhaustively enumerate valid one-to-one pairings as an independent oracle
// for small groups of duplicate spans. Integer eighths are exact in f64.
fn max_unchanged(left: &[u8], right: &[u8], tolerance: u8) -> usize {
    let Some((&first, rest)) = left.split_first() else {
        return 0;
    };
    let mut best = max_unchanged(rest, right, tolerance);
    for (i, &candidate) in right.iter().enumerate() {
        if first.abs_diff(candidate) <= tolerance {
            let mut others = right.to_vec();
            others.remove(i);
            best = best.max(1 + max_unchanged(rest, &others, tolerance));
        }
    }
    best
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn compare_duplicate_scores_match_exhaustive_oracle(
        left in prop::collection::vec(0u8..=8, 0..6),
        right in prop::collection::vec(0u8..=8, 0..6),
        tolerance in 0u8..=3,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        for (file,scores) in [("a.json",&left),("b.json",&right)] {
            let rows: Vec<_> = scores.iter().map(|&s| serde_json::json!({"text":"Ada","type":"PER","start":0,"end":3,"confidence":f64::from(s)/8.0})).collect();
            fs::write(dir.join(file), serde_json::json!({"entities":rows}).to_string()).unwrap();
        }
        let epsilon = (f64::from(tolerance)/8.0).to_string();
        let compare = |a,b| -> Value { serde_json::from_slice(&ok(dir,&["compare",a,b,"--confidence-epsilon",&epsilon,"--format","json","--changes-only"])).unwrap() };
        let result = compare("a.json","b.json");
        let matched = max_unchanged(&left,&right,tolerance);
        prop_assert_eq!(result["unchanged"].as_u64(),Some(matched as u64));
        prop_assert_eq!(result["modified"].as_u64(),Some((left.len().min(right.len())-matched) as u64));
        prop_assert_eq!(result["added"].as_u64(),Some(right.len().saturating_sub(left.len()) as u64));
        prop_assert_eq!(result["removed"].as_u64(),Some(left.len().saturating_sub(right.len()) as u64));
        let identity = compare("a.json","a.json");
        prop_assert!(identity["diffs"].as_array().unwrap().is_empty());
    }
}

#[test]
fn comparison_rejects_partial_input_and_invalid_tolerances() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("bad.json"),r#"{"entities":[{"text":"Ada","type":"PER","start":0,"end":3,"confidence":1.0},{"text":"incomplete"}]}"#).unwrap();
    for (extra, diagnostic) in [
        (vec![], "entities[1]"),
        (vec!["--confidence-epsilon=NaN"], "confidence"),
        (vec!["--confidence-epsilon=1.1"], "confidence"),
    ] {
        fs::write(dir.join("report"), "existing report").unwrap();
        let mut args = vec!["compare", "bad.json", "bad.json", "--output", "report"];
        args.extend(extra);
        let result = invoke(dir, &args);
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains(diagnostic));
        assert_eq!(
            fs::read_to_string(dir.join("report")).unwrap(),
            "existing report"
        );
    }
}

#[test]
fn identical_duplicate_mentions_compare_equal_in_either_order() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut rows: Vec<_> = [0.2, 0.9]
        .into_iter()
        .map(|confidence| {
            serde_json::json!({
                "text":"Ada","type":"PER","start":0,"end":3,"confidence":confidence
            })
        })
        .collect();
    for name in ["original.json", "reversed.json"] {
        fs::write(
            dir.join(name),
            serde_json::json!({"entities":rows}).to_string(),
        )
        .unwrap();
        rows.reverse();
    }
    for other in ["original.json", "reversed.json"] {
        let report: Value = serde_json::from_slice(&ok(
            dir,
            &[
                "compare",
                "original.json",
                other,
                "--format",
                "json",
                "--changes-only",
            ],
        ))
        .unwrap();
        assert_eq!(report["unchanged"], 2);
        assert_eq!(report["modified"], 0);
        assert_eq!(report["diffs"], serde_json::json!([]));
    }
}

#[test]
fn saved_rdf_record_ids_survive_relative_and_absolute_input_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let row: Value = serde_json::from_slice(&ok(
        dir,
        &[
            "extract",
            "-m",
            "pattern",
            "-t",
            "mail me@example.com",
            "--format",
            "grounded",
        ],
    ))
    .unwrap();
    let input = dir.join("notes.jsonl");
    fs::write(&input, format!("{row}\n{row}\n")).unwrap();
    for (format, extension) in [("ntriples", "nt"), ("jsonld", "jsonld")] {
        for (source, out) in [
            ("notes.jsonl", "relative"),
            (input.to_str().unwrap(), "absolute"),
        ] {
            ok(dir, &["export", "-i", source, "-o", out, "-f", format]);
        }
        let read = |folder: &str, number| {
            fs::read_to_string(dir.join(format!("{folder}/notes-{number}.{extension}"))).unwrap()
        };
        for number in [1, 2] {
            assert_eq!(read("relative", number), read("absolute", number));
        }
        assert_ne!(read("relative", 1), read("relative", 2));
    }
}

#[test]
fn export_reads_a_whole_grounded_batch_and_preserves_its_tree() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for (folder, text) in [("early", "On 2026-11-18."), ("late", "On 2026-12-07.")] {
        fs::create_dir_all(dir.join("notes").join(folder)).unwrap();
        fs::write(dir.join(format!("notes/{folder}/report.txt")), text).unwrap();
    }
    ok(
        dir,
        &[
            "batch", "--dir", "notes", "--model", "pattern", "--format", "grounded", "--output",
            "saved",
        ],
    );
    let args = [
        "export",
        "--input",
        "saved",
        "--output",
        "saved/brat",
        "--format",
        "brat",
        "--overwrite",
    ];
    ok(dir, &args);
    ok(dir, &args);
    for (folder, date) in [("early", "2026-11-18"), ("late", "2026-12-07")] {
        let prefix = format!("saved/brat/{folder}/report");
        assert_eq!(
            fs::read_to_string(dir.join(format!("{prefix}.txt"))).unwrap(),
            format!("On {date}.")
        );
        assert!(fs::read_to_string(dir.join(format!("{prefix}.ann")))
            .unwrap()
            .contains(date));
    }
    assert!(!dir.join("saved/brat/brat").exists());
}

#[test]
fn duplicate_stdin_ids_can_stream_but_cannot_overwrite_a_saved_document() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let input = dir.join("rows.jsonl");
    fs::write(
        &input,
        r#"{"id":"first","text":"First."}
{"id":"notice","text":"Earlier edition."}
{"id":"notice","text":"Later edition."}
"#,
    )
    .unwrap();
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_anno"))
            .args([
                "batch", "--stdin", "--model", "pattern", "--format", "jsonl",
            ])
            .args(extra)
            .current_dir(dir)
            .stdin(fs::File::open(&input).unwrap())
            .output()
            .unwrap()
    };
    let streamed = run(&[]);
    assert!(streamed.status.success());
    assert_eq!(
        String::from_utf8(streamed.stdout).unwrap().lines().count(),
        3
    );

    let saved = run(&["--output", "out"]);
    assert!(!saved.status.success());
    assert!(String::from_utf8_lossy(&saved.stderr).contains("notice.jsonl"));
    assert!(!dir.join("out/first.jsonl").exists());
    assert!(!dir.join("out/notice.jsonl").exists());
}

#[test]
fn recursive_batch_rejects_file_directory_conflicts_before_writing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir_all(dir.join("notes/report.json")).unwrap();
    for file in ["first.txt", "report.txt", "report.json/second.txt"] {
        fs::write(dir.join("notes").join(file), "text").unwrap();
    }
    let result = invoke(
        dir,
        &[
            "batch", "--dir", "notes", "--output", "out", "--model", "pattern",
        ],
    );
    assert!(!result.status.success());
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("output directory") && error.contains("report.json"),
        "{error}"
    );
    assert!(!dir.join("out/first.json").exists());
}

#[test]
fn recursive_batch_preserves_relative_ids_and_excludes_its_output_tree() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir_all(dir.join("notes/letters/early")).unwrap();
    fs::create_dir_all(dir.join("notes/out")).unwrap();
    fs::write(dir.join("notes/report.txt"), "first").unwrap();
    fs::write(dir.join("notes/letters/early/report.txt"), "second").unwrap();
    fs::write(dir.join("notes/out/ignore.txt"), "previous output").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.join("notes"), dir.join("notes/letters/loop")).unwrap();
    let args = [
        "batch",
        "--dir",
        "notes",
        "--output",
        "notes/out",
        "--model",
        "pattern",
    ];
    ok(dir, &args);
    ok(dir, &args);
    for (id, text) in [("report", "first"), ("letters/early/report", "second")] {
        let bytes = fs::read(dir.join(format!("notes/out/{id}.json"))).unwrap();
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(doc["id"], id);
        assert_eq!(doc["text"], text);
    }
    assert!(!dir.join("notes/out/out").exists());
    fs::write(dir.join("notes/report.md"), "another report").unwrap();
    let duplicate = invoke(dir, &args);
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("Duplicate document id 'report'"));
}

#[test]
fn batch_refuses_a_hard_link_to_an_earlier_edition_before_writing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir(dir.join("notes")).unwrap();
    fs::create_dir(dir.join("out")).unwrap();
    fs::write(dir.join("notes/first.txt"), "First.").unwrap();
    fs::write(dir.join("notes/notice.txt"), "Later edition.").unwrap();
    fs::write(dir.join("archive"), "Earlier edition.").unwrap();
    fs::hard_link(dir.join("archive"), dir.join("out/notice.json")).unwrap();
    let args = ["batch", "--dir", "notes", "-o", "out", "-m", "pattern"];
    let result = invoke(dir, &args);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("multiple hard links"));
    assert_eq!(fs::read(dir.join("archive")).unwrap(), b"Earlier edition.");
    assert!(!dir.join("out/first.json").exists());
    fs::remove_file(dir.join("out/notice.json")).unwrap();
    ok(dir, &args);
    ok(dir, &args);
    assert_eq!(fs::read(dir.join("archive")).unwrap(), b"Earlier edition.");
}
