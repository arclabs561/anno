"""Replay automatic CLI selection and the explicit stock stack with isolated checkpoints."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from run import ORT_SHA256, digest, verify_assets, verify_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nuner_fallback_routing import BERT_CHECKPOINT, BERT_FILES, CHECKPOINT, FILES, text_sha


def stacked_assets(bert=True):
    checkpoints = [(CHECKPOINT, FILES)]
    if bert:
        checkpoints.append((BERT_CHECKPOINT, BERT_FILES))
    for checkpoint, hashes in checkpoints:
        repo, revision = checkpoint.split("@")
        yield repo.split("/")[-1], {
            "repo": repo, "revision": revision,
            "files": {name: {"remote": name, "sha256": sha} for name, sha in hashes.items()},
        }


@contextmanager
def offline_stack(models, *, bert, fetch=False):
    """Give StackedNER::default a fresh Hub cache, including only verified bytes."""
    with TemporaryDirectory(prefix="anno-stacked-hub-") as home:
        for name, spec in stacked_assets(bert):
            repo, revision = spec["repo"], spec["revision"]
            directory = models / name
            verify_assets(directory, spec, fetch)
            root = Path(home) / "hub" / ("models--" + repo.replace("/", "--"))
            snapshot = root / "snapshots" / revision
            snapshot.mkdir(parents=True)
            (root / "refs").mkdir()
            (root / "refs/main").write_text(revision)
            for name in spec["files"]:
                (snapshot / name).symlink_to((directory / name).resolve())
        yield offline_env(home)


def observe(worker, texts, bert, env, timeout=180, *, fallback=False):
    command = [str(worker.resolve()), "--default-with-bert" if bert else "--default-no-bert"]
    if fallback:
        command.append("--nuner-fallback")
    result = subprocess.run(command, env=env, input="".join(json.dumps(t) + "\n" for t in texts),
                            text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Default stack exited {result.returncode}: {result.stderr}")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    for text, row in zip(texts, rows, strict=True):
        if row["input_sha256"] != text_sha(text):
            raise ValueError("Different input digest or order")
        if len(row["spans"]) != len({tuple(s) for s in row["spans"]}):
            raise ValueError("Duplicate final typed span")
        expected = [["bert-onnx", "succeeded"]] if bert else []
        expected += [["nuner", "succeeded" if row["ran"] else "skipped"],
                     ["regex", "succeeded"], ["heuristic", "succeeded"]]
        if row["layers"] != expected:
            raise ValueError(f"Unexpected default stack: {row['layers']}")
    return rows


def offline_env(directory):
    # The caller may already have model directories configured for unrelated tests.
    hub = str(Path(directory) / "hub")
    excluded = {"BERT_ONNX_MODEL_PATH", "NUNER_MODEL_PATH", "GLINER_MODEL_DIR", "OTTER_CROSS_MODEL_DIR",
                "OTTER_BI_MODEL_DIR", "ANNO_GLINEREL_MODEL_DIR"}
    return {
        **{k: v for k, v in os.environ.items() if k not in excluded},
        "HF_HOME": directory, "HF_HUB_CACHE": hub, "HUGGINGFACE_HUB_CACHE": hub,
        "ANNO_CONFIG_DIR": directory, "ANNO_CACHE_DIR": directory, "HF_HUB_OFFLINE": "1",
        "ANNO_NO_DOWNLOADS": "1", "TOKENIZERS_PARALLELISM": "false",
        "GLINER_POLY_MODEL_PATH": str(Path(directory) / "absent-poly"),
        "GLINER25_MODEL_DIR": str(Path(directory) / "absent-25"),
        "GLINER2_PII_MODEL_DIR": str(Path(directory) / "absent-pii"),
    }


def check_plain_route(cli, case, env, expected):
    plan = json.loads(subprocess.check_output(
        [cli.resolve(), "models", "explain", "extract", "--json"], env=env, text=True, timeout=30))
    if plan["planned_first_attempt"] != expected:
        raise ValueError(f"Expected automatic selection {expected}, got {plan}")
    result = subprocess.run(
        [cli.resolve(), "extract", "--quiet", "--format", "json", "--text", case["text"]],
        env=env, capture_output=True, text=True, timeout=180)
    if expected is None:
        if result.returncode == 0 or "hf download protectai/bert-base-NER-onnx" not in result.stderr:
            raise ValueError(f"Missing trained NER assets did not produce a diagnosis: {result.stderr}")
        return
    if result.returncode:
        raise RuntimeError(f"Automatic extraction failed: {result.stderr}")
    record = json.loads(result.stdout)
    if record["provenance"]["runtime_model"] != expected:
        raise ValueError(f"Automatic extraction selected the wrong runtime: {record['provenance']}")
    if source_spans(record, case["text"]) != sorted(case["spans"]):
        raise ValueError(f"Unexpected {expected} typed spans for automatic extraction")


def check_contact_rules(cli, env):
    # CONTACT-only privacy has a dedicated fallback when the specialist is absent.
    for selector in ([], ["--model", "auto"]):
        plan = json.loads(subprocess.check_output(
            [cli.resolve(), "models", "explain", "privacy", "--types", "CONTACT", *selector, "--json"],
            env=env, text=True, timeout=30))
        if plan["planned_first_attempt"] != "contact-rules":
            raise ValueError(f"Expected the CONTACT rule route: {plan}")
        redacted = subprocess.check_output(
            [cli.resolve(), "--color", "never", "privacy", "--types", "CONTACT", "--action", "redact",
             *selector, "--text", "Email ada@example.org."], env=env, text=True, timeout=30)
        if redacted != "Email [CONTACT_1].\n":
            raise ValueError(f"Unexpected CONTACT-only redaction for {selector}")


def check_mixed_privacy(cli, env):
    text = "Marie Curie worked in Paris. 1990-05-04. ada@example.org."
    types = ["--types", "PERSON,DOB,CONTACT"]
    plan = json.loads(subprocess.check_output(
        [cli.resolve(), "models", "explain", "privacy", *types, "--json"], env=env, text=True, timeout=30))
    if plan["planned_first_attempt"] != "bert-onnx":
        raise ValueError(f"Unexpected automatic mixed privacy preflight: {plan}")
    expected = "[PERSON_1] worked in Paris. [DOB_1]. [CONTACT_1].\n"
    for categories in ([], types):
        redacted = subprocess.check_output(
            [cli.resolve(), "privacy", "--action", "redact", *categories, "--text", text],
            env=env, text=True, timeout=180)
        if redacted != expected:
            raise ValueError(f"Unexpected automatic BERT and rules redaction for {categories}")


def source_spans(record, text):
    spans = []
    for entity in record["entities"]:
        start, end = entity["start"], entity["end"]
        if not 0 <= start < end <= len(text) or text[start:end] != entity["text"]:
            raise ValueError(f"CLI surface and character offsets disagree: {entity}")
        spans.append([start, end, entity["type"]])
    return sorted(spans)


def extract_with_explained_stack(cli, text, env, expected_layers):
    """Compare offline preflight, actual provenance, and independently expected layers."""
    plan = json.loads(subprocess.check_output(
        [cli.resolve(), "models", "explain", "extract", "--model", "stacked", "--json"],
        env=env, text=True, timeout=30))
    if plan["planned_first_attempt"] != "stacked":
        raise ValueError(f"Expected explicit stacked preflight: {plan}")
    planned = [layer["model"] for layer in plan["stacked_layers"] if layer["eligible"]]
    # The CLI selector for the regex backend is named pattern.
    layers = ["regex" if name == "pattern" else name for name in planned]
    if layers != expected_layers:
        raise ValueError(f"Preflight proposed {layers}, expected {expected_layers}")

    record = json.loads(subprocess.check_output(
        [cli.resolve(), "extract", "--model", "stacked", "--quiet", "--format", "json", "--text", text],
        env=env, text=True, timeout=180))
    runtime = record["provenance"]["runtime_model"]
    if runtime != "stacked(" + "+".join(layers) + ")":
        raise ValueError(f"Explicit stack selected {runtime}, preflight proposed {layers}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--aggregate", action="store_true", help="Write counts for a shared receipt")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    verify_runtime(args.worker)
    verify_runtime(args.cli)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    cases = json.loads(Path(__file__).with_name("stacked-cases.json").read_text())
    report = {"revision": subprocess.check_output(
        ["git", "-C", Path(__file__).parent, "rev-parse", "HEAD"], text=True).strip(),
        "worker_sha256": digest(args.worker), "cli_sha256": digest(args.cli), "ort_sha256": ORT_SHA256,
        "nuner": CHECKPOINT, "bert": BERT_CHECKPOINT, "runs": {}}
    with TemporaryDirectory(prefix="anno-empty-stack-") as home:
        env = offline_env(home)
        check_plain_route(args.cli, cases[0], env, None)
        check_contact_rules(args.cli, env)
        extract_with_explained_stack(args.cli, cases[0]["text"], env, ["regex", "heuristic"])
        report["empty_cache"] = {"automatic_selection": None, "explicit_stack": "stacked(regex+heuristic)",
                                 "contact_only_privacy": "contact-rules"}
    for bert in (False, True):
        name = "with_bert" if bert else "without_bert"
        with offline_stack(args.models, bert=bert, fetch=args.fetch) as env:
            rows = observe(args.worker, [c["text"] for c in cases], bert, env)
            fallback_rows = observe(args.worker, [c["text"] for c in cases], bert, env, fallback=True)
            for case, row, opt_in in zip(cases, rows, fallback_rows, strict=True):
                stock_spans = case["spans"] if bert else case.get("without_bert_stock_spans", case["spans"])
                if row["ran"] != case["nuner_ran"] or sorted(row["spans"]) != sorted(stock_spans):
                    raise ValueError(f"Default stack differs for {name}: {row}")
                if opt_in["ran"] != (case["nuner_ran"] or not bert):
                    raise ValueError(f"Unexpected NuNER fallback decision for {name}: {opt_in}")
                if sorted(opt_in["spans"]) != sorted(case["spans"]):
                    raise ValueError(f"Unexpected NuNER fallback spans for {name}: {opt_in}")
            case = cases[0]
            automatic_model = "bert-onnx" if bert else "nuner"
            check_plain_route(args.cli, case, env, automatic_model)
            if bert:
                check_mixed_privacy(args.cli, env)
            record = extract_with_explained_stack(
                args.cli, case["text"], env, [layer for layer, _ in rows[0]["layers"]])
            runtime = record["provenance"]["runtime_model"]
            if not bert:
                # NuNER works in this cache, but an explicit BERT request must fail.
                explicit = subprocess.run(
                    [args.cli.resolve(), "extract", "--model", "bert-onnx", "--format", "json",
                     "--text", case["text"]], env={**env, "BERT_ONNX_MODEL_PATH": BERT_CHECKPOINT.split("@")[0]},
                    capture_output=True, text=True, timeout=180)
                if explicit.returncode == 0 or BERT_CHECKPOINT.split("@")[0] not in explicit.stderr:
                    raise ValueError("Missing explicit BERT checkpoint silently fell back or lacked a diagnosis")
            spans = source_spans(record, case["text"])
            if spans != sorted(rows[0]["spans"]):
                raise ValueError(f"Explicit stack CLI spans differ for {name}: {spans}")

        if args.aggregate:
            report["runs"][name] = {
                "cases_completed": len(rows), "stock_nuner_calls": sum(row["ran"] for row in rows),
                "fallback_nuner_calls": sum(row["ran"] for row in fallback_rows),
                "stock_predicted_entities": sum(len(row["spans"]) for row in rows),
                "fallback_predicted_entities": sum(len(row["spans"]) for row in fallback_rows),
                "cli_predicted_entities": len(spans),
            }
        else:
            report["runs"][name] = {"layers": rows, "fallback_layers": fallback_rows,
                                   "cli_runtime": runtime, "cli_spans": spans}
        report["runs"][name]["automatic_model"] = automatic_model
        if bert:
            report["runs"][name]["mixed_privacy_redaction_cases"] = 2
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
