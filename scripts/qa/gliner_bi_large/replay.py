"""Prepare the reviewed GLiNER Bi Large source and check its CPU split-graph export."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "checkpoint_replay"))
from _prepare_snapshot import matches, pinned_inputs, prepare
from run import check_case, digest, verify_runtime


def prepare_source(directory, specs, fetch):
    if fetch:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as scratch:
            for group, spec in specs.items():
                download = Path(scratch) / group
                files = {name: {"sha256": sha} for name, sha in spec["files"].items()}
                prepare(download, spec["repo"], spec["revision"], files)
                target = directory if group == "source" else directory / group
                pinned_inputs(download, target, spec["files"])
    allowed = set()
    for group, spec in specs.items():
        root = directory if group == "source" else directory / group
        files = {name: {"sha256": sha} for name, sha in spec["files"].items()}
        for name, pin in files.items():
            path = root / name
            if path.is_symlink() or not matches(path, pin):
                raise ValueError(f"Missing or incorrect Large export input: {path}")
            allowed.add(path)
    # GLiNER discovers optional weights and config sidecars in its model directory.
    # Keep the source-only Actions cache free of those as well as Hub metadata.
    for path in directory.rglob("*"):
        if path.is_symlink() or (path.is_file() and path not in allowed):
            raise ValueError(f"Unexpected Large export input: {path}")


def replay(binary, source, export, receipt, specs):
    verify_runtime(binary)
    inventory = json.loads((export / "anno_poly_export.json").read_text())
    cfg = json.loads((export / "gliner_config.json").read_text())
    if (cfg["model_id"] != str(source.resolve()) or cfg["max_width"] != 12
            or inventory["label_input"] != "embeddings" or inventory.get("quantized")):
        raise ValueError("Expected the width-12 Large FP32 split export")
    files = {"model.onnx", "label_encoder.onnx", "tokenizer.json", "label_tokenizer.json",
             "gliner_config.json", "anno_poly_export.json", *inventory["external_data"]}
    backend = {"backend": "gliner-poly", "env": "GLINER_POLY_MODEL_PATH", "runtime_model": "gliner_poly"}
    text = "Marie Curie worked in Paris."
    cases = [
        {"text": text, "labels": ["person", "location"], "entities": [[0, 11, "PER"], [22, 27, "LOC"]]},
        {"text": text, "labels": ["location"], "entities": [[22, 27, "LOC"]]},
    ]
    observations = [check_case(binary, export.resolve(), backend, case) for case in cases]
    receipt.write_text(json.dumps({
        "sources": {name: spec["repo"] + "@" + spec["revision"] for name, spec in specs.items()},
        "source_manifest_sha256": digest(HERE / "sources.json"), "binary_sha256": digest(binary),
        "export_sha256": {name: digest(export / name) for name in sorted(files)},
        "cases": [{"labels": case["labels"], **result} for case, result in zip(cases, observations, strict=True)],
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("--fetch", action="store_true")
    run = sub.add_parser("check")
    for name in ("binary", "source", "export", "receipt"):
        run.add_argument(name, type=Path)
    args = parser.parse_args()
    specs = json.loads((HERE / "sources.json").read_text())
    if args.operation == "prepare":
        prepare_source(args.source, specs, args.fetch)
    else:
        replay(args.binary, args.source, args.export, args.receipt, specs)
