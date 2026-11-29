"""Prepare the reviewed GLiNER Bi Large source and check its CPU split-graph export."""
import argparse
import json
import os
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


def integer_weight_matmuls(path):
    """Count integer matrix multiplications that consume an 8-bit weight initializer."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    weights = {value.name for value in graph.initializer
               if value.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)}
    count = sum(node.op_type == "MatMulInteger" and len(node.input) > 1 and node.input[1] in weights
                for node in graph.node)
    if not count:
        raise ValueError(f"No integer matrix multiplications with 8-bit weights in {path.name}")
    return count


def replay(binary, source, export, receipt, specs, quantized=False):
    verify_runtime(binary)
    inventory = json.loads((export / "anno_poly_export.json").read_text())
    cfg = json.loads((export / "gliner_config.json").read_text())
    precision = "int8" if quantized else "fp32"
    if (cfg["model_id"] != str(source.resolve()) or cfg["max_width"] != 12
            or cfg["labels_encoder"] != specs["labels_tokenizer"]["repo"]
            or inventory["label_input"] != "embeddings"
            or inventory["schema_version"] != (2 if quantized else 1)
            or inventory.get("quantized", False) is not quantized):
        raise ValueError(f"Expected the width-12 Large {precision} split export")
    suffix = "_quantized.onnx" if quantized else ".onnx"
    graphs = ["model" + suffix, "label_encoder" + suffix]
    matmuls = {name: integer_weight_matmuls(export / name) for name in graphs} if quantized else {}
    files = {*graphs, "tokenizer.json", "label_tokenizer.json",
             "gliner_config.json", "anno_poly_export.json", *inventory["external_data"]}
    backend = {"backend": "gliner-poly", "env": "GLINER_POLY_MODEL_PATH", "runtime_model": "gliner_poly"}
    text = "Marie Curie worked in Paris."
    cases = [
        {"text": text, "labels": ["person", "location"], "entities": [[0, 11, "PER"], [22, 27, "LOC"]]},
        {"text": text, "labels": ["location"], "entities": [[22, 27, "LOC"]]},
    ]
    # The runtime can only see the graphs selected by this inventory. In particular,
    # a fallback to the conventional FP32 filenames cannot pass the INT8 check.
    with TemporaryDirectory(dir=export.parent, prefix=f"large-{precision}-") as isolated:
        runtime = Path(isolated).resolve()
        for name in files:
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts or (quantized and name in ("model.onnx", "label_encoder.onnx")):
                raise ValueError(f"Unexpected file in {precision} inventory: {name}")
            target = runtime / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(export / rel, target)
        mode = "q" if quantized else "fp32"
        backend["runtime_model_version"] = f"gliner-poly-{runtime}-{mode}"
        observations = [check_case(binary, runtime, backend, case) for case in cases]
    receipt.write_text(json.dumps({
        "sources": {name: spec["repo"] + "@" + spec["revision"] for name, spec in specs.items()},
        "precision": precision, "integer_weight_matmuls": matmuls,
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
    run.add_argument("--quantized", action="store_true")
    args = parser.parse_args()
    specs = json.loads((HERE / "sources.json").read_text())
    if args.operation == "prepare":
        prepare_source(args.source, specs, args.fetch)
    else:
        replay(args.binary, args.source, args.export, args.receipt, specs, args.quantized)
