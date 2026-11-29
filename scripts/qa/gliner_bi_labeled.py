"""Score a local GLiNER Bi export on Anno's frozen English CrossNER music and politics panels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ner_defaults_panel import CROSS_REV, LABELS, PROMPT, SOURCES, enrolled, file_sha


def metrics(tp, fp, fn):
    return {
        "gold": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def extract(binary, export, precision, labels, text):
    result = subprocess.run(
        [binary, "extract", "--model", "gliner-poly", "--format", "json",
         "--extract-types", ",".join(labels), "--threshold", "0.5", "--text", text],
        capture_output=True, text=True, check=True,
        env={**os.environ, "GLINER_POLY_MODEL_PATH": str(export),
             "ANNO_NO_DOWNLOADS": "1", "HF_HUB_OFFLINE": "1"},
    )
    row = json.loads(result.stdout)
    provenance = row["provenance"]
    if provenance["runtime_model"] != "gliner_poly" or provenance["checkpoint"] != str(export):
        raise ValueError("Unexpected GLiNER Bi producer or checkpoint")
    version = f"gliner-poly-{export}-" + ("q" if precision == "int8" else "fp32")
    if provenance.get("runtime_model_version") != version:
        raise ValueError(f"Loaded model version differs from {version}")
    if row["source_map"]["analyzed_sha256"] != hashlib.sha256(text.encode()).hexdigest():
        raise ValueError("Predictions belong to a different input")
    predictions = set()
    for entity in row["entities"]:
        start, end, kind = entity["start"], entity["end"], entity["type"].lower()
        if not 0 <= start < end <= len(text) or text[start:end] != entity["text"]:
            raise ValueError("Predicted offsets do not reopen the source surface")
        predictions.add((start, end, PROMPT.get(kind, kind)))
    if len(predictions) != len(row["entities"]):
        raise ValueError("Duplicate typed span in CLI output")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "export", "data-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--fetch", action="store_true", help="retrieve missing pinned test files")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    export = args.export.resolve(strict=True)
    inventory = json.loads((export / "anno_poly_export.json").read_text())
    config = json.loads((export / "gliner_config.json").read_text())
    int8 = args.precision == "int8"
    if (inventory.get("quantized", False) is not int8 or inventory["schema_version"] != (2 if int8 else 1)
            or inventory["label_input"] != "embeddings"
            or config["max_width"] != 12):
        raise ValueError(f"Expected a width-12 {args.precision} split export")
    suffix = "_quantized.onnx" if int8 else ".onnx"
    files = ("gliner_config.json", "anno_poly_export.json", "model" + suffix, "label_encoder" + suffix,
             "tokenizer.json", "label_tokenizer.json", *inventory["external_data"])
    report = {
        "precision": args.precision, "dataset": "CrossNER", "dataset_revision": CROSS_REV, "threshold": 0.5,
        "binary_sha256": file_sha(args.binary), "export_sha256": {f: file_sha(export / f) for f in files},
        "panels": {},
    }
    totals = [0, 0, 0]
    for cell in ("music", "politics"):
        panel = enrolled(cell, args.data_dir, args.fetch)
        signature = hashlib.sha256()
        counts = [0, 0, 0]
        for _, index, text, gold in panel:
            signature.update(json.dumps([index, text, sorted(gold)], separators=(",", ":")).encode() + b"\n")
            predicted = extract(args.binary.resolve(), export, args.precision, LABELS[cell], text)
            for i, spans in enumerate((gold & predicted, predicted - gold, gold - predicted)):
                counts[i] += len(spans)
        report["panels"][cell] = {
            "examples": len(panel), "labels": LABELS[cell], "source_sha256": SOURCES[cell][1],
            "ordered_gold_sha256": signature.hexdigest(), **metrics(*counts),
        }
        totals = [a + b for a, b in zip(totals, counts, strict=True)]
    report["combined"] = metrics(*totals)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
