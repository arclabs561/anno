"""Replay source-aligned CRF and HMM predictions and compare exact spans."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

TYPES = ("PER", "ORG", "LOC")
ENGINE_REVISION = "ade9454946fa0c33638d7f7d41367816ddede3f8"
SEED = 90493
DRAWS = 2000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_gold(row):
    words, tags, text = row["tokens"], row["tags"], row["text"]
    if " ".join(words) != text or sha(text.encode()) != row["sha"]:
        raise ValueError(f"source reconstruction mismatch in {row['id']}")
    spans = []
    position = 0
    for word, tag in zip(words, tags, strict=True):
        end = position + len(word)
        if not word or text[position:end] != word:
            raise ValueError(f"invalid token position in {row['id']}")
        if tag != "O":
            prefix, label = tag.split("-", 1)
            if label not in TYPES:
                raise ValueError(f"unprojected tag in {row['id']}")
            if prefix == "B":
                spans.append([position, end, label])
            elif prefix == "I" and spans and spans[-1][1:] == [position - 1, label]:
                spans[-1][1] = end
            else:
                raise ValueError(f"invalid BIO path in {row['id']}")
        position = end + 1
    if spans != row["gold"]:
        raise ValueError(f"gold offsets or label mismatch in {row['id']}")
    return {tuple(span) for span in spans}


def counts(gold, output):
    return [len(gold & output), len(output - gold), len(gold - output)]


def scores(values):
    tp, fp, fn = map(int, values)

    def ratio(n, d):
        return round(100 * n / d, 4) if d else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def f1(c):
    tp, fp, fn = c.T
    denominator = 2 * tp + fp + fn
    return np.divide(
        200.0 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=float),
        where=denominator != 0,
    )


def evaluate(probe, panel, paths):
    source_bytes = panel.read_bytes()
    rows = [json.loads(line) for line in source_bytes.splitlines()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected unique, nonempty evaluation panel")
    gold = [source_gold(row) for row in rows]
    inputs = "".join(
        json.dumps({"id": r["id"], "text": r["text"]}) + "\n" for r in rows
    )
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(rows), size=(DRAWS, len(rows)))
    models, boot = {}, {}
    for key, path in paths.items():
        backend, _ = key.split("_", 1)
        replay = subprocess.run(
            [probe, backend, path],
            input=inputs,
            text=True,
            capture_output=True,
            check=True,
        )
        per_type = {t: [] for t in (*TYPES, "micro")}
        excluded = {}
        positions = []
        for row, truth, line in zip(
            rows, gold, replay.stdout.splitlines(), strict=True
        ):
            response = json.loads(line)
            if row["id"] != response["id"] or row["sha"] != response["source_sha256"]:
                raise ValueError("native row identity mismatch")
            spans = [tuple(s) for s in response["spans"]]
            if len(set(spans)) != len(spans):
                raise ValueError("duplicate emitted entity")
            for a, b, t in spans:
                if not 0 <= a < b <= len(row["text"]):
                    raise ValueError("native interval out of bounds")
                if t not in TYPES:
                    excluded[t] = excluded.get(t, 0) + 1
            positions.append([row["id"], response["spans"]])
            output = {span for span in spans if span[2] in TYPES}
            per_type["micro"].append(counts(truth, output))
            for t in TYPES:
                per_type[t].append(
                    counts(
                        {s for s in truth if s[2] == t},
                        {s for s in output if s[2] == t},
                    )
                )
        by_sentence = np.asarray(per_type["micro"])
        boot[key] = f1(by_sentence[draws].sum(axis=1))
        models[key] = {
            "checkpoint_sha256": sha(path.read_bytes()),
            "predictions_sha256": sha(
                json.dumps(positions, separators=(",", ":")).encode()
            ),
            "scores": {t: scores(np.sum(c, axis=0)) for t, c in per_type.items()},
            "excluded_prediction_counts": excluded,
        }
    delta = {}
    for model in ("crf", "hmm"):
        new, old = model + "_fitted", model + "_shipped"
        diff = boot[new] - boot[old]
        delta[model] = {
            "fitted_minus_shipped_points": round(
                models[new]["scores"]["micro"]["f1"]
                - models[old]["scores"]["micro"]["f1"],
                4,
            ),
            "paired_interval": list(np.percentile(diff, [2.5, 97.5]).round(4)),
        }
    return {
        "engine_revision": ENGINE_REVISION,
        "probe_sha256": sha(probe.read_bytes()),
        "panel_sha256": sha(source_bytes),
        "sentences": len(rows),
        "gold_mentions": sum(map(len, gold)),
        "bootstrap": {"unit": "sentence", "draws": DRAWS, "seed": SEED},
        "models": models,
        "differences": delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    for model in ("crf", "hmm"):
        for version in ("shipped", "fitted"):
            parser.add_argument("--" + model + "-" + version, type=Path, required=True)
    args = parser.parse_args()
    paths = {
        key: value
        for key, value in vars(args).items()
        if key.startswith(("crf_", "hmm_"))
    }
    result = evaluate(args.probe, args.panel, paths)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
