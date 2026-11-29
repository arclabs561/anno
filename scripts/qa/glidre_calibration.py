# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fixed-cohort, supplied-vertex GLiDRE diagnosis. See README for pinned inputs."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HASHES = {
    "dev": "051ee1d057204a5d08ef5502beacdadf191245b5eaf0e29ec2c607cf002c016f",
    "test": "ea673b7ef91e16510d7eb88863d3903e47318dc5653ef361266f27ae3b84723c",
    "schema": "5ecf4e5e55c179fc83a3a3d19baa01efffecb26ba5edc0b4ac5a54ddf61fe3de",
}
SALT = "anno-glidre-grounded-v2"
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
ARMS = ["uppercase", "official"]
SOURCE_REV = "1a830bb2154fc503c968081e4d583d320fa5c309"
MODEL_REV = "1881f8126342d47ac4b9b1c7049d4af99424d8f3"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def source(name):
    path = args.schema if name == "schema" else args.data / (name + ".json")
    raw = path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    if digest(raw) != HASHES[name]:
        raise ValueError(f"Source SHA-256 mismatch: {path}")
    return json.loads(raw)


def ranked(doc, salt):
    return digest((salt + "\0" + doc["title"]).encode())


def doc_hash(doc):
    data = {k: doc[k] for k in ("title", "sents", "vertexSet")}
    return digest(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())


def enrollment():
    dev, test = source("dev"), source("test")
    assert not ({r["title"] for r in dev} & {r["title"] for r in test})
    old = sorted(dev, key=lambda doc: ranked(doc, "anno-glidre-redocred-dev-v1"))[:6]
    excluded = {d["title"] for d in old}
    selected = {}
    for split, docs, count in [("dev", dev, 8), ("test", test, 16)]:
        indices = sorted(
            range(len(docs)), key=lambda n: ranked(docs[n], SALT + "-" + split)
        )
        indices = [i for i in indices if docs[i]["title"] not in excluded][:count]
        selected[split] = [
            {"index": i, "title": docs[i]["title"], "input_sha256": doc_hash(docs[i])}
            for i in indices
        ]
    write(
        args.out / "enrollment.json",
        {
            "study": SALT,
            "sample": selected,
            "split_sha256": HASHES,
            "source_revision": SOURCE_REV,
            "checkpoint_revision": MODEL_REV,
            "label_count": 96,
            "prompt_arms": ARMS,
            "thresholds": THRESHOLDS,
            "baseline": {"arm": "uppercase", "threshold": 0.30},
            "selection": "Max dev micro F1, then precision, then baseline wording, then larger threshold",
            "rejections": "No replacements. Count unseen gold edges as misses in all-enrolled micro scores.",
            "comparison": "Both arms score every ordered pair, including self-pairs, with all 96 predicates; report predicted count and matched per-document output budget.",
        },
    )


def npz_path(split, idx, arm):
    return args.scratch / f"{split}-{idx}-{arm}.npz"


def prompts(arm):
    schema = source("schema")
    if arm == "uppercase":
        schema = {r: label.upper().replace(" ", "_") for r, label in schema.items()}
    assert len(schema) == len(set(schema.values())) == 96
    return schema


def infer(split, arms):
    import subprocess

    import numpy as np
    import torch

    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_REV:
        raise ValueError(f"Unexpected GLiDRE source revision: {revision}")
    if digest((args.model / "glidre_config.json").read_bytes()) != cfg_hash:
        raise ValueError("Unexpected GLiDRE checkpoint configuration")
    weights_hash = hashlib.sha256()
    with (args.model / "pytorch_model.bin").open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            weights_hash.update(block)
    if (
        weights_hash.hexdigest()
        != "85ad27c58fb9617f56b7ba7b0c4ab380784097ccb2380a28c5372de0039f919f"
    ):
        raise ValueError("GLiDRE checkpoint SHA-256 mismatch")
    sys.path.insert(0, str(args.upstream))
    from glidre import GLiDRE

    spec = importlib.util.spec_from_file_location(
        "anno_glidre", args.anno / "crates/anno-cli/src/cli/commands/glidre.py"
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    model = GLiDRE.from_pretrained(str(args.model), strict=True).to("cpu").eval()
    assert model.config.loss not in {"atloss", "afloss"}, (
        "This experiment needs a fixed decision threshold."
    )
    batch_logits = []

    def capture(_module, _inputs, output):
        batch_logits.append(torch.sigmoid(output.logits[0]).detach().cpu().numpy())

    hook = model.model.register_forward_hook(capture)
    docs = source(split)
    for entry in json.loads((args.out / "enrollment.json").read_text())["sample"][
        split
    ]:
        idx = entry["index"]
        doc = {k: docs[idx][k] for k in ("title", "sents", "vertexSet")}
        assert doc_hash(doc) == entry["input_sha256"]
        for arm in dict.fromkeys(arms):
            schema = prompts(arm)
            batch_logits.clear()
            path = npz_path(split, idx, arm)
            try:
                prediction = adapter.predict(
                    model, doc, adapter.schema_labels(schema), 0.30
                )
            except ValueError as exc:
                if "words exceed the GLiDRE limit" not in str(
                    exc
                ) and "truncated the document" not in str(exc):
                    raise
                np.savez_compressed(path, rejection=np.array(str(exc)))
                continue
            assert len(batch_logits) == 1
            n = len(doc["vertexSet"])
            scores = batch_logits[0].reshape(n, n, len(schema))
            assert np.isfinite(scores).all()
            labels = list(schema)
            raw = {
                (int(h), int(t), labels[r]): float(scores[h, t, r])
                for h, t, r in np.argwhere(scores > 0.30)
            }
            decoded = {
                (r["h"], r["t"], r["r"]): r["score"] for r in prediction["labels"]
            }
            assert raw == decoded, entry
            np.savez_compressed(path, scores=scores)
        print(f"{split} {idx} {doc['title']}", file=sys.stderr, flush=True)
    hook.remove()


def read_scores(split, arm):
    import numpy as np

    docs = source(split)
    schema = list(prompts(arm))
    recs = []
    for entry in json.loads((args.out / "enrollment.json").read_text())["sample"][
        split
    ]:
        doc = docs[entry["index"]]
        gold = {(r["h"], r["t"], schema.index(r["r"])) for r in doc["labels"]}
        with np.load(npz_path(split, entry["index"], arm)) as data:
            scores = data.get("scores")
            reason = str(data["rejection"]) if scores is None else None
        recs.append((doc, gold, scores, reason))
    return recs


def metric(gold, pred, tp):
    return {
        "gold": gold,
        "pred": pred,
        "tp": tp,
        "fp": pred - tp,
        "fn": gold - tp,
        "precision": tp / pred if pred else 0,
        "recall": tp / gold if gold else 0,
        "micro_f1": 2 * tp / (gold + pred) if gold + pred else 0,
    }


def decisions(scores, threshold):
    import numpy as np

    return set() if scores is None else set(map(tuple, np.argwhere(scores > threshold)))


def measure(records, threshold):
    n_gold = n_pred = tp = 0
    for _, gold, scores, _ in records:
        pred = decisions(scores, threshold)
        n_gold += len(gold)
        n_pred += len(pred)
        tp += len(pred & gold)
    return metric(n_gold, n_pred, tp)


def verify_with_anno(records, threshold):
    from runpy import run_path

    scorer = run_path(str(args.anno / "crates/anno-eval/examples/docred/score.py"))[
        "score"
    ]
    labels = list(prompts("official"))
    documents = []
    predictions = []
    for doc, _, scores, _ in records:
        documents.append(doc)
        edges = [
            {"h": int(h), "t": int(t), "r": labels[r]}
            for h, t, r in decisions(scores, threshold)
        ]
        predictions.append(
            {**{k: doc[k] for k in ("title", "sents", "vertexSet")}, "labels": edges}
        )
    result = scorer(documents, predictions, "supplied")
    own = measure(records, threshold)
    assert (
        result["gold_relations"],
        result["predicted_relations"],
        result["matched_relations"],
    ) == (own["gold"], own["pred"], own["tp"])
    return {
        k: result[k]
        for k in (
            "documents",
            "gold_clusters",
            "exact_clusters",
            "gold_relations",
            "predicted_relations",
            "matched_relations",
            "micro_f1",
        )
    }


def freeze():
    grid = []
    for arm in ARMS:
        records = read_scores("dev", arm)
        grid += [
            {"arm": arm, "threshold": t, **measure(records, t)} for t in THRESHOLDS
        ]
    best = max(
        grid,
        key=lambda r: (
            r["micro_f1"],
            r["precision"],
            r["arm"] == "uppercase",
            r["threshold"],
        ),
    )
    write(
        args.out / "frozen.json",
        {
            "enrollment_sha256": digest((args.out / "enrollment.json").read_bytes()),
            "arm": best["arm"],
            "threshold": best["threshold"],
            "dev": best,
            "grid": grid,
        },
    )


def evaluation():
    import numpy as np

    frozen = json.loads((args.out / "frozen.json").read_text())
    assert frozen["enrollment_sha256"] == digest(
        (args.out / "enrollment.json").read_bytes()
    )
    baseline = read_scores("test", "uppercase")
    selected = read_scores("test", frozen["arm"])
    labels = list(prompts("official"))
    stage = Counter()
    errors = Counter()
    separation = {"same_sentence": Counter(), "cross_sentence_only": Counter()}
    misses = Counter()
    rows = []
    for (doc, gold, scores, reason), (_, _, base_scores, _) in zip(
        selected, baseline, strict=True
    ):
        bp = decisions(base_scores, 0.3)
        sp = decisions(scores, frozen["threshold"])
        budget_tp = 0
        if len(bp) and scores is not None:
            ranked_indices = np.argsort(-scores.flatten(), kind="stable")[: len(bp)]
            budget_tp = len(
                set(zip(*np.unravel_index(ranked_indices, scores.shape))) & gold
            )
        rows.append(
            {
                "title": doc["title"],
                "rejection": reason,
                "baseline": metric(len(gold), len(bp), len(bp & gold)),
                "frozen": metric(len(gold), len(sp), len(sp & gold)),
                "matched_budget_tp": budget_tp,
            }
        )
        sent = [{m["sent_id"] for m in v} for v in doc["vertexSet"]]
        emitted_pairs = {(h, t) for h, t, _ in sp}
        for h, t, r in gold:
            group = separation[
                "same_sentence" if sent[h] & sent[t] else "cross_sentence_only"
            ]
            group["gold"] += 1
            group["baseline_tp"] += int((h, t, r) in bp)
            group["frozen_tp"] += int((h, t, r) in sp)
            if (h, t, r) in sp:
                continue
            misses[labels[r]] += 1
            if (t, h, r) in sp:
                errors["reverse_direction_predicate_emitted"] += 1
            elif (h, t) in emitted_pairs:
                errors["correct_pair_other_predicates_only"] += 1
            else:
                errors["no_prediction_on_correct_pair_or_reversed_predicate"] += 1
            if scores is None:
                stage["unrepresentable"] += 1
            else:
                rank = 1 + int((scores[h, t, :] > scores[h, t, r]).sum())
                stage[
                    "highest_scoring_predicate"
                    if rank == 1
                    else "rank_2_to_5"
                    if rank <= 5
                    else "rank_6_or_worse"
                ] += 1
    rng = np.random.default_rng(20261128)
    draws = rng.integers(0, len(rows), size=(3000, len(rows)))

    def sampled(key):
        counts = np.array([[r[key][k] for k in ("gold", "pred", "tp")] for r in rows])
        g, p, tp = counts[draws].sum(axis=1).T
        return np.divide(
            2 * tp, g + p, out=np.zeros_like(tp, dtype=float), where=g + p > 0
        )

    delta = sampled("frozen") - sampled("baseline")
    write(
        args.out / "holdout.json",
        {
            "frozen_sha256": digest((args.out / "frozen.json").read_bytes()),
            "baseline": measure(baseline, 0.3),
            "baseline_wording_at_frozen_threshold": measure(
                baseline, frozen["threshold"]
            ),
            "frozen_wording_at_baseline_threshold": measure(selected, 0.3),
            "frozen": measure(selected, frozen["threshold"]),
            "independent_anno_scorer": {
                "baseline": verify_with_anno(baseline, 0.3),
                "frozen": verify_with_anno(selected, frozen["threshold"]),
            },
            "matched_baseline_output_budget_tp": sum(
                r["matched_budget_tp"] for r in rows
            ),
            "rejected_documents": sum(r["rejection"] is not None for r in rows),
            "missed_gold_predicate_rank_among_96_for_its_true_directed_pair": stage,
            "gold_edges_by_possible_sentence_cooccurrence": separation,
            "most_missed_predicates": misses.most_common(10),
            "missed_gold_direction_then_pair_check": errors,
            "paired_doc_bootstrap_delta_micro_f1_95pct": np.quantile(
                delta, [0.025, 0.975]
            ).tolist(),
            "documents": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("enroll", "dev", "freeze", "test", "score"))
    for arg in ("data", "schema", "scratch", "anno", "upstream", "model"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.scratch.mkdir(exist_ok=True, parents=True)
    cfg_hash = "08249fc4a4de88fc23addd22cbac26be865eb309c98ef82b74565e123f9b36a3"
    if args.stage == "enroll":
        enrollment()
    if args.stage == "dev":
        infer("dev", ARMS)
    if args.stage == "freeze":
        freeze()
    if args.stage == "test":
        fixed = json.loads((args.out / "frozen.json").read_text())
        assert fixed["enrollment_sha256"] == digest(
            (args.out / "enrollment.json").read_bytes()
        )
        infer("test", ["uppercase", fixed["arm"]])
    if args.stage == "score":
        evaluation()
        write(
            args.out / "receipt.json",
            {
                "study": json.loads((args.out / "enrollment.json").read_text()),
                "development_selection": json.loads(
                    (args.out / "frozen.json").read_text()
                ),
                "holdout": json.loads((args.out / "holdout.json").read_text()),
            },
        )
