"""Score ten historical mentions against the MHEL authors' published WikiBELA candidates."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from rerank import FILES, MODEL, MODEL_REV, SEED, download, prompt

RELEASE = "dbce129f545bccc15b8e7937cfe8569f5fdb54ac81aae51cad0325d393ca0156"
DATA = "results/HIPE_FR/candidates_test_top50_fr.json"


def key(row):
    return row["doc_id"], int(row["start_pos"]), int(row["end_pos"])


def order(row):
    # Sampling uses only occurrence coordinates and takes place before scoring.
    return hashlib.sha256(json.dumps(key(row), ensure_ascii=False, separators=(",", ":")).encode()).digest()


def run(upstream, model_dir, anno):
    candidate_data = (upstream / DATA).read_bytes()
    if hashlib.sha256(candidate_data).hexdigest() != RELEASE:
        raise ValueError("expected the authors' unmodified HIPE-French candidate file")
    ordered = sorted(json.loads(candidate_data), key=order)
    source = upstream / "test_data/HIPE_FR"
    gold = {}
    with (source / "annotations_test.csv").open(encoding="utf-8", newline="") as source_csv:
        for annotation in csv.DictReader(source_csv):
            gold.setdefault(key(annotation), set()).add(annotation["identifier"])
    # Fixed strata ensure that both recovery and NIL abstention can be measured.
    known = [r for r in ordered if gold[key(r)] != {"NIL"}][:8]
    nil = [r for r in ordered if gold[key(r)] == {"NIL"}][:2]
    rows = known + nil
    # Give the model original French descriptions and rankings, without reference IDs.
    inputs = [{**{k: row[k] for k in ("doc_id", "surface", "type", "start_pos", "end_pos")},
               "candidates": row["candidates"][:5]} for row in rows]
    download(model_dir, MODEL, MODEL_REV, FILES)
    outputs = prompt(anno, upstream, model_dir, "--dataset", source, inputs)
    metrics = Counter({name: 0 for name in ("known", "reference_nil", "top1_correct_known",
                      "top5_contains_known", "reranked_correct_known", "reranked_nil_on_known",
                      "correct_nil", "kept_correct_top1", "lost_correct_top1", "recovered_lower_rank")})
    for row, output in zip(rows, outputs, strict=True):
        if key(row) != (output["doc_id"], output["start"], output["end"]) or row["surface"] != output["text"]:
            raise ValueError("reranker returned a different source occurrence")
        qid = output["wikidata_id"]
        ids = [c["wb_id"] for c in row["candidates"][:5]]
        if qid is not None and qid not in ids:
            raise ValueError("unretrieved ID")
        answers = gold[key(row)]
        if answers != {row["identifier"]}:
            raise ValueError("retrieval row and independent annotation disagree")
        expected, = answers
        if expected == "NIL":
            metrics["reference_nil"] += 1
            metrics["correct_nil"] += qid is None
            continue
        metrics["known"] += 1
        metrics["top1_correct_known"] += ids[0] == expected
        metrics["top5_contains_known"] += expected in ids
        metrics["reranked_correct_known"] += qid == expected
        metrics["reranked_nil_on_known"] += qid is None
        metrics["kept_correct_top1"] += ids[0] == expected and qid == expected
        metrics["lost_correct_top1"] += ids[0] == expected and qid != expected
        metrics["recovered_lower_rank"] += ids[0] != expected and qid == expected
    return {"upstream": "sntcristian/MHEL-LLAMO@b262dfb77285ea00993af8d453387fd7bf81228b",
            "published_candidates": DATA, "candidates_sha256": RELEASE, "selection": "lowest SHA-256 of compact JSON [doc_id,start,end] within strata: 8 known then 2 NIL",
            "chat_model": MODEL, "chat_revision": MODEL_REV, "seed": SEED, "threshold": 0, "top_k": 5,
            "mentions": len(rows), "source_occurrences_sha256": hashlib.sha256(
                b"".join(order(r) for r in rows)).hexdigest(), "counts": dict(metrics)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--anno", default="anno")
    args = p.parse_args()
    print(json.dumps(run(args.upstream.resolve(), args.model_dir.resolve(), args.anno), indent=2))
