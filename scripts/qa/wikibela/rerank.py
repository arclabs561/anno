"""Run Anno's MHEL chat reranker on the five candidates produced by the full WikiBELA lookup."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from smoke import REV, XLM_REV, download

HERE = Path(__file__).resolve().parent
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
FILES = {
    "config.json": (861, "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"),
    "generation_config.json": (132, "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013"),
    "model.safetensors": (269060552, "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"),
    "special_tokens_map.json": (655, "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52"),
    "tokenizer.json": (2104556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
    "tokenizer_config.json": (3764, "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"),
}
SEED = 42


def prompt(anno, upstream, model_dir, source_flag, source, rows):
    with TemporaryDirectory() as tmp:
        candidate_file = Path(tmp) / "retrieved.json"
        candidate_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        command = [anno, "mhel", "rerank", "--python", sys.executable, "--upstream", upstream,
                   "--model-dir", model_dir, source_flag, source, "--candidates", candidate_file,
                   "--threshold", "0", "--top-k", "5", "--seed", str(SEED)]
        output = subprocess.check_output(command, text=True)
    return [json.loads(line) for line in output.splitlines()]


def run(lookup_receipt, upstream, model_dir, anno):
    source = HERE / "source.json"
    doc, = json.loads(source.read_text())
    entity, = doc["entities"]
    mention, = entity["mentions"]
    identity = (doc["id"], entity["id"], mention["start"], mention["end"],
                doc["text"][mention["start"]:mention["end"]], entity["type"])

    lookup = json.loads(lookup_receipt.read_text())
    if (lookup["wiki_revision"], lookup["xlm_revision"], lookup["index_vectors"]) != (REV, XLM_REV, 16470856):
        raise ValueError("expected the pinned full-index WikiBELA receipt")
    original = lookup["result"]
    fields = ("doc_id", "entity_id", "start", "end", "text", "type")
    if tuple(original[k] for k in fields) != identity:
        raise ValueError("retrieval did not return the supplied occurrence")
    ids = [candidate["wb_id"] for candidate in original["candidates"]]
    if len(ids) != 5 or len(set(ids)) != 5:
        raise ValueError("expected five distinct retrieved IDs")

    download(model_dir, MODEL, MODEL_REV, FILES)
    row, = prompt(anno, upstream, model_dir, "--documents", source, [original])
    if tuple(row[k] for k in fields) != identity:
        raise ValueError("reranker did not preserve the retrieved source occurrence")
    qid = row["wikidata_id"]
    if qid is not None and qid not in ids:
        raise ValueError("reranker returned an ID outside the supplied list")

    # Only the scorer sees the reference answer. Model input carries candidate identities and metadata.
    expected = "Q90"
    return {
        "wiki_revision": REV, "xlm_revision": XLM_REV, "index_vectors": lookup["index_vectors"],
        "retrieval_receipt_sha256": hashlib.sha256(lookup_receipt.read_bytes()).hexdigest(),
        "chat_model": MODEL, "chat_revision": MODEL_REV, "seed": SEED, "threshold": 0,
        "upstream_revision": subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip(),
        "runtime": {name: version(name) for name in ["torch", "transformers", "accelerate"]},
        "candidate_qids_in_order": ids, "result": row, "reference_qid": expected,
        "metrics": {"mentions": 1, "retrieval_top1_correct": int(ids[0] == expected),
                    "retrieval_top5_contains_reference": int(expected in ids),
                    "reference_rank": ids.index(expected) + 1 if expected in ids else None,
                    "reranked_correct": int(qid == expected), "reranked_nil": int(qid is None)},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lookup-receipt", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--anno", default="anno")
    args = p.parse_args()
    print(json.dumps(run(args.lookup_receipt, args.upstream.resolve(), args.model_dir.resolve(), args.anno),
                     ensure_ascii=False, indent=2))
