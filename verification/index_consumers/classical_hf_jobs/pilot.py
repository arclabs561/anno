"""Bounded English Few-NERD pilot. All outputs are local files.

Run with Python 3.12, datasets==3.6.0, pyarrow==19.0.1 and python-crfsuite==0.9.12.
Pass the scripts directory from the pinned Anno checkout listed in the receipt.
"""

import argparse
from collections import Counter
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unicodedata
from urllib.request import urlopen


DATASET = "DFKI-SLT/few-nerd"
REVISION = "205f3e9c9f3577ea2561d43f2f62dc249ab92d5b"
ANNO_REVISION = "c9add3214b9df92ab717014d7a23190fca948102"
FILES = {
    "train": "6ccb192b1accd3d1754db2244d18ddf64040357fb5b9076a338ec421a72d7d61",
    "validation": "d502de918f2a6510179e64bc8b7cfff4e28999188e308f8b0fe75bd71844da66",
    "test": "b7ad746fcbeb68fcc235ba7142d7c3723ea2dc39930089e947284defecf300c6",
}
SIZES = {"train": 3000, "validation": 250, "test": 500}
COMMON = {"person": "PER", "organization": "ORG", "location": "LOC"}
CANDIDATES = (0.1, 0.5)


def digest(data):
    return sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n")


def verified_file(data_dir, split):
    path = data_dir / f"{split}.parquet"
    if not path.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/supervised/{split}-00000-of-00001.parquet"
        with tempfile.NamedTemporaryFile(dir=data_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as src, tmp_path.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if digest(tmp_path.read_bytes()) != FILES[split]:
                raise ValueError(f"publisher Parquet digest mismatch: {split}")
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)
    if digest(path.read_bytes()) != FILES[split]:
        raise ValueError(f"cached Parquet digest mismatch: {split}")
    return path


def normalized_key(tokens):
    text = " ".join(tokens)
    return digest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def eligible(tokens):
    # Native whitespace tokenization must reconstruct exactly these supplied forms.
    return 0 < len(tokens) <= 256 and all(
        t and not any(c.isspace() for c in t) for t in tokens
    )


def choose(inventories, frequencies, sizes):
    selected = {}
    for split, rows in inventories.items():
        distinct = sorted((key, idx) for key, idx in rows if frequencies[key] == 1)
        if len(distinct) < sizes[split]:
            raise ValueError(f"not enough unique eligible rows in {split}")
        selected[split] = distinct[:sizes[split]]
    return selected


def label_names(schema):
    features = json.loads(schema.metadata[b"huggingface"])["info"]["features"]
    return tuple(features[key]["feature"]["names"] for key in ("ner_tags", "fine_ner_tags"))


def projected_tags(coarse, fine, coarse_names, fine_names):
    tags = []
    prev_fine = None
    for coarse_id, fine_id in zip(coarse, fine, strict=True):
        if not 0 <= coarse_id < len(coarse_names) or not 0 <= fine_id < len(fine_names):
            raise ValueError("label outside publisher inventory")
        coarse_name, fine_name = coarse_names[coarse_id], fine_names[fine_id]
        if fine_name.partition("-")[0] != coarse_name:
            raise ValueError(f"inconsistent tag pair {coarse_name}, {fine_name}")
        kind = COMMON.get(coarse_name)
        tags.append(("I-" if fine_id == prev_fine else "B-") + kind if kind else "O")
        prev_fine = fine_id
    return tags


def spans(tokens, tags):
    result = []
    start, end, active, cursor = 0, 0, None, 0
    for word, tag in zip(tokens, tags, strict=True):
        kind = None if tag == "O" else tag[2:]
        # Match fitted Anno projection: an unmatched I opens an entity.
        if tag[:2] != "I-" or kind != active:
            if active:
                result.append([start, end, active])
            start, active = cursor, kind
        end = cursor + len(word)
        cursor = end + 1
    if active:
        result.append([start, end, active])
    return result


def prepare(data_dir):
    import pyarrow.parquet as pq

    frequencies, inventories, files, stats = Counter(), {}, {}, {}
    for split in FILES:
        files[split] = pq.ParquetFile(verified_file(data_dir, split))
        ids, candidates = set(), []
        for batch in files[split].iter_batches(batch_size=1024, columns=["id", "tokens"]):
            for row in batch.to_pylist():
                idx, words = row["id"], row["tokens"]
                if idx in ids:
                    raise ValueError(f"duplicate row id within split {split}")
                ids.add(idx)
                key = normalized_key(words)
                frequencies[key] += 1
                if eligible(words):
                    candidates.append((key, idx))
        inventories[split] = candidates
        stats[split] = {"source_rows": len(ids), "token_eligible": len(candidates)}
    selection = choose(inventories, frequencies, SIZES)
    panel = {}
    for split, choices in selection.items():
        selected_ids = {idx for _, idx in choices}
        rows = {}
        coarse_names, fine_names = label_names(files[split].schema_arrow)
        for batch in files[split].iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                idx = row["id"]
                if idx not in selected_ids:
                    continue
                words = row["tokens"]
                tags = projected_tags(row["ner_tags"], row["fine_ner_tags"], coarse_names, fine_names)
                text = " ".join(words)
                rows[idx] = {
                    "id": f"{split}/{idx}", "text": text, "sha": digest(text.encode()),
                    "tokens": words, "tags": tags, "gold": spans(words, tags),
                }
        panel[split] = [rows[idx] for _, idx in choices]
        stats[split].update(
            eligible_unique=sum(frequencies[k] == 1 for k, _ in inventories[split]),
            selected=len(choices),
            selected_digest=digest(json.dumps(choices, separators=(",", ":")).encode()),
        )
    return panel, stats


def tagged_features(row, crf):
    tagged = [(word, None, tag) for word, tag in zip(row["tokens"], row["tags"], strict=True)]
    return crf.sent2features(tagged)


def evaluate(rows, features, tagger):
    tp = fp = fn = 0
    for row, xs in zip(rows, features, strict=True):
        pred = set(map(tuple, spans(row["tokens"], tagger.tag(xs))))
        gold = set(map(tuple, row["gold"]))
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn)}


def fit_crf(panel, out, crf):
    import pycrfsuite

    features = {
        split: [tagged_features(row, crf) for row in panel[split]] for split in SIZES
    }
    dev = {}
    with tempfile.TemporaryDirectory() as temp:
        candidate_paths = {}
        for c1 in CANDIDATES:
            trainer = pycrfsuite.Trainer(verbose=False)
            for xs, row in zip(features["train"], panel["train"], strict=True):
                trainer.append(xs, row["tags"])
            trainer.set_params({
                "c1": c1, "c2": 0.1, "max_iterations": 75,
                "feature.possible_transitions": True,
            })
            path = Path(temp) / f"{c1}.crfsuite"
            trainer.train(str(path))
            candidate_paths[c1] = path
            tagger = pycrfsuite.Tagger()
            tagger.open(str(path))
            dev[c1] = evaluate(panel["validation"], features["validation"], tagger)
        chosen = max(CANDIDATES, key=lambda c1: dev[c1]["f1"])
        chosen_path = candidate_paths[chosen]
        tagger = pycrfsuite.Tagger()
        tagger.open(str(chosen_path))
        test = evaluate(panel["test"], features["test"], tagger)
        save(out / "crf_weights.json", crf.export_fitted_checkpoint(chosen_path, "whitespace"))
    return {"dev_by_c1": dev, "selected_c1": chosen, "test_crfsuite": test,
            "c2": 0.1, "max_iterations": 75, "possible_transitions": True}


def fit_hmm(rows, out, hmm):
    labels = hmm.DEFAULT_LABELS
    pairs = [(row["tokens"], row["tags"]) for row in rows]
    if any(t not in labels for _, tags in pairs for t in tags):
        raise ValueError("HMM labels absent from the native state inventory")
    smoothing = 0.1
    initial, transitions = hmm.train_initial_and_transitions([tags for _, tags in pairs], labels, smoothing)
    params = {
        "schema_version": 3, "dataset": DATASET, "config": "supervised",
        "max_train_sents": len(rows), "smoothing": smoothing, "states": labels,
        "initial": initial, "transitions": transitions,
        "backoff": hmm.train_backoff_features(pairs, labels, smoothing),
    }
    save(out / "hmm_params.json", params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--scripts-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.scripts_dir.resolve()))
    import train_crf_weights as crf
    import train_hmm_params as hmm

    args.data_dir.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    panel, population = prepare(args.data_dir)
    for split in ["validation", "test"]:
        with (args.out / f"{split}.jsonl").open("w") as dest:
            for row in panel[split]:
                print(json.dumps(row, ensure_ascii=False), file=dest)
    fit_hmm(panel["train"], args.out, hmm)
    receipt = {
        "dataset": DATASET, "config": "supervised", "revision": REVISION,
        "source_files_sha256": FILES, "population": population,
        "selection": "Lowest SHA256 of NFKC-casefolded space-normalized sentence in each publisher split; exclude every repeated normalized text across all source rows. Sentence IDs only; article disjointness unavailable.",
        "target": "Exact PER/LOC/ORG spans on whitespace-joined publisher tokens. Adjacent different fine labels start separate entities, including within one coarse type; adjacent mentions with identical fine labels are indistinguishable.",
        "unit": "sentence", "language": "en", "anno_source_revision": ANNO_REVISION,
        "dependencies": {p: metadata.version(p) for p in ("python-crfsuite", "pyarrow", "datasets")},
        "trainers_sha256": {p.name: digest(p.read_bytes()) for p in
                            (Path(crf.__file__), Path(hmm.__file__))},
        "pilot_sha256": digest(Path(__file__).read_bytes()),
        "crf": fit_crf(panel, args.out, crf), "hmm": {"smoothing": 0.1, "schema_version": 3},
    }
    receipt["artifacts_sha256"] = {
        name: digest((args.out / name).read_bytes())
        for name in ["crf_weights.json", "hmm_params.json", "test.jsonl", "validation.jsonl"]
    }
    save(args.out / "training.json", receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
