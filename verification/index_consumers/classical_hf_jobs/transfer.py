"""Replay fixed Few-NERD and reference checkpoints on the publisher's WNUT-17 test.

Supply the pinned emerging.test.annotated file locally. Raw texts and spans stay in a
temporary directory. Only the aggregate receipt is written to the requested output.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from native_eval import evaluate
from pilot import FILES, digest, normalized_key, spans

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_wnut_novelty import REVISION, parse_bio

DOMAIN_LABELS = {"person": "PER", "location": "LOC", "corporation": "ORG"}
SOCIAL_LABELS = {**DOMAIN_LABELS, "group": "ORG"}


def overlaps(tokens, fewnerd_dir):
    """Check every publisher row, including rows omitted from the pilot."""
    wnut_keys = [normalized_key(words) for words in tokens]
    check = set(wnut_keys)
    hits = {}
    for split, expected in FILES.items():
        source = fewnerd_dir / f"{split}.parquet"
        if digest(source.read_bytes()) != expected:
            raise ValueError(f"Few-NERD {split} digest mismatch")
        found = set()
        for batch in pq.ParquetFile(source).iter_batches(columns=["tokens"]):
            for words in batch.column("tokens").to_pylist():
                key = normalized_key(words)
                if key in check:
                    found.add(key)
        hits[split] = {i for i, key in enumerate(wnut_keys) if key in found}
    return hits


def rows_for(tagged, labels, excluded):
    by_sentence = defaultdict(list)
    for i, start, end, kind in sorted(tagged.spans):
        if kind in labels:
            by_sentence[i].append((start, end, labels[kind]))
    for i, words in enumerate(tagged.tokens):
        if i in excluded:
            continue
        tags = ["O"] * len(words)
        for start, end, typ in by_sentence[i]:
            tags[start] = "B-" + typ
            tags[start + 1 : end] = ["I-" + typ] * (end - start - 1)
        text = " ".join(words)
        yield {
            "id": f"wnut/test/{i}",
            "text": text,
            "sha": digest(text.encode()),
            "tokens": words,
            "tags": tags,
            "gold": spans(words, tags),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "probe",
        "wnut_test",
        "fewnerd_data",
        "fit_dir",
        "reference_dir",
        "output",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = json.loads((ROOT / "scripts/qa/domain-sources.json").read_bytes())[
        "wnut.bio"
    ]
    raw = args.wnut_test.read_bytes()
    if digest(raw) != source["sha256"]:
        raise ValueError(
            "Expected WNUT-17 emerging.test.annotated at the pinned digest"
        )
    tagged = parse_bio(raw.decode())
    hits = overlaps(tagged.tokens, args.fewnerd_data)
    excluded = set.union(*hits.values())
    fit = json.loads((args.fit_dir / "training.json").read_bytes())
    paths = {}
    for prefix, filename in (("crf", "crf_weights.json"), ("hmm", "hmm_params.json")):
        fitted = args.fit_dir / filename
        if digest(fitted.read_bytes()) != fit["artifacts_sha256"][filename]:
            raise ValueError(f"Fitted {filename} differs from training receipt")
        paths[prefix + "_fitted"] = fitted
        paths[prefix + "_shipped"] = args.reference_dir / filename
    receipt = {
        "dataset": "WNUT-17",
        "source": source,
        "revision": REVISION,
        "publisher_sentences": len(tagged.tokens),
        "source_mentions": dict(sorted(Counter(s[-1] for s in tagged.spans).items())),
        "annotation_free_sentences": len(tagged.tokens)
        - len({s[0] for s in tagged.spans}),
        "repeated_sentence_occurrences": len(tagged.tokens) - len(set(tagged.tokens)),
        "fewnerd_all_split_normalized_overlap_rows": {
            s: len(v) for s, v in hits.items()
        },
        "excluded_overlap_rows": len(excluded),
        "scores": {},
    }
    with TemporaryDirectory() as temp:
        panel = Path(temp) / "panel.jsonl"
        for name, labels in (
            ("domain_qa", DOMAIN_LABELS),
            ("social_group_as_org", SOCIAL_LABELS),
        ):
            with panel.open("w", encoding="utf8") as out:
                for row in rows_for(tagged, labels, excluded):
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            receipt["scores"][name] = {
                "mapping": labels,
                **evaluate(args.probe, panel, paths),
            }
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
