# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==26.0.1"]
# ///
"""Test the frozen Norwegian i/fra review queue against independent source annotations."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

from english_ner_source_replay import canonical, predict, sha
from norne_place_review import CUES
from norne_source_replay import MODEL, ROOT, SOURCE_REVISION, sentence

EVAL = ROOT / "docs/eval"
ARMS = ("flagged", "unflagged")
OUTCOMES = ("exact_place", "exact_person", "other_exact", "partial", "unmarked")
HOLDOUT = {"test", "external"}
DISCOVERY = {"NorNE Bokmål", "NorNE Nynorsk"}


@dataclass(frozen=True, slots=True)
class SourceRow:
    cohort: str
    split: str
    identity: str
    text: str
    tokens: tuple[tuple[int, int], ...]
    spans: tuple[tuple[int, int, str], ...]


def normalized_key(text):
    """Match capitalization, Unicode and token-spacing variants without changing scored text."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"\w+|[^\w\s]", folded))


def norne_rows(archive_path):
    """Recover original token boundaries for all six verified publisher inputs."""
    replay = json.loads((EVAL / "norne-source-replay.json").read_bytes())
    if replay["source_revision"] != SOURCE_REVISION:
        raise ValueError("NorNE source revision differs")
    with ZipFile(archive_path) as archive:
        files = {
            item["variant"]: item["original_path"]
            for item in json.loads(archive.read("sources.json"))["inputs"]
            if item["id"] == "NorNE"
        }
        if set(files) != set(replay["splits"]):
            raise ValueError("Expected the six complete NorNE publisher files")
        for key, path in files.items():
            standard, split = key.split("-")
            cohort = {"nob": "NorNE Bokmål", "nno": "NorNE Nynorsk"}[standard]
            raw = archive.read(path)
            if sha(raw) != replay["splits"][key]["source_sha256"]:
                raise ValueError(f"NorNE source fingerprint differs for {key}")
            for block in raw.decode().rstrip("\n").split("\n\n"):
                case = sentence(block)
                starts, end = [], 0
                for word, _ in case.tokens:
                    if end < len(case.source) and case.source[end] == " ":
                        end += 1
                    starts.append((end, end + len(word)))
                    end += len(word)
                yield SourceRow(
                    cohort,
                    "validation" if split == "dev" else split,
                    f"norne:{key}:{case.identity}",
                    case.source,
                    tuple(starts),
                    tuple(case.source_gold),
                )


def novelty(rows):
    """Keep the first distinct independent holdout text disjoint from all comparison sets."""
    earlier = set()
    other_holdouts = defaultdict(set)
    for row in rows:
        key = normalized_key(row.text)
        if row.cohort in DISCOVERY or row.split not in HOLDOUT:
            earlier.add(key)
        else:
            other_holdouts[key].add(row.cohort)
    seen = set()
    reasons = {}
    for row in rows:
        if row.cohort in DISCOVERY or row.split not in HOLDOUT:
            continue
        key = normalized_key(row.text)
        anchor = row.cohort, key
        if key in earlier:
            reason = "in_NorNE_or_a_non_test_split"
        elif len(other_holdouts[key]) > 1:
            reason = "in_another_external_test_cohort"
        elif anchor in seen:
            reason = "repeat_within_test"
        else:
            reason = "retained"
        seen.add(anchor)
        reasons[row.identity] = reason
    return reasons


def empty_panel():
    return {
        "rows": 0,
        "uppercase_rows": 0,
        "marked_places": 0,
        "marked_people": 0,
        "marked_places_after_cue": 0,
        "marked_places_output_as_PER": 0,
        "marked_places_after_cue_output_as_PER": 0,
        "rows_with_predictions": 0,
        "entities": 0,
        "queues": {arm: dict.fromkeys(("suggestions", *OUTCOMES), 0) for arm in ARMS},
    }


def read_prediction(row, result):
    if (
        result["id"],
        result["model"],
        result["runtime_model"],
        result["text_length"],
        result["source_sha256"],
        result["entity_count"],
    ) != (
        row.identity,
        MODEL,
        MODEL,
        len(row.text),
        sha(row.text.encode()),
        len(result["entities"]),
    ):
        raise ValueError(f"Wrong source or observed backend for {row.identity}")
    spans = []
    for entity in result["entities"]:
        a, b = entity["start"], entity["end"]
        if not 0 <= a < b <= len(row.text) or row.text[a:b] != entity["text"]:
            raise ValueError(
                f"Native prediction has invalid Unicode bounds for {row.identity}"
            )
        spans.append((a, b, entity["type"]))
    return spans


def observe(row, predicted, place_labels, person_labels):
    cues = set()
    end, previous = 0, ""
    for a, b in row.tokens:
        if not end <= a < b <= len(row.text) or row.text[end:a].strip():
            raise ValueError(f"Invalid token coverage in {row.identity}")
        if previous in CUES:
            cues.add(a)
        previous, end = row.text[a:b].casefold(), b
    if row.text[end:].strip():
        raise ValueError(f"Unaccounted source text in {row.identity}")

    labels = {(a, b): t for a, b, t in row.spans}
    if len(labels) != len(row.spans) or any(
        not 0 <= a < b <= len(row.text) for a, b in labels
    ):
        raise ValueError(f"Invalid or ambiguous reference span in {row.identity}")
    per = [(a, b) for a, b, t in predicted if t == "PER"]
    per_bounds = set(per)
    places = [(a, b) for (a, b), label in labels.items() if label in place_labels]
    m = empty_panel()
    m.update(
        rows=1,
        uppercase_rows=int(any(c.isupper() for c in row.text)),
        marked_places=len(places),
        marked_people=sum(t in person_labels for t in labels.values()),
        marked_places_after_cue=sum(a in cues for a, _ in places),
        marked_places_output_as_PER=sum(span in per_bounds for span in places),
        marked_places_after_cue_output_as_PER=sum(
            a in cues and (a, b) in per_bounds for a, b in places
        ),
        rows_with_predictions=int(bool(predicted)),
        entities=len(predicted),
    )
    for a, b in per:
        arm = m["queues"]["flagged" if a in cues else "unflagged"]
        label = labels.get((a, b))
        if label in place_labels:
            outcome = "exact_place"
        elif label in person_labels:
            outcome = "exact_person"
        elif label is not None:
            outcome = "other_exact"
        elif any(i < b and a < j for i, j in labels):
            outcome = "partial"
        else:
            outcome = "unmarked"
        arm["suggestions"] += 1
        arm[outcome] += 1
    return m


def add(panel, observed):
    for field, count in observed.items():
        if field != "queues":
            panel[field] += count
    for arm, counts in observed["queues"].items():
        for outcome, n in counts.items():
            panel["queues"][arm][outcome] += n


def check_discovery(panels):
    """Reconcile the two original tests and both development queues with the original study."""
    old = json.loads((EVAL / "norne-place-review.json").read_bytes())
    if set(old["cue_tokens"]) != CUES or old["backend"] != MODEL:
        raise ValueError("Frozen rule or backend differs from NorNE discovery")
    for cohort, standard in (("NorNE Bokmål", "nob"), ("NorNE Nynorsk", "nno")):
        for split, source_split in (("test", "test"), ("validation", "dev")):
            expected = old["splits"][f"{standard}-{source_split}"]
            current = panels[(cohort, split)]
            if current["rows"] != expected["sentences"]:
                raise ValueError("Original Norwegian review row count differs")
            for arm in ARMS:
                pub = expected["flagged" if arm == "flagged" else "all"]["outcomes"]
                counts = Counter(pub)
                if arm == "unflagged":
                    counts.subtract(expected["flagged"]["outcomes"])
                scores = (
                    counts["LOC"] + counts["GPE_LOC"],
                    counts["PER"],
                    counts["other_exact"],
                    counts["partial_overlap"],
                    counts["no_overlap"],
                )
                if scores != tuple(current["queues"][arm][field] for field in OUTCOMES):
                    raise ValueError(
                        f"Original Norwegian review counts differ for {cohort} {split}"
                    )


def measure(rows, definitions, binary):
    if len({row.identity for row in rows}) != len(rows):
        raise ValueError("Repeated case identity")
    references = {name: spec[0] for name, spec in definitions.items()}
    reasons = novelty(rows)
    panels, retained = defaultdict(empty_panel), defaultdict(empty_panel)
    exclusions = defaultdict(Counter)
    fingerprints = defaultdict(hashlib.sha256)
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "ANNO_NO_DOWNLOADS": "1",
            "ANNO_S3_CACHE": "0",
            "ANNO_CACHE_DIR": tmp,
            "NO_COLOR": "1",
        }
        for chunk in batched(rows, 512):
            results = predict(
                binary, MODEL, ((r.identity, r.text, None) for r in chunk), env
            )
            for row, result in zip(chunk, results, strict=True):
                key = row.cohort, row.split
                predicted = read_prediction(row, result)
                fingerprints[key].update(
                    canonical(
                        [row.identity, result["source_sha256"], row.spans, predicted]
                    )
                    + b"\n"
                )
                _, places, people = definitions[row.cohort]
                m = observe(row, predicted, places, people)
                add(panels[key], m)
                if row.identity in reasons:
                    reason = reasons[row.identity]
                    exclusions[key][reason] += 1
                    if reason == "retained":
                        add(retained[key], m)
    check_discovery(panels)
    results = []
    for (cohort, split), panel in sorted(panels.items()):
        key = cohort, split
        output = {
            "cohort": cohort,
            "split": split,
            "reference": references[cohort],
            **panel,
            "ordered_source_annotations_and_predictions_sha256": fingerprints[
                key
            ].hexdigest(),
        }
        if key in exclusions:
            output["novelty_counts"] = dict(sorted(exclusions[key].items()))
            output["unseen_distinct"] = retained[key]
        results.append(output)
    return results


def label_definitions():
    import norwegian_clinical_source as clinical
    import norwegian_massive_source as massive
    import norwegian_wikiann_source as wikiann

    return {
        **{
            f"NorNE {s}": ("gold", {"LOC", "GPE_LOC"}, {"PER"})
            for s in ("Bokmål", "Nynorsk")
        },
        **{
            f"WikiANN {s}": ("silver", wikiann.place_labels, wikiann.person_labels)
            for s in ("no", "nn")
        },
        "MASSIVE nb-NO": ("slots", massive.place_labels, massive.person_labels),
        "NorSynthClinical-PHI": (
            "clinical",
            clinical.place_labels,
            clinical.person_labels,
        ),
    }


def main():
    import norwegian_clinical_source as clinical
    import norwegian_massive_source as massive
    import norwegian_wikiann_source as wikiann

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Private directory for original inputs",
    )
    parser.add_argument(
        "--norne-archive",
        type=Path,
        required=True,
        help="Six pinned NorNE inputs for discovery and overlap",
    )
    parser.add_argument(
        "--anno",
        type=Path,
        required=True,
        help="Anno CLI binary with the heuristic backend",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing independent inputs into the private cache",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Aggregate-only JSON receipt"
    )
    args = parser.parse_args()
    if args.fetch:
        wikiann.fetch(args.cache)
        massive.fetch(args.cache)
        clinical.fetch(args.cache)
    definitions = label_definitions()
    rows = [
        *norne_rows(args.norne_archive),
        *wikiann.load(args.cache),
        *massive.load(args.cache),
        *clinical.load(args.cache),
    ]
    receipt = {
        "schema": "anno.norwegian-review-transfer/v1",
        "backend": MODEL,
        "cue_tokens": sorted(CUES),
        "frozen_at_commit": "3a25a0abb11b6b90583a98e79ccefe1a0e9ab83a",
        "rule": "A PER suggestion starting at a token boundary immediately after case-folded i or fra; each suggestion counts once.",
        "sources": {
            "NorNE": {
                "revision": SOURCE_REVISION,
                "receipt": "norne-source-replay.json",
            },
            "WikiANN": wikiann.source_info,
            "MASSIVE": massive.source_info,
            "NorSynthClinical-PHI": clinical.source_info,
        },
        "panels": measure(rows, definitions, args.anno.resolve()),
    }
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
