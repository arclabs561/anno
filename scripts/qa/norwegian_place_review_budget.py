"""Score two frozen reviewer budgets against a complete Norwegian NuNER replay."""

import argparse
import json
import math
import struct
from collections import Counter
from hashlib import sha256
from pathlib import Path

import norwegian_massive_source as massive
from english_ner_source_replay import canonical, sha
from lowercase_place_metrics import LOC_OUTCOMES, inventories, score_row
from norwegian_nuner_places import CHECKPOINT, SOURCES, read_predictions, write_atomic

CUTOFF = 0.90
LIMIT = 200
POLICIES = ("nuner", "score_090", "top_200")
FREEZE = "d59e44bd4d77b588eecd9806050f9cc8b334e4da"


def _float32_bits(value):
    return int.from_bytes(struct.pack(">f", value), "big")


NATIVE_CUTOFF_BITS = _float32_bits(CUTOFF)


def _confidence_bits(entity):
    score = entity.get("confidence")
    if (
        type(score) not in (int, float)
        or not 0 <= score <= 1
        or not math.isfinite(score)
    ):
        raise ValueError(
            "Expected a finite NuNER confidence in [0, 1] for every entity"
        )
    # For finite nonnegative float32 scores the unsigned bits have the same order.
    # Normalize negative zero before comparing or hashing equivalent JSON spellings.
    return _float32_bits(0 if score == 0 else score)


def _update(digest, identity, value):
    digest.update(canonical([identity, value]) + b"\n")


def _summary(counts, stock, digest):
    size = counts["trial_loc"]
    result = {
        "suggestions": size,
        "correct": counts["trial_place_exact"],
        "unmatched": size - counts["trial_place_exact"],
        "correct_seen": counts["trial_place_exact_seen"],
        "correct_unseen": counts["trial_place_exact_unseen"],
        "exact_place_suggestions": counts["trial_loc_exact_place"],
        "people_exact_loc": counts["trial_people_exact_loc"],
        "people_partial_only_loc": counts["trial_people_touched_by_loc"]
        - counts["trial_people_exact_loc"],
        "loc_suggestions_touching_person": counts["added_loc_touching_person"],
        "correct_typed_people": counts["trial_person_exact"],
        "per_suggestions": counts["trial_per"],
        "other_suggestions": counts["trial_other"],
        "uniform_expected_exact_suggestions": {
            "numerator": size * stock["trial_loc_exact_place"],
            "denominator": stock["trial_loc"] or 1,
        },
        "ordered_output_sha256": digest.hexdigest(),
    }
    result.update(
        {
            name: counts[f"trial_loc_{name}"]
            for name in LOC_OUTCOMES
            if name != "exact_place"
        }
    )
    return result


def score_budget(rows, records, source_name, split, training_places):
    source = SOURCES[source_name]
    cases, locations, seen = [], [], set()
    source_digest, gold_digest, confidence_digest = sha256(), sha256(), sha256()
    for row_index, (row, record) in enumerate(zip(rows, records, strict=True)):
        if row.cohort != source.COHORT or row.split != split or row.identity in seen:
            raise ValueError(
                "Expected unique row IDs from the specified cohort and split"
            )
        seen.add(row.identity)
        spans = read_predictions(row, record)
        scores = [_confidence_bits(entity) for entity in record["entities"]]
        cases.append((row, spans, scores))
        for index, ((_, _, kind), score) in enumerate(zip(spans, scores, strict=True)):
            if kind == "LOC":
                locations.append((score, row_index, index))
        _update(source_digest, row.identity, sha(row.text.encode()))
        _update(gold_digest, row.identity, row.spans)
        _update(confidence_digest, row.identity, scores)
    if not cases:
        raise ValueError("Cannot score an empty review cohort")

    # Python's stable sort retains publisher row and model output order at ties.
    ranked = sorted(locations, key=lambda item: -item[0])
    top = {(row_index, i) for _, row_index, i in ranked[:LIMIT]}
    totals = {name: Counter() for name in POLICIES}
    outputs = {name: sha256() for name in POLICIES}
    for row_index, (row, spans, scores) in enumerate(cases):
        selected = {
            "nuner": spans,
            "score_090": [
                span
                for span, value in zip(spans, scores, strict=True)
                if span[2] != "LOC" or value >= NATIVE_CUTOFF_BITS
            ],
            "top_200": [
                span
                for i, span in enumerate(spans)
                if span[2] != "LOC" or (row_index, i) in top
            ],
        }
        for name, predictions in selected.items():
            _update(outputs[name], row.identity, predictions)
            totals[name].update(
                score_row(
                    row,
                    (),
                    predictions,
                    source.place_labels,
                    source.person_labels,
                    training_places,
                )
            )
    stock = totals["nuner"]
    return {
        "schema": "anno.norwegian-place-review-budget/v1",
        "source": source_name,
        "cohort": source.COHORT,
        "split": split,
        "rows": len(cases),
        "neural_calls": len(cases),
        "marked_places": stock["marked_places"],
        "marked_places_seen": stock["marked_places_seen"],
        "marked_places_unseen": stock["marked_places_unseen"],
        "marked_people": stock["marked_people"],
        "place_labels": sorted(source.place_labels),
        "person_labels": sorted(source.person_labels),
        "checkpoint": CHECKPOINT,
        "method_commit": FREEZE,
        "selection": {
            "score_090_inclusive": CUTOFF,
            "score_090_native_float32_bits": NATIVE_CUTOFF_BITS,
            "score_order": "Compare nonnegative IEEE 754 binary32 confidences. The inclusive 0.90 cutoff rounds to 0.8999999761581421 in binary32.",
            "top_200_maximum": LIMIT,
            "ties": "publisher row order, then native entity order",
        },
        "ordered_source_sha256": source_digest.hexdigest(),
        "ordered_gold_sha256": gold_digest.hexdigest(),
        "ordered_output_sha256": outputs["nuner"].hexdigest(),
        "ordered_confidence_sha256": confidence_digest.hexdigest(),
        "queues": {
            name: _summary(totals[name], stock, outputs[name]) for name in POLICIES
        },
    }


def replay(cache, source_name, split, path):
    valid = (
        ("train", "validation", "test") if source_name == "massive" else ("external",)
    )
    if split not in valid:
        raise ValueError(f"No {split} partition for {source_name}")
    massive_rows = massive.load(cache)
    _, training_places, _ = inventories(
        row for row in massive_rows if row.split == "train"
    )
    source_rows = (
        massive_rows if source_name == "massive" else SOURCES[source_name].load(cache)
    )
    with path.open("rb") as records:
        return score_budget(
            (r for r in source_rows if r.split == split),
            map(json.loads, records),
            source_name,
            split,
            training_places,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", required=True, type=Path, help="Verified private source cache"
    )
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument(
        "--split", required=True, choices=("train", "validation", "test", "external")
    )
    parser.add_argument(
        "--nuner-predictions",
        required=True,
        type=Path,
        help="Private stock JSONL in publisher order",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Aggregate budget receipt"
    )
    args = parser.parse_args()
    if args.output.resolve() == args.nuner_predictions.resolve():
        parser.error(
            "The aggregate and the private source predictions need separate paths"
        )
    result = replay(args.cache, args.source, args.split, args.nuner_predictions)
    write_atomic(
        args.output, [(json.dumps(result, indent=2, sort_keys=True) + "\n").encode()]
    )


if __name__ == "__main__":
    main()
