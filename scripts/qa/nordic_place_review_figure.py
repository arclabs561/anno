"""Plot exact place slots gained and lost at the frozen Nordic review budget."""

import argparse
import json
from pathlib import Path

from english_ner_source_replay import EVAL
from nordic_place_sources import source_metadata
from norwegian_nuner_places import write_atomic
from place_review_mix import BUDGET, QUOTAS

PANELS = (
    ("da-DK", "test", "transfer-test", "Danish", "Parallel test"),
    ("sv-SE", "test", "transfer-test", "Swedish", "Parallel test"),
    ("nb-NO", "validation", "selection", "Norwegian", "Quota selection"),
)


def count(record, key):
    value = record[key]
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid count for {key}")
    return value


def partition(record, total, seen, unseen):
    if count(record, seen) + count(record, unseen) != count(record, total):
        raise ValueError(f"Training-surface counts disagree with {total}")


def paired(study):
    if study["schema"] != "anno.nordic-place-review/v1":
        raise ValueError("Expected the Nordic place-review study")
    selection = study["selection"]
    chosen, q = selection["selected_quota"], selection["diagnostic_quota"]
    if type(q) is not int or q not in QUOTAS:
        raise ValueError("Expected a measured quota on the frozen selection grid")
    if chosen is not None and (type(chosen) is not int or chosen != q):
        raise ValueError("Selected and diagnostic mixed quotas disagree")
    rows, held_out = [], []
    test_sources = set()
    for locale, split, role, name, scope in PANELS:
        key = f"{locale}-{split}"
        panel = study["panels"][key]
        source = source_metadata(locale, split)
        if (panel["locale"], panel["split"], panel["role"]) != (
            locale,
            split,
            role,
        ) or count(panel, "budget") != BUDGET:
            raise ValueError(f"Wrong cohort or review budget for {key}")
        if panel["source"] != source or count(panel, "rows") != source["rows"]:
            raise ValueError(f"Expected the complete pinned publisher split for {key}")
        gold, baseline, candidate = (
            panel["reference"],
            panel["baseline"],
            panel["diagnostic"],
        )
        if candidate != panel["quotas"][str(q)] or panel["selected"] != (
            baseline if chosen is None else candidate
        ):
            raise ValueError(
                f"Materialized queues disagree with the frozen rule for {key}"
            )
        partition(gold, "marked_places", "marked_places_seen", "marked_places_unseen")
        for arm in baseline, candidate:
            partition(arm, "reviews", "reviews_seen", "reviews_unseen")
            partition(arm, "correct", "correct_seen", "correct_unseen")
            if arm["reviews"] > panel["budget"]:
                raise ValueError(f"Location reviews exceed the budget for {key}")

        pairs = candidate["paired"]
        # Both unfamiliar lanes are prefixes of the same ranked neural suggestions.
        extra = candidate["reviews_unseen"] - baseline["reviews_unseen"]
        if count(pairs, "gained_unseen") > max(0, extra) or count(
            pairs, "lost_unseen"
        ) > max(0, -extra):
            raise ValueError(f"Unfamiliar hits exceed the change in reviews for {key}")
        lane_labels = {}
        for lane, label in (
            ("unseen", "unfamiliar spellings"),
            ("seen", "familiar spellings"),
        ):
            marked = gold[f"marked_places_{lane}"]
            retained, gained, lost = (
                count(pairs, f"{kind}_{lane}")
                for kind in ("retained", "gained", "lost")
            )
            if retained + gained + lost > marked:
                raise ValueError(
                    f"Paired gold counts exceed marked {lane} slots for {key}"
                )
            row = {
                "label": f"{name} · {label}",
                "role": f"{scope} · {marked:,} marked place slots",
                "observations": panel["rows"],
                "gained": gained,
                "lost": lost,
            }
            for arm_name, queue, exact in (
                ("baseline", baseline, retained + lost),
                ("candidate", candidate, retained + gained),
            ):
                reviews = queue[f"reviews_{lane}"]
                if exact != queue[f"correct_{lane}"] or exact > reviews:
                    raise ValueError(
                        f"Paired {lane} hits disagree with {arm_name} for {key}"
                    )
                row[arm_name] = {"correct": exact, "unmatched": reviews - exact}
            rows.append(row)
            lane_labels[lane] = row["label"]
        if role == "transfer-test":
            test_sources.add((panel["rows"], source["ordered_publisher_ids_sha256"]))
            held_out.append(
                {
                    "label": name,
                    "cells": [
                        {
                            "cohorts": list(lane_labels.values()),
                            "reference": gold["marked_places"],
                        },
                        {
                            "cohorts": [lane_labels["unseen"]],
                            "reference": gold["marked_places_unseen"],
                        },
                    ],
                }
            )
    if len(test_sources) != 1:
        raise ValueError("Held-out locales must have the same ordered publisher prompts")
    test_prompts, _ = test_sources.pop()
    decision = "rejected" if chosen is None else "chosen"
    return {
        "schema": "anno.paired/v1",
        "title": f"MASSIVE place matches within {BUDGET} reviews",
        "unit": "requests",
        "baseline": "NuNER by confidence",
        "candidate": (
            f"Mix {decision} on Norwegian validation · target {q} reviews for "
            "spellings absent from marked training places"
        ),
        "overview": {
            "title": f"Held-out tests · {test_prompts:,} shared prompts",
            "columns": ["All marked places", "Unfamiliar places"],
            "rows": held_out,
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EVAL / "nordic-place-review.json")
    parser.add_argument(
        "--output", type=Path, default=EVAL / "nordic-place-review-paired.json"
    )
    args = parser.parse_args()
    if args.output.exists() and args.output.samefile(args.input):
        parser.error("The chart and its measurement need separate paths")
    report = paired(json.loads(args.input.read_bytes()))
    write_atomic(
        args.output,
        [(json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()],
    )


if __name__ == "__main__":
    main()
