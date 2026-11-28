"""Show which exact places and people the dictionary-first route gains and loses."""

import argparse
import json
from pathlib import Path

from english_ner_source_replay import EVAL


def paired(neural):
    if neural["schema"] != "anno.norwegian-lowercase-neural/v1":
        raise ValueError("Expected the Norwegian neural study")
    rows = []
    for key, name in (
        ("massive-test", "MASSIVE test"),
        ("clinical-external", "Clinical"),
    ):
        routing = neural["splits"][key]["routing"]
        if (
            routing["schema"] != "anno.lowercase-place-routing/v1"
            or f"{routing['source']}-{routing['split']}" != key
        ):
            raise ValueError(f"Wrong routing inputs for {key}")
        group = routing["groups"]["full"]
        queues, calls = group["queues"], group["calls"]
        if (
            not 0
            <= calls["skipped_nuner"]
            == group["rows"] - calls["conditional_nuner"]
            <= group["rows"]
        ):
            raise ValueError("Inconsistent routed utterance counts")
        if calls["always_nuner"] != group["rows"]:
            raise ValueError("The neural reference must score all utterances")
        for kind, gold, suggestions, hits in (
            ("place", "marked_places", "suggestions", "correct"),
            ("person", "marked_people", "per_suggestions", "correct_typed_people"),
        ):
            labels = {
                ("MASSIVE test", "place"): "place slots",
                ("MASSIVE test", "person"): "person slots",
                ("Clinical", "place"): "locations",
                ("Clinical", "person"): "name components",
            }
            target = labels[name, kind]
            p = group["paired"]
            retained, gained, lost = (
                p[f"{kind}_{field}"] for field in ("retained", "gained", "lost")
            )
            result = {
                "label": f"{name} · {target}",
                "role": f"{group[gold]:,} annotated {target}",
                "observations": group["rows"],
                "gained": gained,
                "lost": lost,
            }
            if (
                min(retained, gained, lost) < 0
                or retained + gained + lost > group[gold]
            ):
                raise ValueError(f"Invalid paired source counts for {key}, {kind}")
            for arm, policy, call_key, expected in (
                ("baseline", "nuner", "always_nuner", retained + lost),
                ("candidate", "conditional", "conditional_nuner", retained + gained),
            ):
                q = queues[policy]
                if q[hits] != expected or q[suggestions] < q[hits]:
                    raise ValueError(f"Paired {kind} hits disagree with {policy}")
                result[arm] = {
                    "calls": calls[call_key],
                    "correct": q[hits],
                    "unmatched": q[suggestions] - q[hits],
                }
            rows.append(result)
    return {
        "schema": "anno.paired/v1",
        "title": "Which names change when the dictionary skips NuNER?",
        "unit": "texts",
        "baseline": "Always run NuNER",
        "candidate": "Skip on dictionary match",
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=EVAL / "norwegian-lowercase-neural.json"
    )
    parser.add_argument(
        "--output", type=Path, default=EVAL / "norwegian-routing-paired.json"
    )
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("The chart and its measurement need separate paths")
    args.output.write_text(
        json.dumps(
            paired(json.loads(args.input.read_bytes())), ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
