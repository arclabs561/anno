"""Compare the workload and exact place-slot recovery of six policies on MASSIVE nb-NO."""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

import norwegian_massive_source as massive
from assemble_norwegian_place_receipts import check_budget, check_pair

EVAL = Path(__file__).resolve().parents[2] / "docs" / "eval"
LABELS = {
    "raw": "Raw dictionary",
    "majority": "Majority dictionary",
    "municipalities": "SSB municipalities",
    "nuner": "Stock NuNER",
    "score_090": "NuNER score ≥ 0.90",
    "top_200": "NuNER top 200",
}


def count(record, field):
    value = record[field]
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a nonnegative integer for {field}")
    return value


def tradeoff(native, neural):
    if native["schema"] != "anno.norwegian-lowercase-places/v1":
        raise ValueError("Expected the native Norwegian lowercase place receipt")
    if neural["schema"] != "anno.norwegian-lowercase-neural/v1":
        raise ValueError("Expected the combined Norwegian neural receipt")
    panels = [
        panel
        for panel in native["panels"]
        if (panel["cohort"], panel["split"], panel["group"])
        == (massive.COHORT, "test", "full")
    ]
    if len(panels) != 1:
        raise ValueError("Expected one full native MASSIVE nb-NO test panel")
    panel = panels[0]
    test = neural["splits"]["massive-test"]
    stock, routing, budget = test["stock"], test["routing"], test["budget"]
    check_pair("massive", "test", stock, routing)
    check_budget("massive", "test", stock, routing, budget)
    if (
        panel["reference"] != "slots"
        or panel["place_labels"] != routing["place_labels"]
    ):
        raise ValueError("Expected the native MASSIVE place_name slot reference")
    full = routing["groups"]["full"]
    rows, marked = count(panel, "rows"), count(panel, "marked_places")
    if (rows, marked) != (full["rows"], full["marked_places"]):
        raise ValueError("The full-test request or marked-place denominators disagree")
    seen, unseen = (
        count(panel, "marked_places_seen"),
        count(panel, "marked_places_unseen"),
    )
    if seen + unseen != marked or (seen, unseen) != (
        full["marked_places_seen"],
        full["marked_places_unseen"],
    ):
        raise ValueError("The training-spelling denominators disagree")
    digest = panel.get("ordered_native_lexicon_outputs_sha256", {}).get("majority")
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or digest != full["queues"]["majority"].get("ordered_output_sha256")
    ):
        raise ValueError(
            "Missing or different ordered majority predictions across replays"
        )

    counts = {}
    for name in ("heuristic", "raw", "majority", "municipalities"):
        queue = panel["policies"][name]
        counts[name] = (count(queue, "loc"), count(queue, "place_exact"))
    for name in ("heuristic", "majority"):
        queue = full["queues"][name]
        suggestions, correct = count(queue, "suggestions"), count(queue, "correct")
        if suggestions != correct + count(queue, "unmatched"):
            raise ValueError(f"Routing queue counts disagree for {name}")
        if counts[name] != (suggestions, correct):
            raise ValueError(f"Native and routing queues disagree for {name}")

    scored = {
        name: (count(queue, "suggestions"), count(queue, "correct"))
        for name, queue in budget["queues"].items()
    }
    if scored["score_090"][0] > scored["nuner"][0]:
        raise ValueError("The score cutoff exceeds the stock review queue")
    # Both filters select prefixes of the same ranking. One additional suggestion can
    # recover at most one previously uncredited place, including when scores tie.
    for (prev_size, prev_hits), (size, hits) in pairwise(sorted(scored.values())):
        if not 0 <= hits - prev_hits <= size - prev_size:
            raise ValueError("Exact recovery disagrees between nested score queues")
    counts.update(scored)

    majority = panel["policies"]["majority"]
    top = budget["queues"]["top_200"]
    matched = {
        "majority": (
            count(majority, "place_exact_seen"),
            count(majority, "place_exact_unseen"),
        ),
        "top_200": (count(top, "correct_seen"), count(top, "correct_unseen")),
    }
    control = full["queues"]["majority"]
    if matched["majority"] != (control["correct_seen"], control["correct_unseen"]):
        raise ValueError("The majority queues disagree on training spellings")
    for name, (known, new) in matched.items():
        if known > seen or new > unseen or known + new != counts[name][1]:
            raise ValueError(f"Seen and unseen recovery disagrees for {name}")

    points = []
    for name, label in LABELS.items():
        suggestions, correct = counts[name]
        if name in matched:
            label = f"{label} · {matched[name][1]} unseen"
        if correct > min(suggestions, marked):
            raise ValueError(
                f"Exact matches exceed suggestions or marked places for {name}"
            )
        # Every LOC consumes review time. Each marked place earns credit at most once.
        points.append(
            {"label": label, "correct": correct, "unmatched": suggestions - correct}
        )
    return {
        "schema": "anno.tradeoff/v1",
        "title": "How many places does each review budget recover?",
        "unit": "requests",
        "x_axis": "suggestions",
        "series": [
            {
                "label": (
                    "MASSIVE nb-NO test · Exact place slots. Other places may be unmarked."
                ),
                "observations": rows,
                "gold": marked,
                "points": points,
            }
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", type=Path, default=EVAL / "norwegian-lowercase-places.json"
    )
    parser.add_argument(
        "--neural", type=Path, default=EVAL / "norwegian-lowercase-neural.json"
    )
    parser.add_argument(
        "--output", type=Path, default=EVAL / "norwegian-lowercase-tradeoff.json"
    )
    args = parser.parse_args()
    if args.output.resolve() in (args.native.resolve(), args.neural.resolve()):
        parser.error("The chart and its two source receipts need separate paths")
    report = tradeoff(
        json.loads(args.native.read_bytes()), json.loads(args.neural.read_bytes())
    )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
