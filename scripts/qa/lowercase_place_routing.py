"""Compare whole-utterance routing with always running NuNER on the same source rows."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import tee
from pathlib import Path

import norwegian_massive_source as massive
from english_ner_source_replay import canonical, sha
from lowercase_place_metrics import LOC_OUTCOMES, inventories, score_row, template_key
from norne_place_review import CUES
from norwegian_nuner_places import SOURCES, read_predictions, write_atomic
from norwegian_review_transfer import normalized_key

ARMS = ("heuristic", "majority", "nuner", "conditional")
TEST_GROUPS = ("distinct_new_text", "new_template")
MASSIVE_SPLITS = ("train", "validation", "test")
PAIRED_FIELDS = (
    "place_retained",
    "place_gained",
    "place_lost",
    "place_gained_seen",
    "place_gained_unseen",
    "place_lost_seen",
    "place_lost_unseen",
    "person_retained",
    "person_gained",
    "person_lost",
    "added_loc",
    "removed_loc",
    *(f"added_loc_{outcome}" for outcome in LOC_OUTCOMES),
    "added_loc_touching_person",
    "added_loc_touching_base_correct_person",
    "new_loc_on_person",
    "new_exact_loc_on_person",
    "new_partial_only_loc_on_person",
    "new_loc_on_base_correct_person",
    "new_loc_on_retained_correct_person",
)


def group_memberships(massive_rows):
    """Compare test to all train and validation rows, preserving publisher test order.

    A normalized text is fresh only on its first test occurrence. A typed template
    absent from both earlier splits qualifies on every test occurrence.
    """
    rows = list(massive_rows)
    seen_text, prior_templates = set(), set()
    groups = {}
    for row in rows:
        if row.cohort != massive.COHORT or row.split not in MASSIVE_SPLITS:
            raise ValueError(
                "Text and template selection requires MASSIVE nb-NO splits"
            )
        if row.identity in groups:
            raise ValueError(f"Repeated MASSIVE row ID {row.identity}")
        groups[row.identity] = ("full",)
        if row.split != "test":
            seen_text.add(normalized_key(row.text))
            prior_templates.add(template_key(row))

    for row in rows:
        if row.split != "test":
            continue
        key = normalized_key(row.text)
        selected = ["full"]
        if key not in seen_text:
            selected.append("distinct_new_text")
            seen_text.add(key)
        if template_key(row) not in prior_templates:
            selected.append("new_template")
        groups[row.identity] = tuple(selected)
    return groups


def _queue(counts, arm, after_cue):
    def field(suffix):
        return counts[f"{arm}_{suffix}"]

    correct = field("place_exact")
    suggestions = field("loc")
    return {
        "suggestions": suggestions,
        "correct": correct,
        "unmatched": suggestions - correct,
        "correct_seen": field("place_exact_seen"),
        "correct_unseen": field("place_exact_unseen"),
        "correct_after_cue": after_cue,
        "exact_place_suggestions": field("loc_exact_place"),
        "exact_person": field("loc_exact_person"),
        "exact_other": field("loc_exact_other"),
        "partial": field("loc_partial"),
        "unmarked": field("loc_unmarked"),
        "per_suggestions": field("per"),
        "other_suggestions": field("other"),
        "correct_typed_people": field("person_exact"),
        "people_exact_loc": field("people_exact_loc"),
        "people_partial_only_loc": field("people_touched_by_loc")
        - field("people_exact_loc"),
    }


class _Group:
    def __init__(self):
        self.native = Counter()
        self.routed = Counter()
        self.cues = Counter()
        self.skipped = 0
        self.texts = set()
        self.templates = set()
        self.digests = {key: sha256() for key in ("source", "gold", *ARMS)}

    def add(self, native, routed, cues, skipped, records, text, template):
        self.native.update(native)
        self.routed.update(routed)
        self.cues.update(cues)
        self.skipped += skipped
        self.texts.add(text)
        self.templates.add(template)
        for key, record in records.items():
            self.digests[key].update(record)

    def result(self):
        counts = self.routed
        totals = {
            key: counts[key]
            for key in (
                "rows",
                "marked_places",
                "marked_people",
                "marked_places_seen",
                "marked_places_unseen",
            )
        }
        queues = {}
        for name, totals_by_arm, arm in (
            ("heuristic", self.native, "base"),
            ("majority", self.native, "trial"),
            ("nuner", counts, "base"),
            ("conditional", counts, "trial"),
        ):
            queues[name] = _queue(totals_by_arm, arm, self.cues[name])
            queues[name]["ordered_output_sha256"] = self.digests[name].hexdigest()
        return {
            **totals,
            "distinct_texts": len(self.texts),
            "distinct_templates": len(self.templates),
            "marked_places_after_cue": self.cues["marked_places"],
            "calls": {
                "always_nuner": counts["rows"],
                "conditional_nuner": counts["rows"] - self.skipped,
                "skipped_nuner": self.skipped,
            },
            "queues": queues,
            "paired": {key: counts[key] for key in PAIRED_FIELDS},
            "ordered_source_sha256": self.digests["source"].hexdigest(),
            "ordered_gold_sha256": self.digests["gold"].hexdigest(),
        }


def score_split(
    rows,
    heuristic,
    majority,
    nuner,
    memberships,
    training_places,
    *,
    place_labels=massive.place_labels,
    person_labels=massive.person_labels,
):
    """Score aligned typed outputs. Calls count utterances on which each policy requests NuNER."""
    groups = {"full": _Group()}
    seen = set()
    partition = None
    for row, base, catalog, neural in zip(
        rows, heuristic, majority, nuner, strict=True
    ):
        if partition is None:
            partition = (row.cohort, row.split)
            if partition == (massive.COHORT, "test"):
                groups.update((name, _Group()) for name in TEST_GROUPS)
        if (row.cohort, row.split) != partition or row.identity in seen:
            raise ValueError(
                "Routing requires unique source IDs from one cohort and split"
            )
        seen.add(row.identity)
        selected = memberships[row.identity]
        if (
            "full" not in selected
            or len(selected) != len(set(selected))
            or not set(selected) <= groups.keys()
        ):
            raise ValueError(f"Invalid cohort groups for {row.identity}")

        base, catalog, neural = tuple(base), tuple(catalog), tuple(neural)
        catalog_locs = tuple(span for span in catalog if span[2] == "LOC")
        conditional = catalog_locs or neural
        outputs = dict(zip(ARMS, (base, catalog, neural, conditional), strict=True))
        native = score_row(
            row, base, catalog, place_labels, person_labels, training_places
        )
        routed = score_row(
            row, neural, conditional, place_labels, person_labels, training_places
        )

        cue_starts = {
            start
            for (a, b), (start, _) in zip(row.tokens, row.tokens[1:])
            if row.text[a:b].casefold() in CUES
        }
        cue_places = {
            (a, b)
            for a, b, kind in row.spans
            if a in cue_starts and kind in place_labels
        }
        cues = {"marked_places": len(cue_places)}
        records = {"source": sha(row.text.encode()), "gold": row.spans, **outputs}
        for name, spans in outputs.items():
            cues[name] = len(
                cue_places.intersection((a, b) for a, b, kind in spans if kind == "LOC")
            )
        records = {
            key: canonical([row.identity, value]) + b"\n"
            for key, value in records.items()
        }
        text, template = normalized_key(row.text), template_key(row)
        for group in selected:
            groups[group].add(
                native, routed, cues, bool(catalog_locs), records, text, template
            )
    if partition is None:
        raise ValueError("Cannot score an empty routing split")
    return {name: group.result() for name, group in groups.items()}


def replay(cache, source_name, split, panel, predictions_path):
    """Read both native policies and the complete aligned private NuNER JSONL offline."""
    from norwegian_lowercase_places import native_outputs

    source = SOURCES[source_name]
    permitted = MASSIVE_SPLITS if source_name == "massive" else ("external",)
    if split not in permitted:
        raise ValueError(f"No {split} split for {source_name}")
    massive_rows = massive.load(cache)
    policies, surfaces, metadata = inventories(
        r for r in massive_rows if r.split == "train"
    )
    if source_name == "massive":
        rows = [r for r in massive_rows if r.split == split]
        memberships = group_memberships(massive_rows)
    else:
        rows = [r for r in source.load(cache) if r.split == split]
        memberships = {r.identity: ("full",) for r in rows}

    first, second = tee(native_outputs(panel, policies["majority"], rows))
    with predictions_path.open("rb") as raw:
        neural = (
            read_predictions(r, json.loads(line))
            for r, line in zip(rows, raw, strict=True)
        )
        groups = score_split(
            rows,
            (a for a, _ in first),
            (b for _, b in second),
            neural,
            memberships,
            surfaces,
            place_labels=source.place_labels,
            person_labels=source.person_labels,
        )
    return {
        "schema": "anno.lowercase-place-routing/v1",
        "source": source_name,
        "cohort": source.COHORT,
        "split": split,
        "place_labels": sorted(source.place_labels),
        "person_labels": sorted(source.person_labels),
        "call_unit": "utterances requesting NuNER, simulated from saved predictions",
        "catalog": {
            "training_rows": metadata["training_rows"],
            "entries": metadata["majority_entries"],
            "entries_sha256": metadata["majority_entries_sha256"],
        },
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--split", required=True, choices=(*MASSIVE_SPLITS, "external"))
    parser.add_argument(
        "--panel", required=True, type=Path, help="Native lexicon_panel binary"
    )
    parser.add_argument(
        "--nuner-predictions",
        required=True,
        type=Path,
        help="Private NuNER JSONL in the requested split's source order",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Aggregate JSON receipt"
    )
    args = parser.parse_args()
    if args.nuner_predictions.resolve() == args.output.resolve():
        parser.error("The aggregate output and private predictions need separate paths")
    result = replay(
        args.cache,
        args.source,
        args.split,
        args.panel.resolve(),
        args.nuner_predictions,
    )
    write_atomic(
        args.output, [(json.dumps(result, indent=2, sort_keys=True) + "\n").encode()]
    )


if __name__ == "__main__":
    main()
