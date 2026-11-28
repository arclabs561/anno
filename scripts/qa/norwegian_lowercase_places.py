# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==26.0.1"]
# ///
"""Measure the cost of native location dictionaries against complete Norwegian source files."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import norwegian_clinical_source as clinical
import norwegian_massive_source as massive
import norwegian_municipality_source as ssb
import norwegian_wikiann_source as wikiann
from english_ner_source_replay import EVAL, canonical, sha
from lowercase_place_metrics import LOC_OUTCOMES, inventories, score_row
from lowercase_place_routing import group_memberships
from norwegian_review_transfer import label_definitions, norne_rows

PRIOR = "567939a3b4e119e8db13187bb65a39d8019a6973"
COUNTS = (
    "outputs",
    "per",
    "other",
    "loc",
    "place_exact",
    "place_exact_seen",
    "place_exact_unseen",
    "person_exact",
    "people_touched_by_loc",
    *(f"loc_{name}" for name in LOC_OUTCOMES),
)
EFFECTS = (
    "place_gained",
    "place_lost",
    "person_gained",
    "person_lost",
    "added_loc",
    *(f"added_loc_{name}" for name in LOC_OUTCOMES),
    "added_loc_touching_person",
    "new_loc_on_person",
    "new_exact_loc_on_person",
    "new_loc_on_retained_correct_person",
)
PREFIX_COUNTS = (
    "changed_rows",
    "base_loc",
    "trial_loc",
    "place_retained",
    "place_gained",
    "place_lost",
    "added_loc",
    "removed_loc",
    "new_loc_on_person",
)


def read_native(row, output):
    if (
        output["id"],
        output["source_sha256"],
        output["baseline_model"],
        output["lexicon_model"],
    ) != (row.identity, sha(row.text.encode()), "heuristic", "lexicon"):
        raise ValueError(f"Wrong native input or observed backend at {row.identity}")
    result = []
    for arm in ("baseline", "lexicon"):
        spans = []
        for item in output[arm]:
            start, end, label = item["start"], item["end"], item["type"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= len(row.text)
                or row.text[start:end] != item["text"]
                or not isinstance(label, str)
                or not label
                or (arm == "lexicon" and label != "LOC")
            ):
                raise ValueError(
                    f"Invalid native label, surface or Unicode bounds at {row.identity}"
                )
            spans.append((start, end, label))
        if arm == "lexicon" and len(spans) != len(set(spans)):
            raise ValueError(f"Duplicate dictionary prediction at {row.identity}")
        result.append(spans)
    return tuple(result)


def native_outputs(binary, entries, rows):
    """Yield (heuristic, lexicon) from the native example in validated source order."""
    with TemporaryDirectory() as tmp:
        catalog = Path(tmp) / "entries.json"
        catalog.write_bytes(canonical(sorted(entries)))
        env = {
            **os.environ,
            "ANNO_NO_DOWNLOADS": "1",
            "ANNO_S3_CACHE": "0",
            "ANNO_CACHE_DIR": tmp,
        }
        for chunk in batched(rows, 1024):
            inputs = b"".join(
                canonical({"id": r.identity, "text": r.text}) + b"\n" for r in chunk
            )
            run = subprocess.run(
                [Path(binary).resolve(), catalog],
                input=inputs,
                capture_output=True,
                check=False,
                env=env,
            )
            if run.returncode:
                raise RuntimeError(
                    f"Native lexicon panel exited {run.returncode} on batch starting at {chunk[0].identity}"
                )
            for row, line in zip(chunk, run.stdout.splitlines(), strict=True):
                yield read_native(row, json.loads(line))


def augmented(baseline, lexicon):
    """Keep all heuristic outputs and add each missing typed location."""
    existing = set(baseline)
    return [*baseline, *(span for span in lexicon if span not in existing)]


def measure(rows, dictionaries, training_places, fixed, prior, expected):
    if len({r.identity for r in rows}) != len(rows):
        raise ValueError("Repeated source identity")
    definitions = label_definitions()
    memberships = group_memberships(r for r in rows if r.cohort == massive.COHORT)
    panels = defaultdict(lambda: defaultdict(Counter))
    base_hashes = defaultdict(hashlib.sha256)
    output_hashes = defaultdict(lambda: defaultdict(hashlib.sha256))
    streams = [
        native_outputs(fixed, entries, rows) for entries in dictionaries.values()
    ]
    old = native_outputs(prior, dictionaries["raw"], rows)
    for row, previous, *arms in zip(rows, old, *streams, strict=True):
        key = row.cohort, row.split
        _, places, people = definitions[row.cohort]
        baseline, previous_lex = previous
        base_hashes[key].update(
            canonical([row.identity, sha(row.text.encode()), row.spans, baseline])
            + b"\n"
        )
        observed = {}
        records = {}
        for policy, (other_baseline, lex) in zip(dictionaries, arms, strict=True):
            if baseline != other_baseline:
                raise ValueError(
                    f"Native heuristic changed between candidates at {row.identity}"
                )
            observed[policy] = score_row(
                row, baseline, augmented(baseline, lex), places, people, training_places
            )
            records[policy] = canonical([row.identity, lex]) + b"\n"
            if policy == "raw":
                prefix = score_row(
                    row, previous_lex, lex, places, people, training_places
                )
                prefix["changed_rows"] = int(previous_lex != lex)
                observed["prefix"] = {field: prefix[field] for field in PREFIX_COUNTS}
        records["prior_raw"] = canonical([row.identity, previous_lex]) + b"\n"
        for group in memberships.get(row.identity, ("full",)):
            split_group = (*key, group)
            for name, counts in observed.items():
                panels[split_group][name].update(counts)
            for name, record in records.items():
                output_hashes[split_group][name].update(record)
    full_keys = {(cohort, split) for cohort, split, group in panels if group == "full"}
    if full_keys != set(expected):
        raise ValueError(
            "Complete source replay has different splits from the independent Norwegian study"
        )
    result = []
    for (cohort, split, group), arms in sorted(panels.items()):
        key = cohort, split
        ref_kind, places, people = definitions[cohort]
        ref = expected[key]
        baseline_hash = base_hashes[key].hexdigest()
        counts = arms["raw"]
        if baseline_hash != ref[
            "ordered_source_annotations_and_predictions_sha256"
        ] or (
            group == "full"
            and any(
                counts[name] != ref[name]
                for name in ("rows", "marked_places", "marked_people")
            )
        ):
            raise ValueError(
                f"Source, labels or stock heuristic differ from the earlier replay on {key}"
            )
        policies = {"heuristic": {name: counts["base_" + name] for name in COUNTS}}
        for name in dictionaries:
            policy = {field: arms[name]["trial_" + field] for field in COUNTS}
            policy["added_to_heuristic"] = {
                field: arms[name][field] for field in EFFECTS
            }
            policies[name] = policy
        digests = output_hashes[cohort, split, group]
        result.append(
            {
                "cohort": cohort,
                "split": split,
                "group": group,
                "reference": ref_kind,
                "place_labels": sorted(places),
                "person_labels": sorted(people),
                **{
                    field: counts[field]
                    for field in (
                        "rows",
                        "marked_places",
                        "marked_people",
                        "marked_places_seen",
                        "marked_places_unseen",
                    )
                },
                "policies": policies,
                "prior_to_fixed_raw_lexicon": dict(arms["prefix"]),
                "full_split_source_gold_heuristic_sha256": baseline_hash,
                "ordered_native_lexicon_outputs_sha256": {
                    name: digest.hexdigest() for name, digest in digests.items()
                },
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--norne-archive", type=Path, required=True)
    parser.add_argument(
        "--panel",
        type=Path,
        required=True,
        help="Current native lexicon_panel executable",
    )
    parser.add_argument(
        "--prior-panel",
        type=Path,
        required=True,
        help="Same example compiled against the pinned prior library",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch pinned independent inputs and municipal reference into the private cache",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.fetch:
        for source in (wikiann, massive, clinical, ssb):
            source.fetch(args.cache)
    commands = massive.load(args.cache)
    dictionaries, surfaces, fit = inventories(r for r in commands if r.split == "train")
    dictionaries["municipalities"] = ssb.load(args.cache)
    reference = (EVAL / "norwegian-review-transfer.json").read_bytes()
    expected = {(p["cohort"], p["split"]): p for p in json.loads(reference)["panels"]}
    rows = [
        *norne_rows(args.norne_archive),
        *wikiann.load(args.cache),
        *commands,
        *clinical.load(args.cache),
    ]
    receipt = {
        "schema": "anno.norwegian-lowercase-places/v1",
        "comparison_fixed_at": "797078f5d929472d97077334498906defe585f6f",
        "prior_lexicon_revision": PRIOR,
        "source_and_heuristic_reference": {
            "file": "norwegian-review-transfer.json",
            "sha256": sha(reference),
        },
        "training": fit,
        "municipalities": ssb.source_info,
        "rows": len(rows),
        "panels": measure(
            rows, dictionaries, surfaces, args.panel, args.prior_panel, expected
        ),
    }
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
