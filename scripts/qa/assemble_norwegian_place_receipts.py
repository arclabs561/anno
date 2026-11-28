"""Assemble stock, routing and confidence-budget receipts for four complete splits."""

import argparse
import json
import re
from pathlib import Path

import norwegian_clinical_source as clinical
import norwegian_massive_source as massive
from norwegian_nuner_places import (
    CHECKPOINT,
    FILES,
    SOURCES,
    verify_receipt,
    write_atomic,
)
from norwegian_place_review_budget import CUTOFF, FREEZE, LIMIT, NATIVE_CUTOFF_BITS

SPLITS = (
    ("massive", "train"),
    ("massive", "validation"),
    ("massive", "test"),
    ("clinical", "external"),
)
SCHEMA = "anno.norwegian-lowercase-neural/v1"
CONFIDENCE_DIGEST = "ordered_confidence_sha256"


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _require_same(measured, expected, field):
    """Compare JSON values and report the first changed path, including scalar type changes."""
    if type(measured) is not type(expected):
        raise ValueError(f"Receipt type differs at {field}")
    if isinstance(expected, dict):
        if measured.keys() != expected.keys():
            raise ValueError(f"Receipt fields differ at {field}")
        for key in expected:
            _require_same(measured[key], expected[key], f"{field}.{key}")
    elif isinstance(expected, list):
        if len(measured) != len(expected):
            raise ValueError(f"Receipt length differs at {field}")
        for i, (actual, previous) in enumerate(zip(measured, expected, strict=True)):
            _require_same(actual, previous, f"{field}[{i}]")
    elif json.dumps(measured, allow_nan=False) != json.dumps(expected, allow_nan=False):
        raise ValueError(f"Receipt value differs at {field}")


def verify_split_receipts(
    measured, expected, *, verified_confidence_hashes: tuple[str, str] | None = None
):
    """Compare a full split. Only a completed numeric check may pass (measured, expected) hashes."""
    for receipts in (measured, expected):
        if not isinstance(receipts, dict) or receipts.keys() != {
            "stock",
            "routing",
            "budget",
        }:
            raise ValueError("Expected exactly the stock, routing and budget receipts")
        if any(not isinstance(value, dict) for value in receipts.values()):
            raise ValueError("Expected JSON objects for all three split receipts")
        digest = receipts["budget"].get(CONFIDENCE_DIGEST)
        if not _is_sha256(digest):
            raise ValueError(f"Missing or invalid budget.{CONFIDENCE_DIGEST}")

    hashes = (
        measured["budget"][CONFIDENCE_DIGEST],
        expected["budget"][CONFIDENCE_DIGEST],
    )
    if verified_confidence_hashes is not None and (
        type(verified_confidence_hashes) is not tuple
        or verified_confidence_hashes != hashes
    ):
        raise ValueError(
            "Verified confidence hashes must match the measured and expected receipts in order"
        )

    stock, previous = measured["stock"], expected["stock"]
    for item in (stock, previous):
        backend = item.get("backend")
        if not isinstance(backend, dict) or not backend:
            raise ValueError("Missing stock.backend")
        executable = backend.get("executable_sha256")
        if not _is_sha256(executable):
            raise ValueError("Missing or invalid stock.backend.executable_sha256")
        if (
            not isinstance(backend.get("version"), str)
            or not backend["version"].strip()
        ):
            raise ValueError("Missing or invalid stock.backend.version")
    # The stock verifier permits executable and version differences. Keep every
    # other field, including the set of splits, under exact comparison.
    comparable_backend = dict(stock["backend"])
    for field in ("executable_sha256", "version"):
        comparable_backend[field] = previous["backend"][field]
    _require_same({**stock, "backend": comparable_backend}, previous, "stock")
    try:
        verify_receipt(stock, previous)
    except KeyError as error:
        raise ValueError(f"Missing required stock receipt field {error}") from error
    _require_same(measured["routing"], expected["routing"], "routing")
    budget = measured["budget"]
    if verified_confidence_hashes is not None:
        budget = {**budget, CONFIDENCE_DIGEST: hashes[1]}
    _require_same(budget, expected["budget"], "budget")


def check_pair(source_name, split, stock, routing):
    """Require agreement on complete scope, ordered inputs and observed typed outputs."""
    source = SOURCES[source_name]
    full = routing["groups"]["full"]
    panel = stock["splits"][split]
    queue = full["queues"]["nuner"]
    size = (
        massive.source_info["partitions"][split]["rows"]
        if source_name == "massive"
        else clinical.ROWS
    )

    def equal(field, actual, expected):
        if actual != expected:
            raise ValueError(f"{source_name} {split}: receipts disagree on {field}")

    equal("stock schema", stock["schema"], "anno.norwegian-nuner-places/v1")
    equal("routing schema", routing["schema"], "anno.lowercase-place-routing/v1")
    equal(
        "source and split",
        (routing["source"], routing["split"], set(stock["splits"])),
        (source_name, split, {split}),
    )
    equal(
        "cohort", (stock["cohort"], routing["cohort"]), (source.COHORT, source.COHORT)
    )
    groups = (
        {"full", "distinct_new_text", "new_template"}
        if (source_name, split) == ("massive", "test")
        else {"full"}
    )
    equal("routing groups", set(routing["groups"]), groups)
    equal(
        "rows",
        (panel["rows"], full["rows"], full["calls"]["always_nuner"]),
        (size, size, size),
    )
    equal(
        "source files",
        stock["source"]["files_sha256"],
        {f["path"]: f["sha256"] for f in source.source_info["files"]},
    )
    if source_name == "massive":
        equal(
            "publisher fields",
            panel["ordered_publisher_fields_sha256"],
            massive.source_info["partitions"][split]["ordered_fields_sha256"],
        )
    for key, value in (
        ("requested", "nuner"),
        ("observed", "nuner"),
        ("checkpoint", CHECKPOINT),
        ("checkpoint_sha256", FILES),
        ("prompts", ["person", "organization", "location"]),
        ("threshold", 0.5),
    ):
        equal(f"backend {key}", stock["backend"][key], value)
    for key, labels, denominator in (
        ("place_labels", source.place_labels, "marked_places"),
        ("person_labels", source.person_labels, "marked_people"),
    ):
        equal(key, (stock[key], routing[key]), (sorted(labels), sorted(labels)))
        equal(
            denominator,
            full[denominator],
            sum(panel["recorded_slots"].get(t, 0) for t in labels),
        )
    for field in ("ordered_source_sha256", "ordered_gold_sha256"):
        equal(field, full[field], panel[field])
    equal(
        "ordered_output_sha256",
        queue["ordered_output_sha256"],
        panel["ordered_output_sha256"],
    )
    emitted = panel["output_suggestions"]
    equal("all location suggestions", queue["suggestions"], emitted.get("LOC", 0))
    equal("all person suggestions", queue["per_suggestions"], emitted.get("PER", 0))
    equal(
        "other suggestions",
        queue["other_suggestions"],
        sum(n for k, n in emitted.items() if k not in {"LOC", "PER"}),
    )
    outcomes = panel["suggestion_outcomes"]["LOC"]
    for key, recorded in (
        ("exact_place_suggestions", "exact_place"),
        ("exact_person", "exact_person"),
        ("exact_other", "other_exact"),
        ("partial", "partial"),
        ("unmarked", "unmarked"),
    ):
        equal(f"location outcome {key}", queue[key], outcomes[recorded])
    unique = panel["unique_exact_slots"]
    for field, kind, labels in (
        ("correct", "LOC", source.place_labels),
        ("people_exact_loc", "LOC", source.person_labels),
        ("correct_typed_people", "PER", source.person_labels),
    ):
        equal(field, queue[field], sum(unique[kind][t] for t in labels))


def check_budget(source, split, stock, routing, budget):
    """Verify that confidence selection starts from the identical stock and gold."""
    full = routing["groups"]["full"]
    stock_queue = full["queues"]["nuner"]
    expected = {
        "schema": "anno.norwegian-place-review-budget/v1",
        "source": source,
        "cohort": stock["cohort"],
        "split": split,
        "checkpoint": stock["backend"]["checkpoint"],
        "method_commit": FREEZE,
        "place_labels": stock["place_labels"],
        "person_labels": stock["person_labels"],
        "neural_calls": full["rows"],
        "ordered_output_sha256": stock["splits"][split]["ordered_output_sha256"],
    }
    for key in (
        "rows",
        "marked_places",
        "marked_places_seen",
        "marked_places_unseen",
        "marked_people",
        "ordered_source_sha256",
        "ordered_gold_sha256",
    ):
        expected[key] = full[key]
    for key, value in expected.items():
        if budget[key] != value:
            raise ValueError(f"{source} {split}: confidence budget disagrees on {key}")
    for key, value in (
        ("score_090_inclusive", CUTOFF),
        ("score_090_native_float32_bits", NATIVE_CUTOFF_BITS),
        ("top_200_maximum", LIMIT),
        ("ties", "publisher row order, then native entity order"),
    ):
        if budget["selection"][key] != value:
            raise ValueError(f"{source} {split}: unexpected confidence selection {key}")
    if not _is_sha256(budget.get(CONFIDENCE_DIGEST)):
        raise ValueError(f"{source} {split}: invalid scored confidence fingerprint")
    queues = budget["queues"]
    if set(queues) != {"nuner", "score_090", "top_200"}:
        raise ValueError(f"{source} {split}: expected all three confidence queues")
    for key in (
        "suggestions",
        "correct",
        "correct_seen",
        "correct_unseen",
        "exact_place_suggestions",
        "exact_person",
        "exact_other",
        "partial",
        "unmarked",
        "people_exact_loc",
        "people_partial_only_loc",
        "ordered_output_sha256",
    ):
        if queues["nuner"][key] != stock_queue[key]:
            raise ValueError(
                f"{source} {split}: unfiltered confidence queue disagrees on {key}"
            )
    for name, queue in queues.items():
        if any(
            queue[key] != stock_queue[key]
            for key in ("per_suggestions", "other_suggestions", "correct_typed_people")
        ):
            raise ValueError(
                f"{source} {split}: {name} changed a non-location output count"
            )
    if queues["top_200"]["suggestions"] != min(LIMIT, stock_queue["suggestions"]):
        raise ValueError(f"{source} {split}: incorrect capped location workload")


def assemble(directory):
    """Read only the twelve named aggregate files, retaining each original receipt."""
    splits = {}
    catalog = None
    for source, split in SPLITS:
        key = f"{source}-{split}"
        artifact = directory / f"norwegian-neural-{key}"
        if artifact.is_dir():
            stock_path = artifact / "stock.json"
            routing_path = artifact / "routing.json"
            budget_path = artifact / "budget.json"
        else:
            stock_path = directory / f"nuner-{key}.aggregate.json"
            routing_path = directory / f"route-{key}.json"
            budget_path = directory / f"budget-{key}.json"
        stock = json.loads(stock_path.read_bytes())
        routing = json.loads(routing_path.read_bytes())
        budget = json.loads(budget_path.read_bytes())
        check_pair(source, split, stock, routing)
        check_budget(source, split, stock, routing, budget)
        if catalog is None:
            catalog = routing["catalog"]
        if (
            routing["catalog"] != catalog
            or catalog["entries"] != 341
            or catalog["training_rows"]
            != massive.source_info["partitions"]["train"]["rows"]
        ):
            raise ValueError(f"Unexpected majority training catalog for {key}")
        splits[key] = {"stock": stock, "routing": routing, "budget": budget}
    return {"schema": SCHEMA, "splits": splits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="Downloaded norwegian-neural-* CI artifact directories or local nuner-*.aggregate.json, route-*.json and budget-*.json files for each split",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected",
        type=Path,
        help="Compare all counts, policies and hashes with a published receipt, allowing the local executable build to differ",
    )
    args = parser.parse_args()
    result = assemble(args.directory)
    if args.expected:
        expected = json.loads(args.expected.read_bytes())
        if (
            not isinstance(expected, dict)
            or expected.keys() != {"schema", "splits"}
            or expected["schema"] != SCHEMA
            or not isinstance(expected["splits"], dict)
            or result["splits"].keys() != expected["splits"].keys()
        ):
            raise ValueError("Expected receipt has a different schema or split scope")
        for key, pair in result["splits"].items():
            try:
                verify_split_receipts(pair, expected["splits"][key])
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
    write_atomic(
        args.output,
        [
            (
                json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            ).encode()
        ],
    )


if __name__ == "__main__":
    main()
