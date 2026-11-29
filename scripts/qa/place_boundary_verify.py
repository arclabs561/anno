"""Verify an independent native English replay against every published panel field."""

import argparse
import json
import re
from pathlib import Path

from english_ner_source_replay import EVAL
from nordic_place_review import digest, write
from place_boundary_review import validate
from replay_reader_cases import unique_fields

PANELS = {"restaurant": "confirmation", "atis": "secondary"}
PUBLIC_STUDY = EVAL / "place-boundary-review.json"
EXECUTABLE = "panel.native_evidence.backend.executable_sha256"
SHA256 = re.compile(r"[0-9a-f]{64}")
MISSING = object()


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def display(value, published):
    """Show only counts and well-formed hashes in fields of that published type."""
    if value is MISSING:
        return "<missing>"
    if type(published) is int and type(value) is int:
        return str(value)
    if (
        isinstance(published, str)
        and SHA256.fullmatch(published)
        and isinstance(value, str)
        and SHA256.fullmatch(value)
    ):
        return value
    return f"<{type(value).__name__}>"


def differences(expected, measured, published, path="panel"):
    if path == EXECUTABLE and isinstance(measured, str) and SHA256.fullmatch(measured):
        return
    if measured is not MISSING and digest(expected) == digest(measured):
        return
    if (
        isinstance(expected, dict)
        and isinstance(measured, dict)
        and isinstance(published, dict)
    ):
        unknown = len(measured.keys() - expected.keys())
        for name, value in sorted(expected.items()):
            actual = measured.get(name, MISSING)
            if name in published:
                yield from differences(value, actual, published[name], f"{path}.{name}")
            elif actual is MISSING or digest(value) != digest(actual):
                unknown += 1
        if unknown:
            yield f"{path}.<unlisted fields> ({unknown})"
    elif (
        isinstance(expected, list)
        and isinstance(measured, list)
        and isinstance(published, list)
    ):
        for index, value in enumerate(expected):
            actual = measured[index] if index < len(measured) else MISSING
            shape = published[index] if index < len(published) else None
            yield from differences(value, actual, shape, f"{path}[{index}]")
        if len(measured) > len(expected):
            yield f"{path}.<unexpected items> ({len(measured) - len(expected)})"
    else:
        yield f"{path} expected={display(expected, published)} measured={display(measured, published)}"


def verify(corpus, reference, measured):
    key = PANELS[corpus]
    validate(reference)
    original = reference[key]
    # Field names come only from the checked public schema. Both extra measured
    # keys and arbitrary fields in a caller-supplied reference stay out of logs.
    mismatches = list(differences(original, measured, read(PUBLIC_STUDY)[key]))
    if mismatches:
        raise ValueError(
            f"The complete {corpus} replay differs from the published panel\n"
            + "\n".join(mismatches)
        )
    validate({**reference, key: measured})
    recorded_binary = original["native_evidence"]["backend"]["executable_sha256"]
    measured_binary = measured["native_evidence"]["backend"]["executable_sha256"]

    # Emit a compact receipt. The full panel is recoverable from the checked
    # reference and measured executable hash. Private predictions stay on the runner.
    native = measured["native_evidence"]
    return {
        "schema": "anno.place-boundary-source-verification/v1",
        "corpus": corpus,
        "method_commit": reference["method_commit"],
        "rows": measured["rows"],
        "reference_panel_sha256": digest(original),
        "measured_panel_sha256": digest(measured),
        "reference_executable_sha256": recorded_binary,
        "measured_executable_sha256": measured_binary,
        "test_file_sha256": native["source"]["sha256"],
        "train_file_sha256": measured["training_source_sha256"],
        "predictions_file_sha256": native["predictions_file_sha256"],
        "ordered_native_spans_sha256": measured["ordered_native_spans_sha256"],
        "ordered_confidence_sha256": measured["ordered_confidence_sha256"],
        "ordered_review_spans_sha256": {
            stage: {
                arm: measured[stage][arm]["ordered_spans_sha256"]
                for arm in ("baseline", "candidate")
            }
            for stage in ("pool", "paid")
        },
        "paid_exact_matches": {
            arm: measured["paid"][arm]["correct"] for arm in ("baseline", "candidate")
        },
        "paid_gained": measured["paid"]["gained"],
        "paid_lost": measured["paid"]["lost"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=PANELS, required=True)
    parser.add_argument("--reference", type=Path, default=PUBLIC_STUDY)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {args.reference.resolve(), args.panel.resolve()}:
        parser.error("Use a separate output for the verification receipt")
    write(args.output, verify(args.corpus, read(args.reference), read(args.panel)))


if __name__ == "__main__":
    main()
