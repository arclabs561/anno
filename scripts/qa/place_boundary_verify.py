"""Verify an independent native English replay against every published panel field."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from english_ner_source_replay import EVAL
from nordic_place_review import digest, write
from place_boundary_review import validate
from replay_reader_cases import unique_fields

PANELS = {"restaurant": "confirmation", "atis": "secondary"}


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def verify(corpus, reference, measured):
    key = PANELS[corpus]
    validate(reference)
    validate({**reference, key: measured})
    original = reference[key]
    recorded_binary = original["native_evidence"]["backend"]["executable_sha256"]
    measured_binary = measured["native_evidence"]["backend"]["executable_sha256"]
    comparable = deepcopy(measured)
    comparable["native_evidence"]["backend"]["executable_sha256"] = recorded_binary
    # Sorted canonical JSON also catches changed types such as false in place of 0.
    if digest(comparable) != digest(original):
        raise ValueError(
            f"The complete {corpus} replay differs from the published panel"
        )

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
    parser.add_argument(
        "--reference", type=Path, default=EVAL / "place-boundary-review.json"
    )
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {args.reference.resolve(), args.panel.resolve()}:
        parser.error("Use a separate output for the verification receipt")
    write(args.output, verify(args.corpus, read(args.reference), read(args.panel)))


if __name__ == "__main__":
    main()
