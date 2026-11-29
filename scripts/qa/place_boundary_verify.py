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
PUBLIC_CONFIDENCE = EVAL / "place-boundary-confidence.json"
EXECUTABLE = "panel.native_evidence.backend.executable_sha256"
BUILD_HASHES = frozenset({EXECUTABLE})
CERTIFIED_HASHES = BUILD_HASHES | {
    "panel.ordered_confidence_sha256",
    "panel.native_evidence.ordered_confidence_sha256",
    "panel.native_evidence.predictions_file_sha256",
}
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


def differences(expected, measured, published, allowed_hashes, path="panel"):
    if (
        path in allowed_hashes
        and isinstance(measured, str)
        and SHA256.fullmatch(measured)
    ):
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
                yield from differences(
                    value, actual, published[name], allowed_hashes, f"{path}.{name}"
                )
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
            yield from differences(
                value, actual, shape, allowed_hashes, f"{path}[{index}]"
            )
        if len(measured) > len(expected):
            yield f"{path}.<unexpected items> ({len(measured) - len(expected)})"
    else:
        yield f"{path} expected={display(expected, published)} measured={display(measured, published)}"


def verify(
    corpus,
    reference,
    measured,
    *,
    predictions=None,
    confidence_reference=None,
    strict_bitwise=False,
):
    """Without a private stream require exact published scores and prediction bytes."""
    if predictions is None and confidence_reference is not None:
        raise ValueError(
            "A confidence reference requires the measured private predictions"
        )
    key = PANELS[corpus]
    validate(reference)
    original = reference[key]
    changed_scores = (
        isinstance(measured, dict)
        and measured.get("ordered_confidence_sha256")
        != original["ordered_confidence_sha256"]
    )
    bounded = predictions is not None and not strict_bitwise and changed_scores
    # Field names come only from the checked public schema. Both extra measured
    # keys and arbitrary fields in a caller-supplied reference stay out of logs.
    mismatches = list(
        differences(
            original,
            measured,
            read(PUBLIC_STUDY)[key],
            CERTIFIED_HASHES if bounded else BUILD_HASHES,
        )
    )
    if mismatches:
        raise ValueError(
            f"The complete {corpus} replay differs from the published panel\n"
            + "\n".join(mismatches)
        )
    validate({**reference, key: measured})
    recorded_binary = original["native_evidence"]["backend"]["executable_sha256"]
    measured_binary = measured["native_evidence"]["backend"]["executable_sha256"]

    native = measured["native_evidence"]
    receipt = {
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
    if predictions is not None:
        from place_boundary_confidence import prove, read_anchors

        try:
            anchors = read_anchors(confidence_reference or PUBLIC_CONFIDENCE)
            proof = prove(
                corpus,
                original,
                measured,
                Path(predictions),
                anchors,
                strict=strict_bitwise,
            )
        except OSError:
            raise ValueError(
                "Could not read the numeric reference or private predictions"
            ) from None
        expected = {
            "status": "bounded" if bounded else "exact",
            "rows": measured["rows"],
            "reference_confidence_sha256": original["ordered_confidence_sha256"],
            "measured_confidence_sha256": measured["ordered_confidence_sha256"],
            "reference_predictions_file_sha256": original["native_evidence"][
                "predictions_file_sha256"
            ],
            "measured_predictions_file_sha256": native["predictions_file_sha256"],
        }
        if any(proof.get(field) != value for field, value in expected.items()):
            raise ValueError(
                "The private numeric proof does not bind both published and measured fingerprints"
            )
        receipt["schema"] = "anno.place-boundary-source-verification/v2"
        receipt["confidence_proof"] = proof
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=PANELS, required=True)
    parser.add_argument("--reference", type=Path, default=PUBLIC_STUDY)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Private native JSONL to certify against the original score bins",
    )
    parser.add_argument(
        "--confidence-reference",
        type=Path,
        help="Original numeric anchors for both English tests (default: docs/eval/place-boundary-confidence.json)",
    )
    parser.add_argument(
        "--strict-bitwise",
        action="store_true",
        help="Require identical binary32 scores and prediction bytes",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.confidence_reference is not None and args.predictions is None:
        parser.error("--confidence-reference requires --predictions")
    inputs = [PUBLIC_STUDY, args.reference, args.panel]
    if args.predictions is not None:
        inputs.extend(
            (args.predictions, args.confidence_reference or PUBLIC_CONFIDENCE)
        )
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Use a separate output for the verification receipt")
    receipt = verify(
        args.corpus,
        read(args.reference),
        read(args.panel),
        predictions=args.predictions,
        confidence_reference=args.confidence_reference,
        strict_bitwise=args.strict_bitwise,
    )
    write(args.output, receipt)


if __name__ == "__main__":
    main()
