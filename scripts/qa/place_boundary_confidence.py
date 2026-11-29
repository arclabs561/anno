"""Certify every native score and both review rankings on the two English boundary tests."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import confidence_replay as numeric
from english_ner_source_replay import EVAL
from nordic_place_confidence import (
    BINS,
    DECISIONS,
    RAW,
    SOURCE,
    TYPED,
    _check_anchor,
    verify_stream,
)
from nordic_place_review import digest, write
from place_boundary_review import EXTERNAL, _validate_provenance, validate
from place_boundary_streams import _lock_parents
from replay_reader_cases import unique_fields

SCHEMA = "anno.place-boundary-confidence/v1"
PROOF_SCHEMA = "anno.place-boundary-confidence-proof/v1"
RANK_PROOF_SCHEMA = "anno.place-boundary-confidence-proof/v2"
PANELS = {"restaurant": "confirmation", "atis": "secondary"}
PUBLIC_STUDY = EVAL / "place-boundary-review.json"
FILE = "predictions_file_sha256"
# The original panel lacks the bin phases and the nonconfidence payload hash.
# Pin its separately captured numeric anchor so a replay cannot supply its own bins.
# Each pair contains the canonical JSON digests of the panel and its original anchor.
PUBLISHED = {
    "restaurant": (
        "a487c84ec1f576c1841e9870704ebfb1f1ef191761212cc18c1425b81b0d47e0",
        "7c5d95f17fe45637ffdba70f980de1f727bda16504876ce276175d31f95ad956",
    ),
    "atis": (
        "29f6a8794e53456dabaf9d1671b5a37686ba0fce9ad394f62af91addde214fa5",
        "b4ebf63ad0be2b6dee3416b05b265ce5cc67e9e3a6e38d5baff2ed6eabe5c157",
    ),
}


def decision_digest(panel):
    """Keep both full and paid rankings, all outcomes, source, producer and other metadata."""
    native = panel["native_evidence"]
    backend = {k: v for k, v in native["backend"].items() if k != "executable_sha256"}
    evidence = {k: v for k, v in native.items() if k not in (RAW, FILE)}
    stable = {k: v for k, v in panel.items() if k != RAW}
    return digest({**stable, "native_evidence": {**evidence, "backend": backend}})


def paid_decision_digest(panel):
    """Fingerprint all decision evidence except the ordering of the two complete pools."""
    pool = dict(panel["pool"])
    for arm in ("baseline", "candidate"):
        fields = dict(pool[arm])
        del fields["ordered_spans_sha256"]
        pool[arm] = fields
    return decision_digest({**panel, "pool": pool})


def _rank_comparison(
    corpus, original, measured, rank_proof, rank_anchors, source, predictions, status
):
    import place_boundary_ranks as ranks

    if rank_anchors is None:
        rank_anchors = ranks.read_anchors(EVAL / "place-boundary-ranks.json")
    ranks.validate_proof(corpus, original, measured, rank_proof, rank_anchors)
    # Matching aggregate fields cannot authenticate a private block's observed order.
    # Reconstruct it here even when a direct caller supplies a self-consistent witness.
    actual_ranks = ranks.prove_ranks(
        corpus, original, measured, source, predictions, rank_anchors
    )
    if digest(rank_proof) != digest(actual_ranks):
        raise ValueError(
            "English rank proof differs from the private source and prediction replay"
        )
    reference_paid = paid_decision_digest(original)
    measured_paid = paid_decision_digest(measured)
    if reference_paid != measured_paid:
        raise ValueError(
            "Paid English rankings, outcomes or other nonconfidence evidence changed"
        )
    pool = dict(measured["pool"])
    same_full_order = True
    field = "ordered_spans_sha256"
    for arm in ("baseline", "candidate"):
        original_order = original["pool"][arm][field]
        same_full_order = same_full_order and pool[arm][field] == original_order
        pool[arm] = {**pool[arm], field: original_order}
    if rank_proof["full_order_identical"] is not same_full_order:
        raise ValueError(
            "English rank proof disagrees with measured complete candidate orders"
        )
    if status == "exact" and not same_full_order:
        raise ValueError(
            "Identical English scores and native entities require identical complete candidate orders"
        )
    # The original decision anchor includes full order. Replace exactly those two fields
    # for the link check, and report the actual unmodified full digests separately.
    return {**measured, "pool": pool}, {
        "schema": RANK_PROOF_SCHEMA,
        "rank_proof_sha256": digest(rank_proof),
        "full_order_identical": same_full_order,
        "reference_decision_evidence_sha256": decision_digest(original),
        "measured_decision_evidence_sha256": decision_digest(measured),
        "reference_paid_decision_evidence_sha256": reference_paid,
        "measured_paid_decision_evidence_sha256": measured_paid,
    }


def _validate_anchors(anchors):
    if (
        not isinstance(anchors, dict)
        or anchors.keys() != {"schema", "method", "reference_panels_sha256", "splits"}
        or anchors["schema"] != SCHEMA
        or digest(anchors["method"]) != digest(numeric.METHOD)
        or any(
            not isinstance(anchors[field], dict)
            or anchors[field].keys() != PANELS.keys()
            for field in ("splits", "reference_panels_sha256")
        )
    ):
        raise ValueError(
            "Expected the original two English confidence anchors and method"
        )
    for corpus, key in PANELS.items():
        anchor = anchors["splits"][corpus]
        _check_anchor(anchor)
        reference = anchors["reference_panels_sha256"][corpus]
        if anchor["rows"] != EXTERNAL[key][1] or not numeric._digest(reference):
            raise ValueError(
                "Invalid English publisher count or reference panel fingerprint"
            )
        original_panel, original_anchor = PUBLISHED[corpus]
        if reference == original_panel and digest(anchor) != original_anchor:
            raise ValueError(
                "Confidence bins or evidence differ from the original published anchor"
            )


def read_anchors(path):
    """Read the two reference-only score profiles, rejecting duplicate or unknown fields."""
    anchors = json.loads(Path(path).read_bytes(), object_pairs_hook=unique_fields)
    _validate_anchors(anchors)
    return anchors


def _native_file_hash(path):
    # A repeated JSON key has no unambiguous value across readers. The numeric decoder
    # handles the remaining native schema checks and includes all nonconfidence fields.
    checksum = sha256()
    with path.open("rb") as source:
        for line in source:
            json.loads(line, object_pairs_hook=unique_fields)
            checksum.update(line)
    return checksum.hexdigest()


def _link_panel(panel, anchor, observed_raw):
    native = panel["native_evidence"]
    labels = native["outputs_by_type"]
    if (
        not isinstance(labels, dict)
        or not labels.keys() <= {"PER", "ORG", "LOC"}
        or any(type(count) is not int or count < 0 for count in labels.values())
        or sum(labels.values()) != anchor["scores"]
        or any(
            type(count) is not int or count != anchor["rows"]
            for count in (panel["rows"], native["rows"])
        )
        or panel[SOURCE] != anchor[SOURCE]
        or native[SOURCE] != anchor[SOURCE]
        or native[TYPED] != anchor[TYPED]
        or panel["ordered_native_spans_sha256"] != anchor[TYPED]
    ):
        raise ValueError(
            "English review panel disagrees on source, native types or counts"
        )
    if panel[RAW] != observed_raw or native[RAW] != observed_raw:
        raise ValueError(
            "English review panel disagrees with the private ordered confidence fingerprint"
        )
    if not numeric._digest(native[FILE]) or not numeric._digest(
        native["backend"]["executable_sha256"]
    ):
        raise ValueError("Invalid English native file or executable fingerprint")
    if decision_digest(panel) != anchor[DECISIONS]:
        raise ValueError(
            "English review rankings, outcomes or nonconfidence panel fields changed"
        )


def capture(panel, predictions_path):
    """Generate bin phases exclusively from the original panel's authenticated native bytes."""
    path = Path(predictions_path)
    with _lock_parents([path], exclusive=False):
        if _native_file_hash(path) != panel["native_evidence"][FILE]:
            raise ValueError(
                "Original private prediction bytes differ from the reference panel"
            )
        stream = numeric.read_stream(path)
    phases, _ = numeric.reference_phases(stream.scores)
    anchor = {
        "rows": stream.rows,
        "scores": len(stream.scores),
        **stream.hashes,
        "phase_codes": phases,
        BINS: numeric.binned_hash(stream.scores, phases),
        DECISIONS: decision_digest(panel),
    }
    _check_anchor(anchor)
    _link_panel(panel, anchor, stream.hashes[RAW])
    return anchor


def anchors_for(study, paths):
    """Combine the two original private streams and the complete review-panel fingerprints."""
    for key in PANELS.values():
        _validate_provenance(study[key], key, "test")
    anchors = {
        "schema": SCHEMA,
        "method": numeric.METHOD,
        "reference_panels_sha256": {c: digest(study[key]) for c, key in PANELS.items()},
        "splits": {c: capture(study[key], paths[c]) for c, key in PANELS.items()},
    }
    _validate_anchors(anchors)
    return anchors


def prove(
    corpus,
    reference_panel,
    measured_panel,
    predictions_path,
    anchors,
    *,
    strict=False,
    rank_proof=None,
    rank_anchors=None,
    rank_source=None,
):
    """Verify all scores. Only a separately source-verified rank proof can explain a tail reorder."""
    if corpus not in PANELS:
        raise ValueError("Unknown English boundary corpus")
    if rank_proof is None and (rank_anchors is not None or rank_source is not None):
        raise ValueError("English rank anchors require the measured rank proof")
    if rank_proof is not None and rank_source is None:
        raise ValueError("English rank proof requires the pinned private source")
    _validate_anchors(anchors)
    anchor = anchors["splits"][corpus]
    ref_digest = digest(reference_panel)
    if anchors["reference_panels_sha256"][corpus] != ref_digest:
        raise ValueError(
            "Original English panel does not match its confidence reference"
        )
    try:
        _validate_provenance(reference_panel, PANELS[corpus], "test")
        _link_panel(reference_panel, anchor, anchor[RAW])
        original_file = reference_panel["native_evidence"][FILE]
        path = Path(predictions_path)
        with _lock_parents([path], exclusive=False):
            observed_file = _native_file_hash(path)
            if observed_file != measured_panel["native_evidence"][FILE]:
                raise ValueError(
                    "Measured private prediction bytes disagree with the panel file fingerprint"
                )
            proof = verify_stream(path, anchor, corpus, strict_bitwise=strict)
        comparison = measured_panel
        decisions = {"schema": PROOF_SCHEMA, DECISIONS: anchor[DECISIONS]}
        if rank_proof is not None:
            comparison, decisions = _rank_comparison(
                corpus,
                reference_panel,
                measured_panel,
                rank_proof,
                rank_anchors,
                Path(rank_source),
                path,
                proof["status"],
            )
        _link_panel(comparison, anchor, proof["measured_confidence_sha256"])
        if proof["status"] == "exact" and observed_file != original_file:
            raise ValueError(
                "Bitwise-exact English scores require the original prediction bytes"
            )
    except (KeyError, TypeError):
        raise ValueError(
            "Invalid English review panel or private predictions"
        ) from None
    except OSError:
        raise ValueError("Could not read the private English predictions") from None
    return {
        **proof,
        **decisions,
        "corpus": corpus,
        "reference_panel_sha256": ref_digest,
        "measured_panel_sha256": digest(measured_panel),
        "reference_predictions_file_sha256": original_file,
        "measured_predictions_file_sha256": observed_file,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser(
        "generate", help="Regenerate from both original English private streams"
    )
    create.add_argument(
        "--restaurant",
        type=Path,
        required=True,
        help="Original MIT Restaurant native JSONL",
    )
    create.add_argument(
        "--atis", type=Path, required=True, help="Original ATIS native JSONL"
    )
    create.add_argument("--out", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() in {
            path.resolve() for path in (args.restaurant, args.atis, PUBLIC_STUDY)
        }:
            parser.error(
                "Choose an output distinct from the private streams and checked study"
            )
        study = json.loads(PUBLIC_STUDY.read_bytes(), object_pairs_hook=unique_fields)
        validate(study)
        if any(digest(study[key]) != PUBLISHED[c][0] for c, key in PANELS.items()):
            raise ValueError(
                "Generation requires the original published English panels"
            )
        write(args.out, anchors_for(study, {c: getattr(args, c) for c in PANELS}))
    except (OSError, KeyError, TypeError, ValueError):
        parser.exit(
            1,
            "Could not regenerate from the original published panels and private streams\n",
        )


if __name__ == "__main__":
    main()
