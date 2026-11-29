"""Locate changes in complete English review rankings without publishing individual spans."""

import argparse
import json
from pathlib import Path

import atis_boundary_source
import mit_restaurant_places
from english_ner_source_replay import EVAL
from nordic_place_review import check_hash, digest, require_keys, write
from nordic_place_streams import _validated
from place_boundary_review import location_proposals, ranked_locations
from place_boundary_streams import _inspect, _lock_parents
from place_review_mix import BUDGET, _ordered_spans_sha256
from replay_reader_cases import unique_fields

SCHEMA = "anno.place-boundary-ranks/v1"
PROOF_SCHEMA = "anno.place-boundary-rank-proof/v1"
BLOCK_SIZE = 100
ARMS = ("baseline", "candidate")
PANELS = {"restaurant": "confirmation", "atis": "secondary"}
ADAPTERS = {"restaurant": mit_restaurant_places, "atis": atis_boundary_source}
# Digests of the frozen study panels and the separately captured public rank anchors.
PUBLISHED_PANELS = {
    "restaurant": "a487c84ec1f576c1841e9870704ebfb1f1ef191761212cc18c1425b81b0d47e0",
    "atis": "29f6a8794e53456dabaf9d1671b5a37686ba0fce9ad394f62af91addde214fa5",
}
PUBLISHED_ANCHORS_SHA256 = (
    "7c60a7da63caf21698888b6b2fcc7b325f56c8357b4f9d9bb52a1af7fcec9ec5"
)
FILE = "predictions_file_sha256"


def _read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_fields)


def _profile(order, identities):
    def span_hash(spans):
        return _ordered_spans_sha256(spans, identities)

    blocks = []
    for start in range(0, len(order), BLOCK_SIZE):
        block = order[start : start + BLOCK_SIZE]
        blocks.append(
            {
                "first": start + 1,
                "last": start + len(block),
                "count": len(block),
                "order_sha256": span_hash(block),
            }
        )
    return {
        "candidates": len(order),
        "paid_reviews": min(len(order), BUDGET),
        "full_order_sha256": span_hash(order),
        "paid_order_sha256": span_hash(order[:BUDGET]),
        # Span sorts on publisher row ordinal, character start, then character end.
        "membership_sha256": span_hash(sorted(order)),
        "blocks": blocks,
    }


def _panel_ranks(panel, arm):
    full, paid = panel["pool"][arm], panel["paid"][arm]
    return {
        "candidates": full["suggestions"],
        "paid_reviews": paid["suggestions"],
        "full_order_sha256": full["ordered_spans_sha256"],
        "paid_order_sha256": paid["ordered_spans_sha256"],
    }


def _capture(corpus, panel, source_path, predictions_path):
    adapter = ADAPTERS[corpus]
    scope = adapter.SCOPES["test"]
    rows = adapter.load_split(Path(source_path), "test")
    path = Path(predictions_path)
    with _lock_parents([path], exclusive=False):
        raw = path.read_bytes()
    evidence = panel["native_evidence"]
    if digest(evidence["source"]) != digest(scope):
        raise ValueError("Rank source edition differs from the panel")
    # A duplicate field has reader-dependent meaning, even if one decoder accepted it.
    for line in raw.splitlines():
        json.loads(line, object_pairs_hook=unique_fields)
    backend = evidence["backend"]
    records, receipt = _inspect(
        rows, scope, raw, backend["executable_sha256"], backend["version"]
    )
    if digest(receipt) != digest(evidence):
        raise ValueError("Rank input bytes, source records or native receipt differ")
    for panel_key, receipt_key in (
        ("rows", "rows"),
        ("ordered_source_sha256", "ordered_source_sha256"),
        ("ordered_gold_sha256", "ordered_gold_sha256"),
        ("ordered_native_spans_sha256", "ordered_output_sha256"),
        ("ordered_confidence_sha256", "ordered_confidence_sha256"),
    ):
        if panel[panel_key] != receipt[receipt_key]:
            raise ValueError("Rank input differs from the measured panel")
    if type(panel["budget"]) is not int or panel["budget"] != BUDGET:
        raise ValueError("Rank verification requires the published review budget")
    originals, joins = {}, {}
    for ordinal, (row, record) in enumerate(zip(rows, records, strict=True)):
        spans, bits = _validated(row, record)
        stock, joined = location_proposals(row.text, ordinal, spans, bits)
        originals.update(stock)
        joins.update(joined)
    stock_order, joined_order, _ = ranked_locations(originals, joins)
    identities = [r.identity for r in rows]
    arms = {
        arm: _profile(order, identities)
        for arm, order in zip(ARMS, (stock_order, joined_order), strict=True)
    }
    for arm, result in arms.items():
        expected = _panel_ranks(panel, arm)
        if digest({key: result[key] for key in expected}) != digest(expected):
            raise ValueError(
                f"Native ranks disagree with reported {arm} pool or paid queue"
            )
    return {
        "reference_panel_sha256": digest(panel),
        "source_file_sha256": scope["sha256"],
        "reference_predictions_file_sha256": receipt[FILE],
        "rows": len(rows),
        "arms": arms,
    }


def build_anchors(panels, sources, predictions):
    """Reconstruct both original rankings from their pinned source and native files."""
    for inputs in (panels, sources, predictions):
        require_keys(inputs, PANELS, "English rank inputs")
    return {
        "schema": SCHEMA,
        "budget": BUDGET,
        "block_size": BLOCK_SIZE,
        "splits": {
            corpus: _capture(
                corpus, panels[corpus], sources[corpus], predictions[corpus]
            )
            for corpus in PANELS
        },
    }


def _validate_anchors(anchors):
    # Pins the original memberships AND block hashes, which the original report did not store.
    if digest(anchors) != PUBLISHED_ANCHORS_SHA256:
        raise ValueError("Rank anchors differ from the original published reference")
    if (
        anchors["schema"] != SCHEMA
        or anchors["budget"] != BUDGET
        or anchors["block_size"] != BLOCK_SIZE
        or anchors["splits"].keys() != PANELS.keys()
        or any(
            anchors["splits"][c]["reference_panel_sha256"] != PUBLISHED_PANELS[c]
            for c in PANELS
        )
    ):
        raise ValueError("Rank anchors do not bind the two frozen English panels")


def read_anchors(path):
    anchors = _read(path)
    _validate_anchors(anchors)
    return anchors


def _reference(corpus, reference_panel, anchors):
    _validate_anchors(anchors)
    if corpus not in PANELS or digest(reference_panel) != PUBLISHED_PANELS[corpus]:
        raise ValueError("Unexpected or substituted original English rank panel")
    return anchors["splits"][corpus]


def _proof(corpus, original, measured, anchor, observations):
    """Bind the compact aggregate claim to both panels and each changed reference block."""
    if (
        measured["rows"] != anchor["rows"]
        or measured["budget"] != BUDGET
        or measured["split"] != original["split"]
        or measured["cohort"] != original["cohort"]
        or not check_hash(measured["native_evidence"][FILE])
        or digest(measured["native_evidence"]["source"])
        != digest(original["native_evidence"]["source"])
    ):
        raise ValueError(
            "Measured rank panel uses a different corpus, budget or source"
        )
    for key in (
        "ordered_source_sha256",
        "ordered_gold_sha256",
        "ordered_native_spans_sha256",
    ):
        if measured[key] != original[key]:
            raise ValueError(
                "Native span identities or publisher source changed between ranks"
            )
    require_keys(observations, ARMS, "measured rank evidence")
    arms = {}
    for arm in ARMS:
        ref = anchor["arms"][arm]
        original_ranks = _panel_ranks(original, arm)
        actual = _panel_ranks(measured, arm)
        if (
            digest(original_ranks) != digest({key: ref[key] for key in original_ranks})
            or any(
                actual[k] != ref[k]
                for k in ("candidates", "paid_reviews", "paid_order_sha256")
            )
            or not check_hash(actual["full_order_sha256"])
        ):
            raise ValueError(f"Different {arm} ranked pool size or paid review order")
        membership, blocks = observations[arm]
        if membership != ref["membership_sha256"]:
            raise ValueError(f"Different complete {arm} candidate membership")
        indexed = {b["first"]: b for b in ref["blocks"]}
        if not isinstance(blocks, list):
            raise TypeError("Changed rank blocks must be a list")
        previous = ref["paid_reviews"]
        for block in blocks:
            require_keys(
                block,
                ("first", "last", "reference_order_sha256", "measured_order_sha256"),
                "changed rank block",
            )
            first, last = block["first"], block["last"]
            if (
                type(first) is not int
                or type(last) is not int
                or first <= previous
                or first not in indexed
            ):
                raise ValueError(
                    "Invalid rank block order or a block reaches paid reviews"
                )
            old = indexed[first]
            if (
                last != old["last"]
                or block["reference_order_sha256"] != old["order_sha256"]
                or not check_hash(block["measured_order_sha256"])
                or block["measured_order_sha256"] == old["order_sha256"]
            ):
                raise ValueError("Invalid original or measured rank block digest")
            previous = last
        same = ref["full_order_sha256"] == actual["full_order_sha256"]
        if same == bool(blocks):
            raise ValueError("Rank block differences disagree with the complete order")
        arms[arm] = {
            "candidates": ref["candidates"],
            "paid_reviews": ref["paid_reviews"],
            "reference_full_order_sha256": ref["full_order_sha256"],
            "measured_full_order_sha256": actual["full_order_sha256"],
            "reference_paid_order_sha256": ref["paid_order_sha256"],
            "measured_paid_order_sha256": actual["paid_order_sha256"],
            "reference_membership_sha256": ref["membership_sha256"],
            "measured_membership_sha256": membership,
            "full_order_identical": same,
            "changed_rank_blocks": blocks,
        }
    return {
        "schema": PROOF_SCHEMA,
        "corpus": corpus,
        "rows": anchor["rows"],
        "budget": BUDGET,
        "block_size": BLOCK_SIZE,
        "source_file_sha256": anchor["source_file_sha256"],
        "reference_panel_sha256": anchor["reference_panel_sha256"],
        "measured_panel_sha256": digest(measured),
        "reference_predictions_file_sha256": anchor[
            "reference_predictions_file_sha256"
        ],
        "measured_predictions_file_sha256": measured["native_evidence"][FILE],
        "reference_anchor_sha256": digest(anchor),
        "full_order_identical": all(a["full_order_identical"] for a in arms.values()),
        "arms": arms,
    }


def validate_proof(corpus, reference_panel, measured_panel, proof, anchors):
    """Validate a public aggregate claim against the frozen anchors and measured panel."""
    anchor = _reference(corpus, reference_panel, anchors)
    try:
        observations = {
            arm: (
                proof["arms"][arm]["measured_membership_sha256"],
                proof["arms"][arm]["changed_rank_blocks"],
            )
            for arm in ARMS
        }
        expected = _proof(corpus, reference_panel, measured_panel, anchor, observations)
        if digest(expected) != digest(proof):
            raise ValueError(
                "Rank witness differs from the published or measured evidence"
            )
    except (KeyError, TypeError, AttributeError):
        raise ValueError("Malformed English rank panel or witness") from None


def prove_ranks(
    corpus, reference_panel, measured_panel, source_path, predictions_path, anchors
):
    """Rebuild native and joined ranks, requiring unchanged membership and identical paid order."""
    anchor = _reference(corpus, reference_panel, anchors)
    actual = _capture(corpus, measured_panel, source_path, predictions_path)
    observations = {}
    for arm in ARMS:
        original, fresh = anchor["arms"][arm], actual["arms"][arm]
        if original["membership_sha256"] != fresh["membership_sha256"]:
            raise ValueError(f"Different complete {arm} candidate membership")
        if original["paid_order_sha256"] != fresh["paid_order_sha256"]:
            raise ValueError(f"Different {arm} paid review order")
        if (
            original["candidates"] != fresh["candidates"]
            or original["paid_reviews"] != fresh["paid_reviews"]
        ):
            raise ValueError(f"Different {arm} full or paid candidate count")
        changed_blocks = [
            {
                "first": old["first"],
                "last": old["last"],
                "reference_order_sha256": old["order_sha256"],
                "measured_order_sha256": new["order_sha256"],
            }
            for old, new in zip(original["blocks"], fresh["blocks"], strict=True)
            if old["order_sha256"] != new["order_sha256"]
        ]
        observations[arm] = (fresh["membership_sha256"], changed_blocks)
    return _proof(corpus, reference_panel, measured_panel, anchor, observations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser(
        "generate", help="Reconstruct the original public rank anchors"
    )
    generate.add_argument(
        "--study", type=Path, default=EVAL / "place-boundary-review.json"
    )
    generate.add_argument("--output", type=Path, required=True)
    for corpus in PANELS:
        for kind in ("source", "predictions"):
            generate.add_argument(f"--{corpus}-{kind}", type=Path, required=True)
    args = parser.parse_args(argv)
    study = _read(args.study)
    panels = {c: study[role] for c, role in PANELS.items()}
    if any(digest(panels[c]) != PUBLISHED_PANELS[c] for c in PANELS):
        raise ValueError(
            "Rank anchor generation requires the original published panels"
        )
    anchors = build_anchors(
        panels,
        {c: getattr(args, f"{c}_source") for c in PANELS},
        {c: getattr(args, f"{c}_predictions") for c in PANELS},
    )
    _validate_anchors(anchors)
    write(args.output, anchors)


if __name__ == "__main__":
    main()
