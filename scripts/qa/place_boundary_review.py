"""Measure whether joining native place suggestions improves a fixed-cost review queue."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import nordic_place_sources
from english_ner_source_replay import EVAL
from lowercase_place_metrics import _reference
from nordic_place_confidence import PROOF_SCHEMA, read_reference, verify_stream
from nordic_place_review import write
from nordic_place_streams import _backend, _validated, read_records
from norwegian_place_review_budget import _update
from place_boundary_streams import SCHEMA as STREAM_SCHEMA
from place_review_mix import BUDGET, Span, _ordered_spans_sha256

CONNECTIVES = {"i", "in"}
FREEZE = "5240fe1162955072273031c29215b803b0697b6c"
# These are the two independent editions and partitions in the committed pre-test protocol.
EXTERNAL = {
    "confirmation": (
        "MitRestaurant",
        1521,
        "09809dd126a3781c4205d06e721752054e51a10b1c98f3495ef17cd723f25ce2",
        "f51794247426c975e7701011d4dba668ac6b881358f162e2c2c10709f2d17b9b",
    ),
    "secondary": (
        "ATISFlightBooking",
        893,
        "744bc272bce1c6a828df7b5580b47a4aee2ad2019e5d2376c348bea1c15f0d6e",
        "c4b1fe74c23b226814ca0cb905eb68190226f3954799277a873a7d29347b7d0e",
    ),
}
PANELS = (
    (
        "confirmation",
        "MIT Restaurant",
        "test",
        "MIT Restaurant · English",
        "Primary held-out queries",
    ),
    (
        "secondary",
        "ATISFlightBooking",
        "test",
        "ATIS · English",
        "Secondary held-out queries",
    ),
    (
        "discovery",
        "MASSIVE nb-NO",
        "validation",
        "MASSIVE · Norwegian Bokmål",
        "Rule discovery",
    ),
)


class ProposalRank(NamedTuple):
    negative_confidence: int
    joined: bool
    source_row: int
    position: int  # Native output position or joined span start.
    end: int  # Final tie-break for joined spans.


def location_proposals(text, row_number, predictions, scores):
    """Rank each source interval by its best original or one-step joined proposal."""
    locations = {}
    for position, ((left, right, label), bits) in enumerate(
        zip(predictions, scores, strict=True)
    ):
        if label not in ("PER", "ORG", "LOC"):
            raise ValueError("Unexpected label outside the three stock NuNER prompts")
        if label == "LOC":
            span = Span(row_number, left, right)
            rank = ProposalRank(-bits, False, row_number, position, 0)
            locations[span] = min(rank, locations.get(span, rank))

    joins = {}
    for left, right in combinations(sorted(locations), 2):
        if left.end >= right.start:
            continue
        gap = text[left.end : right.start]
        if not (
            gap[0].isspace()
            and gap[-1].isspace()
            and gap.strip().casefold() in CONNECTIVES
        ):
            continue
        span = Span(row_number, left.start, right.end)
        # Negative binary32 scores sort the weaker component after the stronger one.
        negative_score = max(
            locations[left].negative_confidence, locations[right].negative_confidence
        )
        rank = ProposalRank(negative_score, True, row_number, span.start, span.end)
        joins[span] = min(rank, joins.get(span, rank))
    return locations, joins


def ranked_locations(originals, joins):
    """Order both distinct-span pools using the frozen score and tie breaks."""
    augmented = dict(originals)
    for span, rank in joins.items():
        augmented[span] = min(rank, augmented.get(span, rank))
    return (
        sorted(originals, key=originals.__getitem__),
        sorted(augmented, key=augmented.__getitem__),
        augmented,
    )


def gold_connective_position(text):
    """A join of two nonblank component names needs a whole connective inside the target."""
    words = text.casefold().split()
    if any(word in CONNECTIVES for word in words[1:-1]):
        return "internal"
    if any(word in CONNECTIVES for word in words):
        return "edge_only"
    return "absent"


def training_surfaces(rows):
    rows = tuple(rows)
    if (
        not rows
        or len({r.identity for r in rows}) != len(rows)
        or any(row.split != "train" or row.cohort != rows[0].cohort for row in rows)
    ):
        raise ValueError("Familiarity requires a nonempty training split of one corpus")
    return frozenset(
        row.text[start:end].lower()
        for row in rows
        for (start, end), kind in _reference(row).items()
        if kind == "place_name"
    )


def query_overlap(train, test):
    """Describe whole-query text reuse without removing any publisher row."""

    def keys(rows):
        return Counter(" ".join(row.text.lower().split()) for row in rows)

    training, heldout = keys(train), keys(test)
    shared = training.keys() & heldout.keys()
    return {
        "normalization": "Lowercase source text and collapse whitespace to one ASCII space.",
        "training_rows": training.total(),
        "training_unique_queries": len(training),
        "test_unique_queries": len(heldout),
        "test_repeat_rows_beyond_first": heldout.total() - len(heldout),
        "distinct_test_queries_seen_in_training": len(shared),
        "test_rows_seen_in_training": sum(heldout[key] for key in shared),
    }


def measure(
    rows, native_records, *, person_annotations, budget=BUDGET, training_spellings=None
):
    """Score independently ranked queues against gold and return aggregate evidence."""
    if type(budget) is not int or budget < 0 or type(person_annotations) is not bool:
        raise ValueError(
            "Supply a nonnegative review budget and a known annotation scope"
        )
    rows = tuple(rows)
    ids = [row.identity for row in rows]
    if (
        not rows
        or len(set(ids)) != len(ids)
        or any(not isinstance(identity, str) or not identity for identity in ids)
        or len({(row.cohort, row.split) for row in rows}) != 1
    ):
        raise ValueError("Expected unique publisher rows of one corpus and split")
    originals, joins, places, unfamiliar, people = {}, {}, set(), set(), []
    internal_connective, edge_only = set(), 0
    source_hash, gold_hash, native_hash, confidence_hash = (sha256() for _ in range(4))
    for ordinal, (row, record) in enumerate(zip(rows, native_records, strict=True)):
        predictions, scores = _validated(row, record)
        loc, added = location_proposals(row.text, ordinal, predictions, scores)
        originals.update(loc)
        joins.update(added)
        people.append([])
        for (a, b), label in _reference(row).items():
            span = Span(ordinal, a, b)
            if label == "place_name":
                places.add(span)
                surface = row.text[a:b]
                position = gold_connective_position(surface)
                if position == "internal":
                    internal_connective.add(span)
                elif position == "edge_only":
                    edge_only += 1
                if (
                    training_spellings is not None
                    and surface.lower() not in training_spellings
                ):
                    unfamiliar.add(span)
            elif label == "person":
                if not person_annotations:
                    raise ValueError(
                        "Found a marked person in a corpus declared to lack person labels"
                    )
                people[-1].append(span)
        _update(source_hash, row.identity, record["source_sha256"])
        _update(gold_hash, row.identity, row.spans)
        _update(native_hash, row.identity, predictions)
        _update(confidence_hash, row.identity, scores)

    new_spans = joins.keys() - originals.keys()
    base_order, new_order, augmented = ranked_locations(originals, joins)

    def arm(order):
        hits = places.intersection(order)
        return {
            "suggestions": len(order),
            "correct": len(hits),
            "unmatched": len(order) - len(hits),
            "correct_unfamiliar": len(hits & unfamiliar)
            if training_spellings is not None
            else None,
            "touching_marked_person": sum(
                any(s.start < p.end and p.start < s.end for p in people[s.row])
                for s in order
            )
            if person_annotations
            else None,
            "ordered_spans_sha256": _ordered_spans_sha256(order, ids),
        }

    def comparison(base, candidate):
        old, new = set(base), set(candidate)
        entered, left = new - old, old - new
        return {
            "baseline": arm(base),
            "candidate": arm(candidate),
            "entered": len(entered),
            "left": len(left),
            "gained": len(places & entered),
            "lost": len(places & left),
            "retained": len(places & old & new),
            "gained_unfamiliar": len(unfamiliar & entered)
            if training_spellings is not None
            else None,
            "lost_unfamiliar": len(unfamiliar & left)
            if training_spellings is not None
            else None,
        }

    original_paid = set(base_order[:budget])
    paid_joins = {span for span in new_order[:budget] if augmented[span].joined}
    return {
        "schema": "anno.place-boundary-panel/v1",
        "cohort": rows[0].cohort,
        "split": rows[0].split,
        "rows": len(rows),
        "budget": budget,
        "marked_places": len(places),
        "marked_unfamiliar_places": len(unfamiliar)
        if training_spellings is not None
        else None,
        "distinct_unfamiliar_place_spellings": len(
            {rows[s.row].text[s.start : s.end].lower() for s in unfamiliar}
        )
        if training_spellings is not None
        else None,
        "marked_people": sum(map(len, people)) if person_annotations else None,
        "ordered_source_sha256": source_hash.hexdigest(),
        "ordered_gold_sha256": gold_hash.hexdigest(),
        "ordered_native_spans_sha256": native_hash.hexdigest(),
        "ordered_confidence_sha256": confidence_hash.hexdigest(),
        "marked_places_with_internal_connective": len(internal_connective),
        "marked_places_with_edge_only_connective": edge_only,
        "internal_connective_places_already_exact_in_stock_pool": len(
            internal_connective.intersection(originals)
        ),
        "joined_distinct": len(joins),
        "joined_new_spans": len(new_spans),
        "joined_new_spans_paid": len(new_spans.intersection(new_order[:budget])),
        "joined_ranked_paid": len(paid_joins),
        "joined_ranked_entering_paid_queue": len(paid_joins - original_paid),
        "pool": comparison(base_order, new_order),
        "paid": comparison(base_order[:budget], new_order[:budget]),
    }


def norwegian(cache, streams):
    locale, split = "nb-NO", "validation"
    shard = f"{locale}-{split}"
    native_path = streams / f"nuner-{shard}.jsonl"
    ref = read_reference(EVAL / "nordic-place-confidence.json")["splits"][shard]
    proof = verify_stream(native_path, ref, shard, strict_bitwise=True)
    rows = nordic_place_sources.load_split(cache, locale, split)
    train = nordic_place_sources.load_split(cache, locale, "train")
    report = measure(
        rows,
        read_records(rows, native_path),
        person_annotations=True,
        training_spellings=training_surfaces(train),
    )
    previous = json.loads((EVAL / "nordic-place-review.json").read_bytes())["panels"][
        shard
    ]
    for key in (
        "ordered_source_sha256",
        "ordered_gold_sha256",
        "ordered_confidence_sha256",
        "rows",
    ):
        if report[key] != previous[key]:
            raise ValueError(
                f"Norwegian discovery does not reproduce the published {key}"
            )
    if (
        report["pool"]["baseline"]["ordered_spans_sha256"]
        != previous["candidate_rank_hashes"]["neural"]
        or report["paid"]["baseline"]["ordered_spans_sha256"]
        != previous["baseline"]["ordered_selection_sha256"]
        or report["paid"]["baseline"]["correct_unfamiliar"]
        != previous["baseline"]["correct_unseen"]
    ):
        raise ValueError(
            "Norwegian discovery differs from the published stock review queue"
        )
    report["source"] = previous["source"]
    report["training_source"] = nordic_place_sources.source_metadata(locale, "train")
    report["native_evidence"] = {
        "backend": previous["producer"],
        "confidence_proof": proof,
    }
    return report


def external(adapter, source, predictions, receipt_path, training_source):
    rows, records, receipt = adapter.verified_predictions(
        source, predictions, receipt_path, split="test"
    )
    train = adapter.load_split(training_source, "train")
    if train[0].cohort != rows[0].cohort:
        raise ValueError(
            "Training spellings and confirmation rows come from different corpora"
        )
    report = measure(
        rows,
        records,
        person_annotations=False,
        training_spellings=training_surfaces(train),
    )
    for key in (
        "ordered_source_sha256",
        "ordered_gold_sha256",
        "ordered_confidence_sha256",
        "rows",
    ):
        if report[key] != receipt[key]:
            raise ValueError(f"Scored inputs differ from the native receipt at {key}")
    if report["ordered_native_spans_sha256"] != receipt["ordered_output_sha256"]:
        raise ValueError("Scored native entities differ from the native receipt")
    report["native_evidence"] = receipt
    report["query_overlap_with_training"] = query_overlap(train, rows)
    report["training_source_sha256"] = sha256(training_source.read_bytes()).hexdigest()
    return report


def decision(report):
    complete = all(
        report[key]["paid"][arm]["suggestions"] == BUDGET
        for key in ("confirmation", "secondary")
        for arm in ("baseline", "candidate")
    )
    primary, secondary = (report[key]["paid"] for key in ("confirmation", "secondary"))
    advance = (
        complete
        and primary["gained"] > primary["lost"]
        and secondary["gained"] >= secondary["lost"]
    )
    return {
        "all_confirmation_queues_reached_budget": complete,
        "primary_net_exact": primary["gained"] - primary["lost"],
        "secondary_net_exact": secondary["gained"] - secondary["lost"],
        "advance_to_broader_testing": advance,
    }


def check_counts(record, *names):
    if any(type(record[name]) is not int or record[name] < 0 for name in names):
        raise ValueError("Expected nonnegative integer study counts")


def _validate_provenance(p, key, split):
    evidence = p["native_evidence"]
    backend = evidence["backend"]
    expected = _backend(backend["executable_sha256"], backend["version"])
    # Each external edition supplies its own verified token-to-text reconstruction.
    if any(
        backend.get(field) != value
        for field, value in expected.items()
        if field != "input"
    ):
        raise ValueError(f"Unexpected native producer for {key}")
    if key in EXTERNAL:
        dataset, count, test_digest, train_digest = EXTERNAL[key]
        src = evidence["source"]
        if (
            src["dataset"],
            src["rows"],
            src["sha256"],
            src["split"],
            p["rows"],
            evidence["rows"],
            p["training_source_sha256"],
        ) != (dataset, count, test_digest, split, count, count, train_digest):
            raise ValueError(
                f"Different edition or incomplete English confirmation for {key}"
            )
        if evidence["schema"] != STREAM_SCHEMA:
            raise ValueError(f"Unknown native stream schema for {key}")
        overlap = p["query_overlap_with_training"]
        if (
            overlap["test_unique_queries"] + overlap["test_repeat_rows_beyond_first"]
            != count
            or not 0
            <= overlap["distinct_test_queries_seen_in_training"]
            <= overlap["test_unique_queries"]
            or not overlap["distinct_test_queries_seen_in_training"]
            <= overlap["test_rows_seen_in_training"]
            <= count
        ):
            raise ValueError(
                f"Whole-query overlap disagrees with publisher test rows for {key}"
            )
        native = evidence
        if p["marked_people"] is not None or any(
            p[scope][name]["touching_marked_person"] is not None
            for scope in ("pool", "paid")
            for name in ("baseline", "candidate")
        ):
            raise ValueError(f"Person assessment is unavailable for {key}")
        if p["ordered_gold_sha256"] != native["ordered_gold_sha256"]:
            raise ValueError(
                f"Gold differs from the measured publisher slots for {key}"
            )
    else:
        if (
            p["source"] != nordic_place_sources.source_metadata("nb-NO", "validation")
            or p["training_source"]
            != nordic_place_sources.source_metadata("nb-NO", "train")
            or p["rows"] != p["source"]["rows"]
        ):
            raise ValueError("Different Norwegian development source")
        native = evidence["confidence_proof"]
        if (
            native["schema"],
            native["status"],
            native["rows"],
            native["split"],
        ) != (PROOF_SCHEMA, "exact", p["rows"], "nb-NO-validation") or native[
            "reference_confidence_sha256"
        ] != native["measured_confidence_sha256"]:
            raise ValueError("Expected an exact numeric replay of Norwegian validation")
    confidence = (
        native["ordered_confidence_sha256"]
        if key in EXTERNAL
        else native["measured_confidence_sha256"]
    )
    if (
        p["ordered_source_sha256"],
        p["ordered_native_spans_sha256"],
        p["ordered_confidence_sha256"],
    ) != (
        native["ordered_source_sha256"],
        native["ordered_output_sha256"],
        confidence,
    ):
        raise ValueError(f"Scored native stream differs from its receipt for {key}")


def _validate_section(section, panel):
    baseline, candidate = section["baseline"], section["candidate"]
    check_counts(
        section, *(field for field in section if field not in ("baseline", "candidate"))
    )
    if (
        candidate["suggestions"] - baseline["suggestions"]
        != section["entered"] - section["left"]
        or candidate["correct_unfamiliar"] - baseline["correct_unfamiliar"]
        != section["gained_unfamiliar"] - section["lost_unfamiliar"]
        or not section["gained_unfamiliar"] <= section["gained"] <= section["entered"]
        or not section["lost_unfamiliar"] <= section["lost"] <= section["left"]
    ):
        raise ValueError("New and displaced review counts disagree with the two queues")
    for arm, delta in ((baseline, "lost"), (candidate, "gained")):
        check_counts(arm, "correct", "correct_unfamiliar", "unmatched", "suggestions")
        if (
            arm["correct"] != section["retained"] + section[delta]
            or arm["correct"] + arm["unmatched"] != arm["suggestions"]
            or arm["correct"] > panel["marked_places"]
            or arm["correct_unfamiliar"]
            > min(arm["correct"], panel["marked_unfamiliar_places"])
        ):
            raise ValueError(
                "Paired exact hits disagree with the queue totals or the gold"
            )


def _validate_counts(p, key):
    check_counts(
        p,
        "marked_places",
        "marked_unfamiliar_places",
        "distinct_unfamiliar_place_spellings",
        "joined_distinct",
        "joined_new_spans",
        "joined_new_spans_paid",
        "joined_ranked_paid",
        "joined_ranked_entering_paid_queue",
    )
    internal = p["marked_places_with_internal_connective"]
    already_exact = p["internal_connective_places_already_exact_in_stock_pool"]
    check_counts(
        p,
        "marked_places_with_internal_connective",
        "marked_places_with_edge_only_connective",
        "internal_connective_places_already_exact_in_stock_pool",
    )
    if (
        internal + p["marked_places_with_edge_only_connective"] > p["marked_places"]
        or already_exact > internal
        or p["distinct_unfamiliar_place_spellings"] > p["marked_unfamiliar_places"]
        or p["marked_unfamiliar_places"] > p["marked_places"]
    ):
        raise ValueError(
            f"Gold connective shape counts exceed the source positions for {key}"
        )
    pool, paid = p["pool"], p["paid"]
    if (
        pool["left"]
        or pool["lost"]
        or pool["gained"] > internal - already_exact
        or pool["entered"] != p["joined_new_spans"]
        or p["joined_new_spans"] > p["joined_distinct"]
        or p["joined_new_spans_paid"] > p["joined_ranked_entering_paid_queue"]
        or p["joined_ranked_entering_paid_queue"] > p["joined_ranked_paid"]
        or p["joined_ranked_entering_paid_queue"] != paid["entered"]
    ):
        raise ValueError(f"Joined identities or paid replacements disagree for {key}")
    for name in ("baseline", "candidate"):
        if paid[name]["suggestions"] != min(BUDGET, pool[name]["suggestions"]):
            raise ValueError(f"Paid work disagrees with candidate supply for {key}")
    _validate_section(pool, p)
    _validate_section(paid, p)


def validate(report):
    """Check the public counts against both pinned editions, producer and fixed decision."""
    if (
        report["schema"] != "anno.place-boundary-review/v1"
        or report["method_commit"] != FREEZE
        or report["decision"] != decision(report)
    ):
        raise ValueError("Expected the frozen two-corpus place-review decision")
    for key, cohort, split, _, _ in PANELS:
        p = report[key]
        if p["schema"] != "anno.place-boundary-panel/v1" or (
            p["cohort"],
            p["split"],
            p["budget"],
        ) != (cohort, split, BUDGET):
            raise ValueError(f"Wrong publisher cohort, split or budget for {key}")
        _validate_provenance(p, key, split)
        _validate_counts(p, key)


def figure(report):
    """Convert both held-out queues and the discovery queue to a native paired chart."""
    validate(report)
    rows = []
    for key, _, _, label, role in PANELS:
        panel = report[key]
        paid = panel["paid"]
        exact = panel["pool"]["gained"]
        added = panel["joined_new_spans"]
        admitted = panel["joined_new_spans_paid"]
        reviews = paid["candidate"]["suggestions"]
        inside = panel["marked_places_with_internal_connective"]
        marked = panel["marked_places"]
        rows.append(
            {
                "label": label,
                "role": (
                    f"{role} · {exact:,} of {added:,} new spans exact · {admitted:,} in {reviews:,} reviews"
                    f" · {inside:,}/{marked:,} marked slots contain the connective"
                ),
                "observations": panel["rows"],
                "gained": paid["gained"],
                "lost": paid["lost"],
                **{
                    name: {
                        field: paid[name][field] for field in ("correct", "unmatched")
                    }
                    for name in ("baseline", "candidate")
                },
            }
        )
    title = "Which exact location matches do joined spans add?"
    if all(report[key]["pool"]["gained"] == 0 for key in ("confirmation", "secondary")):
        title = "Joining place names adds no exact matches on either test"
    return {
        "schema": "anno.paired/v1",
        "title": title,
        "unit": "requests",
        "baseline": "Stock NuNER locations",
        "candidate": "Stock locations plus spans joined by i or in",
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    nb = subs.add_parser(
        "norwegian", help="Replay development on Norwegian MASSIVE validation"
    )
    nb.add_argument("--cache", type=Path, required=True)
    nb.add_argument("--streams", type=Path, required=True)
    mit = subs.add_parser("restaurant", help="Score held-out MIT Restaurant queries")
    atis = subs.add_parser("atis", help="Score the JointSLU ATIS test utterances")
    for command in (mit, atis):
        for option in ("source", "training-source", "predictions", "receipt"):
            command.add_argument(f"--{option}", type=Path, required=True)
    assemble = subs.add_parser(
        "assemble", help="Assemble the published counts and paired chart"
    )
    assemble.add_argument("--norwegian", type=Path, required=True)
    assemble.add_argument("--restaurant", type=Path, required=True)
    assemble.add_argument("--atis", type=Path, required=True)
    chart = subs.add_parser(
        "figure", help="Generate the native paired chart from aggregate counts"
    )
    chart.add_argument("--input", type=Path, required=True)
    for command in (nb, mit, atis, assemble, chart):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [v for k, v in vars(args).items() if isinstance(v, Path) and k != "output"]
    if args.command == "norwegian":
        inputs.extend(
            (
                args.cache / "massive" / nordic_place_sources.MEMBERS["nb-NO"]["path"],
                args.streams / "nuner-nb-NO-validation.jsonl",
                EVAL / "nordic-place-confidence.json",
                EVAL / "nordic-place-review.json",
            )
        )
    if args.output.resolve() in {v.resolve() for v in inputs}:
        parser.error("Keep the output separate from the source and verification inputs")
    if args.command == "norwegian":
        report = norwegian(args.cache, args.streams)
    elif args.command in ("restaurant", "atis"):
        if args.command == "restaurant":
            import mit_restaurant_places as adapter
        else:
            import atis_boundary_source as adapter
        report = external(
            adapter, args.source, args.predictions, args.receipt, args.training_source
        )
    elif args.command == "assemble":
        report = {
            "schema": "anno.place-boundary-review/v1",
            "method_commit": FREEZE,
            "discovery": json.loads(args.norwegian.read_bytes()),
            "confirmation": json.loads(args.restaurant.read_bytes()),
            "secondary": json.loads(args.atis.read_bytes()),
        }
        report["decision"] = decision(report)
        figure(report)
    else:
        report = figure(json.loads(args.input.read_bytes()))
    write(args.output, report)


if __name__ == "__main__":
    main()
