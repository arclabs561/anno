"""Explain what NuNER emitted for each marked, training-unfamiliar place after the quota lock."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import repeat
from pathlib import Path

import nordic_place_review as study
import nordic_place_sources as source
import nordic_place_streams as streams
from confidence_replay import _stable
from english_ner_source_replay import EVAL, canonical
from nordic_place_confidence import decision_digest
from place_review_mix import evaluate_split, fit_training

SCHEMA = "anno.nordic-place-misses/v1"
SPLIT_SCHEMA = "anno.nordic-place-misses-split/v1"
SPLITS = (("nb-NO", "validation"), ("da-DK", "test"), ("sv-SE", "test"))
LOCK = EVAL / "nordic-place-review-lock.json"
REASONS = {
    "exact_loc": "At least one emitted LOC has both marked boundaries.",
    "exact_per_or_org": "A PER or ORG has both boundaries.",
    "partial_loc": "A LOC shares characters with the slot and differs at either boundary.",
    "partial_per_or_org": "A PER or ORG shares characters with the slot and differs at either boundary.",
    "no_overlap": "No emitted native entity shares a character with the slot.",
}
NATIVE_COUNTS = (
    "native_scores",
    "neural",
    "neural_duplicate_locations",
    "neural_exact",
    "neural_exact_seen",
    "neural_exact_unseen",
)


def _outcome(start, end, locations, other):
    if (start, end) in locations:
        return "exact_loc"
    if (start, end) in other:
        return "exact_per_or_org"
    for spans, reason in ((locations, "partial_loc"), (other, "partial_per_or_org")):
        if any(left < end and start < right for left, right in spans):
            return reason
    return "no_overlap"


def row_outcomes(row, seen, spans):
    """Count each unfamiliar marked place once, using original half-open character spans."""
    locations, other = set(), set()
    for start, end, kind in spans:
        if kind == "LOC":
            locations.add((start, end))
        elif kind in ("PER", "ORG"):
            other.add((start, end))
        else:
            raise ValueError(
                "Unexpected native entity type outside the three pinned NuNER prompts"
            )
    return Counter(
        _outcome(start, end, locations, other)
        for start, end, kind in row.spans
        if kind == "place_name" and row.text[start:end].lower() not in seen
    )


def _rates(counts, selected):
    total = sum(counts.values())
    exact = counts["exact_loc"]
    return {
        "selected_of_marked": round(selected / total, 6) if total else None,
        "emitted_outside_queue_of_marked": round((exact - selected) / total, 6)
        if total
        else None,
        "emitted_at_any_rank_of_marked": round(exact / total, 6) if total else None,
    }


def diagnose(rows, records, fitted, panel):
    """Bind the same records used for classification to the official queue and fingerprints."""
    locale, split = panel["locale"], panel["split"]
    scope = source.source_metadata(locale, split)
    if (
        (locale, split) not in SPLITS
        or panel["source"] != scope
        or panel["cohort"] != fitted.cohort
        or fitted.cohort != f"MASSIVE {locale}"
        or panel["training"]["ordered_familiar_spellings_sha256"]
        != study.digest(sorted(fitted.seen))
    ):
        raise ValueError("Different publisher split or training familiarity inventory")
    rows = tuple(rows)
    counts = Counter(dict.fromkeys(REASONS, 0))
    ids, fields, payload = sha256(), sha256(), sha256()

    def inspected_records():
        for row, record in zip(rows, records, strict=True):
            if row.split != split:
                raise ValueError("Unexpected publisher partition during diagnosis")
            spans, _ = streams._validated(row, record)
            counts.update(row_outcomes(row, fitted.seen, spans))
            ids.update(canonical(row.identity) + b"\n")
            fields.update(
                canonical([row.identity, row.text, streams._annotation(row)]) + b"\n"
            )
            without_scores = [
                {key: value for key, value in e.items() if key != "confidence"}
                for e in record["entities"]
            ]
            payload.update(_stable({**record, "entities": without_scores}) + b"\n")
            yield record

    # The dictionary can emit only familiar spellings. For either locked rule,
    # the paid unfamiliar proposals are precisely a prefix of the native
    # unfamiliar list. Rebuild that prefix at its observed, backfilled workload.
    paid = panel["selected"]["reviews_unseen"]
    raw = evaluate_split(
        rows,
        inspected_records(),
        repeat((), len(rows)),
        fitted,
        budget=paid,
        quotas=(paid,),
    )
    if (raw["rows"], ids.hexdigest(), fields.hexdigest()) != (
        scope["rows"],
        scope["ordered_publisher_ids_sha256"],
        scope["ordered_fields_sha256"],
    ):
        raise ValueError(
            "Source rows, publisher identities or locale-specific fields differ"
        )
    for name in (
        "rows",
        "reference",
        "ordered_source_sha256",
        "ordered_gold_sha256",
        "ordered_neural_sha256",
        "ordered_confidence_sha256",
    ):
        if raw[name] != panel[name]:
            raise ValueError(
                f"Different {name} from the official {locale} {split} measurement"
            )
    if payload.hexdigest() != panel["producer"]["ordered_nonconfidence_payload_sha256"]:
        raise ValueError("Native nonconfidence payload differs from the official panel")
    if not all(
        raw["candidates"][key] == panel["candidates"][key] for key in NATIVE_COUNTS
    ):
        raise ValueError(
            "Native candidate or exact-reference counts differ from the official panel"
        )
    for name in ("neural", "unseen"):
        if raw["candidate_rank_hashes"][name] != panel["candidate_rank_hashes"][name]:
            raise ValueError(f"Complete {name} ranks differ from the official panel")
    total = raw["reference"]["marked_places_unseen"]
    prefix = raw["quotas"][str(paid)]
    selected = panel["selected"]["correct_unseen"]
    if (
        sum(counts.values()) != total
        or counts["exact_loc"] != panel["candidates"]["neural_exact_unseen"]
        or counts["exact_loc"] != panel["candidates"]["union_exact_unseen"]
        or prefix["reviews_unseen"] != paid
        or prefix["correct_unseen"] != selected
    ):
        raise ValueError(
            "Unfamiliar classifications or selected exact locations differ from the locked queue"
        )
    return {
        "schema": SPLIT_SCHEMA,
        "locale": locale,
        "split": split,
        "role": panel["role"],
        "source": scope,
        "selection_sha256": panel["selection_sha256"],
        "panel_decision_sha256": decision_digest(panel),
        "marked_unfamiliar_places": total,
        "outcomes": dict(counts),
        "locked_queue": {
            "unfamiliar_reviews": paid,
            "exact_loc_selected": selected,
            "exact_loc_outside_queue": counts["exact_loc"] - selected,
        },
        "recall": _rates(counts, selected),
    }


def score(cache, directory, panel, locale, split, lock):
    if (locale, split) not in SPLITS:
        raise ValueError(
            "This diagnostic covers Norwegian validation and the Danish and Swedish tests"
        )
    study.verify_panel(panel, locale, split, lock)
    if (
        locale == "nb-NO"
        and decision_digest(panel) != lock["validation"]["decision_evidence_sha256"]
    ):
        raise ValueError(
            "The selection panel differs from the frozen Norwegian validation evidence"
        )
    train = source.load_split(cache, locale, "train")
    fitted = fit_training(train)
    if study.training_receipt(locale, train, fitted) != panel["training"]:
        raise ValueError(
            "Locale training provenance or inventory differs from the official panel"
        )
    rows = source.load_split(cache, locale, split)
    path = directory / f"nuner-{locale}-{split}.jsonl"
    return diagnose(rows, streams.read_records(rows, path), fitted, panel)


def assemble(directory, lock):
    panels = {}
    for locale, split in SPLITS:
        key = f"{locale}-{split}"
        item = study.read(directory / f"{key}.json")
        study.require_keys(
            item,
            {
                "schema",
                "locale",
                "split",
                "role",
                "source",
                "selection_sha256",
                "panel_decision_sha256",
                "marked_unfamiliar_places",
                "outcomes",
                "locked_queue",
                "recall",
            },
            key,
        )
        if (
            (
                item["schema"],
                item["locale"],
                item["split"],
                item["role"],
                item["source"],
                item["selection_sha256"],
            )
            != (
                SPLIT_SCHEMA,
                locale,
                split,
                study.role(locale, split),
                source.source_metadata(locale, split),
                lock["selection_sha256"],
            )
            or not study.check_hash(item["panel_decision_sha256"])
            or (
                locale == "nb-NO"
                and item["panel_decision_sha256"]
                != lock["validation"]["decision_evidence_sha256"]
            )
        ):
            raise ValueError(
                f"Unexpected locale, source, selection lock or panel evidence for {key}"
            )
        counts, queue = item["outcomes"], item["locked_queue"]
        study.require_keys(counts, REASONS, f"{key} outcomes")
        study.require_keys(
            queue,
            {"unfamiliar_reviews", "exact_loc_selected", "exact_loc_outside_queue"},
            f"{key} locked queue",
        )
        study.integer_counts(counts, counts)
        study.integer_counts(queue, queue)
        study.integer_counts(item, ("marked_unfamiliar_places",))
        selected = queue["exact_loc_selected"]
        if (
            sum(counts.values()) != item["marked_unfamiliar_places"]
            or selected + queue["exact_loc_outside_queue"] != counts["exact_loc"]
            or not selected <= queue["unfamiliar_reviews"] <= lock["budget"]
            or study.digest(item["recall"]) != study.digest(_rates(counts, selected))
        ):
            raise ValueError(f"Unreconciled diagnostic counts or recall for {key}")
        panels[key] = item
    return {
        "schema": SCHEMA,
        "phase": "Exploratory, after freezing the review quota.",
        "reference": "One publisher-marked place_name slot whose lowercase surface occurs in no marked training place from the same locale.",
        "native_scope": "Stock NuNER emissions at the pinned 0.5 threshold on the original text. Overlap requires a shared Unicode character. Each slot takes the first applicable outcome.",
        "priority": [
            {"outcome": name, "definition": definition}
            for name, definition in REASONS.items()
        ],
        "selection_sha256": lock["selection_sha256"],
        "locked_unfamiliar_quota": lock["selected_quota"],
        "panels": panels,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Run from the repository root using a private source cache, native streams and the scored study panels.

for shard in nb-NO-validation da-DK-test sv-SE-test; do
  python3 scripts/qa/nordic_place_misses.py score \\
    --locale "${shard%-*}" --split "${shard##*-}" --cache "$CACHE" --streams "$STREAMS" \\
    --panel "$PANELS/$shard.json" --output "$MISSES/$shard.json"
done
python3 scripts/qa/nordic_place_misses.py assemble --panels "$MISSES" \\
  --output "$MISSES/report.json" --expected docs/eval/nordic-place-misses.json""",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser(
        "score", help="Audit one source split against its completed study panel"
    )
    one.add_argument("--locale", choices=source.LOCALES, required=True)
    one.add_argument("--split", choices=("validation", "test"), required=True)
    one.add_argument(
        "--cache",
        required=True,
        type=Path,
        help="Private source cache containing massive/",
    )
    one.add_argument(
        "--streams",
        required=True,
        type=Path,
        help="Private complete nuner-LOCALE-SPLIT.jsonl files",
    )
    one.add_argument(
        "--panel",
        required=True,
        type=Path,
        help="Already scored aggregate study panel JSON",
    )
    all_splits = commands.add_parser(
        "assemble", help="Combine the three diagnostic panels"
    )
    all_splits.add_argument("--panels", required=True, type=Path)
    all_splits.add_argument(
        "--expected", type=Path, help="Require exact agreement with a prior diagnostic"
    )
    for command in (one, all_splits):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    inputs = [LOCK]
    if args.command == "score":
        inputs.extend(
            (args.panel, args.streams / f"nuner-{args.locale}-{args.split}.jsonl")
        )
        inputs.extend((args.cache / "massive").glob("*"))
        inputs.extend(args.streams.glob("nuner-*.jsonl"))
        inputs.extend(args.streams.glob("nuner-*.receipt.json"))
    else:
        inputs.extend(
            args.panels / f"{locale}-{split}.json" for locale, split in SPLITS
        )
        if args.expected is not None:
            inputs.append(args.expected)
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error(
            "Choose an output distinct from the pinned inputs and previous receipts"
        )
    lock = study.read(LOCK)
    study.check_lock(lock)
    if args.command == "score":
        result = score(
            args.cache,
            args.streams,
            study.read(args.panel),
            args.locale,
            args.split,
            lock,
        )
    else:
        result = assemble(args.panels, lock)
        if args.expected and study.digest(result) != study.digest(
            study.read(args.expected)
        ):
            raise ValueError(
                "Diagnostic source panels, counts or evidence differ from the expected reference"
            )
    study.write(args.output, result)


if __name__ == "__main__":
    main()
