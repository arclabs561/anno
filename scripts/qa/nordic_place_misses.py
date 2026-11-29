"""Explain what NuNER emitted for each marked, training-unfamiliar place after the quota lock."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from itertools import repeat
from pathlib import Path

import nordic_place_review as study
import nordic_place_sources as source
import nordic_place_streams as streams
from confidence_replay import _stable
from english_ner_source_replay import EVAL, canonical
from nordic_place_confidence import (
    decision_digest,
    read_reference,
    validate_proof,
    verify_stream,
)
from place_review_mix import _ordered_spans_sha256, evaluate_split, fit_training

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


def unfamiliar_spelling_yield(rows, seen, gold, baseline, selected):
    """After exact matching, count each locale's original lowercased spelling once per queue."""
    forms = {}
    for span in gold:
        form = rows[span.row].text[span.start : span.end].lower()
        if form not in seen:
            forms[span] = form

    def counts(frequencies):
        return {
            "correct_occurrences": frequencies.total(),
            "distinct_spellings": len(frequencies),
            "spellings_matched_more_than_once": sum(
                n > 1 for n in frequencies.values()
            ),
        }

    baseline_hits = forms.keys() & baseline
    selected_hits = forms.keys() & selected
    pure = Counter(forms[span] for span in baseline_hits)
    mix = Counter(forms[span] for span in selected_hits)
    return {
        "marked_occurrences": len(forms),
        "distinct_marked_spellings": len(set(forms.values())),
        "pure_neural": counts(pure),
        "locked_mix": counts(mix),
        "spellings_gained": len(mix.keys() - pure.keys()),
        "spellings_lost": len(pure.keys() - mix.keys()),
        "spellings_retained": len(pure.keys() & mix.keys()),
        "gained_occurrences_with_baseline_spelling": sum(
            forms[span] in pure for span in selected_hits - baseline_hits
        ),
    }


def compare_ranked_arms(ranked, ids, gold, panel, rows, seen, quota):
    """Compare the actual pure and mixed queues with neural ranking at the mixed lane sizes."""
    budget = panel["budget"]
    pure, mixed = ranked.select(budget, None), ranked.select(budget, quota)
    if len(pure) != budget or len(mixed) != budget:
        raise ValueError(
            "The three-way comparison requires the full budget in both original queues"
        )
    unfamiliar = set(ranked.unseen)
    pure_familiar = tuple(span for span in ranked.neural if span not in unfamiliar)
    bought_unseen = unfamiliar.intersection(mixed)
    n_unseen = len(bought_unseen)
    n_seen = budget - n_unseen
    if n_seen > len(pure_familiar):
        raise ValueError(
            "Native candidate supply cannot fill the locked unfamiliar and familiar lanes"
        )
    unfamiliar_prefix = ranked.unseen[:n_unseen]
    if bought_unseen != set(unfamiliar_prefix):
        raise ValueError(
            "The locked mix and lane-matched neural queue must buy identical unfamiliar candidates"
        )
    matched = unfamiliar_prefix + pure_familiar[:n_seen]
    arms, exact = {}, {}
    for name, spans in (
        ("pure_neural", pure),
        ("neural_at_locked_lane_sizes", matched),
        ("locked_mix", mixed),
    ):
        hits = gold.intersection(spans)
        exact[name] = hits
        bought_unfamiliar = len(unfamiliar.intersection(spans))
        arms[name] = {
            "reviews": len(spans),
            "reviews_seen": len(spans) - bought_unfamiliar,
            "reviews_unseen": bought_unfamiliar,
            "correct": len(hits),
            "correct_seen": len(hits - unfamiliar),
            "correct_unseen": len(hits & unfamiliar),
            "ordered_selection_sha256": _ordered_spans_sha256(spans, ids),
        }
    for name, field in (("pure_neural", "baseline"), ("locked_mix", "selected")):
        if arms[name] != {key: panel[field][key] for key in arms[name]}:
            raise ValueError(
                "Private selected identities, exact hits or paid lane sizes differ from the frozen panel"
            )
    gained = (exact["locked_mix"] - exact["pure_neural"]) & unfamiliar
    lost = (exact["pure_neural"] - exact["locked_mix"]) & unfamiliar
    paired = panel["selected"]["paired"]
    if (len(gained), len(lost)) != (paired["gained_unseen"], paired["lost_unseen"]):
        raise ValueError(
            "Unfamiliar gains and losses differ from the frozen paired span identities"
        )
    mixed_familiar = exact["locked_mix"] - unfamiliar
    neural_familiar = exact["neural_at_locked_lane_sizes"] - unfamiliar
    spellings = unfamiliar_spelling_yield(rows, seen, gold, pure, mixed)
    if (
        spellings["marked_occurrences"] != panel["reference"]["marked_places_unseen"]
        or spellings["pure_neural"]["correct_occurrences"]
        != panel["baseline"]["correct_unseen"]
        or spellings["locked_mix"]["correct_occurrences"]
        != panel["selected"]["correct_unseen"]
    ):
        raise ValueError(
            "Source spelling counts differ from the frozen unfamiliar-place totals"
        )
    evidence = {
        "arms": arms,
        "unfamiliar_spelling_yield": spellings,
        "familiar_hits_in_mix_vs_lane_matched_neural": {
            "gained": len(mixed_familiar - neural_familiar),
            "lost": len(neural_familiar - mixed_familiar),
            "retained": len(mixed_familiar & neural_familiar),
        },
        "gained_unfamiliar_slots": len(gained),
    }
    return evidence, {ids[span.row] for span in gained}


def paired_prompt_counts(danish, swedish):
    return {
        "prompts_gaining_in_both": len(danish & swedish),
        "prompts_gaining_only_in_danish": len(danish - swedish),
        "prompts_gaining_only_in_swedish": len(swedish - danish),
        "prompts_gaining_in_either": len(danish | swedish),
    }


def pair_prompts(cache, directory, binary, panels, lock, confidence_reference=None):
    """Count gained slots within each locale and join their requests on publisher IDs."""
    gains, evidence = {}, {}
    select = lock["selected_quota"]

    def compare_local(locale, rows, fitted, ranked, ids, gold):
        panel = panels[f"{locale}-test"]
        evidence[locale], gains[locale] = compare_ranked_arms(
            ranked, ids, gold, panel, rows, fitted.seen, select
        )

    test_panels = [panels[f"{loc}-test"] for loc in study.TRANSFER]
    coverage = {
        (p["rows"], p["source"]["ordered_publisher_ids_sha256"]) for p in test_panels
    }
    if len(coverage) != 1:
        raise ValueError(
            "The two test splits must contain the same complete ordered publisher prompt IDs"
        )
    ((rows, ordered_ids),) = coverage
    for locale in study.TRANSFER:
        shard = f"{locale}-test"
        panel = panels[shard]
        study.verify_panel(panel, locale, "test", lock)

        raw = study.measure(
            cache,
            directory,
            binary,
            locale,
            "test",
            inspect_ranked=partial(compare_local, locale),
        )
        measured = study.apply_lock(raw, lock)
        if (
            decision_digest(measured) != decision_digest(panel)
            or measured["producer"]["ordered_nonconfidence_payload_sha256"]
            != panel["producer"]["ordered_nonconfidence_payload_sha256"]
        ):
            raise ValueError(
                f"Recomputed source, native payload, complete ranks or queue evidence differs for {shard}"
            )
        if confidence_reference is not None:
            anchor = confidence_reference["splits"][shard]
            proof = verify_stream(directory / f"nuner-{shard}.jsonl", anchor, shard)
            expected = (
                panel
                if panel["ordered_confidence_sha256"]
                != measured["ordered_confidence_sha256"]
                else None
            )
            validate_proof(proof, anchor, measured, expected, shard)
        elif (
            measured["ordered_confidence_sha256"] != panel["ordered_confidence_sha256"]
        ):
            raise ValueError(
                f"Raw {shard} scores differ. Supply the published numeric reference to verify the replay"
            )
        evidence[locale]["prompts_with_a_gain"] = len(gains[locale])
        evidence[locale]["full_panel_decision_sha256"] = decision_digest(panel)
    return {
        "schema": "anno.nordic-place-gained-prompts/v1",
        "phase": "Post-hoc comparison of the frozen queues",
        "counterfactual": "Use only native neural candidates and preserve their within-lane order, buying the locked mix's actual familiar and unfamiliar review counts.",
        "unit": "One publisher test prompt with at least one additional exact unfamiliar place in that locale",
        "pairing": "Publisher prompt ID shared by the Danish and Swedish translations. Place identities and offsets are locale-specific.",
        "spelling_unit": "One lowercase place spelling absent from that locale's marked training places. A queue counts it once across all prompts with an exact place_name match.",
        "selection_sha256": lock["selection_sha256"],
        "test_prompts": rows,
        "ordered_test_publisher_ids_sha256": ordered_ids,
        "locales": evidence,
        **paired_prompt_counts(gains["da-DK"], gains["sv-SE"]),
    }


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
  --output "$MISSES/report.json" --expected docs/eval/nordic-place-misses.json
python3 scripts/qa/nordic_place_misses.py pair-prompts --cache "$CACHE" --streams "$STREAMS" \\
  --lexicon-panel "$LEXICON_PANEL" --output "$MISSES/prompt-overlap.json" --expected docs/eval/nordic-place-prompt-overlap.json""",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser(
        "score", help="Audit one source split against its completed study panel"
    )
    one.add_argument("--locale", choices=source.LOCALES, required=True)
    one.add_argument("--split", choices=("validation", "test"), required=True)
    pair = commands.add_parser(
        "pair-prompts",
        help="Compare the frozen test queues by shared prompt and distinct unfamiliar spelling",
    )
    pair.add_argument(
        "--lexicon-panel",
        required=True,
        type=Path,
        help="Native lexicon_panel executable for reproducing the full fused ranking",
    )
    inputs_group = pair.add_mutually_exclusive_group()
    inputs_group.add_argument(
        "--panels", type=Path, help="Directory of individual scored study panels"
    )
    inputs_group.add_argument(
        "--study",
        type=Path,
        help="Full scored study, defaults to docs/eval/nordic-place-review.json",
    )
    pair.add_argument(
        "--confidence-reference",
        type=Path,
        help="Original numeric anchors, defaults to the published reference when present",
    )
    for command in (one, pair):
        command.add_argument(
            "--cache",
            required=True,
            type=Path,
            help="Private source cache containing massive/",
        )
        command.add_argument(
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
    for command in (all_splits, pair):
        command.add_argument(
            "--expected",
            type=Path,
            help="Require exact agreement with a prior diagnostic",
        )
    for command in (one, all_splits, pair):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    inputs = [LOCK]
    if args.command in ("score", "pair-prompts"):
        inputs.extend((args.cache / "massive").glob("*"))
        inputs.extend(args.streams.glob("nuner-*.jsonl"))
        inputs.extend(args.streams.glob("nuner-*.receipt.json"))
    if args.command == "score":
        inputs.extend(
            (args.panel, args.streams / f"nuner-{args.locale}-{args.split}.jsonl")
        )
    elif args.command == "assemble":
        inputs.extend(
            args.panels / f"{locale}-{split}.json" for locale, split in SPLITS
        )
    else:
        study_path = args.study or EVAL / "nordic-place-review.json"
        numeric_path = args.confidence_reference or study.NORDIC_NUMERIC_REFERENCE
        inputs.extend([numeric_path, args.lexicon_panel])
        if args.panels:
            inputs.extend(
                args.panels / f"{locale}-test.json" for locale in study.TRANSFER
            )
        else:
            inputs.append(study_path)
    if args.command != "score" and args.expected is not None:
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
    elif args.command == "assemble":
        result = assemble(args.panels, lock)
    else:
        if args.panels:
            panels = {
                f"{loc}-test": study.read(args.panels / f"{loc}-test.json")
                for loc in study.TRANSFER
            }
        else:
            report = study.read(study_path)
            if report["schema"] != study.SCHEMA or study.digest(
                report["selection"]
            ) != study.digest(lock):
                raise ValueError("The study must use the original validation lock")
            panels = report["panels"]
        reference = (
            read_reference(numeric_path)
            if args.confidence_reference or numeric_path.exists()
            else None
        )
        result = pair_prompts(
            args.cache, args.streams, args.lexicon_panel, panels, lock, reference
        )
    if (
        args.command != "score"
        and args.expected
        and study.digest(result) != study.digest(study.read(args.expected))
    ):
        raise ValueError(
            "Diagnostic source panels, counts or evidence differ from the expected reference"
        )
    study.write(args.output, result)


if __name__ == "__main__":
    main()
