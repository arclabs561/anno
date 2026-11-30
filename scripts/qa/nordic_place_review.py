"""Lock the Norwegian validation choice, score one MASSIVE split, or verify the complete Nordic study."""

import argparse
import json
import re
from copy import deepcopy
from functools import partial
from pathlib import Path

import nordic_place_sources as source
import nordic_place_streams as streams
from confidence_replay import read_stream, verify
from english_ner_source_replay import EVAL, canonical, sha
from nordic_place_confidence import (
    decision_digest,
    read_reference,
    validate_proof,
    verify_stream,
)
from norwegian_nuner_places import write_atomic
from place_stream_files import lock_parents
from replay_reader_cases import unique_fields
from nuner_fallback_routing import CHECKPOINT, FILES, file_sha
from place_review_mix import QUOTAS, choose_quota, evaluate_split, fit_training

METHOD = "cb5b1d5cc05f74809cb579cbe17627cc3682cdc1"
SELECTION_COMMIT = "13b952d1f7ad6fc61e3859b0381cc99e9618a98a"
FROZEN_SELECTION_SHA256 = (
    "f3cad994fa1fea98184bb72e8f11cd4279836e8ed503cc54cee8a2eeccc03a4a"
)
LOCALES = ("nb-NO", "da-DK", "sv-SE")
TRANSFER = ("da-DK", "sv-SE")
SPLITS = ("train", "validation", "test")
BUDGET = 200
LOCK_SCHEMA = "anno.nordic-place-review-lock/v1"
PANEL_SCHEMA = "anno.nordic-place-review-panel/v1"
SCHEMA = "anno.nordic-place-review/v1"
NORWEGIAN_REFERENCE = EVAL / "norwegian-lowercase-neural.json"
NUMERIC_REFERENCE = EVAL / "norwegian-confidence-reference.json"
NORDIC_NUMERIC_REFERENCE = EVAL / "nordic-place-confidence.json"
STREAM_HASHES = tuple(
    f"ordered_{kind}_sha256"
    for kind in ("source", "gold", "neural", "dictionary", "confidence")
)
RANKS = {"neural", "dictionary", "unseen", "familiar_fused"}
GOLD_COUNTS = {
    "marked_places",
    "marked_places_seen",
    "marked_places_unseen",
    "marked_people",
    "rows_without_marked_place",
}
POOL_COUNTS = {
    "neural",
    "dictionary",
    "both",
    "union",
    "union_seen",
    "union_unseen",
    "oracle_correct_at_budget",
    "native_scores",
    "neural_duplicate_locations",
    "dictionary_duplicate_locations",
    *(
        f"{stream}_exact{suffix}"
        for stream in ("neural", "dictionary", "both", "union")
        for suffix in ("", "_seen", "_unseen")
    ),
}
QUEUE_COUNTS = {
    "reviews",
    "reviews_seen",
    "reviews_unseen",
    "correct",
    "correct_seen",
    "correct_unseen",
    "people_touched",
    "loc_suggestions_touching_person",
    "reviews_on_rows_without_place",
}
PAIRED_COUNTS = {
    f"{action}_{stratum}"
    for action in ("retained", "gained", "lost")
    for stratum in ("seen", "unseen")
}
BUILD_FIELDS = ("version", "executable_sha256", "lexicon_executable_sha256")
LOCK_QUEUE_COUNTS = (
    "reviews",
    "correct",
    "correct_seen",
    "correct_unseen",
    "loc_suggestions_touching_person",
)


def digest(obj):
    return sha(
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def write(path, value):
    write_atomic(
        path,
        [
            (
                json.dumps(
                    value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
                )
                + "\n"
            ).encode()
        ],
    )


def role(locale, split):
    if split == "train":
        return "in-sample"
    if locale == "nb-NO":
        return "selection" if split == "validation" else "retrospective-test"
    return "transfer-test" if split == "test" else "descriptive-validation"


def check_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def require_keys(record, keys, where):
    if not isinstance(record, dict) or set(record) != set(keys):
        raise ValueError(f"Unexpected or missing fields in {where}")


def training_receipt(locale, rows, fitted):
    return {
        "source": source.source_metadata(locale, "train"),
        "rows": len(rows),
        "familiar_spellings": len(fitted.seen),
        "majority_entries": len(fitted.majority),
        "ordered_familiar_spellings_sha256": digest(sorted(fitted.seen)),
        "ordered_majority_votes_and_occurrences_sha256": digest(
            [
                (surface, *fitted.majority[surface])
                for surface in sorted(fitted.majority)
            ]
        ),
    }


def check_norwegian(raw, rows, split, path, fitted, historical, native_stream):
    """Authenticate the reused private stream against the previous independent measurement."""
    budget = historical["budget"]
    for measured, recorded in (
        ("rows", "rows"),
        ("ordered_source_sha256", "ordered_source_sha256"),
        ("ordered_gold_sha256", "ordered_gold_sha256"),
        ("ordered_neural_sha256", "ordered_output_sha256"),
    ):
        if raw[measured] != budget[recorded]:
            raise ValueError(
                f"Norwegian {split} disagrees with the published {recorded}"
            )
    anchored = read(NUMERIC_REFERENCE)["splits"][f"massive-{split}"]
    if (
        native_stream.hashes["ordered_nonconfidence_payload_sha256"]
        != anchored["ordered_nonconfidence_payload_sha256"]
    ):
        raise ValueError(
            f"Norwegian {split} native payload differs from its archived reference"
        )
    if raw["ordered_confidence_sha256"] != budget["ordered_confidence_sha256"]:
        from norwegian_place_review_budget import score_budget

        observed = score_budget(
            rows, streams.read_records(rows, path), "massive", split, fitted.seen
        )
        proof = verify(native_stream, observed, f"massive-{split}", anchored)
        if (
            proof["measured_confidence_sha256"],
            proof["reference_confidence_sha256"],
        ) != (
            raw["ordered_confidence_sha256"],
            budget["ordered_confidence_sha256"],
        ):
            raise ValueError(
                "Norwegian confidence verification belongs to different streams"
            )


def measure(cache, stream_dir, panel, locale, split, *, inspect_ranked=None):
    """Replay one split. An optional observer receives its source rows, fit, queues, IDs and gold."""
    train = source.load_split(cache, locale, "train")
    fitted = fit_training(train)
    rows = train if split == "train" else source.load_split(cache, locale, split)
    stem = f"nuner-{locale}-{split}"
    path = stream_dir / f"{stem}.jsonl"
    receipt_path = stream_dir / f"{stem}.receipt.json"
    # Several scorers reopen the stream. Keep them on one published edition.
    with lock_parents((path, receipt_path), exclusive=False):
        native = None
        if receipt_path.exists() or locale != "nb-NO":
            native = read(receipt_path)
            streams.verify_stream_receipt(rows, path, native, locale, split)
        native_stream = read_stream(path)
        raw = evaluate_split(
            rows,
            streams.read_records(rows, path),
            streams.dictionary_rows(panel, rows, fitted.majority),
            fitted,
            inspect_ranked=partial(inspect_ranked, rows, fitted)
            if inspect_ranked is not None
            else None,
        )
        for field, observed in (
            ("rows", native_stream.rows),
            ("ordered_source_sha256", native_stream.hashes["ordered_source_sha256"]),
            ("ordered_neural_sha256", native_stream.hashes["ordered_output_sha256"]),
            (
                "ordered_confidence_sha256",
                native_stream.hashes["ordered_confidence_sha256"],
            ),
        ):
            if observed != raw[field]:
                raise ValueError(
                    f"Private native stream changed while scoring {locale} {split}"
                )
        spec = source.source_metadata(locale, split)
        ids_sha = sha(b"".join(canonical(row.identity) + b"\n" for row in rows))
        if (raw["rows"], raw["split"], raw["cohort"], ids_sha) != (
            spec["rows"],
            split,
            f"MASSIVE {locale}",
            spec["ordered_publisher_ids_sha256"],
        ):
            raise ValueError(f"Wrong source identity or scope for {locale} {split}")
        if locale == "nb-NO":
            historical = read(NORWEGIAN_REFERENCE)["splits"][f"massive-{split}"]
            check_norwegian(raw, rows, split, path, fitted, historical, native_stream)
            backend = (
                historical["stock"]["backend"] if native is None else native["backend"]
            )
        else:
            backend = native["backend"]
    producer = {
        key: backend[key]
        for key in (
            "requested",
            "observed",
            "version",
            "executable_sha256",
            "checkpoint",
            "checkpoint_sha256",
            "prompts",
            "threshold",
        )
    }
    producer["lexicon_executable_sha256"] = file_sha(panel)
    producer["ordered_nonconfidence_payload_sha256"] = native_stream.hashes[
        "ordered_nonconfidence_payload_sha256"
    ]
    return {
        **raw,
        "schema": PANEL_SCHEMA,
        "method_commit": METHOD,
        "locale": locale,
        "role": role(locale, split),
        "source": spec,
        "training": training_receipt(locale, train, fitted),
        "producer": producer,
    }


def diagnostic_quota(panel):
    """Highest-yield mixed alternative fixed on validation, including if all mixes miss baseline."""
    baseline = panel["baseline"]["correct"]
    feasible = [q for q in QUOTAS if panel["quotas"][str(q)]["correct"] >= baseline]
    keys = ("correct_unseen", "correct") if feasible else ("correct", "correct_unseen")
    return max(
        feasible or QUOTAS,
        key=lambda q: (*(panel["quotas"][str(q)][k] for k in keys), -q),
    )


def lock_validation(panel):
    if (
        panel["locale"],
        panel["cohort"],
        panel["split"],
        panel["role"],
        panel["budget"],
    ) != (
        "nb-NO",
        "MASSIVE nb-NO",
        "validation",
        "selection",
        BUDGET,
    ):
        raise ValueError("The choice must use the original Norwegian validation cohort")
    historical = read(NORWEGIAN_REFERENCE)["splits"]["massive-validation"]["budget"]
    if panel["method_commit"] != METHOD or panel["source"] != source.source_metadata(
        "nb-NO", "validation"
    ):
        raise ValueError("Wrong method or publisher source on the validation panel")

    def result(queue):
        return {k: queue[k] for k in (*LOCK_QUEUE_COUNTS, "ordered_selection_sha256")}

    locked = {
        "schema": LOCK_SCHEMA,
        "method_commit": METHOD,
        "locale": "nb-NO",
        "split": "validation",
        "budget": BUDGET,
        "selected_quota": choose_quota(panel),
        "diagnostic_quota": diagnostic_quota(panel),
        "validation": {
            "rows": panel["rows"],
            "decision_evidence_sha256": decision_digest(panel),
            "published_reference_confidence_sha256": historical[
                "ordered_confidence_sha256"
            ],
            "ordered_source_sha256": panel["ordered_source_sha256"],
            "ordered_gold_sha256": panel["ordered_gold_sha256"],
            "training": panel["training"],
            "baseline": result(panel["baseline"]),
            "quotas": {str(q): result(panel["quotas"][str(q)]) for q in QUOTAS},
        },
    }
    return {**locked, "selection_sha256": digest(locked)}


def check_lock(lock):
    require_keys(
        lock,
        {
            "schema",
            "method_commit",
            "locale",
            "split",
            "budget",
            "selected_quota",
            "diagnostic_quota",
            "validation",
            "selection_sha256",
        },
        "validation lock",
    )
    header = (
        lock.get("schema"),
        lock.get("method_commit"),
        lock.get("locale"),
        lock.get("split"),
        lock.get("budget"),
    )
    if header != (LOCK_SCHEMA, METHOD, "nb-NO", "validation", BUDGET):
        raise ValueError("Unknown selection method, validation scope or budget")
    if digest({k: v for k, v in lock.items() if k != "selection_sha256"}) != lock.get(
        "selection_sha256"
    ):
        raise ValueError("Validation lock fingerprint does not match its contents")
    receipt = {
        **lock["validation"],
        "cohort": "MASSIVE nb-NO",
        "locale": "nb-NO",
        "split": "validation",
        "budget": BUDGET,
    }
    require_keys(
        lock["validation"],
        {
            "rows",
            "decision_evidence_sha256",
            "published_reference_confidence_sha256",
            "ordered_source_sha256",
            "ordered_gold_sha256",
            "training",
            "baseline",
            "quotas",
        },
        "validation evidence",
    )
    old_budget = read(NORWEGIAN_REFERENCE)["splits"]["massive-validation"]["budget"]
    if (
        receipt["rows"] != source.source_metadata("nb-NO", "validation")["rows"]
        or receipt["training"]["source"] != source.source_metadata("nb-NO", "train")
        or (
            receipt["ordered_source_sha256"],
            receipt["ordered_gold_sha256"],
            receipt["published_reference_confidence_sha256"],
        )
        != (
            old_budget["ordered_source_sha256"],
            old_budget["ordered_gold_sha256"],
            old_budget["ordered_confidence_sha256"],
        )
        or not check_hash(receipt["decision_evidence_sha256"])
    ):
        raise ValueError("Validation evidence differs from the pinned Norwegian rows")
    if set(receipt["quotas"]) != {str(q) for q in QUOTAS}:
        raise ValueError("Incomplete validation quota grid")
    for queue in (receipt["baseline"], *receipt["quotas"].values()):
        require_keys(
            queue,
            {*LOCK_QUEUE_COUNTS, "ordered_selection_sha256"},
            "locked validation queue",
        )
        integer_counts(queue, LOCK_QUEUE_COUNTS)
        if (
            queue["reviews"] > BUDGET
            or queue["correct_seen"] + queue["correct_unseen"] != queue["correct"]
            or max(queue["correct"], queue["loc_suggestions_touching_person"])
            > queue["reviews"]
            or not check_hash(queue["ordered_selection_sha256"])
        ):
            raise ValueError(
                "Validation selection carries inconsistent queue costs, hits or identities"
            )
    for key, chosen in (
        ("selected_quota", choose_quota(receipt)),
        ("diagnostic_quota", diagnostic_quota(receipt)),
    ):
        if type(lock.get(key)) is not type(chosen) or lock[key] != chosen:
            raise ValueError(f"Recorded {key} does not follow the validation decision")
    if lock["selection_sha256"] != FROZEN_SELECTION_SHA256:
        raise ValueError(
            f"Selection differs from the validation lock published at {SELECTION_COMMIT}"
        )


def apply_lock(raw, lock):
    check_lock(lock)
    q = lock["selected_quota"]
    return {
        **raw,
        "selection_sha256": lock["selection_sha256"],
        "selected": raw["baseline"] if q is None else raw["quotas"][str(q)],
        "diagnostic": raw["quotas"][str(lock["diagnostic_quota"])],
    }


def integer_counts(record, keys):
    if any(type(record.get(key)) is not int or record[key] < 0 for key in keys):
        raise ValueError("Missing or invalid nonnegative measurement count")


def verify_provenance(p, locale, split, key):
    spec = source.source_metadata(locale, split)
    train_spec = source.source_metadata(locale, "train")
    training = p["training"]
    require_keys(
        training,
        {
            "source",
            "rows",
            "familiar_spellings",
            "majority_entries",
            "ordered_familiar_spellings_sha256",
            "ordered_majority_votes_and_occurrences_sha256",
        },
        f"{key} training",
    )
    integer_counts(training, ("rows", "familiar_spellings", "majority_entries"))
    if (
        p["source"] != spec
        or type(p["rows"]) is not int
        or p["rows"] != spec["rows"]
        or training["source"] != train_spec
        or training["rows"] != train_spec["rows"]
        or training["majority_entries"] > training["familiar_spellings"]
        or not all(
            check_hash(training[k])
            for k in (
                "ordered_familiar_spellings_sha256",
                "ordered_majority_votes_and_occurrences_sha256",
            )
        )
    ):
        raise ValueError(f"Publisher identity or training scope changed for {key}")
    producer = p["producer"]
    require_keys(
        producer,
        {
            "requested",
            "observed",
            "checkpoint",
            "checkpoint_sha256",
            "prompts",
            "threshold",
            "ordered_nonconfidence_payload_sha256",
            *BUILD_FIELDS,
        },
        f"{key} producer",
    )
    if (
        (
            producer["requested"],
            producer["observed"],
            producer["checkpoint"],
            producer["checkpoint_sha256"],
            producer["prompts"],
            producer["threshold"],
        )
        != (
            "nuner",
            "nuner",
            CHECKPOINT,
            FILES,
            ["person", "organization", "location"],
            0.5,
        )
        or not isinstance(producer["version"], str)
        or not producer["version"]
        or not all(
            check_hash(producer[k])
            for k in (*BUILD_FIELDS[1:], "ordered_nonconfidence_payload_sha256")
        )
    ):
        raise ValueError(f"Wrong backend, configuration or binary provenance for {key}")


def verify_candidates(rows, refs, pool, key):
    require_keys(refs, GOLD_COUNTS, f"{key} gold")
    require_keys(pool, POOL_COUNTS, f"{key} candidates")
    integer_counts(refs, GOLD_COUNTS)
    integer_counts(pool, POOL_COUNTS)
    if (
        refs["marked_places"]
        != refs["marked_places_seen"] + refs["marked_places_unseen"]
        or not rows >= refs["rows_without_marked_place"] >= rows - refs["marked_places"]
        or pool["both"] > min(pool["neural"], pool["dictionary"])
        or pool["union"] != pool["neural"] + pool["dictionary"] - pool["both"]
        or pool["union"] != pool["union_seen"] + pool["union_unseen"]
        or pool["native_scores"] < pool["neural"] + pool["neural_duplicate_locations"]
        or pool["oracle_correct_at_budget"] != min(BUDGET, pool["union_exact"])
    ):
        raise ValueError(f"Inconsistent gold or candidate denominators for {key}")
    for stream in ("neural", "dictionary", "both", "union"):
        if (
            not pool[f"{stream}_exact_seen"] + pool[f"{stream}_exact_unseen"]
            == pool[f"{stream}_exact"]
            <= pool[stream]
        ):
            raise ValueError(
                f"Inconsistent {stream} exact candidate denominators for {key}"
            )
    for suffix in ("_seen", "_unseen"):
        overlap = pool[f"both_exact{suffix}"]
        neural, dictionary = (
            pool[f"{stream}_exact{suffix}"] for stream in ("neural", "dictionary")
        )
        if pool[
            f"union_exact{suffix}"
        ] != neural + dictionary - overlap or overlap > min(neural, dictionary):
            raise ValueError(f"Inconsistent exact candidate overlap for {key}{suffix}")
    if pool["dictionary_exact_unseen"] or pool["dictionary"] > pool["union_seen"]:
        raise ValueError(
            f"Training dictionary contains an unfamiliar surface for {key}"
        )


def verify_queue(name, queue, refs, pool, baseline, key):
    require_keys(
        queue,
        {*QUEUE_COUNTS, "ordered_selection_sha256", "paired"},
        f"{key} queue {name}",
    )
    integer_counts(queue, QUEUE_COUNTS)
    if (
        queue["reviews"]
        != min(BUDGET, pool["neural" if name == "baseline" else "union"])
        or queue["reviews"] != queue["reviews_seen"] + queue["reviews_unseen"]
        or queue["correct"] != queue["correct_seen"] + queue["correct_unseen"]
        or queue["correct"] > pool["oracle_correct_at_budget"]
        or queue["people_touched"] > refs["marked_people"]
        or queue["loc_suggestions_touching_person"] > queue["reviews"]
        or queue["reviews_on_rows_without_place"] > queue["reviews"] - queue["correct"]
        or not check_hash(queue["ordered_selection_sha256"])
    ):
        raise ValueError(f"Inconsistent queue counts for {key} {name}")
    if name != "baseline":
        # The familiar and unfamiliar lanes backfill one another if either
        # runs out. An unused seat cannot be called a paid review.
        paid = min(BUDGET, pool["union"])
        expected_unseen = min(
            pool["union_unseen"], max(min(int(name), paid), paid - pool["union_seen"])
        )
        if queue["reviews_unseen"] != expected_unseen:
            raise ValueError(
                f"Realized unfamiliar workload differs from quota {name} on {key}"
            )
    paired = queue["paired"]
    require_keys(paired, PAIRED_COUNTS, f"{key} paired comparison {name}")
    integer_counts(paired, PAIRED_COUNTS)
    # Unfamiliar candidates keep the same neural order in both arms. Changing
    # the quota can only extend or truncate that prefix, never replace a hit.
    delta = queue["reviews_unseen"] - baseline["reviews_unseen"]
    if paired["gained_unseen"] > max(0, delta) or paired["lost_unseen"] > max(
        0, -delta
    ):
        raise ValueError(
            f"Paired unfamiliar hits cannot arise from the selected prefixes for {key} {name}"
        )
    for stratum in ("seen", "unseen"):
        hit = queue[f"correct_{stratum}"]
        kept, gained, lost = (
            paired[f"{x}_{stratum}"] for x in ("retained", "gained", "lost")
        )
        source = "neural" if name == "baseline" else "union"
        if (
            hit != kept + gained
            or baseline[f"correct_{stratum}"] != kept + lost
            or hit > min(queue[f"reviews_{stratum}"], pool[f"{source}_exact_{stratum}"])
            or pool[f"union_exact_{stratum}"]
            > min(pool[f"union_{stratum}"], refs[f"marked_places_{stratum}"])
            or (name == "baseline" and (gained or lost))
        ):
            raise ValueError(
                f"Inconsistent paired identities for {key} {name} {stratum}"
            )


def verify_panel(p, locale, split, lock):
    key = f"{locale}-{split}"
    require_keys(
        p,
        {
            "schema",
            "method_commit",
            "locale",
            "cohort",
            "split",
            "role",
            "budget",
            "rows",
            "source",
            "training",
            "producer",
            "reference",
            "candidates",
            "baseline",
            "quotas",
            "candidate_rank_hashes",
            "selected",
            "diagnostic",
            "selection_sha256",
            *STREAM_HASHES,
        },
        key,
    )
    if (
        p["schema"],
        p["method_commit"],
        p["locale"],
        p["cohort"],
        p["split"],
        p["role"],
        p["budget"],
        p["selection_sha256"],
    ) != (
        PANEL_SCHEMA,
        METHOD,
        locale,
        f"MASSIVE {locale}",
        split,
        role(locale, split),
        BUDGET,
        lock["selection_sha256"],
    ):
        raise ValueError(
            f"Unexpected study panel identity or validation lock for {key}"
        )
    verify_provenance(p, locale, split, key)
    ranks = p["candidate_rank_hashes"]
    require_keys(ranks, RANKS, f"{key} complete candidate ranks")
    if not all(check_hash(p[k]) for k in STREAM_HASHES) or not all(
        check_hash(value) for value in ranks.values()
    ):
        raise ValueError(f"Invalid ordered stream fingerprint for {key}")
    if set(p["quotas"]) != {str(q) for q in QUOTAS}:
        raise ValueError(f"Incomplete quota grid for {key}")
    expected = apply_lock(p, lock)
    if digest(p["selected"]) != digest(expected["selected"]) or digest(
        p["diagnostic"]
    ) != digest(expected["diagnostic"]):
        raise ValueError(f"Queue does not match its locked rule on {key}")
    refs, pool, baseline = p["reference"], p["candidates"], p["baseline"]
    verify_candidates(p["rows"], refs, pool, key)
    for name, queue in [("baseline", baseline), *p["quotas"].items()]:
        verify_queue(name, queue, refs, pool, baseline, key)
    if p["role"] == "selection" and digest(lock_validation(p)) != digest(lock):
        raise ValueError(
            "Validation panel does not reproduce the original selection lock"
        )


def criteria(baseline, queue):
    results = {
        "same_paid_reviews": queue["reviews"] == baseline["reviews"],
        "more_unfamiliar_hits": queue["correct_unseen"] > baseline["correct_unseen"],
        "total_hits_preserved": queue["correct"] >= baseline["correct"],
        "person_overlapping_suggestions_not_increased": queue[
            "loc_suggestions_touching_person"
        ]
        <= baseline["loc_suggestions_touching_person"],
    }
    return {**results, "passes": all(results.values())}


def transfer_decision(panels, selected_quota):
    trials = {}
    for locale in TRANSFER:
        p = panels[f"{locale}-test"]
        trials[locale] = {
            name: criteria(p["baseline"], p[name])
            for name in ("selected", "diagnostic")
        }
    return {
        "locales": trials,
        "promote_mixed_default": selected_quota is not None
        and all(item["selected"]["passes"] for item in trials.values()),
    }


def assemble(directory, lock):
    check_lock(lock)
    panels, ids_by_split = {}, {}
    for locale in LOCALES:
        training = None
        for split in SPLITS:
            key = f"{locale}-{split}"
            panel = read(directory / f"{key}.json")
            verify_panel(panel, locale, split, lock)
            if training is not None and training != panel["training"]:
                raise ValueError(f"Training dictionary differs within {locale}")
            training = panel["training"]
            identity = {
                "rows_per_locale": panel["rows"],
                "ordered_publisher_ids_sha256": panel["source"][
                    "ordered_publisher_ids_sha256"
                ],
            }
            if split in ids_by_split and ids_by_split[split] != identity:
                raise ValueError(
                    f"Ordered translated prompt IDs diverged across {split} files"
                )
            ids_by_split[split] = identity
            panels[key] = panel
    return {
        "schema": SCHEMA,
        "method_commit": METHOD,
        "selection_lock_commit": SELECTION_COMMIT,
        "selection": lock,
        "coverage": {
            "dataset": "Amazon MASSIVE 1.1",
            "locales": list(LOCALES),
            "complete_splits": len(panels),
            "locale_rows": sum(p["rows"] for p in panels.values()),
            "distinct_publisher_prompt_ids": sum(
                p["rows_per_locale"] for p in ids_by_split.values()
            ),
            "shared_ids_in_publisher_order": ids_by_split,
            "prospective_test_rows": sum(
                panels[f"{loc}-test"]["rows"] for loc in TRANSFER
            ),
            "prospective_test_prompt_ids": ids_by_split["test"]["rows_per_locale"],
            "unfamiliar_surface_basis": "Lowercase spelling absent from every marked place in the same locale's training split",
            "gold_unit": "An exact marked place_name span on an original publisher row",
            "review_unit": "One distinct proposed location span on a publisher row",
            "outside_scope": [
                "Other MASSIVE locales",
                "Unmarked real-world place mentions",
                "Naturally occurring requests",
            ],
        },
        "transfer_decision": transfer_decision(panels, lock["selected_quota"]),
        "panels": panels,
    }


def verify_report(actual, expected, proofs=None, confidence_reference=None):
    """Compare every field except build provenance and an explicitly certified raw score hash."""
    compared = deepcopy(actual)
    if set(compared["panels"]) != set(expected["panels"]):
        raise ValueError("Independent reports cover different panels")
    for key, p in compared["panels"].items():
        previous = expected["panels"][key]
        current_hash, reference_hash = (
            p["ordered_confidence_sha256"],
            previous["ordered_confidence_sha256"],
        )
        if proofs is not None and confidence_reference is not None:
            validate_proof(
                read(proofs / f"{key}.json"),
                confidence_reference["splits"][key],
                p,
                previous,
                key,
            )
            p["ordered_confidence_sha256"] = reference_hash
        elif current_hash != reference_hash:
            raise ValueError(
                f"Different raw confidence for {key} requires a numeric proof and its reference"
            )
        for field in BUILD_FIELDS:
            p["producer"][field] = previous["producer"][field]
    if digest(compared) != digest(expected):
        raise ValueError(
            "Study scope, ranks, selected identities, costs or counts differ from the reference"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select", "score", "assemble"):
        sub = commands.add_parser(name)
        sub.add_argument("--output", type=Path, required=True)
        if name in ("select", "score"):
            sub.add_argument("--cache", type=Path, required=True)
            sub.add_argument("--streams", type=Path, required=True)
            sub.add_argument("--panel", type=Path, required=True)
        if name != "select":
            sub.add_argument("--lock", type=Path, required=True)
        if name == "score":
            sub.add_argument("--locale", choices=LOCALES, required=True)
            sub.add_argument("--split", choices=SPLITS, required=True)
            sub.add_argument(
                "--confidence-reference",
                type=Path,
                help="Validate a rerun against the original scores and ranked decisions; uses the committed Nordic reference when present",
            )
        if name == "assemble":
            sub.add_argument("--panels", type=Path, required=True)
            sub.add_argument("--expected", type=Path)
            sub.add_argument("--confidence-proof-dir", type=Path)
            sub.add_argument("--confidence-reference", type=Path)
    args = parser.parse_args(argv)
    protected = []
    if args.command in ("select", "score"):
        protected.extend(
            [
                args.panel,
                NORWEGIAN_REFERENCE,
                NUMERIC_REFERENCE,
                NORDIC_NUMERIC_REFERENCE,
            ]
        )
        protected.extend(
            args.cache / "massive" / f["path"]
            for f in (*source.MEMBERS.values(), *source.NOTICES)
        )
        protected.extend(
            args.streams / f"nuner-{locale}-{split}.{extension}"
            for locale in LOCALES
            for split in SPLITS
            for extension in ("jsonl", "receipt.json")
        )
    if args.command != "select":
        protected.append(args.lock)
    if args.command == "score" and args.confidence_reference:
        protected.append(args.confidence_reference)
    if args.command == "assemble":
        protected.extend(
            args.panels / f"{locale}-{split}.json"
            for locale in LOCALES
            for split in SPLITS
        )
        protected.extend(
            p for p in (args.expected, args.confidence_reference) if p is not None
        )
        if args.confidence_proof_dir:
            protected.extend(
                args.confidence_proof_dir / f"{locale}-{split}.json"
                for locale in LOCALES
                for split in SPLITS
            )
    if args.output.resolve() in {path.resolve() for path in protected}:
        parser.error(
            "Choose an output distinct from every input, reference and private stream"
        )
    if args.command == "select":
        result = lock_validation(
            measure(args.cache, args.streams, args.panel, "nb-NO", "validation")
        )
    else:
        lock = read(args.lock)
        check_lock(lock)
        if args.command == "score":
            result = apply_lock(
                measure(args.cache, args.streams, args.panel, args.locale, args.split),
                lock,
            )
            verify_panel(result, args.locale, args.split, lock)
            reference_path = args.confidence_reference
            if reference_path is None and NORDIC_NUMERIC_REFERENCE.exists():
                reference_path = NORDIC_NUMERIC_REFERENCE
            if reference_path is not None:
                shard = f"{args.locale}-{args.split}"
                anchor = read_reference(reference_path)["splits"][shard]
                proof = verify_stream(
                    args.streams / f"nuner-{shard}.jsonl", anchor, shard
                )
                validate_proof(proof, anchor, result, None, shard)
        else:
            if (args.confidence_proof_dir or args.confidence_reference) and not (
                args.confidence_proof_dir
                and args.confidence_reference
                and args.expected
            ):
                parser.error(
                    "Numeric verification needs --confidence-proof-dir, --confidence-reference and --expected"
                )
            result = assemble(args.panels, lock)
            if args.expected:
                reference = None
                if args.confidence_reference:
                    reference = read_reference(args.confidence_reference)
                verify_report(
                    result, read(args.expected), args.confidence_proof_dir, reference
                )
    write(args.output, result)


if __name__ == "__main__":
    main()
