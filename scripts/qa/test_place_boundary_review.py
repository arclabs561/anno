import json
import random
import unittest
from copy import deepcopy
from itertools import permutations

from english_ner_source_replay import EVAL, sha
from norwegian_review_transfer import SourceRow
from place_boundary_review import (
    decision,
    figure,
    gold_connective_position,
    location_proposals,
    measure,
    query_overlap,
    training_surfaces,
    validate,
)
from place_review_mix import Span


def row(identity, text, gold=(), *, split="test"):
    return SourceRow("authored", split, identity, text, (), gold)


def record(r, entities):
    return {
        "id": r.identity,
        "model": "nuner",
        "runtime_model": "nuner",
        "text_length": len(r.text),
        "source_sha256": sha(r.text.encode()),
        "entity_count": len(entities),
        "entities": [
            {
                "start": a,
                "end": b,
                "type": kind,
                "text": r.text[a:b],
                "confidence": score,
            }
            for a, b, kind, score in entities
        ],
    }


class PlaceBoundaryReview(unittest.TestCase):
    def test_join_requires_a_whole_whitespace_delimited_connective(self):
        for gap in (" i ", "\tIN\u2009", "  In  "):
            query = "Å" + gap + "Ø"
            a, b = 1 + len(gap), len(query)
            _, joins = location_proposals(
                query, 0, [(0, 1, "LOC"), (a, b, "LOC")], [30, 14]
            )
            self.assertEqual(joins, {Span(0, 0, b): (-14, 1, 0, 0, b)})
        for gap in (
            "",
            "in",
            " in",
            "in ",
            " within ",
            " in the ",
            " i, ",
            " \u0131n ",
        ):
            query = "A" + gap + "B"
            _, joins = location_proposals(
                query, 0, [(0, 1, "LOC"), (len(query) - 1, len(query), "LOC")], [30, 14]
            )
            self.assertFalse(joins, gap)

    def test_join_cannot_chain_cross_people_or_repair_overlaps(self):
        query = "A in B in C"
        pairs = [(0, 1, "LOC"), (5, 6, "LOC"), (10, 11, "LOC")]
        _, joins = location_proposals(query, 0, pairs, [11, 8, 6])
        self.assertEqual(set(joins), {Span(0, 0, 6), Span(0, 5, 11)})
        _, joins = location_proposals(
            "A in B", 0, [(0, 4, "LOC"), (2, 6, "LOC"), (0, 1, "PER")], [1, 2, 3]
        )
        self.assertFalse(joins)

    def test_duplicate_and_overlapping_outputs_match_a_raw_pair_oracle(self):
        rng = random.Random(857)
        text = "A in B i C"
        options = [
            (0, 1, "LOC"),
            (5, 6, "LOC"),
            (9, 10, "LOC"),
            (0, 6, "LOC"),
            (5, 10, "LOC"),
            (0, 1, "ORG"),
        ]
        for _ in range(128):
            raw = [(rng.choice(options), rng.randint(1, 3)) for _ in range(10)]
            originals, joins = location_proposals(
                text, 7, [s for s, _ in raw], [n for _, n in raw]
            )
            # Enumerate raw occurrence pairs before deduplication independently of the scorer.
            expected_originals, expected_joins = {}, {}
            for pos, ((a, b, k), bits) in enumerate(raw):
                if k == "LOC":
                    expected_originals.setdefault(Span(7, a, b), []).append(
                        (-bits, 0, 7, pos, 0)
                    )
            for ((a, b, first), x), ((c, d, last), y) in permutations(raw, 2):
                if first == last == "LOC" and (b, c) in {(1, 5), (6, 9)}:
                    expected_joins.setdefault(Span(7, a, d), []).append(
                        (-min(x, y), 1, 7, a, d)
                    )
            self.assertEqual(
                originals, {s: min(v) for s, v in expected_originals.items()}
            )
            self.assertEqual(joins, {s: min(v) for s, v in expected_joins.items()})

    def test_join_can_promote_duplicate_existing_native_interval_and_displace_hit(self):
        a = row("one", "A in B", ((0, 6, "place_name"),))
        b = row("two", "X", ((0, 1, "person"),))
        c = row("three", "Z", ((0, 1, "place_name"),))
        cases = (a, b, c)
        predictions = (
            record(a, [(0, 1, "LOC", 0.9), (5, 6, "LOC", 0.75), (0, 6, "LOC", 0.1)]),
            record(b, [(0, 1, "LOC", 0.7500000001)]),
            record(c, [(0, 1, "LOC", 0.6)]),
        )
        report = measure(
            cases,
            predictions,
            person_annotations=True,
            budget=4,
            training_spellings={"z"},
        )
        self.assertEqual(
            (
                report["joined_distinct"],
                report["joined_new_spans"],
                report["joined_ranked_entering_paid_queue"],
            ),
            (1, 0, 1),
        )
        self.assertEqual((report["paid"]["gained"], report["paid"]["lost"]), (1, 1))
        self.assertEqual(
            (report["paid"]["gained_unfamiliar"], report["paid"]["lost_unfamiliar"]),
            (1, 0),
        )
        for name in ("baseline", "candidate"):
            self.assertEqual(report["paid"][name]["suggestions"], 4)
            self.assertEqual(report["paid"][name]["touching_marked_person"], 1)
        # The float32-equal original in a later publisher row precedes the join.
        for budget in (0, 1, 2, 3, 19):
            paid = measure(cases, predictions, person_annotations=True, budget=budget)[
                "paid"
            ]
            self.assertEqual((paid["gained"], paid["lost"]), (0, 0))
            self.assertEqual(paid["baseline"]["suggestions"], min(budget, 5))

    def test_gold_opportunity_distinguishes_an_internal_connective_from_a_slot_prefix(
        self,
    ):
        for text, expected in (
            ("Hall\tIN\u2009Bath", "internal"),
            ("inn in i foo", "internal"),
            ("in Å", "edge_only"),
            ("Bath i", "edge_only"),
            ("I", "edge_only"),
            ("within Å", "absent"),
            ("A IN, B", "absent"),
            ("A in-between B", "absent"),
        ):
            self.assertEqual(gold_connective_position(text), expected)

    def test_query_overlap_counts_rows_and_distinct_texts_separately(self):
        train = [row("t1", "Pearl City"), row("t2", "Beta")]
        holdout = [
            row("h1", " PEARL  CITY "),
            row("h2", "pearl city"),
            row("h3", "Pearl-City"),
        ]
        overlap = query_overlap(train, holdout)
        self.assertEqual(overlap["test_unique_queries"], 2)
        self.assertEqual(overlap["test_repeat_rows_beyond_first"], 1)
        self.assertEqual(overlap["test_rows_seen_in_training"], 2)
        self.assertEqual(overlap["distinct_test_queries_seen_in_training"], 1)

    def test_unavailable_metrics_and_too_few_candidates(self):
        r = row("u", "Ø i Å", ((0, 5, "place_name"),))
        result = measure(
            (r,),
            (record(r, [(0, 1, "LOC", 1.0), (4, 5, "LOC", 0.5)]),),
            person_annotations=False,
        )
        self.assertEqual(
            (
                result["paid"]["baseline"]["suggestions"],
                result["paid"]["candidate"]["suggestions"],
            ),
            (2, 3),
        )
        self.assertIsNone(result["paid"]["candidate"]["touching_marked_person"])
        self.assertIsNone(result["marked_people"])
        self.assertIsNone(result["paid"]["gained_unfamiliar"])
        self.assertEqual(
            training_surfaces(
                [row("t", "Ø i Å", ((0, 5, "place_name"),), split="train")]
            ),
            {"ø i å"},
        )
        with self.assertRaises(ValueError):
            training_surfaces([r])

    def test_source_bound_rows_are_exhaustive_for_empty_and_nonempty_outputs(self):
        r = row("u", "A", ((0, 1, "place_name"),))
        blank = row("v", "B")
        native = [record(r, []), record(blank, [])]
        self.assertEqual(
            measure([r, blank], native, person_annotations=False)["marked_places"], 1
        )
        for rows, records in (
            ([r, blank], native[:1]),
            ([r, blank], list(reversed(native))),
            ([r, r], native),
        ):
            with self.assertRaises(ValueError):
                measure(rows, records, person_annotations=False)
        bad = deepcopy(native)
        bad[0]["source_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            measure([r, blank], bad, person_annotations=False)
        with self.assertRaises(ValueError):
            measure(
                [r], [record(r, [(0, 1, "unprompted", 1.0)])], person_annotations=False
            )

    def test_advance_requires_separate_full_cost_primary_gain_and_secondary_preservation(
        self,
    ):
        def panel(g, l, work):
            return {
                "paid": {
                    "baseline": {"suggestions": work},
                    "candidate": {"suggestions": 200},
                    "gained": g,
                    "lost": l,
                }
            }

        for primary, secondary, work, expected in (
            ((1, 0), (2, 2), 200, True),
            ((0, 0), (4, 0), 200, False),
            ((4, 0), (0, 1), 200, False),
            ((1, 0), (0, 0), 199, False),
        ):
            value = decision(
                {
                    "confirmation": panel(*primary, work),
                    "secondary": panel(*secondary, 200),
                }
            )
            self.assertEqual(value["advance_to_broader_testing"], expected)


class PublishedBoundaryComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((EVAL / "place-boundary-review.json").read_bytes())

    def test_public_chart_is_reproducible_and_puts_held_out_panels_first(self):
        chart = figure(self.report)
        self.assertEqual(
            chart, json.loads((EVAL / "place-boundary-review-paired.json").read_bytes())
        )
        self.assertEqual([r["observations"] for r in chart["rows"]], [1521, 893, 2033])
        for chart_row, key in zip(
            chart["rows"], ("confirmation", "secondary", "discovery"), strict=True
        ):
            comparison = self.report[key]["paid"]
            self.assertEqual(
                (chart_row["gained"], chart_row["lost"]),
                (comparison["gained"], comparison["lost"]),
            )

    def test_chart_reports_all_ranks_and_the_review_budget_for_each_source(self):
        chart = figure(self.report)
        self.assertEqual(
            chart["title"], "Joining place names adds no exact matches on either test"
        )
        for row, expected, opportunity in zip(
            chart["rows"],
            (
                "0 of 6 new spans exact · 0 in 200 reviews",
                "0 of 4 new spans exact · 0 in 200 reviews",
                "2 of 6 new spans exact · 1 in 200 reviews",
            ),
            ("5/812", "0/1,552", "4/209"),
            strict=True,
        ):
            self.assertIn(expected, row["role"])
            self.assertIn(
                f"{opportunity} marked slots contain the connective", row["role"]
            )

    def test_all_rank_gain_below_the_paid_cutoff_changes_the_title(self):
        example = deepcopy(self.report)
        pool = example["confirmation"]["pool"]
        pool["gained"] += 1
        pool["candidate"]["correct"] += 1
        pool["candidate"]["unmatched"] -= 1
        chart = figure(example)
        self.assertEqual(
            chart["title"], "Which exact location matches do joined spans add?"
        )
        self.assertIn(
            "1 of 6 new spans exact · 0 in 200 reviews", chart["rows"][0]["role"]
        )
        self.assertEqual(chart["rows"][0]["gained"], 0)

    def test_rejects_swapped_edition_changes_in_scope_or_producer_and_invalid_counts(
        self,
    ):
        cases = (
            (("confirmation", "native_evidence", "schema"), "wrong/v1"),
            (("confirmation", "native_evidence", "source", "sha256"), "0" * 64),
            (("confirmation", "training_source_sha256"), "0" * 64),
            (
                (
                    "discovery",
                    "native_evidence",
                    "confidence_proof",
                    "measured_confidence_sha256",
                ),
                "0" * 64,
            ),
            (
                ("secondary", "native_evidence", "backend", "prompts"),
                ["location", "person", "organization"],
            ),
            (("confirmation", "marked_people"), 0),
            (("confirmation", "paid", "candidate", "suggestions"), 0),
            (("secondary", "pool", "gained"), -1),
            (("secondary", "paid", "retained"), False),
        )
        for path, replacement in cases:
            with self.subTest(path=path):
                modified = deepcopy(self.report)
                cursor = modified
                for field in path[:-1]:
                    cursor = cursor[field]
                cursor[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    validate(modified)
        wrong = deepcopy(self.report)
        wrong["confirmation"], wrong["secondary"] = (
            wrong["secondary"],
            wrong["confirmation"],
        )
        with self.assertRaises(ValueError):
            validate(wrong)


if __name__ == "__main__":
    unittest.main()
