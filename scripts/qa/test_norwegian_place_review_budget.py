"""Regression checks for confidence ranking, review effort and exact reference coverage."""

import unittest

import norwegian_nuner_places as stock
import norwegian_place_review_budget as budget
from norwegian_review_transfer import SourceRow
from test_norwegian_nuner_places import observation


def row(identity, text, spans):
    return SourceRow(stock.massive.COHORT, "test", identity, text, (), tuple(spans))


def record(case, guesses):
    result = observation(case, [guess[:3] for guess in guesses])
    for entity, guess in zip(result["entities"], guesses, strict=True):
        entity["confidence"] = guess[3]
    return result


def replay(cases, results, training=()):
    return budget.score_budget(cases, results, "massive", "test", set(training))


class ReviewBudgetTest(unittest.TestCase):
    def test_equal_float32_cutoff_spellings_include_threshold_and_exclude_neighbor(
        self,
    ):
        case = row("1", "å b", [(0, 1, "place_name"), (2, 3, "person")])
        guesses = [
            (0, 1, "LOC", 0.9),
            (2, 3, "LOC", 0.8999999165534973),  # preceding float32
            (2, 3, "PER", 0.6),
            (0, 1, "ORG", 0.7),
        ]
        native = record(case, guesses)
        result = replay([case], [native], ["å"])
        native["entities"][0]["confidence"] = 0.8999999761581421
        self.assertEqual(result, replay([case], [native], ["å"]))
        self.assertEqual(
            result["selection"]["score_090_native_float32_bits"], 0x3F666666
        )
        queue = result["queues"]["score_090"]
        self.assertEqual(
            (queue["suggestions"], queue["correct_seen"], queue["people_exact_loc"]),
            (1, 1, 0),
        )
        self.assertEqual(
            (
                queue["correct_typed_people"],
                queue["per_suggestions"],
                queue["other_suggestions"],
            ),
            (1, 1, 1),
        )
        self.assertEqual(
            queue["uniform_expected_exact_suggestions"],
            {"numerator": 1, "denominator": 2},
        )
        full = stock.score([case], [native])
        for key in (
            "ordered_source_sha256",
            "ordered_gold_sha256",
            "ordered_output_sha256",
        ):
            self.assertEqual(result[key], full[key])

    def test_global_top_200_breaks_native_float32_ties_in_original_order(self):
        early = row("z", "z ø p", [(2, 3, "place_name"), (4, 5, "person")])
        later = row("a", "ny", [(0, 2, "place_name")])
        last = row("0", "p", [(0, 1, "person")])
        early_guesses = [(0, 1, "LOC", 0.95)] * 198 + [
            (2, 3, "LOC", 0.949999988079071),
            (4, 5, "LOC", 0.950000001),  # same float32 as the earlier place
            (4, 5, "PER", 0.62),
        ]
        results = [
            record(early, early_guesses),
            record(later, [(0, 2, "LOC", 0.99)]),
            record(last, [(0, 1, "LOC", 0.95)]),
        ]
        cases = [early, later, last]
        result = replay(cases, results, ["ø"])
        queue = result["queues"]["top_200"]
        self.assertEqual(
            (queue["suggestions"], queue["correct_seen"], queue["correct_unseen"]),
            (200, 1, 1),
        )
        self.assertEqual(
            (queue["loc_suggestions_touching_person"], queue["correct_typed_people"]),
            (0, 1),
        )
        expected = [
            record(early, early_guesses[:199] + early_guesses[-1:]),
            results[1],
            record(last, []),
        ]
        self.assertEqual(
            queue["ordered_output_sha256"],
            stock.score(cases, expected)["ordered_output_sha256"],
        )
        self.assertEqual(result["neural_calls"], 3)

    def test_uniform_comparator_counts_suggestions_including_duplicate_exact_hits(self):
        case = row("1", "ø x", [(0, 1, "place_name")])
        native = record(
            case, [(0, 1, "LOC", 0.95), (0, 1, "LOC", 0.94), (2, 3, "LOC", 0.51)]
        )
        queues = replay([case], [native])["queues"]
        self.assertEqual(queues["nuner"], queues["top_200"])
        self.assertEqual(
            (
                queues["score_090"]["correct"],
                queues["score_090"]["exact_place_suggestions"],
            ),
            (1, 2),
        )
        self.assertEqual(
            queues["score_090"]["uniform_expected_exact_suggestions"],
            {"numerator": 4, "denominator": 3},
        )

    def test_no_locations_has_zero_expected_review_yield(self):
        case = row("1", "ø", [(0, 1, "person")])
        queues = replay([case], [record(case, [(0, 1, "PER", 0.7)])])["queues"]
        for queue in queues.values():
            self.assertEqual(
                queue["uniform_expected_exact_suggestions"],
                {"numerator": 0, "denominator": 1},
            )
            self.assertEqual(
                (queue["suggestions"], queue["correct_typed_people"]), (0, 1)
            )

    def test_rejects_invalid_confidence_on_every_output_type_and_incomplete_rows(self):
        case = row("1", "ø", [])
        for invalid in (float("nan"), float("inf"), -0.1, 1.1, "0.7", True, None):
            with (
                self.subTest(value=invalid),
                self.assertRaisesRegex(ValueError, "finite"),
            ):
                replay([case], [record(case, [(0, 1, "PER", invalid)])])
        with self.assertRaises(ValueError):
            replay([case], [])
        with self.assertRaisesRegex(ValueError, "unique"):
            replay([case, case], [record(case, []), record(case, [])])
