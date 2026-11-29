"""Training boundaries, ranking, review allocation and paired credit on tiny fixtures."""

import hashlib
import json
import unittest
from collections.abc import MutableMapping
from dataclasses import replace
from itertools import combinations

import norwegian_massive_source as massive
import place_review_mix as mix
from norwegian_place_review_budget import score_budget
from norwegian_review_transfer import SourceRow
from test_norwegian_place_review_budget import record


def row(identity, text, spans=(), split="validation"):
    return SourceRow(massive.COHORT, split, identity, text, (), tuple(spans))


def span_hash(*identities):
    digest = hashlib.sha256()
    for identity in identities:
        line = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
        digest.update((line + "\n").encode())
    return digest.hexdigest()


class TrainingPlacesTest(unittest.TestCase):
    def test_all_marked_spellings_survive_strict_majority_and_person_veto(self):
        training = mix.fit_training(
            [
                row("t1", "al AL", [(0, 2, "place_name"), (3, 5, "person")], "train"),
                row("t2", "by! by", [(0, 2, "place_name")], "train"),
                row("t3", "xør", [(1, 2, "place_name")], "train"),
                row("t4", "ny ø", [(0, 4, "place_name")], "train"),
                row("t5", "ny", [(0, 2, "place_name")], "train"),
                row("t6", "NY", [(0, 2, "place_name")], "train"),
                row("t7", "İ β", [(0, 1, "place_name"), (2, 3, "place_name")], "train"),
            ]
        )
        self.assertEqual(training.rows, 7)
        self.assertNotIsInstance(training.majority, MutableMapping)
        self.assertEqual(training.seen, {"al", "by", "ø", "ny ø", "ny", "i\u0307", "β"})
        # Both the long and nested short candidate occur in t4. The lowercase
        # expansion in t7 must not move the following beta's character bounds.
        self.assertEqual(
            training.majority,
            {"ny ø": (1, 1), "ny": (2, 3), "i\u0307": (1, 1), "β": (1, 1)},
        )

    def test_training_never_accepts_a_second_cohort_split_or_repeated_row(self):
        train = row("1", "a", [(0, 1, "place_name")], "train")
        for bad in (
            [],
            [train, train],
            [row("2", "b")],
            [train, replace(train, cohort="other", identity="2")],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mix.fit_training(bad)


class RankTest(unittest.TestCase):
    def test_neural_deduplicates_at_best_binary32_score_then_earliest_native_position(
        self,
    ):
        training = mix.fit_training([row("t", "ø", [(0, 1, "place_name")], "train")])
        early = row("z", "İ ø å")
        late = row("a", "å")
        guesses = [
            (0, 1, "LOC", 0.1),
            (2, 3, "LOC", 0.95),
            (0, 1, "LOC", 0.949999988079071),
            (4, 5, "LOC", 0.950000001),
            (0, 1, "LOC", 0.95),
            (0, 1, "PER", 0.99),
        ]
        records = [record(early, guesses), record(late, [(0, 1, "LOC", 0.95)])]
        dictionary = [[(2, 3, "LOC"), (2, 3, "LOC")], []]
        receipt = mix.evaluate_split(
            [early, late], records, dictionary, training, budget=2, quotas=(0, 2)
        )
        ranks = receipt["candidate_rank_hashes"]
        self.assertEqual(
            ranks["neural"],
            span_hash(("z", 2, 3), ("z", 0, 1), ("z", 4, 5), ("a", 0, 1)),
        )
        self.assertEqual(ranks["dictionary"], span_hash(("z", 2, 3)))
        self.assertEqual(ranks["familiar_fused"], ranks["dictionary"])
        self.assertEqual(
            ranks["unseen"], span_hash(("z", 0, 1), ("z", 4, 5), ("a", 0, 1))
        )
        self.assertEqual(
            receipt["baseline"]["ordered_selection_sha256"],
            span_hash(("z", 2, 3), ("z", 0, 1)),
        )
        candidates = receipt["candidates"]
        self.assertEqual((candidates["both"], candidates["union"]), (1, 4))
        self.assertEqual(candidates["neural_duplicate_locations"], 2)
        self.assertEqual(candidates["dictionary_duplicate_locations"], 1)
        self.assertEqual(candidates["native_scores"], 7)
        previous = score_budget(
            [early, late], records, "massive", "validation", training.seen
        )
        for current, old in (
            ("source", "source"),
            ("gold", "gold"),
            ("neural", "output"),
            ("confidence", "confidence"),
        ):
            self.assertEqual(
                receipt[f"ordered_{current}_sha256"], previous[f"ordered_{old}_sha256"]
            )

        # Swapping lower-ranked suggestions matters for reproducibility even
        # when a replay buys the exact same top two intervals.
        records[1] = record(late, [(0, 1, "LOC", 0.94)])
        records[0] = record(
            early, [(*guess[:3], 0.93) if guess[0] == 4 else guess for guess in guesses]
        )
        changed = mix.evaluate_split(
            [early, late], records, dictionary, training, budget=2, quotas=()
        )
        self.assertEqual(changed["baseline"], receipt["baseline"])
        self.assertNotEqual(changed["candidate_rank_hashes"]["neural"], ranks["neural"])

    def test_full_source_ranks_precede_familiar_filter_and_missing_vote_is_zero(self):
        a, b, u, v, both = [mix.Span(index, 0, 1) for index in range(5)]
        neural = {u: (9, 0), v: (8, 0), a: (7, 0), both: (6, 0)}
        ranking = mix._rank(neural, {b: (3, 3), both: (1, 1)}, {a, b, both})
        self.assertEqual(ranking.neural, (u, v, a, both))
        self.assertEqual(ranking.unseen, (u, v))
        # b has dictionary rank 1. The two unfamiliar suggestions make a's
        # true neural rank 3, even though it is the first familiar neural hit.
        self.assertEqual(ranking.familiar, (both, b, a))

    def test_fused_ties_compare_publisher_row_and_interval_after_exact_score(self):
        early, late = mix.Span(0, 1, 4), mix.Span(0, 1, 6)
        ranking = mix._rank(
            {late: (8, 0), early: (7, 1)},
            {late: (1, 1), early: (2, 2)},
            {late, early},
        )
        self.assertEqual(ranking.neural, (late, early))
        self.assertEqual(ranking.dictionary, (early, late))
        self.assertEqual(ranking.familiar, (early, late))

    def test_nearby_fusion_crossovers_pin_sixty_and_one_based_ranks(self):
        leader = mix.Span(0, 0, 1)
        first, second = mix.Span(500, 0, 1), mix.Span(501, 0, 1)
        neural_order = [
            leader,
            *(mix.Span(i, 0, 1) for i in range(1, 60)),
            first,
            second,
        ]
        neural = {span: (100 - i, 0) for i, span in enumerate(neural_order)}
        dictionary = dict.fromkeys(
            [*(mix.Span(i, 0, 1) for i in range(80, 141)), first, second],
            (1, 1),
        )
        ranked = mix._rank(neural, dictionary, set(dictionary) | {leader})
        # The pure neural leader scores 1/61. First scores 1/121 + 1/122
        # and second 1/122 + 1/123. Moving the rank origin or k by one
        # reverses one of these two inequalities.
        self.assertLess(ranked.familiar.index(first), ranked.familiar.index(leader))
        self.assertLess(ranked.familiar.index(leader), ranked.familiar.index(second))

    def test_dictionary_compares_exact_fractions_then_support_then_row_and_span(self):
        a, b, c, d, e = (mix.Span(0, index, index + 1) for index in range(5))
        huge = 2**60
        votes = {
            b: (2 * huge, 2 * huge + 3),
            a: (huge, huge + 1),
            e: (2, 3),
            c: (2, 3),
            d: (4, 6),
        }
        self.assertEqual(mix._rank({}, votes, set(votes)).dictionary, (a, b, d, c, e))


class AllocationTest(unittest.TestCase):
    def test_every_small_allocation_matches_exhaustive_subset_oracle(self):
        for unseen_count in range(4):
            unseen = tuple(mix.Span(0, i, i + 1) for i in range(unseen_count))
            for familiar_count in range(4):
                familiar = tuple(mix.Span(1, i, i + 1) for i in range(familiar_count))
                ordered = unseen + familiar
                lane_rank = {
                    s: rank
                    for lane in (unseen, familiar)
                    for rank, s in enumerate(lane)
                }
                queues = mix.RankedQueues(ordered, familiar, familiar, unseen)
                for budget in range(len(ordered) + 3):
                    subsets = list(combinations(ordered, min(budget, len(ordered))))
                    previous_unseen = set()
                    previous_familiar = set(familiar)
                    for quota in range(budget + 1):
                        expected = min(
                            subsets,
                            key=lambda group: (
                                abs(len(set(group).intersection(unseen)) - quota),
                                sum(lane_rank[s] for s in group),
                            ),
                        )
                        selected = queues.select(budget, quota)
                        self.assertEqual(
                            selected,
                            expected,
                            (unseen_count, familiar_count, budget, quota),
                        )
                        actual_unseen, actual_familiar = (
                            set(selected).intersection(unseen),
                            set(selected).intersection(familiar),
                        )
                        self.assertLessEqual(previous_unseen, actual_unseen)
                        self.assertLessEqual(actual_familiar, previous_familiar)
                        previous_unseen, previous_familiar = (
                            actual_unseen,
                            actual_familiar,
                        )

    def test_invalid_budget_and_quota_do_not_silently_slice(self):
        empty = mix.RankedQueues((), (), (), ())
        for budget, quota in (
            (-1, None),
            (False, 0),
            (0, True),
            (2, 3),
            (1, -1),
            (1, 0.5),
        ):
            with (
                self.subTest(budget=budget, quota=quota),
                self.assertRaises(ValueError),
            ):
                empty.select(budget, quota)  # ty: ignore[invalid-argument-type]


class PairedCreditTest(unittest.TestCase):
    def test_exact_gains_and_losses_identify_swapped_places_at_equal_cost(self):
        training = mix.fit_training(
            [row("t", "a c d", [(i, i + 1, "place_name") for i in (0, 2, 4)], "train")]
        )
        source = row(
            "one", "a b c d e", [(i, i + 1, "place_name") for i in (0, 2, 4, 6, 8)]
        )
        guesses = [
            (i, i + 1, "LOC", score)
            for i, score in ((0, 0.99), (2, 0.95), (4, 0.92), (8, 0.9))
        ]
        records = [record(source, guesses)]
        dictionary = [[(i, i + 1, "LOC") for i in (0, 4, 6)]]
        result = mix.evaluate_split(
            [source], records, dictionary, training, budget=3, quotas=(0, 2)
        )
        self.assertEqual(
            (
                result["reference"]["marked_places_seen"],
                result["reference"]["marked_places_unseen"],
            ),
            (3, 2),
        )
        self.assertEqual(result["candidates"]["union_exact"], 5)
        self.assertEqual(result["candidates"]["oracle_correct_at_budget"], 3)
        for name, seen, unseen in (
            ("neural", 2, 2),
            ("dictionary", 3, 0),
            ("both", 2, 0),
            ("union", 3, 2),
        ):
            pool = result["candidates"]
            self.assertEqual(
                (
                    pool[f"{name}_exact"],
                    pool[f"{name}_exact_seen"],
                    pool[f"{name}_exact_unseen"],
                ),
                (seen + unseen, seen, unseen),
            )
        novel = result["quotas"]["2"]
        self.assertEqual(
            (novel["reviews"], novel["reviews_seen"], novel["reviews_unseen"]),
            (3, 1, 2),
        )
        self.assertEqual((novel["correct_seen"], novel["correct_unseen"]), (1, 2))
        self.assertEqual(
            novel["paired"],
            {
                "retained_seen": 1,
                "retained_unseen": 1,
                "gained_seen": 0,
                "gained_unseen": 1,
                "lost_seen": 1,
                "lost_unseen": 0,
            },
        )
        familiar = result["quotas"]["0"]
        self.assertEqual(
            familiar["paired"],
            {
                "retained_seen": 2,
                "retained_unseen": 0,
                "gained_seen": 1,
                "gained_unseen": 0,
                "lost_seen": 0,
                "lost_unseen": 1,
            },
        )
        self.assertEqual(mix.choose_quota(result), 2)

        unmarked = mix.evaluate_split(
            [replace(source, spans=())],
            records,
            dictionary,
            training,
            budget=3,
            quotas=(0, 2),
        )
        self.assertEqual(
            unmarked["candidate_rank_hashes"], result["candidate_rank_hashes"]
        )
        for q in ("0", "2"):
            self.assertEqual(
                unmarked["quotas"][q]["ordered_selection_sha256"],
                result["quotas"][q]["ordered_selection_sha256"],
            )
            self.assertEqual(unmarked["quotas"][q]["correct"], 0)
        self.assertNotEqual(
            unmarked["ordered_gold_sha256"], result["ordered_gold_sha256"]
        )

    def test_crossing_proposals_charge_separate_reviews_and_people_have_distinct_denominators(
        self,
    ):
        training = mix.fit_training([row("train", "none", (), "train")])
        source = row("id", "😀 Jo Al", [(2, 4, "person"), (5, 7, "person")])
        guesses = [
            (0, 2, "LOC", 0.9),
            (1, 6, "LOC", 0.8),
            (2, 4, "LOC", 0.7),
            (3, 7, "LOC", 0.6),
            (2, 4, "PER", 1.0),
        ]
        result = mix.evaluate_split(
            [source],
            [record(source, guesses)],
            [[]],
            training,
            budget=20,
            quotas=(0, 20),
        )
        self.assertEqual(result["reference"]["rows_without_marked_place"], 1)
        for queue in (result["baseline"], *result["quotas"].values()):
            self.assertEqual(
                (
                    queue["reviews"],
                    queue["correct"],
                    queue["reviews_on_rows_without_place"],
                ),
                (4, 0, 4),
            )
            self.assertEqual(
                (queue["loc_suggestions_touching_person"], queue["people_touched"]),
                (3, 2),
            )

    def test_rejects_misaligned_duplicate_or_ineligible_observations(self):
        training = mix.fit_training([row("t", "a", [(0, 1, "place_name")], "train")])
        source = row("one", "a x")
        valid = record(source, [])
        for rows, records, dictionary in (
            ([], [], []),
            ([source], [], [[]]),
            ([source], [valid], []),
            ([source], [valid], [[], []]),
            ([source, source], [valid, valid], [[], []]),
            ([replace(source, cohort="other")], [valid], [[]]),
            ([source], [{**valid, "source_sha256": "different"}], [[]]),
            ([source], [record(source, [(2, 3, "PER", float("nan"))])], [[]]),
            ([source], [valid], [[(2, 3, "LOC")]]),
            ([source], [valid], [[(0, 1, "PER")]]),
            ([source], [valid], [[(0, 4, "LOC")]]),
            (
                [replace(source, spans=((0, 1, "person"), (0, 1, "place_name")))],
                [valid],
                [[]],
            ),
        ):
            with (
                self.subTest(rows=len(rows), records=records, dictionary=dictionary),
                self.assertRaises(ValueError),
            ):
                mix.evaluate_split(rows, records, dictionary, training)
        for quotas in ((0, 0), (25, 201), (False,)):
            with self.subTest(quotas=quotas), self.assertRaises(ValueError):
                mix.evaluate_split([source], [valid], [[]], training, quotas=quotas)


class ValidationChoiceTest(unittest.TestCase):
    def test_baseline_floor_and_stable_tiebreaks_are_enforced(self):
        def choose(alternatives, split="validation"):
            return mix.choose_quota(
                {
                    "split": split,
                    "baseline": {"correct": 20, "correct_unseen": 5},
                    "quotas": {
                        str(q): {"correct": total, "correct_unseen": unseen}
                        for q, total, unseen in alternatives
                    },
                }
            )

        self.assertIsNone(choose([(50, 19, 18), (25, 20, 5), (0, 21, 4)]))
        self.assertEqual(choose([(75, 21, 5), (50, 21, 5), (0, 20, 5)]), 50)
        self.assertEqual(choose([(75, 25, 5), (50, 20, 6), (0, 19, 19)]), 50)
        self.assertEqual(choose([(0, 20, 6), (25, 22, 6)]), 25)
        with self.assertRaisesRegex(ValueError, "validation"):
            choose([], split="test")
