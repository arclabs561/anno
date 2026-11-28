"""Exercise the training denominator and distinguish suggestion workload from reference damage."""

import unittest

from lowercase_place_metrics import inventories, score_row, template_key
from norwegian_review_transfer import SourceRow


def example(text, spans=(), *, identity="one", split="train"):
    return SourceRow("MASSIVE nb-NO", split, identity, text, (), tuple(spans))


def score(row, baseline, trial, training=("ab",)):
    return score_row(row, baseline, trial, {"place_name"}, {"person"}, set(training))


class TrainPlacesTest(unittest.TestCase):
    def test_counts_every_nested_and_overlapping_occurrence_and_vetoes_people(self):
        rows = [
            example(
                "ab ab ab", [(0, 5, "place_name"), (6, 8, "place_name")], identity="1"
            ),
            example("xab ab2", identity="2"),
            example(
                "øby_øby", [(0, 3, "place_name"), (4, 7, "place_name")], identity="3"
            ),
            example("øby-øby", [(0, 3, "place_name")], identity="4"),
            example("bøby", identity="5"),
            example("tå", [(0, 2, "place_name")], identity="6"),
            example("tå", [(0, 2, "person")], identity="7"),
        ]
        policies, seen, meta = inventories(rows)
        self.assertEqual(seen, {"ab", "ab ab", "øby", "tå"})
        self.assertEqual(policies, {"raw": {"ab", "ab ab", "øby"}, "majority": {"øby"}})
        # Both overlapping occurrences of "ab ab" count; exactly one is the marked place.
        self.assertEqual(meta["tied_entries_with_occurrences"], 1)
        self.assertEqual(meta["person_vetoed_entries"], 1)
        self.assertEqual(
            (meta["raw_training_occurrences"], meta["raw_exact_training_occurrences"]),
            (9, 5),
        )
        self.assertEqual(
            (
                meta["majority_training_occurrences"],
                meta["majority_exact_training_occurrences"],
            ),
            (4, 3),
        )
        self.assertEqual(inventories(reversed(rows)), (policies, seen, meta))

    def test_fit_rejects_nontrain_or_ambiguous_inputs(self):
        with self.assertRaisesRegex(ValueError, "training rows"):
            inventories([example("øby", split="validation")])
        with self.assertRaisesRegex(ValueError, "Repeated training row"):
            inventories([example("øby"), example("annet")])
        with self.assertRaisesRegex(ValueError, "repeated reference"):
            inventories([example("øby", [(0, 3, "person"), (0, 3, "place_name")])])

    def test_template_matches_slot_replacements_without_confusing_literal_labels(self):
        a = example("I Øby!", [(2, 5, "place_name")])
        b = example("i havn !", [(2, 6, "place_name")])
        literal = example("i place_name !")
        self.assertEqual(template_key(a), template_key(b))
        self.assertNotEqual(template_key(a), template_key(literal))


class PlaceEffectsTest(unittest.TestCase):
    def test_workload_counts_duplicate_predictions_but_reference_matches_count_once(
        self,
    ):
        row = example(
            "ab person zx xyz ?",
            [
                (0, 2, "place_name"),
                (3, 9, "person"),
                (10, 12, "other"),
                (13, 16, "place_name"),
            ],
        )
        base = [(0, 2, "LOC"), (3, 9, "PER"), (3, 9, "PER"), (10, 12, "ORG")]
        trial = [
            (0, 2, "LOC"),
            (0, 2, "LOC"),
            (3, 9, "LOC"),
            (3, 9, "LOC"),
            (10, 12, "LOC"),
            (14, 15, "LOC"),
            (13, 16, "LOC"),
            (17, 18, "LOC"),
            (3, 9, "PER"),
        ]
        counts = score(row, base, trial)
        expected = {
            "base_outputs": 4,
            "base_other": 1,
            "base_per": 2,
            "base_person_exact": 1,
            "trial_outputs": 9,
            "trial_loc": 8,
            "trial_loc_exact_place": 3,
            "trial_place_exact": 2,
            "marked_places_seen": 1,
            "marked_places_unseen": 1,
            "place_gained_unseen": 1,
            "place_retained": 1,
            "added_loc": 7,
            "added_loc_exact_person": 2,
            "added_loc_exact_other": 1,
            "added_loc_partial": 1,
            "added_loc_unmarked": 1,
            "added_loc_touching_base_correct_person": 2,
            "new_loc_on_person": 1,
            "new_exact_loc_on_person": 1,
            "new_partial_only_loc_on_person": 0,
            "new_loc_on_retained_correct_person": 1,
            "person_lost": 0,
        }
        self.assertEqual({key: counts[key] for key in expected}, expected)

    def test_partial_location_can_harm_two_people_without_an_exact_type_confusion(self):
        row = example(
            "a b c", [(0, 1, "person"), (2, 3, "person"), (4, 5, "place_name")]
        )
        base = [(0, 1, "PER"), (4, 5, "LOC")]
        trial = [(0, 3, "LOC")]
        counts = score(row, base, trial)
        self.assertEqual(counts["place_lost"], 1)
        self.assertEqual(counts["person_lost"], 1)
        self.assertEqual(counts["new_loc_on_person"], 2)
        self.assertEqual(counts["new_exact_loc_on_person"], 0)
        self.assertEqual(counts["new_partial_only_loc_on_person"], 2)
        self.assertEqual(counts["new_loc_on_base_correct_person"], 1)
        self.assertEqual(counts["new_loc_on_retained_correct_person"], 0)
        self.assertEqual(counts["added_loc_touching_person"], 1)
        empty = score(row, [], trial)
        self.assertEqual(empty["person_lost"], 0)
        self.assertEqual(empty["new_loc_on_person"], 2)

    def test_switch_from_partial_to_exact_is_a_new_exact_person_conflict(self):
        row = example("øby", [(0, 3, "person")])
        counts = score(row, [(0, 1, "LOC")], [(0, 3, "LOC")])
        self.assertEqual(counts["new_loc_on_person"], 0)
        self.assertEqual(counts["new_exact_loc_on_person"], 1)
        with self.assertRaisesRegex(ValueError, "Unicode span"):
            score(row, [], [(0, 4, "LOC")])
