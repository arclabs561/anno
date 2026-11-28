"""Check which suggestions enter a transfer queue and which holdout rows remain distinct."""

import json
import re
import unittest

from norwegian_review_transfer import (
    ARMS,
    EVAL,
    OUTCOMES,
    SourceRow,
    normalized_key,
    novelty,
    observe,
    read_prediction,
    sha,
)


def example(text, spans=(), *, cohort="independent", split="test", identity="one"):
    tokens = tuple(t.span() for t in re.finditer(r"\w+|[^\w\s]", text))
    return SourceRow(cohort, split, identity, text, tokens, tuple(spans))


class TransferTest(unittest.TestCase):
    def test_cue_requires_previous_literal_and_keeps_unassessed_outcomes(self):
        row = example(
            "I Øv fra, Li frá Tu fra Bo i Al",
            [(2, 4, "where"), (10, 12, "who"), (24, 26, "who")],
        )
        t = row.text.index("Bo")
        places, people = {"where"}, {"who"}
        typed = [
            (2, 4, "PER"),
            (2, 4, "PER"),
            (10, 12, "PER"),
            (14, 15, "PER"),
            (t, t + 2, "PER"),
            (t + 1, t + 2, "PER"),
            (29, 31, "PER"),
        ]
        m = observe(row, typed, places, people)
        self.assertEqual(m["queues"]["flagged"]["suggestions"], 4)
        self.assertEqual(m["queues"]["flagged"]["exact_place"], 2)
        self.assertEqual(m["queues"]["flagged"]["exact_person"], 1)
        self.assertEqual(m["queues"]["flagged"]["unmarked"], 1)
        self.assertEqual(m["queues"]["unflagged"]["suggestions"], 3)
        self.assertEqual(m["queues"]["unflagged"]["partial"], 1)
        self.assertEqual(m["marked_places_after_cue_output_as_PER"], 1)
        no_predictions = observe(row, [], places, people)
        self.assertEqual(no_predictions["marked_places_after_cue"], 1)
        self.assertTrue(
            all(q["suggestions"] == 0 for q in no_predictions["queues"].values())
        )

    def test_normalized_holdouts_exclude_discovery_other_splits_and_repeats(self):
        self.assertEqual(normalized_key("Å!  B"), normalized_key("A\u030a ! b"))
        texts = [
            ("NorNE Bokmål", "test", "Nord!"),
            ("a", "train", "tidlig"),
            ("b", "test", "nord !"),
            ("c", "test", "Tidlig"),
            ("c", "test", "ny"),
            ("c", "test", "NY"),
            ("b", "test", "felles"),
            ("c", "external", "Felles"),
        ]
        rows = [
            example(t, cohort=c, split=s, identity=str(i))
            for i, (c, s, t) in enumerate(texts)
        ]
        self.assertEqual(
            novelty(rows),
            {
                "2": "in_NorNE_or_a_non_test_split",
                "3": "in_NorNE_or_a_non_test_split",
                "4": "retained",
                "5": "repeat_within_test",
                "6": "in_another_external_test_cohort",
                "7": "in_another_external_test_cohort",
            },
        )

    def test_check_actual_producer_text_and_unicode_extent(self):
        row = example("ø A")
        result = {
            "id": "one",
            "model": "heuristic",
            "runtime_model": "heuristic",
            "text_length": 3,
            "source_sha256": sha(row.text.encode()),
            "entity_count": 1,
            "entities": [{"start": 2, "end": 3, "text": "A", "type": "PER"}],
        }
        self.assertEqual(read_prediction(row, result), [(2, 3, "PER")])
        with self.assertRaisesRegex(ValueError, "observed backend"):
            read_prediction(row, {**result, "runtime_model": "other"})
        with self.assertRaisesRegex(ValueError, "Unicode bounds"):
            read_prediction(
                row, {**result, "entities": [{**result["entities"][0], "end": 4}]}
            )

    def test_every_published_split_and_union_is_accounted_for(self):
        receipt = json.loads((EVAL / "norwegian-review-transfer.json").read_bytes())
        self.assertEqual(receipt["cue_tokens"], ["fra", "i"])
        by_cohort = {}
        for panel in receipt["panels"]:
            by_cohort[panel["cohort"]] = (
                by_cohort.get(panel["cohort"], 0) + panel["rows"]
            )
            for data in [
                panel,
                *([panel["unseen_distinct"]] if "novelty_counts" in panel else []),
            ]:
                for arm in ARMS:
                    q = data["queues"][arm]
                    self.assertEqual(q["suggestions"], sum(q[k] for k in OUTCOMES))
                self.assertLessEqual(
                    data["marked_places_after_cue_output_as_PER"],
                    data["marked_places_after_cue"],
                )
            if "novelty_counts" in panel:
                self.assertEqual(sum(panel["novelty_counts"].values()), panel["rows"])
                self.assertEqual(
                    panel["novelty_counts"].get("retained", 0),
                    panel["unseen_distinct"]["rows"],
                )
        self.assertEqual(
            by_cohort,
            {
                "MASSIVE nb-NO": 16521,
                "WikiANN no": 40000,
                "WikiANN nn": 22000,
                "NorSynthClinical-PHI": 486,
                "NorNE Bokmål": 20045,
                "NorNE Nynorsk": 17575,
            },
        )
