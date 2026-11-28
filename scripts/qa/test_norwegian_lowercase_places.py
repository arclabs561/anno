"""Exercise the boundary between native predictions, source records and aggregate reporting."""

import json
import unittest
from unittest.mock import patch

from english_ner_source_replay import canonical, sha
from norwegian_lowercase_places import augmented, measure, read_native
from norwegian_review_transfer import SourceRow


class NativeDictionaryTest(unittest.TestCase):
    def setUp(self):
        self.row = SourceRow(
            "MASSIVE nb-NO",
            "test",
            "example",
            "🙂 øst by",
            ((0, 1), (2, 5), (6, 8)),
            ((2, 8, "place_name"),),
        )

    def test_native_result_requires_correct_source_runtime_and_unicode_slices(self):
        output = {
            "id": self.row.identity,
            "source_sha256": sha(self.row.text.encode()),
            "baseline_model": "heuristic",
            "lexicon_model": "lexicon",
            "baseline": [],
            "lexicon": [{"type": "LOC", "start": 2, "end": 8, "text": "øst by"}],
        }
        self.assertEqual(read_native(self.row, output), ([], [(2, 8, "LOC")]))
        for change in (
            {"id": "another"},
            {"source_sha256": "wrong"},
            {"baseline_model": "fallback"},
            {"lexicon": [dict(output["lexicon"][0], start=True)]},
            {"lexicon": [dict(output["lexicon"][0], type="PER")]},
            {"lexicon": [dict(output["lexicon"][0], end=7)]},
            {"lexicon": output["lexicon"] * 2},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_native(self.row, output | change)

    def test_review_union_keeps_conflicting_person_and_counts_existing_location_once(
        self,
    ):
        base = [(2, 5, "LOC"), (6, 8, "PER")]
        lex = [(2, 5, "LOC"), (6, 8, "LOC")]
        self.assertEqual(augmented(base, lex), [*base, (6, 8, "LOC")])

    def test_aggregate_checks_old_heuristic_and_pairs_exact_identities(self):
        row = self.row
        before, after = [(2, 5, "LOC")], [(2, 8, "LOC")]
        entries = {"raw": {"øst", "øst by"}}
        expected = {
            (row.cohort, row.split): {
                "rows": 1,
                "marked_places": 1,
                "marked_people": 0,
                "ordered_source_annotations_and_predictions_sha256": sha(
                    canonical([row.identity, sha(row.text.encode()), row.spans, []])
                    + b"\n"
                ),
            }
        }

        def run(binary, _entries, rows):
            return (([], before if binary == "old" else after) for _ in rows)

        with patch("norwegian_lowercase_places.native_outputs", side_effect=run):
            panels = measure([row], entries, {"øst"}, "fixed", "old", expected)
            full = next(p for p in panels if p["group"] == "full")
            self.assertEqual(full["policies"]["raw"]["place_exact_unseen"], 1)
            self.assertEqual(full["prior_to_fixed_raw_lexicon"]["place_gained"], 1)
            self.assertEqual(full["prior_to_fixed_raw_lexicon"]["changed_rows"], 1)
            self.assertNotIn(row.text, json.dumps(panels, ensure_ascii=False))
            expected[row.cohort, row.split][
                "ordered_source_annotations_and_predictions_sha256"
            ] = "wrong"
            with self.assertRaisesRegex(ValueError, "differ"):
                measure([row], entries, set(), "fixed", "old", expected)
