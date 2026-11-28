"""Rebuild the full-test chart from its two public aggregate receipts."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import norwegian_lowercase_tradeoff as chart


class NorwegianTradeoffTest(unittest.TestCase):
    def setUp(self):
        self.native = json.loads(
            (chart.EVAL / "norwegian-lowercase-places.json").read_bytes()
        )
        self.neural = json.loads(
            (chart.EVAL / "norwegian-lowercase-neural.json").read_bytes()
        )
        (self.panel,) = [
            p
            for p in self.native["panels"]
            if (p["cohort"], p["split"], p["group"])
            == ("MASSIVE nb-NO", "test", "full")
        ]
        self.test = self.neural["splits"]["massive-test"]
        self.full = self.test["routing"]["groups"]["full"]
        self.budget = self.test["budget"]

    def test_cli_reproduces_the_chart_and_six_observed_queues(self):
        with TemporaryDirectory() as tmp:
            result = Path(tmp) / "chart.json"
            subprocess.run(
                [
                    sys.executable,
                    chart.__file__,
                    "--native",
                    chart.EVAL / "norwegian-lowercase-places.json",
                    "--neural",
                    chart.EVAL / "norwegian-lowercase-neural.json",
                    "--output",
                    result,
                ],
                check=True,
            )
            raw = result.read_bytes()
        self.assertEqual(
            raw, (chart.EVAL / "norwegian-lowercase-tradeoff.json").read_bytes()
        )
        report = json.loads(raw)
        self.assertEqual(
            (report["schema"], report["unit"], report["x_axis"]),
            ("anno.tradeoff/v1", "requests", "suggestions"),
        )
        (series,) = report["series"]
        self.assertEqual((series["observations"], series["gold"]), (2_974, 280))
        self.assertEqual(
            [
                (p["label"], p["correct"] + p["unmatched"], p["correct"])
                for p in series["points"]
            ],
            [
                ("Raw dictionary", 368, 211),
                ("Majority dictionary · 0 unseen", 202, 170),
                ("SSB municipalities", 118, 79),
                ("Stock NuNER", 634, 229),
                ("NuNER score ≥ 0.90", 298, 203),
                ("NuNER top 200 · 25 unseen", 200, 162),
            ],
        )

    def test_duplicate_outputs_consume_review_and_each_distinct_slot_scores_once(self):
        raw = self.panel["policies"]["raw"]
        raw.update(loc=4, loc_exact_place=3, place_exact=2)
        self.panel["private_extension"] = "unpublished text"
        report = chart.tradeoff(self.native, self.neural)
        self.assertNotIn("unpublished text", json.dumps(report))
        self.assertEqual(
            report["series"][0]["points"][0],
            {"label": "Raw dictionary", "correct": 2, "unmatched": 2},
        )

    def test_same_totals_do_not_establish_an_identical_replay(self):
        native_hash = self.panel["ordered_native_lexicon_outputs_sha256"]
        for record, field in (
            (native_hash, "majority"),
            (self.full, "ordered_source_sha256"),
            (self.budget, "ordered_gold_sha256"),
            (self.test["stock"]["splits"]["test"], "ordered_output_sha256"),
        ):
            with self.subTest(field=field):
                original = record[field]
                record[field] = "f" * 64
                with self.assertRaises(ValueError):
                    chart.tradeoff(self.native, self.neural)
                record[field] = original
        del native_hash["majority"]
        with self.assertRaisesRegex(ValueError, "majority predictions"):
            chart.tradeoff(self.native, self.neural)

    def test_rejects_invalid_denominators_queues_and_unseen_labels(self):
        top = self.budget["queues"]["top_200"]
        majority = self.panel["policies"]["majority"]
        for record, field, bad_value in (
            (self.panel, "rows", 2_973),
            (self.panel, "marked_places", 279),
            (self.panel, "marked_places_unseen", 0),
            (self.panel, "reference", "gold"),
            (majority, "loc", 201),
            (majority, "place_exact_unseen", 1),
            (self.panel["policies"]["raw"], "loc", True),
            (self.panel["policies"]["raw"], "place_exact", 281),
            (top, "suggestions", 201),
            (top, "correct_unseen", 26),
            (self.budget["queues"]["score_090"], "correct", 161),
        ):
            with self.subTest(field=field, value=bad_value):
                original = record[field]
                record[field] = bad_value
                with self.assertRaises(ValueError):
                    chart.tradeoff(self.native, self.neural)
                record[field] = original
        self.native["panels"].append(self.panel)
        with self.assertRaisesRegex(ValueError, "one full"):
            chart.tradeoff(self.native, self.neural)


if __name__ == "__main__":
    unittest.main()
