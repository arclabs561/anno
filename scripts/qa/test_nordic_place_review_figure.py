import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from nordic_place_review_figure import paired
from nordic_place_sources import source_metadata


def study(chosen=25):
    # Authored review queues exchange different gold identities at the same total yield.
    baseline = {
        "reviews": 6,
        "reviews_seen": 4,
        "reviews_unseen": 2,
        "correct": 3,
        "correct_seen": 2,
        "correct_unseen": 1,
    }
    mixed = {
        "reviews": 6,
        "reviews_seen": 2,
        "reviews_unseen": 4,
        "correct": 3,
        "correct_seen": 1,
        "correct_unseen": 2,
        "paired": {
            "retained_seen": 0,
            "gained_seen": 1,
            "lost_seen": 2,
            "retained_unseen": 1,
            "gained_unseen": 1,
            "lost_unseen": 0,
        },
    }
    panels = {}
    for locale, split, role in (
        ("nb-NO", "validation", "selection"),
        ("da-DK", "test", "transfer-test"),
        ("sv-SE", "test", "transfer-test"),
    ):
        source = source_metadata(locale, split)
        panels[f"{locale}-{split}"] = {
            "locale": locale,
            "split": split,
            "role": role,
            "rows": source["rows"],
            "source": source,
            "budget": 200,
            "reference": {
                "marked_places": 9,
                "marked_places_seen": 5,
                "marked_places_unseen": 4,
            },
            "baseline": deepcopy(baseline),
            "selected": deepcopy(mixed if chosen is not None else baseline),
            "diagnostic": deepcopy(mixed),
            "quotas": {"25": deepcopy(mixed)},
        }
    return {
        "schema": "anno.nordic-place-review/v1",
        "selection": {"selected_quota": chosen, "diagnostic_quota": 25},
        "panels": panels,
    }


class NordicReviewFigureTests(unittest.TestCase):
    def test_native_chart_preserves_selected_workload_and_identity_changes(self):
        result = paired(study())
        self.assertEqual(result["schema"], "anno.paired/v1")
        self.assertEqual(len(result["rows"]), 6)
        self.assertIn("Mix chosen on Norwegian validation", result["candidate"])
        unfamiliar, familiar, *other = result["rows"]
        self.assertEqual(unfamiliar["label"], "Danish · unfamiliar spellings")
        self.assertEqual(unfamiliar["role"], "Parallel test · 4 marked place slots")
        self.assertEqual(unfamiliar["observations"], 2_974)
        self.assertEqual(unfamiliar["baseline"], {"correct": 1, "unmatched": 1})
        self.assertEqual(unfamiliar["candidate"], {"correct": 2, "unmatched": 2})
        self.assertEqual((unfamiliar["gained"], unfamiliar["lost"]), (1, 0))
        self.assertEqual((familiar["gained"], familiar["lost"]), (1, 2))
        self.assertIn("Quota selection", other[-1]["role"])
        self.assertEqual(other[-1]["observations"], 2_033)

    def test_kept_neural_queue_shows_rejected_mixed_alternative(self):
        result = paired(study(None))
        self.assertIn("Mix rejected on Norwegian validation", result["candidate"])
        self.assertIn("25", result["candidate"])
        self.assertEqual(result["rows"][0]["gained"], 1)

    def test_overview_links_only_the_two_held_out_locales_to_the_measured_lanes(self):
        result = paired(study())
        overview = result["overview"]
        self.assertEqual(overview["title"], "Held-out tests · 2,974 shared prompts")
        self.assertEqual(overview["columns"], ["All marked places", "Unfamiliar places"])
        self.assertEqual([r["label"] for r in overview["rows"]], ["Danish", "Swedish"])
        for row in overview["rows"]:
            unfamiliar = f"{row['label']} · unfamiliar spellings"
            familiar = f"{row['label']} · familiar spellings"
            self.assertEqual(
                row["cells"],
                [
                    {"cohorts": [unfamiliar, familiar], "reference": 9},
                    {"cohorts": [unfamiliar], "reference": 4},
                ],
            )

    def test_candidate_must_be_the_same_frozen_policy_in_every_locale(self):
        for field in ("selected", "diagnostic"):
            with self.subTest(field=field):
                data = study()
                data["panels"]["da-DK-test"][field]["correct"] = 0
                with self.assertRaisesRegex(ValueError, "frozen rule"):
                    paired(data)
        data = study()
        data["selection"]["selected_quota"] = 50
        with self.assertRaisesRegex(ValueError, "quotas disagree"):
            paired(data)

    def test_matching_net_change_cannot_hide_invalid_gold_or_lane_workloads(self):
        for field, value, msg in (
            ("correct_seen", 0, "counts disagree"),
            ("reviews_unseen", 7, "counts disagree"),
            ("reviews_seen", True, "Invalid count"),
            ("lost_seen", 1, "hits disagree"),
        ):
            with self.subTest(field=field):
                data = study()
                panel = data["panels"]["sv-SE-test"]
                for obj in (
                    panel["quotas"]["25"],
                    panel["diagnostic"],
                    panel["selected"],
                ):
                    if field.startswith("lost"):
                        obj["paired"][field] = value
                    else:
                        obj[field] = value
                with self.assertRaisesRegex(ValueError, msg):
                    paired(data)
        data = study()
        panel = data["panels"]["da-DK-test"]
        panel["reference"].update(marked_places=6, marked_places_unseen=1)
        with self.assertRaisesRegex(ValueError, "exceed marked"):
            paired(data)

    def test_neural_prefix_cannot_swap_unfamiliar_hits_or_gain_more_than_extra_reviews(
        self,
    ):
        for queue_counts, paired_counts in (
            ({}, {"retained_unseen": 0, "gained_unseen": 2, "lost_unseen": 1}),
            ({"reviews_seen": 4, "reviews_unseen": 2}, {}),
            (
                {
                    "reviews_seen": 3,
                    "reviews_unseen": 3,
                    "correct": 4,
                    "correct_unseen": 3,
                },
                {"gained_unseen": 2},
            ),
        ):
            with self.subTest(queue=queue_counts, pairs=paired_counts):
                data = study()
                panel = data["panels"]["sv-SE-test"]
                for arm in (
                    panel["quotas"]["25"],
                    panel["diagnostic"],
                    panel["selected"],
                ):
                    arm.update(queue_counts)
                    arm["paired"].update(paired_counts)
                with self.assertRaisesRegex(ValueError, "change in reviews"):
                    paired(data)

    def test_wrong_phase_and_over_budget_are_rejected(self):
        data = study()
        data["panels"]["nb-NO-validation"]["role"] = "transfer-test"
        with self.assertRaisesRegex(ValueError, "Wrong cohort"):
            paired(data)
        data = study()
        data["panels"]["da-DK-test"]["baseline"].update(reviews=201, reviews_seen=199)
        with self.assertRaisesRegex(ValueError, "exceed the budget"):
            paired(data)

    def test_parallel_claim_requires_complete_aligned_publisher_splits(self):
        for deplete in (False, True):
            with self.subTest(deplete=deplete):
                data = study()
                panel = data["panels"]["sv-SE-test"]
                if deplete:
                    panel["rows"] -= 1
                else:
                    panel["source"]["ordered_publisher_ids_sha256"] = "0" * 64
                with self.assertRaisesRegex(
                    ValueError, "complete pinned publisher split"
                ):
                    paired(data)

    def test_cli_exports_portable_report_without_overwriting_its_input(self):
        script = Path(__file__).with_name("nordic_place_review_figure.py")
        with tempfile.TemporaryDirectory() as work:
            source, out = (Path(work) / name for name in ("source.json", "paired.json"))
            source.write_text(json.dumps(study()), encoding="utf-8")
            raw = source.read_bytes()
            cmd = [sys.executable, str(script), "--input", str(source), "--output"]
            subprocess.run([*cmd, str(out)], check=True)
            self.assertEqual(json.loads(out.read_bytes()), paired(study()))
            alias = Path(work) / "alias.json"
            alias.hardlink_to(source)
            for invalid_path in (source, alias):
                invalid = subprocess.run(
                    [*cmd, str(invalid_path)], capture_output=True, check=False
                )
                self.assertNotEqual(invalid.returncode, 0)
                self.assertEqual(source.read_bytes(), raw)
