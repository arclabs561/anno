"""Check review denominators, missing rates and the narrow publication layout."""

import importlib.util
import sys
import unittest
from pathlib import Path


def queue(places, total):
    return {
        "suggestions": total,
        "exact_place": places,
        "exact_person": 0,
        "other_exact": 0,
        "partial": 0,
        "unmarked": total - places,
    }


def panel(name, reference, split, flagged, unflagged):
    return {
        "cohort": name,
        "reference": reference,
        "split": split,
        "queues": {"flagged": queue(*flagged), "unflagged": queue(*unflagged)},
    }


@unittest.skipUnless(
    importlib.util.find_spec("matplotlib"), "figure requires Matplotlib"
)
class ReviewTransferFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            import plot_norwegian_review_transfer
        finally:
            sys.path.pop(0)
        cls.plot = plot_norwegian_review_transfer

    def test_missing_queues_draw_no_point_and_complete_external_panels_are_shown(self):
        receipt = {
            "schema": "anno.norwegian-review-transfer/v1",
            "backend": "heuristic",
            "cue_tokens": ["fra", "i"],
            "panels": [
                panel("Training", "gold", "train", (9, 10), (0, 10)),
                panel("WikiANN no", "silver", "test", (20, 80), (0, 48)),
                panel("MASSIVE nb-NO", "slots", "test", (0, 0), (0, 0)),
                panel("NorSynthClinical-PHI", "clinical", "external", (4, 5), (0, 0)),
            ],
        }
        figure = self.plot.draw(receipt)
        self.addCleanup(self.plot.plt.close, figure)
        axis = figure.axes[0]
        captions = [text.get_text() for text in axis.texts]
        self.assertNotIn("Training", captions)
        self.assertIn("20 / 80", captions)
        self.assertIn("Gap +25.0 pp", captions)
        self.assertEqual(captions.count("no suggestions"), 3)
        self.assertEqual(captions.count("Gap unavailable"), 2)
        self.assertEqual(captions.count("0.0%"), 1)
        self.assertEqual(
            {line.get_label() for line in axis.lines},
            {
                "WikiANN no flagged",
                "WikiANN no unflagged",
                "NorSynthClinical-PHI flagged",
            },
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        margin = figure.bbox.width * 0.018
        for text in axis.texts:
            with self.subTest(label=text.get_text()):
                bounds = text.get_window_extent(renderer)
                self.assertGreaterEqual(bounds.x0, margin)
                self.assertLessEqual(bounds.x1, figure.bbox.width - margin)
                self.assertGreaterEqual(bounds.y0, margin)
                self.assertLessEqual(bounds.y1, figure.bbox.height - margin)

    def test_queue_partition_and_cohort_identity_are_checked(self):
        row = panel("Sample", "gold", "test", (1, 3), (2, 4))
        receipt = {
            "schema": "anno.norwegian-review-transfer/v1",
            "backend": "heuristic",
            "cue_tokens": ["fra", "i"],
            "panels": [row, row],
        }
        with self.assertRaisesRegex(ValueError, "Duplicate evaluation cohort"):
            self.plot.evaluation_groups(receipt)
        receipt["panels"] = [row]
        row["queues"]["flagged"]["partial"] = 1
        with self.assertRaisesRegex(ValueError, "outcomes do not reconcile"):
            self.plot.evaluation_groups(receipt)
        receipt["cue_tokens"].append("frå")
        with self.assertRaisesRegex(ValueError, "heuristic study"):
            self.plot.evaluation_groups(receipt)


if __name__ == "__main__":
    unittest.main()
