"""Check the validation-ordered spelling census and the rendered locale pairs."""

import csv
import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stderr
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
if importlib.util.find_spec("matplotlib") is None:
    raise unittest.SkipTest("The spelling census figure requires Matplotlib")
import plot_massive_place_familiarity as chart


def records():
    with (SCRIPTS.parent / "docs/eval/massive-place-familiarity.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


class MassiveFamiliarityFigureTests(unittest.TestCase):
    def test_each_locale_uses_its_own_marked_slots_and_validation_order(self):
        rows = records()
        data = chart.census(reversed(rows))
        by_code = {r.code: r for r in data.locales}
        self.assertEqual(len(by_code), 52)
        self.assertEqual(
            (data.source_rows, data.padding_rows, data.excluded_rows),
            (859_092, 31_235, 0),
        )
        self.assertEqual(by_code["de-DE"].validation.share, Fraction(46, 209))
        self.assertEqual(by_code["de-DE"].test.share, Fraction(67, 281))
        self.assertEqual(
            (data.locales[0].code, data.locales[-1].code), ("fa-IR", "tr-TR")
        )
        # Making every held-out estimate identical cannot change the published order.
        for row in rows:
            if row["split"] == "test":
                row.update(
                    unfamiliar_place_slots="0",
                    familiar_place_slots=row["marked_place_slots"],
                )
        self.assertEqual([r.code for r in chart.census(rows).locales], list(by_code))

    def test_rejects_duplicate_missing_or_mismatched_denominators(self):
        rows = records()
        for altered, message in (
            (rows + [dict(rows[0])], "duplicate"),
            (rows[:-1], "three complete splits"),
            ([{**rows[0], "familiar_place_slots": 1}, *rows[1:]], "denominator"),
            ([{**rows[0], "source_rows": 1}, *rows[1:]], "source inventory"),
            ([{**rows[0], "split": "dev"}, *rows[1:]], "locale and split"),
            ([{**rows[0], "extra_text": "fixture"}, *rows[1:]], "registered counts"),
            ([{**rows[0], "member_sha256": "fixture"}, *rows[1:]], "fingerprints"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                chart.census(altered)

    def test_downloadable_table_is_the_checked_aggregate(self):
        source = SCRIPTS.parent / "docs/eval/massive-place-familiarity.csv"
        with TemporaryDirectory() as directory:
            output = Path(directory) / "public"
            chart.main([str(source), str(output)])
            self.assertEqual(
                {p.suffix for p in output.iterdir()}, {".csv", ".png", ".svg"}
            )
            self.assertEqual((output / source.name).read_bytes(), source.read_bytes())
            duplicate = Path(directory) / "duplicate.csv"
            duplicate.write_bytes(
                source.read_bytes().replace(b"locale,split", b"locale,locale,split", 1)
            )
            rejected = Path(directory) / "rejected"
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                chart.main([str(duplicate), str(rejected)])
            self.assertFalse(rejected.exists())

    def test_every_locale_has_both_markers_and_its_labels_fit_the_page(self):
        data = chart.census(records())
        with chart.plt.rc_context({"font.family": "DejaVu Sans"}):
            fig = chart.draw(data)
            try:
                fig.canvas.draw()
                ax = fig.axes[0]
                self.assertEqual(
                    {line.get_gid() for line in ax.lines if line.get_gid()},
                    {
                        f"{split}-{locale}"
                        for split in ("validation", "test")
                        for locale in chart.LANGUAGES
                    },
                )
                self.assertIn("51/280 (18.2%) in Bengali", chart.caption(data)[0])
                self.assertIn("132/271 (48.7%) in Tamil", chart.caption(data)[0])
                renderer = fig.canvas.get_renderer()
                labels = [
                    (t.get_text(), t.get_window_extent(renderer)) for t in ax.texts
                ]
                for i, (label, area) in enumerate(labels):
                    with self.subTest(label=label):
                        self.assertLessEqual(area.x1, fig.bbox.x1)
                        self.assertGreaterEqual(area.x0, fig.bbox.x0)
                        self.assertGreaterEqual(area.y0, fig.bbox.y0)
                        self.assertLessEqual(area.y1, fig.bbox.y1)
                        collisions = [
                            prior
                            for prior, prior_area in labels[:i]
                            if area.overlaps(prior_area)
                        ]
                        self.assertEqual(collisions, [])
            finally:
                chart.plt.close(fig)
