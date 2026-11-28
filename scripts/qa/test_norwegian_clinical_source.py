"""Verify the clinical reference against the independent unmarked text."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import norwegian_clinical_source as clinical


class NorwegianClinicalSourceTest(unittest.TestCase):
    def test_original_spacing_unicode_and_adjacent_name_components(self):
        row = clinical.parse_row(
            "  Øy fra <Location>Fjordby</Location>, så <First_Name>Åse</First_Name> "
            "<Last_Name>Fjordby</Last_Name>.  ",
            "  Øy fra Fjordby, så Åse Fjordby.  ",
            4,
        )
        self.assertEqual(
            (row.cohort, row.split, row.identity),
            (
                "NorSynthClinical-PHI",
                "external",
                "norsynthclinical:4",
            ),
        )
        self.assertEqual(
            row.spans,
            ((9, 16, "Location"), (21, 24, "First_Name"), (25, 32, "Last_Name")),
        )
        self.assertEqual(
            [row.text[a:b] for a, b in row.tokens],
            ["Øy", "fra", "Fjordby", ",", "så", "Åse", "Fjordby", "."],
        )
        self.assertTrue(row.text.startswith("  ") and row.text.endswith("  "))
        self.assertEqual(
            clinical.parse_row("Ingen treff.", "Ingen treff.", 5).spans, ()
        )

    def test_rejects_changed_text_or_malformed_annotations(self):
        for markup, plain in (
            ("<Location>Øy</Location>", "Øyer"),
            ("<Location>Øy</Location>!", "Øy?"),
            ("<Location>Øy</First_Name>", "Øy"),
            ("<Location><First_Name>Øy</First_Name></Location>", "Øy"),
            ("<Town>Øy</Town>", "Øy"),
            ("<Location></Location>Øy", "Øy"),
            ("<Location> Øy</Location>", " Øy"),
            ("<Location>Øy</Location><", "Øy"),
            ("", "  "),
        ):
            with (
                self.subTest(markup=markup, plain=plain),
                self.assertRaises(ValueError),
            ):
                clinical.parse_row(markup, plain, 1)

    def test_pinned_files_replay_offline_and_reject_corruption(self):
        payloads = {
            clinical.ANNOTATED: "<Location>Fjordby</Location>\rTomt.\r".encode(
                "utf-8-sig"
            ),
            clinical.PLAIN: "Fjordby\rTomt.\r".encode("utf-8-sig"),
            "README.md": b"Fixture notice",
            "Annotation_guidelines.pdf": b"Fixture guidelines",
        }
        manifest = [
            clinical.source_file(name, len(data), sha256(data).hexdigest())
            for name, data in payloads.items()
        ]
        with (
            TemporaryDirectory() as directory,
            patch.dict(clinical.source_info, files=manifest),
            patch.object(clinical, "ROWS", 2),
            patch.object(clinical, "LABEL_COUNTS", {"Location": 1}),
        ):
            root = Path(directory)
            responses = [BytesIO(data) for data in payloads.values()]
            with patch.object(clinical, "urlopen", side_effect=responses) as downloads:
                clinical.fetch(root)
                self.assertEqual(downloads.call_count, 4)
            with patch.object(clinical, "urlopen", side_effect=AssertionError):
                clinical.fetch(root)
                self.assertEqual(
                    [r.text for r in clinical.load(root)], ["Fjordby", "Tomt."]
                )
                (root / "norsynthclinical" / clinical.PLAIN).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "differs from its pin"):
                    clinical.load(root)
                with self.assertRaisesRegex(ValueError, "differs from its pin"):
                    clinical.fetch(root)


if __name__ == "__main__":
    unittest.main()
