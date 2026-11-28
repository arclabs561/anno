"""Test the pinned WikiANN reader on invented tokens, source marks and wrong bytes."""

import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import norwegian_wikiann_source as wikiann


class WikiannSourceTest(unittest.TestCase):
    def test_preserves_publisher_words_unicode_and_distinct_duplicate_row_ids(self):
        row = {
            "tokens": ["I", "Ø𐐀", "Stor by", "."],
            "ner_tags": [0, 5, 6, 0],
            "langs": ["nn"] * 4,
            "spans": ["LOC: Ø𐐀 Stor by"],
        }
        item = wikiann.parse_row(row, "nn", "test", 1)
        self.assertEqual(item.text, "I Ø𐐀 Stor by .")
        self.assertEqual(item.tokens, ((0, 1), (2, 4), (5, 12), (13, 14)))
        self.assertEqual(item.spans, ((2, 12, "LOC"),))
        self.assertEqual((item.cohort, item.split), ("WikiANN nn", "test"))
        self.assertNotEqual(
            item.identity, wikiann.parse_row(row, "nn", "test", 2).identity
        )

    def test_inside_tag_type_and_surface_must_match_the_release(self):
        row = {
            "tokens": ["Øv", "Zra"],
            "ner_tags": [1, 2],
            "langs": ["no", "no"],
            "spans": ["PER: Øv Zra"],
        }
        for changes in (
            {"ner_tags": [0, 2]},
            {"ner_tags": [3, 2]},
            {"ner_tags": [True, 2]},
            {"spans": ["PER: Øv"]},
            {"langs": ["no", "nn"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                wikiann.parse_row({**row, **changes}, "no", "train", 1)

    def test_failed_download_does_not_create_a_cache_entry(self):
        data = b"publisher fixture"
        file = wikiann.source_file("small.bin", len(data), sha256(data).hexdigest())
        with (
            TemporaryDirectory() as tmp,
            patch.object(wikiann, "source_info", {"files": [file]}),
        ):
            root = Path(tmp)
            path = root / "wikiann/small.bin"
            with (
                patch.object(
                    wikiann, "urlopen", return_value=BytesIO(b"x" * len(data))
                ),
                self.assertRaisesRegex(ValueError, "pinned release"),
            ):
                wikiann.fetch(root)
            self.assertFalse(path.exists())
            with patch.object(wikiann, "urlopen", return_value=BytesIO(data)):
                wikiann.fetch(root)
            with patch.object(wikiann, "urlopen", side_effect=AssertionError):
                wikiann.fetch(root)
            self.assertEqual(path.read_bytes(), data)
