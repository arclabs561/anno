"""Checks for the source-faithful Norwegian MASSIVE adapter."""

import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import norwegian_massive_source as massive


class MassiveSourceTests(unittest.TestCase):
    def test_repeated_surfaces_are_located_by_the_ordered_markup(self):
        text = "𐐨 åsen, åsen til åsen"
        annotation = "𐐨 åsen, [person : åsen] til [place_name : åsen]"
        self.assertEqual(
            massive.slot_spans(text, annotation),
            ((8, 12, "person"), (17, 21, "place_name")),
        )
        self.assertEqual(
            [text[m.start() : m.end()] for m in massive.TOKEN.finditer(text)],
            ["𐐨", "åsen", ",", "åsen", "til", "åsen"],
        )

    def test_marked_substrings_preserve_case_punctuation_and_internal_spaces(self):
        text = "på  A-B kl. 2:15!"
        markup = "på  [place_name : A-B] kl. [time : 2:15]!"
        self.assertEqual(
            massive.slot_spans(text, markup), ((4, 7, "place_name"), (12, 16, "time"))
        )
        self.assertEqual(massive.slot_spans(text, text), ())
        self.assertEqual(
            massive.slot_spans("x, x", "[person : x], [relation : x]"),
            ((0, 1, "person"), (3, 4, "relation")),
        )

    def test_rejects_ambiguous_incomplete_or_changed_annotations(self):
        for text, markup in [
            ("tor, tor", "[person : tor][place_name : tor]"),
            ("tor", "[person : Tor]"),
            ("tor ", "[person : tor]"),
            ("x", "[person : x"),
            ("x", "x]"),
            ("x", "[person : [place_name : x]]"),
            ("x", "[person x]"),
            ("x", "[person : ]"),
        ]:
            with self.subTest(text=text, markup=markup), self.assertRaises(ValueError):
                massive.slot_spans(text, markup)

    def test_existing_cache_is_verified_before_any_request(self):
        original = b"test notice"
        spec = {
            "path": "NOTICE.md",
            "size": len(original),
            "sha256": sha256(original).hexdigest(),
        }
        with (
            TemporaryDirectory() as tmp,
            patch.dict(massive.source_info, {"files": [spec]}),
            patch.object(
                massive, "urlopen", side_effect=AssertionError("unexpected request")
            ),
        ):
            directory = Path(tmp)
            root = directory / "massive"
            root.mkdir()
            path = root / spec["path"]
            path.write_bytes(original)
            massive.fetch(directory)
            path.write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "pinned"):
                massive.fetch(directory)
