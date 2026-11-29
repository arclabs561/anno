"""Publisher BIO tags must still describe the same extent on the fitted Han grid."""

import importlib.metadata
import itertools
import unittest

from train_crf_weights import retokenize_fitted


def has_unicode16_regex():
    try:
        return importlib.metadata.version("regex") == "2024.11.6"
    except importlib.metadata.PackageNotFoundError:
        return False


@unittest.skipUnless(has_unicode16_regex(), "optional regex==2024.11.6 tokenizer dependency")
class FittedHanRows(unittest.TestCase):
    def test_publisher_extent_preserves_bio_and_source_letters(self):
        for text, pieces in [
            ("臺北", ["臺", "北"]),
            ("Abc臺北_12", ["Abc", "臺", "北", "_12"]),
            ("カナ𠮷!", ["カナ", "𠮷", "!"]),
            ("ა_٣", ["ა_٣"]),
        ]:
            for prefix, label in itertools.product(["B", "I"], ["PER", "LOC", "ORG"]):
                name = f"{prefix}-{label}"
                expected = [(pieces[0], 0, name)] + [(p, 0, f"I-{label}") for p in pieces[1:]]
                self.assertEqual(retokenize_fitted([[(text, 0, name)]], "word_punct_han"), [expected])
            self.assertEqual(retokenize_fitted([[(text, 0, "O")]], "word_punct_han"), [[(p, 0, "O") for p in pieces]])

    def test_empty_forms_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty publisher token"):
            retokenize_fitted([[(" ", 0, "B-ORG")]], "word_punct_han")

    def test_plain_word_punctuation_preserves_han_runs(self):
        sample = [[("臺北-AB", 0, "B-LOC")]]
        self.assertEqual(retokenize_fitted(sample, "word_punct"),
                         [[("臺北", 0, "B-LOC"), ("-", 0, "I-LOC"), ("AB", 0, "I-LOC")]])


class FittedWhitespaceRows(unittest.TestCase):
    def test_native_whitespace_and_nested_word_extent(self):
        sample = [[("ab\x1ccd\u2002ef", 0, "B-LOC")]]
        self.assertEqual(retokenize_fitted(sample, "whitespace"),
                         [[("ab\x1ccd", 0, "B-LOC"), ("ef", 0, "I-LOC")]])
