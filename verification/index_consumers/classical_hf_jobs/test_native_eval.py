import unittest

from native_eval import counts, scores, sha, source_gold


class SpanScoring(unittest.TestCase):
    def test_source_offsets_follow_unicode_scalars_and_bio_boundaries(self):
        text = "🦊 京 e\u0301 Oslo"
        row = {
            "id": "example",
            "text": text,
            "sha": sha(text.encode()),
            "tokens": text.split(),
            "tags": ["O", "B-LOC", "I-LOC", "B-LOC"],
            "gold": [[2, 6, "LOC"], [7, 11, "LOC"]],
        }
        truth = source_gold(row)
        changed = {(2, 5, "LOC"), (7, 11, "ORG")}
        self.assertEqual(counts(truth, changed), [0, 2, 2])
        self.assertEqual(scores(counts(truth, changed))["f1"], 0)
        for field, bad in (
            ("gold", [[2, 5, "LOC"], [7, 11, "LOC"]]),
            ("tags", ["O", "I-LOC", "I-LOC", "B-LOC"]),
            ("tags", ["O", "B-PER", "I-ORG", "B-LOC"]),
            ("sha", "0" * 64),
        ):
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                source_gold({**row, field: bad})

    def test_empty_denominators_and_precision_recall(self):
        self.assertIsNone(scores([0, 0, 0])["f1"])
        self.assertIsNone(scores([0, 0, 3])["precision"])
        self.assertEqual(
            scores([1, 1, 2]),
            {
                "tp": 1,
                "fp": 1,
                "fn": 2,
                "precision": 50.0,
                "recall": 33.3333,
                "f1": 40.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
