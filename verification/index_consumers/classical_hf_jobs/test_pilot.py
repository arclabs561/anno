import unittest
from collections import Counter
from itertools import product

from pilot import choose, eligible, normalized_key, projected_tags, spans


class FewNerdContracts(unittest.TestCase):
    def test_adjacent_distinct_fine_names_stay_separate(self):
        # Test permuted coarse vocabularies so numeric order cannot encode the mapping.
        coarse_names = ["organization", "person", "building", "location", "O"]
        fine_names = [
            "person-actor",
            "organization-sportsteam",
            "O",
            "person-author",
            "building-theater",
        ]
        coarse = [1, 1, 1, 2, 0, 4]
        fine = [0, 0, 3, 4, 1, 2]
        self.assertEqual(
            projected_tags(coarse, fine, coarse_names, fine_names),
            ["B-PER", "I-PER", "B-PER", "O", "B-ORG", "O"],
        )
        with self.assertRaises(ValueError):
            projected_tags([1], [1], coarse_names, fine_names)
        with self.assertRaises(ValueError):
            projected_tags([1], [-1], coarse_names, fine_names)
        with self.assertRaises(ValueError):
            projected_tags([1], [], coarse_names, fine_names)

    def test_all_subtype_runs_have_their_exact_source_extent(self):
        words = ["á", "東京", "e\u0301", "🙂"]
        coarse_names = ["O", "person", "other", "location"]
        fine_names = ["O", "person-actor", "person-author", "other-law", "location-GPE"]
        fine_to_coarse = [0, 1, 1, 2, 3]
        for fine in product(range(len(fine_names)), repeat=len(words)):
            tags = projected_tags(
                [fine_to_coarse[x] for x in fine], fine, coarse_names, fine_names
            )
            expected = []
            start = 0
            for stop in range(1, len(words) + 1):
                if stop != len(words) and fine[start] == fine[stop]:
                    continue
                label = fine[start]
                if label in (1, 2, 4):
                    a = sum(len(x) + 1 for x in words[:start])
                    b = a + len(" ".join(words[start:stop]))
                    expected.append([a, b, "PER" if label in (1, 2) else "LOC"])
                start = stop
            self.assertEqual(spans(words, tags), expected)

    def test_normalized_sampling_excludes_duplicates_globally(self):
        key = normalized_key
        self.assertEqual(key(["ＣＡＦÉ"]), key(["cafe\u0301"]))
        bins = {
            "train": [
                (key(["ＣＡＦÉ"]), "x"),
                (key(["OK"]), "a"),
                (key(["ok"]), "b"),
                (key(["unique"]), "c"),
            ],
            "test": [(key(["cafe\u0301"]), "y"), (key(["kept"]), "z")],
        }
        frequencies = Counter(k for split in bins.values() for k, _ in split)
        sizes = {"train": 1, "test": 1}
        self.assertEqual(
            choose(bins, frequencies, sizes),
            {"train": [(key(["unique"]), "c")], "test": [(key(["kept"]), "z")]},
        )
        self.assertEqual(
            choose(bins, frequencies, sizes),
            choose(
                {s: list(reversed(rows)) for s, rows in bins.items()},
                frequencies,
                sizes,
            ),
        )
        with self.assertRaises(ValueError):
            choose(bins, frequencies, dict(sizes, train=2))

    def test_whitespace_policy_and_invalid_inside(self):
        self.assertTrue(eligible(["É", "東京", "."]))
        for words in ([], [""], ["two\u2003words"], ["x"] * 257):
            self.assertFalse(eligible(words))
        self.assertEqual(
            spans(["京", "東京", "á"], ["I-LOC", "I-PER", "O"]),
            [[0, 1, "LOC"], [2, 4, "PER"]],
        )


if __name__ == "__main__":
    unittest.main()
