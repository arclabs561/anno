import unittest
from itertools import product
from types import SimpleNamespace

from train_crf_weights import hf_ner_to_sentences


class Split(list):
    def __init__(self, rows, names):
        super().__init__(rows)
        self.features = {"ner_tags": SimpleNamespace(feature=SimpleNamespace(names=names))}


class TrainingRows(unittest.TestCase):
    def test_inventory_order_survives_integer_and_string_encodings(self):
        names = ["B-LOC", "I-LOC", "O"]
        words = ["𠮷野", "٣", "’"]
        for indexes in product(range(len(names)), repeat=len(words)):
            labels = [names[i] for i in indexes]
            rows = Split([{"tokens": words, "ner_tags": form} for form in (indexes, labels)], names)
            expected = list(zip(words, [0] * len(words), labels))
            self.assertEqual(hf_ner_to_sentences(rows), [expected, expected])

    def test_misalignment_fails_in_both_directions(self):
        for words, tags in [(["a"], [0, 0]), (["a", "b"], [0])]:
            with self.assertRaisesRegex(ValueError, "row 2"):
                hf_ner_to_sentences([{"tokens": [], "ner_tags": []}, {"tokens": words, "ner_tags": tags}])

    def test_unknown_ids_or_labels_report_their_position(self):
        for tag in [2, -1, True, 0.0, "B-NEW", "PER", "B-", None]:
            row = {"tokens": ["one", "two"], "ner_tags": [0, tag]}
            with self.assertRaisesRegex(ValueError, "row 1, token 2"):
                hf_ner_to_sentences(Split([row], ["O", "B-ORG"]))

    def test_fitted_inventory_and_raw_labels_follow_the_rust_weight_grammar(self):
        for invalid in ("B-A B", "I-X:Y", "B-X->Y", "B-X\x7f", "I-X\u0087", "B-\ud800"):
            row = {"tokens": ["a"], "ner_tags": [invalid]}
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "row 1, token 1"):
                hf_ner_to_sentences([row], allow_conll_fallback=False)
            with self.assertRaisesRegex(ValueError, "ordered inventory"):
                hf_ner_to_sentences(Split([], ["O", invalid]), allow_conll_fallback=False)
        for names in ([], ["O", "O"]):
            with self.assertRaisesRegex(ValueError, "ordered inventory"):
                hf_ner_to_sentences(Split([], names), allow_conll_fallback=False)
        valid = ["O", "B-地名", "I-Nawpa-runa"]
        rows = Split([{"tokens": ["a", "b", "c"], "ner_tags": [0, 1, 2]}], valid)
        result = hf_ner_to_sentences(rows, allow_conll_fallback=False)
        self.assertEqual([item[2] for item in result[0]], valid)

    def test_untyped_numeric_encodings_require_a_schema_for_fitted_checkpoints(self):
        row = {"tokens": ["a"], "ner_tags": [1]}
        self.assertEqual(hf_ner_to_sentences([row]), [[("a", 0, "B-PER")]])
        with self.assertRaisesRegex(ValueError, "label names"):
            hf_ner_to_sentences([row], allow_conll_fallback=False)
        row["ner_tags"] = ["B-ORG"]
        self.assertEqual(hf_ner_to_sentences([row], allow_conll_fallback=False), [[("a", 0, "B-ORG")]])


if __name__ == "__main__":
    unittest.main()
