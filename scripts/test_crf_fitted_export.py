"""Synthetic binary-model and inference checks for the fitted checkpoint exporter."""

import itertools
import json
from pathlib import Path
import struct
import tempfile
import unittest

try:
    import pycrfsuite
except ModuleNotFoundError:
    pycrfsuite = None
from train_crf_weights import export_fitted_checkpoint


def synthetic_observations(tokens):
    rows = [["bias", "word.lower=" + token.lower()] for token in tokens]
    if rows:
        rows[0].append("BOS")
        rows[-1].append("EOS")
    return rows


def fit_synthetic(path):
    trainer = pycrfsuite.Trainer(verbose=False)
    for tokens, tags in [
        (["a", "b"], ["B-ORG", "O"]),
        (["b", "a"], ["O", "B-ORG"]),
        (["a", "a", "b"], ["B-ORG", "B-ORG", "O"]),
        (["b", "b", "a"], ["O", "O", "B-ORG"]),
        (["a", "a", "a", "b"], ["B-ORG", "B-ORG", "B-ORG", "O"]),
    ]:
        trainer.append(synthetic_observations(tokens), tags)
    trainer.set_params({"c1": 0.0, "c2": 0.5, "feature.possible_transitions": True})
    trainer.train(str(path))


@unittest.skipUnless(pycrfsuite is not None, "requires the trainer dependency python-crfsuite")
class FittedExportTests(unittest.TestCase):
    def test_existing_model_with_invalid_fitted_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "invalid.crfsuite"
            trainer = pycrfsuite.Trainer(verbose=False)
            trainer.append([["bias"], ["bias"]], ["O", "B-X:Y"])
            trainer.train(str(path))
            with self.assertRaisesRegex(ValueError, "unique valid BIO labels"):
                export_fitted_checkpoint(path, "whitespace")

    def test_exported_paths_match_native_crfsuite(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "synthetic.crfsuite"
            fit_synthetic(path)
            tagger = pycrfsuite.Tagger()
            tagger.open(str(path))
            model = export_fitted_checkpoint(path, "whitespace")
        labels, weights = model["labels"], model["weights"]
        self.assertEqual(labels, tagger.labels())
        self.assertTrue(any(w != round(w, 6) for w in weights.values()))

        fixture = json.loads((Path(__file__).resolve().parents[1] /
                              "crates/anno/src/backends/crf/fitted_synthetic.json").read_text())
        self.assertEqual(fixture["checkpoint"]["labels"], labels)
        self.assertEqual(fixture["checkpoint"]["weights"].keys(), weights.keys())
        packed = []

        for length in (1, 2, 3, 4):
            for tokens in itertools.product(("a", "b", "unknown"), repeat=length):
                rows = synthetic_observations(tokens)

                def score(path):
                    total = 0.0
                    for i, label in enumerate(path):
                        if i:
                            total += weights.get(f"trans:{path[i - 1]}->{label}", 0.0)
                        total += sum(weights.get(f"{feat}:{label}", 0.0) for feat in rows[i])
                    return total

                reference = tagger.tag(rows)
                paths = sorted(itertools.product(labels, repeat=length), key=score, reverse=True)
                self.assertEqual(reference, list(paths[0]), tokens)
                # The frozen fixture can be regenerated across platforms without
                # near-ties changing its reference tags.
                self.assertGreater(score(paths[0]) - score(paths[1]), 1e-4, tokens)
                packed.extend("1" if tag == "B-ORG" else "0" for tag in reference)
        self.assertEqual("".join(packed), fixture["org_labels"])

    def test_unsupported_and_truncated_formats_fail_before_native_read(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "synthetic.crfsuite"
            fit_synthetic(path)
            data = bytearray(path.read_bytes())
            with self.assertRaises(ValueError):
                export_fitted_checkpoint(path, "unknown")
            for replacement in [data[:20], data[:-1], data[:]]:
                if len(replacement) == len(data):
                    struct.pack_into("<I", replacement, 12, 999)
                path.write_bytes(replacement)
                with self.assertRaises(ValueError):
                    export_fitted_checkpoint(path, "whitespace")


if __name__ == "__main__":
    unittest.main()
