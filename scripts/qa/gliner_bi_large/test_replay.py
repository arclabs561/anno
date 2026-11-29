"""Cold and warm source preparation controls using small local byte fixtures."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replay import MANIFESTS, prepare_source


class SourcePins(unittest.TestCase):
    def test_variant_sources_and_label_encoders(self):
        encoders = {"small": "sentence-transformers/all-MiniLM-L12-v2",
                    "base": "BAAI/bge-small-en-v1.5", "large": "BAAI/bge-base-en-v1.5"}
        self.assertEqual(set(MANIFESTS), set(encoders))
        for variant, encoder in encoders.items():
            with self.subTest(variant=variant):
                specs = json.loads(MANIFESTS[variant].read_text())
                self.assertEqual(specs["source"]["repo"], f"knowledgator/gliner-bi-{variant}-v2.0")
                self.assertEqual(specs["labels_tokenizer"]["repo"], encoder)
                for spec in specs.values():
                    self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
                    for sha in spec["files"].values():
                        self.assertRegex(sha, r"^[0-9a-f]{64}$")

    def test_exact_cold_and_warm_source(self):
        expected = {"source": {"pytorch_model.bin": b"Large fixture"},
                    "labels_tokenizer": {"tokenizer.json": b"BGE fixture"}}
        specs = {group: {"repo": group, "revision": "abc", "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        }} for group, files in expected.items()}

        def download(directory, group, revision, pins):
            directory.mkdir()
            for name, data in expected[group].items():
                (directory / name).write_bytes(data)
            (directory / "unreviewed.json").write_bytes(b"sidecar")

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "model"
            with patch("replay.prepare", side_effect=download) as fetch:
                prepare_source(source, specs, fetch=True)
                self.assertEqual(fetch.call_count, 2)
            with patch("replay.prepare", side_effect=AssertionError("warm restore used network")):
                prepare_source(source, specs, fetch=False)
                prepare_source(source, specs, fetch=True)
                sidecar = source / "model.safetensors"
                sidecar.write_bytes(b"unreviewed")
                with self.assertRaisesRegex(ValueError, "Unexpected GLiNER Bi export input"):
                    prepare_source(source, specs, fetch=False)
                sidecar.unlink()
                (source / "labels_tokenizer/tokenizer.json").write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "Missing or incorrect"):
                    prepare_source(source, specs, fetch=False)
