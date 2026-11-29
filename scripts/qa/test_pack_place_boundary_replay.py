"""Check that private replay archives contain only the measured inputs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pack_place_boundary_replay as bundle
from english_ner_source_replay import sha


class BoundaryBundleTests(unittest.TestCase):
    def test_verified_members_are_reproducible_and_failed_repack_preserves_archive(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample"
            source.mkdir()
            scopes = {}
            for split in ("train", "test"):
                data = split.encode()
                (source / split).write_bytes(data)
                scopes[split] = {"sha256": sha(data), "bytes": len(data)}
            raw = b'{"id":"sample"}\n'
            stream = source / "native.jsonl"
            stream.write_bytes(raw)
            receipt = {"predictions_file_sha256": sha(raw)}
            (source / "native.receipt.json").write_text(json.dumps(receipt))
            (source / "debug.txt").write_text("extra")
            study = root / "study.json"
            study.write_text(json.dumps({"primary": {"native_evidence": receipt}}))
            output = root / "replay.zip"
            corpus = (
                "primary",
                SimpleNamespace(SCOPES=scopes),
                "sample",
                "train",
                "test",
                "native",
            )
            with (
                patch.object(bundle, "CORPORA", [corpus]),
                patch.object(bundle, "validate"),
            ):
                bundle.pack(root, study, output)
                original = output.read_bytes()
                with ZipFile(output) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(
                        set(archive.namelist()),
                        {
                            "sample/train",
                            "sample/test",
                            "sample/native.jsonl",
                            "sample/native.receipt.json",
                            "README.md",
                            "SHA256SUMS",
                        },
                    )
                    for line in archive.read("SHA256SUMS").decode().splitlines():
                        digest, name = line.split("  ")
                        self.assertEqual(sha(archive.read(name)), digest)
                self.assertEqual(output.stat().st_mode & 0o777, 0o600)
                bundle.pack(root, study, output)
                self.assertEqual(original, output.read_bytes())
                with self.assertRaisesRegex(ValueError, "separate"):
                    bundle.pack(root, study, stream)
                self.assertEqual(stream.read_bytes(), raw)
                stream.write_bytes(raw + b" ")
                with self.assertRaisesRegex(ValueError, "differs"):
                    bundle.pack(root, study, output)
                self.assertEqual(original, output.read_bytes())


if __name__ == "__main__":
    unittest.main()
