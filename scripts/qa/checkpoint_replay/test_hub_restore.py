"""Offline checks for public-file cache restoration. No model inference is required."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_replay_cache import stage


class RestoreTests(unittest.TestCase):
    repo = "fixture/released-model"
    revision = "abcd" * 10
    reviewed = b"reviewed release bytes"
    hashes = {"config.json": sha256(reviewed).hexdigest()}

    def test_verified_restore_resolves_offline_and_excludes_unreviewed_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "cache" / self.repo.replace("/", "--")
            source.mkdir(parents=True)
            (source / "config.json").write_bytes(self.reviewed)
            (source / "unexpected.py").write_text("unreviewed")
            with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("network")):
                prepared = stage(root / "cache", root / "hub", self.repo, self.revision, self.hashes)
            options = dict(revision=self.revision, cache_dir=root / "hub", local_files_only=True)
            self.assertEqual(Path(snapshot_download(self.repo, **options)), prepared)
            self.assertEqual(Path(hf_hub_download(self.repo, "config.json", **options)).read_bytes(), self.reviewed)
            self.assertEqual({p.name for p in prepared.iterdir()}, {"config.json"})

    def test_damaged_restore_refetches_only_reviewed_names_and_rejects_bad_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "cache" / self.repo.replace("/", "--")
            source.mkdir(parents=True)
            (source / "config.json").write_bytes(b"corrupt restore")
            def invalid_download(**kwargs):
                self.assertEqual(kwargs["allow_patterns"], ["config.json"])
                self.assertEqual(kwargs["revision"], self.revision)
                dest = kwargs["local_dir"]
                dest.mkdir(exist_ok=True)
                (dest / "config.json").write_bytes(b"incorrect replacement")
                return dest
            with patch("huggingface_hub.snapshot_download", side_effect=invalid_download):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    stage(root / "cache", root / "hub", self.repo, self.revision, self.hashes)
            self.assertFalse((root / "hub").exists())


if __name__ == "__main__":
    unittest.main()
