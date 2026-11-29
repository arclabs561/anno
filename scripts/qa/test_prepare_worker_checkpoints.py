"""Exercise worker cache identity and strict offline restores without model weights."""

import hashlib
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import prepare_worker_checkpoints as workers


class WorkerCheckpointCache(unittest.TestCase):
    def cache_key(self):
        with patch.object(sys, "argv", ["prepare", "--key"]), redirect_stdout(StringIO()) as output:
            workers.main()
            return output.getvalue().strip()

    def test_kniv_revision_changes_the_key_even_if_the_file_hashes_match(self):
        original = self.cache_key()
        with patch.object(workers.download_kniv, "REVISION", "0" * 40):
            self.assertNotEqual(original, self.cache_key())

    def test_restore_verifies_bytes_without_repairing_a_damaged_entry(self):
        good = b"model bytes"
        spec = {"repo": "fixture/model", "revision": "a" * 40,
                "files": {"model": {"sha256": hashlib.sha256(good).hexdigest()}}}
        with TemporaryDirectory() as tmp, patch.object(workers, "snapshots", return_value={"fixture": spec}), \
                patch.object(sys, "argv", ["prepare", "--verify-only", tmp]), \
                patch.object(workers, "prepare", side_effect=AssertionError("unexpected download")):
            directory = Path(tmp) / "fixture"
            directory.mkdir()
            path = directory / "model"
            path.write_bytes(good)
            with redirect_stdout(StringIO()):
                workers.main()
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Missing or incorrect"):
                workers.main()
            self.assertEqual(path.read_bytes(), b"damaged")
