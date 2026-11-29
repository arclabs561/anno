"""Exercise the private archive's normal command path and interrupted writes."""

import json
import stat
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import pack_nordic_place_replay as bundle


class PrivateBundle(unittest.TestCase):
    def test_destination_cannot_replace_any_input_through_an_alias(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cache, streams = root / "sources", root / "streams"
            for relative in (
                "sources/massive/da-DK.jsonl",
                "sources/massive/LICENSE",
                "streams/nuner-sv-SE-test.jsonl",
                "streams/nuner-da-DK-train.receipt.json",
                "nordic-place-confidence.json",
            ):
                with self.subTest(relative=relative):
                    target = root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(b"original")
                    destination = root / "my-bundle.zip"
                    destination.symlink_to(target)
                    with (
                        patch.object(bundle, "EVAL", root),
                        self.assertRaisesRegex(ValueError, "destination"),
                    ):
                        bundle.pack(cache, streams, destination)
                    self.assertEqual(target.read_bytes(), b"original")
                    destination.unlink()

    def test_archive_roundtrip_is_private_deterministic_and_atomic(self):
        fixture = {
            "sources/massive/LICENSE": b"license",
            "streams/synthetic.jsonl": b"{}\n",
        }
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "nordic-place-review.json").write_text(json.dumps({}))
            destination = root / "private" / "replay.zip"
            with (
                patch.object(bundle, "EVAL", root),
                patch.object(bundle.confidence, "read_reference"),
                patch.object(bundle, "payloads", return_value=fixture.items()),
            ):
                bundle.pack(root, root, destination)
                original = destination.read_bytes()
                self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)
                with ZipFile(destination) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(
                        set(archive.namelist()), {*fixture, "README.md", "SHA256SUMS"}
                    )
                    for line in archive.read("SHA256SUMS").decode().splitlines():
                        digest, name = line.split("  ", 1)
                        self.assertEqual(sha256(archive.read(name)).hexdigest(), digest)
                        self.assertEqual(
                            stat.S_IMODE(archive.getinfo(name).external_attr >> 16),
                            0o600,
                        )
                bundle.pack(root, root, destination)
                self.assertEqual(destination.read_bytes(), original)

                def interrupted(*_):
                    yield "first.bin", b"partial"
                    raise ValueError("unverified input")

                with (
                    patch.object(bundle, "payloads", interrupted),
                    self.assertRaisesRegex(ValueError, "unverified"),
                ):
                    bundle.pack(root, root, destination)
                self.assertEqual(destination.read_bytes(), original)
                self.assertEqual(list(destination.parent.iterdir()), [destination])


if __name__ == "__main__":
    unittest.main()
