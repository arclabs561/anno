"""Exercise the production release checks without a registry or publishing credentials."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import rust_release as release


class ReleaseTest(unittest.TestCase):
    def test_only_synchronized_release_ref_or_main_pass(self):
        metadata = {
            "packages": [{"name": name, "id": name, "version": "0.16.0"} for name in release.CRATES],
            "workspace_members": list(release.CRATES),
        }
        for ref in ("refs/tags/v0.16.0", "refs/heads/main"):
            self.assertEqual(release.release_version(metadata, ref), "0.16.0")
        for ref in ("refs/tags/v0.15.0", "refs/tags/vgarbage", "refs/heads/feature"):
            with self.assertRaises(ValueError):
                release.release_version(metadata, ref)
        metadata["packages"][1]["version"] = "0.15.0"
        with self.assertRaises(ValueError):
            release.release_version(metadata, "refs/heads/main")
        metadata["packages"].pop(1)
        with self.assertRaises(ValueError):
            release.release_version(metadata, "refs/heads/main")

    def test_index_requires_exact_name_version_digest_and_unyanked(self):
        valid = dict(name="anno", vers="0.16.0", yanked=False, cksum="a" * 64)
        for changes, expectation in [({}, True), ({"vers": "0.15.0"}, False),
                                     ({"name": "other"}, None), ({"yanked": True}, None),
                                     ({"cksum": "b" * 64}, None)]:
            with self.subTest(changes=changes):
                row = io.BytesIO(json.dumps({**valid, **changes}).encode())
                with patch.object(release, "urlopen", return_value=row):
                    if expectation is None:
                        with self.assertRaises(ValueError):
                            release.indexed("anno", "0.16.0", "a" * 64)
                    else:
                        self.assertEqual(release.indexed("anno", "0.16.0", "a" * 64), expectation)

    def test_tag_audit_compares_annotated_or_lightweight_tag_to_all_archives(self):
        ref = "refs/tags/v0.15.0"
        commit, other = "a" * 40, "b" * 40
        for rows, passes in [
            (f"{commit}\t{ref}\n", True),
            (f"{other}\t{ref}\n{commit}\t{ref}^{{}}\n", True),
            ("", False),
            (f"{other}\t{ref}\n", False),
        ]:
            with self.subTest(rows=rows), patch.object(release, "published_commit", return_value=commit) as archive, \
                 patch.object(release.subprocess, "check_output", return_value=rows):
                if passes:
                    release.audit_tag("0.15.0")
                else:
                    with self.assertRaisesRegex(ValueError, commit):
                        release.audit_tag("0.15.0")
                self.assertEqual([c.args[0] for c in archive.call_args_list], list(release.CRATES))
        with patch.object(release, "published_commit", side_effect=[commit, other, commit]), \
             self.assertRaisesRegex(ValueError, "different commits"):
            release.audit_tag("0.15.0")

    def test_source_revision_comes_from_the_registry_verified_archive(self):
        commit = "1" * 40
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            vcs = json.dumps({"git": {"sha1": commit}, "path_in_vcs": "crates/anno"}).encode()
            entry = tarfile.TarInfo("anno-0.15.0/.cargo_vcs_info.json")
            entry.size = len(vcs)
            archive.addfile(entry, io.BytesIO(vcs))
        raw = data.getvalue()
        with patch.object(release, "urlopen", return_value=io.BytesIO(raw)), \
             patch.object(release, "indexed", return_value=True) as index:
            self.assertEqual(release.published_commit("anno", "0.15.0"), commit)
            index.assert_called_once_with("anno", "0.15.0", hashlib.sha256(raw).hexdigest())
        with patch.object(release, "urlopen", return_value=io.BytesIO(raw)), \
             patch.object(release, "indexed", return_value=False), self.assertRaises(ValueError):
            release.published_commit("anno", "0.15.0")

    def test_partial_publish_and_retry_need_registry_evidence(self):
        payload = b"candidate archive"
        digest = hashlib.sha256(payload).hexdigest()
        for observations, cargo_code, expected_commands, completes in [
            ([True], 0, ["package"], True),
            ([False, False, True], 0, ["package", "publish"], True),
            ([False, True], 101, ["package", "publish"], True),
            ([False] * 7, 0, ["package", "publish"], False),
            ([False] * 7, 101, ["package", "publish"], False),
        ]:
            with self.subTest(observations=observations, cargo_code=cargo_code), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)
                (target / "package").mkdir()
                (target / "package" / "anno-0.16.0.crate").write_bytes(payload)
                with patch.object(release.subprocess, "run") as cargo, \
                     patch.object(release, "indexed", side_effect=observations) as index, \
                     patch.object(release.time, "sleep"):
                    cargo.return_value.returncode = cargo_code
                    if completes:
                        release.publish("anno", "0.16.0", target)
                    else:
                        with self.assertRaises(RuntimeError):
                            release.publish("anno", "0.16.0", target)
                    self.assertTrue(all(call.args == ("anno", "0.16.0", digest) for call in index.call_args_list))
                    self.assertEqual([call.args[0][1] for call in cargo.call_args_list], expected_commands)


if __name__ == "__main__":
    unittest.main()
