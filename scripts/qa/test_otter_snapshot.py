"""Check the Otter worker's offline file validation without importing a model."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

OTTER = Path(__file__).resolve().parents[2] / "crates/anno/src/backends/otter"


class OtterSnapshotTests(unittest.TestCase):
    def test_every_published_file_has_a_sha256(self):
        models = json.loads((OTTER / "models.json").read_text())
        for variant, model in models.items():
            for name, spec in model["files"].items():
                with self.subTest(variant=variant, name=name):
                    self.assertRegex(spec["sha256"], r"^[a-f0-9]{64}$")
                    self.assertGreater(spec["size"], 0)

    def test_rejects_same_size_modified_python_before_loading_the_model(self):
        original = b"original"
        name = "modeling_otter.py"
        manifest = {"cross": {"files": {name: {
            "sha256": hashlib.sha256(original).hexdigest(), "size": len(original),
        }}}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / name).write_bytes(b"modified")
            result = subprocess.run(
                [sys.executable, "-I", str(OTTER / "worker.py"), tmp, "cross",
                 json.dumps(manifest)],
                capture_output=True, text=True, timeout=15,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout), {
            "error": "checkpoint fingerprint differs for modeling_otter.py",
        })
