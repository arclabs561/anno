"""Exercise bounded transfers and verified promotion without downloading model weights."""

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import smoke


class CheckpointTransfer(unittest.TestCase):
    payload = b"verified payload"
    files = {"test.bin": (len(payload), hashlib.sha256(payload).hexdigest())}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.partial = self.root / "test.bin.partial"
        self.final = self.root / "test.bin"

    def download(self):
        smoke.download(self.root, "publisher/model", "immutable-revision", self.files)

    def test_stalled_transfer_resumes_existing_bytes(self):
        calls = []

        def launch(command):
            calls.append(command)
            status = 0
            if len(calls) == 1:
                self.partial.write_bytes(self.payload[:5])
                status = 28  # curl returns 28 when the low-speed timer expires.
            else:
                self.assertEqual(self.partial.read_bytes(), self.payload[:5])
                with self.partial.open("ab") as stream:
                    stream.write(self.payload[5:])
            process = Mock()
            process.wait.side_effect = [subprocess.TimeoutExpired(command, 60), status]
            return MagicMock(__enter__=Mock(return_value=process))

        with patch.object(smoke.subprocess, "Popen", side_effect=launch), patch.object(smoke.time, "sleep"):
            self.download()
        self.assertEqual(len(calls), 2)
        for command in calls:
            self.assertEqual(command[command.index("-C") + 1], "-")
            self.assertIn("--connect-timeout", command)
            self.assertIn("--speed-time", command)
            self.assertIn("--speed-limit", command)
            self.assertGreater(int(command[command.index("--max-time") + 1]), 0)
        self.assertEqual(self.final.read_bytes(), self.payload)
        self.assertFalse(self.partial.exists())

    def test_repeated_failures_leave_partial_and_stop(self):
        self.partial.write_bytes(self.payload[:5])
        with patch.object(smoke.subprocess, "Popen") as launch, patch.object(smoke.time, "sleep"):
            launch.return_value.__enter__.return_value.wait.return_value = 28
            with self.assertRaisesRegex(RuntimeError, "attempt/time limits"):
                self.download()
        self.assertEqual(launch.call_count, 4)
        self.assertFalse(self.final.exists())
        self.assertEqual(self.partial.read_bytes(), self.payload[:5])

    def test_total_time_limit_survives_retries(self):
        with patch.object(smoke.subprocess, "Popen") as launch, patch.object(
            smoke.time, "monotonic", side_effect=[0, 181]
        ):
            with self.assertRaisesRegex(RuntimeError, "attempt/time limits"):
                smoke.transfer("unused", self.partial, 1)
        launch.assert_not_called()

    def test_completed_partial_is_verified_without_another_request(self):
        self.partial.write_bytes(self.payload)
        with patch.object(smoke.subprocess, "Popen") as launch:
            self.download()
            self.download()
        launch.assert_not_called()
        self.assertEqual(self.final.read_bytes(), self.payload)

    def test_mismatched_partial_cannot_be_promoted(self):
        self.partial.write_bytes(b"x" * len(self.payload))
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.download()
        self.assertFalse(self.final.exists())
        self.assertFalse(self.partial.exists())


class SearchBudget(unittest.TestCase):
    def test_standard_runner_can_scan_full_index_without_more_swap(self):
        meminfo = "MemAvailable: 14680064 kB\nSwapFree: 0 kB\n"
        with patch.object(Path, "read_text", return_value=meminfo), patch.object(
            Path, "is_file", return_value=False
        ), patch.object(smoke.shutil, "disk_usage", return_value=Mock(free=50 * smoke.GIB)):
            self.assertEqual(smoke.budget(Path(".")), 0)


if __name__ == "__main__":
    unittest.main()
