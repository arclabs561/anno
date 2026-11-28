import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import confidence_replay as replay
import norwegian_massive_source as massive
from english_ner_source_replay import sha
from norwegian_place_review_budget import score_budget
from norwegian_review_transfer import SourceRow


def sample(scores=(0.8125, None)):
    rows, records = [], []
    for i, score in enumerate(scores):
        key = str(i)
        text = "øverst"
        rows.append(SourceRow(massive.COHORT, "test", key, text, ((0, len(text)),), ()))
        entities = (
            []
            if score is None
            else [
                {
                    "start": 0,
                    "end": len(text),
                    "text": text,
                    "type": "LOC",
                    "confidence": score,
                    "negated": False,
                    "quantifier": None,
                }
            ]
        )
        records.append(
            {
                "id": key,
                "model": "nuner",
                "runtime_model": "nuner",
                "source_sha256": sha(text.encode()),
                "text_length": len(text),
                "entity_count": len(entities),
                "entities": entities,
            }
        )
    return rows, records


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class QuantizationTest(unittest.TestCase):
    def test_every_phase_and_residue_matches_interval_and_margin(self):
        for phase in range(16):
            for tick in range(513):
                for fraction in (0, 0.25, 0.875):
                    x = tick + fraction
                    bucket = replay._bin(x, phase)
                    left = 16 * phase + 256 * bucket
                    self.assertLessEqual(left, x)
                    self.assertLess(x, left + 256)
                    self.assertEqual(
                        replay._margin(x, phase),
                        math.floor(min(x - left, left + 256 - x)),
                    )
                    self.assertEqual(replay._bin(left, phase), bucket)
                    self.assertEqual(replay._bin(left + 255.9375, phase), bucket)
                    self.assertNotEqual(replay._bin(left + 256, phase), bucket)

    def test_anchor_maximizes_minimum_margin_and_reuses_the_reference_phase(self):
        vectors = [[a, b] for a in range(0, 256, 7) for b in range(0, 256, 11)]
        vectors += [[0, 31, 61, 96, 128, 165, 190, 225], [0, 0, 128], [0.5]]
        for values in vectors:
            codes, margin = replay.reference_phases(values)
            margins = [min(replay._margin(x, p) for x in values) for p in range(16)]
            self.assertEqual(
                (int(codes, 16), margin), (margins.index(max(margins)), max(margins))
            )
            for shift in (-margin + 1, margin - 1):
                self.assertEqual(
                    replay.binned_hash(values, codes),
                    replay.binned_hash([x + shift for x in values], codes),
                )
        anchored = [10000] * 8 + [10000]
        codes, _ = replay.reference_phases(anchored)
        shifted = [v + 16 for v in anchored]
        self.assertNotEqual(codes, replay.reference_phases(shifted)[0])
        self.assertEqual(
            replay.binned_hash(anchored, codes), replay.binned_hash(shifted, codes)
        )
        self.assertEqual(replay.reference_phases([]), ("", None))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def stream(self, records):
        path = self.work / "private.jsonl"
        path.write_text(
            "".join(json.dumps(x) + "\n" for x in records), encoding="utf-8"
        )
        return replay.read_stream(path)

    def fixture(self, scores=(0.8125, None)):
        rows, records = sample(scores)
        budget = score_budget(rows, records, "massive", "test", set())
        stream = self.stream(records)
        return stream, budget, replay.profile(stream, budget, "massive-test")

    def test_cli_exact_bounded_strict_and_fail_closed(self):
        _, original, anchor = self.fixture()
        write_json(
            self.work / "reference.json",
            {
                "schema": replay.SCHEMA,
                "method": replay.METHOD,
                "splits": dict.fromkeys(replay.SPLITS, anchor),
            },
        )
        write_json(self.work / "budget.json", original)
        cmd = [
            sys.executable,
            str(Path(replay.__file__)),
            "verify",
            "--source",
            "massive",
            "--split",
            "test",
            "--reference",
            str(self.work / "reference.json"),
            "--predictions",
            str(self.work / "private.jsonl"),
            "--budget",
            str(self.work / "budget.json"),
        ]

        def run(*extra):
            return subprocess.run(
                [*cmd, *extra], check=False, capture_output=True, text=True
            )

        self.assertEqual(json.loads(run("--strict").stdout)["status"], "exact")
        _, changed, _ = self.fixture((0.8125 + 1 / replay.UNIT, None))
        self.assertNotEqual(
            original["ordered_confidence_sha256"], changed["ordered_confidence_sha256"]
        )
        self.assertNotEqual(
            run().returncode, 0
        )  # Private JSONL must match its own budget.
        write_json(self.work / "budget.json", changed)
        bounded = run()
        self.assertEqual(bounded.returncode, 0, bounded.stderr)
        info = json.loads(bounded.stdout)
        self.assertEqual((info["status"], info["scores"]), ("bounded", 1))
        self.assertEqual(
            info["measured_confidence_sha256"], changed["ordered_confidence_sha256"]
        )
        self.assertEqual(
            info["reference_confidence_sha256"], original["ordered_confidence_sha256"]
        )
        strict = run("--strict")
        self.assertNotEqual(strict.returncode, 0)
        self.assertIn("bit-exact", strict.stderr)

    def test_boundary_can_reject_a_small_change_and_must_reject_a_full_bin(self):
        _, _, anchor = self.fixture()
        for delta in (129, 256, 4096):
            stream, budget, _ = self.fixture((0.8125 + delta / replay.UNIT, None))
            with (
                self.subTest(delta=delta),
                self.assertRaisesRegex(ValueError, "changed reference bin"),
            ):
                replay.verify(stream, budget, "massive-test", anchor)

    def test_same_bins_cannot_mask_different_selected_queues(self):
        cut = struct.unpack(">f", struct.pack(">f", 0.9))[0]
        for old, new, arm in (
            ([cut], [cut - 1 / replay.UNIT], "score_090"),
            ([0.8125] * 201, [0.8125] * 200 + [0.8125 + 1 / replay.UNIT], "top_200"),
        ):
            first, budget, anchor = self.fixture(old)
            second, new_budget, _ = self.fixture(new)
            self.assertEqual(
                replay.binned_hash(first.scores, anchor["phase_codes"]),
                replay.binned_hash(second.scores, anchor["phase_codes"]),
            )
            self.assertNotEqual(
                budget["queues"][arm]["ordered_output_sha256"],
                new_budget["queues"][arm]["ordered_output_sha256"],
            )
            with self.assertRaisesRegex(ValueError, "review decisions"):
                replay.verify(second, new_budget, "massive-test", anchor)

    def test_rejects_reordered_or_malformed_records_and_bad_reference(self):
        _, budget, anchor = self.fixture()
        rows, records = sample()
        reverse = self.stream(list(reversed(records)))
        own = score_budget(
            list(reversed(rows)), list(reversed(records)), "massive", "test", set()
        )
        with self.assertRaisesRegex(ValueError, "differ from the reference"):
            replay.verify(reverse, own, "massive-test", anchor)
        changed = deepcopy(records)
        changed[0]["entities"][0]["negated"] = True
        with self.assertRaisesRegex(ValueError, "non-confidence"):
            replay.verify(self.stream(changed), budget, "massive-test", anchor)
        for key, value in (
            ("phase_codes", "ff"),
            ("phase_codes", "x"),
            ("phase_codes", "0"),
            ("ordered_bins_sha256", "broken"),
            ("ordered_confidence_sha256", "a" * 64),
            ("scores", True),
            ("minimum_margin_units_2^-24", 999),
        ):
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                replay.verify(
                    self.stream(records), budget, "massive-test", {**anchor, key: value}
                )
        for change in (
            {"entity_count": 2},
            {"entities": [None]},
            {"runtime_model": "fallback"},
            {"extra": True},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.stream([{**records[0], **change}])
        for confidence in (True, float("nan"), -0.1, 1.1, "0.8"):
            entity = {**records[0]["entities"][0], "confidence": confidence}
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                self.stream([{**records[0], "entities": [entity]}])
        with self.assertRaises(ValueError):
            self.stream([records[0], records[0]])


if __name__ == "__main__":
    unittest.main()
