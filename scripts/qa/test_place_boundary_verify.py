"""An independent replay may change the native executable hash alone."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from place_boundary_verify import EVAL, PANELS, digest, read, verify


class EnglishReplayVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference_path = EVAL / "place-boundary-review.json"
        cls.study = read(cls.reference_path)

    def test_both_complete_panels_match_across_binary_rebuilds(self):
        for corpus, role in PANELS.items():
            original = self.study[role]
            for binary in (
                original["native_evidence"]["backend"]["executable_sha256"],
                "f" * 64,
            ):
                with self.subTest(corpus=corpus, binary=binary):
                    measured = deepcopy(original)
                    measured["native_evidence"]["backend"]["executable_sha256"] = binary
                    proof = verify(corpus, self.study, measured)
                    self.assertEqual(proof["reference_panel_sha256"], digest(original))
                    self.assertEqual(proof["measured_panel_sha256"], digest(measured))
                    self.assertEqual(proof["measured_executable_sha256"], binary)
                    self.assertEqual(proof["rows"], original["rows"])
                    self.assertEqual(
                        proof["ordered_confidence_sha256"],
                        original["ordered_confidence_sha256"],
                    )
                    for stage in ("pool", "paid"):
                        for arm in ("baseline", "candidate"):
                            self.assertEqual(
                                proof["ordered_review_spans_sha256"][stage][arm],
                                original[stage][arm]["ordered_spans_sha256"],
                            )

    def test_changed_receipt_inputs_outputs_version_and_ranks_fail(self):
        original = self.study["secondary"]
        fields = [
            ("training_source_sha256",),
            ("native_evidence", "predictions_file_sha256"),
            ("native_evidence", "ordered_ids_sha256"),
            ("native_evidence", "source", "url"),
            ("native_evidence", "backend", "input"),
            ("native_evidence", "backend", "version"),
        ]
        fields.extend(
            (stage, arm, "ordered_spans_sha256")
            for stage in ("pool", "paid")
            for arm in ("baseline", "candidate")
        )
        for path in fields:
            measured = deepcopy(original)
            branch = measured
            for key in path[:-1]:
                branch = branch[key]
            branch[path[-1]] = "f" * 64
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify("atis", self.study, measured)

    def test_self_consistent_binary32_or_typed_span_drift_fails(self):
        for panel_field, receipt_field in (
            ("ordered_confidence_sha256", "ordered_confidence_sha256"),
            ("ordered_native_spans_sha256", "ordered_output_sha256"),
        ):
            measured = deepcopy(self.study["confirmation"])
            measured[panel_field] = measured["native_evidence"][receipt_field] = (
                "f" * 64
            )
            with self.subTest(field=panel_field), self.assertRaises(ValueError):
                verify("restaurant", self.study, measured)

    def test_valid_but_different_counts_unknown_fields_and_type_changes_fail(self):
        original = self.study["confirmation"]
        for modification in ("yield", "extra", "missing", "number type"):
            measured = deepcopy(original)
            if modification == "yield":
                # Preserve the gain/loss and budget identities while shifting both queues.
                for arm in ("baseline", "candidate"):
                    measured["paid"][arm]["correct"] -= 1
                    measured["paid"][arm]["unmatched"] += 1
                measured["paid"]["retained"] -= 1
            elif modification == "extra":
                measured["native_evidence"]["unexpected"] = True
            elif modification == "missing":
                del measured["native_evidence"]["outputs_by_type"]
            else:
                kinds = measured["native_evidence"]["outputs_by_type"]
                kinds["LOC"] = float(kinds["LOC"])
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                verify("restaurant", self.study, measured)

    def test_wrong_cohort_unvalidated_binary_or_edited_study_decision_fails(self):
        with self.assertRaises(ValueError):
            verify("atis", self.study, self.study["confirmation"])
        measured = deepcopy(self.study["secondary"])
        measured["native_evidence"]["backend"]["executable_sha256"] = "unverified"
        with self.assertRaises(ValueError):
            verify("atis", self.study, measured)
        altered = deepcopy(self.study)
        decision = altered["decision"]
        decision["advance_to_broader_testing"] = not decision[
            "advance_to_broader_testing"
        ]
        with self.assertRaises(ValueError):
            verify("atis", altered, self.study["secondary"])

    def test_cli_publishes_fixed_aggregate_fields_only_after_a_match(self):
        with TemporaryDirectory() as workspace:
            panel = Path(workspace) / "panel.json"
            published = Path(workspace) / "verify.json"
            measured = deepcopy(self.study["secondary"])
            panel.write_text(json.dumps(measured), encoding="utf-8")
            command = [
                sys.executable,
                str(Path(__file__).with_name("place_boundary_verify.py")),
                "--corpus",
                "atis",
                "--panel",
                str(panel),
                "--output",
                str(published),
                "--reference",
                str(self.reference_path),
            ]
            subprocess.run(command, capture_output=True, check=True)
            original = published.read_bytes()
            self.assertEqual(
                set(read(published)),
                {
                    "schema",
                    "corpus",
                    "method_commit",
                    "rows",
                    "reference_panel_sha256",
                    "measured_panel_sha256",
                    "reference_executable_sha256",
                    "measured_executable_sha256",
                    "test_file_sha256",
                    "train_file_sha256",
                    "predictions_file_sha256",
                    "ordered_native_spans_sha256",
                    "ordered_confidence_sha256",
                    "ordered_review_spans_sha256",
                    "paid_exact_matches",
                    "paid_gained",
                    "paid_lost",
                },
            )
            measured["native_evidence"]["predictions_file_sha256"] = "f" * 64
            panel.write_text(json.dumps(measured), encoding="utf-8")
            self.assertNotEqual(
                subprocess.run(command, capture_output=True, check=False).returncode, 0
            )
            self.assertEqual(published.read_bytes(), original)
            panel.write_text('{"schema":1,"schema":2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read(panel)


if __name__ == "__main__":
    unittest.main()
