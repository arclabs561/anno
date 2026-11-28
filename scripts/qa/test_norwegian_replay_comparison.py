"""Exercise strict split replay and the narrowly attested raw-confidence exception."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from assemble_norwegian_place_receipts import main, verify_split_receipts

RAW = "ordered_confidence_sha256"
REFERENCE = (
    Path(__file__).resolve().parents[2] / "docs/eval/norwegian-lowercase-neural.json"
)
NEW_HASH = sha256(b"synthetic measured score stream").hexdigest()


class SplitComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads(REFERENCE.read_bytes())
        cls.reference = cls.study["splits"]["massive-test"]

    def measured(self):
        actual = deepcopy(self.reference)
        actual["budget"][RAW] = NEW_HASH
        return actual, (NEW_HASH, self.reference["budget"][RAW])

    def test_all_splits_and_different_build_metadata(self):
        for split, expected in self.study["splits"].items():
            with self.subTest(split=split):
                actual = deepcopy(expected)
                actual["stock"]["backend"].update(
                    executable_sha256=NEW_HASH, version="local build"
                )
                verify_split_receipts(actual, expected)

    def test_confidence_bits_are_strict_by_default_and_proof_is_bound_to_both_hashes(
        self,
    ):
        actual, proof = self.measured()
        with self.assertRaisesRegex(ValueError, RAW):
            verify_split_receipts(actual, self.reference)
        verify_split_receipts(actual, self.reference, verified_confidence_hashes=proof)
        self.assertEqual((actual["budget"][RAW], self.reference["budget"][RAW]), proof)
        for invalid in (
            True,
            False,
            list(proof),
            proof[::-1],
            (NEW_HASH, NEW_HASH),
            ("wrong", proof[1]),
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "confidence hashes"),
            ):
                verify_split_receipts(
                    actual, self.reference, verified_confidence_hashes=invalid
                )
        with self.assertRaisesRegex(ValueError, "confidence hashes"):
            verify_split_receipts(
                self.reference, self.reference, verified_confidence_hashes=proof
            )

    def test_missing_or_invalid_digest_cannot_pass_even_if_both_sides_match(self):
        for value in (None, False, 123, "g" * 64, "A" * 64, "a" * 63):
            for side in ("measured", "reference", "both"):
                with self.subTest(value=value, side=side):
                    actual, expected = (
                        deepcopy(self.reference),
                        deepcopy(self.reference),
                    )
                    for which, receipt in (
                        ("measured", actual),
                        ("reference", expected),
                    ):
                        if which == side or side == "both":
                            if value is None:
                                del receipt["budget"][RAW]
                            else:
                                receipt["budget"][RAW] = value
                    with self.assertRaisesRegex(ValueError, RAW):
                        verify_split_receipts(actual, expected)

    def test_same_counts_with_different_identities_or_budget_policy_fail_with_a_bound_proof(
        self,
    ):
        for path, replacement in (
            (("stock", "splits", "test", "ordered_gold_sha256"), NEW_HASH),
            (("routing", "groups", "full", "ordered_source_sha256"), NEW_HASH),
            (
                (
                    "routing",
                    "groups",
                    "distinct_new_text",
                    "queues",
                    "nuner",
                    "ordered_output_sha256",
                ),
                NEW_HASH,
            ),
            (("budget", "ordered_source_sha256"), NEW_HASH),
            (("budget", "queues", "top_200", "ordered_output_sha256"), NEW_HASH),
            (("budget", "queues", "score_090", "ordered_output_sha256"), NEW_HASH),
            (("budget", "selection", "score_090_native_float32_bits"), 1063675495),
            (("budget", "selection", "score_090_inclusive"), 0.90001),
            (("budget", "selection", "top_200_maximum"), 200.0),
            (("budget", "selection", "ties"), "reverse order"),
        ):
            with self.subTest(path=path):
                actual, proof = self.measured()
                node = actual
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    verify_split_receipts(
                        actual, self.reference, verified_confidence_hashes=proof
                    )

    def test_fields_and_split_scope_must_match_even_at_levels_skipped_by_the_stock_verifier(
        self,
    ):
        for scope in (
            (),
            ("stock",),
            ("stock", "backend"),
            ("stock", "splits"),
            ("routing",),
            ("budget", "queues", "top_200"),
            ("budget", "selection"),
        ):
            for which in ("measured", "reference"):
                with self.subTest(scope=scope, which=which):
                    actual, proof = self.measured()
                    expected = deepcopy(self.reference)
                    node = actual if which == "measured" else expected
                    for field in scope:
                        node = node[field]
                    node["unregistered"] = 0
                    with self.assertRaises(ValueError):
                        verify_split_receipts(
                            actual, expected, verified_confidence_hashes=proof
                        )
        for path in (
            ("stock", "backend", "version"),
            ("stock", "splits", "test"),
            ("budget", "selection", "score_order"),
            ("routing", "groups", "new_template"),
        ):
            with self.subTest(path=path):
                actual, proof = self.measured()
                node = actual
                for field in path[:-1]:
                    node = node[field]
                del node[path[-1]]
                with self.assertRaises(ValueError):
                    verify_split_receipts(
                        actual, self.reference, verified_confidence_hashes=proof
                    )

    def test_assembler_expected_checks_raw_bits_before_publishing(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, receipts in self.study["splits"].items():
                folder = root / f"norwegian-neural-{split}"
                folder.mkdir()
                for name, value in receipts.items():
                    (folder / f"{name}.json").write_text(
                        json.dumps(value), encoding="utf-8"
                    )
            output = root / "assembled.json"
            argv = [
                "assemble",
                "--directory",
                str(root),
                "--expected",
                str(REFERENCE),
                "--output",
                str(output),
            ]
            with patch("sys.argv", argv):
                main()
                original = output.read_bytes()
                self.assertEqual(json.loads(original), self.study)
                actual, _ = self.measured()
                (root / "norwegian-neural-massive-test/budget.json").write_text(
                    json.dumps(actual["budget"]),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, RAW):
                    main()
                self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
