"""Confidence witnesses must cover every native entity and preserve paid review identities."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import confidence_replay as numeric
import nordic_place_confidence as witness
from norwegian_review_transfer import SourceRow
from place_review_mix import evaluate_split, fit_training
from test_norwegian_place_review_budget import record

SHARD = "nb-NO-validation"


def sample(locale="nb-NO", split="validation"):
    cohort = f"MASSIVE {locale}"
    rows = [
        SourceRow(
            cohort,
            split,
            "private-A",
            "ø å Jo",
            (),
            ((0, 1, "place_name"), (2, 3, "place_name"), (4, 6, "person")),
        ),
        SourceRow(cohort, split, "private-B", f"empty {locale} {split}", (), ()),
    ]
    records = [
        record(
            rows[0],
            [(0, 1, "LOC", 0.8125), (2, 3, "LOC", 0.8125), (4, 6, "PER", 0.625)],
        ),
        record(rows[1], []),
    ]
    return rows, records


class NordicConfidenceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.rows, self.original = sample()
        self.panel = self.review(self.rows, self.original)
        self.path = self.directory / f"nuner-{SHARD}.jsonl"
        self.anchor = witness.profile(numeric.read_stream(self.path), self.panel, SHARD)

    def write_stream(self, records, shard=SHARD):
        path = self.directory / f"nuner-{shard}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
        )
        return path

    def review(self, rows, records, shard=SHARD):
        locale = rows[0].cohort.split()[1]
        train = SourceRow(rows[0].cohort, "train", "private-train", "x", (), ())
        measured = evaluate_split(
            rows,
            records,
            [()] * len(rows),
            fit_training([train]),
            budget=1,
            quotas=(0, 1),
        )
        private = numeric.read_stream(self.write_stream(records, shard))
        return {
            **measured,
            "locale": locale,
            "source": {"rows": len(rows)},
            "producer": {witness.PAYLOAD: private.hashes[witness.PAYLOAD]},
        }

    def test_exact_bounded_bitwise_and_witness_linkage(self):
        exact = witness.verify_stream(
            self.path, self.anchor, SHARD, strict_bitwise=True
        )
        self.assertEqual(
            (exact["status"], exact["rows"], exact["scores"]), ("exact", 2, 3)
        )
        witness.validate_proof(exact, self.anchor, self.panel, self.panel, SHARD)
        changed = deepcopy(self.original)
        changed[0]["entities"][2]["confidence"] += 1 / numeric.UNIT
        actual = self.review(self.rows, changed)
        proof = witness.verify_stream(self.path, self.anchor, SHARD)
        self.assertEqual(proof["status"], "bounded")
        self.assertEqual(proof["measured_confidence_sha256"], actual[witness.RAW])
        witness.validate_proof(proof, self.anchor, actual, self.panel, SHARD)
        with self.assertRaisesRegex(ValueError, "raw binary32"):
            witness.verify_stream(self.path, self.anchor, SHARD, strict_bitwise=True)
        for field, value in (
            ("scores", True),
            ("rows", 1),
            ("anchor_sha256", "0" * 64),
            (witness.BINS, "0" * 64),
            ("split", "da-DK-test"),
            ("absolute_difference_strictly_below", 0.1),
            ("status", "exact"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "proof"):
                witness.validate_proof(
                    {**proof, field: value}, self.anchor, actual, self.panel, SHARD
                )
        with self.assertRaisesRegex(ValueError, "proof"):
            witness.validate_proof(proof, self.anchor, self.panel, self.panel, SHARD)
        with self.assertRaisesRegex(ValueError, "raw confidence"):
            witness.validate_proof(proof, self.anchor, actual, actual, SHARD)

    def test_one_ulp_reorders_equal_yield_reviews_inside_the_same_bins(self):
        changed = deepcopy(self.original)
        changed[0]["entities"][1]["confidence"] += 1 / numeric.UNIT
        actual = self.review(self.rows, changed)
        original_queue, new_queue = (
            self.panel["baseline"].copy(),
            actual["baseline"].copy(),
        )
        self.assertNotEqual(
            original_queue.pop("ordered_selection_sha256"),
            new_queue.pop("ordered_selection_sha256"),
        )
        self.assertEqual(original_queue, new_queue)
        proof = witness.verify_stream(self.write_stream(changed), self.anchor, SHARD)
        self.assertEqual(proof["status"], "bounded")
        with self.assertRaisesRegex(ValueError, witness.DECISIONS):
            witness.validate_proof(proof, self.anchor, actual, self.panel, SHARD)

    def test_full_bin_width_on_a_non_location_fails_with_identical_paid_queues(self):
        changed = deepcopy(self.original)
        changed[0]["entities"][2]["confidence"] += 2**-16
        self.assertEqual(
            witness.decision_digest(self.review(self.rows, changed)),
            witness.decision_digest(self.panel),
        )
        with self.assertRaisesRegex(ValueError, "original bin"):
            witness.verify_stream(self.write_stream(changed), self.anchor, SHARD)

    def test_source_row_order_typed_output_order_and_nonconfidence_payload(self):
        changed = deepcopy(self.original)
        changed[0]["entities"].reverse()
        payload = deepcopy(self.original)
        payload[0]["entities"][0]["negated"] = False
        for records, field in (
            (self.original[::-1], witness.SOURCE),
            (changed, witness.TYPED),
            (payload, witness.PAYLOAD),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                witness.verify_stream(self.write_stream(records), self.anchor, SHARD)

    def test_cli_anchors_nine_independent_panels_and_emits_one_direct_proof(self):
        def run(*args):
            witness.main([str(arg) for arg in args])

        panels = {}
        for shard, (locale, split) in witness.SHARDS.items():
            rows, records = sample(locale, split)
            panels[shard] = self.review(rows, records, shard)
        study = self.directory / "study.json"
        reference = self.directory / "reference.json"
        captures = self.directory / "captures"
        assembled = self.directory / "from-ci.json"
        out = self.directory / "proofs" / f"{SHARD}.json"
        study.write_text(json.dumps({"panels": panels}), encoding="utf-8")
        with patch.object(witness, "source_metadata", return_value={"rows": 2}):
            run(
                "generate",
                "--study",
                study,
                "--streams",
                self.directory,
                "--out",
                reference,
            )
            for shard, (locale, split) in witness.SHARDS.items():
                panel_path = self.directory / f"panel-{shard}.json"
                panel_path.write_text(json.dumps(panels[shard]), encoding="utf-8")
                run(
                    "capture",
                    "--panel",
                    panel_path,
                    "--locale",
                    locale,
                    "--split",
                    split,
                    "--streams",
                    self.directory,
                    "--out",
                    captures / f"{shard}.json",
                )
            run("assemble", "--anchors", captures, "--study", study, "--out", assembled)
            self.assertEqual(assembled.read_bytes(), reference.read_bytes())
            run(
                "verify",
                "--locale",
                "nb-NO",
                "--split",
                "validation",
                "--reference",
                reference,
                "--streams",
                self.directory,
                "--out",
                out,
                "--strict-bitwise",
            )
            aggregate = witness.read_reference(reference)
            self.assertEqual(len(aggregate["splits"]), 9)
            proof = json.loads(out.read_bytes())
            witness.validate_proof(
                proof, aggregate["splits"][SHARD], panels[SHARD], panels[SHARD], SHARD
            )
            for public in (reference, out, *captures.iterdir()):
                self.assertNotIn(b"private-", public.read_bytes())
            bad_panel = deepcopy(panels[SHARD])
            bad_panel[witness.RAW] = "c" * 64
            with self.assertRaisesRegex(ValueError, "raw confidence"):
                witness.assemble(captures, {"panels": {**panels, SHARD: bad_panel}})
            path = captures / f"{SHARD}.json"
            capture = json.loads(path.read_bytes())
            capture["anchor"][witness.BINS] = "a" * 64
            path.write_text(json.dumps(capture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "captured anchor fingerprint"):
                witness.assemble(captures, {"panels": panels})
            path.write_bytes((captures / "da-DK-validation.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "original numeric capture"):
                witness.assemble(captures, {"panels": panels})
            wrong_rows, wrong_records = sample("da-DK", "validation")
            self.write_stream(wrong_records, SHARD)
            self.assertNotEqual(self.rows[1].text, wrong_rows[1].text)
            with self.assertRaisesRegex(ValueError, witness.SOURCE):
                witness.generate(self.directory, {"panels": panels})


if __name__ == "__main__":
    unittest.main()
