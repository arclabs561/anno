"""Exercise the three study commands against authored publisher files and private predictions."""

import io
import json
import shutil
import sys
import unittest
from contextlib import ExitStack, redirect_stderr
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nordic_place_confidence as numeric
import nordic_place_review as study
from test_norwegian_place_review_budget import record


def lines(values):
    return b"".join(study.canonical(value) + b"\n" for value in values)


def publisher_fixture(root):
    members, scopes = {}, {}
    private = root / "massive"
    private.mkdir()
    for locale in study.LOCALES:
        records = []
        for partition, split in study.source.massive.SPLIT_NAMES.items():
            # IDs align across translations and are disjoint across partitions.
            base = 4 * study.SPLITS.index(split)
            places = ("Qvøvik", "Sæterhavn" if split == "train" else "Sørblå")
            pairs = [(p, "place_name") for p in places] + [
                ("Jørna", "person"),
                ("vask", None),
            ]
            shard = []
            for i, (text, label) in enumerate(pairs):
                row = {
                    "locale": locale,
                    "id": str(base + i),
                    "partition": partition,
                    "utt": text,
                    "annot_utt": f"[{label} : {text}]" if label else text,
                }
                shard.append(row)
            records.extend(shard)
            scopes[locale, split] = {
                "rows": len(shard),
                "archive_sha256": study.digest("authored archive"),
                "ordered_publisher_ids_sha256": study.sha(
                    lines(r["id"] for r in shard)
                ),
                "ordered_fields_sha256": study.sha(
                    lines([r["id"], r["utt"], r["annot_utt"]] for r in shard)
                ),
            }
        payload = lines(records)
        path = private / f"{locale}.jsonl"
        path.write_bytes(payload)
        members[locale] = {
            "path": path.name,
            "size": len(payload),
            "sha256": study.sha(payload),
        }
        for split in study.SPLITS:
            scopes[locale, split]["member_sha256"] = study.sha(payload)
    return members, scopes


def synthetic_lexicon_binary(path):
    path.write_text(
        f"#!{sys.executable}\n"
        + """import hashlib
import json
import sys
from pathlib import Path

entries = json.loads(Path(sys.argv[1]).read_bytes())
for line in sys.stdin:
    row = json.loads(line)
    text = row["text"]
    found = [{"start": 0, "end": len(text), "type": "LOC", "text": text}] if text.lower() in entries else []
    print(json.dumps({"id": row["id"], "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "baseline_model": "heuristic", "lexicon_model": "lexicon", "baseline": [], "lexicon": found}))
""",
        encoding="utf-8",
    )
    path.chmod(0o700)


class StudyCommands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        cls.root = root
        cls.streams = root / "streams"
        cls.streams.mkdir()
        cls.panels = root / "panels"
        cls.lock_path = root / "lock.json"
        cls.report_path = root / "report.json"
        cls.binary = root / "authored-panel.py"
        synthetic_lexicon_binary(cls.binary)
        members, scopes = publisher_fixture(root)
        stack.enter_context(
            patch.object(
                study, "NORDIC_NUMERIC_REFERENCE", root / "original-anchor.json"
            )
        )
        stack.enter_context(patch.object(study.source, "MEMBERS", members))
        stack.enter_context(patch.object(study.source, "NOTICES", []))
        stack.enter_context(
            patch.object(
                study.source,
                "source_metadata",
                side_effect=lambda loc, split: scopes[loc, split],
            )
        )
        historical, reference = {}, {}
        for locale in study.LOCALES:
            for split in study.SPLITS:
                shard = f"{locale}-{split}"
                rows = study.source.load_split(root, locale, split)
                path = cls.streams / f"nuner-{shard}.jsonl"
                payloads = [
                    record(
                        row,
                        [] if i == 0 else [(0, len(row.text), "LOC", 0.90 - 0.1 * i)],
                    )
                    for i, row in enumerate(rows)
                ]
                path.write_bytes(lines(payloads))
                receipt = study.streams.stream_receipt(
                    rows, path, locale, split, study.digest("native"), "anno fixture"
                )
                if locale != "nb-NO":
                    study.write(cls.streams / f"nuner-{shard}.receipt.json", receipt)
                else:
                    historical[f"massive-{split}"] = {
                        "stock": {"backend": receipt["backend"]},
                        "budget": {
                            k: receipt[k]
                            for k in (
                                "rows",
                                "ordered_source_sha256",
                                "ordered_gold_sha256",
                                "ordered_output_sha256",
                                "ordered_confidence_sha256",
                            )
                        },
                    }
                    reference[f"massive-{split}"] = study.read_stream(path).hashes
        for name, data in [
            ("NORWEGIAN_REFERENCE", historical),
            ("NUMERIC_REFERENCE", reference),
        ]:
            fixture = root / f"{name}.json"
            study.write(fixture, {"splits": data})
            stack.enter_context(patch.object(study, name, fixture))
        cls.inputs = [
            "--cache",
            str(root),
            "--streams",
            str(cls.streams),
            "--panel",
            str(cls.binary),
        ]
        with patch.object(
            study.source, "load_split", wraps=study.source.load_split
        ) as loads:
            study.main(["select", *cls.inputs, "--output", str(cls.lock_path)])
        cls.selection_access = [call.args[1:] for call in loads.call_args_list]
        cls.lock = study.read(cls.lock_path)
        stack.enter_context(
            patch.object(study, "FROZEN_SELECTION_SHA256", cls.lock["selection_sha256"])
        )
        for locale in study.LOCALES:
            for split in study.SPLITS:
                study.main(
                    [
                        "score",
                        *cls.inputs,
                        "--locale",
                        locale,
                        "--split",
                        split,
                        "--lock",
                        str(cls.lock_path),
                        "--output",
                        str(cls.panels / f"{locale}-{split}.json"),
                    ]
                )
        study.main(
            [
                "assemble",
                "--panels",
                str(cls.panels),
                "--lock",
                str(cls.lock_path),
                "--output",
                str(cls.report_path),
            ]
        )
        cls.report = study.read(cls.report_path)

    def test_commands_score_all_rows_with_one_preselected_rule_without_publishing_text(
        self,
    ):
        self.assertEqual(
            self.selection_access, [("nb-NO", "train"), ("nb-NO", "validation")]
        )
        self.assertEqual(self.lock["selected_quota"], 0)
        coverage = self.report["coverage"]
        self.assertEqual(
            (
                coverage["complete_splits"],
                coverage["locale_rows"],
                coverage["distinct_publisher_prompt_ids"],
            ),
            (9, 36, 12),
        )
        self.assertEqual(
            (
                coverage["prospective_test_rows"],
                coverage["prospective_test_prompt_ids"],
            ),
            (8, 4),
        )
        for locale in study.TRANSFER:
            p = self.report["panels"][f"{locale}-test"]
            self.assertEqual(p["selected"], p["quotas"]["0"])
            self.assertEqual(
                (
                    p["reference"]["marked_places_unseen"],
                    p["candidates"]["union_exact"],
                ),
                (1, 2),
            )
            self.assertEqual(
                (p["baseline"]["reviews"], p["selected"]["reviews"]), (3, 4)
            )
            self.assertEqual(p["selected"]["paired"]["gained_seen"], 1)
        self.assertFalse(self.report["transfer_decision"]["promote_mixed_default"])
        for private_text in ("Qvøvik", "Sæterhavn", "Sørblå", "Jørna"):
            self.assertNotIn(private_text, self.report_path.read_text())
            self.assertNotIn(private_text, self.lock_path.read_text())

    def test_forged_selection_incomplete_curves_and_mislabeled_splits_fail(self):
        altered = deepcopy(self.lock)
        altered["selected_quota"] = 25
        altered["selection_sha256"] = study.digest(
            {k: v for k, v in altered.items() if k != "selection_sha256"}
        )
        with self.assertRaisesRegex(ValueError, "decision"):
            study.check_lock(altered)
        substituted = deepcopy(self.lock)
        substituted["validation"]["decision_evidence_sha256"] = "1" * 64
        substituted["selection_sha256"] = study.digest(
            {k: v for k, v in substituted.items() if k != "selection_sha256"}
        )
        with self.assertRaisesRegex(ValueError, "published at"):
            study.check_lock(substituted)
        raw = self.report["panels"]["da-DK-test"]
        with self.assertRaisesRegex(ValueError, "Norwegian validation"):
            study.lock_validation(raw)
        inconsistent = deepcopy(raw)
        q = inconsistent["quotas"]["25"]
        q["paired"].update(retained_unseen=0, gained_unseen=1, lost_unseen=1)
        # Totals still reconcile; a shared unchanged prefix cannot swap hits.
        with self.assertRaisesRegex(ValueError, "selected prefixes"):
            study.verify_panel(inconsistent, "da-DK", "test", self.lock)
        for field in (
            "quotas",
            "selected",
            "role",
            "candidate_rank_hashes",
            "reference",
            "producer",
        ):
            p = deepcopy(raw)
            if field == "quotas":
                del p[field]["125"]
            elif field == "role":
                p[field] = "selection"
            elif field == "selected":
                p[field]["ordered_selection_sha256"] = "0" * 64
            elif field == "candidate_rank_hashes":
                del p[field]["dictionary"]
            else:
                p[field]["private_text"] = "should never be serialized"
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.verify_panel(p, "da-DK", "test", self.lock)

    def test_failed_assembly_preserves_existing_output_and_protected_inputs(self):
        with TemporaryDirectory() as tmp:
            subset = Path(tmp) / "panels"
            shutil.copytree(self.panels, subset)
            out = Path(tmp) / "verified.json"
            out.write_text("previous verified result")
            args = [
                "assemble",
                "--panels",
                str(subset),
                "--lock",
                str(self.lock_path),
                "--output",
                str(out),
            ]
            missing = subset / "sv-SE-test.json"
            missing.unlink()
            with self.assertRaises(FileNotFoundError):
                study.main(args)
            self.assertEqual(out.read_text(), "previous verified result")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                study.main(
                    [
                        "select",
                        *self.inputs,
                        "--output",
                        str(self.streams / "nuner-da-DK-test.jsonl"),
                    ]
                )
            shutil.copy(self.panels / missing.name, missing)
            stale = study.read(missing)
            stale["training"]["ordered_familiar_spellings_sha256"] = "0" * 64
            study.write(missing, stale)
            with self.assertRaisesRegex(ValueError, "dictionary differs"):
                study.main(args)
            self.assertEqual(out.read_text(), "previous verified result")

    def test_numeric_replay_binds_native_payload_ranks_and_selected_identities(self):
        shard = "da-DK-test"
        original = self.streams / f"nuner-{shard}.jsonl"
        previous = self.report["panels"][shard]
        anchor = numeric.profile(study.read_stream(original), previous, shard)
        with TemporaryDirectory() as temp:
            proof_dir = Path(temp)
            reference = {"splits": {}}
            for key, panel in self.report["panels"].items():
                path = self.streams / f"nuner-{key}.jsonl"
                fixed = numeric.profile(study.read_stream(path), panel, key)
                reference["splits"][key] = fixed
                study.write(
                    proof_dir / f"{key}.json", numeric.verify_stream(path, fixed, key)
                )
            expected_witness = proof_dir / "sv-SE-train.json"
            original_witness = expected_witness.read_bytes()
            expected_witness.unlink()
            with self.assertRaises(FileNotFoundError):
                study.verify_report(self.report, self.report, proof_dir, reference)
            shutil.copy(proof_dir / "da-DK-train.json", expected_witness)
            with self.assertRaisesRegex(ValueError, "Numeric proof"):
                study.verify_report(self.report, self.report, proof_dir, reference)
            expected_witness.write_bytes(original_witness)
            raw = [json.loads(line) for line in original.read_bytes().splitlines()]
            raw[1]["entities"][0]["confidence"] += 2**-24
            perturbed = proof_dir / "private.jsonl"
            perturbed.write_bytes(lines(raw))
            proof = numeric.verify_stream(perturbed, anchor, shard)
            study.write(proof_dir / f"{shard}.json", proof)
            actual = deepcopy(self.report)
            panel = actual["panels"][shard]
            panel["ordered_confidence_sha256"] = study.read_stream(perturbed).hashes[
                "ordered_confidence_sha256"
            ]
            self.assertNotEqual(
                panel["ordered_confidence_sha256"],
                previous["ordered_confidence_sha256"],
            )
            panel["producer"]["executable_sha256"] = study.digest("another build")
            with self.assertRaisesRegex(ValueError, "numeric proof"):
                study.verify_report(actual, self.report)
            study.verify_report(actual, self.report, proof_dir, reference)
            for target, field in [
                ("candidate_rank_hashes", "unseen"),
                ("selected", "ordered_selection_sha256"),
                ("producer", "ordered_nonconfidence_payload_sha256"),
                ("candidates", "native_scores"),
            ]:
                changed = deepcopy(actual)
                changed["panels"][shard][target][field] = (
                    1 if target == "candidates" else "0" * 64
                )
                with self.subTest(target=target), self.assertRaises(ValueError):
                    study.verify_report(changed, self.report, proof_dir, reference)
            changed = deepcopy(self.report)
            changed["panels"][shard]["producer"][
                "ordered_nonconfidence_payload_sha256"
            ] = "0" * 64
            with self.assertRaises(ValueError):
                study.verify_report(changed, self.report)

    def test_score_checks_the_canonical_reference_before_replacing_a_result(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(numeric, "source_metadata", study.source.source_metadata),
        ):
            reference_path = Path(temp) / "trusted.json"
            expected = numeric.generate(self.streams, self.report)
            study.write(reference_path, expected)
            output = Path(temp) / "one-panel.json"
            args = [
                "score",
                *self.inputs,
                "--locale",
                "da-DK",
                "--split",
                "test",
                "--lock",
                str(self.lock_path),
                "--output",
                str(output),
            ]
            with patch.object(study, "NORDIC_NUMERIC_REFERENCE", reference_path):
                study.main(args)
                self.assertEqual(
                    study.read(output), self.report["panels"]["da-DK-test"]
                )
                previous = output.read_bytes()
                expected["splits"]["da-DK-test"]["decision_evidence_sha256"] = "1" * 64
                study.write(reference_path, expected)
                with self.assertRaisesRegex(ValueError, "decision_evidence_sha256"):
                    study.main(args)
                self.assertEqual(output.read_bytes(), previous)


class DecisionRules(unittest.TestCase):
    def test_transfer_requires_both_locales_and_a_selected_mix(self):
        baseline = {
            "reviews": 200,
            "correct": 100,
            "correct_unseen": 20,
            "loc_suggestions_touching_person": 2,
        }
        better = {**baseline, "correct": 110, "correct_unseen": 22}
        panels = {
            f"{loc}-test": {
                "baseline": baseline,
                "selected": better,
                "diagnostic": better,
            }
            for loc in study.TRANSFER
        }
        self.assertTrue(study.transfer_decision(panels, 50)["promote_mixed_default"])
        self.assertFalse(study.transfer_decision(panels, None)["promote_mixed_default"])
        # The combined gain stays positive even as one locale breaks the equal-cost rule.
        panels["sv-SE-test"]["selected"] = {**better, "reviews": 201}
        result = study.transfer_decision(panels, 50)
        self.assertTrue(result["locales"]["da-DK"]["selected"]["passes"])
        self.assertFalse(result["locales"]["sv-SE"]["selected"]["passes"])
        self.assertFalse(result["promote_mixed_default"])

    def test_pure_ties_diagnostic_and_no_feasible_mix(self):
        panel = {
            "split": "validation",
            "baseline": {"correct": 10, "correct_unseen": 5},
            "quotas": {
                str(q): {"correct": 9, "correct_unseen": 6} for q in study.QUOTAS
            },
        }
        self.assertIsNone(study.choose_quota(panel))
        self.assertEqual(study.diagnostic_quota(panel), 0)
        panel["quotas"]["0"]["correct"] = 8
        self.assertEqual(study.diagnostic_quota(panel), 25)
        panel["quotas"]["125"] = {"correct": 10, "correct_unseen": 5}
        self.assertIsNone(study.choose_quota(panel))
        self.assertEqual(study.diagnostic_quota(panel), 125)

    def test_each_transfer_constraint_can_independently_block_adoption(self):
        base = {
            "reviews": 200,
            "correct": 100,
            "correct_unseen": 20,
            "loc_suggestions_touching_person": 1,
        }
        passing = {**base, "correct_unseen": 21}
        self.assertTrue(study.criteria(base, passing)["passes"])
        for field, value in {
            "reviews": 199,
            "correct": 99,
            "correct_unseen": 20,
            "loc_suggestions_touching_person": 2,
        }.items():
            with self.subTest(field=field):
                self.assertFalse(
                    study.criteria(base, {**passing, field: value})["passes"]
                )


if __name__ == "__main__":
    unittest.main()
