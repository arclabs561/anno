"""Compare aggregate replays and certify CPU score drift from observed native streams."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from english_ner_source_replay import canonical, sha
from norwegian_review_transfer import SourceRow
from place_boundary_review import decision, measure, query_overlap
from place_boundary_streams import _inspect
from place_boundary_verify import EVAL, PANELS, digest, read, verify
from test_norwegian_place_review_budget import record


def score_fixture(template, rows, records, path):
    source = template["native_evidence"]["source"]
    backend = template["native_evidence"]["backend"]
    raw = b"".join(canonical(row) + b"\n" for row in records)
    path.write_bytes(raw)
    _, receipt = _inspect(
        rows, source, raw, backend["executable_sha256"], backend["version"]
    )
    return {
        **measure(rows, records, person_annotations=False, training_spellings=()),
        "native_evidence": receipt,
        "training_source_sha256": template["training_source_sha256"],
        "query_overlap_with_training": query_overlap([], rows),
    }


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

    def test_all_differing_counts_scores_types_and_ranks_are_reported_together(self):
        original = self.study["secondary"]
        measured = deepcopy(original)
        measured["native_evidence"]["backend"]["executable_sha256"] = "d" * 64
        for container in (measured, measured["native_evidence"]):
            container["ordered_confidence_sha256"] = "e" * 64
        measured["paid"]["candidate"]["correct"] -= 1
        measured["paid"]["gained"] = False  # Python compares False equal to 0.
        measured["pool"]["baseline"]["ordered_spans_sha256"] = "f" * 64
        del measured["native_evidence"]["ordered_ids_sha256"]
        with self.assertRaises(ValueError) as failure:
            verify("atis", self.study, measured)
        paths = {
            line.split(" ", 1)[0]: line
            for line in str(failure.exception).splitlines()[1:]
        }
        expected_paths = (
            "native_evidence.ordered_confidence_sha256",
            "ordered_confidence_sha256",
            "paid.candidate.correct",
            "paid.gained",
            "pool.baseline.ordered_spans_sha256",
            "native_evidence.ordered_ids_sha256",
        )
        self.assertEqual(set(paths), {"panel." + path for path in expected_paths})
        for field in (
            "native_evidence.ordered_confidence_sha256",
            "ordered_confidence_sha256",
        ):
            self.assertIn(
                f"expected={original['ordered_confidence_sha256']} measured={'e' * 64}",
                paths["panel." + field],
            )
        correct = original["paid"]["candidate"]["correct"]
        self.assertIn(
            f"expected={correct} measured={correct - 1}",
            paths["panel.paid.candidate.correct"],
        )
        self.assertIn("expected=0 measured=<bool>", paths["panel.paid.gained"])
        self.assertIn(
            "measured=<missing>", paths["panel.native_evidence.ordered_ids_sha256"]
        )

    def test_cli_failure_never_prints_names_or_values_from_unpublished_fields(self):
        reference = deepcopy(self.study)
        original = reference["secondary"]
        secret_key, secret_value = "private-query-as-key", "unpublished private query"
        original["native_evidence"][secret_key] = secret_value
        measured = deepcopy(original)
        measured["native_evidence"][secret_key] += "?"
        measured["native_evidence"]["second-" + secret_key] = {"query": secret_value}
        backend = measured["native_evidence"]["backend"]
        backend["input"] = secret_value
        backend["prompts"][1] = secret_value
        backend["prompts"].append(secret_value)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reference").write_text(json.dumps(reference), encoding="utf-8")
            (root / "panel").write_text(json.dumps(measured), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("place_boundary_verify.py")),
                    "--corpus",
                    "atis",
                    "--reference",
                    str(root / "reference"),
                    "--panel",
                    str(root / "panel"),
                    "--output",
                    str(root / "verified"),
                ],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertFalse((root / "verified").exists())
        logs = completed.stdout + completed.stderr
        self.assertIn("native_evidence.<unlisted fields> (2)", logs)
        self.assertIn("backend.input expected=<str> measured=<str>", logs)
        self.assertIn("backend.prompts[1] expected=<str> measured=<str>", logs)
        self.assertIn("backend.prompts.<unexpected items> (1)", logs)
        self.assertNotIn(secret_key, logs)
        self.assertNotIn(secret_value, logs)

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


class FileBackedEnglishVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from place_boundary_confidence import anchors_for

        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        cls.study = read(EVAL / "place-boundary-review.json")
        cls.rows = {}
        cls.records = {}
        cls.paths = {}
        for corpus, role in PANELS.items():
            original = cls.study[role]
            # Use generated text at each expected input position. Two tied LOCs
            # enter both queues and one PER can move without affecting either.
            rows = [
                SourceRow(
                    original["cohort"],
                    "test",
                    f"{corpus}/test/{i}",
                    "A B C",
                    (),
                    ((0, 1, "place_name"), (2, 3, "place_name")) if i == 0 else (),
                )
                for i in range(original["rows"])
            ]
            cls.rows[corpus] = rows
            cls.records[corpus] = [
                record(
                    row,
                    [(0, 1, "LOC", 0.8125), (2, 3, "LOC", 0.8125), (4, 5, "PER", 0.625)]
                    if i == 0
                    else [],
                )
                for i, row in enumerate(rows)
            ]
            path = cls.paths[corpus] = cls.root / f"{corpus}.jsonl"
            cls.study[role] = cls.score(corpus, cls.records[corpus], path)
        cls.study["decision"] = decision(cls.study)
        cls.anchor_path = cls.root / "anchors.json"
        cls.anchor_path.write_text(
            json.dumps(anchors_for(cls.study, cls.paths)), encoding="utf-8"
        )

    @classmethod
    def score(cls, corpus, records, path):
        return score_fixture(cls.study[PANELS[corpus]], cls.rows[corpus], records, path)

    def changed(self, path, entity, delta):
        records = deepcopy(self.records["atis"])
        records[0]["entities"][entity]["confidence"] += delta
        return self.score("atis", records, path)

    def certify(self, panel, path, **options):
        return verify(
            "atis",
            self.study,
            panel,
            predictions=path,
            confidence_reference=self.anchor_path,
            **options,
        )

    def test_native_proof_and_v2_receipt_distinguish_bounded_and_exact(self):
        original = self.study["secondary"]
        exact = self.certify(original, self.paths["atis"], strict_bitwise=True)
        self.assertEqual(exact["schema"], "anno.place-boundary-source-verification/v2")
        self.assertEqual(exact["confidence_proof"]["status"], "exact")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "observed.jsonl"
            bounded = self.changed(path, 2, 2**-24)
            result = self.certify(bounded, path)
            proof = result["confidence_proof"]
            self.assertEqual(proof["status"], "bounded")
            self.assertEqual(proof["scores"], 3)
            self.assertEqual(proof["absolute_difference_strictly_below"], 2**-16)
            for prefix, panel in (("reference", original), ("measured", bounded)):
                self.assertEqual(
                    proof[f"{prefix}_confidence_sha256"],
                    panel["ordered_confidence_sha256"],
                )
                self.assertEqual(
                    proof[f"{prefix}_predictions_file_sha256"],
                    panel["native_evidence"]["predictions_file_sha256"],
                )
            self.assertEqual(
                exact["ordered_review_spans_sha256"],
                result["ordered_review_spans_sha256"],
            )
            with self.assertRaisesRegex(ValueError, "ordered_confidence_sha256"):
                self.certify(bounded, path, strict_bitwise=True)
            with self.assertRaisesRegex(ValueError, "ordered_confidence_sha256"):
                verify("atis", self.study, bounded)
            with self.assertRaisesRegex(ValueError, "requires"):
                verify(
                    "atis", self.study, bounded, confidence_reference=self.anchor_path
                )

    def test_equal_scores_require_equal_jsonl_bytes_even_if_all_queues_match(self):
        original = self.study["secondary"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "equivalent.jsonl"
            raw = self.paths["atis"].read_bytes().replace(b"\n", b" \n", 1)
            path.write_bytes(raw)
            measured = deepcopy(original)
            measured["native_evidence"]["predictions_file_sha256"] = sha(raw)
            with self.assertRaisesRegex(ValueError, "predictions_file_sha256"):
                self.certify(measured, path)
            # Claiming the original checksum for altered bytes must fail as well.
            with self.assertRaises(ValueError):
                self.certify(original, path)

    def test_bounded_scores_cannot_hide_a_reordered_queue_or_an_outside_score(self):
        original = self.study["secondary"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "observed.jsonl"
            changed = self.changed(path, 1, 2**-24)
            with self.assertRaises(ValueError) as error:
                self.certify(changed, path)
            for stage in ("pool", "paid"):
                for arm in ("baseline", "candidate"):
                    self.assertEqual(
                        original[stage][arm]["correct"], changed[stage][arm]["correct"]
                    )
                    self.assertIn(
                        f"{stage}.{arm}.ordered_spans_sha256", str(error.exception)
                    )
            outside = self.changed(path, 2, 2**-16)
            self.assertEqual(outside["paid"], original["paid"])
            with self.assertRaises(ValueError):
                self.certify(outside, path)

    def test_missing_or_unrelated_anchors_and_streams_cannot_certify_a_panel(self):
        from place_boundary_confidence import anchors_for

        original = self.study["secondary"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            different = root / "alternate.jsonl"
            alternate = {**self.study, "secondary": self.changed(different, 2, 2**-24)}
            other_anchors = anchors_for(alternate, {**self.paths, "atis": different})
            other = root / "alternate.json"
            other.write_text(json.dumps(other_anchors), encoding="utf-8")
            for stream, anchors in (
                (root / "missing-stream", self.anchor_path),
                (self.paths["atis"], root / "missing-reference"),
                (self.paths["restaurant"], self.anchor_path),
                (self.paths["atis"], other),
            ):
                with (
                    self.subTest(stream=stream.name, anchors=anchors.name),
                    self.assertRaises(ValueError),
                ):
                    verify(
                        "atis",
                        self.study,
                        original,
                        predictions=stream,
                        confidence_reference=anchors,
                    )

    def test_cli_certifies_observed_file_and_keeps_previous_receipt_on_strict_failure(
        self,
    ):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream, panel, study, output = (
                root / name for name in ("stream", "panel", "study", "receipt")
            )
            observed = self.changed(stream, 2, 2**-24)
            panel.write_text(json.dumps(observed), encoding="utf-8")
            study.write_text(json.dumps(self.study), encoding="utf-8")
            command = [
                sys.executable,
                str(Path(__file__).with_name("place_boundary_verify.py")),
                "--corpus",
                "atis",
                "--reference",
                str(study),
                "--panel",
                str(panel),
                "--predictions",
                str(stream),
                "--confidence-reference",
                str(self.anchor_path),
            ]
            subprocess.run(
                [*command, "--output", str(output)], capture_output=True, check=True
            )
            original = output.read_bytes()
            self.assertEqual(read(output)["confidence_proof"]["status"], "bounded")
            strict = subprocess.run(
                [*command, "--output", str(output), "--strict-bitwise"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(strict.returncode, 0)
            self.assertIn("ordered_confidence_sha256", strict.stderr)
            self.assertEqual(output.read_bytes(), original)
            for protected in (self.anchor_path, stream):
                previous = protected.read_bytes()
                refused = subprocess.run(
                    [*command, "--output", str(protected)],
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(refused.returncode, 0)
                self.assertEqual(protected.read_bytes(), previous)


class TailOrderVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import atis_boundary_source
        import mit_restaurant_places
        import place_boundary_ranks as ranks
        from place_boundary_confidence import anchors_for
        from place_boundary_review import EXTERNAL

        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.root = Path(work.name)
        cls.study = read(EVAL / "place-boundary-review.json")
        cls.sources, cls.streams, cls.rows, cls.records = {}, {}, {}, {}
        publishers = {
            "atis": (
                atis_boundary_source,
                b"BOS A B C EOS\tO B-city_name B-city_name O atis_flight\n",
            ),
            "restaurant": (
                mit_restaurant_places,
                b"B-Location\tA\nB-Location\tB\nO\tC\n\n",
            ),
        }
        for corpus, (adapter, example) in publishers.items():
            key = PANELS[corpus]
            panel = cls.study[key]
            raw = example * 205
            pin = {
                **adapter.SCOPES["test"],
                "rows": 205,
                "bytes": len(raw),
                "sha256": sha(raw),
            }
            cls.enterClassContext(patch.dict(adapter.SCOPES, {"test": pin}))
            cls.enterClassContext(
                patch.dict(
                    EXTERNAL,
                    {
                        key: (
                            pin["dataset"],
                            205,
                            pin["sha256"],
                            panel["training_source_sha256"],
                        )
                    },
                )
            )
            panel["native_evidence"]["source"] = pin
            source = cls.sources[corpus] = cls.root / f"{corpus}.source"
            source.write_bytes(raw)
            rows = cls.rows[corpus] = adapter.load_split(source, "test")
            # Ranks 199–201 tie across the budget. Ranks 202 and 203 tie wholly below it.
            scores = [0.9375] * 198 + [0.8125] * 3 + [0.75] * 2
            records = cls.records[corpus] = [
                record(row, [(0, 1, "LOC", scores[i])] if i < len(scores) else [])
                for i, row in enumerate(rows)
            ]
            stream = cls.streams[corpus] = cls.root / f"{corpus}.jsonl"
            cls.study[key] = score_fixture(panel, rows, records, stream)
        cls.study["decision"] = decision(cls.study)
        panels = {c: cls.study[key] for c, key in PANELS.items()}
        cls.enterClassContext(
            patch.object(
                ranks,
                "PUBLISHED_PANELS",
                {c: digest(panel) for c, panel in panels.items()},
            )
        )
        rank_anchors = ranks.build_anchors(panels, cls.sources, cls.streams)
        cls.enterClassContext(
            patch.object(ranks, "PUBLISHED_ANCHORS_SHA256", digest(rank_anchors))
        )
        cls.ranks = cls.root / "ranks.json"
        cls.ranks.write_text(json.dumps(rank_anchors), encoding="utf-8")
        cls.numeric = cls.root / "confidence.json"
        cls.numeric.write_text(
            json.dumps(anchors_for(cls.study, cls.streams)), encoding="utf-8"
        )

    def rescore(self, path, row_index, delta=2**-24, *, relocate=False):
        records = deepcopy(self.records["atis"])
        entity = records[row_index]["entities"][0]
        entity["confidence"] += delta
        if relocate:
            entity.update(start=2, end=3, text="B")
        return score_fixture(self.study["secondary"], self.rows["atis"], records, path)

    def certify(self, measured, path, **overrides):
        options = {
            "predictions": path,
            "confidence_reference": self.numeric,
            "report_tail_order": True,
            "source": self.sources["atis"],
            "rank_reference": self.ranks,
        }
        return verify("atis", self.study, measured, **{**options, **overrides})

    def test_v3_reports_the_real_tail_order_and_preserves_both_earlier_contracts(self):
        original = self.study["secondary"]
        exact = self.certify(original, self.streams["atis"], strict_bitwise=True)
        self.assertTrue(exact["rank_proof"]["full_order_identical"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.jsonl"
            measured = self.rescore(path, 202)
            result = self.certify(measured, path)
            self.assertEqual(
                result["schema"], "anno.place-boundary-source-verification/v3"
            )
            numeric, ranks = result["confidence_proof"], result["rank_proof"]
            self.assertEqual(numeric["status"], "bounded")
            self.assertEqual(numeric["rank_proof_sha256"], digest(ranks))
            self.assertFalse(ranks["full_order_identical"])
            for arm, evidence in ranks["arms"].items():
                self.assertEqual(
                    evidence["reference_membership_sha256"],
                    evidence["measured_membership_sha256"],
                )
                self.assertEqual(
                    evidence["reference_paid_order_sha256"],
                    evidence["measured_paid_order_sha256"],
                )
                old, new = (
                    p["pool"][arm]["ordered_spans_sha256"] for p in (original, measured)
                )
                self.assertNotEqual(old, new)
                self.assertEqual(
                    (
                        evidence["reference_full_order_sha256"],
                        evidence["measured_full_order_sha256"],
                    ),
                    (old, new),
                )
                self.assertEqual(
                    result["ordered_review_spans_sha256"]["pool"][arm], new
                )
                self.assertEqual(
                    [(b["first"], b["last"]) for b in evidence["changed_rank_blocks"]],
                    [(201, 203)],
                )
            with self.assertRaisesRegex(
                ValueError, "pool.baseline.ordered_spans_sha256"
            ):
                verify(
                    "atis",
                    self.study,
                    measured,
                    predictions=path,
                    confidence_reference=self.numeric,
                )
            with self.assertRaisesRegex(ValueError, "ordered_confidence_sha256"):
                self.certify(measured, path, strict_bitwise=True)

    def test_paid_reorder_replacement_and_tail_membership_fail_even_at_constant_yield(
        self,
    ):
        original = self.study["secondary"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.jsonl"
            for name, index, relocate in (
                ("paid order", 1, False),
                ("paid replacement", 200, False),
                ("different unpaid span", 202, True),
            ):
                measured = self.rescore(path, index, relocate=relocate)
                with self.subTest(change=name):
                    for arm in ("baseline", "candidate"):
                        self.assertEqual(
                            measured["paid"][arm]["correct"],
                            original["paid"][arm]["correct"],
                        )
                    with self.assertRaises(ValueError):
                        self.certify(measured, path)
            with self.assertRaises(ValueError):
                self.certify(self.rescore(path, 202, delta=2**-16), path)

    def test_cli_report_writes_the_two_measured_full_rank_digests(self):
        from place_boundary_verify import main

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream, panel, reference, output = (
                root / name for name in ("native", "panel", "study", "report")
            )
            measured = self.rescore(stream, 202)
            panel.write_text(json.dumps(measured), encoding="utf-8")
            reference.write_text(json.dumps(self.study), encoding="utf-8")
            arguments = [
                "place_boundary_verify.py",
                "--corpus",
                "atis",
                "--panel",
                str(panel),
                "--reference",
                str(reference),
                "--predictions",
                str(stream),
                "--confidence-reference",
                str(self.numeric),
                "--report-tail-order",
                "--source",
                str(self.sources["atis"]),
                "--rank-reference",
                str(self.ranks),
                "--output",
                str(output),
            ]
            with patch.object(sys, "argv", arguments):
                main()
            saved = read(output)
            self.assertFalse(saved["rank_proof"]["full_order_identical"])
            for arm in ("baseline", "candidate"):
                self.assertEqual(
                    saved["ordered_review_spans_sha256"]["pool"][arm],
                    measured["pool"][arm]["ordered_spans_sha256"],
                )

    def test_cannot_substitute_a_panel_hash_a_forged_ledger_or_unpinned_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "native.jsonl"
            measured = self.rescore(path, 202)
            claimed = deepcopy(measured)
            claimed["pool"]["baseline"]["ordered_spans_sha256"] = self.study[
                "secondary"
            ]["pool"]["baseline"]["ordered_spans_sha256"]
            with self.assertRaises(ValueError):
                self.certify(claimed, path)
            source = root / "source"
            source.write_bytes(
                self.sources["atis"].read_bytes().replace(b"BOS A", b"BOS B", 1)
            )
            with self.assertRaises(ValueError):
                self.certify(measured, path, source=source)
            ledger = read(self.ranks)
            forged = root / "forged.json"
            # Replace a real rank commitment with another valid SHA without changing the schema.
            old = self.study["secondary"]["pool"]["baseline"]["ordered_spans_sha256"]
            serialized = json.dumps(ledger)
            self.assertIn(old, serialized)
            forged.write_text(serialized.replace(old, "e" * 64), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.certify(measured, path, rank_reference=forged)
            for options in (
                {"source": None},
                {"predictions": None},
                {"report_tail_order": False},
            ):
                with (
                    self.subTest(options=options),
                    self.assertRaisesRegex(ValueError, "requires?|require"),
                ):
                    self.certify(measured, path, **options)


if __name__ == "__main__":
    unittest.main()
