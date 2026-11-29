import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import confidence_replay as numeric
import place_boundary_confidence as confidence
from english_ner_source_replay import canonical, sha
from nordic_place_confidence import BINS, DECISIONS, PAYLOAD, RAW, verify_stream
from nordic_place_review import digest, write
from norwegian_review_transfer import SourceRow
from place_boundary_review import EXTERNAL, measure, query_overlap
from place_boundary_streams import _inspect


class EnglishConfidence(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.panels, self.paths, self.rows, self.records, self.scopes = (
            {},
            {},
            {},
            {},
            {},
        )
        self.enterContext(patch.dict(EXTERNAL))
        for corpus, count in (("restaurant", 3), ("atis", 2)):
            key = confidence.PANELS[corpus]
            dataset = EXTERNAL[key][0]
            rows = tuple(
                SourceRow(
                    dataset,
                    "test",
                    f"authored-{corpus}-{i}",
                    "A in B",
                    (),
                    ((0, 1, "place_name"), (5, 6, "place_name")),
                )
                for i in range(count)
            )
            source_hash = sha(canonical([r.identity for r in rows]))
            EXTERNAL[key] = dataset, count, source_hash, sha(b"authored training data")
            self.rows[corpus] = rows
            self.scopes[corpus] = {
                "dataset": dataset,
                "split": "test",
                "rows": count,
                "sha256": source_hash,
                "reconstruction": "Authored test strings",
            }
            self.records[corpus] = []
            for i, row in enumerate(rows):
                entities = (
                    [
                        {
                            "start": a,
                            "end": b,
                            "text": row.text[a:b],
                            "type": kind,
                            "confidence": 0.75,
                        }
                        for a, b, kind in ((0, 1, "LOC"), (2, 4, "ORG"), (5, 6, "LOC"))
                    ]
                    if i == 0
                    else []
                )
                self.records[corpus].append(
                    {
                        "id": row.identity,
                        "model": "nuner",
                        "runtime_model": "nuner",
                        "text_length": len(row.text),
                        "source_sha256": sha(row.text.encode()),
                        "entity_count": len(entities),
                        "entities": entities,
                    }
                )
            self.panels[key], self.paths[corpus] = self.observe(
                corpus, self.records[corpus], "original"
            )
        self.anchors = confidence.anchors_for(self.panels, self.paths)

    def observe(self, corpus, records, name="measured"):
        scope, rows = self.scopes[corpus], self.rows[corpus]
        path = self.directory / f"{corpus}-{name}.jsonl"
        raw = b"".join(canonical(record) + b"\n" for record in records)
        path.write_bytes(raw)
        observed, evidence = _inspect(
            rows, scope, raw, sha(b"authored executable"), "anno fixture"
        )
        panel = measure(
            rows, observed, person_annotations=False, training_spellings=frozenset()
        )
        return {
            **panel,
            "native_evidence": evidence,
            "training_source_sha256": EXTERNAL[confidence.PANELS[corpus]][3],
            "query_overlap_with_training": query_overlap((), rows),
        }, path

    def prove(self, measured, path, **options):
        return confidence.prove(
            "atis",
            self.panels["secondary"],
            measured,
            path,
            self.anchors,
            **options,
        )

    def adjust(self, index, delta):
        trial = deepcopy(self.records["atis"])
        trial[0]["entities"][index]["confidence"] += delta
        return self.observe("atis", trial)

    def reorder_tail(self):
        text = " ".join(["A"] * 203)
        first, second = self.rows["atis"]
        self.rows["atis"] = (
            replace(first, text=text, spans=((0, 1, "place_name"),)),
            second,
        )
        items = [
            {
                "start": 2 * i,
                "end": 2 * i + 1,
                "text": "A",
                "type": "LOC",
                "confidence": 0.875 if i < 200 else 0.75,
            }
            for i in range(203)
        ]
        records = deepcopy(self.records["atis"])
        records[0].update(
            text_length=len(text),
            source_sha256=sha(text.encode()),
            entities=items,
            entity_count=len(items),
        )
        self.panels["secondary"], self.paths["atis"] = self.observe(
            "atis", records, "original-tail"
        )
        self.anchors = confidence.anchors_for(self.panels, self.paths)
        items[201]["confidence"] += 2**-24
        return self.observe("atis", records)

    def test_only_explicit_rank_comparison_preserves_both_changed_full_decisions(self):
        measured, path = self.reorder_tail()
        reference = self.panels["secondary"]
        self.assertEqual(reference["paid"], measured["paid"])
        self.assertEqual(measured["paid"]["baseline"]["suggestions"], 200)
        with self.assertRaisesRegex(ValueError, "rankings"):
            self.prove(measured, path)
        # The source reader has its own full replay tests. Isolate the numeric
        # contract here after the rank validator has accepted its evidence.
        witness = {"full_order_identical": False}
        source = self.directory / "authored-source"
        evidence = {"rank_proof": witness, "rank_anchors": {}, "rank_source": source}
        with (
            patch("place_boundary_ranks.validate_proof", autospec=True) as validate,
            patch(
                "place_boundary_ranks.prove_ranks", autospec=True, return_value=witness
            ) as replay,
        ):
            proof = self.prove(measured, path, **evidence)
        validate.assert_called_once_with("atis", reference, measured, witness, {})
        replay.assert_called_once_with("atis", reference, measured, source, path, {})
        self.assertEqual(proof["schema"], confidence.RANK_PROOF_SCHEMA)
        self.assertEqual(proof["status"], "bounded")
        self.assertFalse(proof["full_order_identical"])
        self.assertEqual(proof["rank_proof_sha256"], digest(witness))
        self.assertNotIn(DECISIONS, proof)
        for side, panel in (("reference", reference), ("measured", measured)):
            self.assertEqual(
                proof[f"{side}_decision_evidence_sha256"],
                confidence.decision_digest(panel),
            )
            self.assertEqual(
                proof[f"{side}_paid_decision_evidence_sha256"],
                confidence.paid_decision_digest(panel),
            )
            self.assertEqual(proof[f"{side}_panel_sha256"], digest(panel))
        self.assertEqual(
            proof["reference_decision_evidence_sha256"],
            self.anchors["splits"]["atis"][DECISIONS],
        )
        self.assertNotEqual(
            proof["reference_decision_evidence_sha256"],
            proof["measured_decision_evidence_sha256"],
        )
        self.assertEqual(
            proof["reference_paid_decision_evidence_sha256"],
            proof["measured_paid_decision_evidence_sha256"],
        )
        with self.assertRaisesRegex(ValueError, "binary32"):
            self.prove(measured, path, **evidence, strict=True)

    def test_rank_diagnostics_cannot_hide_other_scientific_or_native_changes(self):
        measured, path = self.reorder_tail()
        witness = {"full_order_identical": False}
        evidence = {
            "rank_proof": witness,
            "rank_anchors": {},
            "rank_source": self.directory / "authored-source",
        }
        # Even a positive result from the separate rank validator cannot authorize
        # any other change to the study or falsely declare exact scores reordered.
        with (
            patch("place_boundary_ranks.validate_proof", autospec=True),
            patch(
                "place_boundary_ranks.prove_ranks", autospec=True, return_value=witness
            ),
        ):
            for location, replacement in (
                (
                    ("paid", "candidate", "ordered_spans_sha256"),
                    sha(b"other paid order"),
                ),
                (("pool", "baseline", "correct"), 9),
                (("paid", "gained"), False),
                (("marked_places",), 50),
                (("native_evidence", "backend", "version"), "unrecorded"),
            ):
                altered = deepcopy(measured)
                target = altered
                for key in location[:-1]:
                    target = target[key]
                target[location[-1]] = replacement
                with (
                    self.subTest(location=location),
                    self.assertRaisesRegex(ValueError, "nonconfidence evidence"),
                ):
                    self.prove(altered, path, **evidence)
            altered = deepcopy(self.panels["secondary"])
            altered["pool"] = measured["pool"]
            with self.assertRaisesRegex(ValueError, "Identical English scores"):
                self.prove(altered, self.paths["atis"], **evidence)
            with self.assertRaisesRegex(
                ValueError, "private source and prediction replay"
            ):
                self.prove(
                    measured,
                    path,
                    **{
                        **evidence,
                        "rank_proof": {**witness, "changed_block": "invented"},
                    },
                )
        with self.assertRaises(ValueError):
            self.prove(measured, path, **evidence)
        with self.assertRaisesRegex(ValueError, "require the measured rank proof"):
            self.prove(measured, path, rank_anchors={})
        with self.assertRaisesRegex(ValueError, "requires the pinned private source"):
            self.prove(measured, path, rank_proof=witness, rank_anchors={})

    def test_exact_binds_reference_and_measured_scores_files_and_panels(self):
        original = self.panels["secondary"]
        measured = deepcopy(original)
        measured["native_evidence"]["backend"]["executable_sha256"] = sha(
            b"second build"
        )
        proof = self.prove(measured, self.paths["atis"], strict=True)
        self.assertEqual(
            (proof["status"], proof["rows"], proof["scores"]), ("exact", 2, 3)
        )
        self.assertEqual(proof["anchor_sha256"], digest(self.anchors["splits"]["atis"]))
        for side, panel in (("reference", original), ("measured", measured)):
            self.assertEqual(
                proof[f"{side}_predictions_file_sha256"],
                sha(self.paths["atis"].read_bytes()),
            )
            self.assertEqual(proof[f"{side}_confidence_sha256"], panel[RAW])
            self.assertEqual(proof[f"{side}_panel_sha256"], digest(panel))

    def test_one_unranked_ulp_is_bounded_only_in_portable_mode(self):
        original = self.panels["secondary"]
        measured, path = self.adjust(1, 2**-24)
        proof = self.prove(measured, path)
        self.assertEqual(proof["status"], "bounded")
        self.assertEqual(proof["absolute_difference_strictly_below"], 2**-16)
        self.assertEqual(proof[DECISIONS], confidence.decision_digest(original))
        self.assertNotEqual(
            proof["reference_confidence_sha256"], proof["measured_confidence_sha256"]
        )
        self.assertNotEqual(
            proof["reference_predictions_file_sha256"],
            proof["measured_predictions_file_sha256"],
        )
        self.assertEqual(proof[PAYLOAD], self.anchors["splits"]["atis"][PAYLOAD])
        with self.assertRaisesRegex(ValueError, "binary32"):
            self.prove(measured, path, strict=True)

    def test_tie_reorders_both_full_and_paid_queues_even_with_identical_hit_totals(
        self,
    ):
        original = self.panels["secondary"]
        measured, path = self.adjust(2, 2**-24)
        self.assertEqual(
            verify_stream(path, self.anchors["splits"]["atis"], "atis")["status"],
            "bounded",
        )
        for stage in ("paid", "pool"):
            for arm in ("candidate", "baseline"):
                before, after = original[stage][arm], measured[stage][arm]
                self.assertEqual(before["correct"], after["correct"])
                self.assertNotEqual(
                    before["ordered_spans_sha256"], after["ordered_spans_sha256"]
                )
        with self.assertRaisesRegex(ValueError, "rankings"):
            self.prove(measured, path)

    def test_full_bin_movement_and_nonconfidence_edits_fail(self):
        measured, path = self.adjust(1, 2**-16)
        with self.assertRaisesRegex(ValueError, "original bin"):
            self.prove(measured, path)
        records = deepcopy(self.records["atis"])
        records[0]["entities"][1]["negated"] = True
        measured, path = self.observe("atis", records)
        with self.assertRaisesRegex(ValueError, "nonconfidence_payload"):
            self.prove(measured, path)

    def test_file_and_raw_fingerprints_cannot_be_claimed_on_behalf_of_another_stream(
        self,
    ):
        measured, path = self.adjust(1, 2**-24)
        original = self.panels["secondary"]
        with self.assertRaisesRegex(ValueError, "Original private prediction bytes"):
            confidence.capture(original, path)
        with self.assertRaisesRegex(ValueError, "Measured private prediction bytes"):
            self.prove(original, path)
        measured[RAW] = measured["native_evidence"][RAW] = original[RAW]
        with self.assertRaisesRegex(ValueError, "ordered confidence"):
            self.prove(measured, path)

    def test_reserialization_alone_does_not_qualify_as_a_numeric_difference(self):
        measured = deepcopy(self.panels["secondary"])
        path = self.directory / "reserialized.jsonl"
        raw = b"".join(
            json.dumps(record).encode() + b"\n" for record in self.records["atis"]
        )
        path.write_bytes(raw)
        measured["native_evidence"][confidence.FILE] = sha(raw)
        with self.assertRaisesRegex(ValueError, "original prediction bytes"):
            self.prove(measured, path)

    def test_ambiguous_json_and_swapped_corpora_fail_without_private_values(self):
        path = self.directory / "ambiguous.jsonl"
        path.write_bytes(b'{"private-sentinel":0,"private-sentinel":1}\n')
        with self.assertRaisesRegex(ValueError, "^duplicate JSON field$"):
            self.prove(self.panels["secondary"], path)
        with self.assertRaisesRegex(ValueError, "Original English panel"):
            confidence.prove(
                "atis",
                self.panels["confirmation"],
                self.panels["confirmation"],
                self.paths["restaurant"],
                self.anchors,
            )
        swapped = deepcopy(self.anchors)
        swapped["splits"]["atis"], swapped["splits"]["restaurant"] = (
            swapped["splits"]["restaurant"],
            swapped["splits"]["atis"],
        )
        write(path, swapped)
        with self.assertRaisesRegex(ValueError, "publisher count"):
            confidence.read_anchors(path)


class PublishedEnglishConfidence(unittest.TestCase):
    def test_each_frozen_panel_rejects_a_structurally_valid_rephased_anchor(self):
        path = confidence.EVAL / "place-boundary-confidence.json"
        anchors = confidence.read_anchors(path)
        study = json.loads(confidence.PUBLIC_STUDY.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            substitute = Path(tmp) / "alternate.json"
            for corpus, key in confidence.PANELS.items():
                original = anchors["splits"][corpus]
                self.assertEqual(
                    (digest(study[key]), digest(original)), confidence.PUBLISHED[corpus]
                )
                replacement = deepcopy(anchors)
                anchor = replacement["splits"][corpus]
                # The alternate phases and bins agree with each other on every score of
                # an invented stream, with the published raw/decision digests untouched.
                phases = "".join(
                    format((int(c, 16) + 1) % 16, "x") for c in original["phase_codes"]
                )
                anchor["phase_codes"] = phases
                anchor[BINS] = numeric.binned_hash(
                    [0.75 * numeric.UNIT] * anchor["scores"], phases
                )
                self.assertNotEqual(anchor[BINS], original[BINS])
                write(substitute, replacement)
                with self.assertRaisesRegex(ValueError, "original published anchor"):
                    confidence.read_anchors(substitute)
                with self.assertRaisesRegex(ValueError, "original published anchor"):
                    confidence.prove(
                        corpus,
                        study[key],
                        study[key],
                        Path(tmp) / "absent",
                        replacement,
                    )


if __name__ == "__main__":
    unittest.main()
