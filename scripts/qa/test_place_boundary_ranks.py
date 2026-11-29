import json
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import place_boundary_ranks as ranks
from english_ner_source_replay import EVAL, canonical, sha
from nordic_place_review import digest
from place_boundary_review import measure
from place_boundary_streams import _inspect
from test_place_boundary_review import record


class EnglishRankProofs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Physical, authored BIO/token files exercise the same readers, native receipt
        # and rank scorer as the publisher files. A final two-location query also
        # puts a genuinely new interval into the candidate arm.
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(TemporaryDirectory()))
        cls.sources, cls.paths, cls.rows, cls.records, cls.panels = {}, {}, {}, {}, {}
        for corpus, adapter in ranks.ADAPTERS.items():
            if corpus == "restaurant":
                query = b"B-Location\tOslo\nO\tin\nB-Location\tBern\n\n"
            else:
                query = b"BOS Oslo in Bern EOS\tO B-fromloc.city_name O B-toloc.city_name atis_flight\n"
            raw = query * 307
            path = cls.sources[corpus] = cls.root / f"{corpus}.source"
            path.write_bytes(raw)
            scope = {
                **adapter.SCOPES["test"],
                "rows": 307,
                "bytes": len(raw),
                "sha256": sha(raw),
            }
            stack.enter_context(patch.dict(adapter.SCOPES, {"test": scope}))
            rows = cls.rows[corpus] = adapter.load_split(path)
            records = []
            for i, row in enumerate(rows):
                score = 0.875 if i < 200 else 0.625
                entities = [(0, 4, "LOC", score)]
                if i == len(rows) - 1:
                    entities.append((8, 12, "LOC", score))
                records.append(record(row, entities))
            cls.records[corpus] = records
            output = cls.paths[corpus] = cls.root / f"{corpus}.jsonl"
            cls.panels[corpus] = cls.score(corpus, records, output)
        cls.anchors = ranks.build_anchors(cls.panels, cls.sources, cls.paths)
        stack.enter_context(
            patch.object(ranks, "PUBLISHED_ANCHORS_SHA256", digest(cls.anchors))
        )
        stack.enter_context(
            patch.object(
                ranks, "PUBLISHED_PANELS", {c: digest(p) for c, p in cls.panels.items()}
            )
        )

    @classmethod
    def score(cls, corpus, records, output):
        raw = b"".join(canonical(r) + b"\n" for r in records)
        output.write_bytes(raw)
        rows = cls.rows[corpus]
        _, receipt = _inspect(
            rows, ranks.ADAPTERS[corpus].SCOPES["test"], raw, "a" * 64, "fixture"
        )
        return {
            **measure(rows, records, person_annotations=False),
            "native_evidence": receipt,
        }

    def replay(self, panel, path, corpus="atis"):
        return ranks.prove_ranks(
            corpus, self.panels[corpus], panel, self.sources[corpus], path, self.anchors
        )

    def move(self, index, delta):
        records = deepcopy(self.records["atis"])
        records[index]["entities"][0]["confidence"] += delta
        path = self.root / f"move-{index}.jsonl"
        return self.score("atis", records, path), path

    def test_original_and_distinct_joined_pool_are_bound_to_both_sources(self):
        for corpus, panel in self.panels.items():
            proof = self.replay(panel, self.paths[corpus], corpus)
            self.assertTrue(proof["full_order_identical"])
            self.assertEqual(proof["arms"]["baseline"]["candidates"], 308)
            self.assertEqual(proof["arms"]["candidate"]["candidates"], 309)
            for arm in ranks.ARMS:
                self.assertEqual(proof["arms"][arm]["changed_rank_blocks"], [])
                self.assertEqual(proof["arms"][arm]["paid_reviews"], 200)
            ranks.validate_proof(corpus, panel, panel, proof, self.anchors)

    def test_generate_preserves_a_good_output_if_reference_or_native_input_changes(
        self,
    ):
        study = {role: self.panels[c] for c, role in ranks.PANELS.items()}
        study_path, output = self.root / "study.json", self.root / "generated.json"
        study_path.write_text(json.dumps(study))
        command = ["generate", "--study", str(study_path), "--output", str(output)]
        for corpus in ranks.PANELS:
            command.extend(
                [
                    f"--{corpus}-source",
                    str(self.sources[corpus]),
                    f"--{corpus}-predictions",
                    str(self.paths[corpus]),
                ]
            )
        ranks.main(command)
        self.assertEqual(ranks.read_anchors(output), self.anchors)
        original = output.read_bytes()
        panel, path = self.move(221, 2**-24)
        with self.assertRaisesRegex(ValueError, "receipt differ"):
            ranks.main([*command, "--atis-predictions", str(path)])
        self.assertEqual(output.read_bytes(), original)
        study_path.write_text(json.dumps({**study, "secondary": panel}))
        with self.assertRaisesRegex(ValueError, "original published panels"):
            ranks.main([*command, "--atis-predictions", str(path)])
        self.assertEqual(output.read_bytes(), original)

    def test_one_ulp_below_cutoff_changes_only_the_touched_rank_blocks(self):
        original = self.panels["atis"]
        for index in (200, 201, 236, 299, 300, 305):
            with self.subTest(index=index):
                panel, path = self.move(index, 2**-24)
                self.assertEqual(original["paid"], panel["paid"])
                proof = self.replay(panel, path)
                self.assertIs(proof["full_order_identical"], index == 200)
                for arm in ranks.ARMS:
                    result = proof["arms"][arm]
                    self.assertEqual(
                        result["reference_membership_sha256"],
                        result["measured_membership_sha256"],
                    )
                    self.assertEqual(
                        result["reference_paid_order_sha256"],
                        result["measured_paid_order_sha256"],
                    )
                    expected = [] if index == 200 else [(201, 300)]
                    if index >= 300:
                        expected.append((301, result["candidates"]))
                    self.assertEqual(
                        [
                            (b["first"], b["last"])
                            for b in result["changed_rank_blocks"]
                        ],
                        expected,
                    )
                    self.assertEqual(
                        original["pool"][arm]["correct"], panel["pool"][arm]["correct"]
                    )
                ranks.validate_proof("atis", original, panel, proof, self.anchors)

    def test_above_cutoff_permutation_rejects_unchanged_counts_and_paid_set(self):
        original = self.panels["atis"]
        panel, path = self.move(2, 2**-24)
        for arm in ranks.ARMS:
            self.assertEqual(
                original["paid"][arm]["correct"], panel["paid"][arm]["correct"]
            )
            self.assertEqual(
                original["paid"][arm]["suggestions"], panel["paid"][arm]["suggestions"]
            )
            self.assertNotEqual(
                original["paid"][arm]["ordered_spans_sha256"],
                panel["paid"][arm]["ordered_spans_sha256"],
            )
        with self.assertRaisesRegex(ValueError, "paid review order"):
            self.replay(panel, path)

    def test_same_size_replacement_in_tail_and_dishonest_reported_hashes_fail(self):
        records = deepcopy(self.records["atis"])
        records[245] = record(self.rows["atis"][245], [(8, 12, "LOC", 0.625)])
        path = self.root / "replacement.jsonl"
        panel = self.score("atis", records, path)
        self.assertEqual(
            panel["pool"]["baseline"]["correct"],
            self.panels["atis"]["pool"]["baseline"]["correct"],
        )
        with self.assertRaisesRegex(ValueError, "candidate membership"):
            self.replay(panel, path)
        panel, path = self.move(220, 2**-24)
        for scope in ("pool", "paid"):
            for arm in ranks.ARMS:
                dishonest = deepcopy(panel)
                dishonest[scope][arm]["ordered_spans_sha256"] = "0" * 64
                with (
                    self.subTest(scope=scope, arm=arm),
                    self.assertRaisesRegex(ValueError, "Native ranks disagree"),
                ):
                    self.replay(dishonest, path)

    def test_ref_source_and_raw_files_cannot_be_substituted_or_cross_wired(self):
        panel, path = self.move(220, 2**-24)
        with self.assertRaisesRegex(ValueError, "original English rank panel"):
            ranks.prove_ranks(
                "atis", panel, panel, self.sources["atis"], path, self.anchors
            )
        with self.assertRaisesRegex(ValueError, "original English rank panel"):
            ranks.prove_ranks(
                "atis",
                self.panels["restaurant"],
                panel,
                self.sources["atis"],
                path,
                self.anchors,
            )
        with self.assertRaisesRegex(ValueError, "Different publisher bytes"):
            ranks.prove_ranks(
                "atis",
                self.panels["atis"],
                panel,
                self.sources["restaurant"],
                path,
                self.anchors,
            )
        with self.assertRaisesRegex(ValueError, "receipt differ"):
            self.replay(panel, self.paths["atis"])
        with self.assertRaisesRegex(ValueError, "receipt differ"):
            ranks.build_anchors(self.panels, self.sources, {**self.paths, "atis": path})

    def test_anchor_edits_duplicate_fields_and_forged_public_claims_fail(self):
        panel, path = self.move(300, 2**-24)
        proof = self.replay(panel, path)
        original = self.panels["atis"]
        document = self.root / "rank-reference.json"
        document.write_text(json.dumps(self.anchors))
        self.assertEqual(ranks.read_anchors(document), self.anchors)
        tampered = deepcopy(self.anchors)
        tampered["splits"]["atis"]["arms"]["baseline"]["blocks"][2]["order_sha256"] = (
            "0" * 64
        )
        document.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "original published reference"):
            ranks.read_anchors(document)
        document.write_text('{"schema":0,"schema":1}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ranks.read_anchors(document)
        for field in (
            "reference_full_order_sha256",
            "measured_full_order_sha256",
            "measured_membership_sha256",
        ):
            tampered = deepcopy(proof)
            tampered["arms"]["baseline"][field] = "f" * 64
            with self.subTest(field=field), self.assertRaises(ValueError):
                ranks.validate_proof("atis", original, panel, tampered, self.anchors)
        for field, value in (
            ("first", 101),
            ("last", 301),
            ("reference_order_sha256", "f" * 64),
            ("measured_order_sha256", False),
        ):
            tampered = deepcopy(proof)
            tampered["arms"]["candidate"]["changed_rank_blocks"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                ranks.validate_proof("atis", original, panel, tampered, self.anchors)
        with self.assertRaises(ValueError):
            ranks.validate_proof("atis", original, original, proof, self.anchors)


class PublishedRankAnchors(unittest.TestCase):
    def test_public_receipt_uses_aggregate_blocks_and_links_the_original_panels(self):
        anchors = ranks.read_anchors(EVAL / "place-boundary-ranks.json")
        study = json.loads((EVAL / "place-boundary-review.json").read_bytes())
        for corpus, role in ranks.PANELS.items():
            anchor = anchors["splits"][corpus]
            self.assertEqual(anchor["reference_panel_sha256"], digest(study[role]))
            for arm in ranks.ARMS:
                result = anchor["arms"][arm]
                ranges = [
                    (first, min(first + 99, result["candidates"]))
                    for first in range(1, result["candidates"] + 1, 100)
                ]
                self.assertEqual(
                    [(b["first"], b["last"]) for b in result["blocks"]], ranges
                )
                for block in result["blocks"]:
                    self.assertEqual(block["count"], block["last"] - block["first"] + 1)
                    self.assertEqual(
                        set(block), {"first", "last", "count", "order_sha256"}
                    )
                for scope, key in (
                    ("pool", "full_order_sha256"),
                    ("paid", "paid_order_sha256"),
                ):
                    self.assertEqual(
                        result[key], study[role][scope][arm]["ordered_spans_sha256"]
                    )


if __name__ == "__main__":
    unittest.main()
