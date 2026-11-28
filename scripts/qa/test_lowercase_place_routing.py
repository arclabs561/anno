import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import norwegian_clinical_source as clinical
import norwegian_massive_source as massive
from assemble_norwegian_place_receipts import check_budget, check_pair
from english_ner_source_replay import canonical, sha
from lowercase_place_routing import group_memberships, replay, score_split
from norwegian_nuner_places import measure as measure_stock
from norwegian_place_review_budget import score_budget
from norwegian_review_transfer import SourceRow


def row(identity, text, spans=(), split="test", cohort=massive.COHORT):
    tokens = tuple(m.span() for m in massive.TOKEN.finditer(text))
    return SourceRow(cohort, split, identity, text, tokens, tuple(spans))


def raw_prediction(record, spans):
    return {
        "id": record.identity,
        "model": "nuner",
        "runtime_model": "nuner",
        "text_length": len(record.text),
        "source_sha256": sha(record.text.encode()),
        "entity_count": len(spans),
        "entities": [
            {
                "start": a,
                "end": b,
                "type": label,
                "text": record.text[a:b],
                "confidence": 0.8125,
            }
            for a, b, label in spans
        ],
    }


class MembershipTest(unittest.TestCase):
    def test_prior_splits_and_first_test_occurrence_are_independent(self):
        records = [
            row("old", "GÅ   HJEM!"),
            row("one", "dra til sol", [(8, 11, "place_name")]),
            row("replace", "møt ida", [(4, 7, "person")]),
            row("oldtrain", "gå hjem !", split="train"),
            row("two", "DRA TIL SOL", [(8, 11, "place_name")]),
            row("three", "dra til måne", [(8, 12, "place_name")]),
            row("oldval", "møt per", [(4, 7, "person")], split="validation"),
            row("newlabel", "møt per", [(4, 7, "place_name")]),
        ]
        groups = group_memberships(iter(records))
        self.assertEqual(groups["old"], ("full",))
        self.assertEqual(groups["oldtrain"], ("full",))
        self.assertEqual(groups["oldval"], ("full",))
        self.assertEqual(groups["replace"], ("full", "distinct_new_text"))
        self.assertEqual(groups["one"], ("full", "distinct_new_text", "new_template"))
        self.assertEqual(groups["two"], ("full", "new_template"))
        self.assertEqual(groups["three"], groups["one"])
        self.assertEqual(groups["newlabel"], ("full", "new_template"))
        test = [record for record in records if record.split == "test"]
        empty = [()] * len(test)
        panel = score_split(test, empty, empty, empty, groups, set())["new_template"]
        self.assertEqual(
            (panel["rows"], panel["distinct_texts"], panel["distinct_templates"]),
            (4, 3, 2),
        )
        with self.assertRaisesRegex(ValueError, "Repeated"):
            group_memberships([records[0], records[0]])


class RoutingTest(unittest.TestCase):
    def test_whole_utterance_cost_and_paired_gold_identities(self):
        rows = [
            row("1", "i ås møt per", [(2, 4, "place_name"), (9, 12, "person")]),
            row("2", "fra mo til dag", [(4, 6, "place_name"), (11, 14, "person")]),
            row("3", "liv ved odd", [(0, 3, "person"), (8, 11, "place_name")]),
            row("4", "ha sol", [(3, 6, "place_name")]),
        ]
        majority = [
            [(2, 4, "LOC"), (2, 4, "LOC"), (9, 11, "LOC"), (0, 1, "PER")],
            [(0, 3, "ORG")],
            [(0, 3, "LOC")],
            [(3, 6, "LOC")],
        ]
        neural = [
            [(9, 12, "PER"), (2, 4, "LOC"), (5, 8, "ORG")],
            [(4, 6, "LOC"), (11, 14, "PER")],
            [(0, 3, "PER"), (8, 11, "LOC")],
            [],
        ]
        groups = score_split(
            rows,
            [[] for _ in rows],
            iter(majority),
            (iter(x) for x in neural),
            group_memberships(rows),
            {"ås", "mo"},
        )
        full = groups["full"]
        self.assertEqual(groups["new_template"], full)
        self.assertEqual(
            full["calls"],
            {"always_nuner": 4, "conditional_nuner": 1, "skipped_nuner": 3},
        )
        self.assertEqual(
            (
                full["marked_places"],
                full["marked_people"],
                full["marked_places_after_cue"],
            ),
            (4, 3, 2),
        )
        q = full["queues"]
        self.assertEqual(
            [
                q[k]["correct"]
                for k in ("heuristic", "majority", "nuner", "conditional")
            ],
            [0, 2, 3, 3],
        )
        facts = {
            "suggestions": 6,
            "correct": 3,
            "unmatched": 3,
            "exact_place_suggestions": 4,
            "correct_seen": 2,
            "correct_unseen": 1,
            "correct_after_cue": 2,
            "exact_person": 1,
            "partial": 1,
            "people_exact_loc": 1,
            "people_partial_only_loc": 1,
            "other_suggestions": 0,
            "per_suggestions": 1,
            "correct_typed_people": 1,
        }
        self.assertEqual({k: q["conditional"][k] for k in facts}, facts)
        pairs = {
            "place_retained": 2,
            "place_gained": 1,
            "place_lost": 1,
            "place_gained_unseen": 1,
            "place_lost_unseen": 1,
            "person_lost": 2,
            "person_retained": 1,
            "added_loc": 4,
            "removed_loc": 1,
            "new_loc_on_base_correct_person": 2,
            "new_exact_loc_on_person": 1,
            "new_partial_only_loc_on_person": 1,
            "new_loc_on_retained_correct_person": 0,
        }
        self.assertEqual({k: full["paired"][k] for k in pairs}, pairs)
        digest = sha256()
        for record, spans in zip(rows, neural, strict=True):
            digest.update(canonical([record.identity, spans]) + b"\n")
        self.assertEqual(q["nuner"]["ordered_output_sha256"], digest.hexdigest())
        output = json.dumps(full)
        for record in rows:
            self.assertNotIn(record.text, output)

    def test_empty_and_misaligned_arms_and_unseen_subgroups(self):
        record = row("1", "ord")
        groups = {record.identity: ("full",)}
        cases = (
            ([], [], [], []),
            ([record], [], [[]], [[]]),
            ([record], [[]], [[], []], [[]]),
            ([record, record], [[], []], [[], []], [[], []]),
        )
        for args in cases:
            with (
                self.subTest(
                    rows=len(args[0]), base=len(args[1]), catalog=len(args[2])
                ),
                self.assertRaises(ValueError),
            ):
                score_split(*args, groups, set())
        result = score_split([record], [[]], [[]], [[]], groups, set())
        self.assertEqual(result["full"]["calls"]["conditional_nuner"], 1)
        self.assertEqual(result["new_template"]["rows"], 0)
        self.assertEqual(result["distinct_new_text"]["paired"]["person_lost"], 0)

    def test_offline_replay_ties_predictions_to_source_and_fits_only_massive_train(
        self,
    ):
        training = row("train1", "sol", [(0, 3, "place_name")], split="train")
        held = row("held", "mo", [(0, 2, "place_name")])
        external = row(
            "note1",
            "Bo i Sol",
            [(0, 2, "First_Name"), (5, 8, "Location")],
            split="external",
            cohort=clinical.COHORT,
        )

        def native(_binary, entries, records):
            self.assertEqual(entries, {"sol"})
            self.assertEqual(records, [external])
            return iter([([], [(5, 8, "LOC")])])

        result = raw_prediction(external, [(0, 2, "PER")])
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(massive, "load", return_value=[training, held]),
            patch.object(clinical, "load", return_value=[external]),
            patch.dict(
                sys.modules,
                {"norwegian_lowercase_places": SimpleNamespace(native_outputs=native)},
            ),
        ):
            private = Path(work) / "input.jsonl"
            private.write_bytes(canonical(result) + b"\n")
            receipt = replay(Path(work), "clinical", "external", Path("panel"), private)
            self.assertEqual(receipt["catalog"]["entries"], 1)
            self.assertEqual(list(receipt["groups"]), ["full"])
            full = receipt["groups"]["full"]
            self.assertEqual(full["queues"]["conditional"]["correct_after_cue"], 1)
            self.assertEqual(full["paired"]["person_lost"], 1)
            self.assertNotIn(external.text, json.dumps(receipt))
            with patch.object(clinical, "ROWS", 1):
                stock = measure_stock(
                    [external], [result], "local-build", "test", "clinical"
                )
                check_pair("clinical", "external", stock, receipt)
                budget = score_budget(
                    [external], [result], "clinical", "external", {"sol"}
                )
                check_budget("clinical", "external", stock, receipt, budget)
                with (
                    patch.dict(budget["selection"], score_090_inclusive=0.80),
                    self.assertRaisesRegex(ValueError, "score_090_inclusive"),
                ):
                    check_budget("clinical", "external", stock, receipt, budget)
                budget["queues"]["top_200"]["per_suggestions"] = 0
                with self.assertRaisesRegex(ValueError, "non-location"):
                    check_budget("clinical", "external", stock, receipt, budget)
                stock["splits"]["external"]["ordered_output_sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "ordered_output_sha256"):
                    check_pair("clinical", "external", stock, receipt)
            private.write_bytes(canonical(dict(result, id="another")) + b"\n")
            with self.assertRaisesRegex(ValueError, "identity"):
                replay(Path(work), "clinical", "external", Path("panel"), private)
            private.write_bytes((canonical(result) + b"\n") * 2)
            with self.assertRaises(ValueError):
                replay(Path(work), "clinical", "external", Path("panel"), private)


if __name__ == "__main__":
    unittest.main()
