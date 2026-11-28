"""Source identity, exact-boundary and workload checks for the Norwegian stock replay."""

import io
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import norwegian_nuner_places as replay
from english_ner_source_replay import sha
from norwegian_nuner_places import score
from norwegian_review_transfer import SourceRow


def observation(row, predicted):
    return {
        "id": row.identity,
        "model": "nuner",
        "runtime_model": "nuner",
        "text_length": len(row.text),
        "source_sha256": sha(row.text.encode()),
        "entity_count": len(predicted),
        "entities": [
            {"type": label, "start": a, "end": b, "text": row.text[a:b]}
            for a, b, label in predicted
        ],
    }


class StockNunerTest(unittest.TestCase):
    def test_all_slots_and_raw_workload_keep_distinct_denominators(self):
        row = SourceRow(
            "fixture",
            "validation",
            "1",
            "å ø y 😀 z",
            (),
            ((0, 1, "person"), (2, 3, "place_name"), (4, 5, "artist_name")),
        )
        predicted = [
            (0, 1, "LOC"),
            (2, 3, "LOC"),
            (2, 3, "LOC"),
            (4, 5, "LOC"),
            (4, 7, "LOC"),
            (6, 7, "LOC"),
            (0, 1, "PER"),
            (2, 3, "PER"),
            (8, 9, "ORG"),
        ]
        result = score([row], [observation(row, predicted)])
        self.assertEqual(
            result["suggestion_outcomes"]["LOC"],
            {
                "exact_place": 2,
                "exact_person": 1,
                "other_exact": 1,
                "partial": 1,
                "unmarked": 1,
            },
        )
        self.assertEqual(
            result["unique_exact_slots"]["LOC"], {"place_name": 1, "person": 1}
        )
        self.assertEqual(result["output_suggestions"], {"LOC": 6, "PER": 2, "ORG": 1})
        self.assertEqual(result["duplicate_typed_suggestions"], {"LOC": 1})

    def test_wrong_runtime_source_or_extent_cannot_be_scored(self):
        row = SourceRow("fixture", "validation", "1", "ø", (), ((0, 1, "place_name"),))
        for key, bad in [
            ("runtime_model", "heuristic"),
            ("source_sha256", "bad"),
            ("entity_count", 2),
            ("id", "4"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differs"):
                score([row], [{**observation(row, [(0, 1, "LOC")]), key: bad}])
        wrong = observation(row, [(0, 1, "LOC")])
        wrong["entities"][0]["end"] = 2
        with self.assertRaisesRegex(ValueError, "Unicode"):
            score([row], [wrong])

    def test_clinical_names_are_component_labels(self):
        row = SourceRow(
            replay.clinical.COHORT,
            "external",
            "clinical:1",
            "A B i C",
            (),
            ((0, 1, "First_Name"), (2, 3, "Last_Name"), (6, 7, "Location")),
        )
        predicted = [(0, 3, "PER"), (0, 1, "LOC"), (6, 7, "LOC")]
        metrics = score([row], [observation(row, predicted)], replay.clinical)
        self.assertEqual(metrics["suggestion_outcomes"]["PER"]["partial"], 1)
        self.assertEqual(
            metrics["unique_exact_slots"]["LOC"],
            {"First_Name": 1, "Last_Name": 0, "Location": 1},
        )

    def test_checkpoint_fetch_verifies_stream_before_cache_replacement(self):
        data = b"model fixture"
        with (
            TemporaryDirectory() as tmp,
            patch.dict(replay.FILES, {"model.onnx": sha(data)}, clear=True),
            patch.dict(replay.SIZES, {"model.onnx": len(data)}, clear=True),
        ):
            root = Path(tmp)
            for corrupt in (data[:-1], bytes(len(data)), data + b"extra"):
                with (
                    self.subTest(length=len(corrupt)),
                    patch.object(replay, "urlopen", return_value=io.BytesIO(corrupt)),
                    self.assertRaisesRegex(ValueError, "pinned"),
                ):
                    replay.checkpoint(root, True)
                self.assertFalse((root / "model.onnx").exists())
            with patch.object(replay, "urlopen", return_value=io.BytesIO(data)):
                replay.checkpoint(root, True)
            with patch.object(
                replay, "urlopen", side_effect=AssertionError("unneeded request")
            ):
                replay.checkpoint(root, False)
                (root / "model.onnx").write_bytes(bytes(len(data)))
                with self.assertRaisesRegex(ValueError, "pinned"):
                    replay.checkpoint(root, True)

    def test_missing_or_extra_cases_fail_even_with_empty_predictions(self):
        row = SourceRow("fixture", "validation", "1", "a", (), ())
        with self.assertRaises(ValueError):
            score([row], [])
        with self.assertRaises(ValueError):
            score([], [observation(row, [])])

    def test_receipt_verifies_source_and_selected_split_across_binary_builds(self):
        row = SourceRow(replay.clinical.COHORT, "external", "1", "a", (), ())
        with patch.object(replay.clinical, "ROWS", 1):
            observed = replay.measure(
                [row], [observation(row, [])], "build-one", "old", "clinical"
            )
        expected = deepcopy(observed)
        expected["backend"].update(executable_sha256="build-two", version="new")
        replay.verify_receipt(observed, expected)
        for scope, key in [
            ("backend", "threshold"),
            ("backend", "input"),
            ("source", "revision"),
            ("splits", "external"),
        ]:
            changed = deepcopy(expected)
            changed[scope][key] = "modified"
            with self.subTest(scope=scope, key=key), self.assertRaises(ValueError):
                replay.verify_receipt(observed, changed)
