"""Native replay contracts exercised with authored Unicode rows and subprocess outputs."""

import json
import os
import stat
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nordic_place_streams as streams
from test_nordic_place_sources import authored, jsonline, project, scopes


def fixture():
    records = [{**record, "partition": "test"} for record in authored("da-DK")]
    meta = {
        "archive_sha256": "a" * 64,
        "member_sha256": "b" * 64,
        **scopes(records)["test"],
    }
    return project(records, ["test"]), meta


def raw_records(rows):
    records = []
    for i, row in enumerate(rows):
        entities = []
        if i == 0:
            entities = [
                {"start": 5, "end": 6, "text": "Ø", "type": "LOC", "confidence": 0.9},
                {"start": 2, "end": 3, "text": "Ø", "type": "PER", "confidence": 0.55},
            ]
        records.append(
            {
                "id": row.identity,
                "source_sha256": sha256(row.text.encode()).hexdigest(),
                "text_length": len(row.text),
                "model": "nuner",
                "runtime_model": "nuner",
                "entities": entities,
                "entity_count": len(entities),
            }
        )
    return records


def write_lines(path, records):
    path.write_bytes(b"".join(map(jsonline, records)))


def script(path, source):
    path.write_text(f"#!{sys.executable}\n" + dedent(source))
    path.chmod(0o700)


class StreamContracts(unittest.TestCase):
    def setUp(self):
        self.rows, self.scope = fixture()
        self.raw = raw_records(self.rows)
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.path = self.root / "private.jsonl"
        self.pin = "e" * 64
        write_lines(self.path, self.raw)
        meta = patch.object(streams.sources, "source_metadata", return_value=self.scope)
        meta.start()
        self.addCleanup(meta.stop)

    def receipt(self, rows=None):
        return streams.stream_receipt(
            self.rows if rows is None else rows,
            self.path,
            "da-DK",
            "test",
            self.pin,
            "anno fixture",
        )

    def test_semantic_hashes_keep_order_empty_rows_and_native_binary32(self):
        receipt = self.receipt()
        self.assertEqual(list(streams.read_records(self.rows, self.path)), self.raw)
        self.assertEqual(receipt["outputs_by_type"], {"LOC": 1, "PER": 1})
        self.assertEqual(receipt["rows"], 4)
        self.assertEqual(
            receipt["predictions_file_sha256"],
            sha256(self.path.read_bytes()).hexdigest(),
        )
        # f32 0.9 and 0.55 bits are 0x3f666666 and 0x3f0ccccd.
        expected = sha256(
            b'["7",[1063675494,1057803469]]\n["3",[]]\n["18",[]]\n["2",[]]\n'
        ).hexdigest()
        self.assertEqual(receipt["ordered_confidence_sha256"], expected)
        self.raw[0]["entities"][0]["confidence"] = 0.900000001
        write_lines(self.path, self.raw)
        round_trip = self.receipt()
        self.assertEqual(round_trip["ordered_confidence_sha256"], expected)
        self.assertNotEqual(
            round_trip["predictions_file_sha256"], receipt["predictions_file_sha256"]
        )
        with self.assertRaisesRegex(ValueError, "receipt differs"):
            streams.verify_stream_receipt(
                self.rows, self.path, receipt, "da-DK", "test"
            )
        self.raw[0]["entities"].reverse()
        write_lines(self.path, self.raw)
        reordered = self.receipt()
        self.assertNotEqual(reordered["ordered_confidence_sha256"], expected)
        self.assertNotEqual(
            reordered["ordered_output_sha256"], receipt["ordered_output_sha256"]
        )
        self.assertEqual(
            reordered["ordered_gold_sha256"], receipt["ordered_gold_sha256"]
        )

    def test_receipt_and_reader_require_the_stock_prompts_and_threshold(self):
        for key, value in (("type", "DATE"), ("confidence", 0.499)):
            with self.subTest(field=key):
                changed = deepcopy(self.raw)
                changed[0]["entities"][0][key] = value
                write_lines(self.path, changed)
                with self.assertRaises(ValueError):
                    self.receipt()
                with self.assertRaises(ValueError):
                    list(streams.read_records(self.rows, self.path))
        self.raw[0]["entities"][0].update(type="ORG", confidence=0.5)
        write_lines(self.path, self.raw)
        self.assertEqual(self.receipt()["outputs_by_type"]["ORG"], 1)

    def test_duplicate_prediction_fields_fail_before_receipt_and_scoring(self):
        data = self.path.read_bytes()
        self.path.write_bytes(data.replace(b'"confidence":', b'"confidence":0.5,"confidence":', 1))
        self.assertNotEqual(data, self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            self.receipt()
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            list(streams.read_records(self.rows, self.path))

    def test_every_native_record_is_bound_to_row_unicode_runtime_and_valid_confidence(
        self,
    ):
        for key, value in (
            ("id", self.raw[1]["id"]),
            ("runtime_model", "heuristic"),
            ("model", "auto"),
            ("text_length", 7),
            ("text_length", 6.0),
            ("entity_count", 2.0),
            ("entity_count", True),
            ("source_sha256", "x" * 64),
            ("entities", None),
        ):
            with self.subTest(key=key, value=value):
                write_lines(self.path, [{**self.raw[0], key: value}, *self.raw[1:]])
                with self.assertRaises(ValueError):
                    list(streams.read_records(self.rows, self.path))
        for key, value in (
            ("end", 7),
            ("start", True),
            ("text", "ø"),
            ("type", ""),
            ("confidence", float("nan")),
            ("confidence", 1.01),
            ("confidence", -0.001),
            ("confidence", None),
            ("confidence", True),
        ):
            with self.subTest(key=key, value=value):
                changed = deepcopy(self.raw)
                changed[0]["entities"][0][key] = value
                write_lines(self.path, changed)
                with self.assertRaises(ValueError):
                    self.receipt()
        for invalid in (self.raw[1:], self.raw[:-1], self.raw * 2, self.raw[::-1]):
            write_lines(self.path, invalid)
            with self.assertRaises(ValueError):
                self.receipt()

    def test_complete_gold_and_pinned_backend_cannot_be_swapped_under_a_valid_jsonl(
        self,
    ):
        receipt = self.receipt()
        for key, value in (
            ("rows", True),
            ("locale", "sv-SE"),
            ("schema", "stock"),
            ("ordered_output_sha256", "0" * 64),
            ("outputs_by_type", {"LOC": 2}),
            ("source", {**self.scope, "member_sha256": "c" * 64}),
            ("backend", {**receipt["backend"], "checkpoint": "other@revision"}),
            ("backend", {**receipt["backend"], "observed": "heuristic"}),
            ("backend", {**receipt["backend"], "threshold": 0.6}),
            ("backend", {**receipt["backend"], "executable_sha256": ""}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                streams.verify_stream_receipt(
                    self.rows, self.path, {**receipt, key: value}, "da-DK", "test"
                )
        for row in (
            replace(self.rows[0], cohort="MASSIVE sv-SE"),
            replace(self.rows[0], split="validation"),
            replace(self.rows[0], spans=((5, 6, "person"),)),
            replace(self.rows[0], spans=((2, 3, "place_name"),)),
        ):
            with self.assertRaises(ValueError):
                self.receipt([row, *self.rows[1:]])
        for indexes in ([0, 1], [1, 0, 2, 3], [0, 0, 2, 3]):
            write_lines(self.path, [self.raw[i] for i in indexes])
            with self.assertRaises(ValueError):
                self.receipt([self.rows[i] for i in indexes])

    def test_runner_invokes_stock_binary_offline_without_gold_and_publishes_only_verified_pairs(
        self,
    ):
        binary = self.root / "native"
        script(
            binary,
            """
            import hashlib, json, os, sys
            from pathlib import Path
            if sys.argv[1:] == ['--version']:
                print('anno fixture v1')
                sys.exit()
            assert sys.argv[1:] == ['batch', '--stdin', '--format', 'jsonl', '--batch-size', '1', '--parallel', '1', '--model', 'nuner', '-q']
            assert os.environ['ANNO_NO_DOWNLOADS'] == '1'
            assert os.environ['ANNO_S3_CACHE'] == '0'
            assert os.environ['HF_HUB_OFFLINE'] == '1'
            checkpoint = Path(os.environ['NUNER_MODEL_PATH'])
            assert {p.name for p in checkpoint.iterdir()} == {'model.onnx', 'tokenizer.json', 'gliner_config.json'}
            assert all(p.is_symlink() and p.read_bytes() for p in checkpoint.iterdir())
            for line in sys.stdin.buffer:
                row = json.loads(line)
                assert set(row) == {'id', 'text'}
                text = row['text']
                entities = []
                if text.endswith('Ø'):
                    entities.append(dict(start=len(text)-1, end=len(text), text='Ø', type='LOC', confidence=.9))
                digest = hashlib.sha256(text.encode()).hexdigest()
                if os.getenv('ANNO_NORDIC_TEST_CORRUPT'):
                    digest = 'wrong'
                print(json.dumps(dict(id=row['id'], text_length=len(text), entity_count=len(entities), entities=entities,
                                      model='nuner', runtime_model='nuner', source_sha256=digest)))
        """,
        )
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        for name in [*streams.FILES, "extra-unregistered-graph.onnx"]:
            (checkpoint / name).write_bytes(name.encode())
        output = self.root / "aggregate.json"
        private = self.root / "cache" / "result.jsonl"
        args = [
            "--anno",
            str(binary),
            "--checkpoint",
            str(checkpoint),
            "--cache",
            str(self.root),
            "--locale",
            "da-DK",
            "--split",
            "test",
            "--predictions",
            str(private),
            "--output",
            str(output),
        ]
        with (
            patch.object(streams.sources, "load_split", return_value=self.rows),
            patch.object(streams, "checkpoint") as check,
        ):
            streams.main(args)
            check.assert_called_once_with(checkpoint, False)
            initial_pair = (private.read_bytes(), output.read_bytes())
            receipt = json.loads(output.read_bytes())
            self.assertEqual(
                receipt["backend"]["executable_sha256"],
                sha256(binary.read_bytes()).hexdigest(),
            )
            self.assertEqual(receipt["backend"]["version"], "anno fixture v1")
            self.assertEqual(receipt["outputs_by_type"], {"LOC": 1})
            self.assertEqual(
                receipt,
                streams.verify_stream_receipt(
                    self.rows, private, receipt, "da-DK", "test"
                ),
            )
            self.assertEqual(stat.S_IMODE(private.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(private.parent.stat().st_mode), 0o700)
            self.assertNotIn("Ø", output.read_text())
            self.assertNotIn("🌂", output.read_text())
            with (
                patch.dict(os.environ, {"ANNO_NORDIC_TEST_CORRUPT": "1"}),
                self.assertRaises(ValueError),
            ):
                streams.main(args)
            self.assertEqual((private.read_bytes(), output.read_bytes()), initial_pair)
            replace_path = Path.replace

            def fail_receipt(path, target):
                if target == output:
                    raise OSError("fixture receipt failure")
                return replace_path(path, target)

            # Use different valid predictions so a torn update is observable.
            with (
                patch.object(streams, "predict_checkpoint", return_value=self.raw),
                patch.object(Path, "replace", fail_receipt),
            ):
                with self.assertRaisesRegex(OSError, "fixture receipt failure"):
                    streams.main(args)
                self.assertEqual((private.read_bytes(), output.read_bytes()), initial_pair)
                private.unlink()
                output.unlink()
                with self.assertRaisesRegex(OSError, "fixture receipt failure"):
                    streams.main(args)
                self.assertFalse(private.exists())
                self.assertFalse(output.exists())
            for bad_path in (
                private,
                binary,
                checkpoint / "model.onnx",
                self.root / "massive" / "da-DK.jsonl",
            ):
                with self.assertRaisesRegex(ValueError, "distinct paths"):
                    streams.main([*args[:-1], str(bad_path)])

    def test_native_dictionary_receives_only_supplied_surfaces_and_matches_source_order(
        self,
    ):
        panel = self.root / "panel"
        script(
            panel,
            """
            import hashlib, json, os, sys
            from pathlib import Path
            assert os.environ['ANNO_NO_DOWNLOADS'] == '1'
            assert json.loads(Path(sys.argv[1]).read_bytes()) == ['ø']
            for row in map(json.loads, sys.stdin.buffer):
                assert set(row) == {'text', 'id'}
                text = row['text']
                lexicon = [dict(start=i, end=i+1, type='LOC', text=c) for i,c in enumerate(text) if c.lower() == 'ø']
                print(json.dumps(dict(id=row['id'], source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                      baseline_model='heuristic', lexicon_model='lexicon', baseline=[], lexicon=lexicon)))
        """,
        )
        outputs = list(streams.dictionary_rows(panel, self.rows, {"ø": (2, 3)}))
        self.assertEqual(
            outputs, [((2, 3, "LOC"), (5, 6, "LOC")), (), (), ((0, 1, "LOC"),)]
        )


if __name__ == "__main__":
    unittest.main()
