import json
import tempfile
import unittest
from dataclasses import replace
from io import BytesIO
from itertools import product
from pathlib import Path
from unittest.mock import patch

import mit_restaurant_places as mit
import place_boundary_streams as streams
from english_ner_source_replay import canonical, sha


class PublisherRows(unittest.TestCase):
    def test_all_short_valid_tag_sequences_recover_exact_publisher_token_intervals(
        self,
    ):
        words = ("Å", "ßß", "中")
        tags = ("O", "B-Location", "I-Location", "B-Dish", "I-Dish")
        for labels in product(tags, repeat=len(words)):
            previous = ""
            intervals = []
            for i, label in enumerate(labels):
                prefix, _, name = label.partition("-")
                if prefix == "I" and previous != name:
                    break
                if label == "B-Location":
                    intervals.append([i, i + 1])
                elif label == "I-Location":
                    intervals[-1][1] += 1
                previous = name
            else:
                raw = "\n".join(
                    f"{label}\t{word}" for label, word in zip(labels, words)
                )
                (row,) = mit.parse_bio(raw.encode(), "test")
                self.assertEqual(
                    [row.text[a:b] for a, b, _ in row.spans],
                    [" ".join(words[i:j]) for i, j in intervals],
                    labels,
                )

    def test_offsets_bio_boundaries_and_unmarked_duplicate_queries(self):
        raw = (
            "O\tfind\nB-Location\tprès\nI-Location\td’Île\nB-Location\t北\n"
            "B-Restaurant_Name\tThe\nI-Restaurant_Name\tMill\n\n"
            "O\thello\n\nO\thello"
        ).encode()
        rows = mit.parse_bio(raw, "test")
        self.assertEqual(
            [row.identity for row in rows],
            [f"MitRestaurant/test/{i}" for i in (1, 2, 3)],
        )
        self.assertEqual(rows[0].text, "find près d’Île 北 The Mill")
        self.assertEqual(rows[0].spans, ((5, 15, "place_name"), (16, 17, "place_name")))
        self.assertEqual(
            [rows[0].text[a:b] for a, b in rows[0].tokens],
            ["find", "près", "d’Île", "北", "The", "Mill"],
        )
        self.assertEqual([r.spans for r in rows[1:]], [(), ()])

    def test_rejects_orphan_inside_type_switch_and_malformed_token(self):
        bad = (
            "I-Location\tx",
            "B-Hours\tnow\nI-Location\there",
            "O\tnew york",
            "B-LOC\tx",
            "O\t",
            "O\tx\textra",
        )
        for line in bad:
            with self.subTest(line=line), self.assertRaises(ValueError):
                mit.parse_bio(line.encode(), "train")

    def test_official_split_rejects_a_nearby_fixture_before_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "test.bio"
            source.write_bytes(b"B-Location\tx")
            with self.assertRaisesRegex(ValueError, "publisher bytes"):
                mit.load_split(source)

    def test_download_validates_the_full_publisher_bytes_before_publication(self):
        data = b"B-Location\ttown\n"
        scope = {**mit.SCOPES["test"], "bytes": len(data), "sha256": sha(data)}
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "private" / "test.bio"
            for wrong in (data[:-1], data + b"0", data.upper()):
                with (
                    self.subTest(bytes=len(wrong)),
                    patch.object(streams, "urlopen", return_value=BytesIO(wrong)),
                    self.assertRaisesRegex(ValueError, "publisher bytes"),
                ):
                    streams.fetch(source, scope)
                self.assertFalse(source.exists())
            with patch.object(streams, "urlopen", return_value=BytesIO(data)):
                streams.fetch(source, scope)
            self.assertEqual(source.stat().st_mode & 0o777, 0o600)
            with patch.object(streams, "urlopen") as get:
                streams.fetch(source, scope)
            get.assert_not_called()


class NativeRoundTrip(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "test.bio"
        raw = b"O\thome\nB-Location\tnear\nI-Location\tOslo\n\nO\thome\n"
        self.source.write_bytes(raw)
        scope = {**mit.SCOPES["test"], "bytes": len(raw), "sha256": sha(raw), "rows": 2}
        self.addCleanup(patch.stopall)
        patch.dict(mit.SCOPES, {"test": scope}).start()
        self.scope = scope
        self.rows = mit.load_split(self.source)
        self.stream = self.root / "predictions.jsonl"
        self.receipt = self.root / "receipt.json"
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        for name in streams.FILES:
            (checkpoint / name).write_bytes(b"authored fixture checkpoint")
        self.weights = checkpoint
        self.anno = self.root / "anno"
        self.anno.write_text(
            """#!/usr/bin/env python3
import hashlib, json, os, sys
if sys.argv[1:] == ["--version"]:
    print("anno fixture")
    sys.exit(0)
assert sys.argv[1:] == ["batch", "--stdin", "--format", "jsonl", "--batch-size", "1", "--parallel", "1", "--model", "nuner", "-q"]
assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["ANNO_S3_CACHE"] == "0"
assert sorted(os.listdir(os.environ["NUNER_MODEL_PATH"])) == ["gliner_config.json", "model.onnx", "tokenizer.json"]
for line in sys.stdin:
    case = json.loads(line)
    assert set(case) == {"id", "text"}
    text = case["text"]
    entities = [{"type": "LOC", "start": 10, "end": 14, "text": "Oslo", "confidence": 0.75}] if text.endswith("Oslo") else []
    print(json.dumps({"id": case["id"], "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "model": "nuner", "runtime_model": "nuner", "text_length": len(text),
                      "entity_count": len(entities), "entities": entities}))
""",
            encoding="utf-8",
        )
        self.anno.chmod(0o700)

    def produce(self):
        with patch.object(streams, "checkpoint") as check:
            result = streams.produce(
                self.rows,
                self.scope,
                self.source,
                self.anno,
                self.weights,
                self.stream,
                self.receipt,
            )
        check.assert_called_once_with(self.weights, fetch=False)
        return result

    def test_prediction_and_airgapped_receipt_bind_id_text_gold_and_confidence(self):
        original = self.produce()
        rows, records, restored = mit.verified_predictions(
            self.source, self.stream, self.receipt
        )
        self.assertEqual(restored, original)
        self.assertEqual(rows, self.rows)
        self.assertEqual(restored["outputs_by_type"], {"LOC": 1})
        self.assertEqual([r["entity_count"] for r in records], [1, 0])
        self.assertEqual(restored["backend"]["checkpoint_sha256"], streams.FILES)
        self.assertEqual(self.stream.stat().st_mode & 0o777, 0o600)
        original_bytes = self.stream.read_bytes()
        self.stream.write_bytes(original_bytes.splitlines(keepends=True)[0])
        with self.assertRaises(ValueError):
            mit.verified_predictions(self.source, self.stream, self.receipt)
        self.stream.write_bytes(original_bytes)
        records[0]["entities"][0]["confidence"] = 0.6
        self.stream.write_bytes(b"".join(canonical(r) + b"\n" for r in records))
        with self.assertRaisesRegex(ValueError, "Receipt differs"):
            mit.verified_predictions(self.source, self.stream, self.receipt)
        self.stream.write_bytes(original_bytes)
        changed_gold = (replace(self.rows[0], spans=()), self.rows[1])
        with self.assertRaisesRegex(ValueError, "Receipt differs"):
            streams.verify(changed_gold, self.scope, self.stream, self.receipt)
        self.receipt.write_text(
            json.dumps({**original, "rows": float(original["rows"])})
        )
        with self.assertRaisesRegex(ValueError, "Receipt differs"):
            mit.verified_predictions(self.source, self.stream, self.receipt)

    def test_invalid_runtime_and_failed_replacements_preserve_last_usable_pair(self):
        self.produce()
        previous = (self.stream.read_bytes(), self.receipt.read_bytes())
        raw = [json.loads(line) for line in previous[0].splitlines()]
        raw[0]["runtime_model"] = "heuristic"
        with (
            patch.object(streams, "predict_checkpoint", return_value=raw),
            self.assertRaisesRegex(ValueError, "runtime"),
        ):
            self.produce()
        raw[0]["runtime_model"] = "nuner"
        raw[0]["entities"][0]["confidence"] = 0.49
        with (
            patch.object(streams, "predict_checkpoint", return_value=raw),
            self.assertRaisesRegex(ValueError, "threshold"),
        ):
            self.produce()
        replace_path = Path.replace

        def finish(path, target):
            if target == self.receipt:
                raise OSError("authored publication failure")
            return replace_path(path, target)

        with (
            patch.object(Path, "replace", finish),
            self.assertRaisesRegex(OSError, "publication"),
        ):
            self.produce()
        self.assertEqual(
            (self.stream.read_bytes(), self.receipt.read_bytes()), previous
        )

    def test_source_and_checkpoint_cannot_be_used_as_output_paths(self):
        alias = self.root / "source-alias"
        alias.symlink_to(self.source)
        for destination in (self.source, alias, self.weights / "model.onnx", self.anno):
            with (
                self.subTest(path=destination),
                self.assertRaisesRegex(ValueError, "distinct paths"),
            ):
                streams.produce(
                    self.rows,
                    self.scope,
                    self.source,
                    self.anno,
                    self.weights,
                    destination,
                    self.receipt,
                )

    def test_distinct_output_symlinks_continue_to_address_their_files(self):
        target = self.root / "private" / "run.jsonl"
        self.stream.symlink_to(target)
        self.produce()
        self.assertTrue(self.stream.is_symlink())
        self.assertTrue(target.is_file())
        self.assertEqual(
            mit.verified_predictions(self.source, target, self.receipt)[0], self.rows
        )


if __name__ == "__main__":
    unittest.main()
