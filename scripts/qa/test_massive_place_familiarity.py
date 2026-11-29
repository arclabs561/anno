"""A complete authored release exercises the aggregate, its exclusions and its source pins."""

import csv
import json
import sys
import tarfile
import unittest
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import massive_place_familiarity as study


def release(records, locales):
    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for locale in locales:
            data = b"".join(
                (json.dumps(dict(r, locale=locale), ensure_ascii=False) + "\n").encode()
                for r in records
            )
            entry = tarfile.TarInfo(f"1.1/data/{locale}.jsonl")
            entry.size = len(data)
            tar.addfile(entry, BytesIO(data))
    return archive.getvalue()


class FamiliarityTests(unittest.TestCase):
    def test_every_short_padding_pattern_matches_an_independent_extent_enumeration(
        self,
    ):
        for first, second in product(("界", " ", "X "), repeat=2):
            annotation = f"L [place_name : {first}] [person : {second}] R"
            possibilities = {}
            for left, between, right in product(("", " "), repeat=3):
                a = 1 + len(left)
                b = a + len(first)
                c = b + len(between)
                d = c + len(second)
                text = f"L{left}{first}{between}{second}{right}R"
                possibilities.setdefault(text, set()).add(
                    ((a, b, "place_name"), (c, d, "person"))
                )
            for text, expected in possibilities.items():
                with self.subTest(text=text, annotation=annotation):
                    method, positions, excluded = study.project(text, annotation)
                    if len(expected) == 1:
                        self.assertIn(method, {"strict", "literal_padding"})
                        self.assertEqual({positions}, expected)
                        self.assertEqual(excluded, 0)
                    else:
                        self.assertEqual(
                            (method, positions, excluded), ("ambiguous", (), 1)
                        )

    def test_alignment_keeps_complete_slot_surfaces_and_requires_unique_extents(self):
        self.assertEqual(
            study.project("🙂界界", "🙂界 [place_name : 界]"),
            ("literal_padding", ((2, 3, "place_name"),), 0),
        )
        self.assertEqual(
            study.project("東 X", "[place_name : 東] [person : X]"),
            ("strict", ((0, 1, "place_name"), (2, 3, "person")), 0),
        )
        self.assertEqual(
            study.project("A  B", "A [place_name :  ] B"), ("ambiguous", (), 1)
        )
        for text, annotation in (
            ("XY", "[place_name : X Y]"),
            ("ø", "[place_name : Ø]"),
            ("é", "[place_name : e\u0301]"),
            ("a bc", "a b c [place_name : x]"),
            ("X", "\t[place_name : X]"),
        ):
            with self.subTest(text=text):
                self.assertEqual(study.project(text, annotation), ("unmatched", (), 1))
        self.assertEqual(
            study.project("X", "[place_name : X")[:2], ("malformed_markup", ())
        )

    def test_complete_archive_runs_offline_or_fetched_and_rejects_wrong_scope(self):
        contents = [
            ("0", "train", "🙂Å", "🙂 [place_name : Å]"),
            ("1", "train", "ignore", "[place_name : Ghost]"),
            ("2", "dev", "?", "?"),
            ("3", "test", "å Ghost", "[place_name : å] [place_name : Ghost]"),
            ("4", "test", "A  B", "A [place_name :  ] B"),
            ("5", "test", "malformed", "[place_name : malformed"),
        ]
        records = [
            dict(zip(("id", "partition", "utt", "annot_utt"), row, strict=True))
            for row in contents
        ]
        locales = frozenset({"en-US", "ja-JP"})
        payload = release(records, sorted(locales))

        def pin(raw):
            return {
                "size": len(raw),
                "sha256": sha256(raw).hexdigest(),
                "url": "https://example.invalid/",
            }

        ids = {
            s: [r["id"] for r in records if r["partition"] == p]
            for p, s in study.massive.SPLIT_NAMES.items()
        }
        digests = {
            s: sha256(
                b"".join((json.dumps(i) + "\n").encode() for i in group)
            ).hexdigest()
            for s, group in ids.items()
        }
        with (
            TemporaryDirectory() as temp,
            patch.object(study, "LOCALES", locales),
            patch.object(study, "SPLIT_ROWS", {s: len(v) for s, v in ids.items()}),
            patch.object(study, "ORDERED_IDS", digests),
            patch.object(study, "ARCHIVE", pin(payload)),
        ):
            archive, out = Path(temp) / "release.tgz", Path(temp) / "counts.csv"
            archive.write_bytes(payload)
            study.main(["--archive", str(archive), "--output", str(out)])
            written = out.read_bytes()
            with out.open(newline="") as f:
                summary = list(csv.DictReader(f))
            self.assertEqual(len(summary), 6)
            for row in summary:
                self.assertEqual(
                    sum(int(row[f"{m}_rows"]) for m in study.METHODS),
                    int(row["source_rows"]),
                )
                self.assertEqual(row["distinct_training_place_spellings"], "1")
                if row["split"] == "test":
                    self.assertEqual(
                        [
                            row[c]
                            for c in (
                                "source_rows",
                                "strict_rows",
                                "ambiguous_rows",
                                "malformed_markup_rows",
                            )
                        ],
                        ["3", "1", "1", "1"],
                    )
                    self.assertEqual(
                        [
                            row[c]
                            for c in (
                                "marked_place_slots",
                                "familiar_place_slots",
                                "unfamiliar_place_slots",
                                "excluded_place_slots_in_parseable_markup",
                            )
                        ],
                        ["2", "1", "1", "1"],
                    )
                elif row["split"] == "train":
                    self.assertEqual(
                        [
                            row[c]
                            for c in (
                                "literal_padding_rows",
                                "unmatched_rows",
                                "marked_place_slots",
                                "unfamiliar_place_slots",
                            )
                        ],
                        ["1", "1", "1", "0"],
                    )
            for secret in ("🙂", "Ghost", "malformed,", "ignore"):
                self.assertNotIn(secret, written.decode())
            with patch.object(study, "urlopen", return_value=BytesIO(payload)):
                study.main(["--fetch", "--output", str(out)])
                self.assertEqual(written, out.read_bytes())
            archive.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "pinned"):
                study.main(["--archive", str(archive), "--output", str(out)])
            self.assertEqual(written, out.read_bytes())
            for invalid, group in (
                ([*records, records[0]], sorted(locales)),
                (records[1:], sorted(locales)),
                ([*records[1::-1], *records[2:]], sorted(locales)),
                (records, ["en-US", "en-US"]),
                (records, ["en-US"]),
            ):
                wrong = release(invalid, group)
                with (
                    patch.object(study, "ARCHIVE", pin(wrong)),
                    self.assertRaises(ValueError),
                ):
                    study.measure(wrong)


if __name__ == "__main__":
    unittest.main()
