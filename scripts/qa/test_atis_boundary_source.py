"""Test ATIS query reconstruction, held-out identity and name-slot scope."""

import csv
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atis_boundary_source as atis


class AtisSourceTests(unittest.TestCase):
    def test_all_exact_unicode_spans_and_separate_directional_roles(self):
        source = (
            "BOS fly São Tomé to Zürich via ZRH today EOS\t"
            "O O B-fromloc.city_name I-fromloc.city_name O B-toloc.city_name O "
            "B-stoploc.airport_code O atis_flight#atis_airfare\n"
            "BOS Nevada Chad Kent Heathrow EOS\t"
            "O B-fromloc.state_name B-toloc.country_name B-state_name "
            "B-toloc.airport_name atis_flight"
        )
        first, second = atis.parse_rows(source.encode(), "test")
        self.assertEqual(first.text, "fly São Tomé to Zürich via ZRH today")
        self.assertEqual(first.spans, ((4, 12, "place_name"), (16, 22, "place_name")))
        self.assertEqual(
            [first.text[a:b] for a, b in first.tokens],
            ["fly", "São", "Tomé", "to", "Zürich", "via", "ZRH", "today"],
        )
        self.assertEqual(
            [second.text[a:b] for a, b, _ in second.spans], ["Nevada", "Chad", "Kent"]
        )
        self.assertEqual((first.cohort, first.split), ("ATISFlightBooking", "test"))

    def test_duplicate_and_zero_gold_utterances_keep_their_publisher_order(self):
        line = b"BOS fly now EOS\tO O B-depart_time.period_of_day atis_flight"
        rows = atis.parse_rows(b"\n".join([line, line]), "train")
        self.assertEqual([r.identity for r in rows], ["atis/train/1", "atis/train/2"])
        self.assertEqual([r.spans for r in rows], [(), ()])
        self.assertEqual(rows[0].text, rows[1].text)

    def test_rejects_sentinel_intent_alignment_and_bio_errors(self):
        invalid = [
            "BOS flight EOS O O atis_flight",
            "BOS flight EOS\tO O\tatis_flight",
            "flight EOS\tO atis_flight",
            "BOS flight END\tO O atis_flight",
            "BOS BOS EOS\tO O atis_flight",
            "BOS EOS\tO atis_flight",
            "BOS go now EOS\tO O atis_flight",
            "BOS now EOS\tB-city_name O atis_flight",
            "BOS now EOS\tO O B-city_name",
            "BOS now EOS\tO X-state_name atis_flight",
            "BOS now EOS\tO B- atis_flight",
            "BOS now EOS\tO I-city_name atis_flight",
            "BOS east west EOS\tO B-fromloc.city_name I-toloc.city_name atis_flight",
        ]
        for line in invalid:
            with self.subTest(line=line), self.assertRaises(ValueError):
                atis.parse_rows(line.encode(), "test")

    def test_source_pin_and_row_count_both_bind_the_split(self):
        raw = b"BOS go EOS\tO O atis_flight\n"
        scope = {
            **atis.SCOPES["test"],
            "sha256": sha256(raw).hexdigest(),
            "bytes": len(raw),
            "rows": 1,
        }
        with TemporaryDirectory() as temp, patch.dict(atis.SCOPES, {"test": scope}):
            path = Path(temp) / "queries"
            path.write_bytes(raw)
            self.assertEqual(atis.load_split(path, "test")[0].text, "go")
            path.write_bytes(raw.replace(b"go", b"no"))
            with self.assertRaisesRegex(ValueError, "publisher bytes"):
                atis.load_split(path, "test")
            path.write_bytes(raw)
            with patch.dict(scope, {"rows": 2}), self.assertRaisesRegex(ValueError, "complete"):
                atis.load_split(path, "test")

    def test_pins_match_independently_measured_registry_files(self):
        ledger = Path(__file__).resolve().parents[2] / "docs/eval/dataset-github-sources.csv"
        with ledger.open(encoding="utf-8", newline="") as f:
            sources = {
                r["split"]: r
                for r in csv.DictReader(f)
                if r["id"] == atis.COHORT and r["unit"] == "utterances"
            }
        for split, scope in atis.SCOPES.items():
            row = sources[split]
            self.assertEqual(
                (scope["url"], scope["sha256"], scope["bytes"], scope["rows"]),
                (row["source_url"], row["sha256"], int(row["bytes"]), int(row["value"])),
            )


if __name__ == "__main__":
    unittest.main()
