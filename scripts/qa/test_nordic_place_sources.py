"""Source replay contracts exercised with a small, authored MASSIVE-shaped archive."""

import json
import stat
import sys
import tarfile
import unittest
from hashlib import sha256
from io import BytesIO
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nordic_place_sources as src


def authored(locale):
    # Split rows are interleaved; the repeated name's second occurrence is marked.
    return [
        {
            "id": "7",
            "partition": "train",
            "locale": locale,
            "utt": "🌂 Ø, Ø",
            "annot_utt": "🌂 Ø, [place_name : Ø]",
        },
        {
            "id": "3",
            "partition": "test",
            "locale": locale,
            "utt": "e\u0301/É",
            "annot_utt": "[person : e\u0301]/[place_name : É]",
        },
        {
            "id": "18",
            "partition": "dev",
            "locale": locale,
            "utt": "tom",
            "annot_utt": "tom",
        },
        {
            "id": "2",
            "partition": "train",
            "locale": locale,
            "utt": "ø?",
            "annot_utt": "[weather_descriptor : ø]?",
        },
    ]


def jsonline(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()


def scopes(records):
    result = {}
    for partition, split in src.massive.SPLIT_NAMES.items():
        group = [r for r in records if r["partition"] == partition]
        result[split] = {
            "rows": len(group),
            "ordered_publisher_ids_sha256": sha256(
                b"".join(jsonline(r["id"]) for r in group)
            ).hexdigest(),
            "ordered_fields_sha256": sha256(
                b"".join(jsonline([r["id"], r["utt"], r["annot_utt"]]) for r in group)
            ).hexdigest(),
        }
    return result


def project(records, selected, expected=None):
    return src._project(
        b"".join(map(jsonline, records)),
        "da-DK",
        selected,
        scopes(records) if expected is None else expected,
    )


class SourceContracts(unittest.TestCase):
    def test_preserves_every_original_id_span_scalar_and_label(self):
        rows = project(authored("da-DK"), src.SPLITS)
        self.assertEqual([r.identity for r in rows], ["7", "3", "18", "2"])
        self.assertEqual(
            [r.split for r in rows], ["train", "test", "validation", "train"]
        )
        self.assertEqual([r.cohort for r in rows], ["MASSIVE da-DK"] * 4)
        self.assertEqual(rows[0].spans, ((5, 6, "place_name"),))
        self.assertEqual(rows[0].tokens, ((0, 1), (2, 3), (3, 4), (5, 6)))
        self.assertEqual(rows[1].spans, ((0, 2, "person"), (3, 4, "place_name")))
        self.assertEqual(rows[1].text, "e\u0301/É")
        self.assertEqual(rows[2].spans, ())
        self.assertEqual(rows[3].spans, ((0, 1, "weather_descriptor"),))

    def test_split_lock_does_not_parse_other_splits_labels_or_utterances(self):
        records = authored("da-DK")
        original = scopes(records)
        del records[1]["annot_utt"], records[1]["utt"]
        rows = project(records, ["validation"], original)
        self.assertEqual([r.identity for r in rows], ["18"])
        records[1]["id"] = records[0]["id"]
        with self.assertRaisesRegex(ValueError, "ID"):
            project(records, ["validation"], original)

    def test_wrong_row_scope_or_changed_markup_fails_even_at_same_row_count(self):
        for field, value in (
            ("locale", "sv-SE"),
            ("partition", "test"),
            ("partition", "validation"),
            ("id", 7),
            ("id", "７"),
            ("id", "5"),
            ("id", "2"),
            ("annot_utt", "🌂 Ø, [person : Ø]"),
            ("utt", "🌂 ø, Ø"),
            ("annot_utt", "🌂 Ø, [place_name : ø]"),
        ):
            with self.subTest(field=field, value=value):
                records = authored("da-DK")
                original = scopes(records)
                records[0][field] = value
                with self.assertRaises(ValueError):
                    project(records, src.SPLITS, original)

    def test_all_row_permutations_preserve_only_verified_within_split_order(self):
        records = authored("da-DK")
        original = scopes(records)
        for permutation in permutations(records):
            with self.subTest(ids=[r["id"] for r in permutation]):
                if [r["id"] for r in permutation if r["partition"] == "train"] == [
                    "7",
                    "2",
                ]:
                    self.assertEqual(len(project(permutation, src.SPLITS, original)), 4)
                else:
                    with self.assertRaisesRegex(ValueError, "ordered publisher IDs"):
                        project(permutation, src.SPLITS, original)

    def test_overlap_verifies_ids_on_each_locale_and_preserves_translation_pairing(
        self,
    ):
        def rows(locale):
            records = authored(locale)
            return src._project(
                b"".join(map(jsonline, records)), locale, src.SPLITS, scopes(records)
            )

        panels = {locale: rows(locale) for locale in src.LOCALES}
        with patch.object(
            src, "source_metadata", side_effect=lambda loc, s: scopes(authored(loc))[s]
        ):
            for split, result in src.translation_overlap(panels).items():
                n = 2 if split == "train" else 1
                self.assertEqual(
                    result,
                    {
                        "identical_publisher_order": True,
                        "shared_publisher_ids": n,
                        "ids_per_locale": dict.fromkeys(src.LOCALES, n),
                    },
                )
            for invalid in (
                panels["da-DK"][:-1],
                panels["da-DK"] * 2,
                panels["sv-SE"],
                panels["da-DK"][::-1],
            ):
                with self.assertRaises(ValueError):
                    src.translation_overlap({**panels, "da-DK": invalid})

    def test_archive_restore_checks_all_members_and_rights_before_publication(self):
        locale = "da-DK"
        records = authored(locale)
        data = b"".join(map(jsonline, records))
        payloads = {"data/da-DK.jsonl": data, "LICENSE": b"authored notice"}
        specs = [
            src.massive.member(name, len(value), sha256(value).hexdigest())
            for name, value in payloads.items()
        ]
        with TemporaryDirectory() as temp:
            dest, archive = Path(temp) / "cache", Path(temp) / "release.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for spec, payload in zip(specs, payloads.values(), strict=True):
                    entry = tarfile.TarInfo(spec["archive_member"])
                    entry.size = len(payload)
                    tar.addfile(entry, BytesIO(payload))
            raw = archive.read_bytes()
            archive_spec = {
                "url": "https://example.invalid/",
                "size": len(raw),
                "sha256": sha256(raw).hexdigest(),
            }
            source_scope = scopes(records)
            root = dest / "massive"
            with (
                patch.dict(src.MEMBERS, {locale: specs[0]}),
                patch.object(src, "ARCHIVE", archive_spec),
                patch.object(
                    src,
                    "source_metadata",
                    side_effect=lambda _, split: source_scope[split],
                ),
                patch.object(
                    src, "urlopen", side_effect=AssertionError("unexpected download")
                ),
            ):
                with patch.object(src, "NOTICES", [{**specs[1], "sha256": "0" * 64}]):
                    with self.assertRaisesRegex(ValueError, "pinned"):
                        src.fetch(dest, [locale], archive=archive)
                    self.assertEqual(list(root.iterdir()), [])
                with patch.object(src, "NOTICES", specs[1:]):
                    src.fetch(dest, [locale], archive=archive)
                    self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
                    for member in root.iterdir():
                        self.assertEqual(stat.S_IMODE(member.stat().st_mode), 0o600)
                    self.assertEqual(
                        src.load_split(dest, locale, "test")[0].identity, "3"
                    )
                    self.assertEqual(len(src.load(dest, locale)), 4)
                    root.chmod(0o755)
                    src.fetch(
                        dest, [locale]
                    )  # Complete cache never makes a network request.
                    self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
                    (root / "LICENSE").write_bytes(b"changed notice")
                    for action in (
                        lambda: src.load(dest, locale),
                        lambda: src.fetch(dest, [locale]),
                    ):
                        with self.assertRaisesRegex(ValueError, "pinned"):
                            action()
                    (root / "LICENSE").unlink()
                    with self.assertRaises(FileNotFoundError):
                        src.load_split(dest, locale, "train")
                    archive.write_bytes(raw[:-1])
                    with self.assertRaisesRegex(ValueError, "pinned"):
                        src.fetch(dest, [locale], archive=archive)
                    self.assertFalse((root / "LICENSE").exists())


if __name__ == "__main__":
    unittest.main()
