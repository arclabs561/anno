"""Check that the official dictionary preserves full names and its source notices."""

import json
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import norwegian_municipality_source as ssb


def fixture_codes():
    return [
        {"code": "0101", "name": "Návvu - Havøy - Suensaari", "shortName": "Havøy"},
        {"code": "0102", "name": "Øy (Nord)"},
        {"code": "0103", "name": "Øy (Sør)"},
        {"code": "0104", "name": "Sør-Fjord", "presentationName": "Fjord"},
        {"code": "9999", "name": "Uoppgitt"},
    ]


class MunicipalitySourceTests(unittest.TestCase):
    def test_only_complete_official_names_enter_the_dictionary(self):
        with patch.object(ssb, "MUNICIPALITIES", 4):
            names = ssb.parse_names(json.dumps({"codes": fixture_codes()}))
        self.assertEqual(
            names, {"návvu - havøy - suensaari", "øy (nord)", "øy (sør)", "sør-fjord"}
        )

    def test_missing_unknown_or_ambiguous_codes_fail(self):
        original = fixture_codes()
        for rows in (
            original[:-1],
            original + [original[1]],
            [{"code": "101", "name": "Bukt"}, *original[1:]],
            [{**original[0], "name": "ØY (NORD)"}, *original[1:]],
        ):
            with patch.object(ssb, "MUNICIPALITIES", 4), self.assertRaises(ValueError):
                ssb.parse_names(json.dumps({"codes": rows}))

    def test_pinned_downloads_are_atomic_and_replay_offline(self):
        raw = json.dumps({"codes": fixture_codes()}, ensure_ascii=False).encode()
        page = (
            b'<section>Unrelated content</section><section class="xp-part article">'
            b'<h1>Licence</h1><p>Give credit<span class="info-text">Statistics Norway</span>'
            b'<span class="glossary-closing">Close</span>, link to the licence.</p></section>'
            b"<footer>Footer</footer>"
        )
        notice = b"Licence\nGive credit (Statistics Norway), link to the licence.\n"
        files = {
            ssb.CATALOG: raw,
            ssb.PUBLISHER_NOTICE: notice,
            "CC-BY-4.0.txt": b"Terms\n",
        }
        specs = [
            {
                "path": name,
                "url": f"https://example.test/{name}",
                "size": len(data),
                "sha256": sha256(data).hexdigest(),
            }
            for name, data in files.items()
        ]
        names = "návvu - havøy - suensaari\nsør-fjord\nøy (nord)\nøy (sør)\n".encode()
        with (
            TemporaryDirectory() as temp,
            patch.dict(
                ssb.source_info, files=specs, terms_sha256=sha256(names).hexdigest()
            ),
            patch.object(ssb, "MUNICIPALITIES", 4),
        ):
            root = Path(temp)
            cached = root / ssb.CACHE_SUBDIR
            with (
                patch.object(
                    ssb,
                    "urlopen",
                    side_effect=[BytesIO(raw), BytesIO(page), BytesIO(b"changed")],
                ),
                self.assertRaisesRegex(ValueError, "differs from its pin"),
            ):
                ssb.fetch(root)
            self.assertEqual(list(cached.iterdir()), [])
            with patch.object(
                ssb,
                "urlopen",
                side_effect=[BytesIO(raw), BytesIO(page), BytesIO(b"Terms\n")],
            ):
                ssb.fetch(root)
            self.assertEqual((cached / ssb.PUBLISHER_NOTICE).read_bytes(), notice)
            with patch.object(
                ssb, "urlopen", side_effect=AssertionError("unexpected download")
            ):
                ssb.fetch(root)
                self.assertEqual(ssb.load(root), set(names.decode().splitlines()))
                (cached / ssb.PUBLISHER_NOTICE).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "differs from its pin"):
                    ssb.load(root)
                with self.assertRaisesRegex(ValueError, "differs from its pin"):
                    ssb.fetch(root)


if __name__ == "__main__":
    unittest.main()
