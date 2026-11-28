"""Load official Bokmål municipality names from Statistics Norway's April 2022 classification."""

import json
import re
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

CACHE_SUBDIR = "ssb"
CATALOG = "municipalities-nb-2022-04-20.json"
PUBLISHER_NOTICE = "SSB-licence.txt"
MUNICIPALITIES = 356
source_info = {
    "publisher": "Statistics Norway (SSB)",
    "classification": "Klass 131, Classification of municipalities",
    "date": "2022-04-20",
    "language": "nb",
    "municipalities": MUNICIPALITIES,
    "terms_sha256": "ec6977d93ee5d1570fb66986dd352a1b5b79e07bc757d224b473f8966d97467b",
    "terms_fingerprint": "Sort the lowercase names and hash UTF-8 with one LF after each name.",
    "cache_subdirectory": CACHE_SUBDIR,
    "selection": (
        "Each four-digit municipality code contributes the entire published name, in lowercase. "
        "Exclude 9999 (Uoppgitt). Preserve spelling, diacritics, spaces, hyphens and county "
        "qualifiers. Twenty display names combine two or three language forms with spaced "
        "hyphens. Four use parenthetical county qualifiers and ten use unspaced hyphens. "
        "Individual language forms and shortened names add no separate entries."
    ),
    "rights": (
        "Statistics Norway (SSB), https://www.ssb.no/en, publishes the classification under "
        "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Anno selects municipality "
        "codes and lowercases their official names. This dictionary covers municipalities."
    ),
    "files": [
        {
            "path": CATALOG,
            "url": "https://data.ssb.no/api/klass/v1/classifications/131/codesAt.json?date=2022-04-20&language=nb",
            "size": 63_523,
            "sha256": "ce11323db89e76bbc6c8461778ce2d2336b5e98a220346dc81c8246f4d18c378",
        },
        {
            "path": PUBLISHER_NOTICE,
            "url": "https://www.ssb.no/en/diverse/lisens",
            "projection": "Article text in publisher order with normalized whitespace",
            "size": 1_676,
            "sha256": "bd295dfc87144ddd3d845d682bce75300dd3ef0439be7acde66b96ad1bdbb575",
        },
        {
            "path": "CC-BY-4.0.txt",
            "url": "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
            "size": 18_657,
            "sha256": "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411",
        },
    ],
}


class LicenceArticle(HTMLParser):
    """Read SSB's notice independently of navigation, page assets and generated HTML IDs."""

    def __init__(self):
        super().__init__()
        self.section_depth = 0
        self.span_classes = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        classes = dict(attrs).get("class", "").split()
        if tag == "section" and (self.section_depth or "article" in classes):
            self.section_depth += 1
        if self.section_depth and tag in {"p", "h1", "h2", "br", "li"}:
            self.parts.append("\0")
        if self.section_depth and tag == "span":
            self.span_classes.append(classes)
            if "info-text" in classes:
                self.parts.append(" (")

    def handle_endtag(self, tag):
        if tag == "section" and self.section_depth:
            self.section_depth -= 1
        if (
            tag == "span"
            and self.span_classes
            and "info-text" in self.span_classes.pop()
        ):
            self.parts.append(")")

    def handle_data(self, data):
        if self.section_depth and not any(
            "glossary-closing" in c for c in self.span_classes
        ):
            self.parts.append(data)


def notice_text(html):
    parser = LicenceArticle()
    parser.feed(html.decode("utf-8"))
    parser.close()
    blocks = [" ".join(chunk.split()) for chunk in "".join(parser.parts).split("\0")]
    return ("\n".join(block for block in blocks if block) + "\n").encode()


def verified(data, spec):
    if len(data) != spec["size"] or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(
            f"Statistics Norway reference differs from its pin: {spec['path']}"
        )
    return data


def fetch(cache_dir: Path):
    """Fetch and verify the catalog and notices. Reuse complete local files offline."""
    root = cache_dir / CACHE_SUBDIR
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    missing = []
    for spec in source_info["files"]:
        path = root / spec["path"]
        if path.exists():
            verified(path.read_bytes(), spec)
        else:
            missing.append(spec)
    if not missing:
        return
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        for spec in missing:
            req = Request(spec["url"], headers={"User-Agent": "Anno dataset replay"})
            with urlopen(req, timeout=60) as response:
                if spec["path"] == PUBLISHER_NOTICE:
                    payload = notice_text(response.read())
                else:
                    payload = response.read(spec["size"] + 1)
            (stage / spec["path"]).write_bytes(verified(payload, spec))
        for spec in missing:
            (stage / spec["path"]).replace(root / spec["path"])


def parse_names(raw):
    names = {}
    for row in json.loads(raw)["codes"]:
        code, name = row["code"], row["name"]
        if (
            not isinstance(code, str)
            or not re.fullmatch(r"[0-9]{4}", code)
            or code in names
            or not isinstance(name, str)
            or not name
            or name != name.strip()
        ):
            raise ValueError(
                "Invalid or repeated Statistics Norway municipality code or name"
            )
        names[code] = name.lower()
    if names.pop("9999", None) != "uoppgitt":
        raise ValueError("Missing Statistics Norway unknown municipality code 9999")
    terms = set(names.values())
    if len(names) != MUNICIPALITIES or len(terms) != MUNICIPALITIES:
        raise ValueError("Expected one distinct complete name for each municipality")
    return terms


def load(cache_dir: Path) -> set[str]:
    """Return exact lowercase official names from verified local files, without network access."""
    root = cache_dir / CACHE_SUBDIR
    payloads = {
        spec["path"]: verified((root / spec["path"]).read_bytes(), spec)
        for spec in source_info["files"]
    }
    terms = parse_names(payloads[CATALOG])
    fingerprint = sha256(("\n".join(sorted(terms)) + "\n").encode()).hexdigest()
    if fingerprint != source_info["terms_sha256"]:
        raise ValueError(
            "Lowercase municipality names differ from the dictionary fingerprint"
        )
    return terms
