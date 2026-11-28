"""Read the clinician-written Norwegian reference and check its inline PHI annotations."""

import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

COHORT = "NorSynthClinical-PHI"
REVISION = "4f7d90b07e1ffeb3b384a5778119f268760ab2c0"
REPOSITORY = "https://github.com/synnobra/NorSynthClinical-PHI"
ANNOTATED = "reference_standard_annotated.txt"
PLAIN = "reference_standard_not_annotated.txt"
place_labels = {"Location"}
person_labels = {"First_Name", "Last_Name"}
LABEL_COUNTS = {
    "Age": 162,
    "First_Name": 70,
    "Last_Name": 49,
    "Date_Part": 45,
    "Health_Care_Unit": 42,
    "Date_Full": 18,
    "Location": 9,
    "Phone_Number": 9,
    "Social_Security_Number": 5,
}
ROWS = 486
SEGMENT = re.compile(r"([^<>]+)|<([A-Za-z_]+)>([^<>]+)</\2>")
TOKEN = re.compile(r"\w+|[^\w\s]")


def source_file(name, size, digest):
    return {
        "path": name,
        "url": f"https://raw.githubusercontent.com/synnobra/NorSynthClinical-PHI/{REVISION}/{name}",
        "size": size,
        "sha256": digest,
    }


source_info = {
    "repository": REPOSITORY,
    "revision": REVISION,
    "paper": "https://aclanthology.org/2021.nodalida-main.22/",
    "annotations": (
        "Two annotators independently marked PHI in clinician-written synthetic Bokmål "
        "family histories enriched with surrogate identifiers. The authors report overall "
        "exact agreement F1 of 0.94. The complete reference has one external partition."
    ),
    "label_scope": (
        "First_Name and Last_Name each mark a name component. A prediction spanning both "
        "components overlaps two separate labels. Location includes geographical names "
        "and can include addresses under the guidelines. All nine Location extents in "
        "the published file consist of a single alphabetic token. Health_Care_Unit "
        "has its own label."
    ),
    "coordinates": (
        "One source row per publisher line, numbered from one. Removing only inline "
        "tags reproduces the original Unicode text line for line, including surrounding "
        "spaces. Both UTF-8 files contain a byte-order mark and CR line separators. "
        "Cue tokens are Unicode word runs or individual non-word, non-whitespace characters."
    ),
    "rights": (
        "Bråten, Wie and Dalianis published the reference for research. The pinned "
        "repository contains no separate dataset license. The personal cache retains "
        "the authors' README and annotation guidelines."
    ),
    "rows": ROWS,
    "label_counts": LABEL_COUNTS,
    "files": [
        source_file(
            ANNOTATED,
            52_350,
            "a6109be53bf522f0c9a74f74ba95a087e0d36c70f982bc1e0fbbb7e846412ac9",
        ),
        source_file(
            PLAIN,
            43_993,
            "fd3d4383b4e2267061dedcb43ae0a26c8a774e891029a74744fcf2be58ff0e94",
        ),
        source_file(
            "README.md",
            1_402,
            "f89e73af6c525c038327a68c06a3949765811a86f606db9c0bd04447b99a3ca2",
        ),
        source_file(
            "Annotation_guidelines.pdf",
            138_939,
            "475084e20e86b8809862918a6c6031d092c2e3abad4555515daae6f238f7ca89",
        ),
    ],
}


def verify(data, spec):
    if len(data) != spec["size"] or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(
            f"NorSynthClinical-PHI file differs from its pin: {spec['path']}"
        )
    return data


def fetch(directory: Path):
    """Fetch both reference texts and their publisher documentation into a private cache."""
    root = directory / "norsynthclinical"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        for spec in source_info["files"]:
            path = root / spec["path"]
            if path.is_file():
                verify(path.read_bytes(), spec)
                continue
            request = Request(
                spec["url"], headers={"User-Agent": "Anno dataset replay"}
            )
            with urlopen(request, timeout=60) as response:
                data = verify(response.read(spec["size"] + 1), spec)
            (stage / spec["path"]).write_bytes(data)
        for path in stage.iterdir():
            path.replace(root / path.name)


def parse_row(annotated, text, line):
    from norwegian_review_transfer import SourceRow

    if not text.strip():
        raise ValueError(f"Empty NorSynthClinical-PHI sentence on line {line}")
    markup_end = text_end = 0
    spans = []
    for match in SEGMENT.finditer(annotated):
        if match.start() != markup_end:
            raise ValueError(f"Malformed PHI annotation on line {line}")
        literal, label, surface = match.groups()
        fragment = literal if label is None else surface
        start = text_end
        text_end += len(fragment)
        if text[start:text_end] != fragment:
            raise ValueError(f"PHI annotation disagrees with plain text on line {line}")
        if label is not None:
            if label not in LABEL_COUNTS or surface != surface.strip():
                raise ValueError(f"Unknown label or padded PHI span on line {line}")
            spans.append((start, text_end, label))
        markup_end = match.end()
    if markup_end != len(annotated) or text_end != len(text):
        raise ValueError(f"Incomplete PHI annotation or plain text on line {line}")
    return SourceRow(
        COHORT,
        "external",
        f"norsynthclinical:{line}",
        text,
        tuple(match.span() for match in TOKEN.finditer(text)),
        tuple(spans),
    )


def load(directory: Path):
    """Validate the complete dual-file reference, nine label totals and two notices."""
    root = directory / "norsynthclinical"
    files = {
        spec["path"]: verify((root / spec["path"]).read_bytes(), spec)
        for spec in source_info["files"]
    }
    annotations = files[ANNOTATED].decode("utf-8-sig").splitlines()
    plain = files[PLAIN].decode("utf-8-sig").splitlines()
    if len(annotations) != ROWS or len(plain) != ROWS:
        raise ValueError(
            "Unexpected sentence count in the NorSynthClinical-PHI reference"
        )
    rows = [
        parse_row(markup, text, i)
        for i, (markup, text) in enumerate(
            zip(annotations, plain, strict=True), start=1
        )
    ]
    counts = Counter(label for row in rows for _, _, label in row.spans)
    if counts != LABEL_COUNTS:
        raise ValueError(
            "NorSynthClinical-PHI label inventory differs from the reference"
        )
    return rows
