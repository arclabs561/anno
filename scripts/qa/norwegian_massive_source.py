"""Read Amazon MASSIVE 1.1's original Norwegian Bokmål utterances and slot spans."""

import json
import re
import tarfile
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

COHORT = "MASSIVE nb-NO"
ARCHIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
PUBLISHER_REVISION = "f966f21846043aabef9b0f974fa7970027f43738"
SPLIT_NAMES = {"train": "train", "dev": "validation", "test": "test"}
place_labels = {"place_name"}
person_labels = {"person"}

# Every slot in this release uses the publisher's literal "label : value" syntax.
# Consume literal and annotated fragments in sequence so repeated surfaces keep
# their original positions. Offsets are Python Unicode code point indices.
SEGMENT = re.compile(r"([^\[\]]+)|\[([a-z][a-z0-9_]*) : ([^\[\]]+)\]")
TOKEN = re.compile(r"\w+|[^\w\s]")


def member(name, size, digest):
    return {
        "path": name.rsplit("/", 1)[-1],
        "archive_member": "1.1/" + name,
        "size": size,
        "sha256": digest,
    }


source_info = {
    "repository": "https://github.com/alexa/massive",
    "release": "1.1",
    "publisher_readme": f"https://github.com/alexa/massive/blob/{PUBLISHER_REVISION}/README.md",
    "archive": {
        "url": ARCHIVE_URL,
        "size": 40_251_390,
        "sha256": "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577",
    },
    "rights": (
        "Amazon releases MASSIVE under CC BY 4.0. The release's NOTICE credits SLURP "
        "and its CITATION requests attribution to FitzGerald et al. (2022). "
        "The local cache retains the original license, notice, citation and changelog."
    ),
    "coordinates": (
        "Exact Unicode code point offsets in utt, validated against the ordered literal "
        "and slot fragments of annot_utt. Cue tokens are Unicode word runs (\\w+) or "
        "individual non-word, non-whitespace characters. Original case and spacing are retained."
    ),
    "label_scope": (
        "All 55 semantic slot types are preserved. The place and person comparisons use "
        "only place_name and person. A place_name can describe a place such as home. "
        "The task annotates intent arguments and does not exhaustively label named entities."
    ),
    "partitions": {
        "train": {
            "rows": 11_514,
            "ordered_fields_sha256": "fe56cff911a9dd0b17a5bccd19c556e98d04954f16755f2a428536df1617cdd6",
        },
        "validation": {
            "rows": 2_033,
            "ordered_fields_sha256": "70f423b691388c91f627b28191933bb19bdf7c3d0752ad798589ba6f382a10ca",
        },
        "test": {
            "rows": 2_974,
            "ordered_fields_sha256": "0e6f4e3fe751649c8d7e60b1376e19c83c66ac0e932915bcaeb53c3077d8adfe",
        },
    },
    "partition_fingerprint": (
        "Ordered UTF-8 JSON lines [id, utt, annot_utt] in source order within each "
        "partition, using ensure_ascii=False, comma/colon separators and one LF per row."
    ),
    "files": [
        member(
            "data/nb-NO.jsonl",
            11_955_280,
            "4e25d312848540aa72ad76d4eb5d061d27917d067defeacabb71b0ef78f78fe2",
        ),
        member(
            "LICENSE",
            18_704,
            "c2e6ea015269147de02117ebdd91f30ef09831251f5345fa8365273b1db1d435",
        ),
        member(
            "NOTICE.md",
            502,
            "b90534ccd20c6f0e1e5239567af0d150496339542b75a15bfbc3e1e737593ddb",
        ),
        member(
            "CITATION.md",
            1_128,
            "96d21569b0e2f3b64e7e8a2ff22a5b15570ec3f7f93ffdc26efb01d366fe073f",
        ),
        member(
            "CHANGELOG.md",
            92,
            "cec9628a93c718dbbe44cfd63400b5828fb0200264de4cf9c4d3c434ceb435e9",
        ),
    ],
}


def verify(data, spec, label):
    if len(data) != spec["size"] or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"MASSIVE {label} differs from the pinned 1.1 release")
    return data


def fetch(directory: Path):
    """Restore only Norwegian and the four release notices, reusing verified files."""
    root = directory / "massive"
    missing = []
    for spec in source_info["files"]:
        path = root / spec["path"]
        if path.is_file():
            verify(path.read_bytes(), spec, path.name)
        else:
            missing.append(spec)
    if not missing:
        return
    source = source_info["archive"]
    request = Request(source["url"], headers={"User-Agent": "Anno dataset replay"})
    with urlopen(request, timeout=120) as response:
        raw = verify(response.read(source["size"] + 1), source, "archive")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=root) as temporary,
        tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive,
    ):
        stage = Path(temporary)
        for spec in missing:
            entry = archive.getmember(spec["archive_member"])
            if not entry.isfile() or entry.size != spec["size"]:
                raise ValueError(
                    f"Unexpected MASSIVE archive member for {spec['path']}"
                )
            payload = archive.extractfile(entry)
            if payload is None:
                raise ValueError(f"Unreadable MASSIVE member {spec['path']}")
            with payload:
                data = verify(payload.read(), spec, spec["path"])
            (stage / spec["path"]).write_bytes(data)
        for spec in missing:
            (stage / spec["path"]).replace(root / spec["path"])


def slot_spans(text, annotation):
    """Verify both complete utterances and return the ordered, typed source extents."""
    text_offset = 0
    annotation_offset = 0
    spans = []
    for match in SEGMENT.finditer(annotation):
        if match.start() != annotation_offset:
            raise ValueError("Malformed MASSIVE slot annotation")
        literal, label, surface = match.groups()
        fragment = literal if label is None else surface
        if not text.startswith(fragment, text_offset):
            raise ValueError("MASSIVE slot annotation disagrees with utt")
        end = text_offset + len(fragment)
        if label is not None:
            spans.append((text_offset, end, label))
        text_offset = end
        annotation_offset = match.end()
    if annotation_offset != len(annotation) or text_offset != len(text):
        raise ValueError("MASSIVE slot annotation does not cover the complete utt")
    return tuple(spans)


def load(directory: Path):
    """Check all pinned files and source row identities before returning the cohort."""
    from norwegian_review_transfer import SourceRow

    root = directory / "massive"
    raw = None
    for spec in source_info["files"]:
        data = verify((root / spec["path"]).read_bytes(), spec, spec["path"])
        if spec["path"] == "nb-NO.jsonl":
            raw = data
    if raw is None:
        raise ValueError("Missing MASSIVE nb-NO utterances")
    rows = []
    seen = set()
    counts = Counter()
    digests = {s: sha256() for s in SPLIT_NAMES.values()}
    for line in raw.splitlines():
        record = json.loads(line)
        identity = record["id"]
        if record["locale"] != "nb-NO" or record["partition"] not in SPLIT_NAMES:
            raise ValueError("Unexpected MASSIVE locale or partition")
        if (
            not isinstance(identity, str)
            or not identity.isascii()
            or not identity.isdecimal()
            or identity in seen
        ):
            raise ValueError("MASSIVE utterance ID is invalid or repeated")
        seen.add(identity)
        split = SPLIT_NAMES[record["partition"]]
        counts[split] += 1
        text = record["utt"]
        annotation = record["annot_utt"]
        canonical = json.dumps(
            [identity, text, annotation], ensure_ascii=False, separators=(",", ":")
        )
        digests[split].update((canonical + "\n").encode())
        rows.append(
            SourceRow(
                COHORT,
                split,
                identity,
                text,
                tuple(m.span() for m in TOKEN.finditer(text)),
                slot_spans(text, annotation),
            )
        )
    for split, spec in source_info["partitions"].items():
        if (
            counts[split] != spec["rows"]
            or digests[split].hexdigest() != spec["ordered_fields_sha256"]
        ):
            raise ValueError(
                f"MASSIVE {split} scope or ordered utterance identity changed"
            )
    return rows
