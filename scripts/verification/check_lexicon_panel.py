"""Check the native JSONL lexicon panel on authored inputs, including its historical behavior."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple


class Case(NamedTuple):
    text: str
    matches: tuple[tuple[int, str], ...]
    historical: tuple[tuple[int, str], ...] | None = None


NAMES = [
    "FJORDVIK",
    "Fjordvik Øst",
    "Fjordvik Øst Havn",
    "Ådal",
    "å",
    "å by",
    "by nord",
    "a b",
    "b c",
    "b ccc",
    "ccc dddd",
    "i\u0307界 x",
    "x abc",
    "a bb",
    "bb cc",
    "cc d",
]
PREFIXES = Case(
    "🙂 e\u0301: Fjordvik Øst Havn, Fjordvik Øst og FJORDVIK.",
    ((6, "Fjordvik Øst Havn"), (25, "Fjordvik Øst"), (41, "FJORDVIK")),
    ((6, "Fjordvik"), (25, "Fjordvik"), (41, "FJORDVIK")),
)
PERSON = Case("Fjordviking møter Dr. Ada Lin.", ())
DOCUMENTS = (
    ("names", PREFIXES),
    ("person", PERSON),
    (
        "lowercase",
        Case(
            "fra ådal til fjordvik øst havn; ådal.",
            ((4, "ådal"), (13, "fjordvik øst havn"), (32, "ådal")),
            ((4, "ådal"), (13, "fjordvik"), (32, "ådal")),
        ),
    ),
    # Only the rejected middle candidate touches both surviving names.
    ("unicode-overlap", Case("🙂 Å By Nord.", ((2, "Å"), (4, "By Nord")))),
    (
        "overlap-chain",
        Case("a b ccc dddd", ((0, "a b"), (4, "ccc dddd")), ((4, "ccc dddd"),)),
    ),
    # The competing four-scalar span has more UTF-8 bytes and a five-scalar lowercase key.
    ("source-width", Case("🙂 İ界 x abc.", ((5, "x abc"),))),
    # The longest single match takes priority despite two shorter compatible outer names.
    ("overlap-priority", Case("a bb cc d", ((2, "bb cc"),))),
    ("equal-width", Case("a b c", ((0, "a b"),))),
    # IDs are caller values. Identical texts and repeated IDs are separate input rows.
    ("names", Case("", ())),
    ("new-id", PREFIXES),
)


def spans(entities, text):
    if not isinstance(entities, list):
        raise TypeError("expected an array of native entities")
    result = []
    for entity in entities:
        start, end, surface, kind = (
            entity[k] for k in ("start", "end", "text", "type")
        )
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
            or text[start:end] != surface
            or not isinstance(kind, str)
            or not kind
        ):
            raise ValueError(f"invalid typed source span {entity!r}")
        result.append((start, end, surface, kind))
    return tuple(sorted(result))


def exercise(binary, names, documents, historical):
    requests = "".join(
        json.dumps({"id": key, "text": case.text}) + "\n" for key, case in documents
    )
    run = subprocess.run(
        [binary, names],
        input=requests,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    results = {}
    for (key, case), line in zip(documents, run.stdout.splitlines(), strict=True):
        row = json.loads(line)
        digest = sha256(case.text.encode()).hexdigest()
        if (
            row["id"],
            row["source_sha256"],
            row["baseline_model"],
            row["lexicon_model"],
        ) != (key, digest, "heuristic", "lexicon"):
            raise ValueError(f"wrong input identity, order or backend for {key!r}")
        baseline = spans(row["baseline"], case.text)
        lexicon = spans(row["lexicon"], case.text)
        expected = (
            case.historical
            if historical and case.historical is not None
            else case.matches
        )
        want = tuple((start, start + len(s), s, "LOC") for start, s in expected)
        if lexicon != want:
            raise ValueError(f"{key!r}: expected {want!r}, observed {lexicon!r}")
        if case == PERSON and not any(
            kind == "PER" and "Ada Lin" in s for _, _, s, kind in baseline
        ):
            raise ValueError("the separate heuristic output lost the authored person")
        results[key, digest] = baseline, lexicon
    return results


def check(binary, historical=False):
    binary = Path(binary).resolve()
    with TemporaryDirectory() as directory:
        names = Path(directory) / "location names.json"
        names.write_text(json.dumps(NAMES), encoding="utf-8")
        together = exercise(binary, names, DOCUMENTS, historical)
        if exercise(binary, names, DOCUMENTS[::-1], historical) != together:
            raise ValueError("reordering documents changed their predictions")
        for doc in DOCUMENTS:
            for key, isolated in exercise(binary, names, [doc], historical).items():
                if isolated != together[key]:
                    raise ValueError(
                        "predictions depend on another document in the stream"
                    )
        names.write_text(json.dumps(NAMES[::-1]), encoding="utf-8")
        if exercise(binary, names, DOCUMENTS, historical) != together:
            raise ValueError("reordering lexicon entries changed predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--historical", action="store_true", help="Expect the pinned historical decoder"
    )
    args = parser.parse_args()
    try:
        check(args.binary, args.historical)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Lexicon panel check failed: {error}\n")
    print(
        f"Verified both native backends on {len(DOCUMENTS)} JSONL rows in batches and isolation."
    )
