"""Measure marked place spelling familiarity on all language files of Amazon MASSIVE 1.1."""

import argparse
import csv
import json
import tarfile
from collections import Counter
from functools import cache
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import norwegian_massive_source as massive
from english_ner_source_replay import canonical
from nordic_place_sources import ARCHIVE, ORDERED_IDS, SPLITS
from norwegian_nuner_places import write_atomic

LOCALES = frozenset(
    [
        "af-ZA",
        "am-ET",
        "ar-SA",
        "az-AZ",
        "bn-BD",
        "ca-ES",
        "cy-GB",
        "da-DK",
        "de-DE",
        "el-GR",
        "en-US",
        "es-ES",
        "fa-IR",
        "fi-FI",
        "fr-FR",
        "he-IL",
        "hi-IN",
        "hu-HU",
        "hy-AM",
        "id-ID",
        "is-IS",
        "it-IT",
        "ja-JP",
        "jv-ID",
        "ka-GE",
        "km-KH",
        "kn-IN",
        "ko-KR",
        "lv-LV",
        "ml-IN",
        "mn-MN",
        "ms-MY",
        "my-MM",
        "nb-NO",
        "nl-NL",
        "pl-PL",
        "pt-PT",
        "ro-RO",
        "ru-RU",
        "sl-SL",
        "sq-AL",
        "sv-SE",
        "sw-KE",
        "ta-IN",
        "te-IN",
        "th-TH",
        "tl-PH",
        "tr-TR",
        "ur-PK",
        "vi-VN",
        "zh-CN",
        "zh-TW",
    ]
)
SPLIT_ROWS = {s: info["rows"] for s, info in massive.source_info["partitions"].items()}
METHODS = ("strict", "literal_padding", "unmatched", "ambiguous", "malformed_markup")
FIELDS = (
    "locale",
    "split",
    "source_rows",
    *(f"{key}_rows" for key in METHODS),
    "marked_place_slots",
    "strict_marked_place_slots",
    "literal_padding_marked_place_slots",
    "excluded_place_slots_in_parseable_markup",
    "distinct_training_place_spellings",
    "familiar_place_slots",
    "unfamiliar_place_slots",
    "ordered_publisher_ids_sha256",
    "ordered_fields_sha256",
    "member_sha256",
    "archive_sha256",
)


def _optional_padding(segments, i):
    label, value = segments[i]
    if label is not None:
        return (value,)
    # Only an ASCII space immediately outside a bracket may be absent from utt.
    # A one-space literal between adjacent slots can disappear just once.
    starts = (0, 1) if i and value.startswith(" ") else (0,)
    ends = (
        (len(value), len(value) - 1)
        if i + 1 < len(segments) and value.endswith(" ")
        else (len(value),)
    )
    return tuple(dict.fromkeys(value[a:b] for a in starts for b in ends if a <= b))


def project(text, annotation):
    """Return method, exact original slot extents, and parseable excluded place labels."""
    try:
        return "strict", massive.slot_spans(text, annotation), 0
    except ValueError:
        pass
    end, segments = 0, []
    for m in massive.SEGMENT.finditer(annotation):
        if m.start() != end:
            return "malformed_markup", (), 0
        literal, label, surface = m.groups()
        segments.append((label, literal if label is None else surface))
        end = m.end()
    if end != len(annotation):
        return "malformed_markup", (), 0

    @cache
    def align(i, offset):
        if i == len(segments):
            return ((),) if offset == len(text) else ()
        label, _ = segments[i]
        answers = set()
        for fragment in _optional_padding(segments, i):
            if text.startswith(fragment, offset):
                after = offset + len(fragment)
                prefix = () if label is None else ((offset, after, label),)
                for suffix in align(i + 1, after):
                    answers.add(prefix + suffix)
                    # Histories at one source offset share all remaining transitions:
                    # two distinct complete sets of extents suffice to prove ambiguity.
                    if len(answers) == 2:
                        return tuple(answers)
        return tuple(answers)

    positions = align(0, 0)
    if len(positions) == 1:
        return "literal_padding", positions[0], 0
    places = sum(label == "place_name" for label, _ in segments)
    return ("ambiguous" if positions else "unmatched"), (), places


def _locale_rows(stream, locale):
    identities, member = set(), sha256()
    counts = {s: Counter() for s in SPLITS}
    places = {s: Counter() for s in SPLITS}
    ids = {s: sha256() for s in SPLITS}
    fields = {s: sha256() for s in SPLITS}
    for line in stream:
        member.update(line)
        rec = json.loads(line)
        identity, text, annotation = rec["id"], rec["utt"], rec["annot_utt"]
        if (
            rec["locale"] != locale
            or rec["partition"] not in massive.SPLIT_NAMES
            or not isinstance(identity, str)
            or not identity.isascii()
            or not identity.isdecimal()
            or identity in identities
            or not isinstance(text, str)
            or not isinstance(annotation, str)
        ):
            raise ValueError(f"Invalid or repeated publisher row in {locale}")
        identities.add(identity)
        split = massive.SPLIT_NAMES[rec["partition"]]
        ids[split].update(canonical(identity) + b"\n")
        fields[split].update(canonical([identity, text, annotation]) + b"\n")
        method, spans, excluded_places = project(text, annotation)
        c = counts[split]
        c["source_rows"] += 1
        c[f"{method}_rows"] += 1
        c["excluded_place_slots_in_parseable_markup"] += excluded_places
        for a, b, label in spans:
            if label == "place_name":
                c[f"{method}_marked_place_slots"] += 1
                places[split][text[a:b].lower()] += 1

    train = places["train"]
    for split in SPLITS:
        c = counts[split]
        if (
            c["source_rows"] != SPLIT_ROWS[split]
            or ids[split].hexdigest() != ORDERED_IDS[split]
        ):
            raise ValueError(
                f"Incomplete or different publisher ID sequence for {locale} {split}"
            )
        marked = places[split].total()
        familiar = sum(n for spelling, n in places[split].items() if spelling in train)
        yield {
            **dict.fromkeys(FIELDS, 0),
            **c,
            "locale": locale,
            "split": split,
            "marked_place_slots": marked,
            "distinct_training_place_spellings": len(train),
            "familiar_place_slots": familiar,
            "unfamiliar_place_slots": marked - familiar,
            "ordered_publisher_ids_sha256": ids[split].hexdigest(),
            "ordered_fields_sha256": fields[split].hexdigest(),
            "member_sha256": member.hexdigest(),
            "archive_sha256": ARCHIVE["sha256"],
        }


def measure(payload):
    """Verify the whole release and process one locale at a time in publisher row order."""
    massive.verify(payload, ARCHIVE, "archive")
    results = {}
    with tarfile.open(fileobj=BytesIO(payload), mode="r|gz") as archive:
        for entry in archive:
            if not entry.name.startswith("1.1/data/") or not entry.name.endswith(
                ".jsonl"
            ):
                continue
            locale = entry.name.removeprefix("1.1/data/").removesuffix(".jsonl")
            if locale not in LOCALES or locale in results or not entry.isfile():
                raise ValueError(
                    f"Unexpected or repeated MASSIVE locale member {entry.name}"
                )
            stream = archive.extractfile(entry)
            if stream is None:
                raise ValueError(f"Unreadable MASSIVE language file {locale}")
            with stream:
                results[locale] = list(_locale_rows(stream, locale))
    if results.keys() != LOCALES:
        raise ValueError("Missing one or more pinned MASSIVE language files")
    return [row for locale in sorted(results) for row in results[locale]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--archive", type=Path, help="Local original amazon-massive-dataset-1.1.tar.gz"
    )
    source.add_argument(
        "--fetch",
        action="store_true",
        help="Read the pinned original release from its publisher",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Aggregate CSV with no source text"
    )
    args = parser.parse_args(argv)
    if args.archive is not None:
        if args.archive.resolve() == args.output.resolve():
            parser.error("Choose an output separate from the original archive")
        with args.archive.open("rb") as data:
            payload = data.read(ARCHIVE["size"] + 1)
    else:
        request = Request(
            ARCHIVE["url"], headers={"User-Agent": "Anno MASSIVE spelling study"}
        )
        with urlopen(request, timeout=120) as response:
            payload = response.read(ARCHIVE["size"] + 1)
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(measure(payload))
    write_atomic(args.output, [output.getvalue().encode()])


if __name__ == "__main__":
    main()
