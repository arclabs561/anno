"""Restore the three pinned MASSIVE 1.1 Nordic locale members and their notices."""

import json
import tarfile
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import norwegian_massive_source as massive
from english_ner_source_replay import canonical
from norwegian_review_transfer import SourceRow

LOCALES = ("nb-NO", "da-DK", "sv-SE")
SPLITS = tuple(massive.SPLIT_NAMES.values())
ARCHIVE = massive.source_info["archive"]
NOTICES = massive.source_info["files"][1:]
MEMBERS = {
    "nb-NO": massive.source_info["files"][0],
    "da-DK": massive.member(
        "data/da-DK.jsonl",
        11_937_569,
        "29df4f5e464dfa2613b2d1b60fc1fd35f8536f12dbab4db13f65bc35dbbf3876",
    ),
    "sv-SE": massive.member(
        "data/sv-SE.jsonl",
        11_949_666,
        "eefb7dfc7eda3a84b4e5e94fd4981f9f34e726d097348ed112e3966188d3daf2",
    ),
}
# JSON strings plus LF, in publisher order within each split. All three locale
# members translate the *same* ordered utterance IDs.
ORDERED_IDS = {
    "train": "868bb2fcf8d32dc353f137ef1c9a99ac6392505a9a787a61e08e31bd1e4bc611",
    "validation": "bdc5ed3bfa062c45faae11eb4deb5b0f7a396ef084c1e2568e427d596f5f83c3",
    "test": "9dd3750bfc40f41d6ee1bd9abc813ab5e4255561916eff1044aaae538923624b",
}
# Each digest covers original [id, utt, annot_utt] JSON lines for the indicated
# locale, in exactly the encoding used by the Norwegian publisher replay.
ORDERED_FIELDS = {
    "nb-NO": {
        s: p["ordered_fields_sha256"]
        for s, p in massive.source_info["partitions"].items()
    },
    "da-DK": {
        "train": "33cd86abb4ab075c5e31ea831bbcaf8741a3bd7e4e8803077a3e79e6e5b50221",
        "validation": "1b94a470bc0ead5fb3de3582aa32bb2e5e8d5c43364a2afbf45bd4711ea38e30",
        "test": "578c086ca3a700eae2ddd8d3ba84c33382db0271630635c98233025de4f16b7a",
    },
    "sv-SE": {
        "train": "70585a5bd419d6034dccd4faa04ee38d9b44a3eae4e37b58ad5993062fb5cbcf",
        "validation": "6819e4d831f1acfc85c257368cdfe7979e1b70e7c5e1d339fcc06f948d2cae46",
        "test": "45b4e79270da45caaa36a8ab5caaa1c4b261da2d50c4de2692b18c1181422c99",
    },
}


def source_metadata(locale, split):
    if locale not in LOCALES or split not in SPLITS:
        raise ValueError("Unknown MASSIVE locale or split")
    return {
        "archive_sha256": ARCHIVE["sha256"],
        "member_sha256": MEMBERS[locale]["sha256"],
        "ordered_publisher_ids_sha256": ORDERED_IDS[split],
        "ordered_fields_sha256": ORDERED_FIELDS[locale][split],
        "rows": massive.source_info["partitions"][split]["rows"],
    }


def fetch(cache, locales=LOCALES, *, archive=None):
    """Restore requested verified members to private files under cache/massive."""
    locales = tuple(locales)
    if not locales or not set(locales) <= set(LOCALES):
        raise ValueError("Choose at least one supported MASSIVE locale")
    root = Path(cache) / "massive"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # An older MASSIVE cache may have been created with a permissive umask.
    root.chmod(0o700)
    missing = []
    for spec in [*(MEMBERS[loc] for loc in dict.fromkeys(locales)), *NOTICES]:
        path = root / spec["path"]
        if path.is_file():
            massive.verify(path.read_bytes(), spec, path.name)
        else:
            missing.append(spec)
    if not missing:
        return
    if archive is None:
        request = Request(
            ARCHIVE["url"], headers={"User-Agent": "Anno Nordic place review"}
        )
        with urlopen(request, timeout=120) as response:
            raw = response.read(ARCHIVE["size"] + 1)
    else:
        raw = Path(archive).read_bytes()
    massive.verify(raw, ARCHIVE, "archive")
    with (
        TemporaryDirectory(dir=root) as temp,
        tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as tar,
    ):
        stage = Path(temp)
        for spec in missing:
            entry = tar.getmember(spec["archive_member"])
            if not entry.isfile() or entry.size != spec["size"]:
                raise ValueError(
                    f"Unexpected MASSIVE archive member for {spec['path']}"
                )
            payload = tar.extractfile(entry)
            if payload is None:
                raise ValueError(f"Unreadable MASSIVE member {spec['path']}")
            with payload:
                data = massive.verify(payload.read(), spec, spec["path"])
            target = stage / spec["path"]
            target.write_bytes(data)
            target.chmod(0o600)
        for spec in missing:
            (stage / spec["path"]).replace(root / spec["path"])


def _project(raw, locale, selected, scopes):
    ids, rows = set(), []
    counts = Counter()
    id_digests = {s: sha256() for s in SPLITS}
    fields = {s: sha256() for s in selected}
    for line in raw.splitlines():
        rec = json.loads(line)
        identity = rec["id"]
        if (
            rec["locale"] != locale
            or rec["partition"] not in massive.SPLIT_NAMES
            or not isinstance(identity, str)
            or not identity.isascii()
            or not identity.isdecimal()
            or identity in ids
        ):
            raise ValueError(
                "Unexpected MASSIVE locale, partition or repeated/invalid row ID"
            )
        ids.add(identity)
        split = massive.SPLIT_NAMES[rec["partition"]]
        counts[split] += 1
        id_digests[split].update(canonical(identity) + b"\n")
        if split not in selected:
            continue
        text, annotation = rec["utt"], rec["annot_utt"]
        if not isinstance(text, str) or not isinstance(annotation, str):
            raise TypeError("MASSIVE utterance and slot annotation must be strings")
        fields[split].update(canonical([identity, text, annotation]) + b"\n")
        rows.append(
            SourceRow(
                f"MASSIVE {locale}",
                split,
                identity,
                text,
                tuple(m.span() for m in massive.TOKEN.finditer(text)),
                massive.slot_spans(text, annotation),
            )
        )
    for split in SPLITS:
        meta = scopes[split]
        if (
            counts[split] != meta["rows"]
            or id_digests[split].hexdigest() != meta["ordered_publisher_ids_sha256"]
        ):
            raise ValueError(f"MASSIVE {locale} {split} ordered publisher IDs changed")
        if (
            split in selected
            and fields[split].hexdigest() != meta["ordered_fields_sha256"]
        ):
            raise ValueError(
                f"MASSIVE {locale} {split} ordered publisher fields changed"
            )
    return rows


def _load(cache, locale, selected):
    if locale not in LOCALES or not selected or not set(selected) <= set(SPLITS):
        raise ValueError("Unknown MASSIVE locale or split")
    root = Path(cache) / "massive"
    for spec in NOTICES:
        massive.verify((root / spec["path"]).read_bytes(), spec, spec["path"])
    spec = MEMBERS[locale]
    raw = massive.verify((root / spec["path"]).read_bytes(), spec, spec["path"])
    return _project(
        raw, locale, selected, {s: source_metadata(locale, s) for s in SPLITS}
    )


def load(cache, locale):
    """Read all rows in member order, with original Unicode coordinates and slot types."""
    return _load(cache, locale, SPLITS)


def load_split(cache, locale, split):
    """Materialize labels and text only for the selected split from its pinned member."""
    return _load(cache, locale, (split,))


def translation_overlap(rows_by_locale):
    """Count shared publisher IDs by partition across the supplied complete locales."""
    if len(rows_by_locale) < 2 or not rows_by_locale.keys() <= set(LOCALES):
        raise ValueError("Compare at least two supported MASSIVE locales")
    ids = {s: {} for s in SPLITS}
    for locale, rows in rows_by_locale.items():
        by_split = {s: [] for s in SPLITS}
        seen = set()
        for row in rows:
            if (
                row.cohort != f"MASSIVE {locale}"
                or row.split not in SPLITS
                or row.identity in seen
            ):
                raise ValueError(
                    "MASSIVE overlap has wrong locale, partition or duplicate ID"
                )
            seen.add(row.identity)
            by_split[row.split].append(row.identity)
        for split, ordered in by_split.items():
            scope = source_metadata(locale, split)
            if (
                len(ordered) != scope["rows"]
                or sha256(b"".join(canonical(i) + b"\n" for i in ordered)).hexdigest()
                != scope["ordered_publisher_ids_sha256"]
            ):
                raise ValueError(
                    f"MASSIVE overlap requires the complete ordered {locale} {split} source"
                )
            ids[split][locale] = ordered
    result = {}
    for split, panels in ids.items():
        values = list(panels.values())
        result[split] = {
            "ids_per_locale": {locale: len(group) for locale, group in panels.items()},
            "shared_publisher_ids": len(
                set.intersection(*(set(group) for group in values))
            ),
            "identical_publisher_order": all(
                group == values[0] for group in values[1:]
            ),
        }
    return result
