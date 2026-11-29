"""Replay the JointSLU ATIS geography slots on token-joined English flight queries."""

import re

from norwegian_review_transfer import SourceRow
from place_boundary_streams import read_pinned, replay_cli, verify
from prepare_domain_fixtures import coarse_label

COHORT = "ATISFlightBooking"
REVISION = "fad79658f343e98c1737fcfe563e76069b62f064"
BASE = f"https://raw.githubusercontent.com/yvchen/JointSLU/{REVISION}/data/"
PINS = {
    "train": (
        "atis-2.train.w-intent.iob",
        808016,
        "c4b1fe74c23b226814ca0cb905eb68190226f3954799277a873a7d29347b7d0e",
        4478,
    ),
    "test": (
        "atis.test.w-intent.iob",
        153924,
        "744bc272bce1c6a828df7b5580b47a4aee2ad2019e5d2376c348bea1c15f0d6e",
        893,
    ),
}
SCOPES = {
    split: {
        "dataset": COHORT,
        "split": split,
        "url": BASE + filename,
        "sha256": digest,
        "bytes": size,
        "rows": count,
        "reconstruction": "Original word forms between BOS and EOS joined with one ASCII space.",
        "gold": "All city_name, state_name and country_name BIO spans, including directional roles.",
    }
    for split, (filename, size, digest, count) in PINS.items()
}
INTENT = re.compile(r"atis_[a-z0-9_]+(?:#atis_[a-z0-9_]+)*")
BIO = re.compile(r"([BI])-([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*)")


def parse_rows(raw, split):
    """Project every ordered query and its full BIO2 geography into character bounds."""
    if split not in SCOPES:
        raise ValueError(f"Unknown ATIS split {split!r}")
    rows = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        identity = f"atis/{split}/{number}"
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"Expected words and tags in two tab-separated fields at {identity}")
        words, tags = (field.split() for field in fields)
        if (
            len(words) < 3
            or len(words) != len(tags)
            or (words[0], words[-1], tags[0]) != ("BOS", "EOS", "O")
            or any(word in {"BOS", "EOS"} for word in words[1:-1])
            or not INTENT.fullmatch(tags[-1])
        ):
            raise ValueError(f"Invalid ATIS sentinels, intent or token/tag alignment at {identity}")
        bounds, places = [], []
        start, previous = 0, None
        for word, tag in zip(words[1:-1], tags[1:-1], strict=True):
            end = start + len(word)
            bounds.append((start, end))
            if tag == "O":
                previous = None
            else:
                match = BIO.fullmatch(tag)
                if not match:
                    raise ValueError(f"Invalid ATIS BIO tag at {identity}")
                prefix, role = match.groups()
                if prefix == "I" and role != previous:
                    raise ValueError(f"Unmatched ATIS BIO continuation at {identity}")
                if coarse_label("atis", role) == "LOC":
                    if prefix == "B":
                        places.append((start, end, "place_name"))
                    else:
                        places[-1] = (places[-1][0], end, "place_name")
                previous = role
            start = end + 1
        rows.append(
            SourceRow(COHORT, split, identity, " ".join(words[1:-1]), tuple(bounds), tuple(places))
        )
    return tuple(rows)


def load_split(source_path, split="test"):
    scope = SCOPES[split]
    rows = parse_rows(read_pinned(source_path, scope), split)
    if len(rows) != scope["rows"]:
        raise ValueError(f"Expected the complete JointSLU ATIS {split} split")
    return rows


def verified_predictions(source_path, stream_path, receipt_path, split="test"):
    return verify(load_split(source_path, split), SCOPES[split], stream_path, receipt_path)


if __name__ == "__main__":
    replay_cli(__doc__, SCOPES, load_split)
