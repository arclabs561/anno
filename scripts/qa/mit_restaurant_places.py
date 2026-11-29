"""Replay native NuNER on the MIT SLS restaurant-query corpus and its Location slots."""

from itertools import groupby

import place_boundary_streams as streams
from norwegian_review_transfer import SourceRow

SCOPES = {
    split: {
        "dataset": "MitRestaurant",
        "split": split,
        "url": f"https://groups.csail.mit.edu/sls/downloads/restaurant/restaurant{split}.bio",
        "sha256": digest,
        "bytes": size,
        "rows": count,
        "reconstruction": "Original publisher tokens joined with one ASCII space, preserving spelling and case.",
    }
    for split, digest, size, count in (
        (
            "train",
            "f51794247426c975e7701011d4dba668ac6b881358f162e2c2c10709f2d17b9b",
            759_757,
            7_660,
        ),
        (
            "test",
            "09809dd126a3781c4205d06e721752054e51a10b1c98f3495ef17cd723f25ce2",
            155_722,
            1_521,
        ),
    )
}
SLOTS = {
    "Amenity",
    "Cuisine",
    "Dish",
    "Hours",
    "Location",
    "Price",
    "Rating",
    "Restaurant_Name",
}


def parse_bio(raw, split):
    """Check all BIO slot transitions and return Location spans in publisher order."""
    rows = []
    for nonempty, block in groupby(raw.decode("utf-8").splitlines(), key=bool):
        if not nonempty:
            continue
        words, tokens, places = [], [], []
        active, start, end = "", 0, 0
        for line in block:
            tag, word = line.split("\t")
            if not word or any(char.isspace() for char in word):
                raise ValueError(
                    "Expected one nonempty publisher token per MIT BIO line"
                )
            prefix, separator, slot = tag.partition("-")
            if tag != "O" and (
                prefix not in {"B", "I"} or not separator or slot not in SLOTS
            ):
                raise ValueError("Invalid MIT Restaurant BIO slot tag")
            left = end + 1 if tokens else 0
            if prefix == "I":
                if slot != active:
                    raise ValueError("An MIT inside tag must continue the same slot")
            else:
                if active == "Location":
                    places.append((start, end, "place_name"))
                active, start = slot, left
            end = left + len(word)
            words.append(word)
            tokens.append((left, end))
        if active == "Location":
            places.append((start, end, "place_name"))
        rows.append(
            SourceRow(
                "MIT Restaurant",
                split,
                f"MitRestaurant/{split}/{len(rows) + 1}",
                " ".join(words),
                tuple(tokens),
                tuple(places),
            )
        )
    return tuple(rows)


def load_split(path, split="test"):
    scope = SCOPES[split]
    rows = parse_bio(streams.read_pinned(path, scope), split)
    if len(rows) != scope["rows"]:
        raise ValueError("MIT Restaurant publisher row count changed")
    return rows


def verified_predictions(source_path, stream_path, receipt_path, split="test"):
    return streams.verify(
        load_split(source_path, split), SCOPES[split], stream_path, receipt_path
    )


if __name__ == "__main__":
    streams.replay_cli(__doc__, SCOPES, load_split)
