"""Pack the two English boundary-study inputs and their original native streams for offline replay."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import atis_boundary_source
import mit_restaurant_places
from english_ner_source_replay import EVAL, canonical, sha
from norwegian_nuner_places import write_atomic
from pack_nordic_place_replay import write_member
from place_boundary_review import validate
from place_boundary_streams import read_pinned

CORPORA = (
    (
        "confirmation",
        mit_restaurant_places,
        "mit",
        "restauranttrain.bio",
        "restauranttest.bio",
        "test-nuner",
    ),
    (
        "secondary",
        atis_boundary_source,
        "atis",
        "atis-2.train.w-intent.iob",
        "atis.test.w-intent.iob",
        "nuner-atis-test",
    ),
)
README = b"""# Private English place-boundary replay

The mit/ and atis/ directories contain the original training and test files,
complete native NuNER test predictions and their producer receipts. Keep this
personal research copy under the original sources' access terms. MIT SLS
published the restaurant data, and JointSLU supplies this edition of ATIS.

Verify the extracted files with `sha256sum -c SHA256SUMS`. Use this directory
as QUERIES and the original Nordic replay as NORDIC in the study commands.
https://github.com/arclabs561/anno/blob/main/docs/eval/place-boundary-review.md#reproduce-the-comparison
https://groups.csail.mit.edu/sls/downloads/restaurant/
https://github.com/yvchen/JointSLU/tree/fad79658f343e98c1737fcfe563e76069b62f064/data
"""


def pack(root, study_path, output):
    study = json.loads(study_path.read_bytes())
    validate(study)
    members = {}
    for key, adapter, directory, train, test, stem in CORPORA:
        for split, name in (("train", train), ("test", test)):
            member = f"{directory}/{name}"
            members[member] = read_pinned(root / member, adapter.SCOPES[split])
        stream = f"{directory}/{stem}.jsonl"
        receipt = f"{directory}/{stem}.receipt.json"
        members[stream] = (root / stream).read_bytes()
        members[receipt] = (root / receipt).read_bytes()
        evidence = study[key]["native_evidence"]
        if sha(members[stream]) != evidence["predictions_file_sha256"] or canonical(
            json.loads(members[receipt])
        ) != canonical(evidence):
            raise ValueError(
                f"Private {directory} stream or producer receipt differs from the study"
            )
    protected = {(root / name).resolve() for name in members} | {study_path.resolve()}
    if output.resolve() in protected:
        raise ValueError(
            "Choose an archive path separate from the original inputs and study"
        )
    members["README.md"] = README
    members["SHA256SUMS"] = "".join(
        f"{sha(data)}  {name}\n" for name, data in members.items()
    ).encode()
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            write_member(archive, name, data)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_atomic(output, [buffer.getvalue()], private=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Private directory containing mit/ and atis/",
    )
    parser.add_argument(
        "--study", type=Path, default=EVAL / "place-boundary-review.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pack(args.inputs, args.study, args.output)
