"""Verify the pinned AdaptNER runtime files and replay the nested Wojood case offline."""

import argparse
from pathlib import Path

from checkpoint_replay.run import check_case, digest, verify_runtime

# Converted from the SHA-256-verified source in scripts/export_adaptner.py.
RUNTIME_FILES = {
    "model.onnx": "5158855e9ac01a17012e64708ddbd414a3ef2cf5e6ce5edb3c4cac5f09f11b42",
    "adaptner.json": "68c241ce5d1066b7c876e3abd0a3af20bb7db5580cc0014e5833336245dc99f1",
    "tokenizer.json": "b822d30d37de1d87400e891701268c0f8acf979c5ecc0eb424e831407cbe3498",
}
# The released_weights_recover_nested_date_in_event regression in adaptner.rs
# uses this same sentence. Include every CLI span in Unicode character offsets.
CASE = {
    "text": "خارطة فلسطين تبين طرق التهجير التي سلكها الفلسطينيون أثناء حرب 1948 ( النكبة ) .",
    "labels": [],
    "entities": [
        [6, 12, "GPE"],
        [41, 52, "NORP"],
        [59, 67, "EVENT"],
        [63, 67, "DATE"],
        [70, 76, "EVENT"],
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    directory = args.models.resolve(strict=True)
    if {path.name for path in directory.iterdir()} != RUNTIME_FILES.keys():
        raise ValueError(f"Expected only the three AdaptNER runtime files in {directory}")
    for name, expected in RUNTIME_FILES.items():
        path = directory / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Unexpected AdaptNER runtime file: {name}")
    binary = args.binary.resolve(strict=True)
    verify_runtime(binary)
    spec = {"backend": "adaptner", "env": "ADAPTNER_MODEL_DIR", "runtime_model": "Arabic-AdaptNER"}
    check_case(binary, directory, spec, CASE)
    print("Verified three runtime files and five exact Arabic spans, including DATE within EVENT.")


if __name__ == "__main__":
    main()
