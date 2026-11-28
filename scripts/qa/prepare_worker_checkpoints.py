"""Prepare or verify the pinned Otter, GLiNEREL and Kniv NER files for CI."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ner_language_length import SAUERKRAUT

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import download_kniv
import prepare_otter
from _prepare_snapshot import matches, prepare


def snapshots():
    otter = prepare_otter.load_models()
    return {
        **{f"otter-{name}": spec for name, spec in otter.items()},
        "kniv": {
            "repo": download_kniv.REPO,
            "revision": download_kniv.REVISION,
            "files": download_kniv.pinned_files(ner_only=True),
        },
        "glinerel-72m": {
            "repo": "VAGOsolutions/SauerkrautLM-GLiNEREL-72m",
            "revision": "34c024bb2ea85326526f6c5d150b9afe8bbe4808",
            "files": {name: {"sha256": sha} for name, sha in SAUERKRAUT.items()},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--key", action="store_true", help="Print a key derived from the pinned inputs")
    target.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Fail on missing or damaged restored files")
    args = parser.parse_args()
    specs = snapshots()
    if args.key:
        encoded = json.dumps(specs, sort_keys=True, separators=(",", ":")).encode()
        print("worker-checkpoints-v2-" + hashlib.sha256(encoded).hexdigest())
        return
    for name, spec in specs.items():
        directory = args.directory / name
        if args.verify_only:
            for relative, expected in spec["files"].items():
                if not matches(directory / relative, expected):
                    raise ValueError(f"Missing or incorrect pinned worker checkpoint file: {directory / relative}")
        else:
            others = [other["files"]["config.json"] for key, other in specs.items()
                      if name.startswith("otter-") and key.startswith("otter-") and key != name]
            prepare(directory, spec["repo"], spec["revision"], spec["files"], other_configs=others)
        print(f"Verified {spec['repo']}@{spec['revision']} in {directory}")


if __name__ == "__main__":
    main()
