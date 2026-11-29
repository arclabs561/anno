"""Prepare one pinned extractor checkpoint or an entire offline CI group."""
import argparse
import hashlib
import json
from pathlib import Path

from run import HERE, verify_assets


def assets(selection, models):
    if selection == "stacked":
        from stacked import stacked_assets

        return dict(stacked_assets())
    if selection != "native":
        models = {selection: models[selection]}
    # Changes to expected spans or test cases do not invalidate a weights cache.
    return {name: {key: spec[key] for key in ("repo", "revision", "files")}
            for name, spec in models.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = json.loads((HERE / "models.json").read_text())
    parser.add_argument("selection", choices=["native", "stacked", *models])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--key", action="store_true", help="Print the cache key for these bytes")
    action.add_argument("--models", type=Path, help="Verify checkpoints in this directory")
    parser.add_argument("--fetch", action="store_true", help="Download missing or incorrect files")
    args = parser.parse_args()
    specs = assets(args.selection, models)
    if args.key:
        manifest = json.dumps(specs, sort_keys=True, separators=(",", ":")).encode()
        print(f"anno-weights-v1-{args.selection}-{hashlib.sha256(manifest).hexdigest()}")
        return
    for name, spec in specs.items():
        print(f"Verifying {spec['repo']}@{spec['revision']}", flush=True)
        verify_assets(args.models / name, spec, args.fetch)


if __name__ == "__main__":
    main()
