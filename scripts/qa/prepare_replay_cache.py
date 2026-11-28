"""Stage reviewed public model files into a clean, revision-pinned Hub cache for CI."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _prepare_snapshot import pinned_inputs, prepare


def stage(cache, hub, repo, revision, hashes):
    """Repair reviewed files from the publisher and expose only those files to loaders."""
    key = repo.replace("/", "--")
    source = cache / key
    prepare(source, repo, revision, {name: {"sha256": sha} for name, sha in hashes.items()})
    snapshot = hub / f"models--{key}" / "snapshots" / revision
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    return pinned_inputs(source, snapshot, hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("relex", "maverick"))
    parser.add_argument("files", type=Path, help="Dedicated directory for the Actions model cache")
    parser.add_argument("hub", type=Path, help="Fresh working Hub directory, separate from the Actions cache")
    args = parser.parse_args()

    if args.model == "relex":
        sys.path.insert(0, str(ROOT / "scripts/qa/joint_baseline"))
        from relex_predicate_ranking import MODEL_FILES, MODEL_REVISION
        fixture = json.loads((ROOT / "testdata/grounded/gliner_relex_reference.json").read_text())
        if fixture["revision"] != MODEL_REVISION:
            raise ValueError("RelEx exporter and panel pin different revisions")
        stage(args.files, args.hub, fixture["checkpoint"], MODEL_REVISION, MODEL_FILES)
    else:
        pins = json.loads((ROOT / "crates/anno/src/backends/coref/maverick_models.json").read_text())
        model = pins["MODELS"]["ontonotes"]
        stage(args.files, args.hub, model["repo"], model["revision"], {
            "weights.ckpt": model["source_sha256"],
            "config.yaml": "c0852d84bbc57c20ea42e05d94778f8a066d57990431c48513dd1450794676b3",
        })
        stage(args.files, args.hub, pins["ENCODER"], pins["ENCODER_REVISION"], pins["ENCODER_FILES"])


if __name__ == "__main__":
    main()
