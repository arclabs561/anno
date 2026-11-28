#!/usr/bin/env bash
# Build the same local JSONL panel against the historical and current Anno libraries.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: build_lexicon_panel_pair.sh OUTPUT_DIRECTORY" >&2
    exit 2
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
prior=567939a3b4e119e8db13187bb65a39d8019a6973
if ! git -C "$repo" cat-file -e "$prior^{commit}" 2>/dev/null; then
    echo "Missing historical Anno commit $prior. Fetch it with 'git fetch origin $prior' and retry." >&2
    exit 1
fi
mkdir -p -- "$1"
output=$(cd -- "$1" && pwd -P)
for name in fixed prior; do
    if [[ -d "$output/$name" ]]; then
        echo "Expected an executable path but found a directory at $output/$name" >&2
        exit 1
    fi
done

# Cargo can reuse the wrong library when archives with identical crate names and
# versions share a target. Keep each arm's warmed artifacts under its own path.
target=$(cd "$repo" && cargo metadata --locked --no-deps --format-version=1 |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
checkout=$(printf '%s' "$repo" | git hash-object --stdin)
work=$(mktemp -d "${TMPDIR:-/tmp}/anno-lexicon-sources.XXXXXXXX")
stage=
trap 'rm -rf -- "$work" ${stage:+"$stage"}' EXIT
stage=$(mktemp -d "$output/.anno-lexicon-pair.XXXXXXXX")
git -C "$repo" archive "$prior" | tar -x -C "$work"
harness=crates/anno/examples/lexicon_panel.rs
cp -- "$repo/$harness" "$work/$harness"

build_panel() {
    local source=$1 cache=$2 destination=$3
    (cd "$source" && cargo build --locked -p anno --no-default-features \
        --example lexicon_panel --target-dir "$target/lexicon-panel/$cache" \
        --message-format=json-render-diagnostics) |
        python3 -c '
import json, shutil, sys
outputs = [row["executable"] for row in map(json.loads, sys.stdin)
           if row["reason"] == "compiler-artifact" and row["executable"]
           and row["target"]["kind"] == ["example"] and row["target"]["name"] == "lexicon_panel"]
if len(outputs) != 1:
    sys.exit(f"Expected one Cargo executable for lexicon_panel, found {len(outputs)}")
shutil.copy2(outputs[0], sys.argv[1])
' "$destination"
}

build_panel "$work" "prior-$prior" "$stage/prior"
build_panel "$repo" "fixed-$checkout" "$stage/fixed"
if ! cmp -s "$repo/$harness" "$work/$harness"; then
    echo "The panel source changed during the build. Rebuild the pair." >&2
    exit 1
fi
checker="$repo/scripts/verification/check_lexicon_panel.py"
python3 "$checker" "$stage/prior" --historical >&2
python3 "$checker" "$stage/fixed" >&2
python3 - "$stage" <<'PY'
import fcntl
import os
from pathlib import Path
import sys

stage = Path(sys.argv[1])
# Serialize publication by concurrent builds writing to the same directory.
directory = os.open(stage.parent, os.O_RDONLY)
try:
    fcntl.flock(directory, fcntl.LOCK_EX)
    for arm in ("prior", "fixed"):
        (stage / arm).replace(stage.parent / arm)
finally:
    os.close(directory)
PY
printf '%s\n' "$output/prior" "$output/fixed"
