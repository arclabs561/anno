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

# Resolve Cargo's configured target once, including a caller's CARGO_TARGET_DIR,
# before building in the independent source trees.
target=$(cd "$repo" && cargo metadata --locked --no-deps --format-version=1 |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
export CARGO_TARGET_DIR="$target"
work=$(mktemp -d "${TMPDIR:-/tmp}/anno-lexicon-sources.XXXXXXXX")
stage=
trap 'rm -rf -- "$work" ${stage:+"$stage"}' EXIT
stage=$(mktemp -d "$output/.anno-lexicon-pair.XXXXXXXX")
git -C "$repo" archive "$prior" | tar -x -C "$work"
harness=crates/anno/examples/lexicon_panel.rs
# Distinct Cargo target names keep a cached historical executable from being
# overwritten by a current build. Both examples have identical source bytes.
cp -- "$repo/$harness" "$work/crates/anno/examples/lexicon_panel_prior.rs"

build_panel() {
    local source=$1 example=$2 destination=$3
    (cd "$source" && cargo build --locked -p anno --no-default-features \
        --example "$example" --message-format=json-render-diagnostics) |
        python3 -c '
import json, shutil, sys
example, destination = sys.argv[1:]
outputs = [row["executable"] for row in map(json.loads, sys.stdin)
           if row["reason"] == "compiler-artifact" and row["executable"]
           and row["target"]["kind"] == ["example"] and row["target"]["name"] == example]
if len(outputs) != 1:
    sys.exit(f"Expected one Cargo executable for {example}, found {len(outputs)}")
shutil.copy2(outputs[0], destination)
' "$example" "$destination"
}

build_panel "$work" lexicon_panel_prior "$stage/prior"
build_panel "$repo" lexicon_panel "$stage/fixed"
if ! cmp -s "$repo/$harness" "$work/crates/anno/examples/lexicon_panel_prior.rs"; then
    echo "The panel source changed during the build. Rebuild the pair." >&2
    exit 1
fi
mv -f -- "$stage/prior" "$output/prior"
mv -f -- "$stage/fixed" "$output/fixed"
printf '%s\n' "$output/prior" "$output/fixed"
