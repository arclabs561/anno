# GLiNER Bi v2 export and cache verification

The hosted CPU workflow accepts `small`, `base` and `large`. Each size has its own manifest for the publisher’s checkpoint and the matching label tokenizer. For the local preparation and extraction command, look up the catalog ID, for example `anno models checkpoints gliner-bi-small-v2`. [Small pins](sources-small.json) · [Base pins](sources-base.json) · [Large pins](sources.json) · [Hosted workflow](../../../.github/workflows/gliner-bi-large.yml)

## Verify the source cache

Run these commands from a checkout of the pushed branch you want GitHub to test. The three recorded runs used `feat/gliner-bi-precision-evaluation`.

```sh
ref=$(git branch --show-current)
for variant in small base large; do
  gh workflow run gliner-bi-large.yml --repo arclabs561/anno --ref "$ref" \
    -f variant="$variant" -f cache_only=true
done
gh run list --repo arclabs561/anno --workflow gliner-bi-large.yml --branch "$ref" \
  --event workflow_dispatch --json databaseId,displayTitle,status,conclusion
```

The cache-only job verifies the source files without compiling Anno or exporting ONNX graphs. On an initial exact-key hit, it checks every file against the manifest offline and records `origin: restored`. On a miss, it downloads and verifies the files, saves them under the variant’s manifest key, removes its local copy, and restores that exact key. The job fails if the readback misses or the restored files fail verification. A successful cold readback records `origin: downloaded then restored`. The job summary gives the origin. The `gliner-bi-<variant>-cache-receipt` artifact contains `gliner-bi-cache.json` with the key, manifest SHA-256 and both hit flags. [Preparation action](../../../.github/actions/prepare-gliner-bi/action.yml)

At revision `6441390a`, all three jobs recorded `initial_cache_hit=false` and `readback_cache_hit=true`. This demonstrates same-job restoration at each size. Cache availability can change between runs. The second full Small and Base runs both had to reacquire their sources and reproduced the same export hashes and labeled results. [Small cache receipt](https://github.com/arclabs561/anno/actions/runs/46220412559/artifacts/15293543593) · [Base cache receipt](https://github.com/arclabs561/anno/actions/runs/46220416592/artifacts/15293493939) · [Large cache receipt](https://github.com/arclabs561/anno/actions/runs/46220419670/artifacts/15293808401) · [Small repeat](https://github.com/arclabs561/anno/actions/runs/46218533930/attempts/2) · [Base repeat](https://github.com/arclabs561/anno/actions/runs/46218536940/attempts/2)

## Verify extraction and labeled results

Use `-f cache_only=false` in the same dispatch command for a full run. It checks the source cache, exports FP32 and INT8 graph pairs, and uses each pair in isolation. Two CLI label lists test whether the returned types and source spans follow the request. The INT8 check requires integer matrix multiplication with 8-bit weights in both graphs. The workflow then scores each precision on 20 music and 20 politics documents with identical gold mentions. Pushes matching the workflow’s branch and path filters run the full Large export by default.

Download the three artifact types from a completed manual run. This example uses the full Large replay at `6441390a`.

```sh
gh run download 46220452139 --repo arclabs561/anno --dir .generated/bi-large-receipts \
  --name gliner-bi-large-cache-receipt --name gliner-bi-large-cpu-receipt --name gliner-bi-large-labeled
```

The CPU receipts identify the CLI, exported files, source revisions, requested labels and observed predictions for each precision. The labeled receipts add exact-span counts, precision, recall and F1 for each domain and their pooled mentions. [Full Large run](https://github.com/arclabs561/anno/actions/runs/46220452139) · [Scores and reproducible panel definition, including local Edge results](../../../docs/eval/ner-defaults-panel.md#split-encoder-gliner-bi-on-crossner)
