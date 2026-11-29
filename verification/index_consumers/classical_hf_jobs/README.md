# Train and compare classical English NER baselines

This CPU experiment asks whether fitting Anno's classical models on a small English Wikipedia sample improves exact person, organization and location spans. It compares one fitted CRF and one fitted HMM with their shipped English counterparts, then replays all four on WNUT-17 social media. All four models run through the same Rust entity extraction API. Python handles training, preparation and scoring.

## Fit the models

From an Anno checkout containing this experiment, run the following in Bash with Python 3.12. The separate trainer checkout pins both feature extraction and export. The first run downloads the three publisher Parquet files. The pilot verifies their SHA-256 digests on each run.

```bash
repo=$(git rev-parse --show-toplevel)
experiment="$repo/verification/index_consumers/classical_hf_jobs"
run=$(mktemp -d)
git -C "$repo" worktree add --detach "$run/trainer" c9add3214b9df92ab717014d7a23190fca948102
python3.12 -m venv "$run/venv"
py="$run/venv/bin/python"
"$py" -m pip install 'datasets==3.6.0' 'pyarrow==19.0.1' 'python-crfsuite==0.9.12' 'numpy==2.5.5'
"$py" -m unittest discover -s "$experiment" -p 'test_*.py'
"$py" "$experiment/pilot.py" --data-dir "$run/data" --out "$run/fit" --scripts-dir "$run/trainer/scripts"
```

The supervised Few-NERD split supplies 3,000 training, 250 validation and 500 test sentences. The sampler removes all repeated normalized texts across and within splits, then takes the smallest hashes per split. It joins the publisher's tokens with spaces. The target contains only PER, ORG and LOC. A change in fine-grained label starts a new span even within one coarse type. The publisher encoding cannot distinguish adjacent mentions with an identical fine-grained label.

The CRF uses validation exact-span F1 to choose between two L1 settings. The HMM estimates initial and transition probabilities and per-state backoff features with fixed smoothing. Its native lexical emission rules are part of the runtime. The output directory contains both JSON checkpoints, both held-out panels and a training receipt with source, panel and checkpoint digests. The CRFsuite score in that receipt is measured before Rust entity postprocessing.

## Score native extraction

Use the pinned Rust engine below. It exposes the fitted HMM parameter loader required by this evaluator. Anno at the trainer revision loads its bundled HMM at compile time. The reference weights come from that trainer checkout. The probe reads explicit checkpoint files for both models and checks every returned surface against its Unicode scalar interval in the input text.

```bash
engine_rev=ade9454946fa0c33638d7f7d41367816ddede3f8
git -C "$repo" fetch https://github.com/arclabs561/anno.git "$engine_rev"
git -C "$repo" worktree add --detach "$run/engine" "$engine_rev"
cp "$experiment/native_probe.rs" "$run/engine/crates/anno/examples/classical_hf_probe.rs"
(
  cd "$run/engine"
  cargo build --locked --release --no-default-features -p anno \
    --example classical_hf_probe --target-dir "$run/target"
)
probe="$run/target/release/examples/classical_hf_probe"
ref="$run/trainer/crates/anno/src/backends"
"$py" "$experiment/native_eval.py" "$probe" "$run/fit/test.jsonl" "$run/fewnerd.json" \
  --crf-shipped "$ref/crf_weights.json" --crf-fitted "$run/fit/crf_weights.json" \
  --hmm-shipped "$ref/hmm_params.json" --hmm-fitted "$run/fit/hmm_params.json"
```

The score requires exact start, exclusive end and type. A partly correct span contributes a false positive and a false negative. The receipt records each model's precision, recall and F1 for each type and overall, excluded prediction types, and paired differences in micro-F1. Each difference uses the same 2,000 sentence bootstrap resamples for both models with seed 90493. The source exposes sentence IDs only, so these intervals do not account for dependence between sentences in the same article.

## Check transfer to WNUT-17

Use the fitted checkpoints selected on Few-NERD. The replay checks the entire Few-NERD source for normalized sentence overlaps and removes any matches from WNUT. It scores both the project's standard projection (person, location, corporation) and a sensitivity analysis that also maps group to ORG. Creative works and products are outside both targets.

```bash
curl --fail --location --output "$run/emerging.test.annotated" \
  'https://raw.githubusercontent.com/leondz/emerging_entities_17/e52a2d2a71ac1a051ca2d532eef28653c5c02603/emerging.test.annotated'
"$py" "$experiment/transfer.py" "$probe" "$run/emerging.test.annotated" \
  "$run/data" "$run/fit" "$ref" "$run/wnut.json"
```

The WNUT replay verifies the publisher test file against the repository manifest. It retains the aggregate results in `$run/wnut.json` and removes its temporary text panels. Both corpora and both projections are English. Each result applies to the specified model, corpus and label projection.
