# Run a bounded QA campaign

Run commands from the repository root.

## Procedure for a campaign

1. Define the changed boundary and evaluation budget: tasks, datasets, backends,
   examples, seeds, and runtime limit. Read `justfile`, the relevant tests, and
   `docs/EVALUATION_SAMPLING.md`. Keep receipts in a fresh directory:

   ```bash
   umask 077
   mkdir -p .generated/anno-qa
   REC=$(mktemp -d "$PWD/.generated/anno-qa/run.XXXXXXXX")
   git rev-parse HEAD > "$REC/commit.txt"
   git diff > "$REC/working-tree.patch"
   cp Cargo.lock "$REC/Cargo.lock"
   ```

   Keep receipt paths absolute: Cargo tests run from their package directory.

2. Run `just check-cached`. Retain the command, exit status, and complete output.
   Use the machine's configured sccache wrapper; do not replace its remote-cache
   configuration. Add focused feature checks for the changed boundary; consult
   `just check-feature-matrix` and CI rather than using `--all-features` across
   incompatible hardware features.

3. Inventory the current catalog and eligible pairs before choosing a panel:

   ```bash
   cargo run -p anno-cli --features "eval onnx discourse" -- dataset list
   cargo run -p anno-cli --features "eval onnx discourse" -- models list
   ANNO_MATRIX_REQUIRE_CACHED=1 ANNO_ML_IN_MATRIX=1 \
   ANNO_MATRIX_COVERAGE_REPORT="$REC/coverage.json" \
   cargo test -p anno-eval --lib --features "eval onnx discourse" \
     muxer_matrix::test_matrix_coverage_report -- --nocapture
   ```

   Inspect the report and test count. Registered, declared loadable, compiled,
   compatible, cached, and actually executed are different states. Capability
   matching filters candidates; it does not prove runtime readiness or quality.
   Choose small compatible panels by task/domain instead of a blind Cartesian
   product. Model aliases are not independent architectures.

   Resolve the dataset cache before interpreting a missing cell: the loader uses
   `$ANNO_CACHE_DIR/datasets` when configured, otherwise the platform cache under
   `anno/datasets`. It does not merge alternate anno roots or Hugging Face dataset
   caches. Inventory configured S3 artifacts separately when relevant; a raw
   dataset file, a snapshot, and a current loader cache are different artifacts.
   Reuse and validate existing data before downloading replacements. Perform any
   S3 restore or raw-data conversion as an explicit preparation step, then run
   acceptance panels with downloads disabled. Never infer registry coverage from
   object counts alone.

4. Establish fixed acceptance checks before adaptive exploration. Run
   `bash scripts/eval-sanity.sh` for the bounded WikiGold loader/backend smoke
   check (requires `jq`, permits capped downloads). This is separate from the
   cached-only policy comparison below. Its JSON gate requires both
   expected nonempty results. For affected tasks, run additional fixed panels
   with `anno benchmark --help`, retaining JSON results and source/model hashes.
   Keep datasets and seeds identical when comparing revisions.

   For the tracked fixed, cached-only panel, build the CLI with the features it
   needs, then let the panel helper invoke that already-built binary. The helper
   is intentionally a result-contract validator: it does not select models,
   download datasets, or recalculate scores. Its JSON and Markdown summaries
   live in the receipt directory.

   Build the required feature set through the active development/CI lane, then
   select that already-built executable explicitly. Use a fresh receipt
   directory for every execution: the helper refuses to overwrite stale
   per-seed artifacts so a failed or minimal binary cannot pass using old JSON.

   ```bash
   just qa-panel "$PWD/target/debug/anno" smoke "$REC/fixed-panel"
   ```

   Run `--suite ner-baseline`, `classical-ner`, or `coref-diagnostic` only
   after their caches and optional backends have been prepared. A selected suite
   requires every listed cell and seed; the manifest records the few expected
   incompatibilities. Missing output, duplicate cells, an unexpected skip or
   error, empty success, nonfinite metric, legacy provenance, and non-cached
   receipt all fail the contract. To re-check retained output without executing
   a backend, use `--validate-only` with the same manifest and receipt path.

5. Use muxer to allocate the remaining budget according to the question:

   | Question | Evidence to seek |
   |---|---|
   | Did a known behavior regress? | Fixed cells and a comparable baseline |
   | Where are failures or poor results concentrated? | Triage history, reproduced failures, low-quality slices |
   | Where is quality poorly known? | Under-observed eligible cells, repeated estimates across seeds |
   | Does adaptive selection help? | Random control at the same panel and budget |

   Read `anno muxer --help` and `anno muxer run --help` for available policies.
   `--mode coverage` / `--strategy estimate` prioritizes lower observation counts
   across the selected panel. It helps gather evidence for quality estimation;
   it does not calculate uncertainty or account for variance or stale results.
   `--pin-backend` filters candidates while retaining selection;
   `--fixed-backend` bypasses selection. For a bounded paired triage experiment,
   set `DATASETS` and `PANEL` to comma-separated IDs from the coverage report:

   ```bash
   # Both runs use prepared local datasets, including on hosts configured for S3.
   export ANNO_S3_CACHE=0 ANNO_MATRIX_TRY_DOWNLOAD_ON_EMPTY=0
   for POLICY in random worst-first; do
     mkdir -p "$REC/$POLICY"
     ANNO_EVAL_HISTORY="$REC/$POLICY/eval-results.jsonl" \
     cargo run -p anno-cli --features "eval onnx discourse" -- muxer \
       --strategy "$POLICY" --include-ml \
       --history-file "$REC/$POLICY/history.json" run \
       --runs 3 --seed-base 4100 --task ner --max-examples 3 \
       --datasets-per-run 2 --backends-per-run 1 --per-dataset --require-cached \
       --fixed-datasets "$DATASETS" --pin-backend "$PANEL" \
       --decisions-file "$REC/$POLICY/decisions.jsonl" \
       --agg-out "$REC/$POLICY/aggregate.json"
   done
   ```

   Three runs check plumbing, not policy superiority. Preserve history within
   a comparable cohort; isolate histories between policies. Inspect actual
   outcomes with `anno muxer decisions`, `stats`, and `regress`. Repeat bounded
   panels for other supported tasks and domains as budget allows.

6. Report executed versus eligible cells, failures, skips, missing prerequisites,
   dataset/model provenance, seeds, and measured quality. Link receipts. Stop
   when required fixed checks pass and exploratory findings are reproduced,
   fixed, or assigned an explicit follow-up with an owner and reason.

### Real documents

Run `just qa-random-selftest` for the offline URL checks. To exercise standards
text, mixed-direction HTML and Japanese literature, run
`just qa-random 3 pattern,heuristic 42 documents`. Set `ANNO` to an existing
CLI built with URL support to skip the build. Scheduled and manual CI runs sample two documents, one feed
article and eight catalog topics. The hosted summaries contain counts and
catalog identifiers. For a paired comparison, capture both outputs on the same
permitted input and verify the hashes locally. Review source rights before
promoting an excerpt or its expected label. A valid extraction
with zero matches passes the live contract. Use labeled fixtures or evaluation
panels to check what the extractor missed.

## Constraints

- A successful process or an outcome row is not proof that every selected cell
  passed. Exploratory matrix tests can record failures without failing the test.
- Low F1 is not automatically a code bug. Separate hard errors, weak model fit,
  annotation incompatibility, scorer defects, and baseline regressions.
- Adaptive samples are selected observations, not unbiased population estimates.
  Do not claim policy uplift, calibrated uncertainty, or off-policy evaluation
  without an appropriate experiment and valid selection probabilities.
- Example counts are not monetary cost; retain elapsed time separately. Debug
  runs are not deployment throughput benchmarks.
- GPU compilation does not prove provider execution. Require actual placement
  and numerical evidence on the target hardware before claiming support.
- Coreference receipts must disclose adapter and scorer limitations; an
  approximate CEAF assignment does not produce official leaderboard scores.

After scoring, link the shareable aggregate to its study in the [experiment records](../../../../docs/eval/README.md). Preserve the private run directory according to the source terms if reviewers need per-document evidence.

## Multilingual NER comparison

- For token-row corpora, group rows by their original document and sentence IDs before splitting. Audit existing splits by counting how many distinct test sentences share an original ID or normalized full text with training. Record the normalization and both overlap counts separately. Keep repeated sentences together when making a new split.
- Name the language variety, source community or publication, and who supplied or validated the annotations when documented. For parallel scripts, record who wrote each edition or how it was transliterated. Verify whole-sentence correspondence and reopen the annotated mention in each source string before claiming a script effect.
- When labeled training text is available, fine-tune a neural token classifier on the training partition and run the export through Anno. Keep the pretrained checkpoint as a comparison. A fitted CRF or a training-only name dictionary can provide an inexpensive baseline. Give trained systems the same splits, choose settings on development data, and score the same raw test strings and shared entity types. Record each checkpoint, tokenizer and decoding policy.
- Report exact typed hits, false positives and misses separately for each source. For gold names, separate spellings and types seen together in training from unseen ones. For each missed mention, check whether any prediction has the right interval with another type, overlaps with different boundaries, or misses it entirely. When a system proposes candidates before choosing among them, measure how many gold mentions reached that stage.
