# Paired NER default comparisons

## Results

The table reports exact typed-span micro F1 on identical inputs for all four prompted backends.

| Custom-schema backend | Music | Politics | MultiNERD English | MultiNERD Russian | All 340 mentions | 231 mentions outside PER/ORG/LOC |
|---|---:|---:|---:|---:|---:|---:|
| Otter Cross | 68.35% | 74.49% | 75.00% | 42.86% | 69.97% | 64.58% |
| GLiNEREL-72m | 51.45% | 71.20% | 60.98% | 16.22% | 58.69% | 50.66% |
| Otter Bi | 68.22% | 61.47% | 54.29% | 52.00% | 62.73% | 63.70% |
| GLiNER Small v2.1 | 66.42% | 64.68% | 63.83% | 28.07% | 62.25% | 56.26% |

Otter Cross had the highest aggregate exact typed-span F1. Its paired advantage over GLiNEREL was 11.28 percentage points (95% bootstrap interval 5.82 to 17.40). Otter Bi scored highest on the 20 Russian sentences. The interval for Cross minus Bi across the full panel includes zero (−0.35 to 15.80 points). On the 231 mentions outside person, organization and location, Bi recovered 136 mentions with 60 extras, while Cross recovered 124 with 29 extras. GLiNEREL used the least memory and had the lowest warm median latency of the four. The results support Otter Cross as the first prepared backend for callers who prioritize aggregate F1 on these domains.

Before the native GLiNER time-label correction, a request for `time` produced nine `DATE` spans outside the supplied schema. The corrected arm returned only requested types. Both builds scored 216 exact matches, 138 false positives and 124 misses on the same documents. Unrequested predictions count as false positives. To repeat the earlier measurement, revert commit `1bd2924206fa` in a separate checkout, build the same worker and run the replay with `--arms gliner`.

On ordinary English news, BERT produced 174 exact matches, 32 false positives and 15 misses, for **88.10% F1**. The fully prepared Stacked backend produced 171 exact matches, 65 false positives and 18 misses, for **80.47% F1**. Its BERT, regex and heuristic layers processed all 128 sentences. NuNER ran on 90 and the stock scheduler skipped it on 38. BERT’s paired advantage was 7.63 points (95% interval 4.07 to 12.20). This supports choosing BERT explicitly for comparable English news. The panel covers three labels in one domain.

| Backend | Cold first result | Warm median | Warm p95 | Peak worker-tree RSS |
|---|---:|---:|---:|---:|
| Otter Cross | 18.87 s | 480.4 ms | 933.0 ms | 1,246 MiB |
| GLiNEREL-72m | 4.67 s | 138.0 ms | 363.3 ms | 695 MiB |
| Otter Bi | 21.75 s | 368.9 ms | 843.0 ms | 1,615 MiB |
| GLiNER Small v2.1 | 2.23 s | 266.4 ms | 365.1 ms | 993 MiB |
| Stacked | 9.07 s | 1116.6 ms | 1801.0 ms | 3,612 MiB |
| BERT ONNX | 1.98 s | 173.2 ms | 816.7 ms | 570 MiB |

The four prompted backends processed the same 80 inputs. Stacked and BERT processed the same 128 news inputs. Compare latency within each group. [Counts, timing and paired intervals](ner-defaults-panel.json)

## Split-encoder GLiNER Bi on CrossNER

The Edge v2 checkpoint scored **51.71% strict typed-span micro F1 with FP32 and 48.26% with dynamic INT8** across the same 40 English music and politics sentences. Both runs used the same native CLI binary, width-12 span grid, complete domain-specific prompt lists and 0.5 threshold. The two graph files occupied 228.48 MiB in FP32 and 57.94 MiB in INT8. The scorer reopens every predicted Unicode character range before matching. Checkpoint exposure to these sentences is unknown. [Edge source revision](https://huggingface.co/knowledgator/gliner-bi-edge-v2.0/tree/3a401e4902d93df04971c795fb1f42f37801aced) · [FP32 receipt](gliner-bi-edge-crossner.json) · [INT8 receipt](gliner-bi-edge-int8-crossner.json)

| Panel and precision | Gold | Predictions | Exact matches | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Music, FP32 | 141 | 159 | 84 | 52.83% | 59.57% | 56.00% |
| Music, INT8 | 141 | 170 | 72 | 42.35% | 51.06% | 46.30% |
| Politics, FP32 | 137 | 178 | 75 | 42.13% | 54.74% | 47.62% |
| Politics, INT8 | 137 | 157 | 74 | 47.13% | 54.01% | 50.34% |
| Combined, FP32 | 278 | 337 | 159 | 47.18% | 57.19% | 51.71% |
| Combined, INT8 | 278 | 327 | 146 | 44.65% | 52.52% | 48.26% |

Quantization lost 12 exact matches and added 23 extra predictions on music. On politics it lost one exact match and removed 20 extra predictions, raising F1 on that panel.

Run the scorer on an exported Edge or Large checkpoint. Pass `--precision int8` when the export inventory selects both quantized graphs. The first run can fetch the two checksum-pinned test files. Omit `--fetch` for an offline replay. The ordered gold hashes in the receipts must agree for a paired comparison. [Export instructions](../BACKENDS.md#selecting-ner-checkpoints) · [Scorer](../../scripts/qa/gliner_bi_labeled.py)

```sh
python scripts/qa/gliner_bi_labeled.py --binary /path/to/anno --export /path/to/export \
  --data-dir /tmp/crossner-bi --fetch --output /tmp/gliner-bi-crossner.json
```

## Evaluation design

The custom-schema panel has 80 test sentences. Each model saw the full fixed label inventory for each source, with 13 prompts for CrossNER music, nine for CrossNER politics and 15 for MultiNERD. The four groups contain 20 sentences each. The CrossNER inventories came from the training split. The English and Russian MultiNERD records use all 15 published BIO label pairs. Their texts are disjoint from the earlier Anno language-and-length panels. The ordinary news panel has 128 sentences from the CoNLL-2003 copy in CrossNER, evaluated on the 189 person, organization and location mentions. Other predicted labels are outside that panel's scope. [CrossNER](https://github.com/zliucr/CrossNER/tree/2e7ba2a7798c961e3f29fbc51252c5a8d40224bf/ner_data) · [MultiNERD tag inventory](https://huggingface.co/datasets/Babelscape/multinerd/blob/2814b78e7af4b5a1f1886fe7ad49632de4d9dd25/README.md) · [Earlier panel](ner-language-length.md)

Within each source, the replay joins the original tokens with single spaces, removes duplicate surface texts and ranks the remaining sentences by SHA-256 of a fixed prefix and the sentence. Selection uses no entity or model output. A match requires the correct type and both Unicode character offsets. Printed scores are micro-averaged over mentions. The paired bootstrap resamples the same sentences for both models within each source, with 2,000 draws. The intervals describe sampling variation on these panels. English music and politics supply 278 of the 340 custom-panel mentions, and MultiNERD supplies automatically generated annotations. BERT's model card lists CoNLL-2003 as its fine-tuning dataset, so its news score measures in-domain performance. Checkpoint exposure to individual sample texts was not audited. [BERT checkpoint](https://huggingface.co/protectai/bert-base-NER-onnx/tree/84d28ab2bc28401b4353b26033eb043c8c8a0739)

## Replay

Prepare the two local Otter variants and GLiNEREL and export the paths and Python interpreters documented in their guides. The native arms use the three pinned ONNX releases below. Use an external directory for model files and licensed datasets. The replay checks dataset and checkpoint digests and exposes the native models through an isolated offline Hub cache. [Otter preparation](../models/otter.md) · [GLiNEREL preparation](../models/glinerel-72m.md) · [Replay driver](../../scripts/qa/ner_defaults_panel.py) · [Native worker](../../crates/anno/examples/ner_defaults_panel.rs)

```bash
python3 -m pip install psutil huggingface_hub
work="$PWD/../ner-defaults-work"
mkdir -p "$work"
hf download onnx-community/gliner_small-v2.1 --revision 8142fb00740ccea973e64b1272949ff48653df5e \
  --include onnx/model.onnx tokenizer.json gliner_config.json --local-dir "$work/gliner"
hf download protectai/bert-base-NER-onnx --revision 84d28ab2bc28401b4353b26033eb043c8c8a0739 \
  --include model.onnx tokenizer.json config.json --local-dir "$work/bert"
hf download deepanwa/NuNerZero_onnx --revision 40349bb15d985ced384bed5c35115fd70069f4b9 \
  --include model.onnx tokenizer.json gliner_config.json --local-dir "$work/nuner"
cargo build --locked -p anno --no-default-features --features onnx --example ner_defaults_panel
taskset -c 0 python3 scripts/qa/ner_defaults_panel.py --binary target/debug/examples/ner_defaults_panel \
  --data "$work/data" --fetch --gliner-dir "$work/gliner" --bert-dir "$work/bert" \
  --nuner-dir "$work/nuner" --output "$work/results.json"
```

Use a CPU core available to your process. The reported run uses a fresh worker process for each backend, one logical CPU for warm inference on a shared Linux host, the debug Rust build and locally prepared weights. Cold readiness includes model construction and worker startup checks. ONNX Runtime can assign NuNER threads to additional cores during initialization. The runner reapplies the caller’s CPU affinity to the loaded worker threads before the first request. Time to first result also includes one fixed warm-up sentence. Warm latency measures a single JSONL request and response for each enrolled sentence. Peak memory is the largest sum of worker and descendant RSS observed at 20 ms intervals. Shared pages can count in more than one process. The run used an AMD EPYC 9V45, Python 3.12.14, psutil 7.2.2, PyTorch 2.8.0 CPU, Transformers 4.48.3 for Otter and 4.55.4 for GLiNEREL. The page cache was shared with other jobs, and timing was measured once per arm. [Aggregate receipt](ner-defaults-panel.json)
