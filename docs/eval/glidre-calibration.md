# GLiDRE supplied-vertex calibration on Re-DocRED

**Preserving the official English predicate names improved ranking on unseen documents.** At the same per-document number of outputs as the baseline, this wording recovered 56 correct relations versus 39. The development-selected cutoff of 0.15 recovered more gold edges, with substantially more false positives. The result favors trying the original schema names before lowering a cutoff. It provides insufficient evidence for changing the general API threshold or rewriting user prompts.

All sixteen held-out documents scored, including 486 distinct annotated relations. Scores below are micro-averaged percentages. All arms received the same supplied vertices, all directed vertex pairs and all 96 predicate prompts.

| Predicate prompts | Threshold | Correct / emitted | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uppercase with underscores, original baseline | 0.30 | 39 / 137 | 28.47 | 8.02 | 12.52 |
| Uppercase with underscores | 0.15 | 114 / 742 | 15.36 | 23.46 | 18.57 |
| Official English names, original threshold | 0.30 | 85 / 234 | 36.32 | 17.49 | 23.61 |
| Official English names, development-selected threshold | 0.15 | 149 / 890 | 16.74 | 30.66 | 21.66 |

On the eight development documents, the frozen arm matched 77 of 406 annotated edges in 440 predictions (18.20% F1). The original baseline matched 16 in 43 predictions (7.13%). On the separate test sample, the frozen arm gained 9.14 F1 points over baseline. The paired document-bootstrap 95% interval was +2.10 to +14.72 points. Thirteen of sixteen documents improved in F1. Keeping 0.30 with the official wording performed better on this test sample than the frozen setting. That comparison is a component diagnostic, and a new round of cutoff selection would need another untouched cohort.

Cross-sentence relations still accounted for most misses. When no sentence contained mentions of both vertices, the frozen setting recovered 46 of 262 annotated edges. When the vertices shared at least one sentence, it recovered 103 of 224. Of the 337 missed edges, 89 had the right predicate ranked first among all 96 for that pair, 128 ranked second through fifth, and 120 ranked sixth or lower. For 270 misses the model emitted neither another predicate on the correct pair nor the correct predicate on the reversed pair. Another 60 had a different predicate on the correct pair, and seven had the correct predicate in the reverse direction. These results are conditional on supplied vertices. They do not measure whether a raw-text model would find or cluster the mentions.

## Study design

The study enrolled eight documents from the authors' development split and sixteen from their distinct test split. It sorted each split by a salted SHA-256 of the document title, without filtering by word count or entity inventory, and retained the first records. The six development titles used for the previous GLiDRE smoke evaluation were excluded. The holdout enrollment preceded tuning. The experiment used the multilingual v2 checkpoint, its fixed predicate decoder and the complete 96-predicate schema. It kept the candidate directed vertex pairs and predicates, CPU device, model configuration and supplied vertices identical across arms. Gold relations and sentence evidence never entered inference.

The first wording arm used the names from the official DocRED schema with uppercasing and spaces converted to underscores. The second passed the same official strings unchanged. Both scored every predicate on every ordered cluster pair. The threshold grid was 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40 and 0.50. Development micro F1 selected the frozen setting. Ties favored precision, the baseline wording, then the larger threshold. The baseline used the uppercase prompts and 0.30. The experiment wrote the decision before evaluating either setting on holdout.

Each document went through the production adapter with relation labels removed. A forward hook captured sigmoid scores, and the experiment checked the complete set of directed edges and exact scores above 0.30 against the adapter's normal decoded results on each scored arm and document. Thresholds use strict greater-than. Each gold edge is a distinct `(head, tail, predicate)` triple. Unannotated predictions count as false positives. Rejected documents retain their gold-edge denominator, with zero predictions. Per-document fixed-count analysis gives the frozen wording exactly the number of outputs produced by the original setting on that document; its top scores break exact ties by flat pair/predicate order. The paired percentile intervals resample all 16 documents with replacement 3,000 times and describe sampling uncertainty within this small, supplied-vertex panel.

## Reproduce

Use the [GLiDRE runtime setup](../models/glidre.md). The measured adapter's SHA-256 was `550b778ae1bbb579821f34f18e6be1669109717b1361f6f3bf2623fab69a29b7`. The pinned model is `cea-list-ia/glidre_multi_v2` at `1881f8126342d47ac4b9b1c7049d4af99424d8f3`. Its `pytorch_model.bin` SHA-256 is `85ad27c58fb9617f56b7ba7b0c4ab380784097ccb2380a28c5372de0039f919f`. The authors' code revision is `1a830bb2154fc503c968081e4d583d320fa5c309`. The calibrated CPU runtime used torch 2.8.0, GLiNER 0.2.13, transformers 4.51.3, datasets 4.5.0 and Hugging Face Hub 0.36.2. Place the official revised development and test files at `$DATA/dev.json` and `$DATA/test.json`, respectively. Set `SCHEMA` to the decompressed official relation schema. The script checks all three input SHA-256 digests. `ANNO` points to the Anno source checkout, `GLIDRE` to the authors' code and `MODEL` to their weights.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
for stage in enroll dev freeze test score; do
  python scripts/qa/glidre_calibration.py "$stage" --data "$DATA" --schema "$SCHEMA" \
    --scratch "$SCRATCH" --out "$OUT" --anno "$ANNO" \
    --upstream "$GLIDRE" --model "$MODEL" || break
done
```

Each stage uses the same configured Python environment. Keep model scores in the local scratch directory. The script emits `receipt.json` combining enrollment, the complete development grid, the frozen setting and held-out results. [Recorded receipt](glidre-calibration.json) Training-corpus overlap remains unknown. Performance with automatically detected vertices requires a separate evaluation.

[Re-DocRED source data](https://github.com/tonytan48/Re-DocRED/tree/ccfb54f5ddf5836027c87badda10f6dfc56efaac/data) · [Official predicate names](https://huggingface.co/datasets/thunlp/docred/blob/7985b4e0371e6c61a756feb41b7b27becf71c666/data/rel_info.json.gz)
