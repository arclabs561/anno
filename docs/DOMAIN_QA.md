# Compare extraction on labeled domains

Use this panel to ask whether a change recovers exact entity mentions across subjects and genres. Each eligible input contributes one independently annotated mention. The discovery and reserved halves have the same per-domain budget and disjoint input texts. Keep the reserved fixtures sealed until the candidate and the decision rule are frozen.

| Groups | Source and annotation |
|---|---|
| AI, literature, music, politics, science | Five CrossNER topics share an encyclopedia genre. Only general person, organization and location labels are eligible. [CrossNER test files](https://github.com/zliucr/CrossNER/tree/2e7ba2a7798c961e3f29fbc51252c5a8d40224bf/ner_data) |
| Reuters news | Person, organization and location labels in the CoNLL-2003 test data distributed with CrossNER. [Snapshot](https://github.com/zliucr/CrossNER/tree/2e7ba2a7798c961e3f29fbc51252c5a8d40224bf/ner_data/conll2003) |
| Social posts | WNUT-17 person, corporation and location annotations. [WNUT test file](https://github.com/leondz/emerging_entities_17/blob/e52a2d2a71ac1a051ca2d532eef28653c5c02603/emerging.test.annotated) |
| Flight and assistant queries | ATIS city, state and country name slots, including directional variants. SNIPS city, state and country slots. Both are rendered as LOC. [JointBERT test files](https://github.com/monologg/JointBERT/tree/00324f60dda4a491b2913bc3065ae93966caea3f/data) |
| Contracts | Source-aligned CUAD Parties answers with company suffixes. Each contract contributes at most one window with up to 250 characters of surrounding context per side. [CUAD release](https://github.com/TheAtticusProject/cuad/tree/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2) |

The [source catalog](../scripts/qa/domain-sources.json) lists exact upstream files, revisions and hashes. The thirteen groups above use developer-provisioned inputs. Use them only when your authorization covers the intended evaluation. A pinned public mirror identifies bytes without establishing permission for automatic acquisition, hosted processing, redistribution, or model prompts.

The Atticus Project licenses CUAD under CC BY 4.0 and disclaims warranties on the underlying third-party agreements. Its source is SEC EDGAR. The CUAD manifest credits the dataset and describes how the labels were adapted. Keep contract windows and predictions that reproduce them in local replay. Sharing complete passages requires a separate basis for the underlying contract and a check for incidental names, signatures, addresses or contact details. [CUAD v1](https://doi.org/10.5281/zenodo.4595826) · [Publisher’s terms](https://huggingface.co/datasets/theatticusproject/cuad-qa#licensing-information)

## Test recognition of unfamiliar names

WNUT-17 has 1,975 training mention occurrences and 1,592 distinct case-sensitive names in `wnut17train.conll`. A name counts as **unseen** when its complete token-joined surface, after case folding, is absent from the training annotations under every type. This covers 805 of 836 development mentions in `emerging.dev.conll` and 1,055 of 1,079 test mentions in the registry's `emerging.test.annotated`. Training exposure here refers to the shared-task annotations. Individual systems may have used other resources. [Dataset and release terms](https://github.com/leondz/emerging_entities_17/tree/e52a2d2a71ac1a051ca2d532eef28653c5c02603) · [Shared-task paper](https://aclanthology.org/W17-4418/)

![For each WNUT submission, the table reports unseen recall and precision and familiar hits out of 24. The bars show the best match available from any of the six systems. At least one system matched 556 of 1,055 unseen mentions exactly.](figures/wnut-novelty.png)

SpinningBytes recovered 370 of the 1,055 unfamiliar mentions from 793 unfamiliar predictions (35.1% recall, 46.7% precision). UH-RiTUAL recovered 338 from 593 (32.0% recall, 57.0% precision). The scorer matches exact token boundaries and all six entity types. Recall groups the gold surface by its exposure, and precision groups each predicted surface the same way. All 1,287 test sentences count, including 598 without a gold mention. The familiar group has only 24 gold mentions, so a single hit changes its recall by 4.2 percentage points. [Submission results and denominators](eval/wnut-submission-results.csv)

At least one of the six systems exactly recovered 556 unfamiliar mentions. Among the remaining 499, a prediction had both correct boundaries but a different type for 169 mentions, only a different overlapping span for 98, and no overlap for 232. For products, 43 of 125 had the correct boundaries with a wrong type, while 35 had no overlap. A reviewer can use the first group to inspect label assignment and the second to inspect mention detection. The stacked bars give each gold occurrence the best match available from any system. [Counts by entity type](eval/wnut-submission-results.csv)

The replay reads all seven archived test submissions. Six reproduce every reference token in the same sentence order. MIC-CIS rewrites 1,283 of 23,394 token positions across 827 sentences. On its 460 verbatim sentences MIC-CIS recovers 118 of 353 unfamiliar mentions. Aligning the complete submission by token position gives 347 of 1,055. All seven full-test entity F1 scores reproduce the published values to two decimal places. The figure uses the six complete verbatim inputs. A predicted `I` tag after an outside or different-type tag opens a new span under the CoNLL chunking convention. The replay records the number of such transitions. Development contributes the gold exposure count only. [Pinned submissions](https://github.com/leondz/emerging_entities_17/tree/e52a2d2a71ac1a051ca2d532eef28653c5c02603/submissions) · [Published F1 scores, Table 2](https://aclanthology.org/W17-4418.pdf#page=5) · [Reproduce the figure](../scripts/README.md#reproduce-the-dataset-figures)

### Compare native Anno on unfamiliar names

The published Anno 0.15.0 heuristic and the 0.16.0 source revision `f942797` returned **identical typed spans on all 1,287 WNUT-17 test sentences** at threshold 0.5. Both recovered **146 of 1,055 unfamiliar mentions (13.8%)** and zero of the 24 familiar mentions. Both emitted 902 predictions, of which 756 were unmatched, or **58.7 false positives per 100 sentences**. The 598 sentences without gold mentions accounted for 260 of those false positives. [Paired counts, source hashes and binary identities](eval/wnut-native-comparison.json) · [Published CLI](https://crates.io/crates/anno-cli/0.15.0)

![Anno 0.15.0 and 0.16.0 heuristics emitted identical typed spans on all 1,287 test sentences. Within this regression baseline, separate bars show exact hits, type errors, boundary overlaps and misses by unfamiliar gold type and initial casing.](figures/wnut-native-comparison.png)

Of the 909 unfamiliar misses, **665 had no overlapping prediction**, **124 had different boundaries** and **120 had exact boundaries with the wrong mapped type**. Among the 216 names whose first cased letter was lowercase, 215 had no overlap. Uppercase-initial names account for another 450 with no overlap. For a typing investigation, 41 creative works and 21 products already have exact boundaries. The native scorer follows Anno’s social-media type mapping, giving both corporation and group the label ORG. Person, location, product and creative work retain distinct labels. All six source categories count. The historical figure above scores the original six-way task. [Type mapping](https://github.com/arclabs561/anno/blob/f9427977f2f27b32f26c4c77a6795a8a4dce596c/crates/anno/src/core/entity.rs#L576)

The replay joins each sentence’s original tokens with one space and retains all seven repeated sentence occurrences. It verifies each executable’s input hash and every predicted half-open Unicode character span against that reconstruction. Both executables report `heuristic` on all 902 emitted entities. The candidate also reports the instantiated heuristic for every call. In 0.15.0 the command records the requested model, whose factory directly constructs `HeuristicNER`. This comparison covers those two builds, that threshold and this English social-media test release. A different backend or a change to preprocessing needs its own replay. [Release backend factory](https://github.com/arclabs561/anno/blob/8395db97f26d47bbe2cb9fe33473ddeaac699605/crates/anno-cli/src/cli/parser.rs) · [Scorer](../scripts/qa/wnut_native_replay.py)

To reproduce the native run, check out revisions `8395db97f26d47bbe2cb9fe33473ddeaac699605` and `f9427977f2f27b32f26c4c77a6795a8a4dce596c` separately. In each checkout run `cargo build --locked -p anno-cli --bin anno --no-default-features --features extractor-html2text`. The measured builds used rustc 1.100.0. From the checkout containing the replay script, supply the paths to the two resulting `target/debug/anno` executables. It fetches the pinned train and test files or accepts a publisher checkout through `--data-dir`.

```sh
uv run --script scripts/qa/wnut_native_replay.py \
  --baseline /path/to/release/target/debug/anno --candidate /path/to/candidate/target/debug/anno \
  --output .generated/wnut-native-comparison.json
python3 scripts/plot_wnut_native.py .generated/wnut-native-comparison.json .generated/dataset-figures
```

Omitting `--model` selected `stacked` in both builds. On the same 1,287 sentences, the releases again produced identical typed spans and recovered **146 of 1,055 unfamiliar mentions**. The stack selected by those two releases produced **1,288 unmatched predictions (100.1 per 100 sentences)**. Of these, 535 had types outside WNUT’s label set, including 507 URLs. Counting only predictions with a mapped WNUT type leaves 753 unmatched (58.5 per 100), compared with 756 for the heuristic alone. Each build attributed 899 predictions to `heuristic` and 535 to `pattern`. The candidate reported `stacked(regex+heuristic)` on every call. These builds had ONNX disabled. Add `--backend stacked` to the replay command and use `wnut-stacked-comparison.json` as the output filename. [Paired default-stack results](eval/wnut-stacked-comparison.json) · [Release stack construction](https://github.com/arclabs561/anno/blob/8395db97f26d47bbe2cb9fe33473ddeaac699605/crates/anno/src/backends/stacked/mod.rs#L525)

## Run the hosted panel locally

The weekly/manual job uses the Snips publisher’s two validation files for weather and restaurant queries (100 queries each). These have distinct catalog IDs from the lowercased third-party SNIPS BIO split. Preserve the original case, punctuation and spaces; map the publisher’s city, state and country slots to exact LOC assertions. Both intents come from the same English query benchmark. The receipt records the source pins, authors, license, adaptation and split sizes. [Dataset and citation request](https://github.com/sonos/nlu-benchmark/blob/b86ac7f1577868c42158d0dec77db50956046696/2017-06-custom-intent-engines/README.md) · [CC0 1.0](https://github.com/sonos/nlu-benchmark/blob/b86ac7f1577868c42158d0dec77db50956046696/LICENSE)

Coucke A. et al., *Snips Voice Platform: an embedded Spoken Language Understanding system for private-by-design voice interfaces*, 2018. [Paper](https://arxiv.org/abs/1805.10190)

```sh
data=.generated/anno-qa/domain-sources
panel=.generated/anno-qa/snips-validation
python3 scripts/qa/prepare_domain_fixtures.py fetch "$data" --group hosted
python3 scripts/qa/prepare_domain_fixtures.py prepare "$data" "$panel" --group hosted --per-split 8
```

Each source was reviewed for fetching and scoring on a hosted runner and publishing aggregate results. Raw utterances, detailed predictions and both generated splits stay on that runner. The published artifact contains `domain-discovery.json` and `domain-manifest.json`. Web coverage is reported separately in `documents-summary.json`, `feeds-summary.json` and `publishers-summary.json`. Those files give the seed, selected catalog sources and counts; detailed reports, discovered URLs and free-form diagnostics stay local. An unmet discovery assertion is recorded as a measurement. Input and execution errors fail the job.

## Prepare another authorized local panel

Place the exact files you are entitled to use under the names from the catalog. The acquisition command handles only the two reviewed publisher sources above. For CUAD, use the archive's `test.json` as `cuad.json`. Preparation verifies the uncompressed file hashes offline.

```sh
panel=.generated/anno-qa/domain-panel
just qa-prepare-domains "$data" "$panel"
```

The default selects up to 32 discovery and 32 reserved inputs per domain. Set the two trailing recipe arguments to change the per-split budget and seed. Preparation requires a new output directory. To use only selected local sources, run `python3 scripts/qa/prepare_domain_fixtures.py prepare "$data" "$panel" --domain atis --domain snips`.

`manifest.json` records the source families, SHA-256 pins, seed, eligible records, unique eligible texts after exclusions, actual split sizes and any shortfall per domain. Cases are ranked deterministically within each group. When a group falls short of budget, the available inputs are divided evenly, with the odd extra input assigned to discovery. Exact duplicate inputs are allocated once across the panel. Changing the source selection can therefore change membership. The English token/tag sources reconstruct text with one space between tokens and preserve case. The resulting offsets refer to that exact UTF-8 source interpreted as Unicode characters. Different sentences can come from the same article.

## Add Dutch, Spanish and Chinese

The optional `multilingual` group selects Dutch and Spanish CoNLL-2002 news and Chinese WeiboNER social posts. Use a separate output directory. Use `prepare --group all` to include all thirteen local domains. The historical `just qa-prepare-domains` recipe selects the ten English groups. Both direct Python commands default to the hosted group.

```sh
panel=.generated/anno-qa/multilingual-panel
python3 scripts/qa/prepare_domain_fixtures.py prepare "$data" "$panel" --group multilingual
```

Offline, extract `conll2002/ned.testb` and `conll2002/esp.testb` from the pinned archive as `conll2002-nl.bio` and `conll2002-es.bio`. Save the pinned Weibo test file as `weibo-zh.bio`. The news inputs discard document markers and POS columns, join tokens with a single space and retain PER, ORG and LOC. The Weibo inputs remove each character's word-position digits and join the source characters without spaces. They preserve literal spaces, digits and replacement characters. Named people, organizations and locations are eligible, with named geopolitical entities included under LOC. Nominal mentions are excluded. The public test sets have different annotation conventions and their overlap with model training data is generally unknown. [CoNLL-2002 archive](https://github.com/nltk/nltk_data/blob/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/conll2002.zip) · [WeiboNER second-release test file](https://github.com/hltcoe/golden-horse/blob/7a73c08e45ed94312af4ef2d97cc35a47d029e99/data/weiboNER_2nd_conll.test)

Run the paired checker below on these fixtures to measure one exact positive anchor per input. The earlier 192-record multilingual experiment selected 64 records per language before looking at their annotations, included gold-empty records and scored every eligible gold mention and prediction. Its precision, recall and F1 have different denominators.

## Run a paired comparison

Set `BASELINE` and `CANDIDATE` to the executables under comparison. On a new fixture, the baseline normally misses some anchors. The checker still saves its source-bound results when it exits 1 for an unmet assertion. Keep exit 2 for invalid input or execution failures.

```sh
fixture="$panel/discovery.json"
checker=scripts/qa/check_span_assertions.py
base_rc=0
python3 "$checker" --fixture "$fixture" --binary "$BASELINE" --model stacked \
    --save-predictions "$panel/base.jsonl" > "$panel/base-report.json" || base_rc=$?
if [ "$base_rc" -gt 1 ]; then exit "$base_rc"; fi

python3 "$checker" --fixture "$fixture" --binary "$CANDIDATE" --model stacked \
    --baseline-predictions "$panel/base.jsonl" > "$panel/paired-report.json"
```

The combined checker report lists per-domain denominators and paired gains and losses under `domains`, using the explicit `domain` field on each fixture case. Its findings identify the individual assertions that changed. Keep separate prediction/report paths when repeating the commands on `reserved.json`. Run `just qa-round "$panel/paired-report.json" 'Which domain has paired losses?'` to pass aggregated findings to the coordinator. The normal [round tracer](ADVERSARIAL_QA.md) can record the commands and their input/output digests.

The measured quantity is exact recall on selected labeled anchors. Other mentions and predictions are unjudged. Inputs with no eligible anchor are excluded, so the panel cannot estimate precision or false alarms on empty documents. A change that fails to improve these anchors may still improve a specific extraction pattern. Freeze fresh source groups before testing a repair informed by these results.

For example, stacked extraction at revision `35a240f2` missed all 128 selected lowercase location mentions across the flight and assistant groups at the default budget and seed. A follow-up comparison should retain the original casing and include labeled airline and artist names as protected ranges. A location extractor can recover a city while incorrectly labeling an airline in the same domain. A URL boundary change needs its own labeled URL fixture because these corpus anchors cover people, organizations and locations.
