# Which detector can recover places in lowercase Norwegian requests?

**Use the majority dictionary for cheap reviews of familiar names. Choose ranked NuNER when unfamiliar spellings matter.** The majority dictionary found 170 marked places in 202 location suggestions and needed no neural inference. NuNER's 200 highest-scoring locations found 162, including 25 places with spellings absent from training. None of those 200 suggestions overlapped a marked person. A score cutoff of 0.90 recovered 203 places in 298 suggestions, including 38 of the 66 unfamiliar place slots. [Review budget chart](../figures/norwegian-lowercase-tradeoff.html) · [Counts and model fingerprints](norwegian-lowercase-neural.json)

![Marked place recovery and review workload for six policies on the same 2,974 lowercase Norwegian requests.](../figures/norwegian-lowercase-tradeoff.svg)

## What does a reviewer get for the work?

The complete MASSIVE test contains 2,974 requests, 280 marked places and 219 marked people. Of those requests, 2,714 have no marked place. Each returned LOC consumes one review. A place earns credit once, at its exact source boundaries. MASSIVE annotates slots relevant to the assistant's intent. An unmatched location suggestion may be a real place.

| Review policy on the complete test | LOC to inspect | Exact marked places / 280 | Unfamiliar places / 66 | LOC suggestions touching a marked person |
|---|---:|---:|---:|---:|
| Stock heuristic | 0 | 0 | 0 | 0 |
| Official municipality names | 118 | 79 | 5 | 0 |
| Majority training dictionary | 202 | 170 | 0 | 1 |
| All person-vetoed training places | 368 | 211 | 0 | 1 |
| NuNER, highest 200 LOC scores | 200 | 162 | 25 | 0 |
| NuNER, LOC score ≥ 0.90 | 298 | 203 | 38 | 1 |
| NuNER, stock prompts and threshold | 634 | 229 | 43 | 13 |

Uniformly sampling 200 of the 634 stock LOC suggestions would yield 72.2 exact marked places in expectation. Ranking the same candidates yielded 162. Raising the LOC cutoff from the stock 0.5 to 0.90 cut 336 reviews and dropped 26 of the 229 recoverable marked places. Both review policies run NuNER on every request and keep its other outputs, including all 143 exactly detected person slots. These budgets apply to reviewing locations alone. NuNER also produced 910 person suggestions and 801 other suggestions. [Workload, boundary outcomes, and selection fingerprints](norwegian-lowercase-neural.json)

The published place slots explain much of the dictionary tradeoff. On 2,817 distinct test texts absent from training and validation, its majority queue found 165 of 273 places. On 2,500 test requests whose typed template was absent from both earlier splits, it found 132 of 221. Those requests represent 2,481 templates. The earlier transfer study also checked the other corpora for shared text, which removed one additional test request. Replacing familiar command frames with unfamiliar ones did not give a literal lookup any way to recover unseen place spellings.

## Should a dictionary match skip the neural call?

**Reject whole-request skipping as the default.** The majority dictionary short-circuited 188 of 2,974 neural calls (6.3%). The routed policy gained 20 marked places and lost 11 relative to always running NuNER. All 20 gains had familiar spellings. Seven of the 11 losses had unfamiliar spellings. The shortcut also dropped two correctly typed people, introduced a competing location at one previously correct person's exact bounds, and increased LOC review workload from 634 to 638. Net place recovery rose from 229 to 238, hiding those losses. The call counts measure requests that would require inference. End-to-end latency was outside this paired comparison. [Paired figure](../figures/norwegian-routing-paired.html) · [All split and subgroup counts](norwegian-lowercase-neural.json)

![Paired place and person matches for stock NuNER and the dictionary-first route on assistant requests and clinical text.](../figures/norwegian-routing-paired.svg)

Validation showed the same failure pattern. Skipping 149 of 2,033 requests gained 14 places and lost nine, eight of them unfamiliar. It also lost one correctly typed person. On distinct new test texts the routed policy recovered 233 of 273 places versus 224 under stock NuNER. On new-template test requests it recovered 187 of 221 versus 177. Both test subsets still lost the same two people. Of 130 test places immediately after *i* or *fra*, stock NuNER found 117, the majority dictionary found 80, and the routed policy found 114.

NorSynthClinical-PHI has only nine marked locations. NuNER found all nine in 100 location suggestions. The 0.90 cutoff kept all nine in 62. The dictionary-first route skipped 13 of 486 texts, kept the same nine locations, and increased location suggestions to 109. All 11 stock LOC outputs exactly on another clinical label were marked health-care units. Stock and routing each matched only 20 of 119 annotated first- or last-name components. These results cannot establish suitability for clinical de-identification.

The two complete queues shared 150 exact place slots. Another 20 appeared only in the majority dictionary, 79 only in stock NuNER, and 31 in neither. Adding the 39 dictionary-only LOC suggestions to the whole neural queue would put 249 of 280 marked places within reach at 673 reviews. That is the upper bound for any ranking of these combined candidates on this test.

**Follow-up on review ranking.** The next study kept neural predictions from every request, used Norwegian validation to select a mixed queue and froze its choice before scoring Danish and Swedish. It compares 200 paid reviews per language and identifies which unfamiliar names were missing from the model’s candidate list. [Nordic results, full-release spelling coverage and paired figure](nordic-place-review.md)

## Comparison fixed before candidate test inference

The original heuristic returned zero entities on every Norwegian MASSIVE utterance. The primary question is how many of the 280 marked test place slots a candidate finds at their exact boundaries, how many location suggestions a reviewer must inspect, and how often a new location touches a marked person. This test was previously examined with the heuristic. Its slot totals and training-vocabulary coverage were known when we fixed this comparison. [Original independent-source study](norwegian-review-transfer.md)

Use the unmodified publisher text and Anno's normal Unicode offsets. Compare the following policies separately.

- Run the stock heuristic. For the train-derived catalog, take distinct lowercase surfaces of MASSIVE training `place_name` slots. Veto a surface if the training set also labels it `person`.
- Run that catalog through Anno's native `LexiconNER`. A second catalog requires a strict majority of all boundary-valid training occurrences of the surface to be exact place slots. Ties abstain. Both policies operate on original case across the whole text and use the same frozen training inventory throughout.
- Run the April 2022 Statistics Norway municipality catalog as an independent dictionary. Use the complete official Bokmål name field, lowercase, and exclude the unknown code. Include only the official spelling supplied for each municipality. [Statistics Norway classification](https://data.ssb.no/api/klass/v1/classifications/131/codesAt.json?date=2022-04-20&language=nb)
- Compare the old prefix behavior and the corrected longest match using the same training catalog and native harness. For transfer, measure the extra LOC review suggestions alongside stock predictions. An identical existing LOC is reviewed once. A competing correct person keeps its identity and is counted explicitly as a conflict.
- Run the pin for stock NuNER Zero with its ordinary person, organization and location prompts and its 0.5 threshold. The primary neural comparisons are the complete MASSIVE test and validation splits. Record training and transfer separately when measured. The complete synthetic clinical release is the human-annotated transfer control. [Checkpoint and file pins](../../scripts/qa/nuner_fallback_routing.py)

For a paired routing check, skip NuNER for an entire utterance when the majority catalog emits at least one LOC. Return those locations on skipped utterances and the complete NuNER output on all others. Measure model calls saved, exact places gained and lost, and exact people lost by skipping the call. This policy was specified before examining new test predictions.

Report LOC workload, exact marked places, place gains and losses, and person conflicts. For partial labels, distinguish exact persons, exact other slots, partial overlaps and unmarked suggestions. Compare place slots with a surface seen anywhere as a training place against unseen surfaces. Keep the first distinct test text absent from training and validation. Separately, keep each test occurrence whose typed slot template appeared in neither earlier split. Repeated occurrences of a new template count in the template comparison. Use all six NorNE files, both Norwegian WikiANN configurations, MASSIVE and the complete clinical release for the inexpensive native controls. Keep each source's label mapping and denominator visible. Individual source rows, learned vocabulary and predictions belong in the private replay cache.

## Secondary review-budget test chosen on validation

The validation split put 151 exact place matches in the 217 NuNER location suggestions with confidence at least 0.90. We fixed two secondary workloads before inspecting the neural test predictions. One reviews every LOC at or above 0.90. The other reviews up to 200 stock LOC suggestions per complete cohort in descending native confidence. Break ties using original publisher and model output order. Keep all person and organization predictions and charge every utterance for neural inference. Compare with the full stock queue, the majority dictionary, and the expected yield of 200 uniformly sampled stock LOC suggestions. Report unseen-surface recovery and suggestions that touch marked people. The cutoff and the 200-review budget were chosen using validation. The original test slot counts and the dictionary outcomes were already known.

## What did the dictionary fix change?

`LexiconNER` used to stop at the first matching end position. If the dictionary contained a short name and a longer phrase beginning with that name, the short candidate could prevent the full name from entering overlap resolution. The repaired decoder considers all eligible spans by descending original character length, breaking ties by earliest start. Only an already accepted span can suppress a candidate. It returns the original source spelling and half-open character offsets. The same native example ran against both library revisions with the same 420 training entries. On MASSIVE test it changed 11 requests, recovered ten previously missed place slots, lost zero and reduced LOC suggestions from 371 to 368. Across all 116,627 rows it gained 88 exact places, lost 14 and changed 124 rows. A longer registered official name can still extend past a publisher's marked span. [Native matcher](../../crates/anno/src/backends/lexicon.rs) · [Paired counts for every source and split](norwegian-lowercase-places.json)

An independent test found a second failure the corpus replay missed. In the authored text *Å By Nord*, the full phrase *By Nord* wins over *Å By*. The valid disjoint *Å* must still survive. The original prefix repair dropped it. Exhausting all 1,024 dictionaries over four words, generating mixed-script overlap cases, and checking the compiled native example guard against this wider class. The same failure also affected merging entities across document chunks. The final global repair produced the identical aggregate and all 72 ordered dictionary fingerprints across the 116,627 study rows. [Independent oracle](../../crates/anno/src/backends/lexicon/proptests.rs) · [Public executable check](../../scripts/verification/check_lexicon_panel.py) · [Chunked extraction regression cases](../../crates/anno/src/backends/chunking.rs)

## Where does a command dictionary transfer?

The majority rule retained 341 of the 420 person-vetoed training entries. Both dictionaries recovered zero of the 66 test place slots whose full spelling was absent from training. The independent list of 356 municipalities found five of those 66. It recovered 79 of all 280 test places from 118 suggestions. Municipalities cover a particular kind of place. An assistant can also refer to foreign cities, venues, homes and multiword destinations. Statistics Norway supplied the official Bokmål names under CC BY 4.0. We lowercased the complete published name field and preserved qualifiers and multilingual forms. [Classification](https://data.ssb.no/api/klass/v1/classifications/131/codesAt.json?date=2022-04-20&language=nb) · [Statistics Norway attribution and terms](https://www.ssb.no/en/diverse/lisens)

The cross-source comparison adds dictionary locations alongside the stock heuristic. It keeps a competing person suggestion so the reviewer can see both. The last column counts distinct marked people touched by a dictionary location who had no overlapping location in the baseline. The number in parentheses had already been correctly identified as a person by the heuristic.

| Complete evaluation | Extra LOC suggestions from the majority dictionary | Newly recovered exact places | Newly touched marked people (already correct PER) |
|---|---:|---:|---:|
| MASSIVE test | 202 | 170 | 1 (0) |
| NorNE Bokmål test | 165 | 82 | 2 (1) |
| NorNE Nynorsk test | 72 | 43 | 1 (1) |
| WikiANN `no` test | 1,451 | 756 | 58 (3) |
| WikiANN `nn` test | 149 | 51 | 14 (0) |
| NorSynthClinical-PHI | 16 | 6 | 0 (0) |

A city dictionary is a poor automatic relabeler. Even the official municipality dictionary introduced location suggestions over 20 previously untouched marked people on the Bokmål test, including 11 people the heuristic had already correctly identified. The person veto only knew the spellings marked as people in MASSIVE training. [Label-specific intersections and source splits](norwegian-lowercase-places.json)

## Coverage and exclusions

| Inputs | Native rows | Neural rows | Reference unit |
|---|---:|---:|---|
| MASSIVE `nb-NO`, train / validation / test | 11,514 / 2,033 / 2,974 | 11,514 / 2,033 / 2,974 | Assistant requests with intent-specific `place_name` and `person` slots |
| NorNE Bokmål and Nynorsk, all six publisher files | 37,620 | — | Human-annotated sentences on original spacing, using LOC and GPE_LOC for place |
| WikiANN `no` and `nn`, all six released partitions | 62,000 | — | Token-joined Wikipedia rows with partial, automatically derived LOC and PER labels |
| NorSynthClinical-PHI, complete release | 486 | 486 | Synthetic clinical texts with nine marked locations and 119 first- or last-name components |
| **Total** | **116,627** | **17,007** | Each original row counts once |

On the training requests, stock NuNER found 909 of 1,079 marked places in 2,585 suggestions. The 0.90 queue found 779 in 1,164. These are in-sample results for the train-derived dictionaries. The four neural jobs used the same Anno 0.16.0 executable and model checkpoint. [CI measurements and aggregate artifacts](https://github.com/arclabs561/anno/actions/runs/46190983342)

The native replay reconciles all 16 complete input partitions with the earlier ordered source, annotation and stock-prediction fingerprints. The neural study measures all lowercase assistant commands and the small clinical transfer control. The 99,620 NorNE and WikiANN rows have native dictionary results only. Other MASSIVE locales, unannotated Norwegian text, and general production traffic are outside this comparison. The official municipality list supplies 356 search terms and contributes no evaluation rows. Pretraining exposure to these sources is unknown. [Publisher revisions, checksums and source rights](norwegian-review-transfer.json) · [Clinical label definitions](https://aclanthology.org/2021.nodalida-main.22/)

## How closely do independent neural runs agree?

A local replay reproduced every binary32 confidence in the original CI measurement. A second hosted replay reproduced every typed span, every selected suggestion and every count across all 17,007 texts. Its training-split confidence fingerprint differed. Validation, test and clinical scores matched bit for bit. The training job retained only an aggregate hash of its scores, so the size and cause of that historical difference are unknown. [Original measurement](https://github.com/arclabs561/anno/actions/runs/46190983342) · [Independent replay and archived receipts](https://github.com/arclabs561/anno/actions/runs/46192662923)

Fresh runs verify all 14,325 scores. We chose the numerical bound after seeing the training mismatch. The closest reference training location score to the cutoff was 0.00002187 away. The reference divides the ordered scores into blocks of eight and fixes where bins of width 1/65,536 start for each block. A matching digest of bin assignments proves that **each corresponding score differs by less than 0.00001526**. Crossing a bin edge triggers investigation even for a small change.

CI also requires the exact source rows, typed spans, review selections and counts. A score change that moves even one suggestion across the 0.90 cutoff or into the top 200 fails this check. The optional `require_bitwise_confidence` workflow input requires every raw score bit to match. Each shard’s `confidence-check.json` records whether its scores matched exactly or within the bound. [Aggregate numeric reference](norwegian-confidence-reference.json) · [Verifier](../../scripts/qa/confidence_replay.py)

To reproduce the reference from the four original private prediction files, set `PREDICTIONS` to their directory and run

```sh
python scripts/qa/confidence_replay.py generate --directory "$PREDICTIONS" \
  --receipt docs/eval/norwegian-lowercase-neural.json --output /tmp/norwegian-confidence-reference.json
cmp /tmp/norwegian-confidence-reference.json docs/eval/norwegian-confidence-reference.json
```

## Reproduce and inspect

The generators and native example live in Git. The report JSON, PNG, SVG and offline HTML are ordinary Git files. The figure workflow refreshes and checks their bytes, then packages them for download. The individual source rows, fitted dictionaries and prediction streams can be recreated in the researcher's private cache. The figure catalog carries the compact charts.

```sh
scripts/qa/build_lexicon_panel_pair.sh /tmp/anno-panels
uv run --python 3.12 --script scripts/qa/norwegian_lowercase_places.py \
  --cache "$CACHE/transfer" --norne-archive "$CACHE/norne/anno-native-cache-dataset-NorNE.zip" \
  --panel /tmp/anno-panels/fixed --prior-panel /tmp/anno-panels/prior \
  --output /tmp/norwegian-lowercase-places.json
cmp /tmp/norwegian-lowercase-places.json docs/eval/norwegian-lowercase-places.json
```

Set `CACHE` to the extracted replay root. A shallow checkout needs the historical library at `567939a3b4e119e8db13187bb65a39d8019a6973`. To fetch the pinned independent sources into a fresh private directory, use `--fetch` and provide the complete verified NorNE archive. CI builds the old and new native libraries using separate Cargo targets and checks them against a small authored prefix example before scoring.

```sh
python3 scripts/qa/norwegian_lowercase_tradeoff.py
python3 scripts/qa/norwegian_routing_paired.py
just dataset-figures
anno viz list --dataset MASSIVE
anno viz render norwegian-lowercase-tradeoff -o places.html
anno viz render norwegian-routing-paired -o routing.html
```

For a fresh neural measurement, use the four-split “Norwegian lowercase neural replay” workflow. Each runner verifies the pinned NuNER Zero checkpoint, loads an ONNX-enabled Anno binary, runs a complete split and uploads aggregate receipts. Local replay uses the same commands. A new binary can have a different executable digest. Verification compares observed backends, source identities, annotations and predictions. The dataset bundle contains publisher data and notices. Neural replay also needs the three pinned model files (1.86 GB) and an ONNX runtime. [Neural replay and file checks](../../.github/workflows/norwegian-lowercase-neural.yml) · [Figure and optional publisher replay](../../.github/workflows/dataset-figures.yml)
