# When should a reviewer inspect Norwegian person suggestions first?

**Use *i* and *fra* to prioritize human review when the heuristic already proposes a person.** On two independently sourced Wikipedia tests, the flagged queue was more than twice as likely as the unflagged queue to match a marked place. In a separate set of clinician-written synthetic texts, six flags matched locations and one matched a real annotation for a first name. Automatically changing every flag to a location would introduce person-label errors. [Aggregate counts, source pins and output fingerprints](norwegian-review-transfer.json)

**For lowercase assistant requests, work on detection first.** The same heuristic returned zero entities across all 16,521 MASSIVE Norwegian utterances. Its 2,974 test requests contain 280 marked place slots, including 130 immediately after one of the two cues. Ranking the heuristic's existing suggestions cannot reach any of them. The follow-up measures dictionaries, confidence-ranked NuNER and the people lost when a dictionary match skips a neural call. [Lowercase place study](norwegian-lowercase-places.md) [Amazon MASSIVE release](https://github.com/alexa/massive/blob/f966f21846043aabef9b0f974fa7970027f43738/README.md)

![Place annotations among flagged and unflagged person suggestions. Both Norwegian Wikipedia sets and the small synthetic clinical reference show higher flagged yields. Neither assistant queue has any suggestions.](../figures/norwegian-review-transfer.png)

## How much does a reviewer recover?

The rule was frozen after the NorNE study. Flag a heuristic `PER` suggestion starting at a token boundary if the immediately preceding token, case-folded, is *i* or *fra*. Punctuation breaks the cue. The Nynorsk spelling *frå* is outside the frozen rule. Each suggestion counts once, including suggestions that touch no source annotation. [Discovery study](norne-source-replay.md#which-person-suggestions-should-a-reviewer-inspect-first)

| Independent evaluation | Exact place matches / flagged PER | Exact place matches / unflagged PER | Share of marked places called PER recovered by reviewing flags | Flagged exact person labels |
|---|---:|---:|---:|---:|
| WikiANN `no` test | 729 / 1,026 (71.1%) | 2,967 / 10,699 (27.7%) | 729 / 3,696 (19.7%) | 8 |
| WikiANN `nn` test | 82 / 130 (63.1%) | 341 / 1,119 (30.5%) | 82 / 423 (19.4%) | 0 |
| NorSynthClinical-PHI, complete release | 6 / 11 (54.5%) | 2 / 103 (1.9%) | 6 / 8 | 1 first name |
| MASSIVE `nb-NO` test | 0 / 0 | 0 / 0 | No person suggestions | 0 |

The two Wikipedia queues cost 8.8% and 10.4% of their respective person-suggestion workloads. Choosing the same number uniformly at random within each test would find an expected 323.4 and 44.0 marked places, compared with 729 and 82 from the cue. About four in five exact place-as-person matches still fall outside the flagged queue. These figures describe agreement with the release's partial, automatically derived labels. The clinical release has only nine marked locations, and it annotates first and last names separately. The single flagged first name is a concrete reason to retain human review. [WikiANN card and split design](https://huggingface.co/datasets/unimelb-nlp/wikiann/blob/f0a3be6dc5564c0cc4150bb660144800a1f539d4/README.md) · [NorSynthClinical-PHI paper](https://aclanthology.org/2021.nodalida-main.22/)

## Does repeated text explain the Wikipedia result?

For a second count, exclude a test text when it matches any of the six NorNE files, any transfer train or validation file, or another transfer test cohort. Within the remaining cohort, keep the first occurrence of each text. The match key uses Unicode NFKC, case folding and a sequence of word and punctuation tokens. Anno always sees the original scored text. This check catches shared sentences and common formatting differences. The Wikipedia release omits article IDs, so article-level independence remains unknown.

| Cohort | Distinct unseen rows / full evaluation | Flagged exact places / suggestions | Unflagged exact places / suggestions |
|---|---:|---:|---:|
| WikiANN `no` | 8,456 / 10,000 | 689 / 957 (72.0%) | 2,668 / 9,454 (28.2%) |
| WikiANN `nn` | 834 / 1,000 | 81 / 121 (66.9%) | 332 / 962 (34.5%) |
| NorSynthClinical-PHI | 486 / 486 | 6 / 11 | 2 / 103 |
| MASSIVE `nb-NO` | 2,816 / 2,974 | No suggestions | No suggestions |

## Exactly which data ran?

All **79,007 external rows** and all **37,620 NorNE rows** went through `anno batch --model heuristic`. The receipt preserves counts for every split, fingerprints ordered source text, annotations and native predictions, and verifies the actual producer, text digest and each returned Unicode extent. The four original NorNE development and test queues also had to reproduce their previous outcome counts.

| Source | Rows and reference | What that measures |
|---|---|---|
| NorNE | 37,620 across both written standards and all six files | Original human NER reference. The two test rows in the figure show where the cue was discovered. |
| WikiANN | 40,000 `no` and 22,000 `nn`, all six files | Wikipedia links supplied silver PER, LOC and ORG labels. The release sampled entity-bearing text to balance labels. The study joins the supplied tokens with one space. `no` is the publisher's code. These samples cannot estimate a population rate for all Wikipedia. |
| MASSIVE 1.1 | 16,521 `nb-NO` requests, all three splits | Human localizers marked intent arguments. `place_name` can describe a place such as home. The test contains 219 `person` slots. All source utterances were lowercase. |
| NorSynthClinical-PHI | 486 synthetic Bokmål sentences, complete verified release | Two annotators marked identifying information in clinician-written cases. There are nine locations and 119 first- or last-name fields. Counts describe synthetic cases. |

The same backend and cue ran on every source. Each source used its declared place and person labels. Exact means matching both source endpoints. A missing or partial reference has its own outcome in the receipt. The scored sources contain no real patient notes. The Norwegian Universal NER releases use dependency-treebank texts already represented by NorNE. The Ibsen edition covers historical Dano-Norwegian and editorial rules allow first-occurrence references and flexible name boundaries. Both fall outside this independent modern-text test. [UNER sources](https://arxiv.org/html/2604.12744v1#S3.SS1) · [Ibsen editorial rules](https://ibsen.uio.no/kodepraksis.html#txt_kap-9.12.2)

## Reproduce the study

Use an eval-enabled CLI for the NorNE cache builder. The transfer replay itself uses the ordinary batch command.

```sh
cargo build --locked -p anno-cli --no-default-features --features eval,extractor-html2text
ANNO="$PWD/target/debug/anno"
python3 scripts/build_offline_native_cache.py ./private/norne \
  --anno "$ANNO" --dataset NorNE --fetch
uv run --python 3.12 --script scripts/qa/norwegian_review_transfer.py \
  --anno "$ANNO" --norne-archive ./private/norne/anno-native-cache-dataset-NorNE.zip \
  --cache ./private/transfer --fetch --output ./private/transfer-result.json
cmp ./private/transfer-result.json docs/eval/norwegian-review-transfer.json
just dataset-figures --check
```

For offline replay, use the same cache and omit `--fetch` after installing the pinned Python dependency. Each loader verifies its publisher files and provenance. The personal cache retains the source card or notices. The WikiANN card lists the dataset license as unknown. MASSIVE carries CC BY 4.0 and the authors' attribution notice. The clinical publisher provides the paper, guidelines and verified files without a separate dataset license. The Git repository and figure artifact carry aggregate findings. A manual **Dataset figures** run with `with_norne_replay` enabled verifies the complete source-to-figure measurement. [Replay](../../scripts/qa/norwegian_review_transfer.py) · [Matplotlib generator](../../scripts/plot_norwegian_review_transfer.py) · [Clinical source](https://github.com/synnobra/NorSynthClinical-PHI/tree/4f7d90b07e1ffeb3b384a5778119f268760ab2c0)
