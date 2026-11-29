# Can a dictionary help reviewers find unfamiliar places in 200 suggestions?

**Reject the fixed quota as an Anno default.** Reserving 50 of 200 reviews for unfamiliar spellings found five more marked unfamiliar places in both Danish and Swedish. Total matches fell from 162 to 161 in Danish and from 165 to 161 in Swedish. That failed the requirement to preserve overall yield on each test. Norwegian validation chose the quota before either test was scored. [Frozen protocol](https://github.com/arclabs561/anno/commit/cb5b1d5cc05f74809cb579cbe17627cc3682cdc1) · [Norwegian validation lock](https://github.com/arclabs561/anno/commit/13b952d1f7ad6fc61e3859b0381cc99e9618a98a)

| Split and role | Marked places (unfamiliar) | Exact hits, neural → mix | Exact unfamiliar hits, neural → mix | Unfamiliar reviews, neural → mix | Selected locations touching marked people, neural → mix |
|---|---:|---:|---:|---:|---:|
| Danish test, prospective | 282 (73) | 162 → 161 | 21 → 26 | 36 → 50 | 1 → 1 |
| Swedish test, prospective | 280 (83) | 165 → 161 | 23 → 28 | 36 → 50 | 0 → 0 |
| Norwegian validation, selected the mix | 209 (50) | 147 → 158 | 29 → 29 | 58 → 50 | 1 → 1 |

Both queues spent 200 reviews in every row. A hit is an exact annotated place span. MASSIVE marks arguments of the requested intent, so a suggestion outside those marks can still be a real place. Danish and Swedish supplied two translations of each of the same 2,974 test prompts. Norwegian validation used 2,033 other prompt IDs.

![Danish and Swedish held-out results at 200 reviews, followed by familiar and unfamiliar matches gained and lost in each language and on Norwegian validation.](../figures/nordic-place-review-paired.svg)

In Danish, the mix gained 16 familiar places and lost 22 previously found. In Swedish it gained 17 and lost 26. Both queues rank unfamiliar candidates in the same neural order. Buying 14 extra unfamiliar reviews therefore retained every unfamiliar hit the baseline had already found. In Norwegian validation the direction was reversed. The mix spent eight fewer unfamiliar reviews, kept all 29 unfamiliar hits, gained 17 familiar matches and lost six. Its apparent advantage on validation came entirely from familiar places. [Portable chart input](nordic-place-review-paired.json) · [Offline chart and counts](../figures/nordic-place-review-paired.html)

Moving the quota did not solve the conflict on these tests. At 25 unfamiliar reviews the mix recovered 171 places in Danish and 168 in Swedish, but only 15 and 16 unfamiliar places. At 75 it reached 29 and 32 unfamiliar places while total hits fell to 141 and 143. None of the nine prespecified mixes increased unfamiliar hits while preserving total hits on either test. The full ledger retains all ten queues for every split, including the retrospective Norwegian test and all three in-sample training results. [Nine-panel results and quota sweep](nordic-place-review.json)

## What should change in Anno next?

| Fate of a marked unfamiliar place | Danish test | Swedish test |
|---|---:|---:|
| Exact native location, selected in the 200-review queue | 26 | 28 |
| Exact native location, below the locked cutoff | 16 | 20 |
| Exact boundaries, labeled person or organization | 3 | 11 |
| Overlaps a native location with different boundaries | 18 | 13 |
| Overlaps another native entity with different boundaries | 3 | 2 |
| No native entity overlaps it | 7 | 9 |
| **All marked unfamiliar places** | **73** | **83** |

Ranking has a measurable limit. Even examining every native location could recover only 42 of 73 Danish and 48 of 83 Swedish unfamiliar slots. The dictionary adds zero unfamiliar candidates by construction. The 16 and 20 exact locations below the cutoff are candidates for a better ranker. Changing the queue alone cannot recover the other 31 and 35.

A post-hoc comparison separates the effect of reserving reviews from the effect of adding dictionary candidates and changing their ranking. In Danish, plain neural ranking recovered **162**. With the same neural candidates but exactly 150 familiar and 50 unfamiliar reviews, it recovered **154**. Adding the dictionary and fusing the familiar list brought that back to **161**. The corresponding Swedish counts were **165 → 160 → 161**. Reserving the 14 extra unfamiliar seats cost 13 familiar hits in Danish and 10 in Swedish, to buy five unfamiliar hits in each. At identical lane sizes the dictionary and fusion recovered a net seven familiar places in Danish (22 gained, 15 lost) and one in Swedish (19 gained, 18 lost).

For a reviewer collecting new dictionary spellings, each spelling can earn credit once. Danish recovered **21 → 26 distinct unfamiliar spellings** out of 71. Swedish recovered **22 → 27** out of 82. The Swedish queues each matched one spelling twice. Both queues retained every unfamiliar spelling recovered by the baseline. The five additional spellings came from five different prompts in each language, with zero prompt IDs in common. These are exact, locale-specific lowercase strings. Confirming that a spelling is a useful dictionary entry requires a separate review. [Distinct spellings, three-arm comparison and prompt overlap](nordic-place-prompt-overlap.json)

For someone reviewing individual occurrences, the quota exchanged six familiar matches for five unfamiliar matches in Danish and nine for five in Swedish. With equal review costs and a familiar match valued at one, the unfamiliar match would have to be worth 1.2 in Danish or 1.8 in Swedish to break even on these tests. These comparisons use the same held-out data after the release decision.

Partially overlapping locations are the largest group of unavailable exact suggestions in both languages. Swedish also has 11 correctly bounded places emitted as person or organization. Each marked unfamiliar place contributes once to the table. The follow-up study chose a boundary correction on Norwegian validation, then measured every recovered and displaced hit at 200 reviews on separate restaurant and flight queries. [Boundary experiment and decision](place-boundary-review.md) · [Mutually exclusive error counts and denominators](nordic-place-misses.json) · [Diagnostic generator](../../scripts/qa/nordic_place_misses.py)

## How far can an exact-spelling dictionary reach?

Across all 52 MASSIVE locales, 4,297 of 14,392 marked test places (29.9%) have a spelling absent from that locale’s marked training places. Even a dictionary containing **every** training spelling could recover at most 70.1% by exact string match. The actual dictionary vetoes person spellings, filters by training precision and resolves overlapping spans. Each step can reduce its reach further. The ceiling ranges from 81.8% in Bengali (51 of 280 unfamiliar) to 51.3% in Tamil (132 of 271 unfamiliar). The denominator counts marked occurrences, so two mentions of the same place can each contribute. [All 156 locale and split measurements](massive-place-familiarity.csv)

![Two dot plots show validation and test unfamiliar-place shares across all 52 MASSIVE locales, ordered by validation share. The three Nordic study locales fall in the lower half.](../figures/massive-place-familiarity.png)

The source census read 859,092 locale rows from the publisher’s entire 1.1 release. All 52 files contain the same 16,521 prompt IDs in the same partition and order. Exact reconstruction of the marked-up text worked directly on 827,857 rows. For the remaining 31,235 Japanese and Chinese rows, removing optional spaces immediately outside slot brackets yielded a unique alignment to the publisher’s original utterance. This recovered 4,619 marked places with their original characters intact. Every row contributed to the census. Model predictions and paid-review comparisons cover the three Nordic locales. All 49,563 of those publisher utterances are already lowercase. The other 49 contribute spelling measurements only. [Publisher release](https://github.com/alexa/massive/tree/f966f21846043aabef9b0f974fa7970027f43738) · [Projection and spelling counts](../../scripts/qa/massive_place_familiarity.py)

The three Nordic locales are all in the lower half of the validation distribution. German and Turkish offer a larger contrast. In German, 46 of 209 marked validation places had unfamiliar spellings (22.0%). In Turkish, 101 of 203 did (49.8%). The different ceilings give an engineering reason to compare candidate generation in these two Latin-script locales. Testing a proposed model change on fresh prompt families would also check how well this result travels beyond MASSIVE’s translated requests.

## Comparison fixed before evaluating Danish or Swedish

The Norwegian MASSIVE test motivated this experiment. A majority dictionary recovered 170 marked places in 202 reviews, all with spellings seen in training. The 200 highest-scoring NuNER locations recovered 162, including 25 unfamiliar places. The proposed change ranks a human review queue after running NuNER on the whole request. Each distinct proposed location consumes one review. [Earlier results and known Norwegian test outcomes](norwegian-lowercase-places.md)

Use the original Danish, Swedish and Norwegian Bokmål members of Amazon MASSIVE 1.1. Each contains 11,514 training, 2,033 validation and 2,974 test utterances. Their publisher IDs and partition assignments coincide. Danish and Swedish give new language realizations of the same requests. The 49,563 rows represent 16,521 prompt IDs. Use the Norwegian validation set to choose the rule. Keep its test retrospective. Score the complete Danish and Swedish test sets with a frozen rule. Report all nine splits with separate roles, including training as in-sample. Other locales and naturally occurring requests are outside this comparison. MASSIVE marks slots relevant to the intent and can leave real place mentions unmarked. [Publisher release](https://github.com/alexa/massive/tree/f966f21846043aabef9b0f974fa7970027f43738)

### Candidate and reference identities

Run stock NuNER with the same pinned checkpoint, source text and prompts as the Norwegian study. Fit one dictionary from the training partition of each locale. Classify a surface as familiar if its lowercase spelling occurs in any marked training place. Veto person spellings from the dictionary and retain entries with exact marked place boundaries on strictly more than half of their boundary-valid training occurrences. Rank the native dictionary's location suggestions by that exact training fraction, then by the number of exact occurrences, then by source row, start and end. Preserve original case and Unicode character offsets for measurement. [Norwegian source and checkpoint](norwegian-lowercase-neural.json)

Unite candidates by publisher row and exact source boundaries. Deduplicate a repeated neural location using its highest native binary32 score and earliest native occurrence at that score. Rank neural candidates by decreasing confidence, breaking ties by publisher row and native output position. The baseline buys the first 200 distinct neural locations. In the union, rank unfamiliar candidates by neural confidence. Rank familiar candidates by the sum of 1/(60 + rank) for their ranks in the full neural and dictionary lists, starting ranks at one. A missing rank contributes zero. Break fused ties by row, start and end. Nearby or crossing suggestions with different boundaries remain separate reviews.

### Quota selection and decision

Try unfamiliar-name quotas of 0, 25, 50, 75, 100, 125, 150, 175 and 200. Fill the remaining places in the 200-review queue from the familiar list. If a list runs out, fill from the other, up to the number of distinct candidates available. A match earns credit once for an exact annotated `place_name` boundary. Also count selected locations overlapping a marked `person`, including partial overlaps.

On Norwegian validation, consider pure neural alongside all nine mixes. Require at least the neural baseline's total exact place yield, then maximize exact unfamiliar places, then total exact places. Prefer pure neural on a tied outcome and the lower quota between tied mixes. Record the choice before examining Danish or Swedish test results. If pure neural wins, independently lock a diagnostic mixed alternative. Among feasible mixes use the same unfamiliar, total and lower-quota tie breaks. If none qualifies, use the highest total, then unfamiliar yield, then lower quota. Label this alternative as a rejected comparator.

For a portable default, the selected mix must buy the same number of reviews, gain at least one exact unfamiliar place, recover at least as many places overall and flag no more location suggestions overlapping marked people **on each of the Danish and Swedish tests**. Judge each locale separately. Report exact gains, losses and retained mentions by familiarity, the available union of candidates, and the full quota sensitivity. Reuse training streams and complete private prediction files for offline scoring. Share aggregate counts and ordered fingerprints in the repository.

## Reproduce the study and figure

GitHub Actions regenerated native predictions for all 49,563 rows from official publisher files and the pinned NuNER checkpoint. The independent local and hosted replays agreed bit for bit on all 39,439 emitted entity confidence scores. They also matched all 36 complete candidate rankings, all 90 scored queues, the quota decision and every paired count. The figure build derives the held-out overview and the detailed chart from those counts. The source run also reproduced the 156-row spelling census for the full release. The distinct-spelling comparison uses the saved native streams for all 5,948 Danish and Swedish test rows. [Hosted source replay and artifacts](https://github.com/arclabs561/anno/actions/runs/46213464521) · [Per-split score fingerprints](nordic-place-confidence.json) · [Spelling and prompt counts](nordic-place-prompt-overlap.json)

For a fresh native measurement, run **Nordic place review replay** in Actions. Each of three runners verifies its publisher member and the NuNER weights, runs every utterance through the CLI, fits its own training dictionary and scores all ten queues. The final job rebuilds the selection from Norwegian validation and compares the full set of ranks, selected review identities, counts and chart input. The hosted artifacts contain aggregate measurements and score verification. [Replay workflow](../../.github/workflows/nordic-place-review.yml) · [Publisher and model verification](../../scripts/qa/nordic_place_streams.py)

For offline scoring, extract the source and native prediction bundle into a private directory and set `REPLAY` to its absolute path. With Python 3.12 and a checkout of this study, run

```sh
cargo build --locked -p anno --no-default-features --example lexicon_panel
panel=target/debug/examples/lexicon_panel
out=$(mktemp -d)
lock=docs/eval/nordic-place-review-lock.json
python3 scripts/qa/nordic_place_review.py select --cache "$REPLAY/sources" \
  --streams "$REPLAY/streams" --panel "$panel" --output "$out/selection.json"
cmp "$lock" "$out/selection.json"
for locale in nb-NO da-DK sv-SE; do
  for split in train validation test; do
    python3 scripts/qa/nordic_place_review.py score --locale "$locale" --split "$split" \
      --cache "$REPLAY/sources" --streams "$REPLAY/streams" --panel "$panel" \
      --lock "$lock" --output "$out/$locale-$split.json"
  done
done
python3 scripts/qa/nordic_place_review.py assemble --panels "$out" --lock "$lock" \
  --expected docs/eval/nordic-place-review.json --output "$out/study.json"
```

The prompt-level overlap and fixed-lane comparison can be checked directly on the same saved data.

```sh
python3 scripts/qa/nordic_place_misses.py pair-prompts --cache "$REPLAY/sources" \
  --streams "$REPLAY/streams" --lexicon-panel "$panel" --panels "$out" --expected docs/eval/nordic-place-prompt-overlap.json \
  --output "$out/prompt-overlap.json"
```

These commands use the archived predictions and need no model weights. To create the private bundle from verified inputs, run `python3 scripts/qa/pack_nordic_place_replay.py --cache "$REPLAY/sources" --streams "$REPLAY/streams" --output "$REPLAY/nordic-place-review.zip"`. It includes the original three dataset files, four publisher notices, nine prediction streams with producer receipts, and checksums. [Bundle generator](../../scripts/qa/pack_nordic_place_replay.py)

To reproduce the all-language spelling census from a saved publisher archive, run

```sh
python3 scripts/qa/massive_place_familiarity.py --archive "$MASSIVE_ARCHIVE" --output "$out/massive-place-familiarity.csv"
cmp docs/eval/massive-place-familiarity.csv "$out/massive-place-familiarity.csv"
```

The paired review figure is a portable `anno.paired/v1` report in the figure catalog. Regenerate its data, build the images or render the study directly with

```sh
python3 scripts/qa/nordic_place_review_figure.py
just dataset-figures --check
anno viz list --dataset MASSIVE
anno viz render nordic-place-review-paired -o review.html
```

The [figure build](../../scripts/refresh_dataset_figures.py) renders the SVG, PNG and offline HTML from checked-in aggregate data. [Chart generator](../../scripts/qa/nordic_place_review_figure.py) · [Figure index](../figures/README.md)
