# Can joining two location spans recover more places in 200 reviews?

**Reject the `i`/`in` join for the review queue.** It earned one extra exact place on Norwegian validation. Across all 2,414 held-out English query rows it generated ten new suggestions. None matched a marked place, even below the review cutoff. Each English queue contained exactly the same 200 intervals before and after the change. We fixed the rule, ranking and decision criterion before running either English test. [Frozen protocol](https://github.com/arclabs561/anno/commit/5240fe1162955072273031c29215b803b0697b6c) · [Aggregate counts and ordered fingerprints](place-boundary-review.json)

| Corpus and role | Query rows | Marked places | Exact in 200 reviews, stock → joined | New spans at any rank | Exact among new spans |
|---|---:|---:|---:|---:|---:|
| MIT Restaurant, primary test | 1,521 | 812 | 114 → 114 | 6 | 0 |
| ATIS, secondary test | 893 | 1,552 | 189 → 189 | 4 | 0 |
| Norwegian MASSIVE, rule development | 2,033 | 209 | 147 → 148 | 6 | 2 |

![Paired review outcomes on restaurant and flight queries show zero exact matches gained or lost. The Norwegian development queue gained one exact match.](../figures/place-boundary-review-paired.svg)

**Candidate generation limits restaurant recovery.** MIT annotates complete location constraints, including proximity phrases. The native pool contained exact suggestions for only 192 of 812 marked locations. Reordering that pool could never recover the other 620. Just five marked spans had an internal `i` or `in` with text on both sides. A future boundary change should first show that it can produce some of those 620 missing spans. In ATIS the native pool already covered 1,399 of 1,552 geographic names, and zero marked names contained an eligible connective. ATIS tested whether joins displaced good suggestions. Both queues recovered 45 training-unfamiliar restaurant places and zero training-unfamiliar flight places. The two corpora supply no marked people for measuring person overlap. [Corpus and candidate counts](place-boundary-review.json)

MIT contributed 1,521 distinct test queries with zero whole-query matches in training. ATIS contributed 850 distinct test queries across its 893 rows, of which 10 distinct queries (13 test rows) also occurred in its training file. The two English test files shared zero full queries with each other or with the 2,974 English MASSIVE test rows after lowercasing and collapsing whitespace. The unit of review is a distinct span on a publisher row. These results describe the tested query corpora and their annotation policies.

## Frozen comparison

The Nordic review study found marked places for which NuNER proposed only part of the name. We used the 2,033 Norwegian MASSIVE validation requests to choose one change to candidate generation. Each independent confirmation uses a separate English query corpus and its own budget of 200 distinct suggestions. [Nordic candidate errors](nordic-place-review.md#what-should-change-in-anno-next)

Keep every native location. For two original, nonoverlapping locations in the same request, propose the entire interval from the first start to the second end when their intervening text starts and ends with whitespace and its trimmed, case-folded value is exactly `i` or `in`. Use the lower of the two native binary32 confidence scores for the new interval. Only original locations can form a pair.

Rank by descending confidence. At equal confidence, put originals first. For originals, break remaining ties by publisher row and native output position. For joins, use publisher row, start and end. Keep the highest-ranked occurrence of each distinct row and interval. Buy the first 200 distinct intervals in each arm, including any replacements displaced at the cutoff. Give credit once for each exact marked interval. Record exact matches gained, lost and retained, the full candidate pool, and the number of joined suggestions that enter the queue.

On Norwegian validation the baseline had 470 distinct locations, including 176 exact matches across all ranks. Joining added six candidates, including two exact matches. One entered the 200-review queue. Exact yield went from 147 to 148 with one match gained and none lost. Both queues touched one marked person. These are development measurements.

| Confirmation panel | Source and scope | Held-out input SHA-256 |
|---|---|---|
| MIT Restaurant, primary | All 1,521 English test queries. Score the publisher's entire BIO `Location` slot, including relational phrases. Restaurant names have their own slot. | `09809dd126a3781c4205d06e721752054e51a10b1c98f3495ef17cd723f25ce2` |
| ATIS flight queries, secondary | All 893 test utterances in the JointSLU edition. Use Anno's existing mapping for city, state and country names, including directional roles. Airport names and codes are outside this mapping. | `744bc272bce1c6a828df7b5580b47a4aee2ad2019e5d2376c348bea1c15f0d6e` |

Reconstruct each English query from its publisher tokens separated by one space. Use every row, including queries without a target slot. Run the same stock NuNER checkpoint and the same person, organization and location prompts as the Nordic study. For descriptive familiarity counts, compare a marked surface's lowercase spelling with marked training surfaces under its own corpus's mapping. MIT training bytes have SHA-256 `f51794247426c975e7701011d4dba668ac6b881358f162e2c2c10709f2d17b9b`. JointSLU training bytes have SHA-256 `c4b1fe74c23b226814ca0cb905eb68190226f3954799277a873a7d29347b7d0e`. Neither English source supplies person annotations for a person-overlap measurement. [MIT publisher](https://groups.csail.mit.edu/sls/downloads/restaurant/) · [JointSLU edition](https://github.com/yvchen/JointSLU/tree/fad79658f343e98c1737fcfe563e76069b62f064/data) · [Anno's ATIS label mapping](../../scripts/qa/prepare_domain_fixtures.py) · [Checkpoint and prompts](nordic-place-review.md#comparison-fixed-before-evaluating-danish-or-swedish)

Advance this rule to broader testing only if both arms fill 200 reviews on both English panels, MIT gains at least one net exact match and ATIS loses none on net. Report both results even if the primary criterion fails. This compares exact slot recovery under two annotation policies. It leaves a product default decision for a study with person annotations and human review.

## Reproduce the comparison

The English files contain crowd-elicited restaurant requests and transcribed flight queries in their publishers’ token order. The MIT `Location` slot includes proximity constraints. ATIS marks individual geographic names with directional roles. The token files preserve word forms, while punctuation and spacing reflect the supplied tokenization. Earlier Anno domain QA used selected ATIS anchors from the JointBERT edition. This comparison applies the newly frozen rule to the complete JointSLU test file. [MIT corpus description](https://arxiv.org/html/2207.13211) · [ATIS edition](https://github.com/yvchen/JointSLU/tree/fad79658f343e98c1737fcfe563e76069b62f064/data) · [Earlier domain QA](../DOMAIN_QA.md)

Set `QUERIES` to the private English replay directory and `NORDIC` to the unpacked [Nordic replay](nordic-place-review.md#reproduce-the-study-and-figure). The following commands use Python 3.12, the original dataset files and the saved native outputs. They recompute input, span and confidence fingerprints before ordering any review queue.

Two separately built Anno executables emitted byte-identical prediction files on all 2,414 English queries, including the spans and binary32 confidences for 3,697 emitted entities. A separate implementation reconstructed the BIO gold and recovered the identical paid outcomes on both tests. Restoring the saved publisher files and original prediction streams reproduced the study and chart input byte for byte.

The first hosted restaurant run matched the complete panel. The first ATIS runner finished scoring and reported a discrepancy without identifying the field. On a second runner, the same revision matched every recorded ATIS field apart from the independently built executable’s digest. The cause of the first discrepancy is unknown. The verifier now reports which counts or fingerprints differ on a failed comparison. [Original ATIS comparison](https://github.com/arclabs561/anno/actions/runs/46261226070/job/141341147902) · [Exact ATIS rerun](https://github.com/arclabs561/anno/actions/runs/46261226070/job/141343592035) · [Restaurant comparison](https://github.com/arclabs561/anno/actions/runs/46261226070/job/141341148083)

On one subsequent restaurant runner the binary32 confidence fingerprint and native file checksum changed. Another runner reproduced that exact pair of fingerprints and verified all 1,932 scores against the original bins. Each score differed by less than 1/65,536. Every typed span, both complete candidate rankings, both ordered 200-review queues and all counts matched. Other runners reproduced the original file byte for byte. [Original discrepancy](https://github.com/arclabs561/anno/actions/runs/46263684742/job/141348774651) · [Same stream with a per-score bound](https://github.com/arclabs561/anno/actions/runs/46265313063/job/141353861486) · [Exact restaurant rerun](https://github.com/arclabs561/anno/actions/runs/46263684742/job/141351307496)

One ATIS runner changed the full ordering of both the 1,596 stock and 1,600 augmented candidates. Both ordered 200-review queues and all outcomes still matched. The full-order check rejected this run. Another hosted ATIS run matched the original file exactly. The flight-query result supports the 200-review decision. The relative position of lower-ranked suggestions can vary across runners. [Full-order discrepancy](https://github.com/arclabs561/anno/actions/runs/46265313063/job/141353861815) · [Independent exact replay](https://github.com/arclabs561/anno/actions/runs/46265348553)

```sh
out=$(mktemp -d)
run=scripts/qa/place_boundary_review.py
python3 "$run" norwegian --cache "$NORDIC/sources" --streams "$NORDIC/streams" \
  --output "$out/norwegian.json"
python3 "$run" restaurant --source "$QUERIES/mit/restauranttest.bio" \
  --training-source "$QUERIES/mit/restauranttrain.bio" \
  --predictions "$QUERIES/mit/test-nuner.jsonl" --receipt "$QUERIES/mit/test-nuner.receipt.json" \
  --output "$out/restaurant.json"
python3 "$run" atis --source "$QUERIES/atis/atis.test.w-intent.iob" \
  --training-source "$QUERIES/atis/atis-2.train.w-intent.iob" \
  --predictions "$QUERIES/atis/nuner-atis-test.jsonl" --receipt "$QUERIES/atis/nuner-atis-test.receipt.json" \
  --output "$out/atis.json"
python3 "$run" assemble --norwegian "$out/norwegian.json" --restaurant "$out/restaurant.json" \
  --atis "$out/atis.json" --output "$out/study.json"
cmp "$out/study.json" docs/eval/place-boundary-review.json
python3 "$run" figure --input "$out/study.json" --output "$out/paired.json"
cmp "$out/paired.json" docs/eval/place-boundary-review-paired.json
python3 scripts/qa/place_boundary_ranks.py generate --study "$out/study.json" \
  --restaurant-source "$QUERIES/mit/restauranttest.bio" --restaurant-predictions "$QUERIES/mit/test-nuner.jsonl" \
  --atis-source "$QUERIES/atis/atis.test.w-intent.iob" --atis-predictions "$QUERIES/atis/nuner-atis-test.jsonl" \
  --output "$out/english-ranks.json"
cmp "$out/english-ranks.json" docs/eval/place-boundary-ranks.json
```

<details>
<summary>Recheck whole-query overlap between the three English test files</summary>

Set `MASSIVE_ARCHIVE` to the complete [publisher archive](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz). The archive and the two BIO test files are verified before comparing their text.

```sh
PYTHONPATH=scripts/qa python3 - "$QUERIES" "$MASSIVE_ARCHIVE" <<'PY'
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import atis_boundary_source as atis
import mit_restaurant_places as mit
from nordic_place_sources import ARCHIVE
from norwegian_massive_source import verify

root, archive = map(Path, sys.argv[1:])
with tarfile.open(fileobj=BytesIO(verify(archive.read_bytes(), ARCHIVE, "archive"))) as package:
    massive = [r["utt"] for r in map(json.loads, package.extractfile("1.1/data/en-US.jsonl"))
               if r["partition"] == "test"]
restaurant = [r.text for r in mit.load_split(root / "mit/restauranttest.bio")]
flights = [r.text for r in atis.load_split(root / "atis/atis.test.w-intent.iob")]
assert [len(rows) for rows in (restaurant, flights, massive)] == [1521, 893, 2974]
queries = [{" ".join(text.lower().split()) for text in rows} for rows in (restaurant, flights, massive)]
print([len(queries[a] & queries[b]) for a, b in ((0, 1), (0, 2), (1, 2))])  # [0, 0, 0]
PY
```

</details>

To measure fresh native outputs, run the relevant adapter’s `predict` subcommand with `--source`, `--anno`, `--checkpoint`, `--predictions` and `--receipt`. The adapters verify each source hash, send the clean reconstructed query text to `anno batch --model nuner`, and save a receipt naming the actual executable and stock checkpoint. The byte comparisons above use the saved producer receipts. For another build, compare the ordered native spans, binary32 confidence fingerprints and paid queues alongside the executable hashes. Each adapter has a `fetch` subcommand for its pinned files. Keep source files and per-query predictions in your private replay directory. The repository contains the aggregate results. [MIT adapter](../../scripts/qa/mit_restaurant_places.py) · [ATIS adapter](../../scripts/qa/atis_boundary_source.py) · [Native checkpoint verification](../../scripts/qa/norwegian_nuner_places.py)

To repeat both English source runs in GitHub Actions, run `gh workflow run nordic-place-review.yml --ref main -f scope=english-boundaries`. Each runner downloads its two pinned publisher files, rebuilds native NuNER and scores the complete test file. The receipt reports `exact` when every binary32 score and the native JSONL match the reference. A `bounded` receipt certifies that each score stayed within the reference bin, so each absolute difference is smaller than 1/65,536. Both modes require the same source, entity fields other than confidence, complete candidate sets, first 200 suggestions in order, and all outcomes. Both record the original and measured score and file hashes. [Source replay workflow](../../.github/workflows/nordic-place-review.yml) · [Original confidence reference](place-boundary-confidence.json) · [Score verification](../../scripts/qa/place_boundary_confidence.py)

The bin width and placement method come from the published Nordic confidence check. The English reference fixes the bins from all 1,932 original restaurant scores and 1,765 original flight scores. Rebuild it with `python3 scripts/qa/place_boundary_confidence.py generate --restaurant "$QUERIES/mit/test-nuner.jsonl" --atis "$QUERIES/atis/nuner-atis-test.jsonl" --out "$out/english-confidence.json"` and compare it with the checked-in reference. Two nearly equal scores can exchange places within one bin. The ranking verifier therefore recomputes both complete lists and records which blocks of 100 positions changed below the review cutoff. Hosted jobs log the CPU model and runtime checksum. Add `-f require_full_pool_order=true` to require identical ordering at every rank, or `-f require_bitwise_confidence=true` to require exact scores and ordering. Each stronger check runs after the measured receipt has been uploaded. [Rank reference](place-boundary-ranks.json) · [Rank verification](../../scripts/qa/place_boundary_ranks.py) · [Nordic confidence method](nordic-place-confidence.json) · [Panel verification](../../scripts/qa/place_boundary_verify.py)

From the Anno checkout or an unpacked figure artifact, run `anno viz list --dataset MitRestaurant` and `anno viz render place-boundary-review-paired -o boundary.html`. The same native paired chart accepts other backends’ exact counts. [Figure catalog](../figures/README.md)

To save the eight English inputs and receipts together, run `python3 scripts/qa/pack_place_boundary_replay.py --inputs "$QUERIES" --output "$out/english-boundary-replay.zip"`. The packer checks the publisher files, complete streams and original producer receipts against the measured study. Extract into a private directory and run `sha256sum -c SHA256SUMS` there to verify the restored members. [Offline packer](../../scripts/qa/pack_place_boundary_replay.py)
