# Can a dictionary help reviewers find unfamiliar places in 200 suggestions?

The validation-selected mix found five more unfamiliar places in each test language at 200 reviews. It recovered fewer marked places overall in both languages, so it failed the prespecified condition for a portable default. Use the stock NuNER queue for the stated decision.

| Test language | Exact places, stock → mix | Unfamiliar exact places, stock → mix |
|---|---:|---:|
| Danish | 162 → 161 | 21 → 26 |
| Swedish | 165 → 161 | 23 → 28 |

![Paired gains and losses at 200 reviews](../figures/nordic-place-review-paired.svg)

Both tests used 2,974 requests, with repeated prompt IDs across languages. [Measured panels](nordic-place-review.json) · [Portable figure](../figures/nordic-place-review-paired.html) · [Hosted replay](https://github.com/arclabs561/anno/actions/runs/46213464521)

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
