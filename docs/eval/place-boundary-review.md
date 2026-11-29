# Can joining two location spans recover more places in 200 reviews?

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
