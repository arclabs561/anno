---
name: anno-qa
description: Replay a reported Anno regression, interpret a benchmark or matrix receipt, hand evidence to a reviewer, or run a bounded dataset and backend evaluation.
---

# Anno QA

Treat CRF, HMM and the standalone `heuristic` name finder as teaching toys and inexpensive evaluation baselines. Keep their results reproducible and fix correctness bugs such as wrong span offsets. Put general name-recognition work into neural checkpoints, training data and native inference. Expanding capitalization rules or name lists to patch corpus-specific misses is a poor use of development time. Keep the deprecated `heuristic-crf` selector for replaying older runs.

Choose the entry point for the question. Run commands and read repository documentation from the root of the Anno checkout under review.

| Task | First action |
|---|---|
| Verify a fitted CRF export | Set `ANNO_CRF_MODEL_PATH` to the JSON checkpoint and run `anno extract --model crf --format json --text …`. Record the checkpoint digest and runtime version. Compare `CrfNER::tag_tokens` with the trainer on identical publisher tokens, then check exact spans on original source text. Count gold spans whose endpoints the checkpoint tokenizer can express. |
| Validate the Saltglass Reach browser demo | Use the [live port replay](references/saltglass.md) to check rendered output, Unicode offsets, negative cases and network cost. |
| Improve NER quality | Choose a task-appropriate neural checkpoint, evaluate it through Anno’s Rust inference path, and measure held-out errors by language and entity type. For fine-tuning comparisons, give each trained model the same splits. |
| Change a structured-field regex | Specify the field and accepted formats. Test valid examples, near misses and exact source offsets after Unicode text. For example, a date inside a URL belongs to the URL span, while a neighboring date can be emitted separately. Measure precision and recall on data labeled for that field. [Regex property tests](../../../crates/anno/src/backends/regex/proptests.rs) |
| Inspect a nested-name, competing-antecedent or abstention case | Start with `just qa-coref-corpora list` for rights and pinned input formats. Use the [corpus replay guide](../../../docs/eval/coref-corpus-qa.md) for local checking, blinded inputs and source-bound scoring. |
| Find or record a completed experiment | Open the [experiment records](../../../docs/eval/README.md) for paired notes, aggregate results and replay commands. Include the observed producer and language, gains and losses, and the decision supported by the run. |
| Reproduce a named case | Run its fixed replay with the binary from the checkout being tested. For example, use `ANNO_BIN=target/debug/anno just qa-replay typed_spans currency-print-spacing`. |
| Find how a CI benchmark loaded its data | Open the run’s `eval-sanity-report.json` or benchmark JSON and inspect each result’s `provenance.dataset.data_source`. A bucket count measures objects. A workflow setting shows S3 was enabled. The result records which source supplied the input. |
| Explain a selected, missing or zero-scoring matrix cell | Run the compact handoff below on the decisions JSONL. It cites the observed rows and flags named selections without a matching run, strategy, slice, dataset and backend. Some selectors log only part of the selection. For the full denominator, compare the same run’s `matrix-muxer:` dispatch lines. Replay a measured cell at its recorded revision and features. |
| Compare a backend change on discovery and confirmation data | Run `python3 scripts/qa/brief_round.py SUMMARY.json 'Did the final predictions improve?'` on the paired-arm summary. Verify item identities and split separation in the underlying ledgers. Report final TP, FP and FN for each cohort alongside stage gains, losses and cost. |
| Diagnose multilingual named-entity misses | Follow the [multilingual NER comparison](references/campaign.md#multilingual-ner-comparison) to audit sentence overlap, choose comparable readers and locate errors in the original text. |
| Review a scorer change | Replay both versions on the same saved outputs, including a known error and a valid neighboring case. Record which past comparisons can be recovered from the receipts. See “Keep scores interpretable as the harness changes” in `docs/ADVERSARIAL_QA.md`. |
| Hand a claim to another reviewer | Run `python3 scripts/qa/brief_round.py RECEIPT 'claim to investigate' --compact`. Include the source run or artifact link and the next check that could change the conclusion. For an independent oracle, share the input and labeling contract before revealing the producer’s answer. |
| Compare policies, sample coverage or launch a multi-backend campaign | Follow the [campaign procedure](references/campaign.md) for budgets, eligibility, fixed acceptance checks and isolated histories. |

For a historical run, keep the observed source, content digest, split, evaluator revision, seed and feature set when present. Mark missing fields as unknown. The current cache checksum establishes today’s bytes. A historical digest identifies the bytes used then.

For cross-document identity, select the grounded track query, fixed-mention benchmark, or named lifecycle replay under “Challenge cross-document identity decisions” in `docs/ADVERSARIAL_QA.md`. For a new regression seed, read “Decide what to keep” in `docs/QA.md` before sharing an excerpt.
