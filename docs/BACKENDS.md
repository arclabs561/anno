# Backends

## Choosing a backend

On “Ada founded Acme. She leads it.”, NER can return the typed spans “Ada” and “Acme”. A coreference resolver can group “Ada” with “She”. A relation extractor can return a directed `founded` edge from the Ada mention to the Acme mention. A document-level model can also predict an edge between two clusters. Each output answers a different question, and each can be evaluated separately. [Grounded representation](decisions/grounded-extraction.md) · [Joint extraction design](decisions/joint-extraction.md)

The [backend error analysis](eval/backend-residuals.md) counts missing and extra outputs by stage. To choose a checkpoint or change a threshold, start with the comparison that matches your input and output.

| Decision | Reproducible comparison |
|---|---|
| Pick a NER backend for short and long text in a particular language | [Source-verified multilingual NER panels](eval/ner-language-length.md) |
| Retain more mention candidates or use dependency heads for coreference | [Raw-text mention budget](eval/coref-panels.md#doubling-the-fcoref-mention-budget) · [Predicted heads on supplied and returned mentions](../crates/anno-eval/research/reference/adjacent/multilingual/README.md#predicted-dependency-heads) |
| Rank candidate directed relations with a fixed budget | [JointIE argument and ranking trial](eval/jointie-role-trial.md) |
| Separate a clustering error from a relation threshold or annotation gap | [JEREX controls on two annotation editions](eval/jerex-controls.md) |

### Find a checkpoint

Use `anno models list` to see extraction backends and their build status. A “compiled” entry can still require local weights or a Python environment. To choose a checkpoint, run `anno models checkpoints`. This offline inventory covers extraction backends and task-specific commands. For example, `anno models checkpoints relik` prints the reader's source, preparation script, and guide. `anno models info otter-bi` shows both the backend capabilities and checkpoint setup.

To see which model an invocation would try, run `anno models explain extract --extract-types city --json` or `anno models explain privacy --types CONTACT`. The explanation checks the build features, profile and local checkpoint files without downloading weights or starting inference.

Use `anno models checkpoints --json` to read the inventory programmatically. Preparation and guide paths are relative to the repository root. Each recipe points to the script or manifest that owns the preparation details when one exists. The [backend catalog](../crates/anno/src/backends/catalog.rs) supplies build metadata, and the [checkpoint replay manifest](../scripts/qa/checkpoint_replay/models.json) pins files and expected predictions for selected checkpoints.

When preparing a checkpoint inside this checkout, use the ignored top-level `models/` directory for the whole snapshot, including tokenizer files. Track the preparation recipe, upstream revision and verification data alongside the integration. Write local evaluation inputs and prediction files under `.generated/` or outside the checkout.

### Defaults by task

| Request | Automatic selection |
|---|---|
| `anno extract`, `anno batch`, or ordinary extraction with an output filter such as `--types PER` | Tries prepared BERT ONNX, NuNER, native GLiNER, Candle BERT, Otter Cross, Otter Bi, GLiNEREL, GLiNER2.5, GLiNER Bi and GLiNER Candle, in order. A prepared specialist can serve ordinary extraction on its own. With downloads enabled, BERT ONNX precedes native GLiNER and Candle BERT. A Candle-only build can prepare the fixed English inventory with `anno models download candle-ner`. |
| `anno extract --extract-types 'musician,instrument'` | Tries prepared Otter Cross, Otter Bi, GLiNEREL, GLiNER2.5 (with `gliner2-fastino`), native GLiNER, GLiNER Bi and GLiNER Candle in order. Local candidates take precedence over downloads. |
| `anno extract --extract-relations`, with or without custom entity labels | Requires configured GLiNEREL or a prepared joint GLiNER-RelEx export. If neither loads, the command reports how to prepare a relation model. |
| `anno privacy` or any `--types` list containing `PERSON` | Uses the trained NER selection for ordinary text plus the structured PII scanner and pattern backend. Without a usable trained checkpoint, the command reports a setup error before writing output. |
| `anno privacy --types DOB,ADDRESS,CONTACT,ID_NUMBER` or a subset other than CONTACT alone | Uses local patterns for potential birth dates, street addresses, contacts and identifier formats. Filtering follows the requested categories. |
| `anno privacy --types CONTACT` | Uses a prepared GLiNER2-PII with local contact rules. A build or installation without that checkpoint uses the local rules. This route does no model downloads. [Contact masking results](models/gliner2-pii.md) |

On 80 custom-schema sentences from CrossNER music and politics and English and Russian MultiNERD, Otter Cross led the four tested backends at 69.97% exact typed-span F1. GLiNEREL used the least memory and had the lowest warm latency. In the 2026-11-29 replay on 128 English CoNLL news sentences, BERT scored 87.09% F1 versus 81.41% for the fully prepared Stacked backend. That comparison counted only person, organization and location mentions. [Paired results, source coverage and timing](eval/ner-defaults-panel.md)

An active profile can supply the model when the CLI selector is omitted.
Passing `--model auto` explicitly requests task-aware selection. Within each
row, the CLI tries eligible local candidates before download-capable candidates,
skipping backends absent from the build. Otter and GLiNEREL require configured
worker assets. GLiNER2.5 needs `gliner2-fastino` and a prepared checkpoint. A named
backend such as `--model bert-onnx` selects that implementation directly.
`ANNO_NO_DOWNLOADS=1` restricts selection to locally available assets. If
automatic extraction cannot load a trained model, it reports setup guidance.
The standard BERT checkpoint has a fixed CoNLL label inventory (PER, ORG, LOC
and MISC). `--types` filters emitted labels. Use `--extract-types` for a new
label such as `musical instrument`. For rules, run
`anno extract --model pattern --text 'Contact reader@example.org'` or
`anno extract --model heuristic --text 'Marie Curie visited Paris.'`. The
`stacked` and fitted `crf` backends are also explicit choices.
[CLI routing](../crates/anno-cli/src/cli/commands/model_routing.rs)

The same learned-model selection applies to `batch`, `pipeline`, `watch`, `explain`, `debug`, `dataset context`, `singleton`, and raw-text `cross-doc` and `export`. For example, `anno explain --text 'Marie Curie worked in Paris.'` reruns ordinary extraction to report each mention’s provenance. If the original extraction used a specific model, pass that model to `explain` too. Cross-document imports and exports of saved annotation documents reuse their annotations and work offline without model files. The singleton command clusters the extracted mentions with its local heuristic coreference resolver.

### Model entry points

| Entry point | Suitable inputs and outputs | Model preparation |
|---|---|---|
| `anno extract --model otter-cross` or `otter-bi` | Multilingual entity labels supplied by the caller | Pinned Transformers checkpoints and a local Python worker. [Otter](models/otter.md) |
| `anno extract --model kniv` | English named entities and directed, within-window facts | Published INT8 ONNX files and the pinned decoder. [Kniv](models/kniv.md) |
| `anno extract --model glinerel-72m` | Multilingual entities and schema-directed relations | Original safetensors and a persistent glinerel-fast worker. [GLiNEREL](models/glinerel-72m.md) |
| `anno extract --model adaptner` | Arabic entities, including overlaps across Wojood types | Export FP32 ONNX once and load the local directory. [AdaptNER](models/adaptner.md) |
| `anno extract --model gliner2-pii` | Multilingual PII spans with a caller-selected schema | Load the pinned eight-graph ONNX export or regenerate it from PyTorch. [GLiNER2-PII](models/gliner2-pii.md) |
| `anno corpipe` | Multilingual within-document mention clusters or predicted CorefUD | Supply the one-stage checkpoint, predictor and a tokenizer for the input language. [CorPipe](models/corpipe.md) |
| `anno relik` | English mention spans and IDs from a supplied candidate catalog | Pinned AIDA reader and caller-supplied IDs and titles. [ReLiK](models/relik.md) |
| `anno glidre` | Directed relations between supplied entity clusters in your own text | GLiDRE v2 weights, the authors' predictor, and a predicate schema. Also accepts DocRED-format JSON. [GLiDRE](models/glidre.md) |
| `anno mhel` | Wikidata candidates or links for mentions with known boundaries | Separate WikiBELA retrieval, local chat reranking and prediction import. [MHEL-LLaMo](models/mhel.md) |

For raw text, the document workflow chains entity detection and coreference into GLiDRE or MHEL and checks the original character offsets at each handoff. [Runnable example and measured outcomes](eval/document-linking-workflow.md)

To review label definitions offline, use the authors' DiZiNER disagreement analyzer on an unlabeled development sample. [Schema-review pilot](models/diziner.md)

### Which inputs do you have?

| You have | You need | Route to try | What controls the result |
|---|---|---|---|
| Text containing emails, dates, URLs or amounts | Typed occurrences, without model weights | `anno extract --model pattern` | Each field has a supported set of formats. Check exact typed spans against examples from the application. [Patterns and heuristics](#patterns-heuristics-and-composed-models) |
| Text and a fixed tag inventory matching a trained model | Conventional named entities | `anno extract --model bert-onnx` with a pinned checkpoint | The checkpoint’s BIO mapping defines the available labels. [Checkpoint selection](#selecting-ner-checkpoints) |
| Text and entity labels supplied at runtime | Typed mention spans | `anno extract --model gliner --extract-types person,organization` or `--model nuner` | GLiNER v1 scores prompted spans. NuNER Zero and Zero-4k score words and merge adjacent same-label words. NuNER Zero-span scores trained multiword candidates directly. Verify the actual checkpoint and language on your data. [Span export details](#span-width-exports-max_width) · [Native checkpoint replays](../scripts/qa/checkpoint_replay/README.md) |
| Text and custom labels in the GLiNER2.5 schema budget | A flat set of labeled spans | `anno extract --model gliner25` with `GLINER25_MODEL_DIR` | The native boundary export uses a shared 512-token prompt/text window and rejects oversized input. The separate `anno joint` entry point accepts a relation schema. [GLiNER2.5](#fastino-gliner25) |
| Text, known entity occurrences and predicate labels | Directed edges among those occurrences | Rust `GLiREL::extract_relations(text, entities, relation_types, threshold)` | Give each occurrence its source span. Missed or misaligned upstream mentions affect which pairs can be scored. [GLiREL API](../crates/anno/src/backends/glirel/onnx.rs) |
| Text and entity/predicate vocabularies | Mentions and directed relations from a trained joint export | `anno extract --model gliner-relex --extract-types person,organization --extract-relations --relation-types founded` | The entity-only export serves NER. A relation request requires the `--joint` export and a compatible relation head. The prompt’s label inventory materially affects scores. [Export and replay](#architecture-specific-gotchas) · [CrossRE experiments](eval/crossre-full-prompt-comparison.md) |
| Text and a typed relation schema with graph constraints | Mention IDs and a constrained document graph | `anno joint --checkpoint CHECKPOINT --schema schema.json --text 'Ada founded Acme.'` | The upstream Python JointIE provider scores overlapping windows, then decodes one graph. Only co-window candidates have direct model scores. Output exposes scored windows, feasibility and derived edges. [Schema, example and runtime](#fastino-gliner25) |
| UTF-8 text or your document’s sentences in token order | Mention detections, coreference clusters and directed **concept** edges | JEREX Python prediction, then the Rust `import_jerex` example | Pass `--input-format text` for character offsets. The checkpoint supplies the label set. The importer retains endpoint memberships. [Text input and offsets](QA.md) · [Checkpoint and import commands](eval/joint-stage-baseline.md) |

The GLiNER name covers several interfaces. When labels repeat across many documents, `gliner-poly` can use a split text encoder, label encoder and fusion head. When the desired output is a document category or structured fields, the Fastino GLiNER2 Rust backend exposes `classify` and `extract_structure`. Those return different output types from the GLiNER2.5 boundary NER and JointIE routes above. [Split encoder setup](#gliner-bi-checkpoints) · [Fastino API](../crates/anno/src/backends/gliner2_fastino/mod.rs)

For NuNER Zero-4k, FP32 and QUInt8 both scored 50.7% exact span-and-label F1 on 24 hash-selected English MultiNERD test sentences at threshold 0.5. Across all 38 inputs, including separate Unicode and constructed long-text cases, the two graphs returned different spans on ten. The checkpoint card lists English, and one long-input case uses Russian. The smaller graph is an experimental option for callers who can check their own labels and threshold. FP32 remains the reference. [Labeled comparison and artifact sizes](eval/nuner-4k-labeled.md)

For overlapping or nested mentions, inspect W2NER’s word-grid output and the simplifications in its local export. For a hosted model, UniversalNER uses a configured chat-completions endpoint. API availability, model ID and offset recovery then become part of the run. [W2NER export](#architecture-specific-gotchas) · [LLM setup](#neural-llm-feature-llm)

The explicit `stacked` backend combines patterns, heuristics and available
neural layers. Evaluation IDs can differ from CLI names, for example
`bert_onnx` and `gliner_onnx` in evaluations correspond to `--model bert-onnx`
and `--model gliner`. [Evaluation panels](../scripts/qa/core-panel.json) · [CLI model selectors](../crates/anno-cli/src/cli/parser.rs)

Rust `anno::extract` and Python `anno_py.extract` and `anno_py.Extractor()` use
trained models for ordinary NER. If none can load, the error explains how to
prepare a model. Python callers who want rule-based extraction can choose
`anno_py.Extractor(backend="offline")`. [Rust API](../crates/anno/src/lib.rs) · [Python API](../crates/anno-py/README.md)

### Build the Rust library for local ONNX weights

Use `default-features = false, features = ["onnx-local"]` on the `anno` dependency when your deployment supplies the model files. For example, `BertNEROnnx::new("/models/bert-ner")` loads a prepared directory. Backends that accept Hub model IDs can also read an installed snapshot through its `refs/main` entry. A cache miss returns an error.

The default `onnx` feature includes model downloads. Cargo combines features across dependencies, so enabling `onnx`, `candle`, or `hub-downloads` elsewhere brings the Hub client back into the build. ONNX Runtime still needs its native library at build and run time.

### First run and cache misses in the CLI

The default CLI downloads missing ONNX weights on the first extraction. To fetch BERT ahead of time, run `anno models download bert-onnx` on a connected machine. Set `HF_HOME` to choose the cache location. To require cached weights at inference time, set `ANNO_NO_DOWNLOADS=1`.

For a smaller CLI build from this checkout, run `cargo install --locked --path crates/anno-cli --no-default-features --features onnx-local,extractor-readability,heuristic-fr`. Provision its cache with the default CLI or with `hf download protectai/bert-base-NER-onnx`. Use the same `HF_HOME` when running `anno extract --model bert-onnx --text "Ada worked in London."`. To select a different Hub repository or a prepared local directory, set `BERT_ONNX_MODEL_PATH`. An explicit missing directory reports a path error.

### Which mentions should coreference use?

| Resolver | Input → output | Calling and interpreting it |
|---|---|---|
| Native mention-ranking | Raw text → predicted mention clusters. The entity-only entry point also accepts supplied detections. | Runs without model weights. The entity-only arm receives surfaces/types in source order and lacks surrounding prose, which changes the available antecedent features. [Resolver](../crates/anno/src/backends/coref/mention_ranking) · [Comparison](eval/coref-panels.md) |
| FCoref | Raw text → detected mentions grouped by antecedent links | Anno implements the f-coref DistilRoBERTa encoder in ONNX with Rust mention and antecedent scoring. Call `FCoref::from_path(dir)?.resolve(text)` to require that model. The public resolver proposes its own mentions. An input beyond the configured document token budget returns an error. [Upstream model](https://huggingface.co/biu-nlp/f-coref) · [Rust implementation and input limits](../crates/anno/src/backends/coref/fcoref/mod.rs) |
| Maverick | Raw text → predicted clusters, or source text plus supplied spans → clusters over caller-proposed mentions | Select the persistent Python worker with `anno pipeline --model heuristic --coref --maverick-model CHECKPOINT`. The Rust `resolve_mentions` entry point checks supplied character offsets against spaCy tokens. Token-splitting spans return an error. Singleton handling depends on the checkpoint and entry point. [Runtime, license and API](#maverick-coreference) |

In `anno pipeline`, `--model` selects mention extraction. Plain `--coref` tries FCoref on ONNX builds and can fall back to native mention-ranking. A grounded document’s `coref_run` distinguishes a completed run with zero tracks, a failed run, and prior failed attempts before a fallback completed. Explicit Maverick worker errors propagate to the caller. [Pipeline routing](../crates/anno-cli/src/cli/commands/pipeline.rs) · [Default coreference attempts](../crates/anno-cli/src/cli/utils.rs)

With the `discourse` feature, speaker-turn mode links English first-person singular mentions to the supplied speaker and omits general name and third-person chains. For identities spanning files, `pipeline --cross-doc` takes a separate step over document tracks. [Pipeline options](../crates/anno-cli/src/cli/commands/pipeline.rs) · [Cross-document identity](decisions/cross-document-coreference.md)

For English pronoun resolution, a fixed GAP panel of 128 Wikipedia excerpts yielded raw-text pair F1 of 0.094 for native mention-ranking, 0.745 for FCoref, and 0.784 for Maverick. Maverick reached 0.930 when supplied the annotated mention boundaries. That measures a different input contract. The native raw clusters contained both exact candidate spans for only 8 of 117 true GAP links. In 65 cases the exact name was missing at proposal. In another 44 both endpoints survived proposal and deduplication but at least one was absent from the emitted clusters. Maverick’s supplied-span LitBank arm accepted nine of ten works because a supplied boundary split a token in the tenth. Cluster-level CoNLL scores and document refusals are reported separately. Both panels identify the weights, mention source, exact matching rules and singleton policy. [Measurements and replay](eval/coref-panels.md) · [Native loss trace](eval/native-gap-loss.md)

On another 128 GAP excerpts from disjoint articles, FCoref raw text linked 68 of 118 true pairs with three false links. Native raw text linked seven with two false links. Supplying the three spans to native mention-ranking made all 118 true pairs visible, but its entity-only entry point linked just one. For callers who already have mentions and contextual text, evaluate the supplied-span interface directly. [Independent GAP replay](eval/gap-decision-audit.md)

### How do I verify what produced an answer?

For `extract --extract-relations`, a backend without a relation interface can produce `relation-heuristic` edges over its extracted mentions. GLiNER multitask can score entities with its own weights and use GLiREL or heuristics for relations. TPLinker can return `tplinker-heuristic` when its graph is absent. Check the producer on the **edge**, the actual checkpoint and the prompt. In the full-domain CrossRE AI comparison, the trained GLiNER-Relex export scored 24.1% strict F1 with the training inventory and 56.3% with labels drawn from each test document’s gold relations. The latter assumes knowledge of the answer vocabulary. The TPLinker heuristic emitted no edges with either inventory on that domain. [CLI routing](../crates/anno-cli/src/cli/commands/extract.rs) · [Multitask scoring](../crates/anno/src/backends/gliner_multitask/mod.rs) · [CrossRE results](eval/crossre-full-prompt-comparison.md)

A source map locates the original bytes that support an analyzed span. This offline example extracts an email at analyzed character range `6..21` and resolves it to original HTML bytes `12..27`.

```sh
printf '<p>Email <b>ada@example.org</b>.</p>\n' > page.html
ANNO_NO_DOWNLOADS=1 anno extract --model pattern --file page.html \
  --html-source-spans --clean --normalize --format grounded > doc.json
anno query source-span doc.json 6 21 --original page.html
```

A normalized character can have several disjoint original byte ranges. Transformed, approximate, synthetic and unmapped fragments carry their own kinds. An original digest identifies a file even when a PDF or HTML extraction path cannot locate an individual span in it. Keep the model’s analyzed span, source edition and projected fragments together when showing evidence to a reader. [Source-span contract](CONTRACT.md) · [HTML workflow](EXTRACTION_WORKFLOWS.md#trace-a-signal-to-its-original-html)

For JointIE, inspect candidate and decoded edges separately. With a 384-word ceiling on the first 64 CrossRE AI test sentences, all 161 annotated edges fit in a scored window. The broad training vocabulary produced 22 exact annotated edge candidates and the decoder selected zero. Shorter windows produced one exact match in 27 predictions. For JEREX, inspect clusters before interpreting relation recall. On the first 32 DocRED joint test documents, 140 of 406 directed labeled relations matched exact cluster endpoints. Another 110 lost an endpoint at cluster construction even though every required mention survived. These are two distinct tasks, corpora and denominators. [Expanded stage counts and schema comparison](eval/joint-edge-loss.md)

For a reproducible comparison, use the tracked QA procedure with fixed example budgets and seeds. A replay against real weights establishes that a checkpoint runs on its fixtures. A labeled held-out comparison measures a task on its sampled domain. A synthetic decoder test can establish offset or edge conventions even when trained weights are unavailable. For example, TPLinkerPlus has a verified sparse-tag decoder. A compatible, licensed trained joint checkpoint and reference replay are still needed for a text-to-edge claim. The Grenander 2025 generative coreference and Du 2026 document-level joint models also lack verified end-to-end artifacts in Anno. [Artifact inventory](eval/outstanding-model-artifacts.md) · [QA procedure](../.agents/skills/anno-qa/SKILL.md) · [Joint extraction stage replay](eval/joint-stage-baseline.md)

## Model Families

### Neural: ONNX (feature `onnx`)

| Backend | Architecture | Zero-shot | Status | Default model |
|---------|--------------|-----------|--------|---------------|
| `gliner` (canonical) / `gliner_onnx` (low-level) | Shared text/label encoder with a span classifier | Yes | stable | `onnx-community/gliner_small-v2.1` |
| `gliner_multitask` | GLiNER v1 with task-conditioned label prompts (NER + classification + structure; Stepanov & Shtopko 2024) | Yes | beta | `onnx-community/gliner-multitask-large-v0.5` |
| `gliner2_fastino` | Fastino GLiNER2, eight-graph ONNX pipeline | Yes | experimental | `jugaadsrl/gliner2-multi-v1-onnx` at `4241d7c66b648e618c89c150bf4cf418d2f83159` |
| `nuner` | Label-conditioned word or span scoring | Yes | stable | `deepanwa/NuNerZero_onnx` (default export of `numind/NuNER_Zero`), or a prepared NuNER Zero-4k FP32 export for `nuner_4k` |
| `bert_onnx` | BERT sequence labeling | No | beta | `protectai/bert-base-NER-onnx` |
| `w2ner` | Word-word grids (nested) | No | beta | `ljynlp/w2ner-bert-base` |
| `tplinker` | Handshaking tagging (joint entity+relation) | No | beta | Local three-head checkpoint; runtime uses a heuristic when no ONNX graph is present |
| `glirel` | DeBERTa encoder + scoring head (relations) | Yes | beta | `jackboyla/glirel-large-v0` |
| `gliner_poly` | Separate text and label encoders with span scoring | Yes | beta | `knowledgator/gliner-bi-large-v2.0`. [Four verified v2 sizes and export instructions](#gliner-bi-checkpoints) |
| `gliner_pii` | GLiNER PII Edge (60+ PII categories) | Yes | beta | `knowledgator/gliner-pii-edge-v1.0` |
| `gliner_relex` | Span NER and directed pair scoring from a local joint export | Yes | beta | `knowledgator/gliner-relex-large-v1.0` |
| `deberta_v3` | DeBERTa-v3 NER (local export) | No | beta | Export `ficsort/deberta-v3-base-conll2003-ner` |
| `biomedical` | Biomedical NER (local export) | No | beta | Export `d4data/biomedical-ner-all` |
| `albert` (evaluation factory only) | ALBERT NER (local export) | No | WIP | -- |

In the Rust backend factory, `gliner` is a smart-default alias. Under `--features onnx` it
resolves to `anno::GLiNEROnnx`; under `--features candle` only (no
`onnx`) it falls back to `anno::GLiNERCandle`. Pick `gliner` when you
want GLiNER and don't mind which backend serves it. Pick `gliner_onnx`
or `gliner_candle` explicitly to select a runtime. The extraction CLI exposes
`--model gliner` with `onnx`. [CLI selectors](../crates/anno-cli/src/cli/parser.rs)

For contact PII, provide the labels and threshold when selecting PII Edge:

```sh
anno extract --model gliner-pii --extract-types 'email address,phone number' \
  --threshold 0.3 --text 'Email jane@example.org or call +1 415 555 0199.'
```

The checkpoint scores the supplied schema. Without `--extract-types`, the
extractor uses Anno's general GLiNER labels, which omit email and phone.

#### Selecting NER checkpoints

For a prepared GLiNER v1 shared-encoder export, set `GLINER_MODEL_DIR` to the
directory containing `tokenizer.json`, `gliner_config.json` and the ONNX graph.
The CLI checks this directory for explicit GLiNER extraction and when it
reaches GLiNER during automatic custom-label selection. The stock layered
extractor uses its own compiled checkpoint IDs.

```sh
hf download onnx-community/gliner_small-v2.1 \
    --revision 8142fb00740ccea973e64b1272949ff48653df5e --local-dir ./models/gliner-small \
    --include gliner_config.json tokenizer.json onnx/model.onnx
ANNO_NO_DOWNLOADS=1 GLINER_MODEL_DIR=./models/gliner-small \
    anno extract --model gliner --extract-types person,location 'Marie Curie worked in Paris.'
```

`anno extract --model bert-onnx` accepts `BERT_ONNX_MODEL_PATH` as a local
ONNX export directory or a Hub model ID. For fixed CoNLL labels, available
exports include `protectai/bert-large-NER-onnx` and
`onnx-community/modernbert-ner-conll2003-ONNX`. For a reproducible run,
pass a downloaded revision's directory. JSON and JSONL extraction provenance
records the explicit path or Hub ID in `checkpoint`; file contents can
change independently of that selector. The loader reads `tokenizer.json`
and the BIO label mapping in `config.json`.

For checkpoints trained on the first subpiece of each whitespace-delimited
word, set `ANNO_BERT_AGGREGATION=first-whitespace`. Anno passes the source
words to the tokenizer and applies the first piece's BIO tag to its whole
word, including punctuation. Offsets count Unicode characters in the original
text. Long inputs use complete-word windows, and a BIO span can cross a window
boundary. A single word that exceeds the model window produces an error.
The policy appears in the model version in extraction JSON provenance.
The default is `native`. When a BIO run covers only part of a tokenizer word,
this policy can extend it across adjacent alphanumeric pieces with the same
word ID. If several runs produce the same start, end and type, the reader
returns one entity with the strongest confidence among them. Pieces that
support different types can still yield competing candidates on the same span.

Rust callers can select the policy per instance using
`BertNEROnnx::with_config(path, config)?.with_aggregation(BertAggregation::FirstWhitespace)`.
Both types are in `anno::backends::onnx`.

`anno extract --model nuner` accepts `NUNER_MODEL_PATH` with either input
form, including when `--extract-types` supplies the labels. NuNER Zero
merges adjacent width-one predictions of the same type. The export
`onnx-community/NuNER_Zero-span` uses a trained 12-word span head and
scores multiword candidates directly. Include `gliner_config.json` with
local exports so the loader constructs the trained grid width.

```sh
NUNER_MODEL_PATH=onnx-community/NuNER_Zero-span anno extract --model nuner \
    --extract-types person,location 'Marie Curie worked in Paris.'
BERT_ONNX_MODEL_PATH=onnx-community/modernbert-ner-conll2003-ONNX \
    anno extract --model bert-onnx 'Marie Curie worked in Paris.'
```

NuNER Zero-4k uses Longformer. In the standard GLiNER 0.2.30 export the
first query projection matched PyTorch, but its first sliding attention window
already differed. The TorchScript ONNX conversion flattened the projected heads
before applying their original storage strides. Anno's exporter gathers query,
key and value windows by logical token position and verifies every FP32 logit
against unmodified PyTorch before installing the graph. Inputs of 14, 20,
512, 895 and 4096 tokens matched every threshold decision, with a maximum
absolute logit difference of 0.000299 on CPU. The source checkpoint revision is
`7a7cd8d65af2572c297054dbaf8f25c0d46da55d`.

```sh
uv run scripts/export_nuner_to_onnx.py --model numind/NuNER_Zero-4k --output /tmp/nuner-4k
NUNER_MODEL_PATH=/tmp/nuner-4k anno extract --model nuner \
    --extract-types person,location 'Marie Curie worked in Paris.'
uv run scripts/export_nuner_to_onnx.py --model numind/NuNER_Zero-4k --output /tmp/nuner-4k --verify-only
```

Dynamic unsigned INT8 reduced the graph from 1.52 GB to 407 MB with ONNX
Runtime 1.32.0 on CPU. At threshold 0.5 it retained all seven positive FP32
word-label decisions across the five fixtures and added one. On the 4096-token
input, the score for “Paris” as a location went from 0.425 to 0.519. The largest
absolute probability change was 0.108. The comparison measures agreement with
FP32. These fixtures have no gold accuracy labels. The exporter currently
releases FP32. [Per-case counts and artifact hashes](eval/nuner-4k-quantization.json)

Run the comparison against a verified FP32 export.

```sh
uv run scripts/qa/check_nuner_4k_quantization.py /tmp/nuner-4k/model.onnx /tmp/nuner-4k-u8.onnx --quantize
```

In the evaluation backend factory, select `nuner_4k` with
`NUNER_4K_MODEL_PATH=/tmp/nuner-4k`. The pinned PyTorch
adapter emits half-open character offsets and merges adjacent same-label
words according to the checkpoint convention. Merged predictions omit
confidence because the checkpoint only scores individual words.

```sh
uv run scripts/nuner_4k_import.py letter.txt person location > mentions.jsonl
anno dataset import --format jsonl --input mentions.jsonl --source-text letter.txt --output imported.jsonl
```

#### GLiNER Bi checkpoints

Use a CLI built with `onnx-local` or `onnx` and select `gliner-poly` explicitly
for zero-shot span extraction. Its four v2
checkpoints pair an Ettin text encoder with a separate label encoder. Large v2
is the default source for this backend and its exporter. Each source needs a
prepared ONNX export. The table links the exact model and tokenizer revisions.

| Size | GLiNER Bi model | Label tokenizer | CrossNER FP32 micro F1 | CrossNER INT8 micro F1 |
|---|---|---|---:|---:|
| Edge | [gliner-bi-edge-v2.0](https://huggingface.co/knowledgator/gliner-bi-edge-v2.0/tree/3a401e4902d93df04971c795fb1f42f37801aced) | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | 51.71% | 48.26% |
| Small | [gliner-bi-small-v2.0](https://huggingface.co/knowledgator/gliner-bi-small-v2.0/tree/3d74c1bf459b8b1c0be1ecbddd679416ce005418) | [sentence-transformers/all-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/tree/a50ef00143b4d5391434df20ae11632588ac25be) | 53.87% | 52.50% |
| Base | [gliner-bi-base-v2.0](https://huggingface.co/knowledgator/gliner-bi-base-v2.0/tree/3fdae58db008a8b4e0a803a920ce9bf6566aceed) | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | 54.42% | 53.38% |
| Large | [gliner-bi-large-v2.0](https://huggingface.co/knowledgator/gliner-bi-large-v2.0/tree/71eec1d5fe57684cd6669ad8a1e1e3e7401a9a55) | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a) | 56.61% | 56.04% |

All eight exports used a width-12 grid at threshold 0.5 on the same 20 English
music and 20 politics sentences, with 278 annotated mentions. Each domain used
its full fixed label set. Exact span and type determined each match. Large FP32
recovered 167 mentions in 312 predictions. Large INT8 recovered 153 in 268.
[CrossNER counts and fingerprints](eval/gliner-bi-crossner.json) · [Enrollment and replay](eval/ner-defaults-panel.md)

To prepare Edge, stage its publisher files and label tokenizer together.

```sh
variant=edge
hf download knowledgator/gliner-bi-edge-v2.0 \
    --revision 3a401e4902d93df04971c795fb1f42f37801aced --local-dir /tmp/gliner-bi-edge-source
hf download sentence-transformers/all-MiniLM-L6-v2 \
    --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
    --local-dir /tmp/gliner-bi-edge-source/labels_tokenizer \
    --include config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt
```

For Small, Base or Large, set `variant` to `small`, `base` or `large` and use
the manifest-based preparation command. It verifies every staged file against
the model and label tokenizer hashes.

```sh
variant=small
uv run --python 3.12 --with huggingface_hub scripts/qa/gliner_bi_large/replay.py \
    --variant "$variant" prepare "/tmp/gliner-bi-$variant-source" --fetch
```

With either source prepared, export the split FP32 graphs and extract the two
requested labels. The manual exporter writes `model.onnx` for text scoring and
`label_encoder.onnx` for label embeddings. Add `--quantize` during export to
select INT8 in its inventory. Separate output directories keep both precisions
available at once.

```sh
export GLINER_POLY_MODEL_PATH="/tmp/gliner-bi-$variant"
HF_HUB_OFFLINE=1 uv run --with 'gliner==0.2.30' --with 'transformers==5.22.2' \
    scripts/export_gliner_poly_onnx.py --model "/tmp/gliner-bi-$variant-source" \
    --output "$GLINER_POLY_MODEL_PATH" --strategy manual --max-width 12
ANNO_NO_DOWNLOADS=1 anno extract --model gliner-poly --extract-types person,location \
    --text 'Marie Curie worked in Paris.'
```

The verified Edge FP32 export returned `Marie Curie` (PER, 0–11) and `Paris`
(LOC, 22–27). Both offsets are half-open character ranges. In Rust, load a
prepared directory with `GLiNERPoly::from_dir` and call `extract` on the same
model for each document. The native backend is enabled by `onnx-local` or
`onnx`. Python's ONNX-enabled `anno_py.Extractor` accepts `backend="gliner-poly"`,
a prepared directory as `model`, and the requested `labels` and `threshold`.
[Rust API](../crates/anno/src/backends/gliner_poly/inference.rs) · [Python API](../crates/anno-py/README.md)

A loaded split model reuses its latest ordered label schema across calls. It
retains up to 4 MiB for the labels and embeddings. On a shared AMD EPYC 9V45
CPU with one ONNX Runtime intra-op thread, the FP32 Edge export above took
5.8–6.1 ms median to extract the same sentence with eight unchanged labels.
Alternating the eight labels between forward and reverse order required a
fresh label-encoder pass and took 1.37–1.95 s median. This export pads each
label to 512 tokens. The replay measures two blocks of 30 warm calls per
condition in one process and checks that cached and recomputed scores agree.

```sh
GLINER_POLY_MODEL_PATH=/tmp/gliner-bi-edge cargo test --locked -p anno \
    --no-default-features --features onnx-local --lib time_edge_split_label_reuse \
    -- --ignored --nocapture
```

A separate Edge FP32 run on WikiGold sampled 100 sentences with seed 42.
At threshold 0.5, 143 of 191 predictions matched one of 224 reference
entities by span and type (74.9% precision, 63.8% recall, 68.9% micro F1).
To replay with the native evaluator, run
`bash scripts/qa/bench_gliner_edge.sh NEW_OUTPUT_DIRECTORY` from the checkout.
The runner pins the model revision and corpus bytes. The historical receipt
does not identify a separate label-tokenizer revision. [WikiGold receipt](eval/gliner-edge-wikigold.json)

#### Span-width exports (`max_width`)

For span-scoring exports, `max_width` is the maximum number of source words
in one candidate. The Bi decoder reads the span grid as
`[1, words, max_width, classes]`. The shared-encoder GLiNER decoder also
accepts flattened span grids. A width-one span head scores individual words.
Returning a multiword mention from those predictions requires a merging rule,
as in NuNER Zero.

For a checkpoint trained at width 12, keep that width in the export. The default
`onnx-community/gliner_small-v2.1` export satisfies this (its
`gliner_config.json` records `max_width: 12`). Check any other model
width-12 export before benchmarking:

```sh
python3 - "$GLINER_POLY_MODEL_PATH/gliner_config.json" <<'PY'
import json, pathlib, sys
width = json.loads(pathlib.Path(sys.argv[1]).read_text()).get("max_width")
sys.exit(0 if width == 12 else f"expected max_width=12, got {width}")
PY
```

The [GLiNER Bi recipe](#gliner-bi-checkpoints) exports each size with `--max-width 12`.

The hosted FP32 replay regenerated both Large graphs offline. It found “Marie Curie” and “Paris” with person and location labels, then returned only “Paris” with the location label. [Hosted result](https://github.com/arclabs561/anno/actions/runs/46211778111/job/141186882490)

On Bi Edge, the INT8 export reproduced both spans with different confidence scores. With `--quantize`, the export inventory selects `model_quantized.onnx` and
`label_encoder_quantized.onnx` for local inference. Anno reports the loaded
precision in the model version. Export again without the flag to select FP32 in
the same directory. Refreshing an existing inventory with `--inventory-only`
preserves its precision. Both modes use `GLINER_POLY_MODEL_PATH` to select the export.

`--strategy manual` is required for a specific width: the GLiNER library's
`export_to_onnx` path takes no width override. The script now rejects an
export whose `gliner_config.json` records a width below the requested
`--max-width`, and the decoder logs a warning when it sees a one-word span
grid. A narrow graph cannot be widened at load time; rebuild the export.
`gliner2_fastino` is separate: its eight-graph pipeline bakes
`MAX_WIDTH = 8` into the export (see `gliner2_fastino/pipeline.rs`), and its
decoder is consistent with that value.

### Neural: Candle (feature `candle`)

| Backend | Architecture | Zero-shot | Status | Default model |
|---------|--------------|-----------|--------|---------------|
| `gliner_candle` | GLiNER uni-encoder span model via Candle (pure Rust) | Yes | experimental | `urchade/gliner_small-v2.1` |
| `gliner_bi_candle` | GLiNER bi-encoder span model via Candle (pure Rust) | Yes | experimental | `knowledgator/gliner-bi-edge-v2.0` |
| `candle_ner` | BERT NER via Candle | No | beta | `dslim/bert-base-NER` |

`GLiNERCandle` implements the `gliner` 0.2.x uni-encoder span model
(`span_mode: markerV0`): labels and words share one
`<<ENT>> label … <<SEP>> words` prompt through a DeBERTa-v3 encoder,
followed by the projection, BiLSTM, span layer and label dot-product
scoring of the Python model. Words are split with GLiNER's regex, and
entities carry character offsets. On `urchade/gliner_small-v2.1` and a
209-character passage, it returns the same five entities as the FP32
`onnx-community/gliner_small-v2.1` graph in ONNX Runtime. Natively, scores
agree to within 1e-4 with F32 weights and 4e-4 with F16 weights; in
Chromium through `wasm32-unknown-unknown` they agree to the three decimals
checked. The parity
test is `crates/anno/tests/integration/gliner_candle_parity.rs`; it runs
when the checkpoint is cached or `GLINER_CANDLE_MODEL_DIR` is set. Other
GLiNER v2.x DeBERTa checkpoints use the same layout but have not been
checked. Bi-encoder, token-level and ModernBERT GLiNER checkpoints are
rejected at load time; bi-encoder checkpoints load in
[`GLiNERBiCandle`](#gliner-bi-on-candle).

`GLiNERCandle::from_assets` accepts `gliner_config.json`, tokenizer JSON
and safetensors bytes without downloading files or spawning Python. The
encoder configuration comes from a nested `encoder_config` or from the
DeBERTa-v3 defaults and the tensor shapes;
`from_assets_with_encoder_config` takes an explicit Hugging Face
`config.json`. F16 and BF16 weights stay in that type in memory and are
cast to F32 per layer, so an F16 file needs about half the memory of an
F32 one at a small speed cost. Native `from_pretrained` memory-maps
`model.safetensors`, or reads `pytorch_model.bin` with Candle's pickle
reader, and takes `tokenizer.json` from `onnx-community/<name>` when the
checkpoint repository has none. The DeBERTa encoder processes one
unpadded sequence and builds no attention mask, so it does not reach the
Candle CPU masking path described for GLiNER2 below. Input longer than
the checkpoint's `max_len` (384 words) is processed in consecutive
windows; a mention crossing a window boundary is not found.

Measured on one passage (209 characters, 4 labels) with
`urchade/gliner_small-v2.1`, on a 4-core x86-64 Linux container:

| Runtime | Weights | Load | Per passage | Memory |
|---------|---------|------|-------------|--------|
| Native release, CPU | F32 safetensors | 0.9 s | 150–190 ms | -- |
| Native release, CPU | F16 safetensors | 0.6 s | 230–330 ms | -- |
| Chromium, wasm32 + simd128 | F16 safetensors | 0.6–0.7 s | 0.8–1.1 s | 593 MB wasm memory, 1.0–1.3 GB renderer RSS |
| Chromium, wasm32 + simd128 | F32 safetensors | 1.1 s | 0.65–0.9 s | 1.18 GB wasm memory, 2.7 GB renderer RSS |

The Candle target build excludes native network and filesystem model
constructors:

```sh
rustup target add wasm32-unknown-unknown
cargo build -p anno --target wasm32-unknown-unknown --no-default-features --features candle
```

Use Cargo and rustc from the toolchain where the target is installed. Anno
ships no JavaScript binding; the browser numbers above come from a small
`wasm-bindgen` wrapper around `GLiNERCandle::from_assets` and `extract`.

#### GLiNER Bi on Candle

`GLiNERBiCandle` implements the `gliner` 0.2.x `BiEncoderSpanModel`
(`span_mode: markerV0`) used by the [GLiNER Bi v2
checkpoints](#gliner-bi-checkpoints): passage words go through a ModernBERT
(Ettin) text encoder, and each label goes separately through a BERT label
encoder and is mean-pooled over its tokens. The span layer, label projection,
word splitting, greedy decoding and character offsets are those of
`GLiNERCandle`. The checkpoints also store LSTM weights; `gliner` 0.2.30 does
not apply them in this model class, and neither does this backend. It needs
only the `candle` feature.

Label embeddings do not depend on the passage. `encode_labels` computes them
once and `extract_with_label_embeddings` reuses them; `extract` also keeps the
most recent label list encoded, so repeated calls with unchanged labels skip
the label encoder.

```rust,ignore
use anno::backends::gliner_bi_candle::GLiNERBiCandle;

let model = GLiNERBiCandle::from_pretrained(anno::models::GLINER_BI_CANDLE)?;
let labels = model.encode_labels(&["person", "vessel", "place", "organization"])?;
let entities = model.extract_with_label_embeddings(text, &labels, 0.5)?;
```

`from_pretrained` reads `gliner_config.json`, `tokenizer.json` and
`pytorch_model.bin` (Candle's pickle reader, no Python) or `model.safetensors`,
and the label tokenizer from the repository named by `labels_encoder` in the
config. For Edge, both repositories are fetched at the revisions in the table
above. `GLiNERBiCandle::from_assets` takes the same config, both tokenizers
and one safetensors file (F32, F16 or BF16) as bytes; the encoder
configurations come from the config's nested `encoder_config` and
`labels_encoder_config`, and `from_assets_with_encoder_configs` accepts
explicit `config.json` files instead. The Hub's Xet transfer host was not
reachable from the container used for these checks; `pytorch_model.bin` was
fetched from the `resolve` URL and placed in the Hub cache by hand.

Only Edge has been checked. On the passage used for `GLiNERCandle`, with the
labels person, vessel, place and organization, it returns Iona Vale (person,
0.6206), Petrel (vessel, 0.6978), Low Bell (place, 0.5347), Brackwater Packet
Company (organization, 0.7018) and Kestrel (vessel, 0.6526), as does an FP32
ONNX graph of the same checkpoint with the label encoder inside
([`kucukkanat/gliner-bi-edge-v2.0-onnx`](https://huggingface.co/kucukkanat/gliner-bi-edge-v2.0-onnx/tree/9778be9bb5bd1e92fc5eac10e42fe15d4c638020),
not this repository's exporter, which needs PyTorch) in ONNX Runtime with
`gliner` 0.2.30 preprocessing. Over every span and label of that passage, of
the four texts in that repository's `reference.json` and of a 308-word text
that exercises the local-attention window, span probabilities differ from the
graph by at most 2.5e-6 with F32 weights and 5e-4 with F16 weights. The parity
test is `crates/anno/tests/integration/gliner_bi_candle_parity.rs`; it runs
when the checkpoint is cached or `GLINER_BI_CANDLE_MODEL_DIR` is set. Small,
Base and Large use the same classes with larger encoders and have not been
run. Input longer than `max_len` (2048 words for Edge) is processed in
consecutive windows.

Measured on the same 209-character passage and four labels, in the same
4-core x86-64 Linux container and session as the `GLiNERCandle` rows
re-measured alongside it. "Labels" is one `encode_labels` call; "per passage"
reuses encoded labels.

| Model | Runtime | Weights | Load | Labels | Per passage | Memory |
|-------|---------|---------|------|--------|-------------|--------|
| Bi Edge | Native release, CPU | F32 safetensors (243 MB) | 0.32–0.41 s | 17–22 ms | 32–58 ms | -- |
| Bi Edge | Native release, CPU | F16 safetensors (122 MB) | 0.20–0.23 s | 28–34 ms | 56–70 ms | -- |
| Bi Edge | Chromium, wasm32 + simd128 | F16 safetensors | 0.23–0.25 s | 90–96 ms | first 0.26–0.40 s, then 0.18–0.32 s | 238 MB wasm memory, 0.50 GB renderer RSS |
| Bi Edge | Chromium, wasm32 + simd128 | F32 safetensors | 0.35–0.40 s | 49 ms | first 0.25–0.40 s, then 0.14–0.31 s | 470 MB wasm memory, 0.85 GB renderer RSS |
| gliner_small-v2.1 | Native release, CPU | F16 safetensors | 0.49–0.55 s | -- | 0.21–0.32 s | -- |
| gliner_small-v2.1 | Chromium, wasm32 + simd128 | F16 safetensors (305 MB) | 0.57–0.65 s | -- | 0.88–1.06 s | 593 MB wasm memory, 1.0 GB renderer RSS |

The F16 file is converted from the published F32 weights; F16 halves memory
and load time at a small speed cost. In the browser, a call to `extract` with
a changed label list took 0.19–0.31 s, including encoding the labels. The two
models are different checkpoints with different label behaviour; these
numbers compare cost, not accuracy.

### ONNX execution providers

`create_onnx_session_with_provider` accepts an explicit `OnnxExecutionProvider`
and overrides the older CUDA/CoreML preference flags in `OnnxSessionConfig`.
CUDA, CoreML, DirectML, and ROCm require `onnx-cuda`, `onnx-coreml`,
`onnx-directml`, and `onnx-rocm`, respectively. An unavailable requested
provider returns an error. Successful registration still permits CPU
execution of unsupported graph nodes; it does not prove full GPU placement.

The `onnx_cuda_smoke` and `onnx_coreml_smoke` examples accept an optional
local ONNX path to verify registration without a download. CUDA and DirectML
runtime validation requires the corresponding hardware and drivers.

DirectML sessions disable memory patterns and use sequential execution, as
required by the [DirectML provider](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html).
The DirectML registration fallback workflow loads a pinned Windows CPU runtime,
checks 81 known logits from a synthetic ONNX fixture, then requests DirectML
through the same Anno API. The job fails if that request silently returns a CPU
session. Each run retains its runtime build, file hashes and registration result.
For a Windows host with a DX12 GPU, point `ORT_DYLIB_PATH` at the DLL from
[ONNX Runtime DirectML 1.24.4](https://pypi.org/project/onnxruntime-directml/1.24.4/#files)
and use a local BERT NER export containing `model.onnx`,
`tokenizer.json`, and `config.json`.

```powershell
cargo run --locked --release -p anno --no-default-features --features onnx-directml,ort/load-dynamic --example onnx_bert_provider_probe -- C:\models\bert C:\receipts\directml
```

The probe uses Anno’s session factory for CPU and DirectML. It saves both raw
profiles and a receipt with the artifact hashes, node assignments, argmax
agreement and maximum absolute logit difference. A passing receipt requires
at least one DirectML node and agreement within `1e-4` for the fixed example.
Record the DX12 adapter, driver, Anno commit and command alongside the receipt
to identify the hardware that executed the graph. The [hosted CPU control](../.github/workflows/directml-fallback.yml)
also records runner adapter inventory and verifies that profiling captured inference.

On Windows with Cargo 1.100, set `__CARGO_TEMPORARY_BUILD_DIR_NEW_LAYOUT_OPT_OUT=1`
for the DirectML build. The pinned `ort-sys` 2.0.0-rc.12 copies `DirectML.dll`
using Cargo’s previous build directory layout. See [upstream issue #619](https://github.com/pykeio/ort/issues/619).

The `onnx-rocm` feature is a legacy binding, not a supported AMD runtime path
with the current dependency: `ort` targets ONNX Runtime 1.24, while the
[ROCm provider was removed in 1.23](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html).
The selected Linux x86-64 stack for AMD hardware testing is ONNX Runtime
1.29.0, AMD's `onnxruntime-ep-migraphx==1.0.0+rocm10.2.0` plugin and
`migraphx-libs==2.19.0+rocm10.2.0` with ROCm 10.2. Anno's pinned Rust
binding, `ort` 2.0.0-rc.12, loaded that runtime, discovered the CPU device,
selected it with `SessionBuilder::with_devices` and returned all 81 expected
fixture logits. AMD requires separate EP registration. Its plugin exports
`CreateEpFactories` and depends on `libmigraphx_c.so.3` and `libamdhip64.so.7`.
On a supported host, register `libmigraphx-ep.so` with
`Environment::register_ep_library("MIGraphXExecutionProvider", path)`, then
select a discovered GPU with that EP in `SessionBuilder::with_devices`.
This is the candidate for device testing. Anno’s public provider enum still
uses the legacy ROCm EP and GPU placement remains open.
[AMD installation and supported devices](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html) · [Pinned Rust registration API](https://github.com/pykeio/ort/blob/v2.0.0-rc.12/src/environment.rs#L179) · [Package digests and hardware acceptance](https://github.com/arclabs561/anno/issues/19)

For a cached BERT graph, `onnx_bert_cuda_provider_probe` retains CPU/CUDA
profiles, artifact hashes, label agreement, and the strict logit comparison.
Run a matched TF32 pair on Linux/CUDA with separate receipt directories:

```sh
cargo run -p anno --release --example onnx_bert_cuda_provider_probe --features onnx,onnx-cuda -- /model-dir /receipts/tf32-on --tf32=true
cargo run -p anno --release --example onnx_bert_cuda_provider_probe --features onnx,onnx-cuda -- /model-dir /receipts/tf32-off --tf32=false
```

The model directory must contain `model.onnx`, `tokenizer.json`, and
`config.json`. The probe's `cuda_tf32` receipt field records the explicit
choice; omitting the option leaves the runtime default unchanged and records
`null`. The tolerance stays `1e-4` in both runs. Tolerance, label-agreement,
or placement failures return a nonzero exit after saving the receipt and
profiles. Invalid logits in the initial comparison (empty, mismatched, or
non-finite) terminate with an error before producing a receipt. Warm and
timed iterations measure latency; they do not repeat the comparison.
Results cover the fixed probe input,
not general model quality or throughput. These are diagnostic options, not
changes to the library's provider defaults.

### Fastino GLiNER2.5

With the `gliner2-fastino` feature, `anno extract --model gliner25` loads the
local FP32 multilingual boundary export from `GLINER25_MODEL_DIR`. The
directory may contain `fp32_25/` or be that directory. Keep ONNX external
data files beside their graphs. The [reference export](https://huggingface.co/jugaadsrl/gliner2.5-multi-v1-onnx/tree/3de2c11f55853b7919f985a59bfc8df27b5ec991/fp32_25)
uses first-token pooling, per-label abstention, and flat weighted interval
selection. The schema prompt and text share the 512-token encoder window.
Oversized inputs return an error.

```bash
GLINER25_MODEL_DIR=/models/gliner25 anno extract --model gliner25 \
  --text 'Éva works for Acme.' --extract-types person,organization
```

For a typed relation graph, `anno joint` uses the upstream Python
`gliner2[local]==2.2.0` runtime with a local PyTorch boundary checkpoint.
The schema uses the upstream JointSchema JSON format, including relation
endpoint types, optional cardinality limits, symmetry, inverses and acyclicity.

```json
{"entities":["person","organization"],"relations":{"works_for":{"head":"person","tail":"organization"}}}
```

```bash
anno joint --python .venv/bin/python --checkpoint /models/gliner2.5-small-v1 \
  --schema schema.json --text 'Éva works for Acme.'
```

Omit `--text` to stream `{"doc_id":"…","text":"…"}` records on stdin. Each
output preserves the result-local entity IDs, character offsets, directed
edges, feasibility and any upstream derived-edge or rescued-mention flags.
For a long document, the worker scores overlapping word windows sized to fit
the encoder with the schema prompt. `--window-words` sets a ceiling (default
384) and `--overlap-words` sets the desired overlap (default up to 64).
`scored_windows` records the actual half-open character ranges. Each candidate
keeps its source position and label. For identical mention or typed edge
candidates in overlapping windows, the higher logit wins. One upstream beam
decode applies endpoint cardinality, symmetry, inverses and acyclicity across
the complete candidate graph. Its default candidate budgets grow with the
number of windows. Explicit schema constraints apply across the document.

An edge can be selected only from a scored window or derived under schema
rules from such an edge. Two endpoints that never share a window have no
direct model score. Endpoints identify mentions by occurrence. A coreference
resolver can subsequently link those mentions into tracks. With the Python
provider installed, run `python crates/anno-cli/tests/test_gliner25_window_candidates.py`
to exercise cross-window graph constraints without downloading a checkpoint.
[Upstream JointIE schema and decoder](https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/15-joint_ie.md)

### Neural: Fastino GLiNER2 (feature `gliner2-fastino`)

`GLiNER2Fastino` is available behind the `gliner2-fastino` feature. Its
optional Candle implementation is behind `gliner2-fastino-candle`; see
[the feature-gating contract](CONTRACT.md) for the supported feature surface.
The ONNX evaluator uses the pinned `jugaadsrl/gliner2-multi-v1-onnx`
snapshot `4241d7c66b648e618c89c150bf4cf418d2f83159`; it requires about
1.25 GB for the selected `fp32_v2` files on first use.

Use this ONNX backend for CPU inference with the multilingual GLiNER2
checkpoint. Candle 0.11.1's CPU kernel takes a mutable slice of
uninitialized values when DeBERTa broadcasts the scalar attention-mask
fill. The Candle loader rejects CPU devices before loading weights. Enable
`gliner2-fastino-candle-cuda` or `gliner2-fastino-candle-metal` to load
the Candle backend on an accelerator. The ONNX export runs the attention operation in ONNX Runtime. For
a LoRA adapter, this route requires an ONNX export with the adapter merged.
[Dependency review](https://github.com/arclabs561/anno/pull/168)

The optional GLiNER2.5 Multi Python importer uses Fastino's boundary decoder. It
extracts caller-supplied labels from one UTF-8 document and writes character
spans for `anno dataset import --format jsonl`. The example defaults to a
confidence threshold of 0.50 and accepts `--threshold`.
[Import example](../scripts/gliner25_import.py) · [Pinned checkpoint](https://huggingface.co/fastino/gliner2.5-multi-v1/tree/7b005274e82da37dcf1f5fd9d6a2ef413c6a004c)

Calibrate each checkpoint on separate documents using the intended labels and
the number of false suggestions the application can absorb. On 119 held-out
Dutch CoNLL-2002 articles, the two upstream Python checkpoints scored about
0.42 exact-span F1 at 0.50. At thresholds chosen for development F1, the older
Multi model (0.95) returned 203 correct and 62 extra mentions. GLiNER2.5
(0.90) returned 204 correct and 201 extra. On a separate English WikiGold
panel, F1 moved from 0.723 to 0.741, with a paired 95% interval for the
difference of −0.040 to +0.073. A target-domain comparison at an agreed
recall floor or suggestion budget gives a firmer basis for choosing a model.
[Thresholds, pinned datasets and per-label results](https://github.com/arclabs561/anno/pull/219)

### Features not validated in CI

CI compile-checks the hardware-gated features a GitHub-hosted runner can build:
`onnx-coreml`, `gliner2-fastino-coreml`, `gliner2-fastino-candle-metal`,
`onnx-cuda`, `onnx-rocm`, and `gliner2-fastino-cuda` (the `test-metal` job in
`.github/workflows/ci.yml`). They are checked on macOS because all six were
verified to compile there when the checks were added. A green check means the
gated code and its dependency features build; it does not mean a provider
registers, places nodes on a GPU, or produces CPU-matching logits. `onnx-rocm`
deserves a second caveat: see the legacy-binding note above.

Unvalidated features: not compiled or exercised by CI at all.

| Feature | Why CI does not validate it |
|---------|-----------------------------|
| `gliner2-fastino-candle-cuda` | `cudarc`'s build script runs `nvcc --version`, so the build requires a CUDA toolkit. Hosted runners ship none; installing one would add a multi-GB toolchain to the PR path. A local `cargo check --features gliner2-fastino-candle-cuda` fails the same way. |

Do not read a compile check, a declared feature, or a listed backend as runtime
coverage. Provider behaviour needs evidence from the host you intend to run on;
use `onnx_cuda_smoke`, `onnx_coreml_smoke`, and the provider probes for that.

### Neural: LLM (feature `llm`)

| Backend | Architecture | Zero-shot | Status | Default model |
|---------|--------------|-----------|--------|---------------|
| `universal_ner` | LLM-backed zero-shot (OpenRouter/Anthropic/Groq/Gemini/Ollama) | Yes | beta | Provider-specific, e.g. `google/gemini-2.5-flash-lite` on OpenRouter |

Select a chat-completions endpoint for the CLI or evaluation with
`ANNO_LLM_ENDPOINT` (the full request URL) and `ANNO_LLM_MODEL` (the model ID
accepted by that endpoint). Without a model ID Anno uses the native provider
default, or the literal model ID `default` for a custom URL. The optional `ANNO_LLM_API_KEY` is scoped to this
explicit route. With a custom endpoint, leaving the key unset sends an
unauthenticated request. An explicitly configured Rust `LlmConfig` takes
precedence over these three variables. Without an endpoint override Anno uses
its existing provider discovery.

Direct Gemini defaults to `gemini-2.5-flash-lite`. Google limits access to
2.5 models to prior users. For a new project, select the direct Gemini endpoint
and set `ANNO_LLM_MODEL` to a model enabled for that project.
[Google API model availability](https://ai.google.dev/gemini-api/docs/deprecations)

#### Test UniversalNER with Codex CLI

Run `just test-llm-codex` with Python 3, Cargo and Codex CLI on your PATH.
The check runs `anno extract` on “Ada left.” It explicitly selects a temporary
loopback endpoint while a second listener stands in for ambient Ollama. The
selected server checks its model and bearer credential and forwards the prompt to
`codex exec`. A second loopback listener supplies a deterministic Responses
fixture. The check requires the person span at character offsets 0..3 and one
request at each hop, with zero requests to the ambient listener. It exercises the CLI protocol and the Anno parser.

Use `just test-llm-codex-live` to send that synthetic prompt to the model
configured for Codex. This uses the CLI's own authentication and can consume
provider quota. Both modes start in a temporary directory and close the listeners
when the test ends. With a prebuilt `anno` binary that includes the `llm`
feature, run `python3 scripts/verification/check_codex_llm.py --anno /path/to/anno`.
The deterministic path was exercised with Codex CLI 0.172.0-alpha.2.

### Classical (no feature gate)

A linear-chain conditional random field (CRF) combines token scores from features or a neural encoder with transition scores between adjacent labels.

| Backend | Method | Status | Notes |
|---------|--------|--------|-------|
| `crf` | Linear-chain CRF | stable | English WikiANN weights in default builds or a fitted JSON checkpoint |
| `hmm` | Hidden Markov Model | stable | Historical baseline; optional bundled trained params |
| `heuristic_crf` | Fixed feature and transition scores | deprecated | CLI `--model heuristic-crf` reproduces the legacy scorer |
| `ensemble` | Weighted voting across backends | beta | Combines multiple backend outputs |

Use `crf` and `hmm` for teaching and reproducible baselines. Anno’s model-development work prioritizes neural NER through native inference. The explicit `stacked` backend composes its own available layers. A BERT ONNX token classifier runs through `bert-onnx`. [CRF inference](../crates/anno/src/backends/crf/mod.rs) · [Stack selection](../crates/anno/src/backends/stacked/mod.rs)

**Status**:

- Native HMM builds with `bundled-hmm-params` read verified parameters from the Hub cache. Enable `hub-downloads` to fetch the pinned release on first use. If loading fails, HMM logs a warning and uses its heuristic parameters.
- CRF checks `ANNO_CRF_MODEL_PATH` first. The default native build fetches the pinned English checkpoint on first use. Rust callers can use `CrfNER::from_env()?` for the same override precedence or `CrfNER::from_hub()?` to select the verified Hub table directly. CRF returns an error when its selected checkpoint is unavailable.
- Both readers pin the [Anno classical NER release](https://huggingface.co/arclabs561/anno-classical-ner/tree/d0432ebd218a5e1434f40a2d8903ae207729122a) and verify SHA-256 when loading Hub files. Use `ANNO_NO_DOWNLOADS=1` to restrict them to the local cache.
- Training script: `uv run scripts/train_crf_weights.py`
  - Default training data: WikiANN (PAN-X) via `unimelb-nlp/wikiann` (config `en`)
  - License note: the packaged dataset’s license is discussed in `https://huggingface.co/datasets/unimelb-nlp/wikiann/discussions/6`
  - CoNLL-2003 note: CoNLL-2003’s English text is derived from Reuters/RCV1 and is commonly treated as redistribution-restricted; the CoNLL site notes it “only make[s] available the annotations” and requires separate Reuters corpus access: `http://www.clips.uantwerpen.be/conll2003/ner/`

- Training script (HMM params): `uv run scripts/train_hmm_params.py`
  - Output: `.generated/classical/hmm_params.json` (priors + transitions + compact emission backoff; no word-identity emissions)
  - Default behavior (when `bundled-hmm-params` is enabled): `HmmNER::new()` uses the verified Hub parameters for a real end-to-end baseline.
    - You can disable bundled dynamics via `HmmConfig { use_bundled_dynamics: false, ..Default::default() }` (or `ANNO_HMM_NO_BUNDLED_DYNAMICS=1`).

#### Fit and use a CRF checkpoint

From the source checkout, fit a small model on English WikiANN, export its JSON, and load it through the CLI. The sentence limits keep this example short. The fitter also supports other Hugging Face datasets with labeled BIO tokens. [WikiANN dataset and license discussion](https://huggingface.co/datasets/unimelb-nlp/wikiann/discussions/6)

```sh
uv run scripts/train_crf_weights.py --checkpoint-format anno-crf-v2 --tokenization whitespace \
  --max-train-sents 256 --max-test-sents 64
ANNO_CRF_MODEL_PATH="$PWD/.generated/crf_checkpoint.json" \
  anno extract --model crf --format json --text "New York"
```

The exported `anno-crf-v2` JSON contains the fitted weights, ordered BIO labels and tokenizer policy. Rust callers can load it with `CrfNER::with_weights(path)`. The other supported policies, `word_punct` and `word_punct_han`, require adding `--with regex==2024.11.6` to `uv run` for training.

The fitter writes `.generated/crf_checkpoint.json` and its native training model, `.generated/crf_model.crfsuite`, outside version control. The tracked file `crates/anno/src/backends/crf/fitted_synthetic.json` pairs a tiny checkpoint with reference tag sequences for decoder tests. The test suite keeps its reference table outside the published crate. Running the trainer without the format and tokenization options writes `.generated/classical/crf_weights.json`.

CRF extraction keeps same-line initials in names such as `Mira A. Noor`. A period after an initial can also end a sentence, as in `They met in D.C. Alice left.` If mentions must stay within supplied sentence boundaries, call `extract_entities` on each original sentence slice. Add its starting character offset to each returned endpoint to locate the mention in the document. Sentence-at-a-time decoding changes the context available to the model and can lower exact-span F1.

If you train on English CoNLL-2003, obtain the Reuters source corpus separately. The project distributes the annotations. [CoNLL-2003 shared task](https://www.clips.uantwerpen.be/conll2003/ner/)

### Classical reader comparison

On all 1,696 English WikiGold sentences (3,558 annotated entities), the Anno 0.16.0 native
benchmark measured the following strict span-and-type scores with the same tables as the Hub release.

| Reader | Precision | Recall | F1 |
|---|---:|---:|---:|
| Heuristic | 36.6 | 39.2 | 37.8 |
| Trained CRF | 41.0 | 34.5 | 37.5 |
| Trained HMM | 25.6 | 29.2 | 27.3 |

The CRF had the highest precision. The heuristic recovered more mentions. The first 100
sampled sentences reversed their F1 order, so use the full corpus for this comparison.
All three had zero F1 on WikiGold's MISC class. The released CRF trains on PER, ORG and LOC.

With WikiGold and the model snapshot cached, replay with:

```sh
anno benchmark --tasks ner --datasets WikiGold --backends crf,hmm,heuristic \
  --max-examples 10000 --seed 42 --cached-only --output-json wikigold.json
```

The training script scores its original Python tagger. It prunes lexical coefficients for
export and the Rust decoder adds an outside-label bias. Compare both decoders on identical
tokens before attributing a span error to the model family.

Pointers (for “what good looks like” in classical NER):

- Stanford NER describes itself as a **CRF sequence model** and ships trained English models. See: `https://techfinder.stanford.edu/technology/stanford-named-entity-recognizer`
- The McCallum CRF tutorial discusses the relationship between **HMMs** and **CRFs** in NLP. See: `https://people.cs.umass.edu/~mccallum/papers/crf-tutorial.pdf`
- The CoNLL-2003 shared task paper summarizes baseline behavior and the variety of systems used at the time. See: `https://ar5iv.labs.arxiv.org/html/cs/0306050`

### Patterns, heuristics, and composed models

| Backend | Method | Entity Types |
|---------|--------|--------------|
| `stacked` | Pattern + heuristic, plus available ML layers with `onnx` | PER, ORG, LOC, DATE, MONEY, etc. |
| `pattern` | Regex | DATE, MONEY, EMAIL, URL, PHONE |
| `heuristic` | Capitalization + context | PER, ORG, LOC |

Use `pattern` in production for fields whose syntax determines the span, such as an email address or a URL. Check lookalikes and boundary cases against labeled examples for the field. A date in a URL path and a date beside that URL exercise different boundaries. [Regex property tests](../crates/anno/src/backends/regex/proptests.rs)

The explicit `heuristic` name finder supplies a teaching and offline evaluation baseline. The `stacked` backend can include it as a layer.

## GLiNER entity type limit

Cross-encoder GLiNER models (e.g. `gliner_small-v2.1`) encode entity type labels
jointly with the input text. For large label sets, measure the chosen model and
batch labels when that fits the workload.

For repeated custom-label extraction, the [GLiNER Bi setup](#gliner-bi-checkpoints)
covers the split label encoder, all four v2 sizes and the measured cost of
changing schemas. The hosted replay stages Small, Base or Large with its
matching label tokenizer and checks FP32 and INT8. [Hosted workflow](../.github/workflows/gliner-bi-large.yml)

## Backend setup (export scripts and weights)

Most backends auto-download their default model from HuggingFace on first
load. A few require a one-time local ONNX export via a Python script
(those models either lack a ready-to-use ONNX repo on HF, or use an
architecture that needs a specific export tweak). After the export, the
runtime loader picks the artifact up from the documented path or env var.

### Why we need the scripts

anno runs models through `ort` (ONNX Runtime), so every backend needs
an `.onnx` file on disk. Some HuggingFace repos already ship a
pre-converted ONNX (`gliner`, `gliner_multitask`, `bert_onnx`, etc.) and
the runtime just downloads them. The rest ship only PyTorch
(`pytorch_model.bin` / `model.safetensors`), which anno can't consume
directly. Those are the ones that need a one-time Python script to
convert.

Why not link PyTorch in anno itself? It would push the binary from ~50
MB to multi-GB, pull in CUDA-toolkit deps even on CPU-only hosts, and
slow startup. Pre-converting once means the production runtime ships
only `ort` plus the model artifact.

#### Maverick coreference

`uv run scripts/download_maverick_weights.py --model ontonotes` prepares the pinned MES checkpoint in the local Anno cache and prints its safetensors path. The converter verifies the upstream SHA-256 and reads the model tensors with Candle. Upstream weights use CC BY-NC-SA 4.0. Pass the prepared file to `anno pipeline --model heuristic --coref --maverick-model CHECKPOINT --format json "Ada arrived. She spoke."`. Anno loads the fixed MES architecture with strict parameter validation. Once prepared in the default Anno cache, the official OntoNotes, LitBank and PreCo Hub IDs also work offline. Pass the printed file path when choosing a custom output directory. The worker checks the complete prepared-file digest whenever you select an official model ID. Original Lightning training archives require preparation because they include serialized training configuration.

Set `MAVERICK_PYTHON` to the Python executable for the persistent CPU worker. The evaluator selects backend `maverick` with `MAVERICK_MODEL_PATH` set to the prepared file. The preparation command also caches the pinned DeBERTa encoder and tokenizer for offline use. See the [CPU environment](../scripts/qa/maverick/requirements-cpu-py312.txt), [model and encoder hashes](../crates/anno/src/backends/coref/maverick_models.json) and [upstream package license](https://github.com/SapienzaNLP/maverick-coref#license).

The Rust `MaverickCoref::resolve_mentions` API accepts half-open Unicode character spans for clustering-only runs. The worker uses English spaCy tokenization and a sentencizer, sends word-tokenized sentences to the model, and maps its inclusive token predictions back to source character ranges. A supplied span that splits a token raises an error. The pipeline publishes multi-mention tracks. Callers can request singleton predictions through the Rust constructor when using singleton-trained LitBank or PreCo weights.

Maverick allows 15 minutes for model startup and five minutes for a request, including time queued behind another caller. Rust callers can select different durations with `MaverickCoref::with_timeouts`. If worker I/O times out, the pipe breaks, or the reply is malformed, the adapter returns an error and reaps that worker. The next document starts a fresh worker. A caller that times out in the queue leaves the active request running. A model-reported input error also leaves the worker available.

The [Maverick workflow](../.github/workflows/maverick-coref.yml) exercises worker hangs and recovery on pull requests. Manually dispatch it to replay the real-weight test with a verified encoder and checkpoint. To run locally on Linux x86-64 with Python 3.12, use the workflow’s CPU installation commands and run `python scripts/qa/maverick/verify.py /path/to/workdir`. The script creates an isolated model cache, checks each pinned artifact and runs inference offline. It checks the worker’s token IDs and source offsets for ligatures, nonbreaking hyphens and fullwidth digits. Transformers 4.57.6 preserves the recorded encodings. Versions 5.10.1 and 5.24.1 changed them.

For T5, `T5Coref::resolve_neural` preserves the ONNX model’s empty predictions and inference errors for evaluation; `resolve` retains its legacy heuristic fallback. [Grenander et al.’s incremental seq2seq method](https://arxiv.org/abs/2510.14504) uses compressed entity histories. An Anno-compatible trained checkpoint and decoding contract for that method have not been verified.

#### Architecture-specific gotchas

A few backends need more than a stock `optimum-cli export onnx`:

- **DeBERTa-v3**: pin `transformers==4.47.0` to avoid a fast-tokenizer
  bug; copy SentencePiece artifacts from the HF cache because the
  fast-tokenizer conversion is broken in newer versions.
- **GLiNER-RelEx**: scatter-based subword pooling, so `torch.onnx.
  export` needs a real tokenized input (random dummy inputs cause
  index-out-of-bounds during JIT tracing). Run `uv run scripts/export_gliner_relex_onnx.py`
  to write `model.onnx`, `gliner_config.json` and `tokenizer.json` to
  `$HF_HOME/hub/models--knowledgator--gliner-relex-large-v1.0/onnx/`
  (`HF_HOME` defaults to `~/.cache/huggingface`). The sampler offers this
  model for NER when these files are present. Pass `--joint` to export the
  trained relation head alongside the span encoder in the `onnx/joint/`
  directory. The exporter compares directed edges and scores with upstream
  Python on multiple texts and schemas before publishing the graph.
  The CPU parity run used checkpoint revision
  `4aedc9226a5ac9e2f6b5ea3e91c1ee577c88a290`; pass it with `--revision` to reproduce the export.
  Use `anno extract --model gliner-relex --extract-relations --extract-types "person,organization" --relation-types "works for,founded" --text "Marie Curie worked at the University of Paris."`.
  After export, run `python scripts/qa/check_gliner_relex_cli.py --anno target/debug/anno --receipt result.json`.
  The replay checks five upstream predictions, including repeated surface names and empty
  results. It reloads each grounded export and records the checkpoint, artifact generation,
  native binary, ONNX Runtime and score differences in the receipt.
- **GLiNER bi-encoder** (`gliner_poly`): produces **two** ONNX graphs --
  a text scorer and a separate label encoder. Edge and Small use MiniLM for
  labels. Base and Large use BGE.
- **F-coref**: bypass `fastcoref`'s spaCy-dependent high-level API and
  load via `transformers` directly; exports the DistilRoBERTa encoder
  as ONNX and the mention-ranking scorer as safetensors.
- **W2NER**: the simplified export removes the LSTM head and substitutes
  attention pooling. The runtime expects this simplified form.
- The TPLinker authors originally linked evaluation checkpoints. In the repository’s issue tracker they subsequently confirmed that the saved files were lost. The original download folder returns HTTP 404. Anno’s
  exporter checks the tensor names and shapes of its handshaking kernel and
  three trained heads. The selected dataset must use the checkpoint’s relation
  ordering. TPLinkerPlus uses a single classifier and its own tag-to-index
  mapping. Feed upstream sparse predictions to the Rust decoder with
  `cargo run -p anno --no-default-features --example decode_tplinker_plus < prediction.json`.
  Each input supplies `text`, `tok2char_span` (Unicode code-point spans),
  `entity_type2id`, `rel2id`, and `spots` from upstream's `get_spots_fr_shaking_tag`.
  The output preserves window-local entity types, spans and directed predicates. Fixture parity
  covers self-relations, nested spans, ambiguous same-span types, reverse links, and empty
  output. This verifies tag decoding. A trained TPLinkerPlus model replay remains open.
  [Checkpoint availability](https://github.com/131250208/TPlinker-joint-extraction/issues/89#issuecomment-3695039976)
  · [TPLinkerPlus implementation](https://github.com/131250208/TPlinker-joint-extraction/blob/master/tplinker_plus/tplinker_plus.py)

#### Model-card-only repos

Some HF repos exist as documentation but ship no weights. Example:
`knowledgator/gliner-poly-{base,small}-v1.0`. The actual loadable
weights live under different repo names (`gliner-bi-*-v1.0`).

#### GLiNER auto-export shortcut

When an ordinary `gliner_onnx` Hub request cannot find an ONNX graph and
downloads are allowed, the loader attempts conversion from the repository's
PyTorch weights if the exporter is available. A prepared v1 directory loads
directly via `GLINER_MODEL_DIR`. Select a GLiNER Bi export with `GLINER_POLY_MODEL_PATH`. [Shared-encoder loader](../crates/anno/src/backends/gliner_onnx/inference.rs)

### Nuances

- Each script is annotated with PEP 723 inline metadata, so `uv run
  scripts/export_*.py` resolves Python deps in a hermetic env. No
  `pip install` polluting the global Python.
- Opset target varies: gliner_poly uses 17, the others mostly target 14.
  ort handles both; the difference is invisible at runtime.
- Output layout varies: some scripts write `model.onnx` flat, some
  write `onnx/model.onnx`. The runtime loader's
  `hf_loader::download_onnx_model` tries both candidates.
- Tokenizer fallback: `tokenizer.json` is preferred. A few older BERT
  models (`dslim/bert-base-NER`) only ship `vocab.txt`; CandleNER's
  loader handles both.
- The default load path for some scripts (`gliner_poly`, `glirel`,
  `tplinker`) is anno's own cache (`~/.cache/anno/models/<name>/`),
  which is separate from the hf-hub cache (`~/.cache/huggingface/hub/`).
  Both are honored; just different conventions.
- Quantization: most scripts accept `--quantize` to emit an int8 or
  fp16 ONNX variant. The shared-encoder loader can prefer
  `model_quantized.onnx` or `model_int8.onnx`. A prepared GLiNER Bi export
  follows its inventory’s precision even when both graph pairs are present.

| Backend | Auto-download | Script | Default output | Path override |
|---------|---------------|--------|----------------|---------------|
| `gliner` / `gliner_onnx` | yes | Hub ONNX or conversion fallback | hf-hub cache | `GLINER_MODEL_DIR` |
| `gliner_multitask` | yes | `--` | hf-hub cache | `--` |
| `gliner2_fastino` | yes | `--` | hf-hub cache | `--` |
| `bert_onnx` | yes | `--` | hf-hub cache | `BERT_ONNX_MODEL_PATH` (CLI) |
| `gliner_candle` / `candle_ner` | yes | `--` | hf-hub cache | `--` |
| `gliner_pii` | yes | `--` | hf-hub cache | `--` |
| `gliner_relex` | local ONNX export; relations require `--joint` | `export_gliner_relex_onnx.py` | hf-hub cache | `--` |
| `nuner` | yes (script needed only for unsupported variants) | `export_nuner_to_onnx.py` (uses GLiNER’s shared-encoder exporter for NuNER Zero variants) | hf-hub cache | `NUNER_MODEL_PATH` (CLI) |
| `gliner_poly` | no | `export_gliner_poly_onnx.py` | `~/.cache/anno/models/gliner-poly/` | `GLINER_POLY_MODEL_PATH` |
| `glirel` | no | `export_glirel_onnx.py` | `~/.cache/anno/models/glirel/` | (cache probe) |
| `deberta_v3` | no | `export_deberta_ner_to_onnx.py` | `~/.cache/huggingface/hub/models--deberta-v3-ner/onnx/` | `DEBERTA_MODEL_PATH` |
| `biomedical` | no | `export_biomedical_ner_to_onnx.py` | `~/.cache/anno/models/biomedical-ner/` | `BIOMEDICAL_MODEL_PATH` |
| `w2ner` | no | `export_w2ner_to_onnx.py` | path argument | `W2NER_MODEL_PATH` |
| `tplinker` | no (heuristic-mode fallback always works) | `export_tplinker_onnx.py` | `~/.cache/anno/models/tplinker/` | (cache probe) |
| `fcoref` (coref) | no | `export_fcoref.py` | `./fcoref_onnx/` (relative) or pass `--output-dir` | `FCOREF_MODEL_PATH` |

Run any script via `uv run`:

```sh
uv run scripts/export_<backend>_onnx.py [--model <hf-id>] [--output <dir>]
```

The scripts are PEP 723-annotated so `uv` resolves their Python deps in an
isolated environment. The runtime loader prints the exact script command
in its error message when the artifact is missing.

Notes:

- The opt-in `gliner_poly` backend and exporter default to
  `knowledgator/gliner-bi-large-v2.0`. Large v1, Large v2, Base v2, Small v2 and
  Edge v2 require a prepared ONNX export. The shared default directory can retain
  an older installation. A named request uses its own Hub cache or a shared export
  whose `gliner_config.json` records that model ID. An explicit
  `GLINER_POLY_MODEL_PATH` takes precedence in discovery. In Rust,
  `GLiNERPoly::from_dir(path)` loads that path directly. The default also accepts
  an existing Large v1 Hub export when its Large v2 export is absent.
  The exporter writes `anno_poly_export.json`, which identifies the graph interface,
  selects the precision and lists external weight files.
  Automatic evaluation checks this inventory, both tokenizers and the declared files
  in `GLINER_POLY_MODEL_PATH`, the default cache, or the model's local Hugging Face
  snapshot. For an older self-contained export, run the same script with
  `--inventory-only --output DIRECTORY`. Explicit loading supports older exports
  without an inventory. [Four-size CrossNER comparison and Edge WikiGold replay](#gliner-bi-checkpoints)
- `tplinker` exports with random weights if no `--checkpoint` is provided;
  the runtime falls back to a heuristic mode when no ONNX is present.

## Helpers (not NER backends)

Some optional modules are *helpers* that operate over the same span/offset contract, but they are
not “backends” in the NER table sense:

- **Chunking helpers**: `anno::backends::chunking` splits text into overlapping
  chunks with source character offsets. The `chunking` feature adds
  `chunk_text_semantic`, which uses `text-splitter` for Unicode sentence, word,
  and grapheme boundaries.
- **`discourse` feature**: discourse-level utilities (centering, shell nouns, abstract referents).
  These operate on **character-offset spans** (events/propositions still need localization), and
  are primarily used by evaluation tooling.

## Where weights come from

Several ML backends download their default weights from Hugging Face on first use. NuNER 4k and GLiNER Poly require prepared ONNX exports. See the tables above for model IDs.

Override with model-specific flags or environment variables.

## ONNX export scripts

Some models only distribute PyTorch weights. Export scripts in `scripts/` convert them to ONNX for use with anno's inference backends. All scripts use PEP 723 inline metadata and run with `uv run`.

| Script | Target model | Notes |
|--------|-------------|-------|
| `export_gliner_poly_onnx.py` | GLiNER bi-encoder (v1/v2) | Manual strategy emits split text and label graphs. Fused exports accept label token IDs directly. |
| `export_nuner_to_onnx.py` | NuNER Zero, Zero-span and Zero-4k | Uses Optimum for fixed labels and GLiNER for label-conditioned exports. The Zero-4k path verifies long-window FP32 scores. See the NuNER section for evaluator discovery and the measured INT8 comparison. |
| `export_deberta_ner_to_onnx.py` | DeBERTa-v3 NER | Standard token classifier export |
| `export_biomedical_ner_to_onnx.py` | d4data/biomedical-ner-all | Uses Optimum; optional INT8 quantization |
| `export_w2ner_to_onnx.py` | W2NER | Simplified architecture (fixed-length inputs for ONNX compat) |
| `export_tplinker_onnx.py` | TPLinker | Joint entity-relation extraction |
| `export_glirel_onnx.py` | GLiREL | Relation extraction; falls back to PyTorch weights if ONNX export fails |
| `export_gliner_relex_onnx.py` | GLiNER-RelEx | Exports entity logits or a trained joint graph with `--joint` |
| `export_fcoref.py` | f-coref | Splits encoder (ONNX) from scorer heads (safetensors) |

## Source of truth (generated at runtime)

Use the CLI to see what's available in *your build*:

```bash
anno models list
anno models info gliner
anno info
```

## Measuring performance

Run your own benchmark/eval and keep the results as artifacts:

```bash
anno eval --help
anno benchmark --help  # requires --features eval
```

Output goes to `reports/`. Treat generated files as the source of truth.

## See also

- [Quickstart](QUICKSTART.md): getting started + common flags
- [Contract](CONTRACT.md): scope + guarantees
- [Architecture](ARCHITECTURE.md): how the pieces fit together
- [Publish status](PUBLISH_STATUS.md): what’s stable vs experimental
