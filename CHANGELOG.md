# Changelog

## [Unreleased]

### General extraction defaults

- Bare `anno extract`, `anno batch` and explicit `--model auto` select a learned backend. Eligible local checkpoints take precedence over downloads. For ordinary text, a prepared BERT ONNX checkpoint is first. Candle-enabled builds can also use a cached CPU BERT checkpoint before downloading another model. With custom labels, prepared Otter Cross is first. Automatic relation extraction requires a prepared joint model. Use `anno models explain extract` to inspect the route. To reproduce the old mixed behavior, pass `--model stacked`. [Selection and fallback order](docs/BACKENDS.md#defaults-by-task)
- Rust’s `anno::auto()`, `extract`, and `extract_batch`, plus the checkout Python bindings’ `Extractor()` and `extract()`, report a setup error when a learned model cannot load. The standard wheel built from this checkout includes CPU Candle and loads `dslim/bert-base-NER` for ordinary English NER. The previously published `anno-py==0.1.0` wheel retains its offline behavior. Python callers can explicitly select the weight-free extractor with `Extractor(backend="offline")` in the checkout build. [Python builds and selectors](crates/anno-py/README.md)
- The opt-in GLiNER Bi backend and exporter default to Large v2. Prepared older exports remain usable. The model catalog includes all four v2 sizes and the MasqueNER French checkpoint. The ONNX-enabled Python bindings accept prepared Bi exports with `backend="gliner-poly"`. [Export guide](docs/BACKENDS.md#gliner-bi-checkpoints) · [Paired FP32 and INT8 measurements](docs/eval/ner-defaults-panel.md#split-encoder-gliner-bi-on-crossner)

### GLiNER Candle

- `GLiNERCandle` now runs the GLiNER uni-encoder span model (`span_mode: markerV0`) with a DeBERTa-v3 encoder, natively and on `wasm32-unknown-unknown`. Previously it encoded each label separately and capped scores near 0.73. On `urchade/gliner_small-v2.1` its entities and scores match the ONNX export on the checked passage. Only DeBERTa uni-encoder checkpoints load; others report an error at load time. [Status and measurements](docs/BACKENDS.md#neural-candle-feature-candle)
- `GLiNERCandle::from_assets` accepts F32, F16 or BF16 safetensors and derives the encoder configuration from the tensors. `from_assets_with_encoder_config` takes an explicit encoder `config.json`. `from_pretrained` reads `pytorch_model.bin` without Python and takes `tokenizer.json` from `onnx-community/<name>` when the repository has none.
- The public `gliner_candle` layer types `SpanRepLayer`, `LabelEncoder`, `SpanLabelMatcher` and `l2_normalize` are removed. Spans are kept when their score is strictly above the threshold, as in GLiNER.
- `CandleEncoder` errors now list every tensor prefix tried. Configs with `model_type` DeBERTa or RoBERTa are treated as post-norm.
- New `GLiNERBiCandle` runs the GLiNER bi-encoder span model of the GLiNER Bi v2 checkpoints (ModernBERT text encoder, BERT label encoder) on Candle, natively and on `wasm32-unknown-unknown`, with the `candle` feature alone. `encode_labels` computes label embeddings once for reuse with `extract_with_label_embeddings`; `extract` keeps the latest label list encoded. Only `knowledgator/gliner-bi-edge-v2.0` has been checked: on the checked passage its entities match an FP32 ONNX graph of the same checkpoint, and on six texts its span probabilities agree with that graph within 2.5e-6 (F32 weights) and 5e-4 (F16 weights). [Status and measurements](docs/BACKENDS.md#gliner-bi-on-candle)

### Classical NER migration

- `--model crf` now fetches the pinned English WikiANN checkpoint on first use and reuses the verified cache offline. To choose another fitted JSON, set `ANNO_CRF_MODEL_PATH`. An empty offline cache produces an error with the pinned download command.
- In Rust, replace `CrfNER::new_heuristic()` with `CrfNER::from_env()?` or `CrfNER::with_weights(path)?`. Use these fallible constructors in place of `CrfNER::new()` and `Default`. The separate `heuristic-crf` backend is deprecated and remains available for replaying older runs.

### Fixes

- `LexiconNER` now returns the longest dictionary entry starting at a given position. Crossing names are resolved by original character length, with earlier starts breaking ties. A rejected phrase can no longer hide a disjoint shorter name.
- Chunked extraction now returns the same sorted, deduplicated typed spans when a document fits one chunk or spans multiple chunks. The longest-match merger preserves compatible names on both ends of a chain of overlapping candidates.

### Export format migration

- Graph CSV edges now have a fifth column, `source`. Importers with a fixed schema should add this column. When combining documents, join each edge endpoint to a node by `(source, id)`. For multi-record input, graph CSV and entity JSONL source labels include the one-based record number, such as `reviews.jsonl#record=2`.

### Rust and grounded JSON migration

- The CLI and evaluator also support `onnx-local`. A default CLI can prefetch BERT with `anno models download bert-onnx` and share its cache with a lightweight build. Native ONNX model loading now honors both `HF_HUB_OFFLINE` and `ANNO_NO_DOWNLOADS`.

- The Rust library supports local ONNX inference with `default-features = false, features = ["onnx-local"]`. This configuration omits the Hub client and can load prepared model directories and cached snapshots.

- Model and dataset downloads now use `hf-hub` 1.0. Pass a typed blocking repository handle to `anno::download_model_file`. To pin a branch or commit, use `anno::download_model_file_at_revision(&repo, Some(revision), candidates)`. Both helpers honor `ANNO_NO_DOWNLOADS` and read existing Hub snapshots.

- Building the workspace now requires Rust 1.95 or newer.

- Rust callers constructing `anno::viz::Tradeoff` literals can set `x_axis: None` to keep the existing unmatched-prediction axis. Existing `anno.tradeoff/v1` JSON keeps that axis when the field is omitted.
- In `anno-eval`, replace `AnnotatedSentence { tokens, source_dataset }` literals with `AnnotatedSentence::from_tokens(source_dataset, tokens)`. Call `from_tokens_with_spacing` when the source records spaces between words. Previously serialized token-only sentences retain their original coordinates.
- In `anno-eval`, complete `TaskEvalConfig` literals need `relation_schema: None` to keep the previous per-document prompt behavior. Existing serialized configurations load with that default. Use `TaskEvalConfigBuilder::with_relation_schema` for a fixed label inventory.
- Code constructing a complete `Signal` literal must set `mention_type: None` when the producer supplies no linguistic form. An explicit `Some(MentionType::Unknown)` records that the producer supplied an unknown form. Existing `Signal::new` calls need no change.
- Grounded JSON accepts older documents with no mention form or relation evidence. To preserve newly recorded evidence across read–modify–write operations, use a writer that supports `relation_evidence`. The source document and endpoint identifiers are checked on reload. [Grounded document contract](docs/CONTRACT.md#grounded-relation-evidence)

## [0.16.0]

### Changed (breaking)

- Convert text spans with `Location::try_from`. Call `Location::project_text` to
  intentionally discard a hybrid span's visual geometry. [Migration](docs/LOCATION.md)
- `GraphDocument` node IDs now distinguish KB namespaces, tracks and individual
  occurrences. Re-export persisted graphs before joining on these IDs.
- Entity labels with explicit custom spelling or category overrides may now
  serialize as tagged custom types. Readers accept the earlier string format.
- In `anno-eval`, `ErrorSummary::{boundary_errors, type_errors}` and
  `DataQualitySummary::leakage_detected` use `ReportedMeasurement<T>`. Match the
  measured, unavailable, and legacy variants when reading them. Report readers
  accept older scalar values. Code constructing a `CalibrationSummary` literal
  must supply its new `sample` field.
- On document replacement, obtain fresh track references from the stored
  document. Resolver-produced identities expose optional minimum pair similarity.
  Callers constructing `Identity` or `CrossDocCluster` literals should update
  them for the new fields, or use the constructors.

- FCoref now returns an error for documents above its token budget. The default
  budget is 512 tokens including special tokens. To process longer documents,
  use `FCoref::from_path_with_document_budget` or
  `FCoref::from_pretrained_with_document_budget`. The encoder still
  uses `max_segment_len` tokens per segment and scores mentions across segments.

### Changed

- Cross-document resolution reuses unchanged assignments and preserves KB
  anchors. Use `TrackPartition::from_corpus` to score active memberships.
  Calibration and precision share one prediction-to-gold matching pass.
- `ExtractionMethod::is_calibrated` is deprecated. To select the same predictions,
  match `ExtractionMethod::Neural`. Evaluate calibration on observed outcomes.
- Byte and character ranges returned by `TextSpan` constructors now select
  the same source text for partial UTF-8 characters and out-of-bounds input.
  Track merges order signals by source location. Flat and grounded validators
  agree on discontinuous surfaces.
- A model's zero-shot, relation and discontinuous capability flags reflect the
  operations accessible through `dyn Model` in the enabled feature configuration.

- Schema 2 evaluation receipts use `provenance.runtime.scheduling` to record
  skips. The existing `not_run` strategy carries a reason of
  `capability_unavailable` or `incompatible_entity_types`.
  `EvaluationScheduling::skip_reason()` returns the typed reason.
  `TaskEvalResult::is_skipped()` also handles schema 0 and 1 diagnostics.

- CLI coreference uses less peak memory while validating character offsets in Unicode documents.

## [0.15.0]

### Changed

- GLiNER2 Fastino Candle requires a supported accelerator while its CPU attention kernel is affected. For CPU inference use the Fastino ONNX backend and export any LoRA adapter merged into the model.

- Library constructors no longer load `.env` from the working directory or its
  parents. The CLI still loads it at startup. Rust callers can opt in with
  `anno::env::load_dotenv()`. Python callers can set the environment before
  constructing a model.

### Fixed

- The privacy CLI rejects unsupported PII categories before writing output. Pseudonymization checks that its document and re-identification map point to different files and assigns distinct replacements to distinct original values.
- Long-document coreference scoring keeps mention offsets local to each document.

- brat export writes character offsets for annotations in non-ASCII text. Regenerate older `.ann` files if their spans have shifted.
- FCoref excludes surrounding whitespace from both mention text and its source offsets.

- `anno-eval`: `AgreementStats::fleiss_kappa` computes chance agreement from the pooled category frequencies. It was fixed at 0.5, which overstates agreement when one type dominates: nine spans agreed and one split gave 0.8 where Fleiss' kappa is -0.05. Each annotator supplies at most one vote per span. Repeated identical labels count once, and contradictory labels from the same annotator are omitted for that span. Reported kappa values change. The module's doc table no longer lists Krippendorff's alpha, which was never implemented.

## [0.14.0] - 2026-11-02

### Added

- CLI JSON/JSONL and Python entities retain optional extraction provenance.
- Fixed cached QA panels validate exact dataset/backend/seed cells and emit JSON and Markdown receipts.
- Portable CI commands retain failure receipts; a generic CodeBuild entrypoint prepares for a separately configured pilot.

### Changed (breaking, planned for 0.14.0)

- `anno-eval`: `EvalMode::Partial` is the SemEval-2013 partial scheme (Segura-Bedmar et al. 2013), as `ner_metrics` computes it: entity type is ignored, an exact boundary earns full credit and an overlapping boundary half credit, with precision `(COR + 0.5 PAR) / ACT` and recall `(COR + 0.5 PAR) / POS`. It was overlap plus exact type, identical to `EvalMode::Type`. Reported Partial precision, recall and F1 change; `true_positives` counts matched pairs (exact or overlapping).
- `anno-eval`: `DatasetId::DocRED` no longer downloads the CrossRE AI test file. That file is the new `DatasetId::CrossREAI` (431 sentences, 1,811 entities, 1,164 relations), which the relation-extraction task list, the `relation-standard` benchmark profile and CLI help now use. `DocRED` keeps its metadata but is not loadable until a parser for the DocRED format exists; cached `DocRED.cache` files are not migrated.
- `anno-eval`: `EvalHistoryEntry` and `EvalRunProvenance` add public observation, muxer-run, and coverage-cohort fields; provenance also records the actual evaluated document sample. Rust struct-literal callers must initialize the new optional fields (or use `..Default::default()` for `EvalRunProvenance`). Historical JSON remains readable.

### Fixed

- `anno-eval` gold loading: LitBank coreference builds chains from `-<id>` T-line labels (it found no `Coref` R lines and returned singletons); GermEval 2014 reads token and outer tag from its tab-separated columns; `tner/bc5cdr`, `tner/btc` and `tner/ontonotes5` map integer tags through each repository's `label.json` (they loaded with zero entities); CADEC groups adverse events by text into one sentence, splits tokens at event boundaries, and keeps the earliest, longest of overlapping events. CADEC sentence counts drop to one per text.
- `anno-eval` gold loading: `tner/bionlp2004` (BioMNER) and `Babelscape/wikineural` map their unnamed integer tags through the published tagsets (they loaded with zero entities); JSONL NER files keep string BIO tags (they all became `O`) and decode integer tags with the MultiNERD table only for MultiNERD, giving `TAG_<n>` elsewhere; MAVEN tags each event trigger at its token offset within its tokenized sentence (the gold span was the whole sentence). MAVEN sentence counts change to one per document sentence.
- BERT token-classification decoding no longer treats an `O` token that touches the previous entity token as a subword continuation when the tokenizer assigns it a new word; unspaced CJK entities ("北京" in "我在北京工作。") were extended to the rest of the clause.
- Token-level GLiNER models (no `span_idx` input) decode their `[words, classes, (start, end, inside)]` output as start/end/inside scores; it was read as a span grid, truncating "John Smith" to "John".
- W2NER maps its token-position grid to whitespace words through tokenizer offsets, keeps one argmax label per cell scored by softmax probability, assigns each `THW` label its entity type (one label per type, not one entity per configured label), and follows `NNW` links between non-adjacent words when decoding discontinuous entities.
- TPLinker reads relation cells at entity head token positions; it indexed the handshaking matrix with character offsets.
- Compact IBANs match by ISO 13616 length (15 to 34 characters) before the mod-97 check; the BBAN pattern `[A-Z0-9]{4}\d{7}([A-Z0-9]{0,16})?` rejected valid IBANs whose BBAN has letters after the fourth character.
- Easy-first mention-ranking coreference merges clusters when a mention already sits in a cluster as an earlier antecedent, so the output is a partition; it previously could place one mention in two clusters.
- Lockfile advisories are cleared for `zip` (anno-eval), `rustls`, `rustls-webpki`, `webpki-roots`, `webpki-root-certs` and `office_oxide`; the `zip` 8 copy that `candle-core` still pins is documented as a `cargo audit` ignore because `candle-core` never calls the affected extraction APIs.
- PII scanning and NER classification recognize uppercase, ASCII-space-grouped IBANs at registered country lengths, preserving original character spans and adjacent text during redaction. Compact recognition is unchanged.
- Fresh dataset payloads are validated before replacing cache files; rejected downloads preserve existing caches, S3 snapshot hashes are checked, and cached ECB+ ZIP files load as binary data.
- Relation evaluation honors the requested document limit and reports the units and gold relations actually scored.
- Muxer outcomes and history share observation IDs, including cache-load failures; coverage selection filters history by recorded evaluation conditions.
- US phone patterns in PII scanning and `RegexNER` need a word boundary before a leading digit; they matched the last ten digits of longer digit runs such as order IDs and millisecond timestamps.
- `RegexNER` money amounts accept spelled-out magnitudes in any case and only as whole words: "$5 Billion" was cut to "$5 B" and "$20 Kits" became "$20 K".
- N-Triples, JSON-LD and knowledge-graph export make entity type labels IRI-safe; a custom type such as "Medical Condition" produced IRIs with spaces that RDF parsers reject.
- Mention-ranking coreference finds pronouns and nominal adjectives in a per-character lowercase copy of the text, so case folding that changes byte length ("İ") no longer panics or shifts later mentions; the sentence-initial check now looks at each word occurrence, so sentence-initial "The" is not a proper-noun mention and a name that opens the text is still found later.
- Sieve coreference acronym and fuzzy matching visit earlier mentions most recent first instead of in hash order, so the same input always gives the same clusters.
- `anno-eval` IOBES and IOE decoding split entities at a type change and start an entity at an orphan `I-`/`E-` tag, as seqeval does: "B-PER I-LOC E-LOC" gave one PER span.
- `anno-eval` `evaluate_ner` assigns exact matches before partial ones across all gold spans, as nervaluate does; an outer nested gold span could take the inner span's exact prediction.
- `anno-eval` GAP mentions end at offset plus the name's character count (non-ASCII names got byte lengths), and DocRED/CrossRE relation gold spans use character offsets (a non-ASCII token shifted every later span).

## [0.13.0] - 2026-09-12

### Added

- Evaluation receipts record selected artifact hashes, observed settings and scheduling, with an explicit all-output scoring policy and separate closed-label diagnostic.
- Cache-only BERT trace comparison checks exact artifact identity, tokenizer inputs and logits; CoreML/CUDA diagnostic probes retain placement and numerical-gate results.
- An opt-in Python Fastino source build exposes typed extraction and classification; the standard wheel remains offline-only.
- Explicit ONNX execution-provider selection with errors for unavailable provider features; accelerator placement still requires runtime validation.
- Candle GLiNER construction from configuration, tokenizer and safetensors bytes, with a wasm target build check. Browser inference remains experimental and unvalidated.
- A supported pinned Fastino ONNX export with cached end-to-end NER, classification and structure tests.

### Changed

- Minimum supported Rust version is 1.91, matching the current dependency requirement and a direct CI toolchain check.

### Fixed

- Saved extract/debug configuration is applied before execution, explicit CLI options take precedence, and invalid thresholds fail before input/model work.
- History rebuild preserves provenance, coordinates concurrent writers and recovers a corrupted index from validated JSONL without discarding external SQLite sidecars.
- Evaluation uses canonical labels, one-to-one matching and pooled confidence intervals; unavailable observations no longer produce invented uncertainty.
- Dataset handoff validates source labels and pagination, pins direct artifacts and rejects malformed cached envelopes.
- BERT decoding preserves adjacent beginning tags and distinct custom labels; robustness scoring retains valid long unchanged inputs.
- BERT disables serialized tokenizer truncation and splits oversized sentences into overlapping windows so long inputs retain their suffix.

### Changed (breaking)

- `anno-eval`: `TaskEvalResult` includes a public `provenance` field; Rust struct-literal callers must initialize it. Older serialized results remain readable.
- `anno-eval`: `ReportBuilder::build` returns `Result<EvalReport>`. Callers must handle inference or requested-analysis failures instead of receiving a successful report with empty predictions.

### Fixed

- Corpus identity linking keeps document-local identities and track indexes consistent, including collisions with preexisting local IDs.
- Plain CLI input retains its source text; CoNLL, BIO, dataset helpers and context previews use Unicode character offsets. Batch IDs and saved configuration names cannot escape their output directory.
- `compare --output`, query filter expressions and singleton membership statistics use their documented behavior.
- Chunk deduplication preserves distinct labels and retains the highest-confidence duplicate. UniversalNER availability uses the same credential resolver as extraction.
- Candle multitask spans retain single-token candidates; Fastino Candle rejects unsupported encoder dimensions and boundary-decoder artifacts.
- T5 coreference aligns decoder annotations against the complete source token sequence before returning source spans.
- CADEC first-token spans and RAMS inclusive multi-token spans parse correctly. Bridging evaluation matches typed links once within their document.
- Evaluation failures remain errors across report and task paths; relation reports disclose gold-entity oracle use.
- Demographic bias reports propagate inference failures and omit coreference gender scores without a supplied resolver. `DemographicBiasEvaluator::try_evaluate_ner` exposes checked evaluation while the legacy helper retains its prior behavior.
- Singleton analysis clusters the extracted entities locally without appending duplicate mentions; corpus identity previews agree with collision-safe allocation.
- Unavailable calibration, data-quality and temporal analyses no longer emit proxy or invented measurements.
- Spot workers survive empty queue polls and emit machine-readable benchmark artifacts; test profiling uses one Nextest run with structured output separated from diagnostics.
- Profiling excludes ignored tests from execution counts and timing averages.

### Removed

- Unreferenced duplicate dataset registry fragments and redundant advisory CI report jobs.

## [0.12.0] - 2026-09-11

### Added

- Constituency tree import with validated source offsets, `anno parse`, and a locked Python benepar adapter.
- Grounded document extraction helpers for reusable models and ordered batches.
- Stacked extraction reports with per-layer outcomes and explicit strict or best-effort failure handling.

### Fixed

- Privacy redaction and pseudonymization preserve Unicode prefixes and use character offsets consistently.
- NER evaluation matches within each sentence, samples negative examples, fails on inference errors, and credits each prediction at most once in reports.
- Dataset fallbacks prefer held-out splits, reject train-only repositories, pin raw Hub files to their revision, and retain artifact provenance across cache loads.
- Offline model loading guards quantized downloads, backend file retrieval, and automatic Python conversion; cached lookups preserve the requested repository revision.
- Grounded document imports reject malformed spans, dangling links, duplicate IDs, and exhausted ID counters. Invalid link mutations leave documents unchanged.
- Relation exports resolve endpoints by full mention identity and omit ambiguous links.
- Stacked extraction now reports failure when every attempted layer fails, even if another layer was adaptively skipped.
- Dataset checksum formatting is compatible with both sha2 0.10 and 0.11.
- docs.rs metadata excludes platform-specific acceleration features from Linux documentation builds.
- Batch cache identity includes source IDs, source text, effective local configuration, and CLI version; runs without a reliable artifact identity bypass caching.
- Cached extraction preserves floating-point confidence values exactly across JSON roundtrips.
- Grounded entity conversion assigns track and identity IDs in first-seen order.
- The lockfile uses patched anyhow 1.0.103 and memmap2 0.9.11 releases for RUSTSEC-2026-0190 and RUSTSEC-2026-0186.

### Changed

- Batch extraction delegates bounded chunks to the backend batch API and preserves bounded parallel extraction and enrichment.
- Model inspection commands report compiled support separately from unchecked runtime readiness and do not load or download models.
- `anno-eval`: zip 2 -> 8, quick-xml 0.37 -> 0.41 (quick-xml >= 0.38 no longer expands entities inside Text events; the coref XML loader now handles `Event::GeneralRef` explicitly). Workspace toml 0.8 -> 1.
- `crates/anno-py`: PyO3 bindings with heuristic backends (issue #20); Python wheels are versioned and published separately.

## [0.11.0] - 2026-06-10

### Fixed

- `anno`'s package `include` whitelist only shipped `src/**/*.rs`, so `bundled-hmm-params` and `bundled-crf-weights` did not compile from crates.io (their `include_str!` JSON assets were missing from the package, 0.10.0 and earlier). Both assets now ship; CI guards the packaged file list.

### Added

- `anno`: GLiNER2-Fastino backend (issue #18), contributed by @jamon8888. New cargo features: `gliner2-fastino` (ONNX, with IoBinding execution mode), `gliner2-fastino-cuda` / `-coreml` (EP variants), and `gliner2-fastino-candle` (pure-Rust Candle path with PEFT LoRA adapter merge-at-load via `load_adapter` / `unload_adapter`), plus `-candle-cuda` / `-candle-metal` device variants. Includes ONNX/Candle parity gates and Standard ≡ IoBinding parity tests.
- `anno`: `HeuristicFrNer` backend (`heuristic-fr` feature, now in defaults) for French organizations, addresses, dates, and international IBANs.
- `anno`: PII span handling fixes: overlapping PII spans are fused instead of dropped, and the original text is re-derived from source text after fusion.

### Changed

- `anno`: `grounded.rs` (6005 lines) split into 5 focused modules under `core/grounded/`; coref `algorithm.rs` (4934 lines) split into features + scoring modules. No public-API changes intended.
- Workspace `rand` bumped 0.9 -> 0.10; `half = "2"` added to workspace deps (required by gliner2-fastino).

## [0.10.0] - 2026-04-28

### Added

- `anno`: `onnx-cuda` cargo feature (`["onnx", "ort/cuda"]`) for NVIDIA CUDA acceleration on ONNX backends. Set `OnnxSessionConfig::prefer_cuda = true` to attach the CUDA execution provider; CPU is registered as fallback. Validates only at runtime against real GPU hardware (silent CPU fallback is a known ort failure mode when `cudart.so` is missing). Use `cargo run --example onnx_cuda_smoke --features onnx,onnx-cuda` on a CUDA host, or `scripts/aws/gpu-smoke.sh cuda` for an automated EC2 spin-up + teardown.
- `anno`: new `examples/onnx_cuda_smoke.rs` validator that builds two ONNX sessions (CUDA-on, CUDA-off), runs N=20 inferences each, and asserts ≥3x speedup. Per-EP layout: TensorRT and DirectML deferred (issue #19); ROCm not on AWS (no AMD GPUs in EC2); CoreML already validated locally.
- `anno-cli`: HTML extractor backend is now selectable at compile time via the `extractor-readability` (default) / `extractor-html2text` features. The default keeps current behavior (readability-class article extraction). Building with `--no-default-features --features "onnx extractor-html2text"` swaps in `html2text` (tag-strip via `html5ever`) and produces a binary with **zero MPL-2.0 transitives** at the cost of dropping article-extraction quality from F~0.90 to F~0.58. Useful for users who want strict licensing manifests or skip the cssparser/selectors chain.

### Changed (breaking)

- `anno`: `OnnxSessionConfig` is now `#[non_exhaustive]`. Struct-literal construction (`OnnxSessionConfig { optimization_level: ..., ... }`) is no longer supported from outside the `anno` crate. Use `OnnxSessionConfig::default()` and override fields via `..Default::default()` spread. Internal callers were swept to the spread form in this release. Locks future EP-preference field-adds (e.g. `prefer_directml`, `prefer_tensorrt`) from breaking the same downstream callers, per the lesson when `prefer_coreml` was added in 0.8.0.

## [0.9.0] - 2026-04-26

### Changed

- Bumped `deformat` workspace dep from `0.6` to `0.15`. The 0.15 line gates each backend behind its own feature flag, which means `anno-cli`'s `deformat[readability]` opt-in is now explicit rather than the old "always on" 0.6 behavior. Future option: switching that feature to `deformat[html2text]` would drop the cssparser/selectors MPL-2.0 transitives at the cost of article-extraction quality.

### Changed (breaking)

- **Workspace consolidation, Phase B: anno-core, anno-metrics, anno-graph folded into `anno`.** The published surface is now three crates (`anno`, `anno-eval`, `anno-cli`) instead of six. Source moves are net-zero LOC. The legacy `anno-core 0.8.0`, `anno-metrics 0.8.0`, and `anno-graph 0.8.0` remain frozen on crates.io; users on those crates keep working until they upgrade. Users depending on `anno-core` / `anno-metrics` / `anno-graph` via git path (not the registry) should switch their imports to `anno::core::*` / `anno::metrics::*` / `anno::graph::*` immediately, since those crate dirs no longer exist in the workspace.
  - `anno_core::*` -> `anno::core::*` (all paths). `anno-core` removed from the workspace.
  - `anno::eval::*` -> `anno::metrics::*`. The legacy module name was a misnomer per its own doc comment; the module is measurement primitives (CorefScores, MUC, B^3, CEAF, LEA, BLANC, cluster encoders), distinct from anno-eval's full harness. `anno-metrics` removed from the workspace.
  - The `graph` feature (already present on `anno-cli` in 0.8.0, where it forwarded to the separate `anno-graph` crate) now activates `anno::graph::*` directly: 4 functions (`grounded_to_graph_document`, `entities_to_graph_document`, `uri_safe`, `entities_to_knowledge_graph`) plus the `lattix` re-exports (`GraphDocument`, `GraphExportFormat`, `KnowledgeGraph`). The feature name and CLI behavior are unchanged; the dep chain is one crate shorter. `anno-graph` removed from the workspace.

### Fixed

- `cargo-deny` now allows `MPL-2.0` globally for the workspace. The CSS-parsing transitives via `dom_query` (`cssparser`, `cssparser-macros`, `dtoa-short`, `selectors`) were previously rejected, blocking CI across the Phase B series.
- Doc-test imports under the relocated `anno::core`/`anno::coalesce`/`anno::minimal` modules now use `use anno::Foo;` instead of the (broken) `use crate::Foo;`. `crate::` in a doc-test refers to rustdoc's synthetic wrapper, not the parent crate.
- `anno::core` module-overview table no longer ships intra-doc links that fail to resolve under `RUSTDOCFLAGS='-D warnings'`.
- CI workflow no longer references the removed `anno-core` / `anno-metrics` / `anno-graph` package ids in `cargo test --doc`, `cargo doc`, `cargo-semver-checks`, or the publish chain. `justfile` cleaned up similarly.

## [0.8.0] - 2026-04-26

### Changed (breaking)
- **Workspace consolidation, phase A: facade collapsed.** The `anno` facade crate (which re-exported `anno-lib`) is gone; the `anno-lib` package was renamed to `anno`. The lib target was already named `anno`, so `use anno::...` keeps working. Users on `anno = "0.7"` upgrade to `anno = "0.8"` with no source change. Users who depended on `anno-lib` directly should switch to `anno`. Rationale: a lockstep-versioned facade re-exporting the implementation crate adds publish overhead and a second entry point without giving users any separable capability.
- **Skipped 0.7.0 publish for 5 of 7 crates.** anno-core 0.7.0 and anno-metrics 0.7.0 were published on 2026-04-25; the rest of the chain hit a trusted-publisher misconfiguration. Rather than re-running the publish for content about to be folded, 0.7.0 is abandoned for those crates and the release rolls forward to 0.8.0 directly.
- Publish chain reduced from 7 to 6 crates (anno-core, anno-metrics, anno-graph, anno, anno-eval, anno-cli). Phase B (folding anno-core/anno-metrics/anno-graph source into `anno` for a final 3-crate publish surface) is planned for a future release.

## [0.7.0] - 2026-04-25

### Changed (breaking)
- Renamed `gliner2` backend to `gliner_multitask` to match what it actually loads (`onnx-community/gliner-multitask-large-v0.5`, the GLiNER v1 multi-task model from Stepanov & Shtopko 2024). The `gliner2` name was a misnomer that conflated this backend with the unrelated fastino-ai GLiNER2 architecture (Zaratiana et al. 2025), which is not yet supported. Affects:
  - Constants: `models::GLINER2` → `models::GLINER_MULTITASK`; `DEFAULT_GLINER2_MODEL` → `DEFAULT_GLINER_MULTITASK_MODEL`.
  - Types: `GLiNER2Onnx` → `GLiNERMultitaskOnnx`; `GLiNER2Candle` → `GLiNERMultitaskCandle`; `GLiNER2` → `GLiNERMultitask`.
  - Module: `anno::backends::gliner2` → `anno::backends::gliner_multitask`.
  - CLI: `--model gliner2` → `--model gliner_multitask`; `--model gliner2_candle` → `--model gliner_multitask_candle`. Backend strings in eval harness, scripts, and docs updated similarly.
  - Eval harness: `register_gliner2(_default)` → `register_gliner_multitask(_default)`. `register_gliner_multitask_default` now correctly defaults to `DEFAULT_GLINER_MULTITASK_MODEL` (was previously calling itself with `fastino/gliner2-base-v1`, which never loaded).
  - References: README.md and `docs/REFERENCES.md` re-attributed to Stepanov & Shtopko 2024 (arXiv:2406.12925); fastino-ai GLiNER2 (Zaratiana et al. 2025, arXiv:2507.18546) listed as distinct architecture not yet wired.

### Fixed
- `NuNER::as_zero_shot` no longer fails to compile under `--no-default-features` (cfg-gating mismatch with the `onnx`-gated `ZeroShotNER` impl).
- `CandleNER::from_pretrained` now honors `ANNO_NO_DOWNLOADS` (was bypassing the offline-mode guard by calling `repo.get(...)` directly).
- `gliner_poly` default-model URL drift between `models::GLINER_POLY` and the catalog/docs resolved (catalog and docs aligned with the constant; the `gliner-poly-*-v1.0` HF repos are model cards only with no weights, per the export script's docstring).
- Cleaned up several pre-existing warnings: unused `EntityCategory` import in `tplinker.rs` (now `cfg`-gated), unused-macro warning on `define_feature_stub`, missing-docs on stub `GLiREL`/`GLiNERPoly` structs, dead-code on `local_model_cache_candidates` (now `cfg`-gated).
- Doc-link warnings under `RUSTDOCFLAGS="-D warnings"` (intra-doc resolution and redundant explicit link targets in `Model` trait).

### Added
- `CONTRIBUTING.md`: dev setup, workspace layout, where backends live, feature flag map, style and PR guidance.
- `ZeroShotNER::extract_with_described_types((label, description) pairs)` trait method with conservative default impl (forwards labels to `extract_with_types`). Reflects the per-label-description quality boost documented in the GLiNER paper (arXiv:2311.08526 §4.3).
- Fail-fast guard in `gliner_multitask::{Onnx,Candle}::from_pretrained` rejecting `fastino/*` model IDs with a clear `Error::FeatureNotAvailable` linking to issue #17.
- `models::NUNER_ZERO` constant for the source `numind/NuNER_Zero` repo (the existing `models::NUNER` constant points at the community ONNX export `deepanwa/NuNerZero_onnx`).
- `BACKEND_CATALOG` entries now reference `crate::models::*` constants directly instead of duplicating string literals; compile-time alignment for 13 backends with a regression test.
- `onnx-coreml` Cargo feature: opt-in Apple CoreML / Apple Neural Engine acceleration for ONNX backends. Set `OnnxSessionConfig::prefer_coreml = true` to attach the CoreML execution provider; CPU is registered as a fallback.
- `crates/anno/examples/gliner_multitask.rs`: end-to-end example showing `TaskSchema`-based multi-task extraction (NER + classification) via the `gliner_multitask` backend.
- Parity test scaffold (`gliner_onnx_candle_parity_basic`, `#[ignore]`) asserting `GLiNEROnnx` and `GLiNERCandle` agree on at least one entity span for the same input.
- `RAYON_NUM_THREADS` documented in `Model::par_extract_batch` rustdoc as the canonical way to control thread count.
- `docs/dev-notes/fastino-backend-plan.md`: design plan for a future `gliner2_fastino` backend (deferred, tracked at issue #18).
- Backend setup matrix in `docs/BACKENDS.md` mapping each export script to its target backend, default output path, and env-var override; explains why anno needs the export scripts (ort runtime can't consume PyTorch weights directly).

## [0.6.0] - 2026-04-16

### Added
- **Active learning** (`anno::active`): score and rank texts by model uncertainty for annotation prioritization; `anno-eval` bridge functions and `select_for_annotation` helper.
- **Optional `slabs` integration** for text chunking (behind `slabs` feature).
- **Publishing infrastructure** for `anno-eval`, `anno-graph`, and `anno-cli`.

### Fixed
- Muxer 0.5 API changes and downstream clippy.
- `lru` bump to 0.16 (RUSTSEC-2026-0002 soundness fix).
- Test relaxations for HMM recall and PII false-positive coverage.
- Fixture gitignore: `press_release.html` now tracked (was shadowed by `*.html`).
- Clippy under Rust 1.95 stable: `unnecessary_sort_by`, `collapsible_match`, `unnecessary_min_or_max`.

### Changed
- Integration test binaries consolidated from 14 into 1 (46s wall time, down from >10 min).
- Integration tests now package-target `anno-lib` with `discourse` feature.

## [0.5.0] - 2026-04-01

### Added
- **Tag-triggered publish workflow** (`v*` tags, OIDC trusted publishing).
- **Biomedical, GLiNER-PII, GLiNER-RelEx backends** wired up; DeBERTa-v3 upgrade.
- **Neural f-coref** coreference backend with heuristic fallback (in `anno-cli`).
- **86 backend unit tests** across 11 low-coverage modules.
- BertNEROnnx local directory loading.

### Fixed
- `FantasyCoref` URL (branch main -> master).
- GLiNER ONNX for token-level models (PII Edge) and variable vocab.
- Subtract pass: removed thin wrappers, inlined deps, shrank API surface.
- 31 doc link errors.

### Changed
- MSRV bumped from 1.85 to 1.88 (workspace, CI, justfile).
- TPLinker cached via `LazyLock` in tests (89s → 9.6s).
- Doc audit: stale README claims fixed, catalog updated after wrapper removal.

## [0.4.0] - 2026-03-15

### Added
- **Discourse module** restored: centering theory, dialogue, events, uncertain reference (feature-gated).
- **NuNER Zero / Zero-4k** backends registered; ONNX export scripts.
- **B2NER** backend registered.
- **ONNX export scripts** documented in BACKENDS.md.

### Changed
- Muxer 0.3.12 → 0.4.0 migration.
- `clump` 0.4 → 0.5, `innr` 0.1 → 0.2.
- Discourse feature wired through eval, CLI, and justfile.

## [0.3.0] - 2026-02-19

### Changed
- Workspace refactor: split into `anno-core`, `anno`, `anno-eval`, `anno-cli`, `anno-metrics`, `anno-graph`
- `PatternNER` → `RegexNER`
- Lib target renamed to `anno` (package name remains `anno-lib`); fixes `use anno::` in doctests and integration tests

### Added
- **GLiNER2** (`backends::gliner2`): Multi-task information extraction — NER, classification, structure extraction, and task composition via `TaskSchema`; ONNX and Candle backends
- **Coreference resolution**: T5-based seq2seq scaffold (`T5Coref`), graph-based iterative refinement (`GraphCoref`), mention-ranking (`MentionRankingCoref`), and rule-based fallback
- **Graph RAG** (`anno-core::graph`): `GraphDocument` with Neo4j Cypher and NetworkX/JSON-LD export; unified fractured-graph resolution via coref
- **Grounded entity representation** (`anno-core::grounded`): three-level Signal → Track → Identity hierarchy; `GroundedDocument` with dual spatial/chain indexes, HTML rendering, eval comparison
- **Task evaluation system** (`anno-eval`): dataset loaders, multi-objective LinUCB routing, regression detection, quality matrix, git-tagged scoring
- **Discourse analysis** (`anno::discourse`): centering theory, uncertain reference (ε-terms), abstract anaphora, shell nouns, event extraction
- `anno-metrics` crate: shared CorefChainStats and cluster evaluation primitives
- `anno-graph` crate: adapters between `anno-core` and `lattix` graph substrates
- Contextual backend routing via muxer 0.1.2 (LinUCB + objective manifold)

### Notes
- `T5Coref::resolve()` currently uses a rule-based heuristic fallback; full encoder/decoder ONNX loop is scaffolded but not yet wired
- Publishing to crates.io is paused pending resolution of internal path deps; see `docs/PUBLISH_STATUS.md`

## [0.2.0] - 2025-11-27

### Added
- StackedNER: Composable layered extraction
- HeuristicNER: Zero-dependency NER
- Coreference metrics: MUC, B³, CEAF, LEA, BLANC
- NuNER, W2NER, CandleNER, GLiNERCandle
- 887 tests

### Changed
- `GLiNERv2` → `GLiNER`, `GLiNERNER` → `GLiNEROnnx`
- `LayeredNER`/`TieredNER` → `StackedNER`
- Entity uses character offsets consistently

## [0.1.0] - 2025-11-26

Initial release.
