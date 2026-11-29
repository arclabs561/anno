//! Extract command - Level 1 (Signal): Raw entity extraction

mod html_source;
mod input_map;
use html_source::MappedHtml;

use super::export::ExportFormat;
use clap::{Parser, ValueEnum};
use std::fs;
use std::time::Instant;

use super::super::output::{color, log_info, print_annotated_signals, print_signals};
use super::super::parser::{ModelBackend, OutputFormat};
use super::super::utils::{get_input_text, get_mapped_input_text};
use anno::heuristics::{detect_quantifier_en, is_negated_en};
use anno::{Confidence, Language};

#[cfg(feature = "eval")]
use crate::cli::ingest::CompositeResolver;
use anno::backends::inference::{extract_relation_triples_simple, RelationExtractionConfig};
use anno::core::grounded::{GroundedDocument, Location, Modality, Quantifier, Signal, SignalId};
#[cfg(feature = "graph")]
use anno::graph::{GraphDocument, GraphExportFormat};
use anno::ingest::DocumentPreprocessor;

use crate::cli::CliError;

use xxhash_rust::xxh3::{xxh3_64, Xxh3Default};

/// Extract entities from text
#[derive(Parser, Debug)]
#[command(group(clap::ArgGroup::new("input_source").args(["text", "file", "positional", "url"]).multiple(false)))]
pub struct ExtractArgs {
    /// Input text to process
    #[arg(short, long)]
    pub text: Option<String>,

    /// Read input from file
    #[arg(short, long, value_name = "PATH")]
    pub file: Option<String>,

    /// Earlier source map for externally prepared input (bare map or mapped document JSON).
    #[arg(long, value_name = "PATH")]
    pub input_source_map: Option<std::path::PathBuf>,

    /// Model backend to use
    #[arg(short, long, value_name = "MODEL")]
    pub model: Option<ModelBackend>,

    /// Filter to specific entity types (repeatable)
    #[arg(short, long = "label", value_name = "TYPE")]
    pub labels: Vec<String>,

    /// Filter to specific entity types (comma-separated, e.g., "PER,ORG,DATE")
    #[arg(long, value_name = "CSV")]
    pub types: Option<String>,

    /// Zero-shot entity types to extract (comma-separated).
    /// Only works with zero-shot capable models (e.g., gliner).
    /// Example: --extract-types "SCIENTIST,ELEMENT,AWARD"
    #[arg(long, value_name = "CSV")]
    pub extract_types: Option<String>,

    /// Extract relations between entities (best-effort; backend-dependent).
    #[arg(long, default_value_t = false)]
    pub extract_relations: bool,

    /// Relation types to consider (comma-separated). If omitted, uses a conservative default set.
    #[arg(long, value_name = "CSV")]
    pub relation_types: Option<String>,

    /// Relation confidence threshold (0.0-1.0). Defaults to `--threshold` when set, otherwise 0.55.
    #[arg(long, value_name = "FLOAT")]
    pub relation_threshold: Option<f64>,

    /// Max span distance (in characters) for heuristic relation detection.
    #[arg(long, value_name = "CHARS", default_value_t = 120)]
    pub relation_max_span_distance: usize,

    /// Minimum confidence threshold (0.0-1.0).
    ///
    /// Entities with confidence below this value are discarded before output.
    #[arg(long, value_name = "FLOAT")]
    pub threshold: Option<f64>,

    /// Warn if expected entity types are not present in the output (comma-separated).
    ///
    /// Example: `--expected-types PER,ORG,DATE,MONEY`
    #[arg(long, value_name = "CSV")]
    pub expected_types: Option<String>,

    /// Output format
    #[arg(long, value_name = "FORMAT", value_parser = super::super::parser::output_formats(&["human", "json", "jsonl", "tsv", "inline", "grounded", "brat"]))]
    pub format: Option<OutputFormat>,

    /// Include a character context window around each extracted entity (adds `context_before` / `context_after`)
    #[arg(long, value_name = "CHARS")]
    pub context_window: Option<usize>,

    /// Include the containing sentence for each extracted entity (adds `sentence`)
    #[arg(long)]
    pub include_sentence: bool,

    /// Destination file for document JSON, or directory for interchange formats
    #[arg(long, value_name = "PATH")]
    pub export: Option<String>,

    /// Export to graph format (neo4j, networkx, jsonld)
    #[arg(long, value_name = "FORMAT")]
    pub export_graph: Option<String>,

    /// URL to fetch content from (requires eval feature). For HTTPS, SSL_CERT_FILE
    /// selects a trusted PEM CA bundle in place of the default bundled roots.
    #[arg(long, value_name = "URL")]
    pub url: Option<String>,

    /// Render a UTF-8 HTML file with source byte fragments in grounded JSON
    #[arg(long, requires = "file", conflicts_with_all = ["url", "text", "positional"])]
    pub html_source_spans: bool,

    /// Clean and normalize text before extraction
    #[arg(long)]
    pub clean: bool,

    /// Normalize Unicode
    #[arg(long)]
    pub normalize: bool,

    /// Record the declared language of a fetched HTML page, or detect it from text
    #[arg(long)]
    pub detect_lang: bool,

    /// Saved document layout (full, signals, minimal) or interchange writer (brat, conll, jsonl, graph-csv, ntriples, jsonld)
    #[arg(long, default_value = "full", value_name = "FORMAT")]
    pub export_format: String,

    /// Detect negated entities
    #[arg(long)]
    pub negation: bool,

    /// Detect quantified entities
    #[arg(long)]
    pub quantifiers: bool,

    /// Verbose output (repeat for more detail: -v, -vv, -vvv)
    #[arg(short, long, action = clap::ArgAction::Count)]
    pub verbose: u8,

    /// Minimal output
    #[arg(short, long)]
    pub quiet: bool,

    /// Positional text input (alternative to --text or --file)
    pub positional: Vec<String>,
}

// Construct a candidate once. A partially configured optional worker can fail to
// initialize even with a complete checkpoint (for example, a missing interpreter).
fn load_extract_model<T>(
    requested: Option<ModelBackend>,
    custom_schema: bool,
    relations: bool,
    ready: impl Fn(ModelBackend) -> bool,
    mut load: impl FnMut(ModelBackend) -> Result<T, String>,
) -> Result<(ModelBackend, T), String> {
    if let Some(model) = requested {
        return load(model).map(|loaded| (model, loaded));
    }
    let candidates = super::model_routing::extract_candidates(custom_schema, relations);
    let mut failures = Vec::new();
    for model in candidates {
        if !ready(model) {
            continue;
        }
        match load(model) {
            Ok(loaded) => return Ok((model, loaded)),
            Err(error) => {
                log::warn!(
                    "Could not initialize automatic model {}: {error}",
                    model.name()
                );
                failures.push(format!("{}: {error}", model.name()));
            }
        }
    }
    let setup = if relations {
        "Automatic relation extraction requires a prepared joint model. See 'anno models checkpoints glinerel-72m' or 'anno models checkpoints gliner-relex'."
    } else if custom_schema {
        "Custom entity labels require a zero-shot model. Prepare an Otter or GLiNER checkpoint using 'anno models checkpoints', or cache GLiNER with 'anno models download gliner' in an ONNX-enabled build."
    } else {
        "Automatic entity extraction requires a trained neural model. In an ONNX-enabled build, run 'anno models download bert-onnx' before running offline, or prepare a checkpoint from 'anno models checkpoints'. For rule-based extraction, explicitly pass '--model heuristic'."
    };
    failures.push(setup.into());
    Err(failures.join("\n"))
}

/// Select and initialize the ordinary, unprompted extraction backend once per workflow.
pub(super) fn load_general_model(
    model: ModelBackend,
) -> Result<(ModelBackend, Box<dyn anno::Model>), String> {
    load_extract_model(
        super::model_routing::specific_backend(Some(model)),
        false,
        false,
        |candidate| super::model_routing::preflight(candidate, false, false).eligible,
        ModelBackend::create_model,
    )
}

/// Execute the extract command.
pub fn run(args: ExtractArgs) -> Result<(), CliError> {
    validate_confidence_threshold("--threshold", args.threshold)?;
    let relation_threshold = args.relation_threshold.or(args.threshold);
    validate_confidence_threshold("--relation-threshold", relation_threshold)?;

    let format = if args.html_source_spans {
        if args.format.is_some_and(|format| {
            !matches!(
                format,
                OutputFormat::Grounded | OutputFormat::Json | OutputFormat::Jsonl
            )
        }) {
            return Err(CliError::from(
                "--html-source-spans requires grounded, JSON or JSONL output",
            ));
        }
        args.format.unwrap_or(OutputFormat::Grounded)
    } else {
        args.format.unwrap_or_default()
    };
    if matches!(
        format,
        OutputFormat::Html | OutputFormat::Tree | OutputFormat::Summary
    ) {
        return Err(CliError::from("Unsupported extraction format in profile. Override --format or use anno debug --html for an HTML report."));
    }
    // Level 1 (Signal): Raw entity extraction from single document
    // This is the foundation for all other commands:
    // - `debug` adds Level 2 (Track) via coreference resolution
    // - `debug --link-kb` attaches demo identities (debug-only; offline)
    // - `crossdoc`/`coalesce` clusters Level 1 entities across multiple documents

    let interchange = if matches!(format, OutputFormat::Brat) {
        if args.export.is_none() || !matches!(args.export_format.as_str(), "full" | "brat") {
            return Err(CliError::from(
                "--format brat requires --export DIR and the brat writer",
            ));
        }
        Some(ExportFormat::Brat)
    } else if matches!(args.export_format.as_str(), "full" | "signals" | "minimal") {
        None
    } else {
        Some(ExportFormat::from_str(&args.export_format, false).map_err(CliError::from)?)
    };
    if args.export.is_none() && args.export_format != "full" {
        return Err(CliError::from("--export-format requires --export PATH"));
    }
    // Resolve input: URL, file, text, or stdin
    let needs_source_map = matches!(
        format,
        OutputFormat::Grounded | OutputFormat::Json | OutputFormat::Jsonl
    ) || args.export.is_some()
        || args.input_source_map.is_some();
    let mapped_html = if args.html_source_spans {
        let path = args
            .file
            .as_deref()
            .ok_or("--html-source-spans requires --file")?;
        Some(MappedHtml::read(path)?)
    } else {
        None
    };
    let (mut raw_text, mut source_map, source_url, declared_language) = if let Some(html) =
        &mapped_html
    {
        (html.text.clone(), Some(html.source_map()?), None, None)
    } else if let Some(url) = &args.url {
        #[cfg(feature = "eval")]
        {
            use crate::cli::ingest::UrlResolver;
            let resolver = CompositeResolver::with_declared_language(args.detect_lang);
            let resolved = resolver
                .resolve(url)
                .map_err(|e| CliError::from(format!("Failed to fetch URL {}: {}", url, e)))?;
            let declared = resolved.metadata.get("declared_language").and_then(|tag| {
                let mut subtags = tag.trim().split('-');
                let primary = subtags.next()?;
                if !(2..=3).contains(&primary.len())
                    || !subtags.all(|part| {
                        (1..=8).contains(&part.len())
                            && part.bytes().all(|b| b.is_ascii_alphanumeric())
                    })
                {
                    return None;
                }
                Language::from_code(primary)
            });
            (
                resolved.text,
                needs_source_map.then_some(resolved.source_map),
                Some(resolved.source_url),
                declared,
            )
        }
        #[cfg(not(feature = "eval"))]
        {
            #[allow(unused_variables)]
            let _url = url;
            return Err(CliError::from(
                "URL resolution requires 'eval' feature. Enable with: cargo build --features eval",
            ));
        }
    } else if needs_source_map {
        let (text, map) = get_mapped_input_text(&args.text, args.file.as_deref(), &args.positional)
            .map_err(CliError::from)?;
        (text, Some(map), None::<String>, None::<Language>)
    } else {
        let text = get_input_text(&args.text, args.file.as_deref(), &args.positional)
            .map_err(CliError::from)?;
        (text, None, None, None)
    };

    if let (Some(path), Some(ingest)) = (&args.input_source_map, &mut source_map) {
        *ingest = input_map::compose(path, ingest, &raw_text, args.file.as_deref())
            .map_err(CliError::from)?;
    }
    // Preprocess text if requested
    let mut language = declared_language
        .filter(|_| args.detect_lang)
        .map(|language| (language, "html_declaration"));
    let infer_language = args.detect_lang && language.is_none();
    if args.clean || args.normalize || infer_language {
        let preprocessor = DocumentPreprocessor {
            clean_whitespace: args.clean,
            normalize_unicode: args.normalize,
            detect_language: infer_language,
            chunk_size: None,
        };
        let prepared =
            if let Some(upstream) = source_map.as_mut().filter(|_| args.clean || args.normalize) {
                let (prepared, step) = preprocessor
                    .prepare_mapped(&raw_text)
                    .map_err(CliError::from)?;
                *upstream = step.compose(upstream).map_err(CliError::from)?;
                prepared
            } else {
                preprocessor.prepare(&raw_text)
            };
        if let Some(detected) = prepared
            .metadata
            .get("detected_language")
            .and_then(|s| Language::from_code(s))
        {
            language = Some((detected, "text_heuristic"));
        }
        raw_text = prepared.text;
        if args.verbose >= 1 && !prepared.metadata.is_empty() {
            log_info(
                &format!("Preprocessing metadata: {:?}", prepared.metadata),
                args.quiet,
            );
        }
    }

    let text = raw_text;

    // Parse zero-shot extract types if provided
    let extract_types: Option<Vec<String>> = args.extract_types.as_ref().map(|csv| {
        csv.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    // Warn when --extract-types is given but resolves to no types (e.g. "" or ",,,")
    if let Some(ref types) = extract_types {
        if types.is_empty() && !args.quiet {
            eprintln!(
                "{} --extract-types resolved to zero types after parsing. No entities will be extracted.",
                color("33", "warning:")
            );
        }
    }

    // Conservative default relation schema (matches `anno::backends::inference` heuristics).
    const DEFAULT_RELATION_TYPES: &[&str] = &[
        "CEO_OF",
        "WORKS_FOR",
        "FOUNDED",
        "MANAGES",
        "REPORTS_TO",
        "LOCATED_IN",
        "BORN_IN",
        "LIVES_IN",
        "DIED_IN",
        "OCCURRED_ON",
        "STARTED_ON",
        "ENDED_ON",
        "PART_OF",
        "ACQUIRED",
        "MERGED_WITH",
        "PARENT_OF",
        "MARRIED_TO",
        "CHILD_OF",
        "SIBLING_OF",
    ];

    let relation_types: Vec<String> = args
        .relation_types
        .as_deref()
        .map(|csv| {
            csv.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| {
            DEFAULT_RELATION_TYPES
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        });

    let relation_threshold = relation_threshold.unwrap_or(0.55) as f32;

    let start = Instant::now();

    // If relations are requested and the backend supports `RelationExtractor`, prefer the joint
    // path so entity/relation indices remain consistent.
    let requested = super::model_routing::specific_backend(args.model);
    let (model, backend) = load_extract_model(
        requested,
        extract_types
            .as_ref()
            .is_some_and(|labels| !labels.is_empty()),
        args.extract_relations,
        |model| super::model_routing::preflight(model, false, args.extract_relations).eligible,
        ModelBackend::create_model,
    )
    .map_err(CliError::from)?;
    let mut ran_joint = false;
    let mut relation_provenance = None;
    let (mut entities, mut relation_triples) = if args.extract_relations {
        let entity_schema: Vec<&str> = match (&extract_types, requested, model) {
            (None, None, ModelBackend::Glinerel72m) => backend
                .as_zero_shot()
                .map(|ner| ner.default_types().to_vec())
                .unwrap_or_default(),
            _ => extract_types.iter().flatten().map(String::as_str).collect(),
        };
        if let Some(extractor) = backend.as_relation_extractor() {
            let rel_schema: Vec<&str> = relation_types.iter().map(String::as_str).collect();
            let (out, producer) = extractor
                .extract_with_heuristic_distance(
                    &text,
                    &entity_schema,
                    &rel_schema,
                    relation_threshold,
                    args.relation_max_span_distance,
                )
                .map_err(|e| CliError::from(format!("Relation extraction failed: {e}")))?;
            ran_joint = true;
            relation_provenance = producer;
            (out.entities, out.relations)
        } else {
            #[cfg(feature = "onnx-local")]
            if matches!(model, ModelBackend::GlinerRelex) {
                return Err(CliError::from("GLiNER-Relex relations require the joint export. Run uv run scripts/export_gliner_relex_onnx.py --joint"));
            }
            let entities = extract_mentions(
                backend.as_ref(),
                &text,
                extract_types.as_deref(),
                args.threshold,
                args.quiet,
            )?;
            (entities, Vec::new())
        }
    } else {
        let entities = extract_mentions(
            backend.as_ref(),
            &text,
            extract_types.as_deref(),
            args.threshold,
            args.quiet,
        )?;
        (entities, Vec::new())
    };

    let elapsed = start.elapsed();

    // Filter by labels/types if specified
    let mut type_filters: Vec<String> = Vec::new();
    type_filters.extend(args.labels.iter().cloned());
    if let Some(csv) = &args.types {
        for part in csv.split(',') {
            let t = part.trim();
            if !t.is_empty() {
                type_filters.push(t.to_string());
            }
        }
    }

    if args.threshold.is_some() || !type_filters.is_empty() {
        let normalized: std::collections::HashSet<String> = type_filters
            .iter()
            .map(|t| resolve_output_label(t, &entities))
            .collect();
        retain_endpoints(&mut entities, &mut relation_triples, |_, entity| {
            args.threshold
                .is_none_or(|threshold| entity.confidence >= threshold)
                && (normalized.is_empty() || normalized.contains(entity.entity_type.as_label()))
        });
    }

    // GLiNER UX: hint when zero entities returned without custom types
    #[cfg(feature = "onnx-local")]
    if entities.is_empty()
        && extract_types.is_none()
        && matches!(model, ModelBackend::Gliner | ModelBackend::GlinerMultitask)
        && !args.quiet
    {
        eprintln!(
            "{} GLiNER returned no entities. Try --extract-types \"person,organization,location\" for zero-shot extraction.",
            color("33", "hint:")
        );
    }

    // Warn about missing expected types (best-effort, non-fatal)
    if let Some(csv) = &args.expected_types {
        let mut expected: Vec<String> = Vec::new();
        for part in csv.split(',') {
            let t = part.trim();
            if !t.is_empty() {
                expected.push(t.to_string());
            }
        }

        if !expected.is_empty() {
            let present: std::collections::HashSet<&str> = entities
                .iter()
                .map(|entity| entity.entity_type.as_label())
                .collect();
            let mut missing: Vec<String> = expected
                .into_iter()
                .filter(|label| !present.contains(resolve_output_label(label, &entities).as_str()))
                .collect();

            missing.sort();
            missing.dedup();

            if !missing.is_empty() && !args.quiet {
                eprintln!(
                    "{} Expected types not found: {}",
                    color("33", "warning:"),
                    missing.join(", ")
                );
            }
        }
    }

    // If relations were requested but we didn't run a joint extractor, do heuristic relation
    // detection over the final entity list.
    if args.extract_relations && !ran_joint {
        let rel_strs: Vec<&str> = relation_types.iter().map(|s| s.as_str()).collect();
        let cfg = RelationExtractionConfig {
            threshold: Confidence::new(relation_threshold as f64),
            max_span_distance: args.relation_max_span_distance,
            extract_triggers: false,
        };
        relation_provenance = Some(anno::Provenance::from_producer(
            "relation-heuristic",
            anno::ExtractionMethod::Heuristic,
        ));
        relation_triples = extract_relation_triples_simple(&entities, &text, &rel_strs, &cfg);
    }

    // Apply relation confidence threshold (best-effort; non-fatal).
    if args.extract_relations && !relation_triples.is_empty() {
        relation_triples.retain(|r| r.confidence >= relation_threshold as f64);
    }

    // Build signals with negation/quantifier annotations, then add to doc.
    let mut signals: Vec<Signal> = entities
        .iter()
        .map(|e| {
            let mut signal = Signal::from(e).with_modality(Modality::Symbolic);
            if args.negation && is_negated_en(&text, e.start()) {
                signal = signal.negated();
            }
            if args.quantifiers {
                if let Some(q) = detect_quantifier_en(&text, e.start()) {
                    signal = signal.with_quantifier(q);
                }
            }
            signal
        })
        .collect();

    // N17: Propagate quantifiers across comma/and/or-separated entity lists.
    // If entity A has a quantifier but nearby entity B in the same sentence
    // doesn't, and they're connected by list connectors, propagate A's quantifier.
    if args.quantifiers && signals.len() > 1 {
        propagate_quantifiers_across_lists(&text, &mut signals);
    }

    // Build grounded document with validation using library method
    let mut doc = GroundedDocument::new("extract", &text);
    let validation_errors = doc.add_signals_validated_indexed(signals);
    if !validation_errors.is_empty() {
        let rejected: std::collections::HashSet<_> =
            validation_errors.iter().map(|(i, _)| *i).collect();
        retain_endpoints(&mut entities, &mut relation_triples, |i, _| {
            !rejected.contains(&i)
        });
    }
    for edge in &relation_triples {
        let endpoint = |index: usize| {
            entities
                .get(index)
                .zip(doc.signals().get(index))
                .map(|(entity, signal)| (entity.clone(), signal.id))
                .ok_or_else(|| {
                    CliError::from(format!(
                        "Relation endpoint {index} is outside the validated mention batch"
                    ))
                })
        };
        let (head, head_id) = endpoint(edge.head_idx)?;
        let (tail, tail_id) = endpoint(edge.tail_idx)?;
        let relation = anno::Relation::new(head, tail, edge.relation_type.clone(), edge.confidence);
        doc.record_relation_by_signal_ids(relation, head_id, tail_id, relation_provenance.clone())
            .map_err(|e| CliError::from(format!("Could not record grounded relation: {e}")))?;
    }
    if let Some(map) = source_map {
        doc.record_source_map(map).map_err(CliError::from)?;
    }
    // The legacy HTML record describes the deformat renderer's own coordinate system.
    if let Some(html) =
        mapped_html.filter(|html| args.input_source_map.is_none() && html.text == doc.text())
    {
        html.record(&mut doc)?;
    }

    // Report validation errors
    if !validation_errors.is_empty() && !args.quiet {
        eprintln!(
            "{} {} validation errors:",
            color("33", "warning:"),
            validation_errors.len()
        );
        for (_, err) in &validation_errors {
            eprintln!("  - {}", err);
        }
    }

    let offsets = std::cell::LazyCell::new(|| anno::offset::SpanConverter::new(&text));

    // Prepare relation JSON expansion (stable across output formats).
    let relations_out: Vec<serde_json::Value> = if args.extract_relations {
        relation_triples
            .iter()
            .filter_map(|r| {
                let head = entities.get(r.head_idx)?;
                let tail = entities.get(r.tail_idx)?;
                let mut row = serde_json::json!({
                    "head": {
                        "text": head.text,
                        "type": head.entity_type.as_label(),
                        "start": head.start(),
                        "end": head.end(),
                        "analyzed_byte_ranges": analyzed_byte_ranges(&doc.signals().get(r.head_idx)?.location, &offsets),
                    },
                    "tail": {
                        "text": tail.text,
                        "type": tail.entity_type.as_label(),
                        "start": tail.start(),
                        "end": tail.end(),
                        "analyzed_byte_ranges": analyzed_byte_ranges(&doc.signals().get(r.tail_idx)?.location, &offsets),
                    },
                    "type": r.relation_type,
                    "confidence": r.confidence,
                });
                if let Some(producer) = &relation_provenance {
                    row["provenance"] = serde_json::json!(producer);
                }
                Some(row)
            })
            .collect()
    } else {
        Vec::new()
    };

    let render_entities = || -> Result<Vec<serde_json::Value>, CliError> {
        let prefix = entity_id_prefix(&text);
        doc.signals()
            .iter()
            .map(|signal| {
                entity_json(
                    &text,
                    &prefix,
                    &offsets,
                    signal,
                    args.context_window,
                    args.include_sentence,
                )
            })
            .collect()
    };

    // Output
    match format {
        OutputFormat::Json | OutputFormat::Jsonl => {
            let entities_out = render_entities()?;
            let mut provenance = build_provenance(
                &text,
                model,
                backend.runtime_name(),
                &entities_out,
                elapsed,
                language,
                source_url.as_deref(),
            );
            provenance["runtime_model_version"] = backend.version().into();
            if let Some(producer) = &relation_provenance {
                provenance["relation_producer"] = serde_json::json!(producer);
            }
            if matches!(format, OutputFormat::Json) {
                let output = serde_json::json!({
                    "provenance": provenance,
                    "source_map": doc.source_map(),
                    "entities": entities_out,
                    "relations": relations_out,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&output).map_err(CliError::from)?
                );
            } else {
                println!(
                    "{}",
                    serde_json::json!({
                        "provenance": provenance,
                        "source_map": doc.source_map(),
                    })
                );
                for obj in entities_out {
                    println!("{}", obj);
                }
                for obj in relations_out {
                    println!("{}", serde_json::json!({ "relation": obj }));
                }
            }
        }
        OutputFormat::Tsv => {
            println!("start\tend\ttype\tconfidence\tnegated\ttext");
            for s in doc.signals() {
                let (start, end) = s.text_offsets().unwrap_or((0, 0));
                println!(
                    "{}\t{}\t{}\t{:.2}\t{}\t{}",
                    start,
                    end,
                    s.label(),
                    s.confidence,
                    s.negated,
                    s.surface()
                );
            }
            // Validate signals
            let errors = doc.validate();
            if !errors.is_empty() {
                return Err(CliError::from(format!(
                    "Signal validation failed with {} errors:\n{}",
                    errors.len(),
                    errors
                        .iter()
                        .take(5)
                        .map(|e| format!("  - {}", e))
                        .collect::<Vec<_>>()
                        .join("\n")
                )));
            }
        }
        OutputFormat::Brat => {} // Published below alongside the other interchange formats.
        OutputFormat::Grounded => {
            println!(
                "{}",
                serde_json::to_string_pretty(&doc).map_err(CliError::from)?
            );
        }
        OutputFormat::Html | OutputFormat::Tree | OutputFormat::Summary => {
            unreachable!("format was validated before extraction")
        }
        OutputFormat::Inline => {
            print_annotated_signals(&text, doc.signals());
        }
        OutputFormat::Human => {
            if args.quiet {
                for s in doc.signals() {
                    let (start, end) = s.text_offsets().unwrap_or((0, 0));
                    let neg = if s.negated { " [NEG]" } else { "" };
                    let quant = s
                        .quantifier
                        .map(|q| format!(" [{:?}]", q))
                        .unwrap_or_default();
                    println!(
                        "[{},{})\t{}\t{}{}{}",
                        start,
                        end,
                        s.label(),
                        s.surface(),
                        neg,
                        quant
                    );
                }
            } else {
                // print_signals already handles statistics at level 2+ and metadata at level 3+
                // Debug: Check if verbose is being passed correctly

                print_signals(&doc, &text, args.verbose);

                if !relations_out.is_empty() {
                    println!();
                    println!("  {}:", color("90", "Relations"));
                    for r in &relations_out {
                        let h = &r["head"];
                        let t = &r["tail"];
                        let rel = r["type"].as_str().unwrap_or("REL");
                        let conf = r["confidence"].as_f64().unwrap_or(0.0);
                        let hs = h["start"].as_u64().unwrap_or(0);
                        let he = h["end"].as_u64().unwrap_or(0);
                        let ts = t["start"].as_u64().unwrap_or(0);
                        let te = t["end"].as_u64().unwrap_or(0);
                        println!(
                            "    [{},{})->[{} {:.2}]->[{},{}): {} → {}",
                            hs,
                            he,
                            rel,
                            conf,
                            ts,
                            te,
                            h["text"].as_str().unwrap_or(""),
                            t["text"].as_str().unwrap_or("")
                        );
                    }
                }

                // Level 3+: Additional metadata (timing, model, document ID) - only if not already shown
                if args.verbose >= 3 {
                    let stats = doc.stats();
                    let text_len = text.chars().count();
                    println!();
                    println!("  {}:", color("90", "Metadata"));
                    println!("    document: {}", doc.id());
                    println!("    model: {}", model.name());
                    println!("    timing: {:.1}ms", elapsed.as_secs_f64() * 1000.0);
                    println!("    text length: {} chars", text_len);
                    if stats.signal_count > 0 {
                        println!(
                            "    signals/track: {:.1}",
                            stats.signal_count as f32 / stats.track_count.max(1) as f32
                        );
                    }
                }
            }
        }
    }

    // Export to file if requested
    if let (Some(directory), Some(writer)) = (&args.export, interchange) {
        super::export::write_extraction(&doc, args.file.as_deref(), directory.as_ref(), writer)?;
    } else if let Some(export_path) = &args.export {
        let export_data = match args.export_format.as_str() {
            "full" => serde_json::to_value(&doc).map_err(CliError::from)?,
            "signals" => {
                let signals: Vec<_> = doc.signals().to_vec();
                serde_json::json!({
                    "id": doc.id(),
                    "text": doc.text(),
                    "source_map": doc.source_map(),
                    "signals": signals
                })
            }
            "minimal" => {
                let signals: Vec<_> = doc
                    .signals()
                    .iter()
                    .map(|s| {
                        let (start, end) = s.text_offsets().unwrap_or((0, 0));
                        serde_json::json!({
                            "surface": s.surface(),
                            "label": s.label(),
                            "start": start,
                            "end": end,
                            "analyzed_byte_ranges": analyzed_byte_ranges(&s.location, &offsets),
                            "confidence": s.confidence
                        })
                    })
                    .collect();
                serde_json::json!({
                    "id": doc.id(),
                    "text": doc.text(),
                    "source_map": doc.source_map(),
                    "signals": signals
                })
            }
            _ => {
                return Err(CliError::from(format!(
                    "Invalid export format '{}'. Use: full, signals, or minimal",
                    args.export_format
                )));
            }
        };

        let json = serde_json::to_string_pretty(&export_data)
            .map_err(|e| CliError::from(format!("Failed to serialize export data: {}", e)))?;

        // Ensure parent directory exists
        if let Some(parent) = std::path::Path::new(&export_path).parent() {
            if !parent.exists() {
                fs::create_dir_all(parent).map_err(|e| {
                    CliError::from(format!(
                        "Failed to create directory for export file '{}': {}",
                        export_path, e
                    ))
                })?;
            }
        }

        fs::write(export_path, json).map_err(|e| {
            CliError::from(format!(
                "Failed to write export file '{}': {}",
                export_path, e
            ))
        })?;
        if !args.quiet {
            eprintln!(
                "{} Exported {} format to {}",
                color("32", "✓"),
                args.export_format,
                export_path
            );
        }
    }

    // Export to graph format if requested
    if let Some(graph_format_str) = args.export_graph {
        #[cfg(not(feature = "graph"))]
        {
            let _ = graph_format_str;
            return Err(CliError::from(
                "Graph export requires the 'graph' feature to be enabled.",
            ));
        }

        #[cfg(feature = "graph")]
        {
            let graph_format = match graph_format_str.to_lowercase().as_str() {
                "neo4j" | "cypher" => GraphExportFormat::Cypher,
                "networkx" | "nx" => GraphExportFormat::NetworkXJson,
                "jsonld" | "json-ld" => GraphExportFormat::JsonLd,
                _ => {
                    return Err(CliError::from(format!(
                        "Invalid graph format '{}'. Use: neo4j, networkx, or jsonld",
                        graph_format_str
                    )));
                }
            };

            let graph = if args.extract_relations && !relation_triples.is_empty() {
                let mut rels: Vec<anno::Relation> = Vec::new();
                for r in &relation_triples {
                    if let (Some(head), Some(tail)) =
                        (entities.get(r.head_idx), entities.get(r.tail_idx))
                    {
                        rels.push(anno::Relation::new(
                            head.clone(),
                            tail.clone(),
                            r.relation_type.clone(),
                            f64::from(r.confidence),
                        ));
                    }
                }
                anno::graph::entities_to_graph_document(&entities, &rels)
            } else {
                anno::graph::grounded_to_graph_document(&doc)
            };
            let graph_output = graph.export(graph_format);

            // Output graph to stdout (always print to stdout for graph export)
            // Note: If user wants to save to file, they can use shell redirection: --export-graph neo4j > output.cypher
            if !args.quiet {
                eprintln!(
                    "{} Exported graph ({} nodes, {} edges) in {} format",
                    color("32", "✓"),
                    graph.node_count(),
                    graph.edge_count(),
                    graph_format_str
                );
            }
            println!("{}", graph_output);
        }
    }

    Ok(())
}

/// Keep relation indices in the same coordinate system as the output entities.
fn retain_endpoints(
    entities: &mut Vec<anno::Entity>,
    relations: &mut Vec<anno::RelationTriple>,
    mut keep: impl FnMut(usize, &anno::Entity) -> bool,
) {
    let mut mapping = Vec::with_capacity(entities.len());
    let mut next = 0;
    entities.retain(|entity| {
        let kept = keep(mapping.len(), entity);
        mapping.push(kept.then_some(next));
        next += usize::from(kept);
        kept
    });
    relations.retain_mut(|relation| {
        let (Some(Some(head)), Some(Some(tail))) = (
            mapping.get(relation.head_idx),
            mapping.get(relation.tail_idx),
        ) else {
            return false;
        };
        relation.head_idx = *head;
        relation.tail_idx = *tail;
        true
    });
}

fn validate_confidence_threshold(flag: &str, value: Option<f64>) -> Result<(), CliError> {
    if let Some(value) = value {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(CliError::from(format!(
                "{flag} must be a finite value between 0.0 and 1.0"
            )));
        }
    }
    Ok(())
}

/// Preserve the model's label inventory (for example, GPE alongside LOC).
/// Fall back to legacy aliases when the model returned no literal match.
fn resolve_output_label(requested: &str, entities: &[anno::Entity]) -> String {
    entities
        .iter()
        .map(|entity| entity.entity_type.as_label())
        .find(|label| label.eq_ignore_ascii_case(requested))
        .map(str::to_owned)
        .unwrap_or_else(|| {
            anno::EntityType::from_label(requested)
                .as_label()
                .to_owned()
        })
}

/// Apply caller-supplied labels and thresholds at inference time when supported.
fn extract_mentions(
    model: &dyn anno::Model,
    text: &str,
    custom_types: Option<&[String]>,
    threshold: Option<f64>,
    quiet: bool,
) -> Result<Vec<anno::Entity>, CliError> {
    if let Some(extractor) = model.as_zero_shot() {
        if custom_types.is_some() || threshold.is_some() {
            let labels =
                custom_types.map(|types| types.iter().map(String::as_str).collect::<Vec<_>>());
            return extractor
                .extract_with_types(
                    text,
                    labels
                        .as_deref()
                        .unwrap_or_else(|| extractor.default_types()),
                    threshold
                        .map(|value| value as f32)
                        .unwrap_or_else(|| extractor.default_threshold()),
                )
                .map_err(|error| CliError::from(format!("Zero-shot extraction failed: {error}")));
        }
    } else if custom_types.is_some() && !quiet {
        eprintln!(
            "warning: {} ignores custom entity types.",
            model.runtime_name()
        );
    }
    model
        .extract_entities(text, None)
        .map_err(|error| CliError::from(format!("Extraction failed: {error}")))
}

fn get_context_window(text: &str, start: usize, end: usize, window: usize) -> (String, String) {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    if start > len || end > len || start > end {
        return (String::new(), String::new());
    }

    let ctx_start = start.saturating_sub(window);
    let ctx_end = (end + window).min(len);

    let before: String = chars[ctx_start..start].iter().collect();
    let after: String = chars[end..ctx_end].iter().collect();
    (before, after)
}

fn get_sentence_for_span(text: &str, start: usize, end: usize) -> String {
    // Heuristic: find the nearest sentence boundary punctuation around the span.
    // Unicode-safe: operate in character space.
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    if start > len || end > len || start > end {
        return String::new();
    }
    if len == 0 {
        return String::new();
    }

    let is_boundary = |c: char| matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '\n');

    // Search backward for a boundary; start the sentence after it.
    let mut sent_start = 0usize;
    for i in (0..start.min(len)).rev() {
        if is_boundary(chars[i]) {
            sent_start = (i + 1).min(len);
            break;
        }
    }

    // Search forward for a boundary; end the sentence at it (inclusive).
    let mut sent_end = len;
    for (i, &ch) in chars.iter().enumerate().skip(end.min(len)) {
        if is_boundary(ch) {
            sent_end = (i + 1).min(len);
            break;
        }
    }

    chars[sent_start..sent_end]
        .iter()
        .collect::<String>()
        .trim()
        .to_string()
}

pub(super) fn entity_id_prefix(text: &str) -> Xxh3Default {
    let mut prefix = Xxh3Default::new();
    prefix.update(text.as_bytes());
    prefix
}

pub(super) fn compute_entity_id(
    prefix: &Xxh3Default,
    surface: &str,
    label: &str,
    start: usize,
    end: usize,
) -> String {
    // Preserve the original byte stream while sharing its document prefix.
    let mut hasher = prefix.clone();
    hasher.update(surface.as_bytes());
    hasher.update(label.as_bytes());
    hasher.update(&start.to_le_bytes());
    hasher.update(&end.to_le_bytes());
    format!("xxh3:{:016x}", hasher.digest())
}

/// Preserve the covered components of an occurrence in analyzed UTF-8 byte coordinates.
fn analyzed_byte_ranges(
    location: &Location,
    offsets: &anno::offset::SpanConverter,
) -> Vec<std::ops::Range<usize>> {
    let bytes = |start, end| offsets.char_to_byte(start)..offsets.char_to_byte(end);
    match location {
        Location::Text { start, end } => std::iter::once(bytes(*start, *end)).collect(),
        Location::Discontinuous { segments } => {
            segments.iter().map(|&(a, b)| bytes(a, b)).collect()
        }
    }
}

/// Render one emitted signal for JSON and JSONL output.
///
/// `Signal::from(&Entity)` preserves entity provenance, so taking it from the
/// emitted signal keeps this metadata aligned with filtering and validation.
fn entity_json(
    text: &str,
    prefix: &Xxh3Default,
    offsets: &anno::offset::SpanConverter,
    signal: &Signal<Location>,
    context_window: Option<usize>,
    include_sentence: bool,
) -> Result<serde_json::Value, CliError> {
    let (start, end) = signal.text_offsets().unwrap_or((0, 0));
    let mut obj = serde_json::json!({
        "id": compute_entity_id(prefix, signal.surface(), signal.label(), start, end),
        "text": signal.surface(),
        "type": signal.label(),
        "start": start,
        "end": end,
        "analyzed_byte_ranges": analyzed_byte_ranges(&signal.location, offsets),
        "confidence": signal.confidence,
        "negated": signal.negated,
        "quantifier": signal.quantifier.map(|q| format!("{:?}", q)),
    });

    if let Some(provenance) = &signal.provenance {
        obj["provenance"] = serde_json::to_value(provenance).map_err(CliError::from)?;
    }

    if let Some(window) = context_window {
        let (before, after) = get_context_window(text, start, end, window);
        obj["context_before"] = serde_json::Value::String(before);
        obj["context_after"] = serde_json::Value::String(after);
    }

    if include_sentence {
        obj["sentence"] = serde_json::Value::String(get_sentence_for_span(text, start, end));
    }

    Ok(obj)
}

fn build_provenance(
    text: &str,
    model: ModelBackend,
    runtime_model: &str,
    entities: &[serde_json::Value],
    elapsed: std::time::Duration,
    language: Option<(Language, &'static str)>,
    source_url: Option<&str>,
) -> serde_json::Value {
    // Result hash mirrors eval/property_tests.rs: sorted, order-independent, deterministic.
    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct HashEnt {
        text: String,
        entity_type: String,
        start: usize,
        end: usize,
    }

    let mut ents: Vec<HashEnt> = entities
        .iter()
        .filter_map(|e| {
            Some(HashEnt {
                text: e.get("text")?.as_str()?.to_string(),
                entity_type: e.get("type")?.as_str()?.to_string(),
                start: e.get("start")?.as_u64()? as usize,
                end: e.get("end")?.as_u64()? as usize,
            })
        })
        .collect();

    ents.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.entity_type.cmp(&b.entity_type))
            .then_with(|| a.text.cmp(&b.text))
    });

    let mut data = Vec::new();
    data.extend_from_slice(text.as_bytes());
    for e in &ents {
        data.extend_from_slice(e.text.as_bytes());
        data.extend_from_slice(e.entity_type.as_bytes());
        data.extend_from_slice(&e.start.to_le_bytes());
        data.extend_from_slice(&e.end.to_le_bytes());
    }
    let result_hash = format!("xxh3:{:016x}", xxh3_64(&data));

    let confs: Vec<f64> = entities
        .iter()
        .filter_map(|e| e.get("confidence").and_then(|v| v.as_f64()))
        .collect();
    let confidence_stats = compute_confidence_stats(&confs);

    let mut prov = serde_json::json!({
        "model": model.name(),
        "runtime_model": runtime_model,
        "text_chars": text.chars().count(),
        "entity_count": ents.len(),
        "elapsed_ms": (elapsed.as_secs_f64() * 1000.0),
        "result_hash": result_hash,
        "text_hash": format!("xxh3:{:016x}", xxh3_64(text.as_bytes())),
        "confidence_stats": confidence_stats,
    });
    if let Some(checkpoint) = model.checkpoint_override() {
        prov["checkpoint"] = checkpoint.to_string_lossy().as_ref().into();
    }
    if let Some(url) = source_url {
        prov["source_url"] = url.into();
    }
    if let Some((lang, origin)) = language {
        prov["language_source"] = origin.into();
        prov["language"] = serde_json::Value::String(lang.to_string());
    }
    let entity_sources: std::collections::BTreeSet<&str> = entities
        .iter()
        .filter_map(|entity| {
            entity
                .pointer("/provenance/source")
                .and_then(|value| value.as_str())
        })
        .collect();
    if !entity_sources.is_empty() {
        prov["entity_sources"] = serde_json::json!(entity_sources);
    }
    prov
}

fn compute_confidence_stats(confs: &[f64]) -> serde_json::Value {
    if confs.is_empty() {
        return serde_json::json!({
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std_dev": 0.0,
            "min": 0.0,
            "max": 0.0,
        });
    }

    let mut sorted = confs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let count = sorted.len();
    let sum: f64 = sorted.iter().sum();
    let mean = sum / count as f64;
    let median = if count % 2 == 1 {
        sorted[count / 2]
    } else {
        (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0
    };
    let var = sorted
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / count as f64;
    let std_dev = var.sqrt();

    serde_json::json!({
        "count": count,
        "mean": mean,
        "median": median,
        "std_dev": std_dev,
        "min": sorted.first().copied().unwrap_or(0.0),
        "max": sorted.last().copied().unwrap_or(0.0),
    })
}

/// Propagate quantifiers across comma/and/or-separated entity lists.
///
/// If "At least three companies, including Apple and Microsoft" has a
/// quantifier on "Apple" (from the lookback window) but not on "Microsoft"
/// (too far away), propagate Apple's quantifier to Microsoft because they
/// are connected by list connectors within the same sentence.
fn propagate_quantifiers_across_lists(text: &str, signals: &mut [Signal]) {
    let chars: Vec<char> = text.chars().collect();
    let text_len = chars.len();

    // Work with indices into the signals slice.
    // Group signals by sentence: find sentence boundaries around each signal.
    // Then within each sentence, propagate quantifiers across list-connected entities.

    // For each signal pair (i, j) where i < j and both are in range:
    for i in 0..signals.len() {
        if signals[i].quantifier.is_none() {
            continue;
        }
        let q = signals[i].quantifier.unwrap();
        let (i_start, _i_end) = signals[i].text_offsets().unwrap_or((0, 0));

        for j in (i + 1)..signals.len() {
            if signals[j].quantifier.is_some() {
                continue; // Already has a quantifier
            }
            let (j_start, j_end) = signals[j].text_offsets().unwrap_or((0, 0));

            // Must be within 120 chars of each other
            if j_start.saturating_sub(i_start) > 120 {
                break; // Sorted by position, no point checking further
            }

            // Check no sentence boundary between them
            let between_start = i_start.min(j_start);
            let between_end = j_end.max(i_start).min(text_len);
            let between: String = chars[between_start..between_end].iter().collect();
            if between.contains(". ") || between.contains("! ") || between.contains("? ") {
                break; // Different sentence
            }

            // Check for list connectors between the entities
            let gap_start = signals[i].text_offsets().map(|(_, e)| e).unwrap_or(0);
            let gap_end = j_start.min(text_len);
            if gap_start < gap_end && gap_end <= text_len {
                let gap: String = chars[gap_start..gap_end].iter().collect();
                let gap_lower = gap.to_lowercase();
                if gap_lower.contains(',')
                    || gap_lower.contains(" and ")
                    || gap_lower.contains(" or ")
                {
                    signals[j].quantifier = Some(q);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_model_selection_preserves_explicit_models_and_ordinary_defaults() {
        let model = load_extract_model(
            Some(ModelBackend::Pattern),
            true,
            true,
            |_| panic!("explicit models bypass automatic preflight"),
            |backend| Ok(backend.name()),
        )
        .unwrap();
        assert_eq!(model.1, "pattern");
        for (custom, relations, message) in [
            (false, false, "requires a trained neural model"),
            (
                true,
                false,
                "Custom entity labels require a zero-shot model",
            ),
            (true, true, "requires a prepared joint model"),
        ] {
            let error = load_extract_model(
                None,
                custom,
                relations,
                |b| matches!(b, ModelBackend::Stacked),
                |_| Ok(()),
            )
            .unwrap_err();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn extract_model_selection_uses_ready_workers_and_retries_initialization_failures() {
        use ModelBackend::*;
        let load = |backend: ModelBackend| Ok(backend.name());
        assert_eq!(
            load_extract_model(None, true, false, |_| true, load)
                .unwrap()
                .1,
            "otter-cross"
        );
        assert_eq!(
            load_extract_model(None, true, true, |_| true, load)
                .unwrap()
                .1,
            "glinerel-72m"
        );
        assert_eq!(
            load_extract_model(None, false, true, |_| true, load)
                .unwrap()
                .1,
            "glinerel-72m"
        );
        #[cfg(feature = "gliner2-fastino")]
        {
            let ready = |b| matches!(b, Gliner25 | Gliner);
            assert_eq!(
                load_extract_model(None, true, false, ready, load)
                    .unwrap()
                    .1,
                "gliner25"
            );
            assert!(load_extract_model(None, true, true, ready, load).is_err());
        }
        let mut attempts = Vec::new();
        let (_, result) = load_extract_model(
            None,
            true,
            false,
            |_| true,
            |backend| {
                attempts.push(backend.name());
                if matches!(backend, OtterBi) {
                    Ok(backend.name())
                } else {
                    Err("fixture worker unavailable".into())
                }
            },
        )
        .unwrap();
        assert_eq!(result, "otter-bi");
        assert_eq!(attempts, ["otter-cross", "otter-bi"]);
        #[cfg(feature = "onnx-local")]
        {
            assert_eq!(
                load_extract_model(
                    None,
                    true,
                    true,
                    |b| matches!(b, GlinerRelex | OtterCross),
                    load
                )
                .unwrap()
                .1,
                "gliner-relex"
            );
            assert_eq!(
                load_extract_model(None, true, false, |b| matches!(b, Gliner), load)
                    .unwrap()
                    .1,
                "gliner"
            );
        }
    }

    #[test]
    fn literal_output_label_precedes_legacy_alias() {
        let loc = anno::EntityType::Location;
        let gpe = anno::EntityType::custom("GPE", loc.category());
        let entities = [
            anno::Entity::new("A", loc, 0, 1, 1.0),
            anno::Entity::new("B", gpe, 2, 3, 1.0),
        ];
        assert_eq!(resolve_output_label("gpe", &entities), "GPE");
        assert_eq!(resolve_output_label("gpe", &entities[..1]), "LOC");
    }

    #[test]
    fn flat_output_keeps_discontinuous_analyzed_byte_ranges() {
        let offsets = anno::offset::SpanConverter::new("🦊É and 雨");
        let location = Location::Discontinuous {
            segments: vec![(1, 2), (7, 8)],
        };
        assert_eq!(
            analyzed_byte_ranges(&location, &offsets),
            vec![4..6, 11..14]
        );
    }

    #[test]
    fn relation_endpoints_survive_threshold_and_source_validation() {
        let text = "A B C D";
        let mut entities = vec![
            anno::Entity::new("A", anno::EntityType::Person, 0, 1, 0.2),
            anno::Entity::new("B", anno::EntityType::Person, 2, 3, 0.9),
            anno::Entity::new("X", anno::EntityType::Person, 4, 5, 0.9),
            anno::Entity::new("D", anno::EntityType::Person, 6, 7, 0.9),
        ];
        let edge = |head_idx, tail_idx| anno::RelationTriple {
            head_idx,
            tail_idx,
            relation_type: "knows".into(),
            confidence: Confidence::new(1.0),
        };
        let mut relations = vec![edge(1, 3), edge(0, 3), edge(2, 3)];
        retain_endpoints(&mut entities, &mut relations, |_, entity| {
            entity.confidence >= 0.5
        });
        let mut doc = GroundedDocument::new("test", text);
        let rejected =
            doc.add_signals_validated_indexed(entities.iter().map(Signal::from).collect());
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].0, 1);
        retain_endpoints(&mut entities, &mut relations, |i, _| i != rejected[0].0);
        assert_eq!(relations.len(), 1);
        let edge = &relations[0];
        assert_eq!(entities[edge.head_idx].text, "B");
        assert_eq!(entities[edge.tail_idx].text, "D");
        assert_eq!(doc.signals()[edge.head_idx].surface, "B");
        assert_eq!(doc.signals()[edge.tail_idx].surface, "D");
    }

    #[test]
    fn test_propagate_quantifiers_basic() {
        use anno::core::grounded::{Location, Modality, Quantifier, Signal};
        use anno::Entity;

        let text = "At least three companies, including Apple and Microsoft, bid on the contract.";
        // Apple at offset 36..41, Microsoft at 46..55
        let apple = Entity::new("Apple", anno::EntityType::Organization, 36, 41, 0.9);
        let msft = Entity::new("Microsoft", anno::EntityType::Organization, 46, 55, 0.9);

        let mut signals = vec![
            Signal::from(&apple)
                .with_modality(Modality::Symbolic)
                .with_quantifier(Quantifier::Approximate),
            Signal::from(&msft).with_modality(Modality::Symbolic),
        ];

        propagate_quantifiers_across_lists(text, &mut signals);
        assert_eq!(
            signals[1].quantifier,
            Some(Quantifier::Approximate),
            "Microsoft should inherit Approximate from Apple"
        );
    }

    #[test]
    fn test_propagate_quantifiers_no_cross_sentence() {
        use anno::core::grounded::{Location, Modality, Quantifier, Signal};
        use anno::Entity;

        let text = "Every employee attended. Bob was late.";
        let employee = Entity::new("employee", anno::EntityType::Person, 6, 14, 0.9);
        let bob = Entity::new("Bob", anno::EntityType::Person, 24, 27, 0.9);

        let mut signals = vec![
            Signal::from(&employee)
                .with_modality(Modality::Symbolic)
                .with_quantifier(Quantifier::Universal),
            Signal::from(&bob).with_modality(Modality::Symbolic),
        ];

        propagate_quantifiers_across_lists(text, &mut signals);
        assert_eq!(
            signals[1].quantifier, None,
            "Bob should not inherit quantifier across sentence boundary"
        );
    }

    #[test]
    fn test_get_context_window_basic() {
        let text = "Hello world, this is a test.";
        // "world" is at indices 6..11
        // window=5 means: before = chars[1..6] = "ello ", after = chars[11..16] = ", thi"
        let (before, after) = get_context_window(text, 6, 11, 5);
        assert_eq!(before, "ello ");
        assert_eq!(after, ", thi");
    }

    #[test]
    fn test_get_context_window_at_start() {
        let text = "Hello world";
        let (before, after) = get_context_window(text, 0, 5, 10);
        assert_eq!(before, "");
        assert_eq!(after, " world");
    }

    #[test]
    fn test_get_context_window_at_end() {
        let text = "Hello world";
        let (before, after) = get_context_window(text, 6, 11, 10);
        assert_eq!(before, "Hello ");
        assert_eq!(after, "");
    }

    #[test]
    fn test_get_sentence_for_span() {
        let text = "First sentence. Second sentence. Third.";
        let sentence = get_sentence_for_span(text, 16, 22);
        assert_eq!(sentence, "Second sentence.");
    }

    #[test]
    fn test_get_sentence_for_span_at_boundary() {
        let text = "Only one sentence here";
        let sentence = get_sentence_for_span(text, 5, 8);
        assert_eq!(sentence, "Only one sentence here");
    }

    #[test]
    fn shared_entity_id_prefix_preserves_legacy_bytes() {
        for padding in [0, 1, 16, 128, 240, 256, 1024, 10000] {
            let text = format!("É 🦊 É{}", "x".repeat(padding));
            let prefix = entity_id_prefix(&text);
            for (surface, label, start, end) in [
                ("É", "PER", 0usize, 1usize),
                ("🦊", "动物", 2, 3),
                ("É", "PER", 4, 5),
            ] {
                let mut legacy = text.as_bytes().to_vec();
                legacy.extend_from_slice(surface.as_bytes());
                legacy.extend_from_slice(label.as_bytes());
                legacy.extend_from_slice(&start.to_le_bytes());
                legacy.extend_from_slice(&end.to_le_bytes());
                assert_eq!(
                    compute_entity_id(&prefix, surface, label, start, end),
                    format!("xxh3:{:016x}", xxh3_64(&legacy))
                );
            }
        }
    }

    #[test]
    fn test_compute_entity_id_deterministic() {
        let text = "Test text";
        let id1 = compute_entity_id(&entity_id_prefix(text), "Test", "PER", 0, 4);
        let id2 = compute_entity_id(&entity_id_prefix(text), "Test", "PER", 0, 4);
        assert_eq!(id1, id2);
    }

    #[test]
    fn test_compute_entity_id_different_for_different_spans() {
        let text = "Test text";
        let id1 = compute_entity_id(&entity_id_prefix(text), "Test", "PER", 0, 4);
        let id2 = compute_entity_id(&entity_id_prefix(text), "text", "PER", 5, 9);
        assert_ne!(id1, id2);
    }

    #[test]
    fn test_confidence_stats_empty() {
        let stats = compute_confidence_stats(&[]);
        assert_eq!(stats["count"], 0);
        assert_eq!(stats["mean"], 0.0);
    }

    #[test]
    fn test_confidence_stats_single() {
        let stats = compute_confidence_stats(&[0.8]);
        assert_eq!(stats["count"], 1);
        assert_eq!(stats["mean"], 0.8);
        assert_eq!(stats["median"], 0.8);
    }

    #[test]
    fn test_confidence_stats_multiple() {
        let stats = compute_confidence_stats(&[0.5, 0.7, 0.9]);
        assert_eq!(stats["count"], 3);
        let mean = stats["mean"].as_f64().unwrap();
        assert!((mean - 0.7).abs() < 0.001);
        assert_eq!(stats["median"], 0.7);
    }

    #[test]
    fn test_extract_args_parse_extract_types() {
        // Verify the extract_types field parses correctly from CSV
        let csv = "DRUG,SYMPTOM,CONDITION";
        let types: Vec<String> = csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(types, vec!["DRUG", "SYMPTOM", "CONDITION"]);
    }

    #[test]
    fn test_extract_args_parse_extract_types_with_spaces() {
        let csv = " DRUG , SYMPTOM , CONDITION ";
        let types: Vec<String> = csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(types, vec!["DRUG", "SYMPTOM", "CONDITION"]);
    }

    #[test]
    fn test_extract_args_parse_extract_types_empty_parts() {
        let csv = "DRUG,,SYMPTOM,";
        let types: Vec<String> = csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(types, vec!["DRUG", "SYMPTOM"]);
    }

    /// JSON and JSONL entity fields must be identical (regression: JSONL was missing quantifier)
    #[test]
    fn json_and_jsonl_entity_fields_match() {
        use anno::core::grounded::{Location, Signal};

        let signal = Signal::new(
            anno::SignalId::ZERO,
            Location::Text { start: 0, end: 5 },
            "Alice".to_string(),
            anno::TypeLabel::from("PER"),
            0.95,
        );

        // Build JSON entity (same logic as --format json)
        let (start, end) = signal.text_offsets().unwrap_or((0, 0));
        let json_entity = serde_json::json!({
            "id": compute_entity_id(&entity_id_prefix("Alice met Bob."), signal.surface(), signal.label(), start, end),
            "text": signal.surface(),
            "type": signal.label(),
            "start": start,
            "end": end,
            "confidence": signal.confidence,
            "negated": signal.negated,
            "quantifier": signal.quantifier.map(|q| format!("{:?}", q)),
        });

        // Build JSONL entity (same logic as --format jsonl)
        let jsonl_entity = serde_json::json!({
            "id": compute_entity_id(&entity_id_prefix("Alice met Bob."), signal.surface(), signal.label(), start, end),
            "text": signal.surface(),
            "type": signal.label(),
            "start": start,
            "end": end,
            "confidence": signal.confidence,
            "negated": signal.negated,
            "quantifier": signal.quantifier.map(|q| format!("{:?}", q)),
        });

        let json_keys: std::collections::BTreeSet<String> =
            json_entity.as_object().unwrap().keys().cloned().collect();
        let jsonl_keys: std::collections::BTreeSet<String> =
            jsonl_entity.as_object().unwrap().keys().cloned().collect();
        assert_eq!(
            json_keys, jsonl_keys,
            "JSON and JSONL entity fields must be identical"
        );
    }
}
