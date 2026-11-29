//! CLI argument parsing and structure definitions

use clap::{Parser, Subcommand, ValueEnum};

use crate::cli::commands;

/// Information extraction CLI (NER + coreference).
#[derive(Parser)]
#[command(name = "anno")]
#[command(
    author,
    version,
    about = "Information extraction CLI (NER + coreference)",
    long_about = r#"
anno - Information extraction from text

EXAMPLES:
  anno extract --text "Lynn Conway worked at IBM and Xerox PARC in California."
  anno extract --model gliner --extract-types "DRUG,SYMPTOM" \
    --text "Aspirin can treat headaches and reduce fever."
  anno extract --extract-relations --relation-types "FOUNDED,WORKS_FOR" \
    --text "Steve Jobs founded Apple in 1976."
  anno debug --model heuristic --coref -t "Marie Curie moved to Paris. Marie Curie later returned."
  anno batch --dir ./docs --output ./results --format json
  anno models list
  anno info

OFFLINE:
  anno models download gliner       # prefetch weights in an ONNX build
  ANNO_NO_DOWNLOADS=1 anno ...      # cached-only mode

Run `anno help <command>` for details on any subcommand.
"#
)]
#[command(propagate_version = true)]
pub struct Cli {
    /// The subcommand to execute.
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Named profile for compatible workflow commands. Explicit flags win. See anno config show NAME.
    #[arg(long, global = true, value_name = "NAME")]
    pub config: Option<String>,

    /// Color output mode
    #[arg(long, global = true, default_value = "auto", value_name = "WHEN")]
    pub color: ColorMode,

    /// Text to extract entities from (shorthand for `anno extract`). Use `--` before command-like text.
    #[arg(trailing_var_arg = true)]
    pub text: Vec<String>,
}

/// The positional text shorthand also accepts command-looking words. Only claim
/// calls with the shape of an unavailable command. An explicit `--` before
/// the first word always leaves the remaining arguments to the text shorthand.
#[cfg(not(feature = "eval"))]
pub fn unavailable_eval_command(mut args: &[std::ffi::OsString]) -> Option<&str> {
    // Skip global options before checking the command name.
    while let Some(first) = args.first().and_then(|arg| arg.to_str()) {
        if first == "--config" {
            args.get(1)?;
            args = &args[2..];
            continue;
        }
        if first.starts_with("--config=") {
            args = &args[1..];
            continue;
        }
        let value = if first == "--color" {
            let value = args.get(1)?.to_str()?;
            args = &args[2..];
            value
        } else if let Some(value) = first.strip_prefix("--color=") {
            args = &args[1..];
            value
        } else {
            break;
        };
        ColorMode::from_str(value, false).ok()?;
    }
    let help = args.first().is_some_and(|arg| arg == "help");
    if help {
        args = &args[1..];
    }
    let (name, tail) = args.split_first()?;
    let name = name.to_str()?;
    let action = tail.first().and_then(|arg| arg.to_str());
    let command_argument = match name {
        "history" => matches!(
            action,
            Some(
                "stats"
                    | "recent"
                    | "best"
                    | "range"
                    | "compare"
                    | "backends"
                    | "datasets"
                    | "rebuild"
            )
        ),
        "sampler" | "muxer" => matches!(
            action,
            Some("eligibility" | "stats" | "decisions" | "decide" | "run" | "regress")
        ),
        // A single positional argument to cross-doc names its input directory.
        "cross-doc" | "coalesce" => tail.len() == 1,
        "benchmark" | "bench" => false,
        _ => return None,
    };
    let has_option = tail
        .iter()
        .any(|arg| arg.as_encoded_bytes().starts_with(b"-"));
    (help || tail.is_empty() || has_option || command_argument || action == Some("help"))
        .then_some(name)
}

/// When to colorize output.
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum ColorMode {
    /// Colorize when stdout is a terminal
    #[default]
    Auto,
    /// Always colorize
    Always,
    /// Never colorize
    Never,
}

/// Available CLI commands.
#[derive(Subcommand)]
pub enum Commands {
    /// Extract entities from text
    #[command(visible_alias = "x")]
    Extract(crate::cli::commands::ExtractArgs),

    /// Link mentions against supplied catalog candidates with the ReLiK reader
    Relik(commands::relik::RelikArgs),

    /// Score directed relations between supplied entity clusters in a document
    Glidre(commands::glidre::GlidreArgs),

    /// Retrieve, rerank or import multilingual historical Wikidata links
    Mhel(commands::mhel::MhelArgs),

    /// Resolve coreference with the CorPipe one-stage checkpoint
    Corpipe(commands::corpipe::CorpipeArgs),

    /// Extract a schema-constrained entity and relation graph with GLiNER2.5 JointIE
    Joint(commands::joint::JointArgs),

    /// Generate HTML debug visualization
    #[command(visible_alias = "d")]
    Debug(commands::DebugArgs),

    /// Discover and render dataset studies, compare paired runs, and inspect evaluation errors or overlapping spans
    Viz(commands::viz::VizArgs),

    /// Evaluate predictions against gold annotations
    #[command(visible_alias = "e")]
    Eval(commands::EvalArgs),

    /// Validate JSONL annotation files
    #[command(visible_alias = "v")]
    Validate(commands::ValidateArgs),

    /// Deep analysis with multiple models
    #[command(visible_alias = "a")]
    Analyze(commands::AnalyzeArgs),

    /// Deliver and review grounded documents in a durable local corpus
    Corpus(commands::corpus::CorpusArgs),

    /// Browse datasets, inspect recorded evidence, and evaluate extraction models
    #[command(visible_alias = "ds")]
    Dataset(commands::DatasetArgs),

    /// Comprehensive evaluation across all task-dataset-backend combinations
    #[command(visible_alias = "bench")]
    #[cfg(feature = "eval")]
    Benchmark(commands::BenchmarkArgs),

    /// Inspect sampler history from the randomized matrix sampler harness
    #[cfg(feature = "eval")]
    #[command(name = "sampler", visible_alias = "muxer")]
    Muxer(commands::MuxerArgs),

    /// Show model and version info
    #[command(visible_alias = "i")]
    Info,

    /// List and compare available models
    Models(commands::ModelsArgs),

    /// Import constituency parses from a parser JSON document
    Parse(commands::ParseArgs),

    /// Cross-document entity coalescing: cluster entities across multiple documents
    #[command(visible_alias = "coalesce")]
    #[cfg(feature = "eval")]
    CrossDoc(commands::CrossDocArgs),

    /// Enhance entities with additional metadata
    Enhance(commands::EnhanceArgs),

    /// Full processing pipeline
    #[command(visible_alias = "p")]
    Pipeline(commands::PipelineArgs),

    /// Query and filter entities/clusters
    #[command(visible_alias = "q")]
    Query(commands::QueryArgs),

    /// Compare documents, models, or clusters
    Compare(commands::CompareArgs),

    /// Manage cache for extraction results
    Cache(commands::CacheArgs),

    /// Query evaluation history
    #[cfg(feature = "eval")]
    History(commands::HistoryArgs),

    /// Save, list and inspect named workflow profiles
    Config(commands::ConfigArgs),

    /// Batch process multiple documents efficiently
    #[command(visible_alias = "b")]
    Batch(commands::BatchArgs),

    /// Privacy: detect and redact PII
    #[command(visible_alias = "priv")]
    Privacy(commands::PrivacyArgs),

    /// Watch directory for incremental processing
    #[command(visible_alias = "w")]
    Watch(commands::WatchArgs),

    /// Domain shift detection
    Domain(commands::DomainArgs),

    /// Explain why entities were extracted
    Explain(commands::ExplainArgs),

    /// Analyze singleton coreference clusters
    Singleton(commands::SingletonArgs),

    /// Export annotations to different formats (brat, CoNLL, JSONL, etc.)
    #[command(visible_alias = "ex")]
    Export(commands::ExportArgs),

    /// Generate shell completions
    Completions {
        /// Shell to generate completions for
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}

/// Model backend selection
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
pub enum ModelBackend {
    // === Always Available (Zero Dependencies) ===
    /// Regex matching only (dates, emails, etc.)
    #[value(alias = "regex")]
    Pattern,
    /// Heuristic NER (persons, orgs, locs via capitalization + context)
    #[value(alias = "statistical")]
    Heuristic,
    /// Minimal heuristic (low complexity experiment)
    Minimal,
    /// Follow the command's automatic model selection
    Auto,
    /// Default stack combines pattern and heuristic layers with available ONNX models
    #[default]
    Stacked,
    /// Trained CRF sequence labeling. Set ANNO_CRF_MODEL_PATH to use a local JSON checkpoint.
    Crf,
    /// Hidden Markov Model (classical statistical)
    Hmm,
    /// Ensemble: weighted voting across multiple backends
    Ensemble,
    /// Deprecated hand-written CRF for replaying historical results. Use crf for a trained baseline.
    #[value(alias = "heuristic-crf")]
    HeuristicCrf,
    /// TPLinker: joint entity-relation extraction
    #[value(alias = "tplink")]
    Tplinker,
    /// Universal NER: LLM-based zero-shot (requires API key)
    #[value(alias = "universal-ner", hide = true)]
    UniversalNer,
    /// French-specific heuristic NER (orgs, addresses, dates, intl IBANs)
    #[cfg(feature = "heuristic-fr")]
    #[value(alias = "heuristic_fr")]
    HeuristicFr,

    /// Otter cross-encoder for prompted multilingual NER
    #[value(name = "otter-cross")]
    OtterCross,
    /// Otter bi-encoder for prompted multilingual NER
    #[value(name = "otter-bi")]
    OtterBi,
    /// Kniv English named entities and within-window facts
    #[value(name = "kniv")]
    Kniv,
    /// GLiNEREL-72m prompted entity and directed relation extraction via a CPU Python worker
    #[value(name = "glinerel-72m")]
    Glinerel72m,
    /// AdaptNER Arabic nested entities (Wojood label inventory)
    #[cfg(feature = "onnx-local")]
    #[value(name = "adaptner")]
    Adaptner,
    /// GLiNER2 multilingual PII extraction with the Fastino ONNX backend
    #[cfg(feature = "gliner2-fastino")]
    #[value(name = "gliner2-pii")]
    Gliner2Pii,

    // === ONNX Feature Required ===
    /// GLiNER via ONNX (enabled by default; disable with --no-default-features)
    #[cfg(feature = "onnx-local")]
    Gliner,
    /// GLiNER multi-task (NER + classification + structure)
    #[cfg(feature = "onnx-local")]
    GlinerMultitask,
    /// GLiNER2.5 multilingual boundary NER (local FP32 export via GLINER25_MODEL_DIR)
    #[cfg(feature = "gliner2-fastino")]
    Gliner25,
    /// NuNER
    #[cfg(feature = "onnx-local")]
    Nuner,
    /// W2NER for nested entities
    #[cfg(feature = "onnx-local")]
    W2ner,
    /// ONNX token classification with checkpoint-defined labels. Set BERT_ONNX_MODEL_PATH to a prepared directory.
    #[cfg(feature = "onnx-local")]
    #[value(alias = "bert")]
    BertOnnx,
    /// DeBERTa-v3 NER (export: uv run scripts/export_deberta_ner_to_onnx.py)
    #[cfg(feature = "onnx-local")]
    #[value(alias = "deberta")]
    DebertaV3,
    /// Biomedical NER (Disease/Chemical/Drug/Gene; requires export: uv run scripts/export_biomedical_ner_to_onnx.py)
    #[cfg(feature = "onnx-local")]
    #[value(alias = "biomedical-ner")]
    Biomedical,
    /// GLiNER PII Edge (60+ PII categories, zero-shot)
    #[cfg(feature = "onnx-local")]
    #[value(alias = "gliner-pii", alias = "pii")]
    GlinerPii,
    /// GLiNER-RelEx: zero-shot NER and directed relations with a local joint export
    #[cfg(feature = "onnx-local")]
    #[value(alias = "gliner-relex", alias = "relex")]
    GlinerRelex,
    /// GLiNER Bi with prompted entity labels. Set GLINER_POLY_MODEL_PATH to a prepared ONNX export (default source: Large v2).
    #[cfg(feature = "onnx-local")]
    #[value(alias = "gliner-poly")]
    GlinerPoly,

    // === Candle Feature Required ===
    /// GLiNER via Candle (requires --features candle)
    #[cfg(feature = "candle")]
    GlinerCandle,
    /// Candle BERT NER (requires --features candle)
    #[cfg(feature = "candle")]
    CandleNer,
}

impl ModelBackend {
    /// Explicit checkpoint selector used by the NER backend, if configured.
    pub(super) fn checkpoint_override(self) -> Option<std::ffi::OsString> {
        let key: Option<&str> = match self {
            // CrfNER::from_env attempts any configured file, including an empty path.
            Self::Crf => return std::env::var_os("ANNO_CRF_MODEL_PATH"),
            Self::OtterCross => Some("OTTER_CROSS_MODEL_DIR"),
            Self::OtterBi => Some("OTTER_BI_MODEL_DIR"),
            Self::Kniv => Some("KNIV_MODEL_DIR"),
            Self::Glinerel72m => Some("ANNO_GLINEREL_MODEL_DIR"),
            #[cfg(feature = "onnx-local")]
            Self::Adaptner => Some("ADAPTNER_MODEL_DIR"),
            #[cfg(feature = "gliner2-fastino")]
            Self::Gliner2Pii => Some("GLINER2_PII_MODEL_DIR"),

            #[cfg(feature = "onnx-local")]
            Self::Gliner => Some("GLINER_MODEL_DIR"),
            #[cfg(feature = "onnx-local")]
            Self::BertOnnx => Some("BERT_ONNX_MODEL_PATH"),
            #[cfg(feature = "onnx-local")]
            Self::Nuner => Some("NUNER_MODEL_PATH"),
            #[cfg(feature = "onnx-local")]
            Self::GlinerPoly => Some("GLINER_POLY_MODEL_PATH"),
            #[cfg(feature = "gliner2-fastino")]
            Self::Gliner25 => Some("GLINER25_MODEL_DIR"),
            _ => None,
        };
        key.and_then(std::env::var_os)
            .filter(|value| !value.is_empty())
    }

    /// Create a model instance from this backend type.
    pub fn create_model(self) -> Result<Box<dyn anno::Model>, String> {
        if matches!(self, Self::HeuristicCrf) {
            use anno::backends::catalog::HEURISTIC_CRF_DEPRECATION;
            eprintln!("warning: {HEURISTIC_CRF_DEPRECATION}");
        }
        #[cfg(feature = "onnx-local")]
        if let (Self::Gliner, Some(dir)) = (self, self.checkpoint_override()) {
            let dir = std::path::Path::new(&dir);
            return anno::GLiNEROnnx::from_local(dir)
                .map(|model| Box::new(model) as Box<dyn anno::Model>)
                .map_err(|err| format!("GLiNER checkpoint {}: {err}", dir.display()));
        }
        #[cfg(feature = "onnx-local")]
        if let (Self::Nuner | Self::BertOnnx, Some(checkpoint)) = (self, self.checkpoint_override())
        {
            let model = checkpoint
                .to_str()
                .ok_or("NER checkpoint must be valid UTF-8")?;
            match self {
                Self::BertOnnx => {
                    return anno::BertNEROnnx::new(model)
                        .map(|m| Box::new(m) as Box<dyn anno::Model>)
                        .map_err(|e| format!("BERT ONNX checkpoint {model}: {e}"))
                }
                Self::Nuner => {
                    return anno::NuNER::from_pretrained(model)
                        .map(|m| Box::new(m) as Box<dyn anno::Model>)
                        .map_err(|e| format!("NuNER checkpoint {model}: {e}"))
                }
                _ => {}
            }
        }

        #[cfg(feature = "eval")]
        {
            use anno_eval::eval::backend_factory::BackendFactory;
            let factory_name = match self {
                Self::OtterCross | Self::OtterBi | Self::Kniv | Self::Glinerel72m => self.name(),
                #[cfg(feature = "onnx-local")]
                Self::Adaptner => self.name(),
                #[cfg(feature = "gliner2-fastino")]
                Self::Gliner2Pii => self.name(),

                // Always available
                Self::Pattern => "pattern",
                Self::Heuristic => "heuristic",
                Self::Minimal => "heuristic",
                Self::Auto => return anno::auto().map_err(|e| e.to_string()),
                Self::Stacked => "stacked",
                Self::Crf => "crf",
                Self::Hmm => "hmm",
                Self::Ensemble => "ensemble",
                Self::HeuristicCrf => "heuristic_crf",
                #[cfg(feature = "heuristic-fr")]
                Self::HeuristicFr => "heuristic_fr",
                Self::Tplinker => "tplinker",
                Self::UniversalNer => "universal_ner",
                // ONNX
                #[cfg(feature = "onnx-local")]
                Self::Gliner => "gliner_onnx",
                #[cfg(feature = "onnx-local")]
                Self::GlinerMultitask => "gliner_multitask",
                #[cfg(feature = "gliner2-fastino")]
                Self::Gliner25 => "gliner25",
                #[cfg(feature = "onnx-local")]
                Self::Nuner => "nuner",
                #[cfg(feature = "onnx-local")]
                Self::W2ner => "w2ner",
                #[cfg(feature = "onnx-local")]
                Self::BertOnnx => "bert_onnx",
                #[cfg(feature = "onnx-local")]
                Self::DebertaV3 => "deberta_v3",
                #[cfg(feature = "onnx-local")]
                Self::Biomedical => "biomedical",
                #[cfg(feature = "onnx-local")]
                Self::GlinerPii => "gliner_pii",
                #[cfg(feature = "onnx-local")]
                Self::GlinerRelex => "gliner_relex",
                #[cfg(feature = "onnx-local")]
                Self::GlinerPoly => "gliner_poly",
                // Candle
                #[cfg(feature = "candle")]
                Self::GlinerCandle => "gliner_candle",
                #[cfg(feature = "candle")]
                Self::CandleNer => "candle_ner",
            };
            BackendFactory::create(factory_name)
                .map_err(|e| format!("Failed to create model '{}': {}\n  Tip: Run 'anno models list' to see available backends.", self.name(), e))
        }
        #[cfg(not(feature = "eval"))]
        {
            use anno::{HeuristicNER, RegexNER, StackedNER};
            match self {
                Self::OtterCross | Self::OtterBi | Self::Kniv | Self::Glinerel72m => anno_eval::eval::backend_factory::BackendFactory::create(self.name()).map_err(|error| error.to_string()),
                #[cfg(feature = "onnx-local")]
                Self::Adaptner => anno_eval::eval::backend_factory::BackendFactory::create(self.name()).map_err(|error| error.to_string()),
                #[cfg(feature = "gliner2-fastino")]
                Self::Gliner2Pii => anno_eval::eval::backend_factory::BackendFactory::create(self.name()).map_err(|error| error.to_string()),

                // Always available
                Self::Pattern => Ok(Box::new(RegexNER::new())),
                Self::Heuristic => Ok(Box::new(HeuristicNER::new())),
                Self::Minimal => Ok(Box::new(HeuristicNER::new())),
                Self::Auto => anno::auto().map_err(|e| e.to_string()),
                Self::Stacked => Ok(Box::new(StackedNER::default())),
                Self::Crf => anno::backends::crf::CrfNER::from_env()
                    .map(|model| Box::new(model) as Box<dyn anno::Model>)
                    .map_err(|error| error.to_string()),
                Self::Hmm => Ok(Box::new(anno::backends::hmm::HmmNER::new())),
                Self::Ensemble => Ok(Box::new(anno::backends::ensemble::EnsembleNER::default())),
                #[allow(deprecated)] // Preserve the explicit legacy selector.
                Self::HeuristicCrf => Ok(Box::new(anno::backends::heuristic_crf::HeuristicCrfNER::new())),
                #[cfg(feature = "heuristic-fr")]
                Self::HeuristicFr => Ok(Box::new(anno::backends::heuristic_fr::HeuristicFrNer::new())),
                Self::Tplinker => anno::backends::tplinker::TPLinker::new()
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("Failed to create TPLinker: {}\n  Tip: Use 'anno models info tplinker' to check model status.", e)),
                Self::UniversalNer => anno::backends::universal_ner::UniversalNER::new()
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("Failed to create UniversalNER: {}\n  Tip: Check API key with OPENROUTER_API_KEY or use --model gliner for offline NER.", e)),
                // ONNX
                #[cfg(feature = "onnx-local")]
                Self::Gliner => anno::GLiNEROnnx::new(anno::DEFAULT_GLINER_MODEL)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("Failed to load GLiNER: {}\n  Tip: Use 'anno models info gliner' to check model status.", e)),
                #[cfg(feature = "onnx-local")]
                Self::GlinerMultitask => anno::backends::gliner_multitask::GLiNERMultitaskOnnx::from_pretrained(anno::DEFAULT_GLINER_MULTITASK_MODEL)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("Failed to load GLiNER multi-task: {}\n  Tip: Use 'anno models info gliner_multitask' to check model status.", e)),
                #[cfg(feature = "gliner2-fastino")]
                Self::Gliner25 => anno::backends::gliner25::GLiNER25::from_env()
                    .map(|model| Box::new(model) as Box<dyn anno::Model>)
                    .map_err(|e| e.to_string()),
                #[cfg(feature = "onnx-local")]
                Self::Nuner => anno::backends::nuner::NuNER::from_pretrained(anno::DEFAULT_NUNER_MODEL)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("Failed to load NuNER: {}\n  Tip: Use 'anno models info nuner' to check model status.", e)),
                #[cfg(feature = "onnx-local")]
                Self::W2ner => {
                    // Allow override via environment variable for custom/exported models
                    let model_path = std::env::var("W2NER_MODEL_PATH")
                        .unwrap_or_else(|_| anno::DEFAULT_W2NER_MODEL.to_string());
                    anno::backends::w2ner::W2NER::from_pretrained(&model_path)
                        .map(|m| Box::new(m) as Box<dyn anno::Model>)
                        .map_err(|e| format!(
                            "W2NER model unavailable: {}\n\n\
                             Options:\n\
                             1. Set W2NER_MODEL_PATH to a local model directory\n\
                             2. Export your own model: uv run scripts/export_w2ner_to_onnx.py\n\
                             3. For HuggingFace models, set HF_TOKEN and request model access\n\n\
                             Alternatives:\n\
                             - Use --model gliner for zero-shot NER\n\
                             - Use --model gliner_multitask for nested entity support",
                            e
                        ))
                }
                #[cfg(feature = "onnx-local")]
                Self::BertOnnx => anno::backends::onnx::BertNEROnnx::new(anno::DEFAULT_BERT_ONNX_MODEL)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("Failed to load BERT ONNX: {}\n  Tip: Use 'anno models info bert-onnx' to check model status.", e)),
                #[cfg(feature = "onnx-local")]
                Self::DebertaV3 => {
                    // Check env var first, then default cache locations
                    let candidates: Vec<String> = std::iter::once(std::env::var("DEBERTA_MODEL_PATH").ok())
                        .chain(std::iter::once(
                            dirs::home_dir().map(|h| {
                                h.join(".cache/huggingface/hub/models--deberta-v3-ner/onnx")
                                    .to_string_lossy().into_owned()
                            })
                        ))
                        .chain(std::iter::once(
                            dirs::cache_dir().map(|d| {
                                d.join("anno/models/deberta-ner")
                                    .to_string_lossy().into_owned()
                            })
                        ))
                        .flatten()
                        .collect();

                    for path in &candidates {
                        if std::path::Path::new(path).join("model.onnx").exists() {
                            return anno::BertNEROnnx::new(path)
                                .map(|m| Box::new(m) as Box<dyn anno::Model>)
                                .map_err(|e| format!("DeBERTa-v3 failed to load from {path}: {e}"));
                        }
                    }
                    Err("DeBERTa-v3 requires ONNX export.\n\
                         Export: uv run scripts/export_deberta_ner_to_onnx.py\n\
                         Or set: DEBERTA_MODEL_PATH=/path/to/model\n\n\
                         Ready alternatives: --model bert-onnx, --model gliner".to_string())
                }
                #[cfg(feature = "onnx-local")]
                Self::Biomedical => {
                    let model_path = std::env::var("BIOMEDICAL_MODEL_PATH")
                        .unwrap_or_else(|_| {
                            dirs::home_dir()
                                .map(|h| h.join(".cache/anno/models/biomedical-ner").to_string_lossy().into_owned())
                                .unwrap_or_default()
                        });
                    if !model_path.is_empty() && std::path::Path::new(&model_path).join("model.onnx").exists() {
                        anno::BertNEROnnx::new(&model_path)
                            .map(|m| Box::new(m) as Box<dyn anno::Model>)
                            .map_err(|e| format!("Biomedical NER failed: {e}"))
                    } else {
                        Err("Biomedical NER requires ONNX export.\n\
                             Export: uv run scripts/export_biomedical_ner_to_onnx.py\n\
                             Or set: BIOMEDICAL_MODEL_PATH=/path/to/model\n\n\
                             Alternative: --model gliner (zero-shot, can detect biomedical entities)".to_string())
                    }
                }
                #[cfg(feature = "onnx-local")]
                Self::GlinerPii => anno::GLiNEROnnx::new(anno::models::GLINER_PII)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("GLiNER PII failed: {e}\n  Tip: Use --model gliner for general NER.")),
                #[cfg(feature = "onnx-local")]
                Self::GlinerRelex => anno::GLiNEROnnx::new(anno::models::GLINER_RELEX)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!("GLiNER-RelEx failed: {e}\n  Tip: Export trained relations with scripts/export_gliner_relex_onnx.py --joint.")),
                #[cfg(feature = "onnx-local")]
                Self::GlinerPoly => anno::backends::gliner_poly::GLiNERPoly::new(anno::DEFAULT_GLINER_POLY_MODEL)
                    .map(|model| Box::new(model) as Box<dyn anno::Model>)
                    .map_err(|err| format!("GLiNER Poly failed: {err}")),
                // Candle
                #[cfg(feature = "candle")]
                Self::GlinerCandle => anno::backends::gliner_candle::GLiNERCandle::from_pretrained(anno::DEFAULT_GLINER_CANDLE_MODEL)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!(
                        "GLiNER-Candle model unavailable: {}\n\n\
                         The experimental Candle backend requires a compatible BERT tensor layout.\n  \
                         For ONNX inference, build with the onnx feature and select --model gliner ({}).",
                        e, anno::models::GLINER
                    )),
                #[cfg(feature = "candle")]
                Self::CandleNer => anno::backends::candle::CandleNER::from_pretrained(anno::DEFAULT_CANDLE_MODEL)
                    .map(|m| Box::new(m) as Box<dyn anno::Model>)
                    .map_err(|e| format!(
                        "CandleNER model unavailable: {}\n\n\
                         The model may lack tokenizer.json or safetensors files.\n\n\
                         Alternatives:\n\
                         - Use --model bert-onnx (ONNX version, more compatible)\n\
                         - Use --model heuristic for pattern-based extraction",
                        e
                    )),
                // Note: `Burn` is rejected above.
            }
        }
    }

    /// Create a relation-capable model instance, if this backend supports joint entity+relation
    /// extraction. Returns `None` for all other backends (callers should fall back to
    /// `create_model()` + co-occurrence edges).
    pub fn try_create_relation_model(
        self,
    ) -> Option<Result<Box<dyn anno::RelationExtractor>, String>> {
        match self {
            Self::Tplinker => Some(
                anno::backends::tplinker::TPLinker::new()
                    .map(|m| Box::new(m) as Box<dyn anno::RelationExtractor>)
                    .map_err(|e| format!("Failed to create TPLinker: {}", e)),
            ),
            #[cfg(feature = "onnx-local")]
            Self::GlinerMultitask => Some(
                anno::backends::gliner_multitask::GLiNERMultitaskOnnx::from_pretrained(
                    anno::DEFAULT_GLINER_MULTITASK_MODEL,
                )
                .map(|m| Box::new(m) as Box<dyn anno::RelationExtractor>)
                .map_err(|e| {
                    format!(
                        "Failed to load GLiNER multi-task for relation extraction: {}\n  \
                             Tip: Use 'anno models info gliner_multitask' to check model status.",
                        e
                    )
                }),
            ),
            _ => None,
        }
    }

    /// Get the canonical string name for this backend.
    pub fn name(self) -> &'static str {
        match self {
            Self::OtterCross => "otter-cross",
            Self::OtterBi => "otter-bi",
            Self::Kniv => "kniv",
            Self::Glinerel72m => "glinerel-72m",
            #[cfg(feature = "onnx-local")]
            Self::Adaptner => "adaptner",
            #[cfg(feature = "gliner2-fastino")]
            Self::Gliner2Pii => "gliner2-pii",

            // Always available
            Self::Pattern => "pattern",
            Self::Heuristic => "heuristic",
            Self::Minimal => "minimal",
            Self::Auto => "auto",
            Self::Stacked => "stacked",
            Self::Crf => "crf",
            Self::Hmm => "hmm",
            Self::Ensemble => "ensemble",
            Self::HeuristicCrf => "heuristic-crf",
            #[cfg(feature = "heuristic-fr")]
            Self::HeuristicFr => "heuristic-fr",
            Self::Tplinker => "tplinker",
            Self::UniversalNer => "universal-ner",
            // ONNX
            #[cfg(feature = "onnx-local")]
            Self::Gliner => "gliner",
            #[cfg(feature = "onnx-local")]
            Self::GlinerMultitask => "gliner_multitask",
            #[cfg(feature = "onnx-local")]
            Self::Nuner => "nuner",
            #[cfg(feature = "gliner2-fastino")]
            Self::Gliner25 => "gliner25",
            #[cfg(feature = "onnx-local")]
            Self::W2ner => "w2ner",
            #[cfg(feature = "onnx-local")]
            Self::BertOnnx => "bert-onnx",
            #[cfg(feature = "onnx-local")]
            Self::DebertaV3 => "deberta-v3",
            #[cfg(feature = "onnx-local")]
            Self::Biomedical => "biomedical",
            #[cfg(feature = "onnx-local")]
            Self::GlinerPii => "gliner-pii",
            #[cfg(feature = "onnx-local")]
            Self::GlinerRelex => "gliner-relex",
            #[cfg(feature = "onnx-local")]
            Self::GlinerPoly => "gliner-poly",
            // Candle
            #[cfg(feature = "candle")]
            Self::GlinerCandle => "gliner-candle",
            #[cfg(feature = "candle")]
            Self::CandleNer => "candle-ner",
        }
    }
}

/// Unified output format selection for all commands
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
pub enum OutputFormat {
    /// Human-readable colored output (default)
    #[default]
    Human,
    /// JSON result for the selected command
    Json,
    /// JSON Lines (record schema depends on the command)
    Jsonl,
    /// brat standoff files (extract --export DIR)
    Brat,
    /// Tab-separated values
    Tsv,
    /// Inline annotations in text
    Inline,
    /// Full GroundedDocument as JSON (for pipeline integration)
    Grounded,
    /// HTML report (for debug/eval commands)
    Html,
    /// Tree structure (for cross-doc command)
    Tree,
    /// Summary statistics only (for cross-doc command)
    Summary,
}

/// Restrict help and argument validation to the writers the command actually implements.
pub fn output_formats(
    names: &'static [&'static str],
) -> impl clap::builder::TypedValueParser<Value = OutputFormat> {
    use clap::builder::{PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(names.iter().copied())
        .map(|name| OutputFormat::from_str(&name, false).expect("declared output format"))
}

/// Evaluation task type
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
pub enum EvalTask {
    /// Named Entity Recognition
    #[default]
    Ner,
    /// Coreference Resolution
    Coref,
    /// Relation Extraction
    Relation,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_public_route_and_visible_alias_reaches_its_own_help() {
        use clap::{error::ErrorKind, CommandFactory};
        fn walk(command: &clap::Command, path: &[String]) {
            for child in command
                .get_subcommands()
                .filter(|c| c.get_name() != "help" && !c.is_hide_set())
            {
                let mut canonical = path.to_vec();
                canonical.push(child.get_name().into());
                for flag in ["--help", "-h"] {
                    let help = |args: &[String]| {
                        let error =
                            Cli::try_parse_from(args.iter().map(String::as_str).chain([flag]))
                                .err()
                                .expect("help exits before dispatch");
                        assert_eq!(error.kind(), ErrorKind::DisplayHelp, "{args:?} {flag}");
                        error.to_string()
                    };
                    let expected = help(&canonical);
                    assert!(expected.contains("Usage: anno"), "{canonical:?}");
                    for alias in child.get_visible_aliases() {
                        let mut spelling = path.to_vec();
                        spelling.push(alias.into());
                        assert_eq!(help(&spelling), expected, "{spelling:?} {flag}");
                    }
                }
                walk(child, &canonical);
            }
        }
        let command = Cli::command();
        command.clone().debug_assert();
        walk(&command, &["anno".to_owned()]);
    }

    #[test]
    fn test_model_backend_names() {
        assert_eq!(ModelBackend::Pattern.name(), "pattern");
        assert_eq!(ModelBackend::Heuristic.name(), "heuristic");
        assert_eq!(ModelBackend::Stacked.name(), "stacked");
    }

    #[test]
    fn test_model_backend_default_is_stacked() {
        assert!(matches!(ModelBackend::default(), ModelBackend::Stacked));
    }

    /// Verify stacked default uses ML backends when available, not just naive pattern/heuristic.
    #[cfg(feature = "onnx-local")]
    #[test]
    fn test_stacked_default_has_ml_backend_when_available() {
        use anno::StackedNER;
        let ner = StackedNER::default();
        let stats = ner.stats();

        // With onnx AND model available: 3 or 4 layers (loaded ML backends + regex + heuristic)
        // With onnx but offline/no model: 2 layers (regex + heuristic)
        if stats.layer_count >= 3 {
            let has_ml = stats.layer_names.iter().any(|name| {
                let n = name.to_lowercase();
                n.contains("bert") || n.contains("gliner") || n.contains("nuner")
            });
            assert!(
                has_ml,
                "Default stacked with extra layers should include an ML backend. Layers: {:?}",
                stats.layer_names
            );
        }
        // 2 layers is acceptable fallback when ML models aren't available
    }

    #[test]
    fn test_output_format_default_is_human() {
        assert!(matches!(OutputFormat::default(), OutputFormat::Human));
    }

    #[cfg(feature = "onnx-local")]
    #[test]
    fn test_zero_shot_models_exist() {
        // Verify zero-shot capable models are available when onnx feature is enabled
        let gliner_name = ModelBackend::Gliner.name();
        assert_eq!(gliner_name, "gliner");

        let gliner_multitask_name = ModelBackend::GlinerMultitask.name();
        assert_eq!(gliner_multitask_name, "gliner_multitask");
    }
}
