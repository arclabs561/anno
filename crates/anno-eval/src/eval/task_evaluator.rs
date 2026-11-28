//! Comprehensive Task-Dataset-Backend Evaluation System
//!
//! This module provides a unified evaluation framework that:
//! - Maps tasks to suitable datasets
//! - Maps datasets to compatible backends
//! - Runs evaluations across all valid combinations
//! - Generates comprehensive reports
//!
//! # Design Philosophy
//!
//! - **Trait-based**: Backend capabilities detected via trait implementations
//! - **Many-to-many**: Each task can use multiple datasets, each dataset can evaluate multiple tasks
//! - **Comprehensive**: Evaluates all valid task-dataset-backend combinations
//! - **Extensible**: Easy to add new tasks, datasets, or backends

#[cfg(any(feature = "onnx-local", feature = "gliner2-fastino"))]
use crate::eval::backend_factory::artifact_receipt_from_paths;
use crate::eval::backend_factory::{BackendConstructionReceipt, BackendFactory};
use crate::eval::backend_name::BackendName;
use crate::eval::loader::{DatasetId, DatasetLoadReceipt, DatasetLoader, LoadedDataset};
#[cfg(feature = "eval-profiling")]
use crate::eval::profiling;
use crate::eval::provenance::{
    artifact_status, canonical_entity_type_label, current_build_provenance,
    legacy_eval_run_provenance, policy_cohort_key_with_schema, EXPLICIT_SKIP_SCHEMA_VERSION,
};
pub use crate::eval::provenance::{
    ArtifactProvenanceStatus, BackendRunProvenance, ClosedLabelDiagnostic, DatasetRunProvenance,
    EvalBuildProvenance, EvalRunProvenance, EvalRuntimeProvenance, EvalSkipReason,
    EvaluatedSampleProvenance, EvaluatedSampleUnit, EvaluationScheduling,
    ExecutionProvenanceStatus, InferenceSettingProvenance, NerInferenceProvenance,
    NerLabelPolicyReport,
};
use crate::eval::relation::{RelationPromptPolicy, RelationSchema};
use crate::eval::task_mapping::{
    dataset_tasks, get_task_backends, get_task_datasets, Task, TaskMapping,
};
use anno::backends::inference::ZeroShotNER;
use anno::{Entity, EntityType, Model, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Process-local suffix for muxer observation IDs.
///
/// A timestamp alone can collide for multiple results constructed in one clock tick. Combining
/// this sequence with process and start-time identity keeps independently appended history rows
/// joinable without making the muxer run ID itself a unique observation.
static OBSERVATION_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Lock a std::sync::Mutex, recovering from poisoning.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "eval-parallel")]
fn observe_construction_receipt(
    observed: &std::sync::Arc<Mutex<Vec<BackendConstructionReceipt>>>,
    receipt: &BackendConstructionReceipt,
) {
    lock(observed).push(receipt.clone());
}

/// Deterministically choose one sentence for a bootstrap replicate.
pub(crate) fn bootstrap_index(state: &mut u64, sample_count: usize) -> usize {
    debug_assert!(sample_count > 0);
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state as usize) % sample_count
}

/// Return the equal-tailed 95% percentile interval for bootstrap samples.
pub(crate) fn bootstrap_ci_95(samples: &mut [f64]) -> (f64, f64) {
    debug_assert!(!samples.is_empty());
    samples.sort_by(f64::total_cmp);
    let lower = ((samples.len() - 1) as f64 * 0.025).round() as usize;
    let upper = ((samples.len() - 1) as f64 * 0.975).round() as usize;
    (samples[lower], samples[upper])
}

// Type aliases for complex types
type PerExampleScores = Vec<(Vec<anno::Entity>, Vec<anno::Entity>, String)>;

// Constants for evaluation
/// 95% confidence interval z-score (normal distribution)
const DEFAULT_Z_SCORE_95: f64 = 1.96;
/// Number of deterministic sentence-bootstrap replicates for NER confidence intervals.
pub(crate) const CI_BOOTSTRAP_REPLICATES: usize = 1_000;
/// Fixed seed makes scorecards reproducible for an unchanged evaluation sample.
pub(crate) const CI_BOOTSTRAP_SEED: u64 = 0xC195_5EED;
/// Maximum number of examples for robustness testing (performance limit)
///
/// Used in `compute_robustness()` to limit the number of test cases processed.
#[cfg(feature = "eval")]
const ROBUSTNESS_TEST_LIMIT: usize = 50;

/// Stratified metrics across multiple dimensions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedMetrics {
    /// Metrics by entity type
    pub by_entity_type: HashMap<String, MetricWithCI>,
    /// Metrics by temporal stratum (if available)
    pub by_temporal_stratum: Option<HashMap<String, MetricWithCI>>,
    /// Metrics by surface form type (proper noun, common noun, pronoun)
    pub by_surface_form: Option<HashMap<String, MetricWithCI>>,
    /// Metrics by mention characteristics (capitalized, partial name, etc.)
    pub by_mention_char: Option<HashMap<String, MetricWithCI>>,
}

/// Metrics with confidence intervals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricWithCI {
    /// Mean value
    pub mean: f64,
    /// Standard deviation
    pub std_dev: f64,
    /// 95% confidence interval (lower, upper)
    pub ci_95: (f64, f64),
    /// Sample size
    pub n: usize,
}

/// Confidence intervals for key metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceIntervals {
    /// F1 score CI
    pub f1_ci: (f64, f64),
    /// Precision CI
    pub precision_ci: (f64, f64),
    /// Recall CI
    pub recall_ci: (f64, f64),
}

/// Cached backend enum for thread-local storage (avoids Box<dyn Any> downcast issues).
#[allow(clippy::large_enum_variant)]
#[cfg(feature = "eval-parallel")]
enum CachedBackend {
    #[cfg(feature = "onnx-local")]
    NuNER(anno::backends::nuner::NuNER),
    #[cfg(feature = "onnx-local")]
    GLiNEROnnx(anno::backends::gliner_onnx::GLiNEROnnx),
    #[cfg(feature = "onnx-local")]
    GLiNERMultitaskOnnx(anno::backends::gliner_multitask::GLiNERMultitaskOnnx),
    #[cfg(feature = "gliner2-fastino")]
    GLiNER2Fastino(anno::backends::gliner2_fastino::GLiNER2Fastino),
    #[cfg(feature = "gliner2-fastino")]
    GLiNER25(anno::backends::gliner25::GLiNER25),
    #[cfg(feature = "candle")]
    GLiNERCandle(anno::backends::gliner_candle::GLiNERCandle),
    #[cfg(feature = "onnx-local")]
    GLiNERPoly(anno::backends::gliner_poly::GLiNERPoly),
    UniversalNER(anno::backends::universal_ner::UniversalNER),
}

/// Mention proposals supplied to an entity-based resolver in predicted-mention evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorefPredictedMentions {
    /// Use the backend's usual detector.
    #[default]
    BackendDefault,
    /// Supplement NER output with the native English pronominal mention detector.
    NerWithEnglishPronouns,
}

/// Configuration for task evaluation.
#[derive(Serialize, Deserialize)]
pub struct TaskEvalConfig {
    /// Which tasks to evaluate
    pub tasks: Vec<Task>,
    /// Which datasets to use (if empty, uses all suitable datasets for each task)
    pub datasets: Vec<DatasetId>,
    /// Which backends to test (if empty, uses all compatible backends)
    pub backends: Vec<String>,
    /// Maximum number of examples per dataset (for quick testing)
    pub max_examples: Option<usize>,
    /// Random seed for sampling (for reproducibility and varied testing)
    pub seed: Option<u64>,
    /// Whether to require a local cached dataset and forbid all download fallbacks.
    pub require_cached: bool,
    /// Confidence threshold for relation extraction (default: 0.5)
    pub relation_threshold: f32,
    /// Ordered relation prompt vocabulary. None uses each document's gold label vocabulary.
    #[serde(default)]
    pub relation_schema: Option<RelationSchema>,
    /// Whether to run robustness testing (perturbations)
    pub robustness: bool,
    /// Whether to compute familiarity scores for zero-shot evaluations
    pub compute_familiarity: bool,
    /// Whether to compute temporal stratification (if dataset supports it)
    pub temporal_stratification: bool,
    /// Whether to compute confidence intervals for metrics
    pub confidence_intervals: bool,
    /// Optional custom coreference resolver (for use with matryoshka-box trained models)
    /// If absent, the requested backend selects an entity resolver or a raw-text model.
    /// Uses Arc to allow sharing across multiple evaluation calls
    #[serde(skip)]
    pub custom_coref_resolver:
        Option<std::sync::Arc<dyn crate::eval::coref_resolver::CoreferenceResolver>>,

    /// Coreference evaluation mode:
    /// - `false` (default): use the backend’s mention detector, or NER for an entity resolver.
    /// - `true`: use GOLD mentions from the coref dataset and evaluate clustering only.
    ///
    /// This is critical for datasets like CorefUD where mentions include pronouns/nominals
    /// and empty nodes (zero anaphora) that typical NER backends do not emit.
    pub coref_use_gold_mentions: bool,
    /// Experimental input policy for entity-based resolvers. Incompatible with gold input.
    #[serde(default)]
    pub coref_predicted_mentions: CorefPredictedMentions,
}

impl TaskEvalConfig {
    fn relation_prompt_policy(&self, task: Task) -> Option<RelationPromptPolicy> {
        (task == Task::RelationExtraction).then(|| match &self.relation_schema {
            Some(schema) => RelationPromptPolicy::Fixed(schema.clone()),
            None => RelationPromptPolicy::DocumentGold,
        })
    }

    fn experimental_coref_policy(&self, task: Task) -> Option<CorefPredictedMentions> {
        (matches!(task, Task::IntraDocCoref | Task::AbstractAnaphora)
            && self.coref_predicted_mentions != CorefPredictedMentions::BackendDefault)
            .then_some(self.coref_predicted_mentions)
    }
}

impl Default for TaskEvalConfig {
    fn default() -> Self {
        Self {
            tasks: Task::all().to_vec(),
            datasets: vec![],
            backends: vec![],
            max_examples: None,
            seed: Some(42),
            require_cached: false,
            relation_threshold: 0.5,
            relation_schema: None,
            robustness: false,
            compute_familiarity: true, // Default to true for zero-shot awareness
            temporal_stratification: false,
            confidence_intervals: true, // Default to true for better reporting
            custom_coref_resolver: None,
            coref_use_gold_mentions: false,
            coref_predicted_mentions: Default::default(),
        }
    }
}

impl std::fmt::Debug for TaskEvalConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskEvalConfig")
            .field("tasks", &self.tasks)
            .field("datasets", &self.datasets)
            .field("backends", &self.backends)
            .field("max_examples", &self.max_examples)
            .field("seed", &self.seed)
            .field("require_cached", &self.require_cached)
            .field("relation_threshold", &self.relation_threshold)
            .field("relation_schema", &self.relation_schema)
            .field("robustness", &self.robustness)
            .field("compute_familiarity", &self.compute_familiarity)
            .field("temporal_stratification", &self.temporal_stratification)
            .field("confidence_intervals", &self.confidence_intervals)
            .field("coref_use_gold_mentions", &self.coref_use_gold_mentions)
            .field("coref_predicted_mentions", &self.coref_predicted_mentions)
            .field(
                "custom_coref_resolver",
                &if self.custom_coref_resolver.is_some() {
                    "Some(...)"
                } else {
                    "None"
                },
            )
            .finish()
    }
}

/// Results from evaluating a task-dataset-backend combination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvalResult {
    /// Task being evaluated
    pub task: Task,
    /// Dataset used
    pub dataset: DatasetId,
    /// Backend name
    pub backend: String,
    /// Backend display name (may include composition details, e.g. `stacked(regex+heuristic)`).
    ///
    /// Best-effort: when absent, callers should fall back to `backend`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_display: Option<String>,
    /// Random seed used for sampling/examples.
    pub seed: u64,
    /// Whether evaluation succeeded
    pub success: bool,
    /// Error message if failed
    pub error: Option<String>,
    /// Metrics (task-specific, stored as JSON-serializable map)
    pub metrics: HashMap<String, f64>,
    /// Number of examples evaluated
    pub num_examples: usize,
    /// Time taken in milliseconds (if available)
    pub duration_ms: Option<f64>,
    /// Label shift/familiarity metrics (if computed for zero-shot)
    pub label_shift: Option<super::types::LabelShift>,
    /// Robustness scores (if robustness testing was enabled)
    #[cfg(feature = "eval")]
    pub robustness: Option<super::robustness::RobustnessResults>,
    #[cfg(not(feature = "eval"))]
    /// Robustness testing results (only available with `eval` feature).
    #[cfg(not(feature = "eval"))]
    pub robustness: Option<()>, // Stub when `eval` feature not enabled
    /// Stratified metrics by various dimensions
    pub stratified: Option<StratifiedMetrics>,
    /// Confidence intervals for key metrics (if computed)
    pub confidence_intervals: Option<ConfidenceIntervals>,
    /// KB version used (if available from dataset metadata)
    pub kb_version: Option<String>,
    /// Inputs and scoring policy actually used for this result.
    ///
    /// This is deliberately a receipt, not a configuration registry: fields that
    /// the active backend does not expose are represented as `unknown` rather
    /// than inferred from a cache layout or a backend name.
    #[serde(default = "legacy_eval_run_provenance")]
    pub provenance: EvalRunProvenance,
}

#[derive(Debug)]
struct BackendEvalOk {
    metrics: HashMap<String, f64>,
    /// Actual task unit count when it differs from the generic loaded sentence sample.
    actual_example_count: Option<usize>,
    /// Task-owned scoring receipt, when the generic loader is not the scored input.
    evaluated_sample: Option<EvaluatedSampleProvenance>,
    backend_display: Option<String>,
    configured_labels: Option<Vec<String>>,
    ner_label_policy: Option<NerLabelPolicyReport>,
    construction_receipt: BackendConstructionReceipt,
    scheduling: EvaluationScheduling,
}

#[derive(Debug)]
struct NerEvaluationReceipt {
    metrics: HashMap<String, f64>,
    configured_labels: Option<Vec<String>>,
    label_policy: NerLabelPolicyReport,
    construction_receipt: BackendConstructionReceipt,
    scheduling: EvaluationScheduling,
}

/// Result details owned by the relation evaluator.
///
/// Relation extraction evaluates documents loaded from the relation corpus, rather than the
/// generic NER-style `LoadedDataset` supplied to the task dispatcher.
#[derive(Debug)]
struct RelationEvaluationReceipt {
    metrics: HashMap<String, f64>,
    document_count: usize,
    gold_relation_count: usize,
    sample_sha256: String,
    producer_documents: std::collections::BTreeMap<String, usize>,
}

struct ProvenanceInput<'a> {
    task: Task,
    requested_backend_name: &'a str,
    effective_backend_name: &'a str,
    backend_display: Option<String>,
    dataset: &'a LoadedDataset,
    config: &'a TaskEvalConfig,
    configured_labels: Option<Vec<String>>,
    ner_label_policy: Option<NerLabelPolicyReport>,
    construction_receipt: BackendConstructionReceipt,
    scheduling: EvaluationScheduling,
    evaluated_sample: Option<EvaluatedSampleProvenance>,
}

#[cfg(not(feature = "eval-parallel"))]
struct CachedBackendAny {
    backend: Box<dyn std::any::Any>,
    construction_receipt: BackendConstructionReceipt,
}

impl TaskEvalResult {
    /// Why evaluation was skipped. Historical receipts used the diagnostic alone.
    pub fn skip_reason(&self) -> Option<EvalSkipReason> {
        if self.success {
            return None;
        }
        if self.provenance.schema_version >= EXPLICIT_SKIP_SCHEMA_VERSION {
            return self.provenance.runtime.scheduling.skip_reason();
        }
        let error = self.error.as_deref()?;
        if error.starts_with("incompatible:") || error.contains("Incompatible entity types") {
            Some(EvalSkipReason::IncompatibleEntityTypes)
        } else if error.contains("Feature not available") || error.contains("requires '") {
            Some(EvalSkipReason::CapabilityUnavailable)
        } else {
            None
        }
    }

    /// Whether evaluation was skipped because a capability or compatible labels were unavailable.
    pub fn is_skipped(&self) -> bool {
        self.skip_reason().is_some()
    }

    /// Get primary F1 metric for ranking
    pub fn primary_f1(&self) -> Option<f64> {
        self.metrics
            .get("f1")
            .or_else(|| self.metrics.get("conll_f1"))
            .or_else(|| self.metrics.get("strict_f1"))
            .copied()
    }

    /// Finite quality measurement from a completed, successful evaluation.
    pub(crate) fn measured_primary_f1(&self) -> Option<f64> {
        self.primary_f1()
            .filter(|score| self.success && score.is_finite())
    }
}

/// Comprehensive evaluation results across all combinations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComprehensiveEvalResults {
    /// Individual evaluation results
    pub results: Vec<TaskEvalResult>,
    /// Summary statistics
    pub summary: EvalSummary,
}

/// Summary statistics for comprehensive evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    /// Total combinations evaluated
    pub total_combinations: usize,
    /// Successful evaluations
    pub successful: usize,
    /// Failed evaluations (actual errors, not skipped)
    pub failed: usize,
    /// Skipped evaluations (feature not available, etc.)
    pub skipped: usize,
    /// Tasks evaluated
    pub tasks: Vec<Task>,
    /// Datasets used
    pub datasets: Vec<DatasetId>,
    /// Backends tested
    pub backends: Vec<String>,
}

/// Evaluator for task-dataset-backend combinations.
pub struct TaskEvaluator {
    loader: DatasetLoader,
    #[allow(dead_code)] // Reserved for future use
    mapping: TaskMapping,
    // Temporary storage for per-example scores (used during evaluation)
    // Cloned when needed to avoid borrow checker issues
    per_example_scores_cache: Mutex<Option<PerExampleScores>>,
    /// Evaluation history tracker (optional, for persistent result storage)
    history: Option<super::history::EvalHistory>,
    /// Muxer run that selected this evaluator's cells, when applicable.
    muxer_run_id: Option<String>,
}

// The task registry lists one canonical entry per backend so that an automatic
// evaluation runs it once. Explicit coreference requests may use factory aliases.
fn canonical_task_backend_name(task: Task, name: &str) -> &str {
    if matches!(task, Task::IntraDocCoref | Task::AbstractAnaphora) {
        match name.to_ascii_lowercase().as_str() {
            "fcoref" | "f-coref" | "fastcoref" => return "fcoref",
            "coref_resolver" | "simplecorefresolver" | "simple" => return "coref_resolver",
            "mention_ranking" | "mention-ranking" | "mentionranking" => return "mention_ranking",
            _ => {}
        }
    }
    BackendName::try_parse(name)
        .map(|name| name.as_str())
        .unwrap_or(name)
}

fn uses_runtime_ner_schema(name: &str) -> bool {
    matches!(
        name,
        "otter_cross" | "otter_bi" | "glinerel_72m" | "gliner2_pii"
    )
}

impl TaskEvaluator {
    /// Access the evaluation history (if initialized).
    pub fn history(&self) -> Option<&super::history::EvalHistory> {
        self.history.as_ref()
    }

    /// Attach an evaluator-owned muxer run ID without mutating process-wide state.
    #[must_use]
    #[allow(dead_code)] // Used by the eval-gated matrix muxer module.
    pub(crate) fn with_muxer_run_id(mut self, run_id: String) -> Self {
        self.muxer_run_id = Some(run_id);
        self
    }

    /// True if this task has a real end-to-end evaluation path implemented in `TaskEvaluator`.
    ///
    /// Tasks may be "catalogued" (present in the dataset registry and task mapping) without
    /// having an evaluation pipeline yet; those tasks should not be scheduled by the matrix.
    pub fn is_task_supported(task: Task) -> bool {
        matches!(
            task,
            Task::NER
                | Task::DiscontinuousNER
                | Task::RelationExtraction
                | Task::IntraDocCoref
                | Task::AbstractAnaphora
                | Task::TextClassification
                | Task::EventExtraction
                | Task::SpeechActClassification
                | Task::Temporal
                | Task::DiscourseSegmentation
        )
    }

    /// Create a new task evaluator.
    pub fn new() -> Result<Self> {
        // Resolution order (mirrors eval_history_jsonl_path() in matrix_muxer_ci):
        //   1. ANNO_EVAL_HISTORY — explicit override
        //   2. ANNO_CACHE_DIR   — CI-consistent cache root (avoids split-brain with the harness)
        //   3. platform cache   — dirs::cache_dir()/anno/eval-results.jsonl
        let history_path: std::path::PathBuf = std::env::var("ANNO_EVAL_HISTORY")
            .map(std::path::PathBuf::from)
            .or_else(|_| {
                std::env::var("ANNO_CACHE_DIR")
                    .map(|d| std::path::PathBuf::from(d).join("eval-results.jsonl"))
            })
            .unwrap_or_else(|_| {
                dirs::cache_dir()
                    .map(|d| d.join("anno").join("eval-results.jsonl"))
                    .unwrap_or_else(|| std::path::PathBuf::from("eval-results.jsonl"))
            });
        let history = super::history::EvalHistory::new(&history_path)
            .map_err(|e| {
                log::warn!("Failed to initialize eval history: {}", e);
                e
            })
            .ok();

        Ok(Self {
            loader: DatasetLoader::new()?,
            mapping: TaskMapping::build(),
            per_example_scores_cache: Mutex::new(None),
            history,
            muxer_run_id: None,
        })
    }

    /// Create a new task evaluator with a custom cache directory.
    ///
    /// Useful for testing with isolated caches.
    pub fn with_cache_dir(cache_dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let cache_path = cache_dir.as_ref();

        // Use same directory for history if cache_dir is provided
        // If cache_dir is a file, use its parent; if it's a dir, use it directly
        let history_path = if cache_path.is_file() {
            cache_path
                .parent()
                .map(|p| p.join("eval-results.jsonl"))
                .unwrap_or_else(|| cache_path.with_file_name("eval-results.jsonl"))
        } else {
            cache_path.join("eval-results.jsonl")
        };
        let history = super::history::EvalHistory::new(&history_path)
            .map_err(|e| {
                log::warn!("Failed to initialize eval history: {}", e);
                e
            })
            .ok();

        Ok(Self {
            loader: DatasetLoader::with_cache_dir(cache_path)?,
            mapping: TaskMapping::build(),
            per_example_scores_cache: Mutex::new(None),
            history,
            muxer_run_id: None,
        })
    }

    fn sample_dataset_for_task(
        task: Task,
        dataset_data: &LoadedDataset,
        config: &TaskEvalConfig,
    ) -> (LoadedDataset, usize) {
        let total = dataset_data.sentences.len();
        let (sampled_data, sentences_to_use) = if let Some(max) = config.max_examples {
            if max >= total {
                (dataset_data.clone(), total)
            } else {
                // Task-aware, deterministic sampling:
                //
                // For NER-like tasks, preserve the corpus's positive/negative mix. Sampling only
                // positive sentences hides false positives and overstates precision.
                let seed = config.seed.unwrap_or(42);
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let select = |base: Vec<usize>, count: usize| {
                    let mut indices: Vec<(usize, u64)> = base
                        .into_iter()
                        .map(|i| {
                            let mut hasher = DefaultHasher::new();
                            seed.hash(&mut hasher);
                            i.hash(&mut hasher);
                            (i, hasher.finish())
                        })
                        .collect();
                    indices.sort_by_key(|(_, hash)| *hash);
                    indices
                        .into_iter()
                        .take(count)
                        .map(|(i, _)| i)
                        .collect::<Vec<_>>()
                };

                let mut selected_indices = match task {
                    Task::NER | Task::DiscontinuousNER | Task::EventExtraction => {
                        let (positive, negative): (Vec<_>, Vec<_>) = dataset_data
                            .sentences
                            .iter()
                            .enumerate()
                            .partition(|(_, sentence)| !sentence.entities().is_empty());
                        let positive: Vec<usize> = positive.into_iter().map(|(i, _)| i).collect();
                        let negative: Vec<usize> = negative.into_iter().map(|(i, _)| i).collect();

                        if positive.is_empty() || negative.is_empty() {
                            select((0..total).collect(), max)
                        } else {
                            // Round to the corpus negative rate. With room for both strata, keep
                            // one representative from each so neither error mode disappears.
                            let negative_count = ((max * negative.len()) + (total / 2)) / total;
                            let negative_count = if max > 1 {
                                negative_count.clamp(1, max - 1)
                            } else {
                                negative_count
                            };
                            let mut selected = select(positive, max - negative_count);
                            selected.extend(select(negative, negative_count));
                            selected
                        }
                    }
                    _ => select((0..total).collect(), max),
                };
                selected_indices.sort_unstable();
                let sampled_sentences: Vec<_> = selected_indices
                    .iter()
                    .filter_map(|&i| dataset_data.sentences.get(i).cloned())
                    .collect();
                let sampled_dataset = LoadedDataset {
                    id: dataset_data.id,
                    sentences: sampled_sentences,
                    loaded_at: dataset_data.loaded_at.clone(),
                    source_url: dataset_data.source_url.clone(),
                    data_source: dataset_data.data_source,
                    temporal_metadata: dataset_data.temporal_metadata.clone(),
                    metadata: dataset_data.metadata.clone(),
                };
                let n = sampled_dataset.sentences.len();
                (sampled_dataset, n)
            }
        } else {
            (dataset_data.clone(), total)
        };

        (sampled_data, sentences_to_use)
    }

    /// Deterministically cap task-specific source rows before scoring.
    ///
    /// `max_examples = Some(0)` is an explicit empty cap, matching the generic sampler.
    /// The original document order is restored after selection so scoring and receipts do not
    /// depend on hash rank.
    fn sample_documents<T>(documents: Vec<T>, config: &TaskEvalConfig) -> Vec<T> {
        let Some(max) = config.max_examples else {
            return documents;
        };
        if max >= documents.len() {
            return documents;
        }

        let seed = config.seed.unwrap_or(42);
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut indices: Vec<(usize, u64)> = (0..documents.len())
            .map(|index| {
                let mut hasher = DefaultHasher::new();
                seed.hash(&mut hasher);
                index.hash(&mut hasher);
                (index, hasher.finish())
            })
            .collect();
        indices.sort_by_key(|(_, hash)| *hash);
        let selected: std::collections::HashSet<usize> = indices
            .into_iter()
            .take(max)
            .map(|(index, _)| index)
            .collect();

        documents
            .into_iter()
            .enumerate()
            .filter_map(|(index, doc)| selected.contains(&index).then_some(doc))
            .collect()
    }

    fn evaluate_backend_on_loaded(
        &self,
        task: Task,
        dataset: DatasetId,
        backend_name: &str,
        sampled_data: &LoadedDataset,
        sentences_to_use: usize,
        config: &TaskEvalConfig,
    ) -> TaskEvalResult {
        let seed = config.seed.unwrap_or(42);
        let requested_backend_name = backend_name;
        // Use the same canonical spelling accepted by the factory and typed
        // backend API before compatibility checks and zero-shot dispatch.
        let backend_name = BackendName::try_parse(backend_name)
            .map(|name| name.as_str())
            .unwrap_or(backend_name);
        // Try to evaluate backend (handles backend creation internally)
        let start = Instant::now();
        match self.try_evaluate_backend(task, dataset, backend_name, sampled_data, config) {
            Ok(ok) => {
                let metrics = ok.metrics;
                let backend_display = ok.backend_display;
                let duration = start.elapsed().as_secs_f64() * 1000.0;
                let num_examples = ok.actual_example_count.unwrap_or_else(|| {
                    if task.is_coref_family() {
                        metrics
                            .get("num_docs")
                            .copied()
                            .map(|n| n.max(0.0) as usize)
                            .unwrap_or(sentences_to_use)
                    } else {
                        sentences_to_use
                    }
                });

                // Familiarity uses extracted entity types. Dialog acts and text classes have their own label vocabulary.
                let label_shift = if config.compute_familiarity
                    && !matches!(
                        task,
                        Task::TextClassification | Task::SpeechActClassification
                    ) {
                    self.compute_familiarity_if_zero_shot(backend_name, sampled_data)
                } else {
                    None
                };

                // Run robustness testing if enabled
                #[cfg(feature = "eval")]
                let robustness_result: Option<
                    super::robustness::RobustnessResults,
                > = if config.robustness && matches!(task, Task::NER | Task::DiscontinuousNER) {
                    self.compute_robustness(backend_name, sampled_data, config)
                } else {
                    None
                };

                // Compute stratified metrics (use per-example scores if available)
                // Extract per-example scores once and reuse for both stratified metrics and confidence intervals
                let per_example_opt =
                    { lock::<Option<PerExampleScores>>(&self.per_example_scores_cache).clone() };

                let stratified = if matches!(task, Task::NER | Task::DiscontinuousNER) {
                    if let Some(per_example) = per_example_opt.as_ref() {
                        self.compute_stratified_metrics_from_scores(
                            sampled_data,
                            &metrics,
                            Some(per_example),
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };

                // Compute confidence intervals if requested (use per-example scores if available)
                let confidence_intervals = if config.confidence_intervals {
                    per_example_opt.as_ref().and_then(|per_example| {
                        self.compute_confidence_intervals_from_scores(per_example)
                    })
                } else {
                    None
                };

                // Clear cache after use
                let mut cache = lock(&self.per_example_scores_cache);
                *cache = None;

                // Extract KB version if available
                let kb_version = Self::extract_kb_version(sampled_data);

                TaskEvalResult {
                    task,
                    dataset,
                    backend: backend_name.to_string(),
                    backend_display: backend_display.clone(),
                    seed,
                    success: true,
                    error: None,
                    metrics,
                    num_examples,
                    duration_ms: Some(duration),
                    label_shift,
                    #[cfg(feature = "eval")]
                    robustness: robustness_result,
                    #[cfg(not(feature = "eval"))]
                    robustness: None,
                    stratified,
                    confidence_intervals,
                    kb_version,
                    provenance: self.run_provenance(ProvenanceInput {
                        task,
                        requested_backend_name,
                        effective_backend_name: backend_name,
                        backend_display,
                        dataset: sampled_data,
                        config,
                        configured_labels: ok.configured_labels,
                        ner_label_policy: ok.ner_label_policy,
                        construction_receipt: ok.construction_receipt,
                        scheduling: ok.scheduling,
                        evaluated_sample: ok.evaluated_sample,
                    }),
                }
            }
            Err(e) => self.failed_task_eval_result(
                dataset,
                seed,
                sentences_to_use,
                start.elapsed().as_secs_f64() * 1000.0,
                ProvenanceInput {
                    task,
                    requested_backend_name,
                    effective_backend_name: backend_name,
                    backend_display: None,
                    dataset: sampled_data,
                    config,
                    configured_labels: None,
                    ner_label_policy: None,
                    construction_receipt: BackendConstructionReceipt::default(),
                    scheduling: EvaluationScheduling::Unknown {
                        reason: "evaluation failed before its scheduling strategy was recorded"
                            .to_string(),
                    },
                    evaluated_sample: None,
                },
                e,
            ),
        }
    }

    fn failed_task_eval_result(
        &self,
        dataset: DatasetId,
        seed: u64,
        sentences_to_use: usize,
        duration_ms: f64,
        provenance: ProvenanceInput<'_>,
        error: crate::Error,
    ) -> TaskEvalResult {
        let task = provenance.task;
        let backend = provenance.effective_backend_name.to_string();
        let mut provenance = self.run_provenance(provenance);
        if matches!(error, crate::Error::FeatureNotAvailable(_)) {
            provenance.runtime.scheduling = EvaluationScheduling::NotRun {
                reason: EvalSkipReason::CapabilityUnavailable.code().into(),
            };
        }
        TaskEvalResult {
            task,
            dataset,
            backend,
            backend_display: None,
            seed,
            success: false,
            error: Some(error.to_string()),
            metrics: HashMap::new(),
            num_examples: sentences_to_use,
            duration_ms: Some(duration_ms),
            label_shift: None,
            #[cfg(feature = "eval")]
            robustness: None,
            #[cfg(not(feature = "eval"))]
            robustness: None,
            stratified: None,
            confidence_intervals: None,
            kb_version: None,
            provenance,
        }
    }

    fn run_provenance(&self, input: ProvenanceInput<'_>) -> EvalRunProvenance {
        let mut provenance = EvalRunProvenance {
            schema_version: EXPLICIT_SKIP_SCHEMA_VERSION,
            build: current_build_provenance(),
            dataset: DatasetRunProvenance {
                source_url: input.dataset.source_url.clone(),
                data_source: input.dataset.data_source.to_string(),
                content_sha256: None,
                s3_fallback: None,
                split: input.dataset.metadata.split.clone(),
                version: input.dataset.metadata.version.clone(),
                language: input.dataset.metadata.language.clone(),
                observed_language: input.dataset.metadata.observed_language.clone(),
                domain: input.dataset.metadata.domain.clone(),
                sentence_count: input.dataset.sentences.len(),
                entity_count: input.dataset.entity_count(),
            },
            backend: BackendRunProvenance {
                requested: input.requested_backend_name.to_string(),
                effective: input.effective_backend_name.to_string(),
                display_name: input.backend_display,
                configured_labels: input.configured_labels,
                model_artifacts: artifact_status(input.construction_receipt),
                execution: ExecutionProvenanceStatus::default(),
            },
            runtime: EvalRuntimeProvenance {
                seed: input.config.seed.unwrap_or(42),
                cached_only: input.config.require_cached,
                max_examples: input.config.max_examples,
                confidence_intervals: input.config.confidence_intervals,
                robustness: input.config.robustness,
                relation_threshold: input.config.relation_threshold,
                relation_prompt: input.config.relation_prompt_policy(input.task),
                coref_predicted_mentions: input.config.experimental_coref_policy(input.task),
                ner_inference: Self::ner_inference_provenance(
                    input.task,
                    input.effective_backend_name,
                ),
                scheduling: input.scheduling,
            },
            evaluated_sample: input.evaluated_sample,
            observation_id: None,
            muxer_run_id: self.muxer_run_id.clone(),
            policy_cohort_key: policy_cohort_key_with_schema(
                input.task,
                input.dataset.id,
                input.config.relation_schema.as_ref(),
                input.config.max_examples,
                input.config.require_cached,
                input.config.coref_use_gold_mentions,
                input.config.coref_predicted_mentions,
            ),
            ner_label_policy: input.ner_label_policy,
        };
        self.attach_muxer_identity(
            &mut provenance,
            input.task,
            input.dataset.id,
            input.effective_backend_name,
        );
        provenance
    }

    /// Stamp an otherwise-valid receipt with the muxer join data known before inference.
    fn attach_muxer_identity(
        &self,
        provenance: &mut EvalRunProvenance,
        task: Task,
        dataset: DatasetId,
        effective_backend_name: &str,
    ) {
        if let Some(run_id) = provenance.muxer_run_id.as_deref() {
            let sequence = OBSERVATION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let started_ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            provenance.observation_id = Some(format!(
                "{run_id}|task={:?}|dataset={:?}|backend={}|pid={}|started_ns={}|seq={sequence}",
                task,
                dataset,
                effective_backend_name,
                std::process::id(),
                started_ns,
            ));
        }
    }

    /// Receipt for a result that failed before the generic dataset loader produced data.
    ///
    /// Only requested configuration is recorded; loader and scoring facts remain explicit
    /// defaults rather than being reconstructed from cache paths or catalog guesses.
    fn unavailable_dataset_provenance(
        &self,
        task: Task,
        dataset: DatasetId,
        backend_name: &str,
        config: &TaskEvalConfig,
        reason: &str,
    ) -> EvalRunProvenance {
        let mut provenance = EvalRunProvenance {
            schema_version: EXPLICIT_SKIP_SCHEMA_VERSION,
            build: current_build_provenance(),
            dataset: DatasetRunProvenance {
                source_url: dataset.download_url().to_string(),
                data_source: "unavailable before dataset load".to_string(),
                ..Default::default()
            },
            backend: BackendRunProvenance {
                requested: backend_name.to_string(),
                effective: backend_name.to_string(),
                ..Default::default()
            },
            runtime: EvalRuntimeProvenance {
                seed: config.seed.unwrap_or(42),
                cached_only: config.require_cached,
                max_examples: config.max_examples,
                confidence_intervals: config.confidence_intervals,
                robustness: config.robustness,
                relation_threshold: config.relation_threshold,
                relation_prompt: config.relation_prompt_policy(task),
                coref_predicted_mentions: config.experimental_coref_policy(task),
                scheduling: EvaluationScheduling::NotRun {
                    reason: reason.to_string(),
                },
                ..Default::default()
            },
            evaluated_sample: None,
            observation_id: None,
            muxer_run_id: self.muxer_run_id.clone(),
            policy_cohort_key: policy_cohort_key_with_schema(
                task,
                dataset,
                config.relation_schema.as_ref(),
                config.max_examples,
                config.require_cached,
                config.coref_use_gold_mentions,
                config.coref_predicted_mentions,
            ),
            ner_label_policy: None,
        };
        self.attach_muxer_identity(&mut provenance, task, dataset, backend_name);
        provenance
    }

    fn ner_inference_provenance(task: Task, backend_name: &str) -> NerInferenceProvenance {
        if matches!(
            task,
            Task::TextClassification | Task::SpeechActClassification
        ) {
            return NerInferenceProvenance::default();
        }
        if task == Task::NER && uses_runtime_ner_schema(backend_name) {
            return NerInferenceProvenance {
                threshold: InferenceSettingProvenance::Known {
                    value: serde_json::json!(if backend_name == "otter_bi" { 0.2 } else { 0.5 }),
                },
                ..Default::default()
            };
        }
        let uses_evaluator_threshold = matches!(
            backend_name,
            "nuner"
                | "gliner_onnx"
                | "gliner"
                | "gliner2_fastino"
                | "gliner25"
                | "gliner_candle"
                | "gliner_poly"
                | "universal_ner"
        ) || (task == Task::Temporal
            && backend_name == "gliner_multitask");
        NerInferenceProvenance {
            threshold: if uses_evaluator_threshold {
                InferenceSettingProvenance::Known {
                    value: serde_json::json!(0.5),
                }
            } else {
                InferenceSettingProvenance::Unknown {
                    reason: "evaluator did not supply a NER threshold for this backend".to_string(),
                }
            },
            ..Default::default()
        }
    }

    /// Run comprehensive evaluation across all valid combinations.
    pub fn evaluate_all(&self, config: TaskEvalConfig) -> Result<ComprehensiveEvalResults> {
        if let Some(schema) = &config.relation_schema {
            schema.validate()?;
        }
        let seed = config.seed.unwrap_or(42);
        let mut results = Vec::new();
        let mut tasks_evaluated = Vec::new();
        let mut datasets_used = Vec::new();
        let mut backends_tested: Vec<String> = Vec::new();
        let mut dataset_cache: HashMap<DatasetId, DatasetLoadReceipt> = HashMap::new();
        let mut sampled_cache: HashMap<(Task, DatasetId), (LoadedDataset, usize)> = HashMap::new();

        // Determine which tasks to evaluate
        let mut tasks = if config.tasks.is_empty() {
            Task::all().to_vec()
        } else {
            config.tasks.clone()
        };

        tasks.retain(|task| *task != Task::InterDocCoref);
        if tasks.is_empty() {
            return Err(crate::Error::FeatureNotAvailable(
                "Inter-document evaluation requires a cross-document resolver and source cluster identities. TaskEvaluator currently has document-level resolvers.".into(),
            ));
        }

        for task in &tasks {
            tasks_evaluated.push(*task);

            // Get suitable datasets for this task
            let datasets = if config.datasets.is_empty() {
                get_task_datasets(*task)
            } else {
                // Filter to datasets that support this task
                config
                    .datasets
                    .iter()
                    .filter(|d| dataset_tasks(**d).contains(task))
                    .copied()
                    .collect()
            };

            for dataset in &datasets {
                if !datasets_used.contains(dataset) {
                    datasets_used.push(*dataset);
                }
                let allowed = get_task_backends(*task);
                let supports_task =
                    |name: &str| allowed.contains(&canonical_task_backend_name(*task, name));
                let backends: Vec<String> = if config.backends.is_empty() {
                    allowed.iter().map(|s| s.to_string()).collect()
                } else {
                    // Multi-task runs select eligible pairs. A caller requesting one task
                    // and named backends should receive a reason for each unavailable pair.
                    config
                        .backends
                        .iter()
                        .filter(|b| config.tasks.len() == 1 || supports_task(b))
                        .cloned()
                        .collect()
                };
                let span_limitation = match task {
                    Task::RelationExtraction => dataset.relation_span_limitation(),
                    _ => None,
                };
                let (compatible_backends, incompatible_backends): (Vec<String>, Vec<String>) =
                    backends.into_iter().partition(|b| {
                        supports_task(b)
                            && span_limitation.is_none()
                            && Self::is_backend_compatible(b, *dataset)
                    });

                // Add incompatible backends as results with clear error message
                for backend_name in &incompatible_backends {
                    if !backends_tested.contains(backend_name) {
                        backends_tested.push(backend_name.clone());
                    }
                    let (skip_reason, detail) = match span_limitation {
                        _ if !supports_task(backend_name) => (
                            EvalSkipReason::CapabilityUnavailable,
                            format!(
                                "Backend '{backend_name}' has no evaluator for {} in this build",
                                task.code()
                            ),
                        ),
                        Some(reason) => (EvalSkipReason::CapabilityUnavailable, reason.to_string()),
                        None => (
                            EvalSkipReason::IncompatibleEntityTypes,
                            format!(
                            "incompatible: backend '{}' doesn't support dataset entity types: {:?}",
                            backend_name, dataset.entity_types()
                        ),
                        ),
                    };
                    let provenance = self.unavailable_dataset_provenance(
                        *task,
                        *dataset,
                        backend_name,
                        &config,
                        skip_reason.code(),
                    );
                    results.push(TaskEvalResult {
                        task: *task,
                        dataset: *dataset,
                        backend: backend_name.to_string(),
                        backend_display: None,
                        seed,
                        success: false,
                        error: Some(detail),
                        metrics: HashMap::new(),
                        num_examples: 0,
                        duration_ms: None,
                        label_shift: None,
                        #[cfg(feature = "eval")]
                        robustness: None,
                        #[cfg(not(feature = "eval"))]
                        robustness: None,
                        stratified: None,
                        confidence_intervals: None,
                        kb_version: None,
                        provenance,
                    });
                }

                if compatible_backends.is_empty() {
                    continue;
                }

                let backends = compatible_backends;

                // Load dataset once per dataset id and reuse across backends.
                if !dataset_cache.contains_key(dataset) {
                    let loadable = crate::eval::LoadableDatasetId::try_from(*dataset)
                        .map_err(|e| crate::Error::InvalidInput(format!("{}", e)))?;
                    let loaded = if config.require_cached {
                        self.loader.load_with_receipt(loadable)
                    } else {
                        self.loader.load_or_download_with_receipt(loadable)
                    };
                    match loaded {
                        Ok(d) => {
                            dataset_cache.insert(*dataset, d);
                        }
                        Err(e) => {
                            for backend_name in &backends {
                                if !backends_tested.contains(backend_name) {
                                    backends_tested.push(backend_name.clone());
                                }
                                results.push(TaskEvalResult {
                                    task: *task,
                                    dataset: *dataset,
                                    backend: backend_name.to_string(),
                                    backend_display: None,
                                    seed,
                                    success: false,
                                    error: Some(format!("Failed to load dataset: {}", e)),
                                    metrics: HashMap::new(),
                                    num_examples: 0,
                                    duration_ms: None,
                                    label_shift: None,
                                    #[cfg(feature = "eval")]
                                    robustness: None,
                                    #[cfg(not(feature = "eval"))]
                                    robustness: None,
                                    stratified: None,
                                    confidence_intervals: None,
                                    kb_version: None,
                                    provenance: self.unavailable_dataset_provenance(
                                        *task,
                                        *dataset,
                                        backend_name,
                                        &config,
                                        "dataset load failed before evaluation",
                                    ),
                                });
                            }
                            continue;
                        }
                    }
                }

                let receipt = dataset_cache.get(dataset).expect("cache populated");
                let dataset_data = &receipt.dataset;

                if dataset_data.sentences.is_empty() {
                    for backend_name in &backends {
                        if !backends_tested.contains(backend_name) {
                            backends_tested.push(backend_name.clone());
                        }
                        results.push(TaskEvalResult {
                            task: *task,
                            dataset: *dataset,
                            backend: backend_name.to_string(),
                            backend_display: None,
                            seed,
                            success: false,
                            error: Some(format!(
                                "Dataset '{}' is empty (no sentences found)",
                                dataset.name()
                            )),
                            metrics: HashMap::new(),
                            num_examples: 0,
                            duration_ms: None,
                            label_shift: None,
                            #[cfg(feature = "eval")]
                            robustness: None,
                            #[cfg(not(feature = "eval"))]
                            robustness: None,
                            stratified: None,
                            confidence_intervals: None,
                            kb_version: None,
                            provenance: self.unavailable_dataset_provenance(
                                *task,
                                *dataset,
                                backend_name,
                                &config,
                                "loaded dataset contained no sentences",
                            ),
                        });
                    }
                    continue;
                }

                sampled_cache.entry((*task, *dataset)).or_insert_with(|| {
                    let (sampled, n) = Self::sample_dataset_for_task(*task, dataset_data, &config);
                    (sampled, n)
                });
                let (sampled_data, sentences_to_use) = sampled_cache
                    .get(&(*task, *dataset))
                    .expect("sampled cache populated");

                for backend_name in &backends {
                    if !backends_tested.contains(backend_name) {
                        backends_tested.push(backend_name.clone());
                    }
                    let mut result = self.evaluate_backend_on_loaded(
                        *task,
                        *dataset,
                        backend_name,
                        sampled_data,
                        *sentences_to_use,
                        &config,
                    );
                    result.provenance.dataset.content_sha256 = Some(receipt.content_sha256.clone());
                    result.provenance.dataset.s3_fallback = receipt.s3_fallback;
                    results.push(result);
                }
            }
        }

        let skipped = results.iter().filter(|r| r.is_skipped()).count();
        let failed = results
            .iter()
            .filter(|r| !r.success && !r.is_skipped())
            .count();
        let summary = EvalSummary {
            total_combinations: results.len(),
            successful: results.iter().filter(|r| r.success).count(),
            failed,
            skipped,
            tasks: tasks_evaluated,
            datasets: datasets_used,
            backends: backends_tested,
        };

        #[cfg(feature = "eval-profiling")]
        profiling::print_summary();

        // Store results in history if available
        if let Some(ref history) = self.history {
            for result in &results {
                let entry = super::history::EvalHistoryEntry::from(result);
                if let Err(e) = history.append_entry(&entry) {
                    log::warn!("Failed to store result in history: {}", e);
                }
            }
        }

        Ok(ComprehensiveEvalResults { results, summary })
    }

    /// Check if backend is compatible with dataset entity types.
    ///
    /// - `stacked`: Compatible with most types (combines pattern+heuristic)
    /// - ML backends: Always compatible (zero-shot or trained)
    /// - `pattern`: Only structured entities (not named entities)
    /// - `heuristic`: Only Person, Organization, Location
    pub(crate) fn is_backend_compatible(backend_name: &str, dataset: DatasetId) -> bool {
        let entity_types = dataset.entity_types();
        let normalized_types: Vec<String> = entity_types.iter().map(|t| t.to_lowercase()).collect();

        match backend_name {
            // Stacked combines pattern+heuristic, so it's compatible with most types
            "stacked" => true,
            // Classical backends in this repo are trained/implemented for CoNLL-style tags.
            "crf" | "hmm" | "heuristic_crf" => {
                let supported = [
                    "person",
                    "per",
                    "organization",
                    "org",
                    "location",
                    "loc",
                    "misc",
                ];
                normalized_types
                    .iter()
                    .all(|t| supported.iter().any(|s| t == s || t.starts_with(s)))
            }
            // ML backends are zero-shot or trained, so compatible
            "bert_onnx" | "candle_ner" | "nuner" | "nuner_4k" | "b2ner" | "gliner_onnx"
            | "gliner_candle" | "gliner_multitask" | "gliner_pii" | "gliner_relex" | "w2ner"
            | "gliner_poly" | "deberta_v3" | "albert" | "universal_ner" => true,
            // Pattern only does structured entities (not named entities)
            "pattern" => dataset.has_timex_span_reader(),
            // Heuristic only does Person, Organization, Location
            "heuristic" => {
                let supported = [
                    "person",
                    "per",
                    "organization",
                    "org",
                    "location",
                    "loc",
                    "misc",
                ];
                normalized_types
                    .iter()
                    .all(|t| supported.iter().any(|s| t == s || t.starts_with(s)))
            }
            _ => true, // Unknown backends - assume compatible
        }
    }

    /// Evaluate a backend on a task with actual inference and metrics.
    ///
    /// This implementation:
    /// 1. Creates backend instance via `BackendFactory`
    /// 2. Runs inference on dataset examples
    /// 3. Computes task-specific metrics (P/R/F1 for NER, MUC/B³/CEAF for coref, etc.)
    /// 4. Returns metrics as a map
    fn try_evaluate_backend(
        &self,
        task: Task,
        dataset: DatasetId,
        backend_name: &str,
        dataset_data: &LoadedDataset,
        config: &TaskEvalConfig,
    ) -> Result<BackendEvalOk> {
        if config.temporal_stratification {
            return Err(crate::Error::FeatureNotAvailable(
                "Temporal stratification requires per-example timestamps, which this evaluator does not load"
                    .to_string(),
            ));
        }

        // Validate task-dataset compatibility
        let dataset_tasks = dataset_tasks(dataset);
        if !dataset_tasks.contains(&task) {
            return Err(crate::Error::InvalidInput(format!(
                "Dataset {:?} does not support task {:?}",
                dataset, task
            )));
        }

        // Validate task-backend compatibility
        if !get_task_backends(task).contains(&canonical_task_backend_name(task, backend_name)) {
            return Err(crate::Error::InvalidInput(format!(
                "Backend '{}' does not support task {:?}",
                backend_name, task
            )));
        }

        // Run task-specific evaluation
        match task {
            Task::NER
            | Task::DiscontinuousNER
            | Task::EventExtraction
            | Task::DiscourseSegmentation => {
                let defer_label_conditioned_load = !dataset.entity_types().is_empty()
                    && matches!(
                        backend_name,
                        "nuner"
                            | "gliner_onnx"
                            | "gliner"
                            | "gliner_candle"
                            | "gliner_multitask"
                            | "gliner2_fastino"
                            | "gliner25"
                            | "gliner_poly"
                            | "universal_ner"
                    );
                // `evaluate_ner_task` caches one label-aware instance per worker.
                // Constructing one here first would load GLiNER/Fastino twice and
                // make the recorded receipt describe an unused instance.
                let (backend, construction_receipt) = if defer_label_conditioned_load {
                    (None, BackendConstructionReceipt::default())
                } else {
                    let (backend, receipt) = BackendFactory::create_with_provenance(backend_name)?;
                    (Some(backend), receipt)
                };
                let backend_display = backend
                    .as_ref()
                    .map(|backend| {
                        let name = backend.name().trim();
                        if name.is_empty() || name.eq_ignore_ascii_case("unknown") {
                            backend_name.to_string()
                        } else {
                            name.to_string()
                        }
                    })
                    .or_else(|| Some(backend_name.to_string()));
                if let Some(backend) = backend.as_ref() {
                    if !backend.is_available() {
                        return Err(crate::Error::FeatureNotAvailable(format!(
                            "Backend '{}' is not available (feature not enabled or model not loaded)",
                            backend_name
                        )));
                    }
                }
                let ner = self.evaluate_ner_task(
                    backend_name,
                    backend.as_deref(),
                    dataset,
                    dataset_data,
                    config,
                )?;
                let NerEvaluationReceipt {
                    metrics,
                    configured_labels,
                    label_policy,
                    construction_receipt: zero_shot_receipt,
                    scheduling,
                } = ner;
                let construction_receipt = if zero_shot_receipt.model_artifacts.is_some() {
                    zero_shot_receipt
                } else {
                    construction_receipt
                };
                Ok(BackendEvalOk {
                    metrics,
                    actual_example_count: None,
                    evaluated_sample: None,
                    backend_display,
                    configured_labels,
                    ner_label_policy: Some(label_policy),
                    construction_receipt,
                    scheduling,
                })
            }
            Task::Temporal => {
                let documents = Self::sample_documents(
                    self.loader.cached_timex_sentences(
                        dataset,
                        dataset_data.metadata.version.as_deref(),
                    )?,
                    config,
                );
                let (backend, construction_receipt) =
                    BackendFactory::create_with_provenance(backend_name)?;
                let (metrics, gold_item_count) =
                    super::temporal_expressions::score(&documents, &*backend)?;
                Ok(BackendEvalOk {
                    metrics,
                    actual_example_count: Some(documents.len()),
                    evaluated_sample: Some(EvaluatedSampleProvenance {
                        schema_version: 1,
                        unit: EvaluatedSampleUnit::Sentence,
                        sample_sha256: None,
                        relation_producer_documents: Default::default(),
                        unit_count: documents.len(),
                        gold_item_count,
                    }),
                    backend_display: Some(backend.name().to_string()),
                    configured_labels: backend
                        .as_zero_shot()
                        .map(|_| vec![super::temporal_expressions::LABEL.to_string()]),
                    ner_label_policy: None,
                    construction_receipt,
                    scheduling: EvaluationScheduling::Sequential,
                })
            }
            Task::IntraDocCoref | Task::AbstractAnaphora => {
                let metrics = self.evaluate_coref_task(task, backend_name, dataset_data, config)?;
                Ok(BackendEvalOk {
                    metrics,
                    actual_example_count: None,
                    evaluated_sample: None,
                    backend_display: None,
                    configured_labels: None,
                    ner_label_policy: None,
                    construction_receipt: BackendConstructionReceipt::default(),
                    scheduling: EvaluationScheduling::Sequential,
                })
            }
            Task::RelationExtraction => {
                // Relation extraction requires a Model backend
                let (backend, construction_receipt) =
                    BackendFactory::create_with_provenance(backend_name)?;
                let backend_display = {
                    let n = backend.name().trim();
                    if n.is_empty() || n.eq_ignore_ascii_case("unknown") {
                        Some(backend_name.to_string())
                    } else {
                        Some(n.to_string())
                    }
                };
                // Check availability before evaluation
                if !backend.is_available() {
                    return Err(crate::Error::FeatureNotAvailable(format!(
                        "Backend '{}' is not available (feature not enabled or model not loaded)",
                        backend_name
                    )));
                }
                let relation =
                    self.evaluate_relation_task(backend_name, &*backend, dataset_data, config)?;
                let evaluated_sample = EvaluatedSampleProvenance {
                    schema_version: 1,
                    unit: EvaluatedSampleUnit::Document,
                    sample_sha256: Some(relation.sample_sha256),
                    relation_producer_documents: relation.producer_documents,
                    unit_count: relation.document_count,
                    gold_item_count: relation.gold_relation_count,
                };
                Ok(BackendEvalOk {
                    metrics: relation.metrics,
                    actual_example_count: Some(relation.document_count),
                    evaluated_sample: Some(evaluated_sample),
                    backend_display,
                    configured_labels: None,
                    ner_label_policy: None,
                    construction_receipt,
                    scheduling: EvaluationScheduling::Sequential,
                })
            }
            Task::TextClassification | Task::SpeechActClassification => {
                self.evaluate_text_classification_task(backend_name, dataset, dataset_data)
            }
            _ => Err(crate::Error::InvalidInput(format!(
                "Task {} is catalogued but not yet supported by TaskEvaluator",
                task.code()
            ))),
        }
    }

    /// Evaluate NER task with actual inference.
    fn evaluate_ner_task(
        &self,
        backend_name: &str,
        backend: Option<&dyn Model>,
        dataset: DatasetId,
        dataset_data: &LoadedDataset,
        _config: &TaskEvalConfig,
    ) -> Result<NerEvaluationReceipt> {
        use crate::eval::metrics::compute_document_extraction_quality_metrics;
        use crate::eval::ner_metrics::{evaluate_entities, NerEvalResults};

        #[cfg(feature = "eval-profiling")]
        profiling::start("evaluate_ner_task");

        // Pre-allocate vectors with estimated capacity to reduce reallocations
        let estimated_entities = dataset_data.sentences.len() * 3; // Rough estimate: ~3 entities per sentence
        let mut all_gold = Vec::with_capacity(estimated_entities);
        let mut all_predicted = Vec::with_capacity(estimated_entities);
        let mut eval_results = NerEvalResults::new();
        let mut total_chars = 0;
        let start_time = Instant::now();

        // Track per-example scores for stratified metrics and confidence intervals
        // Always track for NER tasks (needed for per-type metrics)
        // Note: This function is only called for NER/DiscontinuousNER tasks
        let track_per_example = true;
        let mut per_example_scores: Vec<(Vec<Entity>, Vec<Entity>, String)> = Vec::new();

        // Extract dataset entity types and map to model-compatible labels
        let dataset_labels = dataset.entity_types();
        let mapped_labels = Self::map_dataset_labels_to_model(dataset_labels, backend_name);
        let dataset_label_space: BTreeSet<String> = dataset_labels
            .iter()
            .map(|label| canonical_entity_type_label(&EntityType::from_label(label)))
            .collect();

        // Debug: log mapped labels for zero-shot models
        if std::env::var("ANNO_DEBUG_LABELS").is_ok() {
            eprintln!(
                "DEBUG [{}]: dataset_labels={:?} mapped_labels={:?}",
                backend_name, dataset_labels, mapped_labels
            );
        }

        // Check if this is a zero-shot backend that needs custom labels
        let is_zero_shot = matches!(
            backend_name.to_lowercase().as_str(),
            "nuner"
                | "gliner_onnx"
                | "gliner_candle"
                | "gliner_multitask"
                | "gliner2_fastino"
                | "gliner25"
                | "gliner_poly"
                | "universal_ner"
        );

        let use_runtime_schema = uses_runtime_ner_schema(backend_name) && !mapped_labels.is_empty();
        let label_refs: Vec<&str> = mapped_labels.iter().map(String::as_str).collect();
        let extract_with_loaded_model = |text: &str| {
            let model = backend.ok_or_else(|| {
                crate::Error::InvalidInput(format!(
                    "Zero-shot backend '{backend_name}' requires dataset labels"
                ))
            })?;
            if use_runtime_schema {
                let ner = model.as_zero_shot().ok_or_else(|| {
                    crate::Error::InvalidInput(format!(
                        "Backend '{backend_name}' does not implement requested-schema extraction"
                    ))
                })?;
                return ner.extract_with_types(text, &label_refs, ner.default_threshold());
            }
            model.extract_entities(text, None)
        };

        // Process sentences (parallel if rayon is available, sequential otherwise)
        let total_sentences = dataset_data.sentences.len();
        let mut zero_shot_construction_receipt = BackendConstructionReceipt::default();
        let scheduling;

        #[cfg(feature = "eval-parallel")]
        {
            use rayon::prelude::*;
            use std::cell::RefCell;
            use std::collections::HashSet;
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Arc;

            // For parallel processing, use thread-local storage to cache backends per thread
            // This avoids the need to share state across threads while still caching per thread
            // Using CachedBackend enum instead of Box<dyn Any> to avoid downcast issues
            thread_local! {
                // Store (normalized_name, backend_name_used_for_creation, backend, receipt).
                // Hashes belong to construction, so warm cache hits clone this receipt.
                // Using enum instead of Box<dyn Any> for type safety
                static THREAD_CACHED_BACKEND: RefCell<Option<(String, String, CachedBackend, BackendConstructionReceipt)>> = const { RefCell::new(None) };
            }

            // Normalize backend name to lowercase for consistent caching
            let backend_name_normalized = backend_name.to_lowercase();
            let backend_name_arc = Arc::new(backend_name_normalized);
            let mapped_labels_arc = Arc::new(mapped_labels.clone());
            let is_zero_shot_flag = is_zero_shot;
            let observed_construction_receipts = Arc::new(Mutex::new(Vec::new()));
            let worker_threads = Arc::new(Mutex::new(HashSet::new()));
            let configured_rayon_threads = rayon::current_num_threads();

            let progress_counter = AtomicUsize::new(0);
            let last_progress_percent = Arc::new(Mutex::new(0));
            let start_time_arc = Arc::new(Mutex::new(start_time));

            let all_results: Vec<_> = dataset_data.sentences
                .par_iter()
                .enumerate()
                .map(|(idx, sentence)| {
                    lock(&worker_threads).insert(std::thread::current().id());
                    let text = sentence.text();
                    let chars_count = text.chars().count();

                    // Extract gold entities (clone necessary for parallel processing)
                    let gold_entities: Vec<Entity> = sentence.entities().iter().map(|g| {
                        let mut entity = Entity::new(
                            g.text.clone(), // Clone necessary: sentence.entities() returns references
                            g.entity_type.clone(), // Clone necessary: sentence.entities() returns references
                            g.start,
                            g.end,
                            1.0,
                        );
                        entity.provenance = Some(crate::Provenance::ml("gold", 1.0));
                        entity
                    }).collect();

                    // Run inference - use thread-local cached backend for zero-shot models
                    let entities_result = if is_zero_shot_flag && !mapped_labels_arc.is_empty() {
                        THREAD_CACHED_BACKEND.with(|cache| {
                            let mut cached = cache.borrow_mut();
                            // Check if we have a cached backend for this backend_name (case-insensitive)
                            let backend_name_lower = backend_name_arc.as_str().to_lowercase();
                            if let Some((ref cached_name, ref _creation_name, ref backend, ref receipt)) = *cached {
                                if cached_name.to_lowercase() == backend_name_lower {
                                    observe_construction_receipt(
                                        &observed_construction_receipts,
                                        receipt,
                                    );
                                    // Use cached backend - no downcast needed, enum is type-safe
                                    return Self::extract_with_cached_backend(
                                        backend,
                                        &text,
                                        &mapped_labels_arc,
                                    );
                                }
                            }
                            // Create and cache new backend for this thread
                            let creation_name = backend_name_arc.as_str().to_string();
                            match Self::create_zero_shot_backend(backend_name_arc.as_str()) {
                                Ok(new_backend) => {
                                    let receipt = Self::cached_backend_construction_receipt(&new_backend);
                                    observe_construction_receipt(
                                        &observed_construction_receipts,
                                        &receipt,
                                    );
                                    let result = Self::extract_with_cached_backend(
                                        &new_backend,
                                        &text,
                                        &mapped_labels_arc,
                                    );
                                    // Store normalized (lowercase) name for matching, and creation name for reference
                                    *cached = Some((backend_name_lower, creation_name, new_backend, receipt));
                                    result
                                }
                                Err(e) => Err(e),
                            }
                        })
                    } else {
                        extract_with_loaded_model(&text)
                    };

                    // Update progress with time estimates
                    let processed = progress_counter.fetch_add(1, Ordering::Relaxed) + 1;
                    let current_percent = (processed * 100) / total_sentences;
                    let mut last_percent = lock(&last_progress_percent);
                    if current_percent >= *last_percent + 10 || processed.is_multiple_of(10) {
                        let elapsed = lock(&start_time_arc).elapsed();
                        let elapsed_secs = elapsed.as_secs_f64();
                        let rate = if elapsed_secs > 0.0 {
                            processed as f64 / elapsed_secs
                        } else {
                            0.0
                        };
                        let remaining = if rate > 0.0 {
                            ((total_sentences - processed) as f64 / rate) as u64
                        } else {
                            0
                        };
                        let remaining_str = if remaining > 0 {
                            format!(" (~{}s remaining)", remaining)
                        } else {
                            String::new()
                        };
                        eprint!("\rProcessing: {}/{} sentences ({:.0}%) for backend '{}' on dataset '{}'{}\x1b[K",
                            processed, total_sentences, current_percent, backend_name, dataset, remaining_str);
                        *last_percent = current_percent;
                    }

                    let text = sentence.text();
                    (idx, chars_count, gold_entities, entities_result, text.to_string())
                })
                .collect();

            let observed = lock(&observed_construction_receipts);
            if let Some(first) = observed.first() {
                if observed.iter().any(|receipt| receipt != first) {
                    return Err(crate::Error::Inference(
                        "parallel zero-shot backend instances selected different artifact receipts"
                            .to_string(),
                    ));
                }
                zero_shot_construction_receipt = first.clone();
            }
            scheduling = EvaluationScheduling::Rayon {
                configured_threads: configured_rayon_threads,
                effective_threads: lock(&worker_threads).len(),
            };

            // Final progress update with timing
            let total_elapsed = start_time.elapsed();
            let total_secs = total_elapsed.as_secs_f64();
            let (time_str, rate_str) = if total_secs >= 0.01 {
                (
                    format!("{:.2}s", total_secs),
                    format!("{:.1} sentences/s", total_sentences as f64 / total_secs),
                )
            } else {
                let ms = total_elapsed.as_millis();
                let time_str = if ms == 0 {
                    "<1ms".to_string()
                } else {
                    format!("{ms}ms")
                };
                (time_str, "n/a".to_string())
            };
            eprint!(
                "\rProcessing: {}/{} sentences (100.0%) for backend '{}' on dataset '{}' (completed in {}, {})\x1b[K",
                total_sentences,
                total_sentences,
                backend_name,
                dataset,
                time_str,
                rate_str
            );
            eprintln!(); // Newline after progress

            // Aggregate results and track per-example scores if needed
            for (idx, chars_count, gold_entities, entities_result, text) in all_results {
                total_chars += chars_count;

                match entities_result {
                    Ok(entities) => {
                        // Entity offsets are local to each sentence, so match before merging
                        // counts. Pooling entities would make equal offsets in separate
                        // sentences look like true positives.
                        eval_results.merge(&evaluate_entities(&gold_entities, &entities));
                        if track_per_example {
                            // Clone when tracking per-example (need to store in cache)
                            all_gold.extend(gold_entities.clone());
                            all_predicted.extend(entities.clone());
                            per_example_scores.push((gold_entities, entities, text));
                        } else {
                            // Move when not tracking (more efficient)
                            all_gold.extend(gold_entities);
                            all_predicted.extend(entities);
                        }
                    }
                    Err(e) => {
                        return Err(crate::Error::Inference(format!(
                            "Backend '{backend_name}' inference failed for sentence {}: {e}",
                            idx + 1
                        )));
                    }
                }
            }
        }

        #[cfg(not(feature = "eval-parallel"))]
        {
            scheduling = EvaluationScheduling::Sequential;
            // For zero-shot backends, create a cached instance once to avoid recreating for each sentence
            // Non-parallel path still uses Box<dyn Any> for backward compatibility
            let zero_shot_backend: Option<CachedBackendAny> =
                if is_zero_shot && !mapped_labels.is_empty() {
                    Some(Self::create_zero_shot_backend_any(backend_name)?)
                } else {
                    None
                };
            if let Some(cached) = zero_shot_backend.as_ref() {
                zero_shot_construction_receipt = cached.construction_receipt.clone();
            }

            // Sequential processing (fallback when rayon not available)
            for (idx, sentence) in dataset_data.sentences.iter().enumerate() {
                // Progress reporting every 10% or every 10 sentences, whichever is more frequent
                if idx % 10 == 0 || idx == total_sentences - 1 {
                    let progress = ((idx + 1) as f64 / total_sentences as f64) * 100.0;
                    let elapsed = start_time.elapsed();
                    let elapsed_secs = elapsed.as_secs_f64();
                    let rate = if elapsed_secs > 0.0 {
                        (idx + 1) as f64 / elapsed_secs
                    } else {
                        0.0
                    };
                    let remaining = if rate > 0.0 {
                        ((total_sentences.saturating_sub(idx).saturating_sub(1)) as f64 / rate)
                            as u64
                    } else {
                        0
                    };
                    let remaining_str = if remaining > 0 {
                        format!(" (~{}s remaining)", remaining)
                    } else {
                        String::new()
                    };
                    eprint!("\rProcessing: {}/{} sentences ({:.1}%) for backend '{}' on dataset '{}'{}\x1b[K",
                        idx + 1, total_sentences, progress, backend_name, dataset, remaining_str);
                }

                let text = sentence.text();
                total_chars += text.chars().count();

                #[cfg(feature = "eval-profiling")]
                profiling::start("extract_gold_entities");
                // Extract gold entities from sentence.
                let gold_entities: Vec<Entity> = sentence
                    .entities()
                    .iter()
                    .map(|g| {
                        let mut entity =
                            Entity::new(g.text.clone(), g.entity_type.clone(), g.start, g.end, 1.0);
                        entity.provenance = Some(crate::Provenance::ml("gold", 1.0));
                        entity
                    })
                    .collect();
                #[cfg(feature = "eval-profiling")]
                profiling::stop("extract_gold_entities");

                #[cfg(feature = "eval-profiling")]
                profiling::start("backend_inference");

                // Run inference (no prediction cache).
                let entities = {
                    let inference_start = Instant::now();
                    let result = if let Some(ref cached) = zero_shot_backend {
                        // Dereference Box to get &dyn Any (not &Box<dyn Any>)
                        Self::extract_with_cached_backend_any(
                            backend_name,
                            cached.backend.as_ref(),
                            &text,
                            &mapped_labels,
                        )
                    } else {
                        extract_with_loaded_model(&text)
                    };
                    let _ = inference_start; // reserved for future profiling
                    result
                };

                #[cfg(feature = "eval-profiling")]
                profiling::stop("backend_inference");

                match entities {
                    Ok(entities) => {
                        // Match local sentence spans before aggregating counts across the
                        // dataset; offsets restart at zero for each AnnotatedSentence.
                        eval_results.merge(&evaluate_entities(&gold_entities, &entities));
                        if track_per_example {
                            // Clone when tracking per-example (need to store in cache)
                            let gold = gold_entities.clone();
                            all_gold.extend(gold_entities);
                            all_predicted.extend(entities.clone());
                            per_example_scores.push((gold, entities, text.to_string()));
                        } else {
                            // Move when not tracking (more efficient)
                            all_gold.extend(gold_entities);
                            all_predicted.extend(entities);
                        }
                    }
                    Err(e) => {
                        return Err(crate::Error::Inference(format!(
                            "Backend '{backend_name}' inference failed for sentence {}: {e}",
                            idx + 1
                        )));
                    }
                }
            }

            // Final progress update with timing
            let total_elapsed = start_time.elapsed();
            let total_secs = total_elapsed.as_secs_f64();
            let (time_str, rate_str) = if total_secs >= 0.01 {
                (
                    format!("{:.2}s", total_secs),
                    format!("{:.1} sentences/s", total_sentences as f64 / total_secs),
                )
            } else {
                let ms = total_elapsed.as_millis();
                let time_str = if ms == 0 {
                    "<1ms".to_string()
                } else {
                    format!("{ms}ms")
                };
                (time_str, "n/a".to_string())
            };
            eprint!(
                "\rProcessing: {}/{} sentences (100.0%) for backend '{}' on dataset '{}' (completed in {}, {})\x1b[K",
                total_sentences, total_sentences, backend_name, dataset, time_str, rate_str
            );
            eprintln!(); // Newline after progress
        }

        #[cfg(feature = "eval-profiling")]
        profiling::stop("evaluate_ner_task");

        #[cfg(feature = "eval-profiling")]
        profiling::start("compute_metrics");

        let elapsed = start_time.elapsed();
        let chars_per_second = if elapsed.as_secs_f64() > 0.0 {
            total_chars as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };

        #[cfg(feature = "eval-profiling")]
        profiling::stop("compute_metrics");
        let summary = eval_results.summary();

        // Build metrics map
        let mut metrics = HashMap::new();
        metrics.insert("precision".to_string(), summary.strict_precision);
        metrics.insert("recall".to_string(), summary.strict_recall);
        metrics.insert("f1".to_string(), summary.strict_f1);
        metrics.insert("exact_precision".to_string(), summary.exact_precision);
        metrics.insert("exact_recall".to_string(), summary.exact_recall);
        metrics.insert("exact_f1".to_string(), summary.exact_f1);
        metrics.insert("partial_precision".to_string(), summary.partial_precision);
        metrics.insert("partial_recall".to_string(), summary.partial_recall);
        metrics.insert("partial_f1".to_string(), summary.partial_f1);
        metrics.insert("type_precision".to_string(), summary.type_precision);
        metrics.insert("type_recall".to_string(), summary.type_recall);
        metrics.insert("type_f1".to_string(), summary.type_f1);
        metrics.insert("chars_per_second".to_string(), chars_per_second);
        metrics.insert("num_gold".to_string(), all_gold.len() as f64);
        metrics.insert("num_predicted".to_string(), all_predicted.len() as f64);

        // Primary metrics above deliberately score every emitted entity. The dataset's
        // label space is recorded only to account for broader outputs (for example,
        // DATE/MONEY emitted while scoring CoNLL) and to produce a separately named
        // closed-label diagnostic. Do not silently substitute this diagnostic for F1.
        let mut closed_label_results = NerEvalResults::new();
        let mut gold_outside_dataset_labels = 0usize;
        let mut predictions_outside_dataset_labels = 0usize;
        let mut closed_gold_count = 0usize;
        let mut closed_prediction_count = 0usize;
        for (gold, predicted, _) in &per_example_scores {
            let closed_gold: Vec<Entity> = gold
                .iter()
                .filter(|entity| {
                    dataset_label_space.contains(&canonical_entity_type_label(&entity.entity_type))
                })
                .cloned()
                .collect();
            let closed_predicted: Vec<Entity> = predicted
                .iter()
                .filter(|entity| {
                    dataset_label_space.contains(&canonical_entity_type_label(&entity.entity_type))
                })
                .cloned()
                .collect();
            gold_outside_dataset_labels += gold.len() - closed_gold.len();
            predictions_outside_dataset_labels += predicted.len() - closed_predicted.len();
            closed_gold_count += closed_gold.len();
            closed_prediction_count += closed_predicted.len();
            closed_label_results.merge(&evaluate_entities(&closed_gold, &closed_predicted));
        }
        let closed_summary = closed_label_results.summary();
        metrics.insert(
            "dataset_label_closed_precision".to_string(),
            closed_summary.strict_precision,
        );
        metrics.insert(
            "dataset_label_closed_recall".to_string(),
            closed_summary.strict_recall,
        );
        metrics.insert(
            "dataset_label_closed_f1".to_string(),
            closed_summary.strict_f1,
        );
        metrics.insert(
            "gold_outside_dataset_labels".to_string(),
            gold_outside_dataset_labels as f64,
        );
        metrics.insert(
            "predictions_outside_dataset_labels".to_string(),
            predictions_outside_dataset_labels as f64,
        );

        // CORE-KG-inspired diagnostics (heuristic): duplication + noise in predictions.
        // Sentence-local offsets and repeated mentions make cross-sentence duplicate
        // detection misleading, so scope duplicate detection to each sentence.
        let q = compute_document_extraction_quality_metrics(
            per_example_scores
                .iter()
                .map(|(_, predicted, _)| predicted.as_slice()),
        );
        metrics.insert("pred_duplication_rate".to_string(), q.duplication_rate);
        metrics.insert("pred_noise_rate".to_string(), q.noise_rate);
        metrics.insert("pred_duplicates".to_string(), q.duplicates as f64);
        metrics.insert("pred_noisy".to_string(), q.noisy as f64);

        // Store per-example scores for later use in stratified metrics and confidence intervals
        {
            // Use blocking lock for cache - it's not critical path and avoids "would block" errors
            // If lock fails (poisoned), just skip caching rather than failing the evaluation
            let mut cache_guard = lock(&self.per_example_scores_cache);
            if !per_example_scores.is_empty() {
                *cache_guard = Some(per_example_scores);
            } else {
                *cache_guard = None;
            }
            // If lock fails, continue without caching (non-critical)
        }

        Ok(NerEvaluationReceipt {
            metrics,
            configured_labels: (is_zero_shot || use_runtime_schema).then_some(mapped_labels),
            label_policy: NerLabelPolicyReport {
                primary_policy:
                    "strict span-and-type micro score over all emitted entities; no label filtering"
                        .to_string(),
                dataset_label_space: dataset_label_space.into_iter().collect(),
                operational_gold_outside_dataset_labels: gold_outside_dataset_labels,
                operational_predictions_outside_dataset_labels: predictions_outside_dataset_labels,
                dataset_label_closed_diagnostic: ClosedLabelDiagnostic {
                    strict_precision: closed_summary.strict_precision,
                    strict_recall: closed_summary.strict_recall,
                    strict_f1: closed_summary.strict_f1,
                    gold_entities_scored: closed_gold_count,
                    predicted_entities_scored: closed_prediction_count,
                },
            },
            construction_receipt: zero_shot_construction_receipt,
            scheduling,
        })
    }

    /// Map dataset entity type labels to model-compatible labels.
    ///
    /// Handles common label variations (e.g., "PER" → "person", "PERSON" → "person").
    /// Also handles domain-specific mappings (e.g., MIT Movie "Actor" → "person").
    /// Also limits labels for backends with restrictions (e.g., NuNER only supports 3 labels).
    /// Public for testing purposes.
    pub fn map_dataset_labels_to_model(dataset_labels: &[&str], backend_name: &str) -> Vec<String> {
        let backend_lower = backend_name.to_lowercase();

        if uses_runtime_ner_schema(&backend_lower) {
            return dataset_labels
                .iter()
                .map(|label| label.to_string())
                .collect();
        }

        // NuNER has a limitation - it fails with GatherElements errors when using more than
        // its default 3 labels. Always use the exact default labels in the exact order.
        // The order matters because the model internally maps label index to entity type.
        if backend_lower == "nuner" {
            // Must match NuNER::from_pretrained default_labels exactly: person, organization, location
            return vec![
                "person".to_string(),
                "organization".to_string(),
                "location".to_string(),
            ];
        }

        dataset_labels
            .iter()
            .map(|label| {
                // Normalize label to lowercase for matching
                let normalized = label.to_lowercase();
                match normalized.as_str() {
                    // Person variations
                    "per" | "person" => "person".to_string(),
                    // Organization variations
                    "org" | "organization" | "organisation" | "corporation" | "company" => {
                        "organization".to_string()
                    }
                    // Location variations (including WNUT geo-loc)
                    "loc" | "location" | "place" | "gpe" | "geo-loc" => "location".to_string(),
                    // Other common types
                    "misc" | "miscellaneous" | "other" => "misc".to_string(),
                    "date" => "date".to_string(),
                    "time" => "time".to_string(),
                    "money" | "currency" => "money".to_string(),
                    "percent" | "percentage" => "percent".to_string(),
                    "product" | "prod" => "product".to_string(),
                    "event" => "event".to_string(),
                    "facility" | "fac" => "facility".to_string(),
                    "work_of_art" | "workofart" => "work_of_art".to_string(),
                    "law" => "law".to_string(),
                    "language" => "language".to_string(),
                    "norp" => "norp".to_string(),
                    // Domain-specific mappings (MIT Movie, MIT Restaurant, etc.)
                    "actor" | "character" | "director" | "producer" | "writer" | "cast" => {
                        "person".to_string()
                    }
                    "restaurant_name" | "restaurant" | "cuisine" | "dish" | "food" => {
                        "organization".to_string()
                    }
                    "disease" | "disorder" | "syndrome" => "disease".to_string(),
                    "chemical" | "drug" | "medication" | "compound" => "chemical".to_string(),
                    // For zero-shot backends, preserve original labels (they can handle any type)
                    _ if matches!(
                        backend_lower.as_str(),
                        "gliner_onnx"
                            | "gliner_candle"
                            | "gliner_multitask"
                            | "gliner2_fastino"
                            | "gliner25"
                            | "gliner_poly"
                            | "universal_ner"
                    ) =>
                    {
                        label.to_lowercase()
                    }
                    // For other backends, try to map or use original
                    _ => label.to_lowercase(),
                }
            })
            .collect()
    }

    #[cfg(feature = "onnx-local")]
    fn gliner_onnx_construction_receipt(
        model: &anno::backends::gliner_onnx::GLiNEROnnx,
    ) -> BackendConstructionReceipt {
        let paths = model.artifact_paths();
        let mut files = vec![
            ("graph".to_string(), paths.graph.clone()),
            ("tokenizer".to_string(), paths.tokenizer.clone()),
        ];
        for (role, path) in [
            ("config", paths.config.as_ref()),
            ("label_encoder", paths.label_encoder.as_ref()),
            ("label_tokenizer", paths.label_tokenizer.as_ref()),
        ] {
            if let Some(path) = path {
                files.push((role.to_string(), path.clone()));
            }
        }
        BackendConstructionReceipt {
            model_artifacts: Some(artifact_receipt_from_paths(
                "gliner_onnx",
                model.model_name(),
                None,
                files,
            )),
        }
    }

    #[cfg(feature = "gliner2-fastino")]
    fn fastino_construction_receipt(
        model: &anno::backends::gliner2_fastino::GLiNER2Fastino,
    ) -> BackendConstructionReceipt {
        let paths = model.artifact_paths();
        let mut files = vec![("tokenizer".to_string(), paths.tokenizer)];
        if let Some(config) = paths.config {
            files.push(("config".to_string(), config));
        }
        files.extend(paths.graphs);
        BackendConstructionReceipt {
            model_artifacts: Some(artifact_receipt_from_paths(
                "gliner2_fastino",
                model.model_id(),
                model.model_revision(),
                files,
            )),
        }
    }

    #[cfg(feature = "eval-parallel")]
    fn cached_backend_construction_receipt(backend: &CachedBackend) -> BackendConstructionReceipt {
        match backend {
            #[cfg(feature = "onnx-local")]
            CachedBackend::GLiNEROnnx(model) => Self::gliner_onnx_construction_receipt(model),
            #[cfg(feature = "gliner2-fastino")]
            CachedBackend::GLiNER2Fastino(model) => Self::fastino_construction_receipt(model),
            #[cfg(feature = "gliner2-fastino")]
            CachedBackend::GLiNER25(model) => super::backend_factory::gliner25_receipt(model),
            _ => BackendConstructionReceipt::default(),
        }
    }

    /// Create a zero-shot backend instance for the sequential evaluator.
    ///
    /// This avoids recreating the model for every sentence, which causes ONNX errors.
    #[cfg(not(feature = "eval-parallel"))]
    fn create_zero_shot_backend_any(backend_name: &str) -> Result<CachedBackendAny> {
        Self::create_zero_shot_backend_impl(backend_name)
    }

    /// Create a zero-shot backend instance (returns enum for type safety).
    ///
    /// This avoids recreating the model for every sentence, which causes ONNX errors.
    #[cfg(feature = "eval-parallel")]
    fn create_zero_shot_backend(backend_name: &str) -> Result<CachedBackend> {
        match backend_name.to_lowercase().as_str() {
            #[cfg(feature = "onnx-local")]
            "nuner" => {
                let nuner = BackendFactory::load_nuner()?;
                Ok(CachedBackend::NuNER(nuner))
            }
            #[cfg(not(feature = "onnx-local"))]
            "nuner" => Err(crate::Error::FeatureNotAvailable(
                "NuNER requires the 'onnx' feature".to_string(),
            )),
            #[cfg(feature = "onnx-local")]
            "gliner_onnx" | "gliner" => {
                use crate::DEFAULT_GLINER_MODEL;
                use anno::backends::gliner_onnx::GLiNEROnnx;
                let gliner = GLiNEROnnx::new(DEFAULT_GLINER_MODEL)?;
                Ok(CachedBackend::GLiNEROnnx(gliner))
            }
            #[cfg(not(feature = "onnx-local"))]
            "gliner_onnx" | "gliner" => Err(crate::Error::FeatureNotAvailable(
                "GLiNER requires the 'onnx' feature".to_string(),
            )),
            #[cfg(feature = "onnx-local")]
            "gliner_multitask" => {
                use crate::DEFAULT_GLINER_MULTITASK_MODEL;
                use anno::backends::gliner_multitask::GLiNERMultitaskOnnx;
                let gliner_multitask =
                    GLiNERMultitaskOnnx::from_pretrained(DEFAULT_GLINER_MULTITASK_MODEL)?;
                Ok(CachedBackend::GLiNERMultitaskOnnx(gliner_multitask))
            }
            #[cfg(not(feature = "onnx-local"))]
            "gliner_multitask" => Err(crate::Error::FeatureNotAvailable(
                "GLiNER multi-task requires the 'onnx' feature".to_string(),
            )),
            #[cfg(feature = "gliner2-fastino")]
            "gliner25" => Ok(CachedBackend::GLiNER25(
                anno::backends::gliner25::GLiNER25::from_env()?,
            )),
            #[cfg(feature = "gliner2-fastino")]
            "gliner2_fastino" => Ok(CachedBackend::GLiNER2Fastino(
                BackendFactory::load_gliner2_fastino()?,
            )),
            #[cfg(not(feature = "gliner2-fastino"))]
            "gliner2_fastino" => Err(crate::Error::FeatureNotAvailable(
                "GLiNER2 Fastino requires the 'gliner2-fastino' feature".to_string(),
            )),
            #[cfg(feature = "candle")]
            "gliner_candle" => {
                let gliner = BackendFactory::load_gliner_candle()?;
                Ok(CachedBackend::GLiNERCandle(gliner))
            }
            #[cfg(not(feature = "candle"))]
            "gliner_candle" => Err(crate::Error::FeatureNotAvailable(
                "GLiNER Candle requires the 'candle' feature".to_string(),
            )),
            #[cfg(feature = "onnx-local")]
            "gliner_poly" => {
                use anno::backends::gliner_poly::GLiNERPoly;
                use anno::DEFAULT_GLINER_POLY_MODEL;
                let gliner_poly = GLiNERPoly::new(DEFAULT_GLINER_POLY_MODEL)?;
                Ok(CachedBackend::GLiNERPoly(gliner_poly))
            }
            #[cfg(not(feature = "onnx-local"))]
            "gliner_poly" => Err(crate::Error::FeatureNotAvailable(
                "GLiNER Poly requires the 'onnx' feature".to_string(),
            )),
            "universal_ner" => {
                use anno::backends::universal_ner::UniversalNER;
                let universal_ner = UniversalNER::new()?;
                Ok(CachedBackend::UniversalNER(universal_ner))
            }
            _ => Err(crate::Error::InvalidInput(format!(
                "Unknown zero-shot backend: {}",
                backend_name
            ))),
        }
    }

    /// Internal implementation that creates backend as Box<dyn Any> (for non-parallel path).
    #[cfg(not(feature = "eval-parallel"))]
    fn create_zero_shot_backend_impl(backend_name: &str) -> Result<CachedBackendAny> {
        match backend_name.to_lowercase().as_str() {
            "nuner" => {
                #[cfg(feature = "onnx-local")]
                {
                    let nuner = BackendFactory::load_nuner()?;
                    Ok(CachedBackendAny {
                        backend: Box::new(nuner),
                        construction_receipt: BackendConstructionReceipt::default(),
                    })
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "NuNER requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            "gliner_onnx" | "gliner" => {
                #[cfg(feature = "onnx-local")]
                {
                    use crate::DEFAULT_GLINER_MODEL;
                    use anno::backends::gliner_onnx::GLiNEROnnx;
                    let gliner = GLiNEROnnx::new(DEFAULT_GLINER_MODEL)?;
                    let construction_receipt = Self::gliner_onnx_construction_receipt(&gliner);
                    Ok(CachedBackendAny {
                        backend: Box::new(gliner),
                        construction_receipt,
                    })
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            "gliner_multitask" => {
                #[cfg(feature = "onnx-local")]
                {
                    use crate::DEFAULT_GLINER_MULTITASK_MODEL;
                    use anno::backends::gliner_multitask::GLiNERMultitaskOnnx;
                    let gliner_multitask =
                        GLiNERMultitaskOnnx::from_pretrained(DEFAULT_GLINER_MULTITASK_MODEL)?;
                    Ok(CachedBackendAny {
                        backend: Box::new(gliner_multitask),
                        construction_receipt: BackendConstructionReceipt::default(),
                    })
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER multi-task requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            #[cfg(feature = "gliner2-fastino")]
            "gliner25" => {
                let model = anno::backends::gliner25::GLiNER25::from_env()?;
                let construction_receipt = super::backend_factory::gliner25_receipt(&model);
                Ok(CachedBackendAny {
                    backend: Box::new(model),
                    construction_receipt,
                })
            }
            "gliner2_fastino" => {
                #[cfg(feature = "gliner2-fastino")]
                {
                    let fastino = BackendFactory::load_gliner2_fastino()?;
                    let construction_receipt = Self::fastino_construction_receipt(&fastino);
                    Ok(CachedBackendAny {
                        backend: Box::new(fastino),
                        construction_receipt,
                    })
                }
                #[cfg(not(feature = "gliner2-fastino"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER2 Fastino requires the 'gliner2-fastino' feature".to_string(),
                    ))
                }
            }
            "gliner_candle" => {
                #[cfg(feature = "candle")]
                {
                    let gliner = BackendFactory::load_gliner_candle()?;
                    Ok(CachedBackendAny {
                        backend: Box::new(gliner),
                        construction_receipt: BackendConstructionReceipt::default(),
                    })
                }
                #[cfg(not(feature = "candle"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER Candle requires the 'candle' feature".to_string(),
                    ))
                }
            }
            "gliner_poly" => {
                #[cfg(feature = "onnx-local")]
                {
                    use anno::backends::gliner_poly::GLiNERPoly;
                    use anno::DEFAULT_GLINER_POLY_MODEL;
                    let gliner_poly = GLiNERPoly::new(DEFAULT_GLINER_POLY_MODEL)?;
                    Ok(CachedBackendAny {
                        backend: Box::new(gliner_poly),
                        construction_receipt: BackendConstructionReceipt::default(),
                    })
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER Poly requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            "universal_ner" => {
                use anno::backends::universal_ner::UniversalNER;
                let universal_ner = UniversalNER::new()?;
                Ok(CachedBackendAny {
                    backend: Box::new(universal_ner),
                    construction_receipt: BackendConstructionReceipt::default(),
                })
            }
            _ => Err(crate::Error::InvalidInput(format!(
                "Unknown zero-shot backend: {}",
                backend_name
            ))),
        }
    }

    /// Extract entities using cached zero-shot backend instance.
    #[allow(unused_variables)] // False positives - variables are used in feature-gated code
    #[cfg(feature = "eval-parallel")]
    fn extract_with_cached_backend(
        cached: &CachedBackend,
        text: &str,
        labels: &[String],
    ) -> Result<Vec<Entity>> {
        // Convert labels to &str slice
        let label_strs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();

        match cached {
            #[cfg(feature = "onnx-local")]
            CachedBackend::NuNER(nuner) => nuner.extract(text, &label_strs, 0.5),
            #[cfg(feature = "onnx-local")]
            CachedBackend::GLiNEROnnx(gliner) => {
                let result = gliner.extract(text, &label_strs, 0.5);
                if std::env::var("ANNO_DEBUG_EXTRACT").is_ok() {
                    eprintln!(
                        "DEBUG gliner result: {:?}",
                        result.as_ref().map(|v| v.len())
                    );
                }
                result
            }
            #[cfg(feature = "onnx-local")]
            CachedBackend::GLiNERMultitaskOnnx(gliner_multitask) => {
                use anno::backends::gliner_multitask::TaskSchema;
                let schema = TaskSchema::new().with_entities(&label_strs);
                let result = gliner_multitask.extract(text, &schema)?;
                Ok(result.entities)
            }
            #[cfg(feature = "gliner2-fastino")]
            CachedBackend::GLiNER25(model) => model.extract_with_types(text, &label_strs, 0.5),
            #[cfg(feature = "gliner2-fastino")]
            CachedBackend::GLiNER2Fastino(gliner) => {
                gliner.extract_with_types(text, &label_strs, 0.5)
            }
            #[cfg(feature = "candle")]
            CachedBackend::GLiNERCandle(gliner) => gliner.extract(text, &label_strs, 0.5),
            #[cfg(feature = "onnx-local")]
            CachedBackend::GLiNERPoly(gliner_poly) => {
                gliner_poly.extract_with_types(text, &label_strs, 0.5)
            }
            CachedBackend::UniversalNER(universal_ner) => {
                universal_ner.extract_with_types(text, &label_strs, 0.5)
            }
        }
    }

    /// Extract entities using cached zero-shot backend instance (Box<dyn Any> version for non-parallel path).
    #[allow(unused_variables)] // False positives - variables are used in feature-gated code
    #[cfg(not(feature = "eval-parallel"))]
    fn extract_with_cached_backend_any(
        backend_name: &str,
        cached: &dyn std::any::Any,
        text: &str,
        labels: &[String],
    ) -> Result<Vec<Entity>> {
        // Convert labels to &str slice
        let label_strs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();

        match backend_name.to_lowercase().as_str() {
            "nuner" => {
                #[cfg(feature = "onnx-local")]
                {
                    if let Some(nuner) = cached.downcast_ref::<anno::backends::nuner::NuNER>() {
                        let result = nuner.extract(text, &label_strs, 0.5);
                        if std::env::var("ANNO_DEBUG_NUNER").is_ok() {
                            eprintln!(
                                "DEBUG nuner: text={:?} labels={:?} result={:?}",
                                text.chars().take(30).collect::<String>(),
                                label_strs,
                                result.as_ref().map(|v| v.len())
                            );
                        }
                        result
                    } else {
                        Err(crate::Error::InvalidInput(
                            "Failed to downcast cached NuNER backend".to_string(),
                        ))
                    }
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "NuNER requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            "gliner_onnx" | "gliner" => {
                #[cfg(feature = "onnx-local")]
                {
                    if let Some(gliner) =
                        cached.downcast_ref::<anno::backends::gliner_onnx::GLiNEROnnx>()
                    {
                        gliner.extract(text, &label_strs, 0.5)
                    } else {
                        Err(crate::Error::InvalidInput(
                            "Failed to downcast cached GLiNER backend".to_string(),
                        ))
                    }
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            "gliner_multitask" => {
                #[cfg(feature = "onnx-local")]
                {
                    use anno::backends::gliner_multitask::TaskSchema;
                    if let Some(gliner_multitask) =
                        cached
                            .downcast_ref::<anno::backends::gliner_multitask::GLiNERMultitaskOnnx>()
                    {
                        let schema = TaskSchema::new().with_entities(&label_strs);
                        let result = gliner_multitask.extract(text, &schema);
                        if std::env::var("ANNO_DEBUG_GLINER_MULTITASK").is_ok() {
                            eprintln!(
                                "DEBUG gliner_multitask: text={:?} labels={:?} result={:?}",
                                &text[..text.len().min(50)],
                                label_strs,
                                result.as_ref().map(|r| r.entities.len())
                            );
                        }
                        Ok(result?.entities)
                    } else {
                        if std::env::var("ANNO_DEBUG_GLINER_MULTITASK").is_ok() {
                            eprintln!("DEBUG gliner_multitask: downcast FAILED");
                        }
                        Err(crate::Error::InvalidInput(
                            "Failed to downcast cached GLiNER multi-task backend".to_string(),
                        ))
                    }
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER multi-task requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            #[cfg(feature = "gliner2-fastino")]
            "gliner25" => cached
                .downcast_ref::<anno::backends::gliner25::GLiNER25>()
                .ok_or_else(|| {
                    crate::Error::InvalidInput("expected cached GLiNER2.5 backend".into())
                })?
                .extract_with_types(text, &label_strs, 0.5),
            "gliner2_fastino" => {
                #[cfg(feature = "gliner2-fastino")]
                {
                    if let Some(gliner) =
                        cached.downcast_ref::<anno::backends::gliner2_fastino::GLiNER2Fastino>()
                    {
                        gliner.extract_with_types(text, &label_strs, 0.5)
                    } else {
                        Err(crate::Error::InvalidInput(
                            "Failed to downcast cached GLiNER2 Fastino backend".to_string(),
                        ))
                    }
                }
                #[cfg(not(feature = "gliner2-fastino"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER2 Fastino requires the 'gliner2-fastino' feature".to_string(),
                    ))
                }
            }
            "gliner_candle" => {
                #[cfg(feature = "candle")]
                {
                    if let Some(gliner) =
                        cached.downcast_ref::<anno::backends::gliner_candle::GLiNERCandle>()
                    {
                        gliner.extract(text, &label_strs, 0.5)
                    } else {
                        Err(crate::Error::InvalidInput(
                            "Failed to downcast cached GLiNER Candle backend".to_string(),
                        ))
                    }
                }
                #[cfg(not(feature = "candle"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER Candle requires the 'candle' feature".to_string(),
                    ))
                }
            }
            "gliner_poly" => {
                #[cfg(feature = "onnx-local")]
                {
                    if let Some(gliner_poly) =
                        cached.downcast_ref::<anno::backends::gliner_poly::GLiNERPoly>()
                    {
                        gliner_poly.extract_with_types(text, &label_strs, 0.5)
                    } else {
                        Err(crate::Error::InvalidInput(
                            "Failed to downcast cached GLiNER Poly backend".to_string(),
                        ))
                    }
                }
                #[cfg(not(feature = "onnx-local"))]
                {
                    Err(crate::Error::FeatureNotAvailable(
                        "GLiNER Poly requires the 'onnx' feature".to_string(),
                    ))
                }
            }
            "universal_ner" => {
                if let Some(universal_ner) =
                    cached.downcast_ref::<anno::backends::universal_ner::UniversalNER>()
                {
                    universal_ner.extract_with_types(text, &label_strs, 0.5)
                } else {
                    Err(crate::Error::InvalidInput(
                        "Failed to downcast cached UniversalNER backend".to_string(),
                    ))
                }
            }
            _ => Err(crate::Error::InvalidInput(format!(
                "Unknown zero-shot backend: {}",
                backend_name
            ))),
        }
    }

    /// Evaluate coreference task.
    ///
    /// For `IntraDocCoref` and `AbstractAnaphora`, runs per-document coreference.
    fn evaluate_coref_task(
        &self,
        task: Task,
        backend_name: &str,
        dataset_data: &LoadedDataset,
        config: &TaskEvalConfig,
    ) -> Result<HashMap<String, f64>> {
        use crate::eval::backend_factory::create_coref_resolver;
        use crate::eval::coref::entities_to_chains;
        use crate::eval::coref_metrics::{BlancCounts, CorefEvaluation, WindowFragmentationStats};

        debug_assert!(matches!(task, Task::IntraDocCoref | Task::AbstractAnaphora));

        // Try to load coreference documents if dataset supports it
        let gold_docs = if dataset_data.id.is_coreference() {
            match self.loader.load_coref(dataset_data.id) {
                Ok(docs) => {
                    if docs.is_empty() {
                        // A cached-only run must not refresh an empty cache entry.
                        if config.require_cached {
                            return Err(crate::Error::InvalidInput(format!(
                                "Coreference dataset {:?} has no documents in the local cache; cached-only evaluation forbids downloading",
                                dataset_data.id
                            )));
                        }
                        // If load_coref returns empty, try downloading first.
                        #[cfg(feature = "eval")]
                        {
                            if let Err(e) = self.loader.load_or_download_coref(dataset_data.id) {
                                return Err(crate::Error::InvalidInput(format!(
                                    "Failed to load coreference dataset {:?}: {}",
                                    dataset_data.id, e
                                )));
                            }
                            // Retry after download
                            self.loader.load_coref(dataset_data.id)?
                        }
                        #[cfg(not(feature = "eval"))]
                        {
                            return Err(crate::Error::InvalidInput(format!(
                                "Coreference dataset {:?} not cached. Enable eval feature to auto-download.",
                                dataset_data.id
                            )));
                        }
                    } else {
                        docs
                    }
                }
                Err(e) => {
                    // A cached-only run must not refresh a missing or invalid cache entry.
                    if config.require_cached {
                        return Err(crate::Error::InvalidInput(format!(
                            "Coreference dataset {:?} is not usable from the local cache: {}; cached-only evaluation forbids downloading",
                            dataset_data.id, e
                        )));
                    }
                    // Try downloading if not cached.
                    #[cfg(feature = "eval")]
                    {
                        if let Err(dl_err) = self.loader.load_or_download_coref(dataset_data.id) {
                            return Err(crate::Error::InvalidInput(format!(
                                "Failed to load/download coreference dataset {:?}: {} (original: {})",
                                dataset_data.id, dl_err, e
                            )));
                        }
                        // Retry after download
                        self.loader.load_coref(dataset_data.id)?
                    }
                    #[cfg(not(feature = "eval"))]
                    {
                        return Err(crate::Error::InvalidInput(format!(
                            "Coreference dataset {:?} not cached: {}. Enable eval feature to auto-download.",
                            dataset_data.id, e
                        )));
                    }
                }
            }
        } else {
            // Not a coreference dataset - return error metrics
            let mut metrics = HashMap::new();
            metrics.insert(
                "num_sentences".to_string(),
                dataset_data.sentences.len() as f64,
            );
            metrics.insert("error".to_string(), 1.0);
            return Ok(metrics);
        };

        // IMPORTANT: `TaskEvalConfig.max_examples` is interpreted as *max documents* for
        // coreference datasets (not "sentences"). Without this, `benchmark --max-examples N`
        // still evaluates the full coref dataset, which can be extremely slow.
        let gold_docs = if let Some(max) = config.max_examples.filter(|m| *m > 0) {
            if max >= gold_docs.len() {
                gold_docs
            } else {
                let seed = config.seed.unwrap_or(42);
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};

                let mut indices: Vec<(usize, u64)> = (0..gold_docs.len())
                    .map(|i| {
                        let mut hasher = DefaultHasher::new();
                        seed.hash(&mut hasher);
                        i.hash(&mut hasher);
                        (i, hasher.finish())
                    })
                    .collect();
                indices.sort_by_key(|(_, hash)| *hash);

                let selected: std::collections::HashSet<usize> =
                    indices.into_iter().take(max).map(|(i, _)| i).collect();

                gold_docs
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, doc)| selected.contains(&i).then_some(doc))
                    .collect()
            }
        } else {
            gold_docs
        };

        // A raw-text backend detects its own mentions. A supplied entity resolver
        // takes precedence even when its reporting name is a neural backend alias.
        enum Resolver {
            Text(Box<dyn anno::CorefBackend>),
            Entities(std::sync::Arc<dyn crate::eval::coref_resolver::CoreferenceResolver>),
        }
        let name = canonical_task_backend_name(task, backend_name);
        let supplement_pronouns =
            config.coref_predicted_mentions == CorefPredictedMentions::NerWithEnglishPronouns;
        if supplement_pronouns && config.coref_use_gold_mentions {
            return Err(crate::Error::InvalidInput("English pronoun proposals require predicted mentions; gold mentions were also requested".into()));
        }
        let resolver = if let Some(custom) = &config.custom_coref_resolver {
            Resolver::Entities(custom.clone())
        } else if matches!(name, "fcoref" | "maverick") {
            if supplement_pronouns {
                return Err(crate::Error::FeatureNotAvailable(format!("{name} detects mentions from raw text in this evaluation and cannot accept English pronoun proposals")));
            }
            if config.coref_use_gold_mentions && name == "fcoref" {
                return Err(crate::Error::FeatureNotAvailable(
                    "FCoref detects mentions from raw text and cannot evaluate gold mentions"
                        .into(),
                ));
            }
            Resolver::Text(crate::eval::backend_factory::create_coref_backend(
                backend_name,
            )?)
        } else {
            Resolver::Entities(std::sync::Arc::from(create_coref_resolver(backend_name)?))
        };

        let mut all_predicted_chains = Vec::new();
        let mut blanc = BlancCounts::default();
        let mut all_gold_chains = Vec::new();

        // Long-document stitching diagnostics (CorefInst-style window fragmentation).
        // We use a fixed default windowing scheme matching other long-doc configs in this repo.
        let frag_window_size: usize = 4000;
        let frag_window_overlap: usize = 256;
        let mut frag_multiwindow_gold_chains: usize = 0;
        let mut frag_fragmented_gold_chains: usize = 0;
        let mut frag_boundary_checks: usize = 0;
        let mut frag_boundary_splits: usize = 0;
        let mut frag_missing_mentions_in_multiwindow_chains: usize = 0;

        // IMPORTANT: Coref metrics in `coref_metrics.rs` key mentions only by (start,end).
        // If we concatenate multiple documents without offsetting spans, identical spans across docs
        // collide and corrupt metrics. We avoid this by assigning a monotonically increasing
        // character base offset per document.
        let mut cumulative_char_base: usize = 0;

        use super::coref::offset_chains;

        for doc in &gold_docs {
            let doc_base = cumulative_char_base;
            let doc_char_len = doc.text.chars().count();
            cumulative_char_base =
                cumulative_char_base.saturating_add(doc_char_len.saturating_add(1));

            // Collect gold chains from the document
            all_gold_chains.extend(offset_chains(doc.chains.clone(), doc_base));

            let mut input_spans = None;
            let mut resolve_entities =
                |resolver: &dyn crate::eval::coref_resolver::CoreferenceResolver,
                 entities: &[crate::Entity]| {
                    input_spans = Some(entities.iter().map(|e| (e.start(), e.end())).collect());
                    entities_to_chains(&resolver.resolve(entities))
                };
            let predicted_chains = match &resolver {
                Resolver::Text(backend) => {
                    use crate::eval::coref::{CorefChain, Mention};
                    let prediction = if config.coref_use_gold_mentions {
                        let mut spans: Vec<_> = doc
                            .chains
                            .iter()
                            .flat_map(|chain| &chain.mentions)
                            .filter(|m| {
                                m.start < m.end && m.mention_type != Some(anno::MentionType::Zero)
                            })
                            .map(|m| (m.start, m.end))
                            .collect();
                        spans.sort_unstable();
                        spans.dedup();
                        input_spans = Some(spans.iter().copied().collect());
                        backend.resolve_mentions(&doc.text, &spans)
                    } else {
                        backend.resolve(&doc.text)
                    };
                    let clusters = prediction.map_err(|e| {
                        crate::Error::Inference(format!(
                            "Coreference backend '{backend_name}' inference failed for document {:?}: {e}",
                            doc.doc_id
                        ))
                    })?;
                    clusters
                        .into_iter()
                        .map(|cluster| CorefChain {
                            mentions: cluster
                                .spans
                                .iter()
                                .zip(&cluster.mentions)
                                .map(|(&(start, end), text)| Mention::new(text, start, end))
                                .collect(),
                            cluster_id: Some(anno::CanonicalId::new(cluster.id as u64)),
                            entity_type: None,
                        })
                        .collect()
                }
                Resolver::Entities(resolver) if config.coref_use_gold_mentions => {
                    // Gold-mention mode: evaluate clustering only.
                    //
                    // We deliberately exclude zero-length mentions (CorefUD empty nodes) from the
                    // resolver input because most resolvers operate on overt spans.
                    let mut gold_entities: Vec<crate::Entity> = Vec::new();
                    for chain in &doc.chains {
                        for m in &chain.mentions {
                            let is_zero =
                                m.mention_type == Some(anno::MentionType::Zero) || m.start == m.end;
                            if is_zero {
                                continue;
                            }
                            let et = m
                                .entity_type
                                .as_deref()
                                .map(|t| {
                                    // Best-effort mapping from CorefUD etype (person/place/organization/...)
                                    // to our coarse EntityType. Everything else becomes Other.
                                    let tl = t.to_lowercase();
                                    if tl.contains("person") {
                                        crate::EntityType::Person
                                    } else if tl.contains("place") || tl.contains("loc") {
                                        crate::EntityType::Location
                                    } else if tl.contains("org") {
                                        crate::EntityType::Organization
                                    } else {
                                        crate::EntityType::custom(t, crate::EntityCategory::Misc)
                                    }
                                })
                                .unwrap_or_else(|| {
                                    crate::EntityType::custom(
                                        "mention",
                                        crate::EntityCategory::Misc,
                                    )
                                });

                            gold_entities
                                .push(crate::Entity::new(&m.text, et, m.start, m.end, 1.0));
                        }
                    }

                    // Clusters may group distant mentions together. Expose only document
                    // order to a resolver that uses previous mentions as antecedents.
                    gold_entities.sort_by_key(|entity| (entity.start(), entity.end()));
                    resolve_entities(resolver.as_ref(), &gold_entities)
                }
                Resolver::Entities(resolver) => {
                    // End-to-end mode: extract mentions via NER backend, then cluster.
                    // Use a NER backend to extract entities first (heuristic or stacked as default)
                    let ner_backend_name = match name {
                        "coref_resolver" | "mention_ranking" | "box" | "fcoref" | "maverick" => {
                            "stacked"
                        }
                        // If the user passed an actual NER backend name, allow it.
                        _ => backend_name,
                    };
                    let ner_backend = BackendFactory::create(ner_backend_name)?;

                    let mut entities = ner_backend.extract_entities(&doc.text, None).map_err(|e| {
                        crate::Error::Inference(format!(
                            "NER backend '{ner_backend_name}' inference failed for coreference document {:?}: {e}",
                            doc.doc_id
                        ))
                    })?;
                    if supplement_pronouns {
                        anno::backends::coref::mention_ranking::MentionRankingCoref::new()
                            .supplement_with_pronouns(&doc.text, &mut entities)?;
                    }
                    resolve_entities(resolver.as_ref(), &entities)
                }
            };

            if let Some(fs) = WindowFragmentationStats::compute(
                &predicted_chains,
                &doc.chains,
                frag_window_size,
                frag_window_overlap,
            ) {
                frag_multiwindow_gold_chains += fs.multiwindow_gold_chains;
                frag_fragmented_gold_chains += fs.fragmented_gold_chains;
                frag_boundary_checks += fs.boundary_checks;
                frag_boundary_splits += fs.boundary_splits;
                frag_missing_mentions_in_multiwindow_chains +=
                    fs.missing_mentions_in_multiwindow_chains;
            }

            blanc.add_document_with_inputs(&predicted_chains, &doc.chains, input_spans.as_ref());
            all_predicted_chains.extend(offset_chains(predicted_chains, doc_base));
        }

        // Compute coreference metrics
        let eval = CorefEvaluation::compute_with_blanc_counts(
            &all_predicted_chains,
            &all_gold_chains,
            &blanc,
        );

        let mut metrics = HashMap::new();
        metrics.insert("num_docs".to_string(), gold_docs.len() as f64);
        let links = blanc.coreferent_links();
        metrics.insert("matched_coref_links".into(), links.matched as f64);
        metrics.insert("predicted_coref_links".into(), links.predicted as f64);
        metrics.insert("gold_coref_links".into(), links.gold as f64);
        if let Some(inputs) = blanc.resolver_inputs() {
            metrics.insert("input_mentions".into(), inputs.proposed_mentions as f64);
            metrics.insert(
                "matched_input_mentions".into(),
                inputs.matched_mentions as f64,
            );
            metrics.insert("gold_mentions".into(), inputs.gold_mentions as f64);
            metrics.insert(
                "reachable_gold_links".into(),
                inputs.reachable_gold_links as f64,
            );
        }
        metrics.insert("muc_precision".to_string(), eval.muc.precision);
        metrics.insert("muc_recall".to_string(), eval.muc.recall);
        metrics.insert("muc_f1".to_string(), eval.muc.f1);
        metrics.insert("b3_precision".to_string(), eval.b_cubed.precision);
        metrics.insert("b3_recall".to_string(), eval.b_cubed.recall);
        metrics.insert("b3_f1".to_string(), eval.b_cubed.f1);
        metrics.insert("ceaf_e_precision".to_string(), eval.ceaf_e.precision);
        metrics.insert("ceaf_e_recall".to_string(), eval.ceaf_e.recall);
        metrics.insert("ceaf_e_f1".to_string(), eval.ceaf_e.f1);
        metrics.insert("ceaf_m_precision".to_string(), eval.ceaf_m.precision);
        metrics.insert("ceaf_m_recall".to_string(), eval.ceaf_m.recall);
        metrics.insert("ceaf_m_f1".to_string(), eval.ceaf_m.f1);

        // Add chain-length stratification metrics
        if let Some(ref chain_stats) = eval.chain_stats {
            metrics.insert(
                "chain_long_count".to_string(),
                chain_stats.long_chain_count as f64,
            );
            metrics.insert(
                "chain_short_count".to_string(),
                chain_stats.short_chain_count as f64,
            );
            metrics.insert(
                "chain_singleton_count".to_string(),
                chain_stats.singleton_count as f64,
            );
            metrics.insert("chain_long_f1".to_string(), chain_stats.long_chain_f1);
            metrics.insert("chain_short_f1".to_string(), chain_stats.short_chain_f1);
            metrics.insert("chain_singleton_f1".to_string(), chain_stats.singleton_f1);
        }
        metrics.insert("lea_precision".to_string(), eval.lea.precision);
        metrics.insert("lea_recall".to_string(), eval.lea.recall);
        metrics.insert("lea_f1".to_string(), eval.lea.f1);
        metrics.insert("blanc_precision".to_string(), eval.blanc.precision);
        metrics.insert("blanc_recall".to_string(), eval.blanc.recall);
        metrics.insert("blanc_f1".to_string(), eval.blanc.f1);
        metrics.insert("conll_f1".to_string(), eval.conll_f1);

        if let Some(z) = eval.zero_anaphor {
            metrics.insert("zero_precision".to_string(), z.precision);
            metrics.insert("zero_recall".to_string(), z.recall);
            metrics.insert("zero_f1".to_string(), z.f1);
            metrics.insert("zero_tp".to_string(), z.tp as f64);
            metrics.insert("zero_wl".to_string(), z.wl as f64);
            metrics.insert("zero_fp".to_string(), z.fp as f64);
            metrics.insert("zero_fn".to_string(), z.fn_ as f64);
            metrics.insert("zero_gold_anaphors".to_string(), z.gold_anaphors as f64);
            metrics.insert("zero_pred_anaphors".to_string(), z.pred_anaphors as f64);
        }

        if frag_multiwindow_gold_chains > 0 {
            metrics.insert(
                "window_multiwindow_gold_chains".to_string(),
                frag_multiwindow_gold_chains as f64,
            );
            metrics.insert(
                "window_fragmented_gold_chains".to_string(),
                frag_fragmented_gold_chains as f64,
            );
            metrics.insert(
                "window_fragmentation_rate".to_string(),
                frag_fragmented_gold_chains as f64 / frag_multiwindow_gold_chains as f64,
            );
            metrics.insert(
                "window_boundary_checks".to_string(),
                frag_boundary_checks as f64,
            );
            metrics.insert(
                "window_boundary_splits".to_string(),
                frag_boundary_splits as f64,
            );
            if frag_boundary_checks > 0 {
                metrics.insert(
                    "window_boundary_split_rate".to_string(),
                    frag_boundary_splits as f64 / frag_boundary_checks as f64,
                );
            }
            metrics.insert(
                "window_missing_mentions_in_multiwindow_chains".to_string(),
                frag_missing_mentions_in_multiwindow_chains as f64,
            );
            metrics.insert("window_size".to_string(), frag_window_size as f64);
            metrics.insert("window_overlap".to_string(), frag_window_overlap as f64);
        }
        metrics.insert("num_documents".to_string(), gold_docs.len() as f64);
        metrics.insert("num_gold_chains".to_string(), all_gold_chains.len() as f64);
        metrics.insert(
            "num_predicted_chains".to_string(),
            all_predicted_chains.len() as f64,
        );

        Ok(metrics)
    }

    /// Evaluate relation extraction task.
    fn evaluate_relation_task(
        &self,
        backend_name: &str,
        backend: &dyn Model,
        dataset_data: &LoadedDataset,
        config: &TaskEvalConfig,
    ) -> Result<RelationEvaluationReceipt> {
        use crate::eval::relation::{
            evaluate_relation_documents, RelationEvalConfig, RelationPrediction,
        };

        // Load gold relations from cache, with an opt-in download fallback.
        let relation_docs = match self.loader.load_relation(dataset_data.id) {
            Ok(docs) => docs,
            Err(e) => {
                if config.require_cached {
                    return Err(crate::Error::InvalidInput(format!(
                        "Relations for {:?} are not usable from the local cache: {}; cached-only evaluation forbids downloading",
                        dataset_data.id, e
                    )));
                }
                // If not cached, try downloading (if eval feature enabled).
                #[cfg(feature = "eval")]
                {
                    match self.loader.load_or_download_relation(dataset_data.id) {
                        Ok(docs) => docs,
                        Err(e) => {
                            return Err(crate::Error::InvalidInput(format!(
                                "Failed to load/download relations for {:?}: {e}",
                                dataset_data.id
                            )));
                        }
                    }
                }
                #[cfg(not(feature = "eval"))]
                {
                    return Err(crate::Error::InvalidInput(format!(
                        "Relations for {:?} are not cached and the 'eval' feature cannot download them",
                        dataset_data.id
                    )));
                }
            }
        };
        let relation_docs = Self::sample_documents(relation_docs, config);

        // Hash the ordered task inputs, including reference spans, so paired runs
        // can prove they scored identical samples even if the cache file changes.
        use sha2::{Digest, Sha256};
        let mut sample_hash = Sha256::new();
        for doc in &relation_docs {
            let row = serde_json::to_vec(&(&doc.text, &doc.relations))
                .map_err(|e| crate::Error::InvalidInput(e.to_string()))?;
            sample_hash.update(row);
            sample_hash.update(b"\n");
        }
        let prompt_policy = config
            .relation_prompt_policy(Task::RelationExtraction)
            .unwrap();
        let mut predictions_by_doc = vec![Vec::new(); relation_docs.len()];

        // Use the loaded artifact: relation support can depend on its exported heads.
        let relation_extractor = backend.as_relation_extractor();
        if config.relation_schema.is_some() && relation_extractor.is_none() {
            return Err(crate::Error::FeatureNotAvailable(format!(
                "backend {backend_name:?} cannot accept a fixed relation schema"
            )));
        }
        if matches!(backend_name, "gliner_relex" | "relex") && relation_extractor.is_none() {
            return Err(crate::Error::FeatureNotAvailable(
                "GLiNER-Relex relation evaluation needs a joint export with relation outputs"
                    .into(),
            ));
        }

        // Extract relations from each document
        let allow_oracle_entities = std::env::var("ANNO_RELATION_ORACLE_ENTITIES")
            .ok()
            .map(|v| {
                let v = v.trim().to_lowercase();
                v == "1" || v == "true" || v == "yes" || v == "y"
            })
            .unwrap_or(true);
        // TPLinker uses ONNX neural inference when the `onnx` feature is enabled,
        // with a heuristic fallback otherwise. For relation datasets like CrossREAI/CHisIEC
        // that provide gold entity spans/types, allow an optional “oracle entities” mode
        // so the eval is not dominated by mention detection mismatch.
        let tplinker_oracle_entities = std::env::var("ANNO_RELATION_TPLINKER_ORACLE_ENTITIES")
            .ok()
            .map(|v| {
                let v = v.trim().to_lowercase();
                v == "1" || v == "true" || v == "yes" || v == "y"
            })
            .unwrap_or(true);
        let mut gold_endpoints = vec![false; relation_docs.len()];
        let mut oracle_tplinker_docs_used: usize = 0;
        let mut producer_documents = std::collections::BTreeMap::new();

        for (doc_index, (doc, predicted)) in relation_docs
            .iter()
            .zip(&mut predictions_by_doc)
            .enumerate()
        {
            let text = &doc.text;

            if let Some(rel_extractor) = relation_extractor {
                let (entity_types, relation_types) = prompt_policy.labels(&doc.relations);

                // Use configurable threshold from TaskEvalConfig
                match rel_extractor.extract_with_relation_provenance(
                    text,
                    &entity_types,
                    &relation_types,
                    config.relation_threshold,
                ) {
                    Ok((extraction, producer)) => {
                        // TPLinker baseline: optionally use gold entity spans/types as the candidate
                        // entity set, then run our lightweight relation heuristics. This avoids the
                        // baseline being “always junk” due purely to entity boundary mismatch.
                        if matches!(backend_name, "tplinker" | "tplink")
                            && allow_oracle_entities
                            && tplinker_oracle_entities
                            && !doc.relations.is_empty()
                        {
                            use anno::backends::inference::{
                                extract_relation_triples_simple, RelationExtractionConfig,
                            };
                            use anno::{Confidence, Entity as PredEntity, EntityType};
                            use std::collections::BTreeMap;

                            // Dedup entities by (start,end,type,text) while preserving a stable order.
                            let mut by_key: BTreeMap<(usize, usize, String, String), PredEntity> =
                                BTreeMap::new();
                            for r in &doc.relations {
                                for (ty, span, txt) in [
                                    (&r.head_type, r.head_span, &r.head_text),
                                    (&r.tail_type, r.tail_span, &r.tail_text),
                                ] {
                                    let (start, end) = span;
                                    let text_fallback: String = if !txt.is_empty() {
                                        txt.clone()
                                    } else {
                                        text.chars()
                                            .skip(start)
                                            .take(end.saturating_sub(start))
                                            .collect()
                                    };
                                    let ent = PredEntity::new(
                                        text_fallback.clone(),
                                        EntityType::from_label(ty),
                                        start,
                                        end,
                                        1.0,
                                    );
                                    by_key
                                        .entry((start, end, ty.clone(), text_fallback))
                                        .or_insert(ent);
                                }
                            }
                            let oracle_entities: Vec<PredEntity> = by_key.into_values().collect();

                            let rel_strs: Vec<&str> = relation_types.iter().map(|s| &**s).collect();
                            let rel_cfg = RelationExtractionConfig {
                                threshold: Confidence::new(config.relation_threshold as f64),
                                max_span_distance: 120,
                                extract_triggers: false,
                            };
                            let triples = extract_relation_triples_simple(
                                &oracle_entities,
                                text,
                                &rel_strs,
                                &rel_cfg,
                            );
                            for t in &triples {
                                if let (Some(head), Some(tail)) = (
                                    oracle_entities.get(t.head_idx),
                                    oracle_entities.get(t.tail_idx),
                                ) {
                                    predicted.push(RelationPrediction {
                                        head_span: (head.start(), head.end()),
                                        head_type: head.entity_type.as_label().to_string(),
                                        tail_span: (tail.start(), tail.end()),
                                        tail_type: tail.entity_type.as_label().to_string(),
                                        relation_type: t.relation_type.clone(),
                                        confidence: t.confidence.value() as f32,
                                    });
                                }
                            }
                            *producer_documents
                                .entry("gold-endpoint-heuristic".to_owned())
                                .or_insert(0) += 1;
                            gold_endpoints[doc_index] = true;
                            oracle_tplinker_docs_used += 1;
                            continue;
                        }

                        // If the backend's NER produces no entities (common for cross-lingual
                        // datasets like CHisIEC when using an English GLiNER multi-task model), fall back to
                        // an “oracle entities” baseline: use the gold entity spans/types as the
                        // candidate entity set, then run our lightweight relation heuristics.
                        //
                        // This keeps the relation evaluation non-degenerate and makes the
                        // matrix/muxer signal usable, without pretending the NER step worked.
                        // Scope this fallback narrowly:
                        // - only for CHisIEC (cross-lingual classical Chinese)
                        // - only for GLiNER multi-task (English NER tends to produce zero entities there)
                        //
                        // This keeps the eval non-degenerate *without* collapsing backend
                        // differences for other arms (e.g. `tplinker`).
                        if dataset_data.id == DatasetId::CHisIEC
                            && backend_name.starts_with("gliner_multitask")
                            && allow_oracle_entities
                            && extraction.entities.is_empty()
                            && !doc.relations.is_empty()
                        {
                            use anno::backends::inference::{
                                extract_relation_triples_simple, RelationExtractionConfig,
                            };
                            use anno::{Confidence, Entity as PredEntity, EntityType};
                            use std::collections::BTreeMap;

                            // Dedup entities by (start,end,type,text) while preserving a stable order.
                            let mut by_key: BTreeMap<(usize, usize, String, String), PredEntity> =
                                BTreeMap::new();
                            for r in &doc.relations {
                                for (ty, span, txt) in [
                                    (&r.head_type, r.head_span, &r.head_text),
                                    (&r.tail_type, r.tail_span, &r.tail_text),
                                ] {
                                    let (start, end) = span;
                                    let text_fallback: String = if !txt.is_empty() {
                                        txt.clone()
                                    } else {
                                        text.chars()
                                            .skip(start)
                                            .take(end.saturating_sub(start))
                                            .collect()
                                    };
                                    let ent = PredEntity::new(
                                        text_fallback.clone(),
                                        EntityType::from_label(ty),
                                        start,
                                        end,
                                        1.0,
                                    );
                                    by_key
                                        .entry((start, end, ty.clone(), text_fallback))
                                        .or_insert(ent);
                                }
                            }
                            let oracle_entities: Vec<PredEntity> = by_key.into_values().collect();

                            let rel_strs: Vec<&str> = relation_types.iter().map(|s| &**s).collect();
                            let rel_cfg = RelationExtractionConfig {
                                threshold: Confidence::new(config.relation_threshold as f64),
                                max_span_distance: 120,
                                extract_triggers: false,
                            };
                            let triples = extract_relation_triples_simple(
                                &oracle_entities,
                                text,
                                &rel_strs,
                                &rel_cfg,
                            );
                            for t in &triples {
                                if let (Some(head), Some(tail)) = (
                                    oracle_entities.get(t.head_idx),
                                    oracle_entities.get(t.tail_idx),
                                ) {
                                    predicted.push(RelationPrediction {
                                        head_span: (head.start(), head.end()),
                                        head_type: head.entity_type.as_label().to_string(),
                                        tail_span: (tail.start(), tail.end()),
                                        tail_type: tail.entity_type.as_label().to_string(),
                                        relation_type: t.relation_type.clone(),
                                        confidence: t.confidence.value() as f32,
                                    });
                                }
                            }
                            *producer_documents
                                .entry("gold-endpoint-heuristic".to_owned())
                                .or_insert(0) += 1;
                            gold_endpoints[doc_index] = true;
                            continue;
                        }

                        let source = producer
                            .map(|p| p.source.into_owned())
                            .unwrap_or_else(|| "unreported".to_owned());
                        *producer_documents.entry(source).or_insert(0) += 1;
                        // Convert ExtractionWithRelations to RelationPrediction
                        for triple in &extraction.relations {
                            if let (Some(head), Some(tail)) = (
                                extraction.entities.get(triple.head_idx),
                                extraction.entities.get(triple.tail_idx),
                            ) {
                                predicted.push(RelationPrediction {
                                    head_span: (head.start(), head.end()),
                                    head_type: head.entity_type.as_label().to_string(),
                                    tail_span: (tail.start(), tail.end()),
                                    tail_type: tail.entity_type.as_label().to_string(),
                                    relation_type: triple.relation_type.clone(),
                                    confidence: triple.confidence.value() as f32,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        return Err(crate::Error::Inference(format!(
                            "Relation backend '{backend_name}' inference failed for document {}: {e}",
                            doc_index + 1
                        )));
                    }
                }
            } else {
                *producer_documents
                    .entry("proximity-heuristic".to_owned())
                    .or_insert(0) += 1;
                // Fallback: Extract entities and create proximity-based heuristic relations
                let entities = match backend.extract_entities(text, None) {
                    Ok(ents) => ents,
                    Err(e) => {
                        return Err(crate::Error::Inference(format!(
                            "Relation fallback backend '{backend_name}' entity inference failed for document {}: {e}",
                            doc_index + 1
                        )));
                    }
                };

                // Create proximity-based relations for nearby entity pairs
                if entities.len() >= 2 {
                    for i in 0..entities.len() {
                        for j in (i + 1)..entities.len().min(i + 3) {
                            let head = &entities[i];
                            let tail = &entities[j];

                            predicted.push(RelationPrediction {
                                head_span: (head.start(), head.end()),
                                head_type: head.entity_type.as_label().to_string(),
                                tail_span: (tail.start(), tail.end()),
                                tail_type: tail.entity_type.as_label().to_string(),
                                relation_type: "RELATED".to_string(), // Proximity heuristic
                                confidence: 0.5,
                            });
                        }
                    }
                }
            }
        }

        // Evaluate relations
        // Relation datasets in `anno` (e.g. CrossREAI/CHisIEC) commonly use a richer entity-type
        // schema than our `EntityType` enum. Require span + relation-type agreement, but do not
        // hard-require entity-type string equality by default.
        let scoring = RelationEvalConfig {
            require_entity_type_match: false,
            ..RelationEvalConfig::default()
        };
        let metrics_result = evaluate_relation_documents(
            relation_docs
                .iter()
                .zip(&predictions_by_doc)
                .map(|(doc, pred)| (doc.relations.as_slice(), pred.as_slice())),
            &scoring,
        );

        let mut metrics = HashMap::new();
        metrics.insert(
            "boundary_precision".to_string(),
            metrics_result.boundary_precision,
        );
        metrics.insert(
            "boundary_recall".to_string(),
            metrics_result.boundary_recall,
        );
        metrics.insert("boundary_f1".to_string(), metrics_result.boundary_f1);
        metrics.insert(
            "strict_precision".to_string(),
            metrics_result.strict_precision,
        );
        metrics.insert("strict_recall".to_string(), metrics_result.strict_recall);
        metrics.insert("strict_f1".to_string(), metrics_result.strict_f1);
        metrics.insert(
            "num_gold_relations".to_string(),
            metrics_result.num_gold as f64,
        );
        metrics.insert(
            "num_predicted_relations".to_string(),
            metrics_result.num_predicted as f64,
        );
        metrics.insert(
            "strict_relation_matches".into(),
            metrics_result.strict_matches as f64,
        );
        metrics.insert(
            "boundary_relation_matches".into(),
            metrics_result.boundary_matches as f64,
        );
        let prompt_docs = if relation_extractor.is_some() {
            relation_docs.len()
        } else {
            0
        };
        let fixed_prompt_docs = if config.relation_schema.is_some() {
            prompt_docs
        } else {
            0
        };
        metrics.insert(
            "gold_label_prompt_docs".into(),
            (prompt_docs - fixed_prompt_docs) as f64,
        );
        metrics.insert("fixed_label_prompt_docs".into(), fixed_prompt_docs as f64);
        metrics.insert(
            "unprompted_docs".into(),
            (relation_docs.len() - prompt_docs) as f64,
        );
        if let Some(schema) = &config.relation_schema {
            let outside_schema = relation_docs
                .iter()
                .flat_map(|doc| &doc.relations)
                .filter(|r| {
                    !schema.relation_types.contains(&r.relation_type)
                        || !schema.entity_types.contains(&r.head_type)
                        || !schema.entity_types.contains(&r.tail_type)
                })
                .count();
            metrics.insert(
                "gold_relations_outside_fixed_schema".into(),
                outside_schema as f64,
            );
        }
        let empty_docs = relation_docs
            .iter()
            .zip(&predictions_by_doc)
            .filter(|(doc, _)| doc.relations.is_empty());
        metrics.insert("gold_empty_docs".into(), empty_docs.clone().count() as f64);
        metrics.insert(
            "predictions_on_gold_empty_docs".into(),
            empty_docs
                .map(|(_, predictions)| predictions.len())
                .sum::<usize>() as f64,
        );
        let oracle_docs_used = gold_endpoints.iter().filter(|&&gold| gold).count();
        metrics.insert("oracle_docs_used".to_string(), oracle_docs_used as f64);
        for (prefix, supplied, doc_count) in [
            (
                "predicted_endpoint",
                false,
                relation_docs.len() - oracle_docs_used,
            ),
            ("gold_endpoint", true, oracle_docs_used),
        ] {
            metrics.insert(format!("{prefix}_docs"), doc_count as f64);
            if doc_count == 0 {
                continue;
            }
            // Preserve existing aggregate metrics, but avoid mixing two different
            // prediction tasks in the endpoint-specific results.
            let subset;
            let score = if doc_count == relation_docs.len() {
                &metrics_result
            } else {
                subset = evaluate_relation_documents(
                    relation_docs
                        .iter()
                        .zip(&predictions_by_doc)
                        .zip(&gold_endpoints)
                        .filter(|(_, used_gold)| **used_gold == supplied)
                        .map(|((doc, pred), _)| (doc.relations.as_slice(), pred.as_slice())),
                    &scoring,
                );
                &subset
            };
            if score.num_gold > 0 || score.num_predicted > 0 {
                metrics.insert(format!("{prefix}_strict_f1"), score.strict_f1);
                metrics.insert(format!("{prefix}_boundary_f1"), score.boundary_f1);
            }
            metrics.insert(format!("{prefix}_gold_relations"), score.num_gold as f64);
            metrics.insert(
                format!("{prefix}_predicted_relations"),
                score.num_predicted as f64,
            );
            metrics.insert(
                format!("{prefix}_strict_matches"),
                score.strict_matches as f64,
            );
            metrics.insert(
                format!("{prefix}_boundary_matches"),
                score.boundary_matches as f64,
            );
        }
        metrics.insert(
            "oracle_tplinker_docs_used".to_string(),
            oracle_tplinker_docs_used as f64,
        );
        metrics.insert("num_docs".to_string(), relation_docs.len() as f64);

        Ok(RelationEvaluationReceipt {
            metrics,
            document_count: relation_docs.len(),
            gold_relation_count: metrics_result.num_gold,
            producer_documents,
            sample_sha256: sample_hash
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
        })
    }

    /// Single-label prediction against the complete, independently declared corpus vocabulary.
    #[cfg(feature = "gliner2-fastino")]
    fn evaluate_text_classification_task(
        &self,
        backend_name: &str,
        dataset: DatasetId,
        data: &LoadedDataset,
    ) -> Result<BackendEvalOk> {
        use super::metrics::ClassificationMetrics;
        let labels = dataset.entity_types();
        if labels.is_empty() {
            return Err(crate::Error::FeatureNotAvailable(format!(
                "{dataset:?} needs a published classification label vocabulary"
            )));
        }
        let mut examples = Vec::with_capacity(data.sentences.len());
        for sentence in &data.sentences {
            let text = sentence.text();
            let Some(token) = sentence.tokens.first() else {
                continue;
            };
            let Some(gold) = token.ner_tag.strip_prefix("B-") else {
                return Err(crate::Error::InvalidInput(format!(
                    "{dataset:?} has an example without a gold class"
                )));
            };
            if text.trim().is_empty() || !labels.contains(&gold) {
                return Err(crate::Error::InvalidInput(format!(
                    "{dataset:?} needs nonempty text and a gold class from its declared vocabulary"
                )));
            }
            examples.push((text, gold));
        }
        if examples.is_empty() {
            return Err(crate::Error::InvalidInput(format!(
                "{dataset:?} has no labeled classification examples"
            )));
        }
        if backend_name != "gliner2_fastino" {
            return Err(crate::Error::FeatureNotAvailable(format!(
                "{backend_name} has no supported sequence classification graph"
            )));
        }
        let model = BackendFactory::load_gliner2_fastino()?;
        let mut scores = ClassificationMetrics::new();
        let mut abstained = 0;
        for (text, gold) in examples {
            let ranked = model.classify(&text, labels, 0.0)?;
            if ranked.len() != labels.len()
                || ranked.iter().any(|(_, p)| !p.is_finite() || *p < 0.0)
            {
                return Err(crate::Error::Inference(
                    "Classifier did not return a nonnegative finite score for each requested class"
                        .into(),
                ));
            }
            // A skipped Fastino classifier produces all zero probabilities. It has
            // not selected the first class (or the publisher's `other` class).
            match ranked.first() {
                Some((label, score)) if *score > 0.0 => scores.add(label, gold),
                _ => {
                    scores.abstain(gold);
                    abstained += 1;
                }
            }
        }
        let macro_f1 = scores.macro_f1();
        let mut metrics = HashMap::from([
            ("f1".into(), macro_f1),
            ("precision".into(), scores.macro_precision()),
            ("recall".into(), scores.macro_recall()),
            ("macro_f1".into(), macro_f1),
            ("accuracy".into(), scores.accuracy()),
            ("micro_f1".into(), scores.micro_f1()),
            ("weighted_f1".into(), scores.weighted_f1()),
            ("num_examples".into(), scores.total as f64),
            ("correct".into(), scores.correct as f64),
            ("abstained".into(), abstained as f64),
        ]);
        for &label in labels {
            let correct = scores.class_tp.get(label).copied().unwrap_or(0);
            let extra = scores.class_fp.get(label).copied().unwrap_or(0);
            metrics.insert(
                format!("class/{label}/gold"),
                scores.class_support.get(label).copied().unwrap_or(0) as f64,
            );
            metrics.insert(format!("class/{label}/correct"), correct as f64);
            metrics.insert(format!("class/{label}/predicted"), (correct + extra) as f64);
        }
        Ok(BackendEvalOk {
            metrics,
            actual_example_count: Some(scores.total),
            evaluated_sample: Some(EvaluatedSampleProvenance {
                schema_version: 1,
                unit: EvaluatedSampleUnit::Sentence,
                unit_count: scores.total,
                gold_item_count: scores.total,
                sample_sha256: None,
                relation_producer_documents: Default::default(),
            }),
            backend_display: Some(model.name().into()),
            configured_labels: Some(labels.iter().map(|s| s.to_string()).collect()),
            ner_label_policy: None,
            construction_receipt: Self::fastino_construction_receipt(&model),
            scheduling: EvaluationScheduling::Sequential,
        })
    }

    #[cfg(not(feature = "gliner2-fastino"))]
    fn evaluate_text_classification_task(
        &self,
        _: &str,
        _: DatasetId,
        _: &LoadedDataset,
    ) -> Result<BackendEvalOk> {
        Err(crate::Error::FeatureNotAvailable(
            "Single-label classification requires 'gliner2-fastino'".into(),
        ))
    }
}

impl Default for TaskEvaluator {
    /// Creates a default `TaskEvaluator`.
    ///
    /// # Panics
    ///
    /// This function will panic if `DatasetLoader::new()` fails.
    /// In production code, prefer using `TaskEvaluator::new()` which returns a `Result`.
    fn default() -> Self {
        Self::new().expect("Failed to create TaskEvaluator: DatasetLoader initialization failed. Use TaskEvaluator::new() for proper error handling.")
    }
}

/// Generate a markdown report from evaluation results.
impl ComprehensiveEvalResults {
    /// Convert evaluation results to a markdown-formatted report.
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str("# Eval Report\n\n");

        let ner_policy_rows: Vec<_> = self
            .results
            .iter()
            .filter(|r| r.success)
            .filter_map(|result| {
                result
                    .provenance
                    .ner_label_policy
                    .as_ref()
                    .map(|policy| (result, policy))
            })
            .collect();
        if !ner_policy_rows.is_empty() {
            md.push_str("## NER label policy\n\n");
            md.push_str("Primary NER P/R/F1 uses strict span-and-type matching over every entity emitted by the backend. The closed-label value below is a separately named diagnostic using the same scorer after retaining the dataset label space; it never replaces the primary score.\n\n");
            md.push_str("| Dataset | Backend | Pred outside dataset labels | Gold outside dataset labels | Closed-label F1 (diagnostic) |\n");
            md.push_str("|---------|---------|-----------------------------|-----------------------------|------------------------------|\n");
            for (result, policy) in ner_policy_rows {
                md.push_str(&format!(
                    "| {:?} | {} | {} | {} | {:.1} |\n",
                    result.dataset,
                    result.backend,
                    policy.operational_predictions_outside_dataset_labels,
                    policy.operational_gold_outside_dataset_labels,
                    policy.dataset_label_closed_diagnostic.strict_f1 * 100.0,
                ));
            }
            md.push('\n');
        }

        // Backend macro-averages by task (successful-only).
        //
        // This is intentionally “objective backing”: within a single run/config, report
        // mean primary metric per backend per task. (Do not mix tasks.)
        {
            use std::collections::HashMap;
            let mut by_task_backend: HashMap<(Task, String), Vec<f64>> = HashMap::new();
            for r in &self.results {
                if let Some(v) = r.measured_primary_f1() {
                    by_task_backend
                        .entry((r.task, r.backend.clone()))
                        .or_default()
                        .push(v * 100.0);
                }
            }

            if !by_task_backend.is_empty() {
                md.push_str("## Backend macro averages (successful only)\n\n");
                md.push_str("| Task | Backend | Avg primary metric | n |\n");
                md.push_str("|------|---------|--------------------|---|\n");

                let mut entries: Vec<(Task, String, f64, usize)> = by_task_backend
                    .into_iter()
                    .map(|((task, backend), vals)| {
                        let n = vals.len();
                        let avg = if n == 0 {
                            0.0
                        } else {
                            vals.iter().sum::<f64>() / (n as f64)
                        };
                        (task, backend, avg, n)
                    })
                    .collect();

                // Sort by task name, then avg descending.
                entries.sort_by(|a, b| match a.0.name().cmp(b.0.name()) {
                    std::cmp::Ordering::Equal => b.2.total_cmp(&a.2),
                    other => other,
                });

                for (task, backend, avg, n) in entries {
                    md.push_str(&format!(
                        "| {} | {} | {:.1} | {} |\n",
                        task.name(),
                        backend,
                        avg,
                        n
                    ));
                }
                md.push('\n');
            }
        }

        // Dense summary line
        let avg_examples: f64 = self
            .results
            .iter()
            .filter(|r| r.success)
            .map(|r| r.num_examples as f64)
            .sum::<f64>()
            / self.summary.successful.max(1) as f64;
        let avg_time: f64 = self
            .results
            .iter()
            .filter_map(|r| r.duration_ms)
            .sum::<f64>()
            / self
                .results
                .iter()
                .filter(|r| r.duration_ms.is_some())
                .count()
                .max(1) as f64;

        md.push_str(&format!(
            "Total: {} | ✓: {} | ⊘: {} | ✗: {} | Avg examples: {:.0} | Avg time: {:.0}ms\n\n",
            self.summary.total_combinations,
            self.summary.successful,
            self.summary.skipped,
            self.summary.failed,
            avg_examples,
            avg_time
        ));

        // Failures first (most important for debugging)
        let failures: Vec<_> = self
            .results
            .iter()
            .filter(|r| !r.success && !r.is_skipped())
            .collect();

        if !failures.is_empty() {
            md.push_str("## Failures\n\n");
            md.push_str("| Task | Dataset | Backend | Error |\n");
            md.push_str("|------|---------|---------|-------|\n");
            for result in &failures {
                let error = result
                    .error
                    .as_ref()
                    .map(|e| e.replace('|', "\\|").replace('\n', " "))
                    .unwrap_or_else(|| "N/A".to_string());
                md.push_str(&format!(
                    "| {} | {:?} | {} | {} |\n",
                    result.task.name(),
                    result.dataset,
                    result.backend,
                    error
                ));
            }
            md.push('\n');
        }

        // Error patterns
        let mut error_patterns: HashMap<String, usize> = HashMap::new();
        for result in failures.iter() {
            if let Some(ref err) = result.error {
                // Extract error pattern (first 50 chars or key phrase)
                let pattern = if err.len() > 50 {
                    err.chars().take(50).collect::<String>() + "..."
                } else {
                    err.clone()
                };
                *error_patterns.entry(pattern).or_insert(0) += 1;
            }
        }

        if !error_patterns.is_empty() {
            md.push_str("## Error Patterns\n\n");
            let mut patterns: Vec<_> = error_patterns.iter().collect();
            patterns.sort_by(|a, b| b.1.cmp(a.1));
            for (pattern, count) in patterns {
                md.push_str(&format!("- [{}x] {}\n", count, pattern));
            }
            md.push('\n');
        }

        md.push_str("## Results\n\n");

        // Filter out skipped entries for cleaner report (show summary instead)
        let skipped_count = self.results.iter().filter(|r| r.is_skipped()).count();
        if skipped_count > 0 {
            md.push_str(&format!(
                "**Note**: {} combinations skipped (features not enabled or incompatible). Showing successful and failed results only.\n\n",
                skipped_count
            ));
        }

        // Add compatibility notes
        md.push_str("**Compatibility Notes**:\n");
        md.push_str("- `stacked`: Combines pattern+heuristic, supports structured entities (date/time/money/etc) and named entities (PER/ORG/LOC), but not biomedical types\n");
        md.push_str("- `pattern`: Only structured entities (date, time, money, percent, email, URL, phone)\n");
        md.push_str("- `heuristic`: Only named entities (Person, Organization, Location)\n");
        md.push_str("- `incompatible`: Backend doesn't support dataset entity types (expected for non-zero-shot backends on fine-grained datasets)\n");
        md.push_str("- `load-failed`: Dataset failed to download/load (HuggingFace API errors, network issues, etc.)\n");
        md.push_str("- `empty-dataset`: Dataset loaded but contains no sentences\n");
        md.push_str("- `0.0 F1` is a measured score. A dash indicates an unreported metric.\n");
        md.push_str("- `N=0` or `N=1`: Dataset parsing issue or insufficient data\n\n");

        // Group results by task, filtering out skipped
        let mut by_task: HashMap<Task, Vec<&TaskEvalResult>> = HashMap::new();
        for result in &self.results {
            if !result.is_skipped() {
                by_task.entry(result.task).or_default().push(result);
            }
        }

        for (task, mut results) in by_task {
            md.push_str(&format!("### {}\n\n", task.name()));

            // Sort results: successful first (by F1 descending), then skipped, then failed
            results.sort_by(|a, b| match (a.success, b.success) {
                (true, true) => {
                    let a_f1 = a.primary_f1().unwrap_or(0.0);
                    let b_f1 = b.primary_f1().unwrap_or(0.0);
                    b_f1.total_cmp(&a_f1)
                }
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => match (a.is_skipped(), b.is_skipped()) {
                    (true, false) => std::cmp::Ordering::Less,
                    (false, true) => std::cmp::Ordering::Greater,
                    _ => std::cmp::Ordering::Equal,
                },
            });

            // Compact table headers
            match task {
                Task::NER | Task::DiscontinuousNER => {
                    md.push_str("| Dataset | Backend | F1 | P | R | N | ms |\n");
                    md.push_str("|---------|---------|----|----|----|---|----|\n");
                }
                Task::IntraDocCoref | Task::InterDocCoref | Task::AbstractAnaphora => {
                    md.push_str("| Dataset | Backend | CoNLL | MUC | B³ | N | ms |\n");
                    md.push_str("|---------|---------|-------|-----|----|---|----|\n");
                }
                Task::RelationExtraction => {
                    md.push_str(
                        "| Dataset | Backend | Strict | Boundary | Gold-oracle docs (endpoints) | Predicted-endpoint strict F1 | Gold-endpoint strict F1 | Fixed prompt docs | Gold prompt docs | N | ms |\n",
                    );
                    md.push_str(
                        "|---------|---------|--------|----------|-------------|-------------|-------------|---|---|---|----|\n",
                    );
                }
                Task::TextClassification | Task::SpeechActClassification => {
                    md.push_str("| Dataset | Backend | Macro F1 (%) | Accuracy (%) | Abstained | N | ms |\n");
                    md.push_str(
                        "|---------|---------|------------:|-------------:|----------:|--:|---:|\n",
                    );
                }
                _ => {
                    md.push_str("| Dataset | Backend | N | ms |\n");
                    md.push_str("|---------|---------|---|----|\n");
                }
            };

            for result in results {
                let time_str = result
                    .duration_ms
                    .map(|d| format!("{:.0}", d))
                    .unwrap_or_else(|| "-".to_string());

                if result.success {
                    let percentage = |key: &str| {
                        result
                            .metrics
                            .get(key)
                            .filter(|v| v.is_finite())
                            .map_or_else(|| "-".into(), |v| format!("{:.1}", v * 100.0))
                    };
                    match task {
                        Task::TextClassification | Task::SpeechActClassification => {
                            let abstained = result
                                .metrics
                                .get("abstained")
                                .map_or_else(|| "-".into(), |v| format!("{v:.0}"));
                            md.push_str(&format!(
                                "| {:?} | {} | {} | {} | {} | {} | {} |\n",
                                result.dataset,
                                result.backend,
                                percentage("macro_f1"),
                                percentage("accuracy"),
                                abstained,
                                result.num_examples,
                                time_str,
                            ));
                        }
                        Task::NER | Task::DiscontinuousNER => {
                            md.push_str(&format!(
                                "| {:?} | {} | {} | {} | {} | {} | {} |\n",
                                result.dataset,
                                result.backend,
                                percentage("f1"),
                                percentage("precision"),
                                percentage("recall"),
                                result.num_examples,
                                time_str,
                            ));

                            // Add stratified metrics section if available
                            if let Some(ref stratified) = result.stratified {
                                if !stratified.by_entity_type.is_empty() {
                                    md.push_str("\n#### Stratified by Entity Type\n\n");
                                    md.push_str("| Type | F1 | CI 95% | N |\n");
                                    md.push_str("|------|----|--------|---|\n");
                                    let mut types: Vec<_> =
                                        stratified.by_entity_type.iter().collect();
                                    types.sort_by_key(|(k, _)| *k);
                                    for (type_str, metric_ci) in types {
                                        let ci_str = format!(
                                            "[{:.2}, {:.2}]",
                                            metric_ci.ci_95.0, metric_ci.ci_95.1
                                        );
                                        md.push_str(&format!(
                                            "| {} | {:.2} | {} | {} |\n",
                                            type_str, metric_ci.mean, ci_str, metric_ci.n
                                        ));
                                    }
                                    md.push('\n');
                                }
                            }

                            // Add temporal stratification if available
                            if let Some(ref stratified) = result.stratified {
                                if let Some(ref temporal) = stratified.by_temporal_stratum {
                                    if !temporal.is_empty() {
                                        md.push_str("\n#### Temporal Stratification\n\n");
                                        md.push_str("| Stratum | F1 | CI 95% | N |\n");
                                        md.push_str("|---------|----|--------|---|\n");
                                        for (stratum, metric) in temporal {
                                            md.push_str(&format!(
                                                "| {} | {:.2} | [{:.2}, {:.2}] | {} |\n",
                                                stratum,
                                                metric.mean,
                                                metric.ci_95.0,
                                                metric.ci_95.1,
                                                metric.n
                                            ));
                                        }
                                        md.push('\n');
                                    }
                                }
                            }

                            // Add confidence intervals if available
                            if let Some(ref ci) = result.confidence_intervals {
                                md.push_str(&format!(
                                    "\n**Confidence Intervals (95%)**: F1: [{:.2}, {:.2}], P: [{:.2}, {:.2}], R: [{:.2}, {:.2}]\n\n",
                                    ci.f1_ci.0, ci.f1_ci.1,
                                    ci.precision_ci.0, ci.precision_ci.1,
                                    ci.recall_ci.0, ci.recall_ci.1
                                ));
                            }
                        }
                        Task::IntraDocCoref | Task::InterDocCoref | Task::AbstractAnaphora => {
                            let conll = result
                                .metrics
                                .get("conll_f1")
                                .map(|v| *v * 100.0)
                                .unwrap_or(0.0);
                            let muc = result
                                .metrics
                                .get("muc_f1")
                                .map(|v| *v * 100.0)
                                .unwrap_or(0.0);
                            let b3 = result
                                .metrics
                                .get("b3_f1")
                                .map(|v| *v * 100.0)
                                .unwrap_or(0.0);

                            // Add note for 0.0 scores with low N
                            let note = if conll < 0.1 && result.num_examples <= 1 {
                                " (N≤1: insufficient data or parsing issue)"
                            } else {
                                ""
                            };

                            md.push_str(&format!(
                                "| {:?} | {} | {:.1} | {:.1} | {:.1} | {} | {} |{}\n",
                                result.dataset,
                                result.backend,
                                conll,
                                muc,
                                b3,
                                result.num_examples,
                                time_str,
                                note
                            ));

                            // Add chain-length stratification if available in metrics
                            if let Some(long_f1) = result.metrics.get("chain_long_f1") {
                                md.push_str("\n#### Chain-Length Stratification\n\n");
                                md.push_str("| Chain Type | Count | F1 |\n");
                                md.push_str("|------------|-------|----|\n");
                                if let Some(long_count) = result.metrics.get("chain_long_count") {
                                    md.push_str(&format!(
                                        "| Long (>10) | {:.0} | {:.2} |\n",
                                        long_count,
                                        long_f1 * 100.0
                                    ));
                                }
                                if let Some(short_f1) = result.metrics.get("chain_short_f1") {
                                    if let Some(short_count) =
                                        result.metrics.get("chain_short_count")
                                    {
                                        md.push_str(&format!(
                                            "| Short (2-10) | {:.0} | {:.2} |\n",
                                            short_count,
                                            short_f1 * 100.0
                                        ));
                                    }
                                }
                                if let Some(singleton_f1) = result.metrics.get("chain_singleton_f1")
                                {
                                    if let Some(singleton_count) =
                                        result.metrics.get("chain_singleton_count")
                                    {
                                        md.push_str(&format!(
                                            "| Singleton (1) | {:.0} | {:.2} |\n",
                                            singleton_count,
                                            singleton_f1 * 100.0
                                        ));
                                    }
                                }
                                md.push('\n');
                            }
                        }
                        Task::RelationExtraction => {
                            let strict = result
                                .metrics
                                .get("strict_f1")
                                .map(|v| *v * 100.0)
                                .unwrap_or(0.0);
                            let boundary = result
                                .metrics
                                .get("boundary_f1")
                                .map(|v| *v * 100.0)
                                .unwrap_or(0.0);
                            let oracle_docs = result
                                .metrics
                                .get("oracle_docs_used")
                                .copied()
                                .unwrap_or(0.0);
                            let endpoint_f1 = |key| {
                                result
                                    .metrics
                                    .get(key)
                                    .map_or_else(|| "—".into(), |v| format!("{:.1}", v * 100.0))
                            };
                            let prompt_count = |key| {
                                result
                                    .metrics
                                    .get(key)
                                    .map_or_else(|| "—".into(), |v| format!("{v:.0}"))
                            };
                            md.push_str(&format!(
                                "| {:?} | {} | {:.1} | {:.1} | {:.0} | {} | {} | {} | {} | {} | {} |\n",
                                result.dataset,
                                result.backend,
                                strict,
                                boundary,
                                oracle_docs,
                                endpoint_f1("predicted_endpoint_strict_f1"),
                                endpoint_f1("gold_endpoint_strict_f1"),
                                prompt_count("fixed_label_prompt_docs"),
                                prompt_count("gold_label_prompt_docs"),
                                result.num_examples,
                                time_str
                            ));
                        }
                        _ => {
                            md.push_str(&format!(
                                "| {:?} | {} | {} | {} |\n",
                                result.dataset, result.backend, result.num_examples, time_str
                            ));
                        }
                    }
                } else {
                    // Failed or skipped - show error
                    let status = if result.is_skipped() { "⊘" } else { "✗" };
                    let error_msg = if result.is_skipped() {
                        "no-feature".to_string()
                    } else {
                        result
                            .error
                            .as_ref()
                            .map(|e| {
                                // Categorize errors for better debugging
                                if e.starts_with("incompatible:") {
                                    "incompatible".to_string()
                                } else if e.contains("Unknown backend")
                                    || e.contains("unknown backend")
                                {
                                    "unknown-backend".to_string()
                                } else if e.contains("Failed to load")
                                    || e.contains("422")
                                    || e.contains("HuggingFace")
                                    || e.contains("API")
                                {
                                    "load-failed".to_string()
                                } else if e.contains("empty") || e.contains("no sentences") {
                                    "empty-dataset".to_string()
                                } else if e.contains("ONNX") || e.contains("onnx") {
                                    "onnx-error".to_string()
                                } else if e.contains("model")
                                    && (e.contains("not found") || e.contains("download"))
                                {
                                    "model-load-failed".to_string()
                                } else if e.contains("timeout") || e.contains("timed out") {
                                    "timeout".to_string()
                                } else if e.contains("not available")
                                    || e.contains("FeatureNotAvailable")
                                {
                                    "not-available".to_string()
                                } else if e.len() > 30 {
                                    e.chars().take(30).collect::<String>() + "..."
                                } else {
                                    e.clone()
                                }
                            })
                            .unwrap_or_else(|| "error".to_string())
                    };
                    md.push_str(&format!(
                        "| {:?} | {} | {} | {} | {} |\n",
                        result.dataset, result.backend, status, error_msg, time_str
                    ));
                }
            }
            md.push('\n');
        }

        // Backend summary (compact)
        #[derive(Default)]
        struct BackendSummary {
            successful: usize,
            skipped: usize,
            failed: usize,
            scored: usize,
            total_f1: f64,
        }
        let mut backend_stats: HashMap<&str, BackendSummary> = HashMap::new();
        for result in &self.results {
            let entry = backend_stats.entry(&result.backend).or_default();
            if result.success {
                entry.successful += 1;
                if let Some(f1) = result.measured_primary_f1() {
                    entry.total_f1 += f1;
                    entry.scored += 1;
                }
            } else if result.is_skipped() {
                entry.skipped += 1;
            } else {
                entry.failed += 1;
            }
        }

        if !backend_stats.is_empty() {
            md.push_str("## Backend Summary\n\n");
            md.push_str("| Backend | ✓ | ⊘ | ✗ | Avg F1 | Scored |\n");
            md.push_str("|---------|---|---|---|--------|--------|\n");
            let mut backends: Vec<_> = backend_stats.into_iter().collect();
            backends.sort_by_key(|(name, stats)| (std::cmp::Reverse(stats.successful), *name));
            for (backend, stats) in backends {
                let avg_f1 = if stats.scored > 0 {
                    format!("{:.1}", 100.0 * stats.total_f1 / stats.scored as f64)
                } else {
                    "-".into()
                };
                md.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} |\n",
                    backend, stats.successful, stats.skipped, stats.failed, avg_f1, stats.scored
                ));
            }
            md.push('\n');
        }

        md
    }
}

// =============================================================================
// Helper Functions for Advanced Evaluation Features
// =============================================================================

impl TaskEvaluator {
    /// Extract KB version from dataset metadata if available.
    ///
    /// Returns KB version string if temporal metadata contains it.
    fn extract_kb_version(dataset_data: &super::loader::LoadedDataset) -> Option<String> {
        dataset_data.temporal_metadata.as_ref()?.kb_version.clone()
    }

    /// Compute familiarity for zero-shot backends.
    ///
    /// Returns None if backend is not zero-shot or if familiarity cannot be computed.
    fn compute_familiarity_if_zero_shot(
        &self,
        backend_name: &str,
        dataset_data: &LoadedDataset,
    ) -> Option<super::types::LabelShift> {
        // Check if this is a zero-shot backend
        let is_zero_shot = matches!(
            backend_name.to_lowercase().as_str(),
            "nuner"
                | "gliner_onnx"
                | "gliner_candle"
                | "gliner_multitask"
                | "gliner2_fastino"
                | "gliner25"
                | "gliner_poly"
                | "universal_ner"
        );

        if !is_zero_shot {
            return None;
        }

        // Extract dataset entity types
        let eval_types: Vec<String> = dataset_data
            .sentences
            .iter()
            .flat_map(|s| s.entities())
            .map(|e| e.entity_type.as_label().to_string())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();

        // For zero-shot backends, we don't have training types, so we use a heuristic:
        // Common entity types that zero-shot models are typically trained on
        let common_train_types = vec![
            "person".to_string(),
            "organization".to_string(),
            "location".to_string(),
            "PER".to_string(),
            "ORG".to_string(),
            "LOC".to_string(),
            "PERSON".to_string(),
            "ORGANIZATION".to_string(),
        ];

        Some(super::types::LabelShift::from_type_sets(
            &common_train_types,
            &eval_types,
        ))
    }

    /// Compute robustness testing results.
    ///
    /// # Performance Note
    ///
    /// This function creates a new backend instance and runs robustness tests on up to
    /// `ROBUSTNESS_TEST_LIMIT` examples. This is intentional - robustness testing requires
    /// running perturbations that may affect backend state.
    ///
    /// # Limitations
    ///
    /// - Limited to `ROBUSTNESS_TEST_LIMIT` examples for performance
    /// - Creates a new backend instance (doesn't reuse from main evaluation)
    #[cfg(feature = "eval")]
    pub fn compute_robustness(
        &self,
        backend_name: &str,
        dataset_data: &LoadedDataset,
        config: &TaskEvalConfig,
    ) -> Option<super::robustness::RobustnessResults> {
        use super::robustness::RobustnessEvaluator;
        use anno::Entity;

        // Create backend for robustness testing
        // NOTE: We create a new backend instance here rather than reusing from main evaluation
        // because robustness testing may modify backend state through perturbations
        let backend = match BackendFactory::create(backend_name) {
            Ok(b) => b,
            Err(_) => return None,
        };

        if !backend.is_available() {
            return None;
        }

        // Prepare test cases (limit to ROBUSTNESS_TEST_LIMIT for performance)
        let test_cases: Vec<(String, Vec<Entity>)> = dataset_data
            .sentences
            .iter()
            .take(ROBUSTNESS_TEST_LIMIT)
            .map(|s| {
                let gold: Vec<Entity> = s
                    .entities()
                    .iter()
                    .map(|g| {
                        let mut entity =
                            Entity::new(g.text.clone(), g.entity_type.clone(), g.start, g.end, 1.0);
                        entity.provenance = Some(crate::Provenance::ml("gold", 1.0));
                        entity
                    })
                    .collect();
                (s.text().to_string(), gold)
            })
            .collect();

        if test_cases.is_empty() {
            return None;
        }

        // Create robustness evaluator
        let evaluator = RobustnessEvaluator {
            seed: config.seed.unwrap_or(42),
            ..Default::default()
        };

        // Run robustness evaluation
        Some(evaluator.evaluate(backend.as_ref(), &test_cases))
    }

    /// Compute stratified metrics from per-example scores.
    ///
    /// Uses actual per-example F1/precision/recall to compute per-type metrics.
    /// This is the primary method when per-example scores are available.
    fn compute_stratified_metrics_from_scores(
        &self,
        dataset_data: &LoadedDataset,
        aggregate_metrics: &HashMap<String, f64>,
        per_example_scores: Option<&PerExampleScores>,
    ) -> Option<StratifiedMetrics> {
        use crate::eval::ner_metrics::evaluate_entities;

        // If we have per-example scores, use them for proper stratification
        if let Some(per_example) = per_example_scores {
            // Compute per-type metrics from per-example scores
            let mut by_type_scores: HashMap<String, Vec<(f64, f64, f64)>> = HashMap::new(); // (f1, precision, recall)

            for (gold, predicted, _text) in per_example {
                // Group by entity type and compute per-type metrics
                let mut type_groups: HashMap<String, (Vec<Entity>, Vec<Entity>)> = HashMap::new();

                // Group gold entities by type
                for entity in gold {
                    let type_str = canonical_entity_type_label(&entity.entity_type);
                    type_groups
                        .entry(type_str.clone())
                        .or_default()
                        .0
                        .push(entity.clone());
                }

                // Group predicted entities by type
                for entity in predicted {
                    let type_str = canonical_entity_type_label(&entity.entity_type);
                    type_groups
                        .entry(type_str)
                        .or_default()
                        .1
                        .push(entity.clone());
                }

                // Compute per-type metrics
                for (type_str, (type_gold, type_predicted)) in type_groups {
                    let result = evaluate_entities(&type_gold, &type_predicted);
                    let summary = result.summary();
                    by_type_scores.entry(type_str).or_default().push((
                        summary.strict_f1,
                        summary.strict_precision,
                        summary.strict_recall,
                    ));
                }
            }

            // Compute mean and CI for each type
            let mut by_entity_type = HashMap::new();
            for (type_str, scores) in by_type_scores {
                if scores.is_empty() {
                    continue;
                }

                let n = scores.len() as f64;
                let f1_mean = scores.iter().map(|(f1, _, _)| f1).sum::<f64>() / n;
                // Note: precision_mean and recall_mean computed but not used in CI (using F1 only for now)
                let _precision_mean = scores.iter().map(|(_, p, _)| p).sum::<f64>() / n;
                let _recall_mean = scores.iter().map(|(_, _, r)| r).sum::<f64>() / n;

                // Use sample variance (Bessel's correction: n-1) for unbiased estimate
                let f1_variance = if n > 1.0 {
                    scores
                        .iter()
                        .map(|(f1, _, _)| (f1 - f1_mean).powi(2))
                        .sum::<f64>()
                        / (n - 1.0)
                } else {
                    0.0
                };
                let f1_std_dev = f1_variance.sqrt();

                let z = DEFAULT_Z_SCORE_95;
                let margin = z * f1_std_dev / n.sqrt();

                by_entity_type.insert(
                    type_str,
                    MetricWithCI {
                        mean: f1_mean,
                        std_dev: f1_std_dev,
                        ci_95: (
                            (f1_mean - margin).clamp(0.0, 1.0),
                            (f1_mean + margin).clamp(0.0, 1.0),
                        ),
                        n: scores.len(),
                    },
                );
            }

            // This loader carries only dataset-level temporal metadata, not example timestamps.
            let by_temporal_stratum = None;

            return Some(StratifiedMetrics {
                by_entity_type,
                by_temporal_stratum,
                by_surface_form: None, // Would need proper noun detection
                by_mention_char: None, // Would need mention analysis
            });
        }

        // Fallback to simplified version using aggregate metrics
        self.compute_stratified_metrics(dataset_data, aggregate_metrics)
    }

    /// Compute pooled-micro confidence intervals from per-example scores.
    fn compute_confidence_intervals_from_scores(
        &self,
        per_example_scores: &[(Vec<Entity>, Vec<Entity>, String)],
    ) -> Option<ConfidenceIntervals> {
        use crate::eval::ner_metrics::{evaluate_entities, MucCounts};

        if per_example_scores.is_empty() {
            return None;
        }

        // Score each sentence once, then bootstrap by merging the already-scored
        // strict counts. Averaging per-sentence F1 would estimate macro F1, while
        // the scorecard's primary metrics are pooled micro metrics.
        let strict_counts: Vec<MucCounts> = per_example_scores
            .iter()
            .map(|(gold, predicted, _text)| evaluate_entities(gold, predicted).strict)
            .collect();
        let sample_count = strict_counts.len();
        let mut state = CI_BOOTSTRAP_SEED;
        let mut f1_samples = Vec::with_capacity(CI_BOOTSTRAP_REPLICATES);
        let mut precision_samples = Vec::with_capacity(CI_BOOTSTRAP_REPLICATES);
        let mut recall_samples = Vec::with_capacity(CI_BOOTSTRAP_REPLICATES);

        for _ in 0..CI_BOOTSTRAP_REPLICATES {
            let mut pooled = MucCounts::default();
            for _ in 0..sample_count {
                pooled.merge(&strict_counts[bootstrap_index(&mut state, sample_count)]);
            }
            f1_samples.push(pooled.f1_exact());
            precision_samples.push(pooled.precision_exact());
            recall_samples.push(pooled.recall_exact());
        }

        Some(ConfidenceIntervals {
            f1_ci: bootstrap_ci_95(&mut f1_samples),
            precision_ci: bootstrap_ci_95(&mut precision_samples),
            recall_ci: bootstrap_ci_95(&mut recall_samples),
        })
    }

    /// Aggregate scores cannot establish per-type performance or uncertainty.
    ///
    /// Returns `None`; run the evaluation pipeline with per-example observations
    /// to obtain measured stratification. The signature remains available for callers
    /// which previously requested an aggregate-only estimate.
    pub fn compute_stratified_metrics(
        &self,
        _dataset_data: &LoadedDataset,
        _metrics: &HashMap<String, f64>,
    ) -> Option<StratifiedMetrics> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::loader::{DataSource, DatasetId, DatasetMetadata, LoadedDataset};

    fn empty_dataset(id: DatasetId) -> LoadedDataset {
        LoadedDataset {
            id,
            sentences: vec![],
            loaded_at: "test".into(),
            source_url: "fixture".into(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        }
    }

    #[test]
    fn temporal_pattern_scores_source_gold_from_both_cache_formats() {
        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        let id = DatasetId::TimexRecognitionSentenceOriginal;
        let row = serde_json::json!({
            "text":"🦊  2024-03-01",
            "time_expressions":[{"text":"2024-03-01","start_char":3,"end_char":13}],
            "event_expressions":[{"text":"🦊","start_char":0,"end_char":1}]
        });
        let viewer = serde_json::json!({"features":[], "rows":[{"row_idx":0,"row":row}], "num_rows_total":1});
        for source in [row.to_string(), viewer.to_string()] {
            std::fs::write(cache.path().join(id.cache_filename()), &source).unwrap();
            let report = evaluator
                .evaluate_all(TaskEvalConfig {
                    datasets: vec![id],
                    tasks: vec![Task::Temporal],
                    backends: vec!["pattern".into()],
                    require_cached: true,
                    ..Default::default()
                })
                .unwrap();
            let cell = &report.results[0];
            assert!(cell.success, "{:?}", cell.error);
            assert_eq!(cell.metrics["f1"], 1.0);
            assert_eq!(cell.metrics["gold_spans"], 1.0);
            assert_eq!(
                cell.provenance
                    .evaluated_sample
                    .as_ref()
                    .unwrap()
                    .gold_item_count,
                1
            );
            assert_eq!(cell.provenance.dataset.data_source, "local cache");
            assert_eq!(
                cell.provenance.dataset.content_sha256,
                Some(anno::core::grounded::html_source::source_sha256(&source))
            );
            assert!(cell.provenance.dataset.s3_fallback.is_none());
            assert_eq!(cell.provenance.dataset.source_url, id.cache_filename());
            assert!(cell
                .provenance
                .dataset
                .version
                .as_deref()
                .unwrap()
                .starts_with("sha256:"));
            assert!(cell.provenance.dataset.split.is_none());
        }
    }

    #[test]
    fn explicitly_requested_googlere_span_scoring_is_skipped_before_loading() {
        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        let report = evaluator
            .evaluate_all(TaskEvalConfig {
                datasets: vec![DatasetId::GoogleRE],
                tasks: vec![Task::RelationExtraction],
                backends: vec!["tplinker".into()],
                require_cached: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(report.results.len(), 1);
        let row = &report.results[0];
        assert!(row.is_skipped());
        assert!(row
            .error
            .as_deref()
            .unwrap()
            .contains("without gold subject/object character spans"));
        assert_eq!(row.num_examples, 0);
        assert!(row.provenance.dataset.content_sha256.is_none());
        assert!(row.provenance.dataset.s3_fallback.is_none());
    }

    #[cfg(feature = "eval-parallel")]
    #[test]
    fn parallel_receipt_observation_keeps_warm_cache_identity() {
        use std::cell::RefCell;
        use std::sync::Arc;

        thread_local! {
            static WARM_RECEIPT: RefCell<Option<BackendConstructionReceipt>> = const { RefCell::new(None) };
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-thread Rayon pool");
        let observed = Arc::new(Mutex::new(Vec::new()));

        for _ in 0..2 {
            let observed = Arc::clone(&observed);
            pool.install(|| {
                WARM_RECEIPT.with(|cached| {
                    let mut cached = cached.borrow_mut();
                    let receipt = cached.get_or_insert_with(BackendConstructionReceipt::default);
                    observe_construction_receipt(&observed, receipt);
                });
            });
        }

        let observed = lock(&observed);
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0], observed[1]);
    }

    #[test]
    fn document_resolvers_cannot_report_inter_document_scores() {
        assert!(!TaskEvaluator::is_task_supported(Task::InterDocCoref));
        assert!(get_task_backends(Task::InterDocCoref).is_empty());
        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        for backend in ["mention_ranking", "coref_resolver"] {
            assert!(get_task_backends(Task::IntraDocCoref).contains(&backend));
            let result = evaluator.evaluate_all(TaskEvalConfig {
                datasets: vec![DatasetId::ECBPlus],
                tasks: vec![Task::InterDocCoref],
                backends: vec![backend.into()],
                require_cached: true,
                ..Default::default()
            });
            assert!(
                matches!(result, Err(crate::Error::FeatureNotAvailable(message))
                if message.contains("source cluster identities"))
            );
        }
        let mixed = evaluator
            .evaluate_all(TaskEvalConfig {
                datasets: vec![DatasetId::GAP],
                tasks: vec![Task::InterDocCoref, Task::IntraDocCoref],
                backends: vec!["mention_ranking".into()],
                require_cached: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(mixed.summary.tasks, [Task::IntraDocCoref]);
        assert!(mixed
            .results
            .iter()
            .all(|row| row.task == Task::IntraDocCoref));
    }

    #[test]
    fn test_task_mapping_build() {
        let mapping = TaskMapping::build();
        assert!(!mapping.task_to_datasets.is_empty());
        assert!(!mapping.dataset_to_tasks.is_empty());
        assert!(!mapping.backend_to_tasks.is_empty());
        assert!(!mapping.task_to_backends.is_empty());
    }

    #[test]
    fn cached_only_missing_dataset_keeps_muxer_failure_joinable() {
        let cache = tempfile::tempdir().expect("temporary cache directory");
        let evaluator = TaskEvaluator::with_cache_dir(cache.path())
            .expect("TaskEvaluator")
            .with_muxer_run_id("missing-cache-muxer-run".to_string());
        assert_eq!(evaluator.loader.cache_dir(), cache.path());

        let results = evaluator
            .evaluate_all(TaskEvalConfig {
                tasks: vec![Task::NER],
                datasets: vec![DatasetId::WikiGold],
                backends: vec!["stacked".to_string()],
                require_cached: true,
                ..Default::default()
            })
            .expect("cached-only evaluation records an unavailable dataset");

        assert_eq!(results.results.len(), 1);
        let result = &results.results[0];
        assert!(!result.success);
        assert!(
            result
                .error
                .as_deref()
                .is_some_and(|error| error.contains("not cached")),
            "cached-only evaluation should fail from the isolated cache before model or network fallback: {result:?}"
        );
        let observation_id = result
            .provenance
            .observation_id
            .as_deref()
            .expect("dataset-load failure retains muxer observation ID");
        assert_eq!(
            result.provenance.muxer_run_id.as_deref(),
            Some("missing-cache-muxer-run")
        );
        assert!(
            result.provenance.policy_cohort_key.is_some(),
            "the failed attempt must remain attributable to its policy cohort"
        );
        assert!(matches!(
            result.provenance.runtime.scheduling,
            EvaluationScheduling::NotRun { .. }
        ));
        let history = evaluator.history().expect("history initialized");
        let cohort = result.provenance.policy_cohort_key.as_deref().unwrap();
        assert!(history
            .cell_observation_counts_for_policy_cohort(cohort)
            .unwrap()
            .is_empty());
        assert!(history
            .dataset_observation_counts_for_policy_cohort(cohort)
            .unwrap()
            .is_empty());
        let entries = history.load_all().expect("read persisted history");
        assert!(entries.iter().any(|entry| {
            entry.muxer_run_id.as_deref() == Some("missing-cache-muxer-run")
                && entry.observation_id.as_deref() == Some(observation_id)
        }));
    }

    #[test]
    fn muxer_runs_get_distinct_observations_and_persist_each_history_join() {
        let cache = tempfile::tempdir().expect("temporary cache directory");
        std::fs::write(
            cache.path().join(DatasetId::WikiGold.cache_filename()),
            "Alice B-PER\nvisited O\nParis B-LOC\n\n",
        )
        .expect("write cached NER fixture");

        let evaluator = TaskEvaluator::with_cache_dir(cache.path())
            .expect("TaskEvaluator")
            .with_muxer_run_id("test-muxer-run".to_string());
        let config = || TaskEvalConfig {
            tasks: vec![Task::NER],
            datasets: vec![DatasetId::WikiGold],
            backends: vec!["heuristic".to_string()],
            max_examples: Some(1),
            seed: Some(42),
            require_cached: true,
            compute_familiarity: false,
            confidence_intervals: false,
            ..Default::default()
        };

        let first = evaluator
            .evaluate_all(config())
            .expect("first muxer evaluation");
        let second = evaluator
            .evaluate_all(config())
            .expect("second muxer evaluation");
        assert_eq!(first.results.len(), 1);
        assert_eq!(second.results.len(), 1);
        let first_id = first.results[0]
            .provenance
            .observation_id
            .clone()
            .expect("muxer result has observation ID");
        let second_id = second.results[0]
            .provenance
            .observation_id
            .clone()
            .expect("muxer result has observation ID");
        assert_ne!(
            first_id, second_id,
            "each muxer evaluation is an observation"
        );

        let entries = evaluator
            .history()
            .expect("history initialized")
            .load_all()
            .expect("read persisted history");
        let joined: std::collections::HashSet<_> = entries
            .iter()
            .filter(|entry| entry.muxer_run_id.as_deref() == Some("test-muxer-run"))
            .filter_map(|entry| entry.observation_id.as_deref())
            .collect();
        assert!(joined.contains(first_id.as_str()));
        assert!(joined.contains(second_id.as_str()));
    }

    #[test]
    fn english_pronoun_proposals_reach_the_resolver_only_when_selected() {
        struct CheckInput(bool);
        impl crate::eval::coref_resolver::CoreferenceResolver for CheckInput {
            fn name(&self) -> &'static str {
                "check_pronouns"
            }

            fn resolve(&self, entities: &[crate::Entity]) -> Vec<crate::Entity> {
                assert_eq!(
                    entities
                        .iter()
                        .any(|e| (e.start(), e.end(), e.text.as_str()) == (0, 3, "She")),
                    self.0
                );
                entities.to_vec()
            }
        }

        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        std::fs::write(
            cache.path().join(DatasetId::PreCo.cache_filename()),
            r#"{"id":"pronouns","sentences":[["She","left","."]],"mention_clusters":[[[0,0,1]]]}"#,
        )
        .unwrap();
        // A model-enabled stacked backend can already propose this pronoun.
        // Measure its input on the same source; supplementing must be additive.
        let baseline_has_pronoun = BackendFactory::create("stacked")
            .unwrap()
            .extract_entities("She left .", None)
            .unwrap()
            .iter()
            .any(|e| (e.start(), e.end(), e.text.as_str()) == (0, 3, "She"));
        for policy in [
            CorefPredictedMentions::BackendDefault,
            CorefPredictedMentions::NerWithEnglishPronouns,
        ] {
            let enabled = policy == CorefPredictedMentions::NerWithEnglishPronouns;
            let run = evaluator
                .evaluate_all(TaskEvalConfig {
                    tasks: vec![Task::IntraDocCoref],
                    datasets: vec![DatasetId::PreCo],
                    backends: vec!["coref_resolver".into()],
                    require_cached: true,
                    coref_predicted_mentions: policy,
                    custom_coref_resolver: Some(std::sync::Arc::new(CheckInput(
                        baseline_has_pronoun || enabled,
                    ))),
                    ..Default::default()
                })
                .unwrap();
            assert!(run.results[0].success, "{:?}", run.results[0].error);
            assert_eq!(
                run.results[0].provenance.runtime.coref_predicted_mentions,
                enabled.then_some(policy)
            );
        }
    }

    #[test]
    fn gold_mentions_reach_the_resolver_in_document_order() {
        struct CheckInputOrder;

        impl crate::eval::coref_resolver::CoreferenceResolver for CheckInputOrder {
            fn name(&self) -> &'static str {
                "check_input_order"
            }

            fn resolve(&self, entities: &[crate::Entity]) -> Vec<crate::Entity> {
                let spans: Vec<_> = entities.iter().map(|e| (e.start(), e.end())).collect();
                assert_eq!(spans, [(0, 3), (0, 9), (14, 17), (22, 25)]);
                assert!(entities.iter().all(|e| e.canonical_id.is_none()));
                Vec::new()
            }
        }

        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        std::fs::write(
            cache.path().join(DatasetId::PreCo.cache_filename()),
            r#"{"id":"order","sentences":[["Ada","Lovel","saw","Bob","and","she"]],"mention_clusters":[[[0,0,2],[0,5,6]],[[0,3,4]],[[0,0,1]]]}"#,
        )
        .unwrap();
        let report = evaluator
            .evaluate_all(TaskEvalConfig {
                tasks: vec![Task::IntraDocCoref],
                datasets: vec![DatasetId::PreCo],
                backends: vec!["coref_resolver".into()],
                require_cached: true,
                coref_use_gold_mentions: true,
                custom_coref_resolver: Some(std::sync::Arc::new(CheckInputOrder)),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(report.results.len(), 1);
        assert!(report.results[0].success, "{:?}", report.results[0].error);
        let metrics = &report.results[0].metrics;
        assert_eq!(metrics["input_mentions"], 4.0);
        assert_eq!(metrics["matched_input_mentions"], 4.0);
        assert_eq!(metrics["gold_mentions"], 4.0);
        assert_eq!(metrics["reachable_gold_links"], 1.0);
        assert_eq!(metrics["gold_coref_links"], 1.0);
        assert_eq!(metrics["predicted_coref_links"], 0.0);
        assert_eq!(metrics["matched_coref_links"], 0.0);
    }

    #[test]
    fn explicit_fcoref_alias_requires_predicted_mentions_unless_a_custom_resolver_is_supplied() {
        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        std::fs::write(
            cache.path().join(DatasetId::GAP.cache_filename()),
            "ID\tText\tPronoun\tPronoun-offset\tA\tA-offset\tA-coref\tB\tB-offset\tB-coref\n1\tAlice saw Bob and she waved\tshe\t18\tAlice\t0\tTRUE\tBob\t10\tFALSE\n",
        ).unwrap();
        let config = || TaskEvalConfig {
            tasks: vec![Task::IntraDocCoref],
            datasets: vec![DatasetId::GAP],
            backends: vec!["fastcoref".into()],
            require_cached: true,
            coref_use_gold_mentions: true,
            ..Default::default()
        };
        let report = evaluator.evaluate_all(config()).unwrap();
        assert_eq!(report.results.len(), 1);
        assert!(report.results[0]
            .error
            .as_deref()
            .unwrap()
            .contains("cannot evaluate gold mentions"));

        assert_eq!(
            report.results[0]
                .provenance
                .runtime
                .scheduling
                .skip_reason(),
            Some(EvalSkipReason::CapabilityUnavailable)
        );
        assert!(report.results[0].is_skipped());
        let mut supplemented = config();
        supplemented.coref_use_gold_mentions = false;
        supplemented.coref_predicted_mentions = CorefPredictedMentions::NerWithEnglishPronouns;
        let run = evaluator.evaluate_all(supplemented).unwrap();
        assert!(run.results[0].is_skipped());
        assert!(run.results[0]
            .error
            .as_deref()
            .unwrap()
            .contains("cannot accept English pronoun proposals"));
        let mut conflicting = config();
        conflicting.coref_predicted_mentions = CorefPredictedMentions::NerWithEnglishPronouns;
        let run = evaluator.evaluate_all(conflicting).unwrap();
        assert!(run.results[0]
            .error
            .as_deref()
            .unwrap()
            .contains("gold mentions were also requested"));
        assert!(run.results[0].provenance.policy_cohort_key.is_none());
        #[cfg(not(feature = "onnx-local"))]
        {
            let mut predicted_mentions = config();
            predicted_mentions.coref_use_gold_mentions = false;
            let report = evaluator.evaluate_all(predicted_mentions).unwrap();
            assert_eq!(report.results.len(), 1);
            assert!(report.results[0]
                .error
                .as_deref()
                .unwrap()
                .contains("FCoref requires 'onnx'"));
        }

        let mut config = config();
        config.custom_coref_resolver = Some(std::sync::Arc::from(
            crate::eval::backend_factory::create_coref_resolver("simple").unwrap(),
        ));
        let report = evaluator.evaluate_all(config).unwrap();
        assert_eq!(report.results.len(), 1);
        assert!(report.results[0].success, "{:?}", report.results[0].error);
        assert_eq!(report.results[0].metrics["num_docs"], 1.0);
    }

    #[test]
    fn cached_only_coref_does_not_refresh_a_missing_cache_entry() {
        let cache = tempfile::tempdir().expect("temporary cache directory");
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).expect("TaskEvaluator");
        let config = TaskEvalConfig {
            require_cached: true,
            ..Default::default()
        };

        let error = evaluator
            .evaluate_coref_task(
                Task::IntraDocCoref,
                "coref_resolver",
                &empty_dataset(DatasetId::GAP),
                &config,
            )
            .expect_err("cached-only coreference must not refresh the cache");

        assert!(error.to_string().contains("GAP"));
        assert!(error
            .to_string()
            .contains("cached-only evaluation forbids downloading"));
    }

    #[test]
    fn cached_only_relation_does_not_refresh_a_missing_cache_entry() {
        let cache = tempfile::tempdir().expect("temporary cache directory");
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).expect("TaskEvaluator");
        let config = TaskEvalConfig {
            require_cached: true,
            ..Default::default()
        };
        let model = anno::AnyModel::new("no-op", "test model", vec![], |_, _| Ok(vec![]));

        let error = evaluator
            .evaluate_relation_task(
                "no-op",
                &model,
                &empty_dataset(DatasetId::CrossREAI),
                &config,
            )
            .expect_err("cached-only relation evaluation must not refresh the cache");

        assert!(error.to_string().contains("CrossRE"));
        assert!(error
            .to_string()
            .contains("cached-only evaluation forbids downloading"));
    }

    #[test]
    fn relation_predictions_must_match_in_their_own_document() {
        let cache = tempfile::tempdir().unwrap();
        let docs = serde_json::json!([
            {"tokens":"AB","entities":[{"type":"PER","start":0,"end":1,"span":"A"},{"type":"PER","start":1,"end":2,"span":"B"}],"relations":[{"type":"RELATED","head":0,"tail":1}]},
            {"tokens":"CD","entities":[],"relations":[]}
        ]);
        std::fs::write(
            cache.path().join(DatasetId::CHisIEC.cache_filename()),
            docs.to_string(),
        )
        .unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        let cfg = TaskEvalConfig {
            require_cached: true,
            ..Default::default()
        };
        for (emit_on, expected_f1) in [("AB", 1.0), ("CD", 0.0)] {
            let model = anno::AnyModel::new("probe", "probe", vec![], move |text, _| {
                if text != emit_on {
                    return Ok(vec![]);
                }
                Ok(vec![
                    anno::Entity::new(&text[0..1], anno::EntityType::Person, 0, 1, 1.0),
                    anno::Entity::new(&text[1..2], anno::EntityType::Person, 1, 2, 1.0),
                ])
            });
            let r = evaluator
                .evaluate_relation_task("probe", &model, &empty_dataset(DatasetId::CHisIEC), &cfg)
                .unwrap();
            assert_eq!(r.metrics["strict_f1"], expected_f1);
            assert_eq!(r.metrics["boundary_f1"], expected_f1);
            assert_eq!(r.document_count, 2);
            assert_eq!(r.gold_relation_count, 1);
            assert_eq!(r.metrics["num_predicted_relations"], 1.0);
        }
    }

    #[test]
    fn relation_evaluation_caps_actual_documents_and_reports_that_count() {
        let cache = tempfile::tempdir().expect("temporary cache directory");
        let fixture = r#"[
            {"tokens":"甲乙丙","entities":[
                {"type":"PER","start":0,"end":1,"span":"甲"},
                {"type":"PER","start":1,"end":2,"span":"乙"},
                {"type":"LOC","start":2,"end":3,"span":"丙"}
            ],"relations":[{"type":"r1","head":0,"tail":1}]},
            {"tokens":"丁戊己","entities":[
                {"type":"PER","start":0,"end":1,"span":"丁"},
                {"type":"PER","start":1,"end":2,"span":"戊"},
                {"type":"LOC","start":2,"end":3,"span":"己"}
            ],"relations":[{"type":"r2","head":0,"tail":1},{"type":"r3","head":1,"tail":2}]},
            {"tokens":"庚辛壬","entities":[
                {"type":"PER","start":0,"end":1,"span":"庚"},
                {"type":"PER","start":1,"end":2,"span":"辛"},
                {"type":"LOC","start":2,"end":3,"span":"壬"}
            ],"relations":[{"type":"r4","head":0,"tail":2},{"type":"r5","head":1,"tail":2},{"type":"r6","head":2,"tail":0}]}
        ]"#;
        std::fs::write(
            cache.path().join(DatasetId::CHisIEC.cache_filename()),
            fixture,
        )
        .expect("write cached relation fixture");

        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).expect("TaskEvaluator");
        let config = TaskEvalConfig {
            max_examples: Some(2),
            seed: Some(73),
            require_cached: true,
            ..Default::default()
        };
        let loaded = evaluator
            .loader
            .load_relation(DatasetId::CHisIEC)
            .expect("load relation fixture");
        let expected = TaskEvaluator::sample_documents(loaded, &config);
        let expected_texts: Vec<_> = expected.iter().map(|doc| doc.text.clone()).collect();
        let expected_gold = expected
            .iter()
            .map(|doc| doc.relations.len())
            .sum::<usize>();
        assert_eq!(expected.len(), 2);
        assert_eq!(
            expected_texts,
            TaskEvaluator::sample_documents(
                evaluator
                    .loader
                    .load_relation(DatasetId::CHisIEC)
                    .expect("reload relation fixture"),
                &config,
            )
            .iter()
            .map(|doc| doc.text.clone())
            .collect::<Vec<_>>(),
            "the same seed must select the same relation documents for every backend"
        );

        let model = anno::AnyModel::new("no-op", "test model", vec![], |_, _| Ok(vec![]));
        let receipt = evaluator
            .evaluate_relation_task("no-op", &model, &empty_dataset(DatasetId::CHisIEC), &config)
            .expect("evaluate capped relation fixture");
        assert_eq!(receipt.document_count, expected.len());
        assert_eq!(receipt.metrics["gold_label_prompt_docs"], 0.0);
        assert_eq!(
            receipt.metrics["predicted_endpoint_docs"],
            expected.len() as f64
        );
        assert_eq!(
            receipt.metrics["predicted_endpoint_gold_relations"],
            expected_gold as f64
        );
        assert_eq!(receipt.metrics["predicted_endpoint_strict_f1"], 0.0);
        assert!(!receipt.metrics.contains_key("gold_endpoint_strict_f1"));
        assert_eq!(
            receipt.metrics.get("num_docs").copied(),
            Some(expected.len() as f64)
        );
        assert_eq!(
            receipt.metrics.get("num_gold_relations").copied(),
            Some(expected_gold as f64)
        );
        assert!(
            !receipt.metrics.contains_key("num_sentences"),
            "relation evaluation must not report the unrelated NER-style sentence sample"
        );

        let empty_cap = TaskEvalConfig {
            max_examples: Some(0),
            ..config
        };
        let receipt = evaluator
            .evaluate_relation_task(
                "no-op",
                &model,
                &empty_dataset(DatasetId::CHisIEC),
                &empty_cap,
            )
            .expect("evaluate explicit empty relation cap");
        assert_eq!(receipt.document_count, 0);
        assert_eq!(receipt.metrics.get("num_docs").copied(), Some(0.0));
        assert_eq!(
            receipt.metrics.get("num_gold_relations").copied(),
            Some(0.0)
        );
    }

    #[test]
    fn fixed_relation_schema_is_independent_of_document_gold() {
        let schema = RelationSchema {
            entity_types: vec!["car".into(), "person".into()],
            relation_types: vec!["owns".into()],
        };
        let policy = RelationPromptPolicy::Fixed(schema.clone());
        assert_eq!(policy.labels(&[]), (vec!["car", "person"], vec!["owns"]));
        let gold = crate::eval::relation::RelationGold::new(
            (0, 1),
            "PER",
            "A",
            (2, 3),
            "ORG",
            "B",
            "hired",
        );
        assert_eq!(
            policy.labels(std::slice::from_ref(&gold)),
            policy.labels(&[])
        );
        assert_eq!(
            RelationPromptPolicy::DocumentGold.labels(&[gold]),
            (vec!["ORG", "PER"], vec!["hired"])
        );
        assert!(RelationSchema {
            entity_types: vec![],
            ..schema.clone()
        }
        .validate()
        .is_err());
        assert!(RelationSchema {
            relation_types: vec!["a".into(), "a".into()],
            ..schema.clone()
        }
        .validate()
        .is_err());

        let cache = tempfile::tempdir().unwrap();
        let input = r#"[{"tokens":"甲乙","entities":[{"type":"PER","start":0,"end":1,"span":"甲"},{"type":"ORG","start":1,"end":2,"span":"乙"}],"relations":[{"type":"unknown","head":0,"tail":1}]}]"#;
        std::fs::write(
            cache.path().join(DatasetId::CHisIEC.cache_filename()),
            input,
        )
        .unwrap();
        let eval = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        let config = || TaskEvalConfig {
            tasks: vec![Task::RelationExtraction],
            datasets: vec![DatasetId::CHisIEC],
            backends: vec!["tplinker".into()],
            require_cached: true,
            ..Default::default()
        };
        let fixed = eval
            .evaluate_all(TaskEvalConfig {
                relation_schema: Some(schema),
                ..config()
            })
            .unwrap();
        let oracle = eval.evaluate_all(config()).unwrap();
        let (f, o) = (&fixed.results[0], &oracle.results[0]);
        assert!(f.success && o.success, "{:?} {:?}", f.error, o.error);
        assert_eq!(f.metrics["fixed_label_prompt_docs"], 1.0);
        assert_eq!(f.metrics["gold_label_prompt_docs"], 0.0);
        assert_eq!(f.metrics["gold_relations_outside_fixed_schema"], 1.0);
        assert_eq!(f.metrics["num_gold_relations"], 1.0);
        assert_eq!(o.metrics["gold_label_prompt_docs"], 1.0);
        assert_eq!(o.metrics["fixed_label_prompt_docs"], 0.0);
        assert_eq!(f.provenance.evaluated_sample, o.provenance.evaluated_sample);
        assert_ne!(
            f.provenance.policy_cohort_key,
            o.provenance.policy_cohort_key
        );
        assert!(matches!(
            f.provenance.runtime.relation_prompt,
            Some(RelationPromptPolicy::Fixed(_))
        ));
    }

    #[test]
    fn empty_relation_document_has_counts_without_endpoint_f1() {
        let cache = tempfile::tempdir().unwrap();
        let input = r#"[{"tokens":"甲乙","entities":[],"relations":[]}]"#;
        std::fs::write(
            cache.path().join(DatasetId::CHisIEC.cache_filename()),
            input,
        )
        .unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        let model = anno::AnyModel::new("no-op", "test model", vec![], |_, _| Ok(vec![]));
        let receipt = evaluator
            .evaluate_relation_task(
                "no-op",
                &model,
                &empty_dataset(DatasetId::CHisIEC),
                &TaskEvalConfig::default(),
            )
            .unwrap();
        assert_eq!(receipt.metrics["strict_f1"], 1.0);
        assert_eq!(receipt.metrics["predicted_endpoint_docs"], 1.0);
        assert_eq!(receipt.metrics["predicted_endpoint_gold_relations"], 0.0);
        assert_eq!(
            receipt.metrics["predicted_endpoint_predicted_relations"],
            0.0
        );
        assert_eq!(receipt.metrics["predicted_endpoint_strict_matches"], 0.0);
        assert!(!receipt.metrics.contains_key("predicted_endpoint_strict_f1"));
        assert!(!receipt
            .metrics
            .contains_key("predicted_endpoint_boundary_f1"));
    }

    #[test]
    fn test_type_mapping_domain_specific() {
        // Test domain-specific type mappings (MIT Movie, MIT Restaurant, etc.)
        use super::TaskEvaluator;

        // MIT Movie types should map Actor/Director → person
        let mit_movie_types = vec!["Actor", "Director", "Character"];
        let mapped = TaskEvaluator::map_dataset_labels_to_model(&mit_movie_types, "stacked");
        assert!(
            mapped.iter().any(|t| t == "person"),
            "MIT Movie Actor/Director should map to person"
        );

        // MIT Restaurant types should map Restaurant_Name → organization
        let mit_restaurant_types = vec!["Restaurant_Name", "Cuisine", "Dish"];
        let mapped = TaskEvaluator::map_dataset_labels_to_model(&mit_restaurant_types, "stacked");
        assert!(
            mapped.iter().any(|t| t == "organization"),
            "MIT Restaurant Restaurant_Name should map to organization"
        );

        // Biomedical types should map Disease → disease
        let bio_types = vec!["Disease", "Chemical", "Disorder"];
        let mapped = TaskEvaluator::map_dataset_labels_to_model(&bio_types, "stacked");
        assert!(
            mapped.iter().any(|t| t == "disease"),
            "Biomedical Disease should map to disease"
        );
        assert!(
            mapped.iter().any(|t| t == "chemical"),
            "Biomedical Chemical should map to chemical"
        );
    }

    #[test]
    fn test_classical_backend_dataset_compatibility_gate() {
        // Classical backends are CoNLL-style: they should be compatible with PER/LOC/ORG/MISC
        // datasets, but excluded from datasets with different type inventories (e.g. WNUT-17).
        assert!(TaskEvaluator::is_backend_compatible(
            "crf",
            DatasetId::CoNLL2003Sample
        ));
        assert!(TaskEvaluator::is_backend_compatible(
            "hmm",
            DatasetId::CoNLL2003Sample
        ));
        assert!(TaskEvaluator::is_backend_compatible(
            "heuristic_crf",
            DatasetId::CoNLL2003Sample
        ));

        assert!(!TaskEvaluator::is_backend_compatible(
            "crf",
            DatasetId::Wnut17
        ));
        assert!(!TaskEvaluator::is_backend_compatible(
            "hmm",
            DatasetId::Wnut17
        ));
        assert!(!TaskEvaluator::is_backend_compatible(
            "heuristic_crf",
            DatasetId::Wnut17
        ));
    }

    #[test]
    fn vira_rejects_the_span_graph_before_loading_the_dataset() {
        let cache = tempfile::tempdir().unwrap();
        let evaluator = TaskEvaluator::with_cache_dir(cache.path()).unwrap();
        let report = evaluator
            .evaluate_all(TaskEvalConfig {
                tasks: vec![Task::SpeechActClassification],
                datasets: vec![DatasetId::ViraDialogActsLive],
                backends: vec!["gliner_multitask".into()],
                require_cached: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            (
                report.summary.skipped,
                report.summary.failed,
                report.summary.successful
            ),
            (1, 0, 0)
        );
        let result = &report.results[0];
        assert_eq!(
            result.skip_reason(),
            Some(EvalSkipReason::CapabilityUnavailable)
        );
        assert_eq!(result.num_examples, 0);
        assert!(result.metrics.is_empty() && result.provenance.dataset.content_sha256.is_none());
        assert!(result
            .error
            .as_ref()
            .unwrap()
            .contains("no evaluator for speech-act-classification"));
    }

    #[test]
    fn test_gliner_multitask_capabilities() {
        let tasks = crate::eval::task_mapping::backend_tasks("gliner_multitask");
        assert!(tasks.contains(&Task::NER));
        assert!(tasks.contains(&Task::RelationExtraction));
        assert!(!tasks.contains(&Task::TextClassification));
    }

    #[test]
    fn ner_metrics_do_not_match_across_sentences_and_fail_on_inference_errors() {
        use crate::eval::loader::{
            AnnotatedSentence, AnnotatedToken, DataSource, DatasetMetadata, LoadedDataset,
        };
        let ds = LoadedDataset {
            id: DatasetId::CoNLL2003Sample,
            sentences: [("Anna", "B-PER"), ("rain", "O")]
                .into_iter()
                .map(|(text, tag)| {
                    AnnotatedSentence::from_tokens(
                        DatasetId::CoNLL2003Sample,
                        vec![AnnotatedToken {
                            text: text.into(),
                            ner_tag: tag.into(),
                        }],
                    )
                })
                .collect(),
            loaded_at: "test".into(),
            source_url: "fixture".into(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        };
        let mut corpus = ds.clone();
        corpus.sentences = (0..10)
            .map(|i| ds.sentences[usize::from(i != 0)].clone())
            .collect();
        let mut config = TaskEvalConfig {
            max_examples: Some(4),
            ..Default::default()
        };
        let (sample, count) = TaskEvaluator::sample_dataset_for_task(Task::NER, &corpus, &config);
        assert_eq!(count, 4);
        assert_eq!(sample.sentences.len(), 4);
        assert_eq!(
            sample
                .sentences
                .iter()
                .filter(|sentence| sentence.entities().is_empty())
                .count(),
            3
        );
        config.max_examples = Some(0);
        assert!(
            TaskEvaluator::sample_dataset_for_task(Task::NER, &corpus, &config)
                .0
                .sentences
                .is_empty()
        );

        let model = anno::AnyModel::new(
            "wrong-sentence",
            "false positive on negative sentence",
            vec![anno::EntityType::Person],
            |text, _| {
                Ok(if text == "rain" {
                    vec![anno::Entity::new(text, anno::EntityType::Person, 0, 4, 1.0)]
                } else {
                    vec![]
                })
            },
        );
        let eval = TaskEvaluator::new().unwrap();
        let metrics = eval
            .evaluate_ner_task(
                "wrong-sentence",
                Some(&model),
                ds.id,
                &ds,
                &TaskEvalConfig::default(),
            )
            .unwrap();
        assert_eq!(metrics.metrics["f1"], 0.0);
        assert_eq!(metrics.metrics["precision"], 0.0);
        assert_eq!(metrics.metrics["recall"], 0.0);
        let broken = anno::AnyModel::new("broken", "inference failure", vec![], |_, _| {
            Err(anno::Error::Inference("fixture failure".into()))
        });
        let error = eval
            .evaluate_ner_task(
                "broken",
                Some(&broken),
                ds.id,
                &ds,
                &TaskEvalConfig::default(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("sentence 1"));
        assert!(error.to_string().contains("fixture failure"));
    }

    #[test]
    fn test_event_extraction_can_be_scored_like_ner() {
        use crate::eval::loader::{
            AnnotatedSentence, AnnotatedToken, DataSource, DatasetMetadata, LoadedDataset,
        };
        use anno::{AnyModel, Entity, EntityType};

        // One example with an "event type" label encoded as BIO, like the loader parsers do.
        let ds = LoadedDataset {
            id: DatasetId::MAVEN,
            sentences: vec![AnnotatedSentence::from_tokens(
                DatasetId::MAVEN,
                vec![AnnotatedToken {
                    text: "boom".to_string(),
                    ner_tag: "B-EventType".to_string(),
                }],
            )],
            loaded_at: "now".to_string(),
            source_url: "test".to_string(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        };

        // A trivial backend that predicts exactly that span/type.
        let ty = EntityType::from_label("EventType");
        let m = AnyModel::new(
            "event-dummy",
            "dummy event trigger extractor",
            vec![ty.clone()],
            move |_text, _lang| Ok(vec![Entity::new("boom", ty.clone(), 0, 4, 1.0)]),
        );

        let eval = TaskEvaluator::new().expect("TaskEvaluator::new");
        let metrics = eval
            .evaluate_ner_task(
                "event-dummy",
                Some(&m),
                DatasetId::MAVEN,
                &ds,
                &TaskEvalConfig::default(),
            )
            .expect("evaluate_ner_task");

        assert!(metrics.metrics.get("f1").copied().unwrap_or(0.0) >= 0.99);
    }

    #[test]
    fn ner_receipt_keeps_all_output_score_and_names_closed_label_diagnostic() {
        use crate::eval::loader::{
            AnnotatedSentence, AnnotatedToken, DataSource, DatasetMetadata, LoadedDataset,
        };
        use anno::{AnyModel, Entity, EntityType};

        let dataset = LoadedDataset {
            id: DatasetId::CoNLL2003Sample,
            sentences: vec![AnnotatedSentence::from_tokens(
                DatasetId::CoNLL2003Sample,
                vec![
                    AnnotatedToken {
                        text: "Alice".into(),
                        ner_tag: "B-PER".into(),
                    },
                    AnnotatedToken {
                        text: "2024".into(),
                        ner_tag: "O".into(),
                    },
                ],
            )],
            loaded_at: "test".to_string(),
            source_url: "fixture".to_string(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        };
        let model = AnyModel::new("broader-output", "fixture", vec![], |_, _| {
            Ok(vec![
                Entity::new("Alice", EntityType::Person, 0, 5, 1.0),
                Entity::new("2024", EntityType::Date, 6, 10, 1.0),
            ])
        });

        let receipt = TaskEvaluator::new()
            .unwrap()
            .evaluate_ner_task(
                "broader-output",
                Some(&model),
                DatasetId::CoNLL2003Sample,
                &dataset,
                &TaskEvalConfig::default(),
            )
            .unwrap();

        assert_eq!(receipt.metrics["predictions_outside_dataset_labels"], 1.0);
        assert!(receipt.metrics["f1"] < receipt.metrics["dataset_label_closed_f1"]);
        assert_eq!(
            receipt.label_policy.primary_policy,
            "strict span-and-type micro score over all emitted entities; no label filtering"
        );
    }

    #[test]
    fn provenance_records_evaluator_supplied_zero_shot_threshold_only() {
        assert!(matches!(
            TaskEvaluator::ner_inference_provenance(Task::NER, "gliner_onnx").threshold,
            InferenceSettingProvenance::Known { value } if value == serde_json::json!(0.5)
        ));
        assert!(matches!(
            TaskEvaluator::ner_inference_provenance(Task::NER, "bert_onnx").threshold,
            InferenceSettingProvenance::Unknown { .. }
        ));
        assert!(matches!(
            TaskEvaluator::ner_inference_provenance(
                Task::SpeechActClassification,
                "gliner2_fastino"
            )
            .threshold,
            InferenceSettingProvenance::Unknown { .. }
        ));
    }

    #[test]
    fn optional_checkpoint_routes_preserve_schemas_and_thresholds() {
        for (backend, threshold) in [
            ("otter-cross", 0.5),
            ("otter-bi", 0.2),
            ("glinerel-72m", 0.5),
            ("gliner2-pii", 0.5),
        ] {
            let canonical = backend.replace('-', "_");
            assert!(get_task_backends(Task::NER).contains(&canonical.as_str()));
            assert_eq!(
                TaskEvaluator::map_dataset_labels_to_model(&["Actor", "Director"], &canonical),
                ["Actor", "Director"]
            );
            assert!(
                matches!(TaskEvaluator::ner_inference_provenance(Task::NER, &canonical).threshold,
                InferenceSettingProvenance::Known { value } if value == serde_json::json!(threshold))
            );
        }
        for backend in ["kniv", "glinerel-72m"] {
            let canonical = canonical_task_backend_name(Task::RelationExtraction, backend);
            assert!(get_task_backends(Task::RelationExtraction).contains(&canonical));
        }
    }

    #[test]
    #[ignore = "requires the pinned Otter Bi snapshot and Python runtime"]
    fn pinned_otter_evaluator_uses_dataset_schema() {
        use crate::eval::loader::{
            AnnotatedSentence, AnnotatedToken, DataSource, DatasetMetadata, LoadedDataset,
        };
        let id = DatasetId::MitMovie;
        let fixture = LoadedDataset {
            id,
            sentences: vec![AnnotatedSentence::from_tokens(
                id,
                [
                    ("movies", "O"),
                    ("directed", "O"),
                    ("by", "O"),
                    ("Steven", "B-Director"),
                    ("Spielberg", "I-Director"),
                ]
                .into_iter()
                .map(|(text, tag)| AnnotatedToken {
                    text: text.into(),
                    ner_tag: tag.into(),
                })
                .collect(),
            )],
            loaded_at: "test".into(),
            source_url: "fixture".into(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        };
        let canonical = canonical_task_backend_name(Task::NER, "otter-bi");
        let receipt = TaskEvaluator::new()
            .unwrap()
            .try_evaluate_backend(
                Task::NER,
                id,
                canonical,
                &fixture,
                &TaskEvalConfig::default(),
            )
            .unwrap();
        assert_eq!(receipt.configured_labels.unwrap(), id.entity_types());
        assert!(receipt.metrics["num_predicted"] >= 1.0);
        assert_eq!(receipt.metrics["recall"], 1.0);
    }

    #[test]
    fn failed_result_does_not_claim_sequential_scheduling() {
        use crate::eval::loader::{DataSource, DatasetMetadata, LoadedDataset};

        let dataset = LoadedDataset {
            id: DatasetId::CoNLL2003Sample,
            sentences: vec![],
            loaded_at: "test".to_string(),
            source_url: "fixture".to_string(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        };
        let result = TaskEvaluator::new()
            .expect("TaskEvaluator::new")
            .evaluate_backend_on_loaded(
                Task::NER,
                DatasetId::CoNLL2003Sample,
                "not-a-backend",
                &dataset,
                0,
                &TaskEvalConfig::default(),
            );

        assert!(!result.success);
        assert!(matches!(
            result.provenance.runtime.scheduling,
            EvaluationScheduling::Unknown { .. }
        ));
        assert!(!result.provenance.build.package_version.is_empty());
    }

    #[test]
    fn legacy_result_without_provenance_does_not_claim_current_build() {
        let mut json = serde_json::to_value(make_test_result(true, None, Some(0.5)))
            .expect("serialize current result");
        json.as_object_mut()
            .expect("result JSON object")
            .remove("provenance");

        let legacy: TaskEvalResult =
            serde_json::from_value(json).expect("deserialize legacy result");
        assert_eq!(legacy.provenance.schema_version, 0);
        assert_eq!(legacy.provenance.build.package_version, "unknown");
        assert!(legacy.provenance.build.source_revision.is_none());
        assert!(legacy.provenance.build.enabled_features.is_empty());
        assert!(matches!(
            legacy.provenance.runtime.scheduling,
            EvaluationScheduling::Unknown { .. }
        ));
    }

    #[test]
    fn stratified_metrics_group_normalized_custom_type_labels_together() {
        use crate::eval::loader::{
            AnnotatedSentence, AnnotatedToken, DataSource, DatasetMetadata, LoadedDataset,
        };
        use anno::EntityCategory;

        let scores = vec![(
            vec![Entity::new(
                "Asian",
                EntityType::custom("MISC", EntityCategory::Misc),
                0,
                5,
                1.0,
            )],
            vec![Entity::new(
                "Asian",
                EntityType::custom("misc", EntityCategory::Misc),
                0,
                5,
                1.0,
            )],
            "Asian".to_string(),
        )];
        let dataset = LoadedDataset {
            id: DatasetId::CoNLL2003Sample,
            sentences: vec![AnnotatedSentence::from_tokens(
                DatasetId::CoNLL2003Sample,
                vec![AnnotatedToken {
                    text: "Asian".into(),
                    ner_tag: "B-MISC".into(),
                }],
            )],
            loaded_at: "test".to_string(),
            source_url: "fixture".to_string(),
            data_source: DataSource::Embedded,
            temporal_metadata: None,
            metadata: DatasetMetadata::default(),
        };

        let stratified = TaskEvaluator::new()
            .unwrap()
            .compute_stratified_metrics_from_scores(&dataset, &HashMap::new(), Some(&scores))
            .unwrap();

        assert_eq!(stratified.by_entity_type.len(), 1);
        assert_eq!(stratified.by_entity_type["MISC"].mean, 1.0);
        // Gold labels and a global score do not establish per-type performance.
        assert!(TaskEvaluator::new()
            .unwrap()
            .compute_stratified_metrics(&dataset, &HashMap::from([("f1".into(), 0.8)]))
            .is_none());
    }

    // =========================================================================
    // MetricWithCI Tests
    // =========================================================================

    #[test]
    fn confidence_intervals_bootstrap_pooled_strict_counts() {
        use anno::EntityType;

        let good_sentence: Vec<_> = (0..100)
            .map(|index| {
                let start = index * 2;
                Entity::new(
                    format!("e{index}"),
                    EntityType::Person,
                    start,
                    start + 1,
                    1.0,
                )
            })
            .collect();
        let mut scores = Vec::new();
        for _ in 0..99 {
            scores.push((good_sentence.clone(), good_sentence.clone(), String::new()));
        }
        scores.push((
            vec![Entity::new("miss", EntityType::Person, 0, 1, 1.0)],
            Vec::new(),
            String::new(),
        ));

        let evaluator = TaskEvaluator::new().unwrap();
        let ci = evaluator
            .compute_confidence_intervals_from_scores(&scores)
            .unwrap();
        let repeated_ci = evaluator
            .compute_confidence_intervals_from_scores(&scores)
            .unwrap();

        // The aggregate has 9,900 correct matches out of 9,901 gold entities,
        // while the arithmetic mean of sentence F1 values is only 0.99. A pooled
        // sentence bootstrap must therefore remain near the aggregate metric.
        assert!(ci.f1_ci.0 > 0.995, "pooled CI was {:?}", ci.f1_ci);
        assert_eq!(ci.f1_ci, repeated_ci.f1_ci);
    }

    #[test]
    fn aggregate_only_metrics_do_not_report_confidence_intervals() {
        assert!(TaskEvaluator::new()
            .unwrap()
            .compute_confidence_intervals_from_scores(&[])
            .is_none());
    }

    #[test]
    fn test_metric_with_ci_structure() {
        let metric = MetricWithCI {
            mean: 0.8,
            std_dev: 0.05,
            ci_95: (0.75, 0.85),
            n: 10,
        };

        assert!((metric.mean - 0.8).abs() < 0.001);
        assert_eq!(metric.n, 10);
        assert!(metric.ci_95.0 < metric.mean);
        assert!(metric.ci_95.1 > metric.mean);
    }

    #[test]
    fn test_metric_with_ci_serialization() {
        let metric = MetricWithCI {
            mean: 0.75,
            std_dev: 0.1,
            ci_95: (0.65, 0.85),
            n: 50,
        };

        // Should serialize/deserialize correctly
        let json = serde_json::to_string(&metric).unwrap();
        let parsed: MetricWithCI = serde_json::from_str(&json).unwrap();

        assert!((parsed.mean - 0.75).abs() < 0.001);
        assert_eq!(parsed.n, 50);
    }

    // =========================================================================
    // StratifiedMetrics Tests
    // =========================================================================

    #[test]
    fn test_stratified_metrics_default() {
        let strat = StratifiedMetrics {
            by_entity_type: HashMap::new(),
            by_temporal_stratum: None,
            by_surface_form: None,
            by_mention_char: None,
        };

        assert!(strat.by_entity_type.is_empty());
        assert!(strat.by_temporal_stratum.is_none());
    }

    #[test]
    fn test_stratified_metrics_with_types() {
        let mut by_type = HashMap::new();
        by_type.insert(
            "person".to_string(),
            MetricWithCI {
                mean: 0.87,
                std_dev: 0.03,
                ci_95: (0.84, 0.90),
                n: 100,
            },
        );
        by_type.insert(
            "location".to_string(),
            MetricWithCI {
                mean: 0.78,
                std_dev: 0.05,
                ci_95: (0.73, 0.83),
                n: 80,
            },
        );

        let strat = StratifiedMetrics {
            by_entity_type: by_type,
            by_temporal_stratum: None,
            by_surface_form: None,
            by_mention_char: None,
        };

        assert_eq!(strat.by_entity_type.len(), 2);
        assert!(strat.by_entity_type.contains_key("person"));
        assert!(strat.by_entity_type.contains_key("location"));
    }

    // =========================================================================
    // TaskEvalResult Tests
    // =========================================================================

    fn make_test_result(success: bool, error: Option<&str>, f1: Option<f64>) -> TaskEvalResult {
        let mut metrics = HashMap::new();
        if let Some(f1_val) = f1 {
            metrics.insert("f1".to_string(), f1_val);
            metrics.insert("precision".to_string(), 0.8);
            metrics.insert("recall".to_string(), 0.75);
        }

        TaskEvalResult {
            task: Task::NER,
            dataset: DatasetId::WikiGold,
            backend: "stacked".to_string(),
            backend_display: Some("stacked(regex+heuristic)".to_string()),
            seed: 42,
            success,
            error: error.map(|s| s.to_string()),
            metrics,
            num_examples: 100,
            duration_ms: Some(500.0),
            label_shift: None,
            robustness: None,
            stratified: None,
            confidence_intervals: None,
            kb_version: None,
            provenance: EvalRunProvenance::default(),
        }
    }

    #[test]
    fn test_task_eval_result_success() {
        let result = make_test_result(true, None, Some(0.85));

        assert!(result.success);
        assert!(result.error.is_none());
        assert!(result.metrics.contains_key("f1"));
        assert!((result.metrics["f1"] - 0.85).abs() < 0.001);
    }

    #[test]
    fn test_task_eval_result_failure() {
        let result = make_test_result(false, Some("Model failed to load"), None);

        assert!(!result.success);
        assert!(result.error.is_some());
        assert_eq!(result.error.as_ref().unwrap(), "Model failed to load");
    }

    #[test]
    fn test_task_eval_result_is_skipped() {
        let mut row = make_test_result(
            false,
            Some("Inference failed: dependency requires 'onnx'"),
            None,
        );
        assert!(
            !row.is_skipped(),
            "a failed inference must count as a failure"
        );
        row.provenance.runtime.scheduling = EvaluationScheduling::NotRun {
            reason: EvalSkipReason::CapabilityUnavailable.code().into(),
        };
        row.error = Some("operator disabled".into());
        let decoded: TaskEvalResult =
            serde_json::from_value(serde_json::to_value(&row).unwrap()).unwrap();
        assert!(decoded.is_skipped());

        let mut legacy = serde_json::to_value(&row).unwrap();
        legacy["provenance"]["schema_version"] = 1.into();
        legacy["provenance"]["runtime"]["scheduling"] =
            serde_json::json!({"strategy":"unknown","reason":"legacy"});
        legacy["error"] = "Feature not available".into();
        let decoded: TaskEvalResult = serde_json::from_value(legacy).unwrap();
        assert!(decoded.is_skipped());
    }

    #[test]
    fn historical_receipts_keep_skip_reasons_and_scoring_denominators() {
        let fixtures = [
            include_str!("../../fixtures/receipt-compat/v0.json"),
            include_str!("../../fixtures/receipt-compat/v1.json"),
            include_str!("../../fixtures/receipt-compat/v2.json"),
        ];
        #[derive(Deserialize)]
        struct Case {
            name: String,
            version: usize,
            outcome: String,
            scored: Option<bool>,
            replace: HashMap<String, serde_json::Value>,
        }
        let cases: Vec<Case> =
            serde_json::from_str(include_str!("../../fixtures/receipt-compat/cases.json")).unwrap();
        let mut results = Vec::new();
        for case in cases {
            let mut raw: serde_json::Value = serde_json::from_str(fixtures[case.version]).unwrap();
            for (pointer, value) in case.replace {
                *raw.pointer_mut(&pointer).unwrap() = value;
            }
            let row: TaskEvalResult = serde_json::from_value(raw).unwrap();
            let outcome = match (row.success, row.skip_reason()) {
                (true, _) => "success",
                (false, Some(reason)) => reason.code(),
                (false, None) => "failed",
            };
            assert_eq!(outcome, case.outcome, "{}", case.name);
            assert_eq!(
                row.is_skipped(),
                row.skip_reason().is_some(),
                "{}",
                case.name
            );
            assert_eq!(
                row.measured_primary_f1().is_some(),
                case.scored.unwrap_or(case.outcome == "success"),
                "{}",
                case.name
            );
            results.push(row);
        }
        let report = ComprehensiveEvalResults {
            results,
            summary: EvalSummary {
                total_combinations: 14,
                successful: 5,
                failed: 3,
                skipped: 6,
                tasks: vec![Task::NER],
                datasets: vec![DatasetId::WikiGold],
                backends: vec!["heuristic".into(), "stacked".into()],
            },
        }
        .to_markdown();
        assert!(report.contains("| heuristic | 5 | 4 | 2 | 29.2 | 4 |"));
        assert!(report.contains("| stacked | 0 | 2 | 1 | - | 0 |"));
        assert!(report.contains("| WikiGold | heuristic | 0.0 | - | - | 20 |"));
        assert!(report.contains("| WikiGold | heuristic | - | - | - | 0 |"));
    }

    #[test]
    fn test_task_eval_result_not_skipped() {
        let not_skipped = TaskEvalResult {
            task: Task::NER,
            dataset: DatasetId::WikiGold,
            backend: "missing".to_string(),
            backend_display: None,
            seed: 42,
            success: false,
            error: Some("Connection timeout".to_string()),
            metrics: HashMap::new(),
            num_examples: 0,
            duration_ms: None,
            label_shift: None,
            robustness: None,
            stratified: None,
            confidence_intervals: None,
            kb_version: None,
            provenance: EvalRunProvenance::default(),
        };

        assert!(!not_skipped.is_skipped());
    }

    #[test]
    fn test_task_eval_result_primary_f1() {
        let result = make_test_result(true, None, Some(0.824));
        assert_eq!(result.primary_f1(), Some(0.824));
    }

    #[test]
    fn history_indexes_measured_task_scores_and_recovers_legacy_aliases() {
        let mut coref_ok = make_test_result(true, None, None);
        coref_ok.task = Task::IntraDocCoref;
        coref_ok.metrics.insert("conll_f1".into(), 0.9);
        let mut rel_ok = make_test_result(true, None, None);
        rel_ok.task = Task::RelationExtraction;
        rel_ok.metrics.insert("strict_f1".into(), 0.9);
        // Both the SQLite quality index and a rebuild from legacy JSONL must
        // preserve the coreference and relation evaluators' primary score.
        use crate::eval::history::{EvalHistory, EvalHistoryEntry};
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = EvalHistory::new(archive_dir.path().join("history.jsonl")).unwrap();
        for r in [&coref_ok, &rel_ok] {
            let mut legacy = EvalHistoryEntry::from(r);
            assert_eq!(legacy.f1, r.primary_f1());
            legacy.f1 = None;
            archive.append_entry(&legacy).unwrap();
        }
        assert!(archive
            .query_recent(&coref_ok.backend, 2)
            .unwrap()
            .iter()
            .all(|e| e.f1.is_none()));
        archive.rebuild_index().unwrap();
        for rows in [
            archive.load_all().unwrap(),
            archive.query_recent(&coref_ok.backend, 2).unwrap(),
        ] {
            assert_eq!(rows.len(), 2);
            assert!(rows.iter().all(|e| e.f1 == Some(0.9)));
        }
        rel_ok.success = false;
        assert!(EvalHistoryEntry::from(&rel_ok).f1.is_none());
    }

    #[test]
    fn test_task_eval_result_primary_f1_missing() {
        let result = make_test_result(false, Some("Error"), None);
        assert_eq!(result.primary_f1(), None);
    }

    // =========================================================================
    // Task Mapping Tests
    // =========================================================================

    #[test]
    fn test_all_tasks_have_datasets() {
        let mapping = TaskMapping::build();

        // Just check that the mapping was built successfully
        assert!(
            !mapping.task_to_datasets.is_empty(),
            "Task mapping should have some tasks"
        );

        // Check that NER task has datasets (core task that should always have datasets)
        let ner_code = Task::NER.code();
        let datasets = mapping.datasets_for_task(ner_code);
        assert!(
            datasets.is_some() && !datasets.unwrap().is_empty(),
            "NER task should have at least one dataset"
        );
    }

    #[test]
    fn test_get_task_datasets_ner() {
        let datasets = get_task_datasets(Task::NER);
        assert!(!datasets.is_empty(), "NER should have datasets");
    }

    #[test]
    fn test_get_task_backends_ner() {
        let backends = get_task_backends(Task::NER);
        assert!(!backends.is_empty(), "NER should have backends");
    }

    #[test]
    fn test_dataset_tasks_wikigold() {
        let tasks = dataset_tasks(DatasetId::WikiGold);
        assert!(
            tasks.contains(&Task::NER),
            "WikiGold should support NER task"
        );
    }

    // =========================================================================
    // Type Mapping Edge Cases
    // =========================================================================

    #[test]
    fn test_type_mapping_preserves_standard_types() {
        let standard_types = vec!["PER", "LOC", "ORG", "MISC"];
        let mapped = TaskEvaluator::map_dataset_labels_to_model(&standard_types, "stacked");

        // Standard types should be recognized
        assert!(
            mapped.iter().any(|t| t == "person" || t == "PER"),
            "PER should map to person or stay as PER"
        );
    }

    #[test]
    fn test_type_mapping_unknown_types() {
        let unknown_types = vec!["UNKNOWN_TYPE_XYZ"];
        let mapped = TaskEvaluator::map_dataset_labels_to_model(&unknown_types, "stacked");

        // Unknown types should be preserved or mapped to misc/other
        assert!(!mapped.is_empty());
    }

    #[test]
    fn test_type_mapping_empty_input() {
        let empty_types: Vec<&str> = vec![];
        let mapped = TaskEvaluator::map_dataset_labels_to_model(&empty_types, "stacked");

        assert!(mapped.is_empty());
    }

    #[test]
    fn test_type_mapping_case_insensitive() {
        // Test that mapping handles case variations
        let types1 = vec!["Person", "PERSON", "person"];
        let mapped1 = TaskEvaluator::map_dataset_labels_to_model(&types1, "stacked");

        // All should map to the same canonical form
        assert!(mapped1.iter().all(|t| t.to_lowercase() == "person"));
    }

    // =========================================================================
    // ComprehensiveEvalResults Tests
    // =========================================================================

    #[test]
    fn test_comprehensive_eval_results_average_f1() {
        let results = [
            make_test_result(true, None, Some(0.8)),
            make_test_result(true, None, Some(0.6)),
        ];

        // Compute average F1
        let avg_f1: f64 = results.iter().filter_map(|r| r.primary_f1()).sum::<f64>()
            / results.iter().filter(|r| r.primary_f1().is_some()).count() as f64;
        assert!((avg_f1 - 0.7).abs() < 0.001);
    }

    #[test]
    fn test_comprehensive_eval_results_mixed_success() {
        let results = [
            make_test_result(true, None, Some(0.824)),
            make_test_result(false, Some("Backend unavailable"), None),
        ];

        let success_count = results.iter().filter(|r| r.success).count();
        let failure_count = results.iter().filter(|r| !r.success).count();

        assert_eq!(success_count, 1);
        assert_eq!(failure_count, 1);
    }

    #[test]
    fn speech_classification_markdown_shows_successful_turns_and_metrics() {
        let mut result = make_test_result(true, None, Some(0.25));
        result.task = Task::SpeechActClassification;
        result.dataset = DatasetId::ViraDialogActsLive;
        result.backend = "gliner2_fastino".into();
        result.num_examples = 4;
        result.duration_ms = Some(10.0);
        result.metrics.extend([
            ("macro_f1".to_string(), 0.25),
            ("accuracy".to_string(), 0.5),
            ("abstained".to_string(), 1.0),
        ]);
        let report = ComprehensiveEvalResults {
            results: vec![result],
            summary: EvalSummary {
                total_combinations: 1,
                successful: 1,
                failed: 0,
                skipped: 0,
                tasks: vec![Task::SpeechActClassification],
                datasets: vec![DatasetId::ViraDialogActsLive],
                backends: vec!["gliner2_fastino".into()],
            },
        }
        .to_markdown();
        assert!(report.contains("| Macro F1 (%) | Accuracy (%) | Abstained | N |"));
        assert!(
            report.contains("| ViraDialogActsLive | gliner2_fastino | 25.0 | 50.0 | 1 | 4 | 10 |")
        );
    }

    #[test]
    fn markdown_discloses_operational_and_closed_label_scores_separately() {
        let mut result = make_test_result(true, None, Some(0.5));
        result.provenance.ner_label_policy = Some(NerLabelPolicyReport {
            primary_policy:
                "strict span-and-type micro score over all emitted entities; no label filtering"
                    .to_string(),
            dataset_label_space: vec!["person".to_string()],
            operational_gold_outside_dataset_labels: 0,
            operational_predictions_outside_dataset_labels: 3,
            dataset_label_closed_diagnostic: ClosedLabelDiagnostic {
                strict_precision: 1.0,
                strict_recall: 1.0,
                strict_f1: 1.0,
                gold_entities_scored: 1,
                predicted_entities_scored: 1,
            },
        });
        let report = ComprehensiveEvalResults {
            results: vec![result],
            summary: EvalSummary {
                total_combinations: 1,
                successful: 1,
                failed: 0,
                skipped: 0,
                tasks: vec![Task::NER],
                datasets: vec![DatasetId::WikiGold],
                backends: vec!["stacked".to_string()],
            },
        }
        .to_markdown();

        assert!(report
            .contains("Primary NER P/R/F1 uses strict span-and-type matching over every entity"));
        assert!(report.contains("Closed-label F1 (diagnostic)"));
        assert!(report.contains("| WikiGold | stacked | 3 | 0 | 100.0 |"));
    }

    #[test]
    fn test_eval_summary_structure() {
        let summary = EvalSummary {
            total_combinations: 100,
            successful: 85,
            failed: 10,
            skipped: 5,
            tasks: vec![Task::NER],
            datasets: vec![DatasetId::WikiGold],
            backends: vec!["stacked".to_string()],
        };

        assert_eq!(summary.total_combinations, 100);
        assert_eq!(summary.successful + summary.failed + summary.skipped, 100);
        assert!(!summary.tasks.is_empty());
        assert!(!summary.backends.is_empty());
    }

    #[test]
    fn relation_markdown_discloses_oracle_entity_documents() {
        let mut result = make_test_result(true, None, None);
        result.task = Task::RelationExtraction;
        result.metrics.insert("strict_f1".to_string(), 0.5);
        result.metrics.insert("boundary_f1".to_string(), 0.75);
        result.metrics.insert("oracle_docs_used".to_string(), 2.0);

        let report = ComprehensiveEvalResults {
            results: vec![result],
            summary: EvalSummary {
                total_combinations: 1,
                successful: 1,
                failed: 0,
                skipped: 0,
                tasks: vec![Task::RelationExtraction],
                datasets: vec![DatasetId::WikiGold],
                backends: vec!["stacked".to_string()],
            },
        }
        .to_markdown();

        assert!(report.contains("Gold-oracle docs"));
        assert!(report.contains("| WikiGold | stacked | 50.0 | 75.0 | 2 |"));
    }
}
