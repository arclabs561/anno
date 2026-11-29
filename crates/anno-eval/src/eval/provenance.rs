//! Truthful, per-result evaluation receipts.
//!
//! This module keeps benchmark provenance close to the evaluation surface without
//! adding a global telemetry registry. Fields are populated only from the active
//! loader, evaluator, and constructed backend; unavailable facts are explicit.

use crate::eval::backend_factory::{BackendConstructionReceipt, ModelArtifactFileReceipt};
use crate::eval::loader::{DatasetId, S3FallbackReason};
use crate::eval::task_mapping::Task;
use anno::EntityType;
use serde::{Deserialize, Serialize};

/// Render entity types under the canonical label mapping used by scoring.
pub(crate) fn canonical_entity_type_label(entity_type: &EntityType) -> String {
    EntityType::from_label(entity_type.as_label())
        .as_label()
        .to_string()
}

/// Version 2 records evaluation skips at their source. Earlier receipts used diagnostics.
pub(super) const EXPLICIT_SKIP_SCHEMA_VERSION: u32 = 2;

/// Reproducibility receipt attached to a single task/dataset/backend result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRunProvenance {
    /// Format version for consumers of the JSON benchmark artifact.
    pub schema_version: u32,
    /// Build identity available without reconstructing source state.
    pub build: EvalBuildProvenance,
    /// Dataset identity as it was loaded for this run.
    pub dataset: DatasetRunProvenance,
    /// Requested and effective backend names plus known configuration.
    pub backend: BackendRunProvenance,
    /// Sampling and evaluator settings that affect this result.
    pub runtime: EvalRuntimeProvenance,
    /// Task-owned account of the units and gold items actually scored.
    ///
    /// This is absent for older receipts and tasks that only use the generic sentence loader.
    /// It is distinct from `dataset.sentence_count`, which describes that loader's material and
    /// can differ from a document-oriented task's scored input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluated_sample: Option<EvaluatedSampleProvenance>,
    /// Opaque ID shared by a muxer selection outcome and its evaluation receipt.
    ///
    /// This is absent for ordinary evaluations and historical records. It is an
    /// observation join key, not a comparison key and not a source revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    /// ID for the enclosing muxer run when an observation was selected by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muxer_run_id: Option<String>,
    /// Conditions usable by the muxer before a backend is constructed.
    ///
    /// This intentionally excludes model-artifact and execution receipts: those
    /// are not available at selection time for every candidate. It is suitable
    /// for coverage counts, not a claim of artifact-controlled quality parity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_cohort_key: Option<String>,
    /// Present for NER-style tasks. The primary metrics always use this policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ner_label_policy: Option<NerLabelPolicyReport>,
}

impl Default for EvalRunProvenance {
    fn default() -> Self {
        Self {
            schema_version: EXPLICIT_SKIP_SCHEMA_VERSION,
            build: current_build_provenance(),
            dataset: DatasetRunProvenance::default(),
            backend: BackendRunProvenance::default(),
            runtime: EvalRuntimeProvenance::default(),
            evaluated_sample: None,
            observation_id: None,
            muxer_run_id: None,
            policy_cohort_key: None,
            ner_label_policy: None,
        }
    }
}

/// Deserialize results written before per-result provenance existed.
///
/// This must never use [`current_build_provenance`]: a missing field describes
/// an older observation, not the executable currently reading it.
pub(crate) fn legacy_eval_run_provenance() -> EvalRunProvenance {
    EvalRunProvenance {
        schema_version: 0,
        build: EvalBuildProvenance {
            package_version: "unknown".to_string(),
            source_revision: None,
            enabled_features: Vec::new(),
        },
        dataset: DatasetRunProvenance::default(),
        backend: BackendRunProvenance::default(),
        runtime: EvalRuntimeProvenance {
            scheduling: EvaluationScheduling::Unknown {
                reason: "historical result did not record scheduling provenance".to_string(),
            },
            ..Default::default()
        },
        evaluated_sample: None,
        observation_id: None,
        muxer_run_id: None,
        policy_cohort_key: None,
        ner_label_policy: None,
    }
}

/// The unit a task evaluator actually scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluatedSampleUnit {
    /// One annotated sentence.
    Sentence,
    /// One relation or coreference document.
    Document,
}

/// Counts observed at the task's actual scoring boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluatedSampleProvenance {
    /// Format version for these task-owned counts.
    pub schema_version: u32,
    /// Unit passed through the task evaluator.
    pub unit: EvaluatedSampleUnit,
    /// Counts of relation documents scored by each effective prediction producer.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub relation_producer_documents: std::collections::BTreeMap<String, usize>,
    /// SHA-256 of ordered JSON text/reference-relation tuples, newline-delimited (relation tasks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_sha256: Option<String>,
    /// Number of units actually scored after task-specific sampling.
    pub unit_count: usize,
    /// Number of task gold items in those units (relations for relation extraction).
    pub gold_item_count: usize,
}

#[derive(Serialize)]
struct PolicyCohortConditions<'a> {
    schema: &'static str,
    task: String,
    dataset: String,
    max_examples: Option<usize>,
    cached_only: bool,
    enabled_features: &'a [String],
    scorer: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    relation_schema: Option<&'a crate::eval::relation::RelationSchema>,
}

/// Produce the pre-selection cohort used by muxer coverage accounting.
///
/// A cohort is deliberately narrower than quality comparison: it holds stable
/// task/dataset/sampling/scoring controls fixed while leaving selected model
/// artifacts and provider placement to the post-run receipt.
pub(crate) fn policy_cohort_key(
    task: Task,
    dataset: DatasetId,
    _seed: u64,
    max_examples: Option<usize>,
    cached_only: bool,
    coref_use_gold_mentions: bool,
    coref_predicted_mentions: crate::eval::task_evaluator::CorefPredictedMentions,
) -> Option<String> {
    policy_cohort_key_with_schema(
        task,
        dataset,
        None,
        max_examples,
        cached_only,
        coref_use_gold_mentions,
        coref_predicted_mentions,
    )
}

pub(crate) fn policy_cohort_key_with_schema(
    task: Task,
    dataset: DatasetId,
    relation_schema: Option<&crate::eval::relation::RelationSchema>,
    max_examples: Option<usize>,
    cached_only: bool,
    coref_use_gold_mentions: bool,
    coref_predicted_mentions: crate::eval::task_evaluator::CorefPredictedMentions,
) -> Option<String> {
    let build = current_build_provenance();
    serde_json::to_string(&PolicyCohortConditions {
        schema: "anno-eval-policy-cohort-v1",
        task: format!("{task:?}"),
        dataset: dataset.name().to_string(),
        max_examples,
        cached_only,
        enabled_features: &build.enabled_features,
        relation_schema: relation_schema.filter(|_| task == Task::RelationExtraction),
        // Legacy coreference rows did not record whether the resolver received gold mentions.
        scorer: match task {
            Task::Temporal => "anno-timex-source-spans-v1",
            Task::RelationExtraction => "anno-relation-document-micro-v1",
            Task::IntraDocCoref | Task::AbstractAnaphora if coref_use_gold_mentions && coref_predicted_mentions != crate::eval::task_evaluator::CorefPredictedMentions::BackendDefault => return None,
            Task::IntraDocCoref | Task::AbstractAnaphora if coref_use_gold_mentions => {
                "anno-coref-gold-mentions-document-order-v1"
            }
            Task::IntraDocCoref | Task::AbstractAnaphora if coref_predicted_mentions == crate::eval::task_evaluator::CorefPredictedMentions::NerWithEnglishPronouns => "anno-coref-ner-with-english-pronouns-v1",
            Task::IntraDocCoref | Task::AbstractAnaphora => "anno-coref-predicted-mentions-v1",
            _ => "anno-eval-primary-score-v1",
        },
    })
    .ok()
}

#[cfg(test)]
mod tests {
    use super::policy_cohort_key;
    use crate::eval::loader::DatasetId;
    use crate::eval::task_mapping::Task;

    #[test]
    fn policy_cohort_allows_repeated_seed_coverage() {
        let first = policy_cohort_key(
            Task::NER,
            DatasetId::WikiGold,
            42,
            Some(20),
            true,
            false,
            Default::default(),
        );
        let replay = policy_cohort_key(
            Task::NER,
            DatasetId::WikiGold,
            73,
            Some(20),
            true,
            false,
            Default::default(),
        );
        assert_eq!(first, replay);
    }

    #[test]
    fn coref_cohorts_distinguish_mention_sources_and_legacy_rows() {
        for task in [Task::IntraDocCoref, Task::AbstractAnaphora] {
            let key = |gold| {
                policy_cohort_key(
                    task,
                    DatasetId::PreCo,
                    42,
                    Some(5),
                    true,
                    gold,
                    Default::default(),
                )
                .unwrap()
            };
            let predicted = key(false);
            let supplied = key(true);
            let mut legacy: serde_json::Value = serde_json::from_str(&predicted).unwrap();
            legacy["scorer"] = "anno-eval-primary-score-v1".into();
            for current in [&predicted, &supplied] {
                assert_ne!(
                    serde_json::from_str::<serde_json::Value>(current).unwrap(),
                    legacy
                );
            }
            assert_ne!(predicted, supplied);
            let supplemented = policy_cohort_key(
                task,
                DatasetId::PreCo,
                42,
                Some(5),
                true,
                false,
                crate::eval::task_evaluator::CorefPredictedMentions::NerWithEnglishPronouns,
            )
            .unwrap();
            assert_ne!(predicted, supplemented);
            assert_ne!(supplied, supplemented);
        }
        let ner = |gold| {
            policy_cohort_key(
                Task::NER,
                DatasetId::WikiGold,
                42,
                Some(5),
                true,
                gold,
                Default::default(),
            )
        };
        assert_eq!(ner(false), ner(true));
    }
}

/// Source and feature settings compiled into the evaluator.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalBuildProvenance {
    /// `anno-eval` package version compiled into this executable.
    pub package_version: String,
    /// Source revision injected by the build, when the build supplied one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_revision: Option<String>,
    /// Cargo features compiled into this evaluator artifact.
    pub enabled_features: Vec<String>,
}

/// Build information available without shelling out or guessing repository state.
pub(crate) fn current_build_provenance() -> EvalBuildProvenance {
    let enabled_features = [
        ("default", cfg!(feature = "default")),
        ("eval", cfg!(feature = "eval")),
        ("parallel", cfg!(feature = "parallel")),
        ("eval-parallel", cfg!(feature = "eval-parallel")),
        ("onnx", cfg!(feature = "onnx-local")),
        ("gliner2-fastino", cfg!(feature = "gliner2-fastino")),
        ("candle", cfg!(feature = "candle")),
        ("llm", cfg!(feature = "llm")),
        ("hf-hub", cfg!(feature = "hf-hub")),
        ("discourse", cfg!(feature = "discourse")),
        ("eval-profiling", cfg!(feature = "eval-profiling")),
        ("eval-bias", cfg!(feature = "eval-bias")),
        ("heuristic-fr", cfg!(feature = "heuristic-fr")),
        ("hub-crf-weights", cfg!(feature = "hub-crf-weights")),
        ("bundled-crf-weights", cfg!(feature = "bundled-crf-weights")),
        ("bundled-hmm-params", cfg!(feature = "bundled-hmm-params")),
    ]
    .into_iter()
    .filter(|(_, enabled)| *enabled)
    .map(|(name, _)| name.to_string())
    .collect();
    EvalBuildProvenance {
        package_version: env!("CARGO_PKG_VERSION").to_string(),
        source_revision: option_env!("ANNO_GIT_COMMIT").map(str::to_string),
        enabled_features,
    }
}

/// Dataset fields observed at load time rather than reconstructed later.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetRunProvenance {
    /// Source URI returned by the loader for this run.
    pub source_url: String,
    /// Actual loader source, such as local cache or original URL.
    pub data_source: String,
    /// SHA-256 of the generic loader input, before evaluation samples it.
    /// Document-oriented scorers can read additional inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_sha256: Option<String>,
    /// Reason the generic loader fell back from the configured S3 cache to the publisher.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s3_fallback: Option<S3FallbackReason>,
    /// Dataset split selected by the loader.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
    /// Usually `sha256:<digest>` when the cache manifest supplied it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Dataset language when declared by its metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Language verified for the loaded artifact. Missing for legacy or unverified inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_language: Option<String>,
    /// Dataset domain when declared by its metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    /// Number of generic-loader sentences observed for this result.
    ///
    /// For document-oriented tasks this is loader metadata, not the actual scored document
    /// count; use [`EvalRunProvenance::evaluated_sample`] when it is present.
    pub sentence_count: usize,
    /// Number of gold entities decoded by the generic sentence loader.
    ///
    /// This is not a relation/coreference gold-item count. Use
    /// [`EvalRunProvenance::evaluated_sample`] for a task-owned count.
    pub entity_count: usize,
}

/// Backend fields known to the evaluator without guessing from a cache directory.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BackendRunProvenance {
    /// Backend name supplied by the caller.
    pub requested: String,
    /// Canonical backend name evaluated by the harness.
    pub effective: String,
    /// Backend-reported display name, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Label order passed to a label-conditioned backend, if one was constructed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub configured_labels: Option<Vec<String>>,
    /// `unknown` until a backend provides an explicit artifact receipt.
    pub model_artifacts: ArtifactProvenanceStatus,
    /// `unknown` until a backend exposes its selected layers/provider truthfully.
    pub execution: ExecutionProvenanceStatus,
}

/// Explicit absence is preferable to a plausible-looking reconstructed model ID.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ArtifactProvenanceStatus {
    /// The backend retained the assets it actually selected.
    Known {
        /// Backend implementation that selected the assets.
        model_kind: String,
        /// Model identifier passed to the constructed backend.
        model_id: String,
        /// Pinned model revision when the constructor received one.
        #[serde(skip_serializing_if = "Option::is_none")]
        model_revision: Option<String>,
        /// Files selected by the constructed backend.
        files: Vec<ModelArtifactFileReceipt>,
    },
    /// The backend does not expose selected assets.
    Unknown {
        /// Why a trustworthy asset receipt is unavailable.
        reason: String,
    },
}

impl Default for ArtifactProvenanceStatus {
    fn default() -> Self {
        Self::Unknown {
            reason: "backend did not expose artifact paths and hashes".to_string(),
        }
    }
}

/// Why a backend could not evaluate a task and dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalSkipReason {
    /// The requested capability or feature was unavailable.
    CapabilityUnavailable,
    /// The backend cannot score the entity types in this dataset.
    IncompatibleEntityTypes,
}

impl EvalSkipReason {
    /// Stable reason recorded by the evaluator and its public result reports.
    pub fn code(self) -> &'static str {
        match self {
            Self::CapabilityUnavailable => "capability_unavailable",
            Self::IncompatibleEntityTypes => "incompatible_entity_types",
        }
    }
}

/// Explicit absence is preferable to claiming an accelerator or fallback layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExecutionProvenanceStatus {
    /// The backend does not expose effective provider or layer selection.
    Unknown {
        /// Why a trustworthy execution receipt is unavailable.
        reason: String,
    },
}

impl Default for ExecutionProvenanceStatus {
    fn default() -> Self {
        Self::Unknown {
            reason: "backend did not expose effective provider or layer selection".to_string(),
        }
    }
}

/// How sentence inference was scheduled for a concrete result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum EvaluationScheduling {
    /// Evaluation did not reach sentence inference.
    NotRun {
        /// Why no scheduling strategy was selected.
        reason: String,
    },
    /// Evaluation failed before the evaluator could record an actual strategy.
    Unknown {
        /// Why a completed scheduling receipt is unavailable.
        reason: String,
    },
    /// Sentences were evaluated serially in the evaluator's calling thread.
    Sequential,
    /// Sentences were evaluated by Rayon.
    Rayon {
        /// Worker count reported by the active Rayon pool before dispatch.
        configured_threads: usize,
        /// Distinct Rayon worker threads that ran at least one sentence.
        effective_threads: usize,
    },
}

impl EvaluationScheduling {
    /// Typed reason for a scheduling skip recorded by a version 2 producer.
    pub fn skip_reason(&self) -> Option<EvalSkipReason> {
        let Self::NotRun { reason } = self else {
            return None;
        };
        [
            EvalSkipReason::CapabilityUnavailable,
            EvalSkipReason::IncompatibleEntityTypes,
        ]
        .into_iter()
        .find(|candidate| candidate.code() == reason)
    }
}

impl Default for EvaluationScheduling {
    fn default() -> Self {
        Self::NotRun {
            reason: "evaluation did not reach sentence inference".to_string(),
        }
    }
}

/// Evaluator settings that can alter a result or its uncertainty estimate.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalRuntimeProvenance {
    /// Seed used for sampling and bootstrap operations.
    pub seed: u64,
    /// Whether the caller requested cached datasets only.
    pub cached_only: bool,
    /// Maximum sampled examples, when the caller limited the dataset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_examples: Option<usize>,
    /// Whether confidence intervals were requested.
    pub confidence_intervals: bool,
    /// Whether robustness perturbations were requested.
    pub robustness: bool,
    /// Relation confidence threshold in effect for relation tasks.
    pub relation_threshold: f32,
    /// Requested relation label policy. Actual prompt and endpoint counts live in the metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation_prompt: Option<crate::eval::relation::RelationPromptPolicy>,
    /// Requested experimental mention policy, when selected for a coreference task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coref_predicted_mentions: Option<crate::eval::task_evaluator::CorefPredictedMentions>,
    /// NER inference controls observed by this evaluator.
    pub ner_inference: NerInferenceProvenance,
    /// Observed sentence scheduling and actual worker participation.
    pub scheduling: EvaluationScheduling,
}

/// NER controls recorded only when the evaluator or backend exposes them.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NerInferenceProvenance {
    /// Threshold used to accept NER candidates.
    pub threshold: InferenceSettingProvenance,
    /// Long-input chunking setting used by the backend.
    pub chunking: InferenceSettingProvenance,
    /// Non-maximum-suppression setting used by the backend.
    pub nms: InferenceSettingProvenance,
}

/// A concrete inference control, or an explicit absence of a trustworthy value.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum InferenceSettingProvenance {
    /// The evaluator supplied this setting directly to inference.
    Known {
        /// JSON value that was supplied to inference.
        value: serde_json::Value,
    },
    /// Neither the evaluator nor the backend exposes a selected value.
    Unknown {
        /// Why this setting cannot be reported without guessing.
        reason: String,
    },
}

impl Default for InferenceSettingProvenance {
    fn default() -> Self {
        Self::Unknown {
            reason: "evaluator did not supply this NER setting and backend did not expose it"
                .to_string(),
        }
    }
}

/// The NER scoring contract and a separately named closed-label diagnostic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NerLabelPolicyReport {
    /// The operational score includes every output emitted by the backend.
    pub primary_policy: String,
    /// Canonical labels observed in the gold dataset.
    pub dataset_label_space: Vec<String>,
    /// Gold entities outside the dataset label space under the operational score.
    pub operational_gold_outside_dataset_labels: usize,
    /// Predictions outside the dataset label space under the operational score.
    pub operational_predictions_outside_dataset_labels: usize,
    /// A separate strict scorer run after retaining only the dataset label space.
    pub dataset_label_closed_diagnostic: ClosedLabelDiagnostic,
}

/// Strict NER scores calculated after retaining only dataset-label entities.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClosedLabelDiagnostic {
    /// Strict micro precision after retaining only dataset labels.
    pub strict_precision: f64,
    /// Strict micro recall after retaining only dataset labels.
    pub strict_recall: f64,
    /// Strict micro F1 after retaining only dataset labels.
    pub strict_f1: f64,
    /// Gold entity count retained for this diagnostic.
    pub gold_entities_scored: usize,
    /// Prediction count retained for this diagnostic.
    pub predicted_entities_scored: usize,
}

/// Convert an explicit construction receipt into its JSON report form.
pub(crate) fn artifact_status(receipt: BackendConstructionReceipt) -> ArtifactProvenanceStatus {
    receipt
        .model_artifacts
        .map(|receipt| ArtifactProvenanceStatus::Known {
            model_kind: receipt.model_kind,
            model_id: receipt.model_id,
            model_revision: receipt.model_revision,
            files: receipt.files,
        })
        .unwrap_or_default()
}
