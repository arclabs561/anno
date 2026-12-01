//! NER backend implementations.
//!
//! Each backend implements the `Model` trait for consistent usage.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────┐
//! │ Layer 3: ML Backends (feature-gated)                │
//! │                                                     │
//! │  Zero-Shot NER (any entity type):                   │
//! │   - GLiNER: Prompted span classification            │
//! │   - NuNER: Token classification (arbitrary length)  │
//! │                                                     │
//! │  Complex Structures (nested/discontinuous):         │
//! │   - W2NER: Word-word relation grids                 │
//! │                                                     │
//! │  Traditional (fixed types):                         │
//! │   - BertNEROnnx: Sequence labeling                  │
//! ├─────────────────────────────────────────────────────┤
//! │ Layer 2: HeuristicNER (zero deps)                   │
//! │   Person/Org/Location via heuristics                │
//! ├─────────────────────────────────────────────────────┤
//! │ Layer 1: RegexNER (zero deps)                     │
//! │   Date/Time/Money/Email/URL/Phone                   │
//! └─────────────────────────────────────────────────────┘
//! ```
//!
//! # Backend Comparison
//!
//! | Backend | Feature | Zero-Shot | Relations | Notes |
//! |---------|---------|-----------|-----------|-------|
//! | `StackedNER` | - | No | No | Composable with any backend |
//! | `EnsembleNER` | - | No | No | Weighted voting across backends |
//! | `RegexNER` | - | No | No | Structured entities only |
//! | `HeuristicNER` | - | No | No | Heuristic baseline |
//! | `CrfNER` | - | No | No | CRF statistical baseline |
//! | `HmmNER` | - | No | No | HMM statistical baseline |
//! | `LexiconNER` | - | No | No | Dictionary lookup |
//! | `GLiNEROnnx` | `onnx` | Yes | No | Span-based zero-shot |
//! | `GLiNERPoly` | `onnx` | Yes | No | GLiNER Bi split or fused ONNX export |
//! | `GLiNERMultitaskOnnx` | `onnx` | Yes | Yes | Multi-task (NER + RE) |
//! | `NuNER` | `onnx` | Yes | No | Token-based zero-shot |
//! | `W2NER` | `onnx` | No | No | Grid-based, nested entities |
//! | `BertNEROnnx` | `onnx` | No | No | Traditional fixed-label NER |
//! | `TPLinker` | `onnx` | No | Yes | Handshaking matrix RE |
//! | `UniversalNER` | `llm` | Yes | No | LLM-based extraction |
//! | `CandleNER` | `candle` | No | No | Pure-Rust inference |
//! | `GLiNERCandle` | `candle` | Yes | No | Pure-Rust GLiNER |
//! | `HeuristicCrfNER` | - | No | No | Deprecated hand-written CRF |
//!
//! # When to Use What
//!
//! - **Learned NER**: [`crate::auto`] selects a learned model from the compiled backends.
//! - **Layered extraction**: `StackedNER::default()` combines available ONNX models with pattern and heuristic layers.
//! - **Hybrid approach**: `StackedNER` with ML backends - combine ML accuracy with pattern speed
//! - **Custom types**: `GLiNER` or `NuNER` - zero-shot, any entity type
//! - **Nested entities**: `W2NER` - handles overlapping spans
//! - **Structured data**: `RegexNER` - dates, emails, money
//!
//! # Backend Combination Design Space
//!
//! Two approaches for combining multiple backends:
//!
//! | Combiner | Execution | Conflict Resolution | Best For |
//! |----------|-----------|---------------------|----------|
//! | [`StackedNER`] | Sequential (cascade) | Priority/LongestSpan/HighestConf | Production, latency |
//! | [`EnsembleNER`] | Parallel (all) | Weighted voting + agreement | Maximum accuracy |
//!
//! **StackedNER** runs backends in layer order. Earlier layers claim spans first.
//! Good for: fast execution, structured patterns + ML fill-in.
//!
//! **EnsembleNER** runs ALL backends, groups overlapping spans into conflict clusters,
//! and resolves via weighted voting with type-conditioned weights and agreement bonuses.
//! Good for: maximum accuracy when latency allows.
//!
//! Both accept any `Model` implementation - they're fully composable with ML backends.
//!
//! # Quick Start
//!
//! Extract with the default stack. Its layers depend on the compiled features and available model files:
//!
//! ```rust
//! use anno::{Model, StackedNER};
//!
//! let ner = StackedNER::default();
//! let entities = ner.extract_entities("Dr. Smith charges $100/hr", None).unwrap();
//! ```
//!
//! Custom stack with pattern + heuristic:
//!
//! ```rust
//! use anno::{Model, RegexNER, HeuristicNER, StackedNER};
//! use anno::backends::stacked::ConflictStrategy;
//!
//! let ner = StackedNER::builder()
//!     .layer(RegexNER::new())
//!     .layer(HeuristicNER::new())
//!     .strategy(ConflictStrategy::LongestSpan)
//!     .build();
//! ```
//!
//! **StackedNER is fully composable** - you can combine ML backends with pattern/heuristic layers:
//!
//! ```rust,no_run
//! #[cfg(feature = "onnx-local")]
//! {
//! use anno::{Model, StackedNER, GLiNEROnnx, RegexNER, HeuristicNER};
//! use anno::backends::stacked::ConflictStrategy;
//!
//! // ML-first: ML runs first, then patterns fill gaps
//! let ner = StackedNER::with_ml_first(
//!     Box::new(GLiNEROnnx::new("onnx-community/gliner_small-v2.1").unwrap())
//! );
//!
//! // ML-fallback: patterns/heuristics first, ML as fallback
//! let ner = StackedNER::with_ml_fallback(
//!     Box::new(GLiNEROnnx::new("onnx-community/gliner_small-v2.1").unwrap())
//! );
//!
//! // Custom stack: any combination of backends
//! let ner = StackedNER::builder()
//!     .layer(RegexNER::new())           // High-precision structured entities
//!     .layer_boxed(Box::new(GLiNEROnnx::new("onnx-community/gliner_small-v2.1").unwrap()))  // ML layer
//!     .layer(HeuristicNER::new())       // Quick named entities
//!     .strategy(ConflictStrategy::HighestConf)  // Resolve conflicts by confidence
//!     .build();
//! }
//! ```

/// Macros for generating feature-gated backend stubs.
#[macro_use]
pub(crate) mod macros;

/// Shared HuggingFace model loading and ONNX session construction utilities.
#[cfg(all(
    any(
        feature = "onnx-local",
        feature = "candle",
        feature = "hub-crf-weights",
        feature = "bundled-hmm-params"
    ),
    not(target_arch = "wasm32")
))]
pub(crate) mod hf_loader;

#[cfg(all(
    any(feature = "hub-crf-weights", feature = "bundled-hmm-params"),
    not(target_arch = "wasm32")
))]
mod classical_assets;

/// Coreference resolution backends (trait, neural, heuristic).
pub mod coref;

/// SauerkrautLM-GLiNEREL-72m joint extraction with a persistent CPU worker.
pub mod glinerel;

pub mod otter;

pub(crate) mod python_worker;

// Always available (zero deps beyond std)
/// Legacy CRF with fixed emission and transition scores.
// Mark public builds only. Rust also propagates module deprecation to generated test statics.
#[cfg_attr(
    not(test),
    deprecated(note = "use CrfNER with trained weights for a classical baseline")
)]
pub mod heuristic_crf;

#[cfg(feature = "onnx-local")]
pub mod adaptner;
pub mod catalog;
pub mod crf;
pub mod heuristic;
pub mod inference;
pub mod lexicon;
pub mod nuner;
pub(crate) mod ort_compat;
pub mod regex;
pub mod stacked;
pub mod tplinker;
pub mod tplinker_plus;
pub mod w2ner;

/// Ensemble NER - weighted voting across multiple backends.
///
/// Unlike `StackedNER` (priority-based layers), `EnsembleNER` collects
/// candidates from ALL backends and resolves conflicts via weighted voting
/// with agreement bonuses.
pub mod ensemble;

/// Hidden Markov Model NER - classical statistical approach.
///
/// Implements HMM-based sequence labeling, the dominant approach from the 1990s
/// before CRFs. Useful as a baseline and for understanding NER history.
pub mod hmm;

/// Chunked extraction and overlap deduplication for long text.
pub mod chunking;

/// Map a backend name (stable ID used in stacked/ensemble compositions) to an
/// [`ExtractionMethod`](crate::ExtractionMethod).
///
/// Shared by `StackedNER` and `EnsembleNER` so the mapping stays consistent.
pub(crate) fn method_for_backend_name(name: &str) -> crate::ExtractionMethod {
    match name {
        // Stable IDs used by built-in compositions.
        "regex" => crate::ExtractionMethod::Pattern,
        "heuristic" | "heuristic-crf" | "crf" | "lexicon" => crate::ExtractionMethod::Heuristic,
        // Everything else: treat as neural by default (BERT, GLiNER, NuNER, etc.).
        _ => crate::ExtractionMethod::Neural,
    }
}

// =============================================================================
// Tests for shared utilities
// =============================================================================

#[cfg(test)]
mod tests {
    use super::method_for_backend_name;
    use crate::ExtractionMethod;

    // -------------------------------------------------------------------------
    // method_for_backend_name: exact stable IDs
    // -------------------------------------------------------------------------

    #[test]
    fn regex_maps_to_pattern() {
        assert_eq!(
            method_for_backend_name("regex"),
            ExtractionMethod::Pattern,
            "\"regex\" must map to Pattern"
        );
    }

    #[test]
    fn heuristic_maps_to_heuristic() {
        assert_eq!(
            method_for_backend_name("heuristic"),
            ExtractionMethod::Heuristic,
            "\"heuristic\" must map to Heuristic"
        );
    }

    // -------------------------------------------------------------------------
    // method_for_backend_name: wildcard / unknown IDs -> Neural
    // -------------------------------------------------------------------------

    #[test]
    fn statistical_ids_map_to_heuristic() {
        // Statistical/classical backends map to Heuristic (closest match --
        // no separate Statistical variant exists).
        let heuristic_names = ["crf", "heuristic-crf", "lexicon"];
        for name in heuristic_names {
            assert_eq!(
                method_for_backend_name(name),
                ExtractionMethod::Heuristic,
                "\"{}\" should map to Heuristic (classical/statistical backend)",
                name
            );
        }
    }

    #[test]
    fn unknown_ids_map_to_neural() {
        // ML backends and unknown strings fall back to Neural.
        let neural_names = [
            "gliner",
            "gliner-candle",
            "GLiNER-ONNX",
            "bert-ner-onnx",
            "bert-onnx",
            "nuner",
            "NuNER",
            "w2ner",
            "llm",
            "custom-backend",
            "",
            "REGEX",     // case-sensitive: must NOT match "regex"
            "Heuristic", // case-sensitive: must NOT match "heuristic"
        ];
        for name in neural_names {
            assert_eq!(
                method_for_backend_name(name),
                ExtractionMethod::Neural,
                "\"{}\" should map to Neural (unknown/wildcard ID)",
                name
            );
        }
    }

    #[test]
    fn ensemble_nested_id_maps_to_neural() {
        // An EnsembleNER's transparent name looks like "ensemble(regex|heuristic)".
        // The composite string is not one of the stable keys, so it must map to
        // Neural — the caller is responsible for extracting inner provenance.
        let name = "ensemble(regex|heuristic)";
        assert_eq!(
            method_for_backend_name(name),
            ExtractionMethod::Neural,
            "composite ensemble ID '{}' should map to Neural",
            name
        );
    }

    #[test]
    fn stacked_id_maps_to_neural() {
        let name = "stacked(regex|heuristic)";
        assert_eq!(
            method_for_backend_name(name),
            ExtractionMethod::Neural,
            "composite stacked ID '{}' should map to Neural",
            name
        );
    }

    // -------------------------------------------------------------------------
    // Stability: the two exact matches remain stable under whitespace
    // -------------------------------------------------------------------------

    #[test]
    fn match_is_exact_no_trimming() {
        // Whitespace-padded variants are NOT trimmed; they should fall through
        // to Neural, confirming the match is exact byte-equality.
        for padded in &[" regex", "regex ", " heuristic", "heuristic\n"] {
            assert_eq!(
                method_for_backend_name(padded),
                ExtractionMethod::Neural,
                "whitespace-padded name '{}' should not match a stable ID",
                padded
            );
        }
    }
}

// Advanced backends
pub mod gliner_poly;
/// GLiREL: Zero-shot relation extraction via ONNX.
///
/// Uses a DeBERTa-v3 encoder with relation scoring head from the GLiREL family.
/// Export models with `scripts/export_glirel_onnx.py`.
pub mod glirel;
pub mod universal_ner;

// LLM client abstraction (config, providers, mock).
// Public so external callers can construct `LlmConfig` and pass it to
// `UniversalNER::with_config`. The module's own doc comment documents
// `use anno::backends::llm_client::{LlmConfig, LlmProvider, LlmRequest, LlmResponse};`
// as the public path.
pub mod llm_client;

// LLM-based NER prompting (CodeNER-style)
pub(crate) mod llm_prompt;

// GLiNER via ONNX (uses same feature as other ONNX models)

// ONNX implementations
#[cfg(feature = "onnx-local")]
pub mod gliner_onnx;

#[cfg(feature = "onnx-local")]
pub mod onnx;

// Pure Rust via Candle
#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
pub mod candle;

#[cfg(feature = "candle")]
pub mod encoder_candle;

#[cfg(feature = "candle")]
pub mod gliner_candle;

#[cfg(feature = "candle")]
pub mod gliner_bi_candle;

// GLiNER multi-task extraction (ONNX or Candle)
#[cfg(any(
    feature = "onnx-local",
    all(feature = "candle", not(target_arch = "wasm32"))
))]
pub mod gliner_multitask;

// GLiNER2 fastino-ai backend
#[cfg(feature = "gliner2-fastino")]
pub mod gliner2_fastino;

#[cfg(feature = "gliner2-fastino")]
pub mod gliner25;

// French heuristic NER backend — org suffixes, addresses, dates, intl IBANs.
#[cfg(feature = "heuristic-fr")]
pub mod heuristic_fr;

// GLiNER2 fastino-ai backend — Candle path with PEFT LoRA merge-at-load (Phase 4)
#[cfg(feature = "gliner2-fastino-candle")]
pub mod gliner2_fastino_candle;

// Re-exports (always available)
pub use crf::CrfNER;
pub use ensemble::EnsembleNER;
pub use heuristic::HeuristicNER;
#[allow(deprecated)] // Preserve the historical import path until the next breaking release.
pub use heuristic_crf::HeuristicCrfNER;
pub use lexicon::LexiconNER;
pub use nuner::NuNER;
pub use regex::RegexNER;
pub use stacked::{ConflictStrategy, StackedNER};

pub use tplinker::TPLinker;
pub use w2ner::{W2NERConfig, W2NERRelation, W2NER};

// Advanced backends
pub use gliner_poly::GLiNERPoly;
pub use glirel::GLiREL;
pub use universal_ner::UniversalNER;

// Re-exports (feature-gated)
#[cfg(feature = "onnx-local")]
pub use gliner_onnx::GLiNEROnnx;

#[cfg(feature = "onnx-local")]
pub use onnx::{
    BertNEROnnx, BertNerArtifactPaths, BertNerTrace, BertNerTraceArtifact, BertNerTraceArtifacts,
    BertNerTraceEntity,
};

#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
pub use candle::CandleNER;

#[cfg(feature = "candle")]
pub use encoder_candle::{EncoderArchitecture, EncoderConfig};

#[cfg(feature = "candle")]
pub use gliner_candle::GLiNERCandle;

#[cfg(feature = "candle")]
pub use gliner_bi_candle::GLiNERBiCandle;

// GLiNER multi-task model
#[cfg(any(
    feature = "onnx-local",
    all(feature = "candle", not(target_arch = "wasm32"))
))]
pub use gliner_multitask::{
    ClassificationResult, ClassificationTask, EntityTask, ExtractedStructure, ExtractionResult,
    FieldType, GLiNERMultitask, StructureTask, StructureValue, TaskSchema,
};

#[cfg(feature = "onnx-local")]
pub use gliner_multitask::GLiNERMultitaskOnnx;

#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
pub use gliner_multitask::GLiNERMultitaskCandle;

// CorefCluster is always available (lives in coref::resolve, not feature-gated).
pub use coref::CorefCluster;

// T5 coreference
#[cfg(feature = "onnx-local")]
pub use coref::t5::{T5Coref, T5CorefConfig};

// F-coref neural coreference
#[cfg(feature = "onnx-local")]
pub use coref::fcoref::{FCoref, FCorefConfig};

// Config re-exports (for quantization control)
#[cfg(feature = "onnx-local")]
pub use gliner_onnx::GLiNERConfig;

#[cfg(feature = "onnx-local")]
pub use onnx::BertNERConfig;

// Coreference resolution trait (from `crate::core`, always available)
pub use crate::CoreferenceResolver;

// Unified coref backend trait
pub use coref::{CorefBackend, MaverickCoref};

// Classical HMM NER (zero deps)
pub use hmm::{HmmConfig, HmmNER};

// Chunking and overlap deduplication
pub use chunking::{deduplicate_overlapping, ChunkConfig, OverlapStrategy};

// Simple rule-based coreference resolvers.
#[cfg(feature = "analysis")]
pub use coref::simple::{CorefConfig, SimpleCorefResolver};

/// Local Kniv English extraction using its upstream ONNX runtime.
pub mod kniv;
