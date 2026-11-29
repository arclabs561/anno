//! Backend Name Enum
//!
//! Type-safe backend identifiers replacing string-based names.
//!
//! # Example
//!
//! ```rust
//! use anno_eval::eval::backend_name::BackendName;
//!
//! let backend = BackendName::Stacked;
//! let name: &str = backend.as_str();
//! ```

use serde::{Deserialize, Serialize};
use std::fmt;

/// Type-safe backend identifier.
///
/// Replaces string-based backend names with compile-time checked enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BackendName {
    // Always available
    /// Pattern-based NER using regular expressions.
    Pattern,
    /// Heuristic NER using capitalization and context rules.
    Heuristic,
    /// Stacked NER combining Pattern and Heuristic backends.
    Stacked,

    /// Otter cross-encoder.
    OtterCross,
    /// Otter bi-encoder.
    OtterBi,
    /// Kniv structured extractor.
    Kniv,
    /// GLiNEREL joint entity and relation extractor.
    GLiNEREL72m,
    /// Arabic nested NER with AdaptNER.
    #[cfg(feature = "onnx-local")]
    AdaptNER,
    /// GLiNER2 PII checkpoint.
    #[cfg(feature = "gliner2-fastino")]
    GLiNER2PII,

    // ONNX backends
    /// BERT-based NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    BertOnnx,
    /// GLiNER zero-shot NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    GLiNEROnnx,
    /// NuNER zero-shot NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    NuNER,
    /// W2NER word-word relation NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    W2NER,
    /// GLiNER v2 zero-shot NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    GLiNERMultitask,
    /// Fastino GLiNER2 zero-shot NER via a pinned ONNX snapshot.
    #[cfg(feature = "gliner2-fastino")]
    GLiNER2Fastino,
    /// GLiNER2.5 boundary NER from a local FP32 export.
    #[cfg(feature = "gliner2-fastino")]
    GLiNER25,
    /// GLiNER with polynomial attention via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    GLiNERPoly,
    /// Biomedical token classifier from a local ONNX export.
    #[cfg(feature = "onnx-local")]
    Biomedical,
    /// DeBERTa v3 NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    DeBERTaV3,
    /// ALBERT NER via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    ALBERT,
    /// TPLinker relation extraction via ONNX runtime.
    #[cfg(feature = "onnx-local")]
    TPLinker,

    // Candle backends
    /// Candle-based NER (pure Rust inference).
    #[cfg(feature = "candle")]
    CandleNER,
    /// GLiNER via Candle (pure Rust inference).
    #[cfg(feature = "candle")]
    GLiNERCandle,
    /// GLiNER v2 via Candle (pure Rust inference).
    #[cfg(feature = "candle")]
    GLiNERMultitaskCandle,

    // Coreference
    /// Coreference resolution backend.
    CorefResolver,

    // Universal
    /// Universal NER supporting all entity types.
    UniversalNER,
}

impl BackendName {
    /// Get string representation of backend name.
    ///
    /// Returns the canonical string identifier for this backend.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendName::OtterCross => "otter_cross",
            BackendName::OtterBi => "otter_bi",
            BackendName::Kniv => "kniv",
            BackendName::GLiNEREL72m => "glinerel_72m",
            #[cfg(feature = "onnx-local")]
            BackendName::AdaptNER => "adaptner",
            #[cfg(feature = "gliner2-fastino")]
            BackendName::GLiNER2PII => "gliner2_pii",
            BackendName::Pattern => "pattern",
            BackendName::Heuristic => "heuristic",
            BackendName::Stacked => "stacked",
            #[cfg(feature = "onnx-local")]
            BackendName::BertOnnx => "bert_onnx",
            #[cfg(feature = "onnx-local")]
            BackendName::GLiNEROnnx => "gliner_onnx",
            #[cfg(feature = "onnx-local")]
            BackendName::NuNER => "nuner",
            #[cfg(feature = "onnx-local")]
            BackendName::W2NER => "w2ner",
            #[cfg(feature = "onnx-local")]
            BackendName::GLiNERMultitask => "gliner_multitask",
            #[cfg(feature = "gliner2-fastino")]
            BackendName::GLiNER2Fastino => "gliner2_fastino",
            #[cfg(feature = "gliner2-fastino")]
            BackendName::GLiNER25 => "gliner25",
            #[cfg(feature = "onnx-local")]
            BackendName::GLiNERPoly => "gliner_poly",
            #[cfg(feature = "onnx-local")]
            BackendName::Biomedical => "biomedical",
            #[cfg(feature = "onnx-local")]
            BackendName::DeBERTaV3 => "deberta_v3",
            #[cfg(feature = "onnx-local")]
            BackendName::ALBERT => "albert",
            #[cfg(feature = "onnx-local")]
            BackendName::TPLinker => "tplinker",
            #[cfg(feature = "candle")]
            BackendName::CandleNER => "candle_ner",
            #[cfg(feature = "candle")]
            BackendName::GLiNERCandle => "gliner_candle",
            #[cfg(feature = "candle")]
            BackendName::GLiNERMultitaskCandle => "gliner_multitask_candle",
            BackendName::CorefResolver => "coref_resolver",
            BackendName::UniversalNER => "universal_ner",
        }
    }

    /// Parse backend name from string.
    ///
    /// Returns `None` if the string doesn't match any known backend.
    #[must_use]
    pub fn try_parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "otter_cross" | "otter-cross" => Some(BackendName::OtterCross),
            "otter_bi" | "otter-bi" => Some(BackendName::OtterBi),
            "kniv" => Some(BackendName::Kniv),
            "glinerel_72m" | "glinerel-72m" => Some(BackendName::GLiNEREL72m),
            #[cfg(feature = "onnx-local")]
            "adaptner" => Some(BackendName::AdaptNER),
            #[cfg(feature = "gliner2-fastino")]
            "gliner2_pii" | "gliner2-pii" => Some(BackendName::GLiNER2PII),
            "pattern" | "patternner" | "regex" | "regexner" => Some(BackendName::Pattern),
            "heuristic" | "heuristicner" => Some(BackendName::Heuristic),
            "stacked" | "stackedner" => Some(BackendName::Stacked),
            #[cfg(feature = "onnx-local")]
            "bert_onnx" | "bertneronnx" => Some(BackendName::BertOnnx),
            #[cfg(feature = "onnx-local")]
            "gliner" => Some(BackendName::GLiNEROnnx),
            #[cfg(feature = "onnx-local")]
            "gliner_onnx" | "glineronnx" => Some(BackendName::GLiNEROnnx),
            #[cfg(feature = "onnx-local")]
            "nuner" | "nunerzero" => Some(BackendName::NuNER),
            #[cfg(feature = "onnx-local")]
            "w2ner" => Some(BackendName::W2NER),
            #[cfg(feature = "onnx-local")]
            "gliner_multitask" | "gliner_multitask_onnx" => Some(BackendName::GLiNERMultitask),
            #[cfg(feature = "gliner2-fastino")]
            "gliner25" => Some(BackendName::GLiNER25),
            #[cfg(feature = "gliner2-fastino")]
            "gliner2_fastino" | "gliner2-fastino" | "gliner2fastino" => {
                Some(BackendName::GLiNER2Fastino)
            }
            #[cfg(feature = "onnx-local")]
            "gliner_poly" | "glinerpoly" => Some(BackendName::GLiNERPoly),
            #[cfg(feature = "onnx-local")]
            "biomedical" | "biomedical-ner" | "biomedical_ner" => Some(BackendName::Biomedical),
            #[cfg(feature = "onnx-local")]
            "deberta_v3" | "debertav3" => Some(BackendName::DeBERTaV3),
            #[cfg(feature = "onnx-local")]
            "albert" | "albert_ner" => Some(BackendName::ALBERT),
            #[cfg(feature = "onnx-local")]
            "tplinker" => Some(BackendName::TPLinker),
            #[cfg(feature = "candle")]
            "candle_ner" | "candlener" => Some(BackendName::CandleNER),
            #[cfg(feature = "candle")]
            "gliner_candle" | "glinercandle" => Some(BackendName::GLiNERCandle),
            #[cfg(feature = "candle")]
            "gliner_multitask_candle" => Some(BackendName::GLiNERMultitaskCandle),
            "coref_resolver" | "corefresolver" | "simplecorefresolver" => {
                Some(BackendName::CorefResolver)
            }
            "universal_ner" | "universal-ner" | "universalner" => Some(BackendName::UniversalNER),
            _ => None,
        }
    }

    /// Get all available backends (based on enabled features).
    ///
    /// Returns a vector of all `BackendName` variants that are available
    /// given the current feature flags.
    #[must_use]
    pub fn all_available() -> Vec<Self> {
        #[allow(unused_mut)] // mut needed when onnx/candle features enabled
        let mut backends = vec![
            BackendName::OtterCross,
            BackendName::OtterBi,
            BackendName::Kniv,
            BackendName::GLiNEREL72m,
            #[cfg(feature = "onnx-local")]
            BackendName::AdaptNER,
            #[cfg(feature = "gliner2-fastino")]
            BackendName::GLiNER2PII,
            BackendName::Pattern,
            BackendName::Heuristic,
            BackendName::Stacked,
            BackendName::CorefResolver,
            BackendName::UniversalNER,
        ];

        #[cfg(feature = "onnx-local")]
        {
            backends.extend(&[
                BackendName::BertOnnx,
                BackendName::GLiNEROnnx,
                BackendName::NuNER,
                BackendName::W2NER,
                BackendName::GLiNERMultitask,
                BackendName::GLiNERPoly,
                BackendName::Biomedical,
                BackendName::DeBERTaV3,
                BackendName::ALBERT,
                BackendName::TPLinker,
            ]);
        }

        #[cfg(feature = "gliner2-fastino")]
        {
            backends.push(BackendName::GLiNER2Fastino);
        }

        #[cfg(feature = "candle")]
        {
            backends.extend(&[BackendName::CandleNER, BackendName::GLiNERCandle]);
        }

        #[cfg(all(feature = "candle", feature = "onnx-local"))]
        {
            backends.push(BackendName::GLiNERMultitaskCandle);
        }

        backends
    }
}

impl fmt::Display for BackendName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl std::str::FromStr for BackendName {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_parse(s).ok_or_else(|| format!("Unknown backend: '{}'", s))
    }
}

impl From<BackendName> for String {
    fn from(name: BackendName) -> Self {
        name.as_str().to_string()
    }
}
