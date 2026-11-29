//! NER Backend Catalog
//!
//! The `anno models` CLI and [`crate::available_backends`] use this metadata
//! to describe extraction backends. Runtime constructors resolve checkpoints
//! and prepared assets separately.
//!
//! Keep in mind:
//! - Many backends are **feature-gated** (`onnx`, `candle`, etc.).
//! - Any “speed” or “quality” comparisons belong in the eval harness, not in
//!   rustdoc prose.
//!
//! Paper pointers (context only):
//! - GLiNER: arXiv:2311.08526
//! - UniversalNER: arXiv:2308.03279
//! - W2NER: arXiv:2112.10070
//! - TPLinker: `https://aclanthology.org/2020.coling-main.138/`
//!
//! Common configuration knobs you will see across GLiNER-like implementations:
//! - `threshold`: score cutoff for accepting a span
//! - `max_width`: maximum span width considered
//! - `max_length`: maximum input length per window/chunk
//! - `flat_ner`: whether to enforce non-overlapping entities

/// Backend implementation status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendStatus {
    /// Fully implemented and tested
    Stable,
    /// Implemented but may have rough edges
    Beta,
    /// Work in progress
    WIP,
}

impl std::fmt::Display for BackendStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendStatus::Stable => write!(f, "stable"),
            BackendStatus::Beta => write!(f, "beta"),
            BackendStatus::WIP => write!(f, "wip"),
        }
    }
}

/// Information about a backend implementation.
#[derive(Debug, Clone)]
pub struct BackendInfo {
    /// Backend name
    pub name: &'static str,
    /// Cargo feature required (if any)
    pub feature: Option<&'static str>,
    /// Implementation status
    pub status: BackendStatus,
    /// Whether it supports zero-shot NER
    pub zero_shot: bool,
    /// Whether it supports GPU acceleration
    pub gpu_support: bool,
    /// Brief description
    pub description: &'static str,
    /// Recommended model IDs
    pub recommended_models: &'static [&'static str],
}

/// Migration notice for the legacy hand-written CRF selector.
pub const HEURISTIC_CRF_DEPRECATION: &str =
    "heuristic-crf is deprecated and will be removed in the next breaking release. Use crf with trained weights for a classical baseline.";

/// Catalog of all available and potential backends.
pub static BACKEND_CATALOG: &[BackendInfo] = &[
    // =========================================================================
    // Implemented Backends
    // =========================================================================
    BackendInfo {
        name: "otter_cross",
        feature: None,
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: false,
        description: "Otter cross-encoder for prompted multilingual NER",
        recommended_models: &["whoisjones/otter-cross-mmbert"],
    },
    BackendInfo {
        name: "otter_bi",
        feature: None,
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: false,
        description: "Otter bi-encoder for prompted multilingual NER",
        recommended_models: &["whoisjones/otter-bi-mmbert"],
    },
    BackendInfo {
        name: "kniv",
        feature: None,
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: false,
        description: "Kniv English named entities and within-window facts",
        recommended_models: &["dragonscale-ai/kniv-v7-large-en"],
    },
    BackendInfo {
        name: "glinerel_72m",
        feature: None,
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: false,
        description: "GLiNEREL multilingual entity and relation extraction",
        recommended_models: &["VAGOsolutions/SauerkrautLM-GLiNEREL-72m"],
    },
    BackendInfo {
        name: "adaptner",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: false,
        description: "AdaptNER Arabic nested entities (Wojood label inventory)",
        recommended_models: &["NAMAA-Space/KnowledgeGraphEval-2026-AdaptNER-AraBERTv02-Nested"],
    },
    BackendInfo {
        name: "gliner2_pii",
        feature: Some("gliner2-fastino"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: false,
        description: "GLiNER2 multilingual PII extraction with the Fastino ONNX backend",
        recommended_models: &["jugaadsrl/gliner2-privacy-filter-PII-multi-onnx"],
    },
    BackendInfo {
        name: "pattern",
        feature: None,
        status: BackendStatus::Stable,
        zero_shot: false,
        gpu_support: false,
        description: "Regex-based extraction for structured entities (dates, money, emails)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "heuristic",
        feature: None,
        status: BackendStatus::Stable,
        zero_shot: false,
        gpu_support: false,
        description: "Heuristic NER baseline (capitalization + context)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "stacked",
        feature: None,
        status: BackendStatus::Stable,
        zero_shot: false,
        gpu_support: false,
        description: "Default stack adds available ONNX models to the pattern and heuristic layers",
        recommended_models: &[],
    },
    BackendInfo {
        name: "ensemble",
        feature: None,
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: false,
        description: "Ensemble NER (weighted voting across backends)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "crf",
        feature: None,
        status: BackendStatus::Stable,
        zero_shot: false,
        gpu_support: false,
        description: "Classical baseline using pinned Hub weights or a local CRF checkpoint (ANNO_CRF_MODEL_PATH)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "hmm",
        feature: None,
        status: BackendStatus::Stable,
        zero_shot: false,
        gpu_support: false,
        description: "HMM sequence labeling baseline (optional verified Hub parameters)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "heuristic_crf",
        feature: None,
        status: BackendStatus::Stable,
        zero_shot: false,
        gpu_support: false,
        description: "Hand-written CRF retained for reproducing historical results",
        recommended_models: &[],
    },
    BackendInfo {
        name: "heuristic_fr",
        feature: Some("heuristic-fr"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: false,
        description: "French-specific heuristic NER (orgs, addresses, dates, intl IBANs)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "tplinker",
        feature: None,
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: true,
        description: "Joint entity-relation extraction via handshaking tagging (Wang et al., COLING 2020; ONNX neural with onnx feature, heuristic fallback otherwise)",
        recommended_models: &[],
    },
    BackendInfo {
        name: "universal_ner",
        feature: Some("llm"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "UniversalNER via a configurable chat endpoint, OpenRouter, Anthropic, Groq, Gemini or Ollama",
        recommended_models: &[
            "google/gemini-2.5-flash-lite",
            "anthropic/claude-haiku-4.5",
            "deepseek/deepseek-v3.2",
            "llama-3.3-70b-versatile",
        ],
    },
    BackendInfo {
        name: "gliner",
        feature: Some("onnx"),
        status: BackendStatus::Stable,
        zero_shot: true,
        gpu_support: true,
        // Smart-default alias: routes to `gliner_onnx` when the `onnx` feature
        // is on (preferred), falls back to `gliner_candle` when only `candle`
        // is on. Pick this when you want GLiNER and don't care which backend
        // resolves it. Pick `gliner_onnx` or `gliner_candle` to force one.
        description: "GLiNER zero-shot NER (smart default; prefers ONNX, falls back to Candle)",
        recommended_models: &[crate::models::GLINER, "onnx-community/gliner_large-v2.1"],
    },
    BackendInfo {
        name: "gliner_onnx",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        // Note: knowledgator/gliner-bi-*-v2.0 bi-encoder models need ONNX export
        // (not yet available as pre-converted ONNX).
        description: "GLiNER via manual ONNX implementation",
        recommended_models: &[crate::models::GLINER],
    },
    BackendInfo {
        name: "bert_onnx",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: true,
        description: "BERT NER via ONNX Runtime (PER/ORG/LOC/MISC)",
        recommended_models: &[crate::models::BERT_ONNX],
    },
    BackendInfo {
        name: "gliner_multitask",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "GLiNER multi-task (NER + heuristic relations + structure)",
        recommended_models: &[crate::models::GLINER_MULTITASK],
    },
    BackendInfo {
        name: "w2ner",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: true,
        description: "W2NER nested entity extraction (grid-based)",
        recommended_models: &[crate::models::W2NER],
    },
    BackendInfo {
        name: "deberta_v3",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: true,
        description: "DeBERTa-v3 NER via BertNEROnnx (export: uv run scripts/export_deberta_ner_to_onnx.py)",
        recommended_models: &[crate::models::DEBERTA_V3],
    },
    BackendInfo {
        name: "biomedical",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: true,
        description: "Biomedical NER via BertNEROnnx (Disease, Chemical, Drug, Gene, Species)",
        recommended_models: &[crate::models::BIOMEDICAL],
    },
    // =========================================================================
    // Implemented Backends (Beta)
    // =========================================================================
    BackendInfo {
        name: "gliner_candle",
        feature: Some("candle"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "Experimental GLiNER via Candle, requires a compatible BERT tensor layout",
        recommended_models: &[crate::models::GLINER_CANDLE],
    },
    BackendInfo {
        name: "nuner",
        feature: Some("onnx"),
        status: BackendStatus::Stable,
        zero_shot: true,
        gpu_support: true,
        description: "NuNER Zero label-conditioned NER (word or span scoring, depending on checkpoint)",
        // The first entry is the default ONNX export. The other checkpoints
        // require compatible ONNX artifacts.
        recommended_models: &[
            crate::models::NUNER,
            crate::models::NUNER_ZERO_4K,
            crate::models::NUNER_ZERO_SPAN,
        ],
    },
    BackendInfo {
        name: "candle_ner",
        feature: Some("candle"),
        status: BackendStatus::Beta,
        zero_shot: false,
        gpu_support: true,
        description: "BERT NER via Candle (pure Rust; Metal/CUDA)",
        recommended_models: &[crate::models::CANDLE],
    },
    BackendInfo {
        name: "glirel",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "GLiREL zero-shot relation extraction (DeBERTa encoder + scoring head)",
        recommended_models: &["jackboyla/glirel-large-v0"],
    },
    BackendInfo {
        name: "gliner_poly",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "GLiNER Poly-encoder for zero-shot NER with inter-label attention fusion",
        // The `knowledgator/gliner-poly-*-v1.0` model cards on HuggingFace exist
        // but ship no weights (per the export script's docstring). The actual
        // loadable models for this backend are the `gliner-bi-*-v1.0` /
        // `modern-gliner-bi-*-v1.0` family.
        recommended_models: &[crate::models::GLINER_POLY],
    },
    BackendInfo {
        name: "gliner25",
        feature: Some("gliner2-fastino"),
        status: BackendStatus::WIP,
        zero_shot: true,
        gpu_support: false,
        description: "GLiNER2.5 boundary NER using local FP32 ONNX graphs (GLINER25_MODEL_DIR)",
        recommended_models: &["jugaadsrl/gliner2.5-multi-v1-onnx"],
    },
    BackendInfo {
        name: "gliner2_fastino",
        feature: Some("gliner2-fastino"),
        status: BackendStatus::WIP,
        zero_shot: true,
        gpu_support: true,
        description: "fastino-ai GLiNER2 (NER + classification + structure extraction; IoBinding mode opt-in) — experimental, issue #18",
        recommended_models: &[crate::models::GLINER2_FASTINO_ONNX],
    },
    BackendInfo {
        name: "gliner2_fastino_candle",
        feature: Some("gliner2-fastino-candle"),
        status: BackendStatus::WIP,
        zero_shot: true,
        gpu_support: true,
        description: "fastino-ai GLiNER2 with PEFT LoRA adapter merge-at-load (Candle backend, multi-domain inference) — experimental, issue #18 / Phase 4",
        recommended_models: &["fastino/gliner2-multi-v1"],
    },
    BackendInfo {
        name: "gliner_pii",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "GLiNER PII Edge: 60+ PII categories, zero-shot detection",
        recommended_models: &[crate::models::GLINER_PII],
    },
    BackendInfo {
        name: "gliner_relex",
        feature: Some("onnx"),
        status: BackendStatus::Beta,
        zero_shot: true,
        gpu_support: true,
        description: "GLiNER-RelEx: zero-shot NER and trained directed relations with a local joint export",
        recommended_models: &[crate::models::GLINER_RELEX],
    },
];

impl BackendInfo {
    /// Migration notice for backends retained for compatibility.
    #[must_use]
    pub fn deprecation_notice(&self) -> Option<&'static str> {
        (self.name == "heuristic_crf").then_some(HEURISTIC_CRF_DEPRECATION)
    }

    /// Get backend by name.
    #[must_use]
    pub fn by_name(name: &str) -> Option<&'static BackendInfo> {
        BACKEND_CATALOG.iter().find(|b| b.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_lookup() {
        assert!(BackendInfo::by_name("pattern").is_some());
        assert!(BackendInfo::by_name("gliner").is_some());
        assert!(BackendInfo::by_name("nonexistent").is_none());
    }

    #[test]
    fn all_entries_are_implemented() {
        // After removing Planned/Research, every catalog entry should be
        // Stable, Beta, or WIP.
        for info in BACKEND_CATALOG {
            assert!(
                matches!(
                    info.status,
                    BackendStatus::Stable | BackendStatus::Beta | BackendStatus::WIP
                ),
                "{} has unexpected status {:?}",
                info.name,
                info.status
            );
        }
    }

    #[test]
    fn test_backend_status_display() {
        assert_eq!(BackendStatus::Stable.to_string(), "stable");
        assert_eq!(BackendStatus::Beta.to_string(), "beta");
        assert_eq!(BackendStatus::WIP.to_string(), "wip");
    }

    #[test]
    fn test_catalog_no_duplicate_names() {
        let mut names: Vec<&str> = BACKEND_CATALOG.iter().map(|b| b.name).collect();
        let original_len = names.len();
        names.sort();
        names.dedup();
        assert_eq!(
            names.len(),
            original_len,
            "catalog has duplicate backend names"
        );
    }

    #[test]
    fn test_catalog_all_have_descriptions() {
        for info in BACKEND_CATALOG {
            assert!(
                !info.description.is_empty(),
                "{} has empty description",
                info.name
            );
        }
    }

    #[test]
    fn test_catalog_feature_gated_backends() {
        // ML backends should require a feature
        let ml_names = [
            "bert_onnx",
            "gliner",
            "nuner",
            "gliner_multitask",
            "w2ner",
            "candle",
        ];
        for name in ml_names {
            if let Some(info) = BackendInfo::by_name(name) {
                assert!(info.feature.is_some(), "{} should be feature-gated", name);
            }
        }
    }

    #[test]
    fn test_catalog_always_available_backends() {
        // Statistical/heuristic backends should not require features
        let always_names = ["pattern", "heuristic", "crf", "hmm"];
        for name in always_names {
            if let Some(info) = BackendInfo::by_name(name) {
                assert!(
                    info.feature.is_none(),
                    "{} should be always available (no feature gate)",
                    name
                );
            }
        }
    }

    #[test]
    fn test_catalog_recommended_models_nonempty_for_non_wip() {
        // For Beta/Stable backends, recommended_models[0] (when present) must be a
        // non-empty model id. Stops empty/whitespace-only string regressions.
        for info in BACKEND_CATALOG {
            if matches!(info.status, BackendStatus::WIP) {
                continue;
            }
            if let Some(first) = info.recommended_models.first() {
                assert!(
                    !first.trim().is_empty(),
                    "{}: recommended_models[0] is empty/whitespace",
                    info.name
                );
            }
        }
    }

    #[test]
    fn test_catalog_aligned_with_lib_constants() {
        // For backends whose default model is encoded as a `crate::models::*` constant,
        // the catalog's first recommended model must match. Replacing the literal in
        // the catalog with the const ref guarantees this at compile time. This test
        // documents (and detects regressions in) the small set of backends where the
        // catalog still uses literals because the constant points at a different repo.
        let pairs: &[(&str, &str)] = &[
            ("gliner", crate::models::GLINER),
            ("gliner_onnx", crate::models::GLINER),
            ("bert_onnx", crate::models::BERT_ONNX),
            ("gliner_multitask", crate::models::GLINER_MULTITASK),
            ("w2ner", crate::models::W2NER),
            ("deberta_v3", crate::models::DEBERTA_V3),
            ("biomedical", crate::models::BIOMEDICAL),
            ("gliner_candle", crate::models::GLINER_CANDLE),
            ("nuner", crate::models::NUNER),
            ("candle_ner", crate::models::CANDLE),
            ("gliner_poly", crate::models::GLINER_POLY),
            ("gliner_pii", crate::models::GLINER_PII),
            ("gliner_relex", crate::models::GLINER_RELEX),
        ];
        for (name, expected) in pairs {
            let info = BackendInfo::by_name(name)
                .unwrap_or_else(|| panic!("backend '{}' missing from catalog", name));
            let first = info
                .recommended_models
                .first()
                .unwrap_or_else(|| panic!("'{}': empty recommended_models", name));
            assert_eq!(
                *first, *expected,
                "'{}': catalog recommended_models[0] does not match crate::models constant",
                name
            );
        }
    }

    #[test]
    fn test_catalog_zero_shot_backends() {
        // Known zero-shot backends
        let zs_names = [
            "gliner",
            "nuner",
            "gliner_multitask",
            "gliner_poly",
            "gliner_pii",
        ];
        for name in zs_names {
            if let Some(info) = BackendInfo::by_name(name) {
                assert!(info.zero_shot, "{} should be zero-shot", name);
            }
        }
    }

    #[test]
    fn test_catalog_recommended_models_not_empty_for_ml() {
        for info in BACKEND_CATALOG {
            // heuristic_fr is feature-gated but pattern-based: it downloads
            // no models, so the ML invariant below does not apply to it.
            if info.name == "heuristic_fr" {
                continue;
            }
            if info.feature.is_some() && info.status != BackendStatus::WIP {
                assert!(
                    !info.recommended_models.is_empty(),
                    "{} (status={}) should have recommended models",
                    info.name,
                    info.status
                );
            }
        }
    }

    #[test]
    fn test_by_name_returns_correct_entry() {
        let gliner = BackendInfo::by_name("gliner").unwrap();
        assert!(gliner.zero_shot);
        assert_eq!(gliner.feature, Some("onnx"));
    }

    #[test]
    #[cfg(feature = "gliner2-fastino")]
    fn catalog_includes_gliner2_fastino_wip() {
        let entry = BACKEND_CATALOG
            .iter()
            .find(|b| b.name == "gliner2_fastino")
            .expect("gliner2_fastino missing from catalog");
        assert_eq!(entry.feature, Some("gliner2-fastino"));
        assert!(matches!(entry.status, BackendStatus::WIP));
        assert!(entry.zero_shot);
        assert!(entry
            .recommended_models
            .contains(&crate::backends::gliner2_fastino::SUPPORTED_GLINER2_FASTINO_MODEL));
    }
}
