//! Filesystem-only preflight for CLI model routing.
use super::super::parser::ModelBackend;
use serde::Serialize;

pub(super) fn extract_candidates(_custom_schema: bool, relations: bool) -> Vec<ModelBackend> {
    use ModelBackend::*;
    if relations {
        return vec![
            Glinerel72m,
            #[cfg(feature = "onnx-local")]
            GlinerRelex,
        ];
    }
    let mut candidates = Vec::new();
    #[cfg(feature = "onnx-local")]
    if !_custom_schema {
        candidates.push(BertOnnx);
        // NuNER is a useful general fallback when its weights are already present.
        if preflight(Nuner, false, false).local_assets == "present" {
            candidates.push(Nuner);
        }
        candidates.push(Gliner);
    }
    #[cfg(feature = "candle")]
    if !_custom_schema {
        candidates.push(CandleNer);
    }
    candidates.extend([OtterCross, OtterBi, Glinerel72m]);
    #[cfg(feature = "gliner2-fastino")]
    candidates.push(Gliner25);
    #[cfg(feature = "onnx-local")]
    {
        if _custom_schema {
            candidates.push(Gliner);
        }
        candidates.push(GlinerPoly);
    }
    #[cfg(feature = "candle")]
    candidates.push(GlinerCandle);
    // Keep the preference order within each group, and use prepared assets before a download.
    candidates
        .sort_by_cached_key(|model| preflight(*model, false, false).local_assets != "present");
    candidates
}

pub(super) fn general_model_setup() -> &'static str {
    if cfg!(feature = "onnx") {
        "Run 'anno models download bert-onnx' before going offline."
    } else if cfg!(feature = "candle") {
        "Run 'anno models download candle-ner' before going offline to prepare dslim/bert-base-NER."
    } else if cfg!(feature = "onnx-local") {
        "Populate the ONNX cache with 'hf download protectai/bert-base-NER-onnx' before going offline."
    } else {
        "Prepare a worker checkpoint from 'anno models checkpoints', or build with 'onnx' or 'candle' for native inference."
    }
}

pub(super) enum PrivacyRoute {
    Contacts,
    Structured,
    Entities(Option<ModelBackend>),
}

pub(super) fn privacy_route(model: Option<ModelBackend>, categories: &[String]) -> PrivacyRoute {
    if let Some(explicit) = specific_backend(model) {
        PrivacyRoute::Entities(Some(explicit))
    } else if categories.is_empty() || categories.iter().any(|s| s.eq_ignore_ascii_case("PERSON")) {
        PrivacyRoute::Entities(None)
    } else if categories.iter().all(|s| s.eq_ignore_ascii_case("CONTACT")) {
        PrivacyRoute::Contacts
    } else {
        PrivacyRoute::Structured
    }
}

/// A caller can request automatic routing explicitly or leave the selector unset.
pub(super) fn specific_backend(model: Option<ModelBackend>) -> Option<ModelBackend> {
    model.filter(|backend| !matches!(backend, ModelBackend::Auto))
}

#[derive(Serialize)]
pub(super) struct Preflight {
    pub model: &'static str,
    pub eligible: bool,
    pub local_assets: &'static str,
    pub reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_override: Option<String>,
}

type AssetCheck = (bool, &'static str, &'static str);

fn local(present: bool, reason: &'static str) -> AssetCheck {
    let state = if present { "present" } else { "missing" };
    (present, state, reason)
}

fn hub(present: bool, eligible: bool) -> AssetCheck {
    if present {
        (true, "present", "Checkpoint files found locally.")
    } else if eligible {
        (
            true,
            "missing",
            "Inference may acquire missing checkpoint files from the Hub.",
        )
    } else {
        (
            false,
            "missing",
            "Checkpoint files are missing and downloads are disabled.",
        )
    }
}

fn worker_assets(model: ModelBackend, explicit: bool, configured: bool) -> AssetCheck {
    use anno_eval::eval::backend_factory::BackendFactory;
    let canonical = model.name().replace('-', "_");
    let present = BackendFactory::optional_model_files_available(&canonical) == Some(true);
    if configured {
        return local(
            present,
            if present {
                "Configured checkpoint files passed preflight. Worker startup is unchecked."
            } else {
                "The configured directory is missing required checkpoint files."
            },
        );
    }
    if explicit && matches!(model, ModelBackend::Glinerel72m) {
        return hub(present, !anno::env::model_downloads_disabled());
    }
    let state = if present {
        "cached_unconfigured"
    } else {
        "unconfigured"
    };
    (
        false,
        state,
        "This route requires the worker checkpoint directory to be configured.",
    )
}

pub(super) fn preflight(model: ModelBackend, explicit: bool, joint: bool) -> Preflight {
    check_assets(model, explicit, joint, model.checkpoint_override())
}

#[cfg(feature = "onnx-local")]
pub(super) fn stacked_layer_preflight(model: ModelBackend) -> Preflight {
    // The stock stack loads compiled checkpoint IDs even when an explicit selector is configured.
    check_assets(model, false, false, None)
}

fn check_assets(
    model: ModelBackend,
    explicit: bool,
    _joint: bool,
    checkpoint_override: Option<std::ffi::OsString>,
) -> Preflight {
    use ModelBackend::*;
    let configured = checkpoint_override.is_some();
    let (eligible, assets, reason) = match model {
        OtterCross | OtterBi | Kniv | Glinerel72m => worker_assets(model, explicit, configured),
        #[cfg(feature = "onnx-local")]
        BertOnnx => {
            let id = checkpoint_override
                .as_deref()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or(anno::DEFAULT_BERT_ONNX_MODEL);
            hub(
                anno::BertNEROnnx::cached_assets_available(id),
                anno::BertNEROnnx::model_files_available(id),
            )
        }
        #[cfg(feature = "onnx-local")]
        Nuner => {
            let id = checkpoint_override
                .as_deref()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or(anno::DEFAULT_NUNER_MODEL);
            hub(
                anno::NuNER::cached_assets_available(id),
                anno::NuNER::model_files_available(id),
            )
        }
        #[cfg(feature = "gliner2-fastino")]
        Gliner25 => {
            use anno::backends::gliner25::GLiNER25;
            let present = checkpoint_override
                .as_deref()
                .map(std::path::Path::new)
                .is_some_and(GLiNER25::model_files_available);
            local(present, "GLiNER2.5 requires a local FP32 boundary export.")
        }
        #[cfg(feature = "onnx-local")]
        GlinerRelex if explicit && !_joint => local(
            anno::GLiNEROnnx::relex_entity_export_available(),
            "Entity extraction uses the local GLiNER-RelEx entity graph.",
        ),
        #[cfg(feature = "onnx-local")]
        GlinerRelex => local(
            anno::GLiNEROnnx::relex_joint_export_available(),
            "Joint extraction requires a prepared GLiNER-RelEx graph with the joint export marker.",
        ),
        #[cfg(feature = "onnx-local")]
        Gliner if configured => local(
            checkpoint_override
                .as_deref()
                .map(std::path::Path::new)
                .is_some_and(anno::GLiNEROnnx::local_assets_available),
            "GLINER_MODEL_DIR selects a prepared local GLiNER ONNX directory.",
        ),
        #[cfg(feature = "onnx-local")]
        Gliner | GlinerPii => {
            let id = if matches!(model, Gliner) {
                anno::DEFAULT_GLINER_MODEL
            } else {
                anno::models::GLINER_PII
            };
            hub(
                anno::GLiNEROnnx::cached_assets_available(id),
                anno::GLiNEROnnx::hub_assets_available(id),
            )
        }
        #[cfg(feature = "onnx-local")]
        GlinerPoly => local(
            anno::backends::gliner_poly::GLiNERPoly::local_export_available(),
            "The default GLiNER Poly checkpoint requires a prepared export.",
        ),
        #[cfg(feature = "candle")]
        CandleNer => hub(
            anno::CandleNER::cached_assets_available(anno::models::CANDLE),
            anno::CandleNER::hub_assets_available(anno::models::CANDLE),
        ),
        #[cfg(feature = "candle")]
        GlinerCandle => {
            use anno::backends::gliner_candle::GLiNERCandle;
            let id = anno::DEFAULT_GLINER_CANDLE_MODEL;
            hub(
                GLiNERCandle::cached_assets_available(id),
                GLiNERCandle::hub_assets_available(id),
            )
        }
        #[cfg(feature = "gliner2-fastino")]
        Gliner2Pii => {
            use anno::backends::gliner2_fastino::GLiNER2Fastino;
            let present = GLiNER2Fastino::pii_assets_available();
            if explicit && !configured {
                hub(present, GLiNER2Fastino::pii_model_files_available())
            } else {
                local(present, "This route uses a prepared local PII export.")
            }
        }
        #[cfg(feature = "onnx-local")]
        Adaptner | Biomedical => {
            use anno_eval::eval::backend_factory::BackendFactory;
            let present =
                BackendFactory::optional_model_files_available(model.name()) == Some(true);
            local(present, "This backend requires a local ONNX export.")
        }
        Auto => (
            false,
            "routing_selector",
            "Automatic routing checks assets for each concrete candidate.",
        ),
        Stacked => (
            true,
            "built_in_fallback",
            concat!(
            "The stack includes pattern and heuristic layers. With ONNX it tries BERT and NuNER, ",
            "then GLiNER if neither loads."
        ),
        ),
        #[cfg(feature = "heuristic-fr")]
        HeuristicFr => (true, "built_in", "Uses built-in French rules."),
        UniversalNer => (
            true,
            "external_service",
            "Uses a configured LLM route. The service was not probed.",
        ),
        Ensemble => (
            true,
            "built_in_fallback",
            "Uses optional model components and built-in layers.",
        ),
        Crf if configured => local(
            checkpoint_override.as_deref().map(std::path::Path::new).is_some_and(std::path::Path::is_file),
            "ANNO_CRF_MODEL_PATH selects a local JSON checkpoint. Its contents are validated at startup.",
        ),
        Crf => hub(anno::CrfNER::weights_cached(), anno::CrfNER::weights_available()),
        Pattern | Minimal | Heuristic | HeuristicCrf | Hmm => {
            (true, "built_in", "Uses built-in rules or parameters.")
        }
        _ => (
            true,
            "not_checked",
            "No filesystem preflight is defined for this explicit backend.",
        ),
    };
    Preflight {
        model: model.name(),
        eligible,
        local_assets: assets,
        reason,
        checkpoint_override: checkpoint_override.map(|value| value.to_string_lossy().into_owned()),
    }
}
