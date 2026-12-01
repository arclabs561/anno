//! GLiNER uni-encoder span model on Candle (pure Rust, native and wasm32).
//!
//! Implements the `gliner` 0.2.x `UniEncoderSpanModel` with `span_mode: markerV0`, the
//! architecture of `urchade/gliner_small-v2.1` and the other DeBERTa-based GLiNER v2.x
//! checkpoints.
//!
//! # Architecture
//!
//! ```text
//! [CLS] <<ENT>> label1 <<ENT>> label2 ... <<SEP>> word1 word2 ... [SEP]
//!                         |
//!                  [DeBERTa-v3 encoder]
//!                         |
//!                 [projection 768 -> 512]
//!                 /                    \
//!   <<ENT>> states                      first subtoken of each word
//!         |                                         |
//!  [prompt_rep_layer]                           [BiLSTM]
//!         |                                         |
//!         |                         [markerV0 span layer: start/end MLPs, out MLP]
//!         \                                        /
//!          +---- sigmoid(span · label) ------------+
//!                         |
//!            greedy non-overlapping decoding
//! ```
//!
//! Words follow GLiNER's splitter (`\w+(?:[-_]\w+)*|\S`). Weights may be stored as F32,
//! F16 or BF16 safetensors; computation is F32.
//!
//! # Devices
//!
//! - **CPU**: native and `wasm32-unknown-unknown`
//! - **Metal** (Apple Silicon): `cargo build --features candle,metal`
//! - **CUDA** (NVIDIA): `cargo build --features candle,cuda`
//!
//! # Example
//!
//! ```rust,ignore
//! use anno::backends::gliner_candle::GLiNERCandle;
//!
//! let model = GLiNERCandle::from_pretrained("urchade/gliner_small-v2.1")?;
//! let entities = model.extract(
//!     "Steve Jobs founded Apple in California.",
//!     &["person", "organization", "location"],
//!     0.5,
//! )?;
//! ```

use crate::{Entity, EntityType, Error, Language, Result};
#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
use std::path::{Path, PathBuf};

#[cfg(feature = "candle")]
use {
    candle_core::{DType, Device, Tensor, D},
    tokenizers::Tokenizer,
};

// =============================================================================
// Device Selection
// =============================================================================

/// Get the best available compute device.
#[cfg(feature = "candle")]
pub fn best_device() -> Result<Device> {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        if let Ok(device) = Device::new_metal(0) {
            log::info!("[GLiNER-Candle] Using Metal GPU");
            return Ok(device);
        }
    }

    #[cfg(feature = "cuda")]
    {
        if let Ok(device) = Device::new_cuda(0) {
            log::info!("[GLiNER-Candle] Using CUDA GPU");
            return Ok(device);
        }
    }

    log::info!("[GLiNER-Candle] Using CPU");
    Ok(Device::Cpu)
}

#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
mod convert;
#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
pub(crate) use convert::convert_pytorch_to_safetensors;

#[cfg(feature = "candle")]
mod deberta;
#[cfg(feature = "candle")]
mod inference;
#[cfg(feature = "candle")]
pub(crate) mod layers;
#[cfg(feature = "candle")]
pub(crate) mod prompt;

#[cfg(feature = "candle")]
pub use inference::GLiNERCandle;

const DEFAULT_GLINER_LABELS: &[&str] = &[
    "person",
    "organization",
    "location",
    "date",
    "time",
    "money",
    "percent",
    "product",
    "event",
    "facility",
    "work_of_art",
    "law",
    "language",
];

#[cfg(feature = "candle")]
impl crate::Model for GLiNERCandle {
    fn extract_entities(&self, text: &str, _language: Option<Language>) -> Result<Vec<Entity>> {
        // Threshold 0.5 matches the ONNX GLiNER default (same underlying model)
        self.extract(text, DEFAULT_GLINER_LABELS, 0.5)
    }

    fn supported_types(&self) -> Vec<EntityType> {
        DEFAULT_GLINER_LABELS
            .iter()
            .map(|label| Self::map_label(label))
            .collect()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "GLiNER-Candle"
    }

    fn description(&self) -> &'static str {
        "Zero-shot NER with the GLiNER uni-encoder span model (pure Rust Candle)"
    }

    fn as_zero_shot(&self) -> Option<&dyn crate::backends::inference::ZeroShotNER> {
        Some(self)
    }
}

#[cfg(feature = "candle")]
impl crate::backends::inference::ZeroShotNER for GLiNERCandle {
    fn extract_with_types(
        &self,
        text: &str,
        entity_types: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        self.extract(text, entity_types, threshold)
    }

    fn extract_with_descriptions(
        &self,
        text: &str,
        descriptions: &[&str],
        threshold: f32,
    ) -> Result<Vec<Entity>> {
        // GLiNER can use descriptions directly as label text
        self.extract(text, descriptions, threshold)
    }

    fn default_types(&self) -> &[&'static str] {
        &["person", "organization", "location", "date", "event"]
    }
}

// =============================================================================
// Non-candle stub (struct + Model + ZeroShotNER)
// =============================================================================

crate::backends::macros::define_feature_stub! {
    struct GLiNERCandle;
    feature = "candle";
    name = "GLiNER-Candle (unavailable)";
    description = "Zero-shot NER with Candle - requires 'candle' feature";
    error_msg = "GLiNER-Candle requires the 'candle' feature";
    methods {
        /// Load from pretrained (requires candle feature).
        pub fn from_pretrained(_model_id: &str) -> crate::Result<Self> {
            Self::new("")
        }

        /// Load from byte-backed assets (requires candle feature).
        pub fn from_assets(
            _model_name: &str,
            _config: &[u8],
            _tokenizer: &[u8],
            _weights: Vec<u8>,
        ) -> crate::Result<Self> {
            Self::new("")
        }

        /// Load from byte-backed assets with an encoder config (requires candle feature).
        pub fn from_assets_with_encoder_config(
            _model_name: &str,
            _config: &[u8],
            _encoder_config: Option<&[u8]>,
            _tokenizer: &[u8],
            _weights: Vec<u8>,
        ) -> crate::Result<Self> {
            Self::new("")
        }
    }
    impls {
        ZeroShotNER,
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests;
