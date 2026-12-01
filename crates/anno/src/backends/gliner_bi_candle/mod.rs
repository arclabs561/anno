//! GLiNER bi-encoder span model on Candle (pure Rust, native and wasm32).
//!
//! Implements the `gliner` 0.2.x `BiEncoderSpanModel` with `span_mode: markerV0`, the
//! architecture of the GLiNER Bi v2 checkpoints (`knowledgator/gliner-bi-{edge,small,
//! base,large}-v2.0`): a ModernBERT (Ettin) text encoder and a separate BERT
//! (sentence-transformers) label encoder. Only `gliner-bi-edge-v2.0` has been checked
//! against a reference.
//!
//! # Architecture
//!
//! ```text
//!   words of the passage                       each label on its own
//!   [CLS] word1 word2 ... [SEP]                [CLS] label [SEP]
//!            |                                         |
//!   [ModernBERT text encoder]                  [BERT label encoder]
//!            |                                         |
//!   first subtoken of each word                mean over the label's tokens
//!            |                                         |
//!   [markerV0 span layer]                      [prompt_rep_layer]
//!            \                                        /
//!             +------ sigmoid(span · label) ---------+
//!                             |
//!                greedy non-overlapping decoding
//! ```
//!
//! Label embeddings do not depend on the passage. [`GLiNERBiCandle::encode_labels`]
//! computes them once, and [`GLiNERBiCandle::extract_with_label_embeddings`] reuses them;
//! [`GLiNERBiCandle::extract`] also keeps the most recent label list encoded.
//!
//! The checkpoints also store LSTM weights (`rnn.lstm.*`). `gliner` 0.2.30's
//! `BiEncoderSpanModel` does not apply them, and neither does this backend.
//!
//! Words follow GLiNER's splitter (`\w+(?:[-_]\w+)*|\S`). Weights may be stored as F32,
//! F16 or BF16 safetensors; computation is F32.
//!
//! # Example
//!
//! ```rust,ignore
//! use anno::backends::gliner_bi_candle::GLiNERBiCandle;
//!
//! let model = GLiNERBiCandle::from_pretrained("knowledgator/gliner-bi-edge-v2.0")?;
//! let labels = model.encode_labels(&["person", "vessel", "place"])?;
//! for passage in passages {
//!     let entities = model.extract_with_label_embeddings(passage, &labels, 0.5)?;
//! }
//! ```

use crate::backends::gliner_candle::best_device;
use crate::{Entity, EntityType, Error, Language, Result};
use candle_core::{DType, Device, Tensor, D};
use tokenizers::Tokenizer;

mod bert;
mod inference;
mod modernbert;

pub use inference::{GLiNERBiCandle, LabelEmbeddings};

const DEFAULT_LABELS: &[&str] = &[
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
];

impl crate::Model for GLiNERBiCandle {
    fn extract_entities(&self, text: &str, _language: Option<Language>) -> Result<Vec<Entity>> {
        self.extract(text, DEFAULT_LABELS, 0.5)
    }

    fn supported_types(&self) -> Vec<EntityType> {
        DEFAULT_LABELS
            .iter()
            .map(|label| inference::map_label(label))
            .collect()
    }

    fn is_available(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "GLiNER-Bi-Candle"
    }

    fn description(&self) -> &'static str {
        "Zero-shot NER with the GLiNER bi-encoder span model (pure Rust Candle)"
    }

    fn as_zero_shot(&self) -> Option<&dyn crate::backends::inference::ZeroShotNER> {
        Some(self)
    }
}

impl crate::backends::inference::ZeroShotNER for GLiNERBiCandle {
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
        self.extract(text, descriptions, threshold)
    }

    fn default_types(&self) -> &[&'static str] {
        &["person", "organization", "location", "date", "event"]
    }
}

#[cfg(test)]
mod tests;
