//! Conditional Random Field (CRF) NER backend.
//!
//! Implements classical statistical NER using CRF sequence labeling.
//! This provides a lightweight, interpretable baseline that requires no
//! external dependencies or GPU acceleration.
//!
//! # History
//!
//! CRF-based NER was a common baseline throughout the 2000s (pre-neural sequence labeling):
//! - Lafferty et al. 2001: Introduced CRFs for sequence labeling (ICML)
//! - McCallum & Li 2003: Applied CRFs to NER
//! - Stanford NER (2003-2014): CRF-based, still widely used
//! - State-of-art until neural methods (BiLSTM-CRF, 2015+)
//!
//! # Why CRF Beat Previous Methods
//!
//! CRFs solved the **label bias problem** that plagued MEMMs (Maximum Entropy
//! Markov Models, McCallum et al. 2000):
//!
//! ```text
//! Label Bias: In MEMMs, states with few successors effectively ignore
//! observations. Transition scores are conditional on current state,
//! so low-entropy states "absorb" probability mass regardless of input.
//!
//! HMM:   Generative model     P(x,y) = P(y) × P(x|y)
//! MEMM:  Local discriminative P(y_t|y_{t-1}, x)  ← label bias here
//! CRF:   Global discriminative P(y|x) = (1/Z) exp(∑ features × weights)
//!                                       ↑ normalizes over entire sequence
//! ```
//!
//! CRF models the conditional probability of the entire label sequence given
//! the observation sequence, using global normalization:
//!
//! ```text
//! P(y|x) = (1/Z(x)) × exp( ∑_t ∑_k λ_k × f_k(y_t, y_{t-1}, x, t) )
//!
//! where:
//!   - Z(x) is the partition function (normalizer)
//!   - f_k are feature functions
//!   - λ_k are learned weights
//! ```
//!
//! # References
//!
//! - Lafferty, McCallum, Pereira (2001): "Conditional Random Fields:
//!   Probabilistic Models for Segmenting and Labeling Sequence Data" (ICML)
//! - McCallum & Li (2003): "Early Results for Named Entity Recognition with
//!   Conditional Random Fields, Feature Induction and Web-Enhanced Lexicons"
//! - Finkel, Grenager, Manning (2005): "Incorporating Non-local Information
//!   into Information Extraction Systems by Gibbs Sampling" (ACL)
//!
//! # See Also
//!
//! - Historical NER baselines (HMM/CRF-era sequence models)
//!
//! # Feature Templates
//!
//! The CRF uses the following feature templates (matching `train_crf_weights.py`):
//!
//! ```text
//! - bias           : Always-on feature for label-specific bias
//! - word.lower     : Lowercased current word
//! - word.shape     : Word shape pattern (Xx, X, x, 0, etc.)
//! - word.isdigit   : Whether word is all digits
//! - word.istitle   : Whether word is titlecased
//! - word.isupper   : Whether word is all uppercase
//! - prefix{2,3}    : First 2-3 characters
//! - suffix{2,3}    : Last 2-3 characters
//! - -1:word.*      : Previous word features
//! - +1:word.*      : Next word features
//! - BOS/EOS        : Sentence boundary markers
//! ```
//!
//! # Trained Parameters
//!
//! Hub weights in `crf_weights.json` (28k features) are trained via `python-crfsuite`
//! on WikiANN EN (15k sentences, L1=0.1, L2=0.1, 100 iterations). Includes shape, affix,
//! casing, context features, and transition weights. Word identity features are limited
//! to a top-2000 vocab to keep the file shippable. Labels: PER, ORG, LOC.
//!
//! To retrain on a different dataset:
//! ```sh
//! uv run scripts/train_crf_weights.py --dataset <hf_dataset> --config <config>
//! ```
//!
//! Native default builds fetch the pinned English checkpoint on first use.
//! Set `ANNO_CRF_MODEL_PATH` to use a different local checkpoint. Builds without
//! Hub weights support require an explicit checkpoint.
//!
//! # Usage
//!
//! ```no_run
//! use anno::{CrfNER, Model};
//!
//! let ner = CrfNER::from_env()?;
//! let entities = ner.extract_entities("John Smith works at Google", None)?;
//! # Ok::<(), anno::Error>(())
//! ```
//!
//! # Training Weights
//!
//! The trainer defaults to WikiANN English. For a full fitted checkpoint with
//! explicit runtime tokenization, use
//!
//! ```bash
//! uv run scripts/train_crf_weights.py --checkpoint-format anno-crf-v2 --tokenization whitespace --out-weights fitted.json
//! ```
//!
//! Load the resulting JSON with [`CrfNER::with_weights`]. V2 preserves every
//! fitted coefficient, the trained label order, and the trainer's character
//! features. [`CrfNER::tag_text`] returns the raw BIO path on checkpoint tokens.
//! [`CrfNER::tag_tokens`] accepts caller-supplied boundaries. Entity extraction
//! converts BIO tags to spans and applies the backend's sentence clipping.
//!
//! # Advantages Over Neural Methods
//!
//! - **Interpretable**: Features and weights are human-readable
//! - **Fast training**: CPU-only training; typically faster to iterate than neural training loops
//! - **No dependencies**: Pure Rust, no ONNX/Candle required
//! - **Deterministic**: Same input always produces same output
//! - **Small footprint**: Small weights file compared to ML model artifacts

use crate::{Entity, EntityType, Language, Model, Result};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Token boundaries presented to a CRF checkpoint.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum CrfTokenization {
    /// Keep each whitespace-delimited token intact. Legacy weight tables use this policy.
    #[default]
    Whitespace,
    /// Group runs of Unicode letters, numbers and underscores. Emit each remaining
    /// non-whitespace character as its own token.
    WordPunct,
    /// Refine word/punctuation boundaries by emitting each Unicode Script=Han scalar
    /// as a token. The locked regex-syntax tables use Unicode 16.0.
    WordPunctHan,
}

impl CrfTokenization {
    fn tokens(self, text: &str) -> Vec<&str> {
        let expression = match self {
            Self::Whitespace => return CrfNER::tokenize(text),
            Self::WordPunct => {
                static TOKEN: OnceLock<regex::Regex> = OnceLock::new();
                TOKEN.get_or_init(|| {
                    regex::Regex::new(r"[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]")
                        .expect("valid CRF word/punctuation expression")
                })
            }
            Self::WordPunctHan => {
                static TOKEN: OnceLock<regex::Regex> = OnceLock::new();
                TOKEN.get_or_init(|| {
                    regex::Regex::new(r"[[\p{L}\p{N}_]--[\p{sc=Han}]]+|[^\s]")
                        .expect("valid CRF Han word/punctuation expression")
                })
            }
        };
        expression.find_iter(text).map(|m| m.as_str()).collect()
    }
}

/// CRF-based NER model.
///
/// Uses hand-crafted features and sequence labeling for named entity recognition.
/// This is a pure-Rust implementation that doesn't require external libraries.
pub struct CrfNER {
    /// Feature weights learned during training (or loaded from file)
    weights: HashMap<String, f64>,
    tokenization: CrfTokenization,
    scoring: CrfScoring,
    version: String,
    /// Entity type gazetteer lists
    gazetteers: HashMap<EntityType, Vec<String>>,
    /// Label set (BIO tagging)
    labels: Vec<String>,
    /// Feature templates
    templates: Vec<FeatureTemplate>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CrfScoring {
    Legacy,
    Fitted,
}

impl CrfNER {
    /// Apply the checkpoint tokenizer and predict one BIO label per source token.
    /// Token slices borrow the original text and precede any span postprocessing.
    pub fn tag_text<'a>(&self, text: &'a str) -> Vec<(&'a str, String)> {
        let tokens = self.tokenization.tokens(text);
        let labels = self.tag_tokens(&tokens);
        tokens.into_iter().zip(labels).collect()
    }

    /// Predict one BIO label per supplied token, in input order, before entity
    /// projection and sentence-boundary clipping. The caller owns segmentation.
    pub fn tag_tokens(&self, tokens: &[&str]) -> Vec<String> {
        self.viterbi_decode(tokens)
    }
}

/// Feature template for CRF
#[derive(Debug, Clone)]
pub enum FeatureTemplate {
    /// Current word
    Word,
    /// Word at offset
    WordAt(i32),
    /// Word shape (Xx, XX, x, 0)
    Shape,
    /// Shape at offset
    ShapeAt(i32),
    /// Prefix of length n
    Prefix(usize),
    /// Suffix of length n
    Suffix(usize),
    /// Is in gazetteer for entity type
    InGazetteer(EntityType),
    /// Previous label
    PrevLabel,
    /// Bigram: current + previous label
    LabelBigram,
    /// Word + Label combination
    WordLabel,
}

mod algorithm;

/// A period after a single uppercase letter can be part of a name or a dotted
/// initialism. Inspect the source rather than the model's tokenizer: publisher
/// tokens can split off the final period in forms such as `U.S .`.
fn follows_initial(prefix: &str) -> bool {
    static INITIAL: OnceLock<regex::Regex> = OnceLock::new();
    let initial = INITIAL.get_or_init(|| {
        regex::Regex::new(r"(?:^|[^\p{L}\p{M}\p{N}_])[\p{Lu}\p{Lt}]\p{M}*$")
            .expect("valid initial pattern")
    });
    let prefix = prefix.trim_end_matches(|c: char| c.is_whitespace() && !is_line_break(c));
    initial.is_match(prefix.rsplit(char::is_whitespace).next().unwrap_or(""))
}

fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\r' | '\n' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
    )
}

/// Return character offsets of likely sentence-ending punctuation. Within a
/// line, an initial's period alone is insufficient evidence to cut a decoded
/// span. A line break supplies independent evidence for the boundary.
fn sentence_boundary_offsets(text: &str) -> Vec<usize> {
    text.char_indices()
        .enumerate()
        .filter_map(|(offset, (byte, mark))| {
            if !matches!(mark, '.' | '!' | '?') {
                return None;
            }
            let after = &text[byte + 1..];
            let rest = after.trim_start();
            let whitespace = &after[..after.len() - rest.len()];
            if whitespace.is_empty() || !rest.starts_with(char::is_uppercase) {
                return None;
            }
            if mark == '.' && !whitespace.contains(is_line_break) && follows_initial(&text[..byte])
            {
                return None;
            }
            Some(offset)
        })
        .collect()
}

/// Clip an entity at its first inferred sentence boundary using source offsets.
fn clip_entities_at_sentence_boundaries(text: &str, entities: &mut Vec<Entity>) {
    let boundaries = sentence_boundary_offsets(text);
    if boundaries.is_empty() {
        return;
    }

    let offsets = crate::offset::SpanConverter::new(text);
    entities.retain_mut(|e| {
        let Some(&boundary) = boundaries.iter().find(|&&b| e.start() < b && b < e.end()) else {
            return true;
        };
        let start = offsets.char_to_byte(e.start());
        let end = offsets.char_to_byte(boundary);
        let clipped = text[start..end].trim_end();
        if clipped.is_empty() {
            return false;
        }
        e.set_end(offsets.byte_to_char(start + clipped.len()));
        e.text = clipped.to_owned();
        true
    });
}

// CRF algorithm: feature extraction, Viterbi decoding, weight loading (see algorithm.rs).
impl Model for CrfNER {
    fn extract_entities(&self, text: &str, _language: Option<Language>) -> Result<Vec<Entity>> {
        if text.trim().is_empty() {
            return Ok(vec![]);
        }

        let tokens = self.tokenization.tokens(text);
        if tokens.is_empty() {
            return Ok(vec![]);
        }

        let labels = self.tag_tokens(&tokens);
        let mut entities = self.labels_to_entities(text, &tokens, &labels);

        clip_entities_at_sentence_boundaries(text, &mut entities);

        Ok(entities)
    }

    fn supported_types(&self) -> Vec<EntityType> {
        let mut types = Vec::new();
        for label in &self.labels {
            if label.starts_with("B-")
                || (self.scoring == CrfScoring::Fitted && label.starts_with("I-"))
            {
                let kind = EntityType::from_label(label);
                if !types.contains(&kind) {
                    types.push(kind);
                }
            }
        }
        types
    }

    fn is_available(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "crf"
    }

    fn version(&self) -> String {
        self.version.clone()
    }

    fn description(&self) -> &'static str {
        "CRF-based NER (classical statistical method)"
    }

    fn capabilities(&self) -> crate::ModelCapabilities {
        crate::ModelCapabilities::default()
    }
}

#[cfg(test)]
mod checkpoint_tests;
#[cfg(test)]
mod han_tests;
#[cfg(test)]
mod tests;
