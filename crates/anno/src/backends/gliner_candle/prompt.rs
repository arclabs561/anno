//! Text-side preprocessing and span decoding for the uni-encoder GLiNER model.
//!
//! These functions mirror `gliner` 0.2.x (`WhitespaceTokenSplitter`, the
//! `<<ENT>> label … <<SEP>> words` prompt, first-subtoken word pooling and
//! `greedy_search` with `flat_ner=True`). They hold no model weights, so they are
//! tested directly.

use super::*;
use crate::backends::inference::span::ScoredSpan;

/// Byte ranges of GLiNER words: `\w+(?:[-_]\w+)*|\S`.
pub(crate) fn split_words(text: &str) -> Vec<std::ops::Range<usize>> {
    crate::backends::inference::span::gliner_word_ranges(text).collect()
}

/// A tokenised GLiNER prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Prompt {
    /// Token ids including the tokenizer's special tokens.
    pub ids: Vec<u32>,
    /// Token index of each `<<ENT>>` marker, one per label in label order.
    pub label_positions: Vec<u32>,
    /// Token index of each word's first subtoken; `None` if the tokenizer produced no
    /// token for that word.
    pub word_positions: Vec<Option<u32>>,
}

/// Tokenise `<<ENT>> label₁ <<ENT>> label₂ … <<SEP>> word₁ word₂ …` as pre-split words.
pub(crate) fn build_prompt(
    tokenizer: &Tokenizer,
    ent_token: &str,
    sep_token: &str,
    ent_id: u32,
    labels: &[&str],
    words: &[&str],
) -> Result<Prompt> {
    let mut seq: Vec<&str> = Vec::with_capacity(labels.len() * 2 + 1 + words.len());
    for label in labels {
        seq.push(ent_token);
        seq.push(label);
    }
    seq.push(sep_token);
    let prompt_words = seq.len();
    seq.extend_from_slice(words);

    let enc = tokenizer
        .encode(seq, true)
        .map_err(|e| Error::Parse(format!("GLiNER tokenization: {e}")))?;
    let ids = enc.get_ids().to_vec();
    let word_ids = enc.get_word_ids();

    let mut label_positions = Vec::with_capacity(labels.len());
    let mut word_positions = vec![None; words.len()];
    let mut prev = None;
    for (i, (&id, &w)) in ids.iter().zip(word_ids).enumerate() {
        // Only markers that come from the marker words count; a label whose text
        // happens to tokenise to the marker id must not shift the label axis.
        if id == ent_id && w.is_some_and(|w| (w as usize) < prompt_words && w % 2 == 0) {
            label_positions.push(i as u32);
        }
        if let Some(w) = w {
            let w = w as usize;
            if prev != Some(w) && w >= prompt_words {
                let slot = &mut word_positions[w - prompt_words];
                if slot.is_none() {
                    *slot = Some(i as u32);
                }
            }
        }
        prev = w.map(|w| w as usize);
    }
    if label_positions.len() != labels.len() {
        return Err(Error::Parse(format!(
            "GLiNER prompt has {} {ent_token} markers for {} labels; \
             the tokenizer must keep {ent_token} as one added token",
            label_positions.len(),
            labels.len()
        )));
    }
    Ok(Prompt {
        ids,
        label_positions,
        word_positions,
    })
}

/// Inclusive `(start, end)` word pairs in GLiNER's span grid order, padded with `(0, 0)`.
pub(crate) fn span_grid(num_words: usize, max_width: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = Vec::with_capacity(num_words * max_width);
    let mut ends = Vec::with_capacity(num_words * max_width);
    for i in 0..num_words {
        for w in 0..max_width {
            let valid = i + w < num_words;
            starts.push(if valid { i as u32 } else { 0 });
            ends.push(if valid { (i + w) as u32 } else { 0 });
        }
    }
    (starts, ends)
}

/// Candidate spans whose probability exceeds `threshold`.
///
/// `probs` is laid out `[num_words, max_width, num_labels]`.
pub(crate) fn candidates(
    probs: &[f32],
    num_words: usize,
    max_width: usize,
    num_labels: usize,
    threshold: f32,
) -> Vec<ScoredSpan> {
    let mut out = Vec::new();
    for start in 0..num_words {
        for w in 0..max_width {
            let end = start + w;
            if end >= num_words {
                break;
            }
            let row = (start * max_width + w) * num_labels;
            for (class_idx, &score) in probs[row..row + num_labels].iter().enumerate() {
                if score > threshold {
                    out.push(ScoredSpan {
                        start_word: start,
                        end_word: end,
                        class_idx,
                        score,
                    });
                }
            }
        }
    }
    out
}

/// GLiNER `greedy_search(flat_ner=True, multi_label=False)`: keep the highest-scoring
/// spans that do not overlap a kept span, then order by start word.
pub(crate) fn greedy_flat(mut spans: Vec<ScoredSpan>) -> Vec<ScoredSpan> {
    // A stable sort keeps the grid order among equal scores, like Python's `sorted`.
    spans.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<ScoredSpan> = Vec::new();
    for s in spans {
        if kept
            .iter()
            .all(|k| s.end_word < k.start_word || s.start_word > k.end_word)
        {
            kept.push(s);
        }
    }
    kept.sort_by_key(|s| (s.start_word, s.end_word));
    kept
}
