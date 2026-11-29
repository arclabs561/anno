//! Token-aligned inner BIO streams for nested gold annotations.

use super::{AnnotatedSentence, DatasetId};
use anno::{Error, Result};

impl AnnotatedSentence {
    pub(super) fn bio_label(&self, token: usize, layer: usize) -> &str {
        match layer.checked_sub(1) {
            None => &self.tokens[token].ner_tag,
            Some(i) => self.inner_bio_layers[i]
                .get(token)
                .map_or("O", String::as_str),
        }
    }

    /// Additional token-aligned BIO streams, from the first inner level inward.
    /// The outer stream remains available through each token's `ner_tag`.
    #[must_use]
    pub fn inner_bio_layers(&self) -> &[Vec<String>] {
        &self.inner_bio_layers
    }

    pub(super) fn with_inner_bio_layers(mut self, layers: Vec<Vec<String>>) -> Result<Self> {
        if layers.is_empty() && self.source_dataset != DatasetId::WojoodPublicSample {
            return Ok(self);
        }
        if layers.iter().any(|layer| layer.len() != self.tokens.len()) {
            return Err(Error::invalid_input(
                "inner BIO layer length differs from token count",
            ));
        }
        self.inner_bio_layers = layers;
        for token in 0..self.tokens.len() {
            let mut parent_outside = false;
            let mut parent_started = false;
            for depth in 0..=self.inner_bio_layers.len() {
                let tag = self.bio_label(token, depth);
                let error = |message: &str| {
                    Error::invalid_input(format!(
                        "token {}, BIO depth {depth}: {message}",
                        token + 1
                    ))
                };
                if tag == "O" {
                    parent_outside = true;
                    continue;
                }
                let (prefix, label) = tag
                    .split_once('-')
                    .ok_or_else(|| error("expected BIO tag"))?;
                if parent_outside || label.is_empty() || !matches!(prefix, "B" | "I") {
                    return Err(error("invalid nested BIO state"));
                }
                if self.source_dataset == DatasetId::WojoodPublicSample
                    && !self.source_dataset.entity_types().contains(&label)
                {
                    return Err(error("unknown Wojood type"));
                }
                if prefix == "I" {
                    let prior = token
                        .checked_sub(1)
                        .map(|previous| self.bio_label(previous, depth));
                    if parent_started
                        || prior.and_then(|t| t.split_once('-')).map(|(_, t)| t) != Some(label)
                    {
                        return Err(error(
                            "continuation crosses a parent boundary or lacks a matching start",
                        ));
                    }
                } else {
                    parent_started = true;
                }
            }
        }
        Ok(self)
    }
}
