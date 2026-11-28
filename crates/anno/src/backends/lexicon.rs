//! Lexicon-based NER backend.
//!
//! Provides exact-match entity lookup using gazetteers/lexicons.
//! Useful for closed-domain entities (stock tickers, medical codes, known catalogs).
//!
//! # Research Context
//!
//! Gazetteers are most valuable when:
//! 1. **Domain is closed**: Fixed, known entity lists
//! 2. **Text is short**: where context is insufficient (see the “gazetteer + neural” literature)
//! 3. **Used as features**: Input to neural model, not final output
//!
//! # Usage
//!
//! ```rust
//! use anno::{Model, LexiconNER};
//! use anno::{HashMapLexicon, EntityType};
//!
//! // Create a domain-specific lexicon
//! let mut lexicon = HashMapLexicon::new("stock_tickers");
//! lexicon.insert("AAPL", EntityType::Organization, 0.99);
//! lexicon.insert("GOOGL", EntityType::Organization, 0.99);
//!
//! // Use as a backend
//! let ner = LexiconNER::new(lexicon);
//! let entities = ner
//!     .extract_entities("AAPL stock rose today.", None)
//!     .unwrap();
//! ```
//!
//! # Integration with StackedNER
//!
//! LexiconNER can be used as a layer in StackedNER for hybrid extraction:
//!
//! ```rust
//! use anno::{Model, StackedNER, RegexNER, LexiconNER};
//! use anno::{HashMapLexicon, EntityCategory, EntityType};
//!
//! let mut lexicon = HashMapLexicon::new("medical_codes");
//! lexicon.insert("ICD-10", EntityType::custom("CODE", EntityCategory::Misc), 0.95);
//!
//! let ner = StackedNER::builder()
//!     .layer(RegexNER::new())           // Structured entities
//!     .layer(LexiconNER::new(lexicon))  // Domain-specific lookup
//!     .build();
//! ```

use crate::core::types::{ByteOffset, ByteSpan, CharOffset, CharSpan};
use crate::{Entity, EntityType, Language, Lexicon, Model, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

/// NER backend that uses exact-match lexicon lookup.
///
/// Scans text for known entities from a lexicon/gazetteer.
/// Best for closed-domain entities where the full list is known.
/// Overlaps favor the longest source span in Unicode scalar values, then the earliest
/// start. Each match disjoint from all higher-priority selections is emitted in source order.
///
/// This is a **library-only** backend with no CLI entry point (`--model lexicon`
/// is not available). Use it programmatically through the [`Model`] trait.
pub struct LexiconNER {
    lexicon: Arc<dyn Lexicon + Send + Sync>,
    case_sensitive: bool,
    /// Minimum word boundary requirement (true = only match whole words)
    word_boundary: bool,
}

impl LexiconNER {
    /// Create a new LexiconNER with the given lexicon.
    pub fn new(lexicon: impl Lexicon + 'static) -> Self {
        Self {
            lexicon: Arc::new(lexicon),
            case_sensitive: false,
            word_boundary: true,
        }
    }

    /// Create with case-sensitive matching.
    pub fn with_case_sensitive(mut self, case_sensitive: bool) -> Self {
        self.case_sensitive = case_sensitive;
        self
    }

    /// Create with word boundary requirement.
    ///
    /// If `true`, only matches whole words (default).
    /// If `false`, matches substrings (e.g., "Apple" matches in "AppleInc").
    pub fn with_word_boundary(mut self, word_boundary: bool) -> Self {
        self.word_boundary = word_boundary;
        self
    }

    /// Get a reference to the underlying lexicon.
    pub fn lexicon(&self) -> &dyn Lexicon {
        self.lexicon.as_ref()
    }
}

impl Model for LexiconNER {
    fn extract_entities(&self, text: &str, language: Option<Language>) -> Result<Vec<Entity>> {
        // Detect if this is a CJK language (no word boundaries)
        let is_cjk = language.is_some_and(|l| l.is_cjk());

        // Helper to check if character is a word boundary marker
        // For CJK: punctuation and whitespace are boundaries
        // For other languages: alphanumeric vs non-alphanumeric
        let is_word_boundary_char = |c: char| -> bool {
            if is_cjk {
                // CJK: punctuation, whitespace, and some CJK punctuation marks
                c.is_whitespace()
                    || matches!(
                        c,
                        '。' | '，' | '、' | '；' | '：' | '？' | '！' | '・' | // CJK punctuation (Chinese/Japanese)
                    '.' | ',' | ';' | ':' | '?' | '!' | '(' | ')' | '[' | ']' | '{' | '}'
                    )
            } else {
                // Non-CJK: non-alphanumeric characters
                !c.is_alphanumeric()
            }
        };

        let mut offsets: Vec<_> = text
            .char_indices()
            .map(|(byte, c)| (ByteOffset::new(byte), is_word_boundary_char(c)))
            .collect();
        let text_len = offsets.len();
        offsets.push((ByteOffset::new(text.len()), true));
        let starts: Vec<_> = (0..text_len)
            .filter(|&start| !self.word_boundary || start == 0 || offsets[start - 1].1)
            .map(CharOffset::new)
            .collect();
        let max_width = self
            .lexicon
            .max_entry_chars()
            .unwrap_or(text_len)
            .min(text_len);
        let mut accepted: BTreeMap<CharOffset, Entity> = BTreeMap::new();

        // Visit every candidate in priority order. Accepted spans never need replacement.
        for width in (1..=max_width).rev() {
            for &start in starts
                .iter()
                .take_while(|start| start.get() <= text_len - width)
            {
                let end = start.get() + width;
                if self.word_boundary && !offsets[end].1 {
                    continue;
                }
                let span = CharSpan::from_offsets(start, CharOffset::new(end));
                // Accepted spans are disjoint. Only the last start before our end can overlap.
                if accepted
                    .range(..span.end)
                    .next_back()
                    .is_some_and(|(_, previous)| previous.end() > span.start.get())
                {
                    continue;
                }
                let bytes = ByteSpan {
                    start: offsets[start.get()].0,
                    end: offsets[end].0,
                };
                let span_text = &text[bytes.to_range()];

                // Try exact match
                // For case-insensitive: we need to check if lexicon has the entry in any case
                // Since Lexicon trait only supports exact lookup, we try both original and lowercase
                // In a production system, consider using a case-normalized lexicon or Aho-Corasick
                let matched = if self.case_sensitive {
                    self.lexicon.lookup(span_text)
                } else {
                    // Try original case first, then lowercase
                    // Note: This assumes lexicon entries are stored in a specific case
                    // For better case-insensitive matching, lexicon should normalize internally
                    self.lexicon
                        .lookup(span_text)
                        .or_else(|| {
                            let lower = span_text.to_lowercase();
                            if lower != span_text {
                                self.lexicon.lookup(&lower)
                            } else {
                                None
                            }
                        })
                        // Also try with first letter capitalized (common pattern)
                        .or_else(|| {
                            let mut capitalized = span_text.to_lowercase();
                            if let Some(first) = capitalized.chars().next() {
                                capitalized.replace_range(
                                    0..first.len_utf8(),
                                    &first.to_uppercase().to_string(),
                                );
                                if capitalized != span_text {
                                    self.lexicon.lookup(&capitalized)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                };

                if let Some((entity_type, confidence)) = matched {
                    let provenance = crate::Provenance {
                        source: std::borrow::Cow::Borrowed("lexicon"),
                        method: crate::ExtractionMethod::Heuristic,
                        pattern: Some(std::borrow::Cow::Owned(format!(
                            "lexicon:{}",
                            self.lexicon.source()
                        ))),
                        raw_confidence: Some(confidence),
                        model_version: None,
                        timestamp: None,
                    };

                    let entity = Entity::with_provenance(
                        span_text,
                        entity_type,
                        span.start.get(),
                        span.end.get(),
                        confidence,
                        provenance,
                    );
                    accepted.insert(span.start, entity);
                }
            }
        }

        Ok(accepted.into_values().collect())
    }

    fn supported_types(&self) -> Vec<EntityType> {
        // We can't enumerate all types from the lexicon trait alone
        // Return empty vec - types will be discovered during extraction
        // For better type reporting, consider adding an entries() method to Lexicon trait
        vec![]
    }

    fn is_available(&self) -> bool {
        !self.lexicon.is_empty()
    }

    fn name(&self) -> &'static str {
        "lexicon"
    }

    fn description(&self) -> &'static str {
        "Exact-match lexicon/gazetteer lookup"
    }
}

#[cfg(test)]
mod proptests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HashMapLexicon;

    #[test]
    fn matches_long_entries_in_character_coordinates() {
        for width in [49, 50, 51, 80] {
            let name = "é".repeat(width);
            let mut lexicon = HashMapLexicon::new("catalog");
            lexicon.insert(&name, EntityType::Organization, 0.9);
            let found = LexiconNER::new(lexicon)
                .extract_entities(&format!("🙂 {name}."), None)
                .unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(
                (found[0].start(), found[0].end(), &found[0].text),
                (2, 2 + width, &name)
            );
        }
    }

    #[test]
    fn test_lexicon_ner_basic() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);
        lexicon.insert("Microsoft", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon);
        let entities = ner
            .extract_entities("Apple and Microsoft are tech companies.", None)
            .unwrap();

        assert_eq!(entities.len(), 2);
        assert!(entities
            .iter()
            .any(|e| e.text == "Apple" && e.entity_type == EntityType::Organization));
        assert!(entities
            .iter()
            .any(|e| e.text == "Microsoft" && e.entity_type == EntityType::Organization));
    }

    #[test]
    fn test_lexicon_ner_case_insensitive() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon);
        let entities = ner.extract_entities("apple stock rose.", None).unwrap();

        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].text, "apple");
    }

    #[test]
    fn test_lexicon_ner_word_boundary() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon);
        let entities = ner
            .extract_entities("AppleInc is a company.", None)
            .unwrap();

        // With word boundary, "Apple" should not match in "AppleInc"
        // Note: This test may need adjustment based on word boundary detection logic
        assert_eq!(entities.len(), 0);
    }

    #[test]
    fn test_lexicon_ner_no_word_boundary() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon).with_word_boundary(false);
        let entities = ner.extract_entities("AppleInc", None).unwrap();

        // Without word boundary, "Apple" should match in "AppleInc"
        assert!(entities.iter().any(|e| e.text == "Apple"));
    }

    #[test]
    fn test_lexicon_ner_unicode_offsets() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("東京", EntityType::Location, 0.99);

        let ner = LexiconNER::new(lexicon);
        let text = "Visit 東京 for tourism.";
        let entities = ner.extract_entities(text, None).unwrap();

        assert_eq!(entities.len(), 1);
        let entity = &entities[0];
        assert_eq!(entity.text, "東京");
        assert!(entity.start() < entity.end());
        assert!(entity.end() <= text.chars().count());
    }

    #[test]
    fn test_lexicon_ner_empty_input() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon);
        let entities = ner.extract_entities("", None).unwrap();
        assert!(entities.is_empty());
    }

    #[test]
    fn test_lexicon_ner_no_matches() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon);
        let entities = ner.extract_entities("The quick brown fox.", None).unwrap();
        assert!(entities.is_empty());
    }

    #[test]
    fn test_lexicon_ner_multiple_occurrences() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert(
            "the",
            EntityType::custom("DET", crate::EntityCategory::Misc),
            0.5,
        );

        let ner = LexiconNER::new(lexicon).with_word_boundary(false);
        let entities = ner.extract_entities("the cat in the hat", None).unwrap();
        // Should find both occurrences of "the"
        assert!(
            entities.len() >= 2,
            "expected >= 2 matches, got {}",
            entities.len()
        );
    }

    #[test]
    fn longest_entry_at_each_start_preserves_source_spelling_and_offsets() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("skar", EntityType::Person, 0.9);
        lexicon.insert("skar øy", EntityType::Location, 0.9);

        let entities = LexiconNER::new(lexicon)
            .extract_entities("🙂 Skar øy, SKAR ØY! Skar.", None)
            .unwrap();
        let spans: Vec<_> = entities
            .iter()
            .map(|e| (e.text.as_str(), e.start(), e.end(), &e.entity_type))
            .collect();
        assert_eq!(
            spans,
            [
                ("Skar øy", 2, 9, &EntityType::Location),
                ("SKAR ØY", 11, 18, &EntityType::Location),
                ("Skar", 20, 24, &EntityType::Person),
            ]
        );
    }

    #[test]
    fn different_starts_favor_longer_overlaps_then_earlier_ties() {
        for (first, expected) in [("abc", "cdef"), ("abcd", "abcd")] {
            let mut lexicon = HashMapLexicon::new("test");
            for phrase in [first, "cdef", "gh"] {
                lexicon.insert(phrase, EntityType::Location, 0.9);
            }
            let entities = LexiconNER::new(lexicon)
                .with_word_boundary(false)
                .extract_entities("abcdefgh", None)
                .unwrap();
            assert_eq!(
                entities.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(),
                [expected, "gh"]
            );
        }
    }

    #[test]
    fn longest_entry_also_works_without_a_known_length_limit() {
        struct Catalog;

        impl Lexicon for Catalog {
            fn lookup(&self, text: &str) -> Option<(EntityType, crate::Confidence)> {
                matches!(text, "øy" | "øy vest")
                    .then_some((EntityType::Location, crate::Confidence::ONE))
            }
            fn source(&self) -> &str {
                "test"
            }
            fn len(&self) -> usize {
                2
            }
        }

        let entities = LexiconNER::new(Catalog)
            .extract_entities("øy vest", None)
            .unwrap();
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].text, "øy vest");

        // This token has just one eligible start and end despite the unbounded catalog.
        let one_word = "ø".repeat(65_536);
        assert!(LexiconNER::new(Catalog)
            .with_case_sensitive(true)
            .extract_entities(&one_word, None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_lexicon_ner_case_sensitive() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Apple", EntityType::Organization, 0.99);

        let ner = LexiconNER::new(lexicon).with_case_sensitive(true);
        let entities = ner.extract_entities("apple stock rose.", None).unwrap();
        assert!(
            entities.is_empty(),
            "case-sensitive should not match 'apple'"
        );

        let entities = ner.extract_entities("Apple stock rose.", None).unwrap();
        assert_eq!(entities.len(), 1);
    }

    #[test]
    fn test_lexicon_ner_entity_offsets_correct() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Bob", EntityType::Person, 0.99);

        let ner = LexiconNER::new(lexicon);
        let text = "Hello Bob, welcome!";
        let entities = ner.extract_entities(text, None).unwrap();

        assert_eq!(entities.len(), 1);
        let e = &entities[0];
        assert_eq!(e.start(), 6);
        assert_eq!(e.end(), 9);
        let extracted: String = text
            .chars()
            .skip(e.start())
            .take(e.end() - e.start())
            .collect();
        assert_eq!(extracted, "Bob");
    }

    #[test]
    fn test_lexicon_ner_metadata() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("test", EntityType::Person, 0.9);
        let ner = LexiconNER::new(lexicon);
        assert_eq!(ner.name(), "lexicon");
        assert!(!ner.description().is_empty());
    }

    #[test]
    fn test_lexicon_ner_mixed_script_offsets() {
        let mut lexicon = HashMapLexicon::new("test");
        lexicon.insert("Paris", EntityType::Location, 0.99);

        let ner = LexiconNER::new(lexicon);
        let text = "我住在 Paris 很久了";
        let entities = ner.extract_entities(text, None).unwrap();

        assert_eq!(entities.len(), 1);
        let e = &entities[0];
        assert_eq!(e.text, "Paris");
        // Verify char offsets are correct for mixed CJK + Latin text
        let extracted: String = text
            .chars()
            .skip(e.start())
            .take(e.end() - e.start())
            .collect();
        assert_eq!(extracted, "Paris");
    }
}
