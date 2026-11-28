use super::*;
use crate::{Confidence, HashMapLexicon};
use proptest::prelude::*;
use std::collections::BTreeSet;

type Entry = (String, EntityType, Confidence);

#[derive(Debug, PartialEq)]
struct Hit {
    start: usize,
    end: usize,
    text: String,
    kind: EntityType,
    confidence: Confidence,
}

// Search separately for each dictionary entry, including overlapping repetitions.
// Then apply the ranking to the complete list using a linear overlap check.
fn reference(text: &str, entries: &[Entry], whole_words: bool) -> Vec<Hit> {
    let mut candidates = Vec::new();
    for (literal, kind, confidence) in entries {
        for (start, (byte, _)) in text.char_indices().enumerate() {
            let Some(after) = text[byte..].strip_prefix(literal.as_str()) else {
                continue;
            };
            if whole_words
                && (text[..byte]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphanumeric)
                    || after.chars().next().is_some_and(char::is_alphanumeric))
            {
                continue;
            }
            candidates.push(Hit {
                start,
                end: start + literal.chars().count(),
                text: literal.clone(),
                kind: kind.clone(),
                confidence: *confidence,
            });
        }
    }
    candidates.sort_by_key(|hit| (std::cmp::Reverse(hit.end - hit.start), hit.start));
    let mut accepted: Vec<Hit> = Vec::new();
    for hit in candidates {
        if accepted
            .iter()
            .all(|other| other.end <= hit.start || hit.end <= other.start)
        {
            accepted.push(hit);
        }
    }
    accepted.sort_by_key(|hit| hit.start);
    accepted
}

fn extract(text: &str, entries: &[Entry], whole_words: bool) -> Vec<Hit> {
    let catalog = HashMapLexicon::from_iter("test", entries.iter().cloned());
    LexiconNER::new(catalog)
        .with_case_sensitive(true)
        .with_word_boundary(whole_words)
        .extract_entities(text, None)
        .unwrap()
        .into_iter()
        .map(|entity| Hit {
            start: entity.start(),
            end: entity.end(),
            text: entity.text,
            kind: entity.entity_type,
            confidence: entity.confidence,
        })
        .collect()
}

fn entries(names: impl IntoIterator<Item = String>) -> Vec<Entry> {
    names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let (kind, confidence) = match index % 3 {
                0 => (EntityType::Person, 0.99),
                1 => (EntityType::Location, 0.1),
                _ => (EntityType::Organization, 0.5),
            };
            (name, kind, Confidence::new(confidence))
        })
        .collect()
}

#[test]
fn shorter_prefix_and_earlier_chain_member_survive_a_crossing_winner() {
    for (text, names, expected) in [
        ("🙂 å by nord.", ["å", "å by", "by nord"], ["å", "by nord"]),
        (
            "a b ccc dddd",
            ["a b", "b ccc", "ccc dddd"],
            ["a b", "ccc dddd"],
        ),
    ] {
        let catalog = entries(names.map(str::to_owned));
        let oracle = reference(text, &catalog, true);
        assert_eq!(
            oracle
                .iter()
                .map(|hit| hit.text.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(extract(text, &catalog, true), oracle);
    }
}

#[test]
fn overlap_priority_uses_source_characters_when_lowercasing_expands_a_key() {
    let mut catalog = HashMapLexicon::new("test");
    catalog.insert("i\u{307}界 x", EntityType::Person, 0.99);
    catalog.insert("x abc", EntityType::Location, 0.1);
    let found = LexiconNER::new(catalog)
        .extract_entities("🙂 İ界 x abc.", None)
        .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(
        (found[0].text.as_str(), found[0].start(), found[0].end()),
        ("x abc", 5, 10)
    );
}

#[test]
fn every_catalog_of_contiguous_names_over_four_words_agrees_with_the_reference() {
    let words = ["a", "ø", "東京", "vest"];
    let text = words.join(" ");
    let all =
        entries((0..words.len()).flat_map(|start| {
            (start + 1..=words.len()).map(move |end| words[start..end].join(" "))
        }));
    assert_eq!(all.len(), 10);
    for mask in 0..1_u16 << all.len() {
        let catalog: Vec<_> = all
            .iter()
            .enumerate()
            .filter(|(index, _)| mask & (1 << index) != 0)
            .map(|(_, entry)| entry.clone())
            .collect();
        assert_eq!(
            extract(&text, &catalog, true),
            reference(&text, &catalog, true),
            "catalog {mask:#012b}"
        );
    }
}

proptest! {
    #[test]
    fn literal_overlaps_match_the_reference_independently_of_catalog_order(
        words in prop::collection::vec(prop::sample::select(vec!["a", "na", "å", "東", "e\u{301}", "🙂"]), 3..8),
        separator in prop::sample::select(vec![" ", "-", "", "・"]),
        ranges in prop::collection::vec((0_usize..32, 0_usize..32), 0..18),
        copies in 1_usize..=3,
        whole_words in any::<bool>(),
    ) {
        let base = words.join(separator);
        let chars: Vec<_> = base.chars().collect();
        let mut names = BTreeSet::from([
            words[0].to_owned(), words[..2].join(separator), words[1..3].join(separator),
            "absent🛰".to_owned(),
        ]);
        for (a, b) in ranges {
            let (a, b) = (a % chars.len(), b % chars.len());
            names.insert(chars[a.min(b)..=a.max(b)].iter().collect());
        }
        let mut catalog = entries(names);
        let text = format!("é{base}x! {}", vec![base.as_str(); copies].join(" / "));
        let expected = reference(&text, &catalog, whole_words);
        prop_assert_eq!(&extract(&text, &catalog, whole_words), &expected);
        catalog.reverse();
        prop_assert_eq!(extract(&text, &catalog, whole_words), expected);
    }
}
