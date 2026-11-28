//! qxoRef puts coreference brackets on both printed words and their morphological components.
//! See [Pankratz (2021)](https://aclanthology.org/2021.americasnlp-1.1/) and the
//! [publisher's release](https://github.com/elizabethpankratz/qxoRef/tree/f0eb5716573b3f428bfcfdda923b195d0e7967b8).
use super::{Error, Result};
use crate::eval::coref::{CorefChain, CorefDocument, Mention};
use std::collections::BTreeMap;

const HEADER: &str = "index\tquechua\tspeaker\tstem_gloss\ttag\tcoref";

fn invalid(reason: &str) -> Error {
    Error::InvalidInput(format!("Invalid qxoRef: {reason}"))
}

#[derive(Default)]
struct Brackets {
    opened: BTreeMap<u64, Vec<usize>>,
    chains: BTreeMap<u64, Vec<(usize, usize)>>,
}

impl Brackets {
    /// Byte offsets refer to the reconstructed printed text; ambiguous interior
    /// boundaries cannot carry a gold mark.
    fn row(&mut self, field: &str, start: Option<usize>, end: Option<usize>) -> Result<()> {
        if field.is_empty() || field == "-" {
            return Ok(());
        }
        for mark in field.split('|') {
            let (opens, closes) = (mark.starts_with('('), mark.ends_with(')'));
            let id = mark.strip_prefix('(').unwrap_or(mark);
            let id = id.strip_suffix(')').unwrap_or(id);
            if !(opens || closes) || id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid("invalid coreference bracket"));
            }
            let id: u64 = id.parse().map_err(|_| invalid("invalid chain ID"))?;
            if opens {
                self.opened
                    .entry(id)
                    .or_default()
                    .push(start.ok_or_else(|| invalid("unprojectable opening boundary"))?);
            }
            if closes {
                let a = self
                    .opened
                    .get_mut(&id)
                    .and_then(Vec::pop)
                    .ok_or_else(|| invalid("closing bracket without a matching opening"))?;
                let b = end.ok_or_else(|| invalid("unprojectable closing boundary"))?;
                if a >= b {
                    return Err(invalid("empty or reversed gold mention"));
                }
                self.chains.entry(id).or_default().push((a, b));
            }
        }
        Ok(())
    }
}

/// A file contains one story. One ASCII space separates successive printed word
/// forms. The integer rows inside a range describe its morphemes, not new words.
pub(super) fn parse(content: &str) -> Result<CorefDocument> {
    let mut lines = content.trim_start_matches('\u{feff}').lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid("expected the six-column publisher header"));
    }
    let mut rows = lines.filter(|l| !l.trim().is_empty()).map(|line| {
        <[&str; 6]>::try_from(line.split('\t').collect::<Vec<_>>())
            .map_err(|_| invalid("expected six tab-separated fields"))
    });
    let mut text = String::new();
    let mut next = 1usize;
    let mut brackets = Brackets::default();
    while let Some(head) = rows.next().transpose()? {
        let (a, b) = head[0].split_once('-').unwrap_or((head[0], head[0]));
        let a: usize = a.parse().map_err(|_| invalid("invalid word index"))?;
        let b: usize = b.parse().map_err(|_| invalid("invalid word index"))?;
        if a != next || b < a || (head[0].contains('-') && b == a) {
            return Err(invalid(
                "nonconsecutive word index or invalid component range",
            ));
        }
        let printed = !head[1].is_empty();
        if printed && !text.is_empty() {
            text.push(' ');
        }
        let start = text.len();
        text.push_str(head[1]);
        let end = text.len();
        brackets.row(head[5], printed.then_some(start), printed.then_some(end))?;
        if b > a {
            let mut parts = Vec::new();
            for expected in a..=b {
                let r = rows
                    .next()
                    .transpose()?
                    .ok_or_else(|| invalid("incomplete component range"))?;
                if r[0].parse::<usize>() != Ok(expected) {
                    return Err(invalid("component indices disagree with word"));
                }
                parts.push((r[1].strip_prefix('-').unwrap_or(r[1]), r[5]));
            }
            let mut cursor = start;
            let aligned = parts.iter().all(|(p, _)| !p.is_empty())
                && parts.iter().map(|(p, _)| *p).collect::<String>() == head[1];
            for (i, (part, field)) in parts.iter().enumerate() {
                let left = if aligned {
                    Some(cursor)
                } else {
                    (printed && i == 0).then_some(start)
                };
                cursor += part.len();
                let right = if aligned {
                    Some(cursor)
                } else {
                    (printed && i + 1 == parts.len()).then_some(end)
                };
                brackets.row(field, left, right)?;
            }
        }
        next = b
            .checked_add(1)
            .ok_or_else(|| invalid("word index overflow"))?;
    }
    if text.is_empty() || brackets.opened.values().any(|stack| !stack.is_empty()) {
        return Err(invalid("empty story or unclosed mention"));
    }
    let offsets = anno::offset::SpanConverter::new(&text);
    let chains = brackets
        .chains
        .into_iter()
        .map(|(id, spans)| {
            let mentions = spans
                .into_iter()
                .map(|(a, b)| {
                    Mention::new(
                        &text[a..b],
                        offsets.byte_to_char(a),
                        offsets.byte_to_char(b),
                    )
                })
                .collect();
            CorefChain::with_id(mentions, id)
        })
        .collect();
    let mut doc = CorefDocument::new(text, chains);
    doc.includes_singletons = true;
    Ok(doc)
}

impl super::DatasetLoader {
    pub(super) fn parse_qxo(&self, content: &str) -> Result<super::LoadedDataset> {
        let id = super::DatasetId::QxoRef;
        let doc = parse(content)?;
        // The token and coreference views use the same nonempty printed words.
        let tokens = doc
            .text
            .split(' ')
            .map(|word| super::AnnotatedToken {
                text: word.to_owned(),
                ner_tag: "O".into(),
            })
            .collect();
        let sentence = super::AnnotatedSentence::from_tokens(id, tokens);
        Ok(super::LoadedDataset {
            id,
            sentences: vec![sentence],
            loaded_at: crate::eval::timestamp::now(),
            source_url: id.download_url().to_owned(),
            data_source: super::DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_ranges_and_components_share_unicode_coordinates() {
        let s = format!("{HEADER}\n1-2\tñá\tP1\t\t_\t(9\n1\tñ\tP1\t\tN\t(4)\n2\t-á\tP1\t\tA\t9)\n3\t𐍈\tP2\t\tN\t(9)");
        let doc = parse(&s).unwrap();
        assert!(doc.includes_singletons);
        assert_eq!(doc.text, "ñá 𐍈");
        let rows: Vec<_> = doc
            .chains
            .iter()
            .flat_map(|chain| {
                chain.mentions.iter().map(move |m| {
                    (
                        chain.cluster_id.unwrap().get(),
                        m.start,
                        m.end,
                        m.text.as_str(),
                    )
                })
            })
            .collect();
        assert_eq!(rows, [(4, 0, 1, "ñ"), (9, 0, 2, "ñá"), (9, 3, 4, "𐍈")]);
        let dir = tempfile::tempdir().unwrap();
        let loader = crate::eval::loader::DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = super::super::DatasetId::QxoRef;
        std::fs::write(loader.cache_path_for(id), &s).unwrap();
        let generic = loader.parse_content_str(&s, id).unwrap();
        assert_eq!(generic.sentences[0].text(), doc.text);
        assert_eq!(generic.entity_count(), 0);
        assert_eq!(loader.load_coref(id).unwrap()[0].chains.len(), 2);
        assert!(!id.supports_ner());
    }

    #[test]
    fn unprinted_range_has_no_surface_or_width_inside_overlapping_chains() {
        let source = format!(
            "{HEADER}\n1\tku\tP1\t\tN\t(2|(3)\n2-3\t\tP1\t\t_\t-\n2\tn\tP1\t\tN\t\n3\t-a\tP1\t\tA\t-\n4\tmi\tP1\t\tN\t2)|(3)"
        );
        let doc = parse(&source).unwrap();
        assert_eq!(doc.text, "ku mi");
        let first = &doc.chains[0].mentions[0];
        assert_eq!(
            (first.text.as_str(), first.start, first.end),
            ("ku mi", 0, 5)
        );
        let second = &doc.chains[1].mentions;
        assert_eq!((second[0].start, second[0].end), (0, 2));
        assert_eq!((second[1].start, second[1].end), (3, 5));
    }

    proptest::proptest! {
        #[test]
        fn component_spans_reopen_unicode_source(
            left in proptest::sample::select(vec!["🌍","ñ","e\u{301}","൹"]),
            right in proptest::sample::select(vec!["a","한","𑀃","ñ"]),
            chain in 1u16..1000
        ) {
            let source = format!("{HEADER}\n1-2\t{left}{right}\tP1\t\t_\t-\n1\t{left}\tP1\t\tN\t-\n2\t-{right}\tP1\t\tS\t({chain})");
            let doc = parse(&source).unwrap();
            let mention = &doc.chains[0].mentions[0];
            let start = left.chars().count();
            proptest::prop_assert_eq!(mention.text.as_str(), right);
            proptest::prop_assert_eq!((mention.start, mention.end), (start, start + right.chars().count()));
        }
    }

    #[test]
    fn malformed_structure_or_ambiguous_gold_returns_an_error() {
        for body in [
            "1-2\t\tP1\t\t_\t-\n1\tx\tP1\t\tX\t(4\n2\t-y\tP1\t\tX\t-\n3\tz\tP1\t\tX\t4)",
            "1-3\txyz\tP1\t\t_\t-\n1\tx\tP1\t\tX\t-",
            "1\tx\tP1\t\tX\t4)",
            "1\tx\tP1\t\tX\t(4",
            "2\tx\tP1\t\tX\t-",
            "1\tx\tP1\t\tX\t4",
            "1-2\txy\tP1\t\t_\t-\n1\ty\tP1\t\tX\t(4)\n2\t-x\tP1\t\tX\t-",
        ] {
            assert!(parse(&format!("{HEADER}\n{body}")).is_err(), "{body}");
        }
    }
}
