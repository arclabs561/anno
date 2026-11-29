//! The Wojood public sample stores BIO states in outer-to-inner order at each token.
use super::{
    AnnotatedSentence, AnnotatedToken, DataSource, DatasetId, DatasetLoader, LoadedDataset,
};
use anno::{Error, Result};

impl DatasetLoader {
    pub(super) fn parse_wojood(&self, content: &str) -> Result<LoadedDataset> {
        let id = DatasetId::WojoodPublicSample;
        let mut sentences = Vec::new();
        let mut tokens = Vec::new();
        let mut inner: Vec<Vec<String>> = Vec::new();
        for (line_no, line) in content.lines().chain(std::iter::once("")).enumerate() {
            let mut fields = line.split_whitespace();
            let Some(text) = fields.next() else {
                if !tokens.is_empty() {
                    let sentence = AnnotatedSentence::from_tokens(id, std::mem::take(&mut tokens))
                        .with_inner_bio_layers(std::mem::take(&mut inner))
                        .map_err(|e| {
                            Error::invalid_input(format!(
                                "Wojood segment {}: {e}",
                                sentences.len() + 1
                            ))
                        })?;
                    sentences.push(sentence);
                }
                continue;
            };
            let error =
                |message| Error::invalid_input(format!("Wojood line {}: {message}", line_no + 1));
            let outer = fields.next().ok_or_else(|| error("missing BIO tag"))?;
            let additional: Vec<_> = fields.collect();
            if additional.contains(&"O") || (outer == "O" && !additional.is_empty()) {
                return Err(error("outside tokens must have one O column"));
            }
            inner.resize_with(inner.len().max(additional.len()), || {
                vec!["O".into(); tokens.len()]
            });
            for (depth, layer) in inner.iter_mut().enumerate() {
                layer.push(additional.get(depth).copied().unwrap_or("O").into());
            }
            tokens.push(AnnotatedToken {
                text: text.into(),
                ner_tag: outer.into(),
            });
        }
        if sentences.is_empty() {
            return Err(Error::invalid_input("empty Wojood sample"));
        }
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: crate::eval::timestamp::now(),
            source_url: id.download_url().to_owned(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn signature(sentence: &AnnotatedSentence) -> Vec<(usize, usize, String, String)> {
        let mut spans = sentence
            .entities()
            .into_iter()
            .map(|e| (e.start, e.end, e.original_label, e.text))
            .collect::<Vec<_>>();
        spans.sort();
        spans
    }

    proptest::proptest! {
        #[test]
        fn wojood_parent_and_both_same_label_children_reopen_and_roundtrip(
            groups in proptest::collection::vec(
                proptest::collection::vec(proptest::sample::select(vec!["لِ", "دَار", "e\u{301}", "𐐷", "🙂"]), 1..5),
                4..5),
            same in proptest::bool::ANY,
        ) {
            let dir = tempfile::tempdir().unwrap();
            let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            let mut lines = Vec::new();
            let nested_label = if same { "ORG" } else { "GPE" };
            let mut expected = Vec::new();
            let mut cursor = 0;
            let mut parent = 0;
            for (i, words) in groups.iter().enumerate() {
                let start = cursor;
                if i == 1 { parent = cursor; }
                for (j, w) in words.iter().enumerate() {
                    let line = if i == 0 { format!("{w} O") } else {
                        let outer = if i == 1 && j == 0 { "B-ORG" } else { "I-ORG" };
                        if i == 1 || i == 3 {
                            let inner = if j == 0 { "B" } else { "I" };
                            format!("{w} {outer} {inner}-{nested_label}")
                        } else { format!("{w} {outer}") }
                    };
                    lines.push(line);
                    cursor += w.chars().count() + 1;
                }
                if i == 1 || i == 3 {
                    expected.push((start,cursor-1,nested_label.to_string(),words.join(" ")));
                }
            }
            let all=groups.concat();
            expected.push((parent,cursor-1,"ORG".into(),groups[1..].concat().join(" ")));
            expected.sort();
            let data=loader.parse_content_str(&lines.join("\n"),DatasetId::WojoodPublicSample).unwrap();
            let row=&data.sentences[0];
            proptest::prop_assert_eq!(row.text(), all.join(" "));
            proptest::prop_assert_eq!(signature(row),expected.clone());
            let roundtrip: AnnotatedSentence=serde_json::from_value(serde_json::to_value(row).unwrap()).unwrap();
            proptest::prop_assert_eq!(signature(&roundtrip),expected);
        }
    }

    #[test]
    fn wojood_rejects_invalid_layers_without_silently_flattening() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = DatasetId::WojoodPublicSample;
        for source in [
            "x B-X",
            "x B-GPE O",
            "x O B-ORG",
            "x",
            "x O\ny I-ORG",
            "x B-LOC B-GPE\ny B-LOC I-GPE",
            "x B-LOC\ny I-LOC I-LOC",
            r#"{"rows":[{"row":{"tokens":["x"],"ner_tags":[1]}}]}"#,
        ] {
            assert!(loader.parse_content_str(source, id).is_err(), "{source}");
        }
        let d = loader
            .parse_content_str("x B-ORG B-LOC\ny I-ORG\n\n. O\n", id)
            .unwrap();
        let mut content = serde_json::to_value(&d.sentences[0]).unwrap();
        content["inner_bio_layers"] = serde_json::json!([["B-LOC"]]);
        assert!(serde_json::from_value::<AnnotatedSentence>(content).is_err());
        let neg = serde_json::to_value(&d.sentences[1]).unwrap();
        assert!(neg.get("inner_bio_layers").is_none());
        assert_eq!(d.to_test_cases().len(), 2);
        assert_eq!(d.to_test_cases()[1].1.len(), 0);
    }

    #[test]
    #[ignore = "set ANNO_WOJOOD_SAMPLE_TEST to SinaLab's pinned data/test.txt"]
    fn wojood_public_test_matches_source_stream_and_all_negative_segments() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = DatasetId::WojoodPublicSample;
        std::fs::copy(
            std::env::var_os("ANNO_WOJOOD_SAMPLE_TEST").unwrap(),
            loader.cache_path_for(id),
        )
        .unwrap();
        let receipt = loader.load_with_receipt(id.try_into().unwrap()).unwrap();
        let d = receipt.dataset;
        assert_eq!(id.sha256(), Some(receipt.content_sha256.as_str()));
        assert_eq!(d.metadata.split.as_deref(), Some("test"));
        assert!(d
            .text_coordinate_note()
            .unwrap()
            .contains("one ASCII space"));
        assert_eq!(
            (d.len(), d.stats().tokens, d.entity_count()),
            (357, 5344, 870)
        );
        let histogram = d.entity_counts_by_type();
        assert_eq!(
            (
                histogram.len(),
                histogram["PERS"],
                histogram["GPE"],
                histogram["LOC"]
            ),
            (17, 75, 219, 4)
        );

        let mut hash = Sha256::new();
        fn number(hash: &mut Sha256, x: usize) {
            hash.update((x as u64).to_le_bytes());
        }
        fn string(hash: &mut Sha256, s: &str) {
            number(hash, s.len());
            hash.update(s.as_bytes());
        }
        let mut negatives = 0;
        for row in &d.sentences {
            let text = row.text();
            string(&mut hash, &text);
            let spans = signature(row);
            negatives += usize::from(spans.is_empty());
            number(&mut hash, spans.len());
            for (a, b, label, surface) in spans {
                assert_eq!(
                    text.chars().skip(a).take(b - a).collect::<String>(),
                    surface
                );
                number(&mut hash, a);
                number(&mut hash, b);
                string(&mut hash, &label);
                string(&mut hash, &surface);
            }
        }
        assert_eq!(negatives, 83);
        // Independent Python projection of every official segment, scalar boundary and source label.
        assert_eq!(
            hash.finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            "d251f59d3318ce1dd954b4bc6d01eb8f29ec7ddede3fd14420f5896eddf049c4"
        );
    }
}
