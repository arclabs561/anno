//! Original Moroccan Darija Arabizi gold test file.
use super::{
    AnnotatedSentence, AnnotatedToken, DataSource, DatasetId, DatasetLoader, LoadedDataset,
};
use anno::{Error, Result};
use serde::Deserialize;

pub(super) const GOLD_SHA256: &str =
    "de3235d7d9134a844e171f4a5d0868f12c11e8cc12c2a496130c77f76cbb44e4";

#[derive(Deserialize)]
struct GoldSentence {
    tokens: Vec<String>,
    spans: Vec<(usize, usize, String)>,
}

impl DatasetLoader {
    pub(super) fn parse_morisco(&self, content: &str) -> Result<LoadedDataset> {
        let id = DatasetId::MoriscoNER;
        let mut sentences = Vec::new();
        for (line_number, line) in content.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let error = |message: &str| {
                Error::invalid_input(format!("MoriscoNER line {}: {message}", line_number + 1))
            };
            let row: GoldSentence =
                serde_json::from_str(line).map_err(|e| error(&e.to_string()))?;
            if row.tokens.is_empty() || row.tokens.iter().any(|t| t.trim().is_empty()) {
                return Err(error("expected a nonempty sentence of nonblank tokens"));
            }
            let mut tokens: Vec<_> = row
                .tokens
                .into_iter()
                .map(|text| AnnotatedToken {
                    text,
                    ner_tag: "O".into(),
                })
                .collect();
            // Both endpoints are inclusive token indices. The release is flat BIO;
            // accepting overlaps here would silently overwrite a publisher label.
            for (start, end, label) in row.spans {
                if start > end || end >= tokens.len() {
                    return Err(error("span outside inclusive token bounds"));
                }
                if !id.entity_types().contains(&label.as_str()) {
                    return Err(error("unknown entity type"));
                }
                for (offset, token) in tokens[start..=end].iter_mut().enumerate() {
                    if token.ner_tag != "O" {
                        return Err(error("overlapping spans cannot be encoded in flat BIO"));
                    }
                    let prefix = if offset == 0 { 'B' } else { 'I' };
                    token.ner_tag = format!("{prefix}-{label}");
                }
            }
            sentences.push(AnnotatedSentence::from_tokens(id, tokens));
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
    use crate::eval::loader::LoadableDatasetId;
    use serde_json::json;

    proptest::proptest! {
        #[test]
        fn morisco_inclusive_spans_reopen_in_source_for_either_annotation_order(
            groups in proptest::collection::vec(
                (
                  proptest::collection::vec(proptest::sample::select(vec!["7mad", "é", "e\u{301}", "ع", "🙂", "#"]), 1..4),
                  proptest::option::of(proptest::sample::select(vec!["PER","LOC","ORG","MISC"]))
                ), 1..18)
        ) {
            let mut tokens = Vec::new();
            let mut spans = Vec::new();
            let mut expected = Vec::new();
            let mut offset = 0;
            for (group, label) in groups {
                let start = tokens.len();
                let surface = group.join(" ");
                let end_offset = offset + surface.chars().count();
                tokens.extend(group);
                if let Some(label) = label {
                    spans.push((start, tokens.len()-1, label));
                    expected.push((offset, end_offset, surface, label.to_owned()));
                }
                offset = end_offset + 1;
            }
            let dir = tempfile::tempdir().unwrap();
            let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            for _ in 0..2 {
                let row = json!({"tokens":tokens,"spans":spans});
                let found = loader.parse_content_str(&row.to_string(), DatasetId::MoriscoNER).unwrap();
                let sentence = &found.sentences[0];
                proptest::prop_assert_eq!(sentence.text(), tokens.join(" "));
                let hits: Vec<_> = sentence.entities().into_iter().map(|e| (e.start,e.end,e.text,e.original_label)).collect();
                proptest::prop_assert_eq!(hits.as_slice(),expected.as_slice());
                spans.reverse();
            }
        }
    }

    #[test]
    fn morisco_invalid_rows_do_not_silently_enter_gold() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let valid = json!({"tokens":["word"],"spans":[]});
        for row in [
            json!({"comment_id":"stand-off","token_count":5,"spans":[]}),
            json!({"tokens":[],"spans":[]}),
            json!({"tokens":["  "],"spans":[]}),
            json!({"tokens":["x"]}),
            json!({"tokens":["x"],"spans":[[0,0,"OTHER"]]}),
            json!({"tokens":["x"],"spans":[[0,1,"PER"]]}),
            json!({"tokens":["x","y"],"spans":[[1,0,"PER"]]}),
            json!({"tokens":["x"],"spans":[[-1,0,"LOC"]]}),
            json!({"tokens":["x"],"spans":[[0,u64::MAX,"LOC"]]}),
            json!({"tokens":["x","y"],"spans":[[0,1,"PER"],[1,1,"LOC"]]}),
            json!({"tokens":["x"],"spans":[[0,0,"ORG"],[0,0,"ORG"]]}),
        ] {
            let err = loader
                .parse_content_str(&format!("{valid}\n{row}"), DatasetId::MoriscoNER)
                .unwrap_err();
            assert!(err.to_string().contains("line 2"), "{err}");
        }
        std::fs::write(
            loader.cache_path_for(DatasetId::MoriscoNER),
            valid.to_string(),
        )
        .unwrap();
        let read = loader
            .load_with_receipt(DatasetId::MoriscoNER.try_into().unwrap())
            .unwrap();
        assert_ne!(read.dataset.metadata.split.as_deref(), Some("test"));
    }

    #[test]
    #[cfg(feature = "eval")]
    fn morisco_pinned_file_bypasses_dataset_viewer_split_discovery() {
        let url = DatasetId::MoriscoNER.download_url();
        assert!(DatasetLoader::is_pinned_hf_dataset_file(url));
        for url in [
            url.replace("/resolve/", "/raw/"),
            url.replace(
                "/arabizi_gold.jsonl",
                "/nested/arabizi_gold.jsonl?download=true",
            ),
        ] {
            assert!(DatasetLoader::is_pinned_hf_dataset_file(&url));
        }
        for url in [
            url.replace("10d3c3fa35e315984fbdcab0f0702844667177e3", "main"),
            url.replace("/resolve/", "/tree/"),
            url.replace("arabizi_gold.jsonl", ""),
            "https://huggingface.co/datasets/AchrafSoltani/morisco-ner".to_owned(),
        ] {
            assert!(!DatasetLoader::is_pinned_hf_dataset_file(&url));
        }
    }

    #[test]
    #[ignore = "set ANNO_MORISCO_GOLD to the official arabizi_gold.jsonl file"]
    fn morisco_release_counts_and_stream_hash() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = DatasetId::MoriscoNER;
        std::fs::copy(
            std::env::var_os("ANNO_MORISCO_GOLD").unwrap(),
            loader.cache_path_for(id),
        )
        .unwrap();
        let read = loader.load_with_receipt(id.try_into().unwrap()).unwrap();
        assert_eq!(read.content_sha256, GOLD_SHA256);
        assert_eq!(read.dataset.metadata.split.as_deref(), Some("test"));
        assert_eq!(read.dataset.len(), 400);
        assert_eq!(read.dataset.entity_count(), 252);
        let mut words = 0;
        let mut hash = Sha256::new();
        for sentence in read.dataset.sentences {
            words += sentence.tokens.len();
            hash.update((sentence.tokens.len() as u64).to_le_bytes());
            let text = sentence.text();
            for entity in sentence.entities() {
                assert_eq!(
                    text.chars()
                        .skip(entity.start)
                        .take(entity.end - entity.start)
                        .collect::<String>(),
                    entity.text
                );
            }
            for token in sentence.tokens {
                for value in [token.text, token.ner_tag] {
                    hash.update((value.len() as u64).to_le_bytes());
                    hash.update(value.as_bytes());
                }
            }
        }
        assert_eq!(words, 2576);
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            digest,
            "3850efe8d2ae5ad5f82fc35123811dc7242950914d12d49973607f7ac70f80d8"
        );
        println!(
            "registry entries: {}; native loading plans: {}",
            DatasetId::all().len(),
            LoadableDatasetId::all().len()
        );
    }
}
