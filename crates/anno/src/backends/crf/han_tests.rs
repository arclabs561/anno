use super::{CrfNER, CrfTokenization};
use crate::Model;
use proptest::prelude::*;

#[test]
fn han_word_punctuation_reopens_original_scalar_offsets() {
    let text = " 𠀀臺北A12_字。 カナe\u{301} \u{3005}";
    let expected = [
        "𠀀", "臺", "北", "A12_", "字", "。", "カナe", "\u{301}", "\u{3005}",
    ];
    assert_eq!(CrfTokenization::WordPunctHan.tokens(text), expected);
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), r#"{"format":"anno-crf-v2","tokenization":"word_punct_han","labels":["O","B-LOC"],"weights":{"word.lower=臺:B-LOC":10}}"#).unwrap();
    let model = CrfNER::with_weights(file.path().to_str().unwrap()).unwrap();
    let out = model.extract_entities(text, None).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(
        (out[0].start(), out[0].end(), out[0].text.as_str()),
        (2, 3, "臺")
    );
    assert!(model.version().ends_with("tokenization=word_punct_han"));
    std::fs::write(
        file.path(),
        r#"{"format":"anno-crf-v1","tokenization":"word_punct_han","weights":{}}"#,
    )
    .unwrap();
    assert!(CrfNER::with_weights(file.path().to_str().unwrap()).is_err());
}

proptest! {
    #[test]
    fn han_mode_only_refines_script_han(
        pieces in prop::collection::vec(
            prop_oneof![any::<char>(), prop::sample::select(
                vec!['臺','字','𠀀','〇','々','𠮷','。','カ','α','ж','Ａ','2','_',' ','\u{301}']
            )], 0..100)
    ) {
        let text: String = pieces.into_iter().collect();
        let han = regex::Regex::new(r"^\p{Script=Han}$").unwrap();
        let mut expected = Vec::new();
        for word in CrfTokenization::WordPunct.tokens(&text) {
            let mut start = 0;
            for (i, c) in word.char_indices() {
                let j = i + c.len_utf8();
                if han.is_match(&word[i..j]) {
                    if start < i { expected.push(&word[start..i]); }
                    expected.push(&word[i..j]);
                    start = j;
                }
            }
            if start < word.len() { expected.push(&word[start..]); }
        }
        let actual = CrfTokenization::WordPunctHan.tokens(&text);
        prop_assert_eq!(&actual, &expected);
        for (x, y) in actual.iter().zip(expected) {
            prop_assert_eq!(x.as_ptr(), y.as_ptr());
        }
    }
}
