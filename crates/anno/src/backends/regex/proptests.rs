use super::*;
use proptest::prelude::*;

proptest! {
    #[test]
    fn every_extracted_type_is_advertised(text in ".*") {
        let ner = RegexNER::new();
        let declared = ner.supported_types();
        for entity in ner.extract_entities(&text, None).unwrap() {
            prop_assert!(declared.contains(&entity.entity_type));
        }
    }

    #[test]
    fn entities_within_text_bounds(text in ".{1,200}") {
        let ner = RegexNER::new();
        if let Ok(entities) = ner.extract_entities(&text, None) {
            let text_char_len = text.chars().count();
            for e in entities {
                prop_assert!(e.start() <= text_char_len);
                prop_assert!(e.end() <= text_char_len);
                prop_assert!(e.start() <= e.end());
            }
        }
    }

    #[test]
    fn declared_types_have_exact_witnesses_and_stack_preserves_social_labels(
        handle in "[a-zA-ZÉé学अ_0-9]{1,12}",
        tag in "[a-zA-ZÉé学अ_0-9]{1,16}",
    ) {
        use std::collections::HashSet;

        let mention = format!("@{handle}");
        let hashtag = format!("#{tag}");
        let witnesses = [
            ("DATE", "2032-09-18"),
            ("TIME", "3:30 PM"),
            ("MONEY", "$42"),
            ("PERCENT", "17%"),
            ("EMAIL", "reader@example.org"),
            ("URL", "https://example.org/@owner#news"),
            ("PHONE", "(555) 123-4567"),
            ("Mention", mention.as_str()),
            ("Hashtag", hashtag.as_str()),
        ];
        let text = witnesses.iter()
            .map(|(_, surface)| *surface)
            .collect::<Vec<_>>()
            .join(" | ");
        let regex = RegexNER::new();
        let declared: HashSet<_> = regex.supported_types().into_iter().collect();
        let entities = regex.extract_entities(&text, None).unwrap();
        let emitted: HashSet<_> = entities.iter().map(|e| e.entity_type.clone()).collect();
        prop_assert_eq!(&declared, &emitted);
        for label in ["Mention", "Hashtag"] {
            prop_assert!(declared.contains(&EntityType::custom(label, crate::EntityCategory::Misc)));
        }
        let actual: Vec<_> = entities.iter()
            .map(|e| (e.entity_type.as_label(), e.text.as_str()))
            .collect();
        prop_assert_eq!(actual.as_slice(), witnesses.as_slice());

        let heuristic = crate::HeuristicNER::new();
        let expected: HashSet<_> = declared.into_iter()
            .chain(heuristic.supported_types())
            .collect();
        let stack = crate::StackedNER::with_layers(vec![Box::new(regex), Box::new(heuristic)]);
        prop_assert_eq!(stack.supported_types().into_iter().collect::<HashSet<_>>(), expected);
        let stacked = stack.extract_entities(&text, None).unwrap();
        for e in &entities {
            let preserved = stacked.iter().any(|s| {
                s.entity_type == e.entity_type && s.start() == e.start()
                    && s.end() == e.end() && s.text == e.text
            });
            prop_assert!(preserved);
        }
    }

    #[test]
    fn dollar_amounts_detected(amount in 1u32..10000) {
        let text = format!("Cost: ${}", amount);
        let ner = RegexNER::new();
        let entities = ner.extract_entities(&text, None).unwrap();
        prop_assert!(entities.iter().any(|e| e.entity_type == EntityType::Money));
    }

    #[test]
    fn percentages_detected(pct in 1u32..100) {
        let text = format!("{}% complete", pct);
        let ner = RegexNER::new();
        let entities = ner.extract_entities(&text, None).unwrap();
        prop_assert!(entities.iter().any(|e| e.entity_type == EntityType::Percent));
    }

    #[test]
    fn dated_download_urls_and_surrounding_dates_keep_exact_source_spans(
        year in 1900u16..2100,
        month in 1u8..=12,
        day in 1u8..=28,
    ) {
        let date = format!("{year:04}-{month:02}-{day:02}");
        let archive = format!("https://example.org/dist/{date}/archive.tar.gz");
        let record = format!("https://example.org/records/{year:04}/{month:02}/{day:02}/{year:04}-314");
        let text = format!("É📰 {date}: [archive]({archive}) [record]({record})");
        let entities = RegexNER::new().extract_entities(&text, None).unwrap();
        let expected = [
            (EntityType::Date, &date),
            (EntityType::Url, &archive),
            (EntityType::Url, &record),
        ];
        for (label, value) in expected {
            let byte = text.find(value.as_str()).unwrap();
            let start = text[..byte].chars().count();
            let end = start + value.chars().count();
            let span = entities.iter()
                .find(|e| e.entity_type == label && &e.text == value)
                .map(|e| (e.start(), e.end()));
            prop_assert_eq!(span, Some((start, end)));
        }
        for entity in entities.iter().filter(|e| e.entity_type == EntityType::Date) {
            prop_assert_eq!(entity.start(), "É📰 ".chars().count());
        }
    }

    #[test]
    fn emails_detected(user in "[a-z]{3,10}", domain in "[a-z]{3,8}") {
        let text = format!("Contact: {}@{}.com", user, domain);
        let ner = RegexNER::new();
        let entities = ner.extract_entities(&text, None).unwrap();
        prop_assert!(entities.iter().any(|e|
            e.entity_type == EntityType::Email
        ));
    }

    #[test]
    fn urls_detected(path in "[a-z]{1,10}") {
        let text = format!("Visit https://example.com/{}", path);
        let ner = RegexNER::new();
        let entities = ner.extract_entities(&text, None).unwrap();
        prop_assert!(entities.iter().any(|e|
            e.entity_type == EntityType::Url
        ));
    }

    #[test]
    fn iso_dates_detected(y in 2000u32..2030, m in 1u32..13, d in 1u32..29) {
        let text = format!("Date: {:04}-{:02}-{:02}", y, m, d);
        let ner = RegexNER::new();
        let entities = ner.extract_entities(&text, None).unwrap();
        prop_assert!(entities.iter().any(|e| e.entity_type == EntityType::Date));
    }

    #[test]
    fn no_overlapping_entities(text in ".{0,100}") {
        let ner = RegexNER::new();
        if let Ok(entities) = ner.extract_entities(&text, None) {
            for i in 0..entities.len() {
                for j in (i + 1)..entities.len() {
                    let e1 = &entities[i];
                    let e2 = &entities[j];
                    let overlap = e1.start() < e2.end() && e2.start() < e1.end();
                    prop_assert!(!overlap, "Overlap: {:?} and {:?}", e1, e2);
                }
            }
        }
    }
}
