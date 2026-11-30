//! Export entity extraction results to annotation and interchange formats.
//!
//! All functions are pure: they take entities (and optionally relations) and
//! return formatted strings. No file I/O or CLI dependencies.
//!
//! # Formats
//!
//! | Format | Function | Description |
//! |--------|----------|-------------|
//! | brat | [`to_brat()`](crate::export::to_brat) | Standoff annotation (`.ann`) for brat |
//! | CoNLL | [`to_conll()`](crate::export::to_conll) | BIO-tagged tokens (one per line) |
//! | JSONL | [`to_jsonl()`](crate::export::to_jsonl) | One JSON object per entity |
//! | HTML | [`to_html()`](crate::export::to_html) | Inline-annotated `<mark>` elements |
//! | N-Triples | [`to_ntriples()`](crate::export::to_ntriples) | RDF triples |
//! | JSON-LD | [`to_jsonld()`](crate::export::to_jsonld) | Linked data with `@context` |
//! | Graph CSV | [`to_graph_csv()`](crate::export::to_graph_csv) | Node + edge tables for graph DB import |
//!
//! # Example
//!
//! ```
//! use anno::{Model, StackedNER};
//! use anno::export;
//!
//! let m = StackedNER::default();
//! let ents = m.extract_entities("Marie Curie won the Nobel Prize.", None)?;
//! let brat = export::to_brat("Marie Curie won the Nobel Prize.", &ents, false);
//! let conll = export::to_conll("Marie Curie won the Nobel Prize.", &ents);
//! # Ok::<(), anno::Error>(())
//! ```

use crate::{Entity, Relation};

/// Join the records of a line-based format, ending each one with a line feed.
///
/// brat, CoNLL, JSONL and N-Triples are read a record at a time. A document
/// without a final line feed joins its last record to whatever is written
/// after it, so the serializers terminate every record instead of leaving
/// that to each caller.
fn terminated(records: &[String]) -> String {
    let mut out = String::with_capacity(records.iter().map(|r| r.len() + 1).sum());
    for record in records {
        out.push_str(record);
        out.push('\n');
    }
    out
}

/// Export entities in brat standoff format (`.ann`).
///
/// Each entity becomes a `T`-annotation line. When `include_confidence` is true,
/// `A`-annotation lines are added with confidence scores. Every line ends with
/// a line feed, so further records can be appended directly.
///
/// Both brat and Anno count Unicode characters from the start of the source
/// document. Offsets are half-open. A mention crossing a line break uses one
/// record with semicolon-separated spans. Its reference text joins the pieces
/// with a space. For discontinuous mentions, each segment's reference text
/// comes from the supplied source.
pub fn to_brat(text: &str, entities: &[Entity], include_confidence: bool) -> String {
    let mut lines = Vec::new();
    let offsets = std::cell::OnceCell::new();
    for (idx, entity) in entities.iter().enumerate() {
        let tid = format!("T{}", idx + 1);
        let label = entity.entity_type.as_label();
        let mut spans = Vec::new();
        let mut reference_parts = Vec::new();
        let mut add_segment = |start, end, surface: &str| {
            if !surface.contains(['\r', '\n']) {
                spans.push(format!("{start} {end}"));
                reference_parts.push(surface.to_owned());
                return;
            }
            let mut pos = start;
            let mut pieces = surface.split(['\r', '\n']).peekable();
            while let Some(piece) = pieces.next() {
                let end = pos + piece.chars().count();
                // Empty endpoints keep leading and trailing breaks in the mention.
                if !piece.is_empty() || pos == start || pieces.peek().is_none() {
                    spans.push(format!("{pos} {end}"));
                    reference_parts.push(piece.to_owned());
                }
                pos = end + 1;
            }
        };
        if let Some(span) = entity
            .discontinuous_span
            .as_ref()
            .filter(|s| s.is_discontinuous())
        {
            let offsets = offsets.get_or_init(|| crate::offset::build_char_to_byte_map(text));
            for segment in span.segments() {
                let byte = |index| offsets.get(index).copied().unwrap_or(text.len());
                add_segment(
                    segment.start,
                    segment.end,
                    &text[byte(segment.start)..byte(segment.end)],
                );
            }
        } else {
            add_segment(entity.start(), entity.end(), &entity.text);
        }
        let line = format!(
            "{tid}\t{label} {}\t{}",
            spans.join(";"),
            reference_parts.join(" ")
        );
        if include_confidence {
            let aid = format!("A{}", idx + 1);
            lines.push(line);
            lines.push(format!(
                "{}\tConfidence {} {:.2}",
                aid, tid, entity.confidence
            ));
        } else {
            lines.push(line);
        }
    }
    terminated(&lines)
}

/// Export entities as an inline-annotated HTML fragment.
///
/// Renders the source text with each entity wrapped in a
/// `<mark class="entity entity-<type>">...</mark>` element, plus a trailing
/// superscript label. The output is a self-contained HTML block — paste into
/// a page, a notebook, or a server-rendered view.
///
/// No CSS is emitted. Style with rules like:
///
/// ```css
/// .entity       { padding: 0.15em 0.25em; border-radius: 0.25em; }
/// .entity-PER   { background: #fde68a; }
/// .entity-ORG   { background: #bfdbfe; }
/// .entity-LOC   { background: #bbf7d0; }
/// ```
///
/// Entity text and labels are HTML-escaped. Overlapping entities are resolved
/// by keeping the earliest-starting entity and dropping later overlaps (same
/// greedy policy as `pii::redact`).
///
/// # Example
///
/// ```
/// use anno::export;
/// use anno::{Entity, EntityType};
///
/// let text = "Alice met Bob.";
/// let entities = vec![
///     Entity::new("Alice", EntityType::Person, 0, 5, 0.9),
///     Entity::new("Bob", EntityType::Person, 10, 13, 0.9),
/// ];
/// let html = export::to_html(text, &entities);
/// assert!(html.contains("<mark"));
/// ```
pub fn to_html(text: &str, entities: &[Entity]) -> String {
    // Dedup + keep earliest-starting non-overlapping entities.
    let mut sorted: Vec<&Entity> = entities.iter().collect();
    sorted.sort_by(|a, b| a.start().cmp(&b.start()).then(b.end().cmp(&a.end())));
    let mut max_end = 0;
    sorted.retain(|e| {
        if e.start() < max_end {
            false
        } else {
            max_end = e.end();
            true
        }
    });

    fn escape(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    }

    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 64 * sorted.len());
    let mut cursor = 0;

    for e in sorted {
        if e.start() > cursor {
            let between: String = chars[cursor..e.start()].iter().collect();
            out.push_str(&escape(&between));
        }
        let ent_text: String = chars[e.start()..e.end()].iter().collect();
        let label = e.entity_type.as_label();
        out.push_str(&format!(
            "<mark class=\"entity entity-{}\">{}<sup>{}</sup></mark>",
            escape(label),
            escape(&ent_text),
            escape(label),
        ));
        cursor = e.end();
    }
    if cursor < chars.len() {
        let tail: String = chars[cursor..].iter().collect();
        out.push_str(&escape(&tail));
    }
    out
}

/// Export entities in CoNLL BIO-tagged format.
///
/// Produces one token per line with a TAB-separated BIO tag. Entity boundaries
/// split tokens even when mentions touch punctuation or one another. Outside
/// annotations, trailing punctuation forms a separate `O` token.
///
/// BIO represents one layer of annotations. For overlapping spans, keep the
/// earliest start (longest span for a tie) and omit later overlaps. Token rows
/// depend on the supplied mentions. Align predictions and gold to the same
/// tokens and sentence boundaries before using a token-based corpus scorer.
pub fn to_conll(text: &str, entities: &[Entity]) -> String {
    fn outside_tokens(text: &str, lines: &mut Vec<String>) {
        for word in text.split_whitespace() {
            let stem = word.trim_end_matches(['.', ',', ';', ':', '!', '?', ')', ']']);
            for token in [stem, &word[stem.len()..]] {
                if !token.is_empty() {
                    lines.push(format!("{token}\tO"));
                }
            }
        }
    }

    let offsets = crate::offset::build_char_to_byte_map(text);
    let mut sorted: Vec<_> = entities.iter().collect();
    sorted.sort_by_key(|entity| (entity.start(), std::cmp::Reverse(entity.end())));

    let mut lines = Vec::new();
    let mut cursor = 0;
    for entity in sorted {
        let start = offsets.get(entity.start()).copied().unwrap_or(text.len());
        let end = offsets.get(entity.end()).copied().unwrap_or(text.len());
        if start < cursor || start >= end {
            continue;
        }

        outside_tokens(&text[cursor..start], &mut lines);
        let label = entity.entity_type.as_label();
        for (index, token) in text[start..end].split_whitespace().enumerate() {
            let prefix = if index == 0 { "B" } else { "I" };
            lines.push(format!("{token}\t{prefix}-{label}"));
        }
        cursor = end;
    }
    outside_tokens(&text[cursor..], &mut lines);
    terminated(&lines)
}

/// Older grounded records store the enclosing text. Exclude lexical gaps from
/// the label but retain line breaks, just as the BRAT/JSONL importer does.
pub(crate) fn annotation_surface(entity: &Entity) -> std::borrow::Cow<'_, str> {
    let coverage = entity.coverage();
    let segments = coverage.ranges();
    if let [first, .., last] = segments {
        let base = first.start;
        let bytes = crate::offset::build_char_to_byte_map(&entity.text);
        if bytes.len() - 1 == last.end - base {
            let slice =
                |start: usize, end: usize| &entity.text[bytes[start - base]..bytes[end - base]];
            if segments.windows(2).any(|parts| {
                !slice(parts[0].end, parts[1].start)
                    .bytes()
                    .all(|c| matches!(c, b'\r' | b'\n'))
            }) {
                return segments
                    .iter()
                    .map(|part| slice(part.start, part.end))
                    .collect::<Vec<_>>()
                    .join(" ")
                    .into();
            }
        }
    }
    entity.text.as_str().into()
}

/// Export entities as JSONL (one JSON object per entity). Discontinuous
/// entities include their original character ranges. For a legacy bounding
/// surface with lexical gaps, only the covered pieces are emitted, joined
/// with spaces. A multiline surface split only by line breaks is retained.
///
/// `source_label` is an arbitrary string identifying the source document
/// (e.g., a filename or URI).
pub fn to_jsonl(entities: &[Entity], source_label: &str, include_confidence: bool) -> String {
    let records: Vec<String> = entities
        .iter()
        .map(|e| {
            let mut obj = serde_json::json!({
                "text": annotation_surface(e),
                "type": e.entity_type.as_label(),
                "start": e.start(),
                "end": e.end(),
                "source": source_label,
            });
            let coverage = e.coverage();
            if coverage.ranges().len() > 1 {
                obj["segments"] = serde_json::json!(coverage.ranges());
            }
            if include_confidence {
                obj["confidence"] = serde_json::json!(e.confidence);
            }
            obj.to_string()
        })
        .collect();
    terminated(&records)
}

// ---------------------------------------------------------------------------
// RDF helpers
// ---------------------------------------------------------------------------

fn escape_ntriples(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn uri_safe(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Encode a complete value as a single path segment, including literal percent signs.
pub(crate) fn iri_component(value: &str) -> percent_encoding::PercentEncode<'_> {
    percent_encoding::utf8_percent_encode(value, percent_encoding::NON_ALPHANUMERIC)
}

fn document_iri(base_uri: &str, label: &str) -> String {
    format!(
        "{}/doc/{}",
        base_uri.trim_end_matches('/'),
        iri_component(label)
    )
}

fn additional_segments(entity: &Entity) -> &[std::ops::Range<usize>] {
    let Some(span) = &entity.discontinuous_span else {
        return &[];
    };
    match span.segments() {
        [single] if single.start == entity.start() && single.end == entity.end() => &[],
        segments => segments,
    }
}

/// Lexical form of anno:sourceSegments, shared by all three RDF writers.
pub(crate) fn rdf_source_segments(entity: &Entity) -> Option<String> {
    let coverage = entity.coverage();
    let segments = coverage.ranges();
    (segments.len() > 1).then(|| {
        segments
            .iter()
            .map(|r| format!("{} {}", r.start, r.end))
            .collect::<Vec<_>>()
            .join(";")
    })
}

/// Each RDF subject identifies a typed occurrence in one document revision.
/// Its identity survives reordering or rescoring the model output.
pub(crate) fn occurrence_iris(entities: &[Entity], doc_iri: &str, base_uri: &str) -> Vec<String> {
    use std::fmt::Write;
    let prefix = format!(
        "{}/mention/v2/{}",
        base_uri.trim_end_matches('/'),
        iri_component(doc_iri)
    );
    entities
        .iter()
        .map(|entity| {
            let mut iri = format!(
                "{prefix}/{}/{}-{}",
                iri_component(entity.entity_type.as_label()),
                entity.start(),
                entity.end()
            );
            for range in additional_segments(entity) {
                write!(iri, "/{}-{}", range.start, range.end).expect("write to String");
            }
            if let Some(visual) = &entity.visual_span {
                // Visual-only entities use 0..0 for their text range. Preserve their
                // complete page/geometry locator, including hybrid text and boxes.
                let locator =
                    serde_json::to_string(visual).expect("Span contains only scalar values");
                write!(iri, "/visual/{}", iri_component(&locator)).expect("write to String");
            } else if entity.start() == entity.end() {
                write!(iri, "/empty/{}", iri_component(&entity.text)).expect("write to String");
            }
            iri
        })
        .collect()
}

/// Encode the exact label as one IRI path segment. Keep established relation
/// IRIs for letters, numbers, underscores and hyphens, including Unicode letters.
pub(crate) fn relation_iri(base_uri: &str, label: &str) -> String {
    use std::fmt::Write;

    let mut iri = format!("{}/rel/", base_uri.trim_end_matches('/'));
    for c in label.chars() {
        if c.is_alphanumeric() || matches!(c, '_' | '-') {
            iri.push(c);
        } else {
            for byte in c.encode_utf8(&mut [0; 4]).bytes() {
                write!(iri, "%{byte:02X}").expect("writing to a String cannot fail");
            }
        }
    }
    iri
}

/// Resolve a relation endpoint to exactly one exported entity.
///
/// A relation owns cloned endpoint entities, so pointer identity is unavailable.
/// Match the stable mention identity instead. When duplicate entities still share
/// that identity, omit the relation rather than binding it arbitrarily.
pub fn resolved_relations<'a>(
    entities: &'a [Entity],
    relations: &'a [Relation],
) -> impl Iterator<Item = (&'a Relation, usize, usize)> {
    let mut by_span = std::collections::HashMap::new();
    if !relations.is_empty() {
        for (i, e) in entities.iter().enumerate() {
            by_span
                .entry((e.text.as_str(), e.start(), e.end()))
                .or_insert_with(Vec::new)
                .push(i);
        }
    }
    let resolve = move |endpoint: &Entity| {
        let indexes = by_span.get(&(endpoint.text.as_str(), endpoint.start(), endpoint.end()))?;
        let mut matching = indexes.iter().copied().filter(|&i| {
            let e = &entities[i];
            e.entity_type == endpoint.entity_type
                && e.canonical_id == endpoint.canonical_id
                && endpoint
                    .kb_id
                    .as_ref()
                    .is_none_or(|id| e.kb_id.as_ref() == Some(id))
                && additional_segments(e) == additional_segments(endpoint)
                && e.visual_span == endpoint.visual_span
        });
        let first = matching.next()?;
        matching.next().is_none().then_some(first)
    };
    relations
        .iter()
        .filter_map(move |rel| Some((rel, resolve(&rel.head)?, resolve(&rel.tail)?)))
}

/// Minimal CSV field escaping.
fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains(['\r', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Export entities and relations as RDF N-Triples.
///
/// `doc_label` identifies the source document (used in provenance triples).
pub fn to_ntriples(
    entities: &[Entity],
    relations: &[Relation],
    doc_label: &str,
    base_uri: &str,
) -> String {
    to_ntriples_for_document(
        entities,
        relations,
        &document_iri(base_uri, doc_label),
        base_uri,
    )
}

/// Export N-Triples referring to the caller's absolute, versioned document IRI.
pub fn to_ntriples_for_document(
    entities: &[Entity],
    relations: &[Relation],
    doc_iri: &str,
    base_uri: &str,
) -> String {
    let mut lines = Vec::new();
    let base = base_uri.trim_end_matches('/');
    let anno_ns = format!("{}/vocab#", base);
    let doc = format!("<{doc_iri}>");

    let rdf_type = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>";
    let rdfs_label = "<http://www.w3.org/2000/01/rdf-schema#label>";

    let ent_uri = occurrence_iris(entities, doc_iri, base_uri);

    for (idx, entity) in entities.iter().enumerate() {
        let ent = format!("<{}>", ent_uri[idx]);
        let type_uri = format!(
            "<{}{}Type>",
            anno_ns,
            uri_safe(entity.entity_type.as_label())
        );
        lines.push(format!("{} {} {} .", ent, rdf_type, type_uri));
        lines.push(format!(
            "{} {} \"{}\" .",
            ent,
            rdfs_label,
            escape_ntriples(&annotation_surface(entity))
        ));
        lines.push(format!(
            "{} <{}startOffset> \"{}\"^^<http://www.w3.org/2001/XMLSchema#integer> .",
            ent,
            anno_ns,
            entity.start()
        ));
        lines.push(format!(
            "{} <{}endOffset> \"{}\"^^<http://www.w3.org/2001/XMLSchema#integer> .",
            ent,
            anno_ns,
            entity.end()
        ));
        if let Some(segments) = rdf_source_segments(entity) {
            lines.push(format!("{ent} <{anno_ns}sourceSegments> \"{segments}\" ."));
        }
        lines.push(format!(
            "{} <{}confidence> \"{}\"^^<http://www.w3.org/2001/XMLSchema#float> .",
            ent, anno_ns, entity.confidence
        ));
        lines.push(format!(
            "{} <http://www.w3.org/ns/prov#hadPrimarySource> {} .",
            ent, doc
        ));
    }

    for (rel, h, t) in resolved_relations(entities, relations) {
        let pred = relation_iri(base, &rel.relation_type);
        lines.push(format!("<{}> <{}> <{}> .", ent_uri[h], pred, ent_uri[t]));
    }

    terminated(&lines)
}

/// Export entities and relations as JSON-LD with `@context`.
///
/// `doc_label` identifies the source document.
pub fn to_jsonld(
    entities: &[Entity],
    relations: &[Relation],
    doc_label: &str,
    include_confidence: bool,
    base_uri: &str,
) -> String {
    to_jsonld_for_document(
        entities,
        relations,
        &document_iri(base_uri, doc_label),
        include_confidence,
        base_uri,
    )
}

/// Export JSON-LD referring to the caller's absolute, versioned document IRI.
pub fn to_jsonld_for_document(
    entities: &[Entity],
    relations: &[Relation],
    doc_iri: &str,
    include_confidence: bool,
    base_uri: &str,
) -> String {
    let base = base_uri.trim_end_matches('/');
    let anno_ns = format!("{}/vocab#", base);
    let entity_ids = occurrence_iris(entities, doc_iri, base_uri);

    let mut rel_by_head: std::collections::HashMap<usize, Vec<serde_json::Value>> =
        std::collections::HashMap::new();
    for (rel, h, t) in resolved_relations(entities, relations) {
        rel_by_head.entry(h).or_default().push(serde_json::json!({
            "@type": relation_iri(base, &rel.relation_type),
            "target": { "@id": entity_ids[t] }
        }));
    }

    let graph: Vec<serde_json::Value> = entities
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let id = &entity_ids[i];
            let mut node = serde_json::json!({
                "@id": id,
                "@type": format!("{}{}Type", anno_ns, uri_safe(e.entity_type.as_label())),
                "rdfs:label": annotation_surface(e),
                "anno:startOffset": e.start(),
                "anno:endOffset": e.end(),
                "prov:hadPrimarySource": {
                    "@id": doc_iri
                }
            });
            if let Some(segments) = rdf_source_segments(e) {
                node["anno:sourceSegments"] = serde_json::Value::String(segments);
            }
            if include_confidence {
                node["anno:confidence"] = serde_json::json!(e.confidence);
            }
            if let Some(rels) = rel_by_head.get(&i) {
                node["anno:relations"] = serde_json::json!(rels);
            }
            node
        })
        .collect();

    let doc = serde_json::json!({
        "@context": {
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "prov": "http://www.w3.org/ns/prov#",
            "anno": anno_ns,
            "target": "anno:target",
            "xsd": "http://www.w3.org/2001/XMLSchema#"
        },
        "@graph": graph
    });

    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
}

/// Export entities and relations as graph-compatible CSV tables.
///
/// Returns `(nodes_csv, edges_csv)`. When relations are available, edges are
/// semantic triples. Otherwise, co-occurrence edges (within 200 chars) are used.
///
/// `source_label` identifies the source document.
pub fn to_graph_csv(
    entities: &[Entity],
    relations: &[Relation],
    source_label: &str,
    include_confidence: bool,
) -> (String, String) {
    graph_csv(entities, relations, source_label, include_confidence, true)
}

/// Write recorded edges only, including a header-only edge table when none were recorded.
pub fn to_recorded_graph_csv(
    entities: &[Entity],
    relations: &[Relation],
    source_label: &str,
    include_confidence: bool,
) -> (String, String) {
    graph_csv(entities, relations, source_label, include_confidence, false)
}

fn graph_csv(
    entities: &[Entity],
    relations: &[Relation],
    source_label: &str,
    include_confidence: bool,
    cooccurrence: bool,
) -> (String, String) {
    let entity_ids: Vec<String> = entities
        .iter()
        .enumerate()
        .map(|(i, e)| {
            format!(
                "{}:{}_{}",
                uri_safe(&e.entity_type.as_label().to_lowercase()),
                i,
                uri_safe(&e.text)
            )
        })
        .collect();

    let source = csv_escape(source_label);

    // Nodes CSV
    let mut nodes = String::from("id,entity_type,text,start,end,source");
    if include_confidence {
        nodes.push_str(",confidence");
    }
    nodes.push('\n');
    for (i, e) in entities.iter().enumerate() {
        nodes.push_str(&format!(
            "{},{},{},{},{},{}",
            csv_escape(&entity_ids[i]),
            csv_escape(e.entity_type.as_label()),
            csv_escape(&e.text),
            e.start(),
            e.end(),
            source,
        ));
        if include_confidence {
            nodes.push_str(&format!(",{:.4}", e.confidence));
        }
        nodes.push('\n');
    }

    // Edges CSV
    let mut edges = String::from("from,to,rel_type,confidence,source\n");

    if !relations.is_empty() {
        for (rel, h, t) in resolved_relations(entities, relations) {
            edges.push_str(&format!(
                "{},{},{},{:.4},{source}\n",
                csv_escape(&entity_ids[h]),
                csv_escape(&entity_ids[t]),
                csv_escape(&rel.relation_type),
                rel.confidence,
            ));
        }
    } else if cooccurrence {
        const COOCCUR_WINDOW: usize = 200;
        for (i, a) in entities.iter().enumerate() {
            for (j, b) in entities.iter().enumerate().skip(i + 1) {
                let distance = if a.end() <= b.start() {
                    b.start().saturating_sub(a.end())
                } else if b.end() <= a.start() {
                    a.start().saturating_sub(b.end())
                } else {
                    0
                };
                if distance <= COOCCUR_WINDOW {
                    edges.push_str(&format!(
                        "{},{},CO_OCCURS,1.0000,{source}\n",
                        csv_escape(&entity_ids[i]),
                        csv_escape(&entity_ids[j]),
                    ));
                }
            }
        }
    }

    (nodes, edges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EntityType;

    /// Custom type labels can contain characters that IRIREF forbids, such
    /// as spaces; the N-Triples output must still use valid IRIs.
    #[test]
    fn ntriples_iris_are_valid_for_custom_types_with_spaces() {
        let e = Entity::new(
            "aspirin allergy",
            EntityType::custom("Medical Condition", crate::EntityCategory::Misc),
            0,
            15,
            0.9,
        );
        let nt = to_ntriples(&[e], &[], "doc", "http://example.org");
        let mut iris = 0;
        for line in nt.lines() {
            let mut rest = line;
            while let Some(i) = rest.find('<') {
                let Some(j) = rest[i..].find('>') else { break };
                let iri = &rest[i + 1..i + j];
                assert!(!iri.contains(' '), "invalid IRI <{iri}> in line: {line}");
                iris += 1;
                rest = &rest[i + j + 1..];
            }
        }
        assert!(iris > 0, "{nt}");
        assert!(nt.contains("Medical_ConditionType>"), "{nt}");
    }

    #[test]
    fn brat_basic() {
        let text = "Apple CEO Tim Cook is here.";
        let entities = vec![
            Entity::new("Apple", EntityType::Organization, 0, 5, 0.9),
            Entity::new("Tim Cook", EntityType::Person, 10, 18, 0.95),
        ];
        let output = to_brat(text, &entities, false);
        assert!(output.contains("T1\tORG 0 5\tApple"));
        assert!(output.contains("T2\tPER 10 18\tTim Cook"));
    }

    #[test]
    fn brat_with_confidence() {
        let text = "Apple is great.";
        let entities = vec![Entity::new("Apple", EntityType::Organization, 0, 5, 0.9)];
        let output = to_brat(text, &entities, true);
        assert!(output.contains("A1\tConfidence T1 0.90"));
    }

    #[test]
    fn conll_splits_trailing_period_from_entity() {
        let text = "Apple CEO Tim Cook.";
        let entities = vec![
            Entity::new("Apple", EntityType::Organization, 0, 5, 0.9),
            Entity::new("Tim Cook", EntityType::Person, 10, 18, 0.9),
        ];
        let output = to_conll(text, &entities);
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines[0], "Apple\tB-ORG");
        assert_eq!(lines[1], "CEO\tO");
        assert_eq!(lines[2], "Tim\tB-PER");
        assert_eq!(lines[3], "Cook\tI-PER");
        assert_eq!(lines[4], ".\tO");
        assert_eq!(lines.len(), 5);
    }

    #[test]
    fn conll_keeps_adjacent_annotations_and_outside_characters_separate() {
        let entities = [
            Entity::new("Zoë", EntityType::Person, 1, 4, 1.0),
            Entity::new("Léa", EntityType::Person, 5, 8, 1.0),
        ];
        assert_eq!(
            to_conll("«Zoë/Léa»", &entities),
            "«\tO\nZoë\tB-PER\n/\tO\nLéa\tB-PER\n»\tO\n"
        );
    }

    #[test]
    fn conll_keeps_punctuation_inside_the_annotated_name() {
        let entities = [Entity::new(
            "Acme Inc.",
            EntityType::Organization,
            1,
            10,
            1.0,
        )];
        assert_eq!(
            to_conll("(Acme Inc.)", &entities),
            "(\tO\nAcme\tB-ORG\nInc.\tI-ORG\n)\tO\n"
        );
    }

    #[test]
    fn conll_flattens_overlaps_and_starts_adjacent_entities() {
        let entities = [
            Entity::new("York", EntityType::Location, 4, 8, 1.0),
            Entity::new("New", EntityType::Location, 0, 3, 1.0),
            Entity::new("New York", EntityType::Location, 0, 8, 1.0),
            Entity::new("US", EntityType::Location, 8, 10, 1.0),
        ];
        assert_eq!(
            to_conll("New YorkUS", &entities),
            "New\tB-LOC\nYork\tI-LOC\nUS\tB-LOC\n"
        );
    }

    #[test]
    fn conll_no_trailing_punct() {
        let text = "Tim Cook spoke";
        let entities = vec![Entity::new("Tim Cook", EntityType::Person, 0, 8, 0.9)];
        let output = to_conll(text, &entities);
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines[0], "Tim\tB-PER");
        assert_eq!(lines[1], "Cook\tI-PER");
        assert_eq!(lines[2], "spoke\tO");
    }

    #[test]
    fn line_based_formats_end_every_record_and_concatenate() {
        let text = "Ada met Zoë";
        let entities = vec![
            Entity::new("Ada", EntityType::Person, 0, 3, 0.9),
            Entity::new("Zoë", EntityType::Person, 8, 11, 0.9),
        ];
        let outputs = [
            to_brat(text, &entities, true),
            to_conll(text, &entities),
            to_jsonl(&entities, "doc", true),
            to_ntriples(&entities, &[], "doc", "urn:test:"),
        ];
        for output in &outputs {
            assert!(output.ends_with('\n') && !output.ends_with("\n\n"));
            // Two documents written back to back keep one record per line.
            let twice = format!("{output}{output}");
            assert_eq!(twice.lines().count(), 2 * output.lines().count());
        }
        for line in outputs[2].repeat(2).lines() {
            serde_json::from_str::<serde_json::Value>(line).expect("one JSON value per line");
        }
        assert!(outputs[3].lines().all(|line| line.ends_with(" .")));

        // No records, no bytes: an empty export stays an empty file.
        assert_eq!(to_brat(text, &[], true), "");
        assert_eq!(to_jsonl(&[], "doc", true), "");
        assert_eq!(to_ntriples(&[], &[], "doc", "urn:test:"), "");
        assert_eq!(to_conll("", &[]), "");
    }

    #[test]
    fn jsonl_basic() {
        let entities = vec![Entity::new("Apple", EntityType::Organization, 0, 5, 0.9)];
        let output = to_jsonl(&entities, "test.txt", true);
        let parsed: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(parsed["text"], "Apple");
        assert_eq!(parsed["type"], "ORG");
        assert_eq!(parsed["source"], "test.txt");
    }

    #[test]
    fn graph_csv_cooccurrence_fallback() {
        let entities = vec![
            Entity::new("Apple", EntityType::Organization, 0, 5, 0.9),
            Entity::new("Tim Cook", EntityType::Person, 10, 18, 0.95),
        ];
        let (nodes, edges) = to_graph_csv(&entities, &[], "test,edition.txt", false);
        assert!(nodes.contains("Apple"));
        assert!(nodes.contains("Tim Cook"));
        assert!(edges.contains("CO_OCCURS,1.0000,\"test,edition.txt\""));
    }

    #[test]
    fn conll_non_ascii() {
        // "cafe" with accent: "caf\u{e9}" is 4 chars but 5 bytes
        let text = "Visit caf\u{e9} in Paris today.";
        let entities = vec![Entity::new("Paris", EntityType::Location, 14, 19, 0.9)];
        let output = to_conll(text, &entities);
        assert!(output.contains("Paris\tB-LOC"), "got: {}", output);
    }

    #[test]
    fn conll_multi_word_entity() {
        let text = "The United States of America is large.";
        let entities = vec![Entity::new(
            "United States of America",
            EntityType::Location,
            4,
            28,
            0.9,
        )];
        let output = to_conll(text, &entities);
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines[0], "The\tO");
        assert_eq!(lines[1], "United\tB-LOC");
        assert_eq!(lines[2], "States\tI-LOC");
        assert_eq!(lines[3], "of\tI-LOC");
        assert_eq!(lines[4], "America\tI-LOC");
        assert_eq!(lines[5], "is\tO");
    }

    #[test]
    fn brat_multiple_entities_ascii() {
        let text = "Alice met Bob in London.";
        let entities = vec![
            Entity::new("Alice", EntityType::Person, 0, 5, 0.95),
            Entity::new("Bob", EntityType::Person, 10, 13, 0.9),
            Entity::new("London", EntityType::Location, 17, 23, 0.85),
        ];
        let output = to_brat(text, &entities, false);
        assert!(output.contains("T1\tPER 0 5\tAlice"));
        assert!(output.contains("T2\tPER 10 13\tBob"));
        assert!(output.contains("T3\tLOC 17 23\tLondon"));
    }

    #[test]
    fn graph_csv_with_relations() {
        let alice = Entity::new("Alice", EntityType::Person, 0, 5, 0.9);
        let acme = Entity::new("Acme", EntityType::Organization, 20, 24, 0.85);
        let rel = Relation::new(alice.clone(), acme.clone(), "WORKS_AT", 0.8);
        let (nodes, edges) = to_graph_csv(&[alice, acme], &[rel], "test.txt", true);
        assert!(nodes.contains("Alice"));
        assert!(nodes.contains("Acme"));
        assert!(edges.contains("WORKS_AT"));
        assert!(
            !edges.contains("CO_OCCURS"),
            "relations should suppress co-occurrence"
        );
    }

    #[test]
    fn relation_exports_bind_typed_full_span_endpoints() {
        let product = Entity::new(
            "Apple",
            EntityType::custom("PRODUCT", crate::EntityCategory::Misc),
            0,
            5,
            0.9,
        );
        let entities = vec![
            Entity::new("Apple", EntityType::Organization, 0, 5, 0.9),
            Entity::new(
                "Apple",
                EntityType::custom("PRODUCT", crate::EntityCategory::Misc),
                0,
                6,
                0.9,
            ),
            product.clone(),
            Entity::new("Tim Cook", EntityType::Person, 10, 18, 0.95),
        ];
        let relation = Relation::new(product, entities[3].clone(), "MAKES", 0.8);

        let ntriples = to_ntriples(
            &entities,
            std::slice::from_ref(&relation),
            "test.txt",
            "http://example.org",
        );
        let ids = occurrence_iris(
            &entities,
            &document_iri("http://example.org", "test.txt"),
            "http://example.org",
        );
        assert!(ntriples.contains(&format!(
            "<{}> <http://example.org/rel/MAKES> <{}> .",
            ids[2], ids[3]
        )));

        let jsonld = to_jsonld(
            &entities,
            std::slice::from_ref(&relation),
            "test.txt",
            false,
            "http://example.org",
        );
        let jsonld: serde_json::Value = serde_json::from_str(&jsonld).unwrap();
        let relations = &jsonld["@graph"][2]["anno:relations"];
        assert_eq!(relations[0]["target"]["@id"], ids[3]);

        let (_, csv) = to_graph_csv(&entities, &[relation], "test.txt", false);
        assert!(csv.contains("product:2_Apple,per:3_Tim_Cook,MAKES,0.8000"));
        assert!(!csv.contains("org:0_Apple,per:3_Tim_Cook,MAKES"));
        assert!(!csv.contains("product:1_Apple,per:3_Tim_Cook,MAKES"));
    }

    #[test]
    fn relation_exports_skip_ambiguous_endpoints() {
        let product = Entity::new(
            "Apple",
            EntityType::custom("PRODUCT", crate::EntityCategory::Misc),
            0,
            5,
            0.9,
        );
        let entities = vec![
            product.clone(),
            product.clone(),
            Entity::new("Tim Cook", EntityType::Person, 10, 18, 0.95),
        ];
        let relation = Relation::new(product, entities[2].clone(), "MAKES", 0.8);

        let ntriples = to_ntriples(
            &entities,
            std::slice::from_ref(&relation),
            "test.txt",
            "http://example.org",
        );
        assert!(!ntriples.contains("/rel/MAKES>"));

        let jsonld = to_jsonld(
            &entities,
            std::slice::from_ref(&relation),
            "test.txt",
            false,
            "http://example.org",
        );
        assert!(!jsonld.contains("anno:relations"));

        let (_, csv) = to_graph_csv(&entities, &[relation], "test.txt", false);
        assert_eq!(csv, "from,to,rel_type,confidence,source\n");
    }

    #[test]
    fn ntriples_basic() {
        let entities = vec![Entity::new("Alice", EntityType::Person, 0, 5, 0.9)];
        let output = to_ntriples(&entities, &[], "test.txt", "http://example.org");
        assert!(output.contains("rdf-syntax-ns#type"));
        assert!(output.contains("rdf-schema#label"));
        assert!(output.contains("Alice"));
    }

    #[test]
    fn jsonld_basic() {
        let entities = vec![Entity::new("Alice", EntityType::Person, 0, 5, 0.9)];
        let output = to_jsonld(&entities, &[], "test.txt", true, "http://example.org");
        assert!(output.contains("@context"));
        assert!(output.contains("@graph"));
        assert!(output.contains("Alice"));
        assert!(output.contains("confidence"));
    }

    #[test]
    fn brat_spans_index_the_decoded_source() {
        let text = "😀 Zoe\u{301}\nZoë and Zoë";
        let entities = [
            Entity::new("Zoe\u{301}", EntityType::Person, 2, 6, 0.9),
            Entity::new("Zoë", EntityType::Person, 7, 10, 0.9),
            Entity::new("Zoë", EntityType::Person, 15, 18, 0.9),
        ];
        assert_eq!(
            to_brat(text, &entities, false),
            "T1\tPER 2 6\tZoe\u{301}\nT2\tPER 7 10\tZoë\nT3\tPER 15 18\tZoë\n"
        );
    }
}
