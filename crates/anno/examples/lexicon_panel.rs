// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare native heuristic predictions and location lexicon matches on the same text.
//! Supply a JSON array of place names as the only argument. Each stdin JSON line
//! contains a string `id` and `text`. Each stdout line preserves the ID and
//! supplies both sets of predictions in half-open Unicode character coordinates.
use anno::{core::grounded::html_source::source_sha256, Entity, EntityType, HashMapLexicon};
use anno::{HeuristicNER, LexiconNER, Model};
use serde::Deserialize;
use serde_json::{json, Value};
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    text: String,
}

fn spans(entities: Vec<Entity>) -> Vec<Value> {
    entities
        .into_iter()
        .map(|e| {
            json!({
                "type": e.entity_type.as_label(),
                "start": e.start(),
                "end": e.end(),
                "text": e.text,
            })
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("usage: lexicon_panel LOCATIONS.json")?;
    if args.next().is_some() {
        return Err("usage: lexicon_panel LOCATIONS.json".into());
    }
    let names: Vec<String> = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    let mut entries = HashMapLexicon::new("supplied_locations");
    for name in names {
        if name.trim().is_empty() {
            return Err("empty location in supplied lexicon".into());
        }
        entries.insert(name.to_lowercase(), EntityType::Location, 1.0);
    }
    let lexicon = LexiconNER::new(entries);
    let baseline = HeuristicNER::new();
    let mut stdout = io::stdout().lock();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let row: Input = serde_json::from_str(&line?)
            .map_err(|e| format!("invalid input on line {}: {e}", i + 1))?;
        let output = json!({
            "id": row.id,
            "source_sha256": source_sha256(&row.text),
            "baseline_model": baseline.runtime_name(),
            "lexicon_model": lexicon.runtime_name(),
            "baseline": spans(baseline.extract_entities(&row.text, None)?),
            "lexicon": spans(lexicon.extract_entities(&row.text, None)?),
        });
        serde_json::to_writer(&mut stdout, &output)?;
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}
