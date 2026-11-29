use anno::backends::hmm::HmmNER;
use anno::core::grounded::html_source::source_sha256;
use anno::{CrfNER, Model};
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Input {
    id: Value,
    text: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [backend, checkpoint] = args.as_slice() else {
        return Err("usage: classical_hf_probe <crf|hmm> <checkpoint.json>".into());
    };
    let model: Box<dyn Model> = match backend.to_str() {
        Some("crf") => Box::new(CrfNER::from_file(Path::new(checkpoint))?),
        Some("hmm") => Box::new(HmmNER::from_params_json(&fs::read(checkpoint)?)?),
        _ => return Err("unknown model".into()),
    };
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row: Input = serde_json::from_str(&line?)?;
        let chars: Vec<_> = row.text.chars().collect();
        let mut spans = Vec::new();
        for entity in model.extract_entities(&row.text, None)? {
            let (start, end) = (entity.start(), entity.end());
            if start >= end
                || chars
                    .get(start..end)
                    .ok_or("invalid entity range")?
                    .iter()
                    .collect::<String>()
                    != entity.text
            {
                return Err("entity surface differs from Unicode scalar range".into());
            }
            spans.push((start, end, entity.entity_type.as_label().to_owned()));
        }
        serde_json::to_writer(
            &mut output,
            &json!({"id": row.id, "source_sha256": source_sha256(&row.text), "spans": spans}),
        )?;
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}
