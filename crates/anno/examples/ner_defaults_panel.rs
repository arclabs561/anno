//! Run one production backend for an entire JSONL panel and report actual Stacked scheduling.
use anno::backends::glinerel::GLiNEREL;
use anno::backends::onnx::BertNEROnnx;
use anno::backends::otter::{Otter, OtterVariant};
use anno::backends::stacked::{StackedExtractionPolicy, StackedLayerOutcome};
use anno::backends::StackedNER;
use anno::{GLiNEROnnx, ZeroShotNER};
use serde::Deserialize;
use serde_json::json;
use std::error::Error;
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
struct Request {
    text: String,
    labels: Vec<String>,
}

enum Backend {
    Prompted(Box<dyn ZeroShotNER>),
    Bert(Box<BertNEROnnx>),
    Stack(StackedNER),
}

fn main() -> Result<(), Box<dyn Error>> {
    let selector = std::env::args().nth(1).ok_or("expected backend name")?;
    let backend = match selector.as_str() {
        "otter-cross" => Backend::Prompted(Box::new(Otter::from_env(OtterVariant::Cross)?)),
        "otter-bi" => Backend::Prompted(Box::new(Otter::from_env(OtterVariant::Bi)?)),
        "glinerel-72m" => Backend::Prompted(Box::new(GLiNEREL::from_env()?)),
        "gliner" => Backend::Prompted(Box::new(GLiNEROnnx::new(anno::DEFAULT_GLINER_MODEL)?)),
        "bert-onnx" => Backend::Bert(Box::new(BertNEROnnx::new(anno::DEFAULT_BERT_ONNX_MODEL)?)),
        "stacked" => Backend::Stack(StackedNER::default()),
        _ => return Err(format!("unknown backend {selector}").into()),
    };
    let threshold = match &backend {
        Backend::Prompted(model) => Some(model.default_threshold()),
        _ => None,
    };
    let layers = match &backend {
        Backend::Stack(stack) => stack.layer_names(),
        _ => vec![selector],
    };
    let mut out = io::stdout().lock();
    writeln!(out, "{}", json!({"threshold": threshold, "layers": layers}))?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let req: Request = serde_json::from_str(&line?)?;
        let labels: Vec<_> = req.labels.iter().map(String::as_str).collect();
        let mut outcomes = vec![];
        let entities = match &backend {
            Backend::Prompted(model) => {
                model.extract_with_types(&req.text, &labels, model.default_threshold())?
            }
            Backend::Bert(model) => model.extract_entities(&req.text, None)?,
            Backend::Stack(stack) => {
                let report = stack.extract_entities_with_report(
                    &req.text,
                    None,
                    StackedExtractionPolicy::Strict,
                )?;
                for layer in report.layer_outcomes() {
                    outcomes.push(match layer {
                        StackedLayerOutcome::Succeeded { layer, .. } => (layer.clone(), "ran"),
                        StackedLayerOutcome::Skipped { layer, .. } => (layer.clone(), "skipped"),
                        _ => return Err("unexpected stack layer outcome".into()),
                    });
                }
                report.into_entities()
            }
        };
        let spans: Vec<_> = entities
            .into_iter()
            .map(|entity| {
                json!([
                    entity.start(),
                    entity.end(),
                    entity.entity_type.as_label(),
                    entity.text
                ])
            })
            .collect();
        writeln!(out, "{}", json!({"spans": spans, "outcomes": outcomes}))?;
        out.flush()?;
    }
    Ok(())
}
