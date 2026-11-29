use anno::{Model, StackedNER};

fn main() {
    let ner = StackedNER::default();
    let text = "John met Mary in Paris.";

    // With default features, the stack can load ONNX models on first use. With
    // `--no-default-features`, it uses the pattern and heuristic layers.
    let entities = ner
        .extract_entities(text, None)
        .expect("NER should succeed");

    for e in entities {
        println!(
            "{} [{}] ({},{}) {:.2}",
            e.text,
            e.entity_type,
            e.start(),
            e.end(),
            e.confidence
        );
    }
}
