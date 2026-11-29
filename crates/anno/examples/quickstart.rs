/// Quickstart using the learned backend selected by `anno::extract()`.
///
/// The default features allow model downloads. For an offline run, populate
/// the default model cache first and set `ANNO_NO_DOWNLOADS=1`.
///
/// ```sh
/// cargo run -p anno --example quickstart
/// ```
fn main() -> anno::Result<()> {
    // One-liner extraction
    let entities = anno::extract("Sophie Wilson designed the ARM processor.")?;

    for e in &entities {
        println!(
            "{} [{}] ({},{}) {:.2}",
            e.text,
            e.entity_type,
            e.start(),
            e.end(),
            e.confidence
        );
    }

    // Filter with EntitySliceExt
    use anno::prelude::*;
    let people: Vec<_> = entities.of_type(&EntityType::Person).collect();
    println!("\nPeople: {}", people.len());

    let confident: Vec<_> = entities.above_confidence(0.8).collect();
    println!("High-confidence: {}", confident.len());

    Ok(())
}
