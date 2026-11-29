/// Extract entities from multiple documents with one learned model.
///
/// ```sh
/// cargo run -p anno --example batch
/// cargo run -p anno --example batch --features parallel
/// ```
fn main() -> anno::Result<()> {
    let docs = [
        "Marie Curie moved to Paris.",
        "Alan Turing worked at Bletchley Park.",
        "Grace Hopper helped develop COBOL.",
    ];

    #[cfg(not(feature = "parallel"))]
    let results = anno::extract_batch(&docs);
    #[cfg(feature = "parallel")]
    let results = anno::auto()?.par_extract_batch(&docs, None);

    for (i, result) in results.iter().enumerate() {
        match result {
            Ok(entities) => {
                println!("Doc {}: {} entities", i + 1, entities.len());
                for e in entities {
                    println!("  {} [{}]", e.text, e.entity_type);
                }
            }
            Err(e) => println!("Doc {}: error: {}", i + 1, e),
        }
    }
    Ok(())
}
