//! Info command - Show model and version info

use super::super::output::color;
use super::models::{self, ModelsAction, ModelsArgs};

/// Execute the info command.
pub fn run() -> Result<(), String> {
    println!();
    println!("{}", color("1;36", "anno"));
    println!("  Information Extraction: NER + Coreference");
    println!();
    println!("{}:", color("1;33", "Version"));
    println!("  {}", env!("CARGO_PKG_VERSION"));
    println!();
    models::run(ModelsArgs {
        action: ModelsAction::List,
    })?;
    println!(
        "Run 'anno models explain extract' to see which learned model this installation would try."
    );
    println!();

    println!("{}:", color("1;33", "Enabled Features"));
    #[allow(clippy::vec_init_then_push)] // Feature-gated pushes can't use vec![]
    let features: Vec<&str> = {
        #[allow(unused_mut)] // Some builds compile with none of these cfg-gated pushes.
        let mut v = Vec::with_capacity(4);
        #[cfg(feature = "onnx")]
        v.push("onnx");
        #[cfg(all(feature = "onnx-local", not(feature = "onnx")))]
        v.push("onnx-local");
        #[cfg(feature = "candle")]
        v.push("candle");
        #[cfg(feature = "eval")]
        v.push("eval");
        #[cfg(feature = "eval-bias")]
        v.push("eval-bias");
        v
    };
    if features.is_empty() {
        println!("  (default features only)");
    } else {
        println!("  {}", features.join(", "));
    }
    println!();

    Ok(())
}
