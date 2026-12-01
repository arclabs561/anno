//! Conversion of legacy `pytorch_model.bin` checkpoints for the native loader.

use super::*;

/// Helper function to convert pytorch_model.bin to safetensors format
///
/// # Implementation Options
///
/// 1. **Python subprocess** (pragmatic): Calls Python's safetensors library
/// 2. **Pure Rust** (complex): Requires parsing PyTorch pickle format manually
///
/// PyTorch state dicts use Python pickle format with `torch._utils._rebuild_tensor_v2`
/// which requires parsing complex nested structures. The `tch` crate can load models
/// but doesn't provide direct state dict -> safetensors conversion.
#[cfg(all(feature = "candle", not(target_arch = "wasm32")))]
pub(crate) fn convert_pytorch_to_safetensors(pytorch_path: &Path) -> Result<PathBuf> {
    let safetensors_path = crate::backends::hf_loader::converted_pytorch_weights(pytorch_path);

    // Check if already converted
    if safetensors_path.is_file() {
        log::debug!("Using cached safetensors conversion");
        return Ok(safetensors_path);
    }

    if crate::backends::hf_loader::no_downloads() {
        return Err(Error::Retrieval(
            "ANNO_NO_DOWNLOADS is set; pre-convert PyTorch weights to safetensors before offline loading".into(),
        ));
    }

    log::info!(
        "Converting PyTorch model to safetensors: {:?}",
        pytorch_path
    );

    // Find the conversion script (in scripts/ directory relative to crate root)
    let script_path = if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        Path::new(&manifest_dir).join("scripts/convert_pytorch_to_safetensors.py")
    } else {
        // Fallback: try to find script relative to current executable
        Path::new("scripts/convert_pytorch_to_safetensors.py").to_path_buf()
    };

    // Try uv run first (PEP 723 script with inline dependencies)
    let output = std::process::Command::new("uv")
        .arg("run")
        .arg("--script")
        .arg(&script_path)
        .arg(pytorch_path)
        .arg(&safetensors_path)
        .output()
        .or_else(|_| {
            // Fallback to python3 if uv is not available
            std::process::Command::new("python3")
                .arg(&script_path)
                .arg(pytorch_path)
                .arg(&safetensors_path)
                .output()
        })
        .map_err(|e| {
            Error::Retrieval(format!(
                "Failed to run conversion script (uv or python3 not found?): {}",
                e
            ))
        })?;

    if output.status.success() && safetensors_path.exists() {
        log::info!(
            "Successfully converted to safetensors: {:?}",
            safetensors_path
        );
        return Ok(safetensors_path);
    }

    // If Python conversion failed, provide helpful error
    let error_msg = String::from_utf8_lossy(&output.stderr);
    let stdout_msg = String::from_utf8_lossy(&output.stdout);

    Err(Error::Retrieval(format!(
        "PyTorch to safetensors conversion failed. \
         \
         Script: {:?} \
         Error: {} \
         Output: {} \
         \
         Supply Candle-compatible safetensors or run the converter directly: \
         uv run --script scripts/convert_pytorch_to_safetensors.py \"{}\" \"{}\". \
         The ONNX backend accepts the {} export.",
        script_path,
        error_msg,
        stdout_msg,
        pytorch_path.display(),
        safetensors_path.display(),
        crate::models::GLINER,
    )))
}
