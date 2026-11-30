//! Python bindings for the `anno` entity extraction crate.
//!
//! Thin binding layer: type conversion and error mapping only. All extraction
//! logic lives in `anno`. The default Python extractor uses Rust's learned NER
//! selector. Choose `Extractor(backend="offline")` for pattern and heuristic rules.
//!
//! Offsets are **character offsets** (Unicode scalar values), which match
//! Python `str` indexing. An entity’s `segments` give its exact source ranges.

use std::collections::BTreeSet;

#[cfg(feature = "fastino")]
use anno::backends::gliner2_fastino::{GLiNER2Fastino, SUPPORTED_GLINER2_FASTINO_MODEL};
use anno::backends::inference::ZeroShotNER;
use anno::backends::otter::{Otter, OtterVariant};
#[cfg(feature = "onnx")]
use anno::{BertNEROnnx, GLiNEROnnx};
use anno::{HeuristicNER, Model, RegexNER, StackedNER};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyString;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Convert an `anno::Error` into the closest Python exception.
///
/// `InvalidInput` maps to `ValueError`; other error variants, including
/// parsing and inference failures, map to `RuntimeError`.
fn to_py_err(err: anno::Error) -> PyErr {
    match err {
        anno::Error::InvalidInput(msg) => PyValueError::new_err(msg),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// An extracted entity span.
///
/// `start` and `end` are character offsets (Unicode code points, end
/// exclusive). They bound the entire mention, including any intervening
/// words. Use `segments` for the exact source ranges.
#[pyclass(frozen, module = "anno_py")]
pub struct Entity {
    /// Surface form supplied by the producing backend.
    #[pyo3(get)]
    text: String,
    /// Entity type label ("PER", "ORG", "LOC", "EMAIL", "DATE", ...).
    #[pyo3(get)]
    label: String,
    /// Start position, character offset (inclusive).
    #[pyo3(get)]
    start: usize,
    /// End position, character offset (exclusive).
    #[pyo3(get)]
    end: usize,
    segmented_span: Option<anno::DiscontinuousSpan>,
    /// Confidence score in [0.0, 1.0].
    #[pyo3(get)]
    confidence: f64,
    /// Backend that produced this entity, when the extractor recorded it.
    ///
    /// This identifies the producing layer, not the requested extractor
    /// configuration or device placement.
    #[pyo3(get)]
    source: Option<String>,
    /// Extraction method recorded by the producing backend, when available.
    #[pyo3(get)]
    method: Option<String>,
    /// Backend-recorded model or artifact version, when available.
    ///
    /// This is absent when the backend did not record a version; it is not
    /// inferred from the extractor name.
    #[pyo3(get)]
    model_version: Option<String>,
}

#[pymethods]
impl Entity {
    /// Ordered (start, end) pairs in Python character offsets, end exclusive.
    /// A contiguous mention has one pair. Slice each pair to recover the source pieces.
    #[getter]
    fn segments(&self) -> Vec<(usize, usize)> {
        match &self.segmented_span {
            Some(span) => span.segments().iter().map(|r| (r.start, r.end)).collect(),
            None => vec![(self.start, self.end)],
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Entity(text={:?}, label={:?}, start={}, end={}, confidence={:.2})",
            self.text, self.label, self.start, self.end, self.confidence
        )
    }
}

impl From<anno::Entity> for Entity {
    fn from(e: anno::Entity) -> Self {
        let source = e
            .provenance
            .as_ref()
            .map(|provenance| provenance.source.to_string());
        let method = e
            .provenance
            .as_ref()
            .map(|provenance| provenance.method.to_string());
        let model_version = e
            .provenance
            .as_ref()
            .and_then(|provenance| provenance.model_version.as_ref())
            .map(ToString::to_string);
        Entity {
            label: e.entity_type.to_string(),
            start: e.start(),
            end: e.end(),
            confidence: e.confidence.value(),
            text: e.text,
            segmented_span: e.discontinuous_span,
            source,
            method,
            model_version,
        }
    }
}

/// A Fastino single-label classification result.
///
/// Results are sorted by descending `probability`. The values are softmax
/// probabilities over exactly the labels supplied to
/// [`FastinoExtractor::classify`].
#[derive(Debug)]
#[pyclass(frozen, module = "anno_py")]
pub struct Classification {
    /// One of the labels provided to `FastinoExtractor.classify`.
    #[pyo3(get)]
    label: String,
    /// Softmax probability for `label` within the supplied label set.
    #[pyo3(get)]
    probability: f32,
}

#[pymethods]
impl Classification {
    fn __repr__(&self) -> String {
        format!(
            "Classification(label={:?}, probability={:.4})",
            self.label, self.probability
        )
    }
}

fn validate_labels(labels: Vec<String>) -> PyResult<Vec<String>> {
    if labels.is_empty() || labels.iter().any(|label| label.trim().is_empty()) {
        return Err(PyValueError::new_err(
            "labels must contain at least one non-empty label",
        ));
    }
    Ok(labels)
}

fn validate_threshold(threshold: f32) -> PyResult<f32> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(PyValueError::new_err(
            "threshold must be a finite number between 0.0 and 1.0",
        ));
    }
    Ok(threshold)
}

fn validate_fastino_labels(labels: Vec<String>) -> PyResult<Vec<String>> {
    let labels = validate_labels(labels)?;
    let unique: BTreeSet<&str> = labels.iter().map(String::as_str).collect();
    if unique.len() != labels.len() {
        return Err(PyValueError::new_err(
            "Fastino labels must not contain duplicates",
        ));
    }
    Ok(labels)
}

/// Convert Fastino's classifier output only after proving it is a usable
/// single-label probability distribution.
///
/// The Rust pipeline intentionally returns all zeroes when its count head
/// predicts zero spans. That is not a classification result and must never be
/// exposed as one to Python callers.
#[cfg(any(feature = "fastino", test))]
fn convert_fastino_classifications(
    requested_labels: &[String],
    results: Vec<(String, f32)>,
) -> Result<Vec<Classification>, String> {
    if results.len() != requested_labels.len() {
        return Err(format!(
            "Fastino classifier returned {} scores for {} requested labels",
            results.len(),
            requested_labels.len()
        ));
    }

    let requested: BTreeSet<&str> = requested_labels.iter().map(String::as_str).collect();
    let returned: BTreeSet<&str> = results.iter().map(|(label, _)| label.as_str()).collect();
    if returned.len() != results.len() || returned != requested {
        return Err(
            "Fastino classifier returned labels that do not match the requested labels".into(),
        );
    }

    let mut total = 0.0_f64;
    for (index, (_, probability)) in results.iter().enumerate() {
        if !probability.is_finite() || *probability < 0.0 {
            return Err(format!(
                "Fastino classifier returned an invalid probability at index {index}",
            ));
        }
        if index > 0 && results[index - 1].1 < *probability {
            return Err(
                "Fastino classifier results are not sorted by descending probability".into(),
            );
        }
        total += f64::from(*probability);
    }

    if total == 0.0 {
        return Err(
            "Fastino classifier produced no classification: its internal count head predicted zero spans"
                .into(),
        );
    }
    if (total - 1.0).abs() > 1e-4 {
        return Err(format!(
            "Fastino classifier returned a non-normalized probability distribution (sum {total})",
        ));
    }

    Ok(results
        .into_iter()
        .map(|(label, probability)| Classification { label, probability })
        .collect())
}

/// Run Model extraction with the GIL released and convert the results.
fn run_model_extract<M: Model + ?Sized>(
    py: Python<'_>,
    model: &M,
    text: &str,
) -> PyResult<Vec<Entity>> {
    let entities = py
        .detach(|| model.extract_entities(text, None))
        .map_err(to_py_err)?;
    Ok(entities.into_iter().map(Entity::from).collect())
}

/// Explicit pattern and heuristic extraction, including in ONNX-enabled wheels.
fn offline_stack() -> StackedNER {
    StackedNER::builder()
        .layer(RegexNER::new())
        .layer(HeuristicNER::new())
        .build()
}

fn auto_model(py: Python<'_>) -> PyResult<Box<dyn Model>> {
    py.detach(anno::auto).map_err(|error| {
        let build_hint = if cfg!(any(feature = "onnx", feature = "candle")) {
            ""
        } else {
            " Build the standard CPU neural extension with maturin develop from crates/anno-py."
        };
        PyRuntimeError::new_err(format!(
            "backend='auto' could not load a learned NER model: {error}.{build_hint} \
             For pattern and heuristic extraction, use Extractor(backend='offline')."
        ))
    })
}

enum ExtractorBackend {
    Fixed(Box<dyn Model>),
    Prompted {
        model: Box<dyn ZeroShotNER>,
        labels: Vec<String>,
        threshold: f32,
    },
}

/// Explicit source-build binding for the experimental fastino GLiNER2 model.
///
/// This is intentionally separate from [`Extractor`]: Fastino has both
/// zero-shot entity extraction and single-label classification, while the
/// other `Extractor` backends do not offer the latter operation. Build with
/// the optional `fastino` Cargo feature. The standard wheel omits Fastino
/// and its weights.
#[pyclass(frozen, module = "anno_py")]
pub struct FastinoExtractor {
    #[cfg(feature = "fastino")]
    model: GLiNER2Fastino,
}

#[pymethods]
impl FastinoExtractor {
    /// Load a Fastino GLiNER2 model.
    ///
    /// Omit `model` to use anno's verified, revision-pinned Fastino export.
    /// Supply a local export directory or a Hugging Face model id. A Hub id
    /// may select a floating revision. Set `ANNO_NO_DOWNLOADS=1` to require a
    /// cached model; cache misses then raise `RuntimeError` without a network
    /// fallback.
    #[new]
    #[pyo3(signature = (model=None))]
    fn new(py: Python<'_>, model: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        #[cfg(feature = "fastino")]
        {
            let supplied = model_argument(model)?;
            let checkpoint = supplied
                .as_deref()
                .unwrap_or(Path::new(SUPPORTED_GLINER2_FASTINO_MODEL));
            let backend = if supplied.is_some() && is_local_checkpoint(checkpoint) {
                py.detach(|| GLiNER2Fastino::from_local(checkpoint))
            } else {
                let id = checkpoint_str(checkpoint)?;
                py.detach(|| GLiNER2Fastino::from_pretrained(id))
            }
            .map_err(to_py_err)?;
            Ok(Self { model: backend })
        }
        #[cfg(not(feature = "fastino"))]
        {
            let _ = (py, model);
            Err(PyRuntimeError::new_err(
                "FastinoExtractor requires a Fastino-enabled source build; rebuild with maturin --features extension-module,fastino",
            ))
        }
    }

    /// Extract typed entity spans from `text`.
    ///
    /// `labels` are Fastino's zero-shot entity labels. `threshold` is an
    /// inclusive, finite probability threshold in `[0.0, 1.0]`. Returned
    /// offsets are Python character offsets (end exclusive).
    #[pyo3(signature = (text, labels, threshold=0.5))]
    fn extract(
        &self,
        py: Python<'_>,
        text: &str,
        labels: Vec<String>,
        threshold: f32,
    ) -> PyResult<Vec<Entity>> {
        let labels = validate_fastino_labels(labels)?;
        let threshold = validate_threshold(threshold)?;

        #[cfg(feature = "fastino")]
        {
            let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
            let entities = py
                .detach(|| self.model.extract_with_types(text, &labels, threshold))
                .map_err(to_py_err)?;
            Ok(entities.into_iter().map(Entity::from).collect())
        }
        #[cfg(not(feature = "fastino"))]
        {
            let _ = (py, text, labels, threshold);
            Err(PyRuntimeError::new_err(
                "FastinoExtractor requires a Fastino-enabled source build; rebuild with maturin --features extension-module,fastino",
            ))
        }
    }

    /// Classify `text` into the supplied labels.
    ///
    /// Fastino's current classifier is single-label. Results include every
    /// requested label, ordered by descending probability. Its Rust API has a
    /// future-facing threshold argument which is currently ignored, so this
    /// binding deliberately does not expose one.
    fn classify(
        &self,
        py: Python<'_>,
        text: &str,
        labels: Vec<String>,
    ) -> PyResult<Vec<Classification>> {
        let labels = validate_fastino_labels(labels)?;

        #[cfg(feature = "fastino")]
        {
            let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            let results = py
                .detach(|| self.model.classify(text, &label_refs, 0.0))
                .map_err(to_py_err)?;
            convert_fastino_classifications(&labels, results).map_err(PyRuntimeError::new_err)
        }
        #[cfg(not(feature = "fastino"))]
        {
            let _ = (py, text, labels);
            Err(PyRuntimeError::new_err(
                "FastinoExtractor requires a Fastino-enabled source build; rebuild with maturin --features extension-module,fastino",
            ))
        }
    }
}

/// Entity extractor with a selected backend. The default loads a learned NER
/// model or raises RuntimeError. Model construction and extraction release the GIL.
#[pyclass(frozen, module = "anno_py")]
pub struct Extractor {
    backend: ExtractorBackend,
}

/// A named Python worker uses the caller's interpreter unless overridden.
fn interpreter(py: Python<'_>, key: &str) -> PyResult<OsString> {
    if let Some(path) = std::env::var_os(key) {
        return Ok(path);
    }
    let path: PathBuf = py.import("sys")?.getattr("executable")?.extract()?;
    Ok(path.into_os_string())
}

/// Path-like arguments explicitly select a filesystem path, even if absent.
fn model_argument(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PathBuf>> {
    value
        .map(|value| {
            let path = value.extract::<PathBuf>()?;
            if path.to_str().is_some_and(|p| p.trim().is_empty()) {
                return Err(PyValueError::new_err("model must not be empty"));
            }
            if value.is_instance_of::<PyString>() {
                Ok(path)
            } else {
                Ok(std::path::absolute(path)?)
            }
        })
        .transpose()
}

#[cfg(any(feature = "onnx", feature = "fastino"))]
fn checkpoint_str(path: &Path) -> PyResult<&str> {
    path.to_str()
        .ok_or_else(|| PyValueError::new_err("checkpoint must be valid UTF-8"))
}

#[cfg(any(feature = "onnx", feature = "fastino"))]
fn is_local_checkpoint(path: &Path) -> bool {
    // Hub IDs are a bare name or owner/name. A local entry wins an ambiguous spelling.
    let Some(name) = path.to_str() else {
        return true;
    };
    let mut parts = name.split('/');
    name.contains(['\\', ':'])
        || parts.clone().count() > 2
        || parts.any(|part| matches!(part, "" | "." | ".."))
        || !matches!(path.symlink_metadata(), Err(error) if matches!(
            error.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        ))
}

fn local_checkpoint(model: Option<&Path>, variable: &str) -> PyResult<PathBuf> {
    model
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os(variable).map(PathBuf::from))
        .ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "supply model or set {variable} to the local checkpoint directory"
            ))
        })
}

#[cfg(not(feature = "onnx"))]
fn onnx_required(backend: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "backend='{backend}' requires an ONNX-enabled wheel; rebuild with maturin --features extension-module,onnx"
    ))
}

#[pymethods]
impl Extractor {
    /// Select auto, offline, crf, bert, gliner, gliner-poly, otter-cross, otter-bi, glinerel-72m,
    /// kniv, adaptner, or gliner2-pii. For the named specialists, model selects
    /// a prepared local directory and overrides the backend's environment setting.
    /// CRF uses the explicit checkpoint file, then ANNO_CRF_MODEL_PATH, then the pinned
    /// English Hub checkpoint. Offline use requires cached weights or a local file.
    /// GLiNER accepts a prepared ONNX directory or a Hub ID. Without model,
    /// GLINER_MODEL_DIR selects a local directory before the default Hub ID.
    /// For gliner-poly, model selects a prepared split or fused ONNX directory.
    /// Without model, GLINER_POLY_MODEL_PATH overrides the installed export.
    /// The exporter defaults to GLiNER Bi Large v2. Reuse the Extractor to keep
    /// the model loaded and reuse the ordered label embeddings on split exports.
    /// Prompted models accept labels and threshold. Fixed-label models keep
    /// their checkpoint schema.
    #[new]
    #[pyo3(signature = (backend="auto", model=None, labels=None, threshold=None))]
    fn new(
        py: Python<'_>,
        backend: &str,
        model: Option<&Bound<'_, PyAny>>,
        labels: Option<Vec<String>>,
        threshold: Option<f32>,
    ) -> PyResult<Self> {
        if matches!(backend, "auto" | "offline") {
            if model.is_some() || labels.is_some() || threshold.is_some() {
                return Err(PyValueError::new_err(format!(
                    "backend='{backend}' does not accept model, labels, or threshold; select a named model backend to supply these"
                )));
            }
            let fixed = if backend == "auto" {
                auto_model(py)?
            } else {
                Box::new(offline_stack())
            };
            return Ok(Self {
                backend: ExtractorBackend::Fixed(fixed),
            });
        }
        let supplied = model_argument(model)?;
        let model = supplied.as_deref();
        if matches!(backend, "crf" | "bert" | "kniv" | "adaptner") {
            if labels.is_some() || threshold.is_some() {
                return Err(PyValueError::new_err(format!(
                    "backend='{backend}' does not support zero-shot labels or threshold"
                )));
            }
            let fixed: Box<dyn Model> = match backend {
                "crf" => {
                    let crf = py.detach(|| match model {
                        Some(path) => anno::CrfNER::from_file(path),
                        None => anno::CrfNER::from_env(),
                    });
                    Box::new(crf.map_err(to_py_err)?)
                }
                "kniv" => {
                    let path = local_checkpoint(model, "KNIV_MODEL_DIR")?;
                    let python = interpreter(py, "KNIV_PYTHON")?;
                    let kniv = py.detach(|| anno::backends::kniv::Kniv::new(python, path));
                    Box::new(kniv.map_err(to_py_err)?)
                }
                #[cfg(feature = "onnx")]
                "bert" => {
                    let configured = model.map(Path::to_path_buf).or_else(|| {
                        std::env::var_os("BERT_ONNX_MODEL_PATH")
                            .filter(|p| !p.is_empty())
                            .map(PathBuf::from)
                    });
                    let checkpoint = checkpoint_str(
                        configured
                            .as_deref()
                            .unwrap_or(Path::new(anno::models::BERT_ONNX)),
                    )?;
                    Box::new(
                        py.detach(|| BertNEROnnx::new(checkpoint))
                            .map_err(to_py_err)?,
                    )
                }
                #[cfg(feature = "onnx")]
                "adaptner" => {
                    let path = local_checkpoint(model, "ADAPTNER_MODEL_DIR")?;
                    let arabic = py.detach(|| anno::backends::adaptner::AdaptNer::from_path(&path));
                    Box::new(arabic.map_err(to_py_err)?)
                }
                #[cfg(not(feature = "onnx"))]
                _ => return Err(onnx_required(backend)),
                #[cfg(feature = "onnx")]
                _ => unreachable!(),
            };
            return Ok(Self {
                backend: ExtractorBackend::Fixed(fixed),
            });
        }

        let threshold = threshold.map(validate_threshold).transpose()?;
        let labels = labels.map(validate_labels).transpose()?;
        let prompted: Box<dyn ZeroShotNER> = match backend {
            "otter-cross" | "otter-bi" => {
                let (variant, variable) = match backend {
                    "otter-cross" => (OtterVariant::Cross, "OTTER_CROSS_MODEL_DIR"),
                    _ => (OtterVariant::Bi, "OTTER_BI_MODEL_DIR"),
                };
                let path = local_checkpoint(model, variable)?;
                let python = interpreter(py, "ANNO_OTTER_PYTHON")?;
                Box::new(py.detach(|| Otter::new(python, path, variant)).map_err(to_py_err)?)
            }
            "glinerel-72m" => {
                let path = model.map(PathBuf::from).or_else(|| {
                    std::env::var_os("ANNO_GLINEREL_MODEL_DIR").map(PathBuf::from)
                });
                let python = interpreter(py, "ANNO_GLINEREL_PYTHON")?;
                let glinerel = py.detach(|| {
                    anno::backends::glinerel::GLiNEREL::new(python, path.as_deref())
                });
                Box::new(glinerel.map_err(to_py_err)?)
            }
            #[cfg(feature = "fastino")]
            "gliner2-pii" => {
                let pii = py.detach(|| match model {
                    Some(dir) => GLiNER2Fastino::from_pii_local(dir),
                    None => GLiNER2Fastino::from_pii(),
                });
                Box::new(pii.map_err(to_py_err)?)
            }
            #[cfg(not(feature = "fastino"))]
            "gliner2-pii" => return Err(PyRuntimeError::new_err(
                "backend='gliner2-pii' requires a Fastino-enabled source build; rebuild with maturin --features extension-module,fastino",
            )),
            #[cfg(feature = "onnx")]
            "gliner" => {
                let configured = std::env::var_os("GLINER_MODEL_DIR").filter(|dir| !dir.is_empty());
                let local = match model {
                    Some(path) => is_local_checkpoint(path).then_some(path),
                    None => configured.as_deref().map(Path::new),
                };
                let gliner = if let Some(dir) = local {
                    py.detach(|| GLiNEROnnx::from_local(dir))
                } else {
                    let id = checkpoint_str(model.unwrap_or(Path::new(anno::models::GLINER)))?;
                    py.detach(|| GLiNEROnnx::new(id))
                };
                Box::new(gliner.map_err(to_py_err)?)
            }
            #[cfg(feature = "onnx")]
            "gliner-poly" => {
                use anno::backends::gliner_poly::GLiNERPoly;
                let gliner = py.detach(|| match model {
                    Some(directory) => GLiNERPoly::from_dir(directory),
                    None => GLiNERPoly::new(anno::DEFAULT_GLINER_POLY_MODEL),
                });
                Box::new(gliner.map_err(to_py_err)?)
            }
            #[cfg(not(feature = "onnx"))]
            "gliner" | "gliner-poly" => return Err(onnx_required(backend)),
            _ => return Err(PyValueError::new_err(
                "backend must be one of: 'auto', 'offline', 'crf', 'bert', 'gliner', 'gliner-poly', 'otter-cross', 'otter-bi', 'glinerel-72m', 'kniv', 'adaptner', 'gliner2-pii'",
            )),
        };
        let threshold = threshold.unwrap_or_else(|| prompted.default_threshold());
        let labels = labels.unwrap_or_else(|| {
            // Preserve the original Python GLiNER default schema.
            let defaults = if backend == "gliner" {
                &["person", "organization", "location"][..]
            } else {
                prompted.default_types()
            };
            defaults.iter().map(|s| (*s).to_owned()).collect()
        });
        Ok(Self {
            backend: ExtractorBackend::Prompted {
                model: prompted,
                labels,
                threshold,
            },
        })
    }

    /// Return entities with end-exclusive character offsets into text.
    fn extract(&self, py: Python<'_>, text: &str) -> PyResult<Vec<Entity>> {
        match &self.backend {
            ExtractorBackend::Fixed(model) => run_model_extract(py, model.as_ref(), text),
            ExtractorBackend::Prompted {
                model,
                labels,
                threshold,
            } => {
                let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
                let entities = py
                    .detach(|| model.extract_with_types(text, &labels, *threshold))
                    .map_err(to_py_err)?;
                Ok(entities.into_iter().map(Entity::from).collect())
            }
        }
    }
}

/// Process-wide default model for the module-level `extract()`.
static DEFAULT_MODEL: PyOnceLock<Box<dyn Model>> = PyOnceLock::new();

/// Extract entities from `text` using a shared default extractor.
///
/// One-liner counterpart to `Extractor().extract(text)`; the underlying
/// model is built on the first nonempty input and reused. Empty text returns
/// an empty list immediately. Offsets are character
/// offsets (end exclusive). Use `entity.segments` to slice the source pieces.
#[pyfunction]
fn extract(py: Python<'_>, text: &str) -> PyResult<Vec<Entity>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let model = DEFAULT_MODEL.get_or_try_init(py, || auto_model(py))?;
    run_model_extract(py, model.as_ref(), text)
}

/// Python module definition.
#[pymodule]
fn anno_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__candle_enabled__", cfg!(feature = "candle"))?;
    m.add("__onnx_enabled__", cfg!(feature = "onnx"))?;
    m.add("__fastino_enabled__", cfg!(feature = "fastino"))?;
    m.add_class::<Entity>()?;
    m.add_class::<Classification>()?;
    m.add_class::<Extractor>()?;
    m.add_class::<FastinoExtractor>()?;
    m.add_function(wrap_pyfunction!(extract, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Embedding links libpython; extension-module builds are loaded by Python instead.
    #[cfg(not(feature = "extension-module"))]
    #[test]
    fn python_slices_each_segment_of_a_rust_entity() -> PyResult<()> {
        let source = "🦊 e\u{301} met Zoë";
        let mut entity =
            anno::Entity::new("🦊 e\u{301} Zoë", anno::EntityType::Person, 0, 12, 0.75);
        entity.set_discontinuous_span(anno::DiscontinuousSpan::new(vec![0..1, 2..4, 9..12]));
        Python::initialize();
        Python::attach(|py| {
            let globals = pyo3::types::PyDict::new(py);
            globals.set_item("entity", Py::new(py, Entity::from(entity))?)?;
            globals.set_item("source", source)?;
            py.run(
                c"assert entity.segments == [(0, 1), (2, 4), (9, 12)]
assert source[entity.start:entity.end] == source
assert ' '.join(source[a:b] for a, b in entity.segments) == entity.text",
                Some(&globals),
                None,
            )
        })
    }

    fn labels() -> Vec<String> {
        vec!["positive".into(), "negative".into(), "neutral".into()]
    }

    #[test]
    fn fastino_classification_conversion_accepts_a_sorted_distribution() {
        let converted = convert_fastino_classifications(
            &labels(),
            vec![
                ("positive".into(), 0.7),
                ("neutral".into(), 0.2),
                ("negative".into(), 0.1),
            ],
        )
        .expect("valid Fastino classifier distribution");

        assert_eq!(converted[0].label, "positive");
        assert!((converted[0].probability - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn fastino_classification_conversion_rejects_zero_count_scores() {
        let error = convert_fastino_classifications(
            &labels(),
            vec![
                ("positive".into(), 0.0),
                ("negative".into(), 0.0),
                ("neutral".into(), 0.0),
            ],
        )
        .expect_err("all-zero scores are Fastino's no-classification sentinel");

        assert!(error.contains("produced no classification"));
    }

    #[test]
    fn fastino_classification_conversion_rejects_invalid_or_unsorted_results() {
        let cases = [
            vec![
                ("positive".into(), f32::NAN),
                ("negative".into(), 0.0),
                ("neutral".into(), 0.0),
            ],
            vec![
                ("positive".into(), 0.1),
                ("negative".into(), 0.8),
                ("neutral".into(), 0.1),
            ],
            vec![
                ("positive".into(), 0.6),
                ("negative".into(), 0.3),
                ("unexpected".into(), 0.1),
            ],
        ];

        for scores in cases {
            assert!(convert_fastino_classifications(&labels(), scores).is_err());
        }
    }
}
