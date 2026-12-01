//! Weight access and the small GLiNER layers around the encoder.
//!
//! Weights keep the floating-point type they were stored with (F32, F16 or BF16).
//! Activations are always F32: a reduced-precision weight is cast to F32 when its
//! layer runs, so an F16 checkpoint needs half the resident memory of an F32 one
//! and produces F32 results.

use super::*;
use candle_core::Module;
use std::collections::HashMap;

/// Named tensors from one safetensors checkpoint, held in their stored dtype.
pub(crate) struct Weights {
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub(crate) fn new(tensors: HashMap<String, Tensor>) -> Self {
        Self { tensors }
    }

    /// Parse a safetensors buffer. Each tensor is copied once into device memory;
    /// the caller can drop `bytes` as soon as this returns.
    pub(crate) fn from_safetensors_bytes(bytes: &[u8], device: &Device) -> Result<Self> {
        let st = safetensors::SafeTensors::deserialize(bytes)
            .map_err(|e| Error::Retrieval(format!("safetensors: {e}")))?;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.tensors() {
            let t = candle_core::safetensors::Load::load(&view, device)
                .map_err(|e| Error::Retrieval(format!("safetensors: {name}: {e}")))?;
            tensors.insert(name, t);
        }
        Ok(Self::new(tensors))
    }

    /// Load a safetensors file through a read-only memory map.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_safetensors_file(path: &Path, device: &Device) -> Result<Self> {
        // SAFETY: the file is mapped read-only and every tensor is copied out of the map
        // before it is dropped at the end of this function. Concurrent truncation of the
        // file by another process is outside what this loader can defend against, which
        // is the same contract as `VarBuilder::from_mmaped_safetensors`.
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(path) }
            .map_err(|e| Error::Retrieval(format!("safetensors: {e}")))?;
        let mut tensors = HashMap::new();
        for (name, view) in st.tensors() {
            let t = candle_core::safetensors::Load::load(&view, device)
                .map_err(|e| Error::Retrieval(format!("safetensors: {name}: {e}")))?;
            tensors.insert(name, t);
        }
        Ok(Self::new(tensors))
    }

    /// Load a PyTorch `pytorch_model.bin` (zip/pickle) with Candle's restricted reader,
    /// which interprets only the tensor-rebuild subset of pickle and runs no Python code.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_pytorch_file(path: &Path, device: &Device) -> Result<Self> {
        let tensors = candle_core::pickle::read_all(path)
            .map_err(|e| Error::Retrieval(format!("pytorch_model.bin: {e}")))?;
        let mut map = HashMap::with_capacity(tensors.len());
        for (name, t) in tensors {
            map.insert(name, t.to_device(device)?);
        }
        Ok(Self::new(map))
    }

    pub(crate) fn root(&self) -> WeightsView<'_> {
        WeightsView {
            weights: self,
            prefix: String::new(),
        }
    }

    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
}

fn join(a: &str, b: &str) -> String {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b.to_string(),
        (_, true) => a.to_string(),
        _ => format!("{a}.{b}"),
    }
}

/// A prefixed borrow of [`Weights`].
#[derive(Clone)]
pub(crate) struct WeightsView<'a> {
    weights: &'a Weights,
    prefix: String,
}

impl<'a> WeightsView<'a> {
    pub(crate) fn pp(&self, name: impl AsRef<str>) -> WeightsView<'a> {
        WeightsView {
            weights: self.weights,
            prefix: join(&self.prefix, name.as_ref()),
        }
    }

    fn full(&self, name: &str) -> String {
        join(&self.prefix, name)
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.weights.tensors.contains_key(&self.full(name))
    }

    /// The tensor named `name`, in its stored dtype, checked against `shape`.
    pub(crate) fn get(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let full = self.full(name);
        let t = self
            .weights
            .tensors
            .get(&full)
            .ok_or_else(|| Error::Retrieval(format!("missing tensor {full}")))?;
        if t.dims() != shape {
            return Err(Error::Retrieval(format!(
                "tensor {full} has shape {:?}, expected {shape:?}",
                t.dims()
            )));
        }
        if !t.dtype().is_float() {
            return Err(Error::Retrieval(format!(
                "tensor {full} has dtype {:?}, expected a float type",
                t.dtype()
            )));
        }
        Ok(t.clone())
    }

    /// The tensor named `name` converted to F32.
    pub(crate) fn get_f32(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        Ok(self.get(name, shape)?.to_dtype(DType::F32)?)
    }

    /// Shape of a tensor, if present.
    pub(crate) fn shape_of(&self, name: &str) -> Option<Vec<usize>> {
        self.weights
            .tensors
            .get(&self.full(name))
            .map(|t| t.dims().to_vec())
    }
}

/// Cast `w` to F32 unless it already is.
fn as_f32(w: &Tensor) -> Result<Tensor> {
    if w.dtype() == DType::F32 {
        Ok(w.clone())
    } else {
        Ok(w.to_dtype(DType::F32)?)
    }
}

/// Linear layer whose weight stays in its stored dtype; inputs and outputs are F32.
pub(crate) struct Lin {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Lin {
    pub(crate) fn load(vb: &WeightsView<'_>, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            weight: vb.get("weight", &[output, input])?,
            bias: Some(vb.get_f32("bias", &[output])?),
        })
    }

    /// A linear layer whose bias is loaded when the checkpoint has one.
    pub(crate) fn load_opt_bias(vb: &WeightsView<'_>, input: usize, output: usize) -> Result<Self> {
        if vb.contains("bias") {
            Self::load(vb, input, output)
        } else {
            Self::load_no_bias(vb, input, output)
        }
    }

    pub(crate) fn load_no_bias(vb: &WeightsView<'_>, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            weight: vb.get("weight", &[output, input])?,
            bias: None,
        })
    }

    /// `x`: `[n, input]` F32 to `[n, output]` F32.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let w = as_f32(&self.weight)?;
        let y = x.matmul(&w.t()?)?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

/// Embedding table in its stored dtype; looked-up rows are returned as F32.
pub(crate) struct Emb {
    table: Tensor,
}

impl Emb {
    pub(crate) fn load(vb: &WeightsView<'_>, rows: usize, dim: usize) -> Result<Self> {
        Ok(Self {
            table: vb.get("weight", &[rows, dim])?,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.table.dim(0).unwrap_or(0)
    }

    /// `ids`: `[n]` u32 to `[n, dim]` F32.
    pub(crate) fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        as_f32(&self.table.index_select(ids, 0)?)
    }

    /// The first `n` rows as F32.
    pub(crate) fn head(&self, n: usize) -> Result<Tensor> {
        as_f32(&self.table.narrow(0, 0, n)?)
    }
}

/// Layer normalisation with F32 parameters.
pub(crate) struct Norm(candle_nn::LayerNorm);

impl Norm {
    pub(crate) fn load(vb: &WeightsView<'_>, dim: usize, eps: f64) -> Result<Self> {
        Ok(Self(candle_nn::LayerNorm::new(
            vb.get_f32("weight", &[dim])?,
            vb.get_f32("bias", &[dim])?,
            eps,
        )))
    }

    /// Layer normalisation with a scale and no bias, loaded with a bias when present.
    pub(crate) fn load_opt_bias(vb: &WeightsView<'_>, dim: usize, eps: f64) -> Result<Self> {
        if vb.contains("bias") {
            return Self::load(vb, dim, eps);
        }
        Ok(Self(candle_nn::LayerNorm::new_no_bias(
            vb.get_f32("weight", &[dim])?,
            eps,
        )))
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.0.forward(x)?)
    }
}

/// GLiNER's `create_projection_layer`: Linear(in, 4·out) → ReLU → Dropout → Linear(4·out, out).
///
/// PyTorch stores the two linears at `Sequential` indices 0 and 3.
pub(crate) struct Mlp {
    l0: Lin,
    l3: Lin,
}

impl Mlp {
    pub(crate) fn load(vb: &WeightsView<'_>, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            l0: Lin::load(&vb.pp("0"), input, output * 4)?,
            l3: Lin::load(&vb.pp("3"), output * 4, output)?,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.l3.forward(&self.l0.forward(x)?.relu()?)
    }
}

/// One-layer bidirectional LSTM over a single unpadded sequence.
///
/// Matches `torch.nn.LSTM(input, hidden, batch_first=True, bidirectional=True)` with PyTorch's
/// gate order (input, forget, cell, output). The input projection runs as one matrix product;
/// the recurrence runs in plain Rust because it is sequential and small.
pub(crate) struct BiLstm {
    /// Per direction: input weights `[4h, input]` in stored dtype.
    w_ih: [Lin; 2],
    /// Per direction: recurrent weights, row-major `[h][4h]` (transposed from PyTorch).
    w_hh: [Vec<f32>; 2],
    hidden: usize,
}

impl BiLstm {
    pub(crate) fn load(vb: &WeightsView<'_>, input: usize, hidden: usize) -> Result<Self> {
        let direction = |suffix: &str| -> Result<(Lin, Vec<f32>)> {
            let w_ih = vb.get(&format!("weight_ih_l0{suffix}"), &[4 * hidden, input])?;
            let b_ih = vb.get_f32(&format!("bias_ih_l0{suffix}"), &[4 * hidden])?;
            let b_hh = vb.get_f32(&format!("bias_hh_l0{suffix}"), &[4 * hidden])?;
            let w_hh = vb
                .get_f32(&format!("weight_hh_l0{suffix}"), &[4 * hidden, hidden])?
                .t()?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let lin = Lin {
                weight: w_ih,
                bias: Some((b_ih + b_hh)?),
            };
            Ok((lin, w_hh))
        };
        let (fw_ih, fw_hh) = direction("")?;
        let (bw_ih, bw_hh) = direction("_reverse")?;
        Ok(Self {
            w_ih: [fw_ih, bw_ih],
            w_hh: [fw_hh, bw_hh],
            hidden,
        })
    }

    /// `x`: `[L, input]` to `[L, 2h]` (forward states, then backward states).
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let len = x.dim(0)?;
        let h = self.hidden;
        let mut out = vec![0f32; len * 2 * h];
        for dir in 0..2 {
            let gates_in = self.w_ih[dir].forward(x)?.flatten_all()?.to_vec1::<f32>()?;
            let w_hh = &self.w_hh[dir];
            let mut hs = vec![0f32; h];
            let mut cs = vec![0f32; h];
            let mut g = vec![0f32; 4 * h];
            for step in 0..len {
                let t = if dir == 0 { step } else { len - 1 - step };
                g.copy_from_slice(&gates_in[t * 4 * h..(t + 1) * 4 * h]);
                for (k, &hk) in hs.iter().enumerate() {
                    if hk != 0.0 {
                        let row = &w_hh[k * 4 * h..(k + 1) * 4 * h];
                        for (gj, wj) in g.iter_mut().zip(row) {
                            *gj += hk * wj;
                        }
                    }
                }
                for j in 0..h {
                    let i = sigmoid(g[j]);
                    let f = sigmoid(g[h + j]);
                    let c = g[2 * h + j].tanh();
                    let o = sigmoid(g[3 * h + j]);
                    cs[j] = f * cs[j] + i * c;
                    hs[j] = o * cs[j].tanh();
                }
                let base = t * 2 * h + dir * h;
                out[base..base + h].copy_from_slice(&hs);
            }
        }
        Ok(Tensor::from_vec(out, (len, 2 * h), x.device())?)
    }
}

pub(crate) fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
