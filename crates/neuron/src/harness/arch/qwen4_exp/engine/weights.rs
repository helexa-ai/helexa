//! GGUF tensors as the native decode engine (#427) holds them.
//!
//! The engine reads the GGUF as it is stored: llama.cpp's layout and
//! head order (the linear-attention value heads tiled by key head), the
//! norm weights already `1 + w`, `ssm_a` already `-exp(A_log)`. That is
//! the form Strata's kernels take. Quantized projections stay quantized;
//! the tensors Strata's pack converts to BF16 (the hyper-connection mixes
//! and injections, the GDN alpha/beta, the routers) are converted the
//! same way here, rounding to nearest even.

/// ggml type ids the engine handles.
pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q6_K: u32 = 14;
pub const GGML_BF16: u32 = 30;

const Q8_0_BLOCK_VALUES: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// IEEE half to single, subnormals included.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign << 31,
        (0, _) => {
            // Subnormal: renormalise.
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3ff;
            (sign << 31) | ((113 - shift) << 23) | (man << 13)
        }
        (0x1f, _) => (sign << 31) | (0xff << 23) | (man << 13),
        _ => (sign << 31) | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Single to BF16 bits, round to nearest even (NaN stays NaN).
/// f32 to IEEE half, rounded to nearest even; out-of-range values
/// saturate to infinity and NaN stays NaN.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero) in half precision.
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = rest > mid || (rest == mid && half & 1 == 1);
        return sign | (half + u32::from(round)) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    let round = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
    // A carry out of the mantissa correctly bumps the exponent.
    sign | (half + u32::from(round)) as u16
}

pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

/// Q8_0 blocks (an f16 scale, then 32 signed bytes) to f32.
pub fn q8_0_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / Q8_0_BLOCK_BYTES * Q8_0_BLOCK_VALUES);
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        out.extend(block[2..].iter().map(|&q| d * f32::from(q as i8)));
    }
    out
}

/// f32 values to Q8_0 blocks, as ggml's `quantize_row_q8_0_ref`: per
/// 32 values an f16 scale `amax / 127` and the values divided by it,
/// rounded half away from zero. `values` is a whole number of blocks.
pub fn f32_to_q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES);
    for block in values.as_chunks::<Q8_0_BLOCK_VALUES>().0 {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend(f32_to_f16(d).to_le_bytes());
        out.extend(block.iter().map(|&v| (v * id).round() as i8 as u8));
    }
    out
}

const Q6_K_BLOCK_VALUES: usize = 256;
const Q6_K_BLOCK_BYTES: usize = 210;

/// Q6_K blocks to f32, as ggml's `dequantize_row_q6_K`: per 256 values,
/// 128 bytes of low nibbles, 64 of high bit pairs, 16 signed scales and
/// an f16 scale.
pub fn q6_k_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / Q6_K_BLOCK_BYTES * Q6_K_BLOCK_VALUES);
    for block in bytes.as_chunks::<Q6_K_BLOCK_BYTES>().0 {
        let (ql, rest) = block.split_at(128);
        let (qh, rest) = rest.split_at(64);
        let (sc, d) = rest.split_at(16);
        let d = f16_to_f32(u16::from_le_bytes([d[0], d[1]]));
        let mut y = [0f32; Q6_K_BLOCK_VALUES];
        for half in 0..2 {
            let (ql, qh, sc) = (&ql[64 * half..], &qh[32 * half..], &sc[8 * half..]);
            let y = &mut y[128 * half..];
            for l in 0..32 {
                let is = l / 16;
                let q = |low: u8, shift: u32| -> f32 {
                    f32::from(((low | (((qh[l] >> shift) & 3) << 4)) as i8) - 32)
                };
                let s = |i: usize| f32::from(sc[i] as i8);
                y[l] = d * s(is) * q(ql[l] & 0xf, 0);
                y[l + 32] = d * s(is + 2) * q(ql[l + 32] & 0xf, 2);
                y[l + 64] = d * s(is + 4) * q(ql[l] >> 4, 4);
                y[l + 96] = d * s(is + 6) * q(ql[l + 32] >> 4, 6);
            }
        }
        out.extend_from_slice(&y);
    }
    out
}

/// A tensor's values as f32, from the GGUF types the engine converts.
pub fn to_f32(bytes: &[u8], ggml_type: u32) -> Option<Vec<f32>> {
    Some(match ggml_type {
        GGML_F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        GGML_F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
            .collect(),
        GGML_BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect(),
        GGML_Q8_0 => q8_0_to_f32(bytes),
        GGML_Q6_K => q6_k_to_f32(bytes),
        _ => return None,
    })
}

/// Bytes a tensor of `ggml_type` with `values` elements occupies, for
/// the types the engine reads whole.
pub fn tensor_bytes(ggml_type: u32, values: usize) -> Option<usize> {
    Some(match ggml_type {
        GGML_F32 => values * 4,
        GGML_F16 | GGML_BF16 => values * 2,
        GGML_Q8_0 if values.is_multiple_of(Q8_0_BLOCK_VALUES) => {
            values / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES
        }
        GGML_Q6_K if values.is_multiple_of(Q6_K_BLOCK_VALUES) => {
            values / Q6_K_BLOCK_VALUES * Q6_K_BLOCK_BYTES
        }
        _ => return None,
    })
}

#[cfg(feature = "strata-kernels")]
pub use device::{DeviceTensor, Gguf};

#[cfg(feature = "strata-kernels")]
mod device {
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    use anyhow::{Context, Result, bail, ensure};
    use candle_core::CudaDevice;
    use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
    use memmap2::Mmap;

    use super::{
        GGML_BF16, GGML_F16, GGML_F32, GGML_Q8_0, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES, f32_to_bf16,
        f32_to_f16, f32_to_q8_0, tensor_bytes, to_f32,
    };
    use crate::cuda::strata as ffi;
    use crate::harness::arch::qwen4_exp::gguf_dense::GgufDenseSource;
    use crate::harness::arch::qwen4_exp::gguf_index::{GgufIndex, GgufTensor};

    /// Where a device tensor's bytes live.
    enum Backing {
        /// Uploaded by the engine.
        Owned(CudaSlice<u8>),
        /// Uploaded by candle's GGUF dense source, in the same layout.
        Shared(Arc<CudaSlice<u8>>),
        /// One of candle's own tensors (the embedding, the LM head).
        Tensor(candle_core::Tensor),
        /// Page-locked host memory the device reads over the bus.
        Mapped(MappedHost),
    }

    /// Mapped host memory: `host` for the CPU, `device` for kernels.
    struct MappedHost {
        host: *mut std::ffi::c_void,
        device: u64,
    }

    // SAFETY: written once while it is made, then only read, by kernels.
    unsafe impl Send for MappedHost {}
    // SAFETY: as above.
    unsafe impl Sync for MappedHost {}

    impl Drop for MappedHost {
        fn drop(&mut self) {
            // SAFETY: from `neuron_strata_host_alloc_mapped`, freed once.
            unsafe { ffi::neuron_strata_pinned_free(self.host) };
        }
    }

    /// A tensor on the device, in whatever form it was uploaded.
    pub struct DeviceTensor {
        buf: Backing,
        pub ggml_type: u32,
        /// ggml order: `dims[0]` is the fastest-varying (the input width
        /// of a projection).
        pub dims: Vec<u64>,
    }

    impl DeviceTensor {
        pub fn address(&self) -> u64 {
            match &self.buf {
                Backing::Owned(s) => s.device_ptr(s.stream()).0,
                Backing::Shared(s) => s.device_ptr(s.stream()).0,
                Backing::Mapped(m) => m.device,
                Backing::Tensor(t) => {
                    let (storage, layout) = t.storage_and_layout();
                    let candle_core::Storage::Cuda(storage) = &*storage else {
                        unreachable!("checked CUDA in from_tensor");
                    };
                    let (base, size) = match t.dtype() {
                        candle_core::DType::BF16 => {
                            let s = storage.as_cuda_slice::<half::bf16>().expect("checked bf16");
                            (s.device_ptr(s.stream()).0, 2)
                        }
                        _ => {
                            let s = storage.as_cuda_slice::<f32>().expect("checked f32");
                            (s.device_ptr(s.stream()).0, 4)
                        }
                    };
                    base + (layout.start_offset() * size) as u64
                }
            }
        }

        /// Wraps a contiguous BF16 or f32 candle tensor on the GPU, which
        /// the engine then reads in place. `dims` in ggml order.
        pub fn from_tensor(t: candle_core::Tensor, dims: Vec<u64>) -> Result<Self> {
            ensure!(t.device().is_cuda(), "a shared tensor must be on the GPU");
            ensure!(t.is_contiguous(), "a shared tensor must be contiguous");
            let ggml_type = match t.dtype() {
                candle_core::DType::BF16 => GGML_BF16,
                candle_core::DType::F32 => GGML_F32,
                other => bail!("cannot share a {other:?} tensor"),
            };
            ensure!(
                t.elem_count() as u64 == dims.iter().product::<u64>(),
                "a {:?} tensor is not {dims:?}",
                t.dims()
            );
            Ok(Self {
                buf: Backing::Tensor(t),
                ggml_type,
                dims,
            })
        }

        pub fn values(&self) -> usize {
            self.dims.iter().product::<u64>() as usize
        }

        /// Bytes the tensor occupies.
        pub fn bytes(&self) -> Result<usize> {
            tensor_bytes(self.ggml_type, self.values())
                .or_else(|| {
                    // The K- and i-quants (Qwen4-35B-A3B's Q5_K embedding):
                    // Strata's row size, which is 0 for a type it lacks.
                    let row = *self.dims.first()?;
                    let rows = self.values() / row as usize;
                    // SAFETY: a pure function of its arguments.
                    let bytes =
                        unsafe { ffi::neuron_strata_row_bytes(self.ggml_type as i32, row as i64) };
                    (bytes > 0).then_some(bytes * rows)
                })
                .with_context(|| format!("no size for ggml type {}", self.ggml_type))
        }

        /// The same tensor in page-locked host memory mapped into the
        /// device's address space, for tables a kernel reads a few rows
        /// of at a time: the card's memory is worth more holding experts.
        pub fn to_mapped_host(&self, device: &CudaDevice) -> Result<Self> {
            let bytes = self.bytes()?;
            // SAFETY: returns null or `bytes` of mapped host memory.
            let host = unsafe { ffi::neuron_strata_host_alloc_mapped(bytes) };
            ensure!(
                !host.is_null(),
                "cannot pin {bytes} bytes of host memory (raise LimitMEMLOCK)"
            );
            // Owned from here, so an error below frees it.
            let mut mapped = MappedHost { host, device: 0 };
            // SAFETY: `host` came from the mapped allocation above.
            mapped.device = unsafe { ffi::neuron_strata_host_device_ptr(host) };
            ensure!(
                mapped.device != 0,
                "the device cannot address mapped host memory"
            );
            let stream = device.cuda_stream();
            // SAFETY: both ranges are `bytes` long; the copy is waited for
            // before `self` can go.
            let status = unsafe {
                ffi::neuron_strata_copy_to_host(
                    host,
                    self.address() as *const std::ffi::c_void,
                    bytes,
                    stream.cu_stream() as *mut std::ffi::c_void,
                )
            };
            ensure!(status == 0, "copy to host failed with CUDA status {status}");
            stream
                .synchronize()
                .map_err(|e| anyhow::anyhow!("synchronize: {e}"))?;
            Ok(Self {
                buf: Backing::Mapped(mapped),
                ggml_type: self.ggml_type,
                dims: self.dims.clone(),
            })
        }
    }

    /// The GGUF's shards, mapped, and the device tensors go to.
    pub struct Gguf {
        pub index: GgufIndex,
        maps: Vec<Mmap>,
        device: CudaDevice,
        /// Candle's dense source, whose uploads in the GGUF's own layout
        /// the engine shares instead of uploading again.
        shared: Option<Arc<GgufDenseSource>>,
        /// Bytes uploaded and shared, by tensor name without its layer
        /// (#433): what the engine adds to the card, for the load log.
        ledger: std::cell::RefCell<std::collections::BTreeMap<String, (u64, u64)>>,
    }

    impl Gguf {
        /// `blk.N.attn_qkv.weight` without its layer: `attn_qkv.weight`.
        fn layerless(name: &str) -> &str {
            match name.strip_prefix("blk.") {
                Some(rest) => rest.split_once('.').map_or(rest, |(_, t)| t),
                None => name,
            }
        }

        fn note(&self, name: &str, bytes: usize, shared: bool) {
            let mut ledger = self.ledger.borrow_mut();
            let e = ledger.entry(Self::layerless(name).to_string()).or_default();
            if shared {
                e.1 += bytes as u64;
            } else {
                e.0 += bytes as u64;
            }
        }

        /// Logs what the uploads so far took, the largest first.
        pub fn log_uploads(&self) {
            let ledger = self.ledger.borrow();
            let mut rows: Vec<_> = ledger.iter().collect();
            rows.sort_by_key(|(_, (fresh, _))| std::cmp::Reverse(*fresh));
            let total: u64 = rows.iter().map(|(_, (f, _))| f).sum();
            let shared: u64 = rows.iter().map(|(_, (_, s))| s).sum();
            tracing::info!(
                uploaded_mb = total >> 20,
                shared_mb = shared >> 20,
                "native engine weights"
            );
            if let Some(source) = &self.shared {
                let mut unasked: std::collections::BTreeMap<String, u64> = Default::default();
                let held = source.held();
                tracing::debug!(
                    entries = held.len(),
                    held_mb = held.iter().map(|(_, b)| *b as u64).sum::<u64>() >> 20,
                    "dense source holds for sharing"
                );
                for (name, bytes) in held {
                    let key = Self::layerless(&name);
                    if ledger.get(key).is_none_or(|(_, sh)| *sh == 0) {
                        *unasked.entry(key.to_string()).or_default() += bytes as u64;
                    }
                }
                for (name, bytes) in unasked {
                    tracing::debug!(
                        tensor = name.as_str(),
                        held_mb = bytes >> 20,
                        "dense source holds what the engine did not share"
                    );
                }
            }
            for (name, (fresh, sh)) in rows.iter().take(16) {
                tracing::debug!(
                    tensor = name.as_str(),
                    uploaded_mb = fresh >> 20,
                    shared_mb = sh >> 20,
                    "native engine weights"
                );
            }
        }

        pub fn open(first: &Path, device: &CudaDevice) -> Result<Self> {
            let index = GgufIndex::open(first)?;
            let mut maps = Vec::with_capacity(index.shards.len());
            for path in &index.shards {
                let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
                // SAFETY: model files are not modified while serving.
                maps.push(
                    unsafe { Mmap::map(&file) }
                        .with_context(|| format!("map {}", path.display()))?,
                );
            }
            Ok(Self {
                index,
                maps,
                device: device.clone(),
                shared: None,
                ledger: Default::default(),
            })
        }

        /// Shares `source`'s uploads wherever it has the same tensor in
        /// the same layout.
        pub fn sharing(mut self, source: Arc<GgufDenseSource>) -> Self {
            self.shared = Some(source);
            self
        }

        fn tensor(&self, name: &str) -> Result<&GgufTensor> {
            self.index
                .tensors
                .get(name)
                .with_context(|| format!("the GGUF has no {name}"))
        }

        /// The ggml type the tensor is stored as.
        pub fn ggml_type(&self, name: &str) -> Result<u32> {
            Ok(self.tensor(name)?.ggml_type)
        }

        /// The tensor's stored bytes. Only for the types whose size the
        /// engine knows; quantized projections use `upload_raw`.
        fn bytes(&self, name: &str, size: usize) -> Result<&[u8]> {
            let t = self.tensor(name)?;
            let map = &self.maps[t.shard];
            let start = t.offset as usize;
            ensure!(start + size <= map.len(), "{name} runs past its shard");
            Ok(&map[start..start + size])
        }

        fn upload(&self, host: &[u8], ggml_type: u32, dims: Vec<u64>) -> Result<DeviceTensor> {
            // SAFETY: written in full by the copy below.
            let mut buf = unsafe { self.device.alloc::<u8>(host.len().max(1)) }?;
            self.device.memcpy_htod(host, &mut buf)?;
            Ok(DeviceTensor {
                buf: Backing::Owned(buf),
                ggml_type,
                dims,
            })
        }

        /// The tensor as stored, for the kernels that read its format.
        /// `row_bytes` gives the size of one `dims[0]`-wide row.
        pub fn upload_raw(
            &self,
            name: &str,
            row_bytes: impl Fn(u32, u64) -> usize,
        ) -> Result<DeviceTensor> {
            let t = self.tensor(name)?;
            let rows: u64 = t.dims.iter().skip(1).product();
            let size = row_bytes(t.ggml_type, t.dims[0]) * rows as usize;
            ensure!(size > 0, "{name}: no row size for type {}", t.ggml_type);
            let host = self.bytes(name, size)?;
            if let Some(buf) = self.shared.as_ref().and_then(|s| s.shared(name)) {
                ensure!(
                    buf.len() == size,
                    "{name}: the shared copy is {} bytes, not {size}",
                    buf.len()
                );
                self.note(name, size, true);
                return Ok(DeviceTensor {
                    buf: Backing::Shared(buf),
                    ggml_type: t.ggml_type,
                    dims: t.dims.clone(),
                });
            }
            self.note(name, size, false);
            self.upload(host, t.ggml_type, t.dims.clone())
        }

        fn values_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<u64>)> {
            let t = self.tensor(name)?;
            let n: u64 = t.dims.iter().product();
            let Some(size) = tensor_bytes(t.ggml_type, n as usize) else {
                bail!("{name}: the engine cannot convert type {}", t.ggml_type);
            };
            let values = to_f32(self.bytes(name, size)?, t.ggml_type)
                .with_context(|| format!("{name}: unconvertible type {}", t.ggml_type))?;
            Ok((values, t.dims.clone()))
        }

        /// The tensor as f32.
        pub fn upload_f32(&self, name: &str) -> Result<DeviceTensor> {
            let (values, dims) = self.values_f32(name)?;
            let host: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.note(name, host.len(), false);
            self.upload(&host, GGML_F32, dims)
        }

        /// The tensor as Q8_0: as stored when it is, else converted from
        /// any type [`to_f32`] reads (rounded, as ggml quantizes).
        pub fn upload_q8_0(&self, name: &str) -> Result<DeviceTensor> {
            let t = self.tensor(name)?;
            if t.ggml_type == GGML_Q8_0 {
                return self.upload_raw(name, |_, n| {
                    n as usize / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES
                });
            }
            let (values, dims) = self.values_f32(name)?;
            ensure!(
                dims.first()
                    .is_some_and(|&n| (n as usize).is_multiple_of(Q8_0_BLOCK_VALUES)),
                "{name}: rows of {dims:?} are not whole Q8_0 blocks"
            );
            let host = f32_to_q8_0(&values);
            self.note(name, host.len(), false);
            self.upload(&host, GGML_Q8_0, dims)
        }

        /// The tensor as IEEE half, rounded to nearest even.
        pub fn upload_f16(&self, name: &str) -> Result<DeviceTensor> {
            let (values, dims) = self.values_f32(name)?;
            let host: Vec<u8> = values
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect();
            self.note(name, host.len(), false);
            self.upload(&host, GGML_F16, dims)
        }

        /// The tensor as BF16, rounded to nearest even.
        pub fn upload_bf16(&self, name: &str) -> Result<DeviceTensor> {
            let (values, dims) = self.values_f32(name)?;
            let host: Vec<u8> = values
                .iter()
                .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
                .collect();
            self.note(name, host.len(), false);
            self.upload(&host, GGML_BF16, dims)
        }

        pub fn device(&self) -> &CudaDevice {
            &self.device
        }
    }
}

#[cfg(test)]
mod tests {

    /// Q8_0 quantization round-trips within half a step of each block's
    /// scale, plus what storing the scale as f16 costs (at most 127
    /// codes' worth of its 2^-11 relative error); a block's largest value
    /// comes back to f16 precision, and a zero block to zeros.
    #[test]
    fn q8_0_quantization_round_trips() {
        let values: Vec<f32> = (0..64)
            .map(|i| ((i * 37 % 64) as f32 - 31.5) * 0.013)
            .collect();
        let back = q8_0_to_f32(&f32_to_q8_0(&values));
        for (b, block) in values.chunks(32).enumerate() {
            let step = block.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            for (i, &v) in block.iter().enumerate() {
                assert!(
                    (back[b * 32 + i] - v).abs() <= step * (0.5 + 127.0 / 2048.0),
                    "{v}"
                );
            }
        }
        let max_at = values
            .iter()
            .take(32)
            .enumerate()
            .fold(
                (0, 0f32),
                |m, (i, v)| if v.abs() > m.1 { (i, v.abs()) } else { m },
            )
            .0;
        assert!((back[max_at] - values[max_at]).abs() < 1e-3 * values[max_at].abs());
        assert!(
            q8_0_to_f32(&f32_to_q8_0(&[0.0; 32]))
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    use super::*;

    /// Every finite half survives the trip through f32 and back, and
    /// values between two halves round to the nearer (the even one on a
    /// tie).
    #[test]
    fn f32_to_half_round_trips_and_rounds_to_nearest_even() {
        for h in 0..=u16::MAX {
            if h & 0x7c00 == 0x7c00 {
                continue;
            }
            assert_eq!(f32_to_f16(f16_to_f32(h)), h, "{h:#06x}");
        }
        // 1 + 2^-11 is halfway between 1 and the next half: ties to even (1).
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        // Just above halfway rounds up.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11) + 2f32.powi(-20)), 0x3c01);
        // 1 + 3 * 2^-11 is halfway between 0x3c01 and 0x3c02: even is 0x3c02.
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_f16(1e6), 0x7c00);
        assert_eq!(f32_to_f16(-1e-10), 0x8000);
        // The largest value below 2^-24's half rounds to zero, above to it.
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2f32.powi(-25) * 1.5), 0x0001);
    }

    #[test]
    fn half_precision_converts_exactly() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        // Smallest subnormal, 2^-24, and a larger one, 2^-15.
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0200), 2f32.powi(-15));
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    /// Ties go to the even mantissa, and anything past half rounds up.
    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        // 1 + 2^-8 is exactly halfway between 1 and 1 + 2^-7: to even.
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
        // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 (odd) and 1 + 2^-6.
        assert_eq!(f32_to_bf16(1.0 + 3.0 * 2f32.powi(-8)), 0x3f82);
        // Just past halfway rounds up.
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8) + 2f32.powi(-20)), 0x3f81);
        assert_eq!(f32_to_bf16(-2.5), 0xc020);
    }

    /// One Q6_K block built by hand: every 6-bit value is assembled from
    /// its low nibble and high bit pair, offset by 32, and scaled by its
    /// group's scale and the block scale.
    #[test]
    fn q6_k_assembles_six_bit_values() {
        let mut block = vec![0u8; 210];
        // Value 0: low nibble 5, high bits 0b10 -> 0b10_0101 = 37, -32 = 5.
        block[0] = 0x05;
        block[128] = 0b10;
        // Value 96 (fourth quarter: ql[32]'s high nibble, qh[0] bits 6-7):
        // nibble 0xf, high bits 0b01 -> 0b01_1111 = 31, -32 = -1.
        block[32] = 0xf0;
        block[128] |= 0b01 << 6;
        // Scales: group 0 = 3, group 6 (value 96's) = -2.
        block[192] = 3;
        block[198] = (-2i8) as u8;
        block[208..210].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        let y = q6_k_to_f32(&block);
        assert_eq!(y.len(), 256);
        assert_eq!(y[0], 0.5 * 3.0 * 5.0);
        // scale 0.5, group scale -2, value -1.
        assert_eq!(y[96], 1.0);
        // An all-zero position reads 0 - 32 = -32 times its scale.
        assert_eq!(y[1], 0.5 * 3.0 * -32.0);
        assert_eq!(tensor_bytes(GGML_Q6_K, 512), Some(420));
    }

    #[test]
    fn q8_0_blocks_scale_their_bytes() {
        let mut block = vec![0u8; 34];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        for (i, b) in block[2..].iter_mut().enumerate() {
            *b = (i as i8 - 16) as u8;
        }
        let values = q8_0_to_f32(&block);
        assert_eq!(values.len(), 32);
        assert_eq!(values[0], -8.0);
        assert_eq!(values[16], 0.0);
        assert_eq!(values[31], 7.5);
        assert_eq!(tensor_bytes(GGML_Q8_0, 64), Some(68));
        assert_eq!(tensor_bytes(GGML_Q8_0, 33), None);
    }
}
