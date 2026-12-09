//! A layer half's hyper-connection read and write over a prompt chunk,
//! native (#428): Strata's batched `gr_*` kernels around BF16 GEMMs.
//!
//! The read turns `T` rows of the residual (`hc * n_embd` f32 each) into
//! the half's mixed input, in f32, BF16 and FP16 (each projection reads
//! the image its kernel wants), and the inject logits the write scales by.
//! The write adds the half's output `bo` back into the residual, in place.
//!
//! As in Strata's prompt path, a write that knows the next half's norm
//! normalizes the rows it has just written (`gr_write_norm_rs`), so that
//! half's read does not read the residual back for it, and the read's up
//! projection carries the mix as its epilogue (`gr_upmix`), so the
//! `T x hc x n_embd` gated product is never written. Both are the same
//! sums as the kernels they replace; `NEURON_HC_FUSED=0` keeps those for
//! an A/B.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};

use super::gdn::GdnShapes;
use super::prefill_moe::{Elem, check, gemm};
use super::weights::{DeviceTensor, GGML_Q8_0};
use crate::cuda::strata as ffi;

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// Below this many tokens the read keeps the up GEMM and the separate
/// mix: Strata's threshold, where cuBLAS changes kernels.
const UPMIX_MIN_T: usize = 33;

/// The address of `w` in BF16: `w` itself, or for a Q8_0 `w` the BF16
/// values in `scratch` (`w`'s size), dequantized on `stream` first.
fn bf16_view(w: &DeviceTensor, scratch: &CudaSlice<u16>, stream: *mut c_void) -> Result<u64> {
    if w.ggml_type != GGML_Q8_0 {
        return Ok(w.address());
    }
    let n = w.values();
    ensure!(
        n.is_multiple_of(32) && n <= scratch.len(),
        "a Q8_0 projection of {n} values for a {}-value scratch",
        scratch.len()
    );
    // SAFETY: `w` holds `n / 32` Q8_0 blocks and `scratch` room for `n`
    // BF16 values, both on the device `stream` belongs to.
    unsafe {
        check(
            ffi::neuron_hc_dequant_q8_0(
                w.address() as *const c_void,
                address(scratch) as *mut u16,
                (n / 32) as i64,
                stream,
            ),
            "hc dequant",
        )?;
    }
    Ok(address(scratch))
}

/// One half's hyper-connection weights, as the decode engine holds them.
#[derive(Clone, Copy)]
pub struct HcWeights<'a> {
    pub norm: &'a DeviceTensor,
    pub down: &'a DeviceTensor,
    pub up: &'a DeviceTensor,
    pub inject: &'a DeviceTensor,
}

/// Chunk-sized buffers, shared by every half of every layer.
pub struct ChunkHc {
    cap: usize,
    rs: CudaSlice<f32>,
    xn16: CudaSlice<u16>,
    lo: CudaSlice<f32>,
    lo16: CudaSlice<u16>,
    gated: CudaSlice<f32>,
    /// Rows `gated` holds: the chunk's, or with the fused read only
    /// those of a chunk too short for it.
    gated_rows: usize,
    inj: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    mixed16: CudaSlice<u16>,
    mixed_h: CudaSlice<u16>,
    bo: CudaSlice<f32>,
    /// A half's down and up projections in BF16, when the engine holds
    /// them as Q8_0: dequantized for each read, as Strata's prompt path
    /// does, since the GEMMs take BF16.
    down16: CudaSlice<u16>,
    up16: CudaSlice<u16>,
    /// The norm weights the last write normalized its rows with, when it
    /// did: `rs` and `xn16` then hold the next read's normalization.
    normed: Option<u64>,
    /// The fused write and read (`NEURON_HC_FUSED=0` turns them off).
    fused: bool,
}

impl ChunkHc {
    pub fn new(device: &CudaDevice, s: &GdnShapes, cap: usize) -> Result<Self> {
        let built = ffi::current_geometry().dims();
        ensure!(
            (s.n_embd, s.hc, s.hc_lr) == (built.hidden, built.hc, built.hc_lr),
            "the prompt kernels in use are built for n_embd {}, hc {}/{}; this model has {s:?}",
            built.hidden,
            built.hc,
            built.hc_lr
        );
        let wide = s.hc * s.n_embd;
        let n = s.n_embd;
        let fused = std::env::var("NEURON_HC_FUSED").as_deref() != Ok("0");
        // SAFETY: a query of the current device.
        let upmix = fused && unsafe { ffi::neuron_prefill_gr_upmix_supported() } == 1;
        // The up projection's product, which the fused read never writes:
        // only chunks below its threshold need it.
        let gated_rows = if upmix { cap.min(UPMIX_MIN_T - 1) } else { cap };
        Ok(Self {
            cap,
            rs: device.alloc_zeros(cap * s.hc)?,
            xn16: device.alloc_zeros(cap * wide)?,
            lo: device.alloc_zeros(cap * s.hc_lr)?,
            lo16: device.alloc_zeros(cap * s.hc_lr)?,
            gated: device.alloc_zeros(gated_rows * wide)?,
            gated_rows,
            inj: device.alloc_zeros(cap * s.hc)?,
            mixed: device.alloc_zeros(cap * n)?,
            mixed16: device.alloc_zeros(cap * n)?,
            mixed_h: device.alloc_zeros(cap * n)?,
            bo: device.alloc_zeros(cap * n)?,
            down16: device.alloc_zeros(s.hc_lr * wide)?,
            up16: device.alloc_zeros(wide * s.hc_lr)?,
            normed: None,
            fused,
        })
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The mixed input, f32 `[t][n_embd]`.
    pub fn mixed(&self) -> u64 {
        address(&self.mixed)
    }
    /// Its BF16 image.
    pub fn mixed16(&self) -> u64 {
        address(&self.mixed16)
    }
    /// Its FP16 image.
    pub fn mixed_h(&self) -> u64 {
        address(&self.mixed_h)
    }
    /// Where the half writes its output, f32 `[t][n_embd]`.
    pub fn bo(&self) -> u64 {
        address(&self.bo)
    }

    /// Reads `t` rows of the residual `r` through `w`.
    pub fn read(
        &mut self,
        device: &CudaDevice,
        w: HcWeights<'_>,
        s: &GdnShapes,
        r: u64,
        t: usize,
    ) -> Result<()> {
        ensure!(
            t > 0 && t <= self.cap,
            "a chunk of {t} tokens (capacity {})",
            self.cap
        );
        let stream = device.cuda_stream().cu_stream() as *mut c_void;
        let wide = s.hc * s.n_embd;
        let ti = t as i64;
        let down = bf16_view(w.down, &self.down16, stream)?;
        let up = bf16_view(w.up, &self.up16, stream)?;
        // SAFETY (every launch below): each pointer is a live device
        // buffer of at least the size its kernel reads or writes for `t`
        // rows (allocated for `cap >= t` in `new`, or a decode-engine
        // weight of the checked shape), on `stream`.
        unsafe {
            // The rows were normalized by the write before, with this
            // half's weights, unless something wrote them since.
            if self.normed.take() != Some(w.norm.address()) {
                check(
                    ffi::neuron_prefill_gr_norm_rs(
                        r as *const f32,
                        w.norm.address() as *const f32,
                        s.eps,
                        address(&self.rs) as *mut f32,
                        address(&self.xn16) as *mut u16,
                        ti,
                        stream,
                    ),
                    "hc norm",
                )?;
            }
            gemm(
                device,
                Elem::Bf16,
                address(&self.xn16),
                down,
                address(&self.lo),
                t,
                s.hc_lr,
                wide,
            )?;
            check(
                ffi::neuron_prefill_gr_silu(
                    address(&self.lo) as *const f32,
                    address(&self.lo16) as *mut u16,
                    ti,
                    stream,
                ),
                "hc silu",
            )?;
            gemm(
                device,
                Elem::Bf16,
                address(&self.xn16),
                w.inject.address(),
                address(&self.inj),
                t,
                s.hc,
                wide,
            )?;
            if self.fused && t >= UPMIX_MIN_T {
                let mut launched = 0i32;
                check(
                    ffi::neuron_prefill_gr_upmix(
                        address(&self.lo16) as *const u16,
                        up as *const u16,
                        r as *const f32,
                        address(&self.rs) as *const f32,
                        w.norm.address() as *const f32,
                        address(&self.mixed) as *mut f32,
                        address(&self.mixed16) as *mut u16,
                        address(&self.mixed_h) as *mut u16,
                        ti,
                        stream,
                        &mut launched,
                    ),
                    "hc up + mix",
                )?;
                if launched == 1 {
                    return Ok(());
                }
            }
            ensure!(
                t <= self.gated_rows,
                "the fused hyper-connection read did not launch for {t} rows"
            );
            gemm(
                device,
                Elem::Bf16,
                address(&self.lo16),
                up,
                address(&self.gated),
                t,
                wide,
                s.hc_lr,
            )?;
            check(
                ffi::neuron_prefill_gr_mix_r(
                    r as *const f32,
                    address(&self.rs) as *const f32,
                    w.norm.address() as *const f32,
                    address(&self.gated) as *const f32,
                    address(&self.mixed) as *mut f32,
                    address(&self.mixed16) as *mut u16,
                    address(&self.mixed_h) as *mut u16,
                    ti,
                    stream,
                ),
                "hc mix",
            )
        }
    }

    /// `r += bo * 2 sigmoid(inj / hc)` per stream, over `t` rows. With
    /// `next_norm`, the norm weights of the half that reads the rows next
    /// with nothing writing them between, the rows are normalized for
    /// that read on the way.
    pub fn write(
        &mut self,
        device: &CudaDevice,
        s: &GdnShapes,
        r: u64,
        t: usize,
        next_norm: Option<u64>,
    ) -> Result<()> {
        ensure!(
            t > 0 && t <= self.cap,
            "a chunk of {t} tokens (capacity {})",
            self.cap
        );
        let stream = device.cuda_stream().cu_stream() as *mut c_void;
        self.normed = None;
        // SAFETY: `r` holds `t` residual rows, `bo` and `inj` `t` rows
        // written by this chunk's read and mixer; `rs` and `xn16` room
        // for `t` rows, and `next_norm` the `hc * n_embd` f32 weights of
        // a half of this model.
        match next_norm.filter(|_| self.fused) {
            Some(norm) => {
                check(
                    unsafe {
                        ffi::neuron_prefill_gr_write_norm_rs(
                            r as *mut f32,
                            address(&self.bo) as *const f32,
                            address(&self.inj) as *const f32,
                            s.hc as i64,
                            norm as *const f32,
                            s.eps,
                            address(&self.rs) as *mut f32,
                            address(&self.xn16) as *mut u16,
                            t as i64,
                            stream,
                        )
                    },
                    "hc write + norm",
                )?;
                self.normed = Some(norm);
                Ok(())
            }
            None => check(
                unsafe {
                    ffi::neuron_prefill_gr_write(
                        r as *mut f32,
                        address(&self.bo) as *const f32,
                        address(&self.inj) as *const f32,
                        s.hc as i64,
                        t as i64,
                        stream,
                    )
                },
                "hc write",
            ),
        }
    }

    /// Forgets a normalization a write left, for a caller that writes the
    /// residual between halves.
    pub fn invalidate(&mut self) {
        self.normed = None;
    }
}

/// FP16 copy of a projection, for one GEMM at a time: Q8_0 (Flash-Next)
/// or any type Strata's i-quant kernels read (Qwen4-35B-A3B's Q5_K).
pub(super) fn dequant_f16(
    w: &DeviceTensor,
    values: usize,
    dst: u64,
    stream: *mut c_void,
) -> Result<()> {
    // SAFETY: `w` holds `values` values of its type and `dst` room for as
    // many halves; queued on `stream` after whatever read `dst` last.
    let status = unsafe {
        ffi::neuron_prefill_dequant_f16(
            w.ggml_type as i32,
            w.address() as *const c_void,
            values as i64,
            dst as *mut u16,
            stream,
        )
    };
    ensure!(
        status != 2,
        "no FP16 dequant for a projection of type {} ({values} values)",
        w.ggml_type
    );
    check(status, "projection dequant")
}
