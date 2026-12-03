//! The mixer half of a linear-attention layer over a prompt chunk,
//! native (#428).
//!
//! `T` rows of the residual (`hc * n_embd` f32 each) are read through the
//! layer's hyper-connection, mixed by the gated delta-net, and written
//! back in place, as Strata's prompt path does it:
//!
//! - The hyper-connection's projections are BF16 GEMMs over the chunk.
//! - The q/k/v, gate and output projections are Q8_0, dequantized to
//!   FP16 once per chunk and multiplied on the FP16 tensor cores.
//! - The conv and the recurrence walk the chunk's tokens in order inside
//!   one launch each, reading and leaving the sequence's [`GdnState`], so
//!   the decode engine carries on from where the chunk stopped.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};

use super::gdn::{GdnShapes, GdnState, GdnWeights};
use super::prefill_moe::{Elem, check, gemm, gemm_ld};
use crate::cuda::strata as ffi;

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// The widths Strata's prompt kernels are built for.
const N_EMBD: usize = 2560;
const HC: usize = 4;
const HC_LR: usize = 320;
const K_HEADS: usize = 16;
const V_HEADS: usize = 48;

/// Chunk-sized buffers, reused by every linear-attention layer.
pub struct PrefillGdn {
    cap: usize,
    rs: CudaSlice<f32>,
    xn16: CudaSlice<u16>,
    lo: CudaSlice<f32>,
    lo16: CudaSlice<u16>,
    gated: CudaSlice<f32>,
    inj: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    mixed16: CudaSlice<u16>,
    mixed_h: CudaSlice<u16>,
    qkv: CudaSlice<f32>,
    z: CudaSlice<f32>,
    ab: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    h: CudaSlice<f32>,
    y: CudaSlice<f32>,
    y16: CudaSlice<u16>,
    bo: CudaSlice<f32>,
    /// One dequantized FP16 projection at a time.
    wq: CudaSlice<u16>,
}

impl PrefillGdn {
    /// Buffers for chunks of up to `cap` tokens.
    pub fn new(device: &CudaDevice, s: &GdnShapes, cap: usize) -> Result<Self> {
        ensure!(
            (s.n_embd, s.hc, s.hc_lr, s.k_heads, s.v_heads)
                == (N_EMBD, HC, HC_LR, K_HEADS, V_HEADS),
            "the prompt kernels are built for n_embd {N_EMBD}, hc {HC}/{HC_LR}, \
             {K_HEADS}/{V_HEADS} heads; this model has {s:?}"
        );
        let wide = s.hc * s.n_embd;
        let (c, v, n) = (s.channels(), s.value(), s.n_embd);
        Ok(Self {
            cap,
            rs: device.alloc_zeros(cap * s.hc)?,
            xn16: device.alloc_zeros(cap * wide)?,
            lo: device.alloc_zeros(cap * s.hc_lr)?,
            lo16: device.alloc_zeros(cap * s.hc_lr)?,
            gated: device.alloc_zeros(cap * wide)?,
            inj: device.alloc_zeros(cap * s.hc)?,
            mixed: device.alloc_zeros(cap * n)?,
            mixed16: device.alloc_zeros(cap * n)?,
            mixed_h: device.alloc_zeros(cap * n)?,
            qkv: device.alloc_zeros(cap * c)?,
            z: device.alloc_zeros(cap * v)?,
            ab: device.alloc_zeros(cap * 2 * s.v_heads)?,
            gate: device.alloc_zeros(cap * s.v_heads)?,
            beta: device.alloc_zeros(cap * s.v_heads)?,
            h: device.alloc_zeros(cap * c)?,
            y: device.alloc_zeros(cap * v)?,
            y16: device.alloc_zeros(cap * v)?,
            bo: device.alloc_zeros(cap * n)?,
            wq: device.alloc_zeros(n * c.max(v))?,
        })
    }

    /// `r` (`t` rows of `hc * n_embd` f32) gains the layer's mixer
    /// contribution, in place; `state` advances over the `t` tokens.
    pub fn forward(
        &mut self,
        device: &CudaDevice,
        w: &GdnWeights,
        state: &mut GdnState,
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
        let (c, v, n, hv) = (s.channels(), s.value(), s.n_embd, s.v_heads);
        let ti = t as i64;
        let q8 = |src: u64, values: usize| -> Result<u64> {
            let dst = address(&self.wq);
            // SAFETY: `src` holds `values` Q8_0 values and `wq` room for
            // the largest projection; the dequant is queued after the
            // GEMM that read the previous one.
            check(
                unsafe {
                    ffi::neuron_prefill_dequant_q8_0_f16(
                        src as *const c_void,
                        values as i64,
                        dst as *mut u16,
                        stream,
                    )
                },
                "gdn projection dequant",
            )?;
            Ok(dst)
        };

        // SAFETY (every launch below): each pointer is a live device
        // buffer of at least the size its kernel reads or writes for `t`
        // tokens (allocated for `cap >= t` in `new`, or a weight checked
        // in `GdnWeights::load`), and every launch is on `stream`.
        unsafe {
            // ---- the hyper-connection read
            check(
                ffi::neuron_prefill_gr_norm_rs(
                    r as *const f32,
                    w.hc_norm.address() as *const f32,
                    s.eps,
                    address(&self.rs) as *mut f32,
                    address(&self.xn16) as *mut u16,
                    ti,
                    stream,
                ),
                "hc norm",
            )?;
            gemm(
                device,
                Elem::Bf16,
                address(&self.xn16),
                w.hc_down.address(),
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
                address(&self.lo16),
                w.hc_up.address(),
                address(&self.gated),
                t,
                wide,
                s.hc_lr,
            )?;
            gemm(
                device,
                Elem::Bf16,
                address(&self.xn16),
                w.hc_inject.address(),
                address(&self.inj),
                t,
                s.hc,
                wide,
            )?;
            check(
                ffi::neuron_prefill_gr_mix_r(
                    r as *const f32,
                    address(&self.rs) as *const f32,
                    w.hc_norm.address() as *const f32,
                    address(&self.gated) as *const f32,
                    address(&self.mixed) as *mut f32,
                    address(&self.mixed16) as *mut u16,
                    address(&self.mixed_h) as *mut u16,
                    ti,
                    stream,
                ),
                "hc mix",
            )?;

            // ---- the projections in
            let wq = q8(w.qkv.address(), n * c)?;
            gemm(
                device,
                Elem::F16,
                address(&self.mixed_h),
                wq,
                address(&self.qkv),
                t,
                c,
                n,
            )?;
            let wq = q8(w.gate.address(), n * v)?;
            gemm(
                device,
                Elem::F16,
                address(&self.mixed_h),
                wq,
                address(&self.z),
                t,
                v,
                n,
            )?;
            let ab = address(&self.ab);
            gemm_ld(
                device,
                Elem::Bf16,
                address(&self.mixed16),
                w.alpha.address(),
                ab,
                t,
                hv,
                n,
                2 * hv,
            )?;
            gemm_ld(
                device,
                Elem::Bf16,
                address(&self.mixed16),
                w.beta.address(),
                ab + (hv * 4) as u64,
                t,
                hv,
                n,
                2 * hv,
            )?;

            // ---- the delta-net over the chunk
            check(
                ffi::neuron_prefill_gdn_gates(
                    ab as *const f32,
                    w.dt.address() as *const f32,
                    w.ssm_a.address() as *const f32,
                    address(&self.gate) as *mut f32,
                    address(&self.beta) as *mut f32,
                    ti,
                    stream,
                ),
                "gdn gates",
            )?;
            check(
                ffi::neuron_prefill_gdn_conv(
                    address(&state.conv) as *mut f32,
                    address(&self.qkv) as *const f32,
                    w.conv.address() as *const f32,
                    address(&self.h) as *mut f32,
                    ti,
                    s.eps,
                    stream,
                ),
                "gdn conv",
            )?;
            check(
                ffi::neuron_prefill_gdn_recurrence(
                    address(&state.recurrent) as *mut f32,
                    address(&self.h) as *const f32,
                    address(&self.gate) as *const f32,
                    address(&self.beta) as *const f32,
                    address(&self.z) as *const f32,
                    w.norm.address() as *const f32,
                    s.eps,
                    address(&self.y) as *mut f32,
                    address(&self.y16) as *mut u16,
                    ti,
                    stream,
                ),
                "gdn recurrence",
            )?;

            // ---- out, and the hyper-connection write
            let wq = q8(w.out.address(), v * n)?;
            gemm(
                device,
                Elem::F16,
                address(&self.y16),
                wq,
                address(&self.bo),
                t,
                n,
                v,
            )?;
            check(
                ffi::neuron_prefill_gr_write(
                    r as *mut f32,
                    address(&self.bo) as *const f32,
                    address(&self.inj) as *const f32,
                    s.hc as i64,
                    ti,
                    stream,
                ),
                "hc write",
            )?;
        }
        Ok(())
    }
}
