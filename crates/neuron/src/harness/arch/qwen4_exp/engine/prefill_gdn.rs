//! The mixer half of a linear-attention layer over a prompt chunk,
//! native (#428).
//!
//! `T` rows of the residual (`hc * n_embd` f32 each) are read through the
//! layer's hyper-connection ([`ChunkHc`]), mixed by the gated delta-net,
//! and written back in place, as Strata's prompt path does it:
//!
//! - The q/k/v, gate and output projections are Q8_0, dequantized to
//!   FP16 once per chunk and multiplied on the FP16 tensor cores.
//! - The conv and the recurrence walk the chunk's tokens in order inside
//!   one launch each, reading and leaving the sequence's [`GdnState`], so
//!   the decode engine carries on from where the chunk stopped.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::CudaSlice;

use super::gdn::{GdnShapes, GdnState, GdnWeights};
use super::prefill_hc::{ChunkHc, HcWeights, dequant_q8_0};
use super::prefill_moe::{Elem, check, gemm, gemm_ld};
use super::scratch::{Buf, Carve, DevAddr};
use crate::cuda::strata as ffi;

fn address(buf: &impl DevAddr) -> u64 {
    buf.dev_addr()
}

impl GdnWeights {
    pub(crate) fn hc(&self) -> HcWeights<'_> {
        HcWeights {
            norm: &self.hc_norm,
            down: &self.hc_down,
            up: &self.hc_up,
            inject: &self.hc_inject,
        }
    }
}

/// Chunk-sized buffers, reused by every linear-attention layer.
pub struct PrefillGdn {
    cap: usize,
    qkv: Buf<f32>,
    z: Buf<f32>,
    ab: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    h: Buf<f32>,
    y: Buf<f32>,
    y16: Buf<u16>,
    /// One dequantized FP16 projection at a time.
    wq: Buf<u16>,
}

impl PrefillGdn {
    /// Buffers for chunks of up to `cap` tokens; the large ones from
    /// `shared`, which the full-attention layers' carve too.
    pub fn new(device: &CudaDevice, s: &GdnShapes, cap: usize, shared: &mut Carve) -> Result<Self> {
        let built = ffi::current_geometry().dims();
        ensure!(
            (s.k_heads, s.v_heads) == (built.k_heads, built.v_heads),
            "the prompt kernels in use are built for {}/{} heads; this model has {s:?}",
            built.k_heads,
            built.v_heads
        );
        let (c, v, n) = (s.channels(), s.value(), s.n_embd);
        Ok(Self {
            cap,
            qkv: shared.take(cap * c)?,
            z: shared.take(cap * v)?,
            ab: device.alloc_zeros(cap * 2 * s.v_heads)?,
            gate: device.alloc_zeros(cap * s.v_heads)?,
            beta: device.alloc_zeros(cap * s.v_heads)?,
            h: shared.take(cap * c)?,
            y: shared.take(cap * v)?,
            y16: shared.take(cap * v)?,
            wq: shared.take(n * c.max(v))?,
        })
    }

    /// `r` (`t` rows of `hc * n_embd` f32) gains the layer's mixer
    /// contribution, in place; `state` advances over the `t` tokens.
    pub fn forward(
        &mut self,
        device: &CudaDevice,
        hc: &mut ChunkHc,
        w: &GdnWeights,
        state: &mut GdnState,
        s: &GdnShapes,
        r: u64,
        t: usize,
        cut: Option<(usize, &mut GdnState)>,
        next_norm: Option<u64>,
    ) -> Result<()> {
        ensure!(
            t > 0 && t <= self.cap,
            "a chunk of {t} tokens (capacity {})",
            self.cap
        );
        let stream = device.cuda_stream().cu_stream() as *mut c_void;
        let (c, v, n, hv) = (s.channels(), s.value(), s.n_embd, s.v_heads);
        let ti = t as i64;
        let wq = address(&self.wq);

        hc.read(device, w.hc(), s, r, t)?;

        // ---- the projections in
        dequant_q8_0(w.qkv.address(), n * c, wq, stream)?;
        gemm(
            device,
            Elem::F16,
            hc.mixed_h(),
            wq,
            address(&self.qkv),
            t,
            c,
            n,
        )?;
        dequant_q8_0(w.gate.address(), n * v, wq, stream)?;
        gemm(
            device,
            Elem::F16,
            hc.mixed_h(),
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
            hc.mixed16(),
            w.alpha.address(),
            ab,
            t,
            hv,
            n,
            2 * hv,
        )?;
        let beta_logits = ab + (hv * std::mem::size_of::<f32>()) as u64;
        gemm_ld(
            device,
            Elem::Bf16,
            hc.mixed16(),
            w.beta.address(),
            beta_logits,
            t,
            hv,
            n,
            2 * hv,
        )?;

        // ---- the delta-net over the chunk
        // SAFETY (every launch below): each pointer is a live device
        // buffer of at least the size its kernel reads or writes for `t`
        // tokens (allocated for `cap >= t` in `new`, a weight checked in
        // `GdnWeights::load`, or the sequence's state), on `stream`.
        unsafe {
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
        }
        // The conv and the recurrence carry the sequence's state from token
        // to token. With a cut at `k`, each runs over the tokens before it,
        // the state is copied aside (a prefix snapshot's), and each runs on
        // over the rest from there.
        let (k, mut stash) = match cut {
            Some((k, st)) => (k.min(t), Some(st)),
            None => (t, None),
        };
        let spans = [(0, k), (k, t)];
        let f32b = std::mem::size_of::<f32>() as u64;
        for &(a, b) in &spans {
            if b > a {
                let rows = (b - a) as i64;
                // SAFETY: as above, with every buffer offset by `a` rows of
                // its own width, so the span `a..b` stays inside the `t`.
                unsafe {
                    check(
                        ffi::neuron_prefill_gdn_conv(
                            address(&state.conv) as *mut f32,
                            (address(&self.qkv) + (a * c) as u64 * f32b) as *const f32,
                            w.conv.address() as *const f32,
                            (address(&self.h) + (a * c) as u64 * f32b) as *mut f32,
                            rows,
                            s.eps,
                            stream,
                        ),
                        "gdn conv",
                    )?;
                }
            }
            if a == 0
                && let Some(st) = stash.as_deref_mut()
            {
                device
                    .cuda_stream()
                    .memcpy_dtod(&state.conv, &mut st.conv)?;
            }
        }
        for &(a, b) in &spans {
            if b > a {
                let rows = (b - a) as i64;
                // SAFETY: as for the conv.
                unsafe {
                    check(
                        ffi::neuron_prefill_gdn_recurrence(
                            address(&state.recurrent) as *mut f32,
                            (address(&self.h) + (a * c) as u64 * f32b) as *const f32,
                            (address(&self.gate) + (a * hv) as u64 * f32b) as *const f32,
                            (address(&self.beta) + (a * hv) as u64 * f32b) as *const f32,
                            (address(&self.z) + (a * v) as u64 * f32b) as *const f32,
                            w.norm.address() as *const f32,
                            s.eps,
                            (address(&self.y) + (a * v) as u64 * f32b) as *mut f32,
                            (address(&self.y16) + (a * v * 2) as u64) as *mut u16,
                            rows,
                            stream,
                        ),
                        "gdn recurrence",
                    )?;
                }
            }
            if a == 0
                && let Some(st) = stash.as_deref_mut()
            {
                device
                    .cuda_stream()
                    .memcpy_dtod(&state.recurrent, &mut st.recurrent)?;
            }
        }

        // ---- out, and the hyper-connection write
        dequant_q8_0(w.out.address(), v * n, wq, stream)?;
        gemm(device, Elem::F16, address(&self.y16), wq, hc.bo(), t, n, v)?;
        hc.write(device, s, r, t, next_norm)
    }
}
