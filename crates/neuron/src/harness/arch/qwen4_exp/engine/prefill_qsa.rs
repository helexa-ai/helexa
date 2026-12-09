//! The mixer half of a full-attention (QSA) layer over a prompt chunk,
//! native (#428).
//!
//! `T` rows of the residual at positions `pos0 ..` are read through the
//! layer's hyper-connection ([`ChunkHc`]), attended, and written back in
//! place, as Strata's prompt path does it:
//!
//! - The Q8_0 q (query and output gate per head), k, v and output
//!   projections are dequantized to FP16 and multiplied on cuBLAS; the
//!   indexer's BF16 key and query projections likewise.
//! - K is normed and rotated and appended with V to the sequence's
//!   [`AttnCache`], and the raw indexer keys are pooled into its blocks,
//!   so the decode engine carries on from the chunk's last cell.
//! - Each query selects its cells (every cell within QSA's budget, the
//!   best blocks beyond it) from the blocks completed so far, and the
//!   chunk attends on the tensor cores, one block per (query, KV head).
//!
//! Rotary takes each cell's index as its position, which Strata's
//! kernels read through the M-RoPE table when one is installed: an image
//! prompt installs it around its chunks (`prefill_with_images`), so the
//! same launches rotate at the tokens' (t, h, w). A rope delta is the
//! decode's convention for text after an image and never reaches here.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::CudaSlice;

use super::attn::{AttnCache, AttnShapes, AttnWeights, INDEX_HEADS};
use super::gdn::GdnShapes;
use super::prefill_hc::{ChunkHc, HcWeights, dequant_q8_0};
use super::prefill_moe::{Elem, check, gemm};
use super::scratch::{Buf, Carve, DevAddr};
use crate::cuda::strata as ffi;

fn address(buf: &impl DevAddr) -> u64 {
    buf.dev_addr()
}

/// The geometry Strata's prompt attention is built for.
const N_ROT: usize = 64;
const INDEX_DIM: usize = 128;
/// Queries per selection launch (upstream's batch).
const SELECT_BATCH: usize = 256;
/// The step entries per query: position, cells, completed blocks, width.
const STEP: usize = 4;
const STEP_NBID: usize = 2;

impl AttnWeights {
    pub(crate) fn hc(&self) -> HcWeights<'_> {
        HcWeights {
            norm: &self.hc_norm,
            down: &self.hc_down,
            up: &self.hc_up,
            inject: &self.hc_inject,
        }
    }
}

/// Chunk-sized buffers, reused by every full-attention layer.
pub struct PrefillQsa {
    cap: usize,
    qf: Buf<f32>,
    kc: Buf<f32>,
    vc: Buf<f32>,
    q: Buf<f32>,
    idx_raw: CudaSlice<f32>,
    q_idx: CudaSlice<f32>,
    steps: CudaSlice<i32>,
    /// The `(pos0, t)` the uploaded `steps` were built for: they depend on
    /// nothing else, so a chunk's attention layers share one upload.
    steps_for: Option<(i64, i64)>,
    /// The host copy of `steps`, which the selection reads too.
    steps_host: Vec<i32>,
    scores: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    attn: Buf<f32>,
    attn_h: Buf<u16>,
    /// One dequantized FP16 projection at a time.
    wq: Buf<u16>,
}

impl PrefillQsa {
    /// Buffers for chunks of up to `cap` tokens; the large ones from
    /// `shared`, which the linear-attention layers' carve too.
    pub fn new(
        device: &CudaDevice,
        s: &GdnShapes,
        a: &AttnShapes,
        cap: usize,
        shared: &mut Carve,
    ) -> Result<Self> {
        let built = ffi::current_geometry().dims();
        ensure!(
            (a.heads, a.kv_heads, a.head_dim, a.n_rot, a.index_dim)
                == (
                    built.heads,
                    built.kv_heads,
                    built.head_dim,
                    N_ROT,
                    INDEX_DIM
                ),
            "the prompt attention in use is built for {}/{} heads of {} \
             ({N_ROT} rotated), indexer keys of {INDEX_DIM}; this model has {a:?}",
            built.heads,
            built.kv_heads,
            built.head_dim
        );
        let n = s.n_embd;
        let (qw, kvw) = (a.q_width(), a.kv_width());
        Ok(Self {
            cap,
            qf: shared.take(cap * 2 * qw)?,
            kc: shared.take(cap * kvw)?,
            vc: shared.take(cap * kvw)?,
            q: shared.take(cap * qw)?,
            idx_raw: device.alloc_zeros(cap * a.index_dim)?,
            q_idx: device.alloc_zeros(cap * INDEX_HEADS * a.index_dim)?,
            steps: device.alloc_zeros(cap * STEP)?,
            steps_for: None,
            steps_host: Vec::new(),
            scores: device.alloc_zeros(SELECT_BATCH.min(cap) * a.max_blocks())?,
            ids: device.alloc_zeros(cap * a.cap)?,
            attn: shared.take(cap * qw)?,
            attn_h: shared.take(cap * qw)?,
            wq: shared.take(n * 2 * qw)?,
        })
    }

    /// `r` (`t` rows of `hc * n_embd` f32, the cells at `pos0 ..`) gains
    /// the layer's attention contribution, in place; `cache` gains the
    /// chunk's cells.
    /// Uploads the chunk's step table for queries at cells `pos0 ..
    /// pos0 + t`, once per chunk. The upload runs on the card's copy
    /// engine behind every expert copy already queued there, which by the
    /// first attention layer is tens of milliseconds of them: call this
    /// before the chunk's first layer queues any.
    pub fn upload_steps(&mut self, device: &CudaDevice, pos0: usize, t: usize) -> Result<()> {
        ensure!(
            t > 0 && t <= self.cap,
            "a chunk of {t} tokens (capacity {})",
            self.cap
        );
        let (ti, p0) = (t as i64, pos0 as i64);
        if self.steps_for != Some((p0, ti)) {
            self.steps_host.clear();
            self.steps_host.resize(t * STEP, 0);
            // SAFETY: `steps_host` holds `STEP * t` entries.
            unsafe { ffi::neuron_prefill_qsa_steps(self.steps_host.as_mut_ptr(), p0, ti) };
            device.memcpy_htod(&self.steps_host, &mut self.steps.slice_mut(..t * STEP))?;
            self.steps_for = Some((p0, ti));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        device: &CudaDevice,
        hc: &mut ChunkHc,
        w: &AttnWeights,
        cache: &mut AttnCache,
        s: &GdnShapes,
        a: &AttnShapes,
        r: u64,
        pos0: usize,
        t: usize,
        next_norm: Option<u64>,
    ) -> Result<()> {
        ensure!(
            t > 0 && t <= self.cap,
            "a chunk of {t} tokens (capacity {})",
            self.cap
        );
        ensure!(
            pos0 + t <= a.max_len,
            "cells {pos0}..{} past the cache's {}",
            pos0 + t,
            a.max_len
        );
        ensure!(
            a.rope_delta == 0,
            "a chunk after an image needs its M-RoPE positions"
        );
        let stream = device.cuda_stream().cu_stream() as *mut c_void;
        let n = s.n_embd;
        let (qw, kvw, idx) = (a.q_width(), a.kv_width(), a.index_dim);
        let (ti, p0) = (t as i64, pos0 as i64);
        let wq = address(&self.wq);

        hc.read(device, w.hc(), s, r, t)?;

        // ---- the projections in
        dequant_q8_0(w.k.address(), n * kvw, wq, stream)?;
        gemm(
            device,
            Elem::F16,
            hc.mixed_h(),
            wq,
            address(&self.kc),
            t,
            kvw,
            n,
        )?;
        dequant_q8_0(w.v.address(), n * kvw, wq, stream)?;
        gemm(
            device,
            Elem::F16,
            hc.mixed_h(),
            wq,
            address(&self.vc),
            t,
            kvw,
            n,
        )?;
        dequant_q8_0(w.q.address(), n * 2 * qw, wq, stream)?;
        gemm(
            device,
            Elem::F16,
            hc.mixed_h(),
            wq,
            address(&self.qf),
            t,
            2 * qw,
            n,
        )?;
        gemm(
            device,
            Elem::Bf16,
            hc.mixed16(),
            w.index_k.address(),
            address(&self.idx_raw),
            t,
            idx,
            n,
        )?;
        let qi = INDEX_HEADS * idx;
        gemm(
            device,
            Elem::Bf16,
            hc.mixed16(),
            w.index_q.address(),
            address(&self.q_idx),
            t,
            qi,
            n,
        )?;

        self.upload_steps(device, pos0, t)?;

        // SAFETY (every launch below): each pointer is a live device
        // buffer of at least the size its kernel reads or writes for `t`
        // queries at cells `pos0 ..` (allocated for `cap >= t` in `new`, a
        // weight checked in `AttnWeights::load`, or the sequence's cache,
        // sized for `max_len >= pos0 + t` cells), on `stream`.
        unsafe {
            // ---- K and V into the cache; the indexer's keys into its blocks
            let kc = address(&self.kc) as *mut f32;
            check(
                ffi::neuron_prefill_rms_rope_rows(
                    kc,
                    kvw as i64,
                    a.head_dim as i64,
                    kc,
                    kvw as i64,
                    w.k_norm.address() as *const f32,
                    ti,
                    a.kv_heads as i64,
                    a.head_dim as i64,
                    s.eps,
                    p0,
                    stream,
                ),
                "k norm + rope",
            )?;
            check(
                ffi::neuron_prefill_kv_append(
                    kc,
                    address(&self.vc) as *const f32,
                    ti,
                    p0,
                    address(&cache.page_table) as *const i32,
                    &cache.kv(),
                    stream,
                ),
                "kv append",
            )?;
            // The raw keys, kept for a hand-back to candle.
            let row = (idx * std::mem::size_of::<f32>()) as u64;
            check(
                ffi::neuron_prefill_copy(
                    (address(&cache.index_keys) + pos0 as u64 * row) as *mut c_void,
                    address(&self.idx_raw) as *const c_void,
                    t as u64 * row,
                    stream,
                ),
                "indexer raw keys",
            )?;
            check(
                ffi::neuron_prefill_indexer_append(
                    address(&self.idx_raw) as *const f32,
                    ti,
                    p0,
                    w.index_k_norm.address() as *const f32,
                    s.eps,
                    address(&cache.tail) as *mut f32,
                    address(&cache.dead) as *mut f32,
                    address(&cache.pooled) as *mut f32,
                    address(&cache.block_pos) as *mut i32,
                    a.max_len as i64,
                    stream,
                ),
                "indexer append",
            )?;

            // ---- the queries: q (the first half of each head's row) and
            // the indexer's, normed and rotated
            check(
                ffi::neuron_prefill_rms_rope_rows(
                    address(&self.qf) as *const f32,
                    (2 * qw) as i64,
                    (2 * a.head_dim) as i64,
                    address(&self.q) as *mut f32,
                    qw as i64,
                    w.q_norm.address() as *const f32,
                    ti,
                    a.heads as i64,
                    a.head_dim as i64,
                    s.eps,
                    p0,
                    stream,
                ),
                "q norm + rope",
            )?;
            let q_idx = address(&self.q_idx) as *mut f32;
            check(
                ffi::neuron_prefill_rms_rope_rows(
                    q_idx,
                    qi as i64,
                    idx as i64,
                    q_idx,
                    qi as i64,
                    w.index_q_norm.address() as *const f32,
                    ti,
                    INDEX_HEADS as i64,
                    idx as i64,
                    s.eps,
                    p0,
                    stream,
                ),
                "indexer query norm + rope",
            )?;

            // ---- selection, a batch of queries at a time: the grid
            // reaches the batch's last query's completed blocks
            for t0 in (0..t).step_by(SELECT_BATCH) {
                let nb = SELECT_BATCH.min(t - t0);
                let active = i64::from(self.steps_host[(t0 + nb - 1) * STEP + STEP_NBID]) + 1;
                check(
                    ffi::neuron_prefill_qsa_select(
                        address(&cache.pooled) as *const f32,
                        address(&cache.dead) as *const f32,
                        (address(&self.q_idx) + (t0 * qi * 4) as u64) as *const f32,
                        (address(&self.steps) + (t0 * STEP * 4) as u64) as *const i32,
                        nb as i64,
                        a.max_blocks() as i64,
                        a.cap as i64,
                        address(&self.scores) as *mut f32,
                        (address(&self.ids) + (t0 * a.cap * 4) as u64) as *mut i32,
                        active,
                        stream,
                    ),
                    "QSA selection",
                )?;
            }

            // ---- attention, gated by each head's second half
            check(
                ffi::neuron_prefill_qsa_attn(
                    address(&self.q) as *const f32,
                    &cache.kv(),
                    address(&cache.page_table) as *const i32,
                    address(&self.ids) as *const i32,
                    address(&self.steps) as *const i32,
                    a.cap as i64,
                    address(&self.attn) as *mut f32,
                    ti,
                    stream,
                ),
                "QSA prompt attention",
            )?;
            check(
                ffi::neuron_prefill_gate_attn(
                    address(&self.attn) as *const f32,
                    address(&self.qf) as *const f32,
                    address(&self.attn_h) as *mut u16,
                    ti,
                    stream,
                ),
                "attention gate",
            )?;
        }

        // ---- out, and the hyper-connection write
        dequant_q8_0(w.o.address(), qw * n, wq, stream)?;
        gemm(
            device,
            Elem::F16,
            address(&self.attn_h),
            wq,
            hc.bo(),
            t,
            n,
            qw,
        )?;
        hc.write(device, s, r, t, next_norm)
    }
}
