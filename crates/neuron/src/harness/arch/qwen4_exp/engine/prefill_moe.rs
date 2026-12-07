//! A decoder layer's MoE block over a prompt chunk, native (#428).
//!
//! The block's input is `T` rows (the hyper-connection's mixed input);
//! its output the same `T` rows of
//! `sum_k w[t,k] * expert_k(x[t]) + sigmoid(g . x[t]) * shared(x[t])`.
//!
//! - The router is one BF16 GEMM over the chunk, then Strata's batched
//!   top-10.
//! - The routed experts run on Strata's fused int8 prompt kernels,
//!   grouped on the device. Each reads its expert where it is: a VRAM
//!   tier slot, or a slot of a ring the experts the tier does not hold
//!   are copied into from the pinned host store, on a copy stream, a
//!   batch ahead of the launches that read them.
//! - With a peer card (`NEURON_EXPERT_PEER_DEVICE`), the routed experts it
//!   holds are computed there, on the same fused kernels: the chunk's rows
//!   go to it through pinned host memory in the kernels' int8 form, and one weighted sum per token
//!   comes back to be added after the combine (after Strata's second-GPU
//!   prompt path). This card groups and combines over the routing with
//!   those pairs masked out (no rows, weight 0), so its batches run past
//!   the peer's experts, and never copies them. The peer's work is split
//!   into token slices (`NEURON_PEER_PREFILL_SLICES`, default 4) whose
//!   rows in, experts and sums out overlap, and each slice's sums are
//!   added as they land. This card's copy engine brings each slice's
//!   sums into its memory, queued between this layer's expert copies and
//!   the next layer's, so the add reads them from device memory rather
//!   than across the bus (`NEURON_PEER_PREFILL_PULL=0` reads them across
//!   the bus).
//! - The shared expert's Q8_0 projections are dequantized to FP16 once
//!   per chunk and multiplied on the FP16 tensor cores.
//!
//! Only the experts the chunk routes to are copied; which those are is
//! read back once per layer, the one host wait of the block.

use std::ffi::c_void;

use anyhow::{Context, Result, bail, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::cublas::{result as blas, sys as blas_sys};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, result as driver, sys};

use super::gdn::GdnShapes;
use super::moe::{MoeShapes, MoeWeights};
use crate::cuda::strata as ffi;
use crate::harness::arch::qwen4_exp::native_experts::PrefillLayer;

const GGML_Q8_0: u32 = 8;

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// Turns a prefill kernel status into an error naming the step.
pub(crate) fn check(status: i32, what: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: returns a NUL-terminated string owned by the shim.
    let message =
        unsafe { std::ffi::CStr::from_ptr(ffi::neuron_prefill_last_error()) }.to_string_lossy();
    bail!("{what} failed (status {status}): {message}")
}

/// Selects the fused prompt-expert kernels for every expert pair the
/// packs use. Idempotent; must run before the first prompt launch.
pub fn configure() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: sets process-wide kernel selections before any launch.
    ONCE.call_once(|| unsafe { ffi::neuron_prefill_configure() });
}

impl MoeWeights {
    pub(crate) fn hc(&self) -> super::prefill_hc::HcWeights<'_> {
        super::prefill_hc::HcWeights {
            norm: &self.hc_norm,
            down: &self.hc_down,
            up: &self.hc_up,
            inject: &self.hc_inject,
        }
    }
}

/// Element types of a GEMM operand.
#[derive(Clone, Copy)]
pub(super) enum Elem {
    F16,
    Bf16,
}

impl Elem {
    fn cuda(self) -> blas_sys::cudaDataType {
        match self {
            Elem::F16 => blas_sys::cudaDataType::CUDA_R_16F,
            Elem::Bf16 => blas_sys::cudaDataType::CUDA_R_16BF,
        }
    }
}

/// `y[t, n] = x[t, k] . w[n, k]^T` (both row-major, `y` f32), on cuBLAS
/// with f32 accumulation, on the handle's stream.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm(
    device: &CudaDevice,
    elem: Elem,
    x: u64,
    w: u64,
    y: u64,
    t: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    gemm_ld(device, elem, x, w, y, t, n, k, n)
}

/// [`gemm`] with `y`'s rows `ldy` floats apart.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_ld(
    device: &CudaDevice,
    elem: Elem,
    x: u64,
    w: u64,
    y: u64,
    t: usize,
    n: usize,
    k: usize,
    ldy: usize,
) -> Result<()> {
    let blas_handle = device.cublas_handle();
    let (alpha, beta) = (1f32, 0f32);
    // Column-major: y^T (n x t) = w (k x n)^T . x^T (k x t).
    // SAFETY: `x` holds `t * k`, `w` `n * k` values of `elem`, and `y`
    // room for `t` rows of `ldy >= n` floats; the handle runs on the caller's stream.
    unsafe {
        blas::gemm_ex(
            *blas_handle.handle(),
            blas_sys::cublasOperation_t::CUBLAS_OP_T,
            blas_sys::cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            t as i32,
            k as i32,
            (&raw const alpha).cast(),
            w as *const c_void,
            elem.cuda(),
            k as i32,
            x as *const c_void,
            elem.cuda(),
            k as i32,
            (&raw const beta).cast(),
            y as *mut c_void,
            blas_sys::cudaDataType::CUDA_R_32F,
            ldy as i32,
            blas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            blas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    }
    .map_err(|e| anyhow::anyhow!("cuBLAS GEMM ({t}x{n}x{k}) failed: {e:?}"))
}

/// The ring the experts the tier does not hold are copied through, with
/// an event per slot for "copied" and one for "read".
///
/// The copy stream and the events are the driver's, not cudarc's: a
/// second cudarc stream turns on cudarc's cross-stream event waits for
/// the whole context, and a decode step captured into a graph after it
/// would then wait on events recorded outside the capture, which
/// invalidates the capture.
struct Ring {
    slots: CudaSlice<u8>,
    slot_bytes: usize,
    copy: sys::CUstream,
    copied: Vec<sys::CUevent>,
    used: Vec<sys::CUevent>,
    /// The next slot to fill.
    next: usize,
    /// Copies queued ahead of the layer that reads them (`prefetch`),
    /// oldest first: `(layer, expert, slot)`. Slots are filled in order,
    /// so these are always the most recently filled ones.
    pending: std::collections::VecDeque<(usize, usize, usize)>,
}

/// Chunks of at least this many tokens prefetch a whole ring of the next
/// layer's experts; shorter ones at most `SHALLOW_PREFETCH_SLOTS`
/// (`PrefillMoe::prefetch`).
const DEEP_PREFETCH_TOKENS: usize = 8192;
const SHALLOW_PREFETCH_SLOTS: usize = 128;

fn driver_check(status: sys::CUresult, what: &str) -> Result<()> {
    ensure!(
        status == sys::CUresult::CUDA_SUCCESS,
        "{what} failed with CUDA status {status:?}"
    );
    Ok(())
}

impl Ring {
    fn new(device: &CudaDevice, slots: usize, blob_bytes: usize) -> Result<Self> {
        // Slots 256-aligned, so every blob is aligned as the kernels'
        // staged loads want (an unaligned blob takes a slower kernel).
        let slot_bytes = blob_bytes.div_ceil(256) * 256;
        device.cuda_stream().context().bind_to_thread()?;
        let mut ring = Self {
            // SAFETY: every slot is written by a copy before a kernel
            // reads it, ordered by the slot's events.
            slots: unsafe { device.alloc::<u8>(slots * slot_bytes)? },
            slot_bytes,
            copy: std::ptr::null_mut(),
            copied: Vec::with_capacity(slots),
            used: Vec::with_capacity(slots),
            next: 0,
            pending: std::collections::VecDeque::with_capacity(slots),
        };
        // SAFETY: each call writes one new handle, owned by `ring` and
        // destroyed in its `Drop`, which runs whatever fails below.
        unsafe {
            driver_check(
                sys::cuStreamCreate(
                    &raw mut ring.copy,
                    sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                ),
                "copy stream",
            )?;
            for _ in 0..slots {
                for list in [&mut ring.copied, &mut ring.used] {
                    let mut event = std::ptr::null_mut();
                    driver_check(
                        sys::cuEventCreate(
                            &raw mut event,
                            sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
                        ),
                        "ring event",
                    )?;
                    list.push(event);
                }
            }
        }
        Ok(ring)
    }

    /// `stream` waits for `event`.
    fn wait(stream: sys::CUstream, event: sys::CUevent) -> Result<()> {
        // SAFETY: both handles are live.
        driver_check(
            unsafe { sys::cuStreamWaitEvent(stream, event, 0) },
            "event wait",
        )
    }

    /// `event` records `stream`'s work so far.
    fn record(event: sys::CUevent, stream: sys::CUstream) -> Result<()> {
        // SAFETY: both handles are live.
        driver_check(unsafe { sys::cuEventRecord(event, stream) }, "event record")
    }

    fn len(&self) -> usize {
        self.copied.len()
    }

    /// Queues expert `e`'s blob into the next slot: after the last
    /// launch that read the slot, on the copy stream. Returns the slot.
    fn fill(&mut self, layer: &PrefillLayer, e: usize) -> Result<usize> {
        let slot = self.next;
        self.next = (self.next + 1) % self.len();
        Self::wait(self.copy, self.used[slot])?;
        let dst = address(&self.slots) + (slot * self.slot_bytes) as u64;
        // SAFETY: the pinned host store holds every expert of the layer,
        // `blob_bytes` apart, for the life of the model.
        let src = unsafe {
            std::slice::from_raw_parts(layer.host.add(e * layer.blob_bytes), layer.blob_bytes)
        };
        // SAFETY: `dst` is a slot of `slot_bytes >= blob_bytes` bytes.
        unsafe { driver::memcpy_htod_async(dst, src, self.copy) }?;
        Self::record(self.copied[slot], self.copy)?;
        Ok(slot)
    }

    fn address(&self, slot: usize) -> u64 {
        address(&self.slots) + (slot * self.slot_bytes) as u64
    }

    /// The slot queued ahead for expert `e` of `layer`, if any. Queued
    /// copies before it that nothing will read (an expert the chunk did
    /// not route to, or another layer's) are released on `main` as they
    /// are passed.
    fn take(&mut self, layer: usize, e: usize, main: sys::CUstream) -> Result<Option<usize>> {
        while let Some(&(l, x, slot)) = self.pending.front() {
            if l == layer && x == e {
                self.pending.pop_front();
                return Ok(Some(slot));
            }
            if l == layer && x > e {
                return Ok(None);
            }
            self.pending.pop_front();
            Self::record(self.used[slot], main)?;
        }
        Ok(None)
    }

    /// Whether a queued copy holds `slot`.
    fn holds(&self, slot: usize) -> bool {
        self.pending.iter().any(|&(_, _, s)| s == slot)
    }

    /// Releases every queued copy, read or not, after `main`'s work so far.
    fn release_all(&mut self, main: sys::CUstream) -> Result<()> {
        while let Some((_, _, slot)) = self.pending.pop_front() {
            Self::record(self.used[slot], main)?;
        }
        Ok(())
    }
}

// SAFETY: the stream and events are driver handles, valid from any
// thread with the context current; the ring is driven from one thread at
// a time (`&mut self` to fill it), and only reads addresses through `&self`.
unsafe impl Send for Ring {}
// SAFETY: as above.
unsafe impl Sync for Ring {}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: the handles were created by `new` and are destroyed
        // once; the copy stream is drained first so no copy outlives the
        // slots it writes.
        unsafe {
            if !self.copy.is_null() {
                let _ = sys::cuStreamSynchronize(self.copy);
            }
            for &event in self.copied.iter().chain(&self.used) {
                let _ = sys::cuEventDestroy_v2(event);
            }
            if !self.copy.is_null() {
                let _ = sys::cuStreamDestroy_v2(self.copy);
            }
        }
    }
}

/// Buffers for chunks of up to `cap` tokens, allocated once.
pub struct PrefillMoe {
    cap: usize,
    x16: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    w: CudaSlice<f32>,
    /// `ids` and `w` without the peer's pairs (out of range, weight 0).
    ids_m: CudaSlice<i32>,
    w_m: CudaSlice<f32>,
    xa: CudaSlice<u8>,
    group: CudaSlice<u8>,
    slot: CudaSlice<i32>,
    src: CudaSlice<i32>,
    ha: CudaSlice<u8>,
    dm: CudaSlice<f32>,
    xh: CudaSlice<u16>,
    wq: CudaSlice<u16>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    h16: CudaSlice<u16>,
    shared: CudaSlice<f32>,
    sg: CudaSlice<f32>,
    /// Per layer, one byte per expert: whether the peer holds it. Made at
    /// the layer's first chunk and kept, since the peer's share never
    /// changes; a per-chunk upload would queue on the copy engine behind
    /// every expert copy already there.
    held: Vec<Option<CudaSlice<u8>>>,
    /// The peer card's share of the experts, opened at its first chunk.
    peer: Option<PeerPrefill>,
    ring: Ring,
    max_batch: usize,
}

impl PrefillMoe {
    /// `ring_slots` expert slots of `max_blob` bytes each stage the
    /// experts the tier does not hold.
    pub fn new(
        device: &CudaDevice,
        s: &GdnShapes,
        m: &MoeShapes,
        cap: usize,
        ring_slots: usize,
        max_blob: usize,
    ) -> Result<Self> {
        configure();
        ensure!(ring_slots >= 2, "the expert ring needs at least two slots");
        let (n, rows) = (s.n_embd, cap * m.k);
        // SAFETY: pure functions of their arguments.
        let (xa_bytes, group_bytes, ha_bytes, max_batch) = unsafe {
            (
                ffi::neuron_prefill_act_bytes(cap as i64, n as i64),
                ffi::neuron_prefill_group_bytes(rows as i64, m.experts as i32),
                ffi::neuron_prefill_act_bytes(rows as i64, m.n_ff as i64),
                ffi::neuron_prefill_max_batch() as usize,
            )
        };
        // SAFETY (all allocations): every buffer is written by the step
        // that produces it before any step reads it.
        unsafe {
            Ok(Self {
                cap,
                x16: device.alloc::<u16>(cap * n)?,
                logits: device.alloc::<f32>(cap * m.experts)?,
                ids: device.alloc::<i32>(rows)?,
                w: device.alloc::<f32>(rows)?,
                ids_m: device.alloc::<i32>(rows)?,
                w_m: device.alloc::<f32>(rows)?,
                xa: device.alloc::<u8>(xa_bytes)?,
                group: device.alloc::<u8>(group_bytes)?,
                slot: device.alloc::<i32>(rows)?,
                src: device.alloc::<i32>(rows)?,
                ha: device.alloc::<u8>(ha_bytes)?,
                // Zeroed: the peer's pairs all read row 0 at weight 0,
                // which must be a number before any expert has written it.
                dm: device.alloc_zeros::<f32>(rows * n)?,
                xh: device.alloc::<u16>(cap * n)?,
                wq: device.alloc::<u16>(n * m.n_ff)?,
                gate: device.alloc::<f32>(cap * m.n_ff)?,
                up: device.alloc::<f32>(cap * m.n_ff)?,
                h16: device.alloc::<u16>(cap * m.n_ff)?,
                shared: device.alloc::<f32>(cap * n)?,
                sg: device.alloc::<f32>(cap)?,
                held: Vec::new(),
                peer: None,
                ring: Ring::new(device, ring_slots, max_blob)?,
                max_batch,
            })
        }
    }

    /// The routing of the last chunk: `(ids, weights)`, `T * k` each.
    pub fn routed(&self, device: &CudaDevice, t: usize, k: usize) -> Result<(Vec<i32>, Vec<f32>)> {
        Ok((
            device.clone_dtoh(&self.ids.slice(..t * k))?,
            device.clone_dtoh(&self.w.slice(..t * k))?,
        ))
    }

    /// The MoE block of one layer over `t` rows: `x` is `(t, n_embd)`
    /// f32, `bo` receives `(t, n_embd)` f32.
    #[allow(clippy::too_many_arguments)]
    /// Scratch idle outside this block's own run: the routed experts'
    /// output rows, which other blocks of the layer may borrow.
    pub fn idle_region(&self) -> super::ple::Region {
        super::ple::Region {
            address: address(&self.dm),
            bytes: self.dm.len() * 4,
        }
    }

    pub fn forward(
        &mut self,
        device: &CudaDevice,
        w: &MoeWeights,
        experts: &PrefillLayer,
        next: Option<&PrefillLayer>,
        s: &GdnShapes,
        m: &MoeShapes,
        x: u64,
        t: usize,
        bo: u64,
    ) -> Result<()> {
        ensure!(
            (1..=self.cap).contains(&t),
            "chunk of {t} tokens, buffers hold {}",
            self.cap
        );
        ensure!(
            experts.blob_bytes <= self.ring.slot_bytes,
            "an expert blob of {} bytes does not fit a {}-byte ring slot",
            experts.blob_bytes,
            self.ring.slot_bytes
        );
        // SAFETY: a pure function of its arguments.
        ensure!(
            unsafe { ffi::neuron_prefill_experts_supported(experts.gu_type, experts.d_type) } != 0,
            "no fused prompt kernels for expert types {}/{}",
            experts.gu_type,
            experts.d_type
        );
        for p in [&w.shared_gate, &w.shared_up, &w.shared_down] {
            ensure!(
                p.ggml_type == GGML_Q8_0,
                "the shared expert's projections are type {}, the prompt path reads Q8_0",
                p.ggml_type
            );
        }
        let (n, k, rows) = (s.n_embd, m.k, t * m.k);
        let stream = device.cuda_stream().cu_stream() as *mut c_void;
        let main = device.cuda_stream().cu_stream();

        // ---- router: BF16 logits, then the top-10 of each row.
        // SAFETY (this block): every pointer is a live buffer sized in
        // `new` for `cap >= t` rows, and every launch is on `stream`.
        unsafe {
            check(
                ffi::neuron_prefill_to_bf16(
                    x as *const f32,
                    address(&self.x16) as *mut u16,
                    (t * n) as i64,
                    stream,
                ),
                "router input",
            )?;
        }
        gemm(
            device,
            Elem::Bf16,
            address(&self.x16),
            w.router.address(),
            address(&self.logits),
            t,
            m.experts,
            n,
        )?;
        // SAFETY: as above.
        unsafe {
            check(
                ffi::neuron_prefill_route(
                    address(&self.logits) as *const f32,
                    address(&self.ids) as *mut i32,
                    address(&self.w) as *mut f32,
                    t as i64,
                    m.experts as i64,
                    stream,
                ),
                "route",
            )?;
            check(
                ffi::neuron_prefill_quantize_act(
                    x as *const f32,
                    t as i64,
                    n as i64,
                    address(&self.xa) as *mut c_void,
                    stream,
                ),
                "expert input",
            )?;
        }

        // Which experts the chunk routes to: the block's one host wait.
        let ids = device.clone_dtoh(&self.ids.slice(..rows))?;
        let mut routed = vec![false; m.experts];
        for &e in &ids {
            *routed
                .get_mut(e as usize)
                .context("the router chose an expert out of range")? = true;
        }

        // ---- the peer card's experts: computed there, from the chunk's
        // rows, while this card runs the rest.
        let mut theirs = vec![false; m.experts];
        let peer = match &experts.peer {
            Some(p) => {
                for (e, mine) in theirs.iter_mut().enumerate() {
                    *mine = routed[e] && p.held[e];
                }
                if theirs.iter().any(|&b| b) {
                    if self.peer.is_none() {
                        self.peer = Some(PeerPrefill::open(p.handle, self.cap, m, s, experts)?);
                    }
                    self.peer.as_ref().map(|pp| pp.0)
                } else {
                    None
                }
            }
            None => None,
        };
        // With a peer, this card groups and combines over the routing
        // without the peer's pairs, so its batches run past the peer's
        // experts instead of ending at each one.
        // Every expert a pair names is routed, so "the peer holds it" picks
        // the same pairs as "the peer computes it in this chunk".
        let (ids_g, w_c) = if let (Some(_), Some(share)) = (peer, &experts.peer) {
            let layer = experts.layer;
            if self.held.len() <= layer {
                self.held.resize_with(layer + 1, || None);
            }
            if self.held[layer].is_none() {
                let bytes: Vec<u8> = share.held.iter().map(|&b| u8::from(b)).collect();
                let mut table = device.alloc_zeros::<u8>(bytes.len())?;
                device.memcpy_htod(&bytes, &mut table)?;
                self.held[layer] = Some(table);
            }
            let held = address(self.held[layer].as_ref().expect("made above"));
            // SAFETY: `ids`, `w` hold `rows` pairs and `ids_m`, `w_m` room
            // for as many; `held` one byte per expert; on `stream`.
            unsafe {
                check(
                    ffi::neuron_prefill_mask_theirs(
                        address(&self.ids) as *const i32,
                        address(&self.w) as *const f32,
                        held as *const u8,
                        address(&self.ids_m) as *mut i32,
                        address(&self.w_m) as *mut f32,
                        rows as i64,
                        m.experts as i32,
                        stream,
                    ),
                    "mask peer pairs",
                )?;
            }
            (address(&self.ids_m), address(&self.w_m))
        } else {
            (address(&self.ids), address(&self.w))
        };
        // SAFETY: `ids_g` holds `rows` pairs; the tables are sized for
        // `rows` over `m.experts`; on `stream`.
        unsafe {
            check(
                ffi::neuron_prefill_group(
                    ids_g as *const i32,
                    rows as i64,
                    k as i32,
                    m.experts as i32,
                    address(&self.group) as *mut c_void,
                    address(&self.slot) as *mut i32,
                    address(&self.src) as *mut i32,
                    stream,
                ),
                "group",
            )?;
        }
        if let Some(pp) = peer {
            let routed_bytes: Vec<u8> = routed.iter().map(|&b| u8::from(b)).collect();
            // SAFETY: `xa` holds `t` quantized rows, `ids` and `w` `t * k` entries on
            // this device, ready on `stream`; `routed_bytes` one byte per
            // expert; `t <= cap`, the peer's buffers' size.
            unsafe {
                check(
                    ffi::neuron_peer_prefill_launch(
                        pp,
                        experts.layer as i32,
                        address(&self.xa) as *const c_void,
                        address(&self.ids) as *const i32,
                        address(&self.w) as *const f32,
                        t as i64,
                        routed_bytes.as_ptr(),
                        experts.gu_type,
                        experts.d_type,
                        experts.gu_row,
                        experts.d_row,
                        experts.up_off,
                        experts.down_off,
                        stream,
                    ),
                    "peer experts",
                )?;
            }
        }

        // ---- the shared expert, queued before the routed experts so it
        // runs while the first copies land.
        self.shared_expert(device, w, s, m, x, t, stream)?;

        // ---- routed experts, in id order, a batch per launch. Experts
        // queued by the previous layer's `prefetch` are read where they
        // landed; any other copy is made here, at most half the ring per
        // batch, so the next batch's copies run while this one computes.
        // The peer's experts have no rows here.
        let layer = experts.layer;
        let per_batch_copies = (self.ring.len() / 2).max(1);
        let mut blobs: Vec<*const u8> = Vec::with_capacity(self.max_batch);
        let mut e = 0;
        while e < m.experts {
            while e < m.experts && !(routed[e] && !theirs[e]) {
                e += 1;
            }
            if e == m.experts {
                break;
            }
            blobs.clear();
            let e0 = e;
            // The ring slots this batch reads, in the order they were filled.
            let mut filled = Vec::new();
            let mut copies = 0;
            while e < m.experts && e - e0 < self.max_batch {
                if !routed[e] || theirs[e] {
                    // Never read (the expert has no rows), but the
                    // kernels' staged loads check every pointer of the
                    // batch is device memory: any slot will do.
                    blobs.push(self.ring.address(0) as *const u8);
                } else if let Some(address) = experts.resident[e] {
                    blobs.push(address as *const u8);
                } else if let Some(slot) = self.ring.take(layer, e, main)? {
                    filled.push(slot);
                    blobs.push(self.ring.address(slot) as *const u8);
                } else {
                    // A new copy takes the next slot in fill order, which must
                    // not be one this batch or a queued copy still holds.
                    // Counting is not enough: a queued copy nothing read is
                    // released out of order, so the next slot can be held
                    // while others are free. (A queue that blocks the batch's
                    // first expert cannot be read in order: give it up.)
                    if e == e0 && self.ring.holds(self.ring.next) {
                        self.ring.release_all(main)?;
                    }
                    if copies == per_batch_copies
                        || filled.contains(&self.ring.next)
                        || self.ring.holds(self.ring.next)
                    {
                        break;
                    }
                    let slot = self.ring.fill(experts, e)?;
                    copies += 1;
                    filled.push(slot);
                    blobs.push(self.ring.address(slot) as *const u8);
                }
                e += 1;
            }
            // One copy stream, in order: the batch's last copy covers
            // the others.
            if let Some(&last) = filled.last() {
                Ring::wait(main, self.ring.copied[last])?;
            }
            // SAFETY: `blobs` holds `e - e0` pointers, each a live blob
            // (tier slot or filled ring slot), or for an expert with no
            // rows any slot, never read; the buffers are sized for `cap` tokens.
            unsafe {
                check(
                    ffi::neuron_prefill_experts(
                        blobs.as_ptr(),
                        e0 as i32,
                        e as i32,
                        experts.gu_type,
                        experts.d_type,
                        experts.gu_row,
                        experts.d_row,
                        experts.up_off,
                        experts.down_off,
                        m.experts as i32,
                        rows as i64,
                        address(&self.group) as *const c_void,
                        address(&self.xa) as *const c_void,
                        address(&self.src) as *const i32,
                        address(&self.ha) as *mut c_void,
                        address(&self.dm) as *mut f32,
                        stream,
                    ),
                    "routed experts",
                )?;
            }
            for slot in filled {
                Ring::record(self.ring.used[slot], main)?;
            }
        }
        // Queued copies of this layer nothing read (experts the chunk did
        // not route to).
        self.ring.release_all(main)?;
        // The peer's sums come in on the copy stream as they land, after
        // this layer's expert copies and before the next layer's, so the
        // add reads them from this card's memory.
        if let Some(pp) = peer {
            // SAFETY: `pp` launched this layer above; the copy stream is
            // this device's and outlives the call.
            unsafe {
                check(
                    ffi::neuron_peer_prefill_pull(pp, self.ring.copy as *mut c_void),
                    "peer sums in",
                )?;
            }
        }
        if let Some(next) = next {
            self.prefetch(next, rows, m)?;
        }

        // SAFETY: as above.
        unsafe {
            check(
                ffi::neuron_prefill_moe_combine(
                    address(&self.dm) as *const f32,
                    address(&self.slot) as *const i32,
                    w_c as *const f32,
                    address(&self.shared) as *const f32,
                    address(&self.sg) as *const f32,
                    bo as *mut f32,
                    t as i64,
                    stream,
                ),
                "moe combine",
            )?;
        }
        if let Some(pp) = peer {
            // SAFETY: `bo` holds `t` rows on this device; the add waits
            // for the peer's launch above.
            unsafe {
                check(
                    ffi::neuron_peer_prefill_add(pp, bo as *mut f32, t as i64, stream),
                    "peer sums",
                )?;
            }
        }
        Ok(())
    }

    /// Queues copies of `next`'s experts ahead of its MoE block, so they
    /// land while the rest of that layer runs instead of after its
    /// routing is known: every expert this card would stream (neither in
    /// the tier nor the peer's), in id order, as far as the ring holds.
    /// Over a chunk of `rows` routed pairs this many, nearly every expert
    /// is routed; for a short chunk the guess is poor and the copies are
    /// left to the block itself. `NEURON_PREFILL_PREFETCH=0` turns it off.
    ///
    /// How far ahead depends on the chunk. A chunk of `DEEP_PREFETCH_TOKENS`
    /// or more routes nearly every expert, so the whole ring is worth
    /// filling while the next layer's mixer runs. A shorter one leaves
    /// more experts unrouted, and every guess it never reads is bandwidth
    /// taken from the copies it does need: on a 5090 a 4k chunk is
    /// link-bound, and filling 256 slots instead of 128 copied 2 GB more
    /// and ran ~60 ms slower, where a 16k chunk ran ~65 ms faster.
    fn prefetch(&mut self, next: &PrefillLayer, rows: usize, m: &MoeShapes) -> Result<()> {
        static OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("NEURON_PREFILL_PREFETCH").is_ok_and(|v| v == "0")
        });
        if *OFF || rows < 4 * m.experts || next.blob_bytes > self.ring.slot_bytes {
            return Ok(());
        }
        let depth = if rows >= DEEP_PREFETCH_TOKENS * m.k {
            self.ring.len()
        } else {
            self.ring.len().min(SHALLOW_PREFETCH_SLOTS)
        };
        for e in 0..m.experts {
            if self.ring.pending.len() >= depth {
                break;
            }
            let peer = next.peer.as_ref().is_some_and(|p| p.held[e]);
            if next.resident[e].is_none() && !peer {
                let slot = self.ring.fill(next, e)?;
                self.ring.pending.push_back((next.layer, e, slot));
            }
        }
        Ok(())
    }

    /// `shared = down(SiLU(gate x) * up x)` and its gate logit `sg = g . x`,
    /// over `t` rows. The combine applies the sigmoid.
    #[allow(clippy::too_many_arguments)]
    fn shared_expert(
        &mut self,
        device: &CudaDevice,
        w: &MoeWeights,
        s: &GdnShapes,
        m: &MoeShapes,
        x: u64,
        t: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let (n, ff) = (s.n_embd, m.n_ff);
        let dequant = |src: u64, values: usize, dst: u64| -> Result<()> {
            // SAFETY: `src` holds `values` Q8_0 values and `dst` room for
            // as many halves.
            check(
                unsafe {
                    ffi::neuron_prefill_dequant_q8_0_f16(
                        src as *const c_void,
                        values as i64,
                        dst as *mut u16,
                        stream,
                    )
                },
                "shared expert dequant",
            )
        };
        // SAFETY: `x` holds `t * n` floats, `xh` room for as many halves.
        check(
            unsafe {
                ffi::neuron_prefill_to_f16(
                    x as *const f32,
                    address(&self.xh) as *mut u16,
                    (t * n) as i64,
                    stream,
                )
            },
            "shared expert input",
        )?;
        // One scratch serves all three projections: each dequant is
        // queued after the GEMM that read the previous one.
        let wq = address(&self.wq);
        dequant(w.shared_gate.address(), n * ff, wq)?;
        gemm(
            device,
            Elem::F16,
            address(&self.xh),
            wq,
            address(&self.gate),
            t,
            ff,
            n,
        )?;
        dequant(w.shared_up.address(), n * ff, wq)?;
        gemm(
            device,
            Elem::F16,
            address(&self.xh),
            wq,
            address(&self.up),
            t,
            ff,
            n,
        )?;
        // SAFETY: `gate` and `up` hold `t * ff` floats, `h16` as many halves.
        check(
            unsafe {
                ffi::neuron_prefill_swiglu_pair(
                    address(&self.gate) as *const f32,
                    address(&self.up) as *const f32,
                    address(&self.h16) as *mut u16,
                    t as i64,
                    stream,
                )
            },
            "shared expert swiglu",
        )?;
        dequant(w.shared_down.address(), ff * n, wq)?;
        gemm(
            device,
            Elem::F16,
            address(&self.h16),
            wq,
            address(&self.shared),
            t,
            n,
            ff,
        )?;
        // The gate logit, `t x 1`, from the BF16 router input.
        gemm(
            device,
            Elem::Bf16,
            address(&self.x16),
            w.shared_scale.address(),
            address(&self.sg),
            t,
            1,
            n,
        )?;
        Ok(())
    }
}

/// A peer card's share of the prompt path's experts (`neuron_peer_prefill_*`):
/// per layer it takes the chunk's rows, runs the fused prompt kernels over
/// the routed experts it holds, and returns one weighted sum per token.
struct PeerPrefill(*mut c_void);

// SAFETY: used only from the device worker that owns the decoder; the
// shim sets the device it needs on every call.
unsafe impl Send for PeerPrefill {}

impl PeerPrefill {
    fn open(
        peer: *mut c_void,
        cap: usize,
        m: &MoeShapes,
        s: &GdnShapes,
        experts: &PrefillLayer,
    ) -> Result<Self> {
        // SAFETY: `peer` is a live peer tier; the rest are sizes.
        let handle = unsafe {
            ffi::neuron_peer_prefill_open(
                peer,
                cap as i64,
                m.k as i32,
                s.n_embd as i64,
                m.n_ff as i64,
                m.experts as i32,
                experts.gu_type,
                experts.d_type,
            )
        };
        ensure!(
            !handle.is_null(),
            "the peer card's share of the prompt path could not be opened"
        );
        Ok(Self(handle))
    }
}

impl Drop for PeerPrefill {
    fn drop(&mut self) {
        // SAFETY: opened by `neuron_peer_prefill_open`, closed once; the
        // close waits for the peer's stream.
        unsafe { ffi::neuron_peer_prefill_close(self.0) };
    }
}
