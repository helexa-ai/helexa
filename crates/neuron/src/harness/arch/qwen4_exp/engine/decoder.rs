//! The native decode step (#427): every layer of the model for one token,
//! over buffers allocated once.
//!
//! A step is the embedding, the layers before PLE, the PLE block, the
//! layers from PLE on, the final mixer and the LM head: fixed work over
//! fixed addresses, with the token, its position and its n-gram rows
//! read from pinned host memory at the start of the step, so the whole
//! step is captured as one CUDA graph and replayed. Only the n-gram hash
//! and the table read stay on the host, between steps.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::cuda_backend::cudarc::driver::{CudaGraph, CudaSlice, DevicePtr, sys};
use candle_core::{CudaDevice, Storage, Tensor};

use super::attn::{self, AttnCache, AttnScratch, AttnShapes, AttnWeights};
use super::branch::Branch;
use super::gdn::{self, GdnScratch, GdnShapes, GdnState, GdnWeights, PendingWrite, check};
use super::moe::{self, MoeScratch, MoeShapes, MoeWeights};
use super::ple::PleNative;
use super::prefill_gdn::PrefillGdn;
use super::prefill_hc::ChunkHc;
use super::prefill_moe::PrefillMoe;
use super::prefill_qsa::PrefillQsa;
use super::scratch::Carve;
use super::weights::{DeviceTensor, GGML_Q6_K, Gguf};
use crate::cuda::strata as ffi;
use crate::harness::arch::qwen4_exp::config::TextConfig;
use crate::harness::arch::qwen4_exp::native_experts::{GgufExpertSource, trim_default_pool};
use crate::harness::sampler::{GreedyPick, PenaltyOp};

/// Positions are written for every query-head row the rotary reads.
const POSITION_SLOTS: usize = 32;
/// QSA's step: pos, n_kv, completed blocks, selection width.
const QSA_STEP_SLOTS: usize = 4;
/// The step buffer: `POSITION_SLOTS` positions, the token id, QSA's step.
const STEP_SLOTS: usize = QSA_STEP_AT + QSA_STEP_SLOTS;
/// Where QSA's step starts in the step buffer, in i32s. Kept 16-byte
/// aligned for the kernels that read it as a vector.
const QSA_STEP_AT: usize = POSITION_SLOTS + 4;

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

enum Mixer {
    Linear(GdnWeights, GdnState),
    Full(AttnWeights, AttnCache),
}

struct Layer {
    mixer: Mixer,
    moe: MoeWeights,
}

impl Layer {
    /// The address of the mixer half's hyper-connection norm weights.
    fn mixer_norm(&self) -> u64 {
        match &self.mixer {
            Mixer::Linear(w, _) => w.hc().norm.address(),
            Mixer::Full(w, _) => w.hc().norm.address(),
        }
    }
}

/// Weights the engine reads from candle's model instead of loading its
/// own: the embedding and the LM head, both `(vocab, hidden)` BF16.
pub struct SharedWeights {
    pub embed: Tensor,
    pub head: Tensor,
}

/// The LM head, in the form the engine runs it.
enum Head {
    /// Read with the BF16 GEMV: candle's own tensor, or an upload.
    Bf16(DeviceTensor),
    /// The GGUF's Q6_K, against the mixer output quantized to q8_1 in
    /// `xq`.
    Q6K { w: DeviceTensor, xq: CudaSlice<u8> },
}

/// The prompt path's chunk buffers (#428), allocated on the first prefill.
struct Prefill {
    cap: usize,
    hc: ChunkHc,
    gdn: PrefillGdn,
    qsa: PrefillQsa,
    moe: PrefillMoe,
    /// The region `gdn`, `qsa` and `moe` carve their large buffers from:
    /// a layer is one kind of attention or the other, and its MoE half
    /// runs after its attention half, so they take turns with it.
    _shared: CudaSlice<u8>,
    /// The chunk's residual, `[t][hc * n_embd]`.
    r: CudaSlice<f32>,
    ids: CudaSlice<i32>,
}

/// Pinned host memory the step inputs are copied from.
struct HostStep(*mut i32);

// SAFETY: plain host memory, written by the device worker between steps.
unsafe impl Send for HostStep {}

impl Drop for HostStep {
    fn drop(&mut self) {
        // SAFETY: allocated by `neuron_strata_pinned_alloc`, freed once.
        unsafe { ffi::neuron_strata_pinned_free(self.0.cast()) };
    }
}

/// Pinned host memory a kernel reads or writes in place (every
/// `cudaHostAlloc` allocation is mapped under unified addressing).
struct Pinned {
    at: *mut c_void,
    bytes: usize,
}

// SAFETY: plain host memory, touched by the device worker between steps.
unsafe impl Send for Pinned {}

impl Pinned {
    fn new(bytes: usize) -> Result<Self> {
        // SAFETY: returns null or `bytes` of pinned host memory.
        let at = unsafe { ffi::neuron_strata_pinned_alloc(bytes) };
        ensure!(!at.is_null(), "cannot pin {bytes} bytes");
        Ok(Self { at, bytes })
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by `neuron_strata_pinned_alloc`, freed once.
        unsafe { ffi::neuron_strata_pinned_free(self.at) };
    }
}

/// A captured segment.
struct Graph(CudaGraph);

// SAFETY: a graph is launched only from the device worker that owns the
// decoder, on the stream it was captured on.
unsafe impl Send for Graph {}

pub struct NativeDecoder {
    /// The captured step, once a warm step has run.
    graph: Option<Graph>,
    warmed: bool,
    ple: PleNative,
    device: CudaDevice,
    s: GdnShapes,
    a: AttnShapes,
    m: MoeShapes,
    layers: Vec<Layer>,
    ple_layer: usize,
    experts: Arc<GgufExpertSource>,
    gdn_sc: GdnScratch,
    attn_sc: AttnScratch,
    moe_sc: MoeScratch,
    /// The second stream the halves fork their independent work onto
    /// (`None` with `NEURON_BRANCH=0`).
    branch: Option<Branch>,
    embed: DeviceTensor,
    embed_row: CudaSlice<f32>,
    mixer_norm: DeviceTensor,
    mixer_down: DeviceTensor,
    mixer_up: DeviceTensor,
    mixer_ws: CudaSlice<u8>,
    mixed: CudaSlice<f32>,
    unused_inject: CudaSlice<f32>,
    head: Head,
    logits: CudaSlice<f32>,
    /// The residual, updated in place: each half-layer's write is made
    /// by the next half's read (see `gdn::PendingWrite`).
    residual: CudaSlice<f32>,
    step: CudaSlice<i32>,
    host_step: HostStep,
    /// A greedy pick's penalty program and its token, read and written
    /// by the pick kernel in place.
    pick_ops: Pinned,
    pick_out: Pinned,
    vocab: usize,
    prefill: Option<Prefill>,
    /// Prompt buffers' sizes besides the ring, `(cap, bytes)` by `cap`:
    /// measured at load ([`Self::calibrate_prefill`]) and by each prompt
    /// since. A prompt's borrowing is interpolated from them (#433).
    prefill_sizes: Vec<(usize, u64)>,
    /// An image prompt's M-RoPE positions, `[max_len][3]` (t, h, w),
    /// allocated by the first one.
    mrope: Option<CudaSlice<i32>>,
    /// The state at the last prompt's cut, from [`Self::prefill_cut`].
    cut: Option<CutState>,
}

/// The sequence's state at a cut inside a prompt, copied aside as the
/// prompt's single pass goes by it: what a prefix snapshot of the
/// prompt's first `at` cells holds. Attention keeps every cell, so only
/// the state a later token overwrites is copied: each linear-attention
/// layer's conv and recurrence, and PLE's conv history.
struct CutState {
    at: usize,
    linear: Vec<Option<GdnState>>,
    ple: CudaSlice<f32>,
}

/// What an image prompt adds to [`NativeDecoder::prefill_with_images`].
pub struct PromptImages<'a> {
    /// Every prompt token's place on the M-RoPE axes, (t, h, w).
    pub axes: &'a [[i32; 3]],
    /// The tower's rows for the prompt's image tokens, in order:
    /// `[n][n_embd]` f32, contiguous, on the engine's device.
    pub embeds: &'a Tensor,
    /// The placeholder the rows replace.
    pub token_id: u32,
}

/// Strata's M-RoPE table, installed for this device while alive. Every
/// rotary kernel launched meanwhile reads its position as a cell index
/// into the table; kernels take the pointer at launch, so dropping the
/// guard (on every path) leaves later launches, and the decode graph
/// captured after the prompt, on plain positions.
struct MropeInstalled;

impl MropeInstalled {
    fn install(table: &CudaSlice<i32>) -> Self {
        // SAFETY: the table outlives every launch that reads it: it is
        // the decoder's, and only replaced by a later image prompt,
        // whose copy is ordered after these launches on the stream.
        unsafe { ffi::neuron_mrope_table_set(address(table) as *const i32) };
        Self
    }
}

impl Drop for MropeInstalled {
    fn drop(&mut self) {
        // SAFETY: null is the documented "no table".
        unsafe { ffi::neuron_mrope_table_set(std::ptr::null()) };
    }
}

fn row_bytes(ggml_type: u32, n: u64) -> usize {
    // SAFETY: a pure function of its arguments.
    unsafe { ffi::neuron_strata_row_bytes(ggml_type as i32, n as i64) }
}

/// Records that prompt buffers for `cap` tokens took `bytes`.
fn note_prefill_size(sizes: &mut Vec<(usize, u64)>, cap: usize, bytes: u64) {
    match sizes.binary_search_by_key(&cap, |&(c, _)| c) {
        Ok(i) => sizes[i].1 = bytes,
        Err(i) => sizes.insert(i, (cap, bytes)),
    }
}

/// The bytes prompt buffers for `cap` tokens take, besides the ring:
/// linear between the measured sizes either side, along the nearest two
/// beyond them, and per token from the one size there is.
fn prefill_estimate(sizes: &[(usize, u64)], cap: usize) -> u64 {
    // 16k tokens took 6.4 GB besides the ring on Qwen3.8-Flash-Next.
    const UNMEASURED_PER_TOKEN: u64 = 400 << 10;
    let line = |(c0, b0): (usize, u64), (c1, b1): (usize, u64)| {
        let slope = (b1 as f64 - b0 as f64) / (c1 as f64 - c0 as f64);
        (b0 as f64 + slope * (cap as f64 - c0 as f64)).max(0.0) as u64
    };
    match sizes {
        [] => UNMEASURED_PER_TOKEN * cap as u64,
        [(c, b)] => b * cap as u64 / (*c).max(1) as u64,
        _ => {
            let i = sizes.partition_point(|&(c, _)| c < cap);
            if sizes.get(i).is_some_and(|&(c, _)| c == cap) {
                return sizes[i].1;
            }
            let i = i.clamp(1, sizes.len() - 1);
            line(sizes[i - 1], sizes[i])
        }
    }
}

impl NativeDecoder {
    /// Loads every layer from the GGUF. `experts` must route on the
    /// device; `max_len` sizes the attention caches.
    pub fn load(
        gguf: &Gguf,
        cfg: &TextConfig,
        experts: Arc<GgufExpertSource>,
        max_len: usize,
        shared: Option<SharedWeights>,
    ) -> Result<Self> {
        gdn::configure();
        let device = gguf.device().clone();
        let s = gdn::shapes(cfg)?;
        let a = attn::shapes(cfg, max_len)?;
        let m = moe::shapes(cfg)?;
        ensure!(
            a.heads <= POSITION_SLOTS,
            "more query heads than position slots"
        );
        let ple_layers = cfg.ple_layers();
        ensure!(
            ple_layers.len() == 1,
            "the engine expects exactly one PLE layer"
        );
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, kind) in cfg
            .layer_types
            .iter()
            .enumerate()
            .take(cfg.num_hidden_layers)
        {
            let mixer = match kind.as_str() {
                "linear_attention" => Mixer::Linear(
                    GdnWeights::load(gguf, i, &s)?,
                    GdnState::zeroed(&device, &s)?,
                ),
                "full_attention" => Mixer::Full(
                    AttnWeights::load(gguf, i, &s, &a)?,
                    AttnCache::new(&device, &a)?,
                ),
                other => bail!("layer {i}: unknown layer type {other}"),
            };
            layers.push(Layer {
                mixer,
                moe: MoeWeights::load(gguf, i, &s, &m)?,
            });
        }
        // The head in the GGUF's own Q6_K where it has it (Strata's form,
        // under half the bytes of a BF16 copy); BF16 otherwise, or with
        // NEURON_HEAD_Q6K=0 for an A/B.
        let q6k_head = gguf.ggml_type("output.weight")? == GGML_Q6_K
            && std::env::var("NEURON_HEAD_Q6K").as_deref() != Ok("0");
        let (embed, head) = match shared {
            // Candle's own BF16 embedding and LM head, read in place: the
            // checkpoint's values, and no second copy on the card.
            Some(w) => {
                let dims = vec![s.n_embd as u64, cfg.vocab_size as u64];
                let head = if q6k_head {
                    gguf.upload_raw("output.weight", row_bytes)?
                } else {
                    DeviceTensor::from_tensor(w.head, dims.clone())?
                };
                (DeviceTensor::from_tensor(w.embed, dims)?, head)
            }
            None => (
                gguf.upload_raw("token_embd.weight", row_bytes)?,
                if q6k_head {
                    gguf.upload_raw("output.weight", row_bytes)?
                } else {
                    gguf.upload_bf16("output.weight")?
                },
            ),
        };
        gguf.log_uploads();
        ensure!(
            embed.dims == [s.n_embd as u64, cfg.vocab_size as u64],
            "token_embd is {:?}",
            embed.dims
        );
        ensure!(
            head.dims == [s.n_embd as u64, cfg.vocab_size as u64],
            "output is {:?}",
            head.dims
        );
        let head = if q6k_head {
            ensure!(
                s.n_embd.is_multiple_of(256),
                "a Q6_K head needs a multiple of 256 inputs"
            );
            Head::Q6K {
                w: head,
                xq: device.alloc_zeros::<u8>(s.n_embd / 32 * 36)?,
            }
        } else {
            Head::Bf16(head)
        };
        // SAFETY: a pure function of its arguments.
        let gr_bytes =
            unsafe { ffi::neuron_gr_workspace_bytes(s.n_embd as i64, s.hc as i64, s.hc_lr as i64) };
        // SAFETY: returns null or STEP_SLOTS i32 of pinned host memory.
        let host = unsafe { ffi::neuron_strata_pinned_alloc(STEP_SLOTS * 4) }.cast::<i32>();
        ensure!(!host.is_null(), "cannot pin the step buffer");
        let wide = s.hc * s.n_embd;
        Ok(Self {
            graph: None,
            warmed: false,
            gdn_sc: GdnScratch::new(&device, &s)?,
            attn_sc: AttnScratch::new(&device, &s, &a)?,
            moe_sc: MoeScratch::new(&device, &s, &m)?,
            branch: Branch::new(&device)?,
            embed,
            embed_row: device.alloc_zeros::<f32>(s.n_embd)?,
            mixer_norm: gguf.upload_f32("output_hc_norm.weight")?,
            mixer_down: gguf.upload_bf16("output_hc_down.weight")?,
            mixer_up: gguf.upload_bf16("output_hc_up.weight")?,
            mixer_ws: device.alloc_zeros::<u8>(gr_bytes)?,
            mixed: device.alloc_zeros::<f32>(s.n_embd)?,
            unused_inject: device.alloc_zeros::<f32>(s.hc)?,
            head,
            logits: device.alloc_zeros::<f32>(cfg.vocab_size)?,
            residual: device.alloc_zeros::<f32>(wide)?,
            step: device.alloc_zeros::<i32>(STEP_SLOTS)?,
            host_step: HostStep(host),
            pick_ops: Pinned::new(64 * std::mem::size_of::<PenaltyOp>())?,
            pick_out: Pinned::new(4)?,
            vocab: cfg.vocab_size,
            prefill: None,
            cut: None,
            prefill_sizes: Vec::new(),
            mrope: None,
            ple: PleNative::load(gguf, ple_layers[0], &s)?,
            ple_layer: ple_layers[0],
            device,
            s,
            a,
            m,
            layers,
            experts,
        })
    }

    /// Whether the engine holds its own LM head rather than reading
    /// candle's: then candle's goes when its layers do.
    pub fn owns_head(&self) -> bool {
        matches!(self.head, Head::Q6K { .. })
    }

    pub fn stream(&self) -> *mut c_void {
        self.device.cuda_stream().cu_stream() as *mut c_void
    }

    /// Where the step's n-gram rows go (`n_embd` f32): written by the
    /// caller between steps, with [`Self::set_step`].
    pub fn ple_input(&mut self) -> &mut [f32] {
        self.ple.input()
    }

    pub fn shapes(&self) -> (GdnShapes, AttnShapes, MoeShapes) {
        (self.s, self.a, self.m)
    }

    /// Writes the step's inputs to the pinned buffer. Must come before
    /// `segment_head` and after the previous step's logits were read.
    pub fn set_step(&mut self, token: u32, pos: usize) -> Result<()> {
        ensure!(
            pos < self.a.max_len,
            "position {pos} is past the {}-position cache",
            self.a.max_len
        );
        // SAFETY: the buffer holds STEP_SLOTS i32, and no copy from it is
        // in flight (the previous step's logits were read).
        let host = unsafe { std::slice::from_raw_parts_mut(self.host_step.0, STEP_SLOTS) };
        // Rotary positions are the text axis: the index, shifted by what
        // an image left behind.
        host[..POSITION_SLOTS].fill(pos as i32 + self.a.rope_delta);
        host[POSITION_SLOTS] = token as i32;
        // Strata's `qsa_step_write`: every count derived from `pos` here,
        // in one place.
        let n_kv = pos + 1;
        host[QSA_STEP_AT..STEP_SLOTS].copy_from_slice(&[
            pos as i32,
            n_kv as i32,
            (n_kv / attn::BLOCK) as i32,
            n_kv.min(self.a.cap) as i32,
        ]);
        Ok(())
    }

    /// The host-side tier work between steps: what the experts learned
    /// from the last step, and admissions.
    pub fn adapt(&self) -> Result<()> {
        self.experts.restore().context("refill the expert cache")?;
        for l in 0..self.layers.len() {
            self.experts.adapt(l)?;
        }
        Ok(())
    }

    /// After a replay: the usage copies it made are this step's.
    pub fn usage_replayed(&self) {
        for l in 0..self.layers.len() {
            self.experts.usage_replayed(l);
        }
    }

    /// Layer `i`, making `pending` (the previous layer's last write) as
    /// it reads; returns its own last write.
    fn run_layer(&mut self, i: usize, pending: Option<PendingWrite>) -> Result<PendingWrite> {
        let stream = self.stream();
        let r = address(&self.residual);
        let positions = address(&self.step);
        let qsa_step = positions + (QSA_STEP_AT * 4) as u64;
        let layer = &mut self.layers[i];
        let mixed = match &mut layer.mixer {
            Mixer::Linear(w, state) => gdn::forward(
                w,
                state,
                &mut self.gdn_sc,
                &self.s,
                pending,
                r,
                self.branch.as_ref(),
                stream,
            )?,
            Mixer::Full(w, cache) => attn::forward(
                w,
                cache,
                &mut self.attn_sc,
                &self.s,
                &self.a,
                positions,
                qsa_step,
                pending,
                r,
                self.branch.as_ref(),
                stream,
            )?,
        };
        moe::forward(
            &layer.moe,
            &self.experts,
            i,
            &mut self.moe_sc,
            &self.s,
            &self.m,
            Some(mixed),
            r,
            stream,
            self.branch.as_ref(),
        )
    }

    /// Layers `range`, the last one's write made into the residual.
    fn run_layers(&mut self, range: std::ops::Range<usize>) -> Result<()> {
        let mut pending = None;
        for i in range {
            pending = Some(
                self.run_layer(i, pending)
                    .with_context(|| format!("layer {i}"))?,
            );
        }
        if let Some(p) = pending {
            // SAFETY: the residual and the pending half's buffers are
            // live, sized for this model; the launch is on the stream.
            unsafe { p.write(&self.s, address(&self.residual), self.stream())? };
        }
        Ok(())
    }

    /// The step, eagerly: [`Self::set_step`] and [`Self::ple_input`]
    /// must have been written.
    pub fn segment(&mut self) -> Result<()> {
        self.segment_head()?;
        self.ple
            .forward(address(&self.residual), self.stream())
            .with_context(|| format!("PLE (layer {})", self.ple_layer))?;
        self.segment_tail()
    }

    /// The step inputs, the embedding into every stream, and the layers
    /// before the PLE layer.
    fn segment_head(&mut self) -> Result<()> {
        let stream = self.stream();
        // SAFETY: the pinned source holds STEP_SLOTS i32 and the device
        // buffer as many; both live as long as `self`.
        let status = unsafe {
            ffi::neuron_strata_copy_to_device(
                address(&self.step) as *mut c_void,
                self.host_step.0.cast(),
                STEP_SLOTS * 4,
                stream,
            )
        };
        ensure!(
            status == 0,
            "step input copy failed with CUDA status {status}"
        );
        let (n_embd, hc) = (self.s.n_embd, self.s.hc);
        let token = address(&self.step) + (POSITION_SLOTS * 4) as u64;
        // SAFETY: the table holds `vocab` rows; `token` is one device id;
        // the outputs are sized for one row and `hc` copies of it.
        unsafe {
            check(
                ffi::neuron_embed_rows(
                    self.embed.ggml_type as i32,
                    self.embed.address() as *const c_void,
                    if self.embed.ggml_type == super::weights::GGML_BF16 {
                        n_embd * 2
                    } else {
                        row_bytes(self.embed.ggml_type, n_embd as u64)
                    },
                    token as *const i32,
                    1,
                    n_embd as i64,
                    address(&self.embed_row) as *mut f32,
                    stream,
                ),
                "embedding",
            )?;
            check(
                ffi::neuron_repeat_row(
                    address(&self.embed_row) as *const f32,
                    address(&self.residual) as *mut f32,
                    n_embd as i32,
                    hc as i32,
                    stream,
                ),
                "embedding into the streams",
            )?;
        }
        self.run_layers(0..self.ple_layer)
    }

    /// The step, from its graph: captured on first use after a warm
    /// eager step (which sizes every buffer the step touches), then
    /// replayed. The first call of all runs it eagerly.
    pub fn run_step(&mut self) -> Result<()> {
        if !self.warmed {
            self.segment()?;
            self.warmed = true;
            return Ok(());
        }
        if self.graph.is_none() {
            let stream = self.device.cuda_stream();
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let ran = self.segment();
            let graph = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            ran.context("while capturing")?;
            self.graph = Some(Graph(graph?.context("capture produced no graph")?));
        }
        self.graph.as_ref().expect("captured above").0.launch()?;
        self.usage_replayed();
        Ok(())
    }

    /// The layers from the PLE layer on, the final mixer and the LM head,
    /// into the logits buffer.
    fn segment_tail(&mut self) -> Result<()> {
        self.run_layers(self.ple_layer..self.layers.len())?;
        self.head(address(&self.residual))
    }

    /// The final mixer and the LM head over one residual row
    /// (`hc * n_embd` f32), into the logits buffer.
    fn head(&mut self, residual: u64) -> Result<()> {
        let stream = self.stream();
        let s = self.s;
        // SAFETY: as in the layers; a null injection is the final
        // mixer's, which collapses the streams without a write-back.
        unsafe {
            check(
                ffi::neuron_gr_read(
                    residual as *const f32,
                    self.mixer_norm.address() as *const f32,
                    self.mixer_down.address() as *const u16,
                    self.mixer_up.address() as *const u16,
                    std::ptr::null(),
                    s.eps,
                    s.n_embd as i64,
                    s.hc as i64,
                    s.hc_lr as i64,
                    address(&self.mixer_ws) as *mut c_void,
                    address(&self.mixed) as *mut f32,
                    address(&self.unused_inject) as *mut f32,
                    stream,
                ),
                "final mixer",
            )?;
            let status = match &self.head {
                Head::Bf16(w) => ffi::neuron_bf16_gemv(
                    address(&self.mixed) as *const f32,
                    w.address() as *const u16,
                    address(&self.logits) as *mut f32,
                    s.n_embd as i64,
                    self.vocab as i64,
                    stream,
                ),
                Head::Q6K { w, xq } => ffi::neuron_head_q6k(
                    address(&self.mixed) as *const f32,
                    w.address() as *const c_void,
                    address(xq) as *mut c_void,
                    address(&self.logits) as *mut f32,
                    s.n_embd as i64,
                    self.vocab as i64,
                    stream,
                ),
            };
            check(status, "lm head")?;
        }
        Ok(())
    }

    /// Prefills `ids` at cells `pos0 ..` on the prompt kernels (#428), in
    /// chunks of at most `chunk` tokens, from the state the engine holds
    /// at `pos0` (zeroed, after [`Self::reset`], for a new sequence).
    /// `ngram` holds the tokens' n-gram rows, `[len][n_embd]` f32 on this
    /// device. The last token's logits land in the logits buffer.
    ///
    /// Text only: a sequence with an image (a rope delta) is refused;
    /// an image prompt goes through [`Self::prefill_with_images`].
    pub fn prefill(
        &mut self,
        ids: &[u32],
        pos0: usize,
        ngram: &Tensor,
        chunk: usize,
    ) -> Result<()> {
        self.prefill_inner(ids, pos0, ngram, chunk, None, None)
    }

    /// [`Self::prefill`] in one pass, keeping the state at `cut` tokens
    /// into `ids` aside, for a prefix snapshot of `pos0 + cut` cells
    /// ([`Self::cut_len`] and the `export_cut_*` methods). Prefilling the
    /// two parts in turn costs a second pass over every layer, whose
    /// experts the first pass's lending left mostly off the card.
    pub fn prefill_cut(
        &mut self,
        ids: &[u32],
        pos0: usize,
        ngram: &Tensor,
        chunk: usize,
        cut: usize,
    ) -> Result<()> {
        ensure!(
            cut > 0 && cut < ids.len(),
            "a cut at {cut} of {} tokens",
            ids.len()
        );
        self.cut = None;
        let mut linear = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            linear.push(match &layer.mixer {
                Mixer::Linear(_, st) => Some(GdnState {
                    recurrent: self.device.alloc_zeros::<f32>(st.recurrent.len())?,
                    conv: self.device.alloc_zeros::<f32>(st.conv.len())?,
                }),
                Mixer::Full(..) => None,
            });
        }
        let mut state = CutState {
            at: pos0 + cut,
            linear,
            ple: self.ple.alloc_history(&self.device)?,
        };
        self.prefill_inner(ids, pos0, ngram, chunk, None, Some((cut, &mut state)))?;
        self.cut = Some(state);
        Ok(())
    }

    /// The cells the last [`Self::prefill_cut`] kept a state for.
    pub fn cut_len(&self) -> Option<usize> {
        self.cut.as_ref().map(|c| c.at)
    }

    /// Drops the state kept at a cut.
    pub fn clear_cut(&mut self) {
        self.cut = None;
    }

    /// [`Self::prefill`] for a prompt with images, from cell 0 of a reset
    /// engine (#428): the tower's rows replace the image tokens'
    /// embeddings, and every rotary in the prompt (queries, keys, the
    /// indexer's queries and its pooled blocks) turns at the tokens'
    /// M-RoPE positions, through Strata's table. The decode that follows
    /// takes the text axis' shift with [`Self::set_rope_delta`].
    pub fn prefill_with_images(
        &mut self,
        ids: &[u32],
        ngram: &Tensor,
        chunk: usize,
        images: &PromptImages<'_>,
    ) -> Result<()> {
        ensure!(
            images.axes.len() == ids.len(),
            "{} M-RoPE positions for {} tokens",
            images.axes.len(),
            ids.len()
        );
        let n_image = ids.iter().filter(|&&t| t == images.token_id).count();
        ensure!(
            images.embeds.dims() == [n_image, self.s.n_embd]
                && images.embeds.dtype() == candle_core::DType::F32
                && images.embeds.is_contiguous(),
            "image rows are {:?} {:?}, expected {n_image} contiguous f32 rows of {}",
            images.embeds.shape(),
            images.embeds.dtype(),
            self.s.n_embd
        );
        ensure!(
            ids.len() <= self.a.max_len,
            "{} tokens past the {}-cell cache",
            ids.len(),
            self.a.max_len
        );
        let table = match &mut self.mrope {
            Some(t) => t,
            None => self
                .mrope
                .insert(self.device.alloc_zeros(self.a.max_len * 3)?),
        };
        let flat: Vec<i32> = images.axes.iter().flatten().copied().collect();
        self.device
            .memcpy_htod(&flat, &mut table.slice_mut(..flat.len()))?;
        let _installed = MropeInstalled::install(table);
        self.prefill_inner(ids, 0, ngram, chunk, Some(images), None)
    }

    fn prefill_inner(
        &mut self,
        ids: &[u32],
        pos0: usize,
        ngram: &Tensor,
        chunk: usize,
        images: Option<&PromptImages<'_>>,
        cut: Option<(usize, &mut CutState)>,
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "an empty prefill");
        ensure!(self.a.rope_delta == 0, "the native prefill takes text only");
        ensure!(
            pos0 + ids.len() <= self.a.max_len,
            "cells {pos0}..{} past the {}-cell cache",
            pos0 + ids.len(),
            self.a.max_len
        );
        let rows = {
            let (storage, layout) = ngram.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                bail!("the n-gram rows must be on the engine's device");
            };
            ensure!(
                layout.is_contiguous() && ngram.elem_count() == ids.len() * self.s.n_embd,
                "the n-gram rows are {:?}, expected {} contiguous rows of {}",
                ngram.shape(),
                ids.len(),
                self.s.n_embd
            );
            let slice = storage.as_cuda_slice::<f32>()?;
            address(slice) + (layout.start_offset() * 4) as u64
        };
        let want = chunk.max(1).min(ids.len()).max(64);
        if self.prefill.as_ref().is_none_or(|p| p.cap < want) {
            // Free the old buffers before the new ones are taken.
            self.prefill = None;
            self.prefill = Some(self.prefill_buffers_borrowed(want)?);
        }
        let ran = self.prefill_chunks(ids, pos0, rows, images, cut);
        // The buffers are a prompt's alone. The expert cache gets back
        // what it lent them at the next step's `adapt` (#433), after the
        // first token rather than before it.
        self.prefill = None;
        ran
    }

    fn prefill_chunks(
        &mut self,
        ids: &[u32],
        pos0: usize,
        rows: u64,
        images: Option<&PromptImages<'_>>,
        mut cut: Option<(usize, &mut CutState)>,
    ) -> Result<()> {
        let cap = self.prefill.as_ref().context("no prompt buffers")?.cap;
        let images = match images {
            Some(i) => Some((i, image_address(i.embeds)?)),
            None => None,
        };
        let (mut start, mut image_row) = (0, 0);
        while start < ids.len() {
            let t = cap.min(ids.len() - start);
            let row = rows + (start * self.s.n_embd * 4) as u64;
            let chunk_ids = &ids[start..start + t];
            let splice = images.map(|(i, at)| ImageRows {
                token_id: i.token_id,
                at: at + (image_row * self.s.n_embd * 4) as u64,
            });
            // The chunk the cut falls in takes it, relative to its start.
            let here = cut
                .as_mut()
                .filter(|(k, _)| (start..start + t).contains(k))
                .map(|(k, st)| (*k - start, &mut **st));
            self.prefill_chunk(chunk_ids, pos0 + start, row, splice, here)
                .with_context(|| format!("prompt chunk at cell {}", pos0 + start))?;
            if let Some(s) = splice {
                image_row += chunk_ids.iter().filter(|&&t| t == s.token_id).count();
            }
            start += t;
        }
        Ok(())
    }

    /// Makes at least `bytes` free on the card, borrowing from the expert
    /// cache what is missing (#433): for work outside the engine's prompt
    /// path that needs room, such as encoding a prompt's images. What is
    /// lent comes back after the next prompt, or with [`Self::give_back`].
    pub fn borrow(&self, bytes: u64) -> Result<()> {
        let free = self.free_bytes()?;
        if bytes > free {
            self.experts.lend(bytes - free)?;
        }
        Ok(())
    }

    /// Lends `bytes` more of the expert cache, past what is free; returns
    /// what it lent (0 once there is nothing left).
    pub fn borrow_more(&self, bytes: u64) -> Result<u64> {
        Ok(self.experts.lend(bytes)?)
    }

    /// Moves the embedding into mapped host memory (#433), returning the
    /// bytes it held on the card. A step reads one row of it and a
    /// prompt a row per token, which the bus carries in microseconds and
    /// milliseconds; the 1.3 GB it held on the card hold experts instead.
    /// Before the first step: a captured graph holds the old address.
    pub fn embedding_to_host(&mut self) -> Result<u64> {
        ensure!(
            self.graph.is_none(),
            "the embedding moves before a step is captured"
        );
        let bytes = self.embed.bytes()? as u64;
        self.embed = self.embed.to_mapped_host(&self.device)?;
        Ok(bytes)
    }

    /// Sizes the routed experts' decode buffers for this engine's one
    /// row a step, once it is the only path (#433). Before the first step
    /// is captured.
    pub fn limit_routed_rows(&self) -> Result<()> {
        ensure!(
            self.graph.is_none(),
            "the routed buffers are sized before a step is captured"
        );
        Ok(self.experts.limit_routed_rows(1)?)
    }

    /// Refills what [`Self::borrow`] took, when no prompt followed it.
    pub fn give_back(&self) -> Result<()> {
        self.experts.restore().context("refill the expert cache")
    }

    /// The card's free memory once the device pool has returned what it
    /// keeps unused.
    pub fn free_bytes(&self) -> Result<u64> {
        trim_default_pool(&self.device)?;
        let (free, _) = candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
            .map_err(|e| anyhow::anyhow!("mem_get_info: {e}"))?;
        Ok(free as u64)
    }

    /// The prompt buffers for `cap` tokens, borrowing from the expert
    /// cache what the card lacks (#433). How much is interpolated from
    /// the sizes measured so far; one that still runs out of memory
    /// borrows more and tries again.
    fn prefill_buffers_borrowed(&mut self, cap: usize) -> Result<Prefill> {
        // What the buffers take, plus room for the work a chunk allocates
        // as it runs (cuBLAS workspaces, the logits).
        const MARGIN: u64 = 512 << 20;
        // A short estimate misses by a few hundred megabytes: what it
        // borrows past that stays off the cache for the whole prompt,
        // while a retry costs milliseconds.
        const MORE: u64 = 256 << 20;
        let slot = (self.experts.max_blob_bytes().div_ceil(256) * 256) as u64;
        let buffers = prefill_estimate(&self.prefill_sizes, cap) + MARGIN;
        let started = std::time::Instant::now();
        let (high, now) =
            crate::harness::arch::qwen4_exp::native_experts::pool_high_water(&self.device)?;
        let mut free = self.free_bytes()?;
        tracing::debug!(
            high_mb = high >> 20,
            now_mb = now >> 20,
            free_mb = free >> 20,
            "device pool since the refill"
        );
        let ring_slots = self.ring_slots(cap, buffers.saturating_sub(free) / slot.max(1));
        let ring = ring_slots as u64 * slot;
        let need = ring + buffers;
        let mut lent = 0;
        if need > free {
            lent = self.experts.lend(need - free)?;
            free += lent;
        }
        let lent_at = started.elapsed();
        let mut tries = 0;
        loop {
            match self.prefill_buffers(cap, ring_slots) {
                Ok(p) => {
                    let after = self.free_bytes()?;
                    note_prefill_size(
                        &mut self.prefill_sizes,
                        cap,
                        free.saturating_sub(after).saturating_sub(ring),
                    );
                    if lent > 0 {
                        tracing::info!(
                            cap,
                            ring_slots,
                            need_mb = need >> 20,
                            lent_mb = lent >> 20,
                            lend_ms = lent_at.as_millis() as u64,
                            alloc_ms = (started.elapsed() - lent_at).as_millis() as u64,
                            "prompt borrows from the expert cache"
                        );
                    }
                    return Ok(p);
                }
                Err(e) if format!("{e:#}").contains("OUT_OF_MEMORY") && tries < 32 => {
                    tries += 1;
                    let more = self.experts.lend(MORE)?;
                    if more == 0 {
                        return Err(e.context("the expert cache has nothing left to lend"));
                    }
                    lent += more;
                    tracing::info!(cap, lent_mb = more >> 20, "prompt borrows more");
                    free = self.free_bytes()?;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Measures the prompt buffers at a few chunk sizes up to `max_cap`,
    /// before the expert cache fills the card, so that a prompt borrows
    /// what its buffers take rather than an extrapolation from smaller
    /// ones: a 16k chunk scaled from 4k ones fell ~6% short, and each
    /// retry after an out-of-memory costs a failed allocation.
    pub fn calibrate_prefill(&mut self, max_cap: usize) -> Result<()> {
        ensure!(self.prefill.is_none(), "calibrating with buffers live");
        let slot = (self.experts.max_blob_bytes().div_ceil(256) * 256) as u64;
        let mut caps = vec![64, 1024, max_cap.max(64)];
        caps.sort_unstable();
        caps.dedup();
        caps.retain(|&c| c <= max_cap.max(64));
        for cap in caps {
            let before = self.free_bytes()?;
            let buffers = self.prefill_buffers(cap, 2)?;
            let after = self.free_bytes()?;
            drop(buffers);
            let bytes = before.saturating_sub(after).saturating_sub(2 * slot);
            note_prefill_size(&mut self.prefill_sizes, cap, bytes);
            tracing::debug!(cap, mb = bytes >> 20, "prompt buffers measured");
        }
        Ok(())
    }

    /// Expert slots the prompt path streams through, for a chunk of `cap`
    /// tokens when `lending` more slots are about to be lent from the
    /// cache. Each layer's MoE block queues the next layer's copies here
    /// (`PrefillMoe::prefetch`), so the ring should hold a layer's
    /// streamed experts: the experts a chunk routes to that are not on
    /// the card. With fewer slots the copies stop partway through and
    /// the layer's experts wait for them; more slots are taken from the
    /// cache and stream back as misses. One 5090 at 16k tokens misses
    /// ~380 experts a layer: 256 slots took 2.12 s, 384 to 768 took
    /// 1.88 to 1.92 s. A quarter over the estimate stays on that plateau.
    fn ring_slots(&self, cap: usize, lending: u64) -> usize {
        if let Some(n) = std::env::var("NEURON_PREFILL_RING")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            return n;
        }
        let resident = (self.experts.resident_per_layer()
            - lending as f64 / self.layers.len().max(1) as f64)
            .max(0.0);
        let misses = (expected_distinct(self.m.experts, self.m.k, cap) - resident).max(0.0);
        ((misses * 1.25).ceil() as usize).clamp(64, self.m.experts.max(64))
    }

    fn prefill_buffers(&self, cap: usize, ring: usize) -> Result<Prefill> {
        let d = &self.device;
        let max_blob = self.experts.max_blob_bytes();
        // A layer's attention half (linear or full) and its MoE half run
        // one after the other, so their chunk-sized scratch shares one
        // region the size of the largest set, as in Strata's prompt path.
        // Measured by carving an empty region, then carved for real; the
        // measuring MoE takes a two-slot ring, freed at once.
        let shared_bytes = {
            let (mut g, mut q, mut e) = (Carve::measure(), Carve::measure(), Carve::measure());
            PrefillGdn::new(d, &self.s, cap, &mut g)?;
            PrefillQsa::new(d, &self.s, &self.a, cap, &mut q)?;
            PrefillMoe::new(d, &self.s, &self.m, cap, 2, max_blob, &mut e)?;
            g.used().max(q.used()).max(e.used())
        };
        // SAFETY: the carved buffers are written before they are read.
        let shared = unsafe { d.alloc::<u8>(shared_bytes)? };
        Ok(Prefill {
            cap,
            hc: ChunkHc::new(d, &self.s, cap)?,
            gdn: PrefillGdn::new(d, &self.s, cap, &mut Carve::over(&shared))?,
            qsa: PrefillQsa::new(d, &self.s, &self.a, cap, &mut Carve::over(&shared))?,
            moe: PrefillMoe::new(
                d,
                &self.s,
                &self.m,
                cap,
                ring,
                max_blob,
                &mut Carve::over(&shared),
            )?,
            _shared: shared,
            r: d.alloc_zeros::<f32>(cap * self.s.hc * self.s.n_embd)?,
            ids: d.alloc_zeros::<i32>(cap)?,
        })
    }

    fn prefill_chunk(
        &mut self,
        ids: &[u32],
        pos0: usize,
        ngram_rows: u64,
        images: Option<ImageRows>,
        mut cut: Option<(usize, &mut CutState)>,
    ) -> Result<()> {
        let stream = self.stream();
        let (s, a, m) = (self.s, self.a, self.m);
        let t = ids.len();
        let mut p = self.prefill.take().context("no prompt buffers")?;
        let ran = (|| -> Result<()> {
            let host: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
            self.device.memcpy_htod(&host, &mut p.ids.slice_mut(..t))?;
            // Before any layer queues expert copies, which a later upload
            // would wait behind.
            p.qsa.upload_steps(&self.device, pos0, t)?;
            let r = address(&p.r);
            // The embedding rows go into the MoE output buffer, which
            // nothing reads before the first layer's mixer writes it: dead
            // once broadcast into the streams, as in Strata's prompt path.
            // SAFETY: the table holds `vocab` rows; `ids` holds `t` device
            // ids, `bo` room for `t` rows and `r` for `t` residual rows.
            // The image rows hold one row per image token of the prompt
            // (checked in `prefill_with_images`), and `img.at` is this
            // chunk's first, so each run's copy stays inside both.
            unsafe {
                check(
                    ffi::neuron_embed_rows(
                        self.embed.ggml_type as i32,
                        self.embed.address() as *const c_void,
                        if self.embed.ggml_type == super::weights::GGML_BF16 {
                            s.n_embd * 2
                        } else {
                            row_bytes(self.embed.ggml_type, s.n_embd as u64)
                        },
                        address(&p.ids) as *const i32,
                        t as i64,
                        s.n_embd as i64,
                        p.hc.bo() as *mut f32,
                        stream,
                    ),
                    "embedding",
                )?;
                // The tower's rows over the image tokens' embeddings, a
                // run of placeholders at a time.
                if let Some(img) = images {
                    let row = (s.n_embd * 4) as u64;
                    let (mut i, mut next) = (0, img.at);
                    while i < t {
                        if ids[i] != img.token_id {
                            i += 1;
                            continue;
                        }
                        let run = ids[i..].iter().take_while(|&&x| x == img.token_id).count();
                        check(
                            ffi::neuron_prefill_copy(
                                (p.hc.bo() + i as u64 * row) as *mut c_void,
                                next as *const c_void,
                                run as u64 * row,
                                stream,
                            ),
                            "image rows",
                        )?;
                        next += run as u64 * row;
                        i += run;
                    }
                }
                check(
                    ffi::neuron_prefill_gr_broadcast(
                        p.hc.bo() as *const f32,
                        r as *mut f32,
                        t as i64,
                        stream,
                    ),
                    "embedding into the streams",
                )?;
            }
            let n_layers = self.layers.len();
            for i in 0..n_layers {
                // The norm of the half after this layer's MoE, for its
                // write to normalize with: none before PLE writes the
                // residual, or after the last layer.
                let after = (i + 1 < n_layers && i + 1 != self.ple_layer)
                    .then(|| self.layers[i + 1].mixer_norm());
                if i == self.ple_layer {
                    p.hc.invalidate();
                    let region = p.moe.idle_region();
                    let at = cut.as_mut().map(|(k, st)| (*k, &mut st.ple));
                    self.ple
                        .forward_rows(&self.device, ngram_rows, r, t, region, stream, at)
                        .with_context(|| format!("PLE (layer {i})"))?;
                }
                let layer = &mut self.layers[i];
                let moe_norm = Some(layer.moe.hc().norm.address());
                match &mut layer.mixer {
                    Mixer::Linear(w, state) => {
                        let at = cut
                            .as_mut()
                            .and_then(|(k, st)| Some((*k, st.linear[i].as_mut()?)));
                        p.gdn
                            .forward(&self.device, &mut p.hc, w, state, &s, r, t, at, moe_norm)
                    }
                    Mixer::Full(w, cache) => p.qsa.forward(
                        &self.device,
                        &mut p.hc,
                        w,
                        cache,
                        &s,
                        &a,
                        r,
                        pos0,
                        t,
                        moe_norm,
                    ),
                }
                .with_context(|| format!("layer {i} mixer"))?;
                p.hc.read(&self.device, layer.moe.hc(), &s, r, t)?;
                let experts = self.experts.prefill_layer(i)?;
                let next = if i + 1 < n_layers {
                    Some(self.experts.prefill_layer(i + 1)?)
                } else {
                    None
                };
                p.moe
                    .forward(
                        &self.device,
                        &layer.moe,
                        &experts,
                        next.as_ref(),
                        &s,
                        &m,
                        p.hc.mixed(),
                        t,
                        p.hc.bo(),
                    )
                    .with_context(|| format!("layer {i} MoE"))?;
                p.hc.write(&self.device, &s, r, t, after)?;
            }
            let last = r + ((t - 1) * s.hc * s.n_embd * 4) as u64;
            self.head(last)
        })();
        self.prefill = Some(p);
        ran
    }

    /// The final mixer's output of the last step, `n_embd` f32: what the
    /// LM head reads.
    pub fn mixed(&self) -> &CudaSlice<f32> {
        &self.mixed
    }

    /// The logits of the last step (waits for it).
    pub fn logits(&self) -> Result<Vec<f32>> {
        Ok(self.device.clone_dtoh(&self.logits)?)
    }

    /// The last step's greedy token (waits for it): `pick`'s penalties
    /// applied to the logits, then their argmax, as the host sampler
    /// draws it. Only the token crosses the bus. Leaves the logits
    /// penalised, so [`Self::logits`] is no longer the step's.
    pub fn pick_greedy(&mut self, pick: &GreedyPick) -> Result<u32> {
        let size = std::mem::size_of::<PenaltyOp>();
        if self.pick_ops.bytes < pick.ops.len() * size {
            self.pick_ops = Pinned::new(pick.ops.len().next_power_of_two() * size)?;
        }
        // SAFETY: the buffer holds `pick.ops`, and no kernel reads it: the
        // last pick waited for its kernel.
        unsafe {
            std::ptr::copy_nonoverlapping(
                pick.ops.as_ptr(),
                self.pick_ops.at.cast::<PenaltyOp>(),
                pick.ops.len(),
            )
        };
        // SAFETY: the logits hold `vocab` f32; the program and the token
        // are pinned buffers of the sizes given, untouched until the
        // stream has passed the kernel.
        unsafe {
            check(
                ffi::neuron_greedy_pick(
                    address(&self.logits) as *mut f32,
                    i32::try_from(self.vocab)?,
                    self.pick_ops.at,
                    i32::try_from(pick.ops.len())?,
                    pick.repeat,
                    self.pick_out.at.cast(),
                    self.stream(),
                ),
                "greedy pick",
            )?;
        }
        self.device.cuda_stream().synchronize()?;
        // SAFETY: the kernel wrote one i32 there and has finished.
        let at = unsafe { std::ptr::read_volatile(self.pick_out.at.cast::<i32>()) };
        u32::try_from(at).with_context(|| format!("greedy pick gave {at}"))
    }

    /// The layer that carries PLE.
    pub fn ple_layer(&self) -> usize {
        self.ple_layer
    }

    /// How many layers there are, and whether layer `i` is linear.
    pub fn layer_is_linear(&self, i: usize) -> Option<bool> {
        self.layers
            .get(i)
            .map(|l| matches!(l.mixer, Mixer::Linear(..)))
    }

    /// Takes layer `i`'s linear-attention state from candle after a
    /// prefill (#427): `conv` is candle's `(1, channels, 4)` window and
    /// `recurrent` its `(1, v_heads, 128, 128)` state, both in the
    /// checkpoint's head order. The engine keeps the GGUF's order (value
    /// heads tiled by key head) and Strata's layouts: a `[channel][3]`
    /// history of the last three inputs, and `[row][head][col]` state.
    pub fn import_linear(&mut self, i: usize, conv: &Tensor, recurrent: &Tensor) -> Result<()> {
        let s = self.s;
        let (hk, hv) = (s.k_heads, s.v_heads);
        let r = hv / hk;
        // GGUF value head p = g * hk + k holds checkpoint head r * k + g.
        let head_src: Vec<u32> = (0..hv).map(|p| ((p % hk) * r + p / hk) as u32).collect();
        let qk = 2 * hk * 128;
        let mut channel_src: Vec<u32> = (0..qk as u32).collect();
        for &h in &head_src {
            channel_src.extend((0..128u32).map(|d| qk as u32 + h * 128 + d));
        }
        let device = candle_core::Device::Cuda(self.device.clone());
        let channels = Tensor::new(channel_src.as_slice(), &device)?;
        let heads = Tensor::new(head_src.as_slice(), &device)?;
        let width = conv.dim(2)?;
        ensure!(width >= 3, "conv state is {width} wide");
        let conv = conv
            .squeeze(0)?
            .narrow(1, width - 3, 3)?
            .contiguous()?
            .index_select(&channels, 0)?
            .to_dtype(candle_core::DType::F32)?
            .contiguous()?;
        let rec = recurrent
            .squeeze(0)?
            .to_dtype(candle_core::DType::F32)?
            .contiguous()?
            .index_select(&heads, 0)?
            .permute((1, 0, 2))?
            .contiguous()?;
        let Mixer::Linear(_, state) = &mut self.layers[i].mixer else {
            bail!("layer {i} is not linear attention");
        };
        copy_into(&self.device, &conv, &mut state.conv)?;
        copy_into(&self.device, &rec, &mut state.recurrent)
    }

    /// The engine's linear-attention state of layer `i` back in candle's
    /// form (the inverse of [`Self::import_linear`]): the conv window
    /// `(1, channels, 4)` in `dtype` (its first column, which candle's
    /// next step shifts out, zero) and the recurrent state
    /// `(1, v_heads, 128, 128)` f32, both in the checkpoint's head order.
    pub fn export_linear(&self, i: usize, dtype: candle_core::DType) -> Result<(Tensor, Tensor)> {
        let Mixer::Linear(_, state) = &self.layers[i].mixer else {
            bail!("layer {i} is not linear attention");
        };
        self.export_gdn(state, dtype)
    }

    /// [`Self::export_linear`] of the state kept at the last cut.
    pub fn export_cut_linear(
        &self,
        i: usize,
        dtype: candle_core::DType,
    ) -> Result<(Tensor, Tensor)> {
        let state = self
            .cut
            .as_ref()
            .and_then(|c| c.linear.get(i)?.as_ref())
            .with_context(|| format!("no state kept at a cut for layer {i}"))?;
        self.export_gdn(state, dtype)
    }

    /// PLE's conv context kept at the last cut, in candle's form.
    pub fn export_cut_ple(&self, dtype: candle_core::DType) -> Result<Tensor> {
        let cut = self.cut.as_ref().context("no state kept at a cut")?;
        self.ple.export_from(&self.device, &cut.ple, dtype)
    }

    fn export_gdn(&self, state: &GdnState, dtype: candle_core::DType) -> Result<(Tensor, Tensor)> {
        let s = self.s;
        let (hk, hv) = (s.k_heads, s.v_heads);
        let r = hv / hk;
        // Checkpoint head h = r * k + g sits at GGUF position g * hk + k.
        let head_at: Vec<u32> = (0..hv).map(|h| ((h % r) * hk + h / r) as u32).collect();
        let qk = 2 * hk * 128;
        let mut channel_at: Vec<u32> = (0..qk as u32).collect();
        for &p in &head_at {
            channel_at.extend((0..128u32).map(|d| qk as u32 + p * 128 + d));
        }
        let device = candle_core::Device::Cuda(self.device.clone());
        let channels = s.channels_total();
        let hist = tensor_of(&self.device, &state.conv, (channels, 3))?;
        let conv = Tensor::cat(
            &[
                &Tensor::zeros((channels, 1), candle_core::DType::F32, &device)?,
                &hist,
            ],
            1,
        )?
        .index_select(&Tensor::new(channel_at.as_slice(), &device)?, 0)?
        .to_dtype(dtype)?
        .unsqueeze(0)?;
        let rec = tensor_of(&self.device, &state.recurrent, (128, hv, 128))?
            .permute((1, 0, 2))?
            .contiguous()?
            .index_select(&Tensor::new(head_at.as_slice(), &device)?, 0)?
            .unsqueeze(0)?;
        Ok((conv, rec))
    }

    /// The engine's attention caches of layer `i` for the first `len`
    /// positions, in candle's form: K and V `(1, kv_heads, len, head_dim)`
    /// and the indexer keys `(1, len, index_dim)`, in `dtype`.
    pub fn export_full(
        &self,
        i: usize,
        len: usize,
        dtype: candle_core::DType,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let Mixer::Full(_, cache) = &self.layers[i].mixer else {
            bail!("layer {i} is not full attention");
        };
        cache.export(&self.device, &self.a, len, dtype)
    }

    /// Takes layer `i`'s attention caches from candle after a prefill:
    /// K and V `(1, kv_heads, len, head_dim)` (normed and rotated) and the
    /// indexer's raw keys `(1, len, index_dim)`.
    pub fn import_full(
        &mut self,
        i: usize,
        k: &Tensor,
        v: &Tensor,
        index_keys: &Tensor,
    ) -> Result<()> {
        let Mixer::Full(w, cache) = &mut self.layers[i].mixer else {
            bail!("layer {i} is not full attention");
        };
        cache.import(&self.device, &self.a, k, v, index_keys, w, self.s.eps)
    }

    /// Layer `i`'s pooled indexer keys from candle, `(blocks, index_dim)`,
    /// over what [`Self::import_full`] rebuilt (#314).
    pub fn import_pooled(&mut self, i: usize, rows: &Tensor) -> Result<()> {
        let Mixer::Full(_, cache) = &mut self.layers[i].mixer else {
            bail!("layer {i} is not full attention");
        };
        cache.set_pooled(&self.device, &self.a, rows)
    }

    /// Sets the text-axis shift an image left behind (0 without one). The
    /// indexer bakes it into the captured step, so a change drops the
    /// graph and the next step captures again.
    pub fn set_rope_delta(&mut self, delta: i64) -> Result<()> {
        let delta = i32::try_from(delta).context("rope delta out of range")?;
        if delta != self.a.rope_delta {
            self.a.rope_delta = delta;
            self.graph = None;
        }
        Ok(())
    }

    /// How many positions the attention caches hold.
    pub fn max_len(&self) -> usize {
        self.a.max_len
    }

    /// Takes PLE's rolling conv context from candle after a prefill
    /// (`(1, channels, 9)`, or `None` before any).
    pub fn import_ple(&mut self, state: Option<&Tensor>) -> Result<()> {
        self.ple.import(&self.device, state)
    }

    /// PLE's conv context in candle's form, for a hand-back.
    pub fn export_ple(&self, dtype: candle_core::DType) -> Result<Tensor> {
        self.ple.export(&self.device, dtype)
    }

    /// Clears every sequence state, in place, for a new request.
    pub fn reset(&mut self) -> Result<()> {
        self.cut = None;
        // A new sequence has no image: a delta an earlier sequence's
        // image left must not reach this one's positions (the prefill
        // refuses a nonzero delta; decode would shift every position).
        self.set_rope_delta(0)?;
        self.ple.clear(&self.device)?;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Linear(_, state) => state.clear(&self.device)?,
                Mixer::Full(_, cache) => cache.clear(&self.device)?,
            }
        }
        Ok(())
    }
}

/// A chunk's image rows: where its first image token's row is.
#[derive(Clone, Copy)]
struct ImageRows {
    token_id: u32,
    at: u64,
}

/// The device address of a contiguous f32 tensor's first value.
fn image_address(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        bail!("the image rows must be on the engine's device");
    };
    let slice = storage.as_cuda_slice::<f32>()?;
    Ok(address(slice) + (layout.start_offset() * 4) as u64)
}

/// Copies a contiguous tensor's values into the front of `dst` (the
/// tensor's dtype must be `T`).
pub(crate) fn copy_into<T>(device: &CudaDevice, src: &Tensor, dst: &mut CudaSlice<T>) -> Result<()>
where
    T: candle_core::cuda_backend::CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr,
{
    let n = src.elem_count();
    ensure!(n <= dst.len(), "{n} values into a buffer of {}", dst.len());
    let (storage, layout) = src.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        bail!("expected a CUDA tensor");
    };
    let slice = storage.as_cuda_slice::<T>()?;
    let start = layout.start_offset();
    device
        .cuda_stream()
        .memcpy_dtod(&slice.slice(start..start + n), &mut dst.slice_mut(0..n))?;
    Ok(())
}

/// A copy of a device buffer's front as a candle tensor of `shape`.
pub(super) fn tensor_of<T, S: Into<candle_core::Shape>>(
    device: &CudaDevice,
    src: &CudaSlice<T>,
    shape: S,
) -> Result<Tensor>
where
    T: candle_core::cuda_backend::CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr,
{
    let shape = shape.into();
    let n = shape.elem_count();
    ensure!(n <= src.len(), "{n} values from a buffer of {}", src.len());
    // SAFETY: written in full by the copy below.
    let mut copy = unsafe { device.alloc::<T>(n)? };
    device
        .cuda_stream()
        .memcpy_dtod(&src.slice(0..n), &mut copy)?;
    Ok(Tensor::from((
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            copy,
            device.clone(),
        )),
        shape,
    )))
}

/// How many of `experts` a chunk of `tokens` routes to at least once,
/// each token picking `k` of them, if every expert were equally likely.
fn expected_distinct(experts: usize, k: usize, tokens: usize) -> f64 {
    if experts == 0 {
        return 0.0;
    }
    let e = experts as f64;
    let miss = (1.0 - (k.min(experts) as f64) / e).powf(tokens as f64);
    e * (1.0 - miss)
}

#[cfg(test)]
mod prefill_size_tests {
    use super::{note_prefill_size, prefill_estimate};

    fn sizes() -> Vec<(usize, u64)> {
        let mut s = Vec::new();
        // Out of order, and with a fixed part: 100 + 3 per token.
        note_prefill_size(&mut s, 16_384, 100 + 3 * 16_384);
        note_prefill_size(&mut s, 64, 100 + 3 * 64);
        note_prefill_size(&mut s, 1024, 100 + 3 * 1024);
        s
    }

    #[test]
    fn a_measured_size_is_returned_as_measured() {
        assert_eq!(prefill_estimate(&sizes(), 1024), 100 + 3 * 1024);
    }

    #[test]
    fn between_sizes_is_interpolated() {
        assert_eq!(prefill_estimate(&sizes(), 4053), 100 + 3 * 4053);
    }

    #[test]
    fn beyond_the_sizes_follows_the_nearest_two() {
        assert_eq!(prefill_estimate(&sizes(), 20_000), 100 + 3 * 20_000);
        assert_eq!(prefill_estimate(&sizes(), 32), 100 + 3 * 32);
    }

    #[test]
    fn a_new_measurement_replaces_the_old() {
        let mut s = sizes();
        note_prefill_size(&mut s, 1024, 7);
        assert_eq!(s.len(), 3);
        assert_eq!(prefill_estimate(&s, 1024), 7);
    }

    #[test]
    fn one_size_scales_per_token() {
        assert_eq!(prefill_estimate(&[(1000, 4000)], 2000), 8000);
    }
}

#[cfg(test)]
mod ring_tests {
    use super::expected_distinct;

    #[test]
    fn a_long_chunk_routes_to_every_expert() {
        assert!((expected_distinct(512, 10, 16_384) - 512.0).abs() < 1e-6);
    }

    #[test]
    fn one_token_routes_to_k_experts() {
        assert!((expected_distinct(512, 10, 1) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn a_short_chunk_routes_to_fewer() {
        let d = expected_distinct(512, 10, 64);
        assert!(d > 300.0 && d < 400.0, "{d}");
    }
}
