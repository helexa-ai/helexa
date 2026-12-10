//! Job variants accepted by the per-device worker thread.
//!
//! Each variant carries the inputs the synchronous dispatch handler
//! needs plus a `tokio::sync::oneshot::Sender` for the reply. The
//! async-side `DeviceWorkerHandle` constructs a job, sends it down the
//! `std::sync::mpsc` channel, and `await`s the oneshot for the reply.

use anyhow::Result;
use std::path::PathBuf;
use tokio::sync::oneshot;

/// Opaque handle to a `ModelArch` stored in the worker thread's state
/// slab. Cheap to copy; `Send + Sync` so it crosses task boundaries
/// freely. The actual `Box<ModelArch>` it points to is owned by the
/// worker thread for the duration of the handle's lifetime — the only
/// way to drop the model is to send `Job::DropArch { handle }` so the
/// `Drop` impl runs on the thread with the bound CUDA context (the
/// invariant the whole refactor exists to guarantee).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArchHandle(pub u64);

/// How a sparse model's routed experts load, decided on the async side.
#[derive(Debug, Clone, Default)]
pub struct ExpertLoad {
    /// Keep the routed experts in host memory (#318).
    pub on_host: bool,
    /// The GGUF a native engine serves from (#433): its first shard.
    pub gguf: Option<PathBuf>,
    /// The engine serves the model alone, every weight but the vision
    /// tower's from `gguf` (#429): the checkpoint was fetched for the
    /// tower only, and candle's layers are never built.
    pub alone: bool,
}

/// What a dense load hands back: the handle, plus what the arch it
/// built says about itself.
///
/// The async side cannot ask the model anything — it lives in the
/// worker's slab and never crosses the channel — so anything the
/// serving path needs to know has to ride back on the reply. Prefix
/// snapshot support (#11) is the first such fact, and it is here
/// rather than re-derived from `config.json` because that is exactly
/// how it went wrong: the async side matched a list of `model_type`
/// strings that `ModelArch::supports_kv_snapshot` had since grown
/// past, so `qwen4_exp` loaded with batched decode silently off.
/// A capability the arch answers for itself cannot drift from the
/// arch.
#[derive(Debug, Clone, Copy)]
pub struct DenseLoad {
    pub handle: ArchHandle,
    /// [`crate::harness::candle::ModelArch::supports_kv_snapshot`], as
    /// answered by the model that was actually built.
    pub supports_kv_snapshot: bool,
    /// [`crate::harness::candle::ModelArch::supports_batched_decode`].
    pub supports_batched_decode: bool,
    /// [`crate::harness::candle::ModelArch::prefill_chunk`].
    pub prefill_chunk: Option<usize>,
    /// [`crate::harness::candle::ModelArch::sequence_cap`]: generation
    /// stops there rather than running past what the model can hold.
    pub sequence_cap: Option<usize>,
}

/// Opaque handle to a `TpLeaderModel` stored in the worker thread's
/// state slab. Same shape as [`ArchHandle`] but in a separate
/// namespace so the two slabs can coexist without ambiguity. Phase 3
/// introduces it; Phase 4 may unify the two slabs after the TP forward
/// path proves out.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TpHandle(pub u64);

/// Opaque handle to a [`ZImagePipeline`] stored in the worker
/// thread's image slab (#198). Same discipline as [`ArchHandle`]: the
/// pipeline's CUDA tensors are owned by the worker thread, and the
/// only way to drop them is `Job::DropImage` so `Drop` runs with the
/// right context bound.
///
/// [`ZImagePipeline`]: crate::harness::image::ZImagePipeline
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageHandle(pub u64);

/// Opaque handle to a Laya decision model ([`LayaModel`]) stored in the
/// worker thread's decision slab (#336). Same discipline as
/// [`ImageHandle`]: construction, every forward and `Drop` happen on the
/// worker thread, and `Job::DropDecision` is the only way to release it.
///
/// [`LayaModel`]: crate::harness::arch::laya::LayaModel
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecisionHandle(pub u64);

/// Opaque handle to a music engine ([`AudioEngine`]) stored
/// in the worker thread's audio slab (#383). Same discipline as
/// [`ImageHandle`]: construction, every generation and `Drop` happen on the
/// worker thread, and `Job::DropAudio` is the only way to release it.
///
/// [`AudioEngine`]: crate::harness::audio::AudioEngine
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioHandle(pub u64);

/// Opaque handle to a prefix-cache snapshot (#11) stored worker-side
/// next to the model slab. Scoped to the `ArchHandle` it was captured
/// from — `Job::DropArch` drops every snapshot under its handle. The
/// snapshot's tensors never leave the worker thread; the async side
/// holds only this id plus the token sequence it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvSnapshotId(pub u64);

/// One image payload for `Job::ForwardLogitsWithImages` /
/// `Job::EncodeImage`. Pixels are row-major `(c, h, w)` f32 — the
/// shape `harness::preprocess::preprocess` produces. Carries the
/// shape inline since `Vec<f32>` is rank-1.
///
/// `Clone` so the vision-aware dispatch in `chat_completion` can
/// match `&vision_route` (carrying borrowed images) and still hand
/// owned `Vec<ImageInput>` to the worker job. The clone cost is one
/// pixel-buffer memcpy per image — now variable with dynamic resolution
/// (#14): `3 × h × w × 4` bytes, up to ~6.3 MiB at the default 1024²
/// `max_pixels` budget.
///
/// `h`/`w` are the **resized** dims (factor-aligned), so the per-image LM
/// grid is `(h/factor, w/factor)` — derived downstream for the splice
/// and the interleaved-M-RoPE position ids.
#[derive(Clone)]
pub struct ImageInput {
    pub pixels: Vec<f32>,
    pub c: usize,
    pub h: usize,
    pub w: usize,
}

/// One unit of work for the device worker.
///
/// Phase 1 had only `QueryVram` and `Shutdown`. Phase 2 adds the
/// single-GPU inference primitives: transfer-in a freshly-loaded
/// `ModelArch`, drop it, clear its KV cache, and run one forward step
/// returning CPU-side logits ready for sampling on the async caller.
///
/// Sampling stays on the async side intentionally. The worker copies
/// logits to CPU (`Vec<f32>`) before reply, so the device-resident
/// tensor never escapes the worker thread and the async caller's
/// `LogitsProcessor::sample` runs entirely on the CPU candle backend
/// — no incidental context binding on a tokio worker thread.
pub enum Job {
    /// Query free / total VRAM on the device. Returns
    /// `(free_mb, total_mb)`. CPU builds and contexts that failed to
    /// initialise reply with `(0, 0)` — matches today's
    /// `device_vram_mb` sentinel so the log field values don't change.
    QueryVram {
        reply: oneshot::Sender<Result<(u64, u64)>>,
    },
    /// Load a GGUF (pre-quantized) single-GPU model on the worker
    /// thread. The dispatch handler opens the GGUF file, parses
    /// metadata, dispatches on `general.architecture`, and inserts
    /// the resulting `ModelArch` into the slab. Returns the fresh
    /// `ArchHandle`.
    LoadGguf {
        gguf_path: PathBuf,
        model_id: String,
        reply: oneshot::Sender<Result<ArchHandle>>,
    },
    /// Load a dense safetensors single-GPU model on the worker
    /// thread. The dispatch handler reads `config.json`, dispatches on
    /// `model_type`, builds a `VarBuilder` over the mmap'd
    /// safetensors, and inserts the resulting `ModelArch`.
    LoadDense {
        config_path: PathBuf,
        safetensors_paths: Vec<PathBuf>,
        model_id: String,
        /// In-situ quantisation (#320): the catalogue's `quant`,
        /// already parsed. `None` loads at the checkpoint dtype.
        /// Archs that cannot quantise in situ ignore it.
        quant: Option<candle_core::quantized::GgmlDType>,
        /// Where to cache the quantised weights (#322). Built on the
        /// async side, which is the only side that can see the config.
        isq_cache: Option<crate::harness::isq_cache::IsqCache>,
        /// Where the routed experts go and what serves them.
        experts: ExpertLoad,
        reply: oneshot::Sender<Result<DenseLoad>>,
    },
    /// Remove the model from the slab and drop it. The `Drop` runs on
    /// the worker thread so CUDA tensors release their memory on the
    /// same context that allocated them.
    DropArch {
        handle: ArchHandle,
        reply: oneshot::Sender<()>,
    },
    /// Reset the KV cache for this model. Called at the start of every
    /// chat completion so a new request doesn't attend over the
    /// previous one's tokens.
    ClearKv {
        handle: ArchHandle,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Capture the model's live cache state (attention KV + GDN
    /// recurrent state + position counters) as a prefix snapshot
    /// (#11). The snapshot stays in the worker's state, keyed by the
    /// returned id; the reply carries `(id, bytes)` so the async side
    /// can do budget accounting without touching tensors. Errors on
    /// archs without snapshot support.
    SnapshotKv {
        handle: ArchHandle,
        reply: oneshot::Sender<Result<(KvSnapshotId, u64)>>,
    },
    /// Replace the model's live cache state with a stored snapshot,
    /// instead of `ClearKv`, so prefill can resume at the snapshot's
    /// token boundary. The snapshot remains stored (restorable again).
    RestoreKv {
        handle: ArchHandle,
        snapshot: KvSnapshotId,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Drop one stored snapshot (prefix-cache eviction). Idempotent.
    DropKvSnapshot {
        handle: ArchHandle,
        snapshot: KvSnapshotId,
        reply: oneshot::Sender<()>,
    },
    /// Run one forward step and copy the resulting `[vocab]` logits to
    /// CPU. The caller takes the returned `Vec<f32>`, wraps it in a
    /// CPU `Tensor`, and runs `apply_repeat_penalty` + sampling
    /// without touching the device context. `offset` is the KV-cache
    /// position before this step (0 for prefill, `prompt_len + i` for
    /// the i-th decode step).
    ForwardLogits {
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    /// `ForwardLogits` for a greedy draw: the token, when the model can
    /// pick it beside the logits with `pick`, the logits otherwise, so
    /// a decode step need not bring the vocabulary's logits back.
    ForwardGreedy {
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        pick: crate::harness::sampler::GreedyPick,
        reply: oneshot::Sender<Result<crate::harness::sampler::Next<Vec<f32>>>>,
    },
    /// `ForwardLogits` over a prompt from `offset`, in one pass, keeping
    /// what a prefix snapshot of its first `cut` cells needs (#433).
    /// `None`: the model cannot, and the caller prefills the two parts
    /// in turn. `SnapshotCut` takes the snapshot afterwards.
    ForwardLogitsCut {
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        cut: usize,
        reply: oneshot::Sender<Result<Option<Vec<f32>>>>,
    },
    /// `SnapshotKv` of the cut `ForwardLogitsCut` kept, once the reply it
    /// served is out: `None` when the sequence has changed since.
    SnapshotCut {
        handle: ArchHandle,
        reply: oneshot::Sender<Result<Option<(KvSnapshotId, u64)>>>,
    },
    /// Assemble stored per-sequence snapshots into one batched cache
    /// state and install it as the model's live state (#98). `seqs`
    /// pairs each snapshot id with its true token length; attention
    /// K/V is right-padded to the batch max and `cat`ed on dim 0 (see
    /// `arch::snapshot::assemble_batch`). Replies with the
    /// padded uniform KV length. The source snapshots remain stored —
    /// the caller drops them via `DropKvSnapshot` when the sequences
    /// leave the batch.
    AssembleKvBatch {
        handle: ArchHandle,
        seqs: Vec<(KvSnapshotId, usize)>,
        reply: oneshot::Sender<Result<usize>>,
    },
    /// Extract rows of the model's **live** batched cache state back
    /// into contiguous single-sequence snapshots stored in the
    /// worker's slab (#98) — the first half of a rebatch (join or
    /// leave). `rows` pairs each batch-row index with its prefix
    /// length; `padded_len`/`steps` describe the live batch geometry.
    /// Replies one `(snapshot id, bytes)` per requested row, in
    /// order. Compose with `AssembleKvBatch` to form the new batch,
    /// then `DropKvSnapshot` the intermediates.
    ExtractKvRows {
        handle: ArchHandle,
        /// `(batch row index, prefix_len)` per surviving sequence.
        rows: Vec<(usize, usize)>,
        padded_len: usize,
        steps: usize,
        reply: oneshot::Sender<Result<Vec<(KvSnapshotId, u64)>>>,
    },
    /// One lockstep batched decode step (#98): `tokens[i]` is batch
    /// row i's next token, sitting at sequence position
    /// `prefix_lens[i] + step`. The handler derives per-row positions
    /// and the padding mask from `prefix_lens`/`padded_len` (the
    /// values `AssembleKvBatch` was built from) and replies one CPU
    /// `[vocab]` logits row per batch row, ready for per-slot
    /// sampling on the async side.
    /// Logits at every position of a multi-token forward (#96).
    ///
    /// `ForwardLogits` returns one `[vocab]` row because a decode step
    /// only has one. A speculative verify pass forwards K+1 tokens and
    /// needs the target's token at each of them, so this returns one
    /// row per position — `Vec<Vec<f32>>`, like `ForwardLogitsBatch`,
    /// but indexed by position rather than by batch row.
    ForwardLogitsMulti {
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        reply: oneshot::Sender<Result<Vec<Vec<f32>>>>,
    },
    ForwardLogitsBatch {
        handle: ArchHandle,
        tokens: Vec<u32>,
        prefix_lens: Vec<usize>,
        padded_len: usize,
        step: usize,
        reply: oneshot::Sender<Result<Vec<Vec<f32>>>>,
    },
    /// Run the LM forward with vision splicing in one round-trip.
    /// Stage B3 of the vision plan.
    ///
    /// Inputs:
    /// - `tokens`: prompt-expanded token ids (the caller has already
    ///   replaced each `<|image_pad|>` with N copies per the
    ///   per-image patch count, so `tokens` already contains exactly
    ///   `sum(n_i)` `image_token_id` entries across all images).
    /// - `offset`: KV-cache position (same contract as `ForwardLogits`).
    /// - `images`: one entry per image — preprocessed pixels plus the
    ///   `(c, h, w)` shape. Images are encoded on the worker via the
    ///   model's vision tower (`VisionTower::forward`), concatenated
    ///   in order, and spliced into the LM input embeddings at
    ///   `image_token_id` positions.
    /// - `image_token_id`: the sentinel token (248056 for Qwen3.6).
    ///
    /// Returns flat CPU `[vocab]` logits, same as `ForwardLogits`.
    /// Image embeddings stay device-resident — they're never copied
    /// to CPU. The "tensors don't escape the worker" invariant holds.
    ForwardLogitsWithImages {
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        images: Vec<ImageInput>,
        image_token_id: u32,
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    /// Encode one image through the model's vision tower. Stage A5 of
    /// the vision plan (`doc/vision-qwen3_6-spec.md`).
    ///
    /// `pixels` is the CPU-side preprocessed image tensor in row-major
    /// `(C, H, W)` f32 layout — what `harness::preprocess::preprocess`
    /// produces. `c`, `h`, `w` carry the shape since `Vec<f32>` itself
    /// is rank-1. The handler reconstructs the tensor on the worker's
    /// device, runs `VisionTower::forward`, copies the resulting
    /// `(N_lm_tokens, hidden_size)` embedding back to CPU as a flat
    /// `Vec<f32>` (the caller knows the expected shape from
    /// `VisionTower::lm_tokens_for(h, w) * hidden_size`).
    ///
    /// Mirrors the `ForwardLogits` "tensors don't escape" invariant —
    /// device-side image embeddings are dropped at handler return.
    /// Stage B will introduce a follow-up variant that keeps the
    /// embeddings device-resident and references them from the next
    /// `ForwardLogits` call, avoiding the round-trip copy.
    EncodeImage {
        handle: ArchHandle,
        pixels: Vec<f32>,
        c: usize,
        h: usize,
        w: usize,
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    /// Initialize the leader's NCCL communicator. The worker's
    /// `NcclState` mints the `Comm` here so its underlying
    /// `ncclComm_t` and `CudaContext` live on the same thread as
    /// every later `Comm::all_reduce` call. Reply is the worker
    /// response shape used by the subprocess workers (`InitOk` on
    /// success, `Error` on failure) so the calling
    /// `WorkerPool::init_nccl` orchestration stays uniform.
    ///
    /// Available on both cuda and no-cuda builds — the dispatch
    /// handler calls `NcclState::init` which has a no-cuda stub that
    /// replies with `cuda_feature_not_enabled`. Keeping the Job
    /// variant ungated lets `WorkerPool::init_nccl` stay uniform.
    NcclInit {
        cfg: crate::harness::tp::worker::WorkerConfig,
        comm_id_hex: String,
        reply: oneshot::Sender<crate::harness::tp::rpc::WorkerResponse>,
    },
    /// Run NCCL's all_reduce sanity check on the leader's rank 0.
    /// Same response shape as `NcclInit`; also available on both
    /// builds via the no-cuda `NcclState::sanity_check` stub.
    NcclSanity {
        reply: oneshot::Sender<crate::harness::tp::rpc::WorkerResponse>,
    },
    /// Hand a clonable handle to the leader's NCCL `Comm` back to the
    /// async side, so the TP step watchdog can call `ncclCommAbort` on
    /// it from a *different* thread to unblock a wedged collective
    /// (#17 Stage 2). Fetched once at init while the worker thread is
    /// still responsive — a thread already wedged in a collective can't
    /// service this job, which is exactly why the handle is cached
    /// up front. Replies `None` before `NcclInit` has run.
    #[cfg(feature = "cuda")]
    GetLeaderComm {
        reply: oneshot::Sender<Option<crate::harness::tp::nccl_state::SendComm>>,
    },
    /// Load the leader's TP shard on the worker thread. The dispatch
    /// handler reads `state.nccl.comm()` directly (no cross-thread
    /// `Arc<Comm>` transfer, no `SendComm` wrapper) and builds the
    /// `TpLeaderModel` against that Comm. The model's embedded
    /// `Arc<Comm>` clones, `CudaContext`, and all per-rank CUDA
    /// tensors live on this thread for the model's lifetime.
    /// Inserts into the TP slab and returns the fresh `TpHandle`.
    #[cfg(feature = "cuda")]
    TpLoadShard {
        model_id: String,
        config_json: String,
        safetensors_paths: Vec<PathBuf>,
        dtype: candle_core::DType,
        quant: Option<String>,
        world_size: u32,
        reply: oneshot::Sender<Result<TpHandle>>,
    },
    /// Drop the TP leader model on the worker thread. CUDA tensors
    /// and `Arc<Comm>` clones held inside the model release on the
    /// thread that allocated them.
    #[cfg(feature = "cuda")]
    DropTp {
        handle: TpHandle,
        reply: oneshot::Sender<()>,
    },
    /// Reset the leader's KV cache for a TP model. Mirrors `ClearKv`
    /// for single-GPU.
    #[cfg(feature = "cuda")]
    TpClearKv {
        handle: TpHandle,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Capture the leader's TP cache state as a prefix snapshot (#11),
    /// stored worker-side under the pool-minted `snapshot_id` (shared
    /// with the subprocess ranks, so all ranks key the same snapshot
    /// identically). Replies with the leader shard's snapshot bytes.
    #[cfg(feature = "cuda")]
    TpSnapshotKv {
        handle: TpHandle,
        snapshot_id: u64,
        reply: oneshot::Sender<Result<u64>>,
    },
    /// Replace the leader's live TP cache state with a stored
    /// snapshot. Mirrors `RestoreKv` for single-GPU.
    #[cfg(feature = "cuda")]
    TpRestoreKv {
        handle: TpHandle,
        snapshot_id: u64,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Drop one stored leader TP snapshot (eviction). Idempotent.
    #[cfg(feature = "cuda")]
    TpDropKvSnapshot {
        handle: TpHandle,
        snapshot_id: u64,
        reply: oneshot::Sender<()>,
    },
    /// Run one TP forward step on the leader's shard. Returns CPU-
    /// side logits as a `Vec<f32>` so the async caller can sample
    /// without holding a device tensor. The caller is also
    /// responsible for fan-out to subprocess ranks and drain — only
    /// the leader's forward moves into the worker thread.
    /// Load the MTP draft head onto the leader's TP model (#96).
    ///
    /// Leader-only and deliberately not part of `TpLoadShard`: the
    /// subprocess ranks have no use for a head they never run, and an
    /// unsharded head on every rank would cost 810 MB each to sit idle.
    #[cfg(feature = "cuda")]
    TpLoadMtpHead {
        handle: TpHandle,
        config_json: String,
        safetensors_paths: Vec<String>,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Walk the leader's draft head over a prompt chunk (#96), using
    /// the hidden state the target's forward just produced.
    #[cfg(feature = "cuda")]
    TpMtpPrefillChunk {
        handle: TpHandle,
        /// The chunk's tokens shifted one left — the head trails the
        /// target by a token.
        shifted: Vec<u32>,
        start_pos: usize,
        reply: oneshot::Sender<Result<()>>,
    },
    /// Draft `k` tokens on the leader and put the head's cache back
    /// (#96). Commits nothing: the snapshot/restore pair lives inside
    /// the job so a caller cannot forget it.
    #[cfg(feature = "cuda")]
    TpMtpDraft {
        handle: TpHandle,
        first_token: u32,
        start_pos: usize,
        k: usize,
        reply: oneshot::Sender<Result<Vec<u32>>>,
    },
    /// Advance the leader's draft head over one committed token (#96).
    #[cfg(feature = "cuda")]
    TpMtpAdvance {
        handle: TpHandle,
        token: u32,
        pos: usize,
        reply: oneshot::Sender<Result<()>>,
    },
    /// TP mirror of `ForwardLogitsMulti` (#96): logits at every
    /// position of a multi-token forward on the leader's shard. The
    /// caller has already fanned the matching `GenerateStepMulti` out
    /// to the subprocess ranks, whose collectives this one waits on.
    #[cfg(feature = "cuda")]
    TpForwardLogitsMulti {
        handle: TpHandle,
        tokens: Vec<u32>,
        offset: usize,
        reply: oneshot::Sender<Result<Vec<Vec<f32>>>>,
    },
    #[cfg(feature = "cuda")]
    TpForwardLogits {
        handle: TpHandle,
        tokens: Vec<u32>,
        offset: usize,
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    /// Leader half of a TP batched decode step (#98) — mirrors the
    /// single-GPU `ForwardLogitsBatch` against the TP slab. The caller
    /// (`WorkerPool::generate_step_batch`) fans out the matching
    /// `GenerateStepBatch` RPC to subprocess ranks first so the
    /// row-parallel collectives pair up.
    #[cfg(feature = "cuda")]
    TpForwardLogitsBatch {
        handle: TpHandle,
        tokens: Vec<u32>,
        prefix_lens: Vec<usize>,
        padded_len: usize,
        step: usize,
        reply: oneshot::Sender<Result<Vec<Vec<f32>>>>,
    },
    /// Leader half of a TP batch assembly (#98) — mirrors
    /// `AssembleKvBatch` against the TP slab, with **pool-minted**
    /// snapshot ids (the same ids every subprocess rank stores under).
    #[cfg(feature = "cuda")]
    TpAssembleKvBatch {
        handle: TpHandle,
        seqs: Vec<(u64, usize)>,
        reply: oneshot::Sender<Result<usize>>,
    },
    /// Leader half of a TP row extraction (#98) — mirrors
    /// `ExtractKvRows` against the TP slab, storing each extracted row
    /// under the **pre-minted** id in `snapshot_ids` (one per row).
    #[cfg(feature = "cuda")]
    TpExtractKvRows {
        handle: TpHandle,
        rows: Vec<(usize, usize)>,
        padded_len: usize,
        steps: usize,
        snapshot_ids: Vec<u64>,
        reply: oneshot::Sender<Result<u64>>,
    },
    /// Image-bearing leader (rank 0) forward for the single-shot vision
    /// prefill. The handler preprocesses each `image_data_uris` entry
    /// (the same deterministic path every rank runs), encodes through
    /// the leader's replicated tower, splices at `image_token_id`, and
    /// returns CPU-side `[vocab]` logits. Image tensors never escape the
    /// worker thread. Caller fans out `GenerateStepWithImages` to the
    /// subprocess ranks and drains them; only the leader forward moves
    /// here.
    #[cfg(feature = "cuda")]
    TpForwardLogitsWithImages {
        handle: TpHandle,
        tokens: Vec<u32>,
        offset: usize,
        image_token_id: u32,
        image_data_uris: Vec<String>,
        chunk_size: usize,
        reply: oneshot::Sender<Result<Vec<f32>>>,
    },
    /// Load a Z-Image diffusers pipeline (#198) on the worker thread.
    /// The dispatch handler builds the DiT + VAE resident (and the
    /// text encoder too when `te_resident`), inserts the pipeline into
    /// the image slab, and returns the fresh `ImageHandle`. File
    /// resolution (hf-hub) happens on the async side; the worker only
    /// touches local paths.
    LoadImage {
        files: crate::harness::image::ZImageFiles,
        model_id: String,
        /// Run the text encoder on the CPU (default): keeps the ~8 GB
        /// Qwen3-4B off the GPU so the 24 GB tier fits the DiT + VAE
        /// + decode transients.
        te_on_cpu: bool,
        te_resident: bool,
        /// In-situ quantization dtype for the DiT (#204); `None` loads
        /// dense BF16.
        quant: Option<candle_core::quantized::GgmlDType>,
        reply: oneshot::Sender<Result<ImageHandle>>,
    },
    /// Remove the pipeline from the image slab and drop it on the
    /// worker thread. Mirrors `DropArch`.
    DropImage {
        handle: ImageHandle,
        reply: oneshot::Sender<()>,
    },
    /// Run one full text-to-image generation (#198): staged text-encode
    /// → denoise loop → VAE decode, entirely on the worker thread. The
    /// reply carries CPU-side packed RGB plus the phase timing — no
    /// device tensor escapes. Prompt tokenization happens on the async
    /// side (`params.tokens` / `params.negative_tokens` are ids).
    ///
    /// One job per generation, intentionally: a denoise loop saturates
    /// the device, so finer-grained jobs would only add channel hops.
    /// Cancellation is coarse (job granularity) — acceptable at the
    /// ~7 s/1024² scale measured on the 2026-07-29 bench.
    GenerateImage {
        handle: ImageHandle,
        params: crate::harness::image::ImageGenParams,
        /// Resolution ceiling from config, enforced again worker-side.
        max_dim: usize,
        reply: oneshot::Sender<Result<crate::harness::image::ImageGenResult>>,
    },
    /// Load one Laya checkpoint directory (#336) — the repo root or one
    /// of its subfolders, already on local disk — into the decision
    /// slab. File resolution (hf-hub) happens on the async side.
    ///
    /// `dtype` is the precision wanted on a GPU; a worker whose device
    /// is the CPU loads in f32 instead (the CPU backend has no bf16
    /// matmul). The reply carries the dtype actually used.
    LoadDecision {
        dir: PathBuf,
        model_id: String,
        dtype: candle_core::DType,
        reply: oneshot::Sender<Result<(DecisionHandle, candle_core::DType)>>,
    },
    /// Remove a decision model from the slab and drop it on the worker
    /// thread. Mirrors `DropArch` / `DropImage`.
    DropDecision {
        handle: DecisionHandle,
        reply: oneshot::Sender<()>,
    },
    /// Score one batch of assembled questions (#336). One job per
    /// request: the whole batch is a single encoder forward, and the
    /// reply is CPU-side scores — no device tensor crosses back.
    Decide {
        handle: DecisionHandle,
        batch: crate::harness::arch::laya::DecisionBatch,
        reply: oneshot::Sender<Result<Vec<crate::harness::arch::laya::DecisionRow>>>,
    },
    /// Load an ACE-Step snapshot (#383) — already on local disk — into
    /// the audio slab. File resolution (hf-hub) happens on the async side.
    LoadAudio {
        files: crate::harness::audio::AudioFiles,
        model_id: String,
        reply: oneshot::Sender<Result<AudioHandle>>,
    },
    /// Remove a music pipeline from the slab and drop it on the worker
    /// thread. Mirrors `DropImage`.
    DropAudio {
        handle: AudioHandle,
        reply: oneshot::Sender<()>,
    },
    /// Render one song (#383): planner, text encoding, denoise and VAE
    /// decode in one job, since a render saturates the device. The reply
    /// is CPU-side samples — no device tensor crosses back.
    GenerateAudio {
        handle: AudioHandle,
        params: crate::harness::audio::AudioGenParams,
        reply: oneshot::Sender<Result<crate::harness::audio::AudioGenResult>>,
    },
    /// Tell the worker to break its dispatch loop and exit. Any jobs
    /// queued after this in the channel reply `Err` to their oneshot
    /// senders (the senders are dropped on the worker's exit, which
    /// the async-side `Receiver::await` maps to `WorkerError::Gone`).
    Shutdown,
}
