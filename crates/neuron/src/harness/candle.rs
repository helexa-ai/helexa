//! Candle harness — in-process inference using huggingface/candle.
//!
//! This is the sole `Harness` implementation. Inference runs inside
//! the neuron process; there is no external subprocess.
//!
//! - Stage 2 wired GGUF (Qwen3 only) load/unload via `quantized_qwen3`.
//! - Stage 3 (this) adds `chat_completion` — a non-streaming OpenAI
//!   compatible chat completion routed to the loaded model's forward
//!   pass on a per-model serialised generation loop.

use super::sampler::{Penalties, Sampler};
use anyhow::{Context, Result};
use async_trait::async_trait;
use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama as llama_dense;
use candle_transformers::models::quantized_llama::ModelWeights as QuantizedLlamaWeights;
use candle_transformers::models::quantized_qwen3::ModelWeights as QuantizedQwen3Weights;
use candle_transformers::models::quantized_qwen3_moe::GGUFQWenMoE;
use candle_transformers::models::qwen3 as qwen3_dense;
use candle_transformers::models::qwen3_moe as qwen3_moe_dense;
use cortex_core::harness::{Harness, HarnessHealth, ModelInfo, ModelSpec};
use cortex_core::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, MessageContent,
};

// `PhaseTiming` is constructed only on the two cuda-gated streaming
// paths (device-worker and TP), so importing it unconditionally warns
// on a CPU-only build and clippy runs with `-D warnings`.
#[cfg(feature = "cuda")]
use crate::wire::PhaseTiming;
use crate::wire::{
    FinishReason, FinishTiming, InferenceEvent, ReasoningTokenPair, ToolCallTokenPair,
    detect_reasoning_token_pair, detect_tool_call_token_pair, openai_chat as wire_chat,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "cuda")]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::sync::{Mutex, RwLock, mpsc};
// Both `.instrument()` call sites live inside `#[cfg(feature = "cuda")]`
// blocks (the worker-path stream spawn and `inference_tp_stream`), so an
// ungated import warns on the CPU build while an absent one breaks the
// CUDA build — which only branch CI compiles.
#[cfg(feature = "cuda")]
use tracing::Instrument;

/// In-process candle harness. Owns the loaded model registry.
pub struct CandleHarness {
    models: Arc<RwLock<HashMap<String, LoadedHandle>>>,
    /// The GGUF each of this host's `[[default_models]]` names (#433),
    /// for loads that name none: a cortex cold load carries no path,
    /// since where a model's files are on this machine is the host's to
    /// say. Set once at startup.
    host_ggufs: std::sync::OnceLock<HashMap<String, String>>,
    /// One gate per model id, held for the whole of that model's load
    /// (#255).
    ///
    /// The membership check in `load_model` is a check-then-act: it takes
    /// the `models` read lock, sees the id absent, releases, and only then
    /// loads. Concurrent callers for the same id all pass that check and
    /// all proceed, each spawning its own TP worker set. On beast
    /// 2026-08-17 that produced FIVE rank-1 workers loading the same shard
    /// onto one card, which exhausted its VRAM so every attempt failed —
    /// and because the failures left traffic unserved, the next request
    /// started another. It does not converge on its own.
    ///
    /// Entries are keyed by model id and never removed. The key space is
    /// the catalogue, so it is bounded and tiny; reclaiming them would
    /// need care to avoid dropping a gate another task is waiting on, for
    /// no benefit worth that risk.
    loading: Arc<tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>>,
    /// Post-resolution source map: scheme → endpoint/token/cache. Built
    /// in `new()` from the operator's `CandleHarnessConfig`; auth tokens
    /// are read from their configured env vars at startup so secrets
    /// don't leak through the config file.
    sources: HashMap<String, ResolvedSource>,
    /// Scheme to substitute for bare `org/name` model ids.
    default_source: String,
    bind_url: String,
    /// One worker thread per CUDA device index that owns its
    /// `CudaContext` for the daemon's lifetime. Populated lazily by
    /// `ensure_device_worker()` when a model is loaded onto a CUDA
    /// device. CPU `Device::Cpu` loads don't get an entry; they have
    /// no context to own. Unused on the no-cuda build (the harness
    /// can still load on CPU for tests, just without worker threads).
    #[allow(dead_code)]
    device_workers: Arc<RwLock<HashMap<u32, Arc<super::device_worker::DeviceWorkerHandle>>>>,
    /// Auto-recovery (#17): model ids whose poisoned context is being
    /// rebuilt via unload+reload, mapped to a devices/capabilities
    /// snapshot taken at trigger time. Insert is the single-flight gate
    /// (one recovery per model in flight); membership lets the request
    /// path answer "recovering, retry shortly" during the reload gap
    /// rather than a bare "not loaded", and the snapshot keeps the
    /// model listed (status `recovering`) in `list_models` while its
    /// registry slot is briefly absent — so cortex holds the route
    /// instead of treating the model as evicted/unknown (#20).
    recovering: Arc<RwLock<HashMap<String, RecoveringSnapshot>>>,
    /// Sender to the background recovery task. The request path enqueues
    /// a poisoned model id here; the task (holding a `Weak<Self>`) runs
    /// the unload→reload→health-gate. Unbounded + tiny (model ids), and
    /// the `recovering` set dedupes, so it can't back up.
    recovery_tx: tokio::sync::mpsc::UnboundedSender<String>,
    /// Prefix-cache settings (#11), applied per loaded model at load
    /// time (snapshot-capable archs only).
    prefix_cache_cfg: crate::config::PrefixCacheConfig,
    /// Context-limit derivation settings (#67), read in `list_models`
    /// to compute each model's advertised `limit{context,input,output}`.
    context_limit_cfg: crate::config::ContextLimitConfig,
    /// Effort-level → reasoning-token rungs (#223), resolved per request
    /// so a caller can bound how long the model thinks.
    reasoning_budget_cfg: super::reasoning_budget::ReasoningBudgetConfig,
    /// Admission-control settings (#53), used to build each loaded model's
    /// [`super::admission::AdmissionController`] at load time.
    admission_cfg: crate::config::AdmissionConfig,
    /// Image-pipeline settings (#198): text-encoder residency and the
    /// resolution ceiling.
    image_cfg: crate::config::ImageConfig,
    /// `[harness.candle.audio]` (#385).
    audio_cfg: crate::config::AudioConfig,
}

/// Devices/capabilities snapshot of a model entering auto-recovery
/// (#20). Captured while the registry slot still exists; `list_models`
/// uses it to keep advertising the model during the unload→reload
/// window, when the slot itself is gone.
#[derive(Debug, Clone, Default)]
struct RecoveringSnapshot {
    devices: Vec<u32>,
    capabilities: Vec<String>,
}

/// One entry in the harness's loaded-model registry. Single-GPU loads
/// land in `Single`; loads with `tensor_parallel > 1` land in `Tp`.
/// The two variants share the same `model_id` key in the map, so
/// `list_models`, `unload_model`, and `inference_endpoint` can walk
/// them uniformly without branching the storage layout.
///
/// `Clone` is cheap: both variants hold `Arc<_>` and cloning just bumps
/// the refcount.
#[derive(Clone)]
pub enum LoadedHandle {
    Single(Arc<LoadedModel>),
    #[cfg(feature = "cuda")]
    Tp(Arc<TpLoadedModel>),
    /// Z-Image text-to-image pipeline (#198).
    Image(Arc<LoadedImageModel>),
    /// Laya decision model (#336): typed questions in, calibrated
    /// option scores out, no text generation.
    Decision(Arc<super::decision_model::LoadedDecisionModel>),
    /// ACE-Step music generation pipeline (#383).
    Audio(Arc<LoadedAudioModel>),
}

impl LoadedHandle {
    pub fn model_id(&self) -> &str {
        match self {
            LoadedHandle::Single(m) => &m.model_id,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => &m.model_id,
            LoadedHandle::Image(m) => &m.model_id,
            LoadedHandle::Audio(m) => &m.model_id,
            LoadedHandle::Decision(m) => &m.model_id,
        }
    }

    /// The spec this model was loaded from (for auto-recovery #17).
    pub fn spec(&self) -> &ModelSpec {
        match self {
            LoadedHandle::Single(m) => &m.spec,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => &m.spec,
            LoadedHandle::Image(m) => &m.spec,
            LoadedHandle::Audio(m) => &m.spec,
            LoadedHandle::Decision(m) => &m.spec,
        }
    }

    pub fn devices(&self) -> Vec<u32> {
        match self {
            LoadedHandle::Single(m) => m.devices.clone(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.devices.clone(),
            LoadedHandle::Image(m) => m.devices.clone(),
            LoadedHandle::Audio(m) => m.devices.clone(),
            LoadedHandle::Decision(m) => m.devices.clone(),
        }
    }

    /// True if an earlier inference left the device context in an
    /// unrecoverable state. Surfaced in `/models` so cortex (and an
    /// operator running `curl beast:13131/models`) can see at a glance
    /// that the model needs unload+reload.
    pub fn is_poisoned(&self) -> bool {
        match self {
            LoadedHandle::Single(m) => m.poisoned.load(Ordering::Acquire),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.poisoned.load(Ordering::Acquire),
            LoadedHandle::Image(m) => m.poisoned.load(Ordering::Acquire),
            LoadedHandle::Audio(m) => m.poisoned.load(Ordering::Acquire),
            LoadedHandle::Decision(m) => m.poisoned.load(Ordering::Acquire),
        }
    }

    /// Current admission load (#53): `(in_flight, queue_depth)`. Lock-free,
    /// so `/health` can read it without contending with inference.
    pub fn load(&self) -> (usize, usize) {
        match self {
            LoadedHandle::Single(m) => (m.admission.in_flight(), m.admission.queue_depth()),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => (m.admission.in_flight(), m.admission.queue_depth()),
            LoadedHandle::Image(m) => (m.admission.in_flight(), m.admission.queue_depth()),
            LoadedHandle::Audio(m) => (m.admission.in_flight(), m.admission.queue_depth()),
            LoadedHandle::Decision(m) => (m.admission.in_flight(), m.admission.queue_depth()),
        }
    }

    /// Configured admission ceiling (#137): `(max_in_flight, max_queue_depth)`.
    /// The saturation denominator + burst capacity, advertised on `/health`
    /// so cortex can publish `in_flight / max_in_flight` without guessing.
    pub fn capacity(&self) -> (usize, usize) {
        match self {
            LoadedHandle::Single(m) => (m.admission.max_in_flight(), m.admission.max_queue_depth()),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => (m.admission.max_in_flight(), m.admission.max_queue_depth()),
            LoadedHandle::Image(m) => (m.admission.max_in_flight(), m.admission.max_queue_depth()),
            LoadedHandle::Audio(m) => (m.admission.max_in_flight(), m.admission.max_queue_depth()),
            LoadedHandle::Decision(m) => {
                (m.admission.max_in_flight(), m.admission.max_queue_depth())
            }
        }
    }

    /// Anonymous seats held and permitted (#262):
    /// `(anon_in_flight, anon_max_in_flight)`. Advertised on `/health` so an
    /// operator can see how much of a model's load is unattributable, and
    /// how close it is to the ceiling that keeps it from starving
    /// identified callers.
    pub fn anon_load(&self) -> (usize, usize) {
        match self {
            LoadedHandle::Single(m) => (
                m.admission.anon_in_flight(),
                m.admission.anon_max_in_flight(),
            ),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => (
                m.admission.anon_in_flight(),
                m.admission.anon_max_in_flight(),
            ),
            LoadedHandle::Image(m) => (
                m.admission.anon_in_flight(),
                m.admission.anon_max_in_flight(),
            ),
            LoadedHandle::Audio(m) => (
                m.admission.anon_in_flight(),
                m.admission.anon_max_in_flight(),
            ),
            LoadedHandle::Decision(m) => (
                m.admission.anon_in_flight(),
                m.admission.anon_max_in_flight(),
            ),
        }
    }

    /// Close this model's admission so nothing new is admitted (#256).
    pub fn close_admission(&self) {
        match self {
            LoadedHandle::Single(m) => m.admission.close(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.admission.close(),
            LoadedHandle::Image(m) => m.admission.close(),
            LoadedHandle::Audio(m) => m.admission.close(),
            LoadedHandle::Decision(m) => m.admission.close(),
        }
    }

    /// Cumulative admission rejections by reason (#137) — the load-shedding
    /// signal surfaced on `/health`.
    pub fn rejections(&self) -> super::admission::RejectionCounts {
        match self {
            LoadedHandle::Single(m) => m.admission.rejections(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.admission.rejections(),
            LoadedHandle::Image(m) => m.admission.rejections(),
            LoadedHandle::Audio(m) => m.admission.rejections(),
            LoadedHandle::Decision(m) => m.admission.rejections(),
        }
    }

    /// This model's KV budget and its unreserved remainder, in MiB (#257).
    /// `(0, 0)` when the gate is disabled.
    pub fn kv_budget(&self) -> (u64, u64) {
        let admission = match self {
            LoadedHandle::Single(m) => &m.admission,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => &m.admission,
            LoadedHandle::Image(m) => &m.admission,
            LoadedHandle::Audio(m) => &m.admission,
            LoadedHandle::Decision(m) => &m.admission,
        };
        (admission.kv_budget_mb(), admission.kv_available_mb())
    }

    /// Live throughput EMAs (#137): `(prefill_tok_s, decode_tok_s)`, each
    /// `0.0` until its phase has a sample.
    pub fn rates(&self) -> (f64, f64) {
        let ema: &super::context_limit::ThroughputEma = match self {
            LoadedHandle::Single(m) => &m.prefill_rate,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => &m.prefill_rate,
            // Image models have no token throughput; steps/sec lives in
            // the per-request timing instead.
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                return (0.0, 0.0);
            }
        };
        (ema.get().unwrap_or(0.0), ema.decode().unwrap_or(0.0))
    }

    /// Modalities the loaded model supports. Stage B7 (single-GPU) +
    /// TP-vision (#12) — both single-GPU and TP loads advertise
    /// `"vision"` when a replicated vision tower materialised.
    pub fn capabilities(&self) -> Vec<String> {
        if matches!(self, LoadedHandle::Image(_)) {
            return vec!["image".to_string()];
        }
        if matches!(self, LoadedHandle::Decision(_)) {
            return vec!["decision".to_string()];
        }
        if matches!(self, LoadedHandle::Audio(_)) {
            return vec![cortex_core::audio::CAPABILITY.to_string()];
        }
        let mut caps = vec!["text".to_string()];
        let has_vision = match self {
            LoadedHandle::Single(m) => m.has_vision,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.has_vision,
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                unreachable!("handled above")
            }
        };
        if has_vision {
            caps.push("vision".to_string());
        }
        caps
    }

    /// Whether a request for this model would be accepted right now, or
    /// rejected before any device work (#245).
    ///
    /// Resident is not the same as servable. When something outside
    /// neuron eats the device's free VRAM — a leaked desktop compositor
    /// did exactly this in production — requests are rejected while the
    /// model stays `loaded` and the node keeps answering polls. cortex
    /// kept routing there and passed the 503 to clients, and because
    /// `helexa/small` lived only on that node, the whole tier was down
    /// while the fleet reported itself healthy.
    ///
    /// Asks [`check_vram`] — the *same* function the request itself is
    /// checked against — at the cheapest possible request: an empty
    /// prompt plus the configured output reserve. If even that will not
    /// fit, nothing this model can be asked will fit. An earlier version
    /// re-implemented only the static floor and was wrong within hours:
    /// a freshly-loaded 27B reported servable at 4948 MiB free while the
    /// length-aware backstop rejected every request.
    ///
    /// Reads the **cached** free VRAM for the reason `derived_limit`
    /// does: this runs on `GET /models`, and a live query would queue
    /// behind inference on the device worker and stall the control
    /// plane. Stale by seconds is the right trade against a condition
    /// that persists for hours.
    ///
    /// `None` for anything it cannot evaluate: CPU loads (no device
    /// budget), image models (no prefill path), and a cache not yet
    /// seeded. Absent means "no opinion", never "unservable".
    pub fn servability(
        &self,
        cfg: &crate::config::ContextLimitConfig,
    ) -> Option<cortex_core::harness::ModelServability> {
        let (free_mb, profile) = match self {
            LoadedHandle::Single(m) => (m.last_free_mb.load(Ordering::Acquire), m.context_profile),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => (m.last_free_mb.load(Ordering::Acquire), m.context_profile),
            // Image generation has its own VRAM path and no prefill
            // floor, so this check would say nothing useful about it.
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                return None;
            }
        };
        // `0` is the CPU-load and missing-worker sentinel — the same one
        // `check_vram` skips on. Nothing to assert either way.
        if free_mb == 0 {
            return None;
        }
        // With the KV gate enabled (#257), capacity is admission's job:
        // free VRAM is *supposed* to sit near zero while long sequences
        // are resident, and a request that does not fit queues rather
        // than failing. Reporting "unservable" then is not just noise —
        // cortex reads it as a dead location and tries to EVICT the model
        // out from under the session that is using it (observed live
        // 2026-08-15: `skipping loaded-but-unservable` → `evicting model`
        // → eviction 404s → cold-load → proxy anyway). A model whose
        // budget can still admit work is servable, full stop.
        //
        // The live-VRAM question below is kept for the case the gate
        // cannot answer — no budget published, i.e. a CPU load or an arch
        // with no context profile — which is also the case #245 was
        // written for: VRAM eaten by something *outside* neuron, where no
        // reservation accounting would ever see it.
        let (kv_budget_mb, _) = self.kv_budget();
        servability_from(kv_budget_mb, free_mb, profile.as_ref(), cfg)
    }
}

/// The snapshot directory a model's sidecars sit in: the tokenizer's,
/// or above it for a tokenizer in [`CandleHarness::COMPAT_TOKENIZER_DIR`]
/// (`generation_config.json` stays at the repo root).
fn model_dir(tokenizer_path: &std::path::Path) -> PathBuf {
    let dir = tokenizer_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    match dir.file_name() {
        Some(n) if n == CandleHarness::COMPAT_TOKENIZER_DIR => {
            dir.parent().unwrap_or(dir).to_path_buf()
        }
        _ => dir.to_path_buf(),
    }
}

/// Whether a load holds its routed experts in host memory (#318).
///
/// The spec decides when it says. When it does not — a cortex cold load
/// leaves it unset, since residency is the host's call — a qwen4_exp
/// model with a GGUF for the native engine (#433) is host-resident: that
/// engine serves it no other way, and 241 GB of experts fit no card.
fn experts_on_host(spec: &ModelSpec, config_path: &std::path::Path, engine_gguf: bool) -> bool {
    match spec.expert_residency {
        Some(cortex_core::harness::ExpertResidency::Host) => true,
        Some(cortex_core::harness::ExpertResidency::Device) => false,
        None => {
            engine_gguf
                && std::fs::read_to_string(config_path)
                    .ok()
                    .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                    .is_some_and(|v| {
                        v.get("model_type")
                            .and_then(|x| x.as_str())
                            .is_some_and(super::arch::qwen4_exp::config::is_family)
                    })
        }
    }
}

/// The serviceability decision, split from [`LoadedHandle::servability`] so
/// it can be tested without a loaded model on a GPU.
fn servability_from(
    kv_budget_mb: u64,
    free_mb: u64,
    profile: Option<&super::context_limit::ContextProfile>,
    cfg: &crate::config::ContextLimitConfig,
) -> Option<cortex_core::harness::ModelServability> {
    use cortex_core::harness::ModelServability;
    if kv_budget_mb > 0 {
        return Some(ModelServability {
            ok: true,
            reason: None,
            detail: None,
        });
    }
    {
        match check_vram(0, None, free_mb, profile, cfg) {
            Ok(()) => Some(ModelServability {
                ok: true,
                reason: None,
                detail: None,
            }),
            // `check_vram` only rejects for one reason, and naming the
            // variant keeps this exhaustive if that ever stops being
            // true. The string matches the code api.rs gives the client,
            // so an operator sees the same word in both places.
            Err(InferenceError::InsufficientVram {
                free_mb,
                required_mb,
            }) => Some(ModelServability {
                ok: false,
                reason: Some("insufficient_vram".to_string()),
                detail: Some(format!(
                    "{free_mb} MiB free, need at least {required_mb} MiB"
                )),
            }),
            Err(other) => Some(ModelServability {
                ok: false,
                reason: Some("unavailable".to_string()),
                detail: Some(other.to_string()),
            }),
        }
    }
}

impl LoadedHandle {
    /// `true` when the model's tokenizer contains recognised tool-call
    /// marker tokens (`<tool_call>` / `</tool_call>` convention).
    pub fn has_tool_call(&self) -> bool {
        match self {
            LoadedHandle::Single(m) => m.tool_call_tokens.is_some(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.tool_call_tokens.is_some(),
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => false,
        }
    }

    /// `true` when the model's tokenizer contains recognised reasoning
    /// marker tokens (`<think>` / `</think>` or similar).
    pub fn has_reasoning(&self) -> bool {
        match self {
            LoadedHandle::Single(m) => m.reasoning_tokens.is_some(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.reasoning_tokens.is_some(),
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => false,
        }
    }

    /// The operator's `preserve_thinking` for this model, advertised so
    /// an A/B run can be stamped with the value it ran under.
    pub fn preserve_thinking(&self) -> Option<bool> {
        match self {
            LoadedHandle::Single(m) => m.preserve_thinking,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.preserve_thinking,
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => None,
        }
    }

    /// Effort rungs the model's template accepts (#290).
    pub fn reasoning_efforts(&self) -> super::reasoning_effort::SupportedEfforts {
        match self {
            LoadedHandle::Single(m) => m.reasoning_efforts.clone(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.reasoning_efforts.clone(),
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                Default::default()
            }
        }
    }

    /// Self-derived `limit{context,input,output}` (#67) from this model's
    /// captured physics + live tightest-card free VRAM + its self-measured
    /// prefill rate (the configured bootstrap estimate until the first
    /// sample lands). `None` for arches without a context profile
    /// (GGUF/CPU/non-qwen3_5) or when the derivation is disabled — those
    /// advertise no limit and fall back to the static prompt cap.
    ///
    /// `NEURON_MAX_PROMPT_TOKENS`, when explicitly set, is applied as a
    /// clamp-only upper bound on the derived `context` — a backstop, not
    /// the authority. Unset → no clamp; the derivation stands alone.
    /// Refresh the cached free-VRAM reading used by [`Self::derived_limit`]
    /// (#53). Queries the device worker — so it MUST run off the request
    /// path (background refresher / load-time seed), never from a control
    /// endpoint, since the query queues behind inference on the worker.
    /// Single-GPU caches the device's free VRAM; TP caches the tightest
    /// free across ranks (the same value `derived_limit` used pre-cache).
    pub async fn refresh_free_mb(&self) {
        let free = match self {
            LoadedHandle::Single(m) => m.query_vram().await.0,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.query_vram_tightest_free_mb().await,
            // No context-limit derivation for image models; nothing to cache.
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => return,
        };
        // Don't clobber a good cached value with a transient `0`
        // (worker gone/poisoned sentinel).
        if free > 0 {
            match self {
                LoadedHandle::Single(m) => m.last_free_mb.store(free, Ordering::Release),
                #[cfg(feature = "cuda")]
                LoadedHandle::Tp(m) => m.last_free_mb.store(free, Ordering::Release),
                LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {}
            }
        }
    }

    pub fn derived_limit(
        &self,
        cfg: &crate::config::ContextLimitConfig,
    ) -> Option<cortex_core::harness::ModelLimit> {
        if !cfg.enabled {
            return None;
        }
        // Read the *cached* free VRAM — never query the device worker here.
        // This runs on `GET /models`; a live query would queue behind
        // inference on the worker thread and stall the control plane (#53).
        // The cache is refreshed off the request path (load + background task).
        let (profile, free_mb, rate) = match self {
            LoadedHandle::Single(m) => (
                m.context_profile?,
                m.last_free_mb.load(Ordering::Acquire),
                m.prefill_rate.get(),
            ),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => (
                m.context_profile?,
                m.last_free_mb.load(Ordering::Acquire),
                m.prefill_rate.get(),
            ),
            // Token limits are meaningless for image generation.
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                return None;
            }
        };
        let rate = rate.unwrap_or(cfg.bootstrap_prefill_tok_per_sec);
        // The KV budget admission will actually grant. Advertising past
        // it hands a client a context it can only discover is a lie by
        // hitting `413 prompt_too_long_for_vram` mid-session.
        let kv_budget_mb = match self {
            LoadedHandle::Single(m) => m.admission.kv_budget_mb(),
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => m.admission.kv_budget_mb(),
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                unreachable!("derived_limit returned above")
            }
        };
        let limit = super::context_limit::derive_limit(
            &profile,
            free_mb,
            rate,
            max_prompt_tokens_clamp(),
            kv_budget_mb,
            cfg,
        );
        // Refresh the request-path enforcement cap (#67 phase 5b): the
        // prompt cap tracks the derived input, so a VRAM-tight host
        // rejects a prompt that wouldn't fit rather than OOMing
        // mid-prefill. `input` is `Some` whenever a profile exists.
        if let Some(input) = limit.input {
            let cap = match self {
                LoadedHandle::Single(m) => &m.derived_input_cap,
                #[cfg(feature = "cuda")]
                LoadedHandle::Tp(m) => &m.derived_input_cap,
                LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                    unreachable!("derived_limit returned above")
                }
            };
            cap.store(input, Ordering::Release);
        }
        Some(limit)
    }
}

/// The reply budget, cut so prompt and reply fit a model's hard
/// sequence cap (#430): the reply then ends with `length` where the
/// model's state would otherwise run out.
fn cap_to_sequence(max_new: usize, prompt_len: usize, cap: Option<usize>) -> usize {
    match cap {
        Some(cap) => max_new.min(cap.saturating_sub(prompt_len)),
        None => max_new,
    }
}

/// Reference to one stored prefix snapshot (#11). CUDA loads keep the
/// snapshot tensors in the device worker and hold only the opaque id
/// here; CPU loads hold the snapshot itself (no context-affinity
/// constraint on CPU tensors). TP loads hold the pool-minted id every
/// rank stored its shard snapshot under.
#[derive(Clone)]
pub enum KvSnapshotRef {
    Worker(super::device_worker::KvSnapshotId),
    Local(Arc<super::arch::snapshot::KvCacheSnapshot>),
    #[cfg(feature = "cuda")]
    Tp(u64),
}

/// Per-model prefix-cache registry: matching/eviction bookkeeping in
/// `prefix_cache::PrefixCache`, snapshot refs as the payload. Guarded
/// by a std Mutex — every access is short and already serialised by
/// `LoadedModel::inference_lock`.
pub type ModelPrefixCache = std::sync::Mutex<super::prefix_cache::PrefixCache<KvSnapshotRef>>;

/// A loaded Z-Image text-to-image pipeline (#198). The DiT/VAE (and
/// optionally the text encoder) live in the device worker's image
/// slab, addressed via [`Self::handle`]; this async-side struct holds
/// only the tokenizer, admission bookkeeping, and the opaque handle.
///
/// Unlike [`LoadedModel`] there is no KV cache, no context limit, and
/// no streaming: a generation is one `Job::GenerateImage` round-trip
/// with a static VRAM footprint.
pub struct LoadedImageModel {
    pub model_id: String,
    pub spec: ModelSpec,
    pub devices: Vec<u32>,
    pub tokenizer: Tokenizer,
    pub worker: Arc<super::device_worker::DeviceWorkerHandle>,
    pub handle: super::device_worker::ImageHandle,
    /// Set when a generation returns a driver-level error, mirroring
    /// the text models' poison contract: subsequent requests
    /// fast-reject and `/models` reports `poisoned`.
    pub poisoned: Arc<AtomicBool>,
    /// Admission control (#53) with `max_in_flight` forced to 1 — a
    /// denoise loop saturates the device, so concurrency waits in the
    /// queue, not on the card.
    pub admission: super::admission::AdmissionController,
    /// Serializes generations behind admission, same belt-and-braces
    /// layering as text's `inference_lock`.
    pub inference_lock: Arc<tokio::sync::Mutex<()>>,
    /// Resolution ceiling (pixels per side) enforced before admission.
    pub max_dim: usize,
}

impl LoadedImageModel {
    /// `(free_mb, total_mb)` for this model's device, via the worker.
    pub async fn query_vram(&self) -> (u64, u64) {
        self.worker.query_vram().await.unwrap_or_default()
    }
}

/// A loaded music pipeline (#383): one copy per replica device (#397).
/// Every component of a copy lives in its device worker's audio slab,
/// addressed via [`AudioReplica::handle`]; this async-side struct holds
/// admission bookkeeping and the model's limits. A render is one
/// `Job::GenerateAudio` round-trip on one replica.
pub struct LoadedAudioModel {
    pub model_id: String,
    pub spec: ModelSpec,
    /// Every device a copy lives on.
    pub devices: Vec<u32>,
    pub replicas: Vec<AudioReplica>,
    /// Which copies are idle; a render holds one for its whole duration.
    pub pool: Arc<super::replica::ReplicaPool>,
    /// Whether the snapshot carried a song planner.
    pub has_planner: bool,
    /// What a request may ask of this model; validated before admission.
    pub limits: cortex_core::audio::AudioLimits,
    /// Set once every replica's device has failed: requests fast-reject
    /// and `/models` reports `poisoned`.
    pub poisoned: Arc<AtomicBool>,
    /// Admission control (#53) with one in-flight slot per replica — a
    /// render saturates its device. The cortex job queue is the real
    /// backlog.
    pub admission: super::admission::AdmissionController,
}

/// One copy of a music pipeline (#397).
pub struct AudioReplica {
    pub device: u32,
    pub worker: Arc<super::device_worker::DeviceWorkerHandle>,
    pub handle: super::device_worker::AudioHandle,
}

impl LoadedAudioModel {
    /// Per-replica load for `/health`; empty for a single copy, whose
    /// load the model-level numbers already say.
    pub fn replica_loads(&self) -> Vec<cortex_core::discovery::ReplicaLoad> {
        if self.replicas.len() < 2 {
            return Vec::new();
        }
        self.replicas
            .iter()
            .enumerate()
            .map(|(i, r)| cortex_core::discovery::ReplicaLoad {
                device: r.device,
                in_flight: self.pool.in_flight(i),
                healthy: self.pool.is_healthy(i),
            })
            .collect()
    }
}

/// The devices a music model's copies go on (#397): one per entry of
/// `replicas`, or the model's single device when it is not replicated.
///
/// `"per-device"` means every device the model may use: its `devices` when
/// the spec names them, else every CUDA device on the host.
fn replica_devices(
    replicas: Option<&cortex_core::harness::Replicas>,
    devices: Option<&[u32]>,
    device_count: fn() -> usize,
) -> Result<Vec<u32>> {
    use cortex_core::harness::Replicas;
    let picked = match replicas {
        None => vec![devices.and_then(|d| d.first().copied()).unwrap_or(0)],
        Some(Replicas::Devices(list)) => list.clone(),
        Some(Replicas::PerDevice) => match devices {
            Some(d) if !d.is_empty() => d.to_vec(),
            _ => (0..device_count() as u32).collect(),
        },
    };
    anyhow::ensure!(
        !picked.is_empty(),
        "replicas = \"per-device\" found no CUDA devices"
    );
    let mut seen = std::collections::HashSet::new();
    for d in &picked {
        anyhow::ensure!(seen.insert(*d), "replicas lists device {d} twice");
    }
    Ok(picked)
}

/// CUDA devices on this host; 0 without CUDA.
fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        cudarc::driver::CudaContext::device_count().map_or(0, |n| n.max(0) as usize)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

/// A loaded model with its tokenizer, device placement, and architecture-
/// specific weights. The `arch` is `Arc<Mutex<>>` so the lock guard can be
/// moved into `spawn_blocking` for synchronous candle forward passes.
/// Collect the sampling knobs a request expressed (#272).
///
/// Everything optional — absent means "no opinion", which defers to the
/// model's `generation_config.json` and then to the built-in fallback.
/// Kept in one place so a new knob is added once rather than at each of
/// the four request-handling paths.
/// The reasoning-token budget this request asked for, if any (#223).
///
/// Two inlets converge on `extra.reasoning`: Anthropic's
/// `thinking.budget_tokens` (normalised in translation) and the explicit
/// `reasoning.max_tokens` extension. `reasoning.effort` is deliberately
/// **not** one of them — see below.
///
/// An explicit `reasoning.max_tokens` wins. Failing that, the budget is
/// the caller's own output budget less `answer_reserve_tokens`, so an
/// OpenAI-shaped client — which has no way to send a token count — still
/// gets an answer rather than a think block that eats the lot.
///
/// Effort levels used to be mapped onto a token ladder here and enforced
/// by force-injecting `</think>` at the limit. That ladder was removed
/// outright on 2026-08-30 — it had been unreachable since #290 and read
/// as though effort still set a budget. That made effort mean two
/// incompatible things at once: a prompt instruction to the model, and a
/// guillotine applied to it. On `Qwen/Qwen3.8-27B` the model was told to
/// reason at `xhigh` (the template default, because the caller's effort
/// never reached the template) and cut off at `medium`'s 12,288 tokens —
/// twice, to the token, in one agentic session — leaving it to answer
/// from an unfinished plan.
///
/// Effort now reaches the model through its own template, where it is a
/// trained control. The governor stays as a backstop for a caller that
/// asks for a hard cap, which is what #223's runaway-think-block concern
/// actually needs.
///
/// `None` means unbounded — reachable by configuring
/// `answer_reserve_tokens = 0`, or when the reserve is not smaller than
/// the whole output budget (a budget so small that reserving from it
/// would leave no room to think at all; better to think freely and let
/// the output cap bite than to emit a stub).
fn requested_reasoning_budget(
    request: &ChatCompletionRequest,
    cfg: &super::reasoning_budget::ReasoningBudgetConfig,
    max_new: usize,
) -> Option<usize> {
    if let Some(explicit) = request
        .extra
        .get("reasoning")
        .and_then(|r| r.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .filter(|n| *n > 0)
    {
        return Some(explicit as usize);
    }
    let reserve = cfg.answer_reserve_tokens;
    if reserve == 0 || reserve >= max_new {
        return None;
    }
    Some(max_new - reserve)
}

fn requested_sampling(request: &ChatCompletionRequest) -> super::sampling::RequestedSampling {
    super::sampling::RequestedSampling {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        seed: request.seed,
        repeat_penalty: request.repetition_penalty,
        repeat_last_n: request.repeat_last_n,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
    }
}

/// Which API surface a request arrived on.
///
/// Carried into the tracing span because neuron translates
/// `/v1/responses` into a chat request at the door
/// (`openai_responses::request_to_chat`) and every line after that
/// point — spans, finish lines, rendered prompts — is emitted by the
/// shared chat path. Without this the journal reads as though every
/// client used `/v1/chat/completions`, which is not a missing detail
/// but an actively wrong one: it says something false about the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireSurface {
    /// `POST /v1/chat/completions`
    Chat,
    /// `POST /v1/responses`
    Responses,
}

impl WireSurface {
    /// The value recorded as `wire=` on every span, matching the names
    /// cortex already logs via `log_inbound` so the two journals join.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "openai-chat",
            Self::Responses => "openai-responses",
        }
    }
}

pub struct LoadedModel {
    pub model_id: String,
    /// What the model published in `generation_config.json` (#272).
    /// Defaults for any sampling field the request leaves unset — so a
    /// caller that says nothing gets what the model's authors intended
    /// rather than an untruncated distribution.
    pub generation_defaults: super::sampling::ModelGenerationDefaults,
    /// Local (async-side) handle to the model architecture. `Some`
    /// only when the model loaded onto the CPU device (no CUDA
    /// available); the inference path then takes this mutex via
    /// `spawn_blocking` and runs candle ops on the CPU backend.
    /// `None` when the model loaded onto a CUDA device — in that case
    /// the architecture lives in the worker thread's slab and is
    /// addressed via [`Self::arch_handle`].
    pub arch: Option<Arc<Mutex<ModelArch>>>,
    pub tokenizer: Tokenizer,
    pub device: Device,
    pub quant: Option<String>,
    pub devices: Vec<u32>,
    /// Set to `true` after any forward / kv-cache call fails. A CUDA
    /// driver error (OOM, illegal address) leaves the device's context
    /// in an unrecoverable state — subsequent kernels can hang, return
    /// garbage, or hit another illegal address. The harness refuses
    /// further inference against a poisoned model and reports a clear
    /// error so an operator knows to unload+reload to recover. See
    /// the 2026-05-26 beast incident where a 14k-token prefill OOM
    /// silently turned every subsequent request into a stuck wait.
    pub poisoned: Arc<AtomicBool>,
    /// Handle to the per-device CUDA worker thread for this model's
    /// device. `None` for CPU loads (no context to own). VRAM queries
    /// and — for CUDA loads — forward / kv-cache / drop ops route
    /// through this handle so the device's CUDA context stays bound
    /// to one OS thread for the daemon's lifetime.
    pub worker: Option<Arc<super::device_worker::DeviceWorkerHandle>>,
    /// Index into the worker's `ModelArch` slab. `Some` iff the model
    /// loaded onto a CUDA device and was successfully transferred to
    /// the worker; in that case [`Self::arch`] is `None`. The two
    /// fields are mutually exclusive.
    pub arch_handle: Option<super::device_worker::ArchHandle>,
    /// Serialises chat-completion requests against this model. Held
    /// from the start of `clear_kv_cache` through the last decode
    /// step, so concurrent requests can't interleave their KV-cache
    /// mutations. Without this, two requests' chunked-prefill
    /// `clear → forward(chunk0) → forward(chunk1) → ...` sequences
    /// could end up sharing a cache between them — the device worker
    /// channel serialises individual jobs, but not the sequence
    /// boundary. Observed on benjy 2026-05-27 18:41 when agent-zero's
    /// memorize extensions fired in parallel and produced a
    /// shape-mismatch failure mid-prefill. Mirrors TpLoadedModel.pool
    /// for the TP path (which already had this invariant by accident
    /// because the pool lock covered the same window).
    pub inference_lock: Arc<tokio::sync::Mutex<()>>,
    /// Bounded admission scheduler (#53). Gated *before* `inference_lock`
    /// so a busy model refuses overflow fast instead of growing an
    /// unbounded, untimed queue of lock waiters.
    pub admission: super::admission::AdmissionController,
    /// Open/close token IDs for the reasoning marker this model
    /// emits, populated once at load time by probing the tokenizer's
    /// added-tokens table. `None` for non-reasoning models or
    /// reasoning models whose markers aren't single tokens. When
    /// `Some`, the streaming inference loop splits output into
    /// [`InferenceEvent::TextDelta`] and
    /// [`InferenceEvent::ReasoningDelta`] at the token boundary;
    /// when `None` everything is `TextDelta`.
    pub reasoning_tokens: Option<ReasoningTokenPair>,
    /// Effort rungs this model's own chat template accepts (#290),
    /// discovered at load by rendering it. Empty when the template has
    /// no effort control. Drives both what `/models` advertises and
    /// which value we forward on a request.
    pub reasoning_efforts: super::reasoning_effort::SupportedEfforts,
    /// Operator's `preserve_thinking` for this model, or `None` to let
    /// the template decide (#H7 A/B). See `ModelSpec::preserve_thinking`.
    pub preserve_thinking: Option<bool>,
    /// Open/close token IDs for the model's tool-call marker
    /// pair (`<tool_call>` / `</tool_call>` on Qwen3-Coder / Hermes
    /// / DeepSeek / gpt-oss). `None` for models that don't emit
    /// structured tool calls in this convention; output passes
    /// through as plain text in that case and the consumer parses
    /// the markers itself if it knows how.
    pub tool_call_tokens: Option<ToolCallTokenPair>,
    /// Raw Jinja `chat_template` string loaded from this model's
    /// `tokenizer_config.json` at load time. `None` when the file
    /// is absent / unparseable / lacks the field. When `Some`,
    /// the prompt-build path renders it through `minijinja` with
    /// `chat_template_kwargs` from the request body; when `None`,
    /// the hardcoded Qwen3 ChatML fallback (`format_qwen3_prompt`)
    /// is used. The `NEURON_USE_CHAT_TEMPLATE=false` env var
    /// forces the fallback path even when `Some`.
    pub chat_template: Option<String>,
    /// Vision capability flag derived at load time. `true` iff the
    /// loaded `ModelArch` exposes a vision tower (Stage A4 wires this
    /// from `Qwen3_5ForCausalLM::has_vision`). Used by the chat
    /// completion handler to reject image content on non-vision
    /// models with a structured 400 (Stage B6) and by `/v1/models`
    /// to advertise `capabilities: ["text", "vision"]` (Stage B7).
    pub has_vision: bool,
    /// `<|image_pad|>` token id from `config.json::image_token_id`.
    /// The Stage B prompt-builder uses this to compute expansion
    /// targets and the worker forward uses it to locate splice
    /// positions in the LM input embeddings.
    pub image_token_id: Option<u32>,
    /// `patch_size × spatial_merge_size` — divides a resized pixel
    /// dimension into LM-grid units. Per-image LM token count is
    /// `(h/factor) × (w/factor)` (#14 dynamic resolution). `None` for
    /// text-only models. Set at load time.
    pub image_grid_factor: Option<usize>,
    /// The spec this model was loaded from — retained so auto-recovery
    /// (#17) can `unload_model` + `load_model(spec)` a poisoned model
    /// without an operator reconstructing it.
    pub spec: ModelSpec,
    /// Prefix-cache registry (#11). `None` when the arch has no
    /// snapshot support or the operator disabled the cache — the
    /// request path then clears the KV cache every request, exactly
    /// the pre-#11 behaviour. Dropped with the model, so unload and
    /// auto-recovery invalidate every entry for free (the worker-side
    /// snapshots go with `Job::DropArch`).
    pub prefix_cache: Option<Arc<ModelPrefixCache>>,
    /// Context-limit physics (#67), captured at load. `None` for arches
    /// whose KV layout we don't yet introspect (GGUF/CPU/non-qwen3_5) —
    /// those fall back to the static prompt cap with no advertised limit.
    /// Used to self-derive `limit{context,input,output}` from live free
    /// VRAM + a self-measured throughput ceiling.
    pub context_profile: Option<super::context_limit::ContextProfile>,
    /// Self-measured prefill throughput (tokens/sec) EMA (#67), updated
    /// at the end of each streaming request's prefill phase. Feeds the
    /// throughput ceiling in the derived limit; falls back to the
    /// configured bootstrap estimate before the first sample.
    pub prefill_rate: Arc<super::context_limit::PrefillRateEma>,
    /// Last derived input-token cap (#67), refreshed each time
    /// `derived_limit` runs (i.e. on every `/models` poll). The
    /// request-path enforcement reads this — `0` means "not derived yet"
    /// → fall back to the static `NEURON_MAX_PROMPT_TOKENS`.
    pub derived_input_cap: AtomicUsize,
    /// Cached free VRAM (MiB) for the control plane (#53). `derived_limit`
    /// (served by `GET /models`) reads this instead of querying the device
    /// worker, which during inference is saturated processing forward jobs —
    /// a live query would queue behind them and stall `/models`, tripping
    /// cortex's health poller into marking the node unhealthy. Refreshed off
    /// the request path: seeded at load, then by a background task.
    pub last_free_mb: AtomicU64,
    /// Lockstep batched decode engine (#98). `Some` when the operator
    /// raised `[admission] max_in_flight` above 1 on a snapshot-capable
    /// worker-path model (and `NEURON_BATCHING` isn't 0). Text chat
    /// streams route through it instead of taking `inference_lock` per
    /// request; the engine holds the lock while it has active slots, so
    /// vision and non-streaming requests still serialize safely against
    /// the batch.
    pub engine: Option<super::engine::EngineHandle>,
    /// The longest sequence, prompt and reply, the model can carry
    /// (`ModelArch::sequence_cap`): generation is capped to fit.
    pub sequence_cap: Option<usize>,
}

impl LoadedModel {
    /// Free / total VRAM on this model's device in MiB. Routes the
    /// query through the device worker thread (where the CUDA context
    /// is already bound) rather than rebinding on whatever tokio
    /// thread the caller happens to be on. Returns `(0, 0)` on CPU
    /// loads, or if the worker is gone / poisoned / the cudarc call
    /// itself failed — same sentinel the previous `device_vram_mb`
    /// helper returned, so log field values stay comparable.
    pub async fn query_vram(&self) -> (u64, u64) {
        match &self.worker {
            Some(w) => w.query_vram().await.unwrap_or((0, 0)),
            None => (0, 0),
        }
    }

    /// The enforced prompt-token cap (#67 phase 5b): the last-derived
    /// input budget if one has been computed, else the static
    /// `NEURON_MAX_PROMPT_TOKENS`. Read in the request path so a
    /// VRAM-tight host rejects an over-budget prompt rather than OOMing
    /// mid-prefill.
    pub fn effective_prompt_cap(&self) -> usize {
        match self.derived_input_cap.load(Ordering::Acquire) {
            0 => max_prompt_tokens(),
            n => n,
        }
    }
}

/// Tensor-parallel loaded model. Holds the leader's rank-0 shard
/// (which the inference loop drives via spawn_blocking) and the
/// `WorkerPool` (which drives every non-zero rank over the RPC
/// channel). Both are behind tokio Mutexes so concurrent inference
/// requests against the same model are serialised; concurrent loads
/// for *different* models would each have their own pool.
#[cfg(feature = "cuda")]
pub struct TpLoadedModel {
    pub model_id: String,
    /// What the model published in `generation_config.json` (#272).
    pub generation_defaults: super::sampling::ModelGenerationDefaults,
    pub tokenizer: Tokenizer,
    pub devices: Vec<u32>,
    /// One end-to-end gate: the pool's RPC stream to the subprocess
    /// workers isn't safe to use concurrently. After Phase 3 the
    /// leader's `TpLeaderModel` lives in the worker thread's slab,
    /// so this Mutex no longer covers the leader's KV cache; it just
    /// serialises subprocess RPC traffic on the pool's
    /// `Vec<Worker>` channels.
    pub pool: Arc<tokio::sync::Mutex<super::tp::WorkerPool>>,
    /// Bounded admission scheduler (#53), mirroring the single-GPU path.
    /// Gated before the pool lock so an overloaded TP model returns fast
    /// backpressure instead of an unbounded, untimed wait.
    pub admission: super::admission::AdmissionController,
    /// Handle into the leader device worker's TP slab. The boxed
    /// `TpLeaderModel` (with its embedded `Arc<Comm>` clones and
    /// per-rank CUDA tensors) lives on the worker thread; we hold an
    /// opaque index. Forward / clear_kv / unload all route through
    /// `Job::Tp*` against this handle.
    pub leader_handle: super::device_worker::TpHandle,
    /// Candle device for rank 0. Mirrors what
    /// `TpLeaderModel::device()` would return, kept on the struct so
    /// the request path can name the device without an RPC.
    pub leader_device: Device,
    /// Same poisoning gate as [`LoadedModel::poisoned`]. A TP forward
    /// failure (CUDA OOM on any rank, NCCL desync, illegal address) is
    /// terminal: the leader's and workers' CUDA contexts cannot be
    /// reliably reset without restarting the worker subprocesses.
    pub poisoned: AtomicBool,
    /// Worker thread for the leader's CUDA device. Owns the leader's
    /// `CudaContext`, `NcclState`, and the boxed `TpLeaderModel`
    /// referenced by `leader_handle`.
    pub worker: Arc<super::device_worker::DeviceWorkerHandle>,
    /// Same shape as [`LoadedModel::reasoning_tokens`] — open/close
    /// reasoning marker token IDs probed from the tokenizer at
    /// load time. `None` when the model declares no reasoning
    /// markers.
    pub reasoning_tokens: Option<ReasoningTokenPair>,
    /// Effort rungs this model's own chat template accepts (#290),
    /// discovered at load by rendering it. Empty when the template has
    /// no effort control. Drives both what `/models` advertises and
    /// which value we forward on a request.
    pub reasoning_efforts: super::reasoning_effort::SupportedEfforts,
    /// Operator's `preserve_thinking` for this model, or `None` to let
    /// the template decide (#H7 A/B). See `ModelSpec::preserve_thinking`.
    pub preserve_thinking: Option<bool>,
    /// Same shape as [`LoadedModel::tool_call_tokens`].
    pub tool_call_tokens: Option<ToolCallTokenPair>,
    /// Same shape as [`LoadedModel::chat_template`].
    pub chat_template: Option<String>,
    /// Vision capability flag (TP-vision). `true` iff every rank
    /// materialised a replicated vision tower. Mirrors
    /// [`LoadedModel::has_vision`]; drives capability advertising and
    /// the TP vision dispatch.
    pub has_vision: bool,
    /// `<|image_pad|>` token id — same as [`LoadedModel::image_token_id`].
    pub image_token_id: Option<u32>,
    /// Pixel→LM-grid divisor — same as
    /// [`LoadedModel::image_grid_factor`].
    pub image_grid_factor: Option<usize>,
    /// Loading spec, retained for auto-recovery (#17) — see
    /// [`LoadedModel::spec`].
    pub spec: ModelSpec,
    /// Prefix-cache registry (#11) — see [`LoadedModel::prefix_cache`].
    /// Entries hold [`KvSnapshotRef::Tp`] ids; the per-rank snapshot
    /// tensors live on the leader's device worker and in each
    /// subprocess rank, all keyed by the same pool-minted id.
    pub prefix_cache: Option<ModelPrefixCache>,
    /// Context-limit physics (#67) — see [`LoadedModel::context_profile`].
    /// `kv_bytes_per_token_per_card` is the per-rank cost (sharded by the
    /// TP world size), so the VRAM ceiling is computed against the
    /// tightest card's free VRAM across ranks.
    pub context_profile: Option<super::context_limit::ContextProfile>,
    /// Self-measured prefill throughput EMA (#67) — see
    /// [`LoadedModel::prefill_rate`].
    pub prefill_rate: super::context_limit::PrefillRateEma,
    /// Last derived input-token cap (#67) — see
    /// [`LoadedModel::derived_input_cap`].
    pub derived_input_cap: AtomicUsize,
    /// Mint for pool-wide snapshot ids. Plain counter; uniqueness only
    /// needs to hold per model lifetime (snapshots die with the model).
    pub next_snapshot_id: std::sync::atomic::AtomicU64,
    /// Lockstep batched decode engine (#98) — the TP mirror of
    /// `LoadedModel::engine`. Set once at load (after the `Arc` is
    /// built, so the engine can hold a `Weak` back to this model);
    /// unset when `max_in_flight` is 1 or batching is killed. Text
    /// chat streams route through it; the engine holds the pool mutex
    /// while it has active slots.
    pub engine: std::sync::OnceLock<super::engine::EngineHandle>,
    /// Cached tightest free VRAM (MiB) for the control plane (#53) — see
    /// [`LoadedModel::last_free_mb`]. Read by `derived_limit` so `GET /models`
    /// never fans a VRAM query out to the (inference-saturated) TP workers.
    pub last_free_mb: AtomicU64,
}

#[cfg(feature = "cuda")]
impl TpLoadedModel {
    /// Free / total VRAM on the leader's device in MiB. See
    /// [`LoadedModel::query_vram`] for rationale and sentinel
    /// semantics — same pattern, TP just always has a worker because
    /// the harness rejects TP without CUDA at load time.
    pub async fn query_vram(&self) -> (u64, u64) {
        self.worker.query_vram().await.unwrap_or((0, 0))
    }

    /// Minimum free VRAM (MiB) across all ranks' devices — the tightest
    /// card, fanned out via the pool (#67). The VRAM context ceiling is
    /// computed against this, since a non-leader rank is often tighter
    /// than the leader. Returns 0 (treated as "unknown" by the caller)
    /// on any fan-out error or the no-context sentinel.
    pub async fn query_vram_tightest_free_mb(&self) -> u64 {
        let mut pool = self.pool.lock().await;
        pool.query_vram_tightest_free_mb(self.leader_handle)
            .await
            .unwrap_or(0)
    }

    /// The enforced prompt-token cap (#67 phase 5b) — see
    /// [`LoadedModel::effective_prompt_cap`].
    pub fn effective_prompt_cap(&self) -> usize {
        match self.derived_input_cap.load(Ordering::Acquire) {
            0 => max_prompt_tokens(),
            n => n,
        }
    }
}

/// Architecture-specific weights. Each variant covers one (family,
/// source-format) pair; the dense variants take the safetensors path
/// and the `Quantized*` variants take the GGUF path.
///
/// TP currently only works through `Qwen3Dense` (see `tp_qwen3.rs`);
/// every other variant is single-GPU. Quantized variants can't shard
/// across GPUs at all — slicing GGUF super-blocks is intractable —
/// and the new dense families (Llama, Qwen3 MoE) lack their own
/// TP-aware modules yet.
pub enum ModelArch {
    // Qwen3 family
    Qwen3Quantized(QuantizedQwen3Weights),
    Qwen3Dense(qwen3_dense::ModelForCausalLM),
    Qwen3MoeQuantized(GGUFQWenMoE),
    Qwen3MoeDense(qwen3_moe_dense::ModelForCausalLM),

    // Llama family (covers Llama 1/2/3/3.1/3.3). Boxed because the
    // wrapper carries an inline Cache + Config — without indirection
    // the enum's `LlamaDense` variant is several hundred bytes larger
    // than the others (clippy::large_enum_variant).
    LlamaQuantized(QuantizedLlamaWeights),
    LlamaDense(Box<LlamaDense>),

    // Qwen3-Next family (model_type "qwen3_5") — Qwen3.6's
    // architecture. Stage 8c scaffolding only: dispatch + config parse
    // are real; forward bails "not implemented yet". See
    // `arch/qwen3_5.rs` for the open architecture work.
    Qwen3_5Dense(super::arch::qwen3_5::Qwen3_5ForCausalLM),

    // Qwen3.8-Flash-Next (model_type "qwen4_exp") — a new architecture
    // generation, not a Qwen3 variant: four residual streams joined by
    // hyper-connections, QSA sparse attention, and a hashed n-gram
    // table on one layer. Boxed for the same reason as LlamaDense.
    //
    // No snapshot or batched-decode support yet, so it falls through to
    // the "no batched-decode support" arms and serves one request at a
    // time. See `arch/qwen4_exp/` and the epic on #307.
    Qwen4Exp(Box<super::arch::qwen4_exp::model::Qwen4ExpForCausalLM>),
}

impl ModelArch {
    /// One forward step on this arch with the rank-1 vocab logits
    /// extracted. Hides per-family shape differences (some return
    /// `[B, V]`, others `[B, 1, V]`) — every caller gets a `[V]`
    /// tensor ready for sampling.
    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let raw = match self {
            ModelArch::Qwen3Quantized(m) => m.forward(input, offset)?,
            ModelArch::Qwen3Dense(m) => m.forward(input, offset)?,
            ModelArch::Qwen3MoeQuantized(m) => m.forward(input, offset)?,
            ModelArch::Qwen3MoeDense(m) => m.forward(input, offset)?,
            ModelArch::LlamaQuantized(m) => m.forward(input, offset)?,
            ModelArch::LlamaDense(m) => m.forward(input, offset)?,
            ModelArch::Qwen3_5Dense(m) => m.forward(input, offset)?,
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                m.forward(input, offset)?
            }
        };
        squeeze_to_vocab(&raw)
    }

    /// [`Self::forward`] for a greedy draw: the token, when the arch can
    /// pick it beside the logits (`pick` applied there), the `[V]`
    /// logits to draw it from otherwise.
    pub fn forward_greedy(
        &mut self,
        input: &Tensor,
        offset: usize,
        pick: &super::sampler::GreedyPick,
    ) -> Result<super::sampler::Next<Tensor>> {
        use super::sampler::Next;
        match self {
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                Ok(match m.forward_greedy(input, offset, pick)? {
                    Next::Logits(raw) => Next::Logits(squeeze_to_vocab(&raw)?),
                    Next::Token(t) => Next::Token(t),
                })
            }
            _ => Ok(Next::Logits(self.forward(input, offset)?)),
        }
    }

    /// Reset the KV cache before each new request so we don't attend
    /// over a previous request's tokens. Some architectures have an
    /// in-place reset; Llama needs a Cache rebuild (held inline in
    /// the wrapper).
    pub fn clear_kv_cache(&mut self) -> Result<()> {
        match self {
            // Keeps its cache by design: forward() handles the offset.
            ModelArch::Qwen3Quantized(_) => Ok(()),
            ModelArch::Qwen3Dense(m) => {
                m.clear_kv_cache();
                Ok(())
            }
            ModelArch::Qwen3MoeQuantized(_) => Ok(()),
            ModelArch::Qwen3MoeDense(m) => {
                m.clear_kv_cache();
                Ok(())
            }
            ModelArch::LlamaQuantized(_) => Ok(()),
            ModelArch::LlamaDense(m) => m.clear_kv_cache(),
            ModelArch::Qwen3_5Dense(m) => {
                m.clear_kv_cache();
                Ok(())
            }
            // Clears the KV caches, the QSA indexer's separate cache and
            // PLE's carried ids together — a survivor of any one of them
            // reads the previous request's text.
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                m.clear_kv_cache()
            }
        }
    }

    /// Whether this arch can capture/restore prefix snapshots (#11).
    /// Only the in-tree qwen3_5 arch exposes its cache state; the
    /// candle-transformers archs keep theirs private, so they stay on
    /// the clear-every-request path.
    pub fn supports_kv_snapshot(&self) -> bool {
        matches!(self, ModelArch::Qwen3_5Dense(_) | ModelArch::Qwen4Exp(_))
    }

    /// Whether the lockstep batched decode engine (#98) can run this
    /// arch: only qwen3_5 implements [`Self::forward_batch_decode`].
    /// Separate from prefix snapshots, which qwen4_exp has and batching
    /// it does not: a batch cannot assemble QSA's indexer cache, and its
    /// native engine decodes one sequence (#433). A model that cannot
    /// batch serves one request at a time whatever `max_in_flight` says.
    pub fn supports_batched_decode(&self) -> bool {
        matches!(self, ModelArch::Qwen3_5Dense(_))
    }

    /// The longest sequence, prompt and reply together, the model can
    /// carry, where it has a hard one: a qwen4_exp model whose native
    /// engine is its only path (#430). `None` is unbounded here; the
    /// context limit still applies.
    pub fn sequence_cap(&self) -> Option<usize> {
        match self {
            ModelArch::Qwen4Exp(m) => m.sequence_cap(),
            _ => None,
        }
    }

    /// Prompt tokens per forward when the model has its own preference
    /// over [`prefill_chunk_tokens`]; `None` takes the serving default.
    pub fn prefill_chunk(&self) -> Option<usize> {
        match self {
            ModelArch::Qwen4Exp(m) => m.prefill_chunk(),
            _ => None,
        }
    }

    /// Capture the live cache state as a prefix snapshot. See
    /// `arch/qwen3_5/snapshot.rs` for what a snapshot contains and the
    /// copy-semantics constraints.
    pub fn snapshot_kv_cache(&self) -> Result<super::arch::snapshot::KvCacheSnapshot> {
        match self {
            ModelArch::Qwen3_5Dense(m) => Ok(m.snapshot_kv_cache()?),
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                Ok(m.snapshot_kv_cache()?)
            }
            _ => anyhow::bail!("snapshot_kv_cache: architecture has no snapshot support"),
        }
    }

    /// A prompt from `offset` prefilled in one pass, keeping what a
    /// prefix snapshot of its first `cut` cells needs (#433):
    /// `(1, 1, vocab)` logits, or `None` when the architecture cannot and
    /// the caller prefills the two parts in turn.
    pub fn prefill_with_snapshot(
        &mut self,
        input: &Tensor,
        offset: usize,
        cut: usize,
    ) -> Result<Option<Tensor>> {
        match self {
            #[cfg(feature = "strata-kernels")]
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                m.prefill_with_snapshot(input, offset, cut)
            }
            _ => {
                let _ = (input, offset, cut);
                Ok(None)
            }
        }
    }

    /// The snapshot [`Self::prefill_with_snapshot`] kept the state for,
    /// if the sequence it was kept in is still the live one.
    pub fn snapshot_at_cut(&mut self) -> Result<Option<super::arch::snapshot::KvCacheSnapshot>> {
        match self {
            #[cfg(feature = "strata-kernels")]
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                m.snapshot_at_cut()
            }
            _ => Ok(None),
        }
    }

    /// Replace the live cache state with a stored snapshot — the
    /// restore-instead-of-clear half of prefix caching.
    pub fn restore_kv_cache(
        &mut self,
        snap: &super::arch::snapshot::KvCacheSnapshot,
    ) -> Result<()> {
        match self {
            ModelArch::Qwen3_5Dense(m) => Ok(m.restore_kv_cache(snap)?),
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                Ok(m.restore_kv_cache(snap)?)
            }
            _ => anyhow::bail!("restore_kv_cache: architecture has no snapshot support"),
        }
    }

    /// One lockstep batched decode step (#98): `(B, 1)` input, per-row
    /// positions, optional padding mask. Returns `(B, 1, vocab)` — the
    /// caller extracts one logits row per batch row (no
    /// `squeeze_to_vocab`, which would collapse the batch dim). Only
    /// the qwen3_5 arch batches; the engine only forms batches where
    /// [`Self::supports_batched_decode`] holds, so other archs erroring
    /// here is defence in depth.
    pub fn forward_batch_decode(
        &mut self,
        input: &Tensor,
        positions: &[usize],
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        match self {
            ModelArch::Qwen3_5Dense(m) => Ok(m.forward_batch_decode(input, positions, attn_mask)?),
            _ => anyhow::bail!("forward_batch_decode: architecture has no batched-decode support"),
        }
    }

    /// Logits at every position of a multi-token forward: `(B, L,
    /// vocab)`. The speculative verify pass (#96) reads the target's
    /// own token at each drafted position; `squeeze_to_vocab` is
    /// deliberately not applied, as it would collapse the L axis this
    /// exists to keep.
    pub fn forward_multi(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        match self {
            ModelArch::Qwen3_5Dense(m) => Ok(m.forward_multi(input, offset)?),
            _ => anyhow::bail!("forward_multi: architecture has no multi-position logits support"),
        }
    }

    /// Padding mask for a batched decode step — see
    /// `Qwen3_5Model::batch_decode_mask`.
    pub fn batch_decode_mask(
        &self,
        prefix_lens: &[usize],
        padded_len: usize,
        total_len: usize,
    ) -> Result<Option<Tensor>> {
        match self {
            ModelArch::Qwen3_5Dense(m) => {
                Ok(m.batch_decode_mask(prefix_lens, padded_len, total_len)?)
            }
            _ => anyhow::bail!("batch_decode_mask: architecture has no batched-decode support"),
        }
    }

    /// Forward step that splices vision-tower output at
    /// `<|image_pad|>` token positions. Stage B2.
    ///
    /// Only `Qwen3_5Dense` supports this — other architectures error
    /// because they don't have a vision tower. The HTTP layer is
    /// expected to have rejected image content for non-vision models
    /// already (Stage B6); this is a defence-in-depth error path.
    ///
    /// Returns rank-1 `[vocab_size]` logits, same shape contract as
    /// `forward`.
    pub fn forward_with_vision(
        &mut self,
        input: &Tensor,
        offset: usize,
        image_embeds: &Tensor,
        image_token_id: u32,
        grids: &[(usize, usize)],
    ) -> Result<Tensor> {
        let raw = match self {
            ModelArch::Qwen3_5Dense(m) => {
                m.forward_with_vision(input, offset, image_embeds, image_token_id, grids)?
            }
            other => anyhow::bail!(
                "forward_with_vision: architecture {} has no vision tower",
                std::any::type_name_of_val(other)
            ),
        };
        squeeze_to_vocab(&raw)
    }

    /// Chunked image prefill (#18) — encode once, walk the prompt in
    /// `chunk_size` windows splicing per-chunk image-pad rows, return
    /// the final chunk's `[vocab]` logits. Bounds activation memory to
    /// one chunk so a long single-GPU vision context serves instead of
    /// single-shot OOMing. Only `Qwen3_5Dense` has a vision tower.
    pub fn prefill_with_images_chunked(
        &mut self,
        tokens: &[u32],
        offset: usize,
        image_pixels: &[Tensor],
        image_token_id: u32,
        chunk_size: usize,
    ) -> Result<Tensor> {
        let raw = match self {
            ModelArch::Qwen3_5Dense(m) => m.prefill_with_images_chunked(
                tokens,
                offset,
                image_pixels,
                image_token_id,
                chunk_size,
            )?,
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                m.prefill_with_images_chunked(
                    tokens,
                    offset,
                    image_pixels,
                    image_token_id,
                    chunk_size,
                )?
            }
            other => anyhow::bail!(
                "prefill_with_images_chunked: architecture {} has no vision tower",
                std::any::type_name_of_val(other)
            ),
        };
        squeeze_to_vocab(&raw)
    }

    /// `patch_size × spatial_merge_size` for the loaded vision tower —
    /// divides a resized pixel dim into LM-grid units (an image of
    /// resized `(h, w)` yields the LM grid `(h/factor, w/factor)`).
    /// `None` for architectures/checkpoints without a vision tower.
    pub fn vision_grid_factor(&self) -> Option<usize> {
        match self {
            ModelArch::Qwen3_5Dense(m) => m.vision().map(|v| {
                let c = v.config();
                c.patch_size * c.spatial_merge_size
            }),
            ModelArch::Qwen4Exp(m) => m.vision_grid_factor(),
            _ => None,
        }
    }

    /// Encode a preprocessed image into LM-side token embeddings via
    /// the loaded vision tower. Stage A5.
    ///
    /// `image`: device-resident `(C, H, W)` f32 tensor — caller has
    /// already preprocessed via `harness::preprocess::preprocess` and
    /// uploaded to the worker's device. Returns
    /// `(N_lm_tokens, hidden_size)`.
    ///
    /// Errors when the loaded architecture has no vision tower
    /// (text-only checkpoint, or architecture that doesn't support
    /// vision at all). The HTTP layer maps this to a 400 with
    /// `vision_unsupported` so clients see a clean rejection rather
    /// than a confident text-only hallucination.
    pub fn encode_image(&self, image: &Tensor) -> Result<Tensor> {
        match self {
            ModelArch::Qwen3_5Dense(m) => m
                .vision()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "encode_image: this Qwen3.6 checkpoint was loaded without a vision \
                         tower (config.json::vision_config absent or weights missing)"
                    )
                })?
                .forward(image),
            ModelArch::Qwen4Exp(m) => {
                let _native = m.enter_native();
                m.encode_image(image)
            }
            other => anyhow::bail!(
                "encode_image: architecture {} has no vision tower",
                std::any::type_name_of_val(other)
            ),
        }
    }
}

/// Apply a model's `max_in_flight` override to the host's admission
/// settings (#318).
///
/// A free function so the policy can be tested without constructing a
/// harness — and so it is one place rather than the three that read
/// the limit: the controller, and the two batch-engine gates. Those
/// gates reading `self.admission_cfg` directly is what would have made
/// an override that looked applied do nothing: admission would bound
/// the model at 1 while the engine still started with 8 slots.
fn admission_with_override(
    host: &crate::config::AdmissionConfig,
    model: Option<usize>,
) -> crate::config::AdmissionConfig {
    let mut cfg = host.clone();
    // Zero is not "unlimited" and not "none"; it is a config that would
    // admit nothing. Ignore it rather than serve a model that can never
    // run a request.
    if let Some(n) = model.filter(|n| *n > 0) {
        cfg.max_in_flight = n;
    }
    cfg
}

/// Squeeze any leading singleton dims off the logits tensor so the
/// caller gets a rank-1 `[vocab_size]` slice ready for sampling. Bails
/// on a non-singleton leading dim (would mean a batched forward, which
/// no caller emits today).
fn squeeze_to_vocab(t: &Tensor) -> Result<Tensor> {
    let mut t = t.clone();
    while t.dims().len() > 1 {
        if t.dims()[0] != 1 {
            anyhow::bail!(
                "logits expected to start with a singleton dim, got shape {:?}",
                t.dims()
            );
        }
        t = t.squeeze(0)?;
    }
    Ok(t)
}

/// Llama dense wrapper. Bundles candle's `Llama` model with its
/// externally-managed `Cache` plus enough config to rebuild the
/// cache on `clear_kv_cache` (Llama's Cache doesn't expose a reset).
pub struct LlamaDense {
    model: llama_dense::Llama,
    cache: llama_dense::Cache,
    config: llama_dense::Config,
    dtype: DType,
    device: Device,
}

impl LlamaDense {
    /// Constructor used by the dispatch-side loader. Keeps the field
    /// names private while letting the worker thread build a
    /// `LlamaDense` from already-loaded weights without going through
    /// async candle code.
    pub(crate) fn from_parts(
        model: llama_dense::Llama,
        cache: llama_dense::Cache,
        config: llama_dense::Config,
        dtype: DType,
        device: Device,
    ) -> Self {
        Self {
            model,
            cache,
            config,
            dtype,
            device,
        }
    }

    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        Ok(self.model.forward(input, offset, &mut self.cache)?)
    }

    pub fn clear_kv_cache(&mut self) -> Result<()> {
        self.cache = llama_dense::Cache::new(true, self.dtype, &self.config, &self.device)
            .context("rebuild Llama Cache for new request")?;
        Ok(())
    }
}

/// Architectures the dense safetensors path can construct. Keep
/// alphabetical; one entry per supported `config.json#/model_type`
/// value. New entries land alongside a new `ModelArch` variant + a
/// dispatch branch in `load_arch_dense` (plus, for TP, a parallel
/// pattern in `tp_qwen3.rs`).
pub(crate) const DENSE_SUPPORTED_MODEL_TYPES: &[&str] = &[
    "llama",
    "qwen3",
    "qwen3_5",
    "qwen3_moe",
    "qwen3_next",
    "qwen4_exp",
    "qwen4_moe",
];

/// Pre-flight check the operator's `config.json` against the set of
/// architectures the dense path actually knows how to build. Surfaces
/// architecture mismatches as a single clean error before the serde
/// deserializer trips on missing fields — the latter happens because
/// every architecture has different hyperparameter names, so when the
/// JSON is e.g. Qwen3.6 wrapped under `text_config: {...}`, candle's
/// `qwen3::Config` finds none of its expected top-level fields and
/// fails with a cryptic `missing field 'vocab_size' at line N col 1`.
///
/// The result message names the model_type we saw, the supported set,
/// and points at the files an operator (or future contributor) needs
/// to touch to grow the supported set.
pub(crate) fn check_dense_config_supported(config_json: &str, model_id: &str) -> Result<()> {
    let v: serde_json::Value = serde_json::from_str(config_json)
        .with_context(|| format!("parse config.json for '{model_id}' as JSON"))?;
    let model_type = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
    if model_type.is_empty() {
        anyhow::bail!(
            "config.json for '{model_id}' is missing `model_type`; the dense \
             path needs it to gate architecture support (supported: {:?})",
            DENSE_SUPPORTED_MODEL_TYPES
        );
    }
    if DENSE_SUPPORTED_MODEL_TYPES.contains(&model_type) {
        return Ok(());
    }
    // Bonus context: the model usually also lists architectures, which
    // is what `transformers` keys on. Including it makes the error
    // self-contained.
    let architectures = v
        .get("architectures")
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    anyhow::bail!(
        "unsupported model_type '{model_type}' for '{model_id}' \
         (architectures={architectures:?}); the dense path supports {:?}. \
         Add a `ModelArch` variant + load/forward branches in \
         crates/neuron/src/harness/candle.rs (and the TP analogue in \
         tp_qwen3.rs) to extend coverage.",
        DENSE_SUPPORTED_MODEL_TYPES
    );
}

/// Architectures the TP path can actually load and run. A subset of
/// `DENSE_SUPPORTED_MODEL_TYPES` — the single-GPU path supports more
/// families than the TP path because each TP-aware module is a real
/// chunk of work (`tp_qwen3.rs` is the only one shipped today).
#[cfg(feature = "cuda")]
// `qwen4_exp` is deliberately absent: the single-GPU path loads it, but
// there is no `tp_qwen4_exp.rs`, so a `tensor_parallel` request for it
// is refused here rather than silently served from one device. This
// list is `cfg(cuda)`, so no CPU-build test can cover it — the gate is
// the list itself.
const TP_SUPPORTED_MODEL_TYPES: &[&str] = &["qwen3", "qwen3_5", "qwen3_next"];

/// TP-side counterpart to `check_dense_config_supported`. Gates the
/// `load_tp` path on a narrower architecture set: even though the
/// single-GPU dense path knows how to build a Llama model, the worker
/// pool's `load_dense_shard` reconstructs the config as Qwen3 — there
/// is no `tp_llama.rs` yet. Surfacing this as a config-time error
/// (before we spawn workers and burn NCCL handshake cost) is much
/// kinder than the inevitable per-rank deserialise failure.
#[cfg(feature = "cuda")]
fn check_tp_arch_supported(config_json: &str, model_id: &str) -> Result<()> {
    let v: serde_json::Value = serde_json::from_str(config_json)
        .with_context(|| format!("parse config.json for '{model_id}' as JSON"))?;
    let model_type = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
    if TP_SUPPORTED_MODEL_TYPES.contains(&model_type) {
        return Ok(());
    }
    anyhow::bail!(
        "tensor_parallel requested for '{model_id}' (model_type='{model_type}') but \
         the TP path supports only {TP_SUPPORTED_MODEL_TYPES:?}. Adding a new \
         TP-aware architecture needs a `harness/tp/tp_<family>.rs` module mirroring \
         `tp_qwen3.rs` (sharded linears, AllReduce, per-rank head counts) and a \
         dispatch in `WorkerPool::load_dense_shard`. For models that fit on one \
         GPU, drop `tensor_parallel` to use the single-GPU dense path."
    )
}

/// Resolve the effective HuggingFace cache directory for the candle
/// harness. Precedence (first hit wins):
///
/// 1. Explicit `hf_cache` from `[harness.candle]` in `neuron.toml`.
///    Operator's wishes always win.
/// 2. `HF_HUB_CACHE` env var. The Python `huggingface_hub` library
///    points at the cache root directly with this var; the Rust
///    `hf-hub` crate doesn't read it natively, so we bridge here.
///    Honouring it lets a neuron host share a cache directory with
///    Python tooling and other harnesses without per-tool config.
/// 3. `HF_HOME` env var. Canonical HuggingFace base directory; the
///    cache lives at `$HF_HOME/hub`. Hf-hub respects this on its own,
///    but we resolve it here too so the resulting path shows up in
///    logs alongside the explicit/HF_HUB_CACHE cases.
/// 4. `None`. Falls through to `hf-hub`'s default
///    (`~/.cache/huggingface/hub`).
fn resolve_hf_cache(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if let Ok(v) = std::env::var("HF_HUB_CACHE")
        && !v.is_empty()
    {
        return Some(PathBuf::from(v));
    }
    if let Ok(v) = std::env::var("HF_HOME")
        && !v.is_empty()
    {
        return Some(PathBuf::from(v).join("hub"));
    }
    None
}

/// Summary stats over a 1-D logits tensor, used for the failure log
/// when sampling rejects the distribution. Gathers nan/inf/negative
/// counts and finite min/max/mean — enough to distinguish a NaN
/// cascade (all-NaN, typical of softmax overflow propagating) from
/// an Inf at a single position (numerical edge case) from negative
/// weights (different bug entirely).
///
/// Computed only on the failure path, so the to_vec1 copy cost is
/// paid at most once per poisoned model.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct LogitsHealth {
    len: usize,
    nan: usize,
    pos_inf: usize,
    neg_inf: usize,
    neg: usize,
    finite_min: Option<f32>,
    finite_max: Option<f32>,
    finite_mean: Option<f32>,
}

#[allow(dead_code)]
fn logits_health(t: &Tensor) -> LogitsHealth {
    let values: Vec<f32> = match t
        .to_dtype(candle_core::DType::F32)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
    {
        Ok(v) => v,
        Err(_) => {
            return LogitsHealth {
                len: 0,
                nan: 0,
                pos_inf: 0,
                neg_inf: 0,
                neg: 0,
                finite_min: None,
                finite_max: None,
                finite_mean: None,
            };
        }
    };
    logits_health_slice(&values)
}

/// Same diagnostic as [`logits_health`] but operates directly on a
/// `[f32]` slice. Used by the worker-routed inference paths where the
/// device → host copy has already happened on the worker thread and
/// the async caller has the values in hand. Avoids the round-trip of
/// rebuilding a Tensor just to call to_vec1 again.
#[allow(dead_code)]
/// A step's logits as the host tensor the sampler reads, taking the
/// vector rather than copying it: a megabyte a token at Qwen's 248k
/// vocabulary.
fn cpu_logits(values: Vec<f32>) -> candle_core::Result<Tensor> {
    let len = values.len();
    Tensor::from_vec(values, len, &Device::Cpu)
}

pub(crate) fn logits_health_slice(values: &[f32]) -> LogitsHealth {
    let mut nan = 0usize;
    let mut pos_inf = 0usize;
    let mut neg_inf = 0usize;
    let mut neg = 0usize;
    let mut finite_min = f32::INFINITY;
    let mut finite_max = f32::NEG_INFINITY;
    let mut finite_sum = 0.0_f64;
    let mut finite_count = 0usize;
    for &v in values {
        if v.is_nan() {
            nan += 1;
        } else if v == f32::INFINITY {
            pos_inf += 1;
        } else if v == f32::NEG_INFINITY {
            neg_inf += 1;
        } else {
            if v < 0.0 {
                neg += 1;
            }
            if v < finite_min {
                finite_min = v;
            }
            if v > finite_max {
                finite_max = v;
            }
            finite_sum += v as f64;
            finite_count += 1;
        }
    }
    let finite_mean = if finite_count > 0 {
        Some((finite_sum / finite_count as f64) as f32)
    } else {
        None
    };
    LogitsHealth {
        len: values.len(),
        nan,
        pos_inf,
        neg_inf,
        neg,
        finite_min: (finite_count > 0).then_some(finite_min),
        finite_max: (finite_count > 0).then_some(finite_max),
        finite_mean,
    }
}

/// Classify an inference-failure error string: should we mark the
/// model poisoned, or is this a logic / numerical / tokenizer failure
/// that leaves the device context healthy? Default is "yes, poison" —
/// the cost of failing to poison a genuinely-corrupt context (next
/// request hangs or returns garbage) outweighs the cost of
/// over-poisoning (operator unload+reloads). The opt-out list covers
/// errors we know don't touch device state.
///
/// Pass the `format!("{err:#}")` rendering of an anyhow::Error (or the
/// already-stringified error in paths that stringify failures, like
/// the TP streaming task). Matching against the full chain lets the
/// classification survive `.context("…")` and `format!("…: {e}")`
/// wrappers in the call sites.
pub(crate) fn is_device_fault(chain_text: &str) -> bool {
    let chain = chain_text.to_lowercase();
    // Non-device patterns: shape errors are pre-kernel and don't touch
    // GPU state; NaN-logits failures happen on the CPU side after the
    // forward; tokenize/detokenize is pure CPU; missing-handle lookups
    // are pre-dispatch. Everything else we treat conservatively as a
    // potential device fault.
    let non_device_markers = [
        "shape mismatch",
        "broadcast",
        "cannot broadcast",
        "logits unhealthy",
        "tokenize",
        "detokenize",
        "decode_stream",
        "no model for handle",
        "no tp model for handle",
        "empty prompt",
    ];
    !non_device_markers.iter().any(|m| chain.contains(m))
}

/// Build the InferenceError reported to a client when their request
/// hits a model that's been marked poisoned by an earlier driver
/// failure. The message names the model and the recovery procedure so
/// the operator doesn't have to chase the original failure to know
/// what to do.
fn poisoned_error(model_id: &str) -> InferenceError {
    InferenceError::Other(anyhow::anyhow!(
        "model '{model_id}' is in a poisoned state \
         (an earlier inference hit a CUDA driver error and the device \
          context cannot be safely reused); unload and reload the model \
          to recover"
    ))
}

/// Reported while auto-recovery (#17) is rebuilding a poisoned model's
/// context. Unlike [`poisoned_error`] this is a *transient* state — the
/// model is being reloaded automatically; the client should retry.
fn recovering_error(model_id: &str) -> InferenceError {
    InferenceError::Other(anyhow::anyhow!(
        "model '{model_id}' is recovering (its device context was poisoned \
         by an earlier failure and is being automatically rebuilt); retry \
         shortly"
    ))
}

/// Background control-plane VRAM cache refresher (#53). Every few seconds,
/// refreshes each loaded model's `last_free_mb` so `derived_limit` (served
/// by `GET /models`) reads a cached value and never queries the device
/// worker on the request path — a live query would queue behind inference
/// forward jobs on the worker thread, stalling `/models` for seconds and
/// tripping cortex's health poller into evicting the node from routing.
/// Holds a `Weak` so a shutting-down harness lets the task exit. The query
/// itself may queue behind inference, but that only delays this background
/// refresh — no request-path caller is ever blocked.
async fn vram_cache_refresh_loop(weak: std::sync::Weak<CandleHarness>) {
    const REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);
    loop {
        tokio::time::sleep(REFRESH_INTERVAL).await;
        let Some(this) = weak.upgrade() else {
            return; // harness dropped — exit
        };
        // Snapshot handles, then release the read lock before awaiting the
        // (possibly slow) worker queries so we never hold it across an await.
        let handles: Vec<LoadedHandle> = this.models.read().await.values().cloned().collect();
        drop(this);
        for handle in handles {
            handle.refresh_free_mb().await;
        }
    }
}

/// Background auto-recovery task (#17). Drains poisoned model ids and
/// rebuilds each via [`CandleHarness::recover_one`]. Holds a `Weak` so a
/// shutting-down harness lets the task exit; processes one id at a time,
/// which (with the `recovering` set deduping enqueues) keeps recovery
/// single-flight per model.
async fn recovery_loop(
    weak: std::sync::Weak<CandleHarness>,
    mut rx: tokio::sync::mpsc::UnboundedReceiver<String>,
) {
    while let Some(model_id) = rx.recv().await {
        let Some(this) = weak.upgrade() else {
            break;
        };
        this.recover_one(&model_id).await;
    }
}

/// Free/total VRAM on the candle `Device` in MiB. Returns `(0, 0)` if
/// the query fails or the device is the CPU fallback so logging never
/// crashes the request path. Mirrors the existing helper in
/// `tp_qwen3_5.rs`; kept separate to avoid coupling the inference path
/// to the TP-specific module.
#[cfg(feature = "cuda")]
fn device_vram_mb(device: &Device) -> (u64, u64) {
    use candle_core::cuda::cudarc::driver::result;
    use candle_core::cuda_backend::WrapErr;
    let Device::Cuda(dev) = device else {
        return (0, 0);
    };
    let Ok(()) = dev.cuda_stream().context().bind_to_thread().w() else {
        return (0, 0);
    };
    match result::mem_get_info() {
        Ok((free, total)) => (
            (free / (1024 * 1024)) as u64,
            (total / (1024 * 1024)) as u64,
        ),
        Err(_) => (0, 0),
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(dead_code)]
fn device_vram_mb(_device: &Device) -> (u64, u64) {
    (0, 0)
}

/// A short hex tag used to group every log line emitted on behalf of
/// one chat-completion request. Six hex digits is unique enough across
/// a 4-hour journal window (24 bits ≈ 16M values, while a busy neuron
/// sees ~10³ requests/hour) and fits cleanly inside `req_id=…` in the
/// fmt subscriber's span-prefix output.
fn new_req_id() -> String {
    format!("{:06x}", unix_subsec_nanos() & 0xFFFFFF)
}

/// Read a positive `usize` from `name` in the process env, falling back
/// to `default` if unset or unparseable. Used for runtime tuning knobs
/// that we want operators to be able to adjust without a recompile.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|v: &usize| *v > 0)
        .unwrap_or(default)
}

/// Same as [`env_usize`] but for `u64`.
fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Prefill chunk size in tokens. The initial forward over a long prompt
/// is split into windows of this many tokens, each with a monotonically
/// growing offset, so activation memory is bounded by chunk × layers ×
/// hidden instead of prompt × layers × hidden. The default (512) keeps
/// activation peaks under ~1 GiB on a 27B Qwen-class model while
/// keeping the per-step overhead negligible vs. one big prefill.
/// `pub(crate)` so the device-worker dispatch handler can chunk the
/// single-GPU vision prefill (#18) with the same policy.
pub(crate) fn prefill_chunk_tokens() -> usize {
    env_usize("NEURON_PREFILL_CHUNK_TOKENS", 512)
}

/// Maximum allowed prompt length, in tokens. Requests above this are
/// rejected with [`InferenceError::PromptTooLong`] before any device
/// work — this is the explicit upper bound on context size, separate
/// from the model's `max_position_embeddings` (which can be much
/// larger than what fits in VRAM in practice).
pub(crate) fn max_prompt_tokens() -> usize {
    env_usize("NEURON_MAX_PROMPT_TOKENS", 16384)
}

/// `NEURON_MAX_PROMPT_TOKENS` as an optional clamp-only backstop for the
/// self-derived limit (#67), `None` when the operator hasn't set it.
///
/// Under the computed-limit model the neuron's own derivation is
/// authoritative; a per-host static cap can't track a hot-swapped model.
/// So we apply the env value only as an upper bound on the derived
/// `context` *when explicitly set*, rather than letting its 16384
/// default clamp every host. Distinguishing "set" from "default" is why
/// this reads the var directly instead of going through
/// [`max_prompt_tokens`].
pub(crate) fn max_prompt_tokens_clamp() -> Option<usize> {
    std::env::var("NEURON_MAX_PROMPT_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Minimum free VRAM (MiB) required to even attempt a prefill. Requests
/// below this are rejected with [`InferenceError::InsufficientVram`]
/// before any device work. Acts as a backstop when concurrent requests
/// have eaten the headroom; intentionally conservative — a request
/// that gets past this can still OOM, but the rejection is a clean 503
/// rather than a poisoned context.
fn min_free_vram_mb() -> u64 {
    env_u64("NEURON_MIN_FREE_VRAM_MB", 1500)
}

/// Pre-flight check: reject the request if the prompt exceeds the
/// configured max, or if there isn't enough free VRAM to safely start a
/// prefill. Called from every chat_completion entry point right after
/// the VRAM query. A `prompt_len == 0` is accepted (some clients send
/// empty inputs to probe the endpoint); the prefill loop handles it.
/// Rough MiB of VRAM a vision prefill needs per 1000 prompt tokens
/// (accumulating KV cache + per-chunk activation headroom). Tunable;
/// the default is deliberately permissive so the guard rejects only
/// clearly-too-large requests, not ones the chunked prefill handles.
fn vision_prefill_mb_per_1k_tokens() -> u64 {
    env_u64("NEURON_VISION_PREFILL_MB_PER_1K_TOKENS", 500)
}

/// Fixed VRAM overhead (MiB) a vision prefill reserves on top of the
/// per-token estimate — image encode buffers + one chunk's activations.
fn vision_prefill_base_mb() -> u64 {
    env_u64("NEURON_VISION_PREFILL_BASE_MB", 2000)
}

/// Pre-flight check specific to vision prefills. Even with the chunked
/// prefill bounding per-step activation, the accumulating KV cache for
/// a long prompt can exhaust VRAM mid-forward — and on the TP path a
/// mid-forward OOM strands the NCCL collective (one rank dies, the other
/// hangs on the all-reduce, holding the pool lock). Reject up front with
/// a clean `InsufficientVram` when the estimated footprint exceeds free
/// VRAM, so a doomed request fails fast instead of hanging the daemon.
///
/// Heuristic and tunable (`NEURON_VISION_PREFILL_*`); the default errs
/// permissive. Skipped on the CPU sentinel (`vram_free_mb == 0`).
fn validate_vision_prefill(prompt_len: usize, vram_free_mb: u64) -> Result<(), InferenceError> {
    if vram_free_mb == 0 {
        return Ok(());
    }
    let required_mb = vision_prefill_base_mb()
        + (prompt_len as u64).saturating_mul(vision_prefill_mb_per_1k_tokens()) / 1000;
    if required_mb > vram_free_mb {
        return Err(InferenceError::InsufficientVram {
            free_mb: vram_free_mb,
            required_mb,
        });
    }
    Ok(())
}

/// Pre-flight: reject the request if the prompt exceeds the model's
/// effective cap (#67 phase 5b — the self-derived input budget when
/// available, else the static `NEURON_MAX_PROMPT_TOKENS`, passed in by
/// the caller as `max`), or if free VRAM is below the floor. Enforcing
/// the *derived* cap means a VRAM-tight host rejects a prompt that
/// wouldn't fit, instead of accepting it and OOMing mid-prefill.
///
/// The third VRAM check — the length-aware backstop (#65) — closes the
/// poll-vs-request snapshot gap #67 leaves open. `max` is
/// `effective_prompt_cap()`, the input budget derived at **/models poll
/// time** from the tightest card's free VRAM *then*. If free VRAM has
/// since dropped (a co-resident model loaded, a concurrent prefill grew
/// its KV), a prompt at-or-below that now-stale cap still clears the
/// static floor yet no longer fits — and OOMs mid-prefill, poisoning the
/// device context (the 2026-05-26 beast incident the #47 work exists to
/// eliminate). So we re-run the same length×KV-vs-VRAM physics #67 uses
/// for the cap, but against **request-time** free VRAM, reusing the
/// model's [`ContextProfile`] rather than re-deriving the KV cost. This
/// gives the text path the live-VRAM guard the vision path already has
/// (`validate_vision_prefill`). `profile`/`kv_bytes_per_token_per_card`
/// are per-card and `vram_free_mb` is the tightest card's free VRAM, so
/// the two are commensurable on both single-GPU and TP loads.
fn validate_request(
    prompt_len: usize,
    vram_free_mb: u64,
    max: usize,
    profile: Option<&super::context_limit::ContextProfile>,
    cfg: &crate::config::ContextLimitConfig,
) -> Result<(), InferenceError> {
    if prompt_len > max {
        return Err(InferenceError::PromptTooLong { prompt_len, max });
    }
    // Only the catastrophic floor here. The length-aware KV fit moved into
    // admission (#257), which reserves the sequence's KV from a budget
    // measured at load: a request that doesn't fit *yet* now queues until a
    // running sequence returns its KV, instead of being rejected outright
    // while the admission queue sits empty. Checking it here as well would
    // reinstate exactly that rejection, one call earlier.
    //
    // `check_vram` below keeps the length-aware form for the serviceability
    // probe (#245), which asks a deliberately different question — "could a
    // minimal request start right now" (it passes `prompt_len == 0`) —
    // rather than "will this particular prompt ever fit".
    let _ = profile;
    let _ = cfg;
    check_vram_floor(vram_free_mb)
}

/// The static floor: refuse when free VRAM is so low that even a trivial
/// prefill would fault. Shared by the request path and [`check_vram`] so
/// there is one definition of "catastrophically out of memory".
fn check_vram_floor(vram_free_mb: u64) -> Result<(), InferenceError> {
    // VRAM checks are skipped on CPU loads (vram_free_mb == 0 sentinel).
    if vram_free_mb == 0 {
        return Ok(());
    }
    let min = min_free_vram_mb();
    if vram_free_mb < min {
        return Err(InferenceError::InsufficientVram {
            free_mb: vram_free_mb,
            required_mb: min,
        });
    }
    Ok(())
}

/// MiB of KV cache one sequence of `prompt_len` tokens will hold for its
/// lifetime, including the output reserve it may grow into (#257). This is
/// what a request reserves from the model's KV budget at admission.
///
/// `0` means "unpriced" — no context profile, or a degenerate zero-KV
/// profile (no full-attention layers) — and disables the gate for that
/// request, matching the fallback `derive_limit` takes.
pub(crate) fn kv_reservation_mb(
    prompt_len: usize,
    requested_output: Option<usize>,
    profile: Option<&super::context_limit::ContextProfile>,
    cfg: &crate::config::ContextLimitConfig,
) -> u64 {
    let Some(profile) = profile else { return 0 };
    if profile.kv_bytes_per_token_per_card == 0 {
        return 0;
    }
    // Price the budget the request actually declared (#278). This used
    // to assume the reserve for every request, so a caller asking for
    // 24k tokens was admitted against an 8k reservation and the KV it
    // went on to occupy was never accounted for — the gate in #257 can
    // only be as honest as the number it is given.
    let output = requested_output.unwrap_or(cfg.output_reserve_tokens);
    let tokens = (prompt_len as u64).saturating_add(output as u64);
    profile
        .kv_bytes_per_token_per_card
        .saturating_mul(tokens)
        .saturating_div(1024 * 1024)
}

/// The KV budget a freshly-loaded model may hand out to concurrent
/// sequences (#257): free VRAM measured while idle, less everything else
/// that will claim the same VRAM later.
///
/// Three subtractions, each for VRAM that must stay available no matter
/// how many sequences are resident:
///
/// - the prefill activation headroom,
/// - the static floor,
/// - **the prefix cache's own budget (#11)**. Snapshots live on the
///   model's device and grow into this same free VRAM, but the budget is
///   measured at load while the cache is still empty — so without this the
///   gate would hand out VRAM the cache is entitled to and over-admit by
///   up to `prefix_cache.budget_mb` (1 GiB by default, ~18% of beast's
///   budget). `0` when the cache is disabled.
pub(crate) fn kv_budget_mb(
    free_at_load_mb: u64,
    cfg: &crate::config::ContextLimitConfig,
    prefix_cache_budget_mb: u64,
) -> u64 {
    free_at_load_mb
        .saturating_sub(cfg.activation_headroom_mb)
        .saturating_sub(min_free_vram_mb())
        .saturating_sub(prefix_cache_budget_mb)
}

/// The VRAM the prefix cache may claim, or `0` when it is switched off.
fn prefix_cache_reserved_mb(cfg: &crate::config::PrefixCacheConfig) -> u64 {
    if cfg.enabled { cfg.budget_mb } else { 0 }
}

/// The VRAM half of [`validate_request`], split out so the serviceability
/// probe (#245) can ask the same question the request will ask.
///
/// Keeping one implementation is the point. The first version of the
/// probe re-checked only the static floor, and immediately disagreed
/// with reality: a freshly-loaded 27B on beast sat at 4948 MiB free —
/// far above the 1500 MiB floor, so the probe said servable — while
/// every request was rejected by the length-aware backstop below. Two
/// copies of "can this serve" will always drift; one cannot.
fn check_vram(
    prompt_len: usize,
    requested_output: Option<usize>,
    vram_free_mb: u64,
    profile: Option<&super::context_limit::ContextProfile>,
    cfg: &crate::config::ContextLimitConfig,
) -> Result<(), InferenceError> {
    // VRAM checks are skipped on CPU loads (vram_free_mb == 0 sentinel)
    // because the (0, 0) reply from `query_vram` is also what a missing
    // worker returns. The CPU path has no per-GPU memory limit anyway —
    // host RAM is bounded by the OOM killer, not this check.
    if vram_free_mb == 0 {
        return Ok(());
    }
    check_vram_floor(vram_free_mb)?;
    let min = min_free_vram_mb();
    // Length-aware backstop (#65): KV the whole sequence (prompt +
    // generation reserve) will occupy, plus the prefill activation
    // headroom, plus the static floor as an additive cushion — all per
    // card. A degenerate zero-KV profile (no full-attention layers) or a
    // model with no captured profile skips this and rides the floor
    // check above, mirroring `derive_limit`'s VRAM-ceiling fallback.
    if let Some(profile) = profile
        && profile.kv_bytes_per_token_per_card > 0
    {
        let tokens = (prompt_len as u64)
            .saturating_add(requested_output.unwrap_or(cfg.output_reserve_tokens) as u64);
        let kv_mb = profile.kv_bytes_per_token_per_card.saturating_mul(tokens) / (1024 * 1024);
        let required_mb = kv_mb
            .saturating_add(cfg.activation_headroom_mb)
            .saturating_add(min);
        if required_mb > vram_free_mb {
            return Err(InferenceError::InsufficientVram {
                free_mb: vram_free_mb,
                required_mb,
            });
        }
    }
    Ok(())
}

/// Set once, when SIGTERM/SIGINT arrives (#256).
///
/// Read by the unbounded waits — the pool lock below, and admission via
/// `AdmissionController::close` — so a draining process stops waiting for
/// work it is never going to do.
pub static SHUTTING_DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Notified alongside [`SHUTTING_DOWN`] so waiters wake immediately
/// rather than at their next poll.
pub static SHUTDOWN_NOTIFY: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// Announce shutdown to every in-process waiter (#256).
pub fn begin_shutdown() {
    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::Release);
    SHUTDOWN_NOTIFY.notify_waiters();
}

/// Whether shutdown has begun.
pub fn shutting_down() -> bool {
    SHUTTING_DOWN.load(std::sync::atomic::Ordering::Acquire)
}

/// Threshold above which `pool.lock().await` blocking is interesting
/// enough to warn about. Healthy concurrent requests serialise behind
/// the pool in single-digit ms — anything past 2 seconds is either a
/// huge in-flight prompt or, more often, a stuck request holding the
/// lock against a poisoned CUDA context. See the 2026-05-26 4-hour
/// silence on beast where dozens of requests piled up invisibly here.
#[cfg(feature = "cuda")]
const POOL_LOCK_WARN_THRESHOLD: Duration = Duration::from_secs(2);

/// Acquire the TP pool lock, emitting a warn-level breadcrumb if the
/// wait exceeds [`POOL_LOCK_WARN_THRESHOLD`]. Wrapped in a helper so
/// the warn happens at the call site — the request whose lock-wait is
/// slow is the one that knows its prompt_len and other context.
#[cfg(feature = "cuda")]
async fn acquire_pool_lock<'a>(
    pool: &'a tokio::sync::Mutex<super::tp::WorkerPool>,
    model_id: &str,
) -> Result<tokio::sync::MutexGuard<'a, super::tp::WorkerPool>, InferenceError> {
    let start = std::time::Instant::now();
    // Refuse before waiting at all if we are already draining — a request
    // that has not started has nothing to preserve.
    if shutting_down() {
        return Err(InferenceError::ShuttingDown);
    }
    // Tick once at the threshold so a stuck request shows up in
    // journalctl even while it's still waiting. Without this the wait
    // looks like silence in the log right up until the lock is freed.
    tokio::pin! {
        let lock = pool.lock();
    }
    let shutdown = SHUTDOWN_NOTIFY.notified();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            guard = &mut lock => {
                let elapsed = start.elapsed();
                if elapsed >= POOL_LOCK_WARN_THRESHOLD {
                    tracing::warn!(
                        model = %model_id,
                        waited_ms = elapsed.as_millis(),
                        "TP chat_completion: pool lock acquired after long wait"
                    );
                }
                return Ok(guard);
            }
            // Shutdown: abandon the wait (#256). This wait is unbounded —
            // it is held by whichever request is mid-forward — so without
            // this branch a queued request keeps waiting through the whole
            // drain, axum's graceful shutdown never completes, and systemd
            // SIGKILLs at TimeoutStopSec. Observed 2026-08-15: a 2-minute
            // stall then a hard kill, on a node that was otherwise fine.
            _ = &mut shutdown => {
                tracing::warn!(
                    model = %model_id,
                    waited_ms = start.elapsed().as_millis(),
                    "TP chat_completion: abandoning pool-lock wait — shutting down"
                );
                return Err(InferenceError::ShuttingDown);
            }
            _ = tokio::time::sleep(POOL_LOCK_WARN_THRESHOLD) => {
                tracing::warn!(
                    model = %model_id,
                    waited_ms = start.elapsed().as_millis(),
                    "TP chat_completion: still waiting on pool lock"
                );
            }
        }
    }
}

/// The penalties a request's sampling parameters ask for.
fn penalties_of(sampling: &super::sampling::SamplingParams) -> Penalties {
    Penalties {
        repeat: sampling.repeat_penalty,
        repeat_last_n: sampling.repeat_last_n,
        presence: sampling.presence_penalty,
        frequency: sampling.frequency_penalty,
    }
}

/// Apply the repetition penalty (if any) to the prediction logits and
/// then sample. Centralises the prefill / generation-loop call sites
/// so they share identical sampling behaviour.
///
/// The penalty and its window come from the resolved [`SamplingParams`]
/// rather than from constants: a caller that sets `repetition_penalty`
/// or `repeat_last_n` must reach the sampler, or the request is
/// accepted and discarded — the defect #271 exists to close.
pub(crate) fn sample_with_penalty(
    logits: &Tensor,
    history: &[u32],
    logits_processor: &mut Sampler,
    sampling: &super::sampling::SamplingParams,
    governor: Option<&mut super::reasoning_budget::ReasoningGovernor>,
) -> Result<u32> {
    // Sequence-wide penalties, over everything generated so far rather
    // than a trailing window, follow the windowed repetition penalty.
    // This is what a reasoning model needs: at `repeat_last_n = 64`
    // inside a 28,672-token think block, a passage restated 5,000 tokens
    // later is invisible to the windowed penalty, and Qwen's own guidance
    // for the endless-repetition failure their models show during long
    // thinking is presence_penalty (0..2, 1.5 when severe) — not a wider
    // window. The sampler applies them to the few tokens they touch
    // without copying the vocabulary's logits.
    let sampled = logits_processor.sample_penalised(logits, history, &penalties_of(sampling))?;
    // The reasoning budget governs which token is *emitted*, not which
    // is sampled: over budget inside a think block, the model gets its
    // own close marker so it transitions to answering (#223).
    Ok(match governor {
        Some(g) => g.govern(sampled),
        None => sampled,
    })
}

/// One decode step on the device worker, and the token drawn from it.
///
/// A greedy sampler sends its penalty program with the step, so a model
/// that can draw on the device returns the token alone and the
/// vocabulary's logits never cross the bus; any other sampler, and any
/// model that cannot, gets the logits back and draws here as always.
/// Either way the token is the one [`sample_with_penalty`] would give.
/// `what` names the call site in the warning a failed draw logs, and the
/// time spent drawing on the host is added to `drawing`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
async fn worker_decode_step(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    token: u32,
    offset: usize,
    history: &[u32],
    logits_processor: &mut Sampler,
    sampling: &super::sampling::SamplingParams,
    governor: Option<&mut super::reasoning_budget::ReasoningGovernor>,
    step: usize,
    what: &str,
    drawing: &mut std::time::Duration,
) -> Result<u32> {
    use super::sampler::{GreedyPick, Next};
    let logits_vec = if logits_processor.is_greedy() {
        let pick = GreedyPick::new(&penalties_of(sampling), history);
        match worker
            .forward_greedy(handle, vec![token], offset, pick)
            .await
            .map_err(|e| anyhow::anyhow!("decode step {step}: {e:#}"))?
        {
            Next::Token(t) => {
                return Ok(match governor {
                    Some(g) => g.govern(t),
                    None => t,
                });
            }
            Next::Logits(v) => v,
        }
    } else {
        worker
            .forward_logits(handle, vec![token], offset)
            .await
            .map_err(|e| anyhow::anyhow!("decode step {step}: {e:#}"))?
    };
    let started = std::time::Instant::now();
    let logits = cpu_logits(logits_vec)?;
    let drawn = sample_with_penalty(&logits, history, logits_processor, sampling, governor);
    *drawing += started.elapsed();
    drawn.inspect_err(|_| {
        let health = logits_health(&logits);
        tracing::warn!(
            step,
            ?health,
            "{what}: decode sample failed; logits unhealthy"
        );
    })
}

/// Chunked prefill against an in-process [`ModelArch`]. Splits
/// `prompt_tokens` into [`prefill_chunk_tokens()`]-sized windows, runs
/// each through `arch.forward(chunk, offset)` with a monotonically
/// growing offset, and returns the last chunk's logits ready for
/// sampling. Bounds activation memory to O(chunk × layers × hidden)
/// instead of O(prompt × layers × hidden); the KV cache grows
/// monotonically so the model sees the full prompt at the final chunk.
///
/// `start_offset` is the number of leading prompt tokens already in
/// the cache (a restored prefix snapshot, #11); prefill begins there.
/// 0 = the classic full prefill after a cache clear.
fn chunked_prefill_local(
    arch: &mut ModelArch,
    device: &Device,
    prompt_tokens: &[u32],
    start_offset: usize,
) -> Result<Tensor> {
    let prompt_len = prompt_tokens.len();
    if start_offset >= prompt_len {
        anyhow::bail!(
            "chunked_prefill_local: start_offset {start_offset} leaves no tokens of {prompt_len} to prefill"
        );
    }
    let chunk_size = prefill_chunk_tokens();
    let mut offset = start_offset;
    let mut last_logits: Option<Tensor> = None;
    while offset < prompt_len {
        let end = (offset + chunk_size).min(prompt_len);
        let chunk = &prompt_tokens[offset..end];
        let input = Tensor::new(chunk, device)?.unsqueeze(0)?;
        let logits = arch.forward(&input, offset)?;
        if end == prompt_len {
            last_logits = Some(logits);
        }
        offset = end;
    }
    last_logits.ok_or_else(|| anyhow::anyhow!("chunked_prefill_local: no chunks produced"))
}

/// Chunked prefill via the per-device worker. Same shape as
/// [`chunked_prefill_local`] but the forward runs on the worker thread
/// and replies with a CPU-side `Vec<f32>` of logits at the final
/// chunk's last position. Tensors never escape the worker.
/// `start_offset` skips a restored cached prefix, as in
/// [`chunked_prefill_local`].
pub(crate) async fn chunked_prefill_via_worker(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prompt_tokens: &[u32],
    start_offset: usize,
) -> Result<Vec<f32>> {
    let prompt_len = prompt_tokens.len();
    if start_offset >= prompt_len {
        anyhow::bail!(
            "chunked_prefill_via_worker: start_offset {start_offset} leaves no tokens of {prompt_len} to prefill"
        );
    }
    let chunk_size = worker.prefill_chunk(handle);
    let mut offset = start_offset;
    let mut last_logits: Option<Vec<f32>> = None;
    let total_chunks = (prompt_len - start_offset).div_ceil(chunk_size);
    let mut chunk_idx = 0_usize;
    while offset < prompt_len {
        let end = (offset + chunk_size).min(prompt_len);
        let chunk = prompt_tokens[offset..end].to_vec();
        let chunk_len = chunk.len();
        let step_start = std::time::Instant::now();
        let logits = worker
            .forward_logits(handle, chunk, offset)
            .await
            .map_err(|e| anyhow::anyhow!("prefill chunk {chunk_idx}/{total_chunks}: {e:#}"))?;
        tracing::debug!(
            chunk_idx,
            total_chunks,
            chunk_len,
            offset,
            elapsed_ms = step_start.elapsed().as_millis(),
            "chunked prefill (worker): chunk done"
        );
        if end == prompt_len {
            last_logits = Some(logits);
        }
        offset = end;
        chunk_idx += 1;
    }
    last_logits.ok_or_else(|| anyhow::anyhow!("chunked_prefill_via_worker: no chunks produced"))
}

/// Chunked prefill via the TP `WorkerPool`. Same shape as
/// [`chunked_prefill_via_worker`] but the forward fans out to every
/// rank via `pool.generate_step`. Returns the leader's CPU-side
/// `Vec<f32>` of logits at the final chunk's last position.
/// `start_offset` skips a restored cached prefix, as in
/// [`chunked_prefill_local`].
#[cfg(feature = "cuda")]
pub(crate) async fn chunked_prefill_tp(
    pool: &mut super::tp::WorkerPool,
    model_id: &str,
    leader_handle: super::device_worker::TpHandle,
    prompt_tokens: &[u32],
    start_offset: usize,
) -> Result<Vec<f32>> {
    let prompt_len = prompt_tokens.len();
    if start_offset >= prompt_len {
        anyhow::bail!(
            "chunked_prefill_tp: start_offset {start_offset} leaves no tokens of {prompt_len} to prefill"
        );
    }
    let chunk_size = prefill_chunk_tokens();
    let mut offset = start_offset;
    let mut last_logits: Option<Vec<f32>> = None;
    let total_chunks = (prompt_len - start_offset).div_ceil(chunk_size);
    let mut chunk_idx = 0_usize;
    while offset < prompt_len {
        let end = (offset + chunk_size).min(prompt_len);
        let chunk = prompt_tokens[offset..end].to_vec();
        let chunk_len = chunk.len();
        let step_start = std::time::Instant::now();
        let logits = pool
            .generate_step(model_id, leader_handle, chunk, offset)
            .await
            .map_err(|e| anyhow::anyhow!("TP prefill chunk {chunk_idx}/{total_chunks}: {e:#}"))?;
        tracing::debug!(
            chunk_idx,
            total_chunks,
            chunk_len,
            offset,
            elapsed_ms = step_start.elapsed().as_millis(),
            "chunked prefill (TP): chunk done"
        );
        if end == prompt_len {
            last_logits = Some(logits);
        }
        offset = end;
        chunk_idx += 1;
    }
    last_logits.ok_or_else(|| anyhow::anyhow!("chunked_prefill_tp: no chunks produced"))
}

/// Per-scheme source after env-var resolution. The auth token is the
/// already-read env-var value (or None for anonymous access), and the
/// cache dir is the post-`resolve_hf_cache` path for the huggingface
/// scheme and the operator's literal value for everything else.
#[derive(Debug, Clone)]
struct ResolvedSource {
    endpoint: String,
    auth_token: Option<String>,
    cache_dir: Option<PathBuf>,
}

impl CandleHarness {
    /// Construct a new harness for `bind_url` using `config`. Resolves
    /// every configured source's auth env var and cache dir up front so
    /// the hot load path (`hf_api_for`) is a pure HashMap lookup.
    pub fn new(bind_url: String, config: &crate::config::CandleHarnessConfig) -> Arc<Self> {
        let raw_sources = config.effective_sources();
        let default_source = config.effective_default_source().to_string();
        let mut sources = HashMap::with_capacity(raw_sources.len());
        for (scheme, src) in raw_sources.into_iter() {
            // Only the huggingface source gets the legacy
            // HF_HUB_CACHE/HF_HOME env-var fallback chain — other
            // schemes resolve to whatever the operator typed.
            let cache_dir = if scheme == crate::config::DEFAULT_SOURCE_SCHEME {
                resolve_hf_cache(src.cache_dir.clone())
            } else {
                src.cache_dir.clone()
            };
            let auth_token = src
                .auth_env
                .as_deref()
                .and_then(|var| std::env::var(var).ok())
                .filter(|v| !v.is_empty());
            if let Some(p) = &cache_dir {
                tracing::info!(
                    scheme = %scheme,
                    endpoint = %src.endpoint,
                    cache = %p.display(),
                    auth = auth_token.is_some(),
                    "candle harness source resolved"
                );
            } else {
                tracing::info!(
                    scheme = %scheme,
                    endpoint = %src.endpoint,
                    auth = auth_token.is_some(),
                    "candle harness source resolved (no cache dir; using hf-hub default)"
                );
            }
            sources.insert(
                scheme,
                ResolvedSource {
                    endpoint: src.endpoint,
                    auth_token,
                    cache_dir,
                },
            );
        }
        if !sources.contains_key(&default_source) {
            tracing::warn!(
                default_source,
                "configured default_source has no matching [harness.candle.sources.*] entry; \
                 bare model ids will fail to resolve until this is fixed"
            );
        }
        let (recovery_tx, recovery_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let this = Arc::new(Self {
            models: Arc::new(RwLock::new(HashMap::new())),
            host_ggufs: std::sync::OnceLock::new(),
            loading: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            sources,
            default_source,
            bind_url,
            device_workers: Arc::new(RwLock::new(HashMap::new())),
            recovering: Arc::new(RwLock::new(HashMap::new())),
            recovery_tx,
            prefix_cache_cfg: config.prefix_cache.clone(),
            context_limit_cfg: config.context_limit.clone(),
            reasoning_budget_cfg: config.reasoning_budget.clone(),
            admission_cfg: config.admission.clone(),
            image_cfg: config.image.clone(),
            audio_cfg: config.audio.clone(),
        });
        // Background auto-recovery task (#17). Holds a `Weak` so it can't
        // keep the harness alive. Spawned only when a tokio runtime is
        // present — sync unit tests that build a harness without one
        // simply skip it (they don't exercise recovery).
        if tokio::runtime::Handle::try_current().is_ok() {
            let weak = Arc::downgrade(&this);
            tokio::spawn(recovery_loop(weak, recovery_rx));
            // Control-plane VRAM cache refresher (#53): keeps each loaded
            // model's `last_free_mb` current off the request path, so
            // `derived_limit` / `GET /models` never query the device worker
            // (which is saturated during inference) and never stall.
            tokio::spawn(vram_cache_refresh_loop(Arc::downgrade(&this)));
        }
        this
    }

    /// Records the GGUF each `[[default_models]]` entry names (#433), so
    /// a load of the same model that names none (a cortex cold load)
    /// finds it. Later calls are ignored.
    pub fn set_host_ggufs(&self, default_models: &[ModelSpec]) {
        let map = default_models
            .iter()
            .filter_map(|m| Some((m.model_id.clone(), m.gguf.clone()?)))
            .collect();
        let _ = self.host_ggufs.set(map);
    }

    /// The GGUF a native engine serves `spec` from (#433), if any:
    /// `NEURON_STRATA_EXPERT_GGUF` first (an A/B instrument), then the
    /// spec's own, then this host's `[[default_models]]` entry for the
    /// model.
    fn engine_gguf(&self, spec: &ModelSpec) -> Option<PathBuf> {
        std::env::var_os("NEURON_STRATA_EXPERT_GGUF")
            .map(PathBuf::from)
            .or_else(|| spec.gguf.as_ref().map(PathBuf::from))
            .or_else(|| {
                self.host_ggufs
                    .get()?
                    .get(&spec.model_id)
                    .map(PathBuf::from)
            })
    }

    /// Scheme to substitute for bare `org/name` model ids. Mirrors the
    /// effective default from the operator's config, exposed for the
    /// load path's `ModelSourceId::with_default_scheme`.
    pub(crate) fn default_source_scheme(&self) -> &str {
        &self.default_source
    }

    /// Fresh per-model prefix-cache registry, or `None` when the arch
    /// can't snapshot or the operator disabled/zeroed the cache.
    fn new_prefix_cache(&self, arch_supported: bool) -> Option<ModelPrefixCache> {
        let cfg = &self.prefix_cache_cfg;
        (arch_supported && cfg.enabled && cfg.budget_mb > 0 && cfg.max_entries > 0).then(|| {
            std::sync::Mutex::new(super::prefix_cache::PrefixCache::new(
                cfg.budget_mb.saturating_mul(1024 * 1024),
                cfg.max_entries,
            ))
        })
    }

    /// Pick a candle `Device` for the requested indices. Without the
    /// `cuda` feature, or if CUDA initialisation fails, falls back to CPU.
    fn pick_device(devices: &[u32]) -> Result<Device> {
        let _idx = devices.first().copied().unwrap_or(0) as usize;
        #[cfg(feature = "cuda")]
        {
            match Device::new_cuda(_idx) {
                Ok(d) => return Ok(d),
                Err(e) => tracing::warn!(
                    device = _idx,
                    error = %e,
                    "CUDA device unavailable, falling back to CPU"
                ),
            }
        }
        Ok(Device::Cpu)
    }

    /// Return the worker handle for `device_index`, spawning it on
    /// first request. The handle is cached on `self` so subsequent
    /// loads against the same device share the same thread. Used to
    /// populate `LoadedModel::worker` and `TpLoadedModel::worker` at
    /// load time; in later refactor phases the worker also owns the
    /// `ModelArch` and `TpLeaderModel` slabs.
    #[allow(dead_code)]
    async fn ensure_device_worker(
        &self,
        device_index: u32,
    ) -> Result<Arc<super::device_worker::DeviceWorkerHandle>> {
        {
            let workers = self.device_workers.read().await;
            if let Some(w) = workers.get(&device_index) {
                return Ok(Arc::clone(w));
            }
        }
        // Write-lock acquired separately so the read path stays cheap.
        // The `get` is repeated under the write lock to handle the
        // race where two loads against a fresh device land here at
        // once — the second caller sees the first's insertion and
        // skips the second spawn.
        let mut workers = self.device_workers.write().await;
        if let Some(w) = workers.get(&device_index) {
            return Ok(Arc::clone(w));
        }
        let handle = super::device_worker::DeviceWorkerHandle::spawn(device_index)
            .with_context(|| format!("spawn device worker for cuda:{device_index}"))?;
        workers.insert(device_index, Arc::clone(&handle));
        tracing::info!(device_index, "spawned device worker");
        Ok(handle)
    }

    /// Build an hf-hub API client for the given scheme. The scheme
    /// must be present in the operator's configured `sources` table
    /// (the synth `huggingface` entry counts). Each source carries its
    /// own endpoint, optional bearer token, and cache directory, so
    /// the same `org/name` served by two registries cannot collide on
    /// disk.
    pub(crate) fn hf_api_for(&self, scheme: &str) -> Result<hf_hub::api::tokio::Api> {
        let src = self.sources.get(scheme).ok_or_else(|| {
            let mut configured: Vec<&str> = self.sources.keys().map(String::as_str).collect();
            configured.sort();
            anyhow::anyhow!(
                "no source configured for scheme '{scheme}'; \
                 configured: {configured:?}. Add a \
                 [harness.candle.sources.{scheme}] block to neuron.toml \
                 with endpoint = '...'."
            )
        })?;
        let mut builder = hf_hub::api::tokio::ApiBuilder::new().with_endpoint(src.endpoint.clone());
        if let Some(cache) = &src.cache_dir {
            builder = builder.with_cache_dir(cache.clone());
        }
        if let Some(token) = &src.auth_token {
            builder = builder.with_token(Some(token.clone()));
        }
        builder
            .build()
            .with_context(|| format!("build hf-hub API for scheme '{scheme}'"))
    }

    /// Resolve the hf-hub cache for the given scheme, mirroring the
    /// cache-dir selection in [`Self::hf_api_for`]: the source's
    /// configured `cache_dir` when set, otherwise hf-hub's default
    /// (`~/.cache/huggingface/hub`). Used by preflight's offline
    /// fallback (#189) to inspect the snapshot the Api would read.
    pub(crate) fn hf_cache_for(&self, scheme: &str) -> Result<hf_hub::Cache> {
        let src = self
            .sources
            .get(scheme)
            .ok_or_else(|| anyhow::anyhow!("no source configured for scheme '{scheme}'"))?;
        Ok(match &src.cache_dir {
            Some(dir) => hf_hub::Cache::new(dir.clone()),
            None => hf_hub::Cache::default(),
        })
    }

    /// The files that describe **how to drive** a model, as opposed to
    /// its weights: the sampling its authors published, and the prompt
    /// format they wrote.
    ///
    /// Every one is optional in a HuggingFace repo, and each is read
    /// from the snapshot directory beside `tokenizer.json` — so if the
    /// fetch does not pull it, the reader silently finds nothing and
    /// falls back to a built-in guess. That is the whole bug class this
    /// list exists to close (#272, #280): the loader used to fetch
    /// `config.json`, `tokenizer.json` and the weights, and nothing
    /// else, so a model neuron downloaded itself was served with our
    /// sampling defaults and our prompt format rather than its own.
    pub(crate) const SIDECAR_FILES: [&'static str; 4] = [
        // Sampling the model's authors published — read by
        // `ModelGenerationDefaults::load_from_dir` (#272).
        "generation_config.json",
        // The prompt format, in the three places HF puts it. Checked in
        // the same priority order `load_chat_template_alongside` reads
        // them, though all present ones are fetched (#280).
        "chat_template.jinja",
        "chat_template.json",
        "tokenizer_config.json",
    ];

    /// Pull the sidecars into the snapshot directory beside
    /// `tokenizer.json`, where their readers look at load time.
    ///
    /// Best-effort by design: plenty of repos ship none of them, and a
    /// miss is a debug line rather than a load failure. But the fetch
    /// has to happen, or the file is never on disk to be read.
    /// Where a repo keeps a `tokenizer.json` for ecosystems without its
    /// own tokenizer code: Qwen4-35B-A3B ships a tiktoken tokenizer, and
    /// this folder holds the same vocabulary, with a chat template and
    /// tokenizer config beside it.
    const COMPAT_TOKENIZER_DIR: &'static str = "tokenizer-compat";

    /// The model's `tokenizer.json`: at the repo root, else in
    /// [`Self::COMPAT_TOKENIZER_DIR`], whose chat template and tokenizer
    /// config are then fetched too, since the prompt format is read from
    /// beside the tokenizer.
    async fn fetch_tokenizer(
        repo: &hf_hub::api::tokio::ApiRepo,
        display_id: &str,
    ) -> Result<PathBuf> {
        let root = match repo.get("tokenizer.json").await {
            Ok(path) => return Ok(path),
            Err(e) => e,
        };
        let compat = format!("{}/tokenizer.json", Self::COMPAT_TOKENIZER_DIR);
        let path = repo.get(&compat).await.map_err(|e| {
            anyhow::anyhow!("fetch tokenizer.json from {display_id}: {root}; and {compat}: {e}")
        })?;
        for name in ["chat_template.jinja", "tokenizer_config.json"] {
            let file = format!("{}/{name}", Self::COMPAT_TOKENIZER_DIR);
            if let Err(e) = repo.get(&file).await {
                tracing::debug!(model = %display_id, file = %file, error = %e, "compat sidecar absent");
            }
        }
        tracing::info!(model = %display_id, "tokenizer read from {compat}");
        Ok(path)
    }

    async fn fetch_model_sidecars(repo: &hf_hub::api::tokio::ApiRepo, display_id: &str) {
        for name in Self::SIDECAR_FILES {
            match repo.get(name).await {
                Ok(path) => tracing::debug!(
                    model = %display_id,
                    file = %name,
                    path = ?path,
                    "fetched model sidecar"
                ),
                Err(e) => tracing::debug!(
                    model = %display_id,
                    file = %name,
                    error = %e,
                    "model sidecar absent from repo; a built-in default applies"
                ),
            }
        }
    }

    /// Resolve a dense (bf16/fp16 safetensors) model to its local file
    /// paths.
    ///
    /// Handles both sharded repos (`model.safetensors.index.json` plus
    /// several `model-*.safetensors`) and the single-file layout
    /// (`model.safetensors`). Returns the safetensors paths in
    /// arbitrary order — `VarBuilder` unifies them into one tensor view.
    async fn resolve_dense_files(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<(PathBuf, PathBuf, Vec<PathBuf>)> {
        let (config, tokenizer, safetensors, _) =
            self.resolve_dense_files_for(spec, source_id, false).await?;
        Ok((config, tokenizer, safetensors))
    }

    /// As [`Self::resolve_dense_files`]. With `engine_may_serve_alone`
    /// (a load onto a device worker), a model the native engine will
    /// serve alone ([`super::arch::qwen4_exp::engine_alone`]) fetches
    /// only the shards the engine does not replace — the vision tower's
    /// — and the returned flag says so.
    async fn resolve_dense_files_for(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
        engine_may_serve_alone: bool,
    ) -> Result<(PathBuf, PathBuf, Vec<PathBuf>, bool)> {
        let api = self.hf_api_for(&source_id.scheme)?;
        let repo = api.model(source_id.repo_path());
        let display_id = source_id.to_string();
        let _ = spec; // reserved for future use (quant-aware filtering)

        let config_path = repo
            .get("config.json")
            .await
            .with_context(|| format!("fetch config.json from {display_id}"))?;
        let tokenizer_path = Self::fetch_tokenizer(&repo, &display_id).await?;
        // Beside the tokenizer, so the sampling defaults and the
        // model's own prompt format are readable from the snapshot dir
        // at load (#272, #280).
        Self::fetch_model_sidecars(&repo, &display_id).await;

        let alone = engine_may_serve_alone
            && std::fs::read_to_string(&config_path).is_ok_and(|text| {
                let gguf = self.engine_gguf(spec).is_some();
                super::arch::qwen4_exp::engine_alone(&text, gguf)
                    && experts_on_host(spec, &config_path, gguf)
            });
        if alone {
            tracing::info!(
                model = %display_id,
                "the native engine serves this model from its GGUF alone; \
                 fetching only the checkpoint shards it does not replace"
            );
        }

        // Prefer the sharded layout (most HF dense models > 5B ship it).
        let safetensors_paths = match repo.get("model.safetensors.index.json").await {
            Ok(index_path) => {
                let index_text = std::fs::read_to_string(&index_path)
                    .context("read model.safetensors.index.json")?;
                let index: serde_json::Value = serde_json::from_str(&index_text)
                    .context("parse model.safetensors.index.json")?;
                let weight_map = index
                    .get("weight_map")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| {
                        anyhow::anyhow!("safetensors index missing weight_map object")
                    })?;
                let unique: std::collections::BTreeSet<String> = weight_map
                    .iter()
                    .filter(|(name, _)| !alone || super::arch::qwen4_exp::engine_alone_reads(name))
                    .filter_map(|(_, v)| v.as_str().map(String::from))
                    .collect();
                let mut paths = Vec::with_capacity(unique.len());
                for fname in unique {
                    let p = repo
                        .get(&fname)
                        .await
                        .with_context(|| format!("fetch sharded safetensors {fname}"))?;
                    paths.push(p);
                }
                paths
            }
            Err(_) => {
                // Single-file fallback.
                let p = repo
                    .get("model.safetensors")
                    .await
                    .context("fetch model.safetensors (single-file layout)")?;
                vec![p]
            }
        };
        Ok((config_path, tokenizer_path, safetensors_paths, alone))
    }

    /// Resolve + load a GGUF (pre-quantized) Qwen3. Returns the
    /// tokenizer.json path so the caller can construct the Tokenizer
    /// uniformly across source formats.
    async fn load_arch_gguf(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
        device: &Device,
    ) -> Result<(PathBuf, ModelArch)> {
        let (gguf_path, tokenizer_path) = self.resolve_files(spec, source_id).await?;
        let device_for_load = device.clone();
        let gguf_path_for_load = gguf_path.clone();
        let model_id_for_log = spec.model_id.clone();
        let arch = tokio::task::spawn_blocking(move || -> Result<ModelArch> {
            tracing::info!(model = %model_id_for_log, path = ?gguf_path_for_load, "loading GGUF");
            let mut file = std::fs::File::open(&gguf_path_for_load).context("open GGUF file")?;
            let content = gguf_file::Content::read(&mut file)
                .map_err(|e| anyhow::anyhow!("parse GGUF: {e:#}"))?;

            let architecture = content
                .metadata
                .get("general.architecture")
                .and_then(|v| v.to_string().ok().cloned())
                .unwrap_or_default();
            tracing::info!(architecture = %architecture, "GGUF architecture");

            // The `general.architecture` GGUF metadata key follows
            // llama.cpp conventions (lowercase, no underscores in some
            // cases) — `qwen3moe`, not `qwen3_moe`.
            match architecture.as_str() {
                "qwen3" => {
                    let weights =
                        QuantizedQwen3Weights::from_gguf(content, &mut file, &device_for_load)
                            .map_err(|e| anyhow::anyhow!("from_gguf qwen3: {e:#}"))?;
                    Ok(ModelArch::Qwen3Quantized(weights))
                }
                "qwen3moe" => {
                    // GGUFQWenMoE takes an explicit compute dtype
                    // alongside the device — F16 matches the GGUF
                    // weights' typical accumulation precision and
                    // gives the best tokens/sec on consumer cards.
                    let weights =
                        GGUFQWenMoE::from_gguf(content, &mut file, &device_for_load, DType::F16)
                            .map_err(|e| anyhow::anyhow!("from_gguf qwen3_moe: {e:#}"))?;
                    Ok(ModelArch::Qwen3MoeQuantized(weights))
                }
                "llama" => {
                    let weights =
                        QuantizedLlamaWeights::from_gguf(content, &mut file, &device_for_load)
                            .map_err(|e| anyhow::anyhow!("from_gguf llama: {e:#}"))?;
                    Ok(ModelArch::LlamaQuantized(weights))
                }
                other => anyhow::bail!(
                    "unsupported GGUF architecture '{other}'; quantized path supports \
                     qwen3, qwen3moe, llama"
                ),
            }
        })
        .await
        .context("blocking GGUF load task panicked")??;
        Ok((tokenizer_path, arch))
    }

    /// Resolve + load a dense Qwen3 from safetensors. Uses
    /// `candle-transformers::models::qwen3::ModelForCausalLM` and
    /// builds a VarBuilder over the mmap'd safetensors files. dtype
    /// is bf16 by default to match the HF distribution dtype for
    /// recent Qwen3 family models; fall back to f16 if the device
    /// doesn't support bf16.
    async fn load_arch_dense(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
        device: &Device,
    ) -> Result<(PathBuf, ModelArch)> {
        let (config_path, tokenizer_path, safetensors_paths) =
            self.resolve_dense_files(spec, source_id).await?;
        let device_for_load = device.clone();
        let model_id_for_log = spec.model_id.clone();
        // Resolved out here: `spec` is borrowed and does not outlive the
        // blocking task.
        let isq = super::quant::parse_quant_string(spec.quant.as_deref())?;
        let isq_cache = self.isq_cache_for(
            &spec.model_id,
            &source_id.scheme,
            spec.quant.as_deref(),
            &safetensors_paths,
        );

        let arch = tokio::task::spawn_blocking(move || -> Result<ModelArch> {
            let cfg_text = std::fs::read_to_string(&config_path).context("read config.json")?;
            check_dense_config_supported(&cfg_text, &model_id_for_log)?;
            // Peek at model_type to choose the family before the
            // typed deserialize — each family has its own Config.
            let model_type = serde_json::from_str::<serde_json::Value>(&cfg_text)
                .ok()
                .as_ref()
                .and_then(|v| v.get("model_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            tracing::info!(
                model = %model_id_for_log,
                model_type = %model_type,
                shards = safetensors_paths.len(),
                "loading dense model from safetensors"
            );

            // bf16 is the canonical distribution dtype for Qwen3 /
            // Llama 3 / Qwen3 MoE; CUDA on Ampere+ has hardware bf16.
            // candle's CPU backend has no bf16 matmul, so the CPU
            // fallback upcasts to f32 at load.
            let dtype = if device_for_load.is_cuda() {
                DType::BF16
            } else {
                DType::F32
            };
            // SAFETY: VarBuilder::from_mmaped_safetensors mmaps the files;
            // mutation by another process while we hold the mapping is
            // UB. We trust the HF cache is immutable-by-design.
            let vb = unsafe {
                VarBuilder::from_mmaped_safetensors(&safetensors_paths, dtype, &device_for_load)
                    .context("build VarBuilder over safetensors")?
            };

            match model_type.as_str() {
                "qwen3" => {
                    let cfg: qwen3_dense::Config =
                        serde_json::from_str(&cfg_text).context("parse Qwen3 config.json")?;
                    let model = qwen3_dense::ModelForCausalLM::new(&cfg, vb)
                        .map_err(|e| anyhow::anyhow!("build Qwen3 dense model: {e:#}"))?;
                    Ok(ModelArch::Qwen3Dense(model))
                }
                "qwen3_moe" => {
                    let cfg: qwen3_moe_dense::Config =
                        serde_json::from_str(&cfg_text).context("parse Qwen3 MoE config.json")?;
                    let model = qwen3_moe_dense::ModelForCausalLM::new(&cfg, vb)
                        .map_err(|e| anyhow::anyhow!("build Qwen3 MoE dense model: {e:#}"))?;
                    Ok(ModelArch::Qwen3MoeDense(model))
                }
                "llama" => {
                    let cfg: llama_dense::LlamaConfig =
                        serde_json::from_str(&cfg_text).context("parse Llama config.json")?;
                    // Llama has multiple sub-variants (Llama 1 has no
                    // GQA; Llama 3 does). `LlamaConfig::into_config`
                    // resolves the right shape; the `use_flash_attn`
                    // arg defaults to false — the flash kernel is a
                    // separate feature flag and uses extra VRAM.
                    let config = cfg.into_config(false);
                    let cache = llama_dense::Cache::new(true, dtype, &config, &device_for_load)
                        .context("build Llama Cache")?;
                    let model = llama_dense::Llama::load(vb, &config)
                        .map_err(|e| anyhow::anyhow!("build Llama dense model: {e:#}"))?;
                    Ok(ModelArch::LlamaDense(Box::new(LlamaDense {
                        model,
                        cache,
                        config,
                        dtype,
                        device: device_for_load,
                    })))
                }
                "qwen3_5" | "qwen3_next" => {
                    // Qwen3-Next needs a ShardedVarBuilder because its
                    // load functions use the sharded backend (so they
                    // can be reused unchanged by the future TP variant).
                    // With world_size=1 the backend falls through to
                    // the unsharded path, so there is no per-load cost.
                    // `from_config_json` normalises the flat qwen3_next
                    // layout (#92) into the nested qwen3_5 shape.
                    let cfg = super::arch::qwen3_5::Config::from_config_json(&cfg_text)
                        .context("parse Qwen3-Next (qwen3_5/qwen3_next) config.json")?;
                    let sharded_vb = unsafe {
                        candle_nn::var_builder::ShardedSafeTensors::var_builder(
                            &safetensors_paths,
                            dtype,
                            &device_for_load,
                        )
                        .context("build ShardedVarBuilder for Qwen3-Next")?
                    };
                    let model = super::arch::qwen3_5::Qwen3_5ForCausalLM::new(cfg, sharded_vb)
                        .context("build Qwen3-Next dense model")?;
                    Ok(ModelArch::Qwen3_5Dense(model))
                }
                "qwen4_exp" | "qwen4_moe" => {
                    // Qwen3.8-Flash-Next. Like qwen3_5 it loads through
                    // the sharded backend; unlike it, the config is a
                    // separate type — the field vocabulary overlaps but
                    // the model-level plumbing does not.
                    let cfg = super::arch::qwen4_exp::config::Config::from_config_json(&cfg_text)
                        .context("parse qwen4_exp config.json")?;
                    let sharded_vb = unsafe {
                        candle_nn::var_builder::ShardedSafeTensors::var_builder(
                            &safetensors_paths,
                            dtype,
                            &device_for_load,
                        )
                        .context("build ShardedVarBuilder for qwen4_exp")?
                    };
                    // ISQ is not optional for this architecture in
                    // practice: without it the routed experts are
                    // 241.6 GB. `quant` comes from the catalogue, and a
                    // load without one will fail on memory rather than
                    // on anything this code can say (#315).
                    // ISQ is not really optional here: without it the
                    // routed experts are 241.6 GB and the load fails on
                    // memory rather than on anything this code can say.
                    // The catalogue's `quant` is the knob (#315, #252).
                    let model = super::arch::qwen4_exp::model::Qwen4ExpForCausalLM::load(
                        &cfg,
                        dtype,
                        &device_for_load,
                        &sharded_vb,
                        &super::arch::qwen4_exp::LoadOptions {
                            quant: isq,
                            safetensors_paths: &safetensors_paths,
                            isq_cache: isq_cache.as_ref(),
                            // The CPU path already has everything in
                            // host memory, so residency is not a
                            // choice here.
                            experts_onto: &device_for_load,
                            experts_vb: None,
                            expert_tier: None,
                            external_experts: None,
                            dense: None,
                            ngram_gguf: None,
                        },
                    )
                    .context("build qwen4_exp model")?;
                    Ok(ModelArch::Qwen4Exp(Box::new(model)))
                }
                other => {
                    // Defensive: `check_dense_config_supported` already
                    // gated on the supported set, so this branch is
                    // unreachable unless that list and the match here
                    // drift apart.
                    anyhow::bail!(
                        "unrouted supported model_type '{other}' — \
                         DENSE_SUPPORTED_MODEL_TYPES and load_arch_dense \
                         must stay in sync"
                    )
                }
            }
        })
        .await
        .context("blocking dense load task panicked")??;
        Ok((tokenizer_path, arch))
    }

    /// Whether this spec's `quant` names a GGUF the repo actually has.
    ///
    /// `quant` is overloaded (#320): the TP path reads it as in-situ
    /// quantisation of safetensors, while the single-GPU paths read it
    /// as "select the GGUF whose filename contains this string". A repo
    /// with no GGUF at all cannot mean the second, so rather than fail
    /// with an error about a file that was never going to exist, the
    /// same string is read the way the TP path reads it.
    ///
    /// This is deliberately narrow. A repo that *does* carry GGUFs keeps
    /// the old behaviour exactly, including the old error when none of
    /// them match the requested quant — that case is a typo, not an ISQ
    /// request, and turning it into a silent 360 GB dense load would be
    /// a worse answer than the error.
    /// The host's admission settings with this model's override
    /// applied (#318).
    ///
    /// Only `max_in_flight` is overridable: the queue depth, the wait
    /// deadline and the per-principal share are policies about how a
    /// host treats its callers, and they should not vary by which
    /// model a caller happened to ask for. How many requests a model
    /// can actually run at once is a property of the model.
    fn admission_for(&self, spec: &ModelSpec) -> crate::config::AdmissionConfig {
        let cfg = admission_with_override(&self.admission_cfg, spec.max_in_flight);
        if cfg.max_in_flight != self.admission_cfg.max_in_flight {
            tracing::info!(
                model = %spec.model_id,
                host_default = self.admission_cfg.max_in_flight,
                model_override = cfg.max_in_flight,
                "admission: this model overrides the host's max_in_flight (#318)"
            );
        }
        cfg
    }

    /// The quantisation cache for this load, or `None` when the quant
    /// is unset or the checkpoint's revision cannot be identified
    /// (#322).
    ///
    /// It lives **inside the source's own cache root**, beside the
    /// weights it is derived from, rather than behind a config key
    /// naming a path. That is the fleet's existing design: an operator
    /// who wants this on faster storage symlinks it there, exactly as
    /// the hot model weights on beast are symlinked from the spinning
    /// `/archive3` cache onto NVMe. Adding a second, differently-shaped
    /// way to say the same thing would leave two places to get it
    /// wrong.
    ///
    /// A revision we cannot read means we cannot prove two checkpoints
    /// are the same bytes, and a cache key that might collide is worse
    /// than no cache — so an unrecognised layout disables it rather
    /// than guessing.
    fn isq_cache_for(
        &self,
        model_id: &str,
        scheme: &str,
        quant: Option<&str>,
        safetensors_paths: &[PathBuf],
    ) -> Option<super::isq_cache::IsqCache> {
        let quant = quant.filter(|q| !q.is_empty())?;
        let root = self.hf_cache_for(scheme).ok()?.path().join("neuron-isq");
        let revision = super::isq_cache::revision_from_paths(safetensors_paths);
        let cache = super::isq_cache::IsqCache::new(&root, model_id, revision, quant);
        match &cache {
            Some(c) => tracing::info!(model = model_id, quant, dir = %c.dir().display(),
                "isq cache: enabled for this load (#322)"),
            None => tracing::info!(
                model = model_id,
                quant,
                "isq cache: disabled — the checkpoint revision could not be identified"
            ),
        }
        cache
    }

    async fn quant_selects_a_gguf(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<bool> {
        let Some(quant) = spec.quant.as_deref().filter(|q| !q.is_empty()) else {
            return Ok(false);
        };
        let api = self.hf_api_for(&source_id.scheme)?;
        let info = api
            .model(source_id.repo_path())
            .info()
            .await
            .with_context(|| format!("fetch HF repo info for {source_id}"))?;
        let names: Vec<String> = info
            .siblings
            .iter()
            .map(|s| s.rfilename.to_lowercase())
            .collect();
        let any_gguf = names.iter().any(|n| n.ends_with(".gguf"));
        if any_gguf {
            return Ok(true);
        }
        let any_safetensors = names.iter().any(|n| n.ends_with(".safetensors"));
        if any_safetensors {
            tracing::info!(
                model = %source_id,
                quant = %quant,
                "no GGUF in this repo; reading `quant` as in-situ quantization of \
                 the safetensors (#320)"
            );
            return Ok(false);
        }
        anyhow::bail!(
            "repo {source_id} has neither a GGUF nor safetensors; `quant = {quant:?}` \
             cannot be satisfied"
        )
    }

    /// Resolve a model spec to local GGUF and tokenizer file paths via
    /// hf-hub. Downloads on first use; subsequent calls are cached.
    async fn resolve_files(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<(PathBuf, PathBuf)> {
        let api = self.hf_api_for(&source_id.scheme)?;
        let repo_path = source_id.repo_path();
        let repo = api.model(repo_path.clone());
        let display_id = source_id.to_string();

        let info = repo
            .info()
            .await
            .with_context(|| format!("fetch HF repo info for {display_id}"))?;

        let quant = spec.quant.as_deref().unwrap_or("");
        let quant_lc = quant.to_lowercase();
        let gguf_filename = info
            .siblings
            .iter()
            .map(|s| s.rfilename.as_str())
            .filter(|name| name.to_lowercase().ends_with(".gguf"))
            .find(|name| quant_lc.is_empty() || name.to_lowercase().contains(&quant_lc))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no GGUF file matching quant {:?} in repo {display_id}",
                    spec.quant,
                )
            })?
            .to_string();

        tracing::info!(
            model = %display_id,
            file = %gguf_filename,
            "resolving GGUF (may be cached)"
        );
        let gguf_path = repo
            .get(&gguf_filename)
            .await
            .with_context(|| format!("fetch GGUF {gguf_filename}"))?;

        // GGUF-only HF repos (unsloth/Qwen3-*-GGUF, Qwen/Qwen3-*-GGUF,
        // etc.) ship the .gguf file but not tokenizer.json — the
        // tokenizer.json lives in the base non-GGUF repo. Derive the
        // base repo id by stripping a `-GGUF` / `-gguf` suffix; if
        // there's no such suffix the same repo is used (works for
        // non-GGUF model_ids). Stripping happens on the repo_path
        // (scheme already accounted for) so this composes cleanly with
        // helexa-scheme GGUF repos too.
        let tokenizer_repo_path = repo_path
            .strip_suffix("-GGUF")
            .or_else(|| repo_path.strip_suffix("-gguf"))
            .unwrap_or(&repo_path)
            .to_string();
        let tokenizer_repo = if tokenizer_repo_path == repo_path {
            repo
        } else {
            tracing::debug!(
                from = %repo_path,
                to = %tokenizer_repo_path,
                "tokenizer.json sourced from base repo (GGUF suffix stripped)"
            );
            api.model(tokenizer_repo_path.clone())
        };
        let tokenizer_path = Self::fetch_tokenizer(&tokenizer_repo, &tokenizer_repo_path).await?;
        // Same repo as the tokenizer — a GGUF-only repo carries none of
        // them, and the base repo carries them all (#272, #280).
        Self::fetch_model_sidecars(&tokenizer_repo, &tokenizer_repo_path).await;
        Ok((gguf_path, tokenizer_path))
    }

    /// Non-streaming chat completion.
    ///
    /// Runs the *same* producer as the streaming path and buffers the
    /// result (#285). This used to be a second, independent inference
    /// path holding the per-model `inference_lock` for the whole
    /// request, which made it invisible to the batch engine (#98):
    /// concurrent non-streaming callers serialized completely —
    /// measured on beast at 1.00x aggregate throughput across 1/2/4/8
    /// concurrency, against 3.98x for the same work streamed.
    /// `max_in_flight` bought those requests admission and nothing
    /// else, and nothing distinguished it from a legitimately busy node.
    ///
    /// Collapsing both shapes onto `inference_stream` means batching,
    /// prefix-cache reuse, tool-call extraction, the reasoning governor
    /// and server-measured timing apply identically to both, and there
    /// is no second place the same wire object is assembled — the shape
    /// of defect that #252 and #272 both were.
    pub async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
        principal: Option<String>,
        wire: WireSurface,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        let stream = self.inference_stream(request, principal, wire).await?;
        wire_chat::collect_chat_completion(
            stream.events,
            stream.id,
            stream.created,
            stream.model_id,
        )
        .await
        .map_err(|e| InferenceError::Other(anyhow::anyhow!(e)))
    }

    /// Run a streaming chat completion against a loaded model.
    ///
    /// Returns an `mpsc::Receiver` that yields `ChatCompletionChunk`s in
    /// OpenAI SSE format. The first chunk carries the assistant role;
    /// subsequent chunks carry incremental `content` deltas; the final
    /// chunk carries `finish_reason`. The handler is responsible for
    /// wrapping these into an SSE response and appending the `[DONE]`
    /// terminator.
    ///
    /// Token-by-token decoding tracks the cumulative decoded prefix so
    /// BPE byte-fallback boundaries don't split a UTF-8 char across
    /// chunks.
    pub async fn chat_completion_stream(
        &self,
        request: ChatCompletionRequest,
        principal: Option<String>,
        wire: WireSurface,
    ) -> Result<mpsc::Receiver<ChatCompletionChunk>, InferenceError> {
        self.chat_completion_stream_with(
            request,
            wire_chat::ChatProjectionConfig::default(),
            principal,
            wire,
        )
        .await
    }

    /// Same as [`Self::chat_completion_stream`] but lets the caller
    /// pick the projection config — currently used by the HTTP
    /// handler to thread `x-include-thinking` from the request
    /// headers into [`wire_chat::ChatProjectionConfig::include_thinking`].
    pub async fn chat_completion_stream_with(
        &self,
        request: ChatCompletionRequest,
        mut config: wire_chat::ChatProjectionConfig,
        principal: Option<String>,
        wire: WireSurface,
    ) -> Result<mpsc::Receiver<ChatCompletionChunk>, InferenceError> {
        let stream = self.inference_stream(request, principal, wire).await?;
        // Fill in the model's reasoning markers if the caller
        // didn't pre-populate them — they're a property of the
        // loaded model (which the HTTP handler doesn't reach into
        // directly), not of the request.
        if config.reasoning_markers.is_none() {
            config.reasoning_markers = stream.reasoning_markers.clone();
        }
        Ok(wire_chat::project_chat_stream_with(
            stream.events,
            stream.id,
            stream.created,
            stream.model_id,
            config,
        ))
    }

    /// Streaming OpenAI Responses API entry point. Same harness
    /// output as [`Self::chat_completion_stream`], projected into
    /// the named-event SSE frames the Responses API client wants.
    /// `response_id` and `message_item_id` are stamped into every
    /// frame so the consumer can correlate.
    pub async fn responses_stream(
        &self,
        request: ChatCompletionRequest,
        response_id: String,
        message_item_id: String,
        principal: Option<String>,
        wire: WireSurface,
    ) -> Result<mpsc::Receiver<crate::wire::openai_responses::ResponseStreamFrame>, InferenceError>
    {
        let stream = self.inference_stream(request, principal, wire).await?;
        let meta = crate::wire::openai_responses::ResponseMeta {
            response_id,
            created_at: stream.created,
            model_id: stream.model_id,
            message_item_id,
        };
        Ok(crate::wire::openai_responses::project_responses_stream(
            stream.events,
            meta,
        ))
    }

    /// Format-agnostic streaming inference. Returns the raw
    /// [`InferenceEvent`] receiver plus the per-request metadata
    /// wire projectors stamp onto their frames. Lets every wire
    /// format land on the same harness output without duplicating
    /// setup / dispatch / spawn logic.
    async fn inference_stream(
        &self,
        request: ChatCompletionRequest,
        principal: Option<String>,
        wire: WireSurface,
    ) -> Result<InferenceStream, InferenceError> {
        let handle = {
            let models = self.models.read().await;
            models.get(&request.model).cloned()
        };
        let handle = match handle {
            Some(h) => h,
            // Absent from the registry: distinguish a genuinely unloaded
            // model from one whose slot is briefly gone mid auto-recovery
            // (#17), so the client gets a transient "retry shortly" instead
            // of a misleading "not loaded".
            None if self.is_recovering(&request.model).await => {
                return Err(recovering_error(&request.model));
            }
            None => return Err(InferenceError::ModelNotLoaded(request.model.clone())),
        };
        // The match is technically infallible without `cuda` (only Single
        // exists), but the cfg-gated Tp arm makes this the right shape
        // under both feature flags.
        #[allow(clippy::infallible_destructuring_match)]
        let loaded = match handle {
            LoadedHandle::Single(m) => m,
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(m) => {
                return self.inference_tp_stream(m, request, principal, wire).await;
            }
            LoadedHandle::Image(_) | LoadedHandle::Decision(_) | LoadedHandle::Audio(_) => {
                return Err(InferenceError::WrongModality {
                    model_id: request.model.clone(),
                });
            }
        };

        let prompt = build_prompt_for_request(
            loaded.chat_template.as_deref(),
            &request,
            &loaded.reasoning_efforts,
            loaded.preserve_thinking,
        )?;
        let encoding = loaded
            .tokenizer
            .encode(prompt.as_str(), true)
            .map_err(|e| InferenceError::Other(anyhow::anyhow!("tokenize: {e:#}")))?;
        let mut prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();

        // Stage C1: vision routing for the streaming path. Mirrors the
        // non-streaming `chat_completion` block — detect image content,
        // reject it against text-only models, preprocess each image and
        // expand its `<|image_pad|>` sentinel to the per-image patch
        // count, then carry the payload through to a single-shot
        // image-spliced prefill. Non-image requests skip all of this.
        // Returning early here (before the `Start` event below) keeps a
        // rejected vision request from opening a half-formed SSE stream.
        let vision_route: Option<(Vec<super::device_worker::jobs::ImageInput>, u32)> =
            if request_has_images(&request) {
                if !loaded.has_vision {
                    return Err(InferenceError::VisionUnsupported {
                        model_id: request.model.clone(),
                    });
                }
                let image_token_id =
                    loaded
                        .image_token_id
                        .ok_or_else(|| InferenceError::VisionUnsupported {
                            model_id: request.model.clone(),
                        })?;
                let factor =
                    loaded
                        .image_grid_factor
                        .ok_or_else(|| InferenceError::VisionUnsupported {
                            model_id: request.model.clone(),
                        })?;
                let profile = super::preprocess::PreprocessProfile::qwen3_6();
                let images = extract_images_from_request(&request, &profile)
                    .map_err(|e| InferenceError::Other(anyhow::anyhow!("extract_images: {e:#}")))?;
                if images.is_empty() {
                    return Err(InferenceError::Other(anyhow::anyhow!(
                        "request has image content but extractor produced zero images"
                    )));
                }
                // Per-image LM token count from each image's resized grid (#14).
                let per_image_counts: Vec<usize> = images
                    .iter()
                    .map(|im| (im.h / factor) * (im.w / factor))
                    .collect();
                prompt_tokens =
                    expand_image_pad_tokens(&prompt_tokens, image_token_id, &per_image_counts)
                        .map_err(InferenceError::Other)?;
                Some((images, image_token_id))
            } else {
                None
            };

        // Resolve sampling once: request → the model's
        // generation_config.json → built-in fallback (#272).
        let sampling = super::sampling::SamplingParams::resolve(
            &requested_sampling(&request),
            &loaded.generation_defaults,
            unix_subsec_nanos(),
        );
        // The output budget the request declared, under either
        // spelling (#254), and the fallback when it declares none.
        // One value drives generation, KV pricing and admission — they
        // disagreed before, and the gate priced a budget nobody asked
        // for (#278).
        //
        // Resolved before the governor because the governor's budget is
        // now carved out of it.
        let requested_output = request.effective_max_tokens().map(|t| t as usize);
        let cfg_output_reserve = self.context_limit_cfg.output_reserve_tokens;
        let max_new = cap_to_sequence(
            requested_output.unwrap_or(cfg_output_reserve),
            prompt_tokens.len(),
            loaded.sequence_cap,
        );

        // Bound the think block so some of the caller's budget survives
        // for the answer (#223).
        let reasoning_budget =
            requested_reasoning_budget(&request, &self.reasoning_budget_cfg, max_new);
        let governor = super::reasoning_budget::ReasoningGovernor::new(
            reasoning_budget,
            loaded
                .reasoning_tokens
                .as_ref()
                .map(|p| (p.open_id, p.close_id)),
            prompt_opens_reasoning(&prompt_tokens, loaded.reasoning_tokens.as_ref()),
        );

        let eos_id = loaded
            .tokenizer
            .token_to_id("<|im_end|>")
            .or_else(|| loaded.tokenizer.token_to_id("<|endoftext|>"));

        let device = loaded.device.clone();
        let tokenizer = loaded.tokenizer.clone();
        let model_id = request.model.clone();
        let id = format!("chatcmpl-{:x}", unix_subsec_nanos());
        let created = unix_now_secs();

        // Bounded channel so the producer (blocking inference) is back-
        // pressured by the consumer (SSE writer, via the wire
        // projector). 32 is generous — tokens arrive one at a time
        // and downstream consumption is async.
        let (tx, event_rx) = mpsc::channel::<InferenceEvent>(32);

        // Refuse if the model is already poisoned. No point opening
        // an SSE stream just to send the Start event and then bail.
        if loaded.poisoned.load(Ordering::Acquire) {
            return Err(self.trigger_recovery(&model_id).await);
        }

        // Start event: tells the wire projector to emit its
        // format-specific "the assistant is about to speak" frame
        // (an OpenAI `delta: {role: "assistant"}` chunk here; a
        // `response.created` + `response.output_item.added` pair on
        // the Responses path). If sending fails the receiver is
        // already gone; bail before kicking off the heavy work.
        tx.send(InferenceEvent::Start)
            .await
            .map_err(|_| InferenceError::Other(anyhow::anyhow!("client disconnected")))?;

        // Span context — spawn_blocking detaches from the async
        // executor so we capture the span explicitly and re-enter it
        // inside the closure to keep the req_id on every emitted line.
        let req_id = new_req_id();
        let span = tracing::info_span!(
            "chat_stream",
            req_id = %req_id,
            model = %model_id,
            wire = wire.as_str()
        );
        let prompt_len = prompt_tokens.len();
        let req_start = std::time::Instant::now();
        // Cloned `Arc<LoadedModel>` so the spawned task can mark the
        // model poisoned if its forward fails.
        let loaded_for_task = Arc::clone(&loaded);
        let span_for_starting = span.clone();
        let span_for_task = span.clone();
        // Query VRAM before entering the span so we don't await inside
        // an entered guard (Span::enter creates a synchronous guard
        // that can't span await points). The span gets entered in a
        // separate scope below purely for the log emission.
        let (vram_free_mb, vram_total_mb) = loaded.query_vram().await;
        {
            let _g = span_for_starting.enter();
            tracing::info!(
                prompt_len,
                max_new,
                temperature = sampling.temperature,
                top_p = ?sampling.top_p,
                top_k = ?sampling.top_k,
                seed = sampling.seed,
                ?eos_id,
                vram_free_mb,
                vram_total_mb,
                vision = vision_route.is_some(),
                "chat_completion (stream): starting"
            );
        }

        validate_request(
            prompt_len,
            vram_free_mb,
            loaded.effective_prompt_cap(),
            loaded.context_profile.as_ref(),
            &self.context_limit_cfg,
        )?;
        if vision_route.is_some() {
            validate_vision_prefill(prompt_len, vram_free_mb)?;
        }

        // Routing parallel to the non-streaming chat_completion: CUDA
        // goes through the worker (async task), CPU keeps the
        // spawn_blocking + Arc<Mutex<ModelArch>> path. Both branches
        // acquire `loaded.inference_lock` from inside the spawned
        // task so concurrent stream requests against the same model
        // serialise at the request boundary (preventing the
        // chunked-prefill KV-cache interleave failure mode). The
        // role chunk was already sent above, so the client sees
        // immediate "stream open" feedback even when this request
        // queues behind another for the lock.
        // Admission control (#53): refuse before opening the stream if the
        // model's bounded queue is full / the wait elapses. The permit moves
        // into the inference task and is held until it completes.
        let admit = loaded
            .admission
            .enter_with_kv(
                principal.as_deref(),
                kv_reservation_mb(
                    prompt_len,
                    requested_output,
                    loaded.context_profile.as_ref(),
                    &self.context_limit_cfg,
                ),
            )
            .await
            .map_err(InferenceError::from)?;

        let tool_schemas = build_tool_schemas(&request);
        // Batched decode engine (#98): text streams multiplex through
        // the per-model engine instead of serializing on
        // inference_lock. Vision requests keep the direct path (they
        // can't batch — M-RoPE positions) and serialize against the
        // engine via the lock it holds while active.
        if vision_route.is_none() && loaded.engine.is_some() {
            let engine = loaded.engine.clone().expect("checked is_some");
            engine
                .submit(super::engine::EngineRequest {
                    prompt_tokens,
                    max_new,
                    sampling: sampling.clone(),
                    // The engine builds its own per-slot governor from
                    // this, since slots in a batch differ (#223).
                    reasoning_budget,
                    eos_id,
                    tool_schemas,
                    tx,
                    admit,
                    span: span_for_task,
                })
                .await
                .map_err(InferenceError::Other)?;
        } else if let (Some(worker), Some(handle)) = (loaded.worker.clone(), loaded.arch_handle) {
            #[cfg(feature = "cuda")]
            {
                let prompt_tokens = prompt_tokens.clone();
                let reasoning_tokens_inner = loaded.reasoning_tokens.clone();
                let tool_call_tokens_inner = loaded.tool_call_tokens.clone();
                let tool_schemas_inner = tool_schemas.clone();
                let model_id_inner = model_id.clone();
                tokio::spawn(
                    async move {
                        let _admit = admit;
                        let _inference_guard = loaded_for_task.inference_lock.lock().await;
                        match stream_inference_via_worker(
                            model_id_inner,
                            worker,
                            handle,
                            tokenizer,
                            prompt_tokens,
                            vision_route,
                            loaded_for_task.prefix_cache.as_deref(),
                            &loaded_for_task.prefill_rate,
                            max_new,
                            sampling.clone(),
                            governor,
                            eos_id,
                            reasoning_tokens_inner,
                            tool_call_tokens_inner,
                            tool_schemas_inner,
                            tx,
                        )
                        .await
                        {
                            Ok(_finish_reason) => tracing::info!(
                                prompt_tokens = prompt_len,
                                total_ms = req_start.elapsed().as_millis(),
                                "chat_completion (stream): done"
                            ),
                            Err(e) => {
                                let chain = format!("{e:#}");
                                if is_device_fault(&chain) {
                                    loaded_for_task.poisoned.store(true, Ordering::Release);
                                    tracing::error!(
                                        error = %chain,
                                        prompt_tokens = prompt_len,
                                        total_ms = req_start.elapsed().as_millis(),
                                        "chat_completion (stream): failed with device fault, model marked poisoned"
                                    );
                                } else {
                                    tracing::error!(
                                        error = %chain,
                                        prompt_tokens = prompt_len,
                                        total_ms = req_start.elapsed().as_millis(),
                                        "chat_completion (stream): failed (non-device fault); model NOT marked poisoned"
                                    );
                                }
                            }
                        }
                    }
                    .instrument(span_for_task),
                );
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (worker, handle, span_for_task);
                unreachable!("worker handle present without cuda feature");
            }
        } else if let Some(arch_arc) = loaded.arch.clone() {
            let reasoning_tokens_inner = loaded.reasoning_tokens.clone();
            let tool_call_tokens_inner = loaded.tool_call_tokens.clone();
            let tool_schemas_inner = tool_schemas.clone();
            tokio::task::spawn_blocking(move || {
                let _admit = admit;
                let _g = span_for_task.enter();
                // `blocking_lock` is safe here: spawn_blocking runs on
                // a dedicated thread, not on the async runtime, so
                // there's no executor to stall.
                let _inference_guard = loaded_for_task.inference_lock.blocking_lock();
                let mut guard = arch_arc.blocking_lock();
                match run_inference_streaming(
                    &mut guard,
                    &device,
                    &tokenizer,
                    &prompt_tokens,
                    loaded_for_task.prefix_cache.as_deref(),
                    max_new,
                    sampling.clone(),
                    governor,
                    eos_id,
                    reasoning_tokens_inner.as_ref(),
                    tool_call_tokens_inner.as_ref(),
                    tool_schemas_inner,
                    &tx,
                ) {
                    Ok(()) => tracing::info!(
                        prompt_tokens = prompt_len,
                        total_ms = req_start.elapsed().as_millis(),
                        "chat_completion (stream): done"
                    ),
                    Err(e) => {
                        let chain = format!("{e:#}");
                        if is_device_fault(&chain) {
                            loaded_for_task.poisoned.store(true, Ordering::Release);
                            tracing::error!(
                                error = %chain,
                                prompt_tokens = prompt_len,
                                total_ms = req_start.elapsed().as_millis(),
                                "chat_completion (stream): failed with device fault, model marked poisoned"
                            );
                        } else {
                            tracing::error!(
                                error = %chain,
                                prompt_tokens = prompt_len,
                                total_ms = req_start.elapsed().as_millis(),
                                "chat_completion (stream): failed (non-device fault); model NOT marked poisoned"
                            );
                        }
                    }
                }
            });
        } else {
            return Err(InferenceError::Other(anyhow::anyhow!(
                "LoadedModel has neither worker handle nor local arch — load-path bug"
            )));
        }

        // Hand the raw event channel back to the public entry
        // points (chat_completion_stream / responses_stream); they
        // pick the wire projection.
        let reasoning_markers = loaded.reasoning_tokens.clone();
        Ok(InferenceStream {
            events: event_rx,
            id,
            created,
            model_id,
            reasoning_markers,
        })
    }
}

/// The seam between inference (one shape, always) and wire formats
/// (many shapes, projector-per-format). Public so the format
/// projectors live outside the harness and the harness's
/// streaming-inference internals stay encapsulated.
pub struct InferenceStream {
    /// Stream of model-output events. Producers (the various
    /// inference loops) emit on this; consumers (wire projectors)
    /// read from it.
    pub events: mpsc::Receiver<InferenceEvent>,
    /// Request id stamped into every wire-format frame
    /// (`chatcmpl-…` for chat completions; the Responses path
    /// makes its own `resp_…` id separately and ignores this one).
    pub id: String,
    /// Unix seconds when inference began. Same field threads into
    /// every wire format's `created` / `created_at` slot.
    pub created: u64,
    /// Local model id (no endpoint prefix). Stamped into every
    /// wire-format frame so consumers can correlate.
    pub model_id: String,
    /// Open/close reasoning marker text (and token ids) for the
    /// loaded model, or `None` for non-reasoning models. Used by
    /// the chat-completions projector when `include_thinking` is
    /// set — the projector re-wraps reasoning content with the
    /// literal markers so client-side parsers (helexa-acp's
    /// `ThinkParser`) see the original on-the-wire shape.
    pub reasoning_markers: Option<ReasoningTokenPair>,
}

/// Auto-recovery (#17) — rebuild a poisoned model's device context
/// automatically instead of leaving it bricked until a human reloads.
impl CandleHarness {
    /// This model's load gate, created on first use (#255).
    ///
    /// Keyed per model id on purpose: loading one model must not block
    /// loading a different one. A single global load lock would serialise
    /// the whole fleet's cold-loads behind whichever model happened to be
    /// first, which on a multi-model node is a worse problem than the one
    /// being fixed.
    pub(crate) async fn load_gate(&self, model_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut gates = self.loading.lock().await;
        Arc::clone(
            gates
                .entry(model_id.to_string())
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    }

    /// Close admission on every loaded model (#256). Called once when
    /// shutdown begins, before the drain waits on in-flight work.
    pub async fn close_all_admission(&self) {
        let models = self.models.read().await;
        for handle in models.values() {
            handle.close_admission();
        }
        tracing::info!(
            models = models.len(),
            "admission closed for shutdown; queued requests will be refused"
        );
    }

    /// Per-model admission load for `GET /health` (#53): in-flight + queued
    /// counts for every resident model. Lock-free per-model reads, so this
    /// only briefly holds the registry read lock to enumerate handles.
    pub async fn load_snapshot(&self) -> Vec<cortex_core::discovery::ModelLoad> {
        let models = self.models.read().await;
        models
            .values()
            .map(|handle| {
                let (in_flight, queue_depth) = handle.load();
                let (max_in_flight, max_queue_depth) = handle.capacity();
                let (anon_in_flight, anon_max_in_flight) = handle.anon_load();
                let rej = handle.rejections();
                let (kv_budget_mb, kv_available_mb) = handle.kv_budget();
                let (tok_s_prefill, tok_s_decode) = handle.rates();
                cortex_core::discovery::ModelLoad {
                    id: handle.model_id().to_string(),
                    in_flight,
                    queue_depth,
                    max_in_flight,
                    max_queue_depth,
                    rejected_queue_full: rej.queue_full,
                    rejected_timeout: rej.timeout,
                    rejected_per_principal: rej.per_principal,
                    anon_in_flight,
                    anon_max_in_flight,
                    rejected_anon_yield: rej.anon_yield,
                    rejected_kv_timeout: rej.kv_timeout,
                    rejected_kv_unservable: rej.kv_unservable,
                    kv_budget_mb,
                    kv_available_mb,
                    tok_s_prefill,
                    tok_s_decode,
                    replicas: match handle {
                        LoadedHandle::Audio(a) => a.replica_loads(),
                        _ => Vec::new(),
                    },
                }
            })
            .collect()
    }

    /// True while `model_id` is being auto-recovered (its slot is briefly
    /// absent from the registry during the reload).
    pub async fn is_recovering(&self, model_id: &str) -> bool {
        self.recovering.read().await.contains_key(model_id)
    }

    /// Single-flight trigger from the request path: enqueue a rebuild for a
    /// poisoned model (only the first caller per model enqueues) and return
    /// the transient "recovering" error to hand back to the client.
    async fn trigger_recovery(&self, model_id: &str) -> InferenceError {
        // Snapshot the model's shape while its registry slot still
        // exists — it disappears during the unload→reload window, and
        // list_models needs it to keep advertising the model (#20).
        let snapshot = {
            let models = self.models.read().await;
            models
                .get(model_id)
                .map(|h| RecoveringSnapshot {
                    devices: h.devices(),
                    capabilities: h.capabilities(),
                })
                .unwrap_or_default()
        };
        let newly = self
            .recovering
            .write()
            .await
            .insert(model_id.to_string(), snapshot)
            .is_none();
        if newly {
            tracing::warn!(model = %model_id, "auto-recovery: poisoned, enqueueing rebuild");
            if self.recovery_tx.send(model_id.to_string()).is_err() {
                // Background task gone (harness shutting down). Drop the
                // marker and fall back to the manual-reload message.
                self.recovering.write().await.remove(model_id);
                tracing::error!(model = %model_id, "auto-recovery: task unavailable");
                return poisoned_error(model_id);
            }
        }
        recovering_error(model_id)
    }

    /// Rebuild a poisoned model: `unload_model` (drops it → cudarc aborts
    /// NCCL + releases the context) then `load_model` from the retained
    /// spec. A successful reload re-runs NCCL init + sanity inside the load
    /// path, so it returns a fresh, healthy model; a failed reload leaves
    /// the model unloaded (recoverable by the next load), never poisoned
    /// forever. Runs on the background task — never inline on the request
    /// path (would deadlock on the `models` write lock).
    async fn recover_one(&self, model_id: &str) {
        let spec = {
            let models = self.models.read().await;
            models.get(model_id).map(|h| h.spec().clone())
        };
        let Some(spec) = spec else {
            self.recovering.write().await.remove(model_id);
            return;
        };
        tracing::warn!(model = %model_id, "auto-recovery: unload+reload starting");
        if let Err(e) = self.unload_model(model_id).await {
            tracing::error!(
                model = %model_id,
                error = %format!("{e:#}"),
                "auto-recovery: unload failed (continuing to reload)"
            );
        }
        match self.load_model(&spec).await {
            Ok(()) => tracing::info!(model = %model_id, "auto-recovery: reloaded; model healthy"),
            Err(e) => tracing::error!(
                model = %model_id,
                error = %format!("{e:#}"),
                "auto-recovery: reload failed; model left unloaded"
            ),
        }
        self.recovering.write().await.remove(model_id);
    }
}

#[async_trait]
impl Harness for CandleHarness {
    fn name(&self) -> &str {
        "candle"
    }

    async fn health(&self) -> HarnessHealth {
        HarnessHealth {
            name: "candle".into(),
            running: true,
            uptime_secs: None,
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let models = self.models.read().await;
        let recovering = self.recovering.read().await;
        let mut out: Vec<ModelInfo> = Vec::with_capacity(models.len());
        for h in models.values() {
            // A poisoned model with recovery in flight reports
            // `recovering` (the operator-actionable state); bare
            // `poisoned` only appears if the recovery task is gone.
            let status = if recovering.contains_key(h.model_id()) {
                "recovering".into()
            } else if h.is_poisoned() {
                "poisoned".into()
            } else {
                "loaded".into()
            };
            // Self-derived limit (#67) — computed from the model's
            // physics + live free VRAM + measured prefill rate. `None`
            // for arches without a context profile. `cost` stays
            // operator-set in the catalogue, filled by the gateway.
            let limit = h.derived_limit(&self.context_limit_cfg);
            out.push(ModelInfo {
                id: h.model_id().into(),
                harness: "candle".into(),
                status,
                devices: h.devices(),
                vram_used_mb: None,
                capabilities: h.capabilities(),
                limit,
                cost: None,
                tool_call: h.has_tool_call(),
                reasoning: h.has_reasoning(),
                preserve_thinking: h.preserve_thinking(),
                servable: h.servability(&self.context_limit_cfg),
                replicas: match h {
                    LoadedHandle::Audio(a) if a.replicas.len() > 1 => Some(a.replicas.len()),
                    _ => None,
                },
                // The rungs this model's own template accepts (#290),
                // discovered at load rather than invented. Advertising a
                // rung the template rejects hands callers a name that
                // errors, and omitting the model's default hides its
                // strongest setting. (Whether a given client reads this
                // is another matter — pi-ai does not; see
                // `reasoning_effort`'s module doc.)
                reasoning_budget: {
                    let efforts = h.reasoning_efforts();
                    let slots = h.capacity().0;
                    // Withdraw the deepest rung on a busy node, but never
                    // a model's only rung — the rule steers a choice, and
                    // with one option there is no choice to steer.
                    let withhold = (efforts.levels.len() > 1
                        && !super::reasoning_budget::long_rung_available(slots))
                    .then(|| super::reasoning_budget::longest_rung(&efforts.levels))
                    .flatten()
                    .cloned();
                    efforts
                        .levels
                        .iter()
                        .map(|effort| cortex_core::harness::ReasoningBudgetRung {
                            default: efforts.default.as_deref() == Some(effort.as_str()),
                            effort: effort.clone(),
                            // No cap: effort reaches the model through its
                            // template, and how many tokens it then spends
                            // is the model's business. Enforcing effort by
                            // truncation is the defect #290 fixed.
                            tokens: None,
                            unavailable_reason: (withhold.as_deref() == Some(effort.as_str()))
                                .then(|| format!("max_in_flight={slots}")),
                        })
                        .collect()
                },
            });
        }
        // Models mid-recovery whose registry slot is absent (the
        // unload→reload window, ~minutes for a large TP model) stay
        // listed from their trigger-time snapshot so cortex holds the
        // route instead of reporting them evicted/unknown (#20).
        for (id, snap) in recovering.iter() {
            if !models.contains_key(id) {
                out.push(ModelInfo {
                    id: id.clone(),
                    harness: "candle".into(),
                    status: "recovering".into(),
                    devices: snap.devices.clone(),
                    vram_used_mb: None,
                    capabilities: snap.capabilities.clone(),
                    limit: None,
                    cost: None,
                    preserve_thinking: None,
                    tool_call: false, // snapshot doesn't carry these; safe default
                    reasoning: false,
                    // Mid-recovery: the handle is gone, so there is
                    // nothing to evaluate. No opinion, not "unservable".
                    servable: None,
                    // A recovering model is a trigger-time snapshot; it
                    // is not serving, so it advertises no controls.
                    reasoning_budget: Vec::new(),
                    replicas: None,
                });
            }
        }
        Ok(out)
    }

    async fn load_model(&self, spec: &ModelSpec) -> Result<()> {
        // Set by the dense load below; the KV budget reserves the expert
        // tier's VRAM when it is true.
        let mut experts_on_host_resolved = false;
        if spec.harness != "candle" {
            anyhow::bail!("expected harness=candle, got harness={}", spec.harness);
        }

        // Single-flight per model id (#255). Take this model's gate before
        // the membership check, so concurrent callers queue here instead of
        // all deciding the model is absent and each starting its own load.
        // Held for the whole load: releasing early would reopen the race
        // for however long the weights take to materialise, which for a
        // 27B is minutes.
        let gate = self.load_gate(&spec.model_id).await;
        let _load_guard = gate.lock().await;

        // Re-check UNDER the gate. A caller that queued behind a load
        // which has since succeeded must see it, not start a second one —
        // this is the check that actually protects the device, the one
        // above the gate could only ever have been advisory.
        {
            let models = self.models.read().await;
            if models.contains_key(&spec.model_id) {
                // Same error as before: cortex reads "already loaded" as
                // success on its cold-load path, so a coalesced caller
                // gets the outcome it wanted.
                anyhow::bail!("model '{}' already loaded", spec.model_id);
            }
        }

        // Parse the model id, substituting the harness's default
        // source for bare `org/name` entries so existing operator
        // configs keep working unchanged. Stored on the request-local
        // path so downstream resolve_* can ask the right registry.
        let source_id = spec
            .model_id
            .parse::<cortex_core::source::ModelSourceId>()
            .with_context(|| format!("parse model id '{}' as scheme:org/name", spec.model_id))?
            .with_default_scheme(self.default_source_scheme());

        // Preflight: classify the source repo and apply the
        // tp/quant/source feasibility table before any device
        // allocation, NCCL handshake, or weight fetch. Failures bubble
        // up as `super::preflight::PreflightError` wrapped in anyhow;
        // the api.rs handler downcasts to produce a 422 with structured
        // JSON. The plan it returns is not yet threaded through the
        // dispatch — downstream `resolve_files` / `resolve_dense_files`
        // re-run their own substring match — but the structured error
        // surface is the main payoff.
        let api = self.hf_api_for(&source_id.scheme)?;
        let cache = self.hf_cache_for(&source_id.scheme)?;
        let plan = super::preflight::preflight(&api, &cache, &source_id, spec)
            .await
            .map_err(anyhow::Error::new)?;

        // Diffusers pipelines (#198) take the image path: single-GPU,
        // BF16, worker-thread-resident. Preflight already rejected
        // tp>1 and quant for this format.
        if matches!(plan.format, super::preflight::SourceFormat::Diffusers) {
            return self.load_image_model(spec, &source_id).await;
        }
        // Laya decision models (#336) take the decision path: one
        // device, unquantized (preflight rejected tp>1 and quant).
        if matches!(plan.format, super::preflight::SourceFormat::DecisionModel) {
            return self.load_decision_model(spec, &source_id).await;
        }
        // ACE-Step music models (#383) take the audio path: one device,
        // unquantized (preflight rejected tp>1 and quant).
        if matches!(plan.format, super::preflight::SourceFormat::AceStep) {
            let files =
                super::audio::AudioFiles::AceStep(self.resolve_audio_files(&source_id).await?);
            return self
                .load_audio_model(spec, files, super::audio::ACESTEP_LIMITS)
                .await;
        }
        // HeartMuLa (#393): the LM repo, plus its codec and generation
        // config from sibling repos.
        if matches!(plan.format, super::preflight::SourceFormat::HeartMuLa) {
            let files = super::audio::AudioFiles::HeartMuLa(
                self.resolve_heartmula_files(&source_id).await?,
            );
            return self
                .load_audio_model(spec, files, super::audio::HEARTMULA_LIMITS)
                .await;
        }

        let tp_size = spec.tensor_parallel.unwrap_or(1);
        if tp_size > 1 {
            #[cfg(feature = "cuda")]
            {
                return self.load_tp(spec, &source_id, tp_size).await;
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!(
                    "tensor_parallel={tp_size} requested for '{}': this neuron \
                     binary was built without --features cuda; TP requires CUDA + NCCL",
                    spec.model_id
                );
            }
        }

        let devices = spec.devices.clone().unwrap_or_else(|| vec![0]);
        let device = Self::pick_device(&devices)?;

        // Phase 4: load directly on the worker thread for CUDA;
        // legacy spawn_blocking + Arc<Mutex<>> only for CPU. Resolve
        // hf-hub paths up front (always async), then either dispatch
        // a load Job (CUDA) or call the legacy local loader (CPU).
        let worker: Option<Arc<super::device_worker::DeviceWorkerHandle>> = match &device {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => Some(self.ensure_device_worker(devices[0]).await?),
            _ => None,
        };

        let (
            tokenizer_path,
            arch_local,
            arch_handle,
            vision_meta,
            snapshot_capable,
            context_profile,
            sequence_cap,
            batchable,
        ) = if let Some(w) = &worker {
            // CUDA path: resolve, then load in the worker.
            if self.quant_selects_a_gguf(spec, &source_id).await? {
                let (gguf_path, tokenizer_path) = self.resolve_files(spec, &source_id).await?;
                let handle = w
                    .load_gguf(gguf_path, spec.model_id.clone())
                    .await
                    .map_err(|e| anyhow::anyhow!("worker load_gguf: {e:#}"))?;
                // GGUF Qwen3.6 releases don't ship the vision tower
                // (Qwen-VL weights are in the dense safetensors only),
                // so a GGUF load is text-only by construction. GGUF
                // archs are candle-transformers types — no snapshot
                // support either, and no introspectable layer layout
                // for a context profile.
                (
                    tokenizer_path,
                    None,
                    Some(handle),
                    VisionMeta::default(),
                    false,
                    None,
                    None,
                    false,
                )
            } else {
                let (config_path, tokenizer_path, safetensors_paths, engine_alone) =
                    self.resolve_dense_files_for(spec, &source_id, true).await?;
                let meta = VisionMeta::from_config_path(&config_path);
                // Context-limit physics (#67): single-GPU → world_size 1.
                // `None` for dense archs with no profile builder — they
                // fall back to the static prompt cap.
                let context_profile =
                    super::context_limit::profile_from_qwen3_5_config(&config_path, 1).or_else(
                        || super::context_limit::profile_from_qwen4_exp_config(&config_path, 1),
                    );
                // In-situ quantisation (#320) reaches the worker load
                // too, not just the CPU one — parsed here because
                // `spec` does not cross the channel.
                let isq = super::quant::parse_quant_string(spec.quant.as_deref())?;
                // Built here rather than in the worker: the worker has
                // no view of the config, and an `IsqCache` is a path,
                // so it crosses the channel freely.
                let isq_cache = self.isq_cache_for(
                    &spec.model_id,
                    &source_id.scheme,
                    spec.quant.as_deref(),
                    &safetensors_paths,
                );
                let engine_gguf = self.engine_gguf(spec);
                let experts_on_host = experts_on_host(spec, &config_path, engine_gguf.is_some());
                experts_on_host_resolved = experts_on_host;
                if experts_on_host {
                    tracing::info!(
                        model = %spec.model_id,
                        "loading routed experts into host memory (#318); the device \
                         holds the dense path and the activations cross per expert"
                    );
                }
                let load = w
                    .load_dense(
                        config_path,
                        safetensors_paths,
                        spec.model_id.clone(),
                        isq,
                        isq_cache,
                        super::device_worker::ExpertLoad {
                            on_host: experts_on_host,
                            gguf: engine_gguf,
                            alone: engine_alone,
                        },
                    )
                    .await
                    .map_err(|e| anyhow::anyhow!("worker load_dense: {e:#}"))?;
                // Prefix snapshots (#11): the built model answers for
                // itself on the way back, rather than the async side
                // re-deriving the answer from `config.json`. See
                // `DenseLoad` — the re-derivation is what silently
                // dropped batched decode for qwen4_exp.
                (
                    tokenizer_path,
                    None,
                    Some(load.handle),
                    meta,
                    load.supports_kv_snapshot,
                    context_profile,
                    load.sequence_cap,
                    load.supports_batched_decode,
                )
            }
        } else {
            // CPU path: legacy spawn_blocking + Arc<Mutex<ModelArch>>.
            let (tokenizer_path, arch) = if self.quant_selects_a_gguf(spec, &source_id).await? {
                self.load_arch_gguf(spec, &source_id, &device).await?
            } else {
                self.load_arch_dense(spec, &source_id, &device).await?
            };
            let snapshot_capable = arch.supports_kv_snapshot();
            let batchable = arch.supports_batched_decode();
            let sequence_cap = arch.sequence_cap();
            // CPU Qwen3.6 isn't a supported deployment target — the
            // 27B doesn't fit any reasonable CPU memory budget — so
            // we don't attempt to reach into the arch for vision
            // metadata or a context profile. Stays text-only, limit
            // falls back to the static prompt cap.
            (
                tokenizer_path,
                Some(Arc::new(Mutex::new(arch))),
                None,
                VisionMeta::default(),
                snapshot_capable,
                None,
                sequence_cap,
                batchable,
            )
        };

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer: {e:#}"))?;

        // Probe for reasoning markers in the tokenizer's
        // added-tokens table — `<think>` / `</think>` on Qwen3 +
        // DeepSeek-R1 + gpt-oss, `[THINK]` / `[/THINK]` on
        // Mistral Magistral, etc. `None` for non-reasoning models.
        // The streaming loop uses this to route between TextDelta
        // and ReasoningDelta without any hardcoded model
        // knowledge; wire projectors decide what to do with the
        // split.
        let reasoning_tokens = detect_reasoning_token_pair(|s| tokenizer.token_to_id(s));
        if let Some(ref pair) = reasoning_tokens {
            tracing::info!(
                model = %spec.model_id,
                open = %pair.open_text,
                close = %pair.close_text,
                open_id = pair.open_id,
                close_id = pair.close_id,
                "reasoning markers detected — streaming will route ReasoningDelta separately"
            );
        }
        let tool_call_tokens = detect_tool_call_token_pair(|s| tokenizer.token_to_id(s));
        if let Some(ref pair) = tool_call_tokens {
            tracing::info!(
                model = %spec.model_id,
                open = %pair.open_text,
                close = %pair.close_text,
                open_id = pair.open_id,
                close_id = pair.close_id,
                "tool-call markers detected — streaming will emit structured ToolCall events"
            );
        }
        // Probe `tokenizer_config.json` in the same snapshot dir.
        // When present and non-empty, the inference path renders
        // this Jinja template with the request's
        // `chat_template_kwargs` instead of using the hardcoded
        // ChatML formatter. Best-effort: missing or unparseable
        // configs silently fall through to the legacy path.
        let chat_template = super::chat_template::load_chat_template_alongside(&tokenizer_path);
        if chat_template.is_some() {
            tracing::info!(
                model = %spec.model_id,
                "chat_template loaded from tokenizer_config.json — prompt assembly will use the model's own template"
            );
        }

        let poisoned = Arc::new(AtomicBool::new(false));
        let inference_lock = Arc::new(tokio::sync::Mutex::new(()));
        let prefix_cache = self.new_prefix_cache(snapshot_capable).map(Arc::new);
        let prefill_rate = Arc::new(super::context_limit::PrefillRateEma::new());
        // Batched decode engine (#98): spawned when the operator raised
        // max_in_flight above 1 on a snapshot-capable worker-path model.
        // The *effective* limit, not the host's: a model that overrides
        // max_in_flight down to 1 is saying it cannot use a batch, and
        // the engine must hear that (#318).
        let effective_max_in_flight = self.admission_for(spec).max_in_flight;
        let engine = match (&worker, arch_handle) {
            (Some(w), Some(h))
                if snapshot_capable
                    && batchable
                    && effective_max_in_flight > 1
                    && super::engine::batching_enabled() =>
            {
                tracing::info!(
                    model = %spec.model_id,
                    max_slots = effective_max_in_flight,
                    "batched decode engine enabled (#98)"
                );
                Some(super::engine::EngineHandle::spawn(
                    super::engine::EngineConfig {
                        model_id: spec.model_id.clone(),
                        tokenizer: tokenizer.clone(),
                        reasoning_tokens: reasoning_tokens.clone(),
                        tool_call_tokens: tool_call_tokens.clone(),
                        max_slots: effective_max_in_flight,
                        backend: super::engine::BackendConfig::Single {
                            worker: Arc::clone(w),
                            handle: h,
                            prefix_cache: prefix_cache.clone(),
                            prefill_rate: Arc::clone(&prefill_rate),
                            poisoned: Arc::clone(&poisoned),
                            inference_lock: Arc::clone(&inference_lock),
                        },
                    },
                ))
            }
            _ => None,
        };
        // The model's published sampling, read from the snapshot dir
        // beside the tokenizer (#272), with the operator's per-model
        // override overlaid on top (#283). Absent is fine — it falls
        // back to the built-in defaults, which is what every model did
        // before.
        let generation_defaults =
            super::sampling::ModelGenerationDefaults::load_from_dir(&model_dir(&tokenizer_path))
                .with_operator_override(&spec.model_id, spec.sampling.as_ref());
        // Which effort rungs this model actually accepts (#290), asked
        // of the template rather than assumed. Empty when it has no
        // effort control, which is the pre-#290 behaviour.
        let reasoning_efforts = chat_template
            .as_deref()
            .map(|t| super::reasoning_effort::probe(t, &spec.model_id))
            .transpose()
            .unwrap_or_default()
            .unwrap_or_default();
        // Stamp the A/B arm in the journal at load, so a session
        // reviewed later can be attributed to the value it ran under
        // without reconstructing deploy history.
        tracing::info!(
            model = %spec.model_id,
            preserve_thinking = ?spec.preserve_thinking,
            "reasoning replay: preserve_thinking for this load (None = the template's own default)"
        );
        let loaded = Arc::new(LoadedModel {
            model_id: spec.model_id.clone(),
            generation_defaults,
            reasoning_efforts,
            preserve_thinking: spec.preserve_thinking,
            arch: arch_local,
            tokenizer,
            device,
            quant: spec.quant.clone(),
            devices,
            poisoned,
            worker,
            arch_handle,
            inference_lock,
            admission: super::admission::AdmissionController::new(&self.admission_for(spec)),
            reasoning_tokens,
            tool_call_tokens,
            chat_template,
            has_vision: vision_meta.has_vision,
            image_token_id: vision_meta.image_token_id,
            image_grid_factor: vision_meta.image_grid_factor,
            spec: spec.clone(),
            prefix_cache,
            context_profile,
            prefill_rate,
            derived_input_cap: AtomicUsize::new(0),
            last_free_mb: AtomicU64::new(0),
            engine,
            sequence_cap,
        });
        if loaded.prefix_cache.is_some() {
            tracing::info!(
                model = %spec.model_id,
                budget_mb = self.prefix_cache_cfg.budget_mb,
                max_entries = self.prefix_cache_cfg.max_entries,
                "prefix cache enabled for this model"
            );
        }

        // Seed the control-plane VRAM cache (#53) while the worker is idle
        // (load just finished), so `/models` has a value before the
        // background refresher's first tick and never queries the worker.
        let (free_mb, _) = loaded.query_vram().await;
        if free_mb > 0 {
            loaded.last_free_mb.store(free_mb, Ordering::Release);
            // Publish the KV budget while nothing is in flight (#257) —
            // the only moment a free-VRAM reading is not already net of
            // some running sequence's reservations.
            // What the expert tier may still come to hold is not
            // available to KV. Only the unfilled part: a tier warmed from
            // a routing profile is already resident at this reading, and
            // counting it again cost beast's Flash-Next 8 GB of KV budget
            // (a 16k prompt refused against 162 MiB).
            let tier_reserved_mb = if experts_on_host_resolved {
                super::arch::qwen3_5::expert_tier::configured_budget_mb()
                    .unwrap_or(0)
                    .saturating_sub(super::arch::qwen3_5::expert_tier::resident_mb())
            } else {
                0
            };
            let budget = kv_budget_mb(
                free_mb.saturating_sub(tier_reserved_mb),
                &self.context_limit_cfg,
                prefix_cache_reserved_mb(&self.prefix_cache_cfg),
            );
            loaded.admission.set_kv_budget_mb(budget);
            tracing::info!(
                model = %spec.model_id,
                free_at_load_mb = free_mb,
                tier_reserved_mb,
                kv_budget_mb = budget,
                "admission: KV budget published"
            );
        }

        let mut models = self.models.write().await;
        models.insert(spec.model_id.clone(), LoadedHandle::Single(loaded));
        tracing::info!(model = %spec.model_id, "model loaded");
        Ok(())
    }

    async fn unload_model(&self, model_id: &str) -> Result<()> {
        let removed = {
            let mut models = self.models.write().await;
            models.remove(model_id)
        };
        let Some(handle) = removed else {
            anyhow::bail!("model '{model_id}' not loaded");
        };
        // Single-GPU drops are immediate — the LoadedModel goes out of
        // scope with the Arc and candle frees VRAM. CUDA loads also
        // ship a `Job::DropArch` to the device worker so the boxed
        // `ModelArch` releases its CUDA allocations on the right
        // thread (with the bound context); without that, the Drop
        // would run on whatever tokio thread happens to be holding
        // the last `Arc<LoadedModel>` clone when this fn returns.
        // TP unloads further coordinate the subprocess pool below.
        match handle {
            LoadedHandle::Single(single) => {
                if let (Some(worker), Some(arch_handle)) =
                    (single.worker.as_ref(), single.arch_handle)
                    && let Err(e) = worker.drop_arch(arch_handle).await
                {
                    tracing::warn!(
                        model = %model_id,
                        error = %e,
                        "single-GPU unload: DropArch RPC failed (model state may leak in worker slab)"
                    );
                }
            }
            LoadedHandle::Image(img) => {
                // Drop the pipeline (DiT/VAE/pinned TE) on the device
                // worker thread so its CUDA tensors release on the
                // context that allocated them.
                if let Err(e) = img.worker.drop_image(img.handle).await {
                    tracing::warn!(
                        model = %model_id,
                        error = %e,
                        "image unload: DropImage RPC failed (pipeline may leak in worker slab)"
                    );
                }
            }
            LoadedHandle::Decision(dm) => {
                // Each checkpoint's weights drop on the thread that owns
                // them (the device worker, for a CUDA load).
                dm.release().await;
            }
            LoadedHandle::Audio(audio) => {
                // Drop each copy on its worker thread so its CUDA tensors
                // release on the context that allocated them.
                for r in &audio.replicas {
                    if let Err(e) = r.worker.drop_audio(r.handle).await {
                        tracing::warn!(
                            model = %model_id,
                            device = r.device,
                            error = %e,
                            "audio unload: DropAudio RPC failed (pipeline may leak in worker slab)"
                        );
                    }
                }
            }
            #[cfg(feature = "cuda")]
            LoadedHandle::Tp(tp) => {
                // Try to recover the inner TpLoadedModel so we can move
                // the pool and shut it down. If anyone else still holds
                // a clone of the Arc (shouldn't happen — the only owners
                // are the registry and any in-flight chat_completion),
                // bail with a clear marker rather than silently leaking.
                let tp = match Arc::try_unwrap(tp) {
                    Ok(t) => t,
                    Err(arc) => {
                        // Reinsert so we don't leave the registry in an
                        // inconsistent state.
                        let mut models = self.models.write().await;
                        models.insert(model_id.into(), LoadedHandle::Tp(arc));
                        anyhow::bail!("cannot unload '{model_id}': inference still in flight");
                    }
                };
                // Drop the leader's TpLeaderModel on the device worker
                // thread (CUDA tensors and Arc<Comm> clones release on
                // the same OS thread that allocated them).
                if let Err(e) = tp.worker.drop_tp(tp.leader_handle).await {
                    tracing::warn!(
                        model = %model_id,
                        error = %e,
                        "TP unload: DropTp RPC failed (leader model may leak in worker slab)"
                    );
                }
                // The pool mutex is Arc-shared with the batch engine's
                // active-phase guard (#98). `Arc::try_unwrap(tp)`
                // succeeding above means the engine is idle (it holds
                // `Arc<TpLoadedModel>` whenever it holds the pool
                // guard), so sole ownership is the expected case; the
                // fallback covers the narrow race where the engine's
                // guard is mid-release.
                match Arc::try_unwrap(tp.pool) {
                    Ok(pool_mutex) => {
                        let mut pool = pool_mutex.into_inner();
                        if let Err(e) = pool.unload_model(model_id).await {
                            tracing::warn!(model = %model_id, error = %e, "TP unload RPC failed");
                        }
                        if let Err(e) = pool.shutdown().await {
                            tracing::warn!(model = %model_id, error = %e, "TP pool shutdown failed");
                        }
                    }
                    Err(pool_arc) => {
                        tracing::warn!(
                            model = %model_id,
                            "TP unload: pool mutex still referenced (engine guard \
                             mid-release); unloading without explicit pool shutdown — \
                             worker children reap when the last reference drops"
                        );
                        let mut pool = pool_arc.lock().await;
                        if let Err(e) = pool.unload_model(model_id).await {
                            tracing::warn!(model = %model_id, error = %e, "TP unload RPC failed");
                        }
                    }
                }
            }
        }
        tracing::info!(model = %model_id, "model unloaded");
        Ok(())
    }

    async fn inference_endpoint(&self, model_id: &str) -> Option<String> {
        let models = self.models.read().await;
        models.contains_key(model_id).then(|| self.bind_url.clone())
    }
}

impl CandleHarness {
    /// Modalities `model_id` serves, whether or not it is loaded (#241).
    ///
    /// A loaded model answers from its own handle — it knows what it
    /// actually built. A cold model is derived from its cached repo by
    /// [`super::capability`], which reads the same two signals the
    /// loader dispatches on without touching the network or a device.
    ///
    /// `None` means this node genuinely cannot say: the id doesn't parse
    /// as a source, or the repo was never cached here. Callers must not
    /// turn that into an empty capability list — "unknown" and "serves
    /// nothing" are different answers, and conflating them is the bug
    /// this exists to fix.
    pub async fn discovered_capabilities(&self, model_id: &str) -> Option<Vec<String>> {
        if let Some(handle) = self.models.read().await.get(model_id) {
            return Some(handle.capabilities());
        }
        let source_id = model_id
            .parse::<cortex_core::source::ModelSourceId>()
            .ok()?
            .with_default_scheme(self.default_source_scheme());
        let cache = self.hf_cache_for(&source_id.scheme).ok()?;
        super::capability::from_cache(cache.path(), &source_id.repo_path())
    }

    /// Load a Z-Image diffusers pipeline (#198): resolve the component
    /// files, build the pipeline on the device worker thread, and
    /// register the model with `capabilities: ["image"]`.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables, unreachable_code))]
    async fn load_image_model(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<()> {
        let devices = spec.devices.clone().unwrap_or_else(|| vec![0]);
        let device = Self::pick_device(&devices)?;
        let worker: Arc<super::device_worker::DeviceWorkerHandle> = match &device {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => self.ensure_device_worker(devices[0]).await?,
            // On CPU builds this arm is the whole match: image serving
            // needs a CUDA device (CPU denoising is minutes-per-image).
            _ => anyhow::bail!(
                "image generation requires a CUDA device; '{}' resolved to a CPU device \
                 (CPU denoising is minutes-per-image and is not a supported serving target)",
                spec.model_id
            ),
        };

        let files = self.resolve_image_files(source_id).await?;
        let tokenizer = Tokenizer::from_file(&files.tokenizer)
            .map_err(|e| anyhow::anyhow!("load tokenizer for '{}': {e:#}", spec.model_id))?;

        // Optional in-situ DiT quantization (#204): `quant = "q8_0"`
        // halves the resident DiT (~12 -> ~6.4 GB), opening 12 GB
        // cards; the pipeline then runs f32 activations.
        let quant = spec
            .quant
            .as_deref()
            .map(super::image::parse_image_quant)
            .transpose()?;
        let handle = worker
            .load_image(
                files,
                spec.model_id.clone(),
                self.image_cfg.te_on_cpu(),
                self.image_cfg.te_resident_effective(),
                quant,
            )
            .await
            .map_err(|e| anyhow::anyhow!("worker load_image: {e:#}"))?;

        // Admission (#53) with the in-flight ceiling forced to 1: a
        // denoise loop saturates the device, so extra concurrency
        // belongs in the queue. Queue depth / wait / per-principal
        // knobs follow the operator's config.
        let admission_cfg = crate::config::AdmissionConfig {
            max_in_flight: 1,
            ..self.admission_cfg.clone()
        };

        let loaded = LoadedImageModel {
            model_id: spec.model_id.clone(),
            spec: spec.clone(),
            devices,
            tokenizer,
            worker,
            handle,
            poisoned: Arc::new(AtomicBool::new(false)),
            admission: crate::harness::admission::AdmissionController::new(&admission_cfg),
            inference_lock: Arc::new(tokio::sync::Mutex::new(())),
            max_dim: self.image_cfg.max_dim,
        };

        let mut models = self.models.write().await;
        models.insert(spec.model_id.clone(), LoadedHandle::Image(Arc::new(loaded)));
        tracing::info!(
            model = %spec.model_id,
            te_device = %self.image_cfg.te_device,
            te_resident = self.image_cfg.te_resident_effective(),
            max_dim = self.image_cfg.max_dim,
            "image pipeline loaded"
        );
        Ok(())
    }

    /// Load an ACE-Step music pipeline (#383): resolve the snapshot's
    /// components, build them on the device worker, and register the
    /// model with `capabilities: ["audio"]`.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables, unreachable_code))]
    async fn load_audio_model(
        &self,
        spec: &ModelSpec,
        files: super::audio::AudioFiles,
        limits: cortex_core::audio::AudioLimits,
    ) -> Result<()> {
        let devices = replica_devices(
            spec.replicas.as_ref().or(self.audio_cfg.replicas.as_ref()),
            spec.devices.as_deref(),
            cuda_device_count,
        )?;
        let device = Self::pick_device(&devices)?;
        if !matches!(device, Device::Cuda(_)) {
            // A song on the CPU takes many minutes and is not a serving
            // target.
            anyhow::bail!(
                "music generation requires a CUDA device; '{}' resolved to a CPU device",
                spec.model_id
            );
        }

        let has_planner =
            matches!(&files, super::audio::AudioFiles::AceStep(f) if f.planner.is_some());
        // A host may accept shorter songs than the model allows (#385), for
        // a card whose memory runs out first.
        let mut limits = limits;
        if let super::audio::AudioFiles::AceStep(_) = &files
            && let Some(max) = self.audio_cfg.max_duration_secs
        {
            anyhow::ensure!(
                max >= limits.min_duration,
                "[harness.candle.audio] max_duration_secs {max} is below the model's minimum {}",
                limits.min_duration
            );
            limits.max_duration = limits.max_duration.min(max);
            limits.default_duration = limits.default_duration.min(limits.max_duration);
        }
        // Every copy loads at once: each device has its own worker thread,
        // and on a rig the slow part is each card's own riser.
        let loads = devices.iter().map(|&d| {
            let files = files.clone();
            let model_id = spec.model_id.clone();
            async move {
                let worker = self.ensure_device_worker(d).await?;
                let handle = worker
                    .load_audio(files, model_id)
                    .await
                    .map_err(|e| anyhow::anyhow!("worker load_audio on device {d}: {e:#}"))?;
                anyhow::Ok(AudioReplica {
                    device: d,
                    worker,
                    handle,
                })
            }
        });
        let mut replicas = Vec::with_capacity(devices.len());
        let mut first_error = None;
        for (device, outcome) in devices.iter().zip(futures::future::join_all(loads).await) {
            match outcome {
                Ok(r) => replicas.push(r),
                // One bad card must not take the rig's other copies down
                // with it. The replica count on `/models` shows the loss.
                Err(e) => {
                    tracing::warn!(model = %spec.model_id, device, error = %e, "audio replica failed to load");
                    first_error.get_or_insert(e);
                }
            }
        }
        if replicas.is_empty() {
            return Err(first_error.unwrap_or_else(|| anyhow::anyhow!("no devices to load on")));
        }

        // Admission (#53) with one in-flight slot per replica: a render
        // saturates its device. cortex queues jobs ahead of this.
        let admission_cfg = crate::config::AdmissionConfig {
            max_in_flight: replicas.len(),
            ..self.admission_cfg.clone()
        };
        let loaded = LoadedAudioModel {
            model_id: spec.model_id.clone(),
            spec: spec.clone(),
            devices: replicas.iter().map(|r| r.device).collect(),
            pool: super::replica::ReplicaPool::new(replicas.len()),
            replicas,
            has_planner,
            limits,
            poisoned: Arc::new(AtomicBool::new(false)),
            admission: crate::harness::admission::AdmissionController::new(&admission_cfg),
        };
        let copies = loaded.replicas.len();
        let mut models = self.models.write().await;
        models.insert(spec.model_id.clone(), LoadedHandle::Audio(Arc::new(loaded)));
        tracing::info!(model = %spec.model_id, planner = has_planner, replicas = copies, "audio pipeline loaded");
        Ok(())
    }

    /// Resolve an ACE-Step snapshot into a local root, downloading through
    /// hf-hub as needed: every required component, plus the first planner
    /// LM the repo has.
    async fn resolve_audio_files(
        &self,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<super::audio::AceStepFiles> {
        let api = self.hf_api_for(&source_id.scheme)?;
        let repo = api.model(source_id.repo_path());
        let display_id = source_id.to_string();
        let mut first = None;
        for file in super::audio::required_files() {
            let path = repo
                .get(&file)
                .await
                .with_context(|| format!("fetch {file} from {display_id}"))?;
            if first.is_none() {
                first = Some((path, file));
            }
        }
        // hf-hub materialises a snapshot as a tree mirroring the repo, so
        // the root is the first file's path less its repo-relative part.
        let (path, rel) = first.context("ACE-Step needs at least one file")?;
        let mut root = path;
        for _ in rel.split('/') {
            root = root
                .parent()
                .context("snapshot path shorter than its repo path")?
                .to_path_buf();
        }
        // `[harness.candle.audio] planner` names one planner, or none;
        // unset tries them largest first.
        let named = self.audio_cfg.planner.as_deref();
        let candidates: Vec<&str> = match named {
            Some(n) if n.eq_ignore_ascii_case("none") => Vec::new(),
            Some(n) => vec![n],
            None => super::audio::PLANNER_DIRS.to_vec(),
        };
        let mut planner = None;
        // A name with a slash is a repo of its own (the 0.6B planner ships
        // as `ACE-Step/acestep-5Hz-lm-0.6B`, not in the main snapshot),
        // fetched through the same registry; the engine joins an absolute
        // path onto the root unchanged.
        if let Some(id) = named.filter(|n| n.contains('/')) {
            let planner_repo = api.model(id.to_string());
            let mut dir = None;
            for file in ["config.json", "model.safetensors", "tokenizer.json"] {
                let path = planner_repo
                    .get(file)
                    .await
                    .with_context(|| format!("fetch {file} from planner repo {id}"))?;
                dir = path.parent().map(|p| p.to_path_buf());
            }
            let dir = dir.context("planner repo resolved to no directory")?;
            planner = Some(dir.to_string_lossy().into_owned());
        }
        let candidates = if planner.is_some() {
            Vec::new()
        } else {
            candidates
        };
        for dir in candidates {
            let mut ok = true;
            for file in super::audio::planner_files(dir) {
                if let Err(e) = repo.get(&file).await {
                    tracing::info!(repo = %display_id, file, error = %format!("{e:#}"), "planner file unavailable");
                    ok = false;
                    break;
                }
            }
            if ok {
                planner = Some(dir.to_string());
                break;
            }
        }
        if let (Some(n), None) = (named, &planner)
            && !n.eq_ignore_ascii_case("none")
        {
            anyhow::bail!(
                "{display_id} has no planner '{n}' (named by [harness.candle.audio] planner)"
            );
        }
        let layout = super::audio::AceStepLayout::from_config(&self.audio_cfg)?;
        Ok(super::audio::AceStepFiles {
            root,
            planner,
            layout,
        })
    }

    /// Resolve a HeartMuLa LM repo (#393) and the two sibling repos it
    /// needs — the codec and the generation config — through the same
    /// registry, downloading as needed.
    async fn resolve_heartmula_files(
        &self,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<super::audio::HeartMuLaFiles> {
        let api = self.hf_api_for(&source_id.scheme)?;
        // Every file of a repo, fetched; returns the snapshot directory.
        async fn fetch_all(
            api: &hf_hub::api::tokio::Api,
            repo_path: String,
        ) -> Result<std::path::PathBuf> {
            let repo = api.model(repo_path.clone());
            let info = repo
                .info()
                .await
                .with_context(|| format!("list files of {repo_path}"))?;
            let mut dir = None;
            for s in info.siblings {
                let path = repo
                    .get(&s.rfilename)
                    .await
                    .with_context(|| format!("fetch {} from {repo_path}", s.rfilename))?;
                if s.rfilename == "config.json" || dir.is_none() && !s.rfilename.contains('/') {
                    dir = path.parent().map(|p| p.to_path_buf());
                }
            }
            dir.with_context(|| format!("{repo_path} has no top-level files"))
        }
        let lm_dir = fetch_all(&api, source_id.repo_path()).await?;
        let codec_dir = fetch_all(&api, super::audio::HEARTCODEC_REPO.to_string()).await?;
        let gen_repo = api.model(super::audio::HEARTMULA_GEN_REPO.to_string());
        let tokenizer = gen_repo.get("tokenizer.json").await.with_context(|| {
            format!(
                "fetch tokenizer.json from {}",
                super::audio::HEARTMULA_GEN_REPO
            )
        })?;
        let gen_config = gen_repo.get("gen_config.json").await.with_context(|| {
            format!(
                "fetch gen_config.json from {}",
                super::audio::HEARTMULA_GEN_REPO
            )
        })?;
        Ok(super::audio::HeartMuLaFiles {
            lm_dir,
            codec_dir,
            tokenizer,
            gen_config,
        })
    }

    /// Load a Laya decision model (#336): resolve the checkpoints' files,
    /// build them on the device worker (or the CPU), and register the
    /// model with `capabilities: ["decision"]`.
    ///
    /// The repo root is required. A released family also carries
    /// `multilingual/` and `typed-decisions/` beside it (#339); each one
    /// the repo has is loaded too, so the `/v1/systemone` handler can
    /// route non-English states to the multilingual checkpoint and honour
    /// a request that pins one. A repo without them (a single fine-tune)
    /// serves its root alone.
    async fn load_decision_model(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<()> {
        let devices = spec.devices.clone().unwrap_or_else(|| vec![0]);
        let device = Self::pick_device(&devices)?;
        #[cfg(feature = "cuda")]
        let worker = if matches!(device, Device::Cuda(_)) {
            Some(self.ensure_device_worker(devices[0]).await?)
        } else {
            None
        };
        // CPU build: always the CPU backend. Correct, but at hundreds of
        // milliseconds per question it is a fallback, not a serving tier.
        #[cfg(not(feature = "cuda"))]
        let worker = {
            let _ = &device;
            None
        };

        let files = self.resolve_decision_files(source_id, None).await?;
        let root = super::decision_model::DecisionCheckpoint::load(
            super::decision_model::ROOT_CHECKPOINT.to_string(),
            files,
            &spec.model_id,
            worker.clone(),
        )
        .await?;
        let dtype = root.dtype;
        let mut checkpoints = vec![root];
        for sub in super::decision::route::FAMILY
            .iter()
            .filter(|c| **c != super::decision_model::ROOT_CHECKPOINT)
        {
            let files = match self.resolve_decision_files(source_id, Some(sub)).await {
                Ok(files) => files,
                Err(e) => {
                    tracing::info!(
                        model = %spec.model_id,
                        checkpoint = sub,
                        error = %format!("{e:#}"),
                        "decision checkpoint not available; serving without it"
                    );
                    continue;
                }
            };
            checkpoints.push(
                super::decision_model::DecisionCheckpoint::load(
                    sub.to_string(),
                    files,
                    &spec.model_id,
                    worker.clone(),
                )
                .await?,
            );
        }
        let names: Vec<&str> = checkpoints.iter().map(|c| c.name.as_str()).collect();
        tracing::info!(model = %spec.model_id, checkpoints = ?names, "decision checkpoints loaded");

        let loaded = super::decision_model::LoadedDecisionModel {
            model_id: spec.model_id.clone(),
            spec: spec.clone(),
            devices,
            checkpoints,
            poisoned: Arc::new(AtomicBool::new(false)),
            admission: crate::harness::admission::AdmissionController::new(&self.admission_cfg),
        };
        let mut models = self.models.write().await;
        models.insert(
            spec.model_id.clone(),
            LoadedHandle::Decision(Arc::new(loaded)),
        );
        tracing::info!(model = %spec.model_id, dtype = ?dtype, "decision model loaded");
        Ok(())
    }

    /// Fetch one Laya checkpoint's files through hf-hub: the repo root
    /// for `subfolder = None`, else that subfolder. Only the files the
    /// checkpoint needs are fetched, not the whole repo.
    async fn resolve_decision_files(
        &self,
        source_id: &cortex_core::source::ModelSourceId,
        subfolder: Option<&str>,
    ) -> Result<super::decision_model::CheckpointFiles> {
        let api = self.hf_api_for(&source_id.scheme)?;
        let repo = api.model(source_id.repo_path());
        let display_id = source_id.to_string();
        let prefix = subfolder.map(|s| format!("{s}/")).unwrap_or_default();
        let mut fetched = Vec::new();
        for file in [
            "rl_agent_config.json",
            "encoder/config.json",
            "model.safetensors",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ] {
            let path = format!("{prefix}{file}");
            fetched.push(
                repo.get(&path)
                    .await
                    .with_context(|| format!("fetch {path} from {display_id}"))?,
            );
        }
        // hf-hub materialises a snapshot as a directory tree mirroring
        // the repo, so the checkpoint directory is where its config sits.
        let dir = fetched[0]
            .parent()
            .context("checkpoint config has no parent directory")?
            .to_path_buf();
        Ok(super::decision_model::CheckpointFiles {
            dir,
            tokenizer: fetched[3].clone(),
        })
    }

    /// Resolve a diffusers-layout Z-Image repo into local component
    /// paths, downloading through hf-hub as needed. Verifies the
    /// pipeline class before fetching multi-GB weight shards.
    async fn resolve_image_files(
        &self,
        source_id: &cortex_core::source::ModelSourceId,
    ) -> Result<super::image::ZImageFiles> {
        let api = self.hf_api_for(&source_id.scheme)?;
        let repo = api.model(source_id.repo_path());
        let display_id = source_id.to_string();

        let model_index_path = repo
            .get("model_index.json")
            .await
            .with_context(|| format!("fetch model_index.json from {display_id}"))?;
        let model_index =
            std::fs::read_to_string(&model_index_path).context("read model_index.json")?;
        if !super::image::is_supported_pipeline_class(&model_index) {
            anyhow::bail!(
                "'{display_id}' is a diffusers repo but not a supported pipeline;                  the image path currently serves ZImagePipeline (Z-Image family) only"
            );
        }

        let tokenizer = repo
            .get("tokenizer/tokenizer.json")
            .await
            .with_context(|| format!("fetch tokenizer/tokenizer.json from {display_id}"))?;
        let text_encoder_config = repo
            .get("text_encoder/config.json")
            .await
            .with_context(|| format!("fetch text_encoder/config.json from {display_id}"))?;
        let text_encoder_shards =
            Self::resolve_component_shards(&repo, "text_encoder", "model", &display_id).await?;
        let transformer_config = repo
            .get("transformer/config.json")
            .await
            .with_context(|| format!("fetch transformer/config.json from {display_id}"))?;
        let transformer_shards = Self::resolve_component_shards(
            &repo,
            "transformer",
            "diffusion_pytorch_model",
            &display_id,
        )
        .await?;
        let vae_config = repo
            .get("vae/config.json")
            .await
            .with_context(|| format!("fetch vae/config.json from {display_id}"))?;
        let vae_weights = repo
            .get("vae/diffusion_pytorch_model.safetensors")
            .await
            .with_context(|| format!("fetch vae weights from {display_id}"))?;

        Ok(super::image::ZImageFiles {
            tokenizer,
            text_encoder_config,
            text_encoder_shards,
            transformer_config,
            transformer_shards,
            vae_config,
            vae_weights,
        })
    }

    /// Fetch one diffusers component's safetensors: sharded via its
    /// `{stem}.safetensors.index.json` when present, single-file
    /// otherwise. Mirrors `resolve_dense_files`' index handling but
    /// scoped to a component subdirectory.
    async fn resolve_component_shards(
        repo: &hf_hub::api::tokio::ApiRepo,
        dir: &str,
        stem: &str,
        display_id: &str,
    ) -> Result<Vec<PathBuf>> {
        match repo
            .get(&format!("{dir}/{stem}.safetensors.index.json"))
            .await
        {
            Ok(index_path) => {
                let index_text = std::fs::read_to_string(&index_path)
                    .with_context(|| format!("read {dir} safetensors index"))?;
                let index: serde_json::Value = serde_json::from_str(&index_text)
                    .with_context(|| format!("parse {dir} safetensors index"))?;
                let weight_map = index
                    .get("weight_map")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| {
                        anyhow::anyhow!("{dir} safetensors index missing weight_map object")
                    })?;
                let unique: std::collections::BTreeSet<String> = weight_map
                    .values()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
                let mut paths = Vec::with_capacity(unique.len());
                for fname in unique {
                    let p = repo
                        .get(&format!("{dir}/{fname}"))
                        .await
                        .with_context(|| format!("fetch {dir}/{fname} from {display_id}"))?;
                    paths.push(p);
                }
                Ok(paths)
            }
            Err(_) => {
                let p = repo
                    .get(&format!("{dir}/{stem}.safetensors"))
                    .await
                    .with_context(|| format!("fetch {dir}/{stem}.safetensors from {display_id}"))?;
                Ok(vec![p])
            }
        }
    }

    /// The loaded decision model `model_id` (#336), for the
    /// `/v1/systemone` handler: it takes the admission permit, scores
    /// through [`super::decision_model::DecisionCheckpoint::decide`],
    /// and shapes the answers. A model of another kind is a
    /// `WrongModality`, as for images.
    pub async fn decision_model(
        &self,
        model_id: &str,
    ) -> Result<Arc<super::decision_model::LoadedDecisionModel>, InferenceError> {
        let handle = {
            let models = self.models.read().await;
            models.get(model_id).cloned()
        };
        match handle {
            Some(LoadedHandle::Decision(m)) => Ok(m),
            Some(_) => Err(InferenceError::WrongModality {
                model_id: model_id.to_string(),
            }),
            None => Err(InferenceError::ModelNotLoaded(model_id.to_string())),
        }
    }

    /// Answer one `/v1/systemone` request (#338): pick the served decision
    /// model and the checkpoint of it that answers, assemble the question
    /// sequences, score them in one forward pass, and shape the answers.
    ///
    /// The served model is `served` when the gateway routed the request
    /// (the `x-helexa-decision-model` header), else the model the body's
    /// `model` names if one is loaded, else the one decision model this
    /// node serves. The body's `model` is then read a second time, as the
    /// reference server reads it: as an optional pin to a checkpoint of
    /// the family (`multilingual`, `typed-decisions`, …).
    ///
    /// Questions are validated and tokenised before admission, so a
    /// malformed request never takes a slot.
    pub async fn systemone(
        &self,
        served: Option<&str>,
        request: cortex_core::decisions::SystemOneRequest,
        principal: Option<&str>,
    ) -> Result<cortex_core::decisions::SystemOneResponse, SystemOneError> {
        use super::decision::{self, route};

        let model = match served {
            Some(id) => self.decision_model(id).await?,
            None => {
                self.default_decision_model(request.model.as_deref())
                    .await?
            }
        };
        if model.poisoned.load(Ordering::Acquire) {
            return Err(InferenceError::Other(anyhow::anyhow!(
                "decision model '{}' is poisoned; unload and reload it",
                model.model_id
            ))
            .into());
        }

        let pin = route::resolve_pin(request.model.as_deref());
        let mut routing = route::route(&model.model_id, &request.state, &request.questions, pin);
        let checkpoint = match model.checkpoint(Some(&routing.model)) {
            Some(c) => c,
            None if pin.is_some() => {
                return Err(decision::DecisionRequestError::new(
                    404,
                    format!(
                        "checkpoint '{}' is not served by '{}' on this node",
                        routing.model, model.model_id
                    ),
                )
                .into());
            }
            // Routed (not pinned) to a checkpoint this repo does not
            // carry: answer with the default one, and say so.
            None => {
                let fallback = model.checkpoint(None).ok_or_else(|| {
                    InferenceError::Other(anyhow::anyhow!(
                        "decision model '{}' has no checkpoints",
                        model.model_id
                    ))
                })?;
                routing.reason = format!(
                    "{}; the {} checkpoint is not loaded, so {} answered",
                    routing.reason, routing.model, fallback.name
                );
                routing.model = fallback.name.clone();
                routing.repo = route::repo_of(&model.model_id, &fallback.name);
                fallback
            }
        };
        let lang = route::detected_language(&routing).map(str::to_string);

        let prepared = decision::prepare(
            &request.state,
            &request.questions,
            &checkpoint.calibration,
            &checkpoint.tokenizer,
            decision::Budget {
                max_len: request.max_len,
                head_max_len: request.head_max_len,
            },
        )?;

        let _permit = model.admission.enter(principal).await?;
        let outputs: Vec<decision::RowOutput> = if prepared.rows.is_empty() {
            Vec::new()
        } else {
            let batch = super::arch::laya::DecisionBatch {
                seqs: prepared
                    .rows
                    .iter()
                    .map(|r| super::arch::laya::DecisionSeq {
                        input_ids: r.input_ids.clone(),
                        markers: r.markers.clone(),
                        qtype: r.qtype as u8,
                    })
                    .collect(),
            };
            checkpoint
                .decide(batch)
                .await
                .map_err(|e| InferenceError::Other(anyhow::anyhow!("decision forward: {e:#}")))?
                .into_iter()
                .map(|row| decision::RowOutput {
                    act_probability: row.act.first().copied().unwrap_or(0.0),
                    logits: row.logits,
                })
                .collect()
        };
        let (answers, usage) = decision::shape(
            &prepared,
            &outputs,
            &checkpoint.calibration,
            lang.as_deref(),
        );
        Ok(decision::shape::response(answers, usage, Some(routing)))
    }

    /// Register an already-built decision model, bypassing the hub fetch
    /// `load_model` does — for tests that serve local checkpoints.
    #[cfg(test)]
    pub(crate) async fn register_decision_model(
        &self,
        model: super::decision_model::LoadedDecisionModel,
    ) {
        self.models.write().await.insert(
            model.model_id.clone(),
            LoadedHandle::Decision(Arc::new(model)),
        );
    }

    /// The decision model to serve a request no gateway routed: the one
    /// `requested` names if it is loaded, else the only (first) loaded
    /// decision model.
    async fn default_decision_model(
        &self,
        requested: Option<&str>,
    ) -> Result<Arc<super::decision_model::LoadedDecisionModel>, InferenceError> {
        let models = self.models.read().await;
        if let Some(id) = requested
            && let Some(handle) = models.get(id)
        {
            return match handle {
                LoadedHandle::Decision(m) => Ok(Arc::clone(m)),
                _ => Err(InferenceError::WrongModality {
                    model_id: id.to_string(),
                }),
            };
        }
        let mut decision: Vec<&Arc<super::decision_model::LoadedDecisionModel>> = models
            .values()
            .filter_map(|h| match h {
                LoadedHandle::Decision(m) => Some(m),
                _ => None,
            })
            .collect();
        decision.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        decision
            .first()
            .map(|m| Arc::clone(m))
            .ok_or_else(|| InferenceError::ModelNotLoaded("no decision model is loaded".into()))
    }

    /// Render one audio generation (#382). The cortex job manager sends one
    /// of these per job and waits for the whole render; the reply is the
    /// FLAC bytes plus the result metadata cortex records on the job.
    ///
    /// Validated against the model's limits before admission; the render
    /// itself is one device-worker job. A request without a seed gets a
    /// random one, reported back so the song can be reproduced.
    pub async fn audio_generation(
        &self,
        request: &cortex_core::audio::AudioGenerationRequest,
        principal: Option<&str>,
    ) -> Result<(Vec<u8>, cortex_core::audio::NeuronAudioResult), InferenceError> {
        let handle = {
            let models = self.models.read().await;
            models.get(&request.model).cloned()
        };
        let audio = match handle {
            Some(LoadedHandle::Audio(m)) => m,
            Some(_) => {
                return Err(InferenceError::WrongModality {
                    model_id: request.model.clone(),
                });
            }
            None => return Err(InferenceError::ModelNotLoaded(request.model.clone())),
        };
        if audio.poisoned.load(Ordering::Acquire) {
            return Err(InferenceError::Other(anyhow::anyhow!(
                "audio model '{}' is poisoned; unload and reload it",
                request.model
            )));
        }

        // Validate before admission so a malformed request never takes a
        // queue slot.
        request
            .validate_limits(&audio.limits)
            .map_err(|detail| InferenceError::InvalidAudioParams { detail })?;
        // `auto` (or nothing) follows the vendor default: plan the song
        // when the model has a planner. The port matches upstream's trace
        // (#384).
        let planner = match request.planner.as_deref() {
            Some("on") if !audio.has_planner => {
                return Err(InferenceError::InvalidAudioParams {
                    detail: "this model has no song planner; use planner=off or auto".into(),
                });
            }
            Some("off") => false,
            _ => audio.has_planner,
        };
        // A random seed small enough to type back in, so any render can be
        // reproduced from what the job reports.
        let seed = request.seed.unwrap_or_else(|| {
            use std::hash::BuildHasher;
            std::collections::hash_map::RandomState::new().hash_one(unix_subsec_nanos())
                & 0x7fff_ffff
        });
        let params = super::audio::AudioGenParams {
            prompt: request.prompt.clone(),
            lyrics: if request.is_instrumental() {
                String::new()
            } else {
                request.lyrics.clone().unwrap_or_default()
            },
            duration_secs: request.duration.unwrap_or(audio.limits.default_duration),
            seed,
            steps: request.steps.map(|s| s as usize),
            guidance_scale: request.guidance_scale,
            planner,
            temperature: request.temperature,
            language: request.language.clone(),
            top_k: request.top_k.map(|k| k as usize),
        };

        let _permit = audio.admission.enter(principal).await?;
        // Admission lets in no more renders than there are copies, so one
        // is idle here unless a device has failed.
        let Some(lease) = audio.pool.checkout().await else {
            audio.poisoned.store(true, Ordering::Release);
            return Err(InferenceError::Other(anyhow::anyhow!(
                "every replica of audio model '{}' has failed; unload and reload it",
                request.model
            )));
        };
        let replica = &audio.replicas[lease.index()];
        let outcome = replica.worker.generate_audio(replica.handle, params).await;
        if replica.worker.is_poisoned() {
            // The device is gone for good: stop handing this copy work,
            // or it becomes the fastest way to fail a request.
            tracing::error!(model = %request.model, device = replica.device, "audio replica's device failed; retiring it");
            lease.mark_failed();
            if audio.pool.healthy_count() == 0 {
                audio.poisoned.store(true, Ordering::Release);
            }
        }
        drop(lease);
        let result = outcome
            .map_err(|e| InferenceError::Other(anyhow::anyhow!("audio generation: {e:#}")))?;

        let duration = result.duration_secs();
        let sample_rate = result.sample_rate;
        let timing = result.timing;
        let flac = tokio::task::spawn_blocking(move || {
            super::audio::encode_flac_pcm16(&result.left, &result.right, result.sample_rate)
        })
        .await
        .map_err(|e| InferenceError::Other(anyhow::anyhow!("flac encode task: {e:#}")))?
        .map_err(InferenceError::Other)?;
        Ok((
            flac,
            cortex_core::audio::NeuronAudioResult {
                duration,
                sample_rate,
                channels: 2,
                seed,
                usage: cortex_core::audio::AudioUsage {
                    helexa_audio_units: duration,
                    helexa_timing: Some(timing),
                },
            },
        ))
    }

    /// Run one text-to-image generation (#198). This is the internal
    /// path the `/v1/images/generations` handler (#200) fronts;
    /// admission, validation, tokenization, and PNG encoding happen
    /// here so the HTTP layer stays an envelope translator.
    pub async fn image_generation(
        &self,
        request: ImageGenerationRequest,
        principal: Option<&str>,
    ) -> Result<ImageGenerationOutput, InferenceError> {
        let handle = {
            let models = self.models.read().await;
            models.get(&request.model).cloned()
        };
        let img = match handle {
            Some(LoadedHandle::Image(m)) => m,
            Some(_) => {
                return Err(InferenceError::WrongModality {
                    model_id: request.model.clone(),
                });
            }
            None => return Err(InferenceError::ModelNotLoaded(request.model.clone())),
        };
        if img.poisoned.load(Ordering::Acquire) {
            return Err(InferenceError::Other(anyhow::anyhow!(
                "image model '{}' is poisoned; unload and reload it",
                request.model
            )));
        }

        // Validate BEFORE admission so malformed requests never occupy
        // a queue slot (and an oversized one never reaches the device).
        super::image::validate_dims(request.width, request.height, img.max_dim).map_err(|e| {
            InferenceError::InvalidImageParams {
                detail: format!("{e:#}"),
            }
        })?;
        super::image::validate_steps(request.steps).map_err(|e| {
            InferenceError::InvalidImageParams {
                detail: format!("{e:#}"),
            }
        })?;
        if request.prompt.trim().is_empty() {
            return Err(InferenceError::InvalidImageParams {
                detail: "prompt must be non-empty".into(),
            });
        }

        let _permit = img.admission.enter(principal).await?;
        let _guard = img.inference_lock.lock().await;

        let tokens = img
            .tokenizer
            .encode(super::image::format_prompt(&request.prompt).as_str(), true)
            .map_err(|e| InferenceError::Other(anyhow::anyhow!("tokenize prompt: {e:#}")))?
            .get_ids()
            .to_vec();
        let negative_tokens = match &request.negative_prompt {
            Some(neg) if !neg.is_empty() => Some(
                img.tokenizer
                    .encode(super::image::format_prompt(neg).as_str(), true)
                    .map_err(|e| {
                        InferenceError::Other(anyhow::anyhow!("tokenize negative prompt: {e:#}"))
                    })?
                    .get_ids()
                    .to_vec(),
            ),
            _ => None,
        };

        let params = super::image::ImageGenParams {
            tokens,
            negative_tokens,
            width: request.width,
            height: request.height,
            steps: request.steps,
            guidance_scale: request.guidance_scale,
            seed: request.seed,
        };
        let result = img
            .worker
            .generate_image(img.handle, params, img.max_dim)
            .await
            .map_err(|e| InferenceError::Other(anyhow::anyhow!("image generation: {e:#}")))?;

        let timing = result.timing;
        let (width, height) = (result.width, result.height);
        // PNG encode is pure CPU (~tens of ms at 1024²) — keep it off
        // the async runtime's hot path.
        let png = tokio::task::spawn_blocking(move || {
            super::image::encode_png(&result.rgb, result.width, result.height)
        })
        .await
        .map_err(|e| InferenceError::Other(anyhow::anyhow!("png encode task: {e:#}")))?
        .map_err(InferenceError::Other)?;

        let image_units = super::image::megapixel_steps(width, height, timing.steps, timing.cfg);
        Ok(ImageGenerationOutput {
            png,
            width,
            height,
            timing,
            image_units,
        })
    }

    /// Tensor-parallel load. Resolves dense safetensors via hf-hub the
    /// same way the single-GPU dense path does, spins up a TP worker
    /// pool sized to `tp_size`, runs the NCCL handshake, then has
    /// every rank load its shard of the model.
    ///
    /// `spec.devices` carries the per-rank CUDA device indices (one
    /// entry per rank, in rank order); defaults to `0..tp_size`.
    #[cfg(feature = "cuda")]
    async fn load_tp(
        &self,
        spec: &ModelSpec,
        source_id: &cortex_core::source::ModelSourceId,
        tp_size: u32,
    ) -> Result<()> {
        use std::sync::Arc as StdArc;
        use tokio::sync::Mutex as TMutex;

        // Default per-rank device assignment: 0, 1, ..., tp_size - 1.
        let devices = spec
            .devices
            .clone()
            .unwrap_or_else(|| (0..tp_size).collect());
        if devices.len() as u32 != tp_size {
            anyhow::bail!(
                "tensor_parallel={tp_size} requires {tp_size} entries in devices, got {}",
                devices.len()
            );
        }
        // `quant` on the TP path now means in-situ quantization (ISQ):
        // load safetensors, quantize the per-rank shard to the named
        // GgmlDType at load time. The worker's parse_quant_string
        // accepts the same names (q5k, q8_0, etc.) as the single-GPU
        // path. GGUF-source-file models still aren't TP-loadable, but
        // resolve_dense_files only looks for safetensors so that path
        // errors out cleanly later if no safetensors are present.

        // 1. Resolve config + tokenizer + safetensors via hf-hub.
        let (config_path, tokenizer_path, safetensors_paths) =
            self.resolve_dense_files(spec, source_id).await?;
        let config_json = std::fs::read_to_string(&config_path).context("read config.json")?;
        // Reject unsupported architectures *before* spawning the worker
        // pool and fanning out NCCL — otherwise we'd burn the pool
        // lifecycle on a load that's guaranteed to fail at deserialise
        // time inside every rank.
        check_dense_config_supported(&config_json, &spec.model_id)?;
        // The TP path knows how to ship and reconstruct a Qwen3 dense
        // shard (`tp_qwen3.rs`). Other architectures may pass the
        // single-GPU `check_dense_config_supported` check above but
        // have no TP-aware module — bail with a clear marker pointing
        // at the file the implementer needs to add. This keeps an
        // operator who sets `tensor_parallel=2` on a Llama model from
        // silently routing through `pool.load_dense_shard` (which
        // assumes Qwen3 config shape on the worker side) and producing
        // a confusing config-parse failure inside every rank.
        check_tp_arch_supported(&config_json, &spec.model_id)?;

        // 2. Spawn the worker pool. Rank 0 stays in-process; ranks
        //    1..tp_size are subprocesses, one per device after the
        //    leader's own. The leader's device worker thread is
        //    spawned (or reused) here and passed into the pool so
        //    `init_nccl`, the load, every TP forward, and KV-cache
        //    clears all dispatch from the same OS thread.
        let exe = std::env::current_exe().context("resolve current_exe for worker spawn")?;
        let leader_worker = self.ensure_device_worker(devices[0]).await?;
        let mut pool =
            super::tp::WorkerPool::spawn(&exe, tp_size, &devices, leader_worker.clone()).await?;

        // 3. NCCL handshake across all ranks.
        let leader_device_idx = devices[0];
        pool.init_nccl(leader_device_idx).await?;

        // 4. Pick the leader's candle Device (same index as init_nccl).
        let leader_device = candle_core::Device::new_cuda(leader_device_idx as usize)
            .context("Device::new_cuda for TP leader")?;

        // 5. Load this rank's shard on every rank. After Phase 3
        //    `load_dense_shard` transfers the freshly-built
        //    `TpLeaderModel` into the device worker's TP slab and
        //    returns the resulting handle.
        let leader_handle = pool
            .load_dense_shard(
                &spec.model_id,
                &config_json,
                &safetensors_paths,
                &leader_device,
                candle_core::DType::BF16,
                spec.quant.clone(),
            )
            .await?;

        // 6. Tokenizer (same as single-GPU path).
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer: {e:#}"))?;
        // Reasoning + tool-call marker probes — identical to the
        // single-GPU path. See LoadedModel's matching fields for
        // the why.
        let reasoning_tokens = detect_reasoning_token_pair(|s| tokenizer.token_to_id(s));
        if let Some(ref pair) = reasoning_tokens {
            tracing::info!(
                model = %spec.model_id,
                open = %pair.open_text,
                close = %pair.close_text,
                "TP load: reasoning markers detected"
            );
        }
        let tool_call_tokens = detect_tool_call_token_pair(|s| tokenizer.token_to_id(s));
        if let Some(ref pair) = tool_call_tokens {
            tracing::info!(
                model = %spec.model_id,
                open = %pair.open_text,
                close = %pair.close_text,
                "TP load: tool-call markers detected"
            );
        }
        let chat_template = super::chat_template::load_chat_template_alongside(&tokenizer_path);
        if chat_template.is_some() {
            tracing::info!(
                model = %spec.model_id,
                "TP load: chat_template loaded from tokenizer_config.json"
            );
        }

        // Vision metadata from the same config.json the shards loaded
        // from. The TP model builder (Stage 1) materialises a replicated
        // vision tower on every rank when `vision_config` is present, so
        // `has_vision` here is consistent with what each rank loaded.
        let vision_meta = VisionMeta::from_config_path(&config_path);
        if vision_meta.has_vision {
            tracing::info!(
                model = %spec.model_id,
                image_token_id = ?vision_meta.image_token_id,
                image_grid_factor = ?vision_meta.image_grid_factor,
                "TP load: vision tower present, advertising vision capability"
            );
        }

        // Same source as the single-GPU path (#272/#283): the model's own
        // generation_config.json, read from the snapshot dir, with the
        // operator override overlaid.
        let generation_defaults =
            super::sampling::ModelGenerationDefaults::load_from_dir(&model_dir(&tokenizer_path))
                .with_operator_override(&spec.model_id, spec.sampling.as_ref());
        // Which effort rungs this model actually accepts (#290), asked
        // of the template rather than assumed. Empty when it has no
        // effort control, which is the pre-#290 behaviour.
        let reasoning_efforts = chat_template
            .as_deref()
            .map(|t| super::reasoning_effort::probe(t, &spec.model_id))
            .transpose()
            .unwrap_or_default()
            .unwrap_or_default();
        // Stamp the A/B arm in the journal at load, so a session
        // reviewed later can be attributed to the value it ran under
        // without reconstructing deploy history.
        tracing::info!(
            model = %spec.model_id,
            preserve_thinking = ?spec.preserve_thinking,
            "reasoning replay: preserve_thinking for this load (None = the template's own default)"
        );
        let tp_loaded = StdArc::new(TpLoadedModel {
            model_id: spec.model_id.clone(),
            generation_defaults,
            reasoning_efforts,
            preserve_thinking: spec.preserve_thinking,
            tokenizer,
            devices: devices.clone(),
            pool: StdArc::new(TMutex::new(pool)),
            admission: super::admission::AdmissionController::new(&self.admission_for(spec)),
            leader_handle,
            leader_device: leader_device.clone(),
            poisoned: AtomicBool::new(false),
            // Same `leader_worker` we passed into the pool above —
            // single `Arc` shared between WorkerPool and
            // TpLoadedModel so they reference the same thread.
            worker: leader_worker,
            reasoning_tokens,
            tool_call_tokens,
            chat_template,
            has_vision: vision_meta.has_vision,
            image_token_id: vision_meta.image_token_id,
            image_grid_factor: vision_meta.image_grid_factor,
            spec: spec.clone(),
            // Snapshot capability re-derived from `config.json`
            // rather than asked of the loaded shard. Correct today —
            // `TP_SUPPORTED_MODEL_TYPES` is exactly these two — but it
            // is the same shape as the bug `DenseLoad` fixed on the
            // single-GPU path, so whoever adds an arch here (#319)
            // must add it in both places or lose batched decode
            // silently.
            prefix_cache: self.new_prefix_cache(matches!(
                config_model_type(&config_path).as_deref(),
                Some(super::arch::qwen3_5::MODEL_TYPE)
                    | Some(super::arch::qwen3_5::MODEL_TYPE_NEXT)
            )),
            // Context-limit physics (#67): per-rank KV cost sharded across
            // the TP world. `None` for non-qwen3_5 dense archs.
            context_profile: super::context_limit::profile_from_qwen3_5_config(
                &config_path,
                tp_size,
            ),
            prefill_rate: super::context_limit::PrefillRateEma::new(),
            derived_input_cap: AtomicUsize::new(0),
            last_free_mb: AtomicU64::new(0),
            next_snapshot_id: std::sync::atomic::AtomicU64::new(1),
            engine: std::sync::OnceLock::new(),
        });
        // Batched decode engine (#98): spawned when the operator raised
        // max_in_flight above 1 on a snapshot-capable TP model. The
        // engine holds only a Weak — an idle engine never keeps an
        // unloaded model alive.
        let effective_max_in_flight = self.admission_for(spec).max_in_flight;
        if tp_loaded.prefix_cache.is_some()
            && effective_max_in_flight > 1
            && super::engine::batching_enabled()
        {
            tracing::info!(
                model = %spec.model_id,
                max_slots = effective_max_in_flight,
                "batched decode engine enabled for TP model (#98)"
            );
            let handle = super::engine::EngineHandle::spawn(super::engine::EngineConfig {
                model_id: spec.model_id.clone(),
                tokenizer: tp_loaded.tokenizer.clone(),
                reasoning_tokens: tp_loaded.reasoning_tokens.clone(),
                tool_call_tokens: tp_loaded.tool_call_tokens.clone(),
                max_slots: effective_max_in_flight,
                backend: super::engine::BackendConfig::Tp {
                    tp: StdArc::downgrade(&tp_loaded),
                },
            });
            let _ = tp_loaded.engine.set(handle);
        }
        if tp_loaded.prefix_cache.is_some() {
            tracing::info!(
                model = %spec.model_id,
                budget_mb = self.prefix_cache_cfg.budget_mb,
                max_entries = self.prefix_cache_cfg.max_entries,
                "prefix cache enabled for this TP model"
            );
        }

        // Seed the control-plane VRAM cache (#53) — tightest free across
        // ranks, while the workers are idle post-load — so `/models` never
        // fans a query out to the inference-busy TP workers.
        let free_mb = tp_loaded.query_vram_tightest_free_mb().await;
        if free_mb > 0 {
            tp_loaded.last_free_mb.store(free_mb, Ordering::Release);
            // Tightest-free across ranks is the binding constraint, so the
            // budget is per-card and every rank stays within it (#257).
            let budget = kv_budget_mb(
                free_mb,
                &self.context_limit_cfg,
                prefix_cache_reserved_mb(&self.prefix_cache_cfg),
            );
            tp_loaded.admission.set_kv_budget_mb(budget);
            tracing::info!(
                model = %spec.model_id,
                free_at_load_mb = free_mb,
                kv_budget_mb = budget,
                "admission: KV budget published (TP, tightest rank)"
            );
        }

        let mut models = self.models.write().await;
        models.insert(spec.model_id.clone(), LoadedHandle::Tp(tp_loaded));
        tracing::info!(
            model = %spec.model_id,
            tp_size,
            ?devices,
            "TP model loaded"
        );
        Ok(())
    }

    /// Streaming counterpart to `chat_completion_tp`. Same per-step
    /// orchestration (clear cache, prefill, sample, decode loop) but
    /// emits one `ChatCompletionChunk` per token over an mpsc channel
    /// so the handler can write an SSE stream.
    ///
    /// Unlike the single-GPU streaming path (which runs the candle
    /// forward inside `spawn_blocking` and uses `blocking_send`), the
    /// TP loop is itself async — every `pool.generate_step` awaits the
    /// leader's spawn_blocking forward plus every worker's recv_only.
    /// So we `tokio::spawn` the orchestration task and use plain
    /// `Sender::send`.
    #[cfg(feature = "cuda")]
    async fn inference_tp_stream(
        &self,
        tp: Arc<TpLoadedModel>,
        request: ChatCompletionRequest,
        principal: Option<String>,
        wire: WireSurface,
    ) -> Result<InferenceStream, InferenceError> {
        if tp.poisoned.load(Ordering::Acquire) {
            return Err(self.trigger_recovery(&request.model).await);
        }

        // Reject image requests against a non-vision TP model before
        // opening the SSE stream. Vision-capable TP loads fall through
        // to the image-aware prefill in the orchestration task below.
        if request_has_images(&request) && !tp.has_vision {
            tracing::warn!(
                "TP chat_completion (stream): rejecting image request, model has no vision tower"
            );
            return Err(InferenceError::VisionUnsupported {
                model_id: request.model.clone(),
            });
        }

        let prompt = build_prompt_for_request(
            tp.chat_template.as_deref(),
            &request,
            &tp.reasoning_efforts,
            tp.preserve_thinking,
        )?;
        let encoding = tp
            .tokenizer
            .encode(prompt.as_str(), true)
            .map_err(|e| InferenceError::Other(anyhow::anyhow!("tokenize: {e:#}")))?;
        let mut prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();

        // TP-vision (streaming): same detection + pad expansion as the
        // non-streaming path. The resulting `vision_route` moves into
        // the orchestration task, which runs a single-shot image prefill
        // when present. Returning early here keeps a rejected request
        // from opening the SSE stream.
        let vision_route: Option<(Vec<String>, u32)> = if request_has_images(&request) {
            if !tp.has_vision {
                return Err(InferenceError::VisionUnsupported {
                    model_id: request.model.clone(),
                });
            }
            let image_token_id =
                tp.image_token_id
                    .ok_or_else(|| InferenceError::VisionUnsupported {
                        model_id: request.model.clone(),
                    })?;
            let factor = tp
                .image_grid_factor
                .ok_or_else(|| InferenceError::VisionUnsupported {
                    model_id: request.model.clone(),
                })?;
            let data_uris = extract_image_data_uris(&request);
            if data_uris.is_empty() {
                return Err(InferenceError::Other(anyhow::anyhow!(
                    "request has image content but extractor produced zero data URIs"
                )));
            }
            // Per-image LM token count from each image's resized grid (#14).
            // Decode header + smart_resize only; the workers re-derive the
            // same dims when they preprocess for the replicated tower.
            let profile = super::preprocess::PreprocessProfile::qwen3_6();
            let per_image_counts: Vec<usize> = data_uris
                .iter()
                .enumerate()
                .map(|(i, uri)| {
                    let (h, w) =
                        super::preprocess::resized_dims_for_uri(uri, &profile).map_err(|e| {
                            InferenceError::Other(anyhow::anyhow!("resized_dims image #{i}: {e:#}"))
                        })?;
                    Ok::<usize, InferenceError>((h as usize / factor) * (w as usize / factor))
                })
                .collect::<Result<Vec<_>, _>>()?;
            prompt_tokens =
                expand_image_pad_tokens(&prompt_tokens, image_token_id, &per_image_counts)
                    .map_err(InferenceError::Other)?;
            Some((data_uris, image_token_id))
        } else {
            None
        };

        let prompt_len = prompt_tokens.len();

        // Resolve sampling once: request → the model's
        // generation_config.json → built-in fallback (#272).
        let sampling = super::sampling::SamplingParams::resolve(
            &requested_sampling(&request),
            &tp.generation_defaults,
            unix_subsec_nanos(),
        );
        // The output budget the request declared, under either
        // spelling (#254), and the fallback when it declares none.
        // One value drives generation, KV pricing and admission — they
        // disagreed before, and the gate priced a budget nobody asked
        // for (#278).
        //
        // Resolved before the governor because the governor's budget is
        // now carved out of it.
        let requested_output = request.effective_max_tokens().map(|t| t as usize);
        let cfg_output_reserve = self.context_limit_cfg.output_reserve_tokens;
        let max_new = requested_output.unwrap_or(cfg_output_reserve);

        // Bound the think block so some of the caller's budget survives
        // for the answer (#223). Resolved into a local because the
        // batched-engine path below needs the same value — the two must
        // not diverge, or a request bounds differently depending on
        // whether it was batched.
        let reasoning_budget =
            requested_reasoning_budget(&request, &self.reasoning_budget_cfg, max_new);
        let mut governor = super::reasoning_budget::ReasoningGovernor::new(
            reasoning_budget,
            tp.reasoning_tokens
                .as_ref()
                .map(|p| (p.open_id, p.close_id)),
            prompt_opens_reasoning(&prompt_tokens, tp.reasoning_tokens.as_ref()),
        );

        let eos_id = tp
            .tokenizer
            .token_to_id("<|im_end|>")
            .or_else(|| tp.tokenizer.token_to_id("<|endoftext|>"));

        let model_id = request.model.clone();
        let id = format!("chatcmpl-{:x}", unix_subsec_nanos());
        let created = unix_now_secs();
        let tokenizer = tp.tokenizer.clone();
        let reasoning_tokens = tp.reasoning_tokens.clone();
        let tool_call_tokens = tp.tool_call_tokens.clone();
        // The spawned orchestration task below consumes both `id`
        // and `model_id` (tracing, pool lookups, NCCL ops use them
        // heavily). The wire projector at the bottom of this fn
        // also needs them to stamp request metadata onto every
        // chunk. Clone here so each side owns its copy.
        let projector_id = id.clone();
        let projector_model_id = model_id.clone();

        // Bounded channel — back-pressures the producer when
        // downstream consumption (wire projector → SSE writer) is
        // slow.
        let (tx, event_rx) = mpsc::channel::<InferenceEvent>(32);

        // Start event first, before kicking off the heavy work — if
        // the receiver is gone by now there's no point starting
        // inference. The wire projector materialises this as the
        // OpenAI `delta: {role: "assistant"}` chunk.
        tx.send(InferenceEvent::Start)
            .await
            .map_err(|_| InferenceError::Other(anyhow::anyhow!("client disconnected")))?;

        // The orchestration task. Holds the pool lock for the lifetime
        // of this inference; concurrent requests against the same TP
        // model serialise behind it.
        //
        // Tagged with the same req_id span as the non-streaming path,
        // and with the surface the request actually arrived on. Both
        // matter: neuron translates `/v1/responses` into a chat request
        // at the door, so without `wire` every line here reads as
        // though the caller used `/v1/chat/completions`. The value
        // matches what cortex logs via `log_inbound`, so the two
        // journals join on it.
        let req_id = new_req_id();
        let span = tracing::info_span!(
            "tp_chat_stream",
            req_id = %req_id,
            model = %model_id,
            wire = wire.as_str()
        );
        let req_start = std::time::Instant::now();
        let (vram_free_mb, vram_total_mb) = tp.query_vram().await;
        tracing::info!(
            parent: &span,
            prompt_len,
            max_new,
            temperature = sampling.temperature,
            top_p = ?sampling.top_p,
            top_k = ?sampling.top_k,
            seed = sampling.seed,
            ?eos_id,
            vram_free_mb,
            vram_total_mb,
            "TP chat_completion (stream): starting"
        );

        validate_request(
            prompt_len,
            vram_free_mb,
            tp.effective_prompt_cap(),
            tp.context_profile.as_ref(),
            &self.context_limit_cfg,
        )?;
        if vision_route.is_some() {
            validate_vision_prefill(prompt_len, vram_free_mb)?;
        }

        // Admission control (#53): refuse before opening the stream; the
        // permit moves into the orchestration task and is held for its life.
        let admit = tp
            .admission
            .enter_with_kv(
                principal.as_deref(),
                kv_reservation_mb(
                    prompt_len,
                    requested_output,
                    tp.context_profile.as_ref(),
                    &self.context_limit_cfg,
                ),
            )
            .await
            .map_err(InferenceError::from)?;

        let tool_schemas = build_tool_schemas(&request);
        // Batched decode engine (#98): text streams multiplex through
        // the per-model engine instead of serializing on the pool
        // mutex per request. Vision requests keep the direct path and
        // serialize against the engine via the pool lock it holds
        // while active.
        if vision_route.is_none()
            && let Some(engine) = tp.engine.get()
        {
            engine
                .submit(super::engine::EngineRequest {
                    prompt_tokens,
                    max_new,
                    sampling: sampling.clone(),
                    // The engine builds its own per-slot governor from
                    // this, since slots in a batch differ (#223).
                    reasoning_budget,
                    eos_id,
                    tool_schemas,
                    tx,
                    admit,
                    span,
                })
                .await
                .map_err(InferenceError::Other)?;
            let reasoning_markers = tp.reasoning_tokens.clone();
            return Ok(InferenceStream {
                events: event_rx,
                id: projector_id,
                created,
                model_id: projector_model_id,
                reasoning_markers,
            });
        }
        let tp_for_task = Arc::clone(&tp);
        tokio::spawn(
            async move {
                let _admit = admit;
                let mut failure: Option<String> = None;
                let mut pool = match acquire_pool_lock(&tp_for_task.pool, &model_id).await {
                    Ok(p) => p,
                    Err(e) => {
                        failure = Some(e.to_string());
                        return;
                    }
                };
                let leader_handle = tp_for_task.leader_handle;

                let mut all_tokens: Vec<u32> = Vec::new();
                // Incremental detokenizer. See the equivalent in
                // `stream_inference_via_worker` for the why: the old
                // "full decode + byte-slice delta" pattern panicked on
                // UTF-8 mid-codepoint boundaries when BPE byte-fallback
                // split a multi-byte char across tokens.
                let mut decode_stream = tokenizer.decode_stream(true);
                let mut finish_reason = FinishReason::Length;
                // Reasoning + tool-call state machines — same as
                // the single-GPU path. The TP path needs its own
                // copies because the spawn closure owns them. Start in
                // reasoning mode when the prompt itself opens a <think>
                // block (Qwen3.6 injects it into the generation prompt).
                let mut in_reasoning =
                    prompt_opens_reasoning(&prompt_tokens, reasoning_tokens.as_ref());
                // Sub-count of completion tokens generated while inside
                // the reasoning span. Surfaced as `reasoning_tokens` on
                // the terminal Finish event (#64).
                let mut reasoning_token_count: u32 = 0;
                let mut in_tool_call = false;
                let mut tool_call_buf = String::new();
                let mut tool_call_idx: usize = 0;
                // Set when a `<tool_call>` block parses into a structured
                // call — promotes the terminal finish_reason to ToolCalls
                // so Anthropic clients see stop_reason: tool_use.
                let mut emitted_tool_call = false;
                // Prefill/decode split timers (#85). Declared outside 'work
                // so the terminal Finish — built after the block exits — can
                // read them; populated at the prefill→decode boundary inside.
                let mut prefill_ms_measured: u32 = 0;
                let mut decode_start: Option<std::time::Instant> = None;
                let mut phase_forward = std::time::Duration::ZERO;
                let mut phase_sample = std::time::Duration::ZERO;
                let mut phase_emit = std::time::Duration::ZERO;

                // Hoisted out of `'work` so the completion path below
                // can report it (#269) — the reuse count is decided
                // inside the block but consumed after it.
                let mut reused_for_task: u32 = 0;
                'work: {
                    // Prefix-cache decision (#11): vision requests
                    // clear as before; text requests restore the
                    // longest matching snapshot on every rank.
                    let reused = if vision_route.is_some() {
                        match pool.clear_kv_cache(&model_id, leader_handle).await {
                            Ok(()) => 0,
                            Err(e) => {
                                failure = Some(format!("clear_kv_cache: {e:#}"));
                                break 'work;
                            }
                        }
                    } else {
                        match restore_or_clear_tp(&mut pool, &tp_for_task, &prompt_tokens).await {
                            Ok(reused) => reused,
                            Err(e) => {
                                failure = Some(format!("restore_or_clear: {e:#}"));
                                break 'work;
                            }
                        }
                    };
                    reused_for_task = reused as u32;

                    let mut logits_processor = {
                        Sampler::from_sampling(sampling.seed, sampling.to_sampling())
                    };

                    // Chunked prefill — see `chunked_prefill_tp`. Each
                    // chunk fans out to every rank with a growing
                    // offset; only the final chunk's logits are kept
                    // for the first sample.
                    // Vision requests do a chunked image prefill (encode
                    // once, splice per chunk); text requests chunk it the
                    // same way. `vision_route` was moved into this task
                    // from the synchronous setup above.
                    // Time the whole prefill phase. Recorded as
                    // total-prompt-tokens / elapsed (#67), so the
                    // self-measured rate captures prefix-cache savings:
                    // when most of the prompt is restored from a snapshot
                    // (#11), elapsed drops but the prompt is still large,
                    // so the effective rate — and the throughput ceiling
                    // it feeds — rises toward the VRAM ceiling.
                    let prefill_start = std::time::Instant::now();
                    let prefill_result = match &vision_route {
                        Some((data_uris, image_token_id)) => {
                            pool.generate_step_with_images(
                                &model_id,
                                leader_handle,
                                prompt_tokens.clone(),
                                0,
                                *image_token_id,
                                data_uris.clone(),
                                prefill_chunk_tokens(),
                            )
                            .await
                        }
                        None => {
                            // Two-stage prefill around the
                            // retokenization-stable snapshot boundary
                            // — see `run_inference_via_worker`.
                            let cut = if tp_for_task.prefix_cache.is_some() {
                                stable_snapshot_cut(
                                    &prompt_tokens,
                                    tokenizer.token_to_id("<|im_start|>"),
                                )
                                .filter(|&c| c > reused)
                            } else {
                                None
                            };
                            match cut {
                                Some(c) => {
                                    match chunked_prefill_tp(
                                        &mut pool,
                                        &model_id,
                                        leader_handle,
                                        &prompt_tokens[..c],
                                        reused,
                                    )
                                    .await
                                    {
                                        Ok(_) => {
                                            store_prefix_snapshot_tp(
                                                &mut pool,
                                                &tp_for_task,
                                                prompt_tokens[..c].to_vec(),
                                            )
                                            .await;
                                            chunked_prefill_tp(
                                                &mut pool,
                                                &model_id,
                                                leader_handle,
                                                &prompt_tokens,
                                                c,
                                            )
                                            .await
                                        }
                                        Err(e) => Err(e),
                                    }
                                }
                                None => {
                                    chunked_prefill_tp(
                                        &mut pool,
                                        &model_id,
                                        leader_handle,
                                        &prompt_tokens,
                                        reused,
                                    )
                                    .await
                                }
                            }
                        }
                    };
                    let logits_vec = match prefill_result {
                        Ok(l) => l,
                        Err(e) => {
                            failure = Some(format!("prefill: {e:#}"));
                            break 'work;
                        }
                    };
                    let prefill_elapsed = prefill_start.elapsed();
                    prefill_ms_measured = prefill_elapsed.as_millis() as u32;
                    tp_for_task
                        .prefill_rate
                        .record(prompt_len, prefill_elapsed);
                    let (post_prefill_vram_free_mb, _) = tp_for_task.query_vram().await;
                    tracing::info!(
                        model = %model_id,
                        prompt_len,
                        prefill_ms = prefill_elapsed.as_millis(),
                        vram_free_mb = post_prefill_vram_free_mb,
                        "TP chat_completion (stream): prefill complete"
                    );
                    let logits = match cpu_logits(logits_vec) {
                        Ok(t) => t,
                        Err(e) => {
                            failure = Some(format!("prefill build cpu logits: {e:#}"));
                            break 'work;
                        }
                    };
                    let mut next_token =
                        match sample_with_penalty(&logits, &all_tokens, &mut logits_processor, &sampling, governor.as_mut()) {
                            Ok(t) => t,
                            Err(e) => {
                                let health = logits_health(&logits);
                                tracing::warn!(
                                    model = %model_id,
                                    ?health,
                                    "TP chat_completion (stream): prefill sample failed; logits unhealthy"
                                );
                                failure = Some(format!("prefill sample: {e:#}"));
                                break 'work;
                            }
                        };
                    // Decode-phase timer for the Finish prefill/decode split (#85).
                    decode_start = Some(std::time::Instant::now());
                    // Phase split (see `PhaseTiming`). Instrumented here
                    // as well as on the single-GPU path so a healthy
                    // model is a control for a slow one: both archs share
                    // this loop, this sampler and a 248,320 vocabulary,
                    // so a phase that is cheap here and expensive there
                    // is a property of the arch, not of the loop.

                    if Some(next_token) == eos_id {
                        finish_reason = FinishReason::Stop;
                    } else {
                        all_tokens.push(next_token);
                        match handle_tool_call_marker(
                            next_token,
                            tool_call_tokens.as_ref(),
                            &mut in_tool_call,
                            &mut tool_call_buf,
                        ) {
                            ToolCallMarker::Enter => {}
                            ToolCallMarker::Exit { buffer } => {
                                let idx = tool_call_idx;
                                tool_call_idx += 1;
                                match parse_tool_call_body(&buffer, idx, &tool_schemas) {
                                    Some((id, name, arguments)) => {
                                        emitted_tool_call = true;
                                        if tx
                                            .send(InferenceEvent::ToolCall {
                                                index: idx,
                                                id,
                                                name,
                                                arguments,
                                            })
                                            .await
                                            .is_err()
                                        {
                                            break 'work;
                                        }
                                    }
                                    None => {
                                        let open = tool_call_tokens
                                            .as_ref()
                                            .map(|p| p.open_text.as_str())
                                            .unwrap_or("<tool_call>");
                                        let close = tool_call_tokens
                                            .as_ref()
                                            .map(|p| p.close_text.as_str())
                                            .unwrap_or("</tool_call>");
                                        let raw = format!("{open}{buffer}{close}");
                                        if !emit_delta(&raw, &tx, in_reasoning).await {
                                            break 'work;
                                        }
                                    }
                                }
                            }
                            ToolCallMarker::None => {
                                if in_tool_call {
                                    match decode_stream.step(next_token) {
                                        Ok(Some(s)) => tool_call_buf.push_str(&s),
                                        Ok(None) => {}
                                        Err(e) => tracing::warn!(
                                            model = %model_id,
                                            error = %e,
                                            "TP stream: decode_stream step failed (in tool_call)"
                                        ),
                                    }
                                } else if handle_reasoning_marker(
                                    next_token,
                                    reasoning_tokens.as_ref(),
                                    &mut in_reasoning,
                                ) {
                                    // marker — nothing to emit
                                } else {
                                    if in_reasoning {
                                        reasoning_token_count += 1;
                                    }
                                    match decode_stream.step(next_token) {
                                        Ok(Some(delta)) => {
                                            if !emit_delta(&delta, &tx, in_reasoning).await {
                                                break 'work;
                                            }
                                        }
                                        Ok(None) => {}
                                        Err(e) => tracing::warn!(
                                            model = %model_id,
                                            error = %e,
                                            "TP stream: decode_stream step failed"
                                        ),
                                    }
                                }
                            }
                        }

                        for index in 0..max_new.saturating_sub(1) {
                            let t_forward = std::time::Instant::now();
                            let logits_vec = match pool
                                .generate_step(
                                    &model_id,
                                    leader_handle,
                                    vec![next_token],
                                    prompt_len + index,
                                )
                                .await
                            {
                                Ok(l) => l,
                                Err(e) => {
                                    failure = Some(format!("decode step {index}: {e:#}"));
                                    break 'work;
                                }
                            };
                            phase_forward += t_forward.elapsed();
                            let t_sample = std::time::Instant::now();
                            let logits = match cpu_logits(logits_vec) {
                                Ok(t) => t,
                                Err(e) => {
                                    failure =
                                        Some(format!("decode build cpu logits {index}: {e:#}"));
                                    break 'work;
                                }
                            };
                            next_token = match sample_with_penalty(
                                &logits,
                                &all_tokens,
                                &mut logits_processor,
                                &sampling,
                                governor.as_mut(),
                            ) {
                                Ok(t) => t,
                                Err(e) => {
                                    let health = logits_health(&logits);
                                    tracing::warn!(
                                        model = %model_id,
                                        step = index,
                                        ?health,
                                        "TP chat_completion (stream): decode sample failed; logits unhealthy"
                                    );
                                    failure = Some(format!("decode sample {index}: {e:#}"));
                                    break 'work;
                                }
                            };
                            phase_sample += t_sample.elapsed();
                            // NB: this per-step VRAM query is a second
                            // channel round-trip per token. It is charged
                            // to neither phase, so it lands in the
                            // residual between the three and `decode_ms`.
                            // Always await the query (even when the
                            // trace! is filtered out by RUST_LOG): the
                            // channel hop is ~tens of µs, comparable to
                            // the previous in-line bind+query cost, and
                            // making the call conditional adds complexity
                            // for negligible win. Revisit if it shows up
                            // in a hot-path profile.
                            let step_vram_free_mb = tp_for_task.query_vram().await.0;
                            tracing::trace!(
                                model = %model_id,
                                step = index,
                                next_token,
                                vram_free_mb = step_vram_free_mb,
                                "TP chat_completion (stream): decode step"
                            );
                            if Some(next_token) == eos_id {
                                finish_reason = FinishReason::Stop;
                                break;
                            }
                            let t_emit = std::time::Instant::now();
                            all_tokens.push(next_token);
                            match handle_tool_call_marker(
                                next_token,
                                tool_call_tokens.as_ref(),
                                &mut in_tool_call,
                                &mut tool_call_buf,
                            ) {
                                ToolCallMarker::Enter => continue,
                                ToolCallMarker::Exit { buffer } => {
                                    let idx = tool_call_idx;
                                    tool_call_idx += 1;
                                    match parse_tool_call_body(&buffer, idx, &tool_schemas) {
                                        Some((id, name, arguments)) => {
                                            emitted_tool_call = true;
                                            if tx
                                                .send(InferenceEvent::ToolCall {
                                                    index: idx,
                                                    id,
                                                    name,
                                                    arguments,
                                                })
                                                .await
                                                .is_err()
                                            {
                                                break 'work;
                                            }
                                        }
                                        None => {
                                            let open = tool_call_tokens
                                                .as_ref()
                                                .map(|p| p.open_text.as_str())
                                                .unwrap_or("<tool_call>");
                                            let close = tool_call_tokens
                                                .as_ref()
                                                .map(|p| p.close_text.as_str())
                                                .unwrap_or("</tool_call>");
                                            let raw = format!("{open}{buffer}{close}");
                                            if !emit_delta(&raw, &tx, in_reasoning).await {
                                                break 'work;
                                            }
                                        }
                                    }
                                    continue;
                                }
                                ToolCallMarker::None => {}
                            }
                            if in_tool_call {
                                match decode_stream.step(next_token) {
                                    Ok(Some(s)) => tool_call_buf.push_str(&s),
                                    Ok(None) => {}
                                    Err(e) => tracing::warn!(
                                        model = %model_id,
                                        error = %e,
                                        "TP stream: decode_stream step failed (in tool_call)"
                                    ),
                                }
                                continue;
                            }
                            if handle_reasoning_marker(
                                next_token,
                                reasoning_tokens.as_ref(),
                                &mut in_reasoning,
                            ) {
                                continue;
                            }
                            if in_reasoning {
                                reasoning_token_count += 1;
                            }
                            match decode_stream.step(next_token) {
                                Ok(Some(delta)) => {
                                    if !emit_delta(&delta, &tx, in_reasoning).await {
                                        break 'work;
                                    }
                                }
                                Ok(None) => {}
                                Err(e) => tracing::warn!(
                                    model = %model_id,
                                    error = %e,
                                    "TP stream: decode_stream step failed"
                                ),
                            }
                            phase_emit += t_emit.elapsed();
                        }
                    }
                }

                // One terminal line per request, success or failure. The
                // success branch was previously implicit (the SSE final
                // chunk went out and the spawned task just ended); now
                // there's always a log line for the operator.
                if let Some(err) = &failure {
                    if is_device_fault(err) {
                        tp_for_task.poisoned.store(true, Ordering::Release);
                        tracing::error!(
                            error = %err,
                            completion_tokens = all_tokens.len(),
                            total_ms = req_start.elapsed().as_millis(),
                            "TP chat_completion (stream): failed with device fault, model marked poisoned"
                        );
                    } else {
                        tracing::error!(
                            error = %err,
                            completion_tokens = all_tokens.len(),
                            total_ms = req_start.elapsed().as_millis(),
                            "TP chat_completion (stream): failed (non-device fault); model NOT marked poisoned"
                        );
                    }
                } else {
                    tracing::info!(
                        prompt_tokens = prompt_len,
                        completion_tokens = all_tokens.len(),
                        finish_reason = finish_reason.as_openai_str(),
                        total_ms = req_start.elapsed().as_millis(),
                        "TP chat_completion (stream): done"
                    );
                }

                // Finish event — only on the success path. On
                // failure we drop the channel so the client sees the
                // SSE stream end abruptly (matches the pre-refactor
                // behaviour when the failed-path early-returned
                // without a final chunk).
                if emitted_tool_call && finish_reason == FinishReason::Stop {
                    finish_reason = FinishReason::ToolCalls;
                }
                if failure.is_none() {
                    // Fold decode throughput into the model tracker (#137).
                    if let Some(d) = decode_start {
                        tp_for_task
                            .prefill_rate
                            .record_decode(all_tokens.len(), d.elapsed());
                    }
                    // Close the journal trail (#268) — the serialized
                    // streaming path, like the engine one, previously
                    // ended without saying how. Mirrors the field set
                    // the non-streaming `chat_completion: done` emits.
                    tracing::info!(
                        prompt_tokens = prompt_len,
                        completion_tokens = all_tokens.len(),
                        reasoning_tokens = reasoning_token_count,
                        cached_tokens = reused_for_task,
                        finish_reason = ?finish_reason,
                        prefill_ms = prefill_ms_measured,
                        decode_ms = decode_start
                            .map(|d| d.elapsed().as_millis() as u32)
                            .unwrap_or(0),
                        forward_ms = phase_forward.as_millis(),
                        sample_ms = phase_sample.as_millis(),
                        emit_ms = phase_emit.as_millis(),
                        "chat_completion (stream): done"
                    );
                    crate::metrics::record_finish(
                        &model_id,
                        prefill_ms_measured,
                        decode_start
                            .map(|d| d.elapsed().as_millis() as u32)
                            .unwrap_or(0),
                        all_tokens.len() as u32,
                        Some((
                            phase_forward.as_millis() as u32,
                            phase_sample.as_millis() as u32,
                            phase_emit.as_millis() as u32,
                        )),
                    );
                    let _ = tx
                        .send(InferenceEvent::Finish {
                            reason: finish_reason,
                            prompt_tokens: prompt_len as u32,
                            completion_tokens: all_tokens.len() as u32,
                            reasoning_tokens: reasoning_token_count,
                            cached_tokens: reused_for_task,
                            timing: Some(FinishTiming {
                                prefill_ms: prefill_ms_measured,
                                decode_ms: decode_start
                                    .map(|d| d.elapsed().as_millis() as u32)
                                    .unwrap_or(0),
                                prefill_tokens: prompt_len as u32,
                                phases: Some(PhaseTiming {
                                    forward_ms: phase_forward.as_millis() as u32,
                                    sample_ms: phase_sample.as_millis() as u32,
                                    emit_ms: phase_emit.as_millis() as u32,
                                }),
                            }),
                        })
                        .await;
                }
            }
            .instrument(span),
        );

        // Hand the raw event channel back to the public entry
        // points; they pick the wire projection. Uses the clones
        // we stashed before the spawn — the originals were moved
        // into the orchestration task above.
        let reasoning_markers = tp.reasoning_tokens.clone();
        Ok(InferenceStream {
            events: event_rx,
            id: projector_id,
            created,
            model_id: projector_model_id,
            reasoning_markers,
        })
    }
}

/// Send `delta` as an [`InferenceEvent::TextDelta`]. Returns `false`
/// if the receiver has hung up — the caller should bail. Empty
/// deltas (the DecodeStream is buffering an incomplete UTF-8
/// sequence) are a no-op return-true so the caller can treat "no
/// delta yet" and "tx still live" uniformly.
///
/// Wire-format-specific metadata (chunk id, created, model_id)
/// stays out of this function — the wire projector in
/// [`crate::wire::openai_chat`] stamps it onto every chunk
/// downstream.
pub(crate) async fn emit_delta(
    delta: &str,
    tx: &mpsc::Sender<InferenceEvent>,
    in_reasoning: bool,
) -> bool {
    if delta.is_empty() {
        return true;
    }
    let event = if in_reasoning {
        InferenceEvent::ReasoningDelta(delta.into())
    } else {
        InferenceEvent::TextDelta(delta.into())
    };
    tx.send(event).await.is_ok()
}

/// Sync counterpart of [`emit_delta`] for the CPU path's
/// `spawn_blocking` closure. Same shape, `blocking_send` instead of
/// `send`. Kept as a separate fn so the async / blocking-send choice
/// is local to one place per path.
fn emit_delta_blocking(delta: &str, tx: &mpsc::Sender<InferenceEvent>, in_reasoning: bool) -> bool {
    if delta.is_empty() {
        return true;
    }
    let event = if in_reasoning {
        InferenceEvent::ReasoningDelta(delta.into())
    } else {
        InferenceEvent::TextDelta(delta.into())
    };
    tx.blocking_send(event).is_ok()
}

/// If `next_token` is one of the loaded model's reasoning markers,
/// flip `in_reasoning` and return `true` to tell the caller to
/// skip detokenisation + emission for this token. The markers
/// themselves never appear in the streamed output — they exist
/// purely to transition state.
///
/// `pair = None` short-circuits to `false` (no reasoning markers
/// configured for this model → pass-through).
pub(crate) fn handle_reasoning_marker(
    next_token: u32,
    pair: Option<&ReasoningTokenPair>,
    in_reasoning: &mut bool,
) -> bool {
    let Some(pair) = pair else { return false };
    if next_token == pair.open_id {
        *in_reasoning = true;
        return true;
    }
    if next_token == pair.close_id {
        *in_reasoning = false;
        return true;
    }
    false
}

/// Whether a rendered prompt leaves the model *inside* an open
/// reasoning block. Some chat templates (Qwen3.6) inject the opening
/// `<think>` into the generation prompt, so generation begins
/// mid-thought and the open marker is never *sampled* — leaving
/// `in_reasoning` false would stream the model's thinking out as
/// visible text. Replaying the prompt's reasoning markers and starting
/// the loop in whatever state the prompt ends in fixes that without
/// disabling thinking. `None` pair (non-reasoning model) → false.
pub(crate) fn prompt_opens_reasoning(
    prompt_tokens: &[u32],
    pair: Option<&ReasoningTokenPair>,
) -> bool {
    let Some(pair) = pair else { return false };
    let mut open = false;
    for &t in prompt_tokens {
        if t == pair.open_id {
            open = true;
        } else if t == pair.close_id {
            open = false;
        }
    }
    open
}

/// Outcome of checking a sampled token against the model's
/// tool-call markers.
pub(crate) enum ToolCallMarker {
    /// Not a tool-call marker — caller proceeds with the normal
    /// detokenize-and-emit path.
    None,
    /// `<tool_call>` token — caller starts buffering subsequent
    /// detokenized text into the tool-call buffer instead of
    /// emitting it. The token itself produces no output.
    Enter,
    /// `</tool_call>` token — caller takes ownership of the
    /// buffered JSON, parses it, and emits either a structured
    /// `InferenceEvent::ToolCall` or (on parse failure) the
    /// original `<tool_call>{buf}</tool_call>` as text. The
    /// returned buffer is `std::mem::take`-d out of the inner
    /// state.
    Exit { buffer: String },
}

pub(crate) fn handle_tool_call_marker(
    next_token: u32,
    pair: Option<&ToolCallTokenPair>,
    in_tool_call: &mut bool,
    buffer: &mut String,
) -> ToolCallMarker {
    let Some(pair) = pair else {
        return ToolCallMarker::None;
    };
    if next_token == pair.open_id {
        *in_tool_call = true;
        buffer.clear();
        return ToolCallMarker::Enter;
    }
    if next_token == pair.close_id {
        *in_tool_call = false;
        return ToolCallMarker::Exit {
            buffer: std::mem::take(buffer),
        };
    }
    ToolCallMarker::None
}

/// Parse a `<tool_call>{json}</tool_call>` body into the fields the
/// `InferenceEvent::ToolCall` variant carries. Returns `None` when
/// the body isn't valid JSON or doesn't carry a `name`. The caller
/// falls back to passing the original text through on `None` so
/// downstream consumers (helexa-acp's existing `ToolCallParser`,
/// which has its own repair passes) can take another swing.
///
/// Generates a fresh `call_<hex>` id per parsed call; the model
/// itself doesn't include ids in the wire convention we model.
/// Per-request tool parameter types, keyed by function name then
/// parameter name (the JSON-schema `type` string, e.g. `"string"`,
/// `"integer"`). Built from the request's OpenAI-shape `tools` array so
/// the Qwen-XML tool-call parser can coerce each `<parameter>` string
/// to its declared JSON type. An empty map (no tools, or untyped
/// params) makes the parser fall back to value-sniffing.
pub(crate) type ToolSchemas =
    std::collections::HashMap<String, std::collections::HashMap<String, String>>;

/// Extract [`ToolSchemas`] from a request's `tools` (OpenAI shape:
/// `{type:"function", function:{name, parameters:{properties:{p:{type}}}}}`).
/// cortex normalises Anthropic tools into exactly this shape before the
/// request reaches neuron, so one extractor covers both client APIs.
fn build_tool_schemas(request: &ChatCompletionRequest) -> ToolSchemas {
    let mut schemas = ToolSchemas::new();
    let Some(tools) = request.extra.get("tools").and_then(|t| t.as_array()) else {
        return schemas;
    };
    for tool in tools {
        // Tolerate both the wrapped (`{function:{…}}`) and bare shapes.
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        let mut params = std::collections::HashMap::new();
        if let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (pname, pschema) in props {
                if let Some(ty) = pschema.get("type").and_then(|t| t.as_str()) {
                    params.insert(pname.clone(), ty.to_string());
                }
            }
        }
        schemas.insert(name.to_string(), params);
    }
    schemas
}

/// Parse a buffered `<tool_call>…</tool_call>` body into
/// `(id, name, arguments_json)`. Two on-the-wire forms are accepted:
///
/// 1. **JSON** (Qwen3-Instruct / Hermes): `{"name":…,"arguments":{…}}`.
/// 2. **Qwen-XML** (Qwen3-Coder / Qwen3.6):
///    `<function=NAME><parameter=KEY>VALUE</parameter>…</function>`,
///    with each VALUE coerced to its declared JSON type from `schemas`.
///
/// Returns `None` only when neither form yields a usable name, so the
/// caller can re-emit the raw block as text instead of swallowing it.
pub(crate) fn parse_tool_call_body(
    body: &str,
    index: usize,
    schemas: &ToolSchemas,
) -> Option<(String, String, String)> {
    let trimmed = body.trim();
    // Form 1: a JSON object with a `name`.
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(name) = value.get("name").and_then(|n| n.as_str())
    {
        let arguments = value
            .get("arguments")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "{}".into());
        let id = format!("call_{:x}_{}", unix_subsec_nanos(), index);
        return Some((id, name.to_string(), arguments));
    }
    // Form 2: Qwen-XML.
    parse_qwen_xml_tool_call(trimmed, index, schemas)
}

/// Parse the Qwen-XML tool-call body form. See [`parse_tool_call_body`].
fn parse_qwen_xml_tool_call(
    body: &str,
    index: usize,
    schemas: &ToolSchemas,
) -> Option<(String, String, String)> {
    // `<function=NAME>` — name runs to the closing `>` or end of line.
    //
    // Falls back to a recovery for a malformation seen in production
    // (2026-08-29): the model tagged the function itself as a parameter,
    // emitting `<tool_call><parameter=web_search><parameter=query>…`
    // with no `<function=` at all. Strict parsing returned None, so the
    // whole block fell through into `content` and the user's answer was
    // a screenful of raw markup.
    //
    // The recovery is deliberately narrow: a leading `<parameter=X>` is
    // only promoted when X is a tool this request actually offered. That
    // is what keeps it from inventing function names out of ordinary
    // parameters — an unknown name still returns None, and the caller
    // still owes the user something better than markup.
    let (name, after_fn, skip_param) = match body.split_once("<function=") {
        Some((_, after)) => {
            let n = after.split(['>', '\n']).next()?.trim().to_string();
            (n, after, None)
        }
        None => {
            let after = body.split_once("<parameter=").map(|(_, a)| a)?;
            let n = after.split(['>', '\n']).next()?.trim().to_string();
            if !schemas.contains_key(&n) {
                return None;
            }
            (n.clone(), after, Some(n))
        }
    };
    if name.is_empty() {
        return None;
    }
    let param_types = schemas.get(&name);

    // `<parameter=KEY>VALUE</parameter>`, repeated. Walk a cursor
    // forward so multiple parameters each get parsed exactly once.
    // `find` (not `split`) so `seg` keeps the *full* remainder — a
    // `split("<parameter=")` would truncate it at the next parameter
    // and only the first would ever parse.
    let mut args = serde_json::Map::new();
    let mut rest = after_fn;
    while let Some(pos) = rest.find("<parameter=") {
        let seg = &rest[pos + "<parameter=".len()..];
        let key = seg
            .split(['>', '\n'])
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        let after_gt = seg.split_once('>').map(|(_, after)| after).unwrap_or("");
        let value_raw = after_gt.split("</parameter>").next().unwrap_or("").trim();
        // Skip the pseudo-parameter that was actually the function name.
        if !key.is_empty() && Some(&key) != skip_param.as_ref() {
            let declared = param_types.and_then(|m| m.get(&key)).map(String::as_str);
            args.insert(key, coerce_param_value(value_raw, declared));
        }
        match after_gt.split_once("</parameter>") {
            Some((_, tail)) => rest = tail,
            None => break,
        }
    }

    let arguments = serde_json::Value::Object(args).to_string();
    let id = format!("call_{:x}_{}", unix_subsec_nanos(), index);
    Some((id, name, arguments))
}

/// Coerce a raw Qwen-XML parameter string to a JSON value using the
/// declared schema type. Unknown/absent type → sniff (JSON-parse, else
/// string). A coercion that fails for the declared type falls back to a
/// string so a mistyped schema never drops the argument.
fn coerce_param_value(raw: &str, declared: Option<&str>) -> serde_json::Value {
    use serde_json::Value;
    let sniff = || serde_json::from_str::<Value>(raw).ok();
    let as_string = || Value::String(raw.to_string());
    match declared {
        Some("string") => as_string(),
        Some("integer") | Some("number") => {
            sniff().filter(Value::is_number).unwrap_or_else(as_string)
        }
        Some("boolean") => match raw.trim() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => as_string(),
        },
        Some("object") | Some("array") => sniff().unwrap_or_else(as_string),
        // No declared type (untyped schema / model invented a param):
        // best-effort sniff, then string.
        _ => sniff().unwrap_or_else(as_string),
    }
}

/// One text-to-image generation request on the internal path (#198).
/// The `/v1/images/generations` envelope (#200) maps onto this.
#[derive(Debug, Clone)]
pub struct ImageGenerationRequest {
    pub model: String,
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub guidance_scale: f64,
    pub seed: Option<u64>,
}

/// Result of one generation: encoded PNG plus the phase timing and the
/// metered work in megapixel-steps (#202).
pub struct ImageGenerationOutput {
    pub png: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub timing: super::image::ImageGenTiming,
    pub image_units: f64,
}

/// Errors returned by `CandleHarness::chat_completion`. The
/// `ModelNotLoaded`, `PromptTooLong`, and `InsufficientVram` variants
/// let the HTTP handler map cleanly to 404 / 400 / 503 without
/// string-matching on anyhow messages.
#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    #[error("model '{0}' not loaded on this neuron")]
    ModelNotLoaded(String),
    /// The daemon is draining (#256). Distinct from ordinary overload:
    /// retrying this node now is pointless, but it will be back.
    #[error("neuron is shutting down; retry shortly")]
    ShuttingDown,
    #[error("prompt has {prompt_len} tokens but max is {max}")]
    PromptTooLong { prompt_len: usize, max: usize },
    #[error(
        "insufficient free VRAM for prefill: {free_mb} MiB free, need at least {required_mb} MiB"
    )]
    InsufficientVram { free_mb: u64, required_mb: u64 },
    /// The prompt's KV reservation exceeds this model's *entire* KV budget
    /// (#257). Unlike [`InsufficientVram`](Self::InsufficientVram) this is
    /// not backpressure: an empty node would refuse it too, so retrying is
    /// pointless and the caller must shorten the prompt.
    #[error(
        "prompt needs {required_mb} MiB of KV cache but this model's entire budget is {budget_mb} MiB"
    )]
    PromptTooLongForVram { required_mb: u64, budget_mb: u64 },
    /// Request carried `image_url` content but the loaded model has
    /// no vision tower. Stage B6 — replaces the silent-drop pattern
    /// from issue #3 with an explicit 400 + `vision_unsupported`
    /// error body that clients (litellm, agent0, …) can act on.
    #[error(
        "model '{model_id}' does not support image input; \
         load a vision-capable model (e.g. Qwen/Qwen3.6-27B) or \
         remove the image_url content parts from the request"
    )]
    VisionUnsupported { model_id: String },
    /// A chat/completions request reached an image-generation model, or
    /// an images request reached a text model (#198). Maps to 422 —
    /// the request is well-formed but addressed to the wrong modality.
    #[error(
        "model '{model_id}' does not serve this endpoint's modality; \
         use /v1/images/generations for image models and the chat/\
         completions endpoints for text models"
    )]
    WrongModality { model_id: String },
    /// Malformed image-generation parameters (#200): misaligned or
    /// over-ceiling dimensions, out-of-range step count, empty prompt.
    /// Maps to 400 — client error, not server fault.
    #[error("invalid image generation parameters: {detail}")]
    InvalidImageParams { detail: String },
    /// Audio generation parameters the model cannot serve (#383): a
    /// duration out of range, lyrics for a model that does not sing.
    #[error("invalid audio generation parameters: {detail}")]
    InvalidAudioParams { detail: String },
    /// The loaded model's chat template could not render the request
    /// (e.g. a message / tool-call structure it rejects). Returned only
    /// when the request carried tools — silently degrading to a
    /// tool-less prompt breaks tool calling invisibly, which is the
    /// failure mode that hid several client-compat bugs. Maps to 422.
    #[error("chat template could not render this request: {detail}")]
    TemplateRenderFailed { detail: String },
    /// Admission control (#53) refused on load: the model's bounded queue is
    /// full or the wait elapsed. Maps to `503 rate_limit_exceeded` +
    /// `Retry-After` — a fast, retryable "busy" signal, not a stall.
    #[error("model is busy; retry after {retry_after_secs}s")]
    Overloaded { retry_after_secs: u64 },
    /// Per-principal fair-share cap (#54) exceeded: this principal already
    /// has its max requests in flight/queued. Maps to `429
    /// rate_limit_exceeded` + `Retry-After`; a well-behaved client self-paces.
    #[error("per-principal in-flight limit reached; retry after {retry_after_secs}s")]
    PerPrincipalLimit { retry_after_secs: u64 },
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// Why a `/v1/systemone` request was not answered (#338): a request the
/// reference server would also reject (its status and `detail` text), or
/// a serving failure shared with the other endpoints.
#[derive(Debug)]
pub enum SystemOneError {
    Request(super::decision::DecisionRequestError),
    Inference(InferenceError),
}

impl From<super::decision::DecisionRequestError> for SystemOneError {
    fn from(e: super::decision::DecisionRequestError) -> Self {
        SystemOneError::Request(e)
    }
}

impl From<InferenceError> for SystemOneError {
    fn from(e: InferenceError) -> Self {
        SystemOneError::Inference(e)
    }
}

impl From<super::admission::AdmissionRejection> for SystemOneError {
    fn from(e: super::admission::AdmissionRejection) -> Self {
        SystemOneError::Inference(e.into())
    }
}

impl From<super::admission::AdmissionRejection> for InferenceError {
    fn from(rejection: super::admission::AdmissionRejection) -> Self {
        use super::admission::AdmissionRejection;
        match rejection {
            AdmissionRejection::QueueFull { retry_after_secs }
            | AdmissionRejection::Timeout { retry_after_secs }
            // No leftover capacity for an anonymous caller (#262). Reported
            // as ordinary backpressure: it is server-side load, transient,
            // and retryable. The caller is told to come back later, not
            // that it should have authenticated — that would be a policy
            // hint the daemon isn't in a position to give, since the same
            // request may well be admitted a second later.
            | AdmissionRejection::AnonYield { retry_after_secs } => {
                InferenceError::Overloaded { retry_after_secs }
            }
            AdmissionRejection::PrincipalCap { retry_after_secs } => {
                InferenceError::PerPrincipalLimit { retry_after_secs }
            }
            // The KV budget never freed in time. Transient like any other
            // load rejection, but reported as `InsufficientVram` so the
            // body carries the MiB that explain it (#257).
            AdmissionRejection::KvTimeout {
                required_mb,
                budget_mb,
                ..
            } => InferenceError::InsufficientVram {
                free_mb: budget_mb,
                required_mb,
            },
            // Waiting can never admit this prompt on this node, so it is a
            // client-side length error rather than backpressure.
            AdmissionRejection::KvUnservable {
                required_mb,
                budget_mb,
            } => InferenceError::PromptTooLongForVram {
                required_mb,
                budget_mb,
            },
        }
    }
}

/// Build the model's prompt from a [`ChatCompletionRequest`].
///
/// Prefers the model's own `chat_template` when one was loaded
/// from `tokenizer_config.json` at startup and the
/// `NEURON_USE_CHAT_TEMPLATE` kill switch isn't tripped. The
/// request's `chat_template_kwargs` (e.g.
/// `{"enable_thinking": false}` on Qwen3) and `tools` array flow
/// into the template's Jinja context so model-specific behaviour
/// like reasoning-suppression-at-generation works.
///
/// Falls back to [`format_qwen3_prompt`] (the legacy hardcoded
/// ChatML glue) on any of:
///
/// - no `chat_template` loaded for this model (older quantised
///   variants, fallback-only models)
/// - the env kill switch is set to a falsy value
/// - the template rendered to an error (caller can flip the env
///   var to force fallback while debugging the template)
///
/// Failures are logged at `warn` so an operator running with
/// `RUST_LOG=neuron=debug` sees which path each request took.
/// Resolve the request's reasoning effort onto a rung the model accepts
/// and set it as a `chat_template_kwargs.reasoning_effort` (#290).
///
/// Precedence, most specific first:
///
/// 1. an explicit `chat_template_kwargs.reasoning_effort` from the
///    caller — they reached for the model-native control, so it passes
///    through untouched even if we would have mapped it elsewhere;
/// 2. `reasoning.effort`, mapped through
///    [`SupportedEfforts::nearest`](super::reasoning_effort::SupportedEfforts::nearest);
/// 3. nothing, leaving the template to apply its own default.
///
/// `none`/`off` are deliberately not handled here: they are not an
/// effort but a request to disable thinking entirely, which
/// `apply_reasoning_effort` already turns into
/// `enable_thinking = false` before this runs.
fn apply_effort_kwarg(
    kwargs: serde_json::Value,
    request: &ChatCompletionRequest,
    efforts: &super::reasoning_effort::SupportedEfforts,
) -> serde_json::Value {
    if efforts.is_empty() {
        return kwargs;
    }
    if kwargs.get("reasoning_effort").is_some() {
        return kwargs;
    }
    let Some(requested) = request
        .extra
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(|e| e.as_str())
        .map(|e| e.trim().to_ascii_lowercase())
    else {
        return kwargs;
    };
    if matches!(requested.as_str(), "none" | "off") {
        return kwargs;
    }
    let Some(resolved) = efforts.nearest(&requested) else {
        // An effort name this model has no rung for and no neighbour to
        // fall back to. Passing it through would make the template
        // raise; dropping it lets the model use its own default, which
        // is the conservative choice.
        tracing::debug!(
            requested = %requested,
            available = %efforts.levels.join(","),
            "reasoning effort: no comparable rung; leaving the template default"
        );
        return kwargs;
    };
    if resolved != requested {
        tracing::info!(
            requested = %requested,
            resolved = %resolved,
            available = %efforts.levels.join(","),
            "reasoning effort: mapped to the nearest rung this model accepts (#290)"
        );
    }
    let mut obj = match kwargs {
        serde_json::Value::Object(o) => o,
        _ => serde_json::Map::new(),
    };
    obj.insert(
        "reasoning_effort".into(),
        serde_json::Value::String(resolved.to_string()),
    );
    serde_json::Value::Object(obj)
}

/// Apply the operator's `preserve_thinking`, if they set one.
///
/// Precedence is request > operator > the model's own template default.
/// A caller that sends `chat_template_kwargs.preserve_thinking` has
/// said something specific and keeps it; an operator who sets nothing
/// changes nothing, so the template's `|default` still governs.
///
/// Deliberately *not* defaulted by us. On `Qwen/Qwen3.8-27B` the
/// template preserves every turn's reasoning unless told otherwise —
/// its authors' choice — and `false` narrows replay to the turn in
/// progress. Both are defensible and the difference is measurable, so
/// this exists to run that measurement rather than to encode a guess.
fn apply_preserve_thinking_kwarg(
    kwargs: serde_json::Value,
    configured: Option<bool>,
) -> serde_json::Value {
    let Some(configured) = configured else {
        return kwargs;
    };
    if kwargs.get("preserve_thinking").is_some() {
        return kwargs;
    }
    let mut obj = match kwargs {
        serde_json::Value::Object(o) => o,
        _ => serde_json::Map::new(),
    };
    obj.insert(
        "preserve_thinking".into(),
        serde_json::Value::Bool(configured),
    );
    serde_json::Value::Object(obj)
}

fn build_prompt_for_request(
    chat_template: Option<&str>,
    request: &ChatCompletionRequest,
    efforts: &super::reasoning_effort::SupportedEfforts,
    preserve_thinking: Option<bool>,
) -> Result<String, InferenceError> {
    if !super::chat_template::chat_templates_enabled() {
        return Ok(format_qwen3_prompt(&request.messages));
    }
    let Some(tmpl) = chat_template else {
        return Ok(format_qwen3_prompt(&request.messages));
    };

    // Pull `chat_template_kwargs` and `tools` from the request's
    // catch-all `extra` field. Both are optional; absent fields
    // become `Value::Null`, which the renderer skips inserting
    // into the Jinja context.
    let kwargs = request
        .extra
        .get("chat_template_kwargs")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    // Tell the model which rung it is on (#290). Until this existed the
    // caller's effort was consumed for our token governor and never
    // reached the template, so the template always took its own
    // `|default(...)` — on Qwen3.8 that is `xhigh`, meaning every
    // request was instructed to think maximally and then truncated at
    // whatever budget the caller had actually asked for.
    let kwargs = apply_effort_kwarg(kwargs, request, efforts);
    // Whether prior turns keep their think blocks. Unset unless the
    // operator chose, so the template's own default stands.
    let kwargs = apply_preserve_thinking_kwarg(kwargs, preserve_thinking);
    let tools = request
        .extra
        .get("tools")
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    match super::chat_template::render_chat_template(tmpl, &request.messages, &tools, &kwargs) {
        Ok(prompt) => {
            // Ground-truth visibility for tool-format debugging: the
            // fully rendered prompt the model actually sees, including
            // whether the chat template's `<tool_call>` format
            // instruction survived a large system prompt + tool list.
            // trace! so it's opt-in (it can be tens of KB):
            // RUST_LOG=neuron::harness::candle=trace.
            tracing::trace!(
                model = %request.model,
                prompt_chars = prompt.len(),
                n_tools = tools.as_array().map(|a| a.len()).unwrap_or(0),
                has_kwargs = !kwargs.is_null(),
                prompt = %prompt,
                "chat_template: rendered prompt"
            );
            Ok(prompt)
        }
        Err(e) => {
            let detail = format!("{e:#}");
            // A tools-bearing request the template can't render must NOT
            // silently degrade to a tool-less fallback prompt — that
            // strips every tool and breaks tool calling invisibly (the
            // failure mode behind the system-message, arguments-format,
            // and tool-render bugs). Surface it as an error instead.
            let has_tools = tools.as_array().is_some_and(|a| !a.is_empty());
            if has_tools {
                tracing::warn!(
                    model = %request.model,
                    error = %detail,
                    "chat_template render failed on a tools-bearing request — returning 422 (refusing silent tool-less fallback)"
                );
                return Err(InferenceError::TemplateRenderFailed { detail });
            }
            tracing::warn!(
                model = %request.model,
                error = %detail,
                "chat_template render failed; falling back to format_qwen3_prompt (no tools to drop)"
            );
            Ok(format_qwen3_prompt(&request.messages))
        }
    }
}

/// Vision metadata derived at model-load time. Stashed on
/// `LoadedModel` so the chat-completion hot path doesn't have to
/// re-parse `config.json` or reach across the worker thread to peek
/// at the loaded `ModelArch`.
#[derive(Debug, Default, Clone, Copy)]
struct VisionMeta {
    has_vision: bool,
    image_token_id: Option<u32>,
    /// `patch_size × spatial_merge_size` — the divisor that turns a
    /// resized pixel dimension into an LM-grid dimension. An image of
    /// resized `(h, w)` emits `(h/factor) × (w/factor)` LM tokens (#14
    /// dynamic resolution; was a constant 196 at the old fixed 448²).
    /// `None` for text-only models.
    image_grid_factor: Option<usize>,
}

/// Peek at `config.json` for its `model_type`. Best-effort — `None`
/// on any read/parse error.
///
/// Only the TP load path still asks: the single-GPU path takes the
/// arch's own answer off the load reply (`DenseLoad`) rather than
/// re-deriving it here, which is what stopped the two from drifting.
/// The TP path has the same hazard and not yet the same cure — see
/// the note at its call site.
#[cfg(feature = "cuda")]
fn config_model_type(config_path: &std::path::Path) -> Option<String> {
    let text = std::fs::read_to_string(config_path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get("model_type")
        .and_then(|x| x.as_str())
        .map(str::to_string)
}

impl VisionMeta {
    /// Peek at `config.json` for vision-related fields. Returns the
    /// default (no-vision) struct on any read/parse error — vision is
    /// best-effort metadata; load can still succeed for text usage.
    fn from_config_path(config_path: &std::path::Path) -> Self {
        let Ok(text) = std::fs::read_to_string(config_path) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        Self::from_config(
            &v,
            crate::harness::arch::qwen4_exp::vision_placement()
                != crate::harness::arch::qwen4_exp::VisionPlacement::Off,
        )
    }

    /// `qwen4_vision`: whether a qwen4_exp load attaches its tower
    /// (`NEURON_VISION_DEVICE` is not `none`). Without it the model must
    /// not advertise vision, or image requests reach a model that cannot
    /// see them.
    fn from_config(v: &serde_json::Value, qwen4_vision: bool) -> Self {
        if v.get("model_type")
            .and_then(|t| t.as_str())
            .is_some_and(super::arch::qwen4_exp::config::is_family)
            && !qwen4_vision
        {
            return Self::default();
        }
        let Some(vision_config) = v.get("vision_config") else {
            return Self::default();
        };
        let patch_size = vision_config
            .get("patch_size")
            .and_then(|x| x.as_u64())
            .unwrap_or(16) as usize;
        let spatial_merge_size = vision_config
            .get("spatial_merge_size")
            .and_then(|x| x.as_u64())
            .unwrap_or(2) as usize;
        let image_token_id = v
            .get("image_token_id")
            .and_then(|x| x.as_u64())
            .map(|n| n as u32);
        // The pixel→LM-grid divisor. An image resized to (h, w) emits
        // (h/factor) × (w/factor) LM tokens — computed per image at
        // request time now that resolution is dynamic (#14).
        let image_grid_factor = if patch_size > 0 && spatial_merge_size > 0 {
            Some(patch_size * spatial_merge_size)
        } else {
            None
        };
        Self {
            has_vision: true,
            image_token_id,
            image_grid_factor,
        }
    }
}

/// True iff any message in the request carries an `image_url`
/// content part. The Stage B routing decision in `chat_completion`
/// dispatches to the vision-aware worker job when this is true.
fn request_has_images(request: &ChatCompletionRequest) -> bool {
    request.messages.iter().any(|m| {
        matches!(&m.content, MessageContent::Parts(parts)
        if parts.iter().any(|p|
            p.get("type").and_then(|v| v.as_str()) == Some("image_url")))
    })
}

/// Extract `image_url` content parts from a chat request and turn
/// each one into a preprocessed `ImageInput` ready for the device
/// worker. Stage B4.
///
/// Walks `request.messages`, looking for `MessageContent::Parts` and
/// pulling out entries whose `type == "image_url"`. Each is run
/// through `harness::preprocess::decode_data_uri` + `preprocess` with
/// the supplied `profile` (Stage B always uses
/// `PreprocessProfile::qwen3_6()` — fixed 448×448 — so every image
/// produces the same patch count; dynamic resolution per issue #14
/// would parameterise this).
///
/// Returns images in the order they appear in the request, which
/// matches the order the chat template emits `<|image_pad|>` tokens.
fn extract_images_from_request(
    request: &ChatCompletionRequest,
    profile: &super::preprocess::PreprocessProfile,
) -> anyhow::Result<Vec<super::device_worker::jobs::ImageInput>> {
    let mut out = Vec::new();
    for msg in &request.messages {
        if let MessageContent::Parts(parts) = &msg.content {
            for part in parts {
                let kind = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if kind != "image_url" {
                    continue;
                }
                let url = part
                    .get("image_url")
                    .and_then(|v| v.get("url"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("image_url part missing url field"))?;
                let (pixels, h, w) = super::preprocess::preprocess_data_uri(url, profile)
                    .with_context(|| format!("preprocess image #{}", out.len()))?;
                out.push(super::device_worker::jobs::ImageInput {
                    pixels,
                    c: 3,
                    h: h as usize,
                    w: w as usize,
                });
            }
        }
    }
    Ok(out)
}

/// Collect the raw `image_url.url` strings (data URIs) from a chat
/// request, in prompt order. The TP vision path (Stage C / TP-vision)
/// ships these verbatim to every rank, which each preprocess + encode
/// identically — so unlike `extract_images_from_request` (which
/// preprocesses on the leader for the single-GPU worker job) this
/// keeps the source form for replicated per-rank encoding.
///
/// Cuda-gated: the only callers are the TP entry points, which compile
/// only under the `cuda` feature.
#[cfg(feature = "cuda")]
fn extract_image_data_uris(request: &ChatCompletionRequest) -> Vec<String> {
    let mut out = Vec::new();
    for msg in &request.messages {
        if let MessageContent::Parts(parts) = &msg.content {
            for part in parts {
                if part.get("type").and_then(|v| v.as_str()) != Some("image_url") {
                    continue;
                }
                if let Some(url) = part
                    .get("image_url")
                    .and_then(|v| v.get("url"))
                    .and_then(|v| v.as_str())
                {
                    out.push(url.to_string());
                }
            }
        }
    }
    out
}

/// Expand each occurrence of `image_token_id` in `input_ids` into
/// `patches_per_image[i]` copies (one expansion per image, in order).
/// Stage B4 helper.
///
/// The chat template emits a single `<|image_pad|>` per image; this
/// is what fits Qwen3-VL's template-then-runtime-expansion convention.
/// The runtime (us) is responsible for replacing each one with N
/// copies based on the corresponding image's patch count.
///
/// For Stage B fixed resolution every entry of `patches_per_image`
/// is the same constant (196 at 448×448). For dynamic resolution
/// (issue #14) each image gets its own value.
///
/// Errors if the number of `image_token_id` occurrences in `input_ids`
/// doesn't equal `patches_per_image.len()` — a mismatch means the
/// template emitted the wrong number of pad tokens (operator-visible
/// template bug, not a runtime error).
fn expand_image_pad_tokens(
    input_ids: &[u32],
    image_token_id: u32,
    patches_per_image: &[usize],
) -> anyhow::Result<Vec<u32>> {
    let occurrences = input_ids.iter().filter(|&&t| t == image_token_id).count();
    if occurrences != patches_per_image.len() {
        anyhow::bail!(
            "expand_image_pad_tokens: prompt has {occurrences} image_token_id occurrences but \
             {} images were preprocessed — chat template emitted the wrong number of pad tokens",
            patches_per_image.len()
        );
    }
    let total_extra: usize = patches_per_image.iter().map(|n| n.saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(input_ids.len() + total_extra);
    let mut img_idx = 0;
    for &t in input_ids {
        if t == image_token_id {
            let n = patches_per_image[img_idx];
            for _ in 0..n {
                out.push(image_token_id);
            }
            img_idx += 1;
        } else {
            out.push(t);
        }
    }
    Ok(out)
}

/// Apply the Qwen3 chat template:
///
/// ```text
/// <|im_start|>{role}\n{content}<|im_end|>\n
/// ...
/// <|im_start|>assistant\n
/// ```
///
/// The trailing `<|im_start|>assistant\n` cues the model to begin a turn.
/// Non-text content parts (vision blocks) are joined as text only; full
/// multimodal handling is out of scope for Stage 3.
fn format_qwen3_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let content = match &msg.content {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            MessageContent::Null => String::new(),
        };
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

#[allow(clippy::too_many_arguments)]
/// Run the full single-GPU inference loop via the device worker.
///
/// Mirrors `run_inference`'s logic but routes each forward step
/// through `worker.forward_logits()` (returns CPU-side `Vec<f32>`)
/// and runs `apply_repeat_penalty` + sampling on a CPU candle tensor.
/// The device-resident logits tensor never escapes the worker thread.
///
/// Used by the CUDA path of `chat_completion`. The CPU path keeps
/// `run_inference` (spawn_blocking against `Arc<Mutex<ModelArch>>`)
/// because there's no CUDA context to own and the worker indirection
/// would only add channel overhead with no diagnostic benefit.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
/// Vision-aware analogue of `run_inference_via_worker`. Stage B5.
///
/// Single-shot prefill carrying the pre-expanded prompt + the image
/// payloads. The worker encodes each image through the vision tower,
/// splices the resulting embeddings at `image_token_id` positions,
/// and returns the last-position logits. Decode steps thereafter
/// follow the existing text-only `forward_logits` path — the KV
/// cache holds the image-conditioned hidden states from prefill, so
/// no further splicing is needed.
///
/// Stage B skips chunked prefill for vision (the fixed-resolution
/// budget — 196 image tokens at 448×448 + typical text — stays well
/// under the activation-memory threshold). Long-prompt-with-images
/// chunking is a Stage D follow-up.
#[allow(clippy::too_many_arguments)]
async fn run_inference_with_images_via_worker(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prompt_tokens: &[u32],
    images: Vec<super::device_worker::jobs::ImageInput>,
    image_token_id: u32,
    max_new: usize,
    sampling: super::sampling::SamplingParams,
    // Bounds how long the model may think before it must answer (#223).
    // `None` = unbounded, which is the default and the prior behaviour.
    mut governor: Option<super::reasoning_budget::ReasoningGovernor>,
    eos_id: Option<u32>,
) -> Result<(Vec<u32>, String)> {
    let mut logits_processor = { Sampler::from_sampling(sampling.seed, sampling.to_sampling()) };

    let mut generated: Vec<u32> = Vec::new();
    let prompt_len = prompt_tokens.len();

    worker
        .clear_kv_cache(handle)
        .await
        .map_err(|e| anyhow::anyhow!("clear_kv_cache: {e:#}"))?;

    // Single-shot prefill with image splicing.
    let logits_vec = worker
        .forward_logits_with_images(handle, prompt_tokens.to_vec(), 0, images, image_token_id)
        .await
        .map_err(|e| anyhow::anyhow!("forward_logits_with_images: {e:#}"))?;
    let logits = cpu_logits(logits_vec)?;
    let mut next_token = match sample_with_penalty(
        &logits,
        &generated,
        &mut logits_processor,
        &sampling,
        governor.as_mut(),
    ) {
        Ok(t) => t,
        Err(e) => {
            let health = logits_health(&logits);
            tracing::warn!(
                ?health,
                "chat_completion (worker, vision): prefill sample failed; logits unhealthy"
            );
            return Err(e);
        }
    };

    if Some(next_token) == eos_id {
        return Ok((generated, "stop".into()));
    }
    generated.push(next_token);

    let mut drawing = std::time::Duration::ZERO;
    for index in 0..max_new.saturating_sub(1) {
        next_token = worker_decode_step(
            &worker,
            handle,
            next_token,
            prompt_len + index,
            &generated,
            &mut logits_processor,
            &sampling,
            governor.as_mut(),
            index,
            "chat_completion (worker, vision)",
            &mut drawing,
        )
        .await?;
        if Some(next_token) == eos_id {
            return Ok((generated, "stop".into()));
        }
        generated.push(next_token);
    }
    Ok((generated, "length".into()))
}

/// The retokenization-stable snapshot boundary for a prompt: one past
/// the last `<|im_start|>` token.
///
/// A snapshot covering the *whole* prompt is unreliable: the prompt
/// ends with `…<|im_start|>assistant\n`, and when the next turn
/// re-tokenizes that same text followed by the assistant's reply, BPE
/// merges the trailing `\n` with the reply's first characters — the
/// final token(s) differ and the exact-prefix match never fires
/// (observed on Qwen3.6-27B; a reply starting with an atomic special
/// token like `<think>` masks the problem, which is why the 0.8B
/// validation initially passed). Special tokens are hard segmentation
/// points for the tokenizer, so ids up to and including the last
/// `<|im_start|>` are provably identical between the two renders —
/// snapshotting there leaves only the ~2-token `assistant\n` tail to
/// re-prefill on a hit.
///
/// Returns `None` (run the request without storing a snapshot) when
/// the marker id is unknown or the prompt has no usable boundary.
pub(crate) fn stable_snapshot_cut(
    prompt_tokens: &[u32],
    im_start_id: Option<u32>,
) -> Option<usize> {
    let id = im_start_id?;
    let cut = prompt_tokens.iter().rposition(|&t| t == id)? + 1;
    (cut < prompt_tokens.len()).then_some(cut)
}

/// Lock a per-model prefix-cache registry, recovering from a poisoned
/// mutex (a panic mid-bookkeeping leaves the registry consistent
/// enough — worst case a stale entry that a failed restore later
/// drops).
fn lock_prefix_cache(
    cache: &ModelPrefixCache,
) -> std::sync::MutexGuard<'_, super::prefix_cache::PrefixCache<KvSnapshotRef>> {
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Prefix-cache decision at the start of a text-only request (#11):
/// restore the longest snapshot whose tokens strictly prefix the
/// prompt, or clear the KV cache as before. Returns the number of
/// prompt tokens already in the cache after this call — prefill
/// resumes at that offset. A failed restore drops the entry and falls
/// back to clear + full prefill.
pub(crate) async fn restore_or_clear_via_worker(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prefix_cache: Option<&ModelPrefixCache>,
    prompt_tokens: &[u32],
) -> Result<usize> {
    // Bind the match outside the lock so the registry guard is
    // released before any await — the guard must never be live across
    // a suspension point.
    let hit = prefix_cache.and_then(|cache| lock_prefix_cache(cache).longest_match(prompt_tokens));
    if let (Some(cache), Some(m)) = (prefix_cache, hit) {
        let KvSnapshotRef::Worker(id) = m.snapshot else {
            anyhow::bail!(
                "prefix cache: local snapshot ref on a worker-loaded model — load-path bug"
            );
        };
        match worker.restore_kv(handle, id).await {
            Ok(()) => {
                tracing::info!(
                    reused_tokens = m.tokens,
                    prompt_tokens = prompt_tokens.len(),
                    "prefix cache: hit — skipping prefill of cached prefix"
                );
                return Ok(m.tokens);
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "prefix cache: restore failed; dropping entry, full prefill"
                );
                let removed = lock_prefix_cache(cache).remove_covering(prompt_tokens, m.tokens);
                if let Some(KvSnapshotRef::Worker(id)) = removed {
                    let _ = worker.drop_kv_snapshot(handle, id).await;
                }
            }
        }
    }
    worker
        .clear_kv_cache(handle)
        .await
        .map_err(|e| anyhow::anyhow!("clear_kv_cache: {e:#}"))?;
    Ok(0)
}

/// Capture-and-register half of prefix caching: snapshot the live
/// cache state at the prefill boundary (covering exactly
/// `prompt_tokens`) and register it. Eviction decided by the
/// registry; evicted worker snapshots are dropped here. Best-effort —
/// a failed snapshot only costs the next request its prefill saving.
pub(crate) async fn store_prefix_snapshot_via_worker(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prefix_cache: Option<&ModelPrefixCache>,
    prompt_tokens: Vec<u32>,
) {
    let Some(cache) = prefix_cache else { return };
    match worker.snapshot_kv(handle).await {
        Ok((id, bytes)) => {
            register_worker_snapshot(worker, handle, cache, prompt_tokens, id, bytes).await
        }
        Err(e) => tracing::debug!(error = %e, "prefix cache: snapshot failed; not cached"),
    }
}

/// Files a snapshot the worker stored under the tokens it covers, and
/// drops the ones that displaces.
async fn register_worker_snapshot(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    cache: &ModelPrefixCache,
    tokens: Vec<u32>,
    id: super::device_worker::KvSnapshotId,
    bytes: u64,
) {
    let evicted = lock_prefix_cache(cache).insert(tokens, KvSnapshotRef::Worker(id), bytes);
    for r in evicted {
        if let KvSnapshotRef::Worker(evicted_id) = r {
            let _ = worker.drop_kv_snapshot(handle, evicted_id).await;
        }
    }
}

/// Prefills `prompt_tokens` from `reused` for a prefix snapshot of the
/// first `cut`. A model that can does it in one pass, keeping the state
/// at the cut (#433): the snapshot is taken by [`store_cut_snapshot`] once
/// the reply is out, and `Some(tokens)` says so. Otherwise the prefix is
/// prefilled, snapshotted and the rest prefilled after it, and the
/// snapshot is already stored (`None`). Returns the last logits too.
#[cfg(feature = "cuda")]
async fn prefill_with_cut_via_worker(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prefix_cache: Option<&ModelPrefixCache>,
    prompt_tokens: &[u32],
    reused: usize,
    cut: usize,
) -> Result<(Vec<f32>, Option<Vec<u32>>)> {
    if prefix_cache.is_some() && prompt_tokens.len() - reused <= worker.prefill_chunk(handle) {
        let one_pass = worker
            .forward_logits_cut(handle, prompt_tokens[reused..].to_vec(), reused, cut)
            .await
            .map_err(|e| anyhow::anyhow!("prefill with a cut at {cut}: {e:#}"))?;
        if let Some(logits) = one_pass {
            return Ok((logits, Some(prompt_tokens[..cut].to_vec())));
        }
    }
    chunked_prefill_via_worker(worker, handle, &prompt_tokens[..cut], reused).await?;
    store_prefix_snapshot_via_worker(worker, handle, prefix_cache, prompt_tokens[..cut].to_vec())
        .await;
    let logits = chunked_prefill_via_worker(worker, handle, prompt_tokens, cut).await?;
    Ok((logits, None))
}

/// Stores the snapshot of the cut a one-pass prefill kept, under the
/// `tokens` it covers, after the reply that prefill served.
#[cfg(feature = "cuda")]
async fn store_cut_snapshot(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prefix_cache: Option<&ModelPrefixCache>,
    tokens: Option<Vec<u32>>,
) {
    let (Some(cache), Some(tokens)) = (prefix_cache, tokens) else {
        return;
    };
    match worker.snapshot_cut(handle).await {
        Ok(Some((id, bytes))) => {
            register_worker_snapshot(worker, handle, cache, tokens, id, bytes).await
        }
        Ok(None) => tracing::debug!("prefix cache: the cut was not kept; not cached"),
        Err(e) => {
            tracing::debug!(error = %e, "prefix cache: snapshot at the cut failed; not cached")
        }
    }
}

/// CPU-path counterpart of [`restore_or_clear_via_worker`]: same
/// decision, directly against the locally-held [`ModelArch`].
fn restore_or_clear_local(
    arch: &mut ModelArch,
    prefix_cache: Option<&ModelPrefixCache>,
    prompt_tokens: &[u32],
) -> Result<usize> {
    let hit = prefix_cache.and_then(|cache| lock_prefix_cache(cache).longest_match(prompt_tokens));
    if let (Some(cache), Some(m)) = (prefix_cache, hit) {
        let KvSnapshotRef::Local(snap) = m.snapshot else {
            anyhow::bail!(
                "prefix cache: worker snapshot ref on a CPU-loaded model — load-path bug"
            );
        };
        match arch.restore_kv_cache(&snap) {
            Ok(()) => {
                tracing::info!(
                    reused_tokens = m.tokens,
                    prompt_tokens = prompt_tokens.len(),
                    "prefix cache: hit — skipping prefill of cached prefix"
                );
                return Ok(m.tokens);
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "prefix cache: restore failed; dropping entry, full prefill"
                );
                lock_prefix_cache(cache).remove_covering(prompt_tokens, m.tokens);
            }
        }
    }
    arch.clear_kv_cache()?;
    Ok(0)
}

/// TP counterpart of [`restore_or_clear_via_worker`]: restore the
/// matched snapshot on **every rank** (pool fan-out + leader), or
/// clear everywhere. A failed restore can leave ranks inconsistent
/// (some restored, some not) — the clear fallback resets every rank,
/// restoring consistency.
#[cfg(feature = "cuda")]
pub(crate) async fn restore_or_clear_tp(
    pool: &mut super::tp::WorkerPool,
    tp: &TpLoadedModel,
    prompt_tokens: &[u32],
) -> Result<usize> {
    let hit = tp
        .prefix_cache
        .as_ref()
        .and_then(|cache| lock_prefix_cache(cache).longest_match(prompt_tokens));
    if let (Some(cache), Some(m)) = (tp.prefix_cache.as_ref(), hit) {
        let KvSnapshotRef::Tp(id) = m.snapshot else {
            anyhow::bail!("prefix cache: non-TP snapshot ref on a TP model — load-path bug");
        };
        match pool
            .restore_kv_cache(&tp.model_id, tp.leader_handle, id)
            .await
        {
            Ok(()) => {
                tracing::info!(
                    reused_tokens = m.tokens,
                    prompt_tokens = prompt_tokens.len(),
                    "prefix cache (TP): hit — skipping prefill of cached prefix"
                );
                return Ok(m.tokens);
            }
            Err(e) => {
                tracing::warn!(
                    error = %format!("{e:#}"),
                    "prefix cache (TP): restore failed; dropping entry, full prefill"
                );
                // Bind the removed ref before awaiting — the registry
                // guard must not live across a suspension point.
                let removed = lock_prefix_cache(cache).remove_covering(prompt_tokens, m.tokens);
                if let Some(KvSnapshotRef::Tp(id)) = removed
                    && let Err(e2) = pool
                        .drop_kv_snapshot(&tp.model_id, tp.leader_handle, id)
                        .await
                {
                    tracing::debug!(
                        error = %format!("{e2:#}"),
                        "prefix cache (TP): cleanup of failed-restore snapshot failed"
                    );
                }
            }
        }
    }
    pool.clear_kv_cache(&tp.model_id, tp.leader_handle)
        .await
        .map_err(|e| anyhow::anyhow!("clear_kv_cache: {e:#}"))?;
    Ok(0)
}

/// TP counterpart of [`store_prefix_snapshot_via_worker`]. Mints a
/// pool-wide snapshot id, snapshots every rank under it, registers it.
/// On any rank failing, drops the id everywhere (idempotent) so no
/// rank leaks a half-stored snapshot.
#[cfg(feature = "cuda")]
pub(crate) async fn store_prefix_snapshot_tp(
    pool: &mut super::tp::WorkerPool,
    tp: &TpLoadedModel,
    prompt_tokens: Vec<u32>,
) {
    let Some(cache) = tp.prefix_cache.as_ref() else {
        return;
    };
    let id = tp.next_snapshot_id.fetch_add(1, Ordering::Relaxed);
    match pool
        .snapshot_kv_cache(&tp.model_id, tp.leader_handle, id)
        .await
    {
        Ok(bytes) => {
            let evicted =
                lock_prefix_cache(cache).insert(prompt_tokens, KvSnapshotRef::Tp(id), bytes);
            for r in evicted {
                if let KvSnapshotRef::Tp(evicted_id) = r
                    && let Err(e) = pool
                        .drop_kv_snapshot(&tp.model_id, tp.leader_handle, evicted_id)
                        .await
                {
                    tracing::debug!(
                        error = %format!("{e:#}"),
                        "prefix cache (TP): drop of evicted snapshot failed"
                    );
                }
            }
        }
        Err(e) => {
            tracing::debug!(
                error = %format!("{e:#}"),
                "prefix cache (TP): snapshot failed; cleaning up partial snapshot"
            );
            if let Err(e2) = pool
                .drop_kv_snapshot(&tp.model_id, tp.leader_handle, id)
                .await
            {
                tracing::debug!(
                    error = %format!("{e2:#}"),
                    "prefix cache (TP): partial-snapshot cleanup failed"
                );
            }
        }
    }
}

/// CPU-path counterpart of [`store_prefix_snapshot_via_worker`].
/// Evicted local snapshots free when their `Arc` drops.
fn store_prefix_snapshot_local(
    arch: &ModelArch,
    prefix_cache: Option<&ModelPrefixCache>,
    prompt_tokens: Vec<u32>,
) {
    let Some(cache) = prefix_cache else { return };
    match arch.snapshot_kv_cache() {
        Ok(snap) => {
            let bytes = snap.size_bytes();
            drop(lock_prefix_cache(cache).insert(
                prompt_tokens,
                KvSnapshotRef::Local(Arc::new(snap)),
                bytes,
            ));
        }
        Err(e) => tracing::debug!(error = %e, "prefix cache: snapshot failed; not cached"),
    }
}

#[cfg(feature = "cuda")]
async fn run_inference_via_worker(
    worker: &super::device_worker::DeviceWorkerHandle,
    handle: super::device_worker::ArchHandle,
    prompt_tokens: &[u32],
    prefix_cache: Option<&ModelPrefixCache>,
    im_start_id: Option<u32>,
    max_new: usize,
    sampling: super::sampling::SamplingParams,
    // Bounds how long the model may think before it must answer (#223).
    // `None` = unbounded, which is the default and the prior behaviour.
    mut governor: Option<super::reasoning_budget::ReasoningGovernor>,
    eos_id: Option<u32>,
) -> Result<(Vec<u32>, String)> {
    let mut logits_processor = { Sampler::from_sampling(sampling.seed, sampling.to_sampling()) };

    let mut generated: Vec<u32> = Vec::new();
    let prompt_len = prompt_tokens.len();

    let reused = restore_or_clear_via_worker(worker, handle, prefix_cache, prompt_tokens).await?;

    // Prefill the prompt in `prefill_chunk_tokens()`-sized chunks so
    // activation memory is bounded per step rather than scaling with
    // prompt length. The KV cache accumulates across chunks; we keep
    // only the final chunk's logits for sampling the first generated
    // token. A restored prefix snapshot skips the first `reused`
    // tokens entirely.
    //
    // When caching is active, prefill pauses at the retokenization-
    // stable boundary (see `stable_snapshot_cut`) to capture the
    // snapshot the next turn can actually match, then finishes the
    // volatile tail. A `reused >= cut` hit means an entry already
    // covers the boundary — no new snapshot needed.
    let cut = if prefix_cache.is_some() {
        stable_snapshot_cut(prompt_tokens, im_start_id).filter(|&c| c > reused)
    } else {
        None
    };
    let (logits_vec, cut_kept) = match cut {
        Some(c) => {
            prefill_with_cut_via_worker(worker, handle, prefix_cache, prompt_tokens, reused, c)
                .await?
        }
        None => (
            chunked_prefill_via_worker(worker, handle, prompt_tokens, reused).await?,
            None,
        ),
    };
    let logits = cpu_logits(logits_vec)?;
    let mut next_token = match sample_with_penalty(
        &logits,
        &generated,
        &mut logits_processor,
        &sampling,
        governor.as_mut(),
    ) {
        Ok(t) => t,
        Err(e) => {
            let health = logits_health(&logits);
            tracing::warn!(
                ?health,
                "chat_completion (worker): prefill sample failed; logits unhealthy"
            );
            return Err(e);
        }
    };

    let mut finish_reason = "length";
    if Some(next_token) == eos_id {
        finish_reason = "stop";
    } else {
        generated.push(next_token);
        let mut drawing = std::time::Duration::ZERO;
        for index in 0..max_new.saturating_sub(1) {
            next_token = worker_decode_step(
                &worker,
                handle,
                next_token,
                prompt_len + index,
                &generated,
                &mut logits_processor,
                &sampling,
                governor.as_mut(),
                index,
                "chat_completion (worker)",
                &mut drawing,
            )
            .await?;
            if Some(next_token) == eos_id {
                finish_reason = "stop";
                break;
            }
            generated.push(next_token);
        }
    }

    store_cut_snapshot(worker, handle, prefix_cache, cut_kept).await;
    Ok((generated, finish_reason.into()))
}

/// Streaming counterpart of [`run_inference_via_worker`]. Emits one
/// `ChatCompletionChunk` per generated token via `tx`; routes every
/// forward step through `worker.forward_logits()`. Same per-step
/// CPU-side sampling discipline — no device tensor escapes the
/// worker thread.
///
/// `images` carries the Stage C vision payload. When `Some`, prefill
/// is a single-shot `forward_logits_with_images` that splices image
/// embeddings at `image_token_id` positions (same contract as the
/// non-streaming [`run_inference_with_images_via_worker`]); image
/// embeddings are prefill-only, so every decode step below takes the
/// plain `forward_logits` path regardless. When `None`, prefill is
/// chunked (`chunked_prefill_via_worker`) to bound activation memory
/// — the original text-only behaviour, unchanged. The decode loop and
/// the `route_token!` reasoning/tool-call state machine are shared
/// across both prefill shapes, so there's exactly one copy to maintain.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
async fn stream_inference_via_worker(
    // Owned: this runs in a spawned task, and the only other source of
    // the model name here is the tracing span, which is not a value.
    model_id: String,
    worker: Arc<super::device_worker::DeviceWorkerHandle>,
    handle: super::device_worker::ArchHandle,
    tokenizer: Tokenizer,
    prompt_tokens: Vec<u32>,
    images: Option<(Vec<super::device_worker::jobs::ImageInput>, u32)>,
    prefix_cache: Option<&ModelPrefixCache>,
    prefill_rate: &super::context_limit::PrefillRateEma,
    max_new: usize,
    sampling: super::sampling::SamplingParams,
    // Bounds how long the model may think before it must answer (#223).
    // `None` = unbounded, which is the default and the prior behaviour.
    mut governor: Option<super::reasoning_budget::ReasoningGovernor>,
    eos_id: Option<u32>,
    reasoning_tokens: Option<ReasoningTokenPair>,
    tool_call_tokens: Option<ToolCallTokenPair>,
    tool_schemas: ToolSchemas,
    tx: mpsc::Sender<InferenceEvent>,
) -> Result<String> {
    // Image content isn't part of the token sequence, so token-prefix
    // identity would be unsound for vision requests — they bypass the
    // prefix cache entirely (no restore, no snapshot).
    let prefix_cache = if images.is_some() { None } else { prefix_cache };
    let mut logits_processor = { Sampler::from_sampling(sampling.seed, sampling.to_sampling()) };

    let mut all_tokens: Vec<u32> = Vec::new();
    // Incremental detokenizer. Replaces the old "decode cumulative
    // tokens, byte-slice the delta against a stored prefix" pattern
    // that panicked when BPE byte-fallback split a multi-byte UTF-8
    // sequence (e.g. an emoji) across tokens. `step` returns
    // `Ok(Some(delta))` only when the trailing bytes form a complete
    // codepoint; `Ok(None)` while it's buffering an incomplete one.
    let mut decode_stream = tokenizer.decode_stream(true);
    let prompt_len = prompt_tokens.len();
    let mut finish_reason = FinishReason::Length;
    // Reasoning + tool-call state machines — see
    // `run_inference_streaming` for the why. Markers never reach
    // `decode_stream`; they toggle state. Tool-call content
    // accumulates into `tool_call_buf` until the close marker.
    // `prompt_opens_reasoning`: Qwen3.6 starts the generation prompt
    // inside a <think> block, so begin in reasoning mode if it does.
    let mut in_reasoning = prompt_opens_reasoning(&prompt_tokens, reasoning_tokens.as_ref());
    // Sub-count of completion tokens generated while inside the
    // reasoning span — surfaced as `reasoning_tokens` on Finish (#64).
    let mut reasoning_token_count: u32 = 0;
    let mut in_tool_call = false;
    let mut tool_call_buf = String::new();
    let mut tool_call_idx: usize = 0;
    // See `inference_tp_stream`: promotes finish_reason to ToolCalls.
    let mut emitted_tool_call = false;

    // Prefill. Vision-bearing requests (`images = Some`) clear the
    // cache and do a single-shot prefill that splices the image
    // embeddings; text-only requests consult the prefix cache
    // (restore-or-clear) and chunk-prefill only the uncached suffix
    // (see `chunked_prefill_via_worker`) to bound activation memory.
    // Either way the owning `prompt_tokens: Vec<u32>` outlives this
    // step; we use `prompt_len` (already extracted above) for the
    // decode-step offset arithmetic.
    //
    // Time the whole prefill phase, recorded as total-prompt-tokens /
    // elapsed (#67): when a prefix snapshot covers most of the prompt
    // (#11), elapsed drops while the prompt stays large, so the
    // effective rate — and the throughput ceiling it feeds — rises.
    let prefill_start = std::time::Instant::now();
    let prefill_prompt_len = prompt_tokens.len();
    // Hoisted out of the match so the Finish event below can report it
    // (#269). Vision requests clear the cache outright, so they keep 0.
    let mut cached_tokens: u32 = 0;
    // The tokens of a cut a one-pass prefill kept, snapshotted after the
    // reply is out.
    let mut cut_kept = None;
    let logits_vec = match images {
        Some((imgs, image_token_id)) => {
            worker
                .clear_kv_cache(handle)
                .await
                .map_err(|e| anyhow::anyhow!("clear_kv_cache: {e:#}"))?;
            worker
                .forward_logits_with_images(handle, prompt_tokens.clone(), 0, imgs, image_token_id)
                .await
                .map_err(|e| anyhow::anyhow!("forward_logits_with_images: {e:#}"))?
        }
        None => {
            let reused =
                restore_or_clear_via_worker(&worker, handle, prefix_cache, &prompt_tokens).await?;
            cached_tokens = reused as u32;
            // Two-stage prefill around the retokenization-stable
            // snapshot boundary — see `run_inference_via_worker`.
            let cut = if prefix_cache.is_some() {
                stable_snapshot_cut(&prompt_tokens, tokenizer.token_to_id("<|im_start|>"))
                    .filter(|&c| c > reused)
            } else {
                None
            };
            match cut {
                Some(c) => {
                    let (logits, kept) = prefill_with_cut_via_worker(
                        &worker,
                        handle,
                        prefix_cache,
                        &prompt_tokens,
                        reused,
                        c,
                    )
                    .await?;
                    cut_kept = kept;
                    logits
                }
                None => {
                    chunked_prefill_via_worker(&*worker, handle, &prompt_tokens, reused).await?
                }
            }
        }
    };
    let prefill_elapsed = prefill_start.elapsed();
    prefill_rate.record(prefill_prompt_len, prefill_elapsed);
    let logits = cpu_logits(logits_vec)?;
    let mut next_token = match sample_with_penalty(
        &logits,
        &all_tokens,
        &mut logits_processor,
        &sampling,
        governor.as_mut(),
    ) {
        Ok(t) => t,
        Err(e) => {
            let health = logits_health(&logits);
            tracing::warn!(
                ?health,
                "chat_completion (stream/worker): prefill sample failed; logits unhealthy"
            );
            return Err(e);
        }
    };
    // Decode-phase timer for the Finish prefill/decode split (#85).
    let decode_start = std::time::Instant::now();
    // Phase split of the decode loop. Each boundary below is already a
    // synchronisation point -- the worker hands back CPU-side logits --
    // so this adds no device sync and measures elapsed work rather than
    // kernel-launch time.
    let mut phase_forward = std::time::Duration::ZERO;
    let mut phase_sample = std::time::Duration::ZERO;
    let mut phase_emit = std::time::Duration::ZERO;

    // Per-token routing. `tokenizers::DecodeStream` carries five
    // generic parameters (`M, N, PT, PP, D`) which makes naming
    // its type from a helper signature painful. Use a macro
    // instead — the body expands inline with `decode_stream`'s
    // concrete type inferred from the call site. The macro
    // contains `.await` calls, so it can only expand inside an
    // `async` context (which both call sites below are).
    //
    // The macro takes a single `$next_token` expression and
    // returns control to the enclosing scope via `break 'work_step`
    // (success path) — labels are needed because Rust macros can't
    // emit naked `return` from the caller when the caller's return
    // type isn't `()`. Instead the macro `break`s out of a
    // labelled block, and the surrounding `if !routed { ... }`
    // checks whether the consumer hung up via a captured `routed`
    // flag.
    macro_rules! route_token {
        ($next_token:expr) => {{
            let nt = $next_token;
            all_tokens.push(nt);
            let mut consumer_alive = true;
            'route: {
                match handle_tool_call_marker(
                    nt,
                    tool_call_tokens.as_ref(),
                    &mut in_tool_call,
                    &mut tool_call_buf,
                ) {
                    ToolCallMarker::Enter => break 'route,
                    ToolCallMarker::Exit { buffer } => {
                        let idx = tool_call_idx;
                        tool_call_idx += 1;
                        match parse_tool_call_body(&buffer, idx, &tool_schemas) {
                            Some((id, name, arguments)) => {
                                emitted_tool_call = true;
                                if tx
                                    .send(InferenceEvent::ToolCall {
                                        index: idx,
                                        id,
                                        name,
                                        arguments,
                                    })
                                    .await
                                    .is_err()
                                {
                                    consumer_alive = false;
                                }
                            }
                            None => {
                                let open = tool_call_tokens
                                    .as_ref()
                                    .map(|p| p.open_text.as_str())
                                    .unwrap_or("<tool_call>");
                                let close = tool_call_tokens
                                    .as_ref()
                                    .map(|p| p.close_text.as_str())
                                    .unwrap_or("</tool_call>");
                                let raw = format!("{open}{buffer}{close}");
                                if !emit_delta(&raw, &tx, in_reasoning).await {
                                    consumer_alive = false;
                                }
                            }
                        }
                        break 'route;
                    }
                    ToolCallMarker::None => {}
                }
                if in_tool_call {
                    match decode_stream.step(nt) {
                        Ok(Some(s)) => tool_call_buf.push_str(&s),
                        Ok(None) => {}
                        Err(e) => tracing::warn!(
                            error = %e,
                            "decode_stream step failed (in tool_call)"
                        ),
                    }
                    break 'route;
                }
                if handle_reasoning_marker(nt, reasoning_tokens.as_ref(), &mut in_reasoning) {
                    break 'route;
                }
                if in_reasoning {
                    reasoning_token_count += 1;
                }
                match decode_stream.step(nt) {
                    Ok(Some(delta)) => {
                        if !emit_delta(&delta, &tx, in_reasoning).await {
                            consumer_alive = false;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => tracing::warn!(error = %e, "decode_stream step failed"),
                }
            }
            consumer_alive
        }};
    }

    if Some(next_token) == eos_id {
        finish_reason = FinishReason::Stop;
    } else if !route_token!(next_token) {
        return Ok(finish_reason.as_openai_str().to_string());
    }

    for index in 0..max_new.saturating_sub(1) {
        let t_forward = std::time::Instant::now();
        let sampled_before = phase_sample;
        next_token = worker_decode_step(
            &worker,
            handle,
            next_token,
            prompt_len + index,
            &all_tokens,
            &mut logits_processor,
            &sampling,
            governor.as_mut(),
            index,
            "chat_completion (stream/worker)",
            &mut phase_sample,
        )
        .await?;
        phase_forward += t_forward.elapsed() - (phase_sample - sampled_before);
        if Some(next_token) == eos_id {
            finish_reason = FinishReason::Stop;
            break;
        }
        let t_emit = std::time::Instant::now();
        let routed = route_token!(next_token);
        phase_emit += t_emit.elapsed();
        if !routed {
            return Ok(finish_reason.as_openai_str().to_string());
        }
    }

    // Terminal Finish event. The wire projector turns this into a
    // format-specific final chunk (`finish_reason: "stop"` on
    // OpenAI chat, `response.completed` on Responses).
    if emitted_tool_call && finish_reason == FinishReason::Stop {
        finish_reason = FinishReason::ToolCalls;
    }
    // Fold this request's decode throughput into the model tracker (#137).
    prefill_rate.record_decode(all_tokens.len(), decode_start.elapsed());
    // Close the journal trail (#268).
    tracing::info!(
        prompt_tokens = prompt_tokens.len(),
        completion_tokens = all_tokens.len(),
        reasoning_tokens = reasoning_token_count,
        cached_tokens,
        finish_reason = ?finish_reason,
        prefill_ms = prefill_elapsed.as_millis(),
        decode_ms = decode_start.elapsed().as_millis(),
        forward_ms = phase_forward.as_millis(),
        sample_ms = phase_sample.as_millis(),
        emit_ms = phase_emit.as_millis(),
        "chat_completion (stream): done"
    );
    crate::metrics::record_finish(
        &model_id,
        prefill_elapsed.as_millis() as u32,
        decode_start.elapsed().as_millis() as u32,
        all_tokens.len() as u32,
        Some((
            phase_forward.as_millis() as u32,
            phase_sample.as_millis() as u32,
            phase_emit.as_millis() as u32,
        )),
    );
    let _ = tx
        .send(InferenceEvent::Finish {
            reason: finish_reason,
            prompt_tokens: prompt_tokens.len() as u32,
            completion_tokens: all_tokens.len() as u32,
            reasoning_tokens: reasoning_token_count,
            cached_tokens,
            timing: Some(FinishTiming {
                prefill_ms: prefill_elapsed.as_millis() as u32,
                decode_ms: decode_start.elapsed().as_millis() as u32,
                prefill_tokens: prefill_prompt_len as u32,
                phases: Some(PhaseTiming {
                    forward_ms: phase_forward.as_millis() as u32,
                    sample_ms: phase_sample.as_millis() as u32,
                    emit_ms: phase_emit.as_millis() as u32,
                }),
            }),
        })
        .await;
    store_cut_snapshot(&worker, handle, prefix_cache, cut_kept).await;

    Ok(finish_reason.as_openai_str().to_string())
}

/// Streaming counterpart to `run_inference`. Emits chunks via `tx` as
/// tokens are generated and exits on EOS, max_new, or receiver drop.
///
/// Detokenization tracks the cumulative decoded prefix so each chunk's
/// `content` delta is the substring appended since the last chunk —
/// safe across BPE byte-fallback boundaries.
#[allow(clippy::too_many_arguments)]
fn run_inference_streaming(
    arch: &mut ModelArch,
    device: &Device,
    tokenizer: &Tokenizer,
    prompt_tokens: &[u32],
    prefix_cache: Option<&ModelPrefixCache>,
    max_new: usize,
    sampling: super::sampling::SamplingParams,
    // Bounds how long the model may think before it must answer (#223).
    // `None` = unbounded, which is the default and the prior behaviour.
    mut governor: Option<super::reasoning_budget::ReasoningGovernor>,
    eos_id: Option<u32>,
    reasoning_tokens: Option<&ReasoningTokenPair>,
    tool_call_tokens: Option<&ToolCallTokenPair>,
    tool_schemas: ToolSchemas,
    tx: &mpsc::Sender<InferenceEvent>,
) -> Result<()> {
    let mut logits_processor = { Sampler::from_sampling(sampling.seed, sampling.to_sampling()) };

    let mut all_tokens: Vec<u32> = Vec::new();
    // Incremental detokenizer. See `stream_inference_via_worker` for
    // the same reasoning — `tokenizer.decode_stream(true).step(id)`
    // buffers incomplete multi-byte UTF-8 sequences across token
    // boundaries and only emits when a clean codepoint completes.
    let mut decode_stream = tokenizer.decode_stream(true);
    let mut finish_reason = FinishReason::Length;
    // Reasoning marker state machine. Flips on
    // `next_token == reasoning_tokens.open_id`, off on
    // `.close_id`. The marker tokens themselves never feed into
    // `decode_stream` — they aren't part of any visible output,
    // they exist purely as state transitions. Seeded from the prompt:
    // Qwen3.6 opens a <think> block in the generation prompt itself.
    let mut in_reasoning = prompt_opens_reasoning(prompt_tokens, reasoning_tokens);
    // Sub-count of completion tokens generated while inside the
    // reasoning span — surfaced as `reasoning_tokens` on Finish (#64).
    let mut reasoning_token_count: u32 = 0;
    // Tool-call state. While `in_tool_call`, content tokens get
    // accumulated into `tool_call_buf` instead of emitted; on the
    // close marker we parse the buffer and emit a structured
    // ToolCall event (or fall back to passing the raw text
    // through if the buffer doesn't parse).
    let mut in_tool_call = false;
    let mut tool_call_buf = String::new();
    let mut tool_call_idx: usize = 0;
    // See `inference_tp_stream`: promotes finish_reason to ToolCalls.
    let mut emitted_tool_call = false;

    // Time prefill and decode separately so the Finish event can carry
    // a server-measured prefill/decode split (#85) instead of leaving
    // the client to infer both from SSE chunk arrival.
    let prefill_start = std::time::Instant::now();
    let reused = restore_or_clear_local(arch, prefix_cache, prompt_tokens)?;
    // Two-stage prefill around the retokenization-stable snapshot
    // boundary — see `run_inference_via_worker`.
    let cut = if prefix_cache.is_some() {
        stable_snapshot_cut(prompt_tokens, tokenizer.token_to_id("<|im_start|>"))
            .filter(|&c| c > reused)
    } else {
        None
    };
    let logits = match cut {
        Some(c) => {
            chunked_prefill_local(arch, device, &prompt_tokens[..c], reused)?;
            store_prefix_snapshot_local(arch, prefix_cache, prompt_tokens[..c].to_vec());
            chunked_prefill_local(arch, device, prompt_tokens, c)?
        }
        None => chunked_prefill_local(arch, device, prompt_tokens, reused)?,
    };
    let mut next_token = sample_with_penalty(
        &logits,
        &all_tokens,
        &mut logits_processor,
        &sampling,
        governor.as_mut(),
    )?;
    let prefill_elapsed = prefill_start.elapsed();
    let decode_start = std::time::Instant::now();

    // Per-token routing block, used at both the prefill-sample
    // tail and the decode loop. Macros are ugly but Rust's
    // closure inference fights `&mut DecodeStream<'_>` capture +
    // mutable borrows of the surrounding `tool_call_buf` /
    // `in_reasoning` / etc. Inline the body via a macro and live
    // with the duplication of the call sites instead.
    macro_rules! route_token {
        ($next_token:expr) => {{
            let nt = $next_token;
            all_tokens.push(nt);
            match handle_tool_call_marker(nt, tool_call_tokens, &mut in_tool_call, &mut tool_call_buf) {
                ToolCallMarker::Enter => {}
                ToolCallMarker::Exit { buffer } => {
                    let idx = tool_call_idx;
                    tool_call_idx += 1;
                    match parse_tool_call_body(&buffer, idx, &tool_schemas) {
                        Some((id, name, arguments)) => {
                            emitted_tool_call = true;
                            if tx
                                .blocking_send(InferenceEvent::ToolCall {
                                    index: idx,
                                    id,
                                    name,
                                    arguments,
                                })
                                .is_err()
                            {
                                return Ok(());
                            }
                        }
                        None => {
                            // Malformed JSON — pass the block
                            // through as text so consumer parsers
                            // can try their own repair.
                            let open = tool_call_tokens
                                .map(|p| p.open_text.as_str())
                                .unwrap_or("<tool_call>");
                            let close = tool_call_tokens
                                .map(|p| p.close_text.as_str())
                                .unwrap_or("</tool_call>");
                            let raw = format!("{open}{buffer}{close}");
                            if !emit_delta_blocking(&raw, tx, in_reasoning) {
                                return Ok(());
                            }
                        }
                    }
                }
                ToolCallMarker::None => {
                    if in_tool_call {
                        // Buffer JSON content without emitting.
                        match decode_stream.step(nt) {
                            Ok(Some(s)) => tool_call_buf.push_str(&s),
                            Ok(None) => {}
                            Err(e) => tracing::warn!(
                                error = %e,
                                "stream: decode_stream step failed (in tool_call)"
                            ),
                        }
                    } else if handle_reasoning_marker(nt, reasoning_tokens, &mut in_reasoning) {
                        // marker — nothing to emit
                    } else {
                        if in_reasoning {
                            reasoning_token_count += 1;
                        }
                        match decode_stream.step(nt) {
                            Ok(Some(delta)) => {
                                if !emit_delta_blocking(&delta, tx, in_reasoning) {
                                    return Ok(());
                                }
                            }
                            Ok(None) => {}
                            Err(e) => tracing::warn!(
                                error = %e,
                                "stream: decode_stream step failed"
                            ),
                        }
                    }
                }
            }
        }};
    }

    if Some(next_token) == eos_id {
        finish_reason = FinishReason::Stop;
    } else {
        route_token!(next_token);
    }

    for index in 0..max_new.saturating_sub(1) {
        let input = Tensor::new(&[next_token], device)?.unsqueeze(0)?;
        let logits = arch.forward(&input, prompt_tokens.len() + index)?;
        next_token = sample_with_penalty(
            &logits,
            &all_tokens,
            &mut logits_processor,
            &sampling,
            governor.as_mut(),
        )?;
        if Some(next_token) == eos_id {
            finish_reason = FinishReason::Stop;
            break;
        }
        route_token!(next_token);
    }

    if emitted_tool_call && finish_reason == FinishReason::Stop {
        finish_reason = FinishReason::ToolCalls;
    }
    // Close the journal trail (#268).
    tracing::info!(
        prompt_tokens = prompt_tokens.len(),
        completion_tokens = all_tokens.len(),
        reasoning_tokens = reasoning_token_count,
        cached_tokens = reused,
        finish_reason = ?finish_reason,
        "chat_completion (stream): done"
    );
    let _ = tx.blocking_send(InferenceEvent::Finish {
        reason: finish_reason,
        prompt_tokens: prompt_tokens.len() as u32,
        completion_tokens: all_tokens.len() as u32,
        reasoning_tokens: reasoning_token_count,
        cached_tokens: reused as u32,
        timing: Some(FinishTiming {
            prefill_ms: prefill_elapsed.as_millis() as u32,
            decode_ms: decode_start.elapsed().as_millis() as u32,
            prefill_tokens: prompt_tokens.len() as u32,
            phases: None,
        }),
    });
    Ok(())
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn unix_subsec_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    /// A tokenizer in the compat folder reads its generation defaults
    /// from the repo root; any other from its own directory.
    #[test]
    fn sidecars_of_a_compat_tokenizer_are_read_from_the_root() {
        let snap = std::path::Path::new("/c/snapshots/abc");
        assert_eq!(model_dir(&snap.join("tokenizer.json")), snap);
        assert_eq!(
            model_dir(&snap.join("tokenizer-compat/tokenizer.json")),
            snap
        );
        assert_eq!(
            model_dir(&snap.join("other/tokenizer.json")),
            snap.join("other")
        );
    }

    /// A reply is cut to what the cap leaves after the prompt (#430),
    /// and only when there is a cap.
    #[test]
    fn the_reply_budget_fits_the_sequence_cap() {
        assert_eq!(cap_to_sequence(8192, 30000, Some(32768)), 2768);
        assert_eq!(cap_to_sequence(512, 30000, Some(32768)), 512);
        assert_eq!(cap_to_sequence(512, 40000, Some(32768)), 0);
        assert_eq!(cap_to_sequence(8192, 30000, None), 8192);
    }

    /// A model may bound its own concurrency below the host's (#318).
    ///
    /// Capacity is a property of the model as much as the machine. A
    /// dense model amortises its weight reads across a batch; a sparse
    /// MoE does not, because *n* concurrent tokens select up to `10n`
    /// distinct experts — #309 measured eight streams returning 1.73x
    /// the decode of one — and with the experts in host memory that
    /// runs against DDR5 instead of HBM.
    ///
    /// The override has to reach the batch-engine gate, not just the
    /// admission controller. Those are separate readers of the same
    /// number, and a model bounded at 1 while an engine starts with 8
    /// slots is the failure this function exists to prevent.
    /// Vision is advertised from the checkpoint's `vision_config`, and a
    /// qwen4_exp load attaches its tower unless told not to (#314): with
    /// the tower off it must not advertise one.
    #[test]
    fn qwen4_exp_advertises_vision_only_with_its_tower() {
        let config = |model_type: &str| -> serde_json::Value {
            serde_json::from_str(&format!(
                r#"{{"model_type":"{model_type}","image_token_id":5,
                    "vision_config":{{"patch_size":16,"spatial_merge_size":2}}}}"#
            ))
            .unwrap()
        };
        let on = VisionMeta::from_config(&config("qwen4_exp"), true);
        assert!(on.has_vision);
        assert_eq!(on.image_token_id, Some(5));
        assert_eq!(on.image_grid_factor, Some(32));
        assert!(!VisionMeta::from_config(&config("qwen4_exp"), false).has_vision);
        // Other architectures do not depend on the qwen4_exp setting.
        assert!(VisionMeta::from_config(&config("qwen3_5"), false).has_vision);
    }

    #[test]
    fn replica_devices_follow_the_spec_then_the_host() {
        use cortex_core::harness::Replicas;
        fn four() -> usize {
            4
        }
        // Unreplicated: the model's first device, as before #397.
        assert_eq!(replica_devices(None, None, four).unwrap(), [0]);
        assert_eq!(replica_devices(None, Some(&[2, 3]), four).unwrap(), [2]);
        // Per-device: the spec's devices when it names them, else every card.
        let per = Some(&Replicas::PerDevice);
        assert_eq!(replica_devices(per, None, four).unwrap(), [0, 1, 2, 3]);
        assert_eq!(replica_devices(per, Some(&[1, 3]), four).unwrap(), [1, 3]);
        // An explicit list wins over the spec's devices.
        let list = Replicas::Devices(vec![5, 6]);
        assert_eq!(
            replica_devices(Some(&list), Some(&[0]), four).unwrap(),
            [5, 6]
        );
        // Nothing to load on, or a card named twice, is a config error.
        fn none() -> usize {
            0
        }
        assert!(replica_devices(per, None, none).is_err());
        let twice = Replicas::Devices(vec![1, 1]);
        assert!(replica_devices(Some(&twice), None, four).is_err());
    }

    #[test]
    fn a_model_may_lower_max_in_flight_below_the_host() {
        let host = crate::config::AdmissionConfig {
            max_in_flight: 8,
            ..Default::default()
        };

        assert_eq!(admission_with_override(&host, Some(1)).max_in_flight, 1);
        assert_eq!(admission_with_override(&host, Some(4)).max_in_flight, 4);
        // Absent means the host decides, which is every model today.
        assert_eq!(admission_with_override(&host, None).max_in_flight, 8);
        // A model may also ask for more than the host runs; nothing
        // about the number is a ceiling, it is a per-model answer.
        assert_eq!(admission_with_override(&host, Some(16)).max_in_flight, 16);
        // Zero would admit nothing at all. Ignored rather than served.
        assert_eq!(admission_with_override(&host, Some(0)).max_in_flight, 8);

        // Nothing else moves: queue depth, the wait deadline and the
        // per-principal share are how a host treats callers, not a
        // property of the model they asked for.
        let overridden = admission_with_override(&host, Some(1));
        assert_eq!(overridden.max_queue_depth, host.max_queue_depth);
        assert_eq!(overridden.max_wait_secs, host.max_wait_secs);
        assert_eq!(overridden.max_per_principal, host.max_per_principal);
    }
    use super::super::context_limit::ContextProfile;
    use super::{
        ChatCompletionRequest, ChatMessage, MessageContent, apply_effort_kwarg,
        requested_reasoning_budget,
    };

    // ── Reasoning-effort forwarding (#290) ────────────────────────

    fn qwen38_efforts() -> super::super::reasoning_effort::SupportedEfforts {
        super::super::reasoning_effort::SupportedEfforts {
            levels: vec!["low".into(), "medium".into(), "xhigh".into()],
            default: Some("xhigh".into()),
        }
    }

    fn req_with_effort(effort: Option<&str>) -> ChatCompletionRequest {
        let mut extra = serde_json::Map::new();
        if let Some(e) = effort {
            extra.insert("reasoning".into(), serde_json::json!({ "effort": e }));
        }
        ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: MessageContent::Text("hi".into()),
                extra: serde_json::Value::Null,
            }],
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            repetition_penalty: None,
            repeat_last_n: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            extra: serde_json::Value::Object(extra),
        }
    }

    fn effort_in(kwargs: &serde_json::Value) -> Option<String> {
        kwargs
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(str::to_string)
    }

    /// The core of #290: a caller's effort must reach the template. It
    /// never did, so the template always took its own default (`xhigh`)
    /// while the governor truncated at the caller's rung.
    #[test]
    fn a_requested_effort_reaches_the_template() {
        let out = apply_effort_kwarg(
            serde_json::Value::Null,
            &req_with_effort(Some("medium")),
            &qwen38_efforts(),
        );
        assert_eq!(effort_in(&out).as_deref(), Some("medium"));
    }

    /// `high` is not a rung on this model; the template raises on it, so
    /// it must be mapped down rather than passed through.
    #[test]
    fn an_unsupported_effort_is_mapped_to_a_rung_the_template_accepts() {
        let out = apply_effort_kwarg(
            serde_json::Value::Null,
            &req_with_effort(Some("high")),
            &qwen38_efforts(),
        );
        assert_eq!(effort_in(&out).as_deref(), Some("medium"));
    }

    /// Saying nothing must leave the template's own default alone rather
    /// than us choosing one on the model's behalf.
    #[test]
    fn no_requested_effort_leaves_the_template_default_untouched() {
        let out = apply_effort_kwarg(
            serde_json::Value::Null,
            &req_with_effort(None),
            &qwen38_efforts(),
        );
        assert_eq!(effort_in(&out), None);
    }

    /// `none`/`off` is not an effort — it disables thinking upstream.
    /// Forwarding it would make the template raise.
    #[test]
    fn none_is_not_forwarded_as_an_effort() {
        let out = apply_effort_kwarg(
            serde_json::Value::Null,
            &req_with_effort(Some("none")),
            &qwen38_efforts(),
        );
        assert_eq!(effort_in(&out), None);
    }

    /// Unset by default: the model's authors chose the template's
    /// default and we do not override it fleet-wide on a hunch.
    #[test]
    fn no_operator_setting_leaves_preserve_thinking_alone() {
        let out = apply_preserve_thinking_kwarg(serde_json::Value::Null, None);
        assert!(out.get("preserve_thinking").is_none());
        assert!(out.is_null(), "an untouched Null must stay Null");
    }

    /// The A/B knob: an operator can narrow replay to the turn in
    /// progress, or pin full replay, without a rebuild.
    #[test]
    fn an_operator_setting_reaches_the_template() {
        for configured in [true, false] {
            let out = apply_preserve_thinking_kwarg(serde_json::Value::Null, Some(configured));
            assert_eq!(out["preserve_thinking"], serde_json::json!(configured));
        }
    }

    /// A caller that named it has said something specific; the
    /// operator's default must not overwrite it.
    #[test]
    fn a_requested_preserve_thinking_outranks_the_operator() {
        let out = apply_preserve_thinking_kwarg(
            serde_json::json!({ "preserve_thinking": true }),
            Some(false),
        );
        assert_eq!(out["preserve_thinking"], serde_json::json!(true));
    }

    /// It must not clobber the effort kwarg sharing the same object —
    /// both are applied to one `chat_template_kwargs`.
    #[test]
    fn it_preserves_kwargs_already_present() {
        let out = apply_preserve_thinking_kwarg(
            serde_json::json!({ "reasoning_effort": "medium", "custom": 1 }),
            Some(false),
        );
        assert_eq!(out["reasoning_effort"], "medium");
        assert_eq!(out["custom"], 1);
        assert_eq!(out["preserve_thinking"], serde_json::json!(false));
    }

    /// A model whose template has no effort control must be left alone.
    #[test]
    fn a_model_without_rungs_gets_no_effort_kwarg() {
        let out = apply_effort_kwarg(
            serde_json::Value::Null,
            &req_with_effort(Some("medium")),
            &Default::default(),
        );
        assert_eq!(effort_in(&out), None);
    }

    /// The wire surface must serialise as the string cortex logs, so a
    /// journal search joins the two.
    ///
    /// neuron translates `/v1/responses` into a chat request at the
    /// door, and every line after that is emitted by the shared chat
    /// path. Before `wire` was recorded the journal showed
    /// `chat_completion (stream): done` for every request whatever the
    /// surface — worse than omitting the detail, because it asserts
    /// something false about the caller. It cost a real investigation
    /// into why a Responses-configured client "was using chat
    /// completions". It was not.
    #[test]
    fn the_wire_surface_matches_what_cortex_logs() {
        // These strings are load-bearing: `cortex-gateway`'s
        // `log_inbound` emits the same two, so `journalctl | grep
        // openai-responses` spans both services.
        assert_eq!(WireSurface::Chat.as_str(), "openai-chat");
        assert_eq!(WireSurface::Responses.as_str(), "openai-responses");
    }

    /// Effort must not select a *rung's* budget — that was the
    /// guillotine (#290): the model was told to reason at `xhigh` and
    /// cut off at `medium`'s 12,288. The reserve below is not that; it
    /// does not vary with effort.
    #[test]
    fn effort_no_longer_selects_a_rungs_token_budget() {
        let cfg = super::super::reasoning_budget::ReasoningBudgetConfig::default();
        let medium = requested_reasoning_budget(&req_with_effort(Some("medium")), &cfg, 32_768);
        let xhigh = requested_reasoning_budget(&req_with_effort(Some("xhigh")), &cfg, 32_768);
        assert_eq!(medium, xhigh, "the bound must not depend on effort");
        // 12,288 was `medium`'s rung in the cfg this replaced. The
        // literal is the point: if a future change reintroduces a
        // per-effort budget, this is the number it would land on.
        assert_ne!(
            medium,
            Some(12_288),
            "medium must not become a 12288-token guillotine"
        );
        assert_eq!(
            medium,
            Some(32_768 - cfg.answer_reserve_tokens),
            "the bound is the caller's budget less the answer reserve"
        );
    }

    /// The regression this reserve exists to prevent (#223, reopened by
    /// #290): an OpenAI-shaped client cannot send `reasoning.max_tokens`,
    /// so removing the effort→cfg mapping left it with no bound at
    /// all. Qwen3.8-27B then spent the entire 32,768-token budget
    /// thinking and returned no answer — twice, on real sessions.
    #[test]
    fn a_caller_that_names_no_budget_still_keeps_room_to_answer() {
        let cfg = super::super::reasoning_budget::ReasoningBudgetConfig::default();
        let budget = requested_reasoning_budget(&req_with_effort(Some("xhigh")), &cfg, 32_768)
            .expect("an unbounded think block is what broke");
        assert_eq!(budget, 32_768 - cfg.answer_reserve_tokens);
        assert!(
            budget < 32_768,
            "some of the caller's own budget must survive for the answer"
        );
    }

    /// An explicit count is the more specific thing the caller reached
    /// for, so it wins over the reserve in both directions.
    #[test]
    fn an_explicit_max_tokens_still_wins() {
        let cfg = super::super::reasoning_budget::ReasoningBudgetConfig::default();
        let mut req = req_with_effort(None);
        if let serde_json::Value::Object(o) = &mut req.extra {
            o.insert("reasoning".into(), serde_json::json!({ "max_tokens": 500 }));
        }
        assert_eq!(requested_reasoning_budget(&req, &cfg, 32_768), Some(500));

        // Above the reserve-derived value, too — not clamped to it.
        if let serde_json::Value::Object(o) = &mut req.extra {
            o.insert(
                "reasoning".into(),
                serde_json::json!({ "max_tokens": 31_000 }),
            );
        }
        assert_eq!(requested_reasoning_budget(&req, &cfg, 32_768), Some(31_000));
    }

    /// Reserving from a budget too small to think in would emit a stub.
    /// Better to think freely and let the output cap bite.
    #[test]
    fn a_budget_smaller_than_the_reserve_stays_unbounded() {
        let cfg = super::super::reasoning_budget::ReasoningBudgetConfig::default();
        for max_new in [0, 1, cfg.answer_reserve_tokens] {
            assert_eq!(
                requested_reasoning_budget(&req_with_effort(None), &cfg, max_new),
                None,
                "max_new={max_new} must not produce a bound"
            );
        }
        assert_eq!(
            requested_reasoning_budget(&req_with_effort(None), &cfg, cfg.answer_reserve_tokens + 1),
            Some(1),
            "one token above the reserve is the first bounded case"
        );
    }

    /// The operator's escape hatch, and proof the reserve is the only
    /// thing creating a bound.
    #[test]
    fn a_zero_reserve_restores_unbounded_reasoning() {
        let cfg = super::super::reasoning_budget::ReasoningBudgetConfig {
            answer_reserve_tokens: 0,
        };
        assert_eq!(
            requested_reasoning_budget(&req_with_effort(Some("xhigh")), &cfg, 32_768),
            None
        );
    }

    use super::super::sampler::Sampler;
    use super::super::sampling::SamplingParams;
    use super::sample_with_penalty;
    use candle_core::{Device, Tensor};
    use candle_transformers::generation::Sampling;

    /// A resolved `SamplingParams` with everything but the repetition
    /// knobs pinned to a deterministic sampler, so the assertions below
    /// are about the penalty and nothing else.
    fn greedy_with(repeat_penalty: f32, repeat_last_n: usize) -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_p: None,
            top_k: None,
            seed: 0,
            repeat_penalty,
            repeat_last_n,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }

    /// Presence is a *one-time* subtraction for any token already seen,
    /// however often. Frequency scales with the count. These are the
    /// OpenAI semantics, and a client sending `presence_penalty: 1.5`
    /// expecting them must get them.
    /// The sequence penalties alone, as the sampler applies them.
    fn apply_sequence_penalties(
        logits: &candle_core::Tensor,
        history: &[u32],
        presence: f32,
        frequency: f32,
    ) -> candle_core::Result<candle_core::Tensor> {
        let raw = logits.to_vec1::<f32>()?;
        let out = super::super::sampler::Penalties {
            repeat: 1.0,
            repeat_last_n: 0,
            presence,
            frequency,
        }
        .penalised(&raw, history);
        let len = out.len();
        candle_core::Tensor::from_vec(out, len, &candle_core::Device::Cpu)
    }

    #[test]
    fn sequence_penalties_follow_openai_semantics() {
        use candle_core::{Device, Tensor};
        let logits = Tensor::from_vec(vec![0.0f32; 6], 6, &Device::Cpu).unwrap();
        // token 1 appears three times, token 2 once.
        let history = [1u32, 1, 1, 2];

        let p = apply_sequence_penalties(&logits, &history, 1.0, 0.0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(p[1], -1.0, "presence subtracts once regardless of count");
        assert_eq!(p[2], -1.0);
        assert_eq!(p[0], 0.0, "unseen tokens untouched");

        let f = apply_sequence_penalties(&logits, &history, 0.0, 1.0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(f[1], -3.0, "frequency scales with the count");
        assert_eq!(f[2], -1.0);
        assert_eq!(f[0], 0.0);

        // Both together compose additively.
        let b = apply_sequence_penalties(&logits, &history, 0.5, 1.0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(b[1], -3.5);
    }

    /// The whole point: a passage restated far outside `repeat_last_n`
    /// is invisible to the windowed penalty but not to this one. At the
    /// built-in 64-token window inside a 28,672-token think block, that
    /// is every repetition worth catching (#299).
    #[test]
    fn a_repeat_far_outside_the_window_is_still_penalised() {
        use candle_core::{Device, Tensor};
        let logits = Tensor::from_vec(vec![0.0f32; 4], 4, &Device::Cpu).unwrap();
        // token 3 was emitted 5,000 tokens ago and never since.
        let mut history = vec![3u32];
        history.extend(std::iter::repeat_n(0u32, 5_000));

        let windowed = &history[history.len().saturating_sub(64)..];
        assert!(
            !windowed.contains(&3),
            "fixture: the token must be outside the 64-token window"
        );

        let out = apply_sequence_penalties(&logits, &history, 1.5, 0.0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(out[3], -1.5, "sequence-wide penalty still sees it");
    }

    /// Zero on both is exactly a no-op — an operator who sets neither
    /// must get byte-identical behaviour to before this existed.
    #[test]
    fn zero_sequence_penalties_change_nothing() {
        use candle_core::{Device, Tensor};
        let logits = Tensor::from_vec(vec![1.5f32, -2.0, 0.25], 3, &Device::Cpu).unwrap();
        let out = apply_sequence_penalties(&logits, &[0u32, 1, 1], 0.0, 0.0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(out, vec![1.5, -2.0, 0.25]);
    }

    /// Two inlets converge on one field: an explicit token count, or
    /// Anthropic's normalised `budget_tokens`, which translation folds
    /// into the same shape.
    ///
    /// An effort rung deliberately no longer produces a budget (#290).
    /// It used to, and that made effort mean two incompatible things at
    /// once — a prompt instruction to the model, and a guillotine
    /// applied to it. Effort now reaches the model through its own chat
    /// template, where it is a trained control; the governor remains as
    /// a backstop for a caller that asks for a hard cap.
    #[test]
    fn the_reasoning_budget_resolves_from_every_inlet() {
        use cortex_core::openai::{ChatCompletionRequest, MessageContent};
        let cfg = crate::harness::reasoning_budget::ReasoningBudgetConfig::default();
        let req = |extra: serde_json::Value| ChatCompletionRequest {
            model: "m".into(),
            messages: vec![],
            temperature: None,
            top_p: None,
            top_k: None,
            seed: None,
            repetition_penalty: None,
            repeat_last_n: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            extra,
        };
        let _ = MessageContent::Null;

        // Every case below shares one output budget, so the only thing
        // that varies is the caller's reasoning control.
        const OUT: usize = 32_768;
        let reserved = OUT - cfg.answer_reserve_tokens;

        // Explicit count — also the shape Anthropic's `budget_tokens`
        // is normalised into during translation.
        assert_eq!(
            requested_reasoning_budget(
                &req(serde_json::json!({"reasoning": {"max_tokens": 5000}})),
                &cfg,
                OUT
            ),
            Some(5000)
        );
        // An effort rung is NOT a budget (#290). `medium` used to resolve
        // to 12,288 here and force-close the think block at that count —
        // observed twice, to the token, in one agentic session, leaving
        // the model to answer from an unfinished plan. It now falls back
        // to the reserve, like every other caller that names no count.
        assert_eq!(
            requested_reasoning_budget(
                &req(serde_json::json!({"reasoning": {"effort": "medium"}})),
                &cfg,
                OUT
            ),
            Some(reserved)
        );
        // An explicit count still caps, whatever rung was named.
        assert_eq!(
            requested_reasoning_budget(
                &req(serde_json::json!({"reasoning": {"effort": "low", "max_tokens": 999}})),
                &cfg,
                OUT
            ),
            Some(999)
        );
        // No control at all: bounded by the reserve, not unbounded. This
        // is the case pi sends, and the one that returned no answer at
        // all while it was unbounded.
        assert_eq!(
            requested_reasoning_budget(&req(serde_json::json!({})), &cfg, OUT),
            Some(reserved)
        );
        // `none` disables thinking via the template, so the governor
        // never fires; the reserve it reports is harmless either way.
        assert_eq!(
            requested_reasoning_budget(
                &req(serde_json::json!({"reasoning": {"effort": "none"}})),
                &cfg,
                OUT
            ),
            Some(reserved)
        );
    }

    /// The regression: `repetition_penalty` was modelled on the wire and
    /// resolved into `SamplingParams`, then the sampler read a module
    /// constant instead — so the knob was accepted and discarded, which
    /// is the exact defect #271 exists to close.
    #[test]
    fn the_requested_repetition_penalty_reaches_the_sampler() {
        let logits = Tensor::new(&[3.0f32, 2.0], &Device::Cpu).expect("logits");
        let history = [0u32];
        let mut lp = Sampler::from_sampling(0, Sampling::ArgMax);

        // 1.0 disables the penalty: the leading token still wins.
        let plain = sample_with_penalty(&logits, &history, &mut lp, &greedy_with(1.0, 64), None)
            .expect("sample");
        assert_eq!(plain, 0);

        // 2.0 halves the logit of the token already generated, which is
        // enough to hand the sample to its rival.
        let penalised =
            sample_with_penalty(&logits, &history, &mut lp, &greedy_with(2.0, 64), None)
                .expect("sample");
        assert_eq!(
            penalised, 1,
            "a penalty the caller set must change the sample"
        );
    }

    /// `repeat_last_n` bounds how far back the penalty sees — the knob
    /// that matters for a long reasoning block, where a derivation
    /// repeated 500 tokens later sits well outside the 64-token default.
    #[test]
    fn the_penalty_window_bounds_the_history_it_sees() {
        let logits = Tensor::new(&[3.0f32, 2.0], &Device::Cpu).expect("logits");
        // Oldest first: token 1 was generated, then token 0.
        let history = [1u32, 0u32];
        let mut lp = Sampler::from_sampling(0, Sampling::ArgMax);

        // Window of 1 sees only the most recent token (0), penalising it
        // to 1.5 and leaving token 1 at 2.0.
        let narrow = sample_with_penalty(&logits, &history, &mut lp, &greedy_with(2.0, 1), None)
            .expect("sample");
        assert_eq!(narrow, 1);

        // Window of 2 reaches back far enough to penalise token 1 as
        // well (2.0 -> 1.0), so token 0 wins at 1.5.
        let wide = sample_with_penalty(&logits, &history, &mut lp, &greedy_with(2.0, 2), None)
            .expect("sample");
        assert_eq!(wide, 0, "the window must decide what is penalised");
    }

    /// A zero window is the other way to say "no penalty", and must not
    /// slice the history backwards.
    #[test]
    fn a_zero_window_disables_the_penalty() {
        let logits = Tensor::new(&[3.0f32, 2.0], &Device::Cpu).expect("logits");
        let history = [0u32];
        let mut lp = Sampler::from_sampling(0, Sampling::ArgMax);
        let sampled = sample_with_penalty(&logits, &history, &mut lp, &greedy_with(2.0, 0), None)
            .expect("sample");
        assert_eq!(sampled, 0);
    }

    /// Why the serviceability probe shares [`check_vram`] with the
    /// request path rather than re-implementing the floor.
    ///
    /// There is a real band — above the static floor, below the floor
    /// plus activation headroom plus the output reserve's KV — where a
    /// floor-only probe reports `ok` and every request is nonetheless
    /// rejected. Sharing one function means the probe cannot disagree
    /// with the answer the request will get.
    #[test]
    fn floor_alone_is_not_enough_to_call_a_model_servable() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = ContextProfile {
            max_position_embeddings: 131_072,
            kv_bytes_per_token_per_card: 65_536,
            world_size: 2,
        };
        // Comfortably above the floor, so a floor-only check says "fine".
        let free_mb = 3000;
        assert!(free_mb > min_free_vram_mb());

        // The real check disagrees, at the cheapest request there is:
        // the reserve's KV plus activation headroom plus the floor
        // already exceeds what is free.
        assert!(
            check_vram(0, None, free_mb, Some(&profile), &cfg).is_err(),
            "an empty prompt must still be rejected when the output \
             reserve cannot fit"
        );
    }

    /// The same model with room reports servable, so the assertion above
    /// is detecting the condition rather than always failing.
    #[test]
    fn a_model_with_headroom_is_servable() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = ContextProfile {
            max_position_embeddings: 131_072,
            kv_bytes_per_token_per_card: 65_536,
            world_size: 2,
        };
        assert!(check_vram(0, None, 60_000, Some(&profile), &cfg).is_ok());
    }

    /// CPU loads report free VRAM as the `0` sentinel and must not be
    /// judged at all — the host has no per-GPU budget to run out of.
    #[test]
    fn the_cpu_sentinel_is_never_a_rejection() {
        let cfg = crate::config::ContextLimitConfig::default();
        assert!(check_vram(0, None, 0, None, &cfg).is_ok());
    }

    use super::*;

    const IM_START: u32 = 999;

    #[test]
    fn stable_snapshot_cut_lands_after_last_im_start() {
        // ChatML shape: [im_start, "system", ..., im_start, "user",
        // ..., im_start, "assistant", "\n"] — the cut must be one past
        // the final im_start, leaving the volatile "assistant\n" tail
        // outside the snapshot.
        let prompt = [IM_START, 1, 2, 3, IM_START, 4, 5, IM_START, 6, 7];
        assert_eq!(stable_snapshot_cut(&prompt, Some(IM_START)), Some(8));
    }

    #[test]
    fn stable_snapshot_cut_rejects_degenerate_boundaries() {
        // Marker id unknown → no snapshot.
        assert_eq!(stable_snapshot_cut(&[1, 2, 3], None), None);
        // No marker in the prompt → no snapshot.
        assert_eq!(stable_snapshot_cut(&[1, 2, 3], Some(IM_START)), None);
        // Marker is the final token → cut == len leaves nothing to
        // prefill after the snapshot → no snapshot.
        assert_eq!(stable_snapshot_cut(&[1, IM_START], Some(IM_START)), None);
        // Empty prompt.
        assert_eq!(stable_snapshot_cut(&[], Some(IM_START)), None);
    }

    #[test]
    fn check_dense_config_accepts_qwen3() {
        let cfg = r#"{
            "model_type": "qwen3",
            "vocab_size": 151936,
            "architectures": ["Qwen3ForCausalLM"]
        }"#;
        check_dense_config_supported(cfg, "Qwen/Qwen3-1.7B").expect("qwen3 should pass");
    }

    #[test]
    fn check_dense_config_accepts_qwen4_exp() {
        // Qwen3.8-Flash-Next is a new architecture generation rather
        // than a Qwen3 variant, so it has its own model_type and its own
        // arm in `load_arch_dense`. The gate and that match must agree —
        // a type in the supported set with no arm reaches the defensive
        // "unrouted" bail instead of loading.
        let cfg = r#"{
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "text_config": {"hidden_size": 2560}
        }"#;
        check_dense_config_supported(cfg, "Qwen/Qwen3.8-Flash-Next")
            .expect("qwen4_exp should be in the supported set");
    }

    #[test]
    fn check_dense_config_rejects_unsupported_arch_with_clear_message() {
        // Use a deliberately-fake model_type so this test stays
        // meaningful as the supported set grows. (qwen3_5 was the
        // motivating real example but now lives in the supported set
        // as a Stage 8c scaffold.)
        let cfg = r#"{
            "model_type": "fictional_arch_99",
            "architectures": ["FictionalArch99ForCausalLM"]
        }"#;
        let err = check_dense_config_supported(cfg, "Fake/Model-99")
            .expect_err("fictional_arch_99 should be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("unsupported model_type 'fictional_arch_99'"),
            "message should name the rejected type: {msg}"
        );
        assert!(
            msg.contains("Fake/Model-99"),
            "message should echo the model id: {msg}"
        );
        assert!(
            msg.contains("qwen3"),
            "message should list the supported set: {msg}"
        );
    }

    #[test]
    fn check_dense_config_accepts_qwen3_5() {
        // Sanity: Stage 8c scaffold means qwen3_5 deserialises into the
        // supported set. Forward still bails (covered by tests on the
        // architecture module itself), but the dispatch gate must let
        // it through.
        let cfg = r#"{
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"hidden_size": 5120}
        }"#;
        check_dense_config_supported(cfg, "Qwen/Qwen3.6-27B")
            .expect("qwen3_5 should be in the supported set as of Stage 8c scaffold");
    }

    #[test]
    fn check_dense_config_accepts_qwen3_next() {
        // The MoE sibling family (Qwen3-Next-80B-A3B, #92) routes into
        // the same qwen3_5 arch module via Config::from_config_json.
        let cfg = r#"{
            "model_type": "qwen3_next",
            "architectures": ["Qwen3NextForCausalLM"],
            "hidden_size": 2048,
            "num_experts": 512
        }"#;
        check_dense_config_supported(cfg, "Qwen/Qwen3-Next-80B-A3B-Instruct")
            .expect("qwen3_next should be in the supported set (#92)");
    }

    #[test]
    fn check_dense_config_rejects_missing_model_type() {
        let cfg = r#"{ "vocab_size": 1234 }"#;
        let err = check_dense_config_supported(cfg, "anon/no-type")
            .expect_err("missing model_type should be rejected");
        assert!(
            format!("{err}").contains("missing `model_type`"),
            "message should call out the missing field"
        );
    }

    #[test]
    fn check_dense_config_rejects_invalid_json() {
        let err = check_dense_config_supported("not json", "anon/bad-json")
            .expect_err("malformed JSON should be rejected");
        assert!(
            format!("{err:#}").contains("config.json"),
            "message should mention config.json"
        );
    }

    /// A flattened error chain can turn a benign failure into a poison.
    ///
    /// `is_device_fault` is default-true: it poisons unless it sees a
    /// known non-device marker, and those markers live in the *inner*
    /// error. Rebuilding an error as `anyhow!("ctx: {e}")` keeps only the
    /// outermost context, so the marker vanishes and a pre-kernel shape
    /// error is classified as a device fault — poisoning the model and
    /// forcing an unload+reload for nothing. `{e:#}` keeps the chain.
    #[test]
    fn flattened_chain_hides_the_non_device_marker() {
        let inner = anyhow::anyhow!("shape mismatch in broadcast_add, lhs: [1, 32], rhs: [1, 1]");
        let wrapped = anyhow::Error::new(std::io::Error::other(inner.to_string()))
            .context("AssembleKvBatch: leader assembly failed");

        // What the old code produced: outermost context only.
        let flattened = format!("{}", anyhow::anyhow!("TP assemble_kv_batch: {}", wrapped));
        assert!(
            !flattened.contains("shape mismatch"),
            "precondition: flattening drops the marker"
        );
        assert!(
            is_device_fault(&flattened),
            "flattened chain is misread as a device fault"
        );

        // What the fix produces: the whole chain, marker intact.
        let full = format!("{}", anyhow::anyhow!("TP assemble_kv_batch: {:#}", wrapped));
        assert!(
            full.contains("shape mismatch"),
            "chain must survive: {full}"
        );
        assert!(
            !is_device_fault(&full),
            "with the chain intact this is correctly not a device fault"
        );
    }

    #[test]
    fn is_device_fault_rejects_known_non_device_errors() {
        // Shape mismatches happen pre-kernel; device is healthy.
        assert!(!is_device_fault(
            "prefill chunk 0/9: shape mismatch in broadcast_add, lhs: [1, 32, 512, 1024], rhs: [1, 1, 512, 512]"
        ));
        // NaN logits are CPU-side numerical, not driver.
        assert!(!is_device_fault(
            "prefill sample failed; logits unhealthy nan: 248320/248320"
        ));
        // Tokenizer/detokenizer errors are pure host.
        assert!(!is_device_fault("tokenize: invalid utf-8 sequence"));
        assert!(!is_device_fault("detokenize: byte fallback failed"));
        // Missing handle is a dispatch-side bug, not a device fault.
        assert!(!is_device_fault("ForwardLogits: no model for handle 42"));
        // DecodeStream errors during SSE are not device faults.
        assert!(!is_device_fault(
            "decode_stream step failed: invalid prefix"
        ));
    }

    #[test]
    fn is_device_fault_defaults_to_poisoning() {
        // Unknown errors default to "poison" — better to over-reject
        // than to keep serving from a corrupted context.
        assert!(is_device_fault("some unrecognised candle error"));
        // Real driver faults — these strings come from cudarc's
        // DriverError Display impl and we want them to poison.
        assert!(is_device_fault(
            "leader forward failed: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"
        ));
        assert!(is_device_fault(
            "DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, \"an illegal memory access was encountered\")"
        ));
    }

    /// Phase 1 of plan-source-aware-loader: harness must resolve each
    /// configured scheme to its own endpoint+cache, and reject schemes
    /// the operator hasn't configured with a useful error.
    #[test]
    fn hf_api_for_routes_per_scheme() {
        use crate::config::{CandleHarnessConfig, SourceConfig};
        use std::collections::HashMap;

        let mut sources = HashMap::new();
        sources.insert(
            "huggingface".to_string(),
            SourceConfig {
                endpoint: "https://huggingface.example.org".into(),
                auth_env: None,
                cache_dir: Some(std::path::PathBuf::from("/tmp/hf-cache")),
            },
        );
        sources.insert(
            "helexa".to_string(),
            SourceConfig {
                endpoint: "https://registry.helexa.example.ai".into(),
                auth_env: None,
                cache_dir: Some(std::path::PathBuf::from("/tmp/helexa-cache")),
            },
        );
        let cfg = CandleHarnessConfig {
            sources,
            default_source: Some("huggingface".into()),
            ..Default::default()
        };
        let harness = CandleHarness::new("http://localhost:13131".into(), &cfg);

        // Both configured schemes build cleanly.
        harness
            .hf_api_for("huggingface")
            .expect("huggingface scheme should build");
        harness
            .hf_api_for("helexa")
            .expect("helexa scheme should build");

        // Unknown scheme errors with a message that names the configured
        // set so the operator can act on it.
        let err = harness
            .hf_api_for("does-not-exist")
            .expect_err("unknown scheme should error");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("does-not-exist") && msg.contains("huggingface") && msg.contains("helexa"),
            "error must list configured schemes: {msg}"
        );

        assert_eq!(harness.default_source_scheme(), "huggingface");
    }

    /// #20: a model mid-auto-recovery — registry slot absent during
    /// the unload→reload window — must stay listed in `list_models`
    /// as `recovering`, carrying its trigger-time snapshot, so cortex
    /// holds the route instead of reporting it evicted/unknown.
    #[tokio::test]
    async fn list_models_includes_recovering_models() {
        use crate::config::CandleHarnessConfig;

        let cfg = CandleHarnessConfig::default();
        let harness = CandleHarness::new("http://localhost:13131".into(), &cfg);
        harness.recovering.write().await.insert(
            "Qwen/Qwen3.6-27B".to_string(),
            RecoveringSnapshot {
                devices: vec![0, 1],
                capabilities: vec!["text".into(), "vision".into()],
            },
        );

        let models = harness.list_models().await.expect("list_models");
        let entry = models
            .iter()
            .find(|m| m.id == "Qwen/Qwen3.6-27B")
            .expect("recovering model must remain listed");
        assert_eq!(entry.status, "recovering");
        assert_eq!(entry.devices, vec![0, 1]);
        assert_eq!(
            entry.capabilities,
            vec!["text".to_string(), "vision".to_string()]
        );
    }

    /// Operator with only `hf_cache` set (no `sources` table) still
    /// gets a working `huggingface` source pointed at HF.
    #[test]
    fn hf_api_for_synthesises_huggingface_from_legacy_hf_cache() {
        use crate::config::CandleHarnessConfig;

        let cfg = CandleHarnessConfig {
            hf_cache: Some(std::path::PathBuf::from("/archive3/llm-cache")),
            ..Default::default()
        };
        let harness = CandleHarness::new("http://localhost:13131".into(), &cfg);
        harness
            .hf_api_for("huggingface")
            .expect("synth huggingface source should build");
        assert_eq!(harness.default_source_scheme(), "huggingface");
    }

    #[test]
    fn expand_image_pad_replaces_single_token_with_n_copies() {
        // Mimics the chat template's output: each image emits
        // [vision_start, image_pad, vision_end]. After expansion
        // with 3 patches/image we want
        // [vision_start, pad×3, vision_end].
        let pad = 248056_u32;
        let vstart = 248053_u32;
        let vend = 248054_u32;
        let input = vec![1, vstart, pad, vend, 2];
        let out = expand_image_pad_tokens(&input, pad, &[3]).unwrap();
        assert_eq!(out, vec![1, vstart, pad, pad, pad, vend, 2]);
    }

    #[test]
    fn expand_image_pad_handles_multiple_images() {
        let pad = 248056_u32;
        // Two images in one prompt; first gets 2 patches, second 3.
        let input = vec![pad, 99, pad];
        let out = expand_image_pad_tokens(&input, pad, &[2, 3]).unwrap();
        assert_eq!(out, vec![pad, pad, 99, pad, pad, pad]);
    }

    #[test]
    fn expand_image_pad_errors_on_count_mismatch() {
        let pad = 248056_u32;
        // Prompt has 2 pad tokens but caller supplied 3 images.
        let input = vec![pad, 99, pad];
        let err = expand_image_pad_tokens(&input, pad, &[2, 3, 4]).unwrap_err();
        assert!(format!("{err:#}").contains("emitted the wrong number"));
    }

    #[test]
    fn expand_image_pad_passes_through_when_no_images() {
        let pad = 248056_u32;
        let input = vec![1, 2, 3];
        let out = expand_image_pad_tokens(&input, pad, &[]).unwrap();
        assert_eq!(out, input);
    }

    /// `request_has_images` is the gate that routes both the
    /// non-streaming (`chat_completion`) and streaming
    /// (`inference_stream`, Stage C1) paths to the vision-aware
    /// prefill. Exercise the three shapes it must distinguish: plain
    /// text, a text-only content-parts array, and a parts array
    /// carrying an `image_url`.
    #[test]
    fn request_has_images_detects_image_url_parts() {
        let text_only: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();
        assert!(!request_has_images(&text_only));

        let parts_text_only: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hello"}
            ]}],
        }))
        .unwrap();
        assert!(!request_has_images(&parts_text_only));

        let with_image: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}}
            ]}],
        }))
        .unwrap();
        assert!(request_has_images(&with_image));
    }

    /// The vision pre-flight guard rejects a prefill whose estimated
    /// footprint exceeds free VRAM (so a doomed request fails clean
    /// instead of OOM-hanging the TP collective), passes one that fits,
    /// and is skipped on the CPU sentinel.
    #[test]
    fn vision_prefill_guard_behaviour() {
        // CPU sentinel (vram_free_mb == 0) is always allowed.
        assert!(validate_vision_prefill(10_000_000, 0).is_ok());

        // A clearly-oversized prompt against tiny free VRAM is rejected
        // for any non-degenerate config (default: 2000 base + 500/1k).
        assert!(matches!(
            validate_vision_prefill(10_000_000, 50),
            Err(InferenceError::InsufficientVram { .. })
        ));

        // With defaults, the agent-0-sized 12,960-token prompt that
        // OOM'd single-shot fits the estimate at ~12 GB free (2000 +
        // 12960*500/1000 = 8480 MiB) — the chunked prefill handles it,
        // so the guard must NOT reject it.
        assert!(validate_vision_prefill(12_960, 12_445).is_ok());
    }

    // ── #65: request-time length-aware VRAM backstop (text prefill) ──

    /// A beast-like profile: 16 full-attn layers, 4 kv heads, head_dim
    /// 256, f16, TP=2 → 32 KiB/token/card (same numbers as the
    /// `context_limit` unit tests). At defaults this makes the
    /// length-aware footprint `(prompt_len + 8192)/32 + 2048 + 1500` MiB
    /// per card.
    fn backstop_profile() -> super::super::context_limit::ContextProfile {
        super::super::context_limit::ContextProfile {
            max_position_embeddings: 262_144,
            kv_bytes_per_token_per_card: super::super::context_limit::kv_bytes_per_token(
                16, 4, 256, 2, 2,
            ),
            world_size: 2,
        }
    }

    /// Regression, observed live 2026-08-15. With the KV gate enabled,
    /// free VRAM is *supposed* to sit near zero while long sequences are
    /// resident — that is admission working, not the node dying. The
    /// probe used to read that as `insufficient_vram`, and cortex acted
    /// on it: `skipping loaded-but-unservable` → `evicting model` →
    /// eviction 404s → cold-load → proxy anyway. It only survived because
    /// the eviction *failed*; a successful one would have unloaded the
    /// flagship model out from under a live session.
    #[test]
    fn saturated_model_with_a_budget_is_still_servable() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();

        // beast mid-session: budget published, live free VRAM squeezed to
        // 2726 MiB by the KV of the sequences currently running.
        let s = servability_from(4_713, 2_726, Some(&profile), &cfg)
            .expect("a model with a budget has an opinion");
        assert!(
            s.ok,
            "saturated-but-serving must not report unservable: {:?}",
            s.reason
        );
        assert!(s.reason.is_none());
    }

    /// Without a budget the gate cannot answer, so the live-VRAM question
    /// stands — which is the case #245 was written for: VRAM eaten by
    /// something *outside* neuron, which no reservation accounting sees.
    #[test]
    fn without_a_budget_the_live_vram_check_still_applies() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();

        let starved = servability_from(0, 2_726, Some(&profile), &cfg).expect("has an opinion");
        assert!(!starved.ok, "no budget + no VRAM must still be unservable");
        assert_eq!(starved.reason.as_deref(), Some("insufficient_vram"));

        let healthy = servability_from(0, 40_000, Some(&profile), &cfg).expect("has an opinion");
        assert!(healthy.ok);
    }

    /// A harness with default config — enough for the gate tests, which
    /// touch no device, no network and no model.
    fn test_harness() -> Arc<CandleHarness> {
        CandleHarness::new(
            "http://localhost:13131".into(),
            &crate::config::CandleHarnessConfig::default(),
        )
    }

    /// #255: concurrent loads of the SAME model must serialise.
    ///
    /// The failure this prevents: five callers each passed a
    /// check-then-act membership test, each spawned its own rank-1 TP
    /// worker, and five copies of one shard exhausted the card. The gate
    /// is what makes the second caller wait rather than start.
    #[tokio::test]
    async fn same_model_loads_serialise() {
        let h = test_harness();
        let a = h.load_gate("Qwen/Qwen3.8-27B").await;
        let b = h.load_gate("Qwen/Qwen3.8-27B").await;
        assert!(
            Arc::ptr_eq(&a, &b),
            "the same model id must yield the same gate, or callers cannot contend"
        );

        let held = a.lock().await;
        let waiter = tokio::spawn(async move {
            let _g = b.lock().await;
            true
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            !waiter.is_finished(),
            "a second load of the same model must wait, not proceed"
        );
        drop(held);
        assert!(
            waiter.await.unwrap(),
            "it must proceed once the first is done"
        );
    }

    /// ...but loading one model must NOT block loading another. A single
    /// global load lock would serialise every cold-load on the node
    /// behind whichever model got there first.
    #[tokio::test]
    async fn different_models_do_not_block_each_other() {
        let h = test_harness();
        let a = h.load_gate("Qwen/Qwen3.8-27B").await;
        let b = h.load_gate("Tongyi-MAI/Z-Image-Turbo").await;
        assert!(
            !Arc::ptr_eq(&a, &b),
            "different model ids must have independent gates"
        );

        let _held = a.lock().await;
        // The other model's gate must be free right now.
        assert!(
            b.try_lock().is_ok(),
            "holding one model's load gate must not block another model's load"
        );
    }

    /// The #257 session, in numbers. beast's TP-2 27B loaded with ~9286 MiB
    /// free per card; a 67,881-token turn is what got a 503 while two like
    /// it were resident.
    ///
    /// Note what the prefix-cache subtraction costs: two such turns need
    /// 4754 MiB and the budget is 4714, so this card now admits ONE at a
    /// time and queues the second. Live, two did coexist — because the
    /// cache held ~433 MiB of its 1024 MiB entitlement at that moment, not
    /// all of it. Reserving the configured budget rather than the current
    /// usage is the conservative direction on purpose: over-admitting
    /// re-creates the OOM this issue is about, while over-reserving only
    /// queues a request that is still served. Making the cache evict
    /// snapshots to admit a sequence — rather than the two silently
    /// competing — is the natural follow-up.
    #[test]
    fn kv_budget_prices_a_long_context_session() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = super::super::context_limit::ContextProfile {
            max_position_embeddings: 262_144,
            kv_bytes_per_token_per_card: 32_768,
            world_size: 2,
        };
        // 9286 − 2048 activation − 1500 floor − 1024 prefix cache
        let budget = kv_budget_mb(9_286, &cfg, 1_024);
        assert_eq!(budget, 4_714);

        let per_seq = kv_reservation_mb(67_881, None, Some(&profile), &cfg);
        // (67_881 + 8_192) * 32_768 / 1 MiB
        assert_eq!(per_seq, 2_377);

        // The invariant that actually matters: a single long turn is
        // servable, so it queues rather than being refused outright as
        // KvUnservable. That is the difference between the session
        // surviving and being discarded.
        assert!(
            per_seq <= budget,
            "one long turn must fit the budget: {per_seq} vs {budget}"
        );
        assert!(
            per_seq * 2 > budget,
            "two must not both be admitted once the cache is reserved"
        );
    }

    /// With the prefix cache disabled, its MiB return to the sequence
    /// budget — the operator's lever if they would rather have concurrency
    /// than cache hits.
    #[test]
    fn disabling_the_prefix_cache_returns_its_budget() {
        let cfg = crate::config::ContextLimitConfig::default();
        assert_eq!(kv_budget_mb(9_286, &cfg, 0), 5_738);
        assert_eq!(kv_budget_mb(9_286, &cfg, 1_024), 4_714);
    }

    /// No context profile (or a zero-KV one) leaves the request unpriced, so
    /// the gate stays out of the way rather than admitting on a bogus zero.
    #[test]
    fn unpriced_without_profile() {
        let cfg = crate::config::ContextLimitConfig::default();
        assert_eq!(kv_reservation_mb(50_000, None, None, &cfg), 0);
    }

    /// The gate can only be as honest as the number it is given (#278).
    /// A request declaring a large budget must reserve for it, or it is
    /// admitted against KV it will go on to occupy unaccounted.
    #[test]
    fn the_reservation_follows_the_declared_output_budget() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();
        let default_budget = kv_reservation_mb(1_000, None, Some(&profile), &cfg);
        let declared_small = kv_reservation_mb(1_000, Some(1_024), Some(&profile), &cfg);
        let declared_large = kv_reservation_mb(1_000, Some(32_768), Some(&profile), &cfg);
        assert!(
            declared_large > default_budget,
            "a 32k-token request must reserve more than the 8k default"
        );
        assert!(
            declared_small < default_budget,
            "a request asking for less must not be charged the reserve"
        );
        let degenerate = super::super::context_limit::ContextProfile {
            max_position_embeddings: 262_144,
            kv_bytes_per_token_per_card: 0,
            world_size: 1,
        };
        assert_eq!(kv_reservation_mb(50_000, None, Some(&degenerate), &cfg), 0);
    }

    /// A card with less free VRAM than the fixed reserves yields a zero
    /// budget rather than underflowing into a huge one.
    #[test]
    fn budget_saturates_at_zero() {
        let cfg = crate::config::ContextLimitConfig::default();
        assert_eq!(kv_budget_mb(100, &cfg, 1_024), 0);
    }

    /// A prompt under the cap with ample free VRAM passes; the same
    /// prompt over the cap is `PromptTooLong` before any VRAM math.
    #[test]
    fn validate_request_cap_and_fit() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();
        // Under cap, 40 GB free → fits.
        assert!(validate_request(8_000, 40_000, 100_000, Some(&profile), &cfg).is_ok());
        // Over the cap → PromptTooLong, independent of VRAM.
        assert!(matches!(
            validate_request(100_001, 40_000, 100_000, Some(&profile), &cfg),
            Err(InferenceError::PromptTooLong { .. })
        ));
    }

    /// The CPU sentinel (`vram_free_mb == 0`) skips every VRAM check,
    /// including the new length-aware one — host RAM is the OOM killer's
    /// problem, not this guard's.
    #[test]
    fn validate_request_cpu_sentinel_skips_vram() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();
        assert!(validate_request(1_000_000, 0, 2_000_000, Some(&profile), &cfg).is_ok());
    }

    /// The static floor remains a backstop: free VRAM below
    /// `min_free_vram_mb()` is rejected before the length-aware estimate
    /// even runs (so `required_mb` is the floor, not the KV footprint).
    #[test]
    fn validate_request_static_floor_still_binds() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();
        assert!(matches!(
            validate_request(10, 800, 100_000, Some(&profile), &cfg),
            Err(InferenceError::InsufficientVram {
                free_mb: 800,
                required_mb: 1500
            })
        ));
    }

    /// A model with no captured profile (non-qwen3_5 arch) has no
    /// length-aware physics to apply, so it rides only the static floor —
    /// a fitting prompt with VRAM above the floor passes.
    #[test]
    fn validate_request_no_profile_rides_floor() {
        let cfg = crate::config::ContextLimitConfig::default();
        assert!(validate_request(500_000, 5_000, 1_000_000, None, &cfg).is_ok());
    }

    /// The #65 acceptance scenario, re-pointed at where the guard now
    /// lives (#257).
    ///
    /// #65 protected against a cap derived from *polled* free VRAM being
    /// applied when free VRAM had since tightened — the length-aware
    /// backstop caught the over-footprint prompt with a clean
    /// `InsufficientVram` instead of an OOM-poisoned context.
    ///
    /// That protection is now the admission KV gate, and the staleness it
    /// guarded against is structurally gone: the budget is fixed when the
    /// model loads rather than re-read from a live poll, so it cannot
    /// disagree with itself between poll and request. What remains to
    /// prove is that an over-footprint prompt is still refused — and that
    /// the same prompt on an ample card still passes, so the guard bites
    /// only when VRAM is genuinely short.
    #[tokio::test]
    async fn oversized_footprint_is_refused_by_the_kv_gate() {
        let cfg = crate::config::ContextLimitConfig::default();
        let profile = backstop_profile();

        let limit =
            super::super::context_limit::derive_limit(&profile, 40_000, 800.0, None, 0, &cfg);
        let cap = limit.input.expect("input budget derived");
        assert_eq!(cap, 87_040);

        // (87_040 + 8_192) tokens × 32 KiB / 1 MiB
        let footprint = kv_reservation_mb(cap, None, Some(&profile), &cfg);
        assert_eq!(footprint, 2_976);

        // `validate_request` keeps the cap and the static floor. It no
        // longer opines on the footprint — checking it there would reject
        // pre-admission, which is exactly the behaviour #257 removed.
        assert!(validate_request(cap, 40_000, cap, Some(&profile), &cfg).is_ok());
        assert!(validate_request(cap, 5_000, cap, Some(&profile), &cfg).is_ok());
        assert!(matches!(
            validate_request(cap + 1, 40_000, cap, Some(&profile), &cfg),
            Err(InferenceError::PromptTooLong { .. })
        ));

        let admission_cfg = crate::config::AdmissionConfig::default();

        // Loaded with 40 GB free: budget 35_428 MiB, the prompt fits.
        let ample = crate::harness::admission::AdmissionController::new(&admission_cfg);
        ample.set_kv_budget_mb(kv_budget_mb(40_000, &cfg, 1_024));
        assert_eq!(ample.kv_budget_mb(), 35_428);
        assert!(ample.enter_with_kv(None, footprint).await.is_ok());

        // Loaded with 5 GB free: budget 428 MiB. The prompt exceeds the
        // whole budget, so it is refused immediately as unservable rather
        // than queued against a wait that could never satisfy it.
        let tight = crate::harness::admission::AdmissionController::new(&admission_cfg);
        tight.set_kv_budget_mb(kv_budget_mb(5_000, &cfg, 1_024));
        assert_eq!(tight.kv_budget_mb(), 428);
        match tight.enter_with_kv(None, footprint).await {
            Err(crate::harness::admission::AdmissionRejection::KvUnservable {
                required_mb,
                budget_mb,
            }) => assert_eq!((required_mb, budget_mb), (2_976, 428)),
            other => panic!("expected KvUnservable, got {other:?}"),
        }
    }

    // ── Tool-call body parsing ───────────────────────────────────────

    fn weather_schemas() -> ToolSchemas {
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "metric": {"type": "boolean"}
                        }
                    }
                }
            }]
        }))
        .unwrap();
        build_tool_schemas(&req)
    }

    #[test]
    fn parses_json_tool_call_body() {
        let body = r#"{"name": "get_weather", "arguments": {"city": "Brno"}}"#;
        let (id, name, args) = parse_tool_call_body(body, 0, &ToolSchemas::new()).expect("parsed");
        assert!(id.starts_with("call_"));
        assert_eq!(name, "get_weather");
        assert_eq!(args, r#"{"city":"Brno"}"#);
    }

    #[test]
    fn parses_qwen_xml_tool_call_with_schema_coercion() {
        // The exact shape Qwen3.6-27B emitted on the live fleet.
        let body = "\n<function=get_weather>\n<parameter=city>\nBrno\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n";
        let (_, name, args) = parse_tool_call_body(body, 1, &weather_schemas()).expect("parsed");
        assert_eq!(name, "get_weather");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        // string stays a string; integer + boolean are coerced per schema.
        assert_eq!(v["city"], "Brno");
        assert_eq!(v["days"], 3);
        assert_eq!(v["metric"], true);
        assert!(v["days"].is_number());
        assert!(v["metric"].is_boolean());
    }

    #[test]
    fn qwen_xml_without_schema_sniffs_types() {
        let body = "<function=f>\n<parameter=n>\n42\n</parameter>\n<parameter=s>\nhello\n</parameter>\n</function>";
        let (_, name, args) = parse_tool_call_body(body, 0, &ToolSchemas::new()).expect("parsed");
        assert_eq!(name, "f");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["n"], 42); // sniffed to number
        assert_eq!(v["s"], "hello"); // un-JSON-parseable → string
    }

    /// The shape Qwen3.8-27B emitted on helexa.ai on 2026-08-29: it
    /// tagged the function itself as a parameter, so there is no
    /// `<function=` anywhere. Strict parsing returned None and the whole
    /// block was re-emitted as text — the user's answer to "what's the
    /// best hardware to run X on?" was a screenful of raw markup.
    #[test]
    fn recovers_a_tool_call_that_tagged_the_function_as_a_parameter() {
        let body = concat!(
            "<parameter=web_search>",
            " <parameter=query> \"Qwen3.8 Flash Next\" hardware GPU </parameter>",
            " </function>"
        );
        let mut schemas = ToolSchemas::new();
        let mut params = std::collections::HashMap::new();
        params.insert("query".to_string(), "string".to_string());
        schemas.insert("web_search".to_string(), params);

        let (_, name, args) = parse_tool_call_body(body, 0, &schemas).expect("recovered");
        assert_eq!(name, "web_search");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["query"], "\"Qwen3.8 Flash Next\" hardware GPU");
        // The promoted name must not also appear as an argument.
        assert!(
            v.get("web_search").is_none(),
            "the pseudo-parameter carrying the function name is not a parameter"
        );
    }

    /// The recovery only promotes a name the request actually offered.
    /// Without that guard any `<parameter=x>` would mint a function call,
    /// and a model rambling in angle brackets would start invoking tools.
    #[test]
    fn does_not_invent_a_function_from_an_unknown_parameter() {
        let body = "<parameter=not_a_tool> <parameter=query> hi </parameter>";
        let mut schemas = ToolSchemas::new();
        schemas.insert("web_search".to_string(), std::collections::HashMap::new());
        assert!(parse_tool_call_body(body, 0, &schemas).is_none());
    }

    /// A well-formed call must not be affected by the recovery path.
    #[test]
    fn well_formed_call_still_takes_the_function_branch() {
        let body = "<function=web_search>\n<parameter=query>\nrust\n</parameter>\n</function>";
        let mut schemas = ToolSchemas::new();
        let mut params = std::collections::HashMap::new();
        params.insert("query".to_string(), "string".to_string());
        schemas.insert("web_search".to_string(), params);
        let (_, name, args) = parse_tool_call_body(body, 0, &schemas).expect("parsed");
        assert_eq!(name, "web_search");
        assert_eq!(args, r#"{"query":"rust"}"#);
    }

    #[test]
    fn unparseable_tool_call_body_returns_none() {
        // Neither JSON nor a `<function=…>` block — caller re-emits as text.
        assert!(parse_tool_call_body("just some prose", 0, &ToolSchemas::new()).is_none());
    }

    #[test]
    fn coerce_falls_back_to_string_on_type_mismatch() {
        use serde_json::Value;
        // Declared integer but value isn't numeric → keep as string,
        // never drop the argument.
        assert_eq!(
            coerce_param_value("not-a-number", Some("integer")),
            Value::String("not-a-number".into())
        );
        assert_eq!(
            coerce_param_value("Brno", Some("string")),
            Value::String("Brno".into())
        );
        assert_eq!(
            coerce_param_value("true", Some("boolean")),
            Value::Bool(true)
        );
    }

    #[test]
    fn prompt_opens_reasoning_tracks_marker_state() {
        let pair = ReasoningTokenPair {
            open_id: 100,
            close_id: 101,
            open_text: "<think>".into(),
            close_text: "</think>".into(),
        };
        // Generation prompt ends with an unclosed <think> (Qwen3.6).
        assert!(prompt_opens_reasoning(&[1, 2, 100], Some(&pair)));
        // A complete <think>…</think> in history leaves us closed.
        assert!(!prompt_opens_reasoning(&[100, 5, 101, 7], Some(&pair)));
        // Last marker wins: closed then reopened at the prompt tail.
        assert!(prompt_opens_reasoning(&[100, 101, 100], Some(&pair)));
        // No markers → closed.
        assert!(!prompt_opens_reasoning(&[1, 2, 3], Some(&pair)));
        // Non-reasoning model (no pair) → always false.
        assert!(!prompt_opens_reasoning(&[100], None));
    }

    #[test]
    fn render_failure_with_tools_errors_instead_of_silent_fallback() {
        // A template that always raises — stands in for the real
        // incompatibilities (system-message position, tool_call arg
        // shape) that made neuron silently drop tools.
        let bad = "{{ raise_exception('boom') }}";

        // Tools present → must surface as an error, never a tool-less
        // fallback prompt.
        let with_tools: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "x"}}]
        }))
        .unwrap();
        let err = build_prompt_for_request(Some(bad), &with_tools, &Default::default(), None)
            .unwrap_err();
        assert!(matches!(err, InferenceError::TemplateRenderFailed { .. }));

        // No tools → falling back is harmless, so it stays Ok.
        let no_tools: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert!(build_prompt_for_request(Some(bad), &no_tools, &Default::default(), None).is_ok());
    }
}
