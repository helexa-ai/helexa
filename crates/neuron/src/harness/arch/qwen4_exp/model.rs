//! `qwen4_exp` end to end: embeddings in, logits out.
//!
//! ```text
//! input_ids ─ embed_tokens ─► x [B,T,2560]
//!                              │  repeated hc_count times
//!                              ▼
//!                            h [B,T,10240]   four identical streams
//!                              │
//!                            48 decoder layers   (PLE joins at layer 1)
//!                              │
//!                            hyper_connection_mixer   collapses 4 → 1
//!                              ▼
//!                            lm_head
//! ```
//!
//! Three things about this shape are unlike every other model we serve,
//! and all three are visible in the checkpoint rather than inferred:
//!
//! 1. **The residual between layers is `hidden_size * hc_count` wide**,
//!    initialised as four copies of the token embedding.
//! 2. **There is no `model.norm`.** The index has
//!    `hyper_connection_mixer.{hc_norm, input_mix_weight_down,
//!    input_mix_weight_up}` and nothing else before `lm_head`, so the
//!    mixer's own `hc_norm` is the only normalisation the logits see.
//!    It also has **no `block_inject_weight`** — it collapses the
//!    streams rather than scattering back into them.
//! 3. **The n-gram embedding is computed once per step, not per
//!    layer.** It depends only on the input ids, and exactly one layer
//!    consumes it.
//!
//! The weights hang off two different roots: everything structural is
//! under `model.language_model`, but `lm_head` is at the top level.
//!
//! See `doc/qwen4_exp-port-spec.md`.

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::Embedding;
use candle_nn::var_builder::ShardedVarBuilder;
use std::sync::Arc;

use crate::harness::arch::qwen3_5::proj::{Proj, load_proj};
use crate::harness::arch::qwen3_5::rope::{self, RotaryEmbedding};
use crate::harness::arch::qwen3_5::vision::{VisionConfig, VisionTower};
use crate::harness::sampler::{GreedyPick, Next};

use super::config::{Config, TextConfig};
use super::decoder::DecoderLayer;
use super::hyper::HyperConnection;
use super::ple::{MmapNGramTable, NGramHasher, NGramTable, ShardedNGramTable};
use crate::harness::arch::phase_probe::PhaseProbe;
use crate::harness::arch::snapshot::{KvCacheSnapshot, PleSnapshot};

/// The hashed n-gram lookup, hoisted to the model because it is a
/// function of the input ids alone.
struct NGramEmbedding {
    hasher: NGramHasher,
    table: Box<dyn NGramTable>,
    heads: usize,
    head_dim: usize,
    /// The previous `ngram_size - 1` ids per batch row, so a decode step
    /// hashes the same n-grams a prefill would. Upstream keeps this as a
    /// `(B, 2)` "conv state" on the PLE layer; here it is what it is —
    /// token ids, not activations.
    carried: Vec<Vec<i64>>,
}

impl NGramEmbedding {
    /// `[B, T, heads * head_dim]` for this step's ids.
    fn forward(&mut self, ids: &[Vec<i64>], device: &Device, dtype: DType) -> Result<Tensor> {
        let seq_len = ids.first().map_or(0, Vec::len);
        if self.carried.len() != ids.len() {
            self.carried = vec![Vec::new(); ids.len()];
        }
        let mut rows = Vec::with_capacity(ids.len());
        for (row, step) in ids.iter().enumerate() {
            let mut history = self.carried[row].clone();
            history.extend_from_slice(step);
            let per_position = self.hasher.rows(&history, step.len())?;
            let flat: Vec<i64> = per_position.into_iter().flatten().collect();
            rows.push(
                self.table
                    .gather(&flat)?
                    .reshape((step.len(), self.heads * self.head_dim))?,
            );
            // Keep only what the next step's shifts can still reach.
            let keep = self.hasher.context_len().min(history.len());
            self.carried[row] = history[history.len() - keep..].to_vec();
        }
        let stacked = Tensor::stack(&rows, 0)?
            .to_dtype(dtype)?
            .to_device(device)?;
        debug_assert_eq!(stacked.dims()[1], seq_len);
        Ok(stacked)
    }

    /// The carried ids, for a prefix snapshot. Two integers per batch
    /// row — small, but they decide which n-grams the next token
    /// hashes, so a restore that forgets them silently addresses the
    /// wrong rows of a 320-million-row table.
    fn snapshot(&self) -> Vec<Vec<i64>> {
        self.carried.clone()
    }

    fn restore(&mut self, carried: &[Vec<i64>]) {
        self.carried = carried.to_vec();
    }

    /// The ids batch row 0 would carry after `ids` more from `before`.
    #[cfg(feature = "strata-kernels")]
    fn carried_after(&self, before: &[Vec<i64>], ids: &[i64]) -> Vec<Vec<i64>> {
        let mut history = before.first().cloned().unwrap_or_default();
        history.extend_from_slice(ids);
        let keep = self.hasher.context_len().min(history.len());
        vec![history[history.len() - keep..].to_vec()]
    }

    #[cfg(feature = "strata-kernels")]
    /// One decode token of batch row 0, on the host: hashes it against
    /// the carried ids and dequantises its rows into `out`
    /// (`heads * head_dim` f32), advancing the carried ids as
    /// [`Self::forward`] would.
    fn step_into(&mut self, id: i64, out: &mut [f32]) -> Result<()> {
        if self.carried.is_empty() {
            self.carried.push(Vec::new());
        }
        let mut history = self.carried[0].clone();
        history.push(id);
        let rows: Vec<i64> = self
            .hasher
            .rows(&history, 1)?
            .into_iter()
            .flatten()
            .collect();
        self.table.gather_into(&rows, out)?;
        let keep = self.hasher.context_len().min(history.len());
        self.carried[0] = history[history.len() - keep..].to_vec();
        Ok(())
    }

    fn reset(&mut self) {
        for row in &mut self.carried {
            row.clear();
        }
    }
}

pub struct Qwen4ExpForCausalLM {
    /// `None` once the native engine holds the only copy (#433).
    embed_tokens: Option<Embedding>,
    layers: Vec<DecoderLayer>,
    /// `hyper_connection_mixer` — `use_combine = false`, so it collapses
    /// rather than scatters, and there is no final norm beside it. `None`
    /// in a model built from its GGUF, whose engine holds its own.
    mixer: Option<HyperConnection>,
    /// `None` once the native engine, holding its own, is the only path.
    lm_head: Option<Proj>,
    ngram: Option<NGramEmbedding>,
    rotary: Arc<RotaryEmbedding>,
    hc_count: usize,
    /// The native kernel set compiled for this model's shape, if any.
    geometry: Option<super::config::Geometry>,
    device: Device,
    dtype: DType,
    /// Every cached position's place on the three M-RoPE axes, `(3, n)`
    /// u32, once the sequence holds an image (#314). `None` while every
    /// position's place is its own index, which is all text-only needs.
    mrope: Option<Tensor>,
    /// How far an image moved the text axis: text after it sits at
    /// `index + rope_delta` on all three axes (negative, since an image's
    /// tokens share positions).
    rope_delta: i64,
    /// The vision tower, once attached (#314).
    vision: Option<Vision>,
    /// The native decode engine (#427), when attached: single-token
    /// forwards go through it after candle's prefill.
    #[cfg(feature = "strata-kernels")]
    native: Option<NativeDecode>,
    /// How many decoder layers the model has, which `layers` stops
    /// saying once they are released (#430).
    num_layers: usize,
}

/// The native engine and whether it holds this sequence's state.
#[cfg(feature = "strata-kernels")]
struct NativeDecode {
    decoder: super::engine::decoder::NativeDecoder,
    /// True once candle's state has been handed over: from then on the
    /// engine's state is the sequence's, and candle's is stale.
    active: bool,
    /// Probes switch it off to run candle's own decode beside it.
    enabled: bool,
    /// The native prefill (#428), with its chunk size: `None` leaves
    /// prompts to candle. `NEURON_NATIVE_PREFILL=1` turns it on, chunked
    /// by `NEURON_PREFILL_CHUNK_TOKENS` (2048).
    prefill_chunk: Option<usize>,
    /// Image prompts on the native prefill too (#428):
    /// `NEURON_NATIVE_PREFILL_IMAGES=1`, with the native prefill on.
    images: bool,
    /// Cells the engine holds while active.
    len: usize,
    /// candle's decoder layers are released (#430): the engine is the
    /// only path, and whatever it cannot take is refused rather than
    /// handed to candle.
    only: bool,
    /// The n-gram ids carried at the cut the decoder kept a state for
    /// ([`Qwen4ExpForCausalLM::prefill_with_snapshot`]).
    cut_carried: Option<Vec<Vec<i64>>>,
}

/// The vision tower and the device it runs on, which need not be the
/// language model's: on a host with a second card it sits there, and only
/// its output crosses to the model.
/// What encoding one image of `patches` patches takes on the tower's
/// card, at most: its attention holds three `heads x patches^2` bf16
/// score tensors at once (16 heads), besides activations of ~64 KiB a
/// patch across a block, and a fixed margin.
#[cfg(feature = "strata-kernels")]
fn vision_encode_bytes(patches: u64) -> u64 {
    3 * 16 * 2 * patches * patches + (64 << 10) * patches + (256 << 20)
}

pub struct Vision {
    /// The resident tower; `None` once it is loaded for each image prompt
    /// instead ([`Qwen4ExpForCausalLM::release_candle_layers`]).
    tower: Option<VisionTower>,
    source: VisionSource,
    device: Device,
    /// What the tower takes on its card, measured as it was released.
    /// Only the native engine releases it.
    #[cfg_attr(not(feature = "strata-kernels"), allow(dead_code))]
    bytes: u64,
}

/// Where the tower's weights are, to load it again on demand.
pub struct VisionSource {
    pub config: VisionConfig,
    pub paths: Vec<std::path::PathBuf>,
    pub dtype: DType,
}

impl VisionSource {
    /// The tower on `device`, read from the checkpoint.
    pub fn load(&self, device: &Device) -> Result<VisionTower> {
        // SAFETY: the checkpoint files are not modified while mapped.
        let vb = unsafe {
            candle_nn::var_builder::ShardedSafeTensors::var_builder(&self.paths, self.dtype, device)
                .context("build the vision tower's ShardedVarBuilder")?
        };
        VisionTower::load(self.config.clone(), vb.pp("model.visual"))
            .context("load the qwen4_exp vision tower")
    }
}

impl Vision {
    pub fn new(source: VisionSource, device: Device) -> Result<Self> {
        let tower = source.load(&device)?;
        Ok(Self {
            tower: Some(tower),
            source,
            device,
            bytes: 0,
        })
    }

    /// LM tokens per image side: patch size times merge size.
    pub fn grid_factor(&self) -> usize {
        let c = &self.source.config;
        c.patch_size * c.spatial_merge_size
    }
}

/// The vision tower's output for the image tokens of one prompt chunk.
pub struct ImageSplice<'a> {
    /// `(n, hidden_size)`, one row per image token in the chunk, in order.
    pub embeds: &'a Tensor,
    /// The placeholder id the rows replace.
    pub token_id: u32,
}

/// `x` `(1, L, hidden)` with the rows at `token_id` replaced, in order,
/// by `image.embeds` (upstream's `masked_scatter`).
fn splice_image(x: &Tensor, input_ids: &Tensor, image: &ImageSplice<'_>) -> Result<Tensor> {
    let ids = input_ids
        .flatten_all()?
        .to_dtype(DType::U32)?
        .to_vec1::<u32>()?;
    let at: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == image.token_id)
        .map(|(i, _)| i)
        .collect();
    let n = image.embeds.dim(0)?;
    ensure!(
        at.len() == n,
        "{} image tokens in the chunk but {n} image rows",
        at.len()
    );
    if n == 0 {
        return Ok(x.clone());
    }
    let embeds = image.embeds.to_dtype(x.dtype())?.to_device(x.device())?;
    // Contiguous runs of placeholders take one slice_assign each.
    let mut x = x.clone();
    let mut i = 0;
    while i < n {
        let mut run = 1;
        while i + run < n && at[i + run] == at[i] + run {
            run += 1;
        }
        let rows = embeds.narrow(0, i, run)?.unsqueeze(0)?;
        x = x.slice_assign(&[0..1, at[i]..at[i] + run, 0..x.dim(2)?], &rows)?;
        i += run;
    }
    Ok(x)
}

impl Qwen4ExpForCausalLM {
    /// `quant` quantises the routed experts in situ (#315). `None`
    /// keeps the checkpoint's precision, which for this architecture is
    /// useful only on a model small enough to hold: 241.6 GB of BF16
    /// experts fit neither 64 GB of VRAM nor 123 GB of host RAM.
    /// `safetensors_paths` is the checkpoint's own file set, used only
    /// to mmap the PLE n-gram table where it already lies (#310). Empty
    /// falls back to [`ShardedNGramTable`], which puts 102.4 GB
    /// wherever `vb` points — the oracle, not a residency to serve
    /// from.
    pub fn load(
        cfg: &Config,
        dtype: DType,
        device: &Device,
        vb: &ShardedVarBuilder,
        opts: &super::LoadOptions<'_>,
    ) -> Result<Self> {
        let text = &cfg.text_config;
        // `RotaryEmbedding` reads a qwen3_5 config; the rope block is the
        // same type and the same values (spec §7), so the reuse is real
        // rather than a coincidence — see `config::tests`.
        let rotary = Arc::new(rotary_for(text, dtype, device)?);

        let root = vb.pp("model").pp("language_model");
        let embed_weight = root
            .pp("embed_tokens")
            .get((text.vocab_size, text.hidden_size), "weight")
            .context("load 'model.language_model.embed_tokens.weight'")?;
        let embed_tokens = Embedding::new(embed_weight, text.hidden_size);

        let layers_vb = root.pp("layers");

        // Before the layers, not after them. The table is mapped rather
        // than made resident (#310), so its position in the load order
        // costs nothing — but everything it can get wrong is a name or
        // an extent, and those are worth finding in the second before
        // the expert loop rather than the half-hour after it. Loading
        // it last meant a checkpoint whose shard names had moved would
        // report that only once 48 layers of experts had been
        // quantised, or — since they do not currently fit — never.
        let ngram = match text.ple_layers().first() {
            Some(layer) => Some(load_ngram(
                opts.ngram_gguf,
                text,
                &layers_vb.pp(*layer).pp("ple"),
                opts.safetensors_paths,
                device,
            )?),
            None => None,
        };

        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for i in 0..text.num_hidden_layers {
            layers.push(
                DecoderLayer::load(text, rotary.clone(), i, &layers_vb.pp(i), opts)
                    .with_context(|| format!("load decoder layer {i}"))?,
            );
        }

        let mixer = HyperConnection::load(
            &root.pp("hyper_connection_mixer"),
            text.hidden_size,
            text.hc_count,
            text.hc_lowrank,
            text.rms_norm_eps,
            // No block_inject_weight in the checkpoint: this one ends
            // the streams rather than feeding a sublayer.
            false,
            opts.dense.as_deref(),
        )
        .context("load hyper_connection_mixer")?;

        let lm_head = load_proj(
            vb,
            "lm_head",
            text.hidden_size,
            text.vocab_size,
            opts.dense.as_deref(),
        )
        .context("load 'lm_head.weight'")?;

        Ok(Self {
            embed_tokens: Some(embed_tokens),
            layers,
            mixer: Some(mixer),
            lm_head: Some(lm_head),
            ngram,
            rotary,
            hc_count: text.hc_count,
            geometry: text.geometry(),
            device: device.clone(),
            dtype,
            mrope: None,
            rope_delta: 0,
            vision: None,
            #[cfg(feature = "strata-kernels")]
            native: None,
            num_layers: text.num_hidden_layers,
        })
    }

    /// The model for a native engine that serves it alone
    /// ([`super::engine_alone`]): no candle layers, embedding, mixer or
    /// head, since the engine reads all of those from `gguf`. What stays
    /// on this side is what the engine asks of it: the rotary tables and
    /// the n-gram gather, whose hashing constants and table are the
    /// GGUF's too. The checkpoint is not read.
    pub fn from_gguf(
        cfg: &Config,
        dtype: DType,
        device: &Device,
        gguf: &std::path::Path,
    ) -> Result<Self> {
        let text = &cfg.text_config;
        let rotary = Arc::new(rotary_for(text, dtype, device)?);
        let ngram = match text.ple_layers().first() {
            Some(_) => Some(load_ngram_gguf(gguf, text, device)?),
            None => None,
        };
        Ok(Self {
            embed_tokens: None,
            layers: Vec::new(),
            mixer: None,
            lm_head: None,
            ngram,
            rotary,
            hc_count: text.hc_count,
            geometry: text.geometry(),
            device: device.clone(),
            dtype,
            mrope: None,
            rope_delta: 0,
            vision: None,
            #[cfg(feature = "strata-kernels")]
            native: None,
            num_layers: text.num_hidden_layers,
        })
    }

    /// `input_ids` is `(B, T)`; `offset` is the sequence position the
    /// first of them sits at. Returns logits `(B, T, vocab)`.
    /// Logits for **every** position, `(B, T, vocab)`.
    ///
    /// Not the serving path — [`Self::forward`] is, and it returns only
    /// the last position because that is all sampling needs and all the
    /// harness accepts. This exists because the upstream reference
    /// returns every position, so full-model parity (#323) has to
    /// compare every position or compare nothing.
    ///
    /// The two are pinned together by a test rather than by
    /// inspection: `forward` must equal the last row of this. A
    /// second path that is only exercised by tests is worth exactly
    /// what proves it agrees with the first.
    pub fn logits_all_positions(&mut self, input_ids: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, h) = self.forward_inner(input_ids, offset)?;
        let x = self.mixer()?.collapse(&h)?;
        Ok(self.lm_head()?.forward(&x)?)
    }

    /// The PLE contribution for one decode token, from the native
    /// engine's residual `h` (`(1, 1, hidden * hc)`, any float dtype): the
    /// n-gram rows are gathered for `input_ids` (advancing the carried
    /// ids, as a forward would) and the PLE layer's block run on them.
    /// `None` without PLE. Returned in `h`'s dtype.
    pub fn ple_contribution(&mut self, input_ids: &Tensor, h: &Tensor) -> Result<Option<Tensor>> {
        let Some(ngram) = &mut self.ngram else {
            return Ok(None);
        };
        let e = ngram.forward(&ids_to_i64(input_ids)?, &self.device, self.dtype)?;
        self.need_layers("the PLE contribution")?;
        let hm = h.to_dtype(self.dtype)?;
        for layer in &mut self.layers {
            if let Some(out) = layer.ple_contribution(&hm, &e)? {
                return Ok(Some(out.to_dtype(h.dtype())?));
            }
        }
        Ok(None)
    }

    /// Logits for the **last** position, `(B, 1, vocab)`.
    pub fn forward(&mut self, input_ids: &Tensor, offset: usize) -> Result<Tensor> {
        #[cfg(feature = "strata-kernels")]
        if let Some(next) = self.native_forward(input_ids, offset, None)? {
            return match next {
                Next::Logits(logits) => Ok(logits),
                Next::Token(_) => {
                    anyhow::bail!("the native engine picked a token no one asked for")
                }
            };
        }
        self.need_layers("this forward")?;
        Ok(self.forward_inner(input_ids, offset)?.0)
    }

    /// [`Self::forward`] for a greedy draw: the token itself when the
    /// native engine decodes this step (`pick` applied beside the logits,
    /// which then never leave the device), the logits otherwise.
    pub fn forward_greedy(
        &mut self,
        input_ids: &Tensor,
        offset: usize,
        pick: &GreedyPick,
    ) -> Result<Next<Tensor>> {
        #[cfg(feature = "strata-kernels")]
        if let Some(next) = self.native_forward(input_ids, offset, Some(pick))? {
            return Ok(next);
        }
        #[cfg(not(feature = "strata-kernels"))]
        let _ = pick;
        self.need_layers("this forward")?;
        Ok(Next::Logits(self.forward_inner(input_ids, offset)?.0))
    }

    /// PLE's rolling conv context as candle holds it, `(1, channels, 9)`,
    /// or `None` before any token.
    pub fn ple_conv_state(&self) -> Result<Option<Tensor>> {
        for layer in &self.layers {
            if let Some(state) = layer.snapshot_ple()? {
                return Ok(Some(state));
            }
        }
        Ok(None)
    }

    /// One decode token's n-gram rows into `out` (`hidden` f32), on the
    /// host, advancing the carried ids as a forward would: what the
    /// native engine's PLE block (#427) reads.
    #[cfg(feature = "strata-kernels")]
    pub fn ngram_step_into(&mut self, token: u32, out: &mut [f32]) -> Result<()> {
        let ngram = self
            .ngram
            .as_mut()
            .context("the native engine needs a PLE layer")?;
        ngram.step_into(i64::from(token), out)
    }

    /// The embedding and LM head the native engine (#427) can read in
    /// place rather than load again: both `(vocab, hidden)` in the model
    /// dtype. `None` when the head is not a plain dense one.
    #[cfg(feature = "strata-kernels")]
    pub fn engine_shared_weights(&self) -> Option<super::engine::decoder::SharedWeights> {
        use crate::harness::arch::qwen3_5::proj::Proj;
        let Some(Proj::Dense(head)) = &self.lm_head else {
            return None;
        };
        Some(super::engine::decoder::SharedWeights {
            embed: self.embed_tokens.as_ref()?.embeddings().clone(),
            head: head.weight().clone(),
        })
    }

    /// Attaches the native decode engine (#427): from now on a batch-1,
    /// single-token forward runs on it.
    #[cfg(feature = "strata-kernels")]
    pub fn attach_native_decoder(&mut self, decoder: super::engine::decoder::NativeDecoder) {
        // Prompts read in chunks of up to 16,384 tokens by default: the
        // buffers borrow from the expert cache, and a larger chunk streams
        // each missing expert across the bus fewer times (#433).
        let prefill_chunk = super::engine_choice("NEURON_NATIVE_PREFILL", true).then(|| {
            std::env::var("NEURON_PREFILL_CHUNK_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n: &usize| n > 0)
                .unwrap_or(16_384)
        });
        self.native = Some(NativeDecode {
            decoder,
            active: false,
            enabled: true,
            prefill_chunk,
            images: super::engine_choice("NEURON_NATIVE_PREFILL_IMAGES", true),
            len: 0,
            only: false,
            cut_carried: None,
        });
    }

    /// Releases candle's decoder layers (#430), leaving the attached
    /// engine as the only path: every prompt then takes the native
    /// prefill, a prefix-cache restore goes straight into the engine,
    /// and a sequence may not outgrow the engine's caches (the serving
    /// path caps generation at [`Self::sequence_cap`]). What the engine
    /// cannot take is refused rather than run on candle.
    ///
    /// The layers hold copies of weights the engine loads its own way:
    /// the GDN projections re-laid as Q8_0, the hyper-connection mixes,
    /// the routers and the PLE and indexer projections, 3-4 GB on the
    /// shipped checkpoint. Shared tensors (the expert tier, the
    /// embedding and the head) stay alive through the engine's own
    /// references.
    ///
    /// Needs the native prefill on, and its image prompts too when a
    /// vision tower is attached.
    #[cfg(feature = "strata-kernels")]
    pub fn release_candle_layers(&mut self) -> Result<()> {
        let native = self
            .native
            .as_mut()
            .context("no native engine to hand the model to")?;
        ensure!(
            native.prefill_chunk.is_some(),
            "candle's layers prefill every prompt while the native prefill is off"
        );
        ensure!(
            self.vision.is_none() || native.images,
            "candle's layers prefill image prompts while the native prefill \
             does not take them"
        );
        native.only = true;
        native.active = false;
        // What each piece gives back, at debug: a piece something else
        // still holds frees nothing.
        let mut free = native.decoder.free_bytes()?;
        let mut mark =
            |decoder: &super::engine::decoder::NativeDecoder, what: &str| -> Result<()> {
                let now = decoder.free_bytes()?;
                tracing::debug!(
                    what,
                    freed_mb = (now as i64 - free as i64) >> 20,
                    "candle release"
                );
                free = now;
                Ok(())
            };
        self.layers = Vec::new();
        mark(&native.decoder, "layers")?;
        // Nothing but the engine reads the embedding now, and it reads
        // it from host memory: candle's copy on the card goes (#433).
        // A single-row decode is all that routes experts now.
        native.decoder.limit_routed_rows()?;
        let moved = native.decoder.embedding_to_host()?;
        self.embed_tokens = None;
        mark(&native.decoder, "embedding")?;
        tracing::info!(
            mb = moved >> 20,
            "embedding moved to mapped host memory for the native engine"
        );
        // Likewise the LM head, when the engine holds its own.
        if native.decoder.owns_head() {
            self.lm_head = None;
            mark(&native.decoder, "lm head")?;
        }
        // The tower serves only image prompts: on the model's card it is
        // loaded for each one, and the cache holds its memory meanwhile.
        if let Some(vision) = self
            .vision
            .as_mut()
            .filter(|v| v.device.same_device(&self.device))
        {
            let before = native.decoder.free_bytes()?;
            vision.tower = None;
            vision.bytes = native.decoder.free_bytes()?.saturating_sub(before);
            tracing::info!(
                mb = vision.bytes >> 20,
                "vision tower released; loaded for each image prompt"
            );
        }
        Ok(())
    }

    fn mixer(&self) -> Result<&HyperConnection> {
        self.mixer
            .as_ref()
            .context("the output mixer is the native engine's in a model built from its GGUF")
    }

    fn lm_head(&self) -> Result<&Proj> {
        self.lm_head
            .as_ref()
            .context("the LM head went with candle's layers")
    }

    /// The longest sequence this model can carry, prompt and reply
    /// together, when it has one: the engine's caches once candle's
    /// layers are released (#430).
    pub fn sequence_cap(&self) -> Option<usize> {
        #[cfg(feature = "strata-kernels")]
        if let Some(native) = self.native.as_ref().filter(|n| n.only) {
            return Some(native.decoder.max_len());
        }
        None
    }

    /// Sends this thread's native kernel calls to the set compiled for
    /// this model's shape until the guard drops. Every entry point that
    /// can reach a kernel holds one: the sets share their symbol names
    /// apart from a prefix, and their device-side state is per set.
    #[cfg(feature = "strata-kernels")]
    pub fn enter_native(&self) -> Option<crate::cuda::strata::GeometryScope> {
        self.geometry.map(crate::cuda::strata::enter)
    }

    /// No native kernels in this build, so nothing to enter.
    #[cfg(not(feature = "strata-kernels"))]
    pub fn enter_native(&self) -> Option<std::convert::Infallible> {
        let _ = self.geometry;
        None
    }

    /// How many prompt tokens this model wants per forward, when it
    /// knows better than the serving default: the native engine reads a
    /// prompt in chunks of its own and streams every missing expert
    /// across the bus once per call, so handing it 512-token pieces
    /// costs a pass over the expert store per piece (#433).
    pub fn prefill_chunk(&self) -> Option<usize> {
        #[cfg(feature = "strata-kernels")]
        if let Some(native) = self.native.as_ref().filter(|n| n.only && n.enabled) {
            return native.prefill_chunk;
        }
        None
    }

    /// Refuses work that needs candle's layers once they are released.
    fn need_layers(&self, what: &str) -> Result<()> {
        ensure!(
            self.layers.len() == self.num_layers,
            "{what} runs on candle's decoder layers, which were released for \
             the native engine (NEURON_NATIVE_ONLY)"
        );
        Ok(())
    }

    /// Turns image prompts on the native prefill (#428) on or off; they
    /// also need the native prefill itself on.
    #[cfg(feature = "strata-kernels")]
    pub fn set_native_prefill_images(&mut self, on: bool) {
        if let Some(native) = &mut self.native {
            native.images = on;
        }
    }

    /// Switches the attached engine on or off (probes run candle's own
    /// decode beside it). Switching changes nothing about either state.
    #[cfg(feature = "strata-kernels")]
    pub fn set_native_decode(&mut self, on: bool) {
        if let Some(native) = &mut self.native {
            native.enabled = on;
        }
    }

    /// Turns the native prefill (#428) on with a chunk size, or off.
    #[cfg(feature = "strata-kernels")]
    pub fn set_native_prefill(&mut self, chunk: Option<usize>) {
        if let Some(native) = &mut self.native {
            native.prefill_chunk = chunk;
        }
    }

    /// One decode token on the native engine, or `None` when this forward
    /// is not one for it. The first after a prefill hands candle's state
    /// to the engine; PLE's contribution still comes from candle's block.
    #[cfg(feature = "strata-kernels")]
    fn native_forward(
        &mut self,
        input_ids: &Tensor,
        offset: usize,
        pick: Option<&GreedyPick>,
    ) -> Result<Option<Next<Tensor>>> {
        let Some(mut native) = self.native.take() else {
            return Ok(None);
        };
        let out = self.native_step(&mut native, input_ids, offset, pick);
        self.native = Some(native);
        out
    }

    #[cfg(feature = "strata-kernels")]
    fn native_step(
        &mut self,
        native: &mut NativeDecode,
        input_ids: &Tensor,
        offset: usize,
        pick: Option<&GreedyPick>,
    ) -> Result<Option<Next<Tensor>>> {
        if !native.enabled {
            return Ok(None);
        }
        let (batch, seq_len) = input_ids.dims2()?;
        if batch == 1
            && seq_len > 1
            && let Some(chunk) = native.prefill_chunk
            && self.mrope.is_none()
            && self.rope_delta == 0
            && offset + seq_len <= native.decoder.max_len()
        {
            return self
                .native_prefill(native, input_ids, offset, chunk)
                .map(|logits| Some(Next::Logits(logits)));
        }
        ensure!(
            !native.only || (batch == 1 && seq_len == 1),
            "the native engine takes a batch of one, a text prompt of at most \
             {} positions or one decode token; this forward is {batch}x{seq_len} \
             at {offset}",
            native.decoder.max_len()
        );
        if batch != 1 || seq_len != 1 {
            ensure!(
                !native.active,
                "the native engine holds this sequence's state; clear the cache \
                 before a multi-token forward"
            );
            return Ok(None);
        }
        // Past the engine's attention caches, candle carries the
        // sequence: the engine hands it back, or never takes it.
        let dec = &mut native.decoder;
        ensure!(
            !native.only || offset < dec.max_len(),
            "position {offset} is past the native engine's {} cells",
            dec.max_len()
        );
        if offset >= dec.max_len() {
            if native.active {
                self.hand_back(dec, offset)?;
                // The engine decoded text: on the record at its shifted
                // index, so candle's next step finds it complete.
                if let Some(m) = self.mrope.take() {
                    let have = m.dim(1)?;
                    let start = (have as i64 + self.rope_delta) as u32;
                    let row = Tensor::arange(start, start + (offset - have) as u32, &self.device)?;
                    let tail = Tensor::stack(&[&row, &row, &row], 0)?;
                    self.mrope = Some(Tensor::cat(&[&m, &tail], 1)?);
                }
                native.active = false;
                tracing::info!(
                    offset,
                    "context past the native engine's cache: decode returns to candle"
                );
            }
            return Ok(None);
        }
        if !native.active {
            ensure!(
                !native.only || offset == 0,
                "the native engine holds no sequence to decode at {offset}"
            );
            self.hand_over(dec, offset)?;
            native.active = true;
        }
        let token = input_ids.flatten_all()?.to_vec1::<u32>()?[0];
        dec.set_step(token, offset)?;
        self.ngram_step_into(token, dec.ple_input())?;
        dec.adapt()?;
        dec.run_step()?;
        native.len = offset + 1;
        if let Some(pick) = pick {
            return Ok(Some(Next::Token(dec.pick_greedy(pick)?)));
        }
        let logits = dec.logits()?;
        let vocab = logits.len();
        // On the host, where the engine left them: the caller samples
        // there, so a device tensor would only cross the bus twice more.
        Ok(Some(Next::Logits(Tensor::from_vec(
            logits,
            (1, 1, vocab),
            &candle_core::Device::Cpu,
        )?)))
    }

    /// A text prompt chunk on the native prefill (#428). The engine takes
    /// the sequence first: zeroed for a new one, from candle's state for
    /// one candle holds (a restored prefix).
    #[cfg(feature = "strata-kernels")]
    fn native_prefill(
        &mut self,
        native: &mut NativeDecode,
        input_ids: &Tensor,
        offset: usize,
        chunk: usize,
    ) -> Result<Tensor> {
        let dec = &mut native.decoder;
        if !native.active {
            if offset == 0 {
                dec.reset()?;
            } else {
                ensure!(
                    !native.only,
                    "the native engine holds no sequence to extend at {offset}"
                );
                self.hand_over(dec, offset)?;
            }
            native.active = true;
        } else {
            ensure!(
                native.len == offset,
                "the engine holds {} cells, the chunk starts at {offset}",
                native.len
            );
        }
        let ids = input_ids.flatten_all()?.to_vec1::<u32>()?;
        let started = std::time::Instant::now();
        let ngram = self
            .ngram
            .as_mut()
            .context("the native engine needs a PLE layer")?
            .forward(
                &[ids.iter().map(|&i| i64::from(i)).collect()],
                &self.device,
                DType::F32,
            )?
            .squeeze(0)?
            .contiguous()?;
        tracing::debug!(
            tokens = ids.len(),
            ms = started.elapsed().as_millis() as u64,
            "prompt n-gram rows gathered"
        );
        if let Err(e) = dec.prefill(&ids, offset, &ngram, chunk) {
            // Part-written: the sequence must start again.
            native.active = false;
            return Err(e);
        }
        native.len = offset + ids.len();
        let logits = dec.logits()?;
        let vocab = logits.len();
        Ok(Tensor::from_vec(logits, (1, 1, vocab), &self.device)?)
    }

    /// `input_ids` (a text prompt from `offset`) prefilled in one pass,
    /// keeping what a prefix snapshot of its first `cut` cells needs
    /// (#433), for a prefix cache that snapshots at a boundary short of
    /// the prompt's end; [`Self::snapshot_at_cut`] takes the snapshot
    /// later, off the path to the first token. `None` when this load
    /// cannot (candle's layers serve it, or the prompt does not fit the
    /// engine's prompt path), and the caller prefills the two parts in
    /// turn.
    #[cfg(feature = "strata-kernels")]
    pub fn prefill_with_snapshot(
        &mut self,
        input_ids: &Tensor,
        offset: usize,
        cut: usize,
    ) -> Result<Option<Tensor>> {
        let Some(mut native) = self.native.take() else {
            return Ok(None);
        };
        let out = self.prefill_cut_native(&mut native, input_ids, offset, cut);
        self.native = Some(native);
        out
    }

    #[cfg(feature = "strata-kernels")]
    fn prefill_cut_native(
        &mut self,
        native: &mut NativeDecode,
        input_ids: &Tensor,
        offset: usize,
        cut: usize,
    ) -> Result<Option<Tensor>> {
        let (batch, seq_len) = input_ids.dims2()?;
        let Some(chunk) = native.prefill_chunk else {
            return Ok(None);
        };
        if !native.only
            || !native.enabled
            || batch != 1
            || cut <= offset
            || cut >= offset + seq_len
            || self.mrope.is_some()
            || self.rope_delta != 0
            || offset + seq_len > native.decoder.max_len()
            || (offset > 0 && !(native.active && native.len == offset))
        {
            return Ok(None);
        }
        let dec = &mut native.decoder;
        if offset == 0 {
            dec.reset()?;
        }
        native.active = true;
        native.cut_carried = None;
        let ids = input_ids.flatten_all()?.to_vec1::<u32>()?;
        let ids64: Vec<i64> = ids.iter().map(|&i| i64::from(i)).collect();
        let ngram_layer = self
            .ngram
            .as_mut()
            .context("the native engine needs a PLE layer")?;
        let carried = ngram_layer.carried_after(&ngram_layer.snapshot(), &ids64[..cut - offset]);
        let ngram = ngram_layer
            .forward(&[ids64], &self.device, DType::F32)?
            .squeeze(0)?
            .contiguous()?;
        if let Err(e) = dec.prefill_cut(&ids, offset, &ngram, chunk, cut - offset) {
            native.active = false;
            return Err(e);
        }
        native.len = offset + ids.len();
        let logits = dec.logits()?;
        let vocab = logits.len();
        native.cut_carried = Some(carried);
        Ok(Some(Tensor::from_vec(logits, (1, 1, vocab), &self.device)?))
    }

    /// The prefix snapshot of the cut [`Self::prefill_with_snapshot`]
    /// kept, taken from the state it kept there and the attention caches'
    /// first cells, which decode leaves as they were. `None` when no cut
    /// is kept (another sequence has started since). The kept state goes
    /// either way.
    #[cfg(feature = "strata-kernels")]
    pub fn snapshot_at_cut(&mut self) -> Result<Option<KvCacheSnapshot>> {
        let Some(mut native) = self.native.take() else {
            return Ok(None);
        };
        let out = match native.cut_carried.take() {
            Some(carried) if native.decoder.cut_len().is_some() && native.active => {
                self.native_snapshot(&native, Some(&carried)).map(Some)
            }
            _ => Ok(None),
        };
        native.decoder.clear_cut();
        self.native = Some(native);
        out
    }

    /// A prompt with images on the native prefill (#428), from cell 0:
    /// `None` when the engine is not attached or not taking image prompts
    /// (candle prefills it then). `axes` are every token's (t, h, w) from
    /// `get_rope_index`, `delta` the text axis' shift after the last
    /// image, and `full_pos` the same positions as candle records them.
    #[cfg(feature = "strata-kernels")]
    fn native_image_prefill(
        &mut self,
        tokens: &[u32],
        image_embeds: &Tensor,
        image_token_id: u32,
        axes: [&[i64]; 3],
        delta: i64,
        full_pos: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Some(mut native) = self.native.take() else {
            return Ok(None);
        };
        let out = (|| -> Result<Option<Tensor>> {
            let Some(chunk) = native.prefill_chunk else {
                return Ok(None);
            };
            if !native.enabled || !native.images || tokens.len() > native.decoder.max_len() {
                return Ok(None);
            }
            let cell = |v: i64| i32::try_from(v).context("an M-RoPE position past i32");
            let rows = (0..tokens.len())
                .map(|i| Ok([cell(axes[0][i])?, cell(axes[1][i])?, cell(axes[2][i])?]))
                .collect::<Result<Vec<[i32; 3]>>>()?;
            let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
            let ngram = self
                .ngram
                .as_mut()
                .context("the native engine needs a PLE layer")?
                .forward(&[ids], &self.device, DType::F32)?
                .squeeze(0)?
                .contiguous()?;
            let embeds = image_embeds.to_dtype(DType::F32)?.contiguous()?;
            let dec = &mut native.decoder;
            dec.reset()?;
            native.active = true;
            let images = super::engine::decoder::PromptImages {
                axes: &rows,
                embeds: &embeds,
                token_id: image_token_id,
            };
            if let Err(e) = dec.prefill_with_images(tokens, &ngram, chunk, &images) {
                // Part-written: the sequence must start again.
                native.active = false;
                return Err(e);
            }
            // The decode carries on at the text axis' shifted positions,
            // and candle keeps the record it would have after its own
            // image prefill: a hand-back extends it, and a snapshot of
            // the sequence is refused, as for any image prompt.
            dec.set_rope_delta(delta)?;
            native.len = tokens.len();
            self.rope_delta = delta;
            self.mrope = Some(full_pos.to_dtype(DType::U32)?);
            let logits = dec.logits()?;
            let vocab = logits.len();
            Ok(Some(Tensor::from_vec(logits, (1, 1, vocab), &self.device)?))
        })();
        self.native = Some(native);
        out
    }

    /// The engine's state at `len` cells, as a candle snapshot, on the
    /// card. The prompt path takes one partway through a prompt, when the
    /// card is full: the room it lacks is borrowed from the expert cache
    /// (#433), which the next refill then sizes around it. In host memory
    /// it would cost the prompt a synchronous copy (~0.1 s at 16k tokens).
    #[cfg(feature = "strata-kernels")]
    fn native_snapshot(
        &self,
        native: &NativeDecode,
        cut: Option<&[Vec<i64>]>,
    ) -> Result<KvCacheSnapshot> {
        const MORE: u64 = 512 << 20;
        let mut tries = 0;
        loop {
            match self.export_native(native, cut) {
                Err(e) if format!("{e:#}").contains("OUT_OF_MEMORY") && tries < 8 => {
                    tries += 1;
                    if native.decoder.borrow_more(MORE)? == 0 {
                        return Err(e.context("the expert cache has nothing left to lend"));
                    }
                }
                out => return out,
            }
        }
    }

    /// The engine's state as a snapshot: the live one, or with `cut` (the
    /// n-gram ids carried there) the one [`NativeDecoder::prefill_cut`]
    /// kept at its cut.
    #[cfg(feature = "strata-kernels")]
    fn export_native(
        &self,
        native: &NativeDecode,
        cut: Option<&[Vec<i64>]>,
    ) -> Result<KvCacheSnapshot> {
        use crate::harness::arch::snapshot::LayerKvSnapshot;
        let dec = &native.decoder;
        let len = match cut {
            Some(_) => dec.cut_len().context("no state kept at a cut")?,
            None => native.len,
        };
        let mut layers = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            layers.push(match dec.layer_is_linear(i) {
                Some(true) => {
                    let (conv, rec) = match cut {
                        Some(_) => dec.export_cut_linear(i, self.dtype)?,
                        None => dec.export_linear(i, self.dtype)?,
                    };
                    LayerKvSnapshot::Linear {
                        conv_state: Some(conv),
                        recurrent_state: Some(rec),
                    }
                }
                Some(false) => {
                    let (k, v, keys) = dec.export_full(i, len, self.dtype)?;
                    LayerKvSnapshot::FullSparse {
                        kv: Some((k, v)),
                        indexer_keys: Some(keys),
                    }
                }
                None => anyhow::bail!("the engine has no layer {i}"),
            });
        }
        let ple = match (&self.ngram, cut) {
            (Some(_), Some(carried)) => Some(PleSnapshot {
                conv_state: Some(dec.export_cut_ple(self.dtype)?),
                carried_ids: carried.to_vec(),
            }),
            (Some(n), None) => Some(PleSnapshot {
                conv_state: Some(dec.export_ple(self.dtype)?),
                carried_ids: n.snapshot(),
            }),
            (None, _) => None,
        };
        Ok(KvCacheSnapshot {
            layers,
            rope_delta: 0,
            ple,
        })
    }

    /// A snapshot's state, straight into the engine (#430): what
    /// [`Self::hand_over`] does from candle's layers after a candle
    /// restore, without them.
    #[cfg(feature = "strata-kernels")]
    fn restore_native(&mut self, native: &mut NativeDecode, snap: &KvCacheSnapshot) -> Result<()> {
        use crate::harness::arch::snapshot::LayerKvSnapshot;
        if snap.ple.is_some() != self.ngram.is_some() {
            anyhow::bail!("the snapshot's PLE state does not match the model's PLE layer");
        }
        let dec = &mut native.decoder;
        dec.reset()?;
        dec.set_rope_delta(0)?;
        let mut len = None;
        for (i, layer) in snap.layers.iter().enumerate() {
            let linear = dec
                .layer_is_linear(i)
                .with_context(|| format!("the engine has no layer {i}"))?;
            match (layer, linear) {
                (
                    LayerKvSnapshot::Linear {
                        conv_state: Some(conv),
                        recurrent_state: Some(rec),
                    },
                    true,
                ) => dec.import_linear(i, conv, rec)?,
                (
                    LayerKvSnapshot::FullSparse {
                        kv: Some((k, v)),
                        indexer_keys: Some(keys),
                    },
                    false,
                ) => {
                    let n = k.dim(2)?;
                    ensure!(
                        *len.get_or_insert(n) == n,
                        "layer {i} caches {n} positions, another layer {}",
                        len.unwrap_or(0)
                    );
                    ensure!(
                        n <= dec.max_len(),
                        "a snapshot of {n} positions, past the engine's {} cells",
                        dec.max_len()
                    );
                    dec.import_full(i, k, v, keys)?;
                }
                (
                    LayerKvSnapshot::Linear {
                        conv_state: None,
                        recurrent_state: None,
                    },
                    true,
                )
                | (
                    LayerKvSnapshot::FullSparse {
                        kv: None,
                        indexer_keys: None,
                    },
                    false,
                ) => {}
                _ => anyhow::bail!("layer {i}'s snapshot does not match the engine's layer"),
            }
        }
        let ple = snap.ple.as_ref();
        dec.import_ple(ple.and_then(|p| p.conv_state.as_ref()))?;
        if let (Some(ngram), Some(ple)) = (&mut self.ngram, ple) {
            ngram.restore(&ple.carried_ids);
        }
        self.mrope = None;
        self.rope_delta = 0;
        native.len = len.unwrap_or(0);
        native.active = native.len > 0;
        Ok(())
    }

    /// Returns the engine's state at `offset` positions to candle's layers.
    #[cfg(feature = "strata-kernels")]
    fn hand_back(
        &mut self,
        dec: &super::engine::decoder::NativeDecoder,
        offset: usize,
    ) -> Result<()> {
        use crate::harness::arch::snapshot::LayerKvSnapshot;
        let dtype = self.dtype;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let snap = match dec.layer_is_linear(i) {
                Some(true) => {
                    let (conv, rec) = dec.export_linear(i, dtype)?;
                    LayerKvSnapshot::Linear {
                        conv_state: Some(conv),
                        recurrent_state: Some(rec),
                    }
                }
                Some(false) => {
                    let (k, v, keys) = dec.export_full(i, offset, dtype)?;
                    LayerKvSnapshot::FullSparse {
                        kv: Some((k, v)),
                        indexer_keys: Some(keys),
                    }
                }
                None => anyhow::bail!("the engine has no layer {i}"),
            };
            layer.restore_kv(&snap)?;
            if i == dec.ple_layer() {
                layer.restore_ple(Some(&dec.export_ple(dtype)?))?;
            }
        }
        Ok(())
    }

    /// Hands candle's per-layer state, after a prefill of `offset`
    /// positions, to the engine.
    #[cfg(feature = "strata-kernels")]
    fn hand_over(
        &self,
        dec: &mut super::engine::decoder::NativeDecoder,
        offset: usize,
    ) -> Result<()> {
        use crate::harness::arch::snapshot::LayerKvSnapshot;
        dec.reset()?;
        dec.set_rope_delta(self.rope_delta)?;
        for (i, layer) in self.layers.iter().enumerate() {
            match layer.snapshot_kv()? {
                LayerKvSnapshot::Linear {
                    conv_state: Some(conv),
                    recurrent_state: Some(rec),
                } => dec.import_linear(i, &conv, &rec)?,
                LayerKvSnapshot::FullSparse {
                    kv: Some((k, v)),
                    indexer_keys: Some(keys),
                } => {
                    ensure!(
                        k.dim(2)? == offset,
                        "layer {i} caches {} positions, decode starts at {offset}",
                        k.dim(2)?
                    );
                    dec.import_full(i, &k, &v, &keys)?;
                    // Blocks rotated at M-RoPE positions: the engine's
                    // re-pooling at plain ones would rotate them wrongly.
                    if self.mrope.is_some()
                        && let Some(rows) = layer.qsa_pooled(self.mrope.as_ref())?
                    {
                        dec.import_pooled(i, &rows)?;
                    }
                }
                // Nothing prefilled: the engine's zeroed state is right.
                _ if offset == 0 => {}
                _ => anyhow::bail!("layer {i} has no state to hand over at position {offset}"),
            }
        }
        let ple = self
            .layers
            .iter()
            .map(|l| l.snapshot_ple())
            .find_map(|r| r.transpose())
            .transpose()?;
        dec.import_ple(ple.as_ref())?;
        Ok(())
    }

    /// Logits, plus the four-stream residual as it stood *before* the
    /// mixer collapsed it.
    ///
    /// The MTP draft head consumes that pre-mixer stream, not the 2560
    /// the LM head sees (#313), so it has to leave the model here rather
    /// than be reconstructed from the logits — which it could not be.
    pub fn forward_with_hidden(
        &mut self,
        input_ids: &Tensor,
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_inner(input_ids, offset)
    }

    fn forward_inner(&mut self, input_ids: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        self.forward_positioned(input_ids, offset, None)
    }

    /// One prompt chunk of a request that carries images (#314):
    /// `position_ids` `(3, L)` is each token's place on the M-RoPE axes
    /// (from `get_rope_index`), and `image` the tower's output for the
    /// image tokens among `input_ids`, spliced over their embeddings.
    /// `rope_delta` is what text after the last image is shifted by, for
    /// the decode that follows.
    ///
    /// The n-gram (PLE) layer still reads the image tokens' *ids*, as
    /// upstream does: it hashes `input_ids`, placeholders included.
    pub fn forward_with_images(
        &mut self,
        input_ids: &Tensor,
        offset: usize,
        position_ids: &Tensor,
        image: Option<ImageSplice<'_>>,
        rope_delta: i64,
    ) -> Result<Tensor> {
        self.rope_delta = rope_delta;
        Ok(self
            .forward_positioned(input_ids, offset, Some((position_ids, image)))?
            .0)
    }

    /// Attaches the vision tower, which makes image prompts servable.
    pub fn attach_vision(&mut self, vision: Vision) {
        self.vision = Some(vision);
    }

    /// LM tokens per image side, when a tower is attached.
    pub fn vision_grid_factor(&self) -> Option<usize> {
        self.vision.as_ref().map(Vision::grid_factor)
    }

    /// The tower's output for one preprocessed `(3, H, W)` image, on the
    /// model's device: `(H/f * W/f, hidden_size)`.
    pub fn encode_image(&self, pixels: &Tensor) -> Result<Tensor> {
        self.encode_images(std::slice::from_ref(pixels))?
            .pop()
            .context("no image encoded")
    }

    /// Each image's tower output, on the model's device. A tower that is
    /// not resident is loaded for these images and dropped after them,
    /// on memory borrowed from the expert cache (#433).
    fn encode_images(&self, images: &[Tensor]) -> Result<Vec<Tensor>> {
        let vision = self
            .vision
            .as_ref()
            .context("this model was loaded without its vision tower")?;
        // The tower runs in candle, outside the engine's prompt path, so
        // the room it needs is borrowed first; the prompt that follows
        // returns it.
        #[cfg(feature = "strata-kernels")]
        if let Some(native) = &self.native {
            let patch = vision.source.config.patch_size;
            let largest = images
                .iter()
                .map(|t| t.dims3().map(|(_, h, w)| (h / patch) * (w / patch)))
                .collect::<candle_core::Result<Vec<_>>>()?
                .into_iter()
                .max()
                .unwrap_or(0) as u64;
            let tower = if vision.tower.is_some() {
                0
            } else {
                vision.bytes
            };
            native
                .decoder
                .borrow(tower + vision_encode_bytes(largest))?;
        }
        let loaded;
        let tower = match &vision.tower {
            Some(t) => t,
            None => {
                let started = std::time::Instant::now();
                loaded = vision.source.load(&vision.device)?;
                tracing::debug!(
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "vision tower loaded for an image prompt"
                );
                &loaded
            }
        };
        images
            .iter()
            .enumerate()
            .map(|(i, img)| {
                self.encode_on(vision, tower, img)
                    .with_context(|| format!("encode image {i}"))
            })
            .collect()
    }

    fn encode_on(&self, vision: &Vision, tower: &VisionTower, pixels: &Tensor) -> Result<Tensor> {
        if vision.device.same_device(&self.device) {
            return tower.forward(pixels);
        }
        // Cross through host memory, not candle's card-to-card copy. That
        // copy is a device-to-device memcpy issued on the destination's
        // stream. Between cards without peer access it returned stale data:
        // with alternating images, about half the requests saw part of an
        // earlier image, with or without the synchronisations below. Staged
        // through the host, 16 of 16 read correctly. The synchronisations
        // keep each side's work finished before the other reads it, since
        // cudarc's event tracking, which would order the streams, may be off.
        self.device.synchronize()?;
        let on_tower = pixels.to_device(&Device::Cpu)?.to_device(&vision.device)?;
        vision.device.synchronize()?;
        let embeds = tower.forward(&on_tower)?;
        vision.device.synchronize()?;
        let out = embeds.to_device(&Device::Cpu)?.to_device(&self.device)?;
        self.device.synchronize()?;
        // The tower may run on another card from this thread; the
        // engine's kernels launch on the model's without naming a
        // context, so make the model's current again.
        #[cfg(feature = "cuda")]
        if let Device::Cuda(d) = &self.device {
            d.cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(|e| anyhow::anyhow!("rebind the model's context: {e}"))?;
        }
        Ok(out)
    }

    /// A prompt with images, prefilled in `chunk_size`-token chunks from
    /// `base_offset` (the caller clears the cache first): the images are
    /// encoded once, every position gets its M-RoPE place from
    /// `get_rope_index`, and each chunk splices the image rows that fall
    /// in it. Returns the last position's logits, `(1, 1, vocab)`.
    ///
    /// Mirrors `Qwen3_5ForCausalLM::prefill_with_images_chunked`; upstream
    /// qwen4_exp lays out image positions exactly as Qwen3.5 does.
    pub fn prefill_with_images_chunked(
        &mut self,
        tokens: &[u32],
        base_offset: usize,
        image_pixels: &[Tensor],
        image_token_id: u32,
        chunk_size: usize,
    ) -> Result<Tensor> {
        ensure!(!image_pixels.is_empty(), "an image prefill without images");
        ensure!(!tokens.is_empty(), "an empty prompt");
        let factor = self
            .vision_grid_factor()
            .context("this model was loaded without its vision tower")?;
        let rows = self.encode_images(image_pixels)?;
        let image_embeds = Tensor::cat(&rows, 0)?;
        let grids = image_pixels
            .iter()
            .map(|t| {
                let (_, h, w) = t.dims3()?;
                Ok((h / factor, w / factor))
            })
            .collect::<Result<Vec<_>>>()?;
        let (text, height, width, delta) = rope::get_rope_index(tokens, image_token_id, &grids)?;
        let full_pos = rope::mrope_position_tensor(&text, &height, &width, &self.device)?;

        #[cfg(feature = "strata-kernels")]
        if base_offset == 0
            && let Some(logits) = self.native_image_prefill(
                tokens,
                &image_embeds,
                image_token_id,
                [&text, &height, &width],
                delta,
                &full_pos,
            )?
        {
            return Ok(logits);
        }

        let chunk_size = chunk_size.max(1);
        let mut logits = None;
        let mut used = 0;
        let mut start = 0;
        while start < tokens.len() {
            let end = (start + chunk_size).min(tokens.len());
            let chunk = &tokens[start..end];
            let input = Tensor::new(chunk, &self.device)?.unsqueeze(0)?;
            let positions = full_pos.narrow(1, start, end - start)?;
            let here = chunk.iter().filter(|&&t| t == image_token_id).count();
            let embeds = image_embeds.narrow(0, used, here)?;
            used += here;
            let splice = (here > 0).then_some(ImageSplice {
                embeds: &embeds,
                token_id: image_token_id,
            });
            logits = Some(self.forward_with_images(
                &input,
                base_offset + start,
                &positions,
                splice,
                delta,
            )?);
            start = end;
        }
        ensure!(
            used == image_embeds.dim(0)?,
            "{} image rows but {used} image tokens in the prompt",
            image_embeds.dim(0)?
        );
        logits.context("no chunks")
    }

    /// The text-axis shift an image left behind, for the decode engine.
    pub fn rope_delta(&self) -> i64 {
        self.rope_delta
    }

    /// cos/sin for this step, and the M-RoPE record extended by it.
    ///
    /// A step without explicit positions is text: at its index, or at
    /// `index + rope_delta` on all three axes once an image has moved the
    /// text axis. The record starts at the first explicit positions and
    /// is backfilled with the identity for what came before.
    fn step_rope(
        &mut self,
        offset: usize,
        seq_len: usize,
        position_ids: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let explicit = match position_ids {
            Some(p) => {
                ensure!(
                    p.dims() == [3, seq_len],
                    "position_ids are {:?}, expected [3, {seq_len}]",
                    p.dims()
                );
                Some(p.to_dtype(DType::U32)?)
            }
            None => None,
        };
        if explicit.is_none() && self.mrope.is_none() {
            return Ok(self.rotary.plain_cos_sin(offset, seq_len)?);
        }
        let step = match explicit {
            Some(p) => p,
            None => {
                let start = offset as i64 + self.rope_delta;
                ensure!(start >= 0, "text position {start} is negative");
                let row = Tensor::arange(
                    start as u32,
                    (start as usize + seq_len) as u32,
                    &self.device,
                )?;
                Tensor::stack(&[&row, &row, &row], 0)?
            }
        };
        let before = match self.mrope.take() {
            Some(m) => m,
            None => {
                let row = Tensor::arange(0u32, offset as u32, &self.device)?;
                Tensor::stack(&[&row, &row, &row], 0)?
            }
        };
        ensure!(
            before.dim(1)? == offset,
            "the M-RoPE record holds {} positions, the step starts at {offset}",
            before.dim(1)?
        );
        let (cos, sin) = self.rotary.mrope_cos_sin(&step)?;
        self.mrope = Some(Tensor::cat(&[&before, &step], 1)?);
        Ok((cos, sin))
    }

    fn forward_positioned(
        &mut self,
        input_ids: &Tensor,
        offset: usize,
        images: Option<(&Tensor, Option<ImageSplice<'_>>)>,
    ) -> Result<(Tensor, Tensor)> {
        self.need_layers("a candle forward")?;
        let (batch, seq_len) = input_ids.dims2()?;

        // Four identical streams — the residual this architecture
        // carries between layers, not one.
        let mut probe = PhaseProbe::new(&self.device);
        let mut x = self.embed_tokens()?.forward(input_ids)?;
        let (position_ids, image) = match images {
            Some((p, i)) => (Some(p), i),
            None => (None, None),
        };
        if let Some(image) = image {
            ensure!(batch == 1, "images take a batch of one");
            x = splice_image(&x, input_ids, &image)?;
        }
        let mut h = x.repeat((1, 1, self.hc_count))?;

        let (cos, sin) = self.step_rope(offset, seq_len, position_ids)?;
        let axes = self.mrope.clone();
        let mask = if seq_len > 1 {
            Some(self.causal_mask(batch, seq_len, offset)?)
        } else {
            None
        };
        probe.mark("embed");

        // Computed once: it is a function of the ids, and one layer
        // consumes it.
        let ngram = match &mut self.ngram {
            Some(ngram) => {
                let ids = ids_to_i64(input_ids)?;
                Some(ngram.forward(&ids, &self.device, self.dtype)?)
            }
            None => None,
        };
        // The n-gram table is mapped from the checkpoint rather than
        // resident (#310), so this phase is a host page-fault path, not
        // device work: it is where a cold or evicted mapping shows up.
        probe.mark("ngram");

        for (i, layer) in self.layers.iter_mut().enumerate() {
            h = layer
                .forward(
                    &h,
                    ngram.as_ref(),
                    mask.as_ref(),
                    &cos,
                    &sin,
                    offset,
                    axes.as_ref(),
                )
                .with_context(|| format!("layer {i}"))?;
        }
        probe.mark("layers");

        // The mixer's hc_norm is the only normalisation before the head.
        let x = self.mixer()?.collapse(&h)?;
        // Only the last position, `(B, 1, vocab)` — the same contract
        // `qwen3_5` states and the harness relies on: `squeeze_to_vocab`
        // strips leading singleton dims and refuses anything else, so a
        // full `(B, T, vocab)` reaches it as `(T, vocab)` and is
        // rejected. Returning every position is what a *reference*
        // implementation does, which is why the parity fixture holds
        // them all and [`Self::logits_all_positions`] exists to be
        // compared against it.
        let l = x.dim(1)?;
        let logits = self.lm_head()?.forward(&x.i((.., l - 1.., ..))?)?;
        probe.mark("head");
        probe.emit(seq_len);
        Ok((logits, h))
    }

    /// Capture every piece of per-request state at one token boundary:
    /// the attention K/V and the QSA indexer cache per full-attention
    /// layer, the GatedDeltaNet conv and recurrent states per linear
    /// layer, and PLE's conv context and carried ids.
    ///
    /// There is no `rope_delta` here — this architecture's text path
    /// takes positions from the caller's offset rather than tracking a
    /// vision-induced skew, so the field is recorded as zero. When the
    /// vision tower lands (#314) that stops being true.
    pub fn snapshot_kv_cache(&self) -> candle_core::Result<KvCacheSnapshot> {
        // While the native engine holds the sequence, the snapshot is its
        // state: candle's stopped at the hand-over (or never started).
        #[cfg(feature = "strata-kernels")]
        if let Some(native) = self.native.as_ref().filter(|n| n.active) {
            if self.mrope.is_some() {
                candle_core::bail!("a sequence with an image has no snapshot");
            }
            return self
                .native_snapshot(native, None)
                .map_err(|e| candle_core::Error::Msg(format!("native snapshot: {e:#}")));
        }
        #[cfg(feature = "strata-kernels")]
        if self.native.as_ref().is_some_and(|n| n.only) {
            candle_core::bail!("the native engine holds no sequence to snapshot");
        }
        // A sequence with an image needs its M-RoPE record to resume,
        // which a snapshot does not carry; image requests bypass the
        // prefix cache, and this keeps it that way.
        if self.mrope.is_some() {
            candle_core::bail!("a sequence with an image has no snapshot");
        }
        let layers = self
            .layers
            .iter()
            .map(|l| l.snapshot_kv())
            .collect::<candle_core::Result<Vec<_>>>()?;
        let conv_state = self
            .layers
            .iter()
            .map(|l| l.snapshot_ple())
            .collect::<candle_core::Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .next();
        Ok(KvCacheSnapshot {
            layers,
            rope_delta: 0,
            ple: self.ngram.as_ref().map(|n| PleSnapshot {
                conv_state,
                carried_ids: n.snapshot(),
            }),
        })
    }

    /// Replace the live state from a snapshot. The snapshot stays valid
    /// for further restores.
    pub fn restore_kv_cache(&mut self, snap: &KvCacheSnapshot) -> candle_core::Result<()> {
        if snap.layers.len() != self.num_layers {
            candle_core::bail!(
                "restore_kv_cache: snapshot has {} layers, model has {}",
                snap.layers.len(),
                self.num_layers
            );
        }
        // Without candle's layers the snapshot goes straight into the
        // engine; with them, candle's state is the sequence's again and
        // the engine takes it over at the next forward.
        #[cfg(feature = "strata-kernels")]
        if let Some(mut native) = self.native.take() {
            let only = native.only;
            native.active = false;
            let out = if only {
                self.restore_native(&mut native, snap)
                    .map_err(|e| candle_core::Error::Msg(format!("native restore: {e:#}")))
            } else {
                Ok(())
            };
            self.native = Some(native);
            if only {
                return out;
            }
        }
        // A snapshot from a model whose PLE layer sits elsewhere would
        // otherwise restore the conv context onto the wrong layer and
        // leave this one holding the previous request's.
        if snap.ple.is_some() != self.ngram.is_some() {
            candle_core::bail!(
                "restore_kv_cache: snapshot {} PLE state, model {} a PLE layer",
                if snap.ple.is_some() {
                    "carries"
                } else {
                    "has no"
                },
                if self.ngram.is_some() {
                    "has"
                } else {
                    "has none"
                }
            );
        }
        for (layer, layer_snap) in self.layers.iter_mut().zip(snap.layers.iter()) {
            layer.restore_kv(layer_snap)?;
        }
        let conv = snap.ple.as_ref().and_then(|p| p.conv_state.as_ref());
        for layer in self.layers.iter_mut() {
            if layer.has_ple() {
                layer.restore_ple(conv)?;
            }
        }
        if let (Some(ngram), Some(ple)) = (&mut self.ngram, snap.ple.as_ref()) {
            ngram.restore(&ple.carried_ids);
        }
        // Snapshots are only taken without an image (see
        // `snapshot_kv_cache`): whatever image the last request held is
        // not this sequence's.
        self.mrope = None;
        self.rope_delta = 0;
        Ok(())
    }

    /// `embed_tokens` applied to `input_ids`.
    ///
    /// The MTP head reuses this embedding
    /// (`mtp_use_dedicated_embeddings: false`) but does not own it, so
    /// the speculative loop borrows it from the target model.
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        Ok(self.embed_tokens()?.forward(input_ids)?)
    }

    fn embed_tokens(&self) -> Result<&Embedding> {
        self.embed_tokens
            .as_ref()
            .context("the embedding was handed to the native engine (NEURON_NATIVE_ONLY)")
    }

    /// A short prompt and one decode step on the native engine, then a
    /// clean slate. What a first request takes from the driver outside
    /// the device pool (kernel modules loaded on first use, the decode
    /// step's graph, library workspaces: ~0.7 GB on a 5090) is taken
    /// here, before the expert cache sizes itself from free memory
    /// (#433); a cache filled first leaves the first step without it.
    #[cfg(feature = "strata-kernels")]
    pub fn warm_native(&mut self) -> Result<()> {
        if self.native.is_none() {
            return Ok(());
        }
        const PROMPT: usize = 16;
        let started = std::time::Instant::now();
        if let Some(native) = self.native.as_mut()
            && let Some(chunk) = native.prefill_chunk
        {
            native
                .decoder
                .calibrate_prefill(chunk)
                .context("measure the prompt buffers")?;
        }
        self.forward(&Tensor::new(&[[1u32; PROMPT]], &self.device)?, 0)
            .context("warm-up prompt")?;
        self.forward(&Tensor::new(&[[1u32]], &self.device)?, PROMPT)
            .context("warm-up decode step")?;
        self.clear_kv_cache()?;
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "native engine warmed before the expert cache fills"
        );
        Ok(())
    }

    pub fn clear_kv_cache(&mut self) -> Result<()> {
        #[cfg(feature = "strata-kernels")]
        if let Some(native) = &mut self.native {
            native.active = false;
        }
        for layer in &mut self.layers {
            layer.clear_kv_cache()?;
        }
        if let Some(ngram) = &mut self.ngram {
            ngram.reset();
        }
        self.mrope = None;
        self.rope_delta = 0;
        Ok(())
    }

    fn causal_mask(&self, b: usize, tgt: usize, offset: usize) -> Result<Tensor> {
        let minf = f32::NEG_INFINITY;
        let mask: Vec<f32> = (0..tgt)
            .flat_map(|i| (0..(tgt + offset)).map(move |j| if j <= i + offset { 0. } else { minf }))
            .collect();
        Ok(
            Tensor::from_vec(mask, (b, 1, tgt, tgt + offset), &self.device)?
                .to_dtype(self.dtype)?,
        )
    }
}

#[cfg(any(test, feature = "strata-kernels"))]
fn gguf_ngram_table(
    gguf: &std::path::Path,
    rows: usize,
    head_dim: usize,
    device: &Device,
) -> Result<Box<dyn NGramTable>> {
    let table = super::ple_gguf::GgufNGramTable::open(gguf, head_dim, device)?;
    ensure!(
        table.rows() == rows,
        "the GGUF's n-gram table has {} rows, the checkpoint {rows}",
        table.rows()
    );
    Ok(Box::new(table))
}

#[cfg(not(any(test, feature = "strata-kernels")))]
fn gguf_ngram_table(
    _gguf: &std::path::Path,
    _rows: usize,
    _head_dim: usize,
    _device: &Device,
) -> Result<Box<dyn NGramTable>> {
    anyhow::bail!("reading the n-gram table from a GGUF needs the strata-kernels feature")
}

fn load_ngram(
    gguf: Option<&std::path::Path>,
    cfg: &TextConfig,
    ple_vb: &ShardedVarBuilder,
    safetensors_paths: &[std::path::PathBuf],
    device: &Device,
) -> Result<NGramEmbedding> {
    let vb = ple_vb.pp("ple_embedding");
    let heads = cfg.ngram_heads();
    let head_dim = cfg.ngram_head_dim();

    // The three derived buffers ship as I64. Reading them through a
    // bf16 VarBuilder would silently round multipliers of order 1e13
    // and prime vocab sizes of 2e7 into nonsense, so the dtype is
    // forced rather than inherited.
    let ints = vb.to_dtype(DType::I64);
    let multipliers = int_vec(&ints, "layer_multipliers", cfg.ngram_size)?;
    let vocab_sizes = int_vec(&ints, "ngram_heads_vocab_sizes", heads)?;
    let offsets = int_vec(&ints, "ngram_heads_offsets", heads)?;

    let rows = ngram_rows(cfg, &offsets, &vocab_sizes)?;

    // The shard names are whatever this VarBuilder would have asked
    // for, so the prefix is taken from it rather than rebuilt from the
    // layer index — the two cannot disagree that way, and getting it
    // wrong is a 102.4 GB read of the wrong thing.
    let ngram_vb = vb.pp("ngram_embedding");
    let table: Box<dyn NGramTable> = if let Some(gguf) = gguf {
        gguf_ngram_table(gguf, rows, head_dim, device)?
    } else if safetensors_paths.is_empty() {
        Box::new(ShardedNGramTable::load(
            &ngram_vb,
            cfg.split_ngram_parts,
            rows,
            head_dim,
        )?)
    } else {
        Box::new(MmapNGramTable::open(
            safetensors_paths,
            &ngram_vb.prefix(),
            cfg.split_ngram_parts,
            rows,
            head_dim,
            device,
        )?)
    };

    Ok(NGramEmbedding {
        hasher: NGramHasher::new(
            cfg.ngram_size,
            cfg.heads_per_ngram,
            multipliers,
            vocab_sizes,
            offsets,
            cfg.eos_token_id,
        )?,
        table,
        heads,
        head_dim,
        carried: Vec::new(),
    })
}

/// The n-gram table's rows: the last head's offset plus its own vocab,
/// rounded up the way the checkpoint pads it.
fn ngram_rows(cfg: &TextConfig, offsets: &[i64], vocab_sizes: &[i64]) -> Result<usize> {
    let heads = cfg.ngram_heads();
    ensure!(
        offsets.len() == heads && vocab_sizes.len() == heads,
        "{} offsets and {} vocab sizes for {heads} n-gram heads",
        offsets.len(),
        vocab_sizes.len()
    );
    let declared: i64 = offsets[heads - 1] + vocab_sizes[heads - 1];
    let pad = cfg.make_ngram_vocab_size_divisible_by.max(1) as i64;
    let rows = ((declared + pad - 1) / pad * pad) as usize;
    ensure!(
        rows.is_multiple_of(cfg.split_ngram_parts),
        "{rows} padded rows do not divide into {} shards",
        cfg.split_ngram_parts
    );
    Ok(rows)
}

/// The n-gram embedding from the GGUF alone: its hashing constants are
/// the `<arch>.ple.*` metadata, its table `per_layer_token_embd`.
#[cfg(any(test, feature = "strata-kernels"))]
fn load_ngram_gguf(
    gguf: &std::path::Path,
    cfg: &TextConfig,
    device: &Device,
) -> Result<NGramEmbedding> {
    let index = super::gguf_index::GgufIndex::open(gguf)?;
    let arch = index
        .ints
        .keys()
        .find_map(|k| k.strip_suffix(".ple.layer_multipliers"))
        .context("the GGUF has no n-gram hashing constants (<arch>.ple.layer_multipliers)")?
        .to_string();
    let get = |k: &str| {
        index
            .ints
            .get(&format!("{arch}.ple.{k}"))
            .cloned()
            .with_context(|| format!("the GGUF has no {arch}.ple.{k}"))
    };
    let multipliers = get("layer_multipliers")?;
    let vocab_sizes = get("head_vocab_sizes")?;
    let offsets = get("head_offsets")?;
    ensure!(
        multipliers.len() == cfg.ngram_size,
        "{} n-gram multipliers for n-grams of {}",
        multipliers.len(),
        cfg.ngram_size
    );
    let rows = ngram_rows(cfg, &offsets, &vocab_sizes)?;
    let head_dim = cfg.ngram_head_dim();
    Ok(NGramEmbedding {
        hasher: NGramHasher::new(
            cfg.ngram_size,
            cfg.heads_per_ngram,
            multipliers,
            vocab_sizes,
            offsets,
            cfg.eos_token_id,
        )?,
        table: gguf_ngram_table(gguf, rows, head_dim, device)?,
        heads: cfg.ngram_heads(),
        head_dim,
        carried: Vec::new(),
    })
}

#[cfg(not(any(test, feature = "strata-kernels")))]
fn load_ngram_gguf(
    _gguf: &std::path::Path,
    _cfg: &TextConfig,
    _device: &Device,
) -> Result<NGramEmbedding> {
    anyhow::bail!("reading the n-gram embedding from a GGUF needs the strata-kernels feature")
}

fn int_vec(vb: &ShardedVarBuilder, name: &str, len: usize) -> Result<Vec<i64>> {
    let t = vb
        .get(len, name)
        .with_context(|| format!("load '{}/{name}'", vb.prefix()))?;
    Ok(t.to_dtype(DType::I64)?.to_vec1::<i64>()?)
}

fn ids_to_i64(input_ids: &Tensor) -> Result<Vec<Vec<i64>>> {
    let ids = input_ids.to_dtype(DType::I64)?;
    let (batch, _) = ids.dims2()?;
    let mut out = Vec::with_capacity(batch);
    for row in 0..batch {
        out.push(ids.i(row)?.to_vec1::<i64>()?);
    }
    Ok(out)
}

/// Build the rotary tables from this architecture's config.
///
/// The rotary reads only `head_dim`, `max_position_embeddings` and the
/// `rope_parameters` block, and this checkpoint declares all three
/// identically to Qwen3.6 (spec §7) — so `qwen3_5`'s module is reused
/// as-is, through the parts it actually needs rather than through a
/// fabricated config.
pub fn rotary_for(cfg: &TextConfig, dtype: DType, device: &Device) -> Result<RotaryEmbedding> {
    RotaryEmbedding::from_parts(
        dtype,
        cfg.head_dim,
        cfg.max_position_embeddings,
        &cfg.rope_parameters,
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Image rows replace the placeholder embeddings in order, contiguous
    /// runs or not, and a count mismatch is refused (#314).
    #[test]
    fn image_rows_replace_their_placeholders_in_order() {
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 5, 2), DType::F32, &dev).unwrap();
        let ids = Tensor::new(&[[1u32, 9, 9, 2, 9]], &dev).unwrap();
        let rows = Tensor::new(&[[1f32, 1.], [2., 2.], [3., 3.]], &dev).unwrap();
        let splice = ImageSplice {
            embeds: &rows,
            token_id: 9,
        };
        let out: Vec<Vec<f32>> = splice_image(&x, &ids, &splice)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec2()
            .unwrap();
        assert_eq!(
            out,
            [[0., 0.], [1., 1.], [2., 2.], [0., 0.], [3., 3.]].map(|r| r.to_vec())
        );
        let two = rows.narrow(0, 0, 2).unwrap();
        let short = ImageSplice {
            embeds: &two,
            token_id: 9,
        };
        assert!(splice_image(&x, &ids, &short).is_err());
    }
    use crate::harness::arch::snapshot::LayerKvSnapshot;
    use candle_nn::var_builder::ShardedSafeTensors;
    use std::collections::HashMap;

    /// A model small enough to build in a test and complete enough to
    /// exercise every loader: two layers so both attention flavours
    /// appear, PLE on layer 1 because `ple_layer_ids` is one-indexed,
    /// and a sharded n-gram table with real prime vocab sizes.
    const TINY: &str = r#"{
        "model_type": "qwen4_exp",
        "tie_word_embeddings": false,
        "text_config": {
            "vocab_size": 32, "hidden_size": 8, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
            "max_position_embeddings": 64, "rms_norm_eps": 1e-6,
            "hidden_act": "silu", "eos_token_id": 3,
            "full_attention_interval": 2,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "hc_count": 2, "hc_lowrank": 4,
            "ple_layer_ids": [2], "ple_embed_dim": 8, "ple_conv_kernel_size": 2,
            "ngram_size": 3, "heads_per_ngram": 2,
            "ngram_vocab_size_base": 10,
            "make_ngram_vocab_size_divisible_by": 4,
            "split_ngram_parts": 2,
            "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 4,
            "indexer_budget": 8, "indexer_compress_ratio": 2,
            "linear_num_key_heads": 1, "linear_key_head_dim": 4,
            "linear_num_value_heads": 2, "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 2,
            "mamba_ssm_dtype": "float32", "output_gate_type": "sigmoid",
            "num_experts": 2, "num_experts_per_tok": 1,
            "moe_intermediate_size": 4, "shared_expert_intermediate_size": 4
        }
    }"#;

    /// Per-head vocab sizes and their running offsets, as the checkpoint
    /// would ship them: four distinct primes, cumulative offsets, padded
    /// to a multiple of `make_ngram_vocab_size_divisible_by`.
    const VOCABS: [i64; 4] = [11, 13, 17, 19];
    const OFFSETS: [i64; 4] = [0, 11, 24, 41];
    const TABLE_ROWS: usize = 60; // 41 + 19, already a multiple of 4

    fn tensors(cfg: &TextConfig) -> HashMap<String, Tensor> {
        let dev = Device::Cpu;
        let mut t: HashMap<String, Tensor> = HashMap::new();
        // Small non-zero values: zeros would hide a transposed load, and
        // large ones make the MoE softmax degenerate.
        let mut seed = 0u32;
        let mut rand = |shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| {
                    seed = seed
                        .wrapping_mul(1664525)
                        .wrapping_add(1013904223 + i as u32);
                    ((seed >> 16) as f32 / 32768.0 - 1.0) * 0.1
                })
                .collect();
            Tensor::from_vec(v, shape, &dev).unwrap()
        };

        let (h, hc) = (cfg.hidden_size, cfg.hc_count);
        let wide = h * hc;
        t.insert("lm_head.weight".to_string(), rand(vec![cfg.vocab_size, h]));
        let root = "model.language_model";
        t.insert(
            format!("{root}.embed_tokens.weight"),
            rand(vec![cfg.vocab_size, h]),
        );
        t.insert(
            format!("{root}.hyper_connection_mixer.hc_norm.weight"),
            rand(vec![wide]),
        );
        t.insert(
            format!("{root}.hyper_connection_mixer.input_mix_weight_down.weight"),
            rand(vec![cfg.hc_lowrank, wide]),
        );
        t.insert(
            format!("{root}.hyper_connection_mixer.input_mix_weight_up.weight"),
            rand(vec![wide, cfg.hc_lowrank]),
        );

        for i in 0..cfg.num_hidden_layers {
            let l = format!("{root}.layers.{i}");
            for which in ["attn_hyper_connection", "mlp_hyper_connection"] {
                t.insert(format!("{l}.{which}.hc_norm.weight"), rand(vec![wide]));
                t.insert(
                    format!("{l}.{which}.input_mix_weight_down.weight"),
                    rand(vec![cfg.hc_lowrank, wide]),
                );
                t.insert(
                    format!("{l}.{which}.input_mix_weight_up.weight"),
                    rand(vec![wide, cfg.hc_lowrank]),
                );
                t.insert(
                    format!("{l}.{which}.block_inject_weight.weight"),
                    rand(vec![hc, wide]),
                );
            }

            if cfg.is_full_attention(i) {
                let a = format!("{l}.self_attn");
                let heads = cfg.num_attention_heads * cfg.head_dim;
                t.insert(format!("{a}.q_proj.weight"), rand(vec![heads * 2, h]));
                t.insert(
                    format!("{a}.k_proj.weight"),
                    rand(vec![cfg.num_key_value_heads * cfg.head_dim, h]),
                );
                t.insert(
                    format!("{a}.v_proj.weight"),
                    rand(vec![cfg.num_key_value_heads * cfg.head_dim, h]),
                );
                t.insert(format!("{a}.o_proj.weight"), rand(vec![h, heads]));
                t.insert(format!("{a}.q_norm.weight"), rand(vec![cfg.head_dim]));
                t.insert(format!("{a}.k_norm.weight"), rand(vec![cfg.head_dim]));
                let fused = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
                t.insert(
                    format!("{a}.indexer.index_qk_proj.weight"),
                    rand(vec![fused, h]),
                );
                t.insert(
                    format!("{a}.indexer.q_layernorm.weight"),
                    rand(vec![cfg.indexer_head_dim]),
                );
                t.insert(
                    format!("{a}.indexer.k_layernorm.weight"),
                    rand(vec![cfg.indexer_head_dim]),
                );
            } else {
                let n = format!("{l}.linear_attn");
                let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
                let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                let conv_dim = key_dim * 2 + value_dim;
                t.insert(format!("{n}.in_proj_qkv.weight"), rand(vec![conv_dim, h]));
                t.insert(format!("{n}.in_proj_z.weight"), rand(vec![value_dim, h]));
                t.insert(
                    format!("{n}.in_proj_a.weight"),
                    rand(vec![cfg.linear_num_value_heads, h]),
                );
                t.insert(
                    format!("{n}.in_proj_b.weight"),
                    rand(vec![cfg.linear_num_value_heads, h]),
                );
                t.insert(
                    format!("{n}.conv1d.weight"),
                    rand(vec![conv_dim, 1, cfg.linear_conv_kernel_dim]),
                );
                t.insert(
                    format!("{n}.dt_bias"),
                    rand(vec![cfg.linear_num_value_heads]),
                );
                t.insert(format!("{n}.A_log"), rand(vec![cfg.linear_num_value_heads]));
                t.insert(
                    format!("{n}.norm.weight"),
                    rand(vec![cfg.linear_value_head_dim]),
                );
                t.insert(format!("{n}.out_proj.weight"), rand(vec![h, value_dim]));
            }

            let m = format!("{l}.mlp");
            t.insert(format!("{m}.gate.weight"), rand(vec![cfg.num_experts, h]));
            t.insert(
                format!("{m}.experts.gate_up_proj"),
                rand(vec![cfg.num_experts, cfg.moe_intermediate_size * 2, h]),
            );
            t.insert(
                format!("{m}.experts.down_proj"),
                rand(vec![cfg.num_experts, h, cfg.moe_intermediate_size]),
            );
            for p in ["gate_proj", "up_proj"] {
                t.insert(
                    format!("{m}.shared_expert.{p}.weight"),
                    rand(vec![cfg.shared_expert_intermediate_size, h]),
                );
            }
            t.insert(
                format!("{m}.shared_expert.down_proj.weight"),
                rand(vec![h, cfg.shared_expert_intermediate_size]),
            );
            t.insert(format!("{m}.shared_expert_gate.weight"), rand(vec![1, h]));

            if cfg.ple_layers().contains(&i) {
                let p = format!("{l}.ple");
                t.insert(format!("{p}.key_proj.weight"), rand(vec![wide, h]));
                t.insert(format!("{p}.value_proj.weight"), rand(vec![h, h]));
                for norm in ["norm_key", "norm_query", "norm_conv"] {
                    t.insert(format!("{p}.{norm}.weight"), rand(vec![wide]));
                }
                t.insert(
                    format!("{p}.conv1d.weight"),
                    rand(vec![wide, 1, cfg.ple_conv_kernel_size]),
                );
                let e = format!("{p}.ple_embedding");
                // The three derived buffers, as I64 — the dtype is the
                // point of this fixture.
                t.insert(
                    format!("{e}.layer_multipliers"),
                    Tensor::from_vec(vec![7i64, 13, 29], 3, &dev).unwrap(),
                );
                t.insert(
                    format!("{e}.ngram_heads_vocab_sizes"),
                    Tensor::from_vec(VOCABS.to_vec(), VOCABS.len(), &dev).unwrap(),
                );
                t.insert(
                    format!("{e}.ngram_heads_offsets"),
                    Tensor::from_vec(OFFSETS.to_vec(), OFFSETS.len(), &dev).unwrap(),
                );
                let per_shard = TABLE_ROWS / cfg.split_ngram_parts;
                for s in 0..cfg.split_ngram_parts {
                    t.insert(
                        format!("{e}.ngram_embedding.shard_{s}.weight"),
                        rand(vec![per_shard, cfg.ngram_head_dim()]),
                    );
                }
            }
        }

        // ---- the MTP draft head ----
        // A second full-attention layer plus the two fc_* projections
        // and their pre-norms. Emitted unconditionally: the head is what
        // #313 builds on and the fixture is the only place its loader
        // gets exercised.
        {
            let m = "mtp";
            t.insert(format!("{m}.pre_fc_norm_embedding.weight"), rand(vec![h]));
            t.insert(format!("{m}.pre_fc_norm_hidden.weight"), rand(vec![wide]));
            t.insert(format!("{m}.fc_embedding.weight"), rand(vec![h, h]));
            t.insert(format!("{m}.fc_hidden.weight"), rand(vec![h, h]));
            t.insert(
                format!("{m}.hyper_connection_mixer.hc_norm.weight"),
                rand(vec![wide]),
            );
            t.insert(
                format!("{m}.hyper_connection_mixer.input_mix_weight_down.weight"),
                rand(vec![cfg.hc_lowrank, wide]),
            );
            t.insert(
                format!("{m}.hyper_connection_mixer.input_mix_weight_up.weight"),
                rand(vec![wide, cfg.hc_lowrank]),
            );
            let l = format!("{m}.layers.0");
            for which in ["attn_hyper_connection", "mlp_hyper_connection"] {
                t.insert(format!("{l}.{which}.hc_norm.weight"), rand(vec![wide]));
                t.insert(
                    format!("{l}.{which}.input_mix_weight_down.weight"),
                    rand(vec![cfg.hc_lowrank, wide]),
                );
                t.insert(
                    format!("{l}.{which}.input_mix_weight_up.weight"),
                    rand(vec![wide, cfg.hc_lowrank]),
                );
                t.insert(
                    format!("{l}.{which}.block_inject_weight.weight"),
                    rand(vec![hc, wide]),
                );
            }
            let a = format!("{l}.self_attn");
            let heads = cfg.num_attention_heads * cfg.head_dim;
            t.insert(format!("{a}.q_proj.weight"), rand(vec![heads * 2, h]));
            t.insert(
                format!("{a}.k_proj.weight"),
                rand(vec![cfg.num_key_value_heads * cfg.head_dim, h]),
            );
            t.insert(
                format!("{a}.v_proj.weight"),
                rand(vec![cfg.num_key_value_heads * cfg.head_dim, h]),
            );
            t.insert(format!("{a}.o_proj.weight"), rand(vec![h, heads]));
            t.insert(format!("{a}.q_norm.weight"), rand(vec![cfg.head_dim]));
            t.insert(format!("{a}.k_norm.weight"), rand(vec![cfg.head_dim]));
            let fused = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            t.insert(
                format!("{a}.indexer.index_qk_proj.weight"),
                rand(vec![fused, h]),
            );
            t.insert(
                format!("{a}.indexer.q_layernorm.weight"),
                rand(vec![cfg.indexer_head_dim]),
            );
            t.insert(
                format!("{a}.indexer.k_layernorm.weight"),
                rand(vec![cfg.indexer_head_dim]),
            );
            let mm = format!("{l}.mlp");
            t.insert(format!("{mm}.gate.weight"), rand(vec![cfg.num_experts, h]));
            t.insert(
                format!("{mm}.experts.gate_up_proj"),
                rand(vec![cfg.num_experts, cfg.moe_intermediate_size * 2, h]),
            );
            t.insert(
                format!("{mm}.experts.down_proj"),
                rand(vec![cfg.num_experts, h, cfg.moe_intermediate_size]),
            );
            for pj in ["gate_proj", "up_proj"] {
                t.insert(
                    format!("{mm}.shared_expert.{pj}.weight"),
                    rand(vec![cfg.shared_expert_intermediate_size, h]),
                );
            }
            t.insert(
                format!("{mm}.shared_expert.down_proj.weight"),
                rand(vec![h, cfg.shared_expert_intermediate_size]),
            );
            t.insert(format!("{mm}.shared_expert_gate.weight"), rand(vec![1, h]));
        }
        t
    }

    fn build() -> (tempfile::TempDir, Qwen4ExpForCausalLM) {
        let cfg = Config::from_config_json(TINY).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        candle_core::safetensors::save(&tensors(&cfg.text_config), &path).unwrap();
        let vb =
            unsafe { ShardedSafeTensors::var_builder(&[&path], DType::F32, &Device::Cpu).unwrap() };
        // Passing the path exercises the mmap table (#310), which is
        // the residency production uses — the whole suite then runs
        // against the gather that actually serves, not the oracle.
        let model = Qwen4ExpForCausalLM::load(
            &cfg,
            DType::F32,
            &Device::Cpu,
            &vb,
            &super::super::LoadOptions {
                quant: None,
                safetensors_paths: std::slice::from_ref(&path),
                isq_cache: None,
                experts_onto: &Device::Cpu,
                experts_vb: None,
                expert_tier: None,
                external_experts: None,
                dense: None,
                ngram_gguf: None,
            },
        )
        .unwrap();
        (dir, model)
    }

    /// Every loader in the architecture, against a checkpoint laid out
    /// the way the real one is. Tensor names and shapes are the failure
    /// mode a maths test cannot reach, and finding them on a 360 GB
    /// download is the expensive way.
    #[test]
    fn the_whole_model_loads_and_produces_logits() {
        let (_dir, mut model) = build();
        let ids = Tensor::from_vec(vec![5u32, 9, 3, 12, 7], (1, 5), &Device::Cpu).unwrap();

        // The serving path returns the last position only, `(B, 1, V)`
        // — the contract `qwen3_5` states and `squeeze_to_vocab`
        // enforces.
        let logits = model.forward(&ids, 0).unwrap();
        assert_eq!(logits.dims(), &[1, 1, 32]);
        let values: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            values.iter().all(|v| v.is_finite()),
            "a wrong stream width or a dead mask row shows up as NaN"
        );

        // The parity path returns every position, and both must be
        // finite: a dead mask row shows up in one and not the other.
        model.clear_kv_cache().unwrap();
        let all = model.logits_all_positions(&ids, 0).unwrap();
        assert_eq!(all.dims(), &[1, 5, 32]);
        let values: Vec<f32> = all.flatten_all().unwrap().to_vec1().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
    }

    /// A decode step continues the prefill: the caches, the rotary
    /// offset and PLE's carried ids all have to agree, and any one of
    /// them being wrong still returns a tensor of the right shape.
    #[test]
    fn a_decode_step_follows_a_prefill() {
        let (_dir, mut model) = build();
        let prompt = Tensor::from_vec(vec![5u32, 9, 3, 12], (1, 4), &Device::Cpu).unwrap();
        model.forward(&prompt, 0).unwrap();

        let next = Tensor::from_vec(vec![7u32], (1, 1), &Device::Cpu).unwrap();
        let logits = model.forward(&next, 4).unwrap();
        assert_eq!(logits.dims(), &[1, 1, 32]);
        let values: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));

        // And clearing lets the same model serve a fresh request.
        model.clear_kv_cache().unwrap();
        assert!(model.forward(&prompt, 0).is_ok());
    }

    /// The n-gram buffers are I64 in a checkpoint whose activations are
    /// not. Loading them through the model's dtype would round a prime
    /// vocab size and a multiplier into nonsense, and the addressing
    /// would still return rows.
    #[test]
    fn the_ngram_buffers_survive_a_non_integer_model_dtype() {
        let (_dir, model) = build();
        let ngram = model.ngram.as_ref().expect("layer 1 carries PLE");
        assert_eq!(ngram.heads, 4);
        assert_eq!(ngram.head_dim, 2);
        // The table was sized from offsets + vocab sizes read as I64;
        // a bf16 round-trip of 41 + 19 would not land on 60.
        assert_eq!(ngram.table.head_dim(), 2);
        assert!(ngram.table.gather(&[(TABLE_ROWS - 1) as i64]).is_ok());
        assert!(ngram.table.gather(&[TABLE_ROWS as i64]).is_err());
    }

    fn tensor_vec(t: &Tensor) -> Vec<f32> {
        t.flatten_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn logits_vec(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// The property prefix caching rests on: a snapshot must *rewind*
    /// the live state, not merely coexist with it.
    ///
    /// So the state is deliberately moved past the snapshot before the
    /// restore — two further decode steps — and the restored step is
    /// then required to reproduce the original exactly. An
    /// implementation that captured nothing would not reproduce it; one
    /// that restored only the attention K/V and left the indexer cache
    /// at seven positions would trip the divergence guard rather than
    /// return wrong numbers.
    ///
    /// The control is that a *cleared* model cannot take this step at
    /// all: with an empty cache and a query at position 4 the guard
    /// fires. That is what distinguishes restore from clear here, and
    /// it is asserted rather than assumed.
    #[test]
    fn a_restored_snapshot_rewinds_rather_than_merely_continuing() {
        let (_dir, mut model) = build();
        let prompt = Tensor::from_vec(vec![5u32, 9, 3, 12], (1, 4), &Device::Cpu).unwrap();
        let next = Tensor::from_vec(vec![7u32], (1, 1), &Device::Cpu).unwrap();

        model.forward(&prompt, 0).unwrap();
        let snap = model.snapshot_kv_cache().unwrap();
        let want = logits_vec(&model.forward(&next, 4).unwrap());

        // Move the live state well past the snapshot.
        model.forward(&next, 5).unwrap();
        model.forward(&next, 6).unwrap();

        model.restore_kv_cache(&snap).unwrap();
        let got = logits_vec(&model.forward(&next, 4).unwrap());
        assert_eq!(got, want, "restore must rewind to the snapshot's boundary");

        // Control: a cleared model cannot even take the step, so the
        // restore above did something a clear does not.
        model.clear_kv_cache().unwrap();
        // `{:#}` to walk the context chain: the forward wraps the
        // failure in "layer 1", and the guard is what it wraps.
        let err = format!("{:#}", model.forward(&next, 4).unwrap_err());
        assert!(
            err.contains("diverged"),
            "expected the cache-divergence guard, got: {err}"
        );
    }

    /// The snapshot carries PLE's state, and PLE is the piece with two
    /// distinct kinds of it — a rolling conv context and the carried
    /// n-gram ids. Restoring one without the other reads the wrong rows
    /// of the table, so the snapshot has to hold both.
    #[test]
    fn the_snapshot_carries_ple_state() {
        let (_dir, mut model) = build();
        let prompt = Tensor::from_vec(vec![5u32, 9, 3, 12], (1, 4), &Device::Cpu).unwrap();
        model.forward(&prompt, 0).unwrap();

        let snap = model.snapshot_kv_cache().unwrap();
        let ple = snap.ple.as_ref().expect("layer 1 carries PLE");
        assert!(ple.conv_state.is_some(), "the dilated conv context");
        assert_eq!(ple.carried_ids.len(), 1, "one batch row");
        assert_eq!(
            ple.carried_ids[0].len(),
            2,
            "ngram_size - 1 ids carried across the step"
        );
        assert!(snap.size_bytes() > 0);
    }

    /// Round-trip the snapshot itself, not the logits it leads to.
    ///
    /// Taken from llama.cpp's `test-save-load-state` for this
    /// architecture (their #27941, which fixed the indexer cache
    /// dropping `ext.x`/`ext.y` on restore): comparing *generated
    /// output* cannot see a field dropped on the way back in, because a
    /// dropped field need not change the next token. Comparing the
    /// captured state can. Their fix moved 198 bytes of 335,692 — a
    /// logits comparison would never have noticed.
    ///
    /// So: snapshot, restore, snapshot again, and require the two to
    /// agree field for field. Anything `restore_kv_cache` silently
    /// fails to put back shows up here as a shape or value difference.
    #[test]
    fn a_snapshot_survives_its_own_round_trip() {
        let (_dir, mut model) = build();
        let prompt = Tensor::from_vec(vec![5u32, 9, 3, 12, 7], (1, 5), &Device::Cpu).unwrap();
        model.forward(&prompt, 0).unwrap();

        let first = model.snapshot_kv_cache().unwrap();
        model.restore_kv_cache(&first).unwrap();
        let second = model.snapshot_kv_cache().unwrap();

        assert_eq!(first.layer_count(), second.layer_count());
        assert_eq!(
            first.size_bytes(),
            second.size_bytes(),
            "total captured bytes"
        );

        for (i, (a, b)) in first.layers.iter().zip(second.layers.iter()).enumerate() {
            match (a, b) {
                (
                    LayerKvSnapshot::FullSparse {
                        kv: ka,
                        indexer_keys: ia,
                    },
                    LayerKvSnapshot::FullSparse {
                        kv: kb,
                        indexer_keys: ib,
                    },
                ) => {
                    assert_eq!(ka.is_some(), kb.is_some(), "layer {i} kv presence");
                    if let (Some((k1, v1)), Some((k2, v2))) = (ka, kb) {
                        assert_eq!(k1.dims(), k2.dims(), "layer {i} k");
                        assert_eq!(v1.dims(), v2.dims(), "layer {i} v");
                        assert_eq!(tensor_vec(k1), tensor_vec(k2), "layer {i} k values");
                    }
                    // The field their fix was about: dropped silently,
                    // and invisible to anything that looks at outputs.
                    assert_eq!(
                        ia.is_some(),
                        ib.is_some(),
                        "layer {i} indexer cache presence"
                    );
                    if let (Some(x), Some(y)) = (ia, ib) {
                        assert_eq!(x.dims(), y.dims(), "layer {i} indexer keys");
                        assert_eq!(tensor_vec(x), tensor_vec(y), "layer {i} indexer values");
                    }
                }
                (
                    LayerKvSnapshot::Linear {
                        conv_state: ca,
                        recurrent_state: ra,
                    },
                    LayerKvSnapshot::Linear {
                        conv_state: cb,
                        recurrent_state: rb,
                    },
                ) => {
                    assert_eq!(ca.is_some(), cb.is_some(), "layer {i} conv presence");
                    assert_eq!(ra.is_some(), rb.is_some(), "layer {i} recurrent presence");
                    if let (Some(x), Some(y)) = (ca, cb) {
                        assert_eq!(tensor_vec(x), tensor_vec(y), "layer {i} conv values");
                    }
                    if let (Some(x), Some(y)) = (ra, rb) {
                        assert_eq!(tensor_vec(x), tensor_vec(y), "layer {i} recurrent values");
                    }
                }
                _ => panic!("layer {i}: snapshot variant changed across a round trip"),
            }
        }

        let (pa, pb) = (first.ple.as_ref().unwrap(), second.ple.as_ref().unwrap());
        assert_eq!(pa.carried_ids, pb.carried_ids, "PLE carried ids");
        assert_eq!(pa.conv_state.is_some(), pb.conv_state.is_some());
        if let (Some(x), Some(y)) = (&pa.conv_state, &pb.conv_state) {
            assert_eq!(tensor_vec(x), tensor_vec(y), "PLE conv context");
        }
    }

    /// A snapshot from a differently-shaped model must be refused
    /// rather than restored onto whatever lines up.
    #[test]
    fn a_mismatched_snapshot_is_refused() {
        let (_dir, mut model) = build();
        let prompt = Tensor::from_vec(vec![5u32, 9], (1, 2), &Device::Cpu).unwrap();
        model.forward(&prompt, 0).unwrap();
        let mut snap = model.snapshot_kv_cache().unwrap();

        snap.layers.pop();
        let err = model.restore_kv_cache(&snap).unwrap_err().to_string();
        assert!(err.contains("layers"), "got: {err}");

        let mut snap = model.snapshot_kv_cache().unwrap();
        snap.ple = None;
        let err = model.restore_kv_cache(&snap).unwrap_err().to_string();
        assert!(err.contains("PLE"), "got: {err}");
    }

    /// The draft head, end to end on the fixture: the target's
    /// pre-mixer stream and the next token's embedding go in, and both
    /// of the head's outputs come out — the collapse for `lm_head` and
    /// the multi stream that a second draft step would consume.
    #[test]
    fn the_mtp_head_drafts_from_the_targets_pre_mixer_stream() {
        use crate::harness::arch::qwen4_exp::mtp::MtpHead;
        let (_dir, mut model) = build();
        let cfg = Config::from_config_json(TINY).unwrap();
        let dir2 = tempfile::tempdir().unwrap();
        let path = dir2.path().join("model.safetensors");
        candle_core::safetensors::save(&tensors(&cfg.text_config), &path).unwrap();
        let vb =
            unsafe { ShardedSafeTensors::var_builder(&[&path], DType::F32, &Device::Cpu).unwrap() };
        let rotary = Arc::new(rotary_for(&cfg.text_config, DType::F32, &Device::Cpu).unwrap());
        let mut head = MtpHead::load(&cfg.text_config, rotary.clone(), None, &vb).unwrap();

        let prompt = Tensor::from_vec(vec![5u32, 9, 3, 12], (1, 4), &Device::Cpu).unwrap();
        let (_logits, hidden) = model.forward_with_hidden(&prompt, 0).unwrap();
        let wide = cfg.text_config.stream_width();
        assert_eq!(hidden.dims(), &[1, 4, wide], "the pre-mixer stream");

        // The head owns its own KV and indexer caches, so it has to walk
        // the prompt alongside the target before it can draft from
        // position 4 — a draft head that only ever sees the newest token
        // is decoding against an empty past.
        let ids: Vec<u32> = prompt.flatten_all().unwrap().to_vec1().unwrap();
        for (i, id) in ids.iter().enumerate() {
            let tok = Tensor::from_vec(vec![*id], (1, 1), &Device::Cpu).unwrap();
            let e = model.embed(&tok).unwrap();
            let h_i = hidden.narrow(1, i, 1).unwrap().contiguous().unwrap();
            let (cos, sin) = rotary.plain_cos_sin(i, 1).unwrap();
            head.forward(&e, &h_i, None, &cos, &sin, i).unwrap();
        }

        let next = Tensor::from_vec(vec![7u32], (1, 1), &Device::Cpu).unwrap();
        let e = model.embed(&next).unwrap();
        let last = hidden.narrow(1, 3, 1).unwrap().contiguous().unwrap();
        let (cos, sin) = rotary.plain_cos_sin(4, 1).unwrap();

        let step = head.forward(&e, &last, None, &cos, &sin, 4).unwrap();
        assert_eq!(
            step.sample_hidden.dims(),
            &[1, 1, cfg.text_config.hidden_size]
        );
        assert_eq!(step.multi_stream.dims(), &[1, 1, wide]);
        let v: Vec<f32> = step.sample_hidden.flatten_all().unwrap().to_vec1().unwrap();
        assert!(v.iter().all(|x| x.is_finite()));

        // Chained: the second step reads the head's own multi stream,
        // not the target's and not the collapse.
        let (cos, sin) = rotary.plain_cos_sin(5, 1).unwrap();
        let step2 = head
            .forward(&e, &step.multi_stream, None, &cos, &sin, 5)
            .unwrap();
        assert_eq!(step2.multi_stream.dims(), &[1, 1, wide]);
    }

    /// Handing the head the collapsed hidden state instead of the
    /// pre-mixer stream is the mistake the shapes invite — both are
    /// "the hidden state" and only one is right. It is refused by width
    /// rather than silently broadcast.
    #[test]
    fn the_head_refuses_the_collapsed_hidden_state() {
        use crate::harness::arch::qwen4_exp::mtp::MtpHead;
        let cfg = Config::from_config_json(TINY).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        candle_core::safetensors::save(&tensors(&cfg.text_config), &path).unwrap();
        let vb =
            unsafe { ShardedSafeTensors::var_builder(&[&path], DType::F32, &Device::Cpu).unwrap() };
        let rotary = Arc::new(rotary_for(&cfg.text_config, DType::F32, &Device::Cpu).unwrap());
        let mut head = MtpHead::load(&cfg.text_config, rotary.clone(), None, &vb).unwrap();

        let h = cfg.text_config.hidden_size;
        let collapsed = Tensor::zeros((1, 1, h), DType::F32, &Device::Cpu).unwrap();
        let e = Tensor::zeros((1, 1, h), DType::F32, &Device::Cpu).unwrap();
        let (cos, sin) = rotary.plain_cos_sin(0, 1).unwrap();
        let err = head
            .forward(&e, &collapsed, None, &cos, &sin, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("pre-final-mixer"), "got: {err}");
    }
}
