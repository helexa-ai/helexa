//! QSA — the sparse-attention indexer's block selection.
//!
//! The 12 full-attention layers (and the MTP layer) do not attend over
//! every visible position. A small side-channel — 4 query heads and a
//! single key head of 128 dims, projected by `index_qk_proj` — scores
//! *blocks* of 4 consecutive visible positions, and only the best 512
//! blocks are attended. That is a 2048-token budget over a 262,144-token
//! window, which is why decode degrades only ~20% from 0 to 64k.
//!
//! [`BlockSelector`] is the selection arithmetic: pooling visible keys
//! into blocks, scoring them, and turning the scores into a position
//! set. [`Indexer`] wraps it in the layer's own machinery — the fused
//! `index_qk_proj`, the two layer norms, the rotation, and the second
//! KV cache the epic's per-token arithmetic omitted. The mask itself
//! stays with the attention layer.
//!
//! ```text
//! keys [n_visible, 128]  (raw: pre-norm, pre-RoPE, straight off the cache)
//!   │
//!   ├─ complete blocks of 4 ─► mean in f32 ─► k_layernorm ─► RoPE(block start)
//!   │                                                          │
//!   │   q = RoPE(q_layernorm(q), pos)   [4, 128] ──────────────┤
//!   │                                                          ▼
//!   ├─ score = relu(q @ pooled^T).sum(heads) / sqrt(128)   [n_blocks]
//!   ├─ top-512 blocks ─► expand each to its 4 positions
//!   └─ + the n_visible mod 4 tail positions, never scored, always kept
//! ```
//!
//! Two of those steps are the ones to get right:
//!
//! 1. **The ReLU is before the head sum.** Summing signed scores lets a
//!    head that strongly rejects a block cancel one that wants it, which
//!    is a different model that still produces text.
//! 2. **The tail is unconditional.** The `n_visible mod 4` most recent
//!    positions never form a complete block, are never scored, and are
//!    always attended — including the query's own position, which is
//!    why dropping them is not a subtle degradation but a broken
//!    causal chain.
//!
//! Below the budget the selection is a no-op — every complete block is
//! selected and the tail is appended, so the result is dense causal
//! attention. That makes short-prompt parity against a dense
//! implementation an exact test rather than a tolerance, and it is the
//! cheapest correctness gate this architecture offers.
//!
//! See `doc/qwen4_exp-port-spec.md` §3.

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, IndexOp, Module, Tensor};
use candle_nn::Linear;
use candle_nn::var_builder::ShardedVarBuilder;

use crate::harness::arch::qwen3_5::rmsnorm::Qwen3_5RmsNorm;
use crate::harness::arch::qwen3_5::rope::{RotaryEmbedding, apply_partial_rotary};

use super::config::TextConfig as Qwen4ExpTextConfig;

/// The indexer's geometry, from `config.json`.
/// The positions one query may attend, ascending.
///
/// The reference derives this from the attention mask
/// (`torch.nonzero(visible_token_indices[b, 0, q])`) and forms blocks
/// from whichever positions survive, in order. Under a plain causal
/// mask that is exactly `0..n`, which is worth representing without
/// materialising: the set reaches the context window in size and is
/// rebuilt for every query, so a `Vec` per query would cost more than
/// the selection it feeds.
///
/// [`Sparse`] is the general case — left padding, ragged batches, any
/// mask with holes. Both are handled by the same arithmetic below,
/// which is the point: block `b` covers *set positions*
/// `b * block_size ..`, never *absolute positions*, and those coincide
/// only when the set is contiguous from zero.
///
/// [`Sparse`]: VisibleSet::Sparse
#[derive(Debug, Clone, Copy)]
pub enum VisibleSet<'a> {
    /// Every position `0..n` — a plain causal mask.
    Contiguous(usize),
    /// Exactly these positions, ascending and without duplicates.
    Sparse(&'a [usize]),
}

impl VisibleSet<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Contiguous(n) => *n,
            Self::Sparse(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `i`th visible position.
    fn at(&self, i: usize) -> usize {
        match self {
            Self::Contiguous(_) => i,
            Self::Sparse(v) => v[i],
        }
    }
}

pub struct BlockSelector {
    n_heads: usize,
    head_dim: usize,
    /// Positions per block — `indexer_compress_ratio`, 4.
    block_size: usize,
    /// `indexer_budget` in **tokens**, not blocks.
    budget: usize,
}

impl BlockSelector {
    pub fn new(n_heads: usize, head_dim: usize, block_size: usize, budget: usize) -> Result<Self> {
        ensure!(n_heads >= 1, "indexer_n_heads must be >= 1");
        ensure!(head_dim >= 1, "indexer_head_dim must be >= 1");
        ensure!(block_size >= 1, "indexer_compress_ratio must be >= 1");
        ensure!(
            budget.is_multiple_of(block_size),
            "indexer_budget ({budget}) must be a whole number of blocks of {block_size}"
        );
        Ok(Self {
            n_heads,
            head_dim,
            block_size,
            budget,
        })
    }

    /// How many blocks may be selected: `indexer_budget /
    /// indexer_compress_ratio`, 512 for the shipped config.
    pub fn block_topk(&self) -> usize {
        self.budget / self.block_size
    }

    /// Complete blocks over `n_visible` causally visible positions. The
    /// remainder is the tail, and is not a block.
    pub fn n_blocks(&self, n_visible: usize) -> usize {
        n_visible / self.block_size
    }

    /// The position each block starts at — where its pooled key is
    /// RoPE'd, **not** the position it is scored against.
    ///
    /// Block `b` begins at the `b * block_size`-th **visible** position,
    /// which is `b * block_size` only when the set is contiguous from
    /// zero. Rotating a pooled key at the wrong absolute position is
    /// silent: the scores stay finite and the selection stays plausible.
    pub fn block_starts(&self, visible: &VisibleSet) -> Vec<usize> {
        (0..self.n_blocks(visible.len()))
            .map(|b| visible.at(b * self.block_size))
            .collect()
    }

    /// Mean-pool the visible keys into blocks.
    ///
    /// `keys`: `[n_visible, head_dim]`, raw off the indexer cache. The
    /// tail is dropped — it is never pooled and never scored.
    ///
    /// The mean is taken in f32 whatever the cache dtype, and the result
    /// **stays f32**. A bf16 accumulation of four keys loses the small
    /// ones outright, and casting the f32 mean straight back is no
    /// better: one bf16 tick near 0.25 is 0.002, wider than the
    /// difference the mean exists to carry. The caller normalises and
    /// RoPEs this in f32 and casts once, at the matmul.
    pub fn pool(&self, keys: &Tensor) -> candle_core::Result<Tensor> {
        let (n_visible, dim) = keys.dims2()?;
        debug_assert_eq!(dim, self.head_dim);
        let blocks = self.n_blocks(n_visible);
        if blocks == 0 {
            return Tensor::zeros((0, dim), DType::F32, keys.device());
        }
        keys.narrow(0, 0, blocks * self.block_size)?
            .to_dtype(DType::F32)?
            .reshape((blocks, self.block_size, dim))?
            .mean(1)
    }

    /// Score every block for one query position.
    ///
    /// `q`: `[n_heads, head_dim]`, already layer-normed and RoPE'd at
    /// the query's own position. `pooled`: `[n_blocks, head_dim]`,
    /// already layer-normed and RoPE'd at each block's start.
    /// Returns `[n_blocks]`.
    pub fn scores(&self, q: &Tensor, pooled: &Tensor) -> candle_core::Result<Tensor> {
        debug_assert_eq!(q.dims2()?, (self.n_heads, self.head_dim));
        // f32 for the same reason `pool` is: this is a *selection*
        // function. See the note there and on the batched path in
        // `Indexer::positions_from`.
        let per_head = q
            .to_dtype(DType::F32)?
            .matmul(&pooled.to_dtype(DType::F32)?.t()?)?
            .relu()?;
        per_head.sum(0)? / (self.head_dim as f64).sqrt()
    }

    /// Turn block scores into the visible positions the main attention
    /// may see, ascending.
    ///
    /// Ties are broken towards the earlier block, which matters only for
    /// reproducibility — the reference's `topk` does the same.
    pub fn select(&self, scores: &[f32], visible: &VisibleSet) -> Result<Vec<usize>> {
        let n_visible = visible.len();
        let blocks = self.n_blocks(n_visible);
        ensure!(
            scores.len() == blocks,
            "expected {blocks} block scores for {n_visible} visible positions, got {}",
            scores.len()
        );

        let mut order: Vec<usize> = (0..blocks).collect();
        let keep = self.block_topk().min(blocks);
        if keep < blocks {
            order.sort_by(|a, b| {
                scores[*b]
                    .partial_cmp(&scores[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            });
            order.truncate(keep);
            order.sort_unstable();
        }

        // Indices into the visible set, not absolute positions. They
        // coincide only when the set is contiguous from zero, and
        // conflating them is what this issue (#324) is about.
        let tail_start = blocks * self.block_size;
        let mut positions = Vec::with_capacity(keep * self.block_size + (n_visible - tail_start));
        for b in order {
            let start = b * self.block_size;
            positions.extend((start..start + self.block_size).map(|i| visible.at(i)));
        }
        // The tail never competes for the budget. It holds the query's
        // own position.
        positions.extend((tail_start..n_visible).map(|i| visible.at(i)));
        // Ascending is the contract `dense_mask` relies on, and it
        // holds without sorting: `order` is ascending, `visible.at` is
        // monotonic in its index, and the tail's indices all follow the
        // blocks'. Asserted rather than enforced, so a future change
        // that breaks the invariant is caught instead of hidden by a
        // sort that makes it look fine.
        debug_assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "selected positions must be ascending and distinct: {positions:?}"
        );
        Ok(positions)
    }

    /// Whether the selection can bind at all at this depth. Below the
    /// budget it cannot, and the layer is free to skip scoring entirely
    /// and attend densely — same answer, no indexer work.
    pub fn is_dense(&self, n_visible: usize) -> bool {
        self.n_blocks(n_visible) <= self.block_topk()
    }
}

/// The indexer as a layer: projection, norms, rotation, and its own KV
/// cache, wrapped around [`BlockSelector`].
///
/// ```text
/// hidden [B,L,2560] ─ index_qk_proj ─┬─ q  [B,L,4,128] ─ q_layernorm ─ RoPE(own pos)
///                                    └─ k  [B,L,128] ─────────────────► cache (raw)
///                                                                        │
///        pooled blocks ◄─ RoPE(block start) ◄─ k_layernorm ◄─ mean(f32) ◄┘
/// ```
///
/// Three orderings matter and none of them are guessable from the
/// shapes:
///
/// 1. **The cached key is raw** — pre-norm and pre-RoPE. Normalising or
///    rotating before the cache would rotate each key at its own
///    position, but a pooled block is rotated once at the block's
///    *first* position. Caching post-RoPE quietly makes every block's
///    position wrong except its first member's.
/// 2. **Pooling comes before the norm**, not after: `mean` then
///    `k_layernorm`, so the block's key is normalised as a block.
/// 3. **`index_qk_proj` is fused, and the split is not a halving.** The
///    first `n_heads * head_dim` output channels are the queries and
///    the last `kv_heads * head_dim` are the single index key — 512 and
///    128 of 640, not 320 and 320.
///
/// This is the second KV cache: 12 layers x 1 head x 128 dims, about
/// 3 KiB/token at bf16 on top of the main 24 KiB. llama.cpp measures
/// 2304 MB of it beside 6144 MB of main cache at the full 262k window,
/// so it is a ~27% surcharge and belongs in any `kv_budget_mb`
/// arithmetic (#310, #315).
pub struct Indexer {
    /// Fused `index_qk_proj`: `[n_heads * head_dim + kv_heads * head_dim, hidden]`.
    qk_proj: Linear,
    q_layernorm: Qwen3_5RmsNorm,
    k_layernorm: Qwen3_5RmsNorm,
    selector: BlockSelector,
    n_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    /// Raw index keys, `(B, T, kv_heads * head_dim)`. Pre-norm,
    /// pre-RoPE — see the note above.
    key_cache: Option<Tensor>,
}

impl Indexer {
    /// `vb` should be `.pp(...)`-ed to the **indexer's** prefix —
    /// `self_attn.indexer`, not `self_attn` — so the tensors resolve as
    /// `index_qk_proj`, `q_layernorm`, `k_layernorm`. Every dimension comes from the config rather than
    /// the caller, so a layer cannot be built against a geometry the
    /// checkpoint does not declare.
    pub fn load(vb: &ShardedVarBuilder, cfg: &Qwen4ExpTextConfig) -> Result<Self> {
        let (n_heads, kv_heads) = (cfg.indexer_n_heads, cfg.indexer_kv_heads);
        let head_dim = cfg.indexer_head_dim;
        let fused = (n_heads + kv_heads) * head_dim;
        let weight = vb
            .pp("index_qk_proj")
            .get((fused, cfg.hidden_size), "weight")
            .with_context(|| format!("load '{}/index_qk_proj/weight'", vb.prefix()))?;
        Ok(Self {
            qk_proj: Linear::new(weight, None),
            q_layernorm: Qwen3_5RmsNorm::load(&vb.pp("q_layernorm"), head_dim, cfg.rms_norm_eps)?,
            k_layernorm: Qwen3_5RmsNorm::load(&vb.pp("k_layernorm"), head_dim, cfg.rms_norm_eps)?,
            selector: BlockSelector::new(
                n_heads,
                head_dim,
                cfg.indexer_compress_ratio,
                cfg.indexer_budget,
            )?,
            n_heads,
            kv_heads,
            head_dim,
            key_cache: None,
        })
    }

    /// Build an indexer from parts, for tests in sibling modules that
    /// have no VarBuilder to load from. The norms carry zero weight, so
    /// `(1 + w)` leaves a plain RMS normalisation.
    #[cfg(test)]
    pub(crate) fn from_parts(
        qk_proj: Linear,
        selector: BlockSelector,
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let norm = || {
            Qwen3_5RmsNorm::from_weight(
                Tensor::zeros(head_dim, DType::F32, &candle_core::Device::Cpu).unwrap(),
                1e-6,
                None,
            )
        };
        Self {
            qk_proj,
            q_layernorm: norm(),
            k_layernorm: norm(),
            selector,
            n_heads,
            kv_heads,
            head_dim,
            key_cache: None,
        }
    }

    pub fn selector(&self) -> &BlockSelector {
        &self.selector
    }

    /// Capture the raw key cache for a prefix snapshot.
    ///
    /// A shallow clone, like the attention K/V it travels with: the
    /// cache is only ever *replaced* by a `cat` into a fresh
    /// allocation, never written in place, so the snapshot stays valid
    /// after the live cache moves on.
    pub fn snapshot_keys(&self) -> Option<Tensor> {
        self.key_cache.clone()
    }

    /// Replace the key cache from a snapshot.
    pub fn restore_keys(&mut self, keys: Option<&Tensor>) {
        self.key_cache = keys.cloned();
    }

    /// Drop the indexer's cache. Must happen with the main KV clear —
    /// a stale indexer cache selects blocks of another request's text.
    pub fn clear_cache(&mut self) {
        self.key_cache = None;
    }

    /// The pooled, normed and rotated key of every complete block of the
    /// cache, `(n_blocks, head_dim)`, or `None` before the first block.
    /// What a decode engine taking over this sequence must start from
    /// when the blocks were rotated at M-RoPE positions (#314).
    pub fn pooled_keys(
        &self,
        rope: &RotaryEmbedding,
        axes: Option<&Tensor>,
    ) -> candle_core::Result<Option<Tensor>> {
        let Some(cache) = &self.key_cache else {
            return Ok(None);
        };
        let total = cache.dims()[1];
        if self.selector.n_blocks(total) == 0 {
            return Ok(None);
        }
        let keys = self.block_keys(cache, rope, total, axes)?;
        Ok(Some(keys.i((0, 0))?))
    }

    /// How many positions the indexer has seen.
    pub fn cached_len(&self) -> usize {
        self.key_cache.as_ref().map_or(0, |c| c.dims()[1])
    }

    /// Split the fused projection into normed queries and raw keys.
    ///
    /// Returns `q` as `(B, n_heads, L, head_dim)` — normed, unrotated —
    /// and `k` as `(B, L, kv_heads * head_dim)`, untouched.
    fn project(&self, hidden: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let (b, l, _) = hidden.dims3()?;
        let qk = self.qk_proj.forward(hidden)?;
        let q_width = self.n_heads * self.head_dim;
        let q = qk
            .narrow(D::Minus1, 0, q_width)?
            .reshape((b, l, self.n_heads, self.head_dim))?;
        let q = self
            .q_layernorm
            .forward(&q)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qk
            .narrow(D::Minus1, q_width, self.kv_heads * self.head_dim)?
            .contiguous()?;
        Ok((q, k))
    }

    /// Pool the cache into blocks, norm them, and rotate each at its own
    /// block's first position. `(B, 1, n_blocks, head_dim)`.
    ///
    /// With `axes`, "position" is that first member's place on the three
    /// M-RoPE axes (upstream rotates the pooled key with the full cos/sin
    /// of the block's first token), which is what an image changes.
    pub fn block_keys(
        &self,
        cache: &Tensor,
        rope: &RotaryEmbedding,
        total: usize,
        axes: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let b = cache.dims()[0];
        // The cache holds every past position, so the poolable set is
        // the contiguous 0..total. When a padded or ragged batch can
        // reach here this becomes `Sparse` of that row's live positions.
        let starts = self.selector.block_starts(&VisibleSet::Contiguous(total));
        let mut pooled = Vec::with_capacity(b);
        for row in 0..b {
            pooled.push(self.selector.pool(&cache.i(row)?)?);
        }
        let pooled = Tensor::stack(&pooled, 0)?.to_dtype(cache.dtype())?;
        let normed = self.k_layernorm.forward(&pooled)?.unsqueeze(1)?;
        let (cos, sin) = match axes {
            Some(axes) => {
                let idx: Vec<u32> = starts.iter().map(|&s| s as u32).collect();
                let idx = Tensor::from_vec(idx, starts.len(), axes.device())?;
                rope.mrope_cos_sin(&axes.index_select(&idx, 1)?)?
            }
            None => rope.cos_sin_at(&starts)?,
        };
        apply_partial_rotary(&normed, &cos, &sin, rope.rotary_dim())
    }

    /// The additive attention mask for this step: `(B, 1, L, past + L)`,
    /// `0` where the query may attend and `-inf` where it may not.
    ///
    /// Same shape and convention as `qwen3_5`'s own causal mask, so it
    /// goes where that one goes — and it is already causal, since the
    /// selection only ever offers positions at or behind the query.
    ///
    /// **This mask must not reach the flash-attn path.** That path takes
    /// `attn_mask.is_some()` as "apply causal masking" and never reads
    /// the tensor, so a QSA mask handed to it is silently replaced by a
    /// dense causal one — the model runs, the budget does nothing, and
    /// the only symptom is that long context costs what it always did.
    /// Whether QSA can use flash-attn at all is an open question in the
    /// spec (a gather, not a mask, is what the kernel would need);
    /// until it is answered, a layer building this must take the eager
    /// path.
    ///
    /// The dense `[L, S]` form is the correctness-first one. The spec is
    /// explicit that a serving implementation should gather the selected
    /// positions instead of materialising a mask over the whole window —
    /// at 262k that is a 68 G-element tensor per layer.
    pub fn attention_mask(
        &mut self,
        hidden: &Tensor,
        rope: &RotaryEmbedding,
        past_len: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = hidden.dims3()?;
        let visible = self.visible_positions(hidden, rope, past_len)?;
        Ok(dense_mask(
            &visible,
            batch,
            seq_len,
            past_len + seq_len,
            hidden.device(),
            dtype,
        )?)
    }

    /// The mask this step needs, or `None` when the selection cannot
    /// bind at this depth.
    ///
    /// This is the serving entry point. Below the budget the mask would
    /// be the plain causal mask exactly, so `None` lets the caller keep
    /// the one it already has — and keep the flash path, which an
    /// additive mask forecloses. The cache is advanced either way.
    ///
    /// The saving is not just the mask: below the budget the pooling,
    /// the rotation of the block keys and the scoring are all skipped,
    /// because their answer is known.
    ///
    /// `axes`, when given, is every position's place on the three M-RoPE
    /// axes, `(3, past_len + L)` u32 — see [`Positions`]. `None` means a
    /// position's place is its index on all three.
    pub fn binding_mask(
        &mut self,
        hidden: &Tensor,
        rope: &RotaryEmbedding,
        past_len: usize,
        dtype: DType,
        axes: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        let (batch, seq_len, _) = hidden.dims3()?;
        let (q, cache) = self.advance(hidden, past_len)?;
        let total = cache.dims()[1];
        if self.selector.is_dense(total) {
            return Ok(None);
        }
        let visible = self.positions_from(&q, &cache, rope, past_len, axes)?;
        Ok(Some(dense_mask(
            &visible,
            batch,
            seq_len,
            total,
            hidden.device(),
            dtype,
        )?))
    }

    /// The positions each query may attend, as `[batch][query]`.
    ///
    /// `past_len` is the query's sequence offset, so query `i` sits at
    /// absolute position `past_len + i` and sees `past_len + i + 1`
    /// positions.
    ///
    /// The pooling and scoring are batched — one matmul covers every
    /// query against every block — because a block's pooled key does not
    /// depend on which query is looking at it. Only the top-k runs per
    /// query, over the prefix of blocks that query can see. The
    /// reference is a double loop over batch x query position; it is an
    /// oracle, not a design.
    pub fn visible_positions(
        &mut self,
        hidden: &Tensor,
        rope: &RotaryEmbedding,
        past_len: usize,
    ) -> Result<Vec<Vec<Vec<usize>>>> {
        let (q, cache) = self.advance(hidden, past_len)?;
        self.positions_from(&q, &cache, rope, past_len, None)
    }

    /// [`Self::visible_positions`] with explicit M-RoPE positions.
    pub fn visible_positions_at(
        &mut self,
        hidden: &Tensor,
        rope: &RotaryEmbedding,
        past_len: usize,
        axes: Option<&Tensor>,
    ) -> Result<Vec<Vec<Vec<usize>>>> {
        let (q, cache) = self.advance(hidden, past_len)?;
        self.positions_from(&q, &cache, rope, past_len, axes)
    }

    /// Project this step and extend the cache. Every entry point goes
    /// through here, because a step that skipped it would leave the
    /// indexer's cache missing keys that later blocks pool.
    fn advance(&mut self, hidden: &Tensor, past_len: usize) -> Result<(Tensor, Tensor)> {
        let (_, seq_len, _) = hidden.dims3()?;
        let (q, k) = self.project(hidden)?;
        let cache = match self.key_cache.take() {
            Some(prev) => Tensor::cat(&[&prev, &k], 1)?,
            None => k,
        };
        let total = cache.dims()[1];
        // This equality is also what makes the visible set contiguous:
        // every query's set is built as `Contiguous(past_len + i + 1)`,
        // which describes the batch only while one scalar `past_len`
        // does. A ragged or left-padded batch presents a padded `total`
        // that no single `past_len` matches, and trips this — which is
        // the intent, because the alternative is a selection computed
        // against the wrong past that still looks plausible (#324).
        ensure!(
            total == past_len + seq_len,
            "indexer cache holds {total} positions but the queries start at {past_len} \
             and run for {seq_len} — the cache and the main KV have diverged, or this \
             is a ragged/padded batch whose visible set is no longer contiguous. The \
             latter needs the set derived from the attention mask (VisibleSet::Sparse) \
             rather than from a count (#324)."
        );
        self.key_cache = Some(cache.clone());
        Ok((q, cache))
    }

    fn positions_from(
        &self,
        q: &Tensor,
        cache: &Tensor,
        rope: &RotaryEmbedding,
        past_len: usize,
        axes: Option<&Tensor>,
    ) -> Result<Vec<Vec<Vec<usize>>>> {
        let (batch, _, seq_len, _) = q.dims4()?;
        let total = cache.dims()[1];

        // Queries rotate at their own positions: contiguous indices, or
        // their places on the M-RoPE axes.
        let (cos, sin) = match axes {
            Some(axes) => rope.mrope_cos_sin(&axes.narrow(1, past_len, seq_len)?)?,
            None => rope.plain_cos_sin(past_len, seq_len)?,
        };
        let q = apply_partial_rotary(q, &cos, &sin, rope.rotary_dim())?;

        let n_blocks = self.selector.n_blocks(total);
        if n_blocks == 0 {
            // Nothing is poolable yet; every query is all tail.
            return Ok((0..batch)
                .map(|_| (0..seq_len).map(|i| (0..=past_len + i).collect()).collect())
                .collect());
        }
        let blocks = self.block_keys(cache, rope, total, axes)?;

        // relu(q . k) summed over heads, for every (query, block) pair
        // in one batched matmul: every head and query shares the same
        // block keys, so fold them into the row axis rather than
        // broadcasting the keys across heads.
        //
        // In f32, matching upstream, which casts both operands before
        // the matmul (`torch.matmul(q.float(), block_key_states.float()
        // .transpose(-1, -2))`). It is not a rounding nicety: these
        // scores feed a top-k over as many as 65,536 blocks, and the
        // output is the *set of positions a query may attend*. Two
        // blocks whose f32 scores differ by less than a bf16 tick —
        // 0.03125 near 4.0 — compare equal in bf16 and the tie-break
        // decides instead, so bf16 does not perturb the answer, it
        // changes which past the model sees. Same argument as `pool`,
        // which we already got right.
        let q_rows = q
            .reshape((batch, self.n_heads * seq_len, self.head_dim))?
            .to_dtype(DType::F32)?;
        let keys = blocks
            .squeeze(1)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?;
        let per_head = q_rows
            .matmul(&keys)?
            .reshape((batch, self.n_heads, seq_len, n_blocks))?
            .relu()?;
        let scores = (per_head.sum(1)? / (self.head_dim as f64).sqrt())?.to_vec3::<f32>()?;

        let mut out = Vec::with_capacity(batch);
        for row in scores.iter().take(batch) {
            let mut per_query = Vec::with_capacity(seq_len);
            for (i, all_blocks) in row.iter().enumerate().take(seq_len) {
                // Contiguous because `model.rs` builds the causal mask
                // itself and no padding mask reaches this arch (#324).
                // The moment one can, this is where the row's live
                // positions are derived from it.
                let visible = VisibleSet::Contiguous(past_len + i + 1);
                // Only blocks wholly behind this query exist for it.
                let visible_blocks = self.selector.n_blocks(visible.len());
                per_query.push(
                    self.selector
                        .select(&all_blocks[..visible_blocks], &visible)?,
                );
            }
            out.push(per_query);
        }
        Ok(out)
    }
}

/// Expand per-query position sets into the additive `(B, 1, L, S)` mask
/// `qwen3_5`'s attention already takes.
fn dense_mask(
    visible: &[Vec<Vec<usize>>],
    batch: usize,
    seq_len: usize,
    total: usize,
    device: &candle_core::Device,
    dtype: DType,
) -> candle_core::Result<Tensor> {
    let mut mask = vec![f32::NEG_INFINITY; batch * seq_len * total];
    for (b, row) in visible.iter().enumerate() {
        for (i, positions) in row.iter().enumerate() {
            let base = (b * seq_len + i) * total;
            for p in positions {
                mask[base + p] = 0.0;
            }
        }
    }
    Tensor::from_vec(mask, (batch, 1, seq_len, total), device)?.to_dtype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// The shipped geometry, shrunk where the numbers do not matter:
    /// 4 heads of 8 dims, blocks of 4, and a budget of 3 blocks so the
    /// selection actually has to choose.
    fn small() -> BlockSelector {
        BlockSelector::new(4, 8, 4, 12).unwrap()
    }

    fn shipped() -> BlockSelector {
        BlockSelector::new(4, 128, 4, 2048).unwrap()
    }

    #[test]
    fn shipped_geometry_selects_512_blocks() {
        let qsa = shipped();
        assert_eq!(qsa.block_topk(), 512);
        // 2048 tokens of budget over the full window.
        assert_eq!(qsa.block_topk() * 4, 2048);
    }

    /// Blocks are formed from consecutive **visible** positions, not
    /// consecutive absolute ones (#324).
    ///
    /// The reference takes `nonzero` of the mask and chunks whatever
    /// survives, in order. With holes in the visible set the two
    /// readings diverge completely: under the old arithmetic the query
    /// would be handed positions 4..8, which here are not merely the
    /// wrong block — 4, 6, 8, 9 and 10 are positions the mask forbids
    /// it from seeing at all.
    #[test]
    fn blocks_are_cut_from_the_visible_set_not_the_position_axis() {
        // block_size 4, budget 4 => one block survives the top-k.
        let qsa = BlockSelector::new(2, 1, 4, 4).unwrap();
        let live = [3usize, 5, 7, 11, 13, 17, 19, 23, 29];
        let visible = VisibleSet::Sparse(&live);

        assert_eq!(qsa.n_blocks(visible.len()), 2);
        // Block 0 begins at visible[0] = 3, block 1 at visible[4] = 13.
        assert_eq!(qsa.block_starts(&visible), vec![3, 13]);

        // Score block 1 above block 0, so only block 1 is kept.
        let got = qsa.select(&[0.1f32, 0.9], &visible).unwrap();
        assert_eq!(
            got,
            vec![13, 17, 19, 23, 29],
            "block 1 is visible[4..8], and the tail is visible[8..]"
        );
        // The failure this pins: index arithmetic would give 4..8 plus 8.
        assert!(
            !got.contains(&4) && !got.contains(&8),
            "positions the mask forbids must never be selected: {got:?}"
        );
    }

    /// The two representations must agree wherever both are valid.
    ///
    /// `Contiguous(n)` is an optimisation for the causal case, not a
    /// different rule — if it can disagree with the explicit list of the
    /// same positions, one of the two paths is wrong and only the
    /// explicit one is checked against the reference.
    #[test]
    fn contiguous_and_sparse_agree_on_the_same_positions() {
        let qsa = BlockSelector::new(2, 1, 4, 8).unwrap();
        for n in [1usize, 4, 7, 8, 9, 15, 23] {
            let explicit: Vec<usize> = (0..n).collect();
            let scores = vec![0.5f32; qsa.n_blocks(n)];
            let a = qsa.select(&scores, &VisibleSet::Contiguous(n)).unwrap();
            let b = qsa.select(&scores, &VisibleSet::Sparse(&explicit)).unwrap();
            assert_eq!(a, b, "representations disagree at n={n}");
            assert_eq!(
                qsa.block_starts(&VisibleSet::Contiguous(n)),
                qsa.block_starts(&VisibleSet::Sparse(&explicit)),
                "block starts disagree at n={n}"
            );
        }
    }

    /// The cheapest gate in the architecture: below the budget, the
    /// selection returns every visible position, so a short prompt must
    /// be bit-comparable to dense causal attention.
    #[test]
    fn below_budget_selection_is_dense() {
        let qsa = shipped();
        for n_visible in [1usize, 3, 4, 7, 2047, 2048] {
            assert!(qsa.is_dense(n_visible), "{n_visible} should be dense");
            let scores = vec![0.0f32; qsa.n_blocks(n_visible)];
            let got = qsa
                .select(&scores, &VisibleSet::Contiguous(n_visible))
                .unwrap();
            assert_eq!(
                got,
                (0..n_visible).collect::<Vec<_>>(),
                "{n_visible} visible positions should all be attended"
            );
        }
        // One block past the budget it can bind.
        assert!(!qsa.is_dense(2052));
    }

    /// The tail is not scored and not budgeted. Here every block is
    /// beaten out of a full budget, and the three tail positions —
    /// including the query's own — must still come back.
    #[test]
    fn the_tail_is_always_attended() {
        let qsa = small();
        // 19 visible: 4 complete blocks (16 positions) + a 3-position tail.
        let n_visible = 19;
        assert_eq!(qsa.n_blocks(n_visible), 4);
        // Block 2 is worthless; with topk 3 it is the one dropped.
        let scores = [0.9f32, 0.8, 0.1, 0.7];
        let got = qsa
            .select(&scores, &VisibleSet::Contiguous(n_visible))
            .unwrap();
        let want: Vec<usize> = (0..8).chain(12..19).collect();
        assert_eq!(got, want);
        assert!(got.contains(&(n_visible - 1)), "the query's own position");
    }

    /// ReLU before the head sum. Head 0 likes block 0 a little; head 1
    /// hates it a lot. A signed sum ranks block 0 last; the reference
    /// ranks it first, because rejection is clamped to indifference.
    #[test]
    fn relu_precedes_the_head_sum() {
        let dev = Device::Cpu;
        let qsa = BlockSelector::new(2, 1, 4, 8).unwrap();
        let q = Tensor::from_vec(vec![1.0f32, 1.0], (2, 1), &dev).unwrap();
        // block 0: +2 for head 0, -5 for head 1.  block 1: +1, +1.
        let pooled = Tensor::from_vec(vec![2.0f32, 1.0], (2, 1), &dev).unwrap();
        let scores: Vec<f32> = qsa.scores(&q, &pooled).unwrap().to_vec1().unwrap();
        // Both heads share the query here, so the point is made by the
        // per-head clamp: 2 + 2 = 4 beats 1 + 1 = 2.
        assert!(scores[0] > scores[1]);

        // Now give head 1 the opposite sign and check the clamp holds.
        let q = Tensor::from_vec(vec![1.0f32, -2.5], (2, 1), &dev).unwrap();
        let scores: Vec<f32> = qsa.scores(&q, &pooled).unwrap().to_vec1().unwrap();
        // head 0: relu(2) = 2, head 1: relu(-5) = 0  ->  2
        // signed would be 2 - 5 = -3, which loses to block 1's -1.5.
        assert!(
            (scores[0] - 2.0).abs() < 1e-6,
            "expected the negative head clamped away, got {scores:?}"
        );
        assert!(scores[0] > scores[1], "got {scores:?}");
    }

    /// Pooling accumulates in f32 even when the cache is bf16, and keeps
    /// the result there. Four keys whose sum a bf16 accumulator cannot
    /// represent: 1.0 + 3 x 0.001 rounds straight back to 1.0, so a bf16
    /// mean is exactly 0.25 — and so is an f32 mean cast back to bf16,
    /// because the true 0.2507 sits below the first bf16 tick above
    /// 0.25. Both mistakes land on the same wrong number, which is why
    /// Scoring is f32 even when the cache is bf16, because it decides
    /// *which past a query sees*, not merely by how much.
    ///
    /// Upstream casts both operands before the matmul
    /// (`torch.matmul(q.float(), block_key_states.float().T)`); we did
    /// not, and ran the matmul, the relu and the sum over heads in the
    /// model dtype.
    ///
    /// The construction is the whole argument. Two blocks, four heads,
    /// per-head contributions of 1.0 and — for one head of one block —
    /// 1.0078125, which is 1 + 2^-7 and therefore exact in bf16. Their
    /// sums are 4.0 and 4.0078125, and bf16's tick near 4.0 is 2^-5 =
    /// 0.03125, so the second rounds back onto the first. The inputs
    /// survive the dtype; the *comparison* does not. In bf16 the two
    /// blocks tie and `select`'s index tie-break picks the wrong one,
    /// silently, for as long as the model is served.
    #[test]
    fn scoring_is_f32_even_when_the_cache_is_bf16() {
        let dev = Device::Cpu;
        // Budget 4 over 4-wide blocks keeps exactly one block, so the
        // comparison decides the answer rather than being absorbed by a
        // budget large enough to take both.
        let qsa = BlockSelector::new(4, 2, 4, 4).unwrap();

        // Block 0 reads dimension 0 of each head, block 1 reads
        // dimension 1, so the two scores are independent sums.
        let pooled = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (2, 2), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let q = Tensor::from_vec(
            vec![
                1.0f32, 1.0, // head 0: block 0 <- 1.0, block 1 <- 1.0
                1.0, 1.0, // head 1
                1.0, 1.0, // head 2
                1.0, 1.0078125, // head 3: block 1 gets the extra tick
            ],
            (4, 2),
            &dev,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();

        let scores: Vec<f32> = qsa.scores(&q, &pooled).unwrap().to_vec1().unwrap();
        assert!(
            scores[1] > scores[0],
            "bf16 scoring lost the distinction between the blocks: {scores:?}"
        );
        // And the selection that rests on it picks the right block.
        assert_eq!(
            qsa.select(&scores, &VisibleSet::Contiguous(8)).unwrap(),
            vec![4, 5, 6, 7],
            "the higher-scoring block should be the one kept"
        );
    }

    /// this asserts the value rather than the dtype.
    #[test]
    fn pooling_accumulates_in_f32() {
        let dev = Device::Cpu;
        let qsa = BlockSelector::new(4, 1, 4, 8).unwrap();
        let keys = Tensor::from_vec(vec![1.0f32, 0.001, 0.001, 0.001], (4, 1), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let pooled_t = qsa.pool(&keys).unwrap();
        assert_eq!(pooled_t.dtype(), DType::F32);
        let pooled: Vec<f32> = pooled_t.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            (pooled[0] - 0.25).abs() > 1e-4,
            "a bf16 accumulation, or an f32 one cast back, gives exactly \
             0.25; got {pooled:?}"
        );
        assert!((pooled[0] - 0.2507).abs() < 1e-3, "got {pooled:?}");
    }

    /// The tail is dropped from pooling, and a prompt shorter than one
    /// block pools nothing at all.
    #[test]
    fn pooling_drops_the_tail() {
        let dev = Device::Cpu;
        let qsa = small();
        let keys = Tensor::zeros((11, 8), DType::BF16, &dev).unwrap();
        assert_eq!(qsa.pool(&keys).unwrap().dims(), &[2, 8]);
        assert_eq!(qsa.block_starts(&VisibleSet::Contiguous(11)), vec![0, 4]);

        let short = Tensor::zeros((3, 8), DType::F32, &dev).unwrap();
        assert_eq!(qsa.pool(&short).unwrap().dims(), &[0, 8]);
        assert!(qsa.block_starts(&VisibleSet::Contiguous(3)).is_empty());
    }

    #[test]
    fn selection_is_ascending_and_rejects_a_wrong_score_count() {
        let qsa = small();
        let got = qsa
            .select(&[0.1f32, 0.9, 0.5, 0.7, 0.2], &VisibleSet::Contiguous(23))
            .unwrap();
        assert!(got.windows(2).all(|w| w[0] < w[1]), "got {got:?}");
        // blocks 1, 3, 2 win; block 0 and 4 lose; tail 20..23 stays.
        assert_eq!(
            got,
            vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22]
        );
        assert!(qsa.select(&[0.1f32], &VisibleSet::Contiguous(23)).is_err());
    }

    // ---- the indexer as a layer ----

    use crate::harness::arch::qwen3_5::TextConfig;

    /// A rope whose `head_dim` matches the indexer's, with half of it
    /// rotating — the shipped model rotates 64 of the indexer's 128,
    /// which is the same fraction as the main attention's 64 of 256.
    fn rope_for(head_dim: usize) -> RotaryEmbedding {
        let json = format!(
            r#"{{"vocab_size": 8, "hidden_size": 8, "intermediate_size": 8,
                 "num_hidden_layers": 1, "num_attention_heads": 1,
                 "num_key_value_heads": 1, "head_dim": {head_dim},
                 "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
                 "rope_parameters": {{"rope_theta": 10000.0,
                                      "partial_rotary_factor": 0.5}}}}"#
        );
        let cfg: TextConfig = serde_json::from_str(&json).unwrap();
        RotaryEmbedding::new(DType::F32, &cfg, &Device::Cpu).unwrap()
    }

    /// Deterministic, well-spread values — the selection is a top-k, so
    /// tied scores would make a test flaky rather than wrong.
    fn spread(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 0.7 + seed) * 1.3).sin() + 0.1 * (i as f32).cos())
            .collect()
    }

    fn indexer(
        hidden_size: usize,
        n_heads: usize,
        head_dim: usize,
        block_size: usize,
        budget: usize,
    ) -> Indexer {
        let dev = Device::Cpu;
        let fused = (n_heads + 1) * head_dim;
        let qk =
            Tensor::from_vec(spread(fused * hidden_size, 0.3), (fused, hidden_size), &dev).unwrap();
        Indexer::from_parts(
            Linear::new(qk, None),
            BlockSelector::new(n_heads, head_dim, block_size, budget).unwrap(),
            n_heads,
            1,
            head_dim,
        )
    }

    fn hidden(batch: usize, seq: usize, width: usize, seed: f32) -> Tensor {
        Tensor::from_vec(
            spread(batch * seq * width, seed),
            (batch, seq, width),
            &Device::Cpu,
        )
        .unwrap()
    }

    /// A cache that does not match `past_len + seq_len` is a ragged or
    /// left-padded batch, and must fail loudly (#324).
    ///
    /// Every visible set is built as `Contiguous(past_len + i + 1)`, so
    /// the moment one scalar `past_len` stops describing every row, the
    /// selection is computed against the wrong past — and it stays
    /// plausible, which is what makes it dangerous. The guard is only
    /// worth having if it can fire, so this drives it directly rather
    /// than trusting that it would.
    #[test]
    fn a_cache_inconsistent_with_past_len_is_refused() {
        let (hidden_size, n_heads, head_dim) = (8, 2, 8);
        let mut ix = indexer(hidden_size, n_heads, head_dim, 4, 4);
        let rope = rope_for(head_dim);

        // A history of 20 positions, while the step claims past_len 5:
        // the shape a padded batch presents, where `total` is the
        // padded maximum and no single `past_len` matches every row.
        let stale = Tensor::zeros((1, 20, head_dim), DType::F32, &Device::Cpu).unwrap();
        ix.restore_keys(Some(&stale));

        let err = ix
            .visible_positions(&hidden(1, 1, hidden_size, 0.7), &rope, 5)
            .expect_err("a cache that disagrees with past_len must not be served");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("no longer contiguous") && msg.contains("324"),
            "the error must name the contiguity assumption it protects, got: {msg}"
        );
    }

    /// The same call with a consistent cache must be served, or the
    /// guard above is just refusing everything.
    #[test]
    fn a_cache_consistent_with_past_len_is_served() {
        let (hidden_size, n_heads, head_dim) = (8, 2, 8);
        let mut ix = indexer(hidden_size, n_heads, head_dim, 4, 4);
        let rope = rope_for(head_dim);

        let history = Tensor::zeros((1, 5, head_dim), DType::F32, &Device::Cpu).unwrap();
        ix.restore_keys(Some(&history));

        // past_len 5 + this step's 1 == the 6 the cache will hold.
        let got = ix
            .visible_positions(&hidden(1, 1, hidden_size, 0.7), &rope, 5)
            .expect("a contiguous history must still be served");
        assert_eq!(got.len(), 1, "one batch row");
        assert_eq!(got[0].len(), 1, "one query");
        assert!(
            got[0][0].iter().all(|p| *p < 6),
            "positions must lie inside the 6-position history: {:?}",
            got[0][0]
        );
    }

    /// `index_qk_proj` is fused 4:1, not halved. With 4 query heads and
    /// 1 key head of 8 dims the split is 32 and 8 of 40 — a halving
    /// would take 20 and 20 and put half a query head in the key.
    #[test]
    fn the_fused_projection_splits_by_head_count_not_in_half() {
        let (hidden_size, n_heads, head_dim) = (8, 4, 8);
        let ix = indexer(hidden_size, n_heads, head_dim, 4, 16);
        let h = hidden(1, 3, hidden_size, 1.1);

        let (q, k) = ix.project(&h).unwrap();
        assert_eq!(q.dims(), &[1, n_heads, 3, head_dim]);
        assert_eq!(k.dims(), &[1, 3, head_dim]);

        // The key is the LAST head_dim channels of the 40-wide fused
        // output, and it is untouched by the norms.
        let fused = ix.qk_proj.forward(&h).unwrap();
        let want: Vec<f32> = fused
            .narrow(D::Minus1, n_heads * head_dim, head_dim)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let got: Vec<f32> = k.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, want);
    }

    /// The cached key is raw: pre-norm and pre-RoPE. A block is rotated
    /// once at its first position, so a cache of per-position-rotated
    /// keys would put three of every four keys at the wrong angle — and
    /// still return a plausible selection.
    #[test]
    fn the_cache_holds_raw_keys() {
        let (hidden_size, head_dim) = (8, 8);
        let mut ix = indexer(hidden_size, 4, head_dim, 4, 4096);
        let h = hidden(1, 6, hidden_size, 2.2);

        let (_, raw) = ix.project(&h).unwrap();
        ix.visible_positions(&h, &rope_for(head_dim), 0).unwrap();

        let cached: Vec<f32> = ix
            .key_cache
            .as_ref()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let want: Vec<f32> = raw.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(cached, want, "the cache must not be normed or rotated");
        assert_eq!(ix.cached_len(), 6);

        ix.clear_cache();
        assert_eq!(ix.cached_len(), 0);
    }

    /// Gate 4, through the whole layer rather than the bare selector:
    /// below the budget every query sees every position it causally
    /// could, so the layer is exactly dense causal attention.
    #[test]
    fn below_budget_every_query_sees_its_whole_past() {
        let (hidden_size, head_dim) = (8, 8);
        // Budget of 512 blocks, as shipped — 11 positions cannot reach it.
        let mut ix = indexer(hidden_size, 4, head_dim, 4, 2048);
        let h = hidden(2, 11, hidden_size, 3.3);

        let got = ix.visible_positions(&h, &rope_for(head_dim), 0).unwrap();
        assert_eq!(got.len(), 2);
        for row in &got {
            assert_eq!(row.len(), 11);
            for (i, positions) in row.iter().enumerate() {
                assert_eq!(
                    *positions,
                    (0..=i).collect::<Vec<_>>(),
                    "query {i} should attend its whole past"
                );
            }
        }
    }

    /// Decoding a token must select what a prefill covering the same
    /// text would select for that position. This is the property the
    /// cache and the `past_len` arithmetic exist for, and it is tested
    /// with a budget small enough that the selection actually binds —
    /// at 1 block of 4 from 9 positions, two blocks compete.
    #[test]
    fn a_decode_step_selects_what_the_prefill_would() {
        let (hidden_size, head_dim) = (8, 8);
        let rope = rope_for(head_dim);
        let h = hidden(1, 9, hidden_size, 4.4);

        let mut whole = indexer(hidden_size, 4, head_dim, 4, 4);
        let want = whole.visible_positions(&h, &rope, 0).unwrap()[0][8].clone();

        let mut split = indexer(hidden_size, 4, head_dim, 4, 4);
        let prefill = h.narrow(1, 0, 8).unwrap().contiguous().unwrap();
        split.visible_positions(&prefill, &rope, 0).unwrap();
        let step = h.narrow(1, 8, 1).unwrap().contiguous().unwrap();
        let got = split.visible_positions(&step, &rope, 8).unwrap()[0][0].clone();

        assert_eq!(got, want);
        // And the budget really did bind, or this proves nothing.
        assert!(
            got.len() < 9,
            "expected a bound selection, got all {} positions",
            got.len()
        );
        // The tail is 9 mod 4 = 1 position: the query's own.
        assert!(got.contains(&8));
    }

    /// A cache that has drifted from the main KV selects blocks of some
    /// other request's text. Fail loudly instead.
    #[test]
    fn a_cache_out_of_step_with_the_main_kv_is_an_error() {
        let (hidden_size, head_dim) = (8, 8);
        let mut ix = indexer(hidden_size, 4, head_dim, 4, 2048);
        let h = hidden(1, 2, hidden_size, 5.5);
        let err = ix
            .visible_positions(&h, &rope_for(head_dim), 3)
            .unwrap_err()
            .to_string();
        assert!(err.contains("diverged"), "got: {err}");
    }

    /// Below the budget the mask must be the plain causal mask, value
    /// for value — the consumable form of gate 4. If it is not, the
    /// layer is not a drop-in for dense attention on short prompts and
    /// the cheap parity test is worthless.
    #[test]
    fn below_budget_the_mask_is_exactly_causal() {
        let (hidden_size, head_dim) = (8, 8);
        let mut ix = indexer(hidden_size, 4, head_dim, 4, 2048);
        let (batch, seq) = (2, 7);
        let h = hidden(batch, seq, hidden_size, 6.6);

        let got = ix
            .attention_mask(&h, &rope_for(head_dim), 0, DType::F32)
            .unwrap();
        assert_eq!(got.dims(), &[batch, 1, seq, seq]);

        let want: Vec<f32> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        let got: Vec<f32> = got.i(0).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(got, want);
    }

    /// Above the budget the mask is strictly sparser than causal and
    /// still causal.
    ///
    /// It does **not** always keep the query's own position, which is
    /// surprising enough to pin rather than discover. The tail — the
    /// positions that never formed a complete block — is what carries
    /// the diagonal, and when the visible count is an exact multiple of
    /// the block size there is no tail at all: the query's own position
    /// sits inside the last complete block and competes for the budget
    /// like any other. So the diagonal is guaranteed for three visible
    /// counts in four and merely likely for the fourth.
    ///
    /// That follows from step 7 of the spec as written. It is worth a
    /// reference trace to confirm, because the alternative reading —
    /// that the current block is always kept — is also a sensible
    /// design and the two differ only every fourth position.
    #[test]
    fn above_budget_the_mask_is_sparse_but_still_causal() {
        let (hidden_size, head_dim) = (8, 8);
        let mut ix = indexer(hidden_size, 4, head_dim, 4, 4);
        let seq = 12;
        let h = hidden(1, seq, hidden_size, 7.7);

        let m: Vec<f32> = ix
            .attention_mask(&h, &rope_for(head_dim), 0, DType::F32)
            .unwrap()
            .i(0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let block = 4;
        let mut sparser = false;
        for i in 0..seq {
            for j in (i + 1)..seq {
                assert!(m[i * seq + j].is_infinite(), "query {i} peeked at {j}");
            }
            // A tail exists whenever the visible count is not a whole
            // number of blocks, and the tail always holds the diagonal.
            if (i + 1) % block != 0 {
                assert_eq!(
                    m[i * seq + i],
                    0.0,
                    "query {i} has a tail, so it must see itself"
                );
            }
            let visible = (0..=i).filter(|j| m[i * seq + j] == 0.0).count();
            if visible < i + 1 {
                sparser = true;
            }
        }
        assert!(sparser, "a budget of one block over 12 positions must bind");

        // The exact-multiple case: 8 visible positions is two whole
        // blocks and no tail, so position 7 is only attended if its own
        // block won the budget.
        let own_block_kept = m[7 * seq + 7] == 0.0;
        let earlier_block_kept = m[7 * seq] == 0.0;
        assert!(
            own_block_kept != earlier_block_kept,
            "with a one-block budget exactly one of the two blocks wins"
        );
    }

    // ---- gate 5: the batched path against a naive one ----

    /// A deliberately naive QSA, written the way the reference is: one
    /// query at a time, pooling and scoring and selecting in plain f32
    /// rather than in one batched matmul.
    ///
    /// It shares only the projection and the rotation with the
    /// implementation — the weights, which are not the subject. The
    /// pooling, the per-query visibility, the scoring, the top-k and
    /// the tail assembly are all done independently here, because those
    /// are what gate 5 is asking about.
    fn oracle(
        ix: &Indexer,
        hidden: &Tensor,
        rope: &RotaryEmbedding,
        past_len: usize,
    ) -> Vec<Vec<Vec<usize>>> {
        let (batch, seq_len, _) = hidden.dims3().unwrap();
        let (q, keys) = ix.project(hidden).unwrap();
        let total = past_len + seq_len;
        let block = ix.selector.block_size;
        let n_blocks = total / block;

        // Raw cached keys, as plain numbers.
        let raw: Vec<Vec<Vec<f32>>> = (0..batch)
            .map(|b| {
                (0..total)
                    .map(|t| keys.i(b).unwrap().i(t).unwrap().to_vec1::<f32>().unwrap())
                    .collect()
            })
            .collect();

        let mut out = Vec::new();
        for (b, rows) in raw.iter().enumerate() {
            // Pool each block by hand: the mean of four rows.
            let pooled: Vec<Vec<f32>> = rows
                .chunks_exact(block)
                .take(n_blocks)
                .map(|chunk| {
                    let mut acc = vec![0.0f64; ix.head_dim];
                    for row in chunk {
                        for (a, v) in acc.iter_mut().zip(row) {
                            *a += *v as f64;
                        }
                    }
                    acc.iter().map(|a| (a / block as f64) as f32).collect()
                })
                .collect();

            // Norm and rotate the pooled keys with the layer's own
            // weights, one block at a time and at its own start.
            let mut block_keys = Vec::with_capacity(n_blocks);
            for (blk, row) in pooled.iter().enumerate() {
                let t =
                    Tensor::from_vec(row.clone(), (1, 1, 1, ix.head_dim), keys.device()).unwrap();
                let normed = ix.k_layernorm.forward(&t).unwrap();
                let (cos, sin) = rope.cos_sin_at(&[blk * block]).unwrap();
                block_keys.push(
                    apply_partial_rotary(&normed, &cos, &sin, rope.rotary_dim())
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                );
            }

            let mut per_query = Vec::with_capacity(seq_len);
            for i in 0..seq_len {
                let pos = past_len + i;
                // This query's heads, rotated at its own position.
                let qi = q
                    .i(b)
                    .unwrap()
                    .narrow(1, i, 1)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
                let (cos, sin) = rope.cos_sin_at(&[pos]).unwrap();
                let qi = apply_partial_rotary(&qi, &cos, &sin, rope.rotary_dim()).unwrap();
                let heads: Vec<Vec<f32>> = (0..ix.n_heads)
                    .map(|h| {
                        qi.i(0)
                            .unwrap()
                            .i(h)
                            .unwrap()
                            .i(0)
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap()
                    })
                    .collect();

                let visible = pos + 1;
                let visible_blocks = visible / block;
                let mut scored: Vec<(usize, f32)> = (0..visible_blocks)
                    .map(|blk| {
                        let score: f32 = heads
                            .iter()
                            .map(|h| {
                                let dot: f32 =
                                    h.iter().zip(&block_keys[blk]).map(|(a, b)| a * b).sum();
                                dot.max(0.0)
                            })
                            .sum::<f32>()
                            / (ix.head_dim as f32).sqrt();
                        (blk, score)
                    })
                    .collect();

                // Top-k, ties to the earlier block.
                scored.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                scored.truncate(ix.selector.block_topk().min(visible_blocks));
                let mut chosen: Vec<usize> = scored.iter().map(|(blk, _)| *blk).collect();
                chosen.sort_unstable();

                let mut positions = Vec::new();
                for blk in chosen {
                    positions.extend(blk * block..(blk + 1) * block);
                }
                positions.extend(visible_blocks * block..visible);
                per_query.push(positions);
            }
            out.push(per_query);
        }
        out
    }

    /// A pooled block key is rotated at its *first* member's M-RoPE
    /// position (#314): identity axes give exactly the plain rotation,
    /// moving a block's first position moves that block's key alone, and
    /// moving any other member's position moves nothing.
    #[test]
    fn block_keys_rotate_at_their_first_members_m_rope_position() {
        let (hidden_size, head_dim) = (8, 8);
        let rope = rope_for(head_dim);
        let mut ix = indexer(hidden_size, 4, head_dim, 4, 8);
        ix.visible_positions(&hidden(1, 12, hidden_size, 2.1), &rope, 0)
            .unwrap();
        let axes = |shift: &[(usize, u32)]| {
            let mut p: Vec<u32> = (0..12).collect();
            for &(at, by) in shift {
                p[at] += by;
            }
            let row = Tensor::new(p.as_slice(), &Device::Cpu).unwrap();
            Tensor::stack(&[&row, &row, &row], 0).unwrap()
        };
        let keys = |a: Option<&Tensor>| -> Vec<Vec<f32>> {
            ix.pooled_keys(&rope, a)
                .unwrap()
                .unwrap()
                .to_vec2()
                .unwrap()
        };
        let plain = keys(None);
        assert_eq!(plain.len(), 3);
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);

        let identity = keys(Some(&axes(&[])));
        for b in 0..3 {
            assert!(
                close(&plain[b], &identity[b]),
                "block {b}: identity axes differ"
            );
        }
        // Block 1 starts at position 4.
        let moved = keys(Some(&axes(&[(4, 3)])));
        assert!(close(&plain[0], &moved[0]) && close(&plain[2], &moved[2]));
        assert!(
            !close(&plain[1], &moved[1]),
            "block 1 ignored its first position"
        );
        // Position 5 is inside block 1, not its first member.
        let inner = keys(Some(&axes(&[(5, 3)])));
        for b in 0..3 {
            assert!(
                close(&plain[b], &inner[b]),
                "block {b} moved with a non-first member"
            );
        }
    }

    /// **Gate 5.** Above the budget, where the selection actually binds,
    /// the batched implementation must choose what the naive one does.
    ///
    /// Gate 4 proves the layer is dense attention below the budget,
    /// which is a strong statement about the easy case and says nothing
    /// about the hard one. This is the hard one: 23 positions, a budget
    /// of two blocks out of five, so three blocks are discarded per
    /// query and the ordering of the scores is what decides which.
    #[test]
    fn above_budget_selection_matches_the_naive_reference() {
        let (hidden_size, head_dim) = (8, 8);
        let rope = rope_for(head_dim);
        let h = hidden(2, 23, hidden_size, 8.8);

        let mut ix = indexer(hidden_size, 4, head_dim, 4, 8);
        assert!(!ix.selector.is_dense(23), "the budget must bind");
        let got = ix.visible_positions(&h, &rope, 0).unwrap();

        let reference = indexer(hidden_size, 4, head_dim, 4, 8);
        let want = oracle(&reference, &h, &rope, 0);

        assert_eq!(got.len(), want.len());
        for (b, (rows_got, rows_want)) in got.iter().zip(&want).enumerate() {
            for (i, (g, w)) in rows_got.iter().zip(rows_want).enumerate() {
                assert_eq!(g, w, "batch {b}, query {i}");
            }
        }

        // Guard against agreeing on nothing: at least one query must
        // actually have discarded a block, or this proves only that two
        // implementations of dense attention agree.
        let discarded = got[0]
            .iter()
            .enumerate()
            .filter(|(i, positions)| positions.len() < i + 1)
            .count();
        assert!(
            discarded > 0,
            "no query discarded a block; the comparison is vacuous"
        );
    }

    /// The same, continued across a decode boundary: the reference sees
    /// one flat sequence, the implementation sees a prefill and then a
    /// step reading its own cache.
    #[test]
    fn a_bound_decode_step_matches_the_naive_reference() {
        let (hidden_size, head_dim) = (8, 8);
        let rope = rope_for(head_dim);
        let h = hidden(1, 23, hidden_size, 9.9);

        let mut ix = indexer(hidden_size, 4, head_dim, 4, 8);
        let prefill = h.narrow(1, 0, 22).unwrap().contiguous().unwrap();
        ix.visible_positions(&prefill, &rope, 0).unwrap();
        let step = h.narrow(1, 22, 1).unwrap().contiguous().unwrap();
        let got = ix.visible_positions(&step, &rope, 22).unwrap();

        let reference = indexer(hidden_size, 4, head_dim, 4, 8);
        let want = oracle(&reference, &h, &rope, 0);

        assert_eq!(
            got[0][0], want[0][22],
            "the last query, after a decode step"
        );
    }
}
