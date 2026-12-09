//! `qwen4_exp` — the architecture behind `Qwen/Qwen3.8-Flash-Next`.
//!
//! A Qwen 4 experimental generation rather than a Qwen3 variant. The
//! hybrid skeleton (36 linear-attention layers to 12 full-attention,
//! `full_attention_interval: 4`) and the linear-attention tensor layout
//! are shared with [`super::qwen3_5`], so much of that implementation
//! carries over. What is new is the residual structure — four streams
//! joined by hyper-connections, with no layernorms of the usual kind —
//! plus QSA sparse attention and PLE hashed n-gram embeddings.
//!
//! The written specification lives at `doc/qwen4_exp-port-spec.md`;
//! it is the reference for every dimension and dataflow here, and it
//! records what was measured from the checkpoint rather than inferred.
//!
//! Built in dependency order, so each piece can be parity-tested before
//! anything stacks on it:
//! - [`config`] — the checkpoint's own `config.json`, and what its
//!   fields mean where they are not what they look like.
//! - [`hyper`] — hyper-connections, the residual structure itself.
//! - [`decoder`] — the composition: four residual streams, PLE on
//!   layer 1, and no layernorm outside the hyper-connections.
//! - [`full_attn`] — one layer in four, plus the indexer that
//!   narrows what it may attend.
//! - [`linear_attn`] — the other three layers in four, reused whole
//!   from `qwen3_5` with two settings corrected.
//! - [`model`] — embeddings in, logits out; four streams, one
//!   n-gram lookup, and no final norm.
//! - [`mtp`] — the shipped draft head: one more decoder layer, fed
//!   the target's pre-mixer stream and the next token's embedding.
//! - [`moe`] — the FFN every layer has, loaded from fused expert
//!   tensors instead of 512 modules.
//! - [`ple`] — the hashed n-gram table on layer 1: how its rows
//!   are addressed, and how the gathered rows are consumed.
//! - [`qsa`] — which blocks of the past a full-attention layer is
//!   allowed to look at.

pub mod config;
pub mod decoder;
#[cfg(any(test, feature = "strata-kernels"))]
pub mod engine;
pub mod expert_cache;
pub mod full_attn;
#[cfg(any(test, feature = "strata-kernels"))]
pub mod gguf_dense;
#[cfg(any(test, feature = "strata-kernels"))]
pub mod gguf_index;
pub mod hyper;
pub mod linear_attn;
pub mod model;
pub mod moe;
pub mod mtp;
#[cfg(feature = "strata-kernels")]
pub mod native_experts;
pub mod ple;
#[cfg(any(test, feature = "strata-kernels"))]
pub mod ple_gguf;
pub mod qsa;
pub mod tier_policy;

/// One of the native engine's choices (#433): on when a load gives the
/// engine a GGUF, decided by the engine rather than asked of the
/// operator. The variable is an A/B instrument: `1` forces the choice
/// on and `0` off; unset (or anything else) keeps `default`.
pub fn engine_choice(var: &str, default: bool) -> bool {
    choice_from(std::env::var(var).ok().as_deref(), default)
}

/// Whether the native engine will serve a model on its own, every
/// weight but the vision tower's read from its GGUF: a qwen4 family
/// model with a compiled kernel set, in a build that has the kernels,
/// with every native path on. Its safetensors checkpoint is then needed
/// for the vision tower alone, and the model is built without candle's
/// layers ([`model::Qwen4ExpForCausalLM::from_gguf`]). The fetch and the
/// load both ask this, so what is fetched is what is read.
pub fn engine_alone(cfg_text: &str, engine_gguf: bool) -> bool {
    let shape_has_kernels = || {
        config::Config::from_config_json(cfg_text)
            .ok()
            .and_then(|c| c.text_config.geometry())
            .is_some()
    };
    cfg!(feature = "strata-kernels")
        && engine_gguf
        && config::is_qwen4_exp(cfg_text)
        && [
            "NEURON_NATIVE_DECODE",
            "NEURON_NATIVE_PREFILL",
            "NEURON_NATIVE_PREFILL_IMAGES",
            "NEURON_NATIVE_ONLY",
            "NEURON_STRATA_DENSE",
        ]
        .iter()
        .all(|k| engine_choice(k, true))
        && shape_has_kernels()
}

/// Whether a checkpoint tensor is one an engine-alone load still reads
/// from the safetensors: the vision tower's, unless the tower is off.
pub fn engine_alone_reads(tensor: &str) -> bool {
    vision_placement() != VisionPlacement::Off && tensor.starts_with("model.visual.")
}

fn choice_from(value: Option<&str>, default: bool) -> bool {
    match value {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

#[cfg(test)]
mod engine_choice_tests {
    use super::choice_from;

    #[test]
    fn unset_keeps_the_default_and_the_variable_forces_either_way() {
        assert!(choice_from(None, true));
        assert!(!choice_from(None, false));
        assert!(choice_from(Some("1"), false));
        assert!(!choice_from(Some("0"), true));
        assert!(choice_from(Some("yes"), true));
        assert!(!choice_from(Some(""), false));
    }
}

/// What a load needs to know beyond the config and the weights.
///
/// Threading these one at a time got the loader signatures to eight
/// arguments, at which point clippy is making a readability point
/// rather than a stylistic one: `load(cfg, dtype, quant, device, vb,
/// paths, cache, onto)` has two devices and two ways to name the
/// checkpoint in it, and nothing at the call site says which is which.
///
/// They also belong together. Every one of them is a decision about
/// *this load* rather than about the architecture — what precision, on
/// what hardware, reading from where, reusing what.
pub struct LoadOptions<'a> {
    /// In-situ quantisation type (#315). `None` keeps the checkpoint's
    /// precision, which for this architecture fits nowhere.
    pub quant: Option<candle_core::quantized::GgmlDType>,
    /// The checkpoint's own files, for mmapping the PLE n-gram table
    /// where it already lies (#310). Empty falls back to loading it
    /// through the VarBuilder, which puts 102.4 GB wherever that
    /// points.
    pub safetensors_paths: &'a [std::path::PathBuf],
    /// Reuse of a previous load's quantisation (#322).
    pub isq_cache: Option<&'a crate::harness::isq_cache::IsqCache>,
    /// Where the routed experts come to rest (#318) — the load device
    /// for an ordinary model, host memory for one whose experts exceed
    /// VRAM.
    pub experts_onto: &'a candle_core::Device,
    /// A VarBuilder rooted at the checkpoint but bound to
    /// [`Self::experts_onto`], used to read the fused expert tensors
    /// when that is not the load device.
    ///
    /// Without it, host-resident experts still arrive *through* VRAM:
    /// `get` puts the layer's 5.03 GB fused pair on the load device,
    /// the quantiser copies it to the host, and the source is dropped
    /// — 48 times, 241 GB of PCIe traffic, against a pool that has to
    /// absorb two multi-gigabyte blocks and 1536 small ones per layer.
    /// Measured: the load reached layer 22 of 48 and ran out with 31 GB
    /// nominally free, which is fragmentation rather than occupancy —
    /// the same failure the image path trims after every job to avoid.
    ///
    /// Reading them straight into host memory removes the transit
    /// rather than managing it.
    pub experts_vb: Option<&'a candle_nn::var_builder::ShardedVarBuilder<'a>>,
    /// VRAM tier for host-resident experts (#318). `None` computes them
    /// where they live.
    pub expert_tier: Option<std::sync::Arc<super::qwen3_5::moe::DeviceExpertTier>>,
    /// Routed experts served outside candle. When set, the checkpoint's
    /// expert tensors are not read at all.
    pub external_experts: Option<std::sync::Arc<dyn super::qwen3_5::moe::ExternalExpertSource>>,
    /// Dense projections served outside candle (a GGUF's quantized
    /// blocks). Each is asked for by checkpoint name; what it declines
    /// is read from the checkpoint.
    pub dense: Option<std::sync::Arc<dyn super::qwen3_5::proj::LinearSource>>,
    /// A GGUF (its first shard) to read the PLE n-gram table from, as
    /// IQ4_NL, instead of the checkpoint's BF16 shards.
    pub ngram_gguf: Option<&'a std::path::Path>,
}

/// Where a qwen4_exp load puts its vision tower (#314), from
/// `NEURON_VISION_DEVICE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionPlacement {
    /// `none`: no tower, and the model does not advertise vision.
    Off,
    /// Unset: on the language model's device.
    ModelDevice,
    /// A CUDA ordinal: on that card, so only the tower's output crosses
    /// to the model's. A second card holding a peer expert tier has room
    /// for it beside the experts.
    Cuda(usize),
}

pub fn vision_placement() -> VisionPlacement {
    parse_vision_placement(std::env::var("NEURON_VISION_DEVICE").ok().as_deref())
}

fn parse_vision_placement(v: Option<&str>) -> VisionPlacement {
    match v.map(str::trim) {
        None | Some("") => VisionPlacement::ModelDevice,
        Some(s) if s.eq_ignore_ascii_case("none") => VisionPlacement::Off,
        Some(s) => s
            .parse()
            .map(VisionPlacement::Cuda)
            .unwrap_or(VisionPlacement::ModelDevice),
    }
}

#[cfg(test)]
mod vision_placement_tests {
    use super::*;

    #[test]
    fn the_tower_follows_the_model_unless_named() {
        assert_eq!(parse_vision_placement(None), VisionPlacement::ModelDevice);
        assert_eq!(parse_vision_placement(Some("1")), VisionPlacement::Cuda(1));
        assert_eq!(parse_vision_placement(Some("None")), VisionPlacement::Off);
        assert_eq!(
            parse_vision_placement(Some("x")),
            VisionPlacement::ModelDevice
        );
    }
}
