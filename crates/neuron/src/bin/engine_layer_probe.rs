//! Checks a native engine layer (#427) against candle's own, on the real
//! checkpoint and GGUF.
//!
//! ```sh
//! neuron-engine-layer-probe GGUF_FIRST_SHARD HF_SNAPSHOT_DIR [LAYER] [STEPS] [gdn|attn|moe|moe-prefill]
//! ```
//!
//! `moe-prefill` runs the MoE block of layer `LAYER` over one prompt chunk
//! of `STEPS` tokens on the native prefill (#428) and on candle, from the
//! same input. `PROBE_RING` sets the expert ring's slots (default 64): a
//! small ring reuses slots within the chunk, and must give the same
//! output bit for bit.
//!
//! `gdn` (default) runs the mixer half of linear-attention layer `LAYER`
//! (default 0); `moe` runs the MoE half of any layer, with device routing (it pins
//! every expert in host memory);
//! `attn` runs the mixer half of full-attention layer `LAYER` (3, 7, ...),
//! the context growing by one each step.
//! Either runs for `STEPS` decode tokens (default 8), carrying state, through both paths
//! from the same input: each step's residual is a real token embedding
//! repeated over the streams. Candle runs in BF16 (as served; its conv
//! kernel takes nothing wider) with the same GGUF Q8_0
//! projections the engine reads, so what differs is the engine's own
//! arithmetic and its BF16 hyper-connection and gate weights. Prints, per
//! step, the relative error of the layer's contribution (`out - in`).

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
use candle_core::{DType, Device, IndexOp, Storage, Tensor};
use candle_nn::var_builder::ShardedSafeTensors;

use neuron::harness::arch::qwen3_5::proj::LinearSource;
use neuron::harness::arch::qwen4_exp::config::Config;
use neuron::harness::arch::qwen4_exp::engine::weights::Gguf;
use neuron::harness::arch::qwen4_exp::engine::{branch, gdn};
use neuron::harness::arch::qwen4_exp::gguf_dense::{GgufDenseSource, Heads};
use neuron::harness::arch::qwen4_exp::hyper::HyperConnection;
use neuron::harness::arch::qwen4_exp::linear_attn;

/// A decode half run as the probes check it: `input` (`hc * n_embd` f32)
/// copied into `out`, the half run there in place, and its write made
/// rather than left for a next half to fold in.
fn half_into(
    input: &Tensor,
    out: &mut CudaSlice<f32>,
    shapes: &gdn::GdnShapes,
    stream: *mut std::ffi::c_void,
    half: impl FnOnce(u64) -> Result<gdn::PendingWrite>,
) -> Result<()> {
    let host: Vec<f32> = input.flatten_all()?.to_vec1()?;
    let copy = out.stream().clone();
    copy.memcpy_htod(&host, out)?;
    let r = out.device_ptr(out.stream()).0;
    let pending = half(r)?;
    // SAFETY: `out` is the half's residual, `hc * n_embd` f32; the pending
    // buffers are the half's scratch, still live; `stream` is the device's.
    unsafe { pending.write(shapes, r, stream) }
}

fn address(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        bail!("expected a CUDA tensor");
    };
    let slice = storage.as_cuda_slice::<f32>()?;
    Ok(slice.device_ptr(slice.stream()).0 + (layout.start_offset() * 4) as u64)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += f64::from(x - y).powi(2);
        den += f64::from(*y).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        bail!(
            "usage: {} GGUF_FIRST_SHARD HF_SNAPSHOT_DIR [LAYER] [STEPS]",
            args[0]
        );
    }
    let (gguf_path, hf) = (Path::new(&args[1]), Path::new(&args[2]));
    let layer: usize = args.get(3).map_or(Ok(0), |v| v.parse())?;
    let steps: usize = args.get(4).map_or(Ok(8), |v| v.parse())?;
    let mode = args.get(5).map_or("gdn", String::as_str);

    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?.clone();
    let cfg = Config::from_config_json(
        &std::fs::read_to_string(hf.join("config.json")).context("read config.json")?,
    )?;
    let text = &cfg.text_config;
    let shapes = gdn::shapes(text)?;

    // ---- candle, in f32, with the GGUF's Q8_0 projections.
    let mut paths: Vec<_> = std::fs::read_dir(hf)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    paths.sort();
    // SAFETY: the checkpoint is not modified while mapped.
    let vb = unsafe { ShardedSafeTensors::var_builder(&paths, DType::BF16, &device)? };
    let dense = GgufDenseSource::open(
        gguf_path,
        &device,
        Heads {
            key_heads: text.linear_num_key_heads,
            value_heads: text.linear_num_value_heads,
            head_dim: text.linear_value_head_dim,
        },
        text.linear_num_key_heads * text.linear_key_head_dim,
    )?;
    let source: Option<&dyn LinearSource> = Some(&dense);
    let lvb = vb.pp(format!("model.language_model.layers.{layer}"));
    if mode == "attn" {
        let embed = vb
            .pp("model.language_model.embed_tokens")
            .get((text.vocab_size, text.hidden_size), "weight")?;
        return run_attn(gguf_path, &device, text, &lvb, source, &embed, layer, steps);
    }
    if mode == "qsa-prefill" {
        let embed = vb
            .pp("model.language_model.embed_tokens")
            .get((text.vocab_size, text.hidden_size), "weight")?;
        return run_qsa_prefill(gguf_path, &device, text, &lvb, source, &embed, layer, steps);
    }
    if mode == "moe-prefill" {
        let embed = vb
            .pp("model.language_model.embed_tokens")
            .get((text.vocab_size, text.hidden_size), "weight")?;
        return run_moe_prefill(gguf_path, &device, text, &lvb, dense, &embed, layer, steps);
    }
    if mode == "moe" {
        let embed = vb
            .pp("model.language_model.embed_tokens")
            .get((text.vocab_size, text.hidden_size), "weight")?;
        return run_moe(gguf_path, &device, text, &lvb, dense, &embed, layer, steps);
    }
    let hc = HyperConnection::load(
        &lvb.pp("attn_hyper_connection"),
        text.hidden_size,
        text.hc_count,
        text.hc_lowrank,
        text.rms_norm_eps,
        true,
        source,
    )?;
    let mut net = linear_attn::load(text, &lvb.pp("linear_attn"), source)?;
    let embed = vb
        .pp("model.language_model.embed_tokens")
        .get((text.vocab_size, text.hidden_size), "weight")?;

    if mode == "gdn-prefill" {
        return run_gdn_prefill(gguf_path, &cuda, text, &hc, &mut net, &embed, layer, steps);
    }

    // ---- the engine.
    gdn::configure();
    let gguf = Gguf::open(gguf_path, &cuda)?;
    let weights = gdn::GdnWeights::load(&gguf, layer, &shapes)?;
    let mut state = gdn::GdnState::zeroed(&cuda, &shapes)?;
    let mut scratch = gdn::GdnScratch::new(&cuda, &shapes)?;
    // The step's own branch, so the parity check covers the forked order.
    let branch = branch::Branch::new(&cuda)?;
    let mut out = cuda.alloc_zeros::<f32>(shapes.hc * shapes.n_embd)?;
    let stream = cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void;

    // A deliberate fault, to show the probe can see one: the engine's
    // state is reset every step while candle's carries on.
    let fault = std::env::var_os("PROBE_FAULT_RESET_STATE").is_some();
    let mut worst = 0f64;
    for step in 0..steps {
        if fault {
            state = gdn::GdnState::zeroed(&cuda, &shapes)?;
        }
        let token = (1000 + 7919 * step) % text.vocab_size;
        let h = embed
            .i(token)?
            .reshape((1, 1, text.hidden_size))?
            .repeat((1, 1, text.hc_count))?;
        let h = h.contiguous()?;

        let split = hc.split(&h)?;
        let inject = split
            .inject
            .as_ref()
            .context("a decoder hyper-connection injects")?;
        let mixed = net.forward(&split.input)?;
        let want = hc.combine(&split.residual, &mixed, inject)?;

        let h32 = h.to_dtype(DType::F32)?.contiguous()?;
        half_into(&h32, &mut out, &shapes, stream, |r| {
            gdn::forward(
                &weights,
                &mut state,
                &mut scratch,
                &shapes,
                None,
                r,
                branch.as_ref(),
                stream,
            )
        })?;
        cuda.cuda_stream().synchronize()?;

        let input: Vec<f32> = h32.flatten_all()?.to_vec1()?;
        let want: Vec<f32> = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let got = cuda.clone_dtoh(&out)?;
        let delta = |r: &[f32]| -> Vec<f32> { r.iter().zip(&input).map(|(a, b)| a - b).collect() };
        let err = rel(&delta(&got), &delta(&want));
        worst = worst.max(err);
        println!(
            "layer {layer} step {step} token {token}: contribution rel err {err:.3e}, |out-in| {:.3e}",
            delta(&want)
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt()
        );
    }
    println!("layer {layer}: worst {worst:.3e} over {steps} steps");
    Ok(())
}

/// The mixer half of layer `LAYER` over one chunk of `STEPS` tokens on the
/// native prefill (#428) and on candle, then one decode step on each from
/// the state the chunk left: the step checks the handover. `PROBE_FAULT`
/// zeroes the engine's state before that step, which the probe must see.
#[allow(clippy::too_many_arguments)]
fn run_gdn_prefill(
    gguf_path: &Path,
    cuda: &candle_core::CudaDevice,
    text: &neuron::harness::arch::qwen4_exp::config::TextConfig,
    hc: &HyperConnection,
    net: &mut neuron::harness::arch::qwen3_5::linear_attn::GatedDeltaNet,
    embed: &Tensor,
    layer: usize,
    tokens: usize,
) -> Result<()> {
    use neuron::harness::arch::qwen4_exp::engine::prefill_gdn::PrefillGdn;
    use neuron::harness::arch::qwen4_exp::engine::prefill_hc::ChunkHc;
    use neuron::harness::arch::qwen4_exp::engine::scratch::Carve;

    let device = embed.device();
    let shapes = gdn::shapes(text)?;
    let wide = text.hc_count * text.hidden_size;
    let residual = |ids: &[u32]| -> Result<Tensor> {
        Ok(embed
            .index_select(&Tensor::new(ids, device)?, 0)?
            .reshape((1, ids.len(), text.hidden_size))?
            .repeat((1, 1, text.hc_count))?
            .contiguous()?)
    };
    let ids: Vec<u32> = (0..=tokens)
        .map(|i| ((1000 + 7919 * i) % text.vocab_size) as u32)
        .collect();
    let (chunk, next) = (residual(&ids[..tokens])?, residual(&ids[tokens..])?);

    // ---- candle: the chunk, then the next token.
    let candle_step = |net: &mut dyn FnMut(&Tensor) -> candle_core::Result<Tensor>,
                       h: &Tensor|
     -> Result<Vec<f32>> {
        let split = hc.split(h)?;
        let inject = split
            .inject
            .as_ref()
            .context("a decoder hyper-connection injects")?;
        let mixed = net(&split.input)?;
        Ok(hc
            .combine(&split.residual, &mixed, inject)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?)
    };
    let started = std::time::Instant::now();
    let want = candle_step(&mut |x| net.forward(x), &chunk)?;
    let candle_ms = started.elapsed().as_millis();
    let want_next = candle_step(&mut |x| net.forward(x), &next)?;

    // ---- the engine.
    gdn::configure();
    let gguf = Gguf::open(gguf_path, cuda)?;
    let weights = gdn::GdnWeights::load(&gguf, layer, &shapes)?;
    let mut need = Carve::measure();
    PrefillGdn::new(cuda, &shapes, tokens, &mut need)?;
    // SAFETY: the carved buffers are written before they are read.
    let region = unsafe { cuda.alloc::<u8>(need.used())? };
    let mut pf = PrefillGdn::new(cuda, &shapes, tokens, &mut Carve::over(&region))?;
    let mut chunk_hc = ChunkHc::new(cuda, &shapes, tokens)?;
    let host: Vec<f32> = chunk.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    // Once on a scratch state to warm cuBLAS, timed the second time.
    let mut elapsed = 0;
    for _ in 0..2 {
        let mut state = gdn::GdnState::zeroed(cuda, &shapes)?;
        let r = cuda.clone_htod(&host)?;
        cuda.cuda_stream().synchronize()?;
        let started = std::time::Instant::now();
        pf.forward(
            cuda,
            &mut chunk_hc,
            &weights,
            &mut state,
            &shapes,
            r.device_ptr(r.stream()).0,
            tokens,
            None,
            None,
        )?;
        cuda.cuda_stream().synchronize()?;
        elapsed = started.elapsed().as_micros();
    }
    let mut state = gdn::GdnState::zeroed(cuda, &shapes)?;
    let r = cuda.clone_htod(&host)?;
    pf.forward(
        cuda,
        &mut chunk_hc,
        &weights,
        &mut state,
        &shapes,
        r.device_ptr(r.stream()).0,
        tokens,
        None,
        None,
    )?;
    let got = cuda.clone_dtoh(&r)?;

    if std::env::var_os("PROBE_FAULT").is_some() {
        state.clear(cuda)?;
    }
    let mut scratch = gdn::GdnScratch::new(cuda, &shapes)?;
    let next32 = next.to_dtype(DType::F32)?.contiguous()?;
    let mut out = cuda.alloc_zeros::<f32>(wide)?;
    let stream = cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void;
    half_into(&next32, &mut out, &shapes, stream, |r| {
        gdn::forward(
            &weights,
            &mut state,
            &mut scratch,
            &shapes,
            None,
            r,
            None,
            stream,
        )
    })?;
    let got_next = cuda.clone_dtoh(&out)?;
    let next_in: Vec<f32> = next32.flatten_all()?.to_vec1()?;

    let delta =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
    let mut worst = (0f64, 0usize);
    for row in 0..tokens {
        let span = row * wide..(row + 1) * wide;
        let e = rel(
            &delta(&got[span.clone()], &host[span.clone()]),
            &delta(&want[span.clone()], &host[span]),
        );
        if e > worst.0 {
            worst = (e, row);
        }
    }
    println!(
        "layer {layer} gdn-prefill, {tokens} tokens: contribution rel err {:.3e} overall, \
         worst row {} at {:.3e}; native {:.2} ms, candle {candle_ms} ms",
        rel(&delta(&got, &host), &delta(&want, &host)),
        worst.1,
        worst.0,
        elapsed as f64 / 1e3
    );
    println!(
        "  decode step after the chunk: contribution rel err {:.3e}",
        rel(&delta(&got_next, &next_in), &delta(&want_next, &next_in))
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_moe(
    gguf_path: &Path,
    device: &Device,
    text: &neuron::harness::arch::qwen4_exp::config::TextConfig,
    lvb: &candle_nn::var_builder::ShardedVarBuilder,
    dense: GgufDenseSource,
    embed: &Tensor,
    layer: usize,
    steps: usize,
) -> Result<()> {
    use neuron::harness::arch::qwen4_exp::engine::moe;
    use neuron::harness::arch::qwen4_exp::native_experts::{
        CacheSize, GgufExpertSource, NativeExpertFactory,
    };
    use std::sync::Arc;

    if !neuron::harness::arch::qwen4_exp::engine_choice("NEURON_EXPERT_DEVICE_ROUTING", true) {
        bail!("the moe probe needs device routing (NEURON_EXPERT_DEVICE_ROUTING=0 is set)");
    }
    let cuda = device.as_cuda_device()?.clone();
    let shapes = gdn::shapes(text)?;
    let mshapes = moe::shapes(text)?;
    // No tier: every expert is read from the pinned host store by both
    // paths alike, and neither admits anything.
    let experts = Arc::new(GgufExpertSource::open(
        gguf_path,
        device,
        text.num_hidden_layers,
        text.num_experts,
        text.hidden_size,
        text.moe_intermediate_size,
        CacheSize::Off,
    )?);
    let dense: Arc<dyn LinearSource> = Arc::new(dense);
    let opts = neuron::harness::arch::qwen4_exp::LoadOptions {
        quant: None,
        safetensors_paths: &[],
        isq_cache: None,
        experts_onto: &Device::Cpu,
        experts_vb: None,
        expert_tier: None,
        external_experts: Some(Arc::new(NativeExpertFactory(experts.clone()))),
        dense: Some(dense.clone()),
        ngram_gguf: Some(gguf_path),
    };
    let hc = HyperConnection::load(
        &lvb.pp("mlp_hyper_connection"),
        text.hidden_size,
        text.hc_count,
        text.hc_lowrank,
        text.rms_norm_eps,
        true,
        Some(dense.as_ref()),
    )?;
    let block = neuron::harness::arch::qwen4_exp::moe::load(text, &lvb.pp("mlp"), &opts)?;
    let router_w = lvb
        .pp("mlp")
        .pp("gate")
        .get((text.num_experts, text.hidden_size), "weight")?;

    gdn::configure();
    let gguf = Gguf::open(gguf_path, &cuda)?;
    let weights = moe::MoeWeights::load(&gguf, layer, &shapes, &mshapes)?;
    let mut scratch = moe::MoeScratch::new(&cuda, &shapes, &mshapes)?;
    let mut out = cuda.alloc_zeros::<f32>(shapes.hc * shapes.n_embd)?;
    let stream = cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void;
    // The shared expert on its own stream, as the decoder runs it.
    let branch = branch::Branch::new(&cuda)?;

    let fault = std::env::var_os("PROBE_FAULT_SKIP_SHARED").is_some();
    let mut worst = 0f64;
    for step in 0..steps {
        let token = (1000 + 7919 * step) % text.vocab_size;
        let h = embed
            .i(token)?
            .reshape((1, 1, text.hidden_size))?
            .repeat((1, 1, text.hc_count))?
            .contiguous()?;
        let split = hc.split(&h)?;
        let inject = split
            .inject
            .as_ref()
            .context("a decoder hyper-connection injects")?;
        let mixed = candle_core::Module::forward(&block, &split.input)?;
        let want = hc.combine(&split.residual, &mixed, inject)?;

        let h32 = h.to_dtype(DType::F32)?.contiguous()?;
        half_into(&h32, &mut out, &shapes, stream, |r| {
            moe::forward(
                &weights,
                &experts,
                layer,
                &mut scratch,
                &shapes,
                &mshapes,
                None,
                r,
                stream,
                branch.as_ref(),
            )
        })?;
        cuda.cuda_stream().synchronize()?;
        let input: Vec<f32> = h32.flatten_all()?.to_vec1()?;
        let want: Vec<f32> = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let got = cuda.clone_dtoh(&out)?;
        let delta = |r: &[f32]| -> Vec<f32> { r.iter().zip(&input).map(|(a, b)| a - b).collect() };
        let (mut d_got, d_want) = (delta(&got), delta(&want));
        if fault {
            // A deliberate fault: drop a tenth of the contribution.
            d_got.iter_mut().for_each(|v| *v *= 0.9);
        }
        let err = rel(&d_got, &d_want);
        worst = worst.max(err);
        // Which experts each path chose: the engine's from its own
        // router, candle's recomputed from the same input and weight in
        // candle's arithmetic (BF16 input, f32 softmax, descending sort).
        let (mut ids, logits) = scratch.routed(&cuda)?;
        ids.sort_unstable();
        let probs = candle_nn::ops::softmax_last_dim(
            &split
                .input
                .reshape(((), text.hidden_size))?
                .matmul(&router_w.t()?)?
                .to_dtype(DType::F32)?,
        )?;
        let order: Vec<u32> = probs.arg_sort_last_dim(false)?.flatten_all()?.to_vec1()?;
        let mut cids: Vec<i32> = order[..mshapes.k].iter().map(|&e| e as i32).collect();
        cids.sort_unstable();
        if ids != cids {
            let mut sorted = logits.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            println!(
                "  routing differs: engine {ids:?} candle {cids:?}; engine logits at ranks 10/11: {:.5} / {:.5}",
                sorted[mshapes.k - 1],
                sorted[mshapes.k]
            );
        }
        println!(
            "layer {layer} moe step {step} token {token}: contribution rel err {err:.3e}, |out-in| {:.3e}",
            d_want
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt()
        );
    }
    println!("layer {layer} moe: worst {worst:.3e} over {steps} steps");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_moe_prefill(
    gguf_path: &Path,
    device: &Device,
    text: &neuron::harness::arch::qwen4_exp::config::TextConfig,
    lvb: &candle_nn::var_builder::ShardedVarBuilder,
    dense: GgufDenseSource,
    embed: &Tensor,
    layer: usize,
    tokens: usize,
) -> Result<()> {
    use neuron::harness::arch::qwen4_exp::engine::scratch::Carve;
    use neuron::harness::arch::qwen4_exp::engine::{moe, prefill_moe};
    use neuron::harness::arch::qwen4_exp::native_experts::{
        CacheSize, GgufExpertSource, NativeExpertFactory,
    };
    use std::sync::Arc;

    if !neuron::harness::arch::qwen4_exp::engine_choice("NEURON_EXPERT_DEVICE_ROUTING", true) {
        bail!("the moe-prefill probe needs device routing (NEURON_EXPERT_DEVICE_ROUTING=0 is set)");
    }
    let cuda = device.as_cuda_device()?.clone();
    let shapes = gdn::shapes(text)?;
    let mshapes = moe::shapes(text)?;
    // A tier of `PROBE_TIER_MB` (default none): with one, part of the
    // layer is read from VRAM slots and the rest through the ring.
    let tier_mb = std::env::var("PROBE_TIER_MB")
        .ok()
        .and_then(|v| v.parse().ok());
    let experts = Arc::new(GgufExpertSource::open(
        gguf_path,
        device,
        text.num_hidden_layers,
        text.num_experts,
        text.hidden_size,
        text.moe_intermediate_size,
        tier_mb.map_or(CacheSize::Off, CacheSize::Fixed),
    )?);
    experts.fill()?;
    let dense: Arc<dyn LinearSource> = Arc::new(dense);
    let opts = neuron::harness::arch::qwen4_exp::LoadOptions {
        quant: None,
        safetensors_paths: &[],
        isq_cache: None,
        experts_onto: &Device::Cpu,
        experts_vb: None,
        expert_tier: None,
        external_experts: Some(Arc::new(NativeExpertFactory(experts.clone()))),
        dense: Some(dense.clone()),
        ngram_gguf: Some(gguf_path),
    };
    let hc = HyperConnection::load(
        &lvb.pp("mlp_hyper_connection"),
        text.hidden_size,
        text.hc_count,
        text.hc_lowrank,
        text.rms_norm_eps,
        true,
        Some(dense.as_ref()),
    )?;
    let block = neuron::harness::arch::qwen4_exp::moe::load(text, &lvb.pp("mlp"), &opts)?;
    let router_w = lvb
        .pp("mlp")
        .pp("gate")
        .get((text.num_experts, text.hidden_size), "weight")?;

    // The chunk: distinct tokens, each embedding repeated over the
    // streams, through the hyper-connection's read as the block sees it.
    let ids: Vec<u32> = (0..tokens)
        .map(|i| ((1000 + 7919 * i) % text.vocab_size) as u32)
        .collect();
    let h = embed
        .index_select(&Tensor::new(ids.as_slice(), device)?, 0)?
        .reshape((1, tokens, text.hidden_size))?
        .repeat((1, 1, text.hc_count))?
        .contiguous()?;
    let input = hc.split(&h)?.input;
    let started = std::time::Instant::now();
    let want = candle_core::Module::forward(&block, &input)?;
    let want: Vec<f32> = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let candle_ms = started.elapsed().as_millis();

    gdn::configure();
    let gguf = Gguf::open(gguf_path, &cuda)?;
    let weights = moe::MoeWeights::load(&gguf, layer, &shapes, &mshapes)?;
    let x = input.to_dtype(DType::F32)?.contiguous()?;
    let ring: usize = std::env::var("PROBE_RING")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let run = |ring: usize| -> Result<(Vec<f32>, u128)> {
        let mut need = Carve::measure();
        prefill_moe::PrefillMoe::new(
            &cuda,
            &shapes,
            &mshapes,
            tokens,
            2,
            experts.max_blob_bytes(),
            &mut need,
        )?;
        // SAFETY: the carved buffers are written before they are read.
        let region = unsafe { cuda.alloc::<u8>(need.used())? };
        let mut pf = prefill_moe::PrefillMoe::new(
            &cuda,
            &shapes,
            &mshapes,
            tokens,
            ring,
            experts.max_blob_bytes(),
            &mut Carve::over(&region),
        )?;
        let bo = cuda.alloc_zeros::<f32>(tokens * shapes.n_embd)?;
        let plan = experts.prefill_layer(layer)?;
        let resident = plan.resident.iter().filter(|r| r.is_some()).count();
        // Once to warm the kernels' set-up, then timed.
        let mut elapsed = 0;
        for _ in 0..2 {
            cuda.cuda_stream().synchronize()?;
            let started = std::time::Instant::now();
            pf.forward(
                &cuda,
                &weights,
                &plan,
                None,
                &shapes,
                &mshapes,
                address(&x)?,
                tokens,
                bo.device_ptr(bo.stream()).0,
            )?;
            cuda.cuda_stream().synchronize()?;
            elapsed = started.elapsed().as_micros();
        }
        println!(
            "  ring {ring}: {resident} experts resident, chunk in {:.2} ms",
            elapsed as f64 / 1e3
        );
        Ok((cuda.clone_dtoh(&bo)?, elapsed))
    };
    let (got, _) = run(ring)?;
    let (small, _) = run(2)?;
    let identical = got == small;

    let n = shapes.n_embd;
    let mut worst = (0f64, 0usize);
    for row in 0..tokens {
        let e = rel(&got[row * n..(row + 1) * n], &want[row * n..(row + 1) * n]);
        if e > worst.0 {
            worst = (e, row);
        }
    }
    // Routing agreement with candle's arithmetic (BF16 logits, f32
    // softmax, descending order).
    let probs = candle_nn::ops::softmax_last_dim(
        &input
            .reshape(((), text.hidden_size))?
            .matmul(&router_w.t()?)?
            .to_dtype(DType::F32)?,
    )?;
    let order: Vec<Vec<u32>> = probs.arg_sort_last_dim(false)?.to_vec2()?;
    let mut need = Carve::measure();
    prefill_moe::PrefillMoe::new(
        &cuda,
        &shapes,
        &mshapes,
        tokens,
        2,
        experts.max_blob_bytes(),
        &mut need,
    )?;
    // SAFETY: the carved buffers are written before they are read.
    let region = unsafe { cuda.alloc::<u8>(need.used())? };
    let mut pf = prefill_moe::PrefillMoe::new(
        &cuda,
        &shapes,
        &mshapes,
        tokens,
        ring,
        experts.max_blob_bytes(),
        &mut Carve::over(&region),
    )?;
    let bo = cuda.alloc_zeros::<f32>(tokens * n)?;
    pf.forward(
        &cuda,
        &weights,
        &experts.prefill_layer(layer)?,
        None,
        &shapes,
        &mshapes,
        address(&x)?,
        tokens,
        bo.device_ptr(bo.stream()).0,
    )?;
    let (eids, _) = pf.routed(&cuda, tokens, mshapes.k)?;
    // Routing in f32 from the same input and BF16 weights: which side
    // of a near-tie each path falls on.
    let exact: Vec<Vec<u32>> = candle_nn::ops::softmax_last_dim(
        &x.reshape(((), text.hidden_size))?
            .matmul(&router_w.to_dtype(DType::F32)?.t()?)?,
    )?
    .arg_sort_last_dim(false)?
    .to_vec2()?;
    let top = |v: &[u32]| -> Vec<i32> {
        let mut t: Vec<i32> = v[..mshapes.k].iter().map(|&e| e as i32).collect();
        t.sort_unstable();
        t
    };
    let (mut engine_off, mut candle_off) = (0, 0);
    for row in 0..tokens {
        let mut a: Vec<i32> = eids[row * mshapes.k..(row + 1) * mshapes.k].to_vec();
        a.sort_unstable();
        let f = top(&exact[row]);
        engine_off += usize::from(a != f);
        candle_off += usize::from(top(&order[row]) != f);
    }
    println!(
        "  against an f32 router: engine differs on {engine_off} rows, candle on {candle_off}"
    );
    let mut differ = 0;
    let (mut same_got, mut same_want) = (Vec::new(), Vec::new());
    for row in 0..tokens {
        let mut a: Vec<i32> = eids[row * mshapes.k..(row + 1) * mshapes.k].to_vec();
        let mut b: Vec<i32> = order[row][..mshapes.k].iter().map(|&e| e as i32).collect();
        a.sort_unstable();
        b.sort_unstable();
        if a == b {
            same_got.extend_from_slice(&got[row * n..(row + 1) * n]);
            same_want.extend_from_slice(&want[row * n..(row + 1) * n]);
        } else {
            differ += 1;
        }
    }
    // The rows routed alike isolate the arithmetic from routing ties.
    println!(
        "  rows routed alike: rel err {:.3e}",
        rel(&same_got, &same_want)
    );
    // A deliberate fault the probe must see: the output of one row in
    // eight scaled by 0.9.
    if std::env::var_os("PROBE_FAULT").is_some() {
        let mut faulty = got.clone();
        for row in (0..tokens).step_by(8) {
            faulty[row * n..(row + 1) * n]
                .iter_mut()
                .for_each(|v| *v *= 0.9);
        }
        println!("  with the fault: rel err {:.3e}", rel(&faulty, &want));
    }
    println!(
        "layer {layer} moe-prefill, {tokens} tokens: rel err {:.3e} overall, worst row {} at {:.3e}; \
         routing differs on {differ} rows; ring {ring} vs 2 identical: {identical}; candle {candle_ms} ms",
        rel(&got, &want),
        worst.1,
        worst.0
    );
    Ok(())
}

/// The mixer half of full-attention layer `LAYER` over `STEPS` tokens in
/// chunks of `PROBE_CHUNK` (default 2048) on the native prefill (#428) and
/// on candle, then one decode step on each from the caches the chunks
/// left. More than 2,051 tokens takes the selection past QSA's budget.
/// `PROBE_FAULT` clears the engine's caches before the decode step.
#[allow(clippy::too_many_arguments)]
fn run_qsa_prefill(
    gguf_path: &Path,
    device: &Device,
    text: &neuron::harness::arch::qwen4_exp::config::TextConfig,
    lvb: &candle_nn::var_builder::ShardedVarBuilder,
    source: Option<&dyn LinearSource>,
    embed: &Tensor,
    layer: usize,
    tokens: usize,
) -> Result<()> {
    use neuron::harness::arch::qwen4_exp::engine::attn;
    use neuron::harness::arch::qwen4_exp::engine::prefill_hc::ChunkHc;
    use neuron::harness::arch::qwen4_exp::engine::prefill_qsa::PrefillQsa;
    use neuron::harness::arch::qwen4_exp::engine::scratch::Carve;
    use neuron::harness::arch::qwen4_exp::full_attn::Attention;
    use std::sync::Arc;

    let chunk: usize = std::env::var("PROBE_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let cuda = device.as_cuda_device()?.clone();
    let shapes = gdn::shapes(text)?;
    let ashapes = attn::shapes(text, (tokens + 1).div_ceil(4) * 4 + 16)?;
    let wide = shapes.hc * shapes.n_embd;
    let rotary = Arc::new(neuron::harness::arch::qwen4_exp::model::rotary_for(
        text,
        DType::BF16,
        device,
    )?);
    let hc = HyperConnection::load(
        &lvb.pp("attn_hyper_connection"),
        text.hidden_size,
        text.hc_count,
        text.hc_lowrank,
        text.rms_norm_eps,
        true,
        source,
    )?;
    let mut candle_attn = Attention::load(text, rotary.clone(), &lvb.pp("self_attn"), source)?;
    let residual = |ids: &[u32]| -> Result<Tensor> {
        Ok(embed
            .index_select(&Tensor::new(ids, device)?, 0)?
            .reshape((1, ids.len(), text.hidden_size))?
            .repeat((1, 1, text.hc_count))?
            .contiguous()?)
    };
    let ids: Vec<u32> = (0..=tokens)
        .map(|i| ((1000 + 7919 * i) % text.vocab_size) as u32)
        .collect();

    gdn::configure();
    let gguf = Gguf::open(gguf_path, &cuda)?;
    let weights = attn::AttnWeights::load(&gguf, layer, &shapes, &ashapes)?;
    let mut cache = attn::AttnCache::new(&cuda, &ashapes)?;
    let mut need = Carve::measure();
    PrefillQsa::new(&cuda, &shapes, &ashapes, chunk, &mut need)?;
    // SAFETY: the carved buffers are written before they are read.
    let region = unsafe { cuda.alloc::<u8>(need.used())? };
    let mut pf = PrefillQsa::new(&cuda, &shapes, &ashapes, chunk, &mut Carve::over(&region))?;
    let mut chunk_hc = ChunkHc::new(&cuda, &shapes, chunk)?;

    let mut p0 = 0;
    while p0 < tokens {
        let t = chunk.min(tokens - p0);
        let h = residual(&ids[p0..p0 + t])?;
        // candle, with the causal mask its model builds.
        let mask: Vec<f32> = (0..t)
            .flat_map(|i| {
                (0..t + p0).map(move |j| if j <= i + p0 { 0. } else { f32::NEG_INFINITY })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (1, 1, t, t + p0), device)?.to_dtype(DType::BF16)?;
        let split = hc.split(&h)?;
        let inject = split
            .inject
            .as_ref()
            .context("a decoder hyper-connection injects")?;
        let (cos, sin) = rotary.plain_cos_sin(p0, t)?;
        let started = std::time::Instant::now();
        let mixed = candle_attn.forward(&split.input, Some(&mask), &cos, &sin, p0, None)?;
        let want: Vec<f32> = hc
            .combine(&split.residual, &mixed, inject)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let candle_ms = started.elapsed().as_millis();

        let host: Vec<f32> = h.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let r = cuda.clone_htod(&host)?;
        cuda.cuda_stream().synchronize()?;
        let started = std::time::Instant::now();
        pf.forward(
            &cuda,
            &mut chunk_hc,
            &weights,
            &mut cache,
            &shapes,
            &ashapes,
            r.device_ptr(r.stream()).0,
            p0,
            t,
            None,
        )?;
        cuda.cuda_stream().synchronize()?;
        let native_us = started.elapsed().as_micros();
        let got = cuda.clone_dtoh(&r)?;

        let delta =
            |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
        let mut worst = (0f64, 0usize);
        for row in 0..t {
            let span = row * wide..(row + 1) * wide;
            let e = rel(
                &delta(&got[span.clone()], &host[span.clone()]),
                &delta(&want[span.clone()], &host[span]),
            );
            if e > worst.0 {
                worst = (e, p0 + row);
            }
        }
        println!(
            "layer {layer} qsa-prefill, cells {p0}..{}: contribution rel err {:.3e} overall, \
             worst cell {} at {:.3e}; native {:.2} ms, candle {candle_ms} ms",
            p0 + t,
            rel(&delta(&got, &host), &delta(&want, &host)),
            worst.1,
            worst.0,
            native_us as f64 / 1e3
        );
        p0 += t;
    }

    // ---- one decode step on each, from the chunks' caches.
    if std::env::var_os("PROBE_FAULT").is_some() {
        cache.clear(&cuda)?;
    }
    let h = residual(&ids[tokens..])?;
    let split = hc.split(&h)?;
    let inject = split
        .inject
        .as_ref()
        .context("a decoder hyper-connection injects")?;
    let (cos, sin) = rotary.plain_cos_sin(tokens, 1)?;
    let mixed = candle_attn.forward(&split.input, None, &cos, &sin, tokens, None)?;
    let want: Vec<f32> = hc
        .combine(&split.residual, &mixed, inject)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1()?;
    let mut scratch = attn::AttnScratch::new(&cuda, &shapes, &ashapes)?;
    let mut positions = cuda.alloc_zeros::<i32>(40)?;
    let pos = tokens as i32;
    let n_kv = pos + 1;
    let mut host = [pos; 40];
    host[32..36].fill(0);
    host[36..].copy_from_slice(&[pos, n_kv, n_kv / 4, n_kv.min(ashapes.cap as i32)]);
    cuda.memcpy_htod(&host, &mut positions)?;
    let h32 = h.to_dtype(DType::F32)?.contiguous()?;
    let mut out = cuda.alloc_zeros::<f32>(wide)?;
    let pos = positions.device_ptr(positions.stream()).0;
    let stream = cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void;
    half_into(&h32, &mut out, &shapes, stream, |r| {
        attn::forward(
            &weights,
            &mut cache,
            &mut scratch,
            &shapes,
            &ashapes,
            pos,
            pos + 36 * 4,
            None,
            r,
            None,
            stream,
        )
    })?;
    let got = cuda.clone_dtoh(&out)?;
    let input: Vec<f32> = h32.flatten_all()?.to_vec1()?;
    let delta = |r: &[f32]| -> Vec<f32> { r.iter().zip(&input).map(|(a, b)| a - b).collect() };
    println!(
        "  decode step at cell {tokens}: contribution rel err {:.3e}",
        rel(&delta(&got), &delta(&want))
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_attn(
    gguf_path: &Path,
    device: &Device,
    text: &neuron::harness::arch::qwen4_exp::config::TextConfig,
    lvb: &candle_nn::var_builder::ShardedVarBuilder,
    source: Option<&dyn LinearSource>,
    embed: &Tensor,
    layer: usize,
    steps: usize,
) -> Result<()> {
    use neuron::harness::arch::qwen4_exp::engine::attn;
    use neuron::harness::arch::qwen4_exp::full_attn::Attention;
    use std::sync::Arc;

    let cuda = device.as_cuda_device()?.clone();
    let shapes = gdn::shapes(text)?;
    let ashapes = attn::shapes(text, steps.max(16))?;
    let rotary = Arc::new(neuron::harness::arch::qwen4_exp::model::rotary_for(
        text,
        DType::BF16,
        device,
    )?);
    let hc = HyperConnection::load(
        &lvb.pp("attn_hyper_connection"),
        text.hidden_size,
        text.hc_count,
        text.hc_lowrank,
        text.rms_norm_eps,
        true,
        source,
    )?;
    let mut candle_attn = Attention::load(text, rotary.clone(), &lvb.pp("self_attn"), source)?;

    gdn::configure();
    let gguf = Gguf::open(gguf_path, &cuda)?;
    let weights = attn::AttnWeights::load(&gguf, layer, &shapes, &ashapes)?;
    let mut cache = attn::AttnCache::new(&cuda, &ashapes)?;
    let mut scratch = attn::AttnScratch::new(&cuda, &shapes, &ashapes)?;
    // 32 rotary positions, then (16-byte aligned) QSA's step.
    let mut positions = cuda.alloc_zeros::<i32>(40)?;
    let mut out = cuda.alloc_zeros::<f32>(shapes.hc * shapes.n_embd)?;
    let stream = cuda.cuda_stream().cu_stream() as *mut std::ffi::c_void;
    // The step's own branch, so the parity check covers the forked order.
    let branch = branch::Branch::new(&cuda)?;

    let mut worst = 0f64;
    for step in 0..steps {
        let token = (1000 + 7919 * step) % text.vocab_size;
        let h = embed
            .i(token)?
            .reshape((1, 1, text.hidden_size))?
            .repeat((1, 1, text.hc_count))?
            .contiguous()?;
        let split = hc.split(&h)?;
        let inject = split
            .inject
            .as_ref()
            .context("a decoder hyper-connection injects")?;
        let (cos, sin) = rotary.plain_cos_sin(step, 1)?;
        let mixed = candle_attn.forward(&split.input, None, &cos, &sin, step, None)?;
        let want = hc.combine(&split.residual, &mixed, inject)?;

        // A deliberate fault: positions one ahead of candle's.
        let shift = i32::from(std::env::var_os("PROBE_FAULT_POSITION").is_some());
        let pos = step as i32 + shift;
        let mut host = [pos; 40];
        let n_kv = pos + 1;
        host[32..36].fill(0);
        host[36..].copy_from_slice(&[pos, n_kv, n_kv / 4, n_kv.min(ashapes.cap as i32)]);
        cuda.memcpy_htod(&host, &mut positions)?;
        let h32 = h.to_dtype(DType::F32)?.contiguous()?;
        let pos = positions.device_ptr(positions.stream()).0;
        half_into(&h32, &mut out, &shapes, stream, |r| {
            attn::forward(
                &weights,
                &mut cache,
                &mut scratch,
                &shapes,
                &ashapes,
                pos,
                pos + 36 * 4,
                None,
                r,
                branch.as_ref(),
                stream,
            )
        })?;
        cuda.cuda_stream().synchronize()?;
        let input: Vec<f32> = h32.flatten_all()?.to_vec1()?;
        let want: Vec<f32> = want.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let got = cuda.clone_dtoh(&out)?;
        let delta = |r: &[f32]| -> Vec<f32> { r.iter().zip(&input).map(|(a, b)| a - b).collect() };
        let err = rel(&delta(&got), &delta(&want));
        worst = worst.max(err);
        println!(
            "layer {layer} attn step {step} token {token}: contribution rel err {err:.3e}, |out-in| {:.3e}",
            delta(&want)
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt()
        );
    }
    println!("layer {layer} attn: worst {worst:.3e} over {steps} steps");
    Ok(())
}
