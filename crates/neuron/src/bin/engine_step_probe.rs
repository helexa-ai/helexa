//! Checks the native decode step (#427) end to end against candle's
//! model, on the real checkpoint and GGUF.
//!
//! ```sh
//! NEURON_EXPERT_DEVICE_ROUTING=1 neuron-engine-step-probe GGUF_FIRST_SHARD HF_SNAPSHOT_DIR [STEPS]
//! ```
//!
//! Decodes a fixed token sequence from position 0 through both, one token
//! at a time, and compares each step's next-token distribution: KL from
//! candle's to the engine's, and whether the top token agrees. Both share
//! one expert source (and its VRAM tier, if NEURON_EXPERT_CACHE_MB is set) and the
//! GGUF's Q8_0 dense projections; candle runs in BF16 as served. The
//! engine takes PLE's contribution from candle's own PLE block, run on the
//! engine's residual, and candle's state is restored around that so its
//! own forward sees each token once.
//!
//! The native prefill (#428), with `PROBE_PREFILL=<n>` (candle prefills
//! `n` tokens, the engine decodes on from its state):
//!
//! - `PROBE_NATIVE_PREFILL=<chunk>` prefills the engine's run on the
//!   native prompt path instead, in chunks of that size; its first
//!   compared entry is the prefill's own next-token distribution. Chunk 1
//!   is the engine decoding the prompt token by token: the yardstick, as a
//!   candle prefill hands the engine candle's exact state.
//! - `PROBE_STATE_DIFF=<chunk>` compares the sequence state (every
//!   layer's caches) after a native prefill, and after the engine decoding
//!   the prompt token by token, with candle's after its prefill; and runs
//!   the serving sequence (prefill, decode, snapshot, a second request).
//!
//! `PROBE_IMAGE=<png or jpeg>[:<another>...]` checks an image prompt on the native
//! prefill (`PROBE_NATIVE_PREFILL=<chunk>`, default 2048): text, the
//! image's placeholders, more text, then decode steps, through candle and
//! through the engine. The same ids as plain text (no image rows, plain
//! positions) are the yardstick for how far the two prefills differ
//! anyway. `STEPS` sizes the engine's caches: it must cover the prompt.
//! `PROBE_IMAGE_QUESTION` makes the text around the image a chat turn
//! asking about it, and prints both paths' likeliest answers, so a fault
//! in how the image is placed shows as a wrong answer, not only as KL.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CudaStorage, DType, Device, Storage, Tensor};
use candle_nn::var_builder::ShardedSafeTensors;

use neuron::harness::arch::qwen3_5::proj::LinearSource;
use neuron::harness::arch::qwen4_exp::config::Config;
use neuron::harness::arch::qwen4_exp::engine::decoder::NativeDecoder;
use neuron::harness::arch::qwen4_exp::engine::weights::Gguf;
use neuron::harness::arch::qwen4_exp::gguf_dense::{GgufDenseSource, Heads};
use neuron::harness::arch::qwen4_exp::model::Qwen4ExpForCausalLM;
use neuron::harness::arch::qwen4_exp::native_experts::{
    CacheSize, GgufExpertSource, NativeExpertFactory,
};

fn softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = x.iter().map(|&v| f64::from(v - m).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|v| v / z).collect()
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn main() -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        bail!(
            "usage: {} GGUF_FIRST_SHARD HF_SNAPSHOT_DIR [STEPS]",
            args[0]
        );
    }
    if std::env::var("NEURON_EXPERT_DEVICE_ROUTING").as_deref() != Ok("1") {
        bail!("needs NEURON_EXPERT_DEVICE_ROUTING=1");
    }
    let (gguf_path, hf) = (Path::new(&args[1]), Path::new(&args[2]));
    let steps: usize = args.get(3).map_or(Ok(16), |v| v.parse())?;

    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?.clone();
    let cfg = Config::from_config_json(
        &std::fs::read_to_string(hf.join("config.json")).context("read config.json")?,
    )?;
    let text = &cfg.text_config;

    let experts = Arc::new(GgufExpertSource::open(
        gguf_path,
        &device,
        text.num_hidden_layers,
        text.num_experts,
        text.hidden_size,
        text.moe_intermediate_size,
        // NEURON_EXPERT_CACHE_MB, as served: a VRAM tier (filled from
        // NEURON_EXPERT_PROFILE) changes where experts are read, not what
        // they compute.
        neuron::harness::arch::qwen3_5::expert_tier::configured_budget_mb()
            .map_or(CacheSize::Off, CacheSize::Fixed),
    )?);
    experts.fill()?;
    let dense_source = Arc::new(GgufDenseSource::open(
        gguf_path,
        &device,
        Heads {
            key_heads: text.linear_num_key_heads,
            value_heads: text.linear_num_value_heads,
            head_dim: text.linear_value_head_dim,
        },
        text.linear_num_key_heads * text.linear_key_head_dim,
    )?);
    let mut paths: Vec<_> = std::fs::read_dir(hf)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    paths.sort();
    // SAFETY: the checkpoint is not modified while mapped.
    let vb = unsafe { ShardedSafeTensors::var_builder(&paths, DType::BF16, &device)? };
    let mut model = Qwen4ExpForCausalLM::load(
        &cfg,
        DType::BF16,
        &device,
        &vb,
        &neuron::harness::arch::qwen4_exp::LoadOptions {
            quant: None,
            safetensors_paths: &paths,
            isq_cache: None,
            experts_onto: &Device::Cpu,
            experts_vb: None,
            expert_tier: None,
            external_experts: Some(Arc::new(NativeExpertFactory(experts.clone()))),
            dense: Some(dense_source.clone() as Arc<dyn LinearSource>),
            ngram_gguf: Some(gguf_path),
        },
    )?;

    // Shared as served: the engine reads candle's embedding, LM head and
    // GGUF uploads where they match, rather than holding its own.
    let gguf = Gguf::open(gguf_path, &cuda)?.sharing(dense_source);
    let mut engine = NativeDecoder::load(
        &gguf,
        text,
        experts.clone(),
        steps.max(16),
        model.engine_shared_weights(),
    )?;
    let wide = text.hidden_size * text.hc_count;

    // PROBE_TOKENS: a comma-separated id file (a real prompt); else a
    // fixed synthetic sequence. PROBE_DUMP_DIR: each step's logits as
    // e<pos>.f32 (engine) and c<pos>.f32 (candle), for comparing both
    // against another engine on the same prefix.
    let tokens: Vec<u32> = match std::env::var_os("PROBE_TOKENS") {
        Some(path) => std::fs::read_to_string(path)?
            .trim()
            .split(',')
            .take(steps)
            .map(|t| t.trim().parse())
            .collect::<Result<_, _>>()?,
        None => (0..steps)
            .map(|i| (1000 + 7919 * i) as u32 % 150_000)
            .collect(),
    };
    let dump = std::env::var_os("PROBE_DUMP_DIR").map(std::path::PathBuf::from);
    let write = |name: String, values: &[f32]| -> Result<()> {
        if let Some(dir) = &dump {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(name), bytes)?;
        }
        Ok(())
    };
    if let Some(images) = std::env::var_os("PROBE_IMAGE") {
        model.attach_native_decoder(engine);
        let images: Vec<_> = std::env::split_paths(&images).collect();
        return image_parity(&mut model, &device, hf, &paths, &images, &tokens);
    }
    if let Some(n) = std::env::var("PROBE_PREFILL")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        model.attach_native_decoder(engine);
        if let Some(chunk) = std::env::var("PROBE_STATE_DIFF")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            return state_diff(&mut model, &device, &tokens[..n], chunk);
        }
        return handover(&mut model, &device, &tokens, n);
    }
    if let Some(n) = std::env::var("PROBE_TIMING")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        return time_steps(
            &mut engine,
            &mut model,
            &cuda,
            &tokens,
            n.min(tokens.len()),
            wide,
        );
    }
    let (mut kl_sum, mut agree, mut worst, mut kl_head_sum) = (0f64, 0usize, 0f64, 0f64);
    let lm_head = vb
        .pp("lm_head")
        .get((text.vocab_size, text.hidden_size), "weight")?;
    for (pos, &token) in tokens.iter().enumerate() {
        let ids = Tensor::new(&[[token]], &device)?;
        let snapshot = model.snapshot_kv_cache()?;

        engine.set_step(token, pos)?;
        model.ngram_step_into(token, engine.ple_input())?;
        // Faults the comparison must catch: no n-gram rows, or a PLE conv
        // history that never accumulates.
        if std::env::var_os("PROBE_FAULT_PLE_ROWS").is_some() {
            engine.ple_input().fill(0.0);
        }
        if std::env::var_os("PROBE_FAULT_PLE_HISTORY").is_some() {
            engine.import_ple(None)?;
        }
        engine.segment()?;
        let got = engine.logits()?;
        // The engine's final hidden state through candle's own BF16 head:
        // separates the Q6_K head from everything before it.
        // SAFETY: written in full by the copy below.
        let mut mixed = unsafe { cuda.alloc::<f32>(text.hidden_size)? };
        cuda.memcpy_dtod(engine.mixed(), &mut mixed)?;
        let mixed = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(mixed, cuda.clone())),
            (1, text.hidden_size),
        ));
        let via_head: Vec<f32> = mixed
            .to_dtype(DType::BF16)?
            .matmul(&lm_head.t()?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        model.restore_kv_cache(&snapshot)?;
        let want: Vec<f32> = model
            .forward(&ids, pos)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        let kl_of = |p: &[f64], q: &[f64]| -> f64 {
            p.iter()
                .zip(q)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-30)).ln())
                .sum()
        };
        write(format!("e{pos}.f32"), &got)?;
        write(format!("c{pos}.f32"), &want)?;
        let p = softmax(&want);
        let kl = kl_of(&p, &softmax(&got));
        let kl_head = kl_of(&p, &softmax(&via_head));
        kl_head_sum += kl_head;
        let same = argmax(&want) == argmax(&got);
        kl_sum += kl;
        agree += usize::from(same);
        worst = worst.max(kl);
        println!(
            "pos {pos} token {token}: KL {kl:.4e} (BF16 head {kl_head:.4e}) top1 candle {} engine {} {}",
            argmax(&want),
            argmax(&got),
            if same { "same" } else { "DIFFERENT" }
        );
    }
    // PLE's conv history after the same tokens, engine against candle:
    // the logits barely see it over a short run, so it is checked here.
    if let Some(want) = model.ple_conv_state()? {
        let want = want.to_dtype(DType::F32)?.flatten_all()?;
        let got = engine.export_ple(DType::F32)?.flatten_all()?;
        let diff = (&got - &want)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let norm = want.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        println!("PLE history: relative L2 {:.4e}", diff / norm.max(1e-30));
    }
    println!(
        "{steps} steps: mean KL {:.4e} (through candle's BF16 head {:.4e}), worst {worst:.4e}, top-1 agree {agree}/{steps}",
        kl_sum / steps as f64,
        kl_head_sum / steps as f64
    );
    Ok(())
}

/// Engine-only decode timing: the same tokens eagerly, then with each
/// segment replayed from its graph. Per step: write the inputs, adapt the
/// tier, segment one, PLE (eager, on the host-gathered n-grams), segment
/// two, read the logits.
fn time_steps(
    engine: &mut NativeDecoder,
    model: &mut Qwen4ExpForCausalLM,
    cuda: &candle_core::CudaDevice,
    tokens: &[u32],
    n: usize,
    wide: usize,
) -> Result<()> {
    let device = Device::Cuda(cuda.clone());
    let mut eager_logits: Vec<Vec<f32>> = Vec::new();
    for graphs in [false, true] {
        engine.reset()?;
        model.clear_kv_cache()?;
        let mut times = Vec::with_capacity(n);
        let mut first = Vec::new();
        let (mut worst_kl, mut agree) = (0f64, 0usize);
        for (pos, &token) in tokens.iter().take(n).enumerate() {
            let started = std::time::Instant::now();
            let ids = Tensor::new(&[[token]], &device)?;
            engine.set_step(token, pos)?;
            model.ngram_step_into(token, engine.ple_input())?;
            engine.adapt()?;
            if graphs {
                engine.run_step()?;
            } else {
                engine.segment()?;
            }
            let logits = engine.logits()?;
            times.push(started.elapsed().as_secs_f64() * 1e3);
            if graphs {
                let (p, q) = (softmax(&eager_logits[pos]), softmax(&logits));
                let kl: f64 = p
                    .iter()
                    .zip(&q)
                    .filter(|(a, _)| **a > 0.0)
                    .map(|(a, b)| a * (a / b.max(1e-30)).ln())
                    .sum();
                worst_kl = worst_kl.max(kl);
                agree += usize::from(argmax(&eager_logits[pos]) == argmax(&logits));
            } else {
                eager_logits.push(logits.clone());
            }
            if pos == 0 {
                first = logits;
            }
        }
        let steady: Vec<f64> = times.iter().skip(3).copied().collect();
        let mean = steady.iter().sum::<f64>() / steady.len().max(1) as f64;
        println!(
            "{}: {n} tokens, steady {mean:.2} ms/token ({:.1} tok/s); first-step top-1 {}",
            if graphs { "graphs" } else { "eager " },
            1e3 / mean,
            argmax(&first)
        );
        if graphs {
            println!(
                "graphs vs eager over {n} steps: worst KL {worst_kl:.3e}, top-1 agree {agree}/{n}"
            );
        }
    }
    Ok(())
}

/// The sequence's state after a candle prefill and after a native one in
/// `chunk`-token chunks, compared tensor by tensor: where the native
/// prefill (#428) departs from candle's, layer by layer.
fn state_diff(
    model: &mut Qwen4ExpForCausalLM,
    device: &Device,
    prompt: &[u32],
    chunk: usize,
) -> Result<()> {
    model.clear_kv_cache()?;
    model.set_native_prefill(None);
    model.set_native_decode(false);
    model.forward(&Tensor::new(prompt, device)?.unsqueeze(0)?, 0)?;
    let want = model.snapshot_kv_cache()?;
    model.clear_kv_cache()?;
    model.set_native_decode(true);
    model.set_native_prefill(Some(chunk));
    for start in (0..prompt.len()).step_by(chunk) {
        let end = (start + chunk).min(prompt.len());
        model.forward(
            &Tensor::new(&prompt[start..end], device)?.unsqueeze(0)?,
            start,
        )?;
    }
    // As served: decode on from the prefill (each step's graph captured
    // after the prefill ran), then a snapshot (the prefix cache's), then
    // the next request.
    for (i, &token) in prompt.iter().take(4).enumerate() {
        model.forward(&Tensor::new(&[[token]], device)?, prompt.len() + i)?;
    }
    device.synchronize()?;
    println!("decode after the native prefill: ok");
    model.snapshot_kv_cache()?;
    model.clear_kv_cache()?;
    for start in (0..prompt.len()).step_by(chunk) {
        let end = (start + chunk).min(prompt.len());
        model.forward(
            &Tensor::new(&prompt[start..end], device)?.unsqueeze(0)?,
            start,
        )?;
    }
    let got = model.snapshot_kv_cache()?;
    for (i, &token) in prompt.iter().take(4).enumerate() {
        model.forward(&Tensor::new(&[[token]], device)?, prompt.len() + i)?;
    }
    println!("a second request, prefill and decode: ok");
    // The engine decoding the prompt token by token from cell 0: its own
    // drift from candle, the yardstick for the prefill's.
    model.clear_kv_cache()?;
    model.set_native_prefill(None);
    model.set_native_decode(true);
    for (pos, &token) in prompt.iter().enumerate() {
        model
            .forward(&Tensor::new(&[[token]], device)?, pos)
            .with_context(|| format!("engine decode at {pos}"))?;
    }
    let stepped = model.snapshot_kv_cache()?;
    let rel = |w: &Tensor, g: &Tensor, label: &str| -> Result<f32> {
        // The engine exports a GDN conv window with its oldest column
        // (which the next step shifts out) zeroed: compare the rest.
        let (w, g) = if label.ends_with("conv") && w.rank() == 3 {
            let n = w.dim(2)?;
            (w.narrow(2, 1, n - 1)?, g.narrow(2, 1, n - 1)?)
        } else {
            (w.clone(), g.clone())
        };
        let w = w.to_dtype(DType::F32)?.flatten_all()?;
        let g = g.to_dtype(DType::F32)?.flatten_all()?;
        Ok((w.sub(&g)?.sqr()?.sum_all()?.to_scalar::<f32>()?
            / w.sqr()?.sum_all()?.to_scalar::<f32>()?.max(1e-30))
        .sqrt())
    };
    println!("vs candle's prefill: native prefill | engine decode");
    for (((label, w), (_, g)), (_, d)) in want
        .labelled_tensors()
        .iter()
        .zip(got.labelled_tensors())
        .zip(stepped.labelled_tensors())
    {
        println!(
            "{label}: rel err {:.3e} | {:.3e}",
            rel(w, &g, label)?,
            rel(w, &d, label)?
        );
    }
    Ok(())
}

/// Teacher-forced decode after a candle prefill of `n` tokens, twice: on
/// candle alone, then on the attached engine (which takes candle's state
/// over at its first step). Compares every step's next-token
/// distribution.
fn handover(
    model: &mut Qwen4ExpForCausalLM,
    device: &Device,
    tokens: &[u32],
    n: usize,
) -> Result<()> {
    if tokens.len() <= n {
        bail!(
            "{} tokens leave nothing to decode after a {n}-token prefill",
            tokens.len()
        );
    }
    // PROBE_NATIVE_PREFILL=<chunk>: the engine's run prefills on the
    // native prompt path (#428) too, fed in chunks of that size as the
    // harness feeds them; its first entry is then the prefill's own
    // next-token distribution, compared like every decode step.
    let native_prefill: Option<usize> = std::env::var("PROBE_NATIVE_PREFILL")
        .ok()
        .and_then(|v| v.parse().ok());
    let run = |model: &mut Qwen4ExpForCausalLM, native: bool| -> Result<Vec<Vec<f32>>> {
        model.clear_kv_cache()?;
        let mut out = Vec::new();
        let prefill = native.then_some(native_prefill).flatten();
        model.set_native_prefill(prefill);
        model.set_native_decode(prefill.is_some());
        let started = std::time::Instant::now();
        let chunk = prefill.unwrap_or(n);
        let mut last = None;
        for start in (0..n).step_by(chunk) {
            let end = (start + chunk).min(n);
            let prompt = Tensor::new(&tokens[start..end], device)?.unsqueeze(0)?;
            last = Some(model.forward(&prompt, start)?);
        }
        if native_prefill.is_some() {
            device.synchronize()?;
            println!(
                "{} prefill of {n}: {:.0} ms",
                if prefill.is_some() {
                    "native"
                } else {
                    "candle"
                },
                started.elapsed().as_secs_f64() * 1e3
            );
            let last = last.context("an empty prompt")?;
            out.push(last.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?);
        }
        model.set_native_decode(native);
        model.set_native_prefill(None);
        for (pos, &token) in tokens.iter().enumerate().skip(n) {
            let ids = Tensor::new(&[[token]], device)?;
            out.push(
                model
                    .forward(&ids, pos)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1()?,
            );
        }
        Ok(out)
    };
    let started = std::time::Instant::now();
    let want = run(model, false)?;
    let candle_ms = started.elapsed().as_secs_f64() * 1e3;
    let started = std::time::Instant::now();
    let got = run(model, true)?;
    let engine_ms = started.elapsed().as_secs_f64() * 1e3;
    // The prefill's own next-token logits, for a third reference to judge
    // (`PROBE_DUMP_DIR`): `c<n>.f32` candle's, `e<n>.f32` the engine's.
    if let (Some(dir), Some(w), Some(g)) = (
        std::env::var_os("PROBE_DUMP_DIR"),
        want.first(),
        got.first(),
    ) {
        let dir = std::path::PathBuf::from(dir);
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(dir.join(format!("c{n}.f32")), bytes(w))?;
        std::fs::write(dir.join(format!("e{n}.f32")), bytes(g))?;
    }
    let (mut kl_sum, mut worst, mut agree) = (0f64, 0f64, 0usize);
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        let (p, q) = (softmax(w), softmax(g));
        let kl: f64 = p
            .iter()
            .zip(&q)
            .filter(|(a, _)| **a > 0.0)
            .map(|(a, b)| a * (a / b.max(1e-30)).ln())
            .sum();
        kl_sum += kl;
        worst = worst.max(kl);
        let same = argmax(w) == argmax(g);
        agree += usize::from(same);
        if i < 4 || !same {
            println!(
                "pos {}: KL {kl:.4e} top1 candle {} engine {}",
                n + i,
                argmax(w),
                argmax(g)
            );
        }
    }
    let m = want.len();
    println!(
        "prefill {n}, {m} decode steps: mean KL {:.4e}, worst {worst:.4e}, top-1 {agree}/{m}; \
         wall (prefill + decode) candle {candle_ms:.0} ms, engine {engine_ms:.0} ms",
        kl_sum / m as f64
    );
    Ok(())
}

/// Candle's and the engine's distributions over `want` and `got`: mean
/// and worst KL from candle's, and how often the top token agrees.
fn compare(want: &[Vec<f32>], got: &[Vec<f32>]) -> (f64, f64, usize) {
    let (mut sum, mut worst, mut agree) = (0f64, 0f64, 0usize);
    for (w, g) in want.iter().zip(got) {
        let (p, q) = (softmax(w), softmax(g));
        let kl: f64 = p
            .iter()
            .zip(&q)
            .filter(|(a, _)| **a > 0.0)
            .map(|(a, b)| a * (a / b.max(1e-30)).ln())
            .sum();
        sum += kl;
        worst = worst.max(kl);
        agree += usize::from(argmax(w) == argmax(g));
    }
    (sum / want.len().max(1) as f64, worst, agree)
}

/// `PROBE_IMAGE`: an image prompt through candle's prefill and the
/// native one (#428), each followed by decode steps on its own path.
fn image_parity(
    model: &mut Qwen4ExpForCausalLM,
    device: &Device,
    hf: &Path,
    paths: &[std::path::PathBuf],
    images: &[std::path::PathBuf],
    tokens: &[u32],
) -> Result<()> {
    use base64::Engine;
    use neuron::harness::arch::qwen3_5::vision::{VisionConfig, VisionTower};
    use neuron::harness::arch::qwen4_exp::model::Vision;
    use neuron::harness::preprocess::{PreprocessProfile, preprocess_data_uri};

    let chunk: usize = std::env::var("PROBE_NATIVE_PREFILL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(hf.join("config.json"))?)?;
    let id = |key: &str| -> Result<u32> {
        let v = raw[key]
            .as_u64()
            .with_context(|| format!("config.json has no {key}"))?;
        Ok(u32::try_from(v)?)
    };
    let (image_id, start_id, end_id) = (
        id("image_token_id")?,
        id("vision_start_token_id")?,
        id("vision_end_token_id")?,
    );
    let vcfg: VisionConfig = serde_json::from_value(raw["vision_config"].clone())?;
    // SAFETY: the checkpoint is not modified while mapped.
    let vb = unsafe { ShardedSafeTensors::var_builder(paths, DType::BF16, device)? };
    let tower = VisionTower::load(vcfg, vb.pp("model.visual"))?;
    model.attach_vision(Vision::new(tower, device.clone()));
    let factor = model.vision_grid_factor().context("no vision tower")?;

    for image in images {
        println!("== {}", image.display());
        let ext = image.extension().and_then(|e| e.to_str()).unwrap_or("png");
        let mime = if ext.eq_ignore_ascii_case("png") {
            "png"
        } else {
            "jpeg"
        };
        let uri = format!(
            "data:image/{mime};base64,{}",
            base64::engine::general_purpose::STANDARD.encode(std::fs::read(image)?)
        );
        let (px, h, w) = preprocess_data_uri(&uri, &PreprocessProfile::qwen3_6())?;
        let (h, w) = (h as usize, w as usize);
        let pixels = Tensor::from_vec(px, (3, h, w), device)?;
        let n_image = (h / factor) * (w / factor);

        // PROBE_IMAGE_QUESTION: one chat turn asking about the image, so the
        // answer depends on what it shows and where (PROBE_IMAGE_ANSWER is
        // decoded after it); else synthetic ids around the image.
        let tokenizer = tokenizers::Tokenizer::from_file(hf.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load tokenizer.json: {e}"))?;
        let encode = |text: &str| -> Result<Vec<u32>> {
            Ok(tokenizer
                .encode(text, false)
                .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?
                .get_ids()
                .to_vec())
        };
        let (head, tail, follow) = match std::env::var("PROBE_IMAGE_QUESTION") {
            Ok(question) => (
                encode("<|im_start|>user\n")?,
                encode(&format!(
                    "{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ))?,
                encode(
                    &std::env::var("PROBE_IMAGE_ANSWER")
                        .unwrap_or_else(|_| "The cat is on the left.".into()),
                )?,
            ),
            Err(_) => {
                let (before, after, decode) = (16, 32, 16);
                if tokens.len() < before + after + decode {
                    bail!(
                        "needs {} tokens, have {}",
                        before + after + decode,
                        tokens.len()
                    );
                }
                (
                    tokens[..before].to_vec(),
                    tokens[before..before + after].to_vec(),
                    tokens[before + after..before + after + decode].to_vec(),
                )
            }
        };
        let decode = follow.len();
        let mut prompt = head;
        prompt.push(start_id);
        prompt.extend(std::iter::repeat_n(image_id, n_image));
        prompt.push(end_id);
        prompt.extend(&tail);
        let follow = &follow[..];
        println!(
            "image {w}x{h}: {n_image} image tokens, prompt {}",
            prompt.len()
        );
        // The prompt's own next-token distribution, as the three likeliest.
        let top = |logits: &[f32]| -> String {
            let p = softmax(logits);
            let mut idx: Vec<usize> = (0..p.len()).collect();
            idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            idx[..3]
                .iter()
                .map(|&i| {
                    let t = tokenizer.decode(&[i as u32], false).unwrap_or_default();
                    format!("{t:?} {:.3}", p[i])
                })
                .collect::<Vec<_>>()
                .join(", ")
        };

        // One request: the prompt (as an image prompt, or as plain text), then
        // the decode steps, all on candle or all on the engine.
        // `prefill`: the prompt on the native path; `decode`: the steps
        // after it on the engine (from candle's state when it prefilled).
        let mut run = |prefill: bool,
                       decode: bool,
                       with_image: bool|
         -> Result<(Vec<Vec<f32>>, f64)> {
            model.clear_kv_cache()?;
            model.set_native_prefill(prefill.then_some(chunk));
            model.set_native_prefill_images(prefill);
            model.set_native_decode(decode);
            device.synchronize()?;
            let started = std::time::Instant::now();
            let last = if with_image {
                model.prefill_with_images_chunked(&prompt, 0, &[pixels.clone()], image_id, chunk)?
            } else {
                let mut last = None;
                for start in (0..prompt.len()).step_by(chunk) {
                    let end = (start + chunk).min(prompt.len());
                    let ids = Tensor::new(&prompt[start..end], device)?.unsqueeze(0)?;
                    last = Some(model.forward(&ids, start)?);
                }
                last.context("an empty prompt")?
            };
            device.synchronize()?;
            let ms = started.elapsed().as_secs_f64() * 1e3;
            let mut out = vec![last.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?];
            for (k, &token) in follow.iter().enumerate() {
                let ids = Tensor::new(&[[token]], device)?;
                out.push(
                    model
                        .forward(&ids, prompt.len() + k)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()?,
                );
            }
            Ok((out, ms))
        };
        if std::env::var_os("PROBE_IMAGE_SPLIT").is_some() {
            // Candle's image prefill, then the engine's decode (the path
            // without the native image prefill): what the engine's decode
            // after an image adds on its own.
            let (want, _) = run(false, false, true)?;
            let (got, _) = run(false, true, true)?;
            let (mean, worst, agree) = compare(&want[1..], &got[1..]);
            println!(
                "candle image prefill, engine decode: {decode} decode steps mean KL {mean:.4e}, \
                 worst {worst:.4e}, top-1 {agree}/{decode}"
            );
        }
        for with_image in [true, false] {
            let (want, candle_ms) = run(false, false, with_image)?;
            let (got, native_ms) = run(true, true, with_image)?;
            let (prefill_kl, _, _) = compare(&want[..1], &got[..1]);
            if with_image {
                println!("  candle answers: {}", top(&want[0]));
                println!("  native answers: {}", top(&got[0]));
            }
            let (mean, worst, agree) = compare(&want, &got);
            println!(
                "{}: prefill KL {prefill_kl:.4e} (candle {candle_ms:.0} ms, native {native_ms:.0} ms); \
                 with {decode} decode steps mean KL {mean:.4e}, worst {worst:.4e}, top-1 {agree}/{}",
                if with_image {
                    "image prompt"
                } else {
                    "same ids as text"
                },
                want.len()
            );
        }
    }
    Ok(())
}
