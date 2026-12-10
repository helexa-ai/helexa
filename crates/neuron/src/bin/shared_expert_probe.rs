//! Checks the decode MoE's fused launches against the ones they replace.
//!
//! ```sh
//! neuron-shared-expert-probe [CASES]
//! ```
//!
//! For each model shape (Flash-Next: 2560 wide, top 10 of 512;
//! Qwen4-35B-A3B: 2048 wide, top 8 of 256), on that shape's kernel set:
//!
//! - `neuron_bf16_gemv_aux1` must write the router logits and the shared
//!   expert's gate logit bit for bit as two `neuron_bf16_gemv` calls do.
//! - `neuron_moe_combine_gated` must write bit for bit what
//!   `neuron_scale_by_sigmoid` on the shared row followed by
//!   `neuron_moe_combine` writes, for gate logits that saturate the
//!   sigmoid as well as ordinary ones, and inputs with zeros and negative
//!   zeros.
//!
//! Every output starts as the same garbage on both sides. Exits non-zero
//! on the first mismatch.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr};
use half::bf16;

use neuron::cuda::strata::{self as ffi, Geometry};

struct Shape {
    name: &'static str,
    geometry: Geometry,
    n_embd: usize,
    experts: usize,
    k: usize,
}

const SHAPES: [Shape; 2] = [
    Shape {
        name: "Flash-Next",
        geometry: Geometry::FlashNext,
        n_embd: 2560,
        experts: 512,
        k: 10,
    },
    Shape {
        name: "Qwen4-35B-A3B",
        geometry: Geometry::Q4Lite,
        n_embd: 2048,
        experts: 256,
        k: 8,
    },
];

fn addr<T>(stream: &Arc<CudaStream>, s: &CudaSlice<T>) -> u64 {
    s.device_ptr(stream).0
}

fn status(s: i32, what: &str) -> Result<()> {
    if s != 0 {
        bail!("{what} failed with status {s}");
    }
    Ok(())
}

fn bits(stream: &Arc<CudaStream>, s: &CudaSlice<f32>) -> Result<Vec<u32>> {
    Ok(stream
        .clone_dtoh(s)?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

fn filled<T: DeviceRepr + Copy>(stream: &Arc<CudaStream>, n: usize, v: T) -> Result<CudaSlice<T>> {
    Ok(stream.clone_htod(&vec![v; n])?)
}

/// Mostly ordinary values, some exact zeros and negative zeros.
fn values(next: &mut impl FnMut() -> u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| match next() % 64 {
            0 => 0.0,
            1 => -0.0,
            _ => ((next() % (1 << 20)) as f32 / (1 << 19) as f32 - 1.0) * scale,
        })
        .collect()
}

fn bf16_bits(v: Vec<f32>) -> Vec<u16> {
    v.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect()
}

fn main() -> Result<()> {
    let cases: usize = std::env::args()
        .nth(1)
        .map(|c| c.parse())
        .transpose()
        .context("CASES is a count")?
        .unwrap_or(200);
    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let raw = stream.cu_stream() as *mut c_void;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for shape in &SHAPES {
        let _geometry = ffi::enter(shape.geometry);
        let (n_embd, experts, k) = (shape.n_embd, shape.experts, shape.k);
        for case in 0..cases {
            // The router and the shared expert's gate row, BF16.
            let router = bf16_bits(values(&mut next, experts * n_embd, 0.05));
            let gate_row = bf16_bits(values(&mut next, n_embd, 0.05));
            let x = values(&mut next, n_embd, if case % 4 == 0 { 40.0 } else { 2.0 });
            let d_router = stream.clone_htod(&router)?;
            let d_gate_row = stream.clone_htod(&gate_row)?;
            let d_x = stream.clone_htod(&x)?;
            let logits_a = filled(&stream, experts, -7.5f32)?;
            let scale_a = filled(&stream, 1, -7.5f32)?;
            let logits_b = filled(&stream, experts, -7.5f32)?;
            let scale_b = filled(&stream, 1, -7.5f32)?;
            // SAFETY (every call below): each pointer is a live device
            // buffer of the size its kernel reads or writes, all on the
            // one stream, synchronized before anything is read back.
            unsafe {
                let x = addr(&stream, &d_x) as *const f32;
                status(
                    ffi::neuron_bf16_gemv(
                        x,
                        addr(&stream, &d_router) as *const u16,
                        addr(&stream, &logits_a) as *mut f32,
                        n_embd as i64,
                        experts as i64,
                        raw,
                    ),
                    "router gemv",
                )?;
                status(
                    ffi::neuron_bf16_gemv(
                        x,
                        addr(&stream, &d_gate_row) as *const u16,
                        addr(&stream, &scale_a) as *mut f32,
                        n_embd as i64,
                        1,
                        raw,
                    ),
                    "shared gate gemv",
                )?;
                status(
                    ffi::neuron_bf16_gemv_aux1(
                        x,
                        addr(&stream, &d_router) as *const u16,
                        addr(&stream, &logits_b) as *mut f32,
                        n_embd as i64,
                        experts as i64,
                        addr(&stream, &d_gate_row) as *const u16,
                        addr(&stream, &scale_b) as *mut f32,
                        raw,
                    ),
                    "fused router gemv",
                )?;
            }
            if bits(&stream, &logits_a)? != bits(&stream, &logits_b)?
                || bits(&stream, &scale_a)? != bits(&stream, &scale_b)?
            {
                bail!("{} case {case}: the fused router gemv differs", shape.name);
            }

            // The combine, with a gate logit that sometimes saturates.
            let parts = values(&mut next, k * n_embd, 3.0);
            let weights = values(&mut next, k, 1.0);
            let shared = values(&mut next, n_embd, 3.0);
            let gate = [match case % 5 {
                0 => 90.0,
                1 => -90.0,
                _ => ((next() % 2000) as f32 - 1000.0) / 100.0,
            }];
            let d_parts = stream.clone_htod(&parts)?;
            let d_weights = stream.clone_htod(&weights)?;
            let d_gate = stream.clone_htod(&gate)?;
            let shared_a = stream.clone_htod(&shared)?;
            let shared_b = stream.clone_htod(&shared)?;
            let out_a = filled(&stream, n_embd, -7.5f32)?;
            let out_b = filled(&stream, n_embd, -7.5f32)?;
            // SAFETY: as above.
            unsafe {
                status(
                    ffi::neuron_scale_by_sigmoid(
                        addr(&stream, &shared_a) as *mut f32,
                        addr(&stream, &d_gate) as *const f32,
                        n_embd as i32,
                        raw,
                    ),
                    "scale by sigmoid",
                )?;
                status(
                    ffi::neuron_moe_combine(
                        addr(&stream, &d_parts) as *const f32,
                        addr(&stream, &d_weights) as *const f32,
                        addr(&stream, &shared_a) as *const f32,
                        addr(&stream, &out_a) as *mut f32,
                        n_embd as i64,
                        k as i64,
                        raw,
                    ),
                    "combine",
                )?;
                status(
                    ffi::neuron_moe_combine_gated(
                        addr(&stream, &d_parts) as *const f32,
                        addr(&stream, &d_weights) as *const f32,
                        addr(&stream, &shared_b) as *const f32,
                        addr(&stream, &d_gate) as *const f32,
                        addr(&stream, &out_b) as *mut f32,
                        n_embd as i64,
                        k as i64,
                        raw,
                    ),
                    "gated combine",
                )?;
            }
            if bits(&stream, &out_a)? != bits(&stream, &out_b)? {
                bail!("{} case {case}: the gated combine differs", shape.name);
            }
        }
        println!(
            "{}: {cases} cases, the fused router projection and the gated combine bitwise equal",
            shape.name
        );
    }
    Ok(())
}
