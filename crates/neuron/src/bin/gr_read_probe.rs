//! Checks the decode hyper-connection read's fused q8_1 output against
//! the separate quantization it replaces.
//!
//! ```sh
//! neuron-gr-read-probe [CASES]
//! ```
//!
//! For each kernel set (Flash-Next, Qwen4-35B-A3B), on random Q8_0
//! projections and residual rows, `neuron_gr_read_q8` is run twice:
//!
//! - without a q8_1 destination, followed by `neuron_strata_quantize_q8_1`
//!   of its `mixed`;
//! - with one, so the read writes the q8_1 blocks itself.
//!
//! `mixed` and the inject logits must be bit for bit the same, and the
//! second read must report that it wrote the blocks. The read quantizes
//! as Strata's fast-math quantizer does (`div.full.f32`, within 2 ulp),
//! the separate kernel with an IEEE division. So the q8_1 blocks must be
//! the same but for what that division can move: a scale one f16 ulp
//! off, and codes one apart where `x / d` lies a few ulp from a rounding
//! tie. Sums always agree. Where the blocks agree, a projection launched
//! straight after each read must too. The
//! cases run back to back on one counter buffer, so a counter the kernels
//! failed to reset shows up as a later case's mismatch. Exits non-zero on
//! the first difference.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr};
use half::{bf16, f16};

use neuron::cuda::strata::{self as ffi, Geometry};

const Q8_0_VALUES: usize = 32;
const Q8_1_BYTES: usize = 36;
const GGML_Q8_0: i32 = 8;
const CONSUMER_ROWS: usize = 512;

fn addr<T>(stream: &Arc<CudaStream>, s: &CudaSlice<T>) -> u64 {
    s.device_ptr(stream).0
}

fn filled<T: DeviceRepr + Copy>(stream: &Arc<CudaStream>, n: usize, v: T) -> Result<CudaSlice<T>> {
    Ok(stream.clone_htod(&vec![v; n])?)
}

/// `rows` rows of `n` random Q8_0 values, scales around `scale`.
fn q8_0(next: &mut impl FnMut() -> u64, rows: usize, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * n / Q8_0_VALUES * 34);
    for _ in 0..rows * n / Q8_0_VALUES {
        let d = scale * (0.5 + (next() % 1000) as f32 / 1000.0);
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend((0..Q8_0_VALUES).map(|_| (next() % 255) as u8 ^ 0x80));
    }
    out
}

/// Ordinary values with exact zeros and negative zeros mixed in.
fn values(next: &mut impl FnMut() -> u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| match next() % 64 {
            0 => 0.0,
            1 => -0.0,
            _ => ((next() % (1 << 20)) as f32 / (1 << 19) as f32 - 1.0) * scale,
        })
        .collect()
}

fn main() -> Result<()> {
    let cases: usize = std::env::args()
        .nth(1)
        .map(|c| c.parse())
        .transpose()
        .context("CASES is a count")?
        .unwrap_or(100);
    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let raw = stream.cu_stream() as *mut c_void;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (name, geometry) in [
        ("Flash-Next", Geometry::FlashNext),
        ("Qwen4-35B-A3B", Geometry::Q4Lite),
    ] {
        let _scope = ffi::enter(geometry);
        let dims = geometry.dims();
        let (n_embd, hc, hc_lr) = (dims.hidden, dims.hc, dims.hc_lr);
        let wide = hc * n_embd;
        // SAFETY: a pure function of its arguments.
        let ws_bytes =
            unsafe { ffi::neuron_gr_workspace_bytes(n_embd as i64, hc as i64, hc_lr as i64) };
        let ws_a = filled(&stream, ws_bytes, 0u8)?;
        let ws_b = filled(&stream, ws_bytes, 0u8)?;
        let cnt = filled(&stream, n_embd / 32, 0u32)?;
        let q8_bytes = n_embd / 32 * Q8_1_BYTES;
        let (mut fused, mut ties) = (0usize, 0usize);
        for case in 0..cases {
            let down = stream.clone_htod(&q8_0(&mut next, hc_lr, wide, 0.002))?;
            let up = stream.clone_htod(&q8_0(&mut next, wide, hc_lr, 0.02))?;
            let inject = stream.clone_htod(&q8_0(&mut next, hc, wide, 0.002))?;
            // The BF16 inject rows the Q8_0 ones replace: not read.
            let inject16 = filled(&stream, hc * wide, bf16::from_f32(0.0).to_bits())?;
            let norm: Vec<f32> = values(&mut next, wide, 0.5)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let norm = stream.clone_htod(&norm)?;
            let scale = if case % 4 == 0 { 60.0 } else { 3.0 };
            let residual = stream.clone_htod(&values(&mut next, wide, scale))?;
            let (mixed_a, mixed_b) = (
                filled(&stream, n_embd, -7.5f32)?,
                filled(&stream, n_embd, -7.5f32)?,
            );
            let (inj_a, inj_b) = (filled(&stream, hc, -7.5f32)?, filled(&stream, hc, -7.5f32)?);
            let (q8_a, q8_b) = (
                filled(&stream, q8_bytes, 0xa5u8)?,
                filled(&stream, q8_bytes, 0xa5u8)?,
            );
            let (mut wrote_a, mut wrote_b) = (-1i32, -1i32);
            // A consumer launched straight after each read, as the
            // engine's projections are: a 512-row Q8_0 mmvq of the image.
            let proj = stream.clone_htod(&q8_0(&mut next, CONSUMER_ROWS, n_embd, 0.01))?;
            let (y_a, y_b) = (
                filled(&stream, CONSUMER_ROWS, -7.5f32)?,
                filled(&stream, CONSUMER_ROWS, -7.5f32)?,
            );
            // SAFETY: every pointer is a live device buffer of the size
            // its kernel reads or writes for this geometry, all on the one
            // stream, synchronized before anything is read back.
            unsafe {
                let read = |ws: u64, mixed: u64, inj: u64, q8: u64, cnt: u64, wrote: &mut i32| {
                    ffi::neuron_gr_read_q8(
                        addr(&stream, &residual) as *const f32,
                        addr(&stream, &norm) as *const f32,
                        addr(&stream, &down) as *const c_void,
                        addr(&stream, &up) as *const c_void,
                        addr(&stream, &inject16) as *const u16,
                        addr(&stream, &inject) as *const c_void,
                        1e-6,
                        n_embd as i64,
                        hc as i64,
                        hc_lr as i64,
                        ws as *mut c_void,
                        mixed as *mut f32,
                        inj as *mut f32,
                        q8 as *mut c_void,
                        cnt as *mut u32,
                        wrote,
                        raw,
                    )
                };
                let s = read(
                    addr(&stream, &ws_a),
                    addr(&stream, &mixed_a),
                    addr(&stream, &inj_a),
                    0,
                    0,
                    &mut wrote_a,
                );
                if s != 0 {
                    bail!("the read failed with status {s}");
                }
                ffi::neuron_strata_quantize_q8_1(
                    addr(&stream, &mixed_a) as *const f32,
                    1,
                    n_embd as i64,
                    addr(&stream, &q8_a) as *mut c_void,
                    raw,
                );
                ffi::neuron_strata_mmvq(
                    GGML_Q8_0,
                    addr(&stream, &proj) as *const c_void,
                    addr(&stream, &q8_a) as *const c_void,
                    addr(&stream, &y_a) as *mut f32,
                    n_embd as i32,
                    CONSUMER_ROWS as i32,
                    1,
                    raw,
                );
                let s = read(
                    addr(&stream, &ws_b),
                    addr(&stream, &mixed_b),
                    addr(&stream, &inj_b),
                    addr(&stream, &q8_b),
                    addr(&stream, &cnt),
                    &mut wrote_b,
                );
                if s != 0 {
                    bail!("the fused read failed with status {s}");
                }
                ffi::neuron_strata_mmvq(
                    GGML_Q8_0,
                    addr(&stream, &proj) as *const c_void,
                    addr(&stream, &q8_b) as *const c_void,
                    addr(&stream, &y_b) as *mut f32,
                    n_embd as i32,
                    CONSUMER_ROWS as i32,
                    1,
                    raw,
                );
            }
            stream.synchronize()?;
            if wrote_a != 0 {
                bail!("{name} case {case}: a read with no q8_1 destination reported writing one");
            }
            fused += (wrote_b == 1) as usize;
            let bits = |s: &CudaSlice<f32>| -> Result<Vec<u32>> {
                Ok(stream
                    .clone_dtoh(s)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            if bits(&mixed_a)? != bits(&mixed_b)? {
                bail!("{name} case {case}: mixed differs when the read writes q8_1");
            }
            if bits(&inj_a)? != bits(&inj_b)? {
                bail!("{name} case {case}: the inject logits differ");
            }
            if wrote_b == 1 {
                let (a, b) = (stream.clone_dtoh(&q8_a)?, stream.clone_dtoh(&q8_b)?);
                let m = stream.clone_dtoh(&mixed_a)?;
                for block in 0..n_embd / 32 {
                    let at = block * Q8_1_BYTES;
                    let (ra, rb) = (&a[at..at + Q8_1_BYTES], &b[at..at + Q8_1_BYTES]);
                    if ra == rb {
                        continue;
                    }
                    let half = |r: &[u8], k: usize| u16::from_le_bytes([r[k], r[k + 1]]);
                    let ulps = (half(ra, 0) as i32 - half(rb, 0) as i32).abs();
                    if ulps > 1 || half(ra, 2) != half(rb, 2) {
                        bail!(
                            "{name} case {case}: block {block}'s scale is {ulps} f16 ulp off, or its sum differs"
                        );
                    }
                    let x = &m[block * 32..block * 32 + 32];
                    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
                    for (j, (&qa, &qb)) in ra[4..].iter().zip(&rb[4..]).enumerate() {
                        if qa == qb {
                            continue;
                        }
                        // A code one off, at a quotient a few ulp from a tie:
                        // the scale and the quotient each within 2 ulp.
                        let r = x[j] / (amax / 127.0);
                        let (qa, qb) = (qa as i8 as f32, qb as i8 as f32);
                        if (qa - qb).abs() != 1.0
                            || (r - qb).abs() > 0.5 + 8.0 * f32::EPSILON * r.abs()
                        {
                            bail!(
                                "{name} case {case}: block {block} code {j} is {qb}, the separate quantization's {qa}, at x / d = {r:e}"
                            );
                        }
                        ties += 1;
                    }
                }
                if a != b {
                    continue;
                }
            }
            if wrote_b == 1 && bits(&y_a)? != bits(&y_b)? {
                bail!("{name} case {case}: a projection of the fused image differs");
            }
        }
        if fused == 0 {
            bail!("{name}: the read never wrote the q8_1 blocks itself");
        }
        println!(
            "{name}: {cases} cases ({fused} fused): mixed and inject bitwise equal, the q8_1 blocks too but for {ties} codes one off at a rounding tie"
        );
    }
    Ok(())
}
