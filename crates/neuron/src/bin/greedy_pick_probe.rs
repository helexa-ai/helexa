//! Checks the native engine's greedy pick against the host sampler.
//!
//! ```sh
//! neuron-greedy-pick-probe [CASES]
//! ```
//!
//! A greedy decode step on the native engine draws its token on the
//! device: the penalty program applied to the logits in place, then
//! their argmax. The token must be the one `Sampler` draws on the host
//! from the same logits, history and penalties, in every case its rules
//! cover: ties (the first maximum wins), NaN (never wins, except as the
//! first value, which is kept), infinities, signed zeros, negative
//! logits under the repetition penalty, and tokens past the vocabulary.
//! The logits are small multiples of a quarter so that ties, and ties
//! made by a penalty, are common. Exits non-zero on the first mismatch.

use std::ffi::c_void;

use anyhow::{Context, Result, bail, ensure};
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{Device, Tensor};
use candle_transformers::generation::Sampling;

use neuron::cuda::strata as ffi;
use neuron::harness::sampler::{GreedyPick, Penalties, PenaltyOp, Sampler};

struct Pinned(*mut c_void);

impl Pinned {
    fn new(bytes: usize) -> Result<Self> {
        // SAFETY: returns null or `bytes` of pinned host memory.
        let at = unsafe { ffi::neuron_strata_pinned_alloc(bytes) };
        ensure!(!at.is_null(), "cannot pin {bytes} bytes");
        Ok(Self(at))
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by `neuron_strata_pinned_alloc`, freed once.
        unsafe { ffi::neuron_strata_pinned_free(self.0) };
    }
}

/// Makes the pick an exact tie that only correct rounding resolves: a
/// penalised history token gets a full-mantissa value above every other,
/// and a lower token outside the history gets exactly the value the
/// host's penalties give it. The lower index must win; a device that
/// rounds any step differently (a reciprocal for the division, a fused
/// multiply-add) moves the penalised value by an ulp and picks the other.
fn plant_tie(raw: &mut [f32], history: &[u32], pen: &Penalties, next: &mut impl FnMut() -> u64) {
    let pick = GreedyPick::new(pen, history);
    let Some(op) = pick
        .ops
        .iter()
        .rev()
        .find(|op| op.index > 0 && (op.index as usize) < raw.len())
    else {
        return;
    };
    let a = op.index as usize;
    let Some(b) = (0..a)
        .rev()
        .find(|&b| !pick.ops.iter().any(|o| o.index as usize == b))
    else {
        return;
    };
    let frac = (next() % (1 << 23)) as f32 / (1u32 << 23) as f32;
    let x = if next() % 3 == 0 {
        -(0.5 + frac)
    } else {
        30.0 + 10.0 * frac
    };
    if x < 0.0 {
        // Negative maxima: everything else must sit below them.
        for v in raw.iter_mut() {
            if !v.is_nan() {
                *v = v.min(-100.0);
            }
        }
    }
    raw[a] = x;
    raw[b] = op.apply(x, pick.repeat);
}

fn main() -> Result<()> {
    let cases: usize = std::env::args()
        .nth(1)
        .map(|c| c.parse())
        .transpose()
        .context("CASES is a count")?
        .unwrap_or(2000);
    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let pens = [
        Penalties::NONE,
        Penalties {
            repeat: 1.1,
            repeat_last_n: 64,
            presence: 0.0,
            frequency: 0.0,
        },
        Penalties {
            repeat: 1.5,
            repeat_last_n: 7,
            presence: 0.5,
            frequency: 0.25,
        },
        Penalties {
            repeat: 0.75,
            repeat_last_n: 4096,
            presence: -0.25,
            frequency: 0.0,
        },
        Penalties {
            repeat: 1.0,
            repeat_last_n: 64,
            presence: 0.0,
            frequency: 0.5,
        },
    ];
    let out = Pinned::new(4)?;
    let mut picked_penalised = 0usize;
    for case in 0..cases {
        let vocab = match case % 50 {
            0 => 248_320,
            1 => 1,
            _ => 1 + (next() % 5000) as usize,
        };
        // Special values in one case of three: elsewhere they would
        // decide most picks before the penalties could.
        let special = case % 3 == 0;
        let mut raw: Vec<f32> = (0..vocab)
            .map(|_| match next() % 200 {
                0 if special => f32::NAN,
                1 if special => f32::INFINITY,
                2 if special => f32::NEG_INFINITY,
                3 if special => 0.0,
                4 if special => -0.0,
                _ => (next() % 64) as f32 / 4.0 - 8.0,
            })
            .collect();
        if case % 4 == 1 {
            // All negative: the repetition penalty multiplies.
            for x in raw.iter_mut() {
                *x -= 20.0;
            }
        }
        if case % 7 == 0 {
            raw[0] = f32::NAN;
        }
        if case % 11 == 0 {
            // Nothing but NaN and -inf after the first value.
            for x in raw.iter_mut().skip(1) {
                *x = if next() % 2 == 0 {
                    f32::NAN
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        // The history favours the largest logits, so penalties decide.
        let mut by_value: Vec<usize> = (0..vocab).filter(|&i| !raw[i].is_nan()).collect();
        by_value.sort_by(|&a, &b| raw[b].total_cmp(&raw[a]));
        let history: Vec<u32> = (0..(next() % 120) as usize)
            .map(|_| match next() % 4 {
                0 => (next() % vocab as u64) as u32,
                1 => vocab as u32 + (next() % 5) as u32,
                _ if !by_value.is_empty() => {
                    by_value[(next() % by_value.len().min(6) as u64) as usize] as u32
                }
                _ => 0,
            })
            .collect();
        let pen = pens[case % pens.len()];

        if case % 2 == 0 {
            plant_tie(&mut raw, &history, &pen, &mut next);
        }

        let want = Sampler::from_sampling(0, Sampling::ArgMax).sample_penalised(
            &Tensor::from_vec(raw.clone(), vocab, &Device::Cpu)?,
            &history,
            &pen,
        )?;

        let pick = GreedyPick::new(&pen, &history);
        let ops = Pinned::new(pick.ops.len().max(1) * std::mem::size_of::<PenaltyOp>())?;
        // SAFETY: the buffer holds `pick.ops`.
        unsafe { std::ptr::copy_nonoverlapping(pick.ops.as_ptr(), ops.0.cast(), pick.ops.len()) };
        let logits = stream.clone_htod(&raw)?;
        let (at, _guard) = logits.device_ptr(&stream);
        // SAFETY: `logits` holds `vocab` f32, `ops` the program and `out`
        // one i32; the stream is synchronized before any is touched.
        let status = unsafe {
            ffi::neuron_greedy_pick(
                at as *mut f32,
                vocab as i32,
                ops.0,
                pick.ops.len() as i32,
                pick.repeat,
                out.0.cast(),
                stream.cu_stream() as *mut c_void,
            )
        };
        ensure!(status == 0, "pick kernel failed with status {status}");
        stream.synchronize()?;
        // SAFETY: the kernel wrote one i32 there and has finished.
        let got = unsafe { std::ptr::read_volatile(out.0.cast::<i32>()) };
        let unpenalised = Sampler::from_sampling(0, Sampling::ArgMax).sample(&Tensor::from_vec(
            raw.clone(),
            vocab,
            &Device::Cpu,
        )?)?;
        if want != unpenalised {
            picked_penalised += 1;
        }
        if got < 0 || got as u32 != want {
            bail!(
                "case {case}: device picked {got}, host {want} (vocab {vocab}, {} ops, \
                 penalties {pen:?})",
                pick.ops.len()
            );
        }
    }
    println!(
        "{cases} cases: device and host picks agree ({picked_penalised} where the \
         penalties changed the token)"
    );
    Ok(())
}
