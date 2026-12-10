//! Drawing the next token from a step's logits.
//!
//! [`Sampler`] is candle's `LogitsProcessor` with a faster path for the
//! two truncating modes most models ship as their defaults, `TopK` and
//! `TopKThenTopP` (Qwen's `top_k = 20, top_p = 0.95`). candle sorts an
//! index for the whole vocabulary and takes a full softmax through
//! tensors on every token; over a 248k vocabulary that measured 1.2 ms
//! a token on the host, while the device waited for the token to come
//! back. Here the `k` largest logits are kept in one pass, and the
//! softmax denominator is a second pass on an exp the compiler can
//! vectorize.
//!
//! The distribution is candle's, including its truncation order:
//! probabilities are normalized over the whole vocabulary, `k` are kept,
//! and top-p then cuts that set on those (not renormalized)
//! probabilities, sampling directly from the `k` when they already hold
//! less than `p`. A given seed draws different tokens than candle's,
//! since candle's partial sort leaves the `k` in an unspecified order;
//! the same seed always draws the same tokens here.
//!
//! `ArgMax` (greedy) is drawn here too, with candle's tie and NaN rules.
//! Logits that are already a contiguous f32 tensor on the host are read
//! in place, not copied.
//!
//! Every other mode, and inputs the fast path does not cover (a `k` of
//! zero or the whole vocabulary, a temperature that is not positive, a
//! NaN logit), go to candle unchanged.

use candle_core::{DType, Result, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use rand::SeedableRng;
use rand::distr::Distribution;
use rand::distr::weighted::WeightedIndex;

pub struct Sampler {
    sampling: Sampling,
    rng: rand::rngs::StdRng,
    /// For the modes this does not draw itself.
    candle: LogitsProcessor,
}

impl Sampler {
    pub fn from_sampling(seed: u64, sampling: Sampling) -> Self {
        Self {
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            candle: LogitsProcessor::from_sampling(seed, sampling.clone()),
            sampling,
        }
    }

    /// Whether every draw is the penalised logits' argmax: then the
    /// draw can be made wherever the logits are, with
    /// [`Penalties::program`], and consumes no randomness.
    pub fn is_greedy(&self) -> bool {
        matches!(self.sampling, Sampling::ArgMax)
    }

    /// The next token from `logits` (the vocabulary's, any float dtype).
    pub fn sample(&mut self, logits: &Tensor) -> Result<u32> {
        self.sample_penalised(logits, &[], &Penalties::NONE)
    }

    /// The next token from `logits` after the repetition, presence and
    /// frequency penalties of `penalties` over `history`, with the values
    /// candle's `apply_repeat_penalty` and neuron's sequence penalties
    /// give. The penalised logits are not built: the few values that
    /// change are kept beside the logits, which are read in place.
    pub fn sample_penalised(
        &mut self,
        logits: &Tensor,
        history: &[u32],
        penalties: &Penalties,
    ) -> Result<u32> {
        let mode = match self.sampling {
            Sampling::ArgMax => Fast::ArgMax,
            Sampling::TopK { k, temperature } => Fast::Nucleus(k, None, temperature),
            Sampling::TopKThenTopP { k, p, temperature } => {
                Fast::Nucleus(k, Some(p as f32), temperature)
            }
            _ => Fast::None,
        };
        let drawn = with_values(logits, |raw| {
            let swaps = penalties.swaps(raw, history);
            let view = View { raw, swaps: &swaps };
            let out = match mode {
                Fast::ArgMax => view.argmax().map(Draw::Token),
                Fast::Nucleus(k, p, temperature) if k > 0 && k < raw.len() && temperature > 0.0 => {
                    view.nucleus(k, p, temperature as f32).map(Draw::Weighted)
                }
                _ => None,
            };
            Some(out.unwrap_or_else(|| Draw::Candle(view.materialise())))
        })?;
        match drawn {
            Some(Draw::Token(id)) => Ok(id),
            Some(Draw::Weighted((ids, prs))) => {
                let pick = WeightedIndex::new(&prs)
                    .map_err(candle_core::Error::wrap)?
                    .sample(&mut self.rng);
                Ok(ids[pick] as u32)
            }
            Some(Draw::Candle(values)) => {
                let len = values.len();
                self.candle
                    .sample(&Tensor::from_vec(values, len, &candle_core::Device::Cpu)?)
            }
            None => self.candle.sample(logits),
        }
    }
}

/// What the configured mode lets this draw itself.
#[derive(Clone, Copy)]
enum Fast {
    ArgMax,
    Nucleus(usize, Option<f32>, f64),
    None,
}

enum Draw {
    Token(u32),
    Weighted((Vec<usize>, Vec<f32>)),
    /// For candle, on the penalised logits.
    Candle(Vec<f32>),
}

/// The penalties a draw applies over the tokens so far.
///
/// `presence` and `frequency` are OpenAI's: additive on logits,
/// `logit -= frequency * count + presence` for every token in the whole
/// sequence so far, not a trailing window; both zero is exactly a no-op.
/// `repeat` is multiplicative and windowed, as candle applies it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalties {
    /// candle's repetition penalty over the last `repeat_last_n` tokens:
    /// a positive logit divided by it, a negative one multiplied.
    pub repeat: f32,
    pub repeat_last_n: usize,
    /// Subtracted once from every token that has appeared at all.
    pub presence: f32,
    /// Subtracted once per appearance.
    pub frequency: f32,
}

impl Penalties {
    pub const NONE: Penalties = Penalties {
        repeat: 1.0,
        repeat_last_n: 0,
        presence: 0.0,
        frequency: 0.0,
    };

    /// `raw` with the penalties applied, as a copy.
    pub fn penalised(&self, raw: &[f32], history: &[u32]) -> Vec<f32> {
        View {
            raw,
            swaps: &self.swaps(raw, history),
        }
        .materialise()
    }

    /// The penalised values, sorted by index: the repetition penalty on
    /// the window's distinct tokens first, then the sequence penalties
    /// on what that left, the order and arithmetic of applying candle's
    /// `apply_repeat_penalty` and then the sequence penalties to a copy.
    fn swaps(&self, raw: &[f32], history: &[u32]) -> Vec<(usize, f32)> {
        self.program(history, raw.len())
            .iter()
            .map(|op| {
                let i = op.index as usize;
                (i, op.apply(raw[i], self.repeat))
            })
            .collect()
    }

    /// What the penalties do to which logits, sorted by index and each
    /// index once: which tokens the window's repetition penalty divides
    /// or multiplies, and what the sequence penalties then subtract.
    /// It depends only on the history, so it can be built where the
    /// history is and applied where the logits are.
    pub fn program(&self, history: &[u32], vocab: usize) -> Vec<PenaltyOp> {
        let mut ops: std::collections::BTreeMap<u32, PenaltyOp> = Default::default();
        if history.is_empty() {
            return Vec::new();
        }
        if (self.repeat - 1.0).abs() >= f32::EPSILON && self.repeat_last_n > 0 {
            let start = history.len().saturating_sub(self.repeat_last_n);
            for &t in &history[start..] {
                if (t as usize) < vocab {
                    ops.entry(t).or_insert(PenaltyOp {
                        index: t,
                        repeat: 1,
                        sub: 0.0,
                    });
                }
            }
        }
        if self.presence != 0.0 || self.frequency != 0.0 {
            let mut counts: std::collections::HashMap<u32, f32> = Default::default();
            for &t in history {
                *counts.entry(t).or_insert(0.0) += 1.0;
            }
            for (t, count) in counts {
                if (t as usize) < vocab {
                    ops.entry(t)
                        .or_insert(PenaltyOp {
                            index: t,
                            repeat: 0,
                            sub: 0.0,
                        })
                        .sub = self.frequency * count + self.presence;
                }
            }
        }
        ops.into_values().collect()
    }
}

/// A greedy draw to be made where the logits are: the penalty program
/// over the history and the repetition penalty it divides or multiplies
/// by. The token it gives is [`Sampler::sample_penalised`]'s for an
/// `ArgMax` sampler.
#[derive(Debug, Clone, PartialEq)]
pub struct GreedyPick {
    pub ops: Vec<PenaltyOp>,
    pub repeat: f32,
}

impl GreedyPick {
    /// The pick `penalties` make over `history`, for any vocabulary:
    /// whoever applies it skips the tokens past its own.
    pub fn new(penalties: &Penalties, history: &[u32]) -> Self {
        Self {
            ops: penalties.program(history, usize::MAX),
            repeat: penalties.repeat,
        }
    }
}

/// What a step gave: the token, when it could be drawn beside the
/// logits, or the logits to draw it from.
#[derive(Debug)]
pub enum Next<L> {
    Token(u32),
    Logits(L),
}

/// One logit's penalties, as [`Penalties::program`] lays them out: the
/// repetition penalty when `repeat` is 1, then `sub` subtracted. A `sub`
/// of zero leaves every value as it was, so it needs no flag. The layout
/// is a kernel argument's, three 4-byte fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PenaltyOp {
    pub index: u32,
    pub repeat: u32,
    pub sub: f32,
}

impl PenaltyOp {
    /// `x` penalised, with the arithmetic a device applying this op must
    /// repeat exactly (no fused multiply-add, IEEE division).
    pub fn apply(&self, x: f32, repeat: f32) -> f32 {
        let x = if self.repeat == 0 {
            x
        } else if x >= 0.0 {
            x / repeat
        } else {
            x * repeat
        };
        x - self.sub
    }
}

/// Logits with a few values replaced, read in index order as runs of
/// the original slice and the replacements between them.
struct View<'a> {
    raw: &'a [f32],
    /// Sorted by index, each index once and inside `raw`.
    swaps: &'a [(usize, f32)],
}

impl View<'_> {
    /// `f(start, run)` over the whole vocabulary in order.
    fn runs(&self, mut f: impl FnMut(usize, &[f32])) {
        let mut at = 0;
        for (i, x) in self.swaps {
            if *i > at {
                f(at, &self.raw[at..*i]);
            }
            f(*i, std::slice::from_ref(x));
            at = i + 1;
        }
        if at < self.raw.len() {
            f(at, &self.raw[at..]);
        }
    }

    fn get(&self, i: usize) -> f32 {
        match self.swaps.binary_search_by_key(&i, |&(j, _)| j) {
            Ok(s) => self.swaps[s].1,
            Err(_) => self.raw[i],
        }
    }

    fn materialise(&self) -> Vec<f32> {
        let mut values = self.raw.to_vec();
        for &(i, x) in self.swaps {
            values[i] = x;
        }
        values
    }

    /// candle's argmax, which keeps the first value that no later one
    /// exceeds: the first index of the largest value, NaNs skipped, or
    /// index 0 when the first value is NaN. `None` when empty.
    fn argmax(&self) -> Option<u32> {
        if self.raw.is_empty() {
            return None;
        }
        let mut best = self.get(0);
        if best.is_nan() {
            return Some(0);
        }
        let mut at = 0;
        self.runs(|start, run| {
            // Each run's first maximum, merged in order: a later run
            // takes over only by exceeding, as candle's scan would.
            if let Some((x, i)) = run_max(run)
                && x > best
            {
                best = x;
                at = start + i;
            }
        });
        Some(at as u32)
    }

    /// The tokens a draw is made from and their weights: the `k` largest
    /// of `logits / temperature` (largest first; the lower index first
    /// among equals), weighted by their probability over the whole
    /// vocabulary, and with top-p `p` applied to those weights as candle
    /// applies it. `None` when a logit is NaN.
    fn nucleus(
        &self,
        k: usize,
        p: Option<f32>,
        temperature: f32,
    ) -> Option<(Vec<usize>, Vec<f32>)> {
        let inv_t = 1.0 / temperature;
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
        let mut floor = f32::NEG_INFINITY;
        let mut nan = false;
        self.runs(|start, run| {
            for (j, &x) in run.iter().enumerate() {
                if x.is_nan() {
                    nan = true;
                    return;
                }
                if top.len() < k || x > floor {
                    let at = top.partition_point(|&(v, _)| v >= x);
                    top.insert(at, (x, start + j));
                    top.truncate(k);
                    if top.len() == k {
                        floor = top[k - 1].0;
                    }
                }
            }
        });
        if nan {
            return None;
        }
        let max = top[0].0 * inv_t;
        let mut z = 0f64;
        self.runs(|_, run| z += denominator(run, inv_t, max));
        let ids: Vec<usize> = top.iter().map(|&(_, i)| i).collect();
        let mut prs: Vec<f32> = top
            .iter()
            .map(|&(x, _)| ((x * inv_t - max) as f64).exp() / z)
            .map(|pr| pr as f32)
            .collect();
        if let Some(p) = p {
            let sum: f32 = prs.iter().sum();
            if p > 0.0 && p < sum {
                // candle's sample_topp over the k, already in descending order.
                let mut cumsum = 0.0;
                for pr in &mut prs {
                    if cumsum >= p {
                        *pr = 0.0;
                    } else {
                        cumsum += *pr;
                    }
                }
            }
        }
        Some((ids, prs))
    }
}

/// `f` over the logits as one f32 slice: in place when they are already
/// a contiguous f32 tensor on the host (the usual case, a decode step's
/// logits as the engine returns them), otherwise from a copy.
fn with_values<R>(logits: &Tensor, f: impl FnOnce(&[f32]) -> Option<R>) -> Result<Option<R>> {
    if logits.dtype() == DType::F32 {
        let (storage, layout) = logits.storage_and_layout();
        if let candle_core::Storage::Cpu(candle_core::CpuStorage::F32(all)) = &*storage
            && let Some((from, to)) = layout.contiguous_offsets()
        {
            return Ok(f(&all[from..to]));
        }
    }
    let values = logits
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(f(&values))
}

/// The largest non-NaN value of `values` and the first index holding it;
/// `None` when every value is NaN. A lane-wise max, then the first index
/// holding it, rather than one dependent compare per value.
fn run_max(values: &[f32]) -> Option<(f32, usize)> {
    const LANES: usize = 16;
    let mut lanes = [f32::NEG_INFINITY; LANES];
    let (blocks, tail) = values.as_chunks::<LANES>();
    for block in blocks {
        for (m, &x) in lanes.iter_mut().zip(block) {
            // A NaN compares false and is skipped.
            *m = if x > *m { x } else { *m };
        }
    }
    let mut max = f32::NEG_INFINITY;
    for &x in lanes.iter().chain(tail) {
        if x > max {
            max = x;
        }
    }
    values.iter().position(|&x| x == max).map(|i| (max, i))
}

/// The softmax denominator `sum(exp(x * inv_t - max))`. Lanes of
/// independent sums, so the loop vectorizes (one running sum would fix
/// the order of the additions), folded into f64 per block so 248k terms
/// add without loss.
fn denominator(logits: &[f32], inv_t: f32, max: f32) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present, which is all the copy is built for.
        return unsafe { denominator_avx2(logits, inv_t, max) };
    }
    denominator_lanes(logits, inv_t, max)
}

/// [`denominator_lanes`] built for AVX2: twice the lanes of the x86-64
/// baseline the binary targets, chosen at run time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn denominator_avx2(logits: &[f32], inv_t: f32, max: f32) -> f64 {
    denominator_lanes(logits, inv_t, max)
}

#[inline(always)]
fn denominator_lanes(logits: &[f32], inv_t: f32, max: f32) -> f64 {
    const LANES: usize = 16;
    let mut z = 0f64;
    for block in logits.chunks(4096) {
        let mut acc = [0f32; LANES];
        let (whole, tail) = block.as_chunks::<LANES>();
        for c in whole {
            for (a, &x) in acc.iter_mut().zip(c) {
                *a += exp_nonpositive(x * inv_t - max);
            }
        }
        for &x in tail {
            acc[0] += exp_nonpositive(x * inv_t - max);
        }
        z += acc.iter().map(|&a| a as f64).sum::<f64>();
    }
    z
}

/// `exp(x)` for `x <= 0`, as Cephes' `expf` computes it (within ~1 ulp
/// of the libm result), written without branches or calls so a loop of
/// it vectorizes. Below -87 it returns about 1.6e-38 instead of the
/// subnormals and zero: what each such term adds to a softmax
/// denominator of at least 1 is below f32's resolution either way.
#[inline(always)]
fn exp_nonpositive(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // Rounds to nearest (ties to even) while |v| < 2^22.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 0.0);
    let n = (x * LOG2E + ROUND) - ROUND;
    let r = x - n * LN2_HI - n * LN2_LO;
    let poly = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2)
        * r
        + 1.666_666_5e-1)
        * r
        + 0.5;
    let e = poly * r * r + r + 1.0;
    e * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn nucleus(
        values: &[f32],
        k: usize,
        p: Option<f32>,
        temperature: f32,
    ) -> Option<(Vec<usize>, Vec<f32>)> {
        View {
            raw: values,
            swaps: &[],
        }
        .nucleus(k, p, temperature)
    }

    /// The penalised logits the old path built: candle's repetition
    /// penalty on a copy, then the sequence penalties on another.
    fn penalised_copy(raw: &[f32], history: &[u32], pen: &Penalties) -> Vec<f32> {
        let t = Tensor::from_vec(raw.to_vec(), raw.len(), &Device::Cpu).unwrap();
        let t = if (pen.repeat - 1.0).abs() < f32::EPSILON
            || pen.repeat_last_n == 0
            || history.is_empty()
        {
            t
        } else {
            let start = history.len().saturating_sub(pen.repeat_last_n);
            candle_transformers::utils::apply_repeat_penalty(&t, pen.repeat, &history[start..])
                .unwrap()
        };
        let mut v = t.to_vec1::<f32>().unwrap();
        if (pen.presence != 0.0 || pen.frequency != 0.0) && !history.is_empty() {
            let mut counts: std::collections::HashMap<u32, f32> = Default::default();
            for &h in history {
                *counts.entry(h).or_insert(0.0) += 1.0;
            }
            for (h, c) in counts {
                if let Some(x) = v.get_mut(h as usize) {
                    *x -= pen.frequency * c + pen.presence;
                }
            }
        }
        v
    }

    /// Penalties applied as replacements give the logits a copy would,
    /// bit for bit, and so the same greedy token and the same nucleus.
    #[test]
    fn penalties_read_in_place_match_a_penalised_copy() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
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
                repeat: 1.3,
                repeat_last_n: 5,
                presence: 1.5,
                frequency: 0.25,
            },
            Penalties {
                repeat: 0.8,
                repeat_last_n: 1000,
                presence: -0.5,
                frequency: 0.0,
            },
        ];
        for case in 0..200 {
            let len = 40 + (next() % 300) as usize;
            let mut raw: Vec<f32> = (0..len)
                .map(|_| (next() % 20_000) as f32 / 1000.0 - 10.0)
                .collect();
            // The best raw logits are the history's, so penalties decide.
            let history: Vec<u32> = (0..(next() % 90) as usize)
                .map(|_| {
                    if next() % 3 == 0 {
                        (next() % len as u64) as u32
                    } else {
                        (next() % 8) as u32
                    }
                })
                .chain(std::iter::once(len as u32 + 3))
                .collect();
            for (i, x) in raw.iter_mut().take(8).enumerate() {
                *x = 9.0 + i as f32 * 0.1;
            }
            if case % 5 == 0 {
                raw[len / 2] = 9.7;
            }
            let pen = pens[case % pens.len()];
            let copy = penalised_copy(&raw, &history, &pen);
            let swaps = pen.swaps(&raw, &history);
            let view = View {
                raw: &raw,
                swaps: &swaps,
            };
            let materialised = view.materialise();
            assert_eq!(
                materialised.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                copy.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "case {case}"
            );
            let t = Tensor::from_vec(copy.clone(), len, &Device::Cpu).unwrap();
            let greedy = LogitsProcessor::from_sampling(0, Sampling::ArgMax)
                .sample(&t)
                .unwrap();
            assert_eq!(view.argmax(), Some(greedy), "case {case}");
            let t_raw = Tensor::from_vec(raw.clone(), len, &Device::Cpu).unwrap();
            let mut s = Sampler::from_sampling(0, Sampling::ArgMax);
            assert_eq!(
                s.sample_penalised(&t_raw, &history, &pen).unwrap(),
                greedy,
                "case {case}"
            );
            let (ids, prs) = view.nucleus(12, Some(0.9), 0.7).unwrap();
            let (want_ids, want_prs) = nucleus(&copy, 12, Some(0.9), 0.7).unwrap();
            assert_eq!(ids, want_ids, "case {case}");
            for (a, b) in prs.iter().zip(&want_prs) {
                assert!(
                    (a - b).abs() <= 1e-6 * b.max(1e-30),
                    "case {case}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn exp_matches_libm_over_its_range() {
        let mut worst: f32 = 0.0;
        for i in 0..=870_000 {
            let x = -(i as f32) * 1e-4;
            let want = x.exp();
            let got = exp_nonpositive(x);
            worst = worst.max(((got - want) / want).abs());
        }
        assert!(worst < 4e-7, "worst relative error {worst}");
        assert_eq!(exp_nonpositive(0.0), 1.0);
        assert!(exp_nonpositive(-1e4) > 0.0 && exp_nonpositive(-1e4) < 2e-38);
    }

    /// The kept tokens are the k largest, in order, with probabilities
    /// normalized over the whole vocabulary (to f32's rounding of
    /// `x / temperature`, as candle's own softmax).
    #[test]
    fn the_k_largest_are_kept_with_whole_vocabulary_probabilities() {
        let logits: Vec<f32> = (0..1000)
            .map(|i| ((i * 7919) % 1000) as f32 * 0.01)
            .collect();
        let (ids, prs) = nucleus(&logits, 5, None, 0.5).unwrap();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        assert_eq!(ids, order[..5]);
        let z: f64 = logits
            .iter()
            .map(|&x| ((x as f64 - 9.99) / 0.5).exp())
            .sum();
        for (&i, &pr) in ids.iter().zip(&prs) {
            let want = ((logits[i] as f64 - 9.99) / 0.5).exp() / z;
            assert!((pr as f64 - want).abs() < 1e-5 * want, "{pr} vs {want}");
        }
    }

    /// Top-p keeps the smallest prefix of the k reaching p and zeroes
    /// the rest; when the k hold less than p it leaves them all.
    #[test]
    fn top_p_cuts_the_k_as_candle_does() {
        // Probabilities about 0.5, 0.3, 0.15, 0.05 (and a tail of none).
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.15f32.ln(), 0.05f32.ln()];
        let (_, cut) = nucleus(&logits, 3, Some(0.7), 1.0).unwrap();
        assert!(cut[0] > 0.0 && cut[1] > 0.0 && cut[2] == 0.0, "{cut:?}");
        let (_, whole) = nucleus(&logits, 3, Some(0.99), 1.0).unwrap();
        assert!(whole.iter().all(|&pr| pr > 0.0), "{whole:?}");
    }

    /// Draws follow the nucleus: only its tokens, in about its weights,
    /// and the same tokens for the same seed.
    #[test]
    fn draws_follow_the_nucleus() {
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.15f32.ln(), 0.05f32.ln()];
        let t = Tensor::from_vec(logits.to_vec(), 4, &Device::Cpu).unwrap();
        let sampling = Sampling::TopKThenTopP {
            k: 3,
            p: 0.7,
            temperature: 1.0,
        };
        let mut s = Sampler::from_sampling(7, sampling.clone());
        let mut counts = [0usize; 4];
        let draws: Vec<u32> = (0..20_000).map(|_| s.sample(&t).unwrap()).collect();
        for &d in &draws {
            counts[d as usize] += 1;
        }
        assert_eq!(counts[2] + counts[3], 0, "{counts:?}");
        let share = counts[0] as f64 / 20_000.0;
        assert!((share - 0.625).abs() < 0.02, "{share}");
        let mut again = Sampler::from_sampling(7, sampling);
        assert!(draws.iter().all(|&d| d == again.sample(&t).unwrap()));
    }

    /// Greedy picks what candle's argmax picks, ties and NaNs included,
    /// for logits read in place and for ones that must be copied.
    #[test]
    fn greedy_is_candle_s_argmax() {
        let candle = |v: &[f32]| {
            let t = Tensor::from_vec(v.to_vec(), v.len(), &Device::Cpu).unwrap();
            LogitsProcessor::from_sampling(0, Sampling::ArgMax)
                .sample(&t)
                .unwrap()
        };
        let mut cases: Vec<Vec<f32>> = vec![
            vec![1.0],
            vec![f32::NAN, 5.0, 2.0],
            vec![1.0, f32::NAN, 5.0, f32::NAN],
            vec![-0.0, 0.0, -1.0],
            vec![0.0, -0.0, -1.0],
            vec![f32::NEG_INFINITY; 40],
            vec![f32::INFINITY, 1.0, f32::INFINITY],
        ];
        // Ties in different lanes and blocks, and in the tail, at lengths
        // around the lane width; the second of two equal maxima first in
        // its lane but later in the slice must lose.
        for len in [15usize, 16, 17, 31, 33, 100, 1000] {
            for (a, b) in [(3usize, 19usize), (17, 2), (0, len - 1), (len - 1, len - 2)] {
                if a >= len || b >= len {
                    continue;
                }
                let mut v: Vec<f32> = (0..len).map(|i| ((i * 7919) % 97) as f32 * 0.01).collect();
                v[a] = 9.0;
                v[b] = 9.0;
                cases.push(v.clone());
                v[(a + b) / 2] = f32::NAN;
                cases.push(v);
            }
        }
        let mut s = Sampler::from_sampling(0, Sampling::ArgMax);
        for v in &cases {
            let t = Tensor::from_vec(v.clone(), v.len(), &Device::Cpu).unwrap();
            assert_eq!(s.sample(&t).unwrap(), candle(v), "{v:?}");
        }
        // Not contiguous (every other column), and not f32: copied first.
        let wide = Tensor::from_vec(
            (0..64).map(|i| ((i * 37) % 23) as f32).collect::<Vec<_>>(),
            (32, 2),
            &Device::Cpu,
        )
        .unwrap();
        let column = wide.narrow(1, 0, 1).unwrap().squeeze(1).unwrap();
        assert!(!column.is_contiguous());
        let expect = candle(&column.to_vec1::<f32>().unwrap());
        assert_eq!(s.sample(&column).unwrap(), expect);
        let half = column.to_dtype(DType::BF16).unwrap();
        assert_eq!(
            s.sample(&half).unwrap(),
            LogitsProcessor::from_sampling(0, Sampling::ArgMax)
                .sample(&half)
                .unwrap()
        );
    }

    /// What the fast path does not cover is candle's.
    #[test]
    fn other_inputs_are_candle_s() {
        let t = Tensor::from_vec(vec![0.0f32, 3.0, 1.0], 3, &Device::Cpu).unwrap();
        let mut s = Sampler::from_sampling(1, Sampling::ArgMax);
        assert_eq!(s.sample(&t).unwrap(), 1);
        assert_eq!(nucleus(&[0.0, f32::NAN, 1.0], 2, None, 1.0), None);
        let mut s = Sampler::from_sampling(
            1,
            Sampling::TopK {
                k: 3,
                temperature: 1.0,
            },
        );
        // k == vocabulary: candle draws from all of it.
        assert!(s.sample(&t).unwrap() < 3);
    }
}
