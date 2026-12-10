//! Checks the one-launch decode routing against the three launches it
//! replaces.
//!
//! ```sh
//! neuron-route-plan-probe [CASES]
//! ```
//!
//! For one token, `neuron_strata_route_plan_one` must write exactly what
//! the router top-k (`neuron_router_topk`), the group planner
//! (`neuron_strata_route_groups`) and the usage copy
//! (`neuron_strata_copy_words`) write between them: the ids and weights
//! bit for bit, and every array of the plan. Both shapes the native
//! router has (512 experts top 10, 256 top 8) are covered, with logits
//! that make ties common (small multiples of a quarter), NaN, infinities
//! and large magnitudes, and expert tables that mix resident experts,
//! misses (an entry equal to the host copy's) and experts computed on
//! another card (the skip sentinel). Every output buffer starts as the
//! same garbage on both sides, so a write one side makes and the other
//! does not is a mismatch too. Exits non-zero on the first mismatch.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr};

use neuron::cuda::strata as ffi;

const SKIP: u64 = 0xFFFF_FFFF_FFFF_FFFE;
const ARENA: u64 = 0x7000_0000_0000;
const BLOB: u64 = 3 << 20;

/// One side's output buffers, filled with the same garbage.
struct Plan {
    ids: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    grp_ptr: CudaSlice<u64>,
    grp_start: CudaSlice<i32>,
    n_groups: CudaSlice<i32>,
    ent_dst: CudaSlice<i32>,
    ent_tok: CudaSlice<i32>,
    w_out: CudaSlice<f32>,
    miss_src: CudaSlice<u64>,
    n_miss: CudaSlice<i32>,
    owner: CudaSlice<i32>,
    usage: CudaSlice<u32>,
}

fn garbage<T: DeviceRepr + Copy>(stream: &Arc<CudaStream>, n: usize, v: T) -> Result<CudaSlice<T>> {
    Ok(stream.clone_htod(&vec![v; n])?)
}

impl Plan {
    fn new(stream: &Arc<CudaStream>, k: usize) -> Result<Self> {
        Ok(Self {
            ids: garbage(stream, k, -7)?,
            weights: garbage(stream, k, f32::from_bits(0x7fa0_0001))?,
            grp_ptr: garbage(stream, k, 0xDEAD_BEEF_u64)?,
            grp_start: garbage(stream, k + 1, -7)?,
            n_groups: garbage(stream, 1, -7)?,
            ent_dst: garbage(stream, k, -7)?,
            ent_tok: garbage(stream, k, -7)?,
            w_out: garbage(stream, k, f32::from_bits(0x7fa0_0001))?,
            miss_src: garbage(stream, k, 0xDEAD_BEEF_u64)?,
            n_miss: garbage(stream, 1, -7)?,
            owner: garbage(stream, k, -7)?,
            usage: garbage(stream, k, 0xDEAD_u32)?,
        })
    }

    /// Every buffer as raw words, for an exact comparison.
    fn read(&self, stream: &Arc<CudaStream>) -> Result<Vec<(&'static str, Vec<u64>)>> {
        fn words<T: DeviceRepr + Copy + Into<u64>>(
            stream: &Arc<CudaStream>,
            s: &CudaSlice<T>,
        ) -> Result<Vec<u64>> {
            Ok(stream.clone_dtoh(s)?.into_iter().map(Into::into).collect())
        }
        let i32s = |s: &CudaSlice<i32>| -> Result<Vec<u64>> {
            Ok(stream
                .clone_dtoh(s)?
                .into_iter()
                .map(|v| v as u32 as u64)
                .collect())
        };
        let f32s = |s: &CudaSlice<f32>| -> Result<Vec<u64>> {
            Ok(stream
                .clone_dtoh(s)?
                .into_iter()
                .map(|v| v.to_bits() as u64)
                .collect())
        };
        Ok(vec![
            ("ids", i32s(&self.ids)?),
            ("weights", f32s(&self.weights)?),
            ("grp_ptr", words(stream, &self.grp_ptr)?),
            ("grp_start", i32s(&self.grp_start)?),
            ("n_groups", i32s(&self.n_groups)?),
            ("ent_dst", i32s(&self.ent_dst)?),
            ("ent_tok", i32s(&self.ent_tok)?),
            ("w_out", f32s(&self.w_out)?),
            ("miss_src", words(stream, &self.miss_src)?),
            ("n_miss", i32s(&self.n_miss)?),
            ("owner", i32s(&self.owner)?),
            ("usage", words(stream, &self.usage)?),
        ])
    }
}

fn addr<T>(stream: &Arc<CudaStream>, s: &CudaSlice<T>) -> u64 {
    s.device_ptr(stream).0
}

fn main() -> Result<()> {
    let cases: usize = std::env::args()
        .nth(1)
        .map(|c| c.parse())
        .transpose()
        .context("CASES is a count")?
        .unwrap_or(4000);
    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let raw_stream = stream.cu_stream() as *mut c_void;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut misses, mut skipped, mut tied) = (0usize, 0usize, 0usize);
    for case in 0..cases {
        let (experts, k) = if case % 2 == 0 { (512, 10) } else { (256, 8) };
        let style = case % 6;
        let mut logits: Vec<f32> = (0..experts)
            .map(|_| {
                let r = next();
                match style {
                    // Ties: a quarter grid over a narrow range.
                    0 | 1 => (r % 16) as f32 * 0.25 - 2.0,
                    // Large magnitudes, where the softmax underflows.
                    2 => (r % 2000) as f32 * 0.1 - 100.0,
                    _ => (r % (1 << 24)) as f32 / (1 << 20) as f32 - 8.0,
                }
            })
            .collect();
        // Specials in one case of three.
        if case % 3 == 0 {
            for _ in 0..1 + next() % 6 {
                let i = (next() % experts as u64) as usize;
                logits[i] = match next() % 4 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => -0.0,
                };
            }
        }
        if case % 97 == 0 {
            logits.iter_mut().for_each(|v| *v = f32::NAN);
        }
        let mut sorted: Vec<f32> = logits.iter().copied().filter(|v| !v.is_nan()).collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        tied += usize::from(sorted.len() > k && sorted[k - 1] == sorted[k]);

        // The layer's table: resident experts at distinct addresses, some
        // misses (equal to the host copy's entry), some on another card.
        let mut table = Vec::with_capacity(experts);
        let mut host = Vec::with_capacity(experts);
        let miss_rate = next() % 4; // 0: none .. 3: most
        let skip_rate = next() % 3; // 0: no peer
        for e in 0..experts as u64 {
            let resident = 0x1000_0000 + e * BLOB;
            let host_copy = 0x5000_0000_0000 + e * BLOB;
            let roll = next() % 8;
            let entry = if skip_rate > 0 && roll < skip_rate {
                SKIP
            } else if roll < skip_rate + 2 * miss_rate {
                host_copy
            } else {
                resident
            };
            table.push(entry);
            host.push(host_copy);
        }
        let use_host = case % 5 != 4;
        let use_owner = skip_rate > 0 || case % 4 == 0;
        let use_usage = case % 7 != 6;

        let d_logits = stream.clone_htod(&logits)?;
        let d_table = stream.clone_htod(&table)?;
        let d_host = stream.clone_htod(&host)?;
        let host_at = if use_host { addr(&stream, &d_host) } else { 0 };
        let a = Plan::new(&stream, k)?;
        let b = Plan::new(&stream, k)?;
        let owner = |p: &Plan| {
            if use_owner {
                addr(&stream, &p.owner)
            } else {
                0
            }
        };
        let usage = |p: &Plan| {
            if use_usage {
                addr(&stream, &p.usage)
            } else {
                0
            }
        };

        // SAFETY (both sides): every pointer is a live device buffer of the
        // size its kernel reads or writes, on the one stream, which is
        // synchronized before anything is read back.
        unsafe {
            let s = ffi::neuron_router_topk(
                addr(&stream, &d_logits) as *const f32,
                addr(&stream, &a.ids) as *mut i32,
                addr(&stream, &a.weights) as *mut f32,
                experts as i32,
                k as i32,
                raw_stream,
            );
            if s != 0 {
                bail!("router top-k failed with status {s}");
            }
            let s = ffi::neuron_strata_route_groups(
                addr(&stream, &a.ids) as *const u32,
                addr(&stream, &a.weights) as *const f32,
                1,
                k as i32,
                addr(&stream, &d_table) as *const u64,
                host_at as *const u64,
                ARENA,
                BLOB,
                experts as i32,
                SKIP,
                addr(&stream, &a.grp_ptr) as *mut u64,
                addr(&stream, &a.grp_start) as *mut i32,
                addr(&stream, &a.n_groups) as *mut i32,
                addr(&stream, &a.ent_dst) as *mut i32,
                addr(&stream, &a.ent_tok) as *mut i32,
                addr(&stream, &a.w_out) as *mut f32,
                addr(&stream, &a.miss_src) as *mut u64,
                addr(&stream, &a.n_miss) as *mut i32,
                owner(&a) as *mut i32,
                raw_stream,
            );
            if s != 0 {
                bail!("route groups failed with status {s}");
            }
            if use_usage {
                let s = ffi::neuron_strata_copy_words(
                    usage(&a) as *mut u32,
                    addr(&stream, &a.ids) as *const u32,
                    k as i32,
                    raw_stream,
                );
                if s != 0 {
                    bail!("usage copy failed with status {s}");
                }
            }
            let s = ffi::neuron_strata_route_plan_one(
                addr(&stream, &d_logits) as *const f32,
                experts as i32,
                k as i32,
                addr(&stream, &b.ids) as *mut i32,
                addr(&stream, &b.weights) as *mut f32,
                addr(&stream, &d_table) as *const u64,
                host_at as *const u64,
                ARENA,
                BLOB,
                SKIP,
                addr(&stream, &b.grp_ptr) as *mut u64,
                addr(&stream, &b.grp_start) as *mut i32,
                addr(&stream, &b.n_groups) as *mut i32,
                addr(&stream, &b.ent_dst) as *mut i32,
                addr(&stream, &b.ent_tok) as *mut i32,
                addr(&stream, &b.w_out) as *mut f32,
                addr(&stream, &b.miss_src) as *mut u64,
                addr(&stream, &b.n_miss) as *mut i32,
                owner(&b) as *mut i32,
                usage(&b) as *mut u32,
                raw_stream,
            );
            if s != 0 {
                bail!("route-and-plan failed with status {s}");
            }
        }
        stream.synchronize()?;
        let (ra, rb) = (a.read(&stream)?, b.read(&stream)?);
        for ((name, x), (_, y)) in ra.iter().zip(&rb) {
            if x != y {
                bail!(
                    "case {case} ({experts} experts top {k}, style {style}): {name} differs\n  three launches: {x:x?}\n  one launch:     {y:x?}"
                );
            }
        }
        let n_miss = ra[9].1[0] as u32 as i32;
        misses += usize::from(n_miss > 0);
        skipped += usize::from(ra[10].1.iter().any(|&o| o == 1));
    }
    println!(
        "{cases} cases identical ({tied} with a tie at the k-th pick, {misses} with misses, {skipped} with experts on another card)"
    );
    Ok(())
}
