//! The start-up defaults of the vendored Strata kernels.
//!
//! The vendored kernels pick some of their variants from `STRATA_*`
//! environment variables, read once on first use. Strata's own start-up
//! sets a table of them per GPU architecture before any kernel runs: the
//! speed switches that were measured to win on that card and, apart from
//! the few marked otherwise, to give bit-for-bit the same output
//! (`nv_default_env` in its `core/nv_defaults.cpp`, v0.2.29). Without the
//! same table, neuron runs Strata's kernels in their slower fallback
//! variants. On an RTX 4090 that cost about 4% of decode speed on
//! Qwen4-35B-A3B, mostly from the decode attention chunk kernel.
//!
//! [`startup_env`] returns what to set: the architecture-independent
//! defaults, then the table for the host's cards. Only switches the
//! vendored sources read are listed. Strata's other entries steer its own
//! engine (side streams, fusions, CPU prefill share), which neuron
//! implements separately. A variable the operator has already set wins,
//! `0` included, so each entry stays available as an A/B switch.
//!
//! A host whose cards differ takes only the entries every card's table
//! agrees on, because the variables are process-wide and the kernels read
//! them once.

/// Prompt-kernel paths Strata's start-up turns on for every Linux CUDA
/// card (`gdn_default_env_cuda` in its `core/arch_defaults.cpp`).
/// - `STRATA_GDN_TC=1`: the GatedDeltaNet prompt recurrence in chunks,
///   its scan on the tensor cores (within 1e-4 of the per-token kernel).
/// - `STRATA_GDN_CONVL2=2`: the GDN conv, SiLU and q/k L2 norm in one
///   pass.
pub const COMMON: &[(&str, &str)] = &[("STRATA_GDN_TC", "1"), ("STRATA_GDN_CONVL2", "2")];

/// Strata's per-architecture table, cut to the switches the vendored
/// kernels read. Every Ampere and Ada entry, and every Volta one, is
/// bit-exact by Strata's measurement. A 12.x card's `STRATA_ATTN_DAILY`
/// default is built into the kernel selector, so it is not listed here.
pub fn for_arch(major: i32, minor: i32) -> &'static [(&'static str, &'static str)] {
    match (major, minor) {
        // Ampere consumer cards (RTX 30 series, A4000) and Ada (RTX 40
        // series, RTX 6000 Ada) share one set:
        // - ATTN_DAILY: the decode attention chunk kernel with the reduced
        //   score shuffle;
        // - QSA_ROWS: the sparse-attention block selection a row per warp;
        // - GR_UP75 and GU_SWIGLU: the grouped experts' up projection and
        //   SwiGLU fused into the gate/up kernel;
        // - EXP_MODE 8: the grouped experts' shared-memory launch layout;
        // - PF_FUSED_KQ: fused prompt kernels for K-quant experts.
        (8, 6) | (8, 9) => &[
            ("STRATA_ATTN_DAILY", "1"),
            ("STRATA_GR_UP75", "1"),
            ("STRATA_GU_SWIGLU", "1"),
            ("STRATA_QSA_ROWS", "1"),
            ("STRATA_EXP_MODE", "8"),
            ("STRATA_PF_FUSED_KQ", "1"),
        ],
        // RTX 50 series and RTX PRO Blackwell. Strata's table also sets
        // EXP_MODE 8 here; neuron's expert path measured 0.6-0.8% slower
        // decode with it on an RTX 5090 (Flash-Next, identical text), so
        // it is left out.
        (12, 0) => &[
            ("STRATA_PF_FUSED_KQ", "1"),
            ("STRATA_PREFILL_NVFP4", "w4a4"),
        ],
        // GB10 (DGX Spark). Its fused prompt paths round differently from
        // the ones they replace; Strata measured equal answers and ships
        // them on by default.
        (12, 1) => &[
            ("STRATA_PF_FUSED", "1"),
            ("STRATA_PF_FUSED_KQ", "1"),
            ("STRATA_PREFILL_NVFP4", "w4a4"),
        ],
        // Volta (V100, Titan V, Jetson Xavier).
        (7, 0) | (7, 2) => &[
            ("STRATA_SM70_TABLE", "1"),
            ("STRATA_TSUM", "1"),
            ("STRATA_SMALL_UNR", "3"),
            ("STRATA_GR_NORM_FAST", "1"),
            ("STRATA_GR_Q8_DOWN_MODE", "2"),
            ("STRATA_GR_Q8_UP_COLS", "16"),
            ("STRATA_GR_Q8_UP_MODE", "2"),
            ("STRATA_SCORES_HALVE", "1"),
            ("STRATA_SCORES_THREAD", "1"),
            ("STRATA_TOPK_SAMPLE", "1"),
        ],
        // Tesla P100.
        (6, 0) => &[("STRATA_GR_UP75", "1")],
        _ => &[],
    }
}

/// The entries every listed card's table sets to the same value, in the
/// first card's order. No cards, no entries.
pub fn shared(archs: &[(i32, i32)]) -> Vec<(&'static str, &'static str)> {
    let Some((&(major, minor), rest)) = archs.split_first() else {
        return Vec::new();
    };
    for_arch(major, minor)
        .iter()
        .copied()
        .filter(|entry| rest.iter().all(|&(a, b)| for_arch(a, b).contains(entry)))
        .collect()
}

/// What to set at start-up for cards of these compute capabilities:
/// [`COMMON`], then [`shared`].
pub fn startup_env(archs: &[(i32, i32)]) -> Vec<(&'static str, &'static str)> {
    let mut env = COMMON.to_vec();
    env.extend(shared(archs));
    env
}

/// The compute capability of every CUDA device the process can see.
/// Empty when the driver cannot be loaded or initialised (a CPU-only
/// host), so the table falls back to [`COMMON`] alone. Queries device
/// attributes only: no context is created.
#[cfg(feature = "strata-kernels")]
pub fn visible_archs() -> Vec<(i32, i32)> {
    use cudarc::driver::{result, sys::CUdevice_attribute};
    // A build that loads libcuda dynamically panics when the library is
    // missing; that host has no cards to tune for.
    std::panic::catch_unwind(|| {
        if result::init().is_err() {
            return Vec::new();
        }
        let count = result::device::get_count().unwrap_or(0);
        (0..count)
            .filter_map(|ordinal| {
                let dev = result::device::get(ordinal).ok()?;
                // SAFETY: `dev` came from `device::get`.
                let major = unsafe {
                    result::device::get_attribute(
                        dev,
                        CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    )
                }
                .ok()?;
                // SAFETY: as above.
                let minor = unsafe {
                    result::device::get_attribute(
                        dev,
                        CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    )
                }
                .ok()?;
                Some((major, minor))
            })
            .collect()
    })
    .unwrap_or_default()
}

/// Without the vendored kernels there is nothing to tune.
#[cfg(not(feature = "strata-kernels"))]
pub fn visible_archs() -> Vec<(i32, i32)> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_ada_card_takes_its_whole_table() {
        let env = startup_env(&[(8, 9)]);
        assert_eq!(&env[..COMMON.len()], COMMON);
        assert_eq!(&env[COMMON.len()..], for_arch(8, 9));
        assert!(env.contains(&("STRATA_ATTN_DAILY", "1")));
    }

    #[test]
    fn mixed_cards_take_only_what_every_table_agrees_on() {
        // Ampere and Ada agree on all of theirs.
        assert_eq!(shared(&[(8, 6), (8, 9)]), for_arch(8, 9));
        // Ada and Blackwell share PF_FUSED_KQ only.
        assert_eq!(
            shared(&[(8, 9), (12, 0)]),
            vec![("STRATA_PF_FUSED_KQ", "1")]
        );
        // The order is the first card's.
        assert_eq!(
            shared(&[(12, 1), (12, 0)]),
            vec![
                ("STRATA_PF_FUSED_KQ", "1"),
                ("STRATA_PREFILL_NVFP4", "w4a4")
            ]
        );
        // A card with no table empties the set.
        assert!(shared(&[(8, 9), (7, 5)]).is_empty());
    }

    #[test]
    fn unknown_or_absent_cards_keep_the_common_defaults_only() {
        assert_eq!(startup_env(&[]), COMMON);
        assert_eq!(startup_env(&[(6, 1)]), COMMON);
    }

    #[test]
    fn no_switch_is_listed_twice_for_one_card() {
        for arch in [(6, 0), (7, 0), (7, 2), (8, 6), (8, 9), (12, 0), (12, 1)] {
            let env = startup_env(&[arch]);
            let mut keys: Vec<_> = env.iter().map(|(k, _)| *k).collect();
            keys.sort_unstable();
            keys.dedup();
            assert_eq!(keys.len(), env.len(), "{arch:?}");
        }
    }
}
