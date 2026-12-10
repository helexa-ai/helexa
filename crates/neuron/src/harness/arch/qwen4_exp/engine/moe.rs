//! A decoder layer's MoE half, native.
//!
//! One decode token: the FFN hyper-connection reads the streams into the
//! block's input; the router picks ten experts on the device; the routed
//! experts run on the grouped kernel through the device-routed expert
//! path (#425), misses gathered into the arena; the shared expert runs
//! beside them, on a second stream when there is a [`Branch`]; the
//! weighted combination is written back to every stream through the
//! hyper-connection. Every layer, linear or full attention, has this
//! half.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, sys};

use super::gdn::{self, GdnShapes, check};
use super::weights::{DeviceTensor, Gguf};
use crate::cuda::strata as ffi;
use crate::harness::arch::qwen4_exp::native_experts::GgufExpertSource;

const Q8_1_BLOCK_VALUES: usize = 32;
const Q8_1_BLOCK_BYTES: usize = 36;

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// Routing and expert widths.
#[derive(Debug, Clone, Copy)]
pub struct MoeShapes {
    pub experts: usize,
    pub k: usize,
    pub n_ff: usize,
}

pub struct MoeWeights {
    pub(crate) hc_norm: DeviceTensor,
    pub(crate) hc_down: DeviceTensor,
    pub(crate) hc_up: DeviceTensor,
    pub(crate) hc_inject: DeviceTensor,
    pub(crate) router: DeviceTensor,
    pub(crate) shared_gate: DeviceTensor,
    pub(crate) shared_up: DeviceTensor,
    pub(crate) shared_down: DeviceTensor,
    pub(crate) shared_scale: DeviceTensor,
}

fn row_bytes(ggml_type: u32, n: u64) -> usize {
    // SAFETY: a pure function of its arguments.
    unsafe { ffi::neuron_strata_row_bytes(ggml_type as i32, n as i64) }
}

impl MoeWeights {
    pub fn load(gguf: &Gguf, layer: usize, s: &GdnShapes, m: &MoeShapes) -> Result<Self> {
        let name = |t: &str| format!("blk.{layer}.{t}");
        let projection = |t: &str, n_in: usize, n_out: usize| -> Result<DeviceTensor> {
            let w = gguf.upload_raw(&name(t), row_bytes)?;
            ensure!(
                w.dims == [n_in as u64, n_out as u64],
                "{} is {:?}, expected [{n_in}, {n_out}]",
                name(t),
                w.dims
            );
            // SAFETY: a pure function of its argument.
            ensure!(
                unsafe { ffi::neuron_strata_mmvq_supported(w.ggml_type as i32) } != 0,
                "{}: no mmvq for type {}",
                name(t),
                w.ggml_type
            );
            Ok(w)
        };
        let wide = s.hc * s.n_embd;
        let (hc_down, hc_up) =
            gdn::hc_projections(gguf, &name("hc_ffn_down.weight"), &name("hc_ffn_up.weight"))?;
        let w = Self {
            hc_norm: gguf.upload_f32(&name("hc_ffn_norm.weight"))?,
            hc_down,
            hc_up,
            hc_inject: gguf.upload_bf16(&name("hc_ffn_inject.weight"))?,
            router: gguf.upload_bf16(&name("ffn_gate_inp.weight"))?,
            shared_gate: projection("ffn_gate_shexp.weight", s.n_embd, m.n_ff)?,
            shared_up: projection("ffn_up_shexp.weight", s.n_embd, m.n_ff)?,
            shared_down: projection("ffn_down_shexp.weight", m.n_ff, s.n_embd)?,
            shared_scale: gguf.upload_bf16(&name("ffn_gate_inp_shexp.weight"))?,
        };
        for (t, want) in [
            (&w.hc_norm, wide),
            (&w.hc_down, s.hc_lr * wide),
            (&w.hc_up, wide * s.hc_lr),
            (&w.hc_inject, s.hc * wide),
            (&w.router, m.experts * s.n_embd),
            (&w.shared_scale, s.n_embd),
        ] {
            ensure!(
                t.values() == want,
                "layer {layer}: a tensor has {} values, expected {want}",
                t.values()
            );
        }
        Ok(w)
    }
}

pub struct MoeScratch {
    gr: CudaSlice<u8>,
    mixed: CudaSlice<f32>,
    inject: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    parts: CudaSlice<f32>,
    w_route: CudaSlice<f32>,
    x_q8: CudaSlice<u8>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    h: CudaSlice<f32>,
    h_q8: CudaSlice<u8>,
    shared: CudaSlice<f32>,
    scale: CudaSlice<f32>,
    out: CudaSlice<f32>,
}

impl MoeScratch {
    /// The experts the last step routed to, for inspection.
    pub fn routed(&self, device: &CudaDevice) -> Result<(Vec<i32>, Vec<f32>)> {
        Ok((
            device.clone_dtoh(&self.ids)?,
            device.clone_dtoh(&self.logits)?,
        ))
    }

    pub fn new(device: &CudaDevice, s: &GdnShapes, m: &MoeShapes) -> Result<Self> {
        // SAFETY: a pure function of its arguments.
        let gr_bytes =
            unsafe { ffi::neuron_gr_workspace_bytes(s.n_embd as i64, s.hc as i64, s.hc_lr as i64) };
        let q8 = |n: usize| n / Q8_1_BLOCK_VALUES * Q8_1_BLOCK_BYTES;
        Ok(Self {
            gr: device.alloc_zeros::<u8>(gr_bytes)?,
            mixed: device.alloc_zeros::<f32>(s.n_embd)?,
            inject: device.alloc_zeros::<f32>(s.hc)?,
            logits: device.alloc_zeros::<f32>(m.experts)?,
            ids: device.alloc_zeros::<i32>(m.k)?,
            weights: device.alloc_zeros::<f32>(m.k)?,
            parts: device.alloc_zeros::<f32>(m.k * s.n_embd)?,
            w_route: device.alloc_zeros::<f32>(m.k)?,
            x_q8: device.alloc_zeros::<u8>(q8(s.n_embd))?,
            gate: device.alloc_zeros::<f32>(m.n_ff)?,
            up: device.alloc_zeros::<f32>(m.n_ff)?,
            h: device.alloc_zeros::<f32>(m.n_ff)?,
            h_q8: device.alloc_zeros::<u8>(q8(m.n_ff))?,
            shared: device.alloc_zeros::<f32>(s.n_embd)?,
            scale: device.alloc_zeros::<f32>(1)?,
            out: device.alloc_zeros::<f32>(s.n_embd)?,
        })
    }
}

fn mmvq(w: &DeviceTensor, x_q8: u64, y: u64, stream: *mut c_void) {
    // SAFETY: `w` is `dims[1]` rows of `dims[0]`, `x_q8` holds `dims[0]`
    // values in q8_1 and `y` has room for `dims[1]` floats.
    unsafe {
        ffi::neuron_strata_mmvq(
            w.ggml_type as i32,
            w.address() as *const c_void,
            x_q8 as *const c_void,
            y as *mut f32,
            w.dims[0] as i32,
            w.dims[1] as i32,
            1,
            stream,
        )
    }
}

fn quantize(x: u64, n: usize, q8: u64, stream: *mut c_void) {
    // SAFETY: `x` holds `n` floats and `q8` room for their q8_1 blocks.
    unsafe {
        ffi::neuron_strata_quantize_q8_1(x as *const f32, 1, n as i64, q8 as *mut c_void, stream)
    }
}

/// The MoE half of layer `layer`, for one token:
/// `residual_out = residual + gated(moe(gr_read(residual)))`.
/// A second stream for the shared expert, which reads only the block
/// input: forked from the step's stream once that is read, joined back
/// before the combination. The shared expert's eight small launches then
/// overlap the router and the routed experts instead of following them,
/// and a decode step captured into a graph keeps the fork as two
/// branches. One per decoder: every layer forks and joins it in turn.
///
/// The stream and events are the driver's, not cudarc's, for the reason
/// the prefill ring's are (a second cudarc stream would make every
/// launch on the context wait on events from outside the capture).
pub struct Branch {
    side: sys::CUstream,
    fork: sys::CUevent,
    join: sys::CUevent,
}

fn driver_check(status: sys::CUresult, what: &str) -> Result<()> {
    ensure!(
        status == sys::CUresult::CUDA_SUCCESS,
        "{what} failed with CUDA status {status:?}"
    );
    Ok(())
}

impl Branch {
    /// A branch on `device`'s context, or `None` when
    /// `NEURON_MOE_BRANCH=0` asks for one stream (to compare against).
    pub fn new(device: &CudaDevice) -> Result<Option<Self>> {
        if std::env::var("NEURON_MOE_BRANCH").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        device.cuda_stream().context().bind_to_thread()?;
        let mut b = Self {
            side: std::ptr::null_mut(),
            fork: std::ptr::null_mut(),
            join: std::ptr::null_mut(),
        };
        // SAFETY: each call writes one new handle, owned by `b` and
        // destroyed in its `Drop`, which runs whatever fails below.
        unsafe {
            driver_check(
                sys::cuStreamCreate(
                    &raw mut b.side,
                    sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                ),
                "shared expert stream",
            )?;
            for event in [&mut b.fork, &mut b.join] {
                driver_check(
                    sys::cuEventCreate(event, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32),
                    "shared expert event",
                )?;
            }
        }
        Ok(Some(b))
    }

    /// The side stream, once it has `main`'s work so far.
    fn fork(&self, main: *mut c_void) -> Result<*mut c_void> {
        // SAFETY: the handles are live; `main` is the step's stream.
        unsafe {
            driver_check(sys::cuEventRecord(self.fork, main.cast()), "fork record")?;
            driver_check(sys::cuStreamWaitEvent(self.side, self.fork, 0), "fork wait")?;
        }
        Ok(self.side.cast())
    }

    /// `main` continues once the side stream's work is done.
    fn join(&self, main: *mut c_void) -> Result<()> {
        // SAFETY: as in `fork`.
        unsafe {
            driver_check(sys::cuEventRecord(self.join, self.side), "join record")?;
            driver_check(
                sys::cuStreamWaitEvent(main.cast(), self.join, 0),
                "join wait",
            )
        }
    }
}

// SAFETY: driver handles, valid from any thread with the context
// current; a decoder drives its branch from one thread at a time.
unsafe impl Send for Branch {}
// SAFETY: as above.
unsafe impl Sync for Branch {}

impl Drop for Branch {
    fn drop(&mut self) {
        // SAFETY: the handles were created by `new` and are destroyed
        // once, the side stream drained first.
        unsafe {
            if !self.side.is_null() {
                let _ = sys::cuStreamSynchronize(self.side);
            }
            for event in [self.fork, self.join] {
                if !event.is_null() {
                    let _ = sys::cuEventDestroy_v2(event);
                }
            }
            if !self.side.is_null() {
                let _ = sys::cuStreamDestroy_v2(self.side);
            }
        }
    }
}

///
/// The experts come from `experts`, which must route on the device. It
/// does not adapt the expert tier; the caller does that between steps.
/// With `branch`, the shared expert runs on its side stream.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    w: &MoeWeights,
    experts: &GgufExpertSource,
    layer: usize,
    sc: &mut MoeScratch,
    s: &GdnShapes,
    m: &MoeShapes,
    residual: u64,
    residual_out: u64,
    stream: *mut c_void,
    branch: Option<&Branch>,
) -> Result<()> {
    let (n_embd, hc, hc_lr) = (s.n_embd as i64, s.hc as i64, s.hc_lr as i64);
    // SAFETY (all calls below): every pointer is a live device buffer of
    // the size its kernel reads or writes, as allocated in `MoeScratch`
    // and `MoeWeights`, and every launch is on `stream` or, for the
    // shared expert, on the branch forked from it and joined back before
    // its output is read.
    unsafe {
        check(
            gdn::hc_read(
                residual,
                &w.hc_norm,
                &w.hc_down,
                &w.hc_up,
                &w.hc_inject,
                s,
                address(&sc.gr),
                address(&sc.mixed),
                address(&sc.inject),
                stream,
            ),
            "ffn gr_read",
        )?;
    }
    // The shared expert: on the branch when there is one, so it runs
    // beside the router and the routed experts.
    let sh = match branch {
        Some(b) => b.fork(stream)?,
        None => stream,
    };
    quantize(address(&sc.mixed), s.n_embd, address(&sc.x_q8), sh);
    mmvq(&w.shared_gate, address(&sc.x_q8), address(&sc.gate), sh);
    mmvq(&w.shared_up, address(&sc.x_q8), address(&sc.up), sh);
    // SAFETY: as above.
    unsafe {
        check(
            ffi::neuron_swiglu(
                address(&sc.gate) as *const f32,
                address(&sc.up) as *const f32,
                address(&sc.h) as *mut f32,
                m.n_ff as i32,
                sh,
            ),
            "shared swiglu",
        )?;
    }
    quantize(address(&sc.h), m.n_ff, address(&sc.h_q8), sh);
    mmvq(&w.shared_down, address(&sc.h_q8), address(&sc.shared), sh);
    // SAFETY: as above.
    unsafe {
        check(
            ffi::neuron_bf16_gemv(
                address(&sc.mixed) as *const f32,
                w.shared_scale.address() as *const u16,
                address(&sc.scale) as *mut f32,
                n_embd,
                1,
                sh,
            ),
            "shared gate",
        )?;
        check(
            ffi::neuron_scale_by_sigmoid(
                address(&sc.shared) as *mut f32,
                address(&sc.scale) as *const f32,
                s.n_embd as i32,
                sh,
            ),
            "shared gate apply",
        )?;
    }
    // SAFETY: as above.
    unsafe {
        check(
            ffi::neuron_bf16_gemv(
                address(&sc.mixed) as *const f32,
                w.router.address() as *const u16,
                address(&sc.logits) as *mut f32,
                n_embd,
                m.experts as i64,
                stream,
            ),
            "router",
        )?;
        check(
            ffi::neuron_router_topk(
                address(&sc.logits) as *const f32,
                address(&sc.ids) as *mut i32,
                address(&sc.weights) as *mut f32,
                m.experts as i32,
                m.k as i32,
                stream,
            ),
            "router top-k",
        )?;
    }
    experts.launch_routed(
        layer,
        address(&sc.mixed),
        address(&sc.ids),
        address(&sc.weights),
        1,
        m.k,
        address(&sc.parts),
        address(&sc.w_route),
        stream,
    )?;
    experts.record_usage(layer, address(&sc.ids), m.k)?;
    if let Some(b) = branch {
        b.join(stream)?;
    }
    // SAFETY: as above.
    unsafe {
        check(
            ffi::neuron_moe_combine(
                address(&sc.parts) as *const f32,
                address(&sc.w_route) as *const f32,
                address(&sc.shared) as *const f32,
                address(&sc.out) as *mut f32,
                n_embd,
                m.k as i64,
                stream,
            ),
            "moe combine",
        )?;
        check(
            ffi::neuron_gr_write(
                residual as *const f32,
                address(&sc.out) as *const f32,
                address(&sc.inject) as *const f32,
                n_embd,
                hc,
                hc_lr,
                residual_out as *mut f32,
                stream,
            ),
            "ffn gr_write",
        )?;
    }
    Ok(())
}

/// The MoE shapes of a qwen4_exp config.
pub fn shapes(cfg: &super::super::config::TextConfig) -> Result<MoeShapes> {
    let m = MoeShapes {
        experts: cfg.num_experts,
        k: cfg.num_experts_per_tok,
        n_ff: cfg.moe_intermediate_size,
    };
    ensure!(
        matches!((m.experts, m.k), (512, 10) | (256, 8)),
        "the native router has kernels for 512 experts top 10 and 256 top 8, not {} top {}",
        m.experts,
        m.k
    );
    ensure!(
        cfg.shared_expert_intermediate_size == m.n_ff,
        "the shared expert is assumed as wide as a routed one"
    );
    Ok(m)
}
