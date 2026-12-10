//! A linear-attention (gated delta-net) layer's mixer half, native.
//!
//! One decode token: the attention hyper-connection reads the four
//! residual streams into the mixer's input, the gated delta-net runs on
//! it, and the hyper-connection writes the result back. The MoE half of
//! the layer is separate. Ten kernel launches, against ~180 candle ops:
//!
//! 1. `gr_read`: stream norm, down/up bottleneck, gated mean, injection.
//! 2. quantize the mixer input to q8_1 for the Q8_0 projections.
//! 3. `qkv = attn_qkv @ x` (mmvq).
//! 4. causal conv + SiLU over all channels, L2 norm of the q and k heads.
//! 5. alpha/beta projections (BF16) with their softplus/sigmoid gates.
//! 6. `z = attn_gate @ x` (mmvq).
//! 7. the delta-rule step and the gated RMS norm of its readout.
//! 8. quantize that readout; 9. `out = ssm_out @ y` (mmvq).
//! 10. `gr_write`: the output added back to every stream, gated.
//!
//! Everything is in the GGUF's own layout (value heads tiled by key
//! head) and the state in Strata's: recurrent `[row][head][col]` f32,
//! conv history `[channel][3]` f32.

use std::ffi::{CStr, c_void};

use anyhow::{Result, bail, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};

use super::branch::Branch;
use super::weights::{DeviceTensor, GGML_Q8_0, Gguf};
use crate::cuda::strata as ffi;

const Q8_1_BLOCK_VALUES: usize = 32;
const Q8_1_BLOCK_BYTES: usize = 36;
const STATE_SIZE: usize = 128;
const CONV_HISTORY: usize = 3;

/// Turns a kernel status into an error naming the step.
pub(crate) fn check(status: i32, what: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: returns a NUL-terminated string owned by the shim.
    let message = unsafe { CStr::from_ptr(ffi::neuron_engine_last_error()) }.to_string_lossy();
    bail!("{what} failed (status {status}): {message}")
}

/// Selects the kernel contracts Strata's decode uses. Idempotent.
pub fn configure() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: sets process-wide kernel selections before any launch.
    ONCE.call_once(|| unsafe { ffi::neuron_engine_configure() });
}

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// Shapes of the hyper-connection and the gated delta-net.
#[derive(Debug, Clone, Copy)]
pub struct GdnShapes {
    pub n_embd: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub eps: f32,
}

impl GdnShapes {
    /// q, k and v channels together: the conv's width.
    pub fn channels_total(&self) -> usize {
        self.channels()
    }

    pub(crate) fn qk(&self) -> usize {
        self.k_heads * STATE_SIZE
    }
    pub(crate) fn value(&self) -> usize {
        self.v_heads * STATE_SIZE
    }
    pub(crate) fn channels(&self) -> usize {
        2 * self.qk() + self.value()
    }
}

/// One layer's weights for the mixer half.
pub struct GdnWeights {
    pub(crate) hc_norm: DeviceTensor,
    pub(crate) hc_down: DeviceTensor,
    pub(crate) hc_up: DeviceTensor,
    pub(crate) hc_inject: DeviceTensor,
    /// The same rows as stored, Q8_0, for the decode read (the prompt
    /// path's GEMMs take `hc_inject`).
    pub(crate) hc_inject_q8: DeviceTensor,
    pub(crate) qkv: DeviceTensor,
    pub(crate) gate: DeviceTensor,
    pub(crate) out: DeviceTensor,
    pub(crate) alpha: DeviceTensor,
    pub(crate) beta: DeviceTensor,
    pub(crate) conv: DeviceTensor,
    pub(crate) norm: DeviceTensor,
    pub(crate) dt: DeviceTensor,
    pub(crate) ssm_a: DeviceTensor,
}

/// A hyper-connection's down and up projections, in the one form the
/// read takes for both: Q8_0, which the read takes directly and the
/// prompt path dequantizes per use (Strata's STRATA_HC_Q8). A projection
/// stored as Q8_0 is uploaded as is (Flash-Next stores both so); any
/// other is quantized at load (Qwen4-35B-A3B's up is Q6_K: as a BF16
/// pair its read cost ~1.7x the Q8 one per token on a 4090). BF16 for
/// both with NEURON_HC_Q8=0, for an A/B.
pub(crate) fn hc_projections(
    gguf: &Gguf,
    down: &str,
    up: &str,
) -> Result<(DeviceTensor, DeviceTensor)> {
    if std::env::var("NEURON_HC_Q8").as_deref() != Ok("0") {
        Ok((gguf.upload_q8_0(down)?, gguf.upload_q8_0(up)?))
    } else {
        Ok((gguf.upload_bf16(down)?, gguf.upload_bf16(up)?))
    }
}

/// A half's hyper-connection write, not yet made: its output `block_out`
/// (`n_embd` f32) and inject logits (`hc` f32), to be added back into the
/// residual. The next half's read makes it as it reads (Strata's
/// `apply`), so the residual is read once for both; [`PendingWrite::write`]
/// makes it where no read follows.
#[derive(Clone, Copy, Debug)]
pub struct PendingWrite {
    pub block_out: u64,
    pub inject: u64,
}

impl PendingWrite {
    /// `residual += gated(block_out)`, in place.
    ///
    /// # Safety
    /// `residual` is `hc * n_embd` f32 and the pending buffers still hold
    /// the half's output, all live device buffers; `stream` is the
    /// device's.
    pub unsafe fn write(&self, s: &GdnShapes, residual: u64, stream: *mut c_void) -> Result<()> {
        // SAFETY: as the caller guarantees; the write supports the exact
        // alias of its input and output.
        check(
            unsafe {
                ffi::neuron_gr_write(
                    residual as *const f32,
                    self.block_out as *const f32,
                    self.inject as *const f32,
                    s.n_embd as i64,
                    s.hc as i64,
                    s.hc_lr as i64,
                    residual as *mut f32,
                    stream,
                )
            },
            "gr_write",
        )
    }
}

/// The hyper-connection read of one residual row, on the kernel the
/// projections' form takes, after making `pending` (the previous half's
/// write) in place: the Q8 read folds it in, the BF16 one writes it
/// first. Then `mixed` as q8_1 blocks into `x_q8`. The
/// Q8 read writes them itself where its kernels can, as Strata's decode
/// does; the separate quantization runs otherwise. The read's quantizer
/// divides as Strata's fast-math one does (`div.full.f32`), so at a value
/// within a few ulp of a rounding tie its code can be one off the
/// separate (IEEE) quantization's; `neuron-gr-read-probe` pins that.
///
/// # Safety
/// `residual` is `hc * n_embd` f32, `workspace` holds
/// `neuron_gr_workspace_bytes`, `mixed` `n_embd` f32, `inject` `hc` f32,
/// `x_q8` room for `n_embd` values in q8_1 and `q8_cnt` `n_embd / 32`
/// zeroed u32 that nothing else uses at the same time, all live device
/// buffers; `stream` is the device's.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn hc_read(
    residual: u64,
    pending: Option<PendingWrite>,
    norm: &DeviceTensor,
    down: &DeviceTensor,
    up: &DeviceTensor,
    inject: &DeviceTensor,
    inject_q8: &DeviceTensor,
    s: &GdnShapes,
    workspace: u64,
    mixed: u64,
    inject_out: u64,
    x_q8: u64,
    q8_cnt: u64,
    stream: *mut c_void,
) -> Result<()> {
    let (n_embd, hc, hc_lr) = (s.n_embd as i64, s.hc as i64, s.hc_lr as i64);
    let mut written = 0i32;
    // SAFETY: as the caller guarantees; the weights are the checked
    // shapes, in the form each kernel reads.
    unsafe {
        if down.ggml_type == GGML_Q8_0 && up.ggml_type == GGML_Q8_0 {
            let (bo_prev, inj_prev) = pending.map_or((0, 0), |p| (p.block_out, p.inject));
            check(
                ffi::neuron_gr_read_q8(
                    residual as *const f32,
                    norm.address() as *const f32,
                    down.address() as *const c_void,
                    up.address() as *const c_void,
                    inject.address() as *const u16,
                    inject_q8.address() as *const c_void,
                    s.eps,
                    n_embd,
                    hc,
                    hc_lr,
                    workspace as *mut c_void,
                    mixed as *mut f32,
                    inject_out as *mut f32,
                    x_q8 as *mut c_void,
                    q8_cnt as *mut u32,
                    &mut written,
                    bo_prev as *const f32,
                    inj_prev as *const f32,
                    residual as *mut f32,
                    stream,
                ),
                "gr_read",
            )?;
        } else {
            if let Some(p) = pending {
                p.write(s, residual, stream)?;
            }
            check(
                ffi::neuron_gr_read(
                    residual as *const f32,
                    norm.address() as *const f32,
                    down.address() as *const u16,
                    up.address() as *const u16,
                    inject.address() as *const u16,
                    s.eps,
                    n_embd,
                    hc,
                    hc_lr,
                    workspace as *mut c_void,
                    mixed as *mut f32,
                    inject_out as *mut f32,
                    stream,
                ),
                "gr_read",
            )?;
        }
    }
    if written == 0 {
        quantize(mixed, s.n_embd, x_q8, stream);
    }
    Ok(())
}

fn row_bytes(ggml_type: u32, n: u64) -> usize {
    // SAFETY: a pure function of its arguments.
    unsafe { ffi::neuron_strata_row_bytes(ggml_type as i32, n as i64) }
}

impl GdnWeights {
    pub fn load(gguf: &Gguf, layer: usize, s: &GdnShapes) -> Result<Self> {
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
        let (hc_down, hc_up) = hc_projections(
            gguf,
            &name("hc_attn_down.weight"),
            &name("hc_attn_up.weight"),
        )?;
        let weights = Self {
            hc_norm: gguf.upload_f32(&name("hc_attn_norm.weight"))?,
            hc_down,
            hc_up,
            hc_inject: gguf.upload_bf16(&name("hc_attn_inject.weight"))?,
            hc_inject_q8: gguf.upload_q8_0(&name("hc_attn_inject.weight"))?,
            qkv: projection("attn_qkv.weight", s.n_embd, s.channels())?,
            gate: projection("attn_gate.weight", s.n_embd, s.value())?,
            out: projection("ssm_out.weight", s.value(), s.n_embd)?,
            alpha: gguf.upload_bf16(&name("ssm_alpha.weight"))?,
            beta: gguf.upload_bf16(&name("ssm_beta.weight"))?,
            conv: gguf.upload_f32(&name("ssm_conv1d.weight"))?,
            norm: gguf.upload_f32(&name("ssm_norm.weight"))?,
            dt: gguf.upload_f32(&name("ssm_dt.bias"))?,
            ssm_a: gguf.upload_f32(&name("ssm_a"))?,
        };
        for (t, want) in [
            (&weights.hc_norm, wide),
            (&weights.hc_down, s.hc_lr * wide),
            (&weights.hc_up, wide * s.hc_lr),
            (&weights.hc_inject, s.hc * wide),
            (&weights.alpha, s.v_heads * s.n_embd),
            (&weights.beta, s.v_heads * s.n_embd),
            (&weights.conv, s.channels() * (CONV_HISTORY + 1)),
            (&weights.norm, STATE_SIZE),
            (&weights.dt, s.v_heads),
            (&weights.ssm_a, s.v_heads),
        ] {
            ensure!(
                t.values() == want,
                "layer {layer}: a tensor has {} values, expected {want}",
                t.values()
            );
        }
        Ok(weights)
    }
}

/// A sequence's recurrent and conv state for one layer.
pub struct GdnState {
    pub recurrent: CudaSlice<f32>,
    pub conv: CudaSlice<f32>,
}

impl GdnState {
    /// Zeroes the state in place: a captured step keeps its addresses.
    pub fn clear(&mut self, device: &CudaDevice) -> Result<()> {
        let stream = device.cuda_stream();
        stream.memset_zeros(&mut self.recurrent)?;
        stream.memset_zeros(&mut self.conv)?;
        Ok(())
    }

    pub fn zeroed(device: &CudaDevice, s: &GdnShapes) -> Result<Self> {
        Ok(Self {
            recurrent: device.alloc_zeros::<f32>(STATE_SIZE * s.v_heads * STATE_SIZE)?,
            conv: device.alloc_zeros::<f32>(s.channels() * CONV_HISTORY)?,
        })
    }
}

/// Intermediate buffers, shared by every layer of a step.
pub struct GdnScratch {
    gr: CudaSlice<u8>,
    /// The hyper-connection read's q8_1 counters (see `gdn::hc_read`).
    q8_cnt: CudaSlice<u32>,
    mixed: CudaSlice<f32>,
    inject: CudaSlice<f32>,
    x_q8: CudaSlice<u8>,
    qkv: CudaSlice<f32>,
    h: CudaSlice<f32>,
    z: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    y: CudaSlice<f32>,
    y_q8: CudaSlice<u8>,
    out: CudaSlice<f32>,
}

impl GdnScratch {
    pub fn new(device: &CudaDevice, s: &GdnShapes) -> Result<Self> {
        // SAFETY: a pure function of its arguments.
        let gr_bytes =
            unsafe { ffi::neuron_gr_workspace_bytes(s.n_embd as i64, s.hc as i64, s.hc_lr as i64) };
        let q8 = |n: usize| n / Q8_1_BLOCK_VALUES * Q8_1_BLOCK_BYTES;
        Ok(Self {
            gr: device.alloc_zeros::<u8>(gr_bytes)?,
            q8_cnt: device.alloc_zeros::<u32>(s.n_embd / Q8_1_BLOCK_VALUES)?,
            mixed: device.alloc_zeros::<f32>(s.n_embd)?,
            inject: device.alloc_zeros::<f32>(s.hc)?,
            x_q8: device.alloc_zeros::<u8>(q8(s.n_embd))?,
            qkv: device.alloc_zeros::<f32>(s.channels())?,
            h: device.alloc_zeros::<f32>(s.channels())?,
            z: device.alloc_zeros::<f32>(s.value())?,
            gate: device.alloc_zeros::<f32>(s.v_heads)?,
            beta: device.alloc_zeros::<f32>(s.v_heads)?,
            y: device.alloc_zeros::<f32>(s.value())?,
            y_q8: device.alloc_zeros::<u8>(q8(s.value()))?,
            out: device.alloc_zeros::<f32>(s.n_embd)?,
        })
    }
}

/// `y = W x` for a quantized `W` and an f32 `x` already in q8_1.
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

/// The mixer half of one linear-attention layer, for one token: makes
/// `pending` in `residual` (`hc * n_embd` f32), reads it, and returns its
/// own write, `residual += gated(gdn(gr_read(residual)))`, for the next
/// half's read to make. Nothing allocates or waits, so this can be
/// captured.
pub fn forward(
    w: &GdnWeights,
    state: &mut GdnState,
    sc: &mut GdnScratch,
    s: &GdnShapes,
    pending: Option<PendingWrite>,
    residual: u64,
    branch: Option<&Branch>,
    stream: *mut c_void,
) -> Result<PendingWrite> {
    let qk = s.qk() as u64 * 4;
    // SAFETY (all calls below): every pointer is a live device buffer of
    // the size its kernel reads or writes, as allocated in `GdnScratch`,
    // `GdnState` and `GdnWeights`, and every launch is on `stream`.
    unsafe {
        hc_read(
            residual,
            pending,
            &w.hc_norm,
            &w.hc_down,
            &w.hc_up,
            &w.hc_inject,
            &w.hc_inject_q8,
            s,
            address(&sc.gr),
            address(&sc.mixed),
            address(&sc.inject),
            address(&sc.x_q8),
            address(&sc.q8_cnt),
            stream,
        )?;
        // The gate projection and alpha/beta read only the block input:
        // with a branch they run beside the qkv projection and the conv,
        // which is how upstream's decode orders them, and meet them at
        // the step.
        let side = match branch {
            Some(b) => b.fork(stream)?,
            None => stream,
        };
        check(
            ffi::neuron_gdn_ab(
                address(&sc.mixed) as *const f32,
                w.alpha.address() as *const u16,
                w.beta.address() as *const u16,
                w.dt.address() as *const f32,
                w.ssm_a.address() as *const f32,
                address(&sc.gate) as *mut f32,
                address(&sc.beta) as *mut f32,
                s.n_embd as i32,
                s.v_heads as i32,
                side,
            ),
            "gdn alpha/beta",
        )?;
        mmvq(&w.gate, address(&sc.x_q8), address(&sc.z), side);
        mmvq(&w.qkv, address(&sc.x_q8), address(&sc.qkv), stream);
        check(
            ffi::neuron_gdn_conv_l2(
                address(&state.conv) as *mut f32,
                address(&sc.qkv) as *const f32,
                w.conv.address() as *const f32,
                address(&sc.h) as *mut f32,
                s.channels() as i32,
                (2 * s.k_heads) as i32,
                s.eps,
                stream,
            ),
            "gdn conv + l2",
        )?;
        if let Some(b) = branch {
            b.join(stream)?;
        }
        let h = address(&sc.h);
        check(
            ffi::neuron_gdn_step_norm(
                address(&state.recurrent) as *mut f32,
                h as *const f32,
                (h + qk) as *const f32,
                (h + 2 * qk) as *const f32,
                address(&sc.gate) as *const f32,
                address(&sc.beta) as *const f32,
                address(&sc.z) as *const f32,
                w.norm.address() as *const f32,
                s.eps,
                address(&sc.y) as *mut f32,
                s.k_heads as i32,
                s.v_heads as i32,
                stream,
            ),
            "gdn step + norm",
        )?;
        quantize(address(&sc.y), s.value(), address(&sc.y_q8), stream);
        mmvq(&w.out, address(&sc.y_q8), address(&sc.out), stream);
    }
    Ok(PendingWrite {
        block_out: address(&sc.out),
        inject: address(&sc.inject),
    })
}

/// The shapes of a qwen4_exp config.
pub fn shapes(cfg: &super::super::config::TextConfig) -> Result<GdnShapes> {
    let s = GdnShapes {
        n_embd: cfg.hidden_size,
        hc: cfg.hc_count,
        hc_lr: cfg.hc_lowrank,
        k_heads: cfg.linear_num_key_heads,
        v_heads: cfg.linear_num_value_heads,
        eps: cfg.rms_norm_eps as f32,
    };
    ensure!(
        cfg.linear_key_head_dim == STATE_SIZE && cfg.linear_value_head_dim == STATE_SIZE,
        "the native gated delta-net is built for 128-wide heads"
    );
    ensure!(
        s.v_heads.is_multiple_of(s.k_heads),
        "value heads must be a multiple of key heads"
    );
    Ok(s)
}
