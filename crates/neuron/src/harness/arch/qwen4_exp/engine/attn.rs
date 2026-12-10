//! A full-attention layer's mixer half, native, for contexts within the
//! QSA budget.
//!
//! One decode token: the attention hyper-connection's read; the Q8_0
//! q (query and output gate interleaved per head), k and v projections;
//! RMS norm and rotary on q and k with the position read from device
//! memory; the K/V append into a cache allocated once; dense decode
//! attention over every cached position, with the per-head sigmoid
//! output gate; the Q8_0 output projection; the hyper-connection's write.
//!
//! Dense is exact while the context fits QSA's budget (2,048 tokens),
//! where the selection keeps every position. The indexer's raw key is
//! still projected and cached each step, so selection can take over
//! beyond the budget without rebuilding that cache.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};
use candle_core::{CudaDevice, DType, Tensor};

use super::branch::Branch;
use super::gdn::{self, GdnShapes, PendingWrite, check};
use super::weights::{DeviceTensor, Gguf};
use crate::cuda::strata as ffi;

const Q8_1_BLOCK_VALUES: usize = 32;
const Q8_1_BLOCK_BYTES: usize = 36;

fn address<T>(slice: &CudaSlice<T>) -> u64 {
    slice.device_ptr(slice.stream()).0
}

#[derive(Debug, Clone, Copy)]
pub struct AttnShapes {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub index_dim: usize,
    /// Positions the cache holds: a whole number of QSA's 4-cell blocks.
    pub max_len: usize,
    /// The widest selection QSA returns (its budget plus a partial block).
    pub cap: usize,
    /// What a cell's rotary position is ahead of its index: the text-axis
    /// shift an image left behind (#314), 0 for text. Baked into a
    /// captured step, so changing it means capturing again.
    pub rope_delta: i32,
    /// K and V held as int8 codes with an FP16 scale per 64 values rather
    /// than FP16 values (`NEURON_KV_INT8=1`, #423): half the cache, and
    /// the prompt attention runs on int8 tensor cores.
    pub kv_int8: bool,
}

/// QSA's cells per block (and per KV page).
pub const BLOCK: usize = 4;
/// Indexer query heads.
pub(crate) const INDEX_HEADS: usize = 4;

impl AttnShapes {
    /// Rows of pooled indexer keys: the blocks, the spare, and slack the
    /// score kernel's grid may touch.
    pub(crate) fn max_blocks(&self) -> usize {
        self.max_len / BLOCK + 2
    }

    pub(crate) fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }
    pub(crate) fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

pub struct AttnWeights {
    pub(crate) hc_norm: DeviceTensor,
    pub(crate) hc_down: DeviceTensor,
    pub(crate) hc_up: DeviceTensor,
    pub(crate) hc_inject: DeviceTensor,
    /// The same rows as stored, Q8_0, for the decode read (the prompt
    /// path's GEMMs take `hc_inject`).
    pub(crate) hc_inject_q8: DeviceTensor,
    pub(crate) q: DeviceTensor,
    pub(crate) k: DeviceTensor,
    pub(crate) v: DeviceTensor,
    pub(crate) o: DeviceTensor,
    pub(crate) q_norm: DeviceTensor,
    pub(crate) k_norm: DeviceTensor,
    pub(crate) index_k: DeviceTensor,
    pub(crate) index_q: DeviceTensor,
    pub(crate) index_q_norm: DeviceTensor,
    pub(crate) index_k_norm: DeviceTensor,
}

fn row_bytes(ggml_type: u32, n: u64) -> usize {
    // SAFETY: a pure function of its arguments.
    unsafe { ffi::neuron_strata_row_bytes(ggml_type as i32, n as i64) }
}

impl AttnWeights {
    pub fn load(gguf: &Gguf, layer: usize, s: &GdnShapes, a: &AttnShapes) -> Result<Self> {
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
        let (hc_down, hc_up) = gdn::hc_projections(
            gguf,
            &name("hc_attn_down.weight"),
            &name("hc_attn_up.weight"),
        )?;
        let w = Self {
            hc_norm: gguf.upload_f32(&name("hc_attn_norm.weight"))?,
            hc_down,
            hc_up,
            hc_inject: gguf.upload_bf16(&name("hc_attn_inject.weight"))?,
            hc_inject_q8: gguf.upload_q8_0(&name("hc_attn_inject.weight"))?,
            q: projection("attn_q.weight", s.n_embd, 2 * a.q_width())?,
            k: projection("attn_k.weight", s.n_embd, a.kv_width())?,
            v: projection("attn_v.weight", s.n_embd, a.kv_width())?,
            o: projection("attn_output.weight", a.q_width(), s.n_embd)?,
            q_norm: gguf.upload_f32(&name("attn_q_norm.weight"))?,
            k_norm: gguf.upload_f32(&name("attn_k_norm.weight"))?,
            index_k: gguf.upload_bf16(&name("indexer.k_proj.weight"))?,
            index_q: gguf.upload_bf16(&name("indexer.q_proj.weight"))?,
            index_q_norm: gguf.upload_f32(&name("indexer.q_norm.weight"))?,
            index_k_norm: gguf.upload_f32(&name("indexer.k_norm.weight"))?,
        };
        for (t, want) in [
            (&w.hc_norm, wide),
            (&w.hc_down, s.hc_lr * wide),
            (&w.hc_up, wide * s.hc_lr),
            (&w.hc_inject, s.hc * wide),
            (&w.q_norm, a.head_dim),
            (&w.k_norm, a.head_dim),
            (&w.index_k, a.index_dim * s.n_embd),
            (&w.index_q, INDEX_HEADS * a.index_dim * s.n_embd),
            (&w.index_q_norm, a.index_dim),
            (&w.index_k_norm, a.index_dim),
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

/// A sequence's caches for one full-attention layer, in Strata's QSA
/// layout:
///
/// - K and V in fp16 pages of 4 cells, `[page][kv_head][cell][head_dim]`,
///   behind an identity page table;
/// - the indexer's raw tail (the open block), its pooled, normed and
///   rotated key per completed block, and the spare;
/// - every raw indexer key as well, f32 `[position][index_dim]`, which
///   only a hand-back to candle reads.
pub struct AttnCache {
    kv: KvStore,
    pub(crate) page_table: CudaSlice<i32>,
    pub(crate) tail: CudaSlice<f32>,
    pub(crate) dead: CudaSlice<f32>,
    pub(crate) pooled: CudaSlice<f32>,
    pub(crate) block_pos: CudaSlice<i32>,
    pub(crate) index_keys: CudaSlice<f32>,
}

/// A layer's K and V, `[page][kv_head][cell][head_dim]`: FP16 values, or
/// int8 codes with an FP16 scale per 64 values, `[page][kv_head][cell]
/// [head_dim / 64]`.
enum KvStore {
    F16 {
        k: CudaSlice<half::f16>,
        v: CudaSlice<half::f16>,
    },
    Q8 {
        k: CudaSlice<i8>,
        v: CudaSlice<i8>,
        ks: CudaSlice<u16>,
        vs: CudaSlice<u16>,
    },
}

/// int8 KV's values per FP16 scale.
const KV_Q8_GROUP: usize = 64;

impl AttnCache {
    /// The K/V cache as the kernels take it.
    pub(crate) fn kv(&self) -> ffi::NeuronKv {
        let null = std::ptr::null_mut();
        match &self.kv {
            KvStore::F16 { k, v } => ffi::NeuronKv {
                k16: address(k) as *mut u16,
                v16: address(v) as *mut u16,
                kq: null as *mut i8,
                vq: null as *mut i8,
                ks: null,
                vs: null,
            },
            KvStore::Q8 { k, v, ks, vs } => ffi::NeuronKv {
                k16: null,
                v16: null,
                kq: address(k) as *mut i8,
                vq: address(v) as *mut i8,
                ks: address(ks) as *mut u16,
                vs: address(vs) as *mut u16,
            },
        }
    }

    pub fn new(device: &CudaDevice, a: &AttnShapes) -> Result<Self> {
        ensure!(
            a.max_len.is_multiple_of(BLOCK),
            "the cache holds whole blocks"
        );
        let pages = a.max_len / BLOCK;
        let table: Vec<i32> = (0..pages as i32).collect();
        let mut page_table = device.alloc_zeros::<i32>(pages)?;
        device.memcpy_htod(&table, &mut page_table)?;
        let n = a.max_len * a.kv_width();
        let kv = if a.kv_int8 {
            ensure!(
                a.head_dim.is_multiple_of(KV_Q8_GROUP),
                "int8 KV scales 64-value groups of a head"
            );
            KvStore::Q8 {
                k: device.alloc_zeros::<i8>(n)?,
                v: device.alloc_zeros::<i8>(n)?,
                ks: device.alloc_zeros::<u16>(n / KV_Q8_GROUP)?,
                vs: device.alloc_zeros::<u16>(n / KV_Q8_GROUP)?,
            }
        } else {
            KvStore::F16 {
                k: device.alloc_zeros::<half::f16>(n)?,
                v: device.alloc_zeros::<half::f16>(n)?,
            }
        };
        Ok(Self {
            kv,
            page_table,
            tail: device.alloc_zeros::<f32>((BLOCK - 1) * a.index_dim)?,
            dead: device.alloc_zeros::<f32>(a.index_dim)?,
            pooled: device.alloc_zeros::<f32>(a.max_blocks() * a.index_dim)?,
            block_pos: device.alloc_zeros::<i32>(1)?,
            index_keys: device.alloc_zeros::<f32>(a.max_len * a.index_dim)?,
        })
    }

    /// Zeroes the caches in place: a captured step keeps its addresses.
    pub fn clear(&mut self, device: &CudaDevice) -> Result<()> {
        let stream = device.cuda_stream();
        match &mut self.kv {
            KvStore::F16 { k, v } => {
                stream.memset_zeros(k)?;
                stream.memset_zeros(v)?;
            }
            KvStore::Q8 { k, v, ks, vs } => {
                stream.memset_zeros(k)?;
                stream.memset_zeros(v)?;
                stream.memset_zeros(ks)?;
                stream.memset_zeros(vs)?;
            }
        }
        stream.memset_zeros(&mut self.tail)?;
        stream.memset_zeros(&mut self.dead)?;
        stream.memset_zeros(&mut self.pooled)?;
        stream.memset_zeros(&mut self.block_pos)?;
        stream.memset_zeros(&mut self.index_keys)?;
        Ok(())
    }

    /// Takes candle's caches after a prefill: K and V `(1, kv_heads, len,
    /// head_dim)` (normed and rotated) and the raw indexer keys `(1, len,
    /// index_dim)`. The indexer's pooled keys are rebuilt from the raw
    /// ones, as appending them one by one would have left them.
    pub fn import(
        &mut self,
        device: &CudaDevice,
        a: &AttnShapes,
        k: &Tensor,
        v: &Tensor,
        index_keys: &Tensor,
        w: &AttnWeights,
        eps: f32,
    ) -> Result<()> {
        use super::decoder::copy_into;
        let len = k.dim(2)?;
        ensure!(
            len <= a.max_len,
            "{len} cached positions, the engine holds {}",
            a.max_len
        );
        self.clear(device)?;
        if len == 0 {
            return Ok(());
        }
        let padded = len.div_ceil(BLOCK) * BLOCK;
        let paged = |t: &Tensor| -> Result<Tensor> {
            // (1, kv, len, d) -> (len, kv, d) -> padded -> (pages, cell, kv, d)
            // -> (pages, kv, cell, d)
            let t = t.squeeze(0)?.transpose(0, 1)?;
            let t = t.pad_with_zeros(0, 0, padded - len)?;
            Ok(t.reshape((padded / BLOCK, BLOCK, a.kv_heads, a.head_dim))?
                .permute((0, 2, 1, 3))?
                .to_dtype(DType::F16)?
                .contiguous()?)
        };
        match &mut self.kv {
            KvStore::F16 { k: kc, v: vc } => {
                copy_into(device, &paged(k)?, kc)?;
                copy_into(device, &paged(v)?, vc)?;
            }
            KvStore::Q8 { .. } => {
                // Quantized as the prompt append would have: rows
                // `(len, kv_heads * head_dim)` in f32.
                let rows = |t: &Tensor| -> Result<CudaSlice<f32>> {
                    let t = t
                        .squeeze(0)?
                        .transpose(0, 1)?
                        .to_dtype(DType::F32)?
                        .contiguous()?;
                    let mut out = device.alloc_zeros::<f32>(len * a.kv_width())?;
                    copy_into(device, &t, &mut out)?;
                    Ok(out)
                };
                let (kr, vr) = (rows(k)?, rows(v)?);
                let kv = self.kv();
                // SAFETY: `kr` and `vr` hold `len` rows; the cache holds
                // `max_len >= len` cells behind its page table.
                unsafe {
                    check(
                        ffi::neuron_prefill_kv_append(
                            address(&kr) as *const f32,
                            address(&vr) as *const f32,
                            len as i64,
                            0,
                            address(&self.page_table) as *const i32,
                            &kv,
                            device.cuda_stream().cu_stream() as *mut c_void,
                        ),
                        "kv import",
                    )?;
                }
                device.cuda_stream().synchronize()?;
            }
        }
        let raw = index_keys.squeeze(0)?.to_dtype(DType::F32)?.contiguous()?;
        copy_into(device, &raw, &mut self.index_keys)?;
        // SAFETY: `index_keys` holds `len` rows of `index_dim`; the
        // indexer buffers are sized for `max_len` cells.
        unsafe {
            check(
                ffi::neuron_qsa_indexer_append_batch(
                    address(&self.index_keys) as *const f32,
                    len as i64,
                    w.index_k_norm.address() as *const f32,
                    eps,
                    address(&self.tail) as *mut f32,
                    address(&self.dead) as *mut f32,
                    address(&self.pooled) as *mut f32,
                    address(&self.block_pos) as *mut i32,
                    a.max_len as i64,
                    device.cuda_stream().cu_stream() as *mut c_void,
                ),
                "indexer import",
            )
        }
    }

    /// Replaces the pooled keys of the first blocks with `rows` (`(n,
    /// index_dim)`, already normed and rotated): for a prefill whose
    /// blocks were rotated at M-RoPE positions the import's re-pooling at
    /// plain ones cannot give (#314).
    pub fn set_pooled(&mut self, device: &CudaDevice, a: &AttnShapes, rows: &Tensor) -> Result<()> {
        use super::decoder::copy_into;
        let (n, width) = rows.dims2()?;
        ensure!(
            width == a.index_dim && n < a.max_blocks(),
            "pooled rows are ({n}, {width}), the engine holds ({}, {})",
            a.max_blocks(),
            a.index_dim
        );
        let rows = rows.to_dtype(DType::F32)?.contiguous()?;
        copy_into(device, &rows, &mut self.pooled)
    }

    /// The first `len` positions in candle's form: K and V `(1, kv_heads,
    /// len, head_dim)` and the raw indexer keys `(1, len, index_dim)`, in
    /// `dtype`.
    pub fn export(
        &self,
        device: &CudaDevice,
        a: &AttnShapes,
        len: usize,
        dtype: DType,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        use super::decoder::tensor_of;
        let pages = a.max_len / BLOCK;
        let rows = |c: &CudaSlice<half::f16>| -> Result<Tensor> {
            Ok(
                tensor_of(device, c, (pages, a.kv_heads, BLOCK, a.head_dim))?
                    .permute((0, 2, 1, 3))?
                    .reshape((a.max_len, a.kv_heads, a.head_dim))?
                    .narrow(0, 0, len)?
                    .transpose(0, 1)?
                    .to_dtype(dtype)?
                    .contiguous()?
                    .unsqueeze(0)?,
            )
        };
        let keys = tensor_of(device, &self.index_keys, (a.max_len, a.index_dim))?
            .narrow(0, 0, len)?
            .to_dtype(dtype)?
            .contiguous()?
            .unsqueeze(0)?;
        let (k, v) = match &self.kv {
            KvStore::F16 { k, v } => (rows(k)?, rows(v)?),
            KvStore::Q8 { k, v, ks, vs } => {
                let values = |q: &CudaSlice<i8>, sc: &CudaSlice<u16>| -> Result<Tensor> {
                    let out = device.alloc_zeros::<half::f16>(q.len())?;
                    // SAFETY: `out` and `q` hold the same count, `sc` one
                    // scale per 64 of them.
                    unsafe {
                        check(
                            ffi::neuron_kv_q8_dequant(
                                address(q) as *const i8,
                                address(sc) as *const u16,
                                address(&out) as *mut u16,
                                q.len() as i64,
                                device.cuda_stream().cu_stream() as *mut c_void,
                            ),
                            "kv export",
                        )?;
                    }
                    rows(&out)
                };
                (values(k, ks)?, values(v, vs)?)
            }
        };
        Ok((k, v, keys))
    }
}

pub struct AttnScratch {
    gr: CudaSlice<u8>,
    /// The hyper-connection read's q8_1 counters (see `gdn::hc_read`).
    q8_cnt: CudaSlice<u32>,
    mixed: CudaSlice<f32>,
    inject: CudaSlice<f32>,
    x_q8: CudaSlice<u8>,
    q_raw: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    index_key: CudaSlice<f32>,
    index_q_raw: CudaSlice<f32>,
    index_q: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    attn_scratch: CudaSlice<f32>,
    ctx: CudaSlice<f32>,
    ctx_q8: CudaSlice<u8>,
    out: CudaSlice<f32>,
}

impl AttnScratch {
    pub fn new(device: &CudaDevice, s: &GdnShapes, a: &AttnShapes) -> Result<Self> {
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
            q_raw: device.alloc_zeros::<f32>(2 * a.q_width())?,
            q: device.alloc_zeros::<f32>(a.q_width())?,
            k_raw: device.alloc_zeros::<f32>(a.kv_width())?,
            k: device.alloc_zeros::<f32>(a.kv_width())?,
            v: device.alloc_zeros::<f32>(a.kv_width())?,
            index_key: device.alloc_zeros::<f32>(a.index_dim)?,
            index_q_raw: device.alloc_zeros::<f32>(INDEX_HEADS * a.index_dim)?,
            index_q: device.alloc_zeros::<f32>(INDEX_HEADS * a.index_dim)?,
            scores: device.alloc_zeros::<f32>(a.max_blocks())?,
            ids: device.alloc_zeros::<i32>(a.cap)?,
            // SAFETY: a pure function of its argument.
            attn_scratch: device.alloc_zeros::<f32>(unsafe {
                ffi::neuron_qsa_attn_scratch_floats(a.cap as i64)
            } as usize)?,
            ctx: device.alloc_zeros::<f32>(a.q_width())?,
            ctx_q8: device.alloc_zeros::<u8>(q8(a.q_width()))?,
            out: device.alloc_zeros::<f32>(s.n_embd)?,
        })
    }
}

pub(super) fn mmvq(w: &DeviceTensor, x_q8: u64, y: u64, stream: *mut c_void) {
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

pub(super) fn quantize(x: u64, n: usize, q8: u64, stream: *mut c_void) {
    // SAFETY: `x` holds `n` floats and `q8` room for their q8_1 blocks.
    unsafe {
        ffi::neuron_strata_quantize_q8_1(x as *const f32, 1, n as i64, q8 as *mut c_void, stream)
    }
}

/// The mixer half of one full-attention layer, for one token at the
/// position in `positions[0]` (a device array of at least `heads` equal
/// entries: the rotary reads one per row). `qsa_step` is Strata's QSA
/// step for the same position: pos, n_kv, completed blocks, width. Like
/// `gdn::forward`, it makes `pending` in `residual` and returns its own
/// write.
///
/// QSA as Strata runs it: the indexer scores each completed block of 4
/// past cells with its 4-head query, the best blocks fill a 2,048-cell
/// budget (below that, every cell), and attention reads only those.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    w: &AttnWeights,
    cache: &mut AttnCache,
    sc: &mut AttnScratch,
    s: &GdnShapes,
    a: &AttnShapes,
    positions: u64,
    qsa_step: u64,
    pending: Option<PendingWrite>,
    residual: u64,
    branch: Option<&Branch>,
    stream: *mut c_void,
) -> Result<PendingWrite> {
    let n_embd = s.n_embd as i64;
    let pos = positions as *const i32;
    // SAFETY (all calls below): every pointer is a live device buffer of
    // the size its kernel reads or writes, as allocated in `AttnScratch`,
    // `AttnCache` and `AttnWeights`; `positions` holds at least `heads`
    // entries; every launch is on `stream`.
    unsafe {
        gdn::hc_read(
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
    }
    let step = qsa_step as *const i32;
    // The indexer reads only the block input, and its selection is the
    // one thing attention needs from it: with a branch it runs beside the
    // q/k/v projections and the cache append, as upstream's decode
    // overlaps them, and meets them at the attention.
    let side = match branch {
        Some(b) => b.fork(stream)?,
        None => stream,
    };
    // SAFETY: as above; the side stream only writes the indexer's own
    // cache and scratch, which nothing on `stream` touches before the
    // join.
    unsafe {
        check(
            ffi::neuron_bf16_gemv(
                address(&sc.mixed) as *const f32,
                w.index_k.address() as *const u16,
                address(&sc.index_key) as *mut f32,
                n_embd,
                a.index_dim as i64,
                side,
            ),
            "indexer key",
        )?;
        // The raw key, kept for a hand-back to candle.
        check(
            ffi::neuron_append_rows(
                address(&sc.index_key) as *const f32,
                std::ptr::null(),
                address(&cache.index_keys) as *mut f32,
                std::ptr::null_mut(),
                pos,
                a.index_dim as i32,
                side,
            ),
            "indexer raw key",
        )?;
        check(
            ffi::neuron_qsa_indexer_append(
                address(&sc.index_key) as *const f32,
                step,
                // Strata's base must be aligned and non-negative, which an
                // image's shift is not: blocks are rotated at their index
                // here and shifted on below.
                0,
                w.index_k_norm.address() as *const f32,
                s.eps,
                address(&cache.tail) as *mut f32,
                address(&cache.dead) as *mut f32,
                address(&cache.pooled) as *mut f32,
                address(&cache.block_pos) as *mut i32,
                a.max_len as i64,
                side,
            ),
            "indexer append",
        )?;
        if a.rope_delta != 0 {
            check(
                ffi::neuron_qsa_block_shift(
                    address(&cache.pooled) as *mut f32,
                    step,
                    a.rope_delta,
                    side,
                ),
                "indexer block shift",
            )?;
        }
        check(
            ffi::neuron_bf16_gemv(
                address(&sc.mixed) as *const f32,
                w.index_q.address() as *const u16,
                address(&sc.index_q_raw) as *mut f32,
                n_embd,
                (INDEX_HEADS * a.index_dim) as i64,
                side,
            ),
            "indexer query",
        )?;
        check(
            ffi::neuron_norm_rope(
                address(&sc.index_q_raw) as *const f32,
                a.index_dim as i32,
                w.index_q_norm.address() as *const f32,
                address(&sc.index_q) as *mut f32,
                INDEX_HEADS as i32,
                a.index_dim as i32,
                a.n_rot as i32,
                s.eps,
                pos,
                side,
            ),
            "indexer query norm + rope",
        )?;
        check(
            ffi::neuron_qsa_select(
                address(&cache.pooled) as *const f32,
                address(&cache.dead) as *const f32,
                address(&sc.index_q) as *const f32,
                step,
                a.max_blocks() as i64,
                a.cap as i64,
                address(&sc.scores) as *mut f32,
                address(&sc.ids) as *mut i32,
                side,
            ),
            "QSA selection",
        )?;
    }
    mmvq(&w.q, address(&sc.x_q8), address(&sc.q_raw), stream);
    mmvq(&w.k, address(&sc.x_q8), address(&sc.k_raw), stream);
    mmvq(&w.v, address(&sc.x_q8), address(&sc.v), stream);
    // SAFETY: as above.
    unsafe {
        // q rows are [query | gate] per head: read the query half.
        check(
            ffi::neuron_norm_rope(
                address(&sc.q_raw) as *const f32,
                (2 * a.head_dim) as i32,
                w.q_norm.address() as *const f32,
                address(&sc.q) as *mut f32,
                a.heads as i32,
                a.head_dim as i32,
                a.n_rot as i32,
                s.eps,
                pos,
                stream,
            ),
            "q norm + rope",
        )?;
        check(
            ffi::neuron_norm_rope(
                address(&sc.k_raw) as *const f32,
                a.head_dim as i32,
                w.k_norm.address() as *const f32,
                address(&sc.k) as *mut f32,
                a.kv_heads as i32,
                a.head_dim as i32,
                a.n_rot as i32,
                s.eps,
                pos,
                stream,
            ),
            "k norm + rope",
        )?;
        check(
            ffi::neuron_qsa_kv_append(
                &cache.kv(),
                address(&cache.page_table) as *const i32,
                step,
                address(&sc.k) as *const f32,
                address(&sc.v) as *const f32,
                stream,
            ),
            "kv append",
        )?;
        if let Some(b) = branch {
            b.join(stream)?;
        }
        check(
            ffi::neuron_qsa_decode_attn(
                address(&sc.q) as *const f32,
                &cache.kv(),
                address(&cache.page_table) as *const i32,
                address(&sc.ids) as *const i32,
                step,
                a.cap as i64,
                address(&sc.attn_scratch) as *mut f32,
                address(&sc.ctx) as *mut f32,
                stream,
            ),
            "QSA attention",
        )?;
        // q rows are [query | gate] per head: gate by the second half.
        check(
            ffi::neuron_gate_strided(
                address(&sc.ctx) as *mut f32,
                (address(&sc.q_raw) + (a.head_dim * 4) as u64) as *const f32,
                a.heads as i32,
                a.head_dim as i32,
                (2 * a.head_dim) as i32,
                stream,
            ),
            "attention gate",
        )?;
    }
    quantize(address(&sc.ctx), a.q_width(), address(&sc.ctx_q8), stream);
    mmvq(&w.o, address(&sc.ctx_q8), address(&sc.out), stream);
    Ok(PendingWrite {
        block_out: address(&sc.out),
        inject: address(&sc.inject),
    })
}

/// The attention shapes of a qwen4_exp config, with a cache of
/// `max_len` positions.
pub fn shapes(cfg: &super::super::config::TextConfig, max_len: usize) -> Result<AttnShapes> {
    let n_rot =
        (cfg.head_dim as f64 * f64::from(cfg.rope_parameters.partial_rotary_factor)) as usize;
    let a = AttnShapes {
        heads: cfg.num_attention_heads,
        kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        n_rot,
        index_dim: cfg.indexer_head_dim,
        max_len: max_len.div_ceil(BLOCK) * BLOCK,
        // SAFETY: a pure function of the compiled geometry.
        cap: unsafe { ffi::neuron_qsa_cap() } as usize,
        rope_delta: 0,
        // Int8 with a scale per 64 values (#423): faster prompts and less
        // memory, and as accurate on retrieval at 16k and 31k tokens.
        kv_int8: crate::harness::arch::qwen4_exp::engine_choice("NEURON_KV_INT8", true),
    };
    ensure!(
        a.index_dim == 128
            && cfg.indexer_n_heads == INDEX_HEADS
            && cfg.indexer_compress_ratio == BLOCK
            && cfg.indexer_budget == 2048,
        "QSA is built for a 4 x 128 indexer over blocks of 4, 2,048 cells"
    );
    ensure!(
        a.head_dim == 256 && n_rot == 64,
        "native attention is built for 256-wide heads, 64 rotated"
    );
    ensure!(
        a.heads.is_multiple_of(a.kv_heads),
        "query heads must be a multiple of kv heads"
    );
    Ok(a)
}
