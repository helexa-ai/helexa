//! Routed experts on Strata's grouped kernels, from a GGUF's own blocks.
//!
//! Neuron keeps routing. For each layer this module groups the routed
//! tokens by expert, makes each active expert's `[gate | up | down]`
//! blob addressable on the device, and runs them all in one
//! `native_expert_grouped` launch.
//!
//! An expert comes from the VRAM tier when it is held. Decode-sized
//! forwards admit what they miss. A prompt chunk must not (see
//! [`ExpertTier::peek`]), so its misses are copied into a reusable arena
//! for the duration of that layer.

use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use candle_core::cuda_backend::cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, DevicePtr, result, sys,
};
use candle_core::{CudaDevice, CudaStorage, DType, Device, Storage, Tensor};
use memmap2::{Advice, Mmap};
use rayon::prelude::*;

use super::expert_cache::{Arena, SegmentMemory, SlotRef, round_robin, size_classes};
use super::gguf_index::{GgufIndex, GgufTensor, read_expert_profile};
use crate::cuda::strata as ffi;
use crate::harness::arch::qwen3_5::expert_tier::ExpertTier;
use crate::harness::arch::qwen3_5::moe::{
    ExternalExpertSource, ExternalExperts, TIER_ADMIT_MAX_ROWS,
};

const Q8_1_BLOCK_BYTES: usize = 36;
const Q8_1_BLOCK_VALUES: usize = 32;
/// Pinned host memory expert blobs are staged through. Pinned because
/// an unpinned source makes the driver stage it again, at a fraction of
/// the link's speed.
const STAGING_BYTES: usize = 2 << 30;

/// Pinned host memory. Freed on the device worker with the model.
struct PinnedBuffer {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is plain host memory, and every access is made
// while holding the workspace lock.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    fn new(len: usize) -> candle_core::Result<Self> {
        // SAFETY: returns null or an allocation of `len` bytes.
        let ptr = unsafe { ffi::neuron_strata_pinned_alloc(len) }.cast::<u8>();
        if ptr.is_null() {
            candle_core::bail!("cannot pin {len} bytes of staging memory");
        }
        Ok(Self { ptr, len })
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        // SAFETY: allocated by `neuron_strata_pinned_alloc`, freed once.
        unsafe { ffi::neuron_strata_pinned_free(self.ptr.cast()) };
    }
}

/// An expert's blob held in VRAM, in a slot of the cache's arena.
pub struct ExpertSlot {
    address: u64,
    arena: Arc<Mutex<Arena<DeviceMemory>>>,
    slot: SlotRef,
    /// Where the device table points for this expert while the slot
    /// lives; on drop it is pointed back at the host copy (#425).
    repoint: Option<Repoint>,
}

struct Repoint {
    /// Device address of the expert's table entry.
    entry: u64,
    /// Device address of the expert's host copy.
    host: u64,
    device: CudaDevice,
}

impl Drop for ExpertSlot {
    fn drop(&mut self) {
        if let Some(r) = &self.repoint {
            let stream = r.device.cuda_stream().cu_stream() as *mut c_void;
            // SAFETY: the entry is a live table slot. Queued on the stream
            // every later copy into the slot is queued on, so no kernel
            // after it reads the slot through the table.
            let status =
                unsafe { ffi::neuron_strata_table_set(r.entry as *mut u64, r.host, stream) };
            if status != 0 {
                tracing::error!(status, "could not repoint an evicted expert");
            }
        }
        if let Ok(mut arena) = self.arena.lock() {
            arena.give_back(self.slot.segment, self.slot.index);
        }
    }
}

/// Bytes of expert cache each device holds, all of which a prompt may
/// borrow (#433). Indexed by CUDA ordinal.
static LENDABLE: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// MiB of `ordinal`'s memory the expert cache holds and would give up
/// for a prompt: free memory, as far as what a request may use goes.
pub fn lendable_mb(ordinal: usize) -> u64 {
    LENDABLE
        .get(ordinal)
        .map_or(0, |b| b.load(Ordering::Acquire) >> 20)
}

/// Segments straight from the driver: a segment given back is free for
/// any allocation at once, where one returned to a pool would stay the
/// pool's until it is trimmed.
pub struct DeviceMemory {
    ordinal: usize,
}

impl SegmentMemory for DeviceMemory {
    fn alloc(&self, bytes: usize) -> Result<u64> {
        // SAFETY: a plain allocation in the context bound to this thread
        // (the device worker's).
        let address = unsafe { result::malloc_sync(bytes) }
            .map_err(|e| anyhow::anyhow!("expert cache segment of {bytes} bytes: {e}"))?;
        if let Some(b) = LENDABLE.get(self.ordinal) {
            b.fetch_add(bytes as u64, Ordering::AcqRel);
        }
        Ok(address)
    }

    fn free(&self, address: u64, bytes: usize) {
        // SAFETY: from `malloc_sync` above, freed once, and the arena
        // frees a segment only once nothing reads it.
        if let Err(e) = unsafe { result::free_sync(address) } {
            tracing::error!(error = %e, "could not free an expert cache segment");
        }
        if let Some(b) = LENDABLE.get(self.ordinal) {
            b.fetch_sub(bytes as u64, Ordering::AcqRel);
        }
    }
}

/// How large the expert cache is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSize {
    /// None at all: every expert streams.
    Off,
    /// A fixed number of MiB (`NEURON_EXPERT_CACHE_MB`).
    Fixed(u64),
    /// Whatever the card has left once the model is loaded, less a
    /// reserve, and lent to each prompt as it needs (#433). Only for the
    /// native engine as the only path, whose prompt path borrows.
    Free,
}

/// MiB left free when the cache fills the card. Everything a request
/// needs past it borrows from the cache: a prompt's buffers, an image's
/// vision tower, a prefix snapshot. What a first request takes from the
/// driver outside the device pool (~0.7 GB on a 5090) is taken by a
/// warm-up before the cache fills, and decode allocates nothing once its
/// step is captured, so this covers only small allocations: on a 5090,
/// 256 MiB served the prompt suite with 210 MiB still free at each
/// prompt start.
pub const IDLE_RESERVE_MB: u64 = 512;

/// The device pool's peak use since the last call, and its use now, in
/// bytes; the peak is reset.
pub fn pool_high_water(device: &CudaDevice) -> candle_core::Result<(u64, u64)> {
    let dev = device.cuda_stream().context().cu_device();
    // SAFETY: reads and resets two u64 attributes of this device's pool.
    unsafe {
        let pool = result::device::get_mem_pool(dev).map_err(candle_err)?;
        let mut high = 0u64;
        let mut now = 0u64;
        result::mem_pool::get_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            (&mut high as *mut u64).cast(),
        )
        .map_err(candle_err)?;
        result::mem_pool::get_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            (&mut now as *mut u64).cast(),
        )
        .map_err(candle_err)?;
        let mut zero = 0u64;
        result::mem_pool::set_attribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            (&mut zero as *mut u64).cast(),
        )
        .map_err(candle_err)?;
        Ok((high, now))
    }
}

/// The device's memory pool keeps what its allocations free until it is
/// trimmed. Before the cache takes memory from the driver, the pool's
/// unused memory goes back to it.
pub fn trim_default_pool(device: &CudaDevice) -> candle_core::Result<()> {
    let stream = device.cuda_stream();
    stream.synchronize().map_err(candle_err)?;
    let dev = stream.context().cu_device();
    // SAFETY: trims this device's default pool and the one allocations
    // come from now ([`use_fresh_pool`]); the stream has finished, so no
    // free is still pending.
    unsafe {
        let default = result::device::get_default_mem_pool(dev).map_err(candle_err)?;
        result::mem_pool::trim_to(default, 0).map_err(candle_err)?;
        let current = result::device::get_mem_pool(dev).map_err(candle_err)?;
        if current != default {
            result::mem_pool::trim_to(current, 0).map_err(candle_err)?;
        }
    }
    Ok(())
}

/// Points the device's stream-ordered allocations at a new pool, so
/// what is allocated from here shares no chunk with what was allocated
/// before (#433). The default pool keeps the earlier allocations and is
/// trimmed as before; the new one lives as long as the process.
pub fn use_fresh_pool(device: &CudaDevice) -> candle_core::Result<()> {
    let stream = device.cuda_stream();
    stream.synchronize().map_err(candle_err)?;
    let ctx = stream.context();
    // SAFETY: the props are zeroed (each field's "unset" value) but for a
    // pinned allocation on this device.
    unsafe {
        let mut props: sys::CUmemPoolProps = std::mem::zeroed();
        props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = ctx.ordinal() as i32;
        let pool = result::mem_pool::create(&props).map_err(candle_err)?;
        result::device::set_mem_pool(ctx.cu_device(), pool).map_err(candle_err)?;
    }
    Ok(())
}

/// The expert cache: one LRU per blob size class over an arena of
/// segments (#433), so a class's evictions always free a slot its next
/// admission fits, and the arena can give whole segments back.
struct Cache {
    /// Each layer's size class.
    class_of: Vec<usize>,
    /// One per class; each one's budget is its segments' slots.
    tiers: Vec<Arc<ExpertTier<ExpertSlot>>>,
    arena: Arc<Mutex<Arena<DeviceMemory>>>,
    size: CacheSize,
    /// Fill order: the routing profile, hottest first, or every layer in
    /// turn without one.
    ranked: Vec<(u16, u16)>,
    /// Experts given up to a prompt, in the order they went.
    lent: Mutex<Vec<(u32, u32)>>,
    /// The copies refilling what was lent, queued on their own stream so
    /// decode does not wait for them.
    refill_stream: Arc<CudaStream>,
    refill: Mutex<Option<CudaEvent>>,
    /// The routing table as a refill writes it, in one copy rather than
    /// a write per expert. Pinned, so the copy is queued without waiting.
    table_image: Mutex<Option<PinnedBuffer>>,
}

impl Cache {
    fn tier(&self, layer: usize) -> &Arc<ExpertTier<ExpertSlot>> {
        &self.tiers[self.class_of[layer]]
    }

    fn slot_bytes(&self, layer: usize) -> u64 {
        self.arena
            .lock()
            .expect("expert cache arena lock")
            .slot_bytes(self.class_of[layer]) as u64
    }

    fn held(&self, layer: usize) -> Vec<u32> {
        self.tier(layer).held(layer as u32)
    }

    /// Whether a refill is still copying: its experts' slots must not be
    /// read through `peek` or reused.
    fn refilling(&self) -> bool {
        let mut refill = self.refill.lock().expect("expert cache refill lock");
        if refill.as_ref().is_some_and(CudaEvent::is_complete) {
            *refill = None;
        }
        refill.is_some()
    }

    /// Waits for a refill to finish.
    fn settle(&self) -> candle_core::Result<()> {
        if let Some(event) = self.refill.lock().map_err(candle_err)?.take() {
            event.synchronize().map_err(candle_err)?;
        }
        Ok(())
    }
}

/// Host-to-device copies collected to be queued in one call
/// ([`ffi::neuron_strata_copy_batch_to_device`]), which the driver takes at
/// once where single copies past its queue depth hold the host.
#[derive(Default)]
struct CopyBatch {
    dsts: Vec<*mut c_void>,
    srcs: Vec<*const c_void>,
    sizes: Vec<usize>,
}

impl CopyBatch {
    fn push(&mut self, dst: u64, pinned_src: *const c_void, bytes: usize) {
        self.dsts.push(dst as *mut c_void);
        self.srcs.push(pinned_src);
        self.sizes.push(bytes);
    }

    /// Queues the copies on `stream`. The sources are the pinned store,
    /// which outlives every copy.
    fn queue(self, stream: &CudaStream) -> candle_core::Result<()> {
        // SAFETY: three arrays of `len` entries, read during the call; each
        // destination is a slot of at least its size.
        let status = unsafe {
            ffi::neuron_strata_copy_batch_to_device(
                self.dsts.as_ptr(),
                self.srcs.as_ptr(),
                self.sizes.as_ptr(),
                self.dsts.len(),
                stream.cu_stream() as *mut c_void,
            )
        };
        if status != 0 {
            candle_core::bail!("expert copies failed with CUDA status {status}");
        }
        Ok(())
    }
}

/// Why an expert was not admitted.
enum AdmitError {
    /// No free slot of its class: a slot evicted to make room is still
    /// held by someone. The expert stays a miss.
    NoSlot,
    Cuda(candle_core::Error),
}

impl From<candle_core::Error> for AdmitError {
    fn from(e: candle_core::Error) -> Self {
        Self::Cuda(e)
    }
}

/// One layer's experts as the native prefill (#428) reads them: the
/// fused kernels' geometry, the VRAM copies the tier holds (kept alive
/// while this lives), and the pinned host store the rest stream from.
pub struct PrefillLayer {
    /// The layer's index among the expert layers.
    pub layer: usize,
    pub gu_type: i32,
    pub d_type: i32,
    /// Bytes of one gate (or up) row, and of one down row.
    pub gu_row: usize,
    pub d_row: usize,
    /// Where up and down start inside a blob.
    pub up_off: usize,
    pub down_off: usize,
    pub blob_bytes: usize,
    /// Expert e's VRAM copy, if the tier holds one.
    pub resident: Vec<Option<u64>>,
    /// Expert e's blob in the pinned host store, at `host + e * blob_bytes`.
    pub host: *const u8,
    /// The second card's experts of this layer, which it computes itself.
    pub peer: Option<PeerShare>,
    _held: Vec<Arc<ExpertSlot>>,
}

/// A layer's experts on the peer card, as the native prefill hands them
/// over: their rows are computed there, never copied to the primary.
pub struct PeerShare {
    /// The `neuron_peer_*` handle.
    pub handle: *mut c_void,
    /// Expert e of the layer is the peer's.
    pub held: Vec<bool>,
}

/// Every expert, in page-locked host memory the device reads directly:
/// a miss is read over PCIe by the expert kernel, with no copy and no
/// host involvement (#425). One allocation per layer.
struct HostStore {
    layers: Vec<(*mut u8, u64)>,
}

// SAFETY: plain host memory, written once at load and only read after.
unsafe impl Send for HostStore {}
// SAFETY: as above.
unsafe impl Sync for HostStore {}

impl Drop for HostStore {
    fn drop(&mut self) {
        for &(ptr, _) in &self.layers {
            // SAFETY: from `neuron_strata_host_alloc_mapped`, freed once.
            unsafe { ffi::neuron_strata_pinned_free(ptr.cast()) };
        }
    }
}

/// One layer's last device-routed ids, on their way to the host so the
/// tier can learn from them between steps.
///
/// No event guards the read: every caller adapts only after it has read
/// the previous step's logits, which waits for the whole step, and an
/// event recorded inside a captured step cannot be waited on from the
/// host.
struct Pending {
    ids: MappedIds,
    entries: usize,
    recorded: bool,
}

/// Mapped pinned host memory for a layer's ids: written by a kernel
/// through `device`, read by the host at `ptr` (#427).
/// Where a routed launch's expert choice comes from.
#[derive(Debug, Clone, Copy)]
pub enum Route {
    /// Chosen already: `ids` and `weights` hold `rows * k` entries.
    Ids { ids: u64, weights: u64 },
    /// One token's router `logits`: the launch picks the top k into
    /// `ids` and `weights` itself.
    Logits { logits: u64, ids: u64, weights: u64 },
}

struct MappedIds {
    ptr: *mut u32,
    device: u64,
    len: usize,
}

// SAFETY: plain host memory, read by the host only after the step whose
// kernel writes it has been waited on.
unsafe impl Send for MappedIds {}

impl MappedIds {
    fn new(words: usize) -> candle_core::Result<Self> {
        // SAFETY: returns null or `words * 4` bytes of mapped host memory.
        let ptr = unsafe { ffi::neuron_strata_host_alloc_mapped(words * 4) }.cast::<u32>();
        if ptr.is_null() {
            candle_core::bail!("cannot pin {words} words for expert usage");
        }
        // SAFETY: as allocated just above.
        let device = unsafe { ffi::neuron_strata_host_device_ptr(ptr.cast()) };
        if device == 0 {
            // SAFETY: allocated above, freed once.
            unsafe { ffi::neuron_strata_pinned_free(ptr.cast()) };
            candle_core::bail!("the device cannot address the expert usage buffer");
        }
        Ok(Self {
            ptr,
            device,
            len: words,
        })
    }
}

impl Drop for MappedIds {
    fn drop(&mut self) {
        // SAFETY: allocated by `neuron_strata_host_alloc_mapped`, freed once.
        unsafe { ffi::neuron_strata_pinned_free(self.ptr.cast()) };
    }
}

/// Decode-sized MoE layers routed on the device (#425).
struct DeviceRouting {
    store: HostStore,
    /// `[layer][expert]` device addresses: a tier slot, or the host copy.
    table: CudaSlice<u64>,
    /// `[layer][expert]` host-copy addresses: where `table` equals this,
    /// the expert is a miss.
    host_table: CudaSlice<u64>,
    pending: Vec<Mutex<Option<Pending>>>,
    /// Misses a layer may admit to the tier per step (LRU admission).
    admit_per_layer: usize,
    /// Decayed-count admission instead (`NEURON_EXPERT_ADMIT=decayed`).
    decayed: Option<Mutex<Decayed>>,
    experts: usize,
    /// Buffers for device-routed layers only, sized once for the largest
    /// decode batch so they never move: a captured decode step holds
    /// their addresses (#427). Prompt chunks use the source's workspace.
    workspace: Mutex<Workspace>,
    /// The largest blob of any layer, which sizes the decode arena.
    max_blob_bytes: usize,
    /// The most rows a routed launch may carry, which sizes that arena:
    /// candle's decode windows, until the engine is the only path and
    /// decodes one row (#433).
    max_rows: std::sync::atomic::AtomicUsize,
}

/// Routing counts for [`super::tier_policy`], and the steps since load.
struct Decayed {
    policy: super::tier_policy::DecayedPolicy,
    usage: Vec<f32>,
    steps: usize,
}

/// The primary table's mark for an expert the peer computes: never a
/// device or host address.
const PEER_SENTINEL: u64 = 1;
/// The route kernel's `skip` when no expert is computed elsewhere.
const NO_SKIP: u64 = u64::MAX;
/// Routed outputs per layer call the peer has room for: the largest
/// device-routed batch at up to this many experts per token.
const PEER_MAX_K: usize = 16;

/// `NEURON_PEER_PREFILL=0`: the peer card's experts are streamed to the
/// primary in a prompt chunk, as the prompt path did before the peer
/// computed them; it still decodes them.
fn peer_prefill_enabled() -> bool {
    std::env::var("NEURON_PEER_PREFILL").as_deref() != Ok("0")
}

/// A second card's expert tier (`NEURON_EXPERT_PEER_DEVICE`), after
/// Strata's `peer_experts`.
///
/// The peer holds a fixed set of experts the primary tier does not, and
/// for each device-routed layer computes their outputs while the primary
/// computes the rest; the two meet in mapped host memory, ordered by
/// events, so the exchange is captured in the primary's step graph. The
/// shim drives the peer card from the primary's device worker, switching
/// device around every call: the peer's work is part of the primary's
/// graph, so it cannot belong to another thread.
struct Peer {
    handle: *mut c_void,
    device: usize,
    /// `[layer][expert]`: whether the peer holds it.
    held: Vec<bool>,
    experts: usize,
    /// Per routed output, who computes it, from the primary's route
    /// kernel.
    owner: CudaSlice<i32>,
}

// SAFETY: the handle is only used from the device worker that owns the
// source; the shim sets the device it needs on every call.
unsafe impl Send for Peer {}
// SAFETY: as above.
unsafe impl Sync for Peer {}

impl Peer {
    fn holds(&self, layer: usize, expert: usize) -> bool {
        self.held
            .get(layer * self.experts + expert)
            .copied()
            .unwrap_or(false)
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        // SAFETY: opened by `neuron_peer_open`, closed once. The close
        // waits for the peer's stream.
        unsafe { ffi::neuron_peer_close(self.handle) };
    }
}

/// The card to hold a peer expert tier on, beside `primary`: the other
/// card of the same compute capability with the most room after keeping
/// its reserve free, when that room is worth a tier
/// ([`super::tier_policy::choose_peer`]). `NEURON_EXPERT_PEER_DEVICE`
/// names one instead, or `none` turns the tier off; both are A/B
/// overrides. `Err` carries the reason there is none, for the log.
fn peer_device(primary: usize) -> Result<usize, String> {
    match std::env::var("NEURON_EXPERT_PEER_DEVICE").ok().as_deref() {
        Some("none" | "off" | "-1") => return Err("turned off".into()),
        Some(v) => return v.parse().map_err(|_| format!("cannot parse {v:?}")),
        None => {}
    }
    let props = |device: usize| {
        let (mut major, mut minor, mut total) = (0, 0, 0usize);
        // SAFETY: three out-pointers to locals; the query makes no context.
        let status =
            unsafe { ffi::neuron_device_props(device as i32, &mut major, &mut minor, &mut total) };
        (status == 0).then_some(((major, minor), total as u64))
    };
    // SAFETY: a plain device count.
    let count = unsafe { ffi::neuron_device_count() }.max(0) as usize;
    let Some((arch, _)) = props(primary) else {
        return Err("cannot query the primary card".into());
    };
    // Kernels are built for one compute capability, so a card of another
    // would fail on its first launch.
    let candidates: Vec<_> = (0..count)
        .filter(|&d| d != primary)
        .filter_map(|d| {
            props(d)
                .filter(|(a, _)| *a == arch)
                .map(|(_, total)| (d, total))
        })
        .map(|(ordinal, total)| super::tier_policy::PeerCandidate {
            ordinal,
            // SAFETY: a memory query on a card that exists; the shim
            // restores this thread's device after it.
            free: unsafe { ffi::neuron_peer_free_bytes(ordinal as i32) } as u64,
            total,
        })
        .collect();
    super::tier_policy::choose_peer(&candidates, peer_reserve()).ok_or_else(|| {
        format!(
            "no other card has room ({} of the same kind)",
            candidates.len()
        )
    })
}

/// `NEURON_EXPERT_PEER_RESERVE_MB`: memory left free on the peer card in
/// place of the fixed share ([`super::tier_policy::PEER_RESERVE_SHARE`]).
fn peer_reserve() -> Option<u64> {
    std::env::var("NEURON_EXPERT_PEER_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mb| mb << 20)
}

fn device_address<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + 'static>(
    slice: &CudaSlice<T>,
) -> u64 {
    slice.device_ptr(slice.stream()).0
}

/// Pin every expert in host memory and route decode on the device
/// (#425): what the native engine needs (`NEURON_EXPERT_DEVICE_ROUTING=0`
/// for the host-routed path).
fn device_routing_enabled() -> bool {
    super::engine_choice("NEURON_EXPERT_DEVICE_ROUTING", true)
}

/// Per-layer timing, from `NEURON_EXPERT_TIMING`.
fn timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NEURON_EXPERT_TIMING").is_some())
}

fn candle_err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(e.to_string())
}

/// Where one projection of a layer's experts lies.
#[derive(Clone, Copy)]
struct Role {
    shard: usize,
    offset: usize,
    bytes: usize,
}

struct Layer {
    gu_type: i32,
    d_type: i32,
    gate: Role,
    up: Role,
    down: Role,
    blob_bytes: usize,
}

/// One expert blob to copy to the device.
#[derive(Clone, Copy)]
struct Upload {
    expert: usize,
    address: u64,
    in_arena: bool,
}

/// Device buffers reused from layer to layer.
///
/// Reuse is safe because each layer synchronizes the stream before
/// returning, so no queued kernel still reads them.
#[derive(Default)]
struct Workspace {
    q8: Option<CudaSlice<u8>>,
    scratch: Option<CudaSlice<u8>>,
    grp_ptr: Option<CudaSlice<u64>>,
    grp_start: Option<CudaSlice<i32>>,
    n_groups: Option<CudaSlice<i32>>,
    ent_dst: Option<CudaSlice<i32>>,
    ent_tok: Option<CudaSlice<i32>>,
    arena: Option<CudaSlice<u8>>,
    staging: Option<PinnedBuffer>,
    miss_src: Option<CudaSlice<u64>>,
    n_miss: Option<CudaSlice<i32>>,
}

/// The device address of a contiguous tensor's first element.
fn tensor_address<
    T: candle_core::cuda_backend::CudaDType
        + candle_core::cuda_backend::cudarc::driver::DeviceRepr
        + 'static,
>(
    t: &Tensor,
) -> candle_core::Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a tensor on the GPU");
    };
    let slice = storage.as_cuda_slice::<T>()?;
    Ok(device_address(slice) + (layout.start_offset() * std::mem::size_of::<T>()) as u64)
}

fn ensure_capacity<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + 'static>(
    device: &CudaDevice,
    slot: &mut Option<CudaSlice<T>>,
    len: usize,
) -> candle_core::Result<()> {
    if slot.as_ref().is_none_or(|s| s.len() < len) {
        *slot = None;
        // SAFETY: every user writes the range it later reads.
        *slot = Some(unsafe { device.alloc::<T>(len.max(1))? });
    }
    Ok(())
}

fn upload<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr + 'static>(
    device: &CudaDevice,
    slot: &mut Option<CudaSlice<T>>,
    data: &[T],
) -> candle_core::Result<u64> {
    ensure_capacity(device, slot, data.len())?;
    let buffer = slot.as_mut().expect("capacity was just ensured");
    device.memcpy_htod(data, &mut buffer.slice_mut(..data.len()))?;
    Ok(device_address(buffer))
}

/// The model's GGUF experts, shared by its MoE blocks.
pub struct GgufExpertSource {
    device: CudaDevice,
    n_embd: usize,
    n_ff: usize,
    maps: Vec<Mmap>,
    layers: Vec<Layer>,
    cache: Option<Cache>,
    workspace: Mutex<Workspace>,
    /// Declared after `cache`, so its slots repoint the table before the
    /// table goes.
    routing: Option<DeviceRouting>,
    /// A second card's experts, when configured; opened once the primary
    /// cache is filled, so it holds the next hottest.
    peer: OnceLock<Peer>,
}

fn role(
    index: &GgufIndex,
    layer: usize,
    name: &str,
    want_dims: [u64; 3],
) -> Result<(GgufTensor, usize)> {
    let key = format!("blk.{layer}.ffn_{name}_exps.weight");
    let tensor = index
        .tensors
        .get(&key)
        .with_context(|| format!("GGUF has no {key}"))?;
    ensure!(
        tensor.dims == want_dims,
        "{key} is {:?}, expected {want_dims:?}",
        tensor.dims
    );
    // SAFETY: a pure function of its integer arguments.
    let row = unsafe { ffi::neuron_strata_row_bytes(tensor.ggml_type as i32, want_dims[0] as i64) };
    ensure!(row > 0, "{key}: unsupported type {}", tensor.ggml_type);
    Ok((tensor.clone(), row * want_dims[1] as usize))
}

impl GgufExpertSource {
    /// Indexes the GGUF whose first shard is `first` and maps its shards.
    pub fn open(
        first: &Path,
        device: &Device,
        layers: usize,
        experts: usize,
        n_embd: usize,
        n_ff: usize,
        size: CacheSize,
    ) -> Result<Self> {
        let device = device.as_cuda_device()?.clone();
        let index = GgufIndex::open(first)?;
        let mut maps = Vec::with_capacity(index.shards.len());
        for path in &index.shards {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            // SAFETY: model files are not modified while serving.
            let map =
                unsafe { Mmap::map(&file) }.with_context(|| format!("map {}", path.display()))?;
            map.advise(Advice::Random).context("advise expert map")?;
            maps.push(map);
        }
        let (e, h, f) = (experts as u64, n_embd as u64, n_ff as u64);
        let mut parsed = Vec::with_capacity(layers);
        for layer in 0..layers {
            let (gate, gate_bytes) = role(&index, layer, "gate", [h, f, e])?;
            let (up, up_bytes) = role(&index, layer, "up", [h, f, e])?;
            let (down, down_bytes) = role(&index, layer, "down", [f, h, e])?;
            ensure!(
                gate.ggml_type == up.ggml_type,
                "layer {layer}: gate and up differ in type"
            );
            let (gu_type, d_type) = (gate.ggml_type as i32, down.ggml_type as i32);
            // SAFETY: pure functions of their integer arguments.
            let (supported, blob_bytes) = unsafe {
                (
                    ffi::neuron_strata_expert_supported(
                        gu_type,
                        d_type,
                        n_embd as i64,
                        n_ff as i64,
                    ),
                    ffi::neuron_strata_expert_bytes(gu_type, d_type, n_embd as i64, n_ff as i64),
                )
            };
            ensure!(
                supported != 0,
                "layer {layer}: no kernels for types {gu_type}/{d_type}"
            );
            ensure!(
                blob_bytes == gate_bytes + up_bytes + down_bytes,
                "layer {layer}: blob is {blob_bytes} bytes, roles sum to {}",
                gate_bytes + up_bytes + down_bytes
            );
            for (tensor, bytes) in [(&gate, gate_bytes), (&up, up_bytes), (&down, down_bytes)] {
                let end = tensor.offset + (bytes * experts) as u64;
                ensure!(
                    end <= maps[tensor.shard].len() as u64,
                    "layer {layer}: expert tensor runs past the end of its shard"
                );
            }
            let as_role = |t: &GgufTensor, bytes| Role {
                shard: t.shard,
                offset: t.offset as usize,
                bytes,
            };
            parsed.push(Layer {
                gu_type,
                d_type,
                gate: as_role(&gate, gate_bytes),
                up: as_role(&up, up_bytes),
                down: as_role(&down, down_bytes),
                blob_bytes,
            });
        }
        let profile = std::env::var_os("NEURON_EXPERT_PROFILE")
            .map(|path| read_expert_profile(Path::new(&path), layers, experts))
            .transpose()?;
        ensure!(
            size != CacheSize::Free || device_routing_enabled(),
            "an expert cache sized from free memory needs device routing"
        );
        let cache = if size == CacheSize::Off {
            None
        } else {
            let blob_bytes: Vec<usize> = parsed.iter().map(|l| l.blob_bytes).collect();
            let (class_of, class_bytes) = size_classes(&blob_bytes);
            let ordinal = device.cuda_stream().context().ordinal();
            Some(Cache {
                class_of,
                tiers: class_bytes.iter().map(|_| ExpertTier::new(0)).collect(),
                arena: Arc::new(Mutex::new(Arena::new(
                    DeviceMemory { ordinal },
                    &class_bytes,
                ))),
                size,
                ranked: profile.unwrap_or_else(|| round_robin(layers, experts)),
                lent: Mutex::new(Vec::new()),
                refill_stream: device
                    .cuda_stream()
                    .context()
                    .new_stream()
                    .map_err(candle_err)?,
                refill: Mutex::new(None),
                table_image: Mutex::new(None),
            })
        };
        tracing::info!(
            shards = maps.len(),
            layers,
            cache = ?size,
            "native expert kernels enabled, reading experts from GGUF"
        );
        let mut source = Self {
            device,
            n_embd,
            n_ff,
            maps,
            layers: parsed,
            cache,
            workspace: Mutex::new(Workspace::default()),
            routing: None,
            peer: OnceLock::new(),
        };
        if device_routing_enabled() {
            source.routing = Some(source.build_routing(experts)?);
        }
        Ok(source)
    }

    /// Sizes and fills the expert cache, hottest experts first, then
    /// opens the peer card's tier with the next hottest. Called once the
    /// model is loaded, so a cache sized from free memory sees what the
    /// rest of the model left.
    pub fn fill(&self) -> Result<()> {
        if let Some(cache) = &self.cache {
            let started = std::time::Instant::now();
            let budget = match cache.size {
                CacheSize::Off => 0,
                CacheSize::Fixed(mb) => mb << 20,
                CacheSize::Free => {
                    trim_default_pool(&self.device)?;
                    let (free, _) = result::mem_get_info().map_err(candle_err)?;
                    (free as u64).saturating_sub(IDLE_RESERVE_MB << 20)
                }
            };
            let main = self.device.cuda_stream();
            let filled = self.fill_items(cache, &cache.ranked, budget as usize, &main, true)?;
            main.synchronize().map_err(candle_err)?;
            let held = cache.arena.lock().map_err(candle_err)?.bytes();
            tracing::info!(
                filled,
                gib = format!("{:.2}", held as f64 / (1u64 << 30) as f64),
                size = ?cache.size,
                reserve_mb = IDLE_RESERVE_MB,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "VRAM expert cache filled"
            );
        }
        if self.routing.is_some() {
            let primary = self.device.cuda_stream().context().ordinal();
            match peer_device(primary) {
                Ok(device) => {
                    let ranked = self.cache.as_ref().map_or(&[][..], |c| &c.ranked[..]);
                    let peer = self.open_peer(device, ranked)?;
                    let _ = self.peer.set(peer);
                }
                Err(why) => tracing::info!(primary, reason = %why, "no peer expert tier"),
            }
        }
        Ok(())
    }

    /// Admits `items` in order, as far as `budget` bytes of segments go,
    /// growing the arena as needed. Each expert's copy is queued on
    /// `stream`, and with `write_table` its table write too (without, the
    /// caller writes the table). Returns how many were admitted.
    fn fill_items(
        &self,
        cache: &Cache,
        items: &[(u16, u16)],
        budget: usize,
        stream: &CudaStream,
        write_table: bool,
    ) -> candle_core::Result<usize> {
        let mut filled = 0;
        let mut staged: Vec<Vec<Upload>> = vec![Vec::new(); self.layers.len()];
        // Without per-expert table writes, which must follow their own
        // copy, the copies go to the driver in one call.
        let mut batch = (!write_table).then(CopyBatch::default);
        let admitted = (|| -> candle_core::Result<()> {
            for &(l, e) in items {
                let (l, e) = (l as usize, e as usize);
                if self.peer_holds(l, e) || cache.tier(l).contains(l as u32, e as u32) {
                    continue;
                }
                let class = cache.class_of[l];
                let slot = {
                    let mut arena = cache.arena.lock().map_err(candle_err)?;
                    loop {
                        if let Some(slot) = arena.take(class, (l as u32, e as u32)) {
                            break Some(slot);
                        }
                        let room = budget.saturating_sub(arena.bytes());
                        match arena.grow(class, room) {
                            Ok(0) => break None,
                            Ok(slots) => {
                                let tier = &cache.tiers[class];
                                let add = (slots * arena.slot_bytes(class)) as u64;
                                tier.set_capacity(tier.capacity_bytes() + add);
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    "the expert cache stops short of its budget"
                                );
                                break None;
                            }
                        }
                    }
                };
                let Some(slot) = slot else {
                    continue;
                };
                let expert =
                    self.slot_for(cache, l, e, slot, stream, write_table, batch.as_mut())?;
                if self.routing.is_none() {
                    staged[l].push(Upload {
                        expert: e,
                        address: slot.address,
                        in_arena: false,
                    });
                }
                let bytes = cache.slot_bytes(l);
                cache.tier(l).get_or_load(l as u32, e as u32, bytes, || {
                    Ok::<_, candle_core::Error>(expert)
                })?;
                filled += 1;
            }
            Ok(())
        })();
        // Queued even after an error: the experts admitted so far are in
        // the tier, and their slots must hold them.
        if let Some(batch) = batch {
            batch.queue(stream)?;
        }
        admitted?;
        if self.routing.is_none() {
            let mut workspace = self.workspace.lock().map_err(candle_err)?;
            for (l, pending) in staged.iter().enumerate() {
                self.stage_blobs(&mut workspace.staging, &self.layers[l], pending)?;
                self.device
                    .cuda_stream()
                    .synchronize()
                    .map_err(candle_err)?;
            }
        }
        Ok(filled)
    }

    /// Makes `slot` expert `e` of `layer`: with device routing, its copy
    /// from the pinned store is queued on `stream` (or added to `batch`,
    /// for the caller to queue), and with `write_table` its table write
    /// after it (without routing, the caller stages the blob).
    #[allow(clippy::too_many_arguments)]
    fn slot_for(
        &self,
        cache: &Cache,
        layer: usize,
        e: usize,
        slot: SlotRef,
        stream: &CudaStream,
        write_table: bool,
        batch: Option<&mut CopyBatch>,
    ) -> candle_core::Result<ExpertSlot> {
        let raw = stream.cu_stream() as *mut c_void;
        // Owned from here, so an error below returns the slot.
        let mut expert = ExpertSlot {
            address: slot.address,
            arena: cache.arena.clone(),
            slot,
            repoint: None,
        };
        if let Some(routing) = &self.routing {
            let blob = self.layers[layer].blob_bytes;
            // SAFETY: an offset inside the layer's pinned store.
            let src = unsafe { routing.store.layers[layer].0.add(e * blob) }.cast_const();
            match batch {
                // A table write queued now would land before the copy.
                Some(_) if write_table => {
                    candle_core::bail!("a batched expert copy cannot take its own table write")
                }
                Some(batch) => batch.push(slot.address, src.cast(), blob),
                None => {
                    // SAFETY: the source is the expert's pinned copy, the
                    // destination a slot of at least its size.
                    let status = unsafe {
                        ffi::neuron_strata_copy_to_device(
                            slot.address as *mut c_void,
                            src.cast(),
                            blob,
                            raw,
                        )
                    };
                    if status != 0 {
                        candle_core::bail!("expert copy failed with CUDA status {status}");
                    }
                }
            }
        }
        expert.repoint = if write_table {
            self.point_table_at(layer, e, slot.address, raw)?
        } else {
            self.repoint_for(layer, e)
        };
        Ok(expert)
    }

    /// The table write [`Self::point_table_at`] would undo, without
    /// making one.
    fn repoint_for(&self, layer: usize, expert: usize) -> Option<Repoint> {
        let routing = self.routing.as_ref()?;
        let experts = routing.table.len() / self.layers.len();
        Some(Repoint {
            entry: device_address(&routing.table) + ((layer * experts + expert) * 8) as u64,
            host: routing.store.layers[layer].1 + (expert * self.layers[layer].blob_bytes) as u64,
            device: self.device.clone(),
        })
    }

    /// Writes the whole routing table on `stream` from what the cache
    /// and the peer hold: a slot's address, the peer's sentinel, or the
    /// host copy. Only while nothing else writes the table: a refill,
    /// with admissions paused and the prompt path settled.
    fn write_table(&self, cache: &Cache, stream: &CudaStream) -> candle_core::Result<()> {
        let Some(routing) = &self.routing else {
            return Ok(());
        };
        let experts = routing.experts;
        let entries = self.layers.len() * experts;
        let mut image = cache.table_image.lock().map_err(candle_err)?;
        if image.is_none() {
            *image = Some(PinnedBuffer::new(entries * 8)?);
        }
        let buffer = image.as_ref().expect("allocated above");
        // SAFETY: the buffer holds `entries` u64, and the last copy from
        // it has finished: a refill starts only once the previous one has.
        let table = unsafe { std::slice::from_raw_parts_mut(buffer.ptr.cast::<u64>(), entries) };
        for (l, layer) in self.layers.iter().enumerate() {
            let host = routing.store.layers[l].1;
            for e in 0..experts {
                table[l * experts + e] = if self.peer_holds(l, e) {
                    PEER_SENTINEL
                } else {
                    host + (e * layer.blob_bytes) as u64
                };
            }
            for (e, slot) in cache.tier(l).entries(l as u32) {
                table[l * experts + e as usize] = slot.address;
            }
        }
        // SAFETY: the destination is the live table, `entries` long; the
        // source stays allocated and unwritten until the copy is done.
        let status = unsafe {
            ffi::neuron_strata_copy_to_device(
                device_address(&routing.table) as *mut c_void,
                buffer.ptr.cast_const().cast(),
                entries * 8,
                stream.cu_stream() as *mut c_void,
            )
        };
        if status != 0 {
            candle_core::bail!("routing table write failed with CUDA status {status}");
        }
        Ok(())
    }

    /// Gives the prompt path at least `bytes` of the cache's memory, the
    /// newest segments first (the coldest experts: the fill takes the
    /// hottest first and puts them in the oldest). Returns the bytes
    /// given, which may be less when the cache runs out. What is lent is
    /// refilled by [`Self::restore`].
    pub fn lend(&self, bytes: u64) -> candle_core::Result<u64> {
        let Some(cache) = &self.cache else {
            return Ok(0);
        };
        cache.settle()?;
        // Nothing queued may still read a slot about to be freed.
        self.device
            .cuda_stream()
            .synchronize()
            .map_err(candle_err)?;
        let mut lent = 0_u64;
        while lent < bytes {
            let Some(segment) = cache.arena.lock().map_err(candle_err)?.newest() else {
                break;
            };
            let tier = &cache.tiers[segment.class];
            for &(l, e) in &segment.experts {
                tier.remove(l, e);
            }
            tier.set_capacity(tier.capacity_bytes().saturating_sub(segment.bytes as u64));
            cache
                .lent
                .lock()
                .map_err(candle_err)?
                .extend(segment.experts.iter().copied());
            // The repoints just queued must land before a kernel reads the
            // table, which they do: they are on the stream the prompt runs on.
            let freed = cache
                .arena
                .lock()
                .map_err(candle_err)?
                .release(segment.id)
                .map_err(candle_err)?;
            lent += freed as u64;
        }
        Ok(lent)
    }

    /// Refills what [`Self::lend`] gave, as far as the card's free memory
    /// (less the idle reserve) allows. The copies run on their own
    /// stream; until they finish decode reads those experts from the host
    /// as before, and a prompt waits for them.
    pub fn restore(&self) -> candle_core::Result<()> {
        let Some(cache) = &self.cache else {
            return Ok(());
        };
        let lent = std::mem::take(&mut *cache.lent.lock().map_err(candle_err)?);
        if lent.is_empty() {
            return Ok(());
        }
        // A refill still running keeps the table image in use.
        cache.settle()?;
        let (high, now) = pool_high_water(&self.device)?;
        tracing::debug!(
            high_mb = high >> 20,
            now_mb = now >> 20,
            "device pool during the prompt"
        );
        let started = std::time::Instant::now();
        trim_default_pool(&self.device)?;
        let synced_ms = started.elapsed().as_millis() as u64;
        let (free, _) = result::mem_get_info().map_err(candle_err)?;
        let held = cache.arena.lock().map_err(candle_err)?.bytes();
        let mut budget = held + (free as u64).saturating_sub(IDLE_RESERVE_MB << 20) as usize;
        if let CacheSize::Fixed(mb) = cache.size {
            budget = budget.min((mb << 20) as usize);
        }
        // Hottest first: the last segment lent held the coldest.
        let items: Vec<(u16, u16)> = lent
            .iter()
            .rev()
            .map(|&(l, e)| (l as u16, e as u16))
            .collect();
        let filled = self.fill_items(cache, &items, budget, &cache.refill_stream, false)?;
        // After the copies, on their stream: an entry points at its slot
        // only once the slot is filled.
        self.write_table(cache, &cache.refill_stream)?;
        let event = cache.refill_stream.record_event(None).map_err(candle_err)?;
        *cache.refill.lock().map_err(candle_err)? = Some(event);
        tracing::info!(
            lent = lent.len(),
            filled,
            synced_ms,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "expert cache refill queued"
        );
        Ok(())
    }

    fn copy_blob(&self, layer: &Layer, expert: usize, dst: &mut [u8]) {
        let (gate, rest) = dst.split_at_mut(layer.gate.bytes);
        let (up, down) = rest.split_at_mut(layer.up.bytes);
        for (out, role) in [(gate, layer.gate), (up, layer.up), (down, layer.down)] {
            let start = role.offset + expert * role.bytes;
            out.copy_from_slice(&self.maps[role.shard][start..start + role.bytes]);
        }
    }

    /// Queues blob copies on the stream.
    ///
    /// The last batch's staging memory stays in use until the caller
    /// synchronizes. Neighbouring arena blobs are copied as one; slots
    /// are separate allocations even when their addresses adjoin, and a
    /// copy may not span two allocations.
    fn stage_blobs(
        &self,
        staging: &mut Option<PinnedBuffer>,
        layer: &Layer,
        items: &[Upload],
    ) -> candle_core::Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if let Some(routing) = &self.routing {
            // Every expert is already in page-locked memory: copy each
            // straight from there, with no staging pass and no file read.
            let index = self
                .layers
                .iter()
                .position(|l| std::ptr::eq(l, layer))
                .expect("a layer of this source");
            let base = routing.store.layers[index].0;
            let stream = self.device.cuda_stream().cu_stream() as *mut c_void;
            for item in items {
                // SAFETY: the source is the expert's pinned copy; the
                // destination is a live slot or arena range of its size.
                let status = unsafe {
                    ffi::neuron_strata_copy_to_device(
                        item.address as *mut c_void,
                        base.add(item.expert * layer.blob_bytes).cast(),
                        layer.blob_bytes,
                        stream,
                    )
                };
                if status != 0 {
                    candle_core::bail!("expert upload failed with CUDA status {status}");
                }
            }
            return Ok(());
        }
        if staging.is_none() {
            *staging = Some(PinnedBuffer::new(STAGING_BYTES)?);
        }
        let pinned = staging.as_ref().expect("allocated above");
        let stream = self.device.cuda_stream();
        let per_batch = pinned.len / layer.blob_bytes;
        for (b, batch) in items.chunks(per_batch).enumerate() {
            if b > 0 {
                stream.synchronize().map_err(candle_err)?;
            }
            // SAFETY: the stream has passed any earlier use of this
            // range, and the lock gives this call the only reference.
            let host = unsafe {
                std::slice::from_raw_parts_mut(pinned.ptr, batch.len() * layer.blob_bytes)
            };
            host.par_chunks_mut(layer.blob_bytes)
                .zip(batch.par_iter())
                .for_each(|(dst, item)| self.copy_blob(layer, item.expert, dst));
            let mut i = 0;
            while i < batch.len() {
                let mut run = 1;
                while batch[i].in_arena
                    && i + run < batch.len()
                    && batch[i + run].in_arena
                    && batch[i + run].address == batch[i].address + (run * layer.blob_bytes) as u64
                {
                    run += 1;
                }
                // SAFETY: both ranges are live for `run` blobs, and the
                // staging range is not rewritten before a synchronize.
                let status = unsafe {
                    ffi::neuron_strata_copy_to_device(
                        batch[i].address as *mut c_void,
                        host.as_ptr().add(i * layer.blob_bytes).cast(),
                        run * layer.blob_bytes,
                        stream.cu_stream() as *mut c_void,
                    )
                };
                if status != 0 {
                    candle_core::bail!("expert upload failed with CUDA status {status}");
                }
                i += run;
            }
        }
        Ok(())
    }

    /// Copies every expert into page-locked host memory the device can
    /// read, and points the table at those copies.
    fn build_routing(&self, experts: usize) -> candle_core::Result<DeviceRouting> {
        let started = std::time::Instant::now();
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut host_table = Vec::with_capacity(self.layers.len() * experts);
        let mut bytes_total = 0_usize;
        for layer in &self.layers {
            let bytes = layer.blob_bytes * experts;
            // SAFETY: returns null or `bytes` of mapped host memory.
            let ptr = unsafe { ffi::neuron_strata_host_alloc_mapped(bytes) }.cast::<u8>();
            if ptr.is_null() {
                candle_core::bail!(
                    "cannot pin {bytes} bytes of host memory for the expert store \
                     (raise LimitMEMLOCK, or set NEURON_EXPERT_DEVICE_ROUTING=0)"
                );
            }
            // SAFETY: as allocated just above.
            let device = unsafe { ffi::neuron_strata_host_device_ptr(ptr.cast()) };
            layers.push((ptr, device));
            if device == 0 {
                candle_core::bail!("the device cannot address the pinned expert store");
            }
            // SAFETY: `ptr` is `bytes` long and only this call holds it.
            let host = unsafe { std::slice::from_raw_parts_mut(ptr, bytes) };
            host.par_chunks_mut(layer.blob_bytes)
                .enumerate()
                .for_each(|(e, dst)| self.copy_blob(layer, e, dst));
            host_table.extend((0..experts).map(|e| device + (e * layer.blob_bytes) as u64));
            bytes_total += bytes;
        }
        let store = HostStore { layers };
        // SAFETY: written in full by the copy below.
        let mut table = unsafe { self.device.alloc::<u64>(host_table.len())? };
        self.device.memcpy_htod(&host_table, &mut table)?;
        // SAFETY: as above.
        let mut host_table_d = unsafe { self.device.alloc::<u64>(host_table.len())? };
        self.device.memcpy_htod(&host_table, &mut host_table_d)?;
        let mut pending = Vec::with_capacity(self.layers.len());
        pending.resize_with(self.layers.len(), || Mutex::new(None));
        let admit_per_layer = std::env::var("NEURON_EXPERT_ADMIT_PER_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let decayed =
            (std::env::var("NEURON_EXPERT_ADMIT").as_deref() == Ok("decayed")).then(|| {
                let mut policy = super::tier_policy::DecayedPolicy::default();
                if let Some(n) = std::env::var("NEURON_EXPERT_SWAPS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                {
                    policy.max_swaps = n;
                }
                Mutex::new(Decayed {
                    policy,
                    usage: vec![0.0; self.layers.len() * experts],
                    steps: 0,
                })
            });
        tracing::info!(
            gib = format!("{:.1}", bytes_total as f64 / (1u64 << 30) as f64),
            elapsed_ms = started.elapsed().as_millis() as u64,
            admit_per_layer,
            admission = if decayed.is_some() { "decayed" } else { "lru" },
            "expert host store pinned; decode routes on the device"
        );
        Ok(DeviceRouting {
            store,
            table,
            host_table: host_table_d,
            pending,
            admit_per_layer,
            decayed,
            experts,
            workspace: Mutex::new(Workspace::default()),
            max_blob_bytes: self.layers.iter().map(|l| l.blob_bytes).max().unwrap_or(0),
            max_rows: std::sync::atomic::AtomicUsize::new(TIER_ADMIT_MAX_ROWS),
        })
    }

    /// Bounds routed launches to `rows` rows, sizing their buffers to
    /// match (#433): at 16 rows the decode arena holds 160 experts, half
    /// a gigabyte a single-row decode never touches. Before the first
    /// launch, since a captured step holds the buffers' addresses.
    pub fn limit_routed_rows(&self, rows: usize) -> candle_core::Result<()> {
        let Some(routing) = &self.routing else {
            return Ok(());
        };
        let rows = rows.clamp(1, TIER_ADMIT_MAX_ROWS);
        routing
            .max_rows
            .store(rows, std::sync::atomic::Ordering::Relaxed);
        // Whatever a launch sized already goes; the next sizes it again.
        *routing.workspace.lock().map_err(candle_err)? = Workspace::default();
        Ok(())
    }

    /// Fills a peer tier on `device` with the hottest experts the primary
    /// tier lacks, as many as fit beside the reserve, and marks them in the
    /// primary's table so its route kernel leaves them to the peer.
    fn open_peer(&self, device: usize, ranked: &[(u16, u16)]) -> candle_core::Result<Peer> {
        let routing = self.routing.as_ref().expect("checked by the caller");
        let started = std::time::Instant::now();
        let layers = self.layers.len();
        let experts = routing.experts;
        let max_entries = routing.max_rows.load(std::sync::atomic::Ordering::Relaxed) * PEER_MAX_K;
        let gu: Vec<i32> = self.layers.iter().map(|l| l.gu_type).collect();
        let dn: Vec<i32> = self.layers.iter().map(|l| l.d_type).collect();
        let blob: Vec<u64> = self.layers.iter().map(|l| l.blob_bytes as u64).collect();
        // SAFETY: the three arrays hold one entry per layer.
        let handle = unsafe {
            ffi::neuron_peer_open(
                device as i32,
                layers as i32,
                experts as i32,
                max_entries as i32,
                self.n_embd as i64,
                self.n_ff as i64,
                gu.as_ptr(),
                dn.as_ptr(),
                blob.as_ptr(),
            )
        };
        if handle.is_null() {
            candle_core::bail!("cannot open an expert tier on CUDA device {device}");
        }
        let mut peer = Peer {
            handle,
            device,
            held: vec![false; layers * experts],
            experts,
            owner: self.device.alloc_zeros::<i32>(max_entries)?,
        };
        // SAFETY: a query on a device the open above has initialised.
        let free = unsafe { ffi::neuron_peer_free_bytes(device as i32) } as u64;
        let card = super::tier_policy::PeerCandidate {
            ordinal: device,
            free,
            total: {
                let (mut major, mut minor, mut total) = (0, 0, 0usize);
                // SAFETY: three out-pointers to locals.
                unsafe {
                    ffi::neuron_device_props(device as i32, &mut major, &mut minor, &mut total)
                };
                total as u64
            },
        };
        let reserve = peer_reserve();
        let reserve_mb =
            reserve.unwrap_or(card.total / super::tier_policy::PEER_RESERVE_SHARE) >> 20;
        let budget = super::tier_policy::peer_budget(&card, reserve);
        let primary: Vec<Vec<u32>> = match &self.cache {
            Some(cache) => (0..layers).map(|l| cache.held(l)).collect(),
            None => vec![Vec::new(); layers],
        };
        let blob_bytes: Vec<usize> = self.layers.iter().map(|l| l.blob_bytes).collect();
        let plan = super::tier_policy::plan_peer(ranked, experts, &blob_bytes, budget, |l, e| {
            primary[l].contains(&(e as u32))
        });
        for (l, ids) in plan.iter().enumerate() {
            // SAFETY: `ids` are experts of this layer, and the store holds
            // the layer's experts in order, `blob_bytes` apart.
            let status = unsafe {
                ffi::neuron_peer_load_layer(
                    handle,
                    l as i32,
                    ids.as_ptr(),
                    ids.len() as i32,
                    routing.store.layers[l].0.cast(),
                )
            };
            if status != 0 {
                candle_core::bail!("peer tier: layer {l} failed to load with status {status}");
            }
            for &e in ids {
                peer.held[l * experts + e as usize] = true;
            }
        }
        // The primary's table: the peer's experts get the sentinel.
        let mut table = self.device.clone_dtoh(&routing.table)?;
        for (entry, held) in table.iter_mut().zip(&peer.held) {
            if *held {
                *entry = PEER_SENTINEL;
            }
        }
        let stream = self.device.cuda_stream();
        // SAFETY: the destination is the live table, `table.len()` entries
        // long, and the source outlives the copy: the stream is waited on
        // below. This runs at load, before any step reads the table.
        let status = unsafe {
            ffi::neuron_strata_copy_to_device(
                device_address(&routing.table) as *mut c_void,
                table.as_ptr().cast(),
                table.len() * 8,
                stream.cu_stream() as *mut c_void,
            )
        };
        if status != 0 {
            candle_core::bail!("peer tier: table update failed with CUDA status {status}");
        }
        stream.synchronize().map_err(candle_err)?;
        // SAFETY: a pure query of the open handle.
        let (held, bytes) = unsafe {
            (
                ffi::neuron_peer_held(handle),
                ffi::neuron_peer_bytes(handle),
            )
        };
        tracing::info!(
            device,
            held,
            gib = format!("{:.1}", bytes as f64 / (1u64 << 30) as f64),
            free_gib = format!("{:.1}", free as f64 / (1u64 << 30) as f64),
            reserve_mb,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "peer expert tier filled; its experts decode there"
        );
        Ok(peer)
    }

    /// Layer `layer`'s experts as the native prefill (#428) reads them.
    /// Needs device routing, whose pinned host store the experts the
    /// tier does not hold are streamed from.
    pub fn prefill_layer(&self, layer: usize) -> Result<PrefillLayer> {
        let routing = self.routing.as_ref().context(
            "the native prefill needs device routing (NEURON_EXPERT_DEVICE_ROUTING=0 turns it off)",
        )?;
        let l = self.layers.get(layer).context("no such expert layer")?;
        if let Some(cache) = &self.cache {
            // A refilled expert is readable once its copy has landed.
            cache.settle()?;
        }
        let mut held = Vec::new();
        let resident = (0..routing.experts)
            .map(|e| {
                let slot = self
                    .cache
                    .as_ref()
                    .and_then(|c| c.tier(layer).peek(layer as u32, e as u32))?;
                let address = slot.address;
                held.push(slot);
                Some(address)
            })
            .collect();
        Ok(PrefillLayer {
            layer,
            gu_type: l.gu_type,
            d_type: l.d_type,
            gu_row: l.gate.bytes / self.n_ff,
            d_row: l.down.bytes / self.n_embd,
            up_off: l.gate.bytes,
            down_off: l.gate.bytes + l.up.bytes,
            blob_bytes: l.blob_bytes,
            resident,
            host: routing.store.layers[layer].0.cast_const(),
            peer: self
                .peer
                .get()
                .filter(|_| peer_prefill_enabled())
                .map(|p| PeerShare {
                    handle: p.handle,
                    held: (0..routing.experts).map(|e| p.holds(layer, e)).collect(),
                }),
            _held: held,
        })
    }

    /// The largest expert blob of any layer.
    pub fn max_blob_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.blob_bytes).max().unwrap_or(0)
    }

    /// How many experts a layer has on the card on average, in the cache
    /// or on the peer: the ones a prompt does not stream.
    pub fn resident_per_layer(&self) -> f64 {
        let layers = self.layers.len();
        if layers == 0 {
            return 0.0;
        }
        let cached: usize = self
            .cache
            .as_ref()
            .map_or(0, |c| (0..layers).map(|l| c.held(l).len()).sum());
        let peer: usize = match (self.peer.get(), &self.routing) {
            (Some(_), Some(routing)) => (0..layers)
                .map(|l| {
                    (0..routing.experts)
                        .filter(|&e| self.peer_holds(l, e))
                        .count()
                })
                .sum(),
            _ => 0,
        };
        (cached + peer) as f64 / layers as f64
    }

    /// Points `layer`/`expert`'s table entry at `address` (queued on
    /// `stream`), and returns how to point it back. `None` without device
    /// routing.
    fn point_table_at(
        &self,
        layer: usize,
        expert: usize,
        address: u64,
        stream: *mut c_void,
    ) -> candle_core::Result<Option<Repoint>> {
        let Some(routing) = &self.routing else {
            return Ok(None);
        };
        let experts = routing.table.len() / self.layers.len();
        let entry = device_address(&routing.table) + ((layer * experts + expert) * 8) as u64;
        let host = routing.store.layers[layer].1 + (expert * self.layers[layer].blob_bytes) as u64;
        // SAFETY: `entry` is inside the live table.
        let status = unsafe { ffi::neuron_strata_table_set(entry as *mut u64, address, stream) };
        if status != 0 {
            candle_core::bail!("table write failed with CUDA status {status}");
        }
        Ok(Some(Repoint {
            entry,
            host,
            device: self.device.clone(),
        }))
    }

    /// Lets the tier learn from `layer`'s previous device-routed step:
    /// counts its uses and admits up to `admit_per_layer` misses, each a
    /// queued copy from the host store and a table write.
    pub fn adapt(&self, layer_index: usize) -> candle_core::Result<()> {
        let (Some(routing), Some(cache)) = (&self.routing, &self.cache) else {
            return Ok(());
        };
        let mut guard = routing.pending[layer_index].lock().map_err(candle_err)?;
        let Some(pending) = guard.as_mut().filter(|p| p.recorded) else {
            return Ok(());
        };
        pending.recorded = false;
        // A refill's slots must not be evicted or reused while its copies
        // run; decode learns again once it is done.
        if cache.refilling() {
            return Ok(());
        }
        let tier = cache.tier(layer_index);
        // SAFETY: the copy above wrote `entries` ids, and the next copy
        // into this buffer is only queued after this read.
        let ids =
            unsafe { std::slice::from_raw_parts(pending.ids.ptr.cast::<u32>(), pending.entries) };
        if let Some(decayed) = &routing.decayed {
            let mut d = decayed.lock().map_err(candle_err)?;
            let base = layer_index * routing.experts;
            for &e in ids {
                if self.peer_holds(layer_index, e as usize) {
                    continue;
                }
                if let Some(c) = d.usage.get_mut(base + e as usize) {
                    *c += 1.0;
                }
            }
            drop(guard);
            if layer_index + 1 == self.layers.len() {
                d.steps += 1;
                if d.steps.is_multiple_of(d.policy.every.max(1)) {
                    self.swap_round(&mut d, routing.experts, cache)?;
                }
            }
            return Ok(());
        }
        let mut used: Vec<u32> = ids.to_vec();
        used.sort_unstable();
        used.dedup();
        drop(guard);

        let mut admitted = 0;
        for e in used {
            let e = e as usize;
            if self.peer_holds(layer_index, e) {
                continue;
            }
            if tier.hit(layer_index as u32, e as u32) {
                continue;
            }
            if admitted >= routing.admit_per_layer {
                // A miss over the budget still counts.
                tier.touch(layer_index as u32, e as u32);
                continue;
            }
            admitted += 1;
            self.admit(cache, layer_index, e)?;
        }
        Ok(())
    }

    fn peer_holds(&self, layer: usize, expert: usize) -> bool {
        self.peer.get().is_some_and(|p| p.holds(layer, expert))
    }

    /// Admits expert `e` of `layer`, evicting its size class's least
    /// recently used to make room. The copy from the pinned store and the
    /// table write are queued on the decode stream. Returns whether it
    /// was admitted: not when no slot came free.
    fn admit(&self, cache: &Cache, layer: usize, e: usize) -> candle_core::Result<bool> {
        let bytes = cache.slot_bytes(layer);
        let main = self.device.cuda_stream();
        let out = cache.tier(layer).get_or_load(
            layer as u32,
            e as u32,
            bytes,
            || -> Result<_, AdmitError> {
                let slot = cache
                    .arena
                    .lock()
                    .map_err(|err| AdmitError::Cuda(candle_err(err)))?
                    .take(cache.class_of[layer], (layer as u32, e as u32))
                    .ok_or(AdmitError::NoSlot)?;
                Ok(self.slot_for(cache, layer, e, slot, &main, true, None)?)
            },
        );
        match out {
            Ok(_) => Ok(true),
            Err(AdmitError::NoSlot) => Ok(false),
            Err(AdmitError::Cuda(err)) => Err(err),
        }
    }

    /// One round of decayed-count admission: plan from the counts so far,
    /// decay them, and carry out the swaps (each victim's table entry goes
    /// back to its host copy before its slot's bytes are reused).
    fn swap_round(
        &self,
        d: &mut Decayed,
        experts: usize,
        cache: &Cache,
    ) -> candle_core::Result<()> {
        let swaps = super::tier_policy::plan_swaps(&d.policy, &d.usage, experts, |l| cache.held(l));
        let decay = d.policy.decay;
        d.usage.iter_mut().for_each(|c| *c *= decay);
        for swap in swaps {
            if !cache.tier(swap.layer).remove(swap.layer as u32, swap.evict) {
                continue;
            }
            self.admit(cache, swap.layer, swap.admit as usize)?;
        }
        Ok(())
    }

    /// A decode-sized layer from routing left on the device: the group
    /// arrays are built there from the table, the grouped kernel reads
    /// resident experts from VRAM and the rest from the host store, and
    /// nothing waits on the device (#425).
    fn forward_layer_device(
        &self,
        layer_index: usize,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
    ) -> candle_core::Result<Tensor> {
        let (rows, hidden) = xs.dims2()?;
        let entries = rows * k;
        self.adapt(layer_index)?;
        let ids = ids.to_dtype(DType::U32)?.contiguous()?;
        let weights = weights.to_dtype(DType::F32)?.contiguous()?;
        let x = xs.to_dtype(DType::F32)?.contiguous()?;
        // SAFETY: written in full by the route kernel.
        let w_route = unsafe { self.device.alloc::<f32>(entries)? };
        // SAFETY: written in full by the expert kernel.
        let out = unsafe { self.device.alloc::<f32>(entries * hidden)? };
        let stream = self.device.cuda_stream().cu_stream() as *mut c_void;
        self.launch_routed(
            layer_index,
            tensor_address::<f32>(&x)?,
            None,
            Route::Ids {
                ids: tensor_address::<u32>(&ids)?,
                weights: tensor_address::<f32>(&weights)?,
            },
            rows,
            k,
            device_address(&out),
            device_address(&w_route),
            stream,
        )?;
        self.record_usage(layer_index, tensor_address::<u32>(&ids)?, entries)?;

        let out = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, self.device.clone())),
            (rows, k, hidden),
        ));
        let w_route = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(w_route, self.device.clone())),
            (rows, k, 1),
        ));
        out.broadcast_mul(&w_route)?.sum(1)
    }

    /// The routed experts of one device-routed layer, over device
    /// pointers: `x` is `(rows, n_embd)` f32, `ids` `(rows, k)` 32-bit
    /// expert ids and `weights` `(rows, k)` f32. Writes `parts`
    /// `(rows, k, n_embd)` f32, each token's outputs ordered by ascending
    /// expert id, and `w_route` `(rows, k)`, the weights in that order.
    ///
    /// Once its buffers exist (first call) this allocates nothing and
    /// does not wait, so it can be captured. It does not adapt the tier:
    /// the caller does that between steps.
    ///
    /// `x_q8`, when given, is `x` already in q8_1 (the shared expert's
    /// input is the same activation), so it is not quantized twice.
    /// [`Route::Logits`] routes one token from the router's logits in the
    /// same launch that plans the groups, and records the ids for the
    /// tier itself: the caller skips [`Self::record_usage`].
    #[allow(clippy::too_many_arguments)]
    pub fn launch_routed(
        &self,
        layer_index: usize,
        x: u64,
        x_q8: Option<u64>,
        route: Route,
        rows: usize,
        k: usize,
        parts: u64,
        w_route: u64,
        stream: *mut c_void,
    ) -> candle_core::Result<()> {
        let (ids, weights) = match route {
            Route::Ids { ids, weights } => (ids, weights),
            Route::Logits { ids, weights, .. } => {
                if rows != 1 {
                    candle_core::bail!("routing from logits takes one token, got {rows}");
                }
                (ids, weights)
            }
        };
        let routing = self
            .routing
            .as_ref()
            .ok_or_else(|| candle_err("device routing is not enabled"))?;
        let max_rows = routing.max_rows.load(std::sync::atomic::Ordering::Relaxed);
        if rows > max_rows {
            candle_core::bail!("device routing takes at most {max_rows} rows, got {rows}");
        }
        let layer = &self.layers[layer_index];
        let hidden = self.n_embd;
        let entries = rows * k;
        let experts = routing.table.len() / self.layers.len();

        let mut workspace = routing.workspace.lock().map_err(candle_err)?;
        let ws = &mut *workspace;
        let cap_groups = entries.min(experts);
        // Sized for the largest batch this path takes, once, so nothing
        // here is reallocated under a captured step.
        let max_entries = max_rows * k;
        let max_groups = max_entries.min(experts);
        ensure_capacity(&self.device, &mut ws.grp_ptr, max_groups)?;
        ensure_capacity(&self.device, &mut ws.grp_start, max_groups + 1)?;
        ensure_capacity(&self.device, &mut ws.n_groups, 1)?;
        ensure_capacity(&self.device, &mut ws.ent_dst, max_entries)?;
        ensure_capacity(&self.device, &mut ws.ent_tok, max_entries)?;
        ensure_capacity(&self.device, &mut ws.miss_src, max_groups)?;
        ensure_capacity(&self.device, &mut ws.n_miss, 1)?;
        // A miss is copied into the arena by the gather below, so the
        // expert kernel reads VRAM only: reading host memory from the
        // kernel itself is latency-bound at decode's few warps.
        ensure_capacity(
            &self.device,
            &mut ws.arena,
            max_groups * routing.max_blob_bytes,
        )?;
        ensure_capacity(
            &self.device,
            &mut ws.q8,
            max_rows * (hidden / Q8_1_BLOCK_VALUES) * Q8_1_BLOCK_BYTES,
        )?;
        // SAFETY: a pure function of its integer arguments.
        let scratch_bytes = unsafe {
            ffi::neuron_strata_expert_scratch_bytes(max_entries as i64, self.n_ff as i64)
        };
        ensure_capacity(&self.device, &mut ws.scratch, scratch_bytes)?;

        let table_row = device_address(&routing.table) + (layer_index * experts * 8) as u64;
        let host_row = device_address(&routing.host_table) + (layer_index * experts * 8) as u64;
        let arena = device_address(ws.arena.as_ref().expect("allocated"));
        let miss_src = device_address(ws.miss_src.as_ref().expect("allocated"));
        let n_miss = device_address(ws.n_miss.as_ref().expect("allocated"));
        let q8 = device_address(ws.q8.as_ref().expect("allocated"));
        let (skip, owner) = match self.peer.get() {
            Some(peer) => (PEER_SENTINEL, device_address(&peer.owner)),
            None => (NO_SKIP, 0),
        };
        let grp_ptr = device_address(ws.grp_ptr.as_ref().expect("allocated"));
        let grp_start = device_address(ws.grp_start.as_ref().expect("allocated"));
        let n_groups = device_address(ws.n_groups.as_ref().expect("allocated"));
        let ent_dst = device_address(ws.ent_dst.as_ref().expect("allocated"));
        let ent_tok = device_address(ws.ent_tok.as_ref().expect("allocated"));
        if let Route::Logits { logits, .. } = route {
            let usage = self.usage_slot(layer_index, entries)?.unwrap_or(0);
            // SAFETY: `logits` holds the layer's `experts` router logits,
            // `ids` and `weights` room for `k` each, `usage` is null or
            // `k` words of mapped host memory, and the rest are the
            // workspace sized above; all on the one stream.
            let status = unsafe {
                ffi::neuron_strata_route_plan_one(
                    logits as *const f32,
                    experts as i32,
                    k as i32,
                    ids as *mut i32,
                    weights as *mut f32,
                    table_row as *const u64,
                    host_row as *const u64,
                    arena,
                    layer.blob_bytes as u64,
                    skip,
                    grp_ptr as *mut u64,
                    grp_start as *mut i32,
                    n_groups as *mut i32,
                    ent_dst as *mut i32,
                    ent_tok as *mut i32,
                    w_route as *mut f32,
                    miss_src as *mut u64,
                    n_miss as *mut i32,
                    owner as *mut i32,
                    usage as *mut u32,
                    stream,
                )
            };
            if status != 0 {
                candle_core::bail!("route-and-plan kernel failed with status {status}");
            }
        }
        if let Some(peer) = self.peer.get() {
            if entries > max_rows * PEER_MAX_K {
                candle_core::bail!("the peer tier takes at most {PEER_MAX_K} experts per token");
            }
            // SAFETY: `x`, `ids` and `weights` hold `rows` tokens on this
            // device, ready on `stream`.
            let status = unsafe {
                ffi::neuron_peer_launch(
                    peer.handle,
                    layer_index as i32,
                    x as *const f32,
                    ids as *const u32,
                    weights as *const f32,
                    rows as i32,
                    k as i32,
                    stream,
                )
            };
            if status != 0 {
                candle_core::bail!(
                    "peer expert launch on device {} failed with status {status}",
                    peer.device
                );
            }
        }
        // SAFETY: every pointer is a live device allocation sized above or
        // by the caller, and every kernel is ordered on the one stream.
        unsafe {
            if let Route::Ids { .. } = route {
                let status = ffi::neuron_strata_route_groups(
                    ids as *const u32,
                    weights as *const f32,
                    rows as i32,
                    k as i32,
                    table_row as *const u64,
                    host_row as *const u64,
                    arena,
                    layer.blob_bytes as u64,
                    experts as i32,
                    skip,
                    grp_ptr as *mut u64,
                    grp_start as *mut i32,
                    n_groups as *mut i32,
                    ent_dst as *mut i32,
                    ent_tok as *mut i32,
                    w_route as *mut f32,
                    miss_src as *mut u64,
                    n_miss as *mut i32,
                    owner as *mut i32,
                    stream,
                );
                if status != 0 {
                    candle_core::bail!("route kernel failed with status {status}");
                }
            }
            let status = ffi::neuron_strata_gather_blobs(
                miss_src as *const u64,
                n_miss as *const i32,
                cap_groups as i32,
                arena,
                layer.blob_bytes as u64,
                stream,
            );
            if status != 0 {
                candle_core::bail!("miss gather failed with status {status}");
            }
            let q8 = match x_q8 {
                Some(q8) => q8,
                None => {
                    ffi::neuron_strata_quantize_q8_1(
                        x as *const f32,
                        rows as i64,
                        hidden as i64,
                        q8 as *mut c_void,
                        stream,
                    );
                    let status = ffi::neuron_strata_last_error();
                    if status != 0 {
                        candle_core::bail!(
                            "expert activation quantize failed with CUDA status {status}"
                        );
                    }
                    q8
                }
            };
            ffi::neuron_strata_expert_grouped(
                layer.gu_type,
                layer.d_type,
                self.n_embd as i64,
                self.n_ff as i64,
                grp_ptr as *const u64,
                grp_start as *const i32,
                n_groups as *const i32,
                ent_dst as *const i32,
                ent_tok as *const i32,
                cap_groups as i64,
                entries as i64,
                q8 as *const c_void,
                device_address(ws.scratch.as_ref().expect("allocated")) as *mut c_void,
                parts as *mut f32,
                stream,
            );
            let status = ffi::neuron_strata_last_error();
            if status != 0 {
                candle_core::bail!("grouped expert kernel failed with CUDA status {status}");
            }
            if let Some(peer) = self.peer.get() {
                let status = ffi::neuron_peer_join(
                    peer.handle,
                    owner as *const i32,
                    parts as *mut f32,
                    rows as i32,
                    k as i32,
                    stream,
                );
                if status != 0 {
                    candle_core::bail!("peer expert join failed with status {status}");
                }
            }
        }
        Ok(())
    }

    /// Queues this step's ids for the host, for `adapt` to read next
    /// time the layer runs. `ids` is `entries` 32-bit ids on the device.
    pub fn record_usage(
        &self,
        layer_index: usize,
        ids: u64,
        entries: usize,
    ) -> candle_core::Result<()> {
        let Some(dst) = self.usage_slot(layer_index, entries)? else {
            return Ok(());
        };
        let stream = self.device.cuda_stream().cu_stream() as *mut c_void;
        // SAFETY: the buffer holds `entries` ids and is not read until the
        // step has been waited on.
        let status = unsafe {
            ffi::neuron_strata_copy_words(
                dst as *mut u32,
                ids as *const u32,
                entries as i32,
                stream,
            )
        };
        if status != 0 {
            candle_core::bail!("expert usage copy failed with CUDA status {status}");
        }
        Ok(())
    }

    /// The device address this step's `entries` ids go to for `adapt`,
    /// marked as written; `None` when the tier does not count usage. The
    /// caller queues the write on the step's stream.
    fn usage_slot(&self, layer_index: usize, entries: usize) -> candle_core::Result<Option<u64>> {
        let (Some(routing), Some(_)) = (&self.routing, &self.cache) else {
            return Ok(None);
        };
        let mut guard = routing.pending[layer_index].lock().map_err(candle_err)?;
        if guard.as_ref().is_none_or(|p| p.ids.len < entries) {
            // Sized once for the largest batch: a captured step writes
            // this address on every replay.
            *guard = Some(Pending {
                ids: MappedIds::new((TIER_ADMIT_MAX_ROWS * 64).max(entries))?,
                entries: 0,
                recorded: false,
            });
        }
        let pending = guard.as_mut().expect("set above");
        pending.entries = entries;
        pending.recorded = true;
        Ok(Some(pending.ids.device))
    }

    /// After a captured step's replay: the usage copies it queued are
    /// the ones its capture recorded, so mark them for `adapt`.
    pub fn usage_replayed(&self, layer_index: usize) {
        if let Some(routing) = &self.routing
            && let Ok(mut guard) = routing.pending[layer_index].lock()
            && let Some(pending) = guard.as_mut()
        {
            pending.recorded = true;
        }
    }

    fn forward_layer(
        &self,
        layer_index: usize,
        xs: &Tensor,
        tokens_for: &[Vec<u32>],
        weights_for: &[Vec<f32>],
        k: usize,
    ) -> candle_core::Result<Tensor> {
        let started = std::time::Instant::now();
        let layer = &self.layers[layer_index];
        let (rows, hidden) = xs.dims2()?;
        if hidden != self.n_embd {
            candle_core::bail!(
                "activations are {hidden} wide, experts take {}",
                self.n_embd
            );
        }
        let entries = rows * k;
        let active: Vec<usize> = (0..tokens_for.len())
            .filter(|&e| !tokens_for[e].is_empty())
            .collect();
        let admit = rows <= TIER_ADMIT_MAX_ROWS;

        let mut workspace = self.workspace.lock().map_err(candle_err)?;
        let ws = &mut *workspace;

        // Resolve every active expert to a device address.
        let mut held = Vec::with_capacity(active.len());
        let mut addresses = vec![0_u64; active.len()];
        let mut misses = Vec::new();
        let mut uploads: Vec<Upload> = Vec::new();
        for (g, &e) in active.iter().enumerate() {
            let slot = match &self.cache {
                Some(cache) if admit => {
                    let bytes = cache.slot_bytes(layer_index);
                    let main = self.device.cuda_stream();
                    let loaded = cache.tier(layer_index).get_or_load(
                        layer_index as u32,
                        e as u32,
                        bytes,
                        || -> Result<_, AdmitError> {
                            let slot = cache
                                .arena
                                .lock()
                                .map_err(|err| AdmitError::Cuda(candle_err(err)))?
                                .take(cache.class_of[layer_index], (layer_index as u32, e as u32))
                                .ok_or(AdmitError::NoSlot)?;
                            // With device routing the copy is queued here;
                            // without, `stage_blobs` fills it before the launch.
                            let expert =
                                self.slot_for(cache, layer_index, e, slot, &main, true, None)?;
                            if self.routing.is_none() {
                                uploads.push(Upload {
                                    expert: e,
                                    address: slot.address,
                                    in_arena: false,
                                });
                            }
                            Ok(expert)
                        },
                    );
                    match loaded {
                        Ok(slot) => Some(slot),
                        Err(AdmitError::NoSlot) => None,
                        Err(AdmitError::Cuda(err)) => return Err(err),
                    }
                }
                Some(cache) => cache.tier(layer_index).peek(layer_index as u32, e as u32),
                None => None,
            };
            match slot {
                Some(slot) => {
                    addresses[g] = slot.address;
                    held.push(slot);
                }
                None => misses.push((g, e)),
            }
        }
        let resolved = started.elapsed();
        if !misses.is_empty() {
            ensure_capacity(&self.device, &mut ws.arena, misses.len() * layer.blob_bytes)?;
            let arena_address = device_address(ws.arena.as_ref().expect("allocated above"));
            for (i, &(g, e)) in misses.iter().enumerate() {
                let address = arena_address + (i * layer.blob_bytes) as u64;
                addresses[g] = address;
                uploads.push(Upload {
                    expert: e,
                    address,
                    in_arena: true,
                });
            }
        }
        self.stage_blobs(&mut ws.staging, layer, &uploads)?;
        let streamed = started.elapsed();

        // Each token writes its k outputs side by side, so the mix below
        // is one multiply and one sum rather than a scatter.
        let mut grp_start = Vec::with_capacity(active.len() + 1);
        let mut ent_dst = Vec::with_capacity(entries);
        let mut ent_tok = Vec::with_capacity(entries);
        let mut weights = vec![0_f32; entries];
        let mut rank = vec![0_usize; rows];
        for &e in &active {
            grp_start.push(ent_dst.len() as i32);
            for (&token, &weight) in tokens_for[e].iter().zip(&weights_for[e]) {
                let token = token as usize;
                let dst = token * k + rank[token];
                rank[token] += 1;
                ent_dst.push(dst as i32);
                ent_tok.push(token as i32);
                weights[dst] = weight;
            }
        }
        grp_start.push(ent_dst.len() as i32);
        if ent_dst.len() != entries || rank.iter().any(|&r| r != k) {
            candle_core::bail!("routing did not give every token {k} experts");
        }

        let grp_ptr = upload(&self.device, &mut ws.grp_ptr, &addresses)?;
        let grp_start_ptr = upload(&self.device, &mut ws.grp_start, &grp_start)?;
        let n_groups = upload(&self.device, &mut ws.n_groups, &[active.len() as i32])?;
        let ent_dst_ptr = upload(&self.device, &mut ws.ent_dst, &ent_dst)?;
        let ent_tok_ptr = upload(&self.device, &mut ws.ent_tok, &ent_tok)?;
        ensure_capacity(
            &self.device,
            &mut ws.q8,
            rows * (hidden / Q8_1_BLOCK_VALUES) * Q8_1_BLOCK_BYTES,
        )?;
        // SAFETY: a pure function of its integer arguments.
        let scratch_bytes =
            unsafe { ffi::neuron_strata_expert_scratch_bytes(entries as i64, self.n_ff as i64) };
        ensure_capacity(&self.device, &mut ws.scratch, scratch_bytes)?;

        let prepared = started.elapsed();
        let x = xs.to_dtype(DType::F32)?.contiguous()?;
        let (storage, x_layout) = x.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            candle_core::bail!("native experts need activations on the GPU");
        };
        let x_slice = storage.as_cuda_slice::<f32>()?;
        let x_ptr = x_slice
            .slice(x_layout.start_offset()..)
            .device_ptr(x_slice.stream())
            .0 as *const f32;

        // SAFETY: the kernel writes `entries * hidden` values.
        let out = unsafe { self.device.alloc::<f32>(entries * hidden)? };
        let stream = self.device.cuda_stream().cu_stream() as *mut c_void;
        // SAFETY: every pointer is a live device allocation sized above
        // and owned for the call. `held` keeps tier slots alive until
        // the synchronize below, including any evicted while resolving.
        unsafe {
            let q8 = device_address(ws.q8.as_ref().expect("allocated")) as *mut c_void;
            ffi::neuron_strata_quantize_q8_1(x_ptr, rows as i64, hidden as i64, q8, stream);
            ffi::neuron_strata_expert_grouped(
                layer.gu_type,
                layer.d_type,
                self.n_embd as i64,
                self.n_ff as i64,
                grp_ptr as *const u64,
                grp_start_ptr as *const i32,
                n_groups as *const i32,
                ent_dst_ptr as *const i32,
                ent_tok_ptr as *const i32,
                active.len() as i64,
                entries as i64,
                q8 as *const c_void,
                device_address(ws.scratch.as_ref().expect("allocated")) as *mut c_void,
                device_address(&out) as *mut f32,
                stream,
            );
        }
        self.device
            .cuda_stream()
            .synchronize()
            .map_err(candle_err)?;
        drop(held);
        if timing_enabled() {
            let finished = started.elapsed();
            tracing::info!(
                layer = layer_index,
                rows,
                active = active.len(),
                misses = misses.len(),
                resolve_us = resolved.as_micros() as u64,
                arena_us = (streamed - resolved).as_micros() as u64,
                arrays_us = (prepared - streamed).as_micros() as u64,
                kernel_us = (finished - prepared).as_micros() as u64,
                "native experts"
            );
        }

        let out = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, self.device.clone())),
            (rows, k, hidden),
        ));
        let weights = Tensor::from_vec(weights, (rows, k, 1), xs.device())?;
        out.broadcast_mul(&weights)?.sum(1)
    }
}

struct NativeBlock {
    source: Arc<GgufExpertSource>,
    layer: usize,
}

impl ExternalExperts for NativeBlock {
    fn routes_on_device(&self, rows: usize) -> bool {
        self.source.routing.is_some() && rows <= TIER_ADMIT_MAX_ROWS
    }

    fn forward_device(
        &self,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
    ) -> candle_core::Result<Tensor> {
        self.source
            .forward_layer_device(self.layer, xs, ids, weights, k)
    }

    fn forward(
        &self,
        xs: &Tensor,
        tokens_for: &[Vec<u32>],
        weights_for: &[Vec<f32>],
        k: usize,
    ) -> candle_core::Result<Tensor> {
        self.source
            .forward_layer(self.layer, xs, tokens_for, weights_for, k)
    }
}

/// Hands each MoE block its view of one [`GgufExpertSource`].
pub struct NativeExpertFactory(pub Arc<GgufExpertSource>);

impl ExternalExpertSource for NativeExpertFactory {
    fn block(&self, layer: usize) -> Result<Box<dyn ExternalExperts>> {
        ensure!(
            layer < self.0.layers.len(),
            "no GGUF experts for layer {layer}"
        );
        Ok(Box::new(NativeBlock {
            source: self.0.clone(),
            layer,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host-side builder `forward_layer` uses: groups by ascending
    /// expert, tokens ascending within a group, each token's outputs
    /// ranked by ascending expert.
    #[allow(clippy::type_complexity)]
    fn host_groups(
        ids: &[u32],
        w: &[f32],
        rows: usize,
        k: usize,
        experts: usize,
    ) -> (Vec<u64>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>) {
        let mut tokens_for = vec![Vec::new(); experts];
        let mut weights_for = vec![Vec::new(); experts];
        for t in 0..rows {
            for j in 0..k {
                tokens_for[ids[t * k + j] as usize].push(t);
                weights_for[ids[t * k + j] as usize].push(w[t * k + j]);
            }
        }
        let (mut ptr, mut start, mut dst, mut tok) = (vec![], vec![], vec![], vec![]);
        let mut w_out = vec![0f32; rows * k];
        let mut rank = vec![0usize; rows];
        for e in 0..experts {
            if tokens_for[e].is_empty() {
                continue;
            }
            ptr.push(1000 + e as u64);
            start.push(dst.len() as i32);
            for (&t, &wt) in tokens_for[e].iter().zip(&weights_for[e]) {
                let d = t * k + rank[t];
                rank[t] += 1;
                dst.push(d as i32);
                tok.push(t as i32);
                w_out[d] = wt;
            }
        }
        start.push(dst.len() as i32);
        (ptr, start, dst, tok, w_out)
    }

    /// The device builder produces exactly the host builder's arrays,
    /// for one token, a few, and a full decode-sized batch. Skips
    /// without a CUDA device.
    #[test]
    fn device_groups_match_the_host_builder() {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("no CUDA device; skipped");
            return;
        };
        let cuda = device.as_cuda_device().unwrap();
        let (experts, k) = (512usize, 10usize);
        let table: Vec<u64> = (0..experts as u64).map(|e| 1000 + e).collect();
        let mut table_d = unsafe { cuda.alloc::<u64>(experts).unwrap() };
        cuda.memcpy_htod(&table, &mut table_d).unwrap();
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for rows in [1usize, 3, 16] {
            let mut ids = Vec::new();
            for _ in 0..rows {
                let mut row: Vec<u32> = Vec::new();
                while row.len() < k {
                    // Few distinct experts, so tokens share groups.
                    let e = next() % 40 * 7;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                ids.extend(row);
            }
            let w: Vec<f32> = (0..rows * k).map(|i| i as f32 * 0.25 + 1.0).collect();
            let entries = rows * k;
            let ids_t = Tensor::from_vec(ids.clone(), (rows, k), &device).unwrap();
            let w_t = Tensor::from_vec(w.clone(), (rows, k), &device).unwrap();
            let grp_ptr = unsafe { cuda.alloc::<u64>(entries).unwrap() };
            let grp_start = unsafe { cuda.alloc::<i32>(entries + 1).unwrap() };
            let n_groups = unsafe { cuda.alloc::<i32>(1).unwrap() };
            let ent_dst = unsafe { cuda.alloc::<i32>(entries).unwrap() };
            let ent_tok = unsafe { cuda.alloc::<i32>(entries).unwrap() };
            let w_out = unsafe { cuda.alloc::<f32>(entries).unwrap() };
            let stream = cuda.cuda_stream().cu_stream() as *mut c_void;
            let status = unsafe {
                ffi::neuron_strata_route_groups(
                    tensor_address::<u32>(&ids_t).unwrap() as *const u32,
                    tensor_address::<f32>(&w_t).unwrap() as *const f32,
                    rows as i32,
                    k as i32,
                    device_address(&table_d) as *const u64,
                    std::ptr::null(),
                    0,
                    0,
                    experts as i32,
                    u64::MAX,
                    device_address(&grp_ptr) as *mut u64,
                    device_address(&grp_start) as *mut i32,
                    device_address(&n_groups) as *mut i32,
                    device_address(&ent_dst) as *mut i32,
                    device_address(&ent_tok) as *mut i32,
                    device_address(&w_out) as *mut f32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream,
                )
            };
            assert_eq!(status, 0);
            let (ptr, start, dst, tok, w_want) = host_groups(&ids, &w, rows, k, experts);
            let n = cuda.clone_dtoh(&n_groups).unwrap()[0] as usize;
            assert_eq!(n, ptr.len(), "rows {rows}: group count");
            assert_eq!(&cuda.clone_dtoh(&grp_ptr).unwrap()[..n], &ptr[..]);
            assert_eq!(&cuda.clone_dtoh(&grp_start).unwrap()[..=n], &start[..]);
            assert_eq!(
                cuda.clone_dtoh(&ent_dst).unwrap(),
                dst,
                "rows {rows}: ent_dst"
            );
            assert_eq!(
                cuda.clone_dtoh(&ent_tok).unwrap(),
                tok,
                "rows {rows}: ent_tok"
            );
            assert_eq!(
                cuda.clone_dtoh(&w_out).unwrap(),
                w_want,
                "rows {rows}: weights"
            );
        }
    }

    /// Experts whose table entry is their host copy get arena slots in
    /// group order and are listed for the gather, which copies them; the
    /// rest keep their table address. Blob size is odd so the gather's
    /// byte tail runs too. Skips without a CUDA device.
    #[test]
    fn misses_get_arena_slots_and_the_gather_copies_them() {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("no CUDA device; skipped");
            return;
        };
        let cuda = device.as_cuda_device().unwrap();
        let (experts, k, rows, bytes) = (8usize, 2usize, 2usize, 1001usize);
        // Host copies of every expert, patterned by expert.
        let host = unsafe { ffi::neuron_strata_host_alloc_mapped(experts * bytes) }.cast::<u8>();
        assert!(!host.is_null());
        let host_dev = unsafe { ffi::neuron_strata_host_device_ptr(host.cast()) };
        for e in 0..experts {
            for b in 0..bytes {
                unsafe { *host.add(e * bytes + b) = (e * 31 + b) as u8 };
            }
        }
        let host_table: Vec<u64> = (0..experts as u64)
            .map(|e| host_dev + e * bytes as u64)
            .collect();
        // Experts 2 and 5 resident (fake VRAM addresses), the rest misses.
        let table: Vec<u64> = (0..experts)
            .map(|e| {
                if e == 2 || e == 5 {
                    7000 + e as u64
                } else {
                    host_table[e]
                }
            })
            .collect();
        let up = |v: &[u64]| {
            let mut d = unsafe { cuda.alloc::<u64>(v.len()).unwrap() };
            cuda.memcpy_htod(v, &mut d).unwrap();
            d
        };
        let (table_d, host_d) = (up(&table), up(&host_table));
        // Token 0 routes to 5 and 1, token 1 to 6 and 2: misses are 1, 6.
        let ids_t = Tensor::from_vec(vec![5u32, 1, 6, 2], (rows, k), &device).unwrap();
        let w_t = Tensor::from_vec(vec![0.5f32, 0.5, 0.5, 0.5], (rows, k), &device).unwrap();
        let entries = rows * k;
        let arena = unsafe { cuda.alloc::<u8>(entries * bytes).unwrap() };
        let arena_at = device_address(&arena);
        let grp_ptr = unsafe { cuda.alloc::<u64>(entries).unwrap() };
        let grp_start = unsafe { cuda.alloc::<i32>(entries + 1).unwrap() };
        let n_groups = unsafe { cuda.alloc::<i32>(1).unwrap() };
        let ent_dst = unsafe { cuda.alloc::<i32>(entries).unwrap() };
        let ent_tok = unsafe { cuda.alloc::<i32>(entries).unwrap() };
        let w_out = unsafe { cuda.alloc::<f32>(entries).unwrap() };
        let miss_src = unsafe { cuda.alloc::<u64>(entries).unwrap() };
        let n_miss = unsafe { cuda.alloc::<i32>(1).unwrap() };
        let stream = cuda.cuda_stream().cu_stream() as *mut c_void;
        unsafe {
            assert_eq!(
                ffi::neuron_strata_route_groups(
                    tensor_address::<u32>(&ids_t).unwrap() as *const u32,
                    tensor_address::<f32>(&w_t).unwrap() as *const f32,
                    rows as i32,
                    k as i32,
                    device_address(&table_d) as *const u64,
                    device_address(&host_d) as *const u64,
                    arena_at,
                    bytes as u64,
                    experts as i32,
                    u64::MAX,
                    device_address(&grp_ptr) as *mut u64,
                    device_address(&grp_start) as *mut i32,
                    device_address(&n_groups) as *mut i32,
                    device_address(&ent_dst) as *mut i32,
                    device_address(&ent_tok) as *mut i32,
                    device_address(&w_out) as *mut f32,
                    device_address(&miss_src) as *mut u64,
                    device_address(&n_miss) as *mut i32,
                    std::ptr::null_mut(),
                    stream,
                ),
                0
            );
            assert_eq!(
                ffi::neuron_strata_gather_blobs(
                    device_address(&miss_src) as *const u64,
                    device_address(&n_miss) as *const i32,
                    entries as i32,
                    arena_at,
                    bytes as u64,
                    stream,
                ),
                0
            );
        }
        // Groups in ascending expert: 1 (miss 0), 2, 5, 6 (miss 1).
        assert_eq!(cuda.clone_dtoh(&n_miss).unwrap()[0], 2);
        assert_eq!(
            cuda.clone_dtoh(&grp_ptr).unwrap(),
            [arena_at, 7002, 7005, arena_at + bytes as u64]
        );
        assert_eq!(
            &cuda.clone_dtoh(&miss_src).unwrap()[..2],
            &[host_table[1], host_table[6]]
        );
        let copied = cuda.clone_dtoh(&arena).unwrap();
        for (slot, e) in [(0usize, 1usize), (1, 6)] {
            for b in 0..bytes {
                assert_eq!(
                    copied[slot * bytes + b],
                    (e * 31 + b) as u8,
                    "slot {slot} byte {b}"
                );
            }
        }
        unsafe { ffi::neuron_strata_pinned_free(host.cast()) };
    }
}
