//! Synchronous dispatch loop running on the device worker thread.
//!
//! `run()` is the thread's entry point. It binds the CUDA context for
//! its device on startup, then pulls `Job`s off the channel one at a
//! time and runs the corresponding handler. The handlers are
//! synchronous by design — the only async on this thread is the
//! one-line `oneshot::Sender::send` call to ship the reply back, which
//! is non-blocking.
//!
//! Phase 2 handles QueryVram, TransferIn, DropArch, ClearKv,
//! ForwardLogits, Shutdown. Phase 3 will add the TP variants
//! (NcclInit, NcclSanity, TpLoadShard, TpForward, TpClearKv) and the
//! ARCH model state in this state slab will gain a companion
//! `tp_models: HashMap<TpHandle, Box<TpLeaderModel>>`.

use crate::harness::arch::laya::LayaModel;
use crate::harness::arch::snapshot::KvCacheSnapshot;
use crate::harness::candle::ModelArch;
#[cfg(feature = "cuda")]
use crate::harness::device_worker::jobs::TpHandle;
use crate::harness::device_worker::jobs::{
    ArchHandle, AudioHandle, DecisionHandle, DenseLoad, ExpertLoad, ImageHandle, ImageInput, Job,
    KvSnapshotId,
};
use crate::harness::image::ZImagePipeline;
#[cfg(feature = "cuda")]
use crate::harness::tp::TpLeaderModel;
use crate::harness::tp::nccl_state::NcclState;
use anyhow::Context as _;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;

/// Per-thread state owned by the worker. On CUDA builds the `Arc<CudaContext>`
/// is created and bound at thread startup; on CPU builds the struct
/// is mostly empty.
struct DeviceWorkerState {
    #[allow(dead_code)]
    device_index: u32,
    /// Candle `Device` constructed at startup. Used by handlers (e.g.
    /// `ForwardLogits`) to build input tensors against the right
    /// device. Falls back to `Device::Cpu` if CUDA init fails.
    device: candle_core::Device,
    /// Boxed `ModelArch` slab. Indexed by an opaque `ArchHandle` minted
    /// by `TransferIn`. The Box means the entry's address is stable
    /// across HashMap rehashes (relevant only when we later hand out
    /// `&mut ModelArch` references — for Phase 2 every handler runs
    /// `&mut` via `get_mut`, no long-lived borrows).
    models: HashMap<ArchHandle, Box<ModelArch>>,
    /// Counter for minting fresh `ArchHandle`s. Each `TransferIn`
    /// increments and returns the new value. Wraps at u64::MAX after
    /// ~10^19 model loads — not a practical concern.
    next_handle: u64,
    /// Prefix-cache snapshots (#11), keyed by the owning model's
    /// handle plus a per-worker snapshot counter. Kept beside the
    /// model slab (not inside it) so every existing `get_mut` on
    /// `models` stays untouched; `DropArch` retains this map down so
    /// snapshot tensors drop on this thread alongside the model's.
    kv_snapshots: HashMap<(ArchHandle, u64), KvCacheSnapshot>,
    /// Counter for minting fresh `KvSnapshotId`s.
    next_kv_snapshot_id: u64,
    /// Z-Image pipeline slab (#198). Same lifecycle discipline as
    /// `models`: construction, every forward, and Drop happen on this
    /// thread. Separate namespace so `ImageHandle` can't collide with
    /// `ArchHandle`.
    image_models: HashMap<ImageHandle, Box<ZImagePipeline>>,
    /// Counter for minting fresh `ImageHandle`s.
    next_image_handle: u64,
    /// Laya decision-model slab (#336). Same lifecycle discipline as
    /// `image_models`, in its own namespace.
    decision_models: HashMap<DecisionHandle, Box<LayaModel>>,
    /// Counter for minting fresh `DecisionHandle`s.
    next_decision_handle: u64,
    /// ACE-Step music pipeline slab (#383). Same lifecycle discipline as
    /// `image_models`, in its own namespace.
    audio_models: HashMap<AudioHandle, Box<crate::harness::audio::AudioEngine>>,
    /// Counter for minting fresh `AudioHandle`s.
    next_audio_handle: u64,
    /// Leader's NCCL state. Populated by `Job::NcclInit`; the
    /// underlying `Comm`'s libnccl handle lives bound to this thread
    /// for its entire lifetime. Subprocess workers maintain their own
    /// `NcclState` in their own processes — that's not visible from
    /// here.
    #[allow(dead_code)] // Read only via methods on NcclState
    nccl: NcclState,
    /// TP leader model slab. Same lifecycle as `models`; separate
    /// namespace so `ArchHandle` and `TpHandle` can't collide.
    #[cfg(feature = "cuda")]
    tp_models: HashMap<TpHandle, Box<TpLeaderModel>>,
    /// Counter for minting fresh `TpHandle`s.
    #[cfg(feature = "cuda")]
    next_tp_handle: u64,
    /// Leader-side TP prefix snapshots (#11), keyed by the owning TP
    /// handle plus the **pool-minted** snapshot id (no local counter —
    /// the id must match what the subprocess ranks stored). `DropTp`
    /// retains this map down with the model.
    #[cfg(feature = "cuda")]
    tp_kv_snapshots: HashMap<(TpHandle, u64), KvCacheSnapshot>,
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    /// `None` only if `CudaContext::new()` failed — in that case the
    /// thread still runs so the handle's lifecycle stays uniform, but
    /// every job that touches CUDA falls through to a zero reply with
    /// a log warning.
    ctx: Option<Arc<candle_core::cuda::cudarc::driver::CudaContext>>,
}

/// Worker thread entry point. Runs until `Job::Shutdown` arrives or
/// the channel sender is dropped (which happens when the last
/// `DeviceWorkerHandle` `Arc` is dropped without an explicit
/// `shutdown()`).
pub(crate) fn run(device_index: u32, rx: Receiver<Job>, poisoned: Arc<AtomicBool>) {
    let mut state = init_state(device_index);
    tracing::info!(device_index, "device worker started");

    while let Ok(job) = rx.recv() {
        // Shutdown is processed unconditionally so a poisoned worker
        // still exits when asked. Matching by reference first so we
        // can fall through to the consume-match below.
        if matches!(&job, Job::Shutdown) {
            break;
        }
        if poisoned.load(Ordering::Acquire) {
            // Drain-only mode: reply with a poisoned error without
            // touching CUDA. Phase 1/2 never set the flag from the
            // dispatch loop itself (no driver errors classified yet),
            // but tests use `DeviceWorkerHandle::set_poisoned()` to
            // simulate this state.
            drain_poisoned(job, device_index);
            continue;
        }
        match job {
            Job::QueryVram { reply } => {
                let result = query_vram(&state);
                // If the caller dropped its receiver (request cancelled,
                // gateway timed out) the send fails — fine, we just
                // discard the reply.
                let _ = reply.send(result);
            }
            Job::LoadGguf {
                gguf_path,
                model_id,
                reply,
            } => {
                let result = load_gguf_inner(&state.device, &gguf_path, &model_id)
                    .map(|arch| insert_arch(&mut state, Box::new(arch)));
                // Same reasoning as `LoadImage`: release load-time
                // transients before serving, and — on the failure
                // path — give back whatever the partial load had
                // allocated before it gave up. Without this a load
                // that OOMs leaves its bytes in the pool, where the
                // driver still counts them against the next load.
                trim_device_pool(&state);
                let _ = reply.send(result);
            }
            Job::LoadDense {
                config_path,
                safetensors_paths,
                model_id,
                quant,
                isq_cache,
                experts,
                reply,
            } => {
                let result = load_dense_inner(
                    &state.device,
                    &config_path,
                    &safetensors_paths,
                    &model_id,
                    quant,
                    isq_cache.as_ref(),
                    &experts,
                )
                .map(|arch| {
                    // Ask the model, once, while it is still in
                    // hand. See `DenseLoad`.
                    let supports_kv_snapshot = arch.supports_kv_snapshot();
                    let supports_batched_decode = arch.supports_batched_decode();
                    let prefill_chunk = arch.prefill_chunk();
                    let sequence_cap = arch.sequence_cap();
                    let handle = insert_arch(&mut state, Box::new(arch));
                    DenseLoad {
                        handle,
                        supports_kv_snapshot,
                        supports_batched_decode,
                        prefill_chunk,
                        sequence_cap,
                    }
                });
                // As for `LoadGguf`. It matters more here: a dense
                // load that runs out of VRAM part-way has typically
                // allocated tens of gigabytes first, and the evicted
                // model waiting to be restored needs them back.
                trim_device_pool(&state);
                // And the same on the host, for the same reason and
                // then one more. A load with host-resident experts
                // (#318) churns 73,728 allocations whether it finishes
                // or not, and a load that *fails* drops its partial
                // model here rather than through `DropArch` — so
                // without this, the trim on unload never runs for it.
                // Until an hour ago every qwen4_exp load on this
                // hardware failed part-way, which is exactly the case
                // that would have leaked.
                trim_host_heap("load_dense");
                let _ = reply.send(result);
            }
            Job::DropArch { handle, reply } => {
                // A model's native buffers are released through the
                // kernel set they were made by.
                #[cfg(feature = "strata-kernels")]
                let _native = state.models.get(&handle).and_then(|m| match m.as_ref() {
                    ModelArch::Qwen4Exp(m) => m.enter_native(),
                    _ => None,
                });
                let removed = state.models.remove(&handle);
                let was_present = removed.is_some();
                // Prefix snapshots are scoped to the model: drop them
                // here (on this thread) so a stale async-side id can
                // never resurrect tensors from an unloaded model.
                state.kv_snapshots.retain(|(h, _), _| *h != handle);
                // Explicit drop on this thread — runs the Box<ModelArch>
                // Drop with the CUDA context bound here, which frees
                // all device tensors on the right context. The Drop is
                // implicit on the `removed` value going out of scope at
                // the end of the arm; calling drop() explicitly just
                // makes the intent visible.
                drop(removed);
                // Return the freed blocks to the system rather than
                // the stream-ordered pool, so the next load actually
                // sees the VRAM — `DropImage` has done this since the
                // benjy cold-swap, and an unload is an unload whatever
                // modality asked for it.
                if was_present {
                    trim_device_pool(&state);
                    // The experts may have been in host memory, and
                    // dropping them is not the same as giving them back.
                    trim_host_heap("drop_arch");
                }
                tracing::debug!(
                    device_index,
                    handle = handle.0,
                    was_present,
                    slab_size = state.models.len(),
                    "device worker: model dropped"
                );
                let _ = reply.send(());
            }
            Job::ClearKv { handle, reply } => {
                let result = match state.models.get_mut(&handle) {
                    Some(arch) => arch.clear_kv_cache(),
                    None => Err(anyhow::anyhow!("ClearKv: no model for handle {}", handle.0)),
                };
                if result.is_ok() {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            Job::SnapshotKv { handle, reply } => {
                let result = match state.models.get(&handle) {
                    Some(arch) => arch.snapshot_kv_cache().map(|snap| {
                        let id = KvSnapshotId(state.next_kv_snapshot_id);
                        state.next_kv_snapshot_id = state.next_kv_snapshot_id.wrapping_add(1);
                        let bytes = snap.size_bytes();
                        state.kv_snapshots.insert((handle, id.0), snap);
                        tracing::debug!(
                            device_index,
                            handle = handle.0,
                            snapshot = id.0,
                            bytes,
                            stored = state.kv_snapshots.len(),
                            "device worker: kv snapshot captured"
                        );
                        (id, bytes)
                    }),
                    None => Err(anyhow::anyhow!(
                        "SnapshotKv: no model for handle {}",
                        handle.0
                    )),
                };
                let _ = reply.send(result);
            }
            Job::RestoreKv {
                handle,
                snapshot,
                reply,
            } => {
                let result = match (
                    state.models.get_mut(&handle),
                    state.kv_snapshots.get(&(handle, snapshot.0)),
                ) {
                    (Some(arch), Some(snap)) => arch.restore_kv_cache(snap),
                    (None, _) => Err(anyhow::anyhow!(
                        "RestoreKv: no model for handle {}",
                        handle.0
                    )),
                    (_, None) => Err(anyhow::anyhow!(
                        "RestoreKv: no snapshot {} for handle {}",
                        snapshot.0,
                        handle.0
                    )),
                };
                // The replaced live cache state just freed its
                // tensors — same release-to-driver point as ClearKv.
                if result.is_ok() {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            Job::DropKvSnapshot {
                handle,
                snapshot,
                reply,
            } => {
                let was_present = state.kv_snapshots.remove(&(handle, snapshot.0)).is_some();
                if was_present {
                    trim_device_pool(&state);
                }
                tracing::debug!(
                    device_index,
                    handle = handle.0,
                    snapshot = snapshot.0,
                    was_present,
                    stored = state.kv_snapshots.len(),
                    "device worker: kv snapshot dropped"
                );
                let _ = reply.send(());
            }
            Job::ForwardLogits {
                handle,
                tokens,
                offset,
                reply,
            } => {
                let result = forward_logits(&mut state, handle, &tokens, offset);
                trace_device_pool(&state, "forward", tokens.len());
                if crate::harness::arch::qwen3_5::moe::prompt_chunk_streams_experts(tokens.len()) {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            Job::ForwardGreedy {
                handle,
                tokens,
                offset,
                pick,
                reply,
            } => {
                let result = forward_greedy(&mut state, handle, &tokens, offset, &pick);
                trace_device_pool(&state, "forward", tokens.len());
                let _ = reply.send(result);
            }
            Job::ForwardLogitsCut {
                handle,
                tokens,
                offset,
                cut,
                reply,
            } => {
                let result = forward_logits_cut(&mut state, handle, &tokens, offset, cut);
                trace_device_pool(&state, "forward", tokens.len());
                let _ = reply.send(result);
            }
            Job::SnapshotCut { handle, reply } => {
                let result = snapshot_cut(&mut state, handle);
                let _ = reply.send(result);
            }
            Job::AssembleKvBatch {
                handle,
                seqs,
                reply,
            } => {
                let result = assemble_kv_batch(&mut state, handle, &seqs);
                // The replaced live cache state just freed its tensors.
                if result.is_ok() {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            Job::ForwardLogitsMulti {
                handle,
                tokens,
                offset,
                reply,
            } => {
                let result = forward_logits_multi(&mut state, handle, &tokens, offset);
                let _ = reply.send(result);
            }
            Job::ForwardLogitsBatch {
                handle,
                tokens,
                prefix_lens,
                padded_len,
                step,
                reply,
            } => {
                let result = forward_logits_batch(
                    &mut state,
                    handle,
                    &tokens,
                    &prefix_lens,
                    padded_len,
                    step,
                );
                let _ = reply.send(result);
            }
            Job::ExtractKvRows {
                handle,
                rows,
                padded_len,
                steps,
                reply,
            } => {
                let result = extract_kv_rows(&mut state, handle, &rows, padded_len, steps);
                let _ = reply.send(result);
            }
            Job::EncodeImage {
                handle,
                pixels,
                c,
                h,
                w,
                reply,
            } => {
                let result = encode_image(&mut state, handle, pixels, c, h, w);
                let _ = reply.send(result);
            }
            Job::ForwardLogitsWithImages {
                handle,
                tokens,
                offset,
                images,
                image_token_id,
                reply,
            } => {
                let result = forward_logits_with_images(
                    &mut state,
                    handle,
                    &tokens,
                    offset,
                    images,
                    image_token_id,
                );
                let _ = reply.send(result);
            }
            Job::NcclInit {
                cfg,
                comm_id_hex,
                reply,
            } => {
                let resp = state.nccl.init(cfg, &comm_id_hex);
                let _ = reply.send(resp);
            }
            Job::NcclSanity { reply } => {
                let resp = state.nccl.sanity_check();
                let _ = reply.send(resp);
            }
            #[cfg(feature = "cuda")]
            Job::GetLeaderComm { reply } => {
                // Clone the leader's Arc<Comm> out for the async-side
                // watchdog. `None` before NcclInit. (#17 Stage 2)
                let comm = state
                    .nccl
                    .comm()
                    .map(crate::harness::tp::nccl_state::SendComm);
                let _ = reply.send(comm);
            }
            #[cfg(feature = "cuda")]
            Job::TpLoadShard {
                model_id,
                config_json,
                safetensors_paths,
                dtype,
                quant,
                world_size,
                reply,
            } => {
                let result = tp_load_shard_inner(
                    &mut state,
                    &model_id,
                    &config_json,
                    &safetensors_paths,
                    dtype,
                    quant.as_deref(),
                    world_size,
                );
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::DropTp { handle, reply } => {
                let removed = state.tp_models.remove(&handle);
                let was_present = removed.is_some();
                drop(removed);
                state.tp_kv_snapshots.retain(|(h, _), _| *h != handle);
                // As `DropArch`: this is only the leader's shard —
                // the other ranks free theirs in their own processes
                // — but the leader's is the one sharing a card with
                // whatever loads next.
                if was_present {
                    trim_device_pool(&state);
                }
                tracing::debug!(
                    device_index,
                    tp_handle = handle.0,
                    was_present,
                    slab_size = state.tp_models.len(),
                    "device worker: TP model dropped"
                );
                let _ = reply.send(());
            }
            #[cfg(feature = "cuda")]
            Job::TpClearKv { handle, reply } => {
                let result = match state.tp_models.get_mut(&handle) {
                    Some(model) => {
                        model.clear_kv_cache();
                        Ok(())
                    }
                    None => Err(anyhow::anyhow!(
                        "TpClearKv: no TP model for handle {}",
                        handle.0
                    )),
                };
                if result.is_ok() {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpSnapshotKv {
                handle,
                snapshot_id,
                reply,
            } => {
                let result = match state.tp_models.get(&handle) {
                    Some(model) => {
                        model
                            .snapshot_kv_cache()
                            .map_err(anyhow::Error::from)
                            .map(|snap| {
                                let bytes = snap.size_bytes();
                                state.tp_kv_snapshots.insert((handle, snapshot_id), snap);
                                tracing::debug!(
                                    device_index,
                                    tp_handle = handle.0,
                                    snapshot_id,
                                    bytes,
                                    stored = state.tp_kv_snapshots.len(),
                                    "device worker: TP kv snapshot captured"
                                );
                                bytes
                            })
                    }
                    None => Err(anyhow::anyhow!(
                        "TpSnapshotKv: no TP model for handle {}",
                        handle.0
                    )),
                };
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpRestoreKv {
                handle,
                snapshot_id,
                reply,
            } => {
                let result = match (
                    state.tp_models.get_mut(&handle),
                    state.tp_kv_snapshots.get(&(handle, snapshot_id)),
                ) {
                    (Some(model), Some(snap)) => {
                        model.restore_kv_cache(snap).map_err(anyhow::Error::from)
                    }
                    (None, _) => Err(anyhow::anyhow!(
                        "TpRestoreKv: no TP model for handle {}",
                        handle.0
                    )),
                    (_, None) => Err(anyhow::anyhow!(
                        "TpRestoreKv: no snapshot {} for handle {}",
                        snapshot_id,
                        handle.0
                    )),
                };
                if result.is_ok() {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpDropKvSnapshot {
                handle,
                snapshot_id,
                reply,
            } => {
                let was_present = state
                    .tp_kv_snapshots
                    .remove(&(handle, snapshot_id))
                    .is_some();
                if was_present {
                    trim_device_pool(&state);
                }
                tracing::debug!(
                    device_index,
                    tp_handle = handle.0,
                    snapshot_id,
                    was_present,
                    stored = state.tp_kv_snapshots.len(),
                    "device worker: TP kv snapshot dropped"
                );
                let _ = reply.send(());
            }
            #[cfg(feature = "cuda")]
            Job::TpForwardLogitsBatch {
                handle,
                tokens,
                prefix_lens,
                padded_len,
                step,
                reply,
            } => {
                let result = tp_forward_logits_batch(
                    &mut state,
                    handle,
                    &tokens,
                    &prefix_lens,
                    padded_len,
                    step,
                );
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpAssembleKvBatch {
                handle,
                seqs,
                reply,
            } => {
                let result = tp_assemble_kv_batch(&mut state, handle, &seqs);
                if result.is_ok() {
                    trim_device_pool(&state);
                }
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpExtractKvRows {
                handle,
                rows,
                padded_len,
                steps,
                snapshot_ids,
                reply,
            } => {
                let result =
                    tp_extract_kv_rows(&mut state, handle, &rows, padded_len, steps, &snapshot_ids);
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpForwardLogits {
                handle,
                tokens,
                offset,
                reply,
            } => {
                let result = tp_forward_logits(&mut state, handle, &tokens, offset);
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpLoadMtpHead {
                handle,
                config_json,
                safetensors_paths,
                reply,
            } => {
                let result = tp_load_mtp_head(&mut state, handle, &config_json, &safetensors_paths);
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpMtpPrefillChunk {
                handle,
                shifted,
                start_pos,
                reply,
            } => {
                let result = tp_mtp(&mut state, handle, |m| {
                    m.mtp_prefill_chunk(&shifted, start_pos)
                });
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpMtpDraft {
                handle,
                first_token,
                start_pos,
                k,
                reply,
            } => {
                let result = tp_mtp(&mut state, handle, |m| {
                    m.mtp_draft(first_token, start_pos, k)
                });
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpMtpAdvance {
                handle,
                token,
                pos,
                reply,
            } => {
                let result = tp_mtp(&mut state, handle, |m| m.mtp_advance(token, pos));
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpForwardLogitsMulti {
                handle,
                tokens,
                offset,
                reply,
            } => {
                let result = tp_forward_logits_multi(&mut state, handle, &tokens, offset);
                let _ = reply.send(result);
            }
            #[cfg(feature = "cuda")]
            Job::TpForwardLogitsWithImages {
                handle,
                tokens,
                offset,
                image_token_id,
                image_data_uris,
                chunk_size,
                reply,
            } => {
                let result = tp_forward_logits_with_images(
                    &mut state,
                    handle,
                    &tokens,
                    offset,
                    image_token_id,
                    &image_data_uris,
                    chunk_size,
                );
                let _ = reply.send(result);
            }
            // Handled by the matches!() check above; reaching here
            // means a Shutdown slipped past which is a bug.
            Job::LoadImage {
                files,
                model_id,
                te_on_cpu,
                te_resident,
                quant,
                reply,
            } => {
                let result =
                    ZImagePipeline::load(files, &state.device, te_on_cpu, te_resident, quant)
                        .with_context(|| format!("load z_image pipeline for {model_id}"))
                        .map(|pipeline| {
                            let handle = ImageHandle(state.next_image_handle);
                            state.next_image_handle = state.next_image_handle.wrapping_add(1);
                            state.image_models.insert(handle, Box::new(pipeline));
                            tracing::info!(
                                device_index,
                                model_id,
                                handle = handle.0,
                                "device worker: image pipeline loaded"
                            );
                            handle
                        });
                // Release load-time transients (upload staging) back
                // to the system before serving.
                trim_device_pool(&state);
                let _ = reply.send(result);
            }
            Job::DropImage { handle, reply } => {
                let removed = state.image_models.remove(&handle);
                let was_present = removed.is_some();
                // Explicit drop on this thread — same contract as
                // DropArch: DiT/VAE (and a pinned text encoder) free
                // their device tensors on the context that owns them.
                drop(removed);
                // Return the freed blocks to the system (not just the
                // stream-ordered pool) so a subsequent text-model load
                // — the benjy cold-swap pattern — sees the VRAM.
                trim_device_pool(&state);
                tracing::debug!(
                    device_index,
                    handle = handle.0,
                    was_present,
                    "device worker: image pipeline dropped"
                );
                let _ = reply.send(());
            }
            Job::GenerateImage {
                handle,
                params,
                max_dim,
                reply,
            } => {
                let result = match state.image_models.get_mut(&handle) {
                    Some(pipeline) => pipeline.generate(&params, max_dim),
                    None => Err(anyhow::anyhow!("no image pipeline for handle {}", handle.0)),
                };
                // Release this generation's pooled transients: sizes
                // vary per request (512²…2048²), and the fragmented
                // pool otherwise OOMs a later different-size
                // generation that would fit a clean slate (beast E2E
                // 2026-07-29). Milliseconds against a multi-second
                // generation.
                trim_device_pool(&state);
                let _ = reply.send(result);
            }
            Job::LoadDecision {
                dir,
                model_id,
                dtype,
                reply,
            } => {
                let dtype = if state.device.is_cpu() {
                    candle_core::DType::F32
                } else {
                    dtype
                };
                let result = LayaModel::load(&dir, &state.device, dtype)
                    .with_context(|| format!("load laya checkpoint {}", dir.display()))
                    .map(|model| {
                        let handle = DecisionHandle(state.next_decision_handle);
                        state.next_decision_handle = state.next_decision_handle.wrapping_add(1);
                        state.decision_models.insert(handle, Box::new(model));
                        tracing::info!(
                            device_index,
                            model_id,
                            checkpoint = %dir.display(),
                            handle = handle.0,
                            "device worker: decision model loaded"
                        );
                        (handle, dtype)
                    });
                trim_device_pool(&state);
                let _ = reply.send(result);
            }
            Job::DropDecision { handle, reply } => {
                let removed = state.decision_models.remove(&handle);
                let was_present = removed.is_some();
                // Explicit drop on this thread, as for DropArch/DropImage.
                drop(removed);
                if was_present {
                    trim_device_pool(&state);
                }
                tracing::debug!(
                    device_index,
                    handle = handle.0,
                    was_present,
                    "device worker: decision model dropped"
                );
                let _ = reply.send(());
            }
            Job::Decide {
                handle,
                batch,
                reply,
            } => {
                let result = match state.decision_models.get(&handle) {
                    Some(model) => model.forward(&batch),
                    None => Err(anyhow::anyhow!("no decision model for handle {}", handle.0)),
                };
                let _ = reply.send(result);
            }
            Job::LoadAudio {
                files,
                model_id,
                reply,
            } => {
                let result = crate::harness::audio::AudioEngine::load(&files, &state.device)
                    .with_context(|| format!("load audio engine for {model_id}"))
                    .map(|engine| {
                        let handle = AudioHandle(state.next_audio_handle);
                        state.next_audio_handle = state.next_audio_handle.wrapping_add(1);
                        tracing::info!(
                            device_index,
                            model_id,
                            engine = engine.name(),
                            planner = engine.has_planner(),
                            handle = handle.0,
                            "device worker: audio pipeline loaded"
                        );
                        state.audio_models.insert(handle, Box::new(engine));
                        handle
                    });
                trim_device_pool(&state);
                let _ = reply.send(result);
            }
            Job::DropAudio { handle, reply } => {
                let removed = state.audio_models.remove(&handle);
                let was_present = removed.is_some();
                // Explicit drop on this thread, as for DropImage.
                drop(removed);
                trim_device_pool(&state);
                tracing::debug!(
                    device_index,
                    handle = handle.0,
                    was_present,
                    "device worker: audio pipeline dropped"
                );
                let _ = reply.send(());
            }
            Job::GenerateAudio {
                handle,
                params,
                reply,
            } => {
                let result = match state.audio_models.get_mut(&handle) {
                    Some(engine) => engine.generate(&params),
                    None => Err(anyhow::anyhow!("no audio pipeline for handle {}", handle.0)),
                };
                // Song lengths vary per request, so release this render's
                // pooled transients before the next one, as images do.
                trim_device_pool(&state);
                let _ = reply.send(result);
            }
            Job::Shutdown => unreachable!("Shutdown should break above"),
        }
    }

    #[cfg(feature = "cuda")]
    let tp_slab_size = state.tp_models.len();
    #[cfg(not(feature = "cuda"))]
    let tp_slab_size = 0_usize;
    tracing::info!(
        device_index,
        slab_size = state.models.len(),
        tp_slab_size,
        "device worker exiting; dropping remaining models"
    );
    // Drops every model in the slab on this thread before the function
    // returns. Critical for CUDA tensors: dropping on a thread that
    // doesn't have the context bound is UB. Phase 2 still runs Drop
    // via the slab going out of scope, which is correct as long as no
    // pre-poisoned state lurks in here — see the poisoned-mode
    // semantics in mod.rs for the Phase 3+ refinement.
}

/// `NEURON_CUDA_EVENT_TRACKING=0` turns cudarc's cross-stream event
/// tracking off for the worker's context. On by default until measured
/// across the fleet's models; the qwen4_exp native engine turns it off
/// for its own buffers whatever this says.
#[cfg(feature = "cuda")]
fn cuda_event_tracking() -> bool {
    std::env::var("NEURON_CUDA_EVENT_TRACKING").map_or(true, |v| v != "0")
}

fn init_state(device_index: u32) -> DeviceWorkerState {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda::cudarc::driver::CudaContext;
        // Construct a candle Device first — cudarc returns the
        // primary context for this index on subsequent calls, so
        // CudaContext::new and Device::new_cuda end up sharing state.
        let (device, ctx) = match candle_core::Device::new_cuda(device_index as usize) {
            Ok(device) => match CudaContext::new(device_index as usize) {
                Ok(ctx) if !cuda_event_tracking() => {
                    // cudarc gives every allocation two events and waits
                    // on them when it is freed, which only matters when
                    // a buffer crosses streams. All of this worker's
                    // work runs on candle's one stream, and the events
                    // cost ~74k driver calls per qwen4_exp decode token.
                    if let Ok(cuda) = device.as_cuda_device() {
                        // SAFETY: nothing has been allocated yet, and
                        // this context's work is on a single stream.
                        unsafe { cuda.disable_event_tracking() };
                        tracing::info!(device_index, "CUDA event tracking off");
                    }
                    if let Err(e) = ctx.bind_to_thread() {
                        tracing::warn!(device_index, error = ?e, "device worker: bind_to_thread failed");
                    }
                    (device, Some(ctx))
                }
                Ok(ctx) => {
                    if let Err(e) = ctx.bind_to_thread() {
                        tracing::warn!(
                            device_index,
                            error = ?e,
                            "device worker: bind_to_thread failed; \
                             operations will still rebind per-call"
                        );
                    } else {
                        tracing::info!(device_index, "device worker bound CUDA context");
                    }
                    (device, Some(ctx))
                }
                Err(e) => {
                    tracing::warn!(
                        device_index,
                        error = ?e,
                        "device worker: CudaContext::new failed; \
                         vram queries will return (0, 0), forward will error"
                    );
                    (device, None)
                }
            },
            Err(e) => {
                tracing::warn!(
                    device_index,
                    error = %e,
                    "device worker: Device::new_cuda failed; falling back to CPU device"
                );
                (candle_core::Device::Cpu, None)
            }
        };
        DeviceWorkerState {
            device_index,
            device,
            models: HashMap::new(),
            next_handle: 1,
            kv_snapshots: HashMap::new(),
            next_kv_snapshot_id: 1,
            image_models: HashMap::new(),
            next_image_handle: 1,
            decision_models: HashMap::new(),
            next_decision_handle: 1,
            audio_models: HashMap::new(),
            next_audio_handle: 1,
            nccl: NcclState::new(),
            tp_models: HashMap::new(),
            next_tp_handle: 1,
            tp_kv_snapshots: HashMap::new(),
            ctx,
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        DeviceWorkerState {
            device_index,
            device: candle_core::Device::Cpu,
            models: HashMap::new(),
            next_handle: 1,
            kv_snapshots: HashMap::new(),
            next_kv_snapshot_id: 1,
            image_models: HashMap::new(),
            next_image_handle: 1,
            decision_models: HashMap::new(),
            next_decision_handle: 1,
            audio_models: HashMap::new(),
            next_audio_handle: 1,
            nccl: NcclState::new(),
        }
    }
}

#[cfg(feature = "cuda")]
fn query_vram(state: &DeviceWorkerState) -> anyhow::Result<(u64, u64)> {
    use candle_core::cuda::cudarc::driver::result;
    if state.ctx.is_none() {
        return Ok((0, 0));
    }
    // The context was bound in init_state. cudarc's `mem_get_info`
    // reads from the current context on the calling thread; since we
    // bound on startup and we never spawn child threads from this
    // worker, the binding holds.
    // The native expert cache gives its memory to a prompt that needs it
    // (#433), so to what a request may use it counts as free.
    #[cfg(feature = "strata-kernels")]
    let lendable_mb =
        crate::harness::arch::qwen4_exp::native_experts::lendable_mb(state.device_index as usize);
    #[cfg(not(feature = "strata-kernels"))]
    let lendable_mb = 0;
    match result::mem_get_info() {
        Ok((free, total)) => Ok((
            (free / (1024 * 1024)) as u64 + lendable_mb,
            (total / (1024 * 1024)) as u64,
        )),
        Err(e) => Err(anyhow::anyhow!("mem_get_info: {e:?}")),
    }
}

#[cfg(not(feature = "cuda"))]
fn query_vram(_state: &DeviceWorkerState) -> anyhow::Result<(u64, u64)> {
    Ok((0, 0))
}

/// Force cudarc's stream-ordered memory pool to release every block it
/// is holding back to the system. After `ConcatKvCache::reset()` drops
/// its tensors, the underlying `CudaSlice::drop` calls `cuMemFreeAsync`,
/// which returns the blocks to the device's default mempool but not to
/// the OS — `mem_get_info` still reports them as used. The next
/// request's prefill then sees a falsely-small free pool and either
/// OOMs or trips cuBLAS into `CUBLAS_STATUS_INTERNAL_ERROR`.
///
/// Calling `cuMemPoolTrimTo(pool, 0)` after each `clear_kv_cache`
/// returns those blocks. We synchronize first so any pending
/// `cuMemFreeAsync` operations have settled. Failures are non-fatal:
/// the pool may not exist on legacy drivers, or a transient driver
/// error may prevent the trim — neither breaks correctness, the next
/// request just sees a less-recovered free pool.
#[cfg(feature = "cuda")]
fn trim_device_pool(state: &DeviceWorkerState) {
    use candle_core::cuda::cudarc::driver::result::{device, mem_pool};
    let Some(ctx) = state.ctx.as_ref() else {
        return;
    };
    let (before_free, _) = match query_vram(state) {
        Ok(v) => v,
        Err(_) => (0, 0),
    };
    if let Err(e) = ctx.synchronize() {
        tracing::debug!(
            device_index = state.device_index,
            error = ?e,
            "trim_device_pool: synchronize failed; skipping trim"
        );
        return;
    }
    let dev = ctx.cu_device();
    let pool = match unsafe { device::get_default_mem_pool(dev) } {
        Ok(p) => p,
        Err(e) => {
            tracing::debug!(
                device_index = state.device_index,
                error = ?e,
                "trim_device_pool: get_default_mem_pool failed"
            );
            return;
        }
    };
    // The pool allocations come from now, where that is not the
    // default (the qwen4_exp engine's, #433), is trimmed as well.
    let current = unsafe { device::get_mem_pool(dev) }.unwrap_or(pool);
    let pools = if current == pool {
        vec![pool]
    } else {
        vec![pool, current]
    };
    for pool in pools {
        if let Err(e) = unsafe { mem_pool::trim_to(pool, 0) } {
            tracing::debug!(
                device_index = state.device_index,
                error = ?e,
                "trim_device_pool: cuMemPoolTrimTo failed"
            );
            return;
        }
    }
    let (after_free, _) = match query_vram(state) {
        Ok(v) => v,
        Err(_) => (0, 0),
    };
    let freed_mb = after_free.saturating_sub(before_free);
    tracing::debug!(
        device_index = state.device_index,
        before_free_mb = before_free,
        after_free_mb = after_free,
        freed_mb,
        "trim_device_pool: trimmed pool"
    );
}

/// Logs the device pool after a job when `NEURON_VRAM_TRACE` is set:
/// bytes live now, the job's peak, and bytes the pool holds from the
/// driver. The peak counter is reset, so each line covers one job.
/// Memory the driver reports used beyond `reserved` was allocated
/// outside the pool (context, library workspaces, synchronous allocs).
#[cfg(feature = "cuda")]
fn trace_device_pool(state: &DeviceWorkerState, job: &str, tokens: usize) {
    use candle_core::cuda::cudarc::driver::{
        result::{device, mem_pool},
        sys::CUmemPool_attribute,
    };
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("NEURON_VRAM_TRACE").is_some()) {
        return;
    }
    let Some(ctx) = state.ctx.as_ref() else {
        return;
    };
    // The pool allocations come from now: the default, or one of the
    // qwen4_exp engine's (#433).
    let Ok(pool) = (unsafe { device::get_mem_pool(ctx.cu_device()) }) else {
        return;
    };
    let read = |attr: CUmemPool_attribute| -> u64 {
        let mut value = 0_u64;
        // SAFETY: these attributes are all cuuint64_t.
        match unsafe { mem_pool::get_attribute(pool, attr, (&raw mut value).cast()) } {
            Ok(()) => value >> 20,
            Err(_) => 0,
        }
    };
    let used = read(CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT);
    let peak = read(CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH);
    let reserved = read(CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT);
    let mut zero = 0_u64;
    // SAFETY: writing zero resets the high-water mark.
    let _ = unsafe {
        mem_pool::set_attribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            (&raw mut zero).cast(),
        )
    };
    let (free, total) = query_vram(state).unwrap_or((0, 0));
    tracing::info!(
        device_index = state.device_index,
        job,
        tokens,
        pool_used_mb = used,
        pool_peak_mb = peak,
        pool_reserved_mb = reserved,
        device_used_mb = total.saturating_sub(free),
        "vram trace"
    );
}

#[cfg(not(feature = "cuda"))]
fn trace_device_pool(_state: &DeviceWorkerState, _job: &str, _tokens: usize) {}

#[cfg(not(feature = "cuda"))]
fn trim_device_pool(_state: &DeviceWorkerState) {}

/// Insert a freshly-built `ModelArch` into the slab and mint a fresh
/// `ArchHandle`. Used by both `LoadGguf` and `LoadDense` dispatch
/// handlers — they differ only in *how* the arch is built; the
/// post-construction bookkeeping is identical.
fn insert_arch(state: &mut DeviceWorkerState, arch: Box<ModelArch>) -> ArchHandle {
    let handle = ArchHandle(state.next_handle);
    state.next_handle = state.next_handle.wrapping_add(1);
    state.models.insert(handle, arch);
    tracing::debug!(
        device_index = state.device_index,
        handle = handle.0,
        slab_size = state.models.len(),
        "device worker: model inserted"
    );
    handle
}

/// Load a GGUF (pre-quantized) model on the worker thread. Pulled
/// verbatim from the spawn_blocking closure that used to live in
/// `CandleHarness::load_arch_gguf`; the only change is that `device`
/// is now `state.device` (the worker's permanently-bound device).
fn load_gguf_inner(
    device: &candle_core::Device,
    gguf_path: &std::path::Path,
    model_id: &str,
) -> anyhow::Result<ModelArch> {
    use anyhow::Context;
    use candle_core::DType;
    use candle_core::quantized::gguf_file;
    use candle_transformers::models::quantized_llama::ModelWeights as QuantizedLlamaWeights;
    use candle_transformers::models::quantized_qwen3::ModelWeights as QuantizedQwen3Weights;
    use candle_transformers::models::quantized_qwen3_moe::GGUFQWenMoE;

    tracing::info!(model = %model_id, path = ?gguf_path, "loading GGUF");
    let mut file = std::fs::File::open(gguf_path).context("open GGUF file")?;
    let content =
        gguf_file::Content::read(&mut file).map_err(|e| anyhow::anyhow!("parse GGUF: {e:#}"))?;

    let architecture = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok().cloned())
        .unwrap_or_default();
    tracing::info!(architecture = %architecture, "GGUF architecture");

    // The `general.architecture` GGUF metadata key follows
    // llama.cpp conventions (lowercase, no underscores in some
    // cases) — `qwen3moe`, not `qwen3_moe`.
    match architecture.as_str() {
        "qwen3" => {
            let weights = QuantizedQwen3Weights::from_gguf(content, &mut file, device)
                .map_err(|e| anyhow::anyhow!("from_gguf qwen3: {e:#}"))?;
            Ok(ModelArch::Qwen3Quantized(weights))
        }
        "qwen3moe" => {
            // GGUFQWenMoE takes an explicit compute dtype alongside
            // the device — F16 matches the GGUF weights' typical
            // accumulation precision and gives the best tokens/sec on
            // consumer cards.
            let weights = GGUFQWenMoE::from_gguf(content, &mut file, device, DType::F16)
                .map_err(|e| anyhow::anyhow!("from_gguf qwen3_moe: {e:#}"))?;
            Ok(ModelArch::Qwen3MoeQuantized(weights))
        }
        "llama" => {
            let weights = QuantizedLlamaWeights::from_gguf(content, &mut file, device)
                .map_err(|e| anyhow::anyhow!("from_gguf llama: {e:#}"))?;
            Ok(ModelArch::LlamaQuantized(weights))
        }
        other => anyhow::bail!(
            "unsupported GGUF architecture '{other}'; quantized path supports \
             qwen3, qwen3moe, llama"
        ),
    }
}

/// Load a dense safetensors model on the worker thread.
/// Return freed heap to the operating system, and say how much.
///
/// The host-side counterpart to [`trim_device_pool`], and it exists
/// for the same reason on the other side of the bus. Host-resident
/// experts (#318) are ~1.4 MB per allocation, 1,536 per layer, 73,728
/// for the model. glibc raises its mmap threshold adaptively as it
/// observes frees of mmap'd blocks — up to 32 MB — so once it has
/// grown past our allocation size the rest come from the arena and are
/// never returned. Dropping the model frees them and RSS does not
/// move.
///
/// Measured on beast: 64.6 GB of anonymous memory still resident ten
/// minutes after the model was unloaded, on a host with 123 GB. The
/// next load needing another 68 GB would take the node out, which is a
/// worse failure than any VRAM exhaustion — it is not one model that
/// stops, it is the machine.
///
/// Reports the delta because a trim that silently does nothing is the
/// failure mode worth catching, and this session has shipped that bug
/// twice already.
fn trim_host_heap(context: &str) {
    let rss = || -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|l| l.starts_with("VmRSS:"))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok()
    };
    let before = rss();
    // SAFETY: `malloc_trim` takes no pointers and has no preconditions
    // beyond being linked against glibc, which the gate below ensures.
    #[cfg(target_env = "gnu")]
    let released = unsafe { libc::malloc_trim(0) } == 1;
    #[cfg(not(target_env = "gnu"))]
    let released = false;
    match (before, rss()) {
        (Some(b), Some(a)) => tracing::info!(
            context,
            released,
            before_gib = b as f64 / (1024.0 * 1024.0),
            after_gib = a as f64 / (1024.0 * 1024.0),
            freed_gib = b.saturating_sub(a) as f64 / (1024.0 * 1024.0),
            "host heap trimmed (#318)"
        ),
        _ => tracing::info!(context, released, "host heap trimmed (#318)"),
    }
}

/// Log the cache summary when the load leaves scope, successful or
/// not. A load that OOMs half way is precisely when the question "how
/// much of that was re-quantised?" is worth answering.
fn scopeguard_summary<'a>(
    cache: Option<&'a crate::harness::isq_cache::IsqCache>,
    model_id: &'a str,
) -> impl Drop + 'a {
    struct S<'a>(Option<&'a crate::harness::isq_cache::IsqCache>, &'a str);
    impl Drop for S<'_> {
        fn drop(&mut self) {
            if let Some(c) = self.0 {
                c.log_summary(self.1);
            }
        }
    }
    S(cache, model_id)
}

fn load_dense_inner(
    device: &candle_core::Device,
    config_path: &std::path::Path,
    safetensors_paths: &[std::path::PathBuf],
    model_id: &str,
    quant: Option<candle_core::quantized::GgmlDType>,
    isq_cache: Option<&crate::harness::isq_cache::IsqCache>,
    experts: &ExpertLoad,
) -> anyhow::Result<ModelArch> {
    let (experts_on_host, engine_gguf) = (experts.on_host, experts.gguf.as_deref());
    use anyhow::Context;
    use candle_core::DType;
    use candle_nn::VarBuilder;
    use candle_transformers::models::llama as llama_dense;
    use candle_transformers::models::qwen3 as qwen3_dense;
    use candle_transformers::models::qwen3_moe as qwen3_moe_dense;

    // Report what the cache did, however the load ends: a load that
    // fails part-way is exactly when someone wants to know how much of
    // it was cheap.
    let _summary = scopeguard_summary(isq_cache, model_id);
    let cfg_text = std::fs::read_to_string(config_path).context("read config.json")?;
    crate::harness::candle::check_dense_config_supported(&cfg_text, model_id)?;
    // Peek at model_type to choose the family before the typed
    // deserialize — each family has its own Config.
    let model_type = serde_json::from_str::<serde_json::Value>(&cfg_text)
        .ok()
        .as_ref()
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    tracing::info!(
        model = %model_id,
        model_type = %model_type,
        shards = safetensors_paths.len(),
        "loading dense model from safetensors"
    );

    // bf16 is the canonical distribution dtype for Qwen3 / Llama 3 /
    // Qwen3 MoE; CUDA on Ampere+ has hardware bf16. candle's CPU
    // backend has no bf16 matmul, so the CPU fallback (and the CPU
    // test worker) upcasts to f32 at load.
    let dtype = if device.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };
    // SAFETY: VarBuilder::from_mmaped_safetensors mmaps the files;
    // mutation by another process while we hold the mapping is UB.
    // We trust the HF cache is immutable-by-design.
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(safetensors_paths, dtype, device)
            .context("build VarBuilder over safetensors")?
    };

    match model_type.as_str() {
        "qwen3" => {
            let cfg: qwen3_dense::Config =
                serde_json::from_str(&cfg_text).context("parse Qwen3 config.json")?;
            let model = qwen3_dense::ModelForCausalLM::new(&cfg, vb)
                .map_err(|e| anyhow::anyhow!("build Qwen3 dense model: {e:#}"))?;
            Ok(ModelArch::Qwen3Dense(model))
        }
        "qwen3_moe" => {
            let cfg: qwen3_moe_dense::Config =
                serde_json::from_str(&cfg_text).context("parse Qwen3 MoE config.json")?;
            let model = qwen3_moe_dense::ModelForCausalLM::new(&cfg, vb)
                .map_err(|e| anyhow::anyhow!("build Qwen3 MoE dense model: {e:#}"))?;
            Ok(ModelArch::Qwen3MoeDense(model))
        }
        "llama" => {
            let cfg: llama_dense::LlamaConfig =
                serde_json::from_str(&cfg_text).context("parse Llama config.json")?;
            let config = cfg.into_config(false);
            let cache = llama_dense::Cache::new(true, dtype, &config, device)
                .context("build Llama Cache")?;
            let model = llama_dense::Llama::load(vb, &config)
                .map_err(|e| anyhow::anyhow!("build Llama dense model: {e:#}"))?;
            Ok(ModelArch::LlamaDense(Box::new(
                crate::harness::candle::LlamaDense::from_parts(
                    model,
                    cache,
                    config,
                    dtype,
                    device.clone(),
                ),
            )))
        }
        "qwen3_5" | "qwen3_next" => {
            // `from_config_json` normalises the flat qwen3_next layout
            // (#92) into the nested qwen3_5 shape.
            let cfg = crate::harness::arch::qwen3_5::Config::from_config_json(&cfg_text)
                .context("parse Qwen3-Next (qwen3_5/qwen3_next) config.json")?;
            let sharded_vb = unsafe {
                candle_nn::var_builder::ShardedSafeTensors::var_builder(
                    safetensors_paths,
                    dtype,
                    device,
                )
                .context("build ShardedVarBuilder for Qwen3-Next")?
            };
            let model = crate::harness::arch::qwen3_5::Qwen3_5ForCausalLM::new(cfg, sharded_vb)
                .context("build Qwen3-Next dense model")?;
            Ok(ModelArch::Qwen3_5Dense(model))
        }
        "qwen4_exp" | "qwen4_moe" => {
            // Qwen3.8-Flash-Next. Mirrors the CPU path in
            // `candle::load_arch_dense` — same config type, same
            // sharded backend, same in-situ quantisation.
            //
            // ISQ is not optional for this architecture: the routed
            // experts are 241.6 GB at BF16 (measured from the
            // checkpoint's own headers), against 32.6 GB of card. A
            // load without a `quant` will fail on memory rather than
            // on anything this code can say (#315, #252).
            let cfg = crate::harness::arch::qwen4_exp::config::Config::from_config_json(&cfg_text)
                .context("parse qwen4_exp config.json")?;
            // The native engine serves shapes it has kernels compiled
            // for; any other member of the family is served by candle.
            let geometry = cfg.text_config.geometry();
            if geometry.is_none() && engine_gguf.is_some() {
                tracing::warn!(
                    hidden = cfg.text_config.hidden_size,
                    layers = cfg.text_config.num_hidden_layers,
                    experts = cfg.text_config.num_experts,
                    "no native kernels for this model's shape; serving it without the GGUF engine"
                );
            }
            let engine_gguf = engine_gguf.filter(|_| geometry.is_some());
            #[cfg(feature = "strata-kernels")]
            let _native = geometry.map(crate::cuda::strata::enter);
            // Decided where the checkpoint was fetched, which then held
            // the vision tower's shards only (#429).
            let alone = experts.alone && engine_gguf.is_some();
            let sharded_vb = if alone {
                None
            } else {
                Some(unsafe {
                    candle_nn::var_builder::ShardedSafeTensors::var_builder(
                        safetensors_paths,
                        dtype,
                        device,
                    )
                    .context("build ShardedVarBuilder for qwen4_exp")?
                })
            };
            // A second view of the same checkpoint, bound to host
            // memory, so host-resident experts are read straight there
            // rather than through 5.03 GB of VRAM per layer (#318).
            // Built once for the model: it maps the same files, and
            // mapping is not what costs.
            let host_vb = if experts_on_host && !alone {
                Some(unsafe {
                    candle_nn::var_builder::ShardedSafeTensors::var_builder(
                        safetensors_paths,
                        dtype,
                        &candle_core::Device::Cpu,
                    )
                    .context("build host ShardedVarBuilder for qwen4_exp experts")?
                })
            } else {
                None
            };
            // A byte budget, because what else the card must hold (KV,
            // activations) is the operator's trade to make.
            let tier_budget = crate::harness::arch::qwen3_5::expert_tier::configured_budget_mb()
                .filter(|_| experts_on_host);
            let (external_experts, native_experts) =
                native_expert_source(&cfg, device, experts_on_host, tier_budget, engine_gguf)?;
            // A model built from its GGUF has no candle layers to share
            // the dense projections with.
            let dense_source = if alone {
                None
            } else {
                native_dense_source(&cfg, device, external_experts.is_some(), engine_gguf)?
            };
            let dense = native_dense_dyn(&dense_source);
            // The GGUF that serves the dense projections serves PLE's
            // n-gram table too: 27 GB of IQ4_NL on the model's disk rather
            // than the checkpoint's 102 GB of BF16.
            let ngram_gguf = engine_gguf.filter(|_| dense_source.is_some());
            let expert_tier = tier_budget
                .filter(|_| external_experts.is_none())
                .map(|mb| {
                    tracing::info!(budget_mb = mb, "VRAM expert tier enabled (#318)");
                    crate::harness::arch::qwen3_5::moe::DeviceExpertTier::new(mb << 20)
                });
            #[cfg(feature = "strata-kernels")]
            let mut ledger = VramLedger::start(device, "before the model");
            #[allow(unused_mut)]
            let mut model = if let (true, Some(gguf)) = (alone, engine_gguf) {
                tracing::info!(
                    "building the model from its GGUF: the native engine serves it alone"
                );
                crate::harness::arch::qwen4_exp::model::Qwen4ExpForCausalLM::from_gguf(
                    &cfg, dtype, device, gguf,
                )
                .context("build qwen4_exp model from its GGUF")?
            } else {
                crate::harness::arch::qwen4_exp::model::Qwen4ExpForCausalLM::load(
                    &cfg,
                    dtype,
                    device,
                    sharded_vb
                        .as_ref()
                        .context("no checkpoint to build candle's layers from")?,
                    &crate::harness::arch::qwen4_exp::LoadOptions {
                        quant,
                        safetensors_paths,
                        isq_cache,
                        experts_vb: host_vb.as_ref(),
                        expert_tier,
                        external_experts,
                        dense,
                        ngram_gguf,
                        // Host residency (#318) is what makes a model whose
                        // experts exceed VRAM loadable; everything else in
                        // the model still lands on the device.
                        experts_onto: if experts_on_host {
                            &candle_core::Device::Cpu
                        } else {
                            device
                        },
                    },
                )
                .context("build qwen4_exp model")?
            };
            #[cfg(feature = "strata-kernels")]
            ledger.mark("candle's model");
            if let Some(vision) = qwen4_exp_vision(&cfg_text, safetensors_paths, dtype, device)? {
                model.attach_vision(vision);
            }
            #[cfg(feature = "strata-kernels")]
            {
                ledger.mark("the vision tower");
                let source = native_experts.clone();
                attach_native_decoder(
                    &mut model,
                    &cfg,
                    device,
                    native_experts,
                    dense_source,
                    engine_gguf,
                    &mut ledger,
                )?;
                // Last, so a cache sized from free memory sees what the
                // rest of the model left, a first request included (#433).
                if let Some(source) = source {
                    model.warm_native().context("warm the native engine")?;
                    ledger.mark("the warm-up request");
                    source.fill().context("fill the expert cache")?;
                    ledger.mark("the expert cache");
                }
            }
            #[cfg(not(feature = "strata-kernels"))]
            let _ = (native_experts, dense_source);
            Ok(ModelArch::Qwen4Exp(Box::new(model)))
        }
        other => anyhow::bail!(
            "unrouted supported model_type '{other}' — \
             DENSE_SUPPORTED_MODEL_TYPES and load_dense_inner \
             must stay in sync"
        ),
    }
}

/// qwen4_exp's vision tower (#314), where `NEURON_VISION_DEVICE` puts
/// it: `None` when it is switched off or the checkpoint has none.
///
/// On another card the tower gets its own view of the checkpoint bound
/// there (it is 0.9 GB in shard one), and only its output crosses to the
/// model's card. Loading it there leaves that card's context current on
/// this thread, so the model's is made current again before returning.
fn qwen4_exp_vision(
    cfg_text: &str,
    safetensors_paths: &[std::path::PathBuf],
    dtype: candle_core::DType,
    device: &candle_core::Device,
) -> anyhow::Result<Option<crate::harness::arch::qwen4_exp::model::Vision>> {
    use crate::harness::arch::qwen4_exp::{VisionPlacement, vision_placement};
    let placement = vision_placement();
    if placement == VisionPlacement::Off {
        return Ok(None);
    }
    let v: serde_json::Value = serde_json::from_str(cfg_text).context("parse config.json")?;
    let Some(vcfg) = v.get("vision_config") else {
        return Ok(None);
    };
    let vcfg: crate::harness::arch::qwen3_5::vision::VisionConfig =
        serde_json::from_value(vcfg.clone()).context("parse vision_config")?;
    let started = std::time::Instant::now();
    let vdev = match placement {
        VisionPlacement::Cuda(ordinal) => candle_core::Device::new_cuda(ordinal)
            .with_context(|| format!("open CUDA device {ordinal} for the vision tower"))?,
        _ => device.clone(),
    };
    let vision = crate::harness::arch::qwen4_exp::model::Vision::new(
        crate::harness::arch::qwen4_exp::model::VisionSource {
            config: vcfg,
            paths: safetensors_paths.to_vec(),
            dtype,
        },
        vdev,
    )?;
    #[cfg(feature = "cuda")]
    if let candle_core::Device::Cuda(d) = device {
        d.cuda_stream()
            .context()
            .bind_to_thread()
            .map_err(|e| anyhow::anyhow!("rebind the model's context: {e}"))?;
    }
    tracing::info!(
        device = ?placement,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "qwen4_exp vision tower attached (#314)"
    );
    Ok(Some(vision))
}

type ExternalExperts =
    Option<std::sync::Arc<dyn crate::harness::arch::qwen3_5::moe::ExternalExpertSource>>;

/// Strata's kernels over the GGUF named by `NEURON_STRATA_EXPERT_GGUF`:
/// the model's expert source, and the same source for the native engine.
#[cfg(feature = "strata-kernels")]
fn native_expert_source(
    cfg: &crate::harness::arch::qwen4_exp::config::Config,
    device: &candle_core::Device,
    experts_on_host: bool,
    tier_budget_mb: Option<u64>,
    gguf: Option<&std::path::Path>,
) -> anyhow::Result<(
    ExternalExperts,
    Option<std::sync::Arc<crate::harness::arch::qwen4_exp::native_experts::GgufExpertSource>>,
)> {
    use crate::harness::arch::qwen4_exp::native_experts::{
        CacheSize, GgufExpertSource, NativeExpertFactory,
    };
    let Some(path) = gguf.filter(|_| experts_on_host) else {
        return Ok((None, None));
    };
    // A budget the operator named is kept (an A/B instrument). Without
    // one, the native engine as the only path sizes the cache from what
    // the card has left, since its prompt path borrows from the cache
    // what a prompt needs (#433). Anything else has no cache: candle's
    // prompt path would need the memory the cache took.
    use crate::harness::arch::qwen4_exp::engine_choice;
    let size = match tier_budget_mb {
        Some(mb) => CacheSize::Fixed(mb),
        None if [
            "NEURON_NATIVE_DECODE",
            "NEURON_NATIVE_PREFILL",
            "NEURON_NATIVE_ONLY",
            "NEURON_EXPERT_DEVICE_ROUTING",
        ]
        .iter()
        .all(|k| engine_choice(k, true)) =>
        {
            CacheSize::Free
        }
        None => CacheSize::Off,
    };
    let text = &cfg.text_config;
    let source = GgufExpertSource::open(
        path,
        device,
        text.num_hidden_layers,
        text.num_experts,
        text.hidden_size,
        text.moe_intermediate_size,
        size,
    )?;
    let source = std::sync::Arc::new(source);
    Ok((
        Some(std::sync::Arc::new(NativeExpertFactory(source.clone()))),
        Some(source),
    ))
}

/// With native experts that route on the device, attaches the native
/// decode engine (#427; `NEURON_NATIVE_DECODE=0` keeps candle's): decode tokens then
/// run on it, as captured graphs, after candle's prefill. Its attention
/// caches hold `NEURON_ENGINE_MAX_LEN` positions (default: the prompt cap
/// plus 8,192); a longer sequence returns to candle.
#[cfg(feature = "strata-kernels")]
fn attach_native_decoder(
    model: &mut crate::harness::arch::qwen4_exp::model::Qwen4ExpForCausalLM,
    cfg: &crate::harness::arch::qwen4_exp::config::Config,
    device: &candle_core::Device,
    experts: Option<
        std::sync::Arc<crate::harness::arch::qwen4_exp::native_experts::GgufExpertSource>,
    >,
    dense: DenseSource,
    gguf: Option<&std::path::Path>,
    ledger: &mut VramLedger,
) -> anyhow::Result<()> {
    use crate::harness::arch::qwen4_exp::engine::{decoder::NativeDecoder, weights::Gguf};
    use crate::harness::arch::qwen4_exp::engine_choice;
    let enabled = engine_choice("NEURON_NATIVE_DECODE", true);
    let (Some(experts), Some(path)) = (experts, gguf) else {
        return Ok(());
    };
    if !enabled {
        return Ok(());
    }
    let env_usize = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let max_len = env_usize("NEURON_ENGINE_MAX_LEN")
        .or_else(|| env_usize("NEURON_MAX_PROMPT_TOKENS").map(|n| n + 8192))
        .unwrap_or(24576);
    let started = std::time::Instant::now();
    // When candle's layers are released after load, nothing of theirs
    // may outlive them in the memory the engine keeps (#433). A pool
    // returns memory only in whole chunks; candle loads layer by layer,
    // so a weight the engine shared, or an engine buffer placed in a gap
    // candle left, keeps one of candle's chunks, and the layers' memory
    // around it, from ever being returned: 1.3 GB of a 5090, idle beside
    // a cache that could have held it. So the engine allocates from a
    // pool of its own and uploads its own copy of what it would have
    // shared (1.5 GB more at load, gone with the layers), and candle's
    // pool is left with nothing to keep.
    // The engine orders its own streams (its copies, refills and peer
    // traffic wait on events it records), and captures its decode step
    // as a graph, which cudarc's per-buffer events would break: a
    // capture may not record them (CUDA status 901 on the first step).
    // Buffers made from here on are the engine's and go untracked;
    // whatever was made before keeps its tracking.
    // SAFETY: every buffer made after this is the engine's, and the
    // engine synchronizes its streams itself.
    unsafe { device.as_cuda_device()?.disable_event_tracking() };
    let native_only = engine_choice("NEURON_NATIVE_ONLY", true);
    if native_only {
        crate::harness::arch::qwen4_exp::native_experts::use_fresh_pool(device.as_cuda_device()?)?;
    }
    let mut gguf = Gguf::open(path, device.as_cuda_device()?)?;
    if let Some(dense) = dense.as_ref().filter(|_| !native_only) {
        gguf = gguf.sharing(dense.clone());
    }
    let shared = model.engine_shared_weights();
    let decoder = NativeDecoder::load(&gguf, &cfg.text_config, experts, max_len, shared)
        .context("load the native decode engine")?;
    model.attach_native_decoder(decoder);
    // The engine holds what it shares; the rest goes with candle's layers.
    if let Some(dense) = &dense {
        dense.forget_uploads();
    }
    ledger.mark("the native engine");
    tracing::info!(
        max_len,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "native decode engine attached (#427)"
    );
    // The engine as the only path (#430): candle's layers, and the
    // weights only they read, are released.
    if native_only {
        model
            .release_candle_layers()
            .context("release candle's layers")?;
        tracing::info!(
            max_len,
            "candle's decoder layers released: the native engine is the only path (#430)"
        );
        ledger.mark("releasing candle's layers");
    }
    Ok(())
}

/// What each stage of a load took of the card, logged as it goes: the
/// accounting an expert cache sized from free memory is left with.
#[cfg(feature = "strata-kernels")]
struct VramLedger<'a> {
    device: &'a candle_core::Device,
    free: u64,
}

#[cfg(feature = "strata-kernels")]
impl<'a> VramLedger<'a> {
    fn start(device: &'a candle_core::Device, what: &str) -> Self {
        let free = Self::free(device);
        tracing::info!(stage = what, free_mb = free >> 20, "VRAM ledger");
        Self { device, free }
    }

    /// Logs what the card's free memory moved by since the last mark.
    fn mark(&mut self, after: &str) {
        let free = Self::free(self.device);
        tracing::info!(
            after,
            took_mb = (self.free as i64 - free as i64) >> 20,
            free_mb = free >> 20,
            "VRAM ledger"
        );
        self.free = free;
    }

    /// Free memory once pending work has finished and the default pool
    /// has handed back what it keeps unused; 0 when it cannot be read.
    fn free(device: &candle_core::Device) -> u64 {
        let Ok(cuda) = device.as_cuda_device() else {
            return 0;
        };
        let _ = crate::harness::arch::qwen4_exp::native_experts::trim_default_pool(cuda);
        candle_core::cuda::cudarc::driver::result::mem_get_info()
            .map(|(f, _)| f as u64)
            .unwrap_or(0)
    }
}

#[cfg(not(feature = "strata-kernels"))]
fn native_expert_source(
    _cfg: &crate::harness::arch::qwen4_exp::config::Config,
    _device: &candle_core::Device,
    _experts_on_host: bool,
    _tier_budget_mb: Option<u64>,
    _gguf: Option<&std::path::Path>,
) -> anyhow::Result<(ExternalExperts, ())> {
    Ok((None, ()))
}

/// The GGUF's quantized dense weights, when the experts already come
/// from that GGUF (`NEURON_STRATA_DENSE=0` keeps the checkpoint's).
#[cfg(feature = "strata-kernels")]
type DenseSource =
    Option<std::sync::Arc<crate::harness::arch::qwen4_exp::gguf_dense::GgufDenseSource>>;
/// Nothing to share without the native kernels.
#[cfg(not(feature = "strata-kernels"))]
type DenseSource = Option<std::convert::Infallible>;

#[cfg(feature = "strata-kernels")]
fn native_dense_dyn(
    source: &DenseSource,
) -> Option<std::sync::Arc<dyn crate::harness::arch::qwen3_5::proj::LinearSource>> {
    source
        .clone()
        .map(|s| s as std::sync::Arc<dyn crate::harness::arch::qwen3_5::proj::LinearSource>)
}

#[cfg(not(feature = "strata-kernels"))]
fn native_dense_dyn(
    _source: &DenseSource,
) -> Option<std::sync::Arc<dyn crate::harness::arch::qwen3_5::proj::LinearSource>> {
    None
}

#[cfg(feature = "strata-kernels")]
fn native_dense_source(
    cfg: &crate::harness::arch::qwen4_exp::config::Config,
    device: &candle_core::Device,
    native_experts: bool,
    gguf: Option<&std::path::Path>,
) -> anyhow::Result<DenseSource> {
    use crate::harness::arch::qwen4_exp::gguf_dense::{GgufDenseSource, Heads};
    let text = &cfg.text_config;
    let enabled = crate::harness::arch::qwen4_exp::engine_choice("NEURON_STRATA_DENSE", true);
    let Some(path) = gguf.filter(|_| enabled && native_experts) else {
        return Ok(None);
    };
    let heads = Heads {
        key_heads: text.linear_num_key_heads,
        value_heads: text.linear_num_value_heads,
        head_dim: text.linear_value_head_dim,
    };
    let key_dim = text.linear_num_key_heads * text.linear_key_head_dim;
    let source = GgufDenseSource::open(path, device, heads, key_dim)?;
    Ok(Some(std::sync::Arc::new(source)))
}

#[cfg(not(feature = "strata-kernels"))]
fn native_dense_source(
    _cfg: &crate::harness::arch::qwen4_exp::config::Config,
    _device: &candle_core::Device,
    _native_experts: bool,
    _gguf: Option<&std::path::Path>,
) -> anyhow::Result<DenseSource> {
    Ok(None)
}

/// Load the leader's TP shard on the worker thread. Reads the Comm
/// directly from `state.nccl`; no cross-thread Arc<Comm> transfer.
#[cfg(feature = "cuda")]
fn tp_load_shard_inner(
    state: &mut DeviceWorkerState,
    model_id: &str,
    config_json: &str,
    safetensors_paths: &[std::path::PathBuf],
    dtype: candle_core::DType,
    quant: Option<&str>,
    world_size: u32,
) -> anyhow::Result<TpHandle> {
    use anyhow::Context;
    use candle_nn::var_builder::ShardedSafeTensors;

    let comm = state.nccl.comm().ok_or_else(|| {
        anyhow::anyhow!("TpLoadShard: NcclState has no Comm; call NcclInit first")
    })?;

    let model_type = serde_json::from_str::<serde_json::Value>(config_json)
        .ok()
        .as_ref()
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    // SAFETY: same invariant as the single-GPU dense path — the HF
    // cache files are treated as immutable while the mmap is held.
    let vb = unsafe {
        ShardedSafeTensors::var_builder(safetensors_paths, dtype, &state.device)
            .context("build ShardedVarBuilder over safetensors")?
    };
    let mmap = unsafe {
        candle_core::safetensors::MmapedSafetensors::multi(safetensors_paths)
            .context("build MmapedSafetensors for leader load")?
    };

    let loaded = match model_type.as_str() {
        "qwen3" => {
            let cfg: crate::harness::tp::tp_qwen3::Config = serde_json::from_str(config_json)
                .context("parse Qwen3 Config JSON for leader load")?;
            TpLeaderModel::Qwen3(crate::harness::tp::tp_qwen3::TpQwen3ForCausalLM::load(
                &cfg, &vb, 0, world_size, comm,
            )?)
        }
        "qwen3_5" | "qwen3_next" => {
            let cfg = crate::harness::tp::tp_qwen3_5::Config::from_config_json(config_json)
                .context("parse Qwen3-Next Config JSON for leader load")?;
            let quant_dtype = crate::harness::quant::parse_quant_string(quant)?;
            TpLeaderModel::Qwen3_5(crate::harness::tp::tp_qwen3_5::TpQwen3_5ForCausalLM::load(
                cfg,
                &vb,
                &mmap,
                0,
                world_size,
                comm,
                quant_dtype,
            )?)
        }
        other => anyhow::bail!(
            "TP dispatch: unsupported model_type '{other}' on leader \
             (supported: qwen3, qwen3_5, qwen3_next)"
        ),
    };

    tracing::info!(
        rank = 0,
        model = %model_id,
        model_type = %model_type,
        "loaded TP shard (leader)"
    );

    let handle = TpHandle(state.next_tp_handle);
    state.next_tp_handle = state.next_tp_handle.wrapping_add(1);
    state.tp_models.insert(handle, Box::new(loaded));
    tracing::debug!(
        device_index = state.device_index,
        tp_handle = handle.0,
        slab_size = state.tp_models.len(),
        "device worker: TP model inserted"
    );
    Ok(handle)
}

/// TP-equivalent of [`forward_logits`]: looks up the leader's
/// [`TpLeaderModel`] in the slab, runs its forward, copies the
/// `[vocab]` logits to a CPU `Vec<f32>`. The leader's `Arc<Comm>`
/// clones embedded in the TP layers' AllReduce ops fire from this
/// thread — same thread that bound the CUDA context and that holds
/// the `Comm` in `state.nccl`.
#[cfg(feature = "cuda")]
fn tp_forward_logits(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    tokens: &[u32],
    offset: usize,
) -> anyhow::Result<Vec<f32>> {
    use candle_core::{DType, Tensor};

    let input = Tensor::new(tokens, &state.device)?.unsqueeze(0)?;

    let model = state
        .tp_models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("TpForwardLogits: no model for handle {}", handle.0))?;

    let logits = model.forward(&input, offset)?;
    // ForCausalLM forward returns [B, 1, V] after the trailing
    // .i((.., l - 1.., ..))?.apply(lm_head); squeeze both leading
    // singleton dims to a rank-1 [V] tensor for sampling.
    let logits = logits.squeeze(0)?.squeeze(0)?;
    let logits = logits.to_dtype(DType::F32)?.flatten_all()?;
    let values = logits.to_vec1::<f32>()?;
    Ok(values)
}

/// Run something on the leader's TP draft head (#96).
///
/// The head only exists on the `qwen3_5` arch and only on a model that
/// was asked to load one, so both misses are reported rather than
/// silently skipped.
#[cfg(feature = "cuda")]
fn tp_mtp<T>(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    f: impl FnOnce(&mut super::super::tp::tp_qwen3_5::TpQwen3_5ForCausalLM) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let model = state
        .tp_models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("tp mtp: no model for handle {}", handle.0))?;
    match &mut **model {
        super::super::tp::TpLeaderModel::Qwen3_5(m) => f(m),
        super::super::tp::TpLeaderModel::Qwen3(_) => {
            anyhow::bail!("tp mtp: the qwen3 arch ships no MTP head")
        }
    }
}

/// Load the draft head onto the leader's TP model (#96).
#[cfg(feature = "cuda")]
fn tp_load_mtp_head(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    config_json: &str,
    safetensors_paths: &[String],
) -> anyhow::Result<()> {
    use candle_core::DType;

    let cfg = super::super::tp::tp_qwen3_5::Config::from_config_json(config_json)
        .context("tp mtp: parse config.json")?;
    let paths: Vec<std::path::PathBuf> = safetensors_paths.iter().map(Into::into).collect();
    let device = state.device.clone();
    // SAFETY: the same checkpoint files the shard load already mmapped.
    let vb = unsafe {
        candle_nn::var_builder::ShardedSafeTensors::var_builder(&paths, DType::BF16, &device)?
    };
    tp_mtp(state, handle, |m| m.load_mtp_head(&cfg.text_config, &vb))
}

/// TP mirror of [`forward_logits_multi`] on the leader's shard (#96).
/// The caller has already fanned the matching `GenerateStepMulti` out
/// to the subprocess ranks; the `AllReduce` collectives inside this
/// forward block until they arrive.
#[cfg(feature = "cuda")]
fn tp_forward_logits_multi(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    tokens: &[u32],
    offset: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    use candle_core::{DType, Tensor};

    anyhow::ensure!(
        !tokens.is_empty(),
        "TpForwardLogitsMulti: empty token slice"
    );
    let input = Tensor::new(tokens, &state.device)?.unsqueeze(0)?;
    let model = state
        .tp_models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("TpForwardLogitsMulti: no model for handle {}", handle.0))?;

    // (1, L, vocab) → one CPU row per position.
    let logits = model.forward_multi(&input, offset)?.to_dtype(DType::F32)?;
    let (_, positions, vocab) = logits.dims3()?;
    anyhow::ensure!(
        positions == tokens.len(),
        "TpForwardLogitsMulti: model returned {positions} rows for {} tokens",
        tokens.len()
    );
    let flat: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
}

/// TP-equivalent of [`forward_logits_batch`] on the leader's shard
/// (#98). The caller has already fanned the matching
/// `GenerateStepBatch` out to the subprocess ranks.
#[cfg(feature = "cuda")]
fn tp_forward_logits_batch(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    tokens: &[u32],
    prefix_lens: &[usize],
    padded_len: usize,
    step: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    use candle_core::{DType, Tensor};

    let b = tokens.len();
    anyhow::ensure!(b > 0, "TpForwardLogitsBatch: empty batch");
    anyhow::ensure!(
        prefix_lens.len() == b,
        "TpForwardLogitsBatch: {} prefix_lens for batch of {b}",
        prefix_lens.len()
    );

    let input = Tensor::from_vec(tokens.to_vec(), (b, 1), &state.device)?;
    let model = state
        .tp_models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("TpForwardLogitsBatch: no model for handle {}", handle.0))?;

    let positions: Vec<usize> = prefix_lens.iter().map(|&len| len + step).collect();
    let total_len = padded_len + step + 1;
    let mask = model.batch_decode_mask(prefix_lens, padded_len, total_len)?;
    let logits = model.forward_batch_decode(&input, &positions, mask.as_ref())?;

    let logits = logits.to_dtype(DType::F32)?;
    let (rows, _, vocab) = logits.dims3()?;
    anyhow::ensure!(
        rows == b,
        "TpForwardLogitsBatch: model returned {rows} logits rows for batch of {b}"
    );
    let flat: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
}

/// TP-equivalent of [`assemble_kv_batch`] against the TP slab (#98),
/// keyed by pool-minted snapshot ids.
#[cfg(feature = "cuda")]
fn tp_assemble_kv_batch(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    seqs: &[(u64, usize)],
) -> anyhow::Result<usize> {
    let DeviceWorkerState {
        tp_models,
        tp_kv_snapshots,
        ..
    } = state;
    let mut pairs = Vec::with_capacity(seqs.len());
    for (id, len) in seqs {
        let snap = tp_kv_snapshots.get(&(handle, *id)).ok_or_else(|| {
            anyhow::anyhow!(
                "TpAssembleKvBatch: no snapshot {id} for handle {}",
                handle.0
            )
        })?;
        pairs.push((snap, *len));
    }
    let batch = crate::harness::arch::snapshot::assemble_batch(&pairs)?;
    let model = tp_models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("TpAssembleKvBatch: no model for handle {}", handle.0))?;
    model.restore_kv_cache(&batch.snapshot)?;
    Ok(batch.padded_len)
}

/// TP-equivalent of [`extract_kv_rows`] against the TP slab (#98),
/// storing each extracted row under the caller's pre-minted pool id.
/// Returns total snapshot bytes (budget accounting).
#[cfg(feature = "cuda")]
fn tp_extract_kv_rows(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    rows: &[(usize, usize)],
    padded_len: usize,
    steps: usize,
    snapshot_ids: &[u64],
) -> anyhow::Result<u64> {
    anyhow::ensure!(
        snapshot_ids.len() == rows.len(),
        "TpExtractKvRows: {} rows vs {} snapshot_ids",
        rows.len(),
        snapshot_ids.len()
    );
    let live = state
        .tp_models
        .get(&handle)
        .ok_or_else(|| anyhow::anyhow!("TpExtractKvRows: no model for handle {}", handle.0))?
        .snapshot_kv_cache()?;
    let mut total = 0u64;
    for (&(row, prefix_len), &id) in rows.iter().zip(snapshot_ids) {
        let snap =
            crate::harness::arch::snapshot::extract_row(&live, row, prefix_len, padded_len, steps)?;
        total += snap.size_bytes();
        state.tp_kv_snapshots.insert((handle, id), snap);
    }
    Ok(total)
}

/// Image-bearing leader forward (rank 0). Preprocesses each source
/// `image_data_uris` entry through the same deterministic
/// `preprocess_data_uri` every rank runs, uploads to the leader's
/// device, encodes + splices + forwards via
/// `TpLeaderModel::forward_with_images`, and copies the `[vocab]`
/// logits to CPU. Mirrors the single-GPU `forward_logits_with_images`
/// but on the TP leader's replicated tower.
#[cfg(feature = "cuda")]
fn tp_forward_logits_with_images(
    state: &mut DeviceWorkerState,
    handle: TpHandle,
    tokens: &[u32],
    offset: usize,
    image_token_id: u32,
    image_data_uris: &[String],
    chunk_size: usize,
) -> anyhow::Result<Vec<f32>> {
    use crate::harness::preprocess::{PreprocessProfile, preprocess_data_uri};
    use candle_core::{DType, Tensor};

    if image_data_uris.is_empty() {
        anyhow::bail!("TpForwardLogitsWithImages dispatched with zero images");
    }

    // Preprocess every image into a device-resident (C, H, W) tensor at
    // its native-aspect resized dims (#14). Same `smart_resize` + decode
    // path the subprocess workers run, so the encoded embeddings — and
    // the per-image grids derived from these dims — match across ranks
    // bit-for-bit.
    let profile = PreprocessProfile::qwen3_6();
    let mut pixels: Vec<Tensor> = Vec::with_capacity(image_data_uris.len());
    for (idx, uri) in image_data_uris.iter().enumerate() {
        let (px, h, w) = preprocess_data_uri(uri, &profile)
            .with_context(|| format!("preprocess image[{idx}] (TP leader)"))?;
        let t = Tensor::from_vec(px, (3, h as usize, w as usize), &state.device)?;
        pixels.push(t);
    }

    let model = state.tp_models.get_mut(&handle).ok_or_else(|| {
        anyhow::anyhow!(
            "TpForwardLogitsWithImages: no model for handle {}",
            handle.0
        )
    })?;

    // Chunked prefill (encode once, splice per chunk) — bounded
    // activation, in lockstep with the subprocess ranks.
    let logits =
        model.prefill_with_images_chunked(tokens, offset, &pixels, image_token_id, chunk_size)?;
    let logits = logits.squeeze(0)?.squeeze(0)?;
    let logits = logits.to_dtype(DType::F32)?.flatten_all()?;
    let values = logits.to_vec1::<f32>()?;
    Ok(values)
}

/// Forward step + copy the `[vocab]` logits to a CPU `Vec<f32>` ready
/// for sampling on the async caller. The model's `device()` (CUDA or
/// CPU) determines where the kernel runs; this fn doesn't care.
///
/// On CUDA, the `to_dtype(F32).flatten_all().to_vec1::<f32>()` chain
/// triggers the device → host copy. The copy runs synchronously on
/// this worker thread; the bound context owns the source allocation
/// so the transfer is straightforward.
fn forward_logits(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    tokens: &[u32],
    offset: usize,
) -> anyhow::Result<Vec<f32>> {
    use candle_core::{DType, Tensor};

    // Build the input tensor on the worker's own device. cudarc's
    // primary-context model means `Device::new_cuda(idx)` shares state
    // with the `CudaContext` we bound at startup, so this is the same
    // device the ModelArch was loaded against.
    let input = Tensor::new(tokens, &state.device)?.unsqueeze(0)?;

    let arch = state
        .models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("ForwardLogits: no model for handle {}", handle.0))?;

    let logits = arch.forward(&input, offset)?;
    // Copy to CPU f32. logits is already `[vocab]` (squeeze_to_vocab
    // inside ModelArch::forward). The to_dtype handles bf16/f16 →
    // f32 promotion for the sampler.
    let logits = logits.to_dtype(DType::F32)?.flatten_all()?;
    let values = logits.to_vec1::<f32>()?;
    Ok(values)
}

/// [`Job::ForwardGreedy`]: [`forward_logits`], or only the token when
/// the model picks it on the device.
fn forward_greedy(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    tokens: &[u32],
    offset: usize,
    pick: &crate::harness::sampler::GreedyPick,
) -> anyhow::Result<crate::harness::sampler::Next<Vec<f32>>> {
    use crate::harness::sampler::Next;
    use candle_core::{DType, Tensor};
    let input = Tensor::new(tokens, &state.device)?.unsqueeze(0)?;
    let arch = state
        .models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("ForwardGreedy: no model for handle {}", handle.0))?;
    Ok(match arch.forward_greedy(&input, offset, pick)? {
        Next::Token(t) => Next::Token(t),
        Next::Logits(logits) => Next::Logits(
            logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        ),
    })
}

/// [`Job::ForwardLogitsCut`]: the prompt in one pass, keeping its cut.
fn forward_logits_cut(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    tokens: &[u32],
    offset: usize,
    cut: usize,
) -> anyhow::Result<Option<Vec<f32>>> {
    use candle_core::{DType, Tensor};
    let input = Tensor::new(tokens, &state.device)?.unsqueeze(0)?;
    let arch = state
        .models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("ForwardLogitsCut: no model for handle {}", handle.0))?;
    let Some(logits) = arch.prefill_with_snapshot(&input, offset, cut)? else {
        return Ok(None);
    };
    Ok(Some(
        logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
    ))
}

/// [`Job::SnapshotCut`]: the kept cut's snapshot, stored beside those
/// [`Job::SnapshotKv`] takes.
fn snapshot_cut(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
) -> anyhow::Result<Option<(KvSnapshotId, u64)>> {
    let arch = state
        .models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("SnapshotCut: no model for handle {}", handle.0))?;
    let Some(snap) = arch.snapshot_at_cut()? else {
        return Ok(None);
    };
    let id = KvSnapshotId(state.next_kv_snapshot_id);
    state.next_kv_snapshot_id = state.next_kv_snapshot_id.wrapping_add(1);
    let bytes = snap.size_bytes();
    state.kv_snapshots.insert((handle, id.0), snap);
    Ok(Some((id, bytes)))
}

/// Assemble stored per-sequence snapshots into a batched cache state
/// and install it as the model's live state (#98). Split-borrows the
/// snapshot map (immutable) and the model slab (mutable) — disjoint
/// fields of the worker state.
fn assemble_kv_batch(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    seqs: &[(KvSnapshotId, usize)],
) -> anyhow::Result<usize> {
    let DeviceWorkerState {
        models,
        kv_snapshots,
        ..
    } = state;
    let mut pairs = Vec::with_capacity(seqs.len());
    for (id, len) in seqs {
        let snap = kv_snapshots.get(&(handle, id.0)).ok_or_else(|| {
            anyhow::anyhow!(
                "AssembleKvBatch: no snapshot {} for handle {}",
                id.0,
                handle.0
            )
        })?;
        pairs.push((snap, *len));
    }
    let batch = crate::harness::arch::snapshot::assemble_batch(&pairs)?;
    let arch = models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("AssembleKvBatch: no model for handle {}", handle.0))?;
    arch.restore_kv_cache(&batch.snapshot)?;
    Ok(batch.padded_len)
}

/// Extract live batched-state rows into stored per-sequence snapshots
/// (#98) — see `Job::ExtractKvRows`. Captures the live state once
/// (shallow attention KV, deep-copied GDN) and slices each requested
/// row out gap-free.
fn extract_kv_rows(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    rows: &[(usize, usize)],
    padded_len: usize,
    steps: usize,
) -> anyhow::Result<Vec<(KvSnapshotId, u64)>> {
    let live = state
        .models
        .get(&handle)
        .ok_or_else(|| anyhow::anyhow!("ExtractKvRows: no model for handle {}", handle.0))?
        .snapshot_kv_cache()?;
    let mut out = Vec::with_capacity(rows.len());
    for &(row, prefix_len) in rows {
        let snap =
            crate::harness::arch::snapshot::extract_row(&live, row, prefix_len, padded_len, steps)?;
        let id = KvSnapshotId(state.next_kv_snapshot_id);
        state.next_kv_snapshot_id = state.next_kv_snapshot_id.wrapping_add(1);
        let bytes = snap.size_bytes();
        state.kv_snapshots.insert((handle, id.0), snap);
        out.push((id, bytes));
    }
    tracing::debug!(
        handle = handle.0,
        rows = rows.len(),
        stored = state.kv_snapshots.len(),
        "device worker: batch rows extracted"
    );
    Ok(out)
}

/// One lockstep batched decode step (#98). Builds the `(B, 1)` input
/// on the worker's device, derives per-row positions and the padding
/// mask, and copies each row's logits back to CPU — same
/// "tensors never escape the worker" contract as `forward_logits`.
/// Logits at every position of a multi-token forward (#96).
///
/// The tensors stay on the worker thread; only CPU rows cross back, one
/// per position. At K+1 = 5 positions and a 248k vocabulary that is
/// ~5 MB a round — acceptable while this is a measurement path, and the
/// first thing to replace with a device-side argmax if the draft/verify
/// loop ever runs on it in production.
fn forward_logits_multi(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    tokens: &[u32],
    offset: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    use candle_core::{DType, Tensor};

    anyhow::ensure!(!tokens.is_empty(), "ForwardLogitsMulti: empty token slice");
    let input = Tensor::new(tokens, &state.device)?.unsqueeze(0)?;
    let arch = state
        .models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("ForwardLogitsMulti: no model for handle {}", handle.0))?;

    // (1, L, vocab) → one CPU row per position.
    let logits = arch.forward_multi(&input, offset)?.to_dtype(DType::F32)?;
    let (_, positions, vocab) = logits.dims3()?;
    anyhow::ensure!(
        positions == tokens.len(),
        "ForwardLogitsMulti: model returned {positions} rows for {} tokens",
        tokens.len()
    );
    let flat: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
}

fn forward_logits_batch(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    tokens: &[u32],
    prefix_lens: &[usize],
    padded_len: usize,
    step: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    use candle_core::{DType, Tensor};

    let b = tokens.len();
    anyhow::ensure!(b > 0, "ForwardLogitsBatch: empty batch");
    anyhow::ensure!(
        prefix_lens.len() == b,
        "ForwardLogitsBatch: {} prefix_lens for batch of {b}",
        prefix_lens.len()
    );

    let input = Tensor::from_vec(tokens.to_vec(), (b, 1), &state.device)?;
    let arch = state
        .models
        .get_mut(&handle)
        .ok_or_else(|| anyhow::anyhow!("ForwardLogitsBatch: no model for handle {}", handle.0))?;

    let positions: Vec<usize> = prefix_lens.iter().map(|&len| len + step).collect();
    let total_len = padded_len + step + 1;
    let mask = arch.batch_decode_mask(prefix_lens, padded_len, total_len)?;
    let logits = arch.forward_batch_decode(&input, &positions, mask.as_ref())?;

    // (B, 1, vocab) → per-row CPU Vec<f32>.
    let logits = logits.to_dtype(DType::F32)?;
    let (rows, _, vocab) = logits.dims3()?;
    anyhow::ensure!(
        rows == b,
        "ForwardLogitsBatch: model returned {rows} logits rows for batch of {b}"
    );
    let flat: Vec<f32> = logits.flatten_all()?.to_vec1()?;
    Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
}

/// Run the LM forward with vision-tower image splicing. Stage B3.
///
/// Encodes each image through the vision tower (`VisionTower::forward`,
/// dispatched via `ModelArch::encode_image`), concatenates the
/// resulting embeddings into a single `(N_total, hidden)` tensor, and
/// passes it to `ModelArch::forward_with_vision` along with the
/// prompt-expanded `tokens`. Image embeddings never leave the device.
///
/// Returns CPU `[vocab]` logits — same shape contract as
/// `ForwardLogits` so the async sampler doesn't have to branch on the
/// presence of images.
fn forward_logits_with_images(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    tokens: &[u32],
    offset: usize,
    images: Vec<ImageInput>,
    image_token_id: u32,
) -> anyhow::Result<Vec<f32>> {
    use candle_core::{DType, Tensor};

    if images.is_empty() {
        anyhow::bail!("ForwardLogitsWithImages dispatched with zero images");
    }

    // Reconstruct the preprocessed pixels into device-resident
    // `(C, H, W)` tensors first (immutable `state.device` borrow), then
    // take the `&mut` model borrow for the chunked prefill below.
    let mut image_pixels: Vec<Tensor> = Vec::with_capacity(images.len());
    for (idx, img) in images.into_iter().enumerate() {
        anyhow::ensure!(
            img.pixels.len() == img.c * img.h * img.w,
            "ForwardLogitsWithImages: image[{idx}] pixels length {} does not match shape ({}, {}, {})",
            img.pixels.len(),
            img.c,
            img.h,
            img.w,
        );
        image_pixels.push(Tensor::from_vec(
            img.pixels,
            (img.c, img.h, img.w),
            &state.device,
        )?);
    }

    let arch = state.models.get_mut(&handle).ok_or_else(|| {
        anyhow::anyhow!("ForwardLogitsWithImages: no model for handle {}", handle.0)
    })?;
    let chunk_size = arch
        .prefill_chunk()
        .unwrap_or_else(crate::harness::candle::prefill_chunk_tokens);

    // Chunked image prefill (#18): encode once, walk the prompt in
    // `chunk_size` windows splicing per-chunk image-pad rows — parity
    // with the TP path so a long single-GPU vision context serves
    // instead of single-shot OOMing. Returns the final chunk's
    // `[vocab]` logits.
    let logits = arch
        .prefill_with_images_chunked(tokens, offset, &image_pixels, image_token_id, chunk_size)
        .context("chunked vision prefill")?;
    let values = logits
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(values)
}

/// Run the vision tower on a single preprocessed image. Stage A5.
///
/// `pixels` is a row-major `(c, h, w)` f32 image that the async-side
/// `harness::preprocess` produced. We reconstruct the tensor on the
/// worker's device (the same device the model was loaded against),
/// call `arch.encode_image`, and copy the resulting
/// `(N_lm_tokens, hidden_size)` embedding back to CPU f32.
///
/// Returns the flattened embedding as a `Vec<f32>` — the caller knows
/// the LM-side token count from `VisionTower::lm_tokens_for(h, w)`
/// and reshapes accordingly. Stage B introduces a device-resident
/// embedding-slab variant that avoids this round-trip when the next
/// forward call needs the result.
fn encode_image(
    state: &mut DeviceWorkerState,
    handle: ArchHandle,
    pixels: Vec<f32>,
    c: usize,
    h: usize,
    w: usize,
) -> anyhow::Result<Vec<f32>> {
    use candle_core::{DType, Tensor};

    anyhow::ensure!(
        pixels.len() == c * h * w,
        "EncodeImage: pixels length {} does not match shape ({c}, {h}, {w})",
        pixels.len()
    );
    let image = Tensor::from_vec(pixels, (c, h, w), &state.device)?;

    let arch = state
        .models
        .get(&handle)
        .ok_or_else(|| anyhow::anyhow!("EncodeImage: no model for handle {}", handle.0))?;

    let embed = arch.encode_image(&image)?;
    let values = embed
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(values)
}

/// Reply to a job with the poisoned-worker error. Used when the worker
/// has flipped into drain-only mode after a CUDA driver error.
///
/// `Job::Shutdown` is filtered before reaching this fn so the match
/// only needs the data-carrying variants. As phases 2–4 add more
/// variants the match here grows; every variant must reply with the
/// poisoned error so callers never hang waiting for a worker that's
/// no longer running CUDA.
fn drain_poisoned(job: Job, device_index: u32) {
    let err = || anyhow::anyhow!("device worker for device {device_index} is poisoned");
    match job {
        Job::QueryVram { reply } => {
            let _ = reply.send(Err(err()));
        }
        Job::LoadGguf { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::LoadDense { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::DropArch { reply, .. } => {
            // Drop reply is `()` — no error path. Send the unit so the
            // caller's await resolves; the model handle is leaked in
            // the worker's slab, but the whole slab gets `mem::forget`
            // on shutdown anyway per the poisoned-thread design.
            let _ = reply.send(());
        }
        Job::ClearKv { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::SnapshotKv { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::RestoreKv { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::DropKvSnapshot { reply, .. } => {
            // Same shape as DropArch: unit reply so the caller's await
            // resolves; the snapshot leaks with the rest of the slab
            // per the poisoned-thread design.
            let _ = reply.send(());
        }
        Job::ForwardLogits { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::AssembleKvBatch { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::ForwardGreedy { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::ForwardLogitsCut { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::SnapshotCut { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::ForwardLogitsMulti { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::ForwardLogitsBatch { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::ExtractKvRows { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::EncodeImage { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::LoadImage { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::DropImage { reply, .. } => {
            let _ = reply.send(());
        }
        Job::GenerateImage { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::LoadDecision { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::DropDecision { reply, .. } => {
            let _ = reply.send(());
        }
        Job::Decide { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::LoadAudio { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::DropAudio { reply, .. } => {
            let _ = reply.send(());
        }
        Job::GenerateAudio { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::ForwardLogitsWithImages { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::NcclInit { reply, .. } => {
            let _ = reply.send(crate::harness::tp::rpc::WorkerResponse::Error {
                kind: "device_worker_poisoned".into(),
                message: format!("device worker {device_index} poisoned"),
            });
        }
        #[cfg(feature = "cuda")]
        Job::GetLeaderComm { reply } => {
            let _ = reply.send(None);
        }
        Job::NcclSanity { reply } => {
            let _ = reply.send(crate::harness::tp::rpc::WorkerResponse::Error {
                kind: "device_worker_poisoned".into(),
                message: format!("device worker {device_index} poisoned"),
            });
        }
        #[cfg(feature = "cuda")]
        Job::TpLoadShard { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::DropTp { reply, .. } => {
            let _ = reply.send(());
        }
        #[cfg(feature = "cuda")]
        Job::TpClearKv { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpSnapshotKv { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpRestoreKv { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpForwardLogitsBatch { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpAssembleKvBatch { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpExtractKvRows { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpDropKvSnapshot { reply, .. } => {
            // Bookkeeping-only — unit reply so eviction never wedges
            // on a poisoned worker (same shape as DropKvSnapshot).
            let _ = reply.send(());
        }
        #[cfg(feature = "cuda")]
        Job::TpLoadMtpHead { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpMtpPrefillChunk { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpMtpDraft { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpMtpAdvance { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpForwardLogitsMulti { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpForwardLogits { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        #[cfg(feature = "cuda")]
        Job::TpForwardLogitsWithImages { reply, .. } => {
            let _ = reply.send(Err(err()));
        }
        Job::Shutdown => {
            // Filtered by the matches!() guard in run(); reaching
            // here would be a logic error.
            unreachable!("Shutdown is filtered before drain_poisoned");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every architecture the preflight admits must have a loader arm
    /// on **this** path, not only on the CPU one in
    /// `candle::load_arch_dense`.
    ///
    /// There are two dense loaders — the worker's (every CUDA load)
    /// and candle's (the CPU fallback) — and one list gating both.
    /// `qwen4_exp` was added to the list and to the CPU loader, so it
    /// passed preflight and then hit the "unrouted supported
    /// model_type" bail here: on a GPU host the model was
    /// unloadable, in about 200 ms, having read nothing. The bail's
    /// own comment said the two must stay in sync; nothing checked.
    ///
    /// A bare `{"model_type": ...}` reaches the arm and then fails on
    /// the typed parse, which is fine — this asserts only that an arm
    /// exists to fail in.
    #[test]
    fn every_supported_dense_model_type_has_a_loader_arm() {
        let dir = tempfile::tempdir().unwrap();
        for model_type in crate::harness::candle::DENSE_SUPPORTED_MODEL_TYPES {
            let path = dir.path().join(format!("{model_type}.json"));
            std::fs::write(&path, format!(r#"{{"model_type": "{model_type}"}}"#)).unwrap();
            let msg = match load_dense_inner(
                &candle_core::Device::Cpu,
                &path,
                &[],
                model_type,
                None,
                None,
                &ExpertLoad::default(),
            ) {
                Ok(_) => panic!("a bare config must not build a model"),
                Err(e) => format!("{e:#}"),
            };
            assert!(
                !msg.contains("unrouted"),
                "`{model_type}` is in DENSE_SUPPORTED_MODEL_TYPES but load_dense_inner \
                 has no arm for it: {msg}"
            );
        }
    }
}
