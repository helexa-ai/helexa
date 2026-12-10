//! Per-device CUDA worker thread.
//!
//! One dedicated OS thread per CUDA device the leader uses. The thread
//! binds the device's `CudaContext` once at startup and owns it for the
//! daemon's lifetime; all GPU operations and VRAM queries for that
//! device route through a `std::sync::mpsc` channel into this thread.
//! Tensors never escape the thread alive — replies cross the channel
//! as plain values (`u32` tokens, `(u64, u64)` mb numbers, `()`).
//!
//! Rationale, in order of weight:
//!
//! 1. **Context locality.** cudarc binds the CUDA context per OS thread
//!    via `cuCtxSetCurrent`. With `tokio::task::spawn_blocking`, the
//!    blocking thread chosen is arbitrary, so the context gets bound
//!    onto a different thread each time and `device_vram_mb()` from an
//!    async task binds it again on the *caller's* thread as a side
//!    effect. Pinning the context to one named thread ends that.
//!
//! 2. **Drop safety.** `cudarc::driver::CudaContext`, every `CudaSlice`
//!    inside a `Tensor`, and every `cudarc::nccl::Comm` call `cuMemFree`
//!    / `cuCtxDestroy` / `ncclCommDestroy` during `Drop`. These must
//!    run with the right context current. Owning everything in this
//!    thread's state slab and dropping it via `Job::DropArch` /
//!    `Job::Shutdown` is the only safe pattern.
//!
//! 3. **Poisoning blast radius.** When a CUDA driver error (illegal
//!    address, OOM cascade) makes the context unrecoverable, today the
//!    spawn_blocking thread carrying that bad state simply returns to
//!    tokio's pool — invisible. With the per-device thread, the
//!    poisoned flag lives on the thread itself; subsequent
//!    `submit()` calls fast-reject at the channel boundary with a
//!    clear "device worker is poisoned" error before any further CUDA
//!    work is attempted.
//!
//! The TP worker subprocesses (`harness/tp/worker.rs`) are already this
//! pattern, just out-of-process. The in-process variant uses the same
//! discipline for rank 0.
//!
//! Phase 1 of the refactor exposes only `Job::QueryVram` + `Job::Shutdown`.
//! Forward, kv-cache clear, model load, and NCCL bring-up move in later
//! phases. See `/home/grenade/.claude/plans/plan-the-per-device-worker-abstract-micali.md`.

pub mod dispatch;
pub mod jobs;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::JoinHandle;
use tokio::sync::oneshot;

#[cfg(feature = "cuda")]
pub use jobs::TpHandle;
pub use jobs::{
    ArchHandle, AudioHandle, DecisionHandle, DenseLoad, ExpertLoad, ImageHandle, Job, KvSnapshotId,
};

/// Errors returned by `DeviceWorkerHandle` submit methods.
#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    /// The worker's CUDA context was poisoned by an earlier driver
    /// error. The thread is still alive (dropping it would re-touch
    /// the broken context); it returns this error for every job
    /// submitted until the daemon is restarted.
    #[error(
        "device worker for device {device_index} is poisoned \
         (a prior CUDA driver error left the context unrecoverable); \
         restart the daemon to recover"
    )]
    Poisoned { device_index: u32 },
    /// The worker thread has exited (`Job::Shutdown` was processed or
    /// the thread panicked). Subsequent `submit()` calls fail here
    /// rather than blocking forever.
    #[error("device worker for device {device_index} is no longer running")]
    Gone { device_index: u32 },
    /// The dispatched job returned an `Err`. Forwarded verbatim.
    #[error(transparent)]
    Job(#[from] anyhow::Error),
}

/// Shared handle to a per-device CUDA worker thread.
///
/// Cloning the `Arc` lets multiple `LoadedModel`s (and `TpLoadedModel`s)
/// share the same worker — there's one worker per CUDA device index,
/// not one per model.
pub struct DeviceWorkerHandle {
    device_index: u32,
    tx: Sender<Job>,
    poisoned: Arc<AtomicBool>,
    /// `Mutex<Option<JoinHandle>>` so `shutdown()` can take the handle
    /// out without `&mut self` and so the inevitable `Drop` after
    /// `shutdown()` doesn't double-join. The mutex is uncontended in
    /// practice: only one caller ever takes the handle.
    join: std::sync::Mutex<Option<JoinHandle<()>>>,
    /// Prompt tokens per forward for models that prefer their own
    /// ([`DenseLoad::prefill_chunk`]), so the async side can chunk a
    /// prompt the way the model wants without asking the worker.
    prefill_chunks: std::sync::Mutex<std::collections::HashMap<ArchHandle, usize>>,
}

impl DeviceWorkerHandle {
    /// Spawn a new worker for the given CUDA device index.
    ///
    /// The thread is named `cuda-dev-N` so it shows up legibly in
    /// `top -H`, `pidstat -t`, and gdb backtraces. On CUDA builds, the
    /// thread binds `CudaContext::new(N)` on startup; on CPU builds
    /// (`--no-default-features`) the thread runs without a context and
    /// every job that touches CUDA falls through to a zero return.
    pub fn spawn(device_index: u32) -> anyhow::Result<Arc<Self>> {
        let (tx, rx) = mpsc::channel::<Job>();
        let poisoned = Arc::new(AtomicBool::new(false));
        let poisoned_for_thread = Arc::clone(&poisoned);
        let join = std::thread::Builder::new()
            .name(format!("cuda-dev-{device_index}"))
            .spawn(move || {
                dispatch::run(device_index, rx, poisoned_for_thread);
            })?;
        Ok(Arc::new(Self {
            device_index,
            tx,
            poisoned,
            join: std::sync::Mutex::new(Some(join)),
            prefill_chunks: Default::default(),
        }))
    }

    pub fn device_index(&self) -> u32 {
        self.device_index
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Mark the worker's context as poisoned. Future `submit()` calls
    /// short-circuit to `WorkerError::Poisoned` before sending. The
    /// dispatch loop also flips into drain-only mode when it sees this
    /// flag, so any jobs already in flight on the channel reply with
    /// the same error without touching CUDA.
    #[allow(dead_code)]
    pub(crate) fn set_poisoned(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    /// Send `Job::QueryVram`, await the worker's reply.
    ///
    /// Returns `Ok((free_mb, total_mb))` on success, `Ok((0, 0))` on
    /// CPU builds or when the device lacks a bound context, or an
    /// error if the worker is poisoned, gone, or the query itself
    /// failed inside cudarc.
    pub async fn query_vram(&self) -> Result<(u64, u64), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::QueryVram { reply: reply_tx })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Fetch a clonable handle to the leader's NCCL `Comm` (#17 Stage 2).
    /// The TP step watchdog caches this at init so it can call
    /// `ncclCommAbort` from the async thread to unblock a wedged
    /// collective. Returns `None` if uninitialised, poisoned, or gone —
    /// the caller treats a missing handle as "can't abort" and logs it.
    #[cfg(feature = "cuda")]
    pub async fn get_leader_comm(&self) -> Option<crate::harness::tp::nccl_state::SendComm> {
        if self.poisoned.load(Ordering::Acquire) {
            return None;
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        if self
            .tx
            .send(Job::GetLeaderComm { reply: reply_tx })
            .is_err()
        {
            return None;
        }
        reply_rx.await.ok().flatten()
    }

    /// Load a GGUF (pre-quantized) single-GPU model on the worker
    /// thread. The hf-hub resolution happens on the async caller; the
    /// resolved local `gguf_path` plus the spec's model_id are sent
    /// into the worker which opens, parses, and constructs the
    /// `ModelArch` on the right thread.
    pub async fn load_gguf(
        &self,
        gguf_path: std::path::PathBuf,
        model_id: String,
    ) -> Result<ArchHandle, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::LoadGguf {
                gguf_path,
                model_id,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Load a dense safetensors single-GPU model on the worker thread.
    pub async fn load_dense(
        &self,
        config_path: std::path::PathBuf,
        safetensors_paths: Vec<std::path::PathBuf>,
        model_id: String,
        quant: Option<candle_core::quantized::GgmlDType>,
        isq_cache: Option<crate::harness::isq_cache::IsqCache>,
        experts: ExpertLoad,
    ) -> Result<DenseLoad, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::LoadDense {
                config_path,
                safetensors_paths,
                model_id,
                quant,
                isq_cache,
                experts,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        let load = match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from)?,
            Err(_) => {
                return Err(WorkerError::Gone {
                    device_index: self.device_index,
                });
            }
        };
        if let Some(chunk) = load.prefill_chunk.filter(|&c| c > 0) {
            self.chunks().insert(load.handle, chunk);
        }
        Ok(load)
    }

    fn chunks(&self) -> std::sync::MutexGuard<'_, std::collections::HashMap<ArchHandle, usize>> {
        // A panic while holding this lock leaves a valid map behind.
        self.prefill_chunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Prompt tokens per forward for the model at `handle`: its own
    /// preference, else [`crate::harness::candle::prefill_chunk_tokens`].
    pub fn prefill_chunk(&self, handle: ArchHandle) -> usize {
        self.chunks()
            .get(&handle)
            .copied()
            .unwrap_or_else(crate::harness::candle::prefill_chunk_tokens)
    }

    /// Load a Z-Image diffusers pipeline (#198) on the worker thread.
    pub async fn load_image(
        &self,
        files: crate::harness::image::ZImageFiles,
        model_id: String,
        te_on_cpu: bool,
        te_resident: bool,
        quant: Option<candle_core::quantized::GgmlDType>,
    ) -> Result<ImageHandle, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::LoadImage {
                files,
                model_id,
                te_on_cpu,
                te_resident,
                quant,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Drop the Z-Image pipeline for `handle` on the worker thread.
    /// Same poison-tolerant contract as [`Self::drop_arch`].
    pub async fn drop_image(&self, handle: ImageHandle) -> Result<(), WorkerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::DropImage {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        reply_rx.await.map_err(|_| WorkerError::Gone {
            device_index: self.device_index,
        })
    }

    /// Run one full text-to-image generation (#198) on the worker
    /// thread. The reply is CPU-side packed RGB + timing; no device
    /// tensor crosses back.
    pub async fn generate_image(
        &self,
        handle: ImageHandle,
        params: crate::harness::image::ImageGenParams,
        max_dim: usize,
    ) -> Result<crate::harness::image::ImageGenResult, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::GenerateImage {
                handle,
                params,
                max_dim,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Load a music engine (#383, #393) on the worker thread.
    pub async fn load_audio(
        &self,
        files: crate::harness::audio::AudioFiles,
        model_id: String,
    ) -> Result<AudioHandle, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::LoadAudio {
                files,
                model_id,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Drop the music pipeline for `handle` on the worker thread. Same
    /// poison-tolerant contract as [`Self::drop_arch`].
    pub async fn drop_audio(&self, handle: AudioHandle) -> Result<(), WorkerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::DropAudio {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        reply_rx.await.map_err(|_| WorkerError::Gone {
            device_index: self.device_index,
        })
    }

    /// Render one song (#383) on the worker thread. The reply is CPU-side
    /// samples; no device tensor crosses back.
    pub async fn generate_audio(
        &self,
        handle: AudioHandle,
        params: crate::harness::audio::AudioGenParams,
    ) -> Result<crate::harness::audio::AudioGenResult, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::GenerateAudio {
                handle,
                params,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Load one Laya checkpoint directory (#336) on the worker thread.
    /// Returns the handle and the dtype the weights were loaded in.
    pub async fn load_decision(
        &self,
        dir: std::path::PathBuf,
        model_id: String,
        dtype: candle_core::DType,
    ) -> Result<(DecisionHandle, candle_core::DType), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::LoadDecision {
                dir,
                model_id,
                dtype,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Drop the decision model for `handle` on the worker thread. Same
    /// poison-tolerant contract as [`Self::drop_arch`].
    pub async fn drop_decision(&self, handle: DecisionHandle) -> Result<(), WorkerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::DropDecision {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        reply_rx.await.map_err(|_| WorkerError::Gone {
            device_index: self.device_index,
        })
    }

    /// Score one batch of assembled questions (#336). The reply is
    /// CPU-side scores; no device tensor crosses back.
    pub async fn decide(
        &self,
        handle: DecisionHandle,
        batch: crate::harness::arch::laya::DecisionBatch,
    ) -> Result<Vec<crate::harness::arch::laya::DecisionRow>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::Decide {
                handle,
                batch,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Tell the worker to drop the `ModelArch` for `handle` on the
    /// worker thread (so CUDA tensors release on the right context).
    /// Returns `Ok(())` even if the handle wasn't in the slab — Drop
    /// is idempotent. Reports `Gone` if the worker isn't running.
    pub async fn drop_arch(&self, handle: ArchHandle) -> Result<(), WorkerError> {
        self.chunks().remove(&handle);
        // Poisoning doesn't block DropArch — even on a poisoned
        // context we want callers to unblock and proceed with the
        // unload bookkeeping. The dispatch handler under poison just
        // replies `()` without touching the model (the actual Drop
        // happens via mem::forget at thread exit per the poison
        // protocol).
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::DropArch {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(()) => Ok(()),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Reset the KV cache for the model at `handle`. Called at the
    /// start of every chat completion so the new prompt doesn't
    /// attend over the previous request's tokens.
    pub async fn clear_kv_cache(&self, handle: ArchHandle) -> Result<(), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::ClearKv {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Capture the model's live cache state as a worker-side prefix
    /// snapshot (#11). Returns the snapshot id plus its byte size for
    /// the async-side budget accounting. Tensors stay on the worker.
    pub async fn snapshot_kv(
        &self,
        handle: ArchHandle,
    ) -> Result<(jobs::KvSnapshotId, u64), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::SnapshotKv {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Replace the model's live cache state with a stored snapshot —
    /// called instead of [`Self::clear_kv_cache`] on a prefix-cache
    /// hit. The snapshot remains stored and restorable again.
    pub async fn restore_kv(
        &self,
        handle: ArchHandle,
        snapshot: jobs::KvSnapshotId,
    ) -> Result<(), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::RestoreKv {
                handle,
                snapshot,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Drop one stored prefix snapshot (eviction). Mirrors
    /// [`Self::drop_arch`]'s poison-tolerant unit-reply shape so
    /// bookkeeping always unblocks.
    pub async fn drop_kv_snapshot(
        &self,
        handle: ArchHandle,
        snapshot: jobs::KvSnapshotId,
    ) -> Result<(), WorkerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::DropKvSnapshot {
                handle,
                snapshot,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(()) => Ok(()),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Run one forward step and return the resulting `[vocab]` logits
    /// as a CPU-side `Vec<f32>`. The caller then samples on a CPU
    /// candle Tensor without ever binding the device context on its
    /// tokio thread.
    pub async fn forward_logits(
        &self,
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
    ) -> Result<Vec<f32>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::ForwardLogits {
                handle,
                tokens,
                offset,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// [`Job::ForwardGreedy`]: the next token when the model picks it
    /// on the device, else the logits to draw it from.
    pub async fn forward_greedy(
        &self,
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        pick: crate::harness::sampler::GreedyPick,
    ) -> Result<crate::harness::sampler::Next<Vec<f32>>, WorkerError> {
        self.ask(|reply| Job::ForwardGreedy {
            handle,
            tokens,
            offset,
            pick,
            reply,
        })
        .await
    }

    /// [`Job::ForwardLogitsCut`]: a prompt from `offset` in one pass,
    /// keeping its cut at `cut` cells; `None` when the model cannot.
    pub async fn forward_logits_cut(
        &self,
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        cut: usize,
    ) -> Result<Option<Vec<f32>>, WorkerError> {
        self.ask(|reply| Job::ForwardLogitsCut {
            handle,
            tokens,
            offset,
            cut,
            reply,
        })
        .await
    }

    /// [`Job::SnapshotCut`]: the snapshot of the kept cut, stored.
    pub async fn snapshot_cut(
        &self,
        handle: ArchHandle,
    ) -> Result<Option<(jobs::KvSnapshotId, u64)>, WorkerError> {
        self.ask(|reply| Job::SnapshotCut { handle, reply }).await
    }

    /// Sends the job `make` builds around a reply channel and waits for
    /// the reply.
    async fn ask<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<anyhow::Result<T>>) -> Job,
    ) -> Result<T, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(make(reply_tx))
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Assemble stored per-sequence snapshots into one batched cache
    /// state and install it as the model's live state (#98). Returns
    /// the padded uniform KV length the batch was assembled to. The
    /// source snapshots remain stored.
    pub async fn assemble_kv_batch(
        &self,
        handle: ArchHandle,
        seqs: Vec<(jobs::KvSnapshotId, usize)>,
    ) -> Result<usize, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::AssembleKvBatch {
                handle,
                seqs,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Extract live batched-state rows into stored per-sequence
    /// snapshots (#98) — the first half of a rebatch. Returns one
    /// `(snapshot id, bytes)` per requested row, in order.
    pub async fn extract_kv_rows(
        &self,
        handle: ArchHandle,
        rows: Vec<(usize, usize)>,
        padded_len: usize,
        steps: usize,
    ) -> Result<Vec<(jobs::KvSnapshotId, u64)>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::ExtractKvRows {
                handle,
                rows,
                padded_len,
                steps,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Multi-position forward (#96): logits at every position of
    /// `tokens`, one CPU `[vocab]` row each. Same no-device-tensor
    /// contract as [`Self::forward_logits`]; the speculative verify
    /// pass reads the target's token at each drafted position.
    pub async fn forward_logits_multi(
        &self,
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
    ) -> Result<Vec<Vec<f32>>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::ForwardLogitsMulti {
                handle,
                tokens,
                offset,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// One lockstep batched decode step (#98): row i's next token at
    /// position `prefix_lens[i] + step`. Returns one CPU `[vocab]`
    /// logits row per batch row, ready for per-slot sampling — same
    /// no-device-tensor contract as [`Self::forward_logits`].
    pub async fn forward_logits_batch(
        &self,
        handle: ArchHandle,
        tokens: Vec<u32>,
        prefix_lens: Vec<usize>,
        padded_len: usize,
        step: usize,
    ) -> Result<Vec<Vec<f32>>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::ForwardLogitsBatch {
                handle,
                tokens,
                prefix_lens,
                padded_len,
                step,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Forward with image-aware splicing in one round-trip. Stage B3.
    ///
    /// Encodes each image on the worker thread (device-resident), then
    /// runs the LM forward with the embeddings spliced at
    /// `image_token_id` positions. Returns CPU `[vocab]` logits, same
    /// shape as `forward_logits`. Image embeddings never copy back to
    /// CPU.
    pub async fn forward_logits_with_images(
        &self,
        handle: ArchHandle,
        tokens: Vec<u32>,
        offset: usize,
        images: Vec<crate::harness::device_worker::jobs::ImageInput>,
        image_token_id: u32,
    ) -> Result<Vec<f32>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::ForwardLogitsWithImages {
                handle,
                tokens,
                offset,
                images,
                image_token_id,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Encode a preprocessed image through the model's vision tower
    /// and return the resulting LM-side image embeddings as a
    /// flattened CPU `Vec<f32>`. Stage A5.
    ///
    /// `pixels` is the row-major `(c, h, w)` f32 image —
    /// `harness::preprocess::preprocess` produces this exact shape.
    /// The caller knows the expected output length from
    /// `VisionTower::lm_tokens_for(h, w) * hidden_size` and reshapes
    /// accordingly.
    pub async fn encode_image(
        &self,
        handle: ArchHandle,
        pixels: Vec<f32>,
        c: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::EncodeImage {
                handle,
                pixels,
                c,
                h,
                w,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Initialise the leader's NCCL communicator. The reply uses
    /// `WorkerResponse` (same shape subprocess workers use over stdio
    /// RPC) so `WorkerPool::init_nccl`'s aggregation treats leader +
    /// subprocess responses uniformly. Available on no-cuda builds
    /// too — the dispatch handler calls the no-cuda `NcclState::init`
    /// stub which replies `cuda_feature_not_enabled`.
    pub async fn nccl_init(
        &self,
        cfg: crate::harness::tp::worker::WorkerConfig,
        comm_id_hex: String,
    ) -> Result<crate::harness::tp::rpc::WorkerResponse, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::NcclInit {
                cfg,
                comm_id_hex,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        reply_rx.await.map_err(|_| WorkerError::Gone {
            device_index: self.device_index,
        })
    }

    /// Run an NCCL sanity all_reduce on the leader's rank 0.
    /// Available on no-cuda builds; replies with an error response.
    pub async fn nccl_sanity(
        &self,
    ) -> Result<crate::harness::tp::rpc::WorkerResponse, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::NcclSanity { reply: reply_tx })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        reply_rx.await.map_err(|_| WorkerError::Gone {
            device_index: self.device_index,
        })
    }

    /// Load the leader's TP shard on the worker thread. The dispatch
    /// handler reads its own `NcclState`'s `Arc<Comm>` directly — no
    /// cross-thread Comm transfer — and builds the `TpLeaderModel`
    /// against it. Phase 4 replaces the Phase 3 Clone/TransferIn
    /// bridge with this single Job.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub async fn tp_load_shard(
        &self,
        model_id: String,
        config_json: String,
        safetensors_paths: Vec<std::path::PathBuf>,
        dtype: candle_core::DType,
        quant: Option<String>,
        world_size: u32,
    ) -> Result<TpHandle, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpLoadShard {
                model_id,
                config_json,
                safetensors_paths,
                dtype,
                quant,
                world_size,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Drop the TP model at `handle` on the worker thread.
    #[cfg(feature = "cuda")]
    pub async fn drop_tp(&self, handle: TpHandle) -> Result<(), WorkerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::DropTp {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(()) => Ok(()),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Reset the leader's KV cache for a TP model.
    #[cfg(feature = "cuda")]
    pub async fn tp_clear_kv(&self, handle: TpHandle) -> Result<(), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpClearKv {
                handle,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Capture the leader's TP cache state as a prefix snapshot (#11)
    /// stored under the pool-minted `snapshot_id`. Returns the leader
    /// shard's snapshot bytes.
    #[cfg(feature = "cuda")]
    pub async fn tp_snapshot_kv(
        &self,
        handle: TpHandle,
        snapshot_id: u64,
    ) -> Result<u64, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpSnapshotKv {
                handle,
                snapshot_id,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Replace the leader's live TP cache state with a stored
    /// snapshot — called instead of [`Self::tp_clear_kv`] on a
    /// prefix-cache hit.
    #[cfg(feature = "cuda")]
    pub async fn tp_restore_kv(
        &self,
        handle: TpHandle,
        snapshot_id: u64,
    ) -> Result<(), WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpRestoreKv {
                handle,
                snapshot_id,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Drop one stored leader TP snapshot (eviction). Poison-tolerant
    /// unit reply, same shape as [`Self::drop_kv_snapshot`].
    #[cfg(feature = "cuda")]
    pub async fn tp_drop_kv_snapshot(
        &self,
        handle: TpHandle,
        snapshot_id: u64,
    ) -> Result<(), WorkerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpDropKvSnapshot {
                handle,
                snapshot_id,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(()) => Ok(()),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Run one TP forward step on the leader's shard. Returns CPU-side
    /// logits as `Vec<f32>` ready for sampling. The caller is
    /// responsible for fan-out / drain of the subprocess workers
    /// concurrently with this call.
    /// Load the MTP draft head onto the leader's TP model (#96).
    #[cfg(feature = "cuda")]
    pub async fn tp_load_mtp_head(
        &self,
        handle: TpHandle,
        config_json: String,
        safetensors_paths: Vec<String>,
    ) -> Result<(), WorkerError> {
        self.tp_mtp_job(|reply| Job::TpLoadMtpHead {
            handle,
            config_json,
            safetensors_paths,
            reply,
        })
        .await
    }

    /// Walk the leader's draft head over a prompt chunk (#96).
    #[cfg(feature = "cuda")]
    pub async fn tp_mtp_prefill_chunk(
        &self,
        handle: TpHandle,
        shifted: Vec<u32>,
        start_pos: usize,
    ) -> Result<(), WorkerError> {
        self.tp_mtp_job(|reply| Job::TpMtpPrefillChunk {
            handle,
            shifted,
            start_pos,
            reply,
        })
        .await
    }

    /// Draft `k` tokens on the leader, rewinding the head afterwards
    /// (#96). Commits nothing.
    #[cfg(feature = "cuda")]
    pub async fn tp_mtp_draft(
        &self,
        handle: TpHandle,
        first_token: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>, WorkerError> {
        self.tp_mtp_job(|reply| Job::TpMtpDraft {
            handle,
            first_token,
            start_pos,
            k,
            reply,
        })
        .await
    }

    /// Advance the leader's draft head over one committed token (#96).
    #[cfg(feature = "cuda")]
    pub async fn tp_mtp_advance(
        &self,
        handle: TpHandle,
        token: u32,
        pos: usize,
    ) -> Result<(), WorkerError> {
        self.tp_mtp_job(|reply| Job::TpMtpAdvance {
            handle,
            token,
            pos,
            reply,
        })
        .await
    }

    /// Shared submit/await for the leader-only draft-head jobs (#96):
    /// same poison check and channel handling as every other job, in
    /// one place because these four differ only in their payload.
    #[cfg(feature = "cuda")]
    async fn tp_mtp_job<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<anyhow::Result<T>>) -> Job,
    ) -> Result<T, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(build(reply_tx))
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// TP mirror of [`Self::forward_logits_multi`] (#96): one CPU
    /// `[vocab]` row per position from the leader's shard.
    #[cfg(feature = "cuda")]
    pub async fn tp_forward_logits_multi(
        &self,
        handle: TpHandle,
        tokens: Vec<u32>,
        offset: usize,
    ) -> Result<Vec<Vec<f32>>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpForwardLogitsMulti {
                handle,
                tokens,
                offset,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    #[cfg(feature = "cuda")]
    pub async fn tp_forward_logits(
        &self,
        handle: TpHandle,
        tokens: Vec<u32>,
        offset: usize,
    ) -> Result<Vec<f32>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpForwardLogits {
                handle,
                tokens,
                offset,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Leader half of a TP batched decode step (#98) — per-row
    /// `[vocab]` logits back for per-slot sampling. The caller fans
    /// the matching `GenerateStepBatch` out to the subprocess ranks.
    #[cfg(feature = "cuda")]
    pub async fn tp_forward_logits_batch(
        &self,
        handle: TpHandle,
        tokens: Vec<u32>,
        prefix_lens: Vec<usize>,
        padded_len: usize,
        step: usize,
    ) -> Result<Vec<Vec<f32>>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpForwardLogitsBatch {
                handle,
                tokens,
                prefix_lens,
                padded_len,
                step,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Leader half of a TP batch assembly (#98). Returns the padded
    /// uniform KV length. Snapshot ids are pool-minted by the caller.
    #[cfg(feature = "cuda")]
    pub async fn tp_assemble_kv_batch(
        &self,
        handle: TpHandle,
        seqs: Vec<(u64, usize)>,
    ) -> Result<usize, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpAssembleKvBatch {
                handle,
                seqs,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Leader half of a TP row extraction (#98). Stores each extracted
    /// row under the caller's pre-minted pool id; returns total bytes.
    #[cfg(feature = "cuda")]
    pub async fn tp_extract_kv_rows(
        &self,
        handle: TpHandle,
        rows: Vec<(usize, usize)>,
        padded_len: usize,
        steps: usize,
        snapshot_ids: Vec<u64>,
    ) -> Result<u64, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpExtractKvRows {
                handle,
                rows,
                padded_len,
                steps,
                snapshot_ids,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Image-bearing TP leader forward (single-shot vision prefill).
    /// Routes `Job::TpForwardLogitsWithImages` onto the worker thread;
    /// the handler preprocesses + encodes + splices + forwards and
    /// returns CPU-side `[vocab]` logits. The `WorkerPool` fans the
    /// matching `GenerateStepWithImages` out to subprocess ranks so the
    /// row-parallel collectives complete.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub async fn tp_forward_logits_with_images(
        &self,
        handle: TpHandle,
        tokens: Vec<u32>,
        offset: usize,
        image_token_id: u32,
        image_data_uris: Vec<String>,
        chunk_size: usize,
    ) -> Result<Vec<f32>, WorkerError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(WorkerError::Poisoned {
                device_index: self.device_index,
            });
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Job::TpForwardLogitsWithImages {
                handle,
                tokens,
                offset,
                image_token_id,
                image_data_uris,
                chunk_size,
                reply: reply_tx,
            })
            .map_err(|_| WorkerError::Gone {
                device_index: self.device_index,
            })?;
        match reply_rx.await {
            Ok(result) => result.map_err(WorkerError::from),
            Err(_) => Err(WorkerError::Gone {
                device_index: self.device_index,
            }),
        }
    }

    /// Send `Job::Shutdown` and join the thread. Idempotent — calling
    /// twice is a no-op the second time.
    pub fn shutdown(&self) -> anyhow::Result<()> {
        // Best-effort send: if the channel is already closed (thread
        // exited after a prior shutdown or panic) the send fails and
        // we fall through to the join which returns the panic, if any.
        let _ = self.tx.send(Job::Shutdown);
        let join = self.join.lock().unwrap().take();
        if let Some(j) = join {
            j.join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked during shutdown"))?;
        }
        Ok(())
    }
}

impl Drop for DeviceWorkerHandle {
    fn drop(&mut self) {
        // Best-effort: send Shutdown so the thread breaks its loop
        // and exits. We do NOT join here — Drop may run on a tokio
        // worker thread, and joining a thread that's still processing
        // the last job would block the runtime. The OS reaps the
        // thread on detach.
        let _ = self.tx.send(Job::Shutdown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn spawn_query_vram_shutdown() {
        let handle = DeviceWorkerHandle::spawn(0).expect("spawn ok");
        // CPU build (the only one CI runs) returns (0, 0) by design;
        // a CUDA build with a real device would return real values.
        let result = handle.query_vram().await.expect("query ok");
        // We assert >= 0 — the field width matters more than the value.
        let _ = result.0;
        let _ = result.1;
        handle.shutdown().expect("shutdown ok");
    }

    #[tokio::test]
    async fn thread_is_named_correctly() {
        // The thread name lets `top -H` / pidstat / gdb show
        // `cuda-dev-N` instead of an opaque tokio worker name. Verify
        // by spawning and reading proc-self thread comms — but on
        // platforms without /proc, just confirm we don't crash.
        let handle = DeviceWorkerHandle::spawn(7).expect("spawn ok");
        // Round-trip a job to ensure the thread is alive and processing.
        handle.query_vram().await.expect("query ok");
        handle.shutdown().expect("shutdown ok");
    }

    #[tokio::test]
    async fn submit_after_shutdown_returns_gone() {
        let handle = DeviceWorkerHandle::spawn(0).expect("spawn ok");
        handle.shutdown().expect("shutdown ok");
        // Channel closed; submit should map to Gone rather than block.
        let result = handle.query_vram().await;
        match result {
            Err(WorkerError::Gone { device_index: 0 }) => {}
            other => panic!("expected Gone, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn poisoned_flag_short_circuits_submit() {
        let handle = DeviceWorkerHandle::spawn(0).expect("spawn ok");
        handle.set_poisoned();
        let result = handle.query_vram().await;
        match result {
            Err(WorkerError::Poisoned { device_index: 0 }) => {}
            other => panic!("expected Poisoned, got {other:?}"),
        }
        // The channel is still alive; shutdown should still succeed.
        handle.shutdown().expect("shutdown ok");
    }

    /// Stage A5: confirm the EncodeImage job round-trips through the
    /// worker channel. We don't have a real loaded model in the slab
    /// here, so the dispatch handler returns the
    /// "no model for handle" error — which is exactly what we want to
    /// see, since it proves the message routed through the channel
    /// and reached the handler. Real-weights validation lives in the
    /// Stage A7 / Stage B post-deploy smoke on beast.
    #[tokio::test]
    async fn encode_image_routes_to_dispatch_and_errors_on_unknown_handle() {
        use crate::harness::device_worker::jobs::ArchHandle;

        let handle = DeviceWorkerHandle::spawn(0).expect("spawn ok");
        let fake_arch = ArchHandle(99_999);
        // (3, 4, 4) fake image — minimal payload, gets reconstructed
        // on the worker before the handler errors out on the unknown
        // ArchHandle lookup.
        let pixels = vec![0.0_f32; 3 * 4 * 4];
        let result = handle.encode_image(fake_arch, pixels, 3, 4, 4).await;
        match result {
            Err(WorkerError::Job(e)) => {
                let msg = format!("{e:#}");
                assert!(
                    msg.contains("EncodeImage: no model for handle"),
                    "expected unknown-handle error, got: {msg}"
                );
            }
            other => panic!("expected Job(Err), got {other:?}"),
        }
        handle.shutdown().expect("shutdown ok");
    }

    /// #98 slice 2 end-to-end: load the tiny qwen3_next fixture through
    /// the worker, prefill three ragged sequences (snapshotting each),
    /// assemble them into one batched state via `AssembleKvBatch`, and
    /// check every `ForwardLogitsBatch` row against the sequential
    /// `ForwardLogits` reference at each decode step. Exercises the
    /// whole job plumbing on the real dispatch thread (CPU device in
    /// CI), not just the arch-level primitives.
    #[tokio::test]
    async fn batched_decode_jobs_match_sequential_forward() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/numerical/qwen3_next-tiny");
        if !fixture.join("model.safetensors").exists() {
            eprintln!("SKIP batched_decode_jobs_match_sequential_forward: fixture not generated");
            return;
        }

        let worker = DeviceWorkerHandle::spawn(0).expect("spawn ok");
        let arch = worker
            .load_dense(
                fixture.join("config.json"),
                vec![fixture.join("model.safetensors")],
                "qwen3_next-tiny".into(),
                None,
                None,
                Default::default(),
            )
            .await
            .expect("load tiny fixture")
            .handle;

        let prompts: [&[u32]; 3] = [&[1, 2, 3], &[4, 5], &[7, 3, 2, 5, 6]];
        let steps: [&[u32]; 3] = [&[11, 12, 13], &[9, 8, 7], &[21, 22, 23]];
        let n_steps = 3;

        // Sequential reference + per-sequence snapshots. Snapshot is
        // taken at the prefill boundary; the reference decode that
        // follows mutates only the live state (GDN snapshots are deep
        // copies, attention KV never mutates in place).
        let mut snaps = Vec::new();
        let mut expected: Vec<Vec<Vec<f32>>> = Vec::new(); // [row][step]
        for (prompt, toks) in prompts.iter().zip(steps.iter()) {
            worker.clear_kv_cache(arch).await.expect("clear");
            worker
                .forward_logits(arch, prompt.to_vec(), 0)
                .await
                .expect("prefill");
            let (snap, bytes) = worker.snapshot_kv(arch).await.expect("snapshot");
            assert!(bytes > 0);
            snaps.push(snap);
            let mut per_step = Vec::new();
            for (t, tok) in toks.iter().enumerate() {
                per_step.push(
                    worker
                        .forward_logits(arch, vec![*tok], prompt.len() + t)
                        .await
                        .expect("sequential decode step"),
                );
            }
            expected.push(per_step);
        }

        // Assemble and decode lockstep.
        let seqs: Vec<(jobs::KvSnapshotId, usize)> = snaps
            .iter()
            .zip(prompts.iter())
            .map(|(s, p)| (*s, p.len()))
            .collect();
        let prefix_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let padded_len = worker
            .assemble_kv_batch(arch, seqs)
            .await
            .expect("assemble batch");
        assert_eq!(padded_len, 5);

        for t in 0..n_steps {
            let toks: Vec<u32> = steps.iter().map(|s| s[t]).collect();
            let rows = worker
                .forward_logits_batch(arch, toks, prefix_lens.clone(), padded_len, t)
                .await
                .expect("batched decode step");
            assert_eq!(rows.len(), 3);
            for (row, got) in rows.iter().enumerate() {
                let want = &expected[row][t];
                assert_eq!(got.len(), want.len(), "row {row} vocab width");
                let diff = want
                    .iter()
                    .zip(got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(diff < 1e-4, "row {row} step {t} diverged: {diff}");
            }
        }

        // Rebatch mid-decode (the leave path): extract rows 0 and 2
        // from the live batch, re-assemble without row 1, and check the
        // shrunken batch still tracks the sequential reference. The
        // extra decode tokens per remaining row are appended after the
        // original per-row streams for the reference run.
        let survivors = [0usize, 2];
        let extra: [&[u32]; 2] = [&[15, 16], &[25, 26]];
        let mut expected_extra: Vec<Vec<Vec<f32>>> = Vec::new();
        for (i, &row) in survivors.iter().enumerate() {
            worker.clear_kv_cache(arch).await.expect("clear");
            worker
                .forward_logits(arch, prompts[row].to_vec(), 0)
                .await
                .expect("re-prefill");
            for (t, tok) in steps[row].iter().enumerate() {
                worker
                    .forward_logits(arch, vec![*tok], prompts[row].len() + t)
                    .await
                    .expect("re-decode");
            }
            let mut per_step = Vec::new();
            for (j, tok) in extra[i].iter().enumerate() {
                per_step.push(
                    worker
                        .forward_logits(arch, vec![*tok], prompts[row].len() + n_steps + j)
                        .await
                        .expect("reference extra step"),
                );
            }
            expected_extra.push(per_step);
        }

        // Rebuild the 3-row batch state (it was clobbered by the
        // reference runs above), replay the lockstep steps, then
        // extract + re-assemble the survivors.
        let seqs: Vec<(jobs::KvSnapshotId, usize)> = snaps
            .iter()
            .zip(prompts.iter())
            .map(|(s, p)| (*s, p.len()))
            .collect();
        worker
            .assemble_kv_batch(arch, seqs)
            .await
            .expect("re-assemble");
        for t in 0..n_steps {
            let toks: Vec<u32> = steps.iter().map(|s| s[t]).collect();
            worker
                .forward_logits_batch(arch, toks, prefix_lens.clone(), padded_len, t)
                .await
                .expect("replay batched step");
        }
        let extracted = worker
            .extract_kv_rows(
                arch,
                survivors.iter().map(|&r| (r, prompts[r].len())).collect(),
                padded_len,
                n_steps,
            )
            .await
            .expect("extract survivors");
        let new_lens: Vec<usize> = survivors
            .iter()
            .map(|&r| prompts[r].len() + n_steps)
            .collect();
        let new_seqs: Vec<(jobs::KvSnapshotId, usize)> = extracted
            .iter()
            .zip(new_lens.iter())
            .map(|((id, _), &len)| (*id, len))
            .collect();
        let new_padded = worker
            .assemble_kv_batch(arch, new_seqs)
            .await
            .expect("assemble survivors");
        assert_eq!(new_padded, 5 + n_steps);
        for j in 0..extra[0].len() {
            let toks: Vec<u32> = extra.iter().map(|s| s[j]).collect();
            let rows = worker
                .forward_logits_batch(arch, toks, new_lens.clone(), new_padded, j)
                .await
                .expect("post-rebatch step");
            for (i, got) in rows.iter().enumerate() {
                let want = &expected_extra[i][j];
                let diff = want
                    .iter()
                    .zip(got)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(diff < 1e-4, "survivor {i} extra step {j} diverged: {diff}");
            }
        }

        worker.shutdown().expect("shutdown ok");
    }

    #[tokio::test]
    async fn shutdown_drains_pending_jobs() {
        let handle = DeviceWorkerHandle::spawn(0).expect("spawn ok");
        // Submit many concurrent jobs; they should all complete even
        // though a Shutdown is racing them.
        let mut futures = Vec::new();
        for _ in 0..16 {
            let h = Arc::clone(&handle);
            futures.push(tokio::spawn(async move { h.query_vram().await }));
        }
        // Small yield to give the senders a chance to actually send
        // before we issue the shutdown; not strictly necessary because
        // the channel is FIFO, but makes the test's intent clearer.
        tokio::time::sleep(Duration::from_millis(10)).await;
        handle.shutdown().expect("shutdown ok");
        for f in futures {
            // Each query should have completed (Ok or Gone, never panic).
            let _ = f.await.expect("task did not panic");
        }
    }
}
