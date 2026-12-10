//! The decode step's second stream.

use std::ffi::c_void;

use anyhow::{Result, ensure};
use candle_core::CudaDevice;
use candle_core::cuda_backend::cudarc::driver::sys;

/// A second stream for the work in a half that does not depend on the
/// rest of it: forked from the step's stream, joined back where the two
/// meet. A decode step captured into a graph keeps each fork as two
/// branches, so the side work overlaps the main stream's instead of
/// following it. The MoE half runs its shared expert there, beside the
/// router and the routed experts; the GDN half its gate projection and
/// alpha/beta, beside the qkv projection and the conv. One per decoder:
/// the halves run in turn, and each forks and joins it in turn.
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
    /// A branch on `device`'s context, or `None` when `NEURON_BRANCH=0`
    /// asks for one stream (to compare against).
    pub fn new(device: &CudaDevice) -> Result<Option<Self>> {
        if std::env::var("NEURON_BRANCH").is_ok_and(|v| v == "0") {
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
                "branch stream",
            )?;
            for event in [&mut b.fork, &mut b.join] {
                driver_check(
                    sys::cuEventCreate(event, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32),
                    "branch event",
                )?;
            }
        }
        Ok(Some(b))
    }

    /// The side stream, once it has `main`'s work so far.
    pub fn fork(&self, main: *mut c_void) -> Result<*mut c_void> {
        // SAFETY: the handles are live; `main` is the step's stream.
        unsafe {
            driver_check(sys::cuEventRecord(self.fork, main.cast()), "fork record")?;
            driver_check(sys::cuStreamWaitEvent(self.side, self.fork, 0), "fork wait")?;
        }
        Ok(self.side.cast())
    }

    /// `main` continues once the side stream's work is done.
    pub fn join(&self, main: *mut c_void) -> Result<()> {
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
