//! Prompt buffers that layers of different kinds take turns with (#430).
//!
//! A layer is either linear attention or full attention, never both, and
//! its MoE half runs after its attention half on the same stream, so
//! their chunk-sized buffers are never live at once: one allocation the
//! size of the largest set serves all three. At 16,384-token chunks each
//! set is 2 to 2.4 GB.
//!
//! A [`Carve`] hands out aligned, typed pieces of one region. Run over
//! [`Carve::measure`] first, it says how large the region must be.
//! Buffers carved here hold whatever the other kind of layer last wrote,
//! so they are for buffers every step writes before it reads.

use std::marker::PhantomData;

use anyhow::{Result, ensure};
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr};

/// What the kernels are handed: a device address.
pub trait DevAddr {
    fn dev_addr(&self) -> u64;
}

impl<T> DevAddr for CudaSlice<T> {
    fn dev_addr(&self) -> u64 {
        self.device_ptr(self.stream()).0
    }
}

/// `len` elements of `T` inside a region another owner keeps alive.
pub struct Buf<T> {
    addr: u64,
    len: usize,
    _t: PhantomData<T>,
}

impl<T> Buf<T> {
    pub fn len(&self) -> usize {
        self.len
    }
}

impl<T> DevAddr for Buf<T> {
    fn dev_addr(&self) -> u64 {
        self.addr
    }
}

/// Every piece starts on a 256-byte boundary, as the kernels' vector
/// loads and cuBLAS want.
const ALIGN: usize = 256;

pub struct Carve {
    base: u64,
    used: usize,
    len: usize,
}

impl Carve {
    /// Counts what would be carved, without a region.
    pub fn measure() -> Self {
        Self {
            base: 0,
            used: 0,
            len: usize::MAX,
        }
    }

    /// Carves `region`, which must outlive every buffer carved from it.
    pub fn over(region: &CudaSlice<u8>) -> Self {
        Self {
            base: region.dev_addr(),
            used: 0,
            len: region.len(),
        }
    }

    pub fn take<T>(&mut self, n: usize) -> Result<Buf<T>> {
        let at = self.used.div_ceil(ALIGN) * ALIGN;
        let end = at + n * size_of::<T>();
        ensure!(
            end <= self.len,
            "a shared prompt buffer of {} bytes past the region's {}",
            n * size_of::<T>(),
            self.len
        );
        self.used = end;
        Ok(Buf {
            addr: self.base + at as u64,
            len: n,
            _t: PhantomData,
        })
    }

    /// Bytes carved so far.
    pub fn used(&self) -> usize {
        self.used
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_are_aligned_and_counted() {
        let mut c = Carve::measure();
        let a = c.take::<u16>(3).unwrap();
        let b = c.take::<f32>(5).unwrap();
        assert_eq!(a.dev_addr(), 0);
        assert_eq!(b.dev_addr(), 256);
        assert_eq!(b.len(), 5);
        assert_eq!(c.used(), 256 + 20);
    }
}
