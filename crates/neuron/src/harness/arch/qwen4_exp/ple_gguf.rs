//! The PLE n-gram table read from a GGUF (#427).
//!
//! Unsloth's GGUFs carry the table as `per_layer_token_embd.weight`:
//! `[160, 320001536]` IQ4_NL, 27 GB against the checkpoint's 102 GB of
//! BF16. Its rows are addressed exactly as the checkpoint's (the same
//! hash, the same flat row index), so it is a drop-in [`NGramTable`].
//!
//! Each token reads sixteen 90-byte rows at hashed, effectively random
//! positions, so the mapping is advised random: read-ahead around a hit
//! would only evict rows another token needs. Rows are dequantised on
//! the host, as llama.cpp's IQ4_NL does it: per 32 values, an f16 scale
//! times a fixed 16-entry codebook.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use memmap2::{Advice, Mmap};
use rayon::prelude::*;

use super::gguf_index::GgufIndex;
use super::ple::NGramTable;

/// ggml's type id for IQ4_NL.
const GGML_IQ4_NL: u32 = 20;
/// Values per IQ4_NL block, and its bytes: an f16 scale, 16 code bytes.
const BLOCK: usize = 32;
const BLOCK_BYTES: usize = 18;
/// llama.cpp's `kvalues_iq4nl`.
const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// The tensor's name in the GGUF.
pub const TABLE_NAME: &str = "per_layer_token_embd.weight";

pub struct GgufNGramTable {
    map: Mmap,
    /// Byte position of row 0 in `map`.
    offset: usize,
    rows: usize,
    head_dim: usize,
    row_bytes: usize,
    device: Device,
}

impl GgufNGramTable {
    /// Maps the table out of the GGUF whose first shard is `first`.
    /// `device` is where [`NGramTable::gather`] puts its rows.
    pub fn open(first: &Path, head_dim: usize, device: &Device) -> Result<Self> {
        let index = GgufIndex::open(first)?;
        let t = index
            .tensors
            .get(TABLE_NAME)
            .with_context(|| format!("{} has no {TABLE_NAME}", first.display()))?;
        ensure!(
            t.ggml_type == GGML_IQ4_NL,
            "{TABLE_NAME} is ggml type {}, only IQ4_NL ({GGML_IQ4_NL}) is read",
            t.ggml_type
        );
        ensure!(
            t.dims.len() == 2 && t.dims[0] as usize == head_dim,
            "{TABLE_NAME} is {:?}, expected rows of {head_dim}",
            t.dims
        );
        ensure!(
            head_dim.is_multiple_of(BLOCK),
            "a {head_dim}-wide row is not whole IQ4_NL blocks"
        );
        let rows = t.dims[1] as usize;
        let row_bytes = head_dim / BLOCK * BLOCK_BYTES;
        let path = &index.shards[t.shard];
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: model files are not modified while serving.
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("map {}", path.display()))?;
        map.advise(Advice::Random)
            .context("advise the n-gram table random")?;
        let offset = t.offset as usize;
        ensure!(
            offset + rows * row_bytes <= map.len(),
            "{TABLE_NAME} runs past its shard"
        );
        let bytes = rows * row_bytes;
        // Rows are read at random, one 4 KiB fault apiece when the page
        // cache is cold: on a slow disk, a decode stall per token. A table
        // read in once is no safer, since pages touched once are the
        // first the kernel evicts when other files are read. With memory
        // to spare the table is locked in (read once, sequentially);
        // where locking is refused it is at least read in now.
        let available = mem_available_bytes();
        let resident = if available.is_some_and(|a| worth_holding(bytes as u64, a)) {
            let started = std::time::Instant::now();
            // SAFETY: the range lies inside `map` (checked above), which
            // lives as long as the lock is wanted; munmap releases it.
            let locked = unsafe { libc::mlock(map.as_ptr().add(offset).cast(), bytes) } == 0;
            if locked {
                tracing::info!(
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "PLE n-gram table locked in memory"
                );
                "locked"
            } else {
                let error = std::io::Error::last_os_error();
                if let Err(e) = map.advise_range(Advice::WillNeed, offset, bytes) {
                    tracing::warn!(error = %e, "n-gram table read-ahead not started");
                }
                tracing::warn!(%error, "PLE n-gram table not locked; read ahead instead, and may be evicted");
                "read ahead"
            }
        } else {
            "paged"
        };
        tracing::info!(
            rows,
            gib = bytes as f64 / (1u64 << 30) as f64,
            resident,
            available_gib = available.map(|a| a as f64 / (1u64 << 30) as f64),
            "PLE n-gram table from GGUF (IQ4_NL)"
        );
        Ok(Self {
            map,
            offset,
            rows,
            head_dim,
            row_bytes,
            device: device.clone(),
        })
    }

    /// How many rows the table has.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Dequantises `rows`, in order, into `out` (`rows.len() * head_dim`).
    pub fn gather_into(&self, rows: &[i64], out: &mut [f32]) -> Result<()> {
        ensure!(
            out.len() == rows.len() * self.head_dim,
            "{} values for {} rows of {}",
            out.len(),
            rows.len(),
            self.head_dim
        );
        let table = &self.map[self.offset..self.offset + self.rows * self.row_bytes];
        gather_rows(table, self.row_bytes, self.head_dim, rows, out)
    }
}

/// Whether a `table`-byte table is held in memory from load, given
/// `available` bytes: when it takes at most half, so the rest of the
/// host keeps its memory and its page cache.
fn worth_holding(table: u64, available: u64) -> bool {
    table.checked_mul(2).is_some_and(|t| t <= available)
}

/// `MemAvailable` from /proc/meminfo, in bytes.
fn mem_available_bytes() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// Dequantises `rows` of `table` (whole rows of `row_bytes`), in order,
/// into `out` (`head_dim` values a row).
fn gather_rows(
    table: &[u8],
    row_bytes: usize,
    head_dim: usize,
    rows: &[i64],
    out: &mut [f32],
) -> Result<()> {
    let count = table.len() / row_bytes;
    if let Some(&row) = rows.iter().find(|&&r| r < 0 || r as usize >= count) {
        anyhow::bail!("n-gram row {row} outside the table's {count}");
    }
    let one = |(&row, dst): (&i64, &mut [f32])| {
        let start = row as usize * row_bytes;
        dequant_row(&table[start..start + row_bytes], dst);
    };
    // A prompt's rows are random reads of a table far larger than the
    // page cache keeps hot: each is a page fault, so a long prompt
    // spreads them over threads. A decode step's handful stays on the
    // caller's.
    if rows.len() >= PARALLEL_ROWS {
        rows.par_iter()
            .zip(out.par_chunks_exact_mut(head_dim))
            .with_min_len(64)
            .for_each(one);
    } else {
        rows.iter()
            .zip(out.chunks_exact_mut(head_dim))
            .for_each(one);
    }
    Ok(())
}

/// Row counts from which a gather runs on the thread pool.
const PARALLEL_ROWS: usize = 512;

/// One IQ4_NL row into f32: per block, value `j` is the low nibble of
/// code byte `j` for `j < 16`, else the high nibble of byte `j - 16`.
fn dequant_row(src: &[u8], dst: &mut [f32]) {
    for (block, out) in src
        .as_chunks::<BLOCK_BYTES>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<BLOCK>().0)
    {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let (lo, hi) = out.split_at_mut(BLOCK / 2);
        for ((q, l), h) in block[2..].iter().zip(lo).zip(hi) {
            *l = d * f32::from(CODEBOOK[usize::from(q & 0xf)]);
            *h = d * f32::from(CODEBOOK[usize::from(q >> 4)]);
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: renormalise.
            let shift = frac.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((frac << shift) & 0x3ff) << 13
        }
        (0x1f, _) => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

impl NGramTable for GgufNGramTable {
    fn gather(&self, rows: &[i64]) -> Result<Tensor> {
        let mut out = vec![0f32; rows.len() * self.head_dim];
        self.gather_into(rows, &mut out)?;
        Ok(Tensor::from_vec(
            out,
            (rows.len(), self.head_dim),
            &self.device,
        )?)
    }

    fn gather_into(&self, rows: &[i64], out: &mut [f32]) -> Result<()> {
        GgufNGramTable::gather_into(self, rows, out)
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }
}

#[cfg(test)]
mod tests {

    /// A table is held only when it leaves half the memory free.
    #[test]
    fn a_table_is_held_only_with_room_to_spare() {
        const GIB: u64 = 1 << 30;
        assert!(worth_holding(11 * GIB, 120 * GIB));
        assert!(worth_holding(11 * GIB, 22 * GIB));
        assert!(!worth_holding(11 * GIB, 21 * GIB));
        assert!(!worth_holding(u64::MAX, u64::MAX));
    }

    use super::*;

    #[test]
    fn f16_matches_known_values() {
        for (bits, want) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
            (0x0000, 0.0),
        ] {
            assert_eq!(f16_to_f32(bits), want, "{bits:#06x}");
        }
    }

    /// A block whose code bytes put a different nibble in each half: the
    /// low nibbles fill the first 16 values, the high ones the last.
    #[test]
    fn a_row_splits_nibbles_into_halves() {
        let mut block = vec![0x00u8, 0x40]; // f16 2.0
        block.extend((0..16u8).map(|j| (15 - j) << 4 | j));
        let mut out = [0f32; 32];
        dequant_row(&block, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], 2.0 * f32::from(CODEBOOK[j]), "low {j}");
            assert_eq!(out[16 + j], 2.0 * f32::from(CODEBOOK[15 - j]), "high {j}");
        }
    }

    /// A table of two-block rows, each row's scale and codes its own, so
    /// a row landing in another's slot shows.
    fn table(rows: usize) -> Vec<u8> {
        let mut t = Vec::with_capacity(rows * 2 * BLOCK_BYTES);
        for r in 0..rows {
            for b in 0..2 {
                // f16 scales 1.0 .. 1.99, distinct per row and block.
                let scale = 0x3c00u16 + ((r * 2 + b) % 1000) as u16;
                t.extend(scale.to_le_bytes());
                t.extend((0..16).map(|j| ((r + b + j) % 256) as u8));
            }
        }
        t
    }

    /// A prompt-sized gather (on the thread pool) is row for row the
    /// single-threaded one, in order, repeats included.
    #[test]
    fn a_parallel_gather_matches_row_by_row() {
        let (rows, head_dim) = (3000, 2 * BLOCK);
        let t = table(rows);
        let row_bytes = 2 * BLOCK_BYTES;
        let want_rows: Vec<i64> = (0..PARALLEL_ROWS as i64 * 3)
            .map(|i| (i * 7919 + 13) % rows as i64)
            .collect();
        let mut got = vec![0f32; want_rows.len() * head_dim];
        gather_rows(&t, row_bytes, head_dim, &want_rows, &mut got).unwrap();
        for (i, &r) in want_rows.iter().enumerate() {
            let mut one = vec![0f32; head_dim];
            let at = r as usize * row_bytes;
            dequant_row(&t[at..at + row_bytes], &mut one);
            assert_eq!(
                &got[i * head_dim..(i + 1) * head_dim],
                one.as_slice(),
                "row {i} ({r})"
            );
        }
    }

    #[test]
    fn a_row_past_the_table_is_refused_on_both_paths() {
        let t = table(4);
        let row_bytes = 2 * BLOCK_BYTES;
        for n in [3, PARALLEL_ROWS] {
            let mut rows = vec![1i64; n];
            rows[n - 1] = 4;
            let mut out = vec![0f32; n * 2 * BLOCK];
            assert!(
                gather_rows(&t, row_bytes, 2 * BLOCK, &rows, &mut out).is_err(),
                "{n} rows"
            );
        }
    }
}
