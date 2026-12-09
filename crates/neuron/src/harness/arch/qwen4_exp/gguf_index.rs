//! Where each tensor of a split GGUF lies.
//!
//! A deliberately small reader: the native expert path needs names,
//! shapes, types and absolute offsets, and must accept quantisation
//! types candle's GGUF reader has no enum value for.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

/// One tensor's location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    pub shard: usize,
    pub offset: u64,
    /// In GGUF order, innermost dimension first.
    pub dims: Vec<u64>,
    pub ggml_type: u32,
}

/// Every tensor of a model, across its shards.
#[derive(Debug)]
pub struct GgufIndex {
    pub shards: Vec<PathBuf>,
    pub tensors: HashMap<String, GgufTensor>,
    /// The metadata's integer values, scalars and arrays alike (a
    /// negative scalar is left out).
    pub ints: HashMap<String, Vec<i64>>,
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(r: &mut impl Read) -> Result<String> {
    let len = read_u64(r)?;
    ensure!(len <= 1 << 30, "implausible GGUF string length {len}");
    let mut b = vec![0; len as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).context("GGUF string is not UTF-8")
}

fn skip(r: &mut (impl Read + Seek), bytes: i64) -> Result<()> {
    r.seek(SeekFrom::Current(bytes))?;
    Ok(())
}

fn scalar_size(value_type: u32) -> Option<i64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// One integer of a GGUF integer type, widened.
fn read_int(r: &mut impl Read, value_type: u32) -> Result<Option<i64>> {
    let mut b = [0; 8];
    Ok(Some(match value_type {
        0 => {
            r.read_exact(&mut b[..1])?;
            i64::from(b[0])
        }
        1 => {
            r.read_exact(&mut b[..1])?;
            i64::from(b[0] as i8)
        }
        2 => {
            r.read_exact(&mut b[..2])?;
            i64::from(u16::from_le_bytes([b[0], b[1]]))
        }
        3 => {
            r.read_exact(&mut b[..2])?;
            i64::from(i16::from_le_bytes([b[0], b[1]]))
        }
        4 => i64::from(read_u32(r)?),
        5 => i64::from(read_u32(r)? as i32),
        10 => i64::try_from(read_u64(r)?).context("u64 beyond i64")?,
        11 => read_u64(r)? as i64,
        _ => return Ok(None),
    }))
}

/// Reads one value, returning it when it is an integer or an array of
/// integers, and skipping it otherwise.
fn int_value(r: &mut (impl Read + Seek), value_type: u32) -> Result<Option<Vec<i64>>> {
    if let Some(v) = read_int(r, value_type)? {
        return Ok(Some(vec![v]));
    }
    if value_type == 9 {
        let element = read_u32(r)?;
        let count = read_u64(r)?;
        if matches!(element, 0..=5 | 10 | 11) {
            ensure!(count <= 1 << 24, "implausible GGUF array length {count}");
            let mut out = Vec::with_capacity(count as usize);
            for _ in 0..count {
                out.push(read_int(r, element)?.expect("an integer type"));
            }
            return Ok(Some(out));
        }
        skip_array(r, element, count)?;
        return Ok(None);
    }
    skip_value(r, value_type)?;
    Ok(None)
}

fn skip_array(r: &mut (impl Read + Seek), element: u32, count: u64) -> Result<()> {
    if let Some(size) = scalar_size(element) {
        skip(
            r,
            size.checked_mul(i64::try_from(count)?)
                .context("GGUF array size")?,
        )
    } else if element == 8 {
        for _ in 0..count {
            let len = read_u64(r)?;
            skip(r, i64::try_from(len)?)?;
        }
        Ok(())
    } else {
        bail!("unsupported GGUF array element type {element}");
    }
}

/// Skips one value.
fn skip_value(r: &mut (impl Read + Seek), value_type: u32) -> Result<Option<u64>> {
    if let Some(size) = scalar_size(value_type) {
        skip(r, size)?;
        return Ok(None);
    }
    match value_type {
        8 => {
            let len = read_u64(r)?;
            skip(r, i64::try_from(len)?)?;
        }
        9 => {
            let element = read_u32(r)?;
            let count = read_u64(r)?;
            skip_array(r, element, count)?;
        }
        other => bail!("unknown GGUF value type {other}"),
    }
    Ok(None)
}

fn read_shard(
    path: &Path,
    shard: usize,
    out: &mut HashMap<String, GgufTensor>,
    meta: &mut HashMap<String, Vec<i64>>,
) -> Result<()> {
    let mut r =
        BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
    let mut magic = [0; 4];
    r.read_exact(&mut magic)?;
    ensure!(&magic == b"GGUF", "{} is not a GGUF file", path.display());
    let version = read_u32(&mut r)?;
    ensure!(version == 3, "{}: GGUF version {version}", path.display());
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;

    let mut alignment = 32_u64;
    for _ in 0..n_kv {
        let key = read_string(&mut r)?;
        let value_type = read_u32(&mut r)?;
        if let Some(v) = int_value(&mut r, value_type)? {
            if key == "general.alignment" {
                let a = v.first().copied().unwrap_or(0);
                ensure!(
                    a > 0 && (a as u64).is_power_of_two(),
                    "bad GGUF alignment {a}"
                );
                alignment = a as u64;
            }
            meta.insert(key, v);
        }
    }

    let mut found = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_string(&mut r)?;
        let n_dims = read_u32(&mut r)?;
        ensure!(n_dims <= 8, "{name}: {n_dims} dimensions");
        let dims = (0..n_dims)
            .map(|_| read_u64(&mut r))
            .collect::<Result<Vec<_>>>()?;
        let ggml_type = read_u32(&mut r)?;
        let offset = read_u64(&mut r)?;
        found.push((name, dims, ggml_type, offset));
    }
    let header_end = r.stream_position()?;
    let data_start = header_end.div_ceil(alignment) * alignment;
    for (name, dims, ggml_type, offset) in found {
        out.insert(
            name,
            GgufTensor {
                shard,
                offset: data_start + offset,
                dims,
                ggml_type,
            },
        );
    }
    Ok(())
}

/// The sibling paths of a `name-00001-of-0000N.gguf` shard, or the file
/// itself when it is not split.
fn shard_paths(first: &Path) -> Result<Vec<PathBuf>> {
    let name = first
        .file_name()
        .and_then(|n| n.to_str())
        .context("GGUF path has no file name")?;
    let Some(stem) = name.strip_suffix(".gguf") else {
        bail!("{name} is not a .gguf file");
    };
    let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
    if parts.len() == 4
        && parts[1] == "of"
        && parts[0].len() == 5
        && parts[2].len() == 5
        && let Ok(total) = parts[0].parse::<usize>()
    {
        let dir = first.parent().unwrap_or_else(|| Path::new("."));
        return Ok((1..=total)
            .map(|i| dir.join(format!("{}-{i:05}-of-{total:05}.gguf", parts[3])))
            .collect());
    }
    Ok(vec![first.to_path_buf()])
}

impl GgufIndex {
    /// Reads every shard of the model whose first shard is `first`.
    pub fn open(first: &Path) -> Result<Self> {
        let shards = shard_paths(first)?;
        let mut tensors = HashMap::new();
        let mut meta = HashMap::new();
        for (i, path) in shards.iter().enumerate() {
            read_shard(path, i, &mut tensors, &mut meta)?;
        }
        let scalars: HashMap<String, u64> = meta
            .iter()
            .filter_map(|(k, v)| match v.as_slice() {
                [x] => u64::try_from(*x).ok().map(|x| (k.clone(), x)),
                _ => None,
            })
            .collect();
        split_merged(&mut tensors, &scalars).with_context(|| format!("{}", first.display()))?;
        Ok(Self {
            shards,
            tensors,
            ints: meta,
        })
    }
}

/// Bytes of one row of `n` values of a GGML type, for the types a
/// merged projection can be stored in.
fn ggml_row_bytes(ggml_type: u32, n: u64) -> Option<u64> {
    let (block, bytes) = match ggml_type {
        0 => (1, 4),      // F32
        1 | 30 => (1, 2), // F16, BF16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        29 => (256, 56),  // IQ1_M
        _ => return None,
    };
    n.is_multiple_of(block).then_some(n / block * bytes)
}

/// A merged projection's name and its parts' names and heights.
type Merged = (&'static str, Vec<(&'static str, u64)>);

/// The merged projections llama.cpp's converter writes for some members
/// of the family (Qwen4-35B-A3B), as the separate tensors the loaders
/// read: `(merged, [(part, rows)])`, parts in row order. Flash-Next's
/// GGUF stores the parts apart and has none of these.
fn merged_parts(meta: &HashMap<String, u64>) -> Option<[Merged; 4]> {
    let arch = meta
        .keys()
        .find_map(|k| k.strip_suffix(".ssm.inner_size"))?
        .to_string();
    let get = |k: &str| meta.get(&format!("{arch}.{k}")).copied();
    let (state, group, inner) = (
        get("ssm.state_size")?,
        get("ssm.group_count")?,
        get("ssm.inner_size")?,
    );
    let (hc, lr) = (
        get("hyper_connection.count")?,
        get("hyper_connection.low_rank")?,
    );
    Some([
        (
            "attn_qkv_gate",
            vec![
                ("attn_qkv", 2 * state * group + inner),
                ("attn_gate", inner),
            ],
        ),
        (
            "ssm_beta_alpha",
            vec![("ssm_beta", inner / state), ("ssm_alpha", inner / state)],
        ),
        (
            "hc_attn_down_inject",
            vec![("hc_attn_down", lr), ("hc_attn_inject", hc)],
        ),
        (
            "hc_ffn_down_inject",
            vec![("hc_ffn_down", lr), ("hc_ffn_inject", hc)],
        ),
    ])
}

/// Replaces each merged projection with its parts. A quantized row is
/// self-contained (every type blocks along the row), so a part is a run
/// of the merged tensor's rows: a byte range of the file, not a
/// conversion.
fn split_merged(
    tensors: &mut HashMap<String, GgufTensor>,
    meta: &HashMap<String, u64>,
) -> Result<()> {
    let merged: Vec<String> = tensors
        .keys()
        .filter(|n| {
            n.ends_with("_qkv_gate.weight")
                || n.ends_with("_beta_alpha.weight")
                || n.ends_with("_down_inject.weight")
        })
        .cloned()
        .collect();
    if merged.is_empty() {
        return Ok(());
    }
    let parts =
        merged_parts(meta).context("a merged projection, but no shape keys to split it by")?;
    for name in merged {
        let Some((block, kind)) = name
            .strip_suffix(".weight")
            .and_then(|n| n.rsplit_once('.'))
        else {
            continue;
        };
        let Some((_, split)) = parts.iter().find(|(m, _)| *m == kind) else {
            continue;
        };
        let t = tensors.remove(&name).expect("listed above");
        ensure!(t.dims.len() == 2, "{name}: {} dimensions", t.dims.len());
        let rows: u64 = split.iter().map(|(_, r)| r).sum();
        ensure!(
            t.dims[1] == rows,
            "{name}: {} rows, the shape keys give {rows}",
            t.dims[1]
        );
        let row = ggml_row_bytes(t.ggml_type, t.dims[0])
            .with_context(|| format!("{name}: GGML type {} cannot be split", t.ggml_type))?;
        let mut first = 0;
        for (part, n) in split {
            tensors.insert(
                format!("{block}.{part}.weight"),
                GgufTensor {
                    shard: t.shard,
                    offset: t.offset + first * row,
                    dims: vec![t.dims[0], *n],
                    ggml_type: t.ggml_type,
                },
            );
            first += n;
        }
    }
    Ok(())
}

/// The `(layer, expert)` pairs of a Strata expert profile, hottest first.
pub fn read_expert_profile(path: &Path, layers: usize, experts: usize) -> Result<Vec<(u16, u16)>> {
    let blob = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    parse_expert_profile(&blob, layers, experts)
        .with_context(|| format!("parse {}", path.display()))
}

fn parse_expert_profile(blob: &[u8], layers: usize, experts: usize) -> Result<Vec<(u16, u16)>> {
    const HEADER: usize = 24;
    ensure!(
        blob.len() >= HEADER && &blob[..4] == b"STRP",
        "not an expert profile"
    );
    let field = |i: usize| {
        u32::from_le_bytes(blob[4 + i * 4..8 + i * 4].try_into().expect("four bytes")) as usize
    };
    ensure!(field(0) == 1, "profile version {}", field(0));
    ensure!(
        (field(1), field(2)) == (layers, experts),
        "profile is {}x{}, the model is {layers}x{experts}",
        field(1),
        field(2)
    );
    let count = field(4);
    ensure!(count <= layers * experts, "profile ranks {count} pairs");
    ensure!(blob.len() >= HEADER + count * 4, "profile is truncated");
    blob[HEADER..HEADER + count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pair| {
            let layer = u16::from_le_bytes([pair[0], pair[1]]);
            let expert = u16::from_le_bytes([pair[2], pair[3]]);
            ensure!(
                (layer as usize) < layers && (expert as usize) < experts,
                "pair ({layer}, {expert}) is out of range"
            );
            Ok((layer, expert))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// A GGUF with one of each key shape the skipper must cross.
    fn shard(alignment: u32, tensors: &[(&str, &[u64], u32, u64)]) -> Vec<u8> {
        shard_with(alignment, &[], tensors)
    }

    /// As [`shard`], with `numbers` added as u32 keys.
    fn shard_with(
        alignment: u32,
        numbers: &[(&str, u32)],
        tensors: &[(&str, &[u64], u32, u64)],
    ) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3_u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((4 + numbers.len() as u64).to_le_bytes());
        for (key, v) in numbers {
            string(&mut b, key);
            b.extend(4_u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        string(&mut b, "a.string");
        b.extend(8_u32.to_le_bytes());
        string(&mut b, "value");
        string(&mut b, "a.array");
        b.extend(9_u32.to_le_bytes());
        b.extend(8_u32.to_le_bytes());
        b.extend(2_u64.to_le_bytes());
        string(&mut b, "x");
        string(&mut b, "yz");
        string(&mut b, "a.numbers");
        b.extend(9_u32.to_le_bytes());
        b.extend(5_u32.to_le_bytes());
        b.extend(3_u64.to_le_bytes());
        b.extend([0_u8; 12]);
        string(&mut b, "general.alignment");
        b.extend(4_u32.to_le_bytes());
        b.extend(alignment.to_le_bytes());
        for (name, dims, ty, offset) in tensors {
            string(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend(d.to_le_bytes());
            }
            b.extend(ty.to_le_bytes());
            b.extend(offset.to_le_bytes());
        }
        b
    }

    #[test]
    fn offsets_are_absolute_and_follow_the_alignment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let bytes = shard(64, &[("t", &[2560, 640, 512], 21, 128)]);
        let data_start = (bytes.len() as u64).div_ceil(64) * 64;
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        let index = GgufIndex::open(&path).unwrap();
        assert_eq!(
            index.tensors["t"],
            GgufTensor {
                shard: 0,
                offset: data_start + 128,
                dims: vec![2560, 640, 512],
                ggml_type: 21,
            }
        );
    }

    /// Qwen4-35B-A3B's layout: each merged projection becomes its parts,
    /// each a run of whole rows, at the offset of its first row.
    #[test]
    fn merged_projections_are_split_into_row_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        // 35B's shape keys: qkv 2*128*16 + 4096 = 8192 rows, gate 4096,
        // beta = alpha = 32, hc down 256 + inject 4.
        let keys = [
            ("qwen4exp.ssm.state_size", 128),
            ("qwen4exp.ssm.group_count", 16),
            ("qwen4exp.ssm.inner_size", 4096),
            ("qwen4exp.hyper_connection.count", 4),
            ("qwen4exp.hyper_connection.low_rank", 256),
        ];
        // Q8_0 rows of 2048: 64 blocks of 34 bytes.
        let row = 64 * 34;
        let bytes = shard_with(
            32,
            &keys,
            &[
                ("blk.3.attn_qkv_gate.weight", &[2048, 12288], 8, 0),
                ("blk.3.ssm_beta_alpha.weight", &[2048, 64], 8, 1 << 30),
                ("blk.3.hc_ffn_down_inject.weight", &[2048, 260], 8, 2 << 30),
                ("blk.3.ffn_norm.weight", &[2048], 0, 3 << 30),
            ],
        );
        let base = (bytes.len() as u64).div_ceil(32) * 32;
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        let t = GgufIndex::open(&path).unwrap().tensors;
        let at = |n: &str| (t[n].offset - base, t[n].dims.clone());
        assert_eq!(at("blk.3.attn_qkv.weight"), (0, vec![2048, 8192]));
        assert_eq!(at("blk.3.attn_gate.weight"), (8192 * row, vec![2048, 4096]));
        assert_eq!(at("blk.3.ssm_beta.weight"), (1 << 30, vec![2048, 32]));
        assert_eq!(
            at("blk.3.ssm_alpha.weight"),
            ((1 << 30) + 32 * row, vec![2048, 32])
        );
        assert_eq!(at("blk.3.hc_ffn_down.weight"), (2 << 30, vec![2048, 256]));
        assert_eq!(
            at("blk.3.hc_ffn_inject.weight"),
            ((2 << 30) + 256 * row, vec![2048, 4])
        );
        assert!(!t.contains_key("blk.3.attn_qkv_gate.weight"));
        assert_eq!(at("blk.3.ffn_norm.weight"), (3 << 30, vec![2048]));
    }

    /// Integer metadata comes through, arrays included; strings and
    /// string arrays are skipped, not misread.
    #[test]
    fn integer_metadata_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let bytes = shard_with(32, &[("x.count", 7)], &[]);
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        let ints = GgufIndex::open(&path).unwrap().ints;
        assert_eq!(ints["x.count"], [7]);
        assert_eq!(ints["a.numbers"], [0, 0, 0]);
        assert_eq!(ints["general.alignment"], [32]);
        assert!(!ints.contains_key("a.string") && !ints.contains_key("a.array"));
    }

    /// A merged projection whose rows the shape keys do not account for
    /// is refused, not sliced at a guess.
    #[test]
    fn a_merged_projection_of_the_wrong_height_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let keys = [
            ("qwen4exp.ssm.state_size", 128),
            ("qwen4exp.ssm.group_count", 16),
            ("qwen4exp.ssm.inner_size", 4096),
            ("qwen4exp.hyper_connection.count", 4),
            ("qwen4exp.hyper_connection.low_rank", 256),
        ];
        let bytes = shard_with(
            32,
            &keys,
            &[("blk.0.ssm_beta_alpha.weight", &[2048, 63], 8, 0)],
        );
        File::create(&path).unwrap().write_all(&bytes).unwrap();
        assert!(GgufIndex::open(&path).is_err());
    }

    #[test]
    fn split_models_are_read_from_every_shard() {
        let dir = tempfile::tempdir().unwrap();
        for (i, name) in ["a", "b"].iter().enumerate() {
            let path = dir.path().join(format!("m-Q-{:05}-of-00002.gguf", i + 1));
            let bytes = shard(32, &[(name, &[1], 8, 0)]);
            File::create(path).unwrap().write_all(&bytes).unwrap();
        }
        let index = GgufIndex::open(&dir.path().join("m-Q-00001-of-00002.gguf")).unwrap();
        assert_eq!(index.shards.len(), 2);
        assert_eq!((index.tensors["a"].shard, index.tensors["b"].shard), (0, 1));
    }

    fn profile(version: u32, layers: u32, experts: u32, pairs: &[(u16, u16)]) -> Vec<u8> {
        let mut b = b"STRP".to_vec();
        for v in [
            version,
            layers,
            experts,
            layers * experts,
            pairs.len() as u32,
        ] {
            b.extend(v.to_le_bytes());
        }
        for (l, e) in pairs {
            b.extend(l.to_le_bytes());
            b.extend(e.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_profile_keeps_its_rank_order() {
        let blob = profile(1, 2, 4, &[(1, 3), (0, 2)]);
        assert_eq!(
            parse_expert_profile(&blob, 2, 4).unwrap(),
            vec![(1, 3), (0, 2)]
        );
    }

    #[test]
    fn a_profile_for_another_shape_or_out_of_range_is_refused() {
        assert!(parse_expert_profile(&profile(1, 2, 4, &[]), 3, 4).is_err());
        assert!(parse_expert_profile(&profile(2, 2, 4, &[]), 2, 4).is_err());
        assert!(parse_expert_profile(&profile(1, 2, 4, &[(2, 0)]), 2, 4).is_err());
        let truncated = profile(1, 2, 4, &[(1, 1)]);
        assert!(parse_expert_profile(&truncated[..truncated.len() - 1], 2, 4).is_err());
    }

    #[test]
    fn a_file_that_is_not_gguf_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        File::create(&path).unwrap().write_all(b"NOPE0000").unwrap();
        assert!(GgufIndex::open(&path).is_err());
    }
}
