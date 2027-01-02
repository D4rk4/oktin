//! Persistent on-disk `.oktin` Q4_G64 quantized weight cache with zero-copy mmap reads,
//! versioned header, source fingerprint, and FNV-1a payload checksum.

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const Q4_CACHE_MAGIC: [u8; 8] = *b"OKTQ4C01";
pub const Q4_CACHE_VERSION_V1: u32 = 1;
pub const Q4_CACHE_VERSION: u32 = 2;
pub const Q4_CACHE_VERSION_V3: u32 = 3;
pub const Q4_CACHE_HEADER_SIZE_V1: usize = 32;
pub const Q4_CACHE_HEADER_SIZE: usize = 48;
pub const Q4_CACHE_HEADER_SIZE_V3: usize = 64;
pub const FP_SAMPLE_COUNT: usize = 7;
pub const FP_SAMPLE_BYTES: usize = 65_536; // 64 KiB

/// Weight packing layout recorded inside `.oktin` v3 headers (TDP-003).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PackingLayout {
    RowMajor = 0,
    Tiled4Row = 1,
    Tiled16Row = 2,
    Mul1Trellis16x16 = 3,
}

impl PackingLayout {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::RowMajor),
            1 => Some(Self::Tiled4Row),
            2 => Some(Self::Tiled16Row),
            3 => Some(Self::Mul1Trellis16x16),
            _ => None,
        }
    }

    pub fn tile_rows(self) -> usize {
        match self {
            Self::RowMajor => 1,
            Self::Tiled4Row => 4,
            Self::Tiled16Row | Self::Mul1Trellis16x16 => 16,
        }
    }

    pub fn matches_out_dim(self, out_dim: usize) -> bool {
        out_dim.is_multiple_of(self.tile_rows())
    }
}

/// Borrowed tuple returned by [`Q4CacheMmap::get_typed`]: `(layout, out_dim, in_dim, payload, scales)`.
pub type TypedCacheEntry<'a> = (PackingLayout, usize, usize, &'a [u8], &'a [u8]);

/// Expected packed `(q4_bytes, bf16_scales_bytes)` for a `Q4_G64` matrix with checked arithmetic.
pub fn expected_q4_g64_bytes(out_dim: usize, in_dim: usize) -> Option<(usize, usize)> {
    let groups = in_dim.div_ceil(64);
    let q4_bytes = out_dim.checked_mul(groups)?.checked_mul(32)?;
    let scales_bytes = out_dim.checked_mul(groups)?.checked_mul(2)?;
    Some((q4_bytes, scales_bytes))
}

/// Expected packed `(states_bytes, scales_f32_bytes)` for a `Mul1Trellis16x16` matrix.
/// Each `16×16` tile (256 weights) stores 64 `u32` states (`256 B`) and 1 `f32` scale (`4 B`).
pub fn expected_mul1_trellis_bytes(out_dim: usize, in_dim: usize) -> Option<(usize, usize)> {
    if !out_dim.is_multiple_of(16) || !in_dim.is_multiple_of(16) {
        return None;
    }
    let tiles = (out_dim / 16).checked_mul(in_dim / 16)?;
    let states_bytes = tiles.checked_mul(256)?;
    let scales_bytes = tiles.checked_mul(4)?;
    Some((states_bytes, scales_bytes))
}

/// Infers the exact packing layout of a single v3 tensor entry without runtime repacking.
/// Supports mixed-precision `.oktin` v3 files combining `Q4_G64` and `Mul1Trellis16x16`.
pub fn resolve_layer_packing(
    header_layout: PackingLayout,
    out_dim: usize,
    in_dim: usize,
    payload_len: usize,
    scales_len: usize,
) -> Option<PackingLayout> {
    if expected_mul1_trellis_bytes(out_dim, in_dim) == Some((payload_len, scales_len)) {
        return Some(PackingLayout::Mul1Trellis16x16);
    }
    if expected_q4_g64_bytes(out_dim, in_dim) == Some((payload_len, scales_len)) {
        return Some(if header_layout == PackingLayout::Mul1Trellis16x16 {
            PackingLayout::RowMajor
        } else {
            header_layout
        });
    }
    None
}

/// Computes a fast deterministic 64-bit FNV-1a digest over `config.json`, shard headers,
/// file sizes, and up to `7 × 64 KiB` evenly distributed slices per shard (`< 1 MiB`/file).
pub fn compute_sampled_source_fingerprint(
    config_bytes: &[u8],
    shards: &[(&Path, u64)],
) -> io::Result<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |state: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *state ^= b as u64;
            *state = state.wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(&mut h, config_bytes);
    let mut scratch = vec![0u8; FP_SAMPLE_BYTES];
    for &(path, file_size) in shards {
        feed(&mut h, &file_size.to_le_bytes());
        let mut f = File::open(path)?;
        let total = file_size as usize;
        let full_window = FP_SAMPLE_COUNT * FP_SAMPLE_BYTES;
        if total <= full_window {
            let mut rem = total;
            while rem > 0 {
                let want = rem.min(scratch.len());
                let n = f.read(&mut scratch[..want])?;
                if n == 0 {
                    break;
                }
                feed(&mut h, &scratch[..n]);
                rem -= n;
            }
        } else {
            let stride = (total - FP_SAMPLE_BYTES) / (FP_SAMPLE_COUNT - 1);
            for s in 0..FP_SAMPLE_COUNT {
                let off = (s * stride) as u64;
                f.seek(SeekFrom::Start(off))?;
                let n = f.read(&mut scratch[..FP_SAMPLE_BYTES])?;
                feed(&mut h, &scratch[..n]);
            }
        }
    }
    Ok(h)
}

/// Structured validation report for `oktin cache verify --json` (`UQFF_REPORT_JSON` pattern).
#[derive(Debug, Clone, PartialEq)]
pub struct CacheVerifyReport {
    pub version: u32,
    pub entry_count: usize,
    pub valid: bool,
    pub kl_mean: f32,
    pub ppl_delta: f32,
    pub errors: Vec<String>,
}

impl CacheVerifyReport {
    pub fn to_json(&self) -> String {
        let errs = self
            .errors
            .iter()
            .map(|e| format!("\"{}\"", e.replace('"', "'")))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"magic\":\"OKTQ4C01\",\"version\":{},\"entry_count\":{},\"valid\":{},\"kl_mean\":{:.6},\"ppl_delta\":{:.6},\"errors\":[{}]}}",
            self.version, self.entry_count, self.valid, self.kl_mean, self.ppl_delta, errs
        )
    }
}

/// Strictly validates `.oktin` cache headers (v1/v2/v3), checksum, and per-entry byte lengths.
pub fn verify_q4_cache_bytes(buf: &[u8], expected_fingerprint: u64) -> CacheVerifyReport {
    match parse_q4_cache_bytes_with_options(buf, expected_fingerprint, true) {
        Ok((version, meta, entries)) => {
            let mut errors = Vec::new();
            for (name, span) in &entries {
                if resolve_layer_packing(
                    meta.packing_layout,
                    span.out_dim,
                    span.in_dim,
                    span.q4_len,
                    span.scales_len,
                )
                .is_none()
                {
                    match expected_q4_g64_bytes(span.out_dim, span.in_dim) {
                        Some((exp_q4, exp_sc)) => {
                            errors.push(format!(
                                "shape mismatch for {name}: got ({}, {}) expected ({exp_q4}, {exp_sc})",
                                span.q4_len, span.scales_len
                            ));
                        }
                        None => errors.push(format!("dimension overflow for {name}")),
                    }
                }
            }
            CacheVerifyReport {
                version,
                entry_count: entries.len(),
                valid: errors.is_empty(),
                kl_mean: meta.kl_mean,
                ppl_delta: meta.ppl_delta,
                errors,
            }
        }
        Err(e) => CacheVerifyReport {
            version: 0,
            entry_count: 0,
            valid: false,
            kl_mean: 0.0,
            ppl_delta: 0.0,
            errors: vec![e.to_string()],
        },
    }
}

/// Quantization and evaluation provenance persisted inside `.oktin` v2/v3 cache headers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q4CacheMetadata {
    pub hadamard_block: u16,
    pub inverse_folded: bool,
    pub quant_recipe_version: u16,
    pub kl_mean: f32,
    pub ppl_delta: f32,
    pub packing_layout: PackingLayout,
}

impl Default for Q4CacheMetadata {
    fn default() -> Self {
        Self {
            hadamard_block: 0,
            inverse_folded: false,
            quant_recipe_version: 1,
            kl_mean: 0.0,
            ppl_delta: 0.0,
            packing_layout: PackingLayout::RowMajor,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Q4CacheEntry<'a> {
    pub name: &'a str,
    pub out_dim: usize,
    pub in_dim: usize,
    pub q4_data: &'a [u8],
    pub scales_bf16: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub struct EntrySpan {
    pub out_dim: usize,
    pub in_dim: usize,
    pub q4_offset: usize,
    pub q4_len: usize,
    pub scales_offset: usize,
    pub scales_len: usize,
}

pub struct Q4CacheMmap {
    weights: crate::WeightMap,
    entries: HashMap<String, EntrySpan>,
    metadata: Q4CacheMetadata,
    version: u32,
}

/// Validates and parses an in-memory `.oktin` cache buffer (v1 or v2).
/// By default (`parse_q4_cache_bytes`), uses lazy-open: validates magic, version,
/// source fingerprint, and all entry bounds without scanning the entire payload with
/// scalar FNV-1a (which would force full-file page faults before layer 0 runs).
/// Use `parse_q4_cache_bytes_with_options(..., true)` for opt-in full checksum verification.
pub fn parse_q4_cache_bytes(
    buf: &[u8],
    expected_fingerprint: u64,
) -> io::Result<(u32, Q4CacheMetadata, HashMap<String, EntrySpan>)> {
    parse_q4_cache_bytes_with_options(buf, expected_fingerprint, false)
}

/// Validates and parses an in-memory `.oktin` cache buffer with optional full-payload
/// FNV-1a checksum verification.
pub fn parse_q4_cache_bytes_with_options(
    buf: &[u8],
    expected_fingerprint: u64,
    verify_checksum: bool,
) -> io::Result<(u32, Q4CacheMetadata, HashMap<String, EntrySpan>)> {
    if buf.len() < Q4_CACHE_HEADER_SIZE_V1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Q4 cache file is truncated",
        ));
    }
    if buf[0..8] != Q4_CACHE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Q4 cache magic",
        ));
    }
    let version = read_u32_at(buf, 8)?;
    let (header_size, metadata) = match version {
        Q4_CACHE_VERSION_V1 => (Q4_CACHE_HEADER_SIZE_V1, Q4CacheMetadata::default()),
        Q4_CACHE_VERSION | Q4_CACHE_VERSION_V3 => {
            let min_hdr = if version == Q4_CACHE_VERSION_V3 {
                Q4_CACHE_HEADER_SIZE_V3
            } else {
                Q4_CACHE_HEADER_SIZE
            };
            if buf.len() < min_hdr {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Truncated v{version} Q4 cache header"),
                ));
            }
            let hadamard_block = read_u16_at(buf, 32)?;
            let inverse_folded = buf[34] != 0;
            let quant_recipe_version = read_u16_at(buf, 36)?;
            let kl_mean = f32::from_bits(read_u32_at(buf, 40)?);
            let ppl_delta = f32::from_bits(read_u32_at(buf, 44)?);
            let packing_layout = if version == Q4_CACHE_VERSION_V3 {
                PackingLayout::from_u8(buf[48]).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Invalid v3 packing layout byte: {}", buf[48]),
                    )
                })?
            } else {
                PackingLayout::RowMajor
            };
            (
                min_hdr,
                Q4CacheMetadata {
                    hadamard_block,
                    inverse_folded,
                    quant_recipe_version,
                    kl_mean,
                    ppl_delta,
                    packing_layout,
                },
            )
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported Q4 cache version: {version}"),
            ));
        }
    };
    let count = read_u32_at(buf, 12)? as usize;
    let fp = read_u64_at(buf, 16)?;
    if fp != expected_fingerprint {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Q4 cache source fingerprint mismatch",
        ));
    }
    let expected_sum = read_u64_at(buf, 24)?;
    if verify_checksum {
        let actual_sum = fnv1a_64(&buf[header_size..]);
        if actual_sum != expected_sum {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Q4 cache checksum mismatch",
            ));
        }
    }

    // Cap preallocation to prevent OOM from crafted header counts.
    let max_possible = (buf.len().saturating_sub(header_size)) / 36;
    if count > max_possible {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Q4 cache entry count exceeds payload bounds",
        ));
    }
    let mut entries = HashMap::with_capacity(count);
    let mut cursor = header_size;

    for _ in 0..count {
        let name_len = read_u32(buf, &mut cursor)? as usize;
        let name_end = cursor
            .checked_add(name_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Truncated cache entry name")
            })?;
        let name = std::str::from_utf8(&buf[cursor..name_end])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 name"))?
            .to_string();
        cursor = name_end;

        let to_usize = |v: u64| {
            usize::try_from(v).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Q4 cache dimension exceeds usize",
                )
            })
        };
        let out_dim = to_usize(read_u64(buf, &mut cursor)?)?;
        let in_dim = to_usize(read_u64(buf, &mut cursor)?)?;
        let q4_len = to_usize(read_u64(buf, &mut cursor)?)?;
        let scales_len = to_usize(read_u64(buf, &mut cursor)?)?;

        let q4_offset = cursor;
        cursor = cursor
            .checked_add(q4_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Truncated Q4 payload"))?;

        let scales_offset = cursor;
        cursor = cursor
            .checked_add(scales_len)
            .filter(|&end| end <= buf.len())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Truncated scales payload")
            })?;

        match entries.entry(name) {
            std::collections::hash_map::Entry::Occupied(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Duplicate Q4 cache entry name",
                ));
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(EntrySpan {
                    out_dim,
                    in_dim,
                    q4_offset,
                    q4_len,
                    scales_offset,
                    scales_len,
                });
            }
        }
    }

    Ok((version, metadata, entries))
}

impl Q4CacheMmap {
    /// Opens `.oktin` cache with lazy mmap (validates header, fingerprint, and entry bounds
    /// without eagerly faulting the entire payload).
    pub fn open(path: &Path, expected_fingerprint: u64) -> io::Result<Self> {
        Self::open_with_options(path, expected_fingerprint, false)
    }

    /// Opens `.oktin` cache and verifies the full-payload FNV-1a checksum (`--verify-cache`).
    pub fn open_verified(path: &Path, expected_fingerprint: u64) -> io::Result<Self> {
        Self::open_with_options(path, expected_fingerprint, true)
    }

    pub fn open_with_options(
        path: &Path,
        expected_fingerprint: u64,
        verify_checksum: bool,
    ) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Cache files are written atomically via temp file + rename and never mutated in place.
        let mmap = unsafe { Mmap::map(&file)? };
        let (version, metadata, entries) =
            parse_q4_cache_bytes_with_options(&mmap[..], expected_fingerprint, verify_checksum)?;
        Ok(Self {
            weights: crate::WeightMap::new(mmap, file),
            entries,
            metadata,
            version,
        })
    }

    pub fn metadata(&self) -> Q4CacheMetadata {
        self.metadata
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn get(&self, name: &str) -> Option<(usize, usize, &[u8], &[u8])> {
        let s = self.entries.get(name)?;
        Some((
            s.out_dim,
            s.in_dim,
            &self.weights.mmap[s.q4_offset..s.q4_offset + s.q4_len],
            &self.weights.mmap[s.scales_offset..s.scales_offset + s.scales_len],
        ))
    }

    /// Returns the resolved packing layout for a specific tensor entry in mixed-precision
    /// `.oktin` v3 caches (`Q4_G64` + `Mul1Trellis16x16`) without repacking.
    pub fn layer_packing_layout(&self, name: &str) -> Option<PackingLayout> {
        let s = self.entries.get(name)?;
        resolve_layer_packing(
            self.metadata.packing_layout,
            s.out_dim,
            s.in_dim,
            s.q4_len,
            s.scales_len,
        )
    }

    /// Retrieves a tensor entry together with its resolved per-layer [`PackingLayout`].
    pub fn get_typed(&self, name: &str) -> Option<TypedCacheEntry<'_>> {
        let layout = self.layer_packing_layout(name)?;
        let (out_dim, in_dim, payload, scales) = self.get(name)?;
        Some((layout, out_dim, in_dim, payload, scales))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Advises the OS to drop mmap backing pages for a single cached tensor after copy/upload.
    pub fn advise_dont_need(&self, name: &str) {
        if let Some(s) = self.entries.get(name) {
            let end = s.scales_offset.saturating_add(s.scales_len);
            let len = end.saturating_sub(s.q4_offset);
            let _ = self
                .weights
                .advise(s.q4_offset, len, crate::AdviceHint::DontNeed);
        }
    }

    /// Advises the OS to drop all mmap backing pages for this cache file.
    pub fn evict_all(&self) {
        let _ = self
            .weights
            .advise(0, self.weights.mmap.len(), crate::AdviceHint::DontNeed);
    }
}

/// Streaming on-disk `.oktin` v2 cache writer that flushes each quantized tensor straight
/// to a temporary file and atomically renames it on [`Self::finish`].
/// Keeps peak heap usage constant (~4 MiB buffer) instead of buffering an entire model in RAM.
pub struct Q4CacheWriter {
    tmp_path: PathBuf,
    final_path: PathBuf,
    fingerprint: u64,
    metadata: Q4CacheMetadata,
    writer: Option<BufWriter<File>>,
    payload_hash: u64,
    entry_count: u32,
    finished: bool,
}

impl Q4CacheWriter {
    pub fn create(path: &Path, fingerprint: u64, metadata: Q4CacheMetadata) -> io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            #[cfg(unix)]
            {
                use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)?;
                if parent
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("oktin-q4-cache-"))
                {
                    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
                }
            }
            #[cfg(not(unix))]
            fs::create_dir_all(parent)?;
        }
        static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("oktin.{}.{nonce}.tmp", std::process::id()));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let hdr_size = if metadata.packing_layout != PackingLayout::RowMajor {
            Q4_CACHE_HEADER_SIZE_V3
        } else {
            Q4_CACHE_HEADER_SIZE
        };
        writer.write_all(&vec![0u8; hdr_size])?;
        Ok(Self {
            tmp_path,
            final_path: path.to_path_buf(),
            fingerprint,
            metadata,
            writer: Some(writer),
            payload_hash: 0xcbf2_9ce4_8422_2325,
            entry_count: 0,
            finished: false,
        })
    }

    pub fn write_entry(&mut self, e: &Q4CacheEntry<'_>) -> io::Result<()> {
        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| io::Error::other("Q4CacheWriter already closed"))?;
        let name_bytes = e.name.as_bytes();
        let nb_len = (name_bytes.len() as u32).to_le_bytes();
        let out_b = (e.out_dim as u64).to_le_bytes();
        let in_b = (e.in_dim as u64).to_le_bytes();
        let q4_l = (e.q4_data.len() as u64).to_le_bytes();
        let sc_l = (e.scales_bf16.len() as u64).to_le_bytes();

        for chunk in [
            &nb_len[..],
            name_bytes,
            &out_b[..],
            &in_b[..],
            &q4_l[..],
            &sc_l[..],
            e.q4_data,
            e.scales_bf16,
        ] {
            fnv1a_64_update(&mut self.payload_hash, chunk);
            w.write_all(chunk)?;
        }
        self.entry_count = self.entry_count.saturating_add(1);
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<()> {
        let mut file = self
            .writer
            .take()
            .ok_or_else(|| io::Error::other("Q4CacheWriter already finished"))?
            .into_inner()
            .map_err(|e| e.into_error())?;
        let use_v3 = self.metadata.packing_layout != PackingLayout::RowMajor;
        let version = if use_v3 {
            Q4_CACHE_VERSION_V3
        } else {
            Q4_CACHE_VERSION
        };
        let hdr_len = if use_v3 {
            Q4_CACHE_HEADER_SIZE_V3
        } else {
            Q4_CACHE_HEADER_SIZE
        };
        let mut header = [0u8; Q4_CACHE_HEADER_SIZE_V3];
        header[0..8].copy_from_slice(&Q4_CACHE_MAGIC);
        header[8..12].copy_from_slice(&version.to_le_bytes());
        header[12..16].copy_from_slice(&self.entry_count.to_le_bytes());
        header[16..24].copy_from_slice(&self.fingerprint.to_le_bytes());
        header[24..32].copy_from_slice(&self.payload_hash.to_le_bytes());
        header[32..34].copy_from_slice(&self.metadata.hadamard_block.to_le_bytes());
        header[34] = u8::from(self.metadata.inverse_folded);
        header[36..38].copy_from_slice(&self.metadata.quant_recipe_version.to_le_bytes());
        header[40..44].copy_from_slice(&self.metadata.kl_mean.to_le_bytes());
        header[44..48].copy_from_slice(&self.metadata.ppl_delta.to_le_bytes());
        if use_v3 {
            header[48] = self.metadata.packing_layout as u8;
        }
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header[..hdr_len])?;
        file.sync_all()?;
        drop(file);
        fs::rename(&self.tmp_path, &self.final_path)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for Q4CacheWriter {
    fn drop(&mut self) {
        if !self.finished {
            drop(self.writer.take());
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Bounded queue depth for [`AsyncQ4CacheWriter`]. Caps peak in-flight RAM while overlapping
/// disk I/O + FNV-1a checksum hashing with CPU quantization and GPU H2D uploads.
pub const ASYNC_Q4_CACHE_QUEUE_DEPTH: usize = 3;

/// Maximum queued payload bytes in [`AsyncQ4CacheWriter`] before applying caller backpressure.
pub const ASYNC_Q4_CACHE_MAX_QUEUED_BYTES: usize = 128 * 1024 * 1024;

struct OwnedQ4CacheEntry {
    name: String,
    out_dim: usize,
    in_dim: usize,
    q4_data: Vec<u8>,
    scales_bf16: Vec<u8>,
    queued_bytes: usize,
}

enum AsyncWriterMsg {
    Entry(OwnedQ4CacheEntry),
    Finish,
}

/// Background-threaded `.oktin` v2 cache writer with bounded channel backpressure, explicit thread
/// join, error propagation, and atomic `write -> flush -> sync_all -> rename` finalization.
///
/// If dropped without calling [`Self::finish`], the worker exits cleanly and deletes the partial
/// temporary file so no corrupt `.oktin` cache is ever published.
/// Common sink interface implemented by both synchronous [`Q4CacheWriter`] and background
/// [`AsyncQ4CacheWriter`] so callers (e.g. `CpuLayer::load_with_cache`) can stream entries to either.
pub trait Q4CacheSink {
    fn write_entry(&mut self, e: &Q4CacheEntry<'_>) -> io::Result<()>;
}

impl Q4CacheSink for Q4CacheWriter {
    fn write_entry(&mut self, e: &Q4CacheEntry<'_>) -> io::Result<()> {
        Q4CacheWriter::write_entry(self, e)
    }
}

impl Q4CacheSink for AsyncQ4CacheWriter {
    fn write_entry(&mut self, e: &Q4CacheEntry<'_>) -> io::Result<()> {
        AsyncQ4CacheWriter::write_entry(self, e)
    }
}

struct QueueBudgetCloseGuard(std::sync::Arc<(std::sync::Mutex<(usize, bool)>, std::sync::Condvar)>);
impl Drop for QueueBudgetCloseGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = true;
        cvar.notify_all();
    }
}

pub struct AsyncQ4CacheWriter {
    tx: Option<std::sync::mpsc::SyncSender<AsyncWriterMsg>>,
    handle: Option<std::thread::JoinHandle<io::Result<()>>>,
    queue_budget: std::sync::Arc<(std::sync::Mutex<(usize, bool)>, std::sync::Condvar)>,
    max_queued_bytes: usize,
    failed: bool,
}

impl AsyncQ4CacheWriter {
    pub fn create(path: &Path, fingerprint: u64, metadata: Q4CacheMetadata) -> io::Result<Self> {
        Self::create_with_depth(path, fingerprint, metadata, ASYNC_Q4_CACHE_QUEUE_DEPTH)
    }

    pub fn create_with_depth(
        path: &Path,
        fingerprint: u64,
        metadata: Q4CacheMetadata,
        queue_depth: usize,
    ) -> io::Result<Self> {
        let mut inner = Q4CacheWriter::create(path, fingerprint, metadata)?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<AsyncWriterMsg>(queue_depth.max(1));
        let queue_budget = std::sync::Arc::new((
            std::sync::Mutex::new((0usize, false)),
            std::sync::Condvar::new(),
        ));
        let worker_budget = std::sync::Arc::clone(&queue_budget);
        let handle = std::thread::Builder::new()
            .name("oktin-q4-cache-writer".to_string())
            .spawn(move || -> io::Result<()> {
                let _close_guard = QueueBudgetCloseGuard(std::sync::Arc::clone(&worker_budget));
                while let Ok(msg) = rx.recv() {
                    match msg {
                        AsyncWriterMsg::Entry(e) => {
                            let borrowed = Q4CacheEntry {
                                name: e.name.as_str(),
                                out_dim: e.out_dim,
                                in_dim: e.in_dim,
                                q4_data: &e.q4_data,
                                scales_bf16: &e.scales_bf16,
                            };
                            let res = inner.write_entry(&borrowed);
                            let (lock, cvar) = &*worker_budget;
                            {
                                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                                st.0 = st.0.saturating_sub(e.queued_bytes);
                                cvar.notify_all();
                            }
                            res?;
                        }
                        AsyncWriterMsg::Finish => {
                            return inner.finish();
                        }
                    }
                }
                // Channel closed without Finish (e.g. loader aborted): drop `inner` to delete tmp file.
                Ok(())
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            queue_budget,
            max_queued_bytes: ASYNC_Q4_CACHE_MAX_QUEUED_BYTES,
            failed: false,
        })
    }

    fn reserve_bytes(&mut self, entry_bytes: usize) -> io::Result<()> {
        let (lock, cvar) = &*self.queue_budget;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !st.1 && st.0 > 0 && st.0.saturating_add(entry_bytes) > self.max_queued_bytes {
            st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.1 {
            self.failed = true;
            self.tx = None;
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "AsyncQ4CacheWriter worker stopped",
            ));
        }
        st.0 = st.0.saturating_add(entry_bytes);
        Ok(())
    }

    fn release_bytes(&self, entry_bytes: usize) {
        let (lock, cvar) = &*self.queue_budget;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.0 = st.0.saturating_sub(entry_bytes);
        cvar.notify_all();
    }

    pub fn write_entry(&mut self, e: &Q4CacheEntry<'_>) -> io::Result<()> {
        if self.failed || self.tx.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "AsyncQ4CacheWriter worker stopped",
            ));
        }
        let entry_bytes = e.q4_data.len().saturating_add(e.scales_bf16.len());
        self.reserve_bytes(entry_bytes)?;
        self.send_reserved(
            e.name.to_string(),
            e.out_dim,
            e.in_dim,
            e.q4_data.to_vec(),
            e.scales_bf16.to_vec(),
            entry_bytes,
        )
    }

    pub fn write_owned(
        &mut self,
        name: String,
        out_dim: usize,
        in_dim: usize,
        q4_data: Vec<u8>,
        scales_bf16: Vec<u8>,
    ) -> io::Result<()> {
        if self.failed || self.tx.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "AsyncQ4CacheWriter worker stopped",
            ));
        }
        let entry_bytes = q4_data.len().saturating_add(scales_bf16.len());
        self.reserve_bytes(entry_bytes)?;
        self.send_reserved(name, out_dim, in_dim, q4_data, scales_bf16, entry_bytes)
    }

    fn send_reserved(
        &mut self,
        name: String,
        out_dim: usize,
        in_dim: usize,
        q4_data: Vec<u8>,
        scales_bf16: Vec<u8>,
        queued_bytes: usize,
    ) -> io::Result<()> {
        let Some(tx) = self.tx.as_ref() else {
            self.release_bytes(queued_bytes);
            return Err(io::Error::other("AsyncQ4CacheWriter already finished"));
        };
        if tx
            .send(AsyncWriterMsg::Entry(OwnedQ4CacheEntry {
                name,
                out_dim,
                in_dim,
                q4_data,
                scales_bf16,
                queued_bytes,
            }))
            .is_err()
        {
            self.release_bytes(queued_bytes);
            self.failed = true;
            self.tx = None;
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "AsyncQ4CacheWriter worker stopped",
            ));
        }
        Ok(())
    }

    /// Signals completion, explicitly joins the background writer thread, and returns its I/O result.
    pub fn finish(mut self) -> io::Result<()> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(AsyncWriterMsg::Finish);
        }
        if let Some(handle) = self.handle.take() {
            match handle.join() {
                Ok(res) => res,
                Err(_) => Err(io::Error::other(
                    "AsyncQ4CacheWriter worker thread panicked",
                )),
            }
        } else {
            Ok(())
        }
    }
}

impl Drop for AsyncQ4CacheWriter {
    fn drop(&mut self) {
        // Close channel first so worker exits without finalizing, then join to guarantee tmp cleanup.
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub fn save_q4_cache(
    path: &Path,
    fingerprint: u64,
    entries: &[Q4CacheEntry<'_>],
) -> io::Result<()> {
    save_q4_cache_with_metadata(path, fingerprint, entries, Q4CacheMetadata::default())
}

pub fn save_q4_cache_with_metadata(
    path: &Path,
    fingerprint: u64,
    entries: &[Q4CacheEntry<'_>],
    metadata: Q4CacheMetadata,
) -> io::Result<()> {
    let mut writer = Q4CacheWriter::create(path, fingerprint, metadata)?;
    for e in entries {
        writer.write_entry(e)?;
    }
    writer.finish()
}

pub fn default_q4_cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("oktin").join("q4_cache");
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("oktin")
            .join("q4_cache");
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn geteuid() -> u32;
        }
        // SAFETY: POSIX `geteuid()` takes no arguments, has no side effects, and cannot fail.
        let uid = unsafe { geteuid() };
        std::env::temp_dir().join(format!("oktin-q4-cache-{uid}"))
    }
    #[cfg(not(unix))]
    std::env::temp_dir().join("oktin-q4-cache")
}

pub fn clear_q4_cache() -> io::Result<u64> {
    let dir = default_q4_cache_dir();
    if !dir.exists() {
        return Ok(0);
    }
    let mut freed = 0u64;
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            freed += entry.metadata().map(|m| m.len()).unwrap_or(0);
            let _ = fs::remove_file(path);
        }
    }
    Ok(freed)
}

pub fn compute_fingerprint(tag: &str, total_bytes: u64, tensor_count: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_64_update(&mut h, tag.as_bytes());
    fnv1a_64_update(&mut h, &total_bytes.to_le_bytes());
    fnv1a_64_update(&mut h, &tensor_count.to_le_bytes());
    h
}

fn read_u16_at(buf: &[u8], offset: usize) -> io::Result<u16> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_at(buf: &[u8], offset: usize) -> io::Result<u32> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_at(buf: &[u8], offset: usize) -> io::Result<u64> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_u32(buf: &[u8], cursor: &mut usize) -> io::Result<u32> {
    let v = read_u32_at(buf, *cursor)?;
    *cursor += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], cursor: &mut usize) -> io::Result<u64> {
    let v = read_u64_at(buf, *cursor)?;
    *cursor += 8;
    Ok(v)
}

#[inline]
fn fnv1a_64_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_64_update(&mut h, bytes);
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_entry_release_preserves_data_and_scales() {
        let path =
            std::env::temp_dir().join(format!("oktin-q4-advice-{}.oktin", std::process::id()));
        let packed = vec![0x42; 256 * 1024];
        let scales = vec![0x55; 16384];
        let entry = Q4CacheEntry {
            name: "w",
            out_dim: 512,
            in_dim: 1024,
            q4_data: &packed,
            scales_bf16: &scales,
        };
        save_q4_cache(&path, 123, &[entry]).unwrap();
        let cache = Q4CacheMmap::open(&path, 123).unwrap();
        cache.advise_dont_need("w");
        let (_, _, q, s) = cache.get("w").unwrap();
        assert_eq!(q, packed);
        assert_eq!(s, scales);
        drop(cache);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_q4_cache_roundtrip_and_corruption_rejection() {
        let dir = std::env::temp_dir().join(format!("oktin_q4_cache_test_{}", std::process::id()));
        let path = dir.join("model.oktin");
        let fp = compute_fingerprint("test-model-v1", 1024, 2);

        let q4_a = vec![0xABu8; 32];
        let sc_a = vec![0x3Cu8; 2];
        let q4_b = vec![0xCDu8; 64];
        let sc_b = vec![0x40u8; 4];

        let entries = vec![
            Q4CacheEntry {
                name: "model.layers.0.self_attn.q_proj.weight",
                out_dim: 1,
                in_dim: 64,
                q4_data: &q4_a,
                scales_bf16: &sc_a,
            },
            Q4CacheEntry {
                name: "model.layers.0.mlp.down_proj.weight",
                out_dim: 2,
                in_dim: 64,
                q4_data: &q4_b,
                scales_bf16: &sc_b,
            },
        ];

        save_q4_cache(&path, fp, &entries).expect("save cache");
        let cache = Q4CacheMmap::open(&path, fp).expect("open cache");
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.version(), Q4_CACHE_VERSION);

        let (od, id, q, s) = cache
            .get("model.layers.0.self_attn.q_proj.weight")
            .expect("entry a");
        assert_eq!((od, id), (1, 64));
        assert_eq!(q, q4_a.as_slice());
        assert_eq!(s, sc_a.as_slice());

        // Fingerprint mismatch rejected
        assert!(Q4CacheMmap::open(&path, fp ^ 1).is_err());

        // Release mmap handle before rewriting the file (required on Windows).
        drop(cache);

        // v2 metadata roundtrip
        let meta = Q4CacheMetadata {
            hadamard_block: 64,
            inverse_folded: true,
            quant_recipe_version: 2,
            kl_mean: 0.0125,
            ppl_delta: 0.08,
            ..Default::default()
        };
        save_q4_cache_with_metadata(&path, fp, &entries, meta).expect("save v2");
        let cache_v2 = Q4CacheMmap::open(&path, fp).expect("open v2");
        assert_eq!(cache_v2.metadata(), meta);
        drop(cache_v2);

        // Backward-read compatibility for v1 header
        let raw_v2 = fs::read(&path).unwrap();
        let payload = &raw_v2[Q4_CACHE_HEADER_SIZE..];
        let mut raw_v1 = Vec::with_capacity(Q4_CACHE_HEADER_SIZE_V1 + payload.len());
        raw_v1.extend_from_slice(&Q4_CACHE_MAGIC);
        raw_v1.extend_from_slice(&Q4_CACHE_VERSION_V1.to_le_bytes());
        raw_v1.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        raw_v1.extend_from_slice(&fp.to_le_bytes());
        raw_v1.extend_from_slice(&fnv1a_64(payload).to_le_bytes());
        raw_v1.extend_from_slice(payload);
        let (ver_v1, meta_v1, parsed_v1) = parse_q4_cache_bytes(&raw_v1, fp).expect("parse v1");
        assert_eq!(ver_v1, Q4_CACHE_VERSION_V1);
        assert_eq!(meta_v1, Q4CacheMetadata::default());
        assert_eq!(parsed_v1.len(), 2);

        // Corruption rejected via FNV-1a checksum when verify_checksum is enabled
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(Q4CacheMmap::open_verified(&path, fp).is_err());
        // Lazy-open still succeeds on valid header/bounds without faulting payload
        assert!(Q4CacheMmap::open(&path, fp).is_ok());

        // Crafted entry count must never OOM/panic
        let mut evil = [0u8; Q4_CACHE_HEADER_SIZE];
        evil[0..8].copy_from_slice(&Q4_CACHE_MAGIC);
        evil[8..12].copy_from_slice(&Q4_CACHE_VERSION.to_le_bytes());
        evil[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        evil[16..24].copy_from_slice(&fp.to_le_bytes());
        evil[24..32].copy_from_slice(&fnv1a_64(&[]).to_le_bytes());
        assert!(parse_q4_cache_bytes(&evil, fp).is_err());

        // Unfinished streaming writer removes its temp file on drop
        let aborted_path = dir.join("aborted.oktin");
        let tmp_path;
        {
            let mut w = Q4CacheWriter::create(&aborted_path, fp, Q4CacheMetadata::default())
                .expect("create streaming writer");
            tmp_path = w.tmp_path.clone();
            w.write_entry(&entries[0]).expect("write streaming entry");
            assert!(tmp_path.exists());
        }
        assert!(!tmp_path.exists());
        assert!(!aborted_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_async_q4_cache_writer_roundtrip_and_sync_parity() {
        let dir =
            std::env::temp_dir().join(format!("oktin-async-q4-parity-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sync_path = dir.join("sync.oktin");
        let async_path = dir.join("async.oktin");
        let fp = compute_fingerprint("test-async-parity", 4096, 2);
        let meta = Q4CacheMetadata {
            hadamard_block: 64,
            inverse_folded: true,
            quant_recipe_version: 2,
            kl_mean: 0.0125,
            ppl_delta: 0.05,
            ..Default::default()
        };
        let q4_a = vec![0xA5u8; 256];
        let sc_a = vec![0x3Cu8; 16];
        let q4_b = vec![0x5Au8; 512];
        let sc_b = vec![0x3Du8; 32];
        let entries = [
            Q4CacheEntry {
                name: "model.layers.0.self_attn.q_proj.weight",
                out_dim: 16,
                in_dim: 32,
                q4_data: &q4_a,
                scales_bf16: &sc_a,
            },
            Q4CacheEntry {
                name: "model.layers.0.mlp.gate_proj.weight",
                out_dim: 32,
                in_dim: 32,
                q4_data: &q4_b,
                scales_bf16: &sc_b,
            },
        ];

        save_q4_cache_with_metadata(&sync_path, fp, &entries, meta).unwrap();

        let mut aw = AsyncQ4CacheWriter::create(&async_path, fp, meta).unwrap();
        for e in &entries {
            aw.write_entry(e).unwrap();
        }
        aw.finish().unwrap();

        let sync_bytes = fs::read(&sync_path).unwrap();
        let async_bytes = fs::read(&async_path).unwrap();
        assert_eq!(
            sync_bytes, async_bytes,
            "async .oktin must match sync byte-for-byte"
        );

        let mmap = Q4CacheMmap::open_verified(&async_path, fp).unwrap();
        assert_eq!(mmap.len(), 2);
        assert_eq!(mmap.metadata(), meta);
        let (od, id, q, s) = mmap.get("model.layers.0.mlp.gate_proj.weight").unwrap();
        assert_eq!((od, id), (32, 32));
        assert_eq!(q, &q4_b[..]);
        assert_eq!(s, &sc_b[..]);

        // Verify no stray .tmp files left behind
        let leftover_tmp = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!leftover_tmp, "no .tmp files should remain after finish()");

        drop(mmap);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_async_q4_cache_writer_drop_aborts_and_cleans_tmp() {
        let dir = std::env::temp_dir().join(format!("oktin-async-q4-abort-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let final_path = dir.join("aborted.oktin");
        let fp = compute_fingerprint("test-async-abort", 1024, 1);

        {
            let mut aw =
                AsyncQ4CacheWriter::create(&final_path, fp, Q4CacheMetadata::default()).unwrap();
            aw.write_entry(&Q4CacheEntry {
                name: "partial.weight",
                out_dim: 8,
                in_dim: 64,
                q4_data: &[0x11u8; 256],
                scales_bf16: &[0x3Cu8; 16],
            })
            .unwrap();
            // Drop without calling finish()
        }

        assert!(
            !final_path.exists(),
            "aborted cache must not be renamed to final path"
        );
        let leftover_tmp = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(
            !leftover_tmp,
            "aborted cache must remove temporary file on drop"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_async_q4_cache_writer_backpressure_and_error_propagation() {
        let dir = std::env::temp_dir().join(format!("oktin_async_q4_bp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Backpressure: write 12 entries through a bounded queue of depth 2.
        let path = dir.join("bp.oktin");
        let fp = compute_fingerprint("bp-test", 1234, 12);
        let mut writer =
            AsyncQ4CacheWriter::create_with_depth(&path, fp, Q4CacheMetadata::default(), 2)
                .unwrap();
        let sink: &mut dyn Q4CacheSink = &mut writer;
        for i in 0..12usize {
            let name = format!("model.layers.{i}.self_attn.q_proj.weight");
            let q4 = vec![(i as u8).wrapping_mul(17); 64];
            let sc = vec![0x80u8, 0x3Fu8, 0x00u8, 0x3Fu8];
            sink.write_entry(&Q4CacheEntry {
                name: &name,
                out_dim: 2,
                in_dim: 64,
                q4_data: &q4,
                scales_bf16: &sc,
            })
            .unwrap();
        }
        writer.finish().unwrap();

        let mmap = Q4CacheMmap::open(&path, fp).expect("cache open");
        for i in 0..12usize {
            let name = format!("model.layers.{i}.self_attn.q_proj.weight");
            let (od, id, q4, _) = mmap.get(&name).expect("entry present");
            assert_eq!((od, id), (2, 64));
            assert_eq!(q4[0], (i as u8).wrapping_mul(17));
        }
        drop(mmap);

        // 2. Worker I/O error propagation: target path is an existing directory so atomic rename fails.
        let bad_target = dir.join("is_a_dir.oktin");
        fs::create_dir_all(&bad_target).unwrap();
        let mut bad_writer =
            AsyncQ4CacheWriter::create_with_depth(&bad_target, fp, Q4CacheMetadata::default(), 2)
                .unwrap();
        bad_writer
            .write_entry(&Q4CacheEntry {
                name: "w",
                out_dim: 1,
                in_dim: 64,
                q4_data: &[0u8; 32],
                scales_bf16: &[0u8; 2],
            })
            .unwrap();
        assert!(
            bad_writer.finish().is_err(),
            "finish() must propagate worker rename error"
        );

        // 3. Mid-stream worker exit: first write_entry latches `failed = true` and clears `tx`,
        //    and subsequent write_entry calls immediately return BrokenPipe without cloning.
        let (tx_dead, rx_dead) = std::sync::mpsc::sync_channel::<AsyncWriterMsg>(1);
        drop(rx_dead);
        let mut dead_writer = AsyncQ4CacheWriter {
            tx: Some(tx_dead),
            handle: Some(std::thread::spawn(|| {
                Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "simulated mid-stream write error",
                ))
            })),
            queue_budget: std::sync::Arc::new((
                std::sync::Mutex::new((0usize, false)),
                std::sync::Condvar::new(),
            )),
            max_queued_bytes: ASYNC_Q4_CACHE_MAX_QUEUED_BYTES,
            failed: false,
        };
        let sample_entry = Q4CacheEntry {
            name: "w_dead",
            out_dim: 1,
            in_dim: 64,
            q4_data: &[0u8; 32],
            scales_bf16: &[0u8; 2],
        };
        let err1 = dead_writer
            .write_entry(&sample_entry)
            .expect_err("first write after worker exit must fail");
        assert_eq!(err1.kind(), io::ErrorKind::BrokenPipe);
        assert!(
            dead_writer.failed,
            "failed flag must latch true on SendError"
        );
        assert!(
            dead_writer.tx.is_none(),
            "tx must be cleared after SendError"
        );
        let err2 = dead_writer
            .write_entry(&sample_entry)
            .expect_err("second write must short-circuit with BrokenPipe");
        assert_eq!(err2.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(
            dead_writer.queue_budget.0.lock().unwrap().0,
            0,
            "failed send must release reserved queue bytes"
        );
        let err_owned = dead_writer
            .write_owned("w_dead2".to_string(), 1, 64, vec![0u8; 32], vec![0u8; 2])
            .expect_err("write_owned must fast-fail when tx is None");
        assert_eq!(err_owned.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(
            dead_writer.queue_budget.0.lock().unwrap().0,
            0,
            "fast-fail write_owned must not leak queue budget"
        );
        let fin_err = dead_writer
            .finish()
            .expect_err("finish() must still surface original worker I/O error");
        assert_eq!(fin_err.kind(), io::ErrorKind::WriteZero);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_async_q4_cache_writer_byte_budget_backpressure_and_wakeup() {
        // 1. Caller blocks when queued_bytes + entry_bytes > max_queued_bytes and wakes once
        //    the worker drains and releases budget.
        let budget = std::sync::Arc::new((
            std::sync::Mutex::new((0usize, false)),
            std::sync::Condvar::new(),
        ));
        let (tx, rx) = std::sync::mpsc::sync_channel::<AsyncWriterMsg>(4);
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let worker_budget = std::sync::Arc::clone(&budget);
        let worker = std::thread::spawn(move || -> io::Result<()> {
            let _guard = QueueBudgetCloseGuard(std::sync::Arc::clone(&worker_budget));
            // Hold before draining first entry so caller hits byte budget on second entry.
            let _ = release_rx.recv();
            while let Ok(msg) = rx.recv() {
                match msg {
                    AsyncWriterMsg::Entry(e) => {
                        let (lock, cvar) = &*worker_budget;
                        let mut st = lock.lock().unwrap_or_else(|p| p.into_inner());
                        st.0 = st.0.saturating_sub(e.queued_bytes);
                        cvar.notify_all();
                    }
                    AsyncWriterMsg::Finish => return Ok(()),
                }
            }
            Ok(())
        });

        let mut writer = AsyncQ4CacheWriter {
            tx: Some(tx),
            handle: Some(worker),
            queue_budget: std::sync::Arc::clone(&budget),
            max_queued_bytes: 34,
            failed: false,
        };
        let entry = Q4CacheEntry {
            name: "w0",
            out_dim: 1,
            in_dim: 64,
            q4_data: &[0u8; 32],
            scales_bf16: &[0u8; 2],
        };
        // First entry (34 bytes) fits within max_queued_bytes == 34.
        writer.write_entry(&entry).unwrap();
        assert_eq!(budget.0.lock().unwrap().0, 34);

        // Second entry must block until worker drains first entry.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<io::Result<()>>();
        let caller = std::thread::spawn(move || {
            let r = writer.write_entry(&Q4CacheEntry {
                name: "w1",
                out_dim: 1,
                in_dim: 64,
                q4_data: &[1u8; 32],
                scales_bf16: &[2u8; 2],
            });
            let _ = done_tx.send(r);
            writer
        });
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "second write_entry should block while byte budget is full"
        );
        release_tx.send(()).unwrap();
        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("second write_entry should unblock once worker drains")
            .unwrap();
        let writer = caller.join().unwrap();
        writer.finish().unwrap();
        assert_eq!(budget.0.lock().unwrap().0, 0);

        // 2. QueueBudgetCloseGuard wakes a blocked caller with BrokenPipe when worker exits.
        let budget2 = std::sync::Arc::new((
            std::sync::Mutex::new((34usize, false)),
            std::sync::Condvar::new(),
        ));
        let (tx2, _rx2) = std::sync::mpsc::sync_channel::<AsyncWriterMsg>(4);
        let (fail_tx, fail_rx) = std::sync::mpsc::channel::<()>();
        let worker_budget2 = std::sync::Arc::clone(&budget2);
        let worker2 = std::thread::spawn(move || -> io::Result<()> {
            let _guard = QueueBudgetCloseGuard(worker_budget2);
            let _ = fail_rx.recv();
            Err(io::Error::new(io::ErrorKind::WriteZero, "disk full"))
        });
        let mut writer2 = AsyncQ4CacheWriter {
            tx: Some(tx2),
            handle: Some(worker2),
            queue_budget: std::sync::Arc::clone(&budget2),
            max_queued_bytes: 34,
            failed: false,
        };
        let (err_tx, err_rx) = std::sync::mpsc::channel::<io::ErrorKind>();
        let caller2 = std::thread::spawn(move || {
            let err = writer2
                .write_entry(&Q4CacheEntry {
                    name: "w_blocked",
                    out_dim: 1,
                    in_dim: 64,
                    q4_data: &[0u8; 32],
                    scales_bf16: &[0u8; 2],
                })
                .expect_err("blocked caller must wake with BrokenPipe on worker exit");
            let _ = err_tx.send(err.kind());
            assert!(writer2.failed);
            assert!(writer2.tx.is_none());
            writer2
        });
        assert!(
            err_rx
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "caller should be blocked waiting for byte budget"
        );
        fail_tx.send(()).unwrap();
        let kind = err_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("QueueBudgetCloseGuard must wake blocked caller");
        assert_eq!(kind, io::ErrorKind::BrokenPipe);
        let writer2 = caller2.join().unwrap();
        assert_eq!(
            writer2.finish().unwrap_err().kind(),
            io::ErrorKind::WriteZero
        );
    }

    #[test]
    fn test_q4_cache_rejects_duplicate_entry_names() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_q4_dup_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dup.oktin");
        let meta = Q4CacheMetadata::default();
        let mut writer = Q4CacheWriter::create(&path, 0x1234_5678, meta).unwrap();
        let e = Q4CacheEntry {
            name: "model.layers.0.self_attn.q_proj.weight",
            out_dim: 1,
            in_dim: 64,
            q4_data: &[0u8; 32],
            scales_bf16: &[0u8; 2],
        };
        writer.write_entry(&e).unwrap();
        writer.write_entry(&e).unwrap();
        writer.finish().unwrap();

        let bytes = fs::read(&path).unwrap();
        let err = parse_q4_cache_bytes_with_options(&bytes, 0x1234_5678, true)
            .expect_err("duplicate entry names must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("Duplicate"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sampled_source_fingerprint_detects_same_size_mid_file_edit() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_fp_sample_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard.safetensors");
        let size = FP_SAMPLE_COUNT * FP_SAMPLE_BYTES + 128;
        let mut data = vec![0x41u8; size];
        fs::write(&path, &data).unwrap();
        let fp1 = compute_sampled_source_fingerprint(b"{}", &[(&path, size as u64)]).unwrap();

        // Flip 1 byte in the exact middle sample window (same file size).
        data[size / 2] ^= 0xFF;
        fs::write(&path, &data).unwrap();
        let fp2 = compute_sampled_source_fingerprint(b"{}", &[(&path, size as u64)]).unwrap();
        assert_ne!(fp1, fp2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_q4_cache_bytes_reports_valid_and_json() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_verify_v3_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ok.oktin");
        let meta = Q4CacheMetadata::default();
        let mut writer = Q4CacheWriter::create(&path, 0xABCD, meta).unwrap();
        writer
            .write_entry(&Q4CacheEntry {
                name: "w0",
                out_dim: 2,
                in_dim: 64,
                q4_data: &[0u8; 64],
                scales_bf16: &[0u8; 4],
            })
            .unwrap();
        writer.finish().unwrap();

        let bytes = fs::read(&path).unwrap();
        let report = verify_q4_cache_bytes(&bytes, 0xABCD);
        assert!(report.valid, "errors={:?}", report.errors);
        assert_eq!(report.entry_count, 1);
        assert!(report.to_json().contains("\"valid\":true"));
        assert_eq!(
            PackingLayout::from_u8(3),
            Some(PackingLayout::Mul1Trellis16x16)
        );
        assert_eq!(PackingLayout::from_u8(2), Some(PackingLayout::Tiled16Row));
        assert_eq!(PackingLayout::Tiled16Row.tile_rows(), 16);
        assert!(PackingLayout::Tiled16Row.matches_out_dim(64));
        assert!(!PackingLayout::Tiled16Row.matches_out_dim(17));

        // Round-trip v3 header packing_layout persistence + invalid byte rejection.
        let v3_path = dir.join("v3_t16.oktin");
        let v3_meta = Q4CacheMetadata {
            packing_layout: PackingLayout::Tiled16Row,
            ..Default::default()
        };
        let mut w3 = Q4CacheWriter::create(&v3_path, 0x1234, v3_meta).unwrap();
        w3.write_entry(&Q4CacheEntry {
            name: "w16",
            out_dim: 16,
            in_dim: 64,
            q4_data: &[0u8; 512],
            scales_bf16: &[0u8; 32],
        })
        .unwrap();
        w3.finish().unwrap();
        let mut v3_bytes = fs::read(&v3_path).unwrap();
        let (ver, parsed_meta, _) =
            parse_q4_cache_bytes_with_options(&v3_bytes, 0x1234, true).unwrap();
        assert_eq!(ver, Q4_CACHE_VERSION_V3);
        assert_eq!(parsed_meta.packing_layout, PackingLayout::Tiled16Row);
        v3_bytes[48] = 99;
        assert!(parse_q4_cache_bytes_with_options(&v3_bytes, 0x1234, false).is_err());

        // Mixed-precision v3 cache containing Q4_G64 (attention) + Mul1Trellis16x16 (FFN).
        let mixed_path = dir.join("v3_mixed.oktin");
        let mixed_meta = Q4CacheMetadata {
            hadamard_block: 64,
            inverse_folded: true,
            packing_layout: PackingLayout::Mul1Trellis16x16,
            ..Default::default()
        };
        let mut wm = Q4CacheWriter::create(&mixed_path, 0x5678, mixed_meta).unwrap();
        wm.write_entry(&Q4CacheEntry {
            name: "model.layers.0.self_attn.q_proj",
            out_dim: 16,
            in_dim: 64,
            q4_data: &[0u8; 512],
            scales_bf16: &[0u8; 32],
        })
        .unwrap();
        wm.write_entry(&Q4CacheEntry {
            name: "model.layers.0.mlp.down_proj",
            out_dim: 16,
            in_dim: 16,
            q4_data: &[0u8; 256],
            scales_bf16: &[0u8; 4],
        })
        .unwrap();
        wm.finish().unwrap();

        let mixed_bytes = fs::read(&mixed_path).unwrap();
        let mixed_report = verify_q4_cache_bytes(&mixed_bytes, 0x5678);
        assert!(mixed_report.valid, "errors={:?}", mixed_report.errors);
        assert_eq!(mixed_report.version, Q4_CACHE_VERSION_V3);
        let mapped = Q4CacheMmap::open_verified(&mixed_path, 0x5678).unwrap();
        assert_eq!(
            mapped.layer_packing_layout("model.layers.0.self_attn.q_proj"),
            Some(PackingLayout::RowMajor)
        );
        assert_eq!(
            mapped.layer_packing_layout("model.layers.0.mlp.down_proj"),
            Some(PackingLayout::Mul1Trellis16x16)
        );
        let (kind, out_d, in_d, data, sc) =
            mapped.get_typed("model.layers.0.mlp.down_proj").unwrap();
        assert_eq!(kind, PackingLayout::Mul1Trellis16x16);
        assert_eq!((out_d, in_d, data.len(), sc.len()), (16, 16, 256, 4));

        let _ = fs::remove_dir_all(&dir);
    }
}
