//! Contiguous flash/SSD neuron-bundle streamer (`256–512 KB` clusters) with
//! alignment-safe unbuffered/pread fallback.

use oktin_hw::profile::{IoStrategy, StorageClass, align_up};

/// Contiguous bundle descriptor (`up`/`gate` row + `down` column packed together).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeuronBundlePlan {
    pub bundle_offset: usize,
    pub bundle_len: usize,
    pub aligned_read_len: usize,
    pub strategy: IoStrategy,
}

pub fn plan_neuron_bundle_read(
    storage: StorageClass,
    page_size: usize,
    sector_size: usize,
    offset: usize,
    payload_bytes: usize,
    simulated_direct_err: Option<&str>,
) -> (NeuronBundlePlan, Option<String>) {
    let alignment = page_size.max(sector_size).max(512);
    let min_cluster = storage.recommended_read_chunk_bytes();
    let bundle_offset = (offset / alignment) * alignment;
    let prefix_pad = offset.saturating_sub(bundle_offset);
    let aligned_read_len = align_up(
        prefix_pad.saturating_add(payload_bytes).max(min_cluster),
        alignment,
    );

    if let Some(err) = simulated_direct_err {
        return (
            NeuronBundlePlan {
                bundle_offset,
                bundle_len: payload_bytes,
                aligned_read_len,
                strategy: IoStrategy::PosixPreadMadvise,
            },
            Some(format!(
                "Direct/unbuffered read failed ({err}); fell back to pread + madvise."
            )),
        );
    }

    let strategy = match storage {
        StorageClass::Nvme | StorageClass::SataSsd => IoStrategy::IoUringDirect,
        StorageClass::Ufs | StorageClass::EmmcSd => IoStrategy::PosixPreadMadvise,
        StorageClass::Unknown => IoStrategy::BufferedFallback,
    };

    (
        NeuronBundlePlan {
            bundle_offset,
            bundle_len: payload_bytes,
            aligned_read_len,
            strategy,
        },
        None,
    )
}

/// Reads an exact neuron-bundle payload from `file` using alignment-safe positional I/O
/// (`pread` on Unix, `Seek + Read` on non-Unix) with strict bounds and offset checks.
pub fn read_neuron_bundle(
    file: &std::fs::File,
    offset: u64,
    payload_bytes: usize,
    storage: StorageClass,
    page_size: usize,
    sector_size: usize,
) -> std::io::Result<Vec<u8>> {
    use std::io::{Error, ErrorKind};

    let file_len = file.metadata()?.len();
    let end = offset
        .checked_add(payload_bytes as u64)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "bundle offset + len overflow"))?;
    if end > file_len {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            format!("bundle read [{offset}, {end}) exceeds file length {file_len}"),
        ));
    }
    if payload_bytes == 0 {
        return Ok(Vec::new());
    }

    let offset_usize = usize::try_from(offset)
        .map_err(|_| Error::new(ErrorKind::InvalidInput, "bundle offset exceeds usize"))?;
    let alignment = page_size.max(sector_size).max(512);
    let (plan, _) = plan_neuron_bundle_read(
        storage,
        page_size,
        sector_size,
        offset_usize,
        payload_bytes,
        None,
    );

    let bundle_off_u64 = plan.bundle_offset as u64;
    if !bundle_off_u64.is_multiple_of(alignment as u64) || bundle_off_u64 > offset {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "computed bundle offset is not properly aligned",
        ));
    }

    let prefix_pad = (offset - bundle_off_u64) as usize;
    let needed = prefix_pad
        .checked_add(payload_bytes)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "aligned read size overflow"))?;
    let max_avail = usize::try_from(file_len - bundle_off_u64).unwrap_or(usize::MAX);
    let read_len = plan.aligned_read_len.min(max_avail);
    if read_len < needed {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            "file truncated before end of neuron bundle",
        ));
    }

    let mut buf = vec![0u8; read_len];
    read_exact_at_pos(file, &mut buf, bundle_off_u64)?;
    Ok(buf[prefix_pad..prefix_pad + payload_bytes].to_vec())
}

/// Page-aligned heap slab reused across flash-stream reads (zero per-bundle allocations).
pub struct AlignedBuffer {
    ptr: *mut u8,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively with no interior mutability.
unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new_zeroed(len: usize, align: usize) -> std::io::Result<Self> {
        use std::io::{Error, ErrorKind};

        let align = align.max(4096).next_power_of_two();
        let len = align_up(len.max(align), align);
        let layout = std::alloc::Layout::from_size_align(len, align)
            .map_err(|e| Error::new(ErrorKind::InvalidInput, e.to_string()))?;
        // SAFETY: `len > 0` and `align` is a power-of-two multiple >= 4096.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Ok(Self { ptr, len, align })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusive `&mut self` guarantees unique access to `len` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn align(&self) -> usize {
        self.align
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.len, self.align) {
            // SAFETY: matches the exact layout passed to `alloc_zeroed`.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

/// Opens an immutable weight file read-only with optional Linux `O_DIRECT`, falling back
/// transparently to buffered positional `pread` on filesystems returning `EINVAL`/`EPERM`/`EOPNOTSUPP`.
///
/// Under `ZdrMode::Strict`, this function strictly opens read-only (`.read(true)`).
#[cold]
#[inline(never)]
pub fn open_direct_or_fallback(
    path: &std::path::Path,
    storage: StorageClass,
) -> std::io::Result<(std::fs::File, bool)> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if matches!(storage, StorageClass::Nvme | StorageClass::Ufs) {
            #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
            const O_DIRECT: i32 = 0o200000;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
            const O_DIRECT: i32 = 0o40000;

            if let Ok(file) = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
            {
                let probe = AlignedBuffer::new_zeroed(4096, 4096)?;
                let mut probe = probe;
                match read_exact_at_pos(&file, &mut probe.as_mut_slice()[..4096], 0) {
                    Ok(()) => return Ok((file, true)),
                    Err(e)
                        if matches!(
                            e.raw_os_error(),
                            Some(22 | 1 | 95) // EINVAL, EPERM, EOPNOTSUPP
                        ) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                        return Ok((file, false));
                    }
                    Err(_) => {}
                }
            }
        }
    }
    let _ = storage;
    let file = std::fs::OpenOptions::new().read(true).open(path)?;
    Ok((file, false))
}

/// Caller-owned `4 KiB`-aligned double-buffered flash-stream reader (`P-109`, `CR-05`).
///
/// Performs zero per-bundle heap allocations in the hot loop and overlaps positional
/// `read_at` of bundle `i+1` with compute on bundle `i`.
pub struct DoubleBufferedReader {
    slots: [AlignedBuffer; 2],
    alignment: usize,
    storage: StorageClass,
    direct_io: bool,
    active_slot: usize,
}

impl DoubleBufferedReader {
    #[cold]
    #[inline(never)]
    pub fn new(
        storage: StorageClass,
        page_size: usize,
        sector_size: usize,
        direct_io: bool,
    ) -> std::io::Result<Self> {
        let alignment = page_size.max(sector_size).max(4096).next_power_of_two();
        let cap = align_up(storage.recommended_read_chunk_bytes(), alignment);
        Ok(Self {
            slots: [
                AlignedBuffer::new_zeroed(cap, alignment)?,
                AlignedBuffer::new_zeroed(cap, alignment)?,
            ],
            alignment,
            storage,
            direct_io,
            active_slot: 0,
        })
    }

    pub fn slot_capacity(&self) -> usize {
        self.slots[0].len()
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Reads an exact bundle into the next pre-allocated slot without heap allocation.
    pub fn read_bundle_into<'a>(
        &'a mut self,
        file: &std::fs::File,
        offset: u64,
        payload_bytes: usize,
    ) -> std::io::Result<&'a [u8]> {
        let slot_idx = self.active_slot & 1;
        self.active_slot ^= 1;
        let file_len = file.metadata()?.len();
        let (prefix_pad, len) = read_bundle_into_slot(
            file,
            file_len,
            &mut self.slots[slot_idx],
            offset,
            payload_bytes,
            self.alignment,
            self.storage,
        )?;
        Ok(&self.slots[slot_idx].as_slice()[prefix_pad..prefix_pad + len])
    }

    /// Streams `requests = [(offset, payload_bytes)]` with overlapped lookahead read of
    /// `i+1` into the opposite `4 KiB`-aligned slot while `on_bundle` consumes slot `i`.
    pub fn stream_bundles<F>(
        &mut self,
        file: &std::fs::File,
        requests: &[(u64, usize)],
        mut on_bundle: F,
    ) -> std::io::Result<()>
    where
        F: FnMut(usize, &[u8]),
    {
        if requests.is_empty() {
            return Ok(());
        }
        let file_len = file.metadata()?.len();
        let [slot_a, slot_b] = &mut self.slots;
        let align = self.alignment;
        let storage = self.storage;

        let mut cur_meta = read_bundle_into_slot(
            file,
            file_len,
            slot_a,
            requests[0].0,
            requests[0].1,
            align,
            storage,
        )?;
        let mut cur_is_a = true;

        for i in 0..requests.len() {
            if i + 1 < requests.len() {
                let (next_off, next_len) = requests[i + 1];
                let (cur_slot, next_slot) = if cur_is_a {
                    (&*slot_a, &mut *slot_b)
                } else {
                    (&*slot_b, &mut *slot_a)
                };
                let (pref, len) = cur_meta;
                let next_res = std::thread::scope(|s| {
                    let reader = s.spawn(|| {
                        read_bundle_into_slot(
                            file, file_len, next_slot, next_off, next_len, align, storage,
                        )
                    });
                    on_bundle(i, &cur_slot.as_slice()[pref..pref + len]);
                    reader
                        .join()
                        .map_err(|_| std::io::Error::other("flash_stream reader panicked"))?
                })?;
                cur_meta = next_res;
                cur_is_a = !cur_is_a;
            } else {
                let cur_slot = if cur_is_a { &*slot_a } else { &*slot_b };
                let (pref, len) = cur_meta;
                on_bundle(i, &cur_slot.as_slice()[pref..pref + len]);
            }
        }
        Ok(())
    }
}

fn read_bundle_into_slot(
    file: &std::fs::File,
    file_len: u64,
    slot: &mut AlignedBuffer,
    offset: u64,
    payload_bytes: usize,
    alignment: usize,
    storage: StorageClass,
) -> std::io::Result<(usize, usize)> {
    use std::io::{Error, ErrorKind};

    let end = offset
        .checked_add(payload_bytes as u64)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "bundle offset + len overflow"))?;
    if end > file_len {
        return Err(Error::new(
            ErrorKind::UnexpectedEof,
            format!("bundle read [{offset}, {end}) exceeds file length {file_len}"),
        ));
    }
    if payload_bytes == 0 {
        return Ok((0, 0));
    }

    let align_u64 = alignment as u64;
    let bundle_off_u64 = (offset / align_u64) * align_u64;
    let prefix_pad = (offset - bundle_off_u64) as usize;
    let needed = prefix_pad
        .checked_add(payload_bytes)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "aligned read size overflow"))?;
    if needed > slot.len() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!(
                "bundle read ({needed} B) exceeds slot capacity ({} B)",
                slot.len()
            ),
        ));
    }
    let min_cluster = storage.recommended_read_chunk_bytes();
    let max_avail = usize::try_from(file_len - bundle_off_u64).unwrap_or(usize::MAX);
    let read_len = align_up(needed.max(min_cluster), alignment).min(slot.len());
    read_at_least_at_pos(
        file,
        &mut slot.as_mut_slice()[..read_len],
        bundle_off_u64,
        needed.min(max_avail),
    )?;
    Ok((prefix_pad, payload_bytes))
}

#[cfg(unix)]
fn read_at_least_at_pos(
    file: &std::fs::File,
    buf: &mut [u8],
    mut offset: u64,
    min_bytes: usize,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::unix::fs::FileExt;

    let mut filled = 0usize;
    while filled < buf.len() {
        match file.read_at(&mut buf[filled..], offset) {
            Ok(0) => {
                if filled >= min_bytes {
                    return Ok(());
                }
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF during aligned pread",
                ));
            }
            Ok(n) => {
                filled += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "read offset overflow"))?;
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_at_least_at_pos(
    file: &std::fs::File,
    buf: &mut [u8],
    offset: u64,
    min_bytes: usize,
) -> std::io::Result<()> {
    let target = min_bytes.min(buf.len());
    read_exact_at_pos(file, &mut buf[..target], offset)
}

#[cfg(unix)]
fn read_exact_at_pos(file: &std::fs::File, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::unix::fs::FileExt;

    let mut filled = 0usize;
    while filled < buf.len() {
        match file.read_at(&mut buf[filled..], offset) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF during aligned pread",
                ));
            }
            Ok(n) => {
                filled += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "read offset overflow"))?;
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at_pos(file: &std::fs::File, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    use std::os::windows::fs::FileExt;

    let mut filled = 0usize;
    while filled < buf.len() {
        match file.seek_read(&mut buf[filled..], offset) {
            Ok(0) => {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading neuron bundle",
                ));
            }
            Ok(n) => {
                filled += n;
                offset = offset
                    .checked_add(n as u64)
                    .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "read offset overflow"))?;
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at_pos(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};

    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flash_stream_ufs_emmc_alignment_and_fallback() {
        let (ufs_plan, warn) =
            plan_neuron_bundle_read(StorageClass::Ufs, 4096, 4096, 12_345, 300 * 1024, None);
        assert!(warn.is_none());
        assert_eq!(ufs_plan.strategy, IoStrategy::PosixPreadMadvise);
        assert_eq!(ufs_plan.bundle_offset % 4096, 0);
        assert_eq!(ufs_plan.aligned_read_len, 512 * 1024);

        let (fallback, warn2) = plan_neuron_bundle_read(
            StorageClass::Nvme,
            16384,
            512,
            32_768,
            100 * 1024,
            Some("EINVAL"),
        );
        assert!(warn2.is_some());
        assert_eq!(fallback.strategy, IoStrategy::PosixPreadMadvise);
        assert_eq!(fallback.aligned_read_len % 16384, 0);
    }

    #[test]
    fn test_read_neuron_bundle_exact_offsets_and_bounds() {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!(
            "oktin_flash_stream_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));

        let data: Vec<u8> = (0..(16 * 1024 + 137)).map(|i| (i % 251) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).expect("create temp file");
            f.write_all(&data).expect("write temp file");
            f.sync_all().expect("sync temp file");
        }

        let file = std::fs::File::open(&path).expect("open temp file");

        // Unaligned offset & length within file.
        let got = read_neuron_bundle(&file, 5000, 1234, StorageClass::Ufs, 4096, 512)
            .expect("unaligned read");
        assert_eq!(got, data[5000..6234]);

        // Aligned offset.
        let got_aligned = read_neuron_bundle(&file, 4096, 4096, StorageClass::Nvme, 4096, 4096)
            .expect("aligned read");
        assert_eq!(got_aligned, data[4096..8192]);

        // Tail read ending exactly at EOF.
        let tail_off = (data.len() - 77) as u64;
        let got_tail = read_neuron_bundle(&file, tail_off, 77, StorageClass::Ufs, 4096, 512)
            .expect("tail read");
        assert_eq!(got_tail, data[tail_off as usize..]);

        // Zero-length read at EOF.
        let got_empty =
            read_neuron_bundle(&file, data.len() as u64, 0, StorageClass::Ufs, 4096, 512)
                .expect("empty read at EOF");
        assert!(got_empty.is_empty());

        // Out-of-bounds read must return UnexpectedEof.
        let err = read_neuron_bundle(&file, data.len() as u64, 1, StorageClass::Ufs, 4096, 512)
            .expect_err("OOB read must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);

        let err2 = read_neuron_bundle(
            &file,
            (data.len() + 10) as u64,
            0,
            StorageClass::Ufs,
            4096,
            512,
        )
        .expect_err("offset past EOF must fail");
        assert_eq!(err2.kind(), std::io::ErrorKind::UnexpectedEof);

        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_double_buffered_aligned_reader_and_direct_fallback() {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!(
            "oktin_flash_dbuf_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));

        let data: Vec<u8> = (0..(20 * 1024 + 53)).map(|i| (i % 247) as u8).collect();
        {
            let mut f = std::fs::File::create(&path).expect("create temp file");
            f.write_all(&data).expect("write temp file");
            f.sync_all().expect("sync temp file");
        }

        // tmpfs typically rejects O_DIRECT with EINVAL and must fall back cleanly.
        let (file, direct_io) =
            open_direct_or_fallback(&path, StorageClass::Nvme).expect("open with fallback");
        let mut reader =
            DoubleBufferedReader::new(StorageClass::Nvme, 4096, 4096, direct_io).expect("reader");
        assert_eq!(reader.alignment(), 4096);
        assert_eq!(reader.slots[0].as_slice().as_ptr() as usize % 4096, 0);
        assert_eq!(reader.slots[1].as_slice().as_ptr() as usize % 4096, 0);

        let single = reader
            .read_bundle_into(&file, 1024, 3000)
            .expect("single zero-alloc read");
        assert_eq!(single, &data[1024..4024]);

        let reqs = [
            (0u64, 4096usize),
            (4096u64, 5120usize),
            (12_000u64, 2500usize),
        ];
        let mut seen = Vec::new();
        reader
            .stream_bundles(&file, &reqs, |idx, bytes| {
                seen.push((idx, bytes.to_vec()));
            })
            .expect("double buffered stream");
        assert_eq!(seen.len(), reqs.len());
        for (i, (off, len)) in reqs.iter().enumerate() {
            assert_eq!(seen[i].0, i);
            assert_eq!(
                seen[i].1.as_slice(),
                &data[*off as usize..*off as usize + *len]
            );
        }

        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
