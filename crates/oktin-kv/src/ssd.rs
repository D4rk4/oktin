//! Persistent, block-aligned prefix snapshots for explicitly enabled disk caching.
//!
//! The caller must put every model, profile, tenant/scope, and layout discriminator
//! in `namespace`. Tokens are hashed into filenames, not stored in the format.
//! Payloads are opaque and are not encrypted; use a private cache directory.
//! On Unix the private store is created with mode 0700 and files with mode 0600.
//! On Windows directory ACLs are inherited, so the caller must choose a directory
//! whose ACL restricts access to the intended account.
//!
//! All stores using the same directory share a quota. The last successful `open`
//! sets that quota for all instances. Eviction prefers least-recently-used
//! snapshots, using filesystem timestamps on a best-effort basis; a snapshot
//! may disappear at any time and a failed validation is always a miss.

pub use sha2;

use sha2::{Digest, Sha256};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

const STORE_DIR: &str = "oktin-ssd-v1";
const LOCK_FILE: &str = ".lock";
const MAGIC: &[u8; 8] = b"OKKVSSD1";
const VERSION: u16 = 1;
const FLAG_EXS1: u16 = 1 << 0;
const FLAG_AEAD: u16 = 1 << 1;
const KNOWN_FLAGS: u16 = FLAG_EXS1 | FLAG_AEAD;
const HEADER_PREFIX_LEN: usize = 108;
const HEADER_LEN: usize = HEADER_PREFIX_LEN + 32;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "ssd-aead")]
static NEXT_NONCE: AtomicU64 = AtomicU64::new(1);
type SnapshotEntry = (SystemTime, PathBuf, u64);

#[cfg(feature = "ssd-aead")]
pub mod aead {
    pub use crate::ssd_aead::*;
}

/// Handle for an in-flight asynchronous layer-wise SSD prefetch (`P-063`).
pub struct SsdPrefetchHandle {
    rx: std::sync::mpsc::Receiver<Option<(usize, Vec<u8>)>>,
}

impl SsdPrefetchHandle {
    /// Blocks until the prefetched snapshot is ready.
    pub fn wait(self) -> Option<(usize, Vec<u8>)> {
        self.rx.recv().ok().flatten()
    }

    /// Non-blocking poll for the prefetched snapshot.
    pub fn try_take(&self) -> Option<Option<(usize, Vec<u8>)>> {
        self.rx.try_recv().ok()
    }
}

#[cfg(target_os = "linux")]
fn advise_dontneed(file: &File) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file.as_raw_fd()` is a live open descriptor owned by `file`.
    // `POSIX_FADV_DONTNEED` is an advisory kernel hint that drops clean page-cache pages
    // to prevent double-buffering with Oktin's `Warm` RAM tier (`CR-01`).
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_dontneed(_file: &File) {}
pub struct SsdCache {
    warm: std::sync::Mutex<crate::warm::Warm>,
    dir: PathBuf,
    namespace: [u8; 32],
    block_size: usize,
    block_bytes: usize,
    #[cfg(feature = "ssd-aead")]
    aead_key: Option<crate::ssd_aead::PartitionKey>,
    _active_lease: Option<SsdActiveLease>,
}

impl SsdCache {
    /// Fixed on-disk overhead per snapshot, for quota and admission accounting.
    pub const HEADER_BYTES: u64 = HEADER_LEN as u64;

    /// Opens a private store under `dir` and applies `quota_bytes` globally.
    ///
    /// A namespace must be nonempty and must include all identifiers needed to
    /// make the opaque payload safe to reuse. Both block dimensions and the
    /// quota must be nonzero. Opening also removes abandoned temporary files.
    pub fn open(
        dir: &Path,
        namespace: &[u8],
        block_size: usize,
        block_bytes: usize,
        quota_bytes: u64,
    ) -> io::Result<Self> {
        validate_options(namespace, block_size, block_bytes, quota_bytes)?;
        // The user-selected parent can be an existing shared cache directory;
        // the actual store below it must be private.
        fs::create_dir_all(dir)?;
        let store_dir = dir.join(STORE_DIR);
        private_dir(&store_dir)?;
        let mut hasher = Sha256::new();
        hasher.update(b"oktin-ssd-namespace-v1\0");
        hasher.update(namespace);
        let _ = reap_stale_pending_files(&store_dir);
        let active_lease = SsdActiveLease::acquire(&store_dir).ok();
        let cache = Self {
            warm: Default::default(),
            dir: store_dir,
            namespace: hasher.finalize().into(),
            block_size,
            block_bytes,
            #[cfg(feature = "ssd-aead")]
            aead_key: None,
            _active_lease: active_lease,
        };
        cache.initialize(quota_bytes)?;
        Ok(cache)
    }

    fn warm(&self) -> std::sync::MutexGuard<'_, crate::warm::Warm> {
        self.warm.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_ram_budget(&mut self, bytes: usize) {
        self.trim_ram();
        self.warm().budget = bytes;
    }

    pub fn ram_bytes(&self) -> usize {
        self.warm().used
    }

    pub fn trim_ram(&self) -> usize {
        let mut warm = self.warm();
        let budget = warm.budget;
        let freed = std::mem::take(&mut *warm).used;
        warm.budget = budget;
        freed
    }

    /// Installs a per-partition RFC 8439 ChaCha20-Poly1305 key (`--features ssd-aead`).
    #[cfg(feature = "ssd-aead")]
    pub fn set_aead_key(&mut self, key: crate::ssd_aead::PartitionKey) {
        self.aead_key = Some(key);
    }

    /// Cryptographically shreds the active partition key in `O(1)` and clears `Warm` RAM.
    #[cfg(feature = "ssd-aead")]
    pub fn shred_aead_key(&mut self) {
        if let Some(ref mut key) = self.aead_key {
            key.shred();
        }
        self.trim_ram();
    }

    fn initialize(&self, quota: u64) -> io::Result<()> {
        let mut lock = self.lock()?;
        self.clean_temps()?;
        self.evict_to(quota)?;
        write_quota(&mut lock, quota)
    }

    /// Spawns a background prefetch for `tokens` so layer `l+1` disk I/O overlaps with layer `l`
    /// compute (`P-063`). Returns a handle whose `wait()` yields the longest valid prefix.
    pub fn prefetch_async(self: &std::sync::Arc<Self>, tokens: Vec<u32>) -> SsdPrefetchHandle {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let cache = std::sync::Arc::clone(self);
        std::thread::spawn(move || {
            let _ = tx.send(cache.load(&tokens));
        });
        SsdPrefetchHandle { rx }
    }

    /// Loads the longest valid saved block-aligned prefix of `tokens`.
    ///
    /// Files are looked up directly by streaming SHA-256 prefix keys; no
    /// directory scan is performed for each block. Malformed files are misses.
    pub fn load(&self, tokens: &[u32]) -> Option<(usize, Vec<u8>)> {
        let mut lock = self.lock().ok()?;
        let quota = read_quota(&mut lock).ok()?;
        let available = quota.checked_sub(HEADER_LEN as u64)?;
        let max_blocks = usize::try_from(available / self.block_bytes as u64)
            .unwrap_or(usize::MAX)
            .min(tokens.len() / self.block_size);
        let keys = self.prefix_keys(tokens, max_blocks)?;
        let mut attempted = vec![false; max_blocks];
        for n in (1..=max_blocks).rev() {
            if !attempted[n - 1]
                && let Some(data) = self.chain(&keys[..n], &mut attempted, quota)
            {
                return Some((n * self.block_size, data));
            }
        }
        None
    }

    // A segment is keyed by the full prefix, including all ancestors.
    // Checked payload length determines its only possible predecessor.
    // Failed segments are never retried during the same locked lookup.
    fn chain(&self, keys: &[[u8; 32]], attempted: &mut [bool], quota: u64) -> Option<Vec<u8>> {
        let mut n = keys.len();
        let mut result = Vec::new();
        while n > 0 {
            if std::mem::replace(&mut attempted[n - 1], true) {
                return None;
            }
            let part = self.segment(&keys[n - 1], n * self.block_size, quota)?;
            let end = n.checked_mul(self.block_bytes)?;
            if part.len() == end && result.is_empty() {
                return Some(part);
            }
            if result.is_empty() {
                result.try_reserve_exact(end).ok()?;
                result.resize(end, 0);
            }
            let start = end.checked_sub(part.len())?;
            result[start..end].copy_from_slice(&part);
            n = start / self.block_bytes;
        }
        Some(result)
    }

    fn segment(&self, key: &[u8; 32], count: usize, quota: u64) -> Option<Vec<u8>> {
        if let Some(data) = self.warm().get(key) {
            return Some(data);
        }
        let data = self.read_snapshot(key, count, quota)?;
        self.warm().remember(*key, &data);
        Some(data)
    }

    /// Saves one complete snapshot. Tokens and payload must represent exactly
    /// the same nonempty, block-aligned prefix.
    pub fn save(&self, tokens: &[u32], payload: &[u8]) -> io::Result<()> {
        self.append(tokens, 0, payload)
    }

    /// Saves a snapshot with explicit rotation metadata (`CR-09`).
    /// Propagates `is_rotated` into [`prepare_ssd_payload`] so orthogonally rotated
    /// `TurboQuant` payloads bypass `EXS1` exponent-byte-split RLE, while non-rotated
    /// compressible payloads are written as `EXS1` on disk and decompressed on load.
    pub fn save_with_rotation(
        &self,
        tokens: &[u32],
        payload: &[u8],
        is_rotated: bool,
    ) -> io::Result<()> {
        let (prepared, compressed) = prepare_ssd_payload(payload, is_rotated);
        let flags = if compressed { FLAG_EXS1 } else { 0 };
        self.append_with_disk_bytes(tokens, 0, payload, &prepared, flags)
    }

    /// Store the newly computed blocks after an existing aligned prefix.
    /// A missing or evicted ancestor invalidates only the dependent suffix.
    pub fn append(&self, tokens: &[u32], start: usize, payload: &[u8]) -> io::Result<()> {
        self.append_with_disk_bytes(tokens, start, payload, payload, 0)
    }

    fn append_with_disk_bytes(
        &self,
        tokens: &[u32],
        start: usize,
        raw_payload: &[u8],
        disk_payload: &[u8],
        base_flags: u16,
    ) -> io::Result<()> {
        if start >= tokens.len() || !start.is_multiple_of(self.block_size) {
            return Err(invalid_input("invalid incremental prefix boundary"));
        }
        let _ = self.snapshot_size(&tokens[start..], raw_payload.len())?;
        let key = self.prefix_key(tokens);
        #[cfg(feature = "ssd-aead")]
        let (final_bytes, flags) = if let Some(ref aead_key) = self.aead_key {
            let nonce = next_aead_nonce(&key);
            let aad = self.header_with_flags(
                &key,
                tokens.len(),
                disk_payload.len() + crate::ssd_aead::NONCE_LEN + crate::ssd_aead::TAG_LEN,
                base_flags | FLAG_AEAD,
            );
            let env = crate::ssd_aead::encrypt_envelope(aead_key, &nonce, &aad, disk_payload)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::PermissionDenied, "ssd-aead key shredded")
                })?;
            (env, base_flags | FLAG_AEAD)
        } else {
            (disk_payload.to_vec(), base_flags)
        };
        #[cfg(not(feature = "ssd-aead"))]
        let (final_bytes, flags) = (disk_payload.to_vec(), base_flags);

        let disk_len =
            u64::try_from(final_bytes.len()).map_err(|_| invalid_input("payload too large"))?;
        let total = (HEADER_LEN as u64)
            .checked_add(disk_len)
            .ok_or_else(|| invalid_input("snapshot size overflow"))?;
        let mut lock = self.lock()?;
        let quota = read_quota(&mut lock)?;
        if total > quota {
            return Err(invalid_input("snapshot exceeds the shared quota"));
        }
        self.clean_temps()?;
        self.evict_to(quota - total)?;
        self.persist_snapshot(&key, tokens.len(), &final_bytes, flags)?;
        self.warm().remember(key, raw_payload);
        Ok(())
    }

    fn snapshot_size(&self, tokens: &[u32], payload_len: usize) -> io::Result<u64> {
        if tokens.is_empty() || !tokens.len().is_multiple_of(self.block_size) {
            return Err(invalid_input(
                "tokens must contain complete nonempty blocks",
            ));
        }
        let expected = (tokens.len() / self.block_size)
            .checked_mul(self.block_bytes)
            .ok_or_else(|| invalid_input("payload size overflow"))?;
        if payload_len != expected {
            return Err(invalid_input("payload does not match token blocks"));
        }
        let payload_len =
            u64::try_from(payload_len).map_err(|_| invalid_input("payload too large"))?;
        (HEADER_LEN as u64)
            .checked_add(payload_len)
            .ok_or_else(|| invalid_input("snapshot size overflow"))
    }

    fn persist_snapshot(
        &self,
        key: &[u8; 32],
        count: usize,
        payload: &[u8],
        flags: u16,
    ) -> io::Result<()> {
        let (temp_path, mut file) = self.temp_file()?;
        let result = (|| {
            let header = self.header_with_flags(key, count, payload.len(), flags);
            let mut checksum = Sha256::new();
            checksum.update(header);
            checksum.update(payload);
            file.write_all(&header)?;
            file.write_all(&checksum.finalize())?;
            file.write_all(payload)?;
            file.sync_all()?;
            advise_dontneed(&file);
            drop(file);
            fs::rename(&temp_path, self.snapshot_path(key))?;
            sync_directory(&self.dir)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp_path);
        }
        result
    }

    fn prefix_key(&self, tokens: &[u32]) -> [u8; 32] {
        let mut hasher = self.prefix_hasher();
        for token in tokens {
            hasher.update(token.to_le_bytes());
        }
        hasher.finalize().into()
    }

    fn prefix_keys(&self, tokens: &[u32], max_blocks: usize) -> Option<Vec<[u8; 32]>> {
        let mut keys = Vec::new();
        keys.try_reserve_exact(max_blocks).ok()?;
        let mut hasher = self.prefix_hasher();
        for chunk in tokens.chunks_exact(self.block_size).take(max_blocks) {
            for token in chunk {
                hasher.update(token.to_le_bytes());
            }
            keys.push(hasher.clone().finalize().into());
        }
        Some(keys)
    }

    fn prefix_hasher(&self) -> Sha256 {
        let mut hasher = Sha256::new();
        hasher.update(b"oktin-ssd-prefix-v1\0");
        hasher.update(self.namespace);
        hasher.update((self.block_size as u64).to_le_bytes());
        hasher.update((self.block_bytes as u64).to_le_bytes());
        hasher
    }

    fn header_with_flags(
        &self,
        key: &[u8; 32],
        count: usize,
        payload_len: usize,
        flags: u16,
    ) -> [u8; HEADER_PREFIX_LEN] {
        let mut header = [0; HEADER_PREFIX_LEN];
        header[0..8].copy_from_slice(MAGIC);
        header[8..10].copy_from_slice(&VERSION.to_le_bytes());
        header[10..12].copy_from_slice(&flags.to_le_bytes());
        header[12..44].copy_from_slice(&self.namespace);
        header[44..76].copy_from_slice(key);
        header[76..84].copy_from_slice(&(self.block_size as u64).to_le_bytes());
        header[84..92].copy_from_slice(&(self.block_bytes as u64).to_le_bytes());
        header[92..100].copy_from_slice(&(count as u64).to_le_bytes());
        header[100..108].copy_from_slice(&(payload_len as u64).to_le_bytes());
        header
    }

    fn read_snapshot(&self, key: &[u8; 32], count: usize, quota: u64) -> Option<Vec<u8>> {
        let total = fs::symlink_metadata(self.snapshot_path(key)).ok()?.len();
        let disk_len = usize::try_from(total.checked_sub(HEADER_LEN as u64)?).ok()?;
        if total > quota || disk_len == 0 {
            return None;
        }
        let mut file = self.open_snapshot(key, total)?;
        let raw = self.read_payload(&mut file, key, count, disk_len)?;
        if raw.is_empty()
            || !raw.len().is_multiple_of(self.block_bytes)
            || raw.len() / self.block_bytes > count / self.block_size
        {
            return None;
        }
        Some(raw)
    }

    fn open_snapshot(&self, key: &[u8; 32], total: u64) -> Option<File> {
        let path = self.snapshot_path(key);
        let metadata = fs::symlink_metadata(&path).ok()?;
        if !metadata.file_type().is_file() || metadata.len() != total {
            return None;
        }
        let mut options = OpenOptions::new();
        options.read(true);
        // SetFileTime requires a handle with FILE_WRITE_ATTRIBUTES on Windows.
        #[cfg(windows)]
        options.write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW);
        }
        options.open(path).ok()
    }

    fn read_payload(
        &self,
        file: &mut File,
        key: &[u8; 32],
        count: usize,
        disk_len: usize,
    ) -> Option<Vec<u8>> {
        let mut header = [0; HEADER_LEN];
        file.read_exact(&mut header).ok()?;
        let flags = u16::from_le_bytes(header[10..12].try_into().ok()?);
        if flags & !KNOWN_FLAGS != 0 {
            return None;
        }
        if header[..HEADER_PREFIX_LEN] != self.header_with_flags(key, count, disk_len, flags) {
            return None;
        }
        let mut payload = Vec::new();
        payload.try_reserve_exact(disk_len).ok()?;
        payload.resize(disk_len, 0);
        file.read_exact(&mut payload).ok()?;
        let mut checksum = Sha256::new();
        checksum.update(&header[..HEADER_PREFIX_LEN]);
        checksum.update(&payload);
        if checksum.finalize().as_slice() != &header[HEADER_PREFIX_LEN..] {
            return None;
        }
        let inner = if flags & FLAG_AEAD != 0 {
            #[cfg(feature = "ssd-aead")]
            {
                let aead_key = self.aead_key.as_ref()?;
                crate::ssd_aead::decrypt_envelope(aead_key, &header[..HEADER_PREFIX_LEN], &payload)?
            }
            #[cfg(not(feature = "ssd-aead"))]
            {
                return None;
            }
        } else {
            payload
        };
        let raw = if flags & FLAG_EXS1 != 0 {
            decompress_exponent_split(&inner)?
        } else {
            inner
        };
        // Timestamp updates can fail on read-only filesystems or restrictive ACLs.
        // Cache correctness never depends on the quality of the eviction order.
        let _ = file.set_modified(SystemTime::now());
        advise_dontneed(file);
        Some(raw)
    }

    fn snapshot_path(&self, key: &[u8; 32]) -> PathBuf {
        let mut name = String::with_capacity(67);
        for byte in key {
            use std::fmt::Write as _;
            let _ = write!(name, "{byte:02x}");
        }
        name.push_str(".kv");
        self.dir.join(name)
    }

    fn lock(&self) -> io::Result<File> {
        let file = private_file(&self.dir.join(LOCK_FILE), false)?;
        file.lock()?;
        Ok(file)
    }

    fn temp_file(&self) -> io::Result<(PathBuf, File)> {
        loop {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = self
                .dir
                .join(format!("temp-{}-{id}.kv.tmp", std::process::id()));
            match private_file(&path, true) {
                Ok(file) => return Ok((path, file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn clean_temps(&self) -> io::Result<()> {
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("temp-") && name.ends_with(".kv.tmp") {
                match fs::remove_file(entry.path()) {
                    Ok(()) => (),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    fn evict_to(&self, target: u64) -> io::Result<()> {
        let (mut entries, mut total) = self.snapshot_entries()?;
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, path, size) in entries {
            if total <= target {
                break;
            }
            fs::remove_file(path)?;
            total = total.saturating_sub(size);
        }
        Ok(())
    }

    fn snapshot_entries(&self) -> io::Result<(Vec<SnapshotEntry>, u64)> {
        let mut entries = Vec::new();
        let mut total = 0u64;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if !entry.file_name().to_string_lossy().ends_with(".kv") {
                continue;
            }
            let metadata = fs::symlink_metadata(entry.path())?;
            if !metadata.file_type().is_file() {
                continue;
            }
            total = total.saturating_add(metadata.len());
            entries.push((
                metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                entry.path(),
                metadata.len(),
            ));
        }
        Ok((entries, total))
    }
}

#[cfg(feature = "ssd-aead")]
fn next_aead_nonce(key: &[u8; 32]) -> [u8; crate::ssd_aead::NONCE_LEN] {
    let seq = NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut h = Sha256::new();
    h.update(b"oktin-ssd-aead-nonce-v1\0");
    h.update(key);
    h.update(std::process::id().to_le_bytes());
    h.update(seq.to_le_bytes());
    h.update(nanos.to_le_bytes());
    let digest = h.finalize();
    let mut nonce = [0u8; crate::ssd_aead::NONCE_LEN];
    nonce.copy_from_slice(&digest[..crate::ssd_aead::NONCE_LEN]);
    nonce
}

fn validate_options(
    namespace: &[u8],
    block_size: usize,
    block_bytes: usize,
    quota: u64,
) -> io::Result<()> {
    if namespace.is_empty() || block_size == 0 || block_bytes == 0 || quota == 0 {
        return Err(invalid_input(
            "empty namespace or zero cache dimension/quota",
        ));
    }
    let _ = u64::try_from(block_size).map_err(|_| invalid_input("block size too large"))?;
    let _ = u64::try_from(block_bytes).map_err(|_| invalid_input("block bytes too large"))?;
    Ok(())
}

fn invalid_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn private_dir(path: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_dir() {
        return Err(invalid_input(
            "cache path must be a directory, not a symlink",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache directory must be private",
            ));
        }
    }
    Ok(())
}

fn private_file(path: &Path, create_new: bool) -> io::Result<File> {
    reject_nonfile(path)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    if create_new {
        options.create_new(true);
    } else {
        options.create(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(path)?;
    validate_private_file(&file)?;
    Ok(file)
}

fn reject_nonfile(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.file_type().is_file() => {
            Err(invalid_input("cache file must be a regular file"))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn validate_private_file(file: &File) -> io::Result<()> {
    let metadata = file.metadata()?;
    if !metadata.file_type().is_file() {
        return Err(invalid_input("cache file must be a regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cache file must be private",
            ));
        }
    }
    Ok(())
}

fn write_quota(file: &mut File, quota: u64) -> io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    file.set_len(0)?;
    file.write_all(MAGIC)?;
    file.write_all(&quota.to_le_bytes())?;
    file.sync_all()
}

fn read_quota(file: &mut File) -> io::Result<u64> {
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = [0; 16];
    file.read_exact(&mut bytes)?;
    if &bytes[..8] != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid cache quota record",
        ));
    }
    let quota = u64::from_le_bytes(bytes[8..].try_into().expect("fixed quota slice"));
    if quota == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid cache quota",
        ));
    }
    Ok(quota)
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Compatibility signature mixed into `OKKVSSD1` v2 namespace keys (TDP-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheCompatSignature {
    pub model_fingerprint: u64,
    pub quant_recipe_version: u16,
    pub kv_mode: u8,
    pub rope_cfg_hash: u64,
    pub block_size: u32,
}

impl CacheCompatSignature {
    pub fn to_namespace_salt(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"oktin:kvssd:sig:v2");
        h.update(self.model_fingerprint.to_le_bytes());
        h.update(self.quant_recipe_version.to_le_bytes());
        h.update([self.kv_mode]);
        h.update(self.rope_cfg_hash.to_le_bytes());
        h.update(self.block_size.to_le_bytes());
        h.finalize().into()
    }
}

/// Crash-releasing OS advisory lease (`.active-<pid>`) backed by `flock` on Unix.
pub struct SsdActiveLease {
    _file: File,
    path: PathBuf,
}

impl SsdActiveLease {
    pub fn acquire(dir: &Path) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let path = dir.join(format!(".active-{}", std::process::id()));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(Self { _file: file, path })
    }
}

impl Drop for SsdActiveLease {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Removes orphaned `.pending-*` temporary files left behind by crashed processes.
pub fn reap_stale_pending_files(dir: &Path) -> io::Result<usize> {
    let mut reaped = 0usize;
    if !dir.exists() {
        return Ok(0);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with(".pending-") && fs::remove_file(entry.path()).is_ok()
        {
            reaped += 1;
        }
    }
    Ok(reaped)
}

const EXP_SPLIT_MAGIC: &[u8; 4] = b"EXS1";

fn rle_encode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    let mut i = 0usize;
    while i < src.len() {
        let b = src[i];
        let mut run = 1u8;
        while (run as usize) < 255 && i + (run as usize) < src.len() && src[i + run as usize] == b {
            run += 1;
        }
        out.push(run);
        out.push(b);
        i += run as usize;
    }
    out
}

fn rle_decode(src: &[u8], expected_len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(expected_len);
    for pair in src.as_chunks::<2>().0 {
        let run = pair[0] as usize;
        if out.len().saturating_add(run) > expected_len {
            return None;
        }
        out.resize(out.len() + run, pair[1]);
    }
    if src.len() % 2 != 0 || out.len() != expected_len {
        return None;
    }
    Some(out)
}

/// Pure-Rust exponent-byte-split compression for 16-bit BF16/F16 KV payloads.
/// Returns `None` if raw storage is already cheaper (ratio `>= 0.92`).
pub fn compress_exponent_split(raw: &[u8]) -> Option<Vec<u8>> {
    compress_exponent_split_checked(raw, false)
}

/// Prepares an SSD KV payload respecting `CR-09`: attempts `EXS1` compression only when
/// `is_rotated` is `false`. Returns `(bytes, was_compressed)`.
pub fn prepare_ssd_payload(raw: &[u8], is_rotated: bool) -> (Vec<u8>, bool) {
    if let Some(compressed) = compress_exponent_split_checked(raw, is_rotated) {
        (compressed, true)
    } else {
        (raw.to_vec(), false)
    }
}

/// Guarded `EXS1` exponent-byte-split compression (`CR-09`).
/// Unconditionally returns `None` when `is_rotated` is `true` because orthogonally rotated
/// `TurboQuant` payloads have near-uniform high-entropy exponent bytes that defeat RLE.
pub fn compress_exponent_split_checked(raw: &[u8], is_rotated: bool) -> Option<Vec<u8>> {
    if is_rotated || raw.len() < 64 || !raw.len().is_multiple_of(2) {
        return None;
    }
    let pairs = raw.len() / 2;
    let mut hi = Vec::with_capacity(pairs);
    let mut lo = Vec::with_capacity(pairs);
    for c in raw.as_chunks::<2>().0 {
        lo.push(c[0]);
        hi.push(c[1]);
    }
    let hi_rle = rle_encode(&hi);
    let total = 4 + 4 + 4 + hi_rle.len() + lo.len();
    if (total as f64) >= (raw.len() as f64) * 0.92 {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(EXP_SPLIT_MAGIC);
    out.extend_from_slice(&(pairs as u32).to_le_bytes());
    out.extend_from_slice(&(hi_rle.len() as u32).to_le_bytes());
    out.extend_from_slice(&hi_rle);
    out.extend_from_slice(&lo);
    Some(out)
}

/// Decompresses an `EXS1` exponent-byte-split payload, failing closed on corruption.
pub fn decompress_exponent_split(blob: &[u8]) -> Option<Vec<u8>> {
    if blob.len() < 12 || &blob[..4] != EXP_SPLIT_MAGIC {
        return None;
    }
    let pairs = u32::from_le_bytes(blob[4..8].try_into().ok()?) as usize;
    let hi_len = u32::from_le_bytes(blob[8..12].try_into().ok()?) as usize;
    if blob.len() != 12usize.checked_add(hi_len)?.checked_add(pairs)? {
        return None;
    }
    let hi = rle_decode(&blob[12..12 + hi_len], pairs)?;
    let lo = &blob[12 + hi_len..];
    let mut raw = Vec::with_capacity(pairs * 2);
    for i in 0..pairs {
        raw.push(lo[i]);
        raw.push(hi[i]);
    }
    Some(raw)
}

#[cfg(test)]
mod v2_tests {
    use super::*;

    #[test]
    fn compat_signature_and_exponent_split_roundtrip() {
        let s1 = CacheCompatSignature {
            model_fingerprint: 1,
            quant_recipe_version: 2,
            kv_mode: 0,
            rope_cfg_hash: 42,
            block_size: 16,
        };
        let mut s2 = s1;
        s2.kv_mode = 1;
        assert_ne!(s1.to_namespace_salt(), s2.to_namespace_salt());

        // BF16-like tensor with constant high exponent byte compresses well.
        let mut raw = Vec::with_capacity(2048);
        for i in 0..1024u16 {
            raw.push((i & 0xFF) as u8);
            raw.push(0x3F);
        }
        let comp = compress_exponent_split(&raw).expect("should compress");
        assert!(comp.len() < raw.len());
        assert_eq!(decompress_exponent_split(&comp), Some(raw));
        // CR-09: rotated TurboQuant buffers must never be fed into EXS1 RLE.
        let rotated_skip = vec![0x3Fu8; 2048];
        assert_eq!(compress_exponent_split_checked(&rotated_skip, true), None);
        let (_, compressed_rot) = prepare_ssd_payload(&rotated_skip, true);
        assert!(!compressed_rot);
        let (_, compressed_raw) = prepare_ssd_payload(&rotated_skip, false);
        assert!(compressed_raw);
        let mut bad = comp;
        bad[0] ^= 0x01;
        assert_eq!(decompress_exponent_split(&bad), None);
    }

    #[test]
    fn active_lease_and_pending_reaper_work() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_ssd_lease_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let lease = SsdActiveLease::acquire(&dir).unwrap();
        fs::write(dir.join(".pending-123"), b"stale").unwrap();
        assert_eq!(reap_stale_pending_files(&dir).unwrap(), 1);
        drop(lease);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_prefetch_overlaps_and_loads_saved_snapshot() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_ssd_prefetch_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cache =
            std::sync::Arc::new(SsdCache::open(&dir, b"scope-prefetch-test", 4, 16, 4096).unwrap());
        let tokens = vec![10u32, 20, 30, 40];
        let payload = vec![0xABu8; 16];
        cache.save(&tokens, &payload).unwrap();
        let handle = cache.prefetch_async(tokens);
        assert_eq!(handle.wait(), Some((4, payload)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_with_rotation_writes_exs1_on_disk_and_bypasses_rotated() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_ssd_exs1_wire_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut raw = Vec::with_capacity(2048);
        for i in 0..1024u16 {
            raw.push((i & 0xFF) as u8);
            raw.push(0x3F);
        }
        let cache = SsdCache::open(&dir, b"scope-exs1-wire", 4, 2048, 65536).unwrap();
        let tokens_unrot = vec![1u32, 2, 3, 4];
        let tokens_rot = vec![5u32, 6, 7, 8];
        cache
            .save_with_rotation(&tokens_unrot, &raw, false)
            .unwrap();
        cache.save_with_rotation(&tokens_rot, &raw, true).unwrap();

        let key_unrot = cache.prefix_key(&tokens_unrot);
        let key_rot = cache.prefix_key(&tokens_rot);
        let size_unrot = fs::metadata(cache.snapshot_path(&key_unrot)).unwrap().len();
        let size_rot = fs::metadata(cache.snapshot_path(&key_rot)).unwrap().len();
        assert!(
            size_unrot < size_rot,
            "expected EXS1 compressed snapshot ({size_unrot}) < raw rotated ({size_rot})"
        );
        assert_eq!(size_rot, HEADER_LEN as u64 + raw.len() as u64);

        // Fresh load bypasses warm RAM and decompresses EXS1 back to exact bytes.
        cache.trim_ram();
        assert_eq!(cache.load(&tokens_unrot), Some((4, raw.clone())));
        assert_eq!(cache.load(&tokens_rot), Some((4, raw)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "ssd-aead")]
    #[test]
    fn ssd_cache_aead_encrypts_on_disk_and_crypto_shreds() {
        let dir = std::env::temp_dir().join(format!(
            "oktin_ssd_aead_wire_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut cache = SsdCache::open(&dir, b"scope-aead-wire", 4, 2048, 65536).unwrap();
        cache.set_aead_key(crate::ssd_aead::PartitionKey::from_bytes([0x5Au8; 32]));
        let tokens = vec![9u32, 8, 7, 6];
        let mut raw = Vec::with_capacity(2048);
        for i in 0..1024u16 {
            raw.push((i & 0xFF) as u8);
            raw.push(0x3F);
        }
        cache.save_with_rotation(&tokens, &raw, false).unwrap();

        let key = cache.prefix_key(&tokens);
        let on_disk = fs::read(cache.snapshot_path(&key)).unwrap();
        assert!(!on_disk.windows(raw.len()).any(|w| w == raw.as_slice()));

        cache.trim_ram();
        assert_eq!(cache.load(&tokens), Some((4, raw)));

        // O(1) crypto-shred renders the on-disk snapshot permanently unreadable.
        cache.shred_aead_key();
        assert_eq!(cache.load(&tokens), None);
        let _ = fs::remove_dir_all(&dir);
    }
}
