//! Pure-Rust chained block-hash prefix cache with ZDR zeroization guarantees.
//!
//! Maps chains of fixed-size token blocks `(prefix_hash, session_key, boot_nonce, token_ids)`
//! to physical KV block IDs. When disabled (e.g., `ZdrMode::Strict`), all lookups return empty
//! matches immediately, registrations are no-ops, and transitioning `true -> false` immediately
//! purges and zeroizes all cached token buffers.

use std::collections::HashMap;
use std::sync::atomic::{Ordering, compiler_fence};

const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01b3;
const DOMAIN_TAG: &[u8] = b"oktin:kv:block_hash:v1";
const STATIC_SYSTEM_DOMAIN_TAG: &[u8] = b"oktin:kv:static_system:v1";
const EPHEMERAL_REQ_DOMAIN_TAG: &[u8] = b"oktin:kv:ephemeral_req:v1";
/// Hard cap on static system prompt blocks to prevent unbounded memory growth.
pub const MAX_STATIC_SYSTEM_BLOCKS: usize = 256;
/// Hard cap on concurrent request-local ephemeral blocks to prevent unbounded memory growth.
pub const MAX_EPHEMERAL_BLOCKS: usize = 1024;

/// ZDR isolation tier for cached KV prefix blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixCacheScope {
    /// Immutable server-configured system prompt (zero user data; safe in `ZdrMode::Strict`).
    StaticSystemPrompt,
    /// Request-local pages shared across parallel branches within a single request and
    /// deterministically zeroized on request teardown (safe in `ZdrMode::Strict`).
    RequestLocalEphemeral,
    /// Cross-request session prefix reuse (strictly gated on `ZdrMode::Standard && allow_prefix_cache`).
    StandardCrossRequest,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn fnv1a_update_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME_64);
    }
    hash
}

#[inline]
fn zeroize_u32_slice(slice: &mut [u32]) {
    for val in slice.iter_mut() {
        // SAFETY: `val` is a valid, aligned mutable reference to `u32`.
        unsafe { std::ptr::write_volatile(val, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Computes a domain-separated chained 64-bit hash for a token block using FNV-1a and
/// SplitMix64 mixing.
///
/// The chain incorporates `prefix_hash` (distinguishing `None` from `Some(0)`),
/// `session_key`, `boot_nonce`, the block length, and every token ID in order.
pub fn compute_chained_block_hash(
    prefix_hash: Option<u64>,
    session_key: u64,
    boot_nonce: u64,
    token_ids: &[u32],
) -> u64 {
    let mut h = fnv1a_update_bytes(FNV_OFFSET_BASIS_64, DOMAIN_TAG);
    match prefix_hash {
        Some(prev) => {
            h = fnv1a_update_bytes(h, &[1]);
            h = fnv1a_update_bytes(h, &splitmix64(prev).to_le_bytes());
        }
        None => {
            h = fnv1a_update_bytes(h, &[0]);
        }
    }
    h = fnv1a_update_bytes(h, &session_key.to_le_bytes());
    h = fnv1a_update_bytes(h, &boot_nonce.to_le_bytes());
    h = fnv1a_update_bytes(h, &(token_ids.len() as u64).to_le_bytes());
    for (idx, &tok) in token_ids.iter().enumerate() {
        let mixed = splitmix64((tok as u64) ^ ((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        h = fnv1a_update_bytes(h, &mixed.to_le_bytes());
    }
    splitmix64(h)
}

/// Computes a scope-separated chained 64-bit hash for a token block under `scope`.
/// Dedicated domain tags guarantee static system prompts, request-local ephemeral blocks,
/// and cross-request session blocks can never alias or collide.
pub fn compute_scoped_block_hash(
    scope: PrefixCacheScope,
    prefix_hash: Option<u64>,
    scope_key: u64,
    boot_nonce: u64,
    token_ids: &[u32],
) -> u64 {
    let tag = match scope {
        PrefixCacheScope::StaticSystemPrompt => STATIC_SYSTEM_DOMAIN_TAG,
        PrefixCacheScope::RequestLocalEphemeral => EPHEMERAL_REQ_DOMAIN_TAG,
        PrefixCacheScope::StandardCrossRequest => DOMAIN_TAG,
    };
    let mut h = fnv1a_update_bytes(FNV_OFFSET_BASIS_64, tag);
    match prefix_hash {
        Some(prev) => {
            h = fnv1a_update_bytes(h, &[1]);
            h = fnv1a_update_bytes(h, &splitmix64(prev).to_le_bytes());
        }
        None => {
            h = fnv1a_update_bytes(h, &[0]);
        }
    }
    h = fnv1a_update_bytes(h, &scope_key.to_le_bytes());
    h = fnv1a_update_bytes(h, &boot_nonce.to_le_bytes());
    h = fnv1a_update_bytes(h, &(token_ids.len() as u64).to_le_bytes());
    for (idx, &tok) in token_ids.iter().enumerate() {
        let mixed = splitmix64((tok as u64) ^ ((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        h = fnv1a_update_bytes(h, &mixed.to_le_bytes());
    }
    splitmix64(h)
}

/// Result of a chained block-prefix cache lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockPrefixMatch {
    /// Number of consecutive full blocks matched from the start of the prompt.
    pub matched_blocks: usize,
    /// Physical KV block IDs for each matched block in prefix order.
    pub block_ids: Vec<usize>,
    /// Chained hash of the last matched block, or `None` if zero blocks matched.
    pub terminal_hash: Option<u64>,
}

/// Runtime accounting snapshot for [`BlockPrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockPrefixStats {
    pub enabled: bool,
    pub cached_blocks: usize,
    pub hits: u64,
    pub misses: u64,
    pub collisions_rejected: u64,
    pub evictions: u64,
    pub zeroized_entries: u64,
}

#[derive(Debug)]
struct BlockPrefixEntry {
    session_key: u64,
    block_id: usize,
    token_ids: Vec<u32>,
    last_access: u64,
}

/// Session-isolated, boot-nonce-scoped chained block-hash prefix cache with LRU eviction
/// and volatile zeroization of cached token slices on removal or purge.
pub struct BlockPrefixCache {
    block_size: usize,
    max_blocks: usize,
    enabled: bool,
    boot_nonce: u64,
    entries: HashMap<u64, BlockPrefixEntry>,
    static_system_entries: HashMap<u64, BlockPrefixEntry>,
    ephemeral_entries: HashMap<u64, BlockPrefixEntry>,
    clock: u64,
    hits: u64,
    misses: u64,
    collisions_rejected: u64,
    evictions: u64,
    zeroized_entries: u64,
}

impl BlockPrefixCache {
    /// Creates a new [`BlockPrefixCache`].
    ///
    /// Pass `enabled = false` for `ZdrMode::Strict`, or `enabled = true` for opt-in
    /// `ZdrMode::Standard`. `block_size` is clamped to at least `1`.
    pub fn new(block_size: usize, max_blocks: usize, enabled: bool, boot_nonce: u64) -> Self {
        Self {
            block_size: block_size.max(1),
            max_blocks,
            enabled,
            boot_nonce,
            entries: HashMap::new(),
            static_system_entries: HashMap::new(),
            ephemeral_entries: HashMap::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            collisions_rejected: 0,
            evictions: 0,
            zeroized_entries: 0,
        }
    }

    /// Convenience constructor guaranteeing hard-off `ZdrMode::Strict` posture.
    pub fn disabled_strict() -> Self {
        Self::new(16, 0, false, 0)
    }

    /// Returns whether prefix caching is currently enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables the cache. Transitioning `true -> false` immediately purges
    /// and zeroizes all cached entries.
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled && !enabled {
            self.purge_all();
        }
        self.enabled = enabled;
    }

    /// Walks full blocks from `token_ids` using chained hashing, verifying exact token
    /// equality and `session_key` match to reject collisions. Updates LRU clock on hits.
    ///
    /// Returns an empty match immediately when disabled.
    pub fn lookup_prefix(&mut self, session_key: u64, token_ids: &[u32]) -> BlockPrefixMatch {
        if !self.enabled {
            return BlockPrefixMatch {
                matched_blocks: 0,
                block_ids: Vec::new(),
                terminal_hash: None,
            };
        }

        let mut prefix_hash: Option<u64> = None;
        let mut block_ids = Vec::new();

        for chunk in token_ids.chunks_exact(self.block_size) {
            let hash = compute_chained_block_hash(prefix_hash, session_key, self.boot_nonce, chunk);
            if let Some(entry) = self.entries.get_mut(&hash) {
                if entry.session_key == session_key && entry.token_ids == chunk {
                    self.clock = self.clock.wrapping_add(1);
                    entry.last_access = self.clock;
                    self.hits = self.hits.saturating_add(1);
                    block_ids.push(entry.block_id);
                    prefix_hash = Some(hash);
                } else {
                    self.collisions_rejected = self.collisions_rejected.saturating_add(1);
                    self.misses = self.misses.saturating_add(1);
                    break;
                }
            } else {
                self.misses = self.misses.saturating_add(1);
                break;
            }
        }

        BlockPrefixMatch {
            matched_blocks: block_ids.len(),
            block_ids,
            terminal_hash: prefix_hash,
        }
    }

    /// Registers a full block in the cache and returns its chained hash.
    ///
    /// Returns `None` when disabled, when `max_blocks == 0`, or when
    /// `token_ids.len() != block_size`. Evicts the oldest LRU entry (and zeroizes its
    /// tokens) if inserting a new key at capacity.
    pub fn register_block(
        &mut self,
        prefix_hash: Option<u64>,
        session_key: u64,
        token_ids: &[u32],
        block_id: usize,
    ) -> Option<u64> {
        if !self.enabled || self.max_blocks == 0 || token_ids.len() != self.block_size {
            return None;
        }

        let hash = compute_chained_block_hash(prefix_hash, session_key, self.boot_nonce, token_ids);

        if self.entries.contains_key(&hash) {
            if let Some(mut old) = self.entries.remove(&hash) {
                zeroize_u32_slice(&mut old.token_ids);
                self.zeroized_entries = self.zeroized_entries.saturating_add(1);
            }
        } else if self.entries.len() >= self.max_blocks
            && let Some((&lru_key, _)) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access)
            && let Some(mut evicted) = self.entries.remove(&lru_key)
        {
            zeroize_u32_slice(&mut evicted.token_ids);
            self.evictions = self.evictions.saturating_add(1);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        }

        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            hash,
            BlockPrefixEntry {
                session_key,
                block_id,
                token_ids: token_ids.to_vec(),
                last_access: self.clock,
            },
        );
        Some(hash)
    }

    /// Removes and zeroizes all cached entries pointing to `block_id`.
    pub fn evict_block(&mut self, block_id: usize) -> usize {
        let keys: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.block_id == block_id)
            .map(|(&k, _)| k)
            .collect();
        let count = keys.len();
        for key in keys {
            if let Some(mut entry) = self.entries.remove(&key) {
                zeroize_u32_slice(&mut entry.token_ids);
                self.evictions = self.evictions.saturating_add(1);
                self.zeroized_entries = self.zeroized_entries.saturating_add(1);
            }
        }
        count
    }

    /// Removes and zeroizes all cached entries belonging to `session_key`.
    pub fn invalidate_session(&mut self, session_key: u64) -> usize {
        let keys: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.session_key == session_key)
            .map(|(&k, _)| k)
            .collect();
        let count = keys.len();
        for key in keys {
            if let Some(mut entry) = self.entries.remove(&key) {
                zeroize_u32_slice(&mut entry.token_ids);
                self.zeroized_entries = self.zeroized_entries.saturating_add(1);
            }
        }
        count
    }

    /// Registers an immutable server-configured system prompt block (`PrefixCacheScope::StaticSystemPrompt`).
    /// Permitted even when cross-request user caching is disabled under `ZdrMode::Strict`.
    pub fn register_static_system_block(
        &mut self,
        prefix_hash: Option<u64>,
        token_ids: &[u32],
        block_id: usize,
    ) -> Option<u64> {
        if token_ids.len() != self.block_size {
            return None;
        }
        let hash = compute_scoped_block_hash(
            PrefixCacheScope::StaticSystemPrompt,
            prefix_hash,
            0,
            self.boot_nonce,
            token_ids,
        );
        if let Some(mut old) = self.static_system_entries.remove(&hash) {
            zeroize_u32_slice(&mut old.token_ids);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        } else if self.static_system_entries.len() >= MAX_STATIC_SYSTEM_BLOCKS
            && let Some((&lru_key, _)) = self
                .static_system_entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access)
            && let Some(mut evicted) = self.static_system_entries.remove(&lru_key)
        {
            zeroize_u32_slice(&mut evicted.token_ids);
            self.evictions = self.evictions.saturating_add(1);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        }
        self.clock = self.clock.wrapping_add(1);
        self.static_system_entries.insert(
            hash,
            BlockPrefixEntry {
                session_key: 0,
                block_id,
                token_ids: token_ids.to_vec(),
                last_access: self.clock,
            },
        );
        Some(hash)
    }

    /// Looks up consecutive static system prompt blocks. Never exposes user-scoped entries.
    pub fn lookup_static_system_prefix(&mut self, token_ids: &[u32]) -> BlockPrefixMatch {
        let mut prefix_hash: Option<u64> = None;
        let mut block_ids = Vec::new();
        for chunk in token_ids.chunks_exact(self.block_size) {
            let hash = compute_scoped_block_hash(
                PrefixCacheScope::StaticSystemPrompt,
                prefix_hash,
                0,
                self.boot_nonce,
                chunk,
            );
            if let Some(entry) = self.static_system_entries.get_mut(&hash) {
                if entry.token_ids == chunk {
                    self.clock = self.clock.wrapping_add(1);
                    entry.last_access = self.clock;
                    self.hits = self.hits.saturating_add(1);
                    block_ids.push(entry.block_id);
                    prefix_hash = Some(hash);
                } else {
                    self.collisions_rejected = self.collisions_rejected.saturating_add(1);
                    self.misses = self.misses.saturating_add(1);
                    break;
                }
            } else {
                self.misses = self.misses.saturating_add(1);
                break;
            }
        }
        BlockPrefixMatch {
            matched_blocks: block_ids.len(),
            block_ids,
            terminal_hash: prefix_hash,
        }
    }

    /// Removes and volatile-zeroizes all static system prompt blocks.
    pub fn clear_static_system_blocks(&mut self) -> usize {
        let drained: Vec<(u64, BlockPrefixEntry)> = self.static_system_entries.drain().collect();
        let count = drained.len();
        for (_, mut entry) in drained {
            zeroize_u32_slice(&mut entry.token_ids);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        }
        count
    }

    /// Registers a request-local ephemeral block (`PrefixCacheScope::RequestLocalEphemeral`)
    /// scoped strictly to `request_id` (e.g., parallel branches within one request).
    /// Call [`Self::wipe_ephemeral_request`] deterministically upon request completion or cancel.
    pub fn register_ephemeral_block(
        &mut self,
        request_id: u64,
        prefix_hash: Option<u64>,
        token_ids: &[u32],
        block_id: usize,
    ) -> Option<u64> {
        if token_ids.len() != self.block_size {
            return None;
        }
        let hash = compute_scoped_block_hash(
            PrefixCacheScope::RequestLocalEphemeral,
            prefix_hash,
            request_id,
            self.boot_nonce,
            token_ids,
        );
        if let Some(mut old) = self.ephemeral_entries.remove(&hash) {
            zeroize_u32_slice(&mut old.token_ids);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        } else if self.ephemeral_entries.len() >= MAX_EPHEMERAL_BLOCKS
            && let Some((&lru_key, _)) = self
                .ephemeral_entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access)
            && let Some(mut evicted) = self.ephemeral_entries.remove(&lru_key)
        {
            zeroize_u32_slice(&mut evicted.token_ids);
            self.evictions = self.evictions.saturating_add(1);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        }
        self.clock = self.clock.wrapping_add(1);
        self.ephemeral_entries.insert(
            hash,
            BlockPrefixEntry {
                session_key: request_id,
                block_id,
                token_ids: token_ids.to_vec(),
                last_access: self.clock,
            },
        );
        Some(hash)
    }

    /// Looks up request-local ephemeral blocks scoped strictly to `request_id`.
    /// Entries from other `request_id`s or cross-request sessions are never visible.
    pub fn lookup_ephemeral_prefix(
        &mut self,
        request_id: u64,
        token_ids: &[u32],
    ) -> BlockPrefixMatch {
        let mut prefix_hash: Option<u64> = None;
        let mut block_ids = Vec::new();
        for chunk in token_ids.chunks_exact(self.block_size) {
            let hash = compute_scoped_block_hash(
                PrefixCacheScope::RequestLocalEphemeral,
                prefix_hash,
                request_id,
                self.boot_nonce,
                chunk,
            );
            if let Some(entry) = self.ephemeral_entries.get_mut(&hash) {
                if entry.session_key == request_id && entry.token_ids == chunk {
                    self.clock = self.clock.wrapping_add(1);
                    entry.last_access = self.clock;
                    self.hits = self.hits.saturating_add(1);
                    block_ids.push(entry.block_id);
                    prefix_hash = Some(hash);
                } else {
                    self.collisions_rejected = self.collisions_rejected.saturating_add(1);
                    self.misses = self.misses.saturating_add(1);
                    break;
                }
            } else {
                self.misses = self.misses.saturating_add(1);
                break;
            }
        }
        BlockPrefixMatch {
            matched_blocks: block_ids.len(),
            block_ids,
            terminal_hash: prefix_hash,
        }
    }

    /// Deterministically removes and volatile-zeroizes all ephemeral blocks owned by `request_id`.
    pub fn wipe_ephemeral_request(&mut self, request_id: u64) -> usize {
        let keys: Vec<u64> = self
            .ephemeral_entries
            .iter()
            .filter(|(_, entry)| entry.session_key == request_id)
            .map(|(&k, _)| k)
            .collect();
        let count = keys.len();
        for key in keys {
            if let Some(mut entry) = self.ephemeral_entries.remove(&key) {
                zeroize_u32_slice(&mut entry.token_ids);
                self.zeroized_entries = self.zeroized_entries.saturating_add(1);
            }
        }
        count
    }

    /// Number of currently registered static system prompt blocks.
    pub fn static_system_blocks(&self) -> usize {
        self.static_system_entries.len()
    }

    /// Number of currently active request-local ephemeral blocks.
    pub fn ephemeral_blocks(&self) -> usize {
        self.ephemeral_entries.len()
    }

    /// Overwrites every stored `token_ids` slice with `0` via volatile writes before
    /// clearing cross-request and ephemeral caches, incrementing `zeroized_entries`
    /// for each purged entry.
    pub fn purge_all(&mut self) {
        let drained: Vec<(u64, BlockPrefixEntry)> = self.entries.drain().collect();
        for (_, mut entry) in drained {
            zeroize_u32_slice(&mut entry.token_ids);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        }
        let drained_eph: Vec<(u64, BlockPrefixEntry)> = self.ephemeral_entries.drain().collect();
        for (_, mut entry) in drained_eph {
            zeroize_u32_slice(&mut entry.token_ids);
            self.zeroized_entries = self.zeroized_entries.saturating_add(1);
        }
    }

    /// Returns a snapshot of cache configuration and runtime statistics.
    pub fn stats(&self) -> BlockPrefixStats {
        BlockPrefixStats {
            enabled: self.enabled,
            cached_blocks: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            collisions_rejected: self.collisions_rejected,
            evictions: self.evictions,
            zeroized_entries: self.zeroized_entries,
        }
    }
}

impl Drop for BlockPrefixCache {
    fn drop(&mut self) {
        self.purge_all();
        let _ = self.clear_static_system_blocks();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_determinism_and_chaining() {
        let block = [10u32, 20, 30, 40];
        let h1 = compute_chained_block_hash(None, 7, 42, &block);
        let h2 = compute_chained_block_hash(None, 7, 42, &block);
        assert_eq!(h1, h2);

        // Chaining changes hash even for identical token content.
        let h_some_zero = compute_chained_block_hash(Some(0), 7, 42, &block);
        let h_chained = compute_chained_block_hash(Some(h1), 7, 42, &block);
        assert_ne!(h1, h_some_zero);
        assert_ne!(h1, h_chained);
        assert_ne!(h_some_zero, h_chained);

        // Token order sensitivity.
        let reordered = [10u32, 30, 20, 40];
        assert_ne!(h1, compute_chained_block_hash(None, 7, 42, &reordered));
    }

    #[test]
    fn multi_block_prefix_hit_and_partial_tail_ignored() {
        let mut cache = BlockPrefixCache::new(4, 16, true, 99);
        let b0 = [1, 2, 3, 4];
        let b1 = [5, 6, 7, 8];
        let b2 = [9, 10, 11, 12];

        let h0 = cache.register_block(None, 1, &b0, 100).unwrap();
        let h1 = cache.register_block(Some(h0), 1, &b1, 101).unwrap();
        let _h2 = cache.register_block(Some(h1), 1, &b2, 102).unwrap();

        // Exact 2 blocks + partial tail (tail is ignored by lookup_prefix).
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 99, 100];
        let m = cache.lookup_prefix(1, &prompt);
        assert_eq!(
            m,
            BlockPrefixMatch {
                matched_blocks: 2,
                block_ids: vec![100, 101],
                terminal_hash: Some(h1),
            }
        );

        // Divergent third block stops at block 2 and records 1 miss.
        let divergent = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 999];
        let m2 = cache.lookup_prefix(1, &divergent);
        assert_eq!(m2.matched_blocks, 2);
        assert_eq!(m2.block_ids, vec![100, 101]);
        assert_eq!(m2.terminal_hash, Some(h1));

        let stats = cache.stats();
        assert_eq!(stats.hits, 4);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.cached_blocks, 3);
    }

    #[test]
    fn register_rejects_wrong_block_size() {
        let mut cache = BlockPrefixCache::new(4, 8, true, 1);
        assert_eq!(cache.register_block(None, 1, &[1, 2, 3], 1), None);
        assert_eq!(cache.register_block(None, 1, &[1, 2, 3, 4, 5], 2), None);
        assert_eq!(cache.stats().cached_blocks, 0);
    }

    #[test]
    fn collision_guard_rejects_mismatched_tokens_and_session() {
        let mut cache = BlockPrefixCache::new(4, 8, true, 123);
        let tokens = [1, 2, 3, 4];
        let forged_hash = compute_chained_block_hash(None, 1, 123, &tokens);

        // Inject a synthetic colliding entry with different tokens.
        cache.entries.insert(
            forged_hash,
            BlockPrefixEntry {
                session_key: 1,
                block_id: 55,
                token_ids: vec![9, 9, 9, 9],
                last_access: 1,
            },
        );

        let m = cache.lookup_prefix(1, &tokens);
        assert_eq!(m.matched_blocks, 0);
        assert!(m.block_ids.is_empty());
        assert_eq!(m.terminal_hash, None);
        assert_eq!(cache.stats().collisions_rejected, 1);
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);

        // Also verify colliding entry with different session_key is rejected.
        cache.entries.insert(
            forged_hash,
            BlockPrefixEntry {
                session_key: 2,
                block_id: 56,
                token_ids: tokens.to_vec(),
                last_access: 2,
            },
        );
        let m2 = cache.lookup_prefix(1, &tokens);
        assert_eq!(m2.matched_blocks, 0);
        assert_eq!(cache.stats().collisions_rejected, 2);
        assert_eq!(cache.stats().misses, 2);
    }

    #[test]
    fn cross_session_and_boot_nonce_isolation() {
        let tokens = [11, 22, 33, 44];
        let h_s1 = compute_chained_block_hash(None, 1, 100, &tokens);
        let h_s2 = compute_chained_block_hash(None, 2, 100, &tokens);
        let h_n2 = compute_chained_block_hash(None, 1, 200, &tokens);
        assert_ne!(h_s1, h_s2);
        assert_ne!(h_s1, h_n2);

        let mut cache = BlockPrefixCache::new(4, 8, true, 100);
        assert_eq!(cache.register_block(None, 1, &tokens, 7), Some(h_s1));

        // Session 2 must not hit session 1's cached block.
        assert_eq!(cache.lookup_prefix(2, &tokens).matched_blocks, 0);
        // Session 1 still hits.
        assert_eq!(cache.lookup_prefix(1, &tokens).block_ids, vec![7]);
    }

    #[test]
    fn zdr_strict_hard_disabled_and_set_enabled_auto_purge() {
        let mut strict = BlockPrefixCache::disabled_strict();
        assert!(!strict.is_enabled());
        assert_eq!(strict.register_block(None, 1, &[0; 16], 1), None);
        let m = strict.lookup_prefix(1, &[0; 16]);
        assert_eq!(m.matched_blocks, 0);
        assert_eq!(strict.stats().cached_blocks, 0);
        assert_eq!(strict.stats().hits, 0);
        assert_eq!(strict.stats().misses, 0);

        let mut cache = BlockPrefixCache::new(4, 8, true, 55);
        assert!(cache.register_block(None, 1, &[1, 2, 3, 4], 10).is_some());
        assert!(cache.register_block(None, 2, &[5, 6, 7, 8], 11).is_some());
        assert_eq!(cache.stats().cached_blocks, 2);

        // Transition true -> false must purge immediately.
        cache.set_enabled(false);
        assert!(!cache.is_enabled());
        assert_eq!(cache.stats().cached_blocks, 0);
        assert_eq!(cache.stats().zeroized_entries, 2);

        // Re-enabling does not resurrect purged entries.
        cache.set_enabled(true);
        assert_eq!(cache.lookup_prefix(1, &[1, 2, 3, 4]).matched_blocks, 0);
    }

    #[test]
    fn lru_eviction_updates_on_hit() {
        let mut cache = BlockPrefixCache::new(4, 2, true, 7);
        let a = [1, 1, 1, 1];
        let b = [2, 2, 2, 2];
        let c = [3, 3, 3, 3];

        cache.register_block(None, 1, &a, 10).unwrap();
        cache.register_block(None, 1, &b, 20).unwrap();

        // Touch `a` so `b` becomes the oldest LRU entry.
        assert_eq!(cache.lookup_prefix(1, &a).block_ids, vec![10]);

        // Inserting `c` should evict `b`, keeping `a` and `c`.
        cache.register_block(None, 1, &c, 30).unwrap();
        assert_eq!(cache.stats().cached_blocks, 2);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().zeroized_entries, 1);

        assert_eq!(cache.lookup_prefix(1, &a).block_ids, vec![10]);
        assert_eq!(cache.lookup_prefix(1, &c).block_ids, vec![30]);
        assert_eq!(cache.lookup_prefix(1, &b).matched_blocks, 0);
    }

    #[test]
    fn evict_block_invalidate_session_and_purge_all() {
        let mut cache = BlockPrefixCache::new(4, 16, true, 77);
        let b0 = [1, 2, 3, 4];
        let b1 = [5, 6, 7, 8];
        let b2 = [9, 10, 11, 12];

        cache.register_block(None, 1, &b0, 42).unwrap();
        cache.register_block(None, 2, &b1, 42).unwrap();
        cache.register_block(None, 1, &b2, 43).unwrap();
        cache.register_block(None, 3, &b0, 44).unwrap();

        // evict_block removes both entries referencing block_id 42.
        assert_eq!(cache.evict_block(42), 2);
        assert_eq!(cache.stats().evictions, 2);
        assert_eq!(cache.stats().zeroized_entries, 2);
        assert_eq!(cache.stats().cached_blocks, 2);

        // invalidate_session removes only session 1's remaining entry.
        assert_eq!(cache.invalidate_session(1), 1);
        assert_eq!(cache.stats().zeroized_entries, 3);
        assert_eq!(cache.stats().cached_blocks, 1);
        assert_eq!(cache.lookup_prefix(3, &b0).block_ids, vec![44]);

        // purge_all clears and zeroizes the remaining entry.
        cache.purge_all();
        assert_eq!(cache.stats().cached_blocks, 0);
        assert_eq!(cache.stats().zeroized_entries, 4);
        assert_eq!(cache.lookup_prefix(3, &b0).matched_blocks, 0);
    }

    #[test]
    fn zeroize_u32_slice_wipes_values() {
        let mut data = vec![123u32, 456, 789, u32::MAX];
        zeroize_u32_slice(&mut data);
        assert_eq!(data, vec![0, 0, 0, 0]);
    }

    #[test]
    fn zdr_strict_allows_static_system_prompt_without_user_leak() {
        let mut cache = BlockPrefixCache::disabled_strict();
        assert!(!cache.is_enabled());
        let sys_block = [100u32; 16];
        let user_block = [200u32; 16];

        assert_eq!(cache.register_block(None, 1, &user_block, 10), None);
        assert_eq!(cache.lookup_prefix(1, &user_block).matched_blocks, 0);

        let h = cache
            .register_static_system_block(None, &sys_block, 1)
            .expect("register static system block");
        let hit = cache.lookup_static_system_prefix(&sys_block);
        assert_eq!(hit.matched_blocks, 1);
        assert_eq!(hit.block_ids, vec![1]);
        assert_eq!(hit.terminal_hash, Some(h));
        assert_eq!(cache.static_system_blocks(), 1);

        assert_eq!(cache.lookup_prefix(0, &sys_block).matched_blocks, 0);
        assert_eq!(cache.clear_static_system_blocks(), 1);
        assert_eq!(cache.static_system_blocks(), 0);
    }

    #[test]
    fn zdr_strict_ephemeral_branch_sharing_and_deterministic_wipe() {
        let mut cache = BlockPrefixCache::new(4, 16, false, 42);
        let shared_prefix = [7u32, 8, 9, 10];
        let req_a = 101u64;
        let req_b = 102u64;

        assert!(
            cache
                .register_ephemeral_block(req_a, None, &shared_prefix, 55)
                .is_some()
        );
        assert_eq!(cache.ephemeral_blocks(), 1);

        let m_a = cache.lookup_ephemeral_prefix(req_a, &shared_prefix);
        assert_eq!(m_a.block_ids, vec![55]);

        assert_eq!(
            cache
                .lookup_ephemeral_prefix(req_b, &shared_prefix)
                .matched_blocks,
            0
        );

        let before_z = cache.stats().zeroized_entries;
        assert_eq!(cache.wipe_ephemeral_request(req_a), 1);
        assert_eq!(cache.ephemeral_blocks(), 0);
        assert_eq!(cache.stats().zeroized_entries, before_z + 1);
        assert_eq!(
            cache
                .lookup_ephemeral_prefix(req_a, &shared_prefix)
                .matched_blocks,
            0
        );
    }
}
