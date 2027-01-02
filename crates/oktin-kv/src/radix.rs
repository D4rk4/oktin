//! Compact radix-tree prefix cache for shared multi-turn and multi-agent token prefixes.
//!
//! Inspired by SGLang's RadixAttention: stores variable-length token-ID segments on edges,
//! splits nodes on partial matches, partitions trees by `session_key` to prevent cross-client
//! timing probes, supports instant tombstone invalidation with refcount-gated zeroization,
//! and enforces bounded capacity via LRU eviction of unreferenced leaves.

#[inline]
fn map_get<K: Ord>(entries: &[(K, usize)], key: &K) -> Option<usize> {
    entries
        .binary_search_by(|(k, _)| k.cmp(key))
        .ok()
        .map(|i| entries[i].1)
}

#[inline]
fn map_insert<K: Ord>(entries: &mut Vec<(K, usize)>, key: K, val: usize) {
    match entries.binary_search_by(|(k, _)| k.cmp(&key)) {
        Ok(i) => entries[i].1 = val,
        Err(i) => entries.insert(i, (key, val)),
    }
}

#[inline]
fn map_remove<K: Ord>(entries: &mut Vec<(K, usize)>, key: &K) {
    if let Ok(i) = entries.binary_search_by(|(k, _)| k.cmp(key)) {
        entries.remove(i);
    }
}

#[derive(Debug)]
struct RadixNode {
    /// Edge label (token IDs leading into this node). Empty only for session roots or freed slots.
    tokens: Vec<u32>,
    /// Children indexed by the first token ID on the child edge.
    children: Vec<(u32, usize)>,
    parent: Option<usize>,
    /// Opaque KV block/slot handle associated with the end of this segment.
    slot_id: Option<u64>,
    session_key: u64,
    tombstoned: bool,
    generation: u64,
    ref_count: usize,
    last_access: u64,
    hit_count: u8,
}

/// Prefix match returned by [`RadixPrefixTree::longest_match`] and
/// [`RadixPrefixTree::longest_match_for_session`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Number of leading tokens matched against live (non-tombstoned) cached nodes.
    pub matched_tokens: usize,
    /// Slot IDs along the matched path (in root-to-leaf order).
    pub slot_ids: Vec<u64>,
    /// Leaf node index where the match terminated (for pinning/unpinning).
    pub node_id: usize,
}

/// Block-aligned GDN recurrent-state checkpoint stride in tokens (`PLAN-005`).
pub const GDN_CHECKPOINT_STRIDE: usize = 128;

/// Pure-Rust session-partitioned radix tree mapping token-ID prefixes to KV slot handles.
pub struct RadixPrefixTree {
    nodes: Vec<RadixNode>,
    session_roots: Vec<(u64, usize)>,
    default_session_coupled: bool,
    free_list: Vec<usize>,
    clock: u64,
    generation: u64,
    boot_nonce: u64,
    total_tokens: usize,
    eviction_policy: EvictionPolicy,
    gdn_checkpoints: Vec<(usize, Vec<u8>)>,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTree {
    /// Creates an empty radix prefix tree with a default root node for `session_key = 0`
    /// and the current process boot nonce.
    pub fn new() -> Self {
        Self::with_boot_nonce(crate::process_boot_nonce())
    }

    /// Creates an empty radix prefix tree bound to an explicit `boot_nonce`.
    pub fn with_boot_nonce(boot_nonce: u64) -> Self {
        let session_roots = vec![(0u64, 0usize)];
        Self {
            nodes: vec![RadixNode {
                tokens: Vec::new(),
                children: Vec::new(),
                parent: None,
                slot_id: None,
                session_key: 0,
                tombstoned: false,
                generation: 0,
                ref_count: 1, // session roots are always pinned
                last_access: 0,
                hit_count: 0,
            }],
            session_roots,
            default_session_coupled: false,
            free_list: Vec::new(),
            clock: 0,
            generation: 0,
            boot_nonce,
            total_tokens: 0,
            eviction_policy: EvictionPolicy::Lru,
            gdn_checkpoints: Vec::new(),
        }
    }

    /// Configures the eviction policy (`Lru`, `Slru`, or `StateCost`) used by `evict_to_budget*`.
    pub fn set_eviction_policy(&mut self, policy: EvictionPolicy) {
        self.eviction_policy = policy;
    }

    /// Returns the process-boot nonce bound to this radix tree.
    pub fn boot_nonce(&self) -> u64 {
        self.boot_nonce
    }

    /// Returns the current monotonic invalidation generation.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns whether `session_key` currently has any live cached nodes.
    pub fn has_session(&self, session_key: u64) -> bool {
        map_get(&self.session_roots, &session_key)
            .and_then(|root| self.nodes.get(root))
            .is_some_and(|n| !n.children.is_empty())
    }

    /// Returns `true` if default session `0` has ever had radix entries inserted, so coupled
    /// legacy lookups fail closed even after full invalidation/reclamation empties the subtree.
    pub fn is_default_session_coupled(&self) -> bool {
        self.default_session_coupled
    }

    /// Returns whether `node_id` is currently marked tombstoned.
    pub fn is_tombstoned(&self, node_id: usize) -> bool {
        self.nodes.get(node_id).is_some_and(|n| n.tombstoned)
    }

    /// Returns the active pin reference count for `node_id`.
    pub fn node_ref_count(&self, node_id: usize) -> usize {
        self.nodes.get(node_id).map_or(0, |n| n.ref_count)
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn get_or_create_session_root(&mut self, session_key: u64) -> usize {
        if let Some(root) = map_get(&self.session_roots, &session_key) {
            return root;
        }
        let cur_gen = self.generation;
        let root = self.alloc_node(RadixNode {
            tokens: Vec::new(),
            children: Vec::new(),
            parent: None,
            slot_id: None,
            session_key,
            tombstoned: false,
            generation: cur_gen,
            ref_count: 1,
            last_access: 0,
            hit_count: 0,
        });
        map_insert(&mut self.session_roots, session_key, root);
        root
    }

    /// Returns total live (non-tombstoned) cached token count across all sessions.
    pub fn cached_tokens(&self) -> usize {
        self.total_tokens
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
    }

    fn recycle_leaf_node(&mut self, nid: usize) {
        self.remove_gdn_checkpoint(nid);
        if let Some(first) = self.nodes[nid].tokens.first().copied()
            && let Some(pid) = self.nodes[nid].parent
            && map_get(&self.nodes[pid].children, &first) == Some(nid)
        {
            map_remove(&mut self.nodes[pid].children, &first);
        }
        let was_live = !self.nodes[nid].tombstoned;
        let len = self.nodes[nid].tokens.len();
        oktin_protocol::zeroize_u32(&mut self.nodes[nid].tokens);
        self.nodes[nid].tokens.clear();
        self.nodes[nid].children.clear();
        self.nodes[nid].slot_id = None;
        self.nodes[nid].parent = None;
        self.nodes[nid].tombstoned = false;
        self.nodes[nid].ref_count = 0;
        self.free_list.push(nid);
        if was_live {
            self.total_tokens = self.total_tokens.saturating_sub(len);
        }
    }

    fn reclaim_unpinned_tombstoned_subtree(&mut self, root_id: usize) {
        let mut stack = vec![(root_id, false)];
        while let Some((nid, visited)) = stack.pop() {
            if visited {
                if self.nodes[nid].tombstoned
                    && self.nodes[nid].parent.is_some()
                    && self.nodes[nid].ref_count == 0
                    && self.nodes[nid].children.is_empty()
                {
                    self.recycle_leaf_node(nid);
                }
            } else {
                stack.push((nid, true));
                let children: Vec<usize> =
                    self.nodes[nid].children.iter().map(|&(_, c)| c).collect();
                for cid in children {
                    stack.push((cid, false));
                }
            }
        }
    }

    /// Finds the longest live cached prefix matching `tokens` in default session `0`.
    pub fn longest_match(&mut self, tokens: &[u32]) -> PrefixMatch {
        self.longest_match_for_session(0, tokens)
    }

    /// Finds the longest live (non-tombstoned) cached prefix matching `tokens`
    /// strictly within `session_key`, updating LRU timestamps.
    pub fn longest_match_for_session(&mut self, session_key: u64, tokens: &[u32]) -> PrefixMatch {
        let now = self.tick();
        let Some(root) = map_get(&self.session_roots, &session_key) else {
            return PrefixMatch {
                matched_tokens: 0,
                slot_ids: Vec::new(),
                node_id: 0,
            };
        };
        let mut cur = root;
        let mut pos = 0usize;
        let mut slot_ids = Vec::new();

        while pos < tokens.len() {
            let Some(child_id) = map_get(&self.nodes[cur].children, &tokens[pos]) else {
                break;
            };
            if self.nodes[child_id].tombstoned {
                break;
            }
            let matched = Self::common_prefix_len(&self.nodes[child_id].tokens, &tokens[pos..]);
            let edge_len = self.nodes[child_id].tokens.len();
            if matched == 0 {
                break;
            }
            self.nodes[child_id].last_access = now;
            if matched == edge_len {
                if let Some(slot) = self.nodes[child_id].slot_id {
                    slot_ids.push(slot);
                }
                cur = child_id;
                pos += matched;
            } else {
                // Partial edge match: caller gets the matched prefix length.
                pos += matched;
                cur = child_id;
                break;
            }
        }

        PrefixMatch {
            matched_tokens: pos,
            slot_ids,
            node_id: cur,
        }
    }

    /// Inserts `tokens` associated with `slot_id` into default session `0`.
    pub fn insert(&mut self, tokens: &[u32], slot_id: u64) -> usize {
        self.insert_for_session(0, tokens, slot_id)
    }

    /// Inserts `tokens` associated with `slot_id` into `session_key`'s isolated tree,
    /// splitting an existing edge if needed. Returns the node index at the end of `tokens`.
    pub fn insert_for_session(&mut self, session_key: u64, tokens: &[u32], slot_id: u64) -> usize {
        let now = self.tick();
        if session_key == 0 {
            self.default_session_coupled = true;
        }
        let root = self.get_or_create_session_root(session_key);
        if tokens.is_empty() {
            return root;
        }
        let cur_gen = self.generation;
        let mut cur = root;
        let mut pos = 0usize;

        while pos < tokens.len() {
            let first = tokens[pos];
            if let Some(existing) = map_get(&self.nodes[cur].children, &first)
                && self.nodes[existing].tombstoned
            {
                // Detach tombstoned child so a fresh live node can take its key. If `existing`
                // is still pinned (`ref_count > 0`), it remains safely orphaned until `unpin()`
                // drops `ref_count == 0`, where `recycle_leaf_node` guards parent removal via
                // `children.get(&first) == Some(&nid)`.
                map_remove(&mut self.nodes[cur].children, &first);
                self.reclaim_unpinned_tombstoned_subtree(existing);
            }

            let Some(child_id) = map_get(&self.nodes[cur].children, &first) else {
                let seg = tokens[pos..].to_vec();
                self.total_tokens += seg.len();
                let new_id = self.alloc_node(RadixNode {
                    tokens: seg,
                    children: Vec::new(),
                    parent: Some(cur),
                    slot_id: Some(slot_id),
                    session_key,
                    tombstoned: false,
                    generation: cur_gen,
                    ref_count: 0,
                    last_access: now,
                    hit_count: 0,
                });
                map_insert(&mut self.nodes[cur].children, first, new_id);
                return new_id;
            };

            let matched = Self::common_prefix_len(&self.nodes[child_id].tokens, &tokens[pos..]);
            let edge_len = self.nodes[child_id].tokens.len();
            self.nodes[child_id].last_access = now;

            if matched < edge_len {
                // Split `child_id` into `split_id` (prefix) -> `child_id` (suffix).
                let suffix = self.nodes[child_id].tokens.split_off(matched);
                let suffix_first = suffix[0];
                let old_tokens = std::mem::replace(&mut self.nodes[child_id].tokens, suffix);
                let parent = self.nodes[child_id].parent;

                let split_children = vec![(suffix_first, child_id)];
                let ends_here = pos + matched == tokens.len();
                let split_id = self.alloc_node(RadixNode {
                    tokens: old_tokens,
                    children: split_children,
                    parent,
                    slot_id: if ends_here { Some(slot_id) } else { None },
                    session_key,
                    tombstoned: false,
                    generation: cur_gen,
                    ref_count: self.nodes[child_id].ref_count,
                    last_access: now,
                    hit_count: self.nodes[child_id].hit_count,
                });
                self.nodes[child_id].parent = Some(split_id);
                map_insert(&mut self.nodes[cur].children, first, split_id);

                if ends_here {
                    return split_id;
                }
                cur = split_id;
                pos += matched;
            } else {
                cur = child_id;
                pos += matched;
            }
        }

        self.nodes[cur].slot_id = Some(slot_id);
        self.nodes[cur].generation = cur_gen;
        cur
    }

    /// Tombstones every node in `session_key` matching `slot_id` along with all of its
    /// descendants, making them immediately un-matchable. Unpinned leaves (`ref_count == 0`)
    /// are zeroized and reclaimed immediately; pinned nodes defer reclamation until `unpin`.
    /// Returns the number of newly tombstoned nodes.
    pub fn invalidate_from_slot(&mut self, session_key: u64, slot_id: u64) -> usize {
        let Some(root) = map_get(&self.session_roots, &session_key) else {
            return 0;
        };
        let mut roots_to_tombstone = Vec::new();
        let mut dfs = vec![root];
        while let Some(nid) = dfs.pop() {
            if nid != root
                && !self.nodes[nid].tombstoned
                && self.nodes[nid].session_key == session_key
                && self.nodes[nid].slot_id == Some(slot_id)
            {
                roots_to_tombstone.push(nid);
                continue;
            }
            for &(_, cid) in &self.nodes[nid].children {
                dfs.push(cid);
            }
        }
        if roots_to_tombstone.is_empty() {
            return 0;
        }
        self.generation = self.generation.wrapping_add(1);
        let cur_gen = self.generation;
        let mut invalidated = 0usize;

        for &target in &roots_to_tombstone {
            let mut sub = vec![target];
            while let Some(nid) = sub.pop() {
                if !self.nodes[nid].tombstoned {
                    self.nodes[nid].tombstoned = true;
                    self.nodes[nid].generation = cur_gen;
                    self.total_tokens = self
                        .total_tokens
                        .saturating_sub(self.nodes[nid].tokens.len());
                    invalidated += 1;
                }
                for &(_, cid) in &self.nodes[nid].children {
                    sub.push(cid);
                }
            }
            self.reclaim_unpinned_tombstoned_subtree(target);
        }
        invalidated
    }

    /// Tombstones all live nodes belonging to `session_key`.
    pub fn invalidate_session(&mut self, session_key: u64) -> usize {
        self.invalidate_session_with_slots(session_key).0
    }

    /// Tombstones all live nodes belonging to `session_key`, returning
    /// `(invalidated_nodes, invalidated_slot_ids)` so callers can reclaim matching
    /// unpinned KV block metadata even for non-active sessions.
    pub fn invalidate_session_with_slots(&mut self, session_key: u64) -> (usize, Vec<u64>) {
        let Some(root) = map_get(&self.session_roots, &session_key) else {
            return (0, Vec::new());
        };
        let top_children: Vec<usize> = self.nodes[root].children.iter().map(|&(_, c)| c).collect();
        if top_children.is_empty() {
            return (0, Vec::new());
        }
        self.generation = self.generation.wrapping_add(1);
        let cur_gen = self.generation;
        let mut invalidated = 0usize;
        let mut invalidated_slots = Vec::new();
        for cid in top_children {
            let mut sub = vec![cid];
            while let Some(nid) = sub.pop() {
                if let Some(slot) = self.nodes[nid].slot_id {
                    invalidated_slots.push(slot);
                }
                if !self.nodes[nid].tombstoned {
                    self.nodes[nid].tombstoned = true;
                    self.nodes[nid].generation = cur_gen;
                    self.total_tokens = self
                        .total_tokens
                        .saturating_sub(self.nodes[nid].tokens.len());
                    invalidated += 1;
                }
                for &(_, grand) in &self.nodes[nid].children {
                    sub.push(grand);
                }
            }
            self.reclaim_unpinned_tombstoned_subtree(cid);
        }
        (invalidated, invalidated_slots)
    }

    /// Tombstones all live nodes across every session in the tree.
    pub fn invalidate_all(&mut self) -> usize {
        let sessions: Vec<u64> = self.session_roots.iter().map(|&(sk, _)| sk).collect();
        let mut total = 0usize;
        for sk in sessions {
            total += self.invalidate_session(sk);
        }
        total
    }

    /// Increments ref-counts from `node_id` up to its session root so active requests cannot be evicted.
    pub fn pin(&mut self, mut node_id: usize) {
        while let Some(n) = self.nodes.get_mut(node_id) {
            let Some(pid) = n.parent else {
                break;
            };
            n.ref_count = n.ref_count.saturating_add(1);
            node_id = pid;
        }
    }

    /// Decrements ref-counts from `node_id` up to its session root, reclaiming any
    /// tombstoned leaves whose `ref_count` drops to `0`.
    pub fn unpin(&mut self, mut node_id: usize) {
        while let Some(n) = self.nodes.get_mut(node_id) {
            let Some(pid) = n.parent else {
                break;
            };
            n.ref_count = n.ref_count.saturating_sub(1);
            let should_reclaim = n.tombstoned && n.ref_count == 0 && n.children.is_empty();
            if should_reclaim {
                self.recycle_leaf_node(node_id);
            }
            node_id = pid;
        }
    }

    /// Evicts least-recently-used unpinned leaves until `cached_tokens() <= max_tokens`
    /// or no evictable leaves remain. Returns the number of evicted live tokens.
    pub fn evict_to_budget(&mut self, max_tokens: usize) -> usize {
        self.evict_to_budget_with_slots(max_tokens).0
    }

    /// Evicts least-recently-used unpinned leaves until `cached_tokens() <= max_tokens`
    /// and returns `(evicted_live_tokens, evicted_slot_ids)` so coupled block stores can
    /// reclaim orphaned entries.
    pub fn evict_to_budget_with_slots(&mut self, max_tokens: usize) -> (usize, Vec<u64>) {
        let mut evicted_tokens = 0usize;
        let mut evicted_slots = Vec::new();
        while self.total_tokens > max_tokens {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| {
                    n.parent.is_some()
                        && !n.tokens.is_empty()
                        && n.children.is_empty()
                        && n.ref_count == 0
                })
                .min_by_key(|(id, n)| {
                    (
                        !n.tombstoned,
                        self.node_eviction_score(*id, self.eviction_policy, n.hit_count),
                    )
                })
                .map(|(id, _)| id);

            let Some(vid) = victim else {
                break;
            };
            let was_live = !self.nodes[vid].tombstoned;
            let removed_len = self.nodes[vid].tokens.len();
            if let Some(slot_id) = self.nodes[vid].slot_id {
                evicted_slots.push(slot_id);
            }
            self.recycle_leaf_node(vid);
            if was_live {
                evicted_tokens += removed_len;
            }
        }
        // Reclaim empty non-default session roots to keep `session_roots` bounded.
        let empty_sessions: Vec<(u64, usize)> = self
            .session_roots
            .iter()
            .copied()
            .filter(|&(sk, rid)| sk != 0 && self.nodes[rid].children.is_empty())
            .collect();
        for (sk, rid) in empty_sessions {
            map_remove(&mut self.session_roots, &sk);
            self.nodes[rid].ref_count = 0;
            self.free_list.push(rid);
        }
        (evicted_tokens, evicted_slots)
    }
}

/// Key element for multimodal-aware radix prefix matching (TDP-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheElement {
    Token(u32),
    MediaHash { hash: u64, token_len: u32 },
}

/// Eviction policy hint for radix prefix nodes (TDP-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    Lru,
    Slru { protected_threshold: u8 },
    StateCost { recurrent_weight: u32 },
}

impl RadixPrefixTree {
    /// Attaches an opaque GDN recurrent-state checkpoint (`snapshot_bytes`) to `node_id`.
    /// Unconditionally returns `false` when `allow_prefix_cache` is `false` (`ZdrMode::Strict`).
    pub fn insert_gdn_checkpoint(
        &mut self,
        node_id: usize,
        snapshot: Vec<u8>,
        allow_prefix_cache: bool,
    ) -> bool {
        if !allow_prefix_cache {
            return false;
        }
        let Some(node) = self.nodes.get(node_id) else {
            return false;
        };
        if node.tombstoned || node.parent.is_none() {
            return false;
        }
        match self
            .gdn_checkpoints
            .binary_search_by_key(&node_id, |(k, _)| *k)
        {
            Ok(i) => {
                oktin_protocol::zeroize_bytes(&mut self.gdn_checkpoints[i].1);
                self.gdn_checkpoints[i].1 = snapshot;
            }
            Err(i) => self.gdn_checkpoints.insert(i, (node_id, snapshot)),
        }
        true
    }

    /// Retrieves the GDN recurrent-state checkpoint for `node_id`, if live and permitted.
    /// Unconditionally returns `None` when `allow_prefix_cache` is `false` (`ZdrMode::Strict`).
    pub fn get_gdn_checkpoint(&self, node_id: usize, allow_prefix_cache: bool) -> Option<&[u8]> {
        if !allow_prefix_cache {
            return None;
        }
        if self.nodes.get(node_id).is_none_or(|n| n.tombstoned) {
            return None;
        }
        self.gdn_checkpoints
            .binary_search_by_key(&node_id, |(k, _)| *k)
            .ok()
            .map(|i| self.gdn_checkpoints[i].1.as_slice())
    }

    /// Zeroizes and removes any GDN recurrent-state checkpoint attached to `node_id`.
    pub fn remove_gdn_checkpoint(&mut self, node_id: usize) {
        if let Ok(i) = self
            .gdn_checkpoints
            .binary_search_by_key(&node_id, |(k, _)| *k)
        {
            let (_, mut buf) = self.gdn_checkpoints.remove(i);
            oktin_protocol::zeroize_bytes(&mut buf);
        }
    }

    /// Zero-copy branch creation: increments `ref_count` along the root-to-`node_id` chain
    /// so speculative or parallel sequences share paged KV blocks safely.
    pub fn fork_sequence(&mut self, node_id: usize) -> Option<usize> {
        let node = self.nodes.get(node_id)?;
        if node.tombstoned {
            return None;
        }
        let mut cur = Some(node_id);
        while let Some(id) = cur {
            let n = self.nodes.get_mut(id)?;
            if n.parent.is_none() {
                break;
            }
            n.ref_count = n.ref_count.saturating_add(1);
            cur = n.parent;
        }
        Some(node_id)
    }

    /// Computes an eviction priority score (lower = evict sooner) under the given policy.
    pub fn node_eviction_score(&self, node_id: usize, policy: EvictionPolicy, hits: u8) -> u64 {
        let Some(node) = self.nodes.get(node_id) else {
            return 0;
        };
        match policy {
            EvictionPolicy::Lru => node.last_access,
            EvictionPolicy::Slru {
                protected_threshold,
            } => {
                if hits >= protected_threshold {
                    node.last_access.saturating_add(1 << 48)
                } else {
                    node.last_access
                }
            }
            EvictionPolicy::StateCost { recurrent_weight } => node
                .last_access
                .saturating_add((recurrent_weight as u64).saturating_mul(1024)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_insert_split_and_longest_match() {
        let mut tree = RadixPrefixTree::new();
        let n1 = tree.insert(&[1, 2, 3, 4, 5], 10);
        assert_eq!(tree.cached_tokens(), 5);

        // Diverges at index 3 -> splits [1,2,3] and [4,5]
        let _n2 = tree.insert(&[1, 2, 3, 9, 8], 20);
        assert_eq!(tree.cached_tokens(), 7);

        let m = tree.longest_match(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(m.matched_tokens, 5);
        assert_eq!(m.slot_ids, vec![10]);

        let m2 = tree.longest_match(&[1, 2, 3, 9, 0]);
        assert_eq!(m2.matched_tokens, 4);

        let m3 = tree.longest_match(&[9, 9]);
        assert_eq!(m3.matched_tokens, 0);

        // Pin n1 so eviction removes n2's unpinned leaf first.
        tree.pin(n1);
        let evicted = tree.evict_to_budget(5);
        assert_eq!(evicted, 2);
        assert_eq!(tree.cached_tokens(), 5);
        assert_eq!(tree.longest_match(&[1, 2, 3, 4, 5]).matched_tokens, 5);
        tree.unpin(n1);
        assert_eq!(tree.evict_to_budget(0), 5);
        assert_eq!(tree.cached_tokens(), 0);

        // Verify free_list recycles evicted node slots without unbounded Vec growth.
        let cap_before = tree.nodes.len();
        for i in 0..20u32 {
            tree.insert(&[i + 100, i + 200], i as u64);
            tree.evict_to_budget(0);
        }
        assert_eq!(tree.nodes.len(), cap_before);
    }

    #[test]
    fn test_radix_split_preserves_pinned_ref_count() {
        let mut tree = RadixPrefixTree::new();
        let n1 = tree.insert(&[1, 2, 3, 4, 5], 10);
        tree.pin(n1);
        // Diverge to force split of pinned node n1.
        let _n2 = tree.insert(&[1, 2, 3, 9, 8], 20);
        // Even before unpinning, evict_to_budget evicts only the unpinned [9, 8] leaf (2 tokens).
        assert_eq!(tree.evict_to_budget(0), 2);
        assert_eq!(tree.longest_match(&[1, 2, 3, 4, 5]).matched_tokens, 5);
        tree.unpin(n1);
        assert_eq!(tree.evict_to_budget(0), 5);
    }

    #[test]
    fn test_radix_session_isolation_and_tombstone_invalidation() {
        let mut tree = RadixPrefixTree::new();
        let s1 = 101u64;
        let s2 = 202u64;
        let _b0 = tree.insert_for_session(s1, &[1, 2, 3, 4], 10);
        let b1 = tree.insert_for_session(s1, &[1, 2, 3, 4, 5, 6, 7, 8], 20);
        let _b2 = tree.insert_for_session(s1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 30);

        // Session 2 MUST NOT match Session 1's prefix.
        assert_eq!(
            tree.longest_match_for_session(s2, &[1, 2, 3, 4, 5, 6, 7, 8])
                .matched_tokens,
            0
        );
        // Session 1 matches full 12 tokens.
        assert_eq!(
            tree.longest_match_for_session(s1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
                .matched_tokens,
            12
        );

        // Pin b1 (simulating concurrent in-flight reader), then tombstone from slot 20 (b1..end).
        tree.pin(b1);
        let invalidated = tree.invalidate_from_slot(s1, 20);
        assert_eq!(invalidated, 2); // b1 and b2 tombstoned
        assert!(tree.is_tombstoned(b1));
        assert_eq!(tree.node_ref_count(b1), 1);

        // Immediately un-matchable beyond block 0 (4 tokens).
        let m = tree.longest_match_for_session(s1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(m.matched_tokens, 4);
        assert_eq!(m.slot_ids, vec![10]);

        // Unpinning b1 drops ref_count to 0 and reclaims the tombstoned node cleanly.
        tree.unpin(b1);
        assert_eq!(tree.node_ref_count(b1), 0);
        assert_eq!(tree.cached_tokens(), 4);
    }

    #[test]
    fn fork_sequence_and_eviction_policies_behave_as_specified() {
        let mut tree = RadixPrefixTree::new();
        let leaf = tree.insert_for_session(7, &[1, 2, 3, 4], 99);
        assert_eq!(tree.fork_sequence(leaf), Some(leaf));
        assert_eq!(tree.node_ref_count(leaf), 1);
        let lru = tree.node_eviction_score(leaf, EvictionPolicy::Lru, 0);
        let slru_cold = tree.node_eviction_score(
            leaf,
            EvictionPolicy::Slru {
                protected_threshold: 2,
            },
            1,
        );
        let slru_hot = tree.node_eviction_score(
            leaf,
            EvictionPolicy::Slru {
                protected_threshold: 2,
            },
            2,
        );
        let cost = tree.node_eviction_score(
            leaf,
            EvictionPolicy::StateCost {
                recurrent_weight: 8,
            },
            0,
        );
        assert_eq!(lru, slru_cold);
        assert!(slru_hot > slru_cold);
        assert!(cost > lru);
        let _ = CacheElement::MediaHash {
            hash: 0xBEEF,
            token_len: 16,
        };
        tree.unpin(leaf);
        assert_eq!(tree.node_ref_count(leaf), 0);
    }

    #[test]
    fn gdn_checkpoints_respect_zdr_and_reclaim_on_invalidation() {
        let mut tree = RadixPrefixTree::new();
        let node = tree.insert_for_session(42, &[10, 20, 30, 40], 7);
        let snap = vec![1u8, 2, 3, 4, 5, 6, 7, 8];

        // Strict ZDR refuses both insert and lookup.
        assert!(!tree.insert_gdn_checkpoint(node, snap.clone(), false));
        assert_eq!(tree.get_gdn_checkpoint(node, false), None);

        // Standard mode with prefix caching allowed stores and hits cleanly.
        assert!(tree.insert_gdn_checkpoint(node, snap.clone(), true));
        assert_eq!(tree.get_gdn_checkpoint(node, true), Some(snap.as_slice()));
        assert_eq!(tree.get_gdn_checkpoint(node, false), None);

        // Session invalidation removes and zeroizes the attached checkpoint.
        tree.invalidate_session(42);
        assert_eq!(tree.get_gdn_checkpoint(node, true), None);
        assert!(tree.gdn_checkpoints.is_empty());
    }
}
