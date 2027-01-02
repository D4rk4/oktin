//! Sparse MoE expert offloader (`MoE-Infinity` EAM prefetch + `HOBBIT` mixed-precision cache)
//! with `ByteBudgetedMoePool`, shared-expert pinning, real `Q2_I64` compact fallback,
//! `TrimLevel`-driven eviction, routing-entropy guard, and zero-cost bypass on dense models.

use oktin_hw::governor::TrimLevel;
use oktin_quant::quant_ladder::{LADDER_GROUP_SIZE, QuantTier, dequantize_block, quantize_block};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertPrecision {
    PrimaryQ4,
    CompactQ2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: usize,
    pub expert_id: usize,
}

#[derive(Debug, Clone)]
struct CachedExpert {
    precision: ExpertPrecision,
    hits: u64,
    last_step: u64,
}

#[derive(Debug, Clone)]
struct ExpertSlot {
    key: ExpertKey,
    bytes: usize,
    precision: ExpertPrecision,
    hits: u64,
    last_step: u64,
    avg_gate_weight: f32,
}

/// Two-pool byte-budgeted MoE cache separating pinned `permanent_homes` (shared experts $K_s$)
/// from direct-admission `copy_slots` (`homes_too = false` so cold misses never evict homes).
#[derive(Debug)]
pub struct ByteBudgetedMoePool {
    budget_bytes: usize,
    used_bytes: usize,
    permanent_homes: HashSet<ExpertKey>,
    copy_slots: VecDeque<ExpertSlot>,
    borrowed_tail_bytes: usize,
}

impl ByteBudgetedMoePool {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes: budget_bytes.max(1),
            used_bytes: 0,
            permanent_homes: HashSet::new(),
            copy_slots: VecDeque::new(),
            borrowed_tail_bytes: 0,
        }
    }

    pub fn effective_budget(&self) -> usize {
        self.budget_bytes.saturating_add(self.borrowed_tail_bytes)
    }

    pub fn borrow_tail(&mut self, tail_bytes: usize) {
        self.borrowed_tail_bytes = tail_bytes;
    }

    pub fn release_tail(&mut self) -> usize {
        self.borrowed_tail_bytes = 0;
        let cap = self.effective_budget();
        let mut evicted = 0usize;
        while self.used_bytes > cap {
            if !self.evict_one() {
                break;
            }
            evicted += 1;
        }
        evicted
    }

    /// Permanently pins a shared or hot expert outside the `copy_slots` eviction ring.
    pub fn pin_home(&mut self, key: ExpertKey, bytes: usize) {
        if self.permanent_homes.insert(key) {
            // If it previously lived in copy_slots, promote it without double-counting bytes.
            if let Some(pos) = self.copy_slots.iter().position(|s| s.key == key)
                && let Some(removed) = self.copy_slots.remove(pos)
            {
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            }
            self.used_bytes = self.used_bytes.saturating_add(bytes);
        }
    }

    pub fn is_pinned(&self, key: &ExpertKey) -> bool {
        self.permanent_homes.contains(key)
    }

    pub fn permanent_home_count(&self) -> usize {
        self.permanent_homes.len()
    }

    pub fn copy_slot_count(&self) -> usize {
        self.copy_slots.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Direct admission into `copy_slots` (`homes_too = false`: never evicts `permanent_homes`).
    pub fn admit_copy(
        &mut self,
        key: ExpertKey,
        bytes: usize,
        step: u64,
        gate_weight: f32,
        precision: ExpertPrecision,
    ) -> bool {
        if self.permanent_homes.contains(&key) {
            return true;
        }
        if let Some(slot) = self.copy_slots.iter_mut().find(|s| s.key == key) {
            slot.hits = slot.hits.saturating_add(1);
            slot.last_step = step;
            slot.avg_gate_weight = slot.avg_gate_weight * 0.8 + gate_weight * 0.2;
            slot.precision = precision;
            return true;
        }
        let cap = self.effective_budget();
        while self.used_bytes.saturating_add(bytes) > cap {
            if !self.evict_one() {
                break;
            }
        }
        self.copy_slots.push_back(ExpertSlot {
            key,
            bytes,
            precision,
            hits: 1,
            last_step: step,
            avg_gate_weight: gate_weight,
        });
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        true
    }

    /// Evicts one slot from `copy_slots` using composite score `(hits, last_step, avg_gate_weight, bytes)`.
    /// Never touches `permanent_homes`.
    pub fn evict_one(&mut self) -> bool {
        let victim_idx = self
            .copy_slots
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.hits
                    .cmp(&b.hits)
                    .then_with(|| a.last_step.cmp(&b.last_step))
                    .then_with(|| a.avg_gate_weight.total_cmp(&b.avg_gate_weight))
                    .then_with(|| b.bytes.cmp(&a.bytes))
            })
            .map(|(idx, _)| idx);
        if let Some(idx) = victim_idx
            && let Some(removed) = self.copy_slots.remove(idx)
        {
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            true
        } else {
            false
        }
    }

    /// Applies `TrimLevel` pressure to the byte budget, evicting only `copy_slots`.
    pub fn apply_trim(&mut self, trim_level: TrimLevel) -> usize {
        let base = self.effective_budget();
        let target_bytes = match trim_level {
            TrimLevel::L0Normal | TrimLevel::L1ShrinkScratch => base,
            TrimLevel::L2EvictColdKv => (base * 3) / 4,
            TrimLevel::L3DowngradeOrUnload => base / 2,
            TrimLevel::L4RejectNew => (base / 4).max(1),
        };
        let mut evicted = 0usize;
        while self.used_bytes > target_bytes {
            if !self.evict_one() {
                break;
            }
            evicted += 1;
        }
        evicted
    }

    pub fn clear_and_shrink(&mut self) {
        self.copy_slots.clear();
        self.copy_slots.shrink_to_fit();
        self.permanent_homes.clear();
        self.permanent_homes.shrink_to_fit();
        self.used_bytes = 0;
        self.borrowed_tail_bytes = 0;
    }
}

/// Packs `f32` weights into real `Q2_I64` blocks (`18` bytes per `64` weights) for HOBBIT fallback.
pub fn pack_compact_q2_blocks(weights: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(weights.len().div_ceil(LADDER_GROUP_SIZE) * 18);
    for chunk in weights.chunks(LADDER_GROUP_SIZE) {
        let mut buf = [0.0f32; LADDER_GROUP_SIZE];
        buf[..chunk.len()].copy_from_slice(chunk);
        out.extend_from_slice(&quantize_block(QuantTier::Q2I64, &buf));
    }
    out
}

/// Unpacks real `Q2_I64` blocks back to `out_len` `f32` values.
pub fn unpack_compact_q2_blocks(blocks: &[u8], out_len: usize) -> Option<Vec<f32>> {
    let block_bytes = QuantTier::Q2I64.block_bytes();
    let mut out = Vec::with_capacity(out_len);
    for chunk in blocks.chunks_exact(block_bytes) {
        let vals = dequantize_block(QuantTier::Q2I64, chunk)?;
        let remain = out_len.saturating_sub(out.len());
        if remain == 0 {
            break;
        }
        out.extend_from_slice(&vals[..remain.min(LADDER_GROUP_SIZE)]);
    }
    if out.len() < out_len {
        return None;
    }
    Some(out)
}

/// Expert Activation Matrix (EAM) + HOBBIT mixed-precision residency tracker.
#[derive(Debug)]
pub struct MoeExpertCache {
    is_moe: bool,
    max_resident: usize,
    step: u64,
    eam_scores: HashMap<ExpertKey, f32>,
    resident: HashMap<ExpertKey, CachedExpert>,
    pool: ByteBudgetedMoePool,
    compact_q2_buffers: HashMap<ExpertKey, Vec<u8>>,
    prewarm_bytes: usize,
    history_allowed: bool,
    route_counts: HashMap<ExpertKey, u64>,
    #[cfg(test)]
    pub(crate) last_prewarm_bytes: usize,
}

impl Drop for MoeExpertCache {
    fn drop(&mut self) {
        if !self.history_allowed {
            self.eam_scores.clear();
            self.route_counts.clear();
            self.compact_q2_buffers.clear();
            self.pool.clear_and_shrink();
        }
    }
}

impl MoeExpertCache {
    pub fn new(is_moe: bool, max_resident: usize) -> Self {
        let cap = max_resident.max(1);
        Self {
            is_moe,
            max_resident: cap,
            step: 0,
            eam_scores: HashMap::new(),
            resident: HashMap::new(),
            pool: ByteBudgetedMoePool::new(cap),
            compact_q2_buffers: HashMap::new(),
            prewarm_bytes: 0,
            history_allowed: true,
            route_counts: HashMap::new(),
            #[cfg(test)]
            last_prewarm_bytes: 0,
        }
    }

    /// Creates a cache backed by an explicit byte budget for `ByteBudgetedMoePool`.
    pub fn with_byte_budget(is_moe: bool, max_resident: usize, budget_bytes: usize) -> Self {
        let mut cache = Self::new(is_moe, max_resident);
        cache.pool = ByteBudgetedMoePool::new(budget_bytes);
        cache
    }

    /// Returns a shared reference to the underlying two-pool byte-budgeted tracker.
    pub fn pool(&self) -> &ByteBudgetedMoePool {
        &self.pool
    }

    /// Returns a mutable reference to the underlying two-pool byte-budgeted tracker.
    pub fn pool_mut(&mut self) -> &mut ByteBudgetedMoePool {
        &mut self.pool
    }

    /// Pins a shared expert (`K_s`) outside eviction.
    pub fn pin_shared_expert(&mut self, layer: usize, expert_id: usize, expert_bytes: usize) {
        if !self.is_moe {
            return;
        }
        self.pool
            .pin_home(ExpertKey { layer, expert_id }, expert_bytes.max(1));
    }

    /// Stores a real `Q2_I64` fallback buffer for an expert key.
    pub fn store_compact_q2(&mut self, key: ExpertKey, blocks: Vec<u8>) {
        if !self.is_moe || !self.history_allowed {
            return;
        }
        self.compact_q2_buffers.insert(key, blocks);
    }

    /// Retrieves a stored `Q2_I64` fallback buffer for an expert key.
    pub fn compact_q2(&self, key: &ExpertKey) -> Option<&[u8]> {
        self.compact_q2_buffers.get(key).map(Vec::as_slice)
    }

    /// Returns `true` when the active model is dense and MoE caching should be bypassed.
    pub fn is_bypassed(&self) -> bool {
        !self.is_moe
    }

    /// Selects primary (`Q4`) vs compact (`Q2`) precision using HOBBIT gate-weight & TrimLevel rules.
    pub fn select_precision(&self, gate_weight: f32, trim_level: TrimLevel) -> ExpertPrecision {
        self.select_precision_for_topk(gate_weight, trim_level, 2)
    }

    /// Selects precision with `top_k == 1` Switch-Transformer (`P-048`) protection:
    /// single-routed tokens never downgrade to `CompactQ2`.
    pub fn select_precision_for_topk(
        &self,
        gate_weight: f32,
        trim_level: TrimLevel,
        top_k: usize,
    ) -> ExpertPrecision {
        if top_k <= 1 {
            return ExpertPrecision::PrimaryQ4;
        }
        if trim_level >= TrimLevel::L2EvictColdKv || gate_weight < 0.25 {
            ExpertPrecision::CompactQ2
        } else {
            ExpertPrecision::PrimaryQ4
        }
    }

    /// Records expert activation into EAM and loads/updates the expert cache.
    pub fn record_activation(
        &mut self,
        layer: usize,
        expert_id: usize,
        gate_weight: f32,
        trim_level: TrimLevel,
    ) -> Option<ExpertPrecision> {
        self.record_activation_topk(layer, expert_id, gate_weight, trim_level, 2, 1)
    }

    /// Records activation with explicit `top_k` (`P-048`) and `expert_bytes` accounting.
    pub fn record_activation_topk(
        &mut self,
        layer: usize,
        expert_id: usize,
        gate_weight: f32,
        trim_level: TrimLevel,
        top_k: usize,
        expert_bytes: usize,
    ) -> Option<ExpertPrecision> {
        if !self.is_moe || !self.history_allowed {
            return None;
        }
        self.step = self.step.saturating_add(1);
        let key = ExpertKey { layer, expert_id };
        if self.prewarm_bytes > 0 && trim_level == TrimLevel::L0Normal {
            let count = self.route_counts.entry(key).or_default();
            *count = count.saturating_add(1);
        }
        let prev = self.eam_scores.get(&key).copied().unwrap_or(0.0);
        self.eam_scores.insert(key, prev * 0.9 + gate_weight);

        let precision = self.select_precision_for_topk(gate_weight, trim_level, top_k);
        if !self.resident.contains_key(&key)
            && !self.pool.is_pinned(&key)
            && self.resident.len() >= self.max_resident
        {
            self.evict_one();
        }
        let step = self.step;
        self.pool
            .admit_copy(key, expert_bytes.max(1), step, gate_weight, precision);
        self.resident
            .entry(key)
            .and_modify(|e| {
                e.hits += 1;
                e.last_step = step;
                e.precision = precision;
            })
            .or_insert(CachedExpert {
                precision,
                hits: 1,
                last_step: step,
            });
        Some(precision)
    }

    /// Computes Shannon entropy of current `eam_scores` routing distribution (`CR-02`).
    pub fn routing_entropy(&self) -> f32 {
        let total: f32 = self.eam_scores.values().copied().filter(|&v| v > 0.0).sum();
        if total <= f32::EPSILON {
            return 0.0;
        }
        self.eam_scores
            .values()
            .copied()
            .filter(|&v| v > 0.0)
            .map(|v| {
                let p = v / total;
                -p * p.ln()
            })
            .sum()
    }

    /// Returns `true` when auxiliary-loss-free routing is nearly uniform (`H > 0.9 * ln(N)`),
    /// signaling that speculative prefetch should be throttled (`CR-02`).
    pub fn should_throttle_prefetch(&self, num_experts: usize) -> bool {
        if num_experts <= 1 {
            return false;
        }
        let max_entropy = (num_experts as f32).ln();
        self.routing_entropy() > 0.9 * max_entropy
    }

    /// Predicts top-`k` next-layer experts to prefetch based on EAM history.
    pub fn predict_prefetch(&self, next_layer: usize, top_k: usize) -> Vec<usize> {
        if !self.is_moe || top_k == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(usize, f32)> = self
            .eam_scores
            .iter()
            .filter(|(k, _)| k.layer == next_layer)
            .map(|(k, &score)| (k.expert_id, score))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        candidates
            .into_iter()
            .take(top_k)
            .map(|(id, _)| id)
            .collect()
    }

    /// Configures the page-touch budget and whether request-derived history may
    /// be retained. Disallowing history immediately clears all routing state.
    pub(crate) fn configure_prewarm(&mut self, budget: usize, history_allowed: bool) {
        self.history_allowed = history_allowed;
        self.prewarm_bytes = if self.is_moe && history_allowed {
            budget
        } else {
            0
        };
        if !history_allowed {
            self.eam_scores.clear();
            self.eam_scores.shrink_to_fit();
            self.resident.clear();
            self.resident.shrink_to_fit();
            self.compact_q2_buffers.clear();
            self.compact_q2_buffers.shrink_to_fit();
            self.pool.clear_and_shrink();
            self.step = 0;
        }
        if self.prewarm_bytes == 0 {
            self.route_counts.clear();
            self.route_counts.shrink_to_fit();
        }
        #[cfg(test)]
        {
            self.last_prewarm_bytes = 0;
        }
    }

    /// Most frequently routed experts, with deterministic tie breaking.
    pub(crate) fn hot_experts(&self) -> Vec<ExpertKey> {
        let mut counts: Vec<_> = self
            .route_counts
            .iter()
            .map(|(&key, &count)| (key, count))
            .collect();
        counts.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.0.layer.cmp(&b.0.layer))
                .then_with(|| a.0.expert_id.cmp(&b.0.expert_id))
        });
        counts.into_iter().map(|(key, _)| key).collect()
    }

    pub(crate) fn prewarm_configured(&self) -> bool {
        self.prewarm_bytes > 0 && self.history_allowed
    }

    pub(crate) fn seed_frequency(&mut self, key: ExpertKey, count: u64) -> bool {
        if !self.prewarm_configured() || count == 0 {
            return false;
        }
        let current = self.route_counts.entry(key).or_default();
        *current = current.saturating_add(count);
        true
    }

    /// A trim event or insufficient RAM headroom disables prewarming for this step.
    pub(crate) fn prewarm_budget(&self, trim: TrimLevel, available_mb: u64) -> usize {
        let requested_mb = (self.prewarm_bytes as u64).div_ceil(1024 * 1024);
        let required_mb = 1024u64.saturating_add(requested_mb.saturating_mul(2));
        if !self.history_allowed
            || trim != TrimLevel::L0Normal
            || available_mb == u64::MAX
            || available_mb < required_mb
        {
            0
        } else {
            self.prewarm_bytes
        }
    }

    /// Shrinks resident expert pool under OS memory pressure (`TrimLevel`).
    pub fn apply_trim(&mut self, trim_level: TrimLevel) -> usize {
        if !self.is_moe {
            return 0;
        }
        if trim_level >= TrimLevel::L2EvictColdKv {
            self.route_counts.clear();
            self.route_counts.shrink_to_fit();
        }
        let target_cap = match trim_level {
            TrimLevel::L0Normal | TrimLevel::L1ShrinkScratch => self.max_resident,
            TrimLevel::L2EvictColdKv => (self.max_resident * 3) / 4,
            TrimLevel::L3DowngradeOrUnload => self.max_resident / 2,
            TrimLevel::L4RejectNew => (self.max_resident / 4).max(1),
        };
        let mut evicted = 0usize;
        while self.resident.len() > target_cap {
            if !self.evict_one() {
                break;
            }
            evicted += 1;
        }
        let _ = self.pool.apply_trim(trim_level);
        evicted
    }

    fn evict_one(&mut self) -> bool {
        let victim = self
            .resident
            .iter()
            .filter(|(k, _)| !self.pool.is_pinned(k))
            .min_by_key(|(_, v)| (v.hits, v.last_step))
            .map(|(&k, _)| k);
        if let Some(k) = victim {
            self.resident.remove(&k);
            self.compact_q2_buffers.remove(&k);
            true
        } else {
            false
        }
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_bypass_and_sparse_moe_eam_hobbit() {
        let mut dense = MoeExpertCache::new(false, 8);
        assert!(dense.is_bypassed());
        assert!(
            dense
                .record_activation(0, 1, 0.9, TrimLevel::L0Normal)
                .is_none()
        );
        assert!(dense.predict_prefetch(1, 2).is_empty());

        let mut moe = MoeExpertCache::new(true, 4);
        assert!(!moe.is_bypassed());
        assert_eq!(
            moe.record_activation(1, 3, 0.85, TrimLevel::L0Normal),
            Some(ExpertPrecision::PrimaryQ4)
        );
        assert_eq!(
            moe.record_activation(1, 7, 0.15, TrimLevel::L0Normal),
            Some(ExpertPrecision::CompactQ2)
        );
        moe.record_activation(2, 5, 0.9, TrimLevel::L0Normal);
        moe.record_activation(2, 6, 0.8, TrimLevel::L0Normal);
        assert_eq!(moe.resident_count(), 4);
        assert_eq!(moe.predict_prefetch(1, 2), vec![3, 7]);

        let evicted = moe.apply_trim(TrimLevel::L4RejectNew);
        assert!(evicted >= 3);
        assert_eq!(moe.resident_count(), 1);
    }

    #[test]
    fn prewarm_uses_opt_in_frequency_and_stops_under_pressure_or_zdr() {
        let mut cache = MoeExpertCache::new(true, 8);
        cache.record_activation(0, 0, 0.5, TrimLevel::L0Normal);
        assert!(cache.hot_experts().is_empty());
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 8192), 0);

        cache.configure_prewarm(1024 * 1024, true);
        cache.record_activation(1, 3, 0.1, TrimLevel::L0Normal);
        cache.record_activation(0, 2, 0.9, TrimLevel::L0Normal);
        cache.record_activation(1, 3, 0.1, TrimLevel::L0Normal);
        assert_eq!(
            cache.hot_experts()[0],
            ExpertKey {
                layer: 1,
                expert_id: 3
            }
        );
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 8192), 1024 * 1024);
        assert_eq!(cache.prewarm_budget(TrimLevel::L1ShrinkScratch, 8192), 0);
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 512), 0);

        cache.configure_prewarm(1024 * 1024, false);
        assert!(cache.hot_experts().is_empty());
        assert!(cache.eam_scores.is_empty());
        assert!(cache.compact_q2_buffers.is_empty());
        assert_eq!(cache.resident_count(), 0);
        assert_eq!(cache.pool().copy_slot_count(), 0);
        cache.record_activation(0, 1, 1.0, TrimLevel::L0Normal);
        assert!(cache.eam_scores.is_empty());
        assert_eq!(cache.prewarm_budget(TrimLevel::L0Normal, 8192), 0);
    }

    #[test]
    fn trim_levels_bound_residency_and_drop_prewarm_history() {
        let mut cache = MoeExpertCache::new(true, 8);
        cache.configure_prewarm(4096, true);
        for id in 0..8 {
            cache.record_activation(0, id, 0.5, TrimLevel::L0Normal);
        }
        assert_eq!(cache.apply_trim(TrimLevel::L1ShrinkScratch), 0);
        assert_eq!(cache.apply_trim(TrimLevel::L2EvictColdKv), 2);
        assert!(cache.hot_experts().is_empty());
        assert_eq!(cache.apply_trim(TrimLevel::L3DowngradeOrUnload), 2);
        assert_eq!(cache.apply_trim(TrimLevel::L4RejectNew), 2);
        assert_eq!(cache.apply_trim(TrimLevel::L0Normal), 0);
        assert_eq!(cache.resident_count(), 2);
    }

    #[test]
    fn byte_budgeted_pool_never_evicts_permanent_homes_and_borrows_tail() {
        let mut pool = ByteBudgetedMoePool::new(100);
        let shared = ExpertKey {
            layer: 0,
            expert_id: 0,
        };
        pool.pin_home(shared, 40);
        assert!(pool.is_pinned(&shared));

        for id in 1..=5 {
            pool.admit_copy(
                ExpertKey {
                    layer: 0,
                    expert_id: id,
                },
                30,
                id as u64,
                0.5,
                ExpertPrecision::PrimaryQ4,
            );
        }
        assert!(pool.is_pinned(&shared));
        assert_eq!(pool.permanent_home_count(), 1);
        assert!(pool.used_bytes() <= 100);

        pool.borrow_tail(60);
        assert_eq!(pool.effective_budget(), 160);
        for id in 6..=7 {
            pool.admit_copy(
                ExpertKey {
                    layer: 0,
                    expert_id: id,
                },
                30,
                id as u64,
                0.7,
                ExpertPrecision::PrimaryQ4,
            );
        }
        let evicted = pool.release_tail();
        assert!(evicted >= 2);
        assert!(pool.is_pinned(&shared));
        assert!(pool.used_bytes() <= 100);

        pool.apply_trim(TrimLevel::L4RejectNew);
        assert!(pool.is_pinned(&shared));
    }

    #[test]
    fn topk_one_never_downgrades_and_q2_i64_roundtrips() {
        let cache = MoeExpertCache::new(true, 4);
        assert_eq!(
            cache.select_precision_for_topk(0.05, TrimLevel::L4RejectNew, 1),
            ExpertPrecision::PrimaryQ4
        );
        assert_eq!(
            cache.select_precision_for_topk(0.05, TrimLevel::L0Normal, 2),
            ExpertPrecision::CompactQ2
        );

        let weights: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.01).collect();
        let packed = pack_compact_q2_blocks(&weights);
        assert_eq!(packed.len(), 36); // 2 * 18 bytes
        let unpacked = unpack_compact_q2_blocks(&packed, weights.len()).expect("valid q2 blocks");
        assert_eq!(unpacked.len(), weights.len());
        let max_err = weights
            .iter()
            .zip(&unpacked)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.35, "Q2_I64 max_err too high: {max_err}");
    }

    #[test]
    fn routing_entropy_guard_detects_uniform_aux_loss_free_drift() {
        let mut cache = MoeExpertCache::new(true, 8);
        for id in 0..8 {
            cache.record_activation(0, id, 0.5, TrimLevel::L0Normal);
        }
        assert!(cache.should_throttle_prefetch(8));

        let mut skewed = MoeExpertCache::new(true, 8);
        for _ in 0..10 {
            skewed.record_activation(0, 0, 1.0, TrimLevel::L0Normal);
        }
        assert!(!skewed.should_throttle_prefetch(8));
    }
}
