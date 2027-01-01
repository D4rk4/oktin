//! Multi-batch-size CUDA graph bucket planning, batch padding helpers, and shared-pool registry.
//!
//! Capturing buckets in descending order lets the largest batch size establish the shared
//! CUDA graph memory pool before smaller buckets reuse it (matching `nano-vllm`).

#[cfg(feature = "cuda")]
use std::ffi::c_void;

/// Default batch-size buckets for resident decode CUDA graph capture.
pub const DEFAULT_GRAPH_BUCKETS: &[usize] = &[1, 2, 4, 8];

/// Upper bound (4 KiB) for per-step async H2D metadata updates into fixed-address graph slots.
pub const FIXED_GRAPH_METADATA_BUDGET_BYTES: usize = 4096;

/// Default maximum paged KV blocks tracked per sequence in fixed-address graph metadata.
/// At `max_bs = 8`, `8 * (64 * 4 + 4 + 4) = 2,112 B <= 4,096 B`.
pub const DEFAULT_FIXED_MAX_BLOCKS_PER_SEQ: usize = 64;

/// Fixed-address device metadata layout for zero-recapture CUDA graph replay.
///
/// Each captured bucket graph binds fixed device pointers for `block_table`, `seq_lens`, and
/// `token_ids`. At decode step time, only this compact payload (<= 4 KiB) is updated via async
/// H2D copy; inactive slots point to `zero_page_block_id` (a read-only zero page) so padded
/// warps never perform out-of-bounds reads or force graph recapture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedGraphSlotLayout {
    pub max_bs: usize,
    pub max_blocks_per_seq: usize,
    pub zero_page_block_id: i32,
}

impl FixedGraphSlotLayout {
    pub fn new(max_bs: usize, max_blocks_per_seq: usize, zero_page_block_id: i32) -> Self {
        Self {
            max_bs: max_bs.max(1),
            max_blocks_per_seq: max_blocks_per_seq.max(1),
            zero_page_block_id,
        }
    }

    pub fn block_table_bytes(&self, bucket_bs: usize) -> usize {
        bucket_bs
            .saturating_mul(self.max_blocks_per_seq)
            .saturating_mul(std::mem::size_of::<i32>())
    }

    pub fn seq_lens_bytes(&self, bucket_bs: usize) -> usize {
        bucket_bs.saturating_mul(std::mem::size_of::<i32>())
    }

    pub fn token_ids_bytes(&self, bucket_bs: usize) -> usize {
        bucket_bs.saturating_mul(std::mem::size_of::<u32>())
    }

    /// Total H2D metadata bytes required to update a bucket of size `bucket_bs`.
    pub fn total_h2d_bytes(&self, bucket_bs: usize) -> usize {
        self.block_table_bytes(bucket_bs)
            .saturating_add(self.seq_lens_bytes(bucket_bs))
            .saturating_add(self.token_ids_bytes(bucket_bs))
    }

    /// Returns `true` when the worst-case `max_bs` metadata payload fits within the 4 KiB budget.
    pub fn within_h2d_budget(&self) -> bool {
        self.total_h2d_bytes(self.max_bs) <= FIXED_GRAPH_METADATA_BUDGET_BYTES
    }
}

/// Packed per-step host metadata ready for a single async H2D update into fixed GPU pointers
/// without recapturing the active bucket CUDA graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedGraphStepMetadata {
    pub bucket_bs: usize,
    pub active_bs: usize,
    pub max_blocks_per_seq: usize,
    pub block_table: Vec<i32>,
    pub seq_lens: Vec<i32>,
    pub token_ids: Vec<u32>,
}

impl FixedGraphStepMetadata {
    /// Total payload bytes for async H2D transfer into fixed device metadata buffers.
    pub fn h2d_bytes(&self) -> usize {
        self.block_table
            .len()
            .saturating_mul(std::mem::size_of::<i32>())
            .saturating_add(
                self.seq_lens
                    .len()
                    .saturating_mul(std::mem::size_of::<i32>()),
            )
            .saturating_add(
                self.token_ids
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
    }
}

/// Normalized, sorted set of positive batch-size buckets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphBucketPlan {
    buckets: Vec<usize>,
    max_bs: usize,
}

impl GraphBucketPlan {
    /// Builds a normalized bucket plan by dropping zeros, sorting ascending, and deduplicating.
    /// Falls back to `[1]` if no positive bucket remains.
    pub fn new(mut buckets: Vec<usize>) -> Self {
        buckets.retain(|&bs| bs > 0);
        buckets.sort_unstable();
        buckets.dedup();
        if buckets.is_empty() {
            buckets.push(1);
        }
        let max_bs = *buckets.last().expect("bucket plan is non-empty");
        Self { buckets, max_bs }
    }

    /// Returns the default plan (`[1, 2, 4, 8]`).
    pub fn default_plan() -> Self {
        Self::new(DEFAULT_GRAPH_BUCKETS.to_vec())
    }

    /// Returns the sorted ascending list of batch-size buckets.
    pub fn buckets(&self) -> &[usize] {
        &self.buckets
    }

    /// Returns the largest bucket batch size in the plan.
    pub fn max_bs(&self) -> usize {
        self.max_bs
    }

    /// Returns the smallest bucket `>= active_bs`, or `None` if `active_bs == 0` or
    /// `active_bs > self.max_bs`.
    pub fn select_bucket(&self, active_bs: usize) -> Option<usize> {
        if active_bs == 0 || active_bs > self.max_bs {
            return None;
        }
        self.buckets.iter().copied().find(|&bs| bs >= active_bs)
    }

    /// Returns buckets ordered from largest to smallest so the largest bucket sizes the
    /// shared scratch/graph pool first.
    pub fn capture_order_descending(&self) -> Vec<usize> {
        self.buckets.iter().copied().rev().collect()
    }
}

/// Copies up to `bucket_bs` active KV slot indices and pads remaining entries with `-1`.
pub fn pad_batch_slots(active_slots: &[i32], bucket_bs: usize) -> Vec<i32> {
    let mut padded = vec![-1i32; bucket_bs];
    let copy_len = active_slots.len().min(bucket_bs);
    padded[..copy_len].copy_from_slice(&active_slots[..copy_len]);
    padded
}

/// Copies up to `bucket_bs` active token IDs and pads remaining entries with `0`.
pub fn pad_batch_tokens(active_tokens: &[u32], bucket_bs: usize) -> Vec<u32> {
    let mut padded = vec![0u32; bucket_bs];
    let copy_len = active_tokens.len().min(bucket_bs);
    padded[..copy_len].copy_from_slice(&active_tokens[..copy_len]);
    padded
}

/// Copies up to `bucket_bs` active token positions and pads remaining entries with `0`.
pub fn pad_batch_positions(active_positions: &[i32], bucket_bs: usize) -> Vec<i32> {
    let mut padded = vec![0i32; bucket_bs];
    let copy_len = active_positions.len().min(bucket_bs);
    padded[..copy_len].copy_from_slice(&active_positions[..copy_len]);
    padded
}

/// Snapshot of bucket pool sizing, capture state, and execution counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphBucketPoolStats {
    pub bucket_count: usize,
    pub max_bs: usize,
    pub captured_buckets: usize,
    pub shared_scratch_bytes: usize,
    pub replays: u64,
    pub fallback_eager: u64,
    pub metadata_updates: u64,
    pub recaptures: u64,
    pub last_h2d_bytes: usize,
}

#[derive(Debug)]
struct BucketEntry {
    bs: usize,
    captured: bool,
    #[cfg(feature = "cuda")]
    graph: *mut c_void,
    #[cfg(feature = "cuda")]
    exec: *mut c_void,
}

impl BucketEntry {
    fn new(bs: usize) -> Self {
        Self {
            bs,
            captured: false,
            #[cfg(feature = "cuda")]
            graph: std::ptr::null_mut(),
            #[cfg(feature = "cuda")]
            exec: std::ptr::null_mut(),
        }
    }
}

/// Tracks multi-batch-size CUDA graph buckets sharing a single scratch pool sized to `max_bs`.
///
/// Works on both CPU-only builds and `--features cuda` builds. On CUDA builds, any non-null
/// graph/exec handles stored in the registry are released via `oktin_cuda_graph_destroy` on drop.
pub struct BatchedGraphBucketRegistry {
    plan: GraphBucketPlan,
    entries: Vec<BucketEntry>,
    shared_scratch_bytes: usize,
    slot_layout: FixedGraphSlotLayout,
    replays: u64,
    fallback_eager: u64,
    metadata_updates: u64,
    recaptures: u64,
    last_h2d_bytes: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for BatchedGraphBucketRegistry {}
#[cfg(feature = "cuda")]
unsafe impl Sync for BatchedGraphBucketRegistry {}

impl BatchedGraphBucketRegistry {
    /// Creates a registry for `plan` with shared scratch sized to `plan.max_bs() * elem_bytes_per_seq`.
    pub fn new(plan: GraphBucketPlan, elem_bytes_per_seq: usize) -> Self {
        let entries = plan
            .buckets()
            .iter()
            .copied()
            .map(BucketEntry::new)
            .collect();
        let shared_scratch_bytes = plan.max_bs().saturating_mul(elem_bytes_per_seq);
        let slot_layout =
            FixedGraphSlotLayout::new(plan.max_bs(), DEFAULT_FIXED_MAX_BLOCKS_PER_SEQ, 0);
        Self {
            plan,
            entries,
            shared_scratch_bytes,
            slot_layout,
            replays: 0,
            fallback_eager: 0,
            metadata_updates: 0,
            recaptures: 0,
            last_h2d_bytes: 0,
        }
    }

    /// Returns the bucket plan used by this registry.
    pub fn plan(&self) -> &GraphBucketPlan {
        &self.plan
    }

    /// Selects the smallest bucket `>= active_bs`, or records an eager fallback and returns `None`
    /// when `active_bs` cannot fit in any bucket (`0` or `> max_bs`).
    pub fn select_or_fallback(&mut self, active_bs: usize) -> Option<usize> {
        match self.plan.select_bucket(active_bs) {
            Some(bs) => Some(bs),
            None => {
                self.fallback_eager = self.fallback_eager.saturating_add(1);
                None
            }
        }
    }

    /// Returns the recommended capture order (largest bucket first to size the shared pool).
    pub fn capture_order_descending(&self) -> Vec<usize> {
        self.plan.capture_order_descending()
    }

    /// Marks bucket `bs` as captured. Returns `false` if `bs` is not in the plan.
    pub fn record_captured(&mut self, bs: usize) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.bs == bs) {
            entry.captured = true;
            true
        } else {
            false
        }
    }

    /// Records a CUDA graph replay for a captured bucket `bs`. Returns `false` if `bs` is not
    /// in the plan or has not been captured yet.
    pub fn record_replay(&mut self, bs: usize) -> bool {
        if self.entries.iter().any(|e| e.bs == bs && e.captured) {
            self.replays = self.replays.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Records an eager (non-graph) execution fallback.
    pub fn record_eager_fallback(&mut self) {
        self.fallback_eager = self.fallback_eager.saturating_add(1);
    }

    /// Returns whether bucket `bs` has been marked as captured.
    pub fn is_captured(&self, bs: usize) -> bool {
        self.entries.iter().any(|e| e.bs == bs && e.captured)
    }

    /// Stores opaque CUDA graph/exec handles for bucket `bs`, destroying any previously stored
    /// handles for that bucket first.
    ///
    /// # Safety
    /// Any non-null `graph` and `exec` pointers must be valid CUDA graph handles owned by the
    /// caller and safe to destroy later via `oktin_cuda_graph_destroy`.
    #[cfg(feature = "cuda")]
    pub unsafe fn attach_cuda_handles(
        &mut self,
        bs: usize,
        graph: *mut c_void,
        exec: *mut c_void,
    ) -> bool {
        let Some(entry) = self.entries.iter_mut().find(|e| e.bs == bs) else {
            return false;
        };
        if entry.graph == graph && entry.exec == exec {
            entry.captured = !graph.is_null() || !exec.is_null();
            return true;
        }
        if !entry.graph.is_null() || !entry.exec.is_null() {
            // SAFETY: Existing handles were attached under this method's ownership contract.
            let _ = unsafe { super::ffi::oktin_cuda_graph_destroy(entry.graph, entry.exec) };
        }
        entry.graph = graph;
        entry.exec = exec;
        entry.captured = !graph.is_null() || !exec.is_null();
        true
    }

    /// Returns the stored `(graph, exec)` handles for bucket `bs`, if present.
    #[cfg(feature = "cuda")]
    pub fn cuda_handles(&self, bs: usize) -> Option<(*mut c_void, *mut c_void)> {
        self.entries
            .iter()
            .find(|e| e.bs == bs)
            .map(|e| (e.graph, e.exec))
    }

    /// Returns the fixed-address metadata slot layout for zero-recapture graph replay.
    pub fn slot_layout(&self) -> FixedGraphSlotLayout {
        self.slot_layout
    }

    /// Packs `{block_table, seq_lens, token_ids}` into the smallest bucket `>= active_bs`
    /// using `zero_page_block_id` padding for inactive slots, advancing `metadata_updates`
    /// with zero graph recaptures. Returns `None` (recording an eager fallback) when
    /// `active_bs == 0`, `active_bs > max_bs`, or slice lengths disagree.
    pub fn stage_step_metadata(
        &mut self,
        active_token_ids: &[u32],
        active_seq_lens: &[i32],
        active_block_tables: &[&[i32]],
    ) -> Option<FixedGraphStepMetadata> {
        let active_bs = active_token_ids.len();
        if active_bs == 0
            || active_seq_lens.len() != active_bs
            || active_block_tables.len() != active_bs
        {
            self.fallback_eager = self.fallback_eager.saturating_add(1);
            return None;
        }
        let max_blocks = self.slot_layout.max_blocks_per_seq;
        if active_block_tables.iter().any(|b| b.len() > max_blocks) {
            self.fallback_eager = self.fallback_eager.saturating_add(1);
            return None;
        }
        let bucket_bs = self.select_or_fallback(active_bs)?;
        if self.slot_layout.total_h2d_bytes(bucket_bs) > FIXED_GRAPH_METADATA_BUDGET_BYTES {
            self.fallback_eager = self.fallback_eager.saturating_add(1);
            return None;
        }
        let zero_page = self.slot_layout.zero_page_block_id;

        let mut block_table = vec![zero_page; bucket_bs.saturating_mul(max_blocks)];
        for (row, blocks) in active_block_tables.iter().enumerate() {
            let dst_start = row * max_blocks;
            block_table[dst_start..dst_start + blocks.len()].copy_from_slice(blocks);
        }

        let seq_lens = pad_batch_positions(active_seq_lens, bucket_bs);
        let token_ids = pad_batch_tokens(active_token_ids, bucket_bs);

        let staged = FixedGraphStepMetadata {
            bucket_bs,
            active_bs,
            max_blocks_per_seq: max_blocks,
            block_table,
            seq_lens,
            token_ids,
        };
        self.metadata_updates = self.metadata_updates.saturating_add(1);
        self.last_h2d_bytes = staged.h2d_bytes();
        Some(staged)
    }

    /// Returns a snapshot of bucket pool sizing and execution counters.
    pub fn stats(&self) -> GraphBucketPoolStats {
        GraphBucketPoolStats {
            bucket_count: self.entries.len(),
            max_bs: self.plan.max_bs(),
            captured_buckets: self.entries.iter().filter(|e| e.captured).count(),
            shared_scratch_bytes: self.shared_scratch_bytes,
            replays: self.replays,
            fallback_eager: self.fallback_eager,
            metadata_updates: self.metadata_updates,
            recaptures: self.recaptures,
            last_h2d_bytes: self.last_h2d_bytes,
        }
    }
}

impl Drop for BatchedGraphBucketRegistry {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        for entry in &mut self.entries {
            if !entry.graph.is_null() || !entry.exec.is_null() {
                // SAFETY: Handles are owned by this registry and destroyed once before nulling.
                unsafe {
                    let _ = super::ffi::oktin_cuda_graph_destroy(entry.graph, entry.exec);
                }
                entry.graph = std::ptr::null_mut();
                entry.exec = std::ptr::null_mut();
            }
            entry.captured = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_plan_matches_expected_buckets() {
        let plan = GraphBucketPlan::default_plan();
        assert_eq!(plan.buckets(), DEFAULT_GRAPH_BUCKETS);
        assert_eq!(plan.buckets(), &[1, 2, 4, 8]);
        assert_eq!(plan.max_bs(), 8);
    }

    #[test]
    fn plan_sorts_dedups_drops_zero_and_falls_back_when_empty() {
        let plan = GraphBucketPlan::new(vec![8, 2, 0, 4, 2, 1, 8, 0]);
        assert_eq!(plan.buckets(), &[1, 2, 4, 8]);
        assert_eq!(plan.max_bs(), 8);

        let empty = GraphBucketPlan::new(vec![]);
        assert_eq!(empty.buckets(), &[1]);
        assert_eq!(empty.max_bs(), 1);

        let only_zeros = GraphBucketPlan::new(vec![0, 0, 0]);
        assert_eq!(only_zeros.buckets(), &[1]);
        assert_eq!(only_zeros.max_bs(), 1);
    }

    #[test]
    fn select_bucket_boundary_cases() {
        let plan = GraphBucketPlan::default_plan();
        assert_eq!(plan.select_bucket(0), None);
        assert_eq!(plan.select_bucket(1), Some(1));
        assert_eq!(plan.select_bucket(2), Some(2));
        assert_eq!(plan.select_bucket(3), Some(4));
        assert_eq!(plan.select_bucket(4), Some(4));
        assert_eq!(plan.select_bucket(5), Some(8));
        assert_eq!(plan.select_bucket(8), Some(8));
        assert_eq!(plan.select_bucket(9), None);
    }

    #[test]
    fn capture_order_is_descending() {
        let plan = GraphBucketPlan::new(vec![2, 16, 1, 4]);
        assert_eq!(plan.capture_order_descending(), vec![16, 4, 2, 1]);

        let reg = BatchedGraphBucketRegistry::new(plan, 128);
        assert_eq!(reg.capture_order_descending(), vec![16, 4, 2, 1]);
    }

    #[test]
    fn padding_helpers_pad_and_truncate_correctly() {
        assert_eq!(pad_batch_slots(&[3, 7], 4), vec![3, 7, -1, -1]);
        assert_eq!(pad_batch_slots(&[3, 7, 1, 9], 4), vec![3, 7, 1, 9]);
        assert_eq!(pad_batch_slots(&[3, 7, 1, 9, 5], 4), vec![3, 7, 1, 9]);
        assert_eq!(pad_batch_slots(&[3, 7], 0), Vec::<i32>::new());

        assert_eq!(pad_batch_tokens(&[11, 22], 4), vec![11, 22, 0, 0]);
        assert_eq!(pad_batch_tokens(&[11, 22, 33, 44], 4), vec![11, 22, 33, 44]);
        assert_eq!(pad_batch_tokens(&[11, 22, 33], 2), vec![11, 22]);

        assert_eq!(pad_batch_positions(&[5, 12], 4), vec![5, 12, 0, 0]);
        assert_eq!(
            pad_batch_positions(&[5, 12, 19, 25], 4),
            vec![5, 12, 19, 25]
        );
        assert_eq!(pad_batch_positions(&[5, 12, 19], 2), vec![5, 12]);
    }

    #[test]
    fn shared_scratch_sizing_and_overflow_safety() {
        let reg = BatchedGraphBucketRegistry::new(GraphBucketPlan::default_plan(), 4096);
        assert_eq!(reg.stats().shared_scratch_bytes, 8 * 4096);

        let huge = BatchedGraphBucketRegistry::new(GraphBucketPlan::new(vec![4]), usize::MAX);
        assert_eq!(huge.stats().shared_scratch_bytes, usize::MAX);
    }

    #[test]
    fn registry_capture_replay_and_fallback_counters() {
        let mut reg = BatchedGraphBucketRegistry::new(GraphBucketPlan::default_plan(), 256);
        assert_eq!(
            reg.stats(),
            GraphBucketPoolStats {
                bucket_count: 4,
                max_bs: 8,
                captured_buckets: 0,
                shared_scratch_bytes: 8 * 256,
                replays: 0,
                fallback_eager: 0,
                metadata_updates: 0,
                recaptures: 0,
                last_h2d_bytes: 0,
            }
        );

        // Out-of-range active batch sizes trigger eager fallback.
        assert_eq!(reg.select_or_fallback(0), None);
        assert_eq!(reg.select_or_fallback(9), None);
        assert_eq!(reg.select_or_fallback(3), Some(4));
        assert_eq!(reg.stats().fallback_eager, 2);

        // Uncaptured or unknown buckets do not increment replay count.
        assert!(!reg.record_replay(4));
        assert!(!reg.record_replay(3));
        assert!(!reg.record_captured(3));

        // Capture buckets in descending order and record replays.
        assert!(reg.record_captured(8));
        assert!(reg.record_captured(4));
        assert!(reg.is_captured(8));
        assert!(!reg.is_captured(2));
        assert!(reg.record_replay(4));
        assert!(reg.record_replay(8));
        reg.record_eager_fallback();

        assert_eq!(
            reg.stats(),
            GraphBucketPoolStats {
                bucket_count: 4,
                max_bs: 8,
                captured_buckets: 2,
                shared_scratch_bytes: 8 * 256,
                replays: 2,
                fallback_eager: 3,
                metadata_updates: 0,
                recaptures: 0,
                last_h2d_bytes: 0,
            }
        );
    }

    #[test]
    fn registry_drop_is_safe_with_null_handles() {
        let mut reg = BatchedGraphBucketRegistry::new(GraphBucketPlan::default_plan(), 64);
        assert!(reg.record_captured(8));
        #[cfg(feature = "cuda")]
        assert_eq!(
            reg.cuda_handles(8),
            Some((std::ptr::null_mut(), std::ptr::null_mut()))
        );
        drop(reg);
    }

    #[test]
    fn fixed_slot_layout_within_4kib_h2d_budget() {
        let reg = BatchedGraphBucketRegistry::new(GraphBucketPlan::default_plan(), 512);
        let layout = reg.slot_layout();
        assert_eq!(layout.max_bs, 8);
        assert_eq!(layout.max_blocks_per_seq, DEFAULT_FIXED_MAX_BLOCKS_PER_SEQ);
        assert!(layout.within_h2d_budget());
        assert!(layout.total_h2d_bytes(8) <= FIXED_GRAPH_METADATA_BUDGET_BYTES);
    }

    #[test]
    fn zero_recapture_step_metadata_staging_across_all_4_buckets() {
        let mut reg = BatchedGraphBucketRegistry::new(GraphBucketPlan::default_plan(), 512);
        for bs in reg.capture_order_descending() {
            assert!(reg.record_captured(bs));
        }

        let s1 = reg
            .stage_step_metadata(&[101], &[32], &[&[3, 7]])
            .expect("bucket 1");
        assert_eq!(s1.bucket_bs, 1);
        assert_eq!(s1.active_bs, 1);
        assert_eq!(s1.block_table[0], 3);
        assert_eq!(s1.block_table[1], 7);
        assert_eq!(s1.block_table[2], 0);
        assert!(s1.h2d_bytes() <= FIXED_GRAPH_METADATA_BUDGET_BYTES);
        assert!(reg.record_replay(s1.bucket_bs));

        let s3 = reg
            .stage_step_metadata(&[10, 20, 30], &[16, 48, 64], &[&[1], &[2, 3], &[4, 5, 6]])
            .expect("bucket 4");
        assert_eq!(s3.bucket_bs, 4);
        assert_eq!(s3.active_bs, 3);
        assert_eq!(s3.seq_lens, vec![16, 48, 64, 0]);
        assert_eq!(s3.token_ids, vec![10, 20, 30, 0]);
        let row3_start = 3 * s3.max_blocks_per_seq;
        assert!(
            s3.block_table[row3_start..row3_start + s3.max_blocks_per_seq]
                .iter()
                .all(|&b| b == 0)
        );
        assert!(s3.h2d_bytes() <= FIXED_GRAPH_METADATA_BUDGET_BYTES);
        assert!(reg.record_replay(s3.bucket_bs));

        let b5_rows: [&[i32]; 5] = [&[1], &[2], &[3], &[4], &[5]];
        let s5 = reg
            .stage_step_metadata(&[1, 2, 3, 4, 5], &[8, 9, 10, 11, 12], &b5_rows)
            .expect("bucket 8");
        assert_eq!(s5.bucket_bs, 8);
        assert!(s5.h2d_bytes() <= FIXED_GRAPH_METADATA_BUDGET_BYTES);
        assert!(reg.record_replay(s5.bucket_bs));

        assert!(
            reg.stage_step_metadata(&[1, 2], &[8], &[&[1], &[2]])
                .is_none()
        );

        let st = reg.stats();
        assert_eq!(st.captured_buckets, 4);
        assert_eq!(st.replays, 3);
        assert_eq!(st.metadata_updates, 3);
        assert_eq!(st.recaptures, 0);
        assert_eq!(st.fallback_eager, 1);
        assert!(st.last_h2d_bytes <= FIXED_GRAPH_METADATA_BUDGET_BYTES);
    }

    #[test]
    fn stage_step_metadata_rejects_block_overflow_and_over_4kib_budget() {
        let mut reg = BatchedGraphBucketRegistry::new(GraphBucketPlan::default_plan(), 512);
        let too_many_blocks = vec![1i32; DEFAULT_FIXED_MAX_BLOCKS_PER_SEQ + 1];
        assert!(
            reg.stage_step_metadata(&[7], &[1024], &[too_many_blocks.as_slice()])
                .is_none()
        );
        assert_eq!(reg.stats().fallback_eager, 1);

        let mut big = BatchedGraphBucketRegistry::new(GraphBucketPlan::new(vec![1, 16]), 512);
        assert!(!big.slot_layout().within_h2d_budget());
        let toks = vec![1u32; 9];
        let lens = vec![16i32; 9];
        let row = [1i32];
        let tables = vec![row.as_slice(); 9];
        assert!(big.stage_step_metadata(&toks, &lens, &tables).is_none());
        assert_eq!(big.stats().fallback_eager, 1);
    }
}
