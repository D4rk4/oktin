//! Chunked-prefill and preemption-safe continuous-batching scheduler.
//!
//! Tracks token-level KV block ownership across waiting (prefill) and running
//! (decode) sequences with:
//! - Prefill priority and chunked prefill bounded by `max_num_batched_tokens`
//! - LIFO preemption of the most-recently-added running sequence when decode
//!   exhausts free KV blocks
//! - Guaranteed block reclamation on completion, preemption, and cancellation

use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceStatus {
    Waiting,
    Running,
    Finished,
    Cancelled,
}

/// Default fairness cap preventing cache-miss prompts from starving behind prefix-hit floods.
pub const DEFAULT_MAX_WAIT_TICKS: u64 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuousSeq {
    pub seq_id: u64,
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
    pub num_cached_tokens: usize,
    pub num_scheduled_tokens: usize,
    pub generated_tokens: usize,
    pub allocated_blocks: usize,
    pub prefix_hit_len: usize,
    pub wait_ticks: u64,
    pub status: SequenceStatus,
}

impl ContinuousSeq {
    /// Total prompt and generated tokens for this sequence.
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens.saturating_add(self.generated_tokens)
    }

    /// Total tokens that must be prefilled before decode resumes
    /// (`prompt_tokens + generated_tokens` after a preemption).
    pub fn prefill_target_tokens(&self) -> usize {
        self.prompt_tokens.saturating_add(self.generated_tokens)
    }

    /// Number of prompt (plus previously generated, if preempted) tokens not yet cached or scheduled.
    pub fn remaining_prefill_tokens(&self) -> usize {
        self.prefill_target_tokens().saturating_sub(
            self.num_cached_tokens
                .saturating_add(self.num_scheduled_tokens),
        )
    }

    /// Total KV blocks required to cover `self.total_tokens()` at `block_size`.
    pub fn needed_blocks(&self, block_size: usize) -> usize {
        self.total_tokens().div_ceil(block_size.max(1))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepBatch {
    pub is_prefill: bool,
    pub seq_ids: Vec<u64>,
    pub scheduled_tokens: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuousSchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub max_queue_depth: usize,
    pub total_kv_blocks: usize,
    pub block_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuousSchedulerStats {
    pub waiting: usize,
    pub running: usize,
    pub free_kv_blocks: usize,
    pub total_kv_blocks: usize,
    pub total_preemptions: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub total_rejected: u64,
}

pub struct ContinuousScheduler {
    config: ContinuousSchedulerConfig,
    waiting: VecDeque<ContinuousSeq>,
    running: Vec<ContinuousSeq>,
    free_kv_blocks: usize,
    total_preemptions: u64,
    total_completed: u64,
    total_cancelled: u64,
    total_rejected: u64,
}

impl ContinuousScheduler {
    pub fn new(config: ContinuousSchedulerConfig) -> Self {
        let config = ContinuousSchedulerConfig {
            max_num_seqs: config.max_num_seqs.max(1),
            max_num_batched_tokens: config.max_num_batched_tokens.max(1),
            max_queue_depth: config.max_queue_depth.max(1),
            total_kv_blocks: config.total_kv_blocks.max(1),
            block_size: config.block_size.max(1),
        };
        Self {
            free_kv_blocks: config.total_kv_blocks,
            config,
            waiting: VecDeque::new(),
            running: Vec::new(),
            total_preemptions: 0,
            total_completed: 0,
            total_cancelled: 0,
            total_rejected: 0,
        }
    }

    /// Enqueues a new sequence into the waiting queue.
    ///
    /// Rejects duplicate active `seq_id`s and enforces `max_queue_depth` backpressure.
    pub fn add_sequence(
        &mut self,
        seq_id: u64,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<(), &'static str> {
        self.add_sequence_with_prefix(seq_id, prompt_tokens, max_new_tokens, 0)
    }

    /// Enqueues a new sequence annotated with its radix prefix-hit length.
    ///
    /// When `ZdrMode::Standard && allow_prefix_cache`, waiting sequences are prioritized by
    /// `prefix_hit_len` bounded by `DEFAULT_MAX_WAIT_TICKS`. Under `ZdrMode::Strict`, this hint
    /// is completely ignored and strict FIFO order is preserved.
    pub fn add_sequence_with_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: usize,
        max_new_tokens: usize,
        prefix_hit_len: usize,
    ) -> Result<(), &'static str> {
        let is_duplicate = self.waiting.iter().any(|s| s.seq_id == seq_id)
            || self.running.iter().any(|s| s.seq_id == seq_id);
        if is_duplicate {
            self.total_rejected += 1;
            return Err("duplicate active seq_id");
        }
        if self.waiting.len() >= self.config.max_queue_depth {
            self.total_rejected += 1;
            return Err("scheduler queue full (429 backpressure)");
        }
        self.waiting.push_back(ContinuousSeq {
            seq_id,
            prompt_tokens,
            max_new_tokens,
            num_cached_tokens: 0,
            num_scheduled_tokens: 0,
            generated_tokens: 0,
            allocated_blocks: 0,
            prefix_hit_len,
            wait_ticks: 0,
            status: SequenceStatus::Waiting,
        });
        Ok(())
    }

    /// Reorders waiting sequences by longest prefix hit with a strict starvation cap.
    /// Unconditionally a no-op when `strict_zdr` is `true` or `allow_prefix_cache` is `false`.
    pub fn reorder_waiting_by_prefix(
        &mut self,
        strict_zdr: bool,
        allow_prefix_cache: bool,
        max_wait_ticks: u64,
    ) {
        if strict_zdr || !allow_prefix_cache || self.waiting.len() <= 1 {
            return;
        }
        for seq in &mut self.waiting {
            seq.wait_ticks = seq.wait_ticks.saturating_add(1);
        }
        let slice = self.waiting.make_contiguous();
        slice.sort_by(|a, b| {
            let a_starved = a.wait_ticks >= max_wait_ticks;
            let b_starved = b.wait_ticks >= max_wait_ticks;
            match (a_starved, b_starved) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (true, true) => b.wait_ticks.cmp(&a.wait_ticks),
                (false, false) => b.prefix_hit_len.cmp(&a.prefix_hit_len),
            }
        });
    }

    /// Plans the next execution step using strict ZDR defaults (FIFO, no cache-aware reorder).
    pub fn schedule_step(&mut self) -> Option<StepBatch> {
        self.schedule_step_with_policy(true, false)
    }

    /// Plans the next execution step respecting explicit ZDR and prefix-cache flags.
    pub fn schedule_step_with_policy(
        &mut self,
        strict_zdr: bool,
        allow_prefix_cache: bool,
    ) -> Option<StepBatch> {
        self.reorder_waiting_by_prefix(strict_zdr, allow_prefix_cache, DEFAULT_MAX_WAIT_TICKS);
        if let Some(prefill) = self.schedule_prefill() {
            return Some(prefill);
        }
        self.schedule_decode()
    }

    fn schedule_prefill(&mut self) -> Option<StepBatch> {
        let mut seq_ids = Vec::new();
        let mut scheduled_tokens = Vec::new();
        let mut token_budget = self.config.max_num_batched_tokens;

        while seq_ids.len() < self.config.max_num_seqs && token_budget > 0 {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let remaining_prefill = front
                .prefill_target_tokens()
                .saturating_sub(front.num_cached_tokens);
            if remaining_prefill == 0 {
                // Zero-token prompt (or already prefilled): transition directly to running.
                if let Some(mut seq) = self.waiting.pop_front() {
                    seq.status = SequenceStatus::Running;
                    self.running.push(seq);
                }
                continue;
            }

            let chunk = if remaining_prefill > token_budget {
                if seq_ids.is_empty() {
                    token_budget
                } else {
                    break;
                }
            } else {
                remaining_prefill
            };

            let target_tokens = front.num_cached_tokens.saturating_add(chunk);
            let required_blocks = target_tokens.div_ceil(self.config.block_size);
            let additional_blocks = required_blocks.saturating_sub(front.allocated_blocks);

            let (actual_chunk, actual_additional) = if additional_blocks <= self.free_kv_blocks {
                (chunk, additional_blocks)
            } else if seq_ids.is_empty() {
                let max_capacity_tokens = front
                    .allocated_blocks
                    .saturating_add(self.free_kv_blocks)
                    .saturating_mul(self.config.block_size);
                let fit_tokens = max_capacity_tokens
                    .saturating_sub(front.num_cached_tokens)
                    .min(chunk);
                if fit_tokens == 0 {
                    break;
                }
                let fit_required = front
                    .num_cached_tokens
                    .saturating_add(fit_tokens)
                    .div_ceil(self.config.block_size);
                (
                    fit_tokens,
                    fit_required.saturating_sub(front.allocated_blocks),
                )
            } else {
                break;
            };

            self.free_kv_blocks -= actual_additional;
            token_budget -= actual_chunk;

            let seq = self
                .waiting
                .front_mut()
                .expect("waiting front existed above");
            seq.allocated_blocks += actual_additional;
            seq.num_scheduled_tokens = actual_chunk;
            let seq_id = seq.seq_id;
            let prefill_done = seq
                .num_cached_tokens
                .saturating_add(seq.num_scheduled_tokens)
                >= seq.prefill_target_tokens();

            if prefill_done {
                let mut completed_prefill = self
                    .waiting
                    .pop_front()
                    .expect("waiting front existed above");
                completed_prefill.status = SequenceStatus::Running;
                self.running.push(completed_prefill);
            }

            seq_ids.push(seq_id);
            scheduled_tokens.push(actual_chunk);

            if !prefill_done {
                break;
            }
        }

        if seq_ids.is_empty() {
            None
        } else {
            Some(StepBatch {
                is_prefill: true,
                seq_ids,
                scheduled_tokens,
            })
        }
    }

    fn schedule_decode(&mut self) -> Option<StepBatch> {
        let mut seq_ids = Vec::new();
        let mut scheduled_tokens = Vec::new();
        let mut token_budget = self.config.max_num_batched_tokens;
        let mut i = 0;

        while i < self.running.len() && seq_ids.len() < self.config.max_num_seqs && token_budget > 0
        {
            let target_tokens = self.running[i].num_cached_tokens.saturating_add(1);
            let required_blocks = target_tokens.div_ceil(self.config.block_size);
            let additional_blocks =
                required_blocks.saturating_sub(self.running[i].allocated_blocks);

            while additional_blocks > self.free_kv_blocks {
                if self.running.len() - 1 > i {
                    let mut victim = self.running.pop().expect("len > i + 1");
                    self.free_kv_blocks += victim.allocated_blocks;
                    victim.allocated_blocks = 0;
                    victim.num_cached_tokens = 0;
                    victim.num_scheduled_tokens = 0;
                    victim.status = SequenceStatus::Waiting;
                    self.waiting.push_front(victim);
                    self.total_preemptions += 1;
                } else {
                    break;
                }
            }

            if additional_blocks > self.free_kv_blocks {
                break;
            }

            self.free_kv_blocks -= additional_blocks;
            let seq = &mut self.running[i];
            seq.allocated_blocks += additional_blocks;
            seq.num_scheduled_tokens = 1;
            seq_ids.push(seq.seq_id);
            scheduled_tokens.push(1);
            token_budget -= 1;
            i += 1;
        }

        if seq_ids.is_empty() {
            None
        } else {
            Some(StepBatch {
                is_prefill: false,
                seq_ids,
                scheduled_tokens,
            })
        }
    }

    /// Plans a unified mixed prefill+decode step using `ContinuousSchedulerConfig::plan_packed`
    /// over live `running` (decode) and `waiting` (prefill) sequences (`PLAN-004` / `P-083`).
    /// Does not mutate queues or duplicate page accounting.
    pub fn plan_packed_step(&self) -> Vec<(u64, usize, bool)> {
        let mut entries: Vec<(u64, usize, usize, bool)> = Vec::new();
        for seq in &self.running {
            entries.push((
                seq.seq_id,
                seq.num_cached_tokens,
                seq.num_cached_tokens,
                false,
            ));
        }
        for seq in &self.waiting {
            entries.push((
                seq.seq_id,
                seq.num_cached_tokens,
                seq.prefill_target_tokens(),
                true,
            ));
        }
        let pairs: Vec<(usize, usize)> = entries.iter().map(|&(_, c, p, _)| (c, p)).collect();
        let rows = self.config.plan_packed(&pairs);
        entries
            .into_iter()
            .zip(rows)
            .filter_map(|((id, _, _, is_prefill), count)| {
                (count > 0).then_some((id, count, is_prefill))
            })
            .collect()
    }

    /// Commits a scheduled step, advances token counters, and reclaims KV blocks for
    /// sequences that reached EOS or `max_new_tokens`.
    pub fn postprocess_step(&mut self, batch: &StepBatch, eos_hit_seq_ids: &[u64]) -> Vec<u64> {
        let mut finished = Vec::new();

        for (&seq_id, &num_tokens) in batch.seq_ids.iter().zip(batch.scheduled_tokens.iter()) {
            let hit_eos = eos_hit_seq_ids.contains(&seq_id);

            if let Some(pos) = self.running.iter().position(|s| s.seq_id == seq_id) {
                let seq = &mut self.running[pos];
                seq.num_cached_tokens = seq.num_cached_tokens.saturating_add(num_tokens);
                seq.num_scheduled_tokens = 0;
                if !batch.is_prefill {
                    seq.generated_tokens = seq.generated_tokens.saturating_add(num_tokens);
                }
                let hit_max = seq.generated_tokens >= seq.max_new_tokens
                    && seq.num_cached_tokens >= seq.prefill_target_tokens();
                if hit_eos || hit_max {
                    let mut done = self.running.remove(pos);
                    self.free_kv_blocks += done.allocated_blocks;
                    done.allocated_blocks = 0;
                    done.status = SequenceStatus::Finished;
                    self.total_completed += 1;
                    finished.push(seq_id);
                }
            } else if let Some(pos) = self.waiting.iter().position(|s| s.seq_id == seq_id) {
                let seq = &mut self.waiting[pos];
                seq.num_cached_tokens = seq.num_cached_tokens.saturating_add(num_tokens);
                seq.num_scheduled_tokens = 0;
                if !batch.is_prefill {
                    seq.generated_tokens = seq.generated_tokens.saturating_add(num_tokens);
                }
                let hit_max = seq.generated_tokens >= seq.max_new_tokens
                    && seq.num_cached_tokens >= seq.prefill_target_tokens();
                if hit_eos || hit_max {
                    let mut done = self.waiting.remove(pos).expect("position existed above");
                    self.free_kv_blocks += done.allocated_blocks;
                    done.allocated_blocks = 0;
                    done.status = SequenceStatus::Finished;
                    self.total_completed += 1;
                    finished.push(seq_id);
                }
            }
        }

        finished
    }

    /// Cancels an active sequence from `waiting` or `running`, releasing all allocated KV blocks.
    pub fn cancel_sequence(&mut self, seq_id: u64) -> bool {
        if let Some(pos) = self.waiting.iter().position(|s| s.seq_id == seq_id) {
            let seq = self.waiting.remove(pos).expect("position existed above");
            self.free_kv_blocks += seq.allocated_blocks;
            self.total_cancelled += 1;
            return true;
        }
        if let Some(pos) = self.running.iter().position(|s| s.seq_id == seq_id) {
            let seq = self.running.remove(pos);
            self.free_kv_blocks += seq.allocated_blocks;
            self.total_cancelled += 1;
            return true;
        }
        false
    }

    /// Returns `true` when there are no waiting or running sequences.
    pub fn is_finished(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    pub fn stats(&self) -> ContinuousSchedulerStats {
        ContinuousSchedulerStats {
            waiting: self.waiting.len(),
            running: self.running.len(),
            free_kv_blocks: self.free_kv_blocks,
            total_kv_blocks: self.config.total_kv_blocks,
            total_preemptions: self.total_preemptions,
            total_completed: self.total_completed,
            total_cancelled: self.total_cancelled,
            total_rejected: self.total_rejected,
        }
    }
}

impl ContinuousSchedulerConfig {
    /// Plan a mixed step for the live page owner. The owner admits only
    /// sequences that fit, including partial prompts. A sequence with its
    /// prompt already cached needs one decode row for its latest prediction.
    /// No second, speculative copy of page accounting is maintained here.
    pub fn plan_packed(&self, cached_and_prompt: &[(usize, usize)]) -> Vec<usize> {
        let mut budget = self.max_num_batched_tokens;
        let mut rows = vec![0; cached_and_prompt.len()];
        let live = &cached_and_prompt[..cached_and_prompt.len().min(self.max_num_seqs)];
        let mut prompts = 0;
        for (i, &(cached, prompt)) in live.iter().enumerate() {
            if cached < prompt {
                prompts += 1;
            } else if budget > 0 {
                rows[i] = 1;
                budget -= 1;
            }
        }
        for (i, &(cached, prompt)) in live.iter().enumerate() {
            if cached < prompt {
                rows[i] = (prompt - cached).min(budget.div_ceil(prompts));
                budget -= rows[i];
                prompts -= 1;
            }
        }
        rows
    }

    /// Plans a mixed prefill+decode step and computes the budget-coupled optimal speculative
    /// draft depth `k*` (`CR-03`) from live active sequences `b`, scheduled prefill chunk `c`,
    /// `max_num_batched_tokens`, and acceptance EMA `gamma`.
    /// Shrinks `k* -> 0` automatically during compute-bound prefill chunks or high concurrency.
    pub fn plan_packed_with_spec_depth(
        &self,
        cached_and_prompt: &[(usize, usize)],
        gamma: f32,
        max_k: usize,
    ) -> (Vec<usize>, usize) {
        let rows = self.plan_packed(cached_and_prompt);
        let budget = self.max_num_batched_tokens;
        let mut active_seqs = 0usize;
        let mut prefill_chunk = 0usize;
        for (&(cached, prompt), &scheduled) in cached_and_prompt.iter().zip(rows.iter()) {
            if scheduled == 0 {
                continue;
            }
            if cached < prompt {
                prefill_chunk = prefill_chunk.saturating_add(scheduled);
            } else {
                active_seqs = active_seqs.saturating_add(1);
            }
        }
        let spec_k = if active_seqs == 0 || max_k == 0 || prefill_chunk >= budget {
            0
        } else {
            let g = gamma.clamp(0.0, 1.0);
            let mut best_k = 0usize;
            let mut best_score = 1.0f32 / (1.0 + 0.02 * (active_seqs + prefill_chunk) as f32);
            let mut expected = 1.0f32;
            let mut g_pow = 1.0f32;
            for k in 1..=max_k {
                let batch = active_seqs
                    .saturating_mul(k + 1)
                    .saturating_add(prefill_chunk);
                if batch > budget {
                    break;
                }
                g_pow *= g;
                expected += g_pow;
                let score = expected / (0.12 * k as f32 + 1.0 + 0.02 * batch as f32);
                if score > best_score {
                    best_score = score;
                    best_k = k;
                }
            }
            best_k
        };
        (rows, spec_k)
    }

    /// Plans a mixed prefill+decode step scaled smoothly by a predictive thermal factor
    /// in `[0.25, 1.0]` (matching `ThermalPredictor::prefill_budget_scale`).
    pub fn plan_packed_with_thermal_scale(
        &self,
        cached_and_prompt: &[(usize, usize)],
        thermal_scale: f32,
    ) -> Vec<usize> {
        let scale = thermal_scale.clamp(0.25, 1.0);
        let min_budget = (self.max_num_batched_tokens / 4).max(1);
        let scaled = ((self.max_num_batched_tokens as f32 * scale).round() as usize)
            .clamp(min_budget, self.max_num_batched_tokens);
        let mut cfg = *self;
        cfg.max_num_batched_tokens = scaled;
        cfg.plan_packed(cached_and_prompt)
    }
}

#[test]
fn packed_step_respects_thermal_budget_scale() {
    let cfg = ContinuousSchedulerConfig {
        max_num_seqs: 2,
        max_num_batched_tokens: 16,
        max_queue_depth: 2,
        total_kv_blocks: 16,
        block_size: 4,
    };
    assert_eq!(
        cfg.plan_packed_with_thermal_scale(&[(0, 20)], 1.0),
        vec![16]
    );
    assert_eq!(cfg.plan_packed_with_thermal_scale(&[(0, 20)], 0.5), vec![8]);
    assert_eq!(cfg.plan_packed_with_thermal_scale(&[(0, 20)], 0.1), vec![4]);
}

#[test]
fn packed_step_keeps_decoding_while_admitting_chunked_prompts() {
    let cfg = ContinuousSchedulerConfig {
        max_num_seqs: 3,
        max_num_batched_tokens: 6,
        max_queue_depth: 2,
        total_kv_blocks: 16,
        block_size: 4,
    };
    assert_eq!(cfg.plan_packed(&[(0, 8), (2, 2), (0, 4)]), vec![3, 1, 2]);
    assert_eq!(cfg.plan_packed(&[(0, 1), (3, 3), (0, 8)]), vec![1, 1, 4]);
    assert_eq!(cfg.plan_packed(&[(1, 1), (3, 3)]), vec![1, 1]);
}

#[test]
fn packed_step_spec_depth_shrinks_under_prefill_load() {
    let cfg = ContinuousSchedulerConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: 16,
        max_queue_depth: 4,
        total_kv_blocks: 32,
        block_size: 4,
    };
    // Pure single-stream decode with high acceptance enables drafting.
    let (rows, k_single) = cfg.plan_packed_with_spec_depth(&[(8, 8)], 0.9, 6);
    assert_eq!(rows, vec![1]);
    assert!(
        k_single >= 2,
        "expected drafting on single stream, got {k_single}"
    );

    // Heavy chunked prefill consumes token budget -> k* must drop to 0 (CR-03).
    let (_rows, k_prefill) = cfg.plan_packed_with_spec_depth(&[(8, 8), (0, 64)], 0.9, 6);
    assert_eq!(k_prefill, 0);
}

/// Scope-isolated prefill deferral check (TDP-004 / `EXT-06`).
/// Unconditionally returns `false` when `strict_zdr` is `true` to prevent timing side-channels.
pub fn should_defer_for_inflight_prefix(
    inflight: &[(u64, u64, u64)], // (scope_hash, block_hash, start_tick)
    scope_hash: u64,
    block_hash: u64,
    strict_zdr: bool,
    now_tick: u64,
    max_defer_ticks: u64,
) -> bool {
    if strict_zdr || max_defer_ticks == 0 {
        return false;
    }
    inflight.iter().any(|&(s, b, start)| {
        s == scope_hash && b == block_hash && now_tick.saturating_sub(start) <= max_defer_ticks
    })
}

/// RAII lease guarding a hybrid linear-attention scratch slot (TDP-004 / `EXT-24`).
/// Deterministically invokes `release_fn(slot_id)` on drop (normal exit, cancel, or unwind).
pub struct LinearStateLease<F: FnOnce(usize)> {
    slot_id: usize,
    release_fn: Option<F>,
}

impl<F: FnOnce(usize)> LinearStateLease<F> {
    pub fn new(slot_id: usize, release_fn: F) -> Self {
        Self {
            slot_id,
            release_fn: Some(release_fn),
        }
    }

    pub fn slot_id(&self) -> usize {
        self.slot_id
    }
}

impl<F: FnOnce(usize)> Drop for LinearStateLease<F> {
    fn drop(&mut self) {
        if let Some(f) = self.release_fn.take() {
            f(self.slot_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(
        max_num_seqs: usize,
        max_num_batched_tokens: usize,
        max_queue_depth: usize,
        total_kv_blocks: usize,
        block_size: usize,
    ) -> ContinuousSchedulerConfig {
        ContinuousSchedulerConfig {
            max_num_seqs,
            max_num_batched_tokens,
            max_queue_depth,
            total_kv_blocks,
            block_size,
        }
    }

    #[test]
    fn sequence_helper_methods() {
        let seq = ContinuousSeq {
            seq_id: 1,
            prompt_tokens: 50,
            max_new_tokens: 20,
            num_cached_tokens: 16,
            num_scheduled_tokens: 14,
            generated_tokens: 5,
            allocated_blocks: 2,
            prefix_hit_len: 0,
            wait_ticks: 0,
            status: SequenceStatus::Waiting,
        };
        assert_eq!(seq.total_tokens(), 55);
        assert_eq!(seq.prefill_target_tokens(), 55);
        assert_eq!(seq.remaining_prefill_tokens(), 25);
        assert_eq!(seq.needed_blocks(16), 4);
        assert_eq!(seq.needed_blocks(0), 55);
    }

    #[test]
    fn clamps_zero_config_bounds_to_one() {
        let mut sched = ContinuousScheduler::new(cfg(0, 0, 0, 0, 0));
        assert!(sched.add_sequence(1, 1, 1).is_ok());
        assert!(sched.add_sequence(2, 1, 1).is_err());
        let st = sched.stats();
        assert_eq!(st.total_kv_blocks, 1);
        assert_eq!(st.free_kv_blocks, 1);
        assert_eq!(st.total_rejected, 1);
    }

    #[test]
    fn single_step_prefill_and_decode_to_completion() {
        let mut sched = ContinuousScheduler::new(cfg(4, 32, 8, 16, 4));
        sched.add_sequence(10, 6, 3).expect("add seq 10");

        let prefill = sched.schedule_step().expect("prefill step");
        assert!(prefill.is_prefill);
        assert_eq!(prefill.seq_ids, vec![10]);
        assert_eq!(prefill.scheduled_tokens, vec![6]);
        assert_eq!(sched.stats().waiting, 0);
        assert_eq!(sched.stats().running, 1);
        // 6 tokens at block_size=4 requires 2 blocks.
        assert_eq!(sched.stats().free_kv_blocks, 14);
        assert!(sched.postprocess_step(&prefill, &[]).is_empty());

        for step in 0..3 {
            let decode = sched.schedule_step().expect("decode step");
            assert!(!decode.is_prefill);
            assert_eq!(decode.seq_ids, vec![10]);
            assert_eq!(decode.scheduled_tokens, vec![1]);
            let finished = sched.postprocess_step(&decode, &[]);
            if step < 2 {
                assert!(finished.is_empty());
            } else {
                assert_eq!(finished, vec![10]);
            }
        }

        assert!(sched.is_finished());
        let st = sched.stats();
        assert_eq!(st.free_kv_blocks, st.total_kv_blocks);
        assert_eq!(st.total_completed, 1);
    }

    #[test]
    fn multi_step_chunked_prefill() {
        let mut sched = ContinuousScheduler::new(cfg(2, 10, 8, 16, 4));
        sched.add_sequence(1, 25, 2).expect("add long prompt");

        // Chunk 1: 10 tokens (stays in waiting)
        let b1 = sched.schedule_step().expect("chunk 1");
        assert!(b1.is_prefill);
        assert_eq!(b1.seq_ids, vec![1]);
        assert_eq!(b1.scheduled_tokens, vec![10]);
        assert_eq!(sched.stats().waiting, 1);
        assert_eq!(sched.stats().running, 0);
        assert_eq!(sched.stats().free_kv_blocks, 13); // ceil(10/4) = 3
        assert!(sched.postprocess_step(&b1, &[]).is_empty());

        // Chunk 2: 10 tokens (20 cached < 25, stays in waiting)
        let b2 = sched.schedule_step().expect("chunk 2");
        assert!(b2.is_prefill);
        assert_eq!(b2.scheduled_tokens, vec![10]);
        assert_eq!(sched.stats().waiting, 1);
        assert_eq!(sched.stats().running, 0);
        assert_eq!(sched.stats().free_kv_blocks, 11); // ceil(20/4) = 5
        assert!(sched.postprocess_step(&b2, &[]).is_empty());

        // Chunk 3: final 5 tokens (25 == 25, moves to running)
        let b3 = sched.schedule_step().expect("chunk 3");
        assert!(b3.is_prefill);
        assert_eq!(b3.scheduled_tokens, vec![5]);
        assert_eq!(sched.stats().waiting, 0);
        assert_eq!(sched.stats().running, 1);
        assert_eq!(sched.stats().free_kv_blocks, 9); // ceil(25/4) = 7
        assert!(sched.postprocess_step(&b3, &[]).is_empty());

        // Drain 2 decode tokens
        let d1 = sched.schedule_step().expect("decode 1");
        assert!(!d1.is_prefill);
        assert!(sched.postprocess_step(&d1, &[]).is_empty());
        let d2 = sched.schedule_step().expect("decode 2");
        assert!(!d2.is_prefill);
        assert_eq!(sched.postprocess_step(&d2, &[]), vec![1]);

        assert!(sched.is_finished());
        assert_eq!(sched.stats().free_kv_blocks, 16);
    }

    #[test]
    fn mixed_waiting_and_running_prioritizes_prefill() {
        let mut sched = ContinuousScheduler::new(cfg(4, 16, 8, 32, 4));
        sched.add_sequence(1, 8, 2).expect("add seq 1");
        let p1 = sched.schedule_step().expect("prefill 1");
        assert!(p1.is_prefill);
        sched.postprocess_step(&p1, &[]);

        // New arrivals preempt decode priority.
        sched.add_sequence(2, 6, 1).expect("add seq 2");
        sched.add_sequence(3, 6, 1).expect("add seq 3");
        sched.add_sequence(4, 10, 1).expect("add seq 4");

        // Token budget 16 packs seq 2 (6) + seq 3 (6) = 12; seq 4 (10) does not fit
        // and is NOT chunked because it is not the first scheduled sequence.
        let p2 = sched.schedule_step().expect("prefill batch 2");
        assert!(p2.is_prefill);
        assert_eq!(p2.seq_ids, vec![2, 3]);
        assert_eq!(p2.scheduled_tokens, vec![6, 6]);
        assert_eq!(sched.stats().waiting, 1);
        assert_eq!(sched.stats().running, 3);
        sched.postprocess_step(&p2, &[]);

        // Next step finishes prefill for seq 4 before decoding.
        let p3 = sched.schedule_step().expect("prefill 4");
        assert!(p3.is_prefill);
        assert_eq!(p3.seq_ids, vec![4]);
        sched.postprocess_step(&p3, &[]);

        // Now all 4 decode together.
        let d1 = sched.schedule_step().expect("decode all");
        assert!(!d1.is_prefill);
        assert_eq!(d1.seq_ids, vec![1, 2, 3, 4]);
        let done = sched.postprocess_step(&d1, &[]);
        assert_eq!(done, vec![2, 3, 4]);

        let d2 = sched.schedule_step().expect("decode seq 1");
        assert_eq!(d2.seq_ids, vec![1]);
        assert_eq!(sched.postprocess_step(&d2, &[]), vec![1]);
        assert!(sched.is_finished());
        assert_eq!(sched.stats().free_kv_blocks, 32);
    }

    #[test]
    fn decode_kv_exhaustion_triggers_lifo_preemption_and_completes() {
        // total_kv_blocks = 4, block_size = 4 -> 16 tokens max across all sequences.
        let mut sched = ContinuousScheduler::new(cfg(4, 16, 8, 4, 4));
        sched.add_sequence(1, 8, 2).expect("add seq 1 (2 blocks)");
        sched.add_sequence(2, 8, 2).expect("add seq 2 (2 blocks)");

        let prefill = sched.schedule_step().expect("prefill both");
        assert!(prefill.is_prefill);
        assert_eq!(prefill.seq_ids, vec![1, 2]);
        assert_eq!(sched.stats().free_kv_blocks, 0);
        sched.postprocess_step(&prefill, &[]);

        // Seq 1 needs token 9 (block 3), free_kv_blocks == 0 -> preempts seq 2 (LIFO).
        let d1 = sched.schedule_step().expect("decode with preemption");
        assert!(!d1.is_prefill);
        assert_eq!(d1.seq_ids, vec![1]);
        assert_eq!(sched.stats().total_preemptions, 1);
        assert_eq!(sched.stats().waiting, 1);
        assert_eq!(sched.stats().running, 1);
        // Seq 2 freed 2 blocks, seq 1 took 1 block -> 1 block free.
        assert_eq!(sched.stats().free_kv_blocks, 1);
        assert!(sched.postprocess_step(&d1, &[]).is_empty());

        // Drain until both sequences complete (no deadlock, no block leak).
        let mut steps = 0;
        let mut completed = Vec::new();
        while !sched.is_finished() {
            steps += 1;
            assert!(steps < 32, "scheduler failed to converge");
            let batch = sched.schedule_step().expect("progress step");
            completed.extend(sched.postprocess_step(&batch, &[]));
        }

        completed.sort_unstable();
        assert_eq!(completed, vec![1, 2]);
        let st = sched.stats();
        assert_eq!(st.free_kv_blocks, st.total_kv_blocks);
        assert_eq!(st.total_completed, 2);
        assert!(st.total_preemptions >= 1);
    }

    #[test]
    fn mid_flight_cancellation_zero_leak() {
        let mut sched = ContinuousScheduler::new(cfg(4, 8, 8, 12, 4));
        sched.add_sequence(1, 20, 4).expect("add seq 1");
        sched.add_sequence(2, 6, 4).expect("add seq 2");

        // Chunk-prefill seq 1 while still in waiting.
        let b1 = sched.schedule_step().expect("chunk seq 1");
        assert_eq!(b1.seq_ids, vec![1]);
        assert_eq!(sched.stats().free_kv_blocks, 10);
        sched.postprocess_step(&b1, &[]);

        // Cancel seq 1 mid-prefill in waiting.
        assert!(sched.cancel_sequence(1));
        assert!(!sched.cancel_sequence(1));
        assert_eq!(sched.stats().free_kv_blocks, 12);

        // Prefill seq 2 into running, then cancel it mid-decode.
        let b2 = sched.schedule_step().expect("prefill seq 2");
        assert_eq!(b2.seq_ids, vec![2]);
        assert_eq!(sched.stats().free_kv_blocks, 10);
        sched.postprocess_step(&b2, &[]);

        let d1 = sched.schedule_step().expect("decode seq 2");
        assert_eq!(d1.seq_ids, vec![2]);
        assert!(sched.cancel_sequence(2));
        assert!(!sched.cancel_sequence(999));

        assert!(sched.is_finished());
        let st = sched.stats();
        assert_eq!(st.free_kv_blocks, st.total_kv_blocks);
        assert_eq!(st.total_cancelled, 2);
    }

    #[test]
    fn queue_depth_backpressure_and_duplicate_id_rejection() {
        let mut sched = ContinuousScheduler::new(cfg(4, 32, 2, 16, 4));
        assert!(sched.add_sequence(1, 4, 2).is_ok());
        assert!(sched.add_sequence(1, 4, 2).is_err()); // duplicate in waiting
        assert!(sched.add_sequence(2, 4, 2).is_ok());
        assert!(sched.add_sequence(3, 4, 2).is_err()); // queue full

        let prefill = sched.schedule_step().expect("prefill");
        sched.postprocess_step(&prefill, &[]);
        // Duplicate in running is still rejected.
        assert!(sched.add_sequence(1, 4, 2).is_err());
        // Queue has room now for a distinct ID.
        assert!(sched.add_sequence(3, 4, 2).is_ok());

        let st = sched.stats();
        assert_eq!(st.total_rejected, 3);
    }

    #[test]
    fn eos_early_stop_releases_blocks() {
        let mut sched = ContinuousScheduler::new(cfg(4, 32, 8, 16, 4));
        sched.add_sequence(1, 8, 100).expect("add seq 1");
        sched.add_sequence(2, 8, 100).expect("add seq 2");

        let prefill = sched.schedule_step().expect("prefill");
        sched.postprocess_step(&prefill, &[]);
        assert_eq!(sched.stats().free_kv_blocks, 12);

        let d1 = sched.schedule_step().expect("decode 1");
        // Token 9 crosses block_size=4 boundary, so both seqs allocate a 3rd block (free: 10).
        let finished = sched.postprocess_step(&d1, &[1]);
        assert_eq!(finished, vec![1]);
        // Seq 1 frees its 3 blocks (free: 13); seq 2 still holds 3 blocks.
        assert_eq!(sched.stats().free_kv_blocks, 13);
        assert_eq!(sched.stats().running, 1);

        let d2 = sched.schedule_step().expect("decode 2");
        let finished2 = sched.postprocess_step(&d2, &[2]);
        assert_eq!(finished2, vec![2]);
        assert!(sched.is_finished());
        assert_eq!(sched.stats().free_kv_blocks, 16);
        assert_eq!(sched.stats().total_completed, 2);
    }

    #[test]
    fn preempted_seq_recomputes_prompt_plus_generated_tokens() {
        let mut sched = ContinuousScheduler::new(cfg(2, 32, 4, 2, 4));
        sched.add_sequence(1, 4, 6).expect("add seq 1");
        sched.add_sequence(2, 4, 6).expect("add seq 2");

        let p = sched.schedule_step().expect("prefill");
        assert!(p.is_prefill);
        assert_eq!(p.seq_ids, vec![1, 2]);
        assert!(sched.postprocess_step(&p, &[]).is_empty());

        // Decode step 1 crosses block boundary for seq 1, preempting seq 2 (LIFO).
        let d1 = sched.schedule_step().expect("decode 1");
        assert!(!d1.is_prefill);
        assert_eq!(d1.seq_ids, vec![1]);
        assert_eq!(sched.stats().total_preemptions, 1);
        assert!(sched.postprocess_step(&d1, &[]).is_empty());

        // Simulate a preempted sequence that had already generated 3 tokens.
        let mut live = ContinuousScheduler::new(cfg(2, 32, 4, 2, 4));
        live.add_sequence(10, 4, 8).expect("add seq 10");
        live.waiting.front_mut().expect("seq 10").generated_tokens = 3;
        let reprefill = live.schedule_step().expect("reprefill");
        assert!(reprefill.is_prefill);
        assert_eq!(reprefill.seq_ids, vec![10]);
        assert_eq!(
            reprefill.scheduled_tokens,
            vec![7],
            "must re-prefill prompt_tokens (4) + generated_tokens (3)"
        );
        assert!(live.postprocess_step(&reprefill, &[]).is_empty());
        assert_eq!(live.stats().running, 1);
        assert_eq!(live.stats().waiting, 0);
        assert_eq!(live.stats().free_kv_blocks, 0);
    }

    #[test]
    fn prefix_deferral_and_linear_state_lease_respect_zdr() {
        let inflight = [(7u64, 0xABCDu64, 10u64)];
        // Strict ZDR MUST never defer (prevents timing side-channels).
        assert!(!should_defer_for_inflight_prefix(
            &inflight, 7, 0xABCD, true, 12, 4
        ));
        // Same scope within window defers.
        assert!(should_defer_for_inflight_prefix(
            &inflight, 7, 0xABCD, false, 12, 4
        ));
        // Different scope or expired window never defers.
        assert!(!should_defer_for_inflight_prefix(
            &inflight, 8, 0xABCD, false, 12, 4
        ));
        assert!(!should_defer_for_inflight_prefix(
            &inflight, 7, 0xABCD, false, 15, 4
        ));

        let mut released = 0usize;
        {
            let lease = LinearStateLease::new(3, |slot| released = slot + 1);
            assert_eq!(lease.slot_id(), 3);
        }
        assert_eq!(released, 4);
    }

    #[test]
    fn plan_packed_step_unifies_running_decode_and_waiting_prefill() {
        let mut sched = ContinuousScheduler::new(cfg(3, 6, 4, 16, 4));
        sched.add_sequence(1, 2, 4).expect("add seq 1");
        let p1 = sched.schedule_step().expect("prefill seq 1");
        sched.postprocess_step(&p1, &[]);
        // seq 1 is now running (decode), seq 2 & seq 3 are waiting (prefill).
        sched.add_sequence(2, 8, 4).expect("add seq 2");
        sched.add_sequence(3, 4, 4).expect("add seq 3");

        let plan = sched.plan_packed_step();
        assert_eq!(plan, vec![(1, 1, false), (2, 3, true), (3, 2, true)]);
    }

    #[test]
    fn cache_aware_ordering_prefers_prefix_hits_and_caps_starvation() {
        let mut sched = ContinuousScheduler::new(cfg(1, 8, 8, 16, 4));
        sched.add_sequence_with_prefix(1, 4, 1, 0).expect("miss");
        sched.add_sequence_with_prefix(2, 4, 1, 128).expect("hit");
        sched.add_sequence_with_prefix(3, 4, 1, 64).expect("mid");

        // Under strict ZDR, FIFO order is preserved unconditionally.
        sched.reorder_waiting_by_prefix(true, true, DEFAULT_MAX_WAIT_TICKS);
        let order_strict: Vec<u64> = sched.waiting.iter().map(|s| s.seq_id).collect();
        assert_eq!(order_strict, vec![1, 2, 3]);

        // Under standard mode with prefix caching, longest hit moves to the front.
        sched.reorder_waiting_by_prefix(false, true, DEFAULT_MAX_WAIT_TICKS);
        let order_std: Vec<u64> = sched.waiting.iter().map(|s| s.seq_id).collect();
        assert_eq!(order_std, vec![2, 3, 1]);

        // Add a fresh high-hit request after seq 1 has accumulated wait ticks.
        sched
            .waiting
            .iter_mut()
            .find(|s| s.seq_id == 1)
            .unwrap()
            .wait_ticks = DEFAULT_MAX_WAIT_TICKS - 1;
        sched
            .add_sequence_with_prefix(4, 4, 1, 256)
            .expect("newer hit");
        sched.reorder_waiting_by_prefix(false, true, DEFAULT_MAX_WAIT_TICKS);
        assert_eq!(sched.waiting.front().unwrap().seq_id, 1);
    }
}
