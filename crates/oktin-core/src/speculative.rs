//! Exact speculative decoding coordinator (e.g. Qwen2.5-0.5B draft + Qwen2.5-3B target).
//!
//! Guarantees exact target-model greedy parity: every drafted token is verified against the
//! target model and the first mismatch is immediately replaced with the target's token.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeConfig {
    /// Number of tokens proposed by the draft model per verify round (typically 4..=6).
    pub draft_k: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self { draft_k: 4 }
    }
}

pub use oktin_protocol::{NgramEma, SpeculativeStats, propose_ngram_draft};

/// Verifies `draft_tokens` sequentially against `verify_next(prev_token)` (the target model's
/// exact greedy next token given the context up to and including `prev_token`).
///
/// Returns the exact sequence of tokens guaranteed to match autoregressive target decoding.
pub fn verify_greedy_round<F>(
    last_confirmed_token: u32,
    draft_tokens: &[u32],
    mut verify_next: F,
    stats: &mut SpeculativeStats,
) -> Vec<u32>
where
    F: FnMut(u32) -> u32,
{
    stats.rounds += 1;
    stats.proposed += draft_tokens.len();

    let mut out = Vec::with_capacity(draft_tokens.len() + 1);
    let mut prev = last_confirmed_token;

    for &d_tok in draft_tokens {
        let t_tok = verify_next(prev);
        if t_tok == d_tok {
            stats.accepted += 1;
            out.push(t_tok);
            prev = t_tok;
        } else {
            // Exact target correction: discard remaining draft tokens.
            out.push(t_tok);
            stats.emitted += out.len();
            return out;
        }
    }

    // All draft tokens accepted — sample one bonus token from the target model!
    let bonus = verify_next(prev);
    out.push(bonus);
    stats.emitted += out.len();
    out
}

/// Deterministic splitmix64 PRNG step returning a uniform `f32` in `[0, 1)`.
#[inline]
fn next_uniform_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Upper 24 bits mapped cleanly into [0, 1).
    ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
fn sample_from_probs(probs: &[f32], u: f32) -> u32 {
    let mut sum = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        let v = p.max(0.0);
        if v > 0.0 {
            sum += v;
            last_nonzero = i;
        }
    }
    if sum <= 0.0 {
        return 0;
    }
    let target = u.clamp(0.0, 0.999_999_94) * sum;
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        let v = p.max(0.0);
        acc += v;
        if acc >= target && v > 0.0 {
            return i as u32;
        }
    }
    last_nonzero as u32
}

#[inline]
fn sample_residual(target: &[f32], draft: &[f32], u: f32) -> u32 {
    let n = target.len().max(draft.len());
    let mut sum = 0.0f32;
    let mut last_nonzero = 0usize;
    for i in 0..n {
        let p = target.get(i).copied().unwrap_or(0.0).max(0.0);
        let q = draft.get(i).copied().unwrap_or(0.0).max(0.0);
        let r = (p - q).max(0.0);
        if r > 0.0 {
            sum += r;
            last_nonzero = i;
        }
    }
    if sum <= 0.0 {
        return sample_from_probs(target, u);
    }
    let thresh = u.clamp(0.0, 0.999_999_94) * sum;
    let mut acc = 0.0f32;
    for i in 0..n {
        let p = target.get(i).copied().unwrap_or(0.0).max(0.0);
        let q = draft.get(i).copied().unwrap_or(0.0).max(0.0);
        let r = (p - q).max(0.0);
        acc += r;
        if acc >= thresh && r > 0.0 {
            return i as u32;
        }
    }
    last_nonzero as u32
}

/// Exact probabilistic speculative verification (`P-073` / `P-074`).
///
/// Accepts each draft token `x_i` with probability `min(1, p(x_i) / q(x_i))`.
/// On the first rejection, resamples from the normalized residual
/// `max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y))`. If all draft tokens are
/// accepted and `target_probs` contains an extra distribution, samples a bonus
/// token from `target_probs[k]`.
///
/// Returns `(emitted_tokens, accepted_draft_count)`.
pub fn verify_sampled_round(
    target_probs: &[&[f32]],
    draft_probs: &[&[f32]],
    draft_tokens: &[u32],
    rng_seed: u64,
) -> (Vec<u32>, usize) {
    let mut rng = rng_seed;
    let k = draft_tokens
        .len()
        .min(draft_probs.len())
        .min(target_probs.len());
    let mut out = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;

    for i in 0..k {
        let x = draft_tokens[i];
        let p_row = target_probs[i];
        let q_row = draft_probs[i];
        let p_x = p_row.get(x as usize).copied().unwrap_or(0.0).max(0.0);
        let q_x = q_row.get(x as usize).copied().unwrap_or(0.0).max(0.0);
        let u = next_uniform_f32(&mut rng);
        let accept = if q_x <= 0.0 {
            false
        } else if p_x >= q_x {
            true
        } else {
            u < (p_x / q_x)
        };
        if accept {
            out.push(x);
            accepted += 1;
        } else {
            let u_res = next_uniform_f32(&mut rng);
            out.push(sample_residual(p_row, q_row, u_res));
            return (out, accepted);
        }
    }

    if target_probs.len() > k {
        let u_bonus = next_uniform_f32(&mut rng);
        out.push(sample_from_probs(target_probs[k], u_bonus));
    }
    (out, accepted)
}

/// Online per-position acceptance rate estimator with budget-coupled optimal
/// draft depth (`CR-03`). Scoped strictly per request; call [`Self::reset`] on
/// completion or cancellation under `ZdrMode::Strict`.
#[derive(Debug, Clone, Copy, Default)]
pub struct OnlineAcceptanceEstimator {
    ema_alpha: f32,
    step_count: u32,
}

impl OnlineAcceptanceEstimator {
    pub const fn new() -> Self {
        Self {
            ema_alpha: 0.0,
            step_count: 0,
        }
    }

    #[inline]
    pub fn acceptance_rate(&self) -> f32 {
        self.ema_alpha
    }

    #[inline]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    /// Updates the EMA acceptance rate using the fraction `accepted / proposed`.
    pub fn update(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let obs = (accepted as f32 / proposed as f32).clamp(0.0, 1.0);
        if self.step_count == 0 {
            self.ema_alpha = obs;
        } else {
            const SMOOTH: f32 = 0.25;
            self.ema_alpha = (1.0 - SMOOTH) * self.ema_alpha + SMOOTH * obs;
        }
        self.step_count = self.step_count.saturating_add(1);
    }

    /// Recommends the budget-coupled optimal draft depth `k*` (`CR-03`):
    /// shrinks `k* -> 0` when concurrent prefill chunks or high concurrency
    /// push `b * (k + 1) + c` past the compute budget.
    pub fn recommend_depth(&self, active_seqs: usize, prefill_chunk: usize, max_k: usize) -> usize {
        const TOKEN_BUDGET: usize = 64;
        if active_seqs == 0 || max_k == 0 || prefill_chunk >= TOKEN_BUDGET {
            return 0;
        }
        let gamma = if self.step_count == 0 {
            0.5
        } else {
            self.ema_alpha.clamp(0.0, 1.0)
        };
        let mut best_k = 0usize;
        let mut best_score = 1.0f32 / (1.0 + 0.02 * (active_seqs + prefill_chunk) as f32);
        let mut expected_tokens = 1.0f32;
        let mut gamma_pow = 1.0f32;

        for k in 1..=max_k {
            let batch_tokens = active_seqs
                .saturating_mul(k + 1)
                .saturating_add(prefill_chunk);
            if batch_tokens > TOKEN_BUDGET {
                break;
            }
            gamma_pow *= gamma;
            expected_tokens += gamma_pow;
            let t_draft = 0.12 * k as f32;
            let t_verify = 1.0 + 0.02 * batch_tokens as f32;
            let score = expected_tokens / (t_draft + t_verify);
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        best_k
    }

    /// Zeroizes estimator state between requests (`ZdrMode::Strict`).
    #[inline]
    pub fn reset(&mut self) {
        self.ema_alpha = 0.0;
        self.step_count = 0;
    }
}

#[derive(Clone, Default)]
struct SuffixState {
    len: u32,
    link: i32,
    first_pos: u32,
    next: Vec<(u32, u32)>,
}

impl SuffixState {
    #[inline]
    fn get_next(&self, tok: u32) -> Option<u32> {
        self.next.iter().find_map(|&(t, s)| (t == tok).then_some(s))
    }

    #[inline]
    fn set_next(&mut self, tok: u32, state: u32) {
        if let Some(entry) = self.next.iter_mut().find(|(t, _)| *t == tok) {
            entry.1 = state;
        } else {
            self.next.push((tok, state));
        }
    }
}

/// Per-request arena-based suffix automaton drafter (`0 B` extra model weights,
/// zero `unsafe`). Tracks repeated token spans in amortized O(1) per token and
/// zeroizes volatile buffers on drop (`ZdrMode::Strict`).
#[derive(Default)]
pub struct SuffixAutomaton {
    states: Vec<SuffixState>,
    tokens: Vec<u32>,
    last: usize,
}

impl SuffixAutomaton {
    pub fn new() -> Self {
        Self {
            states: vec![SuffixState {
                len: 0,
                link: -1,
                first_pos: 0,
                next: Vec::new(),
            }],
            tokens: Vec::new(),
            last: 0,
        }
    }

    /// Appends one token to the suffix automaton arena.
    pub fn extend(&mut self, tok: u32) {
        if self.states.is_empty() {
            *self = Self::new();
        }
        let pos = self.tokens.len() as u32;
        self.tokens.push(tok);

        let cur = self.states.len() as u32;
        let cur_len = self.states[self.last].len + 1;
        self.states.push(SuffixState {
            len: cur_len,
            link: 0,
            first_pos: pos,
            next: Vec::new(),
        });

        let mut p = self.last as i32;
        while p != -1 && self.states[p as usize].get_next(tok).is_none() {
            self.states[p as usize].set_next(tok, cur);
            p = self.states[p as usize].link;
        }

        if p == -1 {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize].get_next(tok).unwrap_or(0) as usize;
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur as usize].link = q as i32;
            } else {
                let clone_idx = self.states.len() as u32;
                let clone_state = SuffixState {
                    len: self.states[p as usize].len + 1,
                    link: self.states[q].link,
                    first_pos: self.states[q].first_pos,
                    next: self.states[q].next.clone(),
                };
                self.states.push(clone_state);
                while p != -1 && self.states[p as usize].get_next(tok) == Some(q as u32) {
                    self.states[p as usize].set_next(tok, clone_idx);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone_idx as i32;
                self.states[cur as usize].link = clone_idx as i32;
            }
        }
        self.last = cur as usize;
    }

    pub fn extend_slice(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.extend(t);
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Proposes up to `max_k` continuation tokens by matching the longest suffix
    /// of `context` inside the automaton and copying tokens following its earlier occurrence.
    pub fn propose_draft(&self, context: &[u32], max_k: usize) -> Vec<u32> {
        if max_k == 0 || context.is_empty() || self.states.len() <= 1 || self.tokens.len() < 2 {
            return Vec::new();
        }
        let max_tail = context.len().min(32);
        let tail = &context[context.len() - max_tail..];

        let mut v = 0usize;
        let mut matched = 0usize;
        for &tok in tail {
            while v != 0 && self.states[v].get_next(tok).is_none() {
                v = self.states[v].link.max(0) as usize;
                matched = matched.min(self.states[v].len as usize);
            }
            if let Some(nxt) = self.states[v].get_next(tok) {
                v = nxt as usize;
                matched += 1;
            } else {
                v = 0;
                matched = 0;
            }
        }

        // Walk suffix links to find the longest suffix match whose earliest occurrence
        // has a continuation token inside `self.tokens`.
        while v != 0 && matched >= 2 {
            let end_pos = self.states[v].first_pos as usize;
            if end_pos + 1 < self.tokens.len() {
                let start = end_pos + 1;
                let avail = self.tokens.len().saturating_sub(start).min(max_k);
                return self.tokens[start..start + avail].to_vec();
            }
            v = self.states[v].link.max(0) as usize;
            matched = self.states[v].len as usize;
        }
        Vec::new()
    }

    /// Wipes all volatile arena memory (`ZdrMode::Strict`).
    pub fn clear(&mut self) {
        for s in &mut self.states {
            s.len = 0;
            s.link = -1;
            s.first_pos = 0;
            s.next.fill((0, 0));
            s.next.clear();
        }
        self.states.clear();
        self.tokens.fill(0);
        self.tokens.clear();
        self.last = 0;
    }
}

impl Drop for SuffixAutomaton {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Trimmed draft-vocabulary remapping table mapping frequent draft IDs to target IDs
/// to cut draft LM-head projection cost.
#[derive(Debug, Clone)]
pub struct DraftVocabMap {
    draft_to_target: Vec<u32>,
    target_to_draft: Vec<u32>,
}

impl DraftVocabMap {
    const UNMAPPED: u32 = u32::MAX;

    pub fn new(top_target_ids: &[u32], target_vocab_size: usize) -> Self {
        let mut draft_to_target = Vec::with_capacity(top_target_ids.len());
        let mut target_to_draft = vec![Self::UNMAPPED; target_vocab_size];
        for &tid in top_target_ids {
            let idx = tid as usize;
            if idx < target_vocab_size && target_to_draft[idx] == Self::UNMAPPED {
                let did = draft_to_target.len() as u32;
                target_to_draft[idx] = did;
                draft_to_target.push(tid);
            }
        }
        Self {
            draft_to_target,
            target_to_draft,
        }
    }

    #[inline]
    pub fn draft_vocab_size(&self) -> usize {
        self.draft_to_target.len()
    }

    #[inline]
    pub fn to_target(&self, draft_id: u32) -> Option<u32> {
        self.draft_to_target.get(draft_id as usize).copied()
    }

    #[inline]
    pub fn to_draft(&self, target_id: u32) -> Option<u32> {
        self.target_to_draft
            .get(target_id as usize)
            .copied()
            .filter(|&v| v != Self::UNMAPPED)
    }

    /// Gathers target logits corresponding to trimmed draft token IDs into `out`.
    pub fn project_logits(&self, full_logits: &[f32], out: &mut [f32]) {
        let n = self.draft_to_target.len().min(out.len());
        for (dst, &tid) in out.iter_mut().take(n).zip(self.draft_to_target.iter()) {
            *dst = full_logits
                .get(tid as usize)
                .copied()
                .unwrap_or(f32::NEG_INFINITY);
        }
    }
}

/// Maximum number of draft tree nodes supported by Sequoia packed attention masks.
#[cfg(feature = "spec-experimental")]
pub const MAX_TREE_NODES: usize = 64;

/// Packed `512 B` causal tree attention mask for Sequoia DP draft trees (`P-082`).
#[cfg(feature = "spec-experimental")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecTreeMask {
    pub parent: [i8; MAX_TREE_NODES],
    pub mask: [u64; MAX_TREE_NODES],
    pub len: usize,
}

#[cfg(feature = "spec-experimental")]
impl SpecTreeMask {
    /// Builds a causal ancestor mask from parent pointers (`-1` for root nodes).
    /// Returns `None` if `parents.len() > MAX_TREE_NODES` or any parent index is invalid.
    pub fn from_parents(parents: &[i8]) -> Option<Self> {
        if parents.len() > MAX_TREE_NODES {
            return None;
        }
        let mut parent = [-1i8; MAX_TREE_NODES];
        let mut mask = [0u64; MAX_TREE_NODES];
        for (i, &p) in parents.iter().enumerate() {
            parent[i] = p;
            let mut row = 1u64 << i;
            if p >= 0 {
                let pi = p as usize;
                if pi >= i {
                    return None;
                }
                row |= mask[pi];
            }
            mask[i] = row;
        }
        Some(Self {
            parent,
            mask,
            len: parents.len(),
        })
    }

    #[inline]
    pub fn is_visible(&self, query_node: usize, key_node: usize) -> bool {
        if query_node >= self.len || key_node >= self.len {
            return false;
        }
        (self.mask[query_node] & (1u64 << key_node)) != 0
    }
}

/// Decoupled low/mid/high hidden-state feature tap for EAGLE-3 / MTP (`P-056`, `P-086`).
#[cfg(feature = "spec-experimental")]
pub struct DraftFeatureTap<'a> {
    pub low: &'a [f32],
    pub mid: &'a [f32],
    pub high: &'a [f32],
}

/// Synthetic acceptance harness simulating one speculative round with per-position
/// acceptance probabilities `synth_rates` up to `synth_len` tokens.
#[cfg(feature = "spec-experimental")]
pub fn synth_acceptance_round(
    synth_len: usize,
    synth_rates: &[f32],
    rng_seed: u64,
) -> (usize, usize) {
    let mut rng = rng_seed;
    let proposed = synth_len.min(synth_rates.len());
    let mut accepted = 0usize;
    for &rate in synth_rates.iter().take(proposed) {
        if next_uniform_f32(&mut rng) < rate.clamp(0.0, 1.0) {
            accepted += 1;
        } else {
            break;
        }
    }
    (accepted, proposed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn softmax(logits: &[f32], temp: f32) -> Vec<f32> {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&x| ((x - max_l) / temp).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    }

    #[test]
    fn test_speculative_greedy_exact_target_parity() {
        // Target sequence: 1 -> 2 -> 3 -> 4 -> 5 -> 6
        let target_step = |prev: u32| prev + 1;

        // 1) All 4 drafted tokens match -> 4 accepted + 1 bonus = 5 tokens emitted
        let mut stats = SpeculativeStats::default();
        let out = verify_greedy_round(1, &[2, 3, 4, 5], target_step, &mut stats);
        assert_eq!(out, vec![2, 3, 4, 5, 6]);
        assert_eq!(stats.accepted, 4);
        assert_eq!(stats.emitted, 5);
        assert!((stats.acceptance_rate() - 1.0).abs() < 1e-9);

        // 2) Partial match: draft diverges on 3rd token -> exact correction emitted, rest dropped
        let mut stats2 = SpeculativeStats::default();
        let out2 = verify_greedy_round(1, &[2, 3, 99, 100], target_step, &mut stats2);
        assert_eq!(out2, vec![2, 3, 4]);
        assert_eq!(stats2.accepted, 2);
        assert_eq!(stats2.emitted, 3);
        assert!((stats2.acceptance_rate() - 0.5).abs() < 1e-9);

        // 3) Zero match: first token diverges -> exact target token emitted
        let mut stats3 = SpeculativeStats::default();
        let out3 = verify_greedy_round(1, &[42, 43, 44], target_step, &mut stats3);
        assert_eq!(out3, vec![2]);
        assert_eq!(stats3.accepted, 0);
        assert_eq!(stats3.emitted, 1);
        assert_eq!(stats3.acceptance_rate(), 0.0);
    }

    #[test]
    fn test_verify_sampled_round_chi_squared_invariance() {
        // Skewed logits tested across T in {0.3, 0.7, 1.0}.
        let t_logits = [2.2f32, 1.1, 0.4, -0.5, -1.2];
        let d_logits = [0.6f32, 1.8, 0.9, 0.1, -0.4];
        let trials = 12_000usize;

        for (ti, &temp) in [0.3f32, 0.7, 1.0].iter().enumerate() {
            let p = softmax(&t_logits, temp);
            let q = softmax(&d_logits, temp);
            let mut counts = [0usize; 5];
            let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ (ti as u64 * 0x9E37);

            for _ in 0..trials {
                let u_d = next_uniform_f32(&mut rng);
                let d_tok = sample_from_probs(&q, u_d);
                let seed = rng;
                let _ = next_uniform_f32(&mut rng);
                let (out, _) = verify_sampled_round(&[&p], &[&q], &[d_tok], seed);
                assert_eq!(out.len(), 1);
                counts[out[0] as usize] += 1;
            }

            // Chi-squared goodness-of-fit statistic (df = 4, p < 0.001 critical ~ 18.47).
            let mut chi2 = 0.0f64;
            for i in 0..5 {
                let expected = (trials as f64) * (p[i] as f64);
                if expected >= 5.0 {
                    let diff = (counts[i] as f64) - expected;
                    chi2 += (diff * diff) / expected;
                }
            }
            assert!(
                chi2 < 20.0,
                "verify_sampled_round failed chi-squared at T={temp}: chi2={chi2:.2}, counts={counts:?}, p={p:?}"
            );
        }
    }

    #[test]
    fn test_verify_sampled_round_greedy_one_hot_and_bonus() {
        let p0 = [0.0f32, 1.0, 0.0];
        let p1 = [0.0f32, 0.0, 1.0];
        let p2 = [1.0f32, 0.0, 0.0];
        let q0 = [0.0f32, 1.0, 0.0];
        let q1 = [0.0f32, 0.0, 1.0];
        let (out, acc) = verify_sampled_round(&[&p0, &p1, &p2], &[&q0, &q1], &[1, 2], 7);
        assert_eq!(out, vec![1, 2, 0]);
        assert_eq!(acc, 2);

        // Mismatch at index 0 deterministically yields target token 1.
        let (out2, acc2) = verify_sampled_round(&[&p0, &p1], &[&[1.0, 0.0, 0.0], &q1], &[0, 2], 9);
        assert_eq!(out2, vec![1]);
        assert_eq!(acc2, 0);
    }

    #[test]
    fn test_online_acceptance_estimator_budget_coupled() {
        let mut est = OnlineAcceptanceEstimator::new();
        assert_eq!(est.acceptance_rate(), 0.0);
        est.update(4, 4);
        assert!((est.acceptance_rate() - 1.0).abs() < 1e-6);
        let k_low = est.recommend_depth(1, 0, 6);
        assert!(
            k_low >= 2,
            "expected drafting on single stream, got {k_low}"
        );

        // Heavy prefill chunk must shrink recommended depth to 0 (CR-03).
        assert_eq!(est.recommend_depth(1, 64, 6), 0);
        assert_eq!(est.recommend_depth(16, 48, 6), 0);

        est.update(0, 4);
        assert!(est.acceptance_rate() < 0.8);
        est.reset();
        assert_eq!(est.acceptance_rate(), 0.0);
        assert_eq!(est.step_count(), 0);
    }

    #[test]
    fn test_suffix_automaton_draft_and_zeroize() {
        let mut sam = SuffixAutomaton::new();
        let hist = [10u32, 20, 30, 40, 50, 60, 10, 20, 30];
        sam.extend_slice(&hist);
        let draft = sam.propose_draft(&hist, 3);
        assert_eq!(draft, vec![40, 50, 60]);
        assert!(sam.propose_draft(&[99, 98], 3).is_empty());

        sam.clear();
        assert!(sam.is_empty());
        assert!(sam.propose_draft(&hist, 3).is_empty());
    }

    #[test]
    fn test_draft_vocab_map_roundtrip_and_projection() {
        let map = DraftVocabMap::new(&[5, 2, 5, 9, 99], 16);
        assert_eq!(map.draft_vocab_size(), 3);
        assert_eq!(map.to_draft(5), Some(0));
        assert_eq!(map.to_target(0), Some(5));
        assert_eq!(map.to_draft(2), Some(1));
        assert_eq!(map.to_draft(9), Some(2));
        assert_eq!(map.to_draft(7), None);

        let mut full = vec![-1.0f32; 16];
        full[5] = 3.5;
        full[2] = 1.5;
        full[9] = -0.5;
        let mut proj = [0.0f32; 3];
        map.project_logits(&full, &mut proj);
        assert_eq!(proj, [3.5, 1.5, -0.5]);
    }

    #[cfg(feature = "spec-experimental")]
    #[test]
    fn test_spec_tree_mask_and_synth_harness() {
        // Root 0 -> children 1, 2; child 1 -> child 3
        let tree = SpecTreeMask::from_parents(&[-1, 0, 0, 1]).expect("valid tree");
        assert!(tree.is_visible(3, 0));
        assert!(tree.is_visible(3, 1));
        assert!(tree.is_visible(3, 3));
        assert!(!tree.is_visible(3, 2));
        assert!(!tree.is_visible(1, 2));
        assert_eq!(std::mem::size_of::<[u64; MAX_TREE_NODES]>(), 512);
        assert!(SpecTreeMask::from_parents(&[1, 0]).is_none());

        let (acc, prop) = synth_acceptance_round(4, &[1.0, 1.0, 0.0, 1.0], 42);
        assert_eq!(prop, 4);
        assert_eq!(acc, 2);

        let tap = DraftFeatureTap {
            low: &[1.0],
            mid: &[2.0],
            high: &[3.0],
        };
        assert_eq!(tap.low[0] + tap.mid[0] + tap.high[0], 6.0);
    }
}
