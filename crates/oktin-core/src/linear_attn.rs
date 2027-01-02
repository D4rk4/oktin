//! Hybrid Linear Attention / Gated DeltaNet (`Qwen3.5` / SSM) pure-Rust operator kernels.
//!
//! Provides constant-memory \(O(1)\) recurrent state updates per layer:
//! - Causal depthwise 1D convolution (`conv1d`) with SiLU activation.
//! - L2-normalized Q/K gated Delta Rule state transition:
//!   \(S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top\),
//!   \(o_t = S_t q_t\).
//! - ZDR-safe state zeroization via `oktin_protocol::zeroize_f32`.

/// Block-aligned GDN recurrent-state checkpoint stride in tokens (`PLAN-005`).
pub const GDN_CHECKPOINT_STRIDE: usize = 128;

/// Architectural dimensions for a single Gated DeltaNet / Linear Attention layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaNetConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub rms_eps: f32,
}

impl GatedDeltaNetConfig {
    pub fn qkv_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn conv_dim(&self) -> usize {
        3 * self.qkv_dim()
    }

    pub fn state_elems(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }
}

/// Constant-size recurrent state held per Gated DeltaNet layer (zero growth with context length).
#[derive(Debug, Clone)]
pub struct GatedDeltaNetState {
    pub cfg: GatedDeltaNetConfig,
    /// Depthwise conv ring buffer of shape `[conv_dim, conv_kernel - 1]`.
    pub conv_state: Vec<f32>,
    /// Associative DeltaNet state matrices of shape `[num_heads, head_dim, head_dim]`.
    pub state: Vec<f32>,
}

impl GatedDeltaNetState {
    #[cold]
    #[inline(never)]
    pub fn new(cfg: GatedDeltaNetConfig) -> Self {
        let hist = cfg.conv_kernel.saturating_sub(1);
        Self {
            conv_state: vec![0.0f32; cfg.conv_dim().saturating_mul(hist)],
            state: vec![0.0f32; cfg.state_elems()],
            cfg,
        }
    }

    /// Bytes occupied by this layer's fixed-size recurrent state.
    pub fn memory_bytes(&self) -> usize {
        (self.conv_state.len() + self.state.len()) * std::mem::size_of::<f32>()
    }

    /// Serializes `conv_state` + `state` to deterministic little-endian bytes for radix checkpoints.
    pub fn snapshot_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.memory_bytes());
        out.extend_from_slice(&(self.conv_state.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.state.len() as u32).to_le_bytes());
        for &v in self.conv_state.iter().chain(self.state.iter()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Restores `conv_state` + `state` from bytes produced by `snapshot_bytes`.
    pub fn restore_from_bytes(&mut self, src: &[u8]) -> Result<(), String> {
        if src.len() < 8 {
            return Err("GDN snapshot truncated".into());
        }
        let conv_n = u32::from_le_bytes(src[0..4].try_into().unwrap()) as usize;
        let state_n = u32::from_le_bytes(src[4..8].try_into().unwrap()) as usize;
        if conv_n != self.conv_state.len() || state_n != self.state.len() {
            return Err("GDN snapshot shape mismatch".into());
        }
        let expected = 8 + (conv_n + state_n) * 4;
        if src.len() != expected {
            return Err("GDN snapshot byte length mismatch".into());
        }
        let payload = &src[8..];
        let mut off = 0usize;
        for dst in self.conv_state.iter_mut().chain(self.state.iter_mut()) {
            *dst = f32::from_le_bytes(payload[off..off + 4].try_into().unwrap());
            off += 4;
        }
        Ok(())
    }

    /// Zeroizes recurrent state & conv buffer (ZDR-safe).
    pub fn clear(&mut self) {
        oktin_protocol::zeroize_f32(&mut self.conv_state);
        oktin_protocol::zeroize_f32(&mut self.state);
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Runs a single token step of causal depthwise 1D convolution followed by SiLU.
///
/// - `input`: `[conv_dim]`
/// - `weight`: `[conv_dim, kernel_size]`
/// - `bias`: optional `[conv_dim]`
/// - `out`: `[conv_dim]`
pub fn causal_conv1d_silu_step(
    input: &[f32],
    conv_state: &mut [f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    conv_dim: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    if kernel_size == 0 || conv_dim == 0 || input.len() < conv_dim || out.len() < conv_dim {
        return;
    }
    let Some(w_need) = conv_dim.checked_mul(kernel_size) else {
        return;
    };
    let hist = kernel_size.saturating_sub(1);
    let Some(st_need) = conv_dim.checked_mul(hist) else {
        return;
    };
    if weight.len() < w_need || conv_state.len() < st_need {
        return;
    }
    for c in 0..conv_dim {
        let w_row = &weight[c * kernel_size..(c + 1) * kernel_size];
        let mut acc = bias.and_then(|b| b.get(c).copied()).unwrap_or(0.0);
        if hist > 0 {
            let st = &mut conv_state[c * hist..(c + 1) * hist];
            for k in 0..hist {
                acc += st[k] * w_row[k];
            }
            for k in 0..(hist - 1) {
                st[k] = st[k + 1];
            }
            st[hist - 1] = input[c];
        }
        acc += input[c] * w_row[hist];
        out[c] = silu(acc);
    }
}

/// L2-normalizes a single head vector with epsilon guard.
#[inline]
fn l2_norm_head(x: &mut [f32]) {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (sum_sq + 1e-6).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Executes one Gated DeltaNet recurrent token step across all heads.
///
/// - `q`, `k`, `v`: `[num_heads * head_dim]`
/// - `a_raw`, `b_raw`: `[num_heads]` raw gate projections
/// - `a_log`, `dt_bias`: `[num_heads]` learned decay parameters
/// - `out`: `[num_heads * head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn deltanet_recurrent_step(
    state: &mut GatedDeltaNetState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a_raw: &[f32],
    b_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    out: &mut [f32],
) {
    let nh = state.cfg.num_heads;
    let hd = state.cfg.head_dim;
    let qkv = nh.saturating_mul(hd);
    if nh == 0
        || hd == 0
        || q.len() < qkv
        || k.len() < qkv
        || v.len() < qkv
        || out.len() < qkv
        || a_raw.len() < nh
        || b_raw.len() < nh
        || a_log.len() < nh
        || dt_bias.len() < nh
    {
        return;
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let mut q_h = vec![0.0f32; hd];
    let mut k_h = vec![0.0f32; hd];
    let mut sk = vec![0.0f32; hd];

    for h in 0..nh {
        let off = h * hd;
        q_h.copy_from_slice(&q[off..off + hd]);
        k_h.copy_from_slice(&k[off..off + hd]);
        l2_norm_head(&mut q_h);
        l2_norm_head(&mut k_h);
        for qv in &mut q_h {
            *qv *= scale;
        }
        let v_h = &v[off..off + hd];

        let a_exp = a_log[h].exp();
        let sp = softplus(a_raw[h] + dt_bias[h]);
        let g = if a_exp.is_finite() && sp.is_finite() {
            -a_exp * sp
        } else {
            f32::NEG_INFINITY
        };
        let alpha = if g.is_finite() {
            g.exp().clamp(0.0, 1.0)
        } else {
            0.0
        };
        let beta = 1.0 / (1.0 + (-b_raw[h]).exp());
        let beta = if beta.is_finite() { beta } else { 0.0 };

        let mat = &mut state.state[h * hd * hd..(h + 1) * hd * hd];
        // Compute S_{t-1} * k_t
        for (i, sk_i) in sk.iter_mut().enumerate() {
            let row = &mat[i * hd..(i + 1) * hd];
            let mut dot = 0.0f32;
            for j in 0..hd {
                dot += row[j] * k_h[j];
            }
            *sk_i = dot * alpha;
        }

        // Update S_t = alpha * S_{t-1} + beta * (v_t - alpha * S_{t-1} k_t) k_t^T
        // and emit o_t = S_t * q_t.
        let o_h = &mut out[off..off + hd];
        for i in 0..hd {
            let row = &mut mat[i * hd..(i + 1) * hd];
            let delta_i = beta * (v_h[i] - sk[i]);
            let mut o_acc = 0.0f32;
            for j in 0..hd {
                let updated = row[j] * alpha + delta_i * k_h[j];
                row[j] = updated;
                o_acc += updated * q_h[j];
            }
            o_h[i] = o_acc;
        }
    }
}

/// Runs sequential Gated DeltaNet prefill over `seq_len` tokens and optionally invokes
/// `on_checkpoint(token_count, &state)` at every multiple of `GDN_CHECKPOINT_STRIDE`.
/// Under `ZdrMode::Strict`, callers pass `allow_prefix_cache = false` so no checkpoint is emitted.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_prefill_with_checkpoints<F>(
    state: &mut GatedDeltaNetState,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a_raw: &[f32],
    b_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    seq_len: usize,
    allow_prefix_cache: bool,
    out: &mut [f32],
    mut on_checkpoint: F,
) where
    F: FnMut(usize, &GatedDeltaNetState),
{
    let nh = state.cfg.num_heads;
    let qkv = state.cfg.qkv_dim();
    if nh == 0 || qkv == 0 {
        return;
    }
    for t in 0..seq_len {
        let q_off = t * qkv;
        let g_off = t * nh;
        deltanet_recurrent_step(
            state,
            &q[q_off..q_off + qkv],
            &k[q_off..q_off + qkv],
            &v[q_off..q_off + qkv],
            &a_raw[g_off..g_off + nh],
            &b_raw[g_off..g_off + nh],
            a_log,
            dt_bias,
            &mut out[q_off..q_off + qkv],
        );
        let done = t + 1;
        if allow_prefix_cache && done.is_multiple_of(GDN_CHECKPOINT_STRIDE) {
            on_checkpoint(done, state);
        }
    }
}

/// Splits Qwen3.5's fused per-head `[Q | gate]` projection into contiguous Q and gate vectors.
///
/// `projected` must contain `2 * num_heads * head_dim` elements for one token. On return,
/// the first half contains Q and `gate` receives the output gate. The source layout is
/// head-interleaved (`[q0, gate0, q1, gate1, ...]`), not two globally contiguous projections.
pub fn split_qwen35_q_gate(
    projected: &mut [f32],
    gate: &mut [f32],
    num_heads: usize,
    head_dim: usize,
) -> bool {
    let Some(q_dim) = num_heads.checked_mul(head_dim) else {
        return false;
    };
    let Some(required) = q_dim.checked_mul(2) else {
        return false;
    };
    if q_dim == 0 || projected.len() < required || gate.len() < q_dim {
        return false;
    }
    for h in 0..num_heads {
        let src_q = (2 * h) * head_dim;
        let src_gate = src_q + head_dim;
        let dst_q = h * head_dim;
        gate[dst_q..dst_q + head_dim].copy_from_slice(&projected[src_gate..src_gate + head_dim]);
        projected.copy_within(src_q..src_q + head_dim, dst_q);
    }
    true
}

/// Applies an elementwise sigmoid output gate, matching Qwen3.5 full attention.
pub fn apply_sigmoid_gate_inplace(values: &mut [f32], gate: &[f32]) -> bool {
    if values.len() != gate.len() {
        return false;
    }
    for (value, gate_value) in values.iter_mut().zip(gate) {
        *value *= 1.0 / (1.0 + (-gate_value).exp());
    }
    true
}

/// Applies gated RMSNorm per head: `rmsnorm(o_h, w) * silu(z_h)`.
pub fn gated_rmsnorm_inplace(
    out: &mut [f32],
    z: &[f32],
    norm_weight: &[f32],
    head_dim: usize,
    eps: f32,
) {
    if head_dim == 0 {
        return;
    }
    for (o_h, z_h) in out.chunks_exact_mut(head_dim).zip(z.chunks_exact(head_dim)) {
        let mean_sq: f32 = o_h.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for ((ov, &zv), &wv) in o_h.iter_mut().zip(z_h.iter()).zip(norm_weight.iter()) {
            *ov = (*ov * inv * wv) * silu(zv);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deltanet_constant_state_and_zeroize() {
        let cfg = GatedDeltaNetConfig {
            num_heads: 2,
            head_dim: 4,
            conv_kernel: 4,
            rms_eps: 1e-6,
        };
        let mut st = GatedDeltaNetState::new(cfg);
        let init_bytes = st.memory_bytes();
        let q = vec![0.25f32; 8];
        let k = vec![0.5f32; 8];
        let v = vec![1.0f32; 8];
        let a_raw = vec![0.0f32; 2];
        let b_raw = vec![0.5f32; 2];
        let a_log = vec![-1.0f32; 2];
        let dt_bias = vec![0.0f32; 2];
        let mut out = vec![0.0f32; 8];

        for _ in 0..16 {
            deltanet_recurrent_step(
                &mut st, &q, &k, &v, &a_raw, &b_raw, &a_log, &dt_bias, &mut out,
            );
        }
        // State size never grows with sequence length.
        assert_eq!(st.memory_bytes(), init_bytes);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(st.state.iter().any(|&x| x != 0.0));

        st.clear();
        assert!(st.state.iter().all(|&x| x == 0.0));
        assert!(st.conv_state.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_causal_conv1d_silu_step_and_gated_norm() {
        let conv_dim = 2;
        let ksz = 3;
        let mut state = vec![0.0f32; conv_dim * (ksz - 1)];
        let w = vec![1.0f32; conv_dim * ksz];
        let mut out = vec![0.0f32; conv_dim];

        causal_conv1d_silu_step(&[1.0, 2.0], &mut state, &w, None, conv_dim, ksz, &mut out);
        assert!((out[0] - silu(1.0)).abs() < 1e-5);
        assert!((out[1] - silu(2.0)).abs() < 1e-5);

        causal_conv1d_silu_step(&[1.0, 1.0], &mut state, &w, None, conv_dim, ksz, &mut out);
        // sum of [0, 1, 1] = 2 for ch 0; [0, 2, 1] = 3 for ch 1
        assert!((out[0] - silu(2.0)).abs() < 1e-5);
        assert!((out[1] - silu(3.0)).abs() < 1e-5);

        let mut o = vec![1.0f32, -1.0, 2.0, -2.0];
        let z = vec![0.0f32; 4];
        let nw = vec![1.0f32; 2];
        gated_rmsnorm_inplace(&mut o, &z, &nw, 2, 1e-6);
        assert!(o.iter().all(|v| v.is_finite() && *v == 0.0));
    }

    #[test]
    fn test_qwen35_fused_q_gate_split_and_output_gate() {
        // Two heads, head_dim=2: HF layout is [q0(2), gate0(2), q1(2), gate1(2)].
        let mut projected = vec![1.0, 2.0, -1.0, 0.5, 3.0, -4.0, 2.0, 1.5];
        let mut gate = vec![0.0; 4];
        assert!(split_qwen35_q_gate(&mut projected, &mut gate, 2, 2));
        assert_eq!(&projected[..4], &[1.0, 2.0, 3.0, -4.0]);
        assert_eq!(gate, vec![-1.0, 0.5, 2.0, 1.5]);

        let mut values = projected[..4].to_vec();
        assert!(apply_sigmoid_gate_inplace(&mut values, &gate));
        for (i, value) in values.iter().enumerate() {
            let expected = projected[i] / (1.0 + (-gate[i]).exp());
            assert!(
                (value - expected).abs() < 1e-7,
                "i={i}: {value} vs {expected}"
            );
        }
        assert!(!split_qwen35_q_gate(&mut [0.0; 7], &mut [0.0; 4], 2, 2));
        assert!(!apply_sigmoid_gate_inplace(&mut [0.0; 2], &[0.0; 1]));
    }

    fn deterministic_step_inputs(step: usize, nh: usize, hd: usize) -> [Vec<f32>; 5] {
        let dim = nh * hd;
        let mut seed = 0x51a7_0eedu32.wrapping_add(step as u32 * 97);
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) * 1.6 - 0.8
        };
        [
            (0..dim).map(|_| next()).collect(),
            (0..dim).map(|_| next()).collect(),
            (0..dim).map(|_| next()).collect(),
            (0..nh).map(|_| next()).collect(),
            (0..nh).map(|_| next()).collect(),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn oracle_step_f64(
        state: &mut [f64],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        a_raw: &[f32],
        b_raw: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        nh: usize,
        hd: usize,
        out: &mut [f64],
    ) {
        let scale = 1.0 / (hd as f64).sqrt();
        for h in 0..nh {
            let off = h * hd;
            let q_norm_sq: f64 = q[off..off + hd].iter().map(|&x| f64::from(x).powi(2)).sum();
            let k_norm_sq: f64 = k[off..off + hd].iter().map(|&x| f64::from(x).powi(2)).sum();
            let q_inv = 1.0 / (q_norm_sq + 1e-6).sqrt() * scale;
            let k_inv = 1.0 / (k_norm_sq + 1e-6).sqrt();
            let a_exp = f64::from(a_log[h]).exp();
            let x_sp = f64::from(a_raw[h]) + f64::from(dt_bias[h]);
            let sp = x_sp.max(0.0) + (-x_sp.abs()).exp().ln_1p();
            let alpha = (-a_exp * sp).exp().clamp(0.0, 1.0);
            let beta = 1.0 / (1.0 + (-f64::from(b_raw[h])).exp());
            let mat = &mut state[h * hd * hd..(h + 1) * hd * hd];
            for i in 0..hd {
                let row = &mut mat[i * hd..(i + 1) * hd];
                let mut dot = 0.0f64;
                for j in 0..hd {
                    dot += row[j] * f64::from(k[off + j]) * k_inv;
                }
                let delta = beta * (f64::from(v[off + i]) - dot * alpha);
                let mut output = 0.0f64;
                for j in 0..hd {
                    row[j] = row[j] * alpha + delta * f64::from(k[off + j]) * k_inv;
                    output += row[j] * f64::from(q[off + j]) * q_inv;
                }
                out[off + i] = output;
            }
        }
    }

    fn max_abs_and_cosine(actual: &[f32], expected: &[f64]) -> (f64, f64) {
        assert_eq!(actual.len(), expected.len());
        let mut max_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut actual_sq = 0.0f64;
        let mut expected_sq = 0.0f64;
        for (&a, &e) in actual.iter().zip(expected) {
            assert!(
                a.is_finite() && e.is_finite(),
                "non-finite parity value: {a}, {e}"
            );
            max_abs = max_abs.max((f64::from(a) - e).abs());
            dot += f64::from(a) * e;
            actual_sq += f64::from(a).powi(2);
            expected_sq += e.powi(2);
        }
        let cosine = dot / (actual_sq.sqrt() * expected_sq.sqrt());
        (max_abs, cosine)
    }

    #[test]
    fn test_deltanet_single_step_matches_f64_oracle() {
        let (nh, hd) = (2usize, 8usize);
        let cfg = GatedDeltaNetConfig {
            num_heads: nh,
            head_dim: hd,
            conv_kernel: 4,
            rms_eps: 1e-6,
        };
        let mut state = GatedDeltaNetState::new(cfg);
        for (i, value) in state.state.iter_mut().enumerate() {
            *value = ((i as f32) * 0.13).sin() * 0.2;
        }
        let [q, k, v, a, b] = deterministic_step_inputs(0, nh, hd);
        let a_log = vec![-1.1, -0.7];
        let dt_bias = vec![0.2, -0.1];
        let mut actual = vec![0.0; nh * hd];
        deltanet_recurrent_step(
            &mut state,
            &q,
            &k,
            &v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            &mut actual,
        );

        let mut oracle_state: Vec<f64> = (0..state.state.len())
            .map(|i| f64::from(((i as f32) * 0.13).sin() * 0.2))
            .collect();
        let mut expected = vec![0.0; nh * hd];
        oracle_step_f64(
            &mut oracle_state,
            &q,
            &k,
            &v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            nh,
            hd,
            &mut expected,
        );
        let (max_abs, cosine) = max_abs_and_cosine(&actual, &expected);
        assert!(max_abs <= 1e-6, "single-step max_abs={max_abs:.3e}");
        assert!(cosine >= 0.999999, "single-step cos_sim={cosine:.9}");
        let state_max = state
            .state
            .iter()
            .zip(&oracle_state)
            .fold(0.0f64, |acc, (&a, &e)| acc.max((f64::from(a) - e).abs()));
        assert!(
            state_max <= 1e-6,
            "single-step state max_abs={state_max:.3e}"
        );
    }

    #[test]
    fn test_deltanet_long_sequence_matches_f64_oracle_and_is_deterministic() {
        const STEPS: usize = 512;
        let (nh, hd) = (2usize, 8usize);
        let cfg = GatedDeltaNetConfig {
            num_heads: nh,
            head_dim: hd,
            conv_kernel: 4,
            rms_eps: 1e-6,
        };
        let a_log = vec![-1.1, -0.7];
        let dt_bias = vec![0.2, -0.1];
        let mut state = GatedDeltaNetState::new(cfg);
        let mut repeat_state = GatedDeltaNetState::new(cfg);
        let mut oracle_state = vec![0.0f64; cfg.state_elems()];
        let mut actual_outputs = Vec::with_capacity(STEPS * nh * hd);
        let mut expected_outputs = Vec::with_capacity(STEPS * nh * hd);
        let mut output = vec![0.0; nh * hd];
        let mut repeat_output = vec![0.0; nh * hd];
        let mut oracle_output = vec![0.0; nh * hd];

        for step in 0..STEPS {
            let [q, k, v, a, b] = deterministic_step_inputs(step, nh, hd);
            deltanet_recurrent_step(
                &mut state,
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut output,
            );
            deltanet_recurrent_step(
                &mut repeat_state,
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                &mut repeat_output,
            );
            oracle_step_f64(
                &mut oracle_state,
                &q,
                &k,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                nh,
                hd,
                &mut oracle_output,
            );
            assert_eq!(
                output, repeat_output,
                "non-deterministic output at step {step}"
            );
            assert_eq!(
                state.state, repeat_state.state,
                "non-deterministic state at step {step}"
            );
            actual_outputs.extend_from_slice(&output);
            expected_outputs.extend_from_slice(&oracle_output);
        }
        let (max_abs, cosine) = max_abs_and_cosine(&actual_outputs, &expected_outputs);
        assert!(max_abs <= 1e-4, "long-sequence max_abs={max_abs:.3e}");
        assert!(cosine >= 0.9999, "long-sequence cos_sim={cosine:.9}");
        assert_eq!(
            state.memory_bytes(),
            GatedDeltaNetState::new(cfg).memory_bytes()
        );
        let snap = state.snapshot_bytes();
        let mut restored = GatedDeltaNetState::new(cfg);
        restored.restore_from_bytes(&snap).unwrap();
        assert_eq!(restored.conv_state, state.conv_state);
        assert_eq!(restored.state, state.state);
        assert!(
            restored
                .restore_from_bytes(&snap[..snap.len() - 4])
                .is_err()
        );
    }

    #[test]
    fn test_deltanet_prefill_checkpoints_respect_zdr_gate() {
        let cfg = GatedDeltaNetConfig {
            num_heads: 2,
            head_dim: 4,
            conv_kernel: 4,
            rms_eps: 1e-6,
        };
        let steps = GDN_CHECKPOINT_STRIDE + 8;
        let qkv = cfg.qkv_dim();
        let mut q = Vec::with_capacity(steps * qkv);
        let mut k = Vec::with_capacity(steps * qkv);
        let mut v = Vec::with_capacity(steps * qkv);
        let mut a = Vec::with_capacity(steps * cfg.num_heads);
        let mut b = Vec::with_capacity(steps * cfg.num_heads);
        for s in 0..steps {
            let [qs, ks, vs, as_, bs] = deterministic_step_inputs(s, cfg.num_heads, cfg.head_dim);
            q.extend_from_slice(&qs);
            k.extend_from_slice(&ks);
            v.extend_from_slice(&vs);
            a.extend_from_slice(&as_);
            b.extend_from_slice(&bs);
        }
        let a_log = vec![-1.0f32; cfg.num_heads];
        let dt_bias = vec![0.1f32; cfg.num_heads];

        let mut st_strict = GatedDeltaNetState::new(cfg);
        let mut out_strict = vec![0.0f32; steps * qkv];
        let mut strict_hits = 0usize;
        deltanet_prefill_with_checkpoints(
            &mut st_strict,
            &q,
            &k,
            &v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            steps,
            false,
            &mut out_strict,
            |_, _| strict_hits += 1,
        );
        assert_eq!(strict_hits, 0, "Strict ZDR must never emit checkpoints");

        let mut st_std = GatedDeltaNetState::new(cfg);
        let mut out_std = vec![0.0f32; steps * qkv];
        let mut ckpts = Vec::new();
        deltanet_prefill_with_checkpoints(
            &mut st_std,
            &q,
            &k,
            &v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            steps,
            true,
            &mut out_std,
            |tok, s| ckpts.push((tok, s.snapshot_bytes())),
        );
        assert_eq!(ckpts.len(), 1);
        assert_eq!(ckpts[0].0, GDN_CHECKPOINT_STRIDE);
        assert_eq!(out_strict, out_std);

        // Resume suffix directly from checkpoint with zero prefix replay.
        let mut resumed = GatedDeltaNetState::new(cfg);
        resumed.restore_from_bytes(&ckpts[0].1).unwrap();
        let off = GDN_CHECKPOINT_STRIDE * qkv;
        let goff = GDN_CHECKPOINT_STRIDE * cfg.num_heads;
        let mut tail = vec![0.0f32; 8 * qkv];
        deltanet_prefill_with_checkpoints(
            &mut resumed,
            &q[off..],
            &k[off..],
            &v[off..],
            &a[goff..],
            &b[goff..],
            &a_log,
            &dt_bias,
            8,
            false,
            &mut tail,
            |_, _| {},
        );
        assert_eq!(tail, &out_std[off..]);
    }
}
