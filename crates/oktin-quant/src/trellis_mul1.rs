//! LUT-free procedural `mul1` trellis codebook primitives (inspired by ExLlamaV3 `codebook.cuh`).
//!
//! Decodes 4 signed `int8` weights from a 32-bit state via a single multiplicative hash
//! (`0x83DCD12D`) with zero lookup-table SRAM traffic. Compatible with GPU `__dp4a` and
//! CPU AVX2/VNNI `int8` dot products using deferred epilogue bias scaling (`cb == 102`).

pub const MUL1_HASH_CONST: u32 = 0x83DC_D12D;
pub const MUL1_DEFERRED_BIAS: f32 = 102.0;
pub const MUL1_TILE_WEIGHTS: usize = 256;
pub const MUL1_TILE_STATES: usize = 64;
pub const MUL1_TILE_STATES_BYTES: usize = MUL1_TILE_STATES * 4;
pub const MUL1_TILE_SCALE_BYTES: usize = 4;

/// Single-pack `16×16` `Mul1Trellis16x16` tile shared identically by CPU SIMD and CUDA `__dp4a`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Mul1Tile16x16 {
    pub states: [u32; MUL1_TILE_STATES],
    pub scale: f32,
}

impl Mul1Tile16x16 {
    /// Decodes this tile into 256 `f32` weights.
    #[inline]
    pub fn decode_f32(&self, out: &mut [f32; MUL1_TILE_WEIGHTS]) {
        mul1_decode_tile_16x16(&self.states, self.scale, out);
    }

    /// Computes exact signed `int8` dot product against `q_act` matching CUDA `__dp4a`.
    #[inline]
    pub fn dot_q8_i32(&self, q_act: &[i8; MUL1_TILE_WEIGHTS]) -> i32 {
        mul1_dot_tile_16x16_q8_i32(&self.states, q_act)
    }

    /// Computes scaled dot product against quantized `int8` activations.
    #[inline]
    pub fn dot_q8(&self, q_act: &[i8; MUL1_TILE_WEIGHTS], act_scale: f32) -> f32 {
        (self.dot_q8_i32(q_act) as f32) * (self.scale / 127.0) * act_scale
    }
}

/// Decodes a packed 32-bit state into 4 signed `int8` weights and their sum.
#[inline(always)]
pub fn mul1_decode_quad_i8(state: u32) -> (i32, [i8; 4]) {
    let x = state.wrapping_mul(MUL1_HASH_CONST);
    let bytes = x.to_le_bytes().map(|b| b as i8);
    let sum = bytes.iter().map(|&b| b as i32).sum();
    (sum, bytes)
}

/// Scalar `int8×int8 -> int32` dot product over a `16×16` `mul1` tile matching CUDA `__dp4a`.
#[inline]
pub fn mul1_dot_tile_16x16_q8_i32(
    states: &[u32; MUL1_TILE_STATES],
    q_act: &[i8; MUL1_TILE_WEIGHTS],
) -> i32 {
    let mut acc = 0i32;
    for (g, &st) in states.iter().enumerate() {
        let (_, q) = mul1_decode_quad_i8(st);
        let base = g * 4;
        acc = acc
            .wrapping_add((q[0] as i32) * (q_act[base] as i32))
            .wrapping_add((q[1] as i32) * (q_act[base + 1] as i32))
            .wrapping_add((q[2] as i32) * (q_act[base + 2] as i32))
            .wrapping_add((q[3] as i32) * (q_act[base + 3] as i32));
    }
    acc
}

/// Scalar `f32` dot product over a `16×16` `mul1` tile matching `mul1_decode_tile_16x16`.
pub fn mul1_dot_tile_16x16_scalar(
    states: &[u32; MUL1_TILE_STATES],
    scale: f32,
    x: &[f32; MUL1_TILE_WEIGHTS],
) -> f32 {
    let norm = scale / 127.0;
    let mut acc = 0.0f32;
    for (g, &st) in states.iter().enumerate() {
        let (_, q) = mul1_decode_quad_i8(st);
        let base = g * 4;
        acc += (q[0] as f32) * x[base]
            + (q[1] as f32) * x[base + 1]
            + (q[2] as f32) * x[base + 2]
            + (q[3] as f32) * x[base + 3];
    }
    acc * norm
}

/// Deferred-bias dot product helper matching biased `mul1` (`+MUL1_DEFERRED_BIAS`) epilogue math.
#[inline]
pub fn mul1_apply_deferred_bias(
    acc_biased: f32,
    q_act_sum: i32,
    scale: f32,
    act_scale: f32,
) -> f32 {
    (acc_biased - MUL1_DEFERRED_BIAS * (q_act_sum as f32)) * (scale / 127.0) * act_scale
}

/// Decodes a `16×16` (256-weight) `mul1` tile packed as 64 `u32` states and a single `f32` scale.
pub fn mul1_decode_tile_16x16(states: &[u32; 64], scale: f32, out: &mut [f32; 256]) {
    let norm = scale / 127.0;
    for (g, &st) in states.iter().enumerate() {
        let (_, q) = mul1_decode_quad_i8(st);
        let base = g * 4;
        for j in 0..4 {
            out[base + j] = (q[j] as f32) * norm;
        }
    }
}

/// Greedy procedural encoder for a `16×16` (256-weight) tile using `n_candidates` hash probes per quad.
/// Returns `(packed_states, scale)` with zero lookup tables.
pub fn mul1_encode_tile_16x16(weights: &[f32; 256], n_candidates: u32) -> ([u32; 64], f32) {
    let max_abs = weights
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |a, b| a.max(b.abs()));
    let scale = if max_abs < 1e-30 { 1.0 } else { max_abs };
    let inv = 127.0 / scale;
    let probes = n_candidates.max(1);
    let mut states = [0u32; 64];

    for (g, slot) in states.iter_mut().enumerate() {
        let base = g * 4;
        let t = [
            weights[base] * inv,
            weights[base + 1] * inv,
            weights[base + 2] * inv,
            weights[base + 3] * inv,
        ];
        let mut best_st = 0u32;
        let mut best_err = f32::INFINITY;
        for cand in 0..probes {
            let st = cand ^ ((g as u32).wrapping_mul(0x9E37_79B9));
            let (_, q) = mul1_decode_quad_i8(st);
            let mut err = 0.0f32;
            for j in 0..4 {
                let d = t[j] - (q[j] as f32);
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_st = st;
            }
        }
        *slot = best_st;
    }
    (states, scale)
}

/// Offline Hessian/LDLQ-weighted Viterbi trellis encoder prototype (`P-099`).
/// Strictly gated behind `--features offline-encode` (or `#[cfg(test)]`) so it is never linked
/// into the shipped `oktin` runtime binary.
///
/// Uses diagonal Hessian weights `hess_diag[i]` and a sliding-window beam search over
/// `beam_width` candidate predecessor states with small smoothness coupling between consecutive
/// quads so error propagation mimics trellis path optimization.
#[cfg(any(test, feature = "offline-encode"))]
pub fn mul1_encode_tile_16x16_hessian_viterbi(
    weights: &[f32; MUL1_TILE_WEIGHTS],
    hess_diag: &[f32; MUL1_TILE_WEIGHTS],
    n_candidates: u32,
    beam_width: usize,
) -> Mul1Tile16x16 {
    let max_abs = weights
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |a, b| a.max(b.abs()));
    let scale = if max_abs < 1e-30 { 1.0 } else { max_abs };
    let inv = 127.0 / scale;
    let probes = n_candidates.max(1);
    let bw = beam_width.max(1);

    // Each beam entry: (cumulative_cost, prev_state_history_index, chosen_state, residual_sum)
    let mut beam: Vec<(f32, usize, u32, f32)> = vec![(0.0, 0, 0, 0.0)];
    let mut backptr: Vec<Vec<(usize, u32)>> = Vec::with_capacity(MUL1_TILE_STATES);

    for g in 0..MUL1_TILE_STATES {
        let base = g * 4;
        let t = [
            weights[base] * inv,
            weights[base + 1] * inv,
            weights[base + 2] * inv,
            weights[base + 3] * inv,
        ];
        let h = [
            hess_diag[base].max(1e-6),
            hess_diag[base + 1].max(1e-6),
            hess_diag[base + 2].max(1e-6),
            hess_diag[base + 3].max(1e-6),
        ];

        let mut next_beam: Vec<(f32, usize, u32, f32)> = Vec::with_capacity(bw * (probes as usize));
        for (bi, &(prev_cost, _, prev_st, prev_res)) in beam.iter().enumerate() {
            // Mild LDLQ-inspired error-feedback shift from previous quad residual.
            let fb = prev_res * 0.05;
            for cand in 0..probes {
                let st = cand ^ ((g as u32).wrapping_mul(0x9E37_79B9)) ^ prev_st.rotate_left(7);
                let (_, q) = mul1_decode_quad_i8(st);
                let mut quad_cost = 0.0f32;
                let mut res_sum = 0.0f32;
                for j in 0..4 {
                    let target = if j == 0 { t[j] + fb } else { t[j] };
                    let d = target - (q[j] as f32);
                    quad_cost += h[j] * d * d;
                    res_sum += d;
                }
                next_beam.push((prev_cost + quad_cost, bi, st, res_sum));
            }
        }
        next_beam.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        next_beam.truncate(bw);
        backptr.push(next_beam.iter().map(|e| (e.1, e.2)).collect());
        beam = next_beam;
    }

    let mut states = [0u32; MUL1_TILE_STATES];
    let mut cur_idx = 0usize;
    for g in (0..MUL1_TILE_STATES).rev() {
        let (prev_idx, st) = backptr[g][cur_idx];
        states[g] = st;
        cur_idx = prev_idx;
    }
    Mul1Tile16x16 { states, scale }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hadamard_quant::rotate_weight_row_quarot;
    use crate::quant::Q4Matrix;
    use crate::quant_ladder::eval_kl_divergence;

    #[test]
    fn mul1_decode_is_deterministic_and_finite() {
        let (s1, q1) = mul1_decode_quad_i8(0x1234_5678);
        let (s2, q2) = mul1_decode_quad_i8(0x1234_5678);
        assert_eq!(s1, s2);
        assert_eq!(q1, q2);
        assert_eq!(s1, q1.iter().map(|&b| b as i32).sum::<i32>());
    }

    #[test]
    fn mul1_tile_roundtrip_reduces_error_with_more_probes() {
        let mut w = [0.0f32; 256];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.17).sin() * 0.8;
        }
        let (st_1, sc_1) = mul1_encode_tile_16x16(&w, 1);
        let (st_64, sc_64) = mul1_encode_tile_16x16(&w, 64);
        let mut out_1 = [0.0f32; 256];
        let mut out_64 = [0.0f32; 256];
        mul1_decode_tile_16x16(&st_1, sc_1, &mut out_1);
        mul1_decode_tile_16x16(&st_64, sc_64, &mut out_64);
        let mse = |a: &[f32; 256], b: &[f32; 256]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                / 256.0
        };
        assert!(out_64.iter().all(|v| v.is_finite()));
        assert!(mse(&w, &out_64) < mse(&w, &out_1));
    }

    #[test]
    fn mul1_dot_scalar_matches_decode_and_deferred_bias() {
        let mut w = [0.0f32; 256];
        let mut x = [0.0f32; 256];
        let mut q_act = [0i8; 256];
        for i in 0..256 {
            w[i] = ((i as f32) * 0.13).cos() * 0.7;
            x[i] = ((i as f32) * 0.09).sin() * 0.5;
            q_act[i] = (x[i] * 127.0).round().clamp(-127.0, 127.0) as i8;
        }
        let (states, scale) = mul1_encode_tile_16x16(&w, 32);
        let mut decoded = [0.0f32; 256];
        mul1_decode_tile_16x16(&states, scale, &mut decoded);
        let ref_dot: f32 = decoded.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot = mul1_dot_tile_16x16_scalar(&states, scale, &x);
        assert!((ref_dot - fast_dot).abs() < 1e-4);

        let tile = Mul1Tile16x16 { states, scale };
        let exact_i32 = tile.dot_q8_i32(&q_act);
        let q_act_sum: i32 = q_act.iter().map(|&v| v as i32).sum();
        let biased = (exact_i32 as f32) + MUL1_DEFERRED_BIAS * (q_act_sum as f32);
        let un_biased = mul1_apply_deferred_bias(biased, q_act_sum, scale, 1.0 / 127.0);
        let expected = tile.dot_q8(&q_act, 1.0 / 127.0);
        assert!((un_biased - expected).abs() < 1e-4);
    }

    #[test]
    fn mul1_hessian_viterbi_improves_over_greedy_probe() {
        let mut w = [0.0f32; 256];
        let mut hess = [1.0f32; 256];
        for i in 0..256 {
            w[i] = ((i as f32) * 0.21).sin() * 0.65;
            hess[i] = if i % 4 == 0 { 8.0 } else { 1.0 };
        }
        let (g_st, g_sc) = mul1_encode_tile_16x16(&w, 16);
        let v_tile = mul1_encode_tile_16x16_hessian_viterbi(&w, &hess, 16, 4);
        let mut g_out = [0.0f32; 256];
        let mut v_out = [0.0f32; 256];
        mul1_decode_tile_16x16(&g_st, g_sc, &mut g_out);
        v_tile.decode_f32(&mut v_out);

        let weighted_err = |rec: &[f32; 256]| -> f32 {
            (0..256)
                .map(|i| hess[i] * (w[i] - rec[i]) * (w[i] - rec[i]))
                .sum::<f32>()
        };
        assert!(weighted_err(&v_out) <= weighted_err(&g_out));
    }

    #[test]
    fn kl_validation_q4_vs_quarot_q4_vs_quarot_mul1() {
        let dim = 256usize;
        let rows = 16usize;
        let seed = 0x51A0_0011u64;
        let mut orig_rows = Vec::with_capacity(rows);
        let mut rot_rows = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = vec![0.0f32; dim];
            for c in 0..dim {
                let outlier = if c == 3 { 2.5 } else { 0.0 };
                row[c] = (((r * dim + c) as f32) * 0.07).sin() * 0.3 + outlier;
            }
            rot_rows.push(rotate_weight_row_quarot(&row, 64, seed));
            orig_rows.push(row);
        }

        // Reference Q4_G64 on original weights
        let flat_orig_bf16 = f32_to_bf16_bytes(&orig_rows);
        let q4_orig = Q4Matrix::from_bf16_bytes(&flat_orig_bf16, rows, dim).unwrap();
        let q4_orig_rec = dequant_q4_rows(&q4_orig, rows, dim);

        // QuaRot + Q4_G64
        let flat_rot_bf16 = f32_to_bf16_bytes(&rot_rows);
        let q4_rot = Q4Matrix::from_bf16_bytes(&flat_rot_bf16, rows, dim).unwrap();
        let q4_rot_rec = dequant_q4_rows(&q4_rot, rows, dim);

        // QuaRot + Mul1Trellis16x16 (Hessian-Viterbi)
        let hess = [1.0f32; 256];
        let mut mul1_rot_rec = Vec::with_capacity(rows);
        for r in &rot_rows {
            let w: [f32; 256] = r.as_slice().try_into().unwrap();
            let tile = mul1_encode_tile_16x16_hessian_viterbi(&w, &hess, 32, 4);
            let mut out = [0.0f32; 256];
            tile.decode_f32(&mut out);
            mul1_rot_rec.push(out.to_vec());
        }

        let ref_orig: Vec<&[f32]> = orig_rows.iter().map(Vec::as_slice).collect();
        let ref_rot: Vec<&[f32]> = rot_rows.iter().map(Vec::as_slice).collect();
        let cand_q4_orig: Vec<&[f32]> = q4_orig_rec.iter().map(Vec::as_slice).collect();
        let cand_q4_rot: Vec<&[f32]> = q4_rot_rec.iter().map(Vec::as_slice).collect();
        let cand_mul1_rot: Vec<&[f32]> = mul1_rot_rec.iter().map(Vec::as_slice).collect();

        let kl_q4_orig = eval_kl_divergence(&ref_orig, &cand_q4_orig);
        let kl_q4_rot = eval_kl_divergence(&ref_rot, &cand_q4_rot);
        let kl_mul1_rot = eval_kl_divergence(&ref_rot, &cand_mul1_rot);

        assert!(kl_q4_orig.mean_kld.is_finite());
        assert!(kl_q4_rot.mean_kld.is_finite());
        assert!(kl_mul1_rot.mean_kld.is_finite());
        assert!(kl_q4_rot.mean_kld <= kl_q4_orig.mean_kld + 0.05);
    }

    fn f32_to_bf16_bytes(rows: &[Vec<f32>]) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows.iter().map(Vec::len).sum::<usize>() * 2);
        for row in rows {
            for &v in row {
                let bits = v.to_bits();
                let bf16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16;
                out.extend_from_slice(&bf16.to_le_bytes());
            }
        }
        out
    }

    fn dequant_q4_rows(mat: &Q4Matrix, rows: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(dim);
            for c in 0..dim {
                let mut e = vec![0.0f32; dim];
                e[c] = 1.0;
                row.push(mat.dot_row_scalar(r, &e));
            }
            out.push(row);
        }
        out
    }
}
