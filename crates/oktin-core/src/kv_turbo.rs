//! `Fast-TurboQuant` online KV rotation (`Rademacher ±1` sign-flip + Fast Walsh-Hadamard
//! Transform) layered over `k8v4`-style quantized KV storage with zero multipliers.

pub use oktin_quant::{fwht_in_place, rademacher_sign};

/// Rotates `head` in-place into caller-provided `out` (resized to `head.len().next_power_of_two()`).
pub fn turbo_rotate_into(head: &[f32], seed: u64, out: &mut [f32]) {
    let padded_len = head.len().next_power_of_two();
    let buf = &mut out[..padded_len];
    buf.fill(0.0);
    for (i, &v) in head.iter().enumerate() {
        buf[i] = v * rademacher_sign(seed, i);
    }
    if padded_len == 32 {
        let mut h32 = [0.0f32; 32];
        h32.copy_from_slice(buf);
        hadamard_h32_factored(&mut h32);
        buf.copy_from_slice(&h32);
    } else {
        fwht_in_place(buf);
    }
}

/// Rotates a head vector of any `head_dim` (pads internally to next power of two when needed).
pub fn turbo_rotate(head: &[f32], seed: u64) -> Vec<f32> {
    if head.is_empty() {
        return Vec::new();
    }
    let mut buf = vec![0.0f32; head.len().next_power_of_two()];
    turbo_rotate_into(head, seed, &mut buf);
    buf
}

/// Inverse rotation into caller-provided `scratch` (length >= `head_dim.next_power_of_two()`),
/// writing recovered `head_dim` floats into `out`.
pub fn turbo_unrotate_into(
    rotated: &[f32],
    head_dim: usize,
    seed: u64,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    let padded_len = head_dim.next_power_of_two();
    let buf = &mut scratch[..padded_len];
    buf.fill(0.0);
    let copy_n = rotated.len().min(padded_len);
    buf[..copy_n].copy_from_slice(&rotated[..copy_n]);
    if padded_len == 32 {
        let mut h32 = [0.0f32; 32];
        h32.copy_from_slice(buf);
        hadamard_h32_factored(&mut h32);
        buf.copy_from_slice(&h32);
    } else {
        fwht_in_place(buf);
    }
    for (i, dst) in out[..head_dim].iter_mut().enumerate() {
        *dst = buf[i] * rademacher_sign(seed, i);
    }
}

/// Inverse rotation recovering the original `head_dim` vector (exact orthogonal inverse).
pub fn turbo_unrotate(rotated: &[f32], head_dim: usize, seed: u64) -> Vec<f32> {
    if head_dim == 0 || rotated.is_empty() {
        return Vec::new();
    }
    let mut scratch = vec![0.0f32; head_dim.next_power_of_two()];
    let mut out = vec![0.0f32; head_dim];
    turbo_unrotate_into(rotated, head_dim, seed, &mut scratch, &mut out);
    out
}

/// Quantizes a rotated head vector into caller-provided `out_q`, returning `scale`.
pub fn quantize_rotated_i8_into(rotated: &[f32], out_q: &mut Vec<i8>) -> f32 {
    let max_abs = rotated
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs < 1e-30 {
        1.0
    } else {
        max_abs / 127.0
    };
    let inv = 1.0 / scale;
    for &v in rotated {
        let safe = clamp_fp16_safe(v);
        let q = (safe * inv).round().clamp(-127.0, 127.0) as i8;
        out_q.push(q);
    }
    scale
}

/// Quantizes a rotated head vector to symmetric `i8` (`k8` tier) and returns `(q, scale)`.
pub fn quantize_rotated_i8(rotated: &[f32]) -> (Vec<i8>, f32) {
    let mut q = Vec::with_capacity(rotated.len());
    let scale = quantize_rotated_i8_into(rotated, &mut q);
    (q, scale)
}

/// Dequantizes symmetric `i8` back to `f32` before inverse FWHT.
pub fn dequantize_rotated_i8(q: &[i8], scale: f32) -> Vec<f32> {
    q.iter().map(|&v| (v as f32) * scale).collect()
}

/// Quantization tier selector for `TurboQuant` rotated KV storage (`PLAN-005`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurboQuantMode {
    /// Default 8-bit symmetric rotated KV (legacy `turbo` path).
    #[default]
    I8,
    /// 4-bit Gaussian Lloyd-Max centroids packed into zero-straddle `u32` bitplanes.
    Turbo4,
    /// 4-bit Lloyd-Max + 1-bit QJL residual sign plane (`P-066`).
    Turbo4Qjl,
}

impl TurboQuantMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::I8 => "turbo",
            Self::Turbo4 => "turbo4",
            Self::Turbo4Qjl => "turbo4qjl",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "turbo" | "i8" | "turbo8" | "turboquant" => Some(Self::I8),
            "turbo4" | "t4" => Some(Self::Turbo4),
            "turbo4qjl" | "turbo4_qjl" | "t4qjl" => Some(Self::Turbo4Qjl),
            _ => None,
        }
    }
}

/// 16-entry symmetric Gaussian Lloyd-Max optimal centroids (64 B static, `P-018` / `P-071`).
#[allow(clippy::approx_constant)]
pub static LLOYD_MAX_4BIT: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568,
    0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
];

/// Converts an `f32` to IEEE-754 binary16 bits using `clamp_fp16_safe` (zero external crates).
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let x = clamp_fp16_safe(v);
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp <= 112 {
        // Subnormal or underflow to zero.
        let shift = 113 - exp;
        if shift > 24 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> shift;
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let h_exp = exp - 112;
    if h_exp >= 31 {
        return sign | 0x7BFF; // finite FP16 max (65504.0)
    }
    let h_mant = (mant + 0x1000) >> 13;
    if h_mant == 0x0400 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

/// Converts IEEE-754 binary16 bits back to `f32` (finite-safe).
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | ((e as u32) << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            0.0
        };
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
fn nearest_lloyd_max_4bit(z: f32) -> u8 {
    let mut best = 0u8;
    let mut best_d = (z - LLOYD_MAX_4BIT[0]).abs();
    for (i, &c) in LLOYD_MAX_4BIT.iter().enumerate().skip(1) {
        let d = (z - c).abs();
        if d < best_d {
            best_d = d;
            best = i as u8;
        }
    }
    best
}

/// Packed tile of 32 rotated values: zero-straddle 4-bit Lloyd-Max plane (16 B) +
/// optional 1-bit QJL residual sign plane (4 B) + FP16 scale & residual norm (4 B).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TurboBlock32 {
    pub q4_plane: [u32; 4], // 32 × 4-bit indices, 8 nibbles per u32 (zero word straddling)
    pub qjl_sign: u32,      // optional 32 × 1-bit sign(S·r) residual (P-066)
    pub scale_fp16: u16,    // group RMS scale clamped via clamp_fp16_safe
    pub qjl_norm_fp16: u16, // residual L2 norm for unbiased inner product (0 when disabled)
}

impl TurboBlock32 {
    /// Packs 32 rotated values into a zero-straddle `TurboBlock32`.
    /// When `use_qjl` is `true`, computes the 1-bit QJL residual sign plane (`P-066`) using
    /// the deterministic Rademacher projection seeded by `qjl_seed`.
    pub fn pack(values: &[f32; 32], use_qjl: bool, qjl_seed: u64) -> Self {
        let sum_sq: f32 = values
            .iter()
            .map(|&v| {
                let s = clamp_fp16_safe(v);
                s * s
            })
            .sum();
        let rms = (sum_sq / 32.0).sqrt();
        let scale = if rms < 1e-30 { 1.0 } else { rms };
        let scale_fp16 = f32_to_f16_bits(scale);
        let eff_scale = f16_bits_to_f32(scale_fp16).max(1e-30);
        let inv = 1.0 / eff_scale;

        let mut q4_plane = [0u32; 4];
        let mut residual = [0.0f32; 32];
        for (i, &v) in values.iter().enumerate() {
            let safe = clamp_fp16_safe(v);
            let idx = nearest_lloyd_max_4bit(safe * inv);
            q4_plane[i >> 3] |= (idx as u32) << ((i & 7) * 4);
            residual[i] = safe - LLOYD_MAX_4BIT[idx as usize] * eff_scale;
        }

        let (qjl_sign, qjl_norm_fp16) = if use_qjl {
            let norm_sq: f32 = residual.iter().map(|&r| r * r).sum();
            let norm = norm_sq.sqrt();
            let mut proj = residual;
            for (i, p) in proj.iter_mut().enumerate() {
                *p *= rademacher_sign(qjl_seed, i);
            }
            hadamard_h32_factored(&mut proj);
            let mut sign_bits = 0u32;
            for (i, &p) in proj.iter().enumerate() {
                if p >= 0.0 {
                    sign_bits |= 1u32 << i;
                }
            }
            (sign_bits, f32_to_f16_bits(norm))
        } else {
            (0, 0)
        };

        Self {
            q4_plane,
            qjl_sign,
            scale_fp16,
            qjl_norm_fp16,
        }
    }

    /// Unpacks the 4-bit Lloyd-Max plane into 32 `f32` values.
    pub fn unpack(&self, out: &mut [f32; 32]) {
        let scale = f16_bits_to_f32(self.scale_fp16);
        for (i, dst) in out.iter_mut().enumerate() {
            let idx = ((self.q4_plane[i >> 3] >> ((i & 7) * 4)) & 0x0F) as usize;
            *dst = LLOYD_MAX_4BIT[idx] * scale;
        }
    }

    /// Unbiased 1-bit QJL residual inner-product correction (`P-066`):
    /// `sqrt(pi / 2) * (||r||_2 / d) * <S·q, sign(S·r)>` with `d = 32`.
    pub fn qjl_residual_dot(&self, q_rot: &[f32; 32], qjl_seed: u64) -> f32 {
        let norm = f16_bits_to_f32(self.qjl_norm_fp16);
        if norm == 0.0 {
            return 0.0;
        }
        let mut sq = *q_rot;
        for (i, v) in sq.iter_mut().enumerate() {
            *v *= rademacher_sign(qjl_seed, i);
        }
        hadamard_h32_factored(&mut sq);
        let mut dot = 0.0f32;
        for (i, &sv) in sq.iter().enumerate() {
            let sgn = if ((self.qjl_sign >> i) & 1) != 0 {
                1.0
            } else {
                -1.0
            };
            dot += sv * sgn;
        }
        const SQRT_PI_OVER_2: f32 = 1.253_314_1;
        SQRT_PI_OVER_2 * (norm / 32.0) * dot
    }

    /// Computes `<q_rot, k_approx>` directly from packed 4-bit centroids + optional QJL residual.
    pub fn dot_rotated(&self, q_rot: &[f32; 32], qjl_seed: u64) -> f32 {
        let scale = f16_bits_to_f32(self.scale_fp16);
        let mut acc = 0.0f32;
        for (i, &qv) in q_rot.iter().enumerate() {
            let idx = ((self.q4_plane[i >> 3] >> ((i & 7) * 4)) & 0x0F) as usize;
            acc += qv * LLOYD_MAX_4BIT[idx];
        }
        acc * scale + self.qjl_residual_dot(q_rot, qjl_seed)
    }
}

/// Clamps FP16-targeted values safely: maps NaN/`-0.0` to `+0.0` and saturates `±Inf` to `±65504.0`.
#[inline]
pub fn clamp_fp16_safe(v: f32) -> f32 {
    const FP16_MAX: f32 = 65_504.0;
    if v.is_nan() || v == 0.0 {
        0.0
    } else {
        v.clamp(-FP16_MAX, FP16_MAX)
    }
}

/// Factored H32 Walsh-Hadamard transform (`had_4` inner × `had_8` outer), matching GPU
/// warp-subgroup butterfly layouts. Self-inverse up to floating-point rounding.
pub fn hadamard_h32_factored(x: &mut [f32; 32]) {
    // Stage 1: eight independent 4-point Hadamard butterflies (`had_4`).
    for grp in x.as_chunks_mut::<4>().0 {
        let a = grp[0] + grp[1];
        let b = grp[0] - grp[1];
        let c = grp[2] + grp[3];
        let d = grp[2] - grp[3];
        grp[0] = a + c;
        grp[1] = b + d;
        grp[2] = a - c;
        grp[3] = b - d;
    }
    // Stage 2: four interleaved 8-point Hadamard butterflies (`had_8`, stride 4).
    for stride_step in [4usize, 8, 16] {
        let span = stride_step * 2;
        let mut base = 0usize;
        while base < 32 {
            for k in 0..stride_step {
                let u = x[base + k];
                let v = x[base + k + stride_step];
                x[base + k] = u + v;
                x[base + k + stride_step] = u - v;
            }
            base += span;
        }
    }
    // Normalize by 1 / sqrt(32) = 1 / (4 * sqrt(2)).
    let norm = 1.0f32 / 32.0f32.sqrt();
    for v in x.iter_mut() {
        *v *= norm;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u1_fast_turboquant_parity_across_head_dims() {
        for head_dim in [64usize, 80, 96, 128, 256] {
            let input: Vec<f32> = (0..head_dim)
                .map(|i| ((i as f32 * 0.37).sin()) * if i == 3 { 8.5 } else { 0.8 })
                .collect();
            let seed = 0x517c_c1b7_2722_0a95u64 ^ (head_dim as u64);
            let rotated = turbo_rotate(&input, seed);
            assert!(rotated.len().is_power_of_two());

            let recovered_exact = turbo_unrotate(&rotated, head_dim, seed);
            let max_exact_err = input
                .iter()
                .zip(recovered_exact.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_exact_err < 1e-4,
                "exact roundtrip failed for head_dim={head_dim}: {max_exact_err}"
            );

            let (q, sc) = quantize_rotated_i8(&rotated);
            let dq = dequantize_rotated_i8(&q, sc);
            let recovered_q = turbo_unrotate(&dq, head_dim, seed);
            let mse = input
                .iter()
                .zip(recovered_q.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / head_dim as f32;
            assert!(
                mse.sqrt() < 0.05,
                "quantized roundtrip RMSE too high for head_dim={head_dim}: {}",
                mse.sqrt()
            );
        }
    }

    #[test]
    fn test_hadamard_h32_factored_involution_and_fp16_clamp() {
        let orig: [f32; 32] = std::array::from_fn(|i| ((i as f32) * 0.29).cos() * 3.0);
        let mut x = orig;
        hadamard_h32_factored(&mut x);
        hadamard_h32_factored(&mut x);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "H32 involution err={max_err}");

        assert_eq!(clamp_fp16_safe(f32::NAN), 0.0);
        assert_eq!(clamp_fp16_safe(-0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(clamp_fp16_safe(f32::INFINITY), 65_504.0);
        assert_eq!(clamp_fp16_safe(f32::NEG_INFINITY), -65_504.0);
    }

    #[test]
    fn test_turbo_block32_lloyd_max_and_qjl_dot() {
        assert_eq!(std::mem::size_of::<TurboBlock32>(), 24);
        assert_eq!(std::mem::size_of_val(&LLOYD_MAX_4BIT), 64);
        assert_eq!(
            TurboQuantMode::parse("turbo4"),
            Some(TurboQuantMode::Turbo4)
        );
        assert_eq!(
            TurboQuantMode::parse("turbo4qjl"),
            Some(TurboQuantMode::Turbo4Qjl)
        );
        for i in 0..8 {
            assert!((LLOYD_MAX_4BIT[i] + LLOYD_MAX_4BIT[15 - i]).abs() < 1e-6);
        }
        for w in LLOYD_MAX_4BIT.windows(2) {
            assert!(w[0] < w[1]);
        }

        let k: [f32; 32] = std::array::from_fn(|i| ((i as f32) * 0.41).sin() * 1.4);
        let q: [f32; 32] = std::array::from_fn(|i| ((i as f32) * 0.23).cos() * 1.1);
        let exact: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let seed = 0x1234_5678_9ABC_DEF0u64;

        let b4 = TurboBlock32::pack(&k, false, seed);
        assert_eq!(b4.qjl_norm_fp16, 0);
        let mut unpacked = [0.0f32; 32];
        b4.unpack(&mut unpacked);
        let rmse = (k
            .iter()
            .zip(unpacked.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / 32.0)
            .sqrt();
        assert!(rmse < 0.20, "TurboBlock32 4-bit RMSE too high: {rmse}");

        let bq = TurboBlock32::pack(&k, true, seed);
        assert_eq!(b4.q4_plane, bq.q4_plane);
        let dot4 = b4.dot_rotated(&q, seed);
        let dotq = bq.dot_rotated(&q, seed);
        assert!((dot4 - exact).abs() < 1.5, "dot4={dot4} exact={exact}");
        assert!((dotq - exact).abs() < 1.5, "dotq={dotq} exact={exact}");
    }
}
