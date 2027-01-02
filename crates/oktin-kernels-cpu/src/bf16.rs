#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::bf16_to_f32;

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_bf16_f32_avx2(row_bytes: &[u8], vec: &[f32]) -> f32 {
    // SAFETY: Caller guarantees AVX2+FMA support; loop bounds clamp `i` within `n = vec.len().min(row_bytes.len() / 2)`.
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 2);
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        let raw_ptr = row_bytes.as_ptr();
        let vec_ptr = vec.as_ptr();

        while i + 8 <= n {
            let halfs = _mm_loadu_si128(raw_ptr.add(i * 2) as *const __m128i);
            let ints = _mm256_cvtepu16_epi32(halfs);
            let shifted = _mm256_slli_epi32(ints, 16);
            let w_ps = _mm256_castsi256_ps(shifted);
            let v_ps = _mm256_loadu_ps(vec_ptr.add(i));
            acc = _mm256_fmadd_ps(w_ps, v_ps, acc);
            i += 8;
        }

        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
        while i < n {
            let b0 = *raw_ptr.add(i * 2);
            let b1 = *raw_ptr.add(i * 2 + 1);
            sum += bf16_to_f32(u16::from_le_bytes([b0, b1])) * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

/// 4x3 zero-spill tiled BF16 dot-product accumulating over `k0..k1` into `acc4x3`.
/// Uses 12 YMM accumulators + 3 YMM `x` vectors + 1 YMM `w` vector = 16/16 YMM registers (zero spills).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `k0 <= k1 <= min(in_dim, vecs[t].len())`,
/// and `data.len() >= (r0 + 4) * in_dim * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_bf16_4x3_avx2_kslice(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vecs: [&[f32]; 3],
    acc4x3: &mut [[f32; 3]; 4],
) {
    unsafe {
        use std::arch::x86_64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let wp = [
            base.add(r0 * stride),
            base.add((r0 + 1) * stride),
            base.add((r0 + 2) * stride),
            base.add((r0 + 3) * stride),
        ];
        let xp = [vecs[0].as_ptr(), vecs[1].as_ptr(), vecs[2].as_ptr()];
        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a02 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut a12 = _mm256_setzero_ps();
        let mut a20 = _mm256_setzero_ps();
        let mut a21 = _mm256_setzero_ps();
        let mut a22 = _mm256_setzero_ps();
        let mut a30 = _mm256_setzero_ps();
        let mut a31 = _mm256_setzero_ps();
        let mut a32 = _mm256_setzero_ps();
        let mut i = k0;
        while i + 8 <= k1 {
            let x0 = _mm256_loadu_ps(xp[0].add(i));
            let x1 = _mm256_loadu_ps(xp[1].add(i));
            let x2 = _mm256_loadu_ps(xp[2].add(i));

            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[0].add(i * 2) as *const __m128i)),
                16,
            ));
            a00 = _mm256_fmadd_ps(w0, x0, a00);
            a01 = _mm256_fmadd_ps(w0, x1, a01);
            a02 = _mm256_fmadd_ps(w0, x2, a02);

            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[1].add(i * 2) as *const __m128i)),
                16,
            ));
            a10 = _mm256_fmadd_ps(w1, x0, a10);
            a11 = _mm256_fmadd_ps(w1, x1, a11);
            a12 = _mm256_fmadd_ps(w1, x2, a12);

            let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[2].add(i * 2) as *const __m128i)),
                16,
            ));
            a20 = _mm256_fmadd_ps(w2, x0, a20);
            a21 = _mm256_fmadd_ps(w2, x1, a21);
            a22 = _mm256_fmadd_ps(w2, x2, a22);

            let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[3].add(i * 2) as *const __m128i)),
                16,
            ));
            a30 = _mm256_fmadd_ps(w3, x0, a30);
            a31 = _mm256_fmadd_ps(w3, x1, a31);
            a32 = _mm256_fmadd_ps(w3, x2, a32);

            i += 8;
        }
        let hsum = |a: __m256| {
            let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            _mm_cvtss_f32(s)
        };
        acc4x3[0][0] += hsum(a00);
        acc4x3[0][1] += hsum(a01);
        acc4x3[0][2] += hsum(a02);
        acc4x3[1][0] += hsum(a10);
        acc4x3[1][1] += hsum(a11);
        acc4x3[1][2] += hsum(a12);
        acc4x3[2][0] += hsum(a20);
        acc4x3[2][1] += hsum(a21);
        acc4x3[2][2] += hsum(a22);
        acc4x3[3][0] += hsum(a30);
        acc4x3[3][1] += hsum(a31);
        acc4x3[3][2] += hsum(a32);
        while i < k1 {
            let x0 = *xp[0].add(i);
            let x1 = *xp[1].add(i);
            let x2 = *xp[2].add(i);
            for r in 0..4 {
                let p = wp[r];
                let w = bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)]));
                acc4x3[r][0] += w * x0;
                acc4x3[r][1] += w * x1;
                acc4x3[r][2] += w * x2;
            }
            i += 1;
        }
    }
}

/// 4-row BF16 dot-product accumulating over `k0..k1` into `acc4`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support, `k0 <= k1 <= min(in_dim, vec.len())`,
/// and `data.len() >= (r0 + 4) * in_dim * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_bf16_4rows_avx2_kslice(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vec: &[f32],
    acc4: &mut [f32; 4],
) {
    unsafe {
        use std::arch::x86_64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let wp = [
            base.add(r0 * stride),
            base.add((r0 + 1) * stride),
            base.add((r0 + 2) * stride),
            base.add((r0 + 3) * stride),
        ];
        let xp = vec.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut b0 = _mm256_setzero_ps();
        let mut b1 = _mm256_setzero_ps();
        let mut b2 = _mm256_setzero_ps();
        let mut b3 = _mm256_setzero_ps();
        let mut i = k0;
        // 2x K-unrolling: 8 YMM accumulators + 2 x + 4 w = 14/16 YMM registers (zero spills).
        while i + 16 <= k1 {
            let x0 = _mm256_loadu_ps(xp.add(i));
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            let w0a = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[0].add(i * 2) as *const __m128i)),
                16,
            ));
            let w1a = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[1].add(i * 2) as *const __m128i)),
                16,
            ));
            let w2a = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[2].add(i * 2) as *const __m128i)),
                16,
            ));
            let w3a = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[3].add(i * 2) as *const __m128i)),
                16,
            ));
            a0 = _mm256_fmadd_ps(w0a, x0, a0);
            a1 = _mm256_fmadd_ps(w1a, x0, a1);
            a2 = _mm256_fmadd_ps(w2a, x0, a2);
            a3 = _mm256_fmadd_ps(w3a, x0, a3);

            let j = i + 8;
            let w0b = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[0].add(j * 2) as *const __m128i)),
                16,
            ));
            let w1b = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[1].add(j * 2) as *const __m128i)),
                16,
            ));
            let w2b = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[2].add(j * 2) as *const __m128i)),
                16,
            ));
            let w3b = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[3].add(j * 2) as *const __m128i)),
                16,
            ));
            b0 = _mm256_fmadd_ps(w0b, x1, b0);
            b1 = _mm256_fmadd_ps(w1b, x1, b1);
            b2 = _mm256_fmadd_ps(w2b, x1, b2);
            b3 = _mm256_fmadd_ps(w3b, x1, b3);
            i += 16;
        }
        a0 = _mm256_add_ps(a0, b0);
        a1 = _mm256_add_ps(a1, b1);
        a2 = _mm256_add_ps(a2, b2);
        a3 = _mm256_add_ps(a3, b3);
        while i + 8 <= k1 {
            let x = _mm256_loadu_ps(xp.add(i));
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[0].add(i * 2) as *const __m128i)),
                16,
            ));
            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[1].add(i * 2) as *const __m128i)),
                16,
            ));
            let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[2].add(i * 2) as *const __m128i)),
                16,
            ));
            let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[3].add(i * 2) as *const __m128i)),
                16,
            ));
            a0 = _mm256_fmadd_ps(w0, x, a0);
            a1 = _mm256_fmadd_ps(w1, x, a1);
            a2 = _mm256_fmadd_ps(w2, x, a2);
            a3 = _mm256_fmadd_ps(w3, x, a3);
            i += 8;
        }
        let hsum = |a: __m256| {
            let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            _mm_cvtss_f32(s)
        };
        acc4[0] += hsum(a0);
        acc4[1] += hsum(a1);
        acc4[2] += hsum(a2);
        acc4[3] += hsum(a3);
        while i < k1 {
            let xv = *xp.add(i);
            for r in 0..4 {
                let p = wp[r];
                acc4[r] += bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)])) * xv;
            }
            i += 1;
        }
    }
}

/// 4x4 zero-spill tiled BF16 dot-product for AVX-512F (21/32 ZMM registers).
///
/// # Safety
/// Caller must guarantee AVX-512F support, `k0 <= k1 <= min(in_dim, vecs[t].len())`,
/// and `data.len() >= (r0 + 4) * in_dim * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_bf16_4x4_avx512_kslice(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vecs: [&[f32]; 4],
    acc4x4: &mut [[f32; 4]; 4],
) {
    unsafe {
        use std::arch::x86_64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let wp = [
            base.add(r0 * stride),
            base.add((r0 + 1) * stride),
            base.add((r0 + 2) * stride),
            base.add((r0 + 3) * stride),
        ];
        let xp = [
            vecs[0].as_ptr(),
            vecs[1].as_ptr(),
            vecs[2].as_ptr(),
            vecs[3].as_ptr(),
        ];
        let mut acc = [[_mm512_setzero_ps(); 4]; 4];
        let mut i = k0;
        while i + 16 <= k1 {
            let x0 = _mm512_loadu_ps(xp[0].add(i));
            let x1 = _mm512_loadu_ps(xp[1].add(i));
            let x2 = _mm512_loadu_ps(xp[2].add(i));
            let x3 = _mm512_loadu_ps(xp[3].add(i));
            for r in 0..4 {
                let w = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp[r].add(i * 2) as *const __m256i)),
                    16,
                ));
                acc[r][0] = _mm512_fmadd_ps(w, x0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(w, x1, acc[r][1]);
                acc[r][2] = _mm512_fmadd_ps(w, x2, acc[r][2]);
                acc[r][3] = _mm512_fmadd_ps(w, x3, acc[r][3]);
            }
            i += 16;
        }
        for r in 0..4 {
            for t in 0..4 {
                acc4x4[r][t] += _mm512_reduce_add_ps(acc[r][t]);
            }
        }
        while i < k1 {
            let x0 = *xp[0].add(i);
            let x1 = *xp[1].add(i);
            let x2 = *xp[2].add(i);
            let x3 = *xp[3].add(i);
            for r in 0..4 {
                let p = wp[r];
                let w = bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)]));
                acc4x4[r][0] += w * x0;
                acc4x4[r][1] += w * x1;
                acc4x4[r][2] += w * x2;
                acc4x4[r][3] += w * x3;
            }
            i += 1;
        }
    }
}

/// 4-row BF16 dot-product for AVX-512F accumulating over `k0..k1`.
///
/// # Safety
/// Caller must guarantee AVX-512F support, `k0 <= k1 <= min(in_dim, vec.len())`,
/// and `data.len() >= (r0 + 4) * in_dim * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_bf16_4rows_avx512_kslice(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vec: &[f32],
    acc4: &mut [f32; 4],
) {
    unsafe {
        use std::arch::x86_64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let wp = [
            base.add(r0 * stride),
            base.add((r0 + 1) * stride),
            base.add((r0 + 2) * stride),
            base.add((r0 + 3) * stride),
        ];
        let xp = vec.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut i = k0;
        while i + 16 <= k1 {
            let x = _mm512_loadu_ps(xp.add(i));
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp[0].add(i * 2) as *const __m256i)),
                16,
            ));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp[1].add(i * 2) as *const __m256i)),
                16,
            ));
            let w2 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp[2].add(i * 2) as *const __m256i)),
                16,
            ));
            let w3 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp[3].add(i * 2) as *const __m256i)),
                16,
            ));
            a0 = _mm512_fmadd_ps(w0, x, a0);
            a1 = _mm512_fmadd_ps(w1, x, a1);
            a2 = _mm512_fmadd_ps(w2, x, a2);
            a3 = _mm512_fmadd_ps(w3, x, a3);
            i += 16;
        }
        acc4[0] += _mm512_reduce_add_ps(a0);
        acc4[1] += _mm512_reduce_add_ps(a1);
        acc4[2] += _mm512_reduce_add_ps(a2);
        acc4[3] += _mm512_reduce_add_ps(a3);
        while i < k1 {
            let xv = *xp.add(i);
            for r in 0..4 {
                let p = wp[r];
                acc4[r] += bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)])) * xv;
            }
            i += 1;
        }
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_f32_f32_avx2(row_bytes: &[u8], vec: &[f32]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 4);
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        let raw_ptr = row_bytes.as_ptr() as *const f32;
        let vec_ptr = vec.as_ptr();

        while i + 8 <= n {
            let w_ps = _mm256_loadu_ps(raw_ptr.add(i));
            let v_ps = _mm256_loadu_ps(vec_ptr.add(i));
            acc = _mm256_fmadd_ps(w_ps, v_ps, acc);
            i += 8;
        }

        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
        while i < n {
            let b_off = i * 4;
            let w = f32::from_le_bytes([
                row_bytes[b_off],
                row_bytes[b_off + 1],
                row_bytes[b_off + 2],
                row_bytes[b_off + 3],
            ]);
            sum += w * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

/// # Safety
/// Caller must guarantee AVX-512F support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_f32_f32_avx512(row_bytes: &[u8], vec: &[f32]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = vec.len().min(row_bytes.len() / 4);
        let mut i = 0usize;
        let mut acc = _mm512_setzero_ps();
        let raw_ptr = row_bytes.as_ptr() as *const f32;
        let vec_ptr = vec.as_ptr();

        while i + 16 <= n {
            let w_ps = _mm512_loadu_ps(raw_ptr.add(i));
            let v_ps = _mm512_loadu_ps(vec_ptr.add(i));
            acc = _mm512_fmadd_ps(w_ps, v_ps, acc);
            i += 16;
        }

        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            let b_off = i * 4;
            let w = f32::from_le_bytes([
                row_bytes[b_off],
                row_bytes[b_off + 1],
                row_bytes[b_off + 2],
                row_bytes[b_off + 3],
            ]);
            sum += w * *vec_ptr.add(i);
            i += 1;
        }
        sum
    }
}

/// 4x4 zero-spill tiled BF16 dot-product for AArch64 NEON (21/32 vector registers).
///
/// # Safety
/// Caller must guarantee AArch64 NEON support, `k0 <= k1 <= min(in_dim, vecs[t].len())`,
/// and `data.len() >= (r0 + 4) * in_dim * 2`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_bf16_4x4_neon_kslice(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vecs: [&[f32]; 4],
    acc4x4: &mut [[f32; 4]; 4],
) {
    unsafe {
        use std::arch::aarch64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let wp = [
            base.add(r0 * stride),
            base.add((r0 + 1) * stride),
            base.add((r0 + 2) * stride),
            base.add((r0 + 3) * stride),
        ];
        let xp = [
            vecs[0].as_ptr(),
            vecs[1].as_ptr(),
            vecs[2].as_ptr(),
            vecs[3].as_ptr(),
        ];
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut i = k0;
        while i + 4 <= k1 {
            let x0 = vld1q_f32(xp[0].add(i));
            let x1 = vld1q_f32(xp[1].add(i));
            let x2 = vld1q_f32(xp[2].add(i));
            let x3 = vld1q_f32(xp[3].add(i));
            for r in 0..4 {
                let w = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                    vld1_u8(wp[r].add(i * 2)),
                ))));
                acc[r][0] = vfmaq_f32(acc[r][0], w, x0);
                acc[r][1] = vfmaq_f32(acc[r][1], w, x1);
                acc[r][2] = vfmaq_f32(acc[r][2], w, x2);
                acc[r][3] = vfmaq_f32(acc[r][3], w, x3);
            }
            i += 4;
        }
        for r in 0..4 {
            for t in 0..4 {
                acc4x4[r][t] += vaddvq_f32(acc[r][t]);
            }
        }
        while i < k1 {
            let x0 = *xp[0].add(i);
            let x1 = *xp[1].add(i);
            let x2 = *xp[2].add(i);
            let x3 = *xp[3].add(i);
            for r in 0..4 {
                let p = wp[r];
                let w = bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)]));
                acc4x4[r][0] += w * x0;
                acc4x4[r][1] += w * x1;
                acc4x4[r][2] += w * x2;
                acc4x4[r][3] += w * x3;
            }
            i += 1;
        }
    }
}

/// 4-row BF16 dot-product for AArch64 NEON accumulating over `k0..k1`.
///
/// # Safety
/// Caller must guarantee AArch64 NEON support, `k0 <= k1 <= min(in_dim, vec.len())`,
/// and `data.len() >= (r0 + 4) * in_dim * 2`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_bf16_4rows_neon_kslice(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vec: &[f32],
    acc4: &mut [f32; 4],
) {
    unsafe {
        use std::arch::aarch64::*;
        let stride = in_dim * 2;
        let base = data.as_ptr();
        let wp = [
            base.add(r0 * stride),
            base.add((r0 + 1) * stride),
            base.add((r0 + 2) * stride),
            base.add((r0 + 3) * stride),
        ];
        let xp = vec.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut i = k0;
        while i + 4 <= k1 {
            let x = vld1q_f32(xp.add(i));
            let w0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(wp[0].add(i * 2)),
            ))));
            let w1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(wp[1].add(i * 2)),
            ))));
            let w2 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(wp[2].add(i * 2)),
            ))));
            let w3 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vreinterpret_u16_u8(
                vld1_u8(wp[3].add(i * 2)),
            ))));
            a0 = vfmaq_f32(a0, w0, x);
            a1 = vfmaq_f32(a1, w1, x);
            a2 = vfmaq_f32(a2, w2, x);
            a3 = vfmaq_f32(a3, w3, x);
            i += 4;
        }
        acc4[0] += vaddvq_f32(a0);
        acc4[1] += vaddvq_f32(a1);
        acc4[2] += vaddvq_f32(a2);
        acc4[3] += vaddvq_f32(a3);
        while i < k1 {
            let xv = *xp.add(i);
            for r in 0..4 {
                let p = wp[r];
                acc4[r] += bf16_to_f32(u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)])) * xv;
            }
            i += 1;
        }
    }
}
