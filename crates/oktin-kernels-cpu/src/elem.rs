#[cfg(target_arch = "x86_64")]
use crate::bf16_to_f32;

#[inline(always)]
pub fn softcap(s: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * (s / cap).tanh() } else { s }
}

/// Single-pass online-softmax attention for one (token, head) over `seq` cached positions.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn attn_head_body<D, A>(
    qh: &[f32],
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_h: &mut [f32],
    dot: D,
    axpy: A,
) where
    D: Fn(&[f32], &[u16]) -> f32,
    A: Fn(&mut [f32], f32, f32, &[u16]),
{
    let mut max_s = f32::NEG_INFINITY;
    let mut sum_exp = 0.0f32;
    for p in 0..seq {
        let kh = &kcol[p * hd..(p + 1) * hd];
        let vh = &vcol[p * hd..(p + 1) * hd];
        let mut s = dot(qh, kh) * scale;
        if attn_softcap > 0.0 {
            s = softcap(s, attn_softcap);
        }
        if !s.is_finite() {
            continue;
        }
        if s > max_s {
            let corr = if max_s.is_finite() {
                (max_s - s).exp()
            } else {
                0.0
            };
            sum_exp = sum_exp * corr + 1.0;
            axpy(out_h, corr, 1.0, vh);
            max_s = s;
        } else {
            let w = (s - max_s).exp();
            sum_exp += w;
            axpy(out_h, 1.0, w, vh);
        }
    }
    let inv = 1.0 / sum_exp.max(1e-12);
    for o in out_h.iter_mut() {
        *o *= inv;
    }
}

/// Fast minimax approximation of `exp(x)` on AVX2 (relative error `< 1e-6` for `x ∈ [-87, 88]`).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn fast_exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let orig_x = x;
    let is_nan = _mm256_cmp_ps(orig_x, orig_x, _CMP_UNORD_Q);
    let lo = _mm256_set1_ps(-88.376_26);
    let hi = _mm256_set1_ps(88.376_26);
    let x = _mm256_max_ps(_mm256_min_ps(orig_x, hi), lo);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let n = _mm256_round_ps(
        _mm256_mul_ps(x, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(n, ln2_hi, x);
    let r = _mm256_fnmadd_ps(n, ln2_lo, r);
    let c5 = _mm256_set1_ps(1.987_569_2e-4);
    let c4 = _mm256_set1_ps(1.398_199_9e-3);
    let c3 = _mm256_set1_ps(8.333_452e-3);
    let c2 = _mm256_set1_ps(4.166_579_6e-2);
    let c1 = _mm256_set1_ps(1.666_666_6e-1);
    let c0 = _mm256_set1_ps(5.0e-1);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    let r2 = _mm256_mul_ps(r, r);
    let poly = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    let ni = _mm256_cvtps_epi32(n);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_blendv_ps(_mm256_mul_ps(poly, pow2n), orig_x, is_nan)
}

/// Fast vectorized `silu(g) * u` epilogue on AVX2 using `fast_exp_ps_avx2`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn silu_mul_inplace_avx2(u: &mut [f32], g: &[f32]) {
    unsafe {
        use std::arch::x86_64::*;
        let n = u.len().min(g.len());
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let neg_cutoff = _mm256_set1_ps(-88.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let gv = _mm256_loadu_ps(g.as_ptr().add(i));
            let uv = _mm256_loadu_ps(u.as_ptr().add(i));
            let ev = fast_exp_ps_avx2(_mm256_sub_ps(zero, gv));
            let raw_sig = _mm256_div_ps(gv, _mm256_add_ps(one, ev));
            let underflow_mask = _mm256_cmp_ps::<_CMP_LT_OQ>(gv, neg_cutoff);
            let sig = _mm256_blendv_ps(raw_sig, zero, underflow_mask);
            _mm256_storeu_ps(u.as_mut_ptr().add(i), _mm256_mul_ps(uv, sig));
            i += 8;
        }
        while i < n {
            let gv = g[i];
            let sig = if gv < -88.0 {
                0.0
            } else {
                gv / (1.0 + (-gv).exp())
            };
            u[i] *= sig;
            i += 1;
        }
    }
}

/// Fast 8-wide AVX2 exponential for softmax inputs (`x <= 0.0`).
///
/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn fast_exp_softmax_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let vmin = _mm256_set1_ps(-88.0);
    let vzero = _mm256_setzero_ps();
    let vpos_inf = _mm256_set1_ps(f32::INFINITY);

    let le_min = _mm256_cmp_ps(x, vmin, _CMP_LE_OQ);
    let is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    let is_pos_inf = _mm256_cmp_ps(x, vpos_inf, _CMP_EQ_OQ);
    let flush_zero = _mm256_or_ps(_mm256_or_ps(le_min, is_nan), is_pos_inf);

    let xc = _mm256_andnot_ps(flush_zero, _mm256_min_ps(_mm256_max_ps(x, vmin), vzero));

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75_f32);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6_f32);

    let n = _mm256_round_ps(
        _mm256_mul_ps(xc, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c1);

    let n_i32 = _mm256_cvtps_epi32(n);
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(n_i32, _mm256_set1_epi32(127)), 23);
    let pow2n = _mm256_castsi256_ps(exp_bits);
    _mm256_andnot_ps(flush_zero, _mm256_mul_ps(p, pow2n))
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn bf16_dot_f32_avx2(q: &[f32], k: &[u16]) -> f32 {
    unsafe {
        use std::arch::x86_64::*;
        let n = q.len().min(k.len());
        let (qp, kp) = (q.as_ptr(), k.as_ptr());
        let load_bf16 = |p: *const u16| -> __m256 {
            _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)),
                16,
            ))
        };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), load_bf16(kp.add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), load_bf16(kp.add(i + 8)), a1);
            i += 16;
        }
        if i + 8 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), load_bf16(kp.add(i)), a0);
            i += 8;
        }
        let acc = _mm256_add_ps(a0, a1);
        let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        let mut r = _mm_cvtss_f32(s);
        while i < n {
            r += *qp.add(i) * bf16_to_f32(*kp.add(i));
            i += 1;
        }
        r
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn bf16_scale_axpy_avx2(o: &mut [f32], corr: f32, w: f32, v: &[u16]) {
    unsafe {
        use std::arch::x86_64::*;
        let n = o.len().min(v.len());
        let (op, vp) = (o.as_mut_ptr(), v.as_ptr());
        let (cv, wv) = (_mm256_set1_ps(corr), _mm256_set1_ps(w));
        let mut i = 0usize;
        while i + 8 <= n {
            let vf = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(vp.add(i) as *const __m128i)),
                16,
            ));
            let ov = _mm256_mul_ps(_mm256_loadu_ps(op.add(i)), cv);
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(wv, vf, ov));
            i += 8;
        }
        while i < n {
            *op.add(i) = *op.add(i) * corr + w * bf16_to_f32(*vp.add(i));
            i += 1;
        }
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support and `group <= 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn_gqa_group_avx2(
    q_grp: &[f32],
    group: usize,
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_grp: &mut [f32],
) {
    use std::arch::x86_64::*;
    const BC: usize = 16;
    let mut max_s = [f32::NEG_INFINITY; 16];
    let mut sum_exp = [0.0f32; 16];
    let mut scores = [[f32::NEG_INFINITY; BC]; 16];
    let mut tile_max = [f32::NEG_INFINITY; 16];

    let mut p_base = 0usize;
    while p_base < seq {
        let len = (seq - p_base).min(BC);
        for gi in 0..group {
            scores[gi] = [f32::NEG_INFINITY; BC];
            tile_max[gi] = f32::NEG_INFINITY;
        }
        #[allow(clippy::needless_range_loop)]
        for k in 0..len {
            let p = p_base + k;
            let kh = &kcol[p * hd..(p + 1) * hd];
            for gi in 0..group {
                let qh = &q_grp[gi * hd..(gi + 1) * hd];
                let mut s = unsafe { bf16_dot_f32_avx2(qh, kh) } * scale;
                if attn_softcap > 0.0 {
                    s = softcap(s, attn_softcap);
                }
                if s.is_finite() {
                    scores[gi][k] = s;
                    if s > tile_max[gi] {
                        tile_max[gi] = s;
                    }
                }
            }
        }
        for gi in 0..group {
            let tmax = tile_max[gi];
            if !tmax.is_finite() {
                continue;
            }
            let out_h = &mut out_grp[gi * hd..(gi + 1) * hd];
            let new_max = max_s[gi].max(tmax);
            if new_max > max_s[gi] {
                let corr = if max_s[gi].is_finite() {
                    (max_s[gi] - new_max).exp()
                } else {
                    0.0
                };
                sum_exp[gi] *= corr;
                if corr == 0.0 {
                    out_h.fill(0.0);
                } else if corr != 1.0 {
                    let vc = _mm256_set1_ps(corr);
                    let mut d = 0usize;
                    while d + 8 <= hd {
                        unsafe {
                            let op = out_h.as_mut_ptr().add(d);
                            _mm256_storeu_ps(op, _mm256_mul_ps(_mm256_loadu_ps(op), vc));
                        }
                        d += 8;
                    }
                    while d < hd {
                        out_h[d] *= corr;
                        d += 1;
                    }
                }
                max_s[gi] = new_max;
            }
            let vmax = _mm256_set1_ps(new_max);
            let mut weights = [0.0f32; BC];
            unsafe {
                let s0 = _mm256_sub_ps(_mm256_loadu_ps(scores[gi].as_ptr()), vmax);
                let s1 = _mm256_sub_ps(_mm256_loadu_ps(scores[gi].as_ptr().add(8)), vmax);
                let w0 = fast_exp_softmax_ps_avx2(s0);
                let w1 = fast_exp_softmax_ps_avx2(s1);
                _mm256_storeu_ps(weights.as_mut_ptr(), w0);
                _mm256_storeu_ps(weights.as_mut_ptr().add(8), w1);
            }
            for (k, &w) in weights.iter().take(len).enumerate() {
                if w > 0.0 {
                    sum_exp[gi] += w;
                    let p = p_base + k;
                    let vh = &vcol[p * hd..(p + 1) * hd];
                    unsafe { bf16_scale_axpy_avx2(out_h, 1.0, w, vh) };
                }
            }
        }
        p_base += len;
    }
    for gi in 0..group {
        let inv = 1.0 / sum_exp[gi].max(1e-12);
        for o in out_grp[gi * hd..(gi + 1) * hd].iter_mut() {
            *o *= inv;
        }
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn_head_avx2(
    qh: &[f32],
    kcol: &[u16],
    vcol: &[u16],
    hd: usize,
    seq: usize,
    scale: f32,
    attn_softcap: f32,
    out_h: &mut [f32],
) {
    attn_head_body(
        qh,
        kcol,
        vcol,
        hd,
        seq,
        scale,
        attn_softcap,
        out_h,
        |a, b| unsafe { bf16_dot_f32_avx2(a, b) },
        |o, c, w, v| unsafe { bf16_scale_axpy_avx2(o, c, w, v) },
    )
}

/// Vectorized `x = cap * tanh(x / cap)` using AVX2 `fast_exp_ps_avx2`.
///
/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn softcap_slice_inplace_avx2(xs: &mut [f32], cap: f32) {
    unsafe {
        use std::arch::x86_64::*;
        let cap_v = _mm256_set1_ps(cap);
        let neg_two_over_cap = _mm256_set1_ps(-2.0 / cap);
        let one = _mm256_set1_ps(1.0);
        let n = xs.len();
        let p = xs.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(p.add(i));
            let e = fast_exp_ps_avx2(_mm256_mul_ps(v, neg_two_over_cap));
            let th = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
            _mm256_storeu_ps(p.add(i), _mm256_mul_ps(cap_v, th));
            i += 8;
        }
        while i < n {
            *p.add(i) = softcap(*p.add(i), cap);
            i += 1;
        }
    }
}

/// # Safety
/// Caller must guarantee AVX2+FMA support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sum_sq_f64_avx2(x: &[f32]) -> f64 {
    unsafe {
        use std::arch::x86_64::*;
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut a2 = _mm256_setzero_pd();
        let mut a3 = _mm256_setzero_pd();
        let n = x.len();
        let p = x.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = _mm256_cvtps_pd(_mm_loadu_ps(p.add(i)));
            let v1 = _mm256_cvtps_pd(_mm_loadu_ps(p.add(i + 4)));
            let v2 = _mm256_cvtps_pd(_mm_loadu_ps(p.add(i + 8)));
            let v3 = _mm256_cvtps_pd(_mm_loadu_ps(p.add(i + 12)));
            a0 = _mm256_fmadd_pd(v0, v0, a0);
            a1 = _mm256_fmadd_pd(v1, v1, a1);
            a2 = _mm256_fmadd_pd(v2, v2, a2);
            a3 = _mm256_fmadd_pd(v3, v3, a3);
            i += 16;
        }
        let s = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
        let lo = _mm256_castpd256_pd128(s);
        let hi = _mm256_extractf128_pd(s, 1);
        let pair = _mm_add_pd(lo, hi);
        let sh = _mm_unpackhi_pd(pair, pair);
        let mut total = _mm_cvtsd_f64(_mm_add_sd(pair, sh));
        while i < n {
            let v = *p.add(i) as f64;
            total += v * v;
            i += 1;
        }
        total
    }
}

/// # Safety
/// Caller must guarantee AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn rmsnorm_scale_avx2(x: &[f32], w: &[f32], inv: f32, dst: &mut [f32]) {
    unsafe {
        use std::arch::x86_64::*;
        let n = x.len().min(w.len()).min(dst.len());
        let vinv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i));
            let vw = _mm256_loadu_ps(w.as_ptr().add(i));
            let out = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
            i += 8;
        }
        while i < n {
            dst[i] = x[i] * inv * w[i];
            i += 1;
        }
    }
}

/// # Safety
/// Caller must guarantee AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn rmsnorm_scale_inplace_avx2(x: &mut [f32], w: &[f32], inv: f32) {
    unsafe {
        use std::arch::x86_64::*;
        let n = x.len().min(w.len());
        let vinv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i));
            let vw = _mm256_loadu_ps(w.as_ptr().add(i));
            let out = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw);
            _mm256_storeu_ps(x.as_mut_ptr().add(i), out);
            i += 8;
        }
        while i < n {
            x[i] = x[i] * inv * w[i];
            i += 1;
        }
    }
}
