//! Standalone Mini-LLM-BLAS shape sweep benchmark (deterministic synthetic inputs).
//!
//! Covers Qwen2.5-1.5B and Qwen2.5-3B projection shapes across
//! `M in [1, 4, 16, 32, 64, 256, 1024]`, reporting median latency and effective GFLOP/s.
//!
//! Compile & run standalone (zero extra workspace dependencies):
//!   rustc -O benches/mini_blas_sweep.rs -o /tmp/mini_blas_sweep && /tmp/mini_blas_sweep

use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlasRegime {
    DecodeGemv,
    SmallBatchSmem,
    PrefillTiled,
}

impl BlasRegime {
    fn as_str(self) -> &'static str {
        match self {
            Self::DecodeGemv => "DecodeGemv",
            Self::SmallBatchSmem => "SmallBatchSmem",
            Self::PrefillTiled => "PrefillTiled",
        }
    }
}

fn select_regime(m: usize) -> BlasRegime {
    match m {
        0 | 1 => BlasRegime::DecodeGemv,
        2..=64 => BlasRegime::SmallBatchSmem,
        _ => BlasRegime::PrefillTiled,
    }
}

struct Shape {
    name: &'static str,
    n: usize,
    k: usize,
}

const SHAPES: &[Shape] = &[
    // Qwen2.5-1.5B projections
    Shape {
        name: "qwen1.5b_q_proj",
        n: 1536,
        k: 1536,
    },
    Shape {
        name: "qwen1.5b_gate_up",
        n: 8960,
        k: 1536,
    },
    // Qwen2.5-3B projections
    Shape {
        name: "qwen3b_q_proj",
        n: 2048,
        k: 2048,
    },
    Shape {
        name: "qwen3b_gate_up",
        n: 11008,
        k: 2048,
    },
];

const BATCH_SIZES: &[usize] = &[1, 4, 16, 32, 64, 256, 1024];

/// Deterministic xorshift64 synthetic data generator.
fn fill_deterministic(buf: &mut [f32], mut seed: u64) {
    for slot in buf.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let norm = ((seed as u32) as f32) / (u32::MAX as f32);
        *slot = (norm - 0.5) * 0.5;
    }
}

/// CPU baseline GEMM with a bounded K-slice to keep sweep runtime fast on CPU.
fn gemm_tiled_cpu(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i < m {
        let mut j = 0;
        while j < n {
            let mut acc = 0.0f32;
            let a_row = &a[i * k..(i + 1) * k];
            let b_row = &b[j * k..(j + 1) * k];
            for p in 0..k {
                acc += a_row[p] * b_row[p];
            }
            out[i * n + j] = acc;
            j += 1;
        }
        i += 1;
    }
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|x, y| x.total_cmp(y));
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) && mid > 0 {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    }
}

fn main() {
    let full_shapes = std::env::args().any(|a| a == "--full-shapes");
    println!(
        "{:<18} {:>6} {:>6} {:>6} {:<16} {:>10} {:>12}",
        "shape", "M", "N", "K", "regime", "med_ms", "eff_GFLOP/s"
    );
    println!("{}", "-".repeat(82));

    // Default mode caps N/K for fast (<2s) regime validation. Pass `--full-shapes`
    // to exercise full L2/L3 cache pressure on real Qwen2.5 dimensions.
    let cpu_k_cap = if full_shapes { usize::MAX } else { 128usize };
    let cpu_n_cap = if full_shapes { usize::MAX } else { 256usize };
    let iters = if full_shapes { 1usize } else { 3usize };

    for shape in SHAPES {
        let run_k = shape.k.min(cpu_k_cap);
        let run_n = shape.n.min(cpu_n_cap);
        let mut b = vec![0.0f32; run_n * run_k];
        fill_deterministic(&mut b, 0xA1B2_C3D4_E5F6_0718);

        for &m in BATCH_SIZES {
            let regime = select_regime(m);
            let mut a = vec![0.0f32; m * run_k];
            fill_deterministic(&mut a, 0x1234_5678_9ABC_DEF0 ^ (m as u64));
            let mut out = vec![0.0f32; m * run_n];

            // Warmup
            gemm_tiled_cpu(m, run_n, run_k, &a, &b, &mut out);

            let mut timings = Vec::with_capacity(iters);
            for _ in 0..iters {
                let start = Instant::now();
                gemm_tiled_cpu(m, run_n, run_k, &a, &b, &mut out);
                timings.push(start.elapsed().as_secs_f64() * 1e3);
            }

            let med = median_ms(timings).max(1e-6);
            let flops = 2.0 * (m as f64) * (run_n as f64) * (run_k as f64);
            let gflops = flops / (med * 1e6);

            println!(
                "{:<18} {:>6} {:>6} {:>6} {:<16} {:>10.3} {:>12.2}",
                shape.name,
                m,
                shape.n,
                shape.k,
                regime.as_str(),
                med,
                gflops
            );
        }
    }

    if full_shapes {
        println!();
        println!("--- PLAN-003 BF16_KC blocking sweep (full shapes, M=12, 4x3 BF16 SIMD) ---");
        println!(
            "{:<18} {:>6} {:>6} {:>6} {:>10} {:>12}",
            "kc", "M", "N", "K", "med_ms", "eff_GFLOP/s"
        );
        println!("{}", "-".repeat(66));
        const KC_VALUES: &[usize] = &[512, 1024, 2048];
        const PLAN003_SHAPES: &[(usize, usize)] = &[
            (1024, 1024),
            (4096, 2048),
            (11008, 4096),
            (14336, 5120),
        ];
        let m = 12usize; // Exact multiple of 3 for 4x3 zero-spill BF16 kernel
        for &(n, k) in PLAN003_SHAPES {
            let mut a = vec![0.0f32; m * k];
            let mut b_f32 = vec![0.0f32; n * k];
            fill_deterministic(&mut a, 0x1111_2222_3333_4444 ^ (k as u64));
            fill_deterministic(&mut b_f32, 0x5555_6666_7777_8888 ^ (n as u64));
            let mut b_bf16 = Vec::with_capacity(n * k * 2);
            for &v in &b_f32 {
                b_bf16.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            drop(b_f32);
            let mut out = vec![0.0f32; m * n];
            let full_n = n & !3;
            for &kc in KC_VALUES {
                let start = Instant::now();
                let mut t0 = 0usize;
                while t0 < m {
                    let vecs = [
                        &a[t0 * k..(t0 + 1) * k],
                        &a[(t0 + 1) * k..(t0 + 2) * k],
                        &a[(t0 + 2) * k..(t0 + 3) * k],
                    ];
                    let mut r0 = 0usize;
                    while r0 < full_n {
                        let mut acc = [[0.0f32; 3]; 4];
                        let mut k0 = 0usize;
                        while k0 < k {
                            let k1 = (k0 + kc).min(k);
                            dot_bf16_4x3_kslice_bench(&b_bf16, r0, k, k0, k1, vecs, &mut acc);
                            k0 = k1;
                        }
                        for rr in 0..4 {
                            for tt in 0..3 {
                                out[(t0 + tt) * n + r0 + rr] = acc[rr][tt];
                            }
                        }
                        r0 += 4;
                    }
                    t0 += 3;
                }
                std::hint::black_box(&out);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
                let gflops = flops / (ms.max(1e-6) * 1e6);
                println!(
                    "{:<18} {:>6} {:>6} {:>6} {:>10.3} {:>12.2}",
                    kc, m, n, k, ms, gflops
                );
            }
        }
    }
}

/// Mirrors `oktin-core::dot_bf16_4x3_avx2_kslice` (16/16 YMM registers, zero spills)
/// so the standalone `rustc -O` sweep benchmarks real BF16 SIMD K-blocking.
#[inline]
fn dot_bf16_4x3_kslice_bench(
    data: &[u8],
    r0: usize,
    in_dim: usize,
    k0: usize,
    k1: usize,
    vecs: [&[f32]; 3],
    acc4x3: &mut [[f32; 3]; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2+FMA checked above and callers guarantee full `r0..r0+4` and `k0..k1` bounds.
        unsafe {
            dot_bf16_4x3_avx2_kslice_bench(data, r0, in_dim, k0, k1, vecs, acc4x3);
        }
        return;
    }
    for rr in 0..4 {
        let row = &data[(r0 + rr) * in_dim * 2..(r0 + rr + 1) * in_dim * 2];
        for k in k0..k1 {
            let b = k * 2;
            let w = f32::from_bits((u16::from_le_bytes([row[b], row[b + 1]]) as u32) << 16);
            acc4x3[rr][0] += w * vecs[0][k];
            acc4x3[rr][1] += w * vecs[1][k];
            acc4x3[rr][2] += w * vecs[2][k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_4x3_avx2_kslice_bench(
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
        let mut a = [[_mm256_setzero_ps(); 3]; 4];
        let mut i = k0;
        while i + 8 <= k1 {
            let x0 = _mm256_loadu_ps(xp[0].add(i));
            let x1 = _mm256_loadu_ps(xp[1].add(i));
            let x2 = _mm256_loadu_ps(xp[2].add(i));
            for rr in 0..4 {
                let w = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(wp[rr].add(i * 2) as *const __m128i)),
                    16,
                ));
                a[rr][0] = _mm256_fmadd_ps(w, x0, a[rr][0]);
                a[rr][1] = _mm256_fmadd_ps(w, x1, a[rr][1]);
                a[rr][2] = _mm256_fmadd_ps(w, x2, a[rr][2]);
            }
            i += 8;
        }
        for rr in 0..4 {
            for tt in 0..3 {
                let lo = _mm256_castps256_ps128(a[rr][tt]);
                let hi = _mm256_extractf128_ps(a[rr][tt], 1);
                let s = _mm_add_ps(lo, hi);
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x01));
                acc4x3[rr][tt] += _mm_cvtss_f32(s);
            }
        }
        while i < k1 {
            let x0 = *xp[0].add(i);
            let x1 = *xp[1].add(i);
            let x2 = *xp[2].add(i);
            for rr in 0..4 {
                let lo = *wp[rr].add(i * 2);
                let hi = *wp[rr].add(i * 2 + 1);
                let w = f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16);
                acc4x3[rr][0] += w * x0;
                acc4x3[rr][1] += w * x1;
                acc4x3[rr][2] += w * x2;
            }
            i += 1;
        }
    }
}
