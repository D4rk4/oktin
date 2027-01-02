#include <atomic>
#include <cstdlib>
#include "config_arch.cuh"
static_assert(OKTIN_ARCH_MIN_BLOCKS_MMA >= 1 && OKTIN_ARCH_PREFILL_WARPS >= 4, "invalid arch config");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
typedef __nv_bfloat16 mini_bf16_t;
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#include <cuda_fp16.h>
#endif
#include <cuda_runtime.h>
#include <stdint.h>
typedef uint16_t mini_bf16_t;
#endif
#include <cuda_runtime.h>
#include <stdint.h>

// Portable BF16 -> FP32 conversion matching oktin_kernels.cu (sm_61+ safe).
static __device__ __forceinline__ float mini_blas_bf16_to_f32(mini_bf16_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(v);
#else
    return __uint_as_float((uint32_t)v << 16);
#endif
}

// Hardware __dp4a helper for Pascal+ (sm_61+); Maxwell/GP100 use the FP32 FFMA prefill path.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
static __device__ __forceinline__ int mini_blas_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}
#endif

// ============================================================================
// Oktin Mini-LLM-BLAS (Clean-Room, Zero cuBLAS)
//
// Q4_G64 layout matches crates/oktin-cuda/kernels/oktin_kernels.cu exactly:
//   - w_q4:     [N, K / 2] uint8_t, 2 symmetric 4-bit weights per byte:
//                 low nibble  = (q0 + 8)      -> even k = 2*j
//                 high nibble = (q1 + 8) << 4 -> odd  k = 2*j + 1
//   - w_scales: [N, K / 64] __nv_bfloat16, 1 BF16 scale per 64 weights
//   - x:        [M, K] float (row-major)
//   - out:      [M, N] float (row-major)
// ============================================================================

// ----------------------------------------------------------------------------
// Regime 3 (M >= 64): Double-buffered tiled prefill GEMM
// Tile: BM=64, BN=64, BK=32, 256 threads (16x16), 4x4 register micro-tile
// Static smem: x_tile[2][32][64] (16 KB) + w_tile[2][32][64] (16 KB) = 32 KB/block
// Fits within default 48 KB smem limit on sm_75+ (including RTX 3050 sm_86).
// ----------------------------------------------------------------------------
static constexpr int PREFILL_BM = 64;
static constexpr int PREFILL_BN = 64;
static constexpr int PREFILL_BK = 32;

__device__ __forceinline__ void load_x_tile_prefill(
    float (&x_tile)[PREFILL_BK][PREFILL_BM],
    const float* __restrict__ x,
    int m0,
    int k0,
    int M,
    int K,
    int tid
) {
    for (int idx = tid; idx < PREFILL_BM * PREFILL_BK; idx += 256) {
        int ml = idx / PREFILL_BK;
        int kl = idx % PREFILL_BK;
        int mg = m0 + ml;
        int kg = k0 + kl;
        x_tile[kl][ml] = (mg < M && kg < K) ? x[(size_t)mg * K + kg] : 0.0f;
    }
}

__device__ __forceinline__ void load_w_bf16_tile_prefill(
    float (&w_tile)[PREFILL_BK][PREFILL_BN],
    const mini_bf16_t* __restrict__ w_bf16,
    int n0,
    int k0,
    int N,
    int K,
    int tid
) {
    for (int idx = tid; idx < PREFILL_BN * PREFILL_BK; idx += 256) {
        int nl = idx / PREFILL_BK;
        int kl = idx % PREFILL_BK;
        int ng = n0 + nl;
        int kg = k0 + kl;
        w_tile[kl][nl] = (ng < N && kg < K)
            ? mini_blas_bf16_to_f32(w_bf16[(size_t)ng * K + kg])
            : 0.0f;
    }
}

__global__ void kernel_mini_blas_bf16_prefill_gemm(
    const mini_bf16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
    __shared__ float x_tile[2][PREFILL_BK][PREFILL_BM];
    __shared__ float w_tile[2][PREFILL_BK][PREFILL_BN];

    const int tid = threadIdx.x;
    const int tx = tid & 15;           // 0..15 -> n_base = tx * 4
    const int ty = tid >> 4;           // 0..15 -> m_base = ty * 4

    const int m0 = blockIdx.y * PREFILL_BM;
    const int n0 = blockIdx.x * PREFILL_BN;
    const int m_base = ty * 4;
    const int n_base = tx * 4;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_tiles = (K + PREFILL_BK - 1) / PREFILL_BK;
    if (num_tiles <= 0) return;

    int cur = 0;
    load_x_tile_prefill(x_tile[cur], x, m0, 0, M, K, tid);
    load_w_bf16_tile_prefill(w_tile[cur], w_bf16, n0, 0, N, K, tid);
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        int nxt = cur ^ 1;
        if (t + 1 < num_tiles) {
            int k_next = (t + 1) * PREFILL_BK;
            load_x_tile_prefill(x_tile[nxt], x, m0, k_next, M, K, tid);
            load_w_bf16_tile_prefill(w_tile[nxt], w_bf16, n0, k_next, N, K, tid);
        }

        #pragma unroll 8
        for (int k = 0; k < PREFILL_BK; ++k) {
            float a[4];
            float b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = x_tile[cur][k][m_base + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = w_tile[cur][k][n_base + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mg = m0 + m_base + i;
        if (mg < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ng = n0 + n_base + j;
                if (ng < N) {
                    out[(size_t)mg * N + ng] = acc[i][j];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Regime 3 (DP4A): Double-buffered SMEM-tiled Q4_G64 x Q8_G64 __dp4a prefill GEMM
//
// Matches oktin_quantize_q8_g64_batch & kernel_q4_gemm_dp4a_prefill layout 100%:
//   - w_q4:     [N, K / 2]  uint8_t (low nibble = even k, high nibble = odd k, +8 biased)
//   - w_scales: [N, K / 64] __nv_bfloat16
//   - x_pairs:  [M, K / 8]  int2 (reinterpreted as [M, K / 16] int4)
//   - x_scales: [M, K / 64] float
//   - x_bias:   [M, K / 64] float (-8 * sum(q_x[0..63]) * x_scale)
//   - out:      [M, N]      float
//
// Tile: BM=64, BN=64, BK=64 (1 full Q4_G64 group per K-step), 256 threads (16x16),
// 4x4 register micro-tile. Accumulates all 4 col8 chunks (64 elems) in pure INT32
// via __dp4a before applying ONE fused scale/bias FMA per group.
// Double-buffered smem: ~13.5 KB/block (fits comfortably on sm_75+ including sm_86).
// ----------------------------------------------------------------------------
static constexpr int DP4A_BM = 64;
static constexpr int DP4A_BN = 64;
static constexpr int DP4A_C = 4; // 64 weights / 16 weights per uint2 = 4

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
__device__ __forceinline__ void load_dp4a_x_tile(
    int4 (&s_x)[DP4A_C][DP4A_BM + 1],
    float (&s_xs)[DP4A_BM],
    float (&s_xb)[DP4A_BM],
    const int4* __restrict__ x_i4,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    int m0,
    int g,
    int M,
    int packed_u64,
    int groups_k,
    int tid
) {
    // Load 64 * 4 = 256 int4 vectors (1 per thread)
    int ml = tid >> 2;  // 0..63
    int c = tid & 3;    // 0..3
    int mg = m0 + ml;
    s_x[c][ml] = (mg < M)
        ? __ldg(&x_i4[(size_t)mg * packed_u64 + g * DP4A_C + c])
        : make_int4(0, 0, 0, 0);

    if (tid < DP4A_BM) {
        int m_s = m0 + tid;
        if (m_s < M) {
            size_t xg = (size_t)m_s * groups_k + g;
            s_xs[tid] = __ldg(&x_scales[xg]);
            s_xb[tid] = __ldg(&x_bias[xg]);
        } else {
            s_xs[tid] = 0.0f;
            s_xb[tid] = 0.0f;
        }
    }
}

__device__ __forceinline__ void load_dp4a_w_tile(
    uint2 (&s_w)[DP4A_C][DP4A_BN + 1],
    float (&s_ws)[DP4A_BN],
    const uint2* __restrict__ w_u64,
    const mini_bf16_t* __restrict__ w_scales,
    int n0,
    int g,
    int N,
    int packed_u64,
    int groups_k,
    int tid
) {
    // Load 64 * 4 = 256 uint2 vectors (1 per thread)
    int nl = tid >> 2;  // 0..63
    int c = tid & 3;    // 0..3
    int ng = n0 + nl;
    s_w[c][nl] = (ng < N)
        ? __ldg(&w_u64[(size_t)ng * packed_u64 + g * DP4A_C + c])
        : make_uint2(0u, 0u);

    if (tid < DP4A_BN) {
        int n_s = n0 + tid;
        s_ws[tid] = (n_s < N)
            ? mini_blas_bf16_to_f32(__ldg(&w_scales[(size_t)n_s * groups_k + g]))
            : 0.0f;
    }
}
#endif

__global__ void kernel_mini_blas_q4_dp4a_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    __shared__ int4 s_x[2][DP4A_C][DP4A_BM + 1];
    __shared__ uint2 s_w[2][DP4A_C][DP4A_BN + 1];
    __shared__ float s_xs[2][DP4A_BM];
    __shared__ float s_xb[2][DP4A_BM];
    __shared__ float s_ws[2][DP4A_BN];

    const int tid = threadIdx.x;
    const int tx = tid & 15; // 0..15 -> n_base = tx * 4
    const int ty = tid >> 4; // 0..15 -> m_base = ty * 4

    const int m0 = blockIdx.y * DP4A_BM;
    const int n0 = blockIdx.x * DP4A_BN;
    const int m_base = ty * 4;
    const int n_base = tx * 4;

    const int packed_u64 = K >> 4; // 16 Q4 weights per uint2
    const int groups_k = K >> 6;   // 64 Q4 weights per group
    const uint2* w_u64 = reinterpret_cast<const uint2*>(w_q4);
    const int4* x_i4 = reinterpret_cast<const int4*>(x_pairs);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    if (groups_k <= 0) return;

    int cur = 0;
    load_dp4a_x_tile(s_x[cur], s_xs[cur], s_xb[cur], x_i4, x_scales, x_bias, m0, 0, M, packed_u64, groups_k, tid);
    load_dp4a_w_tile(s_w[cur], s_ws[cur], w_u64, w_scales, n0, 0, N, packed_u64, groups_k, tid);
    __syncthreads();

    for (int g = 0; g < groups_k; ++g) {
        int nxt = cur ^ 1;
        if (g + 1 < groups_k) {
            load_dp4a_x_tile(s_x[nxt], s_xs[nxt], s_xb[nxt], x_i4, x_scales, x_bias, m0, g + 1, M, packed_u64, groups_k, tid);
            load_dp4a_w_tile(s_w[nxt], s_ws[nxt], w_u64, w_scales, n0, g + 1, N, packed_u64, groups_k, tid);
        }

        int idot[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                idot[i][j] = 0;
            }
        }

        #pragma unroll
        for (int c = 0; c < DP4A_C; ++c) {
            int4 xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = s_x[cur][c][m_base + i];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 pw = s_w[cur][c][n_base + j];
                int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
                int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
                int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
                int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = mini_blas_dp4a(w_lo0, xv[i].x, idot[i][j]);
                    d = mini_blas_dp4a(w_hi0, xv[i].y, d);
                    d = mini_blas_dp4a(w_lo1, xv[i].z, d);
                    d = mini_blas_dp4a(w_hi1, xv[i].w, d);
                    idot[i][j] = d;
                }
            }
        }

        float xs[4];
        float xb[4];
        float ws[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xs[i] = s_xs[cur][m_base + i];
            xb[i] = s_xb[cur][m_base + i];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ws[j] = s_ws[cur][n_base + j];
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = fmaf((float)idot[i][j] * xs[i] + xb[i], ws[j], acc[i][j]);
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mg = m0 + m_base + i;
        if (mg < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ng = n0 + n_base + j;
                if (ng < N) {
                    out[(size_t)mg * N + ng] = acc[i][j];
                }
            }
        }
    }
#else
    // Maxwell/GP100 (sm_50/52/60) lack hardware __dp4a; unpack Q4/INT8 tiles into double-buffered
    // 16-byte-aligned FP32 shared memory and run native FFMA (exact for integer |sum| <= 2^24;
    // max |sum| = 122,880 for K=64) with 1 barrier per BK=16 step and explicit float4 LDS.128 loads.
    // Scales/bias stay prefetched in shared memory (192 reqs/block/group, 4-step window) at 3 blk/SM
    // to avoid the 16x __ldg L1/Tex amplification and zero-headroom 64-reg cap of __launch_bounds__(256,4).
    constexpr int BK_F = 16;
    static_assert(DP4A_BM == 64 && DP4A_BN == 64 && DP4A_C == 4 && BK_F == 16,
                  "sm_50 FFMA float4 LDS.128 indexing assumes 64x64 tile, BK_F=16, DP4A_C=4");
    __shared__ __align__(16) float s_x[2][BK_F][DP4A_BM];
    __shared__ __align__(16) float s_w[2][BK_F][DP4A_BN];
    __shared__ float s_xs[2][DP4A_BM];
    __shared__ float s_xb[2][DP4A_BM];
    __shared__ float s_ws[2][DP4A_BN];

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int m0 = blockIdx.y * DP4A_BM;
    const int n0 = blockIdx.x * DP4A_BN;
    const int m_base = ty * 4;
    const int n_base = tx * 4;
    const int packed_u64 = K >> 4;
    const int groups_k = K >> 6;
    const int n_steps = groups_k * DP4A_C;
    if (groups_k <= 0) return;

    const uint2* w_u64 = reinterpret_cast<const uint2*>(w_q4);
    const int4* x_i4 = reinterpret_cast<const int4*>(x_pairs);

    auto stage_step = [&](int buf, int step) {
        int g = step >> 2;
        if (tid < 128) {
            int ml = tid >> 1;      // 0..63
            int half = tid & 1;     // 0: x,y (k=0..7), 1: z,w (k=8..15)
            int mg = m0 + ml;
            int4 xv = (mg < M)
                ? __ldg(&x_i4[(size_t)mg * packed_u64 + step])
                : make_int4(0, 0, 0, 0);
            uint32_t u0 = half ? (uint32_t)xv.z : (uint32_t)xv.x;
            uint32_t u1 = half ? (uint32_t)xv.w : (uint32_t)xv.y;
            int kb = half << 3;
            s_x[buf][kb + 0][ml] = (float)(int8_t)u0;
            s_x[buf][kb + 1][ml] = (float)(int8_t)(u0 >> 8);
            s_x[buf][kb + 2][ml] = (float)(int8_t)(u0 >> 16);
            s_x[buf][kb + 3][ml] = (float)(int8_t)(u0 >> 24);
            s_x[buf][kb + 4][ml] = (float)(int8_t)u1;
            s_x[buf][kb + 5][ml] = (float)(int8_t)(u1 >> 8);
            s_x[buf][kb + 6][ml] = (float)(int8_t)(u1 >> 16);
            s_x[buf][kb + 7][ml] = (float)(int8_t)(u1 >> 24);
            if (half == 0 && (step & 3) == 0) {
                int sbuf = g & 1;
                if (mg < M) {
                    size_t xg = (size_t)mg * groups_k + g;
                    s_xs[sbuf][ml] = __ldg(&x_scales[xg]);
                    s_xb[sbuf][ml] = __ldg(&x_bias[xg]);
                } else {
                    s_xs[sbuf][ml] = 0.0f;
                    s_xb[sbuf][ml] = 0.0f;
                }
            }
        } else {
            int wt = tid - 128;
            int nl = wt >> 1;       // 0..63
            int half = wt & 1;      // 0: pw.x (k=0..7), 1: pw.y (k=8..15)
            int ng = n0 + nl;
            uint2 pw = (ng < N)
                ? __ldg(&w_u64[(size_t)ng * packed_u64 + step])
                : make_uint2(0u, 0u);
            uint32_t word = half ? pw.y : pw.x;
            uint32_t lo = word & 0x0F0F0F0Fu;
            uint32_t hi = (word >> 4) & 0x0F0F0F0Fu;
            int kb = half << 3;
            s_w[buf][kb + 0][nl] = (float)(lo & 0xFFu);
            s_w[buf][kb + 1][nl] = (float)((lo >> 8) & 0xFFu);
            s_w[buf][kb + 2][nl] = (float)((lo >> 16) & 0xFFu);
            s_w[buf][kb + 3][nl] = (float)((lo >> 24) & 0xFFu);
            s_w[buf][kb + 4][nl] = (float)(hi & 0xFFu);
            s_w[buf][kb + 5][nl] = (float)((hi >> 8) & 0xFFu);
            s_w[buf][kb + 6][nl] = (float)((hi >> 16) & 0xFFu);
            s_w[buf][kb + 7][nl] = (float)((hi >> 24) & 0xFFu);
            if (half == 0 && (step & 3) == 0) {
                int sbuf = g & 1;
                s_ws[sbuf][nl] = (ng < N)
                    ? mini_blas_bf16_to_f32(__ldg(&w_scales[(size_t)ng * groups_k + g]))
                    : 0.0f;
            }
        }
    };

    float acc[4][4];
    float fdot[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
            fdot[i][j] = 0.0f;
        }
    }

    int cur = 0;
    stage_step(cur, 0);
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            stage_step(nxt, step + 1);
        }

        #pragma unroll
        for (int k = 0; k < BK_F; ++k) {
            float4 x4 = *reinterpret_cast<const float4*>(&s_x[cur][k][m_base]);
            float4 w4 = *reinterpret_cast<const float4*>(&s_w[cur][k][n_base]);
            fdot[0][0] = fmaf(x4.x, w4.x, fdot[0][0]);
            fdot[0][1] = fmaf(x4.x, w4.y, fdot[0][1]);
            fdot[0][2] = fmaf(x4.x, w4.z, fdot[0][2]);
            fdot[0][3] = fmaf(x4.x, w4.w, fdot[0][3]);
            fdot[1][0] = fmaf(x4.y, w4.x, fdot[1][0]);
            fdot[1][1] = fmaf(x4.y, w4.y, fdot[1][1]);
            fdot[1][2] = fmaf(x4.y, w4.z, fdot[1][2]);
            fdot[1][3] = fmaf(x4.y, w4.w, fdot[1][3]);
            fdot[2][0] = fmaf(x4.z, w4.x, fdot[2][0]);
            fdot[2][1] = fmaf(x4.z, w4.y, fdot[2][1]);
            fdot[2][2] = fmaf(x4.z, w4.z, fdot[2][2]);
            fdot[2][3] = fmaf(x4.z, w4.w, fdot[2][3]);
            fdot[3][0] = fmaf(x4.w, w4.x, fdot[3][0]);
            fdot[3][1] = fmaf(x4.w, w4.y, fdot[3][1]);
            fdot[3][2] = fmaf(x4.w, w4.z, fdot[3][2]);
            fdot[3][3] = fmaf(x4.w, w4.w, fdot[3][3]);
        }

        if ((step & 3) == 3) {
            int sbuf = (step >> 2) & 1;
            float xs[4];
            float xb[4];
            float ws[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xs[i] = s_xs[sbuf][m_base + i];
                xb[i] = s_xb[sbuf][m_base + i];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ws[j] = s_ws[sbuf][n_base + j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(fdot[i][j] * xs[i] + xb[i], ws[j], acc[i][j]);
                    fdot[i][j] = 0.0f;
                }
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mg = m0 + m_base + i;
        if (mg < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ng = n0 + n_base + j;
                if (ng < N) {
                    out[(size_t)mg * N + ng] = acc[i][j];
                }
            }
        }
    }
#endif
}

#include <mma.h>

// Tensor Core BF16 prefill GEMM:
// - sm_80+ (L4/A100/RTX 30xx): native __nv_bfloat16 16x16x16 WMMA
// - sm_75  (T4 Turing):        FP16 16x16x16 WMMA fallback with on-the-fly BF16->FP16 conversion
// Double-buffered BK=32 pipeline cuts __syncthreads() barriers in half and overlaps loads with MMA.
// Each block computes a 64x64 output tile using 4 warps (each warp owns 32x32 = 2x2 WMMA tiles).
__global__ void kernel_mini_blas_bf16_wmma_prefill_gemm(
    const mini_bf16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
#if __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const int warp_id = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int warp_m = (warp_id >> 1) * 32; // 0 or 32
    const int warp_n = (warp_id & 1) * 32;  // 0 or 32
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

#if __CUDA_ARCH__ >= 800
    using tc_t = __nv_bfloat16;
#else
    using tc_t = half;
#endif

    // Double-buffered shared memory: 2 stages x (A [64][32] + B [64][32]) = 16 KiB total.
    constexpr int BK_STEP = 32;
    __shared__ tc_t s_a[2][64 * BK_STEP];
    __shared__ tc_t s_b[2][64 * BK_STEP];

    auto load_stage = [&](int stage, int k0) {
        tc_t* sa = s_a[stage];
        tc_t* sb = s_b[stage];
        // 128 threads cooperatively load 64x32 = 2048 elements (16 elements per thread)
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int mg = m0 + r;
            int ng = n0 + r;
            int kg = k0 + c;
            float xv = (mg < M && kg < K) ? x[(size_t)mg * K + kg] : 0.0f;
            float wv = (ng < N && kg < K) ? mini_blas_bf16_to_f32(w_bf16[(size_t)ng * K + kg]) : 0.0f;
#if __CUDA_ARCH__ >= 800
            sa[idx] = __float2bfloat16(xv);
            sb[idx] = __float2bfloat16(wv);
#else
            sa[idx] = __float2half_rn(xv);
            sb[idx] = __float2half_rn(wv);
#endif
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    const int num_stages = (K + BK_STEP - 1) / BK_STEP;
    int cur = 0;
    load_stage(cur, 0);
    __syncthreads();

    for (int s = 0; s < num_stages; ++s) {
        int nxt = cur ^ 1;
        if (s + 1 < num_stages) {
            load_stage(nxt, (s + 1) * BK_STEP);
        }
        const tc_t* sa = s_a[cur];
        const tc_t* sb = s_b[cur];
        #pragma unroll
        for (int kk = 0; kk < BK_STEP; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, tc_t, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, tc_t, wmma::col_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(fa[i], sa + (warp_m + i * 16) * BK_STEP + kk, BK_STEP);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(fb[j], sb + (warp_n + j * 16) * BK_STEP + kk, BK_STEP);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
        cur = nxt;
    }

    __shared__ float s_out[4][256];
    float* w_out = s_out[warp_id];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(w_out, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int lane = tid & 31;
            #pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int r = e >> 4;
                int c = e & 15;
                int mg = m0 + warp_m + i * 16 + r;
                int ng = n0 + warp_n + j * 16 + c;
                if (mg < M && ng < N) {
                    out[(size_t)mg * N + ng] = w_out[e];
                }
            }
            __syncwarp();
        }
    }
#else
    (void)w_bf16; (void)x; (void)out; (void)M; (void)N; (void)K;
#endif
}

extern "C" {

int oktin_mini_blas_bf16_prefill_gemm(
    const void* w_bf16,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!w_bf16 || !x || !out) return (int)cudaErrorInvalidValue;
    dim3 grid(
        ((unsigned int)N + (unsigned int)PREFILL_BN - 1u) / (unsigned int)PREFILL_BN,
        ((unsigned int)M + (unsigned int)PREFILL_BM - 1u) / (unsigned int)PREFILL_BM
    );
    cudaStream_t s = (cudaStream_t)stream;
    if (M >= 16 && N >= 16 && K >= 16) {
        kernel_mini_blas_bf16_wmma_prefill_gemm<<<grid, 128, 0, s>>>(
            (const mini_bf16_t*)w_bf16,
            x,
            out,
            M,
            N,
            K
        );
    } else {
        kernel_mini_blas_bf16_prefill_gemm<<<grid, 256, 0, s>>>(
            (const mini_bf16_t*)w_bf16,
            x,
            out,
            M,
            N,
            K
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// ============================================================================
// Tensor Core MMA INT8 Q4_G64 x Q8_G64 Prefill GEMM v4 (Turing+ sm_75+)
// PTX mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 with:
//   - Zero s_c SMEM epilogue & zero __syncwarp() per group (direct register FMA)
//   - Zero-padding LD=64 XOR swizzle: swz_c4(row, c) = c ^ ((row >> 1) & 3)
//     -> 32/32 unique banks on LDS.32 (0 bank conflicts) + 16B STS.128 uint4 stores
//   - Dual-tile dispatch:
//       * 64x64  (17,920 B SMEM, 3 blk/SM / 75%): M >= 32  (up to 1.80x vs dp4a)
//       * 64x128 (26,624 B SMEM, 2 blk/SM / 50%): M >= 128 && N >= 128 (up to 2.31x / 18.1 TOPS)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
static __device__ __forceinline__ void mma_m8n8k16_s8(
    int& d0, int& d1, uint32_t a, uint32_t b, int c0, int c1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
}

static __device__ __forceinline__ int mma_swz_c4(int row, int c) {
    return c ^ ((row >> 1) & 3);
}

static __device__ __forceinline__ void load_mma_swz_x_tile(
    signed char (&s_a)[64][64],
    float (&s_xs)[64],
    float (&s_xb)[64],
    const int4* __restrict__ x_i4,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    int m0,
    int g,
    int M,
    int packed_u64,
    int groups_k,
    int tid
) {
    int ml = tid >> 2;
    int c = tid & 3;
    int mg = m0 + ml;
    int4 xv = (mg < M)
        ? __ldg(&x_i4[(size_t)mg * packed_u64 + g * 4 + c])
        : make_int4(0, 0, 0, 0);
    // Q8 is packed as even/odd lanes per octet. Apply that same K
    // permutation to Q4 below. Integer dot products are unchanged.
    *reinterpret_cast<int4*>(&s_a[ml][mma_swz_c4(ml, c) << 4]) = xv;
    if (c == 0) {
        if (mg < M) {
            size_t xg = (size_t)mg * groups_k + g;
            s_xs[ml] = __ldg(&x_scales[xg]);
            s_xb[ml] = __ldg(&x_bias[xg]);
        } else {
            s_xs[ml] = 0.0f;
            s_xb[ml] = 0.0f;
        }
    }
}

template <int BN, bool Pair=false>
static __device__ __forceinline__ void load_mma_swz_w_tile(
    signed char (&s_b)[BN][64],
    float (&s_ws)[BN],
    const uint2* __restrict__ w_u64,
    const mini_bf16_t* __restrict__ w_scales,
    int n0,
    int g,
    int N,
    int packed_u64,
    int groups_k,
    int tid, const uint2* up=nullptr
) {
    int c = tid & 3;
    int nl0 = tid >> 2;
    if constexpr(Pair){
        if(tid<128) s_ws[tid]=mini_blas_bf16_to_f32(__ldg(&w_scales[((size_t)g*N+n0)*2+tid]));
    }
    #pragma unroll
    for (int s = 0; s < (BN >> 6); ++s) {
        int nl = nl0 + s * 64;
        int ng = n0 + (Pair ? nl0 : nl);
        const auto* src = (Pair && s==1) ? up : w_u64;
        uint2 pw = (ng < N)
            ? __ldg(&src[(size_t)ng * packed_u64 + g * 4 + c])
            : make_uint2(0u, 0u);
        uint32_t w0_lo = pw.x & 0x0F0F0F0Fu;
        uint32_t w0_hi = (pw.x >> 4) & 0x0F0F0F0Fu;
        uint32_t w1_lo = pw.y & 0x0F0F0F0Fu;
        uint32_t w1_hi = (pw.y >> 4) & 0x0F0F0F0Fu;
        *reinterpret_cast<uint4*>(&s_b[nl][mma_swz_c4(nl, c) << 4]) =
            make_uint4(w0_lo, w0_hi, w1_lo, w1_hi);
        if (!Pair && c == 0) {
            s_ws[nl] = (ng < N)
                ? mini_blas_bf16_to_f32(__ldg(&w_scales[(size_t)ng * groups_k + g]))
                : 0.0f;
        }
    }
}
#endif

template <int BN>
__device__ __forceinline__ void mini_blas_q4_mma_body(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static constexpr int WM = 64;
    static constexpr int WN = BN;          // 64 or 128
    static constexpr int NI = WN / 32;     // 2 (for 64x64) or 4 (for 64x128)

    __shared__ __align__(16) signed char s_a[2][WM][64];
    __shared__ __align__(16) signed char s_b[2][WN][64];
    __shared__ float s_xs[2][WM];
    __shared__ float s_xb[2][WM];
    __shared__ float s_ws[2][WN];

    const int tid = threadIdx.x;     // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane = tid & 31;       // 0..31
    const int group_id = lane >> 2;  // 0..7
    const int tid_g = lane & 3;      // 0..3
    const int wm = warp_id >> 2;     // 0..1 (32 rows/warp = 4 x m8)
    const int wn = warp_id & 3;      // 0..3 (NI * 8 cols/warp)

    const int m0 = blockIdx.y * WM;
    const int n0 = blockIdx.x * WN;
    const int packed_u64 = K >> 4;
    const int groups_k = K >> 6;
    if (groups_k <= 0) return;

    const uint2* w_u64 = reinterpret_cast<const uint2*>(w_q4);
    const int4* x_i4 = reinterpret_cast<const int4*>(x_pairs);

    float acc[4][NI][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
        }
    }

    const int m_row0 = wm * 32 + group_id;
    const int n_col0 = wn * (NI * 8) + group_id;
    const int k_off = tid_g << 2;
    const int out_n0 = wn * (NI * 8) + (tid_g << 1);
    const int swz_xor_a = ((m_row0 >> 1) & 3) << 4;
    const int swz_xor_b = ((n_col0 >> 1) & 3) << 4;

    int cur = 0;
    load_mma_swz_x_tile(s_a[cur], s_xs[cur], s_xb[cur], x_i4, x_scales, x_bias, m0, 0, M, packed_u64, groups_k, tid);
    load_mma_swz_w_tile<WN>(s_b[cur], s_ws[cur], w_u64, w_scales, n0, 0, N, packed_u64, groups_k, tid);
    __syncthreads();

    for (int g = 0; g < groups_k; ++g) {
        int nxt = cur ^ 1;
        if (g + 1 < groups_k) {
            load_mma_swz_x_tile(s_a[nxt], s_xs[nxt], s_xb[nxt], x_i4, x_scales, x_bias, m0, g + 1, M, packed_u64, groups_k, tid);
            load_mma_swz_w_tile<WN>(s_b[nxt], s_ws[nxt], w_u64, w_scales, n0, g + 1, N, packed_u64, groups_k, tid);
        }

        int idot[4][NI][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                idot[mi][ni][0] = 0;
                idot[mi][ni][1] = 0;
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t a_reg[4];
            uint32_t b_reg[NI];
            int ka = (ks ^ swz_xor_a) + k_off;
            int kb = (ks ^ swz_xor_b) + k_off;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                a_reg[mi] = *reinterpret_cast<const uint32_t*>(&s_a[cur][m_row0 + mi * 8][ka]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                b_reg[ni] = *reinterpret_cast<const uint32_t*>(&s_b[cur][n_col0 + ni * 8][kb]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    mma_m8n8k16_s8(
                        idot[mi][ni][0], idot[mi][ni][1],
                        a_reg[mi], b_reg[ni],
                        idot[mi][ni][0], idot[mi][ni][1]
                    );
                }
            }
        }

        float ws[NI][2];
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            int nc = out_n0 + ni * 8;
            ws[ni][0] = s_ws[cur][nc];
            ws[ni][1] = s_ws[cur][nc + 1];
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr = m_row0 + mi * 8;
            float xs = s_xs[cur][mr];
            float xb = s_xb[cur][mr];
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                acc[mi][ni][0] = fmaf((float)idot[mi][ni][0] * xs + xb, ws[ni][0], acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf((float)idot[mi][ni][1] * xs + xb, ws[ni][1], acc[mi][ni][1]);
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int mg = m0 + m_row0 + mi * 8;
        if (mg < M) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int ng = n0 + out_n0 + ni * 8;
                if (ng < N) out[(size_t)mg * N + ng] = acc[mi][ni][0];
                if (ng + 1 < N) out[(size_t)mg * N + ng + 1] = acc[mi][ni][1];
            }
        }
    }
#else
    (void)w_q4; (void)w_scales; (void)x_pairs; (void)x_scales; (void)x_bias;
    (void)out; (void)M; (void)N; (void)K;
#endif
}

__global__ void kernel_mini_blas_q4_wmma_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
    mini_blas_q4_mma_body<64>(w_q4, w_scales, x_pairs, x_scales, x_bias, out, M, N, K);
}

__global__ void kernel_mini_blas_q4_mma_64x128_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
    mini_blas_q4_mma_body<128>(w_q4, w_scales, x_pairs, x_scales, x_bias, out, M, N, K);
}

// PR-B: Ampere+ (sm_80+) INT8 m16n8k32 Tensor Core prefill kernel (64x128 tile).
// Uses explicit s8.s8 signedness into non-saturating s32 accumulators (group-64 max =
// 64 * 127 * 15 = 121,920 << 2^31). Doubles MMA throughput per instruction vs m8n8k16
// while reusing the zero-bank-conflict XOR-swizzled double-buffered SMEM layout.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}
#endif

#include "fused_ffn.cuh"

template <bool Pair>
__global__ void kernel_mini_blas_q4_mma_m16n8k32_64x128_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int M,
    int N,
    int K, const uint8_t* up, float* packed_scales, float* packed_bias
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static constexpr int WM = 64;
    static constexpr int WN = 128;
    static constexpr int NI = 4; // 4 x n8 = 32 cols/warp

    __shared__ __align__(16) signed char s_a[2][WM][64];
    union TileStore {
        signed char weights[2][WN][64];
        float exchange[64*64];
    };
    __shared__ __align__(16) TileStore storage;
    auto& s_b=storage.weights;
    __shared__ float s_xs[2][WM];
    __shared__ float s_xb[2][WM];
    __shared__ float s_ws[2][WN];

    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3
    const int wm = warp_id >> 2;    // 0..1 (32 rows/warp = 2 x m16)
    const int wn = warp_id & 3;     // 0..3 (32 cols/warp = 4 x n8)

    // Adjacent CTAs share the same 128 weight rows across M tiles.
    const int m0 = blockIdx.x * WM;
    const int n0 = blockIdx.y * (Pair ? 64 : WN);
    const int packed_u64 = K >> 4;
    const int groups_k = K >> 6;
    if (groups_k <= 0) return;

    const uint2* w_u64 = reinterpret_cast<const uint2*>(w_q4);
    const int4* x_i4 = reinterpret_cast<const int4*>(x_pairs);

    // 2 m16 tiles x 4 n8 tiles x 4 floats (c0, c1 -> row gid; c2, c3 -> row gid+8)
    float acc[2][NI][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }
    }

    const int m_base = wm * 32 + gid;
    const int n_base = wn * 32 + gid;
    const int k_off = tid4 << 2;
    const int out_n0 = wn * 32 + (tid4 << 1);
    const int swz_xor_a0 = ((m_base >> 1) & 3) << 4;
    const int swz_xor_b0 = ((n_base >> 1) & 3) << 4;

    int cur = 0;
    load_mma_swz_x_tile(s_a[cur], s_xs[cur], s_xb[cur], x_i4, x_scales, x_bias, m0, 0, M, packed_u64, groups_k, tid);
    load_mma_swz_w_tile<WN,Pair>(s_b[cur], s_ws[cur], w_u64, w_scales, n0, 0, N, packed_u64, groups_k, tid, reinterpret_cast<const uint2*>(up));
    __syncthreads();

    for (int g = 0; g < groups_k; ++g) {
        int nxt = cur ^ 1;
        if (g + 1 < groups_k) {
            load_mma_swz_x_tile(s_a[nxt], s_xs[nxt], s_xb[nxt], x_i4, x_scales, x_bias, m0, g + 1, M, packed_u64, groups_k, tid);
            load_mma_swz_w_tile<WN,Pair>(s_b[nxt], s_ws[nxt], w_u64, w_scales, n0, g + 1, N, packed_u64, groups_k, tid, reinterpret_cast<const uint2*>(up));
        }

        int idot[2][NI][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                idot[mi][ni][0] = 0; idot[mi][ni][1] = 0;
                idot[mi][ni][2] = 0; idot[mi][ni][3] = 0;
            }
        }

        // 2 x m16n8k32 covers full group_k = 64
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            int ka0 = (ks ^ swz_xor_a0) + k_off;
            int ka1 = ((ks + 16) ^ swz_xor_a0) + k_off;
            int kb0 = (ks ^ swz_xor_b0) + k_off;
            int kb1 = ((ks + 16) ^ swz_xor_b0) + k_off;

            uint32_t b_reg[NI][2];
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int nc = n_base + ni * 8;
                b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&s_b[cur][nc][kb0]);
                b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&s_b[cur][nc][kb1]);
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr0 = m_base + mi * 16;
                int mr1 = mr0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][mr0][ka0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][mr1][ka0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][mr0][ka1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][mr1][ka1]);
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    mma_m16n8k32_s8(
                        idot[mi][ni][0], idot[mi][ni][1], idot[mi][ni][2], idot[mi][ni][3],
                        a0, a1, a2, a3,
                        b_reg[ni][0], b_reg[ni][1],
                        idot[mi][ni][0], idot[mi][ni][1], idot[mi][ni][2], idot[mi][ni][3]
                    );
                }
            }
        }

        float ws[NI][2];
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            int nc = out_n0 + ni * 8;
            ws[ni][0] = s_ws[cur][nc];
            ws[ni][1] = s_ws[cur][nc + 1];
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int mr0 = m_base + mi * 16;
            int mr1 = mr0 + 8;
            float xs0 = s_xs[cur][mr0], xb0 = s_xb[cur][mr0];
            float xs1 = s_xs[cur][mr1], xb1 = s_xb[cur][mr1];
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                acc[mi][ni][0] = fmaf((float)idot[mi][ni][0] * xs0 + xb0, ws[ni][0], acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf((float)idot[mi][ni][1] * xs0 + xb0, ws[ni][1], acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf((float)idot[mi][ni][2] * xs1 + xb1, ws[ni][0], acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf((float)idot[mi][ni][3] * xs1 + xb1, ws[ni][1], acc[mi][ni][3]);
            }
        }

        __syncthreads();
        cur = nxt;
    }

    if constexpr(Pair) {
        ffn_q8_epilogue(acc, storage.exchange, m0, n0, M, N,
                        reinterpret_cast<int2*>(out),packed_scales,packed_bias);
    } else {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int mg0 = m0 + m_base + mi * 16;
            int mg1 = mg0 + 8;
            if (mg0 < M) {
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    int ng = n0 + out_n0 + ni * 8;
                    if (ng < N) out[(size_t)mg0 * N + ng] = acc[mi][ni][0];
                    if (ng + 1 < N) out[(size_t)mg0 * N + ng + 1] = acc[mi][ni][1];
                }
            }
            if (mg1 < M) {
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    int ng = n0 + out_n0 + ni * 8;
                    if (ng < N) out[(size_t)mg1 * N + ng] = acc[mi][ni][2];
                    if (ng + 1 < N) out[(size_t)mg1 * N + ng + 1] = acc[mi][ni][3];
                }
            }
        }
    }
#else
    (void)w_q4; (void)w_scales; (void)x_pairs; (void)x_scales; (void)x_bias;
    (void)out; (void)M; (void)N; (void)K;
#endif
}

extern "C" {

int oktin_fused_ffn_supported() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr,kernel_mini_blas_q4_mma_m16n8k32_64x128_prefill<true>) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
}

int oktin_fused_ffn_q4(const uint8_t* gate, const uint8_t* up, const void* scales,
                       const void* x, const float* xs, const float* xb, void* pairs,
                       float* out_scales, float* out_bias, int m, int n, int k, void* stream) {
    if (!gate || !up || !scales || !x || !xs || !xb || !pairs || !out_scales || !out_bias ||
        m <= 0 || n <= 0 || n > 65535*64 || n%64 || k <= 0 || k%64) return (int)cudaErrorInvalidValue;
    kernel_mini_blas_q4_mma_m16n8k32_64x128_prefill<true>
        <<<dim3(((unsigned)m+63)/64,n/64),256,0,(cudaStream_t)stream>>>(
            gate,(const mini_bf16_t*)scales,(const int2*)x,xs,xb,(float*)pairs,
            m,n,k,up,out_scales,out_bias);
    return (int)cudaGetLastError();
}

int oktin_mini_blas_q4_dp4a_prefill(
    const uint8_t* w_q4,
    const void* w_scales_bf16,
    const void* x_pairs,
    const float* x_scales,
    const float* x_bias,
    float* out,
    int M,
    int N,
    int K,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!w_q4 || !w_scales_bf16 || !x_pairs || !x_scales || !x_bias || !out) {
        return (int)cudaErrorInvalidValue;
    }
    if ((K & 63) != 0) return (int)cudaErrorInvalidValue;
    if ((((uintptr_t)w_q4 & 7u) != 0) || (((uintptr_t)x_pairs & 15u) != 0)) {
        return (int)cudaErrorInvalidValue;
    }
    dim3 grid(
        ((unsigned int)N + (unsigned int)DP4A_BN - 1u) / (unsigned int)DP4A_BN,
        ((unsigned int)M + (unsigned int)DP4A_BM - 1u) / (unsigned int)DP4A_BM
    );
    static std::atomic<int> s_wmma_cc_ok[16]{};
    int dev = 0;
    bool use_wmma = false;
    if (M >= 32 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
        int st = s_wmma_cc_ok[dev].load(std::memory_order_acquire);
        if (st == 0) {
            int maj = 0, min = 0;
            cudaError_t e_maj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaError_t e_min = cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
            if (e_maj == cudaSuccess && e_min == cudaSuccess) {
                if ((maj * 10 + min) >= 75) {
                    cudaFuncAttributes attr{};
                    if (cudaFuncGetAttributes(&attr, kernel_mini_blas_q4_wmma_prefill) == cudaSuccess) {
                        st = (attr.binaryVersion >= 75 && attr.ptxVersion >= 75) ? 2 : 1;
                        if (st == 2) {
                            (void)cudaFuncSetAttribute(
                                kernel_mini_blas_q4_wmma_prefill,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared
                            );
                            (void)cudaFuncSetAttribute(
                                kernel_mini_blas_q4_mma_64x128_prefill,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared
                            );
                            (void)cudaGetLastError();
                        }
                        s_wmma_cc_ok[dev].store(st, std::memory_order_release);
                    } else {
                        (void)cudaGetLastError();
                    }
                } else {
                    st = 1;
                    s_wmma_cc_ok[dev].store(st, std::memory_order_release);
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        use_wmma = (st == 2);
    }
    if (use_wmma) {
        if (M >= 128 && N >= 128) {
            dim3 grid128(
                ((unsigned int)N + 127u) / 128u,
                ((unsigned int)M + 63u) / 64u
            );
            static std::atomic<int> s_mma_k32_ok[16]{};
            bool use_k32 = false;
            if ((((uintptr_t)w_q4 & 15u) == 0u) && (((uintptr_t)x_pairs & 15u) == 0u) && dev >= 0 && dev < 16) {
                int st32 = s_mma_k32_ok[dev].load(std::memory_order_acquire);
                if (st32 == 0) {
                    const char* disable_k32 = std::getenv("OKTIN_CUDA_DISABLE_MMA_K32");
                    if (disable_k32 != nullptr && disable_k32[0] == '1' && disable_k32[1] == '\0') {
                        st32 = 1;
                        s_mma_k32_ok[dev].store(st32, std::memory_order_release);
                    } else {
                        cudaFuncAttributes attr32{};
                        if (cudaFuncGetAttributes(&attr32, kernel_mini_blas_q4_mma_m16n8k32_64x128_prefill<false>) == cudaSuccess) {
                            st32 = (attr32.binaryVersion >= 80 && attr32.ptxVersion >= 80) ? 2 : 1;
                            if (st32 == 2) {
                                (void)cudaFuncSetAttribute(
                                    kernel_mini_blas_q4_mma_m16n8k32_64x128_prefill<false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared
                                );
                                (void)cudaGetLastError();
                            }
                            s_mma_k32_ok[dev].store(st32, std::memory_order_release);
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                }
                use_k32 = (st32 == 2);
            }
            if (use_k32 && grid128.x <= 65535) {
                dim3 grid_m_first(grid128.y,grid128.x);
                kernel_mini_blas_q4_mma_m16n8k32_64x128_prefill<false><<<grid_m_first, 256, 0, (cudaStream_t)stream>>>(
                    w_q4,
                    (const mini_bf16_t*)w_scales_bf16,
                    (const int2*)x_pairs,
                    x_scales,
                    x_bias,
                    out,
                    M,
                    N,
                    K, nullptr, nullptr, nullptr
                );
                return (int)cudaGetLastError();
            }
            kernel_mini_blas_q4_mma_64x128_prefill<<<grid128, 256, 0, (cudaStream_t)stream>>>(
                w_q4,
                (const mini_bf16_t*)w_scales_bf16,
                (const int2*)x_pairs,
                x_scales,
                x_bias,
                out,
                M,
                N,
                K
            );
            return (int)cudaGetLastError();
        }
        kernel_mini_blas_q4_wmma_prefill<<<grid, 256, 0, (cudaStream_t)stream>>>(
            w_q4,
            (const mini_bf16_t*)w_scales_bf16,
            (const int2*)x_pairs,
            x_scales,
            x_bias,
            out,
            M,
            N,
            K
        );
        return (int)cudaGetLastError();
    }
    kernel_mini_blas_q4_dp4a_prefill<<<grid, 256, 0, (cudaStream_t)stream>>>(
        w_q4,
        (const mini_bf16_t*)w_scales_bf16,
        (const int2*)x_pairs,
        x_scales,
        x_bias,
        out,
        M,
        N,
        K
    );
    return (int)cudaGetLastError();
}

} // extern "C"
// ============================================================================
// Single-Kernel Marlin-Style W4A16 BF16 Tensor Core Prefill GEMM (Ampere+ sm_80+)
// PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with:
//   - Tile: BM=64, BN=128, BK=64 (1 exact Q4_G64 group/step), 256 threads (2x4 warps)
//   - 3-stage cp.async.cg.shared.global pipeline for B_q4 (37,632 B static SMEM, 2 CTAs/SM)
//   - XOR-swizzled BF16 A staging + ldmatrix.sync.aligned.m8n8.x4.shared.b16 (0 bank conflicts)
//   - Register-time Q4 -> BF16 dequant (lop3.b32 + magic exponent 0x4300 + BF16x2 sub/mul)
//   - Zero runtime activation quantization; cached OKTIN_CUDA_DISABLE_W4A16=1 fallback toggle
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void cp_async_cg_16(
    uint32_t smem_addr, const void* gmem_ptr, int src_size
) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
    );
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

static __device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

static __device__ __forceinline__ uint32_t q4_byte_to_bf16x2_scaled(
    uint8_t byte, __nv_bfloat162 scale2
) {
    uint32_t t = (uint32_t)byte | ((uint32_t)byte << 12);
    uint32_t magic;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n"
        : "=r"(magic)
        : "r"(t), "r"(0x000F000Fu), "r"(0x43004300u));
    union {
        uint32_t u;
        __nv_bfloat162 b;
    } u_val, u_bias, u_out;
    u_val.u = magic;
    u_bias.u = 0x43084308u; // {136.0bf16, 136.0bf16} -> (128 + q) - 136 = q - 8 exact
    u_out.b = __hmul2(__hsub2(u_val.b, u_bias.b), scale2);
    return u_out.u;
}
#endif

__global__ void kernel_mini_blas_q4_w4a16_mma_64x128_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static constexpr int WM = 64;
    static constexpr int WN = 128;
    static constexpr int NUM_STAGES = 3;
    static constexpr int NI = 4; // 4 x n8 = 32 cols/warp

    // Total static SMEM = 24,576 + 12,288 + 768 = 37,632 B (36.75 KiB -> 2 CTAs/SM on sm_86/89)
    __shared__ __align__(16) uint16_t s_a[NUM_STAGES][WM][64];
    __shared__ __align__(16) uint8_t s_b_q4[NUM_STAGES][WN][32];
    __shared__ uint16_t s_b_scales[NUM_STAGES][WN];

    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3
    const int wm = warp_id >> 2;    // 0..1 (32 rows/warp = 2 x m16)
    const int wn = warp_id & 3;     // 0..3 (32 cols/warp = 4 x n8)

    const int m0 = blockIdx.y * WM;
    const int n0 = blockIdx.x * WN;
    const int groups_k = K >> 6;
    if (groups_k <= 0) return;

    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    const uint16_t* w_scales_u16 = reinterpret_cast<const uint16_t*>(w_scales);
    const int k_f4 = K >> 2;
    const int k_half = K >> 1;

    auto stage_tile = [&](int stage, int g) {
        // 1. Async 16B copy of B_q4 (256 threads x 16B = 4,096 B = 128 x 32 B) with XOR swizzle
        int b_nl = tid >> 1;               // 0..127
        int b_c = tid & 1;                 // 0..1
        int b_c_swz = b_c ^ ((b_nl >> 2) & 1);
        int b_ng = n0 + b_nl;
        int b_ng_safe = (b_ng < N) ? b_ng : 0;
        int b_src_sz = (b_ng < N) ? 16 : 0;
        uint32_t b_smem_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_b_q4[stage][b_nl][b_c_swz << 4])
        );
        const void* b_gmem_ptr = &w_q4[(size_t)b_ng_safe * k_half + (g << 5) + (b_c << 4)];
        cp_async_cg_16(b_smem_addr, b_gmem_ptr, b_src_sz);
        cp_async_commit();

        // 2. Stage B_scales BF16 (128 values)
        if (tid < WN) {
            int s_ng = n0 + tid;
            s_b_scales[stage][tid] = (s_ng < N)
                ? __ldg(&w_scales_u16[(size_t)s_ng * groups_k + g])
                : (uint16_t)0;
        }

        // 3. Stage A FP32 -> BF16 (64 x 64 = 512 16B chunks = 2 chunks/thread) with XOR swizzle
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int chunk_id = tid + iter * 256;
            int row = chunk_id >> 3;       // 0..63
            int c = chunk_id & 7;          // 0..7
            int c_swz = c ^ (row & 7);
            int mg = m0 + row;
            if (mg < M) {
                size_t base_f4 = (size_t)mg * k_f4 + (g << 4) + (c << 1);
                float4 f0 = __ldg(&x_f4[base_f4]);
                float4 f1 = __ldg(&x_f4[base_f4 + 1]);
                union {
                    uint4 u4;
                    __nv_bfloat162 b2[4];
                } pack;
                pack.b2[0] = __float22bfloat162_rn(make_float2(f0.x, f0.y));
                pack.b2[1] = __float22bfloat162_rn(make_float2(f0.z, f0.w));
                pack.b2[2] = __float22bfloat162_rn(make_float2(f1.x, f1.y));
                pack.b2[3] = __float22bfloat162_rn(make_float2(f1.z, f1.w));
                *reinterpret_cast<uint4*>(&s_a[stage][row][c_swz << 3]) = pack.u4;
            } else {
                *reinterpret_cast<uint4*>(&s_a[stage][row][c_swz << 3]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[2][NI][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Prologue: fill up to 2 stages
    stage_tile(0, 0);
    if (groups_k > 1) {
        stage_tile(1, 1);
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    const int ld_m_off = lane & 15;       // 0..15 row inside m16 tile
    const int ld_c_off = lane >> 4;       // 0..1 8-elem chunk inside k16
    const int n_base = wn * 32 + gid;
    const int out_n0 = wn * 32 + (tid4 << 1);

    for (int g = 0; g < groups_k; ++g) {
        int cur = g % NUM_STAGES;
        int pref_g = g + 2;
        if (pref_g < groups_k) {
            stage_tile(pref_g % NUM_STAGES, pref_g);
        }

        // Load group BF16 scales once per output tile ni
        __nv_bfloat162 scale2[NI];
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            uint16_t sc_u16 = s_b_scales[cur][n_base + ni * 8];
            union {
                uint32_t u;
                __nv_bfloat162 b;
            } u_s;
            u_s.u = (uint32_t)sc_u16 | ((uint32_t)sc_u16 << 16);
            scale2[ni] = u_s.b;
        }

        // 4 x m16n8k16 covers the full BK=64 group
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = wm * 32 + mi * 16 + ld_m_off;
                int c_swz = (ks * 2 + ld_c_off) ^ (r & 7);
                uint32_t a_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_a[cur][r][c_swz << 3])
                );
                ldmatrix_x4_b16(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], a_addr);
            }

            int c_log = ks >> 1;
            int sub_off = (ks & 1) << 3;
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int n_row = n_base + ni * 8;
                int c_swz = c_log ^ ((n_row >> 2) & 1);
                int byte_base = (c_swz << 4) + sub_off + tid4;
                uint8_t byte0 = s_b_q4[cur][n_row][byte_base];
                uint8_t byte1 = s_b_q4[cur][n_row][byte_base + 4];
                uint32_t b0 = q4_byte_to_bf16x2_scaled(byte0, scale2[ni]);
                uint32_t b1 = q4_byte_to_bf16x2_scaled(byte1, scale2[ni]);

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                        b0, b1,
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]
                    );
                }
            }
        }

        if (g + 1 < groups_k) {
            if (pref_g < groups_k) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    // Epilogue: store FP32 accumulators directly to global memory
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mg0 = m0 + wm * 32 + mi * 16 + gid;
        int mg1 = mg0 + 8;
        if (mg0 < M) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int ng = n0 + out_n0 + ni * 8;
                if (ng < N) out[(size_t)mg0 * N + ng] = acc[mi][ni][0];
                if (ng + 1 < N) out[(size_t)mg0 * N + ng + 1] = acc[mi][ni][1];
            }
        }
        if (mg1 < M) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int ng = n0 + out_n0 + ni * 8;
                if (ng < N) out[(size_t)mg1 * N + ng] = acc[mi][ni][2];
                if (ng + 1 < N) out[(size_t)mg1 * N + ng + 1] = acc[mi][ni][3];
            }
        }
    }
#else
    (void)w_q4; (void)w_scales; (void)x; (void)out; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// Turing (sm_75) Double-Buffered W4A16 FP16 Tensor Core Prefill GEMM
// PTX mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (2x per k16 slice)
//   - Tile: BM=64, BN=64, BK=64 (1 exact Q4_G64 group/step), 256 threads (2x4 warps)
//   - 2-stage double-buffered shared memory (20,736 B static SMEM, zero cp.async)
//   - Branchless Q4 -> FP16x2 unpack (lop3.b32 + magic exponent 0x6400 - 0x6408)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
static __device__ __forceinline__ void mma_m16n8k8_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

static __device__ __forceinline__ uint32_t q4_byte_to_half2_scaled(
    uint8_t byte, __half2 scale2
) {
    uint32_t t = (uint32_t)byte | ((uint32_t)byte << 12);
    uint32_t magic;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n"
        : "=r"(magic)
        : "r"(t), "r"(0x000F000Fu), "r"(0x64006400u));
    union {
        uint32_t u;
        __half2 h;
    } u_val, u_bias, u_out;
    u_val.u = magic;
    u_bias.u = 0x64086408u; // {1032.0h, 1032.0h} -> (1024 + q) - 1032 = q - 8 exact
    u_out.h = __hmul2(__hsub2(u_val.h, u_bias.h), scale2);
    return u_out.u;
}
#endif

__global__ void kernel_mini_blas_q4_w4a16_mma_sm75_64x64_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    static constexpr int WM = OKTIN_ARCH_PREFILL_TILE_M;
    static constexpr int WN = OKTIN_ARCH_PREFILL_TILE_N;
    static constexpr int NUM_STAGES = OKTIN_ARCH_PREFILL_STAGES;
    static constexpr int NI = 2; // 2 x n8 = 16 cols/warp across 4 warps = 64 cols

    __shared__ __align__(16) uint16_t s_a[NUM_STAGES][WM][64];
    __shared__ __align__(16) uint8_t s_b_q4[NUM_STAGES][WN][32];
    __shared__ uint16_t s_b_scales[NUM_STAGES][WN];

    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3
    const int wm = warp_id >> 2;    // 0..1 (32 rows/warp = 2 x m16)
    const int wn = warp_id & 3;     // 0..3 (16 cols/warp = 2 x n8)

    const int m0 = blockIdx.y * WM;
    const int n0 = blockIdx.x * WN;
    const int groups_k = K >> 6;
    if (groups_k <= 0) return;

    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    const uint16_t* w_scales_u16 = reinterpret_cast<const uint16_t*>(w_scales);
    const int k_f4 = K >> 2;
    const int k_half = K >> 1;

    auto stage_tile = [&](int stage, int g) {
        // B_q4: 64 * 32 B = 2048 B -> 256 threads * 8 B (uint2)
        int b_nl = tid >> 2; // 0..63
        int b_c = tid & 3;   // 0..3 (8 B chunk)
        int b_ng = n0 + b_nl;
        uint2 b_val = make_uint2(0u, 0u);
        if (b_ng < N) {
            b_val = __ldg(reinterpret_cast<const uint2*>(
                &w_q4[(size_t)b_ng * k_half + (g << 5) + (b_c << 3)]
            ));
        }
        *reinterpret_cast<uint2*>(&s_b_q4[stage][b_nl][b_c << 3]) = b_val;

        if (tid < WN) {
            int s_ng = n0 + tid;
            s_b_scales[stage][tid] = (s_ng < N)
                ? __ldg(&w_scales_u16[(size_t)s_ng * groups_k + g])
                : (uint16_t)0;
        }

        // A: 64 x 64 FP32 -> FP16 (512 8-elem chunks = 2 chunks/thread)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int chunk_id = tid + iter * 256;
            int row = chunk_id >> 3;
            int c = chunk_id & 7;
            int mg = m0 + row;
            union {
                uint4 u4;
                __half2 h2[4];
            } pack;
            if (mg < M) {
                size_t base_f4 = (size_t)mg * k_f4 + (g << 4) + (c << 1);
                float4 f0 = __ldg(&x_f4[base_f4]);
                float4 f1 = __ldg(&x_f4[base_f4 + 1]);
                pack.h2[0] = __float22half2_rn(make_float2(f0.x, f0.y));
                pack.h2[1] = __float22half2_rn(make_float2(f0.z, f0.w));
                pack.h2[2] = __float22half2_rn(make_float2(f1.x, f1.y));
                pack.h2[3] = __float22half2_rn(make_float2(f1.z, f1.w));
            } else {
                pack.u4 = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&s_a[stage][row][c << 3]) = pack.u4;
        }
    };

    float acc[2][NI][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    stage_tile(0, 0);
    __syncthreads();

    const int n_base = wn * 16 + gid;
    const int out_n0 = wn * 16 + (tid4 << 1);

    for (int g = 0; g < groups_k; ++g) {
        int cur = g & 1;
        int next_g = g + 1;
        if (next_g < groups_k) {
            stage_tile(next_g & 1, next_g);
        }

        __half2 scale2[NI];
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            float sc_f = __uint_as_float((uint32_t)s_b_scales[cur][n_base + ni * 8] << 16);
            scale2[ni] = __float2half2_rn(sc_f);
        }

        // 8 x m16n8k8 (2 per k16 slice) covers the full BK=64 group
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k_off = (ks << 3) + (tid4 << 1);
            int b_byte_off = (ks << 2) + tid4;
            uint32_t a0[2], a1[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + gid;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][k_off]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0 + 8][k_off]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                uint8_t byte = s_b_q4[cur][n_base + ni * 8][b_byte_off];
                uint32_t b0 = q4_byte_to_half2_scaled(byte, scale2[ni]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k8_f16(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0[mi], a1[mi], b0,
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]
                    );
                }
            }
        }

        if (next_g < groups_k) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int mg0 = m0 + wm * 32 + mi * 16 + gid;
        int mg1 = mg0 + 8;
        if (mg0 < M) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int ng = n0 + out_n0 + ni * 8;
                if (ng < N) out[(size_t)mg0 * N + ng] = acc[mi][ni][0];
                if (ng + 1 < N) out[(size_t)mg0 * N + ng + 1] = acc[mi][ni][1];
            }
        }
        if (mg1 < M) {
            #pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                int ng = n0 + out_n0 + ni * 8;
                if (ng < N) out[(size_t)mg1 * N + ng] = acc[mi][ni][2];
                if (ng + 1 < N) out[(size_t)mg1 * N + ng + 1] = acc[mi][ni][3];
            }
        }
    }
#else
    (void)w_q4; (void)w_scales; (void)x; (void)out; (void)M; (void)N; (void)K;
#endif
}

extern "C" {

int oktin_mini_blas_q4_w4a16_is_available(void) {
    static std::atomic<int> s_w4a16_ok[16]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return 0;
    }
    int st = s_w4a16_ok[dev].load(std::memory_order_acquire);
    if (st == 0) {
        const char* disable_w4a16 = std::getenv("OKTIN_CUDA_DISABLE_W4A16");
        if (disable_w4a16 != nullptr && disable_w4a16[0] == '1' && disable_w4a16[1] == '\0') {
            st = 1;
            s_w4a16_ok[dev].store(st, std::memory_order_release);
        } else {
            int maj = 0, min = 0;
            cudaError_t e_maj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaError_t e_min = cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
            int cc = (e_maj == cudaSuccess && e_min == cudaSuccess) ? (maj * 10 + min) : 0;
            if (cc >= 80) {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, kernel_mini_blas_q4_w4a16_mma_64x128_prefill) == cudaSuccess) {
                    st = (attr.binaryVersion >= 80 && attr.ptxVersion >= 80) ? 2 : 1;
                    if (st == 2) {
                        (void)cudaFuncSetAttribute(
                            kernel_mini_blas_q4_w4a16_mma_64x128_prefill,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared
                        );
                        (void)cudaGetLastError();
                    }
                    s_w4a16_ok[dev].store(st, std::memory_order_release);
                } else {
                    (void)cudaGetLastError();
                    st = 1;
                    s_w4a16_ok[dev].store(st, std::memory_order_release);
                }
            } else if (cc == 75) {
                cudaFuncAttributes attr{};
                if (cudaFuncGetAttributes(&attr, kernel_mini_blas_q4_w4a16_mma_sm75_64x64_prefill) == cudaSuccess) {
                    st = (attr.binaryVersion >= 75 && attr.ptxVersion >= 75) ? 3 : 1;
                    s_w4a16_ok[dev].store(st, std::memory_order_release);
                } else {
                    (void)cudaGetLastError();
                    st = 1;
                    s_w4a16_ok[dev].store(st, std::memory_order_release);
                }
            } else {
                (void)cudaGetLastError();
                st = 1;
                s_w4a16_ok[dev].store(st, std::memory_order_release);
            }
        }
    }
    return (st >= 2) ? 1 : 0;
}

int oktin_mini_blas_q4_w4a16_prefill(
    const uint8_t* w_q4,
    const void* w_scales_bf16,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!w_q4 || !w_scales_bf16 || !x || !out) {
        return (int)cudaErrorInvalidValue;
    }
    if ((K & 63) != 0) return (int)cudaErrorInvalidValue;
    if ((((uintptr_t)w_q4 & 15u) != 0u) || (((uintptr_t)x & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (!oktin_mini_blas_q4_w4a16_is_available()) {
        return (int)cudaErrorNotSupported;
    }
    int dev = 0, maj = 0, min = 0;
    int cc = (cudaGetDevice(&dev) == cudaSuccess
        && cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
        && cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
        ? (maj * 10 + min)
        : 0;
    if (cc == 75) {
        dim3 grid(
            ((unsigned int)N + 63u) / 64u,
            ((unsigned int)M + 63u) / 64u
        );
        kernel_mini_blas_q4_w4a16_mma_sm75_64x64_prefill<<<grid, 256, 0, (cudaStream_t)stream>>>(
            w_q4,
            (const mini_bf16_t*)w_scales_bf16,
            x,
            out,
            M,
            N,
            K
        );
        return (int)cudaGetLastError();
    }
    dim3 grid(
        ((unsigned int)N + 127u) / 128u,
        ((unsigned int)M + 63u) / 64u
    );
    kernel_mini_blas_q4_w4a16_mma_64x128_prefill<<<grid, 256, 0, (cudaStream_t)stream>>>(
        w_q4,
        (const mini_bf16_t*)w_scales_bf16,
        x,
        out,
        M,
        N,
        K
    );
    return (int)cudaGetLastError();
}

} // extern "C"
