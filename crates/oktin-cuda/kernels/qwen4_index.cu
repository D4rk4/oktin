// Qwen4 sparse index prefill. Keep all four trained index heads and all
// candidates. Fuse dot products and head reduction into one FP32 score per
// (query, block). The caller handles causal masking and exact top-k.
#include <cuda_runtime.h>
#include <stdint.h>

namespace oktin_qsa_index {
constexpr int heads = 4;
constexpr int chunks = 128 / 8;  // 16-byte chunks per BF16 row
constexpr int queries = 16;
constexpr int blocks = 128;
constexpr int threads = 256;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int slot(int row, int chunk) {
    return row * chunks + (chunk ^ (row & 7));
}

template <int Rows>
__device__ __forceinline__ void stage(uint4 *smem, const uint4 *input, int start, int count) {
    // All threads participate even in the final, partially covered tile.
    // Repeated rows are padding only. Their scores never reach global memory.
    const int chunk = threadIdx.x % chunks;
#pragma unroll
    for (int i = 0; i < Rows; i += threads / chunks) {
        const int row = i + threadIdx.x / chunks;
        const int src = start + row < count ? start + row : 0;
        const unsigned addr = __cvta_generic_to_shared(smem + slot(row, chunk));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(input + src * chunks + chunk) : "memory");
    }
}

__device__ __forceinline__ uint4 load_tile(const uint4 *ptr) {
    uint4 a;
    const unsigned addr = __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    return a;
}

__device__ __forceinline__ void dot(float4 &c, uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A pair of lanes owns two blocks of one query. Even lanes have heads
// 0/1, odd lanes 2/3. Exchange the last two terms of the first block and
// the partial sum of the second, retaining head order in both reductions.
__device__ __forceinline__ float combine(float4 c, bool second) {
    const float a = fmaxf(c.x, 0.0f), b = fmaxf(c.y, 0.0f);
    const float d = fmaxf(c.z, 0.0f), e = fmaxf(c.w, 0.0f);
    const float other = __shfl_xor_sync(0xffffffff, second ? a : __fadd_rn(d, e), 1);
    const float last = __shfl_xor_sync(0xffffffff, b, 1);
    const float first = second ? other : __fadd_rn(a, b);
    return __fadd_rn(__fadd_rn(first, second ? d : other), second ? e : last);
}
#endif

// One CTA scores 16 queries against 128 keys. Each warp covers 32 keys
// and 32 query heads, accumulating all 128 channels without split-K.
__global__ void score(const uint4 *__restrict__ q, const uint4 *__restrict__ pool,
                      float *__restrict__ scores, int n, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 keys[blocks * chunks];
    __shared__ uint4 query[queries * heads * chunks];
    const int q0 = blockIdx.x * queries, k0 = blockIdx.y * blocks;
    stage<blocks>(keys, pool, k0, m);
    stage<queries * heads>(query, q, q0 * heads, n * heads);
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int key_row = (warp % 4) * 32, q_row = (warp / 4) * 32;
    float4 sums[2][4] = {};
#pragma unroll
    for (int c = 0; c < chunks; c += 2) {
        uint4 a[2], b[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // A packs two groups of eight keys for each half of K=16.
            // B packs both halves for eight query heads before the next eight.
            const int ar = key_row + i * 16 + lane % 16;
            const int br = q_row + i * 16 + lane % 8 + (lane / 16) * 8;
            a[i] = load_tile(keys + slot(ar, c + lane / 16));
            b[i] = load_tile(query + slot(br, c + (lane / 8) % 2));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                dot(sums[i][2 * j], a[i], b[j].x, b[j].y);
                dot(sums[i][2 * j + 1], a[i], b[j].z, b[j].w);
            }
        }
    }

    // One warp writes two contiguous 16-score spans per MMA fragment.
    const bool second = lane & 1;
    const int key = k0 + key_row + lane / 4 + 8 * int(second);
    const int row = q0 + q_row / heads + (lane % 4) / 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float result = combine(sums[i][j], second);
            const int token = row + 2 * j, col = key + 16 * i;
            if (token < n && col < m) scores[token * m + col] = result;
        }
    }
#endif
}
}  // namespace oktin_qsa_index

// Contiguous BF16 q[n,4,128], pool[m,128] and disjoint FP32 scores[n,m].
// The stream owner retains all three buffers until the kernel completes.
extern "C" int oktin_qwen4_index(const void *q, const void *pool, float *scores,
                                 int n, int m, cudaStream_t stream) {
    if (!q || !pool || !scores || n < 32 || n > 4096 || m < 1 || m > 262144 ||
        ((uintptr_t(q) | uintptr_t(pool)) & 15) || (uintptr_t(scores) & 3))
        return cudaErrorInvalidValue;
    cudaFuncAttributes attr{};
    cudaError_t rc = cudaFuncGetAttributes(&attr, oktin_qsa_index::score);
    if (rc != cudaSuccess) return rc;
    if (attr.ptxVersion < 80) return cudaErrorNotSupported;

    constexpr int nq = oktin_qsa_index::queries, nk = oktin_qsa_index::blocks;
    const dim3 grid((n + nq - 1) / nq, (m + nk - 1) / nk);
    oktin_qsa_index::score<<<grid, oktin_qsa_index::threads, 0, stream>>>(
        static_cast<const uint4 *>(q), static_cast<const uint4 *>(pool), scores, n, m);
    return cudaGetLastError();
}
