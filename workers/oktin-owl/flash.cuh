#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Dense single-image attention for Qwen3-VL on Ampere and newer GPUs.
// The D72 kernel uses a final K=8 MMA. D64 has four full K=16 tiles.
// The shared row stride of 72 rotates 16-byte segments over the banks.
namespace qwen_vl {
using BF = __nv_bfloat16;
using U = unsigned;
#define DI __device__ __forceinline__
DI U addr(const void *p) { return (U)__cvta_generic_to_shared(p); }
DI U pack(BF a, BF b) { return U(__bfloat16_as_ushort(a)) | (U(__bfloat16_as_ushort(b)) << 16); }
DI void mma(float *c, const U *a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void tail8(float *c, const U *a, U b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
}
template <int D, int B, int W> DI void fetch(BF *s, const BF *g, int pos, int n) {
    constexpr int cols = D / 8;
#pragma unroll
    for (int i = 0; i < cols * B; i += W * 32) {
        int vec = i + threadIdx.x;
        if (vec < B * cols) {
            int off = pos * D + 8 * vec;
            bool valid = off < n * D;
            U to = addr(s + (vec / cols) * 72 + 8 * (vec % cols));
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(to),
                         "l"(valid ? g + off : g), "r"(valid ? 16 : 0)
                         : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
DI void waitone() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
}
DI float sum4(float a) {
    a += __shfl_xor_sync(0xffffffff, a, 2);
    return a + __shfl_xor_sync(0xffffffff, a, 1);
}
DI float max4(float a) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
    return fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
}
template <int D, int B, int W>
__global__ void __launch_bounds__(32 * W)
    attend(const BF *__restrict__ Q, const BF *__restrict__ K, const BF *__restrict__ V,
           BF *__restrict__ O, int n, float scale) {
    static_assert(D == 64 || D == 72);
    __shared__ __align__(16) BF ks[B * 72], vs[B * 72];
    int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
    int head = blockIdx.y, row = (blockIdx.x * W + threadIdx.x / 32) * 16 + group;
    Q += head * n * D;
    K += head * n * D;
    V += head * n * D;
    fetch<D, B, W>(ks, K, 0, n);
    U q[D / 4];
#pragma unroll
    for (int i = 0; i < D / 8; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const BF *p = Q + min(row + 8 * j, n - 1) * D + i * 8 + 2 * pair;
            q[2 * i + j] = pack(p[0], p[1]);
        }
    }
    float mx[2] = {-1.e30f, -1.e30f}, z[2] = {};
    float of[D / 8][4] = {};
    for (int base = 0; base < n; base += B) {
        if (base)
            __syncthreads();
        fetch<D, B, W>(vs, V, base, n);
        waitone();
        float s[B / 8][4] = {};
#pragma unroll
        for (int j = 0; j < B / 8; j++) {
            U k = addr(ks + (8 * j + lane % 8) * 72);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                U a, b;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                             : "=r"(a), "=r"(b)
                             : "r"(k + i * 32 + ((lane >> 3) & 1) * 16));
                mma(s[j], q + 4 * i, a, b);
            }
            if constexpr (D == 72) {
                U t;
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0},[%1];"
                             : "=r"(t)
                             : "r"(k + 128));
                tail8(s[j], q + 16, t);
            }
        }
        __syncthreads();
        fetch<D, B, W>(ks, K, base + B, n);
        U p[B / 4];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float m = mx[r];
#pragma unroll
            for (int j = 0; j < B / 8; j++) {
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    float &x = s[j][2 * r + u];
                    x = base + j * 8 + pair * 2 + u < n ? x * scale : -1.e30f;
                    m = fmaxf(m, x);
                }
            }
            m = max4(m);
            float f = __expf(mx[r] - m);
            mx[r] = m;
            float part = 0;
#pragma unroll
            for (int j = 0; j < B / 8; j++) {
                float a = __expf(s[j][r * 2] - m), b = __expf(s[j][r * 2 + 1] - m);
                p[2 * j + r] = pack(a, b);
                part += a;
                part += b;
            }
            z[r] = z[r] * f + part;
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                of[j][2 * r] *= f;
                of[j][2 * r + 1] *= f;
            }
        }
        waitone();
#pragma unroll
        for (int k = 0; k < B / 16; k++) {
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                U a, b;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                             : "=r"(a), "=r"(b)
                             : "r"(addr(vs + (16 * k + lane % 16) * 72 + j * 8)));
                mma(of[j], p + 4 * k, a, b);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float inv = 1.f / sum4(z[r]);
        if (row + 8 * r < n) {
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                BF *dest = O + ((row + 8 * r) * gridDim.y + head) * D + j * 8 + 2 * pair;
                dest[0] = BF(of[j][2 * r] * inv);
                dest[1] = BF(of[j][2 * r + 1] * inv);
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}
#undef DI

template <int D>
void launch(const BF *packed, BF *out, int n, int heads, cudaStream_t stream = nullptr) {
    constexpr int warps = 8;
    constexpr int queries = warps * 16;
    const int plane = n * heads * D;
    attend<D, 64, warps><<<dim3((n + queries - 1) / queries, heads), 32 * warps, 0, stream>>>(
        packed, packed + plane, packed + 2 * plane, out, n, 1.f / sqrtf(float(D)));
}
} // namespace qwen_vl
