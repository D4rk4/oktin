#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Packed XLM-R attention. One tile belongs to one sequence only. Both
// ends of the K/V loop use its true length, never the aligned batch size.
struct Tile {
    int start, length, offset;
};
namespace encoder_attention {
using Half = half;
using U = unsigned;
#define DI __device__ __forceinline__
DI U addr(const void *p) { return (U)__cvta_generic_to_shared(p); }
DI U pack(Half a, Half b) { return U(__half_as_ushort(a)) | (U(__half_as_ushort(b)) << 16); }
DI void mma(float *c, const U *a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int D, int B, int W> DI void fetch(Half *s, const Half *g, int pos, int n) {
    constexpr int cols = D / 8;
#pragma unroll
    for (int i = 0; i < cols * B; i += W * 32) {
        int vec = i + threadIdx.x;
        if (vec < B * cols) {
            int row = pos + vec / cols;
            int off = row * 1024 + 8 * (vec % cols);
            bool valid = row < n;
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
    attend(const Half *__restrict__ Q, const Half *__restrict__ K, const Half *__restrict__ V,
           Half *__restrict__ O, const Tile *tiles) {
    const auto tile = tiles[blockIdx.x];
    const int n = tile.length;
    if (n == 0)
        return;
    constexpr float scale = 0.125f;
    static_assert(D == 64);
    __shared__ __align__(16) Half ks[B * 72], vs[B * 72];
    int lane = threadIdx.x % 32, group = lane / 4, pair = lane % 4;
    int row = tile.offset + (threadIdx.x / 32) * 16 + group;
    int start = tile.start * 1024 + blockIdx.y * D;
    Q += start;
    K += start;
    V += start;
    O += start;
    fetch<D, B, W>(ks, K, 0, n);
    U q[D / 4];
#pragma unroll
    for (int i = 0; i < D / 8; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const Half *p = Q + min(row + 8 * j, n - 1) * 1024 + i * 8 + 2 * pair;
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
                Half *dest = O + (row + 8 * r) * 1024 + j * 8 + 2 * pair;
                dest[0] = Half(of[j][2 * r] * inv);
                dest[1] = Half(of[j][2 * r + 1] * inv);
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}
#undef DI
inline void launch(const Half *qkv, Half *out, const Tile *tiles, int rows, int capacity,
                   cudaStream_t stream) {
    const int plane = rows * 1024;
    attend<64, 64, 4>
        <<<dim3(capacity, 16), 128, 0, stream>>>(qkv, qkv + plane, qkv + 2 * plane, out, tiles);
}
} // namespace encoder_attention
