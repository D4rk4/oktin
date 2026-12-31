#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Qwen3-VL BF16 linear layers. 128x128 CTA, 32x64 warp, 32-wide K stages.
// All layer dimensions are multiples of 16. cp.async zero-fills boundary tiles.
namespace tiled {
using BF = __nv_bfloat16;
using U = unsigned;
constexpr int stride = 40;
__device__ __forceinline__ U smem(const BF *p) { return (U)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void stage(BF *dst, const BF *x, const BF *w, int m, int n, int k,
                                      int base) {
    const int off = threadIdx.x % 4 * 8 + base;
#pragma unroll
    for (int r = threadIdx.x / 4; r < 256; r += 64) {
        bool act = r < 128;
        int row = (act ? blockIdx.y : blockIdx.x) * 128 + (r & 127);
        bool ok = row < (act ? m : n) && off < k;
        const BF *src = act ? x : w;
        asm volatile(
            "cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(smem(dst + r * stride + (off & 31))),
            "l"(ok ? src + row * k + off : src), "r"(ok ? 16 : 0)
            : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ void __launch_bounds__(256, 2) gemm(const BF *x, const BF *w, BF *y, int m, int n, int k,
                                               const BF *b, int act, const BF *skip) {
    __shared__ __align__(16) BF tiles[2][256 * stride];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wr = (warp / 2) * 32, wc = (warp % 2) * 64;
    float acc[2][8][4] = {};
    stage(tiles[0], x, w, m, n, k, 0);
    for (int base = 0; base < k; base += 32) {
        int cur = (base / 32) & 1;
        if (base + 32 < k) {
            stage(tiles[1 - cur], x, w, m, n, k, base + 32);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
#pragma unroll
        for (int step = 0; step < 32; step += 16) {
            U a[2][4];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                U ptr =
                    smem(tiles[cur] + (wr + i * 16 + lane % 16) * stride + step + (lane / 16) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(ptr));
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                U v0, v1,
                    ptr = smem(tiles[cur] + (128 + wc + j * 8 + lane % 8) * stride + step +
                               ((lane / 8) & 1) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                             : "=r"(v0), "=r"(v1)
                             : "r"(ptr));
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    float *z = acc[i][j];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
                        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(v0), "r"(v1));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int c = blockIdx.x * 128 + wc + j * 8 + (lane % 4) * 2;
#pragma unroll
            for (int sub = 0; sub < 2; sub++) {
                int r = blockIdx.y * 128 + wr + i * 16 + lane / 4 + sub * 8;
                if (r < m && c < n) {
                    int off = r * n + c;
                    float f[2];
#pragma unroll
                    for (int d = 0; d < 2; d++) {
                        float v = acc[i][j][2 * sub + d] + (b ? float(b[c + d]) : 0.f);
                        if (act == 1)
                            v *= 0.5f * (1.f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
                        if (act == 2)
                            v *= 0.5f * (1.f + erff(0.70710678f * v));
                        if (skip)
                            v += float(skip[off + d]);
                        f[d] = v;
                    }
                    *reinterpret_cast<__nv_bfloat162 *>(y + off) =
                        __floats2bfloat162_rn(f[0], f[1]);
                }
            }
        }
    }
}
inline void launch(const BF *x, const BF *w, BF *y, int m, int n, int k, const BF *b, int act,
                   const BF *skip, cudaStream_t stream) {
    gemm<<<dim3((n + 127) / 128, (m + 127) / 128), 256, 0, stream>>>(x, w, y, m, n, k, b, act,
                                                                     skip);
}
} // namespace tiled
