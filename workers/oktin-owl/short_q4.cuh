#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Q4_G64 short-suffix prefill. Each warp reuses one unpacked weight across
// Rows tokens and each activation across Cols output channels. Lane k still
// accumulates packs k,k+32,... in nibble order, matching the FP32 fallback.
namespace owl_short {
template<int Rows, int Cols>
__global__ void project(const unsigned *__restrict__ q4,
                        const __nv_bfloat16 *__restrict__ scales,
                        const float4 *__restrict__ x, float *__restrict__ out,
                        int m, int n, int k) {
    const int lane = threadIdx.x % 32;
    const int col = (blockIdx.x * 4 + threadIdx.x / 32) * Cols;
    const int row = blockIdx.y * Rows;
    if (col >= n) return;
    float acc[Rows][Cols] = {};
    for (int pack = lane; pack < k / 8; pack += 32) {
        unsigned word[Cols];
        float step[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            word[c] = q4[(col + c) * (k / 8) + pack];
            step[c] = float(scales[(col + c) * (k / 64) + pack / 8]);
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float4 a[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                a[r] = x[min(row + r, m - 1) * (k / 4) + 2 * pack + half];
#pragma unroll
            for (int c = 0; c < Cols; ++c) {
                unsigned v = word[c] >> (16 * half);
                float w0 = (int(v & 15u) - 8) * step[c];
                float w1 = (int((v >> 4) & 15u) - 8) * step[c];
                float w2 = (int((v >> 8) & 15u) - 8) * step[c];
                float w3 = (int((v >> 12) & 15u) - 8) * step[c];
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    float y = fmaf(w0, a[r].x, acc[r][c]);
                    y = fmaf(w1, a[r].y, y);
                    y = fmaf(w2, a[r].z, y);
                    acc[r][c] = fmaf(w3, a[r].w, y);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (row + r >= m) break;
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float v = acc[r][c];
#pragma unroll
            for (int d = 16; d; d >>= 1)
                v += __shfl_down_sync(0xffffffff, v, d);
            if (!lane) out[(row + r) * n + col + c] = v;
        }
    }
}

template<int Rows>
void launch(const unsigned *q4, const __nv_bfloat16 *scales,
            const float4 *x, float *out, int m, int n, int k, cudaStream_t stream) {
    project<Rows,4><<<dim3((n + 15) / 16,(m + Rows - 1) / Rows),128,0,stream>>>(
        q4,scales,x,out,m,n,k);
}
extern "C" int owl35_short_q4(const unsigned *q4, const __nv_bfloat16 *scales,
                              const float4 *x, float *out, int m, int n, int k,
                              cudaStream_t stream) {
    if (m < 2 || m >= 64 || n <= 0 || n % 4 || k <= 0 || k % 64)
        return int(cudaErrorInvalidValue);
    if (m <= 4) launch<4>(q4,scales,x,out,m,n,k,stream);
    else launch<8>(q4,scales,x,out,m,n,k,stream);
    return int(cudaGetLastError());
}
} // namespace owl_short
