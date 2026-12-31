// Bulk Qwen4 GDN on Thor. Keep expf and division at normal CUDA precision.
// Do not use --use_fast_math here: the result feeds persistent recurrent state.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int width = 8192, heads = 32, dim = 128, steps = 4;
constexpr int threads = 128;

// Reuse a sliding window in registers for four consecutive output rows.
// Read directly from the strided QKV slice, including three prior rows.
__global__ void conv_silu(const bf16 *__restrict__ x_in, const bf16 *__restrict__ history,
                          const bf16 *__restrict__ weights, bf16 *__restrict__ out,
                          int tokens, int stride) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = blockIdx.y * steps;
    float w[4], x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[j] = __bfloat162float(weights[j * width + col]);
        if (j < 3) {
            const bf16 *p = first ? x_in + (first - 3 + j) * stride : history + j * width;
            x[j] = __bfloat162float(p[col]);
        }
    }
#pragma unroll
    for (int i = 0; i < steps; ++i) {
        const int row = first + i;
        if (row >= tokens) return;
        x[3] = __bfloat162float(x_in[row * stride + col]);
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sum = __fadd_rn(sum, __fmul_rn(x[j], w[j]));
        out[row * width + col] = __float2bfloat16_rn(sum / (1.f + expf(-sum)));
#pragma unroll
        for (int j = 0; j < 3; ++j) x[j] = x[j + 1];
    }
}

// One warp owns a value head. Z is a slice of the merged projection, so
// its row stride includes QKV and both control projections.
__global__ void norm_gate(const bf16 *__restrict__ y, const bf16 *__restrict__ z,
                          const bf16 *__restrict__ gain, bf16 *__restrict__ out,
                          int stride, float eps) {
    const int lane = threadIdx.x % 32, head = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int base = head * dim + 4 * lane;
    const int gate = (head / heads) * stride + (head % heads) * dim + 4 * lane;
    // Match the contiguous FP32 mean over 128 columns in PyTorch 2.14.
    // Four consecutive squares per lane, then reduce by halving the distance.
    float x[4], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = __bfloat162float(y[base + i]);
        sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, d);
    const float inv = rsqrtf(sum / dim + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = __bfloat162float(gain[4 * lane + i]);
        const float s = 1.f / (1.f + expf(-__bfloat162float(z[gate + i])));
        // Keep both BF16 boundaries of the eager normalization and gain.
        const float unit = __bfloat162float(__float2bfloat16_rn(x[i] * inv));
        const float value = __bfloat162float(__float2bfloat16_rn(unit * g));
        out[base + i] = __float2bfloat16_rn(value * s);
    }
}
} // namespace

extern "C" int oktin_qwen4_conv_silu(const void *x, const void *history, const void *weights,
                                      void *out, int tokens, int stride, cudaStream_t stream) {
    if (!x || !history || !weights || !out || tokens < 512 || tokens > 4096 ||
        stride < width || stride > 32768 ||
        ((uintptr_t(x) | uintptr_t(history) | uintptr_t(weights) | uintptr_t(out)) & 1))
        return cudaErrorInvalidValue;
    const dim3 grid(width / threads, (tokens + steps - 1) / steps);
    conv_silu<<<grid, threads, 0, stream>>>(static_cast<const bf16 *>(x),
        static_cast<const bf16 *>(history), static_cast<const bf16 *>(weights),
        static_cast<bf16 *>(out), tokens, stride);
    return cudaGetLastError();
}

extern "C" int oktin_qwen4_norm_gate(const void *y, const void *z, const void *gain, void *out,
                                      int tokens, int stride, float eps, cudaStream_t stream) {
    if (!y || !z || !gain || !out || tokens < 512 || tokens > 4096 ||
        stride < heads * dim || stride > 32768 || !(eps > 0.f) || !isfinite(eps) ||
        ((uintptr_t(y) | uintptr_t(z) | uintptr_t(gain) | uintptr_t(out)) & 1))
        return cudaErrorInvalidValue;
    const int grid = tokens * heads / (threads / 32);
    norm_gate<<<grid, threads, 0, stream>>>(static_cast<const bf16 *>(y),
        static_cast<const bf16 *>(z), static_cast<const bf16 *>(gain),
        static_cast<bf16 *>(out), stride, eps);
    return cudaGetLastError();
}
