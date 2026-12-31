// Qwen4 hyper-connections. Inputs are contiguous BF16 [tokens, count, hidden].
// The FP32 gain [count, hidden] already includes the unit offset.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int threads = 256;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template <int H>
__global__ void rms(const bf16 *x, const float *gain, bf16 *out, int hidden, float eps) {
    const int width = H ? H : hidden;
    const size_t base = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * width;
    x += base;
    out += base;
    gain += blockIdx.y * width;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;

    // Keep the 2048-wide row in registers. Larger generic rows are reread.
    float values[H ? H / threads : 1];
    float sum = 0.f;
    for (int offset = 0; offset < width; offset += threads) {
        const int i = offset + tid;
        if (!H && i >= width) break;
        const float v = __bfloat162float(x[i]);
        if constexpr (H != 0) values[offset / threads] = v;
        sum = fmaf(v, v, sum);
    }
    __shared__ float partial[threads / 32];
    sum = warp_sum(sum);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = warp_sum(lane < threads / 32 ? partial[lane] : 0.f);
        if (!lane) {
            const float mean = __fmul_rn(sum, __fdiv_rn(1.f, float(width)));
            partial[0] = rsqrtf(mean + eps);
        }
    }
    __syncthreads();
    const float inv = partial[0];
    for (int offset = 0; offset < width; offset += threads) {
        const int i = offset + tid;
        if (!H && i >= width) break;
        const float v = H ? values[offset / threads] : __bfloat162float(x[i]);
        out[i] = __float2bfloat16_rn(v * inv * gain[i]);
    }
}

__global__ void gated_mean(const bf16 *x, const bf16 *gate, bf16 *out, int count, int hidden) {
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const size_t base = size_t(blockIdx.x) * count * hidden + i;
    float sum = 0.f;
#pragma unroll 4
    for (int c = 0; c < count; ++c) {
        const size_t j = base + c * hidden;
        // PyTorch rounds sigmoid and product separately before the FP32 reduction.
        const bf16 g = __float2bfloat16_rn(1.f / (1.f + expf(-__bfloat162float(gate[j]))));
        const bf16 y = __float2bfloat16_rn(__bfloat162float(g) * __bfloat162float(x[j]));
        sum += __bfloat162float(y);
    }
    out[size_t(blockIdx.x) * hidden + i] = __float2bfloat16_rn(sum * __fdiv_rn(1.f, float(count)));
}

bool valid(const void *x, const void *other, void *out, int tokens, int count, int hidden) {
    return x && other && out && !((uintptr_t(x) | uintptr_t(other) | uintptr_t(out)) & 1) &&
           tokens > 0 && count >= 1 && count <= 16 &&
           hidden >= 16 && hidden <= 32768 && hidden % 16 == 0;
}
} // namespace

extern "C" int oktin_qwen4_hc_norm(const void *x, const float *gain, void *out, int tokens,
                                   int count, int hidden, float eps, void *stream) {
    if (!valid(x, gain, out, tokens, count, hidden) || uintptr_t(gain) % alignof(float) ||
        !(eps > 0.f) || !isfinite(eps))
        return int(cudaErrorInvalidValue);
    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(tokens, count);
    auto input = static_cast<const bf16 *>(x);
    auto result = static_cast<bf16 *>(out);
    if (hidden == 2048)
        rms<2048><<<grid, threads, 0, s>>>(input, gain, result, hidden, eps);
    else
        rms<0><<<grid, threads, 0, s>>>(input, gain, result, hidden, eps);
    return int(cudaGetLastError());
}

extern "C" int oktin_qwen4_hc_mix(const void *x, const void *gate, void *out, int tokens,
                                  int count, int hidden, void *stream) {
    if (!valid(x, gate, out, tokens, count, hidden)) return int(cudaErrorInvalidValue);
    constexpr int block = 64;
    const dim3 grid(tokens, (hidden + block - 1) / block);
    gated_mean<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16 *>(x), static_cast<const bf16 *>(gate), static_cast<bf16 *>(out), count, hidden);
    return int(cudaGetLastError());
}
