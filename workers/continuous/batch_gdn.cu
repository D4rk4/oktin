// Segmented Qwen4 Gated DeltaNet. Rows are [batch, time] in sequence order;
// each sequence advances its own slot for only its valid (unpadded) prefix.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int warps = 4, rows = 4;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

template <int DK>
__global__ void recurrent(const __nv_bfloat16 *qkv, const float *decays,
                          const float *betas, float *states, const int64_t *slots,
                          const int64_t *lengths, __nv_bfloat16 *out, int time,
                          int heads_k, int heads_v, int dim_v, int slot_stride,
                          int length_stride) {
    constexpr int n = DK / 32;
    const int lane = threadIdx.x, head = blockIdx.y, batch = blockIdx.z;
    const int key_head = head / (heads_v / heads_k);
    const size_t row = size_t(head) * dim_v + (blockIdx.x * warps + threadIdx.y) * rows;
    const int width_k = heads_k * DK;
    const size_t width_v = size_t(heads_v) * dim_v;
    const size_t slot = size_t(slots[size_t(batch) * slot_stride]);
    const int64_t count64 = lengths ? lengths[size_t(batch) * length_stride] : 1;
    const int count = count64 < 0 ? 0 : count64 > time ? time : int(count64);
    float *state = states + (slot * width_v + row) * DK + lane;
    float s[rows][n];
#pragma unroll
    for (int r = 0; r < rows; ++r)
#pragma unroll
        for (int i = 0; i < n; ++i)
            s[r][i] = state[r * DK + i * 32];

    for (int t = 0; t < count; ++t) {
        const size_t token = size_t(batch) * time + t;
        const auto *x = qkv + token * (2 * width_k + width_v);
        const size_t gate = token * heads_v + head;
        const float decay = decays[gate], beta = betas[gate];
        float q[n], k[n], qq = 0.f, kk = 0.f;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const int j = key_head * DK + i * 32 + lane;
            q[i] = __bfloat162float(x[j]);
            k[i] = __bfloat162float(x[width_k + j]);
            qq = fmaf(q[i], q[i], qq);
            kk = fmaf(k[i], k[i], kk);
        }
        const float q_scale = rsqrtf(warp_sum(qq) + 1e-6f) * rsqrtf(float(DK));
        const float k_scale = rsqrtf(warp_sum(kk) + 1e-6f);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            q[i] *= q_scale;
            k[i] *= k_scale;
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const float v = __bfloat162float(x[2 * width_k + row + r]);
            float pred = 0.f;
#pragma unroll
            for (int i = 0; i < n; ++i) {
                s[r][i] *= decay;
                pred = fmaf(s[r][i], k[i], pred);
            }
            const float delta = beta * (v - warp_sum(pred));
            float y = 0.f;
#pragma unroll
            for (int i = 0; i < n; ++i) {
                s[r][i] = fmaf(delta, k[i], s[r][i]);
                y = fmaf(s[r][i], q[i], y);
            }
            y = warp_sum(y);
            if (lane == 0) out[token * width_v + row + r] = __float2bfloat16_rn(y);
        }
    }
    if (lane == 0) {
        for (int t = count; t < time; ++t)
#pragma unroll
            for (int r = 0; r < rows; ++r)
                out[(size_t(batch) * time + t) * width_v + row + r] = __float2bfloat16_rn(0.f);
    }
#pragma unroll
    for (int r = 0; r < rows; ++r)
#pragma unroll
        for (int i = 0; i < n; ++i)
            state[r * DK + i * 32] = s[r][i];
}
} // namespace

// CUDA tensors on the supplied stream; slots must be in range and distinct.
extern "C" int oktin_batch_gdn_segmented(const void *qkv, const float *decay, const float *beta,
                               float *state, const int64_t *slots, const int64_t *lengths,
                               void *out, int batch, int time, int heads_k, int heads_v,
                               int dim_k, int dim_v, int slot_stride, int length_stride,
                               void *stream) {
    if (!qkv || !decay || !beta || !state || !slots || !out || batch < 1 || batch > 65535 ||
        time < 1 || (!lengths && time != 1) || heads_k < 1 || heads_v < 1 || heads_v > 65535 ||
        heads_v % heads_k || dim_v < 1 || dim_v % (warps * rows) || slot_stride < 1 ||
        (lengths && length_stride < 0)) return int(cudaErrorInvalidValue);
    const dim3 grid(dim_v / (warps * rows), heads_v, batch), block(32, warps);
    auto s = static_cast<cudaStream_t>(stream);
#define LAUNCH(D) recurrent<D><<<grid, block, 0, s>>>((const __nv_bfloat16*)qkv, decay, beta, state, slots, lengths, (__nv_bfloat16*)out, time, heads_k, heads_v, dim_v, slot_stride, length_stride)
    switch (dim_k) {
    case 64:  LAUNCH(64); break;
    case 128: LAUNCH(128); break;
    case 256: LAUNCH(256); break;
    default: return int(cudaErrorInvalidValue);
    }
#undef LAUNCH
    return int(cudaGetLastError());
}
