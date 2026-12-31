// Batch-one Gated DeltaNet. QKV follows causal convolution and SiLU.
// Decay and beta are already exponentiated and sigmoided respectively.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr int warps = 4, rows = 4;

struct Gdn {
    const __nv_bfloat16 *qkv;  // [T, 2 * HK * DK + HV * DV]
    const float *decay, *beta; // [T, HV]
    float *state;              // [HV, DV, DK]
    __nv_bfloat16 *out;        // [T, HV, DV]
    int tokens, heads_k, heads_v, dim_v;
};

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// Each warp reuses one normalized Q/K pair across four value rows and keeps
// its slice of the recurrent state in registers for the entire sequence.
template <int DK>
__global__ void recurrent(Gdn p) {
    constexpr int n = DK / 32;
    const int lane = threadIdx.x, head = blockIdx.y;
    const int key_head = head / (p.heads_v / p.heads_k);
    const size_t row = size_t(head) * p.dim_v + (blockIdx.x * warps + threadIdx.y) * rows;
    const int width_k = p.heads_k * DK;
    const size_t width_v = size_t(p.heads_v) * p.dim_v;
    float *state = p.state + row * DK + lane;
    float s[rows][n];
#pragma unroll
    for (int r = 0; r < rows; ++r)
#pragma unroll
        for (int i = 0; i < n; ++i)
            s[r][i] = state[r * DK + i * 32];

    for (int t = 0; t < p.tokens; ++t) {
        const auto *x = p.qkv + t * (2 * width_k + width_v);
        const size_t gate = size_t(t) * p.heads_v + head;
        const float decay = p.decay[gate], beta = p.beta[gate];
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
            if (lane == 0) p.out[t * width_v + row + r] = __float2bfloat16_rn(y);
        }
    }

#pragma unroll
    for (int r = 0; r < rows; ++r)
#pragma unroll
        for (int i = 0; i < n; ++i)
            state[r * DK + i * 32] = s[r][i];
}
} // namespace

extern "C" int oktin_qwen4_gdn(const void *qkv, const float *decay, const float *beta,
                               float *state, void *out, int tokens, int heads_k,
                               int heads_v, int dim_k, int dim_v, void *stream) {
    if (!qkv || !decay || !beta || !state || !out || tokens < 1 ||
        heads_k < 1 || heads_v < 1 || heads_v > 65535 || heads_v % heads_k ||
        dim_v < 1 || dim_v % (warps * rows))
        return int(cudaErrorInvalidValue);

    Gdn p{static_cast<const __nv_bfloat16 *>(qkv), decay, beta, state,
          static_cast<__nv_bfloat16 *>(out), tokens, heads_k, heads_v, dim_v};
    const dim3 grid(dim_v / (warps * rows), heads_v), block(32, warps);
    auto s = static_cast<cudaStream_t>(stream);
    switch (dim_k) {
    case 64:  recurrent<64><<<grid, block, 0, s>>>(p); break;
    case 128: recurrent<128><<<grid, block, 0, s>>>(p); break;
    case 256: recurrent<256><<<grid, block, 0, s>>>(p); break;
    default: return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}
