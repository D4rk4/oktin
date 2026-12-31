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
template <int DK, bool Replay>
__global__ void recurrent(Gdn p, float *records, const int *control) {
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

    // CompactGDN (Clark, Wan and Lu, arXiv:2612.43779, §3.1).
    // We write the always-accepted anchor and defer only the suffix.
    float *next = nullptr;
    const size_t stride = p.heads_v + width_k + width_v;
    if constexpr (Replay) {
        // A previous verification saved only its anchor state. Finish its
        // accepted prefix now, using exactly the FP32 operands of the original
        // FMAs, before consuming this block. Distinct slots avoid inter-CTA
        // read/write races on keys shared by several value heads.
        const int slot = control[0] & 1;
        const int accepted = min(control[1], 8);
        const float *prev = records + (1 - slot) * 7 * stride;
        next = records + slot * 7 * stride;
        for (int t = 1; t < accepted; ++t) {
            const float *rec = prev + (t - 1) * stride;
            const float g = rec[head];
            float key[n];
#pragma unroll
            for (int i = 0; i < n; ++i)
                key[i] = rec[p.heads_v + key_head * DK + i * 32 + lane];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                const float delta = rec[p.heads_v + width_k + row + r];
#pragma unroll
                for (int i = 0; i < n; ++i)
                    s[r][i] = fmaf(delta, key[i], s[r][i] * g);
            }
        }
    }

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

        // One writer per normalized key and value-head decay.
        if (Replay && t && !blockIdx.x && !threadIdx.y) {
            if (!lane) next[head] = decay;
            if (head == key_head * (p.heads_v / p.heads_k)) {
#pragma unroll
                for (int i = 0; i < n; ++i)
                    next[p.heads_v + key_head * DK + i * 32 + lane] = k[i];
            }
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
            if (lane == 0) {
                p.out[t * width_v + row + r] = __float2bfloat16_rn(y);
                if (Replay && t) next[p.heads_v + width_k + row + r] = delta;
            }
        }
        if constexpr (Replay) {
            if (t == 0) {
#pragma unroll
                for (int r = 0; r < rows; ++r)
#pragma unroll
                    for (int i = 0; i < n; ++i)
                        state[r * DK + i * 32] = s[r][i];
            } else {
                next += stride;
            }
        }
    }

    // A zero-length replay materializes the pending prefix for comparison.
    if (!Replay || !p.tokens) {
#pragma unroll
        for (int r = 0; r < rows; ++r)
#pragma unroll
            for (int i = 0; i < n; ++i)
                state[r * DK + i * 32] = s[r][i];
    }
}

template <bool Replay>
int launch(const void *qkv, const float *decay, const float *beta, float *state, void *out,
           int tokens, int heads_k, int heads_v, int dim_k, int dim_v, float *records,
           const int *control, void *stream) {
    if constexpr (Replay) {
        if (!records || !control || tokens < 0 || tokens > 8) return int(cudaErrorInvalidValue);
    } else if (tokens < 1) {
        return int(cudaErrorInvalidValue);
    }
    if (!qkv || !decay || !beta || !state || !out ||
        heads_k < 1 || heads_v < 1 || heads_v > 65535 || heads_v % heads_k ||
        dim_v < 1 || dim_v % (warps * rows))
        return int(cudaErrorInvalidValue);

    Gdn p{static_cast<const __nv_bfloat16 *>(qkv), decay, beta, state,
          static_cast<__nv_bfloat16 *>(out), tokens, heads_k, heads_v, dim_v};
    const dim3 grid(dim_v / (warps * rows), heads_v), block(32, warps);
    auto s = static_cast<cudaStream_t>(stream);
    switch (dim_k) {
    case 64:  recurrent<64, Replay><<<grid, block, 0, s>>>(p, records, control); break;
    case 128: recurrent<128, Replay><<<grid, block, 0, s>>>(p, records, control); break;
    case 256: recurrent<256, Replay><<<grid, block, 0, s>>>(p, records, control); break;
    default: return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}
} // namespace

extern "C" int oktin_qwen4_gdn(const void *qkv, const float *decay, const float *beta,
                               float *state, void *out, int tokens, int heads_k,
                               int heads_v, int dim_k, int dim_v, void *stream) {
    return launch<false>(qkv, decay, beta, state, out, tokens, heads_k, heads_v,
                         dim_k, dim_v, nullptr, nullptr, stream);
}

// One [2, 7, HV + HK*DK + HV*DV] FP32 workspace per layer. Share the
// [write slot, previously accepted inputs] control pair across all layers.
extern "C" int oktin_qwen4_gdn_replay(const void *qkv, const float *decay, const float *beta,
                                      float *state, void *out, int tokens, int heads_k,
                                      int heads_v, int dim_k, int dim_v, float *records,
                                      const int *control, void *stream) {
    return launch<true>(qkv, decay, beta, state, out, tokens, heads_k, heads_v,
                        dim_k, dim_v, records, control, stream);
}
