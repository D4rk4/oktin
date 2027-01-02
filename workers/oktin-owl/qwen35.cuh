// Qwen3.5-9B batch-one kernels. The worker validates these dimensions before
// uploading weights. Graph recording uses a separate stream. Eager execution,
// graph launches and prefix copies are ordered on stream 0.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace q35 {
using BF = __nv_bfloat16;
constexpr int H = 4096, K = 2048, QKV = 2 * K + H;
constexpr int D = 256, KV = 4 * D;
constexpr int V = 128, Heads = 32;

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float sum(float v) {
#pragma unroll
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}

// Exactly 256 threads per block.
template<bool Max = false> __device__ float reduce_block(float x) {
    __shared__ float part[8];
    const int t = threadIdx.x;
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    __syncthreads();
    if (!(t % 32)) part[t / 32] = x;
    __syncthreads();
    x = part[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
        x = Max ? fmaxf(x, part[i]) : x + part[i];
    return x;
}

struct Span {
    int pos, count, first, height, width;
};

__global__ void embed(const BF *table, const unsigned *ids, const float *image, float *x, Span s) {
    int row = blockIdx.x, idx = s.pos + row - s.first;
    bool visual = image && idx >= 0 && idx < s.height * s.width;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        x[row * H + i] = visual ? image[idx * H + i] : float(table[ids[row] * H + i]);
}

// Residual stream remains FP32. Qwen3.5 text RMSNorm has a unit offset.
__global__ void norm(float *x, const float *residual, const BF *weight, float *out) {
    int start = blockIdx.x * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float y = x[start + i];
        if (residual) x[start + i] = y = y + residual[start + i];
        ss += y * y;
    }
    float gain = rsqrtf(reduce_block(ss) / H + 1e-6f);
    for (int i = threadIdx.x; i < H; i += 256)
        out[start + i] = x[start + i] * gain * (1.f + float(weight[i]));
}

// One warp per head and token. Keep raw input and the preceding three
// samples immutable until every convolution window has been consumed.
__global__ void prepare_gdn(const float *raw, const BF *weight, const float *history,
                           float *prepared, bool reset) {
    const int t = blockIdx.x, head = blockIdx.y;
    float value[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int j = head * V + threadIdx.x + 32*i;
        const BF *w = weight + j*4;
        auto sample = [&](int row) {
            return row >= 0 ? raw[row*QKV+j] :
                   reset ? 0.f : history[(row+3)*QKV+j];
        };
        // Match SM86's original rolling convolution. With contraction enabled,
        // changing the rounded product in the first pair shifts some logits.
        float y = __fmul_rn(float(w[1]),sample(t-2));
        y = __fmaf_rn(float(w[0]),sample(t-3),y);
        y = __fmaf_rn(float(w[2]),sample(t-1),y);
        y = __fmaf_rn(float(w[3]),sample(t),y);
        value[i] = y * sigmoid(y);
        ss += value[i] * value[i];
    }
    float scale = 1.f;
    if (head < 2*K/V) {
        scale = rsqrtf(sum(ss) + 1e-6f);
        if (head < K/V) scale *= rsqrtf(float(V));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        prepared[t*QKV+head*V+threadIdx.x+32*i] = value[i] * scale;
}

__global__ void history_and_gates(const float *raw, float *history, float *a, float *b,
                                  const BF *log_a, const BF *bias, int n, bool reset) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    // Copy oldest first. For a one- or two-token suffix, earlier values
    // come from later history rows owned by this same thread.
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        int row = n + i - 3;
        history[i*QKV+j] = row >= 0 ? raw[row*QKV+j] :
                           reset ? 0.f : history[(row+3)*QKV+j];
    }
    for (int i = j; i < n*Heads; i += QKV) {
        float x = a[i] + float(bias[i % Heads]);
        float softplus = fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)));
        a[i] = expf(-expf(float(log_a[i % Heads])) * softplus);
        b[i] = sigmoid(b[i]);
    }
}

// As in Oktin's Qwen4 GDN, one warp retains four rows of FP32 state.
// Two value heads share a key head. Q and K are L2-normalized per head.
__global__ void recurrent(const float *qkv, const float *decay, const float *beta,
                          float *state, float *out, int n, bool reset) {
    const int lane = threadIdx.x, head = blockIdx.y;
    const int row = head * V + (blockIdx.x * 4 + threadIdx.y) * 4;
    const int key = head / 2 * V + lane;
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s[r][i] = reset ? 0.f : state[(row + r) * V + lane + 32*i];
    for (int t = 0; t < n; ++t) {
        const float *x = qkv + t * QKV;
        float q[4], k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = x[key + i*32];
            k[i] = x[K + key + i*32];
        }
        float g = decay[t * Heads + head], b = beta[t * Heads + head];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float pred = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[r][i] *= g;
                pred += s[r][i] * k[i];
            }
            float delta = b * (x[2 * K + row + r] - sum(pred)), y = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[r][i] += delta * k[i];
                y += s[r][i] * q[i];
            }
            y = sum(y);
            if (!lane) out[t * H + row + r] = y;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            state[(row + r) * V + lane + i*32] = s[r][i];
}

// The gated GDN norm, unlike the text RMSNorm, has no unit offset.
__global__ void gated_norm(float *x, const float *z, const BF *weight) {
    int start = blockIdx.x * V;
    float y[4], ss = 0.f;
#pragma unroll
    for (int i=0;i<4;++i) {
        y[i]=x[start+threadIdx.x+i*32];
        ss += sum(y[i]*y[i]);
    }
    float gain = rsqrtf(ss / V + 1e-6f);
#pragma unroll
    for (int i=0;i<4;++i) {
        int d = threadIdx.x+i*32, j = start+d;
        x[j] = y[i] * gain * float(weight[d]) * z[j] * sigmoid(z[j]);
    }
}

// Q is interleaved with its output gate per head. The first 64 dimensions
// form 32 NeoX pairs, interleaved T,H,W according to [11,11,10].
__global__ void qk(float *q, const float *k, const float *v, const BF *qn, const BF *kn,
                   BF *kc, BF *vc, Span s, const Span *live) {
    if (live) s = *live;
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, pos = s.pos + t;
    bool query = h < 16;
    int offset = query ? (t * 16 + h) * 2 * D : t * KV + (h - 16) * D;
    const float *src = (query ? q : k) + offset;
    const BF *weight = query ? qn : kn;
    float y = src[d];
    float scale = rsqrtf(reduce_block(y*y) / D + 1e-6f);
    __shared__ float normed[D];
    normed[d] = y = y * scale * (1.f + float(weight[d]));
    __syncthreads();
    if (d < 64) {
        int f = d % 32;
        int idx = pos - s.first, size = s.height * s.width;
        if (idx >= 0 && idx < size) {
            pos = s.first;
            if (f % 3 == 1) pos += idx / s.width;
            if (f % 3 == 2) pos += idx % s.width;
        } else if (idx >= size) {
            pos += max(s.height, s.width) - size;
        }
        float sn, cs;
        __sincosf(pos * powf(1e7f, -float(f) / 32.f), &sn, &cs);
        y = y * cs + (d < 32 ? -sn : sn) * normed[d ^ 32];
    }
    if (query) q[offset + d] = y;
    else {
        int i = (s.pos + t) * KV + (h - 16) * D + d;
        kc[i] = BF(y);
        vc[i] = BF(v[offset + d]);
    }
}

// One causal score row per CTA, never a quadratic workspace.
__global__ void attend(const float *q, const BF *kc, const BF *vc, float *out, Span s,
                       const Span *live) {
    if (live) s = *live;
    extern __shared__ float scores[];
    int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    int n = s.pos + t + 1, lane = d % 32;
    int row = (t * 16 + h) * D, col = (h / 4) * D;
    const float *query = q + 2 * row;
    float mx = -INFINITY;
    for (int j = d / 32; j < n; j += 8) {
        float dot = 0.f;
#pragma unroll
        for (int i = lane; i < D; i += 32)
            dot += query[i] * float(kc[j * KV + col + i]);
        dot = sum(dot) * (1.f/16.f);
        if (!lane) scores[j] = dot;
        mx = fmaxf(mx, dot);
    }
    mx = reduce_block<true>(mx);
    float denom = 0.f;
    for (int j = d; j < n; j += 256) {
        float e = expf(scores[j] - mx);
        scores[j] = e;
        denom += e;
    }
    denom = reduce_block(denom);
    float y = 0.f;
    for (int j = 0; j < n; ++j)
        y += scores[j] * float(vc[j * KV + col + d]);
    out[row + d] = (y / denom) * sigmoid(query[D + d]);
}

// Adjacent query heads share a KV head. One CTA reads each key and value
// once for the group, preserving the original per-head FP32 reduction order.
// The 32 KiB score budget allows four rows up to 2048 or two up to 4096.
template<int Group>
__global__ void attend_grouped(const float *q, const BF *kc, const BF *vc,
                               float *out, Span s, const Span *live, int stride) {
    if (live) s=*live;
    extern __shared__ float scores[];
    const int t=blockIdx.x, head=blockIdx.y*Group, d=threadIdx.x;
    const int n=s.pos+t+1, lane=d%32;
    const int row=(t*16+head)*D, col=(head/4)*D;
    const float *query=q+2*row;
    float mx[Group];
#pragma unroll
    for(int h=0;h<Group;++h) mx[h]=-INFINITY;
    for(int j=d/32;j<n;j+=8) {
        float dot[Group]={};
#pragma unroll
        for(int i=lane;i<D;i+=32) {
            const float key=float(kc[j*KV+col+i]);
#pragma unroll
            for(int h=0;h<Group;++h)
                dot[h]+=query[2*h*D+i]*key;
        }
#pragma unroll
        for(int h=0;h<Group;++h) {
            float value=sum(dot[h])*(1.f/16.f);
            if(!lane) scores[h*stride+j]=value;
            mx[h]=fmaxf(mx[h],value);
        }
    }
    float denom[Group]={};
#pragma unroll
    for(int h=0;h<Group;++h) {
        mx[h]=reduce_block<true>(mx[h]);
        for(int j=d;j<n;j+=256) {
            float value=expf(scores[h*stride+j]-mx[h]);
            scores[h*stride+j]=value;
            denom[h]+=value;
        }
        denom[h]=reduce_block(denom[h]);
    }
    float y[Group]={};
#pragma unroll 4
    for(int j=0;j<n;++j) {
        const float value=float(vc[j*KV+col+d]);
#pragma unroll
        for(int h=0;h<Group;++h)
            y[h]+=scores[h*stride+j]*value;
    }
#pragma unroll
    for(int h=0;h<Group;++h)
        out[row+h*D+d]=(y[h]/denom[h])*sigmoid(query[(2*h+1)*D+d]);
}

// Match the CPU greedy scan exactly, including ties and rejection of any NaN
// or infinity. Integer ordering also preserves subnormal values with fast math.
using Winner = unsigned long long;
__device__ Winner rank_logit(float value, unsigned index) {
    unsigned bits = __float_as_uint(value);
    const unsigned magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return ~Winner(0);
    if (!magnitude) bits = 0; // +0 and -0 tie
    const unsigned ordered = bits & 0x80000000u ? ~bits : (bits ^ 0x80000000u);
    return (Winner(ordered) << 32) | ~index;
}

template<bool Final>
__global__ void best_token(const float *scores, int n, Winner *work, unsigned *out) {
    __shared__ Winner warps[8];
    int tid = threadIdx.x, lane = tid % 32;
    Winner best = 0;
    if constexpr (Final) {
        best = work[tid];
    } else {
        for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x)
            best = max(best, rank_logit(scores[i], i));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
        best = max(best, __shfl_xor_sync(0xffffffff, best, d));
    if (!lane) warps[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = lane < 8 ? warps[lane] : 0;
#pragma unroll
        for (int d = 4; d; d >>= 1)
            best = max(best, __shfl_xor_sync(0xffffffff, best, d));
        if (!lane) {
            if constexpr (Final)
                *out = best == ~Winner(0) ? ~0u : ~unsigned(best);
            else
                work[blockIdx.x] = best;
        }
    }
}

extern "C" int owl35_argmax(const float *scores, int n, Winner *work, unsigned *token,
                            cudaStream_t stream = nullptr) {
    best_token<false><<<256,256,0,stream>>>(scores,n,work,token);
    best_token<true><<<1,256,0,stream>>>(scores,n,work,token);
    return int(cudaGetLastError());
}

extern "C" int owl35_copy(void *dst, const void *src, size_t bytes) {
    return int(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,0));
}

extern "C" int owl35_embed(const BF *table, const unsigned *ids, const float *image,
                           float *x, Span s, cudaStream_t stream) {
    embed<<<s.count,256,0,stream>>>(table, ids, image, x, s);
    return int(cudaGetLastError());
}
extern "C" int owl35_norm(float *x, const float *residual, const BF *w, float *out,
                          int n, cudaStream_t stream) {
    norm<<<n,256,0,stream>>>(x, residual, w, out);
    return int(cudaGetLastError());
}
extern "C" int owl35_gdn(float *qkv, const float *z, float *a, float *b,
                          const BF *conv_w, const BF *log_a, const BF *bias, const BF *norm_w,
                          float *history, float *state, float *out, float *prepared, Span s,
                          cudaStream_t stream = nullptr) {
    prepare_gdn<<<dim3(s.count,QKV/V),32,0,stream>>>(qkv,conv_w,history,prepared,s.pos==0);
    history_and_gates<<<QKV/256,256,0,stream>>>(qkv,history,a,b,log_a,bias,s.count,s.pos==0);
    recurrent<<<dim3(V/16,Heads),dim3(32,4),0,stream>>>(prepared, a, b, state, out, s.count, s.pos == 0);
    gated_norm<<<s.count*Heads,32,0,stream>>>(out,z,norm_w);
    return int(cudaGetLastError());
}
extern "C" int owl35_attention(float *q, const float *k, const float *v, const BF *qn,
                                const BF *kn, BF *kc, BF *vc, float *out, Span s,
                                const Span *live = nullptr, int capacity = 0,
                                cudaStream_t stream = nullptr) {
    const int limit = live ? capacity : s.pos + s.count;
    if (limit < s.pos + s.count) return int(cudaErrorInvalidValue);
    qk<<<dim3(s.count,20),256,0,stream>>>(q,k,v,qn,kn,kc,vc,s,live);
    if (s.count>=16 && limit<=2048)
        attend_grouped<4><<<dim3(s.count,4),256,4*limit*sizeof(float),stream>>>(
            q,kc,vc,out,s,live,limit);
    else if (s.count>=16 && limit<=4096)
        attend_grouped<2><<<dim3(s.count,8),256,2*limit*sizeof(float),stream>>>(
            q,kc,vc,out,s,live,limit);
    else
        attend<<<dim3(s.count,16),256,limit*sizeof(float),stream>>>(q,kc,vc,out,s,live);
    return int(cudaGetLastError());
}
} // namespace q35
