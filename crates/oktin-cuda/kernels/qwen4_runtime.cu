// Qwen4 35B-A3B BF16/NVFP4 primitives. The Rust owner validates shapes,
// schedules the layers and retains weights, per-slot KV and recurrent state.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>

extern "C" int oktin_qwen4_gemm(const void *, const void *, void *, int, int, int, void *);
extern "C" int oktin_qwen4_logits(const void *, const void *, float *, int, int, int, void *);
extern "C" int oktin_qwen4_gdn(const void *, const void *, const void *, float *, void *, int, int,
                               int, int, int, void *);
extern "C" int oktin_qwen4_index_topk(const void *, const void *, const int64_t *, void *,
                                      int64_t *, int, int, cudaStream_t, unsigned *);
extern "C" int oktin_qwen4_qsa_fused(const void *, const void *, const void *, const int64_t *,
                                     const uint8_t *, void *, int, int, cudaStream_t);
extern "C" int oktin_nvfp4_moe_decode(const void *, int, const float *, const int *, const float *,
                                      float *, float *, int, int, int, int, void *);
extern "C" int oktin_nvfp4_moe_prefill_bf16(const void *, int, const void *, const int *,
                                            const float *, float *, float *, int, int, int, int,
                                            void *);
extern "C" int oktin_nvfp4_has_prefill();

namespace {
using B = __nv_bfloat16;
constexpr int H = 2048, S = 8192, M = 4096, V = 248320;
struct DeltaState {
    float state[32 * 128 * 128];
    B history[3 * S];
};
struct State {
    DeltaState delta[30];
    B lexical[9 * S];
    int prev[2];
};
struct Batch {
    State *states[4];
    B *caches[4];
    int starts[4];
    int count, width, context;
};
struct Work {
    B x[M * S], norm[M * S], gate[M * S], mix[M * H], y[M * H];
    B tmp[M * 16384], aux[M * 16384];
    float scale[M * 4], decay[M * 32], beta[M * 32];
    int ids[M], routes[M * 8];
    float probs[M * 8], input[M * H], routed[M * H];
    union {
        float experts[M * 8 * (512 + 2048)];
        uint2 candidates[M * 8 * 512];
    } scratch;
    int64_t complete[M], chosen[M * 512], rows[M * 2051];
    uint8_t valid[M * 2051];
    unsigned spill[128 * 8 * 4112];
    float logits[4 * V];
};
#define TRY(call)                                                                                  \
    do {                                                                                           \
        int rc = (call);                                                                           \
        if (rc)                                                                                    \
            return rc;                                                                             \
    } while (0)
#define W(i) static_cast<const B *>(w[i])
__device__ inline float f(B x) { return __bfloat162float(x); }
__device__ inline B bf(float x) { return __float2bfloat16_rn(x); }
__device__ inline float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float sum(float v) {
    __shared__ float scratch[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    if (!lane)
        scratch[warp] = v;
    __syncthreads();
    v = lane < blockDim.x / 32 ? scratch[lane] : 0.f;
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    __syncthreads();
    return v;
}
int mm(cublasHandle_t h, const B *x, const B *w, B *y, int n, int k, int r) {
    if (n <= 8 && ((k == S && r == 256) || ((k == H || k == 4096) && r >= 2048 && r % 16 == 0))) {
        int rc = oktin_qwen4_gemm(x, w, y, n, r, k, nullptr);
        if (rc != cudaErrorNotSupported)
            return rc;
    }
    const float a = 1, b = 0;
    auto status =
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, r, n, k, &a, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k,
                     &b, y, CUDA_R_16BF, r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + int(status);
}
__global__ void embed(Work *a, const B *table) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->x[i] = table[size_t(a->ids[i / S]) * H + i % H];
}
__global__ void normalize(const B *x, const B *gain, B *dst, int stride) {
    int row = blockIdx.x / 4, ch = blockIdx.x % 4;
    int j = threadIdx.x;
    float v[8], ss = 0;
    for (int i = 0; i < 8; i++) {
        v[i] = f(x[row * stride + ch * H + j + 256 * i]);
        ss += v[i] * v[i];
    }
    float inv = rsqrtf(sum(ss) / H + 1.e-6f);
    for (int i = 0; i < 8; i++) {
        int col = ch * H + j + i * 256;
        dst[row * S + col] = bf(v[i] * inv * (1 + f(gain[col])));
    }
}
__global__ void hc_act(Work *a, bool inject) {
    int row = blockIdx.x, i = threadIdx.x;
    float x = f(a->tmp[row * 256 + i]) * 0.25f;
    a->tmp[row * 256 + i] = bf(x * sig(x));
    if (inject && i < 4)
        a->scale[row * 4 + i] = 2.f * sig(f(a->aux[row * 4 + i]) * 0.25f);
}
__global__ void hc_mix(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int base = i / H * S + i % H;
    float v = 0;
    for (int c = 0; c < 4; c++) {
        int j = base + c * H;
        v += f(a->norm[j]) * sig(f(a->gate[j]));
    }
    a->mix[i] = bf(v * 0.25f);
}
__global__ void add(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->x[i] = bf(f(a->x[i]) + a->scale[i / H] * f(a->y[i / S * H + i % H]));
}
__global__ void last_rows(Work *a, int width) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->aux[i] = a->x[(i / S * width + width - 1) * S + i % S];
}
// History updates are separate from convolution so parallel rows cannot
// observe a partially updated boundary. A short tail can be just one row.
template <int D> __global__ void conv(const B *x, const B *hist, const B *weight, B *out) {
    int row = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float v = 0;
    for (int i = 0; i < 4; i++) {
        int t = row + (i - 3) * D;
        float z = t < 0 ? f(hist[(3 * D + t) * S + c]) : f(x[t * S + c]);
        v += z * f(weight[c * 4 + i]);
    }
    out[row * S + c] = bf(v * sig(v));
}
template <int D> __global__ void commit(const B *x, B *hist, int n) {
    int c = blockIdx.x * 256 + threadIdx.x;
    for (int i = 0; i < 3 * D; i++) {
        int t = i + n - 3 * D;
        hist[i * S + c] = t < 0 ? hist[(t + 3 * D) * S + c] : x[t * S + c];
    }
}
__global__ void gdn_gates(Work *a, const B *rate, const B *bias, int n) {
    int i = blockIdx.x * 32 + threadIdx.x;
    float v = f(a->tmp[n * S + i]) + f(bias[i % 32]);
    a->decay[i] = expf(-expf(f(rate[i % 32])) * (v > 20.f ? v : log1pf(expf(v))));
    a->beta[i] = sig(f(a->tmp[n * (S + 32) + i]));
}
__global__ void gdn_gate(Work *a, const B *gain) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float x = f(a->aux[i]);
    float inv = rsqrtf(sum(x * x) / 128 + 1.e-6f);
    a->tmp[i] = bf(x * inv * f(gain[threadIdx.x]) * sig(f(a->gate[i])));
}
__global__ void route(Work *a) {
    int row = blockIdx.x, lane = threadIdx.x;
    __shared__ float values[256];
    __shared__ int ids[256];
    float v = f(a->tmp[row * 256 + lane]);
    for (int k = 0; k < 8; k++) {
        values[lane] = v;
        ids[lane] = lane;
        __syncthreads();
        for (int p = 128; p; p /= 2) {
            if (lane < p && (values[lane + p] > values[lane] ||
                             (values[lane + p] == values[lane] && ids[lane + p] < ids[lane]))) {
                values[lane] = values[lane + p];
                ids[lane] = ids[lane + p];
            }
            __syncthreads();
        }
        if (!lane) {
            a->routes[row * 8 + k] = ids[0];
            a->probs[row * 8 + k] = values[0];
        }
        if (lane == ids[0])
            v = -CUDART_INF_F;
        __syncthreads();
    }
    if (!lane) {
        float mass = 0, *p = a->probs + row * 8, peak = p[0];
        for (int k = 0; k < 8; k++) {
            p[k] = expf(p[k] - peak);
            mass += p[k];
        }
        for (int k = 0; k < 8; k++)
            p[k] /= mass;
    }
}
__global__ void swiglu(Work *a, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float x = f(a->tmp[i]);
    a->tmp[i] = bf(x * sig(x) * f(a->tmp[n * 512 + i]));
}
__global__ void widen(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->input[i] = f(a->mix[i]);
}
__global__ void shared_add(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    B g = bf(sig(f(a->gate[i / H])));
    a->y[i] = bf(f(bf(a->routed[i])) + f(bf(f(g) * f(a->y[i]))));
}
} // namespace

extern "C" size_t oq_work_size() { return sizeof(Work); }
extern "C" size_t oq_state_size() { return sizeof(State); }
extern "C" int oq_begin(Work *a, const int *ids, const B *table, int n) {
    TRY(cudaMemcpy(a->ids, ids, n * sizeof(int), cudaMemcpyHostToDevice));
    embed<<<n * S / 256, 256>>>(a, table);
    return cudaGetLastError();
}
extern "C" int oq_mix(Work *a, cublasHandle_t h, const void *const *w, int n, int width) {
    const B *x = a->x;
    if (width) {
        last_rows<<<n * S / 256, 256>>>(a, width);
        x = a->aux;
    }
    normalize<<<n * 4, 256>>>(x, W(0), a->norm, S);
    TRY(mm(h, a->norm, W(1), a->tmp, n, S, 256));
    if (!width)
        TRY(mm(h, a->norm, W(3), a->aux, n, S, 4));
    hc_act<<<n, 256>>>(a, !width);
    TRY(mm(h, a->tmp, W(2), a->gate, n, 256, S));
    hc_mix<<<n * H / 256, 256>>>(a);
    return cudaGetLastError();
}
extern "C" int oq_delta(Work *a, cublasHandle_t h, const void *const *w, const Batch *b,
                        int layer) {
    int t = b->width, n = t * b->count;
    TRY(mm(h, a->mix, W(0), a->tmp, n, H, S));
    TRY(mm(h, a->mix, W(1), a->gate, n, H, 4096));
    TRY(mm(h, a->mix, W(2), a->tmp + n * S, n, H, 32));
    TRY(mm(h, a->mix, W(3), a->tmp + n * (S + 32), n, H, 32));
    gdn_gates<<<n, 32>>>(a, W(4), W(5), n);
    for (int i = 0; i < b->count; i++) {
        auto &st = b->states[i]->delta[layer];
        B *x = a->tmp + i * t * S;
        B *qkv = a->norm + i * t * S;
        conv<1><<<dim3(S / 256, t), 256>>>(x, st.history, W(6), qkv);
        commit<1><<<S / 256, 256>>>(x, st.history, t);
        TRY(oktin_qwen4_gdn(qkv, a->decay + i * t * 32, a->beta + i * t * 32, st.state,
                            a->aux + i * t * 4096, t, 16, 32, 128, 128, nullptr));
    }
    gdn_gate<<<n * 32, 128>>>(a, W(7));
    TRY(mm(h, a->tmp, W(8), a->y, n, 4096, H));
    add<<<n * S / 256, 256>>>(a);
    return cudaGetLastError();
}
extern "C" int oq_moe(Work *a, cublasHandle_t h, const void *const *w, int n) {
    TRY(mm(h, a->mix, W(0), a->tmp, n, H, 256));
    TRY(mm(h, a->mix, W(1), a->gate, n, H, 1));
    route<<<n, 256>>>(a);
    if (n >= 512 && oktin_nvfp4_has_prefill()) {
        TRY(oktin_nvfp4_moe_prefill_bf16(w[5], 256, a->mix, a->routes, a->probs, a->scratch.experts,
                                         a->routed, n, 8, H, 512, nullptr));
    } else {
        widen<<<n * H / 256, 256>>>(a);
        TRY(oktin_nvfp4_moe_decode(w[5], 256, a->input, a->routes, a->probs, a->scratch.experts,
                                   a->routed, n, 8, H, 512, nullptr));
    }
    TRY(mm(h, a->mix, W(2), a->tmp, n, H, 512));
    TRY(mm(h, a->mix, W(3), a->tmp + n * 512, n, H, 512));
    swiglu<<<n * 2, 256>>>(a, n);
    TRY(mm(h, a->tmp, W(4), a->y, n, 512, H));
    shared_add<<<n * H / 256, 256>>>(a);
    add<<<n * S / 256, 256>>>(a);
    return cudaGetLastError();
}
extern "C" int oq_head(Work *a, cublasHandle_t h, const B *head, int n, float *dst) {
    TRY(oktin_qwen4_logits(a->mix, head, a->logits, n, V, H, nullptr));
    return cudaMemcpy(dst, a->logits, size_t(n) * V * sizeof(float), cudaMemcpyDeviceToHost);
}

namespace {
__device__ float e4m3(uint8_t byte) {
    int u = byte & 127;
    float v = u < 8 ? u / 512.f : __uint_as_float((120u << 23) + (u << 20));
    return byte & 128 ? -v : v;
}
__global__ void lexical(Work *a, State *st, const int64_t *mult, const int64_t *sizes,
                        const int64_t *offsets, const uint8_t *const *table, const float *scale,
                        int begin, int pos) {
    int t = blockIdx.x, head = blockIdx.y;
    const int *ids = a->ids + begin;
    uint64_t hash = uint64_t(mult[0]) * ids[t];
    bool visible = true;
    for (int k = 1; k <= 1 + head / 8; k++) {
        int id = t >= k ? ids[t - k] : (pos + t >= k ? st->prev[2 + t - k] : 248044);
        visible = visible && id != 248044;
        hash ^= uint64_t(mult[k]) * (visible ? id : 248044);
    }
    int64_t idx = int64_t(hash) % sizes[head];
    if (idx < 0)
        idx += sizes[head];
    idx += offsets[head];
    constexpr int shard = 1250028;
    uint8_t data = table[idx / shard][(idx % shard) * 128 + threadIdx.x];
    a->mix[(begin + t) * H + head * 128 + threadIdx.x] = bf(e4m3(data) * scale[0]);
}
__global__ void previous(Work *a, State *st, int start, int pos, int n) {
    st->prev[0] = n > 1 ? a->ids[start + n - 2] : (pos ? st->prev[1] : 248044);
    st->prev[1] = a->ids[start + n - 1];
}
__global__ void lexical_gate(Work *a, int n) {
    int off = blockIdx.x * H + threadIdx.x;
    float dot = 0;
    for (int i = 0; i < 8; i++) {
        int j = off + 256 * i;
        dot += f(bf(f(a->norm[j]) * f(a->gate[j])));
    }
    dot = f(bf(sum(dot) * rsqrtf(float(H))));
    float gate = f(bf(sig(copysignf(sqrtf(fmaxf(fabsf(dot), 1.e-6f)), dot))));
    for (int i = 0; i < 8; i++) {
        int j = off + i * 256;
        a->aux[j] = bf(gate * f(a->tmp[n * S + blockIdx.x / 4 * H + j % H]));
    }
}
__global__ void lexical_add(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a->x[i] = bf(f(a->x[i]) + f(bf(f(a->aux[i]) + f(a->gate[i]))));
}
__device__ inline float norm_inv(float v) { return rsqrtf(sum(v * v) / blockDim.x + 1.e-6f); }
__device__ inline B rotate(float v, float peer, int col, int pos) {
    if (col >= 64)
        return bf(v);
    float phase = float(pos) * powf(1.e7f, -float(col % 32) / 32.f);
    float c = f(bf(cosf(phase))), s = f(bf(sinf(phase)));
    return bf(v * c + (col < 32 ? -s : s) * peer);
}
// First 64 features use split-half rotary embedding. The query gate
// occupies the second half of each 512-column query projection.
__global__ void attention_rows(Work *a, B *keys, B *values, B *raw, const B *qgain, const B *kgain,
                               int start, int pos, int n) {
    int r = blockIdx.x + start, head = blockIdx.y, j = threadIdx.x;
    bool query = head < 16;
    int offset = query ? r * S + head * 512 : n * S + r * 512 + (head - 16) * 256;
    float x = f(a->tmp[offset + j]);
    float inv = norm_inv(x);
    B value = bf(x * inv * (1 + f((query ? qgain : kgain)[j])));
    __shared__ B norms[256];
    norms[j] = value;
    __syncthreads();
    int p = pos + blockIdx.x;
    B y = rotate(f(value), f(norms[j ^ 32]), j, p);
    if (query) {
        a->norm[r * 4096 + head * 256 + j] = y;
    } else {
        int d = (head - 16) * 256 + j;
        keys[p * 512 + d] = y;
        values[p * 512 + d] = a->tmp[n * (S + 512) + r * 512 + d];
        if (d < 128)
            raw[p * 128 + d] = a->tmp[n * (S + 1024) + r * 640 + 512 + d];
    }
}
__global__ void index_rows(Work *a, B *raw, B *pool, const B *qgain, const B *kgain, int start,
                           int pos, int n) {
    int r = blockIdx.x + start, j = threadIdx.x, p = pos + blockIdx.x, head = blockIdx.y;
    bool key = head == 4;
    if (key && (p % 4) != 3)
        return;
    float x = 0;
    if (key) {
        for (int i = 0; i < 4; i++)
            x += f(raw[(p - 3 + i) * 128 + j]);
        x = f(bf(x * 0.25f));
    } else
        x = f(a->tmp[n * (S + 1024) + r * 640 + head * 128 + j]);
    __shared__ B norms[128];
    B v = bf(x * norm_inv(x) * (1.f + f((key ? kgain : qgain)[j])));
    norms[j] = v;
    __syncthreads();
    B y = rotate(f(v), f(norms[j ^ 32]), j, key ? p - 3 : p);
    if (key)
        pool[(p / 4) * 128 + j] = y;
    else
        a->aux[r * 512 + head * 128 + j] = y;
    if (!head && !j)
        a->complete[r] = (p + 1) / 4;
}
__global__ void expand_index(Work *a, int start, int pos, bool sparse) {
    int t = blockIdx.x, r = start + t, done = (pos + t + 1) / 4;
    for (int i = threadIdx.x; i < 2051; i += blockDim.x) {
        int group = i / 4;
        if (sparse && i < 2048)
            group = int(a->chosen[r * 512 + group]);
        int src = i < 2048 ? 4 * group + i % 4 : 4 * done + i - 2048;
        bool ok = i < 2048 ? (group >= 0 && group < done) : src <= pos + t;
        a->rows[r * 2051 + i] = ok ? src : 0;
        a->valid[r * 2051 + i] = ok;
    }
}
__global__ void apply_gate(Work *a) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float g = sig(f(a->tmp[blockIdx.x * 512 + 256 + threadIdx.x]));
    a->gate[i] = bf(f(a->gate[i]) * f(bf(g)));
}
} // namespace

extern "C" int oq_lexical(Work *a, cublasHandle_t h, const void *const *w, const Batch *b) {
    int t = b->width, n = t * b->count;
    for (int i = 0; i < b->count; i++) {
        lexical<<<dim3(t, 16), 128>>>(
            a, b->states[i], static_cast<const int64_t *>(w[0]), static_cast<const int64_t *>(w[1]),
            static_cast<const int64_t *>(w[2]), static_cast<const uint8_t *const *>(w[3]),
            static_cast<const float *>(w[4]), i * t, b->starts[i]);
        previous<<<1, 1>>>(a, b->states[i], i * t, b->starts[i], t);
    }
    TRY(mm(h, a->mix, W(5), a->tmp, n, H, S));
    TRY(mm(h, a->mix, W(6), a->tmp + n * S, n, H, H));
    // Keep K and V in separate contiguous matrices.
    normalize<<<n * 4, 256>>>(a->tmp, W(7), a->norm, S);
    normalize<<<n * 4, 256>>>(a->x, W(8), a->gate, S);
    lexical_gate<<<n * 4, 256>>>(a, n);
    normalize<<<n * 4, 256>>>(a->aux, W(9), a->norm, S);
    for (int i = 0; i < b->count; i++) {
        B *x = a->norm + i * t * S;
        B *hist = b->states[i]->lexical;
        conv<3><<<dim3(S / 256, t), 256>>>(x, hist, W(10), a->gate + i * t * S);
        commit<3><<<S / 256, 256>>>(x, hist, t);
    }
    lexical_add<<<n * S / 256, 256>>>(a);
    return cudaGetLastError();
}
extern "C" int oq_attention(Work *a, cublasHandle_t h, const void *const *w, const Batch *b,
                            int layer) {
    int t = b->width, n = t * b->count, c = b->context;
    TRY(mm(h, a->mix, W(0), a->tmp, n, H, S));
    TRY(mm(h, a->mix, W(1), a->tmp + n * S, n, H, 512));
    TRY(mm(h, a->mix, W(2), a->tmp + n * (S + 512), n, H, 512));
    TRY(mm(h, a->mix, W(3), a->tmp + n * (S + 1024), n, H, 640));
    for (int i = 0; i < b->count; i++) {
        int pos = b->starts[i], r = i * t;
        B *k = b->caches[i] + size_t(layer) * c * 1184;
        B *v = k + c * 512;
        B *raw = v + c * 512;
        B *pool = raw + c * 128;
        attention_rows<<<dim3(t, 18), 256>>>(a, k, v, raw, W(4), W(5), r, pos, n);
        index_rows<<<dim3(t, 5), 128>>>(a, raw, pool, W(6), W(7), r, pos, n);
        bool sparse = pos + t > 2048;
        if (sparse)
            TRY(oktin_qwen4_index_topk(a->aux + r * 512, pool, a->complete + r,
                                       a->scratch.candidates, a->chosen + r * 512, t, (pos + t) / 4,
                                       nullptr, a->spill));
        expand_index<<<t, 256>>>(a, r, pos, sparse);
        TRY(oktin_qwen4_qsa_fused(a->norm + r * 4096, k, v, a->rows + r * 2051, a->valid + r * 2051,
                                  a->gate + r * 4096, t, c, nullptr));
    }
    apply_gate<<<n * 16, 256>>>(a);
    TRY(mm(h, a->gate, W(8), a->y, n, 4096, H));
    add<<<n * S / 256, 256>>>(a);
    return cudaGetLastError();
}
