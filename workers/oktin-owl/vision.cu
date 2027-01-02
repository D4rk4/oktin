#include "flash.cuh"
#include "resize.cuh"
#include "tiled.cuh"
#include <new>
#include <type_traits>
#include <vector>
// Qwen3-VL-8B single-frame vision tower, SM86. All matrices row major.
// Packed rows follow spatial_merge_size=2, with padding only at the end.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
using B = __nv_bfloat16;
using namespace nvcuda;
namespace {
constexpr int H = 16, P = 1536;
constexpr int T = 256;

__device__ float reduce(float v, bool mx = false) {
    __shared__ float sm[8];
    int i = threadIdx.x, lane = i % 32;
    for (int j = 16; j; j >>= 1) {
        float r = __shfl_xor_sync(0xffffffff, v, j);
        v = mx ? fmaxf(v, r) : v + r;
    }
    __syncthreads();
    if (lane == 0)
        sm[i / 32] = v;
    __syncthreads();
    float result = sm[0];
    for (int j = 1; j < 8; ++j)
        result = mx ? fmaxf(result, sm[j]) : result + sm[j];
    return result;
}

// One warp computes 32x32, accumulating BF16 products in FP32.
template <class Layout>
__global__ void mm(const B *a, const B *b, B *y, int m, int n, int k, const B *bias, int activation,
                   const B *skip) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.y * 64 + 32 * (warp / 2), c = blockIdx.x * 64 + 32 * (warp % 2);
    if (r >= m || c >= n)
        return;
    constexpr bool tr = std::is_same<Layout, wmma::col_major>::value;
    __shared__ float store[4][256];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> z[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(z[i][j], 0.f);
    for (int p = 0; p < k; p += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, B, wmma::row_major> x[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, B, Layout> w[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = min(r + 16 * i, m - 16), col = min(c + 16 * i, n - 16);
            wmma::load_matrix_sync(x[i], a + row * k + p, k);
            wmma::load_matrix_sync(w[i], b + (tr ? col * k + p : p * n + col), tr ? k : n);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                wmma::mma_sync(z[i][j], x[i], w[j], z[i][j]);
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            if (r + i * 16 >= m || c + j * 16 >= n)
                continue;
            wmma::store_matrix_sync(store[warp], z[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int t = lane; t < 256; t += 32) {
                int col = c + j * 16 + t % 16, off = (r + i * 16 + t / 16) * n + col;
                float v = store[warp][t] + (bias ? float(bias[col]) : 0.f);
                if (activation == 1)
                    v *= 0.5f * (1.f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));
                if (activation == 2)
                    v *= 0.5f * (1.f + erff(0.70710678f * v));
                if (skip)
                    v += float(skip[off]);
                y[off] = B(v);
            }
            __syncwarp();
        }
}

void linear(cudaStream_t stream, const B *x, const B *w, B *y, int m, int n, int k,
            const B *b = nullptr, int act = 0, const B *skip = nullptr) {
    if (m >= 128 && n >= 128 && k >= 128) {
        tiled::launch(x, w, y, m, n, k, b, act, skip, stream);
        return;
    }
    mm<wmma::col_major>
        <<<dim3((n + 63) / 64, (m + 63) / 64), 128, 0, stream>>>(x, w, y, m, n, k, b, act, skip);
}

__global__ void normalize(const B *x, B *y, const B *w, const B *b, int d) {
    int row = blockIdx.x * d;
    float sum = 0;
    for (int i = threadIdx.x; i < d; i += T)
        sum += float(x[row + i]);
    float mean = reduce(sum) / d;
    sum = 0;
    for (int i = threadIdx.x; i < d; i += T) {
        float v = float(x[row + i]) - mean;
        sum += v * v;
    }
    float scale = rsqrtf(reduce(sum) / d + 1.e-6f);
    for (int i = threadIdx.x; i < d; i += T)
        y[row + i] = B((float(x[row + i]) - mean) * scale * float(w[i]) + float(b[i]));
}

__device__ int2 location(int i, int w) {
    return make_int2(2 * ((i / 4) % w) + i % 2, 2 * ((i / 4) / w) + (i / 2) % 2);
}
// Replicate a single frame across temporal patch planes directly on device.
__global__ void pixels(const unsigned char *src, B *y, int width) {
    const int p = blockIdx.x;
    const int2 loc = location(p, width);
    const int pixel =
        (16 * loc.y + threadIdx.x / 16) * (width * 32) + 16 * loc.x + threadIdx.x % 16;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        const B value = B(float(src[pixel * 3 + c]) * (2.f / 255.f) - 1.f);
        const int offset = p * P + 512 * c + threadIdx.x;
        y[offset] = value;
        y[offset + 256] = value;
    }
}
template <int D> __global__ void position(B *x, const B *table, int h, int w) {
    int i = blockIdx.x;
    int2 loc = location(i, w);
    float px = loc.x * 47.f / (2 * w - 1), py = loc.y * 47.f / (2 * h - 1);
    int l = int(px), t = int(py), r = min(l + 1, 47), b = min(t + 1, 47);
    px -= l;
    py -= t;
    for (int j = threadIdx.x; j < D; j += T) {
        float top =
            (1 - px) * float(table[(t * 48 + l) * D + j]) + px * float(table[(t * 48 + r) * D + j]);
        float bot =
            (1 - px) * float(table[(b * 48 + l) * D + j]) + px * float(table[(b * 48 + r) * D + j]);
        x[i * D + j] = B(float(x[i * D + j]) + (1 - py) * top + py * bot);
    }
}
template <int HD, int Stride> __global__ void split(const B *x, B *packed, int n, int width) {
    const int i = blockIdx.x, h = blockIdx.y;
    constexpr int half_dim = HD / 2;
    const int d = threadIdx.x % half_dim, plane = threadIdx.x / half_dim;
    const B *src = x + ((i * 3 + plane) * H + h) * HD;
    B *dst = packed + ((plane * H + h) * n + i) * Stride;
    if constexpr (Stride > HD) {
        if (d < Stride - HD)
            dst[d + HD] = B(0.f);
    }
    const float a = src[d], b = src[d + half_dim];
    if (plane != 2) {
        const int2 xy = location(i, width);
        constexpr int axis = HD / 4;
        const float angle = (d < axis ? xy.y : xy.x) * powf(10000.f, -float(d % axis) / axis);
        float s, c;
        __sincosf(angle, &s, &c);
        dst[d] = B(a * c - b * s);
        dst[d + half_dim] = B(b * c + a * s);
    } else {
        dst[d] = B(a);
        dst[d + half_dim] = B(b);
    }
}

__global__ void softmax(B *s, int n, int actual, float scale) {
    s += blockIdx.x * n;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < actual; i += T)
        mx = fmaxf(mx, float(s[i]));
    mx = reduce(mx, true);
    float sum = 0;
    for (int i = threadIdx.x; i < actual; i += T)
        sum += __expf((float(s[i]) - mx) * scale);
    float inv = 1.f / reduce(sum);
    for (int i = threadIdx.x; i < n; i += T)
        s[i] = B(i < actual ? __expf((float(s[i]) - mx) * scale) * inv : 0.f);
}

template <int HD, int W> __global__ void combine(const B *src, B *dst, int h) {
    int i = blockIdx.x;
    if (threadIdx.x < HD)
        dst[(i * H + h) * HD + threadIdx.x] = src[i * W + threadIdx.x];
}
__global__ void expand(const B *x, float *y, int count) {
    int i = blockIdx.x * T + threadIdx.x;
    if (i < count)
        y[i] = float(x[i]);
}
} // namespace

struct VisionConfig {
    int width, ff, depth, projection, taps[3], flash_from;
};

struct Workspace {
    int x, t, u, packed, extra;
    Workspace(const VisionConfig &cfg, int n) {
        const int d = cfg.width;
        const int stride = ((d / H + 15) / 16) * 16;
        x = n * d;
        t = n * max(d, cfg.projection / 4);
        u = n * max(3 * d, cfg.ff);
        packed = 3 * n * (cfg.flash_from == 0 ? d : H * stride);
        extra = cfg.flash_from == 0 ? 0 : n * (n + stride);
    }
    size_t bytes() const { return sizeof(B) * (x + t + u + packed + extra); }
};

extern "C" size_t owl_workspace(const VisionConfig *cfg, int gh, int gw) {
    return Workspace(*cfg, (4 * gh * gw + 63) / 64 * 64).bytes();
}

template <int HD>
int run_vision(const B *const *weights, const unsigned char *input, int gh, int gw, B *scratch,
               float *planes, const VisionConfig &cfg, cudaStream_t stream) {
    constexpr int D = H * HD;
    constexpr int W = (HD + 15) / 16 * 16;
    const int F = cfg.ff, L = cfg.projection;
    const int actual = 4 * gh * gw, n = (actual + 63) / 64 * 64;
    const Workspace ws(cfg, n);
    B *x = scratch;
    B *t = x + ws.x;
    B *u = t + ws.t;
    B *packed = u + ws.u;
    cudaError_t err = cudaMemsetAsync(u + actual * P, 0, (n - actual) * P * sizeof(B), stream);
    if (err != cudaSuccess)
        return int(err);
    pixels<<<actual, T, 0, stream>>>(input, u, gw);
    linear(stream, u, weights[0], x, n, D, P, weights[1]);
    position<D><<<actual, T, 0, stream>>>(x, weights[2], gh, gw);
    auto merge = [&](int plane) {
        const B *const *w = weights + 3 + cfg.depth * 12 + plane * 6;
        int d = plane ? 4 * D : D;
        normalize<<<n * D / d, T, 0, stream>>>(x, t, w[0], w[1], d);
        linear(stream, t, w[2], u, n / 4, 4 * D, 4 * D, w[3], 2);
        linear(stream, u, w[4], t, n / 4, L, 4 * D, w[5]);
        int size = gh * gw * L;
        expand<<<(size + T - 1) / T, T, 0, stream>>>(t, planes + plane * size, size);
    };
    for (int layer = 0; layer < cfg.depth; ++layer) {
        const B *const *w = weights + 3 + 12 * layer;
        normalize<<<n, T, 0, stream>>>(x, t, w[0], w[1], D);
        linear(stream, t, w[2], u, n, 3 * D, D, w[3]);
        if (layer >= cfg.flash_from) {
            split<HD, HD><<<dim3(actual, H), 3 * HD / 2, 0, stream>>>(u, packed, actual, gw);
            qwen_vl::launch<HD>(packed, t, actual, H, stream);
        } else {
            // Reference attention for validation and staged rollouts.
            B *scores = packed + ws.packed;
            B *context = scores + n * n;
            split<HD, W><<<dim3(n, H), 3 * HD / 2, 0, stream>>>(u, packed, n, gw);
            for (int h = 0; h < H; ++h) {
                B *q = packed + h * n * W;
                linear(stream, q, q + H * n * W, scores, n, n, W);
                softmax<<<n, T, 0, stream>>>(scores, n, actual, 1.f / sqrtf(float(HD)));
                mm<wmma::row_major><<<dim3((W + 63) / 64, n / 64), 128, 0, stream>>>(
                    scores, q + 2 * H * n * W, context, n, W, n, nullptr, 0, nullptr);
                combine<HD, W><<<n, 96, 0, stream>>>(context, t, h);
            }
        }
        linear(stream, t, w[4], x, n, D, D, w[5], 0, x);
        normalize<<<n, T, 0, stream>>>(x, t, w[6], w[7], D);
        linear(stream, t, w[8], u, n, F, D, w[9], 1);
        linear(stream, u, w[10], x, n, D, F, w[11], 0, x);
        for (int i = 0; i < 3; i++)
            if (layer == cfg.taps[i])
                merge(i + 1);
        err = cudaGetLastError();
        if (err != cudaSuccess)
            return int(err);
    }
    merge(0);
    return int(cudaGetLastError());
}

// The caller owns all buffers until the final synchronization.
static int enqueue(cudaStream_t stream, const B *const *weights, const unsigned char *input, int gh,
                   int gw, B *scratch, float *planes, const VisionConfig *cfg) {
    switch (cfg->width) {
    case 1024:
        return run_vision<64>(weights, input, gh, gw, scratch, planes, *cfg, stream);
    case 1152:
        return run_vision<72>(weights, input, gh, gw, scratch, planes, *cfg, stream);
    default:
        return int(cudaErrorInvalidValue);
    }
}

// Compatibility entry point used by the numerical reference tests.
extern "C" int owl_vision(const B *const *weights, const unsigned char *input, int gh, int gw,
                          B *scratch, float *planes, const VisionConfig *cfg) {
    int rc = enqueue(nullptr, weights, input, gh, gw, scratch, planes, cfg);
    return rc ? rc : int(cudaStreamSynchronize(nullptr));
}

namespace {
struct GraphSlot {
    int gh = 0, gw = 0;
    cudaGraphExec_t exec = nullptr;
};

// This owner binds the graph to one model and stable device addresses. Raw
// image dimensions affect only the two resize launches outside capture.
struct VisionSession {
    cudaStream_t stream = nullptr;
    unsigned char *raw = nullptr;
    B *work = nullptr;
    float *planes = nullptr;
    size_t work_bytes = 0;
    VisionConfig cfg;
    std::vector<const B *> weights;
    GraphSlot slots[6];
    int cursor = 0;
    ~VisionSession() {
        if (stream)
            cudaStreamSynchronize(stream);
        for (auto &slot : slots)
            if (slot.exec)
                cudaGraphExecDestroy(slot.exec);
        if (raw)
            cudaFree(raw);
        if (work)
            cudaFree(work);
        if (stream)
            cudaStreamDestroy(stream);
    }

    int capture(GraphSlot &slot, int gh, int gw) {
        auto err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess)
            return int(err);
        int rc = enqueue(stream, weights.data(), reinterpret_cast<const unsigned char *>(work), gh,
                         gw, work, planes, &cfg);
        cudaGraph_t graph = nullptr;
        err = cudaStreamEndCapture(stream, &graph);
        if (rc || err != cudaSuccess) {
            if (graph)
                cudaGraphDestroy(graph);
            return rc ? rc : int(err);
        }
        cudaGraphExec_t exec = nullptr;
        err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (err != cudaSuccess)
            return int(err);
        if (slot.exec)
            cudaGraphExecDestroy(slot.exec);
        slot = {gh, gw, exec};
        return 0;
    }
};
} // namespace

constexpr int max_image_tokens = 2304;
constexpr size_t max_rgb_bytes = 3u * 16777216;
extern "C" int owl_create(VisionSession **out, const B *const *weights, const VisionConfig *cfg,
                          float *planes) {
    auto session = new (std::nothrow) VisionSession;
    if (!session)
        return int(cudaErrorMemoryAllocation);
    session->cfg = *cfg;
    session->planes = planes;
    try {
        // Qwen3.5 has only the final merger. Never read a missing DeepStack pointer.
        const int mergers = cfg->taps[0] < 0 ? 1 : 4;
        session->weights.assign(weights, weights + 3 + cfg->depth * 12 + 6 * mergers);
    } catch (...) {
        delete session;
        return int(cudaErrorMemoryAllocation);
    }
    session->work_bytes = owl_workspace(cfg, 1, max_image_tokens);
    cudaError_t err = cudaStreamCreateWithFlags(&session->stream, cudaStreamNonBlocking);
    if (err == cudaSuccess)
        err = cudaMalloc(&session->work, session->work_bytes);
    if (err == cudaSuccess)
        err = cudaMalloc(&session->raw, max_rgb_bytes);
    if (err != cudaSuccess) {
        delete session;
        return int(err);
    }
    *out = session;
    return 0;
}
extern "C" void owl_destroy(VisionSession *session) { delete session; }

extern "C" int owl_render(VisionSession *s, const unsigned char *pixels, int w, int h, int gh,
                          int gw, int *hit) {
    if (w < 1 || h < 1 || gh < 1 || gw < 1 || (size_t)gh * gw > max_image_tokens ||
        (size_t)w * h > max_rgb_bytes / 3)
        return int(cudaErrorInvalidValue);
    const int dw = gw * 32, dh = gh * 32;
    const size_t bytes = (size_t)dw * dh * 3;
    if (bytes + sizeof(float) * 3 * w * dh > s->work_bytes)
        return int(cudaErrorInvalidValue);
    // Scratch begins with the first hidden activation. The patch packing
    // kernel consumes RGB before the first GEMM overwrites this region.
    unsigned char *resized = reinterpret_cast<unsigned char *>(s->work);
    auto err =
        cudaMemcpyAsync(s->raw, pixels, (size_t)w * h * 3, cudaMemcpyHostToDevice, s->stream);
    if (err != cudaSuccess)
        return int(err);
    resize_rgb(s->raw, w, h, resized, dw, dh, reinterpret_cast<float *>(resized + bytes),
               s->stream);
    int rc = int(cudaGetLastError());
    GraphSlot *selected = nullptr;
    for (auto &slot : s->slots) {
        if (slot.exec && slot.gh == gh && slot.gw == gw) {
            selected = &slot;
            break;
        }
    }
    *hit = selected != nullptr;
    if (!rc && !selected) {
        selected = &s->slots[s->cursor];
        s->cursor = (s->cursor + 1) % 6;
        rc = s->capture(*selected, gh, gw);
    }
    if (!rc)
        rc = int(cudaGraphLaunch(selected->exec, s->stream));
    err = cudaStreamSynchronize(s->stream);
    return rc ? rc : int(err);
}
#include "qwen35.cuh"
#include "point_decode.cuh"
#include "verify.cuh"
#include "short_q4.cuh"
