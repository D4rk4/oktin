// XLM-R large, packed sequences, FP16 tensors and FP32 accumulation.
// The only host inputs per batch are token IDs and sequence boundaries.
#include "attention.cuh"
#include "linear.cuh"
#include <cmath>
#include <mma.h>
#include <new>

namespace {
constexpr int H = 1024, F = 4096, Layers = 24, W = 5 + 16 * Layers, Capacity = 8192;
constexpr int MaxBatch = 32, MaxTiles = Capacity / 64 + MaxBatch;
using T = half;
using namespace nvcuda;

__global__ void cast_weights(T *dst, const float *src, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = __float2half_rn(src[i]);
}

// A single warp owns one 16x16 tile. Small token batches need many
// independent blocks to use the available SMs.
__global__ void narrow(const T *x, const T *w, T *y, int n, int k, const T *b, bool gelu) {
    int row = blockIdx.y * 16, col = blockIdx.x * 16, lane = threadIdx.x;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> v;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> z;
    wmma::fill_fragment(z, 0.f);
#pragma unroll 4
    for (int p = 0; p < k; p += 16) {
        wmma::load_matrix_sync(a, x + row * k + p, k);
        wmma::load_matrix_sync(v, w + col * k + p, k);
        wmma::mma_sync(z, a, v, z);
    }
    __shared__ __align__(32) float tile[256];
    wmma::store_matrix_sync(tile, z, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        int c = col + i % 16;
        float value = tile[i] + float(b[c]);
        if (gelu)
            value *= 0.5f * (1.f + erff(0.70710678f * value));
        y[(row + i / 16) * n + c] = T(value);
    }
}

void dense(cudaStream_t s, const T *x, T *const *p, T *y, int m, int n, int k, bool gelu = false) {
    if (m < 128)
        narrow<<<dim3(n / 16, m / 16), 32, 0, s>>>(x, p[0], y, n, k, p[1], gelu);
    else
        tiled::gemm<<<dim3((n + 127) / 128, (m + 127) / 128), 256, 0, s>>>(x, p[0], y, m, n, k,
                                                                           p[1], gelu);
}

__device__ float sum(float v) {
    __shared__ float parts[8];
    int tid = threadIdx.x;
    for (int d = 16; d; d /= 2)
        v += __shfl_xor_sync(0xffffffff, v, d);
    __syncthreads();
    if (!(tid % 32))
        parts[tid / 32] = v;
    __syncthreads();
    float result = 0;
    for (int i = 0; i < 8; i++)
        result += parts[i];
    return result;
}

struct Inputs {
    int ids[Capacity], pos[Capacity], cls[MaxBatch], size;
    Tile tiles[MaxTiles];
};
template <bool embed>
__global__ void layer_norm(T *y, const T *x, const T *word, const T *position, const T *type,
                           const T *gamma, const T *beta, const Inputs *in) {
    int row = blockIdx.x;
    float values[4], m = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = threadIdx.x + j * 256;
        if constexpr (embed) {
            values[j] = float(word[in->ids[row] * H + i]) + float(position[in->pos[row] * H + i]) +
                        float(type[i]);
        } else
            values[j] = float(x[row * H + i]) + float(y[row * H + i]);
        m += values[j];
    }
    m = sum(m) / H;
    float sq = 0;
    for (float v : values)
        sq += (v - m) * (v - m);
    float inv = rsqrtf(sum(sq) / H + 1.e-5f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int i = threadIdx.x + j * 256;
        y[row * H + i] = T((values[j] - m) * inv * float(gamma[i]) + float(beta[i]));
    }
}
__global__ void gather(const T *x, const Inputs *in, T *dst) {
    int i = blockIdx.x;
    for (int c = threadIdx.x; c < H; c += 256)
        dst[i * H + c] = i < in->size ? x[in->cls[i] * H + c] : T(0.f);
}
__global__ void result(const T *x, const T *w, const T *b, float *out, bool rank) {
    int i = blockIdx.x;
    float partial = 0;
    for (int j = threadIdx.x; j < H; j += 256) {
        float v = x[i * H + j];
        if (rank)
            partial += tanhf(v) * float(w[j]);
        else
            out[i * H + j] = v;
    }
    if (rank) {
        float score = sum(partial) + float(b[0]);
        if (!threadIdx.x)
            out[i] = score;
    }
}

struct Plan {
    int rows = 0;
    cudaGraphExec_t exec = nullptr;
};
struct Encoder {
    cudaStream_t stream = nullptr;
    T *weights[W + 4] = {};
    T *work = nullptr;
    Inputs *input = nullptr;
    float *output = nullptr;
    Plan plans[8];
    int cursor = 0;
    bool rank = false;
    ~Encoder() {
        if (stream)
            cudaStreamSynchronize(stream);
        for (auto &p : plans)
            if (p.exec)
                cudaGraphExecDestroy(p.exec);
        for (auto x : weights)
            if (x)
                cudaFree(x);
        if (work)
            cudaFree(work);
        if (input)
            cudaFree(input);
        if (output)
            cudaFree(output);
        if (stream)
            cudaStreamDestroy(stream);
    }

    void enqueue(int rows) {
        int plane = rows * H;
        T *x = work, *qkv = x + plane, *attn = qkv + 3 * plane, *tmp = attn + plane;
        T *const *p = weights;
        auto s = stream;
        layer_norm<true><<<rows, 256, 0, s>>>(x, nullptr, p[0], p[1], p[2], p[3], p[4], input);
        cudaMemsetAsync(attn, 0, plane * sizeof(T), s);
        for (int i = 0; i < Layers; i++) {
            p = weights + 5 + 16 * i;
            for (int j = 0; j < 3; j++)
                dense(s, x, p + 2 * j, qkv + j * plane, rows, H, H);
            encoder_attention::launch(qkv, attn, input->tiles, rows,
                                      (rows + 63) / 64 + (rank ? 32 : 4), s);
            dense(s, attn, p + 6, tmp, rows, H, H);
            layer_norm<false>
                <<<rows, 256, 0, s>>>(x, tmp, nullptr, nullptr, nullptr, p[8], p[9], nullptr);
            dense(s, x, p + 10, tmp, rows, F, H, true);
            dense(s, tmp, p + 12, attn, rows, H, F);
            layer_norm<false>
                <<<rows, 256, 0, s>>>(x, attn, nullptr, nullptr, nullptr, p[14], p[15], nullptr);
        }
        // CLS is the first row of each sequence, before the optional pooler.
        gather<<<MaxBatch, 256, 0, s>>>(x, input, tmp);
        if (rank)
            dense(s, tmp, weights + W, qkv, MaxBatch, H, H);
        result<<<MaxBatch, 256, 0, s>>>(rank ? qkv : tmp, weights[W + 2], weights[W + 3], output,
                                        rank);
    }
    cudaError_t issue(int rows) {
        for (auto &p : plans)
            if (p.rows == rows && p.exec)
                return cudaGraphLaunch(p.exec, stream);
        cudaGraph_t graph = nullptr;
        cudaError_t rc = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (rc != cudaSuccess)
            return rc;
        enqueue(rows);
        rc = cudaStreamEndCapture(stream, &graph);
        if (rc != cudaSuccess)
            return rc;
        cudaGraphExec_t exec = nullptr;
        rc = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (rc != cudaSuccess)
            return rc;
        auto &slot = plans[cursor++ % 8];
        if (slot.exec)
            cudaGraphExecDestroy(slot.exec);
        slot = {rows, exec};
        return cudaGraphLaunch(exec, stream);
    }
};

size_t elements(int i) {
    if (i < 5) {
        const size_t sizes[] = {250002u * H, 8194u * H, H, H, H};
        return sizes[i];
    }
    if (i >= W) {
        const size_t sizes[] = {H * H, H, H, 1};
        return sizes[i - W];
    }
    const size_t sizes[] = {H * H, H, H * H, H, H * H, H, H * H, H, H, H, F * H, F, H * F, H, H, H};
    return sizes[(i - 5) % 16];
}
} // namespace

extern "C" int bge_create(Encoder **out, int rank) {
    auto e = new (std::nothrow) Encoder;
    if (!e)
        return int(cudaErrorMemoryAllocation);
    e->rank = rank;
    auto rc = cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking);
    if (!rc)
        rc = cudaMalloc(&e->work, (rank ? 1024 : Capacity) * 9 * H * sizeof(T));
    if (!rc)
        rc = cudaMalloc(&e->input, sizeof(Inputs));
    if (!rc)
        rc = cudaMalloc(&e->output, MaxBatch * H * sizeof(float));
    if (rc) {
        delete e;
        return int(rc);
    }
    *out = e;
    return 0;
}
extern "C" void bge_destroy(Encoder *e) { delete e; }

// Bounded staging avoids materializing a second vocabulary table on the GPU.
extern "C" int bge_upload(Encoder *e, int i, const void *bytes, size_t size) {
    if (i < 0 || i >= W + (e->rank ? 4 : 0) || size != elements(i) * sizeof(float) || e->weights[i])
        return -1;
    size_t n = size / sizeof(float);
    auto rc = cudaMalloc(&e->weights[i], n * sizeof(T));
    if (rc)
        return int(rc);
    constexpr int chunk = 1 << 20;
    auto staging = reinterpret_cast<float *>(e->work);
    auto src = static_cast<const unsigned char *>(bytes);
    for (size_t offset = 0; offset < n; offset += chunk) {
        int len = (n - offset) < chunk ? int(n - offset) : chunk;
        rc = cudaMemcpyAsync(staging, src + 4 * offset, 4 * len, cudaMemcpyHostToDevice, e->stream);
        if (rc)
            return int(rc);
        cast_weights<<<(len + 255) / 256, 256, 0, e->stream>>>(e->weights[i] + offset, staging,
                                                               len);
        rc = cudaGetLastError();
        if (rc)
            return int(rc);
    }
    return int(cudaStreamSynchronize(e->stream));
}

__global__ void export_all(const T *x, float *dest, int count) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count)
        dest[i] = float(x[i]);
}

extern "C" int bge_infer(Encoder *e, const unsigned *ids, const int *lens, int batch, int all,
                         float *output) {
    if ((all && e->rank) || batch < 1 || batch > (e->rank ? 32 : 4))
        return -1;
    const int limit = e->rank ? 1024 : Capacity;
    Inputs in{};
    in.size = batch;
    int offset = 0, tile = 0;
    for (int i = 0; i < batch; i++) {
        int len = lens[i];
        if (len <= 0 || len > limit - offset)
            return -1;
        in.cls[i] = offset;
        for (int j = 0; j < len; j++) {
            if (ids[offset + j] >= 250002)
                return -1;
            in.ids[offset + j] = ids[offset + j];
            in.pos[offset + j] = j + 2;
        }
        for (int j = 0; j < len; j += 64)
            in.tiles[tile++] = {offset, len, j};
        offset += len;
    }
    int step = offset <= 128 ? 16 : 128;
    int rows = (offset + step - 1) / step * step;
    auto rc = cudaMemcpyAsync(e->input, &in, sizeof(Inputs), cudaMemcpyHostToDevice, e->stream);
    if (!rc)
        rc = e->issue(rows);
    if (!rc && all) {
        auto dest = reinterpret_cast<float *>(e->work + rows * H);
        export_all<<<offset * H / 256, 256, 0, e->stream>>>(e->work, dest, offset * H);
        rc = cudaMemcpyAsync(output, dest, offset * H * sizeof(float), cudaMemcpyDeviceToHost,
                             e->stream);
    } else if (!rc) {
        rc = cudaMemcpyAsync(output, e->output, batch * (e->rank ? 1 : H) * sizeof(float),
                             cudaMemcpyDeviceToHost, e->stream);
    }
    auto sync = cudaStreamSynchronize(e->stream);
    return int(rc ? rc : sync);
}
